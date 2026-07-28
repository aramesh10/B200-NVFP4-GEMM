#pragma once

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

struct alignas(2) bfloat16_t {
  uint16_t storage;

  bfloat16_t() = default;

  __host__ __device__ inline explicit bfloat16_t(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDACC_VER_MAJOR__ >= 11)
    asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(storage) : "f"(x));
#else
    __nv_bfloat16_raw raw(__float2bfloat16(x));
    storage = raw.x;
#endif
  }
};

constexpr int      WARP_SIZE   = 32;

struct nvfp4 {};

template <typename T> constexpr int num_bits();
template <> constexpr int num_bits<nvfp4>() { return 4; }

__device__ __forceinline__ constexpr uint64_t desc_enc(uint64_t x) { return (x & 0x3FFFFULL) >> 4; }

__device__ __forceinline__ uint64_t make_ab_desc(int addr) {
    constexpr uint64_t SBO = 8ULL * 128;
    return desc_enc(addr) | (desc_enc(SBO) << 32) | (1ULL << 46) | (2ULL << 61);
}

__device__ __forceinline__ uint64_t make_sf_desc(int addr) {
    constexpr uint64_t SBO = 8ULL * 16;
    return desc_enc(addr) | (desc_enc(SBO) << 32) | (1ULL << 46);
}

__device__ __forceinline__ uint32_t cluster_ctaid_x() {
    uint32_t x; asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(x)); return x;
}

__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;"   ::: "memory");
}

__device__ __forceinline__ void bar_sync(int bar_id, int count) {
    asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "r"(count) : "memory");
}

__device__ __forceinline__ uint32_t map_shared_to_cta(int addr, int dst_cta) {
    uint32_t mapped; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mapped) : "r"(addr), "r"(dst_cta)); return mapped;
}

__device__ __forceinline__ uint32_t elect_sync() {
    uint32_t pred = 0;
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "elect.sync _|p, %1;\n\t"
                 "@p mov.s32 %0, 1;\n\t"
                 "}" : "+r"(pred) : "r"(0xFFFFFFFF));
    return pred;
}

__device__ __forceinline__ void tile_coords(int tile_id, int num_m, int num_n,
                                            int supergroup, int& m_idx, int& n_idx) {
    const int tpg = num_m * supergroup;
    const int grp = tile_id / tpg;
    const int first_n = grp * supergroup;
    const int ns = (num_n - first_n) < supergroup ? (num_n - first_n) : supergroup;
    const int idx = tile_id - grp * tpg;
    m_idx = idx / ns;
    n_idx = first_n + idx % ns;
}

__device__ __forceinline__ void prefetch_tensormap(const void* tmap) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(tmap) : "memory");
}

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_arrive() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

struct alignas(16) clc_handle {
    uint4 opaque;
};

struct clc_result {
    uint32_t success;
    uint32_t x;
    uint32_t y;
    uint32_t z;
};

__device__ __forceinline__ void clc_schedule(clc_handle* handle,
                                              int completion_mbar) {
    const uint32_t handle_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(handle));
    asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%0], [%1];"
                 :: "r"(handle_addr), "r"(completion_mbar) : "memory");
}

constexpr int CLC_DEPTH = 3;

__device__ __forceinline__ clc_result clc_query(clc_handle* handle) {
    clc_result result;
    const uint32_t handle_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(handle));
    asm volatile(
        "{\n\t"
        ".reg .pred SUCCESS;\n\t"
        ".reg .b128 HANDLE;\n\t"
        "mov.u32 %1, 0;\n\t"
        "mov.u32 %2, 0;\n\t"
        "mov.u32 %3, 0;\n\t"
        "ld.shared.b128 HANDLE, [%4];\n\t"
        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 SUCCESS, HANDLE;\n\t"
        "selp.u32 %0, 1, 0, SUCCESS;\n\t"
        "@!SUCCESS bra.uni DONE;\n\t"
        "clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%1, %2, %3, _}, HANDLE;\n\t"
        "fence.proxy.async.shared::cta;\n\t"
        "DONE:\n\t"
        "}"
        : "=r"(result.success), "=r"(result.x), "=r"(result.y),
          "=r"(result.z)
        : "r"(handle_addr) : "memory");
    return result;
}

__device__ __forceinline__ void mbar_init(int addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count));
}

__device__ __forceinline__ void mbar_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;");
}

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t phase)
{
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"

        "wait:\n"
        "  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "    p, [%0], %1, 0x989680;\n"

        "  @p bra done;\n"
        "  bra wait;\n"

        "done:\n"
        "}\n"
        :
        : "r"(addr), "r"(phase)
    );
}

__device__ __forceinline__ void mbar_wait_cluster(int addr, int phase) {
    asm volatile("{\n\t.reg .pred P;\n\t"
                 "WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1;\n\t"
                 "@P bra.uni DONE;\n\tbra.uni WAIT;\n\tDONE:\n\t}" :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void mbar_arrive_tx(int addr, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
}

template <int NUM_SM>
__device__ __forceinline__ void tma_load_2d(int dst, const void* tmap, int x, int y, int mbar) {
    if constexpr (NUM_SM == 1) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::1 [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(mbar) : "memory");
    } else {
        const uint32_t mbar0 = map_shared_to_cta(mbar, 0);
        asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(mbar0) : "memory");
    }
}

__device__ __forceinline__ void mbar_arrive_cluster_to(int mbar, int dst_cta) {
    const uint32_t m = map_shared_to_cta(mbar, dst_cta);
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(m) : "memory");
}

__device__ __forceinline__ int clc_next_tile(int tile_idx,
                                             int schedule_arrived_mbar,
                                             int schedule_finished_mbar,
                                             clc_handle* schedule_handle) {
    const int clc_slot  = tile_idx % CLC_DEPTH;
    const int clc_phase = (tile_idx / CLC_DEPTH) & 1;
    mbar_wait_cluster(schedule_arrived_mbar + clc_slot * 8, clc_phase);
    const clc_result next = clc_query(&schedule_handle[clc_slot]);
    mbar_arrive_cluster_to(schedule_finished_mbar + clc_slot * 8, 0);
    return next.success ? static_cast<int>(next.x) / 2 : -1;
}

template <int NUM_SM>
__device__ __forceinline__ void tma_load_3d(int dst, const void* tmap, int x, int y, int z, int mbar) {
    if constexpr (NUM_SM == 1) {
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::1 [%0], [%1, {%2, %3, %4}], [%5];"
                     :: "r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(mbar) : "memory");
    } else {
        const uint32_t mbar0 = map_shared_to_cta(mbar, 0);
        asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                     :: "r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(mbar0) : "memory");
    }
}

template <int NUM_SM>
__device__ __forceinline__ void tma_load_3d_multicast(int dst, const void* tmap, int x, int y, int z, int mbar, uint16_t mcast_mask) {
    static_assert(NUM_SM == 2, "tma_load_3d_multicast currently only implements cta_group::2");
    const uint32_t mbar0 = map_shared_to_cta(mbar, 0);
    asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3, %4}], [%5], %6;"
                 :: "r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(mbar0), "h"(mcast_mask) : "memory");
}

__device__ __forceinline__ void tma_store_2d(int smem_int_ptr, const void* tmap_ptr, int x, int y) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
                 :: "l"(tmap_ptr), "r"(smem_int_ptr), "r"(x), "r"(y) : "memory");
}

__device__ __forceinline__ void tma_store_3d(int smem_int_ptr, const void* tmap_ptr, int x, int y, int z) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
                 :: "l"(tmap_ptr), "r"(smem_int_ptr), "r"(x), "r"(y), "r"(z) : "memory");
}

__device__ __forceinline__ void tma_store_fence() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void tma_store_commit() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void tma_store_wait() {
    asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void st_shared_u16(int addr, uint16_t val) {
    asm volatile("st.shared.b16 [%0], %1;" :: "r"(addr), "h"(val) : "memory");
}

__device__ __forceinline__ void st_shared_u128(int addr, uint32_t x, uint32_t y,
                                               uint32_t z, uint32_t w) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

__device__ __forceinline__ void stmatrix_x4(int addr, uint32_t r0, uint32_t r1,
                                            uint32_t r2, uint32_t r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ uint32_t cvt_bf16x2(float a, float b) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(a), "f"(b));
    return d;
}

template <int SM, int COLS>
__device__ __forceinline__ void tmem_alloc(int smem_addr) {
    if constexpr (SM == 1)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_addr), "r"(COLS));
    else
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_addr), "r"(COLS));
}

template <int SM, int COLS>
__device__ __forceinline__ void tmem_dealloc(int base_col) {
    if constexpr (SM == 1)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(base_col), "r"(COLS));
    else
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(base_col), "r"(COLS));
}

__device__ __forceinline__ void tmem_fence() { asm volatile("tcgen05.fence::after_thread_sync;"); }
__device__ __forceinline__ void tmem_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;"); }
__device__ __forceinline__ void tmem_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;"); }

template <int SM>
__device__ __forceinline__ void tcgen05_cp(int taddr, uint64_t s_desc) {
    if constexpr (SM == 1)
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(taddr), "l"(s_desc));
    else
        asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(taddr), "l"(s_desc));
}

template <int SM>
__device__ __forceinline__ void tcgen05_mma(uint64_t a, uint64_t b, uint32_t i, int sfa, int sfb, int ena_d) {
    if constexpr (SM == 1)
        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
                     "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p;\n\t}"
                     :: "r"(0), "l"(a), "l"(b), "r"(i), "r"(sfa), "r"(sfb), "r"(ena_d));
    else
        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
                     "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p;\n\t}"
                     :: "r"(0), "l"(a), "l"(b), "r"(i), "r"(sfa), "r"(sfb), "r"(ena_d));
}

template <int SM>
__device__ __forceinline__ void tcgen05_commit(int mbar) {
    if constexpr (SM == 1)
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(mbar) : "memory");
    else
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                     :: "r"(mbar), "h"((uint16_t)0x3) : "memory");
}

struct LD_SHAPE { static constexpr char _32x32b[] = ".32x32b"; };
struct LD_NUM   { static constexpr char x64[]     = ".x64";
                  static constexpr char x32[]     = ".x32";
                  static constexpr char x16[]     = ".x16"; };

template <const char* SHAPE, const char* NUM>
__device__ __forceinline__ void tcgen05_ld_64regs(float* tmp, int row, int col) {
    asm volatile("tcgen05.ld.sync.aligned%65%66.b32 "
                 "{ %0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,"
                 "  %8,  %9, %10, %11, %12, %13, %14, %15,"
                 " %16, %17, %18, %19, %20, %21, %22, %23,"
                 " %24, %25, %26, %27, %28, %29, %30, %31,"
                 " %32, %33, %34, %35, %36, %37, %38, %39,"
                 " %40, %41, %42, %43, %44, %45, %46, %47,"
                 " %48, %49, %50, %51, %52, %53, %54, %55,"
                 " %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
                 : "=f"(tmp[0]),  "=f"(tmp[1]),  "=f"(tmp[2]),  "=f"(tmp[3]),
                   "=f"(tmp[4]),  "=f"(tmp[5]),  "=f"(tmp[6]),  "=f"(tmp[7]),
                   "=f"(tmp[8]),  "=f"(tmp[9]),  "=f"(tmp[10]), "=f"(tmp[11]),
                   "=f"(tmp[12]), "=f"(tmp[13]), "=f"(tmp[14]), "=f"(tmp[15]),
                   "=f"(tmp[16]), "=f"(tmp[17]), "=f"(tmp[18]), "=f"(tmp[19]),
                   "=f"(tmp[20]), "=f"(tmp[21]), "=f"(tmp[22]), "=f"(tmp[23]),
                   "=f"(tmp[24]), "=f"(tmp[25]), "=f"(tmp[26]), "=f"(tmp[27]),
                   "=f"(tmp[28]), "=f"(tmp[29]), "=f"(tmp[30]), "=f"(tmp[31]),
                   "=f"(tmp[32]), "=f"(tmp[33]), "=f"(tmp[34]), "=f"(tmp[35]),
                   "=f"(tmp[36]), "=f"(tmp[37]), "=f"(tmp[38]), "=f"(tmp[39]),
                   "=f"(tmp[40]), "=f"(tmp[41]), "=f"(tmp[42]), "=f"(tmp[43]),
                   "=f"(tmp[44]), "=f"(tmp[45]), "=f"(tmp[46]), "=f"(tmp[47]),
                   "=f"(tmp[48]), "=f"(tmp[49]), "=f"(tmp[50]), "=f"(tmp[51]),
                   "=f"(tmp[52]), "=f"(tmp[53]), "=f"(tmp[54]), "=f"(tmp[55]),
                   "=f"(tmp[56]), "=f"(tmp[57]), "=f"(tmp[58]), "=f"(tmp[59]),
                   "=f"(tmp[60]), "=f"(tmp[61]), "=f"(tmp[62]), "=f"(tmp[63])
                 : "r"((row << 16) | col), "C"(SHAPE), "C"(NUM));
}

__device__ __forceinline__ void tcgen05_ld_32x32bx64(float* tmp, int row, int col) {
    tcgen05_ld_64regs<LD_SHAPE::_32x32b, LD_NUM::x64>(tmp, row, col);
}

__device__ __forceinline__ void tcgen05_ld_16x256bx8(float* tmp, int row, int col) {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 "
                 "{ %0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,"
                 "  %8,  %9, %10, %11, %12, %13, %14, %15,"
                 " %16, %17, %18, %19, %20, %21, %22, %23,"
                 " %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                 : "=f"(tmp[0]),  "=f"(tmp[1]),  "=f"(tmp[2]),  "=f"(tmp[3]),
                   "=f"(tmp[4]),  "=f"(tmp[5]),  "=f"(tmp[6]),  "=f"(tmp[7]),
                   "=f"(tmp[8]),  "=f"(tmp[9]),  "=f"(tmp[10]), "=f"(tmp[11]),
                   "=f"(tmp[12]), "=f"(tmp[13]), "=f"(tmp[14]), "=f"(tmp[15]),
                   "=f"(tmp[16]), "=f"(tmp[17]), "=f"(tmp[18]), "=f"(tmp[19]),
                   "=f"(tmp[20]), "=f"(tmp[21]), "=f"(tmp[22]), "=f"(tmp[23]),
                   "=f"(tmp[24]), "=f"(tmp[25]), "=f"(tmp[26]), "=f"(tmp[27]),
                   "=f"(tmp[28]), "=f"(tmp[29]), "=f"(tmp[30]), "=f"(tmp[31])
                 : "r"((row << 16) | col));
}
