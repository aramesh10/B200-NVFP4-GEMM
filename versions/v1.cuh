#pragma once

#include "device_utils.cuh"

constexpr int V1_NUM_STAGES = 4;

template <int K>
__global__ __launch_bounds__(128 + 3 * WARP_SIZE)
void v1_kernel(const __grid_constant__ CUtensorMap a_tmap,
               const __grid_constant__ CUtensorMap b_tmap,
               const __grid_constant__ CUtensorMap c_tmap,
               const __grid_constant__ CUtensorMap sfa_tmap,
               const __grid_constant__ CUtensorMap sfb_tmap,
               int m, int n) {

    constexpr int MMA_M          = 128;
    constexpr int MMA_N          = 128;
    constexpr int MMA_K          = 64;

    constexpr int BLOCK_M        = 1 * MMA_M;
    constexpr int BLOCK_N        = 2 * MMA_N;
    constexpr int BLOCK_K        = 4 * MMA_K;

    constexpr int TILE_TMA_WARP  = 6;
    constexpr int SCALE_TMA_WARP = 5;
    constexpr int MMA_WARP       = 4;
    constexpr int EPI_WARPS      = 4;
    constexpr int EPI_ROWS       = 32;
    constexpr int EPI_TILE_N     = 64;
    constexpr int EPI_BYTES      = EPI_ROWS * EPI_TILE_N * (int)sizeof(bfloat16_t);

    constexpr int NUM_ITERS      = K / BLOCK_K;
    constexpr int A_SIZE         = BLOCK_M * BLOCK_K / 2;
    constexpr int B_SIZE         = BLOCK_N * BLOCK_K / 2;
    constexpr int SFA_SIZE       = MMA_M * BLOCK_K / 16;
    constexpr int SFB_TILE_SIZE  = MMA_N * BLOCK_K / 16;
    constexpr int SFB_SIZE       = (BLOCK_N / MMA_N) * SFB_TILE_SIZE;
    constexpr int STAGE_SIZE     = A_SIZE + B_SIZE + SFA_SIZE + SFB_SIZE;
    constexpr int TILE_TX        = A_SIZE + B_SIZE;
    constexpr int SCALE_TX       = SFA_SIZE + SFB_SIZE;

    constexpr int SCALE_TMEM_COLS_PER_STEP = 4;
    constexpr int SFA_TMEM       = BLOCK_N;
    constexpr int SFB_TMEM       = SFA_TMEM + (BLOCK_K / MMA_K) * SCALE_TMEM_COLS_PER_STEP;
    constexpr int TMEM_COLS      = BLOCK_N * 2;

    constexpr uint32_t I_DESC    = (1U << 7U) | (1U << 10U) | ((uint32_t)BLOCK_N >> 3U << 17U) | ((uint32_t)MMA_K >> 6U << 27U);

    const int tid    = threadIdx.x;
    const int warp   = tid / WARP_SIZE;
    const int lane   = tid % WARP_SIZE;
    const int tile_m = blockIdx.x * BLOCK_M;
    const int tile_n = blockIdx.y * BLOCK_N;

    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));

    __shared__ int64_t mbar[V1_NUM_STAGES * 3 + 1];
    const int tile_mbar  = static_cast<int>(__cvta_generic_to_shared(mbar));
    const int scale_mbar = tile_mbar  + V1_NUM_STAGES * 8;
    const int mma_mbar   = scale_mbar + V1_NUM_STAGES * 8;
    const int tmem_done  = mma_mbar   + V1_NUM_STAGES * 8;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < V1_NUM_STAGES; ++s) {
            mbar_init(tile_mbar  + s * 8, 1);
            mbar_init(scale_mbar + s * 8, 1);
            mbar_init(mma_mbar   + s * 8, 1);
        }
        mbar_init(tmem_done, 1);
        mbar_fence_init();
    }

    if (warp == MMA_WARP) tmem_alloc<1, TMEM_COLS>(smem);

    __syncthreads();

    if (warp == TILE_TMA_WARP && lane == 0) {
        for (int iter_k = 0; iter_k < NUM_ITERS; ++iter_k) {
            const int stage     = iter_k % V1_NUM_STAGES;
            const int off_k     = iter_k * BLOCK_K;
            const int mma_phase = (iter_k / V1_NUM_STAGES - 1) & 1;
            const int a_smem    = smem + stage * STAGE_SIZE;
            const int b_smem    = a_smem + A_SIZE;
            if (iter_k >= V1_NUM_STAGES) mbar_wait(mma_mbar + stage * 8, mma_phase);
            mbar_arrive_tx(tile_mbar + stage * 8, TILE_TX);
            tma_load_2d<1>(a_smem, &a_tmap, off_k, tile_m, tile_mbar + stage * 8);
            tma_load_2d<1>(b_smem, &b_tmap, off_k, tile_n, tile_mbar + stage * 8);
        }
    } else if (warp == SCALE_TMA_WARP && lane == 0) {
        for (int iter_k = 0; iter_k < NUM_ITERS; ++iter_k) {
            const int stage     = iter_k % V1_NUM_STAGES;
            const int off_k     = iter_k * BLOCK_K;
            const int mma_phase = (iter_k / V1_NUM_STAGES - 1) & 1;
            const int base      = smem + stage * STAGE_SIZE;
            const int sfa_smem  = base + A_SIZE + B_SIZE;
            const int sfb_smem  = sfa_smem + SFA_SIZE;
            if (iter_k >= V1_NUM_STAGES) mbar_wait(mma_mbar + stage * 8, mma_phase);
            mbar_arrive_tx(scale_mbar + stage * 8, SCALE_TX);
            tma_load_3d<1>(sfa_smem, &sfa_tmap, 0, 2 * (off_k / MMA_K), tile_m / MMA_M,
                           scale_mbar + stage * 8);
            tma_load_3d<1>(sfb_smem, &sfb_tmap, 0, 2 * (off_k / MMA_K), tile_n / MMA_N,
                           scale_mbar + stage * 8);
        }
    } else if (warp == MMA_WARP && lane == 0) {
        for (int iter_k = 0; iter_k < NUM_ITERS; ++iter_k) {
            const int stage     = iter_k % V1_NUM_STAGES;
            const int phase     = (iter_k / V1_NUM_STAGES) & 1;
            const int base      = smem + stage * STAGE_SIZE;
            const int a_smem    = base;
            const int b_smem    = a_smem + A_SIZE;
            const int sfa_smem  = b_smem + B_SIZE;
            const int sfb_smem  = sfa_smem + SFA_SIZE;
            const uint64_t sfa_desc = make_sf_desc(sfa_smem);
            const uint64_t sfb_desc = make_sf_desc(sfb_smem);

            mbar_wait(tile_mbar + stage * 8,  phase);
            mbar_wait(scale_mbar + stage * 8, phase);

            constexpr int S  = SCALE_TMEM_COLS_PER_STEP;
            constexpr int ROW_BYTES = BLOCK_K / 2;
            for (int k = 0; k < BLOCK_K / MMA_K; ++k) {
                tcgen05_cp<1>(SFA_TMEM + k * S, sfa_desc + k * (512ULL >> 4ULL));
                tcgen05_cp<1>(SFB_TMEM + k * (2 * S), sfb_desc + k * (512ULL >> 4ULL));
                tcgen05_cp<1>(SFB_TMEM + k * (2 * S) + S, sfb_desc + (SFB_TILE_SIZE >> 4ULL) + k * (512ULL >> 4ULL));
            }

            for (int k = 0; k < BLOCK_K / MMA_K; ++k) {
                const int ena = (iter_k == 0 && k == 0) ? 0 : 1;
                tcgen05_mma<1>(make_ab_desc(a_smem + (k / 4) * BLOCK_M * ROW_BYTES + (k % 4) * 32),
                               make_ab_desc(b_smem + (k / 4) * BLOCK_N * ROW_BYTES + (k % 4) * 32),
                               I_DESC, SFA_TMEM + k * S, SFB_TMEM + k * (2 * S), ena);
            }

            if (iter_k == NUM_ITERS - 1) tcgen05_commit<1>(tmem_done);
            else                         tcgen05_commit<1>(mma_mbar + stage * 8);
        }
    } else if (warp < EPI_WARPS) {
        mbar_wait(tmem_done, 0);
        tmem_fence();
        const int out_smem = smem + warp * EPI_BYTES;
        const bool lane_leader = elect_sync();
        #pragma unroll
        for (int sub = 0; sub < BLOCK_N / EPI_TILE_N; ++sub) {
            float tmp[64];
            tcgen05_ld_32x32bx64(tmp, warp * EPI_ROWS, sub * EPI_TILE_N);
            tmem_wait_ld();
            #pragma unroll
            for (int i = 0; i < EPI_TILE_N; ++i)
                st_shared_u16(out_smem + (i * EPI_ROWS + lane) * (int)sizeof(bfloat16_t),
                              bfloat16_t(tmp[i]).storage);

            tma_store_fence();
            __syncwarp();

            if (lane_leader) {
                tma_store_2d(out_smem, &c_tmap, tile_m + warp * EPI_ROWS,
                             tile_n + sub * EPI_TILE_N);
                tma_store_commit();
                tma_store_wait<0>();
            }
            __syncwarp();
        }
    }

    __syncthreads();
    if (warp == MMA_WARP) tmem_dealloc<1, TMEM_COLS>(0);
}
