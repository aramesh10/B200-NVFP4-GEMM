#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <utility>

#include "host_utils.cuh"
#include "nvfp4_gemm.cuh"
#include "supergroup_table.h"

namespace {

struct Config {
  int cta_count;
  int mma_n;
  bool use_clc;
  bool swap_ab;
  int supergroup;
};

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

int64_t l2_cache_bytes() {
  int device = 0, bytes = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, device);
  return bytes;
}

bool inputs_fit_l2(int64_t m, int64_t n, int64_t k) {
  return (m + n) * (k / 2 + k / 16) < l2_cache_bytes();
}

int select_mma_n(int64_t m, int64_t n, bool swap_ab) {
  if (swap_ab) std::swap(m, n);
  return static_cast<int>(std::min<int64_t>(8 * ceil_div(n, 8), 256));
}

template <int CTA_COUNT, int MMA_N>
constexpr int kernel_smem_bytes() {
  constexpr int BLOCK_M = 128;
  constexpr int BLOCK_N = MMA_N / CTA_COUNT;
  constexpr int BLOCK_K = 256;
  constexpr int EPI_TILE_N = 128;
  constexpr int SF_N_BLOCKS = (MMA_N + 127) / 128;
  constexpr int NUM_STAGES = (CTA_COUNT == 1) ? 3 : 5;
  constexpr int STAGE_SIZE = BLOCK_M * BLOCK_K / 2
                           + BLOCK_N * BLOCK_K / 2
                           + BLOCK_M * BLOCK_K / 16
                           + BLOCK_M * BLOCK_K / 16 * SF_N_BLOCKS;
  return NUM_STAGES * STAGE_SIZE + EPI_TILE_N * BLOCK_M * (int)sizeof(uint16_t) + 64;
}

template <int CTA_COUNT, int MMA_N>
int max_active_clusters() {
  auto kernel = nvfp4_gemm_kernel<CTA_COUNT, false, MMA_N, false>;
  constexpr int SMEM = kernel_smem_bytes<CTA_COUNT, MMA_N>();
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim   = dim3(CTA_COUNT, 1, 1);
  cfg.blockDim  = dim3(128 + 3 * WARP_SIZE, 1, 1);
  cfg.dynamicSmemBytes = SMEM;

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CTA_COUNT;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;

  int max_active = 0;
  cudaOccupancyMaxActiveClusters(&max_active, kernel, &cfg);
  return max_active;
}

int wave_width(int mma_n) {
  return (mma_n <= 128) ? max_active_clusters<2, 128>()
                           : max_active_clusters<2, 256>();
}

bool select_clc(int64_t m, int64_t n, int mma_n, int cta_count,
                bool swap_ab) {
  if (swap_ab || cta_count == 1) return false;
  const int64_t clusters = ceil_div(m, 256) * ceil_div(n, mma_n);
  // CLC's dynamic try_cancel/query_cancel protocol only pays for itself when
  // there's a real multi-wave tail to load-balance. At <= one wave, every
  // resident cluster gets exactly one tile regardless of scheduling, so CLC's
  // per-tile mbarrier round-trip is pure overhead with no offsetting benefit
  // (measured ~2x regression in that regime -- see grid-sweep report).
  return clusters > wave_width(mma_n);
}

int select_supergroup(int64_t m, int64_t n, int64_t k, bool swap_ab,
                      int cta_count, int mma_n) {
  auto sg = lookup_supergroup_exact(m, n, k);
  if (sg) return *sg;

  // Step 1: if the whole A+B(+scale factor) working set fits in L2, tile
  // traversal order can't matter -- everything stays resident regardless.
  if (inputs_fit_l2(m, n, k)) return 1;

  // Step 2: pick the supergroup width S that balances how much A-tile vs.
  // B-tile data a wave keeps resident, so combined footprint is minimized.
  // One cluster's output tile is mma_m (=cta_count*128) rows x mma_n cols;
  // N_CTA is how many such clusters run concurrently (the wave width).
  // G(S) = (N_CTA/S)*W_A + S*W_B is minimized (by AM-GM) at
  // S = sqrt(N_CTA * W_A / W_B); search down from there for the widest S
  // whose working set still fits in L2, falling back to S=1.
  const int64_t mma_m = int64_t{cta_count} * 128;
  const double w_a = 0.5 * mma_m * k + mma_m * k / 16.0;
  const double w_b = 0.5 * mma_n * k + mma_n * k / 16.0;
  const int64_t n_cta = wave_width(mma_n);
  const int64_t num_n = ceil_div(n, mma_n);
  const double l2_bytes = l2_cache_bytes();

  int64_t s = std::clamp<int64_t>(std::llround(std::sqrt(n_cta * w_a / w_b)), 1, num_n);
  while (s > 1 && n_cta * w_a / s + s * w_b > l2_bytes) --s;
  return static_cast<int>(s);
}

int select_cta_count(int64_t m, int64_t n, int64_t k, bool swap_ab) {
  if (swap_ab) return 1;
  if (m <= 0 || n <= 0 || k <= 0) return 2;
  // fit to measured 1SM-vs-2SM timing across a 5x5x5 (M,N,K) grid: 1SM wins
  // below this M*N*K^1.6 volume, where K carries extra weight because the
  // 2SM cross-CTA sync overhead amortizes over K-depth, not raw tile count
  const double volume = static_cast<double>(m) * static_cast<double>(n) *
                         std::pow(static_cast<double>(k), 1.6);
  const double threshold = std::pow(2.0, 42.3);
  return volume <= threshold ? 1 : 2;
}

bool select_swap_ab(int64_t m, int64_t n, int64_t k) {
  const int64_t nk = n * k;
  if (m < 16) return nk <= (int64_t{1} << 28);
  if (m < 32) return nk <= (int64_t{1} << 27);
  if (m < 64) return nk <= (int64_t{1} << 16);
  return false;
}

Config select_config(int64_t m, int64_t n, int64_t k) {
  const bool swap_ab   = select_swap_ab(m, n, k);
  const int mma_n      = select_mma_n(m, n, swap_ab);
  const int cta_count   = select_cta_count(m, n, k, swap_ab);
  const bool use_clc   = select_clc(m, n, mma_n, cta_count, swap_ab);
  const int supergroup = select_supergroup(m, n, k, swap_ab, cta_count, mma_n);
  return {cta_count, mma_n, use_clc, swap_ab, supergroup};
}

template <typename Kernel>
int persistent_cluster_count(Kernel kernel, dim3 block, int smem,
                              cudaStream_t stream, int logical_clusters,
                              int cluster_size) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(logical_clusters * cluster_size, 1, 1);
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cluster_size;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;

  int max_active = 0;
  cudaOccupancyMaxActiveClusters(&max_active, kernel, &cfg);
  return std::min(logical_clusters, max_active);
}

template <int CTA_COUNT, bool USE_CLC, int MMA_N, bool SWAP_AB = false>
void launch(void *a, void *b, void *sfa, void *sfb, void *c,
            int m, int n, int k, int supergroup) {
  constexpr int BLOCK_M       = 128;
  constexpr int BLOCK_N       = MMA_N / CTA_COUNT;
  constexpr int BLOCK_K       = 256;
  constexpr int EPI_TILE_N    = 128;
  constexpr int SF_N_BLOCKS   = (MMA_N + 127) / 128;
  constexpr int C_TMA_N       = (MMA_N < EPI_TILE_N) ? MMA_N : EPI_TILE_N;
  constexpr int SMEM = kernel_smem_bytes<CTA_COUNT, MMA_N>();

  auto kernel = nvfp4_gemm_kernel<CTA_COUNT, USE_CLC, MMA_N, SWAP_AB>;

  void* mma_a     = SWAP_AB ? b : a;
  void* mma_b     = SWAP_AB ? a : b;
  void* mma_sfa   = SWAP_AB ? sfb : sfa;
  void* mma_sfb   = SWAP_AB ? sfa : sfb;
  const int mma_m   = SWAP_AB ? n : m;
  const int mma_n   = SWAP_AB ? m : n;

  const int c_rows = SWAP_AB ? mma_m : mma_n;
  const int c_cols = SWAP_AB ? (mma_n + 7) & ~7 : (mma_m + 7) & ~7;
  const int c_tile_rows = SWAP_AB ? BLOCK_M : C_TMA_N;
  const int c_tile_cols = SWAP_AB ? C_TMA_N : BLOCK_M;

  CUtensorMap a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap;
  init_ab_tmap(&a_tmap, mma_a, mma_m, k, BLOCK_M, BLOCK_K);
  init_ab_tmap(&b_tmap, mma_b, mma_n, k, BLOCK_N, BLOCK_K);
  init_c_tmap(&c_tmap, c, c_rows, c_cols, c_tile_rows, c_tile_cols);
  init_sf_tmap(&sfa_tmap, mma_sfa, mma_m, k, BLOCK_K, 1);
  init_sf_tmap(&sfb_tmap, mma_sfb, mma_n, k, BLOCK_K, (CTA_COUNT == 1) ? SF_N_BLOCKS : 1);
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);

  const int64_t num_m_tiles = ceil_div(mma_m, CTA_COUNT * BLOCK_M);
  const int64_t num_n_tiles = ceil_div(mma_n, MMA_N);
  const int logical_clusters = static_cast<int>(num_m_tiles * num_n_tiles);

  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(128 + 3 * WARP_SIZE, 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = c10::cuda::getCurrentCUDAStream();

  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = CTA_COUNT;
  attrs[0].val.clusterDim.y = 1;
  attrs[0].val.clusterDim.z = 1;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  int launch_clusters = logical_clusters;
  if constexpr (!USE_CLC)
    launch_clusters = persistent_cluster_count(kernel, cfg.blockDim, SMEM, cfg.stream, logical_clusters, CTA_COUNT);
  cfg.gridDim = dim3(launch_clusters * CTA_COUNT, 1, 1);

  cudaLaunchKernelEx(&cfg, kernel, a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap,
                     static_cast<uint16_t*>(c), mma_m, mma_n, k, supergroup);
}

template <int SM, bool CLC, bool SWAP, typename... Args>
void dispatch_kernel(int mma_n, Args&&... args) {
  switch (mma_n) {
    case 8:   launch<SM, CLC, 8,   SWAP>(std::forward<Args>(args)...); break;
    case 16:  launch<SM, CLC, 16,  SWAP>(std::forward<Args>(args)...); break;
    case 24:  launch<SM, CLC, 24,  SWAP>(std::forward<Args>(args)...); break;
    case 32:  launch<SM, CLC, 32,  SWAP>(std::forward<Args>(args)...); break;
    case 40:  launch<SM, CLC, 40,  SWAP>(std::forward<Args>(args)...); break;
    case 48:  launch<SM, CLC, 48,  SWAP>(std::forward<Args>(args)...); break;
    case 56:  launch<SM, CLC, 56,  SWAP>(std::forward<Args>(args)...); break;
    case 64:  launch<SM, CLC, 64,  SWAP>(std::forward<Args>(args)...); break;
    case 72:  launch<SM, CLC, 72,  SWAP>(std::forward<Args>(args)...); break;
    case 80:  launch<SM, CLC, 80,  SWAP>(std::forward<Args>(args)...); break;
    case 88:  launch<SM, CLC, 88,  SWAP>(std::forward<Args>(args)...); break;
    case 96:  launch<SM, CLC, 96,  SWAP>(std::forward<Args>(args)...); break;
    case 104: launch<SM, CLC, 104, SWAP>(std::forward<Args>(args)...); break;
    case 112: launch<SM, CLC, 112, SWAP>(std::forward<Args>(args)...); break;
    case 120: launch<SM, CLC, 120, SWAP>(std::forward<Args>(args)...); break;
    case 128: launch<SM, CLC, 128, SWAP>(std::forward<Args>(args)...); break;
    case 136: launch<SM, CLC, 136, SWAP>(std::forward<Args>(args)...); break;
    case 144: launch<SM, CLC, 144, SWAP>(std::forward<Args>(args)...); break;
    case 152: launch<SM, CLC, 152, SWAP>(std::forward<Args>(args)...); break;
    case 160: launch<SM, CLC, 160, SWAP>(std::forward<Args>(args)...); break;
    case 168: launch<SM, CLC, 168, SWAP>(std::forward<Args>(args)...); break;
    case 176: launch<SM, CLC, 176, SWAP>(std::forward<Args>(args)...); break;
    case 184: launch<SM, CLC, 184, SWAP>(std::forward<Args>(args)...); break;
    case 192: launch<SM, CLC, 192, SWAP>(std::forward<Args>(args)...); break;
    case 200: launch<SM, CLC, 200, SWAP>(std::forward<Args>(args)...); break;
    case 208: launch<SM, CLC, 208, SWAP>(std::forward<Args>(args)...); break;
    case 216: launch<SM, CLC, 216, SWAP>(std::forward<Args>(args)...); break;
    case 224: launch<SM, CLC, 224, SWAP>(std::forward<Args>(args)...); break;
    case 232: launch<SM, CLC, 232, SWAP>(std::forward<Args>(args)...); break;
    case 240: launch<SM, CLC, 240, SWAP>(std::forward<Args>(args)...); break;
    case 248: launch<SM, CLC, 248, SWAP>(std::forward<Args>(args)...); break;
    case 256: launch<SM, CLC, 256, SWAP>(std::forward<Args>(args)...); break;
  }
}

torch::Tensor nvfp4_gemm(torch::Tensor a,
                         torch::Tensor b,
                         torch::Tensor sfa,
                         torch::Tensor sfb) {
  const int m = a.size(0);
  const int n = b.size(0);
  const int k = 2 * a.size(1);

  auto c = torch::empty_strided({m, n}, {1, m}, torch::dtype(torch::kBFloat16).device(a.device()));

  void* a_ptr = a.data_ptr();
  void* b_ptr = b.data_ptr();
  void* sfa_ptr = sfa.data_ptr();
  void* sfb_ptr = sfb.data_ptr();
  void* c_ptr = c.data_ptr();

  Config cfg = select_config(m, n, k);

  if (cfg.swap_ab && cfg.use_clc) {
    dispatch_kernel<1,  true,  true>(cfg.mma_n, a_ptr, b_ptr, sfa_ptr, sfb_ptr, c_ptr, m, n, k, cfg.supergroup);
  } else if (cfg.swap_ab) {
    dispatch_kernel<1, false,  true>(cfg.mma_n, a_ptr, b_ptr, sfa_ptr, sfb_ptr, c_ptr, m, n, k, cfg.supergroup);
  } else if (cfg.cta_count == 1 && cfg.use_clc) {
    dispatch_kernel<1,  true, false>(cfg.mma_n, a_ptr, b_ptr, sfa_ptr, sfb_ptr, c_ptr, m, n, k, cfg.supergroup);
  } else if (cfg.cta_count == 1) {
    dispatch_kernel<1, false, false>(cfg.mma_n, a_ptr, b_ptr, sfa_ptr, sfb_ptr, c_ptr, m, n, k, cfg.supergroup);
  } else if (cfg.use_clc) {
    dispatch_kernel<2,  true, false>(cfg.mma_n, a_ptr, b_ptr, sfa_ptr, sfb_ptr, c_ptr, m, n, k, cfg.supergroup);
  } else {
    dispatch_kernel<2, false, false>(cfg.mma_n, a_ptr, b_ptr, sfa_ptr, sfb_ptr, c_ptr, m, n, k, cfg.supergroup);
  }
  return c;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def(
    "nvfp4_gemm", &nvfp4_gemm,
    "NVFP4 GEMM, auto config; returns C [M, N] (column-major)",
    pybind11::arg("a"),
    pybind11::arg("b"),
    pybind11::arg("sfa"),
    pybind11::arg("sfb")
  );
}
