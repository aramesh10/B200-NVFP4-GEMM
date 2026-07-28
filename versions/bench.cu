#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "host_utils.cuh"
#include "v1.cuh"
#include "v2.cuh"
#include "v3.cuh"
#include "v4.cuh"
#include "v5.cuh"
#include "v6.cuh"

template <int K>
static void launch_v1(void *a, void *b, void *sfa,
                      void *sfb, void *c, int m, int n) {
  constexpr int BLOCK_M = 128;
  constexpr int BLOCK_N = 256;
  constexpr int BLOCK_K = 256;
  constexpr int EPI_ROWS = 32;
  constexpr int EPI_TILE_N = 64;

  constexpr int A_SIZE = BLOCK_M * BLOCK_K / 2;
  constexpr int B_SIZE = BLOCK_N * BLOCK_K / 2;
  constexpr int SFA_SIZE = 128 * BLOCK_K / 16;
  constexpr int SFB_SIZE = 128 * BLOCK_K / 16 * (BLOCK_N / 128);
  constexpr int STAGE_SIZE = A_SIZE + B_SIZE + SFA_SIZE + SFB_SIZE;
  constexpr int SMEM = V1_NUM_STAGES * STAGE_SIZE + 64;

  CUtensorMap a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap;
  init_ab_tmap(&a_tmap, a, m, K, BLOCK_M, BLOCK_K);
  init_ab_tmap(&b_tmap, b, n, K, BLOCK_N, BLOCK_K);
  init_c_tmap(&c_tmap, c, n, m, EPI_TILE_N, EPI_ROWS);
  init_sf_tmap(&sfa_tmap, sfa, m, K, BLOCK_K, 1);
  init_sf_tmap(&sfb_tmap, sfb, n, K, BLOCK_K, BLOCK_N / 128);

  cudaFuncSetAttribute(v1_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);

  dim3 grid(m / BLOCK_M, n / BLOCK_N);
  dim3 block(128 + 3 * WARP_SIZE);
  auto stream = c10::cuda::getCurrentCUDAStream();
  v1_kernel<K><<<grid, block, SMEM, stream>>>(
    a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap, m, n
  );
}

template <int K>
static void launch_v2(void *a, void *b, void *sfa,
                      void *sfb, void *c, int m, int n) {
  constexpr int CLUSTER_M = 2;
  constexpr int BLOCK_M = 128;
  constexpr int BLOCK_N = 128;
  constexpr int BLOCK_K = 256;
  constexpr int OUTPUT_N = 256;
  constexpr int EPI_ROWS = 32;
  constexpr int EPI_TILE_N = 64;

  constexpr int A_SIZE = BLOCK_M * BLOCK_K / 2;
  constexpr int B_SIZE = BLOCK_N * BLOCK_K / 2;
  constexpr int SFA_SIZE = 128 * BLOCK_K / 16;
  constexpr int SFB_SIZE = 128 * BLOCK_K / 16 * (OUTPUT_N / 128);
  constexpr int STAGE_SIZE = A_SIZE + B_SIZE + SFA_SIZE + SFB_SIZE;
  constexpr int EPI_SMEM = 4 * 2 * 32 * 64 * (int)sizeof(bfloat16_t);
  constexpr int SMEM = 5 * STAGE_SIZE + EPI_SMEM + 64;

  CUtensorMap a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap;
  init_ab_tmap(&a_tmap, a, m, K, BLOCK_M, BLOCK_K);
  init_ab_tmap(&b_tmap, b, n, K, BLOCK_N, BLOCK_K);
  init_c_tmap(&c_tmap, c, m, n, EPI_ROWS, EPI_TILE_N);
  init_sf_tmap(&sfa_tmap, sfa, m, K, BLOCK_K, 1);
  init_sf_tmap(&sfb_tmap, sfb, n, K, BLOCK_K, 1);

  cudaFuncSetAttribute(v2_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);

  dim3 block(128 + 3 * WARP_SIZE);
  dim3 grid((m / OUTPUT_N) * CLUSTER_M, n / OUTPUT_N);
  auto stream = c10::cuda::getCurrentCUDAStream();
  cluster_launch(v2_kernel<K>, grid, block, SMEM, CLUSTER_M, 1, stream,
    a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap, m, n
  );
}

template <int K>
static void launch_v3(void *a, void *b, void *sfa,
                      void *sfb, void *c, int m, int n) {
  constexpr int CLUSTER_M = 2;
  constexpr int BLOCK_M = 128;
  constexpr int BLOCK_N = 128;
  constexpr int BLOCK_K = 256;
  constexpr int OUTPUT_N = 256;
  constexpr int EPI_ROWS = 32;
  constexpr int EPI_TILE_N = 64;

  constexpr int A_SIZE = BLOCK_M * BLOCK_K / 2;
  constexpr int B_SIZE = BLOCK_N * BLOCK_K / 2;
  constexpr int SFA_SIZE = 128 * BLOCK_K / 16;
  constexpr int SFB_SIZE = 128 * BLOCK_K / 16 * (OUTPUT_N / 128);
  constexpr int STAGE_SIZE = A_SIZE + B_SIZE + SFA_SIZE + SFB_SIZE;
  constexpr int EPI_SMEM = 4 * 2 * 32 * 64 * (int)sizeof(bfloat16_t);
  constexpr int SMEM = 5 * STAGE_SIZE + EPI_SMEM + 64;

  CUtensorMap a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap;
  init_ab_tmap(&a_tmap, a, m, K, BLOCK_M, BLOCK_K);
  init_ab_tmap(&b_tmap, b, n, K, BLOCK_N, BLOCK_K);
  init_c_tmap(&c_tmap, c, m, n, EPI_ROWS, EPI_TILE_N);
  init_sf_tmap(&sfa_tmap, sfa, m, K, BLOCK_K, 1);
  init_sf_tmap(&sfb_tmap, sfb, n, K, BLOCK_K, 1);

  cudaFuncSetAttribute(v3_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);

  dim3 block(128 + 3 * WARP_SIZE);
  const int logical_clusters = (m / OUTPUT_N) * (n / OUTPUT_N);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int launch_clusters =
      persistent_clusters(v3_kernel<K>, block, SMEM, stream, logical_clusters);
  dim3 grid(launch_clusters * CLUSTER_M, 1, 1);
  cluster_launch(v3_kernel<K>, grid, block, SMEM, CLUSTER_M, 1, stream,
    a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap, m, n
  );
}

constexpr int EPI_CLUSTER_M = 2;
constexpr int EPI_BLOCK_M = 128;
constexpr int EPI_BLOCK_K = 256;
constexpr int EPI_OUTPUT_N = 256;
constexpr int EPI_NUM_STAGES = 5;
constexpr int EPI_TILE_N = 128;
constexpr int EPI_B_TILE_N = EPI_OUTPUT_N / EPI_CLUSTER_M;
constexpr int EPI_STAGE_SIZE =
    EPI_BLOCK_M * EPI_BLOCK_K / 2 + EPI_B_TILE_N * EPI_BLOCK_K / 2 +
    128 * EPI_BLOCK_K / 16 + 128 * EPI_BLOCK_K / 16 * (EPI_OUTPUT_N / 128);
constexpr int EPI_SMEM =
    EPI_NUM_STAGES * EPI_STAGE_SIZE +
    EPI_TILE_N * EPI_BLOCK_M * (int)sizeof(bfloat16_t) + 64;

template <int K>
static void init_epi_tmaps(void *a, void *b, void *sfa, void *sfb, void *c,
                           int m, int n, CUtensorMap *a_tmap,
                           CUtensorMap *b_tmap, CUtensorMap *c_tmap,
                           CUtensorMap *sfa_tmap, CUtensorMap *sfb_tmap) {
  init_ab_tmap(a_tmap, a, m, K, EPI_BLOCK_M, EPI_BLOCK_K);
  init_ab_tmap(b_tmap, b, n, K, EPI_B_TILE_N, EPI_BLOCK_K);

  init_c_tmap_swizzle_128b(c_tmap, c, m, n, EPI_BLOCK_M, 64);
  init_sf_tmap(sfa_tmap, sfa, m, K, EPI_BLOCK_K, 1);
  init_sf_tmap(sfb_tmap, sfb, n, K, EPI_BLOCK_K, 1);
}

template <int K>
static void launch_v4(void *a, void *b, void *sfa,
                      void *sfb, void *c, int m, int n) {
  CUtensorMap a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap;
  init_epi_tmaps<K>(a, b, sfa, sfb, c, m, n, &a_tmap, &b_tmap, &c_tmap,
                    &sfa_tmap, &sfb_tmap);

  cudaFuncSetAttribute(v4_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, EPI_SMEM);

  dim3 block(128 + 3 * WARP_SIZE);
  const int logical_clusters = (m / (2 * EPI_BLOCK_M)) * (n / EPI_OUTPUT_N);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int launch_clusters =
      persistent_clusters(v4_kernel<K>, block, EPI_SMEM, stream, logical_clusters);
  dim3 grid(launch_clusters * EPI_CLUSTER_M, 1, 1);
  cluster_launch(v4_kernel<K>, grid, block, EPI_SMEM, EPI_CLUSTER_M, 1, stream,
    a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap, m, n
  );
}

template <int K>
static void launch_v5(void *a, void *b, void *sfa,
                      void *sfb, void *c, int m, int n, int supergroup) {
  CUtensorMap a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap;
  init_epi_tmaps<K>(a, b, sfa, sfb, c, m, n, &a_tmap, &b_tmap, &c_tmap,
                    &sfa_tmap, &sfb_tmap);

  cudaFuncSetAttribute(v5_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, EPI_SMEM);

  dim3 block(128 + 3 * WARP_SIZE);

  const int logical_clusters = (m / (2 * EPI_BLOCK_M)) * (n / EPI_OUTPUT_N);
  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid(logical_clusters * EPI_CLUSTER_M, 1, 1);
  cluster_launch(v5_kernel<K>, grid, block, EPI_SMEM, EPI_CLUSTER_M, 1, stream,
    a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap, m, n, supergroup
  );
}

template <int K>
static void launch_v6(void *a, void *b, void *sfa,
                      void *sfb, void *c, int m, int n, int supergroup) {
  CUtensorMap a_tmap, b_tmap, c_tmap, sfa_tmap, sfb_tmap;
  init_epi_tmaps<K>(a, b, sfa, sfb, c, m, n, &a_tmap, &b_tmap, &c_tmap,
                    &sfa_tmap, &sfb_tmap);

  cudaFuncSetAttribute(v6_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, EPI_SMEM);

  dim3 block(128 + 3 * WARP_SIZE);
  const int logical_clusters = (m / (2 * EPI_BLOCK_M)) * (n / EPI_OUTPUT_N);
  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid(logical_clusters * EPI_CLUSTER_M, 1, 1);

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = EPI_SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = EPI_CLUSTER_M;
  attrs[0].val.clusterDim.y = 1;
  attrs[0].val.clusterDim.z = 1;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, v6_kernel<K>, a_tmap, b_tmap, c_tmap, sfa_tmap,
                     sfb_tmap, m, n, supergroup);
}

static torch::Tensor empty_c(int64_t m, int64_t n, const torch::Tensor &like) {
  return torch::empty_strided({m, n}, {1, m},
                              torch::dtype(torch::kBFloat16).device(like.device()));
}

torch::Tensor v1(torch::Tensor a, torch::Tensor b, torch::Tensor sfa,
                 torch::Tensor sfb, int64_t m, int64_t n, int64_t k) {
  auto c = empty_c(m, n, a);
  DISPATCH_K(k, launch_v1, a.data_ptr(), b.data_ptr(), sfa.data_ptr(), sfb.data_ptr(), c.data_ptr(), m, n);
  return c;
}

torch::Tensor v2(torch::Tensor a, torch::Tensor b, torch::Tensor sfa,
                 torch::Tensor sfb, int64_t m, int64_t n, int64_t k) {
  auto c = torch::empty({m, n}, torch::dtype(torch::kBFloat16).device(a.device()));
  DISPATCH_K(k, launch_v2, a.data_ptr(), b.data_ptr(), sfa.data_ptr(), sfb.data_ptr(), c.data_ptr(), m, n);
  return c;
}

torch::Tensor v3(torch::Tensor a, torch::Tensor b, torch::Tensor sfa,
                 torch::Tensor sfb, int64_t m, int64_t n, int64_t k) {
  auto c = torch::empty({m, n}, torch::dtype(torch::kBFloat16).device(a.device()));
  DISPATCH_K(k, launch_v3, a.data_ptr(), b.data_ptr(), sfa.data_ptr(), sfb.data_ptr(), c.data_ptr(), m, n);
  return c;
}

static int pick_supergroup(int64_t m, int64_t n, int64_t k) {
  return (m == 16384 && n == 16384 && k == 16384) ? 16 : 1;
}

torch::Tensor v4(torch::Tensor a, torch::Tensor b, torch::Tensor sfa,
                 torch::Tensor sfb, int64_t m, int64_t n, int64_t k) {
  auto c = torch::empty({m, n}, torch::dtype(torch::kBFloat16).device(a.device()));
  DISPATCH_K(k, launch_v4, a.data_ptr(), b.data_ptr(), sfa.data_ptr(), sfb.data_ptr(), c.data_ptr(), m, n);
  return c;
}

torch::Tensor v5(torch::Tensor a, torch::Tensor b, torch::Tensor sfa,
                 torch::Tensor sfb, int64_t m, int64_t n, int64_t k) {
  const int supergroup = pick_supergroup(m, n, k);
  auto c = torch::empty({m, n}, torch::dtype(torch::kBFloat16).device(a.device()));
  DISPATCH_K(k, launch_v5, a.data_ptr(), b.data_ptr(), sfa.data_ptr(), sfb.data_ptr(), c.data_ptr(), m, n, supergroup);
  return c;
}

torch::Tensor v5_supergroup(torch::Tensor a, torch::Tensor b,
                            torch::Tensor sfa, torch::Tensor sfb,
                            int64_t m, int64_t n, int64_t k,
                            int64_t supergroup) {
  TORCH_CHECK(supergroup >= 1 && supergroup <= n / EPI_OUTPUT_N,
              "supergroup must be in [1, ", n / EPI_OUTPUT_N, "]");
  auto c = torch::empty({m, n}, torch::dtype(torch::kBFloat16).device(a.device()));
  DISPATCH_K(k, launch_v5, a.data_ptr(), b.data_ptr(), sfa.data_ptr(),
             sfb.data_ptr(), c.data_ptr(), m, n,
             static_cast<int>(supergroup));
  return c;
}

torch::Tensor v6(torch::Tensor a, torch::Tensor b, torch::Tensor sfa,
                 torch::Tensor sfb, int64_t m, int64_t n, int64_t k) {
  const int supergroup = pick_supergroup(m, n, k);
  auto c = torch::empty({m, n}, torch::dtype(torch::kBFloat16).device(a.device()));
  DISPATCH_K(k, launch_v6, a.data_ptr(), b.data_ptr(), sfa.data_ptr(), sfb.data_ptr(), c.data_ptr(), m, n, supergroup);
  return c;
}

// _into variants: write into a caller-provided output tensor, avoiding the
// torch::empty() allocation each call -- for isolating CUPTI kernel-gap
// measurements from allocator overhead.
void v5_into(torch::Tensor a, torch::Tensor b, torch::Tensor sfa,
             torch::Tensor sfb, torch::Tensor c, int64_t m, int64_t n, int64_t k) {
  const int supergroup = pick_supergroup(m, n, k);
  DISPATCH_K(k, launch_v5, a.data_ptr(), b.data_ptr(), sfa.data_ptr(), sfb.data_ptr(), c.data_ptr(), m, n, supergroup);
}

void v6_into(torch::Tensor a, torch::Tensor b, torch::Tensor sfa,
             torch::Tensor sfb, torch::Tensor c, int64_t m, int64_t n, int64_t k) {
  const int supergroup = pick_supergroup(m, n, k);
  DISPATCH_K(k, launch_v6, a.data_ptr(), b.data_ptr(), sfa.data_ptr(), sfb.data_ptr(), c.data_ptr(), m, n, supergroup);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("v1", &v1, "v1 1-SM NVFP4 GEMM (returns C [M,N], column-major strides)");
  mod.def("v2", &v2, "v2 2-SM single-barrier NVFP4 GEMM (returns C [M,N], contiguous)");
  mod.def("v3", &v3, "v3 v2 + static grid-stride persistence (returns C [M,N], contiguous)");
  mod.def("v4", &v4, "v4 v3 + stmatrix batch-drain epilogue + tensormap prefetch (returns C [M,N], contiguous)");
  mod.def("v5", &v5, "v5 v4 + supergroup + CLC scheduling (returns C [M,N], contiguous)");
  mod.def("v5_supergroup", &v5_supergroup,
          "v5 with an explicit supergroup width (returns C [M,N], contiguous)");
  mod.def("v6", &v6, "v6 v5 + PDL (returns C [M,N], contiguous)");
  mod.def("v5_into", &v5_into, "v5, writing into a pre-allocated C tensor");
  mod.def("v6_into", &v6_into, "v6, writing into a pre-allocated C tensor");
}
