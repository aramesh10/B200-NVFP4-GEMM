#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <algorithm>
#include <cstdint>

constexpr int BF16_BYTES = 2;

#define DISPATCH_K(k, fn, ...)                        \
  do {                                                \
    if ((k) == 128)        fn<128>(__VA_ARGS__);      \
    else if ((k) == 256)   fn<256>(__VA_ARGS__);      \
    else if ((k) == 512)   fn<512>(__VA_ARGS__);      \
    else if ((k) == 1024)  fn<1024>(__VA_ARGS__);     \
    else if ((k) == 2048)  fn<2048>(__VA_ARGS__);     \
    else if ((k) == 4096)  fn<4096>(__VA_ARGS__);     \
    else if ((k) == 8192)  fn<8192>(__VA_ARGS__);     \
    else if ((k) == 16384) fn<16384>(__VA_ARGS__);    \
    else                   fn<0>(__VA_ARGS__);         \
  } while (0)

inline void init_ab_tmap(CUtensorMap *tmap, void *ptr, uint64_t rows,
                         uint64_t k, uint32_t tile_rows, uint32_t tile_k) {
  constexpr uint32_t RANK = 2;
  uint64_t global_dim[RANK] = {k, rows};
  uint64_t global_strides[RANK - 1] = {k / 2};
  uint32_t box_dim[RANK] = {tile_k, tile_rows};
  uint32_t elem_strides[RANK] = {1, 1};
  cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, RANK,
                         ptr, global_dim, global_strides, box_dim, elem_strides,
                         CU_TENSOR_MAP_INTERLEAVE_NONE,
                         CU_TENSOR_MAP_SWIZZLE_128B,
                         CU_TENSOR_MAP_L2_PROMOTION_NONE,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

inline void init_sf_tmap(CUtensorMap *tmap, void *ptr, uint64_t rows,
                         uint64_t k, uint32_t block_k, uint32_t nblocks) {
  constexpr uint32_t RANK = 3;

  const uint64_t k_groups = (k + 63) / 64;
  uint64_t global_dim[RANK] = {256, 2 * k_groups, (rows + 127) / 128};
  uint64_t global_strides[RANK - 1] = {256, k_groups * 512};
  uint32_t box_dim[RANK] = {256, 2 * (block_k / 64), nblocks};
  uint32_t elem_strides[RANK] = {1, 1, 1};
  cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, RANK,
                         ptr, global_dim, global_strides, box_dim, elem_strides,
                         CU_TENSOR_MAP_INTERLEAVE_NONE,
                         CU_TENSOR_MAP_SWIZZLE_NONE,
                         CU_TENSOR_MAP_L2_PROMOTION_NONE,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

inline void init_c_tmap(CUtensorMap *tmap, void *ptr, uint64_t rows,
                        uint64_t cols, uint32_t tile_rows,
                        uint32_t tile_cols) {
  constexpr uint32_t RANK = 2;
  uint64_t global_dim[RANK] = {cols, rows};
  uint64_t global_strides[RANK - 1] = {cols * BF16_BYTES};
  uint32_t box_dim[RANK] = {tile_cols, tile_rows};
  uint32_t elem_strides[RANK] = {1, 1};
  cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, RANK, ptr,
                         global_dim, global_strides, box_dim, elem_strides,
                         CU_TENSOR_MAP_INTERLEAVE_NONE,
                         CU_TENSOR_MAP_SWIZZLE_NONE,
                         CU_TENSOR_MAP_L2_PROMOTION_NONE,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

inline void init_c_tmap_swizzle_32b(CUtensorMap *tmap, void *ptr,
                                    uint64_t rows, uint64_t cols,
                                    uint32_t tile_rows,
                                    uint32_t tile_cols) {
  constexpr uint32_t RANK = 2;
  uint64_t global_dim[RANK] = {cols, rows};
  uint64_t global_strides[RANK - 1] = {cols * BF16_BYTES};
  uint32_t box_dim[RANK] = {tile_cols, tile_rows};
  uint32_t elem_strides[RANK] = {1, 1};
  cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, RANK, ptr,
                         global_dim, global_strides, box_dim, elem_strides,
                         CU_TENSOR_MAP_INTERLEAVE_NONE,
                         CU_TENSOR_MAP_SWIZZLE_32B,
                         CU_TENSOR_MAP_L2_PROMOTION_NONE,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

inline void init_c_tmap_swizzle_128b(CUtensorMap *tmap, void *ptr,
                                     uint64_t rows, uint64_t cols,
                                     uint32_t tile_rows,
                                     uint32_t tile_cols) {
  constexpr uint32_t RANK = 2;
  uint64_t global_dim[RANK] = {cols, rows};
  uint64_t global_strides[RANK - 1] = {cols * BF16_BYTES};
  uint32_t box_dim[RANK] = {tile_cols, tile_rows};
  uint32_t elem_strides[RANK] = {1, 1};
  const CUresult result =
      cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, RANK,
                             ptr, global_dim, global_strides, box_dim,
                             elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                             CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(result == CUDA_SUCCESS,
              "failed to encode 128B-swizzled C tensor map: ",
              static_cast<int>(result));
}

inline void init_c_tmap_swizzle_128b_3d(CUtensorMap *tmap, void *ptr,
                                        uint64_t rows, uint64_t cols) {
  constexpr uint32_t RANK = 3;
  uint64_t global_dim[RANK] = {64, cols / 64, rows};
  uint64_t global_strides[RANK - 1] = {64 * BF16_BYTES, cols * BF16_BYTES};
  uint32_t box_dim[RANK] = {64, 2, 128};
  uint32_t elem_strides[RANK] = {1, 1, 1};
  const CUresult result =
      cuTensorMapEncodeTiled(tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, RANK,
                             ptr, global_dim, global_strides, box_dim,
                             elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                             CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(result == CUDA_SUCCESS,
              "failed to encode 3D 128B-swizzled C tensor map: ",
              static_cast<int>(result));
}

template <typename Kern, typename... Args>
inline void cluster_launch(Kern kern, dim3 grid, dim3 block, int smem,
                           int cluster_m, int cluster_n, cudaStream_t stream,
                           Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cluster_m;
  attr[0].val.clusterDim.y = cluster_n;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, args...);
}

template <typename Kern>
inline int persistent_clusters(Kern kern, dim3 block, int smem,
                               cudaStream_t stream, int logical_clusters) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(logical_clusters * 2, 1, 1);
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;

  int max_active_clusters = 0;
  cudaOccupancyMaxActiveClusters(&max_active_clusters, kern, &cfg);
  return std::min(logical_clusters, max_active_clusters);
}
