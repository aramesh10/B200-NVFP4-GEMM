#pragma once

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>

constexpr int BF16_BYTES = 2;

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
