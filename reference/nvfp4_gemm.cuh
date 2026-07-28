#pragma once

#include "device_utils.cuh"

constexpr int CLC_DEPTH = 3;

template <int CTA_COUNT>
__device__ __forceinline__ void schedule_issue(int tile_idx, bool is_leader,
                                               int arrived_mbar,
                                               int finished_mbar,
                                               int ready_mbar,
                                               uint4* handles) {
    const int slot = tile_idx % CLC_DEPTH;
    const int offset = slot * 8;
    const int phase = (tile_idx / CLC_DEPTH) & 1;
    mbar_arrive_tx(arrived_mbar + offset, sizeof(uint4));
    if (!is_leader) {
        mbar_arrive_cluster_to(ready_mbar + offset, 0);
        return;
    }
    if (tile_idx >= CLC_DEPTH)
        mbar_wait_cluster(finished_mbar + offset, phase ^ 1);
    if constexpr (CTA_COUNT == 2)
        mbar_wait_cluster(ready_mbar + offset, phase);
    clc_schedule(&handles[slot], arrived_mbar + offset);
}

template <int CTA_COUNT, bool USE_CLC>
__device__ __forceinline__ int next_tile(int tile_id, int tile_idx,
                                         int num_clusters,
                                         int arrived_mbar, int finished_mbar,
                                         uint4* handles) {
    if constexpr (USE_CLC) {
        const int slot  = tile_idx % CLC_DEPTH;
        const int phase = (tile_idx / CLC_DEPTH) & 1;
        mbar_wait_cluster(arrived_mbar + slot * 8, phase);
        const uint4 next = clc_query(&handles[slot]);
        mbar_arrive_cluster_to(finished_mbar + slot * 8, 0);
        return next.x ? static_cast<int>(next.y) / CTA_COUNT : -1;
    } else {
        return tile_id + num_clusters;
    }
}

template <int CTA_COUNT,
          bool USE_CLC = false,
          int _MMA_N = 256,
          bool SWAP_AB = false>
__global__ __launch_bounds__(128 + 3 * WARP_SIZE)
void nvfp4_gemm_kernel(const __grid_constant__ CUtensorMap a_tmap,
                       const __grid_constant__ CUtensorMap b_tmap,
                       const __grid_constant__ CUtensorMap c_tmap,
                       const __grid_constant__ CUtensorMap sfa_tmap,
                       const __grid_constant__ CUtensorMap sfb_tmap,
                       uint16_t* c,
                       int m, int n, int k,
                       int supergroup) {

    constexpr int MMA_M      = CTA_COUNT * 128;
    constexpr int MMA_N      = _MMA_N;
    constexpr int MMA_K      = 64;

    constexpr int BLOCK_M    = 128;
    constexpr int BLOCK_N    = _MMA_N / CTA_COUNT;
    constexpr int BLOCK_K    = 256;

    constexpr int K_ITERS    = BLOCK_K / MMA_K;
    constexpr int NUM_STAGES = (CTA_COUNT == 1) ? 3 : 5;
    const int NUM_ITERS = (k + BLOCK_K - 1) / BLOCK_K;

    constexpr int MMA_WARP       = 4;
    constexpr int SCALE_TMA_WARP = 5;
    constexpr int TILE_TMA_WARP  = 6;

    constexpr int A_SIZE     = BLOCK_M * BLOCK_K / 2;
    constexpr int B_SIZE     = BLOCK_N * BLOCK_K / 2;
    constexpr int SFA_SIZE   = BLOCK_M * BLOCK_K / 16;
    constexpr int SF_N_BLOCKS = (_MMA_N + 127) / 128;
    constexpr int SFB_SIZE   = SFA_SIZE * SF_N_BLOCKS;
    constexpr int STAGE_SIZE = A_SIZE + B_SIZE + SFA_SIZE + SFB_SIZE;
    constexpr int TILE_TX    = CTA_COUNT * (A_SIZE + B_SIZE);
    constexpr int SCALE_TX   = CTA_COUNT * (SFA_SIZE + SFB_SIZE);

    constexpr int SFA_K_STRIDE     = 4;
    constexpr int SFB_K_STRIDE     = 4 * SF_N_BLOCKS;
    constexpr int SFA_STAGE_STRIDE = K_ITERS * SFA_K_STRIDE;
    constexpr int SFB_STAGE_STRIDE = K_ITERS * SFB_K_STRIDE;
    constexpr int SCALE_STAGE_COLS = SFA_STAGE_STRIDE + SFB_STAGE_STRIDE;
    constexpr int SIDE_COLS        = ((MMA_N + 127) / 128) * 128;
    constexpr int TMEM_COLS        = 512;

    constexpr int EPI_TILE_N = 128;
    constexpr int EPI_ITERS  = (MMA_N + EPI_TILE_N - 1) / EPI_TILE_N;
    constexpr int LAST_EPI_N = MMA_N - (EPI_ITERS - 1) * EPI_TILE_N;

    constexpr uint32_t I_DESC = (1U << 7U) |
                                (1U << 10U) |
                                ((uint32_t)MMA_N >> 3U << 17U) |
                                ((uint32_t)MMA_M >> 7U << 27U);

    const int  tid       = threadIdx.x;
    const int  warp      = tid / WARP_SIZE;
    const int  peer_x    = static_cast<int>(cluster_ctaid_x());
    const bool is_leader = (peer_x == 0);

    const int cluster_idx  = static_cast<int>(blockIdx.x) / CTA_COUNT;
    const int num_clusters = static_cast<int>(gridDim.x) / CTA_COUNT;
    const int num_m        = (m + MMA_M - 1) / MMA_M;
    const int num_n        = (n + MMA_N - 1) / MMA_N;
    const int num_tiles    = num_m * num_n;

    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));

    __shared__ int64_t mbar[NUM_STAGES * 3 + 3
                            + (USE_CLC ? 3 * CLC_DEPTH : 0)];
    const int tile_mbar     = static_cast<int>(__cvta_generic_to_shared(mbar));
    const int scale_mbar    = tile_mbar + NUM_STAGES * 8;
    const int mma_mbar      = scale_mbar + NUM_STAGES * 8;
    const int tmem_done  = mma_mbar + NUM_STAGES * 8;
    const int tmem_empty = tmem_done + 8;
    const int schedule_arrived_mbar  = tmem_empty + 2 * 8;
    const int schedule_finished_mbar = schedule_arrived_mbar + CLC_DEPTH * 8;
    const int schedule_ready_mbar    = schedule_finished_mbar + CLC_DEPTH * 8;

    __shared__ __align__(16) uint4 schedule_handle[CLC_DEPTH];
    __shared__ int epi_next_tile;
    __shared__ int epi_next_valid;

    if (tid == 0) {
        prefetch_tensormap(&a_tmap);
        prefetch_tensormap(&b_tmap);
        prefetch_tensormap(&c_tmap);
        prefetch_tensormap(&sfa_tmap);
        prefetch_tensormap(&sfb_tmap);
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init(tile_mbar + s * 8, 1);
            mbar_init(scale_mbar + s * 8, 1);
            mbar_init(mma_mbar + s * 8, 1);
        }
        mbar_init(tmem_done, 1);
        mbar_init(tmem_empty + 0 * 8, CTA_COUNT);
        mbar_init(tmem_empty + 1 * 8, CTA_COUNT);
        if constexpr (USE_CLC) {
            #pragma unroll
            for (int s = 0; s < CLC_DEPTH; ++s) {
                mbar_init(schedule_arrived_mbar + s * 8, 1);
                mbar_init(schedule_finished_mbar + s * 8, 3 * CTA_COUNT + 1);
                mbar_init(schedule_ready_mbar + s * 8, 1);
            }
        }
        mbar_fence_init();
    }

    if (warp == MMA_WARP)           tmem_alloc<CTA_COUNT, TMEM_COLS>(smem);
    if constexpr (CTA_COUNT == 2)    cluster_sync();
    else                            __syncthreads();
    if (tid == 0) pdl_arrive();

    if (warp == TILE_TMA_WARP && elect_sync()) {
        int tile_id = cluster_idx;
        int tile_idx = 0;
        while (tile_id < num_tiles) {
            if constexpr (USE_CLC)
                schedule_issue<CTA_COUNT>(tile_idx, is_leader, schedule_arrived_mbar,
                               schedule_finished_mbar, schedule_ready_mbar,
                               schedule_handle);

            int m_idx, n_idx;
            tile_coords(tile_id, num_m, num_n, supergroup, m_idx, n_idx);
            const int tile_m = m_idx * MMA_M + peer_x * BLOCK_M;
            const int tile_n = n_idx * MMA_N + peer_x * BLOCK_N;
            for (int iter_k = 0; iter_k < NUM_ITERS; ++iter_k) {
                const int g     = tile_idx * NUM_ITERS + iter_k;
                const int stage = g % NUM_STAGES;
                const int a_smem = smem + stage * STAGE_SIZE;
                const int b_smem = a_smem + A_SIZE;
                if (g >= NUM_STAGES) mbar_wait(mma_mbar + stage * 8, (g / NUM_STAGES - 1) & 1);
                if (is_leader) mbar_arrive_tx(tile_mbar + stage * 8, TILE_TX);
                tma_load_2d<CTA_COUNT>(a_smem, &a_tmap, iter_k * BLOCK_K, tile_m,
                                      tile_mbar + stage * 8);
                tma_load_2d<CTA_COUNT>(b_smem, &b_tmap, iter_k * BLOCK_K, tile_n,
                                      tile_mbar + stage * 8);
            }

            tile_id = next_tile<CTA_COUNT, USE_CLC>(
                tile_id, tile_idx, num_clusters, schedule_arrived_mbar,
                schedule_finished_mbar, schedule_handle);
            if (tile_id < 0) break;
            ++tile_idx;
        }
    }
    else if (warp == SCALE_TMA_WARP && elect_sync()) {
        constexpr int SF_Y_STRIDE = 2 * K_ITERS;
        int tile_id = cluster_idx;
        int tile_idx = 0;
        while (tile_id < num_tiles) {
            int m_idx, n_idx;
            tile_coords(tile_id, num_m, num_n, supergroup, m_idx, n_idx);

            const int sfa_row = m_idx * CTA_COUNT + peer_x;
            const int sfb_row = n_idx * SF_N_BLOCKS;

            for (int iter_k = 0; iter_k < NUM_ITERS; ++iter_k) {
                const int g     = tile_idx * NUM_ITERS + iter_k;
                const int stage = g % NUM_STAGES;
                const int sfa_smem = smem + stage * STAGE_SIZE + A_SIZE + B_SIZE;
                if (g >= NUM_STAGES) mbar_wait(mma_mbar + stage * 8, (g / NUM_STAGES - 1) & 1);
                if (is_leader) mbar_arrive_tx(scale_mbar + stage * 8, SCALE_TX);
                tma_load_3d<CTA_COUNT>(sfa_smem, &sfa_tmap,
                                      0, SF_Y_STRIDE * iter_k, sfa_row,
                                      scale_mbar + stage * 8);
                if constexpr (CTA_COUNT == 2 && SF_N_BLOCKS == 2) {
                    tma_load_3d_multicast<2>(sfa_smem + SFA_SIZE + peer_x * SFA_SIZE,
                                             &sfb_tmap,
                                             0, SF_Y_STRIDE * iter_k,
                                             sfb_row + peer_x,
                                             scale_mbar + stage * 8,
                                             0x3);
                } else {
                    tma_load_3d<CTA_COUNT>(sfa_smem + SFA_SIZE, &sfb_tmap,
                                          0, SF_Y_STRIDE * iter_k, sfb_row,
                                          scale_mbar + stage * 8);
                }
            }

            tile_id = next_tile<CTA_COUNT, USE_CLC>(
                tile_id, tile_idx, num_clusters, schedule_arrived_mbar,
                schedule_finished_mbar, schedule_handle);
            if (tile_id < 0) break;
            ++tile_idx;
        }
    }
    else if (warp == MMA_WARP && is_leader && elect_sync()) {
        constexpr int ROW_STRIDE = BLOCK_K / 2;
        constexpr int SF_DESC_K_STRIDE   = (SFA_SIZE / K_ITERS) >> 4;
        constexpr int SFB_HALF_DESC_SIZE = SFA_SIZE >> 4;
        int tile_id = cluster_idx;
        int tile_idx = 0;
        while (tile_id < num_tiles) {
            const int acc_base = (tile_idx & 1) * SIDE_COLS;
            const int sf_base  = (_MMA_N > 128) ? (acc_base ^ SIDE_COLS)
                                                  : 2 * SIDE_COLS;
            if constexpr (_MMA_N <= 128) {
                if (tile_idx >= 2) {
                    mbar_wait_cluster(tmem_empty, tile_idx & 1);
                    tmem_fence();
                }
            }
            int sf_half_ready_mask = 0;
            for (int iter_k = 0; iter_k < NUM_ITERS; ++iter_k) {
                const int g       = tile_idx * NUM_ITERS + iter_k;
                const int stage   = g % NUM_STAGES;
                const int phase   = (g / NUM_STAGES) & 1;
                const int sf_slot = iter_k % NUM_STAGES;

                const int a_smem = smem + stage * STAGE_SIZE;
                const int b_smem = smem + stage * STAGE_SIZE + A_SIZE;
                const int stage_sf_base = sf_base + sf_slot * SCALE_STAGE_COLS;
                const int sfa_tmem   = stage_sf_base;
                const int sfb_tmem_1 = stage_sf_base + SFA_STAGE_STRIDE;
                const int sfb_tmem_2 = sfb_tmem_1 + SFA_K_STRIDE;

                const uint64_t sf_desc = make_sf_desc(b_smem + B_SIZE);

                mbar_wait_cluster(scale_mbar + stage * 8, phase);
                if constexpr (_MMA_N > 128) {
                    const int sf_slot_end = (sf_slot + 1) * SCALE_STAGE_COLS;
                    const int sf_half = (sf_slot_end <= EPI_TILE_N) ? 0 : 1;
                    if ((sf_half_ready_mask & (1 << sf_half)) == 0) {
                        if (tile_idx > 0) {
                            mbar_wait_cluster(tmem_empty + sf_half * 8, (tile_idx + 1) & 1);
                            tmem_fence();
                        }
                        sf_half_ready_mask |= (1 << sf_half);
                    }
                }

                #pragma unroll
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    const int sfa_taddr   = sfa_tmem   + ki * SFA_K_STRIDE;
                    const int sfb_taddr_1 = sfb_tmem_1 + ki * SFB_K_STRIDE;
                    const int sfb_taddr_2 = sfb_tmem_2 + ki * SFB_K_STRIDE;

                    const uint64_t sfa_sdesc   = sf_desc + ki * SF_DESC_K_STRIDE;
                    const uint64_t sfb_sdesc_1 = sf_desc + ki * SF_DESC_K_STRIDE + 1 * SFB_HALF_DESC_SIZE;
                    const uint64_t sfb_sdesc_2 = sf_desc + ki * SF_DESC_K_STRIDE + 2 * SFB_HALF_DESC_SIZE;

                    tcgen05_cp<CTA_COUNT>(sfa_taddr, sfa_sdesc);
                    tcgen05_cp<CTA_COUNT>(sfb_taddr_1, sfb_sdesc_1);
                    if constexpr (_MMA_N > 128)
                        tcgen05_cp<CTA_COUNT>(sfb_taddr_2, sfb_sdesc_2);
                }

                mbar_wait_cluster(tile_mbar + stage * 8, phase);

                #pragma unroll
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    tcgen05_mma<CTA_COUNT>(acc_base,
                                   make_ab_desc(a_smem + (ki / 4) * BLOCK_M * ROW_STRIDE + (ki % 4) * 32),
                                   make_ab_desc(b_smem + (ki / 4) * BLOCK_N * ROW_STRIDE + (ki % 4) * 32),
                                   I_DESC,
                                   sfa_tmem   + ki * SFA_K_STRIDE,
                                   sfb_tmem_1 + ki * SFB_K_STRIDE,
                                   (iter_k == 0 && ki == 0) ? 0 : 1);
                }
                tcgen05_commit<CTA_COUNT>(mma_mbar + stage * 8);
            }
            tcgen05_commit<CTA_COUNT>(tmem_done);

            tile_id = next_tile<CTA_COUNT, USE_CLC>(
                tile_id, tile_idx, num_clusters, schedule_arrived_mbar,
                schedule_finished_mbar, schedule_handle);
            if (tile_id < 0) break;
            ++tile_idx;
        }
    }
    else if (warp < 4) {
        const int out_smem = smem + NUM_STAGES * STAGE_SIZE;
        const int tmem_row = peer_x * BLOCK_M + warp * WARP_SIZE;
        const bool store_leader = (warp == 0) && elect_sync();

        int tile_id = cluster_idx;
        int tile_idx = 0;
        while (tile_id < num_tiles) {
            int m_idx, n_idx;
            tile_coords(tile_id, num_m, num_n, supergroup, m_idx, n_idx);
            const int off_m = m_idx * MMA_M + peer_x * BLOCK_M;
            const int off_n = n_idx * MMA_N;
            const bool direct_store = SWAP_AB
                ? (n % 8 != 0)
                : (m % 8 != 0) || (off_m + BLOCK_M > m) ||
                  (off_n + MMA_N > n);

            mbar_wait_cluster(tmem_done, tile_idx & 1);
            tmem_fence();
            const int acc_base = (tile_idx & 1) * SIDE_COLS;

            float tmp[EPI_ITERS][EPI_TILE_N];
            #pragma unroll
            for (int f = 0; f < EPI_ITERS; ++f) {
                const int tmem_col = acc_base + f * EPI_TILE_N;
                tcgen05_ld_32x32bx64(&tmp[f][0],  tmem_row, tmem_col);
                tcgen05_ld_32x32bx64(&tmp[f][64], tmem_row, tmem_col + 64);
                tmem_wait_ld();

                tmem_fence_before();
                bar_sync(1, BLOCK_M);
                if (store_leader)
                    mbar_arrive_cluster_to(tmem_empty + f * 8, 0);
            }

            uint16_t tmp_bf[EPI_ITERS][EPI_TILE_N];
            #pragma unroll
            for (int f = 0; f < EPI_ITERS; ++f)
                #pragma unroll
                for (int i = 0; i < EPI_TILE_N; ++i)
                    asm("cvt.rn.bf16.f32 %0, %1;"
                        : "=h"(tmp_bf[f][i]) : "f"(tmp[f][i]));

            if constexpr (SWAP_AB) {
                if (tile_idx == 0) {
                    if (store_leader) pdl_wait();
                    bar_sync(1, BLOCK_M);
                }
            }

            #pragma unroll
            for (int f = 0; f < EPI_ITERS; ++f) {
                constexpr bool HAS_SHORT_TAIL =
                    EPI_ITERS > 1 && LAST_EPI_N < EPI_TILE_N;
                const bool direct_fragment =
                    direct_store || (HAS_SHORT_TAIL && f + 1 == EPI_ITERS);
                if (f > 0) {
                    if (!direct_store && store_leader) tma_store_wait<0>();
                    bar_sync(1, BLOCK_M);
                }

                if (direct_fragment) {

                    const int global_m = off_m + tid;
                    if (global_m < m) {
                        const int frag_n = (f + 1 == EPI_ITERS)
                            ? LAST_EPI_N : EPI_TILE_N;
                        #pragma unroll
                        for (int i = 0; i < EPI_TILE_N; ++i) {
                            const int global_n = off_n + f * EPI_TILE_N + i;
                            if (i < frag_n && global_n < n) {
                                if constexpr (SWAP_AB)
                                    c[global_m * n + global_n] = tmp_bf[f][i];
                                else
                                    c[global_n * m + global_m] = tmp_bf[f][i];
                            }
                        }
                    }
                    bar_sync(1, BLOCK_M);
                } else {
                    if constexpr (SWAP_AB) {
                        constexpr int FRAG_N = (EPI_ITERS == 1)
                            ? LAST_EPI_N : EPI_TILE_N;
                        const int frag_n = (f + 1 == EPI_ITERS)
                            ? LAST_EPI_N : EPI_TILE_N;
                        #pragma unroll
                        for (int i = 0; i < FRAG_N; ++i)
                            if (i < frag_n)
                                st_shared_u16(
                                    out_smem + (tid * frag_n + i) *
                                                   (int)sizeof(uint16_t),
                                    tmp_bf[f][i]);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < EPI_TILE_N; ++i)
                            st_shared_u16(
                                out_smem + (i * BLOCK_M + tid) *
                                               (int)sizeof(uint16_t),
                                tmp_bf[f][i]);
                    }

                    tma_store_fence();
                    bar_sync(1, BLOCK_M);

                    if (store_leader) {
                        if constexpr (!SWAP_AB) {
                            if (tile_idx == 0 && f == 0) pdl_wait();
                        }
                        if constexpr (SWAP_AB)
                            tma_store_2d(out_smem, &c_tmap,
                                         off_n + f * EPI_TILE_N, off_m);
                        else
                            tma_store_2d(out_smem, &c_tmap, off_m,
                                         off_n + f * EPI_TILE_N);
                        tma_store_commit();
                    }
                }
            }
            constexpr bool LAST_USES_TMA =
                EPI_ITERS == 1 || LAST_EPI_N == EPI_TILE_N;
            if (!direct_store && LAST_USES_TMA && store_leader)
                tma_store_wait<0>();
            bar_sync(1, BLOCK_M);

            if constexpr (USE_CLC) {
                if (store_leader) {
                    const int slot  = tile_idx % CLC_DEPTH;
                    const int phase = (tile_idx / CLC_DEPTH) & 1;
                    mbar_wait_cluster(schedule_arrived_mbar + slot * 8, phase);
                    const uint4 next = clc_query(&schedule_handle[slot]);
                    epi_next_valid = static_cast<int>(next.x);
                    epi_next_tile = static_cast<int>(next.y) / CTA_COUNT;
                    mbar_arrive_cluster_to(
                        schedule_finished_mbar + slot * 8, 0);
                }
                bar_sync(2, BLOCK_M);
                const int has_next = epi_next_valid;
                const int stolen   = epi_next_tile;
                bar_sync(2, BLOCK_M);
                if (!has_next) break;
                tile_id = stolen;
            } else {
                tile_id += num_clusters;
            }
            ++tile_idx;
        }
    }

    __syncthreads();
    if constexpr (CTA_COUNT == 2) cluster_sync();
    else                         __syncthreads();
    if (warp == MMA_WARP) tmem_dealloc<CTA_COUNT, TMEM_COLS>(0);
}
