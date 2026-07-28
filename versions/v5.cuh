#pragma once

#include "device_utils.cuh"

template <int K, bool USE_PDL = false>
__global__ __launch_bounds__(128 + 3 * WARP_SIZE)
__cluster_dims__(2, 1, 1)
void v5_kernel(const __grid_constant__ CUtensorMap a_tmap,
               const __grid_constant__ CUtensorMap b_tmap,
               const __grid_constant__ CUtensorMap c_tmap,
               const __grid_constant__ CUtensorMap sfa_tmap,
               const __grid_constant__ CUtensorMap sfb_tmap,
               int m, int n, int supergroup) {
    constexpr int BLOCK_M   = 128;
    constexpr int BLOCK_N   = 128;
    constexpr int BLOCK_K   = 256;
    constexpr int MMA_M     = 2 * BLOCK_M;
    constexpr int MMA_N     = 2 * BLOCK_N;
    constexpr int MMA_K     = 64;
    constexpr int K_ITERS  = BLOCK_K / MMA_K;
    constexpr int NUM_ITERS = K / BLOCK_K;
    constexpr int NUM_STAGES = 5;

    constexpr int MMA_WARP       = 4;
    constexpr int SCALE_TMA_WARP = 5;
    constexpr int TILE_TMA_WARP  = 6;

    constexpr int A_SIZE     = BLOCK_M * BLOCK_K / 2;
    constexpr int B_SIZE     = BLOCK_N * BLOCK_K / 2;
    constexpr int SFA_SIZE   = BLOCK_M * BLOCK_K / 16;
    constexpr int SFB_SIZE   = BLOCK_M * BLOCK_K / 16 * 2;
    constexpr int STAGE_SIZE = A_SIZE + B_SIZE + SFA_SIZE + SFB_SIZE;
    constexpr int TILE_TX    = 2 * (A_SIZE + B_SIZE);
    constexpr int SCALE_TX   = 2 * (SFA_SIZE + SFB_SIZE);

    constexpr int SFA_K_STRIDE     = 4;
    constexpr int SFB_K_STRIDE     = 8;
    constexpr int SFA_STAGE_STRIDE = K_ITERS * SFA_K_STRIDE;
    constexpr int SFB_STAGE_STRIDE = K_ITERS * SFB_K_STRIDE;
    constexpr int SFA_TMEM         = MMA_N;
    constexpr int SFB_TMEM         = SFA_TMEM + NUM_STAGES * SFA_STAGE_STRIDE;
    constexpr int TMEM_COLS        = MMA_N * 2;

    constexpr int EPI_TILE_N = 128;
    constexpr int EPI_ITERS  = MMA_N / EPI_TILE_N;

    constexpr uint32_t I_DESC = (1U << 7U) |
                                (1U << 10U) |
                                ((uint32_t)MMA_N >> 3U << 17U) |
                                ((uint32_t)MMA_M >> 7U << 27U);

    const int  tid       = threadIdx.x;
    const int  warp      = tid / WARP_SIZE;
    const int  peer_x    = static_cast<int>(cluster_ctaid_x());
    const bool is_leader = (peer_x == 0);

    const int cluster_idx  = static_cast<int>(blockIdx.x) / 2;
    const int num_m        = m / MMA_M;
    const int num_n        = n / MMA_N;
    const int num_tiles    = num_m * num_n;

    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));

    __shared__ int64_t mbar[NUM_STAGES * 3 + 2 + 3 * CLC_DEPTH];
    const int tile_mbar     = static_cast<int>(__cvta_generic_to_shared(mbar));
    const int scale_mbar    = tile_mbar + NUM_STAGES * 8;
    const int mma_mbar      = scale_mbar + NUM_STAGES * 8;
    const int tmem_done  = mma_mbar + NUM_STAGES * 8;
    const int tmem_empty = tmem_done + 8;
    const int schedule_arrived_mbar  = tmem_empty + 8;
    const int schedule_finished_mbar = schedule_arrived_mbar + CLC_DEPTH * 8;
    const int schedule_ready_mbar    = schedule_finished_mbar + CLC_DEPTH * 8;

    __shared__ __align__(16) clc_handle schedule_handle[CLC_DEPTH];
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
        mbar_init(tmem_empty, 2);
        #pragma unroll
        for (int s = 0; s < CLC_DEPTH; ++s) {
            mbar_init(schedule_arrived_mbar + s * 8, 1);

            mbar_init(schedule_finished_mbar + s * 8, 7);
            mbar_init(schedule_ready_mbar + s * 8, 1);
        }
        mbar_fence_init();
    }
    if (warp == MMA_WARP) tmem_alloc<2, TMEM_COLS>(smem);
    cluster_sync();

    if (warp == TILE_TMA_WARP && elect_sync()) {
        if constexpr (USE_PDL) pdl_wait();
        int tile_id = cluster_idx;
        int tile_idx = 0;
        while (tile_id < num_tiles) {
            const int clc_slot  = tile_idx % CLC_DEPTH;
            const int clc_phase = (tile_idx / CLC_DEPTH) & 1;

            mbar_arrive_tx(schedule_arrived_mbar + clc_slot * 8,
                           static_cast<int>(sizeof(clc_handle)));
            if (is_leader) {
                if (tile_idx >= CLC_DEPTH)
                    mbar_wait_cluster(schedule_finished_mbar + clc_slot * 8,
                                      ((tile_idx / CLC_DEPTH) - 1) & 1);
                mbar_wait_cluster(schedule_ready_mbar + clc_slot * 8,
                                  clc_phase);
                clc_schedule(&schedule_handle[clc_slot],
                             schedule_arrived_mbar + clc_slot * 8);
            } else {
                mbar_arrive_cluster_to(schedule_ready_mbar + clc_slot * 8, 0);
            }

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
                tma_load_2d<2>(a_smem, &a_tmap, iter_k * BLOCK_K, tile_m,
                               tile_mbar + stage * 8);
                tma_load_2d<2>(b_smem, &b_tmap, iter_k * BLOCK_K, tile_n,
                               tile_mbar + stage * 8);
            }

            tile_id = clc_next_tile(tile_idx, schedule_arrived_mbar,
                                    schedule_finished_mbar, schedule_handle);
            if (tile_id < 0) break;
            ++tile_idx;
        }
    }
    else if (warp == SCALE_TMA_WARP && elect_sync()) {
        if constexpr (USE_PDL) pdl_wait();
        constexpr int SF_Y_STRIDE = 2 * K_ITERS;
        int tile_id = cluster_idx;
        int tile_idx = 0;
        while (tile_id < num_tiles) {
            int m_idx, n_idx;
            tile_coords(tile_id, num_m, num_n, supergroup, m_idx, n_idx);

            const int sfa_row = m_idx * 2 + peer_x;
            const int sfb_row = n_idx * 2;

            for (int iter_k = 0; iter_k < NUM_ITERS; ++iter_k) {
                const int g     = tile_idx * NUM_ITERS + iter_k;
                const int stage = g % NUM_STAGES;
                const int sfa_smem = smem + stage * STAGE_SIZE + A_SIZE + B_SIZE;
                if (g >= NUM_STAGES) mbar_wait(mma_mbar + stage * 8, (g / NUM_STAGES - 1) & 1);
                if (is_leader) mbar_arrive_tx(scale_mbar + stage * 8, SCALE_TX);
                tma_load_3d<2>(sfa_smem,
                               &sfa_tmap,
                               0,
                               SF_Y_STRIDE * iter_k,
                               sfa_row,
                               scale_mbar + stage * 8);
                tma_load_3d_multicast<2>(
                    sfa_smem + SFA_SIZE + peer_x * SFA_SIZE,
                    &sfb_tmap,
                    0,
                    SF_Y_STRIDE * iter_k,
                    sfb_row + peer_x,
                    scale_mbar + stage * 8,
                    0x3);
            }

            tile_id = clc_next_tile(tile_idx, schedule_arrived_mbar,
                                    schedule_finished_mbar, schedule_handle);
            if (tile_id < 0) break;
            ++tile_idx;
        }
    }
    else if (warp == MMA_WARP && is_leader && elect_sync()) {
        constexpr int ROW_STRIDE = BLOCK_K * num_bits<nvfp4>() / 8;
        constexpr int SF_DESC_K_STRIDE   = (SFA_SIZE / K_ITERS) >> 4;
        constexpr int SFB_HALF_DESC_SIZE = SFA_SIZE >> 4;
        int tile_id = cluster_idx;
        int tile_idx = 0;
        while (tile_id < num_tiles) {
            if (tile_idx > 0) {
                mbar_wait_cluster(tmem_empty, (tile_idx + 1) & 1);
                tmem_fence();
            }
            for (int iter_k = 0; iter_k < NUM_ITERS; ++iter_k) {
                const int g      = tile_idx * NUM_ITERS + iter_k;
                const int stage  = g % NUM_STAGES;
                const int phase  = (g / NUM_STAGES) & 1;

                const int a_smem = smem + stage * STAGE_SIZE;
                const int b_smem = smem + stage * STAGE_SIZE + A_SIZE;
                const int sfa_tmem   = SFA_TMEM + stage * SFA_STAGE_STRIDE;
                const int sfb_tmem_1 = SFB_TMEM + stage * SFB_STAGE_STRIDE;
                const int sfb_tmem_2 = SFB_TMEM + stage * SFB_STAGE_STRIDE + SFA_K_STRIDE;

                const uint64_t sf_desc = make_sf_desc(b_smem + B_SIZE);

                mbar_wait_cluster(scale_mbar + stage * 8, phase);

                #pragma unroll
                for (int k = 0; k < K_ITERS; ++k) {
                    const int sfa_taddr     = sfa_tmem   + k * SFA_K_STRIDE;
                    const int sfb_taddr_1   = sfb_tmem_1 + k * SFB_K_STRIDE;
                    const int sfb_taddr_2   = sfb_tmem_2 + k * SFB_K_STRIDE;

                    const uint64_t sfa_sdesc    = sf_desc + k * SF_DESC_K_STRIDE;
                    const uint64_t sfb_sdesc_1  = sf_desc + k * SF_DESC_K_STRIDE + 1 * SFB_HALF_DESC_SIZE;
                    const uint64_t sfb_sdesc_2  = sf_desc + k * SF_DESC_K_STRIDE + 2 * SFB_HALF_DESC_SIZE;

                    tcgen05_cp<2>(sfa_taddr, sfa_sdesc);
                    tcgen05_cp<2>(sfb_taddr_1, sfb_sdesc_1);
                    tcgen05_cp<2>(sfb_taddr_2, sfb_sdesc_2);
                }

                mbar_wait_cluster(tile_mbar + stage * 8, phase);

                #pragma unroll
                for (int k = 0; k < K_ITERS; ++k) {
                    tcgen05_mma<2>(make_ab_desc(a_smem + (k / 4) * BLOCK_M * ROW_STRIDE + (k % 4) * 32),
                                   make_ab_desc(b_smem + (k / 4) * BLOCK_N * ROW_STRIDE + (k % 4) * 32),
                                   I_DESC,
                                   sfa_tmem   + k * SFA_K_STRIDE,
                                   sfb_tmem_1 + k * SFB_K_STRIDE,
                                   (iter_k == 0 && k == 0) ? 0 : 1);
                }
                tcgen05_commit<2>(mma_mbar + stage * 8);
            }
            tcgen05_commit<2>(tmem_done);

            tile_id = clc_next_tile(tile_idx, schedule_arrived_mbar,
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

            mbar_wait_cluster(tmem_done, tile_idx & 1);
            tmem_fence();

            float tmp[EPI_ITERS][2][2][32];
            #pragma unroll
            for (int f = 0; f < EPI_ITERS; ++f)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int blk = 0; blk < 2; ++blk)
                        tcgen05_ld_16x256bx8(&tmp[f][h][blk][0],
                                             tmem_row + h * 16,
                                             f * EPI_TILE_N + blk * 64);
            tmem_wait_ld();
            tmem_fence_before();
            bar_sync(1, BLOCK_M);
            if (store_leader) mbar_arrive_cluster_to(tmem_empty, 0);

            uint32_t bfr[EPI_ITERS][2][2][8][2];
            #pragma unroll
            for (int f = 0; f < EPI_ITERS; ++f)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int blk = 0; blk < 2; ++blk)
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float* q = &tmp[f][h][blk][4 * k];
                            bfr[f][h][blk][k][0] = cvt_bf16x2(q[1], q[0]);
                            bfr[f][h][blk][k][1] = cvt_bf16x2(q[3], q[2]);
                        }

            const int sm_m = (tid & 31) >> 3;
            const int sm_r = tid & 7;
            #pragma unroll
            for (int f = 0; f < EPI_ITERS; ++f) {
                if (f > 0) {
                    if (store_leader) tma_store_wait<0>();
                    bar_sync(1, BLOCK_M);
                }

                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int blk = 0; blk < 2; ++blk)
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int k   = 2 * p + (sm_m >> 1);
                            const int row = (warp << 5) + (h << 4)
                                          + ((sm_m & 1) << 3) + sm_r;
                            const int addr = out_smem + blk * BLOCK_M * 128
                                           + row * 128 + ((k ^ (row & 7)) << 4);
                            stmatrix_x4(addr,
                                        bfr[f][h][blk][2 * p][0],
                                        bfr[f][h][blk][2 * p][1],
                                        bfr[f][h][blk][2 * p + 1][0],
                                        bfr[f][h][blk][2 * p + 1][1]);
                        }

                tma_store_fence();
                bar_sync(1, BLOCK_M);

                if (store_leader) {
                    tma_store_2d(out_smem, &c_tmap,
                                 off_n + f * EPI_TILE_N, off_m);
                    tma_store_2d(out_smem + BLOCK_M * 128, &c_tmap,
                                 off_n + f * EPI_TILE_N + 64, off_m);
                    tma_store_commit();
                }
            }
            if (store_leader) tma_store_wait<0>();
            bar_sync(1, BLOCK_M);

            if (store_leader) {
                const int clc_slot  = tile_idx % CLC_DEPTH;
                const int clc_phase = (tile_idx / CLC_DEPTH) & 1;
                mbar_wait_cluster(schedule_arrived_mbar + clc_slot * 8,
                                  clc_phase);
                const clc_result next = clc_query(&schedule_handle[clc_slot]);
                epi_next_valid = static_cast<int>(next.success);
                epi_next_tile  = static_cast<int>(next.x) / 2;
                mbar_arrive_cluster_to(schedule_finished_mbar + clc_slot * 8, 0);
            }
            bar_sync(2, BLOCK_M);
            const int has_next  = epi_next_valid;
            const int next_tile = epi_next_tile;
            bar_sync(2, BLOCK_M);
            if (!has_next) break;
            tile_id = next_tile;
            ++tile_idx;
        }
        if constexpr (USE_PDL) {
            if (store_leader) pdl_arrive();
        }
    }

    __syncthreads();
    cluster_sync();
    if (warp == MMA_WARP) tmem_dealloc<2, TMEM_COLS>(0);
}
