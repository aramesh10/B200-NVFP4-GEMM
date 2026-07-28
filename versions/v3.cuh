#pragma once

#include "device_utils.cuh"

template <int K>
__global__ __launch_bounds__(128 + 3 * WARP_SIZE)
__cluster_dims__(2, 1, 1)
void v3_kernel(const __grid_constant__ CUtensorMap a_tmap,
               const __grid_constant__ CUtensorMap b_tmap,
               const __grid_constant__ CUtensorMap c_tmap,
               const __grid_constant__ CUtensorMap sfa_tmap,
               const __grid_constant__ CUtensorMap sfb_tmap,
               int m, int n) {
    constexpr int BLOCK_M   = 128;
    constexpr int BLOCK_N   = 128;
    constexpr int BLOCK_K   = 256;
    constexpr int MMA_M     = 2 * BLOCK_M;
    constexpr int MMA_N     = 2 * BLOCK_N;
    constexpr int MMA_K     = 64;
    constexpr int K_ITERS   = BLOCK_K / MMA_K;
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

    constexpr int EPI_WARPS  = 4;
    constexpr int EPI_ROWS   = 32;
    constexpr int EPI_TILE_N = 64;
    constexpr int EPI_BUFS   = 2;
    constexpr int EPI_ITERS  = MMA_N / EPI_TILE_N;
    constexpr int EPI_BYTES  = EPI_ROWS * EPI_TILE_N * (int)sizeof(bfloat16_t);

    constexpr uint32_t I_DESC = (1U << 7U) |
                                (1U << 10U) |
                                ((uint32_t)MMA_N >> 3U << 17U) |
                                ((uint32_t)MMA_M >> 7U << 27U);

    const int  tid       = threadIdx.x;
    const int  warp      = tid / WARP_SIZE;
    const int  lane      = tid % WARP_SIZE;
    const int  peer_x    = static_cast<int>(cluster_ctaid_x());
    const bool is_leader = (peer_x == 0);

    const int cluster_idx  = static_cast<int>(blockIdx.x) / 2;
    const int num_clusters = static_cast<int>(gridDim.x) / 2;
    const int num_m        = m / MMA_M;
    const int num_n        = n / MMA_N;
    const int num_tiles    = num_m * num_n;

    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));

    __shared__ int64_t mbar[NUM_STAGES * 3 + 2];
    const int tile_mbar     = static_cast<int>(__cvta_generic_to_shared(mbar));
    const int scale_mbar    = tile_mbar + NUM_STAGES * 8;
    const int mma_mbar      = scale_mbar + NUM_STAGES * 8;
    const int tmem_done  = mma_mbar + NUM_STAGES * 8;
    const int tmem_empty = tmem_done + 8;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init(tile_mbar + s * 8, 1);
            mbar_init(scale_mbar + s * 8, 1);
            mbar_init(mma_mbar + s * 8, 1);
        }
        mbar_init(tmem_done, 1);
        mbar_init(tmem_empty, 2 * EPI_WARPS);
        mbar_fence_init();
    }
    if (warp == MMA_WARP) tmem_alloc<2, TMEM_COLS>(smem);
    cluster_sync();

    if (warp == TILE_TMA_WARP && elect_sync()) {
        for (int tile_id = cluster_idx, tile_idx = 0; tile_id < num_tiles; tile_id += num_clusters, ++tile_idx) {
            const int m_idx = tile_id % num_m;
            const int n_idx = tile_id / num_m;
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
        }
    }
    else if (warp == SCALE_TMA_WARP && elect_sync()) {
        constexpr int SF_Y_STRIDE = 2 * K_ITERS;
        for (int tile_id = cluster_idx, tile_idx = 0; tile_id < num_tiles; tile_id += num_clusters, ++tile_idx) {
            const int m_idx = tile_id % num_m;
            const int n_idx = tile_id / num_m;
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
                tma_load_3d_multicast<2>(sfa_smem + SFA_SIZE + peer_x * SFA_SIZE,
                                         &sfb_tmap,
                                         0,
                                         SF_Y_STRIDE * iter_k,
                                         sfb_row + peer_x,
                                         scale_mbar + stage * 8,
                                         0x3);
            }
        }
    }
    else if (warp == MMA_WARP && is_leader && elect_sync()) {
        constexpr int ROW_STRIDE = BLOCK_K * num_bits<nvfp4>() / 8;
        constexpr int SF_DESC_K_STRIDE   = (SFA_SIZE / K_ITERS) >> 4;
        constexpr int SFB_HALF_DESC_SIZE = SFA_SIZE >> 4;
        for (int tile_id = cluster_idx, tile_idx = 0; tile_id < num_tiles; tile_id += num_clusters, ++tile_idx) {

            mbar_wait_cluster(tmem_empty, (tile_idx + 1) & 1);
            tmem_fence();
            for (int iter_k = 0; iter_k < NUM_ITERS; ++iter_k) {
                const int g     = tile_idx * NUM_ITERS + iter_k;
                const int stage = g % NUM_STAGES;
                const int phase = (g / NUM_STAGES) & 1;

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
        }
    }
    else if (warp < EPI_WARPS) {
        const int out_smem = smem + NUM_STAGES * STAGE_SIZE + warp * EPI_BUFS * EPI_BYTES;
        const int tmem_row = peer_x * BLOCK_M + warp * EPI_ROWS;
        const bool lane_leader = elect_sync();

        for (int tile_id = cluster_idx, tile_idx = 0; tile_id < num_tiles; tile_id += num_clusters, ++tile_idx) {
            const int m_idx = tile_id % num_m;
            const int n_idx = tile_id / num_m;
            const int off_m = m_idx * MMA_M + peer_x * BLOCK_M + warp * EPI_ROWS;
            const int off_n = n_idx * MMA_N;

            mbar_wait_cluster(tmem_done, tile_idx & 1);
            tmem_fence();

            for (int sub = 0; sub < EPI_ITERS; ++sub) {

                float tmp[EPI_TILE_N];
                tcgen05_ld_32x32bx64(tmp, tmem_row, sub * EPI_TILE_N);
                tmem_wait_ld();

                if (sub == EPI_ITERS - 1) {

                    tmem_fence_before();
                    if (lane_leader) mbar_arrive_cluster_to(tmem_empty, 0);
                }

                const int buf = sub % EPI_BUFS;
                if (sub >= EPI_BUFS) {
                    if (lane_leader) tma_store_wait<EPI_BUFS - 1>();
                    __syncwarp();
                }

                const int bp_addr = out_smem + buf * EPI_BYTES;
                #pragma unroll
                for (int i = 0; i < EPI_TILE_N; ++i)
                    st_shared_u16(bp_addr + (lane * EPI_TILE_N + i) * (int)sizeof(bfloat16_t),
                                  bfloat16_t(tmp[i]).storage);

                tma_store_fence();
                __syncwarp();

                if (lane_leader) {

                    tma_store_2d(bp_addr, &c_tmap, off_n + sub * EPI_TILE_N, off_m);
                    tma_store_commit();
                }
            }
            if (lane_leader) tma_store_wait<0>();
            __syncwarp();
        }
    }

    __syncthreads();
    cluster_sync();
    if (warp == MMA_WARP) tmem_dealloc<2, TMEM_COLS>(0);
}
