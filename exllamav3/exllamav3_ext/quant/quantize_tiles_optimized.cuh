#pragma once

// Dense specializations tuned on sm_120
#include "quantize_tiles_kernel.cuh"

// Block geometry, tuned on sm_120: one resident block per SM
__host__ __device__ constexpr int qt_optimized_threads(int K, int cb)
{
    return K == 5 || K == 6 || (K == 7 && cb != 0) ? 512 : 1024;
}

template <int K, int cb, int LT = 256>
__global__ __launch_bounds__(qt_optimized_threads(K, cb), 1) void quantize_tiles_optimized_kernel(
    const float* __restrict__ input_tiles_ptr, float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr, half* __restrict__ temp_costs_ptr,
    uint16_t* __restrict__ temp_edges_ptr, const half2* __restrict__ lut, const int tile_len)
{
    static_assert(K >= 1 && K <= 8 && LT % 2 == 0);
    // LT = 0: the length comes with the launch (embedding rows, see quantize_tiles_kernel.cuh)
    const int L = LT ? LT : tile_len;
    __builtin_assume(L >= 16);
    constexpr int NT = qt_optimized_threads(K, cb);
    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    const int history_bytes = L * edges / (K == 1 ? 8 : 1);
    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + L * tile_idx;
    float* output_tile = output_tiles_ptr + L * tile_idx;
    uint16_t* output_indices = output_indices_ptr + L * tile_idx;
    uint8_t* temp_edges = reinterpret_cast<uint8_t*>(temp_edges_ptr) + (int64_t)history_bytes * tile_idx;

    extern __shared__ uint8_t shbuf[];
#if QT_OPTIMIZED_COSTS_ONLY
    half* temp_costs = reinterpret_cast<half*>(shbuf);
    int* sh_idx = reinterpret_cast<int*>(temp_costs);
    auto in_w = [&](int idx) { return __float2half_rn(__ldg(input_tile + idx)); };
#else
    half* sh_input_tile = reinterpret_cast<half*>(shbuf);
    // Retain the measured shared-memory layout, including the unused half-minimum area.
    int* sh_idx = reinterpret_cast<int*>(shbuf + L * sizeof(half) + 64);
    half* temp_costs = reinterpret_cast<half*>(shbuf + L * sizeof(half) + 64 + 128);
    for (int i = thread; i < L; i += NT)
        sh_input_tile[i] = __float2half_rn(input_tile[i]);
    __syncthreads();
    auto in_w = [&](int idx) { return sh_input_tile[idx]; };
#endif
    // K=1 stages the next costs in registers, then overwrites this single shared buffer.
    half* temp_costs_inc = temp_costs + (K == 1 ? 0 : edges);
    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L)
            ri -= L;
        return ri;
    };

    auto argmin_cost = [&]()
    {
        uint32_t best = 0x7c00ffffu;
        for (int e = thread; e < edges; e += NT)
        {
            unsigned v = e & 1023;
            unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
            unsigned key = ((uint32_t)__half_as_ushort(temp_costs[e]) << 16) | rank;
            best = min(best, key);
        }
        best = qt_warp_min(best);
#if QT_OPTIMIZED_COSTS_ONLY
        __syncthreads();   // every cost read must finish before the scratch aliases temp_costs
#endif
        if ((thread & 31) == 0)
            ((uint32_t*)sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((uint32_t*)sh_idx)[thread] : 0x7c00ffffu;
            best = qt_warp_min(best);
        }
        unsigned rank = best & 65535;
        unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
        return best >= 0x7c000000u ? 0 : (int)(((rank & 31) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                int branch;
                if constexpr (K == 1)
                {
                    const auto* bits = reinterpret_cast<const uint32_t*>(temp_edges);
                    int offset = ri * (edges / 32) + (edge / 64) * 2 + (edge & 1);
                    branch = (bits[offset] >> ((edge / 2) & 31)) & 1;
                }
                else
                    branch = temp_edges[edges * ri + edge];
                // Keep traceback in bounds even if all candidate costs were NaN and a packed
                // minimum retained its sentinel predecessor. Finite-input choices are unchanged.
                const int prev_edge = ((branch & (max_q - 1)) << (16 - 2 * K)) | (edge >> K);
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write)
                {
                    output_indices[ri] = (uint16_t)encoded;
                    output_tile[ri] = __half2float(decode_3inst<cb>(encoded));
                }
                else if (ri == 0)
                    break;
            }
        }
        if (thread == 0)
            sh_idx[0] = edge;
        __syncthreads();
        return sh_idx[0];
    };

    auto solve = [&](auto& forward)
    {
        forward(L / 2, -1);
        int end_state = backward(L / 2, false, argmin_cost());
        forward(0, end_state);
        backward(0, true, end_state);
    };

    // K=1: procedural decode, register-staged costs, and one traceback bit per state.
    if constexpr (K == 1)
    {
        // One lane handles each output pair.
        constexpr int G = 1;
        constexpr int NP = edges * G / (2 * NT);
        constexpr int NC = max_q / G;
        const int GL = threadIdx.x % G;
        half2 next_cost[NP];
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                half2 w = __half2half2(in_w(ri));

                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread / G + j * (NT / G));
                    half2 best = __half2half2(H_INF);
                    int b0 = 0x7fffffff, b1 = 0x7fffffff;

                    #pragma unroll
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = ((c * G + GL) << Kr) | out;
                        int pred = state >> K;
                        half2 d = __hsub2(decode_3inst_2<cb>(state, state + 1), w);
                        half2 err;
                        if (i == 0)
                        {
                            err = __hmul2(d, d);
                            if (pre_state >= 0 && pred != pre_state)
                                err = __half2half2(H_INF);
                        }
                        else
                            err = __hfma2(d, d, __half2half2(temp_costs_inc[pred]));
                        if (c == 0 || __hlt(__low2half(err), __low2half(best)))
                        {
                            best = __halves2half2(__low2half(err), __high2half(best));
                            b0 = pred;
                        }
                        if (c == 0 || __hlt(__high2half(err), __high2half(best)))
                        {
                            best = __halves2half2(__low2half(best), __high2half(err));
                            b1 = pred;
                        }
                    }

                    if (GL == 0)
                    {
                        next_cost[j] = best;
                        if (pre_state >= 0 || ri < L / 2)
                        {
                            #pragma unroll
                            for (int bit = 0; bit < K; ++bit)
                            {
                                unsigned a = __ballot_sync(0xffffffff, (b0 >> (16 - 2 * K + bit)) & 1);
                                unsigned b = __ballot_sync(0xffffffff, (b1 >> (16 - 2 * K + bit)) & 1);
                                if ((thread & 31) == 0)
                                {
                                    int offset = (ri * K + bit) * (edges / 32) + (out / 64) * 2;
                                    reinterpret_cast<uint32_t*>(temp_edges)[offset] = a;
                                    reinterpret_cast<uint32_t*>(temp_edges)[offset + 1] = b;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread / G + j * (NT / G));
                    if (GL == 0)
                        reinterpret_cast<half2*>(temp_costs)[out / 2] = next_cost[j];
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    // K=2/3: decoded values persist in registers across both passes.
    else if constexpr (K <= 3)
    {
        // One lane handles each output pair.
        constexpr int G = 1;
        constexpr int NP = edges * G / (2 * NT);
        constexpr int NC = max_q / G;
        const int GL = threadIdx.x % G;
        half2 values[NP][NC];
        #pragma unroll
        for (int j = 0; j < NP; ++j)
        {
            int out = 2 * (thread / G + j * (NT / G));
            #pragma unroll
            for (int c = 0; c < NC; ++c)
            {
                int state = ((c * G + GL) << Kr) | out;
                values[j][c] = decode_3inst_2<cb>(state, state + 1);
            }
        }
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                half2 w = __half2half2(in_w(ri));
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread / G + j * (NT / G));
                    half2 best = __half2half2(H_INF);
                    int b0 = 0x7fffffff, b1 = 0x7fffffff;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = ((c * G + GL) << Kr) | out;
                        int pred = state >> K;
                        half2 d = __hsub2(values[j][c], w);
                        half2 err;
                        if (i == 0)
                        {
                            err = __hmul2(d, d);
                            if (pre_state >= 0 && pred != pre_state)
                                err = __half2half2(H_INF);
                        }
                        else
                            err = __hfma2(d, d, __half2half2(temp_costs_inc[pred]));
                        if (c == 0 || __hlt(__low2half(err), __low2half(best)))
                        {
                            best = __halves2half2(__low2half(err), __high2half(best));
                            b0 = pred;
                        }
                        if (c == 0 || __hlt(__high2half(err), __high2half(best)))
                        {
                            best = __halves2half2(__low2half(best), __high2half(err));
                            b1 = pred;
                        }
                    }

                    if (GL == 0)
                    {
                        reinterpret_cast<half2*>(temp_costs)[out / 2] = best;
                        if (pre_state >= 0 || ri < L / 2)
                        {
                            ((uint16_t*)temp_edges)[(edges * ri + out) / 2] =
                                ((b0 >> (16 - 2 * K)) & 255) | (((b1 >> (16 - 2 * K)) & 255) << 8);
                        }
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    // K=4/5: integer cost/predecessor minima and paired byte traceback stores.
    else if constexpr (K <= 5)
    {
        // One lane handles each output pair.
        constexpr int G = 1;
        constexpr int NP = edges * G / (2 * NT);
        constexpr int NC = max_q / G;
        const int GL = threadIdx.x % G;
        half2 values[NP][NC];
        #pragma unroll
        for (int j = 0; j < NP; ++j)
        {
            int out = 2 * (thread / G + j * (NT / G));
            #pragma unroll
            for (int c = 0; c < NC; ++c)
            {
                int state = ((c * G + GL) << Kr) | out;
                values[j][c] = decode_3inst_2<cb>(state, state + 1);
            }
        }
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                half2 w = __half2half2(in_w(ri));
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread / G + j * (NT / G));
                    uint32_t best0 = 0x7c00ffffu, best1 = 0x7c00ffffu;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = ((c * G + GL) << Kr) | out;
                        int pred = state >> K;
                        half2 d = __hsub2(values[j][c], w);
                        half2 err;
                        if (i == 0)
                        {
                            err = __hmul2(d, d);
                            if (pre_state >= 0 && pred != pre_state)
                                err = __half2half2(H_INF);
                        }
                        else
                            err = __hfma2(d, d, __half2half2(temp_costs_inc[pred]));

                        best0 = min(best0, ((uint32_t)__half_as_ushort(__low2half(err)) << 16) | pred);
                        best1 = min(best1, ((uint32_t)__half_as_ushort(__high2half(err)) << 16) | pred);
                    }

                    half2 best = __halves2half2(__ushort_as_half(best0 >> 16), __ushort_as_half(best1 >> 16));
                    int b0 = best0 & 65535, b1 = best1 & 65535;
                    if (GL == 0)
                    {
                        reinterpret_cast<half2*>(temp_costs)[out / 2] = best;
                        if (pre_state >= 0 || ri < L / 2)
                        {
                            ((uint16_t*)temp_edges)[(edges * ri + out) / 2] =
                                ((b0 >> (16 - 2 * K)) & 255) | (((b1 >> (16 - 2 * K)) & 255) << 8);
                        }
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    // K=6: cached global codebook avoids procedural decoding and register-cache pressure.
    else if constexpr (K == 6)
    {
        auto forward = [&](int roll, int pre_state)
        {
            int ri = ring(0, roll);
            half* t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;

            for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
            {
                const half2 w2 = __half2half2(in_w(ri));
                int in_edge_idx = out_edge_idx >> K;
                half2 decoded2;
                decoded2 = __ldg(lut + ((out_edge_idx) >> 1));
                half2 dh2 = __hsub2(decoded2, w2);
                half2 min_err2 = __hmul2(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state)
                    min_err2 = __half2half2(H_INF);
                int min_in_edge0 = in_edge_idx;
                int min_in_edge1 = in_edge_idx;
                uint32_t best0 = ((uint32_t)__half_as_ushort(__low2half(min_err2)) << 16) | in_edge_idx;
                uint32_t best1 = ((uint32_t)__half_as_ushort(__high2half(min_err2)) << 16) | in_edge_idx;

                #pragma unroll
                for (int k = 1; k < max_q; ++k)
                {
                    const int state0 = (k << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    decoded2 = __ldg(lut + ((state0) >> 1));
                    dh2 = __hsub2(decoded2, w2);
                    half2 err2 = __hmul2(dh2, dh2);
                    if (pre_state >= 0 && in_edge_idx != pre_state)
                        err2 = __half2half2(H_INF);
                    best0 = min(best0, ((uint32_t)__half_as_ushort(__low2half(err2)) << 16) | in_edge_idx);
                    best1 = min(best1, ((uint32_t)__half_as_ushort(__high2half(err2)) << 16) | in_edge_idx);
                }

                min_err2 = __halves2half2(__ushort_as_half(best0 >> 16), __ushort_as_half(best1 >> 16));
                min_in_edge0 = best0 & 65535;
                min_in_edge1 = best1 & 65535;
                reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                if (pre_state >= 0 || ri < L / 2)
                {
                    ((uint16_t*)temp_edges)[(edges * ri + out_edge_idx) / 2] =
                        ((min_in_edge0 >> (16 - 2 * K)) & 255) |
                        (((min_in_edge1 >> (16 - 2 * K)) & 255) << 8);
                }
            }
            __syncthreads();

            for (int i = 1; i < L; ++i)
            {
                ri = ring(i, roll);
                t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;

                for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
                {
                    const half2 w2 = __half2half2(in_w(ri));
                    int in_edge_idx = out_edge_idx >> K;
                    half2 decoded2;
                    decoded2 = __ldg(lut + ((out_edge_idx) >> 1));
                    half2 dh2 = __hsub2(decoded2, w2);
                    half2 min_err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                    int min_in_edge0 = in_edge_idx;
                    int min_in_edge1 = in_edge_idx;
                    uint32_t best0 = ((uint32_t)__half_as_ushort(__low2half(min_err2)) << 16) | in_edge_idx;
                    uint32_t best1 = ((uint32_t)__half_as_ushort(__high2half(min_err2)) << 16) | in_edge_idx;

                    #pragma unroll
                    for (int k = 1; k < max_q; ++k)
                    {
                        const int state0 = (k << Kr) | out_edge_idx;
                        in_edge_idx = state0 >> K;
                        decoded2 = __ldg(lut + ((state0) >> 1));
                        dh2 = __hsub2(decoded2, w2);
                        half2 err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                        best0 =
                            min(best0, ((uint32_t)__half_as_ushort(__low2half(err2)) << 16) | in_edge_idx);
                        best1 =
                            min(best1, ((uint32_t)__half_as_ushort(__high2half(err2)) << 16) | in_edge_idx);
                    }

                    min_err2 = __halves2half2(__ushort_as_half(best0 >> 16), __ushort_as_half(best1 >> 16));
                    min_in_edge0 = best0 & 65535;
                    min_in_edge1 = best1 & 65535;
                    reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                    if (pre_state >= 0 || ri < L / 2)
                    {
                        ((uint16_t*)temp_edges)[(edges * ri + out_edge_idx) / 2] =
                            ((min_in_edge0 >> (16 - 2 * K)) & 255) |
                            (((min_in_edge1 >> (16 - 2 * K)) & 255) << 8);
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    // K=7/8: full-warp minima, with completed outputs distributed over lanes for stores.
    else
    {
        // G lanes cooperate on one output pair; branch values persist in registers.
        constexpr int G = 32;
        constexpr int NP = edges * G / (2 * NT);
        constexpr int NC = max_q / G;
        const int GL = threadIdx.x % G;
        half2 values[NP][NC];
        #pragma unroll
        for (int j = 0; j < NP; ++j)
        {
            int out = 2 * ((thread / 32) * NP + j);
            #pragma unroll
            for (int c = 0; c < NC; ++c)
            {
                int state = ((c * G + GL) << Kr) | out;
                values[j][c] = decode_3inst_2<cb>(state, state + 1);
            }
        }
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                half2 w = __half2half2(in_w(ri));
                uint32_t owned0[(NP + 31) / 32], owned1[(NP + 31) / 32];
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * ((thread / 32) * NP + j);
                    uint32_t best0 = 0x7c00ffffu, best1 = 0x7c00ffffu;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = ((c * G + GL) << Kr) | out;
                        int pred = state >> K;
                        half2 d = __hsub2(values[j][c], w);
                        half2 err;
                        if (i == 0)
                        {
                            err = __hmul2(d, d);
                            if (pre_state >= 0 && pred != pre_state)
                                err = __half2half2(H_INF);
                        }
                        else
                            err = __hfma2(d, d, __half2half2(temp_costs_inc[pred]));

                        best0 = c == 0
                                    ? (((uint32_t)__half_as_ushort(__low2half(err)) << 16) | pred)
                                    : min(best0, ((uint32_t)__half_as_ushort(__low2half(err)) << 16) | pred);
                        best1 = c == 0
                                    ? (((uint32_t)__half_as_ushort(__high2half(err)) << 16) | pred)
                                    : min(best1, ((uint32_t)__half_as_ushort(__high2half(err)) << 16) | pred);
                    }

                    best0 = qt_warp_min(best0);
                    best1 = qt_warp_min(best1);
                    if (GL == (j & 31))
                    {
                        owned0[j / 32] = best0;
                        owned1[j / 32] = best1;
                    }
                }
                #pragma unroll
                for (int z = 0; z < (NP + 31) / 32; ++z)
                {
                    int j = z * 32 + GL;
                    if (j < NP)
                    {
                        int out = 2 * ((thread / 32) * NP + j);
                        uint32_t v0 = owned0[z], v1 = owned1[z];
                        temp_costs[out] = __ushort_as_half(v0 >> 16);
                        temp_costs[out + 1] = __ushort_as_half(v1 >> 16);
                        if (pre_state >= 0 || ri < L / 2)
                            ((uint16_t*)temp_edges)[(edges * ri + out) / 2] =
                                (((v0 & 65535) >> (16 - 2 * K)) & 255) |
                                ((((v1 & 65535) >> (16 - 2 * K)) & 255) << 8);
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
}

#if !defined(USE_ROCM)

// ---------------------------------------------------------------------------------------------------------
// "Hybrid" dense specialization for K = 2, 3, 4 and 256-element tiles (CUDA only).
//
// Same register-cached codebook and tie-breaking as quantize_tiles_optimized_kernel above, with:
//  - sub-byte traceback: the K-bit branch index only (2 bits/state at K = 2, 4 bits at K = 3, 4), so the
//    history is 4x / 2x smaller than the byte layout;
//  - 4 contiguous outputs per thread sharing one predecessor-cost load, branchless half2 min/argmin;
//  - persistent blocks: the codebook is decoded once per block, and tiles are pulled from a counter;
//  - parallel decode of the final traceback.
// The default (WAVA = false) variant is bit-identical to the byte-history kernel. WAVA = true replaces the
// first pass with a history-free warm-up of wava_wp1 steps feeding the cost vector into the full pass, then
// closes the tail-biting ring by iterating the traceback start state (<= 4 hops, forced pass otherwise).
// ---------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void qt_h2_update_min(half2 err2, uint32_t kp, half2& min_e, uint32_t& min_k)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t m = __hlt2_mask(err2, min_e);
#else
    uint32_t m = (__hlt(__low2half(err2), __low2half(min_e)) ? 0xffffu : 0u) |
                 (__hlt(__high2half(err2), __high2half(min_e)) ? 0xffff0000u : 0u);
#endif
    uint32_t eu = *reinterpret_cast<const uint32_t*>(&err2);
    uint32_t mu = *reinterpret_cast<const uint32_t*>(&min_e);
    mu = (eu & m) | (mu & ~m);
    min_e = *reinterpret_cast<const half2*>(&mu);
    min_k = (kp & m) | (min_k & ~m);
}

template <int EDGES>
__device__ __forceinline__ uint32_t qt_hybrid_argmin_key(const half* costs, uint32_t* sh_red, int thread)
{
    uint32_t best = 0x7c00ffffu;
    for (int e = thread; e < EDGES; e += 1024)
    {
        unsigned v = e & 1023;
        unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
        unsigned key = ((uint32_t) __half_as_ushort(costs[e]) << 16) | rank;
        best = min(best, key);
    }
    best = qt_warp_min(best);
    if ((thread & 31) == 0) sh_red[thread >> 5] = best;
    __syncthreads();
    if (thread < 32) best = qt_warp_min(sh_red[thread]);
    return best;
}

__device__ __forceinline__ int qt_hybrid_key_to_edge(uint32_t best)
{
    unsigned rank = best & 65535u;
    unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
    return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
}

template <int K, typename ReadK>
__device__ __forceinline__ int qt_hybrid_trace(
    int e, int i_hi, bool write_enc, uint16_t* sh_enc, const uint8_t* temp_edges, int edges_bytes, ReadK&& read_k)
{
    for (int i = i_hi; i >= 0; --i)
    {
        const int k = read_k(temp_edges + (size_t) edges_bytes * i, e);
        if (write_enc) sh_enc[i] = (uint16_t) ((k << (16 - K)) | e);
        e = (k << (16 - 2 * K)) | (e >> K);
    }
    return e;
}

template <int cb, int EDGES, bool WAVA, bool EVEN_WP, bool ROLL_EXACT,
          typename ForwardFn, typename TraceHalfFn, typename TraceFullFn>
__device__ __forceinline__ void qt_hybrid_run(
    const float* __restrict__ input_tiles_ptr, float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr, int* __restrict__ work_counter,
    const int num_tiles, const int wava_wp1, half* sh_in, uint16_t* sh_enc,
    uint32_t* sh_red, half*& costs, const int thread,
    ForwardFn&& forward, TraceHalfFn&& trace_half, TraceFullFn&& trace_full)
{
    constexpr int NT = 1024;
    constexpr int L = 256;
    while (true)
    {
        int tile_idx;
        if (work_counter)
        {
            if (thread == 0) sh_red[0] = (uint32_t) atomicAdd(work_counter, 1);
            __syncthreads();
            tile_idx = (int) sh_red[0];
            if (tile_idx >= num_tiles) break;
        }
        else
            tile_idx = blockIdx.x;

        const float* in_tile = input_tiles_ptr + (size_t) L * tile_idx;
        if (thread < L) sh_in[thread] = __float2half_rn(in_tile[thread]);
        __syncthreads();

        if constexpr (!WAVA)
        {
            if constexpr (ROLL_EXACT)
            {
                int end_state = -1;
                #pragma unroll 1
                for (int pass = 0; pass < 2; ++pass)
                {
                    forward(pass == 0 ? 128 : 0, 256, pass == 0 ? 128 : 0, false, end_state);
                    if (pass == 0)
                    {
                        uint32_t key = qt_hybrid_argmin_key<EDGES>(costs, sh_red, thread);
                        if (thread == 0) sh_red[0] = (uint32_t) trace_half(qt_hybrid_key_to_edge(key));
                        __syncthreads();
                        end_state = (int) sh_red[0];
                    }
                }
                if (thread == 0) trace_full(end_state, true);
            }
            else
            {
                forward(128, 256, 128, false, -1);
                uint32_t key = qt_hybrid_argmin_key<EDGES>(costs, sh_red, thread);
                if (thread == 0) sh_red[0] = (uint32_t) trace_half(qt_hybrid_key_to_edge(key));
                __syncthreads();
                const int end_state = (int) sh_red[0];
                forward(0, 256, 0, false, end_state);
                if (thread == 0) trace_full(end_state, true);
            }
        }
        else
        {
            const int wp = EVEN_WP ? min(256, max(16, (wava_wp1 + 1) & ~1)) : wava_wp1;
            forward((L - wp) & 255, wp, 1 << 30, false, -1);
            uint32_t key = qt_hybrid_argmin_key<EDGES>(costs, sh_red, thread);
            if (thread == 0) sh_red[0] = key >> 16;
            __syncthreads();
            {
                const uint32_t mbits = sh_red[0];
                if (mbits < 0x7c00u)
                {
                    const half m = __ushort_as_half((uint16_t) mbits);
                    for (int e = thread; e < EDGES; e += NT) costs[e] = __hsub(costs[e], m);
                }
            }
            __syncthreads();
            forward(0, 256, 0, true, -1);
            key = qt_hybrid_argmin_key<EDGES>(costs, sh_red, thread);
            if (thread == 0)
            {
                int e = qt_hybrid_key_to_edge(key);
                int closed = 0;
                #pragma unroll 1
                for (int h = 0; h < 4; ++h)
                {
                    const int en = trace_full(e, false);
                    if (en == e) { closed = 1; break; }
                    e = en;
                }
                if (closed) trace_full(e, true);
                sh_red[0] = (uint32_t) e | ((uint32_t) closed << 16);
            }
            __syncthreads();
            const uint32_t wava_state = sh_red[0];
            if (!(wava_state >> 16))
            {
                const int e = (int) (wava_state & 0xffffu);
                forward(0, 256, 0, false, e);
                if (thread == 0) trace_full(e, true);
            }
        }
        __syncthreads();
        if (thread < L)
        {
            const uint16_t enc = sh_enc[thread];
            output_indices_ptr[(size_t) L * tile_idx + thread] = enc;
            output_tiles_ptr[(size_t) L * tile_idx + thread] = __half2float(decode_3inst<cb>(enc));
        }
        if (!work_counter) break;
        __syncthreads();
    }
}

template <int K, int cb, bool WAVA>
__global__ __launch_bounds__(1024, 1) void quantize_tiles_hybrid_kernel(
    const float* __restrict__ input_tiles_ptr, float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr, uint8_t* __restrict__ temp_edges_slots,
    int* __restrict__ work_counter, const int num_tiles, const int wava_wp1)
{
    static_assert(K >= 2 && K <= 4);
    constexpr int NT = 1024;
    constexpr int L = 256;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    constexpr int edges_bytes = (K == 2) ? (edges >> 2) : (edges >> 1);
    constexpr int NQ = edges / (4 * NT);        // 4 / 2 / 1 groups of 4 outputs per thread
    constexpr int in_step = edges >> K;

    const int thread = threadIdx.x;
    const int base_out = thread * (4 * NQ);
    uint8_t* temp_edges = temp_edges_slots + (size_t) L * edges_bytes * blockIdx.x;

    // Same layout as the byte-history kernel: input tile, argmin scratch, cost arrays. The traceback
    // result aliases the input tile once the last forward pass is done
    extern __shared__ uint8_t shbuf[];
    half* sh_in = reinterpret_cast<half*>(shbuf);
    uint16_t* sh_enc = reinterpret_cast<uint16_t*>(shbuf);
    uint32_t* sh_red = reinterpret_cast<uint32_t*>(shbuf + L * sizeof(half) + 64);
    half* temp_costs = reinterpret_cast<half*>(shbuf + L * sizeof(half) + 64 + 128);
    half* temp_costs_inc = temp_costs + edges;

    // Decode the whole codebook slice of this thread once: always 32 half2 registers
    half2 vals[NQ][2][max_q];
    #pragma unroll
    for (int q = 0; q < NQ; ++q)
    {
        const uint32_t oe = (uint32_t) (base_out + 4 * q);
        #pragma unroll
        for (int k = 0; k < max_q; ++k)
        {
            const uint32_t st = ((uint32_t) k << Kr) | oe;
            vals[q][0][k] = decode_3inst_2<cb>(st, st + 1);
            vals[q][1][k] = decode_3inst_2<cb>(st + 2, st + 3);
        }
    }

    auto read_k = [&](const uint8_t* row, int e)
    {
        return K == 2 ? ((row[e >> 2] >> ((e & 3) * 2)) & 3) : ((row[e >> 1] >> ((e & 1) * 4)) & 15);
    };

    // One trellis step on ring position ri. first: no predecessor costs (start of a pass), pre_state >= 0
    // restricts the first step to that predecessor
    auto step = [&](int ri, bool first, int pre_state, bool write)
    {
        half* t = temp_costs; temp_costs = temp_costs_inc; temp_costs_inc = t;
        const half2 w2 = __half2half2(sh_in[ri]);
        uint32_t packed_k = 0;
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
        {
            const int oe = base_out + 4 * q;
            int ie = oe >> K;               // shared by all 4 consecutive outputs
            half2 d0 = __hsub2(vals[q][0][0], w2);
            half2 d1 = __hsub2(vals[q][1][0], w2);
            half2 me0, me1;
            if (first)
            {
                me0 = __hmul2(d0, d0);
                me1 = __hmul2(d1, d1);
                if (pre_state >= 0 && ie != pre_state)
                {
                    me0 = __half2half2(H_INF);
                    me1 = __half2half2(H_INF);
                }
            }
            else
            {
                half2 inc = __half2half2(temp_costs_inc[ie]);
                me0 = __hfma2(d0, d0, inc);
                me1 = __hfma2(d1, d1, inc);
            }
            uint32_t mk0 = 0, mk1 = 0;
            #pragma unroll
            for (int k = 1; k < max_q; ++k)
            {
                ie += in_step;
                d0 = __hsub2(vals[q][0][k], w2);
                d1 = __hsub2(vals[q][1][k], w2);
                half2 e0, e1;
                if (first)
                {
                    e0 = __hmul2(d0, d0);
                    e1 = __hmul2(d1, d1);
                    if (pre_state >= 0 && ie != pre_state)
                    {
                        e0 = __half2half2(H_INF);
                        e1 = __half2half2(H_INF);
                    }
                }
                else
                {
                    half2 inc = __half2half2(temp_costs_inc[ie]);
                    e0 = __hfma2(d0, d0, inc);
                    e1 = __hfma2(d1, d1, inc);
                }
                const uint32_t kp = (uint32_t) k | ((uint32_t) k << 16);
                qt_h2_update_min(e0, kp, me0, mk0);
                qt_h2_update_min(e1, kp, me1, mk1);
            }
            uint2 cv;
            cv.x = *reinterpret_cast<const uint32_t*>(&me0);
            cv.y = *reinterpret_cast<const uint32_t*>(&me1);
            reinterpret_cast<uint2*>(temp_costs)[oe >> 2] = cv;
            if constexpr (K == 2)
            {
                uint32_t b = (mk0 & 3u) | ((mk0 >> 14) & 0x0cu) | ((mk1 & 3u) << 4) | ((mk1 >> 10) & 0xc0u);
                packed_k |= (b << (8 * q));
            }
            else
            {
                uint32_t h = (mk0 & 15u) | ((mk0 >> 12) & 0xf0u) | (((mk1 & 15u) | ((mk1 >> 12) & 0xf0u)) << 8);
                packed_k |= (h << (16 * q));
            }
        }
        if (write)
        {
            uint8_t* row = temp_edges + (size_t) edges_bytes * ri;
            if constexpr (K == 4) reinterpret_cast<uint16_t*>(row)[thread] = (uint16_t) packed_k;
            else reinterpret_cast<uint32_t*>(row)[thread] = packed_k;
        }
        __syncthreads();
    };

    auto forward = [&](int start_pos, int num_steps, int write_from, bool continued, int pre_state)
    {
        #pragma unroll 1
        for (int i = 0; i < num_steps; ++i)
            step((start_pos + i) & 255, i == 0 && !continued, pre_state, i >= write_from);
    };

    qt_hybrid_run<cb, edges, WAVA, false, true>(
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, work_counter, num_tiles, wava_wp1,
        sh_in, sh_enc, sh_red, temp_costs, thread, forward,
        [&](int e) { return qt_hybrid_trace<K>(e, 127, false, sh_enc, temp_edges, edges_bytes, read_k); },
        [&](int e, bool write_enc) { return qt_hybrid_trace<K>(e, L - 1, write_enc, sh_enc, temp_edges, edges_bytes, read_k); });
}

// ---------------------------------------------------------------------------------------------------------
// Warp-group variant for K = 5..8, 256-element tiles (exact or WAVA): G = 2^(K-4) consecutive lanes share one
// group of 4 outputs and 16 candidates each, so every thread caches 32 half2 codebook values and the 2^K
// candidates of an output are reduced with shuffles. Same byte history (branch index per state) and the same
// tie order as quantize_tiles_optimized_kernel, 1024 threads, persistent blocks, parallel final decode
// ---------------------------------------------------------------------------------------------------------
template <int K, int cb, bool WAVA = false>
__global__ __launch_bounds__(1024, 1) void quantize_tiles_hybrid_wg_kernel(
    const float* __restrict__ input_tiles_ptr, float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr, uint8_t* __restrict__ temp_edges_slots,
    int* __restrict__ work_counter, const int num_tiles, const int wava_wp1)
{
    static_assert(K >= 5 && K <= 8);
    constexpr int NT = 1024;
    constexpr int L = 256;
    constexpr int Kr = 16 - K;
    constexpr int edges = 65536 >> K;
    constexpr int G = 1 << (K - 4);                 // lanes per group of 4 outputs: 2 / 4 / 8 / 16
    constexpr int NC = 16;                          // candidates per lane
    constexpr int in_step = edges >> K;

    const int thread = threadIdx.x;
    const int gl = thread & (G - 1);
    const int oe = (thread / G) * 4;                // first output of this thread's group
    uint8_t* temp_edges = temp_edges_slots + (size_t) L * edges * blockIdx.x;

    extern __shared__ uint8_t shbuf[];
    half* sh_in = reinterpret_cast<half*>(shbuf);
    uint16_t* sh_enc = reinterpret_cast<uint16_t*>(shbuf);
    uint32_t* sh_red = reinterpret_cast<uint32_t*>(shbuf + L * sizeof(half) + 64);
    half* temp_costs = reinterpret_cast<half*>(shbuf + L * sizeof(half) + 64 + 128);
    half* temp_costs_inc = temp_costs + edges;

    half2 vals[2][NC];
    #pragma unroll
    for (int c = 0; c < NC; ++c)
    {
        const uint32_t st = ((uint32_t) (gl * NC + c) << Kr) | (uint32_t) oe;
        vals[0][c] = decode_3inst_2<cb>(st, st + 1);
        vals[1][c] = decode_3inst_2<cb>(st + 2, st + 3);
    }

    auto step = [&](int ri, bool first, int pre_state, bool write)
    {
        half* t = temp_costs; temp_costs = temp_costs_inc; temp_costs_inc = t;
        const half2 w2 = __half2half2(sh_in[ri]);
        int ie = (oe >> K) + gl * NC * in_step;
        half2 me0, me1;
        uint32_t mk0 = 0, mk1 = 0;
        #pragma unroll
        for (int c = 0; c < NC; ++c)
        {
            const uint32_t kp = (uint32_t) (gl * NC + c) * 0x10001u;
            half2 d0 = __hsub2(vals[0][c], w2);
            half2 d1 = __hsub2(vals[1][c], w2);
            half2 e0, e1;
            if (first)
            {
                e0 = __hmul2(d0, d0);
                e1 = __hmul2(d1, d1);
                if (pre_state >= 0 && ie != pre_state)
                {
                    e0 = __half2half2(H_INF);
                    e1 = __half2half2(H_INF);
                }
            }
            else
            {
                half2 inc = __half2half2(temp_costs_inc[ie]);
                e0 = __hfma2(d0, d0, inc);
                e1 = __hfma2(d1, d1, inc);
            }
            if (c == 0)
            {
                me0 = e0; me1 = e1; mk0 = kp; mk1 = kp;
            }
            else
            {
                qt_h2_update_min(e0, kp, me0, mk0);
                qt_h2_update_min(e1, kp, me1, mk1);
            }
            ie += in_step;
        }
        // Reduce over the G lanes: ascending distances keep the smaller branch index on ties
        #pragma unroll
        for (int off = 1; off < G; off <<= 1)
        {
            uint32_t a0 = __shfl_down_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&me0), off);
            uint32_t b0 = __shfl_down_sync(0xffffffffu, mk0, off);
            uint32_t a1 = __shfl_down_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&me1), off);
            uint32_t b1 = __shfl_down_sync(0xffffffffu, mk1, off);
            qt_h2_update_min(*reinterpret_cast<half2*>(&a0), b0, me0, mk0);
            qt_h2_update_min(*reinterpret_cast<half2*>(&a1), b1, me1, mk1);
        }
        if (gl == 0)
        {
            uint2 cv;
            cv.x = *reinterpret_cast<const uint32_t*>(&me0);
            cv.y = *reinterpret_cast<const uint32_t*>(&me1);
            reinterpret_cast<uint2*>(temp_costs)[oe >> 2] = cv;
            if (write)
            {
                const uint32_t bytes = (mk0 & 0xffu) | (((mk0 >> 16) & 0xffu) << 8) | ((mk1 & 0xffu) << 16) | (((mk1 >> 16) & 0xffu) << 24);
                reinterpret_cast<uint32_t*>(temp_edges + (size_t) edges * ri)[oe >> 2] = bytes;
            }
        }
        __syncthreads();
    };

    auto forward = [&](int start_pos, int num_steps, int write_from, bool continued, int pre_state)
    {
        #pragma unroll 1
        for (int i = 0; i < num_steps; ++i)
            step((start_pos + i) & 255, i == 0 && !continued, pre_state, i >= write_from);
    };

    auto read_k = [&](const uint8_t* row, int e) { return (int) row[e]; };

    qt_hybrid_run<cb, edges, WAVA, false, true>(
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, work_counter, num_tiles, wava_wp1,
        sh_in, sh_enc, sh_red, temp_costs, thread, forward,
        [&](int e) { return qt_hybrid_trace<K>(e, 127, false, sh_enc, temp_edges, edges, read_k); },
        [&](int e, bool write_enc) { return qt_hybrid_trace<K>(e, L - 1, write_enc, sh_enc, temp_edges, edges, read_k); });
}

// Persistent hybrid specialization for K = 1, 256-element tiles: caches all 32 half2 codebook values in
// registers across persistent waves, stages next_cost in registers between barriers against a single 64 KiB
// temp_costs buffer (fits sm_120/121 99 KiB ceiling), and packs 1-bit history coalesced per thread.
template <int cb, bool WAVA = false>
__global__ __launch_bounds__(1024, 1) void quantize_tiles_k1_hybrid_kernel(
    const float* __restrict__ input_tiles_ptr, float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr, uint8_t* __restrict__ temp_edges_slots,
    int* __restrict__ work_counter, const int num_tiles, const int wava_wp1)
{
    constexpr int NT = 1024;
    constexpr int L = 256;
    constexpr int edges = 32768;
    constexpr int edges_bytes = edges / 8;
    constexpr int NQ = 8;

    const int thread = threadIdx.x;
    const int base_out = thread * 32;
    uint8_t* temp_edges = temp_edges_slots + (size_t) L * edges_bytes * blockIdx.x;

    extern __shared__ uint8_t shbuf[];
    half* sh_in = reinterpret_cast<half*>(shbuf);
    uint16_t* sh_enc = reinterpret_cast<uint16_t*>(shbuf);
    uint32_t* sh_red = reinterpret_cast<uint32_t*>(shbuf + L * sizeof(half) + 64);
    half* temp_costs = reinterpret_cast<half*>(shbuf + L * sizeof(half) + 64 + 128);

    half2 vals[2][2 * NQ];
    #pragma unroll
    for (int q = 0; q < NQ; ++q)
    {
        const uint32_t oe = (uint32_t) (base_out + 4 * q);
        const uint32_t s0 = oe;
        const uint32_t s1 = 0x8000u | oe;
        vals[0][2 * q]     = decode_3inst_2<cb>(s0, s0 + 1);
        vals[0][2 * q + 1] = decode_3inst_2<cb>(s0 + 2, s0 + 3);
        vals[1][2 * q]     = decode_3inst_2<cb>(s1, s1 + 1);
        vals[1][2 * q + 1] = decode_3inst_2<cb>(s1 + 2, s1 + 3);
    }

    auto read_k = [&](const uint8_t* row, int e)
    {
        return (int) ((reinterpret_cast<const uint32_t*>(row)[e >> 5] >> (e & 31)) & 1);
    };

    half2 next_cost[2 * NQ];

    auto forward = [&](int start_pos, int num_steps, int write_from, bool continued, int pre_state)
    {
        #pragma unroll 1
        for (int i = 0; i < num_steps; ++i)
        {
            const int ri = (start_pos + i) & 255;
            const half2 w2 = __half2half2(sh_in[ri]);
            const bool write = i >= write_from;
            const bool first = (i == 0 && !continued);
            uint32_t kbits = 0;

            #pragma unroll
            for (int q = 0; q < NQ; ++q)
            {
                const int oe = base_out + 4 * q;
                const int ie0 = oe >> 1;
                const int ie1 = 16384 + (oe >> 1);

                half2 me0, me1;
                uint32_t mk0 = 0, mk1 = 0;

                {
                    half2 d0 = __hsub2(vals[0][2 * q], w2);
                    half2 d1 = __hsub2(vals[0][2 * q + 1], w2);
                    if (first)
                    {
                        me0 = __hmul2(d0, d0);
                        me1 = __hmul2(d1, d1);
                        if (pre_state >= 0)
                        {
                            if (ie0 != pre_state) me0 = __half2half2(H_INF);
                            if (ie0 + 1 != pre_state) me1 = __half2half2(H_INF);
                        }
                    }
                    else
                    {
                        me0 = __hfma2(d0, d0, __half2half2(temp_costs[ie0]));
                        me1 = __hfma2(d1, d1, __half2half2(temp_costs[ie0 + 1]));
                    }
                }
                {
                    half2 d0 = __hsub2(vals[1][2 * q], w2);
                    half2 d1 = __hsub2(vals[1][2 * q + 1], w2);
                    half2 e0, e1;
                    if (first)
                    {
                        e0 = __hmul2(d0, d0);
                        e1 = __hmul2(d1, d1);
                        if (pre_state >= 0)
                        {
                            if (ie1 != pre_state) e0 = __half2half2(H_INF);
                            if (ie1 + 1 != pre_state) e1 = __half2half2(H_INF);
                        }
                    }
                    else
                    {
                        e0 = __hfma2(d0, d0, __half2half2(temp_costs[ie1]));
                        e1 = __hfma2(d1, d1, __half2half2(temp_costs[ie1 + 1]));
                    }
                    qt_h2_update_min(e0, 0x00010001u, me0, mk0);
                    qt_h2_update_min(e1, 0x00010001u, me1, mk1);
                }

                next_cost[2 * q] = me0;
                next_cost[2 * q + 1] = me1;
                if (write)
                {
                    uint32_t nibble = (mk0 & 1u) | ((mk0 >> 15) & 2u) | ((mk1 & 1u) << 2) | ((mk1 >> 13) & 8u);
                    kbits |= (nibble << (4 * q));
                }
            }
            if (write)
                reinterpret_cast<uint32_t*>(temp_edges + (size_t) edges_bytes * ri)[thread] = kbits;
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < NQ; ++q)
            {
                const int oe = base_out + 4 * q;
                reinterpret_cast<half2*>(temp_costs)[oe >> 1] = next_cost[2 * q];
                reinterpret_cast<half2*>(temp_costs)[(oe >> 1) + 1] = next_cost[2 * q + 1];
            }
            __syncthreads();
        }
    };

    qt_hybrid_run<cb, edges, WAVA, false, false>(
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, work_counter, num_tiles, wava_wp1,
        sh_in, sh_enc, sh_red, temp_costs, thread, forward,
        [&](int e) { return qt_hybrid_trace<1>(e, 127, false, sh_enc, temp_edges, edges_bytes, read_k); },
        [&](int e, bool write_enc) { return qt_hybrid_trace<1>(e, L - 1, write_enc, sh_enc, temp_edges, edges_bytes, read_k); });
}

#endif  // !USE_ROCM
