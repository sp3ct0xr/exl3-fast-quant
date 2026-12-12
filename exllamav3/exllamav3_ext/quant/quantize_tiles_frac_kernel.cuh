#pragma once

// Fractional-rate trellis quantizer (experimental). The bit stream advances by KA bits into even
// positions and KB bits into odd positions of the L-weight tail-biting ring, so a tile occupies
// L * (KA + KB) / 2 bits, e.g. (1, 2) = 1.5 bits per weight. The 16-bit window and the codebooks are
// those of quantize_tiles_kernel; only the node widths alternate: the node between positions i-1
// and i is the (16 - D(i))-bit overlap of their windows, D(i) = KA for even i, KB for odd i. Every
// step still evaluates all 65536 window values, grouped as 2^(16-KOUT) out-nodes x 2^KOUT
// candidates whose in-node is the window's top 16-KIN bits. Generic path: costs in global scratch
// (like K = 1), one block of 512 threads per tile, L = 256 only.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include "../util.h"
#include "../util.cuh"
#include "codebook.cuh"

#ifndef H_INF
#define H_INF __ushort_as_half(0x7c00)
#endif

#define QTF_NT 512

// mul1 codebook only: the fractional rates exist for new quants, the 3INST/MCG codebooks are legacy
template <int KIN, int KOUT>
__device__ __forceinline__ void qt_frac_step
(
    const half w,
    const half* __restrict__ costs_in,
    half* __restrict__ costs_out,
    uint16_t* __restrict__ hist_row,
    const bool first,
    const int pre_state,
    const bool write_hist,
    const int thread
)
{
    constexpr int Kr = 16 - KOUT;
    constexpr int max_q = 1 << KOUT;
    constexpr int edges_out = 65536 >> KOUT;
    const half2 w2 = __half2half2(w);
    const half2 inf2 = __half2half2(H_INF);

    for (int out_edge_idx = 2 * thread; out_edge_idx < edges_out; out_edge_idx += 2 * QTF_NT)
    {
        int in_edge_idx = out_edge_idx >> KIN;
        uint32_t product0 = out_edge_idx * 0x83DCD12Du;
        uint32_t product1 = product0 + 0x83DCD12Du;
        half2 decoded2 = decode_mul1_product_2(product0, product1);
        half2 dh2 = __hsub2(decoded2, w2);
        half2 min_err2;
        if (first)
        {
            min_err2 = __hmul2(dh2, dh2);
            if (pre_state >= 0 && in_edge_idx != pre_state) min_err2 = inf2;
        }
        else
            min_err2 = __hfma2(dh2, dh2, __half2half2(costs_in[in_edge_idx]));
        int min_in_edge0 = in_edge_idx;
        int min_in_edge1 = in_edge_idx;

        #pragma unroll
        for (int k = 1; k < max_q; ++k)
        {
            const int state0 = (k << Kr) | out_edge_idx;
            in_edge_idx = state0 >> KIN;
            constexpr uint32_t product_step = 0x83DCD12Du << Kr;
            product0 += product_step;
            product1 += product_step;
            decoded2 = decode_mul1_product_2(product0, product1);
            dh2 = __hsub2(decoded2, w2);
            half2 err2;
            if (first)
            {
                err2 = __hmul2(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state) err2 = inf2;
            }
            else
                err2 = __hfma2(dh2, dh2, __half2half2(costs_in[in_edge_idx]));
            if (__hlt(__low2half(err2), __low2half(min_err2)))
            {
                min_err2 = __halves2half2(__low2half(err2), __high2half(min_err2));
                min_in_edge0 = in_edge_idx;
            }
            if (__hlt(__high2half(err2), __high2half(min_err2)))
            {
                min_err2 = __halves2half2(__low2half(min_err2), __high2half(err2));
                min_in_edge1 = in_edge_idx;
            }
        }

        reinterpret_cast<half2*>(costs_out)[out_edge_idx >> 1] = min_err2;
        if (write_hist)
        {
            hist_row[out_edge_idx] = (uint16_t) min_in_edge0;
            hist_row[out_edge_idx + 1] = (uint16_t) min_in_edge1;
        }
    }
}

// D(i) = KA + bit (i mod 16) of MASK: a period-16 pattern of KA- and (KA+1)-bit steps, so the rate is
// KA + popcount(MASK) / 16 in steps of 1/16 bit (MASK 0xAAAA = alternating = KA + 0.5)
template <int KA, uint32_t MASK, int L = 256>
__global__ __launch_bounds__(QTF_NT, 2)
void quantize_tiles_frac_kernel
(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    half* __restrict__ temp_costs_ptr,
    uint16_t* __restrict__ temp_edges_ptr,
    const half2* __restrict__ lut,
    const int
)
{
    static_assert(L % 32 == 0, "the 16-position pattern must tile both halves of the ring");
    constexpr int NT = QTF_NT;
    constexpr int NW = NT / 32;
    constexpr int KB = KA + 1;
    constexpr int edges_max = 65536 >> KA;      // widest node space (out-width of the narrower shift)
    // Both passes end on position L - 1 or L / 2 - 1, whose out-width is set by D(0) (ring wrap)
    constexpr int edges_last = 65536 >> (KA + (MASK & 1));

    extern __shared__ uint8_t shbuf[];
    uint8_t* sh = shbuf;
    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + L * tile_idx;
    float* output_tile = output_tiles_ptr + L * tile_idx;
    uint16_t* output_indices = output_indices_ptr + L * tile_idx;
    uint16_t* temp_edges = temp_edges_ptr + (size_t) L * edges_max * tile_idx;

    half* sh_input_tile = (half*) sh; sh += L * sizeof(half);
    int* sh_idx = (int*) sh; sh += 32 * sizeof(int);

    half* temp_costs = temp_costs_ptr + (size_t) 2 * edges_max * tile_idx;
    half* temp_costs_inc = temp_costs + edges_max;

    for (int i = thread; i < L; i += NT) sh_input_tile[i] = __float2half_rn(input_tile[i]);
    __syncthreads();

    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    auto forward = [&](int roll, int pre_state)
    {
        for (int i = 0; i < L; ++i)
        {
            const int ri = ring(i, roll);
            half* t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;
            const bool first = i == 0;
            // The first pass only traces back to position 0, so its history for the rolled second
            // half (ri >= L / 2) is never read
            const bool write_hist = pre_state >= 0 || ri < L / 2;
            uint16_t* hist_row = temp_edges + (size_t) edges_max * ri;
            const half w = sh_input_tile[ri];
            // KIN = D(ri), KOUT = D(ri + 1)
            const int din = (MASK >> (ri & 15)) & 1, dout = (MASK >> ((ri + 1) & 15)) & 1;
            switch (din * 2 + dout)
            {
                case 0: qt_frac_step<KA, KA>(w, temp_costs_inc, temp_costs, hist_row, first, pre_state, write_hist, thread); break;
                case 1: qt_frac_step<KA, KB>(w, temp_costs_inc, temp_costs, hist_row, first, pre_state, write_hist, thread); break;
                case 2: qt_frac_step<KB, KA>(w, temp_costs_inc, temp_costs, hist_row, first, pre_state, write_hist, thread); break;
                default: qt_frac_step<KB, KB>(w, temp_costs_inc, temp_costs, hist_row, first, pre_state, write_hist, thread); break;
            }
            __syncthreads();
        }
    };

    auto argmin_cost = [&]()
    {
        uint32_t best = 0x7c00ffffu;
        for (int e = thread; e < edges_last; e += NT)
        {
            unsigned v = e & 1023;
            unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
            unsigned key = ((uint32_t) __half_as_ushort(temp_costs[e]) << 16) | rank;
            best = min(best, key);
        }
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            best = min(best, __shfl_xor_sync(0xffffffff, best, offset));
        if ((thread & 31) == 0)
            ((uint32_t*) sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((uint32_t*) sh_idx)[thread] : 0x7c00ffffu;
            #pragma unroll
            for (int offset = 16; offset; offset >>= 1)
                best = min(best, __shfl_xor_sync(0xffffffff, best, offset));
        }
        unsigned rank = best & 65535;
        unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                const int prev_edge = (int) temp_edges[(size_t) edges_max * ri + edge];
                const int kin = KA + ((MASK >> (ri & 15)) & 1);
                const int encoded = ((prev_edge << kin) | edge) & 0xFFFF;
                edge = prev_edge;
                if (write)
                {
                    output_indices[ri] = (uint16_t) encoded;
                    output_tile[ri] = __half2float(decode_3inst<2>(encoded));
                }
                else if (ri == 0) break;
            }
        }
        if (thread == 0) sh_idx[0] = edge;
        __syncthreads();
        return sh_idx[0];
    };

    forward(L / 2, -1);
    int end_state = backward(L / 2, false, argmin_cost());
    forward(0, end_state);
    backward(0, true, end_state);
}

#if !defined(USE_ROCM)

// ---------------------------------------------------------------------------------------------------------
// "Hybrid" half-integer-rate quantizer (CUDA only): K = KA + 0.5 (MASK 0xAAAA: KA-bit steps at even positions,
// (KA + 1)-bit steps at odd ones), mul1 codebook, 256-element tiles, KA = 1, 2, 3. Same structure as
// quantize_tiles_hybrid_kernel (quantize_tiles_optimized.cuh): the codebook slice of a thread lives in 32 half2
// registers (decoded once; the odd steps use the candidate index (k << 1) | b into the same registers), costs
// stay in shared memory, the traceback keeps only the branch index (2 / 4 bits per state), blocks are
// persistent. The default (WAVA = false) is bit-identical to quantize_tiles_frac_kernel. WAVA = true and HMR != 0
// behave as in the integer-rate kernels (warm-start tail-biting closure, tagged half2 minimum)
// ---------------------------------------------------------------------------------------------------------

#include "quantize_tiles_optimized.cuh"

template <int KA, bool WAVA>
__global__ __launch_bounds__(1024, 1) void quantize_tiles_frac_hybrid_kernel(
    const float* __restrict__ input_tiles_ptr, float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr, uint8_t* __restrict__ temp_edges_slots,
    int* __restrict__ work_counter, const int num_tiles, const int wava_wp1)
{
    static_assert(KA >= 1 && KA <= 3);
    constexpr int L = 256;
    constexpr int KB = KA + 1;
    constexpr int KrA = 16 - KA;
    constexpr int KrB = 16 - KB;
    constexpr int max_qA = 1 << KA;
    constexpr int max_qB = 1 << KB;
    constexpr int edges_A = 65536 >> KA;
    constexpr int edges_B = 65536 >> KB;
    constexpr int NQ = edges_B / (4 * 1024);
    constexpr int even_bytes = KA == 1 ? (edges_B >> 2) : (edges_B >> 1);
    constexpr int odd_bytes = 4096;
    constexpr int pair_bytes = even_bytes + odd_bytes;
    constexpr int in_step_e = 1 << (KrB - KA);
    constexpr int in_step_o = 1 << (KrA - KB);

    const int thread = threadIdx.x;
    const int base_out = thread * (4 * NQ);
    uint8_t* slot = temp_edges_slots + (size_t) qt_frac_hybrid_slot_bytes(KA) * blockIdx.x;

    extern __shared__ uint8_t shbuf[];
    half* sh_in = reinterpret_cast<half*>(shbuf);
    uint16_t* sh_enc = reinterpret_cast<uint16_t*>(shbuf);
    uint32_t* sh_red = reinterpret_cast<uint32_t*>(shbuf + L * sizeof(half) + 64);
    half* costs_A = reinterpret_cast<half*>(shbuf + L * sizeof(half) + 64 + 128);
    half* costs_B = costs_A + edges_A;

    half2 vals[NQ][2][max_qB];
    #pragma unroll
    for (int q = 0; q < NQ; ++q)
    {
        const uint32_t oe = (uint32_t) (base_out + 4 * q);
        #pragma unroll
        for (int k = 0; k < max_qB; ++k)
        {
            const uint32_t st = ((uint32_t) k << KrB) | oe;
            vals[q][0][k] = decode_3inst_2<2>(st, st + 1);
            vals[q][1][k] = decode_3inst_2<2>(st + 2, st + 3);
        }
    }

    // Even position ri: KA-bit in-nodes (costs_A), KB-bit out-nodes (costs_B)
    auto step_even = [&](int ri, bool first, int pre_state, bool write)
    {
        const half2 w2 = __half2half2(sh_in[ri]);
        uint32_t packed_k = 0;
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
        {
            const int oe = base_out + 4 * q;
            int ie = oe >> KA;
            half2 d0 = __hsub2(vals[q][0][0], w2);
            half2 d1 = __hsub2(vals[q][1][0], w2);
            half2 me0, me1;
            half2 inc0, inc1;
            if (!first)
            {
                if constexpr (KA == 1)
                {
                    const half2 c01 = reinterpret_cast<const half2*>(costs_A)[ie >> 1];
                    inc0 = __low2half2(c01);
                    inc1 = __high2half2(c01);
                }
                else
                {
                    inc0 = inc1 = __half2half2(costs_A[ie]);
                }
                me0 = __hfma2(d0, d0, inc0);
                me1 = __hfma2(d1, d1, inc1);
            }
            else
            {
                me0 = __hmul2(d0, d0);
                me1 = __hmul2(d1, d1);
                if (pre_state >= 0)
                {
                    if (ie != pre_state) me0 = __half2half2(H_INF);
                    if (ie + (KA == 1 ? 1 : 0) != pre_state) me1 = __half2half2(H_INF);
                }
            }
            uint32_t mk0 = 0, mk1 = 0;
            #pragma unroll
            for (int k = 1; k < max_qB; ++k)
            {
                ie += in_step_e;
                d0 = __hsub2(vals[q][0][k], w2);
                d1 = __hsub2(vals[q][1][k], w2);
                half2 e0, e1;
                if (!first)
                {
                    if constexpr (KA == 1)
                    {
                        const half2 c01 = reinterpret_cast<const half2*>(costs_A)[ie >> 1];
                        inc0 = __low2half2(c01);
                        inc1 = __high2half2(c01);
                    }
                    else
                    {
                        inc0 = inc1 = __half2half2(costs_A[ie]);
                    }
                    e0 = __hfma2(d0, d0, inc0);
                    e1 = __hfma2(d1, d1, inc1);
                }
                else
                {
                    e0 = __hmul2(d0, d0);
                    e1 = __hmul2(d1, d1);
                    if (pre_state >= 0)
                    {
                        if (ie != pre_state) e0 = __half2half2(H_INF);
                        if (ie + (KA == 1 ? 1 : 0) != pre_state) e1 = __half2half2(H_INF);
                    }
                }
                const uint32_t kp = (uint32_t) k | ((uint32_t) k << 16);
                qt_h2_update_min(e0, kp, me0, mk0);
                qt_h2_update_min(e1, kp, me1, mk1);
            }
            uint2 cv;
            cv.x = *reinterpret_cast<const uint32_t*>(&me0);
            cv.y = *reinterpret_cast<const uint32_t*>(&me1);
            reinterpret_cast<uint2*>(costs_B)[oe >> 2] = cv;
            if constexpr (KA == 1)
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
            uint8_t* row = slot + (size_t) pair_bytes * (ri >> 1);
            if constexpr (KA == 3) reinterpret_cast<uint16_t*>(row)[thread] = (uint16_t) packed_k;
            else reinterpret_cast<uint32_t*>(row)[thread] = packed_k;
        }
        __syncthreads();
    };

    // Odd position ri: KB-bit in-nodes (costs_B), KA-bit out-nodes (costs_A) = two halves b of edges_B nodes each
    auto step_odd = [&](int ri, bool write)
    {
        const half2 w2 = __half2half2(sh_in[ri]);
        #pragma unroll
        for (int b = 0; b < 2; ++b)
        {
            uint32_t packed_k = 0;
            #pragma unroll
            for (int q = 0; q < NQ; ++q)
            {
                const int oe = base_out + 4 * q;
                int ie = (b << (KrB - KB)) | (oe >> KB);
                half2 d0 = __hsub2(vals[q][0][b], w2);
                half2 d1 = __hsub2(vals[q][1][b], w2);
                const half2 inc = __half2half2(costs_B[ie]);
                half2 me0 = __hfma2(d0, d0, inc);
                half2 me1 = __hfma2(d1, d1, inc);
                uint32_t mk0 = 0, mk1 = 0;
                #pragma unroll
                for (int k = 1; k < max_qA; ++k)
                {
                    ie += in_step_o;
                    d0 = __hsub2(vals[q][0][(k << 1) | b], w2);
                    d1 = __hsub2(vals[q][1][(k << 1) | b], w2);
                    const half2 incs = __half2half2(costs_B[ie]);
                    half2 e0 = __hfma2(d0, d0, incs);
                    half2 e1 = __hfma2(d1, d1, incs);
                    const uint32_t kp = (uint32_t) k | ((uint32_t) k << 16);
                    qt_h2_update_min(e0, kp, me0, mk0);
                    qt_h2_update_min(e1, kp, me1, mk1);
                }
                uint2 cv;
                cv.x = *reinterpret_cast<const uint32_t*>(&me0);
                cv.y = *reinterpret_cast<const uint32_t*>(&me1);
                reinterpret_cast<uint2*>(costs_A)[(oe + b * edges_B) >> 2] = cv;
                if constexpr (KA == 1)
                {
                    uint32_t nib = (mk0 & 1u) | ((mk0 >> 15) & 2u) | ((mk1 & 1u) << 2) | ((mk1 >> 13) & 8u);
                    packed_k |= (nib << (4 * q));
                }
                else if constexpr (KA == 2)
                {
                    uint32_t b4 = (mk0 & 3u) | ((mk0 >> 14) & 0x0cu) | ((mk1 & 3u) << 4) | ((mk1 >> 10) & 0xc0u);
                    packed_k |= (b4 << (8 * q));
                }
                else
                {
                    packed_k = (mk0 & 15u) | ((mk0 >> 12) & 0xf0u) | (((mk1 & 15u) | ((mk1 >> 12) & 0xf0u)) << 8);
                }
            }
            if (write)
            {
                uint8_t* row = slot + (size_t) pair_bytes * (ri >> 1) + even_bytes + b * 2048;
                reinterpret_cast<uint16_t*>(row)[thread] = (uint16_t) packed_k;
            }
        }
        __syncthreads();
    };

    // Steps start_pos, start_pos + 1, ... (start_pos even), num_steps of them; history written from step write_from on
    auto forward = [&](int start_pos, int num_steps, int write_from, bool continued, int pre_state)
    {
        #pragma unroll 1
        for (int p = 0; p < (num_steps >> 1); ++p)
        {
            const int ri = (start_pos + 2 * p) & 255;
            const bool w = 2 * p >= write_from;
            step_even(ri, p == 0 && !continued, pre_state, w);
            step_odd(ri + 1, w);
        }
    };

    auto read_k_even = [&](const uint8_t* row, int e)
    {
        return KA == 1 ? ((row[e >> 2] >> ((e & 3) * 2)) & 3) : ((row[e >> 1] >> ((e & 1) * 4)) & 15);
    };
    auto read_k_odd = [&](const uint8_t* row, int e)
    {
        const uint8_t* r = row + (e >> KrB) * 2048;
        const int o = e & (edges_B - 1);
        if constexpr (KA == 1) return (int) ((r[o >> 3] >> (o & 7)) & 1);
        else if constexpr (KA == 2) return (int) ((r[o >> 2] >> ((o & 3) * 2)) & 3);
        else return (int) ((r[o >> 1] >> ((o & 1) * 4)) & 15);
    };

    // Trace pairs p_hi .. 0 back from the out-node e of position 2 * p_hi + 1; returns the in-node of position 0
    auto trace = [&](int e, int p_hi, bool write_enc)
    {
        for (int p = p_hi; p >= 0; --p)
        {
            const uint8_t* row = slot + (size_t) pair_bytes * p;
            int k = read_k_odd(row + even_bytes, e);
            int enc = (k << KrA) | e;
            if (write_enc) sh_enc[2 * p + 1] = (uint16_t) enc;
            e = enc >> KB;
            k = read_k_even(row, e);
            enc = (k << KrB) | e;
            if (write_enc) sh_enc[2 * p] = (uint16_t) enc;
            e = enc >> KA;
        }
        return e;
    };

    qt_hybrid_run<2, edges_A, WAVA, true, true>(
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, work_counter, num_tiles, wava_wp1,
        sh_in, sh_enc, sh_red, costs_A, thread, forward,
        [&](int e) { return trace(e, 63, false); },
        [&](int e, bool write_enc) { return trace(e, 127, write_enc); });
}

#endif
