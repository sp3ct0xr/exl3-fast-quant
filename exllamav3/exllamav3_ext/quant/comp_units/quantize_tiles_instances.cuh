#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

typedef void (*fp_quantize_tiles_kernel)(const float*, float*, uint16_t*, half*, uint16_t*, const half2*, int);

fp_quantize_tiles_kernel quantize_tiles_kernel_k1_cb0(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k1_cb1(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k1_cb2(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k2_cb0(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k2_cb1(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k2_cb2(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k3_cb0(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k3_cb1(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k3_cb2(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k4_cb0(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k4_cb1(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k4_cb2(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k5_cb0(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k5_cb1(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k5_cb2(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k6_cb0(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k6_cb1(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k6_cb2(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k7_cb0(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k7_cb1(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k7_cb2(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k8_cb0(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k8_cb1(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k8_cb2(bool optimized = false);
// Row instances (mul1 codebook only): the ring length is a launch argument
fp_quantize_tiles_kernel quantize_tiles_kernel_k1_cb2_row(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k2_cb2_row(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k3_cb2_row(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k4_cb2_row(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k5_cb2_row(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k6_cb2_row(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k7_cb2_row(bool optimized = false);
fp_quantize_tiles_kernel quantize_tiles_kernel_k8_cb2_row(bool optimized = false);


// Fractional-rate instances (mul1 codebook only): quantize_tiles_frac_kernel<KA, MASK>, rate KA + popcount(MASK)/16
fp_quantize_tiles_kernel quantize_tiles_frac_kernel_a1_maaaa();
fp_quantize_tiles_kernel quantize_tiles_frac_kernel_a2_maaaa();
fp_quantize_tiles_kernel quantize_tiles_frac_kernel_a3_maaaa();

#if !defined(USE_ROCM)
// Hybrid dense specializations (K = 1..6 and 8, 256-element tiles): persistent blocks, sub-byte/warp-group history.
// The argument selects the warm-start (WAVA) variant
typedef void (*fp_quantize_tiles_hybrid_kernel)(const float*, float*, uint16_t*, uint8_t*, int*, int, int);

fp_quantize_tiles_hybrid_kernel quantize_tiles_hybrid_kernel_k1(int cb, bool wava);
fp_quantize_tiles_hybrid_kernel quantize_tiles_hybrid_kernel_k2(int cb, bool wava);
fp_quantize_tiles_hybrid_kernel quantize_tiles_hybrid_kernel_k3(int cb, bool wava);
fp_quantize_tiles_hybrid_kernel quantize_tiles_hybrid_kernel_k4(int cb, bool wava);
fp_quantize_tiles_hybrid_kernel quantize_tiles_hybrid_kernel_k5(int cb, bool wava);
fp_quantize_tiles_hybrid_kernel quantize_tiles_hybrid_kernel_k6(int cb, bool wava);
fp_quantize_tiles_hybrid_kernel quantize_tiles_hybrid_kernel_k8(int cb, bool wava);

__host__ __device__ constexpr int qt_frac_hybrid_shmem(int ka)
{
    return 256 * 2 + 64 + 128 + ((65536 >> ka) + (65536 >> (ka + 1))) * 2;
}

// History bytes of one block's slot: 128 position pairs, each an even row (KB-bit index per state, 2 / 4 / 4 bits)
// followed by an odd row (KA-bit index per state, packed 1 / 2 / 4 bits)
__host__ __device__ constexpr int qt_frac_hybrid_slot_bytes(int ka)
{
    return 128 * (ka == 3 ? 6144 : 8192);
}

// Hybrid half-integer-rate kernels (KA = 1, 2, 3, MASK 0xAAAA, mul1): sub-byte history, persistent blocks
fp_quantize_tiles_hybrid_kernel quantize_tiles_frac_hybrid_kernel_a1_maaaa(bool wava);
fp_quantize_tiles_hybrid_kernel quantize_tiles_frac_hybrid_kernel_a2_maaaa(bool wava);
fp_quantize_tiles_hybrid_kernel quantize_tiles_frac_hybrid_kernel_a3_maaaa(bool wava);
#endif
