#include "quantize_tiles_instances.cuh"
#include "../quantize_tiles_optimized.cuh"

fp_quantize_tiles_kernel quantize_tiles_kernel_k5_cb0(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<5, 0> : quantize_tiles_kernel<5, 0>; }
fp_quantize_tiles_kernel quantize_tiles_kernel_k5_cb1(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<5, 1> : quantize_tiles_kernel<5, 1>; }
fp_quantize_tiles_kernel quantize_tiles_kernel_k5_cb2(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<5, 2> : quantize_tiles_kernel<5, 2>; }
fp_quantize_tiles_kernel quantize_tiles_kernel_k5_cb2_row(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<5, 2, 0> : quantize_tiles_kernel<5, 2, 0>; }

#if !defined(USE_ROCM)
fp_quantize_tiles_hybrid_kernel quantize_tiles_hybrid_kernel_k5(int cb, bool wava)
{
    if (wava) return cb == 0 ? quantize_tiles_hybrid_wg_kernel<5, 0, true> : cb == 1 ? quantize_tiles_hybrid_wg_kernel<5, 1, true> : quantize_tiles_hybrid_wg_kernel<5, 2, true>;
    return cb == 0 ? quantize_tiles_hybrid_wg_kernel<5, 0, false> : cb == 1 ? quantize_tiles_hybrid_wg_kernel<5, 1, false> : quantize_tiles_hybrid_wg_kernel<5, 2, false>;
}
#endif
