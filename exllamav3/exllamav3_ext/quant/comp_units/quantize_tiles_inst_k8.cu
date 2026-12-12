#include "quantize_tiles_instances.cuh"
#include "../quantize_tiles_optimized.cuh"

fp_quantize_tiles_kernel quantize_tiles_kernel_k8_cb0(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<8, 0> : quantize_tiles_kernel<8, 0>; }
fp_quantize_tiles_kernel quantize_tiles_kernel_k8_cb1(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<8, 1> : quantize_tiles_kernel<8, 1>; }
fp_quantize_tiles_kernel quantize_tiles_kernel_k8_cb2(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<8, 2> : quantize_tiles_kernel<8, 2>; }
fp_quantize_tiles_kernel quantize_tiles_kernel_k8_cb2_row(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<8, 2, 0> : quantize_tiles_kernel<8, 2, 0>; }

#if !defined(USE_ROCM)
fp_quantize_tiles_hybrid_kernel quantize_tiles_hybrid_kernel_k8(int cb, bool wava)
{
    if (wava) return cb == 0 ? quantize_tiles_hybrid_wg_kernel<8, 0, true> : cb == 1 ? quantize_tiles_hybrid_wg_kernel<8, 1, true> : quantize_tiles_hybrid_wg_kernel<8, 2, true>;
    return cb == 0 ? quantize_tiles_hybrid_wg_kernel<8, 0, false> : cb == 1 ? quantize_tiles_hybrid_wg_kernel<8, 1, false> : quantize_tiles_hybrid_wg_kernel<8, 2, false>;
}
#endif
