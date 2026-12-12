#include "quantize_tiles_instances.cuh"
#include "../quantize_tiles_frac_kernel.cuh"

fp_quantize_tiles_kernel quantize_tiles_frac_kernel_a1_maaaa() { return quantize_tiles_frac_kernel<1, 0xaaaau>; }
fp_quantize_tiles_kernel quantize_tiles_frac_kernel_a2_maaaa() { return quantize_tiles_frac_kernel<2, 0xaaaau>; }
fp_quantize_tiles_kernel quantize_tiles_frac_kernel_a3_maaaa() { return quantize_tiles_frac_kernel<3, 0xaaaau>; }

#if !defined(USE_ROCM)
fp_quantize_tiles_hybrid_kernel quantize_tiles_frac_hybrid_kernel_a1_maaaa(bool wava) { return wava ? quantize_tiles_frac_hybrid_kernel<1, true> : quantize_tiles_frac_hybrid_kernel<1, false>; }
fp_quantize_tiles_hybrid_kernel quantize_tiles_frac_hybrid_kernel_a2_maaaa(bool wava) { return wava ? quantize_tiles_frac_hybrid_kernel<2, true> : quantize_tiles_frac_hybrid_kernel<2, false>; }
fp_quantize_tiles_hybrid_kernel quantize_tiles_frac_hybrid_kernel_a3_maaaa(bool wava) { return wava ? quantize_tiles_frac_hybrid_kernel<3, true> : quantize_tiles_frac_hybrid_kernel<3, false>; }
#endif
