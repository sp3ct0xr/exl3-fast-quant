#include <cuda_fp16.h>
#include "quantize.cuh"
#include <array>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <map>
#include <cstdlib>
#include <algorithm>
#include "../util.h"
#include "../util.cuh"
#include "codebook.cuh"
#include "exl3_devctx.cuh"
#include <cmath>
#include <cstring>

#define H_INF __ushort_as_half(0x7c00)

#include "comp_units/quantize_tiles_instances.cuh"
#include "quantize_tiles_kernel.cuh"

#define __(i, cb) quantize_tiles_kernel_k##i##_cb##cb()
static const std::array<fp_quantize_tiles_kernel, 24> quantize_tiles_kernel_instances
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2)
};
#undef __

// Embedding rows of any even length (one ring per row), mul1 codebook only
#define __(i) quantize_tiles_kernel_k##i##_cb2_row()
static const std::array<fp_quantize_tiles_kernel, 8> quantize_tiles_kernel_instances_row
{
    __(1), __(2), __(3), __(4), __(5), __(6), __(7), __(8)
};
#undef __

// Keep original instances for architectures outside the sm_120 tuning target.
#define __(i, cb) quantize_tiles_kernel_k##i##_cb##cb(true)
static const std::array<fp_quantize_tiles_kernel, 24> quantize_tiles_optimized_instances
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2)
};
#undef __

// Embedding rows of any even length (one ring per row), mul1 codebook only
#define __(i) quantize_tiles_kernel_k##i##_cb2_row(true)
static const std::array<fp_quantize_tiles_kernel, 8> quantize_tiles_optimized_instances_row
{
    __(1), __(2), __(3), __(4), __(5), __(6), __(7), __(8)
};
#undef __


template <int cb>
__global__ void quantize_codebook_kernel(half* table)
{
    int state = blockIdx.x * blockDim.x + threadIdx.x;
    table[state] = decode_3inst<cb>(state);
}

static const half2* quantize_codebook(int device, int cb, const at::Tensor& input)
{
    // Per-host-thread cache; the event permits safe reuse on another CUDA stream.
    struct Entry { at::Tensor table; at::cuda::CUDAEvent ready; };
    thread_local std::map<std::pair<int, int>, Entry> tables;
    auto& entry = tables[{device, cb}];
    auto stream = at::cuda::getCurrentCUDAStream();
    if (!entry.table.defined())
    {
        entry.table = at::empty({65536}, input.options().dtype(at::kHalf));
        auto* ptr = reinterpret_cast<half*>(entry.table.data_ptr());
        if (cb == 0) quantize_codebook_kernel<0><<<256, 256, 0, stream.stream()>>>(ptr);
        if (cb == 1) quantize_codebook_kernel<1><<<256, 256, 0, stream.stream()>>>(ptr);
        if (cb == 2) quantize_codebook_kernel<2><<<256, 256, 0, stream.stream()>>>(ptr);
        cuda_check(cudaPeekAtLastError());
        entry.ready.record(stream);
    }
    else entry.ready.block(stream);
    // Protect outstanding uses if the host thread exits and releases its cached tensor.
    c10::cuda::CUDACachingAllocator::recordStream(entry.table.storage().data_ptr(), stream);
    return reinterpret_cast<const half2*>(entry.table.data_ptr());
}


// Which architectures run the dense specializations (quantize_tiles_optimized.cuh) for a given K
// and codebook. On Ada and Ampere, the register-cached decoded values and the global codebook table
// do not pay off for K=3 and K=6. K=7 depends on the codebook.
// Verified SMEM ceilings: sm_120/sm_121 = 101,376 B, sm_100 = 232,448 B.
// EXL3_QT_OPTIMIZED=1/0 forces the choice. The Python scratch allocation asks through quantize_tiles_scratch.
bool quantize_tiles_use_optimized(int major, int minor, int K, int cb)
{
    if (const char* env = std::getenv("EXL3_QT_OPTIMIZED"))
        return env[0] == '1';
#if defined(USE_ROCM)
    // HIP's major is the gfx generation (major == 12 would read as sm_120 on RDNA4), so RDNA gets its own
    // rule: the dense specializations win at K = 1, 2, 3, 4, 5, 8 and at K = 7 with the 3INST/MCG codebooks;
    // K = 6 and K = 7 mul1 run faster on the generic kernel. K = 1 and 2 fit the 64 KB LDS limit because the
    // optimized kernel keeps only its cost arrays in shared memory there (QT_OPTIMIZED_COSTS_ONLY)
    return K == 1 || K == 2 || K == 3 || K == 4 || K == 5 || (K == 7 && cb != 2) || K == 8;
#endif
    if (major == 12) return true;
    if (major == 8 && minor == 9)
        return K == 1 || K == 2 || K == 4 || K == 5 || (K == 7 && cb == 0) || K == 8;
    if (major == 8 && minor == 6)
        return K == 1 || K == 2 || K == 4 || K == 5 || (K == 7 && cb != 2) || K == 8;
    return false;
}

#if !defined(USE_ROCM)
// Hybrid dense specializations (quantize_tiles_optimized.cuh): K = 1..6 and 8, 256-element tiles, persistent
// blocks (1-bit / sub-byte history at K = 1..4, warp groups at K = 5..8). Bit-identical to the upstream dense kernels. EXL3_QT_HYBRID=0 turns them off
static constexpr std::array<fp_quantize_tiles_hybrid_kernel (*)(int, bool), 8> quantize_tiles_hybrid_instances
{
    quantize_tiles_hybrid_kernel_k1, quantize_tiles_hybrid_kernel_k2, quantize_tiles_hybrid_kernel_k3,
    quantize_tiles_hybrid_kernel_k4, quantize_tiles_hybrid_kernel_k5, quantize_tiles_hybrid_kernel_k6,
    nullptr,    // K = 7: the generic dense kernel is as fast
    quantize_tiles_hybrid_kernel_k8
};
#endif

static bool qt_use_hybrid(bool optimized, int K, int L)
{
#if defined(USE_ROCM)
    return false;
#else
    if (const char* env = std::getenv("EXL3_QT_HYBRID"))
        if (env[0] == '0') return false;
    return optimized && L == 256 && ((K >= 1 && K <= 6) || K == 8);
#endif
}

// Half-integer-rate hybrid kernels (quantize_tiles_frac_hybrid_kernel): CUDA, mul1, MASK 0xAAAA, KA = 1..3,
// default-on for sm_12x and opt-in via EXL3_QT_OPTIMIZED=1 on other CUDA archs with shared memory for both
// cost arrays (99 KB at KA = 1). EXL3_QT_OPTIMIZED=0 or EXL3_QT_HYBRID=0 turns them off.
static bool qt_use_hybrid_frac(int device, int KA, int64_t MASK)
{
#if defined(USE_ROCM)
    return false;
#else
    if (const char* env = std::getenv("EXL3_QT_HYBRID"))
        if (env[0] == '0') return false;
    if ((uint32_t) MASK != 0xaaaau || KA < 1 || KA > 3) return false;
    if (const char* opt = std::getenv("EXL3_QT_OPTIMIZED"))
    {
        if (opt[0] != '1') return false;
    }
    else
    {
        const auto* props = at::cuda::getDeviceProperties(device);
        if (props->major != 12) return false;
    }
    return DevCtx::instance().get_smem_max(device) >= qt_frac_hybrid_shmem(KA);
#endif
}

// EXL3_QT_WAVA:
//   - unset / "0": disabled (bit-exact two-pass solve)
//   - "auto": GB10 Pareto defaults per K (MSE <= +0.018% vs upstream, 0 ring violations)
//   - integer n (16..256): fixed warm-up length for all supported hybrid kernels (K = 1..6, 8, 1.5..3.5)
static int qt_wava_wp1(int k2)
{
    static constexpr int auto_wp[17] = {0, 0, 80, 80, 96, 96, 96, 96, 96, 0, 96, 0, 96, 0, 0, 0, 64};
    if (k2 < 2 || k2 > 16 || !auto_wp[k2]) return 0;
    const char* env = std::getenv("EXL3_QT_WAVA");
    if (!env) return 0;
    while (*env == ' ' || *env == '\t') ++env;
    const char* end = env + std::strlen(env);
    while (end > env && (end[-1] == ' ' || end[-1] == '\t')) --end;
    if (end == env) return 0;
    if (end - env == 4 && std::strncmp(env, "auto", 4) == 0) return auto_wp[k2];
    char* parse_end = nullptr;
    const long v = std::strtol(env, &parse_end, 10);
    if (parse_end != end || v <= 0) return 0;
    return v >= 256 ? 256 : (v <= 16 ? 16 : (int) v);
}

#if !defined(USE_ROCM)
static void qt_launch_hybrid(
    fp_quantize_tiles_hybrid_kernel hk, int grid, int threads, int shmem, cudaStream_t stream,
    const at::Tensor& input_tiles, at::Tensor& output_tiles, at::Tensor& output_indices,
    at::Tensor& temp_edges, int num_tiles, int wp1)
{
    int* counter = nullptr;
    at::Tensor counter_t;
    if (num_tiles > grid)
    {
        counter_t = at::empty({1}, input_tiles.options().dtype(at::kInt));
        counter = (int*) counter_t.data_ptr();
        cuda_check(cudaMemsetAsync(counter, 0, sizeof(int), stream));
    }
    hk<<<grid, threads, shmem, stream>>>(
        (const float*) input_tiles.data_ptr(),
        (float*) output_tiles.data_ptr(),
        (uint16_t*) output_indices.data_ptr(),
        (uint8_t*) temp_edges.data_ptr(),
        counter,
        num_tiles,
        wp1);
    cuda_check(cudaPeekAtLastError());
}
#endif

// Row lengths the launch-length instances take: even (the two passes meet at L / 2), and long enough that a
// 16-bit state never wraps onto itself at K = 1
static bool qt_row_length_ok(int L)
{
    return L >= 16 && L <= 4096 && L % 2 == 0;
}

// Kernel and launch geometry for one (K, codebook, L) on the current device: which implementation,
// its block size (read back from the compiled kernel, so a PTX-JIT'd instance launches with the
// size it was built for), dynamic shared memory and the resident blocks per SM
struct QtLaunch
{
    bool optimized;
    fp_quantize_tiles_kernel kernel;
    int num_threads;
    int shmem;
    int blocks_per_sm;
    fp_quantize_tiles_hybrid_kernel hybrid_kernel;
};

static QtLaunch qt_launch(int device, int K, int cb, int L)
{
    const auto* props = at::cuda::getDeviceProperties(device);
    bool optimized = quantize_tiles_use_optimized(props->major, props->minor, K, cb);
    const int edges = 65536 >> K;
    auto calc_shmem = [&](bool opt)
    {
        const int cost_arrays = opt ? (K == 1 ? 1 : 2) : (K >= QT_SHARED_COSTS_MIN_K ? 2 : 0);
        // The costs-only layout (ROCm) drops the staged input tile and the argmin scratch from the
        // optimized kernels' shared memory; the generic kernels keep their layout
        return cost_arrays * edges * (int) sizeof(half)
            + (opt && QT_OPTIMIZED_COSTS_ONLY ? 0 : L * (int) sizeof(half) + 64 + 128);
    };
    int shmem = calc_shmem(optimized);
#if !defined(USE_ROCM)
    // Dynamic SMEM guard: if opt-in EXL3_QT_OPTIMIZED=1 runs on a GPU with less SMEM than requested,
    // fall back cleanly to the non-optimized/generic kernel instead of invalid-arg CUDA errors.
    if (optimized && DevCtx::instance().get_smem_max(device) < shmem)
    {
        optimized = false;
        shmem = calc_shmem(false);
    }
#endif
    const auto& instances = optimized ? quantize_tiles_optimized_instances : quantize_tiles_kernel_instances;
    const auto& instances_row = optimized ? quantize_tiles_optimized_instances_row : quantize_tiles_kernel_instances_row;
    auto kernel = L == 256 ? instances[K - 1 + 8 * cb] : instances_row[K - 1];
    fp_quantize_tiles_hybrid_kernel hybrid_kernel = nullptr;
#if !defined(USE_ROCM)
    if (qt_use_hybrid(optimized, K, L))
        hybrid_kernel = quantize_tiles_hybrid_instances[K - 1](cb, qt_wava_wp1(2 * K) > 0);
#endif
    const void* attr_fn = hybrid_kernel ? (const void*) hybrid_kernel : (const void*) kernel;
#if defined(USE_ROCM)
    // Fail with a usable message rather than the attribute call's generic CUDA error
    TORCH_CHECK(shmem <= (int) props->sharedMemPerBlock,
                "quantize_tiles: K = ", K, " needs ", shmem, " bytes of shared memory, the device has ",
                (int) props->sharedMemPerBlock);
#endif
    cuda_check(cudaFuncSetAttribute(attr_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem));
    cudaFuncAttributes attr;
    cuda_check(cudaFuncGetAttributes(&attr, attr_fn));
    int blocks_per_sm;
    cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, attr_fn, attr.maxThreadsPerBlock, shmem));
    return {optimized, kernel, attr.maxThreadsPerBlock, shmem, blocks_per_sm, hybrid_kernel};
}

// For the Python scratch allocation: whether the dense specialization runs for this configuration
// (byte / bit history layout) and the number of tiles one wave keeps resident
std::tuple<bool, int64_t> quantize_tiles_scratch(int device, int K, bool mcg, bool mul1, int L)
{
    const c10::cuda::CUDAGuard device_guard(device);
    TORCH_CHECK(K >= 1 && K <= 8, "quantize_tiles_scratch: K must be 1..8");
    TORCH_CHECK(L == 256 || (qt_row_length_ok(L) && mul1),
                "quantize_tiles_scratch: tile length must be 256, or an even row length with the mul1 codebook");
    auto launch = qt_launch(device, K, mul1 ? 2 : mcg ? 1 : 0, L);
    return {launch.optimized, (int64_t) launch.blocks_per_sm * DevCtx::instance().get_num_sms(device)};
}


void quantize_tiles
(
    at::Tensor input_tiles,
    at::Tensor output_tiles,
    at::Tensor output_indices,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    int K,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input_tiles.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input_tiles, 2);
    const int L = input_tiles.size(1);
    TORCH_CHECK(L == 256 || qt_row_length_ok(L), "quantize_tiles tile length must be 256 or an even row length");
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_indices);
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_tiles);
    TORCH_CHECK_DTYPE(input_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_indices, kShort);
    TORCH_CHECK(K >= 1 && K <= 8, "quantize_tiles K must be in range 1..8");

    const int edges = 65536 >> K;
    const int num_tiles = input_tiles.size(0);

    for (const auto& tensor : {input_tiles, output_tiles, output_indices, temp_costs, temp_edges})
    {
        TORCH_CHECK(tensor.device() == input_tiles.device(), "quantize_tiles tensors must share a device");
        TORCH_CHECK(tensor.is_contiguous(), "quantize_tiles tensors must be contiguous");
    }
    TORCH_CHECK_DTYPE(temp_costs, kHalf);
    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;
    TORCH_CHECK(L == 256 || cb == 2, "quantize_tiles row lengths require the mul1 codebook");

    // No tiles: nothing to quantize, no scratch needed
    if (!num_tiles) return;

    TORCH_CHECK(input_tiles.is_cuda(), "quantize_tiles: input must be on CUDA");
    TORCH_CHECK(temp_costs.numel() > 0, "quantize_tiles requires nonempty cost scratch");
    int device;
    cuda_check(cudaGetDevice(&device));
    const auto launch = qt_launch(device, K, cb, L);
    const bool optimized = launch.optimized;
    const auto kernel = launch.kernel;
    const int num_threads = launch.num_threads;
    const int shmem = launch.shmem;
    const int blocks_per_sm = launch.blocks_per_sm;
    int64_t scratch_tiles;
    if (optimized)
    {
        TORCH_CHECK(temp_edges.scalar_type() == at::kByte || temp_edges.scalar_type() == at::kShort,
                    "quantize_tiles optimized history must be byte or short storage");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(temp_edges.data_ptr()) % (K == 1 || (launch.hybrid_kernel && (K <= 3 || K >= 5)) ? 4 : 2) == 0,
                    "quantize_tiles history has insufficient alignment");
        const int hist_div = K == 1 ? 8 : (launch.hybrid_kernel && K <= 4 ? (K == 2 ? 4 : 2) : 1);
        const int history_bytes = L * edges / hist_div;
        scratch_tiles = temp_edges.numel() * temp_edges.element_size() / history_bytes;
    }
    else
    {
        TORCH_CHECK_DIM(temp_costs, 3);
        TORCH_CHECK_SIZE(temp_costs, 1, 2);
        TORCH_CHECK_SIZE(temp_costs, 2, edges);
        TORCH_CHECK_DTYPE(temp_edges, kShort);
        TORCH_CHECK_DIM(temp_edges, 3);
        TORCH_CHECK_SIZE(temp_edges, 1, L);
        TORCH_CHECK_SIZE(temp_edges, 2, edges);
        scratch_tiles = MIN(temp_costs.size(0), temp_edges.size(0));
    }
    const int max_batch_size = (int) MIN(scratch_tiles, (int64_t) blocks_per_sm * DevCtx::instance().get_num_sms(device));
    TORCH_CHECK(max_batch_size > 0, "quantize_tiles scratch must hold at least one tile");
    const half2* lut = optimized && K == 6 && !launch.hybrid_kernel ? quantize_codebook(device, cb, input_tiles) : nullptr;

#if !defined(USE_ROCM)
    if (launch.hybrid_kernel)
    {
        // Persistent blocks, one history slot each; tiles beyond the first wave are pulled from a counter
        qt_launch_hybrid(
            launch.hybrid_kernel, MIN(max_batch_size, num_tiles), num_threads, shmem, stream,
            input_tiles, output_tiles, output_indices, temp_edges, num_tiles, qt_wava_wp1(2 * K));
        return;
    }
#endif

    for (int batch_i = 0; batch_i < num_tiles; batch_i += max_batch_size)
    {
        const int bsz = MIN(max_batch_size, num_tiles - batch_i);
        kernel<<<bsz, num_threads, shmem, stream>>>
        (
            ((const float*) input_tiles.data_ptr()) + (int64_t) L * batch_i,
            ((float*) output_tiles.data_ptr()) + (int64_t) L * batch_i,
            ((uint16_t*) output_indices.data_ptr()) + (int64_t) L * batch_i,
            (half*) temp_costs.data_ptr(),
            (uint16_t*) temp_edges.data_ptr(),
            lut,
            L
        );
        cuda_check(cudaPeekAtLastError());
    }
}

// Fractional-rate quantizer, mul1 codebook only: KA bits per position plus one extra bit where the 16-position MASK is set.
// Costs and history live in the caller's scratch: temp_costs (batch, 2, 65536 >> KA) half,
// temp_edges (batch, 256, 65536 >> KA) short
void quantize_tiles_frac
(
    at::Tensor input_tiles,
    at::Tensor output_tiles,
    at::Tensor output_indices,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    int KA,
    int64_t MASK
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input_tiles.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DIM(input_tiles, 2);
    const int L = input_tiles.size(1);
    TORCH_CHECK(L == 256, "quantize_tiles_frac: tile length must be 256");
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_indices);
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_tiles);
    TORCH_CHECK_DTYPE(input_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_indices, kShort);
    TORCH_CHECK_DTYPE(temp_costs, kHalf);
    fp_quantize_tiles_kernel kernel = nullptr;
    struct { int ka; uint32_t mask; fp_quantize_tiles_kernel (*fn)(); } const table[] = {
        {1, 0xaaaau, &quantize_tiles_frac_kernel_a1_maaaa},
        {2, 0xaaaau, &quantize_tiles_frac_kernel_a2_maaaa},
        {3, 0xaaaau, &quantize_tiles_frac_kernel_a3_maaaa},
    };
    for (const auto& e : table) if (e.ka == KA && e.mask == (uint32_t) MASK) kernel = e.fn();
    TORCH_CHECK(kernel, "quantize_tiles_frac: no instance for (KA, MASK) = (", KA, ", ", MASK, ")");
    TORCH_CHECK(input_tiles.is_cuda(), "quantize_tiles_frac: input must be on CUDA");
    for (const auto& tensor : {input_tiles, output_tiles, output_indices, temp_costs, temp_edges})
        TORCH_CHECK(tensor.is_contiguous() && tensor.device() == input_tiles.device(), "quantize_tiles_frac: layout");
    const int num_tiles = input_tiles.size(0);
    if (!num_tiles) return;
#if !defined(USE_ROCM)
    if (qt_use_hybrid_frac(input_tiles.get_device(), KA, MASK))
    {
        // Hybrid kernel: history is a byte (or short) buffer of one slot per resident block, costs live in shared memory
        TORCH_CHECK(temp_edges.scalar_type() == at::kByte || temp_edges.scalar_type() == at::kShort,
                    "quantize_tiles_frac hybrid history must be byte or short storage");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(temp_edges.data_ptr()) % 4 == 0, "quantize_tiles_frac: history alignment");
        const int64_t slot_bytes = qt_frac_hybrid_slot_bytes(KA);
        const int64_t scratch_tiles = (int64_t) temp_edges.numel() * temp_edges.element_size() / slot_bytes;
        TORCH_CHECK(scratch_tiles > 0, "quantize_tiles_frac scratch must hold at least one tile");
        const int hshmem = qt_frac_hybrid_shmem(KA);
        const int wp1 = qt_wava_wp1(2 * KA + 1);
        auto hk = KA == 1 ? quantize_tiles_frac_hybrid_kernel_a1_maaaa(wp1 > 0)
                : KA == 2 ? quantize_tiles_frac_hybrid_kernel_a2_maaaa(wp1 > 0)
                          : quantize_tiles_frac_hybrid_kernel_a3_maaaa(wp1 > 0);
        cuda_check(cudaFuncSetAttribute((const void*) hk, cudaFuncAttributeMaxDynamicSharedMemorySize, hshmem));
        const int grid = (int) MIN((int64_t) num_tiles, MIN(scratch_tiles, (int64_t) DevCtx::instance().get_num_sms(input_tiles.get_device())));
        qt_launch_hybrid(hk, grid, 1024, hshmem, stream, input_tiles, output_tiles, output_indices, temp_edges, num_tiles, wp1);
        return;
    }
#endif
    TORCH_CHECK_DTYPE(temp_edges, kShort);
    const int edges_max = 65536 >> KA;
    TORCH_CHECK_DIM(temp_costs, 3);
    TORCH_CHECK_SIZE(temp_costs, 1, 2);
    TORCH_CHECK_SIZE(temp_costs, 2, edges_max);
    TORCH_CHECK_DIM(temp_edges, 3);
    TORCH_CHECK_SIZE(temp_edges, 1, L);
    TORCH_CHECK_SIZE(temp_edges, 2, edges_max);
    const int shmem = L * sizeof(half) + 32 * sizeof(int) + 128;
    cuda_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem));
    const int max_batch_size = (int) MIN(temp_costs.size(0), temp_edges.size(0));
    for (int batch_i = 0; batch_i < num_tiles; batch_i += max_batch_size)
    {
        const int bsz = MIN(max_batch_size, num_tiles - batch_i);
        kernel<<<bsz, 512, shmem, stream>>>
        (
            ((const float*) input_tiles.data_ptr()) + (int64_t) L * batch_i,
            ((float*) output_tiles.data_ptr()) + (int64_t) L * batch_i,
            ((uint16_t*) output_indices.data_ptr()) + (int64_t) L * batch_i,
            (half*) temp_costs.data_ptr(),
            (uint16_t*) temp_edges.data_ptr(),
            nullptr,
            L
        );
        cuda_check(cudaPeekAtLastError());
    }
}

template <typename T>
__global__ //__launch_bounds__(64)
void decode_kernel
(
    const uint16_t* __restrict__ input_tiles_ptr,
    T* __restrict__ output_tiles_ptr,
    int cols,
    bool mcg,
    bool mul1
)
{
    int col = threadIdx.x + blockIdx.x * 64;
    if (col >= cols) return;
    int row = blockIdx.y;
    int idx = row * cols + col;

    uint32_t enc = (uint32_t) input_tiles_ptr[idx];
    half w;
    if (mcg)
        w = decode_3inst<1>(enc);
    else if (mul1)
        w = decode_3inst<2>(enc);
    else
        w = decode_3inst<0>(enc);

    if constexpr (std::is_same_v<T, float>)
        output_tiles_ptr[idx] = __half2float(w);
    else
        output_tiles_ptr[idx] = w;
}

/*
Decode tensor

input_indices: uint16_t
output_tiles: float or half
mcg: use mcg codebook
mul1: use mcg codebook
*/

void decode
(
    at::Tensor input_indices,
    at::Tensor output_tiles,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input_indices.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input_indices, 2);
    TORCH_CHECK_SHAPES_FULL(input_indices, output_tiles);
    TORCH_CHECK_DTYPE(input_indices, kShort);
    TORCH_CHECK(output_tiles.dtype() == at::kFloat || output_tiles.dtype() == at::kHalf,
                "decode: output_tiles must be float or half");

    int rows = input_indices.size(0);
    int cols = input_indices.size(1);
    if (!rows || !cols) return;

    dim3 blockDim(64);
    dim3 gridDim(CEIL_DIVIDE(cols, 64), rows);

    if (output_tiles.dtype() == at::kFloat)
        decode_kernel<<<gridDim, blockDim, 0, stream>>>
        (
            (const uint16_t*) input_indices.data_ptr(),
            (float*) output_tiles.data_ptr(),
            cols,
            mcg,
            mul1
        );
    else if (output_tiles.dtype() == at::kHalf)
        decode_kernel<<<gridDim, blockDim, 0, stream>>>
        (
            (const uint16_t*) input_indices.data_ptr(),
            (half*) output_tiles.data_ptr(),
            cols,
            mcg,
            mul1
        );
}


#define NUM_THREADS_TD 1024
#define MAX_BINS 1024

__global__ __launch_bounds__(NUM_THREADS_TD)
void test_distribution_kernel
(
    const float* __restrict__ input_ptr,
    float* __restrict__ dist_output_ptr,
    float* __restrict__ ref_output_ptr,
    uint64_t numel,
    uint64_t num_bins,
    float min_value,
    float max_value,
    bool mcg,
    bool mul1
)
{
    __shared__ int histogram[MAX_BINS];
    auto reset_histogram = [&]()
    {
        for (int i = threadIdx.x; i < num_bins; i += NUM_THREADS_TD)
            histogram[i] = 0;
        __syncthreads();
    };

    auto write_histogram = [&](float* output_ptr, uint64_t sc)
    {
        float scf = (float) sc;
        for (int i = threadIdx.x; i < num_bins; i += NUM_THREADS_TD)
            output_ptr[i] = ((float) histogram[i]) / scf;
        __syncthreads();
    };

    auto count = [&](float val)
    {
        val -= min_value;
        val /= (max_value - min_value);
        val *= (float) num_bins;
        int idx = (int) val;
        if (idx < 0) idx = 0;
        if (idx > num_bins - 1) idx = num_bins - 1;
        atomicAdd(&histogram[idx], 1);
    };

    if (ref_output_ptr)
    {
        reset_histogram();
        for (uint64_t i = threadIdx.x; i < 65536; i += NUM_THREADS_TD)
        {
            if (mcg)
                count(decode_3inst_f<1>((uint16_t) (i & 0xffff)));
            else if (mul1)
                count(decode_3inst_f<2>((uint16_t) (i & 0xffff)));
            else
                count(decode_3inst_f<0>((uint16_t) (i & 0xffff)));
        }
        __syncthreads();
        write_histogram(ref_output_ptr, 65536);
    }

    reset_histogram();
    for (uint64_t i = threadIdx.x; i < numel; i += NUM_THREADS_TD)
        count(input_ptr[i]);
    __syncthreads();
    write_histogram(dist_output_ptr, numel);
}

/*
Compare tensor distribution to codebook (not optimized)

input: tensor, float, any shape
dist_output: (empty) output histogram, float, shape (num_bins,)
ref_output, optional: (empty) output codebook histogram, float, shape (num_bins,)
*/

void test_distribution
(
    at::Tensor& input,
    at::Tensor& dist_output,
    const c10::optional<at::Tensor>& ref_output,
    float min_value,
    float max_value,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(input, kFloat);
    TORCH_CHECK_DTYPE(dist_output, kFloat);
    TORCH_CHECK_DTYPE_OPT(ref_output, kFloat);

    uint64_t numel = input.numel();
    float* ref_output_ptr = (float*) OPTPTR(ref_output);
    uint64_t num_bins = dist_output.numel();
    TORCH_CHECK(num_bins <= MAX_BINS, "Too many bins");
    if (ref_output_ptr)
        TORCH_CHECK(num_bins == ref_output.value().numel());
    // A normalized histogram needs at least one bin and one value
    TORCH_CHECK(num_bins > 0, "test_distribution: empty histogram (no bins)");
    TORCH_CHECK(numel > 0, "test_distribution: empty input, the distribution is undefined");

    test_distribution_kernel<<<1, NUM_THREADS_TD, 0, stream>>>
    (
        (const float*) input.data_ptr(),
        (float*) dist_output.data_ptr(),
        (float*) ref_output_ptr,
        numel,
        num_bins,
        min_value,
        max_value,
        mcg,
        mul1
    );
}
