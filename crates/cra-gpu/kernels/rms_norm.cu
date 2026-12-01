#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 128;
constexpr float kEps = 1.0e-5f;

__device__ __forceinline__ bool finite(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ float invalid() { return __uint_as_float(0x7fc00000u); }

// Each lane sums its strided subsequence first. The fixed tree merges lanes
// 64, 32, ... 1 positions apart. All lanes enter every collective.
__device__ __forceinline__ float sum(float value, float* shared) {
    const int lane = threadIdx.x;
    shared[lane] = value;
    __syncthreads();
    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (lane < offset) shared[lane] = __fadd_rn(shared[lane], shared[lane + offset]);
        __syncthreads();
    }
    const float result = shared[0];
    __syncthreads();  // Finish every read before reusing shared for another reduction.
    return result;
}

__device__ __forceinline__ bool any(bool bad, int* shared) {
    const int lane = threadIdx.x;
    shared[lane] = bad;
    __syncthreads();
    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (lane < offset) shared[lane] |= shared[lane + offset];
        __syncthreads();
    }
    return shared[0] != 0;
}

__device__ __forceinline__ float inverse_rms(const float* x, int width, float* reduction,
                                            float* inverse) {
    float squares = 0.0f;
    for (int col = threadIdx.x; col < width; col += kThreads) {
        squares = __fadd_rn(squares, __fmul_rn(x[col], x[col]));
    }
    const float total = sum(squares, reduction);
    if (threadIdx.x == 0) {
        // NaN/Inf x or FP32 square/sum overflow must not turn into an apparently
        // valid zero inverse RMS (and hence apparently valid zero outputs).
        *inverse = finite(total)
            ? __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(width)), kEps)))
            : invalid();
    }
    __syncthreads();
    return *inverse;
}
} // namespace

// Audited ABI: nvcc --ptx --fmad=false --ftz=false --prec-div=true --prec-sqrt=true,
// no --use_fast_math. Exact row-major FP32 tensors; host validates extents. Each
// grid is 1D with exactly 128 threads per CTA and no dynamic shared memory.
// Row status: 0 = valid; 1 = nonfinite input or arithmetic. Failed rows publish
// only quiet NaNs in the corresponding numeric output, never finite substitutes.
extern "C" __global__ void cra_rms_norm_forward_fp32(
    const float* x, const float* weight, int width, float* y, int32_t* row_status
) {
    __shared__ float reduction[kThreads], inverse;
    __shared__ int flags[kThreads];
    const int row = blockIdx.x;
    const int base = row * width;
    const float r = inverse_rms(x + base, width, reduction, &inverse);
    bool bad = !finite(r);
    for (int col = threadIdx.x; col < width; col += kThreads) {
        const float out = __fmul_rn(__fmul_rn(x[base + col], r), weight[col]);
        bad |= !finite(weight[col]) || !finite(out);
        y[base + col] = out;
    }
    const bool row_bad = any(bad, flags);
    if (row_bad) {
        for (int col = threadIdx.x; col < width; col += kThreads) y[base + col] = invalid();
    }
    if (threadIdx.x == 0) row_status[row] = row_bad;
}

// Recompute r from this backward call's x. The private per-row inverse is
// consumed by the column kernel in the same stream, not exposed for reuse.
extern "C" __global__ void cra_rms_norm_dx_fp32(
    const float* x, const float* weight, const float* dy, int width,
    float* dx, float* row_inverse, int32_t* row_status
) {
    __shared__ float reduction[kThreads], inverse;
    __shared__ int flags[kThreads];
    const int row = blockIdx.x;
    const int base = row * width;
    const float r = inverse_rms(x + base, width, reduction, &inverse);
    bool bad = !finite(r);
    float dot = 0.0f;
    for (int col = threadIdx.x; col < width; col += kThreads) {
        const float z = __fmul_rn(x[base + col], r);
        const float g = __fmul_rn(dy[base + col], weight[col]);
        dot = __fadd_rn(dot, __fmul_rn(g, z));
        bad |= !finite(dy[base + col]) || !finite(weight[col]);
    }
    const float mean = __fdiv_rn(sum(dot, reduction), float(width));
    bad |= !finite(mean);
    for (int col = threadIdx.x; col < width; col += kThreads) {
        const float z = __fmul_rn(x[base + col], r);
        const float g = __fmul_rn(dy[base + col], weight[col]);
        const float out = __fmul_rn(r, __fsub_rn(g, __fmul_rn(z, mean)));
        bad |= !finite(out);
        dx[base + col] = out;
    }
    const bool row_bad = any(bad, flags);
    if (row_bad) {
        for (int col = threadIdx.x; col < width; col += kThreads) dx[base + col] = invalid();
    }
    if (threadIdx.x == 0) {
        row_inverse[row] = row_bad ? invalid() : r;
        row_status[row] = row_bad;
    }
}

// One CTA per weight, no atomics. A failed dX row invalidates every column
// (through its NaN inverse); a dWeight-only overflow invalidates its column.
extern "C" __global__ void cra_rms_norm_dweight_fp32(
    const float* x, const float* dy, const float* row_inverse, int rows, int width,
    float* dweight, int32_t* weight_status
) {
    __shared__ float reduction[kThreads];
    const int col = blockIdx.x;
    float partial = 0.0f;
    for (int row = threadIdx.x; row < rows; row += kThreads) {
        const int index = row * width + col;
        const float term = __fmul_rn(dy[index], __fmul_rn(x[index], row_inverse[row]));
        partial = __fadd_rn(partial, term);
    }
    const float out = sum(partial, reduction);
    if (threadIdx.x == 0) {
        weight_status[col] = !finite(out);
        dweight[col] = finite(out) ? out : invalid();
    }
}
