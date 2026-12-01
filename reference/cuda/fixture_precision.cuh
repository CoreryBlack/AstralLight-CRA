#pragma once

// Included by the bounded fixture after its host/device annotations.
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(CRA_FIXTURE_FP64) && defined(CRA_FIXTURE_BF16)
#error "select exactly one non-default fixture precision"
#endif
#if defined(CRA_FIXTURE_FP32_SELECTION) && !defined(CRA_FIXTURE_BF16)
#error "FP32 shadow selection requires the BF16 continuous policy"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 800
#error "this fixture is pinned to SM80"
#endif
#if defined(__CUDACC__) && defined(CRA_FIXTURE_BF16)
#include <cuda_bf16.h>
#endif

namespace precision {
#ifdef CRA_FIXTURE_FP64
using Real = double;
constexpr char Name[] = "f64";
[[maybe_unused]] DEVICE bool finite(Real x) { return x >= -DBL_MAX && x <= DBL_MAX; }
[[maybe_unused]] DEVICE Real logarithm(Real x) { return ::log(x); }
DEVICE Real exponent(Real x) { return ::exp(x); }
DEVICE Real hyperbolic(Real x) { return ::tanh(x); }
DEVICE Real magnitude(Real x) { return ::fabs(x); }
DEVICE Real maximum(Real a, Real b) { return ::fmax(a, b); }
DEVICE Real root(Real x) { return ::sqrt(x); }
DEVICE Real power(Real a, Real b) { return ::pow(a, b); }
DEVICE Real sine(Real x) { return ::sin(x); }
DEVICE Real cosine(Real x) { return ::cos(x); }
#else
using Real = float;
[[maybe_unused]] DEVICE bool finite(Real x) { return x >= -FLT_MAX && x <= FLT_MAX; }
#ifdef CRA_FIXTURE_BF16
#if defined(CRA_FIXTURE_FP32_SELECTION)
constexpr char Name[] = "bf16-fp32-selection";
#else
constexpr char Name[] = "bf16";
#endif
DEVICE Real round_operand(Real x) {
#ifdef __CUDA_ARCH__
    return __bfloat162float(__float2bfloat16_rn(x));
#elif !defined(__CUDACC__)
    // Match RN-even in the checked host build without a native BF16 type.
    std::uint32_t bits;
    static_assert(sizeof(bits) == sizeof(x));
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
        std::memcpy(&x, &bits, sizeof(x));
    }
    return x;
#else
    return __bfloat162float(__float2bfloat16_rn(x));
#endif
}
#else
constexpr char Name[] = "f32";
#endif
[[maybe_unused]] DEVICE Real logarithm(Real x) { return ::logf(x); }
DEVICE Real exponent(Real x) { return ::expf(x); }
DEVICE Real hyperbolic(Real x) { return ::tanhf(x); }
DEVICE Real magnitude(Real x) { return ::fabsf(x); }
DEVICE Real maximum(Real a, Real b) { return ::fmaxf(a, b); }
DEVICE Real root(Real x) { return ::sqrtf(x); }
DEVICE Real power(Real a, Real b) { return ::powf(a, b); }
DEVICE Real sine(Real x) { return ::sinf(x); }
DEVICE Real cosine(Real x) { return ::cosf(x); }
#endif
} // namespace precision
