#include <metal_stdlib>
#include <metal_atomic>
// CUDA's device library over Metal's (the counterpart of cuda_cpu.h).  No `using namespace metal`: kernels define names of their own.
#pragma METAL fp contract(off)
// no call is left in a kernel, up to the pop in front of it: with real calls ysu_column went wrong while other programs used the GPU (docs/METAL.md)
#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)
typedef metal::uint3 cc_u3;
template <class A> struct cc_vt { typedef A t; };
using metal::uint2; using metal::uint4; using metal::int2; using metal::int4; using metal::float2; using metal::float3; using metal::float4;
typedef device const float* device const* cc_pp_float; typedef device const int* device const* cc_pp_int; typedef cc_pp_float cc_pp_real;
#define nanf(x) as_type<float>(0x7fc00000u)
static inline uint4 make_uint4(uint a, uint b, uint c, uint d) { return uint4(a, b, c, d); }
static inline float2 make_float2(float a, float b) { return float2(a, b); }
static inline float3 make_float3(float a, float b, float c) { return float3(a, b, c); }
static inline float4 make_float4(float a, float b, float c, float d) { return float4(a, b, c, d); }
#define CC_F1(n, m) static inline float n(float x) { return metal::m(x); }
CC_F1(sqrtf, sqrt) CC_F1(expf, exp) CC_F1(exp2f, exp2) CC_F1(logf, log) CC_F1(log2f, log2) CC_F1(log10f, log10) CC_F1(sinf, sin) CC_F1(cosf, cos) CC_F1(tanf, tan)
CC_F1(asinf, asin) CC_F1(acosf, acos) CC_F1(atanf, atan) CC_F1(sinhf, sinh) CC_F1(coshf, cosh) CC_F1(tanhf, tanh) CC_F1(fabsf, fabs) CC_F1(floorf, floor)
CC_F1(ceilf, ceil) CC_F1(truncf, trunc) CC_F1(rintf, rint) CC_F1(nearbyintf, rint) CC_F1(roundf, round) CC_F1(exp10f, exp10) CC_F1(rsqrtf, rsqrt)
// 1 - exp(x) wants every digit of exp next to 0 (P3's rain; Metal's own is a digit off there): what cu2msl.py puts in for exp and expf behind "1 -"
static inline float cc_exp_near0(float x) { return metal::fabs(x) < 0.0625f ? 1.0f + (x + x * x * (0.5f + x * (0.16666667f + x * 0.041666668f))) : metal::exp(x); }
CC_F1(sqrt, sqrt) CC_F1(exp, exp) CC_F1(log, log) CC_F1(log10, log10) CC_F1(sin, sin) CC_F1(cos, cos) CC_F1(tan, tan) CC_F1(asin, asin) CC_F1(acos, acos)
CC_F1(atan, atan) CC_F1(sinh, sinh) CC_F1(cosh, cosh) CC_F1(tanh, tanh) CC_F1(fabs, fabs) CC_F1(floor, floor) CC_F1(ceil, ceil) CC_F1(trunc, trunc)
CC_F1(asinhf, asinh) CC_F1(acoshf, acosh) CC_F1(atanhf, atanh) CC_F1(rint, rint) CC_F1(round, round) CC_F1(log2, log2)
#define __cc_dref device
CC_F1(__expf, exp) CC_F1(__logf, log) CC_F1(__log2f, log2) CC_F1(__log10f, log10) CC_F1(__sinf, sin) CC_F1(__cosf, cos) CC_F1(__fsqrt_rn, sqrt) CC_F1(__exp10f, exp10)
#define CC_F2(n, m) static inline float n(float x, float y) { return metal::m(x, y); }
// C's powf for a negative base with a whole exponent, which Metal's pow leaves undefined
static inline float powf(float x, float y) {
    if (x >= 0.0f) return metal::pow(x, y);
    if (y != metal::trunc(y)) return x == 0.0f ? 0.0f : NAN;
    float r = metal::pow(-x, y); return metal::fabs(metal::fmod(y, 2.0f)) == 1.0f ? -r : r;
}
static inline float pow(float x, float y) { return powf(x, y); }
static inline float __powf(float x, float y) { return powf(x, y); }
CC_F2(fminf, fmin) CC_F2(fmaxf, fmax) CC_F2(fmin, fmin) CC_F2(fmax, fmax) CC_F2(atan2f, atan2) CC_F2(fmodf, fmod) CC_F2(copysignf, copysign) CC_F2(fdimf, fdim)
CC_F2(atan2, atan2) CC_F2(fmod, fmod) CC_F2(copysign, copysign) 
static inline float nextafterf(float x, float y) {
    if (x == y) return y; if (x == 0.0f) return as_type<float>((as_type<uint>(y) & 0x80000000u) | 1u);
    int i = as_type<int>(x); return as_type<float>(((x < y) == (x > 0.0f)) ? i + 1 : i - 1);
}
#define CC_F2_END
static inline float hypotf(float a, float b) { return metal::length(metal::float2(a, b)); }
static inline float fmaf(float a, float b, float c) { return metal::fma(a, b, c); }
static inline float __fmaf_rn(float a, float b, float c) { return metal::fma(a, b, c); }
// near 0: log(1 + x) = x - (x^2/2 - s (x^2/2 + R(s^2))), s = x / (2 + x), the usual binary32 minimax coefficients
static inline float log1pf(float x) { if (x > -0.29f && x < 0.41f) { float s = x / (2.0f + x), z = s * s, h = 0.5f * x * x, w2 = z * z, R = z * (0.66666662693f + w2 * 0.28498786688f) + w2 * (0.40000972152f + w2 * 0.24279078841f); return x - (h - s * (h + R)); }
    volatile float u = 1.0f + x; float w = u; if (w == 1.0f) return x; if (metal::isinf(w)) return w; return metal::log(w) * (x / (w - 1.0f)); }
static inline float expm1f(float x) { if (metal::fabs(x) < 0.3f) { float t = metal::tanh(0.5f * x); return 2.0f * t / (1.0f - t); } return metal::exp(x) - 1.0f; }
static inline float cbrtf(float x) {
    if (x == 0.0f || !metal::isfinite(x)) return x;
    float a = metal::fabs(x), y = metal::pow(a, 1.0f / 3.0f); y = y - (y * y * y - a) / (3.0f * y * y); return x < 0.0f ? -y : y;
}
// the gamma function, which Metal lacks.  x = n + r, |r| <= 1/2: gamma(1 + r) = 1 / (1 + r Q(r)), and the factors r + k up or down to x, whose rounding
// is carried along in c: within 1 unit of the last place of the exact value (tests/test_metal.py).  A subnormal result is 0, as everywhere on this GPU
static inline float tgammaf(float x) {
    if (!(x < 35.1f)) return x < INFINITY ? INFINITY : x;                    // (NaN stays)
    float n = metal::rint(x), r = x - n;
    if (x < -42.0f) return r == 0.0f || metal::isinf(x) ? NAN : 0.0f;
    float q = -0.000182787597f + r * 0.000156350856f; q = -0.00118151389f + r * q; q = 0.00719613628f + r * q; q = -0.00961884391f + r * q;
    q = -0.0421931185f + r * q; q = 0.166538388f + r * q; q = -0.0420029722f + r * q; q = r * (-0.655878067f + r * q);
    float s = 0.577215672f + q, h = r * s, d = 1.0f + h, de = h - (d - 1.0f) + (metal::fma(r, s, -h) + r * (q - (s - 0.577215672f)));
    if (n > 0.0f) {
        float p = 0.5f, c = 0.0f;                                           // (half of it: the product alone can pass the largest number)
        for (float k = 1.0f; k < n; k += 1.0f) { float f = k + r, w = p * f; c = c * f + p * (r - (f - k)) + metal::fma(p, f, -w); p = w; }
        float g = p / d; return 2.0f * (g + (metal::fma(-g, d, p) + c - g * de) / d);
    }
    if (r == 0.0f) return x == 0.0f ? 1.0f / x : NAN;
    float z = n < -9.0f ? 9.094947017729282e-13f : 1.0f, p = r * z, c = 0.0f;   // (a tiny result's own rounding would be subnormal, and lost)
    for (float k = -1.0f; k >= n; k -= 1.0f) { float f = k + r, w = p * f; c = c * f + p * (r - (f - k)) + metal::fma(p, f, -w); p = w; }
    float w = p * d; c = metal::fma(p, d, -w) + c * d + p * de;
    if (!metal::isfinite(w)) return 0.0f;
    float g = 1.0f / w; return metal::isinf(g) ? g : (g + g * (metal::fma(-g, w, 1.0f) - g * c)) * z;
}
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fdividef(float a, float b) { return a / b; }
static inline float __frcp_rn(float a) { return 1.0f / a; }
static inline float __saturatef(float x) { return metal::saturate(x); }
static inline bool isnan(float x) { return metal::isnan(x); }
static inline bool isinf(float x) { return metal::isinf(x); }
static inline bool isfinite(float x) { return metal::isfinite(x); }
static inline bool signbit(float x) { return as_type<int>(x) < 0; }
static inline float __int_as_float(int x) { return as_type<float>(x); }
static inline float __uint_as_float(uint x) { return as_type<float>(x); }
static inline int __float_as_int(float x) { return as_type<int>(x); }
static inline uint __float_as_uint(float x) { return as_type<uint>(x); }
static inline int __float2int_rn(float x) { return (int)metal::rint(x); }
static inline int __float2int_rz(float x) { return (int)x; }
static inline int lroundf(float x) { return (int)metal::round(x); }
static inline float ldexpf(float x, int n) { return metal::ldexp(x, n); }
static inline float frexpf(float x, thread int* n) { int e; float m = metal::frexp(x, e); *n = e; return m; }
static inline int abs(int x) { return x < 0 ? -x : x; }
static inline long abs(long x) { return x < 0 ? -x : x; }
static inline float abs(float x) { return metal::fabs(x); }
static inline int __clz(int x) { return (int)metal::clz((uint)x); }
static inline int __popc(uint x) { return (int)metal::popcount(x); }
static inline int __ffsll(long x) { return x == 0 ? 0 : (int)metal::ctz((ulong)x) + 1; }
static inline int __clzll(long x) { return (int)metal::clz((ulong)x); }
static inline int __popcll(ulong x) { return (int)metal::popcount(x); }
static inline ulong __umul64hi(ulong a, ulong b) { return metal::mulhi(a, b); }
static inline int __ffs(int x) { return x == 0 ? 0 : (int)metal::ctz((uint)x) + 1; }
// what a pointer of any address space points at, without const
template <class P> struct cc_elem;
#define CC_EL(S) template <class T> struct cc_elem<S T*> { typedef T t; }; template <class T> struct cc_elem<S const T*> { typedef T t; };
CC_EL(device) CC_EL(thread) CC_EL(threadgroup)
template <class T> struct cc_elem<constant T*> { typedef T t; };
template <class A, class B> struct cc_ct { typedef decltype(true ? A() : B()) t; };
template <class T> static inline T cc_min(T a, T b) { return a < b ? a : b; }
template <class T> static inline T cc_max(T a, T b) { return a > b ? a : b; }
static inline float cc_min(float a, float b) { return metal::fmin(a, b); }
static inline float cc_max(float a, float b) { return metal::fmax(a, b); }
template <class A, class B> static inline typename cc_ct<A, B>::t min(A a, B b) { typedef typename cc_ct<A, B>::t C; return cc_min((C)a, (C)b); }
template <class A, class B> static inline typename cc_ct<A, B>::t max(A a, B b) { typedef typename cc_ct<A, B>::t C; return cc_max((C)a, (C)b); }
// barriers and warps
static inline void __syncthreads() { metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup | metal::mem_flags::mem_device); }
// a reduction over the whole group: barriers around a threadgroup word (cc_tgr, which the translator declares); every thread clears it alike
#define CC_TGR(n, zero, op, put, get) static inline int n(threadgroup metal::atomic_int& w, int p) { __syncthreads(); metal::atomic_store_explicit(&w, zero, metal::memory_order_relaxed); \
    __syncthreads(); metal::op(&w, put, metal::memory_order_relaxed); __syncthreads(); int r = metal::atomic_load_explicit(&w, metal::memory_order_relaxed); __syncthreads(); return get; }
CC_TGR(__syncthreads_or, 0, atomic_fetch_or_explicit, p != 0, r != 0) CC_TGR(__syncthreads_and, 1, atomic_fetch_and_explicit, p != 0, r != 0) CC_TGR(__syncthreads_count, 0, atomic_fetch_add_explicit, p != 0, r)
static inline void __syncwarp(uint = 0) { metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup | metal::mem_flags::mem_device); }
static inline float __int2float_rn(int x) { return (float)x; }
static inline float __uint2float_rn(uint x) { return (float)x; }
static inline uint __umulhi(uint a, uint b) { return metal::mulhi(a, b); }
static inline float exp10(float x) { return metal::exp10(x); }
static inline float __frsqrt_rn(float x) { return metal::rsqrt(x); }
template <class T> static inline T __shfl_sync(uint, T v, int l, int = 32) { return metal::simd_shuffle(v, (ushort)(l & 31)); }
// every lane takes part in the shuffle and picks afterwards: a shuffle inside ?: would leave out the very lanes others read from
template <class T> static inline T __shfl_up_sync(uint, T v, uint d, int = 32) { ushort l = metal::simd_prefix_exclusive_sum((ushort)1); bool own = l < d; T o = metal::simd_shuffle(v, (ushort)(own ? l : l - d)); return own ? v : o; }
template <class T> static inline T __shfl_down_sync(uint, T v, uint d, int = 32) { ushort l = metal::simd_prefix_exclusive_sum((ushort)1); bool own = l + d > 31; T o = metal::simd_shuffle(v, (ushort)(own ? l : l + d)); return own ? v : o; }
static inline uint __ballot_sync(uint, int p) { return (uint)(ulong)(metal::simd_vote::vote_t)metal::simd_ballot(p != 0); }
static inline int __any_sync(uint, int p) { return metal::simd_any(p != 0); }
static inline int __all_sync(uint, int p) { return metal::simd_all(p != 0); }
// (T*)expr in whatever address space expr is; a whole number is a device address
template <class T, class U> static inline device T* cc_cast(device U* p) { return (device T*)p; }
template <class T, class U> static inline thread T* cc_cast(thread U* p) { return (thread T*)p; }
template <class T, class U> static inline threadgroup T* cc_cast(threadgroup U* p) { return (threadgroup T*)p; }
template <class T, class U> static inline constant T* cc_cast(constant U* p) { return (constant T*)p; }
template <class T> static inline device T* cc_cast(ulong p) { return (device T*)p; }
// a read-only pointer that may be pointed at device or threadgroup memory while the kernel runs
template <class T> struct cc_any {
    device const T* d; threadgroup const T* g; bool s;
    cc_any(device const T* p) : d(p), g(0), s(false) {} cc_any(threadgroup const T* p) : d(0), g(p), s(true) {}
    thread cc_any& operator=(device const T* p) thread { d = p; s = false; return *this; }
    thread cc_any& operator=(threadgroup const T* p) thread { g = p; s = true; return *this; }
    template <class I> T operator[](I i) const thread { return s ? g[i] : d[i]; }
    T operator*() const thread { return s ? *g : *d; }
    template <class I> cc_any operator+(I i) const thread { cc_any r = *this; if (s) r.g += i; else r.d += i; return r; }
};
// 32-bit atomics (device and threadgroup memory)
#define CC_AT(S, T, A, n, f) static inline T n(S T* p, T v) { return metal::f((S metal::A*)p, v, metal::memory_order_relaxed); }
#define CC_ATS(n, f) CC_AT(device, int, atomic_int, n, f) CC_AT(device, uint, atomic_uint, n, f) CC_AT(threadgroup, int, atomic_int, n, f) CC_AT(threadgroup, uint, atomic_uint, n, f)
CC_ATS(atomicAdd, atomic_fetch_add_explicit) CC_ATS(atomicMax, atomic_fetch_max_explicit) CC_ATS(atomicMin, atomic_fetch_min_explicit)
CC_ATS(atomicOr, atomic_fetch_or_explicit) CC_ATS(atomicAnd, atomic_fetch_and_explicit) CC_ATS(atomicExch, atomic_exchange_explicit)
// 64-bit bitwise atomics as two 32-bit halves: each bit is exact, only the returned old value may mix two moments
#define CC_AT64(S, n) static inline ulong n(S ulong* p, ulong v) { S uint* h = (S uint*)p; uint a = n(h, (uint)v), b = n(h + 1, (uint)(v >> 32)); return ((ulong)b << 32) | a; }
// the smallest 64-bit word, for a first failing column in the upper half and what it had in the lower one (RUC's checks).  Metal has the whole
// operation only on newer GPUs.  The upper half is exact; the lower one can be another's where several failed at the same moment (it only goes into
// the error's text; that something failed has a flag of its own)
static inline void atomicMin(device ulong* p, ulong v) {
    device metal::atomic_uint* h = (device metal::atomic_uint*)p; const uint hi = (uint)(v >> 32), lo = (uint)v;
    const uint was = metal::atomic_fetch_min_explicit(h + 1, hi, metal::memory_order_relaxed);
    if (hi < was) metal::atomic_store_explicit(h, lo, metal::memory_order_relaxed);
    else if (hi == was) metal::atomic_fetch_min_explicit(h, lo, metal::memory_order_relaxed);
}
CC_AT64(device, atomicOr) CC_AT64(threadgroup, atomicOr) CC_AT64(device, atomicAnd) CC_AT64(threadgroup, atomicAnd)
static inline float atomicAdd(device float* p, float v) { return metal::atomic_fetch_add_explicit((device metal::atomic<float>*)p, v, metal::memory_order_relaxed); }
template <class P> static inline auto __ldg(P p) { return *p; }
// ArWen's binary64 word held as bits (fp32_source.PRELUDE), with the overloads device memory needs
static inline float cc_narrow(ulong b) {
    uint s = (uint)(b >> 32) & 0x80000000u; int e = (int)((b >> 52) & 0x7ffu); ulong m = b & 0xffffffffffffful;
    if (e == 0x7ff) return as_type<float>(s | 0x7f800000u | (m ? 0x400000u : 0u));
    int x = e - 1023 + 127; if (x >= 255) return as_type<float>(s | 0x7f800000u); if (x <= 0) return as_type<float>(s);      // (Apple GPUs flush subnormals)
    uint q = (uint)(m >> 29), rem = (uint)(m & 0x1ffffffful); q += (uint)x << 23; if (rem > 0x10000000u || (rem == 0x10000000u && (q & 1u))) q++;
    return as_type<float>(s | q);
}
static inline ulong cc_widen(float f) {
    uint u = as_type<uint>(f); ulong s = (ulong)(u & 0x80000000u) << 32; int e = (int)((u >> 23) & 0xffu); uint m = u & 0x7fffffu;
    if (e == 255) return s | 0x7ff0000000000000ul | ((ulong)m << 29); if (e == 0) return s;
    return s | ((ulong)(e - 127 + 1023) << 52) | ((ulong)m << 29);
}
struct gpuwm_w64 {
    ulong bits; gpuwm_w64() = default; explicit gpuwm_w64(float f) : bits(cc_widen(f)) {}
    static float narrow(ulong b) { return cc_narrow(b); } static ulong widen(float f) { return cc_widen(f); }
    operator float() const thread { return cc_narrow(bits); } operator float() const device { return cc_narrow(bits); } operator float() const constant { return cc_narrow(bits); } operator float() const threadgroup { return cc_narrow(bits); }
#define CC_W(S) S gpuwm_w64& operator=(float f) S { bits = cc_widen(f); return *this; } S gpuwm_w64& operator+=(float f) S { bits = cc_widen(cc_narrow(bits) + f); return *this; } \
    S gpuwm_w64& operator-=(float f) S { bits = cc_widen(cc_narrow(bits) - f); return *this; } S gpuwm_w64& operator*=(float f) S { bits = cc_widen(cc_narrow(bits) * f); return *this; }
    CC_W(thread) CC_W(device) CC_W(threadgroup)
};
// ((i % n) + n) % n, dividing only where it has to: Apple GPUs have no integer division, and kernels wrap every neighbour's index
static inline int cc_wrap(int i, int n) { return i >= 0 && i < n ? i : ((i % n) + n) % n; }
// a binary32 division (cu2msl.py puts every divisor in cc_den or cc_num): the quotient from the reciprocal, then once more from what it leaves, which is
// the right one as long as the reciprocal is (so that is put right first), and so the bits of Apple's precise division, zero, infinity and NaN too, in a
// third of its time.  What a quotient of tiny numbers leaves would be below binary32, so those are worked out larger.  By more than 8e37, the answer is 0
struct cc_D { float v; }; struct cc_N { float v, r; };
static inline float cc_quotient(float X, float y, float r) {
    bool tiny = metal::fabs(X) < 0x1p-90f;
    float x = X * (tiny ? 0x1p64f : 1.0f), q = x * r, e = metal::fma(-metal::fma(q, y, -x), r, q);
    return (metal::fabs(e) > 0.0f ? e : q) * (tiny ? 0x1p-64f : 1.0f);
}
static inline float cc_reciprocal(float y) { float r = metal::fast::divide(1.0f, y), e = metal::fma(-metal::fma(r, y, -1.0f), r, r); return e == e ? e : r; }
template <class T> static constexpr T cc_den(T v) { return v; }
static inline cc_D cc_den(float v) { return cc_D{v}; }
static inline cc_N cc_num(float v, float r) { return cc_N{v, r}; }
static inline float operator/(float x, cc_D y) { return cc_quotient(x, y.v, cc_reciprocal(y.v)); }
static inline float operator/(float x, cc_N y) { return cc_quotient(x, y.v, y.r); }
#define CC_DIV(S) static inline S float& operator/=(S float& x, cc_D y) { x = x / y; return x; } static inline S float& operator/=(S float& x, cc_N y) { x = x / y; return x; }
CC_DIV(thread) CC_DIV(device) CC_DIV(threadgroup)
