// The entries of ArWen's CPU preparation library (gpuwm_preprocess_cpu) that a run on the CPU backend calls, for a system
// that library has no build for (a Mac): cpu/hostlib.py loads this one there, and only there.
//
// Why a run calls them at all: the stand-in's arrays are NumPy arrays, so ArWen takes a state on this backend for one in
// host memory and works out its pressure (gpuwm_state_eos_f32) and its field sums (gpuwm_field_formula) through that
// library, as it does on Windows.
//
// Written after ArWen 3.1.2's Rust source, tools/grib1_bridge/src/{state_fields,field_formula,real_init,glibc239_math,
// host_arrays,health_scan}.rs (https://github.com/recastsystems/arwen, Apache License 2.0), with the same operations in the
// same order and precision, so each entry gives the same bits.  powf, logf, expf and log1pf are glibc's; those of powf, logf and expf are
//   Copyright (c) 2017-2018, Arm Limited.  SPDX-License-Identifier: MIT
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the Software), to deal in the Software without restriction, including without limitation the
//   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
//   persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and
//   this permission notice shall be included in all copies or substantial portions of the Software.  THE SOFTWARE IS
//   PROVIDED AS IS, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
//   ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#define EXPORT extern "C" __declspec(dllexport)
typedef int64_t i64;
typedef uint64_t u64;
typedef uint32_t u32;

enum { OK = 0, ERR_NULL = 1, ERR_DIMENSION = 2, ERR_NONFINITE = 3 };

// ------------------------------------------------------------------ threads: the kernels' own pool
typedef void (*task_fn)(void*, long long, long long, int);
static void (*g_parallel)(long long, task_fn, void*, long long) = nullptr;
EXPORT void cc_host_init(void* parallel) { g_parallel = (decltype(g_parallel))parallel; }

template <class F> static void run_ranges(size_t n, size_t workers, F body) {
    if (!n) return;
    if (workers <= 1 || !g_parallel) { body((size_t)0, n); return; }
    g_parallel((long long)n, [](void* f, long long b, long long e, int) { (*(F*)f)((size_t)b, (size_t)e); }, &body,
               std::max(1LL, (long long)(n / (4 * workers))));
}

// ------------------------------------------------------------------ glibc's powf and log1pf
template <class T, class U> static inline T bits(U x) { static_assert(sizeof(T) == sizeof(U)); T y; std::memcpy(&y, &x, sizeof y); return y; }

static const u64 EXP2_TAB[32] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51, 0x3fef72b83c7d517b, 0x3fef54873168b9aa,
    0x3fef387a6e756238, 0x3fef1e9df51fdee1, 0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585, 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74,
    0x3feea11473eb0187, 0x3feea589994cce13, 0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069, 0x3fef5818dcfba487, 0x3fef7c97337b9b5f,
    0x3fefa4afa2a490da, 0x3fefd0765b6e4540};
static const double POW_TAB[16][2] = {
    {1.398907162146528, -0.48430022186289673}, {1.3403141896637998, -0.42257122959194704}, {1.286432210124115, -0.3633754347673556},
    {1.2367150214269895, -0.30651309567405577}, {1.1906977166711752, -0.25180720160537634}, {1.1479821020556429, -0.19910014943794563},
    {1.1082251448272158, -0.14825100623281615}, {1.0711297413057381, -0.09913323807318392}, {1.036437278977283, -0.051632812977629436},
    {1.0, 0.0}, {0.9492859795739057, 0.07508531937943004}, {0.8951049428609004, 0.15987125980713107},
    {0.8476821620351103, 0.2384046664317681}, {0.8050314851692001, 0.31288288605863257}, {0.7664671008843108, 0.38370422656453185},
    {0.731428603316328, 0.451211048935815}};

static inline double pow_log2(u32 ix) {
    const u32 tmp = ix - 0x3f330000u, top = tmp & 0xff800000u;
    const double* T = POW_TAB[(tmp >> 19) % 16];
    const double r = (double)bits<float>(ix - top) * T[0] - 1.0, y0 = T[1] + (double)((int32_t)top >> 23), r2 = r * r;
    const double y = 0.288457581109214 * r + -0.36092606229713164, p = 0.480898481472577 * r + -0.7213474675006291, r4 = r2 * r2;
    double q = 1.4426950408774342 * r + y0;
    q = p * r2 + q;
    return y * r4 + q;
}
static inline double pow_exp2(double xd, u64 sign_bias) {
    double kd = xd + 211106232532992.0;
    const u64 ki = bits<u64>(kd);
    kd = kd - 211106232532992.0;
    const double r = xd - kd, s = bits<double>(EXP2_TAB[ki % 32] + ((ki + sign_bias) << 47));
    const double z = 0.05550361559341535 * r + 0.2402284522445722, r2 = r * r;
    double y = 0.6931471806916203 * r + 1.0;
    y = z * r2 + y;
    return y * s;
}
static inline u32 checkint(u32 iy) {
    const u32 e = (iy >> 23) & 0xff;
    if (e < 0x7f) return 0;
    if (e > 0x7f + 23) return 2;
    if (iy & ((1u << (0x7f + 23 - e)) - 1)) return 0;
    return iy & (1u << (0x7f + 23 - e)) ? 1 : 2;
}
static inline bool zeroinfnan(u32 ix) { return ix * 2 - 1 >= 2 * 0x7f800000u - 1; }
static inline float g_powf(float base, float exponent) {
    u32 ix = bits<u32>(base);
    const u32 iy = bits<u32>(exponent);
    u64 sign_bias = 0;
    if (__builtin_expect(ix - 0x00800000u >= 0x7f800000u - 0x00800000u || zeroinfnan(iy), 0)) {
        if (zeroinfnan(iy)) {
            if (iy * 2 == 0 || ix == 0x3f800000u) return 1.0f;
            if (ix * 2 > 2 * 0x7f800000u || iy * 2 > 2 * 0x7f800000u) return base + exponent;
            if (ix * 2 == 2 * 0x3f800000u) return 1.0f;
            if ((ix * 2 < 2 * 0x3f800000u) == ((iy & 0x80000000u) == 0)) return 0.0f;
            return exponent * exponent;
        }
        if (zeroinfnan(ix)) {
            float squared = base * base;
            if ((ix & 0x80000000u) && checkint(iy) == 1) squared = -squared;
            return iy & 0x80000000u ? 1.0f / squared : squared;
        }
        if (ix & 0x80000000u) {
            const u32 yint = checkint(iy);
            if (yint == 0) return std::numeric_limits<float>::quiet_NaN();
            if (yint == 1) sign_bias = 1 << 16;
            ix &= 0x7fffffffu;
        }
        if (ix < 0x00800000u) {
            ix = bits<u32>(base * 8388608.0f) & 0x7fffffffu;
            ix -= 23u << 23;
        }
    }
    const double ylogx = (double)exponent * pow_log2(ix);
    if (__builtin_expect(((bits<u64>(ylogx) >> 47) & 0xffff) >= (bits<u64>(126.0) >> 47), 0)) {
        const float inf = std::numeric_limits<float>::infinity();
        if (ylogx > 127.99999995700433) return sign_bias ? -inf : inf;
        if (ylogx <= -150.0) return sign_bias ? -0.0f : 0.0f;
    }
    return (float)pow_exp2(ylogx, sign_bias);
}

// glibc's logf (its table has the same first column as powf's) and expf
static const double LOGF_TAB[16] = {
    -0x1.57bf7808caadep-2, -0x1.2bef0a7c06ddbp-2, -0x1.01eae7f513a67p-2, -0x1.b31d8a68224e9p-3, -0x1.6574f0ac07758p-3, -0x1.1aa2bc79c81p-3,
    -0x1.a4e76ce8c0e5ep-4, -0x1.1973c5a611cccp-4, -0x1.252f438e10c1ep-5, 0.0, 0x1.aa5aa5df25984p-5, 0x1.c5e53aa362eb4p-4,
    0x1.526e57720db08p-3, 0x1.bc2860d22477p-3, 0x1.1058bc8a07ee1p-2, 0x1.4043057b6ee09p-2};
static inline float g_logf(float x) {
    u32 ix = bits<u32>(x);
    if (ix == 0x3f800000u) return 0.0f;
    if (__builtin_expect(ix - 0x00800000u >= 0x7f800000u - 0x00800000u, 0)) {
        if (ix * 2 == 0) return -std::numeric_limits<float>::infinity();
        if (ix == 0x7f800000u) return x;
        if (ix * 2 > 0xff000000u) return x + x;
        if (ix & 0x80000000u) return std::numeric_limits<float>::quiet_NaN();
        ix = bits<u32>(x * 8388608.0f) - (23u << 23);
    }
    const u32 tmp = ix - 0x3f330000u, i = (tmp >> 19) % 16;
    const double r = (double)bits<float>(ix - (tmp & 0xff800000u)) * POW_TAB[i][0] - 1.0;
    const double y0 = LOGF_TAB[i] + (double)((int32_t)tmp >> 23) * 0x1.62e42fefa39efp-1, r2 = r * r;
    double y = 0x1.5575b0be00b6ap-2 * r + -0x1.ffffef20a4123p-2;
    y = -0x1.00ea348b88334p-2 * r2 + y;
    y = y * r2 + (y0 + r);
    return (float)y;
}
static inline float g_expf(float x) {
    const u32 top = (bits<u32>(x) >> 20) & 0x7ff;
    if (__builtin_expect(top >= 0x42b, 0)) {                       // |x| >= 88
        if (bits<u32>(x) == 0xff800000u) return 0.0f;
        if (top >= 0x7f8) return x + x;
        if (x > 0x1.62e42ep6f) return std::numeric_limits<float>::infinity();
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double z = 0x1.71547652b82fep+0 * 32 * (double)x;
    double kd = z + 0x1.8p+52;
    const u64 ki = bits<u64>(kd);
    kd = kd - 0x1.8p+52;
    const double r = z - kd, s = bits<double>(EXP2_TAB[ki % 32] + (ki << 47));
    const double q = 0x1.c6af84b912394p-5 / 32 / 32 / 32 * r + 0x1.ebfce50fac4f3p-3 / 32 / 32, r2 = r * r;
    double y = 0x1.62e42ff0c52d6p-1 / 32 * r + 1.0;
    y = q * r2 + y;
    return (float)(y * s);
}
// which: 0 logf, 1 expf
EXPORT int32_t gpuwm_glibc239_unary_array_f32(u32 which, const float* in, float* out, size_t length, size_t workers) {
    if (which > 1 || !workers) return ERR_DIMENSION;
    if (length && (!in || !out)) return ERR_NULL;
    run_ranges(length, std::min(workers, (length + 16383) / 16384), [=](size_t b, size_t e) {
        if (which) for (size_t i = b; i < e; ++i) out[i] = g_expf(in[i]);
        else for (size_t i = b; i < e; ++i) out[i] = g_logf(in[i]);
    });
    return OK;
}
// a base or an exponent of one element is every cell's
EXPORT int32_t gpuwm_glibc239_powf_array_f32(const float* base, const float* exponent, float* out, size_t length, size_t bases,
                                             size_t exponents, size_t workers) {
    if (!length) return OK;
    if (!base || !exponent || !out) return ERR_NULL;
    if (!workers || (bases != 1 && bases != length) || (exponents != 1 && exponents != length)) return ERR_DIMENSION;
    const size_t p = bases != 1, q = exponents != 1;
    run_ranges(length, std::min(workers, (length + 16383) / 16384), [=](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) out[i] = g_powf(base[i * p], exponent[i * q]);
    });
    return OK;
}

static inline float g_log1pf(float x) {
    static const u32 LP[7] = {0x3F2AAAAB, 0x3ECCCCCD, 0x3E924925, 0x3E638E29, 0x3E3A3325, 0x3E1CD04F, 0x3E178897};
    const float LN2_HI = bits<float>(0x3F317180u), LN2_LO = bits<float>(0x3717F7D1u);
    const int32_t hx = bits<int32_t>(x), ax = hx & 0x7fffffff;
    if (ax > 0x7f800000) return bits<float>((u32)hx | 0x00400000u);
    int32_t k = 1, hu = 0;
    float f = 0.0f, c = 0.0f;
    if (hx < 0x3ed413d7) {
        if (ax >= 0x3f800000) return x == -1.0f ? -std::numeric_limits<float>::infinity() : bits<float>(0xffc00000u);
        if (ax < 0x31000000) return x;
        if (hx > 0 || hx <= (int32_t)0xbe95f61fu) { k = 0; f = x; hu = 1; }
    } else if (hx >= 0x7f800000) return x + x;
    if (k != 0) {
        float u;
        if (hx < 0x5a000000) {
            u = 1.0f + x;
            hu = bits<int32_t>(u);
            k = (hu >> 23) - 127;
            c = k > 0 ? 1.0f - (u - x) : x - (u - 1.0f);
            c /= u;
        } else {
            u = x;
            hu = bits<int32_t>(u);
            k = (hu >> 23) - 127;
        }
        hu &= 0x007fffff;
        if (hu < 0x3504f7) u = bits<float>((u32)(hu | 0x3f800000));
        else {
            k += 1;
            u = bits<float>((u32)(hu | 0x3f000000));
            hu = (0x00800000 - hu) >> 2;
        }
        f = u - 1.0f;
    }
    const float hfsq = 0.5f * f * f, kf = (float)k;
    if (hu == 0) {
        if (f == 0.0f) {
            if (k == 0) return 0.0f;
            c += kf * LN2_LO;
            return kf * LN2_HI + c;
        }
        const float r = hfsq * (1.0f - bits<float>(LP[0]) * f);
        if (k == 0) return f - r;
        return kf * LN2_HI - ((r - (kf * LN2_LO + c)) - f);
    }
    const float s = f / (2.0f + f), z = s * s;
    float r = z * bits<float>(LP[6]);
    for (int n = 5; n >= 1; --n) r = z * (r + bits<float>(LP[n]));
    r = z * (r + bits<float>(LP[0]));
    if (k == 0) return f - (hfsq - s * (hfsq + r));
    return kf * LN2_HI - ((hfsq - (s * (hfsq + r) + (kf * LN2_LO + c))) - f);
}

// ------------------------------------------------------------------ state_fields.rs: pressure and inverse density
struct Strided {                               // a f32 field by element strides; 0 repeats the value along that axis
    float* at; ptrdiff_t k, j, i;
    float& operator()(size_t kk, size_t jj, size_t ii) const { return at[(ptrdiff_t)kk * k + (ptrdiff_t)jj * j + (ptrdiff_t)ii * i]; }
};

EXPORT int32_t gpuwm_state_eos_f32(const Strided* fields, const float* const* profiles, const float* scalars, u32 option,
                                   size_t levels, size_t rows, size_t columns, size_t workers) {
    if (levels * rows * columns == 0) return OK;
    if (!fields || !profiles || !scalars) return ERR_NULL;
    if (!workers || option < 1 || option > 2) return ERR_DIMENSION;
    for (int n = 0; n < 12; ++n) if (n != 2 && !fields[n].at) return ERR_NULL;
    for (int n = 0; n < 9; ++n) if (!profiles[n] && (n < 6) == (option == 2)) return ERR_NULL;
    const Strided thb = fields[0], thp = fields[1], qv = fields[2], phb = fields[3], php = fields[4], resid = fields[5],
                  alb = fields[6], mub = fields[7], mup = fields[8], p = fields[9], al = fields[10], alt = fields[11];
    const bool moist = qv.at != nullptr;
    const float *c3f = profiles[0], *c4f = profiles[1], *c3h = profiles[2], *c4h = profiles[3], *dc3f = profiles[4], *dc4f = profiles[5],
                *rdnw = profiles[6], *c1h = profiles[7], *c2h = profiles[8];
    const float p_top = scalars[0], rd = scalars[1], p0 = scalars[2], gamma = scalars[3], rvovrd = scalars[4];
    run_ranges(rows, std::min(workers, rows), [&](size_t start, size_t stop) {
        for (size_t j = start; j < stop; ++j)
            for (size_t k = 0; k < levels; ++k)
                for (size_t i = 0; i < columns; ++i) {
                    const float mu = mub(0, j, i) + mup(0, j, i);
                    float theta = thb(k, j, i) + thp(k, j, i);
                    if (moist) theta *= 1.0f + rvovrd * qv(k, j, i);
                    const float thickness = (phb(k + 1, j, i) - phb(k, j, i)) + resid(k, j, i);
                    const float dphi = thickness + (php(k + 1, j, i) - php(k, j, i)), base = alb(k, j, i);
                    float volume, perturbation;
                    if (option == 2) {
                        const float pfu = c3f[k + 1] * mu + c4f[k + 1] + p_top, dpf = dc3f[k] * mu + dc4f[k],
                                    phm = c3h[k] * mu + c4h[k] + p_top;
                        perturbation = dphi / phm / g_log1pf(dpf / pfu) - base;
                        volume = perturbation + base;
                    } else {
                        volume = -dphi * rdnw[k] / (c1h[k] * mu + c2h[k]);
                        perturbation = volume - base;
                    }
                    p(k, j, i) = p0 * g_powf((rd * theta) / (p0 * volume), gamma);
                    al(k, j, i) = perturbation;
                    alt(k, j, i) = volume;
                }
    });
    return OK;
}

// ------------------------------------------------------------------ field_formula.rs: a formula as steps on a stack
namespace formula {
constexpr size_t BLOCK = 1024;                 // cells a step works on at a time
enum Kind { Flag, Whole, Single, Double };
struct Step { i64 code; Kind kind; i64 names; };
struct Operand { const char* at; i64 stored; i64 strides[4]; size_t length; };
struct Held {
    std::unique_ptr<u64[]> v{new u64[BLOCK]()};
    template <class T> T* of() const { return (T*)v.get(); }
};
typedef unsigned char flag;

template <class T> static inline T least(T a, T b) { return a < b || a != a ? a : b; }      // NumPy's: a NaN wins
template <class T> static inline T most(T a, T b) { return a > b || a != a ? a : b; }
template <class T> static inline T remainder(T a, T b) {                                    // the sign of the divisor
    const T left = std::fmod(a, b);
    if (b == 0) return left;
    if (left != 0) return (b < 0) != (left < 0) ? left + b : left;
    return std::copysign((T)0, b);
}
template <class T> static inline i64 whole(T x) {                                           // Rust's "as i64"
    if (x != x) return 0;
    if (x >= (T)9223372036854775808.0) return INT64_MAX;
    if (x <= -(T)9223372036854775808.0) return INT64_MIN;
    return (i64)x;
}
template <class T, class U, class F> static inline void each(const Held& a, Held& out, size_t n, F f) {
    const T* __restrict x = a.of<T>(); U* __restrict o = out.of<U>();
    for (size_t i = 0; i < n; ++i) o[i] = f(x[i]);
}
template <class T, class U, class F> static inline void pairs(const Held& a, const Held& b, Held& out, size_t n, F f) {
    const T* __restrict x = a.of<T>(); const T* __restrict y = b.of<T>(); U* __restrict o = out.of<U>();
    for (size_t i = 0; i < n; ++i) o[i] = f(x[i], y[i]);
}

template <class T> static bool unary_real(i64 code, const Held& a, Held& out, size_t n) {
    typedef std::numeric_limits<T> L;
    switch (code) {
    case 20: each<T, T>(a, out, n, [](T x) { return -x; }); return true;
    case 21: each<T, T>(a, out, n, [](T x) { return std::fabs(x); }); return true;
    case 22: each<T, T>(a, out, n, [](T x) { return std::sqrt(x); }); return true;
    case 23: each<T, T>(a, out, n, [](T x) { return std::floor(x); }); return true;
    case 24: each<T, T>(a, out, n, [](T x) { return x != x ? (T)0 : x < L::lowest() ? L::lowest() : x > L::max() ? L::max() : x; }); return true;
    case 25: each<T, T>(a, out, n, [](T x) { return std::cos(x * (T)0.017453292519943295769236907684886); }); return true;
    case 26: each<T, T>(a, out, n, [](T x) { return std::cbrt(x); }); return true;
    case 50: each<T, flag>(a, out, n, [](T x) { return (flag)(std::fabs(x) <= L::max()); }); return true;
    case 51: each<T, flag>(a, out, n, [](T x) { return (flag)(x != x); }); return true;
    }
    return false;
}
static bool unary(const Step& s, const Held& a, Held& out, size_t n) {
    if (s.code == 2) {
        if (s.names < 0 || s.names > 3) return false;
        switch (s.kind * 4 + (int)s.names) {
        case Flag * 4 + Whole: each<flag, i64>(a, out, n, [](flag x) { return (i64)x; }); return true;
        case Flag * 4 + Single: each<flag, float>(a, out, n, [](flag x) { return (float)x; }); return true;
        case Flag * 4 + Double: each<flag, double>(a, out, n, [](flag x) { return (double)x; }); return true;
        case Whole * 4 + Single: each<i64, float>(a, out, n, [](i64 x) { return (float)x; }); return true;
        case Whole * 4 + Double: each<i64, double>(a, out, n, [](i64 x) { return (double)x; }); return true;
        case Single * 4 + Double: each<float, double>(a, out, n, [](float x) { return (double)x; }); return true;
        case Double * 4 + Single: each<double, float>(a, out, n, [](double x) { return (float)x; }); return true;
        case Single * 4 + Whole: each<float, i64>(a, out, n, whole<float>); return true;
        case Double * 4 + Whole: each<double, i64>(a, out, n, whole<double>); return true;
        }
        return false;
    }
    if (s.kind == Flag) {
        if (s.code != 43) return false;
        each<flag, flag>(a, out, n, [](flag x) { return (flag)(x ^ 1); });
        return true;
    }
    if (s.kind == Whole) {
        if (s.code == 20) each<i64, i64>(a, out, n, [](i64 x) { return (i64)(0 - (u64)x); });
        else if (s.code == 21) each<i64, i64>(a, out, n, [](i64 x) { return x < 0 ? (i64)(0 - (u64)x) : x; });
        else return false;
        return true;
    }
    return s.kind == Single ? unary_real<float>(s.code, a, out, n) : unary_real<double>(s.code, a, out, n);
}

template <class T> static bool ordered(i64 code, const Held& a, const Held& b, Held& out, size_t n) {
    switch (code) {
    case 15: pairs<T, T>(a, b, out, n, least<T>); return true;
    case 16: pairs<T, T>(a, b, out, n, most<T>); return true;
    case 30: pairs<T, flag>(a, b, out, n, [](T x, T y) { return (flag)(x < y); }); return true;
    case 31: pairs<T, flag>(a, b, out, n, [](T x, T y) { return (flag)(x <= y); }); return true;
    case 32: pairs<T, flag>(a, b, out, n, [](T x, T y) { return (flag)(x > y); }); return true;
    case 33: pairs<T, flag>(a, b, out, n, [](T x, T y) { return (flag)(x >= y); }); return true;
    case 34: pairs<T, flag>(a, b, out, n, [](T x, T y) { return (flag)(x == y); }); return true;
    case 35: pairs<T, flag>(a, b, out, n, [](T x, T y) { return (flag)(x != y); }); return true;
    }
    return false;
}
template <class T> static bool binary_real(i64 code, const Held& a, const Held& b, Held& out, size_t n) {
    switch (code) {
    case 10: pairs<T, T>(a, b, out, n, [](T x, T y) { return x + y; }); return true;
    case 11: pairs<T, T>(a, b, out, n, [](T x, T y) { return x - y; }); return true;
    case 12: pairs<T, T>(a, b, out, n, [](T x, T y) { return x * y; }); return true;
    case 13: pairs<T, T>(a, b, out, n, [](T x, T y) { return x / y; }); return true;
    case 14: pairs<T, T>(a, b, out, n, remainder<T>); return true;
    case 17: pairs<T, T>(a, b, out, n, [](T x, T y) { return x < y ? y : x; }); return true;   // numpy.clip's two bounds
    case 18: pairs<T, T>(a, b, out, n, [](T x, T y) { return x > y ? y : x; }); return true;
    }
    return ordered<T>(code, a, b, out, n);
}
static bool binary(const Step& s, const Held& a, const Held& b, Held& out, size_t n) {
    switch (s.kind) {
    case Single: return binary_real<float>(s.code, a, b, out, n);
    case Double: return binary_real<double>(s.code, a, b, out, n);
    case Whole:
        switch (s.code) {
        case 10: pairs<u64, u64>(a, b, out, n, [](u64 x, u64 y) { return x + y; }); return true;
        case 11: pairs<u64, u64>(a, b, out, n, [](u64 x, u64 y) { return x - y; }); return true;
        case 12: pairs<u64, u64>(a, b, out, n, [](u64 x, u64 y) { return x * y; }); return true;
        }
        return ordered<i64>(s.code, a, b, out, n);
    case Flag:
        switch (s.code) {
        case 34: pairs<flag, flag>(a, b, out, n, [](flag x, flag y) { return (flag)(x == y); }); return true;
        case 35: case 42: pairs<flag, flag>(a, b, out, n, [](flag x, flag y) { return (flag)(x ^ y); }); return true;
        case 40: pairs<flag, flag>(a, b, out, n, [](flag x, flag y) { return (flag)(x & y); }); return true;
        case 41: pairs<flag, flag>(a, b, out, n, [](flag x, flag y) { return (flag)(x | y); }); return true;
        }
    }
    return false;
}

template <class T> static void pick_of(const Held& f, const Held& a, const Held& b, Held& out, size_t n) {
    const flag* __restrict w = f.of<flag>(); const T* __restrict x = a.of<T>(); const T* __restrict y = b.of<T>(); T* __restrict o = out.of<T>();
    for (size_t i = 0; i < n; ++i) o[i] = w[i] ? x[i] : y[i];
}
static void pick(Kind kind, const Held& f, const Held& a, const Held& b, Held& out, size_t n) {
    if (kind == Flag) pick_of<flag>(f, a, b, out, n);
    else if (kind == Single) pick_of<float>(f, a, b, out, n);
    else pick_of<u64>(f, a, b, out, n);
}

template <class T, class U> static bool take_as(const Operand& t, const Held& places, Held& out, size_t n) {
    const i64* at = places.of<i64>(); U* o = out.of<U>();
    for (size_t i = 0; i < n; ++i) { if (at[i] < 0 || (size_t)at[i] >= t.length) return false; o[i] = (U)((const T*)t.at)[at[i]]; }
    return true;
}
static bool take(const Operand& t, const Held& places, Held& out, size_t n) {
    switch (t.stored) {
    case 0: return take_as<flag, flag>(t, places, out, n);
    case 5: return take_as<int32_t, i64>(t, places, out, n);
    case 7: return take_as<i64, i64>(t, places, out, n);
    case 8: return take_as<float, float>(t, places, out, n);
    case 9: return take_as<double, double>(t, places, out, n);
    }
    return false;
}

template <class T, class U> static bool load_as(const char* from, i64 stride, Held& out, size_t n) {
    U* __restrict o = out.of<U>();
    if (stride == (i64)sizeof(T)) for (size_t i = 0; i < n; ++i) o[i] = (U)((const T*)from)[i];
    else for (size_t i = 0; i < n; ++i) o[i] = (U) * (const T*)(from + (i64)i * stride);
    return true;
}
static bool load(const char* from, i64 stored, i64 stride, Held& out, size_t n) {
    switch (stored) {
    case 0: load_as<flag, flag>(from, stride, out, n); for (size_t i = 0; i < n; ++i) out.of<flag>()[i] = out.of<flag>()[i] != 0; return true;
    case 1: return load_as<int8_t, i64>(from, stride, out, n);
    case 2: return load_as<uint8_t, i64>(from, stride, out, n);
    case 3: return load_as<int16_t, i64>(from, stride, out, n);
    case 4: return load_as<uint16_t, i64>(from, stride, out, n);
    case 5: return load_as<int32_t, i64>(from, stride, out, n);
    case 6: return load_as<u32, i64>(from, stride, out, n);
    case 7: return load_as<i64, i64>(from, stride, out, n);
    case 8: return load_as<float, float>(from, stride, out, n);
    case 9: return load_as<double, double>(from, stride, out, n);
    }
    return false;
}
template <class T, class U> static bool keep_as(const Held& held, char* out, size_t at, size_t n) {
    const U* x = held.of<U>(); T* o = (T*)out + at;
    for (size_t i = 0; i < n; ++i) o[i] = (T)x[i];
    return true;
}
static bool keep(const Held& held, i64 stored, char* out, size_t at, size_t n) {
    switch (stored) {
    case 0: return keep_as<flag, flag>(held, out, at, n);
    case 1: return keep_as<int8_t, i64>(held, out, at, n);
    case 2: return keep_as<uint8_t, i64>(held, out, at, n);
    case 3: return keep_as<int16_t, i64>(held, out, at, n);
    case 4: return keep_as<uint16_t, i64>(held, out, at, n);
    case 5: return keep_as<int32_t, i64>(held, out, at, n);
    case 6: return keep_as<u32, i64>(held, out, at, n);
    case 7: return keep_as<i64, i64>(held, out, at, n);
    case 8: return keep_as<float, float>(held, out, at, n);
    case 9: return keep_as<double, double>(held, out, at, n);
    }
    return false;
}

// The steps for cells start..stop in the order of the result; what is left on the stack goes to done.
template <class D> static bool run(const std::vector<Step>& steps, const u64* numbers, size_t constants,
                                   const std::vector<Operand>& operands, const size_t* shape, size_t start, size_t stop, D done) {
    std::vector<Held> stack, spare;
    auto pop = [&stack](Held& h) { if (stack.empty()) return false; h = std::move(stack.back()); stack.pop_back(); return true; };
    for (size_t at = start, n; at < stop; at += n) {
        size_t place[4], left = at;
        for (int d = 3; d >= 0; --d) { place[d] = left % shape[d]; left /= shape[d]; }
        n = std::min(std::min(BLOCK, shape[3] - place[3]), stop - at);
        for (const Step& s : steps) {
            Held out, a, b, f;
            a.v.reset(); b.v.reset(); f.v.reset();
            if (!spare.empty()) { out = std::move(spare.back()); spare.pop_back(); }
            const bool named = s.names >= 0;
            if (s.code == 0) {
                if (!named || (size_t)s.names >= operands.size()) return false;
                const Operand& o = operands[s.names];
                i64 offset = 0;
                for (int d = 0; d < 4; ++d) offset += (i64)place[d] * o.strides[d];
                if (!load(o.at + offset, o.stored, o.strides[3], out, n)) return false;
            } else if (s.code == 1) {
                if (!named || (size_t)s.names >= constants || (s.kind != Whole && s.kind != Double)) return false;
                std::fill_n(out.of<u64>(), n, numbers[s.names]);
            } else if (s.code == 60) {
                if (!pop(b) || !pop(a) || !pop(f)) return false;
                pick(s.kind, f, a, b, out, n);
                spare.push_back(std::move(f)); spare.push_back(std::move(a)); spare.push_back(std::move(b));
            } else if (s.code == 61) {
                if (!pop(a) || !named || (size_t)s.names >= operands.size() || !take(operands[s.names], a, out, n)) return false;
                spare.push_back(std::move(a));
            } else if (s.code == 2 || (s.code >= 20 && s.code <= 26) || s.code == 43 || s.code == 50 || s.code == 51) {
                if (!pop(a) || !unary(s, a, out, n)) return false;
                spare.push_back(std::move(a));
            } else {
                if (!pop(b) || !pop(a) || !binary(s, a, b, out, n)) return false;
                spare.push_back(std::move(a)); spare.push_back(std::move(b));
            }
            stack.push_back(std::move(out));
        }
        if (stack.size() != 1 || !done(stack[0], at, n)) return false;
        spare.push_back(std::move(stack[0]));
        stack.clear();
    }
    return true;
}
template <class T> static double join_all(const Held& held, size_t n, u32 reduce) {
    const T* x = held.of<T>();
    double v = (double)x[0];
    for (size_t i = 1; i < n; ++i) v = reduce == 1 ? most(v, (double)x[i]) : least(v, (double)x[i]);
    return v;
}
template <class T> static std::pair<double, size_t> first_least(const Held& held, size_t at, size_t n) {
    const T* x = held.of<T>();
    std::pair<double, size_t> best((double)x[0], at);
    for (size_t i = 0; i < n; ++i) {
        const double v = (double)x[i];
        if (v < best.first || (v != v && best.first == best.first)) best = {v, at + i};
    }
    return best;
}
}  // namespace formula

// steps: (what, on which kind, naming what) each; operands: address, stored type, four strides in bytes, a table's length;
// reduce 0: the values to out as type stored; 1, 2, 3: the greatest, the least, how many are set; 4: the least and where.
EXPORT int32_t gpuwm_field_formula(const i64* steps, size_t count, const u64* numbers, size_t constants, const i64* operands,
                                   size_t fields, const size_t* shape, u32 reduce, i64 stored, char* out, size_t workers) {
    using namespace formula;
    if (!steps || !shape || !out || (constants && !numbers) || (fields && !operands)) return ERR_NULL;
    std::vector<Step> S;
    for (size_t n = 0; n < count; ++n) {
        const i64* t = steps + 3 * n;
        if (t[1] < 0 || t[1] > 3) return ERR_DIMENSION;
        S.push_back({t[0], (Kind)t[1], t[2]});
    }
    std::vector<Operand> O;
    for (size_t n = 0; n < fields; ++n) {
        const i64* t = operands + 7 * n;
        O.push_back({(const char*)t[0], t[1], {t[2], t[3], t[4], t[5]}, (size_t)t[6]});
    }
    const size_t cells = shape[0] * shape[1] * shape[2] * shape[3];
    if (!cells) return reduce == 0 ? OK : ERR_DIMENSION;
    std::mutex mu;
    bool failed = false, any = false;
    double found = 0;
    std::pair<double, size_t> place(0, 0);
    auto join = [reduce](double a, double b) { return reduce == 1 ? most(a, b) : reduce == 2 ? least(a, b) : a + b; };
    run_ranges(cells, cells < 32 * BLOCK ? 1 : workers, [&](size_t start, size_t stop) {
        const bool ok = run(S, numbers, constants, O, shape, start, stop, [&](const Held& held, size_t at, size_t n) {
            if (reduce == 0) return keep(held, stored, out, at, n);
            if (reduce == 4) {
                if (stored != 8 && stored != 9) return false;
                const auto best = stored == 8 ? first_least<float>(held, at, n) : first_least<double>(held, at, n);
                std::lock_guard<std::mutex> lk(mu);
                const bool x = best.first != best.first, y = place.first != place.first;
                if (!any || (!x && !y && best.first != place.first ? best.first < place.first : x != y ? x : best.second < place.second)) place = best;
                any = true;
                return true;
            }
            double part = 0;
            if (reduce == 3 && stored == 0) for (size_t i = 0; i < n; ++i) part += held.of<flag>()[i];
            else if (reduce > 2 || stored == 0) return false;
            else part = stored == 8 ? join_all<float>(held, n, reduce) : stored == 9 ? join_all<double>(held, n, reduce) : join_all<i64>(held, n, reduce);
            std::lock_guard<std::mutex> lk(mu);
            found = any ? join(found, part) : part;
            any = true;
            return true;
        });
        if (!ok) { std::lock_guard<std::mutex> lk(mu); failed = true; }
    });
    if (failed || (reduce && !any)) return ERR_DIMENSION;
    if (reduce == 4) { ((double*)out)[0] = place.first; ((double*)out)[1] = (double)place.second; }
    else if (reduce) ((double*)out)[0] = found;
    return OK;
}

// NumPy's sum of a contiguous block: pairwise above 128 values, eight running sums below.
template <class T> static T pairwise(const T* v, size_t n) {
    T sum = 0;
    if (n < 8) { for (size_t i = 0; i < n; ++i) sum += v[i]; return sum; }
    if (n > 128) { const size_t half = n / 2 - (n / 2) % 8; return pairwise(v, half) + pairwise(v + half, n - half); }
    T r[8];
    for (int k = 0; k < 8; ++k) r[k] = v[k];
    size_t i = 8;
    for (; i < n - n % 8; i += 8) for (int k = 0; k < 8; ++k) r[k] += v[i + k];
    sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) sum += v[i];
    return sum;
}
// A field's sum as NumPy gives it in double precision (floats in its 8192-cell buffers); own adds floats as floats.
EXPORT int32_t gpuwm_field_sum(const void* values, u32 kind, size_t cells, u32 own, double* out) {
    if (!out || (cells && !values)) return ERR_NULL;
    if (!cells) *out = 0;
    else if (kind == 8) *out = pairwise((const double*)values, cells);
    else if (kind == 4 && own) *out = (double)pairwise((const float*)values, cells);
    else if (kind == 4) {
        std::vector<double> held(8192);
        const float* x = (const float*)values;
        double sum = 0;
        for (size_t at = 0, n; at < cells; at += n) {
            n = std::min((size_t)8192, cells - at);
            for (size_t i = 0; i < n; ++i) held[i] = (double)x[at + i];
            sum += pairwise(held.data(), n);
        }
        *out = sum;
    } else return ERR_DIMENSION;
    return OK;
}

// ------------------------------------------------------------------ real_init.rs, nest_fields.rs, side_winds.rs: whole fields
template <class A, class B> static void gather_row(const char* from, ptrdiff_t step, B* out, size_t n) {
    if (step == (ptrdiff_t)sizeof(A)) for (size_t i = 0; i < n; ++i) out[i] = (B)((const A*)from)[i];
    else for (size_t i = 0; i < n; ++i) out[i] = (B) * (const A*)(from + (ptrdiff_t)i * step);
}
// A strided volume into a contiguous one, widening or narrowing f32 and f64.
EXPORT int32_t gpuwm_field_gather(const char* source, u32 source_kind, const ptrdiff_t* strides, const size_t* shape, char* target,
                                  u32 target_kind, size_t workers) {
    if (!source || !strides || !shape || !target) return ERR_NULL;
    if ((source_kind != 4 && source_kind != 8) || (target_kind != 4 && target_kind != 8) || !workers) return ERR_DIMENSION;
    const size_t nz = shape[0], ny = shape[1], nx = shape[2], size = nz * ny * nx;
    if (!size) return OK;
    run_ranges(nz * ny, std::min(workers, (size + 16383) / 16384), [&](size_t start, size_t stop) {
        for (size_t row = start; row < stop; ++row) {
            const char* from = source + (ptrdiff_t)(row / ny) * strides[0] + (ptrdiff_t)(row % ny) * strides[1];
            char* to = target + row * nx * target_kind;
            if (source_kind == 4 && target_kind == 4) gather_row<float>(from, strides[2], (float*)to, nx);
            else if (source_kind == 4) gather_row<float>(from, strides[2], (double*)to, nx);
            else if (target_kind == 4) gather_row<double>(from, strides[2], (float*)to, nx);
            else gather_row<double>(from, strides[2], (double*)to, nx);
        }
    });
    return OK;
}

// (after - before) / seconds, in the fields' own precision.
// Whole blocks of memory (plain_memory.rs): the same bytes?  and a copy
EXPORT int32_t gpuwm_same_bytes(const void* a, const void* b, size_t bytes, u32* same, size_t workers) {
    if (!same || (bytes && (!a || !b))) return ERR_NULL;
    if (!workers) return ERR_DIMENSION;
    std::atomic<bool> all{true};
    run_ranges(bytes, std::min(workers, (bytes + 65535) / 65536), [&](size_t s, size_t e) {
        if (all && std::memcmp((const char*)a + s, (const char*)b + s, e - s)) all = false;
    });
    *same = all;
    return OK;
}
EXPORT int32_t gpuwm_copy_bytes(const void* from, void* to, size_t bytes, size_t workers) {
    if (bytes && (!from || !to)) return ERR_NULL;
    if (!workers) return ERR_DIMENSION;
    run_ranges(bytes, std::min(workers, (bytes + 65535) / 65536), [=](size_t s, size_t e) { std::memcpy((char*)to + s, (const char*)from + s, e - s); });
    return OK;
}

// Chosen levels, and chosen columns, of a contiguous field (since ArWen 3.1.4 its boundary snapshot takes them): value[order] and value[..., order].
EXPORT int32_t gpuwm_field_take_levels(const char* from, const i64* order, size_t levels, size_t count, size_t bytes, char* to, size_t workers) {
    if (!from || !order || !to) return ERR_NULL;
    if (!workers) return ERR_DIMENSION;
    for (size_t k = 0; k < count; ++k) if (order[k] < 0 || (size_t)order[k] >= levels) return ERR_DIMENSION;
    run_ranges(count, std::min(workers, (count * bytes + 65535) / 65536), [=](size_t s, size_t e) {
        for (size_t k = s; k < e; ++k) std::memcpy(to + k * bytes, from + (size_t)order[k] * bytes, bytes);
    });
    return OK;
}
EXPORT int32_t gpuwm_field_take_columns(const char* from, size_t item, size_t rows, size_t columns, const i64* order, size_t count, char* to, size_t workers) {
    if (!from || !order || !to) return ERR_NULL;
    if (!workers || !item) return ERR_DIMENSION;
    for (size_t k = 0; k < count; ++k) if (order[k] < 0 || (size_t)order[k] >= columns) return ERR_DIMENSION;
    run_ranges(rows, std::min(workers, (rows * count * item + 65535) / 65536), [=](size_t s, size_t e) {
        for (size_t r = s; r < e; ++r) {
            const char* row = from + r * columns * item;
            char* out = to + r * count * item;
            if (item == 4) for (size_t k = 0; k < count; ++k) ((u32*)out)[k] = ((const u32*)row)[order[k]];
            else for (size_t k = 0; k < count; ++k) std::memcpy(out + k * item, row + (size_t)order[k] * item, item);
        }
    });
    return OK;
}

// Blocks of equal size, one after another (numpy.stack).
EXPORT int32_t gpuwm_stack(const char* const* parts, size_t count, size_t bytes, char* to, size_t workers) {
    if (count && (!parts || !to)) return ERR_NULL;
    if (!workers) return ERR_DIMENSION;
    for (size_t k = 0; k < count && bytes; ++k) if (!parts[k]) return ERR_NULL;
    run_ranges(count, std::min(workers, (count * bytes + 65535) / 65536), [=](size_t s, size_t e) { for (size_t k = s; k < e; ++k) std::memcpy(to + k * bytes, parts[k], bytes); });
    return OK;
}

template <class T> static void tendency(const T* a, const T* b, T seconds, T* out, size_t n, size_t workers) {
    run_ranges(n, workers, [=](size_t start, size_t stop) { for (size_t i = start; i < stop; ++i) out[i] = (b[i] - a[i]) / seconds; });
}
EXPORT int32_t gpuwm_boundary_tendency(const void* before, const void* after, u32 kind, size_t length, double seconds, void* out, size_t workers) {
    if (!length) return OK;
    if (!before || !after || !out) return ERR_NULL;
    if (!workers || (kind != 4 && kind != 8)) return ERR_DIMENSION;
    if (kind == 4) tendency((const float*)before, (const float*)after, (float)seconds, (float*)out, length, workers);
    else tendency((const double*)before, (const double*)after, seconds, (double*)out, length, workers);
    return OK;
}

// How many cells lie outside least..most or are not finite.
template <class T> static u64 count_outside(const T* x, double lo, double hi, size_t b, size_t e) {
    u64 n = 0;
    for (size_t i = b; i < e; ++i) n += !((double)x[i] >= lo && (double)x[i] <= hi);
    return n;
}
EXPORT int32_t gpuwm_field_outside(const void* field, u32 kind, double least, double most, size_t length, u64* count, size_t workers) {
    if (!count || (length && !field)) return ERR_NULL;
    if ((kind != 4 && kind != 8) || !workers) return ERR_DIMENSION;
    std::atomic<u64> total{0};
    run_ranges(length, std::min(workers, (length + 65535) / 65536), [&](size_t b, size_t e) {
        total += kind == 4 ? count_outside((const float*)field, least, most, b, e) : count_outside((const double*)field, least, most, b, e);
    });
    *count = total;
    return OK;
}

// ------------------------------------------------------------------ portable_math.rs: exp and log in double precision
// The Rust libm crate's, which are musl's and FreeBSD's e_exp.c and e_log.c:
//   Copyright (C) 1993, 2004 by Sun Microsystems, Inc. All rights reserved.
//   Permission to use, copy, modify, and distribute this software is freely granted, provided that this notice is preserved.
static double portable_exp(double x) {
    const u32 top = (u32)(bits<u64>(x) >> 32), hx = top & 0x7fffffffu;
    const int sign = (int)(top >> 31);
    if (hx >= 0x4086232bu) {
        if (x != x) return x;
        if (x > 709.782712893383973096) return x * bits<double>((u64)0x7fe0000000000000);
        if (x < -745.13321910194110842) return 0.0;
    }
    double hi, lo;
    int k = 0;
    if (hx > 0x3fd62e42u) {
        k = hx >= 0x3ff0a2b2u ? (int)(1.44269504088896338700e+00 * x + (sign ? -0.5 : 0.5)) : 1 - sign - sign;
        hi = x - k * 6.93147180369123816490e-01;
        lo = k * 1.90821492927058770002e-10;
        x = hi - lo;
    } else if (hx > 0x3e300000u) { hi = x; lo = 0; }
    else return 1.0 + x;
    const double xx = x * x;
    const double c = x - xx * (1.66666666666666019037e-01 + xx * (-2.77777777770155933842e-03 + xx * (6.61375632143793436117e-05
                       + xx * (-1.65339022054652515390e-06 + xx * 4.13813679705723846039e-08))));
    const double y = 1.0 + (x * c / (2.0 - c) - lo + hi);
    return k ? std::scalbn(y, k) : y;
}
static double portable_log(double x) {
    u64 ui = bits<u64>(x);
    u32 hx = (u32)(ui >> 32);
    int k = 0;
    if (hx < 0x00100000u || hx >> 31) {
        if (ui << 1 == 0) return -std::numeric_limits<double>::infinity();
        if (hx >> 31) return std::numeric_limits<double>::quiet_NaN();
        k -= 54;
        x *= 18014398509481984.0;
        ui = bits<u64>(x);
        hx = (u32)(ui >> 32);
    } else if (hx >= 0x7ff00000u) return x;
    else if (hx == 0x3ff00000u && ui << 32 == 0) return 0.0;
    hx += 0x3ff00000u - 0x3fe6a09eu;
    k += (int)(hx >> 20) - 0x3ff;
    hx = (hx & 0x000fffffu) + 0x3fe6a09eu;
    x = bits<double>(((u64)hx << 32) | (ui & 0xffffffffu));
    const double f = x - 1.0, hfsq = 0.5 * f * f, s = f / (2.0 + f), z = s * s, w = z * z, dk = k;
    const double t1 = w * (3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
    const double t2 = z * (6.666666666666735130e-01 + w * (2.857142874366239149e-01 + w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01)));
    return s * (hfsq + (t2 + t1)) + dk * 1.90821492927058770002e-10 - hfsq + f + dk * 6.93147180369123816490e-01;
}
// op 0 exp, 1 log; the others (sin, cos, ...) are ERR_DIMENSION, which stops the run with their name.
EXPORT int32_t gpuwm_portable_unary_f64(u32 op, const double* in, double* out, size_t length, size_t workers) {
    if (op > 1 || !workers) return ERR_DIMENSION;
    if (length && (!in || !out)) return ERR_NULL;
    run_ranges(length, std::min(workers, (length + 16383) / 16384), [=](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) out[i] = op ? portable_log(in[i]) : portable_exp(in[i]);
    });
    return OK;
}

// ------------------------------------------------------------------ host_arrays.rs: a start state over terrain, whose base state is three-dimensional
EXPORT int32_t gpuwm_host_copy_f64_f32(const double* from, float* to, size_t length, size_t workers) {
    if (!workers) return ERR_DIMENSION;
    if (length && (!from || !to)) return ERR_NULL;
    run_ranges(length, std::min(workers, (length + 16383) / 16384), [=](size_t b, size_t e) { for (size_t i = b; i < e; ++i) to[i] = (float)from[i]; });
    return OK;
}
EXPORT int32_t gpuwm_parallel_copy_f32(const float* from, float* to, size_t length, size_t workers) { return gpuwm_copy_bytes(from, to, length * 4, workers); }

// first - second in binary64, stored as binary32.
EXPORT int32_t gpuwm_host_difference_f64_f32(const double* first, const double* second, float* to, size_t length, size_t workers) {
    if (!workers) return ERR_DIMENSION;
    if (length && (!first || !second || !to)) return ERR_NULL;
    run_ranges(length, std::min(workers, (length + 16383) / 16384), [=](size_t b, size_t e) { for (size_t i = b; i < e; ++i) to[i] = (float)(first[i] - second[i]); });
    return OK;
}

// Fields of binary32 (kind 4) and binary64 (8) summed in binary64, in the order given.
EXPORT int32_t gpuwm_host_sum_f64(const void* const* fields, const u32* kinds, size_t count, double* to, size_t length, size_t workers) {
    if (!count || !workers) return ERR_DIMENSION;
    if (!length) return OK;
    if (!fields || !kinds || !to) return ERR_NULL;
    for (size_t k = 0; k < count; ++k) {
        if (kinds[k] != 4 && kinds[k] != 8) return ERR_DIMENSION;
        if (!fields[k]) return ERR_NULL;
    }
    auto read = [=](size_t k, size_t i) { return kinds[k] == 4 ? (double)((const float*)fields[k])[i] : ((const double*)fields[k])[i]; };
    run_ranges(length, std::min(workers, (length + 16383) / 16384), [=](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            double v = read(0, i);
            for (size_t k = 1; k < count; ++k) v += read(k, i);
            to[i] = v;
        }
    });
    return OK;
}

// Mass points to the faces between them along x (axis 2) or y (1); the outer faces take their neighbour's value.
EXPORT int32_t gpuwm_host_stagger_f64(const double* from, double* to, size_t levels, size_t rows, size_t columns, u32 axis, size_t workers) {
    if (!levels || !rows || !columns || !workers || (axis != 1 && axis != 2)) return ERR_DIMENSION;
    if (!from || !to) return ERR_NULL;
    const size_t r1 = rows + (axis == 1), c1 = columns + (axis == 2);
    run_ranges(levels * r1, workers, [=](size_t b, size_t e) {
        for (size_t n = b; n < e; ++n) {
            const size_t k = n / r1, j = n % r1;
            for (size_t i = 0; i < c1; ++i) {
                const size_t j0 = axis == 1 ? (j ? j - 1 : 0) : j, j1 = std::min(j, rows - 1), i0 = axis == 2 ? (i ? i - 1 : 0) : i, i1 = std::min(i, columns - 1);
                const size_t a = (k * rows + j0) * columns + i0, z = (k * rows + j1) * columns + i1;
                to[n * c1 + i] = a == z ? from[a] : 0.5 * (from[a] + from[z]);
            }
        }
    });
    return OK;
}

// Hydrostatic pressure of a moist column from the top down, the perturbation apart from the base state's until each level is done.
EXPORT int32_t gpuwm_host_moist_pressure_f64(const double* qtot, const double* dry_mass, const double* base_mass, const double* base_pressure, const double* c1f,
                                             const double* c2f, const double* rdn, const double* rdnw, double* to, size_t levels, size_t columns, size_t workers) {
    if (!levels || !columns || !workers) return ERR_DIMENSION;
    if (!qtot || !dry_mass || !base_mass || !base_pressure || !c1f || !c2f || !rdn || !rdnw || !to) return ERR_NULL;
    std::atomic<bool> bad{false};
    run_ranges(columns, workers, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            const double mass = base_mass[i], mup = dry_mass[i] - mass;
            size_t at = (levels - 1) * columns + i;
            double upper = qtot[at], cq = 1.0 / (1.0 + upper), load = upper * cq;
            double pert = -0.5 * (c1f[levels] * mup + load * (c1f[levels] * mass + c2f[levels])) / rdnw[levels - 1] / cq;
            double v = to[at] = base_pressure[at] + pert;
            bool wrong = !std::isfinite(v) || v <= 0.0;
            for (size_t k = levels - 1; k-- > 0;) {
                at -= columns;
                const double q = qtot[at], qbar = 0.5 * (q + upper);
                cq = 1.0 / (1.0 + qbar); load = qbar * cq;
                pert -= (c1f[k + 1] * mup + load * (c1f[k + 1] * mass + c2f[k + 1])) / cq / rdn[k + 1];
                v = to[at] = base_pressure[at] + pert;
                wrong |= !std::isfinite(v) || v <= 0.0;
                upper = q;
            }
            if (wrong) bad = true;
        }
    });
    return bad ? ERR_NONFINITE : OK;
}

// A base geopotential as binary32, what each layer's thickness loses by that, a copy, and the least distance between half levels
// (NaN where one is not a positive number: the caller works it out again).
EXPORT int32_t gpuwm_host_geopotential(const double* from, float* stored, double* copy, float* residual, size_t levels, size_t columns, double gravity,
                                       double* least, size_t workers) {
    if (!levels || !columns || !workers || !std::isfinite(gravity) || gravity == 0.0) return ERR_DIMENSION;
    if (!from || !stored || !copy || !residual || !least) return ERR_NULL;
    std::mutex m;
    double all = std::numeric_limits<double>::infinity();
    bool unusual = false;
    run_ranges(columns, workers, [&](size_t b, size_t e) {
        double small = std::numeric_limits<double>::infinity();
        bool odd = false;
        for (size_t k = 0; k < levels; ++k) for (size_t i = b; i < e; ++i) {
            const size_t at = k * columns + i;
            const double v = from[at];
            stored[at] = (float)v;
            copy[at] = v;
            if (k + 1 == levels) continue;
            const double next = from[at + columns];
            const float d = (float)next - (float)v;
            residual[at] = (float)((next - v) - (double)d);
            if (!k) continue;
            const double gap = (0.5 * (v + next)) / gravity - (0.5 * (from[at - columns] + v)) / gravity;
            if (!std::isfinite(gap) || gap <= 0.0) odd = true;
            else if (gap < small) small = gap;
        }
        std::lock_guard<std::mutex> hold(m);
        unusual |= odd;
        all = std::min(all, small);
    });
    *least = unusual ? std::numeric_limits<double>::quiet_NaN() : all;
    return OK;
}

// RUC's soil at a cold start (WRF's ruclsminit): how much of each layer's water is liquid, how much frozen, how much a plant can reach, and the
// roughness of its land.  ArWen's own scalar form (core/ruc.py, _cold_start_columns_reference), operation for operation in binary32.
// soil_rows: BB, DRYSMC, MAXSMC, REFSMC, SATPSI of each soil kind; constants: least availability, freezing point, XLMELT, gravity, RIW.
EXPORT int32_t gpuwm_ruc_cold_start_f32(const float* temperature, const float* moisture, const int32_t* soil, const int32_t* use, const float* ice, size_t levels,
                                        size_t columns, const float* soil_rows, size_t soils, const float* roughness_rows, size_t uses, int32_t water,
                                        const float* constants, float* liquid, float* frozen, float* availability, float* roughness, size_t workers) {
    if (!levels || !columns || !soils || !uses || !workers) return ERR_DIMENSION;
    if (!temperature || !moisture || !soil || !use || !ice || !soil_rows || !roughness_rows || !constants || !liquid || !frozen || !availability || !roughness)
        return ERR_NULL;
    for (size_t i = 0; i < columns; ++i)
        if (soil[i] < 1 || (size_t)soil[i] > soils || use[i] < 1 || (size_t)use[i] > uses) return ERR_DIMENSION;
    const float least_available = constants[0], freeze = constants[1], xlmelt = constants[2], gravity = constants[3], riw = constants[4];
    run_ranges(columns, workers, [=](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            const float* row = soil_rows + 5 * (soil[i] - 1);
            const float bb = row[0], dry = row[1], most_held = row[2], reference = row[3], psis = -row[4], dqm = most_held - dry;
            roughness[i] = roughness_rows[use[i] - 1];
            const bool iced = ice[i] > 0.0f;
            if (iced || soil[i] == water) {
                for (size_t k = 0; k < levels; ++k) { frozen[k * columns + i] = iced ? 1.0f : 0.0f; liquid[k * columns + i] = iced ? 0.0f : 1.0f; }
                availability[i] = 1.0f;
                continue;
            }
            const float top = moisture[i] - dry, range = reference - dry, raw = top / range, capped = raw < 1.0f ? raw : 1.0f;
            availability[i] = capped > least_available ? capped : least_available;
            for (size_t k = 0; k < levels; ++k) {
                const size_t at = k * columns + i;
                const float t = temperature[at], w = moisture[at], ratio = t / freeze;
                if (!(g_logf(ratio) < 0.0f)) { frozen[at] = 0.0f; liquid[at] = w; continue; }
                const float below = t - freeze;
                float base = xlmelt * below;
                base = base / t; base = base / gravity; base = base / psis;
                const float power = -1.0f / bb, pores = dqm + dry;
                float held = pores * g_powf(base, power);
                held = held > 0.0f ? held : 0.0f;
                held = w < held ? w : held;
                const float rest = w - held;
                liquid[at] = held;
                frozen[at] = rest / riw;
            }
        }
    });
    return OK;
}

// SHA-256 of bytes as they come.
struct Sha256 {
    u32 h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned char part[64];
    u64 length = 0;
    void block() {
        static const u32 K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74,
            0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d,
            0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e,
            0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
            0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        auto turn = [](u32 x, int n) { return x >> n | x << (32 - n); };
        u32 w[64], v[8];
        for (int i = 0; i < 16; ++i) w[i] = (u32)part[4 * i] << 24 | (u32)part[4 * i + 1] << 16 | (u32)part[4 * i + 2] << 8 | part[4 * i + 3];
        for (int i = 16; i < 64; ++i)
            w[i] = w[i - 16] + (turn(w[i - 15], 7) ^ turn(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (turn(w[i - 2], 17) ^ turn(w[i - 2], 19) ^ w[i - 2] >> 10);
        std::memcpy(v, h, sizeof v);
        for (int i = 0; i < 64; ++i) {
            const u32 a = v[7] + (turn(v[4], 6) ^ turn(v[4], 11) ^ turn(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i];
            const u32 b = (turn(v[0], 2) ^ turn(v[0], 13) ^ turn(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            for (int j = 7; j > 0; --j) v[j] = v[j - 1];
            v[4] += a; v[0] = a + b;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    void add(unsigned char x) { part[length++ % 64] = x; if (length % 64 == 0) block(); }
    void finish(unsigned char* to) {
        const u64 bits_in = length * 8;
        add(0x80);
        while (length % 64 != 56) add(0);
        for (int i = 7; i >= 0; --i) add((unsigned char)(bits_in >> 8 * i));
        for (int i = 0; i < 32; ++i) to[i] = (unsigned char)(h[i / 4] >> (24 - 8 * (i % 4)));
    }
};

// A mask of one or two fields (ArWen's _TESTS), packed a bit a cell, the first cell lowest (as real.py's np.packbits): its SHA-256, how many
// cells it holds and the first of them.
EXPORT int32_t gpuwm_mask_digest(u32 op, const void* first, size_t first_size, const void* second, size_t second_size, uint8_t code, size_t length,
                                 unsigned char* digest, u64* count, u64* places, size_t limit) {
    auto sized = [](size_t n) { return n == 1 || n == 4 || n == 8; };
    if (op > 5 || !sized(first_size) || !sized(second_size)) return ERR_DIMENSION;
    if (!digest || !count || (limit && !places) || (length && (!first || !second))) return ERR_NULL;
    auto at = [](const void* p, size_t size, size_t i) {
        return size == 1 ? (double)((const uint8_t*)p)[i] : size == 4 ? (double)((const float*)p)[i] : ((const double*)p)[i];
    };
    Sha256 sum;
    u64 found = 0;
    unsigned char byte = 0;
    for (size_t i = 0; i < length; ++i) {
        const double a = at(first, first_size, i), b = op > 2 ? at(second, second_size, i) : 0.0;
        const bool in = op == 0 ? a != 0.0 : op == 1 ? a == code : op == 2 ? a != 0.0 && a != code : op == 3 ? a != 0.0 && b != 0.0 : op == 4 ? a != 0.0 && b == 0.0
                                                                                                                                             : a != 0.0 || b != 0.0;
        if (in) { if (found < limit) places[found] = i; ++found; byte |= (unsigned char)(1u << i % 8); }
        if (i % 8 == 7 || i + 1 == length) { sum.add(byte); byte = 0; }
    }
    sum.finish(digest);
    *count = found;
    return OK;
}

// The least different finite numbers of a mask's cells, in order: at most `limit`.
EXPORT int32_t gpuwm_flagged_distinct_f64(const double* values, const uint8_t* flag, size_t length, size_t limit, double* out, u64* count) {
    if (!count || (length && (!values || !flag)) || (limit && !out)) return ERR_NULL;
    size_t held = 0;
    for (size_t i = 0; i < length; ++i) {
        const double v = values[i];
        if (!flag[i] || !std::isfinite(v)) continue;
        double* at = std::lower_bound(out, out + held, v);
        if (at < out + held ? *at == v : held == limit) continue;
        if (held < limit) ++held;
        std::copy_backward(at, out + held - 1, out + held);
        *at = v;
    }
    *count = held;
    return OK;
}

// A mask's columns side by side (put 0), or such columns back on their cells (put 1).
EXPORT int32_t gpuwm_flagged_columns(char* field, size_t item, size_t levels, size_t columns, const uint8_t* flag, char* packed, u32 put, size_t workers) {
    if ((item != 1 && item != 2 && item != 4 && item != 8) || put > 1 || !workers) return ERR_DIMENSION;
    if (levels && columns && (!field || !flag)) return ERR_NULL;
    std::vector<size_t> at;
    for (size_t i = 0; i < columns; ++i) if (flag[i]) at.push_back(i);
    if (levels && !at.empty() && !packed) return ERR_NULL;
    run_ranges(levels, workers, [&](size_t b, size_t e) {
        for (size_t k = b; k < e; ++k) for (size_t n = 0; n < at.size(); ++n) {
            char *whole = field + (k * columns + at[n]) * item, *side = packed + (k * at.size() + n) * item;
            std::memcpy(put ? whole : side, put ? side : whole, item);
        }
    });
    return OK;
}

// a + b or a - b, of two fields or (without `b`) a field and a number.
template <class T> static int32_t sum_of(const T* a, const T* b, T number, u32 less, size_t length, T* out, size_t workers) {
    if (less > 1 || !workers) return ERR_DIMENSION;
    if (length && (!a || !out)) return ERR_NULL;
    run_ranges(length, workers, [&](size_t from, size_t to) {
        if (b && less) for (size_t i = from; i < to; ++i) out[i] = a[i] - b[i];
        else if (b) for (size_t i = from; i < to; ++i) out[i] = a[i] + b[i];
        else if (less) for (size_t i = from; i < to; ++i) out[i] = a[i] - number;
        else for (size_t i = from; i < to; ++i) out[i] = a[i] + number;
    });
    return OK;
}
EXPORT int32_t gpuwm_sum_f32(const float* a, const float* b, float number, u32 less, size_t length, float* out, size_t workers) {
    return sum_of(a, b, number, less, length, out, workers);
}
EXPORT int32_t gpuwm_sum_f64(const double* a, const double* b, double number, u32 less, size_t length, double* out, size_t workers) {
    return sum_of(a, b, number, less, length, out, workers);
}
