// binary64 in 64-bit integers: + - * / and conversions rounded to nearest even, as the CUDA and C ones.  Subnormal results become 0.
struct cc_f64;
static inline ulong cc_pack64(ulong s, int e, ulong m) {          // m: leading bit at 63, lowest bit sticky
    ulong q = m >> 11, r = m & 0x7fful; if (r > 0x400ul || (r == 0x400ul && (q & 1ul))) q++;
    if (q >> 53) { q >>= 1; e++; }
    if (e >= 2047) return s | 0x7ff0000000000000ul; if (e <= 0) return s;
    return s | ((ulong)e << 52) | (q & 0xffffffffffffful);
}
static inline bool cc_nan64(ulong a) { return (a & 0x7ffffffffffffffful) > 0x7ff0000000000000ul; }
static inline ulong cc_add64(ulong a, ulong b) {
    if ((a & 0x7ffffffffffffffful) < (b & 0x7ffffffffffffffful)) { ulong t = a; a = b; b = t; }
    ulong s = a & 0x8000000000000000ul; int ea = (int)(a >> 52) & 0x7ff, eb = (int)(b >> 52) & 0x7ff; bool sub = ((a ^ b) >> 63) != 0ul;
    if (ea == 2047) return (cc_nan64(a) || (sub && eb == 2047)) ? 0x7ff8000000000000ul : a;
    if (eb == 0) return ea == 0 ? ((a & b) & 0x8000000000000000ul) : a;
    ulong x = ((a & 0xffffffffffffful) | 0x10000000000000ul) << 10, y = ((b & 0xffffffffffffful) | 0x10000000000000ul) << 10; int d = ea - eb;
    if (d > 0) y = d > 62 ? 1ul : (y >> d) | ((y & ((1ul << d) - 1ul)) != 0ul ? 1ul : 0ul);
    ulong m = sub ? x - y : x + y; if (m == 0ul) return 0ul;
    int z = (int)metal::clz(m); return cc_pack64(s, ea + 1 - z, m << z);
}
static inline ulong cc_mul64(ulong a, ulong b) {
    ulong s = (a ^ b) & 0x8000000000000000ul; int ea = (int)(a >> 52) & 0x7ff, eb = (int)(b >> 52) & 0x7ff;
    if (ea == 2047 || eb == 2047) return (cc_nan64(a) || cc_nan64(b) || ea == 0 || eb == 0) ? 0x7ff8000000000000ul : (s | 0x7ff0000000000000ul);
    if (ea == 0 || eb == 0) return s;
    ulong x = ((a & 0xffffffffffffful) | 0x10000000000000ul) << 11, y = ((b & 0xffffffffffffful) | 0x10000000000000ul) << 11;
    ulong h = metal::mulhi(x, y), l = x * y; int e = ea + eb - 1022; if (!(h >> 63)) { h = (h << 1) | (l >> 63); l <<= 1; e--; }
    return cc_pack64(s, e, h | (l != 0ul ? 1ul : 0ul));
}
// a b + c rounded once: the whole 106-bit product and c in 128 bits, one bit of room for a carry, what falls off the end kept as a sticky bit
static inline ulong cc_fma64(ulong a, ulong b, ulong c) {
    int ea = (int)(a >> 52) & 0x7ff, eb = (int)(b >> 52) & 0x7ff, ec = (int)(c >> 52) & 0x7ff;
    if (ea == 2047 || eb == 2047 || ec == 2047 || ea == 0 || eb == 0) return cc_add64(cc_mul64(a, b), c);
    ulong s = (a ^ b) & 0x8000000000000000ul, t = c & 0x8000000000000000ul;
    ulong x = ((a & 0xffffffffffffful) | 0x10000000000000ul) << 11, y = ((b & 0xffffffffffffful) | 0x10000000000000ul) << 11;
    ulong h = metal::mulhi(x, y), l = x * y; int e = ea + eb - 1022; if (!(h >> 63)) { h = (h << 1) | (l >> 63); l <<= 1; e--; }
    if (ec == 0) return cc_pack64(s, e, h | (l != 0ul ? 1ul : 0ul));
    ulong p = ((c & 0xffffffffffffful) | 0x10000000000000ul) << 11, q = 0ul;
    l = (l >> 1) | (h << 63); h >>= 1; q = p << 63; p >>= 1;                            // (both have zeros at the end: nothing is lost)
    if (ec > e || (ec == e && (p > h || (p == h && q > l)))) { ulong v = h; h = p; p = v; v = l; l = q; q = v; v = s; s = t; t = v; int w = e; e = ec; ec = w; }
    int d = e - ec;
    if (d > 126) { p = 0ul; q = 1ul; }
    else if (d >= 64) { ulong o = q | (d > 64 ? p << (128 - d) : 0ul); q = (d > 64 ? p >> (d - 64) : p) | (o != 0ul ? 1ul : 0ul); p = 0ul; }
    else if (d > 0) { ulong o = q << (64 - d); q = (q >> d) | (p << (64 - d)) | (o != 0ul ? 1ul : 0ul); p >>= d; }
    if (s == t) { ulong v = l + q; h += p + (v < l ? 1ul : 0ul); l = v; } else { ulong v = l - q; h -= p + (l < q ? 1ul : 0ul); l = v; }
    if (h == 0ul) { if (l == 0ul) return 0ul; h = l; l = 0ul; e -= 64; }
    int z = (int)metal::clz(h); if (z > 0) { h = (h << z) | (l >> (64 - z)); l <<= z; }
    return cc_pack64(s, e + 1 - z, h | (l != 0ul ? 1ul : 0ul));
}
static inline ulong cc_div64(ulong a, ulong b) {
    ulong s = (a ^ b) & 0x8000000000000000ul; int ea = (int)(a >> 52) & 0x7ff, eb = (int)(b >> 52) & 0x7ff;
    if (cc_nan64(a) || cc_nan64(b) || (ea == 2047 && eb == 2047) || (ea == 0 && eb == 0)) return 0x7ff8000000000000ul;
    if (ea == 2047 || eb == 0) return s | 0x7ff0000000000000ul; if (eb == 2047 || ea == 0) return s;
    ulong r = (a & 0xffffffffffffful) | 0x10000000000000ul, d = (b & 0xffffffffffffful) | 0x10000000000000ul, q = 0ul; int e = ea - eb + 1023;
    if (r < d) { r <<= 1; e--; }
    for (int n = 0; n < 64; ++n) { q <<= 1; if (r >= d) { r -= d; q |= 1ul; } r <<= 1; }
    return cc_pack64(s, e, q | (r != 0ul ? 1ul : 0ul));
}
static inline ulong cc_itod64(long v) { if (v == 0) return 0ul; ulong s = v < 0 ? 0x8000000000000000ul : 0ul, m = v < 0 ? (ulong)(-v) : (ulong)v; int z = (int)metal::clz(m); return cc_pack64(s, 1086 - z, m << z); }
static inline ulong cc_ftod64(float f) {                          // subnormal floats too
    uint u = as_type<uint>(f); if (((u >> 23) & 255u) == 0u && (u & 0x7fffffu)) { ulong m = u & 0x7fffffu; int z = (int)metal::clz(m); return cc_pack64((ulong)(u >> 31) << 63, 937 - z, m << z); }
    return cc_widen(f);
}
// to a whole number, towards zero, as the CUDA cast: too large ends at the largest, NaN is 0
static inline ulong cc_whole64(ulong a) { int e = (int)(a >> 52) & 0x7ff; if (e < 1023 || cc_nan64(a)) return 0ul; ulong m = (a & 0xffffffffffffful) | 0x10000000000000ul; return e > 1086 ? 0xfffffffffffffffful : e >= 1075 ? m << (e - 1075) : m >> (1075 - e); }
static inline long cc_long64(ulong a) { ulong m = cc_whole64(a); return (a >> 63) ? (m >= 0x8000000000000000ul ? (long)0x8000000000000000ul : -(long)m) : (m > 0x7ffffffffffffffful ? 0x7fffffffffffffffl : (long)m); }
static inline int cc_int64(ulong a) { long v = cc_long64(a); return v > 0x7fffffffl ? 0x7fffffff : v < -0x7fffffffl - 1l ? (int)0x80000000u : (int)v; }
static inline uint cc_uint64(ulong a) { ulong m = cc_whole64(a); return (a >> 63) ? 0u : m > 0xfffffffful ? 0xffffffffu : (uint)m; }
struct cc_f64 {
    ulong b;
    cc_f64() = default; cc_f64(const thread cc_f64& o) thread = default; cc_f64(const constant cc_f64& o) : b(o.b) {} cc_f64(const device cc_f64& o) : b(o.b) {} cc_f64(const threadgroup cc_f64& o) : b(o.b) {}
    constexpr explicit cc_f64(ulong x, bool) : b(x) {}
    cc_f64(float f) : b(cc_ftod64(f)) {} cc_f64(int i) : b(cc_itod64((long)i)) {} cc_f64(long i) : b(cc_itod64(i)) {} cc_f64(uint i) : b(cc_itod64((long)i)) {}
    operator float() const thread { return cc_narrow(b); } operator float() const device { return cc_narrow(b); } operator float() const constant { return cc_narrow(b); }
    operator float() const threadgroup { return cc_narrow(b); }
#define CC_I(S) explicit operator int() const S { return cc_int64(b); } explicit operator uint() const S { return cc_uint64(b); } explicit operator long() const S { return cc_long64(b); }
    CC_I(thread) CC_I(device) CC_I(constant) CC_I(threadgroup)
};
static inline cc_f64 cc_bits64(ulong b) { return cc_f64(b, true); }
#define CC_D1(op, f) static inline cc_f64 operator op(cc_f64 x, cc_f64 y) { return cc_bits64(f(x.b, y.b)); } \
    static inline cc_f64 operator op(cc_f64 x, float y) { return x op cc_f64(y); } static inline cc_f64 operator op(float x, cc_f64 y) { return cc_f64(x) op y; } \
    static inline cc_f64 operator op(cc_f64 x, int y) { return x op cc_f64(y); } static inline cc_f64 operator op(int x, cc_f64 y) { return cc_f64(x) op y; }
static inline ulong cc_sub64(ulong a, ulong b) { return cc_add64(a, b ^ 0x8000000000000000ul); }
CC_D1(+, cc_add64) CC_D1(-, cc_sub64) CC_D1(*, cc_mul64) CC_D1(/, cc_div64)
static inline cc_f64 operator-(cc_f64 x) { return cc_bits64(x.b ^ 0x8000000000000000ul); }
static inline long cc_key64(ulong a) { long m = (long)(a & 0x7ffffffffffffffful); return (a >> 63) ? -m : m; }
#define CC_D2(op) static inline bool operator op(cc_f64 x, cc_f64 y) { return !cc_nan64(x.b) && !cc_nan64(y.b) && cc_key64(x.b) op cc_key64(y.b); } \
    static inline bool operator op(cc_f64 x, float y) { return x op cc_f64(y); } static inline bool operator op(float x, cc_f64 y) { return cc_f64(x) op y; }
CC_D2(<) CC_D2(>) CC_D2(<=) CC_D2(>=) CC_D2(==)
static inline cc_f64 __fma_rn(cc_f64 a, cc_f64 b, cc_f64 c) { return cc_bits64(cc_fma64(a.b, b.b, c.b)); }
static inline cc_f64 cc_dadd(cc_f64 a, cc_f64 b) { return a + b; }
static inline cc_f64 cc_dsub(cc_f64 a, cc_f64 b) { return a - b; }
static inline cc_f64 cc_dmul(cc_f64 a, cc_f64 b) { return a * b; }
static inline cc_f64 cc_ddiv(cc_f64 a, cc_f64 b) { return a / b; }
