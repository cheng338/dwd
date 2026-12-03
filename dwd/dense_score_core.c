/* Ordered dense expanded-score arithmetic.
 *
 * Finite fsum reduction adapted from CPython 3.12.12 Modules/mathmodule.c,
 * Copyright Python Software Foundation and contributors. Distributed under
 * the PSF License Version 2 and accompanying licenses: CPYTHON-LICENSE.txt.
 * https://github.com/python/cpython/blob/v3.12.12/Modules/mathmodule.c
 *
 * Products reproduce dwd._compensated_residual._products expression order:
 * frexp mantissas, Dekker high/low terms, ldexp high and low separately.
 * Every row then feeds all high terms, followed by all low terms, to fsum.
 * No reassociation, FMA, widened accumulator, altered bound or coefficient.
 */
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define DWD_SCORE_X86_64 1
#else
#define DWD_SCORE_X86_64 0
#endif

#pragma STDC FP_CONTRACT OFF

enum { OK = 0, ARGUMENT = 1, ARITHMETIC_MODE = 2, NONFINITE = 3,
       MEMORY = 4, PARTIAL_CAPACITY = 5, SUM_OVERFLOW = 6 };

/* Binary64 normal operands can be normalized/scaled by changing only their
 * exponent field. These operations are exact and retain the same rounding
 * points as frexp/ldexp. Zero, subnormal and exceptional results use libc. */
static double exact_frexp(double x, int *exponent)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    int e = (int)((bits >> 52) & 0x7ffu);
    if (e > 0 && e < 2047) {
        *exponent = e - 1022;
        bits = (bits & UINT64_C(0x800fffffffffffff)) | UINT64_C(0x3fe0000000000000);
        memcpy(&x, &bits, sizeof x);
        return x;
    }
    return frexp(x, exponent);
}

static double exact_ldexp(double x, int exponent)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    int e = (int)((bits >> 52) & 0x7ffu);
    int adjusted = e + exponent;
    if (e > 0 && e < 2047 && adjusted > 0 && adjusted < 2047) {
        bits = (bits & UINT64_C(0x800fffffffffffff)) | ((uint64_t)adjusted << 52);
        memcpy(&x, &bits, sizeof x);
        return x;
    }
    return ldexp(x, exponent);
}

static int supported_arithmetic(void)
{
#if !DWD_SCORE_X86_64
    return 0;
#else
    if (sizeof(double) != sizeof(uint64_t) || FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024)
        return 0;
    /* SSE round-to-nearest, gradual underflow, denormals accepted. */
    if ((_mm_getcsr() & (0x6000u | 0x8000u | 0x0040u)) != 0)
        return 0;
    volatile double one = 1.0, half_ulp = 0x1p-53, tiny = DBL_MIN;
    double half = tiny * 0.5;
    return one + half_ulp == one && -one - half_ulp == -one
        && one + 3.0 * half_ulp == one + 4.0 * half_ulp
        && half != 0.0 && half * 2.0 == tiny;
#endif
}

/* Same finite term ingestion and final half-even correction as math.fsum.
 * A deliberately bounded partial list fails back to Python if exhausted.
 * It never truncates a partial or changes the answer to satisfy a budget.
 */
/* The short-partial optimization is qualified on Windows x86-64 Clang.
 * Other builds retain the ordered reducer used in the cross-platform trials. */
#if defined(_WIN32) && DWD_SCORE_X86_64 && defined(__clang__) && !defined(_MSC_VER)
#define DWD_WINDOWS_ORDERED 1
#else
#define DWD_WINDOWS_ORDERED 0
#endif

#if DWD_WINDOWS_ORDERED
#include <cpuid.h>
static int can_use_ordered_avx2(void)
{
    unsigned a,b,c,d,xlo,xhi;
    if (!__get_cpuid(1,&a,&b,&c,&d) || (c & (3u<<27)) != (3u<<27)) return 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((xlo & 6u)!=6u || !__get_cpuid_count(7,0,&a,&b,&c,&d)) return 0;
    return (b & (1u<<5)) != 0 && (_mm_getcsr() & 0x1f80u) == 0x1f80u;
}
#define SCORE_INLINE static inline __attribute__((always_inline))
SCORE_INLINE int ordered_sum_impl(int gap_enabled, const double *terms, size_t count, double *out)
#else
static int finite_fsum(const double *terms, size_t count, double *out)
#endif
{
    double p[64], hi = 0.0, lo = 0.0, x, y, t, yr;
    size_t n = 0;
    for (size_t k = 0; k < count; ++k) {
        x = terms[k];
        if (!isfinite(x)) return NONFINITE;
        size_t i = 0;
#if DWD_WINDOWS_ORDERED
        /* A normal partial at least 55 exponent bits below the incoming
         * normal term leaves (x,y) unchanged after Fast2Sum in nearest-even
         * mode, including at an exact power of two. Skip only if the
         * inexact flag from the discarded addition is already set/masked. */
        if (gap_enabled) {
            uint64_t ux; memcpy(&ux, &x, sizeof ux);
            unsigned ex = (unsigned)(ux >> 52) & 2047u;
            while (i < n) {
                uint64_t uy; memcpy(&uy, p+i, sizeof uy);
                unsigned ey = (unsigned)(uy >> 52) & 2047u;
                if (!ey || ex < ey + 55u) break;
                ++i;
            }
        }
        for (size_t j = i; j < n; ++j) {
#else
        for (size_t j = 0; j < n; ++j) {
#endif
            y = p[j];
            if (fabs(x) < fabs(y)) { t = x; x = y; y = t; }
            hi = x + y;
            yr = hi - x;
            lo = y - yr;
            if (lo != 0.0) p[i++] = lo;
            x = hi;
        }
        n = i;
        if (x != 0.0) {
            if (!isfinite(x)) return SUM_OVERFLOW;
            if (n == 64) return PARTIAL_CAPACITY;
            p[n++] = x;
        }
    }
    hi = 0.0;
    if (n > 0) {
        hi = p[--n];
        while (n > 0) {
            x = hi;
            y = p[--n];
            hi = x + y;
            yr = hi - x;
            lo = y - yr;
            if (lo != 0.0) break;
        }
        if (n > 0 && ((lo < 0.0 && p[n-1] < 0.0) ||
                      (lo > 0.0 && p[n-1] > 0.0))) {
            y = lo * 2.0;
            x = hi + y;
            yr = x - hi;
            if (y == yr) hi = x;
        }
    }
    if (!isfinite(hi)) return SUM_OVERFLOW;
    *out = hi;
    return OK;
}

#if DWD_WINDOWS_ORDERED
static int finite_fsum(const double *terms, size_t count, double *out)
{ return ordered_sum_impl(0, terms, count, out); }

__attribute__((target("avx2")))
static int finite_fsum_accelerated(const double *terms, size_t count, double *out)
{
    return ordered_sum_impl(1 && (_mm_getcsr() & 0x1020u) == 0x1020u, terms, count, out);
}
static int ordered_sum(int enabled, const double *terms, size_t count, double *out)
{
    if (enabled) return finite_fsum_accelerated(terms,count,out);
    return finite_fsum(terms,count,out);
}

#define DWD_ORDERED_PLAN(moderate) int ordered_fast = moderate && can_use_ordered_avx2();
#define DWD_ORDERED_SUM(terms, count, out) ordered_sum(ordered_fast, terms, count, out)
#else
#define DWD_ORDERED_PLAN(moderate)
#define DWD_ORDERED_SUM(terms, count, out) finite_fsum(terms, count, out)
#endif

/* In this band a single positive, representable power of two can restore
 * both product terms exactly. Check actual supplied split arrays, including
 * those from direct calls to the native entry. Other inputs use the scalar
 * scaling code below. The magnitude checks inspect binary64 storage only. */
static uint64_t score_bits(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

static int moderate_split(double x)
{
    /* Zero wraps on subtraction. Both unsigned bounds also admit every
     * magnitude in the allowed exponent interval, without an FP zero test. */
    uint64_t magnitude = score_bits(x) & UINT64_C(0x7fffffffffffffff);
    const uint64_t lower = UINT64_C(895) << 52;
    const uint64_t upper = UINT64_C(1151) << 52;
    return ((magnitude - 1) >= (lower - 1)) & (magnitude < upper);
}

static int moderate_coefficients(size_t width, const double *alpha,
    const double *bm, const int32_t *be, const double *bh, const double *bl)
{
    unsigned refused = 0;
    for (size_t j = 0; j < width; ++j) {
        unsigned alpha_e = (unsigned)((score_bits(alpha[j]) >> 52) & 2047u);
        refused |= (alpha_e == 2047u) | (((unsigned)be[j] + 400u) > 800u)
                | !moderate_split(bm[j]) | !moderate_split(bh[j]) | !moderate_split(bl[j]);
    }
    return !refused;
}

/* Tag signed zeros and coordinates requiring the historical scalar operations.
 * A normal input is normalized to a multiple of 2^-53. Validated split
 * components are multiples of 2^-180. Each nonzero term is therefore on
 * the 2^-233 lattice with magnitude < 2^132. After multiplying by
 * 2^(ae+be), [-789,892] gives only normal finite terms or signed zero. */
static unsigned feature_class(uint64_t raw, int be)
{
    unsigned e = (unsigned)((raw >> 52) & 2047u);
    unsigned zero = (raw << 1) == 0;
    int combined = (int)e - 1022 + be;
    unsigned exceptional = ((e-1u) >= 2046u) | ((unsigned)(combined+789) > 1681u);
    return zero | (((!zero) & exceptional) << 1) | ((e == 2047u) << 2);
}

static int zero_row_terms(const double *row, size_t width, const double *bm,
    const int32_t *be, const double *bh, const double *bl, double *terms)
{
    /* frexp(±0) returns the same signed zero with exponent zero. */
    for (size_t j = 0; j < width; ++j) {
        uint64_t raw = score_bits(row[j]);
        int e = (int)((raw >> 52) & 2047u);
        uint64_t mantissa = (raw & UINT64_C(0x800fffffffffffff)) | UINT64_C(0x3fe0000000000000);
        uint64_t power = (uint64_t)(e + be[j] + 1) << 52;
        if (e == 0) {
            mantissa = raw;
            power = (uint64_t)(1023 + be[j]) << 52;
        }
        double am, scale;
        memcpy(&am, &mantissa, sizeof am);
        memcpy(&scale, &power, sizeof scale);
        double ca = 134217729.0 * am;
        double ah = ca - (ca - am);
        double al = am - ah;
        double high = am * bm[j];
        double low = ((ah * bh[j] - high) + ah * bl[j] + al * bh[j]) + al * bl[j];
        terms[j] = high * scale;
        terms[width+j] = low * scale;
    }
    return 1;
}

static int mixed_row_terms(const double *row, size_t width, const double *bm,
    const int32_t *be, const double *bh, const double *bl, double *terms)
{
    /* frexp(±0) returns the same signed zero with exponent zero. */
    for (size_t j = 0; j < width; ++j) {
        uint64_t raw = score_bits(row[j]);
        if (feature_class(raw, be[j]) & 2u) {
            double a = row[j];
            if (!isfinite(a)) return -NONFINITE;
            int ae;
            double am = exact_frexp(a, &ae);
            double ca = 134217729.0 * am;
            double ah = ca - (ca - am);
            double al = am - ah;
            double high = am * bm[j];
            double low = ((ah * bh[j] - high) + ah * bl[j] + al * bh[j]) + al * bl[j];
            int exponent = ae + be[j];
            high = exact_ldexp(high, exponent);
            low = exact_ldexp(low, exponent);
            if (!isfinite(high) || !isfinite(low)) return -NONFINITE;
            terms[j] = high;
            terms[width + j] = low;
            continue;
        }
        int e = (int)((raw >> 52) & 2047u);
        uint64_t mantissa = (raw & UINT64_C(0x800fffffffffffff)) | UINT64_C(0x3fe0000000000000);
        uint64_t power = (uint64_t)(e + be[j] + 1) << 52;
        if (e == 0) {
            mantissa = raw;
            power = (uint64_t)(1023 + be[j]) << 52;
        }
        double am, scale;
        memcpy(&am, &mantissa, sizeof am);
        memcpy(&scale, &power, sizeof scale);
        double ca = 134217729.0 * am;
        double ah = ca - (ca - am);
        double al = am - ah;
        double high = am * bm[j];
        double low = ((ah * bh[j] - high) + ah * bl[j] + al * bh[j]) + al * bl[j];
        terms[j] = high * scale;
        terms[width+j] = low * scale;
    }
    return 1;
}

static int moderate_row_terms(const double *row, size_t width, const double *bm,
    const int32_t *be, const double *bh, const double *bl, double *terms)
{
    unsigned classification = 0;
    for (size_t j = 0; j < width; ++j)
        classification |= feature_class(score_bits(row[j]), be[j]);
    if (classification & 4u) return 0;  /* Preserve historical signaling-NaN and exception ordering. */
    if (classification & 2u)
        return mixed_row_terms(row, width, bm, be, bh, bl, terms);
    if (classification & 1u)
        return zero_row_terms(row, width, bm, be, bh, bl, terms);
    for (size_t j = 0; j < width; ++j) {
        uint64_t raw = score_bits(row[j]);
        int e = (int)((raw >> 52) & 2047u);
        uint64_t mantissa = (raw & UINT64_C(0x800fffffffffffff)) | UINT64_C(0x3fe0000000000000);
        uint64_t power = (uint64_t)(e + be[j] + 1) << 52;
        double am, scale;
        memcpy(&am, &mantissa, sizeof am);
        memcpy(&scale, &power, sizeof scale);
        double ca = 134217729.0 * am;
        double ah = ca - (ca - am);
        double al = am - ah;
        double high = am * bm[j];
        double low = ((ah * bh[j] - high) + ah * bl[j] + al * bh[j]) + al * bl[j];
        terms[j] = high * scale;
        terms[width+j] = low * scale;
    }
    return 1;
}

/* Caller supplies validated C-contiguous, aligned arrays with private output.
 * On any nonzero status the output is discarded and Python handles the call.
 * No Python API, global state, thread creation, BLAS, or rounding-mode writes.
 */
int dwd_expanded_score_rows(const double *rows, size_t count, size_t width,
    const double *alpha, const double *bm, const int32_t *be,
    const double *bh, const double *bl, double *output)
{
    if (!rows || !alpha || !bm || !be || !bh || !bl || !output ||
        count < 1 || count > 8 || width < 1 || width > ((size_t)1 << 20))
        return ARGUMENT;
    if (!supported_arithmetic()) return ARITHMETIC_MODE;
    int moderate = width >= 2731 && width <= 4096
                   && moderate_coefficients(width, alpha, bm, be, bh, bl);
    DWD_ORDERED_PLAN(moderate)
    if (!moderate) {
        for (size_t j = 0; j < width; ++j) {
            if (!isfinite(alpha[j]) || !isfinite(bm[j]) ||
                !isfinite(bh[j]) || !isfinite(bl[j]) || be[j] < -1073 || be[j] > 1024)
                return NONFINITE;
        }
    }
    double *terms = (double *)malloc(2 * width * sizeof(double));
    if (!terms) return MEMORY;
    int status = OK;
    for (size_t i = 0; i < count; ++i) {
        int route = moderate ? moderate_row_terms(rows + i * width, width, bm, be, bh, bl, terms) : 0;
        if (route < 0) { status = -route; goto done; }
        if (!route) {
            for (size_t j = 0; j < width; ++j) {
                double a = rows[i * width + j];
                if (!isfinite(a)) { status = NONFINITE; goto done; }
                int ae;
                double am = exact_frexp(a, &ae);
                double ca = 134217729.0 * am;
                double ah = ca - (ca - am);
                double al = am - ah;
                double high = am * bm[j];
                double low = ((ah * bh[j] - high) + ah * bl[j] + al * bh[j]) + al * bl[j];
                int exponent = ae + be[j];
                high = exact_ldexp(high, exponent);
                low = exact_ldexp(low, exponent);
                if (!isfinite(high) || !isfinite(low)) { status = NONFINITE; goto done; }
                terms[j] = high;
                terms[width + j] = low;
            }
        }
        status = DWD_ORDERED_SUM(terms, 2 * width, &output[i]);
        if (status != OK) goto done;
    }
done:
    free(terms);
    return status;
}

/* Joint affine order: all high terms, all low terms, then the intercept.
 * This separate entry leaves the existing dense score operation unchanged.
 */
int dwd_expanded_affine_score_rows(const double *rows, size_t count, size_t width,
    const double *alpha, const double *bm, const int32_t *be,
    const double *bh, const double *bl, double *output, double b)
{
    if (!rows || !alpha || !bm || !be || !bh || !bl || !output ||
        count < 1 || count > 8 || width < 1 || width > ((size_t)1 << 20))
        return ARGUMENT;
    if (!supported_arithmetic()) return ARITHMETIC_MODE;
    if (!isfinite(b)) return NONFINITE;
    int moderate = width >= 2731 && width <= 4096
                   && moderate_coefficients(width, alpha, bm, be, bh, bl);
    DWD_ORDERED_PLAN(moderate)
    if (!moderate) {
        for (size_t j = 0; j < width; ++j) {
            if (!isfinite(alpha[j]) || !isfinite(bm[j]) ||
                !isfinite(bh[j]) || !isfinite(bl[j]) || be[j] < -1073 || be[j] > 1024)
                return NONFINITE;
        }
    }
    double *terms = (double *)malloc((2 * width + 1) * sizeof(double));
    if (!terms) return MEMORY;
    int status = OK;
    for (size_t i = 0; i < count; ++i) {
        int route = moderate ? moderate_row_terms(rows + i * width, width, bm, be, bh, bl, terms) : 0;
        if (route < 0) { status = -route; goto done; }
        if (!route) {
            for (size_t j = 0; j < width; ++j) {
                double a = rows[i * width + j];
                if (!isfinite(a)) { status = NONFINITE; goto done; }
                int ae;
                double am = exact_frexp(a, &ae);
                double ca = 134217729.0 * am;
                double ah = ca - (ca - am);
                double al = am - ah;
                double high = am * bm[j];
                double low = ((ah * bh[j] - high) + ah * bl[j] + al * bh[j]) + al * bl[j];
                int exponent = ae + be[j];
                high = exact_ldexp(high, exponent);
                low = exact_ldexp(low, exponent);
                if (!isfinite(high) || !isfinite(low)) { status = NONFINITE; goto done; }
                terms[j] = high;
                terms[width + j] = low;
            }
        }
        terms[2 * width] = b;
        status = DWD_ORDERED_SUM(terms, 2 * width + 1, &output[i]);
        if (status != OK) goto done;
    }
done:
    free(terms);
    return status;
}
