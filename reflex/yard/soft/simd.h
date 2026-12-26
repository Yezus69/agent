#pragma once
// Sixteen numbers at a time.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>

typedef __m512 V;
typedef __m512i I;
typedef __mmask16 M;

static inline V set1(float a) { return _mm512_set1_ps(a); }
static inline I seti(int a) { return _mm512_set1_epi32(a); }
static inline V zero() { return _mm512_setzero_ps(); }
static inline V ramp() { return _mm512_set_ps(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0); }
static inline V add(V a, V b) { return _mm512_add_ps(a, b); }
static inline V sub(V a, V b) { return _mm512_sub_ps(a, b); }
static inline V mul(V a, V b) { return _mm512_mul_ps(a, b); }
static inline V div(V a, V b) { return _mm512_div_ps(a, b); }
static inline V mad(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
static inline V nmad(V a, V b, V c) { return _mm512_fnmadd_ps(a, b, c); }
static inline V vmin(V a, V b) { return _mm512_min_ps(a, b); }
static inline V vmax(V a, V b) { return _mm512_max_ps(a, b); }
static inline V clamp01(V a) { return vmin(vmax(a, zero()), set1(1)); }
static inline V vabs(V a) { return _mm512_abs_ps(a); }
static inline V vsqrt(V a) { return _mm512_sqrt_ps(a); }
static inline V rsqrt(V a) { // good to about 1 in 16,000, which a picture never shows
	return _mm512_rsqrt14_ps(a);
}
static inline V rcp(V a) { return _mm512_rcp14_ps(a); }
static inline V vfloor(V a) { return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
static inline V lerp(V a, V b, V t) { return mad(sub(b, a), t, a); }
static inline M lt(V a, V b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
static inline M le(V a, V b) { return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ); }
static inline M gt(V a, V b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
static inline M ge(V a, V b) { return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ); }
static inline V pick(M m, V yes, V no) { return _mm512_mask_blend_ps(m, no, yes); }
static inline M first(int n) { return n >= 16 ? (M)0xFFFF : (M)((1u << n) - 1); }

static inline V vlog2(V a) { // error below 0.0002: log2(m) = 2 / ln 2 * atanh((m - 1) / (m + 1))
	V e = _mm512_getexp_ps(a), m = _mm512_getmant_ps(a, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
	V t = div(sub(m, set1(1)), add(m, set1(1))), t2 = mul(t, t);
	V s = mad(mad(mad(set1(0.4121985f), t2, set1(0.5770780f)), t2, set1(0.9617967f)), t2, set1(2.8853900f));
	return mad(s, t, e);
}

static inline V vexp2(V a) { // error below 1 in 100,000
	a = vmin(vmax(a, set1(-126)), set1(127));
	V i = _mm512_roundscale_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), f = sub(a, i);
	V p = mad(mad(mad(mad(mad(set1(0.00133336f), f, set1(0.00961813f)), f, set1(0.05550411f)), f, set1(0.24022651f)), f, set1(0.69314718f)), f, set1(1));
	return _mm512_scalef_ps(p, i);
}

static inline V vexp(V a) { return vexp2(mul(a, set1(1.44269504f))); }
static inline V vpow(V a, V b) { return vexp2(mul(vlog2(vmax(a, set1(1e-20f))), b)); }
