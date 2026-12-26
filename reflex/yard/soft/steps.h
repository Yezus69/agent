#pragma once
// What a step of a shader does, sixteen dots at a time. code.cpp makes lists of steps, made.cpp turns them into machine code.
#include "code.h"
#include "simd.h"

static inline V sine(V a) {
	V t = mul(a, set1(0.15915494309f));
	t = sub(t, _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); // turns, -1/2 to 1/2
	V q = vabs(t);
	q = pick(gt(q, set1(0.25f)), sub(set1(0.5f), q), q);
	V x = mul(q, set1(6.28318530718f)), x2 = mul(x, x);
	V s = mul(x, mad(x2, mad(x2, mad(x2, mad(x2, set1(2.6083159e-6f), set1(-1.981069e-4f)), set1(8.3330255e-3f)), set1(-0.16666657f)), set1(1)));
	return _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_castps_si512(s), _mm512_castps_si512(t), seti(0x80000000), 0x78)); // the sign of t
}

static inline V arc(V y, V x) {
	V ax = vabs(x), ay = vabs(y);
	V a = div(vmin(ax, ay), vmax(vmax(ax, ay), set1(1e-30f))), s = mul(a, a);
	V r = mad(mad(mad(mad(mad(set1(-0.0117192f), s, set1(0.0529893f)), s, set1(-0.1321025f)), s, set1(0.1973595f)), s, set1(-0.3332205f)), s, set1(0.9999979f));
	r = mul(r, a);
	r = pick(gt(ay, ax), sub(set1(1.57079637f), r), r);
	r = pick(lt(x, zero()), sub(set1(3.14159274f), r), r);
	return _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_castps_si512(r), _mm512_castps_si512(y), seti(0x80000000), 0xD8));
}

static inline V mask(M m) { return _mm512_castsi512_ps(_mm512_movm_epi32(m)); }
static inline I whole(V a) { return _mm512_castps_si512(a); }
static inline V bits(I a) { return _mm512_castsi512_ps(a); }

static inline I divide(I a, I b, bool sign, bool rest) {
	alignas(64) int32_t x[16], y[16];
	_mm512_store_si512(x, a);
	_mm512_store_si512(y, b);
	for (int i = 0; i < 16; i++) {
		if (y[i] == 0 || (sign && y[i] == -1)) {
			x[i] = rest ? 0 : -x[i];
		} else if (sign) {
			x[i] = rest ? x[i] % y[i] : x[i] / y[i];
		} else {
			x[i] = rest ? (uint32_t)x[i] % (uint32_t)y[i] : (uint32_t)x[i] / (uint32_t)y[i];
		}
	}
	return _mm512_load_si512(x);
}

// every step, how many numbers go in, and what it does with them: a, b and c
#define STEPS(X) \
	X(ADD, 2, add(a, b)) \
	X(SUB, 2, sub(a, b)) \
	X(MUL, 2, mul(a, b)) \
	X(DIV, 2, div(a, b)) \
	X(MAD, 3, mad(a, b, c)) \
	X(NMAD, 3, nmad(a, b, c)) \
	X(LEAST, 2, vmin(a, b)) \
	X(MOST, 2, vmax(a, b)) \
	X(ABS, 1, vabs(a)) \
	X(FLOOR, 1, vfloor(a)) \
	X(CEIL, 1, _mm512_roundscale_ps(a, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC)) \
	X(ROUND, 1, _mm512_roundscale_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)) \
	X(TRUNC, 1, _mm512_roundscale_ps(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)) \
	X(SQRT, 1, vsqrt(vmax(a, zero()))) \
	X(RSQRT, 1, rsqrt(vmax(a, set1(1e-30f)))) \
	X(EXP2, 1, vexp2(a)) \
	X(LOG2, 1, vlog2(vmax(a, set1(1e-30f)))) \
	X(POW, 2, _mm512_maskz_mov_ps(gt(a, zero()), vexp2(mul(vlog2(vmax(a, set1(1e-30f))), b)))) \
	X(SIN, 1, sine(a)) \
	X(COS, 1, sine(add(a, set1(1.57079637f)))) \
	X(ATAN2, 2, arc(a, b)) \
	X(LT, 2, mask(lt(a, b))) \
	X(LE, 2, mask(le(a, b))) \
	X(EQ, 2, mask(_mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ))) \
	X(ILT, 2, mask(_mm512_cmplt_epi32_mask(whole(a), whole(b)))) \
	X(ULT, 2, mask(_mm512_cmplt_epu32_mask(whole(a), whole(b)))) \
	X(IEQ, 2, mask(_mm512_cmpeq_epi32_mask(whole(a), whole(b)))) \
	X(AND, 2, bits(_mm512_and_si512(whole(a), whole(b)))) \
	X(OR, 2, bits(_mm512_or_si512(whole(a), whole(b)))) \
	X(XOR, 2, bits(_mm512_xor_si512(whole(a), whole(b)))) \
	X(IADD, 2, bits(_mm512_add_epi32(whole(a), whole(b)))) \
	X(ISUB, 2, bits(_mm512_sub_epi32(whole(a), whole(b)))) \
	X(IMUL, 2, bits(_mm512_mullo_epi32(whole(a), whole(b)))) \
	X(IDIV, 2, bits(divide(whole(a), whole(b), true, false))) \
	X(UDIV, 2, bits(divide(whole(a), whole(b), false, false))) \
	X(IMOD, 2, bits(divide(whole(a), whole(b), true, true))) \
	X(UMOD, 2, bits(divide(whole(a), whole(b), false, true))) \
	X(SHL, 2, bits(_mm512_sllv_epi32(whole(a), whole(b)))) \
	X(SHR, 2, bits(_mm512_srlv_epi32(whole(a), whole(b)))) \
	X(SAR, 2, bits(_mm512_srav_epi32(whole(a), whole(b)))) \
	X(ITOF, 1, _mm512_cvtepi32_ps(whole(a))) \
	X(UTOF, 1, _mm512_cvtepu32_ps(whole(a))) \
	X(FTOI, 1, bits(_mm512_cvttps_epi32(a))) \
	X(FTOU, 1, bits(_mm512_cvttps_epu32(vmax(a, zero())))) \
	X(PICK, 3, bits(_mm512_ternarylogic_epi32(whole(a), whole(b), whole(c), 0xCA))) \
	X(EXPONENT, 1, _mm512_getexp_ps(a)) \
	X(MANTISSA, 1, _mm512_getmant_ps(a, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero)) \
	X(SCALE, 2, _mm512_scalef_ps(a, b))

enum SoftOp {
#define NAME(N, K, E) N,
	STEPS(NAME)
#undef NAME
	LOOK, // at a picture: four numbers come out
	PART,
	CONSTANT,
	GIVEN,
	INPUT,
	LINK, // of what the corners say
	ACROSS, // how a link changes to the right
	DOWN
};

void soft_look(const SoftStep *s, const SoftMadeRun *r, long i); // the step LOOK for sixteen dots
void soft_make(SoftList &r_list, const LocalVector<uint32_t> &p_kept); // writes the machine code of a list. What lives in the places p_kept is asked for afterwards.
