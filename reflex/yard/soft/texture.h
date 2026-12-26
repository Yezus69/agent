#pragma once
// Looking things up in a picture, sixteen at a time.
#include "simd.h"
#include "soft.h"

static inline V soft_light(V c) { // from the numbers of a picture to light, right to 0.002
	return mul(c, mad(c, mad(c, set1(0.305306011f), set1(0.682171111f)), set1(0.012522878f)));
}

// level: 0 is the picture as it was made, whatever of it was kept
static inline void soft_sample(const SoftTexture *t, V u, V v, V level, bool nearest, bool repeat, bool light, uint32_t parts, V out[4]) {
	level = add(level, set1(t->skipped));
	level = vmin(vmax(level, zero()), set1(t->levels - 1));
	I l = _mm512_cvtps_epi32(level);
	I at0 = _mm512_permutexvar_epi32(l, _mm512_loadu_si512(t->at));
	I w = _mm512_max_epi32(_mm512_srlv_epi32(seti(t->width), l), seti(1)), h = _mm512_max_epi32(_mm512_srlv_epi32(seti(t->height), l), seti(1));
	I mw = _mm512_sub_epi32(w, seti(1)), mh = _mm512_sub_epi32(h, seti(1));
	if (!repeat) {
		u = clamp01(u);
		v = clamp01(v);
	}
	V x = mul(u, _mm512_cvtepi32_ps(w)), y = mul(v, _mm512_cvtepi32_ps(h));
	const int *from = (const int *)t->texel;
	const I white = seti(0xFFFFFF);
	auto texel = [&](I i, I j) {
		I at = _mm512_add_epi32(at0, _mm512_add_epi32(_mm512_mullo_epi32(j, w), i));
		return t->letters ? _mm512_or_si512(_mm512_slli_epi32(_mm512_i32gather_epi32(at, from, 1), 24), white) : _mm512_i32gather_epi32(at, from, 4);
	};
	auto wrap = [&](I a, I m) { return repeat ? _mm512_and_si512(a, m) : _mm512_min_epi32(_mm512_max_epi32(a, _mm512_setzero_si512()), m); };
	auto part = [](I c, int k) { return _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(c, 8 * k), seti(255))); };
	if (nearest && !t->light) {
		I c = texel(wrap(_mm512_cvtps_epi32(vfloor(x)), mw), wrap(_mm512_cvtps_epi32(vfloor(y)), mh));
		for (int k = 0; k < 4; k++) {
			if (!(parts >> k & 1)) {
				continue;
			}
			out[k] = mul(part(c, k), set1(1 / 255.0f));
			if (light && k < 3) {
				out[k] = soft_light(out[k]);
			}
		}
		return;
	}
	x = sub(x, set1(0.5f));
	y = sub(y, set1(0.5f));
	V x0 = vfloor(x), y0 = vfloor(y), fx = sub(x, x0), fy = sub(y, y0);
	I i = _mm512_cvtps_epi32(x0), j = _mm512_cvtps_epi32(y0);
	I i0 = wrap(i, mw), i1 = wrap(_mm512_add_epi32(i, seti(1)), mw), j0 = wrap(j, mh), j1 = wrap(_mm512_add_epi32(j, seti(1)), mh);
	M apart = _mm512_cmpneq_epi32_mask(i1, _mm512_add_epi32(i0, seti(1)));
	auto two = [&](I j_, I &r_left, I &r_right) { // mostly neighbours, which come in one go
		I at = _mm512_add_epi32(at0, _mm512_add_epi32(_mm512_mullo_epi32(j_, w), i0));
		I p = _mm512_i32gather_epi64(_mm512_castsi512_si256(at), from, 4), q = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(at, 1), from, 4);
		r_left = _mm512_permutex2var_epi32(p, _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), q);
		r_right = _mm512_permutex2var_epi32(p, _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31), q);
		if (apart) {
			r_right = _mm512_mask_i32gather_epi32(r_right, apart, _mm512_add_epi32(_mm512_sub_epi32(at, i0), i1), from, 4);
		}
	};
	I a, b, c, d;
	if (t->letters) {
		a = texel(i0, j0);
		b = texel(i1, j0);
		c = texel(i0, j1);
		d = texel(i1, j1);
	} else {
		two(j0, a, b);
		two(j1, c, d);
	}
	if (t->light) { // three times nine bits and five of an exponent
		V whole = mul(mul(sub(set1(1), fx), sub(set1(1), fy)), set1(1)), share[4] = { whole, mul(fx, sub(set1(1), fy)), mul(sub(set1(1), fx), fy), mul(fx, fy) };
		I four[4] = { a, b, c, d };
		out[0] = out[1] = out[2] = zero();
		out[3] = set1(1);
		for (int q = 0; q < 4; q++) {
			V power = mul(_mm512_scalef_ps(set1(1), _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(four[q], 27), seti(24)))), share[q]);
			for (int k = 0; k < 3; k++) {
				out[k] = mad(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(four[q], 9 * k), seti(511))), power, out[k]);
			}
		}
		if (t->light == 2) {
			out[0] = sub(out[0], out[1]);
			out[1] = out[2] = zero();
		}
		return;
	}
	for (int k = 0; k < 4; k++) {
		if (!(parts >> k & 1)) {
			continue;
		}
		V ca = part(a, k), cc = part(c, k);
		V top = mad(sub(part(b, k), ca), fx, ca), low = mad(sub(part(d, k), cc), fx, cc);
		out[k] = mul(lerp(top, low, fy), set1(1 / 255.0f));
		if (light && k < 3) {
			out[k] = soft_light(out[k]);
		}
	}
}
