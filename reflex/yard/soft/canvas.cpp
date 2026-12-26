// The 2D picture: words, bars and signs over the world. Edges are smooth at any size, for the HUD is laid out for 640 dots and mostly drawn on 160.
#include "look.h"
#include "simd.h"
#include "soft.h"

#include "servers/rendering/dummy/rasterizer_canvas_dummy.h"
#include "servers/rendering/dummy/storage/material_storage.h"
#include "servers/rendering/dummy/storage/texture_storage.h"
#include "servers/rendering/renderer_canvas_cull.h"
#include "servers/rendering/renderer_viewport.h"
#include "servers/rendering/rendering_server_globals.h"

typedef RendererCanvasRender::Item Item;

namespace {

static SoftPlanes f;
enum { MIX, ADD, SUBTRACT, TIMES };
static int mix = MIX;

struct Clip {
	float x0, y0, x1, y1;
};

// how much of each of these dots lies between a and b
static inline V covered(V x, float a, float b) {
	return clamp01(sub(vmin(add(x, set1(1)), set1(b)), vmax(x, set1(a))));
}

// Most of a HUD looks the same from picture to picture, though it is asked for anew every time. What came twice is kept as it was laid down.
struct Stamp {
	uint64_t print; // of all that it was made from; 0: free
	uint32_t seen; // the picture it was last in
	uint32_t at; // its dots in the book, NOWHERE: only met so far
	int16_t x0, y0, wide, high;
};
static const uint32_t NOWHERE = 0xFFFFFFFF, STAMPS = 2048, BOOK = 1 << 17; // dots at most
static struct {
	Stamp *stamp = nullptr;
	uint32_t *dot = nullptr; // red, green, blue and how much of what is below it hides, a byte each
	uint32_t used = 0, room = 0, stamps = 0, begun = 0;
	Stamp *making = nullptr;
} book;

static void make_stamp(int x0, int y0, int x1, int y1) { // of what is laid from now on; x1 and y1 belong to it no more
	Stamp *s = book.making;
	if (!s) {
		return;
	}
	uint32_t dots = (x1 - x0) * (y1 - y0);
	if (book.used + dots > BOOK) {
		book.making = nullptr;
		return;
	}
	if (book.used + dots > book.room) {
		book.room = MIN(MAX(2 * book.room, book.used + dots + (1 << 13)), BOOK);
		book.dot = (uint32_t *)memrealloc(book.dot, book.room * 4);
	}
	*s = { s->print, s->seen, book.used, (int16_t)x0, (int16_t)y0, (int16_t)(x1 - x0), (int16_t)(y1 - y0) };
	memset(book.dot + book.used, 0, dots * 4);
	book.used += dots;
}

static inline I packed(const V color[3], V alpha) {
	auto byte = [](V a, int shift) { return _mm512_slli_epi32(_mm512_cvtps_epi32(mul(clamp01(a), set1(255))), shift); };
	return _mm512_or_si512(_mm512_or_si512(byte(color[0], 0), byte(color[1], 8)), _mm512_or_si512(byte(color[2], 16), byte(alpha, 24)));
}

static inline void lay(int x, int y, M on, const V color[3], V alpha) {
	int at = y * f.stride + x;
	if (book.making && (on & gt(vmax(color[0], vmax(color[1], color[2])), set1(1.002f)))) { // brighter than a byte can say
		book.making->at = NOWHERE;
		book.making = nullptr;
	}
	if (book.making) {
		const Stamp &s = *book.making;
		_mm512_mask_storeu_epi32(book.dot + s.at + (y - s.y0) * s.wide + x - s.x0, on, packed(color, alpha));
	}
	for (int k = 0; k < 3; k++) {
		V under = _mm512_loadu_ps(f.paint[k] + at);
		V over = mix == ADD ? mad(color[k], alpha, under) : mix == SUBTRACT ? nmad(color[k], alpha, under) : mix == TIMES ? lerp(under, mul(under, color[k]), alpha) : lerp(under, color[k], alpha);
		_mm512_mask_storeu_ps(f.paint[k] + at, on, over);
	}
}

static void lay_stamp(const Stamp &s) {
	const uint32_t *from = book.dot + s.at;
	for (int y = s.y0; y < s.y0 + s.high; y++, from += s.wide) {
		for (int x = 0; x < s.wide; x += 16) {
			I all = _mm512_maskz_loadu_epi32(first(s.wide - x), from + x), low = seti(255);
			M on = _mm512_test_epi32_mask(all, seti(0xFF000000));
			if (!on) {
				continue;
			}
			V alpha = mul(_mm512_cvtepi32_ps(_mm512_srli_epi32(all, 24)), set1(1 / 255.0f));
			for (int k = 0; k < 3; k++) {
				float *to = f.paint[k] + y * f.stride + s.x0 + x;
				V under = _mm512_loadu_ps(to), color = mul(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(all, 8 * k), low)), set1(1 / 255.0f));
				_mm512_mask_storeu_ps(to, on, lerp(under, color, alpha));
			}
		}
	}
}

struct Look { // at a piece of a picture, so that every dot sees all that lies under it
	const SoftTexture *tex;
	int wide, high, taps;
	const uint8_t *from;
	float low_x, high_x, low_y, high_y; // in texels of the copy used
	bool nearest, repeat;

	Look(const SoftTexture *p_tex, float p_per_dot, const Rect2 *p_only, bool p_nearest, bool p_repeat) :
			tex(p_tex), nearest(p_nearest && p_per_dot < 1.1f), repeat(p_repeat) {
		int level = 0; // four looks of four texels each reach over four texels
		while (p_per_dot > 4.5f && level + 1 < (int)tex->levels) {
			p_per_dot *= 0.5f;
			level++;
		}
		taps = p_per_dot > 2.2f ? 2 : 1;
		wide = MAX(tex->width >> level, 1u);
		high = MAX(tex->height >> level, 1u);
		from = (const uint8_t *)tex->texel + tex->at[level] * (tex->letters ? 1 : 4);
		low_x = low_y = 0;
		high_x = wide - 1;
		high_y = high - 1;
		if (p_only) { // letters stand close together
			float x = (float)wide / tex->was_wide, y = (float)high / tex->was_high;
			low_x = CLAMP(floorf(p_only->position.x * x), 0.0f, high_x);
			low_y = CLAMP(floorf(p_only->position.y * y), 0.0f, high_y);
			high_x = CLAMP(ceilf((p_only->position.x + p_only->size.x) * x) - 1, low_x, high_x);
			high_y = CLAMP(ceilf((p_only->position.y + p_only->size.y) * y) - 1, low_y, high_y);
		}
	}

	inline I column(V x) const {
		if (repeat) {
			x = nmad(vfloor(mul(x, set1(1.0f / wide))), set1(wide), x);
			x = pick(ge(x, set1(wide)), sub(x, set1(wide)), x);
		}
		return _mm512_cvtps_epi32(vmin(vmax(x, set1(low_x)), set1(high_x)));
	}
	inline I line(V y) const {
		if (repeat) {
			y = nmad(vfloor(mul(y, set1(1.0f / high))), set1(high), y);
			y = pick(ge(y, set1(high)), sub(y, set1(high)), y);
		}
		return _mm512_cvtps_epi32(vmin(vmax(y, set1(low_y)), set1(high_y)));
	}

	// u, v: shares of the whole picture; ux, vy: how far the next dot is. Colours come out times their alpha.
	inline void at(V u, V v, V ux, V vy, V out[4]) const {
		out[0] = out[1] = out[2] = out[3] = zero();
		V share = set1(1.0f / (taps * taps * 255));
		for (int t = 0; t < taps * taps; t++) {
			float ox = taps == 1 ? 0 : (t & 1) * 0.5f - 0.25f, oy = taps == 1 ? 0 : (t >> 1) * 0.5f - 0.25f;
			V x = mul(mad(ux, set1(ox), u), set1(wide)), y = mul(mad(vy, set1(oy), v), set1(high));
			V weight[4], fx, fy;
			I c[4];
			int corners = nearest ? 1 : 4;
			if (nearest) {
				c[0] = _mm512_add_epi32(_mm512_mullo_epi32(line(vfloor(y)), seti(wide)), column(vfloor(x)));
				weight[0] = share;
			} else {
				x = sub(x, set1(0.5f));
				y = sub(y, set1(0.5f));
				V x0 = vfloor(x), y0 = vfloor(y);
				fx = sub(x, x0);
				fy = sub(y, y0);
				I i0 = column(x0), i1 = column(add(x0, set1(1))), j0 = _mm512_mullo_epi32(line(y0), seti(wide)), j1 = _mm512_mullo_epi32(line(add(y0, set1(1))), seti(wide));
				c[0] = _mm512_add_epi32(j0, i0);
				c[1] = _mm512_add_epi32(j0, i1);
				c[2] = _mm512_add_epi32(j1, i0);
				c[3] = _mm512_add_epi32(j1, i1);
				V gx = sub(set1(1), fx), gy = mul(sub(set1(1), fy), share);
				fy = mul(fy, share);
				weight[0] = mul(gx, gy);
				weight[1] = mul(fx, gy);
				weight[2] = mul(gx, fy);
				weight[3] = mul(fx, fy);
			}
			for (int k = 0; k < corners; k++) {
				if (tex->letters) {
					out[3] = mad(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_i32gather_epi32(c[k], (const int *)from, 1), seti(255))), weight[k], out[3]);
					continue;
				}
				I texel = _mm512_i32gather_epi32(c[k], (const int *)from, 4);
				V a = mul(_mm512_cvtepi32_ps(_mm512_srli_epi32(texel, 24)), weight[k]), part = mul(a, set1(1 / 255.0f));
				out[3] = add(out[3], a);
				for (int j = 0; j < 3; j++) {
					out[j] = mad(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(texel, 8 * j), seti(255))), part, out[j]);
				}
			}
		}
		if (tex->letters) {
			out[0] = out[1] = out[2] = set1(1);
			return;
		}
		V whole = div(set1(255), vmax(mul(out[3], set1(255)), set1(1e-6f)));
		for (int j = 0; j < 3; j++) {
			out[j] = mul(out[j], whole);
		}
	}
};

// An upright rectangle. uv: which part of the picture lies on it; nine: a frame that keeps its rims.
static void rectangle(const Rect2 &p_to, const Clip &p_clip, const Color &p_color, const SoftTexture *p_tex, Rect2 p_uv, bool p_nearest, bool p_repeat, bool p_flip) {
	float x0 = MAX(p_to.position.x, p_clip.x0), y0 = MAX(p_to.position.y, p_clip.y0), x1 = MIN(p_to.position.x + p_to.size.x, p_clip.x1), y1 = MIN(p_to.position.y + p_to.size.y, p_clip.y1);
	if (x0 >= x1 || y0 >= y1 || p_color.a <= 0) {
		return;
	}
	V color[3] = { set1(p_color.r), set1(p_color.g), set1(p_color.b) };
	float ux = p_uv.size.x / p_to.size.x, vy = p_uv.size.y / p_to.size.y;
	Rect2 only;
	if (p_tex) {
		Rect2 a = p_uv.abs();
		only = Rect2(a.position * Vector2(p_tex->was_wide, p_tex->was_high), a.size * Vector2(p_tex->was_wide, p_tex->was_high));
		if (p_flip) {
			ux = p_uv.size.x / p_to.size.y;
			vy = p_uv.size.y / p_to.size.x;
		}
	}
	SoftTexture none = {};
	none.levels = none.width = none.height = none.was_wide = none.was_high = 1;
	Look look(p_tex ? p_tex : &none, p_tex ? MAX(fabsf(ux) * p_tex->width, fabsf(vy) * p_tex->height) : 1, p_repeat ? nullptr : &only, p_nearest, p_repeat);
	int left = (int)floorf(x0), right = (int)ceilf(x1);
	make_stamp(left, (int)floorf(y0), right, (int)ceilf(y1));
	for (int y = (int)floorf(y0); y < (int)ceilf(y1); y++) {
		float down = CLAMP(MIN(y + 1.0f, y1) - MAX((float)y, y0), 0.0f, 1.0f);
		for (int x = left; x < right; x += 16) {
			V xx = add(ramp(), set1(x));
			V alpha = mul(covered(xx, x0, x1), set1(down * p_color.a));
			M on = first(right - x);
			if (!p_tex) {
				lay(x, y, on, color, alpha);
				continue;
			}
			V px = sub(add(xx, set1(0.5f)), set1(p_to.position.x)), py = set1(y + 0.5f - p_to.position.y), four[4];
			V u = mad(p_flip ? py : px, set1(ux), set1(p_uv.position.x)), v = mad(p_flip ? px : py, set1(vy), set1(p_uv.position.y));
			look.at(u, v, set1(ux), set1(vy), four);
			for (int k = 0; k < 3; k++) {
				four[k] = mul(four[k], color[k]);
			}
			lay(x, y, on, four, mul(alpha, four[3]));
		}
	}
}

// The same with a shader of the game's own.
static void shaded(const Rect2 &p_to, const Rect2 &p_plain, const Clip &p_clip, const Color &p_color, const SoftTexture *p_tex, const Rect2 &p_uv, const SoftLook &l) {
	const SoftCode *code = l.fill.code;
	int x0 = MAX((int)floorf(MAX(p_to.position.x, p_clip.x0) + 0.5f), 0), x1 = MIN((int)floorf(MIN(p_to.position.x + p_to.size.x, p_clip.x1) + 0.5f), f.wide);
	int y0 = MAX((int)floorf(MAX(p_to.position.y, p_clip.y0) + 0.5f), 0), y1 = MIN((int)floorf(MIN(p_to.position.y + p_to.size.y, p_clip.y1) + 0.5f), f.high);
	if (x0 >= x1 || y0 >= y1) {
		return;
	}
	SoftPlanes seen = f;
	if (code->reads_screen) { // what it looks at stays as it was
		for (int k = 0; k < 3; k++) {
			memcpy(f.copy[k], f.paint[k], f.stride * f.high * 4);
			seen.paint[k] = f.copy[k];
		}
	}
	LocalVector<const SoftTexture *> pictures;
	for (uint32_t i = 0; i < code->samplers.size(); i++) {
		pictures.push_back(code->samplers[i].name == StringName("TEXTURE") ? p_tex : l.fill.pictures[i]);
	}
	memcpy(f.given + G_OWN, l.fill.values.ptr(), l.fill.values.size() * 4);
	f.given[G_SCREEN] = SOFT_WIDE / l.stroke;
	f.given[G_SCREEN + 1] = SOFT_HIGH / l.stroke;
	SoftRun run = { f.work, pictures.ptr(), &seen, nullptr, f.given };
	soft_prepare(code, run, f.given);
	float *in = f.work + code->same * 16;
	for (int i = 0; i < 4; i++) {
		float s = i == 1 || i == 3, t = i >= 2;
		const float corner[] = { (float)(p_plain.position.x + s * p_plain.size.x), (float)(p_plain.position.y + t * p_plain.size.y), (float)(p_uv.position.x + s * p_uv.size.x), (float)(p_uv.position.y + t * p_uv.size.y), p_color.r, p_color.g, p_color.b, p_color.a };
		const int where[] = { IN_PLACE, IN_PLACE + 1, IN_UV, IN_UV + 1, IN_COLOR, IN_COLOR + 1, IN_COLOR + 2, IN_COLOR + 3 };
		for (int k = 0; k < 8; k++) {
			in[where[k] * SOFT_BATCH + i] = corner[k];
		}
	}
	soft_run(code->corner, code, run, 4);
	float link[SOFT_LINKS][4];
	for (uint32_t k = 0; k < code->links.size(); k++) {
		for (int i = 0; i < 4; i++) {
			link[k][i] = f.work[code->links[k].at + (code->links[k].step ? i : 0)];
		}
	}
	float ux = 1 / p_to.size.x, vy = 1 / p_to.size.y;
	int at[SOFT_BATCH / 16][2], many = 0;
	M on[SOFT_BATCH / 16];
	auto flush = [&]() {
		soft_run(code->dot, code, run, many);
		for (int i = 0; i < many; i += 16) {
			auto out = [&](int k) { return _mm512_loadu_ps(f.work + code->out[k].at + (i & code->out[k].step)); };
			V color[3] = { out(OUT_ALBEDO), out(OUT_ALBEDO + 1), out(OUT_ALBEDO + 2) };
			lay(at[i / 16][0], at[i / 16][1], on[i / 16], color, clamp01(out(OUT_ALPHA)));
		}
		many = 0;
	};
	mix = l.mix == SoftLook::ADD ? ADD : l.mix == SoftLook::SUBTRACT ? SUBTRACT : l.mix == SoftLook::TIMES ? TIMES : MIX;
	for (int y = y0; y < y1; y++) {
		for (int x = x0; x < x1; x += 16) {
			V px = add(ramp(), set1(x + 0.5f)), s = mul(sub(px, set1(p_to.position.x)), set1(ux)), t = set1((y + 0.5f - p_to.position.y) * vy);
			_mm512_storeu_ps(in + IN_X * SOFT_BATCH + many, px);
			_mm512_storeu_ps(in + IN_Y * SOFT_BATCH + many, set1(y + 0.5f));
			for (uint32_t k = 0; k < code->links.size(); k++) {
				V a = lerp(set1(link[k][0]), set1(link[k][1]), s), b = lerp(set1(link[k][2]), set1(link[k][3]), s);
				_mm512_storeu_ps(in + (IN_LINK + k) * SOFT_BATCH + many, lerp(a, b, t));
				if (code->link_slopes >> k & 1) {
					_mm512_storeu_ps(in + (IN_ACROSS + k) * SOFT_BATCH + many, lerp(set1((link[k][1] - link[k][0]) * ux), set1((link[k][3] - link[k][2]) * ux), t));
					_mm512_storeu_ps(in + (IN_DOWN + k) * SOFT_BATCH + many, mul(sub(b, a), set1(vy)));
				}
			}
			at[many / 16][0] = x;
			at[many / 16][1] = y;
			on[many / 16] = first(x1 - x);
			many += 16;
			if (many == SOFT_BATCH) {
				flush();
			}
		}
	}
	flush();
	mix = MIX;
}

struct Corner {
	float x, y, u, v;
	Color color;
};

struct Heap { // what the triangles of one shape have left behind
	int x0 = 1 << 20, y0 = 1 << 20, x1 = -1, y1 = -1;
	uint32_t *ground = nullptr; // what the shape has laid under itself: a board lies over its own shadow
};

// All that the shape has left on these dots: colours times alpha, and alpha.
static inline void left_on(const Heap &h, int p_at, M p_on, V r_four[4]) {
	V share = vmin(rcp(vmax(_mm512_loadu_ps(f.spare[0] + p_at), set1(1e-6f))), set1(1));
	V open = nmad(_mm512_loadu_ps(f.spare[4] + p_at), share, set1(1));
	for (int k = 0; k < 4; k++) {
		r_four[k] = mul(_mm512_loadu_ps(f.spare[1 + k] + p_at), share);
		if (h.ground) {
			I under = _mm512_and_si512(_mm512_srli_epi32(_mm512_maskz_loadu_epi32(p_on, h.ground + p_at), 8 * k), seti(255));
			r_four[k] = mad(mul(_mm512_cvtepi32_ps(under), set1(1 / 255.0f)), open, r_four[k]);
		}
	}
}

static void clear(int p_at, M p_on) {
	for (int k = 0; k < 5; k++) {
		_mm512_mask_storeu_ps(f.spare[k] + p_at, p_on, zero());
	}
}

// Adds a triangle to the shape: every dot counts how many of its sixteen parts are inside.
static void triangle(Heap &h, const Corner &a, const Corner &b, const Corner &c, const Clip &p_clip, const Look *p_look, const SoftTexture *p_tex) {
	float area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
	int x0 = MAX((int)floorf(MIN(a.x, MIN(b.x, c.x))), (int)floorf(p_clip.x0)), x1 = MIN((int)ceilf(MAX(a.x, MAX(b.x, c.x))), (int)ceilf(p_clip.x1)) - 1;
	int y0 = MAX((int)floorf(MIN(a.y, MIN(b.y, c.y))), (int)floorf(p_clip.y0)), y1 = MIN((int)ceilf(MAX(a.y, MAX(b.y, c.y))), (int)ceilf(p_clip.y1)) - 1;
	if (area == 0 || x0 > x1 || y0 > y1) {
		return;
	}
	h.x0 = MIN(h.x0, x0);
	h.y0 = MIN(h.y0, y0);
	h.x1 = MAX(h.x1, x1);
	h.y1 = MAX(h.y1, y1);
	const Corner *p[4] = { &b, &c, &a, &b };
	float ex[3], ey[3], ec[3], sign = area > 0 ? 1 : -1; // each edge: x * ex + y * ey + ec is above 0 inside
	for (int k = 0; k < 3; k++) {
		const Corner *q = p[k], *r = p[k + 1];
		bool turn = q->y > r->y || (q->y == r->y && q->x > r->x);
		if (turn) {
			SWAP(q, r);
		}
		float s = turn ? -sign : sign;
		ex[k] = (q->y - r->y) * s;
		ey[k] = (r->x - q->x) * s;
		ec[k] = (q->x * r->y - r->x * q->y) * s;
	}
	float one = 1 / fabsf(area);
	bool plain = !p_look && a.color == b.color && a.color == c.color;
	V color[4] = { set1(a.color.r), set1(a.color.g), set1(a.color.b), set1(a.color.a) };
	for (int y = y0; y <= y1; y++) {
		// Four lines of parts run through these dots, four parts in every dot. On each of them those between two places are inside.
		__m128 lines = _mm_add_ps(_mm_set1_ps(y), _mm_setr_ps(0.125f, 0.375f, 0.625f, 0.875f)), low = _mm_set1_ps(4 * x0), high = _mm_set1_ps(4 * (x1 + 1));
		for (int k = 0; k < 3; k++) {
			__m128 e = _mm_fmadd_ps(_mm_set1_ps(ey[k]), lines, _mm_set1_ps(ec[k]));
			if (ex[k] == 0) {
				high = _mm_mask_mov_ps(high, _mm_cmp_ps_mask(e, _mm_setzero_ps(), _CMP_LT_OQ), low);
				continue;
			}
			__m128 at = _mm_fmsub_ps(e, _mm_set1_ps(-4 / ex[k]), _mm_set1_ps(0.5f));
			if (ex[k] > 0) {
				low = _mm_max_ps(low, _mm_ceil_ps(at));
			} else {
				high = _mm_min_ps(high, _mm_add_ps(_mm_floor_ps(at), _mm_set1_ps(1)));
			}
		}
		if (!_mm_cmp_ps_mask(high, low, _CMP_GT_OQ)) {
			continue;
		}
		float begin[4], end[4];
		_mm_storeu_ps(begin, low);
		_mm_storeu_ps(end, _mm_max_ps(high, low));
		for (int x = x0; x <= x1; x += 16) {
			V parts = mad(ramp(), set1(4), set1(4 * x)), part = zero();
			for (int i = 0; i < 4; i++) {
				part = add(part, sub(vmin(vmax(sub(set1(end[i]), parts), zero()), set1(4)), vmin(vmax(sub(set1(begin[i]), parts), zero()), set1(4))));
			}
			if (!gt(part, zero())) {
				continue;
			}
			part = mul(part, set1(1 / 16.0f));
			if (!plain) {
				V xx = add(ramp(), set1(x + 0.5f)), w[3]; // of a, b and c at the middle of the dot, or the nearest place inside
				for (int k = 0; k < 3; k++) {
					w[k] = vmax(mul(mad(set1(ex[k]), xx, set1(ey[k] * (y + 0.5f) + ec[k])), set1(one)), zero());
				}
				V sum = div(set1(1), add(w[0], add(w[1], w[2])));
				auto between = [&](float p_a, float p_b, float p_c) { return mul(mad(set1(p_a), w[0], mad(set1(p_b), w[1], mul(set1(p_c), w[2]))), sum); };
				color[0] = between(a.color.r, b.color.r, c.color.r);
				color[1] = between(a.color.g, b.color.g, c.color.g);
				color[2] = between(a.color.b, b.color.b, c.color.b);
				color[3] = between(a.color.a, b.color.a, c.color.a);
				if (p_look) {
					V four[4];
					p_look->at(between(a.u, b.u, c.u), between(a.v, b.v, c.v), set1(1.0f / p_tex->width), set1(1.0f / p_tex->height), four);
					for (int k = 0; k < 4; k++) {
						color[k] = mul(color[k], four[k]);
					}
				}
			}
			M on = gt(part, zero());
			int at = y * f.stride + x;
			M over = on & gt(add(_mm512_loadu_ps(f.spare[0] + at), part), set1(1.15f));
			if (over) {
				if (!h.ground) {
					h.ground = (uint32_t *)f.copy[0];
					memset(h.ground, 0, f.stride * f.high * 4);
				}
				V four[4];
				left_on(h, at, over, four);
				_mm512_mask_storeu_epi32(h.ground + at, over, packed(four, four[3]));
				clear(at, over);
			}
			auto more = [&](int k, V p_what) { _mm512_mask_storeu_ps(f.spare[k] + at, on, add(_mm512_loadu_ps(f.spare[k] + at), p_what)); };
			more(0, part);
			part = mul(part, color[3]);
			for (int k = 0; k < 3; k++) {
				more(1 + k, mul(part, color[k]));
			}
			more(4, part);
		}
	}
}

// Lays the shape over the picture and forgets it.
static void lay_heap(const Heap &h, const Clip &p_clip) {
	if (h.x1 < h.x0) {
		return;
	}
	make_stamp(h.x0, h.y0, h.x1 + 1, h.y1 + 1);
	for (int y = h.y0; y <= h.y1; y++) {
		float down = CLAMP(MIN(y + 1.0f, p_clip.y1) - MAX((float)y, p_clip.y0), 0.0f, 1.0f);
		for (int x = h.x0; x <= h.x1; x += 16) {
			M on = first(h.x1 - x + 1);
			int at = y * f.stride + x;
			on &= gt(_mm512_maskz_loadu_ps(on, f.spare[0] + at), zero());
			if (on) {
				V four[4];
				left_on(h, at, on, four);
				V whole = rcp(vmax(four[3], set1(1e-6f)));
				for (int k = 0; k < 3; k++) {
					four[k] = mul(four[k], whole);
				}
				lay(x, y, on, four, mul(four[3], mul(covered(add(ramp(), set1(x)), p_clip.x0, p_clip.x1), set1(down))));
				clear(at, on);
			}
		}
	}
}

static float map_nine(float p_at, float p_size, float p_tex, float p_begin, float p_end, RSE::NinePatchAxisMode p_mode) {
	if (p_at < p_begin) {
		return p_at;
	}
	if (p_at >= p_size - p_end) {
		return p_tex - (p_size - p_at);
	}
	float there = p_size - p_begin - p_end, here = p_tex - p_begin - p_end;
	if (p_mode == RSE::NINE_PATCH_TILE) {
		return p_begin + fmodf(p_at - p_begin, MAX(here, 1.0f));
	}
	float share = (p_at - p_begin) / there;
	if (p_mode == RSE::NINE_PATCH_TILE_FIT) {
		share = fmodf(share * MAX(1.0f, floorf(there / MAX(here, 1e-6f) + 0.5f)), 1.0f);
	}
	return p_begin + share * here;
}

// A number that tells what a command puts where: for two that are not alike it is another one.
struct Print {
	I sum = _mm512_setr_epi64(1, 2, 3, 4, 5, 6, 7, 8);

	inline void mix_(I p_what) { sum = _mm512_mullo_epi64(_mm512_xor_si512(_mm512_ror_epi64(sum, 29), p_what), _mm512_set1_epi64(0x9E3779B97F4A7C15ull)); }
	void add(const void *p_what, size_t p_bytes) {
		const uint8_t *from = (const uint8_t *)p_what;
		for (; p_bytes > 64; p_bytes -= 64, from += 64) {
			mix_(_mm512_loadu_si512(from));
		}
		mix_(_mm512_maskz_loadu_epi8(~0ull >> (64 - p_bytes), from));
	}
	template <class T>
	void add(const Vector<T> &p_what) {
		if (p_what.size()) {
			add(p_what.ptr(), p_what.size() * sizeof(T));
		}
	}
	uint64_t end() {
		mix_(_mm512_set1_epi64(77));
		mix_(_mm512_shuffle_i64x2(sum, sum, 0x4E));
		mix_(_mm512_permutex_epi64(sum, 0x4E));
		mix_(_mm512_permutex_epi64(sum, 0xB1));
		return _mm_cvtsi128_si64(_mm512_castsi512_si128(sum)) | 1;
	}
};

struct Same { // what a command is laid down with, but for itself
	Transform2D where;
	Color base;
	Clip clip;
	uint64_t texture;
	uint32_t version, how, wide, high;
};

// Lays down what this command left behind the last time. False: it has to be drawn, and maybe a stamp is taken of it on the way.
static bool again(const Item::Command *c, const Transform2D &p_where, const Color &p_base, const Clip &p_clip, uint32_t p_how) {
	Same same;
	memset((void *)&same, 0, sizeof same);
	same.where = p_where;
	same.base = p_base;
	same.clip = p_clip;
	same.how = p_how << 8 | c->type;
	same.wide = f.wide;
	same.high = f.high;
	Print print;
	RID texture;
	if (c->type == Item::Command::TYPE_RECT) {
		const Item::CommandRect *r = static_cast<const Item::CommandRect *>(c);
		if (r->texture.is_null()) {
			return false;
		}
		texture = r->texture;
		struct {
			Rect2 rect, source;
			Color modulate;
			uint32_t flags;
		} all = { r->rect, r->source, r->modulate, r->flags };
		static_assert(sizeof all == 52);
		print.add(&all, sizeof all);
	} else if (c->type == Item::Command::TYPE_POLYGON) {
		const Item::CommandPolygon *g = static_cast<const Item::CommandPolygon *>(c);
		const RasterizerCanvasDummy::Shape *s = (const RasterizerCanvasDummy::Shape *)g->polygon.polygon_id;
		if (!s) {
			return false;
		}
		texture = g->texture;
		same.how |= g->primitive << 16;
		print.add(s->points);
		print.add(s->colors);
		print.add(s->uvs);
		print.add(s->indices);
	} else {
		return false;
	}
	if (texture.is_valid()) {
		const RendererDummy::DummyTexture *t = RendererDummy::TextureStorage::get_singleton()->get_texture(texture);
		same.texture = texture.get_id();
		same.version = t ? t->version : 0;
	}
	print.add(&same, sizeof same);
	uint64_t key = print.end();
	if (!book.stamp) {
		book.stamp = (Stamp *)memalloc(STAMPS * sizeof(Stamp));
		memset(book.stamp, 0, STAMPS * sizeof(Stamp));
	}
	uint32_t i = key >> 32 & (STAMPS - 1);
	while (book.stamp[i].print && book.stamp[i].print != key) {
		i = (i + 1) & (STAMPS - 1);
	}
	Stamp &s = book.stamp[i];
	if (!s.print) {
		if (book.stamps < STAMPS * 3 / 4) {
			book.stamps++;
			s = { key, f.number, NOWHERE, 0, 0, 0, 0 };
		}
		return false;
	}
	bool lately = f.number - s.seen < 4;
	s.seen = f.number;
	if (s.at != NOWHERE) {
		lay_stamp(s);
		return true;
	}
	book.making = lately ? &s : nullptr;
	return false;
}

static void item(const Item *p_item, const Color &p_modulate, RSE::CanvasItemTextureFilter p_filter, RSE::CanvasItemTextureRepeat p_repeat, const SoftLook *p_look) {
	Color base = p_item->final_modulate * p_modulate;
	Clip whole = { 0, 0, (float)f.wide, (float)f.high }, clip = whole;
	if (p_item->final_clip_owner) {
		const Rect2 &r = p_item->final_clip_owner->final_clip_rect;
		clip = { MAX(r.position.x, 0.0f), MAX(r.position.y, 0.0f), MIN(r.position.x + r.size.x, whole.x1), MIN(r.position.y + r.size.y, whole.y1) };
	}
	Clip now = clip;
	if (now.x0 >= now.x1 || now.y0 >= now.y1) {
		return;
	}
	RSE::CanvasItemTextureFilter filter = p_item->texture_filter == RSE::CANVAS_ITEM_TEXTURE_FILTER_DEFAULT ? p_filter : p_item->texture_filter;
	const bool nearest = filter == RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST || filter == RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST_WITH_MIPMAPS;
	bool repeat = (p_item->texture_repeat == RSE::CANVAS_ITEM_TEXTURE_REPEAT_DEFAULT ? p_repeat : p_item->texture_repeat) > RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED;
	Transform2D t = p_item->final_transform;
	for (const Item::Command *c = p_item->commands; c; c = c->next) {
		bool upright = t.columns[0].y == 0 && t.columns[1].x == 0 && t.columns[0].x > 0 && t.columns[1].y > 0;
		book.making = nullptr;
		if (!p_look && again(c, t, base, now, nearest << 1 | repeat)) {
			continue;
		}
		switch (c->type) {
			case Item::Command::TYPE_TRANSFORM: {
				t = p_item->final_transform * static_cast<const Item::CommandTransform *>(c)->xform;
			} break;
			case Item::Command::TYPE_CLIP_IGNORE: {
				now = static_cast<const Item::CommandClipIgnore *>(c)->ignore ? whole : clip;
			} break;
			case Item::Command::TYPE_RECT: {
				const Item::CommandRect *r = static_cast<const Item::CommandRect *>(c);
				const SoftTexture *tex = soft_texture(r->texture, true);
				Rect2 to = r->rect.abs(), uv(0, 0, 1, 1);
				if (tex && (r->flags & RendererCanvasRender::CANVAS_RECT_REGION)) {
					Vector2 one(1.0f / tex->was_wide, 1.0f / tex->was_high);
					uv = Rect2(r->source.position * one, r->source.size * one);
				}
				if (r->flags & RendererCanvasRender::CANVAS_RECT_FLIP_H) {
					uv.position.x += uv.size.x;
					uv.size.x = -uv.size.x;
				}
				if (r->flags & RendererCanvasRender::CANVAS_RECT_FLIP_V) {
					uv.position.y += uv.size.y;
					uv.size.y = -uv.size.y;
				}
				bool tiled = repeat || (r->flags & RendererCanvasRender::CANVAS_RECT_TILE), flip = r->flags & RendererCanvasRender::CANVAS_RECT_TRANSPOSE;
				Color color = r->modulate * base;
				if (upright && p_look) {
					shaded(t.xform(to), to, now, color, tex, uv, *p_look);
					break;
				}
				if (upright) {
					rectangle(t.xform(to), now, color, tex, uv, nearest, tiled, flip);
					break;
				}
				Corner q[4];
				for (int i = 0; i < 4; i++) {
					Vector2 s(i == 1 || i == 2, i >= 2), at = t.xform(to.position + to.size * s);
					q[i] = { (float)at.x, (float)at.y, (float)(uv.position.x + uv.size.x * (flip ? s.y : s.x)), (float)(uv.position.y + uv.size.y * (flip ? s.x : s.y)), color };
				}
				Heap heap;
				float per = tex ? MAX(fabsf(uv.size.x) * tex->width / MAX(to.size.x * t.columns[0].length(), 0.01f), fabsf(uv.size.y) * tex->height / MAX(to.size.y * t.columns[1].length(), 0.01f)) : 1;
				SoftTexture none = {};
				none.levels = none.width = none.height = 1;
				Look look(tex ? tex : &none, per, nullptr, nearest, tiled);
				triangle(heap, q[0], q[1], q[2], now, tex ? &look : nullptr, tex);
				triangle(heap, q[0], q[2], q[3], now, tex ? &look : nullptr, tex);
				lay_heap(heap, now);
			} break;
			case Item::Command::TYPE_NINEPATCH: {
				const Item::CommandNinePatch *n = static_cast<const Item::CommandNinePatch *>(c);
				const SoftTexture *tex = soft_texture(n->texture, true);
				if (!tex) {
					break;
				}
				Rect2 to = n->rect, from = n->source == Rect2() ? Rect2(0, 0, tex->was_wide, tex->was_high) : n->source;
				float xs[4] = { 0, n->margin[SIDE_LEFT], (float)to.size.x - n->margin[SIDE_RIGHT], (float)to.size.x }, ys[4] = { 0, n->margin[SIDE_TOP], (float)to.size.y - n->margin[SIDE_BOTTOM], (float)to.size.y };
				Vector2 one(1.0f / tex->was_wide, 1.0f / tex->was_high);
				for (int i = 0; i < 9; i++) {
					int x = i % 3, y = i / 3;
					if ((i == 4 && !n->draw_center) || xs[x + 1] <= xs[x] || ys[y + 1] <= ys[y]) {
						continue;
					}
					float u0 = map_nine(xs[x], to.size.x, from.size.x, xs[1], n->margin[SIDE_RIGHT], RSE::NINE_PATCH_STRETCH), u1 = x == 0 ? xs[1] : x == 1 ? from.size.x - n->margin[SIDE_RIGHT] : from.size.x;
					float v0 = map_nine(ys[y], to.size.y, from.size.y, ys[1], n->margin[SIDE_BOTTOM], RSE::NINE_PATCH_STRETCH), v1 = y == 0 ? ys[1] : y == 1 ? from.size.y - n->margin[SIDE_BOTTOM] : from.size.y;
					Rect2 part(to.position + Vector2(xs[x], ys[y]), Vector2(xs[x + 1] - xs[x], ys[y + 1] - ys[y]));
					rectangle(t.xform(part), now, n->color * base, tex, Rect2((from.position + Vector2(u0, v0)) * one, Vector2(u1 - u0, v1 - v0) * one), nearest, false, false);
				}
			} break;
			case Item::Command::TYPE_POLYGON: {
				const Item::CommandPolygon *g = static_cast<const Item::CommandPolygon *>(c);
				const RasterizerCanvasDummy::Shape *s = (const RasterizerCanvasDummy::Shape *)g->polygon.polygon_id;
				if (!s || s->points.is_empty()) {
					break;
				}
				const SoftTexture *tex = s->uvs.size() ? soft_texture(g->texture, true) : nullptr;
				SoftTexture none = {};
				none.levels = none.width = none.height = 1;
				Look look(tex ? tex : &none, 1, nullptr, nearest, repeat);
				auto corner = [&](int i) {
					if (s->indices.size()) {
						i = s->indices[i];
					}
					Vector2 at = t.xform(s->points[i]), uv = s->uvs.size() ? s->uvs[i] : Vector2();
					Color color = s->colors.is_empty() ? Color(1, 1, 1, 1) : s->colors[s->colors.size() == 1 ? 0 : i];
					return Corner{ (float)at.x, (float)at.y, (float)uv.x, (float)uv.y, color * base };
				};
				Heap heap;
				int many = s->indices.size() ? s->indices.size() : s->points.size();
				if (g->primitive == RSE::PRIMITIVE_TRIANGLES) {
					for (int i = 0; i + 2 < many; i += 3) {
						triangle(heap, corner(i), corner(i + 1), corner(i + 2), now, tex ? &look : nullptr, tex);
					}
				} else if (g->primitive == RSE::PRIMITIVE_TRIANGLE_STRIP) {
					for (int i = 0; i + 2 < many; i++) {
						triangle(heap, corner(i), corner(i + 1), corner(i + 2), now, tex ? &look : nullptr, tex);
					}
				} else { // a thin line is as thin as a dot of the picture it was made for
					bool strip = g->primitive == RSE::PRIMITIVE_LINE_STRIP;
					float half = 0.5f * f.wide / SOFT_WIDE;
					for (int i = 0; i + 1 < many && g->primitive != RSE::PRIMITIVE_POINTS; i += strip ? 1 : 2) {
						Corner a = corner(i), b = corner(i + 1);
						float x = b.x - a.x, y = b.y - a.y, l = sqrtf(x * x + y * y);
						if (l <= 0) {
							continue;
						}
						x *= half / l;
						y *= half / l;
						Corner q[4] = { a, b, b, a };
						for (int k = 0; k < 4; k++) {
							q[k].x += k < 2 ? -y : y;
							q[k].y += k < 2 ? x : -x;
						}
						triangle(heap, q[0], q[1], q[2], now, nullptr, nullptr);
						triangle(heap, q[0], q[2], q[3], now, nullptr, nullptr);
					}
				}
				lay_heap(heap, now);
			} break;
			case Item::Command::TYPE_PRIMITIVE: {
				const Item::CommandPrimitive *g = static_cast<const Item::CommandPrimitive *>(c);
				const SoftTexture *tex = soft_texture(g->texture, true);
				Corner q[4];
				for (uint32_t i = 0; i < g->point_count; i++) {
					Vector2 at = t.xform(g->points[i]);
					q[i] = { (float)at.x, (float)at.y, (float)g->uvs[i].x, (float)g->uvs[i].y, g->colors[i] * base };
				}
				uint32_t many = g->point_count;
				if (many == 2) {
					float x = q[1].x - q[0].x, y = q[1].y - q[0].y, l = MAX(sqrtf(x * x + y * y), 1e-6f), half = 0.5f * f.wide / SOFT_WIDE;
					x *= half / l;
					y *= half / l;
					q[2] = q[1];
					q[3] = q[0];
					for (int k = 0; k < 4; k++) {
						q[k].x += k < 2 ? -y : y;
						q[k].y += k < 2 ? x : -x;
					}
					many = 4;
				}
				SoftTexture none = {};
				none.levels = none.width = none.height = 1;
				Look look(tex ? tex : &none, 1, nullptr, nearest, repeat);
				Heap heap;
				if (many >= 3) {
					triangle(heap, q[0], q[1], q[2], now, tex ? &look : nullptr, tex);
				}
				if (many == 4) {
					triangle(heap, q[0], q[2], q[3], now, tex ? &look : nullptr, tex);
				}
				lay_heap(heap, now);
			} break;
			default:
				break;
		}
	}
}

static void items(Item *p_items, const Color &p_modulate, const Transform2D &p_canvas_transform, RSE::CanvasItemTextureFilter p_filter, RSE::CanvasItemTextureRepeat p_repeat) {
	for (const Item *i = p_items; i; i = i->next) {
		if (!i->commands) {
			continue;
		}
		RID material = i->material_owner ? i->material_owner->material : i->material;
		const SoftLook *look = material.is_valid() ? soft_look(material, f.number, RSE::SHADER_CANVAS_ITEM, (float)SOFT_WIDE / f.wide) : nullptr;
		item(i, p_modulate, p_filter, p_repeat, look && look->fill.code ? look : nullptr);
	}
}

} // namespace

void soft_canvas_draw(const SoftPlanes &p_planes, void *p_viewport) {
	RendererViewport::Viewport *view = (RendererViewport::Viewport *)p_viewport;
	f = p_planes;
	RasterizerCanvasDummy::draw = items;
	if ((book.used > BOOK * 3 / 4 || book.stamps >= STAMPS * 3 / 4) && f.number - book.begun > 300) { // it is full of things long gone
		memset(book.stamp, 0, STAMPS * sizeof(Stamp));
		book.used = book.stamps = 0;
		book.begun = f.number;
	}
	LocalVector<Pair<RendererViewport::Viewport::CanvasKey, RendererViewport::Viewport::CanvasData *>> all;
	for (KeyValue<RID, RendererViewport::Viewport::CanvasData> &e : view->canvas_map) {
		all.push_back({ RendererViewport::Viewport::CanvasKey(e.key, e.value.layer, e.value.sublayer), &e.value });
	}
	struct Lower {
		bool operator()(const Pair<RendererViewport::Viewport::CanvasKey, RendererViewport::Viewport::CanvasData *> &a, const Pair<RendererViewport::Viewport::CanvasKey, RendererViewport::Viewport::CanvasData *> &b) const { return a.first < b.first; }
	};
	all.sort_custom<Lower>();
	Transform2D scale;
	scale.scale(Vector2((float)f.wide / MAX(view->size.x, 1), (float)f.high / MAX(view->size.y, 1)));
	Rect2 clip(0, 0, f.wide, f.high);
	for (Pair<RendererViewport::Viewport::CanvasKey, RendererViewport::Viewport::CanvasData *> &e : all) {
		RendererCanvasCull::Canvas *canvas = static_cast<RendererCanvasCull::Canvas *>(e.second->canvas);
		RSG::canvas->render_canvas(RID(), canvas, scale * view->global_transform * e.second->transform, nullptr, nullptr, clip, view->texture_filter, view->texture_repeat, false, false, view->canvas_cull_mask);
	}
	RasterizerCanvasDummy::draw = nullptr;
	book.making = nullptr;
}
