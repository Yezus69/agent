// The 3D picture: which triangle is seen at every dot is found first, then every dot is coloured once, sixteen at a time.
#include "look.h"
#include "simd.h"
#include "soft.h"
#include "texture.h"

#include "core/config/engine.h"
#include "scene/3d/skeleton_3d.h"
#include "scene/main/scene_tree.h"
#include "scene/main/window.h"
#include "servers/rendering/dummy/rasterizer_scene_dummy.h"
#include "servers/rendering/dummy/storage/light_storage.h"
#include "servers/rendering/dummy/storage/material_storage.h"
#include "servers/rendering/dummy/storage/mesh_storage.h"
#include "servers/rendering/dummy/storage/texture_storage.h"
#include "servers/rendering/renderer_scene_cull.h"
#include "servers/rendering/renderer_viewport.h"
#include "servers/rendering/rendering_server_globals.h"

#include <string.h>
#include <algorithm>

using namespace RendererDummy;
typedef RendererSceneCull Cull;

namespace {

struct Sun {
	float way[3]; // to where it stands
	float light[3];
};

struct Lamp {
	float where[3]; // in the world; everything else as the eye sees it
	float at[3], reach, light[3], fade;
	float way[3], narrow, rim; // of a cone; narrow < -1: shines all round
	uint32_t layers; // it shines on
};

struct Thing { // one surface of one thing, with all that is needed to draw it
	const SoftSurface *surface;
	const SoftLook *look, *over[2]; // over: shells of light on the same corners
	const float *bones;
	const Cull::Instance *who;
	const float *box; // where in the world it can be, however its bones lie
	const float *tint, *custom; // of one of many
	int number;
	float model[12];
	float size; // how much the model makes it larger
	float near_, far_;
	uint32_t first, end; // its triangles
	uint8_t kind; // SoftLook::SOLID and so on
	bool mirrored, waves, fronts; // fronts: only where it shows its front
	float veil; // 1: fully there
	uint64_t lamps; // a bit for each lamp that reaches its box
};

struct Group { // what one surface of a thing, or of many that are alike, has in common
	const SoftSurface *surface;
	const SoftLook *look, *over[2];
	const float *bones;
	const Cull::Instance *who;
	const float *box;
	const float *rows; // where each of many stands, and its colours; nullptr: just one thing
	uint32_t stride;
	uint8_t kind;
	bool colors, custom;
	bool waves; // a shader moves its corners about; what lies over a body goes by the body, so that both have the same form
	float veil;
	float model[12];
};

struct Job { // one of a group, waiting to be drawn: there are thousands, so it is small
	uint64_t lamps;
	uint32_t group;
	int number;
	float near_, far_, size;
	uint32_t first, end;
	bool mirrored, simple; // simple: it is drawn in a coarser form
};

struct Span { // the dots whose middle a box may cover, and how near it comes
	int x0, x1, y0, y1;
	float near_;
	uint32_t patch;
};

struct Place { // a patch that is in the picture
	const SoftPatch *patch;
	uint32_t vertex;
};

static const uint32_t NOBODY = 0xFFFFFFFF, VERTICES = 400000, TRIANGLES = 400000, PLACES = 32768, JOBS = 32768, GROUPS = 8192;

static const int DARK = 512; // the sun's picture is at most so many dots wide

// everything that is needed for one picture, somewhere in memory all games share
struct Room {
	alignas(64) float work[SOFT_WORK]; // of the shader that runs
	alignas(64) float carried[SOFT_LINKS][SOFT_BATCH]; // from the corners of a patch to its dots
	alignas(64) uint32_t dot[SOFT_BATCH + 16]; // waiting for their colour: line << 16 | column
	alignas(64) float glow[6][SOFT_BATCH];
	alignas(64) Job job[JOBS];
	alignas(64) Group group[GROUPS];
	alignas(64) uint32_t order[3][JOBS]; // of the jobs
	Place place[PLACES];
	Span span[PLACES];
	alignas(64) float sx[VERTICES + 64], sy[VERTICES + 64], iw[VERTICES + 64];
	uint32_t triangle[TRIANGLES + 16]; // place << 8 | number in the patch
	uint32_t count[TRIANGLES + 16];
	uint32_t list[(SOFT_WIDE + 32) * SOFT_HIGH];
	uint32_t run_who[SOFT_WIDE * SOFT_HIGH + 16], run_begin[SOFT_WIDE * SOFT_HIGH + 17]; // dots side by side that show the same triangle
	alignas(64) float dark[(DARK + 16) * DARK];
	alignas(64) float asked[2][DARK / 4 * (DARK / 4 + 16)]; // for every four by four dots of it: how far from the sun somebody asks
	alignas(64) float plane[1]; // depth, who, red, green, blue, three to spare, a copy of the colours
};
static_assert(sizeof(Room) + 11 * 4 * (SOFT_WIDE + 16) * SOFT_HIGH <= SOFT_CANVAS);

struct Sheet { // what triangles are laid on
	int wide, high, stride;
	float *depth; // larger is nearer
	uint32_t *who;
};

struct Frame {
	int wide, high, stride, dots;
	Sheet sheet;
	Room *room;
	float *depth, *paint[3], *copy[3];
	uint32_t *who;
	uint32_t vertices, triangles, places, jobs, groups;
	float eye[3], look[3]; // where the camera is and looks
	float ray[3][3]; // place = eye + distance * (ray0 * x + ray1 * y + ray2)
	float screen[3][4]; // world -> x * w, y * w, w
	float near_, far_, lod;
	float view[12]; // world -> before the eye
	float up[3]; // where the world's up is before the eye
	float given[G_OWN + 512];
	uint32_t number;
	SoftPlanes planes;
	Sun sun[4];
	float sky_sun[8]; // the first of them for the sky: way in the world, colour, energy, size
	int suns, dark; // the one that throws shadows, -1: none
	float from[3][4], grain, veil, shadow_reach; // a place before the eye -> the sun's picture; metres under a dot there; how dark a shadow is
	Sheet shadow;
	Lamp lamp[512];
	alignas(64) float lamp_at[4][64]; // the same side by side: x, y, z, the square of its reach
	uint64_t choosy; // those that do not shine on every layer
	int lamps;
	struct {
		const float *bones;
		float near_, size;
	} pose[16];
	int poses;
	float ambient[3][3]; // from above, from the sides, from below
	float background[3];
	const SoftLook *sky;
	float sky_power;
	bool fog;
	int fog_mode;
	float fog_color[3], fog_density, fog_begin, fog_end, fog_curve, fog_height, fog_height_density, fog_sky;
	int tone;
	float exposure, white, agx[4];
	bool adjust;
	float brightness, contrast, saturation;
};
static Frame f;

static inline float within(float a, float p_low, float p_high) { // p_low too where it is no number at all
	return _mm_cvtss_f32(_mm_min_ss(_mm_max_ss(_mm_set_ss(a), _mm_set_ss(p_low)), _mm_set_ss(p_high)));
}

// Sends for memory that will soon be needed: with many games on one processor most of the time goes by waiting for it.
static inline void send_for(const void *p_what, int p_bytes = 64) {
	for (int i = 0; i < p_bytes; i += 64) {
		__builtin_prefetch((const char *)p_what + i);
	}
}

// ---- the place in the world ----------------------------------------------------------------------------------------------
static inline void multiply(const float *a, const float *b, float *r) { // three rows of four
	V m = _mm512_maskz_loadu_ps(0x0FFF, a), row[3];
	for (int k = 0; k < 3; k++) {
		row[k] = _mm512_broadcast_f32x4(_mm_loadu_ps(b + 4 * k));
	}
	V sum = mad(_mm512_permute_ps(m, 0x00), row[0], _mm512_maskz_mov_ps(0x0888, m));
	sum = mad(_mm512_permute_ps(m, 0x55), row[1], sum);
	sum = mad(_mm512_permute_ps(m, 0xAA), row[2], sum);
	_mm512_mask_storeu_ps(r, 0x0FFF, sum);
}

static void rows_of(const Transform3D &p_from, float *r_to) {
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			r_to[4 * i + j] = p_from.basis.rows[i][j];
		}
		r_to[4 * i + 3] = p_from.origin[i];
	}
}

static inline void places_of(const SoftSurface *s, const SoftRows &r, uint32_t i, const uint8_t *which, V r_to[3]) { // sixteen places as they were made, or those of sixteen corners
	const uint16_t *from[3] = { r.x, r.y, r.z };
	for (int k = 0; k < 3; k++) {
		__m256i at;
		if (which) {
			__m512i all = _mm512_castsi256_si512(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(which + i))));
			at = _mm512_castsi512_si256(_mm512_permutex2var_epi16(_mm512_loadu_si512(from[k]), all, _mm512_loadu_si512(from[k] + 32)));
		} else {
			at = _mm256_loadu_si256((const __m256i *)(from[k] + i));
		}
		r_to[k] = mad(_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(at)), set1(s->step[k]), set1(s->low[k]));
	}
}

static inline void normals_of(const SoftRows &r, uint32_t i, V r_to[3]) {
	auto wide = [&](const int8_t *from) { return mul(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(from + i)))), set1(1 / 127.0f)); };
	V x = wide(r.nx), y = wide(r.ny), z = sub(sub(set1(1), vabs(x)), vabs(y)), t = vmax(sub(zero(), z), zero());
	x = add(x, pick(ge(x, zero()), sub(zero(), t), t));
	y = add(y, pick(ge(y, zero()), sub(zero(), t), t));
	V one = rsqrt(mad(x, x, mad(y, y, mul(z, z))));
	r_to[0] = mul(x, one);
	r_to[1] = mul(y, one);
	r_to[2] = mul(z, one);
}

// What up to four bones do to each of sixteen places, or corners: three rows of four. The bones lie `apart` numbers from each other.
static inline void bent(const SoftRows &r, uint32_t full, uint32_t i, const uint8_t *which, const float *bones, int apart, V r_rows[16]) {
	alignas(64) float share[4][16];
	alignas(16) uint8_t bone[4][16];
	int many = 1;
	auto sixteen = [&](const uint8_t *from) {
		if (!which) {
			return _mm_loadu_si128((const __m128i *)(from + i));
		}
		alignas(16) uint8_t all[16];
		for (int c = 0; c < 16; c++) {
			all[c] = from[which[i + c]];
		}
		return _mm_load_si128((const __m128i *)all);
	};
	for (int k = 0; k < 4; k++) {
		__m128i w = sixteen(r.weight + full * k);
		_mm512_store_ps(share[k], mul(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(w)), set1(1 / 255.0f)));
		_mm_store_si128((__m128i *)bone[k], _mm_maskz_mov_epi8(_mm_test_epi8_mask(w, w), sixteen(r.bone + full * k)));
		many = _mm_testz_si128(w, w) ? many : k + 1;
	}
	for (int c = 0; c < 16; c++) {
		V m = mul(_mm512_maskz_loadu_ps(0xFFF, bones + apart * bone[0][c]), set1(share[0][c]));
		for (int k = 1; k < many; k++) {
			m = mad(_mm512_maskz_loadu_ps(0xFFF, bones + apart * bone[k][c]), set1(share[k][c]), m);
		}
		r_rows[c] = m;
	}
}

// Every corner by its own rows; w is 1 for a place and 0 for a way.
static inline void carried_by(const V p_rows[16], V p_to[3], float w) {
	V xy = _mm512_unpacklo_ps(p_to[0], p_to[1]), xy_ = _mm512_unpackhi_ps(p_to[0], p_to[1]), zw = _mm512_unpacklo_ps(p_to[2], set1(w)), zw_ = _mm512_unpackhi_ps(p_to[2], set1(w));
#define PAIRS(OP, A, B) _mm512_castpd_ps(OP(_mm512_castps_pd(A), _mm512_castps_pd(B)))
	alignas(64) float place[4][16];
	_mm512_store_ps(place[0], PAIRS(_mm512_unpacklo_pd, xy, zw));
	_mm512_store_ps(place[1], PAIRS(_mm512_unpackhi_pd, xy, zw));
	_mm512_store_ps(place[2], PAIRS(_mm512_unpacklo_pd, xy_, zw_));
	_mm512_store_ps(place[3], PAIRS(_mm512_unpackhi_pd, xy_, zw_));
	V sum[4];
	for (int g = 0; g < 4; g++) {
		V q[4];
		for (int c = 0; c < 4; c++) {
			q[c] = mul(p_rows[4 * g + c], _mm512_broadcast_f32x4(_mm_load_ps(place[c] + 4 * g)));
		}
		V a = add(_mm512_unpacklo_ps(q[0], q[1]), _mm512_unpackhi_ps(q[0], q[1])), b = add(_mm512_unpacklo_ps(q[2], q[3]), _mm512_unpackhi_ps(q[2], q[3]));
		sum[g] = add(PAIRS(_mm512_unpacklo_pd, a, b), PAIRS(_mm512_unpackhi_pd, a, b));
	}
	V a = _mm512_shuffle_f32x4(sum[0], sum[1], 0x44), b = _mm512_shuffle_f32x4(sum[2], sum[3], 0x44);
	p_to[0] = _mm512_shuffle_f32x4(a, b, 0x88);
	p_to[1] = _mm512_shuffle_f32x4(a, b, 0xDD);
	p_to[2] = _mm512_shuffle_f32x4(_mm512_shuffle_f32x4(sum[0], sum[1], 0xEE), _mm512_shuffle_f32x4(sum[2], sum[3], 0xEE), 0x88);
#undef PAIRS
}

// The places of a patch on the screen. bone_rows: sixteen numbers for each bone, nullptr: nothing bends it.
// FLAT: as the sun sees it, without getting smaller far away.
template <bool FLAT>
static void project(const SoftSurface *s, const SoftRows &r, uint32_t n, const float *m, const float *bone_rows, uint32_t to) {
	Room *o = f.room;
	for (uint32_t i = 0; i < n; i += 16) {
		V p[3], at[3];
		places_of(s, r, i, nullptr, p);
		if (bone_rows) {
			V rows[16];
			bent(r, (n + 15) & ~15u, i, nullptr, bone_rows, 16, rows);
			carried_by(rows, p, 1);
		}
		for (int k = 0; k < 3; k++) {
			at[k] = bone_rows ? p[k] : mad(set1(m[4 * k]), p[0], mad(set1(m[4 * k + 1]), p[1], mad(set1(m[4 * k + 2]), p[2], set1(m[4 * k + 3]))));
		}
		V one = FLAT ? set1(1) : div(set1(1), at[2]);
		_mm512_storeu_ps(o->sx + to + i, mul(at[0], one));
		_mm512_storeu_ps(o->sy + to + i, mul(at[1], one));
		_mm512_storeu_ps(o->iw + to + i, FLAT ? at[2] : one);
	}
}

// ---- which triangle is seen where ------------------------------------------------------------------------------------------
struct Flat { // three numbers that are linear over the screen
	float x, y, c;
};

static inline Flat over(const float *p, const float *q, const float *r, float a, float b, float c, float inverse) { // a at p, b at q, c at r
	float x1 = q[0] - p[0], y1 = q[1] - p[1], x2 = r[0] - p[0], y2 = r[1] - p[1];
	b -= a;
	c -= a;
	Flat o;
	o.x = (b * y2 - c * y1) * inverse;
	o.y = (c * x1 - b * x2) * inverse;
	o.c = a - o.x * p[0] - o.y * p[1];
	return o;
}

static inline V at(const Flat &p, V x, V y) {
	return mad(set1(p.x), x, mad(set1(p.y), y, set1(p.c)));
}

struct Three { // corners of a triangle on the screen: x, y, 1/w
	float p[3][3];
};

// The triangles that may cover a dot, all looked at sixteen together. Their corners lie before the eye.
struct Sift {
	alignas(64) float flat[4][3][208]; // each linear over the screen: three that are positive inside, and the nearness
	alignas(64) int32_t x0[208], x1[208], y0[208], y1[208], which[208]; // the dots whose middle it may cover
	int many;
};

// A row of numbers, of which sixteen at any place are looked up: in registers as long as it is short.
template <int SIZE>
struct Shelf {
	V a, b, c, d;
	const float *from;
	inline explicit Shelf(const float *p_from) {
		from = p_from;
		if (SIZE <= 64) {
			a = _mm512_loadu_ps(from);
			b = _mm512_loadu_ps(from + 16);
		}
		if (SIZE == 64) {
			c = _mm512_loadu_ps(from + 32);
			d = _mm512_loadu_ps(from + 48);
		}
	}
	inline V at(I i, M p_far) const { // p_far: where i is 32 and more
		return SIZE > 64 ? _mm512_i32gather_ps(i, from, 4) : SIZE == 64 ? _mm512_mask_blend_ps(p_far, _mm512_permutex2var_ps(a, i, b), _mm512_permutex2var_ps(c, i, d)) : _mm512_permutex2var_ps(a, i, b);
	}
};

template <int SIZE>
static void sift_(const uint8_t *p_a, const uint8_t *p_b, const uint8_t *p_c, int p_triangles, const float *p_sx, const float *p_sy, const float *p_iw, int keep, const Sheet &sheet, Sift &o) {
	V right = set1(sheet.wide - 1), down = set1(sheet.high - 1), half = set1(0.5f);
	const Shelf<SIZE> sx(p_sx), sy(p_sy), iw(p_iw);
	o.many = 0;
	for (int t = 0; t < p_triangles; t += 16) {
		I corner[3];
		M high[3];
		V x[3], y[3];
		for (int i = 0; i < 3; i++) {
			corner[i] = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)((i == 0 ? p_a : i == 1 ? p_b : p_c) + t)));
			high[i] = _mm512_test_epi32_mask(corner[i], seti(32));
			x[i] = sx.at(corner[i], high[i]);
			y[i] = sy.at(corner[i], high[i]);
		}
		V area = sub(mul(sub(x[1], x[0]), sub(y[2], y[0])), mul(sub(x[2], x[0]), sub(y[1], y[0])));
		M on = first(p_triangles - t) & (keep > 0 ? gt(area, zero()) : keep < 0 ? lt(area, zero()) : _mm512_cmp_ps_mask(area, zero(), _CMP_NEQ_OQ));
		V x0 = vmax(_mm512_roundscale_ps(sub(vmin(x[0], vmin(x[1], x[2])), half), _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC), zero()), x1 = vmin(vfloor(sub(vmax(x[0], vmax(x[1], x[2])), half)), right);
		V y0 = vmax(_mm512_roundscale_ps(sub(vmin(y[0], vmin(y[1], y[2])), half), _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC), zero()), y1 = vmin(vfloor(sub(vmax(y[0], vmax(y[1], y[2])), half)), down);
		on &= le(x0, x1) & le(y0, y1);
		if (!on) {
			continue;
		}
		V flat[4][3], u = add(x0, half), v = add(y0, half), u1 = add(x1, half), v1 = add(y1, half);
		M in[4] = { on, on, on, on }, right_way = lt(area, zero()); // the dots at the corners of its box
		for (int i = 0; i < 3; i++) {
			int j = (i + 1) % 3;
			M turn = gt(y[i], y[j]) | (_mm512_cmp_ps_mask(y[i], y[j], _CMP_EQ_OQ) & gt(x[i], x[j])); // the same numbers, but for the sign, for both triangles that share it
			V ax = pick(turn, x[j], x[i]), ay = pick(turn, y[j], y[i]), bx = pick(turn, x[i], x[j]), by = pick(turn, y[i], y[j]);
			V dx = sub(by, ay), dy = sub(ax, bx), c = mad(dx, ax, mul(dy, ay)), sign = pick(turn ^ right_way, set1(1), set1(-1));
			flat[i][0] = mul(dx, sign);
			flat[i][1] = mul(dy, sign);
			flat[i][2] = mul(c, sub(zero(), sign));
			V left = mad(flat[i][0], u, flat[i][2]), right_ = mad(flat[i][0], u1, flat[i][2]);
			in[0] &= ge(mad(flat[i][1], v, left), zero());
			in[1] &= ge(mad(flat[i][1], v, right_), zero());
			in[2] &= ge(mad(flat[i][1], v1, left), zero());
			in[3] &= ge(mad(flat[i][1], v1, right_), zero());
		}
		on &= in[0] | in[1] | in[2] | in[3] | gt(sub(x1, x0), set1(1)) | gt(sub(y1, y0), set1(1)); // a box of two by two dots at most has no others
		V z[3], one = div(set1(1), area);
		for (int i = 0; i < 3; i++) {
			z[i] = iw.at(corner[i], high[i]);
		}
		V b = sub(z[1], z[0]), c = sub(z[2], z[0]);
		flat[3][0] = mul(sub(mul(b, sub(y[2], y[0])), mul(c, sub(y[1], y[0]))), one);
		flat[3][1] = mul(sub(mul(c, sub(x[1], x[0])), mul(b, sub(x[2], x[0]))), one);
		flat[3][2] = nmad(flat[3][1], y[0], nmad(flat[3][0], x[0], z[0]));
		for (int i = 0; i < 4; i++) {
			for (int j = 0; j < 3; j++) {
				_mm512_storeu_ps(o.flat[i][j] + o.many, _mm512_maskz_compress_ps(on, flat[i][j]));
			}
		}
		auto keep_ = [&](int32_t *to, I a) { _mm512_storeu_si512(to + o.many, _mm512_maskz_compress_epi32(on, a)); };
		keep_(o.x0, _mm512_cvttps_epi32(x0));
		keep_(o.x1, _mm512_cvttps_epi32(x1));
		keep_(o.y0, _mm512_cvttps_epi32(y0));
		keep_(o.y1, _mm512_cvttps_epi32(y1));
		keep_(o.which, _mm512_add_epi32(seti(t), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)));
		o.many += __builtin_popcount(on);
	}
}

static inline void sift(const uint8_t *p_a, const uint8_t *p_b, const uint8_t *p_c, int p_triangles, const float *p_sx, const float *p_sy, const float *p_iw, uint32_t p_corners, int keep, const Sheet &sheet, Sift &o) {
	(p_corners <= 32 ? sift_<32> : p_corners <= 64 ? sift_<64> : sift_<256>)(p_a, p_b, p_c, p_triangles, p_sx, p_sy, p_iw, keep, sheet, o);
}

// Goes over the dots of a triangle sixteen by sixteen: do_(line, column, those inside, how near they are).
template <class F>
static inline void over_dots(const Sift &s, int t, F do_) {
	V x[4], y[4], c[4];
	for (int i = 0; i < 4; i++) {
		x[i] = set1(s.flat[i][0][t]);
		y[i] = set1(s.flat[i][1][t]);
		c[i] = set1(s.flat[i][2][t]);
	}
	if (s.x1[t] - s.x0[t] > 15 && s.y1[t] > s.y0[t]) { // wide: where each line enters it and leaves it is found first, for sixteen lines together
		for (int top = s.y0[t]; top <= s.y1[t]; top += 16) {
			V yy = add(ramp(), set1(top + 0.5f)), from = set1(s.x0[t]), to = set1(s.x1[t]);
			for (int i = 0; i < 3; i++) {
				float slope = s.flat[i][0][t];
				auto in = [&](V p_column) { return ge(mad(y[i], yy, mad(x[i], add(p_column, set1(0.5f)), c[i])), zero()); };
				if (slope == 0) {
					to = pick(in(from), to, set1(-1));
					continue;
				}
				// nearly there; then to where the very sums say that are done dot by dot, so that neighbours fit
				V edge = nmad(mad(y[i], yy, c[i]), set1(1 / slope), set1(-0.5f)), one = set1(slope > 0 ? 1 : -1);
				edge = vmin(vmax(edge, set1(-8)), set1(SOFT_WIDE + 8));
				edge = slope > 0 ? _mm512_roundscale_ps(edge, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC) : vfloor(edge);
				for (M more; (more = in(sub(edge, one)) & gt(edge, set1(-9)) & lt(edge, set1(SOFT_WIDE + 9)));) {
					edge = _mm512_mask_sub_ps(edge, more, edge, one);
				}
				for (M less; (less = ~in(edge) & gt(edge, set1(-9)) & lt(edge, set1(SOFT_WIDE + 9)));) {
					edge = _mm512_mask_add_ps(edge, less, edge, one);
				}
				if (slope > 0) {
					from = vmax(from, edge);
				} else {
					to = vmin(to, edge);
				}
			}
			alignas(64) int32_t begin[16], end[16];
			_mm512_store_si512(begin, _mm512_cvttps_epi32(from));
			_mm512_store_si512(end, _mm512_cvttps_epi32(to));
			for (int line = top; line <= MIN(top + 15, s.y1[t]); line++) {
				int last = end[line - top];
				for (int column = begin[line - top]; column <= last; column += 16) {
					do_(line, column, first(last - column + 1), mad(y[3], set1(line + 0.5f), mad(x[3], add(ramp(), set1(column + 0.5f)), c[3])));
				}
			}
		}
		return;
	}
	for (int column = s.x0[t]; column <= s.x1[t]; column += 16) {
		V xx = add(ramp(), set1(column + 0.5f)), a[4];
		for (int i = 0; i < 4; i++) {
			a[i] = mad(x[i], xx, c[i]);
		}
		M wide = first(s.x1[t] - column + 1);
		for (int line = s.y0[t]; line <= s.y1[t]; line++) {
			V yy = set1(line + 0.5f);
			M in = wide & ge(mad(y[0], yy, a[0]), zero()) & ge(mad(y[1], yy, a[1]), zero()) & ge(mad(y[2], yy, a[2]), zero());
			if (in) {
				do_(line, column, in, mad(y[3], yy, a[3]));
			}
		}
	}
}

// Most triangles are small: four lines of four dots at once. Counted in the same order as above, so that neighbours fit.
static inline bool is_small(const Sift &s, int t) { return s.x1[t] - s.x0[t] < 4 && s.y1[t] - s.y0[t] < 4; }

static inline M small(const Sift &s, int t, V &r_near) {
	V x = add(_mm512_setr_ps(0.5f, 1.5f, 2.5f, 3.5f, 0.5f, 1.5f, 2.5f, 3.5f, 0.5f, 1.5f, 2.5f, 3.5f, 0.5f, 1.5f, 2.5f, 3.5f), set1(s.x0[t]));
	V y = add(_mm512_setr_ps(0.5f, 0.5f, 0.5f, 0.5f, 1.5f, 1.5f, 1.5f, 1.5f, 2.5f, 2.5f, 2.5f, 2.5f, 3.5f, 3.5f, 3.5f, 3.5f), set1(s.y0[t]));
	auto at = [&](int i) { return mad(set1(s.flat[i][1][t]), y, mad(set1(s.flat[i][0][t]), x, set1(s.flat[i][2][t]))); };
	M in = 0x1111 * ((2 << (s.x1[t] - s.x0[t])) - 1) & ((1 << 4 * (s.y1[t] - s.y0[t] + 1)) - 1);
	in = _mm512_mask_cmp_ps_mask(in, at(0), zero(), _CMP_GE_OQ);
	in = _mm512_mask_cmp_ps_mask(in, at(1), zero(), _CMP_GE_OQ);
	in = _mm512_mask_cmp_ps_mask(in, at(2), zero(), _CMP_GE_OQ);
	r_near = at(3);
	return in;
}

static inline V four_lines(const float *from, int stride) {
	V a = _mm512_castps128_ps512(_mm_loadu_ps(from));
	a = _mm512_insertf32x4(a, _mm_loadu_ps(from + stride), 1);
	a = _mm512_insertf32x4(a, _mm_loadu_ps(from + 2 * stride), 2);
	return _mm512_insertf32x4(a, _mm_loadu_ps(from + 3 * stride), 3);
}

static inline void lay_four(float *to, int stride, M on, V a) {
	_mm_mask_storeu_ps(to, on & 15, _mm512_castps512_ps128(a));
	_mm_mask_storeu_ps(to + stride, on >> 4 & 15, _mm512_extractf32x4_ps(a, 1));
	_mm_mask_storeu_ps(to + 2 * stride, on >> 8 & 15, _mm512_extractf32x4_ps(a, 2));
	_mm_mask_storeu_ps(to + 3 * stride, on >> 12, _mm512_extractf32x4_ps(a, 3));
}

// Whether any dot of it is nearer than what was there.
template <bool NAMED>
static bool raster(const Sift &s, int t, const Sheet &sheet, uint32_t name) {
	V name_ = _mm512_castsi512_ps(seti(name));
	if (is_small(s, t)) {
		V z;
		M in = small(s, t, z);
		int at = s.y0[t] * sheet.stride + s.x0[t];
		in = _mm512_mask_cmp_ps_mask(in, z, four_lines(sheet.depth + at, sheet.stride), _CMP_GT_OQ);
		if (in) {
			lay_four(sheet.depth + at, sheet.stride, in, z);
			if (NAMED) {
				lay_four((float *)sheet.who + at, sheet.stride, in, name_);
			}
		}
		return in;
	}
	M any = 0;
	over_dots(s, t, [&](int line, int column, M in, V z) {
		float *depth = sheet.depth + line * sheet.stride + column;
		in = _mm512_mask_cmp_ps_mask(in, z, _mm512_loadu_ps(depth), _CMP_GT_OQ);
		any |= in;
		_mm512_mask_storeu_ps(depth, in, z);
		if (NAMED) {
			_mm512_mask_storeu_ps(sheet.who + line * sheet.stride + column, in, name_);
		}
	});
	return any;
}

static inline V foggy(const V p[3]) { // how much of what is there before the eye the fog hides
	V far = vsqrt(mad(p[0], p[0], mad(p[1], p[1], mul(p[2], p[2])))), fog;
	if (f.fog_mode == RSE::ENV_FOG_MODE_DEPTH) {
		V a = clamp01(mul(sub(far, set1(f.fog_begin)), set1(1 / MAX(f.fog_end - f.fog_begin, 0.001f))));
		a = mul(mul(a, a), nmad(set1(2), a, set1(3)));
		fog = mul(f.fog_curve == 1 ? a : vpow(a, set1(f.fog_curve)), set1(f.fog_density));
	} else {
		fog = sub(set1(1), vexp(mul(far, set1(-f.fog_density))));
	}
	if (fabsf(f.fog_height_density) >= 0.0001f) {
		V y = mad(p[0], set1(f.up[0]), mad(p[1], set1(f.up[1]), mad(p[2], set1(f.up[2]), set1(f.eye[1] - f.fog_height))));
		fog = vmax(fog, sub(set1(1), vexp(vmin(mul(y, set1(f.fog_height_density)), zero()))));
	}
	return fog;
}

// ---- colour ----------------------------------------------------------------------------------------------------------------
static SoftRun running; // the shader of the thing being coloured
static int waiting = 0; // dots of it
static const SoftLook *worn = nullptr; // whose numbers lie in the working memory
// What the shader of this thing may ask for. p_like: the thing before it wears the same.
static void begin(const Thing &job, bool p_like = false) {
	const SoftLook &l = *job.look;
	p_like |= worn == &l;
	if (p_like && !l.fill.code->asks_thing && l.own.is_empty()) {
		return;
	}
	worn = &l;
	float *g = f.given;
	const float *m = job.model;
	float n[9], seen[12];
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			int a = (i + 1) % 3, b = (i + 2) % 3, c = (j + 1) % 3, d = (j + 2) % 3;
			n[3 * i + j] = m[4 * a + c] * m[4 * b + d] - m[4 * a + d] * m[4 * b + c];
		}
	}
	float whole = m[0] * n[0] + m[1] * n[1] + m[2] * n[2];
	whole = whole != 0 ? 1 / whole : 0;
	multiply(f.view, m, seen);
	for (int i = 0; i < 4; i++) {
		for (int j = 0; j < 3; j++) {
			g[G_MODEL + 4 * i + j] = m[4 * j + i];
			g[G_MODELVIEW + 4 * i + j] = seen[4 * j + i];
			if (i < 3) {
				g[G_MODEL_NORMAL + 3 * i + j] = n[3 * j + i] * whole;
				g[G_MODELVIEW_NORMAL + 3 * i + j] = (f.view[4 * j] * n[i] + f.view[4 * j + 1] * n[3 + i] + f.view[4 * j + 2] * n[6 + i]) * whole;
			}
		}
	}
	for (int i = 0; i < 4; i++) {
		g[G_CUSTOM + i] = job.custom ? job.custom[i] : 0;
	}
	g[G_ID] = job.number;
	if (p_like && l.own.is_empty()) {
		soft_prepare(l.fill.code, running, g, true);
		return;
	}
	memcpy(g + G_OWN, l.fill.values.ptr(), l.fill.values.size() * 4);
	for (const SoftLook::Own &o : l.own) {
		Variant v = job.who->instance_uniforms.get(o.name);
		if (v.get_type() != Variant::NIL) {
			soft_spell(v, o.type, o.color, (uint32_t *)g + G_OWN + o.slot);
		}
	}
	running = { f.room->work, l.fill.pictures.ptr(), &f.planes, f.depth, g };
	soft_prepare(l.fill.code, running, g);
	waiting = 0;
}

// Lays out what the corners of a patch bring with them.
static void bring(const Thing &job, const SoftRows &r, const SoftPatch &p) {
	const SoftSurface *s = job.surface;
	const SoftCode *code = job.look->fill.code;
	float *in = running.work + code->same * 16;
	auto wanted = [&](int k, int many) { return (code->needs >> k & ((1ull << many) - 1)) != 0; };
	auto keep = [&](int k, uint32_t i, V a) { _mm512_storeu_ps(in + k * SOFT_BATCH + i, a); };
	bool place = wanted(IN_PLACE, 3), normal = wanted(IN_NORMAL, 3);
#define WIDE(A) _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)((A) + i))))
	for (uint32_t i = 0; i < p.corners; i += 16) {
		V at[3], way[3], rows[16];
		places_of(s, r, i, r.which, at);
		normals_of(r, i, way);
		if (job.bones && (place || normal)) {
			bent(r, (p.places + 15) & ~15u, i, r.which, job.bones, 12, rows);
			carried_by(rows, at, 1);
			carried_by(rows, way, 0);
		}
		for (int k = 0; k < 3 && place; k++) {
			keep(IN_PLACE + k, i, at[k]);
		}
		for (int k = 0; k < 3 && normal; k++) {
			keep(IN_NORMAL + k, i, way[k]);
		}
		if (wanted(IN_UV, 2)) {
			keep(IN_UV, i, r.u ? mad(WIDE(r.u), set1(s->uv_step[0]), set1(s->uv_low[0])) : zero());
			keep(IN_UV + 1, i, r.u ? mad(WIDE(r.v), set1(s->uv_step[1]), set1(s->uv_low[1])) : zero());
		}
		if (wanted(IN_UV2, 2)) {
			keep(IN_UV2, i, r.u2 ? mad(WIDE(r.u2), set1(s->uv_step[2]), set1(s->uv_low[2])) : zero());
			keep(IN_UV2 + 1, i, r.u2 ? mad(WIDE(r.v2), set1(s->uv_step[3]), set1(s->uv_low[3])) : zero());
		}
		if (wanted(IN_COLOR, 4)) {
			I c = r.color ? _mm512_loadu_si512(r.color + i) : seti(-1);
			for (int k = 0; k < 4; k++) {
				keep(IN_COLOR + k, i, mul(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(c, 8 * k), seti(255))), set1((job.tint ? job.tint[k] : 1) / 255)));
			}
		}
		for (int k = 0; k < 4 && wanted(IN_CUSTOM, 4); k++) {
			keep(IN_CUSTOM + k, i, r.custom[k] ? _mm512_loadu_ps(r.custom[k] + i) : zero());
		}
		if (wanted(IN_NUMBER, 1)) {
			keep(IN_NUMBER, i, add(ramp(), set1(i)));
		}
	}
#undef WIDE
}

static inline V from(const SoftOperand &o, int i) { return _mm512_loadu_ps(running.work + o.at + (i & o.step)); }

static void carry(const Thing &job, const SoftRows &r, const SoftPatch &p) {
	const SoftCode *code = job.look->fill.code;
	if (code->links.is_empty()) {
		return;
	}
	bring(job, r, p);
	soft_run(code->corner, code, running, p.corners);
	for (uint32_t l = 0; l < code->links.size(); l++) {
		for (uint32_t i = 0; i < p.corners; i += 16) {
			_mm512_storeu_ps(f.room->carried[l] + i, from(code->links[l], i));
		}
	}
}

static inline V soft_sky(V up, int k) { // of the soft light: from above, from the sides, from below
	return add(set1(f.ambient[1][k]), mad(vmax(up, zero()), set1(f.ambient[0][k] - f.ambient[1][k]), mul(vmax(sub(zero(), up), zero()), set1(f.ambient[2][k] - f.ambient[1][k]))));
}

// How much of the sun gets to these places before the eye, whose faces look along n.
static V sunlit(const V p[3], const V n[3]) {
	V q[3];
	for (int k = 0; k < 3; k++) {
		q[k] = set1(f.from[k][3]);
		for (int j = 0; j < 3; j++) {
			q[k] = mad(set1(f.from[k][j]), mad(n[j], set1(1.3f * f.grain), p[j]), q[k]); // a little before its face, so that it does not lie in its own shadow
		}
	}
	V x = sub(q[0], set1(0.5f)), y = sub(q[1], set1(0.5f)), x0 = vfloor(x), y0 = vfloor(y), last = set1(f.shadow.wide - 1);
	M in = ge(x, zero()) & ge(y, zero()) & lt(x, last) & lt(y, last);
	if (!in) {
		return set1(1);
	}
	x = sub(x, x0);
	y = sub(y, y0);
	I at = _mm512_add_epi32(_mm512_mullo_epi32(_mm512_cvttps_epi32(y0), seti(f.shadow.stride)), _mm512_cvttps_epi32(x0));
	V z = add(q[2], set1(0.6f * f.grain));
	auto free_ = [&](int off) { return _mm512_maskz_mov_ps(ge(z, _mm512_mask_i32gather_ps(zero(), in, _mm512_add_epi32(at, seti(off)), f.shadow.depth, 4)), set1(1)); };
	V open = lerp(lerp(free_(0), free_(1), x), lerp(free_(f.shadow.stride), free_(f.shadow.stride + 1), x), y);
	return pick(in, nmad(sub(set1(1), open), set1(f.veil), set1(1)), set1(1));
}

static void shade(const Thing &job) {
	int many = waiting;
	waiting = 0;
	if (!many) {
		return;
	}
	const SoftLook &l = *job.look;
	const SoftCode *code = l.fill.code;
	const float *in = running.work + code->same * 16;
	soft_run(code->dot, code, running, many);
	auto input = [&](int k, int i) { return _mm512_loadu_ps(in + k * SOFT_BATCH + i); };
	auto eye = [&](int i, V p[3]) {
		V w = input(IN_W, i);
		p[0] = mul(mad(input(IN_X, i), set1(f.given[G_RAY]), set1(f.given[G_RAY + 1])), w);
		p[1] = mul(mad(input(IN_Y, i), set1(f.given[G_RAY + 2]), set1(f.given[G_RAY + 3])), w);
		p[2] = sub(zero(), w);
	};
	float(*sum)[SOFT_BATCH] = f.room->glow; // light that falls on it, and what shines back
	bool shines = !code->constant[OUT_ROUGHNESS] || code->value[OUT_ROUGHNESS] < 0.6f || !code->constant[OUT_METALLIC] || code->value[OUT_METALLIC] > 0.2f;
	if (!l.plain) {
		for (int i = 0; i < many; i += 16) {
			V n[3] = { from(code->out[OUT_NORMAL], i), from(code->out[OUT_NORMAL + 1], i), from(code->out[OUT_NORMAL + 2], i) };
			V up = mad(n[0], set1(f.up[0]), mad(n[1], set1(f.up[1]), mul(n[2], set1(f.up[2])))), shade_ = from(code->out[OUT_SHADE], i), back = up;
			if (shines) {
				V p[3];
				eye(i, p);
				V one = rsqrt(vmax(mad(p[0], p[0], mad(p[1], p[1], mul(p[2], p[2]))), set1(1e-9f)));
				V d = mul(set1(2), mad(n[0], p[0], mad(n[1], p[1], mul(n[2], p[2]))));
				back = mul(one, mad(nmad(d, n[0], p[0]), set1(f.up[0]), mad(nmad(d, n[1], p[1]), set1(f.up[1]), mul(nmad(d, n[2], p[2]), set1(f.up[2])))));
			}
			for (int k = 0; k < 3; k++) {
				_mm512_storeu_ps(sum[k] + i, mul(soft_sky(up, k), shade_));
				_mm512_storeu_ps(sum[3 + k] + i, mul(soft_sky(back, k), shade_));
			}
		}
		float *light = running.work + code->same * 16 + IN_LIGHT * SOFT_BATCH;
		uint64_t lamps = 0; // those that reach these dots
		if (job.lamps) {
			V low[3] = { set1(1e30f), set1(1e30f), set1(1e30f) }, high[3] = { set1(-1e30f), set1(-1e30f), set1(-1e30f) };
			for (int i = 0; i < many; i += 16) {
				V p[3];
				eye(i, p);
				for (int k = 0; k < 3; k++) {
					low[k] = _mm512_mask_min_ps(low[k], first(many - i), low[k], p[k]);
					high[k] = _mm512_mask_max_ps(high[k], first(many - i), high[k], p[k]);
				}
			}
			float from_[3], to[3];
			for (int k = 0; k < 3; k++) {
				from_[k] = _mm512_reduce_min_ps(low[k]);
				to[k] = _mm512_reduce_max_ps(high[k]);
			}
			for (uint64_t left = job.lamps; left; left &= left - 1) {
				const Lamp &a = f.lamp[__builtin_ctzll(left)];
				float far = 0;
				for (int k = 0; k < 3; k++) {
					float q = MAX(MAX(from_[k] - a.at[k], a.at[k] - to[k]), 0.0f);
					far += q * q;
				}
				lamps |= far < a.reach * a.reach ? left & -left : 0;
			}
		}
		for (int s = 0; s < f.suns || lamps; s++) {
			const Lamp *a = nullptr;
			if (s >= f.suns) {
				a = &f.lamp[__builtin_ctzll(lamps)];
				lamps &= lamps - 1;
			}
			const Sun *sun = a ? nullptr : &f.sun[s];
			const float *strong = a ? a->light : sun->light;
			if (code->own_light) {
				for (int k = 0; k < 3; k++) {
					f.given[G_LIGHT + k] = strong[k] * (float)Math::PI;
				}
				((uint32_t *)f.given)[G_LIGHT + 3] = a ? 0 : ~0u;
				uint32_t at = code->constants.size();
				for (uint32_t g : code->loads) {
					if (g >= G_LIGHT && g < G_LIGHT + 4) {
						_mm512_storeu_ps(running.work + at * 16, set1(f.given[g]));
					}
					at++;
				}
				soft_run(code->before, code, running, 16);
			}
			for (int i = 0; i < many; i += 16) {
				V d[3], power;
				if (a) {
					V p[3];
					eye(i, p);
					for (int k = 0; k < 3; k++) {
						d[k] = sub(set1(a->at[k]), p[k]);
					}
					V two = vmax(mad(d[0], d[0], mad(d[1], d[1], mul(d[2], d[2]))), set1(1e-6f)), r = rsqrt(two), far = mul(two, r);
					for (int k = 0; k < 3; k++) {
						d[k] = mul(d[k], r);
					}
					V part = mul(two, set1(1 / (a->reach * a->reach)));
					part = vmax(nmad(part, part, set1(1)), zero());
					power = mul(mul(part, part), a->fade == 1 ? r : vpow(far, set1(-a->fade)));
					if (a->narrow > -1) {
						V along = sub(zero(), mad(d[0], set1(a->way[0]), mad(d[1], set1(a->way[1]), mul(d[2], set1(a->way[2])))));
						V rim = vmax(div(sub(set1(1), vmax(along, set1(a->narrow))), set1(1 - a->narrow)), set1(0.0001f));
						power = mul(power, sub(set1(1), vpow(rim, set1(a->rim))));
					}
				} else {
					for (int k = 0; k < 3; k++) {
						d[k] = set1(sun->way[k]);
					}
					power = set1(1);
					if (s == f.dark) {
						V p[3], n[3] = { from(code->out[OUT_NORMAL], i), from(code->out[OUT_NORMAL + 1], i), from(code->out[OUT_NORMAL + 2], i) };
						eye(i, p);
						power = sunlit(p, n);
					}
				}
				if (code->own_light) {
					for (int k = 0; k < 3; k++) {
						_mm512_storeu_ps(light + k * SOFT_BATCH + i, d[k]);
					}
					_mm512_storeu_ps(light + 3 * SOFT_BATCH + i, power);
					continue;
				}
				V n[3] = { from(code->out[OUT_NORMAL], i), from(code->out[OUT_NORMAL + 1], i), from(code->out[OUT_NORMAL + 2], i) };
				V facing = mul(vmax(mad(n[0], d[0], mad(n[1], d[1], mul(n[2], d[2]))), zero()), power);
				for (int k = 0; k < 3; k++) {
					_mm512_storeu_ps(sum[k] + i, mad(facing, set1(strong[k]), _mm512_loadu_ps(sum[k] + i)));
				}
			}
			if (code->own_light) {
				soft_run(code->light, code, running, many);
				for (int i = 0; i < many; i += 16) {
					for (int k = 0; k < 3; k++) {
						_mm512_storeu_ps(sum[k] + i, add(from(code->out[OUT_DIFFUSE + k], i), _mm512_loadu_ps(sum[k] + i)));
					}
				}
			}
		}
	}
	for (int i = 0; i < many; i += 16) {
		M on = first(many - i);
		if (code->cuts) {
			on &= _mm512_movepi32_mask(_mm512_castps_si512(from(code->out[OUT_THERE], i)));
			if (!on) {
				continue;
			}
		}
		V out[3], alpha = mul(from(code->out[OUT_ALPHA], i), set1(job.veil));
		for (int k = 0; k < 3; k++) {
			out[k] = from(code->out[OUT_ALBEDO + k], i);
			if (!l.plain) {
				V metal = from(code->out[OUT_METALLIC], i);
				V mirror = lerp(set1(0.035f), out[k], metal);
				out[k] = mad(mul(out[k], sub(set1(1), metal)), _mm512_loadu_ps(sum[k] + i), mul(mirror, _mm512_loadu_ps(sum[3 + k] + i)));
			}
			out[k] = add(out[k], from(code->out[OUT_EMISSION + k], i));
		}
		V w = input(IN_W, i);
		if (f.fog && !l.no_fog) {
			V p[3];
			eye(i, p);
			V fog = foggy(p);
			for (int k = 0; k < 3; k++) {
				out[k] = lerp(out[k], l.mix == SoftLook::ADD ? zero() : l.mix == SoftLook::READY ? mul(set1(f.fog_color[k]), alpha) : set1(f.fog_color[k]), fog);
			}
		}
		I dot = _mm512_loadu_si512(f.room->dot + i);
		I to = _mm512_add_epi32(_mm512_mullo_epi32(_mm512_srli_epi32(dot, 16), seti(f.stride)), _mm512_and_si512(dot, seti(0xFFFF)));
		if (job.kind == SoftLook::SOLID) {
			for (int k = 0; k < 3; k++) {
				_mm512_mask_i32scatter_ps(f.paint[k], on, to, out[k], 4);
			}
			continue;
		}
		V z = rcp(w);
		alpha = clamp01(alpha);
		while (on) { // a dot that comes twice is done in turn
			M now = on & _mm512_testn_epi32_mask(_mm512_maskz_conflict_epi32(on, to), seti(on));
			on &= ~now;
			if (l.kind != SoftLook::GLASS || l.keeps_depth) {
				now = _mm512_mask_cmp_ps_mask(now, z, _mm512_i32gather_ps(to, f.depth, 4), _CMP_GE_OQ);
				_mm512_mask_i32scatter_ps(f.depth, now, to, z, 4);
			}
			for (int k = 0; k < 3; k++) {
				V r = out[k];
				if (job.kind == SoftLook::GLASS) {
					V under = _mm512_i32gather_ps(to, f.paint[k], 4);
					r = l.mix == SoftLook::ADD ? mad(r, alpha, under) : l.mix == SoftLook::TIMES ? mul(under, r) : l.mix == SoftLook::SUBTRACT ? nmad(r, alpha, under) : l.mix == SoftLook::READY ? mad(under, sub(set1(1), alpha), r) : lerp(under, r, alpha);
				}
				_mm512_mask_i32scatter_ps(f.paint[k], now, to, r, 4);
			}
			if (job.kind == SoftLook::CUT) { // the sky must not cover it
				_mm512_mask_i32scatter_epi32(f.who, now, to, seti(0), 4);
			}
		}
	}
}

// Puts the dots of one triangle into the batch.
// The same for a triangle that reaches behind the eye or nearly into its plane, where corners have no good place on the screen: 1/w, and b1/w and b2/w with it.
// Answers whether it shows its front.
static bool over_eye(const float p[3][3], Flat &z, Flat &b1, Flat &b2) {
	double h[3][3], c[3][3];
	for (int i = 0; i < 3; i++) {
		h[i][2] = 1.0 / p[i][2];
		h[i][0] = p[i][0] * h[i][2];
		h[i][1] = p[i][1] * h[i][2];
	}
	for (int i = 0; i < 3; i++) {
		const double *a = h[(i + 1) % 3], *b = h[(i + 2) % 3];
		for (int j = 0; j < 3; j++) {
			c[i][j] = a[(j + 1) % 3] * b[(j + 2) % 3] - a[(j + 2) % 3] * b[(j + 1) % 3];
		}
	}
	double whole = h[0][0] * c[0][0] + h[0][1] * c[0][1] + h[0][2] * c[0][2], one = 1 / whole;
	z = { (float)((c[0][0] + c[1][0] + c[2][0]) * one), (float)((c[0][1] + c[1][1] + c[2][1]) * one), (float)((c[0][2] + c[1][2] + c[2][2]) * one) };
	b1 = { (float)(c[1][0] * one), (float)(c[1][1] * one), (float)(c[1][2] * one) };
	b2 = { (float)(c[2][0] * one), (float)(c[2][1] * one), (float)(c[2][2] * one) };
	return whole > 0;
}

static void fill(const Thing &job, const uint32_t *corner, const float p[3][3], const uint32_t *dots, int many) {
	const SoftCode *code = job.look->fill.code;
	Flat z, b1, b2;
	bool front;
	if (unlikely(p[0][2] <= 0 || p[1][2] <= 0 || p[2][2] <= 0 || fabsf(p[0][0]) + fabsf(p[0][1]) + fabsf(p[1][0]) + fabsf(p[1][1]) + fabsf(p[2][0]) + fabsf(p[2][1]) > 3e4f)) {
		front = over_eye(p, z, b1, b2) != job.mirrored;
	} else {
		float area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]), inverse = 1 / area;
		z = over(p[0], p[1], p[2], p[0][2], p[1][2], p[2][2], inverse);
		b1 = over(p[0], p[1], p[2], 0, p[1][2], 0, inverse);
		b2 = over(p[0], p[1], p[2], 0, 0, p[2][2], inverse);
		front = (area > 0) != job.mirrored;
	}
	if (job.fronts && !front) {
		return;
	}
	uint32_t links = code->links.size();
	float *in = running.work + code->same * 16;
	for (int i = 0; i < many; i += 16) {
		if (waiting + 16 > SOFT_BATCH) {
			shade(job);
		}
		int o = waiting;
		auto keep = [&](int k, V a) { _mm512_storeu_ps(in + k * SOFT_BATCH + o, a); };
		I dot = _mm512_loadu_si512(dots + i);
		_mm512_storeu_si512(f.room->dot + o, dot);
		V x = add(_mm512_cvtepi32_ps(_mm512_and_si512(dot, seti(0xFFFF))), set1(0.5f)), y = add(_mm512_cvtepi32_ps(_mm512_srli_epi32(dot, 16)), set1(0.5f));
		V w = div(set1(1), at(z, x, y)), k1 = mul(at(b1, x, y), w), k2 = mul(at(b2, x, y), w);
		keep(IN_X, x);
		keep(IN_Y, y);
		keep(IN_W, w);
		keep(IN_GX, set1(z.x));
		keep(IN_GY, set1(z.y));
		keep(IN_FRONT, set1(front ? -1 : 1));
		V across1, across2, down1, down2;
		if (code->link_slopes) {
			across1 = mul(nmad(k1, set1(z.x), set1(b1.x)), w);
			across2 = mul(nmad(k2, set1(z.x), set1(b2.x)), w);
			down1 = mul(nmad(k1, set1(z.y), set1(b1.y)), w);
			down2 = mul(nmad(k2, set1(z.y), set1(b2.y)), w);
		}
		for (uint32_t l = 0; l < links; l++) {
			const float *c = f.room->carried[l];
			V a = set1(c[corner[0]]);
			if (code->flat[l]) {
				keep(IN_LINK + l, a);
				continue;
			}
			V d1 = sub(set1(c[corner[1]]), a), d2 = sub(set1(c[corner[2]]), a);
			keep(IN_LINK + l, mad(k1, d1, mad(k2, d2, a)));
			if (code->link_slopes >> l & 1) {
				keep(IN_ACROSS + l, mad(across1, d1, mul(across2, d2)));
				keep(IN_DOWN + l, mad(down1, d1, mul(down2, d2)));
			}
		}
		waiting += MIN(many - i, 16);
	}
}

// ---- the things ------------------------------------------------------------------------------------------------------------
static void planes_of(const float m[3][4], float out[5][4]) { // inside is where all are positive
	for (int j = 0; j < 4; j++) {
		out[0][j] = m[0][j];
		out[1][j] = f.wide * m[2][j] - m[0][j];
		out[2][j] = m[1][j];
		out[3][j] = f.high * m[2][j] - m[1][j];
		out[4][j] = m[2][j] - (j == 3 ? f.near_ : 0);
	}
}

static inline bool meets(const float planes[5][4], const float *low, const float *high, bool &r_whole) {
	r_whole = true;
	for (int i = 0; i < 5; i++) {
		const float *p = planes[i];
		float most = p[3], least = p[3];
		for (int j = 0; j < 3; j++) {
			float a = p[j] * low[j], b = p[j] * high[j];
			most += MAX(a, b);
			least += MIN(a, b);
		}
		if (most < 0) {
			return false;
		}
		if (i == 4) {
			r_whole = least >= 0;
		}
	}
	return true;
}

// Which dots a box may touch. FLAT: as for project. False: it reaches behind the eye, and nothing can be said.
template <bool FLAT>
static inline bool window_of(const float m[3][4], const float *low, const float *high, const Sheet &sheet, Span &r) {
	V corner[3] = { pick(0xAAAA, set1(high[0]), set1(low[0])), pick(0xCCCC, set1(high[1]), set1(low[1])), pick(0xF0F0, set1(high[2]), set1(low[2])) }, p[3];
	for (int k = 0; k < 3; k++) {
		p[k] = mad(set1(m[k][0]), corner[0], mad(set1(m[k][1]), corner[1], mad(set1(m[k][2]), corner[2], set1(m[k][3]))));
	}
	if (!FLAT) {
		if (lt(p[2], set1(f.near_))) {
			return false;
		}
		p[2] = div(set1(1), p[2]);
		p[0] = mul(p[0], p[2]);
		p[1] = mul(p[1], p[2]);
	}
	auto low_ = [](V a, int most) { return (int)ceilf(within(_mm512_reduce_min_ps(a), 0, most + 1) - 0.5f); };
	auto top = [](V a, int most) { return MIN((int)floorf(within(_mm512_reduce_max_ps(a), -1, most + 1) - 0.5f), most - 1); };
	r.x0 = low_(p[0], sheet.wide);
	r.x1 = top(p[0], sheet.wide);
	r.y0 = low_(p[1], sheet.high);
	r.y1 = top(p[1], sheet.high);
	float near_ = _mm512_reduce_max_ps(p[2]);
	r.near_ = near_ + fabsf(near_) * 0.0001f;
	return true;
}

// Whether nothing of it can be seen: it lies beside the picture, between the dots or behind what is there already.
static inline bool hidden(const Span &w, const Sheet &sheet) {
	V near_ = set1(w.near_);
	for (int y = w.y0; y <= w.y1; y++) {
		const float *depth = sheet.depth + y * sheet.stride;
		for (int x = w.x0; x <= w.x1; x += 16) {
			if (first(w.x1 - x + 1) & le(_mm512_loadu_ps(depth + x), near_)) {
				return false;
			}
		}
	}
	return true;
}

static inline void box_of(const SoftSurface *s, const uint16_t *p_low, const uint16_t *p_high, float r_low[3], float r_high[3]) {
	for (int j = 0; j < 3; j++) {
		r_low[j] = s->low[j] + s->step[j] * p_low[j];
		r_high[j] = s->low[j] + s->step[j] * p_high[j];
	}
}
static const uint16_t LOWEST[3] = { 0, 0, 0 }, HIGHEST[3] = { 65535, 65535, 65535 }; // of a whole surface

// The coarsest level of a tile that is not off by more than this, in the measure of the mesh.
static inline const SoftLevel &level_for(const SoftTile &p_tile, float p_allowed, bool p_waves) {
	uint32_t k = 0;
	float longest = p_waves ? 2 * p_allowed : 1e30f; // where a shader makes waves there must be corners enough for them
	while (k + 1 < p_tile.levels && p_tile.level[k + 1].edge < p_allowed && p_tile.level[k + 1].grain < longest) {
		k++;
	}
	return p_tile.level[k];
}

static const float OFF = 1.2f, NEAR = 12; // dots by which a thing may be off that is so many metres away or more; less near the eye, where one sees which of two layers lies above

// The patches that may be seen, near ones first, so that they hide the others. Returns how many.
// r_off: how far the form that is taken may be off, in metres
static uint32_t patches_of(const Thing &job, const float m[3][4], float &r_off) {
	const SoftSurface *s = job.surface;
	const SoftCode *code = job.look->fill.code;
	Span *all = f.room->span;
	const Span anywhere = { 0, f.wide - 1, 0, f.high - 1, 1e30f, 0 };
	bool sure = !job.bones && !code->moves, whole; // sure: it is where its boxes are
	float planes[5][4], low[3], high[3], eye[3] = {};
	if (s->tiles > 1) {
		planes_of(m, planes);
		const float *a = job.model;
		float d[3] = { f.eye[0] - a[3], f.eye[1] - a[7], f.eye[2] - a[11] }, n[9]; // the eye as the mesh sees it
		for (int i = 0; i < 3; i++) {
			for (int j = 0; j < 3; j++) {
				int p = (i + 1) % 3, q = (i + 2) % 3, u = (j + 1) % 3, v = (j + 2) % 3;
				n[3 * i + j] = a[4 * p + u] * a[4 * q + v] - a[4 * p + v] * a[4 * q + u];
			}
		}
		float one = a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
		for (int j = 0; j < 3 && one != 0; j++) {
			eye[j] = (n[j] * d[0] + n[3 + j] * d[1] + n[6 + j] * d[2]) / one;
		}
	}
	uint32_t many = 0, begin[65] = {};
	auto how_near = [](const Span &w) { // four steps for every doubling, from 1/16 m to 4 km
		uint32_t bits;
		memcpy(&bits, &w.near_, 4);
		return 63 - CLAMP((int)(bits >> 21) - ((127 - 12) << 2), 0, 63);
	};
	for (uint32_t t = 0; t < s->tiles; t++) {
		const SoftTile &tile = s->tile[t];
		float far = MAX(job.near_, 0.01f) / job.size;
		Span w;
		if (s->tiles > 1) {
			box_of(s, tile.low, tile.high, low, high);
			bool before = window_of<false>(m, low, high, f.sheet, w);
			if (sure && (before ? w.x0 > w.x1 || w.y0 > w.y1 || (!job.look->see_through && hidden(w, f.sheet)) : !meets(planes, low, high, whole))) {
				continue;
			}
			if (before) {
				far = 1 / (w.near_ * job.size);
			} else {
				far = 0;
				for (int j = 0; j < 3; j++) {
					float q = MAX(MAX(low[j] - eye[j], eye[j] - high[j]), 0.0f);
					far += q * q;
				}
				far = MAX(0.7f * sqrtf(far), 0.01f);
			}
		}
		float close = CLAMP(far * job.size / NEAR, 0.3f, 1.0f);
		const SoftLevel &level = level_for(tile, far * f.lod * OFF * close * close, job.waves);
		r_off = MAX(r_off, level.edge * job.size);
		for (uint32_t k = level.first; k < level.first + level.patches && many < PLACES / 2; k++) {
			Span &one = all[many];
			if (sure && level.patches > 1) {
				const SoftPatch &p = s->patch()[k];
				box_of(s, p.low, p.high, low, high);
				if (window_of<false>(m, low, high, f.sheet, one)) {
					if (one.x0 > one.x1 || one.y0 > one.y1) {
						continue;
					}
				} else {
					one = anywhere;
				}
			} else {
				one = anywhere;
			}
			one.patch = k;
			begin[how_near(one) + 1]++;
			many++;
		}
	}
	if (many < 2 || job.kind == SoftLook::GLASS) {
		return many;
	}
	for (int i = 0; i < 64; i++) {
		begin[i + 1] += begin[i];
	}
	for (uint32_t i = 0; i < many; i++) {
		all[PLACES / 2 + begin[how_near(all[i])]++] = all[i];
	}
	memcpy(all, all + PLACES / 2, many * sizeof(Span));
	return many;
}

// Corners a shader has moved: to where they are seen.
static void place(const Thing &job, const SoftRows &r, const SoftPatch &p, uint32_t to) {
	const SoftCode *code = job.look->fill.code;
	bring(job, r, p);
	soft_run(code->place, code, running, p.corners);
	const float *g = f.given;
	Room *o = f.room;
	for (uint32_t i = 0; i < p.corners; i += 16) {
		V x = from(code->out[OUT_PLACE], i), y = from(code->out[OUT_PLACE + 1], i), w;
		if (code->on_screen) {
			w = from(code->out[OUT_PLACE + 3], i);
		} else {
			V z = from(code->out[OUT_PLACE + 2], i);
			w = sub(zero(), z);
			x = mad(x, set1(g[G_PROJECTION]), mul(z, set1(g[G_PROJECTION + 8])));
			y = mad(y, set1(g[G_PROJECTION + 5]), mul(z, set1(g[G_PROJECTION + 9])));
		}
		V one = div(set1(1), w);
		_mm512_storeu_ps(o->sx + to + i, mul(mad(x, one, set1(1)), set1(0.5f * f.wide)));
		_mm512_storeu_ps(o->sy + to + i, mul(mad(y, one, set1(1)), set1(0.5f * f.high)));
		_mm512_storeu_ps(o->iw + to + i, one);
	}
}

// All dots of a triangle that nothing hides.
static int dots_of(const Sift &s, int t, bool p_through, uint32_t *r_list) {
	if (is_small(s, t)) {
		V z;
		M in = small(s, t, z);
		if (!p_through) {
			in = _mm512_mask_cmp_ps_mask(in, z, four_lines(f.depth + s.y0[t] * f.stride + s.x0[t], f.stride), _CMP_GE_OQ);
		}
		const I dots = _mm512_setr_epi32(0, 1, 2, 3, 0x10000, 0x10001, 0x10002, 0x10003, 0x20000, 0x20001, 0x20002, 0x20003, 0x30000, 0x30001, 0x30002, 0x30003);
		_mm512_storeu_si512(r_list, _mm512_maskz_compress_epi32(in, _mm512_add_epi32(seti(s.y0[t] << 16 | s.x0[t]), dots)));
		return __builtin_popcount(in);
	}
	int many = 0;
	over_dots(s, t, [&](int line, int column, M in, V z) {
		if (!p_through) {
			in = _mm512_mask_cmp_ps_mask(in, z, _mm512_loadu_ps(f.depth + line * f.stride + column), _CMP_GE_OQ);
		}
		_mm512_storeu_si512(r_list + many, _mm512_maskz_compress_epi32(in, _mm512_add_epi32(seti(line << 16 | column), _mm512_cvtps_epi32(ramp()))));
		many += __builtin_popcount(in);
	});
	return many;
}

// What of a triangle lies before the eye: one or two of them.
static int cut(const Three &p_whole, Three r_parts[2]) {
	float in[3][3], poly[4][3], least = f.near_ * 1.001f;
	for (int i = 0; i < 3; i++) {
		in[i][2] = 1 / p_whole.p[i][2];
		in[i][0] = p_whole.p[i][0] * in[i][2];
		in[i][1] = p_whole.p[i][1] * in[i][2];
	}
	int n = 0;
	for (int i = 0; i < 3; i++) {
		const float *a = in[i], *b = in[(i + 1) % 3];
		if (a[2] >= least) {
			memcpy(poly[n++], a, 12);
		}
		if ((a[2] >= least) != (b[2] >= least)) {
			float q = (least - a[2]) / (b[2] - a[2]);
			for (int j = 0; j < 3; j++) {
				poly[n][j] = a[j] + q * (b[j] - a[j]);
			}
			n++;
		}
	}
	for (int i = 0; i < n - 2; i++) {
		const float *w[3] = { poly[0], poly[i + 1], poly[i + 2] };
		for (int j = 0; j < 3; j++) {
			r_parts[i].p[j][2] = 1 / w[j][2];
			r_parts[i].p[j][0] = w[j][0] * r_parts[i].p[j][2];
			r_parts[i].p[j][1] = w[j][1] * r_parts[i].p[j][2];
		}
	}
	return n - 2;
}

static inline Three three_of(const uint8_t *const p_three[3], int t, uint32_t base) {
	const Room *o = f.room;
	Three q;
	for (int i = 0; i < 3; i++) {
		uint32_t at = base + p_three[i][t];
		q.p[i][0] = o->sx[at];
		q.p[i][1] = o->sy[at];
		q.p[i][2] = o->iw[at];
	}
	return q;
}

// Where the thing of a job stands.
static inline void model_of(const Job &p_job, const Group &g, float r_model[12]) {
	if (g.rows) {
		multiply(g.model, g.rows + (size_t)g.stride * p_job.number, r_model);
	} else {
		memcpy(r_model, g.model, sizeof g.model);
	}
}

// All that is known about it but where it stands.
static void unfold(const Job &p_job, const Group &g, Thing &r) {
	const float *row = g.rows ? g.rows + (size_t)g.stride * p_job.number : nullptr;
	r.surface = g.surface;
	r.look = g.look;
	r.over[0] = g.over[0];
	r.over[1] = g.over[1];
	r.bones = g.bones;
	r.who = g.who;
	r.box = g.box;
	r.tint = g.colors ? row + 12 : nullptr;
	r.custom = g.custom ? row + (g.colors ? 16 : 12) : nullptr;
	r.number = p_job.number;
	r.size = p_job.size;
	r.near_ = p_job.near_;
	r.far_ = p_job.far_;
	r.first = p_job.first;
	r.end = p_job.end;
	r.kind = g.kind;
	r.waves = g.waves;
	r.fronts = false;
	r.mirrored = p_job.mirrored;
	r.veil = g.veil;
	r.lamps = p_job.lamps;
}

// Lays the triangles of a surface into the picture. What can be seen through goes straight on to its colour.
static void lay(Job &p_job) {
	const Group &g = f.room->group[p_job.group];
	const SoftSurface *s = g.surface;
	const SoftLook &l = *g.look;
	const SoftCode *code = l.fill.code;
	Room *o = f.room;
	bool now = g.kind != SoftLook::SOLID;
	float m[3][4];
	Thing job;
	model_of(p_job, g, job.model);
	multiply(&f.screen[0][0], job.model, &m[0][0]);
	p_job.first = p_job.end = f.triangles;
	if (!code->moves) {
		Span w;
		float low[3], high[3];
		box_of(s, LOWEST, HIGHEST, low, high);
		bool known = g.bones ? window_of<false>(f.screen, g.box, g.box + 3, f.sheet, w) : window_of<false>(m, low, high, f.sheet, w);
		if (known && (l.see_through ? w.x0 > w.x1 || w.y0 > w.y1 : hidden(w, f.sheet))) {
			return;
		}
	}
	unfold(p_job, g, job);
	float off = 0;
	uint32_t patches = patches_of(job, m, off);
	p_job.simple = off > 0;
	if (!patches) {
		return;
	}
	if (now || code->moves) {
		begin(job);
	}
	alignas(64) float bone_rows[256][16];
	if (job.bones && !code->moves) {
		for (uint32_t i = 0; i < s->bones; i++) {
			multiply(&m[0][0], job.bones + 12 * i, bone_rows[i]);
		}
	}
	int keep = l.cull == SoftLook::NONE ? 0 : (l.cull == SoftLook::BACK) != job.mirrored ? 1 : -1;
	Sift some;
	for (uint32_t k = 0; k < patches; k++) {
		const SoftPatch &p = s->patch()[o->span[k].patch];
		if (k + 2 < patches) {
			const SoftPatch &soon = s->patch()[o->span[k + 2].patch];
			send_for((const uint8_t *)s + soon.at, 6 * soon.places + 64);
			send_for((const uint8_t *)s + soon.faces, 3 * soon.triangles + 64);
		}
		if (patches > 1 && !l.see_through && hidden(o->span[k], f.sheet)) {
			continue;
		}
		uint32_t many = code->moves ? p.corners : p.places;
		if (f.vertices + many > VERTICES || f.places >= PLACES || f.triangles + p.triangles > TRIANGLES) {
			break;
		}
		SoftRows r = soft_rows(s, p);
		const uint8_t *const three[3] = { code->moves ? r.d : r.a, code->moves ? r.e : r.b, code->moves ? r.f : r.c };
		uint32_t base = f.vertices, place_ = f.places;
		if (code->moves) {
			place(job, r, p, base);
		} else {
			project<false>(s, r, many, &m[0][0], job.bones ? bone_rows[0] : nullptr, base);
		}
		bool torn = false; // some of it is behind the eye
		for (uint32_t i = 0; i < many; i += 16) {
			V one = _mm512_loadu_ps(o->iw + base + i);
			torn |= (first(many - i) & (M) ~(gt(one, zero()) & lt(one, set1(1 / f.near_)))) != 0;
		}
		bool carried = false;
		uint32_t before = f.triangles;
		auto see = [&](int i, int t) { // one of those sifted, a piece of triangle t
			if (!now) {
				if (raster<true>(some, i, f.sheet, f.triangles)) {
					o->triangle[f.triangles++] = place_ << 8 | t;
				}
				return;
			}
			int dots = dots_of(some, i, l.see_through, o->list);
			if (dots) {
				if (!carried) {
					carry(job, r, p);
					carried = true;
				}
				uint32_t corner[3] = { r.d[t], r.e[t], r.f[t] };
				fill(job, corner, three_of(three, t, base).p, o->list, dots);
			}
		};
		if (!torn) {
			sift(three[0], three[1], three[2], p.triangles, o->sx + base, o->sy + base, o->iw + base, many, keep, f.sheet, some);
			for (int i = 0; i < some.many; i++) {
				see(i, some.which[i]);
			}
		}
		for (int t = 0; t < p.triangles && torn; t++) {
			Three whole = three_of(three, t, base), parts[2] = { whole, whole };
			int out = 0, pieces = 1;
			for (int i = 0; i < 3; i++) {
				out += !(whole.p[i][2] > 0 && whole.p[i][2] * f.near_ < 1);
			}
			if (out) {
				pieces = out == 3 ? 0 : cut(whole, parts);
			}
			static const uint8_t corner[3][16] = { { 0, 3 }, { 1, 4 }, { 2, 5 } };
			float at[3][32] = {};
			for (int i = 0; i < 9 * pieces; i++) {
				at[i % 3][i / 3] = parts[i / 9].p[i / 3 % 3][i % 3];
			}
			sift(corner[0], corner[1], corner[2], pieces, at[0], at[1], at[2], 6, keep, f.sheet, some);
			for (int i = 0; i < some.many; i++) {
				see(i, t);
			}
		}
		if (f.triangles > before) {
			o->place[f.places++] = { &p, base };
			f.vertices += (many + 15) & ~15u;
		}
	}
	if (now) {
		shade(job);
	}
	p_job.end = f.triangles;
}

// Lays many, one after the other.
static void lay_all(const uint32_t *p_order, uint32_t p_many) {
	Room *o = f.room;
	for (uint32_t i = 0; i < p_many; i++) {
		if (i + 8 < p_many) {
			send_for(&o->job[p_order[i + 8]]);
			const Job &soon = o->job[p_order[i + 5]];
			const Group &g = o->group[soon.group];
			send_for(&g, sizeof(Group));
			const Group &next = o->group[o->job[p_order[i + 3]].group];
			if (next.rows) {
				send_for(next.rows + (size_t)next.stride * o->job[p_order[i + 3]].number);
			}
			send_for(next.surface, 512);
		}
		lay(o->job[p_order[i]]);
	}
}

// ---- shadows ---------------------------------------------------------------------------------------------------------------
// Nobody asks the sun's picture but the dots that are seen. A thing throws no shadow that matters if it lies beside all of them or behind.
static bool thrown(const float world[3][4], const float *low, const float *high, float &r_near) { // r_near: how near the sun
	int cells = f.shadow.wide / 4, from[2], to[2];
	float wide = 0, near_ = 0;
	for (int k = 0; k < 3; k++) {
		float middle = world[k][3], half = 0;
		for (int j = 0; j < 3; j++) {
			middle += world[k][j] * 0.5f * (low[j] + high[j]);
			half += fabsf(world[k][j]) * 0.5f * (high[j] - low[j]);
		}
		if (k == 2) {
			r_near = near_ = middle + half;
			break;
		}
		if (middle + half < 0 || middle - half > f.shadow.wide) {
			return false;
		}
		wide = MAX(wide, half);
		from[k] = (int)within(middle - half, 0, f.shadow.wide) >> 2;
		to[k] = MIN((int)within(middle + half, -4, f.shadow.wide) >> 2, cells - 1);
	}
	if (wide <= 0.7f) { // not worth it
		return false;
	}
	V near = set1(near_ + 0.0001f * fabsf(near_));
	for (int y = from[1]; y <= to[1]; y++) {
		const float *asked = f.room->asked[1] + y * (cells + 16);
		for (int x = from[0]; x <= to[0]; x += 16) {
			if (first(to[0] - x + 1) & lt(_mm512_loadu_ps(asked + x), near)) {
				return true;
			}
		}
	}
	return false;
}

// The box around a figure has room for every pose, and its bones may carry any scale: sixteen of its corners tell how near it is and how large it was made.
static void posed(const SoftSurface *s, const float *bones, const float *model, float &r_near, float &r_size) {
	for (int i = 0; i < f.poses; i++) {
		if (f.pose[i].bones == bones) {
			r_near = MAX(r_near, f.pose[i].near_);
			r_size = f.pose[i].size;
			return;
		}
	}
	const SoftLevel &last = s->tile[0].level[s->tile[0].levels - 1];
	float sum[2][3] = {}, squares[2] = {}, nearest = 1e30f;
	for (uint32_t q = 0; q < 16; q++) {
		const SoftPatch &p = s->patch()[last.first + q * last.patches / 16];
		SoftRows r = soft_rows(s, p);
		uint32_t i = q * 37 % p.places, full = (p.places + 15) & ~15u;
		float at[3][3] = { { s->low[0] + s->step[0] * r.x[i], s->low[1] + s->step[1] * r.y[i], s->low[2] + s->step[2] * r.z[i] } };
		for (int k = 0; k < 4; k++) {
			float w = r.weight[full * k + i] * (1.0f / 255);
			const float *b = bones + 12 * r.bone[full * k + i];
			for (int a = 0; a < 3 && w > 0; a++) {
				at[1][a] += w * (b[4 * a] * at[0][0] + b[4 * a + 1] * at[0][1] + b[4 * a + 2] * at[0][2] + b[4 * a + 3]);
			}
		}
		float far = 0;
		for (int a = 0; a < 3; a++) {
			at[2][a] = model[4 * a] * at[1][0] + model[4 * a + 1] * at[1][1] + model[4 * a + 2] * at[1][2] + (model[4 * a + 3] - f.eye[a]); // from the eye: far out in the world the squares would swallow it
			far += f.look[a] * at[2][a];
			for (int j = 0; j < 2; j++) {
				sum[j][a] += at[2 * j][a];
				squares[j] += at[2 * j][a] * at[2 * j][a];
			}
		}
		nearest = MIN(nearest, far);
	}
	float wide[2];
	for (int j = 0; j < 2; j++) {
		wide[j] = sqrtf(MAX(squares[j] / 16 - (sum[j][0] * sum[j][0] + sum[j][1] * sum[j][1] + sum[j][2] * sum[j][2]) / 256, 0.0f));
	}
	if (wide[0] > 0) {
		r_size = wide[1] / wide[0];
	}
	f.pose[f.poses] = { bones, nearest - 0.7f * wide[1], r_size };
	r_near = MAX(r_near, f.pose[f.poses].near_);
	f.poses += f.poses < 15;
}

static void throw_(Cull::Instance *i, DummyMesh *mesh, const float world[3][4], const float *model, const float *bones, const float *box) {
	float m[3][4], size = 0;
	multiply(&world[0][0], model, &m[0][0]);
	for (int a = 0; a < 3; a++) {
		size = MAX(size, model[a] * model[a] + model[4 + a] * model[4 + a] + model[8 + a] * model[8 + a]);
	}
	bool mirrored = model[0] * (model[5] * model[10] - model[6] * model[9]) - model[1] * (model[4] * model[10] - model[6] * model[8]) + model[2] * (model[4] * model[9] - model[5] * model[8]) < 0;
	Room *o = f.room;
	Sift some;
	for (int k = 0; k < mesh->surfaces.size(); k++) {
		const SoftSurface *s = soft_surface(mesh, k);
		if (!s) {
			continue;
		}
		const SoftLook *l = soft_look(i->material_override.is_valid() ? i->material_override : k < i->materials.size() && i->materials[k].is_valid() ? i->materials[k] : mesh->surfaces[k].material, f.number);
		if (!l->fill.code || l->kind == SoftLook::GLASS) {
			continue;
		}
		int keep = l->cull == SoftLook::NONE || i->cast_shadows == RSE::SHADOW_CASTING_SETTING_DOUBLE_SIDED ? 0 : (l->cull == SoftLook::BACK) != mirrored ? 1 : -1;
		bool moved = bones && (s->has & SOFT_BONES);
		float near_ = 0, large = sqrtf(size), low[3], high[3];
		Span w;
		if (moved) {
			window_of<true>(world, box, box + 3, f.shadow, w);
		} else {
			box_of(s, LOWEST, HIGHEST, low, high);
			window_of<true>(m, low, high, f.shadow, w);
		}
		if (hidden(w, f.shadow)) {
			continue;
		}
		if (moved && s->tile[0].levels > 1) {
			posed(s, bones, model, near_, large);
		}
		alignas(64) float bone_rows[256][16];
		for (uint32_t j = 0; j < s->bones && moved; j++) {
			multiply(&m[0][0], bones + 12 * j, bone_rows[j]);
		}
		uint32_t base = MIN(f.vertices, VERTICES - 256);
		auto gone = [&](const uint16_t *p_low, const uint16_t *p_high) {
			box_of(s, p_low, p_high, low, high);
			window_of<true>(m, low, high, f.shadow, w);
			return hidden(w, f.shadow);
		};
		for (uint32_t t = 0; t < s->tiles; t++) {
			const SoftTile &tile = s->tile[t];
			if (s->tiles > 1 && gone(tile.low, tile.high)) {
				continue;
			}
			const SoftLevel &level = level_for(tile, 0.8f * f.grain / large, false); // less than it is held away from its own shadow
			for (uint32_t q = level.first; q < level.first + level.patches; q++) {
				const SoftPatch &p = s->patch()[q];
				if (q + 2 < level.first + level.patches) {
					const SoftPatch &soon = s->patch()[q + 2];
					send_for((const uint8_t *)s + soon.at, 6 * soon.places + 64);
					send_for((const uint8_t *)s + soon.faces, 3 * soon.triangles + 64);
				}
				if (!moved && level.patches > 1 && gone(p.low, p.high)) {
					continue;
				}
				SoftRows r = soft_rows(s, p);
				project<true>(s, r, p.places, &m[0][0], moved ? bone_rows[0] : nullptr, base);
				sift(r.a, r.b, r.c, p.triangles, o->sx + base, o->sy + base, o->iw + base, p.places, keep, f.shadow, some);
				for (int i_ = 0; i_ < some.many; i_++) {
					raster<false>(some, i_, f.shadow, 0);
				}
			}
		}
	}
}

// The next things are sent for while others are worked on: first they themselves, then what they point to, then what that points to.
static void send_for_things(const uint32_t *p_list, uint32_t p_many, const Cull::Scenario *p_scenario) {
	MeshStorage *meshes = MeshStorage::get_singleton();
	Cull::Instance *who[8];
	DummyMesh *mesh[8] = {};
	p_many = MIN(p_many, 8u);
	for (uint32_t k = 0; k < p_many; k++) {
		who[k] = p_scenario->instance_data[p_list[k]].instance;
		send_for(who[k], 192);
		send_for(&who[k]->visibility_range_begin);
	}
	for (uint32_t k = 0; k < p_many; k++) {
		mesh[k] = who[k]->base_type == RSE::INSTANCE_MESH ? meshes->get_mesh(who[k]->base) : nullptr;
		send_for(who[k]->materials.ptr());
	}
	for (uint32_t k = 0; k < p_many; k++) {
		if (mesh[k]) {
			send_for(mesh[k]->drawn.ptr());
			if (mesh[k]->surfaces.size()) {
				send_for(&mesh[k]->surfaces[0].material);
			}
		}
	}
	for (uint32_t k = 0; k < p_many; k++) {
		if (mesh[k] && mesh[k]->drawn.size()) {
			send_for(mesh[k]->drawn[0], 256);
		}
	}
}

// Where the sun's picture will be asked, and from how far behind: by every dot that shows something solid, and by all that is still to come.
static void ask(const uint32_t *p_cut, uint32_t p_cuts, const uint32_t *p_glass, uint32_t p_glasses, const float world[3][4]) {
	const int cells = f.shadow.wide / 4, stride = cells + 16;
	float *to = f.room->asked[0], *wide = f.room->asked[1];
	const float *g = f.given + G_RAY;
	for (int i = 0; i < cells * stride; i += 16) {
		_mm512_store_ps(to + i, set1(1e30f));
	}
	float m[3][4]; // from the column, the line and one, all times the distance, to the sun's picture
	for (int k = 0; k < 3; k++) {
		m[k][0] = f.from[k][0] * g[0];
		m[k][1] = f.from[k][1] * g[2];
		m[k][2] = f.from[k][0] * g[1] + f.from[k][1] * g[3] - f.from[k][2];
		m[k][3] = f.from[k][3];
	}
	const V limit = set1(f.shadow.wide + 3), before = set1(-3);
	const I most = seti(cells - 1);
	for (int y = 0; y < f.high; y++) {
		for (int x = 0; x < f.wide; x += 16) {
			V iw = _mm512_loadu_ps(f.depth + y * f.stride + x), xx = add(ramp(), set1(x + 0.5f)), q[3];
			M on = first(f.wide - x) & gt(iw, zero());
			V w = _mm512_maskz_div_ps(on, set1(1), iw);
			for (int k = 0; k < 3; k++) {
				q[k] = mad(mad(set1(m[k][0]), xx, set1(m[k][1] * (y + 0.5f) + m[k][2])), w, set1(m[k][3]));
			}
			on &= gt(q[0], before) & gt(q[1], before) & lt(q[0], limit) & lt(q[1], limit);
			auto cell = [&](V a) { return _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_cvttps_epi32(a), 2), _mm512_setzero_si512()), most); };
			if (!on) {
				continue;
			}
			alignas(64) int32_t at[16];
			alignas(64) float far[16];
			_mm512_store_si512(at, _mm512_mask_add_epi32(seti(cells * stride - 1), on, _mm512_mullo_epi32(cell(q[1]), seti(stride)), cell(q[0]))); // the last one is nowhere
			_mm512_store_ps(far, q[2]);
			for (int i = 0; i < 16; i++) {
				to[at[i]] = MIN(to[at[i]], far[i]);
			}
		}
	}
	for (int kind = 0; kind < 2; kind++) {
		const uint32_t *order = kind ? p_glass : p_cut;
		for (uint32_t i = 0; i < (kind ? p_glasses : p_cuts); i++) {
			const Job &job = f.room->job[order[i]];
			const Group &group = f.room->group[job.group];
			if (group.look->plain) {
				continue;
			}
			float low[3], high[3], model[12], there[3][4];
			if (group.bones) {
				memcpy(low, group.box, sizeof low);
				memcpy(high, group.box + 3, sizeof high);
				memcpy(there, world, sizeof there);
			} else {
				box_of(group.surface, LOWEST, HIGHEST, low, high);
				model_of(job, group, model);
				multiply(&world[0][0], model, &there[0][0]);
			}
			int from[2], end[2], rim = group.look->fill.code->moves ? 12 : 3;
			float far = 0;
			for (int k = 0; k < 3; k++) {
				float middle = there[k][3], half = 0;
				for (int j = 0; j < 3; j++) {
					middle += there[k][j] * 0.5f * (low[j] + high[j]);
					half += fabsf(there[k][j]) * 0.5f * (high[j] - low[j]);
				}
				if (k == 2) {
					far = middle - half - (rim > 3 ? 10 * f.grain : 0);
				} else {
					from[k] = (int)within(middle - half - rim, 0, f.shadow.wide) >> 2;
					end[k] = MIN((int)within(middle + half + rim, -4, f.shadow.wide) >> 2, cells - 1);
				}
			}
			if (group.look->fill.code->on_screen) { // anywhere
				from[0] = from[1] = 0;
				end[0] = end[1] = cells - 1;
				far = -1e30f;
			}
			for (int y = from[1]; y <= end[1]; y++) {
				for (int x = from[0]; x <= end[0]; x += 16) {
					V was = _mm512_loadu_ps(to + y * stride + x);
					_mm512_mask_storeu_ps(to + y * stride + x, first(end[0] - x + 1), vmin(was, set1(far)));
				}
			}
		}
	}
	// a dot asks up to three places away from its own: every cell takes over what its neighbours want
	const V slack = set1(0.75f * f.grain);
	for (int y = 0; y < cells; y++) {
		const float *line[3] = { to + MAX(y - 1, 0) * stride, to + y * stride, to + MIN(y + 1, cells - 1) * stride };
		for (int x = 0; x < cells; x += 16) {
			V least = set1(1e30f);
			for (int k = 0; k < 3; k++) {
				V here = _mm512_loadu_ps(line[k] + x);
				V left = x ? _mm512_loadu_ps(line[k] + x - 1) : _mm512_mask_expandloadu_ps(here, 0xFFFE, line[k]);
				least = vmin(least, vmin(here, vmin(left, _mm512_loadu_ps(line[k] + x + 1))));
			}
			least = nmad(vabs(least), set1(1e-5f), sub(least, slack));
			_mm512_storeu_ps(wide + y * stride + x, pick(gt(least, set1(1e29f)), set1(1e30f), least));
		}
	}
	for (int y = 0; y < f.shadow.high; y++) {
		const float *from = wide + (y >> 2) * stride;
		for (int x = 0; x < f.shadow.wide; x += 16) {
			_mm512_storeu_ps(f.shadow.depth + y * f.shadow.stride + x, _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), _mm512_castps128_ps512(_mm_loadu_ps(from + (x >> 2)))));
		}
	}
}

// The sun's own picture of what is seen now: how far the first thing is from it, everywhere where it is asked.
static void darken(Cull::Scenario *p_scenario, const uint32_t *p_cut, uint32_t p_cuts, const uint32_t *p_glass, uint32_t p_glasses) {
	if (f.dark < 0) {
		return;
	}
	// which piece of the world: all that is seen, in the open without the farthest quarter
	const float *way = f.sun[f.dark].way, *g = f.given + G_RAY;
	float side[3] = { way[1], -way[0], 0 }, up[3]; // to the right and down, for somebody who looks from the sun
	if (fabsf(way[2]) < 0.7f) {
		side[0] = 0;
		side[1] = way[2];
		side[2] = -way[1];
	}
	float one = side[0] * side[0] + side[1] * side[1] + side[2] * side[2];
	if (one < 1e-10f) { // along an axis
		side[0] = 0;
		side[1] = way[2];
		side[2] = -way[1];
		if (fabsf(way[2]) < 0.7f) {
			side[0] = way[1];
			side[1] = -way[0];
			side[2] = 0;
		}
		one = side[0] * side[0] + side[1] * side[1] + side[2] * side[2];
	}
	one = 1 / sqrtf(one);
	for (int k = 0; k < 3; k++) {
		side[k] *= one;
	}
	for (int k = 0; k < 3; k++) {
		up[k] = side[(k + 1) % 3] * way[(k + 2) % 3] - side[(k + 2) % 3] * way[(k + 1) % 3];
	}
	int step = MAX(f.wide / 40, 1), many = 0;
	float far[41 * 41], u[41 * 41], v[41 * 41];
	for (int y = step / 2; y < f.high; y += step) {
		for (int x = step / 2; x < f.wide; x += step) {
			float iw = f.depth[y * f.stride + x];
			if (iw > 0) {
				float w = 1 / iw, p[3] = { ((x + 0.5f) * g[0] + g[1]) * w, ((y + 0.5f) * g[2] + g[3]) * w, -w };
				far[many] = w;
				u[many] = p[0] * side[0] + p[1] * side[1] + p[2] * side[2];
				v[many++] = p[0] * up[0] + p[1] * up[1] + p[2] * up[2];
			}
		}
	}
	if (many == 0) {
		f.dark = -1;
		return;
	}
	float sorted[41 * 41];
	memcpy(sorted, far, 4 * many);
	std::nth_element(sorted, sorted + many * 3 / 4, sorted + many);
	float nearly = 1.3f * sorted[many * 3 / 4], all = *std::max_element(sorted, sorted + many);
	float reach = MIN(all < 1.5f * nearly ? all : nearly, f.shadow_reach), low[2] = { 1e9, 1e9 }, high[2] = { -1e9, -1e9 };
	for (int i = 0; i < many; i++) {
		if (far[i] <= reach) {
			low[0] = MIN(low[0], u[i]);
			high[0] = MAX(high[0], u[i]);
			low[1] = MIN(low[1], v[i]);
			high[1] = MAX(high[1], v[i]);
		}
	}
	int size = f.wide <= 200 ? DARK / 2 : DARK;
	f.grain = exp2f(ceilf(4 * log2f(MAX(MAX(high[0] - low[0], high[1] - low[1]), 2.0f) / (size - 8))) / 4); // in steps, so that it seldom changes
	f.shadow = { size, size, size + 16, f.room->dark, nullptr };
	for (int k = 0; k < 3; k++) {
		f.from[0][k] = side[k] / f.grain;
		f.from[1][k] = up[k] / f.grain;
		f.from[2][k] = way[k];
	}
	f.from[0][3] = 0.5f * size - 0.5f * (low[0] + high[0]) / f.grain;
	f.from[1][3] = 0.5f * size - 0.5f * (low[1] + high[1]) / f.grain;
	f.from[2][3] = 0;
	float world[3][4]; // the same for places in the world
	multiply(&f.from[0][0], f.view, &world[0][0]);
	ask(p_cut, p_cuts, p_glass, p_glasses, world);
	MeshStorage *meshes = MeshStorage::get_singleton();
	struct Caster {
		float near_;
		uint32_t which;
		bool operator<(const Caster &p_other) const { return near_ > p_other.near_; }
	};
	uint32_t *list = f.room->count, those = 0; // borrowed
	Caster *key = (Caster *)f.room->run_who; // this too, and what follows it
	for (uint32_t n = 0; n < p_scenario->instance_data.size() && those < TRIANGLES / 4; n++) {
		const Cull::InstanceData &d = p_scenario->instance_data[n];
		uint32_t type = d.flags & Cull::InstanceData::FLAG_BASE_TYPE_MASK;
		if (!(d.flags & Cull::InstanceData::FLAG_CAST_SHADOWS) || (type != RSE::INSTANCE_MESH && type != RSE::INSTANCE_MULTIMESH)) {
			continue;
		}
		const float *bounds = p_scenario->instance_aabbs[n].bounds;
		float near_;
		if (thrown(world, bounds, bounds + 3, near_)) {
			key[those++] = { near_, n };
		}
	}
	// what is nearest to the sun comes first and hides the others
	SortArray<Caster>().sort(key, those);
	for (uint32_t t = 0; t < those; t++) {
		list[t] = key[t].which;
	}
	for (uint32_t t = 0; t < those; t++) {
		if (t % 8 == 0) {
			send_for_things(list + t, those - t, p_scenario);
		}
		uint32_t n = list[t], type = p_scenario->instance_data[n].flags & Cull::InstanceData::FLAG_BASE_TYPE_MASK;
		const float *bounds = p_scenario->instance_aabbs[n].bounds;
		Cull::Instance *i = p_scenario->instance_data[n].instance;
		float model[12];
		rows_of(i->transform, model);
		if (type == RSE::INSTANCE_MESH) {
			DummyMesh *mesh = meshes->get_mesh(i->base);
			DummySkeleton *bones = i->skeleton.is_valid() ? meshes->get_skeleton(i->skeleton) : nullptr;
			if (mesh) {
				throw_(i, mesh, world, model, bones && bones->size ? bones->bones.ptr() : nullptr, bounds);
			}
			continue;
		}
		DummyMultiMesh *all = meshes->get_multimesh(i->base);
		DummyMesh *mesh = all ? meshes->get_mesh(all->mesh) : nullptr;
		if (!mesh || all->flat) {
			continue;
		}
		float radius = mesh->aabb.size.length() * 0.5f;
		Vector3 at = mesh->aabb.get_center();
		const float *rows = all->buffer.ptr();
		for (int q = 0; q < (all->visible >= 0 ? all->visible : all->instances); q++, rows += all->stride) {
			float there[12], low_[3], high_[3], big = 0;
			multiply(model, rows, there);
			for (int k = 0; k < 3; k++) {
				big = MAX(big, there[k] * there[k] + there[4 + k] * there[4 + k] + there[8 + k] * there[8 + k]);
			}
			for (int k = 0; k < 3; k++) {
				float c = there[4 * k] * at.x + there[4 * k + 1] * at.y + there[4 * k + 2] * at.z + there[4 * k + 3];
				low_[k] = c - radius * sqrtf(big);
				high_[k] = c + radius * sqrtf(big);
			}
			float near_;
			if (thrown(world, low_, high_, near_)) {
				throw_(i, mesh, world, there, nullptr, nullptr);
			}
		}
	}
}

// Puts the dots of one thing into the batch. They begin at `from` in the list and are sorted by its triangles.
static void dress(const Thing &job, uint32_t from) {
	Room *o = f.room;
	uint32_t carried = NOBODY;
	SoftRows r;
	const uint8_t *three[3];
	bool moves = job.look->fill.code->moves;
	for (uint32_t first_ = job.first; first_ < job.end; first_ += 16) {
		I ends = _mm512_loadu_si512(o->count + first_);
		M on = first(job.end - first_) & _mm512_cmpneq_epi32_mask(ends, _mm512_alignr_epi32(ends, seti(from), 15)); // most triangles show nothing
		for (; on; on &= on - 1) {
			uint32_t t = first_ + __builtin_ctz(on), to = o->count[t], which = o->triangle[t];
			const Place &place = o->place[which >> 8];
			if (carried != which >> 8) {
				carried = which >> 8;
				r = soft_rows(job.surface, *place.patch);
				three[0] = moves ? r.d : r.a;
				three[1] = moves ? r.e : r.b;
				three[2] = moves ? r.f : r.c;
				carry(job, r, *place.patch);
			}
			uint32_t k = which & 255, corner[3] = { r.d[k], r.e[k], r.f[k] };
			fill(job, corner, three_of(three, k, place.vertex).p, o->list + from, to - from);
			from = to;
		}
	}
}

// Whether both wear the same, with the same numbers.
static inline bool alike(const Thing &a, const Thing &b) { return a.look == b.look && a.look->own.is_empty(); }

// Whether the dots of b may be coloured together with those of a that wait, for two that are alike. b is then lit by the lamps of both: where a lamp does not reach it adds nothing.
static bool join(const Thing &a, Thing &b, uint32_t p_dots) {
	const SoftCode *code = a.look->fill.code;
	if (code->dots_ask_thing) {
		return false;
	}
	if (!waiting || a.lamps == b.lamps) {
		return true;
	}
	if (code->own_light) {
		return false;
	}
	uint64_t both = a.lamps | b.lamps;
	if (((a.lamps ^ b.lamps) & f.choosy) || __builtin_popcountll(both ^ a.lamps) * (waiting + 15) + __builtin_popcountll(both ^ b.lamps) * (p_dots + 15) > 512) { // that would cost more than it spares
		return false;
	}
	b.lamps = both;
	return true;
}

static void color(const uint32_t *p_solid, uint32_t p_many) { // every dot that shows a solid thing
	Room *o = f.room;
	uint32_t *count = o->count, *who_ = o->run_who, *begin_ = o->run_begin;
	memset(count, 0, (f.triangles + 2) * 4);
	uint32_t runs = 0; // dots side by side that show the same triangle
	const I ways = _mm512_cvtps_epi32(ramp()), nobody = seti(f.triangles); // the sky counts as one more triangle
	for (int y = 0; y < f.high; y++) {
		const uint32_t *who = f.who + y * f.stride;
		for (int x = 0; x < f.wide; x += 16) {
			I here = _mm512_min_epu32(_mm512_loadu_si512(who + x), nobody), left = x ? _mm512_min_epu32(_mm512_loadu_si512(who + x - 1), nobody) : _mm512_alignr_epi32(here, seti(-1), 15);
			M other = first(f.wide - x) & _mm512_cmpneq_epi32_mask(here, left);
			_mm512_storeu_si512(who_ + runs, _mm512_maskz_compress_epi32(other, here));
			_mm512_storeu_si512(begin_ + runs, _mm512_maskz_compress_epi32(other, _mm512_add_epi32(ways, seti(y * f.wide + x))));
			runs += __builtin_popcount(other);
		}
	}
	begin_[runs] = f.wide * f.high;
	for (uint32_t i = 0; i < runs; i++) {
		count[who_[i]] += begin_[i + 1] - begin_[i];
	}
	uint32_t sum = 0;
	for (uint32_t i = 0; i < f.triangles; i++) {
		uint32_t n = count[i];
		count[i] = sum;
		sum += n;
	}
	count[f.triangles] = sum;
	for (uint32_t i = 0, y = 0, end = f.wide; i < runs; i++) {
		while (begin_[i] >= end) {
			end += f.wide;
			y++;
		}
		uint32_t t = who_[i], many = begin_[i + 1] - begin_[i], dot = y << 16 | (begin_[i] + f.wide - end);
		if (t == f.triangles) {
			continue;
		}
		uint32_t *to = o->list + count[t];
		count[t] += many;
		for (uint32_t k = 0; k < many; k += 16) {
			_mm512_mask_storeu_epi32(to + k, first(many - k), _mm512_add_epi32(ways, seti(dot + k)));
		}
	}
	struct Visible {
		uint64_t like; // the same for things that look alike
		uint32_t job, from, many;
		bool operator<(const Visible &p_other) const { return like != p_other.like ? like < p_other.like : from < p_other.from; }
	};
	LocalVector<Visible> visible;
	uint32_t from = 0;
	for (uint32_t i = 0; i < p_many; i++) {
		const Job &job = o->job[p_solid[i]];
		uint32_t to = job.first == job.end ? from : count[job.end - 1];
		if (to > from) {
			visible.push_back({ (uint64_t)o->group[job.group].look << 16 ^ (job.lamps * 0x9E3779B97F4A7C15ull >> 48), p_solid[i], from, to - from });
		}
		from = to;
	}
	visible.sort();
	Thing two[2]; // this one and the one before
	int which = 0;
	bool shells = false;
	for (uint32_t i = 0; i < visible.size(); i++) {
		if (i + 3 < visible.size()) {
			const Job &soon = o->job[visible[i + 3].job];
			send_for(&o->group[soon.group], sizeof(Group));
			if (soon.first < soon.end) {
				const Place &there = o->place[o->triangle[soon.first] >> 8];
				send_for((const uint8_t *)o->group[soon.group].surface + there.patch->at, 512);
			}
		}
		const Job &job = o->job[visible[i].job];
		const Group &g = o->group[job.group];
		Thing &now = two[which], &last = two[which ^ 1];
		unfold(job, g, now);
		model_of(job, g, now.model);
		bool like = i > 0 && alike(last, now);
		if (i > 0 && !(like && join(last, now, visible[i].many))) {
			shade(last);
		}
		begin(now, like);
		dress(now, visible[i].from);
		shells |= g.over[0] != nullptr;
		which ^= 1;
	}
	if (visible.size()) {
		shade(two[which ^ 1]);
	}
	for (uint32_t i = 0; i < visible.size() && shells; i++) {
		const Job &job = o->job[visible[i].job];
		const Group &g = o->group[job.group];
		for (const SoftLook *l : g.over) {
			if (l) {
				Thing shell;
				unfold(job, g, shell);
				model_of(job, g, shell.model);
				shell.look = l;
				shell.kind = SoftLook::GLASS;
				shell.veil = l->fill.code->own_alpha ? 1 : 1 - g.who->transparency;
				shell.fronts = l->cull != g.look->cull && !job.simple; // in a simple form of a wing its back may show where its front should
				begin(shell);
				dress(shell, visible[i].from);
				shade(shell);
			}
		}
	}
}

// ---- light, sky, camera ------------------------------------------------------------------------------------------------------
static void lights_of(Cull::Scenario *p_scenario) {
	LightStorage *all = LightStorage::get_singleton();
	f.suns = f.lamps = 0;
	f.dark = -1;
	for (Cull::Instance *i : p_scenario->directional_lights) {
		DummyLight *l = all->get_light(i->base);
		if (!l || !i->visible || f.suns == 4 || l->sky_mode == RSE::LIGHT_DIRECTIONAL_SKY_MODE_SKY_ONLY) {
			continue;
		}
		Sun &s = f.sun[f.suns++];
		Vector3 way = i->transform.basis.get_column(2).normalized();
		float power = l->param[RSE::LIGHT_PARAM_ENERGY] * (l->negative ? -1 : 1);
		for (int k = 0; k < 3; k++) {
			s.way[k] = f.view[4 * k] * way.x + f.view[4 * k + 1] * way.y + f.view[4 * k + 2] * way.z;
			s.light[k] = soft_linear(l->color[k]) * power;
		}
		if (l->shadow && f.dark < 0) {
			f.dark = f.suns - 1;
			f.veil = l->param[RSE::LIGHT_PARAM_SHADOW_OPACITY];
			f.shadow_reach = l->param[RSE::LIGHT_PARAM_SHADOW_MAX_DISTANCE];
		}
		if (f.suns == 1) {
			for (int k = 0; k < 3; k++) {
				f.sky_sun[k] = way[k];
				f.sky_sun[3 + k] = soft_linear(l->color[k]);
			}
			f.sky_sun[6] = power;
			f.sky_sun[7] = Math::deg_to_rad(l->param[RSE::LIGHT_PARAM_SIZE]);
		}
	}
}

static void lamp(Cull::Instance *p_instance) {
	DummyLight *l = LightStorage::get_singleton()->get_light(p_instance->base);
	if (!l || f.lamps == 512 || (l->type != RSE::LIGHT_OMNI && l->type != RSE::LIGHT_SPOT)) {
		return;
	}
	float power = l->param[RSE::LIGHT_PARAM_ENERGY] * (l->negative ? -1 : 1);
	Vector3 at = p_instance->transform.origin;
	if (l->fades) {
		float far = at.distance_to(Vector3(f.eye[0], f.eye[1], f.eye[2]));
		float gone = l->fade_begin + l->fade_length;
		if (far > gone) {
			return;
		}
		if (far > l->fade_begin) {
			power *= 1 - Math::smoothstep(l->fade_begin, gone, far);
		}
	}
	if (power == 0) {
		return;
	}
	Lamp &a = f.lamp[f.lamps++];
	Vector3 way = -p_instance->transform.basis.get_column(2).normalized();
	for (int k = 0; k < 3; k++) {
		a.where[k] = at[k];
		a.at[k] = f.view[4 * k] * at.x + f.view[4 * k + 1] * at.y + f.view[4 * k + 2] * at.z + f.view[4 * k + 3];
		a.way[k] = f.view[4 * k] * way.x + f.view[4 * k + 1] * way.y + f.view[4 * k + 2] * way.z;
		a.light[k] = soft_linear(l->color[k]) * power;
	}
	a.reach = MAX(l->param[RSE::LIGHT_PARAM_RANGE], 0.001f);
	a.fade = l->param[RSE::LIGHT_PARAM_ATTENUATION];
	a.narrow = l->type == RSE::LIGHT_SPOT ? cosf(Math::deg_to_rad(l->param[RSE::LIGHT_PARAM_SPOT_ANGLE])) : -2;
	a.rim = l->param[RSE::LIGHT_PARAM_SPOT_ATTENUATION];
	a.layers = l->cull_mask;
}

static void prepare_sky(const SoftFill &p_fill) {
	memcpy(f.given + G_OWN, p_fill.values.ptr(), p_fill.values.size() * 4);
	((uint32_t *)f.given)[G_SKY] = f.suns ? ~0u : 0;
	for (int k = 0; k < 3; k++) {
		f.given[G_SKY + 1 + k] = f.sky_sun[k];
		f.given[G_SKY + 4 + k] = f.sky_sun[3 + k];
	}
	f.given[G_SKY + 7] = f.sky_sun[6];
	f.given[G_SKY + 8] = f.sky_sun[7];
	running = { f.room->work, p_fill.pictures.ptr(), &f.planes, f.depth, f.given };
	worn = nullptr;
	soft_prepare(p_fill.code, running, f.given);
}

static void light_of_sky(const float p_way[3][16], float r_seen[3][16]) {
	const SoftCode *code = f.sky->light.code;
	prepare_sky(f.sky->light);
	float *in = running.work + code->same * 16;
	for (int k = 0; k < 3; k++) {
		memcpy(in + (IN_LIGHT + k) * SOFT_BATCH, p_way[k], 64);
	}
	memset(in + IN_X * SOFT_BATCH, 0, 64);
	memset(in + IN_Y * SOFT_BATCH, 0, 64);
	soft_run(code->dot, code, running, 16);
	for (int k = 0; k < 3; k++) {
		_mm512_storeu_ps(r_seen[k], mul(from(code->out[OUT_ALBEDO + k], 0), set1(f.sky_power)));
	}
}

static void air_of(RID p_environment) {
	RendererSceneRender *r = Cull::singleton->scene_render;
	f.fog = f.adjust = false;
	f.sky = nullptr;
	f.tone = 0;
	f.exposure = f.white = 1;
	for (int i = 0; i < 3; i++) {
		for (int k = 0; k < 3; k++) {
			f.ambient[i][k] = 0;
		}
		f.background[i] = soft_linear(0.3f);
	}
	if (!r || !r->is_environment(p_environment)) {
		return;
	}
	RSE::EnvironmentBG kind = r->environment_get_background(p_environment);
	float energy = r->environment_get_bg_energy_multiplier(p_environment);
	auto light_of = [](const Color &c, int k) { return soft_linear(c[k]); };
	Color flat = r->environment_get_bg_color(p_environment);
	if (kind == RSE::ENV_BG_CLEAR_COLOR) {
		flat = RSG::texture_storage->get_default_clear_color();
	}
	for (int k = 0; k < 3; k++) {
		f.background[k] = light_of(flat, k) * energy;
	}
	RSE::EnvironmentAmbientSource source = r->environment_get_ambient_source(p_environment);
	bool by_sky = source == RSE::ENV_AMBIENT_SOURCE_SKY || (source == RSE::ENV_AMBIENT_SOURCE_BG && kind == RSE::ENV_BG_SKY), own = source == RSE::ENV_AMBIENT_SOURCE_BG && !by_sky;
	float share = by_sky ? r->environment_get_ambient_sky_contribution(p_environment) : 0;
	float hazy = r->environment_get_fog_enabled(p_environment) ? r->environment_get_fog_aerial_perspective(p_environment) : 0; // how much of the fog's colour is the sky's
	if (kind == RSE::ENV_BG_SKY || share > 0) {
		const RasterizerSceneDummy::Sky *sky = static_cast<RasterizerSceneDummy *>(r)->sky_owner.get_or_null(r->environment_get_sky(p_environment));
		f.sky = sky ? soft_look(sky->material, f.number, RSE::SHADER_SKY) : nullptr;
		if (f.sky && !f.sky->fill.code) {
			f.sky = nullptr;
		}
		f.sky_power = energy;
	}
	float above[3][3] = {}; // the light of the whole sky on something that looks up, aside, down
	if (f.sky && f.sky->light.code && (share > 0 || hazy > 0)) {
		alignas(64) float way[3][16], seen[3][16];
		for (int i = 0; i < 16; i++) { // evenly over the ball
			float y = 1 - (i + 0.5f) / 8, r_ = sqrtf(1 - y * y);
			way[0][i] = r_ * cosf(i * 2.39996323f);
			way[1][i] = y;
			way[2][i] = r_ * sinf(i * 2.39996323f);
		}
		light_of_sky(way, seen);
		for (int i = 0; i < 3; i++) {
			float sum = 0;
			for (int j = 0; j < 16; j++) {
				float y = way[1][j], part = i == 0 ? MAX(y, 0.0f) : i == 2 ? MAX(-y, 0.0f) : sqrtf(1 - y * y) * 0.318f;
				sum += part;
				for (int k = 0; k < 3; k++) {
					above[i][k] += part * seen[k][j];
				}
			}
			for (int k = 0; k < 3; k++) {
				above[i][k] /= sum;
			}
		}
	}
	Color soft = own ? flat : r->environment_get_ambient_light(p_environment);
	float strong = own ? energy : r->environment_get_ambient_light_energy(p_environment);
	for (int i = 0; i < 3 && source != RSE::ENV_AMBIENT_SOURCE_DISABLED; i++) {
		for (int k = 0; k < 3; k++) {
			f.ambient[i][k] = Math::lerp(strong * light_of(soft, k), above[i][k], share);
		}
	}
	f.sky = kind == RSE::ENV_BG_SKY ? f.sky : nullptr;
	if (r->environment_get_fog_enabled(p_environment)) {
		f.fog = true;
		f.fog_mode = r->environment_get_fog_mode(p_environment);
		Color c = r->environment_get_fog_light_color(p_environment);
		for (int k = 0; k < 3; k++) {
			f.fog_color[k] = Math::lerp(light_of(c, k) * r->environment_get_fog_light_energy(p_environment), above[1][k], hazy);
		}
		f.fog_density = r->environment_get_fog_density(p_environment);
		f.fog_begin = r->environment_get_fog_depth_begin(p_environment);
		f.fog_end = r->environment_get_fog_depth_end(p_environment);
		f.fog_end = f.fog_end > 0 ? f.fog_end : f.far_;
		f.fog_curve = r->environment_get_fog_depth_curve(p_environment);
		f.fog_height = r->environment_get_fog_height(p_environment);
		f.fog_height_density = r->environment_get_fog_height_density(p_environment);
		f.fog_sky = r->environment_get_fog_sky_affect(p_environment);
	}
	f.tone = r->environment_get_tone_mapper(p_environment);
	f.exposure = r->environment_get_exposure(p_environment);
	RendererEnvironmentStorage::TonemapParameters tone = r->environment_get_tonemap_parameters(p_environment, false, 1.0);
	f.white = f.tone == RSE::ENV_TONE_MAPPER_REINHARD ? tone.white_squared : tone.white_tonemapped;
	f.agx[0] = tone.awp_contrast;
	f.agx[1] = tone.awp_toe_a;
	f.agx[2] = tone.awp_slope;
	f.agx[3] = tone.awp_w;
	f.adjust = r->environment_get_adjustments_enabled(p_environment);
	f.brightness = r->environment_get_adjustments_brightness(p_environment);
	f.contrast = r->environment_get_adjustments_contrast(p_environment);
	f.saturation = r->environment_get_adjustments_saturation(p_environment);
}

// The sky is looked at where every second column and row cross; what lies between is mixed, or looked at as well where the four around it are not alike.
static void sky_at(const uint32_t *p_dots, int p_many, float *const p_to[3], int p_finer) {
	const SoftCode *code = f.sky->fill.code;
	float *in = running.work + code->same * 16;
	for (int i = 0; i < p_many; i += 16) {
		I dot = _mm512_loadu_si512(p_dots + i);
		V px = add(_mm512_cvtepi32_ps(_mm512_and_si512(dot, seti(0xFFFF))), set1(0.5f)), py = add(_mm512_cvtepi32_ps(_mm512_srli_epi32(dot, 16)), set1(0.5f)), ray[3];
		for (int k = 0; k < 3; k++) {
			ray[k] = mad(set1(f.ray[0][k]), px, mad(set1(f.ray[1][k]), py, set1(f.ray[2][k])));
		}
		V one = rsqrt(mad(ray[0], ray[0], mad(ray[1], ray[1], mul(ray[2], ray[2]))));
		for (int k = 0; k < 3; k++) {
			_mm512_storeu_ps(in + (IN_LIGHT + k) * SOFT_BATCH + i, mul(ray[k], one));
		}
		_mm512_storeu_ps(in + IN_X * SOFT_BATCH + i, px);
		_mm512_storeu_ps(in + IN_Y * SOFT_BATCH + i, py);
	}
	soft_run(code->dot, code, running, p_many);
	for (int i = 0; i < p_many; i += 16) {
		I dot = _mm512_loadu_si512(p_dots + i);
		I to = _mm512_add_epi32(_mm512_mullo_epi32(_mm512_srli_epi32(dot, 16 + p_finer), seti(f.stride)), _mm512_srli_epi32(_mm512_and_si512(dot, seti(0xFFFF)), p_finer));
		for (int k = 0; k < 3; k++) {
			V c = mul(from(code->out[OUT_ALBEDO + k], i), set1(f.sky_power));
			_mm512_mask_i32scatter_ps(p_to[k], first(p_many - i), to, f.fog ? lerp(c, set1(f.fog_color[k]), set1(f.fog_sky)) : c, 4);
		}
	}
}

static void background() {
	typedef uint16_t Row[SOFT_WIDE / 16 + 2];
	Row *open = (Row *)f.room->count; // where the sky is seen, with a rim of nothing
	int groups = (f.wide + 15) / 16, many = 0;
	uint32_t dots[SOFT_BATCH + 16];
	bool any = false;
	for (int y = 0; y < f.high; y++) {
		open[y][0] = open[y][groups + 1] = 0;
		for (int g = 0; g < groups; g++) {
			M on = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(f.who + y * f.stride + 16 * g), seti(-1)) & first(f.wide - 16 * g);
			open[y][g + 1] = on;
			any |= on != 0;
			if (on && !f.sky) {
				for (int k = 0; k < 3; k++) {
					_mm512_mask_storeu_ps(f.paint[k] + y * f.stride + 16 * g, on, set1(f.fog ? Math::lerp(f.background[k], f.fog_color[k], f.fog_sky) : f.background[k]));
				}
			}
		}
	}
	if (!f.sky || !any) {
		return;
	}
	prepare_sky(f.sky->fill);
	auto look = [&](I p_dot, M on, float *const p_to[3], int p_finer) {
		_mm512_storeu_si512(dots + many, _mm512_maskz_compress_epi32(on, p_dot));
		many += __builtin_popcount(on);
		if (many >= SOFT_BATCH) {
			sky_at(dots, SOFT_BATCH, p_to, p_finer);
			many -= SOFT_BATCH;
			_mm512_storeu_si512(dots, _mm512_loadu_si512(dots + SOFT_BATCH));
		}
	};
	auto rest = [&](float *const p_to[3], int p_finer) {
		if (many) {
			sky_at(dots, many, p_to, p_finer);
		}
		many = 0;
	};
	const I ways = _mm512_cvtps_epi32(ramp()), half = _mm512_srli_epi32(ways, 1);
	for (int y = 0; y <= f.high; y += 2) {
		for (int g = 0; g <= groups; g += 2) {
			uint64_t near_ = 0; // the dot before these 32, and they
			for (int j = MAX(y - 1, 0); j <= MIN(y + 1, f.high - 1); j++) {
				near_ |= open[j][g] >> 15 | (uint64_t)open[j][g + 1] << 1 | (g + 2 <= groups ? (uint64_t)open[j][g + 2] << 17 : 0);
			}
			near_ |= near_ >> 1 | near_ >> 2; // a node serves the dot before it, its own and the next
			M on = _pext_u32(near_, 0x55555555);
			if (on) {
				look(_mm512_add_epi32(seti(y << 16 | g * 16), _mm512_slli_epi32(ways, 1)), on, f.copy, 1);
			}
		}
	}
	rest(f.copy, 1);
	for (int y = 0; y < f.high; y++) {
		for (int g = 0; g < groups; g++) {
			M on = open[y][g + 1];
			if (!on) {
				continue;
			}
			int at = (y >> 1) * f.stride + 8 * g, below = at + (y & 1) * f.stride;
			M alike = 0xFFFF;
			V c[3];
			for (int k = 0; k < 3; k++) {
				V p[4] = { _mm512_loadu_ps(f.copy[k] + at), _mm512_loadu_ps(f.copy[k] + at + 1), _mm512_loadu_ps(f.copy[k] + below), _mm512_loadu_ps(f.copy[k] + below + 1) };
				for (V &q : p) {
					q = _mm512_permutexvar_ps(half, q);
				}
				p[1] = _mm512_mask_mov_ps(p[0], 0xAAAA, p[1]);
				p[3] = _mm512_mask_mov_ps(p[2], 0xAAAA, p[3]);
				V low = vmin(vmin(p[0], p[1]), vmin(p[2], p[3])), top = vmax(vmax(p[0], p[1]), vmax(p[2], p[3]));
				alike &= le(sub(top, low), mad(top, set1(0.08f), set1(0.004f)));
				c[k] = mul(add(add(p[0], p[1]), add(p[2], p[3])), set1(0.25f));
			}
			for (int k = 0; k < 3; k++) {
				_mm512_mask_storeu_ps(f.paint[k] + y * f.stride + 16 * g, on & alike, c[k]);
			}
			if (on & ~alike) {
				look(_mm512_add_epi32(seti(y << 16 | g * 16), ways), on & ~alike, f.paint, 0);
			}
		}
	}
	rest(f.paint, 0);
}

static bool camera(RendererViewport::Viewport *p_viewport, int p_wide, int p_high, Cull::Scenario *&r_scenario, RID &r_environment, uint32_t &r_layers) {
	Cull *cull = Cull::singleton;
	Cull::Camera *c = cull->camera_owner.get_or_null(p_viewport->camera);
	r_scenario = cull->scenario_owner.get_or_null(p_viewport->scenario);
	if (!c || !r_scenario) {
		return false;
	}
	r_environment = c->env.is_valid() ? c->env : r_scenario->environment.is_valid() ? r_scenario->environment : r_scenario->fallback_environment;
	r_layers = c->visible_layers;
	Projection p;
	float aspect = (float)p_wide / p_high;
	if (c->type == Cull::Camera::ORTHOGONAL) { // from far away with a long lens it looks the same
		float back = 400 * c->size;
		p.set_perspective(Math::rad_to_deg(2 * atanf(0.5f * c->size / back)), aspect, back + c->znear, back + c->zfar, c->vaspect);
	} else if (c->type == Cull::Camera::FRUSTUM) {
		p.set_frustum(c->size, aspect, c->offset, c->znear, c->zfar, c->vaspect);
	} else {
		p.set_perspective(c->fov, aspect, c->znear, c->zfar, c->vaspect);
	}
	Transform3D t = c->transform.orthonormalized();
	if (c->type == Cull::Camera::ORTHOGONAL) {
		t.origin += t.basis.get_column(2) * 400 * c->size;
	}
	Transform3D view = t.affine_inverse();
	float rows[12];
	rows_of(view, rows);
	f.wide = p_wide;
	f.high = p_high;
	f.near_ = p.get_z_near();
	float px = p.columns[0][0], py = p.columns[1][1], ox = p.columns[2][0], oy = p.columns[2][1];
	for (int j = 0; j < 4; j++) {
		float x = rows[j], y = rows[4 + j], z = rows[8 + j];
		f.screen[0][j] = 0.5f * p_wide * (px * x + ox * z - z);
		f.screen[1][j] = 0.5f * p_high * (-py * y - oy * z - z);
		f.screen[2][j] = -z;
	}
	Vector3 right = t.basis.get_column(0), up = t.basis.get_column(1), back = t.basis.get_column(2);
	float *g = f.given, near_ = p.get_z_near(), far_ = p.get_z_far();
	memset(g, 0, sizeof f.given);
	g[G_TIME] = (Engine::get_singleton()->get_physics_frames() % 216000) / 60.0f;
	g[G_SCREEN] = SOFT_WIDE; // patterns that count dots keep their size on small pictures
	g[G_SCREEN + 1] = SOFT_HIGH;
	g[G_DOT] = 1.0f / p_wide;
	g[G_DOT + 1] = 1.0f / p_high;
	g[G_RAY] = 2 / (p_wide * px);
	g[G_RAY + 1] = (ox - 1) / px;
	g[G_RAY + 2] = -2 / (p_high * py);
	g[G_RAY + 3] = (oy + 1) / py;
	memcpy(f.view, rows, sizeof f.view);
	for (int i = 0; i < 4; i++) {
		for (int j = 0; j < 3; j++) {
			g[G_VIEW + 4 * i + j] = rows[4 * j + i];
			g[G_INV_VIEW + 4 * i + j] = i < 3 ? t.basis.rows[j][i] : t.origin[j];
		}
	}
	float a = near_ / (far_ - near_), b = a * far_;
	f.far_ = far_;
	const float there[16] = { px, 0, 0, 0, 0, -py, 0, 0, ox, -oy, a, -1, 0, 0, b, 0 };
	const float back_[16] = { 1 / px, 0, 0, 0, 0, -1 / py, 0, 0, 0, 0, 0, 1 / b, ox / px, oy / py, -1, a / b };
	memcpy(g + G_PROJECTION, there, sizeof there);
	memcpy(g + G_INV_PROJECTION, back_, sizeof back_);
	for (int k = 0; k < 3; k++) {
		f.up[k] = rows[4 * k + 1];
		f.eye[k] = t.origin[k];
		f.look[k] = -back[k];
		f.ray[0][k] = right[k] * 2 / (p_wide * px);
		f.ray[1][k] = -up[k] * 2 / (p_high * py);
		f.ray[2][k] = right[k] * (ox - 1) / px + up[k] * (oy + 1) / py - back[k];
	}
	f.lod = 2 / (p_high * py); // metres under a dot, a metre away
	return true;
}

static inline float largest_of(const float *m) { // how much a matrix makes a thing larger
	float most = 0;
	for (int a = 0; a < 3; a++) {
		most = MAX(most, m[a] * m[a] + m[4 + a] * m[4 + a] + m[8 + a] * m[8 + a]);
	}
	return sqrtf(most);
}

static inline float volume_of(const float *m) { // below 0: it turns things inside out
	return m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
}

// Makes a group of every surface in every look it wears.
static void groups_of(Cull::Instance *i, DummyMesh *mesh, const float *model, const float *bones, const float *box, const DummyMultiMesh *p_many) {
	MaterialStorage *materials = MaterialStorage::get_singleton();
	for (int k = 0; k < mesh->surfaces.size(); k++) {
		const SoftSurface *s = soft_surface(mesh, k);
		if (!s) {
			continue;
		}
		RID material = i->material_override.is_valid() ? i->material_override : k < i->materials.size() && i->materials[k].is_valid() ? i->materials[k] : mesh->surfaces[k].material;
		Group *body = nullptr;
		int waves = -1;
		for (int pass = 0; pass < 3; pass++) {
			if (pass == 1) {
				DummyMaterial *m = materials->get_material(material);
				material = m ? m->next_pass : RID();
			} else if (pass == 2) {
				material = i->material_overlay;
			}
			if (pass > 0 && material.is_null()) {
				continue;
			}
			const SoftLook *l = soft_look(material, f.number);
			const SoftCode *code = l->fill.code;
			if (f.groups == GROUPS || !code || (l->kind == SoftLook::GLASS && l->mix < SoftLook::TIMES && code->constant[OUT_ALPHA] && code->value[OUT_ALPHA] <= 0)) {
				continue;
			}
			if (body && l->kind == SoftLook::GLASS && !code->moves && !l->see_through && !body->look->fill.code->moves && (l->cull == body->look->cull || (l->cull == SoftLook::BACK && body->look->cull == SoftLook::NONE)) && !body->over[1]) {
				body->over[body->over[0] != nullptr] = l;
				continue;
			}
			Group &g = f.room->group[f.groups++];
			g.over[0] = g.over[1] = nullptr;
			waves = waves < 0 ? code->moves && !code->on_screen : waves;
			g.waves = waves;
			g.veil = code->on_screen && code->reads_screen ? (float)f.wide / SOFT_WIDE : code->own_alpha ? 1 : 1 - i->transparency; // lines around things are as thin as a dot of the picture they were made for
			g.kind = g.veil < 0.999f ? SoftLook::GLASS : l->kind;
			if (pass == 0 && g.kind == SoftLook::SOLID) {
				body = &g;
			}
			g.surface = s;
			g.look = l;
			g.bones = bones && (s->has & SOFT_BONES) ? bones : nullptr;
			g.who = i;
			g.box = box;
			g.rows = p_many ? p_many->buffer.ptr() : nullptr;
			g.stride = p_many ? p_many->stride : 0;
			g.colors = p_many && p_many->colors;
			g.custom = p_many && p_many->custom;
			memcpy(g.model, model, sizeof g.model);
		}
	}
}

static void lamps_for(Job &j, uint32_t p_layers, const float *low, const float *high) {
	for (int a = 0; a < f.lamps; a += 16) {
		V d = zero();
		for (int k = 0; k < 3; k++) {
			V at = _mm512_load_ps(f.lamp_at[k] + a), q = vmax(vmax(sub(set1(low[k]), at), sub(at, set1(high[k]))), zero());
			d = mad(q, q, d);
		}
		j.lamps |= (uint64_t)(first(f.lamps - a) & lt(d, _mm512_load_ps(f.lamp_at[3] + a))) << a;
	}
	for (uint64_t left = j.lamps & f.choosy; left; left &= left - 1) {
		if (!(f.lamp[__builtin_ctzll(left)].layers & p_layers)) {
			j.lamps &= ~(left & -left);
		}
	}
}

// A job for each of these groups: a thing that lies in this box, near_ to far_ from the eye.
static inline void jobs_of(uint32_t p_group, uint32_t p_end, int p_number, float p_near, float p_far, float p_size, bool p_mirrored, const float *low, const float *high) {
	if (f.jobs + (p_end - p_group) > JOBS) {
		return;
	}
	uint32_t one = f.jobs;
	for (; p_group < p_end; p_group++) {
		Job &j = f.room->job[f.jobs++];
		if (f.jobs - 1 > one) {
			j = f.room->job[one];
			j.group = p_group;
			continue;
		}
		j = { 0, p_group, p_number, p_near, p_far, p_size, 0, 0, p_mirrored, false };
		if (f.lamps) {
			lamps_for(j, f.room->group[p_group].who->layer_mask, low, high);
		}
	}
}

// A mesh that is only there in full detail may ask to be made coarser, when it is so far away that nobody would see it.
static void wish(DummyMesh *mesh, float p_far, float p_size) {
	for (int k = 0; k < mesh->surfaces.size(); k++) {
		const SoftSurface *s = soft_surface(mesh, k);
		if (s && !s->coarse && s->triangles > 12 && p_far * f.lod * OFF > 0.15f * s->tile[0].level[0].grain * p_size) {
			soft_wish(mesh, k);
		}
	}
}

static void things(Cull::Scenario *p_scenario, uint32_t p_layers) {
	MeshStorage *meshes = MeshStorage::get_singleton();
	float planes[6][4], wide[5];
	planes_of(f.screen, planes);
	for (int k = 0; k < 5; k++) {
		wide[k] = sqrtf(planes[k][0] * planes[k][0] + planes[k][1] * planes[k][1] + planes[k][2] * planes[k][2]);
	}
	uint32_t many = p_scenario->instance_data.size();
	uint32_t *list = f.room->count, seen = 0; // borrowed
	for (uint32_t n = 0; n < many; n++) {
		const Cull::InstanceData &d = p_scenario->instance_data[n];
		uint32_t type = d.flags & Cull::InstanceData::FLAG_BASE_TYPE_MASK;
		if (type == RSE::INSTANCE_LIGHT) {
			lamp(d.instance);
			continue;
		}
		if (!(d.layer_mask & p_layers) || (type != RSE::INSTANCE_MESH && type != RSE::INSTANCE_MULTIMESH) || (d.flags & Cull::InstanceData::FLAG_CAST_SHADOWS_ONLY)) {
			continue;
		}
		const float *bounds = p_scenario->instance_aabbs[n].bounds;
		bool whole;
		if (meets(planes, bounds, bounds + 3, whole) && seen < TRIANGLES) {
			list[seen++] = n;
		}
	}
	if (f.lamps > 64) { // those whose light comes nearest to the eye
		auto far = [](const Lamp &a) { return sqrtf(a.at[0] * a.at[0] + a.at[1] * a.at[1] + a.at[2] * a.at[2]) - a.reach; };
		std::nth_element(f.lamp, f.lamp + 64, f.lamp + f.lamps, [&](const Lamp &a, const Lamp &b) { return far(a) < far(b); });
		f.lamps = 64;
	}
	f.choosy = 0;
	for (int a = 0; a < f.lamps; a++) {
		f.choosy |= (uint64_t)((f.lamp[a].layers & 0xFFFFF) != 0xFFFFF) << a;
		for (int k = 0; k < 3; k++) {
			f.lamp_at[k][a] = f.lamp[a].where[k];
		}
		f.lamp_at[3][a] = f.lamp[a].reach * f.lamp[a].reach;
	}
	for (uint32_t v = 0; v < seen; v++) {
		if (v % 8 == 0) {
			send_for_things(list + v, seen - v, p_scenario);
		}
		uint32_t n = list[v];
		const float *bounds = p_scenario->instance_aabbs[n].bounds;
		Cull::Instance *i = p_scenario->instance_data[n].instance;
		float middle = 0, half = 0;
		for (int k = 0; k < 3; k++) {
			middle += f.look[k] * (0.5f * (bounds[k] + bounds[3 + k]) - f.eye[k]);
			half += fabsf(f.look[k]) * 0.5f * (bounds[3 + k] - bounds[k]);
		}
		if (i->visibility_range_end > 0 || i->visibility_range_begin > 0) {
			float far = 0;
			for (int k = 0; k < 3; k++) {
				float q = 0.5f * (bounds[k] + bounds[3 + k]) - f.eye[k];
				far += q * q;
			}
			far = sqrtf(far);
			if ((i->visibility_range_end > 0 && far > i->visibility_range_end) || far < i->visibility_range_begin) {
				continue;
			}
		}
		float model[12];
		rows_of(i->transform, model);
		uint32_t group = f.groups;
		if (i->base_type == RSE::INSTANCE_MESH) {
			DummyMesh *mesh = meshes->get_mesh(i->base);
			if (!mesh) {
				continue;
			}
			DummySkeleton *skeleton = i->skeleton.is_valid() ? meshes->get_skeleton(i->skeleton) : nullptr;
			const float *bones = skeleton && skeleton->size ? skeleton->bones.ptr() : nullptr;
			groups_of(i, mesh, model, bones, bounds, nullptr);
			float size = largest_of(model), near_ = middle - half;
			bool mirrored = volume_of(model) < 0;
			if (bones) {
				for (; group < f.groups; group++) {
					const Group &g = f.room->group[group];
					float nearest = near_, large = size;
					if (g.bones && g.surface->tile[0].levels > 1) {
						posed(g.surface, bones, model, nearest, large);
					}
					jobs_of(group, group + 1, 0, nearest, middle + half, large, mirrored, bounds, bounds + 3);
				}
			} else {
				jobs_of(group, f.groups, 0, near_, middle + half, size, mirrored, bounds, bounds + 3);
			}
			wish(mesh, mesh->drawn.size() && mesh->surfaces.size() && soft_surface(mesh, 0) && soft_surface(mesh, 0)->tiles > 1 ? middle + half : near_, size);
			continue;
		}
		DummyMultiMesh *all = meshes->get_multimesh(i->base);
		DummyMesh *mesh = all ? meshes->get_mesh(all->mesh) : nullptr;
		if (!mesh || all->flat) {
			continue;
		}
		groups_of(i, mesh, model, nullptr, nullptr, all);
		if (group == f.groups) {
			continue;
		}
		AABB box = mesh->aabb;
		float radius = box.size.length() * 0.5f, farthest = -1e30f, largest = 0, turn = volume_of(model);
		Vector3 at = box.get_center();
		float most = 0; // how much the model may make a thing larger: exactly, when it does so alike in all directions
		for (int k = 0; k < 12; k++) {
			most += k % 4 < 3 ? model[k] * model[k] : 0;
		}
		float alike = largest_of(model);
		most = most <= 3.001f * alike * alike && fabsf(turn) >= 0.999f * alike * alike * alike ? alike : sqrtf(most);
		int count = all->visible >= 0 ? all->visible : all->instances;
		const float *rows = all->buffer.ptr();
		for (int q = 0; q < count; q++, rows += all->stride) {
			float x = rows[0] * at.x + rows[1] * at.y + rows[2] * at.z + rows[3], y = rows[4] * at.x + rows[5] * at.y + rows[6] * at.z + rows[7], z = rows[8] * at.x + rows[9] * at.y + rows[10] * at.z + rows[11];
			float c[3] = { model[0] * x + model[1] * y + model[2] * z + model[3], model[4] * x + model[5] * y + model[6] * z + model[7], model[8] * x + model[9] * y + model[10] * z + model[11] };
			float r = radius * most * largest_of(rows);
			bool out = false;
			for (int k = 0; k < 5; k++) {
				out |= planes[k][0] * c[0] + planes[k][1] * c[1] + planes[k][2] * c[2] + planes[k][3] + r * wide[k] < 0;
			}
			if (out) {
				continue;
			}
			float there[12];
			multiply(model, rows, there);
			float size = largest_of(there), far = f.look[0] * (c[0] - f.eye[0]) + f.look[1] * (c[1] - f.eye[1]) + f.look[2] * (c[2] - f.eye[2]);
			r = radius * size;
			float low[3] = { c[0] - r, c[1] - r, c[2] - r }, high[3] = { c[0] + r, c[1] + r, c[2] + r };
			jobs_of(group, f.groups, q, far - r, far + r, size, turn * volume_of(rows) < 0, low, high);
			if (far - r > farthest) {
				farthest = far - r;
				largest = size;
			}
		}
		wish(mesh, farthest, largest);
	}
}

// ---- out ---------------------------------------------------------------------------------------------------------------------
static inline V to_numbers(V c) { // from light to the numbers of a picture
	c = clamp01(c);
	V a = vsqrt(c), b = vsqrt(a), d = vsqrt(b);
	V r = mad(set1(0.585122381f), a, mad(set1(0.783140355f), b, mul(set1(-0.368262736f), d)));
	return pick(lt(c, set1(0.0031308f)), mul(c, set1(12.92f)), r);
}

// From light to the numbers of a picture, 0 to 1.
static void develop() {
	for (int y = 0; y < f.high; y++) {
		for (int x = 0; x < f.wide; x += 16) {
			V c[3];
			for (int k = 0; k < 3; k++) {
				c[k] = vmax(mul(_mm512_loadu_ps(f.paint[k] + y * f.stride + x), set1(f.exposure)), zero());
			}
			if (f.tone == RSE::ENV_TONE_MAPPER_REINHARD) {
				for (int k = 0; k < 3; k++) {
					c[k] = div(mul(c[k], mad(c[k], set1(1 / f.white), set1(1))), add(c[k], set1(1)));
				}
			} else if (f.tone == RSE::ENV_TONE_MAPPER_FILMIC) {
				const float A = 0.88f, B = 0.6f, C = 0.1f, D = 0.2f, E = 0.01f, F = 0.3f;
				for (int k = 0; k < 3; k++) {
					V q = c[k];
					q = sub(div(mad(q, mad(set1(A), q, set1(C * B)), set1(D * E)), mad(q, mad(set1(A), q, set1(B)), set1(D * F))), set1(E / F));
					c[k] = mul(q, set1(1 / f.white));
				}
			} else if (f.tone == RSE::ENV_TONE_MAPPER_ACES) {
				const float in[3][3] = { { 0.59719f, 0.35458f, 0.04823f }, { 0.07600f, 0.90834f, 0.01566f }, { 0.02840f, 0.13383f, 0.83777f } };
				const float out[3][3] = { { 1.60475f, -0.53108f, -0.07367f }, { -0.10208f, 1.10813f, -0.00605f }, { -0.00327f, -0.07276f, 1.07602f } };
				V q[3];
				for (int k = 0; k < 3; k++) {
					V a = mul(set1(1.8f), mad(c[0], set1(in[k][0]), mad(c[1], set1(in[k][1]), mul(c[2], set1(in[k][2])))));
					q[k] = div(sub(mul(a, add(a, set1(0.0245786f))), set1(0.000090537f)), mad(a, mad(set1(0.983729f), a, set1(0.432951f)), set1(0.238081f)));
				}
				for (int k = 0; k < 3; k++) {
					c[k] = mul(mad(q[0], set1(out[k][0]), mad(q[1], set1(out[k][1]), mul(q[2], set1(out[k][2])))), set1(1 / f.white));
				}
			} else if (f.tone == RSE::ENV_TONE_MAPPER_AGX) {
				const float in[3][3] = { { 0.544814746f, 0.373787398f, 0.081397855f }, { 0.140416948f, 0.754137555f, 0.105445497f }, { 0.088810420f, 0.178871756f, 0.732317824f } };
				const float out[3][3] = { { 1.964887412f, -0.855988496f, -0.108898916f }, { -0.299313365f, 1.326397965f, -0.027084600f }, { -0.164352743f, -0.238183969f, 1.402536712f } };
				V q[3];
				for (int k = 0; k < 3; k++) {
					V a = mad(c[0], set1(in[k][0]), mad(c[1], set1(in[k][1]), mul(c[2], set1(in[k][2]))));
					V s = sub(a, set1(0.18f)), g = mul(s, set1(f.agx[2]));
					s = add(div(mul(g, mad(s, set1(1 / f.agx[3]), set1(1))), mad(g, set1(1 / 0.82f), set1(1))), set1(0.18f));
					V t = vpow(a, set1(f.agx[0]));
					q[k] = vmin(pick(lt(a, set1(0.18f)), div(t, add(t, set1(f.agx[1]))), s), set1(1));
				}
				for (int k = 0; k < 3; k++) {
					c[k] = mad(q[0], set1(out[k][0]), mad(q[1], set1(out[k][1]), mul(q[2], set1(out[k][2]))));
				}
			}
			for (int k = 0; k < 3; k++) {
				c[k] = to_numbers(f.adjust ? mul(c[k], set1(f.brightness)) : c[k]);
			}
			if (f.adjust) {
				V sum = zero();
				for (int k = 0; k < 3; k++) {
					c[k] = lerp(set1(0.5f), c[k], set1(f.contrast));
					sum = add(sum, c[k]);
				}
				for (int k = 0; k < 3; k++) {
					c[k] = lerp(mul(sum, set1(1 / 3.0f)), c[k], set1(f.saturation));
				}
			}
			for (int k = 0; k < 3; k++) {
				_mm512_storeu_ps(f.paint[k] + y * f.stride + x, clamp01(c[k]));
			}
		}
	}
}

static void out(uint8_t *p_to) {
	const __m512i weave = _mm512_castsi128_si512(_mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1));
	const __m512i lanes = _mm512_broadcast_i32x4(_mm512_castsi512_si128(weave)), together = _mm512_setr_epi32(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 15, 15, 15, 15);
	for (int y = 0; y < f.high; y++) {
		uint8_t *to = p_to + 3 * y * f.wide;
		for (int x = 0; x < f.wide; x += 16) {
			I c[3];
			for (int k = 0; k < 3; k++) {
				c[k] = _mm512_cvtps_epi32(mul(clamp01(_mm512_loadu_ps(f.paint[k] + y * f.stride + x)), set1(255)));
			}
			I all = _mm512_or_si512(c[0], _mm512_or_si512(_mm512_slli_epi32(c[1], 8), _mm512_slli_epi32(c[2], 16)));
			all = _mm512_permutexvar_epi32(together, _mm512_shuffle_epi8(all, lanes));
			_mm512_mask_storeu_epi8(to + 3 * x, (1ull << (3 * MIN(16, f.wide - x))) - 1, all);
		}
	}
}

// Pictures laid on whatever stands in a box, as the round shadows of old consoles are.
static void stain(Cull::Scenario *p_scenario, uint32_t p_layers) {
	float planes[5][4], light[3]; // what falls on the ground
	planes_of(f.screen, planes);
	for (int k = 0; k < 3; k++) {
		light[k] = f.ambient[0][k];
		for (int s = 0; s < f.suns; s++) {
			const float *way = f.sun[s].way;
			light[k] += f.sun[s].light[k] * MAX(way[0] * f.up[0] + way[1] * f.up[1] + way[2] * f.up[2], 0.0f);
		}
	}
	for (uint64_t n = 0; n < p_scenario->instance_data.size(); n++) {
		const Cull::InstanceData &d = p_scenario->instance_data[n];
		const float *bounds = p_scenario->instance_aabbs[n].bounds;
		bool whole;
		if ((d.flags & Cull::InstanceData::FLAG_BASE_TYPE_MASK) != RSE::INSTANCE_DECAL || !(d.layer_mask & p_layers) || !meets(planes, bounds, bounds + 3, whole)) {
			continue;
		}
		const DummyDecal *a = TextureStorage::get_singleton()->get_decal(d.instance->base);
		const SoftTexture *t = a ? soft_texture(a->textures[RSE::DECAL_TEXTURE_ALBEDO]) : nullptr;
		if (!t) {
			continue;
		}
		Transform3D to = d.instance->transform.affine_inverse();
		float in[3][4]; // a dot -> the box: x and z from 0 to 1, y from -1 to 1
		for (int k = 0; k < 3; k++) {
			float one = (k == 1 ? 2 : 1) / a->size[k];
			for (int j = 0; j < 3; j++) {
				in[k][j] = (to.basis.rows[k].x * f.ray[j][0] + to.basis.rows[k].y * f.ray[j][1] + to.basis.rows[k].z * f.ray[j][2]) * one;
			}
			in[k][3] = (to.basis.rows[k].x * f.eye[0] + to.basis.rows[k].y * f.eye[1] + to.basis.rows[k].z * f.eye[2] + to.origin[k]) * one + (k == 1 ? 0 : 0.5f);
		}
		float x0 = f.wide, y0 = f.high, x1 = 0, y1 = 0;
		for (int i = 0; i < 8; i++) {
			float p[3];
			for (int k = 0; k < 3; k++) {
				p[k] = f.screen[k][3];
				for (int j = 0; j < 3; j++) {
					p[k] += f.screen[k][j] * bounds[(i >> j & 1) * 3 + j];
				}
			}
			float x = whole ? p[0] / p[2] : (i & 1) * f.wide, y = whole ? p[1] / p[2] : (i >> 1 & 1) * f.high;
			x0 = MIN(x0, x);
			x1 = MAX(x1, x);
			y0 = MIN(y0, y);
			y1 = MAX(y1, y);
		}
		V level = set1(MAX(log2f(t->was_wide / MAX(x1 - x0, 1.0f)), 0.0f));
		for (int y = MAX((int)y0, 0); y < MIN(y1 + 1, (float)f.high); y++) {
			for (int x = MAX((int)x0, 0) & ~15; x < MIN(x1 + 1, (float)f.wide); x += 16) {
				int at = y * f.stride + x;
				V near_ = _mm512_loadu_ps(f.depth + at), px = add(ramp(), set1(x + 0.5f)), q[3], c[4];
				M on = gt(near_, zero()) & first(f.wide - x);
				for (int k = 0; k < 3 && on; k++) {
					q[k] = mad(div(set1(1), near_), mad(px, set1(in[k][0]), set1(in[k][1] * (y + 0.5f) + in[k][2])), set1(in[k][3]));
					on &= ge(q[k], set1(k == 1 ? -1 : 0)) & le(q[k], set1(1));
				}
				if (!on) {
					continue;
				}
				soft_sample(t, q[0], q[2], level, false, false, true, 15, c);
				V fade = vpow(sub(set1(1), vabs(q[1])), pick(gt(q[1], zero()), set1(a->upper_fade), set1(a->lower_fade)));
				V alpha = mul(mul(c[3], fade), set1(a->modulate.a * a->albedo_mix));
				for (int k = 0; k < 3; k++) {
					V under = _mm512_loadu_ps(f.paint[k] + at);
					_mm512_mask_storeu_ps(f.paint[k] + at, on, lerp(under, mul(c[k], set1(soft_linear(a->modulate[k]) * light[k])), alpha));
				}
			}
		}
	}
}

// Which cells of the picture show something that lies in this box. What stands before it hides it; glass does not show.
static void seek(SoftSought &s) {
	s.state = SoftSought::GONE;
	s.dots = 0;
	memset(s.cells, 0, sizeof s.cells);
	float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f, nearest = 0;
	int out[5] = {};
	bool whole = true;
	for (int i = 0; i < 8; i++) {
		Vector3 at = s.box.xform(Vector3(i & 1, i >> 1 & 1, i >> 2));
		float p[3];
		for (int k = 0; k < 3; k++) {
			p[k] = f.screen[k][0] * at.x + f.screen[k][1] * at.y + f.screen[k][2] * at.z + f.screen[k][3];
		}
		out[0] += p[0] < 0;
		out[1] += p[0] > f.wide * p[2];
		out[2] += p[1] < 0;
		out[3] += p[1] > f.high * p[2];
		out[4] += p[2] < f.near_;
		whole &= p[2] >= f.near_;
		float one = 1 / MAX(p[2], f.near_);
		x0 = MIN(x0, p[0] * one);
		x1 = MAX(x1, p[0] * one);
		y0 = MIN(y0, p[1] * one);
		y1 = MAX(y1, p[1] * one);
		nearest = MAX(nearest, one);
	}
	if (out[0] == 8 || out[1] == 8 || out[2] == 8 || out[3] == 8 || out[4] == 8) {
		return;
	}
	int left = whole ? MAX((int)x0, 0) : 0, right = whole ? MIN((int)x1 + 1, f.wide) : f.wide, top = whole ? MAX((int)y0, 0) : 0, bottom = whole ? MIN((int)y1 + 1, f.high) : f.high;
	Transform3D to = s.box.affine_inverse();
	float in[3][4]; // a dot -> along the sides of the box
	for (int k = 0; k < 3; k++) {
		const Vector3 &row = to.basis.rows[k];
		for (int j = 0; j < 3; j++) {
			in[k][j] = row.x * f.ray[j][0] + row.y * f.ray[j][1] + row.z * f.ray[j][2];
		}
		in[k][3] = row.x * f.eye[0] + row.y * f.eye[1] + row.z * f.eye[2] + to.origin[k];
	}
	uint16_t count[SOFT_ROWS * SOFT_COLUMNS] = {};
	int first_row = f.high, last_row = -1;
	bool open = false; // somewhere one would see it if there were anything to see
	for (int y = top; y < bottom; y++) {
		for (int x = left & ~15; x < right; x += 16) {
			V depth = _mm512_loadu_ps(f.depth + y * f.stride + x), px = add(ramp(), set1(x + 0.5f)), far = div(set1(1), depth);
			M on = first(right - x) & ~first(MAX(left - x, 0));
			open |= (on & lt(depth, set1(nearest))) != 0;
			on &= gt(depth, zero());
			for (int k = 0; k < 3 && on; k++) {
				V q = mad(far, mad(px, set1(in[k][0]), set1(in[k][1] * (y + 0.5f) + in[k][2])), set1(in[k][3]));
				on &= ge(q, zero()) & le(q, set1(1));
			}
			for (uint32_t left_ = on; left_; left_ &= left_ - 1) {
				count[y * SOFT_ROWS / f.high * SOFT_COLUMNS + (x + __builtin_ctz(left_)) * SOFT_COLUMNS / f.wide]++;
			}
			if (on) {
				first_row = MIN(first_row, y);
				last_row = y;
				s.dots += __builtin_popcount(on);
			}
		}
	}
	const int cell = (f.wide / SOFT_COLUMNS) * (f.high / SOFT_ROWS);
	s.state = s.dots * 8 >= (uint32_t)cell && (last_row + 1 - first_row) * 30 >= f.high ? SoftSought::SEEN : s.dots || open ? SoftSought::UNSURE : SoftSought::GONE;
	int most = 0;
	for (uint16_t many : count) {
		most = MAX(most, (int)many);
	}
	for (int i = 0; i < SOFT_ROWS * SOFT_COLUMNS; i++) { // a cell it hardly touches shows something else
		s.cells[i / 32] |= (uint32_t)(count[i] > 0 && 4 * count[i] >= MIN(most, cell)) << (i % 32);
	}
}

// Puts jobs into order, near ones first. r_order has room for twice as many.
static void sort_near(uint32_t *r_order, uint32_t p_many) {
	const Job *job = f.room->job;
	uint32_t *other = f.room->count, *key = f.room->triangle; // borrowed
	for (int pass = 0; pass < 2; pass++) {
		uint32_t begin[257] = {}, shift = pass ? 24 : 16;
		if (pass == 0) {
			for (uint32_t i = 0; i < p_many; i++) {
				float a = MAX(job[r_order[i]].near_, 0.0f);
				memcpy(key + r_order[i], &a, 4);
			}
		}
		for (uint32_t i = 0; i < p_many; i++) {
			begin[(key[r_order[i]] >> shift & 255) + 1]++;
		}
		for (int k = 0; k < 256; k++) {
			begin[k + 1] += begin[k];
		}
		for (uint32_t i = 0; i < p_many; i++) {
			other[begin[key[r_order[i]] >> shift & 255]++] = r_order[i];
		}
		memcpy(r_order, other, 4 * p_many);
	}
}

struct Farther {
	bool operator()(uint32_t a, uint32_t b) const {
		const Job &p = f.room->job[a], &q = f.room->job[b];
		const SoftLook *l = f.room->group[p.group].look, *m = f.room->group[q.group].look;
		return l->priority != m->priority ? l->priority < m->priority : p.near_ + p.far_ > q.near_ + q.far_;
	}
};

// A look at a page brings its fifteen neighbours along, laying something down does not: this saves most of the page faults of a place that is new to this process.
static void glance(const void *p_at, size_t p_bytes) {
	for (uintptr_t a = (uintptr_t)p_at & ~0xFFFFull; a < (uintptr_t)p_at + p_bytes; a += 1 << 16) {
		(void)*(const volatile uint8_t *)MAX(a, (uintptr_t)p_at);
	}
}

} // namespace

LocalVector<SoftSought> soft_sought;

void soft_draw(uint8_t *p_to, int p_wide, int p_high) {
	Window *root = SceneTree::get_singleton() ? SceneTree::get_singleton()->get_root() : nullptr;
	RendererViewport::Viewport *view = root ? RSG::viewport->viewport_owner.get_or_null(root->get_viewport_rid()) : nullptr;
	if (!view) {
		memset(p_to, 0, 3 * p_wide * p_high);
		return;
	}
	Skeleton3D::hand_over_skins();
	Cull::singleton->update_dirty_instances();
	soft_keep();
	uint32_t number;
	f.room = (Room *)soft_canvas(number);
	f.wide = p_wide;
	f.high = p_high;
	f.stride = ((p_wide + 15) & ~15) + 16;
	f.dots = f.stride * p_high;
	f.depth = f.room->plane;
	f.who = (uint32_t *)(f.depth + f.dots);
	for (int k = 0; k < 3; k++) {
		f.paint[k] = f.depth + (2 + k) * f.dots;
	}
	f.sheet = { f.wide, f.high, f.stride, f.depth, f.who };
	f.planes = { f.wide, f.high, f.stride, { f.paint[0], f.paint[1], f.paint[2] }, {} };
	for (int k = 0; k < 3; k++) {
		f.planes.copy[k] = f.copy[k] = f.depth + (8 + k) * f.dots;
	}
	static bool known[256];
	if (!known[number]) {
		known[number] = true;
		const Room *o = f.room;
		for (const void *a : std::initializer_list<const void *>{ o->work, o->carried, o->job, o->place, o->sx, o->sy, o->iw, o->triangle, o->count, o->run_who, o->run_begin }) {
			glance(a, 1 << 16);
		}
		glance(o->list, f.dots * 4);
		glance(o->dark, 1 << 18);
		glance(f.depth, f.dots * 44);
	}
	f.vertices = f.triangles = f.places = f.jobs = f.groups = f.poses = 0;
	worn = nullptr; // another game has been in this room
	f.planes.number = ++f.number;
	memset(f.depth, 0, f.dots * 4);
	memset(f.who, 255, f.dots * 4);
	Cull::Scenario *scenario;
	RID environment;
	uint32_t layers;
	if (camera(view, p_wide, p_high, scenario, environment, layers)) {
		lights_of(scenario);
		air_of(environment);
		things(scenario, layers);
		uint32_t many[3] = {}; // solid things, those with holes, glass
		for (uint32_t i = 0; i < f.jobs; i++) {
			int kind = f.room->group[f.room->job[i].group].kind;
			f.room->order[kind][many[kind]++] = i;
		}
		uint32_t *solid = f.room->order[SoftLook::SOLID], *cut = f.room->order[SoftLook::CUT], *glass = f.room->order[SoftLook::GLASS];
		sort_near(solid, many[SoftLook::SOLID]);
		sort_near(cut, many[SoftLook::CUT]);
		SortArray<uint32_t, Farther>().sort(glass, many[SoftLook::GLASS]);
		lay_all(solid, many[SoftLook::SOLID]);
		darken(scenario, cut, many[SoftLook::CUT], glass, many[SoftLook::GLASS]);
		color(solid, many[SoftLook::SOLID]);
		lay_all(cut, many[SoftLook::CUT]);
		for (SoftSought &s : soft_sought) {
			seek(s);
		}
		stain(scenario, layers);
		background();
		lay_all(glass, many[SoftLook::GLASS]);
	} else {
		for (int k = 0; k < 3; k++) {
			memset(f.paint[k], 0, f.dots * 4);
		}
		f.tone = 0;
		f.exposure = 1;
		f.adjust = false;
	}
	develop();
	for (int k = 0; k < 5; k++) { // depth and who have done their work
		f.planes.spare[k] = f.depth + (k < 2 ? k : 3 + k) * f.dots;
		memset(f.planes.spare[k], 0, f.dots * 4);
	}
	f.planes.work = f.room->work;
	f.planes.given = f.given;
	soft_canvas_draw(f.planes, view);
	out(p_to);
	soft_canvas_done(number);
	soft_tidy();
}
