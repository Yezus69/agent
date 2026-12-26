#pragma once
// A renderer for one processor core, for fleets of small games. The empty storages of the engine (servers/rendering/dummy) keep what the game hands them;
// keep.cpp turns pictures and meshes into tight arrays that all processes share, draw.cpp makes a picture of the 3D world, canvas.cpp lays the 2D one over it.
#include "core/math/color.h"
#include "core/math/projection.h"
#include "core/math/transform_2d.h"
#include "core/math/transform_3d.h"
#include "core/templates/local_vector.h"
#include "core/templates/rid.h"

#include <stdint.h>

namespace RendererDummy {
struct DummyMesh;
struct DummyTexture;
struct DummyMaterial;
} //namespace RendererDummy

struct SoftTexture {
	uint32_t width, height; // of the largest copy kept, powers of two (but for the canvas)
	uint32_t levels;
	uint32_t light; // 1: numbers beyond white (skies), held as three times nine bits with a common exponent; 2: heights, red minus green
	uint32_t holes; // whether some of it can be seen through
	uint32_t letters; // 1: white, and one byte a texel says how much of it is covered
	uint32_t at[12]; // where the copies begin, in texels from here
	uint32_t was_wide, was_high;
	float skipped; // minus the halvings between what it was and the largest copy kept
	float mean[4];
	alignas(64) uint32_t texel[1];
};

enum { SOFT_NORMAL = 1, SOFT_UV = 2, SOFT_UV2 = 4, SOFT_COLOR = 8, SOFT_BONES = 16, SOFT_CUSTOM0 = 32 };

static const uint32_t SOFT_PLACES = 64; // in a patch at most: as many as fit into four registers

struct SoftPatch { // some 100 triangles that lie together
	uint32_t at, faces; // in bytes from the surface: its rows, each filled up to a multiple of 16, and the last of them, the triangles
	uint16_t places, corners, triangles; // a place has a corner for every normal, colour and so on that meet there; as many corners as places: they have the same numbers
	uint16_t low[3], high[3]; // where it is, in the steps of the surface
};

struct SoftLevel {
	float edge; // how far this one is off, in metres
	uint32_t first, patches, triangles;
	float grain; // how long the sides of its triangles are, about
};

struct SoftTile { // a piece of a large surface, or all of a small one: near ones are drawn finely and far ones coarsely, and their rims fit
	uint16_t low[3], high[3];
	uint32_t levels;
	SoftLevel level[6];
};

struct SoftSurface {
	uint32_t bytes, has;
	float low[3], step[3]; // the place of a vertex is low + step * (three times 16 bits)
	float uv_low[4], uv_step[4];
	uint32_t tiles, bones, triangles; // triangles: in full detail
	uint32_t coarse; // 1: it has its coarser levels, 0: it may still get them
	uint32_t patches; // where they begin, in bytes from here
	uint32_t pad[3];
	SoftTile tile[1];

	const SoftPatch *patch() const { return (const SoftPatch *)((const uint8_t *)this + patches); }
};

// what a patch holds, in this order. Of every place: x y z (16 bit each), bones and weights (4 x 8 each). Of every corner: its place (8, when there are more of them than places),
// normal (2 x 8), uv, uv2 (2 x 16 each), colour (4 x 8), custom0 (4 floats). Of every triangle: three places and three corners (8 each).
struct SoftRows {
	const uint16_t *x, *y, *z;
	const uint8_t *which;
	const int8_t *nx, *ny;
	const uint16_t *u, *v, *u2, *v2;
	const uint32_t *color;
	const uint8_t *bone, *weight;
	const float *custom[4];
	const uint8_t *a, *b, *c, *d, *e, *f; // places, corners
};

static inline SoftRows soft_rows(const SoftSurface *s, const SoftPatch &p) {
	SoftRows r = {};
	const uint8_t *at = (const uint8_t *)s + p.at;
	uint32_t n = (p.places + 15) & ~15u, t = (p.triangles + 15) & ~15u;
#define ROW(what, type) \
	what = (const type *)at; \
	at += n * sizeof(type)
	ROW(r.x, uint16_t);
	ROW(r.y, uint16_t);
	ROW(r.z, uint16_t);
	if (s->has & SOFT_BONES) {
		r.bone = at;
		at += 4 * n;
		r.weight = at;
		at += 4 * n;
	}
	n = (p.corners + 15) & ~15u;
	if (p.corners > p.places) {
		ROW(r.which, uint8_t);
	}
	ROW(r.nx, int8_t);
	ROW(r.ny, int8_t);
	if (s->has & SOFT_UV) {
		ROW(r.u, uint16_t);
		ROW(r.v, uint16_t);
	}
	if (s->has & SOFT_UV2) {
		ROW(r.u2, uint16_t);
		ROW(r.v2, uint16_t);
	}
	if (s->has & SOFT_COLOR) {
		ROW(r.color, uint32_t);
	}
	if (s->has & SOFT_CUSTOM0) {
		for (int i = 0; i < 4; i++) {
			ROW(r.custom[i], float);
		}
	}
#undef ROW
	r.a = r.d = at;
	r.b = r.e = at + t;
	r.c = r.f = at + 2 * t;
	if (r.which) {
		r.d = at + 3 * t;
		r.e = at + 4 * t;
		r.f = at + 5 * t;
	}
	return r;
}

bool soft_display(); // whether the games are to look as if somebody looked
void soft_begin(); // hangs the renderer into the empty storages
void soft_heap(); // before the first copy
void soft_heap_rest(); // gives back what is empty
void soft_keep(); // before every picture
void soft_tidy(); // after every picture
void *soft_canvas(uint32_t &r_number); // a place to draw that is probably still in this processor's cache
void soft_canvas_done(uint32_t p_number);
const SoftTexture *soft_texture(RID p_texture, bool p_flat = false); // flat: for the canvas, in its own size
const SoftSurface *soft_surface(RendererDummy::DummyMesh *p_mesh, int p_surface);
void soft_prepare(); // the world is built, now everybody will play in it
void soft_wish(RendererDummy::DummyMesh *p_mesh, int p_surface); // it is far away and would like to be coarser
void soft_draw(uint8_t *p_to, int p_width, int p_height);

static const int SOFT_ROWS = 15, SOFT_COLUMNS = 20; // of cells in a picture

struct SoftSought { // a box somebody wants to find in the next picture
	Transform3D box; // from 0 to 1 along each side -> the world
	int32_t name; // his own mark
	enum { GONE, UNSURE, SEEN } state; // UNSURE: too small, or what stands there is not to be seen, like glass
	uint32_t dots; // that show something in it
	uint32_t cells[(SOFT_ROWS * SOFT_COLUMNS + 31) / 32]; // which of them do; a bit each, row by row
};
extern LocalVector<SoftSought> soft_sought;

struct SoftPlanes { // a picture in the making
	int wide, high, stride;
	float *paint[3]; // red, green, blue
	float *spare[5]; // as large; empty before and after use
	float *copy[3]; // room for a copy of the colours
	float *work; // for shaders
	float *given; // what they may ask for
	uint32_t number;
};
void soft_canvas_draw(const SoftPlanes &p_planes, void *p_viewport); // the canvases of a viewport over a finished 3D picture

static const int SOFT_WIDE = 640, SOFT_HIGH = 480;
static const uint64_t SOFT_CANVAS = 32 << 20; // bytes
static const int SOFT_WORK = 1 << 18; // numbers for a shader
