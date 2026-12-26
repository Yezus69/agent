#include "simd.h"
#include "soft.h"

#include "core/io/compression.h"
#include "core/io/image.h"
#include "core/io/resource_loader.h"
#include "core/os/os.h"
#include "core/variant/variant.h"
#include "scene/3d/skeleton_3d.h"
#include "scene/resources/portable_compressed_texture.h"
#include "scene/resources/surface_tool.h"
#include "scene/resources/texture.h"
#include "servers/rendering/dummy/storage/mesh_storage.h"
#include "servers/rendering/dummy/storage/texture_storage.h"
#include "servers/rendering/renderer_scene_cull.h"
#include "servers/rendering/rendering_server.h"

#include <algorithm>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// ---- what all games of the machine share -------------------------------------------------------------------------------
// A file in /dev/shm (YARD_STORE). What many games need is laid there once; nothing is ever changed or taken away. Without the file the copies of one process still share.
static const uint32_t SHELF = 1 << 18, SEEN = 1 << 18, CANVASES = 160;
static const uint64_t THINGS = 8ull << 30, STORE = THINGS + CANVASES * SOFT_CANVAS + (16 << 20); // room, not memory: only what is used counts
static const char *LAYOUT = ".5"; // part of the name: engines that arrange the file differently must not meet in it

struct Store {
	uint64_t used;
	uint32_t pad[14];
	struct {
		uint32_t busy, pad; // the process that draws on it
		uint64_t left; // when the last one was done with it
		uint32_t pad_[12];
	} canvas[CANVASES];
	uint64_t seen[SEEN]; // what has been met lately, and in the last eight bits how often
	struct {
		uint64_t key, at;
		uint32_t state; // 0 empty, 1 being laid down, 2 there
		uint32_t pad[3];
	} shelf[SHELF];
};
static Store *store = nullptr;
static const uint64_t CANVAS_AT = (sizeof(Store) + 0x1FFFFF) & ~0x1FFFFFull, THINGS_AT = CANVAS_AT + CANVASES * SOFT_CANVAS;

static void open_store() {
	const char *path = getenv("YARD_STORE");
	int fd = path ? open((String(path) + LAYOUT).utf8().get_data(), O_RDWR | O_CREAT, 0600) : -1;
	void *at = MAP_FAILED;
	if (fd >= 0) {
		struct stat st;
		if (fstat(fd, &st) == 0 && (st.st_size >= (off_t)STORE || ftruncate(fd, STORE) == 0)) {
			at = mmap(nullptr, STORE, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, fd, 0);
		}
		close(fd);
	}
	if (at == MAP_FAILED) {
		at = mmap(nullptr, STORE, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	}
	CRASH_COND(at == MAP_FAILED);
	store = (Store *)at;
}

// Processors that share a cache take turns on as few canvases as possible, always the one that was left last: what lies there is still in the cache.
void *soft_canvas(uint32_t &r_number) {
	if (!store) {
		open_store();
	}
	static int cache[1024];
	unsigned here = sched_getcpu() % 1024;
	if (!cache[here]) {
		String name = "/sys/devices/system/cpu/cpu" + itos(here) + "/cache/index3/id";
		FILE *f = fopen(name.utf8().get_data(), "r");
		int id = 0;
		cache[here] = 1 + (f && fscanf(f, "%d", &id) == 1 ? id : 0);
		if (f) {
			fclose(f);
		}
	}
	const uint32_t me = getpid(), own = 16, first = (cache[here] - 1) * own % CANVASES;
	for (uint32_t round = 0;; round++) {
		uint32_t best = CANVASES;
		for (uint32_t k = 0; k < (round < 4 ? own : CANVASES); k++) {
			uint32_t i = (first + k) % CANVASES, who = __atomic_load_n(&store->canvas[i].busy, __ATOMIC_RELAXED);
			if (who && round >= 4 && kill(who, 0) != 0) { // games are ended at any moment, also while they draw
				__atomic_compare_exchange_n(&store->canvas[i].busy, &who, 0, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
				who = store->canvas[i].busy;
			}
			if (!who && (best == CANVASES || store->canvas[i].left > store->canvas[best].left)) {
				best = i;
			}
		}
		uint32_t nobody = 0;
		if (best < CANVASES && __atomic_compare_exchange_n(&store->canvas[best].busy, &nobody, me, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
			r_number = best;
			return (uint8_t *)store + CANVAS_AT + best * SOFT_CANVAS;
		}
	}
}

void soft_canvas_done(uint32_t p_number) {
	store->canvas[p_number].left = __rdtsc();
	__atomic_store_n(&store->canvas[p_number].busy, 0, __ATOMIC_RELEASE);
}

static uint64_t hash(const void *p_data, size_t p_bytes, uint64_t p_seed) {
	const uint8_t *a = (const uint8_t *)p_data;
	uint64_t h = p_seed ^ (p_bytes * 0x9E3779B97F4A7C15ull);
	for (; p_bytes >= 8; p_bytes -= 8, a += 8) {
		uint64_t x;
		memcpy(&x, a, 8);
		h = (h ^ x) * 0xFF51AFD7ED558CCDull;
		h ^= h >> 32;
	}
	uint64_t x = 0;
	memcpy(&x, a, p_bytes);
	h = (h ^ x) * 0xC4CEB9FE1A85EC53ull;
	return h ^ (h >> 29);
}

static bool shared(const void *p_thing) { return store && p_thing >= (void *)store && p_thing < (void *)((uint8_t *)store + STORE); }

static void drop(void *p_thing) {
	if (!shared(p_thing)) {
		free(p_thing);
	}
}

static void *find(uint64_t p_key) {
	for (uint32_t k = 0; k < 256; k++) {
		const auto &s = store->shelf[((p_key >> 20) + k) & (SHELF - 1)];
		uint32_t state = __atomic_load_n(&s.state, __ATOMIC_ACQUIRE);
		if (state == 0) {
			return nullptr;
		}
		if (state == 2 && s.key == p_key) {
			return (uint8_t *)store + s.at;
		}
	}
	return nullptr;
}

// Lays a thing on the shelf, unless there is no room.
static void *share(uint64_t p_key, const void *p_thing, uint64_t p_bytes) {
	uint64_t at = __atomic_fetch_add(&store->used, (p_bytes + 63) & ~63ull, __ATOMIC_ACQ_REL);
	if (THINGS_AT + at + p_bytes > STORE) {
		return nullptr;
	}
	uint8_t *to = (uint8_t *)store + THINGS_AT + at;
	memcpy(to, p_thing, p_bytes);
	for (uint32_t k = 0; k < 256; k++) {
		auto &s = store->shelf[((p_key >> 20) + k) & (SHELF - 1)];
		uint32_t state = 0;
		if (__atomic_compare_exchange_n(&s.state, &state, 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
			s.key = p_key;
			s.at = THINGS_AT + at;
			__atomic_store_n(&s.state, 2, __ATOMIC_RELEASE);
			return to;
		}
	}
	return nullptr;
}

// Whether this has been met often enough to lie on the shelf: twice while there is much room, ten times when there is hardly any.
// What a game makes up for one life only is never shared: it would fill the machine.
static bool met(uint64_t p_key) {
	uint64_t *seen = &store->seen[p_key >> 40 & (SEEN - 1)], last = __atomic_load_n(seen, __ATOMIC_RELAXED);
	uint64_t times = (last ^ p_key) >> 8 ? 1 : MIN((last & 255) + 1, 255ull), used = __atomic_load_n(&store->used, __ATOMIC_RELAXED);
	__atomic_store_n(seen, (p_key & ~255ull) | times, __ATOMIC_RELAXED);
	return used < THINGS && times >= 2 + 8 * used / THINGS;
}

// ---- pictures -----------------------------------------------------------------------------------------------------------
static const int BIG = 256;

static uint32_t po2(uint32_t a) {
	uint32_t p = 1;
	while (p < a) {
		p <<= 1;
	}
	return p;
}

// Room for a picture and its smaller copies.
static SoftTexture *room_for(uint32_t p_wide, uint32_t p_high, uint32_t p_bytes) {
	uint32_t levels = 0, texels = 0, at[12];
	for (uint32_t a = p_wide, b = p_high; levels < 12; a = MAX(a / 2, 1u), b = MAX(b / 2, 1u)) {
		at[levels++] = texels;
		texels += (a * b + 15) & ~15u;
		if (a == 1 && b == 1) {
			break;
		}
	}
	SoftTexture *t = (SoftTexture *)aligned_alloc(64, (sizeof(SoftTexture) + p_bytes * texels + 63) & ~63u);
	memset((void *)t, 0, sizeof *t);
	memcpy(t->at, at, 4 * levels);
	t->width = t->was_wide = p_wide;
	t->height = t->was_high = p_high;
	t->levels = levels;
	return t;
}

// The letters of a font are white: only how much of a dot they cover is kept, one byte a dot.
static SoftTexture *make_letters(const Ref<Image> &p_image) {
	uint32_t w = p_image->get_width(), h = p_image->get_height();
	const uint8_t *from = p_image->ptr();
	uint8_t white = 255;
	for (uint32_t i = 0; i < w * h && p_image->get_format() == Image::FORMAT_LA8; i++) {
		white &= from[2 * i];
	}
	if (p_image->get_format() != Image::FORMAT_LA8 || white != 255) {
		return nullptr;
	}
	SoftTexture *t = room_for(w, h, 1);
	uint8_t *all = (uint8_t *)t->texel;
	for (uint32_t i = 0; i < w * h; i++) {
		all[i] = from[2 * i + 1];
	}
	for (uint32_t l = 1; l < t->levels; l++) {
		const uint8_t *a = all + t->at[l - 1];
		uint8_t *b = all + t->at[l];
		uint32_t nw = MAX(w / 2, 1u), nh = MAX(h / 2, 1u);
		for (uint32_t y = 0; y < nh; y++) {
			const uint8_t *a0 = a + MIN(2 * y, h - 1) * w, *a1 = a + MIN(2 * y + 1, h - 1) * w;
			for (uint32_t x = 0; x < nw; x++) {
				uint32_t x0 = MIN(2 * x, w - 1), x1 = MIN(2 * x + 1, w - 1);
				b[y * nw + x] = (a0[x0] + a0[x1] + a1[x0] + a1[x1] + 2) >> 2;
			}
		}
		w = nw;
		h = nh;
	}
	t->letters = t->holes = 1;
	t->mean[0] = t->mean[1] = t->mean[2] = 1;
	t->mean[3] = all[t->at[t->levels - 1]] / 255.0f;
	return t;
}

// A copy half as large: mixed in light, not in numbers, and what cannot be seen does not colour the rest.
static void halve(const uint32_t *a, uint32_t w, uint32_t h, uint32_t *b) {
	uint32_t nw = MAX(w / 2, 1u), nh = MAX(h / 2, 1u);
	const I even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), odd = _mm512_add_epi32(even, seti(1)), low = seti(255);
	for (uint32_t y = 0; y < nh; y++, b += nw) {
		const uint32_t *line[2] = { a + MIN(2 * y, h - 1) * w, a + MIN(2 * y + 1, h - 1) * w };
		for (uint32_t x = 0; x < nw; x += 16) {
			uint32_t left = MIN(w - 2 * x, 32u);
			M here = first(left), there = left > 16 ? first(left - 16) : 0;
			V sum[4] = { zero(), zero(), zero(), zero() }, weight = zero();
			for (int i = 0; i < 4; i++) {
				const uint32_t *from = line[i >> 1] + 2 * x;
				I four = w == 1 ? _mm512_maskz_loadu_epi32(1, from) : _mm512_permutex2var_epi32(_mm512_maskz_loadu_epi32(here, from), i & 1 ? odd : even, _mm512_maskz_loadu_epi32(there, from + 16));
				V alpha = mul(_mm512_cvtepi32_ps(_mm512_srli_epi32(four, 24)), set1(1 / 255.0f)), k = add(alpha, set1(0.001f));
				for (int j = 0; j < 3; j++) {
					V c = mul(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(four, 8 * j), low)), set1(1 / 255.0f));
					sum[j] = mad(mul(k, c), c, sum[j]);
				}
				sum[3] = add(sum[3], alpha);
				weight = add(weight, k);
			}
			I out = _mm512_slli_epi32(_mm512_cvttps_epi32(mad(sum[3], set1(0.25f * 255.0f), set1(0.5f))), 24);
			for (int j = 0; j < 3; j++) {
				out = _mm512_or_si512(out, _mm512_slli_epi32(_mm512_cvttps_epi32(mad(vsqrt(div(sum[j], weight)), set1(255), set1(0.5f))), 8 * j));
			}
			_mm512_mask_storeu_epi32(b + x, first(nw - x), out);
		}
	}
}

static SoftTexture *make_texture(const Ref<Image> &p_image, bool p_flat) {
	Ref<Image> im = p_image;
	int was_wide = im->get_width(), was_high = im->get_height();
	bool light = im->get_format() >= Image::FORMAT_RF && im->get_format() <= Image::FORMAT_RGBE9995;
	light |= im->get_format() == Image::FORMAT_BPTC_RGBF || im->get_format() == Image::FORMAT_BPTC_RGBFU;
	int big = light ? 512 : BIG;
	int skip = 0; // a smaller copy that came with it saves the work of undoing the large one
	if (im->has_mipmaps() && !p_flat) {
		while (MAX(was_wide, was_high) >> (skip + 1) >= big && skip < im->get_mipmap_count()) {
			skip++;
		}
	}
	if (skip > 0) {
		int64_t at, bytes;
		int w, h;
		im->get_mipmap_offset_size_and_dimensions(skip, at, bytes, w, h);
		im = Image::create_from_data(w, h, false, im->get_format(), im->get_data().slice(at, at + bytes));
	} else {
		im = im->duplicate();
		if (im->has_mipmaps()) {
			im->clear_mipmaps();
		}
	}
	if (im->is_compressed() && im->decompress() != OK) {
		return nullptr;
	}
	bool heights = im->get_format() == Image::FORMAT_RF; // what is kept knows no numbers below 0: those go to the green
	if (heights) {
		Vector<uint8_t> one = im->get_data(), three;
		three.resize_initialized(3 * one.size());
		const float *from = (const float *)one.ptr();
		float *to = (float *)three.ptrw();
		for (int64_t i = 0; i < one.size() / 4; i++) {
			to[3 * i + (from[i] < 0)] = fabsf(from[i]);
		}
		im = Image::create_from_data(im->get_width(), im->get_height(), false, Image::FORMAT_RGBF, three);
	}
	uint32_t w = MIN(po2(im->get_width()), (uint32_t)big), h = MIN(po2(im->get_height()), (uint32_t)big);
	im->convert(light ? Image::FORMAT_RGBE9995 : Image::FORMAT_RGBA8);
	if (light) {
		w = im->get_width();
		h = im->get_height();
		w = po2(w) == w ? w : po2(w) / 2;
		h = po2(h) == h ? h : po2(h) / 2;
	} else if (p_flat) {
		w = im->get_width();
		h = im->get_height();
	} else if ((int)w != im->get_width() || (int)h != im->get_height()) {
		while (im->get_width() >= (int)(2 * w) && im->get_height() >= (int)(2 * h)) {
			im->shrink_x2();
		}
		if ((int)w != im->get_width() || (int)h != im->get_height()) {
			im->resize(w, h, Image::INTERPOLATE_BILINEAR);
		}
	}
	SoftTexture *t = room_for(w, h, 4);
	uint32_t levels = t->levels;
	t->light = light + heights;
	t->was_wide = was_wide;
	t->was_high = was_high;
	t->skipped = log2f((float)MAX(w, h) / MAX(was_wide, was_high));
	Vector<uint8_t> data = im->get_data();
	const uint32_t *from = (const uint32_t *)data.ptr();
	if (light) {
		for (uint32_t y = 0; y < h; y++) {
			for (uint32_t x = 0; x < w; x++) {
				t->texel[y * w + x] = from[(y * im->get_height() / h) * im->get_width() + x * im->get_width() / w];
			}
		}
	} else {
		memcpy(t->texel, from, 4 * w * h);
	}
	for (uint32_t l = 0; l < levels; l++) {
		uint32_t nw = MAX(w / 2, 1u), nh = MAX(h / 2, 1u);
		const uint32_t *a = t->texel + t->at[l];
		uint32_t *b = l + 1 < levels ? t->texel + t->at[l + 1] : nullptr;
		if (b && !light) {
			halve(a, w, h, b);
		}
		for (uint32_t y = 0; y < nh && b && light; y++) {
			for (uint32_t x = 0; x < nw; x++) {
				uint32_t x0 = MIN(2 * x, w - 1), x1 = MIN(2 * x + 1, w - 1), y0 = MIN(2 * y, h - 1), y1 = MIN(2 * y + 1, h - 1);
				uint32_t four[4] = { a[y0 * w + x0], a[y0 * w + x1], a[y1 * w + x0], a[y1 * w + x1] };
				Color c;
				for (int i = 0; i < 4; i++) {
					c += Color::from_rgbe9995(four[i]) * 0.25f;
				}
				b[y * nw + x] = c.to_rgbe9995();
			}
		}
		if (l == 0 && !light) {
			uint32_t low = 255;
			for (uint32_t i = 0; i < w * h; i++) {
				low = MIN(low, a[i] >> 24);
			}
			t->holes = low < 250;
		}
		w = nw;
		h = nh;
	}
	uint32_t last = t->texel[t->at[levels - 1]];
	Color mean = light ? Color::from_rgbe9995(last) : Color((last & 255) / 255.0f, ((last >> 8) & 255) / 255.0f, ((last >> 16) & 255) / 255.0f, (last >> 24) / 255.0f);
	for (int i = 0; i < 4; i++) {
		t->mean[i] = mean[i];
	}
	return t;
}

static uint32_t bytes_of(const SoftTexture *t) {
	return sizeof(SoftTexture) + 4 * (t->at[t->levels - 1] + 16);
}

static uint64_t key_of(const Ref<Image> &p_image) {
	const uint64_t kind[] = { (uint64_t)p_image->get_width(), (uint64_t)p_image->get_height(), (uint64_t)p_image->get_format(), (uint64_t)p_image->has_mipmaps() };
	return hash(p_image->ptr(), p_image->get_data_size(), hash(kind, sizeof kind, p_image->get_format() == Image::FORMAT_RF ? 2 : 1)); // heights are kept in a way of their own
}

enum : uint64_t { FLAT = 0xF1A7F1A7F1A7ull << 8, WHOLE = 0x3A115B193A11ull << 8 }; // other forms of the same picture: for the canvas, and as it came

struct Whole {
	int32_t wide, high, format, copies;
	uint64_t bytes;
	uint8_t data[1];
};

static bool reading = false; // a picture once more from its file

static Ref<Image> give_image(const RendererDummy::DummyTexture *t) {
	const SoftTexture *l = (const SoftTexture *)t->flat;
	if (l && l->letters) {
		Vector<uint8_t> data;
		data.resize(2 * l->width * l->height);
		uint8_t *to = data.ptrw();
		for (uint32_t i = 0; i < l->width * l->height; i++) {
			to[2 * i] = 255;
			to[2 * i + 1] = ((const uint8_t *)l->texel)[i];
		}
		return Image::create_from_data(l->width, l->height, false, Image::FORMAT_LA8, data);
	}
	if (!t->key) {
		return Ref<Image>();
	}
	if (const Whole *w = (const Whole *)find(t->key ^ WHOLE)) {
		Vector<uint8_t> data;
		data.resize(w->bytes);
		memcpy(data.ptrw(), w->data, w->bytes);
		return Image::create_from_data(w->wide, w->high, w->copies, (Image::Format)w->format, data);
	}
	reading = true;
	Ref<Texture2D> file = ResourceLoader::load(t->path, "", ResourceFormatLoader::CACHE_MODE_IGNORE);
	Ref<Image> im = file.is_valid() ? file->get_image() : Ref<Image>();
	reading = false;
	return im;
}

// The picture as it is drawn: from the shelf, or made here.
static SoftTexture *drawn_from(const Ref<Image> &p_image, uint64_t p_key, bool p_flat, bool p_share) {
	SoftTexture *t = make_texture(p_image, p_flat);
	if (t && p_share) {
		void *there = share(p_key, t, bytes_of(t));
		if (there) {
			free(t);
			return (SoftTexture *)there;
		}
	}
	return t;
}

static void free_texture(RendererDummy::DummyTexture *t) {
	if (t->flat != t->drawn) {
		drop(t->flat);
	}
	drop(t->drawn);
	t->drawn = t->flat = nullptr;
}

// A picture that has a file need not stay in memory: what is drawn lies on the shelf.
static void keep_image(RendererDummy::DummyTexture *t) {
	if (reading || t->image.is_null() || t->image->is_empty() || !t->path.begins_with("res://") || t->path.contains("::")) {
		return;
	}
	free_texture(t);
	t->key = key_of(t->image);
	t->drawn = find(t->key);
	if (!t->drawn) {
		t->drawn = drawn_from(t->image, t->key, false, true);
	}
	t->drawn_version = t->version;
	if (shared(t->drawn)) {
		t->image.unref();
	}
}

static LocalVector<RID> new_pictures; // since the last picture that was drawn
static void new_image(RID p_texture) { new_pictures.push_back(p_texture); }

// Games make many pictures out of others, and the same ones in every life: those lie on the shelf as they came, whether they are ever drawn or not.
void soft_keep() {
	using namespace RendererDummy;
	for (const RID &r : new_pictures) {
		DummyTexture *t = TextureStorage::get_singleton()->get_texture(r);
		if (!t || t->key || t->version != 1 || t->image.is_null() || t->image->get_data_size() < 4096 || t->image->get_format() == Image::FORMAT_LA8) {
			continue;
		}
		const Ref<Image> &im = t->image;
		uint64_t key = key_of(im), bytes = im->get_data_size();
		void *there = find(key ^ WHOLE);
		if (!there && met(key ^ WHOLE)) {
			LocalVector<uint8_t> all;
			all.resize(sizeof(Whole) + bytes);
			Whole *w = (Whole *)all.ptr();
			*w = { im->get_width(), im->get_height(), im->get_format(), im->has_mipmaps(), bytes, {} };
			memcpy(w->data, im->ptr(), bytes);
			there = share(key ^ WHOLE, w, all.size());
		}
		if (there) {
			t->key = key;
			t->image.unref();
		}
	}
	new_pictures.clear();
}

const SoftTexture *soft_texture(RID p_texture, bool p_flat) {
	using namespace RendererDummy;
	DummyTexture *t = p_texture.is_valid() ? TextureStorage::get_singleton()->get_texture(p_texture) : nullptr;
	if (!t) {
		return nullptr;
	}
	if (t->drawn_version != t->version) {
		free_texture(t);
		t->drawn_version = t->version;
	}
	void *&made = p_flat ? t->flat : t->drawn;
	if (made || (t->image.is_null() && !t->key)) {
		return (const SoftTexture *)made;
	}
	if (t->image.is_valid()) {
		if (t->image->is_empty()) {
			return nullptr;
		}
		if (SoftTexture *letters = make_letters(t->image)) {
			free_texture(t);
			t->drawn = t->flat = letters;
			t->image.unref();
			return letters;
		}
	}
	bool changes = t->version > 1; // what is painted again and again is nobody else's
	uint64_t key = t->key ? t->key : changes ? 0 : key_of(t->image);
	if (p_flat && (!changes || t->drawn)) { // a small picture is drawn from the same numbers everywhere
		const SoftTexture *d = t->image.is_valid() && MAX(t->image->get_width(), t->image->get_height()) > BIG ? nullptr : soft_texture(p_texture);
		if (d && !d->light && d->width == d->was_wide && d->height == d->was_high) {
			return (const SoftTexture *)(t->flat = t->drawn);
		}
		key ^= key ? FLAT : 0;
	}
	made = key ? find(key) : nullptr;
	if (!made) {
		made = drawn_from(t->image.is_valid() ? t->image : give_image(t), key, p_flat, t->key || (key && met(key)));
	}
	return (const SoftTexture *)made;
}

// ---- meshes -------------------------------------------------------------------------------------------------------------
struct Vertex {
	float at[3], normal[3], uv[4], custom[4];
	uint32_t color, bone, weight;
};

static int8_t eighth(float a) {
	return (int8_t)CLAMP((int)lrintf(a * 127.0f), -127, 127);
}

static void octahedron(const float *n, int8_t &x, int8_t &y) {
	float s = fabsf(n[0]) + fabsf(n[1]) + fabsf(n[2]);
	float a = s > 0 ? n[0] / s : 0, b = s > 0 ? n[1] / s : 0;
	if (n[2] < 0) {
		float c = (1 - fabsf(b)) * (a >= 0 ? 1 : -1);
		b = (1 - fabsf(a)) * (b >= 0 ? 1 : -1);
		a = c;
	}
	x = eighth(a);
	y = eighth(b);
}

static uint32_t spread(uint32_t a) { // every third bit
	a = (a | a << 16) & 0x030000FF;
	a = (a | a << 8) & 0x0300F00F;
	a = (a | a << 4) & 0x030C30C3;
	return (a | a << 2) & 0x09249249;
}

struct Lump { // a patch while it is put together
	LocalVector<uint32_t> places, corners; // the first corner at a place stands for it
	LocalVector<uint8_t> triangles; // three places, then three corners each
};

// Gives every different thing among many a number, in the order they come: which things are the same say `code` and `same`.
template <class C, class S>
static uint32_t number_all(uint32_t p_many, C code, S same, LocalVector<uint32_t> &r_number, LocalVector<uint32_t> &r_first) {
	uint32_t room = po2(MAX(2 * p_many, 16u));
	LocalVector<uint32_t> table;
	table.resize(room);
	memset(table.ptr(), 255, 4 * room);
	r_number.resize(p_many);
	r_first.clear();
	for (uint32_t i = 0; i < p_many; i++) {
		uint32_t k = code(i) & (room - 1);
		while (table[k] != 0xFFFFFFFF && !same(i, r_first[table[k]])) {
			k = (k + 1) & (room - 1);
		}
		if (table[k] == 0xFFFFFFFF) {
			table[k] = r_first.size();
			r_first.push_back(i);
		}
		r_number[i] = table[k];
	}
	return r_first.size();
}

struct Form { // of a tile
	LocalVector<uint32_t> list; // three corners for each triangle
	float edge;
};

// The mean length of the sides of its triangles, about.
static float grain_of(const LocalVector<Vertex> &p_all, const LocalVector<uint32_t> &p_list) {
	float area = 0;
	for (uint32_t i = 0; i < p_list.size(); i += 3) {
		const float *a = p_all[p_list[i]].at, *b = p_all[p_list[i + 1]].at, *c = p_all[p_list[i + 2]].at;
		area += 0.5f * Vector3(b[0] - a[0], b[1] - a[1], b[2] - a[2]).cross(Vector3(c[0] - a[0], c[1] - a[1], c[2] - a[2])).length();
	}
	return 1.52f * sqrtf(area / MAX(p_list.size() / 3, 1u));
}

// What a corner looks like in some light, and whether it must stay.
struct Seen {
	LocalVector<float> look; // five numbers each: colour in that light, place in the picture on it
	LocalVector<uint8_t> locks;
	float stretch = 0; // metres for a whole picture
};

// Coarser and coarser forms of a tile for far away, each with about a quarter of the triangles of the one before. How far each is off is known in metres;
// where a colour or a slope is lost it is off by the size of the triangles that lose it.
static void coarser(const LocalVector<Vertex> &p_all, const Seen &p_seen, bool p_alone, LocalVector<Form> &r_forms) {
	bool closed = true; // the rim of a large piece stays, for another piece may join it
	while (r_forms.size() < 6) {
		const Form &fine = r_forms[r_forms.size() - 1];
		uint32_t triangles = fine.list.size() / 3;
		if (triangles <= 12) {
			break;
		}
		float low[3] = { 1e30f, 1e30f, 1e30f }, high[3] = { -1e30f, -1e30f, -1e30f }, extent = 1e-6f, error = 0;
		for (uint32_t i : fine.list) {
			for (int j = 0; j < 3; j++) {
				low[j] = MIN(low[j], p_all[i].at[j]);
				high[j] = MAX(high[j], p_all[i].at[j]);
			}
		}
		for (int j = 0; j < 3; j++) {
			extent = MAX(extent, high[j] - low[j]);
		}
		float w = MIN(3 * grain_of(p_all, fine.list) / extent, 1.0f), shift = MIN(p_seen.stretch / extent, 1e3f);
		const float weights[5] = { w, w, w, shift, shift };
		closed = closed && (!p_alone || triangles > 150);
		uint32_t options = SurfaceTool::SIMPLIFY_PERMISSIVE | SurfaceTool::SIMPLIFY_PRUNE | SurfaceTool::SIMPLIFY_SPARSE | SurfaceTool::SIMPLIFY_ERROR_ABSOLUTE | (closed ? (uint32_t)SurfaceTool::SIMPLIFY_LOCK_BORDER : 0);
		Form form;
		form.list.resize(fine.list.size());
		uint32_t many = SurfaceTool::simplify_with_attrib_func(form.list.ptr(), fine.list.ptr(), fine.list.size(), p_all[0].at, p_all.size(), sizeof(Vertex), p_seen.look.ptr(), 20, weights, 5, p_seen.locks.ptr(), MAX(triangles / 4, 4u) * 3, 0.5f * extent, options, &error);
		if (many * 10 > fine.list.size() * 7 || many < 3) {
			if (closed && p_alone) {
				closed = false;
				continue;
			}
			break;
		}
		form.list.resize(many);
		form.edge = fine.edge + error;
		r_forms.push_back(form);
	}
}

static const uint32_t TILE = 700; // triangles

// Cuts a list of triangles into compact pieces.
static void cut_up(const LocalVector<Vertex> &p_all, LocalVector<uint32_t> &p_list, uint32_t p_from, uint32_t p_to, LocalVector<uint32_t> &r_ends) {
	uint32_t many = (p_to - p_from) / 3;
	if (many <= TILE) {
		r_ends.push_back(p_to);
		return;
	}
	struct Three {
		uint32_t t[3];
	};
	Three *all = (Three *)(p_list.ptr() + p_from);
	auto middle = [&](const Three &a, int j) { return p_all[a.t[0]].at[j] + p_all[a.t[1]].at[j] + p_all[a.t[2]].at[j]; };
	float low[3] = { 1e30f, 1e30f, 1e30f }, high[3] = { -1e30f, -1e30f, -1e30f };
	for (uint32_t i = 0; i < many; i++) {
		for (int j = 0; j < 3; j++) {
			low[j] = MIN(low[j], middle(all[i], j));
			high[j] = MAX(high[j], middle(all[i], j));
		}
	}
	int along = 0;
	for (int j = 1; j < 3; j++) {
		along = high[j] - low[j] > high[along] - low[along] ? j : along;
	}
	uint32_t half = many / 2;
	std::nth_element(all, all + half, all + many, [&](const Three &a, const Three &b) { return middle(a, along) < middle(b, along); });
	cut_up(p_all, p_list, p_from, p_from + 3 * half, r_ends);
	cut_up(p_all, p_list, p_from + 3 * half, p_to, r_ends);
}

// p_far: with its coarser levels.
static SoftSurface *make_surface(const RenderingServerTypes::SurfaceData &p_data, bool p_far) {
	if (p_data.primitive != RSE::PRIMITIVE_TRIANGLES && p_data.primitive != RSE::PRIMITIVE_TRIANGLE_STRIP) {
		return nullptr;
	}
	if (p_data.vertex_count == 0 || (p_data.format & RSE::ARRAY_FLAG_USE_2D_VERTICES)) {
		return nullptr;
	}
	Array arrays = RenderingServer::get_singleton()->mesh_create_arrays_from_surface_data(p_data);
	if (arrays.size() != RSE::ARRAY_MAX) {
		return nullptr;
	}
	PackedVector3Array places = arrays[RSE::ARRAY_VERTEX], normals = arrays[RSE::ARRAY_NORMAL];
	PackedVector2Array uv = arrays[RSE::ARRAY_TEX_UV], uv2 = arrays[RSE::ARRAY_TEX_UV2];
	PackedColorArray colors = arrays[RSE::ARRAY_COLOR];
	PackedFloat32Array weights = arrays[RSE::ARRAY_WEIGHTS];
	PackedInt32Array bones = arrays[RSE::ARRAY_BONES];
	PackedInt32Array indices = arrays[RSE::ARRAY_INDEX];
	PackedFloat32Array custom;
	int custom_wide = 0;
	if ((p_data.format & RSE::ARRAY_FORMAT_CUSTOM0) && arrays[RSE::ARRAY_CUSTOM0].get_type() == Variant::PACKED_FLOAT32_ARRAY) {
		custom = arrays[RSE::ARRAY_CUSTOM0];
		custom_wide = custom.size() / places.size();
	}
	uint32_t n = places.size();
	LocalVector<Vertex> came;
	came.resize_initialized(n);
	uint32_t has = SOFT_NORMAL | (uv.size() ? SOFT_UV : 0) | (uv2.size() ? SOFT_UV2 : 0) | (colors.size() ? SOFT_COLOR : 0) | (bones.size() ? SOFT_BONES : 0) | (custom_wide ? SOFT_CUSTOM0 : 0);
	uint32_t per = bones.size() / MAX(n, 1u), most_bones = 0;
	Vector3 low = places[0], high = places[0];
	float uv_low[4] = { 1e30, 1e30, 1e30, 1e30 }, uv_high[4] = { -1e30, -1e30, -1e30, -1e30 };
	for (uint32_t i = 0; i < n; i++) {
		Vertex &c = came[i];
		low = low.min(places[i]);
		high = high.max(places[i]);
		for (int j = 0; j < 3; j++) {
			c.at[j] = places[i][j] + 0.0f; // no -0
			c.normal[j] = normals.size() ? normals[i][j] + 0.0f : 0;
		}
		if (uv.size()) {
			c.uv[0] = uv[i].x;
			c.uv[1] = uv[i].y;
		}
		if (uv2.size()) {
			c.uv[2] = uv2[i].x;
			c.uv[3] = uv2[i].y;
		}
		for (int j = 0; j < 4; j++) {
			uv_low[j] = MIN(uv_low[j], c.uv[j]);
			uv_high[j] = MAX(uv_high[j], c.uv[j]);
		}
		for (int j = 0; j < custom_wide; j++) {
			c.custom[j] = custom[i * custom_wide + j];
		}
		if (colors.size()) {
			Color k = colors[i].clamp();
			c.color = (uint32_t)(k.r * 255 + 0.5f) | (uint32_t)(k.g * 255 + 0.5f) << 8 | (uint32_t)(k.b * 255 + 0.5f) << 16 | (uint32_t)(k.a * 255 + 0.5f) << 24;
		}
		if (per) { // the four that pull most
			float w[8];
			int b[8];
			for (uint32_t j = 0; j < per; j++) {
				w[j] = weights[i * per + j];
				b[j] = bones[i * per + j];
			}
			for (int j = 0; j < 4; j++) {
				for (uint32_t k = j + 1; k < per; k++) {
					if (w[k] > w[j]) {
						SWAP(w[k], w[j]);
						SWAP(b[k], b[j]);
					}
				}
			}
			float sum = w[0] + w[1] + w[2] + w[3];
			int left = 255;
			for (int j = 3; j >= 0; j--) {
				int part = j ? (sum > 0 ? (int)(w[j] / sum * 255 + 0.5f) : 0) : left;
				left -= part;
				c.weight |= (uint32_t)part << (8 * j);
				c.bone |= (uint32_t)(b[j] & 255) << (8 * j);
				if (part) {
					most_bones = MAX(most_bones, (uint32_t)b[j] + 1);
				}
			}
		}
	}
	LocalVector<uint32_t> list; // three corners for each triangle
	uint32_t many = indices.size() ? indices.size() : n;
	if (p_data.primitive == RSE::PRIMITIVE_TRIANGLES) {
		list.resize(many / 3 * 3);
		for (uint32_t i = 0; i < list.size(); i++) {
			list[i] = indices.size() ? indices[i] : i;
		}
	} else {
		for (uint32_t i = 0; i + 2 < many; i++) {
			uint32_t t[3] = { i, i + 1 + (i & 1), i + 2 - (i & 1) };
			for (int j = 0; j < 3; j++) {
				list.push_back(indices.size() ? indices[t[j]] : t[j]);
			}
		}
	}
	if (normals.is_empty()) {
		for (uint32_t i = 0; i < list.size(); i += 3) {
			const uint32_t *t = &list[i];
			Vector3 f = (places[t[2]] - places[t[0]]).cross(places[t[1]] - places[t[0]]);
			for (int j = 0; j < 9; j++) {
				came[t[j / 3]].normal[j % 3] += f[j % 3];
			}
		}
	}
	// what is the same in everything is one corner, and corners at the same place share it
	LocalVector<uint32_t> number, first, place, place_first;
	n = number_all(n, [&](uint32_t i) { return (uint32_t)(hash(&came[i], sizeof(Vertex), 1) >> 20); }, [&](uint32_t i, uint32_t j) { return memcmp(&came[i], &came[j], sizeof(Vertex)) == 0; }, number, first);
	LocalVector<Vertex> all;
	all.resize(n);
	for (uint32_t i = 0; i < n; i++) {
		all[i] = came[first[i]];
	}
	for (uint32_t &i : list) {
		i = number[i];
	}
	came.reset();
	uint32_t spots = number_all(n, [&](uint32_t i) { return (uint32_t)(hash(all[i].at, 12, all[i].bone * 31 + all[i].weight) >> 20); }, [&](uint32_t i, uint32_t j) { return memcmp(all[i].at, all[j].at, 12) == 0 && all[i].bone == all[j].bone && all[i].weight == all[j].weight; }, place, place_first);
	uint32_t kept = 0, shut = 0; // shut: without a face until the shader opens them, as it does with sparks and ribbons
	for (uint32_t i = 0; i < list.size(); i += 3) {
		uint32_t t[3] = { list[i], list[i + 1], list[i + 2] };
		if (t[0] != t[1] && t[1] != t[2] && t[0] != t[2]) {
			memcpy(&list[kept], t, 12);
			kept += 3;
			shut += place[t[0]] == place[t[1]] || place[t[1]] == place[t[2]] || place[t[0]] == place[t[2]];
		}
	}
	list.resize(kept);
	if (list.is_empty()) {
		return nullptr;
	}
	uint32_t faces = kept / 3;
	bool levels = p_far && 5 * shut < 2 * faces; // simpler forms know nothing of what a shader opens
	levels = levels && (faces > 600 || 4 * faces > 3 * spots); // and of loose cards, as the letters of a line, they would only leave some out
	Vector3 size = high - low;
	float widest = MAX(MAX(size.x, size.y), MAX(size.z, 1e-6f));
	LocalVector<uint32_t> ends; // of the tiles in the list
	if (bones.size()) {
		ends.push_back(list.size());
	} else {
		cut_up(all, list, 0, list.size(), ends);
	}
	Seen seen_;
	if (levels) {
		seen_.look.resize(5 * n);
		seen_.locks.resize(n);
		LocalVector<int32_t> tile, whose; // of each place; the first corner there
		tile.resize(spots);
		whose.resize(spots);
		memset(tile.ptr(), 255, 4 * spots);
		memset(whose.ptr(), 255, 4 * spots);
		for (uint32_t i = 0; i < n; i++) {
			const Vertex &c = all[i];
			float light = 0.55f + 0.45f * (0.5f * c.normal[0] + 0.7f * c.normal[1] + 0.5f * c.normal[2]);
			for (int j = 0; j < 3; j++) {
				seen_.look[5 * i + j] = light * (has & SOFT_COLOR ? (c.color >> (8 * j) & 255) / 255.0f : 0.7f);
			}
			seen_.look[5 * i + 3] = c.uv[0];
			seen_.look[5 * i + 4] = c.uv[1];
			int32_t &q = whose[place[i]];
			q = q < 0 ? (int32_t)i : q;
			bool seam = (has & SOFT_UV) && fabsf(all[q].uv[0] - c.uv[0]) + fabsf(all[q].uv[1] - c.uv[1]) > 0.0001f;
			seen_.locks[i] = seam ? 2 : 0; // the seams of a picture stay: meshopt_SimplifyVertex_Protect
		}
		float way = 0, shift = 0;
		for (uint32_t i = 0; i < list.size(); i++) {
			const Vertex &a = all[list[i]], &b = all[list[i % 3 == 2 ? i - 2 : i + 1]];
			way += Vector3(a.at[0] - b.at[0], a.at[1] - b.at[1], a.at[2] - b.at[2]).length();
			shift += Vector2(a.uv[0] - b.uv[0], a.uv[1] - b.uv[1]).length();
		}
		seen_.stretch = (has & SOFT_UV) && shift > 0 ? way / shift : 0;
		for (uint32_t k = 0, i = 0; k < ends.size() && ends.size() > 1; k++) {
			for (; i < ends[k]; i++) {
				int32_t &t = tile[place[list[i]]];
				t = t < 0 || t == (int32_t)k ? (int32_t)k : 0x7FFFFFFF;
			}
		}
		for (uint32_t i = 0; i < n; i++) {
			if (tile[place[i]] == 0x7FFFFFFF) { // where tiles meet: meshopt_SimplifyVertex_Lock
				seen_.locks[i] = 1;
			}
		}
	}
	// lay the triangles of each level of each tile into patches
	LocalVector<Lump> lumps;
	LocalVector<SoftTile> tiles;
	LocalVector<int32_t> seen, spot; // numbers of corners and places in the patch
	seen.resize(n);
	spot.resize(spots);
	memset(seen.ptr(), 255, 4 * n);
	memset(spot.ptr(), 255, 4 * spots);
	for (uint32_t k = 0; k < ends.size(); k++) {
		LocalVector<Form> forms;
		forms.push_back(Form());
		uint32_t begin = k ? ends[k - 1] : 0;
		forms[0].edge = 0;
		forms[0].list.resize(ends[k] - begin);
		memcpy(forms[0].list.ptr(), &list[begin], 4 * (ends[k] - begin));
		if (levels) {
			coarser(all, seen_, ends.size() == 1, forms);
		}
		SoftTile tile = {};
		tile.levels = forms.size();
		for (uint32_t q = 0; q < forms.size(); q++) {
			const LocalVector<uint32_t> &l = forms[q].list;
			uint32_t triangles = l.size() / 3;
			LocalVector<uint64_t> order;
			order.resize(triangles);
			for (uint32_t i = 0; i < triangles; i++) {
				uint32_t code = 0;
				if (triangles > 160) {
					for (int j = 0; j < 3; j++) {
						float middle = (all[l[3 * i]].at[j] + all[l[3 * i + 1]].at[j] + all[l[3 * i + 2]].at[j]) / 3;
						code |= spread((uint32_t)CLAMP((middle - low[j]) / widest * 1023.0f, 0.0f, 1023.0f)) << j;
					}
				}
				order[i] = (uint64_t)code << 32 | i;
			}
			order.sort();
			SoftLevel &v = tile.level[q];
			v = { forms[q].edge, lumps.size(), 0, triangles, grain_of(all, l) };
			Lump lump;
			auto done = [&]() {
				for (uint32_t x : lump.corners) {
					seen[x] = -1;
					spot[place[x]] = -1;
				}
				lumps.push_back(lump);
				lump = Lump();
			};
			for (uint32_t i = 0; i < triangles; i++) {
				const uint32_t *t = &l[3 * (uint32_t)order[i]];
				if (lump.places.size() > SOFT_PLACES - 3 || lump.corners.size() > 240 - 3 || lump.triangles.size() >= 6 * 184) {
					done();
				}
				for (int j = 0; j < 3; j++) {
					int32_t &p = spot[place[t[j]]], &c = seen[t[j]];
					if (p < 0) {
						p = lump.places.size();
						lump.places.push_back(t[j]);
					}
					if (c < 0) {
						c = lump.corners.size();
						lump.corners.push_back(t[j]);
					}
				}
				for (int j = 0; j < 6; j++) {
					lump.triangles.push_back(j < 3 ? spot[place[t[j]]] : seen[t[j - 3]]);
				}
			}
			done();
			v.patches = lumps.size() - v.first;
		}
		tiles.push_back(tile);
	}
	uint32_t patches_at = sizeof(SoftSurface) + (tiles.size() - 1) * sizeof(SoftTile);
	uint32_t bytes = (patches_at + lumps.size() * sizeof(SoftPatch) + 63) & ~63u;
	LocalVector<uint32_t> at;
	for (const Lump &lump : lumps) {
		at.push_back(bytes);
		uint32_t p = (lump.places.size() + 15) & ~15u, c = (lump.corners.size() + 15) & ~15u, t = (lump.triangles.size() / 6 + 15) & ~15u;
		bool split = lump.corners.size() > lump.places.size();
		bytes += (p * (6 + (has & SOFT_BONES ? 8 : 0)) + c * (split + 2 + (has & SOFT_UV ? 4 : 0) + (has & SOFT_UV2 ? 4 : 0) + (has & SOFT_COLOR ? 4 : 0) + (has & SOFT_CUSTOM0 ? 16 : 0)) + t * (split ? 6 : 3) + 63) & ~63u;
	}
	bytes += 64;
	SoftSurface *s = (SoftSurface *)aligned_alloc(64, bytes);
	memset((void *)s, 0, bytes);
	s->bytes = bytes;
	s->has = has;
	s->bones = most_bones;
	s->tiles = tiles.size();
	s->triangles = list.size() / 3;
	s->coarse = p_far;
	s->patches = patches_at;
	for (int j = 0; j < 3; j++) {
		s->low[j] = low[j];
		s->step[j] = MAX(size[j], 1e-9f) / 65535.0f;
	}
	for (int j = 0; j < 4; j++) {
		s->uv_low[j] = uv_low[j];
		s->uv_step[j] = (uv_high[j] - uv_low[j]) / 65535.0f;
	}
	for (uint32_t i = 0; i < lumps.size(); i++) {
		const Lump &lump = lumps[i];
		SoftPatch &p = const_cast<SoftPatch *>(s->patch())[i];
		p.at = at[i];
		p.places = lump.places.size();
		p.corners = lump.corners.size();
		p.triangles = lump.triangles.size() / 6;
		SoftRows r = soft_rows(s, p);
		p.faces = r.a - (const uint8_t *)s;
		for (int j = 0; j < 3; j++) {
			p.low[j] = 65535;
			p.high[j] = 0;
		}
		uint32_t full = (p.places + 15) & ~15u;
		for (uint32_t q = 0; q < full; q++) {
			const Vertex &c = all[lump.places[MIN(q, p.places - 1u)]];
			for (int j = 0; j < 3; j++) {
				uint16_t to = (uint16_t)CLAMP((c.at[j] - s->low[j]) / s->step[j] + 0.5f, 0.0f, 65535.0f);
				const_cast<uint16_t *>(j == 0 ? r.x : j == 1 ? r.y : r.z)[q] = to;
				p.low[j] = MIN(p.low[j], to);
				p.high[j] = MAX(p.high[j], to);
			}
			for (int j = 0; j < 4 && r.bone; j++) {
				const_cast<uint8_t *>(r.bone)[full * j + q] = c.bone >> (8 * j);
				const_cast<uint8_t *>(r.weight)[full * j + q] = c.weight >> (8 * j);
			}
		}
		LocalVector<uint8_t> which; // the place of each corner
		which.resize(p.corners);
		for (uint32_t q = 0; q < 6u * p.triangles; q += 6) {
			for (int j = 0; j < 3; j++) {
				which[lump.triangles[q + 3 + j]] = lump.triangles[q + j];
			}
		}
		for (uint32_t q = 0; q < ((p.corners + 15) & ~15u); q++) {
			uint32_t k = MIN(q, p.corners - 1u);
			const Vertex &c = all[lump.corners[k]];
			if (r.which) {
				const_cast<uint8_t *>(r.which)[q] = which[k];
			}
			octahedron(c.normal, const_cast<int8_t *>(r.nx)[q], const_cast<int8_t *>(r.ny)[q]);
			const uint16_t *uvs[4] = { r.u, r.v, r.u2, r.v2 };
			for (int j = 0; j < 4; j++) {
				if (uvs[j]) {
					const_cast<uint16_t *>(uvs[j])[q] = s->uv_step[j] > 0 ? (uint16_t)CLAMP((c.uv[j] - s->uv_low[j]) / s->uv_step[j] + 0.5f, 0.0f, 65535.0f) : 0;
				}
			}
			if (r.color) {
				const_cast<uint32_t *>(r.color)[q] = c.color;
			}
			for (int j = 0; j < 4 && r.custom[0]; j++) {
				const_cast<float *>(r.custom[j])[q] = c.custom[j];
			}
		}
		const uint8_t *six[6] = { r.a, r.b, r.c, r.d, r.e, r.f };
		for (uint32_t q = 0; q < p.triangles; q++) {
			for (int j = 0; j < (r.which ? 6 : 3); j++) {
				const_cast<uint8_t *>(six[j])[q] = lump.triangles[6 * q + j];
			}
		}
	}
	for (uint32_t i = 0; i < tiles.size(); i++) {
		SoftTile &t = tiles[i];
		for (int j = 0; j < 3; j++) {
			t.low[j] = 65535;
			t.high[j] = 0;
			for (uint32_t k = t.level[0].first; k < t.level[0].first + t.level[0].patches; k++) {
				t.low[j] = MIN(t.low[j], s->patch()[k].low[j]);
				t.high[j] = MAX(t.high[j], s->patch()[k].high[j]);
			}
		}
		s->tile[i] = t;
	}
	return s;
}

static const int NOTHING = 0; // stands for a surface that cannot be drawn

// The numbers a surface came with, one array after the other.
static LocalVector<Vector<uint8_t> *> arrays_of(RenderingServerTypes::SurfaceData &p_surface) {
	LocalVector<Vector<uint8_t> *> all;
	all.push_back(&p_surface.vertex_data);
	all.push_back(&p_surface.attribute_data);
	all.push_back(&p_surface.skin_data);
	all.push_back(&p_surface.index_data);
	for (RenderingServerTypes::SurfaceData::LOD &l : p_surface.lods) {
		all.push_back(&l.index_data);
	}
	return all;
}

static uint8_t *write_down(uint8_t *p_to, const LocalVector<Vector<uint8_t> *> &p_arrays) { // each after its length
	for (const Vector<uint8_t> *a : p_arrays) {
		uint64_t many = a->size();
		memcpy(p_to, &many, 8);
		memcpy(p_to + 8, a->ptr(), many);
		p_to += 8 + many;
	}
	return p_to;
}

static void give_surface(const RendererDummy::DummyMesh *p_mesh, int p_surface, RenderingServerTypes::SurfaceData &r_surface) {
	const Vector<uint8_t> &packed = p_mesh->packed[p_surface];
	LocalVector<uint8_t> all;
	const uint8_t *from;
	if (packed.size()) {
		uint64_t bytes;
		memcpy(&bytes, packed.ptr(), 8);
		all.resize(bytes);
		Compression::decompress(all.ptr(), bytes, packed.ptr() + 8, packed.size() - 8, Compression::MODE_ZSTD);
		from = all.ptr();
	} else if (shared(p_mesh->drawn[p_surface])) {
		const SoftSurface *s = (const SoftSurface *)p_mesh->drawn[p_surface];
		from = (const uint8_t *)s + s->bytes;
	} else {
		return;
	}
	for (Vector<uint8_t> *a : arrays_of(r_surface)) {
		uint64_t many;
		memcpy(&many, from, 8);
		a->resize(many);
		memcpy(a->ptrw(), from + 8, many);
		from += 8 + many;
	}
}

static const uint32_t AT_ONCE = 2500; // triangles that get their coarser forms after one picture

static SoftSurface *surface_of(const RendererDummy::DummyMesh *p_mesh, int p_surface, bool p_far) {
	if (p_mesh->packed[p_surface].size()) {
		RenderingServerTypes::SurfaceData s = p_mesh->surfaces[p_surface];
		give_surface(p_mesh, p_surface, s);
		return make_surface(s, p_far);
	}
	return make_surface(p_mesh->surfaces[p_surface], p_far);
}

const SoftSurface *soft_surface(RendererDummy::DummyMesh *p_mesh, int p_surface) {
	void *&drawn = p_mesh->drawn[p_surface];
	if (!drawn) {
		// A large one is sure to be seen from afar: its coarser forms at once, for half of the work is the same and no later picture has to wait for them.
		const RenderingServerTypes::SurfaceData &s = p_mesh->surfaces[p_surface];
		bool large = (s.index_count ? s.index_count : s.vertex_count) > 3 * AT_ONCE && p_mesh->forgotten == 0;
		drawn = surface_of(p_mesh, p_surface, large);
		if (!drawn) {
			drawn = (void *)&NOTHING;
		}
	}
	return drawn == (void *)&NOTHING ? nullptr : (const SoftSurface *)drawn;
}

// A mesh of this life alone gets its coarser levels when it is far away for the first time: some of them after every picture, those with many triangles first.
struct Wish {
	RendererDummy::DummyMesh *mesh;
	int surface;
	uint32_t triangles;
	bool operator<(const Wish &p_other) const { return triangles > p_other.triangles; }
};
static LocalVector<Wish> wishes;

void soft_wish(RendererDummy::DummyMesh *p_mesh, int p_surface) {
	SoftSurface *s = (SoftSurface *)p_mesh->drawn[p_surface];
	if (p_mesh->forgotten > 2 || shared(s)) { // what changes all the time is not worth it
		return;
	}
	s->coarse = 1; // once
	wishes.push_back({ p_mesh, p_surface, s->triangles });
}

static void grant_wishes() {
	wishes.sort();
	uint32_t work = 0;
	for (const Wish &w : wishes) {
		SoftSurface *s = (SoftSurface *)w.mesh->drawn[w.surface];
		if (work > 0 && work + w.triangles > AT_ONCE) {
			s->coarse = 0; // another time
			continue;
		}
		work += w.triangles;
		SoftSurface *better = surface_of(w.mesh, w.surface, true);
		if (better) {
			free(s);
			w.mesh->drawn[w.surface] = better;
		}
	}
	wishes.clear();
}

// A game that has built its world is about to sleep, and all its copies will play in this world: whatever can be drawn gets its coarser forms now, so that no copy has to make them again.
void soft_prepare() {
	RendererDummy::MeshStorage *all = RendererDummy::MeshStorage::get_singleton();
	for (const RID &r : all->get_meshes()) {
		RendererDummy::DummyMesh *m = all->get_mesh(r);
		for (int i = 0; i < m->surfaces.size(); i++) {
			SoftSurface *s = (SoftSurface *)m->drawn[i];
			if (s && (s == (void *)&NOTHING || s->coarse || shared(s))) {
				continue;
			}
			SoftSurface *better = surface_of(m, i, true);
			if (better) {
				free(s);
				m->drawn[i] = better;
			}
		}
	}
}

static void free_surface(void *p_drawn) {
	if (p_drawn != (void *)&NOTHING) {
		drop(p_drawn);
	}
}

static LocalVector<RID> own_meshes; // of this life alone, since they were last pressed together

// A mesh that is met again and again lies on the shelf, as it is drawn and, behind that, as it came.
static void keep_surface(RID p_mesh, RenderingServerTypes::SurfaceData &r_surface, void *&r_drawn) {
	LocalVector<Vector<uint8_t> *> arrays = arrays_of(r_surface);
	uint64_t bytes = 0, key = hash(&r_surface.aabb, sizeof(AABB), r_surface.format ^ (uint64_t)r_surface.primitive << 60);
	for (const Vector<uint8_t> *a : arrays) {
		bytes += a->size() + 8;
		key = hash(a->ptr(), a->size(), key);
	}
	if (bytes < 2048 || r_surface.blend_shape_data.size()) {
		return;
	}
	void *there = find(key);
	if (!there && met(key)) {
		SoftSurface *s = make_surface(r_surface, true);
		if (s) {
			LocalVector<uint8_t> both;
			both.resize(s->bytes + bytes);
			memcpy(both.ptr(), s, s->bytes);
			write_down(both.ptr() + s->bytes, arrays);
			free(s);
			there = share(key, both.ptr(), both.size());
		}
	}
	if (!there) {
		own_meshes.push_back(p_mesh);
		return;
	}
	r_drawn = there;
	for (Vector<uint8_t> *a : arrays) {
		*a = Vector<uint8_t>();
	}
}

// Once a mesh is seen, hardly anybody asks for the numbers it came with.
static void pack_meshes() {
	for (const RID &r : own_meshes) {
		RendererDummy::DummyMesh *m = RendererDummy::MeshStorage::get_singleton()->get_mesh(r);
		for (int i = 0; m && i < m->surfaces.size(); i++) {
			if (m->surfaces[i].vertex_data.is_empty() || m->surfaces[i].blend_shape_data.size()) {
				continue;
			}
			LocalVector<Vector<uint8_t> *> arrays = arrays_of(m->surfaces.write[i]);
			uint64_t bytes = 0;
			for (const Vector<uint8_t> *a : arrays) {
				bytes += a->size() + 8;
			}
			LocalVector<uint8_t> all, less;
			all.resize(bytes);
			write_down(all.ptr(), arrays);
			less.resize(8 + Compression::get_max_compressed_buffer_size(bytes, Compression::MODE_ZSTD));
			memcpy(less.ptr(), &bytes, 8);
			int usual = Compression::zstd_level;
			Compression::zstd_level = -3; // 1 ms for 1 MB, and a third is left
			int64_t many = Compression::compress(less.ptr() + 8, all.ptr(), bytes, Compression::MODE_ZSTD);
			Compression::zstd_level = usual;
			if (many <= 0) {
				continue;
			}
			m->packed[i].resize(8 + many);
			memcpy(m->packed[i].ptrw(), less.ptr(), 8 + many);
			for (Vector<uint8_t> *a : arrays) {
				*a = Vector<uint8_t>();
			}
		}
	}
	own_meshes.clear();
}

// ---- before and after a picture ----------------------------------------------------------------------------------------
// What a life made and threw away while it was built goes back to the machine, and what it will hardly need again takes less room.
void soft_tidy() {
	static int pictures = 0;
	grant_wishes();
	if (++pictures == 3 || pictures % 100 == 0) {
		pack_meshes();
		soft_heap_rest();
	}
}

// A game sleeps when it is about to begin, and its copies play. What the sleeper has once drawn is there for all of them.
static void before_copy() {
	static bool drawn = false;
	if (!drawn) {
		drawn = true;
		LocalVector<uint8_t> picture;
		picture.resize(3 * 160 * 120);
		soft_draw(picture.ptr(), 160, 120);
		soft_heap_rest();
	}
	own_meshes.clear(); // the copies would have to write them anew
}

// The camera asks who stands between it and the hero, and makes them thin: a figure's box in the lists has room for every pose, so ask the pose it is in.
static bool ray_meets(const RendererSceneCull::Instance *p_instance, const Vector3 &p_from, const Vector3 &p_to) {
	if (p_instance->base_type != RSE::INSTANCE_MESH || !p_instance->skeleton.is_valid()) {
		return true;
	}
	Skeleton3D::hand_over_skins();
	return p_instance->transform.xform(RendererDummy::MeshStorage::get_singleton()->posed_aabb(p_instance->base, p_instance->skeleton)).intersects_segment(p_from, p_to);
}

void soft_begin() {
	soft_heap();
	if (!soft_display()) {
		return;
	}
	open_store();
	OS::get_singleton()->set_current_rendering_method("forward_plus", OS::get_singleton()->get_current_rendering_method_source()); // others may not ask for the depth and the like
	using namespace RendererDummy;
	MeshStorage::keep_surface = keep_surface;
	MeshStorage::give_surface = give_surface;
	MeshStorage::free_surface = free_surface;
	TextureStorage::new_image = new_image;
	TextureStorage::keep_image = keep_image;
	TextureStorage::give_image = give_image;
	TextureStorage::free_drawn = free_texture;
	TextureStorage::plain_letters = true;
	PortableCompressedTexture2D::keep_no_compressed_buffers = true;
	RendererSceneCull::pairs = false;
	RendererSceneCull::ray_meets = ray_meets;
	Skeleton3D::skins_on_demand = true;
	pthread_atfork(before_copy, nullptr, nullptr);
}
