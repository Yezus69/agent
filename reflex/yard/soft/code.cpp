#include "code.h"

#include "steps.h"
#include "texture.h"

#include "servers/rendering/shader_types.h"

#include <string.h>

typedef ShaderLanguage SL;

struct SoftSource {
	SL *language = nullptr;
	const SL::ShaderNode *tree = nullptr;
	int mode = 0;
	HashMap<uint64_t, SoftCode *> kinds;
	LocalVector<StringName> names; // of the uniforms, in the order of their numbers
	LocalVector<int> places; // where each begins
	LocalVector<uint8_t> counts; // numbers a loop goes by: another program for every value
};

namespace {

} // namespace

// ---- steps ---------------------------------------------------------------------------------------------------------------------
void soft_look(const SoftStep *s, const SoftMadeRun *p_run, long i) {
	const SoftRun &r = *p_run->run;
	const SoftSampler &m = p_run->code->samplers[s->slot];
	const SoftTexture *t = m.kind == SoftSampler::PICTURE ? r.pictures[s->slot] : nullptr;
	float *to = r.work + s->to + i;
	V u = _mm512_loadu_ps(r.work + s->a.at + (i & s->a.step)), v = _mm512_loadu_ps(r.work + s->b.at + (i & s->b.step)), out[4] = { zero(), zero(), zero(), set1(1) };
	if ((s->parts & 16) && _mm512_test_epi32_mask(_mm512_loadu_si512(r.work + s->weight.at + (i & s->weight.step)), seti(0x7FFFFFFF)) == 0) {
		out[3] = zero();
	} else if (t) {
		soft_sample(t, u, v, _mm512_loadu_ps(r.work + s->c.at + (i & s->c.step)), m.nearest, m.repeat, m.light, s->parts, out);
	} else if (m.kind != SoftSampler::NOTHING && r.screen) {
		I x = _mm512_cvttps_epi32(mul(clamp01(u), set1(r.screen->wide - 0.01f))), y = _mm512_cvttps_epi32(mul(clamp01(v), set1(r.screen->high - 0.01f)));
		I at = _mm512_add_epi32(_mm512_mullo_epi32(y, seti(r.screen->stride)), x);
		if (m.kind == SoftSampler::SCREEN) {
			int first_ = _mm_cvtsi128_si32(_mm512_castsi512_si128(at));
			if (_mm512_cmpeq_epi32_mask(at, _mm512_add_epi32(seti(first_), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))) == 0xFFFF) { // dots that lie side by side
				for (int k = 0; k < 3; k++) {
					out[k] = _mm512_loadu_ps(r.screen->paint[k] + first_);
				}
			} else {
				for (int k = 0; k < 3; k++) {
					out[k] = _mm512_i32gather_ps(at, r.screen->paint[k], 4);
				}
			}
		} else if (r.depth) { // as the card keeps it: 1 near, 0 far away
			out[0] = out[1] = out[2] = nmad(_mm512_i32gather_ps(at, r.depth, 4), set1(-r.given[G_PROJECTION + 14]), set1(-r.given[G_PROJECTION + 10]));
		}
	} else {
		out[0] = out[1] = out[2] = set1(1);
	}
	for (int k = 0; k < 4; k++) {
		if (s->parts >> k & 1) {
			_mm512_storeu_ps(to + k * SOFT_BATCH, out[k]);
		}
	}
}

void soft_run(const SoftList &p_list, const SoftCode *p_code, const SoftRun &p_run, int p_many) {
	SoftMadeRun run = { p_code, &p_run };
	if (p_list.made) {
		p_list.made(p_run.work, p_many, &run);
		return;
	}
	float *work = p_run.work;
	for (const SoftStep &s : p_list.steps) {
		float *to = work + s.to;
		const float *a_ = work + s.a.at, *b_ = work + s.b.at, *c_ = work + s.c.at;
		switch (s.op) {
#define DO(N, K, E) \
	case N: \
		for (int i = 0; i < p_many; i += 16) { \
			[[maybe_unused]] V a = _mm512_loadu_ps(a_ + (i & s.a.step)), b = _mm512_loadu_ps(b_ + (i & s.b.step)), c = _mm512_loadu_ps(c_ + (i & s.c.step)); \
			_mm512_storeu_ps(to + i, E); \
		} \
		break;
			STEPS(DO)
#undef DO
			case LOOK:
				for (int i = 0; i < p_many; i += 16) {
					soft_look(&s, &run, i);
				}
				break;
		}
	}
}

void soft_prepare(const SoftCode *p_code, const SoftRun &p_run, const float *p_given, bool p_again) {
	float *to = p_run.work + 16 * (p_again ? p_code->constants.size() : 0);
	for (uint32_t i = 0; i < p_code->constants.size() && !p_again; i++) {
		_mm512_storeu_ps(to, set1(p_code->constants[i]));
		to += 16;
	}
	for (uint32_t g : p_code->loads) {
		_mm512_storeu_ps(to, set1(p_given[g]));
		to += 16;
	}
	soft_run(p_code->before, p_code, p_run, 16);
}

namespace {

// ---- taking a shader apart ---------------------------------------------------------------------------------------------------------
enum Rate { ALWAYS, SAME, CORNER, DOT }; // known at once, the same for a whole thing, for every corner, for every dot

struct Node {
	uint16_t op, slot;
	int a, b, c;
	uint32_t bits;
	uint8_t rate;
};

struct Val {
	SL::DataType type = SL::TYPE_VOID;
	int size = 0; // of an array
	LocalVector<int> c;
};

static int wide(SL::DataType t) {
	switch (t) {
		case SL::TYPE_VOID:
			return 0;
		case SL::TYPE_BVEC2:
		case SL::TYPE_IVEC2:
		case SL::TYPE_UVEC2:
		case SL::TYPE_VEC2:
			return 2;
		case SL::TYPE_BVEC3:
		case SL::TYPE_IVEC3:
		case SL::TYPE_UVEC3:
		case SL::TYPE_VEC3:
			return 3;
		case SL::TYPE_BVEC4:
		case SL::TYPE_IVEC4:
		case SL::TYPE_UVEC4:
		case SL::TYPE_VEC4:
		case SL::TYPE_MAT2:
			return 4;
		case SL::TYPE_MAT3:
			return 9;
		case SL::TYPE_MAT4:
			return 16;
		default:
			return 1;
	}
}

static int side(SL::DataType t) { return t == SL::TYPE_MAT2 ? 2 : t == SL::TYPE_MAT3 ? 3 : t == SL::TYPE_MAT4 ? 4 : 0; }

static SL::DataType base(SL::DataType t) {
	return t >= SL::TYPE_BOOL && t <= SL::TYPE_BVEC4 ? SL::TYPE_BOOL : t >= SL::TYPE_INT && t <= SL::TYPE_IVEC4 ? SL::TYPE_INT : t >= SL::TYPE_UINT && t <= SL::TYPE_UVEC4 ? SL::TYPE_UINT : t >= SL::TYPE_FLOAT && t <= SL::TYPE_MAT4 ? SL::TYPE_FLOAT : t;
}

static SL::DataType many(SL::DataType p_base, int n) { return (SL::DataType)(p_base + n - 1); }

static uint32_t as_bits(float a) {
	uint32_t b;
	memcpy(&b, &a, 4);
	return b;
}
static float as_float(uint32_t b) {
	float a;
	memcpy(&a, &b, 4);
	return a;
}

struct Reader {
	const SL::ShaderNode *tree;
	int mode;
	SoftCode *code;
	const LocalVector<uint32_t> *values; // of the uniforms
	const LocalVector<uint8_t> *kinds; // 0: to be asked for every time, 1: as it is here
	SoftSource *source;
	bool light = false; // a sky is asked for the light that falls from it
	bool failed = false, again = false;
	const char *why = "";

	LocalVector<Node> n;
	LocalVector<int> table;
	int no, yes, zero_, one_; // two masks and two numbers

	struct Slot {
		StringName name;
		Val v;
		int live;
	};
	LocalVector<Slot> vars;
	uint32_t frame = 0;
	HashMap<StringName, Val> world;
	int live, outer, thrown;
	struct Frame {
		Val out;
		int dead;
	} *call = nullptr;
	struct Loop {
		int broken, skipped;
	} *loop = nullptr;
	int depth = 0;
	Rate stage = CORNER;

	void fail(const char *p_why) {
		if (!failed) {
			why = p_why;
		}
		failed = true;
	}

	// The turns of a loop have to be known here: what they hang on gets a program for every value.
	void count_by(int a) {
		if (a < 0) {
			return;
		}
		const Node x = n[a];
		if (x.op == GIVEN) {
			if (x.bits >= G_OWN && !source->counts[x.bits - G_OWN]) {
				source->counts[x.bits - G_OWN] = 1;
				again = true;
			}
		} else if (x.rate == SAME) {
			count_by(x.a);
			count_by(x.b);
			count_by(x.c);
		}
	}

	// -- numbers --
	int find(const Node &k) {
		if (n.size() * 2 >= table.size()) {
			table.resize(MAX(table.size() * 2, 1024u));
			for (int &t : table) {
				t = -1;
			}
			for (uint32_t i = 0; i < n.size(); i++) {
				table[seat(n[i])] = i;
			}
		}
		uint32_t s = seat(k);
		if (table[s] < 0) {
			if (n.size() > 60000) {
				fail("too long");
				return zero_;
			}
			n.push_back(k);
			table[s] = n.size() - 1;
		}
		return table[s];
	}
	uint32_t seat(const Node &k) {
		uint32_t h = k.op * 0x9E3779B1u ^ k.slot * 0x85EBCA77u ^ k.bits;
		h = (h ^ (uint32_t)k.a) * 0xC2B2AE3Du;
		h = (h ^ h >> 15 ^ (uint32_t)k.b) * 0x27D4EB2Fu;
		h = (h ^ h >> 13 ^ (uint32_t)k.c) * 0x165667B1u;
		h ^= h >> 16;
		for (;; h++) {
			int t = table[h & (table.size() - 1)];
			if (t < 0 || (n[t].op == k.op && n[t].slot == k.slot && n[t].a == k.a && n[t].b == k.b && n[t].c == k.c && n[t].bits == k.bits)) {
				return h & (table.size() - 1);
			}
		}
	}
	int fixed(uint32_t p_bits) { return find({ CONSTANT, 0, -1, -1, -1, p_bits, ALWAYS }); }
	int num(float a) { return fixed(as_bits(a)); }
	int given(int g) { return find({ GIVEN, 0, -1, -1, -1, (uint32_t)g, SAME }); }
	int input(int i) { return find({ INPUT, (uint16_t)i, -1, -1, -1, 0, (uint8_t)(i >= IN_PLACE && i < IN_LINK ? CORNER : DOT) }); }
	bool is(int a) const { return n[a].op == CONSTANT; }

	int make(int op, int a, int b = -1, int c = -1) {
		if (is(a) && (b < 0 || is(b)) && (c < 0 || is(c))) {
			alignas(64) float w[4][16];
			for (int i = 0; i < 16; i++) {
				w[0][i] = as_float(n[a].bits);
				w[1][i] = b < 0 ? 0 : as_float(n[b].bits);
				w[2][i] = c < 0 ? 0 : as_float(n[c].bits);
			}
			SoftList s;
			s.steps.push_back({ (uint16_t)op, 0, 48, { 0, 0 }, { 16, 0 }, { 32, 0 }, 0, { 0, 0 } });
			SoftRun r = { w[0], nullptr, nullptr, nullptr, nullptr };
			soft_run(s, nullptr, r, 16);
			return num(w[3][0]);
		}
		uint32_t A = is(a) ? n[a].bits : 0x7FFFFFFF, B = b >= 0 && is(b) ? n[b].bits : 0x7FFFFFFF;
		const uint32_t ONE = 0x3F800000, NEGATIVE_ZERO = 0x80000000;
		switch (op) {
			case ADD:
				if (A == 0 || A == NEGATIVE_ZERO) {
					return b;
				}
				if (B == 0 || B == NEGATIVE_ZERO) {
					return a;
				}
				break;
			case SUB:
				if (B == 0) {
					return a;
				}
				if (a == b) {
					return zero_;
				}
				break;
			case MUL:
				if (A == ONE) {
					return b;
				}
				if (B == ONE) {
					return a;
				}
				if (A == 0 || B == 0 || A == NEGATIVE_ZERO || B == NEGATIVE_ZERO) {
					return zero_;
				}
				break;
			case DIV:
				if (B == ONE) {
					return a;
				}
				if (A == 0) {
					return zero_;
				}
				if (is(b) && B != 0) {
					return make(MUL, a, num(1 / as_float(B)));
				}
				break;
			case POW:
				if (B == ONE) {
					return a;
				}
				if (B == as_bits(2)) {
					return make(MUL, a, a);
				}
				break;
			case LEAST:
			case MOST:
				if (a == b) {
					return a;
				}
				break;
			case AND:
				if (A == 0 || B == 0) {
					return no;
				}
				if (A == ~0u || a == b) {
					return b;
				}
				if (B == ~0u) {
					return a;
				}
				break;
			case OR:
				if (A == ~0u || B == ~0u) {
					return yes;
				}
				if (A == 0 || a == b) {
					return b;
				}
				if (B == 0) {
					return a;
				}
				break;
			case XOR:
				if (A == 0) {
					return b;
				}
				if (B == 0) {
					return a;
				}
				if (B == ~0u && n[a].op == XOR && n[a].b == yes) {
					return n[a].a;
				}
				if (B == ~0u && n[a].op == XOR && n[a].a == yes) {
					return n[a].b;
				}
				break;
			case IADD:
				if (A == 0) {
					return b;
				}
				if (B == 0) {
					return a;
				}
				break;
			case IMUL:
				if (A == 1) {
					return b;
				}
				if (B == 1) {
					return a;
				}
				break;
			case PICK:
				if (is(a)) {
					return A ? b : c;
				}
				if (b == c) {
					return b;
				}
				if (n[a].op == XOR && (n[a].a == yes || n[a].b == yes)) {
					return make(PICK, n[a].a == yes ? n[a].b : n[a].a, c, b);
				}
				if (n[b].op == PICK && n[b].a == a) {
					return make(PICK, a, n[b].b, c);
				}
				if (n[c].op == PICK && n[c].a == a) {
					return make(PICK, a, b, n[c].c);
				}
				break;
		}
		if (a > b && b >= 0 && (op == ADD || op == MUL || op == LEAST || op == MOST || op == AND || op == OR || op == XOR || op == IADD || op == IMUL || op == EQ || op == IEQ)) {
			SWAP(a, b);
		}
		uint8_t rate = MAX(n[a].rate, MAX(b < 0 ? 0 : n[b].rate, c < 0 ? 0 : n[c].rate));
		return find({ (uint16_t)op, 0, a, b, c, 0, rate });
	}
	int inverse(int a) { return make(XOR, a, yes); }
	int negative(int a) { return make(SUB, zero_, a); }

	// how a number changes to the right (0) or down (1)
	HashMap<int, int> slopes[2];
	int slope(int a, int axis) {
		const Node k = n[a];
		if (k.rate < DOT) {
			return zero_;
		}
		const int *known = slopes[axis].getptr(a);
		if (known) {
			return *known;
		}
		auto d = [&](int x) { return slope(x, axis); };
		int r = zero_;
		switch (k.op) {
			case INPUT:
				if (k.slot == IN_X || k.slot == IN_Y) {
					r = (k.slot == IN_X) == (axis == 0) ? one_ : zero_;
				} else if (k.slot == IN_W) {
					r = negative(make(MUL, make(MUL, a, a), input(axis ? IN_GY : IN_GX)));
				}
				break;
			case LINK:
				r = k.b ? zero_ : find({ (uint16_t)(axis ? DOWN : ACROSS), 0, k.a, -1, -1, 0, DOT });
				break;
			case ADD:
				r = make(ADD, d(k.a), d(k.b));
				break;
			case SUB:
				r = make(SUB, d(k.a), d(k.b));
				break;
			case MUL:
				r = make(ADD, make(MUL, d(k.a), k.b), make(MUL, k.a, d(k.b)));
				break;
			case DIV:
				r = make(DIV, make(SUB, d(k.a), make(MUL, a, d(k.b))), k.b);
				break;
			case LEAST:
				r = make(PICK, make(LT, k.a, k.b), d(k.a), d(k.b));
				break;
			case MOST:
				r = make(PICK, make(LT, k.b, k.a), d(k.a), d(k.b));
				break;
			case ABS:
				r = make(PICK, make(LT, k.a, zero_), negative(d(k.a)), d(k.a));
				break;
			case SQRT:
				r = make(MUL, d(k.a), make(DIV, num(0.5f), make(MOST, a, num(1e-10f))));
				break;
			case RSQRT:
				r = make(MUL, d(k.a), make(MUL, num(-0.5f), make(MUL, a, make(MUL, a, a))));
				break;
			case SIN:
				r = make(MUL, d(k.a), make(COS, k.a));
				break;
			case COS:
				r = negative(make(MUL, d(k.a), make(SIN, k.a)));
				break;
			case EXP2:
				r = make(MUL, make(MUL, d(k.a), a), num(0.69314718f));
				break;
			case LOG2:
				r = make(DIV, make(MUL, d(k.a), num(1.44269504f)), k.a);
				break;
			case POW:
				r = make(MUL, d(k.a), make(MUL, k.b, make(DIV, a, make(MOST, k.a, num(1e-10f)))));
				break;
			case ATAN2:
				r = make(DIV, make(SUB, make(MUL, k.b, d(k.a)), make(MUL, k.a, d(k.b))), make(MOST, make(ADD, make(MUL, k.a, k.a), make(MUL, k.b, k.b)), num(1e-10f)));
				break;
			case PICK:
				r = make(PICK, k.a, d(k.b), d(k.c));
				break;
			case PART: { // what lies a dot further on
				const Node l = n[k.a];
				int there = find({ LOOK, l.slot, plus(l.a, d(l.a)), plus(l.b, d(l.b)), l.c, 0, DOT });
				r = make(SUB, find({ PART, k.slot, there, -1, -1, 0, DOT }), a);
			} break;
			default:
				break;
		}
		slopes[axis][a] = r;
		return r;
	}

	// -- values --
	Val val(SL::DataType t, std::initializer_list<int> c) {
		Val v;
		v.type = t;
		for (int x : c) {
			v.c.push_back(x);
		}
		return v;
	}
	Val scalar(int a) { return val(SL::TYPE_FLOAT, { a }); }
	Val truth(int a) { return val(SL::TYPE_BOOL, { a }); }
	Val vec(const int *a, int k) {
		Val v;
		v.type = many(SL::TYPE_FLOAT, k);
		for (int i = 0; i < k; i++) {
			v.c.push_back(a[i]);
		}
		return v;
	}
	Val empty(SL::DataType t, int size) {
		Val v;
		v.type = t;
		v.size = size;
		for (int i = 0; i < wide(t) * MAX(size, 1); i++) {
			v.c.push_back(zero_);
		}
		return v;
	}
	int to(int a, SL::DataType from, SL::DataType into) {
		if (from == into) {
			return a;
		}
		if (into == SL::TYPE_FLOAT) {
			return from == SL::TYPE_BOOL ? make(AND, a, one_) : make(from == SL::TYPE_INT ? ITOF : UTOF, a);
		}
		if (into == SL::TYPE_BOOL) {
			return from == SL::TYPE_FLOAT ? inverse(make(EQ, a, zero_)) : inverse(make(IEQ, a, zero_));
		}
		if (from == SL::TYPE_BOOL) {
			return make(AND, a, fixed(1));
		}
		return from == SL::TYPE_FLOAT ? make(into == SL::TYPE_INT ? FTOI : FTOU, a) : a;
	}
	int at(const Val &v, int i) const { return v.c[v.c.size() == 1 ? 0 : i]; }
	template <typename F>
	Val each(const Val &a, F f) {
		Val r;
		r.type = a.type;
		for (int x : a.c) {
			r.c.push_back(f(x));
		}
		return r;
	}
	template <typename F>
	Val each(const Val &a, const Val &b, F f) {
		Val r;
		r.type = a.c.size() >= b.c.size() ? a.type : b.type;
		for (uint32_t i = 0; i < MAX(a.c.size(), b.c.size()); i++) {
			r.c.push_back(f(at(a, i), at(b, i)));
		}
		return r;
	}
	template <typename F>
	Val each(const Val &a, const Val &b, const Val &c, F f) {
		Val r;
		r.type = a.c.size() >= b.c.size() && a.c.size() >= c.c.size() ? a.type : b.c.size() >= c.c.size() ? b.type : c.type;
		for (uint32_t i = 0; i < MAX(MAX(a.c.size(), b.c.size()), c.c.size()); i++) {
			r.c.push_back(f(at(a, i), at(b, i), at(c, i)));
		}
		return r;
	}
	int plus(int a, int b) { return make(ADD, a, b); }
	int minus(int a, int b) { return make(SUB, a, b); }
	int times(int a, int b) { return make(MUL, a, b); }
	int dot(const Val &a, const Val &b) {
		int r = zero_;
		for (uint32_t i = 0; i < a.c.size(); i++) {
			r = plus(r, times(a.c[i], at(b, i)));
		}
		return r;
	}
	int mix(int a, int b, int t) { return plus(a, times(minus(b, a), t)); }
	int clamp(int a, int lo, int hi) { return make(LEAST, make(MOST, a, lo), hi); }
	int fract(int a) { return minus(a, make(FLOOR, a)); }
	Val unit(const Val &a) {
		int s = make(RSQRT, dot(a, a));
		return each(a, [&](int x) { return times(x, s); });
	}
	Val cross(const Val &a, const Val &b) {
		return val(SL::TYPE_VEC3, { minus(times(a.c[1], b.c[2]), times(a.c[2], b.c[1])), minus(times(a.c[2], b.c[0]), times(a.c[0], b.c[2])), minus(times(a.c[0], b.c[1]), times(a.c[1], b.c[0])) });
	}

	Val multiply(const Val &a, const Val &b) {
		int p = side(a.type), q = side(b.type);
		if (p && q) {
			Val r = empty(a.type, 0);
			for (int i = 0; i < p; i++) {
				for (int j = 0; j < p; j++) {
					int s = zero_;
					for (int k = 0; k < p; k++) {
						s = plus(s, times(a.c[k * p + j], b.c[i * p + k]));
					}
					r.c[i * p + j] = s;
				}
			}
			return r;
		}
		if (p && b.c.size() > 1) {
			Val r = empty(b.type, 0);
			for (int j = 0; j < p; j++) {
				int s = zero_;
				for (int k = 0; k < p; k++) {
					s = plus(s, times(a.c[k * p + j], b.c[k]));
				}
				r.c[j] = s;
			}
			return r;
		}
		if (q && a.c.size() > 1) {
			Val r = empty(a.type, 0);
			for (int j = 0; j < q; j++) {
				int s = zero_;
				for (int k = 0; k < q; k++) {
					s = plus(s, times(a.c[k], b.c[j * q + k]));
				}
				r.c[j] = s;
			}
			return r;
		}
		return each(a, b, [&](int x, int y) { return times(x, y); });
	}

	Val inverse_of(const Val &m) {
		int s = side(m.type);
		if (s == 4) { // of matrices that move and turn
			Val three = val(SL::TYPE_MAT3, { m.c[0], m.c[1], m.c[2], m.c[4], m.c[5], m.c[6], m.c[8], m.c[9], m.c[10] });
			Val i = inverse_of(three), at = multiply(i, val(SL::TYPE_VEC3, { m.c[12], m.c[13], m.c[14] }));
			return val(SL::TYPE_MAT4, { i.c[0], i.c[1], i.c[2], zero_, i.c[3], i.c[4], i.c[5], zero_, i.c[6], i.c[7], i.c[8], zero_, negative(at.c[0]), negative(at.c[1]), negative(at.c[2]), one_ });
		}
		if (s == 2) {
			int d = make(DIV, one_, minus(times(m.c[0], m.c[3]), times(m.c[1], m.c[2])));
			return val(SL::TYPE_MAT2, { times(m.c[3], d), negative(times(m.c[1], d)), negative(times(m.c[2], d)), times(m.c[0], d) });
		}
		Val x = vec(&m.c[0], 3), y = vec(&m.c[3], 3), z = vec(&m.c[6], 3);
		Val a = cross(y, z), b = cross(z, x), c = cross(x, y);
		int d = make(DIV, one_, dot(x, a));
		return val(SL::TYPE_MAT3, { times(a.c[0], d), times(b.c[0], d), times(c.c[0], d), times(a.c[1], d), times(b.c[1], d), times(c.c[1], d), times(a.c[2], d), times(b.c[2], d), times(c.c[2], d) });
	}

	// -- pictures --
	int sampler(const StringName &p_name) {
		for (uint32_t i = 0; i < code->samplers.size(); i++) {
			if (code->samplers[i].name == p_name) {
				return i;
			}
		}
		SoftSampler s = { SoftSampler::PICTURE, false, true, false, p_name };
		const SL::ShaderNode::Uniform *u = tree->uniforms.getptr(p_name);
		if (u) {
			s.nearest = u->filter == SL::FILTER_NEAREST || u->filter == SL::FILTER_NEAREST_MIPMAP || u->filter == SL::FILTER_NEAREST_MIPMAP_ANISOTROPIC;
			s.repeat = u->repeat == SL::REPEAT_ENABLE || (u->repeat == SL::REPEAT_DEFAULT && mode == RSE::SHADER_SPATIAL);
			s.light = soft_is_color(*u) && mode != RSE::SHADER_CANVAS_ITEM;
			typedef SL::ShaderNode::Uniform U;
			s.kind = u->hint == U::HINT_SCREEN_TEXTURE ? SoftSampler::SCREEN : u->hint == U::HINT_DEPTH_TEXTURE ? SoftSampler::DEPTH : u->hint == U::HINT_NORMAL_ROUGHNESS_TEXTURE ? SoftSampler::NOTHING : SoftSampler::PICTURE;
			code->reads_screen |= s.kind != SoftSampler::PICTURE;
			for (uint32_t i = 0; i < source->names.size() && s.kind == SoftSampler::PICTURE; i++) {
				uint32_t same = source->names[i] == p_name ? (*values)[source->places[i]] >> 8 : 0;
				if (same) { // an earlier name for the same picture
					int first = sampler(source->names[same - 1]);
					const SoftSampler &m = code->samplers[first];
					if (m.nearest == s.nearest && m.repeat == s.repeat && m.light == s.light) {
						return first;
					}
				}
			}
		} else if (p_name != StringName("TEXTURE")) {
			s.kind = SoftSampler::NOTHING;
		}
		code->samplers.push_back(s);
		return code->samplers.size() - 1;
	}
	// 0: there is none, 1: nothing in it can be seen through, 2: some can
	int picture_kind(int s) {
		const SoftSampler &m = code->samplers[s];
		if (m.kind != SoftSampler::PICTURE) {
			return 2;
		}
		for (uint32_t i = 0; i < source->names.size(); i++) {
			if (source->names[i] == m.name) {
				return (*values)[source->places[i]] & 255;
			}
		}
		return 2;
	}
	Val size_of(int s) { // of the picture as it was made
		for (uint32_t i = 0; i < source->names.size(); i++) {
			if (source->names[i] == code->samplers[s].name && picture_kind(s)) {
				return val(SL::TYPE_VEC2, { given(G_OWN + source->places[i] + 1), given(G_OWN + source->places[i] + 2) });
			}
		}
		return code->samplers[s].kind == SoftSampler::SCREEN || code->samplers[s].kind == SoftSampler::DEPTH ? val(SL::TYPE_VEC2, { given(G_SCREEN), given(G_SCREEN + 1) }) : val(SL::TYPE_VEC2, { one_, one_ });
	}
	int level_of(int s, int u, int v) { // how small a copy is right for how much of the picture lies under a dot
		if (stage != DOT) {
			return zero_;
		}
		Val size = size_of(s);
		int far[2];
		for (int k = 0; k < 2; k++) {
			int a = times(slope(u, k), size.c[0]), b = times(slope(v, k), size.c[1]);
			far[k] = plus(times(a, a), times(b, b));
		}
		int most = make(MOST, far[0], far[1]), least = make(LEAST, far[0], far[1]);
		return times(make(LOG2, make(MOST, least, times(most, num(0.25f)))), num(0.5f)); // a slanted face stays sharp, like the card's filter leaves it
	}
	Val picture(int s, int u, int v, int level) {
		int kind = picture_kind(s);
		if (kind == 0) {
			typedef SL::ShaderNode::Uniform U;
			U::Hint h = tree->uniforms[code->samplers[s].name].hint;
			if (h == U::HINT_NORMAL || h == U::HINT_ROUGHNESS_NORMAL) {
				return val(SL::TYPE_VEC4, { num(0.5f), num(0.5f), one_, one_ });
			}
			int c = h == U::HINT_DEFAULT_BLACK || h == U::HINT_DEFAULT_TRANSPARENT ? zero_ : one_;
			return val(SL::TYPE_VEC4, { c, c, c, h == U::HINT_DEFAULT_TRANSPARENT ? zero_ : one_ });
		}
		if (code->samplers[s].kind != SoftSampler::PICTURE) {
			level = zero_;
		}
		int l = find({ LOOK, (uint16_t)s, u, v, level, 0, MAX(n[u].rate, MAX(n[v].rate, n[level].rate)) });
		Val r;
		r.type = SL::TYPE_VEC4;
		for (int k = 0; k < 4; k++) {
			r.c.push_back(k == 3 && kind == 1 ? one_ : find({ PART, (uint16_t)k, l, -1, -1, 0, n[l].rate }));
		}
		return r;
	}

	// -- names --
	Val uniform(const StringName &p_name, const SL::ShaderNode::Uniform &u) {
		if (u.type >= SL::TYPE_SAMPLER2D && u.type < SL::TYPE_STRUCT) {
			Val v;
			v.type = u.type;
			v.c.push_back(sampler(p_name));
			return v;
		}
		Val v = empty(u.type, u.array_size);
		for (uint32_t i = 0; i < source->names.size(); i++) {
			if (source->names[i] == p_name) {
				for (uint32_t k = 0; k < v.c.size(); k++) {
					int place = source->places[i] + k;
					v.c[k] = (*kinds)[place] ? fixed((*values)[place]) : given(G_OWN + place);
				}
			}
		}
		return v;
	}
	Val matrix(int g, int s, bool moves) {
		Val v = empty(s == 3 ? SL::TYPE_MAT3 : SL::TYPE_MAT4, 0);
		for (int i = 0; i < s * s; i++) {
			v.c[i] = moves && i % 4 == 3 ? (i == 15 ? one_ : zero_) : given(g + i);
		}
		return v;
	}
	Val named(const StringName &p_name) {
		for (int i = (int)vars.size() - 1; i >= (int)frame; i--) {
			if (vars[i].name == p_name) {
				return vars[i].v;
			}
		}
		const Val *w = world.getptr(p_name);
		if (w) {
			return *w;
		}
		Val v;
		const SL::ShaderNode::Uniform *u = tree->uniforms.getptr(p_name);
		const SL::ShaderNode::Constant *c = tree->constants.getptr(p_name);
		if (u) {
			v = uniform(p_name, *u);
		} else if (c) {
			uint32_t was = frame;
			frame = vars.size();
			v = eval(c->initializer);
			frame = was;
			v.size = c->array_size;
		} else {
			v = builtin(p_name);
		}
		world[p_name] = v;
		return v;
	}
	Val builtin(const StringName &p_name) {
		String s = p_name;
		if (s == "TIME") {
			return scalar(given(G_TIME));
		}
		if (s == "PI" || s == "TAU" || s == "E") {
			return scalar(num(s == "PI" ? 3.14159265f : s == "TAU" ? 6.2831853f : 2.7182818f));
		}
		if (s == "VIEW_MATRIX") {
			return matrix(G_VIEW, 4, true);
		}
		if (s == "INV_VIEW_MATRIX" || s == "MAIN_CAM_INV_VIEW_MATRIX") {
			return matrix(G_INV_VIEW, 4, true);
		}
		if (s == "PROJECTION_MATRIX") {
			return matrix(G_PROJECTION, 4, false);
		}
		if (s == "INV_PROJECTION_MATRIX") {
			return matrix(G_INV_PROJECTION, 4, false);
		}
		if (s == "MODEL_MATRIX" && mode == RSE::SHADER_SPATIAL) {
			return matrix(G_MODEL, 4, true);
		}
		if (s == "MODEL_NORMAL_MATRIX") {
			return matrix(G_MODEL_NORMAL, 3, false);
		}
		if (s == "VIEWPORT_SIZE" && mode == RSE::SHADER_SPATIAL) { // to find the dots beside one
			return val(SL::TYPE_VEC2, { make(DIV, one_, given(G_DOT)), make(DIV, one_, given(G_DOT + 1)) });
		}
		if (s == "VIEWPORT_SIZE") {
			return val(SL::TYPE_VEC2, { given(G_SCREEN), given(G_SCREEN + 1) });
		}
		if (s == "SCREEN_PIXEL_SIZE") {
			return val(SL::TYPE_VEC2, { make(DIV, one_, given(G_SCREEN)), make(DIV, one_, given(G_SCREEN + 1)) });
		}
		if (s == "CAMERA_POSITION_WORLD") {
			return val(SL::TYPE_VEC3, { given(G_INV_VIEW + 12), given(G_INV_VIEW + 13), given(G_INV_VIEW + 14) });
		}
		if (s == "CAMERA_DIRECTION_WORLD") {
			return val(SL::TYPE_VEC3, { negative(given(G_INV_VIEW + 8)), negative(given(G_INV_VIEW + 9)), negative(given(G_INV_VIEW + 10)) });
		}
		if (s == "NODE_POSITION_WORLD") {
			return val(SL::TYPE_VEC3, { given(G_MODEL + 12), given(G_MODEL + 13), given(G_MODEL + 14) });
		}
		if (s == "NODE_POSITION_VIEW") {
			return val(SL::TYPE_VEC3, { given(G_MODELVIEW + 12), given(G_MODELVIEW + 13), given(G_MODELVIEW + 14) });
		}
		if (s == "INSTANCE_CUSTOM") {
			return val(SL::TYPE_VEC4, { given(G_CUSTOM), given(G_CUSTOM + 1), given(G_CUSTOM + 2), given(G_CUSTOM + 3) });
		}
		if (s == "INSTANCE_ID") {
			return val(SL::TYPE_INT, { make(FTOI, given(G_ID)) });
		}
		if (s == "EXPOSURE" || s == "CLIP_SPACE_FAR") {
			return scalar(s == "EXPOSURE" ? one_ : zero_);
		}
		if (s == "TEXTURE") {
			Val v;
			v.type = SL::TYPE_SAMPLER2D;
			v.c.push_back(sampler(p_name));
			return v;
		}
		// everything else is off, or nothing
		for (const KeyValue<StringName, SL::FunctionInfo> &f : ShaderTypes::get_singleton()->get_functions((RSE::ShaderMode)mode)) {
			const SL::BuiltInInfo *b = f.value.built_ins.getptr(p_name);
			if (b) {
				return empty(b->type, 0);
			}
		}
		fail("an unknown name");
		return scalar(zero_);
	}

	void set(const StringName &p_name, const Val &v) {
		for (int i = (int)vars.size() - 1; i >= (int)frame; i--) {
			if (vars[i].name == p_name) {
				blend(vars[i].v, v, vars[i].live == live ? yes : live);
				return;
			}
		}
		Val now = named(p_name);
		blend(now, v, make(AND, outer, live));
		world[p_name] = now;
	}
	void blend(Val &r_to, const Val &v, int m) {
		for (uint32_t i = 0; i < r_to.c.size() && i < v.c.size(); i++) {
			r_to.c[i] = make(PICK, m, v.c[i], r_to.c[i]);
		}
	}

	static int letter(char32_t c) {
		switch (c) {
			case 'x':
			case 'r':
			case 's':
				return 0;
			case 'y':
			case 'g':
			case 't':
				return 1;
			case 'z':
			case 'b':
			case 'p':
				return 2;
			default:
				return 3;
		}
	}

	Val element(const Val &a, const Val &index) {
		int count = a.size ? a.size : side(a.type) ? side(a.type) : a.c.size(), each_ = a.c.size() / MAX(count, 1);
		Val r;
		r.type = a.size ? a.type : side(a.type) ? many(SL::TYPE_FLOAT, side(a.type)) : base(a.type);
		int i = index.c[0];
		if (is(i)) {
			int k = CLAMP((int)n[i].bits, 0, count - 1);
			for (int j = 0; j < each_; j++) {
				r.c.push_back(a.c[k * each_ + j]);
			}
			return r;
		}
		for (int j = 0; j < each_; j++) {
			int v = a.c[j];
			for (int k = 1; k < count; k++) {
				v = make(PICK, make(IEQ, i, fixed(k)), a.c[k * each_ + j], v);
			}
			r.c.push_back(v);
		}
		return r;
	}
	void set_element(Val &a, const Val &index, const Val &v) {
		int count = a.size ? a.size : side(a.type) ? side(a.type) : a.c.size(), each_ = a.c.size() / MAX(count, 1);
		for (int k = 0; k < count; k++) {
			int m = make(IEQ, index.c[0], fixed(k));
			for (int j = 0; j < each_; j++) {
				a.c[k * each_ + j] = make(PICK, m, at(v, j), a.c[k * each_ + j]);
			}
		}
	}

	void assign(const SL::Node *p_to, const Val &v) {
		if (failed) {
			return;
		}
		switch (p_to->type) {
			case SL::Node::NODE_TYPE_VARIABLE:
				set(static_cast<const SL::VariableNode *>(p_to)->name, v);
				return;
			case SL::Node::NODE_TYPE_ARRAY: {
				const SL::ArrayNode *a = static_cast<const SL::ArrayNode *>(p_to);
				if (!a->index_expression) {
					set(a->name, v);
					return;
				}
				Val now = named(a->name);
				set_element(now, eval(a->index_expression), v);
				set(a->name, now);
				return;
			}
			case SL::Node::NODE_TYPE_MEMBER: {
				const SL::MemberNode *m = static_cast<const SL::MemberNode *>(p_to);
				if (m->basetype == SL::TYPE_STRUCT) {
					break;
				}
				Val now = eval(m->owner), part = v;
				String s = m->name;
				if (m->index_expression) {
					Val old = swizzle(now, s);
					set_element(old, eval(m->index_expression), v);
					part = old;
				}
				for (int i = 0; i < s.length(); i++) {
					now.c[letter(s[i])] = at(part, i);
				}
				assign(m->owner, now);
				return;
			}
			case SL::Node::NODE_TYPE_OPERATOR: {
				const SL::OperatorNode *o = static_cast<const SL::OperatorNode *>(p_to);
				if (o->op != SL::OP_INDEX) {
					break;
				}
				Val now = eval(o->arguments[0]);
				set_element(now, eval(o->arguments[1]), v);
				assign(o->arguments[0], now);
				return;
			}
			default:
				break;
		}
		fail("something unusual is set");
	}

	Val swizzle(const Val &a, const String &s) {
		Val r;
		r.type = many(base(a.type), s.length());
		for (int i = 0; i < s.length(); i++) {
			r.c.push_back(a.c[MIN(letter(s[i]), (int)a.c.size() - 1)]);
		}
		return r;
	}

	// -- expressions --
	Val eval(const SL::Node *p) {
		if (failed || !p) {
			return scalar(zero_);
		}
		switch (p->type) {
			case SL::Node::NODE_TYPE_VARIABLE:
				return named(static_cast<const SL::VariableNode *>(p)->name);
			case SL::Node::NODE_TYPE_CONSTANT: {
				const SL::ConstantNode *c = static_cast<const SL::ConstantNode *>(p);
				Val v;
				v.type = c->datatype;
				v.size = c->array_size;
				if (c->array_size > 0) {
					for (int i = 0; i < c->array_declarations[0].initializer.size(); i++) {
						for (int x : eval(c->array_declarations[0].initializer[i]).c) {
							v.c.push_back(x);
						}
					}
					return v;
				}
				for (int i = 0; i < c->values.size(); i++) {
					v.c.push_back(fixed(c->datatype <= SL::TYPE_BVEC4 ? (c->values[i].boolean ? ~0u : 0) : c->values[i].uint));
				}
				return v;
			}
			case SL::Node::NODE_TYPE_ARRAY: {
				const SL::ArrayNode *a = static_cast<const SL::ArrayNode *>(p);
				Val v = named(a->name);
				if (a->call_expression) {
					return val(SL::TYPE_INT, { fixed(v.size) });
				}
				return a->index_expression ? element(v, eval(a->index_expression)) : v;
			}
			case SL::Node::NODE_TYPE_ARRAY_CONSTRUCT: {
				const SL::ArrayConstructNode *a = static_cast<const SL::ArrayConstructNode *>(p);
				Val v;
				v.type = a->datatype;
				v.size = a->initializer.size();
				for (int i = 0; i < a->initializer.size(); i++) {
					for (int x : eval(a->initializer[i]).c) {
						v.c.push_back(x);
					}
				}
				return v;
			}
			case SL::Node::NODE_TYPE_MEMBER: {
				const SL::MemberNode *m = static_cast<const SL::MemberNode *>(p);
				if (m->basetype == SL::TYPE_STRUCT) {
					fail("a struct");
					return scalar(zero_);
				}
				Val v = swizzle(eval(m->owner), m->name);
				return m->index_expression ? element(v, eval(m->index_expression)) : v;
			}
			case SL::Node::NODE_TYPE_OPERATOR:
				return operation(static_cast<const SL::OperatorNode *>(p));
			case SL::Node::NODE_TYPE_BLOCK:
				run(static_cast<const SL::BlockNode *>(p));
				return scalar(zero_);
			default:
				fail("an unknown expression");
				return scalar(zero_);
		}
	}

	Val binary(SL::Operator op, const Val &a, const Val &b) {
		SL::DataType t = base(a.type);
		bool f = t == SL::TYPE_FLOAT, u = t == SL::TYPE_UINT;
		switch (op) {
			case SL::OP_ADD:
				return each(a, b, [&](int x, int y) { return make(f ? ADD : IADD, x, y); });
			case SL::OP_SUB:
				return each(a, b, [&](int x, int y) { return make(f ? SUB : ISUB, x, y); });
			case SL::OP_MUL:
				return f ? multiply(a, b) : each(a, b, [&](int x, int y) { return make(IMUL, x, y); });
			case SL::OP_DIV:
				return each(a, b, [&](int x, int y) { return make(f ? DIV : u ? UDIV : IDIV, x, y); });
			case SL::OP_MOD:
				return each(a, b, [&](int x, int y) { return make(u ? UMOD : IMOD, x, y); });
			case SL::OP_SHIFT_LEFT:
				return each(a, b, [&](int x, int y) { return make(SHL, x, y); });
			case SL::OP_SHIFT_RIGHT:
				return each(a, b, [&](int x, int y) { return make(u ? SHR : SAR, x, y); });
			case SL::OP_BIT_AND:
				return each(a, b, [&](int x, int y) { return make(AND, x, y); });
			case SL::OP_BIT_OR:
				return each(a, b, [&](int x, int y) { return make(OR, x, y); });
			case SL::OP_BIT_XOR:
				return each(a, b, [&](int x, int y) { return make(XOR, x, y); });
			default:
				fail("an unknown sign");
				return a;
		}
	}
	int less(int a, int b, SL::DataType t) { return make(t == SL::TYPE_FLOAT ? LT : t == SL::TYPE_UINT ? ULT : ILT, a, b); }
	int same(int a, int b, SL::DataType t) { return make(t == SL::TYPE_FLOAT ? EQ : IEQ, a, b); }
	int not_above(int a, int b, SL::DataType t) { return t == SL::TYPE_FLOAT ? make(LE, a, b) : inverse(less(b, a, t)); }

	Val operation(const SL::OperatorNode *o) {
		const Vector<SL::Node *> &g = o->arguments;
		switch (o->op) {
			case SL::OP_CALL:
				return calling(o);
			case SL::OP_CONSTRUCT:
				return construct(o);
			case SL::OP_INDEX:
				return element(eval(g[0]), eval(g[1]));
			case SL::OP_ASSIGN: {
				Val v = eval(g[1]);
				assign(g[0], v);
				code->own_alpha |= g[0]->type == SL::Node::NODE_TYPE_VARIABLE && ((const SL::VariableNode *)g[0])->name == StringName("ALPHA");
				return v;
			}
			case SL::OP_ASSIGN_ADD:
			case SL::OP_ASSIGN_SUB:
			case SL::OP_ASSIGN_MUL:
			case SL::OP_ASSIGN_DIV:
			case SL::OP_ASSIGN_MOD:
			case SL::OP_ASSIGN_SHIFT_LEFT:
			case SL::OP_ASSIGN_SHIFT_RIGHT:
			case SL::OP_ASSIGN_BIT_AND:
			case SL::OP_ASSIGN_BIT_OR:
			case SL::OP_ASSIGN_BIT_XOR: {
				static const SL::Operator plain[] = { SL::OP_ADD, SL::OP_SUB, SL::OP_MUL, SL::OP_DIV, SL::OP_MOD, SL::OP_SHIFT_LEFT, SL::OP_SHIFT_RIGHT, SL::OP_BIT_AND, SL::OP_BIT_OR, SL::OP_BIT_XOR };
				Val v = binary(plain[o->op - SL::OP_ASSIGN_ADD], eval(g[0]), eval(g[1]));
				assign(g[0], v);
				return v;
			}
			case SL::OP_INCREMENT:
			case SL::OP_DECREMENT:
			case SL::OP_POST_INCREMENT:
			case SL::OP_POST_DECREMENT: {
				Val was = eval(g[0]);
				bool f = base(was.type) == SL::TYPE_FLOAT;
				Val one = val(base(was.type), { f ? one_ : fixed(1) });
				Val v = binary(o->op == SL::OP_INCREMENT || o->op == SL::OP_POST_INCREMENT ? SL::OP_ADD : SL::OP_SUB, was, one);
				assign(g[0], v);
				return o->op == SL::OP_INCREMENT || o->op == SL::OP_DECREMENT ? v : was;
			}
			case SL::OP_NOT:
				return each(eval(g[0]), [&](int x) { return inverse(x); });
			case SL::OP_NEGATE: {
				Val a = eval(g[0]);
				bool f = base(a.type) == SL::TYPE_FLOAT;
				return each(a, [&](int x) { return f ? negative(x) : make(ISUB, zero_, x); });
			}
			case SL::OP_BIT_INVERT:
				return each(eval(g[0]), [&](int x) { return inverse(x); });
			case SL::OP_AND:
			case SL::OP_OR: {
				Val a = eval(g[0]);
				if (is(a.c[0]) && (n[a.c[0]].bits != 0) == (o->op == SL::OP_OR)) {
					return a;
				}
				return truth(make(o->op == SL::OP_AND ? AND : OR, a.c[0], eval(g[1]).c[0]));
			}
			case SL::OP_EQUAL:
			case SL::OP_NOT_EQUAL: {
				Val a = eval(g[0]), b = eval(g[1]);
				int all = yes;
				for (uint32_t i = 0; i < a.c.size(); i++) {
					all = make(AND, all, same(a.c[i], at(b, i), base(a.type)));
				}
				return truth(o->op == SL::OP_EQUAL ? all : inverse(all));
			}
			case SL::OP_LESS:
			case SL::OP_LESS_EQUAL:
			case SL::OP_GREATER:
			case SL::OP_GREATER_EQUAL: {
				Val a = eval(g[0]), b = eval(g[1]);
				bool turn = o->op == SL::OP_GREATER || o->op == SL::OP_GREATER_EQUAL;
				int x = turn ? b.c[0] : a.c[0], y = turn ? a.c[0] : b.c[0];
				return truth(o->op == SL::OP_LESS || o->op == SL::OP_GREATER ? less(x, y, base(a.type)) : not_above(x, y, base(a.type)));
			}
			case SL::OP_SELECT_IF: {
				Val m = eval(g[0]);
				if (is(m.c[0])) {
					return eval(n[m.c[0]].bits ? g[1] : g[2]);
				}
				return each(eval(g[1]), eval(g[2]), [&](int x, int y) { return make(PICK, m.c[0], x, y); });
			}
			case SL::OP_EMPTY:
				return scalar(zero_);
			default:
				return binary(o->op, eval(g[0]), eval(g[1]));
		}
	}

	Val construct(const SL::OperatorNode *o) {
		SL::DataType t = o->get_datatype(), b = base(t);
		int k = wide(t), s = side(t);
		LocalVector<int> all;
		Val first;
		for (int i = 1; i < o->arguments.size(); i++) {
			Val v = eval(o->arguments[i]);
			for (int x : v.c) {
				all.push_back(to(x, base(v.type), b));
			}
			if (i == 1) {
				first = v;
			}
		}
		Val r;
		r.type = t;
		if (o->arguments.size() == 2 && s) {
			int from = side(first.type);
			for (int i = 0; i < k; i++) {
				int col = i / s, row = i % s;
				r.c.push_back(from ? (col < from && row < from ? all[col * from + row] : col == row ? one_ : zero_) : col == row ? all[0] : zero_);
			}
			return r;
		}
		if (all.is_empty()) {
			return empty(t, 0);
		}
		for (int i = 0; i < k; i++) {
			r.c.push_back(all[all.size() == 1 ? 0 : MIN(i, (int)all.size() - 1)]);
		}
		return r;
	}

	Val calling(const SL::OperatorNode *o) {
		const SL::VariableNode *called = static_cast<const SL::VariableNode *>(o->arguments[0]);
		StringName name = called->name;
		const SL::ShaderNode::Function *f = tree->functions.getptr(name);
		LocalVector<Val> g;
		for (int i = 1; i < o->arguments.size(); i++) {
			g.push_back(eval(o->arguments[i]));
		}
		if (failed) {
			return scalar(zero_);
		}
		if (!f || !f->function || !f->function->body) {
			return function(called->rname == StringName() ? name : called->rname, g, o);
		}
		if (++depth > 40) {
			fail("too deep");
			return scalar(zero_);
		}
		const SL::FunctionNode *body = f->function;
		uint32_t was_frame = frame, was_vars = vars.size();
		int was_live = live, was_outer = outer;
		Frame *was_call = call, here;
		Loop *was_loop = loop;
		outer = make(AND, outer, live);
		live = yes;
		here.out = empty(body->return_type, body->return_array_size);
		here.dead = no;
		LocalVector<Slot> own;
		for (int i = 0; i < body->arguments.size(); i++) {
			own.push_back({ body->arguments[i].name, g[i], live });
		}
		frame = vars.size();
		for (const Slot &s : own) {
			vars.push_back(s);
		}
		call = &here;
		loop = nullptr;
		run(body->body);
		LocalVector<Val> back;
		for (int i = 0; i < body->arguments.size(); i++) {
			back.push_back(vars[frame + i].v);
		}
		vars.resize_initialized(was_vars);
		frame = was_frame;
		live = was_live;
		outer = was_outer;
		call = was_call;
		loop = was_loop;
		depth--;
		for (int i = 0; i < body->arguments.size(); i++) {
			if (body->arguments[i].qualifier != SL::ARGUMENT_QUALIFIER_IN) {
				assign(o->arguments[i + 1], back[i]);
			}
		}
		return here.out;
	}

	int sign_of(int a) { return make(PICK, make(LT, zero_, a), one_, make(PICK, make(LT, a, zero_), num(-1), zero_)); }
	int smooth(int lo, int hi, int x) {
		int t = clamp(make(DIV, minus(x, lo), minus(hi, lo)), zero_, one_);
		return times(times(t, t), minus(num(3), times(num(2), t)));
	}

	Val function(const String &f, LocalVector<Val> &g, const SL::OperatorNode *o) {
		SL::DataType t = g.is_empty() ? SL::TYPE_FLOAT : base(g[0].type);
		bool real = t == SL::TYPE_FLOAT;
#define ONE(OP) return each(g[0], [&](int x) { return OP; })
#define TWO(OP) return each(g[0], g[1], [&](int x, int y) { return OP; })
#define THREE(OP) return each(g[0], g[1], g[2], [&](int x, int y, int z) { return OP; })
		if (f == "abs") {
			ONE(real ? make(ABS, x) : make(PICK, make(ILT, x, zero_), make(ISUB, zero_, x), x));
		} else if (f == "sign") {
			ONE(real ? sign_of(x) : make(PICK, make(ILT, zero_, x), fixed(1), make(PICK, make(ILT, x, zero_), fixed(-1), zero_)));
		} else if (f == "floor") {
			ONE(make(FLOOR, x));
		} else if (f == "ceil") {
			ONE(make(CEIL, x));
		} else if (f == "round" || f == "roundEven") {
			ONE(make(ROUND, x));
		} else if (f == "trunc") {
			ONE(make(TRUNC, x));
		} else if (f == "fract") {
			ONE(fract(x));
		} else if (f == "min" || f == "max") {
			bool less_ = f == "min";
			TWO(real ? make(less_ ? LEAST : MOST, x, y) : make(PICK, less(x, y, t), less_ ? x : y, less_ ? y : x));
		} else if (f == "clamp") {
			THREE(real ? clamp(x, y, z) : make(PICK, less(x, y, t), y, make(PICK, less(z, x, t), z, x)));
		} else if (f == "mix") {
			if (base(g[2].type) == SL::TYPE_BOOL) {
				THREE(make(PICK, z, y, x));
			}
			THREE(mix(x, y, z));
		} else if (f == "step") {
			TWO(make(AND, make(LE, x, y), one_));
		} else if (f == "smoothstep") {
			THREE(smooth(x, y, z));
		} else if (f == "mod") {
			TWO(minus(x, times(y, make(FLOOR, make(DIV, x, y)))));
		} else if (f == "pow") {
			TWO(make(POW, x, y));
		} else if (f == "sqrt") {
			ONE(make(SQRT, x));
		} else if (f == "inversesqrt") {
			ONE(make(RSQRT, x));
		} else if (f == "exp") {
			ONE(make(EXP2, times(x, num(1.44269504f))));
		} else if (f == "exp2") {
			ONE(make(EXP2, x));
		} else if (f == "log") {
			ONE(times(make(LOG2, x), num(0.69314718f)));
		} else if (f == "log2") {
			ONE(make(LOG2, x));
		} else if (f == "sin") {
			ONE(make(SIN, x));
		} else if (f == "cos") {
			ONE(make(COS, x));
		} else if (f == "tan") {
			ONE(make(DIV, make(SIN, x), make(COS, x)));
		} else if (f == "asin") {
			ONE(make(ATAN2, x, make(SQRT, minus(one_, times(x, x)))));
		} else if (f == "acos") {
			ONE(make(ATAN2, make(SQRT, minus(one_, times(x, x))), x));
		} else if (f == "atan") {
			if (g.size() == 2) {
				TWO(make(ATAN2, x, y));
			}
			ONE(make(ATAN2, x, one_));
		} else if (f == "sinh" || f == "cosh" || f == "tanh") {
			ONE(([&]() {
				int p = make(EXP2, times(x, num(1.44269504f))), q = make(DIV, one_, p);
				int s = times(minus(p, q), num(0.5f)), c = times(plus(p, q), num(0.5f));
				return f == "sinh" ? s : f == "cosh" ? c : make(DIV, s, c);
			})());
		} else if (f == "radians") {
			ONE(times(x, num(0.0174532925f)));
		} else if (f == "degrees") {
			ONE(times(x, num(57.2957795f)));
		} else if (f == "length") {
			return scalar(make(SQRT, dot(g[0], g[0])));
		} else if (f == "distance") {
			Val d = each(g[0], g[1], [&](int x, int y) { return minus(x, y); });
			return scalar(make(SQRT, dot(d, d)));
		} else if (f == "dot") {
			return scalar(dot(g[0], g[1]));
		} else if (f == "cross") {
			return cross(g[0], g[1]);
		} else if (f == "normalize") {
			return unit(g[0]);
		} else if (f == "reflect") {
			int d = times(num(2), dot(g[1], g[0]));
			TWO(minus(x, times(d, y)));
		} else if (f == "refract") {
			int d = dot(g[1], g[0]), e = g[2].c[0], k = minus(one_, times(times(e, e), minus(one_, times(d, d))));
			int part = plus(times(e, d), make(SQRT, k)), m = make(LE, zero_, k);
			TWO(make(PICK, m, minus(times(e, x), times(part, y)), zero_));
		} else if (f == "faceforward") {
			int m = make(LT, dot(g[2], g[1]), zero_);
			ONE(make(PICK, m, x, negative(x)));
		} else if (f == "fma") {
			THREE(plus(times(x, y), z));
		} else if (f == "lessThan" || f == "greaterThan" || f == "lessThanEqual" || f == "greaterThanEqual" || f == "equal" || f == "notEqual") {
			Val r = each(g[0], g[1], [&](int x, int y) {
				return f == "lessThan" ? less(x, y, t) : f == "greaterThan" ? less(y, x, t) : f == "lessThanEqual" ? not_above(x, y, t) : f == "greaterThanEqual" ? not_above(y, x, t) : f == "equal" ? same(x, y, t) : inverse(same(x, y, t));
			});
			r.type = many(SL::TYPE_BOOL, r.c.size());
			return r;
		} else if (f == "any" || f == "all") {
			int m = f == "any" ? no : yes;
			for (int x : g[0].c) {
				m = make(f == "any" ? OR : AND, m, x);
			}
			return truth(m);
		} else if (f == "not") {
			ONE(inverse(x));
		} else if (f == "isnan" || f == "isinf") {
			Val r = each(g[0], [&](int) { return no; });
			r.type = many(SL::TYPE_BOOL, r.c.size());
			return r;
		} else if (f == "floatBitsToUint" || f == "floatBitsToInt" || f == "uintBitsToFloat" || f == "intBitsToFloat") {
			Val r = g[0];
			r.type = o->get_datatype();
			return r;
		} else if (f == "dFdx" || f == "dFdy" || f == "dFdxCoarse" || f == "dFdyCoarse" || f == "dFdxFine" || f == "dFdyFine") {
			int axis = f.begins_with("dFdy");
			ONE(slope(x, axis));
		} else if (f == "fwidth" || f == "fwidthCoarse" || f == "fwidthFine") {
			ONE(plus(make(ABS, slope(x, 0)), make(ABS, slope(x, 1))));
		} else if (f == "transpose") {
			Val r = g[0];
			int s = side(r.type);
			for (int i = 0; i < s * s; i++) {
				r.c[i] = g[0].c[i % s * s + i / s];
			}
			return r;
		} else if (f == "inverse") {
			return inverse_of(g[0]);
		} else if (f == "determinant") {
			int s = side(g[0].type);
			if (s == 3) {
				return scalar(dot(vec(&g[0].c[0], 3), cross(vec(&g[0].c[3], 3), vec(&g[0].c[6], 3))));
			}
		} else if (f == "matrixCompMult") {
			TWO(times(x, y));
		} else if (f == "outerProduct") {
			Val r = empty(o->get_datatype(), 0);
			int s = g[0].c.size();
			for (uint32_t i = 0; i < r.c.size(); i++) {
				r.c[i] = times(g[0].c[i % s], g[1].c[i / s]);
			}
			return r;
		} else if (f == "textureSize") {
			return val(SL::TYPE_IVEC2, { make(FTOI, size_of(g[0].c[0]).c[0]), make(FTOI, size_of(g[0].c[0]).c[1]) });
		} else if (f == "textureQueryLod") {
			int l = level_of(g[0].c[0], g[1].c[0], g[1].c[1]);
			return val(SL::TYPE_VEC2, { make(MOST, l, zero_), l });
		} else if (f == "texture" && g[1].c.size() == 2) {
			int l = level_of(g[0].c[0], g[1].c[0], g[1].c[1]);
			return picture(g[0].c[0], g[1].c[0], g[1].c[1], g.size() > 2 ? plus(l, g[2].c[0]) : l);
		} else if (f == "textureLod" && g[1].c.size() == 2) {
			return picture(g[0].c[0], g[1].c[0], g[1].c[1], g[2].c[0]);
		} else if (f == "textureGrad" && g[1].c.size() == 2) {
			return picture(g[0].c[0], g[1].c[0], g[1].c[1], level_of(g[0].c[0], g[1].c[0], g[1].c[1]));
		} else if (f == "texelFetch" && g[1].c.size() == 2) {
			Val s = size_of(g[0].c[0]);
			int l = make(ITOF, g[2].c[0]), q = make(EXP2, l);
			return picture(g[0].c[0], make(DIV, times(plus(make(ITOF, g[1].c[0]), num(0.5f)), q), s.c[0]), make(DIV, times(plus(make(ITOF, g[1].c[1]), num(0.5f)), q), s.c[1]), l);
		} else if (f.begins_with("texture")) {
			return val(SL::TYPE_VEC4, { one_, one_, one_, one_ });
		}
#undef ONE
#undef TWO
#undef THREE
		fail("an unknown function");
		return scalar(zero_);
	}

	// -- statements --
	void run(const SL::BlockNode *p_block) {
		uint32_t was = vars.size();
		for (const SL::Node *s : p_block->statements) {
			if (failed || live == no) {
				break;
			}
			statement(s);
		}
		if (p_block->block_type != SL::BlockNode::BLOCK_TYPE_FOR_INIT && p_block->block_type != SL::BlockNode::BLOCK_TYPE_FOR_CONDITION && p_block->block_type != SL::BlockNode::BLOCK_TYPE_FOR_EXPRESSION) {
			vars.resize_initialized(was);
		}
	}
	int alive(int p_was) { // who goes on after a piece in which some may have left
		int r = p_was;
		if (call) {
			r = make(AND, r, inverse(call->dead));
		}
		if (loop) {
			r = make(AND, r, inverse(make(OR, loop->broken, loop->skipped)));
		}
		return r;
	}

	void statement(const SL::Node *s) {
		if (s->type == SL::Node::NODE_TYPE_VARIABLE_DECLARATION) {
			const SL::VariableDeclarationNode *d = static_cast<const SL::VariableDeclarationNode *>(s);
			for (const SL::VariableDeclarationNode::Declaration &e : d->declarations) {
				if (d->datatype == SL::TYPE_STRUCT) {
					fail("a struct");
					return;
				}
				Val v = empty(d->datatype, e.size);
				if (e.initializer.size() == 1 && (e.size == 0 || e.single_expression)) {
					v = eval(e.initializer[0]);
					v.size = e.size;
				} else if (e.initializer.size()) {
					v.c.clear();
					for (int i = 0; i < e.initializer.size(); i++) {
						for (int x : eval(e.initializer[i]).c) {
							v.c.push_back(x);
						}
					}
				}
				v.type = d->datatype;
				vars.push_back({ e.name, v, live });
			}
			return;
		}
		if (s->type == SL::Node::NODE_TYPE_BLOCK) {
			run(static_cast<const SL::BlockNode *>(s));
			return;
		}
		if (s->type != SL::Node::NODE_TYPE_CONTROL_FLOW) {
			eval(s);
			return;
		}
		const SL::ControlFlowNode *c = static_cast<const SL::ControlFlowNode *>(s);
		int was = live;
		switch (c->flow_op) {
			case SL::FLOW_OP_IF: {
				int m = eval(c->expressions[0]).c[0];
				live = make(AND, was, m);
				if (live != no) {
					run(c->blocks[0]);
				}
				if (c->blocks.size() > 1) {
					live = make(AND, was, inverse(m));
					if (live != no) {
						run(c->blocks[1]);
					}
				}
				live = alive(was);
			} break;
			case SL::FLOW_OP_RETURN: {
				if (!call) { // out of the shader itself
					break;
				}
				if (c->expressions.size()) {
					Val v = eval(c->expressions[0]);
					if (call->dead == no) {
						call->out = v;
					} else {
						blend(call->out, v, live);
					}
				}
				call->dead = make(OR, call->dead, live);
				live = no;
			} break;
			case SL::FLOW_OP_DISCARD:
				thrown = make(OR, thrown, make(AND, outer, live));
				live = no;
				break;
			case SL::FLOW_OP_BREAK:
				if (loop) {
					loop->broken = make(OR, loop->broken, live);
				}
				live = no;
				break;
			case SL::FLOW_OP_CONTINUE:
				if (loop) {
					loop->skipped = make(OR, loop->skipped, live);
				}
				live = no;
				break;
			case SL::FLOW_OP_FOR:
			case SL::FLOW_OP_WHILE:
			case SL::FLOW_OP_DO: {
				uint32_t was_vars = vars.size();
				Loop *was_loop = loop, here = { no, no };
				if (c->flow_op == SL::FLOW_OP_FOR) {
					run(c->blocks[0]);
				}
				loop = &here;
				for (int i = 0; !failed; i++) {
					int on = yes;
					if (c->flow_op == SL::FLOW_OP_FOR && c->blocks[1]->statements.size()) {
						on = eval(c->blocks[1]->statements.front()->get()).c[0];
					} else if (c->flow_op == SL::FLOW_OP_WHILE || (c->flow_op == SL::FLOW_OP_DO && i > 0)) {
						on = eval(c->expressions[0]).c[0];
					}
					if (i == 0) {
						count_by(on);
					}
					if (i > 256 || again) {
						fail("an endless loop");
					}
					live = make(AND, live, on);
					if (live == no) {
						break;
					}
					int start = live;
					here.skipped = no;
					run(c->flow_op == SL::FLOW_OP_FOR ? c->blocks[3] : c->blocks[0]);
					here.skipped = no;
					live = alive(start);
					if (live == no) {
						break;
					}
					if (c->flow_op == SL::FLOW_OP_FOR) {
						for (uint32_t k = was_vars; k < vars.size(); k++) { // who has left the loop never asks for its numbers again
							vars[k].live = live;
						}
						run(c->blocks[2]);
					}
				}
				loop = was_loop;
				live = alive(was);
				vars.resize_initialized(was_vars);
			} break;
			case SL::FLOW_OP_SWITCH: {
				Val v = eval(c->expressions[0]);
				Loop *was_loop = loop, here = { no, no };
				loop = &here;
				int on = no, any = no;
				for (const SL::Node *e : c->blocks[0]->statements) {
					if (e->type != SL::Node::NODE_TYPE_CONTROL_FLOW) {
						continue;
					}
					const SL::ControlFlowNode *q = static_cast<const SL::ControlFlowNode *>(e);
					if (q->flow_op == SL::FLOW_OP_CASE) {
						int m = make(IEQ, v.c[0], eval(q->expressions[0]).c[0]);
						on = make(OR, on, m);
						any = make(OR, any, m);
					} else {
						on = make(OR, on, inverse(any));
					}
					live = alive(make(AND, was, on));
					if (live != no) {
						run(q->blocks[0]);
					}
				}
				if (was_loop) {
					was_loop->skipped = make(OR, was_loop->skipped, here.skipped);
				}
				loop = was_loop;
				live = alive(was);
			} break;
			default:
				fail("an unknown statement");
		}
	}

	bool run(const char *p_function) {
		const SL::ShaderNode::Function *f = tree->functions.getptr(p_function);
		if (!f || !f->function || !f->function->body) {
			return false;
		}
		Frame here;
		here.dead = no;
		call = &here;
		live = outer = yes;
		frame = vars.size();
		run(f->function->body);
		vars.resize_initialized(frame);
		call = nullptr;
		return true;
	}

	// -- from the corners to the dots --
	bool level(int a) const { return n[a].rate <= SAME; }
	int link(int a, bool p_flat = false) { return level(a) ? a : find({ LINK, 0, a, p_flat, -1, 0, DOT }); }
	Val link(const Val &v, bool p_flat = false) {
		Val r = v;
		for (int &x : r.c) {
			x = link(x, p_flat);
		}
		return r;
	}

	void spatial() {
		bool in_world = has_mode("world_vertex_coords"), as_is = has_mode("skip_vertex_transform");
		Val place = val(SL::TYPE_VEC3, { input(IN_PLACE), input(IN_PLACE + 1), input(IN_PLACE + 2) }), normal = val(SL::TYPE_VEC3, { input(IN_NORMAL), input(IN_NORMAL + 1), input(IN_NORMAL + 2) });
		Val model = matrix(G_MODEL, 4, true), modelview = matrix(G_MODELVIEW, 4, true), modelview_normal = matrix(G_MODELVIEW_NORMAL, 3, false), unset = val(SL::TYPE_VEC4, { given(0x7000), given(0x7001), given(0x7002), given(0x7003) });
		if (in_world) {
			place = xyz(multiply(model, point(place)));
			normal = multiply(matrix(G_MODEL_NORMAL, 3, false), normal);
		}
		world["VERTEX"] = place;
		world["NORMAL"] = normal;
		world["TANGENT"] = val(SL::TYPE_VEC3, { one_, zero_, zero_ });
		world["BINORMAL"] = val(SL::TYPE_VEC3, { zero_, one_, zero_ });
		world["UV"] = val(SL::TYPE_VEC2, { input(IN_UV), input(IN_UV + 1) });
		world["UV2"] = val(SL::TYPE_VEC2, { input(IN_UV2), input(IN_UV2 + 1) });
		world["COLOR"] = val(SL::TYPE_VEC4, { input(IN_COLOR), input(IN_COLOR + 1), input(IN_COLOR + 2), input(IN_COLOR + 3) });
		world["CUSTOM0"] = val(SL::TYPE_VEC4, { input(IN_CUSTOM), input(IN_CUSTOM + 1), input(IN_CUSTOM + 2), input(IN_CUSTOM + 3) });
		world["VERTEX_ID"] = val(SL::TYPE_INT, { make(FTOI, input(IN_NUMBER)) });
		world["MODELVIEW_MATRIX"] = modelview;
		world["MODELVIEW_NORMAL_MATRIX"] = modelview_normal;
		world["POSITION"] = unset;
		for (const KeyValue<StringName, SL::ShaderNode::Varying> &v : tree->varyings) {
			world[v.key] = empty(v.value.type, v.value.array_size);
		}
		stage = CORNER;
		run("vertex");
		Val at = world["VERTEX"], on = world["POSITION"], now = world["MODELVIEW_MATRIX"];
		bool changed = false, set_ = false;
		for (int i = 0; i < 3; i++) {
			changed |= at.c[i] != place.c[i];
		}
		for (int i = 0; i < 16; i++) {
			changed |= now.c[i] != modelview.c[i];
		}
		for (int i = 0; i < 4; i++) {
			set_ |= on.c[i] != unset.c[i];
		}
		Val seen = as_is ? point(at) : in_world ? multiply(matrix(G_VIEW, 4, true), point(at)) : multiply(now, point(at));
		if (as_is) { // the shader has turned it itself
			modelview_normal = val(SL::TYPE_MAT3, { one_, zero_, zero_, zero_, one_, zero_, zero_, zero_, one_ });
		}
		code->moves = changed || set_ || as_is;
		code->on_screen = set_;
		root(OUT_PLACE, set_ ? on : seen, 4);
		Val n_ = as_is ? world["NORMAL"] : in_world ? multiply(mat3(matrix(G_VIEW, 4, true)), world["NORMAL"]) : multiply(world["MODELVIEW_NORMAL_MATRIX"], world["NORMAL"]);
		// over to the dots
		for (const char *k : { "UV", "UV2", "COLOR" }) {
			world[k] = link(world[k]);
		}
		for (const KeyValue<StringName, SL::ShaderNode::Varying> &v : tree->varyings) {
			world[v.key] = link(world[v.key], v.value.interpolation == SL::INTERPOLATION_FLAT);
		}
		stage = DOT;
		n_ = unit(link(unit(n_)));
		int back = make(LT, zero_, input(IN_FRONT));
		if (has_mode("cull_disabled")) {
			n_ = each(n_, [&](int x) { return make(PICK, back, negative(x), x); });
		}
		int w = input(IN_W);
		Val eye = val(SL::TYPE_VEC3, { times(plus(times(input(IN_X), given(G_RAY)), given(G_RAY + 1)), w), times(plus(times(input(IN_Y), given(G_RAY + 2)), given(G_RAY + 3)), w), negative(w) });
		Val uv = val(SL::TYPE_VEC2, { times(input(IN_X), given(G_DOT)), times(input(IN_Y), given(G_DOT + 1)) });
		world["VERTEX"] = eye;
		world["NORMAL"] = n_;
		world["VIEW"] = unit(each(eye, [&](int x) { return negative(x); }));
		world["FRONT_FACING"] = truth(inverse(back));
		world["SCREEN_UV"] = uv;
		world["FRAGCOORD"] = val(SL::TYPE_VEC4, { times(uv.c[0], given(G_SCREEN)), times(uv.c[1], given(G_SCREEN + 1)), plus(make(DIV, given(G_PROJECTION + 14), w), negative(given(G_PROJECTION + 10))), make(DIV, one_, w) });
		world["TANGENT"] = link(world["TANGENT"]);
		world["BINORMAL"] = link(world["BINORMAL"]);
		world["ALBEDO"] = val(SL::TYPE_VEC3, { one_, one_, one_ });
		world["ALPHA"] = world["ROUGHNESS"] = world["AO"] = world["PREMUL_ALPHA_FACTOR"] = scalar(one_);
		world["METALLIC"] = world["AO_LIGHT_AFFECT"] = scalar(zero_);
		world["SPECULAR"] = scalar(num(0.5f));
		world["EMISSION"] = world["BACKLIGHT"] = empty(SL::TYPE_VEC3, 0);
		int none = given(0x7004);
		world["ALPHA_SCISSOR_THRESHOLD"] = world["ALPHA_HASH_SCALE"] = scalar(none);
		thrown = no;
		run("fragment");
		int alpha = world["ALPHA"].c[0], edge = world["ALPHA_SCISSOR_THRESHOLD"].c[0], there = inverse(thrown);
		if (edge != none || world["ALPHA_HASH_SCALE"].c[0] != none) {
			there = make(AND, there, make(LE, edge != none ? edge : num(0.5f), alpha));
			alpha = one_;
		}
		code->cuts = there != yes;
		code->has_alpha = alpha != one_;
		auto covering = [&](int x) { return times(x, world["PREMUL_ALPHA_FACTOR"].c[0]); };
		root(OUT_ALBEDO, each(world["ALBEDO"], covering), 3);
		root(OUT_ALPHA, scalar(alpha), 1);
		root(OUT_METALLIC, world["METALLIC"], 1);
		root(OUT_ROUGHNESS, world["ROUGHNESS"], 1);
		root(OUT_SPECULAR, world["SPECULAR"], 1);
		root(OUT_EMISSION, each(world["EMISSION"], covering), 3);
		root(OUT_NORMAL, world["NORMAL"], 3);
		root(OUT_SHADE, world["AO"], 1);
		root(OUT_SHADE_LIGHT, world["AO_LIGHT_AFFECT"], 1);
		root(OUT_THERE, scalar(there), 1);
		root(OUT_BACK, world["BACKLIGHT"], 3);
		if (tree->functions.has("light") && !has_mode("unshaded")) {
			int power = input(IN_LIGHT_POWER);
			world["LIGHT"] = val(SL::TYPE_VEC3, { input(IN_LIGHT), input(IN_LIGHT + 1), input(IN_LIGHT + 2) });
			world["ATTENUATION"] = scalar(power);
			world["LIGHT_COLOR"] = val(SL::TYPE_VEC3, { given(G_LIGHT), given(G_LIGHT + 1), given(G_LIGHT + 2) });
			world["LIGHT_IS_DIRECTIONAL"] = truth(given(G_LIGHT + 3));
			world["DIFFUSE_LIGHT"] = world["SPECULAR_LIGHT"] = empty(SL::TYPE_VEC3, 0);
			world["SPECULAR_AMOUNT"] = scalar(one_);
			code->own_light = run("light");
			root(OUT_DIFFUSE, world["DIFFUSE_LIGHT"], 3);
			root(OUT_SHINE, world["SPECULAR_LIGHT"], 3);
		}
	}
	Val point(const Val &v) { return val(SL::TYPE_VEC4, { v.c[0], v.c[1], v.c[2], one_ }); }
	Val xyz(const Val &v) { return val(SL::TYPE_VEC3, { v.c[0], v.c[1], v.c[2] }); }
	Val mat3(const Val &m) { return val(SL::TYPE_MAT3, { m.c[0], m.c[1], m.c[2], m.c[4], m.c[5], m.c[6], m.c[8], m.c[9], m.c[10] }); }

	void sky() {
		stage = DOT;
		Val way = val(SL::TYPE_VEC3, { input(IN_LIGHT), input(IN_LIGHT + 1), input(IN_LIGHT + 2) });
		world["EYEDIR"] = way;
		world["POSITION"] = val(SL::TYPE_VEC3, { given(G_INV_VIEW + 12), given(G_INV_VIEW + 13), given(G_INV_VIEW + 14) });
		world["SCREEN_UV"] = val(SL::TYPE_VEC2, { times(input(IN_X), given(G_DOT)), times(input(IN_Y), given(G_DOT + 1)) });
		world["FRAGCOORD"] = val(SL::TYPE_VEC4, { input(IN_X), input(IN_Y), one_, one_ });
		int turn = plus(times(make(ATAN2, way.c[0], negative(way.c[2])), num(0.15915494f)), num(0.5f));
		world["SKY_COORDS"] = val(SL::TYPE_VEC2, { turn, times(make(ATAN2, make(SQRT, minus(one_, times(way.c[1], way.c[1]))), way.c[1]), num(0.31830989f)) });
		world["LIGHT0_ENABLED"] = truth(given(G_SKY));
		world["LIGHT0_DIRECTION"] = val(SL::TYPE_VEC3, { given(G_SKY + 1), given(G_SKY + 2), given(G_SKY + 3) });
		world["LIGHT0_COLOR"] = val(SL::TYPE_VEC3, { given(G_SKY + 4), given(G_SKY + 5), given(G_SKY + 6) });
		world["LIGHT0_ENERGY"] = scalar(given(G_SKY + 7));
		world["LIGHT0_SIZE"] = scalar(given(G_SKY + 8));
		world["AT_CUBEMAP_PASS"] = truth(light ? yes : no);
		thrown = no;
		auto pass = [&](const char *p_mode, const char *p_at, const char *p_seen) { // a smaller picture of the sky that is made first
			if (tree->render_modes.has(StringName(p_mode))) {
				world[p_at] = truth(yes);
				world["COLOR"] = empty(SL::TYPE_VEC3, 0);
				world["ALPHA"] = scalar(one_);
				run("sky");
				const Val &c = world["COLOR"];
				world[p_seen] = val(SL::TYPE_VEC4, { c.c[0], c.c[1], c.c[2], world["ALPHA"].c[0] });
			}
			world[p_at] = truth(no);
		};
		world["AT_HALF_RES_PASS"] = truth(no);
		pass("use_quarter_res_pass", "AT_QUARTER_RES_PASS", "QUARTER_RES_COLOR");
		pass("use_half_res_pass", "AT_HALF_RES_PASS", "HALF_RES_COLOR");
		world["COLOR"] = empty(SL::TYPE_VEC3, 0);
		world["ALPHA"] = scalar(one_);
		run("sky");
		root(OUT_ALBEDO, world["COLOR"], 3);
	}

	void canvas() {
		stage = CORNER;
		world["VERTEX"] = val(SL::TYPE_VEC2, { input(IN_PLACE), input(IN_PLACE + 1) });
		world["UV"] = val(SL::TYPE_VEC2, { input(IN_UV), input(IN_UV + 1) });
		world["COLOR"] = val(SL::TYPE_VEC4, { input(IN_COLOR), input(IN_COLOR + 1), input(IN_COLOR + 2), input(IN_COLOR + 3) });
		Val one = val(SL::TYPE_MAT4, { one_, zero_, zero_, zero_, zero_, one_, zero_, zero_, zero_, zero_, one_, zero_, zero_, zero_, zero_, one_ });
		world["MODEL_MATRIX"] = world["CANVAS_MATRIX"] = world["SCREEN_MATRIX"] = one;
		for (const KeyValue<StringName, SL::ShaderNode::Varying> &v : tree->varyings) {
			world[v.key] = empty(v.value.type, v.value.array_size);
		}
		run("vertex");
		root(OUT_PLACE, world["VERTEX"], 2);
		for (const char *k : { "UV", "COLOR", "VERTEX" }) {
			world[k] = link(world[k]);
		}
		for (const KeyValue<StringName, SL::ShaderNode::Varying> &v : tree->varyings) {
			world[v.key] = link(world[v.key], v.value.interpolation == SL::INTERPOLATION_FLAT);
		}
		stage = DOT;
		Val uv = world["UV"];
		int s = sampler("TEXTURE");
		Val c = picture(s, uv.c[0], uv.c[1], zero_);
		world["COLOR"] = each(world["COLOR"], c, [&](int x, int y) { return times(x, y); });
		Val on = val(SL::TYPE_VEC2, { times(input(IN_X), given(G_DOT)), times(input(IN_Y), given(G_DOT + 1)) });
		world["SCREEN_UV"] = on;
		world["FRAGCOORD"] = val(SL::TYPE_VEC4, { times(on.c[0], given(G_SCREEN)), times(on.c[1], given(G_SCREEN + 1)), zero_, one_ });
		thrown = no;
		run("fragment");
		c = world["COLOR"];
		root(OUT_ALBEDO, c, 3);
		root(OUT_ALPHA, scalar(make(PICK, thrown, zero_, c.c[3])), 1);
	}

	bool has_mode(const char *p_mode) const { return tree->render_modes.has(StringName(p_mode)); }

	int roots[OUT_MANY];
	void root(int p_out, const Val &v, int k) {
		for (int i = 0; i < k; i++) {
			roots[p_out + i] = v.c[i];
		}
	}

	// -- into steps --
	LocalVector<int> used, home; // how often a number is used; where it lives
	LocalVector<uint8_t> job; // bit k: needed by list k
	void need(int a, int p_list) {
		LocalVector<int> todo;
		todo.push_back(a);
		while (todo.size()) {
			int x = todo[todo.size() - 1];
			todo.resize(todo.size() - 1);
			if (x < 0) {
				continue;
			}
			const Node &k = n[x];
			int where = k.rate <= SAME ? 0 : k.rate == CORNER ? (p_list == 1 ? 1 : 2) : p_list == 4 ? 4 : 3;
			if (where == 4 && (job[x] & 8)) {
				continue; // the dot has it already
			}
			if (job[x] & (1 << where)) {
				continue;
			}
			job[x] |= 1 << where;
			if (k.op == LINK || k.op == ACROSS || k.op == DOWN) {
				bool seen = false;
				for (int l : links) {
					seen |= l == k.a;
				}
				if (!seen) {
					links.push_back(k.a);
					flat.push_back(k.op == LINK && k.b == 1);
				}
				todo.push_back(k.a);
				continue;
			}
			if (k.op == LOOK || k.op == PART || k.op < LOOK) {
				todo.push_back(k.a);
				todo.push_back(k.b);
				todo.push_back(k.c);
			}
		}
	}
	LocalVector<int> links;
	LocalVector<uint8_t> flat;

	SoftOperand operand(int a, uint32_t p_same) {
		if (a < 0) {
			return { 0, 0 };
		}
		if (n[a].rate <= SAME) {
			return { (uint32_t)home[a] * 16, 0 };
		}
		return { p_same * 16 + (uint32_t)home[a] * SOFT_BATCH, ~0u };
	}

	int curve(int x, std::initializer_list<float> p_c) { // of the highest power first
		int r = -1;
		for (float c : p_c) {
			r = r < 0 ? num(c) : make(MAD, r, x, num(c));
		}
		return r;
	}
	int wave(int a) {
		int t = make(MUL, a, num(0.15915494309f));
		t = make(SUB, t, make(ROUND, t)); // turns, -1/2 to 1/2
		int q = make(ABS, t);
		int x = make(MUL, make(LEAST, q, make(SUB, num(0.5f), q)), num(6.28318530718f)), x2 = make(MUL, x, x);
		return make(XOR, make(MUL, x, curve(x2, { 2.6083159e-6f, -1.981069e-4f, 8.3330255e-3f, -0.16666657f, 1 })), make(AND, t, fixed(0x80000000)));
	}
	int two_to(int a) {
		a = make(LEAST, make(MOST, a, num(-126)), num(127));
		int i = make(ROUND, a);
		return make(SCALE, curve(make(SUB, a, i), { 0.00133336f, 0.00961813f, 0.05550411f, 0.24022651f, 0.69314718f, 1 }), i);
	}
	int log_two(int a) { // see simd.h
		a = make(MOST, a, num(1e-30f));
		int m = make(MANTISSA, a), t = make(DIV, make(SUB, m, one_), make(ADD, m, one_));
		return make(MAD, curve(make(MUL, t, t), { 0.4121985f, 0.5770780f, 0.9617967f, 2.8853900f }), t, make(EXPONENT, a));
	}
	int power(int a, int b) {
		if (is(b)) {
			int x = make(MOST, a, zero_);
			switch (n[b].bits) {
				case 0x40800000: // 4
					x = make(MUL, x, x);
					return make(MUL, x, x);
				case 0x40400000: // 3
					return make(MUL, x, make(MUL, x, x));
				case 0x3F000000: // 1/2
					return make(SQRT, a);
			}
		}
		return make(AND, two_to(make(MUL, log_two(a), b)), make(LT, zero_, a));
	}
	void write_out() { // the functions as plain steps, so that the numbers in between never leave the registers
		LocalVector<Node> old(n);
		LocalVector<int> now;
		now.resize(old.size());
		n.clear();
		table.clear();
		zero_ = no = fixed(0);
		yes = fixed(~0u);
		one_ = num(1);
		auto of = [&](int x) { return x < 0 ? x : now[x]; };
		for (uint32_t i = 0; i < old.size(); i++) {
			Node k = old[i];
			k.a = of(k.a);
			if (k.op <= PART) {
				k.b = of(k.b);
				k.c = of(k.c);
			}
			now[i] = k.op == SIN ? wave(k.a) : k.op == COS ? wave(make(ADD, k.a, num(1.57079637f))) : k.op == EXP2 ? two_to(k.a) : k.op == LOG2 ? log_two(k.a) : k.op == POW ? power(k.a, k.b) : find(k);
		}
		for (int &r : roots) {
			r = of(r);
		}
	}

	// A number that is another for every thing, but the same all over it, keeps the dots of two things apart. A few of them can come along with the corners.
	void bring_along() {
		LocalVector<uint8_t> thing;
		LocalVector<int> those; // that dots ask for
		thing.resize(n.size());
		auto asked = [&](int x) {
			if (thing[x] && n[x].rate <= SAME && those.find(x) < 0) {
				those.push_back(x);
			}
		};
		uint32_t carried = 0;
		for (uint32_t i = 0; i < n.size(); i++) {
			thing[i] = n[i].op == GIVEN && n[i].bits >= G_MODEL && n[i].bits <= G_ID;
			carried += n[i].op == LINK;
			if (n[i].op > PART) {
				continue;
			}
			for (int x : { n[i].a, n[i].op == PART ? -1 : n[i].b, n[i].op == PART ? -1 : n[i].c }) {
				if (x >= 0 && thing[x]) {
					thing[i] = 1;
					if (n[i].rate == DOT) {
						asked(x);
					}
				}
			}
		}
		for (int k = 0; k < OUT_DIFFUSE; k++) {
			if (roots[k] >= 0 && k != OUT_ROUGHNESS && k != OUT_SPECULAR && k != OUT_SHADE_LIGHT) {
				asked(roots[k]);
			}
		}
		if (those.is_empty() || those.size() > 6 || carried + those.size() > SOFT_LINKS) {
			return;
		}
		uint32_t many = n.size();
		for (int x : those) {
			int along = find({ LINK, 0, x, 1, -1, 0, DOT });
			for (uint32_t i = 0; i < many; i++) {
				if (n[i].op <= PART && n[i].rate == DOT) {
					n[i].a = n[i].a == x ? along : n[i].a;
					if (n[i].op != PART) {
						n[i].b = n[i].b == x ? along : n[i].b;
						n[i].c = n[i].c == x ? along : n[i].c;
					}
				}
			}
			for (int k = 0; k < OUT_DIFFUSE; k++) {
				roots[k] = roots[k] == x ? along : roots[k];
			}
		}
	}

	void finish() {
		write_out();
		if (mode == RSE::SHADER_SPATIAL) {
			bring_along();
		}
		job.resize(n.size());
		home.resize(n.size());
		for (uint32_t i = 0; i < n.size(); i++) {
			job[i] = 0;
			home[i] = -1;
		}
		bool own = code->own_light;
		if (code->moves || mode == RSE::SHADER_CANVAS_ITEM) {
			for (int k = 0; k < 4; k++) {
				if (roots[OUT_PLACE + k] >= 0) {
					need(roots[OUT_PLACE + k], 1);
				}
			}
		}
		for (int k = 0; k < OUT_DIFFUSE; k++) {
			if (roots[k] >= 0 && k != OUT_ROUGHNESS && k != OUT_SPECULAR && k != OUT_SHADE_LIGHT) { // of these it is only asked whether they are fixed
				need(roots[k], 3);
			}
		}
		for (int k = OUT_DIFFUSE; k < OUT_SHINE && own; k++) {
			need(roots[k], 4);
		}
		if (links.size() > SOFT_LINKS) {
			fail("too much is carried over");
			return;
		}
		// what is the same for all
		uint32_t same_ = 0;
		for (uint32_t i = 0; i < n.size(); i++) {
			if (n[i].op == CONSTANT && job[i]) {
				home[i] = same_++;
				code->constants.push_back(as_float(n[i].bits));
			}
		}
		for (uint32_t i = 0; i < n.size(); i++) {
			if (n[i].op == GIVEN && job[i]) {
				home[i] = same_++;
				code->loads.push_back(n[i].bits < 0x7000 ? n[i].bits : 0);
			}
		}
		for (uint32_t i = 0; i < n.size(); i++) {
			if (n[i].rate == SAME && job[i] && n[i].op < LOOK) {
				home[i] = same_++;
			}
			if (n[i].rate == SAME && job[i] && n[i].op == LOOK) { // writes its four a batch apart
				home[i] = same_;
				same_ += 4 * (SOFT_BATCH / 16);
			}
			if (n[i].rate == SAME && n[i].op == PART) {
				home[i] = home[n[i].a] + n[i].slot * (SOFT_BATCH / 16);
			}
		}
		// the inputs have fixed places right after that, and the registers follow
		uint32_t regs = IN_MANY;
		for (uint32_t i = 0; i < n.size(); i++) {
			if (n[i].op == INPUT) {
				home[i] = n[i].slot;
			} else if (n[i].op == LINK || n[i].op == ACROSS || n[i].op == DOWN) {
				for (uint32_t l = 0; l < links.size(); l++) {
					if (links[l] == n[i].a) {
						home[i] = (n[i].op == LINK ? IN_LINK : n[i].op == ACROSS ? IN_ACROSS : IN_DOWN) + l;
						if (n[i].op != LINK && job[i]) {
							code->link_slopes |= 1ull << l;
						}
					}
				}
			}
			if (n[i].op == INPUT && job[i]) {
				code->needs |= 1ull << n[i].slot;
			}
		}
		SoftList *lists[5] = { &code->before, &code->place, &code->corner, &code->dot, &code->light };
		uint32_t most = regs;
		for (int l = 0; l < 5; l++) {
			emit(l, lists[l]->steps, same_, regs, most, own);
			lists[l]->same = same_;
			for (int k = 0; k < OUT_MANY; k++) { // the same number may live elsewhere in the next program
				if (k >= OUT_PLACE && k < OUT_BACK ? l == 1 : l == (k >= OUT_DIFFUSE && k < OUT_PLACE ? 4 : 3)) {
					code->out[k] = roots[k] < 0 || home[roots[k]] < 0 ? SoftOperand{ 0, 0 } : operand(roots[k], same_);
				}
			}
			if (l == 2) {
				for (int a : links) {
					code->links.push_back(operand(a, same_));
				}
				regs = MAX(regs, most_corner);
			}
		}
		LocalVector<uint8_t> thing; // whether a number may be another for every thing
		thing.resize(n.size());
		for (uint32_t i = 0; i < n.size(); i++) {
			thing[i] = n[i].op == GIVEN && n[i].bits >= G_MODEL && n[i].bits <= G_ID;
			code->asks_thing |= thing[i] && job[i];
			if (n[i].op == LINK || n[i].op == ACROSS || n[i].op == DOWN || n[i].op == GIVEN || n[i].op == CONSTANT || n[i].op == INPUT) {
				continue; // what is carried over from the corners has been worked out there
			}
			for (int x : { n[i].a, n[i].op == PART ? -1 : n[i].b, n[i].op == PART ? -1 : n[i].c }) {
				if (x >= 0 && thing[x]) {
					thing[i] = 1;
					code->dots_ask_thing |= n[x].rate <= SAME && n[i].rate == DOT;
				}
			}
		}
		for (int k = 0; k < OUT_MANY; k++) {
			code->dots_ask_thing |= roots[k] >= 0 && thing[roots[k]] && n[roots[k]].rate <= SAME;
		}
		code->registers = most;
		code->flat = flat;
		translate(lists, same_);
		for (int k = 0; k < OUT_MANY; k++) {
			code->constant[k] = roots[k] < 0 || is(roots[k]);
			code->value[k] = roots[k] < 0 || !is(roots[k]) ? 0 : as_float(n[roots[k]].bits);
		}
		code->same = same_;
	}
	uint32_t most_corner = 0;

	void emit(int l, LocalVector<SoftStep> &r_steps, uint32_t p_same, uint32_t &r_first, uint32_t &r_most, bool p_own) {
		uint8_t bit = 1 << l;
		LocalVector<int> order, last, uses;
		last.resize(n.size());
		uses.resize(n.size());
		for (uint32_t i = 0; i < n.size(); i++) {
			last[i] = -1;
			uses[i] = 0;
			if ((job[i] & bit) && (n[i].op < LOOK || n[i].op == LOOK) && (l == 0) == (n[i].rate <= SAME)) {
				order.push_back(i);
			}
		}
		for (int i : order) {
			for (int x : { n[i].a, n[i].b, n[i].c }) {
				if (x >= 0) {
					uses[x]++;
				}
			}
		}
		for (int k = 0; k < OUT_MANY; k++) {
			if (roots[k] >= 0) {
				uses[roots[k]] += 100;
			}
		}
		for (int a : links) {
			uses[a] += 100;
		}
		if (l == 0 || (l == 3 && p_own)) { // what others need later stays
			for (uint32_t i = 0; i < n.size(); i++) {
				if (l == 0 ? job[i] && n[i].rate > SAME : job[i] & 16) {
					for (int x : { n[i].a, n[i].b, n[i].c }) {
						if (x >= 0) {
							uses[x] += 100;
						}
					}
				}
			}
		}
		// a product used once by a sum goes into it
		LocalVector<uint8_t> gone;
		gone.resize(n.size());
		for (uint32_t i = 0; i < n.size(); i++) {
			gone[i] = 0;
		}
		// what an unknown is weighed with wherever it is used: where that is 0 it does not matter
		struct Weights {
			int many = -1; // nobody has asked yet
			int w[4];
		};
		LocalVector<Weights> weights;
		weights.resize(n.size());
		for (int i = n.size() - 1; i >= 0; i--) {
			if (!(job[i] & bit)) {
				continue;
			}
			if (uses[i] >= 100 || weights[i].many < 0) {
				weights[i].many = 0;
			}
			const Node &k = n[i];
			const int from[3] = { k.a, k.op == PART ? -1 : k.b, k.op == PART ? -1 : k.c };
			for (int j = 0; j < 3 && (k.op < LOOK || k.op == PART); j++) {
				if (from[j] < 0) {
					continue;
				}
				Weights mine = weights[i];
				int other = (k.op == MUL || k.op == AND || k.op == MAD) && j < 2 ? from[1 - j] : k.op == PICK && j == 1 ? k.a : -1;
				if (other >= 0 && other != from[j] && mine.many < 4) {
					mine.w[mine.many++] = other;
				}
				Weights &its = weights[from[j]];
				if (its.many < 0) {
					its = mine;
				} else {
					int left = 0;
					for (int a = 0; a < its.many; a++) {
						for (int b = 0; b < mine.many; b++) {
							if (its.w[a] == mine.w[b]) {
								its.w[left++] = its.w[a];
								break;
							}
						}
					}
					its.many = left;
				}
			}
			if (k.op == LOOK) {
				for (int x : { k.a, k.b, k.c }) {
					if (x >= 0) {
						weights[x].many = 0;
					}
				}
			}
		}
		struct Made {
			int op, a, b, c, to;
		};
		LocalVector<Made> made;
		for (int i : order) {
			Made m = { n[i].op, n[i].a, n[i].b, n[i].c, i };
			if (m.op == ADD || m.op == SUB) {
				auto product = [&](int x) { return n[x].op == MUL && uses[x] == 1 && (job[x] & bit) && (l == 0) == (n[x].rate <= SAME); };
				if (product(m.b)) {
					int x = m.b;
					gone[x] = 1;
					m = { m.op == ADD ? MAD : NMAD, n[x].a, n[x].b, m.a, i };
				} else if (m.op == ADD && product(m.a)) {
					int x = m.a;
					gone[x] = 1;
					m = { MAD, n[x].a, n[x].b, m.b, i };
				}
			}
			made.push_back(m);
		}
		LocalVector<Made> kept;
		for (const Made &m : made) {
			if (!gone[m.to]) {
				kept.push_back(m);
			}
		}
		auto owner = [&](int x) { return x >= 0 && n[x].op == PART ? n[x].a : x; };
		for (uint32_t k = 0; k < kept.size(); k++) {
			for (int x : { kept[k].a, kept[k].b, kept[k].c }) {
				if (x >= 0) {
					last[owner(x)] = k;
				}
			}
		}
		const int EVER = 1 << 30;
		for (uint32_t i = 0; i < n.size(); i++) {
			if (uses[i] >= 100) {
				last[owner(i)] = EVER;
			}
		}
		LocalVector<int> free_;
		uint32_t next = r_first;
		for (uint32_t k = 0; k < kept.size(); k++) {
			const Made &m = kept[k];
			SoftStep s = {};
			s.op = m.op;
			s.slot = n[m.to].slot;
			s.a = operand(m.a, p_same);
			s.b = operand(m.b, p_same);
			s.c = operand(m.c, p_same);
			if (m.op == LOOK) {
				for (uint32_t i = m.to + 1; i < n.size(); i++) {
					if (n[i].op == PART && n[i].a == m.to && (job[i] & bit)) {
						s.parts |= 1 << n[i].slot;
					}
				}
				for (int q = 0; q < weights[m.to].many; q++) {
					int w = weights[m.to].w[q];
					if (w < m.to && !(s.parts & 16)) {
						s.parts |= 16;
						s.weight = operand(w, p_same);
					}
				}
			}
			if (l > 0) {
				int seen[3] = { -1, -1, -1 };
				int q = 0;
				for (int x : { m.a, m.b, m.c }) {
					x = owner(x);
					if (x >= 0 && last[x] == (int)k && home[x] >= IN_MANY && n[x].rate > SAME && x != seen[0] && x != seen[1] && (job[x] & bit)) {
						seen[q++] = x;
						for (int j = 0; j < (n[x].op == LOOK ? 4 : 1); j++) {
							free_.push_back(home[x] + j);
						}
					}
				}
				if (m.op == LOOK) {
					home[m.to] = next;
					next += 4;
					for (uint32_t i = m.to + 1; i < n.size() && i < (uint32_t)m.to + 5; i++) {
						if (n[i].op == PART && n[i].a == m.to) {
							home[i] = home[m.to] + n[i].slot;
						}
					}
				} else if (free_.size()) {
					home[m.to] = free_[free_.size() - 1];
					free_.resize(free_.size() - 1);
				} else {
					home[m.to] = next++;
				}
			}
			s.to = operand(m.to, p_same).at;
			r_steps.push_back(s);
		}
		r_most = MAX(r_most, next);
		if (l == 2) {
			most_corner = r_first;
		}
		if (l == 3) {
			r_first = next;
		}
	}

	void translate(SoftList *const *p_lists, uint32_t p_same) { // each program keeps what its caller and the later ones ask for
		LocalVector<uint32_t> kept[5];
		for (int l = 1; l < 5; l++) {
			for (const SoftStep &s : p_lists[l]->steps) {
				for (const SoftOperand &o : { s.a, s.b, s.c, s.weight }) {
					uint32_t at = o.at / 16;
					if (at < p_same) {
						kept[0].push_back(at);
					} else if (l == 4) {
						kept[3].push_back(at);
					}
				}
			}
		}
		for (int k = 0; k < OUT_MANY; k++) {
			kept[k >= OUT_PLACE && k < OUT_BACK ? 1 : k >= OUT_DIFFUSE && k < OUT_PLACE ? 4 : 3].push_back(code->out[k].at / 16);
			kept[0].push_back(code->out[k].at / 16);
		}
		for (const SoftOperand &o : code->links) {
			kept[2].push_back(o.at / 16);
			kept[0].push_back(o.at / 16);
		}
		for (int l = 0; l < 5; l++) {
			soft_make(*p_lists[l], kept[l]);
		}
	}

	bool read() {
		for (int &r : roots) {
			r = -1;
		}
		zero_ = no = fixed(0);
		yes = fixed(~0u);
		one_ = num(1);
		live = outer = yes;
		thrown = no;
		if (mode == RSE::SHADER_SPATIAL) {
			spatial();
		} else if (mode == RSE::SHADER_SKY) {
			sky();
		} else {
			canvas();
		}
		if (!failed) {
			finish();
		}
		return !failed;
	}
};

static SL::DataType nothing_global(const StringName &) { return SL::TYPE_MAX; }

} // namespace

SoftSource *soft_source(const String &p_code, int p_mode) {
	static HashMap<uint64_t, SoftSource *> all;
	uint64_t key = p_code.hash64() + p_mode;
	SoftSource **known = all.getptr(key);
	if (known) {
		return *known;
	}
	SoftSource *s = memnew(SoftSource);
	s->mode = p_mode;
	s->language = memnew(SL);
	SL::ShaderCompileInfo info;
	const ShaderTypes *types = ShaderTypes::get_singleton();
	info.functions = types->get_functions((RSE::ShaderMode)p_mode);
	info.render_modes = types->get_modes((RSE::ShaderMode)p_mode);
	info.stencil_modes = types->get_stencil_modes((RSE::ShaderMode)p_mode);
	info.shader_types = types->get_types();
	info.global_shader_uniform_type_func = nothing_global;
	if (s->language->compile(p_code, info) == OK) {
		s->tree = s->language->get_shader();
		int place = 0;
		for (const KeyValue<StringName, SL::ShaderNode::Uniform> &u : s->tree->uniforms) {
			s->names.push_back(u.key);
			s->places.push_back(place);
			place += u.value.type >= SL::TYPE_SAMPLER2D ? 3 : wide(u.value.type) * MAX(u.value.array_size, 1);
		}
		s->places.push_back(place);
		s->counts.resize(place);
		for (uint8_t &c : s->counts) {
			c = 0;
		}
	}
	all[key] = s;
	return s;
}

const ShaderLanguage::ShaderNode *soft_tree(const SoftSource *p_source) { return p_source->tree; }

int soft_instance_slot(const SoftSource *p_source, const StringName &p_name) {
	for (uint32_t i = 0; i < p_source->names.size(); i++) {
		if (p_source->names[i] == p_name) {
			return p_source->places[i];
		}
	}
	return -1;
}

float soft_linear(float a);

void soft_spell(const Variant &v, SL::DataType t, bool light, uint32_t *to) {
	int k = wide(t);
	float f[16] = {};
	auto put = [&](int i, float a) {
		if (i < k) {
			f[i] = a;
		}
	};
	switch (v.get_type()) {
		case Variant::BOOL:
		case Variant::INT:
		case Variant::FLOAT:
			if (base(t) == SL::TYPE_INT || base(t) == SL::TYPE_UINT) {
				to[0] = (uint32_t)(int64_t)v;
				return;
			}
			put(0, v);
			break;
		case Variant::VECTOR2:
			put(0, ((Vector2)v).x);
			put(1, ((Vector2)v).y);
			break;
		case Variant::VECTOR2I:
			to[0] = ((Vector2i)v).x;
			if (k > 1) {
				to[1] = ((Vector2i)v).y;
			}
			return;
		case Variant::VECTOR3:
			for (int i = 0; i < 3; i++) {
				put(i, light ? soft_linear(((Vector3)v)[i]) : ((Vector3)v)[i]);
			}
			break;
		case Variant::VECTOR3I:
			for (int i = 0; i < MIN(3, k); i++) {
				to[i] = ((Vector3i)v)[i];
			}
			return;
		case Variant::VECTOR4:
			for (int i = 0; i < 4; i++) {
				put(i, ((Vector4)v)[i]);
			}
			break;
		case Variant::QUATERNION:
			for (int i = 0; i < 4; i++) {
				put(i, ((Quaternion)v)[i]);
			}
			break;
		case Variant::PLANE:
			for (int i = 0; i < 3; i++) {
				put(i, ((Plane)v).normal[i]);
			}
			put(3, ((Plane)v).d);
			break;
		case Variant::RECT2:
			put(0, ((Rect2)v).position.x);
			put(1, ((Rect2)v).position.y);
			put(2, ((Rect2)v).size.x);
			put(3, ((Rect2)v).size.y);
			break;
		case Variant::COLOR:
			for (int i = 0; i < 4; i++) {
				put(i, light && i < 3 ? soft_linear(((Color)v)[i]) : ((Color)v)[i]);
			}
			break;
		case Variant::BASIS:
			for (int i = 0; i < 9; i++) {
				put(i, ((Basis)v).rows[i % 3][i / 3]);
			}
			break;
		case Variant::TRANSFORM2D:
			for (int i = 0; i < 6; i++) {
				put(i / 2 * (k == 4 ? 2 : 3) + i % 2, ((Transform2D)v).columns[i / 2][i % 2]);
			}
			put(8, 1);
			break;
		case Variant::TRANSFORM3D: {
			Transform3D m = v;
			for (int i = 0; i < 4; i++) {
				for (int j = 0; j < 3; j++) {
					put(4 * i + j, i < 3 ? m.basis.rows[j][i] : m.origin[j]);
				}
			}
			put(15, 1);
		} break;
		case Variant::PROJECTION:
			for (int i = 0; i < 16; i++) {
				put(i, ((Projection)v).columns[i / 4][i % 4]);
			}
			break;
		default:
			break;
	}
	for (int i = 0; i < k; i++) {
		to[i] = base(t) == SL::TYPE_BOOL ? (f[i] != 0 ? ~0u : 0) : base(t) == SL::TYPE_FLOAT ? as_bits(f[i]) : (uint32_t)(int)f[i];
	}
}

void soft_fill(SoftFill &r_fill, SoftSource *s, void *p_who, SoftParameter p_parameter, SoftPicture p_picture, bool p_light) {
	r_fill.code = nullptr;
	if (!s->tree) {
		return;
	}
	LocalVector<uint32_t> values;
	LocalVector<uint8_t> kinds;
	int all = s->places[s->names.size()];
	values.resize(all);
	kinds.resize(all);
	LocalVector<Pair<const SoftTexture *, uint32_t>> seen; // pictures, and one more than the number of the uniform
	uint64_t key = p_light ? 0x5A18 : 0x5A17;
	uint32_t i = 0;
	for (const KeyValue<StringName, SL::ShaderNode::Uniform> &e : s->tree->uniforms) {
		const SL::ShaderNode::Uniform &u = e.value;
		uint32_t *to = &values[s->places[i]];
		uint8_t *kind = &kinds[s->places[i]];
		int k = s->places[i + 1] - s->places[i], one = wide(u.type), count = MAX(u.array_size, 1);
		i++;
		if (u.type >= SL::TYPE_SAMPLER2D) {
			const SoftTexture *t = u.hint == SL::ShaderNode::Uniform::HINT_SCREEN_TEXTURE || u.hint == SL::ShaderNode::Uniform::HINT_DEPTH_TEXTURE || u.hint == SL::ShaderNode::Uniform::HINT_NORMAL_ROUGHNESS_TEXTURE ? nullptr : p_picture(p_who, e.key);
			to[0] = t ? 1 + (t->holes != 0) : 0;
			for (uint32_t q = 0; q < seen.size() && t; q++) {
				if (seen[q].first == t) {
					to[0] |= seen[q].second << 8;
					break;
				}
			}
			seen.push_back({ t, i });
			to[1] = as_bits(t ? t->was_wide : 1);
			to[2] = as_bits(t ? t->was_high : 1);
			kind[0] = kind[1] = kind[2] = 0;
			key = (key ^ (to[0] + 77)) * 0x9E3779B97F4A7C15ull;
			key ^= key >> 31;
			continue;
		}
		for (int q = 0; q < k; q++) {
			to[q] = 0;
		}
		Variant v = p_parameter(p_who, e.key);
		if (v.get_type() == Variant::NIL && u.default_value.size()) {
			for (int q = 0; q < MIN(k, (int)u.default_value.size()); q++) {
				bool light = soft_is_color(u) && s->mode != RSE::SHADER_CANVAS_ITEM && q % 4 < 3 && base(u.type) == SL::TYPE_FLOAT;
				to[q] = base(u.type) == SL::TYPE_BOOL ? (u.default_value[q].boolean ? ~0u : 0) : light ? as_bits(soft_linear(u.default_value[q].real)) : u.default_value[q].uint;
			}
		} else if (v.is_array()) {
			for (int q = 0; q < count && q < (int)v.call("size"); q++) {
				bool ok, out;
				soft_spell(v.get_indexed(q, ok, out), u.type, soft_is_color(u) && s->mode != RSE::SHADER_CANVAS_ITEM, to + q * one);
			}
		} else {
			soft_spell(v, u.type, soft_is_color(u) && s->mode != RSE::SHADER_CANVAS_ITEM, to);
		}
		bool real = base(u.type) == SL::TYPE_FLOAT;
		for (int q = 0; q < k; q++) {
			kind[q] = u.scope != SL::ShaderNode::Uniform::SCOPE_INSTANCE && (!real || to[q] == 0 || to[q] == 0x3F800000 || s->counts[s->places[i - 1] + q]);
			key = (key ^ (kind[q] ? to[q] : 0x12345)) * 0x9E3779B97F4A7C15ull;
			key ^= key >> 31;
		}
	}
	SoftCode **known = s->kinds.getptr(key);
	SoftCode *code = known ? *known : nullptr;
	if (!code) {
		code = memnew(SoftCode());
		code->works = false;
		code->link_slopes = code->needs = 0;
		code->registers = code->same = 0;
		code->moves = code->on_screen = code->own_light = code->cuts = code->has_alpha = code->own_alpha = code->reads_screen = code->asks_thing = code->dots_ask_thing = false;
		Reader r;
		r.tree = s->tree;
		r.mode = s->mode;
		r.light = p_light;
		r.code = code;
		r.values = &values;
		r.kinds = &kinds;
		r.source = s;
		code->works = r.read();
		if (r.again) {
			memdelete(code);
			soft_fill(r_fill, s, p_who, p_parameter, p_picture, p_light);
			return;
		}
		if (!code->works) {
			WARN_PRINT(vformat("a shader is not understood: %s", r.why));
		}
		s->kinds[key] = code;
	}
	r_fill.code = code->works ? code : nullptr;
	r_fill.values.resize(all);
	memcpy(r_fill.values.ptr(), values.ptr(), 4 * all);
	r_fill.pictures.resize(code->samplers.size());
	for (uint32_t q = 0; q < code->samplers.size(); q++) {
		r_fill.pictures[q] = code->samplers[q].kind == SoftSampler::PICTURE ? p_picture(p_who, code->samplers[q].name) : nullptr;
	}
}

uint32_t soft_plane(const SoftCode *p_code, uint32_t p_input) { return p_code->same * 16 + p_input * SOFT_BATCH; }
