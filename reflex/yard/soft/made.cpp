// Lists of steps as machine code (AVX-512). Sixteen dots go through the whole list at once; numbers stay in registers as long as somebody still asks for them,
// and otherwise live where the list says.
#include "steps.h"

#include <string.h>
#include <sys/mman.h>

namespace {

struct Where { // a register, or a place in memory
	int reg;
	int base; // RBX: the same for all dots, RBP: of these sixteen, FIXED: a constant behind the code
	int32_t at; // in bytes
};
enum { RBX = 3, RBP = 5, FIXED = 100, ZERO = 31, SPARE = 30, REGISTERS = 30 };
enum { NEVER = 1 << 30, AFTER = NEVER - 1 }; // when a number is asked for next

static uint8_t *room = nullptr, *room_end = nullptr;

#define HELP(N, K, E) \
	static void help_##N(const SoftStep *s, const SoftMadeRun *r, long i) { \
		const float *w = r->run->work; \
		[[maybe_unused]] V a = _mm512_loadu_ps(w + s->a.at + (i & s->a.step)), b = _mm512_loadu_ps(w + s->b.at + (i & s->b.step)), c = _mm512_loadu_ps(w + s->c.at + (i & s->c.step)); \
		_mm512_storeu_ps(r->run->work + s->to + i, E); \
	}
STEPS(HELP)
#undef HELP
typedef void (*Help)(const SoftStep *, const SoftMadeRun *, long);
static const Help helps[] = {
#define HELP(N, K, E) help_##N,
	STEPS(HELP)
#undef HELP
			soft_look
};
static const uint8_t takes[] = {
#define TAKES(N, K, E) K,
	STEPS(TAKES)
#undef TAKES
			3
};

struct Maker {
	uint8_t *at = room;
	struct Fix {
		uint8_t *where;
		int tail;
		uint32_t what;
	};
	LocalVector<Fix> fixes;
	int home_of[32], next_of[32]; // which number a register holds (-1: none), when it is asked for next
	bool fresh[32]; // not yet in its place
	bool held[32]; // wanted by the present step
	LocalVector<int> in; // the register of each place

	void byte(uint32_t b) { *at++ = b; }
	void four(int32_t a) {
		memcpy(at, &a, 4);
		at += 4;
	}
	void raw(std::initializer_list<uint8_t> l) {
		for (uint8_t b : l) {
			byte(b);
		}
	}

	// op reg, v, m
	void op(int map, int pp, int code, int reg, int v, const Where &m, int imm = -1) {
		bool memory = m.reg < 0;
		int b = memory ? (m.base == FIXED ? 0 : m.base) : m.reg;
		byte(0x62);
		byte((!(reg & 8)) << 7 | (memory || !(m.reg & 16)) << 6 | (!(b & 8)) << 5 | (!(reg & 16)) << 4 | map);
		byte((~v & 15) << 3 | 4 | pp);
		byte(0x40 | (!(v & 16)) << 3);
		byte(code);
		int r = (reg & 7) << 3;
		if (!memory) {
			byte(0xC0 | r | (b & 7));
		} else if (m.base == FIXED) {
			byte(r | 5);
			fixes.push_back({ at, imm >= 0 ? 5 : 4, (uint32_t)m.at });
			four(0);
		} else if ((m.at & 63) == 0 && m.at >= -128 * 64 && m.at < 128 * 64) {
			byte(0x40 | r | b);
			byte(m.at / 64);
		} else {
			byte(0x80 | r | b);
			four(m.at);
		}
		if (imm >= 0) {
			byte(imm);
		}
	}

	static uint32_t place(const SoftOperand &o) { return o.at / 16; }
	uint32_t same; // places below belong to all dots
	Where memory(uint32_t p_place) { return { -1, p_place < same ? RBX : RBP, (int32_t)p_place * 64 }; }
	static Where number(uint32_t p_bits) { return { -1, FIXED, (int32_t)p_bits }; }
	static Where reg(int r) { return { r, 0, 0 }; }

	void load(int r, const Where &m) { op(1, 0, m.reg >= 0 ? 0x28 : 0x10, r, 0, m); }
	void store(int r) {
		op(1, 0, 0x11, r, 0, memory(home_of[r]));
		fresh[r] = false;
	}
	void leave(int r) {
		if (home_of[r] >= 0) {
			in[home_of[r]] = -1;
		}
		home_of[r] = -1;
		fresh[r] = false;
	}
	int room_for() { // a register nobody needs, or the one that is needed last
		int best = -1;
		for (int r = 0; r < REGISTERS; r++) {
			if (held[r]) {
				continue;
			}
			if (home_of[r] < 0) {
				return r;
			}
			if (best < 0 || next_of[r] > next_of[best]) {
				best = r;
			}
		}
		if (fresh[best] && next_of[best] != NEVER) {
			store(best);
		}
		leave(best);
		return best;
	}
	Where find(uint32_t p_place, int p_next, bool p_register) { // where a number is; it is brought into a register when that pays
		int r = in[p_place];
		if (r < 0 && (p_register || p_next < AFTER)) {
			r = room_for();
			load(r, memory(p_place));
			home_of[r] = p_place;
			in[p_place] = r;
		}
		if (r < 0) {
			return memory(p_place);
		}
		held[r] = true;
		next_of[r] = p_next;
		return reg(r);
	}

	void list(const LocalVector<SoftStep> &p_steps, const LocalVector<uint32_t> &p_kept) {
		uint32_t many = p_steps.size(), places = 0;
		for (const SoftStep &s : p_steps) {
			places = MAX(places, MAX(MAX(s.to + (s.op == LOOK ? 3 * SOFT_BATCH : 0), s.a.at), MAX(s.b.at, MAX(s.c.at, s.weight.at))) / 16 + 1);
		}
		for (uint32_t k : p_kept) {
			places = MAX(places, k + 1);
		}
		LocalVector<int> coming, next;
		coming.resize(places);
		in.resize(places);
		for (uint32_t i = 0; i < places; i++) {
			coming[i] = NEVER;
			in[i] = -1;
		}
		for (uint32_t k : p_kept) {
			coming[k] = AFTER;
		}
		next.resize(4 * many); // of what goes in, and of what comes out
		for (int k = many - 1; k >= 0; k--) {
			const SoftStep &s = p_steps[k];
			for (int j = 0; j < (s.op == LOOK ? 4 : 1); j++) {
				uint32_t to = s.to / 16 + j * (SOFT_BATCH / 16);
				next[4 * k + 3] = coming[to];
				coming[to] = NEVER;
			}
			const SoftOperand *o[3] = { &s.a, &s.b, &s.c };
			for (int j = 0; j < takes[s.op]; j++) {
				next[4 * k + j] = coming[place(*o[j])];
			}
			for (int j = 0; j < takes[s.op]; j++) {
				coming[place(*o[j])] = k;
			}
			if (s.parts & 16) {
				coming[place(s.weight)] = k;
			}
		}
		for (int r = 0; r < 32; r++) {
			home_of[r] = -1;
			next_of[r] = NEVER;
			fresh[r] = held[r] = false;
		}
		// void (work, dots, run)
		raw({ 0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56 }); // push rbx, rbp, r12, r13, r14
		raw({ 0x48, 0x89, 0xFB, 0x48, 0x89, 0xFD, 0x49, 0x89, 0xF5, 0x49, 0x89, 0xD6, 0x45, 0x31, 0xE4 }); // mov rbx, rdi; mov rbp, rdi; mov r13, rsi; mov r14, rdx; xor r12d, r12d
		uint8_t *again = at;
		op(1, 1, 0xEF, ZERO, ZERO, reg(ZERO));
		for (uint32_t k = 0; k < many; k++) {
			step(p_steps[k], &next[4 * k]);
			for (int r = 0; r < REGISTERS; r++) {
				held[r] = false;
				if (home_of[r] >= 0 && next_of[r] == NEVER) {
					leave(r);
				}
			}
		}
		for (int r = 0; r < REGISTERS; r++) {
			if (home_of[r] >= 0 && fresh[r]) {
				store(r);
			}
		}
		raw({ 0x48, 0x83, 0xC5, 0x40, 0x49, 0x83, 0xC4, 0x10, 0x4D, 0x39, 0xEC, 0x0F, 0x8C }); // add rbp, 64; add r12, 16; cmp r12, r13; jl again
		four(again - (at + 4));
		raw({ 0xC5, 0xF8, 0x77, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3 }); // vzeroupper; pop r14, r13, r12, rbp, rbx; ret
		constants();
	}

	void constants() {
		LocalVector<uint32_t> all;
		while ((uintptr_t)at & 63) {
			byte(0xCC);
		}
		uint8_t *begin = at;
		for (const Fix &f : fixes) {
			int64_t i = all.find(f.what);
			if (i < 0) {
				i = all.size();
				all.push_back(f.what);
				for (int j = 0; j < 16; j++) {
					four(f.what);
				}
			}
			int32_t off = begin + 64 * i - (f.where + f.tail);
			memcpy(f.where, &off, 4);
		}
	}

	void put(int r, uint32_t p_to, int p_next) { // the register holds the new number of a place
		if (in[p_to] >= 0 && in[p_to] != r) {
			leave(in[p_to]);
		}
		if (home_of[r] != (int)p_to) {
			leave(r);
		}
		home_of[r] = p_to;
		in[p_to] = r;
		fresh[r] = true;
		next_of[r] = p_next;
	}
	int target(std::initializer_list<Where> l) { // where the result may go: over a number that is needed no more
		for (const Where &w : l) {
			if (w.reg >= 0 && w.reg < REGISTERS && next_of[w.reg] == NEVER) {
				return w.reg;
			}
		}
		return room_for();
	}

	void step(const SoftStep &s, const int *next) {
		uint32_t pa = place(s.a), pb = place(s.b), pc = place(s.c), to = s.to / 16;
		auto two = [&](int map, int pp, int code, bool swap) {
			if (swap && in[pa] < 0 && in[pb] >= 0) {
				Where b = find(pb, next[1], true), a = find(pa, next[0], false);
				int r = target({ a, b });
				op(map, pp, code, r, b.reg, a);
				put(r, to, next[3]);
				return;
			}
			Where a = find(pa, next[0], true), b = find(pb, next[1], false);
			int r = target({ a, b });
			op(map, pp, code, r, a.reg, b);
			put(r, to, next[3]);
		};
		auto one = [&](int map, int pp, int code, int imm = -1) {
			Where a = find(pa, next[0], false);
			int r = target({ a });
			op(map, pp, code, r, 0, a, imm);
			put(r, to, next[3]);
		};
		auto bound = [&](const Where &least, int map, int pp, int code) { // not below that, and then
			Where a = find(pa, next[0], true);
			int r = target({ a });
			op(1, 0, 0x5F, r, a.reg, least);
			op(map, pp, code, r, 0, reg(r));
			put(r, to, next[3]);
		};
		auto compare = [&](int map, int pp, int code, int how) {
			Where a = find(pa, next[0], true), b = find(pb, next[1], false);
			op(map, pp, code, 1, a.reg, b, how); // k1
			int r = target({ a, b });
			op(2, 2, 0x38, r, 0, reg(1)); // vpmovm2d
			put(r, to, next[3]);
		};
		switch (s.op) {
			case ADD:
				return two(1, 0, 0x58, true);
			case SUB:
				return two(1, 0, 0x5C, false);
			case MUL:
				return two(1, 0, 0x59, true);
			case DIV:
				return two(1, 0, 0x5E, false);
			case LEAST:
				return two(1, 0, 0x5D, false);
			case MOST:
				return two(1, 0, 0x5F, false);
			case AND:
				return two(1, 1, 0xDB, true);
			case OR:
				return two(1, 1, 0xEB, true);
			case XOR:
				return two(1, 1, 0xEF, true);
			case IADD:
				return two(1, 1, 0xFE, true);
			case ISUB:
				return two(1, 1, 0xFA, false);
			case IMUL:
				return two(2, 1, 0x40, true);
			case SCALE:
				return two(2, 1, 0x2C, false);
			case SHL:
				return two(2, 1, 0x47, false);
			case SHR:
				return two(2, 1, 0x45, false);
			case SAR:
				return two(2, 1, 0x46, false);
			case FLOOR:
				return one(3, 1, 0x08, 9);
			case CEIL:
				return one(3, 1, 0x08, 10);
			case ROUND:
				return one(3, 1, 0x08, 8);
			case TRUNC:
				return one(3, 1, 0x08, 11);
			case EXPONENT:
				return one(2, 1, 0x42);
			case MANTISSA:
				return one(3, 1, 0x26, 4);
			case ITOF:
				return one(1, 0, 0x5B);
			case UTOF:
				return one(1, 3, 0x7A);
			case FTOI:
				return one(1, 2, 0x5B);
			case FTOU:
				return bound(reg(ZERO), 1, 0, 0x78);
			case SQRT:
				return bound(reg(ZERO), 1, 0, 0x51);
			case RSQRT:
				return bound(number(0x0DA24260), 2, 1, 0x4E);
			case ABS: {
				Where a = find(pa, next[0], true);
				int r = target({ a });
				op(1, 1, 0xDB, r, a.reg, number(0x7FFFFFFF));
				put(r, to, next[3]);
				return;
			}
			case LT:
				return compare(1, 0, 0xC2, 17);
			case LE:
				return compare(1, 0, 0xC2, 18);
			case EQ:
				return compare(1, 0, 0xC2, 0);
			case ILT:
				return compare(3, 1, 0x1F, 1);
			case ULT:
				return compare(3, 1, 0x1E, 1);
			case IEQ:
				return compare(3, 1, 0x1F, 0);
			case MAD:
			case NMAD: {
				int code = s.op == MAD ? 0 : 4;
				if (in[pa] < 0 && in[pb] >= 0) { // the first two may change places
					SWAP(pa, pb);
					const int other[4] = { next[1], next[0], next[2], next[3] };
					return sum(code, pa, pb, pc, to, other);
				}
				return sum(code, pa, pb, pc, to, next);
			}
			case PICK: {
				Where a = find(pa, next[0], true), b = find(pb, next[1], true), c = find(pc, next[2], false);
				int r = a.reg;
				if (next_of[r] != NEVER || a.reg == b.reg || a.reg == c.reg) {
					r = room_for();
					load(r, a);
				}
				op(3, 1, 0x25, r, b.reg, c, 0xCA);
				put(r, to, next[3]);
				return;
			}
		}
		// the others are functions: all that is still needed goes to its place
		const uint32_t from[3] = { pa, pb, pc };
		for (int j = 0; j < takes[s.op]; j++) {
			int r = in[from[j]];
			if (r >= 0 && fresh[r]) {
				store(r);
			}
			if (r >= 0) {
				next_of[r] = next[j];
			}
		}
		for (int j = 0; j < (s.op == LOOK ? 4 : 1); j++) { // it is written anew
			int r = in[to + j * (SOFT_BATCH / 16)];
			if (r >= 0) {
				leave(r);
			}
		}
		for (int r = 0; r < REGISTERS; r++) {
			if (home_of[r] >= 0) {
				if (fresh[r] && next_of[r] != NEVER) {
					store(r);
				}
				leave(r);
			}
		}
		uint8_t *done = nullptr;
		auto here = [&](uint8_t *p_jump) {
			int32_t off = at - (p_jump + 4);
			memcpy(p_jump, &off, 4);
		};
		if (s.parts & 16) { // a look nobody cares for is left out
			load(SPARE, memory(place(s.weight)));
			op(2, 1, 0x27, 1, SPARE, number(0x7FFFFFFF)); // vptestmd k1
			raw({ 0xC5, 0xF8, 0x98, 0xC9, 0x0F, 0x85 }); // kortestw k1, k1; jnz
			uint8_t *call = at;
			four(0);
			for (int j = 0; j < 4; j++) {
				if (s.parts >> j & 1) {
					op(1, 0, 0x11, ZERO, 0, memory(to + j * (SOFT_BATCH / 16)));
				}
			}
			byte(0xE9); // jmp
			done = at;
			four(0);
			here(call);
		}
		const void *self = &s, *help = (const void *)helps[s.op];
		raw({ 0x48, 0xBF }); // mov rdi, s
		memcpy(at, &self, 8);
		at += 8;
		raw({ 0x4C, 0x89, 0xF6, 0x4C, 0x89, 0xE2, 0x48, 0xB8 }); // mov rsi, r14; mov rdx, r12; mov rax, help
		memcpy(at, &help, 8);
		at += 8;
		raw({ 0xFF, 0xD0 }); // call rax
		op(1, 1, 0xEF, ZERO, ZERO, reg(ZERO));
		if (done) {
			here(done);
		}
	}

	void sum(int code, uint32_t pa, uint32_t pb, uint32_t pc, uint32_t to, const int *next) { // a * b + c, with 4 more: -a * b + c
		Where a = find(pa, next[0], true);
		int c_ = in[pc];
		if (c_ >= 0 && next[2] == NEVER && pc != pa && pc != pb) { // into c
			held[c_] = true;
			Where b = find(pb, next[1], false);
			op(2, 1, 0xB8 | code, c_, a.reg, b);
			put(c_, to, next[3]);
			return;
		}
		if (next[0] == NEVER && pa != pb && pa != pc) { // into a
			Where b = find(pb, next[1], true), c = find(pc, next[2], false);
			op(2, 1, 0xA8 | code, a.reg, b.reg, c);
			put(a.reg, to, next[3]);
			return;
		}
		Where b = find(pb, next[1], false), c = find(pc, next[2], false);
		int r = room_for();
		load(r, c);
		op(2, 1, 0xB8 | code, r, a.reg, b);
		put(r, to, next[3]);
	}
};

} // namespace

void soft_make(SoftList &r_list, const LocalVector<uint32_t> &p_kept) {
	if (r_list.steps.is_empty()) {
		return;
	}
	size_t most = 1024 + r_list.steps.size() * 128;
	if (room + most > room_end) {
		size_t size = MAX(most, (size_t)4 << 20);
		void *a = mmap(nullptr, size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
		if (a == MAP_FAILED) {
			return;
		}
		room = (uint8_t *)a;
		room_end = room + size;
	}
	Maker m;
	m.same = r_list.same;
	m.list(r_list.steps, p_kept);
	r_list.made = (SoftMade)(void *)room;
	room = m.at;
	while ((uintptr_t)room & 63) {
		room++;
	}
}
