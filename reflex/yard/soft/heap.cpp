// The memory of games whose copies play. Blocks of one size lie side by side. What a copy asks for lies in pages of its own, and what it throws away
// of its sleeper's stays where it is: so it writes on, and has to copy, few of the sleeper's pages.
#include <errno.h>
#include <malloc.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/single_threaded.h>

extern "C" {
void *__libc_malloc(size_t);
void *__libc_calloc(size_t, size_t);
void *__libc_realloc(void *, size_t);
void *__libc_memalign(size_t, size_t);
void __libc_free(void *);
}

namespace {

const uint64_t ROOM = 16ull << 30, UNIT = 1 << 16; // addresses, not memory
const uint32_t PAGE = 4096, SMALL = 1024, BIG = 128 << 10, KINDS = 64 + 7 * 4, SPARES = 8192;

struct Free {
	Free *next;
};
struct Spare { // room for blocks of one size whose pages were given back
	uint8_t *from, *to;
	Spare *next;
};

uint8_t *room = nullptr;
uint64_t used = 0; // units
uint64_t old = 0; // what lies below belongs to the sleeper
uint8_t kind_at[ROOM / UNIT], part_at[ROOM / UNIT]; // what a unit holds, and the how manyth of its row it is
Free *thrown[KINDS];
uint8_t *next[KINDS], *end[KINDS];
Spare spares[SPARES], *spare[KINDS];
uint32_t spares_used = 0;

inline uint32_t kind_of(size_t n) {
	if (n <= SMALL) {
		return n ? (n - 1) / 16 : 0;
	}
	int b = 63 - __builtin_clzll(n - 1);
	return 64 + (b - 10) * 4 + ((n - 1) >> (b - 2) & 3);
}

inline size_t size_of(uint32_t k) { return k < 64 ? 16 * (k + 1) : (size_t)(5 + (k & 3)) << (8 + (k - 64) / 4); }

bool more(uint32_t k) {
	if (Spare *s = spare[k]) {
		next[k] = s->from;
		end[k] = s->to;
		spare[k] = s->next;
		return true;
	}
	if (!room) {
		void *a = mmap(nullptr, ROOM + UNIT, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
		if (a == MAP_FAILED) {
			return false;
		}
		room = (uint8_t *)(((uintptr_t)a + UNIT - 1) & ~(UNIT - 1));
		mallopt(M_MMAP_THRESHOLD, BIG); // what is large goes back at once when it is freed
	}
	uint64_t units = (size_of(k) * 8 + UNIT - 1) / UNIT;
	if (used + units > ROOM / UNIT) {
		return false;
	}
	for (uint64_t i = 0; i < units; i++) {
		kind_at[used + i] = k;
		part_at[used + i] = i;
	}
	next[k] = room + used * UNIT;
	used += units;
	end[k] = room + used * UNIT;
	return true;
}

inline void *take(size_t n) {
	uint32_t k = kind_of(n);
	if (Free *f = thrown[k]) {
		thrown[k] = f->next;
		return f;
	}
	size_t size = size_of(k);
	if (next[k] + size > end[k] && !more(k)) {
		return __libc_malloc(n);
	}
	void *p = next[k];
	next[k] += size;
	return p;
}

inline bool ours(const void *p) { return (uint64_t)((uint8_t *)p - room) < ROOM && room; }

inline size_t holds(const void *p) { // bytes
	if (ours(p)) {
		return size_of(kind_at[((uint8_t *)p - room) / UNIT]);
	}
	size_t head = ((const size_t *)p)[-1];
	return (head & ~7ull) - (head & 2 ? 16 : 8);
}

void a_copy_begins() {
	old = used * UNIT;
	memset(thrown, 0, sizeof thrown);
	memset(next, 0, sizeof next);
	memset(end, 0, sizeof end);
	memset(spare, 0, sizeof spare);
	spares_used = 0;
}

} // namespace

// Pages that hold nothing any more go back to the machine.
void soft_heap_rest() {
	uint64_t many = (used * UNIT - old) / PAGE;
	uint16_t *thrown_in = many ? (uint16_t *)mmap(nullptr, many * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : nullptr; // bytes in each page
	if (!many || thrown_in == MAP_FAILED) {
		return;
	}
	uint8_t *from = room + old;
	const uint16_t GONE = 0xFFFF;
	for (uint32_t k = 0; k < KINDS; k++) {
		for (Free *f = thrown[k]; f; f = f->next) {
			uint64_t a = (uint8_t *)f - from, b = a + size_of(k);
			for (uint64_t p = a / PAGE; p * PAGE < b; p++) {
				thrown_in[p] += (b < (p + 1) * PAGE ? b : (p + 1) * PAGE) - (a > p * PAGE ? a : p * PAGE);
			}
		}
	}
	const uint32_t in_unit = UNIT / PAGE;
	for (uint64_t p = 0; p < many;) {
		if (thrown_in[p] != PAGE) {
			p++;
			continue;
		}
		uint64_t unit = old / UNIT + p / in_unit, row = unit - part_at[unit], last = p; // to the end of the run, inside its row of units
		uint32_t k = kind_at[unit];
		while (last < many && thrown_in[last] == PAGE && (last % in_unit || last == p || part_at[old / UNIT + last / in_unit])) {
			last++;
		}
		uint64_t size = size_of(k), start = row * UNIT - old, across = start + (last * PAGE - start) / size * size; // the block that begins in the run and ends behind it
		uint64_t to = across < last * PAGE ? across / PAGE : last; // keeps the page it begins in
		if (to > p) {
			uint64_t first = (p * PAGE - start + size - 1) / size, behind = (to * PAGE - start + size - 1) / size; // those that begin in the pages that go
			if (behind > first && spares_used < SPARES) {
				Spare &s = spares[spares_used++];
				s = { from + start + first * size, from + start + behind * size, spare[k] };
				spare[k] = &s;
			}
			for (uint64_t i = p; i < to; i++) {
				thrown_in[i] = GONE;
			}
		}
		p = last;
	}
	for (uint32_t k = 0; k < KINDS; k++) {
		Free **to = &thrown[k];
		for (Free *f = thrown[k]; f; f = f->next) {
			if (thrown_in[((uint8_t *)f - from) / PAGE] != GONE) {
				*to = f;
				to = &f->next;
			}
		}
		*to = nullptr;
	}
	for (uint64_t p = 0; p < many; p++) {
		uint64_t last = p;
		while (last < many && thrown_in[last] == GONE) {
			last++;
		}
		if (last > p) {
			madvise(from + p * PAGE, (last - p) * PAGE, MADV_DONTNEED);
			p = last;
		}
	}
	munmap(thrown_in, many * 2);
}

void soft_heap() {
	pthread_atfork(nullptr, nullptr, a_copy_begins);
}

extern "C" {

void *malloc(size_t n) {
	return n <= BIG && __libc_single_threaded ? take(n) : __libc_malloc(n);
}

void free(void *p) {
	if (!ours(p)) {
		__libc_free(p);
		return;
	}
	uint64_t at = (uint8_t *)p - room;
	if (at >= old && __libc_single_threaded) {
		uint32_t k = kind_at[at / UNIT];
		((Free *)p)->next = thrown[k];
		thrown[k] = (Free *)p;
	}
}

void *calloc(size_t a, size_t b) {
	size_t n;
	if (__builtin_mul_overflow(a, b, &n) || n > BIG || !__libc_single_threaded) {
		return __libc_calloc(a, b);
	}
	void *p = take(n);
	return p ? memset(p, 0, n) : p;
}

void *realloc(void *p, size_t n) {
	if (!p) {
		return malloc(n);
	}
	if (!ours(p) && (n > BIG || !__libc_single_threaded)) {
		return __libc_realloc(p, n);
	}
	size_t had = holds(p);
	if (ours(p) && n <= had && (n > had / 2 || had <= 64)) {
		return p;
	}
	void *q = malloc(n);
	if (q) {
		memcpy(q, p, had < n ? had : n);
		free(p);
	}
	return q;
}

void *memalign(size_t a, size_t n) {
	return a <= 16 ? malloc(n) : a <= 64 && n <= BIG ? malloc((n + 63) & ~63ull) : __libc_memalign(a, n);
}

void *aligned_alloc(size_t a, size_t n) {
	return memalign(a, n);
}

int posix_memalign(void **r, size_t a, size_t n) {
	*r = memalign(a, n);
	return *r ? 0 : ENOMEM;
}

size_t malloc_usable_size(void *p) {
	return p ? holds(p) : 0;
}
}
