/* What the driver of a fleet of our own games does beyond fleet.c. */
#include <errno.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "yard_shm.h"

static void wake(uint32_t *word) {
    syscall(SYS_futex, word, FUTEX_WAKE, 1, NULL, NULL, 0);
}

/* A new life in this slot, as a copy of this sleeper. The process of the old life ends itself. */
void yard_start(struct YardSlot *slot, struct YardSleeper *sleeper, uint32_t number) {
    __atomic_store_n(&slot->ready, 0, __ATOMIC_RELEASE);
    __atomic_add_fetch(&slot->life, 1, __ATOMIC_ACQ_REL);
    __atomic_add_fetch(&slot->turn, 1, __ATOMIC_ACQ_REL);
    wake(&slot->turn);
    sleeper->ring[sleeper->asked % YARD_RING] = number;
    __atomic_add_fetch(&sleeper->asked, 1, __ATOMIC_ACQ_REL);
    wake(&sleeper->asked);
}

/* This game begins to play by the clock; nobody waits for it. */
void yard_wake(struct YardSlot *slot) {
    __atomic_add_fetch(&slot->turn, 1, __ATOMIC_ACQ_REL);
    wake(&slot->turn);
}

/* A game broke down in the middle of a step: its place goes on, and its group no longer waits for it. */
void yard_lost(unsigned char *base, uint32_t group) {
    struct RlShmHead *head = (struct RlShmHead *)base;
    struct RlShmTicket *t = (struct RlShmTicket *)(base + head->line) + __atomic_fetch_add(&head->place, 1, __ATOMIC_ACQ_REL) % (2 * head->n);
    if (__atomic_exchange_n(&t->state, 1, __ATOMIC_ACQ_REL) == 2) {
        uint32_t *turn = &((struct YardSlot *)(base + RL_SHM_SLOTS))[t->game].turn;
        __atomic_store_n(&t->state, 0, __ATOMIC_RELEASE);
        __atomic_add_fetch(turn, 1, __ATOMIC_RELEASE);
        wake(turn);
    }
    uint32_t *pending = &head->groups[group].pending;
    if (__atomic_sub_fetch(pending, 1, __ATOMIC_ACQ_REL) == 0) {
        wake(pending);
    }
}

/* Lets these games play, one after the other as places become free; nobody waits for all of them. Returns the next free ticket. */
uint32_t yard_play(unsigned char *base, const uint32_t *games, uint32_t n, uint32_t ticket) {
	struct RlShmHead *head = (struct RlShmHead *)base;
	struct RlShmTicket *line = (struct RlShmTicket *)(base + head->line);
	for (const uint32_t *end = games + n; games < end; games++, ticket++) {
		struct RlShmTicket *t = &line[ticket % (2 * head->n)];
		t->game = *games;
		if (__atomic_exchange_n(&t->state, 2, __ATOMIC_ACQ_REL) == 1) {
			uint32_t *turn = &((struct YardSlot *)(base + RL_SHM_SLOTS))[*games].turn;
			__atomic_store_n(&t->state, 0, __ATOMIC_RELEASE);
			__atomic_add_fetch(turn, 1, __ATOMIC_RELEASE);
			wake(turn);
		}
	}
	return ticket;
}

/* Until `more` games of the group have played besides those waited for before (fewer than none: they need not be waited for again),
 * or until the limit, in microseconds. */
void yard_wait(unsigned char *base, uint32_t group, int32_t more, int32_t limit) {
	uint32_t *pending = &((struct RlShmHead *)base)->groups[group].pending;
	int32_t left = __atomic_add_fetch(pending, more, __ATOMIC_ACQ_REL);
	struct timespec until = { limit / 1000000, limit % 1000000 * 1000L };
	while (left > 0 && (syscall(SYS_futex, pending, FUTEX_WAIT, left, &until, NULL, 0) == 0 || errno != ETIMEDOUT)) {
		left = __atomic_load_n(pending, __ATOMIC_ACQUIRE);
	}
}
