/* The driver's side of the line in rl_shm.h. */
#include <linux/futex.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "../extern/sm64-port/src/pc/rl_shm.h"

static void wake(struct RlShmSlot *slot) {
    __atomic_add_fetch(&slot->turn, 1, __ATOMIC_RELEASE);
    syscall(SYS_futex, &slot->turn, FUTEX_WAKE, 1, NULL, NULL, 0);
}

/* Switches the games in `again` off and on, then lets the `n` games play for their group. Returns the next free ticket. */
uint32_t fleet_go(unsigned char *base, uint32_t group, const uint32_t *again, uint32_t restarts, const uint32_t *games, uint32_t n, uint32_t ticket) {
    struct RlShmHead *head = (struct RlShmHead *)base;
    struct RlShmSlot *slots = (struct RlShmSlot *)(base + RL_SHM_SLOTS);
    struct RlShmTicket *line = (struct RlShmTicket *)(base + head->line);
    for (uint32_t i = 0; i < restarts; i++) {
        wake(&slots[again[i]]);
    }
    __atomic_store_n(&head->groups[group].pending, n, __ATOMIC_RELEASE);
    for (uint32_t i = 0; i < n; i++, ticket++) {
        struct RlShmTicket *t = &line[ticket % (2 * head->n)];
        t->game = games[i];
        if (__atomic_exchange_n(&t->state, 2, __ATOMIC_ACQ_REL) == 1) {
            __atomic_store_n(&t->state, 0, __ATOMIC_RELEASE);
            wake(&slots[games[i]]);
        }
    }
    return ticket;
}

/* What a game does when it has its picture, done for one that never will. */
void fleet_free(unsigned char *base, uint32_t group) {
    struct RlShmHead *head = (struct RlShmHead *)base;
    struct RlShmSlot *slots = (struct RlShmSlot *)(base + RL_SHM_SLOTS);
    struct RlShmTicket *line = (struct RlShmTicket *)(base + head->line);
    struct RlShmTicket *t = &line[__atomic_fetch_add(&head->place, 1, __ATOMIC_ACQ_REL) % (2 * head->n)];
    if (__atomic_exchange_n(&t->state, 1, __ATOMIC_ACQ_REL) == 2) {
        __atomic_store_n(&t->state, 0, __ATOMIC_RELEASE);
        wake(&slots[t->game]);
    }
    __atomic_sub_fetch(&head->groups[group].pending, 1, __ATOMIC_ACQ_REL);
}

/* Until every game of the group has its picture; 0 if that took longer than the limit. */
int fleet_wait(unsigned char *base, uint32_t group, int seconds) {
    struct RlShmHead *head = (struct RlShmHead *)base;
    uint32_t *pending = &head->groups[group].pending, left;
    struct timespec second = { 1, 0 };
    time_t start = time(NULL);
    while ((left = __atomic_load_n(pending, __ATOMIC_ACQUIRE)) != 0) {
        if (time(NULL) - start > seconds) {
            return 0;
        }
        for (int spin = 0; spin < 200; spin++) {
            __builtin_ia32_pause();
        }
        syscall(SYS_futex, pending, FUTEX_WAIT, left, &second, NULL, 0);
    }
    return 1;
}
