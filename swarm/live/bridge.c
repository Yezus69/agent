// Headless Stage batches. mem[i] is Stage.at, after the twin has replied to start().
// A nonzero result identifies the failed game (one-based). Abort the batch.
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <string.h>
#include <time.h>

// Byte offsets in yard/stage.py. The twin owns the second WHERE row.
enum { READY = 128, GO = 192, HEAD = 256, PADS = 512, WHERE = 9216 + 1536 };

int post(int n, char **mem, const float *pads) {
    // Stage.start(copies=0) sets the remaining request fields for a plain step.
    for (int i = 0; i < n; ++i) {
        *(float *)(mem[i] + HEAD) = 0;  // as in Stage.begun()
        memcpy(mem[i] + PADS, pads + 18*i, 18 * sizeof(float));
        if (sem_post((sem_t *)(mem[i] + GO))) return i + 1;
    }
    return 0;
}

int gather(int n, char **mem, float *obs) {
    for (int i = 0; i < n; ++i, obs += 384) {
        const float *row = (const float *)(mem[i] + WHERE);
        // yard.gd where(): eight fields, n (id,x,y,z) tuples, steps_done.
        if (!(row[7] >= 0 && row[7] <= 90)) {
            errno = EPROTO;
            return i + 1;
        }
        int used = 9 + 4 * (int)row[7];
        memcpy(obs, row, used * sizeof(float));
        memset(obs + used, 0, (384 - used) * sizeof(float));
    }
    return 0;
}

// Cumulative wall time in successful READY loops, including uncontested waits.
static _Atomic long long wait_ns;

double wait_seconds(void) {
    return atomic_load_explicit(&wait_ns, memory_order_relaxed) * 1e-9;
}

int collect(int n, char **mem, float *obs) {
    struct timespec end, before, after;
    if (clock_gettime(CLOCK_REALTIME, &end)) return 1;
    end.tv_sec += 5;
    if (clock_gettime(CLOCK_MONOTONIC, &before)) return 1;
    for (int i = 0; i < n; ++i) {
        while (sem_timedwait((sem_t *)(mem[i] + READY), &end)) {
            if (errno != EINTR) return i + 1;
        }
    }
    if (clock_gettime(CLOCK_MONOTONIC, &after)) return 1;
    long long ns = (after.tv_sec - before.tv_sec) * 1000000000LL
                   + after.tv_nsec - before.tv_nsec;
    atomic_fetch_add_explicit(&wait_ns, ns, memory_order_relaxed);
    return gather(n, mem, obs);
}
