#ifndef YARD_SHM_H
#define YARD_SHM_H

#include "/home/yezus/agent/extern/sm64-port/src/pc/rl_shm.h"

/* The file of a fleet of our own games: head, slots, tickets and pictures as in rl_shm.h, then
 *   YardPage[n]      what a game says beside its picture
 *   YardSleeper[]    processes that sleep in a game's beginning or in the middle of a life
 *   YardPad[n][head.longest], from head.script (none if 0)
 *   YardNames[n], from page YARD_NAMES(head) (none if 0: nobody wants to learn what things are called)
 * A life is always a copy of a sleeping process. The slot of rl_shm.h is used as YardSlot. */

struct YardSlot {
	uint32_t ready, turn, from, group; /* from: 1 + the sleeper that was asked last for a life in this slot */
	uint32_t seed;
	uint32_t life; /* counts the lives of this slot: a process of an earlier one ends itself when it is woken */
	int32_t stick_x, stick_y;
	uint32_t buttons;
	uint32_t keep; /* n: before it plays on, leave a sleeping copy as sleeper n - 1 */
	uint32_t late; /* so many ticks of this step still play the pad before */
	uint32_t blind;
	int32_t look_x, look_y;
	uint32_t hard; /* in thousandths */
	uint32_t pid, steps;
	/* of a game that is used as if it were a foreign one (reflex/ours.py) */
	uint32_t idle, relive; /* before its first picture: so many decisions without a pad, then so many out of the script */
	int32_t stars, level; /* for the examiner: whether it is won; how many tenths of it are done */
	uint32_t born; /* the last life of this slot that has begun: one may be asked for again before anybody has woken */
	uint32_t spare1[42];
};

struct YardPad {
	int8_t stick_x, stick_y, look_x, look_y;
	uint16_t buttons, spare;
};

struct YardPage {
	uint32_t wishes; /* counts the changes of wish */
	char wish[252];
	float truth[96];
	uint8_t spare[384];
};

/* A name, and the cells of the picture that show something called so: 15 rows of 20, a bit each. */
struct YardSeen {
	uint16_t name, dots; /* name: its place in the list, counted from 1; 0: nothing is said here. dots: how many show it, 0: it is surely not in the picture */
	uint32_t cells[10], spare;
};

#define YARD_SEEN 8
#define YARD_NAMES(head) ((head)->pad1[0]) /* in pages of 4096 bytes */

struct YardNames {
	uint32_t changes; /* of the list */
	uint32_t bytes; /* of the list */
	float score[5]; /* wishes after which it came to some thing; how often the first one was the one that was named, how often that would be so by chance; errands begun, errands done */
	uint32_t spare[9];
	struct YardSeen seen[YARD_SEEN]; /* the first is the thing that is wanted now, the last one that is not there */
	char list[4096 - 64 - 48 * YARD_SEEN]; /* what things are called in this life, a line for each */
};

#define YARD_RING 32

struct YardSleeper {
	uint32_t asked, done, state, pid; /* state: 0 nobody, 1 asleep */
	uint32_t spare[12];
	uint32_t ring[YARD_RING]; /* the slots that want a copy */
};

#endif
