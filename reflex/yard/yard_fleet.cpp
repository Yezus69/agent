#include "yard_fleet.h"

#include "yard_shm.h"

#include "scene/3d/node_3d.h"
#include "soft/soft.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static_assert(sizeof(YardSlot) == sizeof(RlShmSlot) && sizeof(YardPage) == 1024 && sizeof(YardSleeper) == 192 && sizeof(YardPad) == 8 && sizeof(YardNames) == 4096);
static_assert(sizeof(YardSeen::cells) == sizeof(SoftSought::cells));

static void wake(uint32_t *p_word) {
	syscall(SYS_futex, p_word, FUTEX_WAKE, 1, nullptr, nullptr, 0);
}

static void processors(const char *p_name) {
	uint64_t set[4] = {};
	char *text = getenv(p_name);
	if (!text) {
		return;
	}
	while (*text) {
		long cpu = strtol(text, &text, 10);
		set[cpu / 64] |= 1ull << (cpu % 64);
		text += *text == ',';
	}
	syscall(SYS_sched_setaffinity, 0, sizeof set, set);
}

void YardFleet::wait(uint32_t *p_word, uint32_t p_value) {
	timespec limit = { 10, 0 };
	while (__atomic_load_n(p_word, __ATOMIC_ACQUIRE) == p_value) {
		if (syscall(SYS_futex, p_word, FUTEX_WAIT, p_value, &limit, nullptr, 0) < 0 && kill(driver, 0) < 0) {
			_exit(0); // nobody is left to play for
		}
	}
}

Dictionary YardFleet::open(const String &p_file) {
	Dictionary out;
	int fd = ::open(p_file.utf8().get_data(), O_RDWR);
	struct stat st;
	ERR_FAIL_COND_V_MSG(fd < 0 || fstat(fd, &st) != 0, out, "no such fleet: " + p_file);
	uint8_t *base = (uint8_t *)mmap(nullptr, st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	::close(fd);
	ERR_FAIL_COND_V(base == MAP_FAILED, out);
	prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);
	signal(SIGCHLD, SIG_IGN); // nobody waits for the copies
	processors("YARD_BOOT_CPUS");
	driver = getppid();
	head = (RlShmHead *)base;
	slots = (YardSlot *)(base + RL_SHM_SLOTS);
	int64_t pictures = (int64_t)head->width * head->height * 3 * head->n;
	pages = (YardPage *)(base + ((head->frames + pictures + 4095) & ~4095ull));
	sleepers = (YardSleeper *)(pages + head->n);
	lists = YARD_NAMES(head) ? (YardNames *)(base + 4096ull * YARD_NAMES(head)) : nullptr;
	out["names"] = lists != nullptr;
	out["bytes"] = (int64_t)st.st_size;
	out["frames"] = (int64_t)head->frames;
	out["width"] = head->width;
	out["height"] = head->height;
	out["n"] = head->n;
	return out;
}

PackedInt32Array YardFleet::sleep(int p_place) {
	YardSleeper *me = &sleepers[p_place];
	me->pid = getpid();
	__atomic_store_n(&me->state, 1, __ATOMIC_RELEASE);
	while (true) {
		wait(&me->asked, me->done);
		uint32_t mine = me->ring[me->done % YARD_RING];
		me->done++;
		slot = &slots[mine];
		life = __atomic_load_n(&slot->life, __ATOMIC_ACQUIRE);
		if (slot->born == life || (int)slot->from != p_place + 1) {
			continue;
		}
		slot->born = life;
		if (fork() == 0) {
			processors("YARD_BOOT_CPUS");
			page = &pages[mine];
			list = lists ? &lists[mine] : nullptr;
			told = false;
			slot->pid = getpid();
			playing = false;
			script = (YardPad *)((uint8_t *)head + head->script) + (size_t)mine * head->longest;
			unseen = 0;
			return { (int)mine, (int)slot->seed, (int)slot->hard, slot->idle + slot->relive == 0 };
		}
	}
}

void YardFleet::tell(const PackedFloat32Array &p_truth) {
	memcpy(page->truth, p_truth.ptr(), MIN((size_t)p_truth.size() * 4, sizeof page->truth));
	slot->stars = p_truth[1] == 2;
	slot->level = 10 * p_truth[2] + 0.01;
	if (list) {
		memset(list->seen, 0, sizeof list->seen);
		tell_names();
	}
}

void YardFleet::tell_names() {
	if (!told) {
		list->bytes = names.size();
		memcpy(list->list, names.ptr(), names.size());
		list->changes++;
		told = true;
	}
}

void YardFleet::score(const PackedFloat32Array &p_score) {
	memcpy(list->score, p_score.ptr(), MIN(p_score.size() * sizeof(float), sizeof list->score));
}

void YardFleet::forget() {
	names.clear();
	things.clear();
	many = 0;
	told = false;
}

int YardFleet::name(const String &p_name) {
	CharString line = (p_name + "\n").utf8();
	if (names.size() + line.length() > sizeof list->list) {
		return 0;
	}
	for (int i = 0; i < line.length(); i++) {
		names.push_back(line[i]);
	}
	told = false;
	return ++many;
}

void YardFleet::thing(Object *p_node, int p_name, const AABB &p_box, bool p_upright) {
	things.push_back({ p_node->get_instance_id(), p_name, p_box, p_upright });
}

void YardFleet::seek(int p_wanted) {
	soft_sought.clear();
	wanted = p_wanted;
	for (uint32_t i = 0; i < things.size(); i++) {
		const Named &t = things[i];
		Node3D *n = Object::cast_to<Node3D>(ObjectDB::get_instance(t.node));
		if (!n) {
			things.remove_at_unordered(i--);
			continue;
		}
		if (!n->is_inside_tree() || !n->is_visible_in_tree()) {
			continue;
		}
		Transform3D at = n->get_global_transform();
		if (t.upright) {
			Vector3 z = at.basis.get_column(2);
			at.basis = Basis(Vector3(0, 1, 0), Math::atan2(z.x, z.z));
		}
		SoftSought s = {};
		s.box = Transform3D(at.basis * Basis::from_scale(t.box.size), at.xform(t.box.position));
		s.name = t.name;
		soft_sought.push_back(s);
	}
}

void YardFleet::found(int64_t p_chance) {
	LocalVector<YardSeen> all; // by their names
	all.resize_initialized(many + 1);
	LocalVector<bool> unsure;
	unsure.resize_initialized(many + 1);
	for (const SoftSought &s : soft_sought) {
		YardSeen &a = all[s.name];
		a.dots = MIN(a.dots + (s.state == SoftSought::SEEN ? s.dots : 0), 0xFFFFu);
		for (int k = 0; k < 10; k++) {
			a.cells[k] |= s.state == SoftSought::SEEN ? s.cells[k] : 0;
		}
		unsure[s.name] |= s.state == SoftSought::UNSURE;
	}
	soft_sought.clear();
	tell_names();
	uint64_t state = p_chance;
	auto dice = [&](int n) { // as splitmix does it: the game's own chance is not touched
		uint64_t z = (state += 0x9E3779B97F4A7C15ull);
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
		return (int)((z ^ (z >> 31)) % n);
	};
	int shown = 0, gone = 0;
	for (int i = 1; i <= many; i++) {
		all[i].name = i;
		if (i == wanted) {
			if (all[i].dots || !unsure[i]) {
				list->seen[0] = all[i];
			}
		} else if (all[i].dots) { // each of them with the same chance
			int at = shown < YARD_SEEN - 2 ? shown : dice(shown + 1);
			shown++;
			if (at < YARD_SEEN - 2) {
				list->seen[1 + at] = all[i];
			}
		} else if (!unsure[i] && dice(++gone) == 0) {
			list->seen[YARD_SEEN - 1] = all[i];
		}
	}
}

void YardFleet::say(const String &p_wish) {
	CharString text = p_wish.utf8();
	int many = MIN((size_t)text.length(), sizeof page->wish - 1);
	if (strncmp(page->wish, text.get_data(), many) != 0 || page->wish[many] != 0 || page->wishes == 0) {
		memcpy(page->wish, text.get_data(), many);
		page->wish[many] = 0;
		page->wishes++;
	}
}

PackedInt32Array YardFleet::turn() {
	const uint32_t before = slot->idle + slot->relive;
	if (!playing && unseen < before) { // nobody looks yet, and nobody is waited for
		if (slot->life != life) {
			_exit(0);
		}
		static const YardPad nothing = {};
		const YardPad &p = unseen < slot->idle ? nothing : script[unseen - slot->idle];
		unseen++;
		return { 0, p.stick_x, p.stick_y, p.look_x, p.look_y, p.buttons, (int)slot->late, (int)(unseen == before) };
	}
	if (playing) { // the place goes to the next in line, or stays open for the next that comes
		slot->steps++;
		RlShmTicket *line = (RlShmTicket *)((uint8_t *)head + head->line);
		RlShmTicket *t = &line[__atomic_fetch_add(&head->place, 1, __ATOMIC_ACQ_REL) % (2 * head->n)];
		if (__atomic_exchange_n(&t->state, 1, __ATOMIC_ACQ_REL) == 2) {
			YardSlot *next = &slots[t->game];
			__atomic_store_n(&t->state, 0, __ATOMIC_RELEASE);
			__atomic_add_fetch(&next->turn, 1, __ATOMIC_RELEASE);
			wake(&next->turn);
		}
		uint32_t *pending = &head->groups[slot->group].pending;
		if (__atomic_sub_fetch(pending, 1, __ATOMIC_ACQ_REL) == 0) {
			wake(pending);
		}
	} else {
		processors("YARD_PLAY_CPUS");
		seen = __atomic_load_n(&slot->turn, __ATOMIC_ACQUIRE);
		if (slot->life != life) {
			_exit(0);
		}
		__atomic_store_n(&slot->ready, 1, __ATOMIC_SEQ_CST);
		if (slot->life != life) { // asked for anew just now
			slot->ready = 0;
			_exit(0);
		}
	}
	wait(&slot->turn, seen);
	if (slot->life != life) {
		_exit(0);
	}
	seen++;
	playing = true;
	if (slot->keep) {
		int place = slot->keep - 1;
		slot->keep = 0;
		if (fork() == 0) {
			return { 1, place };
		}
	}
	return { 0, slot->stick_x, slot->stick_y, slot->look_x, slot->look_y, (int)slot->buttons, (int)slot->late, (int)!slot->blind };
}

static int64_t now() {
	timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1000000000ll + t.tv_nsec;
}

PackedInt32Array YardFleet::beat() {
	const int64_t FRAME = 1000000000 / 30;
	if (playing) {
		__atomic_add_fetch(&slot->steps, 1, __ATOMIC_RELEASE);
		due += FRAME;
		int64_t left = due - now();
		if (left < -FRAME) { // time that is lost is not made up for
			due -= left;
		} else if (left > 0) {
			timespec t = { due / 1000000000, due % 1000000000 };
			while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, nullptr) == EINTR) {
			}
		}
	} else { // the clock starts when somebody says so
		processors("YARD_PLAY_CPUS");
		seen = __atomic_load_n(&slot->turn, __ATOMIC_ACQUIRE);
		__atomic_store_n(&slot->ready, 1, __ATOMIC_RELEASE);
		wait(&slot->turn, seen);
		playing = true;
		due = now();
	}
	if (slot->life != life || kill(driver, 0) < 0) {
		_exit(0);
	}
	union {
		uint64_t all;
		YardPad pad;
	} p = { __atomic_load_n((const uint64_t *)script, __ATOMIC_ACQUIRE) };
	return { 0, p.pad.stick_x, p.pad.stick_y, p.pad.look_x, p.pad.look_y, p.pad.buttons, 0, 1 };
}

void YardFleet::_bind_methods() {
	ClassDB::bind_method(D_METHOD("open", "file"), &YardFleet::open);
	ClassDB::bind_method(D_METHOD("sleep", "place"), &YardFleet::sleep);
	ClassDB::bind_method(D_METHOD("tell", "truth"), &YardFleet::tell);
	ClassDB::bind_method(D_METHOD("say", "wish"), &YardFleet::say);
	ClassDB::bind_method(D_METHOD("score", "score"), &YardFleet::score);
	ClassDB::bind_method(D_METHOD("forget"), &YardFleet::forget);
	ClassDB::bind_method(D_METHOD("name", "name"), &YardFleet::name);
	ClassDB::bind_method(D_METHOD("thing", "node", "name", "box", "upright"), &YardFleet::thing);
	ClassDB::bind_method(D_METHOD("seek", "wanted"), &YardFleet::seek);
	ClassDB::bind_method(D_METHOD("found", "chance"), &YardFleet::found);
	ClassDB::bind_method(D_METHOD("turn"), &YardFleet::turn);
	ClassDB::bind_method(D_METHOD("beat"), &YardFleet::beat);
}
