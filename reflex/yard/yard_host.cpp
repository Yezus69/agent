#include "yard_host.h"

#include "soft/soft.h"

#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <semaphore.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/sem.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>

// Where does the time go? With YARD_PROF=<file> in the environment the program looks 500 times a second of its own work where it is, and writes that down (yard/slow.py reads it).
static const int DEEP = 24, MANY = 20000;
static void *(*looks)[DEEP] = nullptr;
static volatile int looked = 0;

static void look(int) {
	if (looked < MANY) {
		void **a = looks[looked];
		int n = backtrace(a, DEEP);
		for (int i = n; i < DEEP; i++) {
			a[i] = nullptr;
		}
		looked = looked + 1;
	}
}

static void write_looks() {
	FILE *f = fopen(getenv("YARD_PROF"), "wb");
	FILE *m = fopen("/proc/self/maps", "r");
	if (f && m) {
		char line[512];
		while (fgets(line, sizeof line, m)) {
			if (strstr(line, "r-xp")) {
				fputs(line, f);
			}
		}
		fputs("====\n", f);
		fwrite(looks, sizeof(void *) * DEEP, looked, f);
	}
	if (f) {
		fclose(f);
	}
	if (m) {
		fclose(m);
	}
}

void YardHost::look_at_oneself(bool p_on) {
	if (!getenv("YARD_PROF")) {
		return;
	}
	itimerval every = {};
	if (p_on) {
		if (!looks) {
			looks = (void *(*)[DEEP])malloc(sizeof(void *) * DEEP * MANY);
			void *warm[4];
			backtrace(warm, 4); // loads what it needs now, not inside the signal
		}
		looked = 0;
		signal(SIGPROF, look);
		every.it_interval.tv_usec = every.it_value.tv_usec = 2000;
		setitimer(ITIMER_PROF, &every, nullptr);
	} else {
		setitimer(ITIMER_PROF, &every, nullptr);
		write_looks();
	}
}

bool YardHost::open(const String &p_name, int64_t p_bytes) {
	void *at;
	if (p_name.is_empty()) { // nobody outside: shared with its own copies only
		at = mmap(nullptr, p_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	} else {
		int fd = shm_open(p_name.utf8().get_data(), O_RDWR, 0600);
		ERR_FAIL_COND_V_MSG(fd < 0, false, "no such shared block: " + p_name);
		at = mmap(nullptr, p_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		::close(fd);
	}
	ERR_FAIL_COND_V(at == MAP_FAILED, false);
	mem = (uint8_t *)at;
	size = p_bytes;
	return true;
}

void YardHost::put(int64_t p_at, const PackedByteArray &p_what) {
	ERR_FAIL_COND(!mem || p_at < 0 || p_at + p_what.size() > size);
	memcpy(mem + p_at, p_what.ptr(), p_what.size());
}

void YardHost::put_floats(int64_t p_at, const PackedFloat32Array &p_what) {
	ERR_FAIL_COND(!mem || p_at < 0 || p_at + p_what.size() * 4 > size);
	memcpy(mem + p_at, p_what.ptr(), p_what.size() * 4);
}

PackedByteArray YardHost::take(int64_t p_at, int64_t p_bytes) const {
	PackedByteArray out;
	ERR_FAIL_COND_V(!mem || p_at < 0 || p_at + p_bytes > size, out);
	out.resize(p_bytes);
	memcpy(out.ptrw(), mem + p_at, p_bytes);
	return out;
}

PackedFloat32Array YardHost::take_floats(int64_t p_at, int64_t p_many) const {
	PackedFloat32Array out;
	ERR_FAIL_COND_V(!mem || p_at < 0 || p_at + p_many * 4 > size, out);
	out.resize(p_many);
	memcpy(out.ptrw(), mem + p_at, p_many * 4);
	return out;
}

double YardHost::draw(int64_t p_at, int p_width, int p_height) {
	ERR_FAIL_COND_V(!mem || p_at < 0 || p_width < 1 || p_height < 1 || p_width > SOFT_WIDE || p_height > SOFT_HIGH || p_at + 3 * p_width * p_height > size, 0);
	timespec a, b;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &a);
	soft_draw(mem + p_at, p_width, p_height);
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &b);
	return b.tv_sec - a.tv_sec + 1e-9 * (b.tv_nsec - a.tv_nsec);
}

void YardHost::prepare() {
	soft_prepare();
}

void YardHost::post(int64_t p_at) {
	ERR_FAIL_COND(!mem || p_at < 0 || p_at + (int64_t)sizeof(sem_t) > size);
	sem_post((sem_t *)(mem + p_at));
}

bool YardHost::wait(int64_t p_at, double p_seconds) {
	ERR_FAIL_COND_V(!mem || p_at < 0 || p_at + (int64_t)sizeof(sem_t) > size, false);
	timespec t;
	clock_gettime(CLOCK_REALTIME, &t);
	t.tv_sec += (time_t)p_seconds;
	t.tv_nsec += (long)((p_seconds - (time_t)p_seconds) * 1e9);
	if (t.tv_nsec >= 1000000000L) {
		t.tv_sec++;
		t.tv_nsec -= 1000000000L;
	}
	int got;
	while ((got = sem_timedwait((sem_t *)(mem + p_at), &t)) < 0 && errno == EINTR) {
	}
	return got == 0;
}

// All copies of all games on this machine share one set of places to run in, so that they do not get in each other's way.
// YARD_POOL names another set (a number), YARD_CORES how many places it has when it is new.
static int places() {
	static int id = -1;
	if (id < 0) {
		const char *many = getenv("YARD_CORES"), *pool = getenv("YARD_POOL");
		key_t key = 0x59415244 + (pool ? atoi(pool) : 0);
		id = semget(key, 1, IPC_CREAT | IPC_EXCL | 0600);
		if (id >= 0) {
			semctl(id, 0, SETVAL, many ? atoi(many) : 100);
		} else {
			id = semget(key, 1, 0600);
		}
	}
	return id;
}

int YardHost::split() {
	int id = places();
	int pid = fork();
	if (pid == 0) {
		prctl(PR_SET_PDEATHSIG, SIGKILL);
		setpriority(PRIO_PROCESS, 0, 10); // the games themselves and those who play them come first
		kids = 0;
		sembuf take = { 0, -1, SEM_UNDO }; // given back by the system when this copy ends, however it ends
		while (id >= 0 && semop(id, &take, 1) < 0 && errno == EINTR) {
		}
	} else if (pid > 0) {
		kids++;
	}
	return pid;
}

int YardHost::aside() {
	while (waitpid(-1, nullptr, WNOHANG) > 0) { // those that are done
	}
	int pid = fork();
	if (pid == 0) {
		prctl(PR_SET_PDEATHSIG, SIGKILL);
		setpriority(PRIO_PROCESS, 0, 5);
		kids = 0;
	}
	return pid;
}

void YardHost::join() {
	while (kids > 0) {
		int status;
		if (waitpid(-1, &status, 0) < 0 && errno != EINTR) {
			break;
		}
		kids--;
	}
	kids = 0;
}

void YardHost::leave(int p_code) {
	_exit(p_code);
}

// The end of a game that ran by itself: everything said is written out, nothing is taken apart (a model nobody freed would bring it down then, and with it the last words).
void YardHost::finish(int p_code) {
	fflush(nullptr);
	_exit(p_code);
}

// Seconds by the clock on the wall; every other clock in here goes by the game.
double YardHost::wall() const {
	timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + 1e-9 * t.tv_nsec;
}

void YardHost::_bind_methods() {
	ClassDB::bind_method(D_METHOD("look_at_oneself", "on"), &YardHost::look_at_oneself);
	ClassDB::bind_method(D_METHOD("open", "name", "bytes"), &YardHost::open);
	ClassDB::bind_method(D_METHOD("put", "at", "what"), &YardHost::put);
	ClassDB::bind_method(D_METHOD("put_floats", "at", "what"), &YardHost::put_floats);
	ClassDB::bind_method(D_METHOD("take", "at", "bytes"), &YardHost::take);
	ClassDB::bind_method(D_METHOD("take_floats", "at", "many"), &YardHost::take_floats);
	ClassDB::bind_method(D_METHOD("draw", "at", "width", "height"), &YardHost::draw);
	ClassDB::bind_method(D_METHOD("prepare"), &YardHost::prepare);
	ClassDB::bind_method(D_METHOD("post", "at"), &YardHost::post);
	ClassDB::bind_method(D_METHOD("wait", "at", "seconds"), &YardHost::wait);
	ClassDB::bind_method(D_METHOD("split"), &YardHost::split);
	ClassDB::bind_method(D_METHOD("aside"), &YardHost::aside);
	ClassDB::bind_method(D_METHOD("join"), &YardHost::join);
	ClassDB::bind_method(D_METHOD("leave", "code"), &YardHost::leave);
	ClassDB::bind_method(D_METHOD("finish", "code"), &YardHost::finish);
	ClassDB::bind_method(D_METHOD("wall"), &YardHost::wall);
}
