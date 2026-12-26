#pragma once
// What a game needs from outside: one block of shared memory with the brain, two-way signals, and copies of the running moment.
#include "core/object/class_db.h"
#include "core/object/object.h"
#include "core/variant/variant.h"

class YardHost : public Object {
	GDCLASS(YardHost, Object);

	uint8_t *mem = nullptr;
	int64_t size = 0;
	int kids = 0;

protected:
	static void _bind_methods();

public:
	void look_at_oneself(bool p_on);
	bool open(const String &p_name, int64_t p_bytes); // shared memory made by the brain's side (/dev/shm)
	void put(int64_t p_at, const PackedByteArray &p_what);
	void put_floats(int64_t p_at, const PackedFloat32Array &p_what);
	PackedByteArray take(int64_t p_at, int64_t p_bytes) const;
	PackedFloat32Array take_floats(int64_t p_at, int64_t p_many) const;
	double draw(int64_t p_at, int p_width, int p_height); // the picture of this moment, three bytes a dot from the top, and the seconds of processor time it took
	void prepare(); // the world of this game is built and stays: all that later pictures of its copies need is made ready
	void post(int64_t p_at); // a semaphore living at this place of the block
	bool wait(int64_t p_at, double p_seconds);
	int split(); // a copy of the whole running game: 0 in the copy, its number in the original
	int aside(); // a copy that thinks something over while the original goes on; nobody waits for it
	void join(); // until every copy is gone
	void leave(int p_code); // end this copy at once
	void finish(int p_code);
	double wall() const;
};
