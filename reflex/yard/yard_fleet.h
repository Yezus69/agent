#pragma once
// One game of a fleet in lock step (yard_shm.h): a pad comes in; a picture, the truth and the words of the moment go out.
#include "core/object/class_db.h"
#include "core/object/object.h"
#include "core/templates/local_vector.h"
#include "core/variant/variant.h"

struct RlShmHead;
struct YardSlot;
struct YardPage;
struct YardSleeper;
struct YardPad;
struct YardNames;

class YardFleet : public Object {
	GDCLASS(YardFleet, Object);

	RlShmHead *head = nullptr;
	YardSlot *slots = nullptr, *slot = nullptr;
	YardPage *pages = nullptr, *page = nullptr;
	YardSleeper *sleepers = nullptr;
	const YardPad *script = nullptr;
	uint32_t seen = 0, life = 0, unseen = 0;
	int64_t due = 0; // nanoseconds
	int driver = 0;
	bool playing = false;
	struct Named {
		ObjectID node;
		int name;
		AABB box; // where it is, as the node lies
		bool upright; // the box is in metres and stands, however the node lies
	};
	YardNames *lists = nullptr, *list = nullptr;
	LocalVector<char> names; // of this life, a line for each
	int many = 0; // names
	bool told = false; // they stand in the list
	LocalVector<Named> things;
	int wanted = 0; // the name of the thing that is wanted now

	void wait(uint32_t *p_word, uint32_t p_value);
	void tell_names();

protected:
	static void _bind_methods();

public:
	Dictionary open(const String &p_file); // -> {"bytes", "frames", "width", "height", "n", "names": whether anybody wants to know them}
	PackedInt32Array sleep(int p_place); // only copies come back from it, each with its [slot, seed, hard, whether this very moment is drawn]
	void tell(const PackedFloat32Array &p_truth);
	void say(const String &p_wish);
	void score(const PackedFloat32Array &p_score);
	void forget(); // a new life: nothing has a name
	int name(const String &p_name); // a new one -> its number, 0: there is no room for it
	void thing(Object *p_node, int p_name, const AABB &p_box, bool p_upright);
	void seek(int p_wanted); // the next picture is to show where they all are, above all what has this name
	void found(int64_t p_chance); // tells of some that it shows, and of one that it does not
	PackedInt32Array turn(); // -> [0, stick x, y, look x, y, buttons, how late, drawn or not], or in a copy that is to sleep [1, its place]
	PackedInt32Array beat(); // instead of turn, for a game that goes by the clock: shows its picture, sleeps until the next thirtieth of a second and takes the newest pad
};
