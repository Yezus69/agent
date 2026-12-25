extends "res://yard/game.gd"
## NIGHT HOUSE. The storm shut the door behind you. Four fuses, hidden differently every night, bring back the power for the lift; the lift leads to the key; the key to the way out.
## The Warden walks its rounds, listens, sees light, searches, learns where you hide.
## plan.gd draws the manor, raise.gd builds it, rooms.gd furnishes it, things.gd is all one can handle, me.gd the visitor, hunter.gd the Warden, screen.gd what is written on the picture.

const Plan := preload("plan.gd")
const Raise := preload("raise.gd")
const Rooms := preload("rooms.gd")
const Things := preload("things.gd")
const Door := preload("door.gd")
const Me := preload("me.gd")
const Hunter := preload("hunter.gd")
const Screen := preload("screen.gd")
const Heap := preload("heap.gd")
const Mats := preload("mats.gd")
const COLOURS := [Color(0.95, 0.2, 0.13), Color(0.2, 0.46, 1.0), Color(0.22, 0.82, 0.3), Color(1.0, 0.76, 0.12)]

var plan: Plan
var house: Raise
var rooms: Rooms
var things: Things
var me: Me
var hunter: Hunter
var screen: Screen
var note := {}
var box := {}
var lift := {}
var iron := {}
var fuses := {}
var caches := []
var aim := -1  # which hiding place one goes for now
var pocket := []  # fuses carried, in the order they were found
var set_in := 0
var bulbs := 3
var bottles := 1
var keys := {}
var tools := {}
var power := false
var has_map := false
var caught_times := 0
var uses := []
var doors := []
var hidings := []
var lamps := []
var loose_ones := []
var chests := []
var safes := []
var stoves := []
var baths := []
var bucket := {}
var wax := {}
var secrets := []
var memos := {}
var told := {}
var been := {}  # rooms one has stood in
var creaks := []  # {l, box}
var round_places := []
var shaft := {}
var shown := {}  # room -> what is only drawn when it can be seen
var prompt := ""
var near_use := false
var turning := 0.0
var lift_say := ""
var dark := 1.0
var dark_to := 0.0
var dark_say := []
var clock := 0.0
var eye_at := Vector3.ZERO
var carried: RigidBody3D
var out := false
var front: Door
var front_open := false
var _movers := []
var _turners := []
var _flames := []
var _waking := 0.0
var _at_hand = null
var _bottles := []
var _pushed := 0.0
var _trips := {}
var _env: Environment
var _moon: DirectionalLight3D
var _bolt: DirectionalLight3D
var _next_bolt := 9.0
var _storm := false
var _creaked := 0
var _q := RandomNumberGenerator.new()
var _count := 0
var _flashed := 0.0
var _hidden_for := 0.0
var _choice := []


func about() -> Dictionary:
	return {
		"title": "Night House",
		"manual": "You came in from the storm, and the front door fell shut. The old manor has no power: find the four fuses. The note on the hall table says where they are, and signs in their colours are painted beside the right doors. Put each fuse into the socket of its colour in the fuse room in the cellar and pull the lever. Then the lift runs: up to the master's room lies the iron key of the front door. Out!\nYou are not alone. The Warden walks through the house with a lantern. It hears running, creaking boards, slamming doors and breaking glass, it sees light and whoever stands in it. Push the stick a little to walk softly. Hide in wardrobes and under beds, bolt a door, throw a bottle to lure it away, or flash the camera in its face: that lames it for a moment, but you have few bulbs. Caught three times, you stay for ever.",
		"buttons": {"x": "use, open, take, read, put down; every press turns a dial by one, resting on the right number makes it click", "r": "run (loud, and breath runs out)", "zl": "crouch, or hold your breath in a hiding place", "zr": "flash the camera", "y": "throw a bottle", "b": "torch on and off", "l": "bolt or unbolt a door"},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 8,
	}


# ==== building ===============================================================================================================
func build(r: RandomNumberGenerator) -> void:
	Mats.current(false)
	plan = Plan.new(r, Yard.hard)
	plan.lay()
	_q.seed = r.randi()
	var luck := r.randi()
	house = Raise.new(plan, self, luck)
	rooms = Rooms.new(self, r, luck + 1)
	things = Things.new(self, rooms, r)
	for m in plan.rooms:
		if not Heap.blind:
			var n := Node3D.new()
			n.name = "Room%d" % m.id
			add_child(n)
			shown[m.id] = n
		m.candles = m.kind == "room" and r.randf() < lerpf(0.5, 0.25, Yard.hard)
	_hide_ways(r)
	for m in plan.rooms:
		rooms.prepare(m)
	house.raise()
	_shaft()
	screen = Screen.new(self)
	add_child(screen)
	me = Me.new(self)
	hunter = Hunter.new(self)
	_choose(r)
	for m in plan.rooms:
		if m.kind in ["room", "hall", "corridor", "landing"]:
			_fill_room(m, r)
	for d in plan.doors:
		if d.kind in ["door", "front"]:
			var bolt: bool = d.kind == "door" and plan.rooms[d.b].use in ["bathroom", "bedroom", "study", "nursery", "servants", "linen"] and r.randf() < 0.8
			var n := Door.new(self, d, r.randi())
			if bolt:
				n.bolt_side = n.side(Vector3(plan.rooms[d.b].hub.x, 0, plan.rooms[d.b].hub.z) if d.b >= 0 else Vector3.ZERO)
			d.leaf = n
			add_child(n)
			doors.append(n)
			if d.kind == "front":
				front = n
			else:
				Yard.thing(n, "door", {"use": true, "size": Vector3(d.w, d.h, 0.2)})
				if r.randf() < 0.22 and d.lock == "" and not bolt:
					n.angle = r.randf_range(0.9, 1.6) * (1 if r.randf() < 0.5 else -1)
					n.latched = false
					n.rotation.y = n.base + n.angle
	front.d.lock = "iron key"
	things.use(Vector3(front.d.x, 1.1, front.d.z - 0.12), plan.hall, func(): return "" if front_open else ("Unlock the front door" if keys.has("iron key") else "Locked. The iron key is missing"), _unlock_front)
	Yard.thing(front, "front door", {"use": true, "good": true, "size": Vector3(1.5, 2.45, 0.2)})
	things.lift()
	_creaks(r)
	_places()
	_paint_ways()
	_outside(r)
	# the visitor stands behind the front door, looking into the hall
	add_child(me)
	Yard.me = me
	Yard.tall = Me.TALL
	me.put(Vector3(front.d.x, 0.02, front.d.z - 1.3), 0.0)
	me.tilt = 0.0
	_whole = Yard.spots
	for k in _whole:
		var s: Dictionary = _whole[k]
		s.rooms = [plan.room_at(s.pos).get("id", -1)]
		if k.begins_with("d"):
			var d: Dictionary = plan.doors[int(k.substr(1))]
			s.rooms = [d.a, d.b] if d.kind != "secret" else [plan.closet.id]
			if d.kind in ["door", "arch"]:
				s.ax = d.ax
				s.half = d.w / 2 - 0.22
		s.sees = s.rooms.duplicate()  # the rooms from which one can make straight for it
		if k.begins_with("d"):
			s.sees = [plan.doors[int(k.substr(1))].a, plan.doors[int(k.substr(1))].b]
		elif k.begins_with("lift"):
			s.sees.append(plan.corridors[int(k.substr(4))].id if k != "lift4" else plan.master.id)
	hunter.learn()
	Yard.spots = {}  # from now on see wants()
	add_child(hunter)
	var far := 0.0
	var best := Vector3.ZERO
	for q in round_places:
		var d: float = (q as Vector3).distance_to(me.position) + r.randf() * 8.0
		if d > far:
			far = d
			best = q
	hunter.put(best)
	hunter.asleep = lerpf(35.0, 12.0, Yard.hard)
	Yard.thing(hunter, "Warden", {"hurts": true, "size": Vector3(0.7, 1.95, 0.7)})
	for m in plan.rooms:
		m.erase("walls")
	_cull()


## The bookcases that lead into the hidden shaft: on the ground floor and on one or two others.
func _hide_ways(r: RandomNumberGenerator) -> void:
	for m in plan.rooms:
		if m.kind == "hall" or m.kind == "closet":
			continue
	var c: Dictionary = plan.closet
	var ls := []
	for l in [1, 2, 3]:
		if c.beside[l] >= 0:
			ls.append(l)
	if ls.size() < 2:
		return
	while ls.size() > 2:
		ls.remove_at(1 + r.randi() % (ls.size() - 1))
	for l in ls:
		secrets.append(things.secret(l, plan.rooms[c.beside[l]]))


func _shaft() -> void:
	for s in secrets:
		things.secret_look(s)
	var h := house.hole
	var ls := [0, 1, 2, 3]
	shaft = {"x": house.ladder.x, "z": house.ladder.z + 0.36, "off": h.end.y + 0.34, "floors": ls.map(func(l): return Plan.level(l))}
	if h.size.x > 0:  # rails round the holes that nobody falls in by a careless step
		for l in range(1, 4):
			rooms.lamp("sconce", Transform3D(Basis(Vector3.UP, PI), Vector3(plan.closet.rects[0].position.x + 1.0, Plan.level(l) + 1.8, plan.north - 2 - 0.13)), {"l": l, "id": plan.closet.id})


## Draw four of the eight ways to hide a fuse; places far from each other, on several floors.
func _choose(r: RandomNumberGenerator) -> void:
	things.note(plan.hall)
	things.fuse_box(plan.fuse_room)
	things.master_key(plan.master)
	var free := plan.rooms.filter(func(m): return m.kind == "room" and m.use not in ["master", "fuses"] and not secrets.any(func(s): return s.room.id == m.id))
	var by := func(uses_: Array) -> Array:
		return free.filter(func(m): return m.use in uses_ and not m.get("cache", false))
	var mixed := func(a: Array) -> Array:
		var o := a.duplicate()
		for k in range(o.size() - 1, 0, -1):
			var j := r.randi() % (k + 1)
			var t = o[k]
			o[k] = o[j]
			o[j] = t
		return o
	var close := func(a: Array, to: Dictionary) -> Array:  # the easier, the nearer lies what belongs together
		var o: Array = a.map(func(m): return [m, (absf(m.l - to.l) * 9.0 + Vector2(m.hub.x - to.hub.x, m.hub.z - to.hub.z).length()) * (1.0 - Yard.hard) + r.randf() * (26.0 + 16.0 * Yard.hard)])
		o.sort_custom(func(x, y): return x[1] < y[1])
		return o.map(func(x): return x[0])
	var heart: Dictionary = plan.corridors[Plan.FIRST]
	var first: Array = mixed.call(["wax", "fire"])
	var second: Array = mixed.call(["locked", "boards", "safe"])
	var third: Array = mixed.call(["drawer", "bath", "shaft"])
	var order: Array = first.slice(0, 1) + second.slice(0, 1) + third.slice(0, 1)
	order += mixed.call(third.slice(1) + second.slice(1) + (first.slice(1) if Yard.hard > 0.3 else []))
	order += ["drawer", "drawer", "safe", "drawer", "drawer"]
	var i := 0
	var colours: Array = mixed.call([0, 1, 2, 3])
	for way in order:
		if i == 4:
			break
		var o := {}
		var k: int = colours[i]
		match way:
			"drawer":
				for m in close.call(by.call(["bedroom", "nursery", "study", "sewing", "servants", "music", "drawing", "dining", "trophies"]), heart):
					o = things.in_drawer(k, m)
					if o:
						break
			"bath":
				for m in by.call(["bathroom"]):
					o = things.bath(k, m)
					if o:
						break
			"wax":
				var kitchen: Array = by.call(["kitchen"]) + free.filter(func(m): return m.use == "kitchen" and m.get("cache", false))
				if kitchen:
					for m in close.call(by.call(["cold", "pantry", "wine", "workshop", "sewing", "servants", "linen", "attic"]), kitchen[0]):
						o = things.wax(k, m, kitchen[0])
						if o:
							break
			"fire":
				var wet: Array = free.filter(func(m): return m.use in ["kitchen", "bathroom", "cold"])
				for m in close.call(by.call(["drawing", "dining", "music", "study", "trophies", "bedroom"]), heart):
					if wet:
						o = things.fire(k, m, close.call(wet, m)[0])
					if o:
						break
			"locked":
				for m in close.call(by.call(["trophies", "study", "sewing", "music", "bedroom", "servants", "linen", "nursery"]), heart):
					if m.doors.size() > 2 or m.get("keeps", false):  # what opens something else must not lie behind this lock
						continue
					o = things.locked(k, m, close.call(free.filter(func(e): return e.id != m.id and e.use in ["kitchen", "servants", "cloaks", "pantry", "workshop", "study", "dining"] and not e.doors.any(func(d): return d.lock != "")), m))
					if o:
						break
			"safe":
				for m in close.call(by.call(["study", "bedroom", "drawing", "dining", "music", "trophies"]), heart):
					o = things.safe(k, m, close.call(free.filter(func(e): return e.id != m.id and e.style.wall == "paper" and not e.doors.any(func(d): return d.lock != "")), m))
					if o:
						break
			"boards":
				for m in close.call(by.call(["attic", "servants", "sewing", "wine", "cold", "linen", "boiler", "nursery"]), heart):
					o = things.boarded(k, m, close.call(free.filter(func(e): return e.id != m.id and e.use in ["workshop", "boiler", "cold", "wine", "pantry", "servants"] and not e.doors.any(func(d): return d.lock != "")), m))
					if o:
						break
			"shaft":
				if secrets.size() == 2:
					var a := r.randi() % 2
					o = things.hidden(k, secrets[a], secrets[1 - a].l)
		if o:
			o.room.cache = true
			caches.append(o)
			i += 1
	if i < 4:
		push_error("only %d fuses could be hidden" % i)


func _fill_room(m: Dictionary, r: RandomNumberGenerator) -> void:
	if m.use == "kitchen":
		things.stove(m)
	var locked: bool = m.doors.any(func(d): return d.lock != "")
	if m.kind == "room" and not locked:
		if m.use == "bathroom" and not m.get("cache", false):
			var o: Dictionary = rooms.place(m, rooms.size("tub"), "wall", {"tries": 40})
			if o:
				rooms.fixed("tub", o.at, m)
		if m.use in ["bedroom"]:
			things.bed(m)
		elif m.use in ["nursery", "servants"] or m.use == "attic" and r.randf() < 0.5:
			things.bed(m, "iron bed")
		var want: float = {"bedroom": 0.6, "nursery": 0.7, "servants": 0.7, "sewing": 0.6, "cloaks": 0.9, "linen": 0.8, "trophies": 0.4, "study": 0.4, "music": 0.35, "drawing": 0.35, "dining": 0.3, "library": 0.3, "attic": 0.7, "workshop": 0.6, "boiler": 0.6, "cold": 0.5, "wine": 0.5, "kitchen": 0.3}.get(m.use, 0.0)
		if r.randf() < want:
			things.wardrobe(m)
		if m.use in ["bedroom", "study", "sewing", "nursery", "servants", "drawing", "dining", "music", "attic", "workshop"] and r.randf() < 0.5:
			var inside := ["", "", ""]
			for k in 3:
				if r.randf() < 0.45:
					inside[k] = ["bulb", "bandage", "bottle"][r.randi() % 3]
			things.drawers(m, inside)
	if m.kind == "hall":
		things.wardrobe(m)
	rooms.furnish(m)
	rooms.lights(m)
	if m.use in ["wine", "kitchen", "pantry", "dining", "cold", "drawing", "attic"] and not locked and r.randf() < 0.75:
		var o: Dictionary = rooms.place(m, Vector3(0.3, 0.3, 0.3), "wall", {"used": true})
		if o:
			things.small("bottle", (o.at as Transform3D).origin, m)
	rooms.pictures(m)
	if m.kind == "corridor" and m.l in [1, 2, 3] and not Heap.blind:  # a long runner
		for i in m.rects.size():
			var z := plan.inside(m, i)
			var c := z.get_center()
			rooms.rug(m, c, Vector2(z.size.x - 1.6, 1.05) if z.size.x > z.size.y else Vector2(1.05, z.size.y - 1.2), 0.0, (house.q.seed + m.l) % 4)
	if m.kind == "hall":
		rooms.rug(m, Vector2(m.hub.x, m.hub.z + 0.3), Vector2(3.0, 3.8), 0.0, 0)


## Loose boards that creak: darker, raised at one edge, in the corridors.
func _creaks(r: RandomNumberGenerator) -> void:
	for l in range(1, 5):
		var m: Dictionary = plan.corridors[l]
		var n := roundi(1 + 3 * Yard.hard)
		for i in n:
			var z := plan.inside(m, r.randi() % m.rects.size()).grow(-0.4)
			var c := Vector2(r.randf_range(z.position.x, z.end.x), r.randf_range(z.position.y, z.end.y))
			var b := Rect2(c - Vector2(0.55, 0.3), Vector2(1.1, 0.6))
			creaks.append({"l": l, "box": b, "say": 0.0})
			if Heap.blind:
				continue
			var h := Heap.new()
			for k in 3:
				h.t = Transform3D(Basis(Vector3.RIGHT, 0.05 * (k - 1)), Vector3(c.x + 0.05 * (k - 1), Plan.level(l) + 0.016, c.y + 0.2 * (k - 1)))
				h.block("boards", Vector3.ZERO, Vector3(1.05, 0.03, 0.185), 0.006, Color(0.78, 0.62, 0.48))
			show_in(m, h.node(Mats.of))


## Things that know each other would never be let go: cut them apart at the end.
func _exit_tree() -> void:
	for a in [plan.rooms, plan.doors, stoves, safes, baths, hidings, lamps, secrets, caches, chests, creaks]:
		for d in a:
			d.clear()
		a.clear()
	for f in fuses.values():
		f.clear()
	for d in [plan.closet, plan.hall, plan.well, plan.lift, plan.master, plan.fuse_room, plan.front, wax, bucket, box, lift, note, iron, fuses, shown, shaft]:
		d.clear()
	plan.corridors.clear()


# ---- places and ways -----------------------------------------------------------------------------------------------------------
func _places() -> void:
	for m in plan.rooms:
		if m.kind in ["room", "hall", "landing"]:
			Yard.spot("r%d" % m.id, m.hub, 1.0)
			if m.use != "master" and not m.doors.any(func(d): return d.lock != ""):
				round_places.append(m.hub)
	for d in plan.doors:
		if d.kind in ["door", "arch", "secret"]:
			Yard.spot("d%d" % d.id, Vector3(d.x, Plan.level(d.l), d.z), 0.42 if d.kind != "arch" else 0.8)
	var out_at := Vector3(front.d.x, -0.1, front.d.z + 1.7)
	Yard.spot("front", Vector3(front.d.x, 0, front.d.z - 0.7), 0.8)
	Yard.spot("out", out_at, 0.8)
	Yard.road("r%d" % plan.hall.id, "front")
	Yard.road("front", "out", "door", func(): return front_open)
	var shut_room := -1
	for c in caches:
		if c.kind == "locked":
			shut_room = c.room.id
	for d in plan.doors:
		if d.kind not in ["door", "arch", "secret"]:
			continue
		var way := "door" if d.kind == "door" else ("walk" if d.kind == "arch" else "secret")
		var open := Callable()
		if d.lock != "":
			open = func(): return d.lock == "" or keys.has(d.lock)
		if d.kind == "secret":
			var s: Dictionary = secrets.filter(func(x): return x.d == d)[0]
			open = func(): return s.open
		for id in [d.a, d.b]:
			var m: Dictionary = plan.rooms[id]
			if m.kind in ["room", "hall", "landing"]:  # one can always walk up to it
				Yard.road("d%d" % d.id, "r%d" % id, way, open if d.lock and id == shut_room else Callable())
	for l in 4:
		_line(plan.corridors[l], l)
	# the attic: the landing reaches its doors by itself
	# back stairs
	var w: Rect2i = plan.well.rects[0]
	var x0 := w.position.x + 0.12 + 0.64
	var x1 := w.end.x - 0.12 - 0.64
	var arch := {}
	for d in plan.doors:
		if d.kind == "arch" and d.b == plan.well.id:
			arch[d.l] = "d%d" % d.id
	var z := plan.north - 0.62
	for l in 5:
		var y := Plan.level(l)
		if l < 4:
			Yard.spot("s%da" % l, Vector3(x0, y, z), 0.6)
			Yard.spot("s%db" % l, Vector3(x0, y + Plan.H / 2, 0.68), 0.7)
			Yard.spot("s%dc" % l, Vector3(x1, y + Plan.H / 2, 0.68), 0.7)
			Yard.road(arch[l], "s%da" % l)
			Yard.road("s%da" % l, "s%db" % l)
			Yard.road("s%db" % l, "s%dc" % l)
		if l > 0:
			Yard.spot("s%dd" % (l - 1), Vector3(x1, y, z), 0.6)
			Yard.road("s%dc" % (l - 1), "s%dd" % (l - 1))
			Yard.road(arch[l], "s%dd" % (l - 1))
			if l < 4:
				Yard.road("s%da" % l, "s%dd" % (l - 1))
	# great stairs
	var s := plan.stair
	var cx := s.get_center().x
	Yard.spot("g0", Vector3(cx, 0, s.end.y + 0.65), 0.9)
	Yard.road("g0", _on_line(2, Vector3(cx, Plan.H, plan.north + 1.0)))  # places too close to each other hold the teacher fast
	Yard.road("g0", "r%d" % plan.hall.id)
	# the hidden shaft
	if secrets:
		for q in secrets:
			var y := Plan.level(q.l)
			Yard.spot("h%d" % q.l, Vector3(shaft.x, y, q.z), 0.6)
			Yard.spot("k%d" % q.l, Vector3(shaft.x, y, shaft.z - 0.42), 0.75)
			Yard.road("h%d" % q.l, "k%d" % q.l, "climb")
			Yard.road("h%d" % q.l, "d%d" % q.d.id, "secret", func(): return q.open or in_shaft())  # from inside one pushes the wall aside
		for l in range(1, 4):  # the ladder passes every floor
			if not Yard.spots.has("k%d" % l):
				Yard.spot("k%d" % l, Vector3(shaft.x, Plan.level(l), shaft.z - 0.42), 0.75)
			if l > 1:
				Yard.road("k%d" % (l - 1), "k%d" % l, "climb")
	# the lift
	for l in 5:
		Yard.spot("lift%d" % l, Vector3(lift.mid.x, Plan.level(l), lift.mid.y), 0.7)
		var there := _on_line(l, Vector3(lift.mid.x, Plan.level(l), plan.north + 1.0)) if l < 4 else "before the lift"
		if l == 4:
			Yard.spot(there, Vector3(lift.mid.x, Plan.level(l), plan.north + 1.0), 0.7)
			Yard.road(there, "r%d" % plan.master.id)
		Yard.road(there, "lift%d" % l, "lift", func(): return power and lift.level == l and not lift.moving)
	Yard.road("lift0", "lift4", "ride", func(): return power)


var _lines := {}  # floor -> [[name, x or z ...]]


## The middle line of a corridor with a place before every door; no two of them close together.
func _line(m: Dictionary, l: int) -> void:
	_lines[l] = []
	var main: Rect2i = m.rects[0]
	var z := main.position.y + 1.0
	var xs := []
	var must := []
	if l == 2:
		must.append(plan.stair.get_center().x)
	must.append(lift_x())
	for d in m.doors:
		if d.l == l and d.ax == 0 and (absf(d.z - main.position.y) < 0.1 or absf(d.z - main.end.y) < 0.1):
			(must if d.kind == "arch" else xs).append(clampf(d.x, main.position.x + 0.7, main.end.x - 0.7))
	var joins := []
	for i in range(1, m.rects.size()):
		var q: Rect2i = m.rects[i]
		joins.append([i, q.position.x + q.size.x / 2.0])
		must.append(joins[-1][1])
	_string(l, must, xs, func(t): return Vector3(t, Plan.level(l), z), m)
	for j in joins:
		var q: Rect2i = m.rects[j[0]]
		var zs := []
		for d in m.doors:
			if d.l == l and d.ax == 1 and absf(d.x - j[1]) < 1.1 and d.z > q.position.y and d.z < q.end.y and absf(d.z - z) > 0.9:
				zs.append(d.z)
		zs.append(q.end.y - 0.8)
		_string(l, [], zs, func(t): return Vector3(j[1], Plan.level(l), t), m, _on_line(l, Vector3(j[1], Plan.level(l), z)), z)


func lift_x() -> float:
	return plan.lift.rects[0].position.x + 1.0


func _string(l: int, must: Array, some: Array, place: Callable, m: Dictionary, from := "", from_t := 0.0) -> void:
	var ts := []
	for t in must + some:
		if ts.all(func(o): return absf(o - t) >= 1.0) and (from == "" or absf(t - from_t) > 1.0):
			ts.append(t)
	ts.sort()
	var last := from
	var was := from_t
	var names := []
	for t in ts:
		if last and t - was > 9.0:
			var mid := "c%d_%d" % [l, _lines[l].size()]
			Yard.spot(mid, place.call((t + was) / 2), 1.0)
			_lines[l].append(mid)
			Yard.road(last, mid)
			last = mid
		var k := "c%d_%d" % [l, _lines[l].size()]
		Yard.spot(k, place.call(t), 1.0)
		_lines[l].append(k)
		names.append(k)
		if last:
			Yard.road(last, k)
		last = k
		was = t
		if round_places.all(func(p): return (p as Vector3).distance_to(place.call(t)) > 5.0):
			round_places.append(place.call(t))
	if from:
		names.append(from)
	for d in m.doors:
		if d.l != l or d.kind == "lift":
			continue
		var at := Vector3(d.x, Plan.level(l), d.z)
		var best := ""
		var far := 1.6
		for k in names:
			var q: Vector3 = Yard.spots[k].pos
			if q.distance_to(at) < far:
				far = q.distance_to(at)
				best = k
		if best and not Yard.spots["d%d" % d.id].roads.any(func(e): return e.to == best):
			Yard.road("d%d" % d.id, best, "door" if d.kind == "door" else "walk")


func _on_line(l: int, p: Vector3) -> String:
	var best := ""
	var far := 1e9
	for k in _lines[l]:
		var d: float = Yard.spots[k].pos.distance_to(p)
		if d < far:
			far = d
			best = k
	return best


# ---- signs on the walls --------------------------------------------------------------------------------------------------------
func _paint_ways() -> void:
	if Heap.blind:
		return
	for c in caches:
		var m: Dictionary = c.room
		for d in m.doors:
			if d.kind != "door" or plan.rooms[d.a].kind not in ["corridor", "hall", "landing"]:
				continue
			var n := -rooms.inward(d, m)
			var along := Vector3(1, 0, 0) if d.ax == 0 else Vector3(0, 0, 1)
			for s in [1.0, -1.0]:
				var at: Vector3 = Vector3(d.x, Plan.level(d.l) + 1.62, d.z) + along * s * 0.95 + n * (Plan.THICK / 2 + 0.004)
				var cell := plan.at(d.l, floori(at.x + n.x * 0.3), floori(at.z + n.z * 0.3))
				var back := plan.at(d.l, floori(at.x - n.x * 0.5), floori(at.z - n.z * 0.5))
				if cell == d.a and back != d.a and not plan.doors.any(func(o): return o.l == d.l and o.id != d.id and Vector2(o.x - at.x, o.z - at.z).length() < o.w / 2 + 0.4):
					rooms.sign_(at, n, 0, COLOURS[c.i], 0.5)
					break
	# arrows beside the back stairs and at the head and foot of the great ones
	var w: Rect2i = plan.well.rects[0]
	for l in 4:
		var side: float = w.position.x - 0.42 if plan.at(l, w.position.x - 1, plan.north) == plan.corridors[l].id and plan.at(l, w.position.x - 1, plan.north - 1) >= 0 else w.end.x + 0.3
		if plan.doors.any(func(o): return o.l == l and o.kind == "door" and absf(o.x - side) < 0.75 and absf(o.z - plan.north) < 0.1):
			side = w.end.x + 0.3
		var k := 0
		for c in caches:
			var h: Vector3 = c.room.hub
			var turn := PI / 2 if c.room.l > l else (-PI / 2 if c.room.l < l else (0.0 if h.x > side else PI))
			rooms.sign_(Vector3(side, Plan.level(l) + 2.0 - 0.34 * k, plan.north + Plan.THICK / 2 + 0.004), Vector3(0, 0, 1), 1, COLOURS[c.i], 0.32, turn)
			k += 1


## The ground outside, with a hole where the house stands: its cellar is deeper.
func _lawn() -> ArrayMesh:
	var parts := [Rect2(-70, -70, 140 + plan.gw, 70), Rect2(-70, plan.gd, 140 + plan.gw, 70), Rect2(-70, 0, 70, plan.gd), Rect2(plan.gw, 0, 70, plan.gd)]
	for z in plan.gd:
		var x0 := 0
		for x in plan.gw + 1:
			if x == plan.gw or plan.at(Plan.GROUND, x, z) >= 0:
				if x > x0:
					parts.append(Rect2(x0, z, x - x0, 1))
				x0 = x + 1
	var v := PackedVector3Array()
	var n := PackedVector3Array()
	var t := PackedFloat32Array()
	var u := PackedVector2Array()
	for q in parts:
		for c in [Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 0), Vector2(1, 1), Vector2(0, 1)]:
			var p: Vector2 = q.position + q.size * c
			v.append(Vector3(p.x, 0, p.y))
			n.append(Vector3.UP)
			u.append(p / 3.0)
			t.append_array([1.0, 0.0, 0.0, 1.0])
	var a := []
	a.resize(Mesh.ARRAY_MAX)
	a[Mesh.ARRAY_VERTEX] = v
	a[Mesh.ARRAY_NORMAL] = n
	a[Mesh.ARRAY_TANGENT] = t
	a[Mesh.ARRAY_TEX_UV] = u
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
	return m


# ---- outside --------------------------------------------------------------------------------------------------------------------
func _outside(r: RandomNumberGenerator) -> void:
	var b := StaticBody3D.new()  # the ground
	b.collision_layer = 1
	var c := CollisionShape3D.new()
	var s := BoxShape3D.new()
	s.size = Vector3(120, 1, 60)
	c.shape = s
	c.position = Vector3(plan.gw / 2.0, -0.85, plan.deep + 30.2)
	b.add_child(c)
	for i in 3:  # steps before the door
		var q := CollisionShape3D.new()
		var t := BoxShape3D.new()
		t.size = Vector3(3.2, 0.12, 1.4 - 0.3 * i + 0.4)
		q.shape = t
		q.position = Vector3(front.d.x, -0.3 + 0.12 * i, front.d.z + 0.12 + t.size.z / 2)
		b.add_child(q)
	add_child(b)
	_storm = r.randf() < 0.5
	var az := deg_to_rad(r.randf_range(-50, 50))
	var high := deg_to_rad(r.randf_range(26, 38))
	if Heap.blind:
		return
	_env = Environment.new()
	var we := WorldEnvironment.new()
	we.environment = _env
	add_child(we)
	_env.background_mode = Environment.BG_SKY
	_env.sky = Lib.sky(["night/moonlit_golf", "night/dikhololo_night", "pure/qwantani_night_puresky"][_q.randi() % 3])
	_env.background_energy_multiplier = 0.35
	_env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	_env.ambient_light_color = Color(0.4, 0.5, 0.72)
	_env.ambient_light_energy = 1.05
	_env.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED
	_env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	_env.tonemap_exposure = 1.55
	_env.tonemap_white = 5.0
	_env.ssao_enabled = true
	_env.ssao_radius = 0.7
	_env.ssao_intensity = 2.2
	_env.ssao_light_affect = 0.15
	_env.glow_enabled = true
	_env.glow_intensity = 0.55
	_env.glow_bloom = 0.04
	_env.glow_hdr_threshold = 1.1
	_env.glow_blend_mode = Environment.GLOW_BLEND_MODE_SCREEN
	_env.volumetric_fog_enabled = true
	_env.volumetric_fog_density = 0.016
	_env.volumetric_fog_albedo = Color(0.75, 0.8, 0.95)
	_env.volumetric_fog_length = 26.0
	_env.volumetric_fog_ambient_inject = 0.12
	_env.volumetric_fog_temporal_reprojection_enabled = false
	_env.adjustment_enabled = true
	_env.adjustment_contrast = 1.06
	_env.adjustment_saturation = 0.9
	_moon = DirectionalLight3D.new()
	_moon.light_color = Color(0.62, 0.74, 1.0)
	_moon.light_energy = 2.6 if not _storm else 1.6
	_moon.shadow_enabled = true
	_moon.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	_moon.directional_shadow_max_distance = 32.0
	_moon.light_volumetric_fog_energy = 2.4
	_moon.shadow_bias = 0.06
	var from := Vector3(sin(az) * cos(high), sin(high), cos(az) * cos(high))
	_moon.look_at_from_position(from, Vector3.ZERO)
	add_child(_moon)
	_bolt = DirectionalLight3D.new()
	_bolt.light_color = Color(0.8, 0.88, 1.0)
	_bolt.light_energy = 0.0
	_bolt.visible = false
	_bolt.shadow_enabled = true
	_bolt.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	_bolt.directional_shadow_max_distance = 30.0
	_bolt.look_at_from_position(Vector3(-from.x + 0.3, from.y * 0.7, from.z * 0.6 - 0.9), Vector3.ZERO)
	add_child(_bolt)
	var g := MeshInstance3D.new()
	g.mesh = _lawn()
	g.material_override = Lib.surface("grass", null, 3.0)
	g.position.y = -0.36
	g.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(g)
	var h := Heap.new()
	for i in 3:
		h.block("stone", Vector3(front.d.x, -0.3 + 0.12 * i, front.d.z + 0.12 + (1.8 - 0.3 * i) / 2), Vector3(3.2, 0.12, 1.8 - 0.3 * i), 0.015, Color(0.8, 0.8, 0.8))
	h.quad("f_stone", Vector3(front.d.x - 1.1, -0.345, front.d.z + 40), Vector3(front.d.x + 1.1, -0.345, front.d.z + 40), Vector3(front.d.x + 1.1, -0.345, front.d.z + 1), Vector3(front.d.x - 1.1, -0.345, front.d.z + 1), Vector3.UP, Color(0.8, 0.8, 0.8))
	add_child(h.node(Mats.of))
	for i in 16:
		var a := TAU * i / 16 + _q.randf_range(-0.15, 0.15)
		var far := _q.randf_range(13, 26)
		var t := Lib.make(["nature/fir_tree_01", "nature/fir_sapling_medium", "nature/pine_tree_01"][_q.randi() % 3] if false else _tree(), _q.randf_range(7, 13))
		t.position = Vector3(plan.gw / 2.0 + cos(a) * (plan.gw / 2.0 + far * 0.7), -0.4, plan.gd / 2.0 + sin(a) * (plan.gd / 2.0 + far * 0.7))
		t.rotation.y = _q.randf() * TAU
		add_child(t)


var _trees := []


func _tree() -> Variant:
	if _trees.is_empty():
		_trees = Lib.find("fir tree", "real").slice(0, 3)
		if _trees.is_empty():
			_trees = Lib.find("tree", "real").slice(0, 3)
	return _trees[_q.randi() % _trees.size()]


func show_in(m: Dictionary, n: Node3D) -> void:
	if n == null:
		return
	var k: Node3D = shown.get(m.get("id", -1))
	(k if k else self).add_child(n)


# ---- little helpers of looks ---------------------------------------------------------------------------------------------------
static var _flame_stuff := {}


func flame(high: float, tint := Color(1.0, 0.62, 0.22)) -> Node3D:
	var n := MeshInstance3D.new()
	var q := QuadMesh.new()
	q.size = Vector2(high * 0.62, high * 1.25)
	q.center_offset = Vector3(0, high * 0.5, 0)
	n.mesh = q
	var key := tint.to_html()
	if not _flame_stuff.has(key):
		var m := ShaderMaterial.new()
		m.shader = preload("flame.gdshader")
		m.set_shader_parameter("tint", tint)
		_flame_stuff[key] = m
	n.material_override = _flame_stuff[key]
	n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	n.set_instance_shader_parameter("seed", _flames.size() * 1.37)
	_flames.append(n)
	return n


func _burst(at: Vector3, n: int, tint: Color, size: float, speed: float, grow := false) -> void:
	if Heap.blind:
		return
	for i in n:
		var b := MeshInstance3D.new()
		var q := QuadMesh.new()
		q.size = Vector2.ONE * size
		b.mesh = q
		var m := StandardMaterial3D.new()
		m.billboard_mode = BaseMaterial3D.BILLBOARD_ENABLED
		m.billboard_keep_scale = true
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.albedo_color = tint
		m.albedo_texture = _soft()
		b.material_override = m
		b.position = at
		add_child(b)
		var way := Vector3(_q.randf_range(-1, 1), _q.randf_range(0.2, 1.4), _q.randf_range(-1, 1)) * speed
		_bits.append({"n": b, "v": way, "t": 0.0, "long": _q.randf_range(0.5, 1.1) * (2.0 if grow else 0.8), "grow": grow, "m": m, "a": tint.a})


var _bits := []
static var _dot: Texture2D


func _soft() -> Texture2D:
	if _dot == null:
		var g := GradientTexture2D.new()
		g.fill = GradientTexture2D.FILL_RADIAL
		g.fill_from = Vector2(0.5, 0.5)
		g.fill_to = Vector2(1.0, 0.5)
		g.gradient = Gradient.new()
		g.gradient.set_color(0, Color.WHITE)
		g.gradient.set_color(1, Color(1, 1, 1, 0))
		g.width = 48
		g.height = 48
		_dot = g
	return _dot


func spark(at: Vector3, k := 1.0) -> void:
	_burst(at, int(14 * k) + 3, Color(1.0, 0.85, 0.45), 0.035, 1.8)


func steam(at: Vector3) -> void:
	_burst(at, 20, Color(0.5, 0.53, 0.58, 0.26), 0.5, 0.9, true)


func shake(k: float) -> void:
	me.shake(k)


func shake_near(at: Vector3, k: float) -> void:
	var d := at.distance_to(me.global_position)
	if d < 8.0:
		me.shake(k * (1.0 - d / 8.0))


# ==== playing ==================================================================================================================
func glide(n: Node3D, to: Vector3, long: float) -> void:
	_movers.append([n, n.position, to, 0.0, long])


func turn(n: Node3D, y: float, long: float, more_x := 0.0) -> void:
	_turners.append([n, n.rotation, Vector3(n.rotation.x + more_x, y, n.rotation.z), 0.0, long])


## A sound in the house: the Warden may hear it.
func noise(at: Vector3, far: float, why: String, who) -> void:
	if hunter and hunter.is_inside_tree():
		hunter.hear(at, far, why)
	if who == me or who == null or at.distance_to(me.global_position) > 14.0:
		return
	if who is Door and why != "a door bursts":
		return
	caption(why, at)


func caption(t: String, at: Vector3) -> void:
	if at.distance_to(me.global_position) < 15.0:
		screen.sound(t, at)


func on_creak(p: Vector3) -> bool:
	for c in creaks:
		if absf(p.y - Plan.level(c.l)) < 0.5 and (c.box as Rect2).has_point(Vector2(p.x, p.z)):
			return true
	return false


func creaked(_p: Vector3) -> void:
	_creaked += 1
	if _creaked < 3:
		screen.say("The board creaks!", 1.2)
	else:
		screen.sound("creak", me.global_position)


## How close it is: 0 far away, 1 breathing down one's neck.
func fear() -> float:
	if hunter.asleep > 0.0:
		return 0.0
	var d := hunter.global_position - me.global_position
	return clampf(1.0 - (Vector2(d.x, d.z).length() + 2.5 * absf(d.y) - 2.0) / 10.0, 0.0, 1.0)


func stun_time() -> float:
	return lerpf(6.0, 3.5, Yard.hard)


func found() -> void:
	Yard.did("chased")
	screen.say("It has seen you!", 1.8)
	shake(0.3)


func shaken_off() -> void:
	Yard.did("shake off")
	caption("it has lost you", hunter.global_position)


func lost_track() -> void:
	caption("it goes on its rounds", hunter.global_position)


func pushing(_b: RigidBody3D, dt: float) -> void:
	_pushed += dt
	if _pushed > 0.6:
		_pushed = -2.0
		Yard.did("push")


func over_ladder(p: Vector3) -> bool:
	return house.hole.grow(0.05).has_point(Vector2(p.x, p.z)) and in_shaft()


func in_shaft() -> bool:
	var c := Rect2(plan.closet.rects[0])
	return c.has_point(Vector2(me.global_position.x, me.global_position.z)) and me.global_position.y < Plan.level(3) + 2.0


## What the hand would do now.
func _best_use() -> Node3D:
	var m := plan.room_at(me.global_position)
	var id: int = m.get("id", -1)
	var l := clampi(floori((me.global_position.y + 0.5) / Plan.H) + 1, 0, 4)
	var eye := me.eye()
	var way := me.look_way()
	var best: Node3D = null
	var worth := 0.0
	for u in uses:
		if u.room >= 0 and u.room != id or absf(u.position.y - eye.y) > 2.0 or absf(u.position.x - eye.x) > 2.3 or absf(u.position.z - eye.z) > 2.3:
			continue
		var k: float = u.fits(eye, way)
		if k > worth and u.hint() != "":
			worth = k
			best = u
	for d in doors:
		if d.d.kind == "front" or d.d.l != l:
			continue
		var at: Vector3 = d.middle() if not d.is_open() else d.global_transform * Vector3(d.d.w * 0.8, 1.0, 0)
		var to := at - eye
		var far := Vector2(to.x, to.z).length()
		if far > 1.75:
			continue
		to.y = clampf(to.y, -0.3, 0.3)  # close before a door one need not look down at its handle
		var k := way.dot(to.normalized())
		if k < (0.45 if far > 0.9 else 0.15):
			continue
		var v := 0.75 + k * 1.3 - far * 0.35 - (0.8 if d.is_open() else 0.0)
		if v > worth:
			worth = v
			best = d
	return best


func _door_hint(d: Door) -> String:
	if d.locked:
		return "Unlock the door" if keys.has(d.d.lock) else "Locked. A brass key fits here"
	if d.bolted:
		return "Bolted" if d.side(me.global_position) != d.bolt_side else "Draw the bolt back"
	return "Close the door" if not d.latched else "Open the door"


func use() -> void:
	var u := _best_use()
	if u is Door:
		_use_door(u)
	elif u:
		u.does.call()
	elif me.held:
		put_down()


func _use_door(d: Door) -> void:
	if d.locked:
		if keys.has(d.d.lock):
			d.d.lock = ""
			Yard.did("unlock")
			Yard.did("come back with it")
			noise(d.middle(), 3.0, "a lock", null)
			for o in plan.doors:  # the key turns the other door of the same room too
				if o.lock == "brass key" and (o.b == d.d.b or o.a == d.d.b):
					o.lock = ""
			d.open(me.global_position, 2.4)
		else:
			screen.say("Locked", 1.0)
			d.shake = 0.2
			d.set_physics_process(true)
		return
	if d.bolted:
		if d.side(me.global_position) == d.bolt_side:
			d.toggle_bolt()
		return
	var fast := 5.6 if me.running else (1.5 if me.low else 3.2)
	if d.latched:
		d.open(me.global_position, fast)
		Yard.did("open")
		if fast > 5.0:
			noise(d.middle(), 9.0, "a door", me)
		elif fast > 2.0:
			noise(d.middle(), 2.8, "a door", me)
	else:
		d.shut(fast)


## Does something heavy stand right behind this door, seen from `from`?
func barred(d: Door, from: Vector3) -> bool:
	var s := d.side(from)
	var m: Vector3 = d.middle()
	for b in loose_ones:
		if b.mass >= 8.0 and absf(b.global_position.y - m.y) < 1.4:
			if Vector2(b.global_position.x - m.x, b.global_position.z - m.z).length() < 0.95 and d.side(b.global_position) != s:
				return true
	return false


func bolt() -> void:
	for d in doors:
		if d.bolt_side != 0.0 and d.latched and not d.locked and absf(d.global_position.y - me.global_position.y) < 1.0:
			var m: Vector3 = d.middle()
			if Vector2(m.x - me.global_position.x, m.z - me.global_position.z).length() < 1.5 and d.side(me.global_position) == d.bolt_side:
				d.toggle_bolt()
				if d.bolted:
					Yard.did("prepare")
				screen.say("Bolted" if d.bolted else "Unbolted", 1.0)
				return


func flash() -> void:
	if bulbs <= 0 or _flashed > 0.0:
		if bulbs <= 0:
			screen.no_bulb = 0.7
		return
	bulbs -= 1
	_flashed = 0.8
	me.lift_camera()
	screen.white = 0.5
	noise(me.global_position, 3.0, "a flash", me)
	var d := hunter.global_position + Vector3(0, 1.6, 0) - me.eye()
	if d.length() < 9.0 and me.look_way().dot(d.normalized()) > 0.72 and hunter.asleep <= 0.0:
		var q := PhysicsRayQueryParameters3D.create(me.eye(), hunter.global_position + Vector3(0, 1.6, 0), 1 | 32)
		if get_world_3d().direct_space_state.intersect_ray(q).is_empty():
			var face := Vector3(-sin(hunter.look_yaw), 0, -cos(hunter.look_yaw))
			if face.dot(-Vector3(d.x, 0, d.z).normalized()) > -0.2:
				hunter.dazzle()
				Yard.did("stun")
				if bulbs < 2:
					Yard.did("ration")
				screen.say("Lamed! Run!", 2.0)


func throw_bottle() -> void:
	if bottles <= 0:
		screen.no_bottle = 0.7
		return
	bottles -= 1
	me.toss()
	Yard.did("throw")
	var b := RigidBody3D.new()
	b.mass = 0.6
	b.collision_layer = 8
	b.collision_mask = 1 | 4 | 8 | 32
	b.continuous_cd = true
	b.contact_monitor = true
	b.max_contacts_reported = 2
	var c := CollisionShape3D.new()
	var s := CapsuleShape3D.new()
	s.radius = 0.04
	s.height = 0.27
	c.shape = s
	b.add_child(c)
	if not Heap.blind:
		b.add_child(Me.bottle_look())
	b.position = me.eye() + me.look_way() * 0.45
	b.linear_velocity = me.look_way() * 10.5 + Vector3.UP * 1.8 + me.velocity * 0.5
	b.angular_velocity = Vector3(7, 2, 4)
	add_child(b)
	_bottles.append(b)


func _broken(b: RigidBody3D) -> void:
	var at := b.global_position
	_burst(at, 16, Color(0.4, 0.75, 0.45, 0.9), 0.05, 1.6)
	Yard.did("break")
	var d := hunter.global_position + Vector3(0, 1.0, 0) - at
	if d.length() < 1.1:
		Yard.did("throw at")
		hunter.dazzle()
		hunter.since = stun_time() - 1.6
	else:
		var was: String = hunter.state
		noise(at, 15.0, "breaking glass", self)
		if hunter.state == "see" and was != "chase":
			Yard.did("lure")
	b.queue_free()


func hide_in(h: Dictionary) -> void:
	var known: bool = hunter.sees or hunter.state in ["chase", "strike"] and hunter.seen_ago < 0.8
	me.hidden = {"thing": h, "kind": h.kind, "eye": h.eye, "yaw": h.yaw, "most": h.most, "from": me.eye(), "in": 0.0, "known": known}
	me.global_position = h.at + Vector3(0, 0.02, 0)
	me.velocity = Vector3.ZERO
	me.collision_layer = 0
	me.yaw = h.yaw
	me.tilt = 0.0
	_hidden_for = 0.0
	noise(h.front, 2.0, "a hinge", me)
	for e in h.leaves:
		_turners.append([e[0], Vector3(0, e[0].rotation.y + e[1] * 1.1, 0), Vector3(0, e[0].rotation.y, 0), 0.0, 0.5])


func leave_hiding() -> void:
	if me.hidden.get("in", 1.0) < 0.9:
		return
	var h: Dictionary = me.hidden.thing
	me.hidden = {}
	me.global_position = h.front + Vector3(0, 0.03, 0)
	me.collision_layer = 2
	me._peak = me.global_position.y


func pulled_out(h: Dictionary) -> void:
	me.hidden = {}
	me.global_position = h.front + (h.front - h.at).normalized() * 0.15 + Vector3(0, 0.03, 0)
	me.collision_layer = 2
	me.safe = 0.0
	screen.say("It has found you!", 2.0)
	hunter.to("chase")
	hunter.rest = 1.6
	hunter.alert = 1.0
	hunter.seen_ago = 0.0
	hunter.seen_at = me.global_position
	me.struck(lerpf(0.25, 0.4, Yard.hard), hunter.global_position, "dragged out", 4.0)


## Health is gone.
func caught(why: String) -> void:
	caught_times += 1
	put_down(true)
	me.hidden = {}
	me.collision_layer = 2
	Yard.died(why)
	if caught_times >= 3:
		dark_say = ["It keeps you", "The house has a new guest for ever."]
		dark_to = 1.0
		Yard.over(false, "caught three times")
		return
	me.down = 2.6
	_waking = 1.7
	dark_to = 1.0
	dark_say = ["Caught", "%d more, and you stay for ever." % (3 - caught_times)]
	hunter.alert = 0.0
	hunter.to("rounds")
	hunter.wait = 5.0


func _wake() -> void:
	var best := {}
	var worth := -1.0
	for m in plan.rooms:
		if m.kind == "room" and m.l in [1, 2] and m.use != "master" and not m.doors.any(func(d): return d.lock != ""):
			var v: float = (m.hub as Vector3).distance_to(hunter.global_position) + 5.0 * Yard.r.randf()
			if v > worth:
				worth = v
				best = m
	me.put(best.hub + Vector3(0, 0.03, 0), Yard.r.randf() * TAU)
	hunter.leave()
	bulbs = maxi(bulbs, 1)
	screen.say("You wake up in the %s" % Plan.called(best), 3.5)


# ---- what is carried ------------------------------------------------------------------------------------------------------------
func carry(b: RigidBody3D) -> void:
	carried = b
	b.freeze = true
	b.collision_layer = 0


func put_down(quiet := false) -> void:
	if me.held.is_empty():
		return
	var b: RigidBody3D = carried
	var kind: String = me.held.get("kind", "")
	me.hold("")
	carried = null
	if b == null:
		return
	b.collision_layer = 8
	b.freeze = false
	b.global_transform = Transform3D(Basis(Vector3.UP, me.yaw), me.global_position + me.forward() * 0.55 + Vector3(0, 0.45, 0))
	b.linear_velocity = Vector3.ZERO
	b.angular_velocity = Vector3.ZERO
	if kind == "wax":
		wax.state = 0
		wax.use.room = -1
	if not quiet:
		Yard.did("put down")
		noise(me.global_position, 2.5, "something set down", me)


# ---- the course of things ---------------------------------------------------------------------------------------------------------
func solved(i: int) -> void:
	for c in caches:
		if c.i == i:
			c.done = true
	aim = -1
	if hunter.asleep > 0.0:
		hunter.asleep = minf(hunter.asleep, 5.0)


func power_on() -> void:
	power = true
	Mats.current(true)
	Yard.gain(0.08, "power")
	for l in lamps:
		if l.kind in ["ceiling", "hall", "cage", "sconce"]:
			l.on = true
			l.since = clock + 0.25 * (l.at as Vector3).distance_to(me.global_position) / 4.0
	screen.say("Light! The lift runs again: up to the master's room", 5.0)
	shake(0.35)
	hunter.rage = true
	hunter.asleep = 0.0
	Yard.did("light")
	hunter.hear(me.global_position, 60.0, "the power")
	caption("a howl in the walls", hunter.global_position)


func got_iron_key() -> void:
	Yard.gain(0.12, "the iron key")
	screen.say("The iron key! Down, and out of the front door!", 4.5)
	hunter.hear(plan.hall.hub, 60.0, "the key")


func _unlock_front() -> void:
	if front_open:
		return
	if not keys.has("iron key"):
		screen.say("It does not move", 1.2)
		return
	front_open = true
	front.d.lock = ""
	Yard.did("unlock")
	Yard.did("come back with it")
	Yard.gain(0.06, "the front door opens")
	front.open(me.global_position, 3.4)
	screen.say("Out!", 3.0)


func in_cabin() -> bool:
	var p: Vector3 = me.global_position - lift.cab.position
	return absf(p.x) < 0.8 and absf(p.z) < 0.85 and absf(p.y) < 1.2


func send_lift(l: int) -> void:
	lift.to = l
	lift.moving = true
	lift.speed = 0.0


func _ride(dt: float) -> void:
	var cab: AnimatableBody3D = lift.cab
	var riding := false
	if lift.moving:
		var to := Plan.level(lift.to) + 0.02
		var left := to - cab.position.y
		if lift.gates.all(func(g): return g.k < 0.05):
			lift.speed = move_toward(lift.speed, minf(3.6, 0.35 + absf(left) * 1.8), 2.8 * dt)
			var d: float = clampf(left, -lift.speed * dt, lift.speed * dt)
			var p := me.global_position - cab.position
			riding = absf(p.x) < 0.95 and absf(p.z) < 1.0 and absf(p.y) < 1.2
			cab.position.y += d
			lift.panel.position.y = cab.position.y + 1.23
			if riding:
				me.global_position.y = cab.position.y + 0.005
				me._peak = me.global_position.y
			if absf(to - cab.position.y) < 0.004:
				lift.moving = false
				lift.level = lift.to
				noise(cab.position, 5.0, "the lift", self)
		else:
			var p := me.global_position - cab.position
			riding = absf(p.x) < 0.95 and absf(p.z) < 1.0 and absf(p.y) < 1.2
	me.frozen = riding
	for l in 5:
		var g: Dictionary = lift.gates[l]
		var open: bool = power and not lift.moving and lift.level == l
		if open != g.open:
			g.open = open
			(g.shape as CollisionShape3D).disabled = open
		g.k = move_toward(g.k, 1.0 if open else 0.0, 1.6 * dt)
		if g.get("look"):
			g.look.scale.x = 1.0 - 0.86 * g.k
			g.look.position.x = -0.6 * 0.86 * g.k


func fuse_state(i: int) -> int:
	return fuses[i].state if fuses.has(i) else 0


func letter() -> Array:
	var o := ["To whoever finds this:"]
	for c in caches:
		var t: PackedStringArray = (c.hint as String).split(". ", true, 1)
		o.append([t[0].substr(0, 1).to_upper() + t[0].substr(1), COLOURS[c.i]])
		if t.size() > 1:
			o.append("      " + t[1])
	o.append("Bring them to the box in the cellar.")
	o.append("It hears you.")
	return o


func map_marks() -> Array:
	var o := []
	if not power:
		for c in caches:
			if not c.get("done", false):
				o.append([c.room.l if c.kind != "shaft" else c.room.l, c.room.hub, COLOURS[c.i]])
		if pocket:
			o.append([0, plan.fuse_room.hub, Color.WHITE])
	elif not keys.has("iron key"):
		for l in 5:
			o.append([l, Vector3(lift.mid.x, 0, lift.mid.y), Color(0.7, 0.9, 1.0)])
	else:
		o.append([1, front.middle(), Color.WHITE])
	return o


func _goal() -> void:
	screen.memo = ""
	if Yard.ended == 2:
		screen.goal = "Free."
	elif not note.read:
		screen.goal = "Read the note on the hall table"
	elif not power:
		var n: int = pocket.size() + set_in
		if n < 4:
			screen.goal = "Find the four fuses: %d of 4" % n
			if aim >= 0:
				var c: Dictionary = caches[aim]
				screen.memo = Things.NAMES[c.i].capitalize() + ": " + (c.hint as String).split(". ")[0]
				if memos.has("safe") and c.kind == "safe":
					screen.memo = memos.safe
		elif set_in < 4:
			screen.goal = "Put the fuses into the box in the cellar"
			screen.memo = "each into the socket of its colour"
		else:
			screen.goal = "Pull the main lever"
	elif not keys.has("iron key"):
		screen.goal = "Take the lift to the master's room"
		screen.memo = "the iron key lies there"
	elif not front_open:
		screen.goal = "Unlock the front door in the hall"
	else:
		screen.goal = "Out!"


func _physics_process(dt: float) -> void:
	clock += dt
	_count += 1
	eye_at = me.eye()
	_flashed = maxf(0.0, _flashed - dt)
	_pushed = move_toward(_pushed, 0.0, 0.3 * dt)
	for a in _movers:
		a[3] += dt
		var k := smoothstep(0.0, 1.0, minf(a[3] / a[4], 1.0))
		a[0].position = (a[1] as Vector3).lerp(a[2], k)
	_movers = _movers.filter(func(a): return a[3] < a[4])
	for a in _turners:
		a[3] += dt
		a[0].rotation = (a[1] as Vector3).lerp(a[2], smoothstep(0.0, 1.0, minf(a[3] / a[4], 1.0)))
	_turners = _turners.filter(func(a): return a[3] < a[4])
	for b in _bottles:
		if b.get_contact_count() > 0:
			_broken(b)
			b.set_meta("gone", true)
	if _bottles:
		_bottles = _bottles.filter(func(b): return not b.has_meta("gone"))
	_carry()
	_cook(dt)
	_ride(dt)
	_dials(dt)
	# fading out and in
	dark = move_toward(dark, dark_to, dt / (0.5 if dark_to > 0.5 else 0.9))
	if _waking > 0.0:
		_waking -= dt
		if _waking <= 0.0:
			_wake()
			dark_to = 0.0
	if _count % 6 == 1:
		_slow()
	if not out and front_open and me.global_position.z > front.d.z + 0.75:
		out = true
		Yard.gain(0.05, "out of the house")
		screen.say("Free.", 6.0)
		if Yard.hard > 0.0 and caught_times == 0:
			Yard.did("outplay")
		Yard.over(true, "escaped")
	if not Heap.blind:
		_drawn(dt)


func _slow() -> void:
	var m := plan.room_at(me.global_position)
	if m:
		been[m.id] = true
	var u := _best_use() if me.hidden.is_empty() and me.down <= 0.0 else null
	_at_hand = u
	prompt = ""
	near_use = u != null
	if me.hidden:
		prompt = "Come out"
	elif u is Door:
		prompt = _door_hint(u)
	elif u:
		prompt = u.hint()
	elif me.held:
		prompt = "Put it down"
	# how well one is seen: lamps near and in sight
	var lit := 0.0
	for l in lamps:
		if l.on and absf(l.at.y - me.global_position.y) < 3.2:
			var d: float = (l.at as Vector3).distance_to(me.chest())
			if d < l.far:
				lit = maxf(lit, 1.0 - d / l.far)
	me.lit = lit
	if bucket and carried != bucket.body and is_instance_valid(bucket.body):
		bucket.take.position = bucket.body.global_position + Vector3(0, 0.15, 0)
	if wax and wax.state == 0 and wax.use.room == -1:
		wax.use.position = wax.body.global_position
	if me.hidden:
		_hidden_for += 0.1
		if _hidden_for > 0.5 and not told.has("hide"):
			told["hide"] = true
			Yard.did("hide")
	lift_say = "The lift is moving" if lift.moving and me.frozen else ""
	if Yard.step % 5 == 0:
		_keep()
	if not Yard.teacher.copy and not Yard.ended and me.hidden.is_empty():  # so that no copy has to work the way out anew
		var w = _task()
		if w and not (w.at is Node3D and w.at == me):
			_where()
			_guide(_spot_of(w.at), _room_of(w.at))
	_goal()


## What the way out needs cannot get lost: whatever fell through a crack or was shoved into a wall lies again where it last lay well.
var _safe_at := {}


func _keep() -> void:
	var all := []
	if bucket and is_instance_valid(bucket.body) and carried != bucket.body:
		all.append(bucket.body)
	if wax and wax.state == 0 and carried != wax.body:
		all.append(wax.body)
	for f in fuses.values():
		if f.state == 0 and f.free and not f.body.freeze:
			all.append(f.body)
	for b in all:
		var p: Vector3 = b.global_position
		var m := plan.room_at(p)
		var id: int = b.get_instance_id()
		if m.is_empty() or p.y < Plan.level(m.l) - 0.15 or not plan.inside(m).grow(-0.05).has_point(Vector2(p.x, p.z)) and m.rects.size() == 1:
			if _safe_at.has(id):
				b.linear_velocity = Vector3.ZERO
				b.angular_velocity = Vector3.ZERO
				b.global_position = _safe_at[id]
		elif b.linear_velocity.length() < 0.4:
			_safe_at[id] = p + Vector3(0, 0.05, 0)


func _carry() -> void:
	if carried and me.held:
		var k := Transform3D(Basis.IDENTITY, Vector3(-0.2, -0.42, -0.62)) if me.held.kind == "bucket" else Transform3D(Basis(Vector3.UP, 0.5), Vector3(-0.2, -0.2, -0.47))
		var c := me.cam.global_transform
		if me.held.kind == "bucket":
			c = Transform3D(Basis(Vector3.UP, me.yaw), me.eye())
		carried.global_transform = c * k
	for f in fuses.values():
		if f.state == 1:
			f.body.global_position = me.global_position + Vector3(0, 0.9, 0)
	if wax and wax.state < 3:
		if wax.state == 1 and carried == null and me.held.get("kind") == "wax":
			carry(wax.body)
		wax.f.body.global_transform = wax.body.global_transform * Transform3D(Basis(Vector3.BACK, PI / 2), Vector3.ZERO)
		if wax.state == 2 and carried == wax.body:
			carried = null


func _cook(dt: float) -> void:
	for st in stoves:
		if st.on and st.pot and wax.get("state", 0) == 2:
			var was: float = wax.melt
			wax.melt += dt / 6.0
			if wax.get("look"):
				var k := clampf(1.0 - wax.melt, 0.12, 1.0)
				wax.look.scale = Vector3(1.0 + 0.15 * (1.0 - k), k, 1.0 + 0.7 * (1.0 - k))
				wax.look.position.y = -0.06 * (1.0 - k)
			if was < 1.0 and wax.melt >= 1.0:
				screen.say("The wax has melted", 2.0)
			if wax.melt > 3.2 and fmod(wax.melt, 0.7) < dt / 6.0:
				noise(st.pot_at, 9.0, "boiling wax", null)
				_burst(st.pot_at + Vector3(0, 0.15, 0), 5, Color(0.3, 0.3, 0.3, 0.5), 0.3, 0.5, true)
	for w in baths:
		if w.drain and w.level > 0.0:
			w.level = maxf(0.0, w.level - dt / 4.5)
			if w.get("node"):
				w.node.global_position.y = lerpf(w.low, w.top, w.level)
				w.node.scale = Vector3(lerpf(0.72, 1.0, w.level), 1, lerpf(0.6, 1.0, w.level))
				w.node.visible = w.level > 0.02
			if w.level <= 0.12:
				w.f.free = true


func _dials(dt: float) -> void:
	turning = 0.0
	for s in safes:
		if s.aside and not s.open:
			var held: bool = _at_hand == s.use and Input.is_action_pressed("x") and me.hidden.is_empty() and me.down <= 0.0
			things.turn_safe(s, dt, held)
			if _at_hand == s.use and s.rest < things.REST:  # how long it has rested on this number
				turning = s.rest / things.REST


# ---- only looks -------------------------------------------------------------------------------------------------------------------
func _drawn(dt: float) -> void:
	if _count % 10 == 0 or _count < 3:
		_cull()
	for l in lamps:
		if not l.has("light"):
			continue
		var li: OmniLight3D = l.light
		if not li.visible:
			continue
		var k: float = l.strong
		if l.kind in ["candelabra", "candle", "fire", "glim", "bracket"]:
			k *= 0.86 + 0.09 * sin(clock * 9.0 + l.seed) + 0.07 * sin(clock * 15.7 + 2.0 * l.seed)
		elif clock < l.get("since", 0.0):
			k = 0.0
		elif clock < l.get("since", 0.0) + 0.7:
			k *= float(sin(clock * 50.0 + l.seed) > 0.1)
		li.light_energy = k
	if lift.get("light"):
		lift.light.light_energy = 1.4 if power else 0.0
	for b in _bits:
		b.t += dt
		b.v += Vector3(0, -9.0 if not b.grow else 0.4, 0) * dt
		if b.grow:
			b.v *= 1.0 - 1.4 * dt
			b.n.scale = Vector3.ONE * (1.0 + 2.2 * b.t)
		b.n.position += b.v * dt
		b.m.albedo_color.a = b.a * maxf(0.0, 1.0 - b.t / b.long)
		if b.t > b.long:
			b.n.queue_free()
	_bits = _bits.filter(func(b): return b.t <= b.long)
	if _storm:
		_next_bolt -= dt
		if _next_bolt < 0.0:
			_next_bolt = _q.randf_range(9.0, 24.0)
		var k := 0.0
		if _next_bolt < 0.55:
			k = [0.0, 1.0, 0.25, 0.9, 0.55, 0.2][clampi(int((0.55 - _next_bolt) * 10.0), 0, 5)]
		_bolt.visible = k > 0.0
		_bolt.light_energy = 5.0 * k
		_env.background_energy_multiplier = 0.35 + 3.0 * k
		_env.ambient_light_energy = _dim() + 0.3 * k
	else:
		_env.ambient_light_energy = _dim()


func _dim() -> float:
	return (1.05 if not power else 1.1) * (1.6 if eye_at.y > Plan.level(4) else (1.4 if eye_at.y < -0.8 else 1.0))


## Draw only what can be near one's eyes.
func _cull() -> void:
	if Heap.blind:
		return
	eye_at = me.eye() if me.is_inside_tree() else eye_at
	var p := eye_at
	var l := clampi(floori((p.y - 1.0) / Plan.H) + 1, 0, 4)
	var here := plan.room_at(p - Vector3(0, 1.2, 0))
	var open: bool = here.is_empty() or here.kind in ["hall", "well"] or l in [1, 2] and Rect2(plan.hall.rects[0]).grow(3.5).has_point(Vector2(p.x, p.z))
	for m in plan.rooms:
		var n: Node3D = shown[m.id]
		var there: bool = m.l <= l and m.l + m.lv > l
		if not there and open:
			there = absi(m.l - l) == 1 and (m.kind in ["hall", "corridor", "well"])
		if there and m.l + m.lv > l:
			var z := Rect2(m.rects[0])
			for q in m.rects:
				z = z.merge(Rect2(q))
			var c := Vector2(clampf(p.x, z.position.x, z.end.x), clampf(p.z, z.position.y, z.end.y))
			there = c.distance_to(Vector2(p.x, p.z)) < 15.0
		n.visible = there
	var some := []
	for a in lamps:
		if a.has("light"):
			var on: bool = a.on and absf(a.at.y - p.y) < 3.0 and (a.at as Vector3).distance_to(p) < 13.0
			if on:
				some.append([(a.at as Vector3).distance_to(p), a])
			else:
				a.light.visible = false
			for f in a.get("flames", []):
				f.visible = a.on
	some.sort_custom(func(x, y): return x[0] < y[0])
	for i in some.size():
		some[i][1].light.visible = i < 7


# ==== what one would go for =====================================================================================================
## Metres between two places over the ways of the house.
func trip(a: Vector3, b: Vector3) -> float:
	var key := [a.snapped(Vector3.ONE * 0.5), b.snapped(Vector3.ONE * 0.5)]
	if not _trips.has(key):
		var p: PackedVector3Array = hunter.net.get_point_path(hunter._nearest(a), hunter._nearest(b))
		var l := 0.0
		if p.is_empty():
			l = 1.6 * _gap(a, b)
		else:
			l = _gap(a, p[0]) + _gap(p[-1], b)
			for i in p.size() - 1:
				l += _gap(p[i], p[i + 1])
		_trips[key] = l
	return _trips[key]


func _gap(p: Vector3, q: Vector3) -> float:
	var d := q - p
	return Vector2(Vector2(d.x, d.z).length(), 1.5 * d.y).length()


func _spot_of(x) -> Vector3:
	return x.global_position if x is Node3D else x


## A chain of places to do something at; the first counts now, the others are still to come.
func want_steps(what: String, verb: String, list: Array, more := 0.0) -> Dictionary:
	var first = list[0][0]
	var at := _spot_of(first)
	var rest := more
	for i in range(1, list.size()):
		rest += trip(_spot_of(list[i - 1][0]), _spot_of(list[i][0])) + 4.0
	return {"what": what, "verb": verb, "at": first, "radius": list[0][1], "far": func(): return _left(at, rest)}


func _left(at: Vector3, rest: float) -> float:
	var d := me.global_position.distance_to(at)
	var turn := 0.0
	if d < 3.0:
		turn = 1.3 * (1.0 - maxf(-0.2, me.look_way().dot((at - me.eye()).normalized())))
	return d + rest + turn + _danger()


func _danger() -> float:
	if hunter.asleep > 0.0 or hunter.state == "stun":
		return 0.0
	var d := hunter.global_position - me.global_position
	if absf(d.y) > 2.5:
		return 0.0
	var far := Vector2(d.x, d.z).length()
	var hot: bool = hunter.state in ["chase", "strike"]
	return 2.0 * hunter.alert + (5.0 if hot else 2.0) * clampf(1.0 - far / (7.0 if hot else 4.0), 0.0, 1.0) if me.hidden.is_empty() else 0.0


func wants() -> Array:
	if Yard.ended or me == null:
		return []
	if me.hidden:  # stay until it is gone
		if hunter.asleep <= 0.0 and absf(hunter.global_position.y - me.global_position.y) < 2.0 and hunter.global_position.distance_to(me.global_position) < 9.0 and _hidden_for < 25.0:
			return [{"what": "stay hidden", "verb": "wait", "at": me, "radius": 0.5, "far": func(): return 30.0 - _hidden_for}]
		return [{"what": "come out", "verb": "come out", "at": me, "radius": 0.5, "press": "x"}]
	var w = _task()
	if not w:
		return []
	if w.at is Node3D and w.at == me:
		Yard.spots = {}
		return [w]
	var goal := _spot_of(w.at)
	var way := _way_on(goal, _room_of(w.at))
	_tell(way[0], way[2])
	var far: Callable = w.far
	var more: float = way[1] - me.global_position.distance_to(goal)
	w.far = func():  # all of it over the ways of the house; the harness adds what it thinks of the way itself
		var q: Dictionary = Yard._path(goal, false)
		return far.call() + more - (q.left - me.global_position.distance_to(goal) if q.steps > 1 else 0.0)
	return [w]


func _room_of(x) -> int:
	return x.room if x is Node3D and "room" in x and x.room is int else -1


# ---- the way there -----------------------------------------------------------------------------------------------------------
# The house has a hundred places on five floors, and through a wall nothing is near. So it keeps its own map: which place one is at,
# which way leads on from every place, how far it is from there. The harness is told three points: here, next, there.
var _whole := {}
var _toward := {}  # place -> the next one on the way to what is wanted now
var _cost := {}  # place -> metres from there to the place of what is wanted now
var _home := ""  # that place
var _part_key := []
var _part_until := 0
var _place := ""
var _told := 0


func _tell(next: Vector3, there: Vector3) -> void:
	_told += 1
	var a := "here %d" % _told
	var b := "next %d" % _told
	var c := "there %d" % _told
	var on := func(k: String): return [{"to": k, "how": "walk", "open": Callable()}]
	var o := {a: {"pos": me.global_position, "radius": 0.0, "been": true, "roads": on.call(c)}, c: {"pos": there, "radius": 0.0, "been": false, "roads": []}}
	if next.distance_to(there) > 0.05:
		o[a].roads = on.call(b)
		o[b] = {"pos": next, "radius": 0.0, "been": false, "roads": on.call(c)}
	Yard.spots = o
	Yard.here = a


## On stairs, on the ladder, in the lift the last place counts until the next one is reached.
func _between(p: Vector3, m: Dictionary) -> bool:
	return m.is_empty() or m.kind in ["well", "closet", "lift"] or me.climbing or absf(p.y - Plan.level(m.l)) > 0.35


## Which place one is at.
func _where() -> void:
	var p := me.global_position
	var m := plan.room_at(p)
	var id: int = m.get("id", -1)
	var between := _between(p, m)
	var best := 1e9
	for k in _whole:
		var s: Dictionary = _whole[k]
		var d: Vector3 = s.pos - p
		if absf(d.y) >= 1.0 or absf(d.x) > 1.0 or absf(d.z) > 1.0 or not between and id not in s.rooms:
			continue
		var far := Vector2(d.x, d.z).length()
		if far < best and _in(s, d, far):
			best = far
			_place = k
	var narrow: bool = not m.is_empty() and m.kind in ["well", "closet"]
	if not _whole.has(_place) or (narrow or not between) and id not in _whole[_place].rooms or narrow and absf(_whole[_place].pos.y - p.y) > 1.9:
		_place = anchor(p)


## Whether one stands in a place that lies d away: a door counts only in its opening, beside it one is not yet through.
func _in(s: Dictionary, d: Vector3, far: float) -> bool:
	return far < s.radius and not (s.has("ax") and (absf(d.x if s.ax == 0 else d.z) > s.half or absf(d.z if s.ax == 0 else d.x) > 0.33))


## The map for one goal: from its place backwards to every other one that can be reached now.
func _guide(goal: Vector3, room: int) -> void:
	var key := [goal.snapped(Vector3.ONE * 2.0), room, power, lift.level, lift.moving, keys.size(), front_open, in_shaft(), secrets.filter(func(s): return s.open).size()]
	if key == _part_key and Yard.step < _part_until and Yard.step > _part_until - 31:
		return
	_part_key = key
	_part_until = Yard.step + 30
	if room < 0:
		room = plan.room_at(goal).get("id", -1)
	_home = "r%d" % room  # by the free middle of the room, not along its walls
	if not _whole.has(_home):
		_home = anchor(goal, room)
	_cost = {_home: 0.0}
	_toward = {}
	var open := [_home]
	while open:
		var k: String = open[0]
		for o in open:
			if _cost[o] < _cost[k]:
				k = o
		open.erase(k)
		for e in _whole[k].roads:
			if e.open.is_valid() and not e.open.call():
				continue
			var c: float = _cost[k] + _gap(_whole[k].pos, _whole[e.to].pos)
			if c < _cost.get(e.to, 1e9):
				_cost[e.to] = c
				_toward[e.to] = k
				if e.to not in open:
					open.append(e.to)


## -> [the next point to go for, metres to the goal over it, where one stands at the goal]
func _way_on(goal: Vector3, room: int) -> Array:
	_where()
	_guide(goal, room)
	var p := me.global_position
	var hub: Vector3 = _whole[_home].pos
	var to := Vector3(hub.x - goal.x, 0, hub.z - goal.z)
	var there := goal + to.normalized() * minf(0.55, to.length())
	var last := _gap(there, goal)
	var tail := _gap(hub, there) + last
	if not shaft.is_empty() and room == plan.closet.id and absf(goal.x - shaft.x) < 0.7 and goal.z < shaft.z + 0.5:  # it hangs beside the ladder: from every floor one climbs to it
		there = Vector3(shaft.x, goal.y, shaft.z - 0.42)
		if _place.begins_with("k"):
			return [there, _gap(p, there) + _gap(there, goal), there]
	if not _cost.has(_place):  # there is no way now
		return [there, 1.6 * _gap(p, there) + last, there]
	var chain := [_place]
	while chain.size() < 5 and _toward.has(chain[-1]):
		chain.append(_toward[chain[-1]])
	var m := plan.room_at(p)
	var id: int = m.get("id", -1)
	var from: Dictionary = _whole[_place]
	var d: Vector3 = from.pos - p
	var on := _between(p, m) or _in(from, d, Vector2(d.x, d.z).length())  # the present place is reached: the next one counts, whatever lies between
	if on and _place == _home:
		return [there, _gap(p, there) + last, there]
	if _between(p, m):
		return [_whole[chain[1]].pos, _gap(p, _whole[chain[1]].pos) + _cost[chain[1]] + tail, there]
	# whichever place of the way can be seen from here, the farther the better
	var least := 1e9
	var next := there
	for i in chain.size():
		var q: Dictionary = _whole[chain[i]]
		if on and i == 0 or id not in q.sees or not _clear(p, q.pos):
			continue
		var c: float = _gap(p, q.pos) + _cost[chain[i]] + tail
		if c < least:
			least = c
			next = q.pos
	if chain[-1] == _home and id in _whole[_home].rooms and _clear(p, there):
		var c := _gap(p, there) + last
		if c < least:
			least = c
			next = there
	if least < 1e8:
		return [next, least, there]
	if on:  # up the stairs, through the arch
		return [_whole[chain[1]].pos, _gap(p, _whole[chain[1]].pos) + _cost[chain[1]] + tail, there]
	# a table, a cupboard before one's nose: to the nearest free way through the room
	for w in m.lanes:
		var q := Geometry2D.get_closest_point_to_segment(Vector2(p.x, p.z), w[0], w[1])
		var at := Vector3(q.x, p.y, q.y)
		if at.distance_to(p) < 0.3 or not _clear(p, at):
			continue
		for k in chain:
			if id in _whole[k].rooms:
				var c: float = _gap(p, at) + _gap(at, _whole[k].pos) + _cost[k] + tail
				if c < least:
					least = c
					next = at
	if least < 1e8:
		return [next, least, there]
	return [from.pos, _gap(p, from.pos) + _cost[_place] + tail, there]


var _feel: PhysicsShapeQueryParameters3D


## Nothing bulky on the straight way between two points of one floor, up to half a metre before the second.
func _clear(p: Vector3, q: Vector3) -> bool:
	var d := Vector3(q.x - p.x, 0, q.z - p.z)
	if d.length() < 0.6:
		return true
	if _feel == null:
		_feel = PhysicsShapeQueryParameters3D.new()
		var c := CylinderShape3D.new()
		c.radius = 0.2
		c.height = 0.9
		_feel.shape = c
		_feel.collision_mask = 1 | 8
	_feel.transform = Transform3D(Basis(), Vector3(p.x, p.y + 0.7, p.z))
	_feel.motion = d * (1.0 - 0.5 / d.length())
	return get_world_3d().direct_space_state.cast_motion(_feel)[0] > 0.98


## The place that belongs to a point: the nearest one in the same room, never one behind a wall.
func anchor(p: Vector3, id := -2) -> String:
	if id == -2:
		id = plan.room_at(p).get("id", -1)
	var best := ""
	var far := 1e9
	for k in _whole:
		var s: Dictionary = _whole[k]
		var d: Vector3 = s.pos - p
		var c := Vector2(Vector2(d.x, d.z).length(), 4.0 * d.y).length() + (0.0 if id in s.rooms else 30.0)
		if c < far:
			far = c
			best = k
	return best


func _task() -> Dictionary:
	if not note.read:
		return want_steps("note", "read", [[note.use, 1.0]], 1.0)
	if not power:
		var n: int = pocket.size() + set_in
		if n < 4:
			return _next_cache().want.call()
		if set_in < 4:
			var to = box.slots[0].use
			for s in box.slots:
				if not s.full and pocket and s.c == pocket[0]:
					to = s.use
			var w := want_steps("fuse box", "put the fuses in", [[to, 0.9]], 2.5 * (4 - set_in))
			return w
		return want_steps("main lever", "pull", [[box.pull, 0.9]], 1.0)
	if not keys.has("iron key"):
		return want_steps("iron key", "take", [[iron.use, 1.1]], 1.0) if _up_there() else _by_lift(Plan.ATTIC)
	if _up_there() or me.frozen:
		return _by_lift(Plan.GROUND)
	if not front_open:
		return want_steps("front door", "unlock", [[Vector3(front.d.x, 1.1, front.d.z - 0.15), 1.0]], 5.0)
	return want_steps("the way out", "go", [[Vector3(front.d.x, -0.1, front.d.z + 1.7), 0.4]], 0.0)


func _next_cache() -> Dictionary:
	if aim < 0:
		var best := 1e9
		for k in caches.size():
			var c: Dictionary = caches[k]
			if c.get("done", false):
				continue
			var w: Dictionary = c.want.call()
			var d: float = trip(me.global_position, _spot_of(w.at)) + 0.4 * (w.far.call() - me.global_position.distance_to(_spot_of(w.at)))
			if d < best:
				best = d
				aim = k
		if caches.filter(func(c): return not c.get("done", false)).size() == 3 and not told.has("choice"):
			told["choice"] = true
			Yard.did("choose the way")
	return caches[aim]


## On the floor of the master's room, with the lift standing open there.
func _up_there() -> bool:
	return me.global_position.y > Plan.level(Plan.ATTIC) - 0.5 and not me.frozen and plan.room_at(me.global_position).get("id", -1) in [plan.master.id, plan.lift.id]


func _by_lift(to: int) -> Dictionary:
	var name_ := "the lift up" if to == Plan.ATTIC else "the lift down"
	var c: Vector3 = lift.cab.global_position
	var p := me.global_position - c
	if absf(p.x) < 0.75 and absf(p.z) < 0.85 and absf(p.y) < 1.2:
		if lift.moving:
			return {"what": name_, "verb": "ride", "at": me, "radius": 0.5, "far": func(): return 0.12 * absf(Plan.level(lift.to) - lift.cab.position.y) + _danger()}
		return want_steps(name_, "press the button", [[lift.panel, 0.6]], 5.0)
	var l := clampi(floori((me.global_position.y + 0.5) / Plan.H) + 1, 0, 4)
	if lift.moving or lift.level != l:
		var call_: Node3D = null
		for u in uses:
			if u.l == l and u.room == plan.corridors[mini(l, 3)].id and absf(u.position.x - lift.mid.x - 0.85) < 0.1 and absf(u.position.z - plan.north - 0.14) < 0.1:
				call_ = u
		if call_ == null:  # under the roof beside the stairs: one floor down
			return want_steps(name_, "go down", [[Vector3(lift.mid.x, Plan.level(3), plan.north + 1.0), 0.8]], 20.0)
		return want_steps(name_, "call it" if not lift.moving else "wait for it", [[call_, 0.9]], 14.0 if not lift.moving else 9.0 + 0.2 * absf(Plan.level(lift.to) - lift.cab.position.y))
	return want_steps(name_, "get in", [[lift.cab, 0.3]], 7.0)
