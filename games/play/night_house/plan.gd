extends RefCounted
## THE PLAN of the manor: which rooms lie on its five floors, what they are for, which doors join them.
## Only numbers: squares of one metre, x to the east, z to the south (the front). raise.gd builds it, rooms.gd furnishes it.

const H := 3.3  # metres from floor to floor
const UP := 2.98  # height of a room
const THICK := 0.24  # of a wall
const CELLAR := 0
const GROUND := 1
const FIRST := 2
const SECOND := 3
const ATTIC := 4

var r: RandomNumberGenerator
var hard := 0.5
var rooms := []  # {id, l, lv, rects, use, kind, name, doors, wins, lanes, taken}
var doors := []  # {id, l, a, b, x, z, ax, w, h, kind, lock}   ax 0: the wall runs along x, 1: along z
var grids := []
var gw := 0
var gd := 0
var long := 0  # of the main house
var deep := 0
var north := 0
var south := 0
var well := {}
var lift := {}
var closet := {}
var hall := {}
var master := {}
var fuse_room := {}
var corridors := []  # one per floor (the attic: its landing room)
var stair := Rect2()  # the great stairs: floor they cover, they climb to the north
var stair_side := 0
var gallery := Rect2i()
var front := {}
var wing := false
var flipped := false


func _init(chance: RandomNumberGenerator, how_hard: float) -> void:
	r = chance
	hard = how_hard


static func level(l: int) -> float:
	return (l - 1) * H


func lay() -> void:
	long = r.randi_range(16, 19 + roundi(3.0 * hard))
	north = r.randi_range(5, 6)
	south = r.randi_range(5, 6)
	deep = north + 2 + south
	var c0 := north
	var c1 := north + 2
	var wx := r.randi_range(5, long - 9)
	var hw := r.randi_range(7, 8)
	var spots := [0, long - hw]
	for x in range(4, long - hw - 3):
		spots.append(x)
	var hx: int = spots[r.randi() % spots.size()]
	wing = r.randf() < 0.25 + 0.45 * hard
	flipped = r.randf() < 0.5
	gw = long + (7 if wing else 0)
	gd = maxi(deep, c1 + 8) + 4
	for l in 5:
		grids.append(PackedInt32Array())
		grids[l].resize(gw * gd)
		grids[l].fill(-1)
	# the core that goes through all floors
	well = _add(0, [Rect2i(wx, 0, 3, north)], "well", "well", 5)
	lift = _add(0, [Rect2i(wx + 3, north - 2, 2, 2)], "lift", "lift", 5)
	closet = _add(0, [Rect2i(wx + 3, 0, 2, north - 2)], "closet", "closet", 4)
	hall = _add(GROUND, [Rect2i(hx, c1, hw, 8)], "hall", "hall", 2)
	stair_side = 0 if r.randf() < 0.5 else 1
	var gx := hx + hw - 2 if stair_side == 0 else hx
	gallery = Rect2i(gx, c1, 2, 8)
	# corridors
	var wing_end := r.randi_range(deep + 1, deep + 3) if r.randf() < 0.7 else deep
	for l in 4:
		var rects := [Rect2i(0, c0, long, 2)]
		if l == CELLAR:
			var x0 := maxi(0, wx - r.randi_range(4, 6))
			var x1 := mini(long, wx + 5 + r.randi_range(4, 6))
			if x0 < 4:
				x0 = 0
			if long - x1 < 4:
				x1 = long
			rects = [Rect2i(x0, c0, x1 - x0, 2)]
		if l == FIRST:
			rects.append(gallery)
		if wing and l in [GROUND, FIRST]:
			rects.append(Rect2i(long, c0, 2, wing_end - c0))
		corridors.append(_add(l, rects, "corridor", "corridor"))
	# rooms along them
	for l in 4:
		var c: Rect2i = corridors[l].rects[0]
		for part in [[c.position.x, wx, 0, north], [wx + 5, c.end.x, 0, north]]:
			_strip(l, part[0], part[1], part[2], part[3])
		if l in [GROUND, FIRST]:
			_strip(l, 0, hx, c1, deep)
			_strip(l, hx + hw, long, c1, deep)
		elif l == SECOND:
			_strip(l, 0, long, c1, deep)
		else:
			_strip(l, c.position.x, c.end.x, c1, c1 + 5)
		if wing and l in [GROUND, FIRST]:
			var n := c0 - (2 if r.randf() < 0.5 else 0)
			for s in _split(n, wing_end, 4, 7):
				_add(l, [Rect2i(long + 2, s[0], 5, s[1] - s[0])], "", "room")
	# under the roof
	var bx := wx + 3
	master = _add(ATTIC, [Rect2i(bx, c0, mini(7, long - 1 - bx), deep - 1 - c0)], "master", "room")
	var cut := r.randi_range(3, bx - 4) if bx >= 8 and r.randf() < 0.7 else 1
	if cut > 1 and cut < 4:
		cut = 4 if bx >= 8 else 1
	corridors.append(_add(ATTIC, [Rect2i(cut, c0, bx - cut, deep - 1 - c0)], "attic", "landing"))
	if cut > 1:
		_add(ATTIC, [Rect2i(1, c0, cut - 1, deep - 1 - c0)], "", "room")
	_add(ATTIC, [Rect2i(1, 1, wx - 1, c0 - 1)], "", "room")
	if flipped:
		_flip()
	_fill()
	stair = Rect2(hall.rects[0].position.x + 0.12 if stair_side == 0 else hall.rects[0].end.x - 1.74, c1, 1.62, 4.95)
	_uses()
	_join()
	_name()


func _add(l: int, rects: Array, use: String, kind: String, lv := 1) -> Dictionary:
	var m := {"id": rooms.size(), "l": l, "lv": lv, "rects": rects, "use": use, "kind": kind, "name": use, "doors": [], "wins": [], "lanes": [], "taken": [], "big": rects[0].size.x * rects[0].size.y}
	rooms.append(m)
	return m


func _split(x0: int, x1: int, lo: int, hi: int) -> Array:
	var w := x1 - x0
	if w < 3:
		return []
	var out := []
	var at := x0
	while x1 - at > hi or (x1 - at == hi and hi >= 7 and r.randf() < 0.5):
		var left := x1 - at
		var most := mini(hi - 1, left - 3)
		var take := clampi(r.randi_range(lo, maxi(lo, most)), 3, left - 3)
		if left - take > 3 and left - take < lo and left - lo >= lo:
			take = left - lo
		out.append([at, at + take])
		at += take
	out.append([at, x1])
	return out


func _strip(l: int, x0: int, x1: int, z0: int, z1: int) -> void:
	for s in _split(x0, x1, 4, 7):
		_add(l, [Rect2i(s[0], z0, s[1] - s[0], z1 - z0)], "", "room")


func _flip() -> void:
	for m in rooms:
		for i in m.rects.size():
			var q: Rect2i = m.rects[i]
			m.rects[i] = Rect2i(gw - q.end.x, q.position.y, q.size.x, q.size.y)
	gallery = Rect2i(gw - gallery.end.x, gallery.position.y, gallery.size.x, gallery.size.y)
	stair_side = 1 - stair_side


func _fill() -> void:
	for m in rooms:
		for l in range(m.l, m.l + m.lv):
			for q in m.rects:
				for z in range(q.position.y, q.end.y):
					for x in range(q.position.x, q.end.x):
						grids[l][z * gw + x] = m.id
	for z in range(gallery.position.y, gallery.end.y):  # the gallery lies over the hall
		for x in range(gallery.position.x, gallery.end.x):
			grids[FIRST][z * gw + x] = corridors[FIRST].id


func at(l: int, x: int, z: int) -> int:
	return grids[l][z * gw + x] if l >= 0 and l < 5 and x >= 0 and z >= 0 and x < gw and z < gd else -1


## The room somebody stands in, {} outside.
func room_at(p: Vector3) -> Dictionary:
	var i := at(clampi(floori((p.y + 0.4) / H) + 1, 0, 4), floori(p.x), floori(p.z))
	return rooms[i] if i >= 0 else {}


## Every metre of wall between two rooms on a floor: [x, z, ax] its middle.
func shared(l: int, a: int, b: int) -> Array:
	var out := []
	for q in rooms[a].rects:
		for x in range(q.position.x, q.end.x):
			for e in [[q.position.y, -1], [q.end.y, 0]]:
				if at(l, x, e[0] + e[1]) == b and at(l, x, e[0] - 1 - e[1]) == a:
					out.append([x + 0.5, float(e[0]), 0])
		for z in range(q.position.y, q.end.y):
			for e in [[q.position.x, -1], [q.end.x, 0]]:
				if at(l, e[0] + e[1], z) == b and at(l, e[0] - 1 - e[1], z) == a:
					out.append([float(e[0]), z + 0.5, 1])
	return out


func _door(l: int, a: int, b: int, kind := "door", where := []) -> Dictionary:
	var e: Array = where
	if e.is_empty():
		var all := shared(l, a, b)
		var good := all.filter(func(q):
			var d := Vector2(1, 0) if q[2] == 0 else Vector2(0, 1)
			return all.any(func(o): return o[2] == q[2] and is_equal_approx(o[0], q[0] + d.x) and is_equal_approx(o[1], q[1] + d.y)) and all.any(func(o): return o[2] == q[2] and is_equal_approx(o[0], q[0] - d.x) and is_equal_approx(o[1], q[1] - d.y)))
		good = good.filter(func(q): return doors.all(func(o): return o.l != l or o.ax != q[2] or Vector2(o.x - q[0], o.z - q[1]).length() > 1.6))
		if good.is_empty():  # only two metres of wall: between them
			for q in all:
				for o in all:
					if o[2] == q[2] and absf(o[0] - q[0]) + absf(o[1] - q[1]) == 1.0:
						var c := [(q[0] + o[0]) / 2.0, (q[1] + o[1]) / 2.0, q[2]]
						if doors.all(func(k): return k.l != l or k.ax != c[2] or Vector2(k.x - c[0], k.z - c[1]).length() > 1.6):
							good.append(c)
		if good.is_empty():
			return {}
		e = good[r.randi() % good.size()]
	var d := {"id": doors.size(), "l": l, "a": a, "b": b, "x": e[0], "z": e[1], "ax": e[2], "w": 1.0, "h": 2.14, "kind": kind, "lock": "", "leaf": null}
	doors.append(d)
	rooms[a].doors.append(d)
	if b >= 0:
		rooms[b].doors.append(d)
	return d


func on(l: int, kind := "room") -> Array:
	return rooms.filter(func(m): return m.l == l and m.kind == kind)


func _uses() -> void:
	# next to the hidden shaft there are books on the ground floor
	var beside := func(l: int) -> int:
		var q: Rect2i = closet.rects[0]
		for x in [q.position.x - 1, q.end.x]:
			var i := at(l, x, 1)
			if i >= 0 and rooms[i].kind == "room":
				return i
		return -1
	closet.beside = [beside.call(0), beside.call(1), beside.call(2), beside.call(3)]
	for l in 4:
		var some := on(l)
		some.sort_custom(func(x, y): return x.big > y.big or x.big == y.big and x.id < y.id)
		var b: int = closet.beside[l]
		match l:
			CELLAR:
				var q: Rect2i = lift.rects[0]
				var mid := Vector2(q.get_center().x, north + 2)
				some.sort_custom(func(x, y): return _gap(x, mid) < _gap(y, mid))
				some[0].use = "fuses"
				fuse_room = some[0]
				_give(some.slice(1), ["workshop", "boiler", "wine", "cold", "wine", "cold"], b)
			GROUND:
				if b >= 0:
					rooms[b].use = "library"
				var small := some.filter(func(m): return m.use == "" and mini(m.rects[0].size.x, m.rects[0].size.y) < 4)
				_give(small, ["pantry", "cloaks"], b)
				var big := some.filter(func(m): return m.use == "")
				_give(big, ["kitchen", "dining", "drawing", "music", "study", "drawing", "study"] if b >= 0 else ["library", "kitchen", "dining", "drawing", "music", "study"], b)
			FIRST:
				if b >= 0:
					rooms[b].use = "bedroom"
				some.reverse()
				_give(some, ["bathroom", "bedroom", "nursery", "bedroom", "study", "sewing", "bedroom"], b)
			SECOND:
				if b >= 0:
					rooms[b].use = "study" if r.randf() < 0.5 else "bedroom"
				some.reverse()
				_give(some, ["linen" if some[0].big < 20 else "servants", "sewing", "servants", "trophies", "bedroom", "nursery", "servants"], b)
	_give(on(ATTIC).filter(func(m): return m.use == ""), ["attic", "attic"], -1)


func _give(some: Array, uses: Array, _b: int) -> void:
	var i := 0
	for m in some:
		if m.use == "":
			m.use = uses[i % uses.size()]
			i += 1


func _gap(m: Dictionary, p: Vector2) -> float:
	return Rect2(m.rects[0]).get_center().distance_to(p) + (6.0 if m.rects[0].position.y < north else 0.0)


func _join() -> void:
	for l in 4:
		var c: Dictionary = corridors[l]
		var w: Rect2i = well.rects[0]
		_door(l, c.id, well.id, "arch", [w.position.x + 1.5, float(w.end.y), 0]).merge({"w": 2.3, "h": 2.5}, true)
		var e: Rect2i = lift.rects[0]
		_door(l, c.id, lift.id, "lift", [e.position.x + 1.0, float(e.end.y), 0]).merge({"w": 1.2, "h": 2.2}, true)
		for m in on(l):
			_door(l, c.id, m.id)
	var h: Rect2i = hall.rects[0]
	var from := h.position.x + (2.3 if stair_side == 0 else 0.7)
	var to := h.end.x - (0.7 if stair_side == 0 else 2.3)
	_door(GROUND, corridors[GROUND].id, hall.id, "arch", [(from + to) / 2, float(h.position.y), 0]).merge({"w": to - from, "h": 2.7}, true)
	front = _door(GROUND, hall.id, -1, "front", [h.position.x + r.randf_range(1.5, h.size.x - 1.5), float(h.end.y), 0])
	front.merge({"w": 1.5, "h": 2.45}, true)
	# the attic: its landing leads on, the master's room only to the lift
	var top: Dictionary = corridors[ATTIC]
	var w: Rect2i = well.rects[0]
	_door(ATTIC, top.id, well.id, "arch", [w.position.x + 1.5, float(w.end.y), 0]).merge({"w": 2.3, "h": 2.4}, true)
	var e: Rect2i = lift.rects[0]
	_door(ATTIC, master.id, lift.id, "lift", [e.position.x + 1.0, float(e.end.y), 0]).merge({"w": 1.2, "h": 2.2}, true)
	for m in on(ATTIC):
		if m.id == master.id:
			continue
		if _door(ATTIC, top.id, m.id).is_empty():
			for o in on(ATTIC):
				if o.id != m.id and o.id != master.id and m.doors.is_empty():
					_door(ATTIC, o.id, m.id)
	# rooms that open into each other: ways round
	for l in range(0, 4):
		var some := on(l)
		for i in some.size():
			for k in range(i + 1, some.size()):
				var m: Dictionary = some[i]
				var n: Dictionary = some[k]
				if m.use in ["bathroom", "pantry", "linen", "cloaks", "fuses"] or n.use in ["bathroom", "pantry", "linen", "cloaks", "fuses"]:
					continue
				if r.randf() < 0.5:
					_door(l, m.id, n.id)
	# from the hall straight into its neighbours
	for m in on(GROUND):
		if m.use in ["drawing", "dining", "music", "study", "library"] and r.randf() < 0.5:
			var where := shared(GROUND, hall.id, m.id).filter(func(q): return q[1] > h.position.y + 5.8 and q[1] < deep - 1.0 and doors.all(func(o): return o.l != GROUND or Vector2(o.x - q[0], o.z - q[1]).length() > 1.6))
			if where:
				_door(GROUND, hall.id, m.id, "door", where[r.randi() % where.size()])
	# the gallery leads into the room beside it
	for m in on(FIRST):
		var where := shared(FIRST, corridors[FIRST].id, m.id).filter(func(q): return q[2] == 1 and q[1] > h.position.y + 1.2 and q[1] < deep - 1.0 and absf(q[0] - gallery.get_center().x) < 1.6 and doors.all(func(o): return o.l != FIRST or Vector2(o.x - q[0], o.z - q[1]).length() > 1.6))
		if where and m.use != "bathroom" and r.randf() < 0.8:
			_door(FIRST, corridors[FIRST].id, m.id, "door", where[r.randi() % where.size()])


func _name() -> void:
	var many := {}
	for m in rooms:
		many[m.use] = many.get(m.use, 0) + 1
	var n := {}
	for m in rooms:
		n[m.use] = n.get(m.use, 0) + 1
		m.name = m.use if many[m.use] == 1 else "%s %d" % [m.use, n[m.use]]


## The floor between the walls of a room (its first part), x and z.
func inside(m: Dictionary, part := 0) -> Rect2:
	return Rect2(m.rects[part]).grow(-THICK / 2)


## What a player reads.
const CALLED := {"fuses": "fuse room", "wine": "wine cellar", "cold": "cold store", "boiler": "boiler room", "drawing": "drawing room", "dining": "dining room", "music": "music room", "servants": "servants' room", "sewing": "sewing room",
	"trophies": "trophy room", "linen": "linen room", "cloaks": "cloakroom", "attic": "attic", "master": "master's room", "closet": "hidden shaft", "well": "back stairs"}
const FLOORS := ["cellar", "ground floor", "first floor", "second floor", "attic"]


static func called(m: Dictionary) -> String:
	return CALLED.get(m.use, m.use)


## The same with its floor: there may be three bedrooms.
static func place_of(m: Dictionary) -> String:
	return called(m) if m.use in ["attic", "wine"] else "%s, %s" % [called(m), FLOORS[m.l]]
