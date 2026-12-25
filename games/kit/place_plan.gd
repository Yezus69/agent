extends RefCounted
## PLANS: rooms and the ways between them, laid out by chance or drawn by hand, then built with walls, doors, stairs, furniture, lamps and the teacher's roads.
##
##     var plan = Place.Plan.new(place, {"high": 4.5, "title": "crypt "})
##     plan.wander({"rooms": 12, "floors": 2, "locks": 1, "loops": 0.4, "uses": ["store", "library", "shrine"], "first": "entrance", "last": "throne"})
##     plan.raise({"wall": "mossy stone wall", "floor": "stone tiles", "ceil": "rough stone wall", "trim": "castle wall", "stairs": "stone tiles", "rail": "wood", "light": "torch"})
##     player.position = plan.rooms[plan.first].hub;   var chest = plan.rooms[plan.last].nook     # {"at", "yaw"}
##
## Three ways to a plan (one square is `cell` metres, 3 by itself, 2 is narrow; floors are `high` metres apart, a room of n storeys is n times as high):
##   wander   a chain of rooms with side rooms, floors, passages, loops, locked ways. Whatever chance does: every room can be reached, and the key of each lock
##            lies on this side of its door. The last room lies behind the last lock.
##   house    a hallway through every floor with rooms on both sides and one stairwell
##   draw     drawn by hand with letters:
##       plan.draw([["kkhhh", "kkhhh", "sshhh", "sshhh", "sshhh"],           # the ground floor, north on top
##                  ["ggggg", "gg...", ".....", ".....", "....."]],          # above it: a gallery around the open upper half of the hall
##                 {"k": "kitchen", "h": ["hall", 2], "s": ["stairs", "south"], "g": "gallery"},
##                 ["k-h door", "h-s arch", "s-g arch", "h-. door east", "g-h rail"], "h", "g")
##     Stairs that turn climb away from their foot and come back: they need 2 x 3 squares of 3 m, with "straight" as a third word 1 x 4; foot and head are at the side
##     they start from (turning) or at both ends (straight). Rooms may be crooked, as the gallery here.
## Then raise(look) builds it where place.frame is. look:
##   surfaces     wall floor ceil trim stairs rail beams(left out: none) pillar outside(walls seen from the open) roof
##   shape        arches true, skirt 0.3 (board along the walls), windows 0.4 (share of outer wall pieces that have one), window Vector2(1.0, 1.4), sill 1.1, round 10 (sides of pillars)
##   light        "torch" "lamp" "none", tone Color;  furnish false: empty rooms;  rugs [Color, ...]
##   uses         {"bath": {"wall": "tiles #9fcbd6"}} other surfaces for rooms of this use
## Afterwards, all in the measures of the game (the building may stand turned and moved):
##   rooms[i]     id, name, use, floor, region (how many locks lie before it), depth (doors from the start), leaf (a dead end), main (on the way to the last room),
##                hub (its middle, free), free (places where nothing stands), nook {"at", "yaw"}, box (AABB), links (ids)
##   links[i]     how "door" "arch" "open" "rail", at, yaw, wide, high, lock, a, b (rooms, b -1: the open).  keys[i] {"lock", "room", "at", "yaw"}. Doors and keys: example in place.gd
##   Spots are called like the rooms ("library", the second one "library 2"), doorways "library > hall". sound() proves that every room can be reached with the keys.
## What stands in a room of each use: place_uses.gd (entrance store library armoury barracks shrine kitchen study dining throne prison crypt treasury laboratory passage hall
## gallery cellar, living "home kitchen" bath bedroom "child's room" office hallway laundry, bridge lab quarters "engine room" cargo medbay, "machine hall" workshop inn shop).

const NEAR := [Vector2i(0, -1), Vector2i(1, 0), Vector2i(0, 1), Vector2i(-1, 0)]
const Uses := preload("res://kit/place_uses.gd")

var p  # the Place this is built in
var r: RandomNumberGenerator
var cell := 3.0  ## metres per square of the plan
var high := 4.5  ## metres from floor to floor
var slab := 0.3  ## how thick floors are
var thick := 0.4  ## how thick walls are
var rooms := []  ## {id, name, use, floor, rect, cells, levels, region, depth, leaf, main, links}
var links := []  ## {id, a, b, how, floor, cell, dir, wide, high, arch, lock, at, yaw}
var grid := []  ## per floor: cell -> room id
var hole := {}  ## Vector3i(x, floor, z): no floor here
var first := 0  ## id of the room where one starts
var last := 0  ## id of the room where one wants to get to
var keys := []  ## {"lock": name, "room": id, "at"} where the key of each lock is
var look := {}
var stood := Transform3D()  ## where the building stands, known after raise()
var title := ""  ## put before the name of every room, so that several buildings can stand in one game


func _init(place, o := {}) -> void:
	title = o.get("title", "")
	p = place
	r = p.r
	cell = o.get("cell", cell)
	high = o.get("high", high)
	thick = o.get("thick", thick)


# ---- the plan as squares -------------------------------------------------------------------------------------------
func room_at(f: int, c: Vector2i) -> int:
	return grid[f].get(c, -1) if f >= 0 and f < grid.size() else -1


func clear(f: int, box: Rect2i, levels := 1) -> bool:
	if f < 0:
		return false
	for l in levels:
		if f + l >= grid.size():
			continue
		for x in range(box.position.x, box.end.x):
			for z in range(box.position.y, box.end.y):
				if grid[f + l].has(Vector2i(x, z)):
					return false
	return true


func add_room(use: String, f: int, cells: Array, levels := 1) -> Dictionary:
	while grid.size() < f + levels:
		grid.append({})
	var a: Vector2i = cells[0]
	var b: Vector2i = cells[0]
	for c in cells:
		a = Vector2i(mini(a.x, c.x), mini(a.y, c.y))
		b = Vector2i(maxi(b.x, c.x), maxi(b.y, c.y))
	var m := {"id": rooms.size(), "name": "", "use": use, "floor": f, "rect": Rect2i(a, b - a + Vector2i.ONE), "cells": cells, "levels": levels, "region": 0, "depth": 0, "leaf": false, "main": false, "links": [], "parent": -1}
	rooms.append(m)
	for l in levels:
		for c in cells:
			grid[f + l][c] = m.id
			if l > 0:
				hole[Vector3i(c.x, f + l, c.y)] = true
			else:
				hole.erase(Vector3i(c.x, f, c.y))
	return m


func squares(box: Rect2i) -> Array:
	var out := []
	for z in range(box.position.y, box.end.y):
		for x in range(box.position.x, box.end.x):
			out.append(Vector2i(x, z))
	return out


## how: "door", "arch", "open" (no wall at all), "rail" (a railing: seen through, not walked through), "stairs" (inside one room or between two floors)
func link(a: int, b: int, how: String, f: int, c := Vector2i.ZERO, dir := Vector2i.ZERO) -> Dictionary:
	var l := {"id": links.size(), "a": a, "b": b, "how": how, "floor": f, "cell": c, "dir": dir, "lock": "", "wide": 1.6, "high": 2.5, "arch": false}
	links.append(l)
	rooms[a].links.append(l.id)
	if b >= 0:
		rooms[b].links.append(l.id)
	return l


## A door to the open air in the outer wall of room a, on the side dir. -> the link (its name: "outside")
func outside(a: int, dir: Vector2i, how := "door", f := -1) -> Dictionary:
	if f < 0:
		f = rooms[a].floor
	var e: Array = rooms[a].cells.filter(func(c): return room_at(f, c + dir) < 0 and not hole.has(Vector3i(c.x, f, c.y)))
	if e.is_empty():
		return {}
	return link(a, -1, how, f, e[e.size() / 2], dir)


## Every edge between two rooms on a floor, as [cell of a, direction to b].
func shared(a: int, b: int, f: int) -> Array:
	var out := []
	for c in rooms[a].cells:
		if room_at(f, c) != a:
			continue
		for d in NEAR:
			if room_at(f, c + d) == b:
				out.append([c, d])
	return out


## A doorway between two neighbours, at a place chosen by chance away from corners when it can. -> the link, {} if they do not touch
func join(a: int, b: int, how := "door", f := -1) -> Dictionary:
	if f < 0:
		f = rooms[a].floor
	var e := shared(a, b, f).filter(func(x): return not hole.has(Vector3i(x[0].x, f, x[0].y)) and not hole.has(Vector3i(x[0].x + x[1].x, f, x[0].y + x[1].y)))
	for m in [rooms[a], rooms[b]]:  # stairs are entered at their foot
		if m.use == "stairs" and m.floor == f and m.has("dir"):
			e = e.filter(func(x): return _climbed(m, x[0] if m.id == a else x[0] + x[1]) < m.strip)
	if e.is_empty():
		return {}
	var good := e.filter(func(x):
		var s := Vector2i(x[1].y, x[1].x)
		return e.has([x[0] + s, x[1]]) and e.has([x[0] - s, x[1]]))
	var k: Array = good[r.randi() % good.size()] if good else e[e.size() / 2]
	return link(a, b, how, f, k[0], k[1])


## How many squares a square of stairs lies from their foot.
func _climbed(m: Dictionary, q: Vector2i) -> int:
	var o: Vector2i = q - m.rect.position
	var e: Vector2i = m.rect.end - Vector2i.ONE - q
	return o.x if m.dir.x > 0 else e.x if m.dir.x < 0 else o.y if m.dir.y > 0 else e.y


# ---- drawn by hand --------------------------------------------------------------------------------------------------
## Floors drawn with letters, the lowest first, each a list of rows (north, -z, on top). One letter is one square of `cell` metres, the same letter is one room, "." is nothing.
## uses: {"k": "kitchen", "h": ["hall", 2]} what each letter is; a number after it: storeys high; stairs: "s": ["stairs", "north"] climbs toward the north from its south edge
##       to the floor above (at least 2 squares wide to turn around; "straight" as third word for one flight) and is drawn on the lower floor only.
## ways: ["k-h door", "h-g arch", "h-b rail", "a-b open", "h-s arch", "s-g arch", "h-. door south"] ("-." is a door into the open, with its side; add "lock red" to lock one)
## from, to: the letters of the first and the last room (left out: the first and the last letter drawn).
func draw(floors: Array, uses: Dictionary, ways: Array, from := "", to := "") -> void:
	var ids := {}
	for f in floors.size():
		var cells := {}
		for z in floors[f].size():
			for x in floors[f][z].length():
				var c: String = floors[f][z][x]
				if c not in [".", " "]:
					cells.get_or_add(c, []).append(Vector2i(x, z))
		for c in cells:
			if ids.has(c):
				continue
			var u = uses.get(c, "store")
			var words: Array = u if u is Array else [u]
			var stairs: bool = words[0] == "stairs"
			var m := add_room(words[0], f, cells[c], 2 if stairs else int(words[1]) if words.size() > 1 else 1)
			ids[c] = m.id
			if stairs:
				m.dir = {"north": Vector2i(0, -1), "south": Vector2i(0, 1), "east": Vector2i(1, 0), "west": Vector2i(-1, 0)}[words[1]]
				m.shape = "straight" if words.size() > 2 else "turn"
				m.turn = 1
				m.strip = maxi(1, roundi(1.2 / cell))
				for q in cells[c]:
					var gone := _climbed(m, q)
					var long: int = m.rect.size.x if m.dir.x else m.rect.size.y
					if (gone < m.strip and m.shape == "turn") or (gone >= long - m.strip and m.shape == "straight"):
						hole.erase(Vector3i(q.x, f + 1, q.y))
	for w in ways:
		var t: PackedStringArray = w.split(" ")
		var a: int = ids[t[0][0]]
		if t[0][2] == ".":
			var side: Vector2i = {"north": Vector2i(0, -1), "south": Vector2i(0, 1), "east": Vector2i(1, 0), "west": Vector2i(-1, 0)}[t[2]]
			outside(a, side, t[1])
			continue
		var b: int = ids[t[0][2]]
		var f: int = maxi(rooms[a].floor, rooms[b].floor)
		var l := join(a, b, t[1], f) if t[1] != "rail" else link(a, b, "rail", f)
		if l.is_empty():
			push_error("plan: %s do not touch" % t[0])
			continue
		if t.size() > 3 and t[2] == "lock":
			l.lock = t[3]
			p.locks[t[3]] = true
	first = ids[from] if from else ids.values()[0]
	last = ids[to] if to else ids.values()[-1]
	_depths()
	_regions()
	_names()


# ---- laid out by chance: a wandering chain of rooms with side branches, floors and loops ----------------------------
## o: {"rooms": 10, "floors": 2, "loops": 0.4, "locks": 1, "uses": [...] kinds of rooms by chance, "first": use of the first room, "last": use of the last one,
##     "small": 2, "big": 4 (squares), "halls": 0.3 share of rooms two storeys high (a gallery around one: draw it, see above), "passages": 0.5 share of rooms reached through a passage}
func wander(o := {}) -> void:
	var n: int = o.get("rooms", 10)
	var floors: int = o.get("floors", 2)
	var uses: Array = o.get("uses", ["store", "library", "armoury", "barracks", "shrine", "kitchen", "study"])
	var bag := []
	for k in ceili(n / float(uses.size())) + 1:
		var some := uses.duplicate()
		_mix(some)
		bag += some
	var small: int = o.get("small", 2)
	var big: int = o.get("big", 4)
	var s := _size(small, big)
	first = add_room(o.get("first", "entrance"), 0, squares(Rect2i(Vector2i(-s.x / 2, -s.y), s.max(Vector2i(2, 2))))).id
	var trunk := maxi(3, ceili(n * 0.6))
	var at := first
	var ups := []
	for k in floors - 1:
		ups.append(clampi(roundi((k + 1.0) * trunk / floors), 1, trunk - 1))
	for k in range(1, trunk):
		var up: bool = k in ups
		var to := -1
		var what: String = o.get("last", "throne") if k == trunk - 1 else bag.pop_back()
		var z := _size(small, big)
		if k == trunk - 1:
			z = z.max(Vector2i(3, 3))
		for tries in 4:
			to = _climb(at, what, z, o) if up else _beside(at, what, z, o)
			if to >= 0:
				break
			z = (z - Vector2i.ONE).max(Vector2i(2, 2))
		if to < 0:
			for m in rooms.duplicate():
				if m.use not in ["passage", "stairs"]:
					to = _beside(m.id, what, z, o)
					if to >= 0:
						break
		if to >= 0:
			at = to
	last = at
	for k in n - trunk:  # side branches
		for tries in 12:
			var m: Dictionary = rooms[r.randi() % rooms.size()]
			if m.id == last or m.use in ["stairs", "passage"]:
				continue
			if _beside(m.id, bag[-1], _size(small, big), o) >= 0:
				bag.pop_back()
				break
	_depths()
	_locks(o.get("locks", 1))
	_loops(o.get("loops", 0.4))
	_names()


func _size(small: int, big: int) -> Vector2i:
	return Vector2i(r.randi_range(small, big), r.randi_range(small, big))


## A house: a hallway through the middle of every floor, rooms on both sides of it, one stairwell through all floors, the front door at the end of the hallway.
## o: {"wide": 14, "deep": 11 metres, "floors": [["living", "home kitchen", "bath"], ["bedroom", "bedroom", "bath"]] the uses of the rooms floor by floor from below,
##     "cellar": true if the lowest list lies below the ground, "loops": 0.5 share of neighbours also joined without the hallway, "hall": 2 metres of hallway}
func house(o := {}) -> void:
	cell = o.get("cell", 1.0)
	var lists: Array = o.get("floors", [["living", "home kitchen", "bath"], ["bedroom", "child's room", "bath"]])
	var w := roundi(o.get("wide", 14.0) / cell)
	var d := roundi(o.get("deep", 11.0) / cell)
	var hall := maxi(1, roundi(o.get("hall", 2.0) / cell))
	var front := (d - hall) / 2
	var back := d - hall - front
	var sw := roundi(o.get("stairs", 3.0) / cell)
	var many := lists.size() > 1
	var sx := r.randi_range(1, w - sw - 1) if r.randf() < 0.4 else (w - sw if r.randf() < 0.6 else 0)
	var well := Rect2i(sx, 0, sw, back)
	var stairs := -1
	var halls := []
	for f in lists.size():
		var h := add_room("hallway", f, squares(Rect2i(0, back, w, hall)))
		halls.append(h.id)
		if many and f == 0:
			var s := add_room("stairs", 0, squares(well), lists.size())
			s.shape = "turn"
			s.dir = Vector2i(0, -1)
			s.turn = 1 if r.randf() < 0.5 else -1
			s.strip = maxi(1, roundi(1.2 / cell))
			stairs = s.id
			for l in lists.size():
				for x in well.size.x:
					for z in s.strip:
						hole.erase(Vector3i(well.position.x + x, l, back - 1 - z))
		# the two sides, cut into rooms as wide as their use needs
		var uses: Array = lists[f].duplicate()
		if o.get("shuffle", true):
			_mix(uses)
		var strips := [[Rect2i(0, back + hall, w, front), []]]
		if many:
			if well.position.x > 1:
				strips.append([Rect2i(0, 0, well.position.x, back), []])
			if w - well.end.x > 1:
				strips.append([Rect2i(well.end.x, 0, w - well.end.x, back), []])
		else:
			strips.append([Rect2i(0, 0, w, back), []])
		for u in uses:  # each room goes to the side with most width left per room
			var best: Array = strips[0]
			for t in strips:
				if t[0].size.x / (t[1].reduce(func(a, x): return a + _need(x), 0.0) + _need(u)) > best[0].size.x / (best[1].reduce(func(a, x): return a + _need(x), 0.0) + _need(u)):
					best = t
			best[1].append(u)
		for t in strips:
			if t[1].is_empty():
				t[1].append("office" if t[0].size.x * cell > 2.5 else "laundry")
			var sum: float = t[1].reduce(func(a, x): return a + _need(x), 0.0)
			var x0: int = t[0].position.x
			var done := 0.0
			var last_room := -1
			for i in t[1].size():
				done += _need(t[1][i])
				var x1: int = t[0].position.x + roundi(t[0].size.x * done / sum)
				if x1 <= x0:
					continue
				var m := add_room(t[1][i], f, squares(Rect2i(x0, t[0].position.y, x1 - x0, t[0].size.y)))
				join(h.id, m.id, "door")
				if last_room >= 0 and m.use not in ["bath", "bedroom"] and rooms[last_room].use not in ["bath", "bedroom"] and r.randf() < o.get("loops", 0.5):
					join(last_room, m.id, "arch")
				last_room = m.id
				x0 = x1
		if many:
			join(h.id, stairs, "open", f)
	first = halls[1 if o.get("cellar", false) else 0]
	last = rooms.filter(func(m): return m.floor == lists.size() - 1 and m.use not in ["hallway", "stairs"])[-1].id
	ground = 1 if o.get("cellar", false) else 0
	outside(first, Vector2i(-1, 0))
	if r.randf() < o.get("back door", 0.5):
		outside(first, Vector2i(1, 0))
	_depths()
	_names()


var ground := 0  ## the floor that lies on the ground


func _need(use: String) -> float:
	return {"bath": 2.4, "laundry": 2.0, "living": 5.5, "throne": 7.0, "dining": 5.0, "hall": 7.0, "inn": 6.0}.get(use, 4.0)


func _mix(a: Array) -> void:
	for i in range(a.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var t = a[i]
		a[i] = a[j]
		a[j] = t


## A new room next to an old one, straight through a door or by a passage. -> its id, -1 if there was no room for it
func _beside(from: int, use: String, size: Vector2i, o: Dictionary) -> int:
	var m: Dictionary = rooms[from]
	var f: int = m.floor
	for tries in 40:
		var c: Vector2i = m.cells[r.randi() % m.cells.size()]
		var d: Vector2i = NEAR[r.randi() % 4]
		if room_at(f, c + d) == from or hole.has(Vector3i(c.x, f, c.y)):
			continue
		var long: int = r.randi_range(1, 3) if r.randf() < o.get("passages", 0.5) else 0
		var e := c + d * (1 + long)
		var side := Vector2i(absi(d.y), absi(d.x))
		var wide: int = size.x if d.x == 0 else size.y
		var slide := r.randi_range(0, wide - 1)
		var a := e - side * slide
		if d.x < 0 or d.y < 0:
			a += d * ((size.x if d.x != 0 else size.y) - 1)
		var box := Rect2i(a, size)
		var levels := 2 if size.x >= 3 and size.y >= 3 and r.randf() < o.get("halls", 0.3) else 1
		var way := Rect2i()
		if long:
			way = Rect2i(c + d, Vector2i.ONE).merge(Rect2i(c + d * long, Vector2i.ONE))
			if not clear(f, way):
				continue
		if not clear(f, box, levels) or (long and box.intersects(way)):
			continue
		var n := add_room(use, f, squares(box), levels)
		n.parent = from
		if long:
			var w := add_room("passage", f, squares(way))
			w.parent = from
			n.parent = w.id
			link(from, w.id, "arch" if r.randf() < 0.5 else "door", f, c, d)
			link(w.id, n.id, "door", f, c + d * long, d)
		else:
			link(from, n.id, "arch" if r.randf() < 0.3 else "door", f, c, d)
		return n.id
	return -1


## Stairs next to a room and a new room at their upper end.
func _climb(from: int, use: String, size: Vector2i, o: Dictionary) -> int:
	var m: Dictionary = rooms[from]
	var f: int = m.floor
	for tries in 60:
		var c: Vector2i = m.cells[r.randi() % m.cells.size()]
		var d: Vector2i = NEAR[r.randi() % 4]
		if room_at(f, c + d) == from or hole.has(Vector3i(c.x, f, c.y)):
			continue
		var straight := r.randf() < 0.5
		var side := Vector2i(-d.y, d.x)  # to the right when looking along d
		var long := ceili((high * 1.7) / cell) + 2 if straight else ceili((high * 0.87 + 1.8) / cell) + 1
		var cells := []
		var turn := 1 if r.randf() < 0.5 else -1
		for i in long:
			cells.append(c + d * (1 + i))
			if not straight:
				cells.append(c + d * (1 + i) + side * turn)
		var ok := true
		for x in cells:
			for l in 2:
				if room_at(f + l, x) >= 0:
					ok = false
		if not ok:
			continue
		# where the upper end leads
		var head: Vector2i = c + d * long if straight else c + d + side * turn
		var out: Array = [d, side, -side] if straight else [side * turn, -d]
		_mix(out)
		for g in out:
			var e: Vector2i = head + g
			var lat := Vector2i(absi(g.y), absi(g.x))
			for more in 6:
				var a: Vector2i = e - lat * r.randi_range(0, (size.x if g.x == 0 else size.y) - 1)
				if g.x < 0 or g.y < 0:
					a += g * ((size.x if g.x != 0 else size.y) - 1)
				var box := Rect2i(a, size)
				if cells.any(func(x): return box.has_point(x)) or not clear(f + 1, box):
					continue
				var s := add_room("stairs", f, cells, 2)
				s.parent = from
				s.shape = "straight" if straight else "turn"
				s.dir = d
				s.turn = turn
				s.strip = 1
				for x in cells:
					hole[Vector3i(x.x, f + 1, x.y)] = true
				if straight:
					hole.erase(Vector3i(head.x, f + 1, head.y))
				else:
					for x in [c + d, c + d + side * turn]:
						hole.erase(Vector3i(x.x, f + 1, x.y))
				var n := add_room(use, f + 1, squares(box))
				n.parent = s.id
				link(from, s.id, "arch", f, c, d)
				link(s.id, n.id, "door", f + 1, head, g)
				return n.id
	return -1


func _depths() -> void:
	for m in rooms:
		m.depth = -1
	rooms[first].depth = 0
	var line := [first]
	while line:
		var a: int = line.pop_front()
		for i in rooms[a].links:
			var l: Dictionary = links[i]
			if l.how == "rail":
				continue
			var b: int = l.b if l.a == a else l.a
			if b < 0:
				continue
			if rooms[b].depth < 0:
				rooms[b].depth = rooms[a].depth + 1
				rooms[b].parent = a
				line.append(b)
	for m in rooms:
		m.leaf = m.links.size() == 1 and m.id != first
		m.main = false
	var k := last
	while k != first and k >= 0:
		rooms[k].main = true
		k = rooms[k].parent
	rooms[first].main = true


## Shut doors on the way to the last room, each key in a part that is open before its door: far from the door, in a dead end if there is one.
func _locks(n: int) -> void:
	var way := []
	var k := last
	while k != first:
		for i in rooms[k].links:
			var l: Dictionary = links[i]
			if (l.a if l.b == k else l.b) == rooms[k].parent:
				if l.how in ["door", "arch"] and rooms[rooms[k].parent].use != "stairs":
					way.push_front(l)
				break
		k = rooms[k].parent
	n = mini(n, way.size())
	var names := ["red", "blue", "green", "yellow", "white"]
	_mix(names)
	names = (names + ["star", "heart", "moon", "sun", "diamond", "cross"]).filter(func(x): return not p.locks.has(x))
	var from := 0
	for i in n:
		var to: int = clampi(roundi((i + 1.0) * way.size() / n) - 1, from, way.size() - 1)
		if i < n - 1 and to > from and r.randf() < 0.4:
			to -= 1
		var l: Dictionary = way[to]
		l.lock = names[i % names.size()]
		l.how = "door"
		p.locks[l.lock] = true
		_regions()
		var before := rooms.filter(func(m): return m.region == i and m.use not in ["passage", "stairs"] and m.id != first)
		if before.is_empty():
			before = [rooms[first]]
		before.sort_custom(func(a, b): return _worth(a) > _worth(b))
		keys.append({"lock": l.lock, "room": before[0].id, "link": l.id})
		before[0].key = l.lock
		from = mini(to + 1, way.size() - 1)
		if to + 1 >= way.size():
			break
	_regions()


func _worth(m: Dictionary) -> float:
	return m.depth + (4.0 if m.leaf else 0.0) + (-3.0 if m.main else 0.0) + (-20.0 if m.has("key") else 0.0) + m.id * 0.001


## region: how many locks lie between the first room and this one.
func _regions() -> void:
	for m in rooms:
		m.region = -1
	rooms[first].region = 0
	var line := [first]
	while line:
		var a: int = line.pop_front()
		for i in rooms[a].links:
			var l: Dictionary = links[i]
			if l.how == "rail":
				continue
			var b: int = l.b if l.a == a else l.a
			if b < 0:
				continue
			if rooms[b].region < 0:
				rooms[b].region = rooms[a].region + (1 if l.lock else 0)
				line.append(b)


## Doors between neighbours that are not yet joined, never around a lock.
func _loops(share: float) -> void:
	for a in rooms:
		for b in rooms:
			if b.id <= a.id or a.region != b.region or a.floor != b.floor or a.use == "stairs" or b.use == "stairs":
				continue
			if a.links.any(func(i): return links[i].a == b.id or links[i].b == b.id):
				continue
			if absi(a.depth - b.depth) < 2 and a.use != "passage":
				continue
			if r.randf() < share and shared(a.id, b.id, a.floor):
				join(a.id, b.id, "arch" if r.randf() < 0.4 else "door")
	for m in rooms:
		m.leaf = m.links.size() == 1 and m.id != first


func _names() -> void:
	var n := {}
	for m in rooms:
		n[m.use] = n.get(m.use, 0) + 1
		m.name = title + (m.use if n[m.use] == 1 else "%s %d" % [m.use, n[m.use]])
	for l in links:
		l.name = "%s - %s" % [rooms[l.a].name, rooms[l.b].name if l.b >= 0 else "outside"]


## Is every key reachable before its door, and every room after all doors? For tests.
func sound() -> bool:
	var have := {}
	for rounds in rooms.size() + 2:
		var got := {first: true}
		var line := [first]
		while line:
			var a: int = line.pop_front()
			for i in rooms[a].links:
				var l: Dictionary = links[i]
				if l.how == "rail" or l.b < 0 or (l.lock and not have.has(l.lock)):
					continue
				var b: int = l.b if l.a == a else l.a
				if not got.has(b):
					got[b] = true
					line.append(b)
		if got.size() == rooms.size():
			return true
		var more := false
		for k in keys:
			if got.has(k.room) and not have.has(k.lock):
				have[k.lock] = true
				more = true
		if not more:
			return false
	return false


# ---- built ---------------------------------------------------------------------------------------------------------
func at(c, f: int) -> Vector3:  ## the middle of a square
	return Vector3((c.x + 0.5) * cell, f * high, (c.y + 0.5) * cell)


func inside(m: Dictionary) -> Rect2:  ## a room's floor between its walls, in metres (x, z)
	return Rect2(Vector2(m.rect.position) * cell, Vector2(m.rect.size) * cell).grow(-thick / 2)


## How wide an opening can be at a link before it runs into the next wall.
func _room_for(l: Dictionary) -> float:
	var s := Vector2i(absi(l.dir.y), absi(l.dir.x))
	var least := 99
	for e in [s, -s]:
		var n := 0
		while n < 3 and room_at(l.floor, l.cell + e * (n + 1)) == l.a and room_at(l.floor, l.cell + e * (n + 1) + l.dir) == l.b:
			n += 1
		least = mini(least, n)
	return (2 * least + 1) * cell - thick - 0.4


func _part(m, part: String):
	var by: Dictionary = look.get("uses", {}).get(m.use, {}) if m else {}
	return by.get(part, look.get(part, look.get("wall")))


## Builds everything. look: surfaces by part {"wall", "floor", "ceil", "trim", "outside", "roof", "rail", "stairs"} and "uses": {"kitchen": {"floor": ...}} for rooms that differ,
## "windows": share of outer walls with a window, "glass": surface behind windows, "light": "torch" | "lamp" | "none", "tone": colour of the light, "furnish": false for bare rooms
func raise(look_: Dictionary) -> void:
	look = look_
	for l in links:
		if l.how in ["door", "arch", "open"]:
			l.arch = look.get("arches", true)
			var room := _room_for(l)
			l.wide = clampf(room, 1.2, 1.6)
			if l.how == "arch":
				l.wide = clampf(room, 1.2, 2.2)
				l.high = minf(high - slab - 0.4, 3.0)
			l.high = minf(l.high, high - slab - 0.15)
			var c := at(l.cell, l.floor)
			l.at = c + Vector3(l.dir.x, 0, l.dir.y) * cell / 2
			l.yaw = atan2(-l.dir.x, -l.dir.y)
	for m in rooms:
		var a := Vector3(m.rect.position.x, 0, m.rect.position.y) * cell + Vector3(0, m.floor * high, 0)
		p.insides.append(p.frame * AABB(a, Vector3(m.rect.size.x * cell, high * m.levels, m.rect.size.y * cell)))
	_floors()
	_walls()
	for m in rooms:
		if m.use == "stairs":
			_stairs(m)
	_ways()
	for m in rooms:
		if m.use != "stairs":
			Uses.furnish(self, m)
	# from now on all places are told in the measures of the game, wherever the building stands
	stood = p.frame
	var turn := stood.basis.get_euler().y
	for m in rooms:
		m.hub = stood * m.get("hub", at(m.cells[0], m.floor))
		m.free = m.get("free", []).map(func(v): return stood * v)
		if m.has("nook"):
			m.nook.at = stood * m.nook.at
			m.nook.yaw += turn
		m.box = stood * AABB(Vector3(m.rect.position.x * cell, m.floor * high, m.rect.position.y * cell), Vector3(m.rect.size.x * cell, high * m.levels, m.rect.size.y * cell))
	for l in links:
		if l.has("at"):
			l.at = stood * l.at
			l.yaw += turn
	for k in keys:
		k.at = rooms[k.room].get("nook", {"at": rooms[k.room].hub}).at
		k.yaw = rooms[k.room].get("nook", {"yaw": 0.0}).yaw
		p.mark("key", k.at, k.yaw, rooms[k.room].name)


func _floors() -> void:
	for f in grid.size() + 1:
		var todo := {}
		for g in [f - 1, f]:
			if g >= 0 and g < grid.size():
				for c in grid[g]:
					todo[c] = true
		var kind := {}
		for c in todo:
			var up := room_at(f, c)
			var low := room_at(f - 1, c)
			if hole.has(Vector3i(c.x, f, c.y)) or (up < 0 and low >= 0 and rooms[low].get("open", false)):
				continue
			kind[c] = Vector2i(up, low)
		while kind:
			var c: Vector2i = kind.keys()[0]
			for e in kind:
				if e.y < c.y or e.y == c.y and e.x < c.x:
					c = e
			var k: Vector2i = kind[c]
			var w := 1
			while kind.get(c + Vector2i(w, 0)) == k:
				w += 1
			var h := 1
			while range(w).all(func(i): return kind.get(c + Vector2i(i, h)) == k):
				h += 1
			for x in w:
				for z in h:
					kind.erase(c + Vector2i(x, z))
			var a := Vector3(c.x * cell, f * high, c.y * cell)
			var b := a + Vector3(w * cell, 0, h * cell)
			p.block(Vector3((a.x + b.x) / 2, a.y - slab, (a.z + b.z) / 2), Vector3(b.x - a.x, slab, b.z - a.z))
			var top = _part(rooms[k.x], "floor") if k.x >= 0 else look.get("roof", look.get("floor"))
			p.quad(top, Vector3(a.x, a.y, b.z), Vector3(b.x, a.y, b.z), Vector3(b.x, a.y, a.z), Vector3(a.x, a.y, a.z))
			var dn := Vector3(0, -slab, 0)
			if k.y >= 0:
				p.quad(_part(rooms[k.y], "ceil"), Vector3(a.x, a.y, a.z) + dn, Vector3(b.x, a.y, a.z) + dn, Vector3(b.x, a.y, b.z) + dn, Vector3(a.x, a.y, b.z) + dn, 0.8, 0.8)
			for d in NEAR:  # edges over a hole
				for i in (w if d.x == 0 else h):
					var e: Vector2i = c + (Vector2i(i, 0 if d.y < 0 else h - 1) if d.x == 0 else Vector2i(0 if d.x < 0 else w - 1, i))
					if hole.has(Vector3i(e.x + d.x, f, e.y + d.y)) and room_at(f, e + d) >= 0:
						var m := at(e, f) + Vector3(d.x, 0, d.y) * cell / 2
						var s := Vector3(-d.y, 0, d.x) * cell / 2
						p.quad(look.get("trim"), m - s + dn, m + s + dn, m + s, m - s)


func _walls() -> void:
	for f in grid.size():
		var a := Vector2i(9999, 9999)
		var b := -a
		for c in grid[f]:
			a = Vector2i(mini(a.x, c.x), mini(a.y, c.y))
			b = Vector2i(maxi(b.x, c.x), maxi(b.y, c.y))
		if grid[f].is_empty():
			continue
		for z in range(a.y, b.y + 2):
			_line(f, Vector2i(a.x, z), Vector2i(1, 0), Vector2i(0, -1), b.x - a.x + 1)
		for x in range(a.x, b.x + 2):
			_line(f, Vector2i(x, a.y), Vector2i(0, 1), Vector2i(-1, 0), b.y - a.y + 1)


## Along one line of the plan: every stretch between the same two rooms is one wall.
func _line(f: int, from: Vector2i, step: Vector2i, back: Vector2i, n: int) -> void:
	var i := 0
	while i < n:
		var c := from + step * i
		var one := room_at(f, c)
		var two := room_at(f, c + back)
		var k := i + 1
		while k < n and room_at(f, from + step * k) == one and room_at(f, from + step * k + back) == two:
			k += 1
		if one != two:
			_stretch(f, from + step * i, step, back, k - i, one, two)
		i = k


func _stretch(f: int, c: Vector2i, step: Vector2i, back: Vector2i, n: int, one: int, two: int) -> void:
	var a := Vector3(c.x * cell, f * high, c.y * cell)
	var d := Vector3(step.x, 0, step.y)
	var holes := []
	for l in links:
		if l.floor != f or not (l.a == one and l.b == two or l.a == two and l.b == one):
			continue
		if l.how == "open":
			return
		if l.how == "rail":
			p.railing([a, a + d * n * cell], look.get("rail", look.get("trim")), look.get("rails", "bars"))
			return
		if l.how in ["door", "arch"]:
			var x: float = (l.at - a).dot(d)
			if x > 0 and x < n * cell and absf((l.at - a).dot(Vector3(back.x, 0, back.y))) < 0.1:
				holes.append({"at": x + thick / 2, "wide": l.wide, "high": l.high, "arch": l.arch})
	var m1 = rooms[one] if one >= 0 else null
	var m2 = rooms[two] if two >= 0 else null
	var out: bool = one < 0 or two < 0
	var in_: Dictionary = m1 if m1 else m2
	if out and look.get("windows", 0.0) > 0 and in_.use != "stairs" and f >= ground:  # none below the ground
		for i in n:
			var x := (i + 0.5) * cell + thick / 2
			var e := c + step * i
			if holes.all(func(h): return absf(h.at - x) > 2.0) and p.r.randf() < look.windows:
				var w: float = look.get("window", Vector2(1.2, 1.5)).x
				var h: float = look.get("window", Vector2(1.2, 1.5)).y
				holes.append({"at": x, "wide": w, "high": h, "sill": look.get("sill", 1.1), "arch": look.get("arches", true), "glass": look.get("glass")})
				if not in_.has("windows"):
					in_.windows = []
				in_.windows.append(a + d * (x - thick / 2))
	var e := d * (thick / 2 - 0.01)
	var side := {"trim": look.get("trim"), "skirt": look.get("skirt", 0.0), "top": out and room_at(f + 1, c) < 0 and room_at(f + 1, c + back) < 0}
	# from a along d the right side is `back` for a line down (z) and the room itself for a line across (x)
	var right = m1 if step.x == 1 else m2
	var left = m2 if step.x == 1 else m1
	side.right = _part(right, "wall") if right else look.get("outside", look.get("wall"))
	side.left = _part(left, "wall") if left else look.get("outside", look.get("wall"))
	if right == null and f == 0 and look.get("buried", false):
		side.right = null
	if left == null and look.get("buried", false):
		side.left = null
	p.wall(a - e, a + d * n * cell + e, high, thick, side, holes)


## A frame whose origin is the middle of the front edge of a stairwell, looking into it along -z.
func _stairs(m: Dictionary) -> void:
	var was: Transform3D = p.frame
	var d := Vector3(m.dir.x, 0, m.dir.y)
	var side := d.cross(Vector3.UP)  # to the right when looking along d
	var c: Vector2 = Vector2(m.rect.position) + Vector2(m.rect.size) / 2.0
	var long: float = (m.rect.size.x if m.dir.x else m.rect.size.y) * cell
	var w: float = (m.rect.size.y if m.dir.x else m.rect.size.x) * cell - thick
	var strip: float = m.strip * cell
	p.frame = p.frame * Transform3D(Basis(side, Vector3.UP, -d), Vector3(c.x * cell, m.floor * high, c.y * cell) - d * long / 2)
	var s = look.get("stairs", look.get("floor"))
	var trim = look.get("trim")
	var rail = look.get("rail", trim)
	var kind: String = look.get("rails", "bars")
	var what := {"side": trim, "rails": rail, "kind": kind}
	var ends := []
	for k in m.levels - 1:
		var name_: String = m.name + ("" if k == 0 else " up %d" % (k + 1))
		var y0: float = k * high
		var y: float = y0 + high
		if m.shape == "straight":
			var z0 := -strip
			var z1 := -long + strip
			p.stairs(Vector3(0, y0, z0), Vector3(0, y, z1), w, s, what)
			ends.append([p.spot(name_ + " foot", Vector3(0, y0, z0 + 0.6), 0.9), p.spot(name_ + " head", Vector3(0, y, z1 - 0.7), 0.9)])
			p.road(ends[-1][0], ends[-1][1])
		else:
			var t: float = m.turn
			var fw := w / 2 - 0.08
			var x := fw / 2 + 0.08
			var land := clampf(fw, 1.2, 2.2)
			var z0 := -strip
			var z1 := -long + thick / 2 + land
			var thin := what.duplicate()
			thin.solid = false
			p.stairs(Vector3(-x * t, y0, z0), Vector3(-x * t, y0 + high / 2, z1), fw, s, what if k == 0 else thin)
			p.box(Vector3(0, y0 + high / 2 - 0.3, z1 - land / 2), Vector3(w, 0.3, land), s)
			p.stairs(Vector3(x * t, y0 + high / 2, z1), Vector3(x * t, y, z0), fw, s, thin)
			if k == 0:
				p.box(Vector3(x * t, 0, z0 - 0.35), Vector3(fw + 0.1, high - 0.55, 0.12), _part(m, "wall"), 0.0, "b")  # closes the dead corner below
			p.railing([Vector3(0, y0, z0), Vector3(0, y0 + high / 2, z1)], rail, kind)
			p.railing([Vector3(0, y0 + high / 2, z1), Vector3(0, y, z0)], rail, kind)
			if k == m.levels - 2:
				p.railing([Vector3(-w / 2 * t, y, z0 + 0.06), Vector3(0, y, z0 + 0.06)], rail, kind)
			var a: String = p.spot(name_ + " foot", Vector3(-x * t, y0, z0 + minf(0.6, strip * 0.5)), 0.8)
			var b: String = p.spot(name_ + " turn", Vector3(-x * t, y0 + high / 2, z1 - land / 2), 0.8)
			var g: String = p.spot(name_ + " turn 2", Vector3(x * t, y0 + high / 2, z1 - land / 2), 0.8)
			var e: String = p.spot(name_ + " head", Vector3(x * t, y, z0 + minf(0.6, strip * 0.5)), 0.8)
			p.road(a, b)
			p.road(b, g)
			p.road(g, e)
			if ends:
				p.road(ends[-1][1], a)
			ends.append([a, e])
		p.lamp(Vector3(0, y + minf(1.8, high - 1.2), -strip), look.get("tone", Color(1, 0.75, 0.45)), 1.6, 10.0)
	m.ends = ends
	p.frame = was


## Spots at every door and in every room, roads between them; what must stay free of furniture is kept in room.lanes.
func _ways() -> void:
	for m in rooms:
		m.lanes = []
		m.doors = []
	for l in links:
		if l.how not in ["door", "arch", "open"]:
			continue
		var d := Vector3(l.dir.x, 0, l.dir.y)
		var pair := []
		for e in [[l.a, -1.0], [l.b, 1.0]]:
			if e[0] < 0:
				var o: String = title + "outside " + rooms[l.a].name
				l.out = p.spot(o, l.at + d * (thick / 2 + 1.1), 1.0)
				pair.append(o)
				continue
			var m: Dictionary = rooms[e[0]]
			var other: String = rooms[l.b if e[0] == l.a else l.a].name if l.b >= 0 else "outside"
			var n := "%s > %s" % [m.name, other]
			if p.spots.has(n):
				n += " %d" % l.id
			var pos: Vector3 = l.at + d * e[1] * ((thick / 2 + 0.8) if m.use != "stairs" else minf(thick / 2 + 0.8, m.strip * cell * 0.45))
			p.spot(n, pos, 0.8)
			m.doors.append({"spot": n, "at": pos, "link": l.id, "floor": l.floor})
			m.lanes.append([Vector2(l.at.x, l.at.z), Vector2(pos.x, pos.z) + Vector2(d.x, d.z) * e[1] * 0.4])
			pair.append(n)
		var key: String = l.lock
		p.road(pair[0], pair[1], "door", func(): return p.is_open(key) if key else true)
	for m in rooms:
		if m.use == "stairs":
			for e in m.doors:
				var k: int = e.floor - m.floor
				p.road(e.spot, m.ends[k][0] if k < m.ends.size() else m.ends[-1][1])
				if k > 0 and k < m.ends.size():
					p.road(e.spot, m.ends[k - 1][1])
			continue
		if m.cells.size() < m.rect.size.x * m.rect.size.y:
			_bent(m)
			continue
		var box := inside(m)
		var c := box.get_center()
		var hub := Vector3(c.x, m.floor * high, c.y)
		p.spot(m.name, hub, 1.2)
		m.hub = hub
		var thin := minf(box.size.x, box.size.y) < 2.8 and maxf(box.size.x, box.size.y) > 4.0
		var line := [[0.0, m.name]]  # in a narrow room everybody walks along its middle line
		for e in m.doors:
			var o := Vector2(e.at.x, e.at.z)
			if thin:
				var q := Vector2(o.x, c.y) if box.size.x > box.size.y else Vector2(c.x, o.y)
				var t := q.x - c.x + q.y - c.y
				var n: String = m.name
				for l in line:
					if absf(l[0] - t) < 0.7:
						n = l[1]
						t = NAN
						break
				if not is_nan(t):
					n = p.spot("%s / %d" % [m.name, line.size()], Vector3(q.x, hub.y, q.y), 0.9)
					line.append([t, n])
				p.road(e.spot, n)
				m.lanes.append([o, q])
			else:
				p.road(e.spot, m.name)
				m.lanes.append([o, c])
		if line.size() > 1:
			line.sort_custom(func(a, b): return a[0] < b[0])
			for i in line.size() - 1:
				p.road(line[i][1], line[i + 1][1])
			m.lanes.append([c + (Vector2(line[0][0], 0) if box.size.x > box.size.y else Vector2(0, line[0][0])), c + (Vector2(line[-1][0], 0) if box.size.x > box.size.y else Vector2(0, line[-1][0]))])


## The roads through a room that is no rectangle: around its corners, straight wherever one can walk straight.
func _bent(m: Dictionary) -> void:
	var mid := Vector2(m.rect.position) + Vector2(m.rect.size) / 2 - Vector2(0.5, 0.5)
	var hub: Vector2i = m.cells.reduce(func(a, b): return a if mid.distance_to(Vector2(a)) <= mid.distance_to(Vector2(b)) else b)
	m.hub = at(hub, m.floor)
	p.spot(m.name, m.hub, 1.2)
	var next := {hub: hub}  # square -> the next one on the way to the middle
	var line := [hub]
	while line:
		var q: Vector2i = line.pop_front()
		for d in NEAR:
			if room_at(m.floor, q + d) == m.id and not next.has(q + d):
				next[q + d] = q
				line.append(q + d)
	var told := {hub: m.name}
	for e in m.doors:
		var o := Vector2(e.at.x, e.at.z)
		var q := Vector2i((o / cell).floor())
		var name_: String = e.spot
		while next.has(q):
			var to: Vector2i = next[q] if _straight(m, o, (Vector2(next[q]) + Vector2(0.5, 0.5)) * cell) else q
			while to != hub and _straight(m, o, (Vector2(next[to]) + Vector2(0.5, 0.5)) * cell):
				to = next[to]
			var c := at(to, m.floor)
			var known := told.has(to)
			if not known:
				told[to] = p.spot("%s / %d" % [m.name, told.size()], c, 0.9)
			p.road(name_, told[to])
			m.lanes.append([o, Vector2(c.x, c.z)])
			if known or (to == q and o == Vector2(c.x, c.z)):
				break
			name_ = told[to]
			o = Vector2(c.x, c.z)
			q = to


func _straight(m: Dictionary, a: Vector2, b: Vector2) -> bool:
	var side := (b - a).normalized().orthogonal() * 0.65
	var n := maxi(1, ceili(a.distance_to(b) / 0.3))
	for i in n + 1:
		for e in [-1.0, 1.0]:
			if room_at(m.floor, Vector2i(((a.lerp(b, float(i) / n) + side * e) / cell).floor())) != m.id:
				return false
	return true
