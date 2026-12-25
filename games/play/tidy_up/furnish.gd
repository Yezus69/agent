extends RefCounted
## Puts things into the rooms of house.gd: against walls, in the middle, on the walls. Nothing blocks a door, a window or the way to a thing one needs.
## Keeps the map of free floor for whoever walks, and a list of tops where small things can lie.

const Build := preload("res://play/tidy_up/build.gd")
const UP := Vector3.UP
const SIDES := [Vector2(1, 0), Vector2(-1, 0), Vector2(0, 1), Vector2(0, -1)]

var h  # the house
var r: RandomNumberGenerator
var game: Node3D
var look: Dictionary
var tops := []  # {"at": middle of the top, "half": Vector2 half its size, "stand": where one stands, "room": id, "yaw"}
var lamps := []
var _barred := []  # the free floor an open door lies on


func _init(house) -> void:
	h = house
	r = h.r
	game = h.game
	look = h.look


static func yaw_of(d: Vector2) -> float:  ## the turn that makes a thing look along d
	return atan2(-d.x, -d.y)


# ---- the map of free floor -------------------------------------------------------------------------------------------
func map_all() -> void:
	h.origin = Vector2(-1.4, -1.4)
	var far := Vector2(h.wide, h.deep).max(h.garden.end) + Vector2(1.4, 1.4)
	h.origin = h.origin.min(h.garden.position - Vector2(0.4, 0.4))
	for f in h.floors:
		var a := AStarGrid2D.new()
		a.region = Rect2i(Vector2i.ZERO, Vector2i(((far - h.origin) / h.CELL).ceil()))
		a.cell_size = Vector2(h.CELL, h.CELL)
		a.offset = h.origin + Vector2(h.CELL, h.CELL) * 0.5
		a.diagonal_mode = AStarGrid2D.DIAGONAL_MODE_ONLY_IF_NO_OBSTACLES
		a.default_compute_heuristic = AStarGrid2D.HEURISTIC_OCTILE
		a.default_estimate_heuristic = AStarGrid2D.HEURISTIC_OCTILE
		a.update()
		a.fill_solid_region(a.region, true)
		h.maps.append(a)
	for m in h.rooms:
		_redo(m)
	if h.garden.has_area():
		_fill(0, h.garden.grow(-h.FAT), false)
	for d in h.doors:
		if d.b >= 0 or d.garden:
			_gap(d)


func _gap(d: Dictionary) -> void:
	var across := Vector2(absf(d.dir.y), absf(d.dir.x))
	var half: Vector2 = across * maxf(0.12, d.wide / 2 - h.FAT) + d.dir.abs() * 0.7
	_fill(d.floor, Rect2(d.at - half, half * 2), false)


func _cells(q: Rect2) -> Rect2i:
	var a = ((q.position - h.origin) / h.CELL - Vector2(0.5, 0.5)).ceil()
	var b = ((q.end - h.origin) / h.CELL - Vector2(0.5, 0.5)).floor()
	return Rect2i(Vector2i(a), Vector2i(b - a) + Vector2i.ONE)


func _fill(f: int, q: Rect2, stop: bool) -> void:
	var c := _cells(q).intersection(h.maps[f].region)
	if c.has_area():
		h.maps[f].fill_solid_region(c, stop)


func _redo(m: Dictionary) -> void:
	_fill(m.floor, m.box.grow(-h.FAT), false)
	if m.use == "hall" and h.stair:
		_fill(0, h.stair.rect.grow(h.FAT - 0.06), true)
	if m.use == "landing" and h.stair:
		_fill(1, h.stair.rect.grow(h.FAT - 0.06), true)
	for q: Rect2 in m.taken:
		_fill(m.floor, q.grow(h.FAT - 0.04), true)
	for d in m.doors:
		if d.b >= 0 or d.garden:
			_gap(d)


func cell(p: Vector2) -> Vector2i:
	return Vector2i(((p - h.origin) / h.CELL).floor())


func is_free(f: int, p: Vector2) -> bool:
	var c := cell(p)
	return h.maps[f].region.has_point(c) and not h.maps[f].is_point_solid(c)


## The nearest free place to p within `far` metres.
func near(f: int, p: Vector2, far := 1.6, m := {}) -> Vector2:  # m: not beyond the walls of this room
	if is_free(f, p):
		return p
	var c := cell(p)
	var best := Vector2.INF
	var least := far
	var n := int(far / h.CELL)
	for y in range(-n, n + 1):
		for x in range(-n, n + 1):
			var k := c + Vector2i(x, y)
			if h.maps[f].region.has_point(k) and not h.maps[f].is_point_solid(k):
				var q: Vector2 = h.origin + (Vector2(k) + Vector2(0.5, 0.5)) * h.CELL
				var d := q.distance_to(p)
				if d < least and (m.is_empty() or m.rect.has_point(q)):
					least = d
					best = q
	return best


func walk(f: int, a: Vector2, b: Vector2) -> PackedVector2Array:
	var p := _enter(f, a)
	var q := _enter(f, b)
	if p == Vector2.INF or q == Vector2.INF:
		return PackedVector2Array()
	return h.maps[f].get_point_path(cell(p), cell(q))


## The free floor next to a place, on this side of the wall: whoever stands on a bed does not begin in the next room.
func _enter(f: int, a: Vector2) -> Vector2:
	if is_free(f, a):
		return a
	var q := near(f, a, 1.8, h.room_at(Vector3(a.x, f * h.HIGH + 0.5, a.y)))
	return q if q != Vector2.INF else near(f, a)


## Can one walk straight from a to b? (`from`: metres at the beginning that do not count, for whoever stands close to something.)
func straight(f: int, a: Vector2, b: Vector2, from := 0.0) -> bool:
	var n := maxi(1, ceili(a.distance_to(b) / 0.12))
	for i in range(int(from / 0.12), n + 1):
		if not is_free(f, a.lerp(b, float(i) / n)):
			return false
	return true


## The open door of the dishwasher lies in the way: one has to walk around it. -> false when there is no way around: then one steps over it.
func lay_down(n: Node3D, on: bool) -> bool:
	var m: Dictionary = h.rooms[n.room]
	var a: AStarGrid2D = h.maps[m.floor]
	for c in _barred:
		a.set_point_solid(c, false)
	_barred = []
	if not on:
		return true
	var u: Vector3 = n.global_transform * Vector3(-0.3, 0, -0.31)
	var v: Vector3 = n.global_transform * Vector3(0.3, 0, -1.05)
	var some := _cells(Rect2(Vector2(u.x, u.z), Vector2.ZERO).expand(Vector2(v.x, v.z)).grow(h.FAT - 0.04)).intersection(a.region)
	for y in range(some.position.y, some.end.y):
		for x in range(some.position.x, some.end.x):
			if not a.is_point_solid(Vector2i(x, y)):
				a.set_point_solid(Vector2i(x, y), true)
				_barred.append(Vector2i(x, y))
	var must := []
	for d in m.doors:
		if d.b >= 0 or d.garden:
			must.append(door_in(m, d))
	for q: Vector2 in m.get("fronts", []):
		if q.distance_to(n.stand) > 0.5:
			must.append(q)
	must.append(n.stand)
	for q in must:
		if near(m.floor, q, 0.9 if q == n.stand else 0.45) == Vector2.INF or walk(m.floor, must[0], q).is_empty():
			for c in _barred:
				a.set_point_solid(c, false)
			_barred = []
			return false
	return true


func door_in(m: Dictionary, d: Dictionary) -> Vector2:  ## where one stands inside room m behind this door
	return d.at + d.dir * (0.62 if d.a != m.id else -0.62)


func open_ways(m: Dictionary) -> bool:
	var must := []
	for d in m.doors:
		if d.b >= 0 or d.garden:
			must.append(door_in(m, d))
	must += m.get("fronts", [])
	if h.stair and m.use in ["hall", "landing"]:  # and where the stairs begin
		var e: Vector3 = h.stair.foot if m.use == "hall" else h.stair.head
		must.append(Vector2(e.x, e.z) + h.stair.up * (0.42 if m.use == "landing" else -0.42))
	if must.size() < 1:
		return true
	for i in must.size():
		if near(m.floor, must[i], 0.35) == Vector2.INF:
			return false
		if i > 0 and walk(m.floor, must[0], must[i]).is_empty():
			return false
	return true


# ---- finding a place ----------------------------------------------------------------------------------------------------
## A free piece of wall for a thing s wide (x), high (y), deep (z). o: "near": Vector2, "far": Vector2 to stay away from, "corner": true, "side": Vector2 which wall, "gap": 0.02 from the wall, "front": free room before it
## -> {"at" (Vector3, its middle on the floor), "dir" (into the room), "yaw", "rect"} or {}
func against(m: Dictionary, s: Vector3, o := {}) -> Dictionary:
	var best := {}
	var most := -1e9
	var q: Rect2 = m.box
	var room: float = o.get("front", 0.7)
	for d: Vector2 in SIDES:  # d points into the room
		if o.has("side") and o.side != d:
			continue
		var long := q.size.y if d.x else q.size.x
		var n := int((long - s.x) / 0.1)
		if n < 0:
			continue
		for i in n + 1:
			var t := s.x / 2 + (long - s.x) * i / maxi(n, 1)
			var gap: float = o.get("gap", 0.02) + s.z / 2
			var c: Vector2
			if d.x:
				c = Vector2((q.position.x if d.x > 0 else q.end.x) + d.x * gap, q.position.y + t)
			else:
				c = Vector2(q.position.x + t, (q.position.y if d.y > 0 else q.end.y) + d.y * gap)
			var half := Vector2(s.z, s.x) / 2 if d.x else Vector2(s.x, s.z) / 2
			var box := Rect2(c - half, half * 2)
			if not fits(m, box, s.y, d, room):
				continue
			var w := r.randf() * 1.2
			if o.has("near"):
				w -= c.distance_to(o.near)
			if o.has("far"):
				w += 0.6 * c.distance_to(o.far)
			if o.get("corner", false):
				w -= 0.8 * minf(t, long - t)
			if o.get("middle", false):
				w -= absf(t - long / 2)
			if w > most:
				most = w
				best = {"at": Vector3(c.x, m.floor * h.HIGH, c.y), "dir": d, "yaw": yaw_of(d), "rect": box, "t": t}
	return best


## Nothing else there, no door blocked, no window hidden by a high thing, room before it.
func fits(m: Dictionary, box: Rect2, tall: float, d := Vector2.ZERO, room := 0.0) -> bool:
	if not m.box.grow(0.001).encloses(box):
		return false
	for q: Rect2 in m.taken:
		if q.grow(0.03).intersects(box):
			return false
	for q: Rect2 in m.get("keep", []):
		if q.intersects(box):
			return false
	if h.stair and m.use in ["hall", "landing"]:
		if h.stair.rect.grow(0.08).intersects(box):
			return false
		var u: Vector2 = h.stair.up
		var c: Vector2 = h.stair.rect.get_center() + u * 1.85 * (-1.0 if m.use == "hall" else 1.0)
		if Rect2(c - Vector2(0.95, 0.95), Vector2(1.9, 1.9)).intersects(box):
			return false
	for o in m.doors:
		var across := Vector2(absf(o.dir.y), absf(o.dir.x))
		var way: Vector2 = o.dir * (1.0 if o.a != m.id else -1.0)
		var half: Vector2 = across * (o.wide / 2 + 0.14) + o.dir.abs() * 0.55
		if Rect2(o.at + way * 0.55 - half, half * 2).intersects(box):
			return false
	if d != Vector2.ZERO:
		for w in m.wins:
			if w.dir == -d and tall > w.sill + 0.02:
				var t := box.get_center().y if d.x else box.get_center().x
				var half := (box.size.y if d.x else box.size.x) / 2
				if absf(t - w.x) < w.wide / 2 + half + 0.05 and tall < 9.0:
					return false
		if room > 0.0:
			var c := box.get_center() + d * ((box.size.x if d.x else box.size.y) / 2 + room / 2)
			var half := (Vector2(room, box.size.y - 0.1) if d.x else Vector2(box.size.x - 0.1, room)) / 2
			var before := Rect2(c - half, half * 2)
			if not m.box.grow(0.02).encloses(before):
				return false
			for q: Rect2 in m.taken:
				if q.intersects(before):
					return false
	return true


## Marks the floor as taken; must: one has to be able to stand before it. False (and nothing done) if that would shut a way.
func take(m: Dictionary, p: Dictionary, must := false, reach := 0.45) -> bool:
	m.taken.append(p.rect)
	if must:
		var deep: float = (p.rect.size.x if p.dir.x else p.rect.size.y) / 2
		p.front = Vector2(p.at.x, p.at.z) + p.dir * (deep + reach)
		m.get_or_add("fronts", []).append(p.front)
		var half: Vector2 = Vector2(0.55, 0.42) if p.dir.y else Vector2(0.42, 0.55)
		m.get_or_add("keep", []).append(Rect2(p.front - half, half * 2))
	_redo(m)
	if not open_ways(m):
		m.taken.erase(p.rect)
		if must:
			m.fronts.erase(p.front)
			m.keep.pop_back()
		_redo(m)
		return false
	return true


func prop(id: String, tall: float, at: Vector3, yaw: float) -> Node3D:
	if not Build.seen:
		return null
	var n: Node3D = Build.model(id, tall)
	n.position = at
	n.rotation.y = yaw
	game.add_child(n)
	return n


## A piece of furniture from the lists of style.gd at a wall. seat: how high its solid lower part is (sofas, beds), top: small things may lie on it.
func piece(m: Dictionary, what: Array, o := {}) -> Dictionary:
	var s := Build.size(what[0], what[1])
	if o.has("wide"):  # not wider than that
		var k := minf(1.0, o.wide / s.x)
		s *= k
		what = [what[0], what[1] * k]
	var p := against(m, s, o)
	if p.is_empty() or not take(m, p, o.get("must", false)):
		return {}
	settle(m, what, s, p, o)
	return p


func settle(m: Dictionary, what: Array, s: Vector3, p: Dictionary, o := {}) -> void:
	prop(what[0], what[1], p.at, p.yaw)
	p.size = s
	if o.has("seat"):
		h.solid(p.at, Vector3(s.x, o.seat, s.z), m.floor, p.yaw)
		h.solid(p.at - Vector3(p.dir.x, 0, p.dir.y) * (s.z / 2 - 0.12), Vector3(s.x, s.y, 0.24), m.floor, p.yaw)
	else:
		h.solid(p.at, s, m.floor, p.yaw)
	m.tall.append([p.rect, s.y])
	if o.get("top", false):
		top(m, p.at + UP * s.y, Vector2(s.x, s.z) / 2, p.yaw, Vector2(p.at.x, p.at.z) + p.dir * (s.z / 2 + 0.4))


func top(m: Dictionary, at: Vector3, half: Vector2, yaw: float, stand: Vector2, kind := "top") -> void:
	tops.append({"at": at, "half": half, "yaw": yaw, "stand": stand, "room": m.id, "kind": kind, "used": []})


# ---- the kitchen: one row of cupboards ------------------------------------------------------------------------------------
## -> {"dish": place of the dishwasher {"at", "dir", "yaw", "front"}, "sink", "stove"}
func kitchen(m: Dictionary) -> Dictionary:
	var set_: String = "kitchen_fixtures/" + look.kitchen
	var best := []
	for d: Vector2 in SIDES:
		var q: Rect2 = m.box
		var long := q.size.y if d.x else q.size.x
		var from := -1.0
		var steps := int(long / 0.1)
		for i in steps + 1:
			var t := minf(i * 0.1, long)
			var c := Vector2((q.position.x if d.x > 0 else q.end.x) + d.x * 0.33, q.position.y + t) if d.x else Vector2(q.position.x + t, (q.position.y if d.y > 0 else q.end.y) + d.y * 0.33)
			var half := Vector2(0.32, 0.01) if d.x else Vector2(0.01, 0.32)
			var ok := i <= steps and fits(m, Rect2(c - half, half * 2).intersection(q), 0.5, d, 0.0)
			if ok and from < 0:
				from = t
			if (not ok or i == steps) and from >= 0:
				var to := t - (0.0 if ok else 0.1)
				if best.is_empty() or to - from > best[1] - best[0] + r.randf_range(-0.3, 0.3):
					best = [from, to, d, long]
				from = -1.0
	var room_: float = best[1] - best[0]
	var list := ["sink", "dish", "stove"]
	var need := 1.2 + 0.62 + 0.76
	if need > room_:
		need -= 0.6
		list[0] = "sink small"
	for e in [["fridge", 0.9], ["drawers", 0.6], ["base", 0.6], ["open", 0.6]]:
		if need + e[1] <= room_:
			need += e[1]
			match e[0]:
				"fridge": list.push_front("fridge")
				"drawers": list.insert(list.find("stove"), "drawers")
				"base": list.append("base")
				"open": list.insert(1 if list[0] == "fridge" else 0, "open")
	if r.randf() < 0.5:
		list.reverse()
	var d: Vector2 = best[2]
	var q: Rect2 = m.box
	var right := Vector3(d.x, 0, d.y).cross(UP) * -1.0  # along the wall: to the right for somebody who faces it is -(d x up)
	var along := Vector3(0, 0, 1) if d.x else Vector3(1, 0, 0)
	var start: float = best[0] if best[0] < 0.15 or best[1] < best[3] - 0.15 else best[1] - need
	if best[0] >= 0.15 and best[1] < best[3] - 0.15:
		start = best[0] + (room_ - need) * 0.5
	var y: float = m.floor * h.HIGH
	var wall := Vector3((q.position.x if d.x > 0 else q.end.x), y, q.position.y) if d.x else Vector3(q.position.x, y, (q.position.y if d.y > 0 else q.end.y))
	var into := Vector3(d.x, 0, d.y)
	var out := {"dir": d, "yaw": yaw_of(d), "tops": []}
	var x := start
	var b := Build.new()
	var yaw := yaw_of(d)
	var wins: Array = m.wins.filter(func(w): return w.dir == -d)
	for k: String in list:
		var w: float = {"sink": 1.2, "sink small": 0.6, "dish": 0.62, "stove": 0.76, "fridge": 0.9}.get(k, 0.6)
		var c := wall + along * (x + w / 2) + into * 0.33
		var box := Rect2(Vector2(c.x, c.z) - (Vector2(0.32, w / 2) if d.x else Vector2(w / 2, 0.32)), Vector2(0.64, w) if d.x else Vector2(w, 0.64))
		m.taken.append(box)
		var tall := 0.9
		match k:
			"sink", "sink small":
				prop(set_ + ("_base_double" if k == "sink" else "_base_door"), 0.9, c, yaw)
				var steel := Build.metal(Color("#c9ced2"), 0.28)
				b.box(c + UP * 0.898, along * 0.62 + into.abs() * 0.44 + UP * 0.012, steel)
				b.box(c + UP * 0.905, along * 0.5 + into.abs() * 0.32 + UP * 0.007, Build.metal(Color("#50565a"), 0.5))
				var f := c - into * 0.24 + UP * 0.9
				b.tube(f, f + UP * 0.3, 0.016, steel)
				b.tube(f + UP * 0.3, f + UP * 0.31 + into * 0.18, 0.013, steel)
				b.tube(f + UP * 0.31 + into * 0.18, f + UP * 0.24 + into * 0.18, 0.012, steel)
				out.sink = {"at": c, "front": Vector2(c.x, c.z) + d * 0.78}
			"dish":
				b.box(c + UP * 0.862 + into * 0.0, along * w + into.abs() * 0.63 + UP * 0.038, look.top)
				out.dish = {"at": c, "dir": d, "yaw": yaw, "front": Vector2(c.x, c.z) + d * 0.95, "rect": box}
			"stove":
				prop(look.stove, 0.93, c, yaw)
				out.stove = {"at": c, "front": Vector2(c.x, c.z) + d * 0.78}
				if wins.all(func(o): return absf(o.x - (c.z if d.x else c.x)) > o.wide / 2 + 0.4):
					var hood := Build.metal(Color("#b8bdc0"), 0.3)
					b.box(c - into * 0.08 + UP * 1.55, along * 0.72 + into.abs() * 0.46 + UP * 0.1, hood)
					b.box(c - into * 0.18 + UP * 1.65, along * 0.28 + into.abs() * 0.26 + UP * 0.94, hood)
			"fridge":
				prop(look.fridge, 1.8, c + into * 0.06, yaw)
				tall = 1.8
			"drawers":
				prop(set_ + "_base_drawers", 0.9, c, yaw)
			"open":
				prop(set_ + "_counter_open", 0.9, c, yaw)
			_:
				prop(set_ + "_base_door", 0.9, c, yaw)
		h.solid(c, along * w + into.abs() * 0.64 + UP * tall, m.floor)
		m.tall.append([box, tall])
		if k in ["drawers", "base", "open", "dish"]:
			out.tops.append(c)
			top(m, c + UP * 0.9, Vector2(w / 2, 0.3), yaw, Vector2(c.x, c.z) + d * 0.78, "counter")
		if k != "fridge":  # tiles behind, cupboards above
			var a := wall + along * x + into * 0.004
			var e := a + along * w
			if (-into).cross(UP).dot(along) < 0:
				var t := a
				a = e
				e = t
			var top_ := 1.45
			for o in wins:
				if absf(o.x - (c.z if d.x else c.x)) < o.wide / 2 + w / 2:
					top_ = o.sill - 0.05
			b.quad(look.splash, a + UP * 0.9, e + UP * 0.9, e + UP * top_, a + UP * top_)
			if k != "stove" and top_ > 1.4:
				var n := "_wall_double" if w > 1.0 else "_wall_cabinet"
				prop(set_ + n, 0.72, wall + along * (x + w / 2) + into * 0.21 + UP * 1.45, yaw)
				m.tall.append([Rect2(Vector2(c.x, c.z) - Vector2(w / 2, w / 2), Vector2(w, w)), 2.2])
		x += w
	b.pour(game)
	for k in ["dish", "sink", "stove"]:
		m.get_or_add("fronts", []).append(near(m.floor, out[k].front, 0.9) if false else out[k].front)
		m.get_or_add("keep", []).append(Rect2(out[k].front - Vector2(0.5, 0.5), Vector2(1, 1)))
	_redo(m)
	# small things that live on it
	var spots: Array = out.tops.duplicate()
	for e in look.counter:
		if spots.is_empty():
			break
		var c: Vector3 = spots.pop_at(r.randi() % spots.size())
		var en: Array = Lib.find(e[0])
		if en:
			var id: String = en[r.randi() % mini(en.size(), 8)].id
			var z := Build.size(id, e[1])
			prop(id, e[1] * minf(1.0, 0.42 / maxf(z.x, z.z)), c + UP * 0.9 - into * 0.12 + along * r.randf_range(-0.1, 0.1), yaw)
		else:
			r.randi()
	return out


# ---- the middle of a room ---------------------------------------------------------------------------------------------------
func middle(m: Dictionary, s: Vector3, want: Vector2, turned: bool, o := {}) -> Dictionary:
	var half := (Vector2(s.z, s.x) if turned else Vector2(s.x, s.z)) / 2
	var best := {}
	var least := 1e9
	for i in 60:
		var c := want + Vector2(r.randfn(0, 0.5), r.randfn(0, 0.5)) * (i / 20.0)
		var q := Rect2(c - half, half * 2)
		if not m.box.grow(-o.get("edge", 0.6)).encloses(q) or not fits(m, q.grow(o.get("room", 0.1)), 0.5):
			continue
		var w := c.distance_to(want)
		if w < least:
			least = w
			best = {"at": Vector3(c.x, m.floor * h.HIGH, c.y), "dir": Vector2(0, 1) if not turned else Vector2(1, 0), "yaw": PI / 2 if turned else 0.0, "rect": q, "size": s}
	return best


func rug(m: Dictionary, c: Vector2, size: Vector2, stuff: Material, edge: Material) -> void:
	var q := Rect2(c - size / 2, size).intersection(m.box.grow(-0.15))
	if not q.has_area() or not Build.seen:
		return
	var y: float = m.floor * h.HIGH
	var b := Build.new()
	var mid := Vector3(q.get_center().x, y, q.get_center().y)
	b.box(mid, Vector3(q.size.x, 0.012, q.size.y), edge, "b")
	b.box(mid + UP * 0.002, Vector3(q.size.x - 0.24, 0.013, q.size.y - 0.24), stuff, "b")
	b.pour(game)


## Pictures on free pieces of wall.
func pictures(m: Dictionary, n: int) -> void:
	for i in n:
		var e: Array = look.pictures[r.randi() % look.pictures.size()]
		var s := Build.size(e[0], e[1])
		var d: Vector2 = SIDES[r.randi() % 4]
		var q: Rect2 = m.box
		var long := q.size.y if d.x else q.size.x
		for tries in 10:
			var t := r.randf_range(0.5, long - 0.5)
			var c := Vector2((q.position.x if d.x > 0 else q.end.x), q.position.y + t) if d.x else Vector2(q.position.x + t, (q.position.y if d.y > 0 else q.end.y))
			if hung(m, c, d, s.x / 2 + 0.12, 1.15):
				m.get_or_add("hung", []).append([c, s.x / 2 + 0.1])
				prop(e[0], e[1], Vector3(c.x, m.floor * h.HIGH + 1.5 - s.y / 2 + 0.1, c.y) + Vector3(d.x, 0, d.y) * (s.z / 2 + 0.005), yaw_of(d))
				break


## Something at a free piece of wall, its underside `low` metres above the floor. -> {"at", "yaw", "dir"} or {}
func on_wall(m: Dictionary, wide: float, low: float) -> Dictionary:
	for tries in 24:
		var d: Vector2 = SIDES[r.randi() % 4]
		var q: Rect2 = m.box
		var long := q.size.y if d.x else q.size.x
		var t := r.randf_range(wide / 2 + 0.1, maxf(wide / 2 + 0.11, long - wide / 2 - 0.1))
		var c := Vector2((q.position.x if d.x > 0 else q.end.x), q.position.y + t) if d.x else Vector2(q.position.x + t, (q.position.y if d.y > 0 else q.end.y))
		if hung(m, c, d, wide / 2 + 0.08, minf(low, 1.15)):
			m.get_or_add("hung", []).append([c, wide / 2 + 0.08])
			return {"at": Vector3(c.x, m.floor * h.HIGH + low, c.y), "yaw": yaw_of(d), "dir": d}
	return {}


func hang(m: Dictionary, id: String, tall: float, low: float) -> void:
	var z := Build.size(id, tall)
	var p := on_wall(m, z.x, low)
	if p:
		prop(id, tall, p.at + Vector3(p.dir.x, 0, p.dir.y) * (z.z / 2 + 0.004), p.yaw)


## A board on the wall with some things on it: [[id, tall] ...]
func board(m: Dictionary, wide: float, what: Array, wood: Material) -> void:
	var p := on_wall(m, wide, 1.42)
	if p.is_empty():
		return
	var way := Vector3(p.dir.x, 0, p.dir.y)
	var turn := Basis(UP, p.yaw)
	if Build.seen:
		var b := Build.new()
		b.box(p.at + way * 0.11, Vector3(wide, 0.03, 0.22) if p.dir.y else Vector3(0.22, 0.03, wide), wood, "b")
		for x in [-wide / 2 + 0.1, wide / 2 - 0.1]:
			b.box(p.at + way * 0.02 + turn * Vector3(x, -0.14, 0), Vector3(0.03, 0.14, 0.03), wood)
			b.box(p.at + way * 0.09 + turn * Vector3(x, -0.03, 0), Vector3(0.03, 0.03, 0.15) if p.dir.y else Vector3(0.15, 0.03, 0.03), wood)
		b.pour(game)
	for i in what.size():
		var x := (float(i) + 0.5) / what.size() - 0.5 + r.randf_range(-0.03, 0.03)
		prop(what[i][0], what[i][1], p.at + UP * 0.03 + way * 0.11 + turn * Vector3(x * (wide - 0.1), 0, 0), p.yaw + r.randf_range(-0.3, 0.3))


func hung(m: Dictionary, c: Vector2, d: Vector2, half: float, low: float) -> bool:
	for o in m.doors:
		if o.at.distance_to(c) < half + o.wide / 2 + 0.2:
			return false
	for w in m.wins:
		if w.dir == -d and absf(w.x - (c.y if d.x else c.x)) < half + w.wide / 2 + 0.45:
			return false
	for e in m.tall:
		if e[1] > low and e[0].grow(0.1).has_point(c + d * 0.15) or e[1] > low and e[0].grow(half).has_point(c + d * 0.2):
			return false
	for e in m.get("hung", []):
		if e[0].distance_to(c) < half + e[1]:
			return false
	if h.stair and m.use in ["hall", "landing"] and h.stair.rect.grow(0.3).has_point(c):
		return false
	return true
