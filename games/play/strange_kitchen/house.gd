extends Node3D
## A house laid out by chance: rooms on one to three floors, walls with real openings, windows, doors on hinges, stairs, railings, roofs,
## and the places and ways for the teacher. Rooms are squares of the plan; the coordinates of a room are the middle lines of its walls.
## A room: {id, use, x0, z0, x1, z1, y, high, level, wall, floor, busy: [Rect2], spots: [names], open: [ids]}

const J := preload("res://play/strange_kitchen/joinery.gd")
const Leaf := preload("res://play/strange_kitchen/leaf.gd")
const T := 0.06  # half an inner wall
const OUT := 0.2  # how far an outer wall reaches beyond its line
const UP := Vector3.UP

var r: RandomNumberGenerator
var rooms := {}
var holes := []
var levels := {0: 0.0}  # level -> height of its floor
var rise := 2.95  # from floor to floor
var high := 2.62  # up to the ceiling
var trim := Color(0.95, 0.94, 0.9)
var outside: Material
var tiles: Material
var bars := 1  # crossbars of the windows
var solid: StaticBody3D
var leaves := []
var pits := []  # {level (of the floor with the hole), rect}
var spots := {}  # name -> {at, room}
var roads := []  # [a, b, how, open]
var flights := []
var gables := []  # looks only: {at, h, half, out}
var bench := J.new()
var clear := J.new()  # glass


func _init(chance: RandomNumberGenerator) -> void:
	r = chance
	name = "House"
	solid = StaticBody3D.new()
	solid.name = "Walls"
	add_child(solid)


# ---- the plan ------------------------------------------------------------------------------------------------------
func room(id: String, use: String, x0: float, z0: float, x1: float, z1: float, o := {}) -> Dictionary:
	var m := {"id": id, "use": use, "x0": minf(x0, x1), "z0": minf(z0, z1), "x1": maxf(x0, x1), "z1": maxf(z0, z1), "level": o.get("level", 0), "high": o.get("high", high), "open": o.get("open", []),
		"busy": [], "spots": [], "hung": [], "tall": o.get("tall", false), "wall": null, "floor": null}
	m.y = levels[m.level]
	rooms[id] = m
	return m


## How a wall of a room lies: its left end when one stands in the room and looks at it, x along it to the right, z into the room.
func side(id: String, s: String) -> Transform3D:
	var m: Dictionary = rooms[id]
	match s:
		"n": return Transform3D(Basis(), Vector3(m.x0 + T, m.y, m.z0 + T))
		"w": return Transform3D(Basis(UP, PI / 2), Vector3(m.x0 + T, m.y, m.z1 - T))
		"s": return Transform3D(Basis(UP, PI), Vector3(m.x1 - T, m.y, m.z1 - T))
	return Transform3D(Basis(UP, -PI / 2), Vector3(m.x1 - T, m.y, m.z0 + T))


func long(id: String, s: String) -> float:
	var m: Dictionary = rooms[id]
	return (m.x1 - m.x0 if s in ["n", "s"] else m.z1 - m.z0) - 2.0 * T


## The openings in this wall as seen from the room: [[from, to, hole], ...] along it.
func gaps(id: String, s: String) -> Array:
	var m: Dictionary = rooms[id]
	var f := side(id, s).affine_inverse()
	var out := []
	for h in holes:
		if h.a == id and h.side_a == s or h.b == id and h.side_b == s:
			var p: Vector3 = f * (Vector3(h.mid, m.y, h.at) if h.axis == "x" else Vector3(h.at, m.y, h.mid))
			out.append([p.x - 0.5 * h.w, p.x + 0.5 * h.w, h])
	out.sort_custom(func(a, b): return a[0] < b[0])
	return out


const OTHER := {"n": "s", "s": "n", "w": "e", "e": "w"}


## The wall two rooms share: {axis, at, lo, hi, side_a, side_b} or {}.
func shared(a: String, b: String) -> Dictionary:
	var p: Dictionary = rooms[a]
	var q: Dictionary = rooms[b]
	for c in [["x", p.z1, q.z0, "s"], ["x", p.z0, q.z1, "n"], ["z", p.x1, q.x0, "e"], ["z", p.x0, q.x1, "w"]]:
		if absf(c[1] - c[2]) > 0.02:
			continue
		var lo: float = maxf(p.x0, q.x0) if c[0] == "x" else maxf(p.z0, q.z0)
		var hi: float = minf(p.x1, q.x1) if c[0] == "x" else minf(p.z1, q.z1)
		if hi - lo > 1.0:
			return {"axis": c[0], "at": c[1], "lo": lo, "hi": hi, "side_a": c[3], "side_b": OTHER[c[3]]}
	return {}


## An opening between two rooms: kind arch, door (a leaf on hinges) or open. t: where along the wall, 0 to 1.
func door(a: String, b: String, kind := "arch", t := 0.5, w := 0.98, more := {}) -> Dictionary:
	var g := shared(a, b)
	if g.is_empty():
		push_error("no wall between %s and %s" % [a, b])
		return {}
	var room_for := maxf(0.0, (g.hi - g.lo) - w - 0.5)
	var h := {"level": rooms[a].level, "axis": g.axis, "at": g.at, "mid": g.lo + 0.25 + 0.5 * w + t * room_for, "w": w, "sill": 0.0, "head": more.get("head", 2.1), "kind": kind, "a": a, "b": b, "side_a": g.side_a, "side_b": g.side_b, "leaf": null}
	h.merge(more, true)
	holes.append(h)
	return h


## An opening to the outside. kind window, glassdoor or front. s: how far along the wall its middle is.
func window(a: String, s: String, at_: float, w := 1.2, sill := 0.95, head := 2.1, kind := "window") -> Dictionary:
	var m: Dictionary = rooms[a]
	var p := side(a, s) * Vector3(at_, 0, 0)
	var axis := "x" if s in ["n", "s"] else "z"
	var h := {"level": m.level, "axis": axis, "at": {"n": m.z0, "s": m.z1, "w": m.x0, "e": m.x1}[s], "mid": p.x if axis == "x" else p.z, "w": w, "sill": sill, "head": head, "kind": kind, "a": a, "b": "", "side_a": s, "side_b": "", "leaf": null}
	holes.append(h)
	return h


func outer(id: String, s: String) -> bool:  # nothing but air behind the whole wall
	var m: Dictionary = rooms[id]
	for k in rooms:
		if k != id and rooms[k].level == m.level:
			var g := shared(id, k)
			if g and g.side_a == s:
				return false
	return true


func inside(id: String, p: Vector3, edge := 0.0) -> bool:
	var m: Dictionary = rooms[id]
	return p.x > m.x0 + edge and p.x < m.x1 - edge and p.z > m.z0 + edge and p.z < m.z1 - edge and p.y - m.y > -0.6 and p.y - m.y < 2.5


func room_of(p: Vector3) -> String:
	for id in rooms:
		if inside(id, p):
			return id
	return ""


# ---- building ------------------------------------------------------------------------------------------------------
func block(at: Vector3, size: Vector3, turn := Basis(), layer_body: StaticBody3D = null) -> void:
	var c := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = size
	c.shape = b
	c.transform = Transform3D(turn, at)
	(layer_body if layer_body else solid).add_child(c)


func wedge(points: Array) -> void:
	var c := CollisionShape3D.new()
	var b := ConvexPolygonShape3D.new()
	b.points = PackedVector3Array(points)
	c.shape = b
	solid.add_child(c)


func raise() -> void:
	for l in levels:
		_walls(l)
		_floors(l)
	for h in holes:
		_fit(h)
	add_child(bench.node())
	var g := clear.node(false)
	add_child(g)


func _walls(l: int) -> void:
	var lines := {}
	for id in rooms:
		var m: Dictionary = rooms[id]
		if m.level != l and not (m.tall and m.level == l - 1):
			continue
		for e in [["x", m.z0, m.x0, m.x1, 1], ["x", m.z1, m.x0, m.x1, -1], ["z", m.x0, m.z0, m.z1, 1], ["z", m.x1, m.z0, m.z1, -1]]:
			var key := "%s|%.2f" % [e[0], e[1]]
			if not lines.has(key):
				lines[key] = {"axis": e[0], "at": e[1], "parts": []}
			lines[key].parts.append([e[2], e[3], id, e[4]])
	for key in lines:
		var q: Dictionary = lines[key]
		var cuts := []
		for p in q.parts:
			for x in [p[0], p[1]]:
				if not cuts.any(func(c): return absf(c - x) < 0.01):
					cuts.append(x)
		cuts.sort()
		var runs := []
		for i in cuts.size() - 1:
			var c: float = 0.5 * (cuts[i] + cuts[i + 1])
			var plus := ""
			var minus := ""
			for p in q.parts:
				if c > p[0] and c < p[1]:
					if p[3] > 0:
						plus = p[2]
					else:
						minus = p[2]
			if plus == "" and minus == "" or plus == minus:
				continue
			if plus and minus and (minus in rooms[plus].open or plus in rooms[minus].open):
				continue
			if runs and runs[-1].plus == plus and runs[-1].minus == minus and absf(runs[-1].hi - cuts[i]) < 0.01:
				runs[-1].hi = cuts[i + 1]
			else:
				runs.append({"lo": cuts[i], "hi": cuts[i + 1], "plus": plus, "minus": minus})
		for w in runs:
			_wall(l, q.axis, q.at, w)


func _wall(l: int, axis: String, at: float, w: Dictionary) -> void:
	var y: float = levels[l]
	var top := y + rise
	var a: Dictionary = rooms.get(w.plus, {})
	var b: Dictionary = rooms.get(w.minus, {})
	var pa := at + (T if a else OUT)
	var pb := at - (T if b else OUT)
	var mine := holes.filter(func(h): return h.level == l and h.axis == axis and absf(h.at - at) < 0.02 and h.mid > w.lo and h.mid < w.hi)
	mine.sort_custom(func(p, q): return p.mid < q.mid)
	var bits := []  # [u0, u1, v0, v1]
	var u: float = w.lo
	for h in mine:
		bits.append([u, h.mid - 0.5 * h.w, y, top])
		if h.sill > 0.0:
			bits.append([h.mid - 0.5 * h.w, h.mid + 0.5 * h.w, y, y + h.sill])
		bits.append([h.mid - 0.5 * h.w, h.mid + 0.5 * h.w, y + h.head, top])
		u = h.mid + 0.5 * h.w
	bits.append([u, w.hi, y, top])
	var out_a := OUT if not a else 0.0
	var out_b := OUT if not b else 0.0
	for k in bits.size():
		var p: Array = bits[k]
		if p[1] - p[0] < 0.005 or p[3] - p[2] < 0.005:
			continue
		var first: bool = absf(p[0] - w.lo) < 0.001
		var last: bool = absf(p[1] - w.hi) < 0.001
		_face(axis, pa, 1, p[0] - (out_a if first else 0.0), p[1] + (out_a if last else 0.0), p[2], p[3], a.wall if a else outside)
		_face(axis, pb, -1, p[0] - (out_b if first else 0.0), p[1] + (out_b if last else 0.0), p[2], p[3], b.wall if b else outside)
		var more := OUT if (not a or not b) else 0.0
		var mid := Vector3(0.5 * (p[0] + p[1]) + 0.5 * more * (float(last) - float(first)), 0.5 * (p[2] + p[3]), 0.5 * (pa + pb))
		var size := Vector3(p[1] - p[0] + more * (float(last) + float(first)), p[3] - p[2], pa - pb)
		if axis == "z":
			mid = Vector3(mid.z, mid.y, mid.x)
			size = Vector3(size.z, size.y, size.x)
		block(mid, size)
		if p[2] <= y + 0.001:  # skirting boards
			for s in [[a, pa, 1.0], [b, pb, -1.0]]:
				if s[0] and s[0].level == l and not s[0].get("bare", false):
					var c := Vector3(0.5 * (p[0] + p[1]), y + 0.045, s[1] + s[2] * 0.007)
					var z := Vector3(p[1] - p[0], 0.09, 0.014)
					bench.box(J.paint(trim, 0.45), c if axis == "x" else Vector3(c.z, c.y, c.x), z if axis == "x" else Vector3(z.z, z.y, z.x), 0.004)


func _face(axis: String, at: float, s: int, u0: float, u1: float, v0: float, v1: float, m: Material) -> void:
	if m == null:
		return
	var p := func(u: float, v: float) -> Vector3: return Vector3(u, v, at) if axis == "x" else Vector3(at, v, u)
	if (s > 0) == (axis == "x"):
		bench.plate(m, p.call(u0, v1), p.call(u1, v1), p.call(u1, v0), p.call(u0, v0))
	else:
		bench.plate(m, p.call(u1, v1), p.call(u0, v1), p.call(u0, v0), p.call(u1, v0))


## What sits in an opening: reveals, casing, frames, panes, leaves.
func _fit(h: Dictionary) -> void:
	var y: float = levels[h.level]
	var a: Dictionary = rooms[h.a]
	var b: Dictionary = rooms.get(h.b, {})
	# a frame of its own: x along the wall, z out of the first room's side
	var t := side(h.a, h.side_a)
	t.origin = Vector3(h.mid, y, h.at) if h.axis == "x" else Vector3(h.at, y, h.mid)  # in the middle of the opening, on the line; +z into room a
	var white := J.paint(trim, 0.42)
	var back := -T if b else -OUT
	bench.base = t
	var w: float = h.w
	var d := T - back
	var zc := 0.5 * (T + back)
	if h.kind != "open":
		for s: float in [-1.0, 1.0]:  # reveals
			bench.box(white, Vector3(s * (0.5 * w - 0.008), 0.5 * (h.sill + h.head), zc), Vector3(0.016, h.head - h.sill, d), 0.0)
		bench.box(white, Vector3(0, h.head - 0.008, zc), Vector3(w, 0.016, d), 0.0)
	if h.kind in ["arch", "door", "glassdoor", "front"]:
		for s in ([[T, 1.0], [back, -1.0]] if b else [[T, 1.0]]):
			for x: float in [-1.0, 1.0]:
				bench.box(white, Vector3(x * (0.5 * w + 0.035), 0.5 * h.head + 0.035, s[0] + s[1] * 0.009), Vector3(0.07, h.head + 0.07, 0.02), 0.005)
			bench.box(white, Vector3(0, h.head + 0.04, s[0] + s[1] * 0.011), Vector3(w + 0.16, 0.08, 0.024), 0.005)
	if h.kind == "window":
		var f := J.paint(h.get("frame", trim), 0.4)
		var hh: float = h.head - h.sill
		var yc: float = 0.5 * (h.head + h.sill)
		var z := zc - 0.03
		for s: float in [-1.0, 1.0]:
			bench.box(f, Vector3(s * (0.5 * w - 0.03), yc, z), Vector3(0.05, hh, 0.06), 0.008)
			bench.box(f, Vector3(0, yc + s * (0.5 * hh - 0.03), z), Vector3(w, 0.05, 0.06), 0.008)
		var panes := maxi(1, roundi(w / 0.62))
		for i in range(1, panes):
			bench.box(f, Vector3(-0.5 * w + w * i / panes, yc, z), Vector3(0.05, hh, 0.055), 0.008)
		for i in range(1, bars + 1):
			bench.box(f, Vector3(0, h.sill + hh * (1.0 - float(i) / (bars + 1.0) * (1.0 if bars > 1 else 0.7)), z), Vector3(w, 0.028, 0.035), 0.006)
		bench.box(white, Vector3(0, h.sill - 0.012, T + 0.03), Vector3(w + 0.14, 0.028, 0.16), 0.008)  # the board inside
		if not b:
			bench.box(white, Vector3(0, h.sill - 0.012, back - 0.02), Vector3(w + 0.1, 0.04, 0.12), 0.008)
		clear.base = t
		clear.plate(J.pane(), Vector3(-0.5 * w, h.head, z), Vector3(0.5 * w, h.head, z), Vector3(0.5 * w, h.sill, z), Vector3(-0.5 * w, h.sill, z))
		clear.base = Transform3D.IDENTITY
		var c := t * Vector3(0, yc, zc)
		block(c, Vector3(w, hh, 0.1), t.basis)
	bench.base = Transform3D.IDENTITY
	if h.kind in ["door", "glassdoor", "front"]:
		var leaf := Leaf.new()
		leaf.setup(self, h, t, r)
		add_child(leaf)
		h.leaf = leaf
		leaves.append(leaf)


func _cut(q: Rect2, l: int) -> Array:  # a floor without its stair holes
	var out := [q]
	for p in pits:
		if p.level != l:
			continue
		var next := []
		for a: Rect2 in out:
			var c: Rect2 = a.intersection(p.rect)
			if c.size.x < 0.01 or c.size.y < 0.01:
				next.append(a)
				continue
			for z in [Rect2(a.position.x, a.position.y, a.size.x, c.position.y - a.position.y), Rect2(a.position.x, c.end.y, a.size.x, a.end.y - c.end.y),
				Rect2(a.position.x, c.position.y, c.position.x - a.position.x, c.size.y), Rect2(c.end.x, c.position.y, a.end.x - c.end.x, c.size.y)]:
				if z.size.x > 0.01 and z.size.y > 0.01:
					next.append(z)
		out = next
	return out


func _floors(l: int) -> void:
	var y: float = levels[l]
	for id in rooms:
		var m: Dictionary = rooms[id]
		if m.level != l:
			continue
		for q: Rect2 in _cut(Rect2(m.x0, m.z0, m.x1 - m.x0, m.z1 - m.z0), l):
			var p := q.position
			var e := q.end
			bench.plate(m.floor, Vector3(p.x, y, p.y), Vector3(e.x, y, p.y), Vector3(e.x, y, e.y), Vector3(p.x, y, e.y))
			block(Vector3(q.get_center().x, y - 0.1, q.get_center().y), Vector3(q.size.x + (OUT if l == 0 else 0.0), 0.2, q.size.y + (OUT if l == 0 else 0.0)))
		var top: float = y + (m.high if not m.tall else rise + high)
		var white := J.paint(Color(0.93, 0.925, 0.91), 0.9)
		for q: Rect2 in (_cut(Rect2(m.x0, m.z0, m.x1 - m.x0, m.z1 - m.z0), l + 1) if levels.has(l + 1) and not m.tall else [Rect2(m.x0, m.z0, m.x1 - m.x0, m.z1 - m.z0)]):
			var p := q.position
			var e := q.end
			bench.plate(white, Vector3(p.x, top, e.y), Vector3(e.x, top, e.y), Vector3(e.x, top, p.y), Vector3(p.x, top, p.y))
			if m.get("beams") and q.size.x > 1.5:
				var n := int(q.size.x / 0.95)
				for i in n:
					bench.box(m.beams, Vector3(p.x + (i + 0.5) * q.size.x / n, top - 0.07, 0.5 * (p.y + e.y)), Vector3(0.13, 0.15, q.size.y), 0.012)
	for p in pits:  # the edge of the hole
		if p.level == l:
			var q: Rect2 = p.rect
			var white := J.paint(trim, 0.5)
			var h: float = rise - high + 0.02
			for e in [[Vector3(q.position.x, y - 0.5 * h, q.get_center().y), Vector3(0.03, h, q.size.y)], [Vector3(q.end.x, y - 0.5 * h, q.get_center().y), Vector3(0.03, h, q.size.y)],
				[Vector3(q.get_center().x, y - 0.5 * h, q.position.y), Vector3(q.size.x, h, 0.03)], [Vector3(q.get_center().x, y - 0.5 * h, q.end.y), Vector3(q.size.x, h, 0.03)]]:
				bench.box(white, e[0], e[1], 0.0)


# ---- stairs --------------------------------------------------------------------------------------------------------
## A straight flight. t: its foot; x along the way up, z across (0 to wide). open_side: 1 the far side is free, 0 the near one, -1 none.
func stairs(t: Transform3D, run: float, wide: float, up: float, wood: Material, open_side := 1) -> void:
	var n := roundi(up / 0.185)
	var tread := run / n
	var white := J.paint(trim, 0.5)
	bench.base = t
	for i in n:
		var h := up * (i + 1) / n
		bench.box(wood, Vector3((i + 0.5) * tread - 0.012, h - 0.02, 0.5 * wide), Vector3(tread + 0.03, 0.04, wide + (0.03 if open_side >= 0 else 0.0)), 0.01)
		bench.box(white, Vector3(i * tread + 0.008, h - 0.04 - 0.5 * (up / n - 0.04), 0.5 * wide), Vector3(0.016, up / n - 0.04, wide), 0.0)
	var zf := wide if open_side == 1 else 0.0
	# the closed side below the steps
	if open_side >= 0:
		var p := [Vector3(0, 0, zf), Vector3(run, up, zf), Vector3(run, 0, zf)]
		if open_side == 1:
			bench.plate(white, p[0], p[1], p[2], p[2])
		else:
			bench.plate(white, p[2], p[1], p[0], p[0])
		var dark := J.paint(Color(0.2, 0.14, 0.1), 0.4) if r.randf() < 0.5 else wood
		for i in n:
			var x := (i + 0.5) * tread
			var h := up * (i + 1) / n
			bench.box(white, Vector3(x, h + 0.42, zf - 0.04 * (1.0 if open_side == 1 else -1.0)), Vector3(0.028, 0.86, 0.028), 0.004)
		var z := zf - 0.04 * (1.0 if open_side == 1 else -1.0)
		bench.tube(dark, [Vector3(0.02, 0.98, z), Vector3(run, up + 0.93, z)], 0.028, 10)
		bench.box(dark, Vector3(0.0, 0.52, z), Vector3(0.08, 1.04, 0.08), 0.01)
		bench.box(dark, Vector3(run + 0.02, up + 0.5, z), Vector3(0.08, 1.0, 0.08), 0.01)
		wedge([t * Vector3(0, 0, z - 0.03), t * Vector3(0, 0, z + 0.03), t * Vector3(run, up, z - 0.03), t * Vector3(run, up, z + 0.03), t * Vector3(0, 1.1, z - 0.03), t * Vector3(0, 1.1, z + 0.03), t * Vector3(run, up + 1.1, z - 0.03), t * Vector3(run, up + 1.1, z + 0.03)])
	bench.base = Transform3D.IDENTITY
	wedge([t * Vector3(-0.12, -0.05, 0), t * Vector3(-0.12, -0.05, wide), t * Vector3(run - 0.16, up, 0), t * Vector3(run - 0.16, up, wide), t * Vector3(run, up, 0), t * Vector3(run, up, wide), t * Vector3(run, -0.05, 0), t * Vector3(run, -0.05, wide)])
	flights.append({"back": t.affine_inverse(), "t": t, "run": run, "wide": wide, "up": up})


## A railing from a to b on a floor.
func rail(a: Vector3, b: Vector3, wood: Material) -> void:
	var white := J.paint(trim, 0.5)
	var n := maxi(1, roundi(a.distance_to(b) / 0.13))
	for i in n + 1:
		var p := a.lerp(b, float(i) / n)
		if i in [0, n]:
			bench.box(wood, p + UP * 0.5, Vector3(0.08, 1.0, 0.08), 0.01)
		else:
			bench.box(white, p + UP * 0.46, Vector3(0.028, 0.9, 0.028), 0.004)
	bench.tube(wood, [a + UP * 0.96, b + UP * 0.96], 0.03, 10)
	var way := b - a
	block(0.5 * (a + b) + UP * 0.55, Vector3(way.length(), 1.1, 0.07), Basis(UP, -atan2(way.z, way.x)))


## A roof with a ridge over a rectangle of the plan. y: where its eaves lie.
func roof(x0: float, z0: float, x1: float, z1: float, y: float, steep := 0.55, along_x := true) -> void:
	if not J.seen:
		return
	var o := 0.45
	var white := J.paint(trim, 0.6)
	var half := 0.5 * ((z1 - z0) if along_x else (x1 - x0)) + OUT
	var h := half * steep
	var mid := 0.5 * ((z0 + z1) if along_x else (x0 + x1))
	var lo := (x0 if along_x else z0) - OUT
	var hi := (x1 if along_x else z1) + OUT
	var p := func(u: float, v: float, w: float) -> Vector3: return Vector3(u, w, v) if along_x else Vector3(v, w, u)
	for s: float in [-1.0, 1.0]:
		var e: float = mid + s * (half + o)
		var ye := y - o * steep
		var a: Vector3 = p.call(lo - o, e, ye)
		var b: Vector3 = p.call(hi + o, e, ye)
		var c: Vector3 = p.call(hi + o, mid, y + h)
		var d: Vector3 = p.call(lo - o, mid, y + h)
		for k in 2:
			var up := UP * (0.1 if k == 0 else 0.0)
			var m: Material = tiles if k == 0 else white
			var flip: bool = (s > 0) != along_x
			if k == 1:
				flip = not flip
			if flip:
				bench.plate(m, d + up, c + up, b + up, a + up)
			else:
				bench.plate(m, c + up, d + up, a + up, b + up)
		bench.box(white, 0.5 * (a + b) + UP * 0.03, Vector3(a.distance_to(b), 0.16, 0.03) if along_x else Vector3(0.03, 0.16, a.distance_to(b)), 0.004)
	for u: float in [lo, hi]:
		gables.append({"at": p.call(u, mid, y), "h": h, "half": half, "out": (Vector3.RIGHT if along_x else Vector3.BACK) * (1.0 if u == hi else -1.0)})
		var a: Vector3 = p.call(u, mid - half, y)
		var b: Vector3 = p.call(u, mid + half, y)
		var c: Vector3 = p.call(u, mid, y + h)
		for flip in 2:
			if flip:
				bench.plate(outside, a, c, b, b)
			else:
				bench.plate(outside, b, c, a, a)


# ---- places and ways -----------------------------------------------------------------------------------------------
func spot(id: String, at: Vector3, in_room := "") -> String:
	spots[id] = {"at": at, "room": in_room}
	if in_room:
		rooms[in_room].spots.append(id)
	return id


## Is the straight way free for a body this wide?
func free_way(id: String, a: Vector3, b: Vector3, fat := 0.29) -> bool:
	for q: Rect2 in rooms[id].busy:
		if _meets(q.grow(fat), Vector2(a.x, a.z), Vector2(b.x, b.z)):
			return false
	return true


func _meets(q: Rect2, a: Vector2, b: Vector2) -> bool:
	if q.has_point(a) or q.has_point(b):
		return true
	var d := b - a
	var lo := 0.0
	var hi := 1.0
	for k in 2:
		if absf(d[k]) < 1e-6:
			if a[k] < q.position[k] or a[k] > q.end[k]:
				return false
		else:
			var u: float = (q.position[k] - a[k]) / d[k]
			var v: float = (q.end[k] - a[k]) / d[k]
			lo = maxf(lo, minf(u, v))
			hi = minf(hi, maxf(u, v))
	return lo < hi


func free_spot(id: String, p: Vector3, fat := 0.3) -> bool:
	var m: Dictionary = rooms[id]
	if p.x < m.x0 + 0.36 or p.x > m.x1 - 0.36 or p.z < m.z0 + 0.36 or p.z > m.z1 - 0.36:
		return false
	return m.busy.all(func(q): return not q.grow(fat).has_point(Vector2(p.x, p.z)))


var map := PackedByteArray()
var map_at := Vector2.ZERO
var map_wide := 0


## The free floor of one room on a grid of a tenth of a metre, for small feet that ask often.
func draw_map(id: String, fat: float) -> void:
	var m: Dictionary = rooms[id]
	map_at = Vector2(m.x0, m.z0)
	map_wide = ceili((m.x1 - m.x0) / 0.1)
	var deep := ceili((m.z1 - m.z0) / 0.1)
	map.resize(map_wide * deep)
	map.fill(1)
	for z in deep:
		for x in map_wide:
			if x < 3 or z < 3 or x > map_wide - 4 or z > deep - 4:
				map[z * map_wide + x] = 0
	for q: Rect2 in m.busy:
		var g := q.grow(fat)
		for z in range(maxi(0, floori((g.position.y - m.z0) / 0.1)), mini(deep, ceili((g.end.y - m.z0) / 0.1))):
			for x in range(maxi(0, floori((g.position.x - m.x0) / 0.1)), mini(map_wide, ceili((g.end.x - m.x0) / 0.1))):
				map[z * map_wide + x] = 0


func on_map(p: Vector3) -> bool:
	var x := int((p.x - map_at.x) * 10.0)
	var z := int((p.z - map_at.y) * 10.0)
	return x >= 0 and z >= 0 and x < map_wide and z * map_wide + x < map.size() and map[z * map_wide + x] == 1


## Doors, middles of rooms and all roads. Called when everything stands.
func ways() -> void:
	for w in roads.duplicate():  # where rooms lie open to each other, something may stand in between by now
		var a: Dictionary = spots[w[0]]
		var c: Dictionary = spots[w[1]]
		if w[2] == "walk" and a.room and c.room and a.room != c.room and not (free_spot(a.room, a.at, 0.24) and free_spot(c.room, c.at, 0.24)):
			roads.erase(w)
			for n in [w[0], w[1]]:
				_drop(n)
	for h in holes:
		if h.kind == "window" or h.kind == "front":
			continue
		var t := side(h.a, h.side_a)
		var y: float = levels[h.level]
		var mid := Vector3(h.mid, y, h.at) if h.axis == "x" else Vector3(h.at, y, h.mid)
		var n := t.basis.z
		var one := "%s > %s" % [h.a, h.b if h.b else "garden"]
		var two := "%s > %s" % [h.b if h.b else "garden", h.a]
		if h.kind == "open":
			continue
		spot(one, mid + n * 0.62, h.a)
		spot(two, mid - n * (0.62 if h.b else 0.9), h.b)
		var leaf = h.leaf
		roads.append([one, two, "door", (func() -> bool: return not leaf.shut) if leaf else Callable()])
	for id in rooms:
		_net(id)


func _drop(n: String) -> void:
	rooms[spots[n].room].spots.erase(n)
	spots.erase(n)
	roads = roads.filter(func(w): return w[0] != n and w[1] != n)


## Joins the places of one room: straight where nothing stands in the way, else round the furniture with a bend or two.
func _net(id: String) -> void:
	var m: Dictionary = rooms[id]
	var mid := Vector3(0.5 * (m.x0 + m.x1), m.y, 0.5 * (m.z0 + m.z1))
	var best := Vector3.INF  # the free place nearest to the middle
	var x: float = m.x0 + 0.4
	while x < m.x1 - 0.3:
		var z: float = m.z0 + 0.4
		while z < m.z1 - 0.3:
			var p := Vector3(x, m.y, z)
			if p.distance_squared_to(mid) < best.distance_squared_to(mid) and free_spot(id, p, 0.34):
				best = p
			z += 0.2
		x += 0.2
	if best != Vector3.INF:
		var near := ""
		for s in m.spots:
			if spots[s].at.distance_to(best) < 0.6 and not " > " in s:
				near = s
		if near == "" or true:
			spot(id, best, id)
	var names: Array = m.spots.duplicate()
	var links := {}  # name -> {name: length}
	for n in names:
		links[n] = {}
	var join := func(a: String, c: String) -> void:
		if a == c or links[a].has(c):
			return
		var l: float = spots[a].at.distance_to(spots[c].at)
		links[a][c] = l
		links[c][a] = l
		roads.append([a, c, "walk", Callable()])
	for i in names.size():
		for j in range(i + 1, names.size()):
			if free_way(id, spots[names[i]].at, spots[names[j]].at, 0.27):
				join.call(names[i], names[j])
	# who cannot be reached, or only by a long way round?
	var pairs := []
	for i in names.size():
		for j in range(i + 1, names.size()):
			if not links[names[i]].has(names[j]):
				pairs.append([spots[names[i]].at.distance_to(spots[names[j]].at), names[i], names[j]])
	pairs.sort_custom(func(p, q): return p[0] < q[0])
	for q in pairs:
		var d := _along(links, q[1], q[2])
		if d < 1.35 * q[0] + 0.3:
			continue
		var line := _find(id, spots[q[1]].at, spots[q[2]].at)
		if line.is_empty():
			continue
		var l := 0.0
		for k in range(1, line.size()):
			l += line[k].distance_to(line[k - 1])
		if d < 1.2 * l + 0.3:
			continue
		var last: String = q[1]
		for k in range(1, line.size() - 1):
			var nn := ""
			for s in links:  # a bend that is there already
				if " bend " in s and spots[s].at.distance_to(line[k]) < 0.45:
					nn = s
			if nn == "":
				nn = "%s bend %d" % [id, m.spots.size()]
				spot(nn, line[k], id)
				links[nn] = {}
			join.call(last, nn)
			last = nn
		join.call(last, q[2])
	# a corner nobody can walk to is no place
	var root := ""
	for n: String in links:
		if " > " in n or n.begins_with("stair"):
			root = n
			break
	if root == "":
		return
	for n: String in links.keys():
		if n != root and _along(links, root, n) == INF:
			if n.begins_with("at the ") or n == id or " bend " in n:
				_drop(n)
			elif not " > " in n:  # a second door has ways of its own
				push_warning("no way in %s from %s to %s" % [id, root, n])
				roads.append([root, n, "walk", Callable()])


func _along(links: Dictionary, a: String, b: String) -> float:
	var cost := {a: 0.0}
	var open := [a]
	while open:
		var k: String = open[0]
		for o in open:
			if cost[o] < cost[k]:
				k = o
		if k == b:
			return cost[k]
		open.erase(k)
		for to in links[k]:
			var c: float = cost[k] + links[k][to]
			if c < cost.get(to, 1e9):
				cost[to] = c
				if to not in open:
					open.append(to)
	return INF


var _maps := {}
const STEP := 0.2


func _cells(id: String, fat: float) -> PackedByteArray:
	var key := "%s %.2f" % [id, fat]
	if _maps.has(key):
		return _maps[key]
	var m: Dictionary = rooms[id]
	var nx := int((m.x1 - m.x0) / STEP) + 1
	var nz := int((m.z1 - m.z0) / STEP) + 1
	var c := PackedByteArray()
	c.resize(nx * nz)
	for z in nz:
		for x in nx:
			var px: float = x * STEP
			var pz: float = z * STEP
			c[z * nx + x] = int(px > 0.33 and pz > 0.33 and px < m.x1 - m.x0 - 0.33 and pz < m.z1 - m.z0 - 0.33)
	for q: Rect2 in m.busy:
		var g := q.grow(fat)
		for z in range(maxi(0, ceili((g.position.y - m.z0) / STEP)), mini(nz, floori((g.end.y - m.z0) / STEP) + 1)):
			for x in range(maxi(0, ceili((g.position.x - m.x0) / STEP)), mini(nx, floori((g.end.x - m.x0) / STEP) + 1)):
				c[z * nx + x] = 0
	_maps[key] = c
	return c


## The way round the furniture on a small grid, pulled straight: a list of points.
func _find(id: String, a: Vector3, b: Vector3) -> Array:
	var m: Dictionary = rooms[id]
	var nx := int((m.x1 - m.x0) / STEP) + 1
	var nz := int((m.z1 - m.z0) / STEP) + 1
	var from := Vector2i(roundi((a.x - m.x0) / STEP), roundi((a.z - m.z0) / STEP))
	var to := Vector2i(roundi((b.x - m.x0) / STEP), roundi((b.z - m.z0) / STEP))
	for fat: float in [0.29, 0.24, 0.19]:
		var free := _cells(id, fat)
		var came := PackedInt32Array()
		came.resize(nx * nz)
		came.fill(-1)
		var start := from.y * nx + from.x
		var goal := to.y * nx + to.x
		if start < 0 or goal < 0 or start >= came.size() or goal >= came.size():
			return []
		came[start] = start
		var line := [start]
		var i := 0
		while i < line.size() and came[goal] < 0:
			var k: int = line[i]
			i += 1
			var kx := k % nx
			var kz := k / nx
			for d in [Vector2i(1, 0), Vector2i(0, 1), Vector2i(-1, 0), Vector2i(0, -1), Vector2i(1, 1), Vector2i(1, -1), Vector2i(-1, 1), Vector2i(-1, -1)]:
				var qx: int = kx + d.x
				var qz: int = kz + d.y
				if qx < 0 or qz < 0 or qx >= nx or qz >= nz:
					continue
				var q := qz * nx + qx
				if came[q] >= 0 or free[q] == 0 and q != goal:
					continue
				came[q] = k
				line.append(q)
		if came[goal] < 0:
			continue
		var back := [b]
		var c := goal
		while c != start:
			c = came[c]
			back.push_front(Vector3(m.x0 + (c % nx) * STEP, m.y, m.z0 + (c / nx) * STEP))
		back[0] = a
		var out := [a]
		var j := 0
		while j < back.size() - 1:
			var far := j + 1
			for k in range(back.size() - 1, j, -1):
				if free_way(id, back[j], back[k], fat - 0.02):
					far = k
					break
			out.append(back[far])
			j = far
		return out
	return []


var told_at := {}


## Hands the places and ways to the teacher. A place that lies beside a way it has no share in gets a road of its own.
func tell() -> void:
	# places that lie almost on top of each other become one
	var names := spots.keys()
	var worth := func(n: String) -> int: return 0 if " > " in n or n.begins_with("stair") else 1 if n.begins_with("at the ") else 2 if n.begins_with("by the ") else 4 if " bend " in n else 3
	names.sort_custom(func(m, n): return worth.call(m) < worth.call(n) or worth.call(m) == worth.call(n) and m < n)
	var same := {}
	var kept := []
	for n: String in names:
		same[n] = n
		for k: String in kept:
			var l: float = spots[n].at.distance_to(spots[k].at)
			if l > 0.55 or spots[n].room != spots[k].room:
				continue
			if l < 0.1 or _serves(n, spots[k].at):
				same[n] = k
				break
			if worth.call(k) >= 3 and _serves(k, spots[n].at) and _serves(n, spots[n].at):
				spots[k].at = spots[n].at
				same[n] = k
				break
		if same[n] == n:
			kept.append(n)
	told_as = same
	var told := []
	var knows := {}
	for w in roads:
		var v := [same[w[0]], same[w[1]], w[2], w[3]]
		if v[0] != v[1] and not knows.has(v[0] + "|" + v[1]):
			told.append(v)
			knows[v[0] + "|" + v[1]] = true
			knows[v[1] + "|" + v[0]] = true
	var more := []
	for s in kept:
		var p: Vector3 = spots[s].at
		for w in told:
			if w[0] == s or w[1] == s:
				continue
			var a: Vector3 = spots[w[0]].at
			var c: Vector3 = spots[w[1]].at
			if absf(a.y - p.y) > 0.5 or absf(c.y - p.y) > 0.5:
				continue
			if Geometry3D.get_closest_point_to_segment(p, a, c).distance_to(p) >= 0.8:
				continue
			for e: String in [w[0], w[1]]:
				if not knows.has(s + "|" + e) and spots[s].room != "" and spots[e].room == spots[s].room and free_way(spots[s].room, p, spots[e].at, 0.2):
					knows[s + "|" + e] = true
					knows[e + "|" + s] = true
					more.append([s, e, "walk", Callable()])
	# a road is left out when going over other places is as short
	var all := told + more
	var next := {}
	for w in all:
		for q in [[w[0], w[1]], [w[1], w[0]]]:
			if not next.has(q[0]):
				next[q[0]] = {}
			next[q[0]][q[1]] = spots[w[0]].at.distance_to(spots[w[1]].at)
	var plain := all.filter(func(w): return w[2] == "walk" and not w[3].is_valid())
	plain.sort_custom(func(v, w): return next[v[0]][v[1]] > next[w[0]][w[1]])
	for w in plain:
		var l: float = next[w[0]][w[1]]
		next[w[0]].erase(w[1])
		next[w[1]].erase(w[0])
		if _along(next, w[0], w[1]) > 1.05 * l + 0.04:
			next[w[0]][w[1]] = l
			next[w[1]][w[0]] = l
		else:
			all.erase(w)
	for s in kept:
		told_at[s] = spots[s].at + Vector3(0, 0.9, 0)  # at the height of a belt: one looks ahead, not at the floor
		var near := 0.6
		for o in kept:
			if o != s and absf(spots[o].at.y - spots[s].at.y) < 0.5:
				near = minf(near, 0.5 * spots[s].at.distance_to(spots[o].at))
		Yard.spot(s, told_at[s], maxf(near, 0.17))
		var room: String = spots[s].room
		if not told_in.has(room):
			told_in[room] = []
		told_in[room].append(s)
	for w in all:
		Yard.road(w[0], w[1], w[2], w[3])
		for q in [[w[0], w[1]], [w[1], w[0]]]:
			if not near_by.has(q[0]):
				near_by[q[0]] = {}
			near_by[q[0]][q[1]] = _far(told_at[q[0]], told_at[q[1]])


## Could one go on from here just as well as from the place itself?
func _serves(n: String, at: Vector3) -> bool:
	var room: String = spots[n].room
	if room == "":
		return false
	for w in roads:
		if w[0] == n or w[1] == n:
			var o: Dictionary = spots[w[1] if w[0] == n else w[0]]
			if o.room == room and o.at.distance_to(at) > 0.1 and not free_way(room, at, o.at, 0.23):
				return false
	return true


func _apart(a: Rect2, x: float, z: float) -> float:
	return Vector2(maxf(maxf(x - a.end.x, a.position.x - x), 0.0), maxf(maxf(z - a.end.y, a.position.y - z), 0.0)).length()


# ---- the way on from where one is ------------------------------------------------------------------------------------
var told_in := {}  # room -> the told places in it
var went := "-"  # where one was sent the last time
var told_as := {}  # place -> the told place it has become one with
var trees := {}  # told place -> {told place: [how far from there, the next one on the way there]}


## Tells the teacher where to walk now: to the place that can be reached straight from here and lies on the shortest way to the goal. By itself
## it only remembers whose circle it was in last, and by now a wall may be in between. The answer is told as a place "you" with a single road.
## Returns by how much the way round is longer than the bee's.
func guide(p: Vector3, goal: Vector3) -> float:
	if told_at.is_empty():
		return 0.0
	var b := _near_goal(goal)
	var v := _onward(p, goal, b, went)
	went = v
	if v == "":  # nothing in between
		Yard.here = b
		return 0.0
	Yard.spot("you", p + Vector3(0, -2.0 if goal.y > p.y - 0.5 else 2.0, 0), 0.0)  # far enough away never to be taken for the place nearest to a goal
	Yard.road("you", v, "walk", Callable(), false)
	Yard.here = "you"
	return _far(p, told_at[v]) + trees[b][v][0] + _far(told_at[b], goal) - p.distance_to(goal)


## How far it is on foot from here to there, seen from where one really stands.
func way(p: Vector3, goal: Vector3) -> float:
	var b := _near_goal(goal)
	var v := _onward(p, goal, b, "-")
	if v == "":
		return _flat(p, goal)
	return _flat(p, told_at[v]) + trees[b][v][0] + _flat(told_at[b], goal)


var _nearest := {}


func _near_goal(goal: Vector3) -> String:
	var c := Vector3i(goal * 25.0)
	if not _nearest.has(c):
		_nearest[c] = _closest(goal, "")
	return _nearest[c]


func _onward(p: Vector3, goal: Vector3, b: String, before: String) -> String:
	if not trees.has(b):
		trees[b] = _tree(b)
	var tree: Dictionary = trees[b]
	var can := {}  # place -> is it sure that nothing stands in between?
	var room := room_of(p + UP * 0.05)
	for f in flights:
		var q: Vector3 = f.back * p
		if q.x > -0.04 and q.x < f.run + 0.04 and q.z > -0.1 and q.z < f.wide + 0.1 and q.y > -0.35 and q.y < f.up + 0.35:
			can = {told_as.get("stair foot", ""): true, told_as.get("stair head", ""): true}
	if can.is_empty():
		for h in holes:  # in a doorway there are two ways
			if h.kind in ["window", "front", "open"] or absf(levels[h.level] - p.y) > 0.6:
				continue
			var off: float = p.z - h.at if h.axis == "x" else p.x - h.at
			var along: float = p.x - h.mid if h.axis == "x" else p.z - h.mid
			if absf(off) < 0.3 and absf(along) < 0.5 * h.w:
				var other: String = h.b if h.b else "garden"
				can = {told_as.get("%s > %s" % [h.a, other], ""): true, told_as.get("%s > %s" % [other, h.a], ""): true}
	if can.is_empty():
		if _direct(room, p, goal, b, before):
			return ""
		for k: String in told_in.get(room, []):
			can[k] = room == ""  # out in the garden nothing stands in the way
			for o: String in near_by.get(k, {}):  # through a door, up or down the stairs: only along the road itself
				if spots[o].room != room and _off_road(p, k, o) < 0.2:
					can[o] = true
	var line := []
	for k: String in can:
		if told_at.has(k) and tree.has(k):
			line.append([_flat(p, told_at[k]) + tree[k][0] - (0.4 if k == before else 0.0), k])
	line.sort_custom(func(m, n): return m[0] < n[0])
	for q in line:
		var k: String = q[1]
		if _flat(p, told_at[k]) < 0.16:  # there already
			return "" if k == b else tree[k][1]
		if can[k] or _straight(room, p, told_at[k], 0.07 if k == before else 0.15):
			return k
	var best := ""  # shut in by furniture: to the nearest place, whatever is in between
	var least := 1e9
	for q in line:
		var d := _flat(p, told_at[q[1]])
		if d < least:
			least = d
			best = q[1]
	return best


func _flat(p: Vector3, q: Vector3) -> float:
	return Vector2(p.x - q.x, p.z - q.z).length()


## How far beside the road from a to c this is; before its beginning and behind its end it is not on it at all.
func _off_road(p: Vector3, a: String, c: String) -> float:
	var m := Vector2(told_at[a].x, told_at[a].z)
	var d := Vector2(told_at[c].x, told_at[c].z) - m
	var q := Vector2(p.x, p.z) - m
	var l := d.length()
	if l < 0.05:
		return q.length()
	var along := q.dot(d) / l
	return absf(q.cross(d)) / l if along > -0.05 and along < l else INF


## Can one just walk there, past every corner at this distance? Whoever touches a thing already must get away from it.
func _straight(room: String, p: Vector3, q: Vector3, off: float) -> bool:
	if room == "":
		return true
	var a := Vector2(p.x, p.z)
	var c := Vector2(q.x, q.z)
	for g: Rect2 in rooms[room].busy:
		var fat := minf(off, _apart(g, p.x, p.z) - 0.02)
		if fat < -0.015 or not _meets(g.grow(maxf(fat, 0.0)), a, c):
			continue
		if fat <= 0.0 or _meets(g.grow_individual(fat, 0, fat, 0), a, c) or _meets(g.grow_individual(0, fat, 0, fat), a, c):
			return false
		for e: Vector2 in [g.position, g.end, Vector2(g.position.x, g.end.y), Vector2(g.end.x, g.position.y)]:
			if Geometry2D.get_closest_point_to_segment(e, a, c).distance_squared_to(e) < fat * fat:
				return false
	return true


## Nothing between here and where one would stand to lay a hand on the goal?
func _direct(room: String, p: Vector3, goal: Vector3, b: String, before: String) -> bool:
	var d := _flat(p, goal)
	if spots[b].room != room or absf(told_at[b].y - 0.9 - p.y) > 0.6:
		return false
	if d < 0.8:
		return true
	if room == "":
		return d < 2.2
	if _straight(room, p, goal + Vector3(p.x - goal.x, 0, p.z - goal.z) * (0.75 / d), 0.07 if before == "" else 0.15):
		return true
	if d > _flat(told_at[b], goal) + 0.3:
		return false
	var a := Vector2(p.x, p.z)
	var c := Vector2(goal.x, goal.z)
	for g: Rect2 in rooms[room].busy:
		if _apart(g, goal.x, goal.z) > 0.35 and _meets(g, a, c):
			return false
	return true


## From everywhere to b: how far, and which place comes next.
func _tree(b: String) -> Dictionary:
	var out := {b: [0.0, b]}
	var open := [b]
	while open:
		var k: String = open[0]
		for o in open:
			if out[o][0] < out[k][0]:
				k = o
		open.erase(k)
		for to in near_by.get(k, {}):
			var c: float = out[k][0] + near_by[k][to]
			if not out.has(to) or c < out[to][0]:
				out[to] = [c, k]
				if to not in open:
					open.append(to)
	return out


## The teacher goes to the known place nearest to a goal, and does not know about walls: where that place lies in another room, the goal
## is drawn a little toward the nearest known place of its own room.
func fair_goal(p: Vector3) -> Vector3:
	var room := room_of(p + Vector3.UP * 0.05)
	var s := _closest(p, "")
	if room == "" or s == "" or spots[s].room == room:
		return p
	var own := _closest(p, room)
	if own == "":
		return p
	for k: float in [0.15, 0.3, 0.45, 0.6, 0.8]:
		var q := p.lerp(Vector3(told_at[own].x, p.y, told_at[own].z), k)
		if spots[_closest(q, "")].room == room:
			return q
	return told_at[own]


func _closest(p: Vector3, room: String) -> String:
	var best := ""
	var far := 1e9
	for k in told_at:
		if room != "" and spots[k].room != room:
			continue
		var d: Vector3 = told_at[k] - p
		var c := Vector2(Vector2(d.x, d.z).length(), 4.0 * d.y).length()
		if c < far:
			far = c
			best = k
	return best


## Where one would stand to lay a hand on this: close by, on free floor, with as little furniture as possible in between.
func stand(p: Vector3) -> Vector3:
	var room := room_of(p + Vector3.UP * 0.05)
	if room == "":
		return Vector3.INF
	var m: Dictionary = rooms[room]
	var best := Vector3.INF
	var least := 9.0
	for r: float in [0.5, 0.62, 0.78]:
		for k in 16:
			var a := k * TAU / 16.0
			var q := Vector3(p.x + cos(a) * r, m.y, p.z + sin(a) * r)
			if not free_spot(room, q, 0.27):
				continue
			var under := 0.0
			for i in range(1, 13):
				var x := Vector2(lerpf(q.x, p.x, i / 12.0), lerpf(q.z, p.z, i / 12.0))
				for g: Rect2 in m.busy:
					if g.has_point(x):
						under += r / 12.0
						break
			var cost := 2.0 * under + absf(r - 0.6)
			if under < 0.5 and cost < least and _mine(room, q) != "" and (free_way(room, q, spots[_mine(room, q)].at, 0.24) or not _find(room, q, spots[_mine(room, q)].at).is_empty()):
				least = cost
				best = q
	return best


func in_reach(p: Vector3) -> bool:
	return stand(p) != Vector3.INF


## A place of its own before this thing, joined to the ways of the room.
func stand_by(n: String, p: Vector3) -> void:
	var q := stand(p)
	if q != Vector3.INF:
		join(n, q, room_of(p + Vector3.UP * 0.05), 0.3)


func join(n: String, q: Vector3, room: String, apart := 0.0) -> void:
	if room == "":
		return
	var near: Array = rooms[room].spots.duplicate()
	near.sort_custom(func(a, b): return spots[a].at.distance_to(q) < spots[b].at.distance_to(q))
	if near.is_empty() or spots[near[0]].at.distance_to(q) < apart:
		return
	spot(n, q, room)
	var joined := 0
	for k: String in near:
		if free_way(room, q, spots[k].at, 0.25):
			roads.append([n, k, "walk", Callable()])
			joined += 1
	if joined == 0:
		for k: String in near.slice(0, 2):
			var line := _find(room, q, spots[k].at)
			var last := n
			for i in range(1, line.size() - 1):
				var b := "%s bend %d" % [n, spots.size()]
				spot(b, line[i], room)
				roads.append([last, b, "walk", Callable()])
				last = b
			if line:
				roads.append([last, k, "walk", Callable()])


func _mine(room: String, p: Vector3) -> String:
	var best := ""
	for k in rooms[room].spots:
		if best == "" or spots[k].at.distance_to(p) < spots[best].at.distance_to(p):
			best = k
	return best


func _far(p: Vector3, q: Vector3) -> float:
	return Vector2(Vector2(p.x - q.x, p.z - q.z).length(), 1.5 * (p.y - q.y)).length()


## How far it is on foot from here to there over the told ways, reckoned as the teacher reckons it.
func walk(p: Vector3, q: Vector3) -> float:
	var m := _place_of(p)
	var n := _place_of(q)
	var flat := Vector2(p.x - q.x, p.z - q.z).length()
	if m == n or m == "" or n == "":
		return flat
	if not trees.has(m):
		trees[m] = _tree(m)
	if not trees[m].has(n):
		return flat + 6.0
	var last: Vector3 = told_at[trees[m][n][1]]  # the last place before n: from there one goes straight on to q, when that is shorter
	var e: Vector3 = told_at[n]
	return Vector2(p.x - told_at[m].x, p.z - told_at[m].z).length() + trees[m][n][0] - near_by[n][trees[m][n][1]] + minf(_flat(last, e) + _flat(e, q), _flat(last, q) + 0.4)


var near_by := {}  # told place -> {told place next to it: how far}
var place_of := {}


func _place_of(p: Vector3) -> String:
	var c := Vector3i(p * 5.0)
	if not place_of.has(c):
		var room := room_of(p + Vector3.UP * 0.05)
		place_of[c] = _closest(p, room) if room != "" else ""
		if place_of[c] == "":
			place_of[c] = _closest(p, "")
	return place_of[c]
