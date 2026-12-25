extends RefCounted
## A home laid out by chance: rooms on both sides of a hall, one or two floors, doors, windows, stairs with a landing, a garden behind it.
## Everything stands along x and z. A map of free floor (one square is CELL wide) is kept for the furniture, the creatures and the teacher's roads.

const Build := preload("res://play/tidy_up/build.gd")
const UP := Vector3.UP
const HIGH := 2.9  # from floor to floor
const ROOF := 2.6  # floor to ceiling
const HALF := 0.08  # half an inner wall
const OUT := 0.24  # how far the outer wall stands out
const CELL := 0.2
const FAT := 0.3  # room a walker needs around itself

var game: Node3D
var r: RandomNumberGenerator
var look := {}
var floors := 1
var wide := 0.0
var deep := 0.0
var rooms := []
var doors := []
var stair := {}
var garden := Rect2()
var back := Vector2.ZERO  # the way out into the garden
var front := {}
var maps: Array[AStarGrid2D] = []
var origin := Vector2.ZERO  # of the map
var shell := Build.new()
var body: Array[StaticBody3D] = []  # walls and floors of each storey
var stuff: Array[StaticBody3D] = []  # what stands in the rooms
var _mx := false
var _swap := false
var _w := 0.0
var _d := 0.0


func _init(g: Node3D, chance: RandomNumberGenerator) -> void:
	game = g
	r = chance


# ---- the plan, drawn with the street at z = 0 and the garden behind, then turned and mirrored -------------------------
func _tr(p: Vector2) -> Vector2:
	if _mx:
		p.x = _w - p.x
	return Vector2(p.y, p.x) if _swap else p


func _way(p: Vector2) -> Vector2:
	if _mx:
		p.x = -p.x
	return Vector2(p.y, p.x) if _swap else p


func _rect(q: Rect2) -> Rect2:
	var a := _tr(q.position)
	var b := _tr(q.end)
	return Rect2(Vector2(minf(a.x, b.x), minf(a.y, b.y)), (b - a).abs())


func _pick(a: Array):
	return a[r.randi() % a.size()]


func plan(two: bool, baby: bool) -> void:
	floors = 2 if two else 1
	_mx = r.randf() < 0.5
	_swap = r.randf() < 0.5
	var hw := snappedf(r.randf_range(2.5, 2.8), 0.1)
	var xl := snappedf(r.randf_range(4.2, 5.4), 0.1)
	var xr := snappedf(r.randf_range(3.6, 4.8), 0.1)
	var hl := snappedf(r.randf_range(7.8, 8.8), 0.1)
	var bd := 0.0  # depth of rooms that lie across the end of the hall
	if not two:
		if r.randf() < 0.5:
			hl = snappedf(r.randf_range(4.6, 5.4), 0.1)
			bd = snappedf(r.randf_range(3.9, 4.6), 0.1)
		else:
			hl = snappedf(r.randf_range(9.0, 9.8), 0.1)
	_w = xl + hw + xr
	_d = hl + bd
	var side := -1.0 if r.randf() < 0.5 else 1.0  # where the stairs lean on
	var z0 := 1.8
	var z1 := z0 + 3.7
	if two:
		var x := xl + HALF if side < 0 else xl + hw - HALF - 0.95
		stair = {"rect": Rect2(x, z0, 0.95, 3.7), "side": side}
	for f in floors:
		var hall := _room("hall" if f == 0 else "landing", f, Rect2(xl, 0, hw, hl))
		var cuts_l := []
		var cuts_r := []
		if two:
			cuts_l = [hl * r.randf_range(0.42, 0.58)]
			cuts_r = [hl * r.randf_range(0.4, 0.6)] if f == 1 or r.randf() < 0.6 else []
		elif bd > 0:
			cuts_r = [hl * r.randf_range(0.42, 0.58)] if r.randf() < 0.4 else []
		else:
			cuts_l = [hl * r.randf_range(0.45, 0.55)]
			cuts_r = [hl * r.randf_range(0.31, 0.35), hl * r.randf_range(0.64, 0.69)]
		var got := []
		for e in [[0.0, xl, cuts_l, -1.0], [xl + hw, _w, cuts_r, 1.0]]:
			var line: Array = [0.0] + e[2] + [hl]
			var last := {}
			for i in line.size() - 1:
				var a := snappedf(line[i], 0.1)
				var b := snappedf(line[i + 1], 0.1)
				var m := _room("", f, Rect2(e[0], a, e[1] - e[0], b - a))
				m.side = e[3]
				got.append(m)
				var spans := [[a + 0.62, b - 0.62]]
				if two and e[3] == side:  # not where the stairs are
					spans = [[a + 0.62, minf(b, z0) - 0.55], [maxf(a, z1) + 0.62, b - 0.62]]
				spans = spans.filter(func(s): return s[1] >= s[0])
				if spans.is_empty():
					push_error("no place for a door")
					spans = [[a + 0.62, b - 0.62]]
				var s: Array = _pick(spans)
				_door(hall, m, Vector2(e[1] if e[3] < 0 else e[0], r.randf_range(s[0], s[1])), Vector2(e[3], 0))
				if last:
					last.next = m
				last = m
		if bd > 0:
			var x := xl + hw * r.randf_range(0.47, 0.53)
			var a := _room("", f, Rect2(0, hl, x, bd))
			var b := _room("", f, Rect2(x, hl, _w - x, bd))
			_door(hall, a, Vector2((xl + x) / 2, hl), Vector2(0, 1))
			_door(hall, b, Vector2((x + xl + hw) / 2, hl), Vector2(0, 1))
			got[0].next = a
			got[-1].next = b
			got += [a, b]
		_uses(f, got, two, baby)
	# neighbours joined without the hall
	for m in rooms:
		if not m.has("next"):
			continue
		var n: Dictionary = m.next
		var open: bool = [m.use, n.use] in [["living", "kitchen"], ["kitchen", "living"], ["living", "dining"], ["dining", "living"], ["dining", "kitchen"], ["kitchen", "dining"]]
		if open and r.randf() < 0.8 or not open and r.randf() < 0.25 and m.use not in ["bath", "nursery", "utility"] and n.use not in ["bath", "nursery", "utility"]:
			var a := maxf(m.rect.position.x, n.rect.position.x) + 0.7
			var b := minf(m.rect.end.x, n.rect.end.x) - 0.7
			if open:
				a += 0.4
				b -= 0.4
			if b > a:
				var d := _door(m, n, Vector2(r.randf_range(a, b), m.rect.end.y), Vector2(0, 1))
				if open:
					d.wide = 1.7
					d.leaf = false
	# the front door, the door into the garden
	var hall: Dictionary = rooms[0]
	var fx := xl + (hw * 0.5 if not two else (0.5 * (hw + 1.0) if side < 0 else 0.5 * (hw - 1.0)))
	front = _door(hall, {}, Vector2(fx, 0), Vector2(0, -1))
	front.wide = 0.95
	var way_out := rooms.filter(func(m): return m.floor == 0 and is_equal_approx(m.rect.end.y, _d) and m.use in ["kitchen", "living", "dining", "hall"])
	if way_out.is_empty():
		way_out = rooms.filter(func(m): return m.floor == 0 and is_equal_approx(m.rect.end.y, _d))
	var o: Dictionary = _pick(way_out)
	var gx := r.randf_range(o.rect.position.x + 0.9, o.rect.end.x - 0.9)
	if o.use == "hall" and two:
		gx = fx
	var gd := _door(o, {}, Vector2(gx, _d), Vector2(0, 1))
	gd.garden = true
	gd.wide = 0.95
	garden = Rect2(-0.6, _d + OUT, _w + 1.2, 7.4)
	# turned and mirrored
	for m in rooms:
		m.rect = _rect(m.rect)
		m.box = m.rect.grow(-HALF)
		m.erase("next")
	for d in doors:
		d.at = _tr(d.at)
		d.dir = _way(d.dir)
	if two:
		stair.rect = _rect(stair.rect)
		stair.up = _way(Vector2(0, 1))
		stair.lean = _way(Vector2(side, 0))
	garden = _rect(garden)
	back = _way(Vector2(0, 1))
	wide = _d if _swap else _w
	deep = _w if _swap else _d


func _room(use: String, f: int, q: Rect2) -> Dictionary:
	var m := {"id": rooms.size(), "use": use, "floor": f, "rect": q, "box": q, "doors": [], "wins": [], "taken": [], "tall": [], "tops": [], "name": ""}
	rooms.append(m)
	return m


func _door(a: Dictionary, b: Dictionary, at: Vector2, dir: Vector2) -> Dictionary:
	var d := {"a": a.id, "b": b.get("id", -1), "floor": a.floor, "at": at, "dir": dir, "wide": 0.86, "leaf": true, "garden": false}
	doors.append(d)
	a.doors.append(d)
	if b:
		b.doors.append(d)
	return d


func _uses(f: int, got: Array, two: bool, baby: bool) -> void:
	var by := got.duplicate()
	by.sort_custom(func(a, b): return a.rect.get_area() > b.rect.get_area())
	var want: Array
	if two:
		want = ["living", "kitchen", "utility", _pick(["dining", "office"])] if f == 0 else ["kid", "bedroom", "nursery" if baby else "office", "bath"]
		if f == 0 and got.size() == 3:
			want = ["living", "kitchen", "utility"]
		if f == 1 and r.randf() < 0.5:
			want = ["bedroom", "kid"] + want.slice(2)
	else:
		want = ["living", "kitchen", "bedroom", "kid", "utility"]
		if got.size() == 6:
			want = ["living", "kitchen", "kid", "bedroom", "nursery" if baby else "office", "utility"]
		elif got.size() == 4:
			want = ["living", "kid", "kitchen", "utility"]
	# the kitchen lies next to the living room when it can
	for i in by.size():
		by[i].use = want[mini(i, want.size() - 1)]
	if f == 0:
		var l: Dictionary = by[0]
		for m in got:
			if (l.get("next") == m or m.get("next") == l) and m.use not in ["living", "kitchen", "utility"] and m.rect.get_area() > 11.0:
				var k: Dictionary = got.filter(func(x): return x.use == "kitchen")[0]
				if l.get("next") != k and k.get("next") != l:
					k.use = m.use
					m.use = "kitchen"
	for m in got:
		m.name = m.use


func room(use: String) -> Dictionary:
	for m in rooms:
		if m.use == use:
			return m
	return {}


func room_at(p: Vector3) -> Dictionary:
	var f := clampi(int((p.y + 0.4) / HIGH), 0, floors - 1)
	for m in rooms:
		if m.floor == f and m.rect.has_point(Vector2(p.x, p.z)):
			return m
	return {}


# ---- walls, floors, windows, stairs --------------------------------------------------------------------------------------
func raise() -> void:
	shell.cut = 7.0
	for f in floors + 1:
		for k in 2:
			var b := StaticBody3D.new()
			b.name = ("Walls%d" if k == 0 else "Stuff%d") % f
			b.collision_layer = 1 | 128 if k == 0 else 1
			b.collision_mask = 0
			game.add_child(b)
			(body if k == 0 else stuff).append(b)
	for m in rooms:
		m.wall = look.walls[m.id % look.walls.size()] if not look.uses.has(m.use) else look.uses[m.use].wall
		m.ground = look.floor if not look.uses.has(m.use) else look.uses[m.use].floor
	_windows()
	for f in floors:
		_floor(f)
		_walls(f)
	if stair:
		_stairs()
	_outside()
	shell.pour(game, true)


func solid(at: Vector3, s: Vector3, f := 0, yaw := 0.0, wall := false) -> CollisionShape3D:
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = s.max(Vector3.ONE * 0.02)
	c.transform = Transform3D(Basis(UP, yaw), at + UP * s.y * 0.5)
	(body if wall else stuff)[clampi(f, 0, floors)].add_child(c)
	return c


func _windows() -> void:
	for m in rooms:
		for d: Vector2 in [Vector2(1, 0), Vector2(-1, 0), Vector2(0, 1), Vector2(0, -1)]:
			var q: Rect2 = m.rect
			var edge := q.end.x if d.x > 0 else q.position.x if d.x < 0 else q.end.y if d.y > 0 else q.position.y
			var outer := (is_equal_approx(edge, wide) or is_equal_approx(edge, 0.0)) if d.x else (is_equal_approx(edge, deep) or is_equal_approx(edge, 0.0))
			if not outer:
				continue
			var a := q.position.y if d.x else q.position.x
			var b := q.end.y if d.x else q.end.x
			var long := b - a
			var w: float = minf(long - 1.2, _pick([1.2, 1.4, 1.8]))
			var sill := 0.95
			var h := 1.3
			match m.use:
				"living": w = minf(long - 1.2, 2.2); sill = 0.55; h = 1.75
				"bath", "utility": w = 0.8; sill = 1.35; h = 0.85
				"kitchen": sill = 1.12; h = 1.1
				"hall", "landing": w = 0.8
			var n := 2 if long > 5.6 and m.use != "bath" and w < 2.0 else 1
			for i in n:
				var x := lerpf(a, b, (i + 0.5) / n)
				var spots := [x, a + w / 2 + 0.55, b - w / 2 - 0.55]
				for s in spots:
					if m.doors.all(func(o): return o.dir.abs() != d.abs() or absf((o.at.x if d.x else o.at.y) - edge) > 0.1 or absf((o.at.y if d.x else o.at.x) - s) > w / 2 + o.wide / 2 + 0.25):
						if m.wins.all(func(o): return o.dir != d or absf(o.x - s) > w + 0.4):
							m.wins.append({"x": s, "wide": w, "sill": sill, "high": h, "dir": d, "edge": edge})
							break


func _floor(f: int) -> void:
	var y := f * HIGH
	for m in rooms:
		if m.floor != f:
			continue
		var q: Rect2 = m.rect
		var parts := [q]
		var hole := Rect2()
		if stair and m.use == "landing":
			hole = stair.rect.grow(0.005)
			parts = _minus(q, hole)
		for p: Rect2 in parts:
			var a := Vector3(p.position.x, y, p.position.y)
			var b := Vector3(p.end.x, y, p.end.y)
			shell.quad(m.ground, Vector3(a.x, y, b.z), b, Vector3(b.x, y, a.z), a)
			if f > 0:
				solid(Vector3((a.x + b.x) / 2, y - 0.3, (a.z + b.z) / 2), Vector3(p.size.x, 0.3, p.size.y), f - 1, 0.0, true)
		var up := [q]
		if stair and m.use == "hall":
			up = _minus(q, stair.rect.grow(0.005))
		for p: Rect2 in up:
			var a := Vector3(p.position.x, y + ROOF, p.position.y)
			var b := Vector3(p.end.x, y + ROOF, p.end.y)
			shell.quad(look.ceil, a, Vector3(b.x, a.y, a.z), b, Vector3(a.x, a.y, b.z))
		if hole.has_area():  # the edge of the floor around the stairs
			var h := [Vector3(hole.position.x, y, hole.position.y), Vector3(hole.end.x, y, hole.position.y), Vector3(hole.end.x, y, hole.end.y), Vector3(hole.position.x, y, hole.end.y)]
			for i in 4:
				var a: Vector3 = h[i]
				var b: Vector3 = h[(i + 1) % 4]
				shell.quad(look.trim, b - UP * 0.32, a - UP * 0.32, a, b)
	if f == 0:
		solid(Vector3(wide / 2, -1.0, deep / 2), Vector3(70, 1.0, 70), 0, 0.0, true)


static func _minus(q: Rect2, h: Rect2) -> Array:
	var out := []
	h = h.intersection(q)
	if not h.has_area():
		return [q]
	if h.position.y > q.position.y + 0.01:
		out.append(Rect2(q.position, Vector2(q.size.x, h.position.y - q.position.y)))
	if h.end.y < q.end.y - 0.01:
		out.append(Rect2(Vector2(q.position.x, h.end.y), Vector2(q.size.x, q.end.y - h.end.y)))
	if h.position.x > q.position.x + 0.01:
		out.append(Rect2(Vector2(q.position.x, h.position.y), Vector2(h.position.x - q.position.x, h.size.y)))
	if h.end.x < q.end.x - 0.01:
		out.append(Rect2(Vector2(h.end.x, h.position.y), Vector2(q.end.x - h.end.x, h.size.y)))
	return out


func _walls(f: int) -> void:
	for m in rooms:
		if m.floor != f:
			continue
		for d: Vector2 in [Vector2(1, 0), Vector2(-1, 0), Vector2(0, 1), Vector2(0, -1)]:
			var q: Rect2 = m.rect
			var edge := q.end.x if d.x > 0 else q.position.x if d.x < 0 else q.end.y if d.y > 0 else q.position.y
			var a := q.position.y if d.x else q.position.x
			var b := q.end.y if d.x else q.end.x
			var free := [[a, b]]
			for n in rooms:
				if n.floor != f or n.id == m.id:
					continue
				var e: float = n.rect.position.x if d.x > 0 else n.rect.end.x if d.x < 0 else n.rect.position.y if d.y > 0 else n.rect.end.y
				var c := maxf(a, n.rect.position.y if d.x else n.rect.position.x)
				var g := minf(b, n.rect.end.y if d.x else n.rect.end.x)
				if not is_equal_approx(e, edge) or g - c < 0.02:
					continue
				if d.x + d.y > 0:
					_wall(f, d, edge, c, g, m, n)
				var left := []
				for s in free:
					if g <= s[0] or c >= s[1]:
						left.append(s)
						continue
					if c > s[0] + 0.02:
						left.append([s[0], c])
					if g < s[1] - 0.02:
						left.append([g, s[1]])
				free = left
			for s in free:
				_wall(f, d, edge, s[0], s[1], m, {})


## One straight piece of wall between room m and what lies beyond it in the way d (another room, or the open air).
func _wall(f: int, d: Vector2, edge: float, from: float, to: float, m: Dictionary, n: Dictionary) -> void:
	var y := f * HIGH
	var out := n.is_empty()
	var holes := []
	for o in doors:
		if o.floor == f and o.a in [m.id, n.get("id", -1)] and (o.b in [m.id, n.get("id", -1)]) and o.dir.abs() == d.abs():
			var e: float = o.at.x if d.x else o.at.y
			var x: float = o.at.y if d.x else o.at.x
			if absf(e - edge) < 0.05 and x > from and x < to:
				holes.append({"x": x, "wide": o.wide, "high": 2.06 if o.wide < 1.2 else 2.2, "sill": 0.0, "door": o})
	if out:
		for w in m.wins:
			if w.dir == d and w.x > from and w.x < to:
				holes.append(w)
	holes.sort_custom(func(p, q): return p.x < q.x)
	var at := func(x: float, h: float, off: float) -> Vector3:  # off: along d
		return Vector3(edge + d.x * off, y + h, x) if d.x else Vector3(x, y + h, edge + d.y * off)
	var far := OUT if out else HALF
	var x0 := from
	for h in holes + [{"x": to + 1.0, "wide": 2.0, "sill": 0.0, "high": 0.0, "end": true}]:
		var x1: float = h.x - h.wide / 2
		if x1 - x0 > 0.01:
			_leaf(at, x0, x1, 0.0, HIGH, far, m, n, d, out, f)
			_board(at, x0, x1, m, d, -1.0)
			if not out:
				_board(at, x0, x1, n, d, 1.0)
		if h.has("end"):
			break
		if h.sill > 0.0:
			_leaf(at, h.x - h.wide / 2, h.x + h.wide / 2, 0.0, h.sill, far, m, n, d, out, f)
			_board(at, h.x - h.wide / 2, h.x + h.wide / 2, m, d, -1.0)
		_leaf(at, h.x - h.wide / 2, h.x + h.wide / 2, h.sill + h.high, HIGH, far, m, n, d, out, f)
		_frame(at, h, far, d, m)
		x0 = h.x + h.wide / 2


## A plain rectangle of wall with its two faces and its solid core.
func _leaf(at: Callable, x0: float, x1: float, h0: float, h1: float, far: float, m: Dictionary, n: Dictionary, d: Vector2, out: bool, f: int) -> void:
	var lo: Vector3 = at.call(x0, h0, -HALF)
	var hi: Vector3 = at.call(x1, h1, far)
	solid(Vector3((lo.x + hi.x) / 2, lo.y, (lo.z + hi.z) / 2), (hi - lo).abs(), f, 0.0, true)
	if not Build.seen:
		return
	var top := minf(h1, ROOF)
	_face(m.wall, at, x0, x1, h0, top, -HALF, d, -1.0)
	if out:
		_face(look.outside, at, x0 - 0.0, x1 + 0.0, h0, h1, far, d, 1.0)
	else:
		_face(n.wall, at, x0, x1, h0, top, HALF, d, 1.0)


func _face(m: Material, at: Callable, x0: float, x1: float, h0: float, h1: float, off: float, d: Vector2, sign_: float) -> void:
	if h1 - h0 < 0.01:
		return
	var n := Vector3(d.x, 0, d.y) * sign_
	var right := -n.cross(UP)
	var along := Vector3(0, 0, 1) if d.x else Vector3(1, 0, 0)
	if right.dot(along) < 0:
		var t := x0
		x0 = x1
		x1 = t
	var cuts := [h0, h1]
	var light := [1.0, 1.0]
	if h1 - h0 > 1.8:
		cuts = [h0, h0 + 0.45, h1 - 0.5, h1]
		light = [0.72, 1.0, 1.0, 0.84]
	for i in cuts.size() - 1:
		shell.quad(m, at.call(x0, cuts[i], off), at.call(x1, cuts[i], off), at.call(x1, cuts[i + 1], off), at.call(x0, cuts[i + 1], off), light[i], light[i + 1])


## The board along the foot of a wall.
func _board(at: Callable, x0: float, x1: float, m: Dictionary, d: Vector2, sign_: float) -> void:
	if not Build.seen or x1 - x0 < 0.05:
		return
	if m.use in ["bath", "utility", "kitchen"]:
		return
	var a: Vector3 = at.call(x0, 0.0, sign_ * (HALF + 0.008))
	var b: Vector3 = at.call(x1, 0.0, sign_ * (HALF + 0.008))
	shell.box((a + b) / 2, Vector3(absf(b.x - a.x) + 0.016, 0.1, absf(b.z - a.z) + 0.016), look.trim, "b")


func _frame(at: Callable, h: Dictionary, far: float, d: Vector2, m: Dictionary) -> void:
	var a: float = h.x - h.wide / 2
	var b: float = h.x + h.wide / 2
	var top: float = h.sill + h.high
	var along := Vector3(0, 0, 1) if d.x else Vector3(1, 0, 0)
	var over := Vector3(absf(d.x), 0, absf(d.y))
	if h.sill > 0.0:  # what a window has: glass that stops things, bars, a board to stand things on
		var c: Vector3 = at.call(h.x, h.sill, (far - HALF) / 2)
		solid(c, along * h.wide + over * 0.08 + UP * h.high, m.floor, 0.0, true)
	if not Build.seen:
		return
	var mid := (far - HALF) / 2
	var thick := far + HALF
	var t: Material = look.trim
	# lining
	for e in [a, b]:
		shell.box(at.call(e + (0.012 if e == a else -0.012), h.sill, mid), along * 0.024 + over * (thick + 0.03) + UP * h.high, t, "tb")
	shell.box(at.call(h.x, top - 0.024, mid), along * h.wide + over * (thick + 0.03) + UP * 0.024, t)
	for s in [-HALF - 0.012, far + 0.012]:
		for e in [a - 0.035, b + 0.035]:
			shell.box(at.call(e, maxf(h.sill - 0.07, 0.0), s), along * 0.085 + over * 0.03 + UP * (h.high + (0.14 if h.sill > 0 else 0.07)), t, "")
		shell.box(at.call(h.x, top - 0.005, s), along * (h.wide + 0.16) + over * 0.034 + UP * 0.09, t, "")
	if h.sill > 0.0:
		shell.box(at.call(h.x, h.sill - 0.03, -HALF - 0.05), along * (h.wide + 0.22) + over * 0.2 + UP * 0.035, t)
		shell.box(at.call(h.x, h.sill - 0.05, far + 0.03), along * (h.wide + 0.16) + over * 0.14 + UP * 0.05, t)
		var g: float = far - 0.12 if far > 0.2 else 0.0
		var bar: Material = look.bars
		for e in [a + 0.03, b - 0.03]:
			shell.box(at.call(e, h.sill, g), along * 0.06 + over * 0.05 + UP * h.high, bar, "tb")
		shell.box(at.call(h.x, h.sill, g), along * h.wide + over * 0.05 + UP * 0.06, bar)
		shell.box(at.call(h.x, top - 0.06, g), along * h.wide + over * 0.05 + UP * 0.06, bar)
		var n := maxi(1, roundi(h.wide / 0.75)) if look.panes else 1
		for i in range(1, n):
			shell.box(at.call(lerpf(a, b, float(i) / n), h.sill, g), along * 0.045 + over * 0.045 + UP * h.high, bar, "tb")
		if look.panes and h.high > 1.0:
			shell.box(at.call(h.x, h.sill + h.high * 0.62, g), along * h.wide + over * 0.04 + UP * 0.04, bar)
		var p := [at.call(a, h.sill, g), at.call(b, h.sill, g), at.call(b, top, g), at.call(a, top, g)]
		shell.quad(Build.glass(), p[0], p[1], p[2], p[3])
		shell.quad(Build.glass(), p[1], p[0], p[3], p[2])
		if m.use in ["living", "bedroom", "kid", "nursery", "dining", "office"]:
			_curtains(at, h, along, over)


func _curtains(at: Callable, h: Dictionary, along: Vector3, over: Vector3) -> void:
	var m: Material = look.curtain
	var top: float = minf(h.sill + h.high + 0.18, ROOF - 0.06)
	var low = 0.04 if h.sill < 0.8 or (int(h.x * 10) % 2 == 0) else h.sill - 0.15
	var rail: float = h.wide / 2 + 0.42
	shell.tube(at.call(h.x - rail, top, -HALF - 0.1), at.call(h.x + rail, top, -HALF - 0.1), 0.014, Build.metal(Color("8a8078")))
	for s in [-1.0, 1.0]:
		var n := 14
		var wide_ := 0.42
		var last := Vector3.INF
		var lastd := Vector3.INF
		for i in n + 1:
			var x: float = h.x + s * (rail - 0.02 - wide_ * i / n)
			var fold := 0.035 * sin(i * 2.1)
			var p: Vector3 = at.call(x, low, -HALF - 0.1 - fold * 1.3)
			var q: Vector3 = at.call(x, top, -HALF - 0.1 - fold * 0.6)
			if last != Vector3.INF:
				var dark := 0.82 + 0.18 * cos(i * 2.1)
				shell.quad(m, last, p, q, lastd, dark, dark)
				shell.quad(m, p, last, lastd, q, dark, dark)
			last = p
			lastd = q


func _stairs() -> void:
	var q: Rect2 = stair.rect
	var u := Vector3(stair.up.x, 0, stair.up.y)
	var long: float = absf(q.size.x * u.x) + absf(q.size.y * u.z)
	var w: float = absf(q.size.x * u.z) + absf(q.size.y * u.x)
	var c := Vector3(q.get_center().x, 0, q.get_center().y)
	var side := u.cross(UP)
	var foot := c - u * long / 2
	var n := 15
	var rise := HIGH / n
	var run := long / n
	var hw := w / 2
	for i in n:
		var a := foot + u * run * i + UP * rise * i
		var b := a + u * run
		shell.quad(look.trim, a + side * -hw, a + side * hw, a + side * hw + UP * rise, a - side * hw + UP * rise, 0.85, 1.0)
		shell.quad(look.steps, a - side * hw + UP * (rise + 0.0) - u * 0.02, a + side * hw + UP * rise - u * 0.02, b + side * hw + UP * rise, b - side * hw + UP * rise, 1.0, 0.8)
		for s in [-1.0, 1.0]:
			var p0: Vector3 = a + side * hw * s
			var p1: Vector3 = b + side * hw * s
			var g := Vector3(p0.x, 0, p0.z)
			var k := Vector3(p1.x, 0, p1.z)
			if s > 0:
				shell.quad(look.trim, g, k, p1 + UP * rise, p0 + UP * rise)
			else:
				shell.quad(look.trim, k, g, p0 + UP * rise, p1 + UP * rise)
	var e := foot + u * long
	shell.quad(look.trim, e + side * hw, e - side * hw, e - side * hw + UP * (HIGH - 0.3), e + side * hw + UP * (HIGH - 0.3))
	var ramp := CollisionShape3D.new()
	var f := ConvexPolygonShape3D.new()
	var s0 := side * hw
	f.points = PackedVector3Array([foot - s0, foot + s0, foot + u * long - s0, foot + u * long + s0, foot + u * long - s0 + UP * HIGH, foot + u * long + s0 + UP * HIGH])
	ramp.shape = f
	body[0].add_child(ramp)
	stair.foot = foot
	stair.head = foot + u * long + UP * HIGH
	stair.way = u
	stair.long = long
	stair.half = hw
	# a rail beside the steps, and one around the hole above
	var free := -Vector3(stair.lean.x, 0, stair.lean.y)
	var r0 := foot + free * (hw - 0.03)
	_rail(r0 + u * 0.15, r0 + u * (long - 0.05) + UP * HIGH, true)
	var y := UP * HIGH
	var h0 := foot + free * (hw + 0.05) + y
	_rail(h0 - u * 0.05, h0 + u * long, false)
	_rail(foot - u * 0.05 + free * (hw + 0.05) + y, foot - u * 0.05 - free * hw + y, false)


func _rail(a: Vector3, b: Vector3, slope: bool) -> void:
	var d := b - a
	var flat := Vector3(d.x, 0, d.z)
	var long := flat.length()
	var c := CollisionShape3D.new()
	var f := ConvexPolygonShape3D.new()
	var s := Vector3(-d.z, 0, d.x) / long * 0.03
	f.points = PackedVector3Array([a - s, a + s, b - s, b + s, a - s + UP * 0.95, a + s + UP * 0.95, b - s + UP * 0.95, b + s + UP * 0.95])
	c.shape = f
	body[0 if slope else mini(1, floors)].add_child(c)
	if not Build.seen:
		return
	var n := maxi(1, roundi(long / 0.13))
	for i in n + 1:
		var p := a + d * i / n
		var post := i == 0 or i == n
		shell.box(p, Vector3(0.07, 0.98, 0.07) if post else Vector3(0.024, 0.9, 0.024), look.rail if post else look.trim, "b" if post else "tb")
	var way := d.normalized()
	var up := way.cross(Vector3(-d.z, 0, d.x) / long).normalized()
	if up.y < 0:
		up = -up
	var x := Vector3(-d.z, 0, d.x) / long * 0.032
	var y := up * 0.022
	var p := a + UP * 0.92
	var q := b + UP * 0.92
	var k := [p - x - y, p + x - y, p + x + y, p - x + y, q - x - y, q + x - y, q + x + y, q - x + y]
	shell.quad(look.rail, k[3], k[2], k[6], k[7])
	shell.quad(look.rail, k[1], k[0], k[4], k[5])
	shell.quad(look.rail, k[2], k[1], k[5], k[6])
	shell.quad(look.rail, k[0], k[3], k[7], k[4])


func _outside() -> void:
	if not Build.seen:
		return
	# the lawn, stones behind the house, a path to the street
	var y := -0.02
	shell.quad(look.lawn, Vector3(-28, y, deep + 28), Vector3(wide + 28, y, deep + 28), Vector3(wide + 28, y, -28), Vector3(-28, y, -28))
	# the roof
	var top := floors * HIGH
	var a := Vector3(-0.6, top, -0.6)
	var b := Vector3(wide + 0.6, top, deep + 0.6)
	var c := Vector3((a.x + b.x) / 2, top + 2.2, (a.z + b.z) / 2)
	shell.quad(look.trim, a, Vector3(b.x, top, a.z), b, Vector3(a.x, top, b.z))
	if wide > deep:
		shell.quad(look.roof, Vector3(a.x, top, b.z), b, Vector3(b.x, c.y, c.z), Vector3(a.x, c.y, c.z))
		shell.quad(look.roof, Vector3(b.x, top, a.z), a, Vector3(a.x, c.y, c.z), Vector3(b.x, c.y, c.z))
		shell.quad(look.outside, a, Vector3(a.x, top, b.z), Vector3(a.x, c.y, c.z), Vector3(a.x, c.y, c.z))
		shell.quad(look.outside, b, Vector3(b.x, top, a.z), Vector3(b.x, c.y, c.z), Vector3(b.x, c.y, c.z))
	else:
		shell.quad(look.roof, b, Vector3(b.x, top, a.z), Vector3(c.x, c.y, a.z), Vector3(c.x, c.y, b.z))
		shell.quad(look.roof, a, Vector3(a.x, top, b.z), Vector3(c.x, c.y, b.z), Vector3(c.x, c.y, a.z))
		shell.quad(look.outside, Vector3(b.x, top, a.z), a, Vector3(c.x, c.y, a.z), Vector3(c.x, c.y, a.z))
		shell.quad(look.outside, Vector3(a.x, top, b.z), b, Vector3(c.x, c.y, b.z), Vector3(c.x, c.y, b.z))
