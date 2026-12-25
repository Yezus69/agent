extends RefCounted
## BUILDS THE HOUSE from a plan (plan.gd): walls with skirting, panels, paper and mouldings, floors, ceilings, stairs, railings, windows, the shaft of the lift.
## What one can bump into is the same with and without pictures; everything seen goes through heaps, which do nothing when nobody looks.

const Plan := preload("plan.gd")
const Heap := preload("heap.gd")
const Mats := preload("mats.gd")
const HALF := Plan.THICK / 2

# paper: ground colours to choose from; pattern 1 damask 2 stripes 3 flowers 4 paint. low: what the lower part of the wall is
const STYLES := {
	"rich": {"wall": "paper", "tones": ["4c6b58", "7a3f38", "8a6f42", "46607a", "6d4a63", "8c8466"], "kinds": [1, 1, 2, 3], "low": "panel", "floor": ["f_parquet", "f_warm", "f_planks"], "ceil": "c9c2b2"},
	"bed": {"wall": "paper", "tones": ["8c7f98", "8aa090", "a58c78", "7f94a8", "a89a80", "96707a"], "kinds": [3, 2, 1, 3], "low": "panel", "floor": ["f_planks", "f_brown", "f_warm"], "ceil": "cdc7ba"},
	"wet": {"wall": "paper", "tones": ["9aa89c", "a3a6a0", "8ea0a8"], "kinds": [4], "low": "tile", "floor": ["f_flower", "f_black", "f_tiles"], "ceil": "c4c4bc"},
	"plain": {"wall": "paper", "tones": ["a39a84", "8f9684", "9a8878"], "kinds": [4, 2], "low": "skirt", "floor": ["f_brown", "f_planks"], "ceil": "bdb6a6"},
	"cellar": {"wall": "brick", "tones": ["b0a59c", "9c9a98"], "kinds": [0], "low": "", "floor": ["f_stone", "f_slab"], "ceil": "8a8580"},
	"vault": {"wall": "stone", "tones": ["b8b2a4", "a8a8a4"], "kinds": [0], "low": "", "floor": ["f_stone", "f_slab"], "ceil": "8a8580"},
	"roof": {"wall": "boards", "tones": ["b0a090", "a49888"], "kinds": [0], "low": "", "floor": ["f_brown"], "ceil": "a89a88"},
	"shaft": {"wall": "rough", "tones": ["8c867a"], "kinds": [0], "low": "", "floor": ["f_brown"], "ceil": "777777"},
}
const STYLE_OF := {"bedroom": "bed", "nursery": "bed", "bathroom": "wet", "kitchen": "wet", "pantry": "plain", "cloaks": "plain", "linen": "plain", "servants": "plain", "sewing": "plain", "fuses": "cellar", "boiler": "cellar", "wine": "vault", "workshop": "cellar", "cold": "vault",
	"attic": "roof", "master": "rich", "closet": "shaft", "lift": "shaft", "well": "plain"}

var p: Plan
var game: Node3D
var q := RandomNumberGenerator.new()  # luck for looks only
var solids := []  # the body of the house, for every floor
var windows := []  # {l, at (middle of the pane), out (way to the open), w, h, room}
var ladder := Vector3.ZERO  # foot of the ladder in the hidden shaft (cellar)
var hole := Rect2()  # the hole in its floors
var heaps := []
var _shapes := {}
var _posts := []


func _init(plan: Plan, to: Node3D, luck: int) -> void:
	p = plan
	game = to
	q.seed = luck


func raise() -> void:
	var b := StaticBody3D.new()  # one body: who stands on the seam of two is pushed by either first, and two runs of one game drift apart
	b.collision_layer = 1
	b.collision_mask = 0
	b.name = "House"
	for l in 5:
		solids.append(b)
		heaps.append(Heap.new())
	var corridor_tone: String = STYLES.rich.tones[q.randi() % 6]
	for m in p.rooms:
		var s: Dictionary = STYLES[STYLE_OF.get(m.use, "rich")]
		if m.l == Plan.CELLAR and m.kind in ["corridor", "well"]:
			s = STYLES.cellar
		if m.kind == "landing":
			s = STYLES.roof
		var tone := Color(s.tones[q.randi() % s.tones.size()])
		var kind: int = s.kinds[q.randi() % s.kinds.size()]
		if m.kind in ["hall", "corridor"] and m.l != Plan.CELLAR:  # one paper through all of the great rooms
			tone = Color(corridor_tone)
			kind = 1
		var floor_: String = s.floor[q.randi() % s.floor.size()]
		if m.kind == "hall":
			floor_ = "f_checker" if q.randf() < 0.7 else "f_stone"
		m.style = s
		m.tone = tone.lerp(Color(0.5, 0.47, 0.42), 0.12) * q.randf_range(0.9, 1.12)
		m.tone.a = kind / 4.0
		m.floor_ = floor_
		if m.kind == "well":
			m.paint = Color(["989080", "8c907e", "988878", "888e8e"][q.randi() % 4])
		m.wood = Color(0.86, 0.95, 0.98).lerp(Color(0.62, 0.7, 0.74), q.randf()) if s.low == "panel" else Color(0.72, 0.74, 0.7)
	for l in 5:
		_floors(l)
		_walls(l)
	_well()
	_great_stairs()
	_shaft()
	_roof()
	game.add_child(b)
	for l in 5:
		if not Heap.blind:
			var n: MeshInstance3D = heaps[l].node(Mats.of)
			n.name = "Shell%d" % l
			n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_DOUBLE_SIDED
			game.add_child(n)
	if _posts and not Heap.blind:
		var h := Heap.new()
		h.turned("panel", Vector3.ZERO, [[0.0, 0.0], [0.028, 0.0], [0.028, 0.1], [0.018, 0.14], [0.034, 0.3], [0.03, 0.4], [0.016, 0.58], [0.022, 0.68], [0.027, 0.72], [0.027, 0.86]], 8, Color(0.85, 0.75, 0.65))
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.mesh = h.mesh(Mats.of)
		mm.instance_count = _posts.size()
		for i in _posts.size():
			mm.set_instance_transform(i, Transform3D(Basis.IDENTITY, _posts[i]))
		var n := MultiMeshInstance3D.new()
		n.multimesh = mm
		game.add_child(n)


## Something hard: a box in the body of a floor.
func hard_box(l: int, middle: Vector3, size: Vector3, turn := Basis.IDENTITY) -> void:
	var c := CollisionShape3D.new()
	var key := size.snapped(Vector3.ONE * 0.001)
	if not _shapes.has(key):
		var b := BoxShape3D.new()
		b.size = size
		_shapes[key] = b
	c.shape = _shapes[key]
	c.transform = Transform3D(turn, middle)
	solids[l].add_child(c)


# ---- floors and ceilings ----------------------------------------------------------------------------------------------
func _pieces(m: Dictionary, l: int) -> Array:  # the floor of a room on a floor of the house, without its holes, as Rect2
	if m.kind == "well":
		return [Rect2(m.rects[0]) if l == 0 else Rect2(m.rects[0].position.x, p.north - 1.25, 3, 1.25)]
	if m.kind == "lift":
		return [Rect2(m.rects[0])] if l == 0 else []
	if m.kind == "closet":
		var z: Rect2 = Rect2(m.rects[0])
		if hole.size.x == 0:
			var side: float = z.position.x + 0.17 if p.at(1, m.rects[0].position.x - 1, 1) == p.well.id else z.end.x - 0.97
			hole = Rect2(side, 0.16, 0.8, 0.9)
			ladder = Vector3(hole.get_center().x, Plan.level(0), hole.position.y + 0.08)
		if l == 0:
			return [z]
		var out := [Rect2(z.position.x, hole.end.y, z.size.x, z.end.y - hole.end.y)]
		if hole.position.x - z.position.x > 0.3:
			out.append(Rect2(z.position.x, 0, hole.position.x - z.position.x, hole.end.y))
		if z.end.x - hole.end.x > 0.3:
			out.append(Rect2(hole.end.x, 0, z.end.x - hole.end.x, hole.end.y))
		return out
	return m.rects.map(func(x): return Rect2(x))


func _floors(l: int) -> void:
	var y := Plan.level(l)
	var h: Heap = heaps[l]
	for m in p.rooms:
		if m.l > l or m.l + m.lv <= l or m.kind == "hall" and l != m.l:
			continue
		for z in _pieces(m, l):
			var c: Vector2 = z.get_center()
			hard_box(l, Vector3(c.x, y - 0.16, c.y), Vector3(z.size.x, 0.32, z.size.y))
			h.quad(m.floor_, Vector3(z.position.x, y, z.end.y), Vector3(z.end.x, y, z.end.y), Vector3(z.end.x, y, z.position.y), Vector3(z.position.x, y, z.position.y), Vector3.UP, Color(0.92, 0.9, 0.88))
			if l > 0:  # what is seen of it from below, where nothing else is
				h.box("plaster", Vector3(c.x, y - 0.16, c.y), Vector3(z.size.x, 0.318, z.size.y), Color(0.55, 0.52, 0.47), "u")
		# the ceiling
		if m.kind in ["well", "lift", "closet"] and l < m.l + m.lv - 1 or m.kind == "hall":
			continue
		if l == Plan.ATTIC and m.kind != "well" and m.kind != "lift":
			_slopes(m, y, h)
			continue
		for x in m.rects:
			_ceiling(m, Rect2(x), y + Plan.UP, h)
	if l == Plan.FIRST:
		_ceiling(p.hall, Rect2(p.hall.rects[0]), y + Plan.UP, h)
		var z := Rect2(p.hall.rects[0])
		hard_box(l, Vector3(z.get_center().x, y + Plan.UP + 0.16, z.get_center().y), Vector3(z.size.x, 0.3, z.size.y))


func _roof() -> void:
	if Heap.blind:
		return
	var h: Heap = heaps[Plan.ATTIC]
	var y := Plan.level(Plan.ATTIC)
	var x0 := (0.0 if not (p.wing and p.flipped) else 7.0) - 0.5
	var x1 := x0 + p.long + 1.0
	var mid := p.deep / 2.0
	var top := y + 3.4 + p.deep * 0.24
	var col := Color(0.32, 0.33, 0.38)
	for s in [[-0.5, 1.0], [p.deep + 0.5, -1.0]]:
		var a := Vector3(x0, y + 1.0, s[0])
		var b := Vector3(x1, y + 1.0, s[0])
		var c := Vector3(x1, y + 3.15, s[0] + 1.7 * s[1])
		var d := Vector3(x0, y + 3.15, s[0] + 1.7 * s[1])
		h.quad("f_slab", a, b, c, d, Vector3(0, 1, -s[1]), col)
		h.quad("f_slab", d, c, Vector3(x1, top, mid), Vector3(x0, top, mid), Vector3(0, 1, -0.3 * s[1]), col)
		h.quad("boards", a, b, Vector3(x1, y - 0.05, s[0] + 0.62 * s[1]), Vector3(x0, y - 0.05, s[0] + 0.62 * s[1]), Vector3(0, -1, -s[1]), col)
	for x in [[x0, -1.0], [x1, 1.0]]:
		for e in [-1.0, 1.0]:
			var z0 = mid + e * (mid + 0.5)
			h.quad("brick", Vector3(x[0], y - 0.3, mid), Vector3(x[0], y - 0.3, z0), Vector3(x[0], y + 1.0, z0), Vector3(x[0], y + 1.0, mid), Vector3(x[1], 0, 0), Color(0.55, 0.52, 0.5))
			h.quad("brick", Vector3(x[0], y + 1.0, mid), Vector3(x[0], y + 1.0, z0), Vector3(x[0], y + 3.15, z0 - 1.7 * e), Vector3(x[0], y + 3.15, mid), Vector3(x[1], 0, 0), Color(0.55, 0.52, 0.5))
			h.quad("brick", Vector3(x[0], y + 3.15, mid), Vector3(x[0], y + 3.15, z0 - 1.7 * e), Vector3(x[0], top, mid), Vector3(x[0], top, mid), Vector3(x[1], 0, 0), Color(0.55, 0.52, 0.5))
	if p.wing:
		var a := 0.0 if p.flipped else float(p.long)
		var z1 := 0.0
		for m in p.rooms:
			if m.l == Plan.FIRST:
				for q_ in m.rects:
					if q_.position.x >= a - 0.1 and q_.end.x <= a + 7.1:
						z1 = maxf(z1, q_.end.y)
		var yy := Plan.level(Plan.SECOND)
		h.box("f_slab", Vector3(a + 3.5, yy + 0.1, (p.north - 2 + z1) / 2), Vector3(7.8, 0.24, z1 - p.north + 2.8), col)


func _ceiling(m: Dictionary, z: Rect2, y: float, h: Heap) -> void:
	var stuff := "brick" if m.style.wall in ["brick", "stone"] else "plaster"
	h.quad(stuff, Vector3(z.position.x, y, z.position.y), Vector3(z.end.x, y, z.position.y), Vector3(z.end.x, y, z.end.y), Vector3(z.position.x, y, z.end.y), Vector3.DOWN, Color(m.style.ceil))
	if m.style.wall in ["brick", "stone"] and m.kind != "lift":  # beams in the cellar
		var n := maxi(1, int(z.size.x / 2.2))
		for i in n:
			h.box("boards", Vector3(z.position.x + z.size.x * (i + 0.5) / n, y - 0.09, z.get_center().y), Vector3(0.2, 0.18, z.size.y), Color(0.6, 0.5, 0.42), "u")
	elif m.style.low == "panel" and z.size.x > 4.0 and z.size.y > 4.0:  # a moulding round the middle
		var i := z.grow(-1.0)
		for e in [[Vector3(i.get_center().x, y - 0.012, i.position.y), Vector3(i.size.x + 0.08, 0.03, 0.08)], [Vector3(i.get_center().x, y - 0.012, i.end.y), Vector3(i.size.x + 0.08, 0.03, 0.08)], [Vector3(i.position.x, y - 0.012, i.get_center().y), Vector3(0.08, 0.03, i.size.y)], [Vector3(i.end.x, y - 0.012, i.get_center().y), Vector3(0.08, 0.03, i.size.y)]]:
			h.box("plaster", e[0], e[1], Color(m.style.ceil).lightened(0.1), "u")


## Under the roof: flat in the middle, sloping to the low walls in the north and the south, with rafters.
func _slopes(m: Dictionary, y: float, h: Heap) -> void:
	var z: Rect2 = Rect2(m.rects[0])
	var top := 2.72
	var col := Color(m.style.ceil) if m.use != "master" else Color("b8ae9c")
	var stuff := "boards" if m.use != "master" else "plaster"
	var run := 1.5
	var low := 1.55
	var from := z.position.y
	var to := z.end.y
	if from < p.north - 1.0:  # the north eave
		h.quad(stuff, Vector3(z.position.x, y + low, from + HALF), Vector3(z.end.x, y + low, from + HALF), Vector3(z.end.x, y + top, from + run), Vector3(z.position.x, y + top, from + run), Vector3(0, -1.2, 1.0), col)
		from += run
	if z.end.y > p.deep - 1.5:
		h.quad(stuff, Vector3(z.position.x, y + low, to - HALF), Vector3(z.end.x, y + low, to - HALF), Vector3(z.end.x, y + top, to - run), Vector3(z.position.x, y + top, to - run), Vector3(0, -1.2, -1.0), col)
		to -= run
	h.quad(stuff, Vector3(z.position.x, y + top, from), Vector3(z.end.x, y + top, from), Vector3(z.end.x, y + top, to), Vector3(z.position.x, y + top, to), Vector3.DOWN, col)
	var n := maxi(2, roundi(z.size.x / 1.5))
	for i in n + 1:
		var x := clampf(lerpf(z.position.x, z.end.x, float(i) / n), z.position.x + 0.2, z.end.x - 0.2)
		h.box("boards", Vector3(x, y + top - 0.07, (from + to) / 2), Vector3(0.13, 0.14, to - from), Color(0.62, 0.5, 0.4), "u")
		for e in [[z.position.y, from, 1.0], [z.end.y, to, -1.0]]:
			if absf(e[0] - e[1]) < 0.5:
				continue
			var a := Vector3(x, y + low - 0.04, e[0] + HALF * e[2])
			var b := Vector3(x, y + top - 0.04, e[1])
			var was := h.t
			h.t = Transform3D(Basis.looking_at(b - a, Vector3.UP), (a + b) / 2)
			h.box("boards", Vector3.ZERO, Vector3(0.13, 0.13, a.distance_to(b)), Color(0.62, 0.5, 0.4))
			h.t = was
	hard_box(Plan.ATTIC, Vector3(z.get_center().x, y + top + 0.1, z.get_center().y), Vector3(z.size.x, 0.2, z.size.y))


# ---- walls ----------------------------------------------------------------------------------------------------------------
func _walls(l: int) -> void:
	for ax in 2:
		for k in (p.gd if ax == 0 else p.gw) + 1:
			var n: int = p.gw if ax == 0 else p.gd
			var i := 0
			while i < n:
				var one := p.at(l, i, k - 1) if ax == 0 else p.at(l, k - 1, i)
				var two := p.at(l, i, k) if ax == 0 else p.at(l, k, i)
				var j := i + 1
				while j < n and (p.at(l, j, k - 1) if ax == 0 else p.at(l, k - 1, j)) == one and (p.at(l, j, k) if ax == 0 else p.at(l, k, j)) == two:
					j += 1
				if one != two:
					_run(l, ax, k, i, j, one, two)
				i = j


## One straight piece of wall between two rooms (one: north or west of it, two: south or east).
func _run(l: int, ax: int, k: int, t0: int, t1: int, one: int, two: int) -> void:
	var y := Plan.level(l)
	if l == Plan.FIRST and [one, two].has(p.hall.id) and [one, two].has(p.corridors[l].id):
		_rail_run(ax, k, t0, t1, y)
		return
	var holes := []
	for d in p.doors:
		if d.l != l or d.ax != ax or absf((d.z if ax == 0 else d.x) - k) > 0.01:
			continue
		var t: float = d.x if ax == 0 else d.z
		if t > t0 and t < t1:
			holes.append({"t": t, "w": d.w, "low": 0.0, "top": d.h, "kind": d.kind, "door": d})
	var out := one < 0 or two < 0
	var room: Dictionary = p.rooms[one if one >= 0 else two]
	if out and room.kind not in ["well", "lift", "closet"] and l > 0:
		_window_holes(l, ax, k, t0, t1, room, holes, Vector3(0, 0, 1 if one >= 0 else -1) if ax == 0 else Vector3(1 if one >= 0 else -1, 0, 0))
	holes.sort_custom(func(a, b): return a.t < b.t)
	# hard
	var from := t0 - HALF
	var tall := Plan.H
	for q_ in holes + [{"t": t1 + HALF, "w": 0.0, "low": 0.0, "top": 0.0, "kind": "end"}]:
		var to: float = q_.t - q_.w / 2
		if to > from + 0.02:
			_hard(l, ax, k, from, to, y, y + tall)
		if q_.kind != "end":
			_hard(l, ax, k, q_.t - q_.w / 2, q_.t + q_.w / 2, y + q_.top, y + tall)
			if q_.kind == "window":
				_hard(l, ax, k, q_.t - q_.w / 2, q_.t + q_.w / 2, y, y + q_.top, 0.06)
				_hard(l, ax, k, q_.t - q_.w / 2, q_.t + q_.w / 2, y, y + q_.low)
		from = q_.t + q_.w / 2
	if Heap.blind:
		return
	# seen
	for side in [[one, -1.0], [two, 1.0]]:
		var n := Vector3(0, 0, side[1]) if ax == 0 else Vector3(side[1], 0, 0)
		var x := Vector3.UP.cross(n)
		var way: float = x.x if ax == 0 else x.z
		var start := t0 - HALF if way > 0 else t1 + HALF
		var o := Vector3(start, y, k) if ax == 0 else Vector3(k, y, start)
		var here := []
		for q_ in holes:
			var c: Dictionary = q_.duplicate()
			c.x = (q_.t - start) * way
			here.append(c)
		here.sort_custom(func(a, b): return a.x < b.x)
		var h: Heap = heaps[l]
		h.t = Transform3D(Basis(x, Vector3.UP, n), o)
		_side(h, t1 - t0 + Plan.THICK, here, p.rooms[side[0]] if side[0] >= 0 else {}, l)
		h.t = Transform3D.IDENTITY
	for q_ in holes:
		_reveal(heaps[l], l, ax, k, q_, room)


func _hard(l: int, ax: int, k: int, from: float, to: float, y0: float, y1: float, thick := Plan.THICK) -> void:
	if to - from < 0.02 or y1 - y0 < 0.02:
		return
	var c := Vector3((from + to) / 2, (y0 + y1) / 2, k)
	var s := Vector3(to - from, y1 - y0, thick)
	if ax == 1:
		c = Vector3(k, c.y, c.x)
		s = Vector3(thick, s.y, s.x)
	hard_box(l, c, s)


func _window_holes(l: int, ax: int, k: int, t0: int, t1: int, room: Dictionary, holes: Array, out: Vector3) -> void:
	var n := t1 - t0
	if n < 3:
		return
	var w := 1.15
	var low := 0.62
	var top := 2.5
	if l == Plan.ATTIC:
		if room.use == "master" and n >= 5 and ax == 0:
			w = 2.0
			low = 0.5
			top = 1.5
		else:
			w = 0.8
			low = 0.75
			top = 1.45
	elif room.use in ["bathroom", "pantry", "cloaks", "linen"]:
		w = 0.8
		low = 1.1
	var many := maxi(1, int((n - 0.6) / (2.5 if w > 1.0 else 3.4)))
	if l == Plan.ATTIC:
		many = 1
	if room.kind == "hall" and ax == 0:
		many = 3 if l == Plan.FIRST else 4
		w = 1.3
	for i in many:
		var t: float = t0 + n * (i + 0.5) / many
		if room.kind == "hall" and ax == 0 and l == Plan.GROUND:
			t = p.front.x + [2.3, -2.3, 4.4, -4.4][i]
			if t - t0 < 1.0 or t1 - t < 1.0:
				continue
		if room.kind == "hall" and ax == 1 and absf(k - p.stair.get_center().x) < 1.5 and t < p.stair.end.y + 0.8:
			continue
		if holes.any(func(h): return absf(h.t - t) < (h.w + w) / 2 + 0.35):
			continue
		holes.append({"t": t, "w": w, "low": low, "top": top, "kind": "window"})
		var at := Vector3(t, Plan.level(l) + (low + top) / 2, k) if ax == 0 else Vector3(k, Plan.level(l) + (low + top) / 2, t)
		var o := {"l": l, "at": at, "out": out, "w": w, "h": top - low, "low": low, "room": room.id, "ax": ax}
		windows.append(o)
		room.wins.append(o)


## The face of a wall toward one room, in its own frame: x along, y up, z into the room; the middle of the wall is z = 0.
func _side(h: Heap, long: float, holes: Array, m: Dictionary, l: int) -> void:
	if m.is_empty():
		var x0 := 0.0
		for q_ in holes + [{"x": long, "w": 0.0}]:
			_plain(h, "brick", x0, q_.x - q_.w / 2, -0.35, Plan.H, HALF, Color(0.55, 0.52, 0.5))
			if q_.w > 0:
				_plain(h, "brick", q_.x - q_.w / 2, q_.x + q_.w / 2, q_.top, Plan.H, HALF, Color(0.55, 0.52, 0.5))
				if q_.low > 0:
					_plain(h, "brick", q_.x - q_.w / 2, q_.x + q_.w / 2, -0.35, q_.low, HALF, Color(0.55, 0.52, 0.5))
			x0 = q_.x + q_.w / 2
		return
	var x := 0.0
	var top := Plan.H if m.kind in ["well", "closet", "lift"] and l < m.l + m.lv - 1 else Plan.UP  # shafts have no ceilings on the way
	for q_ in holes + [{"x": long, "w": 0.0, "low": 0.0, "top": 0.0}]:
		_band(h, m, x, q_.x - q_.w / 2, 0.0, top, l)
		if q_.w > 0:
			_band(h, m, q_.x - q_.w / 2, q_.x + q_.w / 2, q_.top, top, l)
			if q_.low > 0:
				_band(h, m, q_.x - q_.w / 2, q_.x + q_.w / 2, 0.0, q_.low, l)
			_casing(h, m, q_, l)
		x = q_.x + q_.w / 2
	if m.kind == "hall" and l == Plan.FIRST:  # the band of the floor between the storeys
		_plain(h, "plaster", 0.0, long, -0.32, 0.0, HALF + 0.02, Color(m.style.ceil))


func _plain(h: Heap, stuff: String, x0: float, x1: float, y0: float, y1: float, z: float, col: Color) -> void:
	if x1 > x0 + 0.001 and y1 > y0 + 0.001:
		h.quad(stuff, Vector3(x0, y0, z), Vector3(x1, y0, z), Vector3(x1, y1, z), Vector3(x0, y1, z), Vector3.BACK, col)


## What a stretch of wall is dressed with, from y0 to y1.
func _band(h: Heap, m: Dictionary, x0: float, x1: float, y0: float, y1: float, l: int) -> void:
	if x1 - x0 < 0.005 or y1 - y0 < 0.005:
		return
	var s: Dictionary = m.style
	if m.kind == "well" and l >= Plan.GROUND:  # the servants' stairs: flaking lime, brick only in the cellar
		_plain(h, "lime", x0, x1, y0, y1, HALF, m.paint)
		return
	if s.wall != "paper":
		_plain(h, s.wall, x0, x1, y0, y1, HALF, m.tone * Color(1, 1, 1, 0) + Color(0, 0, 0, 1))
		if y0 < 0.01 and s.wall == "boards":
			h.box("boards", Vector3((x0 + x1) / 2, 0.08, HALF + 0.015), Vector3(x1 - x0, 0.16, 0.03), Color(0.6, 0.52, 0.45), "nd")
		return
	var from := y0
	var upper := HALF
	if s.low == "panel":
		if y0 < 0.01:
			h.box("panel", Vector3((x0 + x1) / 2, 0.1, HALF + 0.02), Vector3(x1 - x0, 0.2, 0.045), m.wood * 0.9, "nd")
			var top := minf(y1, 0.94)
			var n := maxi(1, roundi((x1 - x0) / 0.72))
			var cells := []
			if x1 - x0 > 0.3 and top > 0.55:
				for i in n:
					var a := lerpf(x0, x1, float(i) / n) + 0.07
					var b := lerpf(x0, x1, (i + 1.0) / n) - 0.07
					if b - a > 0.12:
						cells.append([a, 0.29, b, top - 0.08])
			h.panels("panel", x0, 0.2, x1, top, HALF + 0.022, 1.0, cells, 0.016, m.wood)
			if y1 > 0.95:
				h.box("panel", Vector3((x0 + x1) / 2, 0.965, HALF + 0.03), Vector3(x1 - x0, 0.055, 0.065), m.wood * 0.95, "n")
			from = minf(y1, 0.99)
	elif s.low == "tile":
		if y0 < 0.01:
			var top := minf(y1, 1.45)
			_plain(h, "tile", x0, x1, 0.0, top, HALF + 0.012, Color(0.64, 0.66, 0.62))
			h.box("tile", Vector3((x0 + x1) / 2, 0.08, HALF + 0.02), Vector3(x1 - x0, 0.16, 0.03), Color(0.2, 0.24, 0.24), "nd")
			if y1 > 1.46:
				h.box("tile", Vector3((x0 + x1) / 2, 1.47, HALF + 0.016), Vector3(x1 - x0, 0.05, 0.036), Color(0.2, 0.28, 0.27), "n")
			from = top
	elif y0 < 0.01:
		h.box("panel", Vector3((x0 + x1) / 2, 0.08, HALF + 0.014), Vector3(x1 - x0, 0.16, 0.03), m.wood, "nd")
		from = minf(0.16, y1)
	if y1 > from:
		_plain(h, "paper", x0, x1, from, y1, upper, m.tone)
	if y1 > Plan.UP - 0.01 and not (m.kind == "hall" and l == Plan.GROUND):
		var c := Color(s.ceil)
		h.box("plaster", Vector3((x0 + x1) / 2, Plan.UP - 0.03, HALF + 0.055), Vector3(x1 - x0, 0.06, 0.11), c, "un")
		h.box("plaster", Vector3((x0 + x1) / 2, Plan.UP - 0.09, HALF + 0.025), Vector3(x1 - x0, 0.06, 0.05), c * 0.94, "un")


## The wooden frame round a door or window, on the face of the wall.
func _casing(h: Heap, m: Dictionary, o: Dictionary, _l: int) -> void:
	var wood: Color = m.wood
	var stuff := "panel"
	var wide := 0.11
	if m.style.wall != "paper":
		stuff = "boards"
		wood = Color(0.6, 0.52, 0.45)
	if o.kind == "lift":
		return
	var z := HALF + 0.028
	var w: float = o.w
	var low: float = o.low
	var top: float = o.top
	for s in [-1.0, 1.0]:
		h.block("oak" if stuff == "panel" else stuff, Vector3(o.x + s * (w / 2 + wide / 2 - 0.01), (low + top) / 2 + 0.03, z), Vector3(wide, top - low + 0.06, 0.06), 0.012, wood * Color(0.95, 0.7, 0.85) if stuff == "panel" else wood)
	h.block(stuff, Vector3(o.x, top + 0.07, z + 0.006), Vector3(w + 2 * wide + 0.02, 0.14, 0.07), 0.012, wood)
	if m.style.low == "panel":
		h.block(stuff, Vector3(o.x, top + 0.165, z + 0.03), Vector3(w + 2 * wide + 0.12, 0.05, 0.12), 0.012, wood)
	if o.kind == "window":
		h.block(stuff, Vector3(o.x, low - 0.02, z + 0.05), Vector3(w + 2 * wide + 0.08, 0.05, 0.16), 0.012, wood)


## The inside of an opening through the wall; the window itself, with curtains.
func _reveal(h: Heap, l: int, ax: int, k: int, o: Dictionary, room: Dictionary) -> void:
	var y := Plan.level(l)
	var a := Vector3(o.t, y, k) if ax == 0 else Vector3(k, y, o.t)
	var x := Vector3.RIGHT if ax == 0 else Vector3.BACK
	h.t = Transform3D(Basis(x, Vector3.UP, x.cross(Vector3.UP)), a)
	var wood := Color(0.72, 0.62, 0.52)
	var w: float = o.w / 2
	var stuff := "panel" if room.style.wall == "paper" else "boards"
	if o.kind == "lift":
		stuff = "iron"
	for s in [-1.0, 1.0]:
		h.quad(stuff, Vector3(s * w, o.low, HALF), Vector3(s * w, o.low, -HALF), Vector3(s * w, o.top, -HALF), Vector3(s * w, o.top, HALF), Vector3(-s, 0, 0), wood)
	h.quad(stuff, Vector3(-w, o.top, HALF), Vector3(w, o.top, HALF), Vector3(w, o.top, -HALF), Vector3(-w, o.top, -HALF), Vector3.DOWN, wood)
	if o.kind == "window":
		h.quad(stuff, Vector3(-w, o.low, HALF), Vector3(w, o.low, HALF), Vector3(w, o.low, -HALF), Vector3(-w, o.low, -HALF), Vector3.UP, wood)
		var tall: float = o.top - o.low
		for s in [-1.0, 1.0]:
			h.box("panel", Vector3(s * (w - 0.03), o.low + tall / 2, 0), Vector3(0.06, tall, 0.06), wood)
		for f in [0.0, 0.62, 1.0]:
			h.box("panel", Vector3(0, o.low + clampf(tall * f, 0.03, tall - 0.03), 0), Vector3(2 * w - 0.12, 0.06 if f != 0.62 else 0.045, 0.055), wood)
		var n := 2 if w < 0.8 else 4
		for i in range(1, n):
			h.box("panel", Vector3(lerpf(-w, w, float(i) / n), o.low + tall / 2, 0), Vector3(0.032, tall - 0.12, 0.045), wood)
		for f in [0.21, 0.41]:
			h.box("panel", Vector3(0, o.low + tall * f, 0), Vector3(2 * w - 0.12, 0.026, 0.04), wood)
		h.quad("glass", Vector3(-w, o.low, 0), Vector3(w, o.low, 0), Vector3(w, o.top, 0), Vector3(-w, o.top, 0), Vector3.BACK)
		var into: float = -1.0 if (p.at(l, floori(o.t), k) if ax == 0 else p.at(l, k, floori(o.t))) < 0 else 1.0
		var inner := into if ax == 0 else -into  # in this frame z is x cross up
		if x.cross(Vector3.UP).dot(Vector3(0, 0, into) if ax == 0 else Vector3(into, 0, 0)) < 0:
			inner = -1.0
		else:
			inner = 1.0
		if room.style.low == "panel" and l < Plan.ATTIC:
			_curtains(h, w, o.top, inner, room)
	h.t = Transform3D.IDENTITY


func _curtains(h: Heap, w: float, top: float, into: float, m: Dictionary) -> void:
	var col := Color(m.tone.r, m.tone.g, m.tone.b).darkened(0.35).lerp(Color(0.4, 0.12, 0.1), 0.35)
	var pale := col.get_luminance() * 1.15  # old cloth has lost its colour
	col = col.lerp(Color(pale, pale * 0.95, pale * 0.88), 0.4)
	var z := into * (HALF + 0.13)
	h.rod("brass", Vector3(-w - 0.32, top + 0.2, z), Vector3(w + 0.32, top + 0.2, z), 0.018)
	for s in [-1.0, 1.0]:
		h.ball("brass", Vector3(s * (w + 0.33), top + 0.2, z), 0.035)
		var n := 14
		var wide := q.randf_range(0.3, 0.52)
		var last := Vector3.ZERO
		var was := Vector3.ZERO
		for i in n + 1:
			var f := float(i) / n
			var x: float = s * (w + 0.26 - f * wide)
			var fold := sin(f * TAU * 3.5) * 0.045
			var up := Vector3(x, top + 0.19, z + fold * 0.7 * into)
			var dn := Vector3(x + s * 0.1 * f * (1.0 - f), 0.03, z + fold * 1.25 * into)
			if i > 0:
				var side := Vector3(-(up.z - last.z), 0, up.x - last.x) * signf((up.x - last.x) * into)
				h.quad("cloth", was, dn, up, last, side.normalized() + Vector3(0, 0, into * 0.2), col * (0.85 + 0.3 * absf(sin(f * TAU * 3.5))))
			last = up
			was = dn


# ---- stairs, railings, shafts -----------------------------------------------------------------------------------------
## Steps from a up to b (points in the middle of their front edges), wide metres wide, with a smooth ramp to walk on.
func _steps(l: int, a: Vector3, b: Vector3, wide: float, stuff: String, col: Color, under := true) -> void:
	var way := Vector3(b.x - a.x, 0, b.z - a.z)
	var run := way.length()
	way /= run
	var rise := b.y - a.y
	var n := maxi(3, roundi(rise / 0.175))
	var side := way.cross(Vector3.UP)
	var h: Heap = heaps[l]
	h.t = Transform3D(Basis(side, Vector3.UP, -way), a)  # x to the side, -z up the stairs
	for i in n:
		var y := rise * (i + 1) / n
		var z := -run * i / n
		var deep := run / n
		h.box(stuff, Vector3(0, y - 0.02, z - deep / 2 + 0.015), Vector3(wide, 0.04, deep + 0.03), col, "n")
		h.quad("panel", Vector3(-wide / 2, y - rise / n, z), Vector3(wide / 2, y - rise / n, z), Vector3(wide / 2, y - 0.04, z), Vector3(-wide / 2, y - 0.04, z), Vector3.BACK, col * 0.75)
		if under:
			for s in [-1.0, 1.0]:
				h.quad("panel", Vector3(s * wide / 2, y - rise / n - 0.28, z), Vector3(s * wide / 2, y - rise / n - 0.28 + rise / n, z - deep), Vector3(s * wide / 2, y - 0.04, z - deep), Vector3(s * wide / 2, y - 0.04, z), Vector3(s, 0, 0), col * 0.8)
	h.quad("panel" if under else "plaster", Vector3(-wide / 2, -0.28, 0), Vector3(wide / 2, -0.28, 0), Vector3(wide / 2, rise - 0.28, -run), Vector3(-wide / 2, rise - 0.28, -run), Vector3(0, -run, rise).normalized(), Color(0.6, 0.55, 0.48))
	h.t = Transform3D.IDENTITY
	var up := (b - a).normalized()
	var turn := Basis(side, up.cross(side) * -1.0 if up.cross(side).y < 0 else up.cross(side), -up)
	turn = Basis(side, side.cross(up) if side.cross(up).y > 0 else up.cross(side), -up).orthonormalized()
	var c := (a + b) / 2 - turn.y * 0.1
	hard_box(l, c, Vector3(wide, 0.2, a.distance_to(b)), turn)  # no lip at its ends


func _well() -> void:
	var w: Rect2i = p.well.rects[0]
	var x0 := w.position.x + HALF
	var x1 := w.end.x - HALF
	var wide := 1.28
	var strip := p.north - 1.25
	for l in 4:
		var y := Plan.level(l)
		var mid := y + Plan.H / 2
		var stuff := "f_brown" if l else "f_stone"
		var col := Color(0.8, 0.72, 0.64)
		_steps(l, Vector3(x0 + wide / 2, y, strip), Vector3(x0 + wide / 2, mid, 1.24), wide, stuff, col)
		_steps(l, Vector3(x1 - wide / 2, mid, 1.24), Vector3(x1 - wide / 2, y + Plan.H, strip), wide, stuff, col)
		hard_box(l, Vector3((x0 + x1) / 2, mid - 0.1, 0.68), Vector3(x1 - x0, 0.2, 1.14))
		heaps[l].box(stuff, Vector3((x0 + x1) / 2, mid - 0.12, 0.68), Vector3(x1 - x0, 0.24, 1.13), col)
		_rail(l, Vector3(x0 + wide + 0.03, y, strip), Vector3(x0 + wide + 0.03, mid, 1.24))
		_rail(l, Vector3(x1 - wide - 0.03, mid, 1.24), Vector3(x1 - wide - 0.03, y + Plan.H, strip))
	var y0 := Plan.level(0)  # nothing to walk under below the first flights
	hard_box(0, Vector3(x1 - wide / 2, y0 + 0.7, strip - 0.05), Vector3(wide + 0.1, 1.4, 0.1))
	hard_box(0, Vector3(x1 - wide / 2, y0 + 1.9, strip - 0.05), Vector3(wide + 0.1, 1.9, 0.1))
	heaps[0].box("boards", Vector3(x1 - wide / 2, y0 + 1.4, strip - 0.05), Vector3(wide + 0.12, 2.8, 0.1), Color(0.6, 0.52, 0.45))
	hard_box(0, Vector3(x0 + wide + 0.06, y0 + 0.7, (strip + 1.24) / 2), Vector3(0.08, 1.4, strip - 1.24))
	var y4 := Plan.level(4)
	_rail(4, Vector3(x0, y4, strip + 0.05), Vector3(x0 + wide + 0.05, y4, strip + 0.05))


## A railing with turned posts from a to b (on the floor or along steps), hard one metre high.
func _rail(l: int, a: Vector3, b: Vector3, ends := true) -> void:
	var long := a.distance_to(b)
	var way := (b - a) / long
	var flat := Vector3(way.x, 0, way.z).normalized()
	var turn := Basis(Vector3.UP.cross(-flat), Vector3.UP, -flat)
	var tilt := Basis(turn.x, (turn.x).cross(way) * (1.0 if turn.x.cross(way).y > 0 else -1.0), -way).orthonormalized()
	hard_box(l, (a + b) / 2 + Vector3(0, 0.5, 0), Vector3(0.07, 1.0, long), tilt)
	var h: Heap = heaps[l]
	h.t = Transform3D(tilt, (a + b) / 2 + Vector3(0, 0.9, 0))
	h.block("panel", Vector3.ZERO, Vector3(0.085, 0.06, long + 0.04), 0.018, Color(0.8, 0.68, 0.58))
	h.t = Transform3D(tilt, (a + b) / 2 + Vector3(0, 0.03, 0))
	h.block("panel", Vector3.ZERO, Vector3(0.07, 0.05, long), 0.01, Color(0.75, 0.64, 0.55))
	h.t = Transform3D.IDENTITY
	var n := maxi(1, roundi(Vector2(b.x - a.x, b.z - a.z).length() / 0.17))
	for i in range(1, n):
		_posts.append(a.lerp(b, float(i) / n) + Vector3(0, 0.03, 0))
	if ends:
		for e in [a, b]:
			h.turned("panel", e, [[0.0, 0.0], [0.06, 0.0], [0.06, 0.22], [0.045, 0.26], [0.055, 0.5], [0.042, 0.8], [0.06, 0.86], [0.06, 1.0], [0.035, 1.04], [0.055, 1.1], [0.04, 1.17], [0.0, 1.19]], 10, Color(0.8, 0.68, 0.58))


func _rail_run(ax: int, k: int, t0: int, t1: int, y: float) -> void:
	var from := float(t0)
	var to := float(t1)
	if ax == 0 and k == p.north + 2:  # an opening where the great stairs arrive
		if p.stair_side == 0:
			from = p.stair.end.x + 0.04
		else:
			to = p.stair.position.x - 0.04
	var a := Vector3(from, y, k) if ax == 0 else Vector3(k, y, from)
	var b := Vector3(to, y, k) if ax == 0 else Vector3(k, y, to)
	_rail(Plan.FIRST, a, b)
	var c := (Vector3(t0, y - 0.16, k) + Vector3(t1, y - 0.16, k)) / 2 if ax == 0 else (Vector3(k, y - 0.16, t0) + Vector3(k, y - 0.16, t1)) / 2
	var long := t1 - t0
	heaps[Plan.FIRST].block("panel", c, Vector3(long, 0.36, 0.1) if ax == 0 else Vector3(0.1, 0.36, long), 0.02, Color(0.8, 0.68, 0.58))


func _great_stairs() -> void:
	var s := p.stair
	var x := s.get_center().x
	var y := Plan.level(1)
	var a := Vector3(x, y, s.end.y)
	var b := Vector3(x, y + Plan.H, s.position.y + HALF + 0.03)
	_steps(1, a, b, s.size.x, "f_planks", Color(0.9, 0.8, 0.72))
	var side: float = s.end.x + 0.03 if p.stair_side == 0 else s.position.x - 0.03
	_rail(1, Vector3(side, y, s.end.y), Vector3(side, y + Plan.H, s.position.y + HALF + 0.03))
	# a red runner up the steps
	var h: Heap = heaps[1]
	var n := roundi(Plan.H / 0.175)
	var run := s.end.y - s.position.y - HALF - 0.03
	for i in n:
		var yy := y + Plan.H * (i + 1) / n
		var z := s.end.y - run * i / n
		h.box("cloth", Vector3(x, yy + 0.004, z - run / n / 2 + 0.02), Vector3(0.86, 0.012, run / n + 0.03), Color(0.62, 0.12, 0.1), "n")
		h.box("cloth", Vector3(x, yy - Plan.H / n / 2, z + 0.006), Vector3(0.86, Plan.H / n, 0.012), Color(0.55, 0.1, 0.09), "n")
	# the panelled wall that closes the space under them
	var high_end := s.position.y + 0.1
	var low_end := s.end.y - 2.7  # below that there is no room to stand
	var wx: float = s.end.x - 0.05 if p.stair_side == 0 else s.position.x + 0.05
	var segs := 7
	for i in segs:
		var z0 := lerpf(s.end.y - 0.4, high_end, float(i) / segs)
		var z1 := lerpf(s.end.y - 0.4, high_end, (i + 1.0) / segs)
		var top := Plan.H * (s.end.y - z0) / run - 0.3
		if top < 0.08:
			continue
		hard_box(1, Vector3(wx, y + top / 2, (z0 + z1) / 2), Vector3(0.08, top, absf(z1 - z0)))
		if Heap.blind:
			continue
		var n_ := Vector3(1 if p.stair_side == 0 else -1, 0, 0)
		var t2 := Plan.H * (s.end.y - z1) / run - 0.3
		var o := wx + n_.x * 0.04
		h.quad("panel", Vector3(o, y, z0), Vector3(o, y, z1), Vector3(o, y + t2, z1), Vector3(o, y + top, z0), n_, Color(0.82, 0.72, 0.62))
		if top > 0.6:
			for e in [[z0 - 0.06, z1 + 0.06, 0.24, 0.28], [z0 - 0.06, z1 + 0.06, top - 0.14, top - 0.1]]:
				h.box("panel", Vector3(o + n_.x * 0.01, y + (e[2] + e[3]) / 2, (e[0] + e[1]) / 2), Vector3(0.03, 0.04, absf(e[1] - e[0])), Color(0.75, 0.64, 0.54))
			for zz in [z0 - 0.06, z1 + 0.06]:
				h.box("panel", Vector3(o + n_.x * 0.01, y + (0.24 + top - 0.1) / 2, zz), Vector3(0.03, top - 0.34, 0.04), Color(0.75, 0.64, 0.54))
	h.box("panel", Vector3(wx, y + 0.1, (s.end.y - 0.4 + high_end) / 2), Vector3(0.13, 0.2, s.end.y - 0.4 - high_end), Color(0.75, 0.64, 0.54))


func _shaft() -> void:
	# the ladder in the hidden shaft
	var h: Heap = heaps[0]
	var top := Plan.level(3) + 1.0
	var foot := ladder
	for s in [-0.24, 0.24]:
		h.block("boards", Vector3(foot.x + s, (foot.y + top) / 2, foot.z), Vector3(0.06, top - foot.y, 0.05), 0.01, Color(0.62, 0.5, 0.4))
	var n := int((top - foot.y) / 0.3)
	for i in n:
		h.rod("boards", Vector3(foot.x - 0.24, foot.y + 0.3 * (i + 0.7), foot.z), Vector3(foot.x + 0.24, foot.y + 0.3 * (i + 0.7), foot.z), 0.02, Color(0.66, 0.54, 0.42), 6)
