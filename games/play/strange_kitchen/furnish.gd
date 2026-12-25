extends RefCounted
## Fills the rooms of a house: tables with places laid, chairs one can push, beds, shelves, pictures, lamps, a garden with a herb bed and a hen house.
## What stands on the floor is marked in rooms[id].busy, so that the ways lead round it.

const J := preload("res://play/strange_kitchen/joinery.gd")
const Place := preload("res://play/strange_kitchen/place.gd")
const UP := Vector3.UP

var game: Node3D
var house
var plan  # layout.gd
var r: RandomNumberGenerator
var keep := {}  # room -> [Rect2] in front of doors
var seats := []  # {at, yaw, room, kind, mat, stand}
var hung := {}  # room -> [[side, from, to]]
var shelves := []  # {at, yaw, room, big} free places on boards
var chairs := []
var toys := []  # places for loose toys
var lamps := []
var hooks: Transform3D
var cat_at := Vector3.ZERO
var bowl_at := Vector3.ZERO
var dock := Transform3D()
var table_at := Vector3.ZERO
var table_room := ""
var table_top := 0.76
var garden := {}  # frame, herbs, hens, terrace
var clock_at := Transform3D()
var b := J.new()
var lit := []  # lamps for the light
var rl := RandomNumberGenerator.new()  # chance for looks alone: it is not drawn from when there are no pictures


func _init(game_: Node3D, plan_, chance: RandomNumberGenerator) -> void:
	game = game_
	plan = plan_
	house = plan.h
	r = chance
	rl.seed = r.randi()


func _pick(a: Array):
	return a[r.randi() % a.size()]


func _lpick(a: Array):
	return a[rl.randi() % a.size()]


func _mix(a: Array) -> Array:
	var o := a.duplicate()
	for i in range(o.size() - 1, 0, -1):
		var k := r.randi() % (i + 1)
		var x = o[i]
		o[i] = o[k]
		o[k] = x
	return o


func _model(id: String, tall := 0.0) -> Node3D:
	return Lib.make(id, tall)


func _solid(at: Vector3, size: Vector3, turn := 0.0) -> void:
	house.block(at, size, Basis(UP, turn))


func _busy(id: String, f: Transform3D, half: Vector2) -> Rect2:
	var a := f * Vector3(-half.x, 0, -half.y)
	var c := f * Vector3(half.x, 0, half.y)
	var q := Rect2(minf(a.x, c.x), minf(a.z, c.z), absf(a.x - c.x), absf(a.z - c.z))
	house.rooms[id].busy.append(q)
	return q


func doors() -> void:  # the floor before every door stays free
	for id in house.rooms:
		keep[id] = []
		hung[id] = []
	for h in house.holes:
		if h.kind == "window":
			continue
		for s in [[h.a, h.side_a], [h.b, h.side_b]]:
			if s[0] == "":
				continue
			var f: Transform3D = house.side(s[0], s[1])
			var mid: Vector3 = f.affine_inverse() * (Vector3(h.mid, 0, h.at) if h.axis == "x" else Vector3(h.at, 0, h.mid))
			var t := f * Transform3D(Basis(), Vector3(mid.x, 0, 0.5))
			var a := t * Vector3(-0.5 * h.w - 0.08, 0, -0.55)
			var c := t * Vector3(0.5 * h.w + 0.08, 0, 0.55)
			keep[s[0]].append(Rect2(minf(a.x, c.x), minf(a.z, c.z), absf(a.x - c.x), absf(a.z - c.z)))
	for n: String in house.spots:
		if n.begins_with("stair"):
			_free(house.spots[n].room, house.spots[n].at, 0.75)
		elif " > " in n:  # where two rooms lie open to each other
			_free(house.spots[n].room, house.spots[n].at, 0.5)


func _free(id: String, p: Vector3, wide := 0.4) -> void:  # nothing may stand here later
	keep[id].append(Rect2(p.x - wide, p.z - wide, 2.0 * wide, 2.0 * wide))


## A free stretch along a wall for something w wide, deep and tall. Answers the frame of the wall moved to its middle, or null.
func nook(id: String, w: float, deep: float, tall: float, how := {}):
	var sides: Array = how.get("sides", _mix(["n", "e", "s", "w"]))
	for s in sides:
		var f: Transform3D = house.side(id, s)
		var l: float = house.long(id, s)
		if l < w + 0.04:
			continue
		var gaps: Array = house.gaps(id, s)
		var good := []
		var x := 0.5 * w + 0.03
		while x <= l - 0.5 * w - 0.02:
			var bad := false
			for g in gaps:
				var edge: float = 0.12 if g[2].kind != "window" else 0.05
				if g[2].kind == "window" and tall < g[2].sill - 0.01:
					continue
				if x + 0.5 * w > g[0] - edge and x - 0.5 * w < g[1] + edge:
					bad = true
			for q in hung[id]:
				if q[0] == s and x + 0.5 * w > q[1] and x - 0.5 * w < q[2] and tall > q[3]:
					bad = true
			if not bad:
				var a := f * Vector3(x - 0.5 * w, 0, 0.0)
				var c := f * Vector3(x + 0.5 * w, 0, deep + how.get("front", 0.0))
				var q := Rect2(minf(a.x, c.x), minf(a.z, c.z), absf(a.x - c.x), absf(a.z - c.z)).grow(-0.01)
				if house.rooms[id].busy.any(func(z): return z.intersects(q)) or keep[id].any(func(z): return z.intersects(q)):
					bad = true
			if not bad:
				good.append(x)
			x += 0.1
		if good.is_empty():
			continue
		var at: float = good[r.randi() % good.size()]
		if how.has("corner"):
			at = good[0] if r.randf() < 0.5 else good[-1]
		elif how.has("middle"):
			good.sort_custom(func(p, q): return absf(p - 0.5 * l) < absf(q - 0.5 * l))
			at = good[0]
		var t := f * Transform3D(Basis(), Vector3(at, 0, 0))
		t.origin.y = house.rooms[id].y
		return {"t": t, "side": s, "x": at}
	return null


## A piece of furniture with its back to a wall.
func stand(id: String, model: String, tall := 0.0, how := {}) -> Node3D:
	var n := _model(model, tall)
	var z := Lib.size(n)
	var turn: float = how.get("turn", 0.0)
	var w := z.x if absf(sin(turn)) < 0.5 else z.z
	var deep := z.z if absf(sin(turn)) < 0.5 else z.x
	var k = nook(id, w + how.get("room", 0.04), deep, z.y, how)
	if k == null:
		n.free()
		return null
	var gap: float = how.get("gap", 0.015)
	game.add_child(n)
	n.global_transform = k.t * Transform3D(Basis(UP, PI + turn), Vector3(0, 0, 0.5 * deep + gap))
	var mid: Transform3D = k.t * Transform3D(Basis(), Vector3(0, 0, 0.5 * deep + gap))
	_busy(id, mid, Vector2(0.5 * w, 0.5 * deep + gap))
	hung[id].append([k.side, k.x - 0.5 * w, k.x + 0.5 * w, 0.0])
	if how.get("solid", true):
		_solid(mid.origin + UP * 0.5 * z.y, Vector3(w * 0.98, z.y, deep * 0.98), mid.basis.get_euler().y)
	n.set_meta("t", mid)
	n.set_meta("size", Vector3(w, z.y, deep))
	return n


## A thing on a wall at some height.
func hang(id: String, model: String, tall: float, y: float, how := {}) -> Node3D:
	var n := _model(model, tall)
	var z := Lib.size(n)
	for s in how.get("sides", _mix(["n", "e", "s", "w"])):
		var f: Transform3D = house.side(id, s)
		var l: float = house.long(id, s)
		for tries in 8:
			var x := r.randf_range(0.5 * z.x + 0.2, maxf(0.5 * z.x + 0.21, l - 0.5 * z.x - 0.2))
			if x + 0.5 * z.x > l - 0.05:
				continue
			var bad := false
			for g in house.gaps(id, s):
				if x + 0.5 * z.x > g[0] - 0.14 and x - 0.5 * z.x < g[1] + 0.14:
					bad = true
			for q in hung[id]:
				if q[0] == s and x + 0.5 * z.x > q[1] - 0.05 and x - 0.5 * z.x < q[2] + 0.05:
					if not (q[3] == 0.0 and how.get("over", false)):
						bad = true
			if bad or id == "" or _in_the_way(id, s, x, 0.5 * z.x):
				continue
			game.add_child(n)
			n.global_transform = f * Transform3D(Basis(UP, PI + how.get("turn", 0.0)), Vector3(x, y, 0.5 * z.z + 0.004))
			hung[id].append([s, x - 0.5 * z.x, x + 0.5 * z.x, y])
			return n
	n.free()
	return null


func _in_the_way(id: String, s: String, x: float, half: float) -> bool:  # stairs or a kitchen run along this wall
	var f: Transform3D = house.side(id, s)
	var a := f * Vector3(x - half, 0, 0.05)
	var c := f * Vector3(x + half, 0, 0.25)
	var q := Rect2(minf(a.x, c.x), minf(a.z, c.z), absf(a.x - c.x), absf(a.z - c.z))
	return house.rooms[id].busy.any(func(z): return z.intersects(q) and z.size.x * z.size.y > 1.2)


func on_top(n: Node3D, model: String, tall: float, where := Vector2.ZERO, turn := 0.0) -> Node3D:  # something small on a piece of furniture
	if n == null:
		return null
	var t: Transform3D = n.get_meta("t")
	var z: Vector3 = n.get_meta("size")
	var m := _model(model, tall)
	game.add_child(m)
	m.global_transform = t * Transform3D(Basis(UP, PI + turn), Vector3(where.x * 0.5 * z.x, z.y, where.y * 0.5 * z.z))
	return m


## A rug, flat on the floor.
func rug(id: String, at: Vector3, size: Vector2, turn := 0.0) -> void:
	if not J.seen:
		return
	var q := J.new()
	var c: Color = _lpick([Color("8c4a3a"), Color("3f5a6b"), Color("c4a15a"), Color("6b7a5a"), Color("b9b2a3"), Color("5b4a5f"), Color("d8cbb4"), Color("a85c44")])
	var c2: Color = _lpick([Color("e8dcc4"), Color("f0e9dc"), Color("2f3540"), Color("d9b45f")])
	var m := J.stuff("fluffy_fabric/polar_fleece_diff", 0.5, c * 1.15)
	var m2 := J.stuff("fluffy_fabric/polar_fleece_diff", 0.5, c2)
	q.box(m, Vector3(0, 0.006, 0), Vector3(size.x, 0.012, size.y), 0.004)
	var kind := rl.randi() % 4
	if kind == 0:  # a border
		for s: float in [-1.0, 1.0]:
			q.box(m2, Vector3(s * (0.5 * size.x - 0.16), 0.0128, 0), Vector3(0.05, 0.002, size.y - 0.27), 0.0)
			q.box(m2, Vector3(0, 0.0128, s * (0.5 * size.y - 0.16)), Vector3(size.x - 0.27, 0.002, 0.05), 0.0)
	elif kind == 1:  # stripes
		var n := int(size.x / 0.34)
		for i in n:
			q.box(m2, Vector3((i + 0.5) * size.x / n - 0.5 * size.x, 0.0128, 0), Vector3(0.09, 0.002, size.y - 0.06), 0.0)
	elif kind == 2:  # diamonds
		var n := int(size.x / 0.5)
		for i in n:
			q.box(m2, Transform3D(Basis(UP, PI / 4), Vector3((i + 0.5) * size.x / n - 0.5 * size.x, 0.0128, 0)), Vector3(0.22, 0.002, 0.22), 0.0)
			q.box(m, Transform3D(Basis(UP, PI / 4), Vector3((i + 0.5) * size.x / n - 0.5 * size.x, 0.0134, 0)), Vector3(0.12, 0.002, 0.12), 0.0)
	for s: float in [-1.0, 1.0]:  # fringes
		for i in int(size.y / 0.04):
			q.box(m2, Vector3(s * (0.5 * size.x + 0.02), 0.004, (i + 0.5) * 0.04 - 0.5 * size.y), Vector3(0.05, 0.005, 0.012), 0.0)
	var n := q.node()
	game.add_child(n)
	n.global_transform = Transform3D(Basis(UP, turn), at)


## The place in a room with the most air around it for something of this size: a frame, or null.
func air(id: String, w: float, deep: float, least := 0.5, want := 1.05, turns := [0.0, PI / 2]):
	var m: Dictionary = house.rooms[id]
	var best = null
	var worth := -1e9
	for turn: float in turns:
		var hx := 0.5 * (w if absf(sin(turn)) < 0.5 else deep)
		var hz := 0.5 * (deep if absf(sin(turn)) < 0.5 else w)
		var x: float = m.x0 + hx + least
		while x <= m.x1 - hx - least:
			var z: float = m.z0 + hz + least
			while z <= m.z1 - hz - least:
				var q := Rect2(x - hx, z - hz, 2.0 * hx, 2.0 * hz)
				var free := minf(minf(q.position.x - m.x0, m.x1 - q.end.x), minf(q.position.y - m.z0, m.z1 - q.end.y))
				for o: Rect2 in m.busy:
					free = minf(free, _apart(q, o))
				var near := 9.0
				for o: Rect2 in keep[id]:
					near = minf(near, _apart(q, o))
				if near < 0.15:
					free = -1.0
				var v := minf(free, want) + 0.02 * r.randf()
				if free >= least and v > worth:
					worth = v
					best = Transform3D(Basis(UP, turn), Vector3(x, m.y, z))
				z += 0.15
			x += 0.15
	return best


func _apart(a: Rect2, c: Rect2) -> float:
	var dx := maxf(maxf(c.position.x - a.end.x, a.position.x - c.end.x), 0.0)
	var dz := maxf(maxf(c.position.y - a.end.y, a.position.y - c.end.y), 0.0)
	return sqrt(dx * dx + dz * dz)


## A chair as a thing with weight: it can be shoved aside and falls over.
func chair(model: String, at: Vector3, yaw: float) -> RigidBody3D:
	var n := _model(model, 0.92)
	var z := Lib.size(n)
	var c := RigidBody3D.new()
	c.name = "Chair"
	c.mass = 6.0
	c.collision_layer = 32
	c.collision_mask = 1 | 2 | 8 | 32
	c.linear_damp = 2.5
	c.angular_damp = 4.0
	c.center_of_mass_mode = RigidBody3D.CENTER_OF_MASS_MODE_CUSTOM
	c.center_of_mass = Vector3(0, 0.3, 0)
	for q in [[Vector3(z.x * 0.9, 0.44, z.z * 0.8), Vector3(0, 0.22, 0)], [Vector3(z.x * 0.86, z.y - 0.46, 0.07), Vector3(0, 0.23 + 0.5 * z.y, 0.5 * z.z * 0.8 - 0.035)]]:
		var s := CollisionShape3D.new()
		var x := BoxShape3D.new()
		x.size = q[0]
		s.shape = x
		s.position = q[1]
		c.add_child(s)
	c.add_child(n)
	game.add_child(c)
	c.global_transform = Transform3D(Basis(UP, yaw), at + UP * 0.002)
	c.sleeping = true
	c.set_meta("name", "chair")
	chairs.append(c)
	return c


# ---- rooms -----------------------------------------------------------------------------------------------------------
const TABLES := ["table/table_132b635a", "table/table_46f89cbe", "furniture/wooden_table_02", "furniture/painted_wooden_table"]
const CHAIRS := ["ultimatefurniture/chair", "ultimatehomeinterior/chair_1", "ultimatehomeinterior/chair_2", "ultimatehomeinterior/chair_4", "furniture/painted_wooden_chair_01", "furniture/dining_chair_02"]
const FRAMES := ["decor_art/fancy_picture_frame_01", "decor_art/fancy_picture_frame_02", "decor_art/hanging_picture_frame_01", "decor_art/hanging_picture_frame_02", "decor_art/hanging_picture_frame_03", "painting/painting_0957cbba"]
const POTS := ["kitchen_objects/plant002", "kitchen_objects/plant005", "kitchen_objects/plant006", "kitchen_objects/plant010", "kitchen_objects/plant014", "kitchen_objects/plant017", "kitchen_objects/plant019", "kitchen_objects/plant021", "nature/potted_plant_04"]


## A table with places laid. how many people it seats is `n`.
func table(id: String, n: int) -> bool:
	var t = null
	var w := 0.0
	var deep := 0.0
	var model := ""
	for tries in 3:
		model = _pick(TABLES)
		w = 1.5 if tries else r.randf_range(1.5, 1.8)
		deep = 0.86
		t = air(id, w + 0.1, deep + 1.0, [0.72, 0.6, 0.45][tries])
		if t != null:
			break
	if t == null:
		return false
	# built at the bench, so that every size has true legs and a true top
	b.base = t
	var wood: Material = _pick([J.stuff("wood/oak_veneer_05_diff", 1.1, Color.WHITE, 0.4), J.stuff("wood/walnut_veneer_02_diff", 1.0, Color(0.9, 0.85, 0.8), 0.4), J.stuff("wood/wood_grain_2", 1.3, Color.WHITE, 0.45), J.stuff("wood/warm_wood_grain", 1.2, Color.WHITE, 0.45), J.stuff("wood/bamboo", 0.8, Color.WHITE, 0.45)])
	var legs: Material = wood if r.randf() < 0.6 else J.paint(_pick([Color("2a2a2c"), Color("efece4"), Color("5f7f86")]), 0.45)
	table_top = 0.755
	var cloth := r.randf() < 0.3
	b.box(wood, Vector3(0, table_top - 0.017, 0), Vector3(w, 0.034, deep), 0.006)
	b.box(legs, Vector3(0, table_top - 0.075, 0), Vector3(w - 0.16, 0.08, deep - 0.16), 0.002)
	var form := r.randi() % 3
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			var p := Vector3(sx * (0.5 * w - 0.07), 0, sz * (0.5 * deep - 0.07))
			if form == 0:
				b.box(legs, p + UP * 0.36, Vector3(0.062, 0.72, 0.062), 0.006)
			elif form == 1:
				b.tube(legs, [p + Vector3(sx * 0.03, 0.0, sz * 0.03), p + Vector3(-sx * 0.02, 0.7, -sz * 0.02)], [0.017, 0.03], 12)
			else:
				b.turned(legs, p, [[0.0, 0.0], [0.02, 0.0], [0.026, 0.06], [0.018, 0.1], [0.032, 0.3], [0.034, 0.42], [0.022, 0.5], [0.034, 0.56], [0.034, 0.72]], 14)
	if cloth:
		var c := J.stuff("fabric/gingham_check_diff", 0.5, _pick([Color.WHITE, Color(0.8, 0.9, 1.0), Color(1.0, 0.85, 0.8)]))
		b.box(c, Vector3(0, table_top + 0.002, 0), Vector3(w + 0.012, 0.004, deep + 0.012), 0.002)
		for s: float in [-1.0, 1.0]:
			b.plate(c, Vector3(-s * 0.5 * w - s * 0.008, table_top + 0.003, s * (0.5 * deep + 0.008)), Vector3(s * 0.5 * w + s * 0.008, table_top + 0.003, s * (0.5 * deep + 0.008)), Vector3(s * 0.5 * w + s * 0.012, table_top - 0.2, s * (0.5 * deep + 0.02)), Vector3(-s * 0.5 * w - s * 0.012, table_top - 0.2, s * (0.5 * deep + 0.02)))
	b.base = Transform3D.IDENTITY
	_solid(t * Vector3(0, table_top - 0.03, 0), Vector3(w, 0.06, deep), t.basis.get_euler().y)
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			_solid(t * Vector3(sx * (0.5 * w - 0.07), 0.36, sz * (0.5 * deep - 0.07)), Vector3(0.07, 0.72, 0.07), t.basis.get_euler().y)
	_busy(id, t, Vector2(0.5 * w, 0.5 * deep + 0.5))
	table_at = t.origin
	table_room = id
	if r.randf() < 0.55:
		rug(id, t.origin, Vector2(w + 1.0, deep + 1.3), t.basis.get_euler().y)
	var model_c: String = _pick(CHAIRS)
	var mat_c: Color = _pick([Color("c96f4a"), Color("5d7f8c"), Color("d9b65c"), Color("7a8f5f"), Color("a9544f")])
	var places := [[-1, 1], [1, 1], [-1, -1], [1, -1]]
	for i in n:
		var x: float = places[i][0] * w * 0.24
		var s: float = places[i][1]
		var at: Vector3 = t * Vector3(x, 0, s * (0.5 * deep + 0.2))
		var yaw: float = t.basis.get_euler().y + (0.0 if s > 0 else PI)
		var c := chair(model_c, at, yaw)
		var p := Place.new()
		p.label = "place at the table"
		p.takes = ["plate", "cup"]
		p.wide = 0.17
		p.room = id
		game.add_child(p)
		p.global_transform = t * Transform3D(Basis(UP, 0.0 if s > 0 else PI), Vector3(x, table_top + 0.005, s * (0.5 * deep - 0.2)))
		mat(p.global_transform, mat_c)
		seats.append({"at": at, "yaw": yaw, "room": id, "kind": "chair", "mat": p, "chair": c, "stand": t * Vector3(places[i][0] * (0.5 * w + 0.4), 0, s * 0.22 * deep), "taken": false})
	return true


## A mat, fork and knife.
func mat(t: Transform3D, c: Color) -> void:
	if not J.seen:
		return
	var q := J.new()
	var weave := J.stuff("fabric/hessian_230_diff", 0.12, c.lightened(0.25))
	q.box(weave, Vector3(0, -0.0035, 0), Vector3(0.42, 0.004, 0.3), 0.001)
	var steel := J.paint(Color("c9ccd0"), 0.2, 0.95)
	q.box(steel, Vector3(0.172, 0.001, 0.01), Vector3(0.012, 0.004, 0.2), 0.002)
	q.box(steel, Vector3(0.172, 0.001, -0.05), Vector3(0.018, 0.0035, 0.09), 0.001)
	q.box(steel, Vector3(-0.172, 0.001, 0.035), Vector3(0.011, 0.004, 0.14), 0.002)
	for i in 3:
		q.box(steel, Vector3(-0.172 + (i - 1) * 0.0075, 0.001, -0.07), Vector3(0.0035, 0.0035, 0.075), 0.001)
	q.box(J.paint(Color("f4f1ea"), 0.9), Transform3D(Basis(UP, 0.05), Vector3(-0.172, -0.0008, 0.0)), Vector3(0.075, 0.003, 0.2), 0.001)
	var n := q.node()
	game.add_child(n)
	n.global_transform = t


func lamp(id: String, at: Vector3, how := "") -> void:  # hangs from the ceiling
	var m: Dictionary = house.rooms[id]
	var top: float = m.y + (m.high if not m.tall else house.rise + house.high)
	var q := J.new()
	var y := top - (0.86 if how == "table" else 0.36)
	if m.tall:
		y = m.y + 2.6
	var kind := r.randi() % 3
	var c: Color = _pick([Color("efe7d6"), Color("c96f4a"), Color("2c2e31"), Color("5d7f8c"), Color("d9b65c"), Color("b9bdc2")])
	var p := Vector3(at.x, y, at.z)
	q.tube(J.paint(Color("1c1c1e"), 0.6), [Vector3(p.x, top, p.z), p + UP * 0.12], 0.004, 6)
	q.turned(J.paint(Color("e9e6de"), 0.5), Vector3(p.x, top - 0.02, p.z), [[0.0, 0.0], [0.045, 0.0], [0.05, 0.02]], 16)
	if kind == 0:
		q.turned(J.paint(c, 0.4), p, [[0.2, 0.0], [0.196, 0.01], [0.16, 0.08], [0.07, 0.14], [0.03, 0.17], [0.0, 0.18]], 28)
		q.turned(J.paint(Color("fbf5e6"), 0.6), p, [[0.0, 0.168], [0.03, 0.16], [0.065, 0.132], [0.155, 0.074], [0.19, 0.008], [0.2, 0.0]], 28)
	elif kind == 1:
		q.turned(J.shine(Color(1.0, 0.93, 0.8), 0.9), p, [[0.0, -0.02], [0.08, 0.0], [0.125, 0.06], [0.125, 0.09], [0.08, 0.15], [0.03, 0.17], [0.0, 0.17]], 24)
	else:
		q.turned(J.paint(c, 0.7), p, [[0.19, -0.03], [0.19, 0.13]], 30)
		q.turned(J.paint(Color("fbf0da"), 0.8), p, [[0.185, 0.13], [0.185, -0.03]], 30)
		q.turned(J.shine(Color(1.0, 0.92, 0.78), 0.8), p, [[0.0, 0.0], [0.18, 0.0]], 20)
	if kind != 1:
		q.turned(J.shine(Color(1.0, 0.9, 0.7), 2.2), p, [[0.0, 0.0], [0.03, 0.02], [0.034, 0.045], [0.02, 0.08], [0.0, 0.09]], 14)
	game.add_child(q.node(false))
	lit.append({"at": p - UP * 0.1, "room": id, "how": how})


func curtains() -> void:
	if not J.seen:
		return
	for h in house.holes:
		if h.kind != "window" or h.a == "" or rl.randf() < 0.25:
			continue
		var m: Dictionary = house.rooms[h.a]
		if m.use in ["kitchen", "bath", "laundry", "larder", "cellar", "hall", "landing"]:
			continue
		var f: Transform3D = house.side(h.a, h.side_a)
		var y: float = house.levels[h.level]
		var mid := Vector3(h.mid, y, h.at) if h.axis == "x" else Vector3(h.at, y, h.mid)
		b.base = Transform3D(f.basis, mid)
		var c := J.stuff("fabric/hessian_230_diff", 0.35, m.get("curtain", Color("e9e2d2")))
		var w: float = h.w
		var top: float = h.head + 0.16
		b.tube(J.paint(Color("3a3530"), 0.4, 0.5), [Vector3(-0.5 * w - 0.34, top, 0.14), Vector3(0.5 * w + 0.34, top, 0.14)], 0.012, 8)
		for s: float in [-1.0, 1.0]:
			var n := 7
			var wide := 0.36
			for i in n:
				var x := s * (0.5 * w + 0.3 - wide * i / n)
				var x2 := s * (0.5 * w + 0.3 - wide * (i + 1) / n)
				var z := 0.14 + (0.028 if i % 2 else -0.028)
				var z2 := 0.14 + (0.028 if (i + 1) % 2 else -0.028)
				var low := 0.04 if h.sill > 0.5 else 0.02
				for k in 2:
					if k == 0:
						b.plate(c, Vector3(x, top, z), Vector3(x2, top, z2), Vector3(x2, low, z2), Vector3(x, low, z))
					else:
						b.plate(c, Vector3(x2, top, z2), Vector3(x, top, z), Vector3(x, low, z), Vector3(x2, low, z2))
		b.base = Transform3D.IDENTITY


## Boards on a wall with places for things on them.
func boards(id: String, w: float, deep: float, ys: Array, how := {}) -> bool:
	var k = nook(id, w, deep, how.get("tall", ys[-1] + 0.3), how)
	if k == null:
		return false
	var m: Material = how.get("wood", J.stuff("wood/warm_wood_grain", 1.2, Color(1.0, 0.95, 0.9), 0.6))
	b.base = k.t
	for x: float in [-0.5 * w + 0.02, 0.5 * w - 0.02]:
		for z in [0.03, deep - 0.03]:
			b.box(m, Vector3(x, 0.5 * (ys[-1] + 0.25), z), Vector3(0.036, ys[-1] + 0.25, 0.036), 0.004)
	for y: float in ys:
		b.box(m, Vector3(0, y - 0.012, 0.5 * deep), Vector3(w, 0.024, deep), 0.003)
		_solid(k.t * Vector3(0, y - 0.012, 0.5 * deep), Vector3(w, 0.024, deep), k.t.basis.get_euler().y)
		var n := maxi(2, int(w / 0.27))
		for i in n:
			shelves.append({"at": k.t * Vector3((i + 0.5) * w / n - 0.5 * w, y, 0.5 * deep + 0.02), "yaw": k.t.basis.get_euler().y, "room": id, "y": y, "used": false})
	b.base = Transform3D.IDENTITY
	_busy(id, k.t * Transform3D(Basis(), Vector3(0, 0, 0.5 * deep)), Vector2(0.5 * w, 0.5 * deep))
	hung[id].append([k.side, k.x - 0.5 * w, k.x + 0.5 * w, 0.0])
	return true


func fill(id: String) -> void:
	var m: Dictionary = house.rooms[id]
	var mid := Vector3(0.5 * (m.x0 + m.x1), m.y, 0.5 * (m.z0 + m.z1))
	match m.use:
		"kitchen":
			clock_at = _clock(id)
			for i in 2:
				_picture(id)
		"living":
			var sofa := stand(id, _pick(["furniture/sofa_02", "ultimatehomeinterior/couch_medium1", "ultimatehomeinterior/couch_medium2", "ultimatehomeinterior/couch_large2", "furniture/sofa_01"]), 0.0, {"middle": true, "front": 0.7})
			if sofa:
				var t: Transform3D = sofa.get_meta("t")
				var z: Vector3 = sofa.get_meta("size")
				var tab := _model(_pick(["furniture/coffeetable_01", "furniture/modern_coffee_table_01", "furniture/industrial_coffee_table"]))
				var tz := Lib.size(tab)
				var turn := 0.0 if tz.x >= tz.z else PI / 2
				game.add_child(tab)
				var at := t * Transform3D(Basis(UP, turn), Vector3(0, 0, 0.5 * z.z + 0.42 + 0.5 * minf(tz.x, tz.z)))
				rug(id, at.origin, Vector2(2.5, 1.7), t.basis.get_euler().y)
				tab.global_transform = at
				_solid(at.origin + UP * 0.5 * tz.y, tz * Vector3(0.96, 1.0, 0.96), at.basis.get_euler().y)
				_busy(id, at, Vector2(0.5 * tz.x, 0.5 * tz.z))
				var p := Place.new()
				p.label = "coffee table"
				p.takes = ["plate", "cup"]
				p.wide = 0.2
				p.room = id
				game.add_child(p)
				var long := maxf(tz.x, tz.z)
				p.global_transform = t * Transform3D(Basis(UP, PI), Vector3(-0.24 * long, tz.y + 0.005, 0.5 * z.z + 0.42 + 0.12))
				mat(p.global_transform, Color("5d7f8c"))
				seats.append({"at": t * Vector3(-0.22 * z.x, 0, 0.02), "yaw": t.basis.get_euler().y + PI, "room": id, "kind": "sofa", "mat": p, "stand": t * Vector3(-0.5 * long - 0.42, 0, 0.5 * z.z + 0.55), "taken": false, "lift": 0.0})
				_free(id, seats[-1].stand)
				toys.append(at * Vector3(0.6 * 0.5 * tz.x, tz.y, 0.1))
			stand(id, _pick(["ultimatefurniture/bookcase_books", "furniture/wooden_bookshelf_worn", "bookshelf/bookcase_a9f58735", "bookshelf/bookshelf_low_poly_87eab647"]))
			var low := stand(id, _pick(["ultimatehomeinterior/drawer_1", "ultimatehomeinterior/drawer_4", "ultimatehomeinterior/drawer_5"]), 0.62)
			if low:
				on_top(low, _pick(["electronics_appliances/television_01", "television/old_tv_d8159daa", "electronics_appliances/television_02"]), 0.0, Vector2(0.1, 0))
				on_top(low, _pick(POTS), 0.0, Vector2(-0.78, 0))
			stand(id, _pick(["furniture/armchair_01", "furniture/greenchair_01", "furniture/modern_arm_chair_01"]), 0.0, {"corner": true, "gap": 0.12})
			stand(id, _pick(["ultimatehomeinterior/light_stand1", "ultimatehomeinterior/light_floor1", "ultimatehomeinterior/light_stand2"]), 1.55, {"corner": true, "solid": false})
			stand(id, _pick(["nature/potted_plant_01", "nature/potted_plant_02"]), 0.0, {"corner": true, "gap": 0.06})
			for i in 3:
				_picture(id)
		"study":
			var desk := stand(id, _pick(["ultimatefurniture/desk", "furniture/metal_office_desk", "desk/simple_desk_free_958136ef"]), 0.0, {"middle": true, "front": 0.7, "turn": PI})
			if desk:
				var t: Transform3D = desk.get_meta("t")
				var z: Vector3 = desk.get_meta("size")
				chair(_pick(CHAIRS), t * Vector3(0.1, 0, 0.5 * z.z + 0.32), t.basis.get_euler().y)
				on_top(desk, _pick(["ultimatehomeinterior/light_desk", "lamp/table_lamp_01_6c395859"]), 0.42, Vector2(0.75, -0.3))
				toys.append(t * Vector3(-0.3 * z.x, z.y, 0.05))
			stand(id, _pick(["ultimatefurniture/bookcase_books", "bookshelf/bookshelf_low_poly_87eab647", "furniture/wooden_bookshelf_worn"]))
			stand(id, "ultimatefurniture/bookcase_books")
			stand(id, _pick(["nature/potted_plant_01", "nature/potted_plant_02"]), 0.0, {"corner": true, "gap": 0.05})
			rug(id, mid, Vector2(1.9, 1.3), PI / 2 * (r.randi() % 2))
			for i in 2:
				_picture(id)
		"bath":
			stand(id, _pick(["ultimatehomeinterior/bathroom_bathtub", "bathtub/bath_674b6c07"]), 0.6, {"turn": PI / 2, "corner": true})
			stand(id, _pick(["ultimatehomeinterior/bathroom_toilet", "toilet/toilet_cf7f142c"]))
			var basin := stand(id, "ultimatehomeinterior/bathroom_sink", 0.0)
			if basin:
				var t: Transform3D = basin.get_meta("t")
				var mir := _model("decor_art/ornate_mirror_01", 0.7)
				game.add_child(mir)
				mir.global_transform = t * Transform3D(Basis(UP, PI), Vector3(0, 1.2, -0.5 * basin.get_meta("size").z + 0.01))
			if m.x1 - m.x0 > 2.6:
				stand(id, "ultimatehomeinterior/bathroom_washingmachine", 0.86)
			rug(id, mid, Vector2(0.9, 0.6), PI / 2 * (r.randi() % 2))
		"laundry":
			stand(id, _pick(["ultimatehomeinterior/bathroom_washingmachine", "washing_machine/washing_machine_cb7b2c36"]), 0.86)
			stand(id, _pick(["kitchen_objects/basket026", "kitchen_objects/basket051"]), 0.3)
			stand(id, _pick(["tools_equipment/wooden_broom", "broom/broom_addb9901"]), 1.35, {"corner": true, "solid": false})
		"larder", "cellar":
			var big: bool = m.use == "cellar"
			for i in (4 if big else 3):
				boards(id, r.randf_range(1.0, 1.5) if big else minf(1.25, 0.6 * (m.z1 - m.z0)), 0.36, [0.34, 0.78, 1.2, 1.6])
			stand(id, _pick(["containers_storage/wine_barrel_01", "barrel/wooden_barrel_d28ff376"]), 0.0, {"corner": true})
			if big:
				stand(id, "containers_storage/wooden_crate_02", 0.0, {"corner": true})
				stand(id, "containers_storage/wooden_crate_01" if Lib.find("containers_storage/wooden_crate_01") else "containers_storage/barrel_03", 0.0, {"corner": true})
			stand(id, "sack/flour_b8760056", 0.55, {"corner": true})
		"hall":
			_hall(id)
		"landing":
			stand(id, _pick(["ultimatehomeinterior/drawer_4", "furniture/painted_wooden_nightstand"]), 0.75, {"sides": ["n", "s"]})
			stand(id, _pick(["nature/potted_plant_01", "nature/potted_plant_02"]), 0.0, {"corner": true, "gap": 0.05})
			for i in 4:
				_picture(id)
		"bedroom":
			var bed := stand(id, _pick(["ultimatehomeinterior/bed_king", "furniture_bits/bed_double_a", "ultimatefurniture/beddouble", "furniture_bits/bed_double_b"]), 0.0, {"middle": true, "front": 0.5, "room": 0.9})
			if bed:
				var t: Transform3D = bed.get_meta("t")
				var z: Vector3 = bed.get_meta("size")
				for s: float in [-1.0, 1.0]:
					var ns := _model("furniture/painted_wooden_nightstand" if r.randf() < 0.5 else "furniture/classicnightstand_01", 0.55)
					var nz := Lib.size(ns)
					var at := t * Transform3D(Basis(UP, PI), Vector3(s * (0.5 * z.x + 0.03 + 0.5 * nz.x), 0, -0.5 * z.z + 0.5 * nz.z + 0.02))
					if house.inside(id, at.origin, 0.3):
						game.add_child(ns)
						ns.global_transform = at
						_solid(at.origin + UP * 0.5 * nz.y, nz * 0.96, at.basis.get_euler().y)
						_busy(id, at, Vector2(0.5 * nz.x, 0.5 * nz.z))
						if s > 0:
							var l := _model("lamp/table_lamp_01_6c395859", 0.4)
							game.add_child(l)
							l.global_transform = at.translated_local(UP * nz.y)
						else:
							toys.append(at.origin + UP * nz.y)
					else:
						ns.free()
				var e := -1.0  # the side one can walk up to
				for x: float in [-1.0, 1.0]:
					if house.free_spot(id, t * Vector3(x * (0.5 * z.x + 0.42), 0, 0.2), 0.2):
						e = x
						break
				var p := Place.new()
				p.label = "tray on the bed"
				p.takes = ["plate", "cup"]
				p.wide = 0.2
				p.room = id
				game.add_child(p)
				p.global_transform = t * Transform3D(Basis(UP, PI), Vector3(e * 0.2 * z.x, 0.62, 0.24))
				var q := J.new()
				q.box(J.stuff("wood/oak_veneer_05_diff", 1.0), Vector3(0, -0.012, 0), Vector3(0.46, 0.016, 0.32), 0.004)
				for sx: float in [-1.0, 1.0]:
					q.box(J.stuff("wood/oak_veneer_05_diff", 1.0), Vector3(sx * 0.225, 0.006, 0), Vector3(0.014, 0.05, 0.32), 0.004)
					q.box(J.stuff("wood/oak_veneer_05_diff", 1.0), Vector3(sx * 0.2, -0.07, 0), Vector3(0.02, 0.11, 0.28), 0.004)
				var tray := q.node()
				game.add_child(tray)
				tray.global_transform = p.global_transform
				_solid(p.global_position - UP * 0.02, Vector3(0.46, 0.02, 0.32), t.basis.get_euler().y)
				seats.append({"at": t * Vector3(e * 0.2 * z.x, 0.0, -0.5 * z.z + 0.62), "yaw": t.basis.get_euler().y + PI, "room": id, "kind": "bed", "mat": p, "stand": t * Vector3(e * (0.5 * z.x + 0.42), 0, 0.2), "taken": false, "lift": 0.12})
				_free(id, t * Vector3(e * (0.5 * z.x + 0.42), 0, 0.2))
				_free(id, t * Vector3(e * (0.5 * z.x + 0.42), 0, 0.5 * z.z + 0.2))
				rug(id, t * Vector3(0, 0, 0.5 * z.z + 0.2), Vector2(2.3, 1.4), t.basis.get_euler().y)
			stand(id, _pick(["ultimatefurniture/closet", "wardrobe/wardrobe_10e3fc7a", "wardrobe/wardrobe_bc152297", "wardrobe/wardrobe_a977729f"]))
			stand(id, _pick(["ultimatehomeinterior/drawer_4", "ultimatehomeinterior/drawer_1"]), 0.8)
			stand(id, _pick(["nature/potted_plant_01", "nature/potted_plant_02"]), 0.0, {"corner": true, "gap": 0.05})
			for i in 3:
				_picture(id)
		"child":
			stand(id, _pick(["ultimatehomeinterior/bed_single", "furniture_bits/bed_single_a", "furniture_bits/bed_single_b", "ultimatefurniture/bedtwin"]), 0.0, {"corner": true})
			stand(id, "bookshelf/low_poly_style_bookshelf_6d3e4ffc", 1.3)
			var desk := stand(id, "ultimatefurniture/desk", 0.62, {"turn": PI})
			if desk:
				toys.append(desk.get_meta("t") * Vector3(0.1, desk.get_meta("size").y, 0.02))
			var box := stand(id, _pick(["furniture_bits/pictureframe_small_a", "ultimatehomeinterior/drawer_4"]) if false else "ultimatehomeinterior/drawer_4", 0.5)
			on_top(box, _pick(["teddy_bear/teddy_1d928e3d", "teddy_bear/plush_toy_304f8773", "teddy_bear/teddy_0ce76299"]), 0.34, Vector2(0.4, 0), r.randf_range(-0.4, 0.4))
			if box:
				toys.append(box.get_meta("t") * Vector3(-0.25 * box.get_meta("size").x, 0.5, 0.02))
			rug(id, mid, Vector2(1.8, 1.3), PI / 2 * (r.randi() % 2))
			for i in 3:
				_picture(id)
	if m.use != "kitchen":
		lamp(id, mid)
	elif house.long(id, "n") > 0:
		lamp(id, table_at if table_room == id else mid, "table")
		if table_room == id and Vector2(table_at.x - mid.x, table_at.z - mid.z).length() > 1.2:
			lamp(id, mid + (mid - table_at) * 0.6)


func _picture(id: String) -> void:
	hang(id, _pick(FRAMES), 0.0, r.randf_range(1.25, 1.45), {"over": true})


func _clock(id: String) -> Transform3D:
	var n := hang(id, "decor_art/wall_clock", 0.34, 1.98, {"over": true})
	return n.global_transform if n else Transform3D()


func _hall(id: String) -> void:
	var front := {}
	for h in house.holes:
		if h.kind == "front":
			front = h
	var f: Transform3D = house.side(id, front.side_a)
	var at: Vector3 = f.affine_inverse() * (Vector3(front.mid, 0, front.at) if front.axis == "x" else Vector3(front.at, 0, front.mid))
	rug(id, f * Vector3(at.x, 0, 0.55), Vector2(0.9, 0.55), f.basis.get_euler().y)
	# hooks with coats, keys
	var k = nook(id, 1.0, 0.24, 1.9)
	if k:
		b.base = k.t
		var wood := J.stuff("wood/oak_veneer_05_diff", 1.0)
		b.box(wood, Vector3(0, 1.66, 0.012), Vector3(1.0, 0.11, 0.024), 0.004)
		for i in 5:
			var x := (i - 2) * 0.2
			b.tube(J.paint(Color("2a2a2c"), 0.4, 0.6), [Vector3(x, 1.66, 0.02), Vector3(x, 1.65, 0.075), Vector3(x, 1.685, 0.085)], 0.006, 6)
		var cols := [Color("5a6b52"), Color("b5543c"), Color("2f4358"), Color("c9a45a"), Color("7a4b58")]
		for i in [0, 1, 3]:
			var x: float = (i - 2) * 0.2
			var c := J.stuff("fabric/hessian_230_diff", 0.4, cols[r.randi() % cols.size()])
			b.tube(c, [Vector3(x, 1.64, 0.06), Vector3(x, 1.55, 0.075), Vector3(x + 0.01, 1.2, 0.09), Vector3(x, 0.86, 0.1)], [0.03, 0.085, 0.1, 0.125], 12)
			b.tube(c, [Vector3(x - 0.07, 1.5, 0.09), Vector3(x - 0.1, 1.2, 0.12), Vector3(x - 0.09, 1.0, 0.13)], [0.04, 0.042, 0.036], 8)
		b.base = Transform3D.IDENTITY
		hooks = k.t * Transform3D(Basis(), Vector3(0.4, 1.6, 0.085))
		hung[id].append([k.side, k.x - 0.5, k.x + 0.5, 0.8])
		_busy(id, k.t * Transform3D(Basis(), Vector3(0, 0, 0.12)), Vector2(0.5, 0.12))
		if J.seen:
			for i in 4:
				var s := _model(["boat_shoe/mens_asv_billfish_boat_shoe_in_dark_brown_leather_zdhvhxuei3w", "running_shoe/climacool_boat_breeze_ie6cyqsadwn"][i / 2])
				game.add_child(s)
				s.global_transform = k.t * Transform3D(Basis(UP, PI + rl.randf_range(-0.15, 0.15)), Vector3(-0.35 + i * 0.13 + (0.1 if i > 1 else 0.0), 0, 0.2))
	# the dock the robot wakes up in
	var d = nook(id, 0.8, 0.6, 1.9, {"front": 0.8})
	if d == null:
		d = nook(id, 0.62, 0.5, 1.9)
	if d:
		b.base = d.t
		var shell := J.paint(Color("e8eaec"), 0.35)
		var dark := J.paint(Color("22262b"), 0.5)
		b.box(dark, Vector3(0, 0.02, 0.3), Vector3(0.62, 0.04, 0.56), 0.012)
		b.box(shell, Vector3(0, 0.75, 0.035), Vector3(0.5, 1.46, 0.06), 0.02)
		b.box(dark, Vector3(0, 0.95, 0.07), Vector3(0.3, 0.7, 0.02), 0.01)
		b.box(J.shine(Color(0.2, 0.9, 1.0), 2.0), Vector3(0, 1.38, 0.067), Vector3(0.2, 0.02, 0.01), 0.004)
		b.box(J.shine(Color(0.2, 0.9, 1.0), 1.4), Vector3(0, 0.043, 0.55), Vector3(0.4, 0.004, 0.02), 0.002)
		b.base = Transform3D.IDENTITY
		hung[id].append([d.side, d.x - 0.35, d.x + 0.35, 0.0])
		dock = d.t * Transform3D(Basis(UP, PI), Vector3(0, 0.0, 0.42))
	else:
		var q := f * Vector3(at.x, 0, 0.7)
		dock = Transform3D(f.basis.rotated(UP, PI), Vector3(q.x, house.rooms[id].y, q.z))
	stand(id, _pick(["ultimatehomeinterior/drawer_4", "furniture/painted_wooden_nightstand"]), 0.78)
	for i in 4:
		_picture(id)


# ---- outside -----------------------------------------------------------------------------------------------------------
func outdoors() -> void:
	var h: Dictionary = plan.garden_door
	var out := Transform3D()
	var f: Transform3D = house.side(h.a, h.side_a)
	var mid := Vector3(h.mid, 0, h.at) if h.axis == "x" else Vector3(h.at, 0, h.mid)
	# z away from the house, x to the right when one looks at the house from outside... seen from the door looking out, x goes to the left
	out = Transform3D(f.basis.rotated(UP, PI), mid + f.basis * Vector3(0, 0, -0.2))
	garden.frame = out
	var x0 := -6.5
	var x1: float = plan.wide + 6.5
	var z0 := -8.0
	var z1: float = plan.deep + 5.0
	garden.rect = Rect2(x0, z0, x1 - x0, z1 - z0)
	# ground all round the house
	var hole := Rect2(-0.2, -0.2, plan.wide + 0.4, plan.deep + 0.4)
	for q in [Rect2(x0, z0, x1 - x0, hole.position.y - z0), Rect2(x0, hole.end.y, x1 - x0, z1 - hole.end.y), Rect2(x0, hole.position.y, hole.position.x - x0, hole.size.y), Rect2(hole.end.x, hole.position.y, x1 - hole.end.x, hole.size.y)]:
		_solid(Vector3(q.get_center().x, -0.27, q.get_center().y), Vector3(q.size.x, 0.5, q.size.y))
	if J.seen:
		var lawn := J.new()
		var g := J.stuff("grass/leafy_grass_diff", 2.6, Color(0.82, 0.92, 0.66))
		var far := 34.0
		for q in [Rect2(-far, -far, 2 * far + plan.wide, far + hole.position.y), Rect2(-far, hole.end.y, 2 * far + plan.wide, far), Rect2(-far, hole.position.y, far + hole.position.x, hole.size.y), Rect2(hole.end.x, hole.position.y, far, hole.size.y)]:
			var a: Vector2 = q.position
			var e: Vector2 = q.end
			lawn.plate(g, Vector3(a.x, -0.02, a.y), Vector3(e.x, -0.02, a.y), Vector3(e.x, -0.02, e.y), Vector3(a.x, -0.02, e.y))
		game.add_child(lawn.node())
	# a terrace before the door
	b.base = out
	var stone := J.stuff(_pick(["paving/patterned_brick_floor_diff", "paving/large_floor_tiles_02_diff", "stone_tiles/stone_tiles_02_diff", "wood/wood_planks_2"]), 1.8)
	b.box(stone, Vector3(0, -0.04, 1.55), Vector3(4.6, 0.08, 3.1), 0.01)
	b.base = Transform3D.IDENTITY
	# table and bench outside
	var side := 1.0 if r.randf() < 0.5 else -1.0
	var tab := out * Transform3D(Basis(), Vector3(side * 1.5, 0, 2.1))
	b.base = tab
	var white := J.paint(_pick([Color("efece4"), Color("3f5a4a"), Color("c96f4a"), Color("2f4a5c")]), 0.5)
	b.turned(white, Vector3.ZERO, [[0.0, 0.0], [0.2, 0.0], [0.2, 0.015], [0.03, 0.04], [0.024, 0.68], [0.1, 0.71]], 20)
	b.turned(white, Vector3.ZERO, [[0.0, 0.7], [0.42, 0.7], [0.43, 0.715], [0.42, 0.73], [0.0, 0.73]], 36)
	b.base = Transform3D.IDENTITY
	_solid(tab * Vector3(0, 0.71, 0), Vector3(0.78, 0.04, 0.78))
	_solid(tab * Vector3(0, 0.35, 0), Vector3(0.12, 0.7, 0.12))
	var c := chair("furniture/painted_wooden_chair_01", tab * Vector3(0, 0, 0.62), tab.basis.get_euler().y)
	var p := Place.new()
	p.label = "garden table"
	p.takes = ["plate", "cup"]
	p.wide = 0.18
	p.room = "garden"
	game.add_child(p)
	p.global_transform = tab * Transform3D(Basis(), Vector3(0, 0.735, 0.17))
	mat(p.global_transform, Color("d9b65c"))
	seats.append({"at": tab * Vector3(0, 0, 0.62), "yaw": tab.basis.get_euler().y, "room": "garden", "kind": "chair", "mat": p, "chair": c, "stand": tab * Vector3(-side * 0.75, 0, 0.35), "taken": false})
	garden.table = tab
	# the herb bed
	var bed := out * Transform3D(Basis(), Vector3(-side * 1.75, 0, 4.1))
	garden.herbs = bed
	b.base = bed
	var plank := J.stuff("wood/wood_planks", 1.4, Color(0.95, 0.85, 0.72))
	for s: float in [-1.0, 1.0]:
		b.box(plank, Vector3(0, 0.14, s * 0.4), Vector3(1.6, 0.28, 0.04), 0.006)
		b.box(plank, Vector3(s * 0.8, 0.14, 0), Vector3(0.04, 0.28, 0.8), 0.006)
	b.box(J.paint(Color("2f2118"), 1.0), Vector3(0, 0.11, 0), Vector3(1.56, 0.24, 0.76), 0.0)
	b.base = Transform3D.IDENTITY
	_solid(bed * Vector3(0, 0.13, 0), Vector3(1.64, 0.26, 0.84), bed.basis.get_euler().y)
	# the hen house
	var hens := out * Transform3D(Basis(), Vector3(side * 0.8, 0, 6.6))  # its front (-z) looks at the house
	garden.hens = hens
	var coop := _model("farmbuildings/chickencoop", 1.7)
	game.add_child(coop)
	coop.global_transform = hens
	var cz := Lib.size(coop)
	_solid(hens * Vector3(0, 0.5 * cz.y, 0), Vector3(cz.x * 0.8, cz.y, cz.z * 0.8), hens.basis.get_euler().y)
	garden.hen_size = cz
	if J.seen:
		_plants(hole, out)
		_facade(out)
	# the fence
	var fence: Color = _pick([Color("e9e6dc"), Color("8a7258")])
	for e in [[Vector3(x0, 0, z0), Vector3(x1, 0, z0)], [Vector3(x1, 0, z0), Vector3(x1, 0, z1)], [Vector3(x1, 0, z1), Vector3(x0, 0, z1)], [Vector3(x0, 0, z1), Vector3(x0, 0, z0)]]:
		var a: Vector3 = e[0]
		var d: Vector3 = e[1] - e[0]
		_solid(a + 0.5 * d + UP * 1.5, Vector3(d.length(), 3.4, 0.2), -atan2(d.z, d.x))
		if J.seen:
			var n := int(d.length() / 0.16)
			var post := J.paint(fence, 0.7)
			for i in n:
				var q := a + d * (i + 0.5) / n
				b.box(post, Transform3D(Basis(UP, -atan2(d.z, d.x)), q + UP * 0.52), Vector3(0.09, 1.04 + 0.04 * (i % 2), 0.02), 0.004)
			for y in [0.25, 0.8]:
				b.box(post, Transform3D(Basis(UP, -atan2(d.z, d.x)), a + 0.5 * d + UP * y), Vector3(d.length(), 0.07, 0.03), 0.004)


## The house from outside: a foot of stone, beams at the floors, shutters beside the windows, and something green that climbs.
func _facade(out: Transform3D) -> void:
	var stone := J.stuff("stone_tiles/stone_tiles_02_diff", 1.6, Color(0.86, 0.84, 0.8))
	var beam := J.stuff("wood/wood_planks", 1.6, _lpick([Color(0.62, 0.5, 0.42), Color(0.95, 0.9, 0.84), Color(0.5, 0.42, 0.38)]))
	var lid := J.paint(_lpick([Color("3f6b5c"), Color("35506b"), Color("8c3f34"), Color("5b6b3a"), Color("6d5a80"), Color("c9c2b0")]), 0.55)
	var sides := {"n": [Vector3(0, 0, 0), Vector3(plan.wide, 0, 0), Vector3(0, 0, -1)], "s": [Vector3(0, 0, plan.deep), Vector3(plan.wide, 0, plan.deep), Vector3(0, 0, 1)],
		"w": [Vector3(0, 0, 0), Vector3(0, 0, plan.deep), Vector3(-1, 0, 0)], "e": [Vector3(plan.wide, 0, 0), Vector3(plan.wide, 0, plan.deep), Vector3(1, 0, 0)]}
	for k: String in sides:
		var a: Vector3 = sides[k][0]
		var d: Vector3 = (sides[k][1] - a).normalized()
		var long: float = a.distance_to(sides[k][1])
		var n: Vector3 = sides[k][2]
		b.base = Transform3D(Basis(d, UP, n if d.cross(UP).dot(n) > 0.0 else -n), a + n * house.OUT)
		var z := 1.0 if d.cross(UP).dot(n) > 0.0 else -1.0  # outward
		var gaps := []  # [from, to, foot, head] of all openings in this wall
		for h in house.holes:
			if h.b == "" and h.side_a == k:
				var x: float = (h.mid - a.x) if h.axis == "x" else (h.mid - a.z)
				var y: float = house.levels[h.level]
				gaps.append([x - 0.5 * h.w, x + 0.5 * h.w, y + h.sill, y + h.head, h.kind])
		gaps.sort_custom(func(p, q): return p[0] < q[0])
		var from: float = -house.OUT
		for g in gaps + [[long + house.OUT, long + house.OUT, 0.0, 2.0, "end"]]:  # the foot, left out at the doors
			if g[2] < 0.3:
				if g[0] - from > 0.1:
					b.box(stone, Vector3(0.5 * (from + g[0]), 0.13, 0.025 * z), Vector3(g[0] - from, 0.36, 0.06), 0.012)
				from = g[1]
		for l in house.levels:
			if l < 0:
				continue
			var runs := []  # where this storey has a wall on this side
			for id in house.rooms:
				var m: Dictionary = house.rooms[id]
				if m.get("open_air", false) or m.id == "garden" or m.level > l or m.level < l and not (m.tall and m.level == l - 1):
					continue
				if absf((m.z0 if k == "n" else m.z1 if k == "s" else m.x0 if k == "w" else m.x1) - (a.z if k in ["n", "s"] else a.x)) < 0.05:
					runs.append([m.x0 - a.x, m.x1 - a.x] if k in ["n", "s"] else [m.z0 - a.z, m.z1 - a.z])
			runs.sort_custom(func(p, q): return p[0] < q[0])
			var merged := []
			for q in runs:
				if merged and q[0] < merged[-1][1] + 0.3:
					merged[-1][1] = maxf(merged[-1][1], q[1])
				else:
					merged.append(q)
			var y0: float = maxf(0.0, house.levels[l])
			var y1: float = house.levels[l] + house.rise
			for q in merged:
				b.box(beam, Vector3(0.5 * (q[0] + q[1]), y1 - 0.14, 0.02 * z), Vector3(q[1] - q[0] + 2.0 * house.OUT, 0.18, 0.06), 0.008)
				for s: float in [q[0] - house.OUT + 0.07, q[1] + house.OUT - 0.07]:
					b.box(beam, Vector3(s, 0.5 * (y0 + y1) - 0.02, 0.02 * z), Vector3(0.16, y1 - y0 - 0.04, 0.06), 0.008)
		for g in gaps:
			if g[4] != "window":
				continue
			var w := clampf(0.5 * (g[1] - g[0]), 0.26, 0.5)
			var tall: float = g[3] - g[2] + 0.06
			for s: float in [-1.0, 1.0]:
				var x: float = g[0] - 0.09 - 0.5 * w if s < 0 else g[1] + 0.09 + 0.5 * w
				if x - 0.5 * w < 0.0 or x + 0.5 * w > long or gaps.any(func(o): return o != g and x + 0.5 * w > o[0] - 0.05 and x - 0.5 * w < o[1] + 0.05 and o[3] > g[2] and o[2] < g[3]):
					continue
				b.box(lid, Vector3(x, 0.5 * (g[2] + g[3]), 0.02 * z), Vector3(w, tall, 0.03), 0.004)
				for q: float in [-1.0, 1.0]:
					b.box(lid, Vector3(x + q * (0.5 * w - 0.03), 0.5 * (g[2] + g[3]), 0.04 * z), Vector3(0.06, tall, 0.022), 0.004)
				var slats := int((tall - 0.14) / 0.085)
				for i in slats:
					b.box(lid, Transform3D(Basis(Vector3.RIGHT, 0.5 * z), Vector3(x, g[2] + 0.07 + (i + 0.5) * (tall - 0.2) / slats, 0.042 * z)), Vector3(w - 0.12, 0.07, 0.008), 0.0)
			b.box(stone, Vector3(0.5 * (g[0] + g[1]), g[2] - 0.035, 0.05 * z), Vector3(g[1] - g[0] + 0.14, 0.05, 0.14), 0.006)
		if n.dot(out.basis.z) > 0.9:  # the side of the garden: a lamp at the door, and what climbs up the wall
			for i in 40:
				var w := rl.randf_range(1.1, 1.5)
				var x := rl.randf_range(0.8, long - 0.8)
				if gaps.any(func(o): return x + 0.5 * w > o[0] - 0.55 and x - 0.5 * w < o[1] + 0.55):
					continue
				var v := _model(_lpick(["medieval_village_megakit/prop_vine1", "medieval_village_megakit/prop_vine2"]), 0.0)
				game.add_child(v)
				v.global_transform = Transform3D(Basis(UP.cross(n), UP, n), a + d * x + n * (house.OUT + 0.02))
				var size := Lib.size(v)
				v.scale = Vector3.ONE * (w / size.x) * Vector3(1, 1.1, 1)
				gaps.append([x - 0.5 * w, x + 0.5 * w, 0.0, 3.0, "green"])
				if gaps.filter(func(o): return o[4] == "green").size() > 3:
					break
	b.base = Transform3D.IDENTITY
	for g in house.gables:  # a little window under the roof
		if g.h < 1.3:
			continue
		var n: Vector3 = g.out
		b.base = Transform3D(Basis(UP.cross(n), UP, n), g.at + n * 0.01 + UP * 0.4 * g.h)
		var w := minf(0.95, 0.3 * g.h)
		b.box(J.paint(Color("26323d"), 0.12, 0.3), Vector3(0, 0, 0.0), Vector3(w, w, 0.03), 0.0)
		for s: float in [-1.0, 1.0]:
			b.box(J.paint(house.trim, 0.5), Vector3(s * 0.5 * w, 0, 0.02), Vector3(0.09, w + 0.09, 0.05), 0.006)
			b.box(J.paint(house.trim, 0.5), Vector3(0, s * 0.5 * w, 0.02), Vector3(w + 0.09, 0.09, 0.05), 0.006)
			b.box(lid, Vector3(s * (0.75 * w + 0.07), 0, 0.012), Vector3(0.45 * w, w + 0.06, 0.03), 0.004)
		b.box(J.paint(house.trim, 0.5), Vector3.ZERO, Vector3(0.035, w, 0.045), 0.0)
		b.box(J.paint(house.trim, 0.5), Vector3.ZERO, Vector3(w, 0.035, 0.045), 0.0)
	b.base = Transform3D.IDENTITY


func _plants(hole: Rect2, out: Transform3D) -> void:
	var q: Rect2 = garden.rect
	var trees := ["stylized_nature_megakit/commontree_1", "stylized_nature_megakit/commontree_2", "stylized_nature_megakit/commontree_3", "stylized_nature_megakit/commontree_4", "stylized_nature_megakit/commontree_5"]
	var bushes := ["stylized_nature_megakit/bush_common_flowers", "stylized_nature_megakit/bush_common_flowers", "bush/stylized_bush_50a50c35", "bush/hedge_f2006b1a"]
	var a := q.position
	var e := q.end
	var round_ := 2.0 * (q.size.x + q.size.y)
	var u := 0.0
	while u < round_:  # a hedge of bushes and trees behind the fence
		var p := Vector2.ZERO
		var v := u
		if v < q.size.x:
			p = Vector2(a.x + v, a.y - 1.0)
		elif v < q.size.x + q.size.y:
			p = Vector2(e.x + 1.0, a.y + v - q.size.x)
		elif v < 2.0 * q.size.x + q.size.y:
			p = Vector2(e.x - (v - q.size.x - q.size.y), e.y + 1.0)
		else:
			p = Vector2(a.x - 1.0, e.y - (v - 2.0 * q.size.x - q.size.y))
		var tree := rl.randf() < 0.3
		var n := _model(_lpick(trees) if tree else _lpick(bushes))
		game.add_child(n)
		n.position = Vector3(p.x + rl.randf_range(-0.4, 0.4), -0.03, p.y + rl.randf_range(-0.4, 0.4))
		n.rotation.y = rl.randf() * TAU
		n.scale = Vector3.ONE * (rl.randf_range(0.5, 0.72) if tree else rl.randf_range(0.85, 1.25))
		if tree:
			var far := (p - q.get_center()).normalized() * rl.randf_range(1.2, 2.6)
			n.position += Vector3(far.x, 0, far.y)
		u += 1.9 if tree else 1.7
	for row in 3:  # what grows in the bed
		var green: Color = [Color(0.23, 0.5, 0.15), Color(0.2, 0.46, 0.14), Color(0.3, 0.52, 0.2)][row]
		for i in 8:
			var at: Vector3 = garden.herbs * Vector3(-0.68 + i * 0.19 + rl.randfn(0, 0.015), 0.22, -0.26 + row * 0.2)
			for k in 10:
				var w := rl.randf() * TAU
				var h := rl.randf_range(0.07, 0.16)
				var lean := Vector3(cos(w), 0, sin(w)) * rl.randf_range(0.02, 0.075)
				var c := J.paint(green.lerp(Color(0.55, 0.7, 0.3), 0.15 * rl.randi_range(0, 3)), 0.7)
				b.tube(c, [at, at + lean * 0.5 + UP * h * 0.6, at + lean + UP * h], [0.0024, 0.0022, 0.0008], 4)
				if row > 0:
					for l in 3:
						b.box(c, Transform3D(Basis.from_euler(Vector3(rl.randf(), rl.randf() * 6.0, rl.randf())), at + lean * (0.4 + 0.3 * l) + UP * h * (0.5 + 0.25 * l)), Vector3(0.03, 0.0015, 0.022), 0.0)
	for i in 3:  # along the house
		var t := out * Vector3((-1.0 if i % 2 else 1.0) * (3.0 + i * 1.1), 0, 0.55)
		if q.grow(-1.0).has_point(Vector2(t.x, t.z)) and not hole.grow(0.2).has_point(Vector2(t.x, t.z)):
			var n := _model(_lpick(["stylized_nature_megakit/bush_common_flowers", "nature/pachira_aquatica_01_d"]))
			n.scale = Vector3.ONE * 0.6
			game.add_child(n)
			n.position = Vector3(t.x, -0.03, t.z)
			n.rotation.y = rl.randf() * TAU


## Everything built at the bench so far becomes one mesh.
func done() -> void:
	game.add_child(b.node())
