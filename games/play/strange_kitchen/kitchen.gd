extends RefCounted
## A fitted kitchen along the walls of one room: cupboards with doors, drawers, sink, stove, fridge, larder cupboard, wall cupboards, hood,
## worktops and tiles, now and then an island. All of it opens. A run is a stretch of wall; x goes along it to the right, z into the room.

const J := preload("res://play/strange_kitchen/joinery.gd")
const Cup := preload("res://play/strange_kitchen/cup.gd")
const Stove := preload("res://play/strange_kitchen/stove.gd")
const UP := Vector3.UP
const DEEP := 0.6
const TOP := 0.9
const SINKS := {"kitchen_fixtures/sink030": 0.18, "kitchen_fixtures/sink015": 0.17, "kitchen_fixtures/sink016": 0.17, "kitchen_fixtures/sink013": 0.19, "kitchen_fixtures/sink024": 0.14, "kitchen_fixtures/sink060": 0.24}
const HOODS := ["kitchen_fixtures/rangehood018", "kitchen_fixtures/rangehood026", "kitchen_fixtures/rangehood024", "kitchen_fixtures/rangehood017", "kitchen_fixtures/rangehood028", "kitchen_fixtures/rangehood025"]

var r: RandomNumberGenerator
var house
var id := ""
var game: Node3D
var cups := []
var stove: Node3D
var sink := {}  # at, spout
var fridge  # cup
var tops := []  # free places on worktops: {at, use}
var runs := []
var island := {}
var fronts := []  # [place to stand, what is there]
var look := {}
var hood_at := Vector3.ZERO
var note_at := Transform3D()


func _init(game_: Node3D, house_, id_: String, chance: RandomNumberGenerator) -> void:
	game = game_
	house = house_
	id = id_
	r = chance


func _pick(a: Array):
	return a[r.randi() % a.size()]


# ---- where things go -------------------------------------------------------------------------------------------------
## The longest stretch of a wall without doors.
func _stretch(s: String) -> Array:
	var best := [0.0, 0.0]
	var at := 0.0
	var l: float = house.long(id, s)
	for g in house.gaps(id, s) + [[l + 0.14, 0, {"kind": "door"}]]:
		if g[2].kind == "window":
			continue
		if g[0] - 0.14 - at > best[1] - best[0]:
			best = [at, g[0] - 0.14]
		at = g[1] + 0.14
	return best


func plan(easy: float) -> void:
	var sides := ["n", "e", "s", "w"]
	var free := {}
	for s in sides:
		free[s] = _stretch(s)
	var best := ""
	var worth := -1.0
	for s in sides:
		var l: float = free[s][1] - free[s][0]
		var w: float = l + (1.5 if house.outer(id, s) else 0.0) + r.randf() * 0.8
		if l > 3.0 and w > worth:
			worth = w
			best = s
	if best == "":
		best = "n"
	var m: Array = free[best]
	var i := sides.find(best)
	var right: String = sides[(i + 1) % 4]
	var left: String = sides[(i + 3) % 4]
	var second := ""
	var corner := ""
	for c in ([["right", right], ["left", left]] if r.randf() < 0.5 else [["left", left], ["right", right]]):
		var f: Array = free[c[1]]
		var touches: bool = (m[1] > house.long(id, best) - 0.05 and f[0] < 0.05) if c[0] == "right" else (m[0] < 0.05 and f[1] > house.long(id, c[1]) - 0.05)
		if touches and f[1] - f[0] > 2.0 and second == "":
			second = c[1]
			corner = c[0]
	var wide_stove: float = _pick([0.62, 0.62, 0.76, 0.9])
	var wide_fridge: float = _pick([0.62, 0.7, 0.8])
	var most := 4.6 if second else 6.2
	var one := {"side": best, "units": [], "corner": corner}
	var lm := minf(m[1] - m[0], most)
	var start: float = m[0]
	if corner == "right" or corner == "" and r.randf() < 0.5:
		start = m[1] - lm
	one.from = start
	one.to = start + lm
	var need := []  # on the main run, from the corner outwards
	if second:
		var f: Array = free[second]
		var ls := minf(f[1] - f[0], r.randf_range(2.7, 3.7))
		var two := {"side": second, "units": [], "corner": ""}
		if corner == "right":
			two.from = f[0] + 0.63
			two.to = f[0] + ls
		else:
			two.from = f[1] - ls
			two.to = f[1] - 0.63
		var room_for: float = two.to - two.from
		var units := []
		if room_for >= 0.45 + wide_stove + 0.4 + wide_fridge:
			units = _spread(room_for, [["stove", wide_stove], ["fridge", wide_fridge]], 0.45, true)
			need = [["sink", 0.84]]
		else:
			units = _spread(room_for, [["fridge", wide_fridge]], 0.3, true)
			need = [["stove", wide_stove], ["sink", 0.84]] if r.randf() < 0.5 else [["sink", 0.84], ["stove", wide_stove]]
		if corner == "left":  # its corner is at the right end
			units.reverse()
		two.units = units
		var blind := [["blind", 1.06]]
		var rest := _spread(lm - 1.06, need + ([["tall", 0.6]] if lm > 4.0 + (0.6 if need.size() > 1 else 0.0) else []), 0.42, lm > 4.0)
		one.units = blind + rest
		if corner == "right":
			one.units.reverse()
		runs = [one, two]
	else:
		need = [["sink", 0.84], ["stove", wide_stove]] if r.randf() < 0.5 else [["stove", wide_stove], ["sink", 0.84]]
		var u := _spread(lm, [["fridge", wide_fridge]] + need + ([["tall", 0.6]] if lm > 4.9 else []), 0.42, lm > 4.9, true)
		if r.randf() < 0.5:
			u.reverse()
		one.units = u
		runs = [one]
	# the window belongs over the sink
	for q in runs:
		var x: float = q.from
		for u in q.units:
			u.append(x)
			if u[0] == "sink" and house.outer(id, q.side):
				var w := r.randf_range(1.15, 1.6)
				house.window(id, q.side, clampf(x + 0.5 * u[1], q.from + 0.3 + 0.5 * w - 0.3, house.long(id, q.side) - 0.5 * w - 0.15), w, 1.1, 2.12)
			x += u[1]
	for q in runs:
		_mark(house.side(id, q.side), q.from, q.to, DEEP + 0.03)
	_island(second == "" or r.randf() < 0.25 * (1.0 + easy))


func _mark(f: Transform3D, a: float, b: float, deep: float, back := 0.0) -> void:
	var p := f * Vector3(a, 0, back)
	var q := f * Vector3(b, 0, back + deep)
	house.rooms[id].busy.append(Rect2(minf(p.x, q.x), minf(p.z, q.z), absf(p.x - q.x), absf(p.z - q.z)))


## Units in this order with cupboards between them, all along `long` metres.
func _spread(long: float, must: Array, least: float, last_at_end := false, first_at_start := false) -> Array:
	var sum := 0.0
	for u in must:
		sum += u[1]
	var gaps := must.size() + 1 - int(last_at_end) - int(first_at_start)
	var rest := maxf(0.0, long - sum)
	var share := []
	var all := 0.0
	for i in gaps:
		var w := r.randf_range(0.7, 1.4)
		share.append(w)
		all += w
	for i in gaps:
		share[i] = least + (rest - least * gaps) * share[i] / all if rest > least * gaps else rest / gaps
	var out := []
	var k := 0
	for i in must.size() + 1:
		if not (i == 0 and first_at_start or i == must.size() and last_at_end):
			out += _fill(share[k])
			k += 1
		if i < must.size():
			out.append(must[i].duplicate())
	return out


func _fill(l: float) -> Array:
	if l < 0.05:
		return []
	if l < 0.28:
		return [["blank", l]]
	var n := ceili(l / 0.92)
	if l / n > 0.62 and r.randf() < 0.55:
		n += 1
	var out := []
	for i in n:
		out.append(["drawers" if r.randf() < 0.36 and l / n < 0.85 else "base", l / n])
	return out


func _island(wanted: bool) -> void:
	if not wanted:
		return
	var q: Dictionary = runs[0]
	var f: Transform3D = house.side(id, q.side)
	var m: Dictionary = house.rooms[id]
	var deep: float = (m.z1 - m.z0) if q.side in ["n", "s"] else (m.x1 - m.x0)
	if deep < 4.3:
		return
	var w := r.randf_range(1.35, 1.9)
	var lo := 1.05 + 0.5 * w + (0.63 if q.corner == "left" else 0.0)
	var hi: float = house.long(id, q.side) - 1.05 - 0.5 * w - (0.63 if q.corner == "right" else 0.0)
	if hi < lo:
		return
	var mid := clampf(0.5 * (q.from + q.to) + r.randf_range(-0.4, 0.4), lo, hi)
	island = {"side": q.side, "x": mid - 0.5 * w, "w": w, "z": DEEP + 1.18, "deep": 0.82}
	_mark(f, island.x, island.x + w, 0.86, island.z)


# ---- how it looks ------------------------------------------------------------------------------------------------------
func style() -> void:
	var wood := r.randf() < 0.32
	var c: Color = _pick([Color("e9e6dc"), Color("f1efe9"), Color("9db3a0"), Color("5f7f86"), Color("34495a"), Color("c9b48f"), Color("b9c4c4"), Color("7d8f6c"), Color("d9c7b4"), Color("8a4b3c"), Color("d7dfe2"), Color("e3d3a4"), Color("4f5a52")])
	var grain: String = _pick(["wood/oak_veneer_05_diff", "wood/walnut_veneer_02_diff", "wood/wood_grain_2", "wood/bamboo"])
	look.front = J.stuff(grain, 1.0, Color(0.95, 0.9, 0.85)) if wood else J.paint(c, 0.42)
	look.upper = look.front if wood or r.randf() < 0.6 else J.paint(_pick([Color("f1efe9"), Color("e9e6dc")]), 0.42)
	look.wood = wood
	look.shape = _pick(["shaker", "shaker", "slab", "raised", "groove"])
	look.pull = _pick(["bar", "bar", "knob", "cup", "bow"])
	look.metal = _pick([J.paint(Color("c9a24e"), 0.28, 0.95), J.paint(Color("22252a"), 0.45, 0.6), J.paint(Color("b9bdc2"), 0.25, 0.95), J.paint(Color("8a5a38"), 0.35, 0.8)])
	look.inner = J.paint(Color("ece7dc"), 0.6) if r.randf() < 0.6 else J.stuff("wood/white_maple_veneer_diff", 1.0)
	look.kick = J.paint(Color("2b2a28"), 0.7)
	look.top = _pick([J.stuff("marble/marble_2", 1.6, Color.WHITE, 0.22), J.stuff("marble/darker_marble", 1.8, Color(1.3, 1.3, 1.35), 0.2), J.stuff("wood/warm_wood_grain", 1.4, Color(1.0, 0.92, 0.85), 0.42), J.stuff("wood/wood_grain_2", 1.4, Color.WHITE, 0.42),
		J.stuff("marble/granite_2", 1.2, Color.WHITE, 0.25), J.stuff("marble/granite", 1.2, Color(0.95, 0.9, 0.85), 0.25), J.stuff("marble/dark_marble", 1.6, Color(1.1, 1.1, 1.1), 0.22), J.stuff("wood/oak_veneer_05_diff", 1.2, Color.WHITE, 0.45)])
	look.splash = _pick([["home/white_square_tiles", 1.6, Color.WHITE], ["home/white_tiles", 1.4, Color(0.95, 0.97, 0.95)], ["home/blue_ceramic", 1.5, Color(1.2, 1.2, 1.2)], ["home/flower_ceramic", 1.0, Color.WHITE], ["home/orange_square_tiles", 1.5, Color(1.0, 0.95, 0.9)], ["blue_floor_tiles_01/blue_floor_tiles_01_diff", 1.2, Color.WHITE], ["home/blue_dots", 1.3, Color.WHITE], ["home/white_square_tiles", 1.2, Color(0.72, 0.82, 0.74)], ["marble/marble_2", 1.6, Color.WHITE], ["home/white_tiles", 1.4, Color(0.62, 0.72, 0.8)]])
	look.enamel = _pick([Color("e8e8e4"), Color("b9bcc0"), Color("26282b"), Color("a9443a"), Color("d8d2b8"), Color("6c8f99"), Color("b9bcc0")])


# ---- building ------------------------------------------------------------------------------------------------------------
var b := J.new()
var body: StaticBody3D


func raise() -> void:
	body = StaticBody3D.new()
	body.name = "Kitchen"
	game.add_child(body)
	for q in runs:
		var f: Transform3D = house.side(id, q.side)
		var x: float = q.from
		for u in q.units:
			_unit(f * Transform3D(Basis(), Vector3(u[2], 0, 0)), u[0], u[1], q)
			x = u[2] + u[1]
		_tops(f, q)
		_wall_cups(f, q)
	if island:
		_raise_island()
	game.add_child(b.node())


func _solid(t: Transform3D, mid: Vector3, size: Vector3) -> void:
	var c := CollisionShape3D.new()
	var s := BoxShape3D.new()
	s.size = size
	c.shape = s
	c.transform = t * Transform3D(Basis(), mid)
	body.add_child(c)


func _stand(t: Transform3D, x: float, what: String, z := DEEP + 0.42) -> void:
	fronts.append([t * Vector3(x, 0, z), what])


func _unit(t: Transform3D, kind: String, w: float, run: Dictionary) -> void:
	b.base = t
	match kind:
		"base", "blind", "sink", "blank":
			_carcass(w, 0.1, 0.77, DEEP - 0.02, 1 if kind != "sink" else 0)
			b.box(look.kick, Vector3(0.5 * w, 0.05, 0.27), Vector3(w, 0.1, 0.52), 0.0)
			_solid(t, Vector3(0.5 * w, 0.45, 0.5 * DEEP), Vector3(w, 0.9, DEEP))
			if kind == "blank":
				b.box(look.front, Vector3(0.5 * w, 0.485, DEEP - 0.012), Vector3(w, 0.76, 0.02))
			elif kind == "blind":
				# the part that lies behind the other run stays closed
				var at_left: bool = run.corner == "left"
				var x0 := 0.64 if at_left else 0.0
				b.box(look.front, Vector3(0.31 if at_left else w - 0.31, 0.485, DEEP - 0.012), Vector3(0.62, 0.76, 0.02))
				_cup(t * Transform3D(Basis(), Vector3(x0, 0, 0)), "base", 0.42, 0.1, 0.77, "corner cupboard")
			else:
				_cup(t, "base", w, 0.1, 0.77, "cupboard" if kind == "base" else "cupboard under the sink")
			if kind == "sink":
				_sink(t, w)
		"drawers":
			b.box(look.kick, Vector3(0.5 * w, 0.05, 0.27), Vector3(w, 0.1, 0.52), 0.0)
			_carcass(w, 0.1, 0.77, DEEP - 0.02, 0)
			_solid(t, Vector3(0.5 * w, 0.45, 0.5 * DEEP), Vector3(w, 0.9, DEEP))
			var n: int = _pick([3, 3, 4])
			var y := 0.1
			var hs := [0.17] if n == 3 else [0.17, 0.17]
			var left := 0.77 - 0.17 * hs.size()
			while hs.size() < n:
				hs.append(left / (n - (1 if n == 3 else 2)))
			hs.reverse()
			for k in n:
				_drawer(t, w, y, hs[k], ["bottom drawer", "drawer", "drawer", "top drawer"][0 if k == 0 else 3 if k == n - 1 else 1])
				y += hs[k]
		"fridge":
			_fridge(t, w)
		"tall":
			b.box(look.kick, Vector3(0.5 * w, 0.05, 0.27), Vector3(w, 0.1, 0.52), 0.0)
			_carcass(w, 0.1, 2.05, DEEP - 0.02, 4)
			_solid(t, Vector3(0.5 * w, 1.08, 0.5 * DEEP), Vector3(w, 2.16, DEEP))
			_cup(t, "tall", w, 0.1, 2.05, "tall cupboard")
		"stove":
			stove = Stove.new()
			stove.setup(w, look, r)
			game.add_child(stove)
			stove.global_transform = t
			_solid(t, Vector3(0.5 * w, 0.45, 0.5 * DEEP), Vector3(w, 0.9, DEEP))
			cups.append(stove.oven)
			hood_at = t * Vector3(0.5 * w, 1.62, 0.0)
			_stand(t, 0.5 * w, "stove")
			var ids := HOODS.duplicate()
			var hood := Lib.make(_pick(ids))
			var z := Lib.size(hood)
			var k: float = minf((w + 0.06) / z.x, 0.95 / z.y)
			var again: String = hood.get_meta("lib")
			hood.free()
			hood = Lib.make(again, z.y * k)
			z = Lib.size(hood)
			game.add_child(hood)
			hood.global_transform = t * Transform3D(Basis(UP, PI), Vector3(0.5 * w, 1.58, 0.5 * z.z + 0.005))
	b.base = Transform3D.IDENTITY
	if kind in ["base", "sink", "drawers", "tall", "fridge"]:
		_stand(t, 0.5 * w, kind)


func _carcass(w: float, y: float, h: float, deep: float, shelves: int) -> void:
	var m: Material = look.inner
	for x in [0.009, w - 0.009]:
		b.box(m, Vector3(x, y + 0.5 * h, 0.5 * deep), Vector3(0.018, h, deep), 0.0)
	b.box(m, Vector3(0.5 * w, y + 0.009, 0.5 * deep), Vector3(w, 0.018, deep), 0.0)
	b.box(m, Vector3(0.5 * w, y + h - 0.009, 0.5 * deep), Vector3(w, 0.018, deep), 0.0)
	b.box(m, Vector3(0.5 * w, y + 0.5 * h, 0.005), Vector3(w, h, 0.01), 0.0)
	for i in shelves:
		b.box(m, Vector3(0.5 * w, y + h * (i + 1) / (shelves + 1), 0.5 * deep - 0.03), Vector3(w - 0.03, 0.018, deep - 0.08), 0.002)


## One front: frame, panel, handle. Its origin is at its lower corner on the hinge side; x runs away from the hinge.
func _front(m: Material, w: float, h: float, hinge: float, handle: String, glass := false) -> Node3D:
	var n := Node3D.new()
	if not J.seen:
		return n
	var q := J.new()
	q.grain = look.wood
	var g := 0.0025
	var ww := w - 2.0 * g
	var hh := h - 2.0 * g
	var c := Vector3(hinge * 0.5 * w, 0.5 * h, 0.0)
	var shape: String = look.shape if h > 0.2 else "slab"
	if glass:
		shape = "glass"
	if shape == "slab":
		q.box(m, c, Vector3(ww, hh, 0.02), 0.003)
	elif shape == "groove":
		q.box(m, c - Vector3(0, 0, 0.004), Vector3(ww, hh, 0.014), 0.002)
		var k := maxi(3, roundi(ww / 0.07))
		for i in k:
			q.box(m, c + Vector3(-0.5 * ww + (i + 0.5) * ww / k, 0, 0.005), Vector3(ww / k - 0.004, hh, 0.01), 0.003)
	else:
		var f := minf(0.062, 0.24 * minf(ww, hh))
		for s: float in [-1.0, 1.0]:
			q.box(m, c + Vector3(s * (0.5 * ww - 0.5 * f), 0, 0), Vector3(f, hh, 0.022), 0.003)
			q.grain = false
			q.box(m, c + Vector3(0, s * (0.5 * hh - 0.5 * f), 0), Vector3(ww - 2.0 * f, f, 0.022), 0.003)
			q.grain = look.wood
		if shape == "glass":
			var e := Vector2(0.5 * ww - f, 0.5 * hh - f)
			q.plate(J.pane(Color(0.85, 0.93, 0.95, 0.16)), c + Vector3(-e.x, e.y, 0), c + Vector3(e.x, e.y, 0), c + Vector3(e.x, -e.y, 0), c + Vector3(-e.x, -e.y, 0))
			q.box(m, c, Vector3(0.018, hh - f, 0.016), 0.003)
			q.box(m, c, Vector3(ww - f, 0.018, 0.016), 0.003)
		else:
			q.box(m, c - Vector3(0, 0, 0.006), Vector3(ww - 2.0 * f + 0.002, hh - 2.0 * f + 0.002, 0.01), 0.0)
			if shape == "raised":
				q.box(m, c - Vector3(0, 0, 0.002), Vector3(ww - 2.9 * f, hh - 2.9 * f, 0.016), 0.012)
	q.grain = false
	var far := hinge * (w - 0.045)
	match handle:
		"high": _pull(q, Vector3(far, h - 0.12, 0.011), false)
		"low": _pull(q, Vector3(far, 0.12, 0.011), false)
		"mid": _pull(q, Vector3(far, 0.5 * h, 0.011), false)
		"drawer": _pull(q, Vector3(hinge * 0.5 * w, 0.5 * h if h < 0.2 else h - 0.09, 0.011), true)
	n.add_child(q.node())
	return n


func _pull(q, at: Vector3, flat: bool) -> void:
	var m: Material = look.metal
	var way := Vector3.RIGHT if flat else Vector3.UP
	var o := Vector3(0, 0, 1)
	match look.pull:
		"bar":
			var l := 0.075
			q.tube(m, [at + way * -l + o * 0.03, at + way * l + o * 0.03], 0.0055, 8)
			for s: float in [-1.0, 1.0]:
				q.tube(m, [at + way * s * (l - 0.02), at + way * s * (l - 0.02) + o * 0.03], 0.0045, 6)
		"knob":
			q.turned(m, Transform3D(Basis(Vector3.RIGHT, PI / 2), at), [[0.007, 0.0], [0.006, 0.012], [0.015, 0.018], [0.0165, 0.025], [0.012, 0.031], [0.0, 0.032]], 14)
		"cup":
			q.tube(m, [at + way * -0.045 + o * 0.004, at + way * -0.03 + o * 0.022, at + o * 0.027, at + way * 0.03 + o * 0.022, at + way * 0.045 + o * 0.004], [0.007, 0.011, 0.012, 0.011, 0.007], 8)
		_:
			q.tube(m, [at + way * -0.06, at + way * -0.052 + o * 0.022, at + way * -0.02 + o * 0.032, at + way * 0.02 + o * 0.032, at + way * 0.052 + o * 0.022, at + way * 0.06], 0.005, 8)


## A cupboard behind one or two doors.
func _cup(t: Transform3D, kind: String, w: float, y: float, h: float, label: String, deep := DEEP, glass := false) -> Node3D:
	var c := Cup.new()
	c.label = label
	c.kind = kind
	c.wide = w
	c.high = h
	c.room = id
	game.add_child(c)
	c.global_transform = t
	c.front = Vector3(0.5 * w, y + 0.5 * h if kind != "tall" else 1.15, deep)
	var m: Material = look.upper if kind == "wall" else look.front
	var where := "low" if kind == "wall" else "high" if kind == "base" else "mid"
	var two := w > 0.62
	for i in (2 if two else 1):
		var hinge := (1.0 if i == 0 else -1.0) if two else (1.0 if r.randf() < 0.5 else -1.0)
		var lw := w * (0.5 if two else 1.0)
		var leaf := _front(m, lw, h, hinge, where, glass)
		c.add_child(leaf)
		leaf.position = Vector3(0.0 if hinge > 0 else w, y, deep - 0.011)
		c.leaves.append({"node": leaf, "way": -hinge, "most": r.randf_range(1.75, 2.1), "flap": false, "grip": Vector3(hinge * (lw - 0.045), h * (0.15 if where == "low" else 0.85 if where == "high" else 0.5), 0.03)})
	var floors := {"base": [y + 0.02, y + 0.5 * h + 0.012], "wall": [y + 0.02, y + 0.5 * h + 0.012], "tall": [0.92, 1.33, 0.51, 0.12, 1.74]}[kind] as Array
	if label.contains("sink"):
		floors = [y + 0.02]
	var n := maxi(1, int((w - 0.1) / 0.24))
	for f in floors:
		for k in n:
			c.shelf.append([Vector3(0.06 + (k + 0.5) * (w - 0.12) / n, f, deep - (0.2 if kind != "wall" else 0.17)), false])
	cups.append(c)
	return c


func _drawer(t: Transform3D, w: float, y: float, h: float, label: String, deep := DEEP) -> void:
	var c := Cup.new()
	c.label = label
	c.kind = "drawer"
	c.wide = w
	c.high = h
	c.room = id
	c.most = 0.4
	game.add_child(c)
	c.global_transform = t
	c.box = Node3D.new()
	c.add_child(c.box)
	c.front = Vector3(0.5 * w, y + 0.5 * h, deep)
	var f := _front(look.front, w, h, 1.0, "drawer")
	f.position = Vector3(0, y, deep - 0.011)
	c.box.add_child(f)
	var q := J.new()
	var m: Material = look.inner
	var dh := minf(h - 0.045, 0.16)
	var z0 := deep - 0.5
	q.box(m, Vector3(0.5 * w, y + 0.018, 0.5 * (z0 + deep) - 0.02), Vector3(w - 0.05, 0.01, 0.46), 0.0)
	for x in [0.03, w - 0.03]:
		q.box(m, Vector3(x, y + 0.02 + 0.5 * dh, 0.5 * (z0 + deep) - 0.02), Vector3(0.012, dh, 0.46), 0.002)
	q.box(m, Vector3(0.5 * w, y + 0.02 + 0.5 * dh, z0), Vector3(w - 0.05, dh, 0.012), 0.002)
	c.box.add_child(q.node())
	var n := maxi(1, int((w - 0.08) / 0.17))
	for row in 2:
		for k in n:
			c.shelf.append([Vector3(0.05 + (k + 0.5) * (w - 0.1) / n, y + 0.026, deep - 0.13 - 0.2 * row), false])
	cups.append(c)


func _fridge(t: Transform3D, w: float) -> void:
	var h := 1.86
	var skin := J.paint(look.enamel, 0.32, 0.0) if look.enamel != Color("b9bcc0") else J.stuff("home/steel-brushed", 0.8, Color(0.9, 0.92, 0.95))
	var white := J.paint(Color("f3f5f5"), 0.35)
	var y0 := 0.62
	for x in [0.02, w - 0.02]:
		b.box(skin, Vector3(x, 0.5 * h + 0.03, 0.3), Vector3(0.04, h - 0.06, 0.58), 0.008)
	b.box(skin, Vector3(0.5 * w, h - 0.02, 0.3), Vector3(w, 0.05, 0.58), 0.008)
	b.box(skin, Vector3(0.5 * w, 0.06, 0.3), Vector3(w, 0.06, 0.56), 0.004)
	b.box(white, Vector3(0.5 * w, 0.5 * h, 0.04), Vector3(w - 0.06, h - 0.1, 0.03), 0.0)
	b.box(white, Vector3(0.5 * w, y0 - 0.02, 0.3), Vector3(w - 0.06, 0.05, 0.56), 0.0)
	for x in [0.045, w - 0.045]:
		b.box(white, Vector3(x, 0.5 * (y0 + h), 0.3), Vector3(0.012, h - y0 - 0.06, 0.55), 0.0)
	var glass := J.pane(Color(0.75, 0.88, 0.9, 0.35))
	for y: float in [0.98, 1.28, 1.56]:
		b.box(glass, Vector3(0.5 * w, y, 0.29), Vector3(w - 0.1, 0.008, 0.42), 0.0)
		b.box(white, Vector3(0.5 * w, y, 0.5), Vector3(w - 0.1, 0.018, 0.012), 0.002)
	b.box(J.pane(Color(0.8, 0.9, 0.92, 0.3)), Vector3(0.5 * w, 0.75, 0.5), Vector3(w - 0.12, 0.2, 0.01), 0.0)
	_solid(t, Vector3(0.5 * w, 0.5 * h, 0.3), Vector3(w, h, 0.6))
	var c := Cup.new()
	c.label = "fridge"
	c.kind = "fridge"
	c.wide = w
	c.high = h - y0
	c.room = id
	c.stiff = 22.0
	game.add_child(c)
	c.global_transform = t
	c.front = Vector3(0.5 * w, 1.24, 0.62)
	var hinge := 1.0 if r.randf() < 0.5 else -1.0
	var leaf := Node3D.new()
	var q := J.new()
	var dh := h - y0 - 0.01
	q.box(skin, Vector3(hinge * 0.5 * w, 0.5 * dh, 0.03), Vector3(w - 0.006, dh, 0.055), 0.012)
	q.box(white, Vector3(hinge * 0.5 * w, 0.5 * dh, -0.002), Vector3(w - 0.07, dh - 0.07, 0.012), 0.004)
	for y: float in [0.1, 0.5, 0.86]:
		q.box(white, Vector3(hinge * 0.5 * w, y, -0.05), Vector3(w - 0.13, 0.012, 0.1), 0.002)
		q.box(J.pane(Color(0.85, 0.93, 0.95, 0.4)), Vector3(hinge * 0.5 * w, y + 0.045, -0.1), Vector3(w - 0.13, 0.09, 0.006), 0.0)
	var gx := hinge * (w - 0.055)
	q.tube(J.paint(Color("c4c8cc"), 0.22, 0.95), [Vector3(gx, 0.18, 0.058), Vector3(gx, 0.2, 0.1), Vector3(gx, 0.78, 0.1), Vector3(gx, 0.8, 0.058)], 0.011, 10)
	leaf.add_child(q.node())
	c.add_child(leaf)
	leaf.position = Vector3(0.0 if hinge > 0 else w, y0, 0.585)
	c.leaves.append({"node": leaf, "way": -hinge, "most": 1.9, "flap": false, "grip": Vector3(gx, 0.5, 0.08)})
	var n := maxi(2, int((w - 0.1) / 0.21))
	for y: float in [1.29, 0.99, 1.57, 0.66]:
		for k in n:
			c.shelf.append([Vector3(0.07 + (k + 0.5) * (w - 0.14) / n, y, 0.36), false])
	var l := OmniLight3D.new()
	l.light_color = Color("eaf4ff")
	l.light_energy = 0.7
	l.omni_range = 1.3
	c.add_child(l)
	l.position = Vector3(0.5 * w, 1.66, 0.42)
	l.visible = false
	c.lamp = l
	cups.append(c)
	fridge = c
	# the freezer below is a drawer
	var z := Cup.new()
	z.label = "freezer drawer"
	z.kind = "freezer"
	z.wide = w
	z.high = 0.5
	z.room = id
	z.most = 0.36
	game.add_child(z)
	z.global_transform = t
	z.box = Node3D.new()
	z.add_child(z.box)
	z.front = Vector3(0.5 * w, 0.36, 0.62)
	q = J.new()
	q.box(skin, Vector3(0.5 * w, 0.35, 0.615), Vector3(w - 0.006, 0.5, 0.055), 0.012)
	q.tube(J.paint(Color("c4c8cc"), 0.22, 0.95), [Vector3(0.14, 0.53, 0.643), Vector3(0.15, 0.53, 0.685), Vector3(w - 0.15, 0.53, 0.685), Vector3(w - 0.14, 0.53, 0.643)], 0.011, 10)
	q.box(white, Vector3(0.5 * w, 0.14, 0.36), Vector3(w - 0.12, 0.012, 0.44), 0.0)
	for x in [0.065, w - 0.065]:
		q.box(white, Vector3(x, 0.26, 0.36), Vector3(0.012, 0.24, 0.44), 0.0)
	z.box.add_child(q.node())
	for k in n:
		z.shelf.append([Vector3(0.09 + (k + 0.5) * (w - 0.18) / n, 0.15, 0.46), false])
	cups.append(z)
	note_at = t * Transform3D(Basis(), Vector3(0.5 * w + 0.02 * hinge, 1.42, 0.6485))
	note_at = note_at.rotated_local(Vector3(0, 0, 1), r.randf_range(-0.06, 0.06))


func _sink(t: Transform3D, w: float) -> void:
	var id_: String = _pick(SINKS.keys())
	var n := Lib.make(id_)
	var z := Lib.size(n)
	game.add_child(n)
	var rim: float = SINKS[id_]
	n.global_transform = t * Transform3D(Basis(UP, PI), Vector3(0.5 * w, TOP - rim + 0.004, 0.31))
	sink = {"at": t * Vector3(0.5 * w, TOP - 0.02, 0.33), "size": Vector2(z.x, z.z), "t": t, "x": 0.5 * w}


func _tops(f: Transform3D, q: Dictionary) -> void:
	b.base = f
	var m: Material = look.top
	var y := TOP - 0.018
	var x0 := INF
	var tiles := J.stuff(look.splash[0], look.splash[1], look.splash[2], 0.3)
	var last: Array = q.units[-1]
	var spans := []  # neighbours become one board
	var over := func(a: float, c: float) -> void:
		if c - a > 0.01:
			if spans and absf(spans[-1][1] - a) < 0.004:
				spans[-1][1] = c
			else:
				spans.append([a, c])
	for u in q.units:
		var a: float = u[2]
		var e: float = u[2] + u[1]
		match u[0]:
			"fridge", "tall", "stove":
				if u[0] == "stove":
					b.plate(tiles, Vector3(a, 1.62, 0.004), Vector3(e, 1.62, 0.004), Vector3(e, TOP - 0.02, 0.004), Vector3(a, TOP - 0.02, 0.004))
			"sink":
				var c := 0.5 * (a + e)
				var hx: float = 0.5 * sink.size.x - 0.02
				var hz: float = 0.5 * sink.size.y - 0.02
				over.call(a, c - hx)
				over.call(c + hx, e)
				b.box(m, Vector3(c, y, 0.5 * (0.31 - hz)), Vector3(2.0 * hx, 0.036, 0.31 - hz), 0.0)
				b.box(m, Vector3(c, y, 0.5 * (0.31 + hz + DEEP + 0.025)), Vector3(2.0 * hx, 0.036, DEEP + 0.025 - 0.31 - hz), 0.004)
				b.plate(tiles, Vector3(a, 1.45, 0.004), Vector3(e, 1.45, 0.004), Vector3(e, TOP, 0.004), Vector3(a, TOP, 0.004))
			_:
				over.call(a, e)
				b.plate(tiles, Vector3(a, 1.45, 0.004), Vector3(e, 1.45, 0.004), Vector3(e, TOP, 0.004), Vector3(a, TOP, 0.004))
				var cut: float = 0.0
				if u[0] == "blind":
					cut = 0.5
				var from: float = a + (cut if q.corner == "left" else 0.0)
				var to: float = e - (cut if q.corner == "right" else 0.0)
				var k := maxi(1, int((to - from) / 0.29))
				for i in k:
					tops.append({"at": f * Vector3(from + (i + 0.5) * (to - from) / k, TOP, 0.4), "back": f * Vector3(from + (i + 0.5) * (to - from) / k, TOP, 0.16), "yaw": f.basis.get_euler().y, "use": ""})
				if u[0] == "blind":
					var cx: float = a + 0.27 if q.corner == "left" else e - 0.27
					tops.append({"at": f * Vector3(cx, TOP, 0.27), "back": f * Vector3(cx, TOP, 0.27), "yaw": f.basis.get_euler().y + (0.78 if q.corner == "left" else -0.78), "use": "corner"})
	for z in spans:
		var l: float = z[0] - (0.012 if absf(z[0] - q.from) < 0.01 and z[0] > 0.05 else 0.0)
		b.box(m, Vector3(0.5 * (l + z[1]), y, 0.5 * (DEEP + 0.025)), Vector3(z[1] - l, 0.036, DEEP + 0.025), 0.005)
	b.base = Transform3D.IDENTITY


## Cupboards on the wall where no window, hood or tall thing is.
func _wall_cups(f: Transform3D, q: Dictionary) -> void:
	var gaps: Array = house.gaps(id, q.side).filter(func(g): return g[2].kind == "window")
	var y := 1.45
	var h := 0.72
	var deep := 0.34
	var shelf := r.randf() < 0.3  # some have open boards instead
	for u in q.units:
		if u[0] in ["fridge", "tall", "stove", "blank"]:
			continue
		var a: float = u[2] + (0.36 if u[0] == "blind" and q.corner == "left" else 0.0)
		var e: float = u[2] + u[1] - (0.36 if u[0] == "blind" and q.corner == "right" else 0.0)
		if gaps.any(func(g): return g[0] - 0.09 < e and g[1] + 0.09 > a):
			for g in gaps:  # what is left beside the window
				if g[0] - 0.09 < e and g[1] + 0.09 > a:
					if g[0] - 0.09 - a > 0.34:
						e = g[0] - 0.09
					elif e - g[1] - 0.09 > 0.34:
						a = g[1] + 0.09
					else:
						e = a
		var w := e - a
		if w < 0.34:
			continue
		var t := f * Transform3D(Basis(), Vector3(a, 0, 0))
		b.base = t
		if shelf and r.randf() < 0.7:
			for yy: float in [1.5, 1.86]:
				b.box(look.top if look.wood else J.stuff("wood/warm_wood_grain", 1.2, Color.WHITE, 0.5), Vector3(0.5 * w, yy, 0.13), Vector3(w, 0.03, 0.25), 0.004)
				for x in [0.08, w - 0.08]:
					b.box(look.metal, Vector3(x, yy - 0.05, 0.02), Vector3(0.018, 0.1, 0.02), 0.002)
					b.box(look.metal, Vector3(x, yy - 0.02, 0.1), Vector3(0.018, 0.012, 0.17), 0.002)
				var k := maxi(1, int(w / 0.17))
				for i in k:
					boards.append({"at": t * Vector3((i + 0.5) * w / k, yy + 0.016, 0.13), "yaw": f.basis.get_euler().y, "used": false})
			b.base = Transform3D.IDENTITY
			continue
		var glass := r.randf() < 0.28
		_carcass_at(w, y, h, deep - 0.02)
		b.base = Transform3D.IDENTITY
		_cup(t, "wall", w, y, h, "wall cupboard" if not glass else "glass cupboard", deep, glass)


var boards := []


func _carcass_at(w: float, y: float, h: float, deep: float) -> void:
	var outer: Material = look.upper
	for x in [0.009, w - 0.009]:
		b.box(outer, Vector3(x, y + 0.5 * h, 0.5 * deep), Vector3(0.018, h, deep), 0.001)
	b.box(outer, Vector3(0.5 * w, y + 0.009, 0.5 * deep), Vector3(w, 0.018, deep), 0.001)
	b.box(outer, Vector3(0.5 * w, y + h - 0.009, 0.5 * deep), Vector3(w, 0.018, deep), 0.001)
	b.box(look.inner, Vector3(0.5 * w, y + 0.5 * h, 0.008), Vector3(w - 0.03, h - 0.03, 0.01), 0.0)
	b.box(look.inner, Vector3(0.5 * w, y + 0.5 * h, 0.5 * deep - 0.01), Vector3(w - 0.03, 0.016, deep - 0.05), 0.001)


## The room is too small for it after all.
func no_island() -> void:
	if island:
		island = {}
		house.rooms[id].busy.pop_back()


func _raise_island() -> void:
	# it stands with its back to the room; its fronts look at the worktop on the wall
	var f: Transform3D = house.side(id, island.side)
	var t := f * Transform3D(Basis(UP, PI), Vector3(island.x + island.w, 0, island.z + island.deep))
	var w: float = island.w
	b.base = t
	var deep: float = island.deep
	b.box(look.kick, Vector3(0.5 * w, 0.05, 0.5 * deep), Vector3(w - 0.1, 0.1, deep - 0.14), 0.0)
	b.box(look.top, Vector3(0.5 * w, TOP - 0.018, 0.5 * deep - 0.08), Vector3(w + 0.06, 0.04, deep + 0.22), 0.006)
	b.box(look.front, Vector3(0.5 * w, 0.485, deep - DEEP - 0.006), Vector3(w, 0.77, 0.018), 0.003)
	for x in [0.0, w]:
		b.box(look.front, Vector3(x, 0.485, deep - 0.5 * DEEP), Vector3(0.018, 0.77, DEEP - 0.02), 0.003)
	_solid(t, Vector3(0.5 * w, 0.45, 0.5 * deep), Vector3(w, 0.9, deep))
	_solid(t, Vector3(0.5 * w, TOP - 0.018, 0.5 * deep - 0.08), Vector3(w + 0.06, 0.036, deep + 0.22))
	var n := maxi(2, roundi(w / 0.7))
	for i in n:
		var ww := w / n
		var tt := t * Transform3D(Basis(), Vector3(i * ww, 0, deep - DEEP))
		b.base = tt
		_carcass(ww, 0.1, 0.77, DEEP - 0.02, 1 if i > 0 else 0)
		if i == 0:
			_drawer(tt, ww, 0.1, 0.3, "island drawer")
			_drawer(tt, ww, 0.4, 0.3, "island drawer")
			_drawer(tt, ww, 0.7, 0.17, "island drawer")
		else:
			_cup(tt, "base", ww, 0.1, 0.77, "island cupboard")
		_stand(tt, 0.5 * ww, "island")
	b.base = Transform3D.IDENTITY
	var k := maxi(2, int(w / 0.34))
	for i in k:
		tops.append({"at": t * Vector3((i + 0.5) * w / k, TOP, deep - 0.18), "back": t * Vector3((i + 0.5) * w / k, TOP, 0.22), "yaw": t.basis.get_euler().y, "use": "island"})
	island.t = t
