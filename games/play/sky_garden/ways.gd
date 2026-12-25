extends RefCounted
## THE WAYS from island to island. plan() rolls what a way will be like and how far and how high it leads, before the next island is set down;
## make() builds it between two islands and tells the teacher the spots and roads.

const Isles := preload("res://play/sky_garden/isles.gd")
const Make := preload("res://kit/items_make.gd")
const Items := preload("res://kit/items.gd")
const Move := preload("res://kit/items_move.gd")
const Rope := preload("res://kit/hero_rope.gd")
const Marks := preload("res://kit/marks.gd")
const Foe := preload("res://kit/foe.gd")
const WIND := preload("res://play/sky_garden/wind.gdshader")
const UP := Vector3.UP

const WOOD := Color("a8713c")
const BANNERS := {"red": Color("d8402f"), "blue": Color("2f7fd8"), "gold": Color("f2b526"), "white": Color("f4f0e6"), "violet": Color("8a4fd0")}


## What a way of this kind is like: {"kind", "long": metres between the two rims, "rise": metres up, ...}
static func plan(kind: String, r: RandomNumberGenerator, hard: float) -> Dictionary:
	var o := {"kind": kind, "side": 1.0 if r.randf() < 0.5 else -1.0}
	match kind:
		"stones":
			o.n = 2 + int(r.randf() < 0.35 + 0.5 * hard)
			o.size = lerpf(1.55, 1.15, hard)
			o.gap = lerpf(2.3, 3.4, hard) + r.randf_range(-0.2, 0.3)
			o.long = o.n * 2.2 * o.size + (o.n + 1) * o.gap
			o.rise = o.n * r.randf_range(0.0, 0.9)
		"crumble":
			o.n = 2 + int(r.randf() < 0.4 + 0.4 * hard)
			o.size = lerpf(1.55, 1.2, hard)
			o.gap = lerpf(1.9, 2.9, hard) + r.randf_range(-0.2, 0.3)
			o.holds = lerpf(1.7, 0.75, hard)
			o.long = o.n * 2.2 * o.size + (o.n + 1) * o.gap
			o.rise = o.n * r.randf_range(-0.2, 0.7)
		"mover":
			o.long = r.randf_range(10.5, 13.5)
			o.rise = r.randf_range(-0.5, 2.5)
			o.speed = lerpf(2.6, 4.0, hard)
			o.size = lerpf(3.4, 2.4, hard)
		"board":
			o.long = 10.2
			o.rise = r.randf_range(-0.3, 0.8)
			o.swing = 3.0
		"rope":
			o.long = r.randf_range(6.6, 7.4)
			o.rise = r.randf_range(-0.8, 0.0)
		"bridge":
			o.long = r.randf_range(12.0, 16.0)
			o.rise = r.randf_range(-0.5, 1.8)
			o.ram = true
		"wind":
			o.long = 8.4
			o.rise = r.randf_range(7.0, 8.8)
		"shroom":
			o.n = 1 + int(r.randf() < hard + 0.15)
			o.long = 5.6 if o.n == 1 else 10.6
			o.rise = r.randf_range(3.4, 4.6) if o.n == 1 else r.randf_range(5.0, 7.0)
			o.wide = lerpf(1.7, 1.3, hard)
		"ferry":
			o.long = r.randf_range(19.0, 24.0)
			o.rise = r.randf_range(-1.0, 2.0)
			o.speed = lerpf(4.0, 5.0, hard)
			o.sparks = 1 + int(hard > 0.35) + int(hard > 0.75)
		"slide":
			o.long = r.randf_range(17.0, 20.0)
			o.rise = -r.randf_range(4.5, 6.0)
		"wheel":
			o.radius = 4.0
			o.long = 2.0 * o.radius + 2.6
			o.rise = r.randf_range(0.0, 2.4)
			o.speed = lerpf(0.36, 0.62, hard)
		"turner":
			o.radius = 5.0
			o.arm = 5.4
			o.long = 2.0 * (o.radius + o.arm)
			o.rise = 0.4
		"stair":
			o.long = r.randf_range(24.0, 27.0)
			o.rise = r.randf_range(9.0, 11.0)
	return o


## Builds it. g: the game, a and b: islands, o: from plan(). Returns the node that keeps it going.
static func make(g, a, b, o: Dictionary) -> Way:
	var w: Way = {"stones": Stones, "crumble": Crumbles, "mover": Mover, "board": Board, "rope": Swinging, "bridge": Bridge, "wind": Column, "shroom": Shrooms,
		"ferry": Ferry, "slide": Slide, "wheel": Wheel, "turner": Turner, "stair": Stair}[o.kind].new()
	w.g = g
	w.a = a
	w.b = b
	w.o = o
	var way: Vector3 = b.at - a.at
	w.dir = Vector3(way.x, 0, way.z).normalized()
	w.side = w.dir.cross(UP)
	w.from = a.rim(w.dir, 0.0)
	w.to = b.rim(-w.dir, 0.0)
	w.n1 = "%s>%s" % [a.name, b.name]
	w.n2 = "%s<%s" % [b.name, a.name]
	a.path(a.at, a.rim(w.dir, 0.4))
	b.path(b.at, b.rim(-w.dir, 0.4))
	a.keep(a.rim(w.dir, 1.0), 1.6)
	b.keep(b.rim(-w.dir, 1.0), 1.6)
	Yard.spot(w.n1, a.rim(w.dir, 0.75 if o.kind != "shroom" else 3.2), 1.1)
	Yard.spot(w.n2, b.rim(-w.dir, 0.75), 1.1)
	Yard.road(a.name, w.n1, "walk")
	Yard.road(w.n2, b.name, "walk")
	g.add_child(w)
	w.make()
	return w


## A long chute from the end of a branch down to the big island. One way only.
static func home(g, a, b) -> Way:
	var w := Slide.new()
	w.g = g
	w.a = a
	w.b = b
	var way: Vector3 = b.at - a.at
	w.dir = Vector3(way.x, 0, way.z).normalized()
	w.side = w.dir.cross(UP)
	w.from = a.rim(w.dir, 0.0)
	w.to = b.rim(-w.dir, 0.0)
	w.o = {"kind": "slide", "side": 1.0 if g.r.randf() < 0.5 else -1.0, "long": w.from.distance_to(w.to), "bend": 1.4, "end": 3.7}
	w.n1 = a.name + " chute"
	w.n2 = a.name + " chute end"
	a.path(a.at, a.rim(w.dir, 0.4))
	a.keep(a.rim(w.dir, 1.0), 1.8)
	b.keep(b.rim(-w.dir, 1.5), 2.4)
	Yard.spot(w.n1, a.rim(w.dir, 0.9), 2.6)
	Yard.spot(w.n2, b.rim(-w.dir, 2.2), 1.8)
	Yard.road(a.name, w.n1, "walk")
	Yard.road(w.n2, b.name, "walk")
	g.add_child(w)
	w.make()
	return w


class Way extends Node3D:
	var g
	var a
	var b
	var o := {}
	var dir := Vector3.FORWARD
	var side := Vector3.RIGHT
	var from := Vector3.ZERO  ## the rim of a
	var to := Vector3.ZERO  ## the rim of b
	var n1 := ""
	var n2 := ""
	var far := 75.0  ## it sleeps when the player is farther away than this
	var mid := Vector3.ZERO

	func make() -> void:
		pass

	func _ready() -> void:
		mid = (from + to) / 2

	func near() -> bool:
		return g.hero.global_position.distance_squared_to(mid) < far * far

	## A body that a script moves.
	func mover(shape: Shape3D, at: Vector3, up := 0.0) -> AnimatableBody3D:
		var m := AnimatableBody3D.new()
		m.sync_to_physics = false
		m.collision_layer = 1
		m.collision_mask = 0
		var s := CollisionShape3D.new()
		s.shape = shape
		s.position.y = up
		m.add_child(s)
		add_child(m)
		m.global_position = at
		return m

	func solid(shape: Shape3D, at: Transform3D) -> StaticBody3D:
		var m := StaticBody3D.new()
		m.collision_layer = 1
		m.collision_mask = 0
		var s := CollisionShape3D.new()
		s.shape = shape
		m.add_child(s)
		add_child(m)
		m.global_transform = at
		return m

	static func box(size: Vector3) -> BoxShape3D:
		var s := BoxShape3D.new()
		s.size = size
		return s

	## Somebody stands on a round top?
	func stood(at: Vector3, radius: float) -> bool:
		var h = g.hero
		if h.mode != "ground":
			return false
		var p: Vector3 = h.global_position - at
		return absf(p.y) < 0.5 and Vector2(p.x, p.z).length() < radius

	func rock(name_: String, at: Vector3, radius: float, moves := false, bare := 0.0) -> Isles.Isle:
		var i := Isles.Isle.new(name_, at, radius, g.r)
		i.firm = false
		i.root = 1.7
		i.bare = bare
		g.isles.raise(i, moves)
		return i


# ---- stones to jump on ------------------------------------------------------------------------------------------------------
class Stones extends Way:
	func make() -> void:
		var was := n1
		for k in o.n:
			var t: float = (o.gap + 1.1 * o.size + k * (2.2 * o.size + o.gap)) / o.long
			var at: Vector3 = from.lerp(to, t) + side * o.side * (0.9 if k % 2 else -0.9) * (0.5 + g.r.randf() * 0.7)
			at.y += g.r.randf_range(-0.25, 0.3)
			var i := rock("%s.%d" % [n1, k], at, o.size)
			if k == o.n / 2:
				g.coin(at + UP * 0.1)
			Yard.spot(i.name, at, 1.0)
			Yard.road(was, i.name, "jump")
			was = i.name
		Yard.road(was, n2, "jump")


class Crumbles extends Way:
	var list := []  # {body, home, t, v}

	func make() -> void:
		var was := n1
		for k in o.n:
			var t: float = (o.gap + 1.1 * o.size + k * (2.2 * o.size + o.gap)) / o.long
			var at: Vector3 = from.lerp(to, t) + side * o.side * (0.7 if k % 2 else -0.7) * (0.5 + g.r.randf() * 0.7)
			var i := rock("%s.%d" % [n1, k], at, o.size, true, 1.0)
			list.append({"body": i.body, "home": i.body.position, "t": -1.0, "v": 0.0, "turn": g.r.randf_range(-0.7, 0.7)})
			if not Make.blind:
				_cracks(i.body, o.size)
			Yard.spot(i.name, at, 1.0)
			Yard.road(was, i.name, "jump")
			was = i.name
		Yard.road(was, n2, "jump")

	func _cracks(body: Node3D, size: float) -> void:
		var m := Make.new()
		m.color = Color("3a2c2a")
		for k in 5:
			var p := Vector3.UP * 0.05
			var a: float = TAU * k / 5 + g.isles.q.randf()
			for j in 4:
				a += g.isles.q.randf_range(-0.7, 0.7)
				var e := p + Vector3(sin(a), 0, cos(a)) * size * 0.26
				m.tube("cloth", p, e, 0.035 - 0.007 * j, 4)
				p = e
		body.add_child(m.node())

	func _physics_process(d: float) -> void:
		for c in list:
			if c.t < 0.0:
				if stood(c.body.global_position, o.size + 0.35):
					c.t = 0.0
				continue
			c.t += d
			var t: float = c.t
			if t < o.holds:
				c.body.position = c.home + Vector3(sin(t * 61.0), 0, cos(t * 47.0)) * 0.035
				if fmod(t, 0.24) < d:
					Marks.burst(g, c.body.global_position - UP * 0.6, "dust", 0.7, Color(0.62, 0.55, 0.5))
			elif t < o.holds + 1.7:
				c.v -= 20.0 * d
				c.body.position.y += c.v * d
				c.body.rotation.x += c.turn * d
			elif t < o.holds + 3.0:
				c.body.position = c.home - UP * 260.0
			else:  # a new one grows up from below
				var x := clampf((t - o.holds - 3.0) / 0.8, 0.0, 1.0)
				c.body.rotation.x = 0.0
				c.body.position = c.home - UP * 7.0 * pow(1.0 - x, 2.0)
				if x >= 1.0:
					c.t = -1.0
					c.v = 0.0


# ---- a deck that flies to and fro ----------------------------------------------------------------------------------------------
class Mover extends Way:
	var body: AnimatableBody3D
	var track: Move.Track
	var wheels := []

	func make() -> void:
		var h: float = o.size / 2
		var one := from + dir * (h + 0.9) + UP * 0.05
		var two := to - dir * (h + 0.9) + UP * 0.05
		track = Move.Track.new([one, two], o.speed, 1.7, "back")
		body = mover(box(Vector3(o.size, 0.3, o.size)), one, -0.15)
		body.rotation.y = atan2(dir.x, dir.z)
		if not Make.blind:
			deck(body, o.size, wheels)
		Yard.spot(n1 + ".1", one, 1.2)
		Yard.road(n1, n1 + ".1", "ride")
		Yard.road(n1 + ".1", n2, "ride")

	static func deck(to_: Node3D, size: float, wheels_: Array) -> void:
		var m := Make.new()
		var n := int(size / 0.34)
		for i in n:
			m.color = WOOD.lightened(0.10 * (i * 7 % 3)) if i % 2 else WOOD.darkened(0.06)
			m.box("wood", Vector3(0, -0.07, -size / 2 + (i + 0.5) * size / n), Vector3(size, 0.13, size / n - 0.025), 0.02)
		m.color = WOOD.darkened(0.35)
		for x in [-0.4, 0.4]:
			m.box("wood", Vector3(x * size, -0.2, 0), Vector3(0.17, 0.14, size * 0.98), 0.02)
		m.color = Color("e8dcc0")
		for x in [-1, 1]:
			for z in [-1, 1]:
				var p := Vector3(x * (size / 2 - 0.1), 0, z * (size / 2 - 0.1))
				m.color = WOOD.darkened(0.2)
				m.tube("wood", p - UP * 0.1, p + UP * 0.5, 0.06, 8)
				m.color = BANNERS.gold
				m.ball("gold", p + UP * 0.55, 0.085, 1.0, 10)
			m.color = Color("d9c69a")
			var was := Vector3(x * (size / 2 - 0.1), 0.42, -size / 2 + 0.1)
			for k in range(1, 7):
				var t := k / 6.0
				var e := Vector3(x * (size / 2 - 0.1), 0.42 - 0.6 * t * (1.0 - t), -size / 2 + 0.1 + t * (size - 0.2))
				m.tube("cloth", was, e, 0.022, 5)
				was = e
		to_.add_child(m.node())
		for x in [-1, 1]:  # two wind wheels carry it
			var w := Node3D.new()
			w.position = Vector3(x * size * 0.42, -0.42, 0)
			to_.add_child(w)
			w.add_child(Make.once("windwheel", func(q):
				q.color = Color("55606e")
				q.tube("metal", Vector3(0, -0.1, 0), Vector3(0, 0.25, 0), 0.07, 10)
				for i in 5:
					q.color = BANNERS.red if i % 2 else BANNERS.white
					var bb := Basis(Vector3.UP, TAU * i / 5) * Basis(Vector3.RIGHT, 0.38)
					q.box("cloth", Transform3D(bb, bb * Vector3(0.5, 0, 0)), Vector3(0.9, 0.03, 0.36), 0.015)))
			wheels_.append(w)

	func _physics_process(_d: float) -> void:
		if near():
			body.global_position = track.at(g.t)
			Yard.spots[n1 + ".1"].pos = body.global_position

	func _process(d: float) -> void:
		for w in wheels:
			w.rotation.y += d * 9.0


# ---- masts, a beam, and what hangs from it ----------------------------------------------------------------------------------------
class Hanging extends Way:
	func gallows(at: Vector3, high: float, wide := 3.0) -> void:
		for k in [-1.0, 1.0]:
			var p: Vector3 = at + side * k * wide - UP * 1.2
			rock("", p, 1.0)
		if Make.blind:
			return
		var m := Make.new()
		m.base = Transform3D(Basis(side, UP, side.cross(UP)), at)
		for k in [-1.0, 1.0]:
			m.color = WOOD.darkened(0.25)
			m.tube("wood", Vector3(k * wide, -1.5, 0), Vector3(k * (wide - 0.35), high + 0.35, 0), 0.17, 10, 0.12)
			m.color = BANNERS.gold
			m.ball("gold", Vector3(k * (wide - 0.35), high + 0.45, 0), 0.16, 1.0, 12)
			m.color = Color("c9a56a")
			for y in [0.3, 0.55, high - 0.35]:
				m.ring("cloth", Vector3(k * (wide - 0.2 * y / high), y, 0), 0.19, 0.035, 14)
			m.color = BANNERS.red if k < 0 else BANNERS.blue
			m.box("cloth", Vector3(k * (wide - 0.8), high - 0.55, 0.0), Vector3(0.5, 0.75, 0.03), 0.01)
		m.color = WOOD
		m.tube("wood", Vector3(-wide - 0.1, high, 0), Vector3(wide + 0.1, high, 0), 0.13, 10)
		var n := m.node()
		add_child(n)
		n.global_transform = Transform3D.IDENTITY


class Board extends Hanging:
	const L := 5.0
	var body: AnimatableBody3D
	var top := Vector3.ZERO
	var ropes: Node3D
	var turn := 0.0

	func make() -> void:
		var at := from.lerp(to, 0.5)
		top = at + UP * (L + 0.1)
		gallows(at, L + 0.1)
		body = mover(box(Vector3(2.3, 0.2, 2.2)), at, -0.1)
		body.rotation.y = atan2(dir.x, dir.z)
		if not Make.blind:
			body.add_child(Make.once("swingboard", func(m):
				for i in 7:
					m.color = WOOD.lightened(0.12) if i % 2 else WOOD
					m.box("wood", Vector3(0, -0.07, -0.95 + i * 0.316), Vector3(2.3, 0.13, 0.3), 0.02)
				m.color = WOOD.darkened(0.35)
				for x in [-1.0, 1.0]:
					m.box("wood", Vector3(x, -0.18, 0), Vector3(0.14, 0.1, 2.2), 0.02)))
			ropes = Node3D.new()
			add_child(ropes)
			ropes.global_position = top
			ropes.rotation.y = body.rotation.y
			ropes.add_child(Make.once("swingropes", func(m):
				m.color = Color("d9c69a")
				for x in [-1.0, 1.0]:
					for z in [-0.12, 0.12]:
						m.tube("cloth", Vector3(x, 0, z), Vector3(x, -L, z * 7.0), 0.03, 6)))
		Yard.spot(n1 + ".1", at, 1.0)
		Yard.road(n1, n1 + ".1", "ride")
		Yard.road(n1 + ".1", n2, "ride")

	func _physics_process(_d: float) -> void:
		if not near():
			return
		turn = asin(o.swing / L) * sin(g.t * sqrt(9.8 / L) + o.long)
		body.global_position = top + dir * sin(turn) * L - UP * cos(turn) * L
		Yard.spots[n1 + ".1"].pos = body.global_position
		if ropes:
			ropes.basis = Basis(Vector3.UP, atan2(dir.x, dir.z)) * Basis(Vector3.RIGHT, -turn)


class Swinging extends Hanging:
	func make() -> void:
		var at := from.lerp(to, 0.5)
		at.y = maxf(from.y, to.y)
		gallows(at, 6.5)
		var rope := Rope.new(5.0)
		rope.position = at + UP * 6.5
		add_child(rope)
		Yard.spot(n1 + ".1", at + UP * 0.6, 1.5)
		Yard.road(n1, n1 + ".1", "swing")
		Yard.road(n1 + ".1", n2, "swing")


# ---- a rope bridge ------------------------------------------------------------------------------------------------------------------
class Bridge extends Way:
	func line(t: float) -> Vector3:  # it hangs through between the rims and lies level on them
		var e := 0.45 / from.distance_to(to)
		var x := clampf((t - e) / (1.0 - 2.0 * e), 0.0, 1.0)
		return from.lerp(to, t) - UP * (4.0 * x * (1.0 - x) * o.long * 0.055 - 0.03)

	func make() -> void:
		from -= dir * 0.5
		to += dir * 0.5
		var n := int(o.long / 1.3)
		for k in n:
			var p := line(float(k) / n)
			var e := line(float(k + 1) / n)
			var z := (p - e).normalized()
			solid(box(Vector3(2.1, 0.16, p.distance_to(e) + 0.06)), Transform3D(Basis(z.cross(UP).normalized() * -1.0, z.cross(z.cross(UP)).normalized() * -1.0, z), (p + e) / 2 - UP * 0.1))
		if not Make.blind:
			_look()
		var was := n1
		for k in range(1, 3):
			var s := "%s.%d" % [n1, k]
			Yard.spot(s, line(k / 3.0), 1.2)
			Yard.road(was, s, "walk")
			was = s
		Yard.road(was, n2, "walk")

	func _look() -> void:  # in four pieces, deck and ropes apart: the camera makes thin what hides the runner, never the whole bridge
		var q: RandomNumberGenerator = g.isles.q
		var n := int(o.long / 0.36)
		for part in 4:
			var m := Make.new()
			for k in range(n * part / 4, n * (part + 1) / 4):
				var t := (k + 0.5) / n
				var p := line(t)
				var z := (line(t - 0.01) - line(t + 0.01)).normalized()
				var x := UP.cross(z).normalized()
				var bb := Basis(x, z.cross(x), z) * Basis(Vector3.UP, q.randf_range(-0.05, 0.05)) * Basis(Vector3.BACK, q.randf_range(-0.03, 0.03))
				m.color = WOOD.lightened(q.randf() * 0.2).darkened(q.randf() * 0.2)
				m.box("wood", Transform3D(bb, p - UP * 0.07), Vector3(2.0 + q.randf_range(-0.12, 0.12), 0.09, 0.30), 0.02)
			_set(m)
			m = Make.new()
			for s in [-1.0, 1.0]:
				if part in [0, 3]:
					m.color = WOOD.darkened(0.3)
					var foot: Vector3 = line(part / 3.0) + side * s * 1.12
					m.tube("wood", foot - UP * 0.5, foot + UP * 1.35, 0.11, 9)
					m.color = Color("c9a56a")
					m.ring("cloth", foot + UP * 1.05, 0.12, 0.035, 12)
				m.color = Color("d9c69a")
				for k in range(part * 4, part * 4 + 4):
					var p: Vector3 = line(k / 16.0) + side * s * 1.08
					var e: Vector3 = line((k + 1) / 16.0) + side * s * 1.08
					m.tube("cloth", p + UP * 1.0, e + UP * 1.0, 0.032, 6)
					m.tube("cloth", p - UP * 0.02, e - UP * 0.02, 0.03, 6)
					if k > 0:
						m.tube("cloth", p, p + UP * 1.0, 0.016, 5)
			_set(m)

	func _set(m) -> void:
		var i: Node3D = m.node()
		add_child(i)
		i.global_transform = Transform3D.IDENTITY


# ---- wind that rises ------------------------------------------------------------------------------------------------------------------
class Column extends Way:
	var at := Vector3.ZERO
	var radius := 2.8
	var tube: MeshInstance3D
	var leaves := []

	func make() -> void:
		at = from + dir * (radius + 0.9)
		at.y = from.y - 5.0
		var top := to.y + 2.6
		g.columns.append({"at": at, "radius": radius + 0.25, "top": top, "up": 6.8})
		if not Make.blind:
			tube = MeshInstance3D.new()
			var c := CylinderMesh.new()
			c.top_radius = radius * 1.15
			c.bottom_radius = radius * 0.85
			c.height = top - at.y + 1.0
			c.cap_top = false
			c.cap_bottom = false
			c.radial_segments = 28
			c.rings = 1
			tube.mesh = c
			var m := ShaderMaterial.new()
			m.shader = WIND
			m.set_shader_parameter("high", c.height)
			tube.material_override = m
			tube.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(tube)
			tube.global_position = at + UP * c.height / 2
			for k in 14:  # leaves show the way it blows
				var l := MeshInstance3D.new()
				l.mesh = PrismMesh.new()
				l.mesh.size = Vector3(0.2, 0.34, 0.02)
				var s := StandardMaterial3D.new()
				s.albedo_color = Color(g.isles.look.petals[k % 4])
				s.cull_mode = BaseMaterial3D.CULL_DISABLED
				l.material_override = s
				add_child(l)
				leaves.append([l, g.isles.q.randf() * TAU, g.isles.q.randf(), g.isles.q.randf_range(0.5, 0.95)])
		var up := Vector3(at.x, to.y + 1.6, at.z)
		Yard.spot(n1 + ".1", up, 1.8)
		Yard.road(n1, n1 + ".1", "ride", func(): return g.hero.has_glider, false)
		Yard.road(n1 + ".1", n2, "drop", Callable(), false)
		Yard.road(n2, n1, "drop", Callable(), false)

	func _process(d: float) -> void:
		for l in leaves:
			l[2] = fmod(l[2] + d * 0.34, 1.0)
			l[1] += d * 2.6
			var high: float = tube.mesh.height
			l[0].global_position = at + Vector3(cos(l[1]) * radius * l[3], l[2] * high, sin(l[1]) * radius * l[3])
			l[0].rotation = Vector3(l[1] * 1.7, l[1] * 2.3, l[1])


# ---- mushrooms --------------------------------------------------------------------------------------------------------------------------
class Shrooms extends Way:
	var list := []  # {node, at, t, up}

	func make() -> void:
		var step: float = to.y - from.y
		var R: float = o.wide
		var one: Vector3 = a.rim(dir, 0.85) - UP * 0.65  # it stands on the very rim and hangs over it: nobody gets behind it
		var two: Vector3 = from + dir * 4.8 - side * o.side * 0.5
		two.y = from.y + step * 0.42
		var last := one
		for p in [one, two].slice(0, o.n):
			if p != one:
				rock("", p, R + 0.25)
			var up: float = (two.y + 1.2 if p == one and o.n == 2 else to.y) - p.y + 1.9
			var cap := Node3D.new()
			add_child(cap)
			cap.global_position = p
			var c := CylinderShape3D.new()
			c.radius = R - 0.1
			c.height = 1.1
			solid(c, Transform3D(Basis(), p + UP * 0.55))
			var luck: int = g.r.randi() % 4
			if not Make.blind:
				var m := Make.new()
				var k_ := R / 1.36
				m.color = Color("f0e2c8")
				m.turned("cloth", Vector3.ZERO, [[0.62, 0], [0.46, 0.25], [0.4, 0.6], [0.5, 0.86]], 18)
				m.color = Color("e8d0a8")
				m.turned("cloth", Vector3.ZERO, [[0.5, 0.78], [1.3 * k_, 0.70], [1.36 * k_, 0.76]], 26)
				m.color = [Color("d8402f"), Color("8a4fd0"), Color("f08327"), Color("2f9fd8")][luck]
				m.turned("cloth", Vector3.ZERO, [[1.36 * k_, 0.74], [1.42 * k_, 0.84], [1.3 * k_, 1.02], [0.95 * k_, 1.2], [0.45, 1.3], [0.0, 1.32]], 28)
				m.color = Color("fff6e4")
				for k in 9:
					var a_ := TAU * k / 6.0 if k < 6 else TAU * (k - 6) / 3.0 + 0.4
					var l := 1.12 * k_ if k < 6 else 0.52 * k_
					m.ball("cloth", Vector3(sin(a_) * l, 1.10 if k < 6 else 1.275, cos(a_) * l), 0.17 if k < 6 else 0.14, 0.35, 10)
				cap.add_child(m.node())
			list.append({"node": cap, "at": p + UP * 1.1, "t": 9.0, "up": up})
			last = p
		Yard.spot(n1 + ".1", one + UP * 2.2, 2.6)  # wide enough to be noticed in full flight
		Yard.road(n1, n1 + ".1", "jump")
		if o.n == 2:
			Yard.spot(n1 + ".2", two + UP * 2.2, 2.6)
			Yard.road(n1 + ".1", n1 + ".2", "jump")
			Yard.road(n1 + ".2", n2, "jump")
		else:
			Yard.road(n1 + ".1", n2, "jump")

	func _physics_process(d: float) -> void:
		if not near():
			return
		var h = g.hero
		for c in list:
			c.t += d
			if c.t < 0.25 or h.mode in ["off", "dead"]:
				continue
			var p: Vector3 = h.global_position - c.at
			if Vector2(p.x, p.z).length() < o.wide + 0.1 and p.y > -0.3 and p.y < 0.3 and h.velocity.y < 0.6:
				c.t = 0.0
				h.launch(Vector3(h.velocity.x, sqrt(2.0 * h.s.gravity * c.up), h.velocity.z))
				Marks.burst(g, c.at, "dust", 1.0, Color(1, 0.95, 0.8))

	func _process(_d: float) -> void:
		for c in list:
			var s: float = exp(-5.0 * c.t) * cos(c.t * 26.0)
			c.node.scale = Vector3(1.0 + 0.22 * s, 1.0 - 0.38 * s, 1.0 + 0.22 * s)


# ---- a cloud that carries --------------------------------------------------------------------------------------------------------------------
class Ferry extends Way:
	const R := 2.2
	const PUFF := preload("res://play/sky_garden/puff.gdshader")
	static var soft: ShaderMaterial
	var body: AnimatableBody3D
	var s := 0.0  # 0 at a, 1 at b
	var aim := 0
	var rest := 0.0
	var sparks := []

	func line(x: float) -> Vector3:
		var p := (from + dir * (R + 0.35)).lerp(to - dir * (R + 0.35), x)
		return p + side * o.side * sin(x * PI) * 4.0 + UP * sin(x * TAU) * 0.8

	func make() -> void:
		far = 90.0
		var c := CylinderShape3D.new()
		c.radius = R
		c.height = 0.5
		body = mover(c, line(0.0), -0.25)
		if not Make.blind:
			body.add_child(puff(R, Color("ffffff"), Color("cfdcf2"), 0.0))
		for k in o.sparks:
			var n := Node3D.new()
			add_child(n)
			n.global_position = line((k + 1.0) / (o.sparks + 1.0)) + UP
			if not Make.blind:
				n.add_child(puff(0.62, Color("5a5470"), Color("2c2840"), 1.0))
				n.add_child(Make.once("sparkbolt", func(m):
					m.color = Color("ffe34a")
					m.cut("glow", Vector3(0, -0.62, 0), PackedVector2Array([Vector2(0.05, 0.42), Vector2(-0.2, 0.0), Vector2(-0.02, 0.0), Vector2(-0.1, -0.42), Vector2(0.2, 0.08), Vector2(0.03, 0.08), Vector2(0.2, 0.42)]), 0.06)))
			Yard.thing(n, "spark cloud", {"hurts": true, "size": Vector3(1.2, 1.2, 1.2)})
			sparks.append(n)
		Yard.spot(n1 + ".1", line(0.0), 1.4)
		Yard.road(n1, n1 + ".1", "ride")
		Yard.road(n1 + ".1", n2, "ride")

	## A heap of soft balls.
	static func puff(radius: float, lit: Color, shade: Color, wild: float) -> MeshInstance3D:
		var out: MeshInstance3D = Make.once("puff%s%s" % [radius, lit], func(m):
			var n := 11
			for k in n:
				var a := TAU * k / n
				var l := radius * (0.72 if k % 2 else 0.6)
				m.color = lit.lerp(shade, 0.25 + 0.1 * (k % 3))
				m.ball("cloth", Vector3(sin(a) * l, -radius * (0.24 + 0.05 * (k % 3)) + wild * radius * 0.3 * (k % 2), cos(a) * l), radius * (0.36 + 0.06 * (k % 3)), 0.72, 14)
			m.color = lit
			m.ball("cloth", Vector3(0, -radius * 0.27, 0), radius * 0.86, 0.33 + wild * 0.5, 22)
			m.color = shade
			for k in 6:
				var a := TAU * k / 6 + 0.4
				m.ball("cloth", Vector3(sin(a) * radius * 0.4, -radius * 0.5, cos(a) * radius * 0.4), radius * 0.36, 0.8, 12))
		if soft == null:
			soft = ShaderMaterial.new()
			soft.shader = PUFF
		out.material_override = soft
		return out

	func _physics_process(d: float) -> void:
		if not near():
			return
		var on := stood(body.global_position, R + 0.3)
		rest += d
		if on:
			if aim == 0 and s <= 0.0 and rest > 0.5:
				aim = 1
			elif aim == 1 and s >= 1.0 and rest > 3.0:
				aim = 0
		elif rest > 3.0 and (s >= 1.0 or s > 0.0 and rest > 4.0):
			aim = 0
		if s > 0.0 and s < 1.0 and on:
			rest = 0.0
		if not on and s <= 0.0:
			rest = 1.0
		s = move_toward(s, float(aim), d * o.speed / o.long)
		var x := s * s * (3.0 - 2.0 * s) * 0.6 + s * 0.4
		body.global_position = line(x)
		Yard.spots[n1 + ".1"].pos = body.global_position
		var h = g.hero
		for k in sparks.size():
			var x2: float = (k + 1.0) / (sparks.size() + 1.0)
			var n: Node3D = sparks[k]
			n.global_position = line(x2) + side * sin(g.t * 1.25 + k * 2.1) * 4.2 + UP * (0.75 + 0.1 * sin(g.t * 3.0))
			if h.global_position.distance_to(n.global_position - UP * 0.5) < 1.05:
				if h.take_hit(0.5 / g.hearts, n, "zapped by a spark cloud", 3.0):
					Marks.burst(g, n.global_position, "sparks", 1.4, Color(1, 0.95, 0.5))


# ---- down on the seat of the trousers -----------------------------------------------------------------------------------------------------------
class Slide extends Way:
	func line(t: float) -> Vector3:
		var p: Vector3 = from.lerp(to, t) + side * o.side * sin(t * TAU) * o.get("bend", 1.5)  # an S
		var e := t * t * (3.0 - 2.0 * t) * 0.35 + t * 0.65
		p.y = lerpf(from.y - 0.12, to.y + o.get("end", 0.55), e) - 0.9 * (1.0 - exp(-t * o.long / 2.2)) * (1.0 - t)  # it drops off at once: nobody stands about in it
		return p

	func make() -> void:
		from -= dir * 0.6
		to -= dir * 1.7
		var n := int(o.long / 1.25)
		var half := 1.6
		var v := PackedVector3Array()
		var faces := PackedVector3Array()
		var cross := [[-half, 0.62], [-half * 0.86, 0.2], [-half * 0.45, 0.0], [0.0, -0.05], [half * 0.45, 0.0], [half * 0.86, 0.2], [half, 0.62]]
		for k in n + 1:
			var t := float(k) / n
			var f := (line(minf(1.0, t + 0.02)) - line(maxf(0.0, t - 0.02))).normalized()
			var x := f.cross(UP).normalized()
			for c in cross:
				v.append(line(t) + x * c[0] + UP * c[1])
		var w := cross.size()
		var ix := PackedInt32Array()
		for k in n:
			for i in w - 1:
				var p := k * w + i
				ix.append_array([p, p + w, p + 1, p + 1, p + w, p + w + 1])
		for i in ix:
			faces.append(v[i])
		var s := ConcavePolygonShape3D.new()
		s.backface_collision = true
		s.set_faces(faces)
		solid(s, Transform3D()).add_to_group("slick")
		if not Make.blind:
			var m := Make.new()
			for k in n:
				for i in w - 1:
					var p := k * w + i
					var mid_ := (v[p] + v[p + w] + v[p + 1] + v[p + w + 1]) / 4
					var z := ((v[p] + v[p + 1]) - (v[p + w] + v[p + w + 1])).normalized()
					var x := (v[p + 1] - v[p]).normalized()
					var y := z.cross(x).normalized()
					m.color = Color("e9e4f0") if (k + i) % 2 else Color("b9d4ea")
					if i == 0 or i == w - 2:
						m.color = BANNERS.blue.lightened(0.15)
					m.box("shiny", Transform3D(Basis(x, y, z), mid_ - y * 0.07), Vector3(v[p].distance_to(v[p + 1]) + 0.03, 0.14, v[p].distance_to(v[p + w]) + 0.06), 0.02)
			for k in ([0, n / 3, n * 2 / 3, n] if o.get("end", 0.0) < 1.0 else [0, n / 3, n * 2 / 3]):  # posts under it
				m.color = WOOD.darkened(0.2)
				for i in [1, w - 2]:
					m.tube("wood", v[k * w + i] - UP * 0.1, v[k * w + i] - UP * 1.6, 0.1, 8)
				m.box("wood", Transform3D(Basis(), (v[k * w + 1] + v[k * w + w - 2]) / 2 - UP * 0.5), Vector3(0.18, 0.18, 0.18), 0.02)
			var q := m.node()
			add_child(q)
			q.global_transform = Transform3D.IDENTITY
		var was := n1
		for k in range(1, 4):
			var name_ := "%s.%d" % [n1, k]
			Yard.spot(name_, line(k / 4.0), 2.4)
			Yard.road(was, name_, "drop", Callable(), false)
			was = name_
		Yard.road(was, n2, "drop", Callable(), false)


# ---- the big wheel ----------------------------------------------------------------------------------------------------------------------------------
class Wheel extends Way:
	const N := 6
	var seats := []
	var hub: Node3D
	var middle := Vector3.ZERO

	func make() -> void:
		var R: float = o.radius
		middle = from + dir * (R + 1.3) + UP * 0.4
		hub = Node3D.new()
		add_child(hub)
		hub.global_position = middle
		hub.basis = Basis(dir, UP, dir.cross(UP))
		for k in N:
			var b_ := mover(box(Vector3(1.9, 0.2, 2.2)), middle, -0.1)
			b_.basis = Basis(dir, UP, dir.cross(UP))
			if not Make.blind:
				b_.add_child(Make.once("wheelseat", func(m):
					for i in 6:
						m.color = WOOD.lightened(0.12) if i % 2 else WOOD
						m.box("wood", Vector3(0, -0.08, -0.92 + i * 0.368), Vector3(1.9, 0.14, 0.35), 0.02)
					m.color = BANNERS.gold
					for z in [-1, 1]:
						m.tube("metal", Vector3(0, -0.12, z * 1.05), Vector3(0, -0.12, z * 1.35), 0.09, 10)))
			seats.append(b_)
		if not Make.blind:
			var m := Make.new()
			for z in [-1.32, 1.32]:
				var c := Vector3(0, 0, z)
				m.color = WOOD.darkened(0.1)
				m.ring("wood", Transform3D(Basis(Vector3.RIGHT, PI / 2), c), R, 0.1, 40)
				m.ring("wood", Transform3D(Basis(Vector3.RIGHT, PI / 2), c), R * 0.45, 0.07, 28)
				for k in N:
					var a_ := TAU * k / N
					m.color = WOOD.lightened(0.05)
					m.tube("wood", c, c + Vector3(cos(a_), sin(a_), 0) * R, 0.075, 8)
					var bb := Basis(Vector3.BACK, a_ + PI / N)
					m.color = BANNERS.white if k % 2 else BANNERS.red  # sails
					m.box("cloth", Transform3D(bb, c + bb * Vector3(R * 0.72, 0, 0)), Vector3(R * 0.5, 0.95, 0.04), 0.01)
			m.color = Color("6a7280")
			m.tube("metal", Vector3(0, 0, -1.9), Vector3(0, 0, 1.9), 0.22, 18)
			m.color = BANNERS.gold
			for z in [-1.95, 1.95]:
				m.ball("gold", Vector3(0, 0, z), 0.32, 1.0, 16)
			hub.add_child(m.node())
			var f := Make.new()  # what holds it: two leaning posts on rocks
			f.base = Transform3D(hub.basis, middle)
			for z in [-1.8, 1.8]:
				for x in [-1.5, 1.5]:
					f.color = WOOD.darkened(0.3)
					f.tube("wood", Vector3(0, 0.1, z), Vector3(x, -R - 1.6, z * 1.15), 0.15, 10)
			var n := f.node()
			add_child(n)
			n.global_transform = Transform3D.IDENTITY
		var foot := rock("", middle - UP * (o.radius + 1.6), 2.6)
		foot.keep(foot.at, 9.0)
		Yard.spot(n1 + ".1", from + dir, 1.2)
		Yard.road(n1, n1 + ".1", "ride")
		Yard.road(n1 + ".1", n2, "ride")

	func seat(k: int) -> Vector3:
		var a_: float = PI - fposmod(g.t * o.speed + TAU * k / N, TAU)
		return middle + (dir * cos(a_) + UP * sin(a_)) * o.radius

	func _physics_process(_d: float) -> void:
		if not near():
			return
		var best := 0
		var least := 1e9
		var h: Vector3 = g.hero.global_position
		for k in N:
			var p := seat(k)
			seats[k].global_position = p
			var c: float = (p + UP * 0.8).distance_to(from) + maxf(0.0, from.y - 0.4 - p.y) * 2.0  # the next one that comes up at a's side
			if stood(p, 1.5):
				c = -1.0
			elif (h - from).dot(dir) > o.long * 0.6:  # from the other side
				c = p.distance_to(to)
			if c < least:
				least = c
				best = k
		Yard.spots[n1 + ".1"].pos = seats[best].global_position
		if hub:
			hub.basis = Basis(dir, UP, dir.cross(UP)) * Basis(Vector3.BACK, -g.t * o.speed)


# ---- an island that turns ------------------------------------------------------------------------------------------------------------------------------
class Turner extends Way:
	var isle: Isles.Isle
	var turn := 0.0
	var aim := 0.0
	var lever: Node3D
	var deep := 0.0

	func make() -> void:
		far = 200.0
		isle = Isles.Isle.new(n1 + ".t", from.lerp(to, 0.5), o.radius, g.r)
		isle.firm = false
		isle.p = [isle.p[0], isle.p[1], isle.p[2]]
		g.isles.raise(isle, true)
		var line_ := atan2(dir.x, dir.z)
		turn = line_ + PI / 2 * o.side
		aim = turn
		for k in [-1.0, 1.0]:
			var s := CollisionShape3D.new()
			var long_: float = o.arm + 1.4
			s.shape = box(Vector3(2.2, 0.3, long_))
			s.position = Vector3(0, -0.13, k * (o.radius - 1.2 + long_ / 2))
			isle.body.add_child(s)
			if not Make.blind:
				var m := Make.new()
				var n := int(long_ / 0.4)
				for i in n:
					m.color = Color("c9bca6").darkened(0.12 * (i * 5 % 3))
					m.box("stone", Vector3(0, -0.12, k * (o.radius - 1.2 + (i + 0.5) * long_ / n)), Vector3(2.2, 0.28, long_ / n - 0.02), 0.03)
				for x in [-1.0, 1.0]:
					m.color = Color("a89a86")
					m.box("stone", Vector3(x * 1.02, 0.12, k * (o.radius - 0.2 + long_ / 2 - 0.5)), Vector3(0.2, 0.3, long_ - 1.4), 0.04)
					m.color = BANNERS.gold
					m.ball("gold", Vector3(x * 1.02, 0.42, k * (o.radius + long_ - 1.35)), 0.17, 1.0, 14)
				isle.body.add_child(m.node())
		if not Make.blind:  # a big brass vane in the middle
			var m := Make.new()
			m.color = Color("c9bca6")
			m.turned("stone", Vector3.ZERO, [[1.0, 0], [1.0, 0.25], [0.8, 0.32], [0.5, 0.5], [0.42, 1.5], [0.5, 1.6], [0, 1.6]], 20)
			m.color = BANNERS.gold
			m.tube("gold", Vector3(0, 1.5, 0), Vector3(0, 3.6, 0), 0.07, 10)
			m.cut("gold", Transform3D(Basis(Vector3.UP, PI / 2), Vector3(0, 3.0, 0)), PackedVector2Array([Vector2(-1.5, 0.35), Vector2(-1.1, 0.0), Vector2(-1.5, -0.35), Vector2(-0.7, -0.06), Vector2(0.9, -0.06), Vector2(0.9, -0.3), Vector2(1.6, 0.0), Vector2(0.9, 0.3), Vector2(0.9, 0.06), Vector2(-0.7, 0.06)]), 0.06)
			isle.body.add_child(m.node())
		var post := CollisionShape3D.new()
		post.shape = CylinderShape3D.new()
		post.shape.radius = 0.9
		post.shape.height = 1.6
		post.position.y = 0.8
		isle.body.add_child(post)
		isle.body.rotation.y = turn
		isle.yaw = 0.0
		var at: Vector3 = a.rim(dir.rotated(UP, 0.5 * o.side), 2.0)
		a.keep(at, 1.6)
		lever = Items.lever(g, at, {"turn": atan2(-dir.x, -dir.z) + PI, "name": "wind crank", "quiet": true, "hidden": false, "then": func(_by = null): pull()})
		Yard.spot(n1 + ".1", isle.at - dir * (o.radius + 1.0), 1.4)
		Yard.spot(n1 + ".2", isle.at + side * 2.2, 1.6)
		Yard.spot(n1 + ".3", isle.at + dir * (o.radius + 1.0), 1.4)
		Yard.road(n1, n1 + ".1", "walk", open)
		Yard.road(n1 + ".1", n1 + ".2", "walk")
		Yard.road(n1 + ".2", n1 + ".3", "walk")
		Yard.road(n1 + ".3", n2, "walk", open)

	func open() -> bool:
		return absf(aim - turn) < 0.02 and lever.done

	func pull() -> void:
		if absf(aim - turn) > 0.02:
			return
		aim = turn - PI / 2 * o.side
		Yard.did("lever")
		g.turned(self)

	func _physics_process(d: float) -> void:
		if aim == turn:
			deep = 0.0
			return
		deep = minf(deep + d * 0.5, 0.55)
		turn = move_toward(turn, aim, minf(deep, 0.12 + absf(aim - turn) * 0.9) * d)
		isle.body.rotation.y = turn


# ---- the stair that rises when the arch is full ------------------------------------------------------------------------------------------------------------
class Stair extends Way:
	var list := []
	var up := -1.0

	func make() -> void:
		far = 200.0
		var n := 11
		var was := n1
		for k in n:
			var t := (k + 0.65) / (n + 0.3)
			var at: Vector3 = from.lerp(to, t) + side * o.side * sin(t * PI) * 5.0
			var s := box(Vector3(3.0, 0.5, 2.3))
			var b_ := mover(s, at - UP * 60.0, -0.25)
			b_.rotation.y = atan2(dir.x, dir.z) + o.side * cos(t * PI) * 0.6
			if not Make.blind:
				b_.add_child(Make.once("temple step", func(m):
					m.color = Color("d6cdbd")
					m.box("stone", Vector3(0, -0.13, 0), Vector3(3.0, 0.26, 2.3), 0.05)
					m.color = Color("a99d8c")
					m.box("stone", Vector3(0, -0.36, 0), Vector3(2.6, 0.26, 1.9), 0.08)
					m.color = Color("8d8274")
					m.box("stone", Vector3(0, -0.62, 0), Vector3(1.7, 0.34, 1.2), 0.12)
					m.color = Color("58c8f0")
					m.cut("glow", Transform3D(Basis(Vector3.RIGHT, -PI / 2), Vector3(0, 0.005, 0)), Make.star(0.34, 0.45, 4), 0.02, 0.004)))
			list.append({"body": b_, "at": at, "late": k * 0.22})
			if k % 2 == 1:
				var name_ := "%s.%d" % [n1, k]
				Yard.spot(name_, at, 1.4)
				Yard.road(was, name_, "jump", open)
				was = name_
		Yard.road(was, n2, "jump", open)

	func open() -> bool:
		return up > 4.0

	func rise() -> void:
		up = 0.0

	func _physics_process(d: float) -> void:
		if up < 0.0 or up > 5.0:
			return
		up += d
		for c in list:
			var x := clampf((up - c.late) / 1.6, 0.0, 1.0)
			if x > 0.0:
				var e := 1.0 - pow(1.0 - x, 3.0)
				c.body.global_position = c.at - UP * 34.0 * (1.0 - e)
