extends RefCounted
## What moves and what moves you: platforms, lifts, see-saws, wheels, falling floors, vanishing blocks, belts, springs, cannons,
## zip lines, ladders, poles, portals and pictures. Made through items.gd, where every setting is explained.
## Where a platform is follows from the clock alone, so it keeps its time while nobody looks.

const Base := preload("res://kit/items_base.gd")
const Make := preload("res://kit/items_make.gd")
const Here := preload("res://kit/items_move.gd")


## Seconds along a line of points, with a rest at each: where is it at time t? Used by platforms, saws, crushers.
class Track:
	var points := []
	var from := []  # [time of leaving, seconds under way]
	var wait := 1.0
	var whole := 0.0
	var round_ := false

	func _init(list: Array, speed: float, rest: float, loop: String) -> void:
		points = list.duplicate()
		wait = rest
		round_ = loop == "round"
		var way := points.duplicate()
		if round_:
			way.append(points[0])
		else:
			for i in range(points.size() - 2, -1, -1):
				way.append(points[i])
		points = way
		for i in way.size() - 1:
			var s: float = maxf(0.01, way[i].distance_to(way[i + 1]) / speed)
			from.append([whole + wait, s])
			whole += wait + s

	func at(t: float) -> Vector3:
		if from.is_empty():
			return points[0]
		var q := fposmod(t, whole)
		for i in from.size():
			if q < from[i][0]:
				return points[i]
			if q < from[i][0] + from[i][1]:
				var x: float = (q - from[i][0]) / from[i][1]
				if wait > 0.05:
					x = x * x * (3 - 2 * x)
				return points[i].lerp(points[i + 1], x)
		return points[-1]


static func slab(m, size: Vector3, look: String, c: Color) -> void:
	var h := size.y
	match look:
		"metal":
			m.color = c
			m.box("metal", Vector3(0, -h / 2, 0), size, 0.04)
			m.color = c.darkened(0.4)
			m.box("metal", Vector3(0, -h / 2, 0), Vector3(size.x + 0.04, h * 0.35, size.z + 0.04), 0.02)
			m.color = Make.COLORS.yellow
			for s in [-1, 1]:
				m.box("paint", Vector3(0, 0.003, s * (size.z / 2 - 0.1)), Vector3(size.x - 0.12, 0.012, 0.09), 0.003)
				m.box("paint", Vector3(s * (size.x / 2 - 0.1), 0.003, 0), Vector3(0.09, 0.012, size.z - 0.12), 0.003)
		"wood":
			m.color = c.darkened(0.25)
			for x in [-0.36, 0.36]:
				m.box("wood", Vector3(x * size.x, -h * 0.72, 0), Vector3(0.16, h * 0.55, size.z * 0.96), 0.02)
			var n := maxi(3, roundi(size.z / 0.32))
			for i in n:
				m.color = c.lightened(0.07 * (i * 7 % 3)) if i % 2 else c.darkened(0.05)
				m.box("wood", Vector3(0, -h * 0.22, -size.z / 2 + (i + 0.5) * size.z / n), Vector3(size.x, h * 0.44, size.z / n - 0.02), 0.02)
		"cloud":
			m.color = Color("f6f9ff")
			for i in 9:
				var a := TAU * i / 8
				var p := Vector3(cos(a) * size.x * 0.33, -h * 0.55, sin(a) * size.z * 0.33) if i < 8 else Vector3(0, -h * 0.5, 0)
				m.ball("cloth", p, minf(size.x, size.z) * (0.2 + 0.03 * (i % 3)), 0.62, 12)
			m.box("cloth", Vector3(0, -h * 0.3, 0), Vector3(size.x * 0.86, h * 0.6, size.z * 0.86), 0.12)
		_:  # stone
			m.color = c
			m.box("stone", Vector3(0, -h * 0.3, 0), Vector3(size.x, h * 0.6, size.z), 0.06)
			m.color = c.darkened(0.22)
			m.box("stone", Vector3(0, -h * 0.72, 0), Vector3(size.x * 0.86, h * 0.56, size.z * 0.86), 0.08)
			m.color = c.lightened(0.18)
			m.box("stone", Vector3(0, 0.0, 0), Vector3(size.x * 0.66, 0.03, size.z * 0.66), 0.01)


static func color_of(how: Dictionary, look: String) -> Color:
	return Make.tint(how.get("color"), {"metal": Color("8b97a8"), "wood": Color("a9743f"), "cloud": Color.WHITE}.get(look, Color("a39c8e")))


# ---- platforms and lifts ---------------------------------------------------------------------------------------------------
class Platform extends Base:
	var track: Track
	var body: PhysicsBody3D
	var size := Vector3(2.4, 0.35, 2.4)
	var base_ := Vector3.ZERO
	var shift := 0.0
	var go := true  # false: waits for a lever
	var s := 0.0  # lifts that are called: metres on the way
	var aim := 0
	var long_ := 0.0
	var rest := 0.0
	var fresh := true
	var by := "clock"

	func make() -> void:
		verb = "ride"
		size = how.get("size", size)
		base_ = position
		reach = maxf(size.x, size.z) * 0.5
		var look: String = how.get("look", "stone")
		var points: Array = how.get("track", [Vector3.ZERO, Vector3(0, 3, 0)])
		track = Track.new(points, how.get("speed", 2.0), how.get("wait", 1.2), how.get("loop", "back"))
		shift = how.get("shift", 0.0) * track.whole
		by = how.get("goes", "clock")
		var n: Node3D
		if how.has("model"):
			n = model(how.model)
		if n == null:
			n = Make.once("slab%s%s%s" % [size, look, how.get("color", "")], func(m): Here.slab(m, size, look, Here.color_of(how, look)))
		body = Base.solid(self, [[Vector3(0, -size.y / 2, 0), size]], true)
		body.add_child(n)
		clocked = by == "clock"
		if clocked:
			if how.get("still", false):  # waits at its first point for a lever
				stood_for = keeper.t
				halt(true)
		else:
			long_ = points[0].distance_to(points[-1])
			go = by != "lever"
		_rail(points)

	func far() -> float:
		return 70.0

	func _rail(points: Array) -> void:
		var kind: String = how.get("rail", "line")
		if kind == "" or Make.blind:
			return
		var m := Make.new()
		var way := points.duplicate()
		if how.get("loop", "") == "round":
			way.append(points[0])
		var under := Vector3(0, -size.y - 0.1, 0)
		for i in way.size() - 1:
			var a: Vector3 = way[i]
			var b: Vector3 = way[i + 1]
			m.color = Color("3d424d")
			if absf(b.y - a.y) > 0.8 * a.distance_to(b):  # up and down: two posts behind
				for x in [-0.42, 0.42]:
					m.tube("metal", a + Vector3(x * size.x, -size.y, size.z / 2 + 0.09), b + Vector3(x * size.x, 0.1, size.z / 2 + 0.09), 0.05, 8)
				var n := int(a.distance_to(b) / 1.2)
				for k in n + 1:
					m.box("metal", a.lerp(b, float(k) / maxi(1, n)) + Vector3(0, 0, size.z / 2 + 0.09), Vector3(size.x * 0.84, 0.05, 0.05), 0.01)
			else:
				m.tube("metal", a + under, b + under, 0.04, 6)
		m.color = Make.COLORS.yellow
		for p in points:
			m.ball("paint", p + under, 0.1, 1.0, 10)
		var r := m.node()
		r.rotation.y = 0
		add_child(r)

	## Where the platform's top is now.
	func top() -> Vector3:
		return body.global_position

	## For roads: is it within reach of this point now? A platform that goes by itself always comes back.
	func at_point(i: int) -> bool:
		return body.position.distance_to(how.track[i]) < 0.6

	func switch(on: bool, _by: Node = null) -> void:  # called by a lever
		if clocked:
			halt(not on)
		else:
			go = true
			aim = 1 if on else 0
		busy = true
		if on and not done:
			happen(_by)

	func _physics_process(d: float) -> void:
		if clocked:
			body.position = track.at(time() + shift)
			return
		var points: Array = how.track
		if by == "stand":  # goes when somebody stands on it, comes back when nobody does
			var on := false
			for b in keeper.folk:
				if is_instance_valid(b):
					var p: Vector3 = body.to_local(b.global_position)
					if absf(p.x) < size.x / 2 + 0.1 and absf(p.z) < size.z / 2 + 0.1 and p.y > -0.3 and p.y < 0.5:
						on = true
			rest = rest + d if on or s > 0.0 else 0.0
			if on:
				if fresh and (s <= 0.0 or s >= long_) and rest > how.get("wait", 0.8):
					aim = 1 if s <= 0.0 else 0
					rest = 0.0
					fresh = false  # one has to step off before it goes again
					if not done:
						happen(Yard.me)
			else:
				if s <= 0.0 or s >= long_:
					fresh = true
				if rest > how.get("back", 4.0):
					aim = 0
					rest = 0.0
		elif by == "lever" and not go:
			return
		s = move_toward(s, long_ * aim, d * how.get("speed", 2.0))
		var x := s / long_
		body.position = points[0].lerp(points[-1], x * x * (3 - 2 * x))
		busy = s > 0.0 and s < long_

	func want(deep := 0) -> Dictionary:
		var w := super(deep)
		if w.get("at") == self:
			w.at = body
			w.radius = 0.4
		return w


# ---- see-saw, wheel ----------------------------------------------------------------------------------------------------------
class SeeSaw extends Base:
	var body: PhysicsBody3D
	var long_ := 6.0
	var wide := 1.6
	var high := 0.8
	var v := 0.0

	func make() -> void:
		verb = "cross"
		long_ = how.get("long", long_)
		wide = how.get("wide", wide)
		high = how.get("high", high)
		reach = long_ / 2
		var look: String = how.get("look", "wood")
		var m := Make.new()
		m.color = Color("77716a")
		m.cut("stone", Transform3D(Basis(Vector3.UP, 0.0), Vector3(0, 0, 0)), PackedVector2Array([Vector2(-0.7, 0), Vector2(-0.18, high - 0.12), Vector2(0.18, high - 0.12), Vector2(0.7, 0)]), wide * 0.8, 0.05)
		m.color = Make.COLORS.gold
		m.tube("metal", Vector3(0, high - 0.1, -wide * 0.55), Vector3(0, high - 0.1, wide * 0.55), 0.09, 14)
		add_child(m.node())
		solid(self, [[Vector3(0, high * 0.4, 0), Vector3(0.7, high * 0.8, wide * 0.8)]])
		body = Base.solid(self, [[Vector3(0, 0, 0), Vector3(long_, 0.16, wide)]], true)
		body.position.y = high + 0.02
		body.add_child(Make.once("saw%s%s" % [long_, wide], func(q): q.base = Transform3D(Basis(Vector3.UP, PI / 2), Vector3(0, 0.08, 0)); Here.slab(q, Vector3(wide, 0.16, long_), look, Here.color_of(how, look))))

	func _physics_process(d: float) -> void:
		var pull := 0.0
		for b in keeper.folk + get_tree().get_nodes_in_group("weight"):
			if is_instance_valid(b):
				var p: Vector3 = body.to_local(b.global_position)
				if absf(p.x) < long_ / 2 + 0.2 and absf(p.z) < wide / 2 + 0.2 and absf(p.y - 0.1) < 0.45:
					pull -= p.x * b.get_meta("kilos", 60.0) / 60.0
		var a := body.rotation.z
		v += (pull * 1.1 - a * how.get("stiff", 1.2) - v * 2.2) * d
		var most := asin(clampf((high - 0.1) / (long_ / 2), 0.05, 0.6))
		a += v * d
		if absf(a) > most:
			a = signf(a) * most
			v = 0.0
		body.rotation.z = a


class Wheel extends Base:
	var body: PhysicsBody3D
	var seats := []
	var radius := 3.0
	var kind := "seats"
	var speed := 0.5

	func make() -> void:
		verb = "ride"
		clocked = true
		kind = how.get("kind", "seats")
		radius = how.get("radius", 3.0)
		speed = how.get("speed", 0.5)
		reach = radius
		var look: String = how.get("look", "wood")
		var c := Here.color_of(how, look)
		if kind == "seats":  # upright, its platforms stay level
			var hub := Node3D.new()
			hub.name = "hub"
			add_child(hub)
			var n: int = how.get("n", 6)
			var size: Vector3 = how.get("size", Vector3(1.5, 0.2, 1.8))
			var m := Make.new()
			for z in [-1, 1]:
				var q := Vector3(0, 0, z * (size.z / 2 + 0.14))
				m.color = c.darkened(0.15)
				m.ring("wood", Transform3D(Basis(Vector3.RIGHT, PI / 2), q), radius * 0.98, 0.07, 32)
				for i in n:
					var a := TAU * i / n
					m.tube("wood", q, q + Vector3(cos(a), sin(a), 0) * radius, 0.055, 8)
			m.color = Color("555c69")
			m.tube("metal", Vector3(0, 0, -size.z / 2 - 0.35), Vector3(0, 0, size.z / 2 + 0.35), 0.2, 16)
			hub.add_child(m.node())
			for i in n:
				var b := Base.solid(self, [[Vector3(0, -size.y / 2, 0), size]], true)
				b.add_child(Make.once("seat%s%s" % [size, look], func(q): Here.slab(q, size, look, c)))
				seats.append(b)
		elif kind == "disc":  # flat, turns with whoever stands on it
			body = Base.solid(self, [[Vector3(0, -0.15, 0), radius, 0.3]], true)
			var m := Make.new()
			m.color = c.darkened(0.2)
			m.turned("metal", Vector3(0, -0.3, 0), [[0, 0], [radius - 0.05, 0], [radius, 0.05], [radius, 0.25], [radius - 0.05, 0.3], [0, 0.3]], 40)
			for i in 8:
				m.color = c.lightened(0.15) if i % 2 else Make.COLORS.yellow
				var a := TAU * i / 8
				m.cut("paint", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 0.004, 0)), PackedVector2Array([Vector2.from_angle(a) * 0.4, Vector2.from_angle(a) * (radius - 0.2), Vector2.from_angle(a + 0.26) * (radius - 0.2), Vector2.from_angle(a + 0.52) * (radius - 0.2), Vector2.from_angle(a + 0.52) * 0.4]), 0.012, 0.002)
			body.add_child(m.node())
		else:  # drum: a rolling log to run on, along x
			var long_: float = how.get("long", 5.0)
			body = Base.solid(self, [[Transform3D(Basis(Vector3.BACK, PI / 2), Vector3.ZERO), radius, long_]], true)
			var m := Make.new()
			for i in 14:
				m.color = c.lightened(0.09 * (i % 2)) if i % 7 else Make.COLORS.red
				var a := TAU * i / 14
				m.box("wood", Transform3D(Basis(Vector3.RIGHT, a), Vector3(0, cos(a), sin(a)) * radius * 0.97), Vector3(long_, 0.09, TAU * radius / 14 - 0.02), 0.02)
			m.color = c.darkened(0.3)
			m.tube("wood", Vector3(-long_ / 2 + 0.03, 0, 0), Vector3(long_ / 2 - 0.03, 0, 0), radius * 0.95, 24)
			m.color = Color("4b515d")
			for x in [-0.42, 0.0, 0.42]:
				m.ring("metal", Transform3D(Basis(Vector3.BACK, PI / 2), Vector3(x * long_, 0, 0)), radius * 0.99, 0.05, 28)
			body.add_child(m.node())

	func far() -> float:
		return 60.0

	func switch(on: bool, by: Node = null) -> void:
		halt(not on)
		if on and not done:
			happen(by)

	func _physics_process(_d: float) -> void:
		var a := wrapf(time() * speed + how.get("shift", 0.0) * TAU, 0, TAU)
		if kind == "seats":
			get_node("hub").rotation.z = a
			for i in seats.size():
				var q := a + TAU * i / seats.size()
				seats[i].position = Vector3(cos(q), sin(q), 0) * radius
		elif kind == "disc":
			body.rotation.y = a
		else:
			body.rotation.x = a


# ---- floors one cannot trust -----------------------------------------------------------------------------------------------------
class Falling extends Base:
	var body: PhysicsBody3D
	var size := Vector3(2, 0.35, 2)
	var t := -1.0
	var v := 0.0

	func make() -> void:
		size = how.get("size", size)
		var look: String = how.get("look", "stone")
		body = Base.solid(self, [[Vector3(0, -size.y / 2, 0), size]], true)
		body.add_child(Make.once("fall%s%s%s" % [size, look, how.get("color", "")], func(m):
			Here.slab(m, size, look, Here.color_of(how, look))
			m.color = Color("2a2622")
			var p := Vector3(-size.x * 0.42, 0.018, -size.z * 0.1)  # cracks tell what it is
			for i in 6:
				var to := p + Vector3(size.x * 0.14, 0, size.z * [0.13, -0.2, 0.22, 0.1, -0.25, 0.08][i])
				m.tube("paint", p, to, 0.016, 4)
				if i % 2:
					m.tube("paint", to, to + Vector3(-size.x * 0.05, 0, size.z * 0.24 * (1 if i % 4 == 1 else -1)), 0.012, 4)
				p = to))

	func _physics_process(d: float) -> void:
		if t < 0.0:
			for b in keeper.folk:
				if is_instance_valid(b):
					var p := to_local(b.global_position)
					if absf(p.x) < size.x / 2 + 0.15 and absf(p.z) < size.z / 2 + 0.15 and p.y > -0.1 and p.y < 0.18:
						t = 0.0
						busy = true
						happen(b)
			return
		t += d
		var hold_: float = how.get("holds", 0.7)
		if t < hold_:  # it trembles
			body.position.x = 0.035 * sin(t * 70.0)
			if fmod(t, 0.15) < d:
				Make.bits(self, Vector3(0, -size.y, 0), Color("8a8478"), 0.2)
		elif t < hold_ + 2.0:
			v -= 20.0 * d
			body.position.y += v * d
		elif t < hold_ + how.get("again", 3.5):
			body.position = Vector3(0, -500, 0)
		else:
			body.position = Vector3.ZERO
			v = 0.0
			t = -1.0
			busy = false
			Make.puff(self, Vector3(0, 0.1, 0))


class Vanish extends Base:  # there and gone in a rhythm
	var body: PhysicsBody3D
	var fig: MeshInstance3D
	var size := Vector3(2, 0.4, 2)
	var on := true

	func make() -> void:
		size = how.get("size", size)
		body = Base.solid(self, [[Vector3(0, -size.y / 2, 0), size]])
		var c := Make.tint(how.get("color"), Make.COLORS.cyan)
		fig = Make.once("vanish%s%s" % [size, c], func(m):
			m.color = c
			m.box("shiny", Vector3(0, -size.y / 2, 0), size - Vector3(0.06, 0.02, 0.06), 0.06)
			m.color = c.lightened(0.55)
			for a in 4:
				var b := Basis(Vector3.UP, PI / 2 * a)
				m.box("glow", Transform3D(b, b * Vector3(0, 0.0, (size.z if a % 2 == 0 else size.x) / 2 - 0.05)), Vector3((size.x if a % 2 == 0 else size.z) - 0.02, 0.05, 0.06), 0.015))
		add_child(fig)

	func far() -> float:
		return 60.0

	func _physics_process(_d: float) -> void:
		var a: float = how.get("on", 2.5)
		var b: float = how.get("off", 2.0)
		var t := fposmod(keeper.t + how.get("shift", 0.0) * (a + b), a + b)
		var now := t < a
		if now != on:
			on = now
			body.collision_layer = 1 if on else 0
			if not on:
				Make.burst(self, Vector3(0, -size.y / 2, 0), {"color": Make.tint(how.get("color"), Make.COLORS.cyan), "n": 14, "speed": 1.6, "size": 0.16, "area": size / 2})
		if not Make.blind:
			fig.visible = on
			fig.transparency = 0.0 if a - t > 0.9 else 0.45 if fposmod(t, 0.24) < 0.12 else 0.05


class Belt extends Base:
	var body: StaticBody3D

	func make() -> void:
		var size: Vector3 = how.get("size", Vector3(2.0, 0.4, 6.0))  # runs toward -z
		var speed: float = how.get("speed", 2.5)
		reach = size.z / 2
		body = Base.solid(self, [[Vector3(0, -size.y / 2, 0), size]])
		body.constant_linear_velocity = global_basis * Vector3(0, 0, -speed)
		var m := Make.new()
		m.color = Color("59616e")
		for x in [-1, 1]:
			m.box("metal", Vector3(x * (size.x / 2 + 0.06), -size.y / 2 + 0.05, 0), Vector3(0.16, size.y, size.z), 0.03)
		m.color = Make.COLORS.yellow
		for x in [-1, 1]:
			m.box("paint", Vector3(x * (size.x / 2 + 0.06), size.y * 0.02 + 0.06, 0), Vector3(0.1, 0.012, size.z - 0.1), 0.003)
		m.color = Color("2a2e36")
		for z in [-1, 1]:
			m.tube("metal", Vector3(-size.x / 2, -size.y / 2, z * (size.z / 2 - size.y * 0.45)), Vector3(size.x / 2, -size.y / 2, z * (size.z / 2 - size.y * 0.45)), size.y * 0.47, 16)
		add_child(m.node())
		if not Make.blind:
			var top := MeshInstance3D.new()
			top.mesh = PlaneMesh.new()
			top.mesh.size = Vector2(size.x, size.z - size.y * 0.5)
			top.position.y = 0.012
			var s := ShaderMaterial.new()
			s.shader = Shader.new()
			s.shader.code = "shader_type spatial;
uniform float speed; uniform vec2 size; uniform vec3 light : source_color;
void fragment() {
	vec2 p = UV * size; p.y += TIME * speed;
	float a = fract(p.y / 1.0 + abs(p.x - size.x * 0.5) * 0.7);
	float arrow = step(a, 0.22) * step(abs(p.x - size.x * 0.5), size.x * 0.32);
	float rib = 0.75 + 0.25 * step(0.12, fract(p.y * 5.0));
	ALBEDO = mix(vec3(0.045, 0.05, 0.06) * rib, light, arrow); ROUGHNESS = 0.8; }"
			s.set_shader_parameter("speed", speed)
			s.set_shader_parameter("size", Vector2(size.x, size.z))
			s.set_shader_parameter("light", Make.tint(how.get("color"), Make.COLORS.yellow))
			top.material_override = s
			add_child(top)


# ---- what throws you ----------------------------------------------------------------------------------------------------------------
class Spring extends Base:
	var top: Node3D
	var wire: Node3D
	var t := 0.0

	func make() -> void:
		verb = "jump on"
		reach = 0.8
		var c := Make.tint(how.get("color"), Make.COLORS.red)
		var m := Make.new()
		m.color = Color("4a505c")
		m.turned("metal", Vector3.ZERO, [[0, 0], [0.55, 0], [0.55, 0.08], [0.48, 0.12], [0, 0.12]], 24)
		add_child(m.node())
		wire = Make.once("wire", func(q): q.color = Color("c8d0da"); q.coil("metal", Vector3.ZERO, 0.26, 0.34, 4.0, 0.032))
		wire.position.y = 0.1
		add_child(wire)
		top = Make.once("spring%s" % c, func(q):
			q.color = c
			q.turned("shiny", Vector3.ZERO, [[0, 0], [0.5, 0], [0.56, 0.05], [0.5, 0.12], [0, 0.13]], 28)
			q.color = Color("fff3d0")
			q.cut("paint", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 0.13, 0)), Make.star(0.34), 0.015, 0.003))
		top.position.y = 0.42
		add_child(top)
		solid(self, [[Vector3(0, 0.2, 0), 0.52, 0.4]])

	func _physics_process(d: float) -> void:
		t -= d
		if t <= 0.0:
			for b in keeper.folk:
				if is_instance_valid(b):
					var p := to_local(b.global_position)
					var off := Vector2(p.x, p.z)
					if off.length() > 1.0 or not b.get("velocity") is Vector3 or b.velocity.y > 0.5:
						continue
					var go: Vector3 = global_basis.inverse() * b.velocity
					if off.length() < 0.75 and p.y > 0.2 and p.y < 0.62 or absf(p.y) < 0.2 and Vector2(go.x, go.z).dot(off.normalized()) < -0.5:  # on it, or running into it
						t = 0.45
						busy = true
						var g: float = b.s.gravity if b.get("s") is Dictionary and "gravity" in b.s else how.get("gravity", 24.0)
						if how.has("to"):  # throws to this place
							keeper.throw_to(b, Here.arc(b.global_position, how.to, how.get("up", 4.0), g), how.to)
						else:
							shove(b, Vector3(b.velocity.x, sqrt(2.0 * g * how.get("up", 4.0)), b.velocity.z))
						Make.burst(self, Vector3(0, 0.5, 0), {"color": Color.WHITE, "n": 12, "speed": 3.0, "size": 0.13, "spread": 60.0})
						happen(b)
		else:
			busy = true
		var y := 0.42 if t <= 0.0 else 0.42 + 0.34 * exp(-6.0 * (0.45 - t)) * cos((0.45 - t) * 34.0)
		top.position.y = y
		wire.scale.y = (y - 0.08) / 0.34
		if t <= 0.0:
			busy = false


## The throw that goes from a to b and rises `up` metres above the higher of the two.
static func arc(a: Vector3, b: Vector3, up: float, g := 24.0) -> Vector3:
	var top := maxf(a.y, b.y) + up
	var vy := sqrt(2.0 * g * (top - a.y))
	var t := vy / g + sqrt(2.0 * (top - b.y) / g)
	return Vector3((b.x - a.x) / t, vy, (b.z - a.z) / t)


class Cannon extends Base:
	var barrel: Node3D
	var by: Node3D
	var t := 0.0
	var way := Vector3.ZERO

	func make() -> void:
		verb = "climb into"
		reach = 1.7
		var c := Make.tint(how.get("color"), Color("33363f"))
		var m := Make.new()
		m.color = Color("8a5a30")
		for x in [-1, 1]:
			m.box("wood", Vector3(x * 0.5, 0.35, 0), Vector3(0.14, 0.7, 1.0), 0.05)
			m.color = Make.COLORS.gold
			m.tube("gold", Vector3(x * 0.4, 0.68, 0), Vector3(x * 0.62, 0.68, 0), 0.12, 14)
			m.color = Color("8a5a30")
		m.color = Color("77716a")
		m.turned("stone", Vector3.ZERO, [[0, 0], [0.95, 0], [0.95, 0.1], [0.85, 0.16], [0, 0.16]], 24)
		add_child(m.node())
		barrel = Node3D.new()
		barrel.position.y = 0.72
		var b := Make.new()
		b.color = c
		b.turned("metal", Vector3(0, -0.5, 0), [[0, 0], [0.3, 0.02], [0.42, 0.14], [0.44, 0.4], [0.38, 1.2], [0.46, 1.24], [0.46, 1.36], [0.34, 1.36], [0.34, 0.5], [0, 0.5]], 24)
		b.color = Make.COLORS.gold
		b.ring("gold", Vector3(0, 0.0, 0), 0.43, 0.03, 24)
		b.ring("gold", Vector3(0, 0.45, 0), 0.41, 0.03, 24)
		barrel.add_child(b.node())
		add_child(barrel)
		solid(self, [[Vector3(0, 0.35, 0), 0.6, 0.7]])
		usable()
		var to: Vector3 = how.get("to", global_position + global_basis * Vector3(0, 0, -14))
		way = Here.arc(global_position + Vector3(0, 1.4, 0), to, how.get("up", 4.0), how.get("gravity", 24.0))
		var l := global_basis.inverse() * way.normalized()
		barrel.basis = Basis(Quaternion(Vector3.UP, l))

	func hint() -> String:
		return "Climb in"

	func use(b: Node = null) -> bool:
		if by:
			return false
		by = b
		t = 0.0
		busy = true
		hold(b, true)
		b.visible = false
		b.global_position = global_position + Vector3(0, 0.75, 0)
		if not Make.blind:
			Make.burst(barrel, Vector3(0, -0.45, 0), {"once": false, "color": Color(1, 0.8, 0.3), "n": 10, "speed": 1.6, "life": 0.35, "size": 0.09})
		return true

	func _physics_process(d: float) -> void:
		if by == null:
			return
		if not is_instance_valid(by):
			by = null
			return
		t += d
		barrel.scale = Vector3.ONE * (1.0 + 0.04 * sin(t * 24.0))
		if t > how.get("fuse", 0.9):
			barrel.scale = Vector3.ONE
			for c in barrel.get_children().slice(1):
				c.queue_free()
			var b := by
			by = null
			b.visible = true
			hold(b, false)
			b.global_position = global_position + Vector3(0, 0.72, 0) + way.normalized() * 1.2
			var to: Vector3 = how.get("to", global_position + global_basis * Vector3(0, 0, -14))
			keeper.throw_to(b, Here.arc(b.global_position, to, how.get("up", 4.0), b.s.gravity if b.get("s") is Dictionary and "gravity" in b.s else how.get("gravity", 24.0)), to)
			var p := position + Vector3(0, 0.72, 0) + way.normalized() * 1.1
			Make.puff(get_parent(), p, Color(0.85, 0.83, 0.8), 1.8)
			Make.flash(get_parent(), p, Color(1, 0.7, 0.3), 2.5)
			busy = false
			happen(b)


class ZipLine extends Base:
	var by: Node3D
	var s := 0.0
	var v := 0.0
	var end_ := Vector3.ZERO  # in its own space
	var grip: Node3D
	var high := 2.4
	var rest := 0.0

	func make() -> void:
		verb = "ride"
		reach = 1.8
		high = how.get("high", 2.4)
		end_ = to_local(how.get("to", global_position + Vector3(0, -3, -12)))
		var m := Make.new()
		m.color = Color("7a5230")
		for p in [Vector3.ZERO, end_]:
			m.tube("wood", p + Vector3(0.55, -0.3, 0), p + Vector3(0.55, high + 0.35, 0), 0.09, 10)
			m.box("wood", p + Vector3(0.27, high + 0.12, 0), Vector3(0.75, 0.12, 0.14), 0.03)
			m.color = Make.COLORS.gold
			m.ball("gold", p + Vector3(0.55, high + 0.42, 0), 0.12, 1.0, 12)
			m.color = Color("7a5230")
		m.color = Color("30343c")
		var was := Vector3(0, high, 0)
		for i in range(1, 13):
			var p := line(i / 12.0) + Vector3(0, high, 0)
			m.tube("metal", was, p, 0.022, 6)
			was = p
		add_child(m.node())
		grip = Make.once("grip", func(q):
			q.color = Color("c33b2f")
			q.tube("shiny", Vector3(-0.22, -0.34, 0), Vector3(0.22, -0.34, 0), 0.032, 10)
			q.color = Color("8f98a5")
			q.tube("metal", Vector3(-0.17, -0.34, 0), Vector3(0, 0.02, 0), 0.016, 6)
			q.tube("metal", Vector3(0.17, -0.34, 0), Vector3(0, 0.02, 0), 0.016, 6)
			q.ball("metal", Vector3(0, 0.02, 0), 0.05, 1.0, 10))
		grip.position = Vector3(0, high, 0)
		add_child(grip)
		usable()

	func line(x: float) -> Vector3:  # the rope hangs through a little
		return Vector3(end_.x * x, end_.y * x - how.get("sag", 0.04) * end_.length() * 4.0 * x * (1.0 - x), end_.z * x)

	func far() -> float:
		return 14.0

	func hint() -> String:
		return "Hold on"

	func use(b: Node = null) -> bool:
		if by:
			return false
		by = b
		s = 0.0
		v = 2.0
		busy = true
		hold(b, true)
		happen(b)
		return true

	func _physics_process(d: float) -> void:
		if by == null:
			grip.position = grip.position.move_toward(Vector3(0, high, 0), 6.0 * d) if s == 0.0 else grip.position
			return
		var long_ := end_.length()
		v = minf(v + 7.0 * d, how.get("speed", 11.0))
		s += v * d
		var p := line(minf(1.0, s / long_))
		grip.position = p + Vector3(0, high, 0)
		var tall: float = Yard.tall
		by.global_position = to_global(p + Vector3(0, high - 0.36 - tall * 1.05, 0))
		if s >= long_ - 0.6 or s > 2.0 and by == Yard.me and Input.is_action_just_pressed("a"):
			var b := by
			by = null
			s = 0.0
			busy = false
			hold(b, false)
			shove(b, global_basis * (end_.normalized() * minf(v, 6.0)) + Vector3(0, 2.0, 0))


# ---- ladders, poles ---------------------------------------------------------------------------------------------------------------------
class Ladder extends Base:  # climbed by hero.gd (group "climb"); a body without that skill can be moved with climb(by, d, updown)
	func make() -> void:
		verb = "climb"
		var high: float = how.get("high", 3.0)
		var wide: float = how.get("wide", 0.6)
		var kind: String = how.get("kind", "ladder")
		var c := Make.tint(how.get("color"), Color("9a6a3a") if kind != "pole" else Color("c9d0d8"))
		var m := Make.new()
		m.color = c
		if kind == "pole":
			m.tube("metal", Vector3.ZERO, Vector3(0, high, 0), 0.09, 14)
			m.color = Make.COLORS.gold
			m.ball("gold", Vector3(0, high + 0.05, 0), 0.15)
			m.turned("stone", Vector3.ZERO, [[0, 0], [0.32, 0], [0.32, 0.1], [0.12, 0.16], [0, 0.16]], 18)
		elif kind == "vine":
			for i in 5:
				var x := (i - 2) * wide / 4.5
				var p := Vector3(x, 0.05, 0)
				for k in range(1, 9):
					var to := Vector3(x + 0.07 * sin(k * 2.1 + i), high * k / 8, 0.02 * cos(k * 1.7 + i))
					m.color = Color("4d7a35").lightened(0.05 * (i % 3))
					m.tube("cloth", p, to, 0.025, 6)
					m.color = Color("5f9a3c").lightened(0.08 * (k % 3))
					m.ball("cloth", Transform3D(Basis(Vector3.BACK, k * 1.3 + i), to), 0.09, 0.4, 8)
					p = to
		else:
			for x in [-1, 1]:
				m.tube("wood", Vector3(x * wide / 2, 0, 0), Vector3(x * wide / 2, high + (0.7 if how.get("over", false) else 0.05), 0), 0.045, 10)
			var n := int(high / 0.3)
			for i in n:
				m.color = c.lightened(0.12) if i % 2 else c
				m.tube("wood", Vector3(-wide / 2, 0.18 + i * 0.3, 0), Vector3(wide / 2, 0.18 + i * 0.3, 0), 0.028, 8)
		add_child(m.node())
		var b := solid(self, [[Vector3(0, high / 2, 0), 0.12, high]] if kind == "pole" else [[Vector3(0, high / 2, 0), Vector3(wide + 0.1, high, 0.1)]])
		b.add_to_group("climb")
		if kind == "pole":
			b.add_to_group("pole")
		side = Vector3(0, 0, -0.5)
		reach = 1.2


# ---- doors to elsewhere -------------------------------------------------------------------------------------------------------------------
class Portal extends Base:
	var other: Portal
	var rest := 0.0
	var wide := 1.5
	var high := 2.3
	var glass: MeshInstance3D
	var gone: Node3D
	var t := 0.0

	func make() -> void:
		verb = "enter"
		var kind: String = how.get("kind", "ring")
		wide = how.get("wide", 1.6 if kind == "ring" else 2.2)
		high = how.get("high", 2.4 if kind == "ring" else 1.9)
		reach = 0.8
		var c := Make.tint(how.get("color"), Make.COLORS.purple)
		var m := Make.new()
		var lift := 0.0
		if kind == "picture":  # a painting on a wall; its foot is `sill` metres above the ground
			lift = how.get("sill", 0.5)
			m.color = Make.COLORS.gold
			for a in 4:
				var b := Basis(Vector3.BACK, PI / 2 * a)
				var w := wide if a % 2 == 0 else high
				var h := high if a % 2 == 0 else wide
				m.box("gold", Transform3D(b, Vector3(0, lift + high / 2, 0) + b * Vector3(0, h / 2 + 0.05, 0)), Vector3(w + 0.3, 0.17, 0.2), 0.05)
				m.color = Make.COLORS.gold.darkened(0.25)
				m.box("gold", Transform3D(b, Vector3(0, lift + high / 2, -0.01) + b * Vector3(0, h / 2 - 0.04, 0)), Vector3(w + 0.02, 0.05, 0.2), 0.01)
				m.color = Make.COLORS.gold
				m.ball("gold", Vector3(0, lift + high / 2, -0.06) + b * Vector3(w / 2 + 0.05, h / 2 + 0.05, 0), 0.12, 1.0, 12)
		else:
			m.color = Make.tint(how.get("frame"), Color("6f6a78"))
			for i in 14:
				var a := PI * 1.5 + TAU * (i + 0.5) / 14
				var p := Vector3(cos(a) * (wide / 2 + 0.16), high / 2 + 0.12 + sin(a) * (high / 2 + 0.1), 0)
				m.color = Make.tint(how.get("frame"), Color("6f6a78")).lightened(0.08 * (i % 2))
				m.box("stone", Transform3D(Basis(Vector3.BACK, a), p), Vector3(0.36, TAU * (wide + high) / 4 / 14 + 0.11, 0.42), 0.06)
				if i % 2:
					m.color = c.lightened(0.3)
					m.ball("glow", p * Vector3(1, 1, 0) + Vector3(0, 0, -0.22), 0.055, 1.0, 8)
			m.color = Color("5b5665")
			m.box("stone", Vector3(0, 0.05, 0), Vector3(wide * 0.95, 0.1, 0.9), 0.03)
		add_child(m.node())
		if not Make.blind:
			glass = MeshInstance3D.new()
			var o := PackedVector2Array()
			if kind == "picture":
				o = PackedVector2Array([Vector2(-wide / 2, 0), Vector2(wide / 2, 0), Vector2(wide / 2, high), Vector2(-wide / 2, high)])
			else:
				for i in 28:
					o.append(Vector2(cos(TAU * i / 28) * wide / 2, high / 2 + 0.12 + sin(TAU * i / 28) * high / 2))
			glass.mesh = _sheet(o)
			glass.position = Vector3(0, lift, 0)
			var s := ShaderMaterial.new()
			s.shader = Shader.new()
			s.shader.code = PAINT if kind == "picture" else SWIRL
			s.set_shader_parameter("tint", c)
			s.set_shader_parameter("sky", Make.tint(how.get("sky"), Color("6fb7ee")))
			s.set_shader_parameter("land", Make.tint(how.get("land"), Color("4c9a45")))
			s.set_shader_parameter("sun", Make.tint(how.get("sun"), Color("fff0b0")))
			if how.has("picture"):
				s.set_shader_parameter("own", how.picture)
				s.set_shader_parameter("has_own", true)
			glass.material_override = s
			add_child(glass)
			Make.lamp(self, Vector3(0, lift + high / 2, -0.7), c, 3.5, 1.0)
		if kind == "picture":
			solid(self, [[Vector3(0, lift / 2, 0.08), Vector3(wide + 0.3, maxf(0.05, lift), 0.1)]])
		if how.get("to") is Portal:
			other = how.to
			other.other = self

	const SWIRL := "shader_type spatial; render_mode cull_disabled, unshaded;
uniform vec3 tint : source_color; uniform vec3 sky : source_color; uniform vec3 land : source_color; uniform vec3 sun : source_color;
void fragment() { vec2 p = UV * 2.0 - 1.0; float r = length(p); float a = atan(p.y, p.x) + 3.0 / (r + 0.35) - TIME * 1.6;
	float s = 0.5 + 0.5 * sin(a * 3.0 + r * 6.0); float q = 0.5 + 0.5 * sin(a * 5.0 - r * 9.0 + TIME);
	vec3 c = mix(tint * 0.25, tint * 1.5, s * s); c += vec3(0.9, 0.95, 1.0) * pow(q * s, 5.0) * 0.8 + vec3(1.0) * smoothstep(0.35, 0.0, r) * 0.7;
	ALBEDO = c; ALPHA = smoothstep(1.02, 0.9, r) * 0.95; }"
	const PAINT := "shader_type spatial; render_mode cull_disabled;
uniform vec3 tint : source_color; uniform vec3 sky : source_color; uniform vec3 land : source_color; uniform vec3 sun : source_color;
uniform sampler2D own : source_color; uniform bool has_own = false; instance uniform float splash = 0.0;
float hill(float x, float k) { return 0.5 + 0.5 * sin(x * (3.0 + k) + k * 2.1) * 0.6 + 0.2 * sin(x * (7.0 + k * 2.0) + k); }
void fragment() { vec2 u = UV; float r = length((u - 0.5) * vec2(1.2, 1.0));
	float w = sin(r * 34.0 - TIME * 7.0) * (0.004 + 0.03 * splash) * smoothstep(0.75, 0.0, r); u += normalize(u - 0.5 + 0.0001) * w;
	vec3 c = mix(sky * 1.15, sky * 0.7 + 0.2, u.y); c = mix(c, sun, smoothstep(0.1, 0.085, length((u - vec2(0.74, 0.24)) * vec2(1.2, 1.0))));
	c = mix(c, mix(land, sky, 0.45), step(1.0 - 0.62 * hill(u.x, 1.0) + 0.1, u.y)); c = mix(c, land * 0.8, step(1.0 - 0.42 * hill(u.x + 0.4, 3.0) + 0.05, u.y));
	c = mix(c, tint, step(abs(u.x - 0.32) * 6.0 + 0.45, u.y) * step(u.y, 0.78));
	if (has_own) { c = texture(own, u).rgb; }
	ALBEDO = c + w * 6.0; ROUGHNESS = 0.35; EMISSION = c * 0.25; }"

	func _sheet(o: PackedVector2Array) -> ArrayMesh:
		var lo := o[0]
		var hi := o[0]
		for p in o:
			lo = lo.min(p)
			hi = hi.max(p)
		var s := SurfaceTool.new()
		s.begin(Mesh.PRIMITIVE_TRIANGLES)
		for i in Geometry2D.triangulate_polygon(o):
			s.set_normal(Vector3(0, 0, -1))
			s.set_uv(Vector2(1.0 - (o[i].x - lo.x) / (hi.x - lo.x), 1.0 - (o[i].y - lo.y) / (hi.y - lo.y)))
			s.add_vertex(Vector3(o[i].x, o[i].y, 0))
		return s.commit()

	func _physics_process(d: float) -> void:
		rest -= d
		if gone:
			t += d
			power_(minf(1.0, t * 3.0))
			if t > 0.35:
				var b := gone
				gone = null
				t = 0.0
				busy = false
				hold(b, false)
				b.visible = true
				_go(b)
				power_(0.0)
			return
		if rest > 0.0 or not how.get("open", true):
			return
		for b in keeper.folk:
			if is_instance_valid(b):
				var p := to_local(b.global_position)
				var lift: float = how.get("sill", 0.5) if how.get("kind", "") == "picture" else 0.0
				if absf(p.x) < wide / 2 and absf(p.z) < 0.35 + (0.25 if lift else 0.0) and p.y > lift - 0.5 * Yard.tall and p.y < lift + high - 0.3:
					rest = 1.0
					if other:
						other.rest = 1.2
					gone = b
					t = 0.0
					busy = true
					hold(b, true)
					b.visible = false
					Make.sparkle(self, Vector3(0, lift + high / 2, -0.2), Make.tint(how.get("color"), Make.COLORS.purple).lightened(0.4), 1.6)
					return

	func power_(x: float) -> void:
		if glass and how.get("kind", "") == "picture":
			glass.set_instance_shader_parameter("splash", x)

	func _go(b: Node3D) -> void:
		var to = other if other else how.get("to")
		if to is Portal:
			to.rest = 1.2
			to.busy = true
			to.set_physics_process(true)
			var f: Vector3 = to.global_basis * Vector3(0, 0, -1)
			put(b, to.global_position + f * 0.95 + Vector3(0, 0.12, 0), atan2(-f.x, -f.z))
			Make.sparkle(to, Vector3(0, high / 2, -0.4), Color(0.9, 0.8, 1.0), 1.6)
		elif to is Vector3:
			put(b, to, how.get("face", INF))
		elif to is Node3D:
			put(b, to.global_position, to.global_rotation.y)
		happen(b)

	func switch(on: bool, _by: Node = null) -> void:
		how.open = on
		visible = on or not how.get("hides", true)

	func my_want() -> Dictionary:
		return {"what": what, "verb": verb, "at": self, "radius": 0.1, "hidden": how.get("hidden", true)}
