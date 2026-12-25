extends RefCounted
## What hurts: spikes, saws, fire jets, falling rocks, laser beams, spinning bars, crushers. Made through items.gd, where every setting is explained.
## All keep a rhythm that follows from the clock, and all show a moment before that they are about to strike.

const Base := preload("res://kit/items_base.gd")
const Make := preload("res://kit/items_make.gd")
const Move := preload("res://kit/items_move.gd")


class Harm extends Base:
	var share := 0.2
	var sore := {}  # body -> clock time from which on it can be hurt again
	var why := "hurt"

	func ready_(share_: float, why_: String) -> void:
		share = how.get("hurts", share_)
		why = how.get("why", why_)

	func far() -> float:
		return 45.0

	## on seconds of danger, off seconds of peace, warn seconds before: -> [phase, seconds left in it]; phases: "off" "warn" "on"
	func beat() -> Array:
		if how.get("held", false):
			return ["off", 9.9]
		if how.get("always", false):
			return ["on", 9.9]
		var on: float = how.get("on", 1.5)
		var off: float = how.get("off", 2.0)
		var warn: float = how.get("warn", 0.6)
		var t := fposmod(keeper.t + how.get("shift", 0.0) * (on + off + warn), on + off + warn)
		if t < off:
			return ["off", off - t]
		if t < off + warn:
			return ["warn", off + warn - t]
		return ["on", on + off + warn - t]

	## The player, others who take part and, with "all": true, the creatures.
	func bodies() -> Array:
		return keeper.folk if not how.get("all", false) else keeper.folk + get_tree().get_nodes_in_group("foes")

	func hit(b: Node3D, from: Vector3, push := 6.0) -> void:
		if keeper.t < sore.get(b, -1.0):
			return
		sore[b] = keeper.t + 0.9
		if strike(b, share, from, why, push):
			happened.emit(b)
			tell(how.get("then"), b)

	## A lever turns it off (on = true: the way is safe).
	func switch(on: bool, _by: Node = null) -> void:
		how.held = on
		done = on


class Spikes extends Harm:
	var teeth: Node3D
	var up := 0.0
	var size := Vector2(2, 2)
	var trap := 0.0

	func make() -> void:
		ready_(0.25, "run through by spikes")
		size = how.get("size", size)
		reach = maxf(size.x, size.y) / 2
		var m := Make.new()
		m.color = Make.tint(how.get("color"), Color("5d606a"))
		m.box("metal", Vector3(0, 0.02, 0), Vector3(size.x, 0.05, size.y), 0.015)
		m.color = m.color.lightened(0.16)
		for a in 4:
			var b := Basis(Vector3.UP, PI / 2 * a)
			var w := size.x if a % 2 == 0 else size.y
			var z := size.y if a % 2 == 0 else size.x
			m.box("metal", Transform3D(b, b * Vector3(0, 0.035, z / 2 - 0.05)), Vector3(w, 0.07, 0.1), 0.02)
		var nx := maxi(2, roundi(size.x / 0.42))
		var nz := maxi(2, roundi(size.y / 0.42))
		m.color = Color("15161a")
		for x in nx:
			for z in nz:
				m.turned("paint", Vector3((x + 0.5) * (size.x - 0.2) / nx - size.x / 2 + 0.1, 0.045, (z + 0.5) * (size.y - 0.2) / nz - size.y / 2 + 0.1), [[0.085, 0], [0.075, 0.006], [0, 0.006]], 10)
		add_child(m.node())
		teeth = Make.once("teeth%s" % size, func(q):
			for x in nx:
				for z in nz:
					var p := Vector3((x + 0.5) * (size.x - 0.2) / nx - size.x / 2 + 0.1, 0, (z + 0.5) * (size.y - 0.2) / nz - size.y / 2 + 0.1)
					q.color = Color("d3dae3")
					q.turned("metal", p, [[0.062, 0], [0.055, 0.35], [0.0, 0.62]], 8)
					q.color = Color("b03028")
					q.turned("metal", p + Vector3(0, 0.5, 0), [[0.027, 0], [0.0, 0.125]], 8))
		teeth.position.y = -0.62
		add_child(teeth)

	func _physics_process(d: float) -> void:
		var q := beat()
		if how.get("trap", false):  # sleeps until somebody steps on it
			trap -= d
			q = ["off", 1.0]
			for b in keeper.folk:
				if is_instance_valid(b) and trap <= -1.2:
					var p := to_local(b.global_position)
					if absf(p.x) < size.x / 2 and absf(p.z) < size.y / 2 and absf(p.y) < 0.4:
						trap = 1.6
			if trap > 1.0:
				q = ["warn", trap - 1.0]
			elif trap > 0.0:
				q = ["on", trap]
		var aim: float = {"off": 0.0, "warn": 0.16, "on": 1.0}[q[0]]
		up = move_toward(up, aim, d * (9.0 if aim > up else 3.0))
		teeth.position.y = -0.62 + 0.66 * up + (0.02 * sin(keeper.t * 60) if q[0] == "warn" else 0.0)
		if up > 0.55:
			for b in bodies():
				if is_instance_valid(b):
					var p := to_local(b.global_position)
					if absf(p.x) < size.x / 2 + 0.1 and absf(p.z) < size.y / 2 + 0.1 and p.y > -0.4 and p.y < 0.6:
						hit(b, global_position, 5.0)


class Saw extends Harm:
	var track: Move.Track
	var disc: Node3D
	var radius := 0.7

	func make() -> void:
		ready_(0.3, "cut by the saw")
		radius = how.get("radius", radius)
		var points: Array = how.get("track", [Vector3(-2, 0, 0), Vector3(2, 0, 0)])
		track = Move.Track.new(points, how.get("speed", 2.5), how.get("wait", 0.15), how.get("loop", "back"))
		var m := Make.new()
		for i in points.size() - 1:
			var a: Vector3 = points[i]
			var b: Vector3 = points[i + 1]
			var l := (b - a).length()
			var t := Transform3D(Basis.looking_at(b - a, Vector3.UP if absf((b - a).normalized().y) < 0.9 else Vector3.RIGHT), (a + b) / 2)
			m.color = Color("4c515c")
			m.box("metal", t, Vector3(0.3, 0.05, l + 0.4), 0.02)
			m.color = Color("111216")
			m.box("paint", t.translated_local(Vector3(0, 0.012, 0)), Vector3(0.09, 0.05, l + 0.25), 0.005)
		add_child(m.node())
		disc = Node3D.new()
		var way: Vector3 = points[-1] - points[0]
		var turn := atan2(way.x, way.z) + PI / 2 if Vector2(way.x, way.z).length() > 0.1 else 0.0
		disc.add_child(Make.once("saw%s" % radius, func(q):
			q.color = Color("cfd6df")
			q.cut("metal", Vector3.ZERO, Make.blade(radius), 0.05, 0.02)
			q.color = Color("b03028")
			q.cut("shiny", Vector3.ZERO, Make.circle(radius * 0.42, 20), 0.09, 0.02)
			q.color = Color("3b3f48")
			q.cut("metal", Vector3.ZERO, Make.circle(radius * 0.14, 12), 0.14, 0.02)))
		disc.rotation.y = turn
		add_child(disc)

	func _process(d: float) -> void:
		disc.get_child(0).rotation.z -= 14.0 * d

	func _physics_process(_d: float) -> void:
		if how.get("held", false):
			disc.position.y = -2.0 * radius
			return
		var p := track.at(keeper.t + how.get("shift", 0.0) * track.whole) + Vector3(0, radius * how.get("out", 0.35), 0)
		disc.position = p
		var g := to_global(p)
		for b in bodies():
			if is_instance_valid(b) and b.global_position.distance_squared_to(g) < 16.0 and gap(b, g) < radius + 0.2:
				hit(b, g, 7.0)


class Jet extends Harm:
	var fire: Node3D
	var puff_: CPUParticles3D
	var long_ := 3.0
	var was := ""

	func make() -> void:
		ready_(0.25, "burnt by the fire")
		long_ = how.get("long", long_)
		var c := Make.tint(how.get("color"), Color("ff8a1f"))
		var m := Make.new()
		m.color = Color("4b4f59")
		m.turned("metal", Transform3D(Basis(Vector3.RIGHT, -PI / 2), Vector3.ZERO), [[0, 0], [0.24, 0], [0.24, 0.1], [0.15, 0.16], [0.13, 0.34], [0.17, 0.4], [0.12, 0.42], [0.1, 0.3], [0, 0.3]], 16)
		m.color = c
		m.ring("glow", Transform3D(Basis(Vector3.RIGHT, -PI / 2), Vector3(0, 0, -0.4)), 0.13, 0.018, 16)
		add_child(m.node())
		# it blows toward its own -z; "up": true turns it upward
		if how.get("up", false):
			rotation.x = PI / 2
		if not Make.blind:
			fire = Node3D.new()
			add_child(fire)
			var life := 0.42
			puff_ = Make.burst(fire, Vector3(0, 0, -0.42), {"once": false, "thick": true, "color": Color(c, 0.95), "end": Color(0.85, 0.08, 0.0), "fade": 0.1, "way": Vector3(0, 0, -1), "n": 70, "speed": long_ / life * 1.05, "spread": 5.0, "fall": 0.0, "life": life, "size": 0.85, "grow": [[0, 0.25], [0.6, 1.0], [1, 0.5]], "sudden": 0.0})
			puff_.initial_velocity_min = long_ / life * 0.85
			puff_.emitting = false
			Make.lamp(fire, Vector3(0, 0, -long_ * 0.5), c, long_ * 1.4, 2.0)

	func _physics_process(_d: float) -> void:
		var q := beat()
		if q[0] != was:
			was = q[0]
			if puff_:
				puff_.emitting = was == "on"
				fire.get_child(1).visible = was == "on"
		if puff_ and was == "warn":  # sputters
			puff_.emitting = fposmod(q[1], 0.2) < 0.05
			fire.get_child(1).visible = puff_.emitting
		if was == "on":
			var way := -global_basis.z
			for b in bodies():
				if is_instance_valid(b):
					var a := clampf((b.global_position + Vector3(0, 0.8, 0) - global_position).dot(way), 0.3, long_)
					var p := global_position + way * a
					if gap(b, p) < 0.5:
						hit(b, global_position, 5.0)


class Rocks extends Harm:  # a rock comes down on this spot again and again; its shadow grows first
	var rock: Node3D
	var mark: MeshInstance3D
	var size := 1.1
	var from_ := 9.0
	var broke := true

	func make() -> void:
		ready_(0.35, "struck by a falling rock")
		size = how.get("size", size)
		from_ = how.get("from", from_)
		var c := Make.tint(how.get("color"), Color("8a8277"))
		rock = model(how.get("model", "rock"), size, 1.25 * size)
		if rock == null:
			rock = Make.once("rock%s%s" % [size, c], func(m):
				m.color = c
				m.turned("stone", Transform3D(Basis(Vector3.BACK, 0.4), Vector3(0, size / 2, 0)), [[0, -0.5 * size], [0.3 * size, -0.4 * size], [0.52 * size, -0.05 * size], [0.42 * size, 0.28 * size], [0.18 * size, 0.47 * size], [0, 0.5 * size]], 7, true)
				m.color = c.darkened(0.15)
				m.turned("stone", Transform3D(Basis(Vector3.RIGHT, 1.1), Vector3(0.1 * size, size * 0.45, 0)), [[0, -0.42 * size], [0.4 * size, -0.2 * size], [0.44 * size, 0.1 * size], [0, 0.45 * size]], 6, true))
		add_child(rock)
		if not Make.blind:
			mark = MeshInstance3D.new()
			mark.mesh = PlaneMesh.new()
			mark.mesh.size = Vector2(1, 1) * size * 2.0
			var s := StandardMaterial3D.new()
			s.albedo_texture = GradientTexture2D.new()
			s.albedo_texture.fill = GradientTexture2D.FILL_RADIAL
			s.albedo_texture.fill_from = Vector2(0.5, 0.5)
			s.albedo_texture.fill_to = Vector2(1, 0.5)
			s.albedo_texture.gradient = Gradient.new()
			s.albedo_texture.gradient.offsets = PackedFloat32Array([0, 0.7, 1])
			s.albedo_texture.gradient.colors = PackedColorArray([Color(0, 0, 0, 0.75), Color(0, 0, 0, 0.55), Color(0, 0, 0, 0)])
			s.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			s.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
			mark.material_override = s
			mark.position.y = 0.03
			add_child(mark)

	func _physics_process(_d: float) -> void:
		var fall := sqrt(2.0 * from_ / 22.0)
		var all: float = how.get("every", 3.5)
		var t := fposmod(keeper.t + how.get("shift", 0.0) * all, all) if not how.get("held", false) else all
		var x := clampf(t / fall, 0.0, 1.0)
		rock.visible = t <= fall
		rock.position.y = from_ * (1.0 - x * x)
		rock.rotation.y = t * 1.5
		if mark:
			mark.visible = t <= fall or t > all - 0.7
			var k := 0.35 + 0.65 * x if t <= fall else 0.35 * (1.0 - (all - t) / 0.7)
			mark.scale = Vector3(k, 1, k)
		if t <= fall:
			broke = false
			var g := rock.global_position + Vector3(0, size * 0.45, 0)
			for b in bodies():
				if is_instance_valid(b) and gap(b, g) < size * 0.55 + 0.2 and x > 0.3:
					hit(b, global_position + Vector3(0.1, 0, 0.1), 5.0)
		elif not broke:
			broke = true
			Make.puff(self, Vector3(0, 0.2, 0), Color(0.75, 0.7, 0.62), 1.4)
			Make.bits(self, Vector3(0, 0.3, 0), Color("8a8277"), 0.8)


class Laser extends Harm:  # beams between two posts, across the way
	var beams := []
	var was := ""
	var wide := 3.0

	func make() -> void:
		ready_(0.25, "burnt by the laser")
		wide = how.get("wide", wide)
		var c := Make.tint(how.get("color"), Make.COLORS.red)
		var hs: Array = how.get("heights", [0.45])
		var most := 0.0
		for h in hs:
			most = maxf(most, h + how.get("sweep", 0.0))
		var m := Make.new()
		for x in [-1, 1]:
			m.color = Color("3a404b")
			m.box("metal", Vector3(x * (wide / 2 + 0.1), (most + 0.35) / 2, 0), Vector3(0.22, most + 0.35, 0.3), 0.04)
			m.color = Make.COLORS.yellow
			m.box("paint", Vector3(x * (wide / 2 + 0.1), 0.08, 0), Vector3(0.28, 0.16, 0.36), 0.03)
			m.color = c
			m.ball("glow", Vector3(x * (wide / 2 + 0.1), most + 0.39, 0), 0.06, 1.0, 10)
		add_child(m.node())
		for h in hs:
			var b := Node3D.new()
			b.position.y = h
			add_child(b)
			if not Make.blind:
				var q := Make.once("beam%s%s" % [wide, c], func(k):
					k.color = c.lightened(0.25)
					k.tube("glow", Vector3(-wide / 2, 0, 0), Vector3(wide / 2, 0, 0), 0.026, 8))
				b.add_child(q)
				power(q, 2.2)
				var o := Make.once("halo%s%s" % [wide, c], func(k):
					k.color = c
					k.tube("glass", Vector3(-wide / 2, 0, 0), Vector3(wide / 2, 0, 0), 0.075, 10))
				var s := StandardMaterial3D.new()
				s.albedo_color = Color(c, 0.5)
				s.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
				s.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
				o.material_override = s
				b.add_child(o)
				for x in [-1, 1]:
					m = Make.new()
					m.color = c
					m.ball("glow", Vector3(x * (wide / 2 + 0.01), 0, 0), 0.07, 1.0, 10)
					b.add_child(m.node())
			beams.append([b, h])

	func _physics_process(_d: float) -> void:
		var q := beat() if how.get("rhythm", true) else (["on", 9.0] if not how.get("held", false) else ["off", 9.0])
		var sweep: float = how.get("sweep", 0.0)
		for e in beams:
			var b: Node3D = e[0]
			b.position.y = e[1] + sweep * (0.5 - 0.5 * cos(keeper.t * how.get("speed", 1.5)))
			if not Make.blind:
				var on: bool = q[0] == "on" or q[0] == "warn" and fposmod(q[1], 0.16) < 0.05
				b.get_child(0).visible = on
				b.get_child(1).visible = q[0] == "on"
			if q[0] == "on":
				for w in bodies():
					if is_instance_valid(w):
						var p := to_local(w.global_position)
						var tall: float = Yard.tall if w == Yard.me else tall_of(w)
						if w.get("low") == true:
							tall *= 0.55
						if absf(p.x) < wide / 2 and absf(p.z) < 0.32 and p.y < b.position.y and p.y + tall > b.position.y:
							hit(w, to_global(Vector3(p.x, 0, -0.4 * signf(p.z) if p.z else 0.4)) if false else to_global(Vector3(p.x, 0, 0)), 5.0)


class Bar extends Harm:  # a beam turning around a post: of fire balls, or a padded log that sweeps you off
	var arm: Node3D
	var long_ := 3.0

	func make() -> void:
		ready_(0.2 if how.get("kind", "fire") == "fire" else 0.05, "burnt by the fire bar" if how.get("kind", "fire") == "fire" else "swept away by the beam")
		long_ = how.get("long", long_)
		var y: float = how.get("high", 0.7)
		var m := Make.new()
		m.color = Make.tint(how.get("color"), Color("6e6a75"))
		m.turned("stone", Vector3.ZERO, [[0, 0], [0.42, 0], [0.42, 0.14], [0.28, 0.2], [0.28, y + 0.12], [0.36, y + 0.18], [0.36, y + 0.3], [0, y + 0.36]], 12)
		add_child(m.node())
		solid(self, [[Vector3(0, y / 2, 0), 0.36, y + 0.3]])
		arm = Node3D.new()
		arm.position.y = y
		add_child(arm)
		var n: int = how.get("arms", 1)
		for k in n:
			var turn := Basis(Vector3.UP, TAU * k / n)
			if how.get("kind", "fire") == "fire":
				var balls := int(long_ / 0.5)
				for i in balls:
					var f := Make.once("ember", func(q): q.color = Color("ff5a10"); q.ball("glow", Vector3.ZERO, 0.18, 1.0, 10))
					f.position = turn * Vector3(0, 0, -(0.6 + i * 0.5))
					arm.add_child(f)
					power(f, 0.9)
					if i % 2 == 0:
						Make.burst(f, Vector3.ZERO, {"once": false, "thick": true, "color": Color(1, 0.42, 0.08, 0.8), "n": 9, "speed": 0.8, "life": 0.5, "size": 0.42, "fall": -1.0})
				Make.lamp(arm, turn * Vector3(0, 0.3, -long_ * 0.6), Color(1, 0.6, 0.25), 4.5, 1.4)
			else:
				var b := Make.new()
				b.base = Transform3D(turn, Vector3.ZERO)
				for i in 6:
					b.color = Make.tint(how.get("bar"), Make.COLORS.red) if i % 2 else Color("f4f1e8")
					b.tube("shiny", Vector3(0, 0, -0.3 - i * (long_ - 0.3) / 6), Vector3(0, 0, -0.3 - (i + 1) * (long_ - 0.3) / 6), 0.17, 16)
				b.ball("shiny", Vector3(0, 0, -long_), 0.17)
				arm.add_child(b.node())

	func _physics_process(_d: float) -> void:
		if how.get("held", false):
			return
		var speed: float = how.get("speed", 1.6)
		arm.rotation.y = wrapf(keeper.t * speed + how.get("shift", 0.0) * TAU, 0, TAU)
		for b in bodies():
			if not is_instance_valid(b) or b.global_position.distance_squared_to(global_position) > (long_ + 1.5) * (long_ + 1.5):
				continue
			for k in how.get("arms", 1):
				var way: Vector3 = arm.global_basis * (Basis(Vector3.UP, TAU * k / how.get("arms", 1)) * Vector3(0, 0, -1))
				var s: float = clampf((b.global_position - arm.global_position).dot(way), 0.4, long_)
				var p := arm.global_position + way * s
				if gap(b, p) < 0.45:
					var side_ := way.cross(Vector3.UP) * -signf(speed)
					hit(b, b.global_position - side_, 5.0 if how.get("kind", "fire") == "fire" else 9.0)


class Crusher extends Harm:  # rises slowly, trembles, comes down hard. Its top can be ridden
	var body: PhysicsBody3D
	var size := Vector3(2, 1.6, 2)
	var up := 3.0
	var was := 0.0
	var high := false  # held up by a lever, or let go and waiting for its next turn

	func make() -> void:
		ready_(0.6, "crushed")
		clocked = true
		size = how.get("size", size)
		up = how.get("up", up)
		var c := Make.tint(how.get("color"), Color("6c7180"))
		body = Base.solid(self, [[Vector3(0, size.y / 2 + 0.05, 0), size]], true)
		body.add_child(Make.once("crusher%s%s" % [size, c], func(m):
			m.color = c
			m.box("stone", Vector3(0, size.y / 2 + 0.12, 0), size - Vector3(0, 0.14, 0), 0.08)
			m.color = c.darkened(0.3)
			m.box("metal", Vector3(0, size.y * 0.82, 0), Vector3(size.x + 0.08, size.y * 0.13, size.z + 0.08), 0.03)
			m.color = Color("d3dae3")
			var n := maxi(3, roundi(size.x / 0.5))
			var k := maxi(3, roundi(size.z / 0.5))
			for x in n:
				for z in k:
					if x in [0, n - 1] or z in [0, k - 1]:
						m.turned("metal", Transform3D(Basis(Vector3.RIGHT, PI), Vector3((x + 0.5) * size.x / n - size.x / 2, 0.21, (z + 0.5) * size.z / k - size.z / 2)), [[0.1, 0], [0, 0.2]], 8)
			for a in 4:  # an angry face on every side
				var b := Basis(Vector3.UP, PI / 2 * a)
				var z := -(size.z if a % 2 == 0 else size.x) / 2
				m.color = Color("ffcf3a")
				for x in [-1, 1]:
					m.box("glow", Transform3D(b * Basis(Vector3.BACK, 0.35 * x), b * Vector3(x * size.x * 0.2, size.y * 0.56, z)), Vector3(size.x * 0.2, size.y * 0.1, 0.05), 0.01)
				m.color = Color("22242b")
				m.box("paint", Transform3D(b, b * Vector3(0, size.y * 0.3, z)), Vector3(size.x * 0.5, size.y * 0.1, 0.04), 0.01)))

	func _physics_process(_d: float) -> void:
		var rise: float = how.get("rise", 1.8)
		var hang: float = how.get("off", 1.0)
		var low: float = how.get("on", 0.8)
		var warn: float = how.get("warn", 0.5)
		var drop := sqrt(2.0 * up / 60.0)
		var all := rise + hang + warn + drop + low
		var t := fposmod(keeper.t + how.get("shift", 0.0) * all, all)
		var y := up
		var falling := false
		if how.get("held", false) and was > up - 0.1:
			high = true
		elif t >= rise and t < rise + hang:
			high = false
		if high:
			y = up
		elif t < rise:
			y = up * t / rise
		elif t < rise + hang:
			y = up
		elif t < rise + hang + warn:
			y = up + 0.03 * sin(t * 80.0)
		elif t < rise + hang + warn + drop:
			var x := (t - rise - hang - warn) / drop
			y = up * (1.0 - x * x)
			falling = true
		else:
			y = 0.0
			falling = t < rise + hang + warn + drop + 0.05
		body.position.y = y
		if y == 0.0 and was > 0.0:
			Make.puff(self, Vector3(0, 0.15, -size.z * 0.4), Color(0.75, 0.7, 0.62), 1.4)
			Make.puff(self, Vector3(0, 0.15, size.z * 0.4), Color(0.75, 0.7, 0.62), 1.4)
		was = y
		if falling:
			for b in bodies():
				if is_instance_valid(b):
					var p := to_local(b.global_position)
					var tall: float = Yard.tall if b == Yard.me else tall_of(b)
					if absf(p.x) < size.x / 2 + 0.12 and absf(p.z) < size.z / 2 + 0.12 and p.y < y + 0.3 and p.y + tall > y + 0.05:
						var out := Vector3(p.x, 0, p.z).normalized() if Vector2(p.x, p.z).length() > 0.05 else Vector3(0, 0, 1)
						if strike(b, share, to_global(p - out), why, 6.0):
							happened.emit(b)
						if absf(p.x) < size.x / 2 and absf(p.z) < size.z / 2:  # out from under it
							var to := Vector3(signf(p.x) * (size.x / 2 + 0.5), p.y, p.z) if size.x / 2 - absf(p.x) < size.z / 2 - absf(p.z) else Vector3(p.x, p.y, signf(p.z if p.z else 1.0) * (size.z / 2 + 0.5))
							b.global_position = to_global(to)
