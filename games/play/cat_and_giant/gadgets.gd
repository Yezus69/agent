extends RefCounted
## Household things that move, burn, suck, drip and swim. Everything that decides runs in _physics_process.

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")


## Something one can use with x. stand: where one stands to use it.
class Usable extends Node3D:
	signal happened(by)
	var reach := 2.4
	var at := Vector3.INF
	var can := Callable()

	func _ready() -> void:
		add_to_group("use")

	func stand() -> Vector3:
		return at if at != Vector3.INF else global_position

	func use(by) -> void:
		if not can.is_valid() or can.call():
			happened.emit(by)


## A hob with four iron plates. One is on by its own clock; the one with the knob is turned on by the player.
class Hob extends Node3D:
	var game: Node3D
	var plates := []  # {at, radius, heat, on, clock: [on, off, shift] or [], look}
	var left := 0.0  # seconds the turned plate stays on
	var knob: Node3D
	var t := 0.0
	var burnt := 0.0

	func plate(p: Vector3, radius: float, clock := []) -> void:
		var o := {"at": p, "radius": radius, "heat": 0.0, "on": false, "clock": clock, "look": null}
		if not (DisplayServer.get_name() == "headless"):
			var m := Make.new()
			m.color = Color(0.12, 0.12, 0.13)
			m.turned("metal", Vector3.ZERO, [[0, 0], [radius, 0], [radius, 0.22], [radius - 0.1, 0.32], [radius * 0.62, 0.32], [radius * 0.58, 0.27], [radius * 0.5, 0.32], [0, 0.32]], 28)
			var n := m.node()
			var q := StandardMaterial3D.new()
			q.albedo_color = Color(0.09, 0.09, 0.10)
			q.metallic = 0.5
			q.roughness = 0.45
			q.emission_enabled = true
			q.emission = Color(1.0, 0.16, 0.03)
			q.emission_energy_multiplier = 0.0
			n.material_override = q
			n.position = p
			add_child(n)
			o.look = q
		plates.append(o)

	func turn(_by) -> void:
		if left <= 0.0:
			Yard.did("turn knob")
			Yard.did("timed switch")
		left = 16.0
		plates[0].on = true

	func _physics_process(d: float) -> void:
		t += d
		burnt -= d
		left = maxf(0.0, left - d)
		plates[0].on = left > 0.0
		if knob:
			knob.rotation.y = lerp_angle(knob.rotation.y, 2.2 if left > 0.0 else 0.0, 1.0 - exp(-8.0 * d))
		var hero = game.hero
		for p in plates:
			if p.clock:
				p.on = fposmod(t + p.clock[2], p.clock[0] + p.clock[1]) < p.clock[0]
			p.heat = move_toward(p.heat, 1.0 if p.on else 0.0, d * (0.42 if p.on else 0.55))
			if p.look:
				p.look.emission_energy_multiplier = 3.4 * p.heat * p.heat
			if p.heat > 0.55 and hero and burnt <= 0.0:
				var to: Vector3 = hero.global_position - to_global(p.at)
				if absf(to.y - 0.3) < 0.5 and Vector2(to.x, to.z).length() < p.radius + 0.1:
					burnt = 0.7
					hero.take_hit(0.14 + 0.1 * Yard.hard, to_global(p.at), "burnt on the hot plate", 6.0)


## Push the lever, stand on the bread, wait: pop.
class Toaster extends Node3D:
	var game: Node3D
	var fly := Vector3.ZERO  # the way one is thrown
	var top := 4.0
	var left := 0.0
	var size := Vector2(1.7, 2.6)
	var arm: Node3D
	var lever: Usable
	var slices := []

	func push(_by) -> void:
		if left <= 0.0:
			left = 1.9
			game.noise(global_position, 6.0)

	func _physics_process(d: float) -> void:
		if arm:
			arm.position.y = lerpf(arm.position.y, -1.5 if left > 0.0 else 0.0, 1.0 - exp(-10.0 * d))
		for s in slices:
			s.position.y = lerpf(s.position.y, top - 1.6 if left > 0.0 else top - 0.9, 1.0 - exp(-16.0 * d))
		if left <= 0.0:
			return
		left -= d
		if left <= 0.0:
			var hero = game.hero
			var p: Vector3 = to_local(hero.global_position)
			Marks.burst(game, global_position + Vector3.UP * top, "smoke", 1.4)
			game.noise(global_position, 16.0)
			if p.y > top - 1.2 and p.y < top + 1.6 and absf(p.x) < size.x + 0.4 and absf(p.z) < size.y + 0.4:
				hero.launch(global_basis * fly)
				Yard.did("bounce")
				Yard.did("in time")


## One drawer of a chest. It is pulled out by its handle and carries whoever stands before it along.
class Drawer extends AnimatableBody3D:
	signal opened(k: int)
	var game: Node3D
	var k := 0
	var open_to := 6.0
	var now := 0.0
	var pulled := false
	var wide := 11.0
	var high := 3.2
	var shut_at := Vector3.ZERO
	var before: Node  # the drawer below: must be open first to stand on
	var handle: Usable
	var inside := []  # what lies in it

	func _ready() -> void:
		sync_to_physics = false

	func pull(_by) -> void:
		if not pulled:
			pulled = true
			game.cam.watch(global_basis * Vector3(0, 0, -1), 1.3)  # from the front: a drawer that slides out beside the hero would press the eye against her
			game.noise(global_position, 9.0)
			Yard.did("open drawer")

	func _physics_process(d: float) -> void:
		if not pulled or now >= open_to:
			return
		var step := minf(open_to - now, (1.2 + 5.0 * smoothstep(0.0, 1.0, now)) * d)
		var was := now
		now += step
		position = shut_at + basis * Vector3(0, 0, -now)
		var hero = game.hero
		var p: Vector3 = to_local(hero.global_position)
		if absf(p.x) < 0.5 * wide + 0.3 and p.y > -1.6 and p.y < 0.6 * high and p.z < 0.6 and p.z > -1.2:
			hero.global_position += global_basis * Vector3(0, 0, -step)
		for i in inside:
			if is_instance_valid(i):
				i.visible = now > 0.4 * open_to
		if was < open_to and now >= open_to:
			opened.emit(k)


## Drops that fall from a tap in even time; the ring on the ground tells where.
class Drip extends Node3D:
	var game: Node3D
	var from := Vector3.ZERO
	var to := Vector3.ZERO
	var every := 2.4
	var t := 0.0
	var ball: MeshInstance3D
	var fell := false

	func _ready() -> void:
		if DisplayServer.get_name() != "headless":
			var m := SphereMesh.new()
			m.radius = 0.62
			m.height = 1.5
			ball = MeshInstance3D.new()
			ball.mesh = m
			var q := StandardMaterial3D.new()
			q.albedo_color = Color(0.75, 0.9, 1.0, 0.55)
			q.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			q.roughness = 0.03
			q.metallic_specular = 0.9
			q.rim_enabled = true
			ball.material_override = q
			ball.top_level = true
			add_child(ball)

	func _physics_process(d: float) -> void:
		t += d
		var hang := every - 0.55  # it swells, then falls for about half a second
		var fall := sqrt(2.0 * (from.y - to.y) / 24.0)
		var y := from.y
		var big := clampf(t / hang, 0.05, 1.0)
		if t > hang:
			y = maxf(to.y, from.y - 12.0 * (t - hang) * (t - hang))
		if ball:
			ball.global_position = Vector3(from.x, y, from.z)
			ball.scale = Vector3.ONE * big
		if t > hang + fall and not fell:
			fell = true
			Marks.burst(game, to + Vector3.UP * 0.1, "splash", 1.3)
			var hero = game.hero
			if hero.global_position.distance_to(to) < 1.7:
				hero.take_hit(0.08 + 0.06 * Yard.hard, to, "hit by a big drop", 8.0)
				game.wetted()
		if t >= hang + fall + 0.05:
			t = 0.0
			fell = false


## Sponges, ducks and soap on the water: they rock, sink a little under a foot and drift along a small round.
class Floater extends AnimatableBody3D:
	var game: Node3D
	var rest := Vector3.ZERO
	var round_ := Vector2.ZERO  # how far it drifts
	var slow := 0.25
	var shift := 0.0
	var high := 1.2  # its top over its origin
	var sink := 0.35
	var t := 0.0
	var down := 0.0
	var half := Vector2(1.5, 2.0)

	func _ready() -> void:
		sync_to_physics = false

	func _physics_process(d: float) -> void:
		t = game.clock
		var hero = game.hero
		var p: Vector3 = to_local(hero.global_position)
		var on: bool = absf(p.x) < half.x + 0.3 and absf(p.z) < half.y + 0.3 and absf(p.y - high) < 0.5 and hero.mode != "swim"
		down = lerpf(down, sink if on else 0.0, 1.0 - exp(-3.0 * d))
		var a := t * slow * TAU + shift
		position = rest + Vector3(cos(a) * round_.x, 0.10 * sin(t * 1.9 + shift) - down, sin(a) * round_.y)
		if on and hero.mode == "ground" and round_ != Vector2.ZERO:
			Yard.did("float") if t > 1.0 and int(t * 60.0) % 240 == 0 else null


## An empty body to hang the look of something on that moves or frames a way: the kit's camera makes everything else glass that comes
## between the eye and the hero, and half the wheels of a train look odd.
class Whole extends CharacterBody3D:
	func _init() -> void:
		collision_layer = 0
		collision_mask = 0


## The robot that cleans the floor: sucks in what lies before it, does not care what lives there. Its back is a fine place to ride.
class Vacuum extends AnimatableBody3D:
	var game: Node3D
	var ways := {}  # place -> [places]
	var spots := {}  # place -> Vector3
	var here := ""
	var next := ""
	var last := ""
	var speed := 3.6
	var turning := 0.0
	var yaw := 0.0
	var t := 0.0
	var hit := 0.0
	var rode := 0.0
	var brushes := []
	var lamp: StandardMaterial3D
	var steps := 0
	const RADIUS := 3.5
	const HIGH := 1.9

	func _ready() -> void:
		sync_to_physics = false
		collision_layer = 1
		collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = CylinderShape3D.new()
		c.shape.radius = RADIUS
		c.shape.height = HIGH - 0.2
		c.position.y = 0.5 * HIGH + 0.1
		add_child(c)
		var on := Whole.new()
		add_child(on)
		if DisplayServer.get_name() != "headless":
			_look(on)

	func _look(on: Node3D) -> void:
		var m := Make.new()
		m.color = Color(0.13, 0.14, 0.16)
		m.turned("paint", Vector3.ZERO, [[0, 0.25], [3.2, 0.25], [3.42, 0.5], [3.5, 0.8], [3.5, 1.35], [3.38, 1.62], [3.1, 1.72]], 48)
		m.color = Color(0.86, 0.87, 0.88)
		m.turned("shiny", Vector3.ZERO, [[3.1, 1.72], [3.0, 1.8], [2.2, 1.84], [0, 1.86]], 48)
		m.color = Color(0.2, 0.21, 0.24)
		m.turned("paint", Vector3(0, 1.84, 0.9), [[0, 0], [0.95, 0], [0.95, 0.38], [0.85, 0.5], [0, 0.52]], 26)
		m.color = Color(0.32, 0.34, 0.38)
		m.ring("metal", Vector3(0, 1.85, -1.5), 0.55, 0.06, 26)
		m.box("paint", Vector3(0, 0.95, -3.36), Vector3(3.6, 0.7, 0.35), 0.12)
		on.add_child(m.node())
		lamp = StandardMaterial3D.new()
		lamp.emission_enabled = true
		lamp.emission = Color(0.2, 0.7, 1.0)
		lamp.albedo_color = Color(0.1, 0.2, 0.3)
		var l := MeshInstance3D.new()
		l.mesh = SphereMesh.new()
		l.mesh.radius = 0.3
		l.mesh.height = 0.2
		l.material_override = lamp
		l.position = Vector3(0, 1.9, -1.5)
		on.add_child(l)
		for s in [-1.0, 1.0]:
			var b := Make.new()
			b.color = Color(0.9, 0.55, 0.12)
			for i in 6:
				b.tube("cloth", Vector3.ZERO, Vector3(cos(i * TAU / 6) * 1.3, -0.12, sin(i * TAU / 6) * 1.3), 0.05, 5)
			var n := b.node()
			n.position = Vector3(2.3 * s, 0.24, -2.5)
			n.set_meta("way", s)
			on.add_child(n)
			brushes.append(n)

	func start(at: String) -> void:
		here = at
		position = spots[at]
		_choose()
		var to: Vector3 = spots[next] - position
		yaw = atan2(-to.x, -to.z)
		rotation.y = yaw

	func _choose() -> void:
		var some: Array = ways[here].filter(func(k): return k != last)
		if some.is_empty():
			some = ways[here]
		last = here
		next = some[Yard.r.randi() % some.size()]

	func _physics_process(d: float) -> void:
		t += d
		hit -= d
		var hero = game.hero
		var to: Vector3 = spots[next] - position
		var want := atan2(-to.x, -to.z)
		var off := wrapf(want - yaw, -PI, PI)
		var turn := 0.0
		if absf(off) > 0.04:
			turn = clampf(off, -1.1 * d, 1.1 * d)
			yaw += turn
		elif to.length() > 0.3:
			position += to.normalized() * minf(speed * d, to.length())
		else:
			here = next
			_choose()
		rotation.y = yaw
		for b in brushes:
			b.rotation.y += b.get_meta("way") * 9.0 * d
		if lamp:
			lamp.emission_energy_multiplier = 1.4 + sin(t * 4.0)
		var p: Vector3 = to_local(hero.global_position)
		var far := Vector2(p.x, p.z).length()
		if p.y > HIGH - 0.4 and p.y < HIGH + 0.8 and far < RADIUS + 0.2 and hero.mode in ["ground", "stun"]:  # carried along by the engine itself
			hero.face += turn
			rode += d
			if rode > 1.0 and rode - d <= 1.0:
				Yard.did("ride")
				Yard.did("moving platform")
		elif p.y < 1.5 and p.z < -1.0 and far < 9.0 and absf(p.x) < 3.4 and hero.mode in ["ground", "air"]:  # the wind that sucks
			hero.velocity += global_basis * Vector3(0, 0, 1) * 9.0 * d
			if far < RADIUS + 0.75 and hit <= 0.0:
				hit = 1.2
				if hero.take_hit(0.2 + 0.12 * Yard.hard, global_position, "caught by the vacuum cleaner", 9.0):
					Yard.did("knocked back")
		steps += 1
		if steps % 5 > 0:
			return
		for b in game.house.loose_things:  # pushes what lies about
			if is_instance_valid(b) and b.global_position.y < 2.5 and b.global_position.distance_squared_to(global_position) < 17.0 and b.freeze == false:
				var w: Vector3 = b.global_position - global_position
				w.y = 0.0
				b.sleeping = false
				b.linear_velocity = w.normalized() * 5.0 + Vector3.UP


## A wooden toy train on its own little track, through the gate of toy blocks and round again. It runs over whoever stands on the
## rails; its open wagons are a fine place to ride. On the far side it halts for a moment.
class Train extends Node3D:
	var game: Node3D
	var way := 0.0
	var speed := 0.0
	var fast := 4.6
	var rest := 0.0
	var hit := 0.0
	var rode := 0.0
	var cars: Array[AnimatableBody3D] = []
	var wheels := []
	const HALF := 3.5  # half of a straight piece; the bows have the radius R
	const R := 5.0
	const LONG := 4.0 * HALF + TAU * R
	const HALT := 3.0 * HALF + PI * R
	const BEHIND := [0.0, 3.75, 6.95]

	func _ready() -> void:
		var blind := DisplayServer.get_name() == "headless"
		for i in 3:
			var c := AnimatableBody3D.new()
			c.sync_to_physics = false
			c.collision_layer = 1
			c.collision_mask = 0
			for b in [[Vector3(0, 1.05, 0), Vector3(1.7, 1.5, 3.4)], [Vector3(0, 2.3, 0.95), Vector3(1.6, 1.2, 1.2)]] if i == 0 else [[Vector3(0, 0.62, 0), Vector3(1.9, 0.76, 2.8)]]:
				var s := CollisionShape3D.new()
				s.shape = BoxShape3D.new()
				s.shape.size = b[1]
				s.position = b[0]
				c.add_child(s)
			add_child(c)
			cars.append(c)
			var on := Whole.new()
			c.add_child(on)
			if not blind:
				_look(on, i)
		if not blind:
			_track()
		_place(false)

	## Where the track is after so many metres, and which way it goes there.
	static func at(s: float) -> Transform3D:
		s = fposmod(s, LONG)
		if s < 2.0 * HALF:
			return Transform3D(Basis.IDENTITY, Vector3(0, 0, HALF - s))
		s -= 2.0 * HALF
		if s < PI * R:
			return Transform3D(Basis(Vector3.UP, -s / R), Vector3(R - R * cos(s / R), 0, -HALF - R * sin(s / R)))
		s -= PI * R
		if s < 2.0 * HALF:
			return Transform3D(Basis(Vector3.UP, PI), Vector3(2.0 * R, 0, s - HALF))
		s -= 2.0 * HALF
		return Transform3D(Basis(Vector3.UP, PI - s / R), Vector3(R + R * cos(s / R), 0, HALF + R * sin(s / R)))

	func _track() -> void:
		var m := Make.new()
		m.color = Color(0.62, 0.42, 0.24)
		var n := int(LONG / 1.3)
		for i in n:
			var t := at(LONG * i / n)
			m.box("wood", Transform3D(t.basis, t.origin + Vector3.UP * 0.17), Vector3(2.5, 0.1, 0.42), 0.03)
		m.color = Color(0.80, 0.62, 0.40)
		for i in 72:
			var a := at(LONG * i / 72.0)
			var b := at(LONG * (i + 1) / 72.0)
			for x in [-0.66, 0.66]:
				m.tube("wood", a * Vector3(x, 0.26, 0), b * Vector3(x, 0.26, 0), 0.075, 6)
		add_child(m.node())

	func _look(c: Node3D, i: int) -> void:
		var m := Make.new()
		var red := Color(0.74, 0.17, 0.12)
		var gold := Color(0.93, 0.68, 0.20)
		var lying := func(z: float, y: float): return Transform3D(Basis(Vector3.RIGHT, -PI / 2), Vector3(0, y, z))
		if i == 0:
			m.color = red
			m.box("paint", Vector3(0, 0.62, 0), Vector3(1.7, 0.5, 3.4), 0.1)
			m.color = Color(0.13, 0.42, 0.30)
			m.turned("paint", lying.call(0.45, 1.38), [[0, 0], [0.62, 0], [0.62, 1.7], [0.52, 1.95], [0, 2.02]], 24)
			m.color = gold
			for z in [0.1, -0.75]:
				m.turned("paint", lying.call(z, 1.38), [[0.60, 0], [0.65, 0], [0.65, 0.14], [0.60, 0.14]], 24)
			m.ball("paint", Vector3(0, 1.38, -1.62), 0.17, 1.0, 12)
			m.box("paint", Vector3(0, 1.75, 0.95), Vector3(1.6, 1.9, 1.2), 0.08)
			m.color = Color(0.12, 0.2, 0.34)
			m.box("paint", Vector3(0, 2.8, 0.95), Vector3(1.95, 0.22, 1.6), 0.1)
			for s in [-1.0, 1.0]:
				m.box("paint", Vector3(0.79 * s, 2.1, 0.95), Vector3(0.06, 0.62, 0.66), 0.02)
			m.turned("paint", Vector3(0, 1.9, -0.95), [[0.17, 0], [0.17, 0.45], [0.30, 0.78], [0.22, 0.80], [0, 0.72]], 16)
			m.color = red
			m.ball("paint", Vector3(0, 2.02, -0.2), 0.24, 0.9, 12)
		else:
			m.color = [Color.WHITE, Color(0.20, 0.45, 0.70), gold][i]
			m.box("paint", Vector3(0, 0.76, 0), Vector3(1.9, 0.44, 2.8), 0.1)
			m.color = [Color.WHITE, gold, red][i]
			for z in [-1.25, 1.25]:
				m.box("paint", Vector3(0, 1.06, z), Vector3(1.7, 0.2, 0.16), 0.05)
		m.color = Color(0.25, 0.2, 0.18)
		m.tube("metal", Vector3(0, 0.55, 1.3), Vector3(0, 0.55, 2.05), 0.07, 8) if i < 2 else null
		c.add_child(m.node())
		for z in [-1.0, 1.0] if i else [-1.1, 0.0, 1.1]:
			for x in [-1.0, 1.0]:
				var w := Make.new()
				w.color = Color(0.20, 0.16, 0.14) if i == 0 else red
				w.turned("paint", Transform3D(Basis(Vector3.BACK, PI / 2), Vector3(0.11, 0, 0)), [[0, 0], [0.42, 0], [0.42, 0.22], [0, 0.22]], 18)
				w.color = gold
				w.ball("paint", Vector3(0.12 * x, 0, 0), 0.13, 0.8, 8)
				w.box("paint", Vector3(0.12 * x, 0.2, 0), Vector3(0.05, 0.3, 0.09), 0.01)
				var n := w.node()
				n.position = Vector3(0.86 * x, 0.70, z)
				c.add_child(n)
				wheels.append(n)

	func _place(carry := true) -> void:
		var hero = game.hero
		for i in 3:
			var c := cars[i]
			var was := c.global_transform
			c.transform = at(way - BEHIND[i])
			if not carry or hero == null or hero.mode not in ["ground", "stun"]:
				continue
			var p: Vector3 = was.affine_inverse() * hero.global_position
			if absf(p.x) < 1.15 and absf(p.z) < 1.65 and p.y > 0.7 and p.y < 2.4:  # the engine itself carries whoever stands there along
				hero.face += wrapf(c.global_rotation.y - was.basis.get_euler().y, -PI, PI)
				rode += 1.0 / 60.0
				if rode > 1.0 and rode - 1.0 / 60.0 <= 1.0:
					Yard.did("ride")
					Yard.did("moving platform")

	func _physics_process(d: float) -> void:
		var hero = game.hero
		if hero == null or hero.global_position.distance_squared_to(global_position) > 3600.0:
			return
		hit -= d
		if rest > 0.0:
			rest -= d
			return
		var left := HALT - way
		speed = move_toward(speed, fast if left < 0.0 else minf(fast, sqrt(4.0 * left) + 0.25), 3.0 * d)
		way += speed * d
		if left > 0.0 and way >= HALT:
			rest = 3.2
			speed = 0.0
		if way >= LONG:
			way -= LONG
		_place()
		for w in wheels:
			w.rotation.x -= speed * d / 0.42
		var p: Vector3 = cars[0].to_local(hero.global_position)
		if hit <= 0.0 and speed > 1.0 and p.y < 1.4 and p.z < -1.2 and p.z > -2.5 and absf(p.x) < 1.25 and hero.mode in ["ground", "air"]:
			hit = 1.2
			if hero.take_hit(0.12 + 0.12 * Yard.hard, cars[0].global_position, "run over by the toy train", 8.0):
				Yard.did("knocked back")


## Snoring: air that comes and goes.
class Snore extends Area3D:
	var push := Vector3.ZERO
	var t := 0.0
	var puffs := []
	var game: Node3D

	func _physics_process(d: float) -> void:
		t += d
		var k := fposmod(t, 4.4)
		var on := k > 2.7
		set_meta("push", push * sin((k - 2.7) / 1.7 * PI) if on else Vector3.ZERO)
		if on and k - d <= 2.7 and game.hero.global_position.distance_to(global_position) < 9.0:
			Yard.did("wind")
			Marks.burst(game, global_position + Vector3.UP * 1.0, "dust", 1.6)


## A thrown crumb of cheese: rolls, lies there, smells.
class Crumb extends RigidBody3D:
	var game: Node3D
	var left := 9.0
	var lies := false

	func _physics_process(d: float) -> void:
		left -= d
		if not lies and linear_velocity.length() < 1.5:
			lies = true
			game.smell(self)
		if left <= 0.0:
			game.crumbs_out.erase(self)
			Yard.forget(self)
			queue_free()


## A trap with a spring, baited. Whoever steps on the bait is out; anything else that falls on it sets it off too.
class Trap extends Node3D:
	var game: Node3D
	var set_off := false
	var t := 0.0
	var bow: Node3D

	func _physics_process(d: float) -> void:
		if set_off:
			t += d
			if bow:
				bow.rotation.x = lerpf(bow.rotation.x, PI, 1.0 - exp(-40.0 * d))
			return
		var hero = game.hero
		var p: Vector3 = to_local(hero.global_position)
		var by_hero: bool = absf(p.x) < 1.2 and p.z > -1.6 and p.z < 1.4 and p.y < 1.2
		var by := by_hero
		if not by:
			for c in game.crumbs_out:
				var q: Vector3 = to_local(c.global_position)
				by = by or absf(q.x) < 1.3 and absf(q.z) < 1.8 and q.y < 1.2
		if by:
			set_off = true
			Marks.burst(game, global_position + Vector3.UP * 0.5, "sparks", 1.2)
			game.noise(global_position, 24.0)
			if by_hero:
				hero.take_hit(0.4 + 0.2 * Yard.hard, global_position, "caught in the mousetrap", 9.0)
			else:
				Yard.did("outplay")
				Yard.treat("the trap is sprung")
