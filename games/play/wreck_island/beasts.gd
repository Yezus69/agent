extends RefCounted
## WHO LIVES HERE: wolves that sleep by day and hunt by night but fear fire, a boar that charges, deer and crabs that flee, a shark in the lagoon.

const Foe := preload("res://kit/foe.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const M := preload("res://play/wreck_island/make.gd")


class Wolf extends "res://kit/foe.gd":
	var g: Node3D
	var shy := 0.0  # seconds it has had enough
	var scared := 0.0
	var _scent := 6.0

	func _init(game: Node3D, change := {}) -> void:
		g = game
		super("wolf", change)

	func _think() -> void:
		if not dead:
			shy -= 0.1
			leash = 90.0 if g.sky.night() else 30.0
			if mode == "calm":
				if g.sky.night():
					does = "wander"
					roam = 9.0
					_scent -= 0.1
					if _scent <= 0.0:
						_scent = lerpf(13.0, 6.0, Yard.hard)
						if shy <= 0.0 and is_instance_valid(Yard.me) and not g.asleep and g.fear(Yard.me) <= 0.0 and global_position.distance_to(Yard.me.global_position) < 70.0:
							wake(Yard.me)
				elif does != "sleep":
					if _flat(home - global_position).length() < 1.2:
						does = "sleep"
					else:
						_go("home")
		super()

	func _hunt() -> void:
		var keep_off: float = g.fear(target)
		if keep_off > 0.0:
			scared += 0.1
			var to := _flat(global_position - target.global_position)
			var far := to.length()
			watch = target.global_position
			if scared > 9.0:
				scared = 0.0
				shy = 22.0
				target = null
				Marks.say(self, "...", tall + 0.35, Color(0.6, 0.85, 1.0))
				Yard.did("shake off")
				_go("home")
			elif far < keep_off:
				_head(global_position + to.normalized() * 4.0, run)
			elif far > keep_off + 3.5:
				_head(target.global_position, walk * 1.6)
			else:
				_head(global_position + to.normalized().rotated(Vector3.UP, 1.4 * _side) * 3.0, walk * 1.3, true)
			return
		scared = maxf(0.0, scared - 0.05)
		super()
		var next := global_position + wish.normalized() * 1.2
		if g.isle.land.y(next.x, next.z) < -0.45 and mode == "chase":  # no wolf swims
			wish = Vector3.ZERO


class Boar extends "res://kit/foe.gd":
	var g: Node3D

	func _init(game: Node3D, change := {}) -> void:
		g = game
		super("bull", {"look": ["cubeworldkit/pig"], "tall": 1.0, "wide": 0.42, "hearts": 4.0, "weight": 1.6, "poise": 99.0, "walk": 1.2, "run": 3.8, "sight": 9.5, "hearing": 7.0, "cone": 150.0, "does": "wander", "roam": 7.0, "leash": 24.0, "nerve": 4.0,
			"turn": 3.6, "gap": 1.8, "press": true, "names": "boar", "bleeds": "dust", "calls": 0.0, "tint": Color(0.2, 0.1, 0.05),
			"attacks": [{"do": "charge", "wind": 0.95, "dash": 9.5, "long": 13.0, "near": 2.6, "far": 12.0, "reach": 0.9, "hurts": 0.17, "push": 9.0, "open": 2.8, "rest": 1.0, "mark": true, "red": true}, {"wind": 0.6, "reach": 1.5, "hurts": 0.1, "push": 6.0, "arc": 80.0}]})
		_set_all(change)

	func _dress() -> void:
		super()
		if body == null:
			return
		var white := StandardMaterial3D.new()
		white.albedo_color = Color("f2ead2")
		var dark := StandardMaterial3D.new()
		dark.albedo_color = Color("20130d")
		dark.roughness = 1.0
		for s in [-1.0, 1.0]:  # tusks
			var c := CylinderMesh.new()
			c.top_radius = 0.004
			c.bottom_radius = 0.035
			c.height = 0.2
			var n := MeshInstance3D.new()
			n.mesh = c
			n.material_override = white
			n.position = Vector3(s * 0.13, 0.42, -0.66)
			n.rotation = Vector3(-0.7, 0, -s * 0.35)
			body.add_child(n)
		for i in 7:  # bristles along its back
			var c := PrismMesh.new()
			c.size = Vector3(0.05, 0.2 - 0.012 * i, 0.16)
			var n := MeshInstance3D.new()
			n.mesh = c
			n.material_override = dark
			n.position = Vector3(0, 1.0, -0.38 + 0.13 * i)
			body.add_child(n)


## Runs away and never fights. Moves along the ground without physics of its own, so that it costs next to nothing.
class Prey extends CharacterBody3D:
	var g: Node3D
	var kind := "deer"
	var tall := 1.6
	var fast := 6.6
	var hearts := 2.0
	var meat := 2
	var afraid := 9.0
	var home := Vector3.ZERO
	var dead := false
	var mode := "calm"
	var _to := Vector3.ZERO
	var _wait := 1.0
	var _run := 0.0
	var _face := 0.0
	var _model: Node3D
	var _clock := 0
	var _t := 0.0
	var _hurt := 0.0

	func _init(game: Node3D, what: String, at: Vector3) -> void:
		g = game
		kind = what
		home = at
		position = at
		if kind == "crab":
			tall = 0.32
			fast = 3.4
			hearts = 1.0
			meat = 1
			afraid = 4.5

	func _ready() -> void:
		collision_layer = 4
		collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = CapsuleShape3D.new()
		c.shape.radius = 0.4 if kind != "crab" else 0.34
		c.shape.height = maxf(tall, 0.8)
		c.position.y = maxf(tall, 0.7) * 0.5
		add_child(c)
		add_to_group("prey")
		_clock = int(absf(home.x * 7.0 + home.z * 3.0)) % 6
		_face = fmod(home.x * 3.1, TAU)
		_to = home
		Yard.thing(self, kind, {"good": true, "size": Vector3(0.7, tall, 0.7)})
		if M.seen:
			_model = Lib.make({"deer": "ultimate_animated_animals/deer", "stag": "ultimate_animated_animals/stag", "crab": "crab/crab_f75d0b6d", "rabbit": "rabbit/low_poly_rabbit_28441202"}[kind], tall)
			add_child(_model)
			_model.rotation.y = PI / 2 if kind == "crab" else 0.0

	func take_hit(share := 0.25, from = null, _why := "", _push := 0.0) -> bool:
		if dead:
			return false
		hearts -= share / 0.25
		_hurt = 0.3
		Marks.burst(self, global_position + Vector3(0, 0.6 * tall, 0), "dust", 0.8)
		if hearts <= 0.0:
			dead = true
			mode = "dead"
			_t = 0.0
			collision_layer = 0
			Yard.forget(self)
			if M.seen:
				Lib.play(_model, "die")
			g.drop("raw", global_position, meat)
		elif from is Node3D:
			_flee(from.global_position)
		return true

	func _flee(from: Vector3) -> void:
		mode = "flee"
		_run = 2.6
		var off := (global_position - from) * Vector3(1, 0, 1)
		var best := -1e9
		for i in 7:
			var a := (i - 3) * 0.5
			var q := global_position + off.normalized().rotated(Vector3.UP, a) * 9.0
			var y: float = g.isle.land.y(q.x, q.z)
			var v := -absf(a) - 0.05 * q.distance_to(home) - (20.0 if y < (0.1 if kind != "crab" else -0.3) or g.isle.land.steep(q.x, q.z) > 34.0 or g.isle.land._busy(q.x, q.z) == 3 else 0.0)
			if v > best:
				best = v
				_to = q
		if best < -15.0:  # cornered at the shore: back inland, past whoever comes
			_to = global_position * Vector3(0.55, 1.0, 0.55)

	func _physics_process(d: float) -> void:
		_t += d
		if dead:
			if _t > 1.8:
				Look.burst("poof", global_position + Vector3(0, 0.3, 0), {"size": tall * 0.6})
				queue_free()
			return
		_clock += 1
		var near: float = global_position.distance_squared_to(g.hero.global_position)
		if near > 2500.0 and _clock % 8 != 0:
			velocity = Vector3.ZERO
			return
		if near > 2500.0:
			d *= 8.0
		elif near > 400.0:  # farther off two steps at once will do
			if _clock % 2:
				return
			d *= 2.0
		if _clock % 6 == 0 or d > 0.1:
			var v: float = Vector2(g.hero.velocity.x, g.hero.velocity.z).length()
			if near < pow(afraid * (1.0 if v > 2.6 else 0.45), 2.0) and mode != "flee":
				_flee(g.hero.global_position)
		var go := (_to - global_position) * Vector3(1, 0, 1)
		var pace := 0.0
		if mode == "flee":
			_run -= d
			pace = fast
			if _run <= 0.0 or go.length() < 0.8:
				mode = "calm"
				_wait = 1.5
				_to = global_position
		elif go.length() > 0.5:
			pace = 1.1 if kind != "crab" else 0.7
		else:
			_wait -= d
			if _wait <= 0.0:
				_wait = Yard.r.randf_range(1.5, 5.0)
				var a := Yard.r.randf() * TAU
				var q := home + Vector3(sin(a), 0, cos(a)) * Yard.r.randf_range(1.0, 5.0)
				if g.isle.land.y(q.x, q.z) > 0.15 and g.isle.land._busy(q.x, q.z) in [0, 1, 4]:
					_to = q
		if pace > 0.0 and go.length() > 0.05:
			velocity = go.normalized() * pace
			_face = rotate_toward(_face, atan2(-go.x, -go.z), 7.0 * d)
			var next := global_position + velocity * d
			next.y = g.isle.land.y(next.x, next.z)
			if next.y < (0.0 if kind != "crab" else -0.35) and next.length_squared() > global_position.length_squared():  # not into the sea
				_to = global_position * Vector3(0.6, 1.0, 0.6)
			else:
				global_position = next
			rotation.y = _face
		else:
			velocity = Vector3.ZERO
		if _model:
			_hurt = maxf(0.0, _hurt - d)
			if kind == "crab":
				Lib.play(_model, "walk" if pace > 0.0 else "idle", 0.1, 2.4 if pace > 2.0 else 1.0)
			else:
				Lib.play(_model, ("run" if pace > 3.0 else "walk") if pace > 0.0 else ("eat" if int(_t * 0.2) % 2 == 0 and Lib.has(_model, "eat") else "idle"), 0.2, 1.0 if pace <= 3.0 else pace / 5.0)


## Keeps to deep water. Whoever swims there for long is bitten.
class Shark extends Node3D:
	var g: Node3D
	var tall := 1.1
	var way := 0.0  # where on its round it is
	var mode := "round"
	var velocity := Vector3.ZERO
	var _t := 0.0
	var _bold := 0.0
	var _model: Node3D
	var _wait := 0.0

	func _init(game: Node3D) -> void:
		g = game

	func _ready() -> void:
		way = g.isle.base + 0.7 * g.isle.side
		global_position = _place()
		Yard.thing(self, "shark", {"hurts": true, "size": Vector3(1.4, 1.2, 3.4)})
		if M.seen:
			_model = Lib.make("pirate_kit/characters_shark", 1.25)
			add_child(_model)

	func _place() -> Vector3:
		var r: float = g.isle.wide + 21.0
		return Vector3(sin(way) * r, -0.75, cos(way) * r)

	func _physics_process(d: float) -> void:
		_t += d
		_wait -= d
		var h: Node3D = g.hero
		var p: Vector3 = h.global_position
		var deep: float = g.isle.land.y(p.x, p.z)
		var swims: bool = h.mode == "swim" and deep < -1.9
		_bold = clampf(_bold + d / lerpf(4.0, 1.6, Yard.hard), 0.0, 1.0) if swims and _wait <= 0.0 else maxf(0.0, _bold - 0.4 * d)
		var to := _place() - global_position
		var pace := 2.6
		if mode == "round":
			way += d * 2.4 / (g.isle.wide + 21.0) * g.isle.side
			pace = 3.4
			if _bold >= 1.0:
				mode = "hunt"
				g.screen.say("A shark! Out of the water!", "wave-crest")
		elif mode == "hunt":
			to = p + Vector3(0, -0.3, 0) - global_position
			pace = lerpf(5.4, 7.2, Yard.hard)
			if not swims and _bold <= 0.0 or g.isle.land.y(global_position.x, global_position.z) > -1.0:
				mode = "round"
				_wait = 4.0
			elif to.length() < 1.6:
				h.take_hit(lerpf(0.2, 0.34, Yard.hard), self, "the shark", 5.0)
				Look.burst("splash", p, {"size": 1.6})
				mode = "round"
				_wait = lerpf(9.0, 4.0, Yard.hard)
				_bold = 0.0
		velocity = velocity.lerp(to.normalized() * pace, minf(1.0, 2.5 * d))
		global_position += velocity * d
		global_position.y = clampf(global_position.y, -2.6, -0.62)
		if velocity.length() > 0.3:
			rotation.y = lerp_angle(rotation.y, atan2(-velocity.x, -velocity.z), minf(1.0, 4.0 * d))
		if _model:
			Lib.play(_model, "swim_fast" if mode == "hunt" else "swim", 0.2)


## Gulls over the bay: only to be M.seen.
class Gulls extends Node3D:
	var _birds := []
	var _t := 0.0

	func _ready() -> void:
		for i in 5:
			var b := Node3D.new()
			add_child(b)
			var m := StandardMaterial3D.new()
			m.albedo_color = Color("f4f4ee")
			m.cull_mode = BaseMaterial3D.CULL_DISABLED
			var tip := StandardMaterial3D.new()
			tip.albedo_color = Color("4a4e58")
			tip.cull_mode = BaseMaterial3D.CULL_DISABLED
			var trunk := CapsuleMesh.new()
			trunk.radius = 0.09
			trunk.height = 0.6
			var t := MeshInstance3D.new()
			t.mesh = trunk
			t.material_override = m
			t.rotation.x = PI / 2
			b.add_child(t)
			var wings := []
			for s in [-1.0, 1.0]:
				var w := Node3D.new()
				b.add_child(w)
				var q := PrismMesh.new()
				q.size = Vector3(0.75, 0.3, 0.02)
				q.left_to_right = 0.5
				var n := MeshInstance3D.new()
				n.mesh = q
				n.material_override = m
				n.rotation = Vector3(-PI / 2, 0, s * -0.2)
				n.position = Vector3(s * 0.4, 0, 0)
				w.add_child(n)
				var u := MeshInstance3D.new()
				u.mesh = q
				u.material_override = tip
				u.scale = Vector3(0.4, 0.55, 1.0)
				u.rotation = Vector3(-PI / 2, 0, s * -0.5)
				u.position = Vector3(s * 0.82, 0.0, 0.08)
				w.add_child(u)
				wings.append(w)
			_birds.append([b, wings, i])

	func _process(d: float) -> void:
		_t += d
		for q in _birds:
			var i: int = q[2]
			var a := _t * (0.22 + 0.03 * i) + i * 1.7
			var r := 9.0 + 2.6 * i
			q[0].position = Vector3(sin(a) * r, 11.0 + 1.5 * i + 1.2 * sin(_t * 0.4 + i), cos(a) * r * 0.8)
			q[0].rotation = Vector3(0, a - PI / 2, 0.35)
			var beat := sin(_t * 7.0 + i * 2.0) * (0.55 if sin(_t * 0.5 + i) > -0.2 else 0.08)
			q[1][0].rotation.z = -beat
			q[1][1].rotation.z = beat
