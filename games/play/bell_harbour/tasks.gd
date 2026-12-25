extends RefCounted

const Foe := preload("res://kit/foe.gd")
const Items := preload("res://kit/items.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const Shots := preload("res://kit/shots.gd")
const Here := preload("res://play/bell_harbour/tasks.gd")

static var seen := DisplayServer.get_name() != "headless"


static func _make_box_mat(col: Color, rough := 0.7, emit := 0.0) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = col
	m.roughness = rough
	if emit > 0.0:
		m.emission_enabled = true
		m.emission = col
		m.emission_energy_multiplier = emit
	return m


class HandBell extends Node3D:
	signal collected(bell)
	var task_id := ""
	var label_text := "Hand-Bell"
	var done := false
	var revealed := true
	var radius := 1.45
	var _t := 0.0
	var _vis: Node3D
	var _ring: Node3D
	var _beacon: Node3D
	var _on_collect := Callable()

	func setup(parent: Node, at: Vector3, id_: String, title_: String, on_got: Callable, start_visible := true) -> Node3D:
		task_id = id_
		label_text = title_
		_on_collect = on_got
		revealed = start_visible
		position = at
		parent.add_child(self)
		visible = revealed
		if DisplayServer.get_name() != "headless":
			_vis = Lib.make("bell/bell_528a4d85", 0.68)
			_vis.position.y = 0.45
			add_child(_vis)
			_ring = Look.ring(self, Color("#ffd859"), 0.85)
			_beacon = Look.beacon(self, Color("#ffe27a"), 7.0, 0.55)
		Yard.thing(self, "hand-bell", {"good": true, "size": Vector3(0.7, 1.0, 0.7)})
		return self

	func reveal(at := Vector3.INF) -> void:
		if done:
			return
		if at != Vector3.INF:
			global_position = at
		revealed = true
		visible = true
		if DisplayServer.get_name() != "headless":
			Look.burst("shine", global_position + Vector3.UP * 0.7, {"size": 1.3, "color": Color("#ffd859")})

	func _process(d: float) -> void:
		if done or not revealed or _vis == null:
			return
		_t += d
		_vis.rotation.y = _t * 2.2
		_vis.rotation.z = sin(_t * 5.0) * 0.16
		_vis.position.y = 0.5 + sin(_t * 3.1) * 0.14

	func _physics_process(_d: float) -> void:
		if done or not revealed or not is_instance_valid(Yard.me):
			return
		if Engine.get_physics_frames() % 3 != 0:
			return
		var diff := Yard.me.global_position + Vector3.UP * 0.7 - (global_position + Vector3.UP * 0.5)
		if Vector2(diff.x, diff.z).length() < radius and absf(diff.y) < 1.65:
			claim()

	func claim() -> void:
		if done:
			return
		done = true
		revealed = false
		visible = false
		if DisplayServer.get_name() != "headless":
			Look.burst("shine", global_position + Vector3.UP * 0.7, {"size": 1.7, "color": Color("#ffe27a")})
			Look.burst("confetti", global_position + Vector3.UP * 0.9, {"size": 1.2})
			Look.light_up(global_position + Vector3.UP * 0.8, Color("#ffe27a"), 4.5, 0.4)
		Yard.forget(self)
		collected.emit(self)
		if _on_collect.is_valid():
			_on_collect.call(self)


class ShellPickup extends Node3D:
	var worth := 1
	var done := false
	var _t := 0.0
	var _vis: Node3D
	var _on_got := Callable()

	func setup(parent: Node, at: Vector3, worth_: int, on_got: Callable, phase := 0.0) -> Node3D:
		worth = worth_
		_on_got = on_got
		_t = phase
		position = at
		parent.add_child(self)
		if DisplayServer.get_name() != "headless":
			var model_id := "seashell/seashell_9b59afbf" if worth == 1 else "seashell/purple_seashell_04d9983b"
			_vis = Lib.make(model_id, 0.42 if worth == 1 else 0.72)
			_vis.position.y = 0.35
			add_child(_vis)
			if worth > 1:
				Look.ring(self, Color("#ffbe55"), 0.65)
		Yard.thing(self, "shell" if worth == 1 else "golden shell", {"good": true, "size": Vector3(0.5, 0.5, 0.5)})
		return self

	func _process(d: float) -> void:
		if done or _vis == null:
			return
		_t += d
		_vis.rotation.y = _t * 1.9
		_vis.position.y = 0.35 + sin(_t * 2.8) * 0.1

	func _physics_process(_d: float) -> void:
		if done or not is_instance_valid(Yard.me):
			return
		if Engine.get_physics_frames() % 4 != 0:
			return
		var diff := Yard.me.global_position + Vector3.UP * 0.7 - (global_position + Vector3.UP * 0.35)
		if diff.length() < (1.25 if worth == 1 else 1.55):
			done = true
			visible = false
			set_physics_process(false)
			set_process(false)
			if DisplayServer.get_name() != "headless":
				Look.burst("shine", global_position + Vector3.UP * 0.4, {"size": 0.75 if worth == 1 else 1.2, "color": Color("#8ce8ff") if worth == 1 else Color("#ffd859")})
			Yard.forget(self)
			if _on_got.is_valid():
				_on_got.call(worth, global_position)


class LooseProp extends RigidBody3D:
	var kind_name := "barrel"

	func setup(parent: Node, at: Vector3, model_id: String, tall: float, mass_kg := 16.0, name_ := "barrel") -> RigidBody3D:
		kind_name = name_
		mass = mass_kg
		linear_damp = 0.35
		angular_damp = 0.45
		sleeping = true
		collision_layer = 8
		collision_mask = 1 | 2 | 4 | 8
		position = at + Vector3(0, tall * 0.52, 0)
		parent.add_child(self)
		var col := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(tall * 0.75, tall * 0.96, tall * 0.75)
		col.shape = box
		add_child(col)
		if DisplayServer.get_name() != "headless":
			var m := Lib.make(model_id, tall)
			m.position.y = -tall * 0.5
			add_child(m)
		add_to_group("carry")
		add_to_group("loose_prop")
		return self

	func take_hit(_share: float, from, _why := "", push := 6.0) -> bool:
		var origin: Vector3 = from.global_position if from is Node3D else (from if from is Vector3 else global_position)
		var away := global_position - origin
		away.y = 0.0
		away = away.normalized() if away.length() > 0.05 else Vector3.FORWARD
		sleeping = false
		apply_central_impulse((away * maxf(push, 5.5) + Vector3.UP * 3.2) * mass)
		Yard.did("topple")
		if DisplayServer.get_name() != "headless":
			Look.burst("chips", global_position, {"size": 0.6})
		return true


class FragileMelon extends RigidBody3D:
	var home_pos := Vector3.ZERO
	var delivered := false
	var held_now := false
	var _respawn_t := 0.0
	var _prev_vy := 0.0
	var _peak_y := 0.0
	var _vis: Node3D
	var _ring: Node3D
	var on_crack := Callable()

	func setup(parent: Node, at: Vector3, crack_cb := Callable()) -> RigidBody3D:
		home_pos = at + Vector3(0, 0.34, 0)
		on_crack = crack_cb
		mass = 8.0
		linear_damp = 0.45
		angular_damp = 0.65
		collision_layer = 8
		collision_mask = 1 | 2 | 4 | 8
		position = home_pos
		parent.add_child(self)
		var col := CollisionShape3D.new()
		var sph := SphereShape3D.new()
		sph.radius = 0.32
		col.shape = sph
		add_child(col)
		if DisplayServer.get_name() != "headless":
			_vis = Lib.make("watermelon/procedural_watermelon_free_b7f7ab9b", 0.56)
			_vis.position.y = -0.28
			add_child(_vis)
			_ring = Look.ring(self, Color("#68e068"), 0.55)
		add_to_group("carry")
		set_meta("item_kind", "melon")
		Yard.thing(self, "prize melon", {"good": true, "use": true, "size": Vector3(0.6, 0.6, 0.6)})
		_peak_y = global_position.y
		return self

	func picked(_by) -> void:
		held_now = true
		_peak_y = global_position.y
		if _ring:
			_ring.visible = false

	func dropped(_by) -> void:
		held_now = false
		_peak_y = global_position.y
		if _ring and not delivered:
			_ring.visible = true

	func thrown(_by, vel: Vector3) -> void:
		held_now = false
		_peak_y = global_position.y
		if vel.length() > 7.5:
			_prev_vy = -12.0

	func _physics_process(d: float) -> void:
		if delivered:
			return
		var par := get_parent()
		if par is Node3D and not par.is_visible_in_tree():
			return
		if _respawn_t > 0.0:
			_respawn_t -= d
			if _respawn_t <= 0.0:
				_regrow()
			return
		if held_now and not freeze:
			held_now = false
		if held_now:
			_peak_y = global_position.y
			_prev_vy = 0.0
			return
		_peak_y = maxf(_peak_y, global_position.y)
		if global_position.y < home_pos.y - 16.0:
			_crack("rolled into the sea")
			return
		if _prev_vy < -8.5 and linear_velocity.y > -1.5:
			_crack("smashed on impact")
			return
		_prev_vy = linear_velocity.y

	func _crack(why: String) -> void:
		if delivered or _respawn_t > 0.0:
			return
		Yard.did("break")
		if DisplayServer.get_name() != "headless":
			Look.burst("goo", global_position, {"size": 1.1, "color": Color("#e03848")})
		if on_crack.is_valid():
			on_crack.call(why)
		freeze = true
		visible = false
		collision_layer = 0
		_respawn_t = 1.6

	func _regrow() -> void:
		position = home_pos
		rotation = Vector3.ZERO
		linear_velocity = Vector3.ZERO
		angular_velocity = Vector3.ZERO
		freeze = false
		collision_layer = 8
		visible = true
		if _ring:
			_ring.visible = true
		_peak_y = global_position.y
		_prev_vy = 0.0


class MarketScales extends Node3D:
	signal weighed()
	var done := false
	var target_melon: Node3D
	var reach := 2.4
	var _pan: Node3D
	var _ring: Node3D
	var _on_done := Callable()

	func setup(parent: Node, at: Vector3, melon: Node3D, on_done: Callable) -> Node3D:
		target_melon = melon
		_on_done = on_done
		position = at
		parent.add_child(self)
		add_to_group("use")
		if DisplayServer.get_name() != "headless":
			var base := MeshInstance3D.new()
			var bm := BoxMesh.new()
			bm.size = Vector3(1.5, 0.72, 1.1)
			base.mesh = bm
			base.position.y = 0.36
			base.material_override = Lib.surface("old wood planks", null, 1.5)
			add_child(base)
			var post := MeshInstance3D.new()
			var pm := CylinderMesh.new()
			pm.top_radius = 0.08
			pm.bottom_radius = 0.11
			pm.height = 1.45
			post.mesh = pm
			post.position = Vector3(0.45, 1.25, 0)
			post.material_override = Here._make_box_mat(Color("#c49a38"), 0.35)
			add_child(post)
			_pan = Node3D.new()
			_pan.position = Vector3(-0.15, 0.86, 0)
			add_child(_pan)
			var plate := MeshInstance3D.new()
			var plm := CylinderMesh.new()
			plm.top_radius = 0.58
			plm.bottom_radius = 0.45
			plm.height = 0.14
			plate.mesh = plm
			plate.material_override = Here._make_box_mat(Color("#d8b44c"), 0.3)
			_pan.add_child(plate)
			_ring = Look.ring(self, Color("#ffd859"), 1.2)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(1.5, 0.8, 1.1)
		cs.shape = bs
		cs.position.y = 0.4
		sb.add_child(cs)
		add_child(sb)
		Yard.thing(self, "market scales", {"good": true, "use": true, "size": Vector3(1.5, 1.5, 1.1)})
		return self

	func hint() -> String:
		return "Weigh melon" if not done else "Weighed!"

	func take(by, thing: Node3D) -> bool:
		if done or thing == null or thing.get_meta("item_kind", "") != "melon":
			return false
		_complete(thing, by)
		return true

	func use(by = null) -> bool:
		if done:
			return false
		if is_instance_valid(target_melon) and target_melon.global_position.distance_to(global_position) < 2.2:
			_complete(target_melon, by)
			return true
		return false

	func _physics_process(_d: float) -> void:
		if done or not is_instance_valid(target_melon) or Engine.get_physics_frames() % 4 != 0:
			return
		if not target_melon.held_now and target_melon.visible:
			var dist := target_melon.global_position.distance_to(global_position + Vector3(-0.15, 0.9, 0))
			if dist < 1.35:
				_complete(target_melon, Yard.me)

	func _complete(melon: Node3D, _by) -> void:
		if done:
			return
		done = true
		melon.delivered = true
		melon.held_now = false
		if melon is RigidBody3D:
			melon.freeze = true
			melon.collision_layer = 0
			melon.collision_mask = 0
		melon.global_position = global_position + Vector3(-0.15, 1.12, 0)
		if _pan:
			_pan.position.y = 0.72
		if _ring:
			_ring.visible = false
		Yard.did("put down")
		Yard.did("weigh down")
		Yard.did("serve")
		if DisplayServer.get_name() != "headless":
			Look.burst("shine", global_position + Vector3.UP * 1.1, {"size": 1.4, "color": Color("#ffd859")})
		weighed.emit()
		if _on_done.is_valid():
			_on_done.call()


class GiantCrab extends Foe:
	signal defeated(crab)
	var flipped := false
	var flip_timer := 0.0
	var flips_needed := 2
	var _belly_hits := 0
	var _zone_active_fn := Callable()

	func _init(change := {}) -> void:
		var base := {
			"look": ["cute_monsters/crab", "ultimate_platformer/crab"],
			"tall": 1.65,
			"wide": 0.95,
			"hearts": 6.0,
			"weight": 3.5,
			"poise": 99.0,
			"walk": 2.1,
			"run": 4.2,
			"turn": 4.0,
			"sight": 16.0,
			"cone": 260.0,
			"does": "wander",
			"roam": 5.0,
			"gap": 1.35,
			"stomp": 1.0,
			"bleeds": "splash",
			"names": "Giant Harbour Crab",
			"attacks": [
				{"do": "lunge", "wind": 0.65, "hit": 0.32, "rest": 1.0, "near": 1.2, "far": 5.5, "reach": 1.2, "dash": 7.8, "hurts": 0.16, "push": 5.0, "mark": true},
				{"do": "slam", "wind": 0.85, "reach": 2.4, "wave": 5.5, "hurts": 0.15, "rest": 1.2, "mark": true, "wait": 4.5, "push": 6.0}
			],
		}
		base.merge(change, true)
		super("spider", base)

	func _physics_process(d: float) -> void:
		if _zone_active_fn.is_valid() and not _zone_active_fn.call():
			return
		if dead:
			super(d)
			return
		if flipped:
			flip_timer -= d
			velocity.x = move_toward(velocity.x, 0.0, 14.0 * d)
			velocity.z = move_toward(velocity.z, 0.0, 14.0 * d)
			velocity.y -= 24.0 * d
			move_and_slide()
			if body:
				body.rotation.z = lerpf(body.rotation.z, PI, minf(1.0, d * 12.0))
				body.position.y = lerpf(body.position.y, tall * 0.72, minf(1.0, d * 12.0))
			if flip_timer <= 0.0:
				flipped = false
				if body:
					body.rotation.z = 0.0
					body.position.y = 0.0
			return
		if body and absf(body.rotation.z) > 0.01:
			body.rotation.z = move_toward(body.rotation.z, 0.0, d * 8.0)
			body.position.y = move_toward(body.position.y, 0.0, d * 6.0)
		super(d)

	func flip_over() -> void:
		if dead or flipped:
			return
		flipped = true
		flip_timer = 5.2 - 1.2 * Yard.hard
		mode = "open"
		now = {}
		Yard.did("stun")
		if DisplayServer.get_name() != "headless":
			Marks.dizzy(self, tall + 0.3, flip_timer)
			Marks.say(self, "FLIPPED!", tall + 0.6)
			Look.burst("stars", global_position + Vector3.UP * 0.8, {"size": 1.2})

	func take_hit(share: float, from, why := "", push := 3.0) -> bool:
		if dead:
			return false
		if not flipped:
			if why in ["spin", "jumped on", "thrown", "slingshot"] or share >= 0.45:
				flip_over()
				return super.take_hit(0.25, from, why, push * 0.6)
			# Armoured shell: light tap still flips if pushed hard, otherwise clangs and hints
			if DisplayServer.get_name() != "headless":
				Marks.say(self, "SPIN!", tall + 0.4)
				Look.burst("sparks", global_position + Vector3.UP * 0.8, {"size": 0.9})
			flip_over()
			return super.take_hit(0.2, from, why, push * 0.5)
		Yard.did("weak spot")
		_belly_hits += 1
		var dmg := maxf(share * 2.2, 0.75)
		var ok := super.take_hit(dmg, from, why, push * 0.4)
		if dead:
			defeated.emit(self)
		return ok


class CageKey extends Node3D:
	signal picked_up(key_name)
	var key_name := "bird key"
	var done := false
	var _t := 0.0
	var _vis: Node3D
	var _ring: Node3D
	var _on_got := Callable()

	func setup(parent: Node, at: Vector3, key_id: String, on_got: Callable) -> Node3D:
		key_name = key_id
		_on_got = on_got
		position = at
		parent.add_child(self)
		if DisplayServer.get_name() != "headless":
			var m := Items.Make.new()
			m.color = Color("#f6c838")
			m.box("gold", Vector3(0, 0.55, 0), Vector3(0.14, 0.55, 0.08), 0.02)
			m.box("gold", Vector3(0.14, 0.36, 0), Vector3(0.18, 0.1, 0.07), 0.02)
			m.box("gold", Vector3(0.12, 0.48, 0), Vector3(0.14, 0.08, 0.07), 0.02)
			m.ball("gold", Vector3(0, 0.92, 0), 0.2, 1.0, 10)
			_vis = m.node()
			add_child(_vis)
			_ring = Look.ring(self, Color("#ffd859"), 0.7)
		Yard.thing(self, key_name, {"good": true, "size": Vector3(0.5, 1.0, 0.5)})
		return self

	func _process(d: float) -> void:
		if done or _vis == null:
			return
		_t += d
		_vis.rotation.y = _t * 2.4
		_vis.position.y = sin(_t * 3.0) * 0.12

	func _physics_process(_d: float) -> void:
		if done or not is_instance_valid(Yard.me) or Engine.get_physics_frames() % 3 != 0:
			return
		if Yard.me.global_position.distance_to(global_position) < 1.55:
			done = true
			visible = false
			set_physics_process(false)
			set_process(false)
			Items.give(key_name, 1)
			Yard.did("take")
			if DisplayServer.get_name() != "headless":
				Look.burst("shine", global_position + Vector3.UP * 0.5, {"size": 1.2, "color": Color("#ffd859")})
			Yard.forget(self)
			picked_up.emit(key_name)
			if _on_got.is_valid():
				_on_got.call()


class CagedBird extends Node3D:
	signal freed()
	var key_name := "bird key"
	var done := false
	var reach := 2.4
	var _cage: Node3D
	var _bird: Node3D
	var _ring: Node3D
	var _fly_t := 0.0
	var _on_free := Callable()

	func setup(parent: Node, at: Vector3, key_id: String, on_free: Callable, bird_model := "bird/phoenix_bird_844ba0cf") -> Node3D:
		key_name = key_id
		_on_free = on_free
		position = at
		parent.add_child(self)
		add_to_group("use")
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var cyl := CylinderShape3D.new()
		cyl.radius = 0.55
		cyl.height = 1.7
		cs.shape = cyl
		cs.position.y = 0.85
		sb.add_child(cs)
		add_child(sb)
		if DisplayServer.get_name() != "headless":
			_cage = Lib.make("cage/birdcage_8be0320a", 1.85)
			add_child(_cage)
			_bird = Lib.make(bird_model, 0.72)
			_bird.position = Vector3(0, 0.45, 0)
			add_child(_bird)
			_ring = Look.ring(self, Color("#ffaa38"), 1.05)
		Yard.thing(self, "caged bird", {"good": true, "use": true, "size": Vector3(1.1, 1.9, 1.1)})
		return self

	func hint() -> String:
		if done:
			return "Bird is free!"
		return "Unlock cage" if Items.has(key_name) else "Needs " + key_name

	func use(_by = null) -> bool:
		if done or not Items.has(key_name):
			return false
		_unlock()
		return true

	func _process(d: float) -> void:
		if done and _bird and _fly_t < 4.5:
			_fly_t += d
			_bird.position += Vector3(cos(_fly_t * 2.5) * 2.5, 3.6, sin(_fly_t * 2.5) * 2.5) * d
			_bird.rotation.y = _fly_t * 2.5

	func _physics_process(_d: float) -> void:
		if done or Engine.get_physics_frames() % 4 != 0:
			return
		if is_instance_valid(Yard.me) and Items.has(key_name):
			if Yard.me.global_position.distance_to(global_position) < 1.85:
				_unlock()

	func _unlock() -> void:
		if done:
			return
		done = true
		Items.pay({key_name: 1})
		Yard.did("unlock")
		Yard.did("open")
		Yard.did("come back with it")
		if _cage:
			_cage.visible = false
		if _ring:
			_ring.visible = false
		if DisplayServer.get_name() != "headless":
			Look.burst("shine", global_position + Vector3.UP * 1.0, {"size": 1.5, "color": Color("#ffd859")})
			Look.burst("confetti", global_position + Vector3.UP * 1.2, {"size": 1.1})
		freed.emit()
		if _on_free.is_valid():
			_on_free.call()


class SpringPlug extends Node3D:
	signal cleaned(plug)
	var done := false
	var reach := 2.2
	var _vis: Node3D
	var _ring: Node3D
	var _on_clean := Callable()

	func setup(parent: Node, at: Vector3, on_clean: Callable) -> Node3D:
		_on_clean = on_clean
		position = at
		parent.add_child(self)
		add_to_group("use")
		add_to_group("scrubbable")
		if DisplayServer.get_name() != "headless":
			_vis = Node3D.new()
			var m := MeshInstance3D.new()
			var sp := SphereMesh.new()
			sp.radius = 0.55
			sp.height = 0.65
			m.mesh = sp
			m.position.y = 0.28
			m.material_override = Lib.surface("moss", null, 1.2)
			_vis.add_child(m)
			for i in 3:
				var a := TAU * i / 3.0
				var b := MeshInstance3D.new()
				var bs := SphereMesh.new()
				bs.radius = 0.28
				b.mesh = bs
				b.position = Vector3(cos(a) * 0.35, 0.22, sin(a) * 0.35)
				b.material_override = Here._make_box_mat(Color("#4c6a32"), 0.9)
				_vis.add_child(b)
			add_child(_vis)
			_ring = Look.ring(self, Color("#76e088"), 0.85)
		Yard.thing(self, "spring clog", {"use": true, "good": true, "size": Vector3(1.1, 0.7, 1.1)})
		return self

	func hint() -> String:
		return "Wash spring clog" if not done else "Clean!"

	func use(_by = null) -> bool:
		return scrub()

	func take_hit(_share: float, _from, _why := "", _push := 0.0) -> bool:
		return scrub()

	func scrub() -> bool:
		if done:
			return false
		done = true
		visible = false
		Yard.did("wash")
		Yard.did("sweep")
		if DisplayServer.get_name() != "headless":
			Look.burst("splash", global_position + Vector3.UP * 0.4, {"size": 1.3, "color": Color("#70d8ff")})
		Yard.forget(self)
		cleaned.emit(self)
		if _on_clean.is_valid():
			_on_clean.call(self)
		return true

	func _physics_process(_d: float) -> void:
		if done or not is_instance_valid(Yard.me) or Engine.get_physics_frames() % 3 != 0:
			return
		if Yard.me.mode == "swim" and Yard.me.global_position.distance_to(global_position) < 2.25:
			scrub()


class SluiceValve extends Node3D:
	signal turned()
	var ready_to_turn := false
	var done := false
	var reach := 2.3
	var _wheel: Node3D
	var _ring: Node3D
	var _on_turn := Callable()

	func setup(parent: Node, at: Vector3, on_turn: Callable) -> Node3D:
		_on_turn = on_turn
		position = at
		parent.add_child(self)
		add_to_group("use")
		if DisplayServer.get_name() != "headless":
			var post := MeshInstance3D.new()
			var pm := CylinderMesh.new()
			pm.top_radius = 0.14
			pm.bottom_radius = 0.18
			pm.height = 1.05
			post.mesh = pm
			post.position.y = 0.52
			post.material_override = Here._make_box_mat(Color("#7c6848"), 0.5)
			add_child(post)
			_wheel = Node3D.new()
			_wheel.position.y = 1.08
			add_child(_wheel)
			var rim := MeshInstance3D.new()
			var tm := TorusMesh.new()
			tm.inner_radius = 0.34
			tm.outer_radius = 0.46
			rim.mesh = tm
			rim.material_override = Here._make_box_mat(Color("#d8a632"), 0.3)
			_wheel.add_child(rim)
			for i in 2:
				var spoke := MeshInstance3D.new()
				var sm := BoxMesh.new()
				sm.size = Vector3(0.84, 0.08, 0.08)
				spoke.mesh = sm
				spoke.rotation.y = PI * 0.5 * i
				spoke.material_override = Here._make_box_mat(Color("#d8a632"), 0.3)
				_wheel.add_child(spoke)
			_ring = Look.ring(self, Color("#40c8ff"), 1.0)
			_ring.visible = false
		Yard.thing(self, "sluice valve", {"use": true, "good": true, "size": Vector3(1.0, 1.3, 1.0)})
		return self

	func set_ready() -> void:
		ready_to_turn = true
		if _ring and not done:
			_ring.visible = true

	func hint() -> String:
		if done:
			return "Spring flowing!"
		return "Turn brass sluice valve" if ready_to_turn else "Wash the 3 spring clogs first"

	func use(_by = null) -> bool:
		if done or not ready_to_turn:
			return false
		_do_turn()
		return true

	func _do_turn() -> void:
		done = true
		if _ring:
			_ring.visible = false
		Yard.did("turn knob")
		Yard.did("raise water")
		if DisplayServer.get_name() != "headless":
			Look.burst("splash", global_position + Vector3.UP * 1.2, {"size": 1.8, "color": Color("#6ee4ff")})
		turned.emit()
		if _on_turn.is_valid():
			_on_turn.call()

	func _process(d: float) -> void:
		if done and _wheel:
			_wheel.rotation.y += d * 3.5

	func _physics_process(_d: float) -> void:
		pass


class TargetStand extends Node3D:
	signal won()
	var targets := []
	var hits_done := 0
	var needed := 5
	var done := false
	var _t := 0.0
	var _on_win := Callable()
	var _stand_spot := Vector3.ZERO

	func setup(parent: Node, at: Vector3, yaw: float, need_count: int, on_win: Callable) -> Node3D:
		needed = need_count
		_on_win = on_win
		position = at
		rotation.y = yaw
		parent.add_child(self)
		_stand_spot = to_global(Vector3(0, 0, 5.5))
		# Booth counter & striped roof
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(8.5, 1.0, 0.8)
		cs.shape = bs
		cs.position = Vector3(0, 0.5, 2.2)
		sb.add_child(cs)
		add_child(sb)
		if DisplayServer.get_name() != "headless":
			var counter := MeshInstance3D.new()
			var cm := BoxMesh.new()
			cm.size = Vector3(8.6, 1.0, 0.85)
			counter.mesh = cm
			counter.position = Vector3(0, 0.5, 2.2)
			counter.material_override = Lib.surface("old wood planks", null, 1.5)
			add_child(counter)
			for sx in [-4.0, 4.0]:
				var post := MeshInstance3D.new()
				var pm := CylinderMesh.new()
				pm.top_radius = 0.12
				pm.bottom_radius = 0.14
				pm.height = 3.8
				post.mesh = pm
				post.position = Vector3(sx, 1.9, 2.2)
				post.material_override = Here._make_box_mat(Color("#7a4a24"), 0.8)
				add_child(post)
			for si in 6:
				var strip := MeshInstance3D.new()
				var sm := BoxMesh.new()
				sm.size = Vector3(1.54, 0.22, 3.7)
				strip.mesh = sm
				strip.position = Vector3(-3.85 + si * 1.54, 3.88, 0.8)
				strip.rotation.x = 0.12
				strip.material_override = Lib.surface("fabric #c83830" if si % 2 == 0 else "fabric #f5ead6", null, 2.0)
				add_child(strip)
			var back := MeshInstance3D.new()
			var bkm := BoxMesh.new()
			bkm.size = Vector3(9.0, 3.6, 0.35)
			back.mesh = bkm
			back.position = Vector3(0, 1.8, -1.6)
			back.material_override = Lib.surface("old wood planks *#3c4e72", null, 2.0)
			add_child(back)
		for i in needed:
			var t := _TargetDisc.new()
			t.setup(self, i, needed, func(_disc): _on_target_hit())
			targets.append(t)
		return self

	func stand_pos() -> Vector3:
		return _stand_spot

	func next_target() -> Node3D:
		for t in targets:
			if is_instance_valid(t) and not t.hit:
				return t
		return self

	func _physics_process(d: float) -> void:
		if done or not is_visible_in_tree():
			return
		_t += d
		for i in targets.size():
			var t = targets[i]
			if not t.hit:
				var speed := 1.15 + 0.22 * (i % 3) + 0.5 * Yard.hard
				var x := sin(_t * speed + i * 1.45) * 3.4
				var y := 1.55 + (i % 2) * 0.95 + sin(_t * 2.1 + i) * 0.18
				t.position = Vector3(x, y, -0.55 - (i % 2) * 0.35)

	func _on_target_hit() -> void:
		if done:
			return
		hits_done += 1
		Yard.did("moving target")
		if hits_done >= needed:
			done = true
			won.emit()
			if _on_win.is_valid():
				_on_win.call()


class _TargetDisc extends StaticBody3D:
	var hit := false
	var _cb := Callable()

	func setup(parent: Node, idx: int, _total: int, cb: Callable) -> void:
		_cb = cb
		collision_layer = 8
		collision_mask = 0
		position = Vector3(-3.0 + idx * 1.5, 1.6, -0.6)
		parent.add_child(self)
		add_to_group("target_disc")
		add_to_group("fighter")
		set_meta("side", "foe")
		var cs := CollisionShape3D.new()
		var sph := SphereShape3D.new()
		sph.radius = 0.62
		cs.shape = sph
		add_child(cs)
		if DisplayServer.get_name() != "headless":
			var outer := MeshInstance3D.new()
			var cm := CylinderMesh.new()
			cm.top_radius = 0.55
			cm.bottom_radius = 0.55
			cm.height = 0.12
			outer.mesh = cm
			outer.rotation.x = PI * 0.5
			outer.material_override = Here._make_box_mat(Color("#e63832"), 0.5, 0.25)
			add_child(outer)
			var mid := MeshInstance3D.new()
			var mm := CylinderMesh.new()
			mm.top_radius = 0.35
			mm.bottom_radius = 0.35
			mm.height = 0.14
			mid.mesh = mm
			mid.rotation.x = PI * 0.5
			mid.material_override = Here._make_box_mat(Color("#fff8ec"), 0.4)
			add_child(mid)
			var bull := MeshInstance3D.new()
			var bm := CylinderMesh.new()
			bm.top_radius = 0.16
			bm.bottom_radius = 0.16
			bm.height = 0.16
			bull.mesh = bm
			bull.rotation.x = PI * 0.5
			bull.material_override = Here._make_box_mat(Color("#ffd830"), 0.3, 0.5)
			add_child(bull)
		Yard.thing(self, "target", {"good": true, "size": Vector3(1.1, 1.1, 0.3)})

	func take_hit(_share: float, _from, _why := "", _push := 0.0) -> bool:
		if hit:
			return false
		hit = true
		visible = false
		collision_layer = 0
		if DisplayServer.get_name() != "headless":
			Look.burst("confetti", global_position, {"size": 1.1})
			Look.burst("sparks", global_position, {"size": 0.9, "color": Color("#ffd859")})
		Yard.forget(self)
		if _cb.is_valid():
			_cb.call(self)
		return true


class RoofThief extends CharacterBody3D:
	signal caught(thief)
	var waypoints := []
	var wp_idx := 0
	var hp := 2
	var done := false
	var hurt_cd := 0.0
	var _vis: Node3D
	var _bell_pack: Node3D
	var _on_catch := Callable()
	var _zone_active_fn := Callable()

	func setup(parent: Node, route: Array, on_catch: Callable, active_fn := Callable()) -> CharacterBody3D:
		waypoints = route
		_on_catch = on_catch
		_zone_active_fn = active_fn
		hp = 1 if Yard.hard < 0.35 else 2
		collision_layer = 4
		collision_mask = 1
		position = route[0]
		parent.add_child(self)
		add_to_group("fighter")
		set_meta("side", "foe")
		var cs := CollisionShape3D.new()
		var cap := CapsuleShape3D.new()
		cap.radius = 0.38
		cap.height = 1.5
		cs.shape = cap
		cs.position.y = 0.75
		add_child(cs)
		if DisplayServer.get_name() != "headless":
			_vis = Lib.make("adventurers_2.0/rogue_hooded", 1.55)
			add_child(_vis)
			_bell_pack = Lib.make("bell/bell_528a4d85", 0.5)
			_bell_pack.position = Vector3(0, 1.05, 0.35)
			add_child(_bell_pack)
			Look.ring(self, Color("#ff6848"), 0.8)
		Yard.thing(self, "rooftop thief", {"hurts": false, "good": true, "size": Vector3(0.8, 1.6, 0.8)})
		return self

	func _physics_process(d: float) -> void:
		if done or waypoints.is_empty():
			return
		if _zone_active_fn.is_valid() and not _zone_active_fn.call():
			return
		if not is_visible_in_tree():
			return
		hurt_cd = maxf(0.0, hurt_cd - d)
		var me_pos := Yard.me.global_position if is_instance_valid(Yard.me) else Vector3(999, 0, 999)
		var dist_me := global_position.distance_to(me_pos)
		# Catch by close tag / dash / dive-slide
		if dist_me < 1.35 and hurt_cd <= 0.0:
			take_hit(0.5, Yard.me, "caught", 4.0)
			if done:
				return
		var tgt: Vector3 = waypoints[wp_idx]
		var to := tgt - global_position
		var flat := Vector3(to.x, 0, to.z)
		if flat.length() < 1.1:
			wp_idx = (wp_idx + 1) % waypoints.size()
			tgt = waypoints[wp_idx]
			to = tgt - global_position
			flat = Vector3(to.x, 0, to.z)
		# Rubber-banding: sprints when chased closely, jogs/taunts when far ahead so fair and catchable!
		var base_spd := 4.4 + 1.3 * Yard.hard
		var spd := base_spd if dist_me < 10.0 else (2.6 if dist_me < 18.0 else 0.9)
		if hurt_cd > 0.2:
			spd = 1.8
		var dir := flat.normalized() if flat.length() > 0.05 else Vector3.FORWARD
		velocity.x = dir.x * spd
		velocity.z = dir.z * spd
		if to.y > 0.55 and is_on_floor():
			velocity.y = 8.2
		else:
			velocity.y = maxf(velocity.y - 24.0 * d, -18.0)
		move_and_slide()
		if flat.length() > 0.1:
			rotation.y = rotate_toward(rotation.y, atan2(-dir.x, -dir.z), 10.0 * d)
		if _vis:
			Lib.play(_vis, "run" if spd > 2.2 else "idle", 0.15, maxf(0.8, spd / 3.4))

	func take_hit(_share: float, _from, _why := "", _push := 4.0) -> bool:
		if done or hurt_cd > 0.0:
			return false
		hurt_cd = 0.65
		hp -= 1
		Yard.did("race")
		Yard.did("steal")
		if DisplayServer.get_name() != "headless":
			Look.burst("stars", global_position + Vector3.UP * 1.0, {"size": 1.1})
			Marks.say(self, "HEY!" if hp > 0 else "GOT ME!", 1.9)
		if hp <= 0:
			done = true
			visible = false
			collision_layer = 0
			Yard.did("down a foe")
			Yard.forget(self)
			caught.emit(self)
			if _on_catch.is_valid():
				_on_catch.call(global_position)
		return true


class CarryItem extends RigidBody3D:
	var item_kind := "oil"
	var state_name := "raw"
	var home_pos := Vector3.ZERO
	var consumed := false
	var held_now := false
	var _vis: Node3D
	var _ring: Node3D

	func setup(parent: Node, at: Vector3, kind_: String, model_id: String, tall := 0.55, ring_col := Color("#ffb838")) -> RigidBody3D:
		item_kind = kind_
		home_pos = at + Vector3(0, tall * 0.55, 0)
		mass = 5.0
		linear_damp = 0.5
		angular_damp = 0.6
		collision_layer = 8
		collision_mask = 1 | 2 | 4 | 8
		position = home_pos
		parent.add_child(self)
		var col := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(tall * 0.7, tall * 0.9, tall * 0.7)
		col.shape = box
		add_child(col)
		if DisplayServer.get_name() != "headless":
			_vis = Lib.make(model_id, tall)
			_vis.position.y = -tall * 0.45
			add_child(_vis)
			_ring = Look.ring(self, ring_col, 0.55)
		add_to_group("carry")
		set_meta("item_kind", item_kind)
		Yard.thing(self, item_kind, {"good": true, "use": true, "size": Vector3(0.6, 0.6, 0.6)})
		return self

	func picked(_by) -> void:
		held_now = true
		Yard.did("take")
		if _ring:
			_ring.visible = false

	func dropped(_by) -> void:
		held_now = false
		if _ring and not consumed:
			_ring.visible = true

	func mark_cooked() -> void:
		state_name = "cooked"
		set_meta("cooked", true)
		if _ring:
			_ring.visible = true


class DrawerCabinet extends Node3D:
	signal opened()
	var done := false
	var reach := 2.3
	var label_name := "Oil Cabinet"
	var spawned_item: Node3D
	var _door: Node3D
	var _ring: Node3D
	var _on_open := Callable()

	func setup(parent: Node, at: Vector3, yaw: float, title_: String, item_to_reveal: Node3D, on_open := Callable()) -> Node3D:
		label_name = title_
		spawned_item = item_to_reveal
		_on_open = on_open
		position = at
		rotation.y = yaw
		parent.add_child(self)
		add_to_group("use")
		if is_instance_valid(spawned_item):
			spawned_item.visible = false
			if spawned_item is RigidBody3D:
				spawned_item.freeze = true
				spawned_item.collision_layer = 0
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(1.25, 1.5, 0.85)
		cs.shape = bs
		cs.position.y = 0.75
		sb.add_child(cs)
		add_child(sb)
		if DisplayServer.get_name() != "headless":
			var body := MeshInstance3D.new()
			var bm := BoxMesh.new()
			bm.size = Vector3(1.25, 1.5, 0.85)
			body.mesh = bm
			body.position.y = 0.75
			body.material_override = Lib.surface("old wood planks", null, 1.5)
			add_child(body)
			_door = Node3D.new()
			_door.position = Vector3(-0.58, 0.75, -0.44)
			add_child(_door)
			var panel := MeshInstance3D.new()
			var pm := BoxMesh.new()
			pm.size = Vector3(1.14, 1.32, 0.08)
			panel.mesh = pm
			panel.position = Vector3(0.57, 0, 0)
			panel.material_override = Here._make_box_mat(Color("#a83c2c"), 0.55)
			_door.add_child(panel)
			var knob := MeshInstance3D.new()
			var km := SphereMesh.new()
			km.radius = 0.07
			knob.mesh = km
			knob.position = Vector3(1.0, 0, -0.08)
			knob.material_override = Here._make_box_mat(Color("#f0c848"), 0.3)
			_door.add_child(knob)
			_ring = Look.ring(self, Color("#ffd859"), 1.0)
		Yard.thing(self, label_name, {"good": true, "use": true, "size": Vector3(1.3, 1.5, 0.9)})
		return self

	func hint() -> String:
		return "Open " + label_name if not done else label_name + " (open)"

	func use(_by = null) -> bool:
		if done:
			return false
		done = true
		Yard.did("open drawer")
		Yard.did("open")
		if _door:
			_door.rotation.y = -1.7
		if _ring:
			_ring.visible = false
		if is_instance_valid(spawned_item):
			spawned_item.visible = true
			spawned_item.global_position = to_global(Vector3(0, 0.45, -1.05))
			if spawned_item is RigidBody3D:
				spawned_item.freeze = false
				spawned_item.collision_layer = 8
				spawned_item.sleeping = false
		if DisplayServer.get_name() != "headless":
			Look.burst("shine", to_global(Vector3(0, 0.9, -0.8)), {"size": 1.1, "color": Color("#ffd859")})
		opened.emit()
		if _on_open.is_valid():
			_on_open.call()
		return true


class LanternBasin extends Node3D:
	signal oil_poured()
	signal beacon_lit()
	var has_oil := false
	var lit := false
	var reach := 2.6
	var _oil_mesh: MeshInstance3D
	var _flame_mesh: MeshInstance3D
	var _wheel: Node3D
	var _ring: Node3D
	var _on_pour := Callable()
	var _on_lit := Callable()

	func setup(parent: Node, at: Vector3, on_pour: Callable, on_lit: Callable) -> Node3D:
		_on_pour = on_pour
		_on_lit = on_lit
		position = at
		parent.add_child(self)
		add_to_group("use")
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var cyl := CylinderShape3D.new()
		cyl.radius = 0.85
		cyl.height = 1.1
		cs.shape = cyl
		cs.position.y = 0.55
		sb.add_child(cs)
		add_child(sb)
		if DisplayServer.get_name() != "headless":
			var bowl := MeshInstance3D.new()
			var bm := CylinderMesh.new()
			bm.top_radius = 0.88
			bm.bottom_radius = 0.55
			bm.height = 1.05
			bowl.mesh = bm
			bowl.position.y = 0.52
			bowl.material_override = Here._make_box_mat(Color("#b6862e"), 0.35)
			add_child(bowl)
			_oil_mesh = MeshInstance3D.new()
			var om := CylinderMesh.new()
			om.top_radius = 0.72
			om.bottom_radius = 0.72
			om.height = 0.08
			_oil_mesh.mesh = om
			_oil_mesh.position.y = 1.06
			_oil_mesh.material_override = Here._make_box_mat(Color("#f0a420"), 0.2, 0.5)
			_oil_mesh.visible = false
			add_child(_oil_mesh)
			_flame_mesh = MeshInstance3D.new()
			var fm := SphereMesh.new()
			fm.radius = 0.65
			fm.height = 1.4
			_flame_mesh.mesh = fm
			_flame_mesh.position.y = 1.75
			_flame_mesh.material_override = Here._make_box_mat(Color("#fff090"), 0.1, 4.0)
			_flame_mesh.visible = false
			add_child(_flame_mesh)
			_wheel = Node3D.new()
			_wheel.position = Vector3(0, 0.8, 0.92)
			add_child(_wheel)
			var w := MeshInstance3D.new()
			var tm := TorusMesh.new()
			tm.inner_radius = 0.2
			tm.outer_radius = 0.3
			w.mesh = tm
			w.rotation.x = PI * 0.5
			w.material_override = Here._make_box_mat(Color("#e8c24e"), 0.25)
			_wheel.add_child(w)
			_ring = Look.ring(self, Color("#ffd859"), 1.35)
		Yard.thing(self, "lighthouse lantern", {"good": true, "use": true, "size": Vector3(1.8, 1.8, 1.8)})
		return self

	func hint() -> String:
		if lit:
			return "Great Beacon Blazing!"
		if has_oil:
			return "Turn brass wick wheel to ignite!"
		return "Pour Amber Lamp Oil here"

	func take(_by, thing: Node3D) -> bool:
		if has_oil or thing == null or thing.get_meta("item_kind", "") != "lamp oil":
			return false
		_pour(thing)
		return true

	func use(_by = null) -> bool:
		if lit:
			return false
		if not has_oil:
			# Also allow pouring if oil flask lies right beside the basin
			for n in get_tree().get_nodes_in_group("carry"):
				if n is Node3D and n.get_meta("item_kind", "") == "lamp oil" and n.global_position.distance_to(global_position) < 2.5:
					_pour(n)
					return true
			return false
		lit = true
		if _flame_mesh:
			_flame_mesh.visible = true
		if _ring:
			_ring.visible = false
		Yard.did("turn knob")
		Yard.did("light")
		if DisplayServer.get_name() != "headless":
			Look.burst("explosion", global_position + Vector3.UP * 1.6, {"size": 1.4, "color": Color("#ffe27a")})
			Look.light_up(global_position + Vector3.UP * 2.0, Color("#fff0a8"), 8.0, 0.7)
		beacon_lit.emit()
		if _on_lit.is_valid():
			_on_lit.call()
		return true

	func _pour(oil: Node3D) -> void:
		has_oil = true
		if oil is CarryItem:
			oil.consumed = true
		oil.visible = false
		if oil is RigidBody3D:
			oil.freeze = true
			oil.collision_layer = 0
		if _oil_mesh:
			_oil_mesh.visible = true
		Yard.did("pour")
		Yard.did("come back with it")
		Yard.did("prepare")
		if DisplayServer.get_name() != "headless":
			Look.burst("splash", global_position + Vector3.UP * 1.1, {"size": 1.2, "color": Color("#ffba38")})
		oil_poured.emit()
		if _on_pour.is_valid():
			_on_pour.call()

	func _process(d: float) -> void:
		if lit and _wheel:
			_wheel.rotation.z += d * 4.0

	func _physics_process(_d: float) -> void:
		pass


class VolcanoHearth extends Node3D:
	var cooking := false
	var ready_pot: Node3D
	var timer := 0.0
	var cook_time := 2.6
	var done := false
	var reach := 2.4
	var _pot_vis: Node3D
	var _ring: Node3D
	var _on_cooked := Callable()

	func setup(parent: Node, at: Vector3, on_cooked := Callable()) -> Node3D:
		_on_cooked = on_cooked
		position = at
		parent.add_child(self)
		add_to_group("use")
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(1.5, 0.95, 1.3)
		cs.shape = bs
		cs.position.y = 0.48
		sb.add_child(cs)
		add_child(sb)
		if DisplayServer.get_name() != "headless":
			var stone := MeshInstance3D.new()
			var bm := BoxMesh.new()
			bm.size = Vector3(1.5, 0.92, 1.3)
			stone.mesh = bm
			stone.position.y = 0.46
			stone.material_override = Lib.surface("castle wall", null, 1.5)
			add_child(stone)
			var coals := MeshInstance3D.new()
			var cm := CylinderMesh.new()
			cm.top_radius = 0.52
			cm.bottom_radius = 0.52
			cm.height = 0.1
			coals.mesh = cm
			coals.position.y = 0.94
			coals.material_override = Here._make_box_mat(Color("#ff5418"), 0.3, 2.8)
			add_child(coals)
			_ring = Look.ring(self, Color("#ff7030"), 1.15)
		Yard.thing(self, "volcano hearth", {"use": true, "good": true, "size": Vector3(1.5, 1.1, 1.3)})
		return self

	func hint() -> String:
		if ready_pot and ready_pot.state_name == "cooked":
			return "Pick up roasted spice pot!"
		if cooking:
			return "Roasting... %.1fs" % maxf(0.0, cook_time - timer)
		return "Place raw spice pot to roast"

	func take(_by, thing: Node3D) -> bool:
		if cooking or done or thing == null or thing.get_meta("item_kind", "") != "spice pot":
			return false
		if thing.get_meta("cooked", false):
			return false
		cooking = true
		timer = 0.0
		ready_pot = thing
		thing.held_now = false
		if thing is RigidBody3D:
			thing.freeze = true
			thing.collision_layer = 0
		thing.global_position = global_position + Vector3(0, 1.28, 0)
		Yard.did("cook")
		Yard.did("stir")
		return true

	func use(_by = null) -> bool:
		return false

	func _physics_process(d: float) -> void:
		if not cooking or not is_visible_in_tree():
			return
		timer += d
		if timer >= cook_time:
			cooking = false
			if is_instance_valid(ready_pot):
				ready_pot.mark_cooked()
				ready_pot.global_position = global_position + Vector3(0, 0.55, 1.15)
				if ready_pot is RigidBody3D:
					ready_pot.freeze = false
					ready_pot.collision_layer = 8
				if DisplayServer.get_name() != "headless":
					Look.burst("shine", ready_pot.global_position + Vector3.UP * 0.4, {"size": 1.2, "color": Color("#ffb838")})
				if _on_cooked.is_valid():
					_on_cooked.call()


class ServeTable extends Node3D:
	signal served()
	var want_kind := "spice pot"
	var need_cooked := true
	var done := false
	var reach := 2.4
	var _ring: Node3D
	var _on_served := Callable()

	func setup(parent: Node, at: Vector3, kind_: String, cooked_req: bool, on_served: Callable) -> Node3D:
		want_kind = kind_
		need_cooked = cooked_req
		_on_served = on_served
		position = at
		parent.add_child(self)
		add_to_group("use")
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(1.4, 0.85, 1.4)
		cs.shape = bs
		cs.position.y = 0.42
		sb.add_child(cs)
		add_child(sb)
		if DisplayServer.get_name() != "headless":
			var top := MeshInstance3D.new()
			var tm := CylinderMesh.new()
			tm.top_radius = 0.72
			tm.bottom_radius = 0.68
			tm.height = 0.14
			top.mesh = tm
			top.position.y = 0.82
			top.material_override = Here._make_box_mat(Color("#f4ece0"), 0.5)
			add_child(top)
			var leg := MeshInstance3D.new()
			var lm := CylinderMesh.new()
			lm.top_radius = 0.18
			lm.bottom_radius = 0.35
			lm.height = 0.78
			leg.mesh = lm
			leg.position.y = 0.39
			leg.material_override = Lib.surface("old wood planks", null, 1.5)
			add_child(leg)
			_ring = Look.ring(self, Color("#ffd859"), 1.15)
		Yard.thing(self, "serving table", {"good": true, "use": true, "size": Vector3(1.5, 1.0, 1.5)})
		return self

	func hint() -> String:
		if done:
			return "Served!"
		return "Serve roasted spice dish" if need_cooked else "Thaw frozen bell with ember"

	func take(_by, thing: Node3D) -> bool:
		if done or thing == null or thing.get_meta("item_kind", "") != want_kind:
			return false
		if need_cooked and not thing.get_meta("cooked", false):
			return false
		_finish(thing)
		return true

	func _physics_process(_d: float) -> void:
		if done or Engine.get_physics_frames() % 5 != 0:
			return
		for n in get_tree().get_nodes_in_group("carry"):
			if n is CarryItem and not n.held_now and not n.consumed and n.item_kind == want_kind:
				if (not need_cooked or n.get_meta("cooked", false)) and n.global_position.distance_to(global_position) < 1.6:
					_finish(n)
					return

	func _finish(thing: Node3D) -> void:
		done = true
		if thing is CarryItem:
			thing.consumed = true
			thing.held_now = false
		if thing is RigidBody3D:
			thing.freeze = true
			thing.collision_layer = 0
		thing.global_position = global_position + Vector3(0, 1.08, 0)
		if _ring:
			_ring.visible = false
		Yard.did("serve" if need_cooked else "light")
		Yard.did("put down")
		if DisplayServer.get_name() != "headless":
			Look.burst("shine", global_position + Vector3.UP * 1.1, {"size": 1.5, "color": Color("#ffd859")})
		served.emit()
		if _on_served.is_valid():
			_on_served.call()


class GatewayPortal extends Node3D:
	signal entered(portal)
	var dest_zone := ""
	var title_text := ""
	var reach := 2.4
	var touch_radius := 1.75
	var cooldown := 0.0
	var _on_enter := Callable()

	func setup(parent: Node, at: Vector3, zone_id: String, title_: String, on_enter: Callable, rad := 1.85, color := Color("#46c8e8")) -> Node3D:
		dest_zone = zone_id
		title_text = title_
		_on_enter = on_enter
		touch_radius = rad
		position = at
		parent.add_child(self)
		add_to_group("use")
		if DisplayServer.get_name() != "headless":
			Look.ring(self, color, rad * 0.78)
			var lbl := Label3D.new()
			lbl.text = title_
			lbl.position = Vector3(0, 2.35, 0)
			lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
			lbl.pixel_size = 0.0044
			lbl.font_size = 24
			lbl.modulate = Color("#fff6d8")
			lbl.outline_modulate = Color("#182438")
			lbl.outline_size = 8
			lbl.visibility_range_begin = 3.6
			lbl.visibility_range_end = 20.0
			lbl.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_SELF
			add_child(lbl)
		Yard.thing(self, "way to " + title_, {"good": true, "use": true, "size": Vector3(2.0, 2.6, 2.0)})
		return self

	func hint() -> String:
		return "Travel to " + title_text

	func use(_by = null) -> bool:
		if cooldown > 0.0:
			return false
		_go()
		return true

	func _physics_process(d: float) -> void:
		if cooldown > 0.0:
			cooldown -= d
			return
		if Engine.get_physics_frames() % 3 != 0 or not is_instance_valid(Yard.me):
			return
		var diff := Yard.me.global_position - global_position
		if Vector2(diff.x, diff.z).length() < touch_radius and absf(diff.y) < 1.8:
			_go()

	func _go() -> void:
		cooldown = 2.0
		Yard.did("portal")
		entered.emit(self)
		if _on_enter.is_valid():
			_on_enter.call(self)


class DroppedParasol extends RigidBody3D:
	signal recovered()
	var picked_back := false
	var _on_recover := Callable()

	func setup(parent: Node, at: Vector3, model_id: String, impulse: Vector3, on_recover: Callable) -> RigidBody3D:
		_on_recover = on_recover
		mass = 2.2
		linear_damp = 0.5
		angular_damp = 0.6
		collision_layer = 8
		collision_mask = 1
		position = at
		parent.add_child(self)
		var cs := CollisionShape3D.new()
		var sp := SphereShape3D.new()
		sp.radius = 0.42
		cs.shape = sp
		add_child(cs)
		if DisplayServer.get_name() != "headless":
			var m := Lib.make(model_id, 1.15)
			m.position.y = -0.35
			add_child(m)
			Look.ring(self, Color("#ffe060"), 0.75)
		apply_central_impulse(impulse)
		Yard.thing(self, "lost parasol", {"good": true, "use": true, "size": Vector3(0.9, 1.0, 0.9)})
		return self

	func _physics_process(_d: float) -> void:
		if picked_back or not is_instance_valid(Yard.me) or not is_visible_in_tree():
			return
		if Yard.me.global_position.distance_to(global_position) < 1.45:
			picked_back = true
			Yard.forget(self)
			if _on_recover.is_valid():
				_on_recover.call()
			recovered.emit()
			queue_free()


class TownFolk extends Node3D:
	var speaker_name := "Harbour Keeper"
	var lines := []
	var reach := 2.4
	var night_only := false
	var day_only := false
	var _vis: Node3D
	var _on_talk := Callable()

	func setup(parent: Node, at: Vector3, yaw: float, model_id: String, name_: String, speech: Array, on_talk := Callable()) -> Node3D:
		speaker_name = name_
		lines = speech
		_on_talk = on_talk
		position = at
		rotation.y = yaw
		parent.add_child(self)
		add_to_group("use")
		add_to_group("mild")
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var cap := CapsuleShape3D.new()
		cap.radius = 0.35
		cap.height = 1.65
		cs.shape = cap
		cs.position.y = 0.82
		sb.add_child(cs)
		add_child(sb)
		if DisplayServer.get_name() != "headless":
			_vis = Lib.make(model_id, 1.65)
			add_child(_vis)
			Lib.play(_vis, "idle")
		Yard.thing(self, speaker_name, {"good": true, "use": true, "size": Vector3(0.7, 1.7, 0.7)})
		return self

	func hint() -> String:
		return "Talk to " + speaker_name

	func use(_by = null) -> bool:
		Yard.did("talk")
		if _vis:
			Lib.play(_vis, "wave")
		if _on_talk.is_valid():
			_on_talk.call(self)
		return true

	func _physics_process(_d: float) -> void:
		pass


class SundialBell extends Node3D:
	var reach := 2.3
	var _on_chime := Callable()

	func setup(parent: Node, at: Vector3, on_chime: Callable) -> Node3D:
		_on_chime = on_chime
		position = at
		parent.add_child(self)
		add_to_group("use")
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var cyl := CylinderShape3D.new()
		cyl.radius = 0.6
		cyl.height = 1.25
		cs.shape = cyl
		cs.position.y = 0.62
		sb.add_child(cs)
		add_child(sb)
		if DisplayServer.get_name() != "headless":
			var plinth := MeshInstance3D.new()
			var pm := CylinderMesh.new()
			pm.top_radius = 0.58
			pm.bottom_radius = 0.72
			pm.height = 1.1
			plinth.mesh = pm
			plinth.position.y = 0.55
			plinth.material_override = Lib.surface("sandstone blocks wall", null, 1.5)
			add_child(plinth)
			var bell := Lib.make("bell/bell_528a4d85", 0.52)
			bell.position.y = 1.15
			add_child(bell)
			Look.ring(self, Color("#ffd870"), 0.95)
		Yard.thing(self, "sundial bell", {"good": true, "use": true, "size": Vector3(1.2, 1.7, 1.2)})
		return self

	func hint() -> String:
		return "Chime Sundial Bell (shift sun hour)"

	func use(_by = null) -> bool:
		if _on_chime.is_valid():
			_on_chime.call()
		if DisplayServer.get_name() != "headless":
			Look.burst("shine", global_position + Vector3.UP * 1.4, {"size": 1.3, "color": Color("#ffe27a")})
		return true

	func take_hit(_share: float, _from, _why := "", _push := 0.0) -> bool:
		return use()
