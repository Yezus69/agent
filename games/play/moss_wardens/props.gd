extends RefCounted
## Custom interactive and physical 3D props for Moss Wardens (100% deterministic — uses Marks.burst, never CPUParticles3D):
## - LooseBody (real Jolt RigidBody3D boulders & kegs with anti-wedge safety)
## - PressurePlate (mossy rune stone triggered by a LooseBody)
## - BounceCap (elastic forest toadstool mushroom launcher)
## - GlowRing (floating golden spore-ring for glide courses and hare race gates)
## - LightSeed (glowing woodland collectible seed)
## - WispOrb (timed woodland wisp for the Lichen Ruins Sun-Dial)
## - WaterWheel (rotating rustic timber mill wheel)
## - MotherOak (grand ancient mossy oak arch with leafy crown, seed runes and rising Root-Bridge)
## - CloakShrine (Fern-Wing Cloak pedestal unlocking gliding)
## - HeartSeed (final summit prize after cleansing Brambleback)
## - HearthFire (zero-desync stone campfire ring & checkpoint)
## - BrewCauldron (zero-desync iron cauldron with unified monotonic want_brew)
## - BreakProp (zero-desync breakable barrel/pot dropping coins & hearts)

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Items := preload("res://kit/items.gd")


# ---- real RigidBody3D loose physics objects (boulders, kegs, crates) ---------------------------------------------------------
class LooseBody extends RigidBody3D:
	var kind_name := "moss boulder"
	var home_pos := Vector3.ZERO
	var moved_did := false
	var toppled_did := false
	var size_v := Vector3(0.95, 0.95, 0.95)
	var for_plate: Node3D
	var locked_on := false
	var _ticks := 0

	func setup(kind_: String, at: Vector3, mass_kg := 20.0, shape_kind := "box", dim := 0.95, model_id := "", plate: Node3D = null) -> void:
		kind_name = kind_
		home_pos = at
		for_plate = plate
		mass = mass_kg
		collision_layer = 1 | 8
		collision_mask = 1 | 2 | 4 | 8
		linear_damp = 2.4 if shape_kind == "box" else 0.9
		angular_damp = 4.0 if shape_kind == "box" else 1.2
		can_sleep = true
		if shape_kind == "box":
			lock_rotation = true
		add_to_group("weight")
		set_meta("kilos", mass_kg)
		var pm := PhysicsMaterial.new()
		pm.friction = 0.22 if shape_kind == "box" else 0.28
		pm.bounce = 0.04 if shape_kind == "box" else 0.16
		physics_material_override = pm
		var cs := CollisionShape3D.new()
		if shape_kind == "sphere":
			var sp := SphereShape3D.new()
			sp.radius = dim * 0.5
			cs.shape = sp
			cs.position.y = dim * 0.5
			size_v = Vector3(dim, dim, dim)
		elif shape_kind == "cyl":
			var cy := CylinderShape3D.new()
			cy.radius = dim * 0.42
			cy.height = dim
			cs.shape = cy
			cs.position.y = dim * 0.5
			size_v = Vector3(dim * 0.85, dim, dim * 0.85)
		else:
			var bx := BoxShape3D.new()
			bx.size = Vector3(dim, dim, dim)
			cs.shape = bx
			cs.position.y = dim * 0.5
			size_v = Vector3(dim, dim, dim)
		add_child(cs)
		if not Lib.dark:
			var vis: Node3D = null
			if model_id != "":
				vis = Lib.make(model_id, dim)
			if vis == null:
				var m := Make.new()
				m.color = Color("6b7c5b")
				m.box("stone", Vector3(0, dim * 0.48, 0), Vector3(dim * 0.94, dim * 0.92, dim * 0.94), dim * 0.12)
				m.color = Color("4b8236")
				m.box("stone", Vector3(0, dim * 0.9, 0), Vector3(dim * 0.8, dim * 0.16, dim * 0.8), dim * 0.05)
				m.color = Color("d4ff78")
				m.ring("glow", Vector3(0, dim * 0.99, 0), dim * 0.24, 0.03, 12)
				vis = m.node()
			add_child(vis)
		position = at
		Yard.thing(self, kind_name, {"use": plate != null, "size": size_v})

	func pushed(_by: Node, way: Vector3, speed: float) -> void:
		if locked_on:
			return
		var f := Vector3(way.x, 0.0, way.z)
		if f.length_squared() < 0.001:
			return
		sleeping = false
		var target_v := f.normalized() * clampf(speed * 0.88, 2.4, 4.2)
		linear_velocity.x = lerpf(linear_velocity.x, target_v.x, 0.55)
		linear_velocity.z = lerpf(linear_velocity.z, target_v.z, 0.55)
		if not moved_did:
			moved_did = true
			Yard.did("push")

	func take_hit(_share := 0.0, from = null, _why := "", push := 5.0) -> bool:
		if locked_on:
			return false
		sleeping = false
		var dir := Vector3.FORWARD
		if from is Node3D and is_instance_valid(from):
			dir = global_position - from.global_position
		elif from is Vector3:
			dir = global_position - from
		dir.y = 0.0
		if dir.length_squared() < 0.001:
			dir = Vector3(1, 0, 0)
		apply_central_impulse(dir.normalized() * mass * clampf(push * 0.72, 2.5, 6.0) + Vector3(0, mass * 1.2, 0))
		if not moved_did:
			moved_did = true
			Yard.did("push")
		return true

	func _physics_process(_d: float) -> void:
		_ticks += 1
		if locked_on or _ticks % 3 != 0:
			return
		if not moved_did and global_position.distance_to(home_pos) > 0.45:
			moved_did = true
			Yard.did("push")
		if not toppled_did and not lock_rotation and global_basis.y.y < 0.65:
			toppled_did = true
			Yard.did("topple")
		if is_instance_valid(Yard.me):
			var off := global_position - Yard.me.global_position
			var flat := Vector3(off.x, 0.0, off.z)
			var rad := size_v.x * 0.5 + 0.58
			if flat.length() < rad and absf(off.y) < 1.25:
				var hv := Vector3(Yard.me.velocity.x, 0.0, Yard.me.velocity.z) if "velocity" in Yard.me else Vector3.ZERO
				if hv.length() > 0.5 and hv.normalized().dot(flat.normalized()) > 0.22:
					pushed(Yard.me, hv.normalized(), hv.length())
		if is_instance_valid(for_plate) and not for_plate.pressed:
			var dp := for_plate.global_position - global_position
			var flat_d := Vector2(dp.x, dp.z).length()
			if flat_d < 1.05 and absf(dp.y) < 1.1:
				global_position = Vector3(for_plate.global_position.x, for_plate.global_position.y + 0.08, for_plate.global_position.z)
				linear_velocity = Vector3.ZERO
				angular_velocity = Vector3.ZERO
				locked_on = true
				freeze = true
				for_plate.trigger_weight(self)
			elif flat_d > 6.2:
				# Anti-wedge reset if pushed past plate into a wall
				global_position = home_pos + Vector3(0, 0.25, 0)
				linear_velocity = Vector3.ZERO
				angular_velocity = Vector3.ZERO
				Marks.burst(get_parent(), home_pos + Vector3(0, 0.6, 0), "dust", 1.0)
		if global_position.y < home_pos.y - 10.0:
			global_position = home_pos + Vector3(0, 0.4, 0)
			linear_velocity = Vector3.ZERO
			angular_velocity = Vector3.ZERO

	func _push_far() -> float:
		if not is_instance_valid(self) or not is_instance_valid(for_plate) or for_plate.pressed:
			return 0.0
		var cur_p := global_position
		var cur_to := for_plate.global_position - cur_p
		cur_to.y = 0.0
		var cur_d := cur_to.length()
		var cur_w := cur_to.normalized() if cur_d > 0.05 else Vector3.FORWARD
		var behind := cur_p - cur_w * (size_v.x * 0.5 + 0.58)
		var a := Yard.me.global_position - behind
		var past := maxf(0.0, Vector3(a.x, 0.0, a.z).dot(cur_w))
		return 3.0 * cur_d + minf(Vector2(a.x, a.z).length() + 0.85 * past, 6.0)

	func want_push() -> Dictionary:
		if not is_instance_valid(for_plate) or for_plate.pressed:
			return {}
		var p := global_position
		var to := for_plate.global_position - p
		to.y = 0.0
		var d_plate := to.length()
		var way := to.normalized() if d_plate > 0.05 else Vector3.FORWARD
		return {
			"what": "push " + kind_name,
			"verb": "push",
			"at": p + way * 0.35,
			"radius": 0.2,
			"far": Callable(self, "_push_far"),
		}


# ---- mossy root pressure plate -----------------------------------------------------------------------------------------------
class PressurePlate extends Node3D:
	signal activated()
	var pressed := false
	var wide := 1.55
	var _ring_mesh: MeshInstance3D
	var _cap_node: Node3D
	var _on_press: Callable

	func setup(at: Vector3, wide_ := 1.55, on_press := Callable()) -> void:
		position = at
		wide = wide_
		_on_press = on_press
		if not Lib.dark:
			var m := Make.new()
			m.color = Color("5a6654")
			m.box("stone", Vector3(0, 0.04, 0), Vector3(wide + 0.35, 0.08, wide + 0.35), 0.04)
			add_child(m.node())
			var m2 := Make.new()
			m2.color = Color("879c73")
			m2.box("stone", Vector3(0, 0.11, 0), Vector3(wide, 0.1, wide), 0.04)
			_cap_node = m2.node()
			add_child(_cap_node)
			var rm := Make.new()
			rm.color = Color("ffb52e")
			rm.ring("glow", Vector3(0, 0.17, 0), wide * 0.44, 0.05, 18)
			_ring_mesh = rm.node()
			add_child(_ring_mesh)
		Yard.thing(self, "root pressure plate", {"use": true, "size": Vector3(wide, 0.25, wide)})

	func trigger_weight(_who: Node) -> void:
		if pressed:
			return
		pressed = true
		if _cap_node:
			_cap_node.position.y = -0.05
		if _ring_mesh:
			var mat := StandardMaterial3D.new()
			mat.albedo_color = Color("52ff7a")
			mat.emission_enabled = true
			mat.emission = Color("52ff7a")
			mat.emission_energy_multiplier = 2.4
			_ring_mesh.material_override = mat
		Marks.burst(get_parent(), global_position + Vector3(0, 0.5, 0), "stars", 1.5, Color("7dff88"))
		Yard.did("weigh down")
		Yard.treat("root gate opened")
		activated.emit()
		if _on_press.is_valid():
			_on_press.call()


# ---- giant elastic forest bounce-cap mushroom --------------------------------------------------------------------------------
class BounceCap extends Node3D:
	var target_pos := Vector3.INF
	var up_vel := 13.5
	var radius := 1.25
	var _cool := 0.0
	var _squash := 0.0
	var _vis: Node3D
	var _ticks := 0

	func setup(at: Vector3, to_pos := Vector3.INF, up_ := 13.5, rad := 1.25, hue := Color("e6523a")) -> void:
		position = at
		target_pos = to_pos
		up_vel = up_
		radius = rad
		var body := StaticBody3D.new()
		body.collision_layer = 1
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = rad * 0.85
		cy.height = 0.72
		cs.shape = cy
		cs.position.y = 0.36
		body.add_child(cs)
		add_child(body)
		if not Lib.dark:
			var m := Make.new()
			m.color = Color("eadbc0")
			m.turned("clay", Vector3.ZERO, [[0, 0], [rad * 0.36, 0], [rad * 0.28, 0.35], [rad * 0.32, 0.62], [0, 0.62]], 10, true)
			m.color = hue
			m.turned("paint", Vector3(0, 0.52, 0), [[rad * 0.95, 0.02], [rad * 1.05, 0.12], [rad * 0.92, 0.28], [rad * 0.55, 0.42], [0.0, 0.46]], 14, true)
			m.color = Color("fff6db")
			for i in 6:
				var a := TAU * i / 6.0
				m.ball("glow", Vector3(cos(a) * rad * 0.58, 0.84, sin(a) * rad * 0.58), rad * 0.13, 0.55, 8)
			m.ball("glow", Vector3(0, 0.96, 0), rad * 0.17, 0.5, 8)
			_vis = m.node()
			add_child(_vis)
		Yard.thing(self, "bounce mushroom", {"good": true, "use": true, "size": Vector3(rad * 2.0, 1.0, rad * 2.0)})

	func _physics_process(d: float) -> void:
		_ticks += 1
		if _cool > 0.0:
			_cool -= d
		if _squash > 0.0:
			_squash = maxf(0.0, _squash - d * 3.5)
			if _vis:
				var k := sin(_squash * PI)
				_vis.scale = Vector3(1.0 + 0.26 * k, 1.0 - 0.3 * k, 1.0 + 0.26 * k)
		if _cool > 0.0 or _ticks % 2 != 0 or not is_instance_valid(Yard.me):
			return
		var off := Yard.me.global_position - global_position
		if Vector2(off.x, off.z).length() < radius + 0.28 and off.y > 0.22 and off.y < 1.38:
			_cool = 0.55
			_squash = 1.0
			var v := Vector3(0.0, up_vel, 0.0)
			if target_pos != Vector3.INF:
				var span := target_pos - Yard.me.global_position
				var g: float = Yard.me.s.gravity if "s" in Yard.me else 24.0
				var apex := maxf(0.0, span.y) + 2.4
				var vy := sqrt(2.0 * g * apex)
				var t_up := vy / g
				var t_dn := sqrt(2.0 * maxf(0.2, apex - span.y) / g)
				var total := maxf(0.4, t_up + t_dn)
				v = Vector3(span.x / total, vy, span.z / total)
			if Yard.me.has_method("launch"):
				Yard.me.launch(v)
			elif "velocity" in Yard.me:
				Yard.me.velocity = v
			Yard.did("bounce")
			Marks.burst(get_parent(), global_position + Vector3(0, 0.95, 0), "stars", 1.2, Color("ffe678"))


# ---- floating golden spore-ring (glide rings and hare race gates) ------------------------------------------------------------
class GlowRing extends Node3D:
	signal passed(ring)
	var done := false
	var active := true
	var radius := 2.0
	var _vis: Node3D
	var _t := 0.0
	var _ticks := 0

	func setup(at: Vector3, yaw := 0.0, rad := 2.0, col := Color("ffcf48"), active_now := true) -> void:
		position = at
		rotation.y = yaw
		radius = rad
		active = active_now
		visible = active_now
		if not Lib.dark:
			var m := Make.new()
			m.color = col
			m.base = Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3.ZERO)
			m.ring("glow", Vector3.ZERO, rad, 0.12, 18)
			_vis = m.node()
			add_child(_vis)

	func set_active(on: bool) -> void:
		active = on
		done = false
		visible = on

	func _process(d: float) -> void:
		if active and not done and _vis:
			_t += d
			_vis.rotation.z = _t * 1.4

	func _physics_process(_d: float) -> void:
		if not active or done:
			return
		_ticks += 1
		if _ticks % 2 != 0 or not is_instance_valid(Yard.me):
			return
		var mid := Yard.me.global_position + Vector3(0, 0.85, 0)
		if mid.distance_to(global_position) < radius + 0.65:
			done = true
			visible = false
			Marks.burst(get_parent(), global_position, "stars", 1.4, Color("ffe86b"))
			passed.emit(self)


# ---- collectible Light-Seed of the Forest ------------------------------------------------------------------------------------
class LightSeed extends Node3D:
	signal collected(seed_node)
	var label_name := "Light-Seed"
	var done := false
	var active := true
	var _vis: Node3D
	var _halo: Node3D
	var _t := 0.0
	var _ticks := 0

	func setup(at: Vector3, title := "Light-Seed", active_now := true) -> void:
		position = at
		label_name = title
		active = active_now
		visible = active_now
		if not Lib.dark:
			var m := Make.new()
			m.color = Color("ffe65e")
			m.turned("glow", Vector3(0, 0.45, 0), [[0, 0], [0.22, 0.14], [0.34, 0.36], [0.26, 0.62], [0.1, 0.82], [0, 0.94]], 10, false)
			m.color = Color("7dff84")
			for i in 4:
				var a := TAU * i / 4.0
				m.box("glow", Transform3D(Basis(Vector3.UP, a) * Basis(Vector3.RIGHT, 0.45), Vector3(cos(a) * 0.25, 0.65, sin(a) * 0.25)), Vector3(0.14, 0.36, 0.04), 0.01)
			_vis = m.node()
			add_child(_vis)
			var hm := Make.new()
			hm.color = Color("b6ff70")
			hm.ring("glow", Vector3(0, 0.85, 0), 0.56, 0.035, 16)
			_halo = hm.node()
			add_child(_halo)
		if active_now:
			Yard.thing(self, label_name, {"good": true, "size": Vector3(0.9, 1.4, 0.9)})

	func reveal() -> void:
		if active or done:
			return
		active = true
		visible = true
		Yard.thing(self, label_name, {"good": true, "size": Vector3(0.9, 1.4, 0.9)})
		Marks.burst(get_parent(), global_position + Vector3(0, 0.8, 0), "stars", 1.8, Color("ffe666"))

	func _process(d: float) -> void:
		if not active or done:
			return
		_t += d
		if _vis:
			_vis.rotation.y = _t * 1.9
			_vis.position.y = 0.16 * sin(_t * 3.0)
		if _halo:
			_halo.rotation.y = -_t * 1.3
			_halo.rotation.x = 0.35 * sin(_t * 2.1)

	func _physics_process(_d: float) -> void:
		if not active or done:
			return
		_ticks += 1
		if _ticks % 2 != 0 or not is_instance_valid(Yard.me):
			return
		var off := Yard.me.global_position - global_position
		if Vector2(off.x, off.z).length() < 1.3 and absf(off.y) < 1.7:
			done = true
			active = false
			visible = false
			Yard.forget(self)
			Marks.burst(get_parent(), global_position + Vector3(0, 0.9, 0), "stars", 1.9, Color("ffe970"))
			collected.emit(self)

	func want_me() -> Dictionary:
		return {"what": label_name, "verb": "take", "at": self, "radius": 0.85}


# ---- timed Golden Wisp for Lichen Ruins Sun-Dial -----------------------------------------------------------------------------
class WispOrb extends Node3D:
	signal taken(wisp)
	var done := false
	var active := false
	var _vis: Node3D
	var _t := 0.0
	var _ticks := 0

	func setup(at: Vector3) -> void:
		position = at
		visible = false
		if not Lib.dark:
			var m := Make.new()
			m.color = Color("5ef5ff")
			m.ball("glow", Vector3(0, 0.8, 0), 0.24, 1.0, 10)
			m.color = Color("fff08a")
			m.ring("glow", Vector3(0, 0.8, 0), 0.4, 0.03, 12)
			_vis = m.node()
			add_child(_vis)

	func activate() -> void:
		done = false
		active = true
		visible = true

	func deactivate() -> void:
		active = false
		visible = false

	func _process(d: float) -> void:
		if active and not done and _vis:
			_t += d
			_vis.rotation.y = _t * 3.2
			_vis.position.y = 0.14 * sin(_t * 4.5 + position.x)

	func _physics_process(_d: float) -> void:
		if not active or done:
			return
		_ticks += 1
		if _ticks % 2 != 0 or not is_instance_valid(Yard.me):
			return
		var off := Yard.me.global_position - global_position
		if Vector2(off.x, off.z).length() < 1.4 and absf(off.y) < 1.65:
			done = true
			active = false
			visible = false
			Marks.burst(get_parent(), global_position + Vector3(0, 0.8, 0), "magic", 1.2, Color("6cf7ff"))
			taken.emit(self)


# ---- rotating rustic wooden watermill wheel ----------------------------------------------------------------------------------
class WaterWheel extends Node3D:
	var speed := 1.1
	var _wheel: Node3D

	func setup(at: Vector3, yaw := 0.0, wheel_r := 2.4) -> void:
		position = at
		rotation.y = yaw
		if Lib.dark:
			return
		_wheel = Node3D.new()
		_wheel.position.y = wheel_r
		add_child(_wheel)
		var m := Make.new()
		m.color = Color("7b502c")
		m.base = Transform3D(Basis(Vector3.BACK, PI * 0.5), Vector3.ZERO)
		m.ring("wood", Vector3(0, -0.35, 0), wheel_r, 0.14, 14)
		m.ring("wood", Vector3(0, 0.35, 0), wheel_r, 0.14, 14)
		m.color = Color("5a381d")
		m.tube("wood", Vector3(0, -0.6, 0), Vector3(0, 0.6, 0), 0.24, 8)
		for i in 8:
			var a := TAU * i / 8.0
			var tip := Vector3(cos(a) * wheel_r, 0.0, sin(a) * wheel_r)
			m.tube("wood", Vector3(0, -0.32, 0), tip + Vector3(0, -0.32, 0), 0.08, 6)
			m.tube("wood", Vector3(0, 0.32, 0), tip + Vector3(0, 0.32, 0), 0.08, 6)
			m.color = Color("99693d")
			m.box("wood", Transform3D(Basis(Vector3.UP, -a), tip), Vector3(0.45, 0.82, 0.08), 0.02)
			m.color = Color("5a381d")
		_wheel.add_child(m.node())

	func _process(d: float) -> void:
		if _wheel:
			_wheel.rotation.x += d * speed


# ---- Fern-Wing Cloak shrine (unlocks gliding move!) --------------------------------------------------------------------------
class CloakShrine extends Node3D:
	signal claimed()
	var done := false
	var _vis: Node3D
	var _t := 0.0
	var _ticks := 0

	func setup(at: Vector3) -> void:
		position = at
		if not Lib.dark:
			var base_m := Make.new()
			base_m.color = Color("7a796e")
			base_m.turned("stone", Vector3.ZERO, [[0, 0], [0.75, 0], [0.72, 0.2], [0.55, 0.38], [0.58, 0.82], [0.7, 0.9], [0, 0.9]], 8, true)
			add_child(base_m.node())
			var cm := Make.new()
			cm.color = Color("3fd46c")
			cm.box("cloth", Transform3D(Basis(Vector3.BACK, 0.35), Vector3(-0.34, 1.35, 0)), Vector3(0.68, 0.12, 0.55), 0.03)
			cm.box("cloth", Transform3D(Basis(Vector3.BACK, -0.35), Vector3(0.34, 1.35, 0)), Vector3(0.68, 0.12, 0.55), 0.03)
			cm.color = Color("b4ff69")
			cm.ball("glow", Vector3(0, 1.45, 0), 0.18, 1.0, 10)
			_vis = cm.node()
			add_child(_vis)
		Yard.thing(self, "Fern-Wing Cloak", {"good": true, "size": Vector3(1.4, 1.8, 1.4)})

	func _process(d: float) -> void:
		if not done and _vis:
			_t += d
			_vis.rotation.y = _t * 1.6
			_vis.position.y = 0.12 * sin(_t * 2.8)

	func _physics_process(_d: float) -> void:
		if done:
			return
		_ticks += 1
		if _ticks % 2 != 0 or not is_instance_valid(Yard.me):
			return
		var off := Yard.me.global_position - global_position
		if Vector2(off.x, off.z).length() < 1.5 and absf(off.y) < 1.8:
			done = true
			if _vis:
				_vis.visible = false
			Yard.forget(self)
			Marks.burst(get_parent(), global_position + Vector3(0, 1.4, 0), "stars", 2.0, Color("6bff8c"))
			claimed.emit()


# ---- Mother-Oak Shrine & Rising Root-Bridge to Moss-Crown Summit -------------------------------------------------------------
class MotherOak extends Node3D:
	var bridge_open := false
	var _runes := []
	var _barrier: StaticBody3D
	var _bridge_vis: Node3D
	var _bridge_body: StaticBody3D
	var _rise := 0.0
	var _bridge_start := Vector3.ZERO
	var _bridge_end := Vector3.ZERO

	func setup(shrine_at: Vector3, bridge_a: Vector3, bridge_b: Vector3, seed_slots: int, _yaw: float) -> void:
		position = shrine_at
		_bridge_start = bridge_a
		_bridge_end = bridge_b
		var local_a := bridge_a - shrine_at
		var local_b := bridge_b - shrine_at
		var span := local_b - local_a
		var flat := Vector3(span.x, 0, span.z).normalized()
		var side := Vector3(-flat.z, 0, flat.x)
		if not Lib.dark:
			var m := Make.new()
			for s: float in [-1.0, 1.0]:
				var post := local_a + side * s * 2.65
				m.color = Color("5c4128")
				m.turned("wood", post, [[1.15, -0.4], [0.85, 0.9], [0.68, 2.8], [0.58, 4.9], [0.42, 6.2], [0, 6.4]], 8, true)
				m.color = Color("4f7035")
				m.tube("wood", post + Vector3(0, 1.1, 0), post + side * s * 1.45 - Vector3(0, 0.2, 0), 0.34, 6)
				m.tube("wood", post + Vector3(0, 0.9, 0), post - flat * 1.35 - Vector3(0, 0.2, 0), 0.3, 6)
			for k in 7:
				var t0 := float(k) / 7.0
				var t1 := float(k + 1) / 7.0
				var p0 := (local_a - side * 2.65).lerp(local_a + side * 2.65, t0) + Vector3(0, 4.6 + 1.8 * sin(t0 * PI), 0)
				var p1 := (local_a - side * 2.65).lerp(local_a + side * 2.65, t1) + Vector3(0, 4.6 + 1.8 * sin(t1 * PI), 0)
				m.color = Color("5c4128") if k % 2 == 0 else Color("4d7836")
				m.tube("wood", p0, p1, 0.48, 8)
			var crown_pts := [
				[Vector3(0, 7.1, 0), 2.1, Color("3c7d36")],
				[side * -2.2 + Vector3(0, 6.4, 0), 1.65, Color("4d8f3f")],
				[side * 2.2 + Vector3(0, 6.4, 0), 1.65, Color("4d8f3f")],
				[side * -1.1 - flat * 0.8 + Vector3(0, 7.6, 0), 1.5, Color("62a648")],
				[side * 1.1 + flat * 0.7 + Vector3(0, 7.5, 0), 1.45, Color("5a9c44")],
			]
			for cp in crown_pts:
				m.color = cp[2]
				m.ball("cloth", local_a + cp[0], cp[1], 0.72, 10)
			add_child(m.node())
			for i in seed_slots:
				var t := (float(i) + 1.0) / float(seed_slots + 1)
				var rp := (local_a - side * 2.1).lerp(local_a + side * 2.1, t) + Vector3(0, 4.1 + 1.45 * sin(t * PI), 0)
				var rm := MeshInstance3D.new()
				var sp := SphereMesh.new()
				sp.radius = 0.28
				sp.height = 0.56
				rm.mesh = sp
				rm.position = rp
				var mat := StandardMaterial3D.new()
				mat.albedo_color = Color("3a4438")
				rm.material_override = mat
				add_child(rm)
				_runes.append(rm)
		_barrier = StaticBody3D.new()
		_barrier.collision_layer = 1
		var bc := CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(5.0, 4.6, 0.7)
		bc.shape = bs
		bc.position = Vector3(0, 2.3, 0)
		_barrier.add_child(bc)
		_barrier.position = local_a
		_barrier.rotation.y = atan2(-flat.x, -flat.z)
		add_child(_barrier)
		if not Lib.dark:
			var bm := Make.new()
			bm.color = Color("5c3d28")
			for x in [-1.6, -0.8, 0.0, 0.8, 1.6]:
				bm.tube("wood", Vector3(x, 0.0, 0.0), Vector3(x * 0.82, 4.3, 0.0), 0.14, 6)
			bm.color = Color("7b3a96")
			bm.box("glow", Vector3(0, 2.1, 0), Vector3(4.5, 4.0, 0.12), 0.02)
			_barrier.add_child(bm.node())
		_bridge_body = StaticBody3D.new()
		_bridge_body.collision_layer = 0
		var steps := maxi(4, ceili(span.length() / 2.2))
		for i in steps:
			var t0 := float(i) / steps
			var t1 := float(i + 1) / steps
			var u := local_a.lerp(local_b, t0)
			var v := local_a.lerp(local_b, t1)
			var w := side * 2.0
			var dn := Vector3(0, -0.35, 0)
			var cv := ConvexPolygonShape3D.new()
			cv.points = PackedVector3Array([u - w, u + w, v - w, v + w, u - w + dn, u + w + dn, v - w + dn, v + w + dn])
			var cs := CollisionShape3D.new()
			cs.shape = cv
			_bridge_body.add_child(cs)
		add_child(_bridge_body)
		if not Lib.dark:
			var gm := Make.new()
			var planks := maxi(8, int(span.length() / 0.55))
			for i in planks:
				var t := (float(i) + 0.5) / planks
				var p := local_a.lerp(local_b, t)
				gm.color = Color("75512e") if i % 2 == 0 else Color("5f7d3a")
				gm.box("wood", Transform3D(Basis(Vector3.UP, atan2(-flat.x, -flat.z)), p - Vector3(0, 0.12, 0)), Vector3(3.9, 0.24, 0.48), 0.03)
			gm.color = Color("a2ff75")
			for s: float in [-1.0, 1.0]:
				gm.tube("glow", local_a + side * s * 1.9 + Vector3(0, 0.6, 0), local_b + side * s * 1.9 + Vector3(0, 0.6, 0), 0.06, 6)
			_bridge_vis = gm.node()
			_bridge_vis.position.y = -4.5
			_bridge_vis.visible = false
			add_child(_bridge_vis)

	func light_runes(lit_count: int) -> void:
		for i in _runes.size():
			var mat: StandardMaterial3D = _runes[i].material_override
			if i < lit_count:
				mat.albedo_color = Color("ffe666")
				mat.emission_enabled = true
				mat.emission = Color("ffe055")
				mat.emission_energy_multiplier = 2.6

	func awaken() -> void:
		if bridge_open:
			return
		bridge_open = true
		_bridge_body.collision_layer = 1
		if is_instance_valid(_barrier):
			_barrier.collision_layer = 0
			_barrier.visible = false
		if _bridge_vis:
			_bridge_vis.visible = true
		Marks.burst(get_parent(), _bridge_start + Vector3(0, 2.2, 0), "stars", 2.5, Color("a2ff70"))

	func _physics_process(d: float) -> void:
		if bridge_open and _rise < 1.0:
			_rise = minf(1.0, _rise + d * 1.5)
			if _bridge_vis:
				var k := 1.0 - (1.0 - _rise) * (1.0 - _rise)
				_bridge_vis.position.y = lerpf(-4.5, 0.0, k)


# ---- final Heart-Seed of the Forest (summit victory prize) -------------------------------------------------------------------
class HeartSeed extends Node3D:
	signal claimed()
	var active := false
	var done := false
	var _vis: Node3D
	var _t := 0.0
	var _ticks := 0

	func setup(at: Vector3) -> void:
		position = at
		visible = false
		if not Lib.dark:
			var m := Make.new()
			m.color = Color("fff06b")
			m.cut("glow", Vector3(0, 1.25, 0), Make.star(0.65), 0.18, 0.03)
			m.color = Color("6dff94")
			m.ring("glow", Vector3(0, 1.25, 0), 0.95, 0.06, 18)
			_vis = m.node()
			add_child(_vis)

	func reveal() -> void:
		if active or done:
			return
		active = true
		visible = true
		Yard.thing(self, "Heart-Seed of the Forest", {"good": true, "size": Vector3(1.5, 2.0, 1.5)})
		Marks.burst(get_parent(), global_position + Vector3(0, 1.3, 0), "stars", 2.6, Color("fff070"))

	func _process(d: float) -> void:
		if active and not done and _vis:
			_t += d
			_vis.rotation.y = _t * 1.8
			_vis.position.y = 0.2 * sin(_t * 2.6)

	func _physics_process(_d: float) -> void:
		if not active or done:
			return
		_ticks += 1
		if _ticks % 2 != 0 or not is_instance_valid(Yard.me):
			return
		var off := Yard.me.global_position - global_position
		if Vector2(off.x, off.z).length() < 1.65 and absf(off.y) < 2.2:
			done = true
			active = false
			visible = false
			Yard.forget(self)
			Marks.burst(get_parent(), global_position + Vector3(0, 1.4, 0), "stars", 3.0, Color("fff588"))
			claimed.emit()


# ---- zero-desync Stone Campfire Hearth ---------------------------------------------------------------------------------------
class HearthFire extends Node3D:
	signal lit_changed(on: bool)
	var lit := false
	var reach := 2.3
	var _flame: Node3D
	var _light: OmniLight3D

	func setup(at: Vector3) -> void:
		position = at
		add_to_group("use")
		add_to_group("usable")
		var body := StaticBody3D.new()
		body.collision_layer = 1
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = 0.62
		cy.height = 0.35
		cs.shape = cy
		cs.position.y = 0.17
		body.add_child(cs)
		add_child(body)
		if not Lib.dark:
			var m := Make.new()
			for i in 9:
				var a := TAU * float(i) / 9.0
				m.color = Color("7b766c").lightened(0.06 * (i % 3))
				m.ball("stone", Vector3(cos(a) * 0.6, 0.1, sin(a) * 0.6), 0.19, 0.72, 8)
			for i in 5:
				var a := TAU * float(i) / 5.0
				m.color = Color("5e3d22")
				m.tube("wood", Vector3(cos(a) * 0.45, 0.08, sin(a) * 0.45), Vector3(-cos(a) * 0.08, 0.44, -sin(a) * 0.08), 0.065, 6)
			add_child(m.node())
		Yard.thing(self, "Warden Hearth", {"use": true, "good": true, "size": Vector3(1.3, 0.9, 1.3)})

	func hint() -> String:
		return "Rest at Warden Hearth" if lit else "Light Warden Hearth"

	func use(by: Node = null) -> bool:
		if not lit:
			lit = true
			if not Lib.dark:
				_flame = Marks.flame(self, 1.2)
				if _flame:
					_flame.position = Vector3(0, 0.22, 0)
				_light = Make.lamp(self, Vector3(0, 0.75, 0), Color("ff9f45"), 11.0, 2.6)
			Marks.burst(get_parent(), global_position + Vector3(0, 0.6, 0), "sparks", 1.6, Color("ffb347"))
			Yard.treat("hearth lit")
			lit_changed.emit(true)
		if by and by.has_method("heal"):
			by.heal(1.0, "rested at hearth")
		else:
			Yard.heal(1.0, "rested at hearth")
		if by and "checkpoint" in by:
			by.checkpoint = global_position + Vector3(0, 0.1, 1.5)
		return true

	func want_me() -> Dictionary:
		return {"what": "light Warden Hearth", "verb": "light", "at": self, "radius": 1.2}


# ---- zero-desync Iron Brew Cauldron (unified monotonic want_brew across entire ritual!) --------------------------------------
class BrewCauldron extends Node3D:
	signal brewed(broth_node: Node3D)
	var reach := 2.4
	var in_pot := []  # ["sun cap", "spring dew"]
	var simmer := 0.0
	var ready_broth := false
	var broth_node: Node3D
	var ref_sun_cap
	var ref_spring_dew
	var ref_basin
	var _ring_vis: Node3D
	var _steam_t := 0.0

	func setup(at: Vector3) -> void:
		position = at
		add_to_group("use")
		add_to_group("usable")
		add_to_group("takes_things")
		var body := StaticBody3D.new()
		body.collision_layer = 1
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = 0.46
		cy.height = 0.9
		cs.shape = cy
		cs.position.y = 0.45
		body.add_child(cs)
		add_child(body)
		if not Lib.dark:
			var pot := Lib.make("fantasy_props_megakit/cauldron", 0.95)
			add_child(pot)
			var m := Make.new()
			m.color = Color("56d86e")
			m.turned("glow", Vector3(0, 0.72, 0), [[0.0, 0.0], [0.36, 0.0], [0.36, 0.05], [0.0, 0.05]], 12, false)
			add_child(m.node())
			var rm := Make.new()
			rm.color = Color("ffe65e")
			rm.ring("glow", Vector3(0, 1.35, 0), 0.45, 0.05, 16)
			_ring_vis = rm.node()
			_ring_vis.visible = false
			add_child(_ring_vis)
		Yard.thing(self, "Moss Cauldron", {"use": true, "good": true, "size": Vector3(1.1, 1.0, 1.1)})

	func accepts(t: Node) -> String:
		if t == null or not "kind" in t:
			return ""
		var k: String = t.what if t.what in ["sun cap", "spring dew"] else (t.kind if t.kind in ["sun cap", "spring dew"] else "")
		if k != "" and k not in in_pot and simmer <= 0.0 and not ready_broth:
			return k
		return ""

	func hint() -> String:
		var t := Items.held(Yard.me)
		var k := accepts(t)
		if k != "":
			return "Put %s in Cauldron" % k
		if simmer > 0.0:
			return "Brewing Sun-Broth..."
		if ready_broth:
			return "Take Golden Sun-Broth"
		var need := []
		if "sun cap" not in in_pot:
			need.append("Sun-Cap")
		if "spring dew" not in in_pot:
			need.append("Spring Dew")
		return "Needs " + " & ".join(need)

	func use(by: Node = null) -> bool:
		var t := Items.held(by)
		if t and take(by, t):
			return true
		return false

	func take(by: Node, t: Node) -> bool:
		var k := accepts(t)
		if k == "":
			return false
		if by and "holds" in by:
			by.holds = null
		if by and "hands" in by and by.hands and by.hands.get("holds") == t:
			by.hands.holds = null
		if ref_sun_cap == t:
			ref_sun_cap = null
		if ref_spring_dew == t:
			ref_spring_dew = null
		Yard.forget(t)
		t.queue_free()
		in_pot.append(k)
		Marks.burst(get_parent(), global_position + Vector3(0, 0.9, 0), "magic", 1.2, Color("7dff88"))
		Yard.did("stir")
		Yard.treat("steeped " + k)
		if "sun cap" in in_pot and "spring dew" in in_pot:
			simmer = 2.8
			if _ring_vis:
				_ring_vis.visible = true
		return true

	func _physics_process(d: float) -> void:
		if simmer > 0.0:
			simmer -= d
			_steam_t += d
			if _steam_t >= 0.45:
				_steam_t = 0.0
				Marks.burst(get_parent(), global_position + Vector3(0, 0.95, 0), "magic", 0.7, Color("ffe870"))
			if _ring_vis:
				var s := lerpf(0.35, 1.3, 1.0 - maxf(0.0, simmer) / 2.8)
				_ring_vis.scale = Vector3(s, 1.0, s)
			if simmer <= 0.0:
				if _ring_vis:
					_ring_vis.visible = false
				ready_broth = true
				var parent_node := Yard.game if is_instance_valid(Yard.game) else get_parent()
				broth_node = Items.thing(parent_node, "sun broth", global_position + Vector3(0, 0.9, 0), {
					"model": "fantasy_props_megakit/potion_1",
					"tall": 0.56,
					"name": "sun broth",
				})
				Marks.burst(get_parent(), global_position + Vector3(0, 1.0, 0), "stars", 1.8, Color("ffe65e"))
				Yard.treat("broth brewed")
				brewed.emit(broth_node)

	func _brew_far() -> float:
		var me_pos := Yard.me.global_position
		var held := Items.held(Yard.me)
		var held_k := ""
		if is_instance_valid(held) and "kind" in held:
			held_k = held.what if held.what in ["sun cap", "spring dew", "sun broth"] else held.kind
		var has_basin := is_instance_valid(ref_basin)
		if held_k == "sun broth" and has_basin:
			return me_pos.distance_to(ref_basin.global_position)
		if ready_broth and is_instance_valid(broth_node) and has_basin:
			return me_pos.distance_to(broth_node.global_position) + broth_node.global_position.distance_to(ref_basin.global_position) + 4.0
		if simmer > 0.0 and has_basin:
			return simmer * 5.0 + maxf(0.0, me_pos.distance_to(global_position) - 1.5) + global_position.distance_to(ref_basin.global_position) + 12.0
		var missing := (0 if "sun cap" in in_pot else 1) + (0 if "spring dew" in in_pot else 1)
		if held_k in ["sun cap", "spring dew"] and held_k not in in_pot:
			return me_pos.distance_to(global_position) + float(missing) * 24.0 + 18.0
		if "sun cap" not in in_pot and is_instance_valid(ref_sun_cap):
			return me_pos.distance_to(ref_sun_cap.global_position) + ref_sun_cap.global_position.distance_to(global_position) + float(missing) * 24.0 + 24.0
		if "spring dew" not in in_pot and is_instance_valid(ref_spring_dew):
			return me_pos.distance_to(ref_spring_dew.global_position) + ref_spring_dew.global_position.distance_to(global_position) + float(missing) * 24.0 + 24.0
		return me_pos.distance_to(ref_basin.global_position) if has_basin else 0.0

	func want_brew(sun_cap, spring_dew, basin) -> Dictionary:
		ref_sun_cap = sun_cap if is_instance_valid(sun_cap) else null
		ref_spring_dew = spring_dew if is_instance_valid(spring_dew) else null
		ref_basin = basin if is_instance_valid(basin) else null
		var held := Items.held(Yard.me)
		var held_k := ""
		if is_instance_valid(held) and "kind" in held:
			held_k = held.what if held.what in ["sun cap", "spring dew", "sun broth"] else held.kind
		var target_node: Node3D = ref_basin if is_instance_valid(ref_basin) else self
		var verb := "use"
		var rad := 1.0
		if held_k == "sun broth" and is_instance_valid(ref_basin):
			target_node = ref_basin
			verb = "put"
			rad = 0.9
		elif ready_broth and is_instance_valid(broth_node):
			target_node = broth_node
			verb = "take"
			rad = 1.0
		elif simmer > 0.0:
			target_node = self
			verb = "wait"
			rad = 1.6
		elif held_k in ["sun cap", "spring dew"] and held_k not in in_pot:
			target_node = self
			verb = "use"
			rad = 0.9
		elif "sun cap" not in in_pot and is_instance_valid(ref_sun_cap):
			target_node = ref_sun_cap
			verb = "take"
			rad = 1.0
		elif "spring dew" not in in_pot and is_instance_valid(ref_spring_dew):
			target_node = ref_spring_dew
			verb = "take"
			rad = 1.0
		return {
			"what": "brew Golden Sun-Broth",
			"verb": verb,
			"at": target_node,
			"radius": rad,
			"far": Callable(self, "_brew_far"),
		}


# ---- zero-desync Breakable Barrel/Pot ----------------------------------------------------------------------------------------
class BreakProp extends Node3D:
	var done := false
	var drops := []
	var tall := 0.9

	func setup(at: Vector3, kind := "barrel", holds_ := []) -> void:
		position = at
		drops = holds_
		tall = 0.92 if kind == "barrel" else 0.72
		var body := BreakBody.new()
		body.owner_prop = self
		body.collision_layer = 1 | 8
		body.collision_mask = 0
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = tall * 0.36
		cy.height = tall
		cs.shape = cy
		cs.position.y = tall * 0.5
		body.add_child(cs)
		add_child(body)
		if not Lib.dark:
			if kind == "barrel":
				add_child(Lib.make("fantasy_props_megakit/barrel", tall))
			else:
				var m := Make.new()
				m.color = Color("b5653a")
				m.turned("clay", Vector3.ZERO, [[0, 0], [0.2, 0], [0.3, 0.25], [0.24, 0.52], [0.18, 0.62], [0.25, 0.72], [0, 0.68]], 10, true)
				add_child(m.node())
		Yard.thing(self, kind, {"use": true, "size": Vector3(tall * 0.75, tall, tall * 0.75)})

	func break_now() -> void:
		if done:
			return
		done = true
		Marks.burst(get_parent(), global_position + Vector3(0, tall * 0.45, 0), "dust", 1.3, Color("9a6a3c"))
		for item in drops:
			if item is Array:
				Items.spill(get_parent(), global_position + Vector3(0, 0.35, 0), item[0], item[1])
			else:
				Items.spill(get_parent(), global_position + Vector3(0, 0.35, 0), item, 1)
		Yard.did("break")
		Yard.forget(self)
		queue_free()


class BreakBody extends StaticBody3D:
	var owner_prop: Node3D

	func take_hit(_share := 0.0, _from = null, _why := "", _push := 0.0) -> bool:
		if is_instance_valid(owner_prop) and not owner_prop.done:
			owner_prop.break_now()
			return true
		return false
