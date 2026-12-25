extends RefCounted
## Underwater creatures & boss: Circling Shark, Moray in a Hole, Drifting Jellyfish,
## Abyssal Giant Squid (2 phases, ink blackout that steals the light!), and Ambient Wildlife.

const Marks := preload("res://kit/marks.gd")


class G:
	static func glow(col: Color, energy := 2.2, alpha := 1.0) -> StandardMaterial3D:
		var m := StandardMaterial3D.new()
		m.albedo_color = Color(col.r, col.g, col.b, alpha)
		m.emission_enabled = true
		m.emission = col
		m.emission_energy_multiplier = energy
		if alpha < 0.99:
			m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			m.cull_mode = BaseMaterial3D.CULL_DISABLED
		return m


# ---- Circling Shark (patrols -> circles diver -> telegraphs strike -> lunges) ---------------
class CirclingShark extends CharacterBody3D:
	signal defeated(who: Node3D)

	var home := Vector3.ZERO
	var patrol_r := 11.0
	var avoid_zones := []  # Array of [Vector3 center, float radius] so sharks stay in open water (out of wreck/caves!)
	var hp := 1.0
	var hp_max := 1.0
	var dead := false
	var hit_radius := 1.55
	var mode := "patrol"
	var _t := 0.0
	var _ang := 0.0
	var _orbit_dir := 1.0
	var _strike_dir := Vector3.FORWARD
	var _chased_noted := false
	var _did_hit_this_strike := false
	var _model: Node3D
	var _bar: Node3D
	var _warn: MeshInstance3D
	var _model_id := "shark/great_white_shark_f0a53b38"

	func _init(at: Vector3, r_patrol := 10.0, model_id := "shark/great_white_shark_f0a53b38", orbit_sign := 1.0) -> void:
		position = at
		home = at
		patrol_r = r_patrol
		_model_id = model_id
		_orbit_dir = orbit_sign

	func _ready() -> void:
		add_to_group("sea_foe")
		add_to_group("fighter")
		set_meta("side", "foe")
		collision_layer = 4
		collision_mask = 1
		hp_max = lerpf(0.95, 1.7, Yard.hard)
		hp = hp_max
		var cs := CollisionShape3D.new()
		var cap := SphereShape3D.new()
		cap.radius = 0.85
		cs.shape = cap
		cs.position.y = 0.65
		add_child(cs)
		Yard.thing(self, "shark", {"hurts": true, "size": Vector3(1.5, 1.2, 3.5)})
		if DisplayServer.get_name() == "headless":
			return
		_model = Lib.make(_model_id, 1.35)
		add_child(_model)
		Lib.play(_model, "swim")
		_bar = Marks.bar(self, 1.75)
		_warn = MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.55
		sm.height = 1.1
		_warn.mesh = sm
		_warn.position = Vector3(0, 0.7, -1.35)
		_warn.material_override = G.glow(Color(1.0, 0.25, 0.1), 3.0, 0.55)
		_warn.visible = false
		add_child(_warn)

	func aim_point() -> Vector3:
		return global_position + Vector3(0, 0.68, 0)

	func take_hit(share: float, from, _why := "", push := 5.0) -> bool:
		if dead:
			return false
		hp = maxf(0.0, hp - share)
		if _bar:
			_bar.fill = hp / hp_max
		if _model:
			Marks.flash(_model)
		if from is Node3D:
			var away: Vector3 = (global_position - (from as Node3D).global_position).normalized()
			velocity = away * push
		if hp <= 0.001:
			dead = true
			remove_from_group("sea_foe")
			Yard.forget(self)
			Yard.did("down a foe")
			Marks.burst(get_parent(), aim_point(), "splash", 1.8, Color(0.75, 0.92, 1.0))
			defeated.emit(self)
			queue_free()
		elif mode == "patrol":
			mode = "circle"
			_t = 0.0
		return true

	func want() -> Dictionary:
		var hearts: float = ceilf(hp / 0.34)
		return {
			"what": "shark_" + str(get_instance_id()),
			"verb": "hunt",
			"at": self,
			"radius": 6.0,
			"far": func():
				if dead or not is_instance_valid(self) or not is_instance_valid(Yard.me):
					return 0.0
				return maxf(0.0, Yard.me.global_position.distance_to(global_position) - 7.5) + 5.5 * (hp / 0.34),
		}

	func _in_shelter(pt: Vector3) -> bool:
		for az in avoid_zones:
			if Vector2(pt.x - az[0].x, pt.z - az[0].z).length() < az[1]:
				return true
		return false

	func _physics_process(d: float) -> void:
		if dead or not is_instance_valid(Yard.me):
			return
		_t += d
		var p: Vector3 = Yard.me.global_position + Vector3(0, 0.7, 0)
		var to_p: Vector3 = p - aim_point()
		var dist: float = to_p.length()
		var from_home: float = global_position.distance_to(home)
		var sight: float = lerpf(15.0, 21.0, Yard.hard)
		var speed_mul: float = lerpf(0.82, 1.25, Yard.hard)
		var sheltered: bool = _in_shelter(p)

		match mode:
			"patrol":
				_ang += d * 0.42 * _orbit_dir
				var target := home + Vector3(cos(_ang) * patrol_r, sin(_ang * 2.0) * 1.1, sin(_ang) * patrol_r)
				target.y = minf(target.y, -2.5)
				if dist > 26.0:
					# Cheap kinematic cruise when far away from diver
					var diff := target - global_position
					if diff.length() > 0.2:
						var dir := diff.normalized()
						global_position += dir * minf(diff.length(), 3.6 * speed_mul * d)
						_face_dir(dir, 4.0 * d)
				else:
					_swim_toward(target, 3.6 * speed_mul, d)
				if dist < sight and p.y < -1.5 and not sheltered and from_home < patrol_r + 16.0:
					mode = "circle"
					_t = 0.0
					_ang = atan2(global_position.z - p.z, global_position.x - p.x)
					if not _chased_noted:
						_chased_noted = true
						Yard.did("chased")
					Marks.say(self, "!", 1.8)
			"circle":
				# Circle smoothly around the diver before committing to a strike!
				var orbit_r := 6.8
				_ang += d * 1.15 * _orbit_dir * speed_mul
				var target := p + Vector3(cos(_ang) * orbit_r, 0.35 * sin(_t * 2.0), sin(_ang) * orbit_r)
				target.y = clampf(target.y, home.y - 6.0, -2.2)
				if _in_shelter(target):
					target = home + Vector3(0, 2.0, 0)
				_swim_toward(target, 5.4 * speed_mul, d)
				if dist > sight + 9.0 or from_home > patrol_r + 22.0 or p.y > -1.0 or sheltered:
					mode = "patrol"
					_t = 0.0
					Yard.did("shake off")
				elif _t > lerpf(2.8, 1.8, Yard.hard) and dist < 11.5:
					mode = "windup"
					_t = 0.0
					_strike_dir = to_p.normalized()
					if _warn:
						_warn.visible = true
					if _model:
						Marks.glow(_model, Color(1.0, 0.28, 0.12), 0.7)
			"windup":
				# Brief pause & jaw-snap telegraph aimed at diver
				_strike_dir = _strike_dir.lerp(to_p.normalized(), clampf(d * 2.5, 0.0, 1.0)).normalized()
				velocity = velocity.move_toward(-_strike_dir * 1.2, 8.0 * d)
				_face_dir(_strike_dir, 9.0 * d)
				move_and_slide()
				if _t > lerpf(0.85, 0.55, Yard.hard):
					mode = "strike"
					_t = 0.0
					_did_hit_this_strike = false
					if _model:
						Lib.play(_model, "attack1")
			"strike":
				var dash_spd: float = lerpf(9.5, 13.5, Yard.hard)
				velocity = velocity.move_toward(_strike_dir * dash_spd, 26.0 * d)
				_face_dir(_strike_dir, 6.0 * d)
				move_and_slide()
				if not _did_hit_this_strike and dist < 1.85:
					_did_hit_this_strike = true
					var dmg := lerpf(0.14, 0.24, Yard.hard)
					if Yard.me.has_method("take_hit"):
						Yard.me.take_hit(dmg, self, "bitten by a shark", 5.5)
				if _t > 0.72:
					if not _did_hit_this_strike and dist < 5.5:
						Yard.did("dodge a strike")
					mode = "recover"
					_t = 0.0
					if _warn:
						_warn.visible = false
					if _model:
						Marks.glow(_model, Color(), 0.0)
						Lib.play(_model, "swim")
			"recover":
				velocity = velocity.move_toward(_strike_dir * 2.5, 9.0 * d)
				move_and_slide()
				if _t > 1.2:
					mode = "circle"
					_t = 0.0
					_ang = atan2(global_position.z - p.z, global_position.x - p.x)


	func _swim_toward(target: Vector3, spd: float, d: float) -> void:
		var diff := target - global_position
		if diff.length() > 0.25:
			var dir := diff.normalized()
			velocity = velocity.move_toward(dir * spd, 10.0 * d)
			_face_dir(dir, 5.0 * d)
		move_and_slide()

	func _face_dir(dir: Vector3, rate: float) -> void:
		var yaw := atan2(-dir.x, -dir.z)
		rotation.y = rotate_toward(rotation.y, yaw, rate)


# ---- Moray Eel in a Rock Hole (peeks, telegraphs, lunges out, recoils) ----------------------
class HoleMoray extends CharacterBody3D:
	signal defeated(who: Node3D)

	var hole_pos := Vector3.ZERO
	var hole_dir := Vector3.FORWARD
	var hp := 0.85
	var hp_max := 0.85
	var dead := false
	var hit_radius := 1.2
	var mode := "lurk"
	var _t := 0.0
	var _hit_done := false
	var _body_node: Node3D
	var _model: Node3D
	var _bar: Node3D

	func _init(at: Vector3, out_dir: Vector3) -> void:
		position = at
		hole_pos = at
		hole_dir = Vector3(out_dir.x, 0.0, out_dir.z).normalized()
		if hole_dir.length_squared() < 0.01:
			hole_dir = Vector3.FORWARD

	func _ready() -> void:
		add_to_group("sea_foe")
		add_to_group("fighter")
		set_meta("side", "foe")
		collision_layer = 4
		collision_mask = 0
		hp_max = lerpf(0.65, 1.15, Yard.hard)
		hp = hp_max
		rotation.y = atan2(-hole_dir.x, -hole_dir.z)
		var cs := CollisionShape3D.new()
		var sp := SphereShape3D.new()
		sp.radius = 0.65
		cs.shape = sp
		cs.position = Vector3(0, 0.45, -0.4)
		add_child(cs)
		Yard.thing(self, "moray eel", {"hurts": true, "size": Vector3(0.8, 0.8, 2.0)})
		if DisplayServer.get_name() == "headless":
			return
		# Dark crevice rock ring framing the moray hole
		var hole := MeshInstance3D.new()
		var tm := TorusMesh.new()
		tm.inner_radius = 0.52
		tm.outer_radius = 0.92
		hole.mesh = tm
		hole.rotation.x = PI * 0.5
		hole.position = Vector3(0, 0.55, 0.15)
		var _vq := RandomNumberGenerator.new(); _vq.seed = 511
		hole.material_override = Lib.surface("rock cliff", _vq, 1.6)
		add_child(hole)
		var back := MeshInstance3D.new()
		var dm := CylinderMesh.new()
		dm.top_radius = 0.56
		dm.bottom_radius = 0.56
		dm.height = 0.2
		back.mesh = dm
		back.rotation.x = PI * 0.5
		back.position = Vector3(0, 0.55, 0.25)
		var bmat := StandardMaterial3D.new()
		bmat.albedo_color = Color(0.02, 0.03, 0.05)
		bmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		back.material_override = bmat
		add_child(back)
		# Animated moray body
		_body_node = Node3D.new()
		add_child(_body_node)
		_model = Lib.make("easy_enemy/snake_angry", 1.35)
		_model.rotation.x = -0.35
		_model.position = Vector3(0, 0.15, -0.35)
		_body_node.add_child(_model)
		Lib.play(_model, "idle")
		_bar = Marks.bar(self, 1.55)

	func aim_point() -> Vector3:
		return global_position + hole_dir * (1.8 if mode == "lunge" else 0.7) + Vector3(0, 0.55, 0)

	func take_hit(share: float, _from, _why := "", _push := 3.0) -> bool:
		if dead:
			return false
		hp = maxf(0.0, hp - share)
		if _bar:
			_bar.fill = hp / hp_max
		if _model:
			Marks.flash(_model)
		if hp <= 0.001:
			dead = true
			remove_from_group("sea_foe")
			Yard.forget(self)
			Yard.did("down a foe")
			Marks.burst(get_parent(), aim_point(), "splash", 1.3, Color(0.45, 0.95, 0.65))
			queue_free()
		elif mode == "lunge":
			mode = "recoil"
			_t = 0.0
		return true

	var _tk := 0

	func _physics_process(d: float) -> void:
		if dead or not is_instance_valid(Yard.me):
			return
		_t += d
		_tk += 1
		var p := Yard.me.global_position + Vector3(0, 0.7, 0)
		var to_p := p - hole_pos
		var dist_sq := to_p.length_squared()
		if mode == "lurk" and dist_sq > 144.0 and _tk % 4 != 0:
			return
		var dist := sqrt(dist_sq)
		var ahead := to_p.normalized().dot(hole_dir) if dist > 0.1 else 0.0
		match mode:
			"lurk":
				if _body_node:
					_body_node.position.z = lerpf(_body_node.position.z, 0.0, 6.0 * d)
				if dist < lerpf(5.8, 7.6, Yard.hard) and ahead > 0.25:
					mode = "windup"
					_t = 0.0
					if _model:
						Marks.glow(_model, Color(1.0, 0.45, 0.1), 0.85)
					Marks.say(self, "!", 1.5)
			"windup":
				if _body_node:
					_body_node.position.z = 0.25 * sin(_t * 28.0)
				if _t > lerpf(0.75, 0.48, Yard.hard):
					mode = "lunge"
					_t = 0.0
					_hit_done = false
					if _model:
						Lib.play(_model, "attack1")
			"lunge":
				var reach_z := lerpf(0.0, -3.4, minf(1.0, _t / 0.25))
				if _body_node:
					_body_node.position.z = reach_z
				var head_pos := hole_pos + hole_dir * (-reach_z + 0.6) + Vector3(0, 0.5, 0)
				if not _hit_done and head_pos.distance_to(p) < 1.45:
					_hit_done = true
					if Yard.me.has_method("take_hit"):
						Yard.me.take_hit(lerpf(0.13, 0.22, Yard.hard), self, "bitten by a moray eel", 4.5)
				if _t > 0.55:
					if not _hit_done and dist < 5.0:
						Yard.did("dodge a strike")
					mode = "recoil"
					_t = 0.0
					if _model:
						Marks.glow(_model, Color(), 0.0)
						Lib.play(_model, "idle")
			"recoil":
				if _body_node:
					_body_node.position.z = lerpf(_body_node.position.z, 0.15, 4.5 * d)
				if _t > lerpf(1.8, 1.1, Yard.hard):
					mode = "lurk"
					_t = 0.0


# ---- Drifting Jellyfish (pulses & shocks on contact, dispersable with harpoon) --------------
class DriftingJellyfish extends CharacterBody3D:
	var home := Vector3.ZERO
	var drift_amp := Vector3(2.4, 1.4, 2.4)
	var phase := 0.0
	var hp := 0.30
	var dead := false
	var hit_radius := 1.05
	var _t := 0.0
	var _shock_cd := 0.0
	var _model: Node3D
	var _halo: MeshInstance3D

	func _init(at: Vector3, ph := 0.0, amp := Vector3(2.4, 1.3, 2.4)) -> void:
		position = at
		home = at
		phase = ph
		drift_amp = amp

	func _ready() -> void:
		add_to_group("sea_foe")
		collision_layer = 4
		collision_mask = 0
		var cs := CollisionShape3D.new()
		var sp := SphereShape3D.new()
		sp.radius = 0.55
		cs.shape = sp
		cs.position.y = 0.5
		add_child(cs)
		Yard.thing(self, "jellyfish", {"hurts": true, "size": Vector3(0.9, 1.1, 0.9)})
		if DisplayServer.get_name() == "headless":
			return
		var mid := "jellyfish/simple_jellyfish_f77876d8" if fmod(phase, 2.0) < 1.0 else "jellyfish/jellyfish_1bb631ef"
		_model = Lib.make(mid, 1.25)
		add_child(_model)
		Lib.play(_model, "swim")
		_halo = MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.72
		sm.height = 1.1
		_halo.mesh = sm
		_halo.position.y = 0.65
		var col := Color(0.25, 0.92, 1.0) if fmod(phase, 2.0) < 1.0 else Color(0.95, 0.35, 0.95)
		_halo.material_override = G.glow(col, 1.6, 0.18)
		add_child(_halo)

	func aim_point() -> Vector3:
		return global_position + Vector3(0, 0.65, 0)

	func take_hit(share: float, _from, _why := "", _push := 2.0) -> bool:
		if dead:
			return false
		hp -= share
		if hp <= 0.0:
			dead = true
			remove_from_group("sea_foe")
			Yard.forget(self)
			Marks.burst(get_parent(), aim_point(), "magic", 1.0, Color(0.45, 0.92, 1.0))
			queue_free()
		return true

	func _physics_process(d: float) -> void:
		if dead:
			return
		_t += d
		_shock_cd = maxf(0.0, _shock_cd - d)
		if is_instance_valid(Yard.me) and global_position.distance_squared_to(Yard.me.global_position) > 625.0:
			return
		var target := home + Vector3(
			sin(_t * 0.45 + phase) * drift_amp.x,
			sin(_t * 0.95 + phase * 1.7) * drift_amp.y,
			cos(_t * 0.38 + phase * 1.3) * drift_amp.z
		)
		target.y = minf(target.y, -1.8)
		velocity = (target - global_position) * 2.5
		global_position = global_position.lerp(target, clampf(d * 2.5, 0.0, 1.0))
		var pulse: float = sin(_t * 2.4 + phase)
		if _halo:
			_halo.scale = Vector3.ONE * (0.95 + 0.25 * maxf(0.0, pulse))
		if _shock_cd <= 0.0 and is_instance_valid(Yard.me):
			if aim_point().distance_to(Yard.me.global_position + Vector3(0, 0.8, 0)) < 1.35:
				_shock_cd = 1.4
				if Yard.me.has_method("take_hit"):
					Yard.me.take_hit(lerpf(0.09, 0.16, Yard.hard), self, "stung by a jellyfish", 3.5)


# ---- Giant Squid Boss (2 phases; Phase 2 takes the light away!) -----------------------------
class GiantSquidBoss extends CharacterBody3D:
	signal awakened
	signal blackout_triggered(duration: float)
	signal defeated

	var center := Vector3.ZERO
	var arena_r := 15.0
	var hp := 5.0
	var hp_max := 5.0
	var phase := 1
	var active := false
	var dead := false
	var hit_radius := 2.4
	var _t := 0.0
	var _state := "idle"
	var _state_t := 0.0
	var _orbit_a := 0.0
	var _slam_pos := Vector3.ZERO
	var _slam_mark: Node3D
	var _blackout_cd := 0.0
	var _body: Node3D
	var _eye_l: MeshInstance3D
	var _eye_r: MeshInstance3D
	var _tentacles := []
	var _hud: Node

	func _init(at: Vector3, r_arena := 15.0, hud_node: Node = null) -> void:
		position = at
		center = at
		arena_r = r_arena
		_hud = hud_node

	func _ready() -> void:
		add_to_group("sea_foe")
		add_to_group("fighter")
		set_meta("side", "foe")
		collision_layer = 4
		collision_mask = 0
		hp_max = lerpf(5.0, 8.6, Yard.hard)
		hp = hp_max
		var cs := CollisionShape3D.new()
		var sp := SphereShape3D.new()
		sp.radius = 2.0
		cs.shape = sp
		cs.position.y = 1.2
		add_child(cs)
		Yard.thing(self, "giant squid", {"hurts": true, "size": Vector3(5.0, 4.0, 5.0)})
		if DisplayServer.get_name() == "headless":
			return
		_body = Lib.make("octopus/octopus_rig_48f40cb3", 3.2)
		_body.scale = Vector3(1.65, 1.75, 1.65)
		_tint_node(_body, Color(0.56, 0.14, 0.34), Color(0.24, 0.04, 0.18))
		add_child(_body)
		# Subtle bioluminescent abyssal core light so boss silhouette reads menacingly even in blackout
		var aura := OmniLight3D.new()
		aura.light_color = Color(0.85, 0.22, 0.45)
		aura.light_energy = 2.6
		aura.omni_range = 12.0
		aura.position = Vector3(0, 1.4, -1.0)
		add_child(aura)
		# Two massive glowing abyssal weak-spot eyes on the front of the squid
		var em := SphereMesh.new()
		em.radius = 0.42
		em.height = 0.84
		var eye_mat := G.glow(Color(1.0, 0.72, 0.15), 4.8)
		_eye_l = MeshInstance3D.new()
		_eye_l.mesh = em
		_eye_l.material_override = eye_mat
		_eye_l.position = Vector3(-0.92, 1.55, -1.65)
		add_child(_eye_l)
		_eye_r = MeshInstance3D.new()
		_eye_r.mesh = em
		_eye_r.material_override = eye_mat
		_eye_r.position = Vector3(0.92, 1.55, -1.65)
		add_child(_eye_r)
		# 4 giant animated tentacles positioned around the arena perimeter (matching crimson-plum abyssal hide)
		for i in 4:
			var a := i * PI * 0.5 + 0.4
			var tent := Lib.make("pirate_kit/characters_tentacle", 5.2)
			_tint_node(tent, Color(0.46, 0.12, 0.30), Color(0.18, 0.03, 0.15))
			tent.position = center + Vector3(cos(a) * (arena_r * 0.55), -3.2, sin(a) * (arena_r * 0.55))
			tent.rotation.y = atan2(-cos(a), -sin(a))
			get_parent().call_deferred("add_child", tent)
			Lib.play(tent, "idle")
			_tentacles.append(tent)

	static func _tint_node(root: Node3D, col: Color, emiss: Color) -> void:
		var mat := StandardMaterial3D.new()
		mat.albedo_color = col
		mat.roughness = 0.38
		mat.metallic = 0.12
		mat.emission_enabled = true
		mat.emission = emiss
		mat.emission_energy_multiplier = 0.65
		for c in root.find_children("*", "MeshInstance3D", true, false):
			c.material_override = mat

	func aim_point() -> Vector3:
		return global_position + Vector3(0, 1.5, 0)

	func take_hit(share: float, _from, _why := "", _push := 2.0) -> bool:
		if dead:
			return false
		if not active:
			wake()
		hp = maxf(0.0, hp - share * 1.15)
		Yard.did("weak spot")
		if _body:
			Marks.flash(_body)
		if _hud and _hud.has_method("boss"):
			_hud.boss("Abyssal Leviathan", hp / hp_max)
		if phase == 1 and hp <= hp_max * 0.56:
			_enter_phase_2()
		if hp <= 0.001:
			_die()
		return true

	func wake() -> void:
		if active or dead:
			return
		active = true
		_state = "glide"
		_state_t = 0.0
		if _hud and _hud.has_method("boss"):
			_hud.boss("Abyssal Leviathan", hp / hp_max)
		awakened.emit()

	func _enter_phase_2() -> void:
		phase = 2
		Yard.did("boss phase")
		_blackout_cd = 11.0
		if _eye_l and _eye_r:
			var red_eye := G.glow(Color(1.0, 0.22, 0.15), 6.0)
			_eye_l.material_override = red_eye
			_eye_r.material_override = red_eye
		Marks.burst(get_parent(), aim_point(), "smoke", 3.5, Color(0.08, 0.02, 0.18))
		blackout_triggered.emit(2.2)

	func _die() -> void:
		dead = true
		remove_from_group("sea_foe")
		Yard.forget(self)
		Yard.did("down a foe")
		if is_instance_valid(_slam_mark):
			_slam_mark.queue_free()
		for t in _tentacles:
			if is_instance_valid(t):
				t.queue_free()
		if _hud and _hud.has_method("boss"):
			_hud.boss("")
		Marks.burst(get_parent(), aim_point(), "magic", 3.4, Color(0.4, 0.95, 1.0))
		defeated.emit()
		queue_free()

	func want() -> Dictionary:
		return {
			"what": "giant squid",
			"verb": "defeat",
			"at": self,
			"radius": 8.5,
			"far": func():
				if dead or not is_instance_valid(self) or not is_instance_valid(Yard.me):
					return 0.0
				return maxf(0.0, Yard.me.global_position.distance_to(global_position) - 10.5) + 6.5 * (hp / 0.36),
		}

	func _physics_process(d: float) -> void:
		if dead or not is_instance_valid(Yard.me):
			return
		_t += d
		var p := Yard.me.global_position + Vector3(0, 0.8, 0)
		var dist := global_position.distance_to(p)
		if not active:
			if center.distance_to(p) < arena_r + 1.5:
				wake()
			return
		_state_t += d
		if phase == 2:
			_blackout_cd -= d
			if _blackout_cd <= 0.0:
				_blackout_cd = lerpf(13.0, 9.0, Yard.hard)
				Marks.burst(get_parent(), aim_point(), "smoke", 2.8, Color(0.06, 0.02, 0.15))
				blackout_triggered.emit(1.6)
		# Face diver smoothly
		var to_p := p - aim_point()
		if to_p.length() > 0.3:
			var yaw := atan2(-to_p.x, -to_p.z)
			rotation.y = rotate_toward(rotation.y, yaw, 3.2 * d)
		# Hover gently around center
		_orbit_a += d * (0.55 if phase == 1 else 0.85)
		var want_pos := center + Vector3(cos(_orbit_a) * 5.2, 1.2 + sin(_t * 1.6) * 1.4, sin(_orbit_a) * 5.2)
		velocity = (want_pos - global_position) * 1.6
		global_position = global_position.lerp(want_pos, clampf(d * 1.6, 0.0, 1.0))

		match _state:
			"glide":
				if _state_t > lerpf(2.3, 1.4, Yard.hard):
					_state = "slam_warn" if Yard.r.randf() < 0.55 else "ink_volley"
					_state_t = 0.0
					if _state == "slam_warn":
						_slam_pos = p
						_slam_mark = Marks.ground(get_parent(), "circle", _slam_pos - Vector3(0, 1.2, 0), 0.0, 3.4, 90.0, Color(1.0, 0.25, 0.18))
						for tent in _tentacles:
							if is_instance_valid(tent):
								Lib.play(tent, "attack1")
			"slam_warn":
				var wind: float = lerpf(1.05, 0.72, Yard.hard)
				if is_instance_valid(_slam_mark):
					_slam_mark.fill = clampf(_state_t / wind, 0.0, 1.0)
				if _state_t >= wind:
					if is_instance_valid(_slam_mark):
						_slam_mark.queue_free()
					Marks.wave(get_parent(), _slam_pos - Vector3(0, 1.0, 0), 4.2, 0.45, Color(0.85, 0.3, 1.0), 0.9)
					if p.distance_to(_slam_pos) < 3.4:
						if Yard.me.has_method("take_hit"):
							Yard.me.take_hit(lerpf(0.16, 0.26, Yard.hard), self, "crushed by a giant tentacle", 7.0)
					else:
						Yard.did("dodge a strike")
					for tent in _tentacles:
						if is_instance_valid(tent):
							Lib.play(tent, "idle")
					_state = "glide"
					_state_t = 0.0
			"ink_volley":
				if _state_t > 0.55:
					var cnt := 3 if phase == 1 else 5
					var base_d := (p - aim_point()).normalized()
					for k in cnt:
						var off := (float(k) - float(cnt - 1) * 0.5) * 0.22
						var dir := base_d.rotated(Vector3.UP, off).normalized()
						var bolt := InkBolt.new(aim_point() + dir * 2.0, dir, lerpf(11.0, 15.0, Yard.hard), lerpf(0.11, 0.18, Yard.hard))
						get_parent().add_child(bolt)
					_state = "glide"
					_state_t = 0.0


class InkBolt extends Node3D:
	var dir: Vector3
	var speed: float
	var damage: float
	var age := 0.0

	func _init(from: Vector3, d_: Vector3, spd: float, dmg: float) -> void:
		position = from
		dir = d_.normalized()
		speed = spd
		damage = dmg

	func _ready() -> void:
		if DisplayServer.get_name() == "headless":
			return
		var m := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.36
		sm.height = 0.72
		m.mesh = sm
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.12, 0.04, 0.22)
		mat.emission_enabled = true
		mat.emission = Color(0.68, 0.18, 0.95)
		mat.emission_energy_multiplier = 2.6
		m.material_override = mat
		add_child(m)

	func _physics_process(d: float) -> void:
		age += d
		if age > 2.6:
			queue_free()
			return
		global_position += dir * speed * d
		if is_instance_valid(Yard.me):
			var p := Yard.me.global_position + Vector3(0, 0.8, 0)
			if global_position.distance_to(p) < 1.15:
				if Yard.me.has_method("take_hit"):
					Yard.me.take_hit(damage, self, "struck by abyssal ink", 4.0)
				Marks.burst(get_parent(), global_position, "smoke", 1.1, Color(0.25, 0.08, 0.45))
				queue_free()


# ---- Ambient Sea Life (purely visual, zero physics cost!) -----------------------------------
class AmbientSeaLife extends Node3D:
	var _cruisers := []  # [{node, center, rx, rz, y, spd, phase}]
	var _fish_mm: MultiMeshInstance3D
	var _fish_data := []  # [{center, r, y, spd, phase, scale}]
	var _t := 0.0

	func setup(r: RandomNumberGenerator, reef_pos: Vector3, kelp_pos: Vector3, wreck_pos: Vector3) -> void:
		if DisplayServer.get_name() == "headless":
			return
		# 2 cruising Manta Rays + 2 gentle Sea Turtles
		var centers := [reef_pos, kelp_pos, wreck_pos, (reef_pos + kelp_pos) * 0.5]
		var models := ["animated_fish/manta_ray", "turtle/turtle_0a1be409", "animated_fish/manta_ray", "turtle/turtle_0a1be409"]
		var talls := [0.45, 0.48, 0.52, 0.42]
		for i in 4:
			var n := Lib.make(models[i], talls[i])
			add_child(n)
			Lib.play(n, "swim")
			var c: Vector3 = centers[i]
			_cruisers.append({
				"node": n,
				"center": Vector3(c.x, -4.5 - i * 1.4, c.z),
				"rx": r.randf_range(8.0, 15.0),
				"rz": r.randf_range(7.0, 14.0),
				"spd": r.randf_range(0.24, 0.42) * (1.0 if i % 2 == 0 else -1.0),
				"phase": r.randf() * TAU,
			})
		# School of 42 colorful reef fish rendered in 1 draw call via MultiMesh!
		var fish_mesh := _extract_mesh("animated_fish/fish3")
		if fish_mesh:
			_fish_mm = MultiMeshInstance3D.new()
			var mm := MultiMesh.new()
			mm.transform_format = MultiMesh.TRANSFORM_3D
			mm.mesh = fish_mesh
			mm.instance_count = 42
			_fish_mm.multimesh = mm
			_fish_mm.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(_fish_mm)
			var school_centers := [reef_pos + Vector3(4, 2.5, -3), kelp_pos + Vector3(-4, 3.5, 4), reef_pos + Vector3(-7, 2.2, 5)]
			for i in 42:
				var sc: Vector3 = school_centers[i % school_centers.size()]
				_fish_data.append({
					"center": sc + Vector3(r.randf_range(-3.0, 3.0), r.randf_range(-1.2, 2.0), r.randf_range(-3.0, 3.0)),
					"r": r.randf_range(2.2, 6.2),
					"spd": r.randf_range(0.55, 1.05),
					"phase": r.randf() * TAU,
					"scale": r.randf_range(0.65, 1.25),
				})

	static func _extract_mesh(model_id: String) -> Mesh:
		var tmp := Lib.make(model_id, 0.35)
		var found: Mesh = null
		for c in tmp.find_children("*", "MeshInstance3D", true, false):
			if c.mesh:
				found = c.mesh
				break
		tmp.free()
		return found

	func _process(d: float) -> void:
		_t += d
		for c in _cruisers:
			var a: float = _t * c.spd + c.phase
			var pos := Vector3(c.center.x + cos(a) * c.rx, c.center.y + sin(a * 1.7) * 0.7, c.center.z + sin(a) * c.rz)
			var vel := Vector3(-sin(a) * c.rx * c.spd, 0.0, cos(a) * c.rz * c.spd)
			c.node.position = pos
			if vel.length_squared() > 0.001:
				c.node.rotation.y = atan2(-vel.x, -vel.z)
		if _fish_mm:
			var mm := _fish_mm.multimesh
			for i in _fish_data.size():
				var f: Dictionary = _fish_data[i]
				var a: float = _t * f.spd + f.phase
				var pos := Vector3(f.center.x + cos(a) * f.r, f.center.y + sin(a * 2.1) * 0.35, f.center.z + sin(a) * f.r)
				var yaw := atan2(sin(a) * f.spd, -cos(a) * f.spd)
				var b := Basis(Vector3.UP, yaw).scaled(Vector3.ONE * f.scale)
				mm.set_instance_transform(i, Transform3D(b, pos))
