extends RefCounted

const Marks := preload("res://kit/marks.gd")
const Shots := preload("res://kit/shots.gd")


static var _glow_cache := {}

static func _make_glow_mat(col: Color, energy := 2.4, alpha := 1.0) -> StandardMaterial3D:
	var k := "%s|%.1f|%.2f" % [col.to_html(false), energy, alpha]
	if _glow_cache.has(k):
		return _glow_cache[k]
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(col.r, col.g, col.b, alpha)
	if alpha < 0.99:
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.emission_enabled = true
	m.emission = col
	m.emission_energy_multiplier = energy
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	_glow_cache[k] = m
	return m


# ---- Sky Ring / Pylon Gate (School, Canyon Arch, Storm Race) ---------------------------------------------------------
class SkyRing extends Node3D:
	var radius := 6.0
	var active := false
	var passed := false
	var color := Color(1.0, 0.84, 0.24)
	var mesh_ring: MeshInstance3D
	var _seen := DisplayServer.get_name() != "headless"
	var _t := 0.0

	func setup(pos: Vector3, facing_dir: Vector3, rad: float, col: Color) -> void:
		position = pos
		radius = rad
		color = col
		var fd := facing_dir
		if fd.length_squared() < 1e-4:
			fd = Vector3.FORWARD
		else:
			fd = fd.normalized()
		if absf(fd.dot(Vector3.UP)) < 0.98:
			basis = Basis.looking_at(fd, Vector3.UP)
		if _seen:
			mesh_ring = MeshInstance3D.new()
			var tm := TorusMesh.new()
			tm.inner_radius = maxf(0.4, rad - 0.55)
			tm.outer_radius = rad
			tm.rings = 20
			tm.ring_segments = 10
			mesh_ring.mesh = tm
			mesh_ring.rotation.x = PI / 2
			mesh_ring.material_override = load("res://play/sky_riders/sky_actors.gd")._make_glow_mat(col, 1.4, 0.88)
			mesh_ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(mesh_ring)
			# Side chevron fins for depth & readability
			for s in [-1.0, 1.0]:
				var fin := MeshInstance3D.new()
				var bm := BoxMesh.new()
				bm.size = Vector3(0.45, rad * 0.65, 0.9)
				fin.mesh = bm
				fin.position = Vector3(s * (rad + 0.4), 0, 0)
				fin.material_override = load("res://play/sky_riders/sky_actors.gd")._make_glow_mat(col.lightened(0.2), 1.8)
				fin.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
				add_child(fin)
		set_process(false)

	func set_active(on: bool) -> void:
		active = on
		visible = on and not passed
		set_process(_seen and visible)
		if _seen and is_instance_valid(mesh_ring):
			var mat: StandardMaterial3D = mesh_ring.material_override
			if mat:
				mat.emission_energy_multiplier = 3.0 if on else 0.8

	func mark_passed() -> void:
		passed = true
		active = false
		visible = false
		set_process(false)
		Marks.burst(get_parent(), global_position, "stars", 1.8, color)

	func check_pass(pos: Vector3) -> bool:
		if not active or passed:
			return false
		return global_position.distance_to(pos) <= radius + 1.8

	func _process(d: float) -> void:
		if not _seen or not visible or not is_instance_valid(mesh_ring):
			return
		_t += d
		mesh_ring.rotation.z += d * 1.4
		var pulse := 1.0 + 0.04 * sin(_t * 5.0)
		mesh_ring.scale = Vector3(pulse, 1.0, pulse)


# ---- Thermal Updraft Column ------------------------------------------------------------------------------------------
class ThermalColumn extends Node3D:
	var radius := 10.0
	var height := 55.0
	var lift := 9.5
	var rings := []
	var _seen := DisplayServer.get_name() != "headless"
	var _t := 0.0

	func setup(base_pos: Vector3, rad: float, h: float, strength := 9.5) -> void:
		position = base_pos
		radius = rad
		height = h
		lift = strength
		if not _seen:
			return
		var mat: StandardMaterial3D = load("res://play/sky_riders/sky_actors.gd")._make_glow_mat(Color(0.88, 0.96, 1.0), 1.5, 0.34)
		for i in 3:
			var r_m := MeshInstance3D.new()
			var tm := TorusMesh.new()
			tm.inner_radius = rad * 0.65
			tm.outer_radius = rad * 0.72
			tm.rings = 14
			tm.ring_segments = 6
			r_m.mesh = tm
			r_m.material_override = mat
			r_m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			r_m.position.y = height * float(i) / 3.0
			add_child(r_m)
			rings.append(r_m)

	func lift_at(pt: Vector3) -> float:
		var local := pt - global_position
		if local.y < -2.0 or local.y > height + 4.0:
			return 0.0
		var d2 := Vector2(local.x, local.z).length()
		if d2 > radius:
			return 0.0
		return lift * (1.0 - 0.5 * d2 / radius)

	func _process(d: float) -> void:
		if not _seen or rings.is_empty():
			return
		if is_instance_valid(Yard.me) and Yard.me.global_position.distance_squared_to(global_position) > 14400.0:
			return
		_t += d
		for i in rings.size():
			var frac := fposmod(_t * 0.28 + float(i) / rings.size(), 1.0)
			var r_m: MeshInstance3D = rings[i]
			r_m.position.y = frac * height
			r_m.rotation.y = _t * 1.8 + i
			var sc := 0.6 + 0.55 * sin(frac * PI)
			r_m.scale = Vector3(sc, 1.0, sc)


# ---- Storm Racing Rivals (3 flyers racing around the Thunderhead) ----------------------------------------------------
class RivalFlyer extends Node3D:
	var title := "Rival"
	var waypoints := []
	var gate_idx := 0
	var finished := false
	var racing := false
	var speed := 22.0
	var offset_side := Vector3.ZERO
	var _seen := DisplayServer.get_name() != "headless"
	var _model: Node3D
	var _trail_t := 0.0
	var _col := Color(1.0, 0.4, 0.2)

	func setup(name_: String, model_id: String, col: Color, pts: Array, side_off: Vector3, spd: float) -> void:
		title = name_
		waypoints = pts
		offset_side = side_off
		speed = spd
		_col = col
		position = pts[0] + side_off
		if _seen:
			_model = Lib.make(model_id, 2.2)
			add_child(_model)
			if Lib.has(_model, "fly"):
				Lib.play(_model, "fly", 0.1, 1.3)
			var beacon := MeshInstance3D.new()
			var sp := SphereMesh.new()
			sp.radius = 0.55
			beacon.mesh = sp
			beacon.position = Vector3(0, 2.1, 0)
			beacon.material_override = load("res://play/sky_riders/sky_actors.gd")._make_glow_mat(col, 2.4)
			add_child(beacon)
		Yard.thing(self, title, {"size": Vector3(3.0, 2.0, 3.0)})
		set_physics_process(false)

	func start_race() -> void:
		gate_idx = 1
		finished = false
		racing = true
		position = waypoints[0] + offset_side
		set_physics_process(true)

	func _physics_process(d: float) -> void:
		if not racing or finished or waypoints.is_empty():
			return
		var target: Vector3 = waypoints[gate_idx] + offset_side * (0.4 if gate_idx == waypoints.size() - 1 else 1.0)
		var to := target - global_position
		var dist := to.length()
		if dist < 5.0:
			gate_idx += 1
			if gate_idx >= waypoints.size():
				finished = true
				racing = false
				return
			return
		var dir := to / dist
		global_position += dir * speed * d
		var flat := Vector2(dir.x, dir.z)
		if flat.length_squared() > 1e-4:
			var want_yaw := atan2(-dir.x, -dir.z)
			var want_pitch := asin(clampf(dir.y, -0.7, 0.7))
			rotation.y = lerp_angle(rotation.y, want_yaw, 1.0 - exp(-5.0 * d))
			rotation.x = lerpf(rotation.x, want_pitch, 1.0 - exp(-5.0 * d))
			rotation.z = lerpf(rotation.z, clampf(wrapf(want_yaw - rotation.y, -PI, PI) * 1.4, -0.65, 0.65), 1.0 - exp(-6.0 * d))
		_trail_t += d
		if _seen and _trail_t > 0.25:
			_trail_t = 0.0
			Marks.burst(get_parent(), global_position, "smoke", 0.55, _col)


# ---- Armed Raider War-Balloon (patrols & shoots back!) ---------------------------------------------------------------
class RaiderBalloon extends StaticBody3D:
	signal destroyed(balloon)

	var anchor := Vector3.ZERO
	var patrol_rad := 14.0
	var phase := 0.0
	var hp := 2.0
	var max_hp := 2.0
	var dead := false
	var active := false
	var side := "foe"
	var fire_timer := 2.5
	var wind_timer := 0.0
	var _seen := DisplayServer.get_name() != "headless"
	var _model: Node3D
	var _warn_orb: MeshInstance3D
	var _bar: Node3D
	var _escort_ref: Node3D

	func setup(pos: Vector3, model_id: String, patrol_r: float, ph: float, hearts: float, escort: Node3D) -> void:
		anchor = pos
		patrol_rad = patrol_r
		phase = ph
		hp = hearts
		max_hp = hearts
		_escort_ref = escort
		position = pos
		collision_layer = 4 | 8
		collision_mask = 0
		add_to_group("fighter")
		add_to_group("raider_balloon")
		set_meta("side", "foe")
		var c := CollisionShape3D.new()
		var sp := SphereShape3D.new()
		sp.radius = 4.2
		c.shape = sp
		c.position = Vector3(0, 4.6, 0)
		add_child(c)
		if _seen:
			_model = Lib.make(model_id, 9.5)
			add_child(_model)
			# Raider crimson banner ring around envelope
			var band := MeshInstance3D.new()
			var tm := TorusMesh.new()
			tm.inner_radius = 3.1
			tm.outer_radius = 3.6
			band.mesh = tm
			band.position = Vector3(0, 6.2, 0)
			band.material_override = load("res://play/sky_riders/sky_actors.gd")._make_glow_mat(Color(0.95, 0.16, 0.14), 1.6)
			add_child(band)
			_warn_orb = MeshInstance3D.new()
			var sm := SphereMesh.new()
			sm.radius = 0.65
			_warn_orb.mesh = sm
			_warn_orb.position = Vector3(0, 1.2, 0)
			_warn_orb.material_override = load("res://play/sky_riders/sky_actors.gd")._make_glow_mat(Color(1.0, 0.45, 0.1), 4.0)
			_warn_orb.visible = false
			add_child(_warn_orb)
			_bar = Marks.bar(self, 10.6)
		Yard.thing(self, "raider balloon", {"hurts": true, "size": Vector3(6.5, 9.5, 6.5)})
		set_physics_process(false)

	func activate() -> void:
		active = true
		set_physics_process(true)

	func aim_point() -> Vector3:
		return global_position + Vector3(0, 4.8, 0)

	func take_hit(share: float, _from = null, _why := "", _push := 0.0) -> bool:
		if dead or not active:
			return false
		hp -= maxf(0.5, share * 2.0)
		Yard.did("moving target")
		if _seen:
			Marks.flash(_model)
			Marks.burst(get_parent(), aim_point(), "sparks", 1.5)
			if is_instance_valid(_bar):
				_bar.fill = clampf(hp / max_hp, 0.0, 1.0)
		if hp <= 0.0:
			dead = true
			Yard.did("blow up")
			Yard.did("down a foe")
			Marks.burst(get_parent(), aim_point(), "smoke", 2.8, Color(1.0, 0.5, 0.15))
			Marks.burst(get_parent(), aim_point(), "sparks", 2.6, Color(1.0, 0.85, 0.25))
			Yard.forget(self)
			destroyed.emit(self)
			queue_free()
		return true

	func _physics_process(d: float) -> void:
		if dead:
			return
		phase += d * (0.42 + 0.25 * Yard.hard)
		var base := anchor
		if active and is_instance_valid(_escort_ref):
			base = _escort_ref.global_position + Vector3(cos(phase * 0.7) * patrol_rad, 3.0 + sin(phase * 1.3) * 3.5, sin(phase * 0.7) * patrol_rad)
		else:
			base = anchor + Vector3(cos(phase) * patrol_rad, sin(phase * 1.4) * 2.6, sin(phase) * patrol_rad)
		global_position = global_position.lerp(base, 1.0 - exp(-2.2 * d))
		if not active or not is_instance_valid(Yard.me):
			return
		var dist_me := global_position.distance_to(Yard.me.global_position)
		if dist_me > 110.0:
			return
		if wind_timer > 0.0:
			wind_timer -= d
			if _seen and is_instance_valid(_warn_orb):
				_warn_orb.visible = true
			if wind_timer <= 0.0:
				if _seen and is_instance_valid(_warn_orb):
					_warn_orb.visible = false
				var origin := global_position + Vector3(0, 1.1, 0)
				var target_pt := Yard.me.global_position + Vector3(0, 1.0, 0)
				if dist_me > 68.0 and is_instance_valid(_escort_ref):
					target_pt = _escort_ref.global_position + Vector3(0, 2.0, 0)
				Shots.fire("fireball", get_parent(), origin, target_pt, {
					"by": self, "side": "foe", "speed": 20.0 + 10.0 * Yard.hard,
					"wide": 0.45, "hurts": 0.08 + 0.08 * Yard.hard, "orb": 0.45,
					"colour": Color(1.0, 0.34, 0.14), "life": 4.2, "blast": 1.6,
				})
				fire_timer = lerpf(3.8, 1.9, Yard.hard)
		else:
			fire_timer -= d
			if fire_timer <= 0.0:
				wind_timer = 0.75


# ---- Friendly Slow Cargo Airship (Escort Target) ---------------------------------------------------------------------
class CargoAirship extends Node3D:
	signal arrived
	signal sunk

	var start_pos := Vector3.ZERO
	var end_pos := Vector3.ZERO
	var t_prog := 0.0
	var active := false
	var done := false
	var hp := 1.0
	var side := "me"
	var _seen := DisplayServer.get_name() != "headless"
	var _prop: Node3D
	var _bar: Node3D

	func setup(from_pt: Vector3, to_pt: Vector3) -> void:
		start_pos = from_pt
		end_pos = to_pt
		position = from_pt
		add_to_group("fighter")
		set_meta("side", "me")
		var dir := end_pos - start_pos
		if Vector2(dir.x, dir.z).length_squared() > 0.01:
			rotation.y = atan2(-dir.x, -dir.z)
		if _seen:
			var hull := Lib.make("ship/ship_b62e67c3", 7.2)
			hull.position = Vector3(0, -1.8, 0)
			add_child(hull)
			# Stitched cream & brass dirigible envelope above hull
			var bag_m := StandardMaterial3D.new()
			bag_m.albedo_color = Color(0.92, 0.86, 0.72)
			bag_m.roughness = 0.82
			var stripe_m := StandardMaterial3D.new()
			stripe_m.albedo_color = Color(0.24, 0.48, 0.74)
			stripe_m.roughness = 0.75
			var bag := MeshInstance3D.new()
			var cm := CapsuleMesh.new()
			cm.radius = 3.8
			cm.height = 17.5
			bag.mesh = cm
			bag.rotation.x = PI / 2
			bag.position = Vector3(0, 7.6, 0)
			bag.material_override = bag_m
			add_child(bag)
			for z_off in [-3.4, 0.0, 3.4]:
				var ring := MeshInstance3D.new()
				var tm := TorusMesh.new()
				tm.inner_radius = 3.72
				tm.outer_radius = 3.92
				ring.mesh = tm
				ring.rotation.x = PI / 2
				ring.position = Vector3(0, 7.6, z_off)
				ring.material_override = stripe_m
				add_child(ring)
			# Fin & spinning stern prop
			_prop = Node3D.new()
			_prop.position = Vector3(0, 2.2, 7.2)
			var bl := MeshInstance3D.new()
			var bm := BoxMesh.new()
			bm.size = Vector3(3.4, 0.28, 0.08)
			bl.mesh = bm
			bl.material_override = stripe_m
			_prop.add_child(bl)
			add_child(_prop)
			_bar = Marks.bar(self, 12.2)
		Yard.thing(self, "cargo airship", {"good": true, "size": Vector3(8.0, 12.0, 18.0)})
		set_physics_process(false)

	func activate() -> void:
		active = true
		set_physics_process(true)

	func take_hit(share: float, _from = null, _why := "", _push := 0.0) -> bool:
		if not active or done:
			return false
		hp = maxf(0.15, hp - share * 0.45)  # never silently soft-locks easy runs, visually reacts
		if _seen:
			Marks.burst(get_parent(), global_position + Vector3(0, 4.0, 0), "smoke", 1.2)
			if is_instance_valid(_bar):
				_bar.fill = hp
		return true

	func _physics_process(d: float) -> void:
		if _seen and is_instance_valid(_prop):
			_prop.rotation.z += d * (12.0 if active else 3.0)
		if not active or done:
			return
		var dist := maxf(1.0, start_pos.distance_to(end_pos))
		t_prog = minf(1.0, t_prog + (6.8 / dist) * d)
		global_position = start_pos.lerp(end_pos, t_prog) + Vector3(0, sin(t_prog * TAU * 2.0) * 1.2, 0)
		if t_prog >= 1.0:
			done = true
			arrived.emit()


# ---- Cloud Creature (Sky Whale / Ember Phoenix to Follow Without Losing It) ------------------------------------------
class CloudCreature extends Node3D:
	signal reached_sanctuary

	var path := []
	var seg := 0
	var active := false
	var done := false
	var speed := 14.5
	var _seen := DisplayServer.get_name() != "headless"
	var _model: Node3D
	var _wake_t := 0.0
	var _bob_t := 0.0

	func setup(pts: Array, model_id: String, tall_sz: float) -> void:
		path = pts
		position = pts[0]
		if _seen:
			_model = Lib.make(model_id, tall_sz)
			add_child(_model)
			for ap in _model.find_children("*", "AnimationPlayer", true, false):
				ap.active = false
			var halo := MeshInstance3D.new()
			var tm := TorusMesh.new()
			tm.inner_radius = 2.6
			tm.outer_radius = 3.0
			halo.mesh = tm
			halo.rotation.x = PI / 2
			halo.position = Vector3(0, 1.5, 0)
			halo.material_override = load("res://play/sky_riders/sky_actors.gd")._make_glow_mat(Color(0.32, 0.94, 0.96), 2.2, 0.65)
			halo.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(halo)
		Yard.thing(self, "sky whale", {"good": true, "size": Vector3(5.0, 4.0, 10.0)})
		set_physics_process(false)

	func begin_glide() -> void:
		active = true
		seg = 1
		set_physics_process(true)
		if _seen and is_instance_valid(_model):
			for ap in _model.find_children("*", "AnimationPlayer", true, false):
				ap.active = true
			if Lib.has(_model, "swim"):
				Lib.play(_model, "swim", 0.1, 1.0)
			elif Lib.has(_model, "fly"):
				Lib.play(_model, "fly", 0.1, 1.0)

	func _physics_process(d: float) -> void:
		_bob_t += d
		if not active or done or path.size() < 2:
			if _seen and is_instance_valid(_model):
				_model.position.y = sin(_bob_t * 2.0) * 0.45
			return
		# Gently waits/slows if player falls far behind, cruises briskly when trailed closely!
		var player_dist := global_position.distance_to(Yard.me.global_position) if is_instance_valid(Yard.me) else 999.0
		var cur_spd := speed if player_dist < 42.0 else (speed * 0.28 if player_dist < 75.0 else 0.0)
		var target: Vector3 = path[seg]
		var to := target - global_position
		var dist := to.length()
		if dist < 4.5:
			seg += 1
			if seg >= path.size():
				done = true
				active = false
				reached_sanctuary.emit()
				return
			return
		var dir := to / dist
		global_position += dir * cur_spd * d
		var flat := Vector2(dir.x, dir.z)
		if flat.length_squared() > 1e-4:
			rotation.y = lerp_angle(rotation.y, atan2(-dir.x, -dir.z), 1.0 - exp(-3.5 * d))
			rotation.x = lerpf(rotation.x, asin(clampf(dir.y, -0.5, 0.5)), 1.0 - exp(-3.5 * d))
		_wake_t += d
		if _seen and _wake_t > 0.35:
			_wake_t = 0.0
			Marks.burst(get_parent(), global_position + Vector3(0, 1.0, 0), "magic", 1.2, Color(0.35, 0.96, 1.0))


# ---- Sky Fortress Anti-Air Flak Turret -------------------------------------------------------------------------------
class FlakTurret extends StaticBody3D:
	signal silenced(turret)

	var hp := 2.0
	var max_hp := 2.0
	var dead := false
	var active := false
	var side := "foe"
	var fire_cd := 2.0
	var wind_t := 0.0
	var _seen := DisplayServer.get_name() != "headless"
	var _gun: Node3D
	var _warn: MeshInstance3D
	var _bar: Node3D

	func setup(pos: Vector3, model_id: String, hearts: float) -> void:
		position = pos
		hp = hearts
		max_hp = hearts
		collision_layer = 1 | 4 | 8
		collision_mask = 0
		add_to_group("fighter")
		add_to_group("flak_turret")
		set_meta("side", "foe")
		var c := CollisionShape3D.new()
		var sp := SphereShape3D.new()
		sp.radius = 2.6
		c.shape = sp
		c.position = Vector3(0, 1.8, 0)
		add_child(c)
		if _seen:
			_gun = Lib.make(model_id, 3.2)
			add_child(_gun)
			_warn = MeshInstance3D.new()
			var sm := SphereMesh.new()
			sm.radius = 0.6
			_warn.mesh = sm
			_warn.position = Vector3(0, 3.1, 0)
			_warn.material_override = load("res://play/sky_riders/sky_actors.gd")._make_glow_mat(Color(1.0, 0.36, 0.12), 4.2)
			_warn.visible = false
			add_child(_warn)
			_bar = Marks.bar(self, 4.4)
		Yard.thing(self, "fortress flak gun", {"hurts": true, "size": Vector3(3.4, 3.4, 3.4)})
		set_physics_process(false)

	func activate() -> void:
		active = true
		set_physics_process(true)

	func aim_point() -> Vector3:
		return global_position + Vector3(0, 2.0, 0)

	func take_hit(share: float, _from = null, _why := "", _push := 0.0) -> bool:
		if dead or not active:
			return false
		hp -= maxf(0.55, share * 2.0)
		if _seen:
			Marks.flash(_gun)
			Marks.burst(get_parent(), aim_point(), "sparks", 1.5)
			if is_instance_valid(_bar):
				_bar.fill = clampf(hp / max_hp, 0.0, 1.0)
		if hp <= 0.0:
			dead = true
			Yard.did("blow up")
			Yard.did("down a foe")
			Marks.burst(get_parent(), aim_point(), "smoke", 2.4, Color(0.25, 0.22, 0.22))
			Marks.burst(get_parent(), aim_point(), "sparks", 2.4, Color(1.0, 0.65, 0.18))
			Yard.forget(self)
			silenced.emit(self)
			queue_free()
		return true

	func _physics_process(d: float) -> void:
		if dead or not active or not is_instance_valid(Yard.me):
			return
		var to := Yard.me.global_position - global_position
		var dist := to.length()
		if dist > 125.0:
			return
		var flat := Vector2(to.x, to.z)
		if _seen and is_instance_valid(_gun) and flat.length_squared() > 0.01:
			_gun.rotation.y = lerp_angle(_gun.rotation.y, atan2(-to.x, -to.z), 1.0 - exp(-4.0 * d))
		if wind_t > 0.0:
			wind_t -= d
			if _seen and is_instance_valid(_warn):
				_warn.visible = true
			if wind_t <= 0.0:
				if _seen and is_instance_valid(_warn):
					_warn.visible = false
				Shots.fire("fireball", get_parent(), aim_point() + Vector3(0, 0.8, 0), Yard.me.global_position + Vector3(0, 0.9, 0), {
					"by": self, "side": "foe", "speed": 24.0 + 12.0 * Yard.hard,
					"wide": 0.48, "hurts": 0.08 + 0.09 * Yard.hard, "orb": 0.42,
					"colour": Color(1.0, 0.28, 0.12), "life": 4.0, "blast": 1.8,
				})
				fire_cd = lerpf(3.4, 1.6, Yard.hard)
		else:
			fire_cd -= d
			if fire_cd <= 0.0:
				wind_t = 0.7


# ---- Loose Physics Supply Crate / Barrel / Keg (Real RigidBody3D!) ---------------------------------------------------
static func spawn_loose_prop(parent: Node, pos: Vector3, model_id: String, tall_sz: float, mass_kg := 14.0) -> RigidBody3D:
	var rb := RigidBody3D.new()
	rb.position = pos
	rb.mass = mass_kg
	rb.linear_damp = 0.6
	rb.angular_damp = 0.8
	rb.collision_layer = 8
	rb.collision_mask = 1 | 2 | 4 | 8
	rb.add_to_group("loose_prop")
	var col := CollisionShape3D.new()
	var bx := BoxShape3D.new()
	bx.size = Vector3(tall_sz * 0.85, tall_sz, tall_sz * 0.85)
	col.shape = bx
	col.position.y = tall_sz * 0.5
	rb.add_child(col)
	if DisplayServer.get_name() != "headless":
		var vis := Lib.make(model_id, tall_sz)
		rb.add_child(vis)
	parent.add_child(rb)
	return rb
