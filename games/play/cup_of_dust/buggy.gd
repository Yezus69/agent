extends CharacterBody3D
## 4-wheeled off-road & circuit buggy physics + visuals.
## Shared identically by the player and all 7 rivals.

const Marks := preload("res://kit/marks.gd")

const TOP_SPEED := 31.0
const REVERSE_SPEED := 10.5
const ACCEL := 25.0
const BRAKE_FORCE := 34.0
const COAST_DRAG := 2.1
const GRAVITY := 26.0
const TURBO_ADD := 10.5
const ROCKET_ADD := 14.5
const MAX_SPEED_BOOST := 45.0

var is_player := false
var racer_id := 0
var racer_name := "You"
var accent_color := Color(0.95, 0.25, 0.20)
var model_id := "race_car/drift_car_890ba220"
var model_tall := 1.45
var seen := DisplayServer.get_name() != "headless"

var track: Node3D
var health := 1.0
var pace_cap := 1.0
var speed_fwd := 0.0
var speed_lat := 0.0
var yaw_rate := 0.0
var steer_vis := 0.0

var drifting := false
var drift_dir := 0.0
var drift_charge := 0.0
var drift_time := 0.0
var turbo_timer := 0.0
var rocket_timer := 0.0
var shield_timer := 0.0
var oil_spin_timer := 0.0
var oil_spin_dir := 1.0
var damage_cd := 0.0
var bump_cd := 0.0
var held_pickup := ""

var lap := 0
var track_s := 0.0
var last_idx := 0
var max_lap_s := 0.0
var total_progress := 0.0
var finished := false
var finish_time := 0.0
var place := 1
var cup_points := 0
var race_points := 0

var pit_timer := 0.0
var in_pit_bay := false
var wrecks_this_race := 0
var respawn_timer := 0.0
var wrong_way := false
var airborne := false
var air_time := 0.0
var on_bridge_last := false
var on_bypass_last := false
var used_shortcut_lap := -1
var seen_pit_lap := -1
var look_back := false
var last_safe_pos := Vector3.ZERO
var last_safe_yaw := 0.0
# Zero-allocation typed track projection fields filled by track.project_into(self)
var p_idx := 0
var p_s := 0.0
var p_lat := 0.0
var p_pos := Vector3.ZERO
var p_fwd := Vector3.FORWARD
var p_right := Vector3.RIGHT
var p_up := Vector3.UP
var p_half_w := 7.5
var p_surf := "main"
var p_on_road := true
var p_in_pit := false
var p_in_pit_bay := false
var p_in_sc := false
var p_in_bypass := false

var _chassis: Node3D
var _body_model: Node3D
var _flames := []
var _tail_mats := []
var _shield_mesh: MeshInstance3D
var _pitch_vis := 0.0
var _roll_vis := 0.0
var _squish := 0.0
var _drift_vis_yaw := 0.0
var _ground_normal := Vector3.UP
var _fx_timer := 0.0
var _prev_speed := 0.0
var _hud_cb: Callable
var _did_ride := false
var _rival_on_floor := true
var _vis_gas := 0.0
var _vis_brake := 0.0
var _vis_hb := false
var _proj_tick := 0
var _sub_tick := 0


func setup(id: int, rname: String, m_id: String, tall: float, col: Color, player: bool, hud_cb := Callable()) -> void:
	racer_id = id
	racer_name = rname
	model_id = m_id
	model_tall = tall
	accent_color = col
	is_player = player
	_hud_cb = hud_cb
	name = "PlayerBuggy" if player else ("Rival_%d_%s" % [id, rname])

	collision_layer = 2 if player else 4
	collision_mask = 1 if player else 0  # player uses full Jolt mesh collision; rivals use fast analytic surface physics!
	floor_max_angle = deg_to_rad(52.0)
	floor_snap_length = 0.35
	up_direction = Vector3.UP

	var cs := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.92
	cap.height = 3.1
	cs.shape = cap
	cs.rotation.x = PI * 0.5  # horizontal rounded capsule glides smoothly along walls without corner snagging!
	cs.position = Vector3(0, 0.92, 0)
	add_child(cs)

	_chassis = Node3D.new()
	_chassis.name = "Chassis"
	add_child(_chassis)

	if seen:
		_body_model = Lib.make(model_id, model_tall)
		# Normalize car proportions if wider/longer than expected buggy box
		var sz := Lib.size(_body_model)
		var sx := clampf(2.15 / maxf(sz.x, 0.5), 0.72, 1.25)
		var sz_k := clampf(3.85 / maxf(sz.z, 0.5), 0.75, 1.25)
		var uni := 0.5 * (sx + sz_k)
		_body_model.scale = Vector3(uni, uni, uni)
		_chassis.add_child(_body_model)
		_add_buggy_details()


func _add_buggy_details() -> void:
	# Twin rear exhaust boost flame cones (tucked snugly into rear exhaust pipes!)
	var fmesh := CylinderMesh.new()
	fmesh.top_radius = 0.02
	fmesh.bottom_radius = 0.18
	fmesh.height = 1.15
	fmesh.radial_segments = 10
	var fmat := StandardMaterial3D.new()
	fmat.albedo_color = Color(1.0, 0.65, 0.15)
	fmat.emission_enabled = true
	fmat.emission = Color(1.0, 0.45, 0.08)
	fmat.emission_energy_multiplier = 3.8
	fmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	for sx: float in [-0.42, 0.42]:
		var fm := MeshInstance3D.new()
		fm.mesh = fmesh
		fm.material_override = fmat
		fm.position = Vector3(sx, 0.34, 1.95)
		fm.rotation.x = PI * 0.5
		fm.visible = false
		fm.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_chassis.add_child(fm)
		_flames.append(fm)

	# Tail brake lights (snug on rear bumper!)
	var bmesh := BoxMesh.new()
	bmesh.size = Vector3(0.22, 0.10, 0.06)
	for sx: float in [-0.46, 0.46]:
		var bmat := StandardMaterial3D.new()
		bmat.albedo_color = Color(0.55, 0.05, 0.05)
		bmat.emission_enabled = true
		bmat.emission = Color(0.95, 0.08, 0.06)
		bmat.emission_energy_multiplier = 0.5
		var bm := MeshInstance3D.new()
		bm.mesh = bmesh
		bm.material_override = bmat
		bm.position = Vector3(sx, 0.50, 1.48)
		bm.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_chassis.add_child(bm)
		_tail_mats.append(bmat)

	# Translucent Shield Dome
	var smesh := SphereMesh.new()
	smesh.radius = 2.35
	smesh.height = 3.2
	smesh.radial_segments = 20
	smesh.rings = 12
	var smat := StandardMaterial3D.new()
	smat.albedo_color = Color(0.25, 0.82, 1.0, 0.28)
	smat.emission_enabled = true
	smat.emission = Color(0.20, 0.78, 1.0)
	smat.emission_energy_multiplier = 1.6
	smat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	smat.cull_mode = BaseMaterial3D.CULL_DISABLED
	_shield_mesh = MeshInstance3D.new()
	_shield_mesh.mesh = smesh
	_shield_mesh.material_override = smat
	_shield_mesh.position = Vector3(0, 0.85, 0)
	_shield_mesh.visible = false
	_shield_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_chassis.add_child(_shield_mesh)


func place_on_grid(trk: Node3D, slot: int) -> void:
	track = trk
	var xf: Transform3D = trk.get_grid_transform(slot)
	global_transform = xf
	velocity = Vector3.ZERO
	speed_fwd = 0.0
	speed_lat = 0.0
	yaw_rate = 0.0
	health = 1.0
	drifting = false
	drift_charge = 0.0
	drift_time = 0.0
	turbo_timer = 0.0
	rocket_timer = 0.0
	shield_timer = 0.0
	oil_spin_timer = 0.0
	damage_cd = 0.0
	bump_cd = 0.0
	held_pickup = ""
	lap = 0
	finished = false
	finish_time = 0.0
	race_points = 0
	pit_timer = 0.0
	in_pit_bay = false
	wrecks_this_race = 0
	respawn_timer = 0.0
	wrong_way = false
	airborne = false
	air_time = 0.0
	used_shortcut_lap = -1
	seen_pit_lap = -1
	look_back = false
	_pitch_vis = 0.0
	_roll_vis = 0.0
	_squish = 0.0
	_drift_vis_yaw = 0.0
	_ground_normal = Vector3.UP
	last_idx = -1
	track.project_into(self)
	# Start just behind start/finish line (negative pre-start progress so lap 0 starts smoothly)
	var pre_s: float = p_s - float(track.total_len) if p_s > float(track.total_len) * 0.5 else p_s
	track_s = pre_s
	max_lap_s = 0.0
	total_progress = pre_s
	last_safe_pos = global_position
	last_safe_yaw = rotation.y
	if is_player:
		Yard.health = 1.0


func step_buggy(d: float, ctrl: Dictionary, all_buggies: Array, race_live: bool, race_clock: float, total_laps: int) -> void:
	if not is_instance_valid(track):
		return

	damage_cd = maxf(0.0, damage_cd - d)
	bump_cd = maxf(0.0, bump_cd - d)
	turbo_timer = maxf(0.0, turbo_timer - d)
	rocket_timer = maxf(0.0, rocket_timer - d)
	shield_timer = maxf(0.0, shield_timer - d)
	oil_spin_timer = maxf(0.0, oil_spin_timer - d)
	look_back = ctrl.get("look_back", false)

	if respawn_timer > 0.0:
		respawn_timer -= d
		velocity = Vector3.ZERO
		if respawn_timer <= 0.0:
			_finish_respawn()
		_vis_gas = 0.0; _vis_brake = 0.0; _vis_hb = false
		return

	if not race_live:
		velocity = Vector3.ZERO
		_vis_gas = 0.0; _vis_brake = 0.0; _vis_hb = false
		return

	if is_player and not _did_ride and absf(speed_fwd) > 6.0:
		_did_ride = true
		Yard.did("ride")

	var steer: float = clampf(ctrl.get("steer", 0.0), -1.0, 1.0)
	var gas: float = clampf(ctrl.get("gas", 0.0), 0.0, 1.0)
	var brake: float = clampf(ctrl.get("brake", 0.0), 0.0, 1.0)
	var handbrake: bool = ctrl.get("handbrake", false)
	var use_item: bool = ctrl.get("use_item", false)

	if use_item and held_pickup != "":
		_activate_pickup(all_buggies)

	# Project onto track into typed fields (zero Dictionary allocations!)
	_sub_tick = (_sub_tick + 1) % 2
	track.project_into(self)

	# Determine surface grip & rolling drag
	var surf: String = p_surf
	var grip := 1.0
	var surf_drag := 1.0
	var max_spd_k := 1.0
	if not p_on_road:
		grip = 0.65
		surf_drag = 1.9
		max_spd_k = 0.76
	elif surf == "mud":
		grip = 0.50
		surf_drag = 2.0
		max_spd_k = 0.68
	elif surf == "dirt":
		grip = 0.80
		surf_drag = 1.25
		max_spd_k = 0.94
	elif track.biome == "desert" and surf == "main":
		grip = 0.84
	elif track.biome == "forest" and surf == "main":
		grip = 0.86

	# Rocket boost & drift turbo punch cleanly through mud & off-road!
	if rocket_timer > 0.0:
		surf_drag = 0.4
		max_spd_k = 1.0
	elif turbo_timer > 0.0:
		surf_drag = minf(surf_drag, 1.0)
		max_spd_k = maxf(max_spd_k, 0.95)

	# Damage slows engine top speed & acceleration!
	var dmg_k := 1.0 if health >= 0.70 else lerpf(0.68, 1.0, clampf((health - 0.15) / 0.55, 0.0, 1.0))

	# Pit lane speed limit & rapid service repair
	in_pit_bay = p_in_pit_bay
	if p_in_pit:
		if is_player and seen_pit_lap < lap:
			seen_pit_lap = lap
		if in_pit_bay:
			max_spd_k = minf(max_spd_k, 0.52)
			pit_timer += d
			if health < 0.99 or drift_charge < 0.95:
				var was_low := health < 0.65
				health = minf(1.0, health + d * 0.72)
				if is_player:
					Yard.heal(d * 0.72, "pit lane repair")
				if health >= 0.99 and pit_timer > 0.35:
					turbo_timer = maxf(turbo_timer, 1.45)
					if is_player:
						Yard.treat("pit repair")
						Yard.did("prepare")
						if was_low:
							Yard.did("heal in danger")
						if seen_pit_lap < lap:
							Yard.did("come back with it")
						_notify_hud("PIT REPAIRED + TURBO!", Color(0.25, 1.0, 0.45))
					Marks.burst(track, global_position + Vector3(0, 0.8, 0), "stars", 1.1, Color(0.25, 1.0, 0.45))
					pit_timer = -3.0
	else:
		pit_timer = 0.0

	# Current local forward/right velocity components
	var fwd := -global_basis.z
	var flat_fwd := Vector3(fwd.x, 0.0, fwd.z).normalized()
	var flat_rt := flat_fwd.cross(Vector3.UP).normalized()
	var vel_flat := Vector3(velocity.x, 0.0, velocity.z)
	speed_fwd = vel_flat.dot(flat_fwd)
	speed_lat = vel_flat.dot(flat_rt)
	var grounded := is_on_floor() if is_player else _rival_on_floor

	# Oil spin-out override
	if oil_spin_timer > 0.0:
		grip = 0.10
		steer = oil_spin_dir * 0.9
		gas *= 0.45

	# Handbrake drifting & Drift Turbo charge!
	if grounded and handbrake and speed_fwd > 9.0 and absf(steer) > 0.12 and oil_spin_timer <= 0.0:
		if not drifting:
			drifting = true
			drift_dir = signf(steer)
			if is_player:
				Yard.did("skid")
		drift_time += d
		drift_charge = minf(1.0, drift_charge + d * (0.58 + 0.35 * absf(steer)))
	else:
		if drifting:
			if drift_charge >= 0.32 and speed_fwd > 8.0:
				var boost_s := lerpf(0.85, 1.65, drift_charge)
				turbo_timer = maxf(turbo_timer, boost_s)
				speed_fwd = minf(speed_fwd + 5.5 + 5.0 * drift_charge, MAX_SPEED_BOOST)
				if is_player:
					Yard.did("slide")
					Yard.treat("drift turbo")
					_notify_hud("DRIFT TURBO!", Color(1.0, 0.72, 0.18))
				Marks.burst(track, global_position - flat_fwd * 1.8 + Vector3(0, 0.4, 0), "sparks", 1.2, Color(1.0, 0.65, 0.15))
			drifting = false
			drift_charge = 0.0
			drift_time = 0.0

	# Steering & Yaw rate (steer > 0 turns RIGHT -> rotation.y decreases; allow low-speed pivot so stopped cars can realign!)
	var speed_turn_k := maxf(0.45 if (gas > 0.05 or brake > 0.05 or absf(steer) > 0.15) else 0.0, clampf(absf(speed_fwd) / 6.0, 0.0, 1.0)) * lerpf(1.0, 0.65, clampf((absf(speed_fwd) - 18.0) / 22.0, 0.0, 1.0))
	var turn_power := 2.45 if not drifting else 2.85
	var rev_sign := -1.0 if speed_fwd < -0.5 else 1.0
	var target_yaw := -steer * turn_power * speed_turn_k * rev_sign
	if drifting:
		target_yaw += -drift_dir * 0.45 * speed_turn_k
	if oil_spin_timer > 0.0:
		target_yaw = oil_spin_dir * 5.2
	if not grounded:
		target_yaw *= 0.25
	yaw_rate = lerpf(yaw_rate, target_yaw, 1.0 - exp(-10.0 * d))
	var new_yaw := wrapf(rotation.y + yaw_rate * d, -PI, PI)
	if is_player:
		rotation.y = new_yaw

	# Recompute local axes after yaw
	flat_fwd = Vector3(-sin(new_yaw), 0.0, -cos(new_yaw))
	flat_rt = Vector3(cos(new_yaw), 0.0, -sin(new_yaw))

	# Longitudinal forces (full trigger gas reaches 100% top speed; rivals respect pace_cap scaled by Yard.hard!)
	var throttle_cap := lerpf(0.82, 1.0, clampf(gas, 0.0, 1.0)) if is_player else pace_cap
	var top_spd := TOP_SPEED * max_spd_k * dmg_k * throttle_cap
	if rocket_timer > 0.0:
		top_spd = minf(TOP_SPEED * dmg_k * pace_cap + ROCKET_ADD, MAX_SPEED_BOOST)
	elif turbo_timer > 0.0:
		top_spd = minf(TOP_SPEED * max_spd_k * dmg_k * pace_cap + TURBO_ADD, MAX_SPEED_BOOST)

	if grounded:
		var accel_k := ACCEL * dmg_k * (1.75 if rocket_timer > 0.0 else (1.35 if turbo_timer > 0.0 else 1.0))
		if gas > 0.05:
			var over := maxf(0.0, speed_fwd - top_spd)
			if over > 0.0:
				speed_fwd -= over * 2.2 * d
			else:
				speed_fwd = minf(top_spd, speed_fwd + gas * accel_k * d)
		elif rocket_timer > 0.0:
			speed_fwd = minf(top_spd, speed_fwd + accel_k * 0.9 * d)
		if brake > 0.05:
			if speed_fwd > 1.2:
				speed_fwd = maxf(0.0, speed_fwd - brake * BRAKE_FORCE * d)
			else:
				speed_fwd = maxf(-REVERSE_SPEED, speed_fwd - brake * ACCEL * 0.85 * d)
		if handbrake and speed_fwd > 4.0:
			speed_fwd = maxf(4.0, speed_fwd - 4.2 * d)
		# Rolling drag
		var drag_rate := COAST_DRAG * surf_drag * (0.25 if gas > 0.1 else 1.0)
		speed_fwd = move_toward(speed_fwd, 0.0, drag_rate * d)
		if speed_fwd > top_spd + 0.5:
			speed_fwd = move_toward(speed_fwd, top_spd, (6.5 + surf_drag * 3.0) * d)

		# Lateral tire grip (drifting lets the tail slide wide!)
		var lat_damp := (11.5 if not drifting else 2.6) * grip
		speed_lat = lerpf(speed_lat, 0.0, 1.0 - exp(-lat_damp * d))
		# Add slight cornering slip while drifting so visual & physical slide match
		if drifting:
			speed_lat = clampf(speed_lat + drift_dir * 7.0 * d, -12.0, 12.0)

	# Combine into world velocity + gravity
	var new_flat := flat_fwd * speed_fwd + flat_rt * speed_lat
	var vy := velocity.y - GRAVITY * d
	if grounded and vy < -0.5:
		vy = -0.5
	# Launch boost off ramp or slightly-lifted drawbridge leaf!
	if grounded and p_surf == "jump" and speed_fwd > 14.0 and p_idx >= track.jump_idx + 1 and p_idx <= track.jump_idx + 3:
		vy = maxf(vy, 7.2 + clampf((speed_fwd - 16.0) * 0.25, 0.0, 4.5))
	elif grounded and p_surf == "bridge" and track.bridge_angle > 0.08 and track.bridge_angle < 0.44 and speed_fwd > 15.0:
		vy = maxf(vy, 6.5 + track.bridge_angle * 12.0)
		if is_player:
			Yard.did("in time")
			Yard.did("long jump")

	velocity = Vector3(new_flat.x, vy, new_flat.z)
	var pre_vel := velocity
	var now_floor := false
	if is_player:
		move_and_slide()
		now_floor = is_on_floor()
		if now_floor:
			_ground_normal = _ground_normal.lerp(get_floor_normal(), 1.0 - exp(-12.0 * d)).normalized()
		# Check wall impacts -> smooth wall-glide alignment, scrape, bounce, damage!
		if get_slide_collision_count() > 0:
			for ci in get_slide_collision_count():
				var col := get_slide_collision(ci)
				var nrm := col.get_normal()
				if nrm.y < 0.48:
					var impact := -pre_vel.dot(nrm)
					# Gently turn buggy nose back along the wall tangent so it glides instead of wedging!
					var wall_tan := Vector3(-nrm.z, 0.0, nrm.x).normalized()
					if wall_tan.dot(flat_fwd) < 0.0:
						wall_tan = -wall_tan
					var tan_yaw := atan2(-wall_tan.x, -wall_tan.z)
					rotation.y = lerp_angle(rotation.y, tan_yaw, clampf(d * 7.5, 0.0, 0.45))
					if absf(speed_fwd) < 4.5 and gas > 0.2:
						velocity += wall_tan * 3.0 + nrm * 1.2
					if impact > 6.5:
						velocity += nrm * minf(impact * 0.42, 6.5)
						Marks.burst(track, col.get_position(), "sparks", 0.9)
						if impact > 11.5:
							var dmg := clampf((impact - 10.5) * 0.011, 0.04, 0.17)
							take_damage(dmg, "wall crash")
	else:
		# Fast analytic track-surface & wall physics for rivals (single Transform write!)
		var np := position + velocity * d
		var floor_y: float = p_pos.y
		if p_in_pit:
			floor_y = track.pit_bay_pos.y
		elif p_in_sc:
			floor_y = p_pos.y
		elif p_in_bypass:
			floor_y = float(track.bridge_center.y) - 0.8
		elif p_surf == "bridge":
			floor_y = float(track.bridge_center.y) + 0.05 if track.bridge_passable() else float(track.bridge_center.y) - 4.2
		if np.y <= floor_y + 0.12 and velocity.y <= 0.5:
			np.y = floor_y
			velocity.y = 0.0
			now_floor = true
			_ground_normal = p_up
		else:
			now_floor = false
		_rival_on_floor = now_floor
		if not p_in_pit and not p_in_sc and not p_in_bypass:
			var max_lat: float = p_half_w + 2.4
			var r_lat: float = (np - p_pos).dot(p_right)
			if absf(r_lat) > max_lat:
				var sign_l := signf(r_lat)
				np -= p_right * (r_lat - sign_l * max_lat)
				var nrm := -p_right * sign_l
				var impact := -pre_vel.dot(nrm)
				if impact > 5.0:
					velocity += nrm * minf(impact * 1.1, 9.0)
					if impact > 11.5:
						take_damage(clampf((impact - 10.5) * 0.010, 0.04, 0.14), "wall crash")
		# Single combined transform write for rivals (half as many transform propagations!)
		transform = Transform3D(Basis(Vector3.UP, new_yaw), np)

	if now_floor:
		if airborne:
			if air_time > 0.55:
				_squish = minf(0.45, air_time * 0.35)
				Marks.burst(track, global_position, "dust", 1.3)
				if is_player:
					if air_time > 0.85:
						Yard.did("hard landing")
					Yard.did("bounce")
			airborne = false
			air_time = 0.0
	else:
		airborne = true
		air_time += d

	# Check buggy-vs-buggy bumping, loose props & pickups (20 Hz for loose/pickups -> huge CPU savings, zero missed hits!)
	_handle_buggy_collisions(all_buggies)
	if _sub_tick == 0:
		_handle_loose_props()
		_handle_pickups_and_oil()
	# Update race progress, laps, wrong-way, water/kill-height recovery
	_update_race_progress(d, race_clock, total_laps)
	_vis_gas = gas
	_vis_brake = brake
	_vis_hb = handbrake
	_prev_speed = speed_fwd


func _process(d: float) -> void:
	if not seen or not is_instance_valid(_chassis) or not is_instance_valid(track):
		return
	if not is_player and is_instance_valid(Yard.me) and position.distance_squared_to(Yard.me.position) > 3600.0:
		return
	_update_visuals(d, _vis_gas, _vis_brake, _vis_hb)


func _handle_buggy_collisions(all_buggies: Array) -> void:
	var my_pos := position
	for other in all_buggies:
		if other == self or other.respawn_timer > 0.0:
			continue
		var diff: Vector3 = my_pos - other.position
		diff.y = 0.0
		var d2 := diff.x * diff.x + diff.z * diff.z
		if d2 > 0.00001 and d2 < 5.0625:  # 2.25^2
			var dist := sqrt(d2)
			var nrm := diff / dist
			var pen := 2.25 - dist
			position += nrm * (pen * 0.52)
			other.position -= nrm * (pen * 0.52)
			my_pos = position
			var rel_v: Vector3 = velocity - other.velocity
			var closing := -rel_v.dot(nrm)
			if closing > 0.5:
				var push := clampf(closing * 0.72 + 2.5, 2.5, 11.0)
				if shield_timer > 0.0 and other.shield_timer <= 0.0:
					other.velocity -= nrm * (push * 1.7)
					other.take_damage(0.11, "shield bash")
					if is_player:
						Yard.did("block")
						Yard.did("hit")
				elif other.shield_timer > 0.0 and shield_timer <= 0.0:
					velocity += nrm * (push * 1.6)
					take_damage(0.10, "rammed shield")
				else:
					velocity += nrm * (push * 0.65)
					other.velocity -= nrm * (push * 0.65)
					if closing > 6.5 and bump_cd <= 0.0:
						bump_cd = 0.45
						var dmg := clampf((closing - 5.5) * 0.011, 0.04, 0.13)
						take_damage(dmg, "bumped by " + other.racer_name)
						other.take_damage(dmg * 0.85, "bumped by " + racer_name)
						if is_player:
							Yard.did("hit")
							Yard.did("push")
							if closing > 9.0:
								Yard.did("knocked back")
						Marks.burst(track, 0.5 * (my_pos + other.position) + Vector3(0, 0.7, 0), "sparks", 1.1)


func _handle_loose_props() -> void:
	var spd2 := velocity.x * velocity.x + velocity.z * velocity.z
	if spd2 < 4.0:
		return
	var spd := sqrt(spd2)
	var my_pos := position
	for rb: RigidBody3D in track.loose_props:
		var rpos := rb.position
		var dx := rpos.x - my_pos.x
		var dz := rpos.z - my_pos.z
		if dx * dx + dz * dz < 2.89 and absf(rpos.y - my_pos.y) < 2.0:  # 1.7 m radius
			var kind: String = rb.get_meta("loose_kind", "cone")
			var dir := Vector3(dx, 0.0, dz).normalized()
			if dir.length_squared() < 0.01:
				dir = Vector3(velocity.x, 0.0, velocity.z).normalized()
			rb.sleeping = false
			var mult := 24.0 if kind == "cone" else (48.0 if kind == "barrel" else 65.0)
			rb.apply_central_impulse(dir * (spd * mult * 0.06) + Vector3(0, spd * mult * 0.035, 0))
			rb.apply_torque_impulse(Vector3(dir.z, 0.5, -dir.x) * spd * 1.4)
			if kind == "crate":
				if rocket_timer <= 0.0 and shield_timer <= 0.0:
					velocity.x *= 0.92
					velocity.z *= 0.92
				Marks.burst(track, rpos, "dust", 0.9, Color(0.75, 0.58, 0.36))
				if is_player:
					Yard.did("break")
					Yard.did("topple")
					Yard.did("hidden way")
			else:
				if is_player:
					Yard.did("topple")


func _handle_pickups_and_oil() -> void:
	var my_pos := position
	for p in track.pickups:
		if not p.active:
			continue
		if my_pos.distance_squared_to(p.pos) < 6.76:
			p.active = false
			p.respawn = 12.0
			if is_instance_valid(p.node):
				p.node.visible = false
			var moving_fast := absf(speed_fwd) > 4.0
			if p.kind == "repair" and health < 0.58:
				_apply_repair()
			elif held_pickup == "":
				held_pickup = p.kind
				if is_player:
					if moving_fast:
						Yard.treat("pickup")
					_notify_hud("GOT " + p.kind.to_upper() + "! [X]", track.PICKUP_MODELS[p.kind][2])
			elif p.kind == "repair":
				_apply_repair()
			else:
				held_pickup = p.kind
				if is_player:
					if moving_fast:
						Yard.treat("pickup")
					_notify_hud("GOT " + p.kind.to_upper() + "! [X]", track.PICKUP_MODELS[p.kind][2])
			Marks.burst(track, p.pos + Vector3(0, 0.6, 0), "stars", 0.9, track.PICKUP_MODELS[p.kind][2])

	for o in track.oil_slicks:
		if o.owner == self and o.ttl > 14.5:
			continue
		if my_pos.distance_squared_to(o.pos) < o.radius * o.radius:
			if shield_timer > 0.0:
				if is_player:
					Yard.did("block")
				continue
			if oil_spin_timer <= 0.0:
				oil_spin_timer = 1.25
				oil_spin_dir = 1.0 if ((racer_id + int(o.ttl * 10.0)) % 2 == 0) else -1.0
				speed_fwd *= 0.68
				take_damage(0.06, "oil slick")
				Marks.burst(track, my_pos + Vector3(0, 0.2, 0), "splash", 1.1, Color(0.08, 0.08, 0.12))
				if is_instance_valid(o.owner) and o.owner.is_player and not is_player:
					Yard.did("outplay")
					Yard.did("shake off")
					Yard.treat("rival hit oil")
				if is_player:
					_notify_hud("OIL SLICK!", Color(0.95, 0.65, 0.2))


func _activate_pickup(all_buggies: Array) -> void:
	var item := held_pickup
	held_pickup = ""
	if is_player:
		Yard.did("ration")
	match item:
		"rocket":
			rocket_timer = 2.25
			speed_fwd = maxf(speed_fwd + 8.0, TOP_SPEED + 6.0)
			Marks.burst(track, global_position + Vector3(0, 0.5, 0), "sparks", 1.5, Color(1.0, 0.4, 0.1))
			if is_player:
				_notify_hud("ROCKET BOOST!", Color(1.0, 0.35, 0.12))
		"shield":
			shield_timer = 5.2
			Marks.wave(track, global_position + Vector3(0, 0.4, 0), 4.0, 0.45, Color(0.22, 0.82, 1.0), 0.7)
			if is_player:
				_notify_hud("SHIELD UP!", Color(0.22, 0.82, 1.0))
		"oil":
			var behind := global_position + global_basis.z * 2.8
			behind.y = global_position.y
			track.spawn_oil_slick(behind, self)
			if is_player:
				_notify_hud("OIL DROPPED!", Color(0.90, 0.62, 0.16))
				for other in all_buggies:
					if other != self and global_position.distance_to(other.global_position) < 16.0:
						Yard.did("chased")
						break
		"repair":
			_apply_repair()


func _apply_repair() -> void:
	var was_hurt := health < 0.72
	health = minf(1.0, health + 0.52)
	if is_player:
		Yard.heal(0.52, "repair wrench")
		if was_hurt:
			Yard.did("heal in danger")
		_notify_hud("BUGGY REPAIRED!", Color(0.24, 0.95, 0.45))
	Marks.burst(track, global_position + Vector3(0, 0.7, 0), "stars", 1.1, Color(0.24, 0.95, 0.45))


func take_damage(share: float, why: String) -> void:
	if damage_cd > 0.0 or respawn_timer > 0.0 or shield_timer > 0.0:
		return
	damage_cd = 0.35
	health = maxf(0.0, health - share)
	if is_player:
		Yard.hurt(share, why)
	if seen and is_instance_valid(_body_model):
		Marks.flash(_body_model)
	# Auto-save with held Repair Wrench if about to wreck!
	if health <= 0.02 and held_pickup == "repair":
		held_pickup = ""
		_apply_repair()
		return
	if health <= 0.0:
		_trigger_wreck(why)


func _trigger_wreck(why: String) -> void:
	wrecks_this_race += 1
	respawn_timer = 0.9
	velocity = Vector3.ZERO
	Marks.burst(track, global_position + Vector3(0, 0.6, 0), "smoke", 1.8, Color(0.22, 0.22, 0.25))
	Marks.burst(track, global_position + Vector3(0, 0.6, 0), "sparks", 1.8, Color(1.0, 0.5, 0.1))
	if is_player:
		Yard.died(why)
		_notify_hud("WRECKED! TOWING BACK...", Color(1.0, 0.2, 0.18))


func _finish_respawn() -> void:
	health = 1.0
	if is_player:
		Yard.health = 1.0
	global_position = last_safe_pos + Vector3(0, 0.6, 0)
	rotation = Vector3(0, last_safe_yaw, 0)
	velocity = Vector3.ZERO
	speed_fwd = 0.0
	speed_lat = 0.0
	yaw_rate = 0.0
	drifting = false
	drift_charge = 0.0
	oil_spin_timer = 0.0
	shield_timer = 1.5


func _update_race_progress(_d: float, race_clock: float, total_laps: int) -> void:
	# Check river / gorge fall or kill-height
	var fell_in_river: bool = p_surf == "bridge" and position.y < float(track.bridge_center.y) - 2.3 and not p_in_bypass
	if position.y < float(track.arena_origin.y) - 16.0 or fell_in_river:
		Marks.burst(track, position, "splash", 1.5, Color(0.55, 0.80, 1.0))
		take_damage(0.28, "fell off bridge")
		if respawn_timer <= 0.0:
			var pre: Dictionary = track.sample_at_s(float(track.bridge_center_s) - 22.0)
			last_safe_pos = pre.pos
			last_safe_yaw = atan2(-pre.fwd.x, -pre.fwd.z)
			respawn_timer = 0.65
		return

	# Soft outer off-track rescue: if player ever gets flung outside containment walls (not in pit/shortcut/bypass), tow cleanly back onto road!
	if is_player and not p_in_pit and not p_in_sc and not p_in_bypass and absf(p_lat) > p_half_w + 10.5:
		last_safe_pos = p_pos
		last_safe_yaw = atan2(-p_fwd.x, -p_fwd.z)
		respawn_timer = 0.45
		_notify_hud("OFF TRACK - RESETTING!", Color(1.0, 0.72, 0.20))
		return

	# Track safe respawn checkpoint on solid road (not on opening bridge or mid-air)
	var on_ground := is_on_floor() if is_player else _rival_on_floor
	if on_ground and p_on_road and p_surf not in ["bridge", "jump"]:
		last_safe_pos = p_pos
		last_safe_yaw = atan2(-p_fwd.x, -p_fwd.z)

	# Detect shortcut & bridge pieces of play
	if is_player:
		if p_in_sc and used_shortcut_lap < lap:
			var first_sc := used_shortcut_lap < 0
			used_shortcut_lap = lap
			Yard.did("short cut")
			Yard.did("narrow way")
			Yard.did("choose the way")
			Yard.treat("shortcut")
			if not first_sc:
				Yard.did("come back with it")
			_notify_hud("SHORTCUT!", Color(0.35, 0.95, 0.65))
		if p_in_bypass and not on_bypass_last:
			Yard.did("choose the way")
		on_bypass_last = p_in_bypass
		var on_br: bool = p_surf == "bridge" and is_on_floor()
		if on_br and not on_bridge_last:
			Yard.did("moving platform")
			Yard.did("narrow way")
		on_bridge_last = on_br

	# Wrong-way indicator
	var fwd := -basis.z
	wrong_way = speed_fwd > 2.5 and Vector2(fwd.x, fwd.z).normalized().dot(Vector2(p_fwd.x, p_fwd.z).normalized()) < -0.45

	# Robust lap counting with half-lap gate (prevents reversing across start/finish!)
	var new_s: float = p_s
	if track_s < 0.0:
		# Still in pre-start grid zone behind line
		if new_s < track.total_len * 0.25:
			track_s = new_s
			max_lap_s = new_s
		else:
			track_s = new_s - track.total_len
	else:
		if track_s > track.total_len * 0.72 and new_s < track.total_len * 0.25 and max_lap_s > track.total_len * 0.60:
			lap += 1
			track_s = new_s
			max_lap_s = new_s
			if is_player:
				Yard.did("checkpoint")
			if lap >= total_laps and not finished:
				finished = true
				finish_time = race_clock
		else:
			# Guard against accidental backward wrap across finish line
			if track_s < track.total_len * 0.20 and new_s > track.total_len * 0.78:
				pass
			else:
				track_s = new_s
				max_lap_s = maxf(max_lap_s, new_s)

	total_progress = float(lap) * track.total_len + track_s


func _update_visuals(d: float, gas: float, brake: float, handbrake: bool) -> void:
	if not seen or not is_instance_valid(_chassis):
		return
	var accel_g := clampf((speed_fwd - _prev_speed) / maxf(d, 0.01) * 0.004, -0.10, 0.10)
	var target_pitch := -accel_g - (0.05 if rocket_timer > 0.0 else 0.0) + (0.04 if brake > 0.2 else 0.0)
	var target_roll := clampf(yaw_rate * speed_fwd * 0.0024, -0.15, 0.15)
	var target_drift_yaw := -drift_dir * (0.28 + 0.14 * drift_charge) if drifting else 0.0
	_pitch_vis = lerpf(_pitch_vis, target_pitch, 1.0 - exp(-10.0 * d))
	_roll_vis = lerpf(_roll_vis, target_roll, 1.0 - exp(-10.0 * d))
	_drift_vis_yaw = lerpf(_drift_vis_yaw, target_drift_yaw, 1.0 - exp(-9.0 * d))
	_squish = move_toward(_squish, 0.0, d * 1.4)

	# Align chassis smoothly to ground normal + suspension lean
	var local_n := global_basis.inverse() * _ground_normal
	var g_pitch := clampf(atan2(local_n.z, maxf(local_n.y, 0.2)), -0.35, 0.35)
	var g_roll := clampf(-atan2(local_n.x, maxf(local_n.y, 0.2)), -0.25, 0.25)
	_chassis.rotation = Vector3(g_pitch + _pitch_vis, _drift_vis_yaw, g_roll + _roll_vis)
	_chassis.position.y = -_squish * 0.22

	# Exhaust boost flames
	var boosting := rocket_timer > 0.0 or turbo_timer > 0.0
	for fm: MeshInstance3D in _flames:
		fm.visible = boosting
		if boosting:
			var sc := 1.45 if rocket_timer > 0.0 else 0.95
			fm.scale = Vector3(sc, sc * (0.85 + 0.25 * sin(float(Engine.get_physics_frames()) * 0.9)), sc)

	# Brake lights
	var braking := brake > 0.2 or handbrake
	for bm: StandardMaterial3D in _tail_mats:
		bm.emission_energy_multiplier = 3.2 if braking else 0.4

	# Shield dome
	if is_instance_valid(_shield_mesh):
		_shield_mesh.visible = shield_timer > 0.0

	# Tire dust, mud splashes, drift sparks & hood damage smoke (player + close rivals only, lightweight interval!)
	_fx_timer -= d
	if _fx_timer <= 0.0:
		_fx_timer = 0.22 if is_player else 0.45
		var back := global_position + global_basis.z * 1.6 + Vector3(0, 0.15, 0)
		if (is_on_floor() if is_player else _rival_on_floor) and absf(speed_fwd) > 9.0:
			if drifting:
				var spark_c := Color(0.35, 0.75, 1.0) if drift_charge < 0.45 else (Color(1.0, 0.65, 0.15) if drift_charge < 0.85 else Color(1.0, 0.25, 0.85))
				Marks.burst(track, back, "sparks", 0.55, spark_c)
			elif p_surf == "mud":
				Marks.burst(track, back, "splash", 0.6, Color(0.32, 0.22, 0.12))
			elif is_player and (track.biome != "town" or not p_on_road):
				Marks.burst(track, back, "dust", 0.55)
		if health < 0.55:
			var hood := global_position - global_basis.z * 1.2 + Vector3(0, 0.95, 0)
			var sm_col := Color(0.55, 0.55, 0.58, 0.55) if health > 0.35 else Color(0.16, 0.15, 0.15, 0.8)
			Marks.burst(track, hood, "smoke", 0.65 if health > 0.35 else 0.95, sm_col)


func _notify_hud(msg: String, col: Color) -> void:
	if _hud_cb.is_valid():
		_hud_cb.call(msg, col)
