extends CharacterBody3D
## LEG 1 VEHICLE: Three-husky dog sled with anisotropic runner grip, ice drift, slope gravity, brake claw, mush surge, and wolf flares.

const Marks := preload("res://kit/marks.gd")
const Make := preload("res://kit/items_make.gd")
const Look := preload("res://kit/look.gd")

signal dismount_requested
signal flare_fired(at: Vector3, dir: Vector3)

var active := false
var heading := 0.0
var yaw_vel := 0.0
var dog_yaw := 0.0
var dog_stamina := 1.0
var on_ice := false
var load_heavy := false
var flares_left := 4
var safe_timer := 0.0
var skid_time := 0.0
var ride_time := 0.0
var flare_cool := 0.0
var hit_grace := 0.0
var mount_grace := 0.0
var med_loaded := false
var cam_ref: Camera3D
var place_ref: Node
var game_ref: Node

# Visual nodes
var hull: Node3D
var rider_vis: Node3D
var cargo_med_vis: Node3D
var cargo_warm_vis: Node3D
var dogs := []  # Array of {node, base_pos, phase}
var traces := []  # harness rope meshes
var brake_claw: Node3D
var _clock := 0.0
var _last_clip := ""


func setup(at: Vector3, yaw_: float, place_, cam_, game_) -> void:
	position = at
	heading = yaw_
	rotation.y = yaw_
	place_ref = place_
	cam_ref = cam_
	game_ref = game_
	collision_layer = 2
	collision_mask = 1 | 4 | 8
	floor_max_angle = deg_to_rad(46)
	floor_snap_length = 0.65
	wall_min_slide_angle = 0.0
	add_to_group("player")
	add_to_group("sled")

	# Smooth glancing cylinder collider so the sled never snags a corner on poles, rocks, or pine trunks!
	var col := CollisionShape3D.new()
	var cyl := CylinderShape3D.new()
	cyl.radius = 0.68
	cyl.height = 1.15
	col.shape = cyl
	col.position = Vector3(0, 0.58, 0.0)
	add_child(col)

	Yard.thing(self, "dog sled", {"good": true, "use": true, "size": Vector3(1.4, 1.3, 4.8)})
	if Marks.seen:
		_build_visual()


func _build_visual() -> void:
	hull = Node3D.new()
	add_child(hull)

	var m := Make.new()
	# Curved steel-shod runners
	m.color = Color("3a424d")
	for sx in [-0.46, 0.46]:
		m.box("metal", Vector3(sx, 0.05, 0.15), Vector3(0.08, 0.07, 2.45), 0.015)
		m.tube("wood", Vector3(sx, 0.08, -1.05), Vector3(sx, 0.48, -1.55), 0.045, 8)
		m.tube("wood", Vector3(sx, 0.48, -1.55), Vector3(sx, 0.56, -1.25), 0.04, 8)
		# Runner uprights
		for sz in [-0.85, -0.15, 0.55, 1.15]:
			m.tube("wood", Vector3(sx, 0.08, sz), Vector3(sx, 0.36, sz), 0.032, 6)
	# Cross-bars & wooden slatted sled basket
	m.color = Color("7b4c28")
	for sz in [-0.9, -0.2, 0.5, 1.15]:
		m.box("wood", Vector3(0, 0.35, sz), Vector3(0.98, 0.06, 0.1), 0.01)
	for i in 5:
		var sx := -0.36 + i * 0.18
		m.box("wood", Vector3(sx, 0.40, 0.0), Vector3(0.12, 0.04, 2.05), 0.01)
	# Side rails & curved brush bow
	m.color = Color("62391c")
	for sx in [-0.46, 0.46]:
		m.tube("wood", Vector3(sx, 0.68, -1.05), Vector3(sx, 0.68, 1.05), 0.032, 8)
		m.tube("wood", Vector3(sx, 0.38, -0.95), Vector3(sx, 0.68, -1.05), 0.028, 6)
		m.tube("wood", Vector3(sx, 0.38, 0.95), Vector3(sx, 1.18, 1.18), 0.034, 8)
	# Rear handle bar & canvas cargo bag
	m.color = Color("8c5830")
	m.tube("wood", Vector3(-0.46, 1.16, 1.18), Vector3(0.46, 1.16, 1.18), 0.034, 8)
	m.color = Color("9c3228")
	m.box("cloth", Vector3(0, 0.58, -0.18), Vector3(0.76, 0.34, 1.15), 0.05)
	m.color = Color("d8b878")
	for sz in [-0.55, 0.18]:
		m.box("cloth", Vector3(0, 0.60, sz), Vector3(0.80, 0.08, 0.08), 0.015)
	# Front brass sled lantern
	m.color = Color("e8b240")
	m.box("glow", Vector3(0, 0.78, -1.16), Vector3(0.14, 0.2, 0.14), 0.02)
	hull.add_child(m.node())

	# Warm lantern light on sled bow
	var l := OmniLight3D.new()
	l.light_color = Color(1.0, 0.78, 0.42)
	l.light_energy = 1.6
	l.omni_range = 8.5
	l.position = Vector3(0, 0.95, -1.4)
	hull.add_child(l)

	# Snow brake claw behind rear bar
	brake_claw = Node3D.new()
	brake_claw.position = Vector3(0, 0.35, 1.25)
	var bm := Make.new()
	bm.color = Color("2e343e")
	bm.box("metal", Vector3(0, -0.12, 0.08), Vector3(0.56, 0.06, 0.24), 0.01)
	for sx in [-0.22, 0.0, 0.22]:
		bm.tube("metal", Vector3(sx, -0.14, 0.16), Vector3(sx, -0.32, 0.24), 0.02, 5)
	brake_claw.add_child(bm.node())
	hull.add_child(brake_claw)

	# Visual indicators for loaded medicine case and warm-pack gear
	cargo_med_vis = Lib.make("survival/firstaidkit_hard", 0.42)
	if cargo_med_vis:
		cargo_med_vis.position = Vector3(0.0, 0.76, -0.25)
		cargo_med_vis.rotation.y = PI * 0.5
		cargo_med_vis.visible = false
		hull.add_child(cargo_med_vis)

	cargo_warm_vis = Lib.make("survival/backpack", 0.52)
	if cargo_warm_vis:
		cargo_warm_vis.position = Vector3(0.0, 0.72, 0.32)
		cargo_warm_vis.visible = false
		hull.add_child(cargo_warm_vis)

	# Rider standing on back runners (visible only while driving)
	rider_vis = Lib.make("people/ranger_man", 1.72)
	if rider_vis:
		rider_vis.position = Vector3(0.0, 0.12, 1.38)
		rider_vis.visible = false
		hull.add_child(rider_vis)
		Lib.play(rider_vis, "idle", 0.1, 1.0)

	# Three animated huskies pulling ahead in classic Alaskan fan/tandem team
	var dog_offsets := [
		Vector3(0.0, 0.0, -4.35),    # Lead husky
		Vector3(-0.62, 0.0, -2.95),  # Left wheel husky
		Vector3(0.62, 0.0, -2.95),   # Right wheel husky
	]
	for i in dog_offsets.size():
		var d_root := Node3D.new()
		d_root.position = dog_offsets[i]
		var dog := Lib.make("ultimate_animated_animals/husky", 0.88 if i == 0 else 0.84)
		if dog:
			d_root.add_child(dog)
			Lib.play(dog, "idle", 0.1, 1.0)
		add_child(d_root)
		dogs.append({"root": d_root, "model": dog, "base": dog_offsets[i]})

	# Taut harness traces from sled bow to the three dogs
	var tm := Make.new()
	tm.color = Color("5c422a")
	tm.tube("cloth", Vector3(0, 0.45, -1.45), Vector3(0, 0.52, -4.15), 0.022, 5)
	tm.tube("cloth", Vector3(-0.22, 0.45, -1.45), Vector3(-0.58, 0.50, -2.85), 0.02, 5)
	tm.tube("cloth", Vector3(0.22, 0.45, -1.45), Vector3(0.58, 0.50, -2.85), 0.02, 5)
	tm.tube("cloth", Vector3(-0.55, 0.50, -2.95), Vector3(0, 0.52, -4.05), 0.018, 5)
	tm.tube("cloth", Vector3(0.55, 0.50, -2.95), Vector3(0, 0.52, -4.05), 0.018, 5)
	var trace_node := tm.node()
	trace_node.name = "Traces"
	add_child(trace_node)


func set_medicine_loaded(yes: bool) -> void:
	med_loaded = yes
	if is_instance_valid(cargo_med_vis):
		cargo_med_vis.visible = yes


func set_load_heavy(heavy: bool) -> void:
	load_heavy = heavy
	flares_left = 5 if heavy else 4
	if is_instance_valid(cargo_warm_vis):
		cargo_warm_vis.visible = heavy


func mount() -> void:
	active = true
	hit_grace = 0.6
	mount_grace = 0.75
	if is_instance_valid(rider_vis):
		rider_vis.visible = true
	Yard.me = self
	Yard.tall = 1.65
	Yard.did("ride")


func dismount() -> Vector3:
	active = false
	velocity = Vector3.ZERO
	yaw_vel = 0.0
	if is_instance_valid(rider_vis):
		rider_vis.visible = false
	var side := global_basis.x * 1.45
	return global_position + side + Vector3(0, 0.25, 0)


func put(at: Vector3, yaw_: float) -> void:
	global_position = at
	heading = yaw_
	rotation.y = yaw_
	velocity = Vector3.ZERO
	yaw_vel = 0.0
	dog_yaw = 0.0
	dog_stamina = 1.0
	reset_physics_interpolation()


func take_hit(share: float, from = null, why := "attacked on the sled", push := 4.0) -> bool:
	if not active or hit_grace > 0.0:
		return false
	hit_grace = 0.9
	var mult := 0.72 if load_heavy else 1.0
	Yard.hurt(share * mult, why)
	if is_instance_valid(cam_ref) and cam_ref.has_method("shake"):
		cam_ref.shake(0.35)
	if from is Node3D:
		var away: Vector3 = global_position - from.global_position
		away.y = 0.0
		if away.length() > 0.1:
			velocity += away.normalized() * push * 0.45
	if Yard.health <= 0.0 and is_instance_valid(game_ref) and game_ref.has_method("player_died"):
		game_ref.player_died(why)
	return true


func _physics_process(d: float) -> void:
	_clock += d
	hit_grace = maxf(0.0, hit_grace - d)
	mount_grace = maxf(0.0, mount_grace - d)
	flare_cool = maxf(0.0, flare_cool - d)

	if not active:
		if is_on_floor() and velocity.length_squared() < 0.02:
			_update_visuals(d, 0.0, false)
			return
		velocity.x = move_toward(velocity.x, 0.0, 14.0 * d)
		velocity.z = move_toward(velocity.z, 0.0, 14.0 * d)
		velocity.y = maxf(velocity.y - 24.0 * d, -20.0)
		move_and_slide()
		_update_visuals(d, 0.0, false)
		return

	# Check ground zone (frozen lake ice vs snow)
	on_ice = false
	if is_instance_valid(place_ref) and place_ref.has_method("zone_at"):
		var z: Dictionary = place_ref.zone_at(global_position + Vector3(0, 0.3, 0))
		if z.get("kind", "") == "ice":
			on_ice = true

	# Camera-relative desired heading (true dog-team turning radius + anisotropic runners!)
	var stick := Input.get_vector("left", "right", "forward", "back")
	var cam := get_viewport().get_camera_3d()
	var wish := Vector3.ZERO
	if stick.length() > 0.08:
		var basis_y := cam.global_basis.z if cam else global_basis.z
		var f := Vector3(-basis_y.x, 0.0, -basis_y.z)
		if f.length_squared() < 0.001:
			f = Vector3(-sin(heading), 0.0, -cos(heading))
		f = f.normalized()
		var r := Vector3(-f.z, 0.0, f.x)
		wish = (r * stick.x - f * stick.y).limit_length(1.0)

	var fwd := Vector3(-sin(heading), 0.0, -cos(heading))
	var right := Vector3(cos(heading), 0.0, -sin(heading))
	var braking := Input.is_action_pressed("zl")
	var mushing := Input.is_action_pressed("r") and dog_stamina > 0.08
	if mushing and wish.length() > 0.2:
		dog_stamina = maxf(0.0, dog_stamina - d * 0.26)
	else:
		dog_stamina = minf(1.0, dog_stamina + d * 0.18)

	var steer := 0.0
	var pull := 0.0
	var reversing := false
	if wish.length() > 0.1:
		var want_yaw := atan2(-wish.x, -wish.z)
		var err := wrapf(want_yaw - heading, -PI, PI)
		steer = clampf(err * 1.45, -1.0, 1.0)
		var align := cos(err)
		if align < -0.85 and Vector2(velocity.x, velocity.z).length() < 1.8:
			reversing = true
		else:
			pull = wish.length() * (0.48 + 0.52 * maxf(0.0, align))

	# Dog team turns first, sled runners carve after them (crisp low-speed pivot if nearly stopped so sled never wedges!)
	var cur_spd := Vector2(velocity.x, velocity.z).length()
	var max_turn := (2.65 if cur_spd < 2.0 else (1.85 if on_ice else 2.35))
	var target_yaw_vel := steer * max_turn * (0.75 if load_heavy else 1.0)
	yaw_vel = move_toward(yaw_vel, target_yaw_vel, (4.8 if on_ice else 8.5) * d)
	heading = wrapf(heading + yaw_vel * d, -PI, PI)
	rotation.y = heading
	dog_yaw = lerpf(dog_yaw, clampf(steer * 0.42, -0.45, 0.45), minf(1.0, 8.0 * d))

	# Anisotropic runner physics: fast forward glide, strong carve on snow, wide drift on lake ice
	fwd = Vector3(-sin(heading), 0.0, -cos(heading))
	right = Vector3(cos(heading), 0.0, -sin(heading))
	var flat := Vector3(velocity.x, 0.0, velocity.z)
	var v_fwd := flat.dot(fwd)
	var v_side := flat.dot(right)

	var top_spd := (9.6 if load_heavy else 11.2) * (1.26 if mushing else 1.0) * (1.14 if on_ice else 1.0)
	var accel := (9.5 if load_heavy else 11.8) * (1.35 if mushing else 1.0)
	if braking:
		v_fwd = move_toward(v_fwd, 0.0, (7.5 if on_ice else 19.0) * d)
	elif reversing:
		v_fwd = move_toward(v_fwd, -3.2, 10.0 * d)
	elif pull > 0.05:
		if v_fwd < top_spd:
			v_fwd = minf(top_spd, v_fwd + pull * accel * d)
		else:
			v_fwd = move_toward(v_fwd, top_spd, (0.8 if on_ice else 3.0) * d)
	else:
		v_fwd = move_toward(v_fwd, 0.0, (0.85 if on_ice else 3.6) * d)

	# Lateral runner grip: tight on snow, loose drifting slide on frozen lake ice!
	var lat_grip := (1.15 if load_heavy else 1.45) if on_ice else 6.2
	if braking and not on_ice:
		lat_grip *= 1.4
	v_side = move_toward(v_side, 0.0, lat_grip * d)

	var new_flat := fwd * v_fwd + right * v_side

	# Real slope gravity: downhill accelerates sled, uphill pulls back
	if is_on_floor():
		var fn := get_floor_normal()
		var slope_push := Vector3(fn.x, 0.0, fn.z) * 18.0
		new_flat += slope_push * d

	velocity.x = new_flat.x
	velocity.z = new_flat.z

	# Runner hop over bumps / cracks
	if Input.is_action_just_pressed("a") and is_on_floor():
		velocity.y = 6.2
		Marks.burst(get_parent(), global_position, "dust", 0.7, Color(0.95, 0.98, 1.0))

	# Gravity
	velocity.y = maxf(velocity.y - 24.0 * d, -28.0)

	# Move and collide (shoving loose RigidBody3D props cleanly!)
	var pre_vel := velocity
	move_and_slide()
	for i in get_slide_collision_count():
		var c := get_slide_collision(i)
		var b := c.get_collider()
		if b is RigidBody3D and not b.freeze:
			var push_dir := Vector3(pre_vel.x, 0.0, pre_vel.z)
			if push_dir.length() > 1.0:
				b.sleeping = false
				b.apply_central_impulse(push_dir.normalized() * 140.0 + Vector3(0, 45.0, 0))
				Yard.did("push")

	# Track play pieces: skid / slide on ice or hard turns
	if absf(v_side) > 2.0 and is_on_floor():
		skid_time += d
		if skid_time > 0.25:
			skid_time = 0.0
			Yard.did("skid")
			if on_ice:
				Yard.did("slide")
			Marks.burst(get_parent(), global_position + Vector3(0, 0.1, 0.5), "dust", 0.65, Color(0.92, 0.97, 1.0))
	else:
		skid_time = maxf(0.0, skid_time - d)

	# Wolf-warding flare throw on B
	if Input.is_action_just_pressed("b") and flare_cool <= 0.0 and flares_left > 0:
		flares_left -= 1
		flare_cool = 0.9
		_throw_flare(fwd)

	# Request dismount on X (only when slowed down after mount_grace, and near Hut 2 or a fire/stop so accidental taps never strand!)
	if Input.is_action_just_pressed("x") and mount_grace <= 0.0 and Vector2(velocity.x, velocity.z).length() < 1.8:
		dismount_requested.emit()

	# Smooth camera drift behind sled when right stick idle
	if is_instance_valid(cam_ref) and "yaw" in cam_ref and "_still" in cam_ref:
		if cam_ref._still > 0.35 and Vector2(velocity.x, velocity.z).length() > 1.5:
			var vel_yaw := atan2(-velocity.x, -velocity.z)
			cam_ref.yaw = lerp_angle(cam_ref.yaw, vel_yaw, minf(1.0, 2.4 * d))

	# Fall-out-of-world guard
	if global_position.y < -25.0 and is_instance_valid(game_ref) and game_ref.has_method("player_died"):
		game_ref.player_died("plunged off the icy slope")

	_update_visuals(d, v_fwd, braking)


func _throw_flare(fwd: Vector3) -> void:
	var at := global_position + Vector3(0, 1.1, 0) + fwd * 1.4
	Marks.burst(get_parent(), at, "sparks", 2.0, Color(1.0, 0.35, 0.15))
	Marks.wave(get_parent(), global_position + Vector3(0, 0.2, 0), 8.5, 0.55, Color(1.0, 0.45, 0.15), 0.7)
	Yard.did("throw at")
	Yard.did("light")
	var hit_any := false
	for f in get_tree().get_nodes_in_group("fighter"):
		if is_instance_valid(f) and f != self and f.global_position.distance_to(global_position) < 11.0:
			if f.has_method("take_hit"):
				f.take_hit(0.75, self, "scared by flare", 10.0)
				hit_any = true
			if f.has_method("burn"):
				f.burn(2.5)
				Yard.did("burn")
	if hit_any:
		Yard.did("shake off")
	flare_fired.emit(at, fwd)


func _update_visuals(d: float, v_fwd: float, braking: bool) -> void:
	if not Marks.seen or hull == null:
		return
	var spd := Vector2(velocity.x, velocity.z).length()
	var tilt_x := 0.0
	var tilt_z := clampf(-yaw_vel * 0.14, -0.25, 0.25)
	if is_on_floor():
		var fn := get_floor_normal()
		var local_n := global_basis.inverse() * fn
		tilt_x = clampf(atan2(local_n.z, local_n.y), -0.45, 0.45)
		tilt_z += clampf(-atan2(local_n.x, local_n.y), -0.35, 0.35)
	hull.rotation.x = lerpf(hull.rotation.x, tilt_x, minf(1.0, 8.0 * d))
	hull.rotation.z = lerpf(hull.rotation.z, tilt_z, minf(1.0, 8.0 * d))

	if is_instance_valid(brake_claw):
		brake_claw.rotation.x = lerpf(brake_claw.rotation.x, -0.65 if braking else 0.25, minf(1.0, 12.0 * d))

	var clip := "idle"
	var rate := 1.0
	if spd > 10.0:
		clip = "sprint"
		rate = clampf(spd / 10.0, 1.0, 1.8)
	elif spd > 3.5:
		clip = "run"
		rate = clampf(spd / 5.5, 0.7, 1.6)
	elif spd > 0.5:
		clip = "walk"
		rate = clampf(spd / 2.2, 0.6, 1.4)

	for entry in dogs:
		var dr: Node3D = entry.root
		var dm: Node3D = entry.model
		var bpos: Vector3 = entry.base
		# Lead dog swings into turn along arc
		var swing := sin(dog_yaw) * (1.1 if bpos.z < -3.5 else 0.5)
		dr.position.x = bpos.x - swing
		dr.rotation.y = dog_yaw * (1.2 if bpos.z < -3.5 else 0.7)
		if dm and clip != _last_clip:
			Lib.play(dm, clip, 0.15, rate)
	_last_clip = clip
	if v_fwd > 4.0 and is_on_floor() and Engine.get_physics_frames() % 14 == 0:
		Marks.burst(get_parent(), global_position + Vector3(0, 0.15, 0.9), "dust", 0.45, Color(0.93, 0.97, 1.0))
