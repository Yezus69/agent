extends CharacterBody3D
## LEG 3 VEHICLE: Stormy-valley hang glider with continuous airspeed, bank-to-turn soaring, dive-tuck, thermal updraft climbs, and crosswinds.

const Marks := preload("res://kit/marks.gd")
const Make := preload("res://kit/items_make.gd")

signal landed_safely(at: Vector3)
signal crashed(why: String)

var active := false
var heading := 0.0
var bank := 0.0
var pitch := 0.0
var airspeed := 14.0
var in_thermal := false
var wind_vec := Vector3.ZERO
var thermals := []
var land_center := Vector3.ZERO
var land_radius := 22.0
var launch_grace := 0.0
var glide_tick := 0.0
var wind_tick := 0.0
var cam_ref: Camera3D
var game_ref: Node

var rig: Node3D
var rider_vis: Node3D
var ribbon_l: MeshInstance3D
var ribbon_r: MeshInstance3D
var _clock := 0.0


func setup(at: Vector3, yaw_: float, cam_, game_) -> void:
	position = at
	heading = yaw_
	rotation.y = yaw_
	cam_ref = cam_
	game_ref = game_
	collision_layer = 2
	collision_mask = 1
	motion_mode = MOTION_MODE_FLOATING
	add_to_group("player")
	add_to_group("glider")

	var col := CollisionShape3D.new()
	var sph := SphereShape3D.new()
	sph.radius = 0.85
	col.shape = sph
	col.position = Vector3(0, 0.95, 0)
	add_child(col)

	Yard.thing(self, "hang glider", {"good": true, "use": true, "size": Vector3(4.6, 1.8, 2.8)})
	if Marks.seen:
		_build_visual()


func _build_visual() -> void:
	rig = Node3D.new()
	rig.position = Vector3(0, 1.35, 0)
	add_child(rig)

	# Timber A-frame, keel, and leading-edge wing spars
	var m := Make.new()
	m.color = Color("7b502a")
	m.tube("wood", Vector3(0, 0.42, -1.25), Vector3(0, 0.35, 1.35), 0.038, 8)     # keel spar
	m.tube("wood", Vector3(0, 0.42, -1.25), Vector3(-2.55, 0.22, 0.85), 0.036, 8) # left leading spar
	m.tube("wood", Vector3(0, 0.42, -1.25), Vector3(2.55, 0.22, 0.85), 0.036, 8)  # right leading spar
	m.tube("wood", Vector3(-1.55, 0.28, 0.15), Vector3(1.55, 0.28, 0.15), 0.03, 6)# crossbar
	# Control A-frame trapeze bar
	m.color = Color("a87440")
	m.tube("wood", Vector3(0, 0.38, -0.22), Vector3(-0.55, -0.58, -0.22), 0.025, 6)
	m.tube("wood", Vector3(0, 0.38, -0.22), Vector3(0.55, -0.58, -0.22), 0.025, 6)
	m.tube("metal", Vector3(-0.58, -0.58, -0.22), Vector3(0.58, -0.58, -0.22), 0.024, 8)
	rig.add_child(m.node())

	# Custom cambered crimson-and-cream expedition canvas wing sail (ArrayMesh)
	var wing := _make_wing_mesh()
	rig.add_child(wing)

	# Fluttering wingtip wind ribbons
	var rmat := StandardMaterial3D.new()
	rmat.albedo_color = Color(0.98, 0.78, 0.24)
	rmat.emission_enabled = true
	rmat.emission = Color(0.85, 0.55, 0.15)
	rmat.emission_energy_multiplier = 0.6
	rmat.cull_mode = BaseMaterial3D.CULL_DISABLED
	var rm := PlaneMesh.new()
	rm.size = Vector2(0.11, 1.15)
	ribbon_l = MeshInstance3D.new()
	ribbon_l.mesh = rm
	ribbon_l.material_override = rmat
	ribbon_l.position = Vector3(-2.52, 0.22, 1.42)
	rig.add_child(ribbon_l)
	ribbon_r = MeshInstance3D.new()
	ribbon_r.mesh = rm
	ribbon_r.material_override = rmat
	ribbon_r.position = Vector3(2.52, 0.22, 1.42)
	rig.add_child(ribbon_r)

	# Rider hanging prone in harness underneath the wing
	rider_vis = Lib.make("people/ranger_man", 1.7)
	if rider_vis:
		rider_vis.position = Vector3(0, -0.78, 0.55)
		rider_vis.rotation.x = -1.28
		rider_vis.visible = false
		rig.add_child(rider_vis)
		Lib.play(rider_vis, "fall", 0.1, 1.0)


func _make_wing_mesh() -> Node3D:
	# Custom ShaderMaterial (no `snow` uniform) so Look.dress never blankets the glider sail in white snow!
	var root := Node3D.new()
	var sh := Shader.new()
	sh.code = """shader_type spatial;
render_mode cull_disabled;
uniform vec3 base_col : source_color = vec3(0.84, 0.14, 0.12);
void fragment() {
	ALBEDO = base_col;
	ROUGHNESS = 0.55;
	EMISSION = base_col * 0.14;
}
"""
	var red_mat := ShaderMaterial.new()
	red_mat.shader = sh
	red_mat.set_shader_parameter("base_col", Color(0.84, 0.14, 0.12))
	var gold_mat := ShaderMaterial.new()
	gold_mat.shader = sh
	gold_mat.set_shader_parameter("base_col", Color(0.98, 0.78, 0.18))

	# Main crimson delta wing panels (inner + outer cambered sail)
	var v := PackedVector3Array([
		Vector3(0.0, 0.45, -1.35),   # 0 nose
		Vector3(-1.45, 0.42, -0.10), # 1 L mid lead
		Vector3(-2.75, 0.22, 0.92),  # 2 L tip
		Vector3(-1.40, 0.28, 0.78),  # 3 L mid trail
		Vector3(0.0, 0.39, 1.25),    # 4 tail center
		Vector3(1.45, 0.42, -0.10),  # 5 R mid lead
		Vector3(2.75, 0.22, 0.92),   # 6 R tip
		Vector3(1.40, 0.28, 0.78),   # 7 R mid trail
	])
	var n := PackedVector3Array()
	for i in v.size():
		n.append(Vector3.UP)
	var ix := PackedInt32Array([0, 4, 3, 0, 3, 1, 1, 3, 2, 0, 7, 4, 0, 5, 7, 5, 6, 7])
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = v
	arr[Mesh.ARRAY_NORMAL] = n
	arr[Mesh.ARRAY_INDEX] = ix
	var am := ArrayMesh.new()
	am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	var mi := MeshInstance3D.new()
	mi.mesh = am
	mi.material_override = red_mat
	root.add_child(mi)

	# Bold gold expedition chevron stripes on top & underside of wings
	var gv := PackedVector3Array([
		Vector3(0.0, 0.47, -1.25),
		Vector3(-0.62, 0.45, 0.98),
		Vector3(0.62, 0.45, 0.98),
		Vector3(-1.75, 0.37, 0.15),
		Vector3(-2.65, 0.24, 0.90),
		Vector3(-1.85, 0.29, 0.84),
		Vector3(1.75, 0.37, 0.15),
		Vector3(2.65, 0.24, 0.90),
		Vector3(1.85, 0.29, 0.84),
	])
	var gn := PackedVector3Array()
	for i in gv.size():
		gn.append(Vector3.UP)
	var gix := PackedInt32Array([0, 1, 2, 3, 5, 4, 6, 7, 8])
	var garr := []
	garr.resize(Mesh.ARRAY_MAX)
	garr[Mesh.ARRAY_VERTEX] = gv
	garr[Mesh.ARRAY_NORMAL] = gn
	garr[Mesh.ARRAY_INDEX] = gix
	var gam := ArrayMesh.new()
	gam.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, garr)
	var gmi := MeshInstance3D.new()
	gmi.mesh = gam
	gmi.material_override = gold_mat
	root.add_child(gmi)
	return root


func launch(from_pos: Vector3, yaw_: float) -> void:
	global_position = from_pos
	heading = yaw_
	rotation.y = yaw_
	bank = 0.0
	pitch = -0.05
	airspeed = 12.2
	active = true
	launch_grace = 1.2
	in_thermal = false
	var fwd := Vector3(-sin(heading), 0.0, -cos(heading))
	velocity = fwd * airspeed + Vector3(0, 1.5, 0)
	if is_instance_valid(rider_vis):
		rider_vis.visible = true
	Yard.me = self
	Yard.tall = 1.65
	Yard.did("glide")
	reset_physics_interpolation()


func park_at(at: Vector3, yaw_: float) -> void:
	active = false
	global_position = at
	heading = yaw_
	rotation.y = yaw_
	bank = 0.0
	pitch = 0.0
	velocity = Vector3.ZERO
	if is_instance_valid(rider_vis):
		rider_vis.visible = false
	if is_instance_valid(rig):
		rig.rotation = Vector3.ZERO
	reset_physics_interpolation()


func _physics_process(d: float) -> void:
	_clock += d
	if not active:
		return
	launch_grace = maxf(0.0, launch_grace - d)
	glide_tick += d
	if glide_tick > 1.2:
		glide_tick = 0.0
		Yard.did("glide")

	# Left stick relative to camera steers wing bank (completely different from foot/sled!)
	var stick := Input.get_vector("left", "right", "forward", "back")
	var cam := get_viewport().get_camera_3d()
	var wish := Vector3.ZERO
	if stick.length() > 0.08:
		var basis_z := cam.global_basis.z if cam else global_basis.z
		var f := Vector3(-basis_z.x, 0.0, -basis_z.z)
		if f.length_squared() < 0.001:
			f = Vector3(-sin(heading), 0.0, -cos(heading))
		f = f.normalized()
		var r := Vector3(-f.z, 0.0, f.x)
		wish = (r * stick.x - f * stick.y).limit_length(1.0)

	var want_bank := 0.0
	var pull_back := false
	if wish.length() > 0.1:
		var want_yaw := atan2(-wish.x, -wish.z)
		var err := wrapf(want_yaw - heading, -PI, PI)
		# Positive err = target is to the LEFT; banking left = positive Z roll
		want_bank = clampf(err * 1.15, -0.72, 0.72)
		if cos(err) < -0.35:
			pull_back = true

	bank = lerpf(bank, want_bank, minf(1.0, 5.2 * d))
	# Real banked-turn aerodynamics: bank angle smoothly rotates flight heading
	var yaw_rate := sin(bank) * 2.25
	heading = wrapf(heading + yaw_rate * d, -PI, PI)
	rotation.y = heading

	var tucking := Input.is_action_pressed("r")
	var flaring := Input.is_action_pressed("a") or Input.is_action_pressed("zl") or pull_back

	var target_speed := 12.6
	var base_sink := -2.35
	var want_pitch := -0.08
	if tucking:
		target_speed = 18.5
		base_sink = -4.2
		want_pitch = -0.32
	elif flaring:
		target_speed = 9.0
		base_sink = -1.25
		want_pitch = 0.22
	# Over the Cut-Off Village landing basin, ease down smoothly into the bonfire-lit snow meadow!
	var dist_meadow := Vector2(global_position.x - land_center.x, global_position.z - land_center.z).length()
	if dist_meadow < land_radius + 14.0:
		target_speed = minf(target_speed, 9.8 if Input.is_action_pressed("zl") else 11.2)
		base_sink = -6.2 if Input.is_action_pressed("zl") else -4.6
		want_pitch = 0.14 if Input.is_action_pressed("zl") else -0.10
	# Hard banks cost a small amount of lift
	base_sink -= absf(bank) * 0.85

	airspeed = lerpf(airspeed, target_speed, minf(1.0, 3.2 * d))
	pitch = lerpf(pitch, want_pitch, minf(1.0, 5.0 * d))

	# Check thermal updraft pillars
	in_thermal = false
	var thermal_lift := 0.0
	for th in thermals:
		if is_instance_valid(th) and th.contains(global_position):
			in_thermal = true
			thermal_lift = maxf(thermal_lift, th.lift * (1.25 if flaring else 1.0))
			if is_instance_valid(game_ref) and "warmth" in game_ref:
				game_ref.warmth = minf(1.0, game_ref.warmth + d * 0.28)
			if Engine.get_physics_frames() % 10 == 0:
				Marks.burst(get_parent(), global_position, "stars", 0.7, Color(0.7, 0.96, 1.0))

	# Storm crosswind pushes glider laterally
	var w_mult := lerpf(0.45, 1.25, Yard.hard) * (0.65 if tucking else 1.0)
	var gust := wind_vec * w_mult * (1.0 + 0.35 * sin(_clock * 1.4))
	if gust.length() > 1.2:
		wind_tick += d
		if wind_tick > 1.5:
			wind_tick = 0.0
			Yard.did("wind")

	var fwd := Vector3(-sin(heading), 0.0, -cos(heading))
	var want_vy := base_sink + thermal_lift
	velocity.x = lerpf(velocity.x, fwd.x * airspeed + gust.x, minf(1.0, 4.2 * d))
	velocity.z = lerpf(velocity.z, fwd.z * airspeed + gust.z, minf(1.0, 4.2 * d))
	velocity.y = lerpf(velocity.y, want_vy, minf(1.0, 3.8 * d))

	var col := move_and_collide(velocity * d)
	if col and launch_grace <= 0.0:
		var n := col.get_normal()
		var dist_land := Vector2(global_position.x - land_center.x, global_position.z - land_center.z).length()
		if dist_land <= land_radius + 14.0 or (n.y > 0.45 and dist_land <= land_radius + 24.0):
			# Safe snow touchdown in the Cut-Off Village basin!
			Marks.burst(get_parent(), global_position, "dust", 1.8, Color(0.95, 0.98, 1.0))
			var land_pos := Vector3(global_position.x, maxf(global_position.y, land_center.y + 0.15), global_position.z)
			if dist_land > land_radius - 2.0:
				# Ease cleanly onto open village meadow if skimming cottage rim/slope
				var in_dir := (land_center - global_position)
				in_dir.y = 0.0
				if in_dir.length() > 0.1:
					land_pos = land_center - in_dir.normalized() * (land_radius * 0.68) + Vector3(0, 0.2, 0)
			park_at(land_pos, heading)
			landed_safely.emit(land_pos)
			return
		elif n.y > 0.65 and airspeed < 15.0 and global_position.y > -4.0:
			# Gentle emergency slope skim: crash if far short of village
			if dist_land > land_radius + 20.0:
				Marks.burst(get_parent(), global_position, "dust", 2.0, Color(0.95, 0.98, 1.0))
				active = false
				crashed.emit("crashed short of the village")
				return
		else:
			Marks.burst(get_parent(), global_position, "sparks", 2.0, Color(1.0, 0.7, 0.3))
			active = false
			crashed.emit("crashed glider into the canyon cliff")
			return

	# Check close low-altitude fly-through over village landing meadow (auto-flare touchdown!)
	var dist_v := Vector2(global_position.x - land_center.x, global_position.z - land_center.z).length()
	if dist_v < land_radius * 0.92 and global_position.y <= land_center.y + 4.8:
		Marks.burst(get_parent(), global_position, "dust", 1.8, Color(0.95, 0.98, 1.0))
		var land_pos := Vector3(global_position.x, land_center.y + 0.15, global_position.z)
		park_at(land_pos, heading)
		landed_safely.emit(land_pos)
		return

	# Abyss check
	if global_position.y < -18.0:
		active = false
		crashed.emit("lost in the stormy canyon")
		return

	# Camera drifts gracefully behind glider nose
	if is_instance_valid(cam_ref) and "yaw" in cam_ref and "_still" in cam_ref:
		if cam_ref._still > 0.3:
			cam_ref.yaw = lerp_angle(cam_ref.yaw, heading, minf(1.0, 3.0 * d))

	# Visual wing bank, pitch, and fluttering streamers
	if Marks.seen and is_instance_valid(rig):
		rig.rotation.z = bank
		rig.rotation.x = pitch
		if is_instance_valid(ribbon_l):
			ribbon_l.rotation.x = 0.25 * sin(_clock * 22.0)
			ribbon_r.rotation.x = 0.25 * sin(_clock * 22.0 + 1.4)
