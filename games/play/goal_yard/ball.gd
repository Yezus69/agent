extends RigidBody3D

const Marks := preload("res://kit/marks.gd")

const TYPES := [
	{
		"name": "Match Ball",
		"models": ["ball/soccer_ball_46c91864", "ball/soccer_ball_6bfa6420", "ball/soccer_ball_d4c56049", "ball/soccer_ball_d654768b"],
		"radius": 0.17, "mass": 0.48, "bounce": 0.66, "friction": 0.55,
		"linear_damp": 0.42, "angular_damp": 0.75, "gravity": 1.0, "magnus": 0.18, "wind_mul": 0.18,
	},
	{
		"name": "Street Futsal",
		"models": ["ball/bouncing_soccer_ball_85f5c6a7", "holiday_bits/football"],
		"radius": 0.165, "mass": 0.58, "bounce": 0.52, "friction": 0.62,
		"linear_damp": 0.34, "angular_damp": 0.85, "gravity": 1.08, "magnus": 0.14, "wind_mul": 0.10,
	},
	{
		"name": "Court Bounce",
		"models": ["holiday_bits/basketball", "ball/basket_ball_7d185fa5", "ball/ball_49b39158"],
		"radius": 0.18, "mass": 0.56, "bounce": 0.82, "friction": 0.58,
		"linear_damp": 0.32, "angular_damp": 0.65, "gravity": 0.96, "magnus": 0.16, "wind_mul": 0.15,
	},
	{
		"name": "Beach Ball",
		"models": ["platformer/ball", "mini_game_variety/ball_teamblue", "mini_game_variety/ball_teamyellow", "platformer/ball_red"],
		"radius": 0.195, "mass": 0.34, "bounce": 0.74, "friction": 0.50,
		"linear_damp": 0.56, "angular_damp": 0.55, "gravity": 0.78, "magnus": 0.28, "wind_mul": 0.45,
	},
]

var spec := {}
var radius := 0.17
var wind := Vector3.ZERO
var floor_drag := 0.55
var wet_pitch := false
var court_half := Vector2(8.0, 13.5)
var goal_half_w := 2.5
var goal_depth := 2.0
var wall_h := 3.5

var owner_player: Node3D = null
var last_touch_player: Node3D = null
var last_touch_side := ""
var prev_touch_player: Node3D = null
var prev_touch_side := ""
var last_kick_kind := ""
var last_kick_time := -10.0
var kick_lock_player: Node3D = null
var kick_lock_time := 0.0

var last_wall_time := -10.0
var last_wall_pos := Vector3.ZERO
var wall_bounces_since_touch := 0
var match_clock := 0.0
var air_time := 0.0
var trail_timer := 0.0

var _visual: Node3D
var _shadow_ring: MeshInstance3D
var _shadow_mat: StandardMaterial3D
var _seen := DisplayServer.get_name() != "headless"


func setup(r: RandomNumberGenerator, venue_kind: String, court_h: Vector2, g_half_w: float, g_depth: float, w_h: float, surface_drag: float, wind_vec: Vector3, is_wet: bool) -> void:
	name = "Ball"
	court_half = court_h
	goal_half_w = g_half_w
	goal_depth = g_depth
	wall_h = w_h
	floor_drag = surface_drag
	wind = wind_vec
	wet_pitch = is_wet

	var idx := 0
	if venue_kind == "beach":
		idx = [3, 3, 0, 2][r.randi() % 4]
	elif venue_kind == "hall":
		idx = [1, 2, 0, 1][r.randi() % 4]
	else:
		idx = [0, 1, 2, 0][r.randi() % 4]
	spec = TYPES[idx]
	radius = spec.radius

	collision_layer = 8
	collision_mask = 1 | 8
	mass = spec.mass
	continuous_cd = true
	contact_monitor = true
	max_contacts_reported = 4
	gravity_scale = spec.gravity
	linear_damp = spec.linear_damp
	angular_damp = spec.angular_damp
	can_sleep = false

	var pm := PhysicsMaterial.new()
	pm.bounce = clampf(spec.bounce + (0.08 if wet_pitch else 0.0), 0.35, 0.88)
	pm.friction = clampf(spec.friction * (0.65 if wet_pitch else 1.0), 0.15, 0.9)
	physics_material_override = pm

	var col := CollisionShape3D.new()
	var sph := SphereShape3D.new()
	sph.radius = radius
	col.shape = sph
	add_child(col)

	var model_list: Array = spec.models
	var model_id: String = model_list[r.randi() % model_list.size()]
	if _seen:
		_visual = Lib.make(model_id, radius * 2.0)
		_visual.position.y = -radius
		add_child(_visual)
		_build_shadow_ring()


func _build_shadow_ring() -> void:
	_shadow_ring = MeshInstance3D.new()
	var tm := CylinderMesh.new()
	tm.top_radius = 1.0
	tm.bottom_radius = 1.0
	tm.height = 0.01
	tm.radial_segments = 24
	_shadow_ring.mesh = tm
	_shadow_ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_shadow_mat = StandardMaterial3D.new()
	_shadow_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_shadow_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_shadow_mat.albedo_color = Color(0.05, 0.08, 0.12, 0.45)
	_shadow_ring.material_override = _shadow_mat
	_shadow_ring.top_level = true
	add_child(_shadow_ring)


func reset_at(pos: Vector3, drop_y := 0.55) -> void:
	global_position = Vector3(pos.x, maxf(radius + 0.02, drop_y), pos.z)
	linear_velocity = Vector3.ZERO
	angular_velocity = Vector3.ZERO
	owner_player = null
	last_touch_player = null
	last_touch_side = ""
	prev_touch_player = null
	prev_touch_side = ""
	last_kick_kind = ""
	kick_lock_player = null
	kick_lock_time = 0.0
	wall_bounces_since_touch = 0
	last_wall_time = -10.0
	reset_physics_interpolation()


func record_touch(player: Node3D, kind: String) -> void:
	if player != last_touch_player:
		prev_touch_player = last_touch_player
		prev_touch_side = last_touch_side
	last_touch_player = player
	last_touch_side = player.side if "side" in player else ""
	last_kick_kind = kind
	last_kick_time = match_clock
	wall_bounces_since_touch = 0


func kick(vel: Vector3, spin: Vector3, by: Node3D, kind: String, lock_secs := 0.24) -> void:
	owner_player = null
	kick_lock_player = by
	kick_lock_time = lock_secs
	record_touch(by, kind)
	linear_velocity = vel
	angular_velocity = spin
	if _seen and vel.length() > 11.0:
		var col := Color(1.0, 0.85, 0.25) if kind == "power" else Color(0.75, 0.95, 1.0)
		Marks.burst(get_parent(), global_position, "sparks", 0.75 if kind == "power" else 0.45, col)


func _physics_process(d: float) -> void:
	match_clock += d
	if kick_lock_time > 0.0:
		kick_lock_time = maxf(0.0, kick_lock_time - d)
		if kick_lock_time <= 0.0:
			kick_lock_player = null

	var h := global_position.y - radius
	var on_ground := h < 0.08
	if on_ground:
		air_time = 0.0
		var hv := Vector3(linear_velocity.x, 0.0, linear_velocity.z)
		var spd := hv.length()
		if spd > 0.05:
			var drag := floor_drag * (0.62 if wet_pitch else 1.0)
			var drop := minf(spd, drag * (2.6 + 0.14 * spd) * d)
			var nhv := hv * ((spd - drop) / spd)
			linear_velocity.x = nhv.x
			linear_velocity.z = nhv.z
			angular_velocity = Vector3(nhv.z / radius, angular_velocity.y * 0.95, -nhv.x / radius)
	else:
		air_time += d
		if wind.length_squared() > 0.01 and h > 0.45:
			apply_central_force(wind * mass * spec.wind_mul)
		var mag: Vector3 = angular_velocity.cross(linear_velocity) * float(spec.magnus) * mass * 0.12
		mag.y = clampf(mag.y, -2.5, 2.5)
		apply_central_force(mag)

	if linear_velocity.length() > 29.0:
		linear_velocity = linear_velocity.normalized() * 29.0

	_check_bounds_and_walls()

	if _seen:
		if not on_ground and linear_velocity.length() > 14.0 and last_kick_kind in ["power", "shot", "header"]:
			trail_timer -= d
			if trail_timer <= 0.0:
				trail_timer = 0.055
				Marks.burst(get_parent(), global_position, "stars" if last_kick_kind == "power" else "dust", 0.35, Color(1.0, 0.82, 0.3))


func _check_bounds_and_walls() -> void:
	var p := global_position
	var bounced := false
	var hit_n := Vector3.ZERO
	var in_goal_x := absf(p.x) < goal_half_w - radius * 0.3 and p.y < 2.8

	if p.y < radius - 0.05:
		p.y = radius
		if linear_velocity.y < 0.0:
			linear_velocity.y = -linear_velocity.y * spec.bounce * 0.8
	elif p.y > wall_h + 7.5:
		p.y = wall_h + 7.5
		if linear_velocity.y > 0.0:
			linear_velocity.y = -linear_velocity.y * 0.4

	if absf(p.x) > court_half.x - radius:
		var sx := signf(p.x)
		p.x = sx * (court_half.x - radius)
		if linear_velocity.x * sx > 0.0:
			linear_velocity.x = -linear_velocity.x * (0.78 if spec.bounce > 0.6 else 0.72)
			bounced = true
			hit_n = Vector3(-sx, 0, 0)

	var max_z := court_half.y + (goal_depth - radius if in_goal_x else -radius)
	if absf(p.z) > max_z:
		var sz := signf(p.z)
		p.z = sz * max_z
		if linear_velocity.z * sz > 0.0:
			linear_velocity.z = -linear_velocity.z * (0.28 if in_goal_x else 0.76)
			if not in_goal_x:
				bounced = true
				hit_n = Vector3(0, 0, -sz)

	if _wall_contact_hit:
		bounced = true
		hit_n = _wall_contact_n
		_wall_contact_hit = false

	if p != global_position:
		global_position = p

	if bounced and match_clock - last_wall_time > 0.16 and linear_velocity.length() > 3.5:
		last_wall_time = match_clock
		last_wall_pos = global_position
		wall_bounces_since_touch += 1
		if _seen:
			Marks.burst(get_parent(), global_position - hit_n * radius, "sparks", 0.55, Color(0.85, 0.92, 1.0))
			Marks.wave(get_parent(), Vector3(global_position.x, 0.05, global_position.z), 1.4, 0.25, Color(0.95, 0.85, 0.4), 0.2)


var _wall_contact_hit := false
var _wall_contact_n := Vector3.ZERO


func _integrate_forces(state: PhysicsDirectBodyState3D) -> void:
	for i in state.get_contact_count():
		var n := state.get_contact_local_normal(i)
		if absf(n.y) < 0.38 and state.linear_velocity.length() > 3.0:
			_wall_contact_hit = true
			_wall_contact_n = n
			break


func _process(_d: float) -> void:
	if not _seen or not is_instance_valid(_shadow_ring):
		return
	var h := maxf(0.0, global_position.y - radius)
	_shadow_ring.global_position = Vector3(global_position.x, 0.018, global_position.z)
	var sc := lerpf(radius * 1.15, radius * 2.5, clampf(h / 4.0, 0.0, 1.0))
	_shadow_ring.scale = Vector3(sc, 1.0, sc)
	if h > 0.65:
		_shadow_mat.albedo_color = Color(1.0, 0.88, 0.25, clampf(0.28 + h * 0.12, 0.28, 0.72))
	else:
		_shadow_mat.albedo_color = Color(0.04, 0.06, 0.09, 0.45)


func predict_position(secs: float) -> Vector3:
	var p := global_position
	var v := linear_velocity
	var g: float = 24.0 * float(spec.gravity)
	var out := p + v * secs + Vector3(0, -0.5 * g * secs * secs, 0)
	out.y = maxf(radius, out.y)
	out.x = clampf(out.x, -court_half.x + 0.3, court_half.x - 0.3)
	out.z = clampf(out.z, -court_half.y + 0.3, court_half.y - 0.3)
	return out
