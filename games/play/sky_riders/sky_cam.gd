extends "res://kit/cam.gd"

var _fly_yaw := 0.0
var _fly_pitch := -0.14
var _fly_pivot := Vector3.ZERO
var _fly_pos := Vector3.ZERO
var _fly_ready := false
var _fly_still := 9.0
var _fly_fov := 70.0


func _init(follow: Node3D = null, changes := {}) -> void:
	super(follow, changes)
	far = 430.0


func follow_node(node: Node3D, aerial := false) -> void:
	hero = node
	if aerial:
		_fly_ready = false
		_fly_still = 0.0
		if is_instance_valid(node):
			var fwd := -node.global_basis.z
			var h := Vector2(fwd.x, fwd.z)
			if h.length_squared() > 1e-4:
				_fly_yaw = atan2(-fwd.x, -fwd.z)
			else:
				_fly_yaw = node.global_rotation.y
			_fly_pitch = -0.12
			_fly_pivot = node.global_position + Vector3(0, 1.8, 0)
			_fly_pos = _fly_pivot + Basis.from_euler(Vector3(_fly_pitch, _fly_yaw, 0)) * Vector3(0, 0, _craft_dist(node))
	else:
		if is_instance_valid(node):
			yaw = node.global_rotation.y
		snap()


func _craft_dist(node: Node3D) -> float:
	if node.has_method("cam_distance"):
		return node.cam_distance()
	return 9.5


func _physics_process(d: float) -> void:
	if not is_instance_valid(hero) or not hero.is_inside_tree():
		return
	if not hero.has_method("is_sky_craft"):
		_fly_ready = false
		super(d)
		far = 430.0
		return
	_clock += d
	var look := Input.get_vector("look_left", "look_right", "look_up", "look_down")
	if look.length() > 0.05:
		_fly_still = 0.0
		var turn_spd := 2.6
		_fly_yaw -= look.x * turn_spd * d
		_fly_pitch = clampf(_fly_pitch - look.y * 2.0 * d, -1.05, 0.85)
	else:
		_fly_still += d
	var craft_fwd := -hero.global_basis.z
	var flat_fwd := Vector2(craft_fwd.x, craft_fwd.z)
	if _fly_still > 0.35 and flat_fwd.length_squared() > 0.01:
		var target_yaw := atan2(-craft_fwd.x, -craft_fwd.z)
		var drift_k := 1.0 - exp(-2.2 * d)
		_fly_yaw = lerp_angle(_fly_yaw, target_yaw, drift_k)
		if _fly_still > 1.2:
			var vel_pitch := clampf(asin(clampf(craft_fwd.y, -0.7, 0.7)) * 0.45 - 0.1, -0.6, 0.45)
			_fly_pitch = lerpf(_fly_pitch, vel_pitch, 1.0 - exp(-1.1 * d))
	var dist := _craft_dist(hero)
	var up_off: float = hero.cam_height() if hero.has_method("cam_height") else 2.0
	var want_pivot := hero.global_position + Vector3(0, up_off, 0)
	if not _fly_ready or want_pivot.distance_to(_fly_pivot) > 20.0:
		_fly_pivot = want_pivot
		_fly_ready = true
	else:
		_fly_pivot = _fly_pivot.lerp(want_pivot, 1.0 - exp(-12.0 * d))
	var view_b := Basis.from_euler(Vector3(_fly_pitch, _fly_yaw, 0))
	var desired_pos := _fly_pivot + view_b * Vector3(0, 0, dist)
	var clear_frac := _free(_fly_pivot, desired_pos)
	var safe_dist := maxf(2.4, dist * clear_frac - 0.3)
	var target_pos := _fly_pivot + view_b * Vector3(0, 0, safe_dist)
	_fly_pos = target_pos if _fly_pos.distance_to(target_pos) > 20.0 else _fly_pos.lerp(target_pos, 1.0 - exp(-14.0 * d))
	var look_at_pt := _fly_pivot - view_b.z * 8.0
	if _fly_pos.distance_squared_to(look_at_pt) > 0.01:
		var dir := (look_at_pt - _fly_pos).normalized()
		if absf(dir.dot(Vector3.UP)) < 0.99:
			global_transform = Transform3D(Basis.looking_at(dir, Vector3.UP), _fly_pos)
	var spd: float = hero.airspeed if "airspeed" in hero else 15.0
	var want_fov := clampf(66.0 + maxf(0.0, spd - 14.0) * 0.65, 64.0, 84.0)
	_fly_fov = lerpf(_fly_fov, want_fov, 1.0 - exp(-6.0 * d))
	fov = _fly_fov
	far = 430.0
	if _shake > 0.0:
		_shake = maxf(0.0, _shake - 1.6 * d)
		var q := _shake * _shake
		h_offset = 0.28 * q * sin(_clock * 71.0)
		v_offset = 0.28 * q * sin(_clock * 93.0 + 1.0)
	else:
		h_offset = 0.0
		v_offset = 0.0
	if hero.has_method("set_aim_view"):
		hero.set_aim_view(_fly_yaw, _fly_pitch)
