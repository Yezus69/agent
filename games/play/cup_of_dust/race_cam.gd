extends Camera3D
## Dynamic racing chase camera with drift swing, boost FOV rush, landing shake,
## rear-view Look-Back button (Y), anti-clipping raycast, and Yard.feel support.

var target: Node3D
var base_dist := 6.3
var base_height := 2.7
var base_fov := 68.0
var _yaw := 0.0
var _shake := 0.0
var _clock := 0.0
var _snapped := false
var _cur_fov := 68.0
var _look_back_blend := 0.0
var _hood_cam := false
var _ray := PhysicsRayQueryParameters3D.new()
var _cam_tick := 0
var _safe_dist := 6.3


func setup(buggy: Node3D) -> void:
	target = buggy
	name = "RaceCam"
	near = 0.12
	far = 520.0
	var feel: Dictionary = Yard.feel
	base_dist = 6.3 * feel.get("distance", 1.0)
	base_height = 2.7 + feel.get("height", 0.0)
	base_fov = clampf(68.0 + feel.get("fov", 0.0), 56.0, 82.0)
	_hood_cam = feel.get("eyes", false)
	_cur_fov = base_fov
	fov = base_fov
	_ray.collision_mask = 1
	process_physics_priority = 12


func snap() -> void:
	_snapped = false


func shake(amount: float) -> void:
	_shake = maxf(_shake, amount)


func _ready() -> void:
	current = true
	if is_instance_valid(target):
		snap()
		_physics_process(0.016)


func _physics_process(d: float) -> void:
	if not is_instance_valid(target) or not target.is_inside_tree():
		return
	_clock += d

	var want_yaw := target.rotation.y
	if not _snapped:
		_yaw = want_yaw
		_snapped = true
	else:
		var follow_k := 5.2 if target.drifting else 8.0
		_yaw = lerp_angle(_yaw, want_yaw, 1.0 - exp(-follow_k * d))

	var look_back: bool = target.look_back
	_look_back_blend = move_toward(_look_back_blend, 1.0 if look_back else 0.0, d * 12.0)
	var rstick := Input.get_vector("look_left", "look_right", "look_up", "look_down")
	var peek_yaw := -rstick.x * 0.95

	var view_yaw := _yaw + peek_yaw + PI * (1.0 if look_back else 0.0)
	var back_dir := Vector3(sin(view_yaw), 0.0, cos(view_yaw))
	var fwd_dir := -back_dir

	var pivot := target.global_position + Vector3(0.0, 1.35, 0.0)
	var desired_pos: Vector3
	var aim_at: Vector3
	if _hood_cam and not look_back:
		desired_pos = target.global_position + Vector3(0.0, 1.55, 0.0) - back_dir * 0.45
		aim_at = desired_pos + fwd_dir * 18.0 + Vector3(0.0, -0.4, 0.0)
	else:
		var speed_pull := clampf(absf(target.speed_fwd) / 40.0, 0.0, 1.0) * 0.9
		var dist := base_dist + speed_pull
		desired_pos = pivot + back_dir * dist + Vector3(0.0, base_height - 1.1, 0.0)
		# Keep camera above nearby terrain/walls via 20 Hz raycast
		_cam_tick = (_cam_tick + 1) % 3
		if _cam_tick == 0:
			var space := get_world_3d().direct_space_state
			if space:
				_ray.from = pivot
				_ray.to = desired_pos
				var hit := space.intersect_ray(_ray)
				_safe_dist = maxf(2.2, pivot.distance_to(hit.position) - 0.35) if not hit.is_empty() else 99.0
		if _safe_dist < pivot.distance_to(desired_pos):
			desired_pos = pivot + (desired_pos - pivot).normalized() * _safe_dist
		aim_at = target.global_position + fwd_dir * (5.5 if not look_back else 8.0) + Vector3(0.0, 1.05, 0.0)

	if not _snapped or look_back or _look_back_blend > 0.05:
		global_position = desired_pos
	else:
		global_position = global_position.lerp(desired_pos, 1.0 - exp(-18.0 * d))

	if global_position.distance_to(aim_at) > 0.1:
		look_at(aim_at, Vector3.UP)

	# Boost FOV rush
	var boost_fov := 10.5 if target.rocket_timer > 0.0 else (6.0 if target.turbo_timer > 0.0 else 0.0)
	var spd_fov := clampf((target.speed_fwd - 14.0) * 0.22, 0.0, 4.5)
	_cur_fov = lerpf(_cur_fov, base_fov + boost_fov + spd_fov, 1.0 - exp(-7.0 * d))
	fov = _cur_fov

	# Impact / rumble shake
	if _shake > 0.0:
		_shake = maxf(0.0, _shake - d * 2.2)
		var q := _shake * _shake
		h_offset = 0.22 * q * sin(_clock * 67.0)
		v_offset = 0.22 * q * cos(_clock * 89.0)
	else:
		h_offset = 0.0
		v_offset = 0.0
