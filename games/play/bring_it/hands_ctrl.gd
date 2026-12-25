extends "res://kit/hero_hands.gd"
## Unified First-Person Two-Hands (ZL left, ZR right, X use/pour/pull, B throw)
## and Third-Person Hand controller (X take/put/use/pour/pull, B throw) for bring_it.
## Extends kit/hero_hands.gd so Hero, HeroLook, HeroArms, and Cam integrate seamlessly.

var first_person := false
var hitched_sledge: Node3D = null
var pouring_vessel: Node3D = null
var near_target: Node3D = null
var near_hint := ""
var on_use_cb: Callable
var on_place_cb: Callable
var on_throw_cb: Callable
var _prompt_node: Node3D
var _prompt_label: Label3D
var _prompt_bg: MeshInstance3D
var _seen := DisplayServer.get_name() != "headless"
var _arm_t := {"left": 0.0, "right": 0.0}
var _arm_target := {"left": Vector3.ZERO, "right": Vector3.ZERO}
var _arm_reach := {"left": false, "right": false}
var _drop_cd := 0.0


func setup(is_fp: bool, use_cb: Callable, place_cb: Callable, throw_cb: Callable) -> void:
	first_person = is_fp
	on_use_cb = use_cb
	on_place_cb = place_cb
	on_throw_cb = throw_cb
	_make_prompt()


func _make_prompt() -> void:
	if not _seen:
		return
	_prompt_node = Node3D.new()
	_prompt_node.name = "NearButtonSign"
	_prompt_node.visible = false
	var bg := MeshInstance3D.new()
	var q := QuadMesh.new()
	q.size = Vector2(0.64, 0.17)
	bg.mesh = q
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.06, 0.08, 0.13, 0.86)
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.billboard_mode = BaseMaterial3D.BILLBOARD_ENABLED
	mat.no_depth_test = true
	mat.render_priority = 24
	bg.material_override = mat
	_prompt_bg = bg
	_prompt_node.add_child(bg)

	var lbl := Label3D.new()
	lbl.font_size = 40
	lbl.pixel_size = 0.0020
	lbl.outline_size = 10
	lbl.modulate = Color("#fff4c8")
	lbl.outline_modulate = Color("#10141c")
	lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	lbl.no_depth_test = true
	lbl.render_priority = 25
	lbl.outline_render_priority = 24
	if Lib.has_method("font"):
		lbl.font = Lib.font("readable")
	_prompt_label = lbl
	_prompt_node.add_child(lbl)
	if is_instance_valid(h.get_parent()):
		h.get_parent().add_child(_prompt_node)


func cleanup() -> void:
	if is_instance_valid(_prompt_node):
		_prompt_node.visible = false
	_prompt_node = null
	hitched_sledge = null
	pouring_vessel = null
	left = null
	right = null
	holds = null


func slows() -> float:
	var mult := 1.0
	if is_instance_valid(hitched_sledge):
		mult *= 0.62
	var h_mult: float = h.get_meta("heavy_mult", 0.8)
	var held_list := held_items()
	for it in held_list:
		if it.has_meta("heavy"):
			mult = minf(mult, 0.58 * (0.7 + 0.3 * h_mult))
		elif it.has_meta("is_tray"):
			mult = minf(mult, 0.66)
		else:
			mult = minf(mult, 0.92)
	if held_list.size() >= 2:
		mult *= 0.92
	return mult


func held_items() -> Array:
	var out := []
	if first_person:
		if is_instance_valid(left):
			out.append(left)
		if is_instance_valid(right) and right != left:
			out.append(right)
	else:
		if is_instance_valid(holds):
			out.append(holds)
	return out


func is_holding(n: Node3D) -> bool:
	return n != null and (n == holds or n == left or n == right)


func release_item(n: Node3D, vel := Vector3.ZERO, notify := true) -> void:
	if not is_instance_valid(n):
		return
	if left == n:
		left = null
	if right == n:
		right = null
	if holds == n:
		holds = right if is_instance_valid(right) else left
	_unfreeze_item(n, vel)
	if notify and n.has_method("on_dropped"):
		n.on_dropped(h, vel)


func drop_all(vel := Vector3.ZERO) -> void:
	for it in held_items():
		release_item(it, vel, true)
	hitched_sledge = null
	pouring_vessel = null


func jolt(push: float) -> void:
	if push < 4.5:
		return
	drop_all(h.velocity * 0.25 + Vector3.UP * 1.8)


func _freeze_item(n: Node3D) -> void:
	if n is CollisionObject3D:
		n.set_meta("_orig_layer", n.collision_layer)
		n.set_meta("_orig_mask", n.collision_mask)
		n.collision_layer = 0
		n.collision_mask = 0
	if n is RigidBody3D:
		n.freeze = true
		n.linear_velocity = Vector3.ZERO
		n.angular_velocity = Vector3.ZERO
	if n.has_method("on_picked"):
		n.on_picked(h)


func _unfreeze_item(n: Node3D, vel: Vector3) -> void:
	if n is CollisionObject3D:
		n.collision_layer = n.get_meta("_orig_layer", 8)
		n.collision_mask = n.get_meta("_orig_mask", 1 | 8)
	if n is RigidBody3D:
		n.freeze = false
		n.sleeping = false
		n.linear_velocity = vel
		n.angular_velocity = Vector3.ZERO


func _grab_item(n: Node3D, hand_name: String) -> void:
	if not is_instance_valid(n) or is_holding(n):
		return
	_freeze_item(n)
	if first_person:
		if hand_name == "left":
			left = n
		else:
			right = n
		holds = right if is_instance_valid(right) else left
		_arm_t[hand_name] = 0.0
		_arm_reach[hand_name] = true
		_arm_target[hand_name] = n.global_position
	else:
		holds = n
		h.look.act("pick", 0.3)
	h.did("take")
	_drop_cd = 0.16


func _place_from(hand_name: String) -> void:
	var n: Node3D = (left if hand_name == "left" else right) if first_person else holds
	if not is_instance_valid(n):
		return
	# First check if there's an accepting drop target/station/NPC/scale/hook/slot nearby
	if on_place_cb.is_valid() and on_place_cb.call(n, hand_name):
		if first_person:
			_arm_t[hand_name] = 0.0
			_arm_reach[hand_name] = true
			_arm_target[hand_name] = n.global_position
		else:
			h.look.act("pick", 0.28)
		h.did("put down")
		_drop_cd = 0.16
		return
	# Otherwise set cleanly onto the surface in front of the player
	var at := _find_surface_point(n)
	release_item(n, Vector3.ZERO, true)
	n.global_position = at
	n.global_rotation = Vector3(0.0, h.view if first_person else h.face, 0.0)
	h.did("put down")
	_drop_cd = 0.16


func _throw_from(hand_name: String) -> void:
	var n: Node3D = (left if hand_name == "left" else right) if first_person else holds
	if not is_instance_valid(n):
		return
	var dir: Vector3
	if first_person:
		dir = (Basis.from_euler(Vector3(h.view_up, h.view, 0.0)) * Vector3(0.0, 0.22, -1.0)).normalized()
	else:
		dir = (h.forward() + Vector3(0.0, 0.36, 0.0)).normalized()
	var spd: float = 8.4 if not n.has_meta("heavy") else 5.2
	var vel := dir * spd + Vector3(h.velocity.x, 0.0, h.velocity.z) * 0.35
	if on_throw_cb.is_valid():
		vel = on_throw_cb.call(n, vel)
	var launch_pos: Vector3 = (h.eye() + dir * 0.65) if first_person else (h.chest() + h.forward() * 0.65 + Vector3.UP * 0.25)
	release_item(n, vel, false)
	n.global_position = launch_pos
	if n.has_method("on_thrown"):
		n.on_thrown(h, vel)
	h.look.act("throw", 0.35)
	h.did("throw")
	_drop_cd = 0.18


func _find_surface_point(n: Node3D) -> Vector3:
	var dir: Vector3 = (Basis(Vector3.UP, h.view) * Vector3.FORWARD) if first_person else h.forward()
	var start: Vector3 = h.chest() + Vector3.UP * 0.22
	var far := 0.95
	var wall: Dictionary = h._ray(start, start + dir * far, 1)
	if wall:
		far = maxf(0.35, wall.position.distance_to(start) - 0.25)
	var over: Vector3 = start + dir * far
	var floor_: Dictionary = h._ray(over + Vector3.UP * 0.2, over - Vector3.UP * 2.2, 1 | 8)
	if floor_:
		if floor_.collider is RigidBody3D or floor_.collider.is_in_group("bi_carry"):
			h.did("stack")
		return floor_.position + Vector3.UP * 0.02
	return Vector3(over.x, h.global_position.y + 0.02, over.z)


func step(d: float) -> void:
	_drop_cd = maxf(0.0, _drop_cd - d)
	if left != null and not is_instance_valid(left):
		left = null
	if right != null and not is_instance_valid(right):
		right = null
	if holds != null and not is_instance_valid(holds):
		holds = null
	if first_person:
		holds = right if is_instance_valid(right) else left

	if h.mode in ["dead", "off"]:
		if is_instance_valid(_prompt_node):
			_prompt_node.visible = false
		return

	_scan_nearby()
	_handle_inputs()
	_position_held(d)
	_update_prompt()


func _scan_nearby() -> void:
	var best: Node3D = null
	var best_score := 1e9
	var best_kind := ""
	var eye: Vector3 = h.eye()
	var fwd: Vector3 = (Basis.from_euler(Vector3(h.view_up, h.view, 0.0)) * Vector3.FORWARD) if first_person else h.forward()
	var flat_fwd := Vector3(fwd.x, 0.0, fwd.z).normalized()
	if flat_fwd.length_squared() < 0.01:
		flat_fwd = Vector3.FORWARD

	for grp in ["bi_carry", "bi_use"]:
		for n in h.get_tree().get_nodes_in_group(grp):
			if not (n is Node3D) or not n.is_visible_in_tree() or is_holding(n):
				continue
			if n.has_meta("locked_in_place") and n.get_meta("locked_in_place"):
				continue
			var pos: Vector3 = n.global_position + Vector3.UP * n.get_meta("center_y", 0.25)
			var to_flat := Vector3(pos.x - h.global_position.x, 0.0, pos.z - h.global_position.z)
			var dist := to_flat.length()
			var max_r: float = n.get_meta("reach", 2.15 if first_person else 2.05)
			if dist > max_r or absf(pos.y - h.chest().y) > 1.75:
				continue
			var ahead := flat_fwd.dot(to_flat.normalized()) if dist > 0.25 else 1.0
			if ahead < (-0.1 if dist < 1.1 else 0.15):
				continue
			# Extra alignment bonus in 1P when looking near it
			var look_dot: float = fwd.dot((pos - eye).normalized()) if pos.distance_to(eye) > 0.1 else 1.0
			var score: float = dist + (1.0 - ahead) * 0.9 + (0.6 * (1.0 - look_dot) if first_person else 0.0)
			# Slight preference for carry when hands empty, use when holding or station
			if grp == "bi_use" and held_items().size() > 0:
				score -= 0.45
			if score < best_score:
				best_score = score
				best = n
				best_kind = "carry" if grp == "bi_carry" else "use"

	near_target = best
	if best:
		sees = {"node": best, "kind": best_kind, "at": best.global_position + Vector3.UP * best.get_meta("center_y", 0.25)}
		var label_name: String = best.get_meta("label", "Item")
		if best_kind == "carry":
			if first_person:
				var btn := "[ZL]" if left == null and right != null else "[ZR]" if right == null and left != null else "[ZL/ZR]"
				near_hint = "%s %s" % [btn, label_name]
			else:
				near_hint = "[X] %s" % label_name
		else:
			var act: String = best.get_meta("action", "Use")
			near_hint = "[X] %s %s" % [act, label_name]
	else:
		sees = {}
		near_hint = ""


func _handle_inputs() -> void:
	if _drop_cd > 0.0:
		return
	var p_x := Input.is_action_just_pressed("x")
	var p_b := Input.is_action_just_pressed("b")
	var p_zl := Input.is_action_just_pressed("zl")
	var p_zr := Input.is_action_just_pressed("zr")

	if first_person:
		# Left hand ZL
		if p_zl:
			if is_instance_valid(left):
				_place_from("left")
				return
			elif is_instance_valid(near_target) and near_target.is_in_group("bi_carry"):
				_grab_item(near_target, "left")
				return
			elif is_instance_valid(near_target) and near_target.is_in_group("bi_use"):
				if on_use_cb.is_valid():
					on_use_cb.call(near_target)
				return
		# Right hand ZR
		if p_zr:
			if is_instance_valid(right):
				_place_from("right")
				return
			elif is_instance_valid(near_target) and near_target.is_in_group("bi_carry"):
				_grab_item(near_target, "right")
				return
			elif is_instance_valid(near_target) and near_target.is_in_group("bi_use"):
				if on_use_cb.is_valid():
					on_use_cb.call(near_target)
				return
		# X in first person: use stations / open / hitch sledge / hand over / fallback grab/place
		if p_x:
			if is_instance_valid(hitched_sledge):
				hitched_sledge = null
				return
			if is_instance_valid(near_target) and near_target.is_in_group("bi_use"):
				if on_use_cb.is_valid() and on_use_cb.call(near_target):
					return
			# Offer held item to nearby accepting zone/NPC
			for hand_name in ["right", "left"]:
				var it: Node3D = right if hand_name == "right" else left
				if is_instance_valid(it) and on_place_cb.is_valid() and on_place_cb.call(it, hand_name):
					h.did("put down")
					_drop_cd = 0.16
					return
			if is_instance_valid(near_target) and near_target.is_in_group("bi_carry"):
				if right == null:
					_grab_item(near_target, "right")
				elif left == null:
					_grab_item(near_target, "left")
				return
		# Throw B
		if p_b:
			if is_instance_valid(right):
				_throw_from("right")
			elif is_instance_valid(left):
				_throw_from("left")
	else:
		# Third person: X takes/puts/uses, B throws
		if p_x:
			if is_instance_valid(hitched_sledge):
				hitched_sledge = null
				return
			if is_instance_valid(holds):
				# Never drop a pouring vessel while standing beside a fill vat — holding X pours!
				if holds.has_meta("can_pour"):
					for pv in h.get_tree().get_nodes_in_group("bi_pour"):
						if pv is Node3D and h.global_position.distance_to(pv.global_position) < 2.65:
							return
				# If near an active use object that is NOT a place target (e.g. door/lever), try use first if it accepts
				if is_instance_valid(near_target) and near_target.is_in_group("bi_use") and near_target.get_meta("prefer_use_while_holding", false):
					if on_use_cb.is_valid() and on_use_cb.call(near_target):
						return
				_place_from("right")
				return
			if is_instance_valid(near_target):
				if near_target.is_in_group("bi_use"):
					if on_use_cb.is_valid() and on_use_cb.call(near_target):
						return
				if near_target.is_in_group("bi_carry"):
					_grab_item(near_target, "right")
					return
		if p_b and is_instance_valid(holds):
			_throw_from("right")


func _position_held(d: float) -> void:
	if first_person:
		var turn := Basis.from_euler(Vector3(0.7 * h.view_up, h.view, 0.0))
		var scale_h: float = h.s.tall / 1.55
		for side_name in ["left", "right"]:
			var x := -1.0 if side_name == "left" else 1.0
			var it: Node3D = left if side_name == "left" else right
			var sway := Vector3(0.0, 0.008 * sin(h.time * 6.0 + x), 0.0) if h.velocity.length() > 0.25 else Vector3.ZERO
			var pour_tilt := 0.0
			var offset := Vector3(0.24 * x, -0.27, -0.50) * scale_h + sway
			if is_instance_valid(pouring_vessel) and is_instance_valid(it) and it.has_meta("can_pour"):
				offset = Vector3(0.14 * x, -0.14, -0.62) * scale_h
				pour_tilt = -0.65
			elif is_instance_valid(hitched_sledge):
				offset = Vector3(0.18 * x, -0.22, -0.60) * scale_h
			var rest := Transform3D(turn, h.eye() + turn * offset)
			var pose := rest
			if _arm_reach[side_name]:
				_arm_t[side_name] += d / 0.22
				var k := smoothstep(0.0, 1.0, _arm_t[side_name] if _arm_t[side_name] < 1.0 else 2.0 - _arm_t[side_name])
				pose = Transform3D(rest.basis, rest.origin.lerp(_arm_target[side_name], k))
				if _arm_t[side_name] >= 2.0:
					_arm_reach[side_name] = false
			arms[side_name].pose = pose
			arms[side_name].grip = move_toward(arms[side_name].grip, 1.0 if is_instance_valid(it) or is_instance_valid(hitched_sledge) else 0.0, 8.0 * d)
			if is_instance_valid(it):
				var half_h: float = it.get_meta("center_y", 0.14)
				var item_basis := Basis(Vector3.UP, h.view) * Basis(Vector3.RIGHT, pour_tilt)
				var hold_pos := pose.origin + pose.basis * Vector3(0.0, -half_h * 0.4, -0.09)
				it.global_transform = Transform3D(item_basis, hold_pos)
	else:
		if is_instance_valid(holds):
			var pour_tilt := -0.65 if is_instance_valid(pouring_vessel) and holds.has_meta("can_pour") else 0.0
			var item_basis := Basis(Vector3.UP, h.face) * Basis(Vector3.RIGHT, pour_tilt)
			var fwd: Vector3 = h.forward()
			var pos: Vector3
			if holds.has_meta("is_tray"):
				pos = h.global_position + fwd * (h.s.wide + 0.36) + Vector3.UP * (0.58 * h.s.tall + h.soft)
			elif holds.has_meta("heavy"):
				pos = h.global_position + fwd * (h.s.wide + 0.34) + Vector3.UP * (0.46 * h.s.tall + h.soft)
			else:
				pos = h.global_position + fwd * (h.s.wide + 0.30) + Vector3.UP * (0.62 * h.s.tall + h.soft)
			holds.global_transform = Transform3D(item_basis, pos)


func _update_prompt() -> void:
	if not _seen or not is_instance_valid(_prompt_node):
		return
	if is_instance_valid(near_target) and near_target.is_inside_tree() and near_hint != "":
		_prompt_node.visible = true
		var top_y: float = near_target.get_meta("top_y", 0.55)
		_prompt_node.global_position = near_target.global_position + Vector3.UP * (top_y + 0.22)
		_prompt_label.text = near_hint
		var w := clampf(near_hint.length() * 0.042 + 0.18, 0.44, 1.45)
		(_prompt_bg.mesh as QuadMesh).size = Vector2(w, 0.17)
	else:
		_prompt_node.visible = false
