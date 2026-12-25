extends CharacterBody3D

const Pad := preload("res://kit/hero_pad.gd")
const Marks := preload("res://kit/marks.gd")

signal kicked(player, kind: String)
signal tackled_hit(attacker, victim)

var s := {
	"tall": 1.72, "wide": 0.34,
	"walk": 3.4, "run": 6.6, "sprint": 9.3,
	"gain": 28.0, "brake": 25.0, "turn": 13.0,
	"jump": 1.65, "gravity": 25.0,
	"stamina_drain": 0.30, "stamina_regen": 0.24,
}

var pad := Pad.new()
var is_human := false
var side := "me"
var role := "captain"  # "captain", "winger", "keeper"
var title := "Player"
var team_color := Color(0.18, 0.56, 0.96)
var accent_color := Color(1.0, 0.86, 0.25)
var model_id := "ultimatemodularcharacters/casual_character"

var tall := 1.72
var mode := "ground"  # "ground", "air", "tackle", "feint", "dive", "stun", "celebrate", "off"
var mode_time := 0.0
var face := 0.0
var view := 0.0
var view_up := 0.0
var face_view := false
var foe: Node3D = null
var fight = null
var look = null  # tiny proxy so kit/cam.gd fade works cleanly

var sprinting := false
var shielding := false
var wind := 1.0
var breath := 1.0
var tired := false
var charging := false
var charge_time := 0.0
var charge_max := 0.92
var precharge_grace := 0.0
var telegraph_kind := ""  # "", "tackle", "power", "lob"
var telegraph_time := 0.0

var tackle_dir := Vector3.FORWARD
var dive_dir := Vector3.RIGHT
var tackle_cd := 0.0
var feint_cd := 0.0
var header_cd := 0.0
var stun_safe := 0.0
var wet_pitch := false
var speed_mul := 1.0
var _skid_cd := 0.0
var _jump_buf := 0.0
var _coyote := 0.0
var _anim_lock := 0.0
var _anim_now := ""
var _pass_hint_on := false
var _open_signal := false

var _model: Node3D
var _body_pivot := Node3D.new()
var _ring: MeshInstance3D
var _ring_mat: StandardMaterial3D
var _charge_ring: MeshInstance3D
var _charge_mat: StandardMaterial3D
var _pass_ring: MeshInstance3D
var _badge: Label3D
var _seen := DisplayServer.get_name() != "headless"


class LookProxy extends RefCounted:
	var hidden := false
	var model: Node3D = null


func setup(cfg: Dictionary) -> void:
	is_human = cfg.get("human", false)
	side = cfg.get("side", "me")
	role = cfg.get("role", "captain")
	title = cfg.get("title", "Player")
	team_color = cfg.get("color", Color(0.18, 0.56, 0.96))
	accent_color = cfg.get("accent", Color(1.0, 0.88, 0.3))
	model_id = cfg.get("model", "ultimatemodularcharacters/casual_character")
	wet_pitch = cfg.get("wet", false)
	speed_mul = cfg.get("speed_mul", 1.0)
	name = title.validate_node_name()
	pad.human = is_human
	pad.uses = ["a", "b", "x", "y", "l", "r", "zl", "zr"]

	if is_human:
		for k: String in ["run", "sprint", "walk", "jump", "gravity", "gain", "brake", "turn"]:
			var fk := "run" if k in ["sprint", "walk"] else k
			s[k] *= Yard.feel.get(fk, 1.0)
	tall = s.tall

	collision_layer = 2 if is_human else 4
	collision_mask = 1 | 2 | 4
	floor_max_angle = deg_to_rad(45.0)
	wall_min_slide_angle = 0.0

	var col := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = s.wide
	cap.height = tall
	col.shape = cap
	col.position.y = tall * 0.5
	add_child(col)

	add_child(_body_pivot)
	_build_visual()

	look = LookProxy.new()
	look.model = _model

	if is_human:
		Yard.me = self
		Yard.tall = tall


func _build_visual() -> void:
	if not _seen:
		return
	_model = Lib.make(model_id, tall)
	_body_pivot.add_child(_model)

	# Clean team kit tinting on torso/garments (no rigid chest cylinder that clips when leaning/diving!)
	var meshes := _model.find_children("*", "MeshInstance3D", true, false)
	for m in meshes:
		if not m is MeshInstance3D or m.mesh == null:
			continue
		var mname := m.name.to_lower()
		for si in m.mesh.get_surface_count():
			var orig: Material = m.get_active_material(si)
			if not orig is StandardMaterial3D:
				continue
			var sname: String = str(m.mesh.surface_get_name(si)).to_lower() if m.mesh.has_method("surface_get_name") else ""
			var tag: String = mname + " " + sname
			if "skin" in tag or "face" in tag or "head" in tag or "hair" in tag or "eye" in tag:
				continue
			var dup: StandardMaterial3D = orig.duplicate()
			if "shirt" in tag or "torso" in tag or "top" in tag or "jacket" in tag or "hoodie" in tag or "vest" in tag or "body" in tag or "dress" in tag or "armor" in tag or "cloth" in tag:
				dup.albedo_color = dup.albedo_color.lerp(team_color, 0.84)
			elif "pant" in tag or "short" in tag or "leg" in tag or "trouser" in tag:
				dup.albedo_color = dup.albedo_color.lerp(team_color.darkened(0.32), 0.62)
			else:
				dup.albedo_color = dup.albedo_color.lerp(team_color, 0.42)
			m.set_surface_override_material(si, dup)

	# Ground ring under feet
	_ring = MeshInstance3D.new()
	var rm := TorusMesh.new()
	rm.inner_radius = 0.44 if is_human else 0.36
	rm.outer_radius = 0.56 if is_human else 0.45
	rm.rings = 18
	rm.ring_segments = 6
	_ring.mesh = rm
	_ring.position.y = 0.03
	_ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_ring_mat = StandardMaterial3D.new()
	_ring_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_ring_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_ring_mat.albedo_color = Color(accent_color if is_human else team_color, 0.88 if is_human else 0.55)
	_ring.material_override = _ring_mat
	add_child(_ring)

	# Shot charge / telegraph ring
	_charge_ring = MeshInstance3D.new()
	var cm := TorusMesh.new()
	cm.inner_radius = 0.58
	cm.outer_radius = 0.76
	cm.rings = 20
	cm.ring_segments = 6
	_charge_ring.mesh = cm
	_charge_ring.position.y = 0.05
	_charge_ring.visible = false
	_charge_ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_charge_mat = StandardMaterial3D.new()
	_charge_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_charge_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_charge_mat.albedo_color = Color(1.0, 0.9, 0.2, 0.9)
	_charge_ring.material_override = _charge_mat
	add_child(_charge_ring)

	# Pass target highlight ring (shown on teammate you are pointing at)
	_pass_ring = MeshInstance3D.new()
	var pm := TorusMesh.new()
	pm.inner_radius = 0.62
	pm.outer_radius = 0.78
	pm.rings = 20
	pm.ring_segments = 6
	_pass_ring.mesh = pm
	_pass_ring.position.y = 0.045
	_pass_ring.visible = false
	_pass_ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var pmat := StandardMaterial3D.new()
	pmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	pmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	pmat.albedo_color = Color(0.25, 1.0, 0.55, 0.92)
	_pass_ring.material_override = pmat
	add_child(_pass_ring)

	# Overhead crisp role badge (fades out within 2.8m of camera so it never crowds the lens!)
	_badge = Label3D.new()
	_badge.text = "YOU" if is_human else ("GK" if role == "keeper" else title)
	_badge.font_size = 44 if is_human else 32
	_badge.outline_size = 12
	_badge.pixel_size = 0.0052
	_badge.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	_badge.no_depth_test = false
	_badge.visibility_range_begin = 2.8
	_badge.visibility_range_begin_margin = 0.6
	_badge.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_SELF
	_badge.visible = false
	_badge.modulate = Color(1.0, 0.94, 0.35) if is_human else (Color(0.65, 0.92, 1.0) if side == "me" else Color(1.0, 0.72, 0.65))
	_badge.position.y = tall + 0.36
	add_child(_badge)


func swap_rival_look(new_title: String, new_color: Color, new_accent: Color, new_model: String) -> void:
	title = new_title
	team_color = new_color
	accent_color = new_accent
	model_id = new_model
	if not _seen:
		return
	for c in _body_pivot.get_children():
		c.queue_free()
	if _ring:
		_ring.queue_free()
		_ring = null
	if _charge_ring:
		_charge_ring.queue_free()
		_charge_ring = null
	if _pass_ring:
		_pass_ring.queue_free()
		_pass_ring = null
	if _badge:
		_badge.queue_free()
		_badge = null
	_anim_now = ""
	_build_visual()
	set_badge_visible(true)
	look.model = _model


func eye() -> Vector3:
	return global_position + Vector3.UP * (tall * 0.92)


func chest() -> Vector3:
	return global_position + Vector3.UP * (tall * 0.62)


func forward() -> Vector3:
	return Vector3(-sin(face), 0.0, -cos(face))


func set_badge_visible(on: bool) -> void:
	if _seen and is_instance_valid(_badge):
		_badge.visible = on


func set_pass_highlight(on: bool) -> void:
	_pass_hint_on = on
	if _seen and is_instance_valid(_pass_ring):
		_pass_ring.visible = on


func set_open_signal(on: bool) -> void:
	_open_signal = on
	if _seen and is_instance_valid(_badge) and not is_human and side == "me":
		_badge.text = "OPEN!" if on else ("GK" if role == "keeper" else title)
		_badge.modulate = Color(0.35, 1.0, 0.55) if on else Color(0.65, 0.92, 1.0)


func put(at: Vector3, yaw := 0.0) -> void:
	global_position = at
	velocity = Vector3.ZERO
	face = yaw
	rotation.y = yaw
	mode = "ground"
	mode_time = 0.0
	charging = false
	charge_time = 0.0
	precharge_grace = 0.0
	telegraph_kind = ""
	telegraph_time = 0.0
	sprinting = false
	shielding = false
	_body_pivot.rotation = Vector3.ZERO
	_body_pivot.position = Vector3.ZERO
	reset_physics_interpolation()


func set_telegraph(kind: String, duration := 0.35) -> void:
	telegraph_kind = kind
	telegraph_time = duration


func get_wish_world() -> Vector3:
	if not is_human:
		return pad.way
	if pad.stick.length() < 0.08:
		return Vector3.ZERO
	var cam := get_viewport().get_camera_3d()
	var basis_y := cam.global_rotation.y if cam else face
	var fwd := Vector3(-sin(basis_y), 0.0, -cos(basis_y))
	var right := Vector3(cos(basis_y), 0.0, -sin(basis_y))
	var w := right * pad.stick.x - fwd * pad.stick.y
	if w.length() > 1.0:
		w = w.normalized()
	return w


func start_tackle(dir: Vector3) -> void:
	if tackle_cd > 0.0 or mode in ["tackle", "dive", "stun", "off"]:
		return
	var d := Vector3(dir.x, 0.0, dir.z)
	if d.length_squared() < 0.01:
		d = forward()
	else:
		d = d.normalized()
	tackle_dir = d
	face = atan2(-d.x, -d.z)
	rotation.y = face
	mode = "tackle"
	mode_time = 0.0
	tackle_cd = 0.85
	wind = maxf(0.0, wind - 0.16)
	var spd := (12.2 if wet_pitch else 10.6) * speed_mul
	velocity = d * spd
	_play_once("slide", 0.42)
	if is_human:
		Yard.did("slide")
	if _seen:
		Marks.burst(get_parent(), global_position + Vector3(0, 0.12, 0), "dust", 0.9)


func start_feint(dir: Vector3) -> void:
	if feint_cd > 0.0 or mode in ["tackle", "dive", "stun", "off"]:
		return
	var d := Vector3(dir.x, 0.0, dir.z)
	if d.length_squared() < 0.01:
		d = forward()
	else:
		d = d.normalized()
	var perp := Vector3(-d.z, 0.0, d.x)
	var dodge_dir := (d + perp * (0.45 if fmod(mode_time * 7.0, 2.0) < 1.0 else -0.45)).normalized()
	face = atan2(-d.x, -d.z)
	rotation.y = face
	mode = "feint"
	mode_time = 0.0
	feint_cd = 0.72
	stun_safe = maxf(stun_safe, 0.28)
	wind = maxf(0.0, wind - 0.12)
	velocity = dodge_dir * (9.6 * speed_mul)
	_play_once("roll", 0.34)
	if _seen:
		Marks.burst(get_parent(), global_position + Vector3(0, 0.15, 0), "dust", 0.55)


func start_dive(dir: Vector3) -> void:
	if mode in ["dive", "stun", "off"]:
		return
	var d := Vector3(dir.x, 0.0, dir.z)
	if d.length_squared() < 0.01:
		d = Vector3.RIGHT
	else:
		d = d.normalized()
	dive_dir = d
	face = atan2(-d.x, -d.z)
	rotation.y = face
	mode = "dive"
	mode_time = 0.0
	velocity = d * (9.8 * speed_mul) + Vector3(0.0, 3.6, 0.0)
	_play_once("jump", 0.55)
	if _seen:
		Marks.burst(get_parent(), global_position + Vector3(0, 0.2, 0), "dust", 0.9)


func knock_stun(from_pos: Vector3, push := 6.5, duration := 0.58) -> bool:
	if stun_safe > 0.0 or mode in ["stun", "off", "celebrate"]:
		return false
	var away := global_position - from_pos
	away.y = 0.0
	if away.length_squared() < 0.001:
		away = -forward()
	else:
		away = away.normalized()
	velocity = away * push + Vector3(0.0, 2.4, 0.0)
	mode = "stun"
	mode_time = 0.0
	stun_safe = duration + 0.55
	charging = false
	charge_time = 0.0
	_play_once("hit", duration)
	if _seen:
		Marks.burst(get_parent(), global_position + Vector3(0, 0.9, 0), "sparks", 0.8)
		Marks.dizzy(self, tall + 0.15, duration)
	return true


func play_kick_anim(kind: String) -> void:
	if kind == "header":
		_play_once("attack1", 0.30)
	elif kind == "lob":
		_play_once("kick", 0.34)
	elif kind == "power":
		_play_once("kick", 0.40)
	else:
		_play_once("kick", 0.26)
	kicked.emit(self, kind)


func celebrate() -> void:
	mode = "celebrate"
	mode_time = 0.0
	charging = false
	charge_time = 0.0
	velocity = Vector3.ZERO
	_play_once("cheer", 1.3)


func _play_once(clip: String, secs: float) -> void:
	_anim_lock = secs
	if not _seen or _model == null:
		return
	var got := Lib.can(_model, clip)
	if got == "":
		got = Lib.can(_model, "attack1")
	if got:
		var l := Lib.play(_model, got, 0.06, 1.0)
		if secs > 0.05 and l > 0.05:
			Lib.play(_model, got, 0.06, clampf(l / secs, 0.6, 2.5))
		_anim_now = got


func step_physics(d: float, court_half: Vector2, has_ball: bool) -> void:
	pad.read()
	mode_time += d
	tackle_cd = maxf(0.0, tackle_cd - d)
	feint_cd = maxf(0.0, feint_cd - d)
	header_cd = maxf(0.0, header_cd - d)
	stun_safe = maxf(0.0, stun_safe - d)
	_skid_cd = maxf(0.0, _skid_cd - d)
	_jump_buf = maxf(0.0, _jump_buf - d)
	_anim_lock = maxf(0.0, _anim_lock - d)
	precharge_grace = maxf(0.0, precharge_grace - d)
	if telegraph_time > 0.0:
		telegraph_time = maxf(0.0, telegraph_time - d)
		if telegraph_time <= 0.0:
			telegraph_kind = ""

	if mode == "off" or mode == "celebrate":
		velocity.x = move_toward(velocity.x, 0.0, 18.0 * d)
		velocity.z = move_toward(velocity.z, 0.0, 18.0 * d)
		if not is_on_floor():
			velocity.y -= s.gravity * d
		move_and_slide()
		_update_visuals(d)
		return

	if pad.pressed("a"):
		_jump_buf = 0.14

	var wish := get_wish_world()
	var wish_len := wish.length()
	var wish_dir := wish / wish_len if wish_len > 0.01 else Vector3.ZERO

	# Stamina & Sprint
	shielding = pad.down("zl") and has_ball and mode == "ground"
	var want_sprint := pad.down("r") and wish_len > 0.35 and not shielding and mode in ["ground", "air"]
	if tired:
		sprinting = false
		wind = minf(1.0, wind + s.stamina_regen * 0.9 * d)
		if wind >= 0.32:
			tired = false
	elif want_sprint and wind > 0.02:
		sprinting = true
		wind = maxf(0.0, wind - s.stamina_drain * d)
		if wind <= 0.02:
			tired = true
			sprinting = false
			if is_human:
				Yard.did("stamina gone")
	else:
		sprinting = false
		var regen: float = float(s.stamina_regen) * (1.25 if wish_len < 0.15 else 0.85)
		wind = minf(1.0, wind + regen * d)

	match mode:
		"tackle":
			var slide_brake := 13.5 if wet_pitch else 19.0
			velocity.x = move_toward(velocity.x, 0.0, slide_brake * d)
			velocity.z = move_toward(velocity.z, 0.0, slide_brake * d)
			if not is_on_floor():
				velocity.y -= s.gravity * d
			if mode_time >= (0.48 if wet_pitch else 0.42):
				mode = "ground" if is_on_floor() else "air"
				mode_time = 0.0
		"feint":
			velocity.x = move_toward(velocity.x, 0.0, 12.0 * d)
			velocity.z = move_toward(velocity.z, 0.0, 12.0 * d)
			if not is_on_floor():
				velocity.y -= s.gravity * d
			if mode_time >= 0.28:
				mode = "ground" if is_on_floor() else "air"
				mode_time = 0.0
		"dive":
			velocity.x = move_toward(velocity.x, 0.0, 9.5 * d)
			velocity.z = move_toward(velocity.z, 0.0, 9.5 * d)
			velocity.y -= s.gravity * 0.82 * d
			if mode_time >= 0.62:
				mode = "ground" if is_on_floor() else "air"
				mode_time = 0.0
		"stun":
			velocity.x = move_toward(velocity.x, 0.0, 14.0 * d)
			velocity.z = move_toward(velocity.z, 0.0, 14.0 * d)
			velocity.y -= s.gravity * d
			if mode_time >= 0.56 and is_on_floor():
				mode = "ground"
				mode_time = 0.0
		_:
			if is_on_floor():
				_coyote = 0.11
				mode = "ground"
			else:
				_coyote = maxf(0.0, _coyote - d)
				mode = "air"

			var top_spd: float = (s.sprint if sprinting else (s.walk if shielding else s.run)) * speed_mul
			if has_ball and not shielding:
				top_spd *= 0.93
			if charging:
				top_spd *= 0.80
			var target_v := wish_dir * (top_spd * lerpf(0.28, 1.0, wish_len)) if wish_len > 0.05 else Vector3.ZERO

			var hv := Vector3(velocity.x, 0.0, velocity.z)
			# Detect high-speed turn skid
			if is_on_floor() and hv.length() > s.run * 0.82 and wish_len > 0.65 and hv.normalized().dot(wish_dir) < -0.55 and _skid_cd <= 0.0:
				_skid_cd = 0.55
				if is_human:
					Yard.did("skid")
				if _seen:
					Marks.burst(get_parent(), global_position + Vector3(0, 0.1, 0), "dust", 0.65)

			var accel: float = (s.gain if target_v.length_squared() > hv.length_squared() else s.brake) * (0.68 if wet_pitch else 1.0)
			if not is_on_floor():
				accel *= 0.52
			hv = hv.move_toward(target_v, accel * d)
			velocity.x = hv.x
			velocity.z = hv.z

			if wish_len > 0.1:
				var want_yaw := atan2(-wish_dir.x, -wish_dir.z)
				face = lerp_angle(face, want_yaw, clampf(s.turn * d, 0.0, 1.0))
				rotation.y = face

			if _jump_buf > 0.0 and _coyote > 0.0:
				_jump_buf = 0.0
				_coyote = 0.0
				var jh: float = s.jump * (1.12 if sprinting else 1.0)
				velocity.y = sqrt(2.0 * s.gravity * jh)
				mode = "air"
				mode_time = 0.0
				_play_once("jump", 0.36)
				if is_human and sprinting and hv.length() > s.run * 0.95:
					Yard.did("long jump")

			if not is_on_floor():
				velocity.y -= s.gravity * d
			elif velocity.y < 0.0:
				velocity.y = -0.2

	move_and_slide()

	# Keep players inside playable pitch bounds cleanly
	var margin: float = float(s.wide) + 0.06
	global_position.x = clampf(global_position.x, -court_half.x + margin, court_half.x - margin)
	global_position.z = clampf(global_position.z, -court_half.y + margin, court_half.y - margin)
	if global_position.y < -0.5:
		global_position.y = 0.05
		velocity.y = 0.0

	_update_visuals(d)


func _update_visuals(d: float) -> void:
	if not _seen:
		return
	if is_instance_valid(_badge):
		_badge.visible = not get_tree().paused

	# Dynamic lean & dive tilt
	var target_rot := Vector3.ZERO
	var target_pos := Vector3.ZERO
	if mode == "dive":
		target_rot = Vector3(-1.18, 0.0, 0.0)
		target_pos = Vector3(0.0, 0.42, 0.0)
	elif mode == "tackle":
		target_rot = Vector3(0.55, 0.0, 0.0)
		target_pos = Vector3(0.0, -0.18, 0.0)
	elif mode == "stun":
		target_rot = Vector3(0.28 * sin(mode_time * 18.0), 0.0, 0.22 * cos(mode_time * 16.0))
	else:
		var spd := Vector2(velocity.x, velocity.z).length()
		target_rot.x = -clampf(spd / 22.0, 0.0, 0.24)
		if shielding:
			target_pos.y = -0.08
	_body_pivot.rotation = _body_pivot.rotation.lerp(target_rot, clampf(14.0 * d, 0.0, 1.0))
	_body_pivot.position = _body_pivot.position.lerp(target_pos, clampf(14.0 * d, 0.0, 1.0))

	# Charge or telegraph ring visuals
	if is_instance_valid(_charge_ring):
		if charging:
			_charge_ring.visible = true
			var k := clampf(charge_time / charge_max, 0.0, 1.0)
			var sc := lerpf(0.65, 1.45, k)
			_charge_ring.scale = Vector3(sc, 1.0, sc)
			if k > 0.52 and k < 0.88:
				_charge_mat.albedo_color = Color(1.0, 0.88, 0.15, 0.95)
			elif k >= 0.88:
				_charge_mat.albedo_color = Color(1.0, 0.35, 0.12, 0.95)
			else:
				_charge_mat.albedo_color = Color(0.35, 0.95, 0.45, 0.85)
		elif telegraph_time > 0.0:
			_charge_ring.visible = true
			var pulse := 1.0 + 0.2 * sin(mode_time * 24.0)
			_charge_ring.scale = Vector3(pulse, 1.0, pulse)
			_charge_mat.albedo_color = Color(1.0, 0.28, 0.18, 0.92) if telegraph_kind == "tackle" else (Color(1.0, 0.78, 0.15, 0.95) if telegraph_kind == "power" else Color(0.4, 0.85, 1.0, 0.9))
		else:
			_charge_ring.visible = false

	# Locomotion animations
	if _model == null or _anim_lock > 0.0:
		return
	var spd := Vector2(velocity.x, velocity.z).length()
	var want := "idle"
	var rate := 1.0
	if mode == "air":
		want = "fall" if velocity.y < -1.0 else "jump"
	elif shielding and spd < 1.2:
		want = "block"
	elif sprinting and spd > 4.5:
		want = "sprint"
		rate = clampf(spd / 4.2, 0.9, 2.2)
	elif spd > 2.4:
		want = "run"
		rate = clampf(spd / 3.2, 0.8, 2.0)
	elif spd > 0.35:
		want = "walk"
		rate = clampf(spd / 1.4, 0.7, 1.8)
	elif _open_signal:
		want = "wave"
	Lib.play(_model, want, 0.12, rate)
	_anim_now = want
