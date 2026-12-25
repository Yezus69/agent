extends "res://play/ashen_keep/foes.gd"

signal phase_changed(phase: int)
signal arena_awakened

var boss_title := "Vaelen, Ashen Lord of the Keep"
var phase := 1
var engaged := false
var _trans_t := 0.0
var _late_flash := false
var _phase1_attacks := []
var _phase2_attacks := []


func _init(cfg := {}) -> void:
	var base := {
		"_base": "giant",
		"names": "Ashen Lord",
		"look": ["skeletons_1.0/skeleton_warrior"],
		"holds": {"right": "fantasy_weapons_bits/halberd"},
		"tint": Color(0.35, 0.14, 0.10),
		"body_scale": Vector3(1.18, 1.0, 1.15),
		"tall": 2.75,
		"wide": 0.68,
		"hearts": 16.0,
		"weight": 4.2,
		"poise": 5.2,
		"guard": 0.0,
		"walk": 1.75,
		"run": 4.2,
		"turn": 6.5,
		"sight": 26.0,
		"cone": 360.0,
		"hearing": 16.0,
		"leash": 34.0,
		"nerve": 99.0,
		"calls": 0.0,
		"gap": 1.20,
		"circle": 0.55,
		"bleeds": "sparks",
		"ember_value": 1000,
		"respawns": false,
		"attacks": _make_phase1(),
	}
	base.merge(cfg, true)
	super._init("ashen_lord", base)
	_phase1_attacks = attacks.duplicate(true)
	_phase2_attacks = _make_phase2()


static func _make_phase1() -> Array:
	return [
		# Wide horizontal sweep (parryable / rollable)
		{"name": "sweep", "do": "swing", "clip": "attack2", "wind": 0.64, "hit": 0.18, "rest": 0.85, "reach": 3.2, "arc": 210.0, "hurts": 0.29, "push": 6.5, "dash": 2.8, "odds": 1.25},
		# Delayed overhead strike: raises weapon, holds trembling (late), punishes early panic rolls, leaves wide punish opening!
		{"name": "late_strike", "do": "swing", "clip": "heavy", "wind": 0.50, "late": 0.54, "hit": 0.18, "rest": 1.20, "reach": 3.3, "arc": 135.0, "hurts": 0.40, "push": 8.0, "dash": 3.8, "mark": true, "odds": 1.15, "wait": 2.6},
		# High leap across the Great Hall with ground ring and punish recovery
		{"name": "leap", "do": "leap", "clip": "slam", "wind": 0.68, "air": 0.66, "hit": 0.18, "rest": 1.25, "near": 3.6, "far": 12.8, "reach": 2.85, "hurts": 0.36, "push": 8.5, "mark": true, "red": true, "wait": 5.2, "odds": 1.0},
		# Unblockable grab lunge: red glow + lane warning; if missed, boss stumbles wide open!
		{"name": "grab", "do": "lunge", "clip": "attack3", "wind": 0.82, "hit": 0.30, "rest": 1.40, "near": 1.5, "far": 5.4, "reach": 1.4, "dash": 8.6, "hurts": 0.46, "push": 8.0, "mark": true, "red": true, "grab": true, "wait": 6.0, "odds": 0.9},
	]


static func _make_phase2() -> Array:
	return [
		# Phase 2 Sweep chains straight into Delayed Judgment finisher!
		{"name": "sweep_chain", "do": "swing", "clip": "attack2", "wind": 0.54, "hit": 0.17, "rest": 0.22, "reach": 3.3, "arc": 220.0, "hurts": 0.30, "push": 6.0, "dash": 3.2, "then": "late_strike", "odds": 1.25},
		{"name": "late_strike", "do": "swing", "clip": "heavy", "wind": 0.44, "late": 0.56, "hit": 0.18, "rest": 1.20, "reach": 3.45, "arc": 145.0, "hurts": 0.42, "push": 8.5, "dash": 4.4, "mark": true, "red": true, "odds": 1.0, "wait": 2.4},
		# Phase 2 Leap Slam unleashes an expanding ember shockwave!
		{"name": "cinder_leap", "do": "leap", "clip": "slam", "wind": 0.62, "air": 0.62, "hit": 0.18, "rest": 1.25, "near": 3.4, "far": 13.5, "reach": 2.95, "wave": 8.5, "hurts": 0.36, "push": 9.0, "mark": true, "red": true, "wait": 4.8, "odds": 1.15},
		# Unblockable Cinder Grab
		{"name": "grab", "do": "lunge", "clip": "attack3", "wind": 0.74, "hit": 0.32, "rest": 1.40, "near": 1.4, "far": 5.8, "reach": 1.45, "dash": 9.2, "hurts": 0.48, "push": 8.5, "mark": true, "red": true, "grab": true, "wait": 5.5, "odds": 0.95},
		# Cinder burst slam when crowded
		{"name": "cinder_slam", "do": "slam", "clip": "heavy", "wind": 0.84, "hit": 0.18, "rest": 1.30, "near": 0.0, "far": 3.3, "reach": 3.3, "wave": 7.5, "hurts": 0.36, "push": 9.0, "mark": true, "red": true, "wait": 6.0, "odds": 0.75},
	]


func _ready() -> void:
	super._ready()
	hearts_max = roundf(lerpf(18.0, 30.0, Yard.hard))
	hearts = hearts_max
	if body:
		_dress_ashen_lord()


func _dress_ashen_lord() -> void:
	var sk := body.find_children("*", "Skeleton3D", true, false)
	if sk.is_empty():
		return
	var bones: Skeleton3D = sk[0]
	var head_idx := -1
	var chest_idx := -1
	for i in bones.get_bone_count():
		var bn := bones.get_bone_name(i).to_lower()
		if head_idx < 0 and "head" in bn:
			head_idx = i
		if chest_idx < 0 and ("chest" in bn or "spine" in bn):
			chest_idx = i
	var crown_m := StandardMaterial3D.new()
	crown_m.albedo_color = Color(0.18, 0.15, 0.14)
	crown_m.metallic = 0.9
	crown_m.roughness = 0.28
	var ember_m := StandardMaterial3D.new()
	ember_m.albedo_color = Color(1.0, 0.45, 0.10)
	ember_m.emission_enabled = true
	ember_m.emission = Color(1.0, 0.38, 0.08)
	ember_m.emission_energy_multiplier = 3.5
	if head_idx >= 0:
		var hat := BoneAttachment3D.new()
		hat.bone_idx = head_idx
		bones.add_child(hat)
		var ring := MeshInstance3D.new()
		var rm := TorusMesh.new()
		rm.inner_radius = 0.19
		rm.outer_radius = 0.25
		ring.mesh = rm
		ring.material_override = crown_m
		ring.position = Vector3(0, 0.46, 0)
		hat.add_child(ring)
		for k in 7:
			var a := TAU * float(k) / 7.0
			var sp := MeshInstance3D.new()
			var cm := CylinderMesh.new()
			cm.top_radius = 0.008
			cm.bottom_radius = 0.036
			cm.height = 0.28 if k % 2 == 0 else 0.18
			sp.mesh = cm
			sp.material_override = crown_m
			sp.position = Vector3(cos(a) * 0.22, 0.56 + (0.04 if k % 2 == 0 else 0.0), sin(a) * 0.22)
			sp.rotation = Vector3(sin(a) * 0.18, 0.0, -cos(a) * 0.18)
			hat.add_child(sp)
		for sx: float in [-1.0, 1.0]:
			var eye := MeshInstance3D.new()
			var sm := SphereMesh.new()
			sm.radius = 0.045
			eye.mesh = sm
			eye.material_override = ember_m
			eye.position = Vector3(sx * 0.10, 0.25, 0.24)
			hat.add_child(eye)
	if chest_idx >= 0:
		var ch := BoneAttachment3D.new()
		ch.bone_idx = chest_idx
		bones.add_child(ch)
		var core := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.16
		core.mesh = sm
		core.material_override = ember_m
		core.position = Vector3(0, 0.18, 0.04)
		ch.add_child(core)


func awaken(who: Node3D) -> void:
	if dead or engaged:
		return
	engaged = true
	wake(who)
	arena_awakened.emit()


func reset_boss() -> void:
	if dead:
		return
	engaged = false
	phase = 1
	_trans_t = 0.0
	attacks = _phase1_attacks.duplicate(true)
	_tune()
	gap = 1.25
	tint = Color(0.75, 0.28, 0.14)
	if body:
		Marks.glow(body, tint, 0.35)
	reset_to_home()


func _physics_process(d: float) -> void:
	if not engaged and not dead:
		# Wait majestically on the Great Hall dais until the player enters the Hall
		velocity = Vector3.ZERO
		wish = Vector3.ZERO
		if is_instance_valid(Yard.me) and global_position.distance_to(Yard.me.global_position) < 20.0:
			var to := Yard.me.global_position - global_position
			face = rotate_toward(face, atan2(-to.x, -to.z), 3.0 * d)
			rotation.y = face
		return
	if _trans_t > 0.0:
		_trans_t -= d
		velocity = Vector3.ZERO
		wish = Vector3.ZERO
		safe = maxf(safe, 0.2)
		if _trans_t <= 0.0:
			_finish_phase2()
		return
	super._physics_process(d)
	if not dead and phase == 1 and hearts <= hearts_max * 0.5:
		_begin_phase2()


func _begin_phase2() -> void:
	phase = 2
	_trans_t = 1.05
	_unmark()
	guarding = false
	velocity = Vector3.ZERO
	wish = Vector3.ZERO
	_go("open")
	_wait = 1.1
	Marks.burst(get_parent(), global_position + Vector3(0, 1.3, 0), "sparks", 2.4, Color(1.0, 0.45, 0.1))
	Marks.wave(get_parent(), global_position, 9.0, 0.65, Color(1.0, 0.35, 0.08), 1.2)
	if body:
		Marks.glow(body, Color(1.0, 0.32, 0.06), 0.75)
	phase_changed.emit(2)


func _finish_phase2() -> void:
	attacks = _phase2_attacks.duplicate(true)
	_tune()
	gap = 1.02
	tint = Color(1.0, 0.35, 0.08)
	if body:
		Marks.glow(body, tint, 0.55)
	cool = 0.55
	_go("chase" if target else "calm")


func _begin(a: Dictionary) -> void:
	_late_flash = false
	super._begin(a)


func _winding(d: float) -> void:
	# For delayed late_strike, track slightly into the hold and flash right before drop so early rolls are punished honestly
	if now.late > 0.0:
		wish = Vector3.ZERO
		var total: float = now.wind + now.late
		var track_until: float = now.wind + 0.42 * now.late
		if time < track_until and _fine(target):
			known = target.global_position
			var to := known - global_position
			face = rotate_toward(face, atan2(-to.x, -to.z), turn * (0.9 if time < now.wind else 0.45) * d)
			_aim = known
		if is_instance_valid(_marked):
			_marked.fill = clampf(time / total, 0.0, 1.0)
			if time < track_until:
				_marked.rotation.y = face
		if time >= now.wind and not _late_flash:
			_late_flash = true
			Marks.burst(get_parent(), global_position + Vector3(0, tall * 0.85, 0), "sparks", 0.9, Color(1.0, 0.72, 0.2))
		if time >= total:
			_waits[now.id] = clock + int(now.wait * 60.0)
			_go("hit")
			_start = global_position
			_strike_now()
		return
	super._winding(d)


func _on_grab_landed(who: Node3D) -> void:
	Marks.burst(get_parent(), who.global_position + Vector3(0, 1.0, 0), "sparks", 1.8, Color(1.0, 0.25, 0.08))
	Marks.wave(get_parent(), who.global_position, 3.2, 0.35, Color(1.0, 0.22, 0.08), 0.6)


func parried(_by) -> void:
	# Brave players can parry the Ashen Lord's non-red sweeps to stun him open!
	stun(1.55)


func _process(d: float) -> void:
	super._process(d)
	if body == null or dead:
		return
	# Distinct tremble at the apex of the delayed late strike so players can read the pause!
	if mode == "wind" and now.late > 0.0 and time >= now.wind * 0.85:
		body.position.x = sin(_age * 52.0) * 0.055
		body.rotation.x = -0.14
	else:
		body.position.x = 0.0
