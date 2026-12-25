extends "res://kit/hero.gd"

signal flask_used(left: int)
signal parried_foe(foe: Node)
signal grabbed(by: Node)

const Marks := preload("res://kit/marks.gd")

var flask_max := 4
var flask_sips := 4
var drink_t := 0.0
var _drank := false
var _grab_t := 0.0
var _grab_by: Node3D
var cam_ref: Node3D


func _init(changes := {}) -> void:
	var cfg := {
		"model": "adventurers_2.0/knight",
		"tall": 1.72,
		"wide": 0.34,
		"sneak": 1.4,
		"walk": 2.5,
		"run": 4.9,
		"sprint": 7.1,
		"gain": 22.0,
		"brake": 32.0,
		"turn": 10.5,
		"jump": 1.15,
		"slope": 48.0,
		"step": 0.38,
		"roll": 3.9,
		"roll_time": 0.50,
		"roll_safe": 0.32,
		"stamina": 3.8,
		"lock": 18.0,
		"weapon": "sword",
		"holds": {"right": "adventurers_2.0/sword_1handed", "left": "adventurers_2.0/shield_square"},
		"power": 0.25,
		"reach": 1.72,
		"heavy": 1.95,
		"charge": 0.72,
		"block": true,
		"parry": 0.22,
		"shield": 0.90,
		"crouch": false,
		"carry": false,
		"fall_safe": 8.0,
		"bottom": -24.0,
		"mercy": 0.72,
		"dead": 1.45,
		"lives": 0,
	}
	cfg.merge(changes, true)
	super._init("swordsman", cfg)


func _ready() -> void:
	super._ready()
	if "y" not in pad.uses:
		pad.uses.append("y")
	# Heavy deliberate sword timings
	fight.blows = [
		{"play": "attack1", "wind": 0.18, "hit": 0.13, "rest": 0.26, "arc": 135.0, "reach": 1.0, "power": 1.0, "push": 3.2, "lunge": 2.5},
		{"play": "attack2", "wind": 0.16, "hit": 0.13, "rest": 0.26, "arc": 155.0, "reach": 1.05, "power": 1.05, "push": 3.4, "lunge": 2.6},
		{"play": "attack3", "wind": 0.26, "hit": 0.15, "rest": 0.38, "arc": 120.0, "reach": 1.25, "power": 1.65, "push": 6.5, "lunge": 4.0},
	]
	fended.connect(_on_fended)
	struck.connect(_on_struck)


func set_flask_max(n: int) -> void:
	flask_max = maxi(1, n)
	flask_sips = flask_max


func refill_flask() -> void:
	flask_sips = flask_max
	flask_used.emit(flask_sips)


func _physics_process(d: float) -> void:
	if mode == "dead" or mode == "off":
		drink_t = 0.0
		_grab_t = 0.0
		super._physics_process(d)
		return
	if _grab_t > 0.0:
		_grab_t -= d
		velocity = Vector3.ZERO
		if is_instance_valid(_grab_by):
			var hold_pos := _grab_by.global_position + (-_grab_by.global_basis.z) * 1.15 + Vector3(0, 0.55, 0)
			global_position = global_position.lerp(hold_pos, minf(1.0, 14.0 * d))
		look.step(d)
		if _grab_t <= 0.0:
			var away := (global_position - _grab_by.global_position) if is_instance_valid(_grab_by) else -forward()
			away = Vector3(away.x, 0.0, away.z).normalized()
			if away.length_squared() < 0.01:
				away = -forward()
			velocity = away * 7.5 + Vector3.UP * 3.6
			_go("stun")
			_grab_by = null
		return
	super._physics_process(d)
	# Holding shield costs subtle stamina and slows stamina recovery
	if fight.blocking:
		wind = maxf(0.0, wind - 0.032 * d)
		_rest = minf(_rest, 0.36)
		if wind <= 0.01:
			_tired = true
			fight.blocking = false
	# Ash Flask on button Y
	if drink_t > 0.0:
		drink_t -= d
		velocity.x *= 0.65
		velocity.z *= 0.65
		fight.stop()
		if not _drank and drink_t <= 0.24:
			_drank = true
			flask_sips = maxi(0, flask_sips - 1)
			heal(0.50, "drank ash flask")
			Marks.burst(get_parent(), chest(), "stars", 1.15, Color(1.0, 0.72, 0.22))
			Marks.wave(get_parent(), global_position, 2.0, 0.35, Color(1.0, 0.72, 0.22), 0.4)
			flask_used.emit(flask_sips)
	elif pad.pressed("y") and mode == "ground" and not fight.busy() and flask_sips > 0 and health < 0.99:
		drink_t = 0.54
		_drank = false
		fight.stop()
		look.act("eat", 0.54)


func take_hit(share: float, from = null, why := "", push := 4.0) -> bool:
	var was_drinking := drink_t > 0.0
	var got := super.take_hit(share, from, why, push)
	if got:
		if was_drinking:
			drink_t = 0.0
		if is_instance_valid(cam_ref) and cam_ref.has_method("shake"):
			cam_ref.shake(clampf(0.22 + share * 0.9, 0.2, 0.65))
	return got


func take_unblockable_hit(share: float, from = null, why := "", push := 6.0, is_grab := false) -> bool:
	if mode in ["dead", "off"] or safe > 0.0 or _grab_t > 0.0:
		return false
	if mode == "roll" and time < s.roll_safe:
		return false
	var at: Vector3 = from.global_position if from is Node3D else from if from is Vector3 else global_position - forward()
	var away := global_position - at
	away = Vector3(away.x, 0, away.z).normalized()
	if away.length_squared() < 0.01:
		away = -forward()
	if fight.blocking:
		wind = maxf(0.0, wind - 0.35)
		fight.blocking = false
	drink_t = 0.0
	safe = s.mercy + (0.45 if is_grab else 0.0)
	hands.jolt(push)
	hurt.emit(share, why)
	look.hit(at)
	Marks.burst(get_parent(), chest(), "blood", 1.25)
	if is_instance_valid(cam_ref) and cam_ref.has_method("shake"):
		cam_ref.shake(0.55 if is_grab else 0.42)
	_lose(share, why)
	if mode == "dead":
		return true
	fight.stop()
	if is_grab and from is Node3D:
		_grab_by = from
		_grab_t = 0.48
		velocity = Vector3.ZERO
		look.act("hit", 0.48)
		grabbed.emit(from)
	else:
		velocity = away * push + UP * minf(push * 0.55, 6.0)
		_go("stun")
	return true


func _on_fended(from, parried: bool) -> void:
	if parried:
		wind = minf(1.0, wind + 0.25)
		stall = 0.09
		Marks.wave(get_parent(), global_position + Vector3.UP * 0.85, 2.4, 0.28, Color(1.0, 0.88, 0.32), 0.35)
		Marks.burst(get_parent(), chest() + forward() * 0.5, "stars", 1.2, Color(1.0, 0.9, 0.35))
		if is_instance_valid(cam_ref) and cam_ref.has_method("shake"):
			cam_ref.shake(0.28)
		if from is Node:
			parried_foe.emit(from)
	elif is_instance_valid(cam_ref) and cam_ref.has_method("shake"):
		cam_ref.shake(0.14)


func _on_struck(_who: Node, share: float) -> void:
	if is_instance_valid(cam_ref) and cam_ref.has_method("shake"):
		cam_ref.shake(0.12 if share < 0.4 else 0.24)
