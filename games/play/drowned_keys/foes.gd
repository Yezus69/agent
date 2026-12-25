extends CharacterBody3D
## Self-contained tactical dungeon foes for Drowned Keys (lightweight, deterministic, animated):
##   - rear_guard (Aegis Sentinel): frontal tower shield deflects blades; flank behind to hit glowing amber back!
##   - shell_foe  (Carapace Stalker): cracked rocky shell blocks blades; blow up shell with Bomb or Bomb Pod!
##   - pit_lure   (Abyssal Charger): armored juggernaut near a sunken pit; bait its telegraphed charge into the pit!
##   - skeleton / skeleton_mage: patrolling swordsmen & ranged crypt mages.

signal died(foe)

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Shots := preload("res://kit/shots.gd")
const HEART := 0.25

var tactic := "skeleton"
var names := "Drowned Skeleton"
var room_id := -1
var side := "foe"
var tall := 1.78
var wide := 0.45
var hearts_max := 2.5
var hearts := 2.5
var walk_spd := 1.6
var run_spd := 3.6
var sight := 11.5
var level := 0.5

var mode := "calm"  # calm, chase, wind, hit, rest, open, hurt, dead
var dead := false
var time := 0.0
var cool := 0.8
var face := 0.0
var home := Vector3.ZERO
var target: Node3D
var aim_dir := Vector3.FORWARD
var hit_once := false
var burning := 0.0
var burn_tick := 0.0
var fire_mark: Node3D

var shell_intact := false
var shell_node: Node3D
var pit_center := Vector3.ZERO
var pit_half := 0.0
var room_bounds := Rect2()  # World XZ clamp for pit_lure so it stays inside its pit chamber!
var body: Node3D
var model_node: Node3D
var hp_bar: Node3D
var ground_mark: Node3D
var _sleep_tick := 0
var _wander_pt := Vector3.ZERO
var _wander_wait := 1.0
var number := 0

static var _seq := 0
static var _seq_life := -1


func _init(tactic_ := "skeleton", change := {}) -> void:
	tactic = tactic_
	level = change.get("level", Yard.hard)
	match tactic:
		"rear_guard":
			names = "Aegis Sentinel"
			tall = 1.95
			wide = 0.50
			hearts_max = lerpf(2.5, 4.0, level)
			walk_spd = 1.4
			run_spd = 3.2
		"shell_foe":
			names = "Carapace Stalker"
			tall = 1.35
			wide = 0.60
			hearts_max = lerpf(2.0, 3.5, level)
			walk_spd = 1.5
			run_spd = 3.5
		"pit_lure":
			names = "Abyssal Charger"
			tall = 2.45
			wide = 0.62
			hearts_max = 8.0
			walk_spd = 1.8
			run_spd = 3.8
			sight = 16.5
		"skeleton_mage":
			names = "Crypt Mage"
			tall = 1.85
			wide = 0.42
			hearts_max = lerpf(1.8, 3.0, level)
			walk_spd = 1.4
			run_spd = 2.8
		_:
			names = "Drowned Skeleton"
			tall = 1.78
			wide = 0.44
			hearts_max = lerpf(1.8, 3.0, level)
			walk_spd = 1.5
			run_spd = 3.5
	hearts = hearts_max


func _ready() -> void:
	if _seq_life != Yard.life:
		_seq_life = Yard.life
		_seq = 0
	_seq += 1
	number = _seq
	home = global_position
	_wander_pt = home
	face = rotation.y
	shell_intact = (tactic == "shell_foe")

	add_to_group(&"fighter")
	collision_layer = 4
	collision_mask = 1 | 2 | 8
	floor_snap_length = 0.35
	floor_max_angle = deg_to_rad(50.0)
	var cs := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = wide
	cap.height = maxf(tall, wide * 2.1)
	cs.shape = cap
	cs.position.y = cap.height * 0.5
	add_child(cs)

	Yard.thing(self, names, {"hurts": true, "size": Vector3(wide * 2.0, tall, wide * 2.0)})
	if Marks.seen:
		_build_visual()


func _build_visual() -> void:
	body = Node3D.new()
	add_child(body)
	var model_id := "skeletons_1.0/skeleton_warrior"
	match tactic:
		"rear_guard": model_id = "ultimate_animated_characters/knight_male"
		"shell_foe": model_id = "scifiessentialskit/enemy_quadshell"
		"pit_lure": model_id = "ultimate_monsters/orc_skull"
		"skeleton_mage": model_id = "skeletons_1.0/skeleton_mage"
	model_node = Lib.make(model_id, tall)
	if model_node:
		body.add_child(model_node)
		if tactic == "pit_lure":
			Marks.glow(model_node, Color(0.58, 0.22, 0.18), 0.35)
		elif tactic == "rear_guard":
			Marks.glow(model_node, Color(0.22, 0.38, 0.52), 0.25)

	if tactic == "rear_guard":
		var m := Make.new()
		m.color = Color("ffb830")
		m.turned("glow", Vector3(0, 1.12, 0.48), [[0, 0], [0.25, 0.22], [0, 0.54]], 6)
		m.color = Color("3598d8")
		m.box("metal", Vector3(0, 1.05, -0.54), Vector3(1.0, 1.38, 0.14), 0.04)
		body.add_child(m.node())
	elif tactic == "shell_foe":
		var m := Make.new()
		m.color = Color("4c4944")
		m.ball("stone", Vector3(0, 0.78, 0.0), 0.72, 0.78, 12)
		m.color = Color("ff7b29")
		m.ring("glow", Vector3(0, 0.86, 0), 0.66, 0.06, 12)
		shell_node = m.node()
		body.add_child(shell_node)
	elif tactic == "pit_lure":
		var m := Make.new()
		m.color = Color("ff3b28")
		m.ball("glow", Vector3(-0.22, 2.25, -0.3), 0.1)
		m.ball("glow", Vector3(0.22, 2.25, -0.3), 0.1)
		m.color = Color("3b3e46")
		m.ring("metal", Vector3(0, 1.3, 0), 0.66, 0.09, 14)
		body.add_child(m.node())


func forward() -> Vector3:
	return Vector3(-sin(face), 0, -cos(face))


func _physics_process(d: float) -> void:
	if dead:
		time += d
		if time > 1.4:
			queue_free()
		return
	if not is_instance_valid(Yard.me):
		return

	# Cheap distance sleep when hero is > 16m away so 15-25 rooms stay way below 0.35ms/tick!
	_sleep_tick += 1
	var dist_sq := global_position.distance_squared_to(Yard.me.global_position)
	if dist_sq > 260.0:
		if _sleep_tick % 20 != 0:
			return

	time += d
	if cool > 0.0:
		cool -= d
	if burning > 0.0:
		_step_burn(d)

	var to_hero := Yard.me.global_position - global_position
	var flat_to := Vector3(to_hero.x, 0, to_hero.z)
	var dist := flat_to.length()
	var same_fl := absf(to_hero.y) < 2.6

	# Pit lure: once its charge carries it over the open pit, gravity pulls it straight down into the abyss!
	if tactic == "pit_lure" and pit_half > 0.0:
		var pd := Vector2(global_position.x - pit_center.x, global_position.z - pit_center.z).length()
		if mode == "hit" and pd < pit_half - 0.12:
			velocity.x *= 0.25
			velocity.z *= 0.25
			velocity.y = minf(velocity.y, -10.0)
		if pd < pit_half + 0.35 and global_position.y < pit_center.y - 0.65:
			Marks.burst(get_parent(), global_position + Vector3(0, 0.6, 0), "dust", 2.2)
			Marks.burst(get_parent(), global_position + Vector3(0, 1.0, 0), "stars", 1.8, Color(1.0, 0.85, 0.3))
			Yard.did("lure")
			_die("lured into the abyss pit")
			return

	match mode:
		"calm":
			velocity.x = move_toward(velocity.x, 0, 12.0 * d)
			velocity.z = move_toward(velocity.z, 0, 12.0 * d)
			var leash := 16.5 if tactic == "pit_lure" else 11.0
			if same_fl and dist < sight and global_position.distance_to(home) < leash:
				target = Yard.me
				_go("chase")
				Yard.did("chased")
				Marks.say(self, "!", tall + 0.3, Color(1.0, 0.35, 0.15), 0.8)
			else:
				_step_wander(d)
		"chase":
			var max_chase := 18.0 if tactic == "pit_lure" else 15.0
			var max_home := 18.0 if tactic == "pit_lure" else 13.0
			if not same_fl or dist > max_chase or global_position.distance_to(home) > max_home:
				target = null
				_go("calm")
			else:
				var desired := atan2(-flat_to.x, -flat_to.z)
				var turn_r := 3.2 if tactic == "pit_lure" else (2.2 if tactic == "rear_guard" else 6.0)
				face = rotate_toward(face, desired, turn_r * d)
				var want_dist := 6.5 if tactic == "skeleton_mage" else (2.4 if tactic == "pit_lure" else 1.65)
				if dist > want_dist:
					var f := forward()
					# Avoid walking into pit while calmly chasing (only charge runs over pit!)
					if tactic == "pit_lure" and pit_half > 0.0 and _steps_into_pit(f * 1.1):
						var side_v := f.cross(Vector3.UP).normalized()
						velocity.x = side_v.x * walk_spd
						velocity.z = side_v.z * walk_spd
					else:
						velocity.x = f.x * run_spd * lerpf(0.85, 1.1, level)
						velocity.z = f.z * run_spd * lerpf(0.85, 1.1, level)
				else:
					velocity.x = move_toward(velocity.x, 0, 14.0 * d)
					velocity.z = move_toward(velocity.z, 0, 14.0 * d)
				var atk_range := 9.5 if tactic == "skeleton_mage" else (13.5 if tactic == "pit_lure" else (3.5 if tactic in ["rear_guard", "shell_foe"] else 2.1))
				if cool <= 0.0 and dist < atk_range:
					_start_wind(flat_to)
		"wind":
			velocity.x = move_toward(velocity.x, 0, 18.0 * d)
			velocity.z = move_toward(velocity.z, 0, 18.0 * d)
			var wt := _wind_len()
			if time < wt * 0.62:
				face = rotate_toward(face, atan2(-flat_to.x, -flat_to.z), 4.5 * d)
				aim_dir = forward()
				if is_instance_valid(ground_mark):
					ground_mark.rotation.y = face
			if is_instance_valid(ground_mark):
				ground_mark.fill = clampf(time / wt, 0.0, 1.0)
			if time >= wt:
				_clear_mark()
				hit_once = false
				_go("hit")
				if tactic == "skeleton_mage":
					_fire_mage_bolt()
		"hit":
			_step_hit(d)
		"rest":
			velocity.x = move_toward(velocity.x, 0, 14.0 * d)
			velocity.z = move_toward(velocity.z, 0, 14.0 * d)
			if time >= lerpf(1.15, 0.72, level):
				cool = lerpf(1.2, 0.65, level)
				_go("chase")
		"open":
			velocity.x = move_toward(velocity.x, 0, 14.0 * d)
			velocity.z = move_toward(velocity.z, 0, 14.0 * d)
			if time >= _stun_len:
				_go("chase")
		"hurt":
			velocity.x = move_toward(velocity.x, 0, 12.0 * d)
			velocity.z = move_toward(velocity.z, 0, 12.0 * d)
			if time >= 0.32:
				_go("chase")

	# Gravity & floor movement
	if not is_on_floor():
		velocity.y -= 24.0 * d
	else:
		velocity.y = minf(velocity.y, 0.0)
	move_and_slide()
	if tactic == "pit_lure" and room_bounds.size.x > 1.0:
		global_position.x = clampf(global_position.x, room_bounds.position.x, room_bounds.end.x)
		global_position.z = clampf(global_position.z, room_bounds.position.y, room_bounds.end.y)
	rotation.y = face
	_animate()


var _stun_len := 2.0


func _go(m: String) -> void:
	mode = m
	time = 0.0


func _steps_into_pit(offset: Vector3) -> bool:
	var nxt := global_position + offset
	return Vector2(nxt.x - pit_center.x, nxt.z - pit_center.z).length() < pit_half + 0.55


func _step_wander(d: float) -> void:
	_wander_wait -= d
	if _wander_wait > 0.0:
		return
	var to := _wander_pt - global_position
	var flat := Vector3(to.x, 0, to.z)
	if flat.length() < 0.6:
		_wander_wait = 1.6
		var a := Yard.r.randf() * TAU
		_wander_pt = home + Vector3(cos(a), 0, sin(a)) * 2.2
		if tactic == "pit_lure" and pit_half > 0.0 and Vector2(_wander_pt.x - pit_center.x, _wander_pt.z - pit_center.z).length() < pit_half + 1.0:
			_wander_pt = home
		return
	var f := flat.normalized()
	if tactic == "pit_lure" and pit_half > 0.0 and _steps_into_pit(f * 0.9):
		_wander_pt = home
		return
	face = rotate_toward(face, atan2(-f.x, -f.z), 4.0 * d)
	velocity.x = f.x * walk_spd
	velocity.z = f.z * walk_spd


func _wind_len() -> float:
	var base := 0.95 if tactic == "pit_lure" else (0.78 if tactic in ["rear_guard", "skeleton_mage"] else 0.68)
	return base * lerpf(1.18, 0.84, level)


func _start_wind(flat_to: Vector3) -> void:
	aim_dir = flat_to.normalized() if flat_to.length() > 0.05 else forward()
	face = atan2(-aim_dir.x, -aim_dir.z)
	_go("wind")
	_clear_mark()
	if tactic == "pit_lure":
		ground_mark = Marks.ground(self, "lane", global_position, face, 9.5, 2.2, Color(1.0, 0.18, 0.12))
	elif tactic in ["rear_guard", "shell_foe"]:
		ground_mark = Marks.ground(self, "lane", global_position, face, 3.6, 1.8, Color(1.0, 0.55, 0.15))


func _fire_mage_bolt() -> void:
	var from := global_position + Vector3(0, 1.3, 0) + aim_dir * 0.5
	var to := Yard.me.global_position + Vector3(0, 1.0, 0)
	Shots.fire("magic", get_parent(), from, to, {
		"by": self, "side": "foe", "speed": 8.5, "home": 0.6,
		"hurts": 0.14 * lerpf(0.75, 2.25, level), "why": "struck by the Crypt Mage's spell",
	})


func _step_hit(d: float) -> void:
	var dmg := lerpf(0.75, 2.25, level)
	match tactic:
		"pit_lure":
			velocity.x = aim_dir.x * 10.5
			velocity.z = aim_dir.z * 10.5
			if not hit_once and Yard.me.global_position.distance_to(global_position) < 1.75:
				hit_once = true
				Shots.strike(Yard.me, 0.18 * dmg, self, "rammed by the Abyssal Charger", 8.5)
			if is_on_wall() and time > 0.18:
				Marks.burst(get_parent(), global_position + Vector3(0, 1.2, 0), "dust", 1.8)
				stun(2.0)
				return
			if time > 0.85:
				_go("rest")
		"rear_guard", "shell_foe":
			velocity.x = aim_dir.x * 5.8
			velocity.z = aim_dir.z * 5.8
			if not hit_once and Yard.me.global_position.distance_to(global_position) < 1.85:
				hit_once = true
				Shots.strike(Yard.me, 0.13 * dmg, self, "struck by the " + names, 5.0)
			if time > 0.30:
				_go("rest")
		"skeleton_mage":
			if time > 0.35:
				_go("rest")
		_:
			velocity.x = aim_dir.x * 2.5
			velocity.z = aim_dir.z * 2.5
			if not hit_once and Yard.me.global_position.distance_to(global_position) < 2.0:
				hit_once = true
				Shots.strike(Yard.me, 0.11 * dmg, self, "slashed by the " + names, 4.5)
			if time > 0.22:
				_go("rest")


func hit_by_tool(tool_name: String, at: Vector3) -> void:
	if dead:
		return
	if tactic == "shell_foe" and shell_intact:
		if tool_name in ["bombs", "grappling_hook"]:
			crack_shell()
			return
	if tactic == "rear_guard" and tool_name in ["boomerang", "grappling_hook", "bombs"]:
		stun(2.6)
		return
	if tactic != "pit_lure":
		if tool_name == "bombs":
			take_hit(0.75, at, "blown up by a bomb", 8.0)
		elif tool_name == "lantern":
			burn(3.5)
		elif tool_name in ["boomerang", "grappling_hook"]:
			stun(2.2)


func crack_shell() -> void:
	if not shell_intact:
		return
	shell_intact = false
	if is_instance_valid(shell_node):
		shell_node.queue_free()
		shell_node = null
	Marks.burst(get_parent(), global_position + Vector3(0, 0.9, 0), "dust", 1.8)
	Marks.burst(get_parent(), global_position + Vector3(0, 0.9, 0), "sparks", 1.5, Color(1.0, 0.55, 0.15))
	stun(2.8)


func stun(secs: float) -> void:
	if dead:
		return
	_clear_mark()
	_stun_len = secs
	_go("open")
	Yard.did("stun")
	Marks.say(self, "* * *", tall + 0.25, Color(1.0, 0.9, 0.3), secs)


func parried(_by) -> void:
	if tactic != "pit_lure":
		stun(1.8)


func burn(secs := 3.0) -> void:
	if dead or tactic == "pit_lure":
		return
	if burning <= 0.0:
		fire_mark = Marks.flame(self, tall * 0.85)
	burning = maxf(burning, secs)


func _step_burn(d: float) -> void:
	burning -= d
	burn_tick += d
	if burn_tick >= 0.8:
		burn_tick = 0.0
		hearts = maxf(0.0, hearts - 0.5)
		Marks.flash(model_node, Color(1.0, 0.55, 0.2))
		_update_bar()
		if hearts <= 0.01:
			_die("burned")
	if burning <= 0.0 and is_instance_valid(fire_mark):
		fire_mark.queue_free()
		fire_mark = null


func take_hit(amount = 0.25, from = null, _why := "", push := 3.0) -> bool:
	if dead:
		return false
	var at: Vector3 = from.global_position if from is Node3D else (from if from is Vector3 else global_position + forward())
	var lose: float = float(amount) / HEART
	var away := Vector3(global_position.x - at.x, 0, global_position.z - at.z).normalized()
	var chest := global_position + Vector3(0, 0.6 * tall, 0)

	# Tactical armor / shield rules!
	if tactic == "shell_foe" and shell_intact:
		Marks.burst(get_parent(), chest, "sparks", 0.9, Color(0.8, 0.9, 1.0))
		return false
	if tactic == "pit_lure":
		Marks.burst(get_parent(), chest, "sparks", 0.9, Color(0.8, 0.9, 1.0))
		return false
	if tactic == "rear_guard" and mode != "open":
		var diff_f := Vector3(at.x - global_position.x, 0, at.z - global_position.z)
		var from_dir := diff_f.normalized() if diff_f.length() > 0.05 else forward()
		if forward().dot(from_dir) > 0.1:
			Marks.burst(get_parent(), chest, "sparks", 1.1, Color(0.35, 0.85, 1.0))
			return false
		Yard.did("backstab")
		lose *= 1.6

	hearts = maxf(0.0, hearts - lose)
	Marks.flash(model_node)
	Marks.burst(get_parent(), chest, "sparks", 1.0)
	_update_bar()
	if hearts <= 0.01:
		_die("defeated")
		return true
	if mode != "open":
		velocity.x = away.x * push * 0.7
		velocity.z = away.z * push * 0.7
		_go("hurt")
	return true


func _update_bar() -> void:
	if not Marks.seen:
		return
	if not is_instance_valid(hp_bar):
		hp_bar = Marks.bar(self, tall + 0.25, clampf(tall * 0.5, 0.6, 1.4))
	if is_instance_valid(hp_bar):
		hp_bar.fill = hearts / maxf(hearts_max, 0.1)


func _die(_why: String) -> void:
	if dead:
		return
	dead = true
	mode = "dead"
	time = 0.0
	_clear_mark()
	if is_instance_valid(fire_mark):
		fire_mark.queue_free()
	if is_instance_valid(hp_bar):
		hp_bar.queue_free()
	remove_from_group(&"fighter")
	collision_layer = 0
	Yard.forget(self)
	if Marks.seen and model_node:
		Lib.play(model_node, "die", 0.1, 1.2)
	Marks.burst(get_parent(), global_position + Vector3(0, 0.7, 0), "smoke", 1.4)
	Yard.did("down a foe")
	died.emit(self)


func _clear_mark() -> void:
	if is_instance_valid(ground_mark):
		ground_mark.queue_free()
		ground_mark = null


func _animate() -> void:
	if not Marks.seen or model_node == null:
		return
	if mode == "open" or mode == "hurt":
		Lib.play(model_node, "hit", 0.15, 0.6)
	elif mode == "wind":
		Lib.play(model_node, "heavy", 0.12, 0.5)
	elif mode == "hit":
		Lib.play(model_node, "run" if tactic == "pit_lure" else "attack1", 0.08, 1.3)
	elif Vector2(velocity.x, velocity.z).length() > 2.2:
		Lib.play(model_node, "run", 0.18, 1.0)
	elif Vector2(velocity.x, velocity.z).length() > 0.3:
		Lib.play(model_node, "walk", 0.18, 1.0)
	else:
		Lib.play(model_node, "idle", 0.18, 1.0)


func tactical_want(game_ref: Node, bomb_pod: Node3D = null) -> Dictionary:
	if dead:
		return {}
	if tactic == "rear_guard":
		var behind := global_position - forward() * 1.45
		var w := {
			"what": "beat_sentinel_%d" % number,
			"verb": "flank",
			"at": behind,
			"radius": 1.15,
			"far": func():
				if dead:
					return 0.0
				var beh := global_position - forward() * 1.4
				return Yard.me.global_position.distance_to(beh) + 4.5 * hearts,
		}
		if Yard.me.global_position.distance_to(behind) < 1.65:
			w.press = "b"
		return w
	if tactic == "shell_foe" and shell_intact:
		if game_ref.has_tool("bombs"):
			var btn: String = game_ref.tool_button("bombs")
			var w := {
				"what": "bomb_shell_%d" % number,
				"verb": "bomb",
				"at": self,
				"radius": 3.2,
				"far": func():
					if dead or not shell_intact:
						return 0.0
					return maxf(0.0, Yard.me.global_position.distance_to(global_position) - 3.0) + 12.0,
			}
			if Yard.me.global_position.distance_to(global_position) < 4.5:
				w.press = btn
			return w
		elif is_instance_valid(bomb_pod):
			var w := {
				"what": "pod_shell_%d" % number,
				"verb": "throw",
				"at": bomb_pod,
				"radius": 1.5,
				"far": func():
					if dead or not shell_intact:
						return 0.0
					return Yard.me.global_position.distance_to(bomb_pod.global_position) + 12.0,
			}
			if Yard.me.global_position.distance_to(bomb_pod.global_position) < 1.95:
				w.press = "x"
			return w
	if tactic == "pit_lure" and pit_half > 0.0:
		var from_f := Vector3(pit_center.x - global_position.x, 0, pit_center.z - global_position.z)
		if from_f.length() < 0.2:
			from_f = Vector3(1, 0, 0)
		from_f = from_f.normalized()
		var bait_pos := pit_center + from_f * (pit_half + 1.25)
		if mode in ["wind", "hit"]:
			var side_v := from_f.cross(Vector3.UP).normalized()
			bait_pos = pit_center + from_f * (pit_half + 1.35) + side_v * 2.2
		if room_bounds.size.x > 1.0:
			bait_pos.x = clampf(bait_pos.x, room_bounds.position.x + 0.5, room_bounds.end.x - 0.5)
			bait_pos.z = clampf(bait_pos.z, room_bounds.position.y + 0.5, room_bounds.end.y - 0.5)
		return {
			"what": "lure_charger_%d" % number,
			"verb": "lure",
			"at": bait_pos,
			"radius": 0.9,
			"far": func():
				if dead:
					return 0.0
				var df := Vector2(global_position.x - pit_center.x, global_position.z - pit_center.z).length()
				return Yard.me.global_position.distance_to(bait_pos) * 0.6 + df * 2.2,
		}
	var w := {
		"what": "beat_foe_%d" % number,
		"verb": "beat",
		"at": self,
		"radius": 1.8,
		"far": func():
			if dead:
				return 0.0
			return maxf(0.0, Yard.me.global_position.distance_to(global_position) - 1.7) + 4.0 * hearts,
	}
	if Yard.me.global_position.distance_to(global_position) < 2.2:
		w.press = "b"
	return w


static func flee_want(node: Node, low := 0.22, safe_d := 11.0) -> Dictionary:
	if not is_instance_valid(Yard.me):
		return {}
	var nearest: Node3D = null
	var best_d := safe_d
	for f in node.get_tree().get_nodes_in_group(&"fighter"):
		if is_instance_valid(f) and not f.get("dead") and f.get("target") == Yard.me:
			var d: float = f.global_position.distance_to(Yard.me.global_position)
			if d < best_d:
				best_d = d
				nearest = f
	if nearest == null or Yard.health > low:
		return {}
	var me := Yard.me.global_position
	var away := Vector3(me.x - nearest.global_position.x, 0, me.z - nearest.global_position.z).normalized()
	return {"what": "get_away", "verb": "flee", "at": me + away * 6.0, "radius": 1.0}
