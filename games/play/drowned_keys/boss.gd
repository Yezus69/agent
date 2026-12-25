extends CharacterBody3D
## THE DROWNED MASTER — Boss of the Round Water Hall.
## Towering 3.4m guardian with 2 phases, 4 telegraphed attacks, and a shielded weak spot
## that ONLY the dungeon's New Tool (Tool 2) can break open!

signal phase_two_reached
signal boss_defeated

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Shots := preload("res://kit/shots.gd")

static var seen := DisplayServer.get_name() != "headless"

var game: Node
var arena_center := Vector3.ZERO
var arena_radius := 11.5
var required_tool := "bombs"  # Tool 2!

var max_hp := 12.0
var hp := 12.0
var phase := 1
var awake := false
var dead := false

var shield_up := true  # True until Tool 2 breaks it open!
var vulnerable_timer := 0.0
var state := "idle"  # idle, stalk, wind, hit, rest, open, dead
var state_t := 0.0
var atk_kind := ""
var atk_cool := 1.4
var face := 0.0
var hit_once := false
var charge_dir := Vector3.FORWARD
var geyser_target := Vector3.ZERO

# Visual nodes
var body_root: Node3D
var model_node: Node3D
var shield_vis: Node3D
var weak_core: Node3D
var orbit_crystal: Node3D
var anchor_pads := []  # For iron_boots boss mechanic!
var ground_mark: Node3D
var anim_player: AnimationPlayer
var age := 0.0
var iron_pad_hold := 0.0
var side := "foe"
var tall := 3.4


func setup(game_: Node, center: Vector3, req_tool: String, hard: float) -> void:
	game = game_
	arena_center = center
	required_tool = req_tool
	max_hp = lerpf(11.0, 20.0, hard)
	hp = max_hp
	position = center
	add_to_group(&"fighter")
	collision_layer = 4
	collision_mask = 1 | 2
	var cs := CollisionShape3D.new()
	cs.shape = CapsuleShape3D.new()
	cs.shape.radius = 0.95
	cs.shape.height = 3.4
	cs.position.y = 1.7
	add_child(cs)
	_build_visuals()
	if required_tool == "iron_boots":
		_build_anchor_pads()
	Yard.thing(self, "Drowned Master", {"hurts": true, "size": Vector3(2.2, 3.4, 2.2)})


func _build_visuals() -> void:
	if not seen:
		return
	body_root = Node3D.new()
	add_child(body_root)
	model_node = Lib.make("ultimate_animated_characters/knight_golden_male", 3.35)
	if model_node:
		body_root.add_child(model_node)
		var ps := model_node.find_children("*", "AnimationPlayer", true, false)
		anim_player = ps[0] if ps else null
		Marks.glow(model_node, Color(0.18, 0.56, 0.72), 0.28)

	# Crown & glowing weak-spot Heart Crystal on its chest!
	var cm := Make.new()
	cm.color = Color("f7c531")
	cm.ring("gold", Vector3(0, 3.25, 0), 0.44, 0.07, 14)
	body_root.add_child(cm.node())

	var wm := Make.new()
	wm.color = Color("ffdd38")
	wm.turned("glow", Vector3(0, 1.95, -0.58), [[0, 0], [0.36, 0.28], [0, 0.65]], 8)
	weak_core = wm.node()
	weak_core.visible = false
	body_root.add_child(weak_core)

	# Tool-2 specific protective barrier around the core!
	shield_vis = Node3D.new()
	var sm := Make.new()
	match required_tool:
		"bombs":
			# Thick cracked obsidian-stone armor carapace
			sm.color = Color("4c4944")
			sm.box("stone", Vector3(0, 1.95, -0.55), Vector3(1.5, 1.65, 0.55), 0.08)
			sm.color = Color("ff7b29")
			sm.ball("glow", Vector3(0, 2.0, -0.86), 0.16)
		"grappling_hook":
			# Gleaming golden clasp plate with hook ring!
			sm.color = Color("f7c531")
			sm.box("gold", Vector3(0, 1.95, -0.58), Vector3(1.3, 1.4, 0.32), 0.06)
			sm.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 2.0, -0.82)), 0.42, 0.08, 16)
			sm.color = Color("fff28a")
			sm.ball("glow", Vector3(0, 2.0, -0.82), 0.16)
		"lantern":
			# Writhing dark kelp & shadow shroud
			sm.color = Color("1f422b")
			for i in 7:
				var a := TAU * i / 7.0
				sm.tube("cloth", Vector3(cos(a) * 0.75, 0.6, sin(a) * 0.75), Vector3(cos(a + 0.5) * 0.85, 2.9, sin(a + 0.5) * 0.85), 0.16, 7)
			sm.color = Color("46e878")
			sm.ball("glow", Vector3(0, 2.0, -0.78), 0.15)
		"iron_boots":
			# Swirling azure tidal barrier dome
			sm.color = Color("28a8ff")
			sm.ring("glow", Vector3(0, 1.7, 0), 1.35, 0.12, 24)
			sm.ring("glow", Vector3(0, 2.4, 0), 1.15, 0.1, 24)
		"boomerang":
			# Energy ring + orbiting Rune Crystal!
			sm.color = Color("35e8ff")
			sm.ring("glow", Vector3(0, 2.0, 0), 1.45, 0.09, 24)
			var om := Make.new()
			om.color = Color("35e8ff")
			om.turned("glow", Vector3(0, 2.1, -1.75), [[0, 0], [0.32, 0.34], [0, 0.72]], 6)
			orbit_crystal = om.node()
			shield_vis.add_child(orbit_crystal)
	shield_vis.add_child(sm.node())
	body_root.add_child(shield_vis)


func _build_anchor_pads() -> void:
	# Two glowing cyan underwater Anchor Seals flanking the central dais for Iron Boots!
	for sx in [-6.8, 6.8]:
		var p := arena_center + Vector3(sx, -0.22, 0.0)
		var node := Node3D.new()
		node.position = p
		if seen:
			var m := Make.new()
			m.color = Color("3b4450")
			m.box("metal", Vector3(0, 0.08, 0), Vector3(2.0, 0.16, 2.0), 0.03)
			m.color = Color("35e8ff")
			m.ring("glow", Vector3(0, 0.2, 0), 0.85, 0.08, 20)
			node.add_child(m.node())
			var l := OmniLight3D.new()
			l.light_color = Color(0.25, 0.9, 1.0)
			l.light_energy = 2.4
			l.omni_range = 6.0
			l.position.y = 0.9
			node.add_child(l)
		get_parent().add_child(node)
		anchor_pads.append(node)


func _physics_process(d: float) -> void:
	if dead or not is_instance_valid(Yard.me):
		return
	age += d
	var to_hero := Yard.me.global_position - global_position
	var flat_dist := Vector2(to_hero.x, to_hero.z).length()

	if not awake:
		if Yard.me.global_position.distance_to(arena_center) < 12.8:
			awake = true
			state = "stalk"
			state_t = 0.0
			Marks.say(self, "!", 3.8, Color(1.0, 0.35, 0.2), 1.0)
			Marks.wave(get_parent(), global_position, 8.0, 0.6, Color(0.3, 0.85, 1.0), 0.8)
		return

	state_t += d
	if atk_cool > 0.0:
		atk_cool -= d

	# Iron Boots boss mechanic: stepping on either Anchor Pad with Iron Boots ON shatters the Tidal Shield!
	if required_tool == "iron_boots" and shield_up:
		var on_pad := false
		for pad in anchor_pads:
			if Yard.me.global_position.distance_to(pad.global_position) < 1.55:
				on_pad = true
				break
		if on_pad and game.iron_boots_on:
			iron_pad_hold += d
			if iron_pad_hold >= 0.35:
				iron_pad_hold = 0.0
				Yard.did("weigh down")
				open_weak_spot()
		else:
			iron_pad_hold = maxf(0.0, iron_pad_hold - d)
			# Subtle outward tidal push when shield is up and Iron Boots are OFF
			if not game.iron_boots_on and flat_dist < 8.0 and "velocity" in Yard.me:
				var out_v := Vector3(to_hero.x, 0, to_hero.z).normalized()
				Yard.me.velocity += out_v * 4.2 * d

	match state:
		"open":
			velocity = Vector3.ZERO
			vulnerable_timer -= d
			if vulnerable_timer <= 0.0:
				_reform_shield()
				state = "stalk"
				state_t = 0.0
				atk_cool = 1.0
		"stalk":
			var target_face := atan2(-to_hero.x, -to_hero.z)
			face = rotate_toward(face, target_face, 3.2 * d)
			var spd := (2.4 if phase == 1 else 3.3) * lerpf(0.8, 1.15, game.hard)
			if flat_dist > 3.6:
				velocity = Vector3(-sin(face), 0, -cos(face)) * spd
			else:
				velocity = Vector3.ZERO
			move_and_slide()
			_clamp_to_arena()
			if atk_cool <= 0.0:
				_choose_attack(flat_dist, to_hero)
		"wind":
			velocity = Vector3.ZERO
			var w_time := _wind_time()
			if state_t < w_time * 0.65:
				face = rotate_toward(face, atan2(-to_hero.x, -to_hero.z), 4.0 * d)
				if atk_kind == "charge":
					charge_dir = Vector3(-sin(face), 0, -cos(face))
					if is_instance_valid(ground_mark):
						ground_mark.rotation.y = face
				elif atk_kind == "geyser":
					geyser_target = Yard.me.global_position
					if is_instance_valid(ground_mark):
						ground_mark.global_position = geyser_target
			if is_instance_valid(ground_mark):
				ground_mark.fill = clampf(state_t / w_time, 0.0, 1.0)
			if state_t >= w_time:
				state = "hit"
				state_t = 0.0
				hit_once = false
				_execute_attack()
		"hit":
			_step_attack(d)
		"rest":
			velocity = Vector3.ZERO
			var r_time := (1.15 if phase == 1 else 0.85) * lerpf(1.2, 0.8, game.hard)
			if state_t >= r_time:
				state = "stalk"
				state_t = 0.0
				atk_cool = (1.2 if phase == 1 else 0.8) * lerpf(1.25, 0.75, game.hard)

	rotation.y = face
	_update_visuals(d)


func _wind_time() -> float:
	var base := {"cleave": 0.85, "wave": 1.0, "orbs": 0.85, "charge": 1.05, "geyser": 0.95}.get(atk_kind, 0.9)
	return base * (1.0 if phase == 1 else 0.84) * lerpf(1.2, 0.85, game.hard)


func _choose_attack(dist: float, to_hero: Vector3) -> void:
	var pool := []
	if dist < 4.8:
		pool.append("cleave")
	pool.append("wave")
	if dist > 4.2:
		pool.append("orbs")
	if phase == 2:
		pool.append("charge")
		pool.append("geyser")
	atk_kind = pool[Yard.r.randi() % pool.size()]
	state = "wind"
	state_t = 0.0
	charge_dir = Vector3(to_hero.x, 0, to_hero.z).normalized()
	geyser_target = Yard.me.global_position
	_clear_mark()
	match atk_kind:
		"cleave":
			ground_mark = Marks.ground(self, "cone", global_position, face, 4.4, 130.0, Color(1.0, 0.45, 0.15))
		"wave":
			ground_mark = Marks.ground(self, "circle", global_position, 0.0, 4.2, 0.0, Color(0.25, 0.82, 1.0))
		"charge":
			ground_mark = Marks.ground(self, "lane", global_position, face, 10.5, 2.8, Color(1.0, 0.18, 0.12))
		"geyser":
			ground_mark = Marks.ground(self, "circle", geyser_target, 0.0, 2.6, 0.0, Color(0.25, 0.88, 1.0))


func _execute_attack() -> void:
	_clear_mark()
	var dmg_scale := lerpf(0.7, 2.5, game.hard)
	match atk_kind:
		"cleave":
			Marks.burst(get_parent(), global_position + Vector3(-sin(face), 0.7, -cos(face)) * 2.4, "splash", 1.8)
			var to := Yard.me.global_position - global_position
			var f := Vector3(-sin(face), 0, -cos(face))
			if Vector2(to.x, to.z).length() < 4.5 and f.dot(Vector3(to.x, 0, to.z).normalized()) > 0.25:
				Shots.strike(Yard.me, 0.16 * dmg_scale, self, "struck by the Drowned Master's cleave", 6.5)
		"wave":
			Marks.burst(get_parent(), global_position, "splash", 2.4)
			if is_instance_valid(game.cam):
				game.cam.shake(0.45)
			Shots.fire("wave", get_parent(), global_position + Vector3(0, 0.1, 0), global_position, {
				"by": self, "side": "foe", "far": 12.0, "speed": 6.8 if phase == 1 else 8.4,
				"hurts": 0.14 * dmg_scale, "push": 5.5, "colour": Color(0.28, 0.85, 1.0),
				"why": "hit by the Master's tidal shockwave",
			})
		"orbs":
			var n := 3 if phase == 1 else 5
			var from := global_position + Vector3(0, 2.2, 0)
			var base_to := Yard.me.global_position + Vector3(0, 1.0, 0)
			for i in n:
				var off := deg_to_rad(18.0) * (i - (n - 1) * 0.5)
				var dir := (base_to - from).rotated(Vector3.UP, off)
				Shots.fire("ice", get_parent(), from, from + dir, {
					"by": self, "side": "foe", "speed": 10.5, "hurts": 0.11 * dmg_scale,
					"why": "struck by the Master's hydro orb",
				})
		"geyser":
			Marks.burst(get_parent(), geyser_target + Vector3(0, 0.5, 0), "splash", 2.5, Color(0.3, 0.9, 1.0))
			Marks.wave(get_parent(), geyser_target, 3.0, 0.4, Color(0.3, 0.9, 1.0), 1.4)
			if Yard.me.global_position.distance_to(geyser_target) < 2.8:
				Shots.strike(Yard.me, 0.18 * dmg_scale, geyser_target, "blasted by a temple geyser", 7.0)


func _step_attack(d: float) -> void:
	if atk_kind == "charge":
		velocity = charge_dir * 12.5
		move_and_slide()
		_clamp_to_arena()
		if not hit_once and Yard.me.global_position.distance_to(global_position) < 2.1:
			hit_once = true
			Shots.strike(Yard.me, 0.22 * lerpf(0.7, 2.5, game.hard), self, "rammed by the Drowned Master", 9.0)
		if state_t > 0.72:
			state = "rest"
			state_t = 0.0
	else:
		if state_t > 0.35:
			state = "rest"
			state_t = 0.0


func _clamp_to_arena() -> void:
	var off := Vector2(global_position.x - arena_center.x, global_position.z - arena_center.z)
	if off.length() > arena_radius - 1.4:
		off = off.normalized() * (arena_radius - 1.4)
		global_position.x = arena_center.x + off.x
		global_position.z = arena_center.z + off.y
	global_position.y = arena_center.y


func hit_by_tool(tool_name: String, _at: Vector3) -> void:
	if dead or not awake:
		return
	if shield_up and tool_name == required_tool:
		open_weak_spot()
	elif shield_up:
		Marks.burst(get_parent(), global_position + Vector3(0, 2.0, 0), "sparks", 1.0, Color(0.5, 0.75, 1.0))


func open_weak_spot() -> void:
	if not shield_up or dead:
		return
	shield_up = false
	vulnerable_timer = lerpf(6.5, 4.4, game.hard)
	state = "open"
	state_t = 0.0
	_clear_mark()
	if shield_vis:
		shield_vis.visible = false
	if weak_core:
		weak_core.visible = true
	Yard.did("weak spot")
	Yard.did("stun")
	Marks.burst(get_parent(), global_position + Vector3(0, 2.0, 0), "stars", 2.2, Color(1.0, 0.88, 0.3))
	Marks.say(self, "OPEN!", 3.55, Color(1.0, 0.9, 0.3), 1.4)
	if is_instance_valid(game.cam):
		game.cam.shake(0.35)


func _reform_shield() -> void:
	shield_up = true
	if shield_vis:
		shield_vis.visible = true
	if weak_core:
		weak_core.visible = false
	Marks.wave(get_parent(), global_position, 5.0, 0.45, Color(0.35, 0.85, 1.0), 0.7)


func take_hit(amount = 0.25, _from = null, _why := "", _push := 3.0) -> bool:
	if dead or not awake:
		return false
	if shield_up:
		Marks.burst(get_parent(), global_position + Vector3(0, 2.0, 0), "sparks", 1.1, Color(0.45, 0.85, 1.0))
		return false
	var dmg: float = float(amount) / 0.25  # 1 light sword blow = 1.0 HP
	hp = maxf(0.0, hp - dmg)
	Marks.flash(model_node)
	Marks.burst(get_parent(), global_position + Vector3(0, 2.0, 0), "sparks", 1.5, Color(1.0, 0.88, 0.35))
	if phase == 1 and hp <= max_hp * 0.5 and hp > 0.0:
		phase = 2
		_reform_shield()
		state = "stalk"
		state_t = 0.0
		atk_cool = 0.9
		Marks.say(self, "PHASE 2!", 3.65, Color(1.0, 0.3, 0.2), 1.5)
		Marks.wave(get_parent(), global_position, 11.0, 0.65, Color(1.0, 0.35, 0.2), 1.2)
		if is_instance_valid(game.cam):
			game.cam.shake(0.6)
		Yard.did("boss phase")
		phase_two_reached.emit()
	elif hp <= 0.01:
		dead = true
		state = "dead"
		_clear_mark()
		remove_from_group(&"fighter")
		collision_layer = 0
		Yard.forget(self)
		Yard.did("down a foe")
		Marks.burst(get_parent(), global_position + Vector3(0, 1.8, 0), "stars", 3.0, Color(1.0, 0.92, 0.4))
		Marks.wave(get_parent(), global_position, 12.0, 0.8, Color(1.0, 0.85, 0.3), 1.4)
		if seen and body_root:
			var tw := create_tween()
			tw.tween_property(body_root, "scale", Vector3.ONE * 0.02, 0.8)
		boss_defeated.emit()
	return true


func _update_visuals(d: float) -> void:
	if not seen or body_root == null:
		return
	if is_instance_valid(orbit_crystal):
		orbit_crystal.rotation.y += d * 3.0
	if weak_core and weak_core.visible:
		weak_core.scale = Vector3.ONE * (1.0 + 0.22 * sin(age * 10.0))
	body_root.position.y = -0.55 if state == "open" else 0.0
	if model_node:
		if state == "open":
			Lib.play(model_node, "hit", 0.2, 0.5)
		elif state == "wind":
			Lib.play(model_node, "heavy", 0.15, 0.5)
		elif state == "hit":
			Lib.play(model_node, "attack1", 0.08, 1.4)
		elif velocity.length() > 0.5:
			Lib.play(model_node, "run" if phase == 2 else "walk", 0.2, 1.0)
		else:
			Lib.play(model_node, "idle", 0.2, 1.0)


func _clear_mark() -> void:
	if is_instance_valid(ground_mark):
		ground_mark.queue_free()
		ground_mark = null


## Smart Boss want() for teacher!
func get_want() -> Dictionary:
	if dead:
		return {}
	if not awake:
		return {"what": "enter_boss_hall", "verb": "approach", "at": arena_center, "radius": 3.5}
	if shield_up:
		if required_tool == "iron_boots":
			# Go to nearest Anchor Pad with Iron Boots ON!
			var best_pad: Node3D = anchor_pads[0]
			if anchor_pads.size() > 1 and Yard.me.global_position.distance_to(anchor_pads[1].global_position) < Yard.me.global_position.distance_to(best_pad.global_position):
				best_pad = anchor_pads[1]
			var w := {
				"what": "boss_iron_pad",
				"verb": "weigh",
				"at": best_pad,
				"radius": 0.9,
				"far": func():
					if not shield_up:
						return 0.0
					return Yard.me.global_position.distance_to(best_pad.global_position) + (2.0 if not game.iron_boots_on else 0.0) + hp * 4.0,
			}
			if not game.iron_boots_on and Yard.me.global_position.distance_to(best_pad.global_position) < 2.2:
				w.press = "zr"
			return w
		# Other 4 tools: get within effective range and trigger Tool 2 (`zr`)!
		var use_range := 3.4 if required_tool == "lantern" else (5.5 if required_tool == "bombs" else 8.5)
		var w := {
			"what": "open_boss_shield",
			"verb": "break",
			"at": self,
			"radius": use_range,
			"far": func():
				if not shield_up:
					return 0.0
				return maxf(0.0, Yard.me.global_position.distance_to(global_position) - use_range) + 6.0 + hp * 4.0,
		}
		if Yard.me.global_position.distance_to(global_position) < use_range + 1.2:
			w.press = "zr"
		return w
	# Shield is DOWN! If Iron Boots are still on, turn them off to run fast, and slash the exposed core!
	var w := {
		"what": "strike_boss_core",
		"verb": "strike",
		"at": self,
		"radius": 2.2,
		"far": func():
			if dead:
				return 0.0
			return maxf(0.0, Yard.me.global_position.distance_to(global_position) - 2.1) + hp * 4.0 + (4.0 if game.iron_boots_on else 0.0),
	}
	if game.iron_boots_on and required_tool == "iron_boots":
		w.press = "zr"
	elif Yard.me.global_position.distance_to(global_position) < 2.8:
		w.press = "b"
	return w
