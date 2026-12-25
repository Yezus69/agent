extends "res://kit/foe.gd"

var role_id := ""
var ember_value := 40
var body_scale := Vector3.ONE
var respawns := true


func _init(role := "spearman", cfg := {}) -> void:
	role_id = role
	var preset := _preset(role)
	preset.merge(cfg, true)
	var base_kind: String = preset.get("_base", "skeleton")
	preset.erase("_base")
	if preset.has("ember_value"):
		ember_value = preset.ember_value
		preset.erase("ember_value")
	if preset.has("body_scale"):
		body_scale = preset.body_scale
		preset.erase("body_scale")
	if preset.has("respawns"):
		respawns = preset.respawns
		preset.erase("respawns")
	super._init(base_kind, preset)


func _ready() -> void:
	super._ready()
	if body:
		if body_scale != Vector3.ONE:
			body.scale = body_scale
		if role_id == "ash_knight":
			_add_knight_crest()


func _add_knight_crest() -> void:
	var sk := body.find_children("*", "Skeleton3D", true, false)
	if sk.is_empty():
		return
	var bones: Skeleton3D = sk[0]
	var head_idx := -1
	for i in bones.get_bone_count():
		if "head" in bones.get_bone_name(i).to_lower():
			head_idx = i
			break
	if head_idx < 0:
		return
	var att := BoneAttachment3D.new()
	att.bone_idx = head_idx
	bones.add_child(att)
	var steel := StandardMaterial3D.new()
	steel.albedo_color = Color(0.24, 0.22, 0.26)
	steel.metallic = 0.85
	steel.roughness = 0.32
	var glow_m := StandardMaterial3D.new()
	glow_m.albedo_color = Color(1.0, 0.42, 0.12)
	glow_m.emission_enabled = true
	glow_m.emission = Color(1.0, 0.42, 0.12)
	glow_m.emission_energy_multiplier = 2.6
	for sx: float in [-1.0, 1.0]:
		var horn := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.015
		cm.bottom_radius = 0.055
		cm.height = 0.42
		horn.mesh = cm
		horn.material_override = steel
		horn.position = Vector3(sx * 0.22, 0.42, -0.02)
		horn.rotation = Vector3(-0.2, 0.0, -sx * 0.45)
		att.add_child(horn)
		var eye := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.036
		eye.mesh = sm
		eye.material_override = glow_m
		eye.position = Vector3(sx * 0.09, 0.24, 0.22)
		att.add_child(eye)


func reset_to_home() -> void:
	if dead:
		return
	hearts = hearts_max
	target = null
	guarding = false
	burning = 0.0
	safe = 0.0
	firm = 0.0
	cool = 0.8
	_unmark()
	global_position = home
	face = home_face
	rotation.y = home_face
	velocity = Vector3.ZERO
	wish = Vector3.ZERO
	_go("calm")
	if is_instance_valid(_bar):
		_bar.queue_free()


func _give(who: Node3D) -> void:
	if not is_instance_valid(who):
		return
	var hit := false
	if who == Yard.me and who.has_method("take_unblockable_hit") and (now.get("red", false) or now.get("grab", false)):
		hit = who.take_unblockable_hit(now.hurts, self, "struck by the " + names, now.push, now.get("grab", false))
	elif who.has_method("take_hit"):
		var amt: float = now.hurts if who == Yard.me else now.hurts * who.get("hearts_max") if "hearts_max" in who else 1.0
		hit = who.take_hit(amt, self, "struck by the " + names, now.push) != false
	else:
		hit = Shots.strike(who, now.hurts, self, "struck by the " + names, now.push)
	if hit:
		Marks.burst(self, who.global_position + Vector3(0, 0.6 * Shots.height(who), 0), "sparks", 0.85, Color(1.0, 0.35, 0.18))
		if now.get("grab", false) and who == Yard.me:
			_on_grab_landed(who)


func wake(who: Node3D, by_friend := false) -> void:
	var was_calm := (target == null)
	super.wake(who, by_friend)
	if was_calm and target == Yard.me:
		Yard.did("chased")


func _unsee() -> void:
	var was_me := (target == Yard.me)
	super._unsee()
	if was_me and is_instance_valid(Yard.me) and Yard.me.get("mode") != "dead":
		Yard.did("shake off")


func _on_grab_landed(_who: Node3D) -> void:
	pass


func _worth(lose: float, _at: Vector3) -> float:
	if mode == "open":
		Marks.burst(self, global_position + Vector3(0, 0.65 * tall, 0), "stars", 1.15, Color(1.0, 0.88, 0.35))
		return lose * 1.75
	return lose


func parried(_by) -> void:
	if weight < 5.0:
		stun(1.55)


static func _preset(role: String) -> Dictionary:
	match role:
		"spearman":
			return {
				"_base": "skeleton",
				"names": "hollow spearman",
				"look": ["skeletons_1.0/skeleton_minion"],
				"holds": {"right": "fantasy_weapons_bits/spear_a"},
				"tall": 1.76,
				"wide": 0.38,
				"hearts": 3.0,
				"poise": 1.2,
				"walk": 1.5,
				"run": 3.8,
				"sight": 13.0,
				"hearing": 7.0,
				"calls": 10.0,
				"gap": 1.3,
				"circle": 0.45,
				"bleeds": "dust",
				"ember_value": 45,
				"attacks": [
					{"name": "thrust", "do": "lunge", "clip": "attack1", "wind": 0.64, "hit": 0.24, "rest": 0.78, "near": 1.3, "far": 3.7, "reach": 1.35, "dash": 7.0, "hurts": 0.24, "push": 4.5, "mark": true},
					{"name": "sweep", "do": "swing", "clip": "attack2", "wind": 0.56, "hit": 0.16, "rest": 0.68, "reach": 2.15, "arc": 115.0, "hurts": 0.20, "push": 3.8},
				],
			}
		"shield_bearer":
			return {
				"_base": "knight",
				"names": "hollow shield bearer",
				"look": ["skeletons_1.0/skeleton_warrior"],
				"holds": {"right": "fantasy_weapons_bits/sword_b", "left": "skeletons_1.0/skeleton_shield_large_a"},
				"tall": 1.86,
				"wide": 0.44,
				"hearts": 4.0,
				"weight": 1.7,
				"poise": 2.0,
				"guard": 0.82,
				"walk": 1.3,
				"run": 3.2,
				"sight": 13.0,
				"hearing": 7.0,
				"calls": 10.0,
				"gap": 1.4,
				"circle": 0.55,
				"bleeds": "dust",
				"ember_value": 75,
				"attacks": [
					{"name": "slash", "do": "swing", "clip": "attack1", "wind": 0.64, "hit": 0.15, "rest": 0.80, "reach": 1.85, "arc": 115.0, "hurts": 0.25, "push": 5.0},
					{"name": "bash", "do": "lunge", "clip": "attack2", "wind": 0.74, "hit": 0.24, "rest": 0.95, "near": 1.5, "far": 3.5, "reach": 1.15, "dash": 6.5, "hurts": 0.22, "push": 7.0, "wait": 3.8},
				],
			}
		"wall_archer":
			return {
				"_base": "archer",
				"names": "wall archer",
				"look": ["skeletons_1.0/skeleton_rogue"],
				"holds": {"right": "skeletons_1.0/skeleton_crossbow"},
				"tall": 1.72,
				"wide": 0.36,
				"hearts": 2.0,
				"poise": 0.8,
				"walk": 1.4,
				"run": 3.2,
				"sight": 24.0,
				"cone": 200.0,
				"hearing": 9.0,
				"keep": 10.0,
				"stays": true,
				"calls": 8.0,
				"gap": 1.85,
				"bleeds": "dust",
				"ember_value": 55,
				"attacks": [
					{"name": "arrow", "do": "shoot", "shot": "arrow", "clip": "shoot", "wind": 0.88, "far": 24.0, "near": 2.6, "hurts": 0.18, "push": 2.5, "rest": 0.70},
					{"name": "swipe", "do": "swing", "clip": "attack2", "wind": 0.52, "reach": 1.55, "arc": 110.0, "hurts": 0.14, "push": 5.0, "rest": 0.65},
				],
			}
		"hammer_brute":
			return {
				"_base": "orc",
				"names": "ashen hammerer",
				"look": ["adventurers_2.0/barbarian"],
				"holds": {"right": "fantasy_weapons_bits/hammer_a"},
				"tint": Color(0.55, 0.36, 0.32),
				"body_scale": Vector3(1.28, 1.0, 1.24),
				"tall": 2.18,
				"wide": 0.60,
				"hearts": 6.0,
				"weight": 2.8,
				"poise": 3.0,
				"walk": 1.25,
				"run": 3.1,
				"sight": 11.5,
				"cone": 160.0,
				"hearing": 8.5,
				"calls": 8.0,
				"gap": 1.55,
				"circle": 0.25,
				"bleeds": "blood",
				"ember_value": 140,
				"attacks": [
					{"name": "crush", "do": "slam", "clip": "heavy", "wind": 1.00, "hit": 0.18, "rest": 1.25, "reach": 2.7, "hurts": 0.42, "push": 9.0, "mark": true, "red": true, "wait": 3.8},
					{"name": "smash", "do": "swing", "clip": "attack1", "wind": 0.78, "hit": 0.18, "rest": 0.98, "reach": 2.3, "arc": 150.0, "hurts": 0.34, "push": 8.0},
				],
			}
		"ash_hound":
			return {
				"_base": "wolf",
				"names": "ash hound",
				"look": ["zombieapocalypsekit/german_shepard"],
				"tint": Color(0.45, 0.36, 0.34),
				"tall": 0.78,
				"wide": 0.38,
				"hearts": 1.5,
				"weight": 0.75,
				"poise": 0.7,
				"walk": 1.9,
				"run": 5.6,
				"sight": 14.0,
				"hearing": 10.0,
				"calls": 16.0,
				"gap": 1.4,
				"circle": 0.9,
				"bleeds": "blood",
				"ember_value": 35,
				"attacks": [
					{"name": "pounce", "do": "lunge", "clip": "attack1", "wind": 0.50, "hit": 0.30, "rest": 0.72, "near": 1.3, "far": 4.0, "reach": 0.95, "dash": 8.2, "hurts": 0.19, "push": 3.2},
					{"name": "bite", "do": "swing", "clip": "attack1", "wind": 0.44, "hit": 0.14, "rest": 0.65, "reach": 1.4, "arc": 100.0, "hurts": 0.16, "push": 2.4},
				],
			}
		"ash_knight":
			return {
				"_base": "knight",
				"names": "Ashbound Knight",
				"look": ["skeletons_1.0/skeleton_warrior"],
				"holds": {"right": "medievalweapons/sword_big", "left": "medievalweapons/shield_heater"},
				"tint": Color(0.24, 0.20, 0.28),
				"body_scale": Vector3(1.12, 1.0, 1.10),
				"tall": 2.12,
				"wide": 0.48,
				"hearts": 8.0,
				"weight": 2.3,
				"poise": 3.0,
				"guard": 0.72,
				"walk": 1.5,
				"run": 3.7,
				"sight": 15.0,
				"cone": 200.0,
				"hearing": 10.0,
				"leash": 22.0,
				"calls": 0.0,
				"gap": 1.2,
				"circle": 0.6,
				"bleeds": "sparks",
				"ember_value": 300,
				"respawns": false,
				"attacks": [
					{"name": "slash1", "do": "swing", "clip": "attack1", "wind": 0.58, "hit": 0.15, "rest": 0.32, "reach": 2.2, "arc": 130.0, "hurts": 0.27, "push": 5.2, "then": "slash2", "odds": 1.1},
					{"name": "slash2", "do": "swing", "clip": "attack2", "wind": 0.48, "hit": 0.15, "rest": 0.95, "reach": 2.3, "arc": 150.0, "hurts": 0.28, "push": 5.8, "odds": 0.0},
					{"name": "thrust", "do": "lunge", "clip": "attack3", "wind": 0.68, "hit": 0.28, "rest": 0.98, "near": 2.0, "far": 4.8, "reach": 1.4, "dash": 8.2, "hurts": 0.30, "push": 6.0, "wait": 3.2, "mark": true},
					{"name": "cleave", "do": "swing", "clip": "heavy", "wind": 0.88, "late": 0.24, "hit": 0.18, "rest": 1.15, "reach": 2.45, "arc": 135.0, "hurts": 0.38, "push": 8.0, "red": true, "mark": true, "wait": 5.0},
				],
			}
	return {}
