extends "res://yard/game.gd"

const Cam := preload("res://kit/cam.gd")
const Foe := preload("res://kit/foe.gd")
const Marks := preload("res://kit/marks.gd")
const AshenHero := preload("res://play/ashen_keep/hero.gd")
const AshenFoe := preload("res://play/ashen_keep/foes.gd")
const AshenLord := preload("res://play/ashen_keep/boss.gd")
const KeepWorld := preload("res://play/ashen_keep/world.gd")
const Props := preload("res://play/ashen_keep/props.gd")
const Hud := preload("res://play/ashen_keep/hud.gd")

var hero: AshenHero
var cam: Cam
var hud: Hud
var world := {}
var knight: AshenFoe
var boss: AshenLord
var foe_entries := []
var remnant: Node3D

var embers := 0
var has_key := false
var breached := false
var knight_dead := false
var hall_opened := false
var boss_phase2_paid := false
var boss_dead := false
var boss_entered := false
var _want_heal := false
var _fight_foe: Node3D
var _goal_banner_t := 0.0


func about() -> Dictionary:
	return {
		"title": "Ashen Keep",
		"manual": "You wake beside a dying camp fire outside a ruined hilltop keep. The Ashen Lord who holds the Great Hall must fall. Move with the left stick and turn the view with the right stick. Press B for light sword strikes, ZR for heavy strikes that shatter enemy shields, and hold ZL to raise your shield (raise it just as a blow lands to parry and stagger the foe open!). Tap R to dodge roll through attacks or hold R to sprint; every swing, roll, and raised shield costs stamina. Press L to lock onto a foe, Y to drink from your Ash Flask, X to rest at camp fires, open doors/shortcuts, and claim items, and A to jump. Breach the keep by the main gate, the rampart walls, or the sunken cellars, unbar shortcuts from the far side back to the fire, defeat the Ashbound Knight to claim the Great Hall Key, unlock the Great Hall, and vanquish the Ashen Lord across two phases. Resting at a camp fire refills your flask and restores your health, but brings ordinary foes back. If you fall, you wake at the last fire with your carried embers left where you died.",
		"buttons": {
			"a": "jump",
			"b": "light sword strike (hold for spin)",
			"zr": "heavy strike (breaks shields)",
			"zl": "raise shield (tap on impact to parry)",
			"r": "tap to dodge roll; hold to sprint",
			"l": "lock on to a foe",
			"y": "drink Ash Flask to heal",
			"x": "interact (fire, doors, shortcuts, key)",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 7,
	}


func build(r: RandomNumberGenerator) -> void:
	embers = 0
	has_key = false
	breached = false
	knight_dead = false
	hall_opened = false
	boss_phase2_paid = false
	boss_dead = false
	boss_entered = false
	_want_heal = false
	_fight_foe = null
	foe_entries = []
	remnant = null

	world = KeepWorld.build_keep(self, r, func(): return has_key)

	# Create Player Hero
	hero = AshenHero.new()
	hero.position = world.spawn_pos
	hero.rotation.y = world.spawn_yaw
	add_child(hero)
	var flask_count := 5 if Yard.hard < 0.35 else 4 if Yard.hard < 0.75 else 3
	hero.set_flask_max(flask_count)
	hero.checkpoint = world.fire1_pos + Vector3(0.0, 0.08, 2.2)
	hero.checkpoint_face = 0.0

	cam = Cam.new(hero, {"kind": "behind", "distance": 4.9, "height": 0.45, "tilt": -0.22, "fov": 64.0, "drift": 0.7})
	add_child(cam)
	hero.cam_ref = cam

	hero.died.connect(_on_hero_died)
	hero.returned.connect(_on_hero_returned)
	hero.parried_foe.connect(_on_parried_foe)

	# Wire Camp Fires
	for f in world.fires:
		f.kindled.connect(_on_fire_kindled)
		f.rested.connect(_on_fire_rested)

	# Wire Shortcuts & Winch
	for sc in world.shortcuts:
		sc.opened.connect(_on_shortcut_opened)
		sc.blocked.connect(_on_shortcut_blocked)
	if world.has("gate_winch"):
		world.gate_winch.pulled.connect(_on_winch_pulled)

	# Wire Key Altar, Great Hall Doors & Chests
	world.key_altar.taken.connect(_on_key_taken)
	world.key_altar.sealed_tried.connect(func(_a): hud.show_banner("DEFEAT THE ASHBOUND KNIGHT FIRST", Color(0.95, 0.42, 0.25), 2.0))
	world.hall_doors.opened.connect(_on_hall_opened)
	world.hall_doors.locked_tried.connect(func(_d): hud.show_banner("SEALED — FIND THE GREAT HALL KEY", Color(0.95, 0.65, 0.30), 2.2))
	for ch in world.chests:
		ch.opened.connect(_on_chest_opened)

	# Spawn Ordinary Foes
	_spawn_ordinary_foes()

	# Spawn Ashbound Knight (Miniboss — first real test guarding the Key)
	var k_hearts := roundf(lerpf(7.0, 12.0, Yard.hard))
	knight = AshenFoe.new("ash_knight", {"hearts": k_hearts})
	knight.position = world.knight_pos
	knight.rotation.y = world.knight_yaw
	add_child(knight)
	knight.died.connect(_on_knight_died)

	# Spawn Vaelen, Ashen Lord of the Keep (2-Phase Boss)
	boss = AshenLord.new()
	boss.position = world.boss_pos
	boss.rotation.y = world.boss_yaw
	add_child(boss)
	boss.phase_changed.connect(_on_boss_phase2)
	boss.died.connect(_on_boss_died)

	# HUD
	hud = Hud.new()
	hud.hero = hero
	hud.boss = boss
	hud.game = self
	add_child(hud)
	_update_goal()
	hud.show_banner("ASHEN KEEP", Color(0.96, 0.78, 0.44), 1.8)


func _spawn_ordinary_foes() -> void:
	for e in foe_entries:
		if is_instance_valid(e.node):
			Yard.forget(e.node)
			e.node.queue_free()
	foe_entries.clear()
	for sp in world.foe_spawns:
		var f := AshenFoe.new(sp.role, sp.get("cfg", {}))
		f.position = sp.pos
		f.rotation.y = sp.yaw
		add_child(f)
		f.died.connect(_on_ordinary_foe_died)
		foe_entries.append({"spec": sp, "node": f})


func _physics_process(d: float) -> void:
	if not is_instance_valid(hero) or Yard.ended:
		return
	# Milestone 1: Breach into the Inner Keep Cloister (any route!)
	if not breached and hero.global_position.z < world.cloister_z:
		breached = true
		Yard.gain(0.10, "breached the inner keep")
		hud.show_banner("INNER CLOISTER REACHED", Color(0.96, 0.80, 0.44), 2.2)
		_update_goal()

	# Awaken Vaelen when stepping through the unsealed Great Hall doors!
	if hall_opened and not boss_dead and is_instance_valid(boss) and not boss.engaged:
		if hero.global_position.z < world.hall_enter_z and absf(hero.global_position.x) < 10.0:
			boss_entered = true
			boss.awaken(hero)
			world.hall_doors.set_fog(true)
			hud.show_banner("VAELEN, ASHEN LORD OF THE KEEP", Color(1.0, 0.56, 0.24), 2.6)
			_update_goal()

	# Update contextual [X] interact prompt on HUD
	if is_instance_valid(hud):
		hud.embers = embers
		hud.has_key = has_key
		hud.prompt_text = _nearest_prompt()


func _nearest_prompt() -> String:
	var best_d := 1e9
	var msg := ""
	for n in get_tree().get_nodes_in_group("use"):
		if not n is Node3D or not n.is_visible_in_tree():
			continue
		var r_max := float(n.reach) if "reach" in n else 2.2
		var d: float = n.global_position.distance_to(hero.global_position)
		if d < r_max and d < best_d and n.has_method("hint"):
			var h: String = n.hint()
			if h != "":
				best_d = d
				msg = h
	return msg


func _update_goal() -> void:
	if not is_instance_valid(hud):
		return
	if boss_dead:
		hud.goal_text = "Ashen Lord Vanquished"
	elif boss_entered:
		hud.goal_text = "Fell the Ashen Lord"
	elif hall_opened:
		hud.goal_text = "Enter the Great Hall"
	elif has_key:
		hud.goal_text = "Unlock the Great Hall Doors"
	elif knight_dead:
		hud.goal_text = "Claim the Great Hall Key"
	elif breached:
		hud.goal_text = "Slay the Ashbound Knight"
	else:
		hud.goal_text = "Breach the Ruined Keep"


# ---- Event Callbacks ------------------------------------------------------------------------------------------
func _on_ordinary_foe_died(foe) -> void:
	var val: int = foe.ember_value if "ember_value" in foe else 40
	embers += val
	Yard.treat("slain " + str(foe.names))


func _on_parried_foe(_foe) -> void:
	hud.show_banner("PARRY!", Color(1.0, 0.90, 0.35), 0.9)


func _on_fire_kindled(fire) -> void:
	hero.checkpoint = fire.global_position + Vector3(0.0, 0.08, 2.0)
	hero.checkpoint_face = 0.0
	hero.heal(1.0, "kindled camp fire")
	hero.refill_flask()
	Yard.treat("kindled " + fire.fire_name)
	hud.show_banner("CAMP FIRE KINDLED", Color(1.0, 0.72, 0.28), 2.3)


func _on_fire_rested(fire) -> void:
	hero.checkpoint = fire.global_position + Vector3(0.0, 0.08, 2.0)
	hero.checkpoint_face = 0.0
	hero.heal(1.0, "rested at camp fire")
	hero.refill_flask()
	_spawn_ordinary_foes()
	if is_instance_valid(knight) and not knight_dead:
		knight.reset_to_home()
	hud.show_banner("RESTED — FLASK REFILLED", Color(1.0, 0.78, 0.36), 2.0)


func _on_shortcut_opened(gate) -> void:
	embers += 80
	Yard.treat("unbarred " + gate.gate_name)
	hud.show_banner("SHORTCUT UNBARRED", Color(0.95, 0.82, 0.42), 2.1)


func _on_shortcut_blocked(_gate) -> void:
	hud.show_banner("BARRED FROM THE OTHER SIDE", Color(0.85, 0.65, 0.45), 1.6)


func _on_winch_pulled(_w) -> void:
	embers += 80
	Yard.treat("opened main gate")
	hud.show_banner("MAIN GATE RAISED", Color(0.95, 0.82, 0.42), 2.1)


func _on_chest_opened(_ch, reward: int) -> void:
	embers += reward
	if hero.flask_sips < hero.flask_max:
		hero.flask_sips += 1
	Yard.treat("opened ashen chest")
	hud.show_banner("+%d EMBERS" % reward, Color(1.0, 0.82, 0.35), 1.8)


func _on_knight_died(_f) -> void:
	if knight_dead:
		return
	knight_dead = true
	embers += 300
	world.key_altar.unseal()
	Yard.gain(0.20, "vanquished the Ashbound Knight")
	hud.show_banner("ASHBOUND KNIGHT VANQUISHED", Color(1.0, 0.80, 0.34), 2.5)
	_update_goal()


func _on_key_taken(_altar) -> void:
	if has_key:
		return
	has_key = true
	Yard.gain(0.15, "claimed the Great Hall Key")
	hud.show_banner("GREAT HALL KEY CLAIMED", Color(1.0, 0.86, 0.32), 2.4)
	_update_goal()


func _on_hall_opened(_doors) -> void:
	if hall_opened:
		return
	hall_opened = true
	Yard.gain(0.15, "unsealed the Great Hall")
	hud.show_banner("THE GREAT HALL OPENS", Color(1.0, 0.74, 0.34), 2.4)
	_update_goal()


func _on_boss_phase2(_phase: int) -> void:
	if not boss_phase2_paid:
		boss_phase2_paid = true
		Yard.gain(0.15, "drove the Ashen Lord to phase two")
	if is_instance_valid(cam):
		cam.shake(0.65)
	hud.show_banner("CINDER UNBOUND — PHASE II", Color(1.0, 0.42, 0.14), 2.4)


func _on_boss_died(_b) -> void:
	if boss_dead:
		return
	boss_dead = true
	embers += 1000
	world.hall_doors.set_fog(false)
	if not boss_phase2_paid:
		boss_phase2_paid = true
		Yard.gain(0.15, "drove the Ashen Lord to phase two")
	Yard.gain(0.25, "felled Vaelen, Ashen Lord of the Keep")
	hud.show_banner("LORD OF ASH FELLED", Color(1.0, 0.86, 0.36), 4.0)
	_update_goal()
	Yard.over(true, "felled the Ashen Lord of the Keep")


func _on_hero_died(_why: String) -> void:
	hud.show_banner("YOU DIED", Color(0.86, 0.16, 0.14), 2.4)
	# Drop carried Embers where the player fell!
	if is_instance_valid(remnant):
		Yard.forget(remnant)
		remnant.queue_free()
		remnant = null
	if embers > 0:
		var drop_pos := hero.global_position
		if drop_pos.y < -12.0:
			drop_pos = hero.last_safe
		remnant = Props.EmberRemnant.new()
		remnant.position = drop_pos
		add_child(remnant)
		remnant.setup(embers)
		remnant.reclaimed.connect(_on_embers_reclaimed)
		embers = 0


func _on_hero_returned() -> void:
	hero.refill_flask()
	_want_heal = false
	_fight_foe = null
	boss_entered = false
	world.hall_doors.set_fog(false)
	_spawn_ordinary_foes()
	if is_instance_valid(knight) and not knight_dead:
		knight.reset_to_home()
	if is_instance_valid(boss) and not boss_dead:
		boss.reset_boss()
	if is_instance_valid(cam):
		cam.snap()
	_update_goal()


func _on_embers_reclaimed(amount: int) -> void:
	embers += amount
	remnant = null
	Yard.treat("reclaimed fallen embers")
	hud.show_banner("EMBERS RECLAIMED (+%d)" % amount, Color(1.0, 0.82, 0.34), 2.0)


# ---- Truthful Teacher wants() ---------------------------------------------------------------------------------
func wants() -> Array:
	if not is_instance_valid(hero) or hero.mode == "dead" or Yard.ended:
		return []

	# 1. Drink Ash Flask when wounded (hysteresis prevents flip-flopping!)
	if hero.flask_sips > 0:
		if Yard.health < 0.52 or (_want_heal and Yard.health < 0.72):
			_want_heal = true
			return [{
				"what": "drink ash flask",
				"verb": "heal",
				"at": hero,
				"radius": 0.5,
				"press": "y",
				"far": func(): return maxf(0.0, (0.95 - Yard.health) * 20.0),
			}]
	_want_heal = false

	# 2. If inside the active Boss Fight, the Ashen Lord is the sole objective!
	if boss_entered and is_instance_valid(boss) and not boss_dead:
		return [boss.want(2.2, 4.5)]

	# 3. Engage nearby aggro'd ordinary foe blocking our way (sticky until slain or far away)
	if is_instance_valid(_fight_foe) and not _fight_foe.dead:
		var fd: float = _fight_foe.global_position.distance_to(hero.global_position)
		if fd > 11.0 or absf(_fight_foe.global_position.y - hero.global_position.y) > 2.2:
			_fight_foe = null
	else:
		_fight_foe = null

	if _fight_foe == null:
		var best_d := 6.2
		for e in foe_entries:
			var f = e.node
			if not is_instance_valid(f) or f.dead:
				continue
			if f.target == hero or f.global_position.distance_to(hero.global_position) < 4.0:
				var dy: float = absf(f.global_position.y - hero.global_position.y)
				var d: float = f.global_position.distance_to(hero.global_position)
				if dy < 1.8 and d < best_d:
					best_d = d
					_fight_foe = f
	if is_instance_valid(_fight_foe) and not _fight_foe.dead:
		return [_fight_foe.want(1.8, 3.8)]

	# 4. If fallen embers lie nearby, reclaim them!
	if is_instance_valid(remnant) and hero.global_position.distance_to(remnant.global_position) < 7.0 and absf(hero.global_position.y - remnant.global_position.y) < 1.8:
		var w := {"what": "reclaim fallen embers", "verb": "take", "at": remnant, "radius": 1.2}
		if hero.global_position.distance_to(remnant.global_position) < remnant.reach:
			w["press"] = "x"
		return [w]

	# 5. If standing right beside the unlit Inner Camp Fire, kindle it as a checkpoint!
	var f2 = world.fire2
	if is_instance_valid(f2) and not f2.lit and hero.global_position.distance_to(f2.global_position) < 5.5 and absf(hero.global_position.y - f2.global_position.y) < 1.8:
		var w := {"what": "kindle inner fire", "verb": "use", "at": f2, "radius": 1.6}
		if hero.global_position.distance_to(f2.global_position) < f2.reach:
			w["press"] = "x"
		return [w]

	# 6. If passing right beside an unpulled Gatehouse Winch or an unbarred far-side Shortcut Gate, open it!
	if world.has("gate_winch") and not world.gate_winch.done and hero.global_position.distance_to(world.gate_winch.global_position) < 4.5 and absf(hero.global_position.y - world.gate_winch.global_position.y) < 1.8:
		var gw = world.gate_winch
		var w := {"what": "pull gatehouse winch", "verb": "use", "at": gw, "radius": 1.5}
		if hero.global_position.distance_to(gw.global_position) < gw.reach:
			w["press"] = "x"
		return [w]
	for sc in world.shortcuts:
		if not sc.is_open and sc.on_far_side(hero) and hero.global_position.distance_to(sc.global_position) < 4.5 and absf(hero.global_position.y - sc.global_position.y) < 1.8:
			var stand_at: Vector3 = sc.global_position + sc.far_dir * 1.1
			var w := {"what": "unbar " + sc.gate_name, "verb": "open", "at": stand_at, "radius": 1.3}
			if hero.global_position.distance_to(sc.global_position) < sc.reach:
				w["press"] = "x"
			return [w]

	# 6. Main Causal Chain:
	# Stage A: Breach Keep -> Defeat Ashbound Knight
	if not knight_dead and is_instance_valid(knight):
		return [knight.want(1.9, 4.5)]

	# Stage B: Claim Great Hall Key
	if not has_key and is_instance_valid(world.key_altar):
		var alt = world.key_altar
		var w := {"what": "take great hall key", "verb": "take", "at": alt, "radius": 1.5}
		if hero.global_position.distance_to(alt.global_position) < alt.reach:
			w["press"] = "x"
		return [w]

	# Stage C: If Shortcut Gate 2 sits on our return path from the Key Vault to the Inner Cloister, unbar it from the far side!
	if world.has("shortcut2") and not world.shortcut2.is_open and world.shortcut2.on_far_side(hero):
		var sc2 = world.shortcut2
		var stand_at: Vector3 = sc2.global_position + sc2.far_dir * 1.1
		var w := {"what": "unbar " + sc2.gate_name, "verb": "open", "at": stand_at, "radius": 1.3}
		if hero.global_position.distance_to(sc2.global_position) < sc2.reach:
			w["press"] = "x"
		return [w]

	# Stage D: Return to Great Hall Doors and unseal them
	if not hall_opened and is_instance_valid(world.hall_doors):
		var doors = world.hall_doors
		var w := {"what": "unseal great hall doors", "verb": "open", "at": doors.global_position + Vector3(0, 0, 1.4), "radius": 1.5}
		if hero.global_position.distance_to(doors.global_position) < doors.reach:
			w["press"] = "x"
		return [w]

	# Stage E: Enter Great Hall and fell Vaelen, Ashen Lord of the Keep!
	if is_instance_valid(boss) and not boss_dead:
		return [boss.want(2.2, 4.5)]

	return []
