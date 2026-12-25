extends "res://yard/game.gd"

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Items := preload("res://kit/items.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const Shots := preload("res://kit/shots.gd")
const Foe := preload("res://kit/foe.gd")
const Hub := preload("res://play/bell_harbour/world_hub.gd")
const Realms := preload("res://play/bell_harbour/world_realms.gd")
const Tasks := preload("res://play/bell_harbour/tasks.gd")
const Storm := preload("res://play/bell_harbour/boss_storm.gd")

var hero: CharacterBody3D
var cam: Camera3D
var hud: CanvasLayer
var hub := {}
var realms := {}
var realm_order := []
var all_tasks := []
var active_zone := "hub"
var active_task_id := ""
var chosen_way := false

# Progression
var bells_earned := 0
var bells_needed := 5
var bell_share := 0.54
var shells := 0
var shell_goal := 30
var shell_bell_awarded := false
var belfry_open := false
var oil_fetched := false
var oil_poured := false
var beacon_lit := false
var boss: CharacterBody3D
var boss_phase_paid := 1
var won_game := false

# Sun Hour (0=Morning, 1=Noon, 2=Evening, 3=Night)
var sun_hour := 0
var sun_timer := 0.0
const HOUR_LENGTH := 55.0

# Hero signature moves: Parasol, Harbour Spin, Dive-Slide, Pebble Slingshot
var has_parasol := true
var parasol_model := "mixed_bag_1/umbrella_yellow"
var dropped_parasol: RigidBody3D
var parasol_cd := 0.0
var _back_parasol: Node3D
var spin_t := 0.0
var spin_cd := 0.0
var dive_t := 0.0
var dive_cd := 0.0
var shot_cd := 0.0
var portal_lock := 0.0
var _hud_tick := 0


func about() -> Dictionary:
	return {
		"title": "Bell Harbour",
		"manual": "Nine great harbour bells have fallen silent in Port Carillon, letting a storm brood over the Lighthouse. Explore the harbour roofs, canals, market and bay, and travel by ship, well, poster, carousel and telescope to islands laid out anew each life. Complete tasks to ring hand-bells, chime enough bells to open the Lighthouse Belfry Gate, prepare the Great Beacon with lamp oil from the Market Cabinet, and defeat Skallor, Lord of the Squall atop the Lighthouse! Controls: Left stick moves, Right stick turns camera, A jumps (hold A in midair for parasol glide, A on walls for wall-jump), B performs Harbour Spin (or throws carried item), X uses/picks up/talks, R dive-slides, ZL crouches or dives underwater, ZR fires the pebble slingshot.",
		"buttons": {
			"a": "jump / wall-jump / parasol glide",
			"b": "harbour spin / throw",
			"x": "use / pick up / talk",
			"r": "dive-slide",
			"zl": "crouch / dive under water",
			"zr": "pebble slingshot",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 7,
	}


func build(r: RandomNumberGenerator) -> void:
	Lib.style = "painted"
	Items.start(r, "painted", "x")

	bells_needed = 6 if Yard.hard < 0.35 else (7 if Yard.hard < 0.7 else 9)
	shell_goal = 25 if Yard.hard < 0.35 else (50 if Yard.hard < 0.7 else 100)
	var realm_count := 4 if Yard.hard < 0.35 else (5 if Yard.hard < 0.7 else 6)
	sun_hour = r.randi() % 3
	sun_timer = 0.0

	var chosen_realms := Realms.pick_realms(r, realm_count)
	realm_order = chosen_realms.map(func(x): return x.id)

	var callbacks := {
		"on_bell": _on_bell_collected,
		"on_shell": _on_shell_collected,
		"on_gateway": _on_enter_realm,
		"on_return_hub": _on_return_hub,
		"on_sundial": _on_sundial_chime,
		"on_oil_open": _on_oil_cabinet_open,
		"on_oil_poured": _on_oil_poured,
		"on_beacon_lit": _on_beacon_lit,
		"on_melon_crack": _on_melon_crack,
		"on_npc_talk": _on_npc_talk,
		"on_hint": func(msg: String): _say(msg),
		"is_hub_active": func() -> bool: return active_zone == "hub",
		"is_zone_active": func(zid: String) -> bool: return active_zone == zid,
	}

	# Build Hub (Port Carillon) at world origin
	hub = Hub.build_hub(self, r, chosen_realms, callbacks)
	parasol_model = hub.palette.parasol
	all_tasks.append_array(hub.tasks)

	# Build 4 to 6 Drawn Outer Realms at clean spatial offsets (disabled until visited for fast physics & draw!)
	for i in chosen_realms.size():
		var info: Dictionary = chosen_realms[i]
		var r_origin := Vector3(260.0 * (i + 1), 0.0, 0.0)
		var rdata := Realms.build_realm(self, r, info, r_origin, callbacks)
		realms[info.id] = rdata
		rdata.root.visible = false
		rdata.root.process_mode = Node.PROCESS_MODE_DISABLED
		all_tasks.append_array(rdata.tasks)

	# Build 3-Phase Storm Boss atop the Lighthouse Crown Deck
	boss = Storm.StormBoss.new(hub.crown_center, 11.2, _on_boss_gale)
	boss.position = hub.crown_center + Vector3(0, 0.2, -3.5)
	hub.root.add_child(boss)
	boss.storm_phase.connect(_on_boss_phase)
	boss.storm_beaten.connect(_on_boss_beaten)

	# Build Hero (Mina — coastal adventurer with weight, wall-jump, parasol glide, swim/dive, carry)
	var lives_count := 5 if Yard.hard < 0.35 else (4 if Yard.hard < 0.7 else 3)
	hero = Hero.new("platformer", {
		"model": "adventurers_2.0/ranger",
		"tall": 1.55,
		"wide": 0.33,
		"run": 7.0,
		"walk": 3.4,
		"gain": 19.0,
		"brake": 20.0,
		"turn": 10.0,
		"jump": 1.95,
		"jumps": 2,
		"triple": 3.2,
		"high_jump": 2.8,
		"long_jump": 7.2,
		"wall_slide": 2.6,
		"wall_jump": true,
		"ledge": true,
		"climb": 2.6,
		"swim": 3.6,
		"breath": 22.0,
		"glide": 2.35,
		"slide": 6.5,
		"pound": 24.0,
		"stomp": 1.0,
		"carry": true,
		"throw": 9.5,
		"push": 95.0,
		"weapon": "",
		"power": 0.3,
		"reach": 1.7,
		"bottom": -16.0,
		"bottom_costs": 0.25,
		"fall_safe": 14.0,
		"lives": lives_count,
		"buttons": {"jump": "a", "strike": "b", "use": "x", "throw": "b", "crouch": "zl", "dodge": "", "sprint": "", "heavy": "", "shoot": "", "block": "", "lock": "", "aim": "", "reload": ""},
	})
	hero.position = hub.start
	hero.checkpoint = hub.start
	add_child(hero)
	hero.hurt.connect(_on_hero_hurt)
	hero.died.connect(func(_why):
		if active_zone == "hub":
			hero.checkpoint = hub.crown_center + Vector3(0, 0.2, 6.5) if beacon_lit else hub.start
		else:
			hero.checkpoint = realms[active_zone].entry
	)

	# Attach custom scalloped Sun Parasol visual to Hero glider + back!
	_attach_parasol_visuals()

	# Free third-person camera with wall-bump collision
	cam = Cam.new(hero, {"kind": "behind", "distance": 5.4, "height": 0.45, "tilt": -0.24, "fov": 64.0, "drift": 0.45})
	add_child(cam)

	# Dress Lighting & Art Style
	var start_light: String = ["morning", "noon", "sunset", "night"][sun_hour]
	Look.dress(self, r, {
		"where": "outdoors",
		"light": start_light,
		"weather": "clear",
		"style": ["painted", "real", "cel", "lowpoly"],
		"sky": "drawn",
		"size": 85.0,
	})
	Storm.apply_mood(sun_hour, hub.town_lamps)
	_apply_hour_world_state()

	# HUD (clean zero-overlap layout!)
	hud = Hud.new("hearts", {
		"hearts": 5,
		"map": false,
		"compass": false,
		"accent": "#ffd44a",
		"back": "#18283ee0",
		"edge": "#f2cc78",
	})
	add_child(hud)
	hud.count("bell", 0, bells_needed)
	hud.count("shell", 0, shell_goal)
	hud.lives(lives_count)
	hud.goal("Ring %d Hand-Bells for the Lighthouse" % bells_needed)
	_say("Port Carillon · %s — %s" % [Storm.HOUR_NAMES[sun_hour], hub.palette.name])

	# Vary Hub starting task order per layout so Bay Raft, Melon & Roof-Thief all shine!
	if r.randf() < 0.5 and hub.tasks.size() >= 3:
		var first_t = all_tasks[0]
		all_tasks[0] = all_tasks[2]
		all_tasks[2] = first_t
	_pick_next_task()


func _attach_parasol_visuals() -> void:
	if DisplayServer.get_name() == "headless" or hero.look == null:
		return
	var wing := Node3D.new()
	var umb := Lib.make(parasol_model, 1.38)
	umb.position = Vector3(0, -0.82, 0)
	wing.add_child(umb)
	wing.visible = false
	hero.look.add_child(wing)
	hero.look._wing = wing

	_back_parasol = Lib.make(parasol_model, 0.72)
	_back_parasol.position = Vector3(0.18, 0.92, 0.28)
	_back_parasol.rotation = Vector3(0.45, 0.2, -0.55)
	_back_parasol.scale = Vector3(0.45, 0.9, 0.45)
	hero.look.add_child(_back_parasol)


func _process(d: float) -> void:
	if DisplayServer.get_name() == "headless" or active_zone != "hub" or hub.is_empty():
		return
	if is_instance_valid(hub.carousel):
		var sp: Node3D = hub.carousel.get_node_or_null("Spin")
		if sp:
			sp.rotation.y += d * 0.85
	var beam: Node3D = hub.get("beacon_beam")
	if is_instance_valid(beam):
		beam.visible = beacon_lit or sun_hour >= 2
		beam.rotation.y += d * (1.2 if beacon_lit else 0.45)
	var gt: float = Items.clock()
	var gulls: Array = hub.gulls
	for gi: int in gulls.size():
		var g: Node3D = gulls[gi]
		if is_instance_valid(g):
			var ang: float = gt * (0.35 + 0.06 * gi) + gi * 1.57
			var rad: float = 22.0 + gi * 4.5
			g.position = Vector3(cos(ang) * rad, 16.5 + gi * 1.8 + sin(gt * 1.6 + gi) * 0.8, 12.0 + sin(ang) * rad * 0.7)
			g.rotation.y = -ang


func _physics_process(d: float) -> void:
	if won_game or not is_instance_valid(hero):
		return

	# Sun Hour cycle (deterministic in physics time)
	if not beacon_lit:
		sun_timer += d
		if sun_timer >= HOUR_LENGTH:
			sun_timer = 0.0
			_advance_sun_hour(false)

	portal_lock = maxf(0.0, portal_lock - d)
	parasol_cd = maxf(0.0, parasol_cd - d)
	spin_cd = maxf(0.0, spin_cd - d)
	dive_cd = maxf(0.0, dive_cd - d)
	shot_cd = maxf(0.0, shot_cd - d)

	# ---- Signature Move 1: Harbour Spin (B when empty-handed) ----
	if spin_t > 0.0:
		spin_t -= d
		if hero.look and hero.look.model:
			hero.look.model.rotation.y += d * 24.0
		if spin_t <= 0.0 and hero.look and hero.look.model:
			hero.look.model.rotation.y = 0.0
	elif Input.is_action_just_pressed("b") and spin_cd <= 0.0 and hero.hands.holds == null and hero.mode in ["ground", "air"]:
		_do_harbour_spin()

	# ---- Signature Move 2: Dive-Slide (R) ----
	if dive_t > 0.0:
		dive_t -= d
		hero.sliding = true
		if dive_t <= 0.0:
			hero.sliding = false
	elif Input.is_action_just_pressed("r") and dive_cd <= 0.0 and hero.hands.holds == null and hero.mode in ["ground", "air"]:
		_do_dive_slide()

	# ---- Signature Move 3: Pebble Slingshot (ZR) ----
	if Input.is_action_just_pressed("zr") and shot_cd <= 0.0 and hero.hands.holds == null and hero.mode in ["ground", "air"]:
		_do_slingshot()

	# ---- Parasol Stand recovery in Hub ----
	if not has_parasol and active_zone == "hub":
		if hero.global_position.distance_to(hub.parasol_stand) < 1.9:
			_recover_parasol()

	# ---- Belfry Gate unlock check ----
	if not belfry_open and bells_earned >= bells_needed and active_zone == "hub":
		if hero.global_position.distance_to(hub.belfry_pos) < 3.2:
			_open_belfry_gate()

	# ---- Track Amber Oil pickup for progress ----
	if belfry_open and not oil_fetched and hero.hands.holds == hub.oil_flask:
		oil_fetched = true
		Yard.gain(0.03, "took the Amber Lamp Oil")
		_say("Got Lamp Oil! Carry it up the Lighthouse!")

	# ---- Activate Boss once player reaches Lighthouse Crown after lighting Beacon ----
	if beacon_lit and is_instance_valid(boss) and not boss._active and not boss.dead and active_zone == "hub":
		if hero.global_position.y > hub.crown_center.y - 1.2 and hero.global_position.distance_to(hub.crown_center) < 13.5:
			boss.activate_boss()
			_say("Skallor descends on the Lighthouse Crown!")

	# ---- Periodic HUD & Goal Refresh ----
	_hud_tick += 1
	if _hud_tick % 6 == 0:
		_refresh_hud()


func _do_harbour_spin() -> void:
	spin_t = 0.28
	spin_cd = 0.52
	if hero.mode == "air" and hero.velocity.y < 2.2:
		hero.velocity.y = maxf(hero.velocity.y, 3.2)
	Yard.did("combo")
	if DisplayServer.get_name() != "headless":
		Look.burst("sparks", hero.global_position + Vector3.UP * 0.8, {"size": 0.95, "color": Color("#8ce8ff")})
		Look.slash(hero, {"color": Color("#ffe27a")})

	var origin := hero.global_position + Vector3.UP * 0.8
	for grp in ["fighter", "scrubbable", "loose_prop", "shots"]:
		for n in get_tree().get_nodes_in_group(grp):
			if not n is Node3D or n == hero or not n.is_visible_in_tree():
				continue
			if n.global_position.distance_to(origin) < 2.65:
				if grp == "shots" and n.has_method("turn_back"):
					n.turn_back(hero)
					Yard.did("parry")
				elif n.has_method("take_hit"):
					n.take_hit(0.35, hero, "spin", 7.5)
	if active_zone == "hub" and hero.global_position.distance_to(hub.sundial.global_position) < 2.4:
		hub.sundial.use(hero)


func _do_dive_slide() -> void:
	dive_t = 0.55 if hero.zone != "ice" else 0.95
	dive_cd = 0.72
	var fwd: Vector3 = hero.forward()
	var boost := 10.5 if hero.zone != "ice" else 13.5
	hero.velocity.x = fwd.x * boost
	hero.velocity.z = fwd.z * boost
	if hero.is_on_floor():
		hero.velocity.y = 2.4
	hero.sliding = true
	Yard.did("slide")
	if DisplayServer.get_name() != "headless":
		Look.burst("dust", hero.global_position + Vector3.UP * 0.2, {"size": 0.8})


func _do_slingshot() -> void:
	shot_cd = 0.34
	var f: Vector3 = hero.forward()
	var from: Vector3 = hero.global_position + Vector3.UP * 1.15 + f * 0.55
	var aim_pt: Vector3 = from + f * 18.0
	# Smart target assist for moving carnival bullseyes, foes, crabs & boss in front cone
	var best_score := 1e9
	for grp in ["target_disc", "fighter"]:
		for n in get_tree().get_nodes_in_group(grp):
			if not n is Node3D or n == hero or not n.is_visible_in_tree():
				continue
			if n.get("dead") == true or n.get("hit") == true or n.get("done") == true:
				continue
			var to: Vector3 = n.global_position + Vector3.UP * 0.5 - from
			var dist := to.length()
			if dist > 22.0 or dist < 0.8:
				continue
			var dot := Vector2(to.x, to.z).normalized().dot(Vector2(f.x, f.z).normalized())
			if dot < 0.25 and grp != "target_disc":
				continue
			if dot < -0.15:
				continue
			var sc := dist * (1.2 - 0.5 * dot) * (0.5 if grp == "target_disc" else 1.0)
			if sc < best_score:
				best_score = sc
				aim_pt = n.global_position + Vector3.UP * (0.0 if grp == "target_disc" else 0.75)
	Shots.fire("bolt", self, from, aim_pt, {
		"by": hero,
		"side": "me",
		"hurts": 0.35,
		"speed": 34.0,
		"wide": 0.32,
		"orb": 0.14,
		"colour": Color("#ffe060"),
		"why": "slingshot",
	})
	Yard.did("shoot")


func _lose_parasol(away_from: Vector3) -> void:
	if not has_parasol or parasol_cd > 0.0:
		return
	has_parasol = false
	parasol_cd = 8.0
	hero.s.glide = 0.0
	hero.gliding = false
	if _back_parasol:
		_back_parasol.visible = false
	var away := hero.global_position - away_from
	away.y = 0.0
	away = away.normalized() if away.length() > 0.1 else -hero.forward()
	var parent_zone: Node3D = hub.root if active_zone == "hub" else realms[active_zone].root
	dropped_parasol = Tasks.DroppedParasol.new().setup(
		parent_zone,
		hero.global_position + Vector3.UP * 1.4,
		parasol_model,
		(away * 5.0 + Vector3.UP * 4.5) * 2.2,
		_recover_parasol
	)
	_say("Your Sun Parasol blew loose! Pick it back up (or grab a spare on the Quay)!")


func _recover_parasol() -> void:
	has_parasol = true
	hero.s.glide = 2.35
	dropped_parasol = null
	if _back_parasol:
		_back_parasol.visible = true
	_say("Sun Parasol recovered! Hold A in midair to glide.")


func _on_hero_hurt(_share: float, _why: String) -> void:
	if hero.gliding:
		_lose_parasol(hero.global_position + hero.forward())


func _on_boss_gale(boss_pos: Vector3) -> void:
	if active_zone != "hub" or not is_instance_valid(hero):
		return
	var away := hero.global_position - boss_pos
	away.y = 0.0
	if away.length() < 14.0:
		var push_dir := away.normalized() if away.length() > 0.1 else Vector3.BACK
		hero.velocity += push_dir * 5.2 + Vector3.UP * 2.4
		Yard.did("wind")
		if hero.gliding and has_parasol:
			_lose_parasol(boss_pos)


# ---- Progression & Event Callbacks ----
func _on_bell_collected(bell: Node3D) -> void:
	bells_earned += 1
	if bells_earned <= bells_needed:
		Yard.gain(bell_share / float(bells_needed), "rang " + bell.label_text)
	else:
		Yard.treat("extra bell")
	# Light up another bell on the 9-Bell Belfry Arch
	if DisplayServer.get_name() != "headless":
		var idx := mini(bells_earned - 1, hub.belfry_bells.size() - 1)
		if idx >= 0:
			Look.ring(hub.belfry_bells[idx], Color("#ffe060"), 0.5)
	hud.count("bell", bells_earned, bells_needed)
	if bells_earned >= bells_needed and not belfry_open:
		_say("%d/%d Bells! Open the Lighthouse Belfry Gate!" % [bells_earned, bells_needed])
	else:
		_say("DING! %s (%d/%d Bells)" % [bell.label_text, bells_earned, bells_needed])
	_pick_next_task()


func _on_shell_collected(worth: int, _at: Vector3) -> void:
	shells += worth
	Yard.treat("shell")
	hud.count("shell", shells, shell_goal)
	if not shell_bell_awarded and shells >= shell_goal:
		shell_bell_awarded = true
		bells_earned += 1
		if bells_earned <= bells_needed:
			Yard.gain(bell_share / float(bells_needed), "Hundred Shells milestone bell")
		else:
			Yard.treat("shell bell")
		hud.count("bell", bells_earned, bells_needed)
		_say("Shell Tally reached (%d)! Awarded the Shell-Keeper's Hand-Bell!" % shells)


func _open_belfry_gate() -> void:
	if belfry_open:
		return
	belfry_open = true
	hub.belfry_gate.open(hero)
	Yard.did("unlock")
	Yard.gain(0.08, "rang the Lighthouse Belfry Gate open")
	_say("Belfry Gate open! Get Oil from Market Cabinet!")


func _on_oil_cabinet_open() -> void:
	_say("Cabinet open! Take Amber Oil (X) up Lighthouse!")


func _on_oil_poured() -> void:
	_say("Oil poured! Turn Wick Wheel (X) to light Beacon!")


func _on_beacon_lit() -> void:
	if beacon_lit:
		return
	beacon_lit = true
	Yard.gain(0.05, "lit the Great Lighthouse Beacon")
	Storm.apply_mood("storm", hub.town_lamps)
	_say("Great Beacon lit! Climb to the Crown to fight!")


func _on_boss_phase(phase_num: int) -> void:
	if phase_num > boss_phase_paid:
		boss_phase_paid = phase_num
		Yard.gain(0.10, "reached Storm Boss phase %d" % phase_num)
		_say("Phase %d! The gale intensifies atop Bell Harbour!" % phase_num)


func _on_boss_beaten() -> void:
	if won_game:
		return
	won_game = true
	var rem := maxf(0.0, 1.0 - Yard.progress)
	if rem > 0.0001:
		Yard.gain(rem, "defeated Skallor and restored Bell Harbour")
	Storm.apply_mood("dawn", hub.town_lamps)
	_say("The storm clears! All Nine Great Bells ring over Port Carillon!")
	hud.finish(true, "Bell Harbour Restored!", "%d Bells · %d Shells" % [bells_earned, shells], func(): Yard.over(true, "won"))


func _on_melon_crack(why: String) -> void:
	_say("Oh no — the melon %s! A fresh one is growing back at the patch." % why)


func _on_npc_talk(npc) -> void:
	if npc.lines.size() > 0:
		_say("%s: %s" % [npc.speaker_name, npc.lines[0]])


func _on_sundial_chime() -> void:
	_advance_sun_hour(true)


func _advance_sun_hour(manual: bool) -> void:
	sun_hour = (sun_hour + 1) % 4
	if sun_hour == 3:
		Yard.did("night falls")
	if active_zone == "hub" and not beacon_lit:
		Storm.apply_mood(sun_hour, hub.town_lamps)
		_apply_hour_world_state()
		if manual:
			_say("Sundial chimed -> %s in Port Carillon!" % Storm.HOUR_NAMES[sun_hour])


func _apply_hour_world_state() -> void:
	var is_night := sun_hour == 3
	for npc in hub.npcs:
		if not is_instance_valid(npc):
			continue
		if npc.night_only:
			npc.visible = is_night
		elif npc.day_only:
			npc.visible = not is_night


# ---- Zone Transitions (Hub <-> Drawn Realms) ----
func _on_enter_realm(portal) -> void:
	if portal_lock > 0.0 or not realms.has(portal.dest_zone):
		return
	portal_lock = 1.8
	var target_id: String = portal.dest_zone
	if not chosen_way:
		chosen_way = true
		Yard.did("choose the way")
	_switch_zone(target_id, realms[target_id].entry)
	# Switch active task to one inside the newly entered realm if current isn't here!
	var cur := _find_task(active_task_id)
	if cur.is_empty() or cur.zone != target_id or _task_done(cur):
		_pick_next_task()


func _on_return_hub(_portal) -> void:
	if portal_lock > 0.0 or active_zone == "hub":
		return
	portal_lock = 1.8
	var prev_zone := active_zone
	var ret_pos: Vector3 = hub.gateways[prev_zone].return_pos if hub.gateways.has(prev_zone) else hub.start
	_switch_zone("hub", ret_pos)
	_pick_next_task()


func _switch_zone(zone_id: String, dest_pos: Vector3) -> void:
	# Drop held items cleanly before disabling the old zone
	if hero.hands.holds != null:
		var held: Node3D = hero.hands.holds
		hero.hands.jolt(10.0)
		if is_instance_valid(held) and held.has_method("_regrow"):
			held._regrow()
	active_zone = zone_id
	hub.root.visible = (zone_id == "hub")
	hub.root.process_mode = Node.PROCESS_MODE_INHERIT if zone_id == "hub" else Node.PROCESS_MODE_DISABLED
	for rid in realms:
		var on: bool = (rid == zone_id)
		realms[rid].root.visible = on
		realms[rid].root.process_mode = Node.PROCESS_MODE_INHERIT if on else Node.PROCESS_MODE_DISABLED
	Items.move(hero, dest_pos, 0.0)
	hero.checkpoint = dest_pos
	if cam:
		cam.snap()
	if zone_id == "hub":
		Storm.apply_mood("storm" if beacon_lit else sun_hour, hub.town_lamps)
		_say("Port Carillon · %s" % Storm.HOUR_NAMES[sun_hour])
	else:
		var rdata: Dictionary = realms[zone_id]
		Storm.apply_mood(rdata.mood, [])
		_say("Arrived at %s!" % rdata.title)
	if zone_id != "hub":
		realms[zone_id].return_portal.cooldown = 3.0
	else:
		for rid in hub.gateways:
			hub.gateways[rid].portal.cooldown = 3.0


func _say(msg: String) -> void:
	if is_instance_valid(hud):
		hud.say(msg)


# ---- Sticky Task Selection & Truthful wants() for Teacher ----
func _task_done(t: Dictionary) -> bool:
	return not is_instance_valid(t.bell) or t.bell.done


func _find_task(tid: String) -> Dictionary:
	for t in all_tasks:
		if t.id == tid:
			return t
	return {}


func _pick_next_task() -> void:
	if bells_earned >= bells_needed:
		active_task_id = ""
		return
	# Prefer finishing an unfinished task in the current zone (up to 2 tasks per realm so we tour multiple places!)
	var done_in_here := 0
	for t in all_tasks:
		if t.zone == active_zone and _task_done(t):
			done_in_here += 1
	var max_here := 2 if active_zone == "hub" else (2 if bells_needed <= 7 else 3)
	if done_in_here < max_here:
		for t in all_tasks:
			if t.zone == active_zone and not _task_done(t):
				active_task_id = t.id
				return
	# Otherwise pick the next fresh realm (< 2 bells done) before revisiting partially done realms
	for pass_idx in 2:
		for rid in realm_order:
			if rid == active_zone:
				continue
			if pass_idx == 0:
				var r_done := 0
				for t in all_tasks:
					if t.zone == rid and _task_done(t):
						r_done += 1
				if r_done >= 2:
					continue
			for t in all_tasks:
				if t.zone == rid and not _task_done(t):
					active_task_id = t.id
					return
	# Fallback: any remaining unfinished task anywhere
	for t in all_tasks:
		if not _task_done(t):
			active_task_id = t.id
			return


func _refresh_hud() -> void:
	if not is_instance_valid(hud):
		return
	var w := wants()
	if w.is_empty():
		return
	var top: Dictionary = w[0]
	var place_lbl: String = Storm.HOUR_NAMES[sun_hour] if active_zone == "hub" else str(realms[active_zone].title)
	var line: String = "%s · %s" % [place_lbl, top.get("hint", top.get("what", ""))]
	if line.length() > 46:
		line = line.left(45) + "…"
	hud.goal(line)
	var at_val = top.get("at")
	if at_val != null and (not at_val is Object or is_instance_valid(at_val)):
		hud.mark(at_val, "")
	else:
		hud.mark(null)


func wants() -> Array:
	if won_game or not is_instance_valid(hero):
		return []
	if is_instance_valid(hud) and hud.waiting():
		return [hud.want()]

	# Recover lost parasol if right nearby
	if not has_parasol and is_instance_valid(dropped_parasol) and dropped_parasol.is_visible_in_tree():
		return [{"what": "recover parasol", "hint": "Pick up your Sun Parasol", "verb": "take", "at": dropped_parasol, "radius": 1.2}]

	# Stage 4: Beat 3-Phase Storm Boss atop Lighthouse Crown
	if beacon_lit and is_instance_valid(boss) and not boss.dead:
		if active_zone != "hub":
			return _want_return_hub("defeat Storm Boss", "Return to Port Carillon", 190.0 + 4.5 * boss.hearts)
		var b_at: Vector3 = boss.global_position if boss._active else hub.crown_center
		return [{
			"what": "defeat Storm Boss",
			"hint": "Defeat Skallor atop the Lighthouse!",
			"verb": "fight",
			"at": boss if boss._active else hub.crown_center,
			"radius": 2.2,
			"far": func() -> float:
				return maxf(0.0, hero.global_position.distance_to(b_at) - 2.0) + 4.5 * boss.hearts,
		}]

	# Stage 3: Keeper's Lantern Oil Ritual (fetch oil from Market Cabinet -> pour -> turn wick wheel!)
	if belfry_open and not beacon_lit:
		var bas_pos: Vector3 = hub.lantern_basin.global_position
		var cab_pos: Vector3 = hub.oil_cabinet.global_position
		if active_zone != "hub":
			return _want_return_hub("light Great Beacon", "Return to Port Carillon", _spiral_est(cab_pos, bas_pos) + 195.0)
		if not hub.lantern_basin.has_oil:
			if not hub.oil_cabinet.done:
				return [{
					"what": "light Great Beacon",
					"hint": "Open Market Oil Cabinet (X)",
					"verb": "open",
					"at": hub.oil_cabinet,
					"radius": 1.6,
					"far": func() -> float: return hero.global_position.distance_to(cab_pos) + _spiral_est(cab_pos, bas_pos) + 18.0,
				}]
			if hero.hands.holds != hub.oil_flask:
				var oil_pos: Vector3 = hub.oil_flask.global_position
				return [{
					"what": "light Great Beacon",
					"hint": "Pick up Amber Lamp Oil (X)",
					"verb": "take",
					"at": hub.oil_flask,
					"radius": 1.4,
					"far": func() -> float: return hero.global_position.distance_to(oil_pos) + _spiral_est(oil_pos, bas_pos) + 12.0,
				}]
			return [{
				"what": "light Great Beacon",
				"hint": "Carry Oil up Lighthouse to Lantern (X)",
				"verb": "pour",
				"at": hub.lantern_basin,
				"radius": 1.9,
				"far": func() -> float: return hero.global_position.distance_to(bas_pos) + 4.0,
			}]
		return [{
			"what": "light Great Beacon",
			"hint": "Turn Brass Wick Wheel (X)",
			"verb": "use",
			"at": hub.lantern_basin,
			"radius": 1.9,
			"far": func() -> float: return hero.global_position.distance_to(bas_pos),
		}]

	# Stage 2: Ring the Lighthouse Belfry Gate open once enough bells are earned!
	if bells_earned >= bells_needed and not belfry_open:
		if active_zone != "hub":
			return _want_return_hub("open Lighthouse Gate", "Return to open Lighthouse Gate", 165.0)
		return [{
			"what": "open Lighthouse Gate",
			"hint": "Ring the Lighthouse Belfry Gate open",
			"verb": "open",
			"at": hub.belfry_pos,
			"radius": 2.4,
		}]

	# Stage 1: Complete active Hand-Bell task
	var task := _find_task(active_task_id)
	if task.is_empty() or _task_done(task):
		_pick_next_task()
		task = _find_task(active_task_id)
	if task.is_empty():
		return []

	# Need to travel to the task's zone? Always keep far strictly monotonic!
	if task.zone != active_zone:
		if active_zone != "hub":
			return _want_return_hub(task.id, "Return to Port Carillon", 195.0)
		var gw: Dictionary = hub.gateways[task.zone]
		var rtitle: String = realms[task.zone].title
		return [{
			"what": task.id,
			"hint": "Travel to " + rtitle,
			"verb": "enter",
			"at": gw.pos,
			"radius": 1.2,
			"far": func() -> float: return hero.global_position.distance_to(gw.pos) + 95.0,
		}]

	return [_want_for_task(task)]


func _spiral_est(a: Vector3, b: Vector3) -> float:
	var d := b - a
	return Vector2(d.x, d.z).length() + absf(d.y) * 4.5


func _want_return_hub(what_id: String, hint_txt: String, extra_far: float) -> Array:
	var ret_p: Vector3 = realms[active_zone].return_pos
	return [{
		"what": what_id,
		"hint": hint_txt,
		"verb": "enter",
		"at": ret_p,
		"radius": 1.4,
		"far": func() -> float: return hero.global_position.distance_to(ret_p) + extra_far,
	}]


func _want_for_task(t: Dictionary) -> Dictionary:
	var bell: Node3D = t.bell
	if bell.revealed:
		return {"what": t.id, "hint": "Ring the " + bell.label_text + "!", "verb": "take", "at": bell, "radius": 1.1}

	match t.kind:
		"melon":
			var melon: Node3D = t.melon
			var scales: Node3D = t.scales
			if hero.hands.holds == melon:
				return {
					"what": t.id, "hint": "Carry the melon to the Scales unbroken (X to weigh)", "verb": "put",
					"at": scales, "radius": 1.6,
					"far": func() -> float: return hero.global_position.distance_to(scales.global_position),
				}
			return {
				"what": t.id, "hint": t.title, "verb": "take",
				"at": melon, "radius": 1.3,
				"far": func() -> float: return hero.global_position.distance_to(melon.global_position) + _spiral_est(melon.global_position, scales.global_position) + 6.0,
			}
		"thief":
			var th: Node3D = t.thief
			return {
				"what": t.id, "hint": t.title, "verb": "chase",
				"at": th, "radius": 1.2,
				"far": func() -> float: return hero.global_position.distance_to(th.global_position) + 6.0 * th.hp,
			}
		"crab":
			var c: Node3D = t.crab
			return {
				"what": t.id, "hint": t.title + " (Spin B to flip!)", "verb": "fight",
				"at": c, "radius": 1.8,
				"far": func() -> float: return maxf(0.0, hero.global_position.distance_to(c.global_position) - 1.6) + 4.0 * c.hearts + (0.0 if c.flipped else 2.5),
			}
		"cage":
			var key: Node3D = t.key
			var cage: Node3D = t.cage
			if not key.done:
				return {
					"what": t.id, "hint": t.title, "verb": "take",
					"at": key, "radius": 1.3,
					"far": func() -> float: return hero.global_position.distance_to(key.global_position) + key.global_position.distance_to(cage.global_position) + 4.0,
				}
			return {
				"what": t.id, "hint": "Unlock the Birdcage with the key!", "verb": "unlock",
				"at": cage, "radius": 1.6,
				"far": func() -> float: return hero.global_position.distance_to(cage.global_position),
			}
		"spring":
			for pl in t.plugs:
				if not pl.done:
					var rem := 0
					for x in t.plugs:
						if not x.done:
							rem += 1
					return {
						"what": t.id, "hint": "Wash spring clogs (%d left — X or B)" % rem, "verb": "use",
						"at": pl, "radius": 1.4,
						"far": func() -> float: return hero.global_position.distance_to(pl.global_position) + 28.0 * rem,
					}
			return {
				"what": t.id, "hint": "Turn the Brass Sluice Valve (X)!", "verb": "use",
				"at": t.valve, "radius": 1.6,
				"far": func() -> float: return hero.global_position.distance_to(t.valve.global_position),
			}
		"targets":
			var stand: Node3D = t.stand
			var rem_t: int = stand.needed - stand.hits_done
			var sp: Vector3 = stand.stand_pos()
			return {
				"what": t.id, "hint": "Shoot moving bullseyes with ZR (%d left)" % rem_t, "verb": "shoot",
				"at": sp, "radius": 2.2,
				"far": func() -> float: return maxf(0.0, hero.global_position.distance_to(sp) - 2.0) + 6.0 * rem_t,
			}
		"lever_bell":
			var lv: Node3D = t.lever
			if not lv.on:
				return {
					"what": t.id, "hint": "Pull the Minecart Track Lever (X)", "verb": "use",
					"at": lv, "radius": 1.6,
					"far": func() -> float: return hero.global_position.distance_to(lv.global_position) + lv.global_position.distance_to(bell.global_position) + 6.0,
				}
			return {"what": t.id, "hint": t.title, "verb": "take", "at": bell, "radius": 1.2}
		"cook":
			var pantry: Node3D = t.pantry
			var pot: Node3D = t.pot
			var hearth: Node3D = t.hearth
			var tbl: Node3D = t.table
			var h_to_t: float = hearth.global_position.distance_to(tbl.global_position)
			if not pantry.done:
				return {
					"what": t.id, "hint": "Open the Kitchen Pantry (X)", "verb": "open",
					"at": pantry, "radius": 1.6,
					"far": func() -> float: return hero.global_position.distance_to(pantry.global_position) + pantry.global_position.distance_to(hearth.global_position) + h_to_t + 20.0,
				}
			if not pot.get_meta("cooked", false):
				if hearth.cooking:
					return {
						"what": t.id, "hint": "Wait for the Spice Pot to finish roasting!", "verb": "wait",
						"at": hearth, "radius": 2.0,
						"far": func() -> float: return maxf(0.0, hearth.cook_time - hearth.timer) * 3.0 + h_to_t + 6.0,
					}
				if hero.hands.holds != pot:
					return {
						"what": t.id, "hint": "Pick up the Spice Pot (X)", "verb": "take",
						"at": pot, "radius": 1.4,
						"far": func() -> float: return hero.global_position.distance_to(pot.global_position) + pot.global_position.distance_to(hearth.global_position) + h_to_t + 16.0,
					}
				return {
					"what": t.id, "hint": "Place the Spice Pot on the Volcano Hearth (X)", "verb": "use",
					"at": hearth, "radius": 1.8,
					"far": func() -> float: return hero.global_position.distance_to(hearth.global_position) + h_to_t + 12.0,
				}
			if hero.hands.holds != pot:
				return {
					"what": t.id, "hint": "Pick up the roasted Spice Pot (X)", "verb": "take",
					"at": pot, "radius": 1.4,
					"far": func() -> float: return hero.global_position.distance_to(pot.global_position) + pot.global_position.distance_to(tbl.global_position) + 4.0,
				}
			return {
				"what": t.id, "hint": "Serve the roasted Spice Pot on the Terrace Table (X)", "verb": "put",
				"at": tbl, "radius": 1.8,
				"far": func() -> float: return hero.global_position.distance_to(tbl.global_position),
			}
		"thaw":
			var emb: Node3D = t.ember
			var tbl: Node3D = t.table
			if hero.hands.holds != emb:
				return {
					"what": t.id, "hint": "Pick up a warm Brazier Ember (X)", "verb": "take",
					"at": emb, "radius": 1.3,
					"far": func() -> float: return hero.global_position.distance_to(emb.global_position) + emb.global_position.distance_to(tbl.global_position) + 3.0,
				}
			return {
				"what": t.id, "hint": "Carry the Brazier Ember to thaw the Penguin Bell (X)", "verb": "put",
				"at": tbl, "radius": 1.8,
				"far": func() -> float: return hero.global_position.distance_to(tbl.global_position),
			}
	return {"what": t.id, "hint": t.title, "verb": "go", "at": bell, "radius": 1.2}
