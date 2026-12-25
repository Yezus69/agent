extends "res://yard/game.gd"

const Hero := preload("res://kit/hero.gd")
const Foe := preload("res://kit/foe.gd")
const Boss := preload("res://kit/boss.gd")
const Items := preload("res://kit/items.gd")
const Hud := preload("res://kit/hud.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")

const World := preload("res://play/sky_riders/world.gd")
const Flight := preload("res://play/sky_riders/flight.gd")
const Actors := preload("res://play/sky_riders/sky_actors.gd")
const SkyCam := preload("res://play/sky_riders/sky_cam.gd")
const FlightHud := preload("res://play/sky_riders/flight_hud.gd")

const HERO_MODELS := ["people/ranger_woman_2", "people/ranger_man", "people/ranger_woman", "people/ranger_man_2", "people/ranger_woman_3"]
const BIRD_MODELS := ["eagle/white_eagle_animation_fast_fly_30203bf3", "bird/phoenix_bird_844ba0cf", "bird/simple_bird_0257796e"]
const PLANE_MODELS := ["airplane/flying_circus_plane_game_art_sop_2c95c97e", "airplane/pidgeon_plane_stylised_wwi_aircr_9a0f6e45", "airplane/low_poly_plane_013fbf6a", "airplane/airplane_82ca4fd8"]
const BALLOON_MODELS := ["hot_air_balloon/hot_air_balloon_a0fe31af", "hot_air_balloon/low_poly_hot_air_balloon_001_aab2c93e", "hot_air_balloon/balloon_7dab0b93"]
const DRAGON_MODELS := ["dragon/dragon_flying_cycle_ae083170", "dragon/v_dragon_animated_311de15c"]
const WHALE_MODELS := [["animated_fish/whale", 4.6], ["whale/whale_683cbf72", 4.4]]

var world: Node3D
var hero: CharacterBody3D
var cam: Camera3D
var hud: CanvasLayer
var fhud: CanvasLayer
var active_craft: CharacterBody3D = null

var crafts := {}  # kind -> Flight
var school_rings := []
var arch_ring: Node3D
var storm_rings := []
var rivals := []
var raider_balloons := []
var cargo_airship: Node3D
var cloud_creature: Node3D
var flak_turrets := []
var deck_guards := []
var captain: CharacterBody3D

# Ground interactive items
var orin_npc: Node3D
var talia_npc: Node3D
var skipper_npc: Node3D
var sloop_chest: Node3D
var fuel_chest: Node3D
var valve_lever: Node3D
var fortress_door: Node3D
var wind_crest_item: Node3D
var repair_bay_ring: Node3D

# Story state flags
var phase := "school"
var school_idx := 0
var arch_done := false
var sloop_landed := false
var has_magneto := false
var rescued_talia := false
var magneto_installed := false
var has_fuel := false
var fuel_poured := false
var valve_turned := false
var plane_repaired := false

var bell_hooked := false
var bell_done := false
var fire_done := false
var crisis_first := ""  # tracks choice of order between bell and fire
var prefer_fire_first := false
var creature_started := false
var creature_done := false

var storm_idx := 0
var race_started := false
var race_done := false
var escort_started := false
var escort_done := false
var fog_landed := false
var has_breach_key := false

var flak_done := false
var fortress_landed := false
var bulkhead_open := false
var captain_beaten := false

var lives_left := 5
var checkpoint_pad := "town"
var _last_goal_text := ""
var _goal_mark_node: Variant = null
var _dismount_cd := 0.0
var _hover_rescue_t := 0.0
var _seen := DisplayServer.get_name() != "headless"
var _won_triggered := false


func about() -> Dictionary:
	return {
		"title": "Sky Riders: The High Reach",
		"manual": "Soar across canyons, cloud islands, floating forests, thunderheads, and fog airstrips in six distinct craft: Hang Glider, Great Bird, Rope Hot-Air Balloon, Cloud Dragon, Patched-Up Biplane, and Brass Jet Pack. Steer with the left stick, aim and pitch with the right stick, boost/flap/burner with A, flare/brake/vent with ZL, shoot or dump with ZR or B, and mount/dismount/use/talk with X. Complete the sky-voyage tasks, silence the Sky Fortress guns, land on its flight deck, breach its bulkhead on foot, and beat the Sky Captain on the windswept wing!",
		"buttons": {
			"a": "jump; fly boost, flap wings, fire balloon burner",
			"b": "sword strike; shoot sky-cannons or drop water",
			"x": "mount/dismount craft, open, talk, repair, use",
			"r": "dodge roll or sprint on foot",
			"zl": "shield block on foot; airbrake, dive or vent balloon",
			"zr": "heavy strike on foot; fire sky-cannons or dragon flame",
			"l": "lock on to a foe on foot",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 10,
	}


func build(r: RandomNumberGenerator) -> void:
	Lib.style = "painted"
	Items.start(r, "painted", "x")
	lives_left = 6 if Yard.hard < 0.4 else 4
	prefer_fire_first = r.randf() < 0.45

	# 1. Build procedural world
	world = World.new()
	add_child(world)
	world.build_world(r, func(): return active_craft != null, func(): return bulkhead_open)

	# 2. Lighting, sky & crisp art style (fast GPU + sharp visuals!)
	var light_pick: String = world.biome.lights[r.randi() % world.biome.lights.size()]
	var style_pick: String = ["cel", "lowpoly", "real", "lowpoly"][r.randi() % 4]
	Look.dress(self, r, {"where": "outdoors", "light": light_pick, "weather": "clear", "style": style_pick, "size": 65.0, "shafts": 0.0})

	# 3. Hero (on foot adventurer with sword, shield, roll, climb, carry)
	var hero_model: String = HERO_MODELS[r.randi() % HERO_MODELS.size()]
	hero = Hero.new("adventurer", {
		"model": hero_model, "run": 6.4, "sprint": 8.6, "jump": 1.65, "jumps": 2,
		"glide": 0.0, "climb": 2.8, "bottom": world.kill_y, "lives": 0, "fall_safe": 7.0,
	})
	hero.position = world.hero_spawn
	hero.rotation.y = world.hangar_yaw
	hero.checkpoint = world.hero_spawn
	add_child(hero)
	hero.died.connect(_on_hero_died)

	# 4. Camera + HUD + Flight Instrument Strip (zero overlapping corners!)
	cam = SkyCam.new(hero, {"distance": 5.2, "fov": 68.0, "height": 0.45})
	add_child(cam)
	var hud_style: String = ["hearts", "paper", "bars"][r.randi() % 3]
	hud = Hud.new(hud_style, {
		"hearts": 5, "keys": true, "compass": true, "map": false, "pause": false,
		"at": {"health": "tl", "lives": "tl", "goal": "tr", "compass": "tc", "keys": "bl"},
	})
	add_child(hud)
	hud.lives(lives_left)
	fhud = FlightHud.new()
	add_child(fhud)

	# 5. Spawn all 6 distinct flying craft around the archipelago
	_spawn_fleet(r, hero_model)

	# 6. Spawn all interactive items, NPCs, rings, rivals, raiders, airship, creature, turrets, guards & Captain!
	_spawn_story_actors(r)

	# 7. First goal & short crisp welcome toast
	hud.say("%s — Mount the Hang Glider (X)" % world.town_name, "star")
	_update_objective()


func _spawn_fleet(r: RandomNumberGenerator, hero_model: String) -> void:
	var bird_m: String = BIRD_MODELS[r.randi() % BIRD_MODELS.size()]
	var plane_m: String = PLANE_MODELS[r.randi() % PLANE_MODELS.size()]
	var balloon_m: String = BALLOON_MODELS[r.randi() % BALLOON_MODELS.size()]
	var dragon_m: String = DRAGON_MODELS[r.randi() % DRAGON_MODELS.size()]
	var target_fn := Callable(self, "_find_aerial_target")

	var specs := [
		["glider", world.glider_pad, world.hangar_yaw, ""],
		["bird", world.sloop_bird_pad, world.hangar_yaw, bird_m],
		["plane", world.plane_pad, world.hangar_yaw, plane_m],
		["balloon", world.balloon_pad, world.hangar_yaw, balloon_m],
		["dragon", world.forest_roost_pad, world.world_yaw, dragon_m],
		["jetpack", world.fog_jet_pad, world.fortress_yaw, ""],
	]
	for sp in specs:
		var c := Flight.new()
		add_child(c)
		c.setup(sp[0], sp[1], sp[2], sp[3], world, hero_model, world.kill_y)
		c._target_getter = target_fn
		c.crashed.connect(_on_craft_crashed)
		crafts[sp[0]] = c
	crafts["plane"].repaired = false
	crafts["plane"].locked_hint = "Needs Brass Magneto, Fuel & Valve!"


func _spawn_story_actors(r: RandomNumberGenerator) -> void:
	# NPCs
	orin_npc = Items.person(self, world.orin_pos, {
		"name": "Flight Master Orin", "title": "Flight Master Orin",
		"model": "people/villager_man", "turn": world.hangar_yaw + PI, "hidden": false,
		"says": ["The %s threatens the whole Reach! Take the Glider through the School Rings, dive under the Arch, and grab our Magneto off the Sky-Sloop!" % world.fortress_name],
	})
	talia_npc = Items.person(self, world.talia_pos, {
		"name": "Mechanic Talia", "title": "Mechanic Talia",
		"model": "people/villager_woman_2", "hidden": false,
		"says": ["Thank the winds! Fly me back to %s so we can mend the Biplane!" % world.town_name],
	})
	skipper_npc = Items.person(self, world.skipper_pos, {
		"name": "Airship Skipper", "title": "Airship Skipper",
		"model": "people/villager_man_3", "hidden": false,
		"says": ["Safe touchdown through the mist! Take the Fortress Breach Key and strap on the Brass Jet Pack to storm the %s!" % world.fortress_name],
		"then": func(_by): _grant_breach_key(),
	})

	# School Rings (5)
	school_rings.clear()
	for i in world.school_ring_pts.size():
		var pt: Vector3 = world.school_ring_pts[i]
		var nxt: Vector3 = world.school_ring_pts[i + 1] if i + 1 < world.school_ring_pts.size() else world.arch_entry
		var rg := Actors.SkyRing.new()
		rg.setup(pt, nxt - pt, 6.8, Color(1.0, 0.85, 0.22))
		add_child(rg)
		rg.set_active(i == 0)
		school_rings.append(rg)

	# Canyon Arch Gate Ring (high enough off the carved canyon gorge floor, well below arch keystone!)
	arch_ring = Actors.SkyRing.new()
	arch_ring.setup(world.arch_center + Vector3(0, 10.0, 0), world.arch_dir, 9.0, Color(0.28, 0.94, 1.0))
	add_child(arch_ring)
	arch_ring.set_active(false)

	# Sloop Chest -> Brass Magneto
	sloop_chest = Items.chest(self, world.sloop_chest_pos, {
		"name": "sloop supply chest", "hidden": false, "holds": [],
		"then": func(_by):
			if not has_magneto:
				has_magneto = true
				Yard.did("chest")
				Yard.did("open")
				Yard.did("take")
				hud.say("Got Brass Magneto! Mount Great Bird!", "gear")
				_gain_once("sloop", 0.08, "landed on the small ship and recovered the Brass Magneto")
				phase = "rescue"
				_update_objective()
	})

	# Town Hangar Loft Fuel Locker Chest + Fuel Pressure Valve Lever
	fuel_chest = Items.chest(self, world.fuel_chest_pos, {
		"name": "hangar fuel locker", "hidden": false, "holds": [],
		"then": func(_by):
			if not has_fuel:
				has_fuel = true
				Yard.did("chest")
				Yard.did("take")
				Yard.did("carry")
				hud.say("Got Fuel! Bring it to Biplane bay!", "fuel")
				_update_objective()
	})
	valve_lever = Items.lever(self, world.valve_pos, {
		"name": "fuel pressure valve", "hidden": false,
		"then": func(_by):
			if not valve_turned:
				valve_turned = true
				Yard.did("turn knob")
				Yard.did("lever")
				hud.say("Fuel pressure valve opened!", "gear")
				_check_plane_repaired()
	})

	# Glowing engine repair marker next to Biplane nose
	if _seen:
		repair_bay_ring = MeshInstance3D.new()
		var tm := TorusMesh.new()
		tm.inner_radius = 1.1
		tm.outer_radius = 1.35
		repair_bay_ring.mesh = tm
		repair_bay_ring.position = world.engine_bay_pos + Vector3(0, 0.1, 0)
		repair_bay_ring.material_override = Actors._make_glow_mat(Color(1.0, 0.65, 0.16), 2.2)
		repair_bay_ring.visible = false
		add_child(repair_bay_ring)

	# Cloud Whale Creature + Hidden Wind Crest
	var wm: Array = WHALE_MODELS[r.randi() % WHALE_MODELS.size()]
	cloud_creature = Actors.CloudCreature.new()
	cloud_creature.setup(world.creature_path, wm[0], wm[1])
	add_child(cloud_creature)
	cloud_creature.reached_sanctuary.connect(_on_creature_arrived)

	wind_crest_item = Items.star(self, world.wind_crest_pos, {
		"name": "wind crest", "hidden": true,
		"then": func(_by): _complete_creature_task()
	})
	wind_crest_item.visible = false

	# Storm Race Pylons (6) & 3 Rival Flyers
	storm_rings.clear()
	for i in world.storm_gates.size():
		var pt: Vector3 = world.storm_gates[i]
		var nxt: Vector3 = world.storm_gates[(i + 1) % world.storm_gates.size()]
		var rg := Actors.SkyRing.new()
		rg.setup(pt, nxt - pt, 7.6, Color(0.56, 0.62, 1.0))
		add_child(rg)
		rg.set_active(false)
		storm_rings.append(rg)

	var rival_specs := [
		["Rival Vex", "airplane/plane_3f90a4eb", Color(1.0, 0.32, 0.28), Vector3(-5.0, 2.0, 0)],
		["Rival Sera", "airplane/plane_3f90a4eb", Color(1.0, 0.88, 0.22), Vector3(5.0, 1.0, 0)],
		["Rival Bram", "airplane/plane_3f90a4eb", Color(0.32, 0.94, 0.48), Vector3(0.0, 5.0, 0)],
	]
	rivals.clear()
	for i in rival_specs.size():
		var rs: Array = rival_specs[i]
		var rv := Actors.RivalFlyer.new()
		var base_spd := lerpf(15.5, 21.5, Yard.hard) + i * 0.7
		rv.setup(rs[0], rs[1], rs[2], world.storm_gates + [world.storm_gates[0]], rs[3], base_spd)
		add_child(rv)
		rivals.append(rv)

	# Friendly Slow Cargo Airship + 4 Raider War-Balloons
	cargo_airship = Actors.CargoAirship.new()
	cargo_airship.setup(world.escort_start, world.escort_end)
	add_child(cargo_airship)

	raider_balloons.clear()
	var n_raiders := 3 if Yard.hard < 0.35 else 4
	for i in n_raiders:
		var frac := float(i + 1) / float(n_raiders + 1)
		var b_pos: Vector3 = world.escort_start.lerp(world.escort_end, frac) + Vector3(cos(i * 1.8) * 20.0, 4.0 + (i % 2) * 5.0, sin(i * 1.8) * 20.0)
		var rb := Actors.RaiderBalloon.new()
		var bm: String = BALLOON_MODELS[(i + 1) % BALLOON_MODELS.size()]
		rb.setup(b_pos, bm, 15.0 + i * 3.0, i * 1.5, lerpf(1.5, 3.0, Yard.hard), cargo_airship)
		add_child(rb)
		rb.destroyed.connect(_on_raider_destroyed)
		raider_balloons.append(rb)

	# 3 Sky Fortress Flak Turrets
	flak_turrets.clear()
	for i in world.fortress_turret_pts.size():
		var ft := Actors.FlakTurret.new()
		ft.setup(world.fortress_turret_pts[i], "turretpack/cannon_1", lerpf(1.5, 3.0, Yard.hard))
		add_child(ft)
		ft.silenced.connect(_on_flak_silenced)
		flak_turrets.append(ft)

	# Sky Fortress Armored Bulkhead Door (unlocked with Breach Key!)
	fortress_door = Items.door(self, world.fortress_door_pos, {
		"name": "armored bulkhead door", "turn": world.fortress_door_yaw, "wide": 3.0, "high": 3.2,
		"look": "metal", "kind": "up", "frame": false, "key": "fortress breach", "hidden": false,
		"then": func(_by):
			bulkhead_open = true
			Yard.did("unlock")
			Yard.did("open")
			Yard.did("come back with it")
			_gain_once("breach", 0.04, "landed on the Sky Fortress and breached the bulkhead")
			phase = "captain"
			hud.say("Bulkhead breached! Defeat %s on the Wing!" % world.captain_name, "key")
			_update_objective()
	})

	# Fortress Deck Guards (on foot!)
	deck_guards.clear()
	var n_guards := 1 if Yard.hard < 0.35 else 2
	for i in n_guards:
		var g := Foe.new("knight", {
			"look": ["people/ranger_man_3", "knight/knight_for_game_project_old_8551c2af"],
			"tall": 1.85, "hearts": lerpf(2.5, 5.0, Yard.hard), "guard": 0.4 * Yard.hard,
			"does": "stand", "sight": 14.0, "leash": 22.0,
		})
		g.position = world.fortress_guard_pts[i]
		add_child(g)
		deck_guards.append(g)

	# Sky Fortress Captain Boss on the Windswept Star-Wing!
	captain = Boss.new("captain", {
		"look": ["knight/knight_for_game_project_old_8551c2af"],
		"title": world.captain_name, "tall": 2.35, "wide": 0.6,
		"hearts": lerpf(7.5, 15.0, Yard.hard), "arena": 15.0, "guard": lerpf(0.25, 0.85, Yard.hard),
		"gap": lerpf(1.25, 0.75, Yard.hard),
	})
	captain.position = world.fortress_boss_pos
	add_child(captain)
	captain.died.connect(_on_captain_defeated)
	_set_anim(talia_npc, false)
	talia_npc.set_process(false)
	_set_anim(skipper_npc, false)
	skipper_npc.set_process(false)
	_set_anim(captain, false)
	captain.visible = false
	captain.set_physics_process(false)
	for g in deck_guards:
		_set_anim(g, false)
		g.visible = false
		g.set_physics_process(false)


func _set_anim(n: Node, on: bool) -> void:
	if not _seen or not is_instance_valid(n):
		return
	for ap in n.find_children("*", "AnimationPlayer", true, false):
		ap.active = on


var _gains_paid := {}
func _gain_once(id: String, share: float, why: String) -> void:
	if _gains_paid.has(id):
		return
	_gains_paid[id] = true
	Yard.gain(share, why)


func _grant_breach_key() -> void:
	if has_breach_key:
		return
	has_breach_key = true
	Items.give("fortress breach key", 1)
	Yard.did("talk")
	Yard.did("take")
	_gain_once("fog", 0.07, "found the fog airstrip by its lights and received the Breach Key")
	phase = "flak"
	for ft in flak_turrets:
		if is_instance_valid(ft):
			ft.activate()
	hud.say("Got Breach Key! Strap on Jet Pack!", "key")
	_update_objective()


func _mount_craft(craft: CharacterBody3D) -> void:
	if not is_instance_valid(craft) or active_craft != null:
		return
	if not craft.repaired:
		hud.say(craft.locked_hint, "gear")
		return
	hero.stop(true)
	hero.visible = false
	_set_anim(hero, false)
	hero.collision_layer = 0
	hero.collision_mask = 0
	active_craft = craft
	craft.mount(true)
	cam.follow_node(craft, true)
	fhud.show_flight(true)
	_dismount_cd = 1.0
	if craft.kind == "balloon":
		if bell_done and not fire_done and craft.cargo == "":
			craft.set_cargo("water_empty")
	_update_objective()


func _dismount_craft(pad_pos: Vector3, pad_yaw: float, pad_name := "") -> void:
	if active_craft == null:
		return
	var c := active_craft
	active_craft = null
	c.dismount(pad_pos, pad_yaw)
	var step_out := pad_pos + Vector3(cos(pad_yaw), 0, -sin(pad_yaw)) * 2.6 + Vector3(0, 0.4, 0)
	hero.visible = true
	_set_anim(hero, true)
	hero.collision_layer = 2
	hero.collision_mask = 13
	hero.stop(false)
	hero.put(step_out, pad_yaw)
	Yard.me = hero
	Yard.tall = hero.s.tall
	cam.follow_node(hero, false)
	fhud.show_flight(false)
	if pad_name != "":
		checkpoint_pad = pad_name
		hero.checkpoint = step_out
		Yard.did("checkpoint")
		# Bump nearby loose crates gently from propwash/touchdown!
		_nudge_loose_props(pad_pos, 10.0, 5.5)
	_update_objective()


func _nudge_loose_props(center: Vector3, rad: float, impulse: float) -> void:
	for rb in world.loose_props:
		if is_instance_valid(rb):
			var off: Vector3 = rb.global_position - center
			if off.length() < rad:
				var dir := Vector3(off.x, 0.35, off.z).normalized()
				rb.apply_central_impulse(dir * impulse * rb.mass)


func _on_hero_died(why: String) -> void:
	lives_left -= 1
	hud.lives(lives_left)
	if lives_left <= 0:
		Yard.over(false, "out of lives: " + why)
		return
	var pad: Dictionary = world.landing_pads.get(checkpoint_pad, {"pos": world.hero_spawn, "yaw": world.hangar_yaw})
	hero.put(pad.pos + Vector3(0, 0.5, 0), pad.yaw)
	cam.follow_node(hero, false)


func _on_craft_crashed(craft: CharacterBody3D, why: String) -> void:
	Yard.died(why)
	lives_left -= 1
	hud.lives(lives_left)
	if lives_left <= 0:
		Yard.over(false, "out of lives: " + why)
		return
	var pad: Dictionary = world.landing_pads.get(checkpoint_pad, {"pos": world.hero_spawn, "yaw": world.hangar_yaw})
	_dismount_craft(pad.pos, pad.yaw, "")
	craft.dismount(pad.pos, pad.yaw)
	hud.say("Crashed! Back at checkpoint pad.", "heart")


func _find_aerial_target(origin: Vector3, fwd: Vector3) -> Variant:
	var best_pt: Variant = null
	var best_score := 1e9
	var candidates := []
	if phase == "escort":
		candidates = raider_balloons
	elif phase == "flak":
		candidates = flak_turrets
	else:
		return null
	var cam := get_viewport().get_camera_3d()
	var cam_fwd := -cam.global_basis.z if cam else fwd
	for t in candidates:
		if not is_instance_valid(t) or t.dead:
			continue
		var pt: Vector3 = t.aim_point()
		var to := pt - origin
		var dist := to.length()
		if dist < 2.0 or dist > 105.0:
			continue
		var dir := to / dist
		var ang := minf(fwd.angle_to(dir), cam_fwd.angle_to(dir))
		if ang < 0.56:
			var sc := dist + ang * 34.0
			if sc < best_score:
				best_score = sc
				best_pt = pt
	return best_pt


func _check_plane_repaired() -> void:
	if plane_repaired:
		return
	if magneto_installed and fuel_poured and valve_turned:
		plane_repaired = true
		crafts["plane"].repaired = true
		crafts["plane"].locked_hint = ""
		if is_instance_valid(repair_bay_ring):
			repair_bay_ring.visible = false
		Yard.did("craft")
		Yard.did("prepare")
		_nudge_loose_props(world.plane_pad, 12.0, 7.5)
		Marks.burst(self, world.plane_pad + Vector3(0, 1.5, 0), "stars", 2.0)
		_gain_once("repair", 0.08, "repaired the Patched-Up Biplane in the Hangar")
		phase = "crises"
		hud.say("Biplane mended! Ride the Balloon!", "star")
		_update_objective()


func _on_creature_arrived() -> void:
	if is_instance_valid(wind_crest_item):
		wind_crest_item.visible = true
	hud.say("Wind Crest revealed! Fly through it!", "star")
	_update_objective()


func _complete_creature_task() -> void:
	if creature_done:
		return
	creature_done = true
	Yard.did("guide")
	Yard.did("find hidden")
	_gain_once("creature", 0.07, "followed the Sky Whale to the hidden Wind Crest")
	phase = "race"
	# Mechanic Talia flies your repaired Patched-Up Biplane to meet you at the Storm Start!
	var storm_pt: Vector3 = world.storm_gates[0]
	var to_g1: Vector3 = world.storm_gates[1] - storm_pt
	var start_yaw := atan2(-to_g1.x, -to_g1.z)
	if active_craft != null and active_craft.kind != "plane":
		# Swap seamlessly into the newly mended Patched-Up Biplane for the Thunderhead Storm Race!
		var cur_pos: Vector3 = active_craft.global_position
		var cur_yaw: float = active_craft.yaw
		active_craft.park_reset()
		active_craft = crafts["plane"]
		active_craft.global_position = cur_pos
		active_craft.yaw = cur_yaw
		active_craft.mount(false)
		cam.follow_node(active_craft, true)
		hud.say("Biplane ready! Race 3 Storm Rivals!", "star")
	storm_rings[0].set_active(true)
	_update_objective()


func _on_raider_destroyed(_b) -> void:
	if phase != "escort":
		return
	var alive := raider_balloons.filter(func(x): return is_instance_valid(x) and not x.dead)
	if alive.is_empty():
		escort_done = true
		cargo_airship.done = true
		_gain_once("escort", 0.08, "shot down all Raider Balloons and escorted the Cargo Airship")
		phase = "fog"
		hud.say("Raiders down! Find the Fog Airstrip!", "star")
		_update_objective()
	else:
		hud.say("%d Raider Balloons left!" % alive.size(), "bomb")
		_update_objective()


func _on_flak_silenced(_ft) -> void:
	if phase != "flak":
		return
	var alive := flak_turrets.filter(func(x): return is_instance_valid(x) and not x.dead)
	if alive.is_empty():
		flak_done = true
		world.set_fortress_lights_green()
		_gain_once("flak", 0.06, "silenced all 3 Sky Fortress flak guns")
		phase = "breach"
		hud.say("Flak silenced! Land on Fortress deck!", "star")
		_update_objective()
	else:
		hud.say("%d Fortress flak guns left!" % alive.size(), "bomb")
		_update_objective()


func _on_captain_defeated(_b) -> void:
	if captain_beaten or _won_triggered:
		return
	captain_beaten = true
	_won_triggered = true
	_gain_once("captain", 0.06, "defeated %s on the windswept Sky Fortress wing" % world.captain_name)
	# Guarantee exact 1.00 sum if floating point drift
	if Yard.progress < 0.995:
		Yard.gain(1.0 - Yard.progress, "conquered the Sky Fortress")
	hud.finish(true, "Victory of the High Reach!", "%s is free and the %s has fallen." % [world.town_name, world.fortress_name], func(): Yard.over(true))


func _physics_process(d: float) -> void:
	if Yard.ended:
		return
	_dismount_cd = maxf(0.0, _dismount_cd - d)
	var use_tap := Input.is_action_just_pressed("x")

	# On-foot logic: mount nearby craft, repair biplane bay, fortress wing crosswind!
	if active_craft == null:
		_step_on_foot(d, use_tap)
	else:
		_step_in_flight(d, use_tap)

	# Keep HUD instruments updated (every 6th physics tick = 10 Hz for lean CPU!)
	if active_craft != null and Engine.get_physics_frames() % 6 == 0:
		var cargo_txt := ""
		if active_craft.cargo == "bell":
			cargo_txt = "ROPE: BRONZE BELL -> BELFRY"
		elif active_craft.cargo == "water_empty":
			cargo_txt = "ROPE: CASK -> ALPINE LAKE"
		elif active_craft.cargo == "water_full":
			cargo_txt = "ROPE: LAKE WATER -> FIRE!"
		var lock_pt: Variant = null
		if active_craft.spec.armed:
			lock_pt = _find_aerial_target(active_craft.global_position + Vector3(0, 1.4, 0), -active_craft.global_basis.z)
		fhud.update_flight(active_craft.spec.title, active_craft.airspeed, maxf(0.0, active_craft.global_position.y), active_craft.energy, active_craft.stalling, active_craft.spec.armed, cargo_txt, lock_pt if lock_pt is Vector3 else Vector3.INF)


func _step_on_foot(d: float, use_tap: bool) -> void:
	# On-foot fall off a cloud island into the deep canyon -> clean abyss death & respawn on checkpoint!
	var cp: Dictionary = world.landing_pads.get(checkpoint_pad, {"pos": world.hero_spawn})
	if hero.global_position.y < cp.pos.y - 14.0 and hero.mode != "dead":
		hero.die("fell off a cloud island")
		return

	# Wind gusts on Sky Fortress Star-Wing push the hero physically!
	if world.fortress_wing_box.has_point(hero.global_position):
		var g: Vector3 = world.current_wing_gust()
		if g.length() > 1.2:
			hero.velocity.x += g.x * 1.15 * d
			hero.velocity.z += g.z * 1.15 * d
			Yard.did("wind")

	# Biplane Engine Repair Bay interaction (install Magneto + pour Fuel!)
	if phase == "repair" and not plane_repaired:
		if is_instance_valid(repair_bay_ring):
			repair_bay_ring.visible = true
		var near_bay := hero.global_position.distance_to(world.engine_bay_pos) < 3.6
		if near_bay and use_tap:
			if has_magneto and not magneto_installed:
				magneto_installed = true
				Yard.did("put down")
				Yard.did("come back with it")
				Marks.burst(self, world.engine_bay_pos + Vector3(0, 1.0, 0), "sparks", 1.2)
				hud.say("Magneto fitted! Fetch Fuel from the loft!", "gear")
				_check_plane_repaired()
				_update_objective()
				return
			elif has_fuel and not fuel_poured:
				fuel_poured = true
				Yard.did("pour")
				Marks.burst(self, world.engine_bay_pos + Vector3(0, 1.0, 0), "splash", 1.2, Color(1.0, 0.78, 0.22))
				hud.say("Fuel poured! Open the Pressure Valve!", "fuel")
				_check_plane_repaired()
				_update_objective()
				return

	# Check pressing X to mount nearest craft! (Keep mission-appropriate craft priority so hero never re-boards old craft!)
	if use_tap and _dismount_cd <= 0.0 and phase != "repair":
		var best_c: CharacterBody3D = null
		var best_d := 4.4
		for k in crafts:
			var c: CharacterBody3D = crafts[k]
			if not is_instance_valid(c):
				continue
			if phase == "rescue" and k != "bird":
				continue
			if phase == "crises" and k != "balloon":
				continue
			if phase == "creature" and k != "dragon":
				continue
			if phase == "flak" and k != "jetpack" and k != "plane":
				continue
			var dd := hero.global_position.distance_to(c.global_position)
			if dd < best_d:
				best_d = dd
				best_c = c
		if best_c != null:
			_mount_craft(best_c)
			return

	# Check if hero talks to Skipper automatically if close on Fog strip with X (Items.person handles X, plus backup distance)
	if phase == "fog" and fog_landed and not has_breach_key and hero.global_position.distance_to(world.skipper_pos) < 2.2 and use_tap:
		_grant_breach_key()


func _step_in_flight(d: float, use_tap: bool) -> void:
	var c := active_craft
	var p := c.global_position

	# 1. Task 1: School Rings
	if phase == "school":
		if school_idx < school_rings.size() and school_rings[school_idx].check_pass(p):
			school_rings[school_idx].mark_passed()
			school_idx += 1
			if school_idx < school_rings.size():
				school_rings[school_idx].set_active(true)
				hud.say("School Ring %d / %d!" % [school_idx, school_rings.size()], "star")
			else:
				_gain_once("school", 0.07, "flew through all 5 Flight School rings")
				phase = "arch"
				arch_ring.set_active(true)
				hud.say("School done! Dive under Stone Arch!", "star")
			_update_objective()

	# 2. Task 2: Canyon Dive & Under Stone Arch
	elif phase == "arch":
		if arch_ring.check_pass(p):
			arch_ring.mark_passed()
			arch_done = true
			Yard.did("dive")
			_gain_once("arch", 0.07, "dived into the canyon and flew under the Stone Arch")
			phase = "sloop"
			hud.say("Under the Arch! Land on Sky-Sloop!", "star")
			_update_objective()

	# 3. Task 3: Land on the Small Sky-Sloop
	elif phase == "sloop" and not sloop_landed:
		var pad: Dictionary = world.landing_pads["sloop"]
		var flat_d := Vector2(p.x - pad.pos.x, p.z - pad.pos.z).length()
		var alt_d: float = p.y - pad.pos.y
		if flat_d < pad.rad and alt_d > -2.5 and alt_d < 5.5 and (_dismount_cd <= 0.0 or use_tap):
			sloop_landed = true
			_dismount_craft(pad.pos, pad.yaw, "sloop")
			hud.say("Landed! Open chest for Magneto!", "chest")
			return

	# 4. Task 4: Cliff Rescue (swoop close to Talia on Cliff Spire, haul her aboard, return to Flying Town!)
	elif phase == "rescue":
		if not rescued_talia:
			var dist_t := p.distance_to(world.talia_pos)
			if dist_t < 9.5:
				_hover_rescue_t += d
				if use_tap or _hover_rescue_t > 0.25 or dist_t < 5.5:
					rescued_talia = true
					if is_instance_valid(talia_npc):
						talia_npc.visible = false
					Yard.did("helped")
					Marks.burst(self, world.talia_pos + Vector3(0, 1.0, 0), "stars", 1.8)
					hud.say("Talia aboard! Fly back to %s!" % world.town_name, "heart")
					_update_objective()
		else:
			var pad: Dictionary = world.landing_pads["town"]
			var flat_d := Vector2(p.x - pad.pos.x, p.z - pad.pos.z).length()
			var alt_d: float = p.y - pad.pos.y
			if flat_d < pad.rad + 2.0 and alt_d > -2.5 and alt_d < 6.5:
				if is_instance_valid(talia_npc):
					talia_npc.global_position = world.orin_pos + Vector3(-2.5, 0, 1.5)
					talia_npc.visible = true
					talia_npc.set_process(true)
					_set_anim(talia_npc, true)
				Yard.did("come back with it")
				_gain_once("rescue", 0.08, "rescued Mechanic Talia from the cliff and returned to town")
				phase = "repair"
				_dismount_craft(pad.pos, pad.yaw, "town")
				# Park the Great Bird neatly inside the East plaza between Orin and Belfry so walkways stay clear!
				crafts["bird"].dismount(world.orin_pos.lerp(world.belfry_pos, 0.42), pad.yaw)
				hud.say("Talia safe! Mend the Biplane now!", "gear")
				return

	# 6 & 7. Crises (CHOICE OF ORDER: Bell on Rope AND Lake Water -> Forest Fire!)
	elif phase == "crises" and c.kind == "balloon":
		var tip: Vector3 = c.get_rope_tip_world()
		# Crisis A: Hook Bronze Bell on Foundry & deliver to Belfry Tower!
		if not bell_done:
			if not bell_hooked and c.cargo != "water_full":
				if tip.distance_to(world.bell_spawn) < 6.2 or p.distance_to(world.bell_spawn + Vector3(0, 5.0, 0)) < 6.0:
					bell_hooked = true
					if crisis_first == "":
						crisis_first = "bell"
						Yard.did("choose the way")
					c.set_cargo("bell")
					world.hide_foundry_bell()
					Yard.did("tie")
					Marks.burst(self, world.bell_spawn, "stars", 1.6)
					hud.say("Bell hooked! Lift to Belfry Tower!", "star")
					_update_objective()
			elif bell_hooked:
				if tip.distance_to(world.belfry_top) < 8.0 or p.distance_to(world.belfry_top + Vector3(0, 6.0, 0)) < 8.5:
					bell_done = true
					bell_hooked = false
					c.set_cargo("water_empty" if not fire_done else "")
					world.show_bell_in_belfry(true)
					Marks.wave(self, world.belfry_top, 14.0, 0.9, Color(1.0, 0.86, 0.25))
					Marks.burst(self, world.belfry_top, "stars", 2.4)
					_gain_once("bell", 0.08, "carried the Bronze Bell on the balloon rope to its Belfry Tower")
					hud.say("The Belfry Bell rings out across the Reach!", "star")
					_check_crises_done()
					_update_objective()

		# Crisis B: Scoop Lake Water & Put Out Floating Forest Fire!
		if not fire_done and not bell_hooked:
			if c.cargo != "water_full":
				var flat_l := Vector2(p.x - world.lake_pos.x, p.z - world.lake_pos.z).length()
				if flat_l < 24.0 and tip.y <= world.lake_surface + 4.5:
					if crisis_first == "":
						crisis_first = "fire"
						Yard.did("choose the way")
					c.set_cargo("water_full")
					Yard.did("float")
					Marks.burst(self, Vector3(tip.x, world.lake_surface + 0.5, tip.z), "splash", 2.4, Color(0.3, 0.78, 1.0))
					hud.say("Water scooped! Douse Forest Fire!", "star")
					_update_objective()
			else:
				var flat_f := Vector2(p.x - world.fire_pos.x, p.z - world.fire_pos.z).length()
				var over_f: bool = flat_f < 13.5 and p.y > world.fire_pos.y - 3.5 and p.y < world.fire_pos.y + 22.0
				if over_f and (flat_f < 9.5 or Input.is_action_just_pressed("b") or use_tap):
					fire_done = true
					c.set_cargo("")
					world.extinguish_forest_fire()
					Yard.did("pour")
					Yard.did("in time")
					Marks.burst(self, world.fire_pos + Vector3(0, 2.0, 0), "splash", 3.0, Color(0.45, 0.85, 1.0))
					Marks.burst(self, world.fire_pos + Vector3(0, 4.0, 0), "smoke", 2.8, Color(0.92, 0.95, 1.0))
					_gain_once("fire", 0.08, "scooped lake water and extinguished the Floating Forest fire")
					hud.say("Fire out! Land at Forest Roost!", "star")
					_check_crises_done()
					_update_objective()

	# Land on Forest Roost once both Bell & Fire crises are done -> mount Cloud Dragon!
	elif phase == "forest_land":
		var pad: Dictionary = world.landing_pads["forest"]
		var flat_d := Vector2(p.x - pad.pos.x, p.z - pad.pos.z).length()
		var alt_d: float = p.y - pad.pos.y
		if flat_d < pad.rad + 2.0 and alt_d > -2.5 and alt_d < 8.0:
			_dismount_craft(pad.pos, pad.yaw, "forest")
			# Moor the Balloon cleanly off to the side so the Dragon launch view is wide open!
			var py: float = pad.yaw
			crafts["balloon"].dismount(pad.pos + Vector3(cos(py), 0.0, -sin(py)) * -9.0, py)
			phase = "creature"
			hud.say("Mount Dragon & follow Sky Whale!", "star")
			_update_objective()
			return

	# 8. Task 8: Follow Cloud Whale without losing it -> Wind Crest!
	elif phase == "creature":
		if not creature_started and p.distance_to(cloud_creature.global_position) < 42.0:
			creature_started = true
			cloud_creature.begin_glide()
			hud.say("Follow the Sky Whale through the cloud arches!", "star")
			_update_objective()
		if cloud_creature.done and p.distance_to(world.wind_crest_pos) < 9.0:
			if is_instance_valid(wind_crest_item):
				wind_crest_item.queue_free()
			_complete_creature_task()
			return

	# 9. Task 9: Race 3 Rivals Round the Thunderhead Storm!
	elif phase == "race":
		var target_ring: Node3D = storm_rings[storm_idx % storm_rings.size()]
		if target_ring.check_pass(p):
			if not race_started:
				race_started = true
				for rv in rivals:
					rv.start_race()
				Yard.did("race")
				hud.say("GO! Beat all 3 rivals round the Storm!", "star")
			target_ring.mark_passed()
			storm_idx += 1
			if storm_idx < storm_rings.size():
				storm_rings[storm_idx].set_active(true)
			elif storm_idx == storm_rings.size():
				# Final finish gate back at gate 0!
				storm_rings[0].passed = false
				storm_rings[0].set_active(true)
			else:
				# Crossed finish! Check if we beat at least 2 rivals (or all 3 on hard)
				var beat_n := 0
				for rv in rivals:
					if not rv.finished:
						beat_n += 1
				if beat_n >= 1:
					race_done = true
					Yard.did("outplay")
					_gain_once("race", 0.08, "won the Thunderhead Storm race against 3 rivals")
					phase = "escort"
					cargo_airship.activate()
					for rb in raider_balloons:
						if is_instance_valid(rb):
							rb.activate()
					hud.say("Storm Race WON! Defend the Airship!", "star")
				else:
					# Fair instant retry!
					storm_idx = 0
					race_started = false
					for rg in storm_rings:
						rg.passed = false
						rg.set_active(false)
					storm_rings[0].set_active(true)
					hud.say("Rivals won! Fly Start Gate to retry!", "star")
			_update_objective()

	# 10. Task 10: Escort Slow Airship & Shoot Raider Balloons (handled on destroy callback!)
	elif phase == "escort":
		if not escort_started and p.distance_to(cargo_airship.global_position) < 95.0:
			escort_started = true
			cargo_airship.activate()
			for rb in raider_balloons:
				if is_instance_valid(rb):
					rb.activate()

	# 11. Task 11: Find Fog Landing Strip by its Lights & Touch Down!
	elif phase == "fog" and not fog_landed:
		var pad: Dictionary = world.landing_pads["fog"]
		var flat_d := Vector2(p.x - pad.pos.x, p.z - pad.pos.z).length()
		var alt_d: float = p.y - pad.pos.y
		if flat_d < pad.rad + 2.0 and alt_d > -2.5 and alt_d < 6.5:
			fog_landed = true
			skipper_npc.set_process(true)
			_set_anim(skipper_npc, true)
			_dismount_craft(pad.pos, pad.yaw, "fog")
			hud.say("Landed in fog! Talk to Skipper!", "star")
			return

	# 12B. Task 12B: Land on Sky Fortress Flight Deck once Flak Guns are Silenced!
	elif phase == "breach" and not fortress_landed:
		var pad: Dictionary = world.landing_pads["fortress"]
		var flat_d := Vector2(p.x - pad.pos.x, p.z - pad.pos.z).length()
		var alt_d: float = p.y - pad.pos.y
		if flat_d < pad.rad + 2.0 and alt_d > -2.5 and alt_d < 7.0:
			fortress_landed = true
			captain.visible = true
			_set_anim(captain, true)
			captain.set_physics_process(true)
			for g in deck_guards:
				g.visible = true
				_set_anim(g, true)
				g.set_physics_process(true)
			_dismount_craft(pad.pos, pad.yaw, "fortress")
			hud.say("On %s! Breach the Bulkhead!" % world.fortress_name, "key")
			return

	# Manual dismount on any landing pad with X if player desires
	if use_tap and _dismount_cd <= 0.0:
		for k in world.landing_pads:
			var pad: Dictionary = world.landing_pads[k]
			if Vector2(p.x - pad.pos.x, p.z - pad.pos.z).length() < pad.rad and absf(p.y - pad.pos.y) < 5.5:
				_dismount_craft(pad.pos, pad.yaw, k)
				return


func _check_crises_done() -> void:
	if bell_done and fire_done:
		phase = "forest_land"


func _update_objective() -> void:
	var txt := ""
	var mark: Variant = null
	match phase:
		"school":
			if active_craft == null:
				txt = "Mount the Hang Glider on the pier (X)"
				mark = crafts["glider"]
			else:
				txt = "Fly through School Rings (%d / %d)" % [school_idx, school_rings.size()]
				mark = school_rings[mini(school_idx, school_rings.size() - 1)]
		"arch":
			txt = "Dive into the Canyon & fly under the Stone Arch"
			mark = arch_ring
		"sloop":
			if active_craft != null:
				txt = "Land on the Small Sky-Sloop deck"
				mark = world.sloop_pad
			else:
				txt = "Open the Sloop Chest for the Brass Magneto (X)"
				mark = sloop_chest
		"rescue":
			if active_craft == null:
				txt = "Mount the Great Bird on the Sloop bow (X)"
				mark = crafts["bird"]
			elif not rescued_talia:
				txt = "Swoop to the Cliff Spire & rescue Talia"
				mark = world.talia_pos
			else:
				txt = "Fly Talia safely back to %s" % world.town_name
				mark = world.town_return_pad
		"repair":
			if not magneto_installed:
				txt = "Install Brass Magneto in Biplane engine bay (X)"
				mark = world.engine_bay_pos
			elif not has_fuel:
				txt = "Climb Hangar loft & open Fuel Locker (X)"
				mark = fuel_chest
			elif not fuel_poured:
				txt = "Pour Aviation Fuel into Biplane engine bay (X)"
				mark = world.engine_bay_pos
			else:
				txt = "Turn the Hangar Fuel Pressure Valve (X)"
				mark = valve_lever
		"crises":
			if active_craft == null or active_craft.kind != "balloon":
				txt = "Mount the Hot-Air Balloon (Bell or Forest Fire!)"
				mark = crafts["balloon"]
			elif bell_hooked:
				txt = "Carry the Bronze Bell to the Belfry Tower!"
				mark = world.belfry_top
			elif active_craft.cargo == "water_full":
				txt = "Put out the Floating Forest Fire with Lake Water!"
				mark = world.fire_pos
			elif not bell_done and not fire_done:
				txt = "Hook the Foundry Bell OR scoop Alpine Lake water"
				mark = world.lake_pos if prefer_fire_first else world.bell_spawn
			elif not bell_done:
				txt = "Hook the Bronze Bell at the Foundry Islet"
				mark = world.bell_spawn
			else:
				txt = "Lower Balloon rope into Alpine Lake for water"
				mark = world.lake_pos
		"forest_land":
			txt = "Land at the Floating Forest Roost"
			mark = world.forest_roost_pad
		"creature":
			if active_craft == null:
				txt = "Mount the Cloudscale Dragon (X)"
				mark = crafts["dragon"]
			elif not cloud_creature.done:
				txt = "Follow the Sky Whale without losing it"
				mark = cloud_creature
			else:
				txt = "Collect the Wind Crest revealed by the Sky Whale"
				mark = world.wind_crest_pos
		"race":
			txt = "Storm Race: fly through Pylon %d / %d ahead of rivals!" % [mini(storm_idx + 1, storm_rings.size() + 1), storm_rings.size() + 1]
			mark = storm_rings[storm_idx % storm_rings.size()]
		"escort":
			var alive := raider_balloons.filter(func(x): return is_instance_valid(x) and not x.dead)
			txt = "Shoot down Raider Balloons (%d left) & escort Airship!" % alive.size()
			mark = alive[0] if not alive.is_empty() else cargo_airship
		"fog":
			if active_craft != null:
				txt = "Find the Fog Landing Strip by its lights & land"
				mark = world.fog_pad
			else:
				txt = "Talk to the Airship Skipper for the Breach Key (X)"
				mark = skipper_npc
		"flak":
			if active_craft == null:
				txt = "Mount the Brass Twin Jet Pack (X)"
				mark = crafts["jetpack"]
			else:
				var alive := flak_turrets.filter(func(x): return is_instance_valid(x) and not x.dead)
				txt = "Silence the Sky Fortress Flak Guns (%d left)" % alive.size()
				mark = alive[0] if not alive.is_empty() else world.fortress_deck_pad
		"breach":
			if active_craft != null:
				txt = "Land on the Sky Fortress Flight Deck!"
				mark = world.fortress_deck_pad
			else:
				txt = "Unlock the Armored Bulkhead Door (X)"
				mark = fortress_door
		"captain":
			txt = "Defeat %s on the Windswept Wing!" % world.captain_name
			mark = captain
	if txt != _last_goal_text:
		_last_goal_text = txt
		hud.goal(txt)
	if typeof(mark) != typeof(_goal_mark_node) or mark != _goal_mark_node:
		_goal_mark_node = mark
		hud.mark(mark, txt)


func _landing_want(what_id: String, pad: Dictionary, radius := 6.5) -> Dictionary:
	var p := active_craft.global_position
	var deck: Vector3 = pad.pos
	var prad: float = pad.rad
	var flat_d := Vector2(p.x - deck.x, p.z - deck.z).length()
	if p.y < deck.y + 1.0 and flat_d < prad + 14.0:
		var pyaw: float = pad.yaw
		var aft := Vector3(sin(pyaw), 0.0, cos(pyaw))
		var climb_pt: Vector3 = deck + aft * (prad + 16.0) + Vector3(0, 12.0, 0)
		return {"what": what_id, "verb": "land", "at": climb_pt, "radius": 8.0,
			"far": func(): return active_craft.global_position.distance_to(climb_pt) + 28.0}
	return {"what": what_id, "verb": "land", "at": deck + Vector3(0, 1.4, 0), "radius": radius}


func wants() -> Array:
	if hud and hud.waiting():
		return [hud.want()]
	if Yard.ended:
		return []

	match phase:
		"school":
			if active_craft == null:
				var c: Node3D = crafts["glider"]
				var w := {"what": "mount glider", "verb": "ride", "at": c, "radius": 2.4}
				if hero.global_position.distance_to(c.global_position) < 3.6:
					w.press = "x"
				return [w]
			var rg: Node3D = school_rings[mini(school_idx, school_rings.size() - 1)]
			return [{"what": "school ring %d" % school_idx, "verb": "fly", "at": rg.global_position, "radius": 5.5}]

		"arch":
			var p := active_craft.global_position if active_craft else hero.global_position
			var to_entry: float = p.distance_to(world.arch_entry)
			var passed_entry: bool = (p - world.arch_entry).dot(world.arch_dir) > -6.0
			if not passed_entry and to_entry > 18.0:
				return [{"what": "approach canyon arch", "verb": "dive", "at": world.arch_entry, "radius": 8.0}]
			return [{"what": "under canyon arch", "verb": "fly", "at": world.arch_center + Vector3(0, 10.0, 0), "radius": 7.5}]

		"sloop":
			if active_craft != null:
				return [_landing_want("land on sloop", world.landing_pads["sloop"], 5.5)]
			var w := {"what": "open sloop chest", "verb": "open", "at": sloop_chest, "radius": 1.6}
			if hero.global_position.distance_to(sloop_chest.global_position) < 2.2:
				w.press = "x"
			return [w]

		"rescue":
			if active_craft == null:
				var c: Node3D = crafts["bird"]
				var w := {"what": "mount bird", "verb": "ride", "at": c, "radius": 2.4}
				if hero.global_position.distance_to(c.global_position) < 3.6:
					w.press = "x"
				return [w]
			if not rescued_talia:
				var w := {"what": "rescue talia", "verb": "rescue", "at": world.talia_pos + Vector3(0, 2.0, 0), "radius": 5.0}
				if active_craft.global_position.distance_to(world.talia_pos) < 8.5:
					w.press = "x"
				return [w]
			return [_landing_want("return to town", world.landing_pads["town"], 6.5)]

		"repair":
			if not magneto_installed:
				var w := {"what": "install magneto", "verb": "repair", "at": world.engine_bay_pos, "radius": 2.2}
				if hero.global_position.distance_to(world.engine_bay_pos) < 3.0:
					w.press = "x"
				return [w]
			if not has_fuel:
				var w := {"what": "get hangar fuel", "verb": "open", "at": fuel_chest, "radius": 1.6}
				if hero.global_position.distance_to(fuel_chest.global_position) < 2.2:
					w.press = "x"
				return [w]
			if not fuel_poured:
				var w := {"what": "pour fuel", "verb": "pour", "at": world.engine_bay_pos, "radius": 2.2}
				if hero.global_position.distance_to(world.engine_bay_pos) < 3.0:
					w.press = "x"
				return [w]
			var w := {"what": "turn fuel valve", "verb": "use", "at": valve_lever, "radius": 1.6}
			if hero.global_position.distance_to(valve_lever.global_position) < 2.2:
				w.press = "x"
			return [w]

		"crises":
			if active_craft == null:
				var c: Node3D = crafts["balloon"]
				var w := {"what": "mount balloon", "verb": "ride", "at": c, "radius": 2.6}
				if hero.global_position.distance_to(c.global_position) < 3.8:
					w.press = "x"
				return [w]
			if prefer_fire_first and not fire_done and not bell_hooked:
				if active_craft.cargo != "water_full":
					return [{"what": "scoop lake water", "verb": "dip", "at": world.lake_pos + Vector3(0, 4.8, 0), "radius": 6.0}]
				var wf := {"what": "douse forest fire", "verb": "pour", "at": world.fire_pos + Vector3(0, 8.5, 0), "radius": 7.5}
				if Vector2(active_craft.global_position.x - world.fire_pos.x, active_craft.global_position.z - world.fire_pos.z).length() < 12.0:
					wf.press = "b"
				return [wf]
			if not bell_done:
				if not bell_hooked:
					return [{"what": "hook bronze bell", "verb": "hook", "at": world.bell_spawn + Vector3(0, 5.2, 0), "radius": 4.8}]
				return [{"what": "deliver bell to belfry", "verb": "carry", "at": world.belfry_top + Vector3(0, 6.2, 0), "radius": 5.5}]
			if not fire_done:
				if active_craft.cargo != "water_full":
					return [{"what": "scoop lake water", "verb": "dip", "at": world.lake_pos + Vector3(0, 4.8, 0), "radius": 6.0}]
				var w := {"what": "douse forest fire", "verb": "pour", "at": world.fire_pos + Vector3(0, 8.5, 0), "radius": 7.5}
				if Vector2(active_craft.global_position.x - world.fire_pos.x, active_craft.global_position.z - world.fire_pos.z).length() < 12.0:
					w.press = "b"
				return [w]

		"forest_land":
			return [_landing_want("land at forest roost", world.landing_pads["forest"], 6.5)]

		"creature":
			if active_craft == null:
				var c: Node3D = crafts["dragon"]
				var w := {"what": "mount dragon", "verb": "ride", "at": c, "radius": 2.8}
				if hero.global_position.distance_to(c.global_position) < 3.8:
					w.press = "x"
				return [w]
			if not cloud_creature.done:
				return [{"what": "follow sky whale", "verb": "follow", "at": cloud_creature.global_position + Vector3(0, 1.5, 0), "radius": 10.0,
					"far": func():
						var rem := cloud_creature.global_position.distance_to(world.wind_crest_pos)
						return rem + maxf(0.0, active_craft.global_position.distance_to(cloud_creature.global_position) - 12.0)}]
			return [{"what": "take wind crest", "verb": "take", "at": world.wind_crest_pos, "radius": 6.0}]

		"race":
			var rg: Node3D = storm_rings[storm_idx % storm_rings.size()]
			return [{"what": "storm gate %d" % storm_idx, "verb": "race", "at": rg.global_position, "radius": 6.0}]

		"escort":
			var alive := raider_balloons.filter(func(x): return is_instance_valid(x) and not x.dead)
			if alive.is_empty():
				return [{"what": "escort airship", "verb": "fly", "at": world.fog_pad, "radius": 8.0}]
			var tgt: Node3D = alive[0]
			var best_d := 1e9
			for rb in alive:
				var dd := Yard.me.global_position.distance_to(rb.aim_point())
				if dd < best_d:
					best_d = dd
					tgt = rb
			var pt: Vector3 = tgt.aim_point()
			var w := {"what": "shoot raider %d" % tgt.get_instance_id(), "verb": "shoot", "at": pt, "radius": 18.0,
				"far": func():
					if not is_instance_valid(tgt) or tgt.dead:
						return 0.0
					return maxf(0.0, Yard.me.global_position.distance_to(tgt.aim_point()) - 28.0) + 28.0 * (tgt.hp / tgt.max_hp)}
			if Yard.me.global_position.distance_to(pt) < 62.0:
				w.press = "zr"
			return [w]

		"fog":
			if active_craft != null:
				return [_landing_want("land on fog strip", world.landing_pads["fog"], 7.0)]
			var w := {"what": "talk to skipper", "verb": "talk", "at": skipper_npc, "radius": 1.8}
			if hero.global_position.distance_to(skipper_npc.global_position) < 2.2:
				w.press = "x"
			return [w]

		"flak":
			if active_craft == null:
				var c: Node3D = crafts["jetpack"]
				var w := {"what": "mount jetpack", "verb": "ride", "at": c, "radius": 2.4}
				if hero.global_position.distance_to(c.global_position) < 3.6:
					w.press = "x"
				return [w]
			var alive := flak_turrets.filter(func(x): return is_instance_valid(x) and not x.dead)
			if alive.is_empty():
				return [_landing_want("approach fortress deck", world.landing_pads["fortress"], 7.0)]
			var tgt: Node3D = alive[0]
			var best_d := 1e9
			for ft in alive:
				var dd := Yard.me.global_position.distance_to(ft.aim_point())
				if dd < best_d:
					best_d = dd
					tgt = ft
			var pt: Vector3 = tgt.aim_point()
			var w := {"what": "silence flak %d" % tgt.get_instance_id(), "verb": "shoot", "at": pt + Vector3(0, 4.0, 0), "radius": 18.0,
				"far": func():
					if not is_instance_valid(tgt) or tgt.dead:
						return 0.0
					return maxf(0.0, Yard.me.global_position.distance_to(tgt.aim_point() + Vector3(0, 4.0, 0)) - 26.0) + 28.0 * (tgt.hp / tgt.max_hp)}
			if Yard.me.global_position.distance_to(pt) < 74.0:
				w.press = "zr"
			return [w]

		"breach":
			if active_craft != null:
				return [_landing_want("land on fortress", world.landing_pads["fortress"], 7.0)]
			var live_guards := deck_guards.filter(func(g): return is_instance_valid(g) and not g.dead)
			if not live_guards.is_empty() and hero.global_position.distance_to(live_guards[0].global_position) < 10.0:
				return [live_guards[0].want()]
			var w := {"what": "unlock bulkhead door", "verb": "unlock", "at": fortress_door, "radius": 2.0}
			if hero.global_position.distance_to(fortress_door.global_position) < 2.6:
				w.press = "x"
			return [w]

		"captain":
			if is_instance_valid(captain) and not captain.dead:
				return [captain.want()]

	return []
