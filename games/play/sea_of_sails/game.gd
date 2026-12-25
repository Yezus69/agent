extends "res://yard/game.gd"
## SEA OF SAILS — A small ship on a big sea with weather that means it.
## Sail between 5–8 procedurally drawn islands to gather 4 Chart Pieces, vanquish the Three-Phase Sea Serpent,
## dig up the Sovereign's Coffer on the charted Crown Atoll, and carry it safely aboard!

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")

const OceanScript := preload("res://play/sea_of_sails/sea_ocean.gd")
const ShipScript := preload("res://play/sea_of_sails/ship.gd")
const IslandsScript := preload("res://play/sea_of_sails/islands.gd")
const EncountersScript := preload("res://play/sea_of_sails/sea_encounters.gd")
const NauticalUIScript := preload("res://play/sea_of_sails/nautical_ui.gd")

var hero: CharacterBody3D
var cam: Camera3D
var hud: CanvasLayer
var nui: CanvasLayer
var ocean: Node3D
var ship: Node3D
var arch: Node3D
var enc: Node3D

var islands := []
var reefs := []
var trader_isle: Dictionary = {}
var atoll_isle: Dictionary = {}

# Progression & economy
var chart_pieces := 0
var gold := 0
var max_hearts := 5
var has_sea_heart := false
var ship_boarded_once := false
var bought_upgrade := false
var returned_to_trader := false
var carrying_coffer := false
var coffer_secured := false
var current_rumour := ""
var sticky_goal := ""  # locks chosen objective until done so wants() never oscillates
var sim_time := 0.0
var chart_toggle_cd := 0.0
var use_cd := 0.0
var _serpent_announced := false
var _atoll_unlocked := false
var _last_moored_idx := -1
var _death_recover_t := 0.0
var _saw_trader := true
var _had_ship_fish := false


func about() -> Dictionary:
	return {
		"title": "Sea of Sails",
		"manual": "Captain your wooden sloop across a newly charted archipelago of five to eight islands. Walk freely on your moving deck: man the wheel to sail with the turning wind, trim or reef sails, weigh and drop anchor, fire port and starboard cannons, climb the crow's nest to spot distant shores, fish off the stern, and descend to the hold to patch leaks with oak planks. Gather the four pieces of the broken chart — one held by the rival pirate sloop The Red Harpy, three hidden on islands (a tidal grotto that opens at low tide, a watchtower mechanism, a fishing village's wish, a jungle colossus, a smugglers' den, or a sunken shipwreck to dive before your air runs out). Trade gold at the quay for better sails, an iron ram, stronger hearts, planks, or rumours. When the chart is whole, read it by landmarks and compass, defeat Virel the three-phase Sea Serpent, dig up the Sovereign's Coffer on the Crown Atoll, and carry it back aboard your ship.",
		"buttons": {
			"a": "jump; swim up; weigh or drop anchor at the wheel",
			"b": "cutlass strike; fire cannon broadside at the wheel",
			"x": "use wheel, cannon, anchor, plank, fish, dig, talk, buy, carry",
			"y": "open or close the nautical chart",
			"r": "dodge roll / sprint; trim sails to the wind",
			"zl": "raise buckler / dive underwater / reef sails",
			"zr": "heavy cutlass strike / fire broadside",
			"l": "lock on to a foe",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 8,
	}


func build(r: RandomNumberGenerator) -> void:
	Lib.style = "painted"
	gold = 6 if Yard.hard < 0.35 else 4
	max_hearts = 5

	# Pick a distinct maritime sky/light mood per life!
	var moods := [
		{"light": "morning", "deep": Color(0.03, 0.19, 0.34), "shallow": Color(0.11, 0.58, 0.58)},
		{"light": "noon", "deep": Color(0.02, 0.16, 0.32), "shallow": Color(0.09, 0.62, 0.60)},
		{"light": "afternoon", "deep": Color(0.04, 0.18, 0.30), "shallow": Color(0.14, 0.55, 0.52)},
		{"light": "sunset", "deep": Color(0.06, 0.14, 0.28), "shallow": Color(0.18, 0.48, 0.50)},
		{"light": "dawn", "deep": Color(0.05, 0.17, 0.32), "shallow": Color(0.15, 0.52, 0.56)},
		{"light": "overcast", "deep": Color(0.04, 0.15, 0.24), "shallow": Color(0.13, 0.42, 0.44)},
	]
	var mood: Dictionary = moods[r.randi() % moods.size()]
	var styles := ["painted", "painted", "real", "cel"]
	var style_pick: String = styles[r.randi() % 4]

	# 1. Build Archipelago (5 to 8 islands, reefs, sea navigation graph)
	arch = IslandsScript.new()
	arch.name = "Archipelago"
	add_child(arch)
	var arch_data: Dictionary = arch.build_archipelago(r, Yard.hard, self)
	islands = arch_data.islands
	reefs = arch_data.reefs
	trader_isle = arch_data.trader
	atoll_isle = arch_data.atoll

	# 2. Build Ocean, Turning Wind, Tide Cycle, Waterspouts & Fog-Bell Channel
	ocean = OceanScript.new()
	ocean.name = "Ocean"
	add_child(ocean)
	ocean.setup(r, arch_data.fog_center, arch_data.fog_bells, Yard.hard, mood)

	# 3. Build Player's Walkable Sailing Ship moored right beside Trader's Quay!
	ship = ShipScript.new()
	ship.name = "PlayerShip"
	add_child(ship)
	var start_moor: Vector3 = trader_isle.dock_pos + trader_isle.dock_dir * 6.0
	var start_yaw := wrapf(trader_isle.dock_yaw + PI * 0.5, -PI, PI)
	ship.build_ship(r, start_moor, start_yaw)
	ship.planks = 4 if Yard.hard < 0.4 else 3
	ship.cannon_fired.connect(_on_ship_cannon_fired)
	ship.leak_sprung.connect(_on_leak_sprung)
	ship.leak_repaired.connect(_on_leak_repaired)
	ship.fish_caught.connect(_on_ship_fish_caught)
	ship.crows_nest_reached.connect(_on_crows_nest_reached)

	# Register dynamic ship spots & connect ship_deck <-> nearby island docks!
	Yard.spot("ship_deck", ship.world_station(Vector3(0.0, ship.DECK_Y, 0.5)), 2.8)
	Yard.spot("ship_helm", ship.world_station(ship.POS_HELM), 2.2)
	Yard.spot("ship_hold", ship.world_station(Vector3(0.0, ship.HOLD_Y, -0.8)), 2.4)
	Yard.spot("ship_nest", ship.world_station(ship.POS_NEST), 2.0)
	var on_foot := func(): return not ship.at_helm
	Yard.road("ship_deck", "ship_helm", "walk", on_foot, true)
	Yard.road("ship_deck", "ship_hold", "walk", on_foot, true)
	Yard.road("ship_deck", "ship_nest", "climb", on_foot, true)
	for isl in islands:
		var idx: int = isl.idx
		var near_fn := func(): return not ship.at_helm and Vector2(ship.position.x - islands[idx].pos.x, ship.position.z - islands[idx].pos.z).length() < islands[idx].radius + 26.0
		Yard.road("ship_deck", isl.dock_spot, "walk", near_fn, true)

	# 4. Build Open-Sea Encounters (Pirate Sloop, Silver Whale, Buoy Race, 3-Phase Sea Serpent!)
	enc = EncountersScript.new()
	enc.name = "SeaEncounters"
	add_child(enc)
	enc.setup_encounters(r, Yard.hard, islands, atoll_isle.pos, trader_isle.pos)
	enc.pirate_defeated.connect(_on_pirate_defeated)
	enc.whale_cache_claimed.connect(_on_whale_cache_claimed)
	enc.race_started.connect(_on_race_started)
	enc.race_finished.connect(_on_race_finished)
	enc.serpent_phase_broken.connect(_on_serpent_phase_broken)
	enc.serpent_defeated.connect(_on_serpent_defeated)

	# 5. Build Hero standing on Trader's Quay facing their moored ship!
	var hero_model := "people/ranger_woman" if r.randf() < 0.5 else "people/ranger_man"
	hero = Hero.new("adventurer", {
		"model": hero_model,
		"tall": 1.72,
		"run": 6.2,
		"sprint": 8.4,
		"jump": 1.65,
		"jumps": 2,
		"swim": 4.4,
		"climb": 3.4,
		"breath": lerpf(24.0, 16.0, Yard.hard),
		"weapon": "sword",
		"power": 0.28,
		"reach": 1.9,
		"block": true,
		"holds": {"right": "pirate_kit/weapon_cutlass"},
		"lives": 4 if Yard.hard < 0.4 else 3,
		"bottom": -22.0,
		"bottom_costs": 0.35,
	})
	hero.position = trader_isle.dock_pos + Vector3(0.0, 0.2, 0.0)
	hero.rotation.y = trader_isle.dock_yaw
	hero.checkpoint = hero.position
	hero.checkpoint_face = trader_isle.dock_yaw
	add_child(hero)
	hero.died.connect(_on_hero_died)
	hero.returned.connect(_on_hero_returned)

	# 6. Camera (smooth 3rd person on foot, pulls back cinematically when at the ship's wheel!)
	cam = Cam.new(hero, {
		"kind": "behind",
		"distance": 5.2,
		"height": 0.55,
		"tilt": -0.22,
		"fov": 66.0,
		"drift": 0.65,
	})
	cam.far = 520.0
	add_child(cam)

	# 7. Dress Lighting, Sky & Style with kit/look.gd!
	Look.dress(self, r, {
		"where": "outdoors",
		"light": mood.light,
		"weather": "clear",
		"style": style_pick,
		"size": 120.0,
	})
	var we := get_tree().root.find_children("*", "WorldEnvironment", true, false)
	if we.size() > 0 and we[0].environment:
		ocean.attach_environment(we[0].environment)

	# 8. Build Kit HUD (clean top-left hearts/stamina/breath + top-center goal; zero overlap with bottom-center hint!)
	hud = Hud.new("hearts", {
		"hearts": max_hearts,
		"map": false,
		"compass": false,
		"pause": false,
		"hints": false,
		"at": {"health": "tl", "lives": "tl", "stamina": "tl", "breath": "tl", "goal": "tc"},
		"back": "261a0ee0",
		"edge": "d8ad4c",
		"accent": "ffd24c",
		"ink": "fff5dc",
	})
	add_child(hud)
	hud.lives(hero.s.lives)
	hud.goal("Board %s & gather 4 Chart Pieces (0/4)" % ship.ship_name)
	hud.say("Welcome to %s! Board ship or see Orin." % trader_isle.name)

	nui = NauticalUIScript.new()
	nui.name = "NauticalUI"
	add_child(nui)
	nui.state.ship_name = ship.ship_name
	nui.state.islands = islands
	nui.mark_chart_dirty()

	# Initial mooring gangplank deployed at Trader's Quay!
	ship.set_gangplank(trader_isle.dock_pos, true)


func is_at_helm() -> bool:
	return is_instance_valid(ship) and ship.at_helm


# ==============================================================================================
# PHYSICS LOOP
# ==============================================================================================
func _physics_process(d: float) -> void:
	if Yard.ended:
		return
	sim_time += d
	chart_toggle_cd = maxf(0.0, chart_toggle_cd - d)
	use_cd = maxf(0.0, use_cd - d)

	# Toggle Real Nautical Chart with Y (non-blocking; auto-furls after 6.5s so view stays clear!)
	if Input.is_action_just_pressed("y") and chart_toggle_cd <= 0.0 and not hud.waiting():
		chart_toggle_cd = 0.25
		nui.chart_open = not nui.chart_open
		nui.chart_open_t = 0.0
		if nui.chart_open:
			Yard.did("map")

	# Step open-sea encounters first (tells us if Serpent Phase 3 forces a storm!)
	var enc_ev: Dictionary = enc.step_encounters(d, ocean, ship, hero, islands)
	var focus: Vector3 = ship.position if ship.at_helm else hero.global_position
	ocean.step(d, focus, islands, enc_ev.get("force_storm", 0.0))

	# Step player ship (wind, sails, rudder, heel, pitch, reefs, waterspouts, deck carrying!)
	var btarget = enc.active_broadside_target(ship.position)
	var ship_ev: Dictionary = ship.step_ship(d, ocean, hero, cam, islands, reefs, btarget)
	if ship_ev.scraped_reef:
		hud.say("Scraped a jagged reef! Check the hold for leaks!")
	if ship_ev.waterspout_hit:
		hud.say("Caught by a waterspout! Hold fast & patch leaks!")

	# Update dynamic Yard spots on the moving ship!
	# While steering at the helm, tuck deck spots below y=-60 so Yard._near() snaps directly
	# to the Sea Navigation Graph (moor_spot / sea_i at y=2.95) and routes cleanly AROUND islands!
	if ship.at_helm:
		var tuck := Vector3(0.0, -60.0, 0.0)
		Yard.spots["ship_deck"].pos = tuck
		Yard.spots["ship_helm"].pos = tuck
		Yard.spots["ship_hold"].pos = tuck
		Yard.spots["ship_nest"].pos = tuck
	else:
		Yard.spots["ship_deck"].pos = ship.world_station(Vector3(0.0, ship.DECK_Y, 0.5))
		Yard.spots["ship_helm"].pos = ship.world_station(ship.POS_HELM)
		Yard.spots["ship_hold"].pos = ship.world_station(Vector3(0.0, ship.HOLD_Y, -0.8))
		Yard.spots["ship_nest"].pos = ship.world_station(ship.POS_NEST)

	# Step islands (tides, beacons, village cooking, underwater vents, reef sharks)
	var isl_ev: Dictionary = arch.step_islands(d, ocean, hero)
	for note in isl_ev.notes:
		hud.say(note)

	# Discover islands when sailing within 42 m!
	for isl in islands:
		if not isl.discovered and Vector2(focus.x - isl.pos.x, focus.z - isl.pos.z).length() < isl.radius + 32.0:
			isl.discovered = true
			nui.mark_chart_dirty()
			hud.say("Sighted %s (%s)!" % [isl.name, isl.landmark])
			if isl.kind == "trader" and chart_pieces > 0:
				returned_to_trader = true

	# Awake the Three-Phase Sea Serpent once all 4 Chart Pieces are gathered and sailing toward Sovereign's Atoll!
	if chart_pieces >= 4 and not enc.serpent.awake and not enc.serpent.dead:
		if Vector2(ship.position.x - atoll_isle.pos.x, ship.position.z - atoll_isle.pos.z).length() < 86.0:
			enc.awake_serpent()
			if not _serpent_announced:
				_serpent_announced = true
				hud.say("VIREL, COIL OF THE TRENCH awakens! Fire cannons or ram!")

	# Update gangplank to nearest moored island dock!
	var nearest_isl := _nearest_island(ship.position)
	var near_dock_d := Vector2(ship.position.x - nearest_isl.dock_pos.x, ship.position.z - nearest_isl.dock_pos.z).length()
	if not ship.at_helm and near_dock_d < 22.0:
		ship.set_gangplank(nearest_isl.dock_pos, true)
		_last_moored_idx = nearest_isl.idx
	else:
		ship.set_gangplank(Vector3.ZERO, false)

	# Smoothly adjust camera distance/height between sailing and on-foot!
	var want_dist := 13.8 if ship.at_helm else 5.2
	var want_h := 3.4 if ship.at_helm else 0.55
	cam.s.distance = lerpf(cam.s.distance, want_dist, clampf(d * 4.5, 0.0, 1.0))
	cam.s.height = lerpf(cam.s.height, want_h, clampf(d * 4.5, 0.0, 1.0))

	# Keep carried Sovereign's Coffer held cleanly in front of hero while carrying!
	if carrying_coffer:
		var cof: RigidBody3D = atoll_isle.quest.coffer
		if is_instance_valid(cof):
			cof.freeze = true
			cof.collision_layer = 0
			cof.global_position = hero.global_position + Vector3.UP * 1.15 + hero.forward() * 0.65
			cof.rotation.y = hero.face
			# Auto-secure when reaching ship's Coffer Pedestal!
			if hero.global_position.distance_to(ship.world_station(ship.POS_PEDESTAL)) < 2.8:
				_complete_victory()
				return

	# Process contextual X interactions & hint text!
	var hint := _check_interactions()

	# Update HUD boss bar & nautical UI state
	if enc.serpent.awake and not enc.serpent.dead:
		hud.boss("Virel, Coil of the Trench (Phase %d)" % enc.serpent.phase, enc.serpent.hp / maxf(enc.serpent.max_hp, 1.0))
	elif not enc.pirate.lame and not enc.pirate.claimed and ship.position.distance_to(enc.pirate.pos) < 55.0:
		hud.boss("The Red Harpy", enc.pirate.hp / maxf(enc.pirate.max_hp, 1.0))
	else:
		var jb_bar := false
		for isl in islands:
			if isl.kind == "jungle" and not isl.quest.beast_dead and is_instance_valid(isl.quest.beast) and isl.quest.beast.fighting:
				jb_bar = true
		if not jb_bar:
			hud.boss("")

	_sync_nautical_ui(hint, d)


func _nearest_island(p: Vector3) -> Dictionary:
	var best: Dictionary = islands[0]
	var best_d := 1e9
	for isl in islands:
		var d := Vector2(p.x - isl.pos.x, p.z - isl.pos.z).length()
		if d < best_d:
			best_d = d
			best = isl
	return best


func _check_interactions() -> String:
	if hud.waiting() or hero.mode == "dead":
		return ""
	var pressed_x := Input.is_action_just_pressed("x") and use_cd <= 0.0
	var hp := hero.global_position

	# 1. If currently at the ship's wheel: X leaves the wheel!
	if ship.at_helm:
		if pressed_x:
			use_cd = 0.35
			ship.at_helm = false
			hero.stop(false)
			hero.put(ship.world_station(ship.POS_HELM + Vector3(0.0, 0.15, -1.0)), ship.heading)
			return ""
		return "[A] Anchor [R] Trim [B] Fire [X] Leave"

	# 2. If carrying Sovereign's Coffer: near ship hull/gangplank -> board cleanly; near pedestal -> secure!
	if carrying_coffer:
		if ship.is_point_aboard(hp):
			if hp.distance_to(ship.world_station(ship.POS_PEDESTAL)) < 3.4:
				if pressed_x:
					_complete_victory()
				return "[X] Secure Sovereign's Coffer aboard!"
			return "Carry Sovereign's Coffer to the Golden Pedestal!"
		var d_ship := Vector2(hp.x - ship.position.x, hp.z - ship.position.z).length()
		if d_ship < 11.5:
			if pressed_x:
				use_cd = 0.3
				hero.put(ship.world_station(Vector3(0.0, ship.DECK_Y + 0.2, 0.4)), ship.heading)
				Yard.did("carry")
				hud.say("Hoisted the Sovereign's Coffer aboard!")
			return "[X] Hoist Sovereign's Coffer aboard!"
		return "Carry Sovereign's Coffer back to %s!" % ship.ship_name

	# 3. Swimming / near ship hull -> quick board onto deck (auto-vault when swimming right against hull!)
	if not ship.is_point_aboard(hp):
		var d_hull := Vector2(hp.x - ship.position.x, hp.z - ship.position.z).length()
		var swim_vault: bool = hero.mode == "swim" and d_hull < 4.9 and use_cd <= 0.0
		if swim_vault or (d_hull < 9.5 and (hero.mode == "swim" or hp.y < 2.2)):
			if pressed_x or swim_vault:
				use_cd = 0.35
				hero.put(ship.world_station(Vector3(0.0, ship.DECK_Y + 0.15, 0.6)), ship.heading)
				Yard.did("climb")
				if not ship_boarded_once:
					ship_boarded_once = true
					hud.say("Aboard %s! Take the helm at the stern!" % ship.ship_name)
				return ""
			return "[X] Climb aboard %s" % ship.ship_name

	# 4. Ship Deck & Hold Stations (when aboard!)
	if ship.is_point_aboard(hp):
		# A. Ship's Wheel (Helm)
		if hp.distance_to(ship.world_station(ship.POS_HELM)) < 2.4:
			if pressed_x:
				use_cd = 0.28
				ship.at_helm = true
				var first_helm := not ship_boarded_once
				ship_boarded_once = true
				hero.stop(true)
				hero.global_position = ship.world_station(ship.POS_HELM)
				Yard.did("ride")
				if first_helm:
					hud.say("At the helm! [A] Anchor  [R] Trim  [B] Fire")
				return ""
			return "[X] Take the Helm"

		# B. Active Hull Leak in Hold!
		if ship.active_leak_count() > 0:
			var leak_w: Vector3 = ship.first_active_leak_world()
			if hp.distance_to(leak_w) < 2.8:
				if pressed_x:
					use_cd = 0.3
					if ship.repair_nearest_leak(hp):
						hud.say("Patched the hull leak & bailed the hold!")
					else:
						hud.say("Out of oak planks! Buy more at %s!" % trader_isle.name)
					return ""
				return "[X] Patch Leak & Bail (%d planks)" % ship.planks
			if not ship.carrying_plank and ship.planks > 0 and hp.distance_to(ship.world_station(ship.POS_PLANK_RACK)) < 2.4:
				if pressed_x:
					use_cd = 0.25
					ship.planks -= 1
					ship.carrying_plank = true
					Yard.did("take")
					hud.say("Grabbed an Oak Plank — carry it to the leak!")
					return ""
				return "[X] Take Oak Plank from Rack"

		# C. Bow Anchor Capstan
		if hp.distance_to(ship.world_station(ship.POS_ANCHOR)) < 2.3:
			if pressed_x:
				use_cd = 0.3
				ship.anchored = not ship.anchored
				Yard.did("turn knob")
				hud.say("Anchor dropped!" if ship.anchored else "Anchor weighed! Sails catching wind!")
				return ""
			return "[X] Weigh Anchor" if ship.anchored else "[X] Drop Anchor"

		# D. Port & Starboard Deck Cannons (manual load + fire!)
		if hp.distance_to(ship.world_station(ship.POS_PORT_CANNON)) < 2.3:
			if pressed_x:
				use_cd = 0.3
				if ship.port_loaded:
					ship.fire_cannon("port", enc.active_broadside_target(ship.position))
				else:
					ship.reload_cannon("port")
					hud.say("Port cannon rammed & loaded!")
				return ""
			return "[X] Fire Port Cannon" if ship.port_loaded else "[X] Reload Port Cannon"
		if hp.distance_to(ship.world_station(ship.POS_STBD_CANNON)) < 2.3:
			if pressed_x:
				use_cd = 0.3
				if ship.stbd_loaded:
					ship.fire_cannon("stbd", enc.active_broadside_target(ship.position))
				else:
					ship.reload_cannon("stbd")
					hud.say("Starboard cannon rammed & loaded!")
				return ""
			return "[X] Fire Starboard Cannon" if ship.stbd_loaded else "[X] Reload Starboard Cannon"

		# E. Stern Fishing Post
		if hp.distance_to(ship.world_station(ship.POS_FISH)) < 2.4:
			if pressed_x:
				use_cd = 0.28
				var res: String = ship.interact_fishing()
				if res == "cast":
					hud.say("Line cast! Wait for a bite...")
				elif res == "caught":
					hud.say("Caught a Silver Reef-Fish! (+Health)")
			if ship.fishing_state == "bite":
				return "[X] BITE! REEL IN FISH!"
			return "[X] Cast Fishing Line" if ship.fishing_state == "idle" else "Waiting for a bite..."

	# 5. Island Quest & Trader Interactions!
	for isl in islands:
		if Vector2(hp.x - isl.pos.x, hp.z - isl.pos.z).length() > isl.radius + 14.0:
			continue
		var h_str := _interact_island(isl, hp, pressed_x)
		if h_str != "":
			return h_str

	return ""


func _interact_island(isl: Dictionary, hp: Vector3, pressed_x: bool) -> String:
	var q: Dictionary = isl.quest
	match isl.kind:
		"trader":
			# Merchant Orin (Rumours!)
			var tpos: Vector3 = q.trader_node.global_position
			if hp.distance_to(tpos) < 3.0:
				if pressed_x:
					use_cd = 0.35
					_talk_to_trader()
				return "[X] Speak to Merchant Orin (Rumour 5g)"
			# Shipyard Upgrade Stalls
			for st in q.stalls:
				if st.bought and st.id != "planks":
					continue
				if hp.distance_to(st.world_pos) < 2.6:
					if pressed_x:
						use_cd = 0.35
						_buy_stall(st)
					return "[X] Buy %s" % st.label
		"grotto":
			if not isl.completed and hp.distance_to(isl.reward_pos) < 3.0:
				if pressed_x:
					use_cd = 0.35
					_claim_island_reward(isl, "Claimed the Tidal Grotto chest!")
				return "[X] Open Grotto Chest"
		"tower":
			if not isl.completed:
				if q.stage == 0 and hp.distance_to(q.oil_pos) < 2.8:
					if pressed_x:
						use_cd = 0.3
						q.stage = 1
						q.oil_node.visible = false
						Yard.did("take")
						Yard.did("carry")
						hud.say("Took Oil Flask! Carry it up to the jammed Gearbox!")
					return "[X] Take Oil Flask"
				if q.stage == 1 and hp.distance_to(q.gear_pos) < 3.0:
					if pressed_x:
						use_cd = 0.3
						q.stage = 2
						Yard.did("pour")
						Yard.did("put down")
						if q.gear_lbl:
							q.gear_lbl.text = "3. TURN BRASS CRANK (X)"
							q.gear_lbl.modulate = Color(0.45, 1.0, 0.55)
						hud.say("Oiled gears! Press [X] to turn Crank!")
					return "[X] Pour Oil onto Gearbox"
				if q.stage == 2 and hp.distance_to(q.gear_pos) < 3.0:
					if pressed_x:
						use_cd = 0.3
						q.stage = 3
						q.gate_node.visible = false
						q.gate_body.collision_layer = 0
						if q.beam_pivot:
							q.beam_pivot.visible = true
						if q.gear_lbl:
							q.gear_lbl.text = "BEACON LIT! VAULT OPEN"
						Yard.did("turn knob")
						Yard.did("lever")
						Yard.did("open")
						if Marks.seen:
							Marks.burst(self, q.gear_pos + Vector3.UP, "stars", 1.5)
						hud.say("Windlass turned! The Beacon lit & Vault opened!")
					return "[X] Turn Brass Windlass Crank"
				if q.stage >= 3 and hp.distance_to(isl.reward_pos) < 3.0:
					if pressed_x:
						use_cd = 0.35
						_claim_island_reward(isl, "Claimed the Beacon Tower Vault!")
					return "[X] Open Beacon Vault Chest"
		"village":
			if not isl.completed:
				# Allow using a fish caught on the ship too!
				if _had_ship_fish and not q.has_raw_fish and not q.has_roast_fish and q.cook_state == "empty":
					q.has_raw_fish = true
					_had_ship_fish = false
				if not q.has_raw_fish and not q.has_roast_fish and q.cook_state == "empty" and hp.distance_to(q.fish_pos) < 3.2:
					if pressed_x:
						use_cd = 0.25
						if q.fishing_state == "idle":
							q.fishing_state = "cast"
							q.fishing_t = 2.0
							if q.fish_lbl: q.fish_lbl.text = "WAITING FOR BITE..."
							hud.say("Line cast at Driftwood Pier! Wait for a bite...")
						elif q.fishing_state == "bite":
							q.fishing_state = "idle"
							q.has_raw_fish = true
							if q.fish_lbl: q.fish_lbl.text = "CAUGHT! ROAST AT HEARTH"
							Yard.did("in time")
							Yard.did("take")
							hud.say("Caught a Silver Reef-Fish! Roast it on the Village Hearth!")
					return "[X] REEL IN BITE!" if q.fishing_state == "bite" else ("[X] Fish at Village Pier" if q.fishing_state == "idle" else "Waiting for bite...")
				if hp.distance_to(q.hearth_pos) < 3.0:
					if q.has_raw_fish and q.cook_state == "empty":
						if pressed_x:
							use_cd = 0.3
							q.has_raw_fish = false
							q.cook_state = "cooking"
							q.cook_t = 0.0
							if q.roast_vis: q.roast_vis.visible = true
							if q.hearth_lbl: q.hearth_lbl.text = "ROASTING..."
							Yard.did("cook")
							Yard.did("light")
							hud.say("Roasting the Reef-Fish! Wait until golden...")
						return "[X] Put Reef-Fish on Hearth"
					if q.cook_state == "ready":
						if pressed_x:
							use_cd = 0.3
							q.cook_state = "empty"
							q.has_roast_fish = true
							if q.roast_vis: q.roast_vis.visible = false
							if q.hearth_lbl: q.hearth_lbl.text = "SERVE TO ELDER MARA!"
							Yard.did("in time")
							hud.say("Perfectly roasted! Serve it to Elder Mara!")
						return "[X] Take Roasted Fish"
					if q.cook_state == "cooking":
						return "Roasting... wait for golden sizzle!"
				if hp.distance_to(q.elder_pos) < 3.2:
					if q.has_roast_fish:
						if pressed_x:
							use_cd = 0.35
							q.has_roast_fish = false
							Yard.did("serve")
							Yard.did("talk")
							Yard.did("come back with it")
							if q.elder_lbl: q.elder_lbl.text = "THANK YOU, CAPTAIN!"
							_claim_island_reward(isl, "Elder Mara gratefully shares her heirloom!")
						return "[X] Serve Roasted Fish to Elder Mara"
					else:
						if pressed_x:
							use_cd = 0.35
							Yard.did("talk")
							hud.say("Elder Mara: Catch a Reef-Fish at the pier & roast it on the hearth!")
						return "[X] Talk to Elder Mara"
		"jungle":
			if not isl.completed and hp.distance_to(isl.reward_pos) < 3.2:
				if not q.beast_dead:
					return "Defeat Mossback the Colossus to unseal the shrine!"
				if pressed_x:
					use_cd = 0.35
					_claim_island_reward(isl, "Unsealed the Bramblefang Jungle Shrine!")
				return "[X] Open Jungle Shrine"
		"smugglers":
			if not isl.completed and hp.distance_to(isl.reward_pos) < 3.2:
				if pressed_x:
					use_cd = 0.35
					Yard.did("steal")
					_claim_island_reward(isl, "Stole the contraband from Cutthroat Cove!")
				return "[X] Steal Smugglers' Stash"
		"wreck":
			if not isl.completed and hp.distance_to(isl.reward_pos) < 3.8:
				if pressed_x:
					use_cd = 0.35
					Yard.did("dive")
					Yard.did("in time")
					_claim_island_reward(isl, "Recovered the Drowned Captain's Strongbox!")
				return "[X] Pry Open Drowned Strongbox"
		"atoll":
			if chart_pieces < 4:
				if hp.distance_to(q.dig_pos) < 4.0:
					return "Assemble all 4 Chart Pieces first! (%d/4)" % chart_pieces
			elif not q.dug_up:
				if hp.distance_to(q.dig_pos) < 3.4:
					if pressed_x:
						use_cd = 0.25
						q.digs += 1
						Yard.did("dig")
						if Marks.seen:
							Marks.burst(self, q.dig_pos + Vector3.UP * 0.4, "dust", 1.6)
						if q.digs >= 3:
							q.dug_up = true
							q.dig_node.visible = false
							var cof: RigidBody3D = q.coffer
							cof.visible = true
							cof.freeze = false
							cof.global_position = q.dig_pos + Vector3(0.0, 0.65, 0.0)
							Yard.gain(0.10, "dug up the Sovereign's Coffer")
							Yard.did("chest")
							if Marks.seen:
								Marks.burst(self, q.dig_pos + Vector3.UP * 0.8, "stars", 2.2)
							hud.say("UNEARTHED COFFER! Carry it aboard!")
							hud.goal("Carry the Sovereign's Coffer aboard %s!" % ship.ship_name)
						else:
							hud.say("Digging... (%d/3)!" % q.digs)
					return "[X] Dig Red X Mound (%d/3)" % q.digs
			elif not carrying_coffer and not coffer_secured:
				var cof: RigidBody3D = q.coffer
				if is_instance_valid(cof) and hp.distance_to(cof.global_position) < 3.0:
					if pressed_x:
						use_cd = 0.3
						carrying_coffer = true
						Yard.did("carry")
						Yard.did("take")
						hud.say("Carrying the heavy Sovereign's Coffer! Bring it aboard!")
					return "[X] Pick up Sovereign's Coffer"
	return ""


func _talk_to_trader() -> void:
	Yard.did("talk")
	# Find an uncompleted chart island to give a real word-based landmark rumour!
	var hint_isl = null
	for isl in islands:
		if isl.has_piece and not isl.completed:
			hint_isl = isl
			break
	if hint_isl == null:
		current_rumour = "Chart is whole! Sail for the %s at the Crown Atoll!" % _compass_bearing(trader_isle.pos, atoll_isle.pos)
		hud.say(current_rumour)
		return
	var cost := 0 if trader_isle.quest.rumours_bought == 0 else 5
	if gold < cost:
		hud.say("Orin: Bring 5 gold for a fresh rumour, or hunt pirates & buoys!")
		return
	gold -= cost
	trader_isle.quest.rumours_bought += 1
	hint_isl.rumoured = true
	nui.mark_chart_dirty()
	if cost > 0:
		Yard.did("trade")
		Yard.did("buy")
	var bearing := _compass_bearing(trader_isle.pos, hint_isl.pos)
	current_rumour = "Rumour: Look %s to %s (%s)!" % [bearing, hint_isl.name, hint_isl.landmark]
	hud.say(current_rumour)


func _compass_bearing(from: Vector3, to: Vector3) -> String:
	var dx := to.x - from.x
	var dz := to.z - from.z
	var ns := "North" if dz < -16.0 else ("South" if dz > 16.0 else "")
	var ew := "East" if dx > 16.0 else ("West" if dx < -16.0 else "")
	return (ns + "-" + ew) if (ns != "" and ew != "") else (ns + ew if (ns != "" or ew != "") else "nearby")


func _buy_stall(st: Dictionary) -> void:
	if gold < st.cost:
		hud.say("Need %d gold for %s (you have %d)." % [st.cost, st.label, gold])
		return
	gold -= st.cost
	Yard.did("trade")
	Yard.did("buy")
	Yard.did("prepare")
	if returned_to_trader or chart_pieces > 0:
		Yard.did("come back with it")
	match st.id:
		"sails":
			st.bought = true
			bought_upgrade = true
			ship.apply_upgrade("sails")
			if st.has("label_node") and st.label_node: st.label_node.text = "OWNED"
			hud.say("Fitted SILK STORM-SAILS! Faster speed & sharper tacking!")
		"ram":
			st.bought = true
			bought_upgrade = true
			ship.apply_upgrade("ram")
			if st.has("label_node") and st.label_node: st.label_node.text = "OWNED"
			hud.say("Bolted on the IRON-SHOD RAM! Smash pirates & sea serpents!")
		"hearts":
			st.bought = true
			bought_upgrade = true
			has_sea_heart = true
			max_hearts = 7
			hud.s.hearts = max_hearts
			hero.heal(1.0, "sea-heart tonic")
			ship.apply_upgrade("planks")
			if st.has("label_node") and st.label_node: st.label_node.text = "OWNED"
			hud.say("Drank SEA-HEART TONIC! +2 Hearts & +2 Oak Planks!")
		"planks":
			ship.apply_upgrade("planks")
			hud.say("Stowed +2 Oak Planks in the hold!")


func _claim_island_reward(isl: Dictionary, msg: String) -> void:
	if isl.completed:
		return
	isl.completed = true
	if isl.quest.has("chest") and is_instance_valid(isl.quest.chest):
		isl.quest.chest.visible = false
	Yard.did("chest")
	if Marks.seen:
		Marks.burst(self, isl.reward_pos + Vector3.UP * 0.7, "stars", 2.0)
	if isl.has_piece:
		gold += 8
		ship.planks += 1
		_grant_chart_piece(isl.name, msg)
	else:
		gold += 14
		ship.planks += 2
		Yard.treat("island gold hoard")
		hud.say("%s (+14 Gold, +2 Planks!)" % msg)
	nui.mark_chart_dirty()


func _grant_chart_piece(source: String, msg: String) -> void:
	if chart_pieces >= 4:
		return
	chart_pieces += 1
	if chart_pieces == 2:
		Yard.did("choose the way")
	Yard.gain(0.15, "chart piece %d from %s" % [chart_pieces, source])
	nui.mark_chart_dirty()
	if chart_pieces < 4:
		hud.say("%s Chart Piece %d/4!" % [msg, chart_pieces])
		hud.goal("Gather 4 Chart Pieces (%d/4)" % chart_pieces)
	else:
		_atoll_unlocked = true
		atoll_isle.discovered = true
		if atoll_isle.quest.dig_lbl:
			atoll_isle.quest.dig_lbl.text = "DIG HERE! (X)"
			atoll_isle.quest.dig_lbl.modulate = Color(1.0, 0.92, 0.25)
		if atoll_isle.quest.beacon:
			atoll_isle.quest.beacon.visible = true
		var brg := _compass_bearing(ship.position, atoll_isle.pos)
		current_rumour = "CHART COMPLETE! Sail %s to %s!" % [brg, atoll_isle.name]
		hud.say("ALL 4 PIECES UNITED! Find %s (%s)!" % [atoll_isle.name, brg])
		hud.goal("Sail to %s, defeat Virel & dig up the Coffer!" % atoll_isle.name)
		nui.mark_chart_dirty()


func _complete_victory() -> void:
	if coffer_secured:
		return
	coffer_secured = true
	carrying_coffer = false
	if is_instance_valid(atoll_isle.quest.coffer):
		atoll_isle.quest.coffer.visible = false
	if ship.chest_secured_vis:
		ship.chest_secured_vis.visible = true
	Yard.did("put down")
	Yard.did("come back with it")
	Yard.gain(0.12, "brought the Sovereign's Coffer aboard")
	if Marks.seen:
		Marks.burst(self, ship.world_station(ship.POS_PEDESTAL) + Vector3.UP, "stars", 2.8)
	hud.goal("VICTORY! Sovereign's Coffer aboard!")
	hud.say("Sovereign's Coffer secured! Victory!")
	Yard.over(true, "won Sea of Sails")


# ==============================================================================================
# SIGNALS FROM SHIP, ENCOUNTERS & HERO
# ==============================================================================================
func _on_ship_cannon_fired(_side: String, origin: Vector3, vel: Vector3) -> void:
	enc.spawn_shot(origin, vel, "me", 1.35 if ship.has_iron_ram else 1.15, Color(0.16, 0.16, 0.18))
	cam.shake(0.28)


func _on_leak_sprung(count: int) -> void:
	hud.say("HULL BREACH! %d leak(s) in the hold — patch with an Oak Plank!" % count)
	cam.shake(0.35)


func _on_leak_repaired() -> void:
	pass


func _on_ship_fish_caught() -> void:
	_had_ship_fish = true
	hero.heal(0.35, "fresh reef-fish")


func _on_crows_nest_reached() -> void:
	for isl in islands:
		isl.discovered = true
	nui.mark_chart_dirty()
	hud.say("Crow's Nest lookout! All islands charted on your map [Y]!")


func _on_pirate_defeated(_pos: Vector3) -> void:
	gold += 10
	ship.planks += 1
	_grant_chart_piece("The Red Harpy", "Defeated The Red Harpy!")


func _on_whale_cache_claimed(g: int, p: int) -> void:
	gold += g
	ship.planks += p
	hud.say("Followed the Silver Whale to a Sea-Cache! +%d Gold, +%d Planks!" % [g, p])


func _on_race_started() -> void:
	hud.say("BRASS BUOY REGATTA STARTED! Round all 5 buoys in time!")


func _on_race_finished(g: int, p: int) -> void:
	gold += g
	ship.planks += p
	hud.say("WON THE BUOY REGATTA! +%d Gold, +%d Planks!" % [g, p])


func _on_serpent_phase_broken(phase_num: int) -> void:
	Yard.gain(0.06, "broke Virel phase %d" % phase_num)
	cam.shake(0.45)
	if phase_num == 1:
		hud.say("PHASE 2! Virel summons Abyssal Tentacles!")
	elif phase_num == 2:
		hud.say("PHASE 3! Storm Fury — watch for Virel's double charge!")


func _on_serpent_defeated() -> void:
	gold += 15
	hud.say("VIREL VANQUISHED! Land on %s & dig up the Red X!" % atoll_isle.name)
	hud.goal("Land on %s, dig up the Coffer & carry it aboard!" % atoll_isle.name)


func _on_hero_died(why: String) -> void:
	carrying_coffer = false
	if ship.at_helm:
		ship.at_helm = false
	hud.lives(maxi(0, hero.s.lives - hero.deaths))
	hud.say("Lost at sea: %s!" % why)


func _on_hero_returned() -> void:
	# Respawn safely on deck of your moored ship (or Trader's Quay)
	var respawn: Vector3 = ship.world_station(Vector3(0.0, ship.DECK_Y + 0.2, 0.5))
	hero.checkpoint = respawn
	hero.put(respawn, ship.heading)
	if atoll_isle.quest.dug_up and not coffer_secured:
		var cof: RigidBody3D = atoll_isle.quest.coffer
		if is_instance_valid(cof):
			cof.freeze = false
			cof.collision_layer = 8
			cof.global_position = atoll_isle.quest.dig_pos + Vector3(0.0, 0.65, 0.0)


func _sync_nautical_ui(hint: String, d: float) -> void:
	var st: Dictionary = nui.state
	st.heading = ship.heading
	st.wind_angle = ocean.wind_angle
	st.sail_eff = ship.sail_efficiency
	st.in_irons = ship.in_irons
	st.anchored = ship.anchored
	st.at_helm = ship.at_helm
	st.aboard = ship.is_point_aboard(hero.global_position)
	st.speed = ship.speed
	st.leaks = ship.active_leak_count()
	st.planks = ship.planks
	st.gold = gold
	st.pieces = chart_pieces
	st.port_ready = ship.port_loaded
	st.stbd_ready = ship.stbd_loaded
	st.low_tide = ocean.is_low_tide
	st.storm = ocean.storm_mix
	st.in_fog = ocean.in_fog
	st.race_timer = enc.race.timer if enc.race.active else 0.0
	st.ship_pos = ship.position
	st.pirate_pos = enc.pirate.pos
	st.pirate_done = enc.pirate.claimed
	st.hint = hint
	st.rumour = current_rumour
	nui.update_ui(d)


# ==============================================================================================
# TEACHER WANTS() — Honest, Smooth, Non-Oscillating Goal Planning!
# ==============================================================================================
func wants() -> Array:
	if Yard.ended or not is_instance_valid(hero):
		return []
	if hud.waiting():
		return [hud.want()]

	var hp := hero.global_position

	# 1. Active Hull Leak repair (consistent what="repair_leak" so teacher gets instant reward across steps!)
	if ship.active_leak_count() > 0 and (ship.planks > 0 or ship.carrying_plank) and (ship.is_point_aboard(hp) or ship.at_helm):
		if ship.at_helm:
			return [{"what": "repair_leak", "verb": "use", "at": hp, "press": "x", "far": func(): return 20.0}]
		var leak_w: Vector3 = ship.first_active_leak_world()
		if not ship.carrying_plank and ship.planks > 0:
			var rack_w: Vector3 = ship.world_station(ship.POS_PLANK_RACK)
			return [{"what": "repair_leak", "verb": "take", "at": rack_w, "radius": 1.6, "press": "x" if hp.distance_to(rack_w) < 2.2 else "", "far": func(): return hp.distance_to(rack_w) + 8.0}]
		return [{"what": "repair_leak", "verb": "use", "at": leak_w, "radius": 1.8, "press": "x" if hp.distance_to(leak_w) < 2.6 else "", "far": func(): return hp.distance_to(leak_w)}]

	# 2. Final Sovereign's Coffer Delivery (consistent what="deliver_coffer" across pickup -> carry -> board -> secure!)
	if atoll_isle.quest.dug_up and not coffer_secured:
		var cof: RigidBody3D = atoll_isle.quest.coffer
		if not carrying_coffer:
			return [{"what": "deliver_coffer", "verb": "take", "at": cof, "radius": 1.8, "press": "x" if hp.distance_to(cof.global_position) < 3.2 else "", "far": func(): return hp.distance_to(cof.global_position) + 85.0}]
		if ship.is_point_aboard(hp):
			var ped_w: Vector3 = ship.world_station(ship.POS_PEDESTAL)
			return [{"what": "deliver_coffer", "verb": "use", "at": ped_w, "radius": 1.8, "press": "x" if hp.distance_to(ped_w) < 3.0 else "", "far": func(): return hp.distance_to(ped_w)}]
		var board_w: Vector3 = ship.world_station(Vector3(0.0, ship.DECK_Y, 0.5))
		var d_sh := Vector2(hp.x - ship.position.x, hp.z - ship.position.z).length()
		return [{"what": "deliver_coffer", "verb": "go", "at": board_w, "radius": 2.4, "press": "x" if d_sh < 11.0 else "", "far": func(): return d_sh + 10.0}]

	# 3. Pick a sticky high-level objective so we never bounce between targets!
	_refresh_sticky_goal()
	var gname := "goal_" + sticky_goal

	# A. Visit Trader's Quay to buy Silk Sails / Iron Ram when affordable!
	if sticky_goal == "trader_upgrade":
		return _want_island_step(gname, trader_isle, func():
			for st in trader_isle.quest.stalls:
				if not st.bought and st.id in ["sails", "ram", "hearts"] and gold >= st.cost:
					var sp: Vector3 = st.world_pos
					return [{"what": gname, "verb": "use", "at": sp, "radius": 1.8, "press": "x" if hp.distance_to(sp) < 2.4 else "", "far": func(): return hp.distance_to(sp)}]
			return []
		)

	# B. Battle The Red Harpy Pirate Sloop (Chart Piece #1)!
	if sticky_goal == "pirate":
		return _want_sea_battle(gname, enc.pirate.pos, enc.pirate.lame, func(): return enc.pirate.hp)

	# C. Battle Virel the Three-Phase Sea Serpent!
	if sticky_goal == "serpent":
		if not enc.serpent.awake:
			return _want_sail_to(gname, atoll_isle.moor_pos)
		return _want_sea_battle(gname, enc.serpent.pos, false, func(): return enc.serpent.hp)

	# D. Final Sovereign's Atoll (defeat sentinel & dig Red X!)
	if sticky_goal == "atoll":
		return _want_island_step(gname, atoll_isle, func():
			var q: Dictionary = atoll_isle.quest
			if is_instance_valid(q.sentinel) and q.sentinel.mode != "dead":
				return [q.sentinel.want()]
			var dp: Vector3 = q.dig_pos
			return [{"what": gname, "verb": "use", "at": dp, "radius": 2.0, "press": "x" if hp.distance_to(dp) < 3.0 else "", "far": func(): return hp.distance_to(dp) + float(3 - q.digs) * 4.5}]
		)

	# E. Quest Island (grotto / tower / village / jungle / smugglers / wreck)
	for isl in islands:
		if sticky_goal == "isl_%d" % isl.idx:
			return _want_quest_island(gname, isl)

	return []


func _refresh_sticky_goal() -> void:
	# Keep current sticky goal if still valid!
	if sticky_goal == "trader_upgrade":
		if not bought_upgrade and gold >= 12:
			return
		sticky_goal = ""
	elif sticky_goal == "pirate":
		if not enc.pirate.claimed:
			return
		sticky_goal = ""
	elif sticky_goal == "serpent":
		if chart_pieces >= 4 and not enc.serpent.dead:
			return
		sticky_goal = ""
	elif sticky_goal == "atoll":
		if chart_pieces >= 4 and not coffer_secured:
			return
		sticky_goal = ""
	elif sticky_goal.begins_with("isl_"):
		for isl in islands:
			if sticky_goal == "isl_%d" % isl.idx and not isl.completed:
				return
		sticky_goal = ""

	# Pick next goal cleanly!
	if chart_pieces >= 4:
		if not enc.serpent.dead:
			sticky_goal = "serpent"
		else:
			sticky_goal = "atoll"
		return

	# After 2 chart pieces, if we have >= 12 gold and haven't upgraded our ship yet, sail back to Trader's Quay!
	if chart_pieces >= 2 and not bought_upgrade and gold >= 12:
		sticky_goal = "trader_upgrade"
		return

	# Choose nearest uncompleted chart piece island (or Pirate Sloop once at least 1 island piece is done!)
	var best_id := ""
	var best_d := 1e9
	for isl in islands:
		if isl.has_piece and not isl.completed:
			var d := ship.position.distance_to(isl.pos)
			if d < best_d:
				best_d = d
				best_id = "isl_%d" % isl.idx
	if not enc.pirate.claimed:
		var pd := ship.position.distance_to(enc.pirate.pos)
		if best_id == "" or (chart_pieces >= 1 and pd < best_d * 1.15):
			best_id = "pirate"
	sticky_goal = best_id


func _want_board_and_helm(gname: String, sail_rem: float) -> Array:
	var hp := hero.global_position
	if not ship.is_point_aboard(hp):
		var bp: Vector3 = ship.world_station(Vector3(0.0, ship.DECK_Y, 0.5))
		var d_hull := Vector2(hp.x - ship.position.x, hp.z - ship.position.z).length()
		return [{"what": gname, "verb": "go", "at": bp, "radius": 2.2, "press": "x" if d_hull < 9.0 else "", "far": func(): return hp.distance_to(bp) + sail_rem + 95.0}]
	if not ship.at_helm:
		var hw: Vector3 = ship.world_station(ship.POS_HELM)
		return [{"what": gname, "verb": "use", "at": hw, "radius": 1.6, "press": "x" if hp.distance_to(hw) < 2.3 else "", "far": func(): return hp.distance_to(hw) + sail_rem + 80.0}]
	if ship.anchored:
		return [{"what": gname, "verb": "use", "at": hp, "press": "a", "far": func(): return sail_rem + 65.0}]
	return []


func _want_sail_to(gname: String, target_pos: Vector3) -> Array:
	var rem := Vector2(ship.position.x - target_pos.x, ship.position.z - target_pos.z).length() + 70.0
	var pre := _want_board_and_helm(gname, rem)
	if pre:
		return pre
	return [{"what": gname, "verb": "ride", "at": Vector3(target_pos.x, 2.95, target_pos.z), "radius": 11.0, "far": func(): return Vector2(ship.position.x - target_pos.x, ship.position.z - target_pos.z).length() + 70.0}]


func _want_sea_battle(gname: String, foe_pos: Vector3, is_lame: bool, hp_fn: Callable) -> Array:
	var base_rem := Vector2(ship.position.x - foe_pos.x, ship.position.z - foe_pos.z).length() if is_lame else (maxf(0.0, Vector2(ship.position.x - foe_pos.x, ship.position.z - foe_pos.z).length() - 18.0) + float(hp_fn.call()) * 14.0)
	var pre := _want_board_and_helm(gname, base_rem)
	if pre:
		return pre
	if is_lame:
		return [{"what": gname, "verb": "ride", "at": Vector3(foe_pos.x, 2.95, foe_pos.z), "radius": 12.0, "far": func(): return Vector2(ship.position.x - foe_pos.x, ship.position.z - foe_pos.z).length()}]
	var to := Vector3(foe_pos.x - ship.position.x, 0.0, foe_pos.z - ship.position.z)
	var dist := to.length()
	var side_pt := foe_pos
	if dist > 6.0:
		var perp := Vector3(-to.z, 0.0, to.x).normalized()
		side_pt = foe_pos + perp * 16.0
	var fire_press := "b" if (dist < 64.0 and (ship.port_loaded or ship.stbd_loaded)) else ""
	return [{
		"what": gname,
		"verb": "fight",
		"at": Vector3(side_pt.x, 2.95, side_pt.z),
		"radius": 8.0,
		"press": fire_press,
		"far": func(): return maxf(0.0, Vector2(ship.position.x - foe_pos.x, ship.position.z - foe_pos.z).length() - 18.0) + float(hp_fn.call()) * 14.0,
	}]


func _want_island_step(gname: String, isl: Dictionary, on_foot_fn: Callable) -> Array:
	var hp := hero.global_position
	var on_isle: bool = Vector2(hp.x - isl.pos.x, hp.z - isl.pos.z).length() < isl.radius + 11.0 and not ship.is_point_aboard(hp) and not ship.at_helm
	var moor_d := Vector2(ship.position.x - isl.moor_pos.x, ship.position.z - isl.moor_pos.z).length()
	if not on_isle and moor_d > 15.0:
		return _want_sail_to(gname, isl.moor_pos)
	if ship.at_helm:
		if not ship.anchored and ship.speed > 4.0:
			return [{"what": gname, "verb": "use", "at": isl.moor_pos, "press": "a", "far": func(): return 66.0}]
		return [{"what": gname, "verb": "use", "at": isl.dock_pos, "press": "x", "far": func(): return 58.0}]
	return on_foot_fn.call()


func _want_quest_island(gname: String, isl: Dictionary) -> Array:
	var hp := hero.global_position
	var q: Dictionary = isl.quest
	return _want_island_step(gname, isl, func():
		match isl.kind:
			"grotto":
				if not q.tide_open:
					var mp: Vector3 = q.mouth_pos
					return [{"what": gname, "verb": "go", "at": mp, "radius": 2.4, "far": func(): return hp.distance_to(mp) + maxf(0.0, ocean.tide_level + 0.15) * 18.0}]
				var rp: Vector3 = isl.reward_pos
				return [{"what": gname, "verb": "take", "at": rp, "radius": 2.0, "press": "x" if hp.distance_to(rp) < 2.8 else "", "far": func(): return hp.distance_to(rp)}]
			"tower":
				if q.stage == 0:
					var op: Vector3 = q.oil_pos
					return [{"what": gname, "verb": "take", "at": op, "radius": 1.8, "press": "x" if hp.distance_to(op) < 2.6 else "", "far": func(): return hp.distance_to(op) + 28.0}]
				if q.stage == 1:
					var gp: Vector3 = q.gear_pos
					return [{"what": gname, "verb": "use", "at": gp, "radius": 2.0, "press": "x" if hp.distance_to(gp) < 2.8 else "", "far": func(): return hp.distance_to(gp) + 18.0}]
				if q.stage == 2:
					var gp: Vector3 = q.gear_pos
					return [{"what": gname, "verb": "use", "at": gp, "radius": 2.0, "press": "x" if hp.distance_to(gp) < 2.8 else "", "far": func(): return hp.distance_to(gp) + 9.0}]
				var rp: Vector3 = isl.reward_pos
				return [{"what": gname, "verb": "take", "at": rp, "radius": 2.0, "press": "x" if hp.distance_to(rp) < 2.8 else "", "far": func(): return hp.distance_to(rp)}]
			"village":
				if not q.has_raw_fish and not q.has_roast_fish and q.cook_state == "empty":
					var fp: Vector3 = q.fish_pos
					if q.fishing_state == "idle":
						return [{"what": gname, "verb": "use", "at": fp, "radius": 2.0, "press": "x" if hp.distance_to(fp) < 2.8 else "", "far": func(): return hp.distance_to(fp) + 32.0}]
					if q.fishing_state == "cast":
						return [{"what": gname, "verb": "use", "at": fp, "radius": 2.2, "far": func(): return 25.0 + maxf(0.0, q.fishing_t) * 2.0}]
					return [{"what": gname, "verb": "use", "at": fp, "radius": 2.2, "press": "x", "far": func(): return 21.0}]
				if q.has_raw_fish:
					var hp_hearth: Vector3 = q.hearth_pos
					return [{"what": gname, "verb": "use", "at": hp_hearth, "radius": 2.0, "press": "x" if hp.distance_to(hp_hearth) < 2.8 else "", "far": func(): return hp.distance_to(hp_hearth) + 16.0}]
				if q.cook_state == "cooking":
					var hp_hearth: Vector3 = q.hearth_pos
					return [{"what": gname, "verb": "use", "at": hp_hearth, "radius": 2.2, "far": func(): return 10.0 + maxf(0.0, 2.6 - q.cook_t) * 2.5}]
				if q.cook_state == "ready":
					var hp_hearth: Vector3 = q.hearth_pos
					return [{"what": gname, "verb": "take", "at": hp_hearth, "radius": 2.0, "press": "x" if hp.distance_to(hp_hearth) < 2.8 else "", "far": func(): return hp.distance_to(hp_hearth) + 6.0}]
				var ep: Vector3 = q.elder_pos
				return [{"what": gname, "verb": "use", "at": ep, "radius": 2.0, "press": "x" if hp.distance_to(ep) < 3.0 else "", "far": func(): return hp.distance_to(ep)}]
			"jungle":
				if not q.beast_dead and is_instance_valid(q.beast):
					return [q.beast.want()]
				var rp: Vector3 = isl.reward_pos
				return [{"what": gname, "verb": "take", "at": rp, "radius": 2.0, "press": "x" if hp.distance_to(rp) < 2.8 else "", "far": func(): return hp.distance_to(rp)}]
			"smugglers":
				var rp: Vector3 = isl.reward_pos
				return [{"what": gname, "verb": "take", "at": rp, "radius": 2.0, "press": "x" if hp.distance_to(rp) < 3.0 else "", "far": func(): return hp.distance_to(rp)}]
			"wreck":
				if hero.breath < 0.28:
					var surf := Vector3(hp.x, 0.3, hp.z)
					return [{"what": "surface_air", "verb": "go", "at": surf, "radius": 1.0, "press": "a", "far": func(): return maxf(0.0, -hp.y)}]
				var rp: Vector3 = isl.reward_pos
				var d_w := hp.distance_to(rp)
				var dive_press := "x" if d_w < 3.5 else ("zl" if hero.mode == "swim" and hp.y > rp.y + 0.8 and Vector2(hp.x - rp.x, hp.z - rp.z).length() < 6.0 else "")
				return [{"what": gname, "verb": "take", "at": rp, "radius": 2.2, "press": dive_press, "far": func(): return d_w}]
		return []
	)
