extends "res://yard/game.gd"
## FROST SLED: Three-leg winter expedition to deliver medicine to a cut-off alpine village.
## Leg 1: Dog Sled (Frozen Lake thin ice vs Timber Woods wolves) | Leg 2: Dual Ice Axes Glacier Climb, Blue Caves & White Bear | Leg 3: Stormy Valley Glider.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const World := preload("res://play/frost_sled/world.gd")
const Sled := preload("res://play/frost_sled/sled.gd")
const Glider := preload("res://play/frost_sled/glider.gd")
const Hazards := preload("res://play/frost_sled/hazards.gd")

# Expedition stages (strict forward progression + 9 gains summing to 1.00)
# 0: read_map -> 1: fuel_stove -> 2: warm_medicine -> 3: load_sled -> 4: sled_leg1 -> 5: get_axes
# -> 6: glacier_climb -> 7: cave_key_and_gate -> 8: white_bear -> 9: summit_brazier -> 10: launch_glider -> 11: glider_flight -> 12: deliver_medicine -> 13: won
var stage := 0
var paid := {}

var w := {}  # world dictionary from World.build_world
var hero: Node3D
var cam: Camera3D
var hud: CanvasLayer
var sled: CharacterBody3D
var glider: CharacterBody3D

# Survival, Weather & Loadout
var warmth := 1.0
var warming_goal := false
var cold_tick := 0.0
var weather_shifted := false
var route_choice := "lake"   # "lake" or "woods"
var load_kind := "light"     # "light" or "warm"
var reached_route_mid := false
var stove_lit := false
var med_heating := false
var med_heat_t := 0.0
var med_warm := false
var has_axes := false
var has_harness := false
var did_narrow_way := false
var did_find_hidden := false
var cave_entered := false
var bear_defeated := false
var glider_ring_idx := 0
var lives_left := 4
var mode_now := "foot"       # "foot", "sled", "glider"
var checkpoint_mode := "foot"
var checkpoint_pos := Vector3.ZERO
var checkpoint_yaw := 0.0
var clock := 0.0
var water_cool := 0.0

# Interactive nodes
var map_node: Node3D
var stove_node: Node3D
var stove_flame_node: Node3D
var sled_rack_node: Node3D
var axe_rack_node: Node3D
var harness_node: Node3D
var glider_pad_node: Node3D
var doctor_node: Node3D
var hut2_fire: Node3D
var hut3_fire: Node3D
var wolves_chasing := false


func about() -> Dictionary:
	return {
		"title": "Frost Sled",
		"manual": "Bring warmed medicine across three winter legs to the cut-off village. Read the map in Base Camp Hut to check the weather and choose the Frozen Lake or Timber Woods route and your sled load. Light the hut stove with firewood to warm the medicine, load it onto the dog sled, and mush across thin lake ice or wolf-prowled snow trails to Glacier Base Hut. Equip dual ice axes to climb the glacier wall past avalanches, delve into the blue ice caves for the Glacier Key, defeat the White Bear, light the summit beacon, and soar by hang glider through storm crosswinds and thermal updrafts to the village doctor. Stay warm near fires or the cold will kill you.",
		"buttons": {
			"a": "jump / wall kick (foot); hop sled (sled); flare & catch thermal (glider); confirm",
			"b": "ice-axe strike / throw (foot); fire wolf-warding flare (sled); cancel",
			"x": "use, read map, pick up / put down, light fire, mount or dismount",
			"zl": "block / parry (foot); snow brake claw (sled); landing airbrake (glider)",
			"zr": "heavy ice-axe strike (foot)",
			"r": "sprint / tap roll (foot); mush dog surge (sled); aero dive-tuck (glider)",
			"l": "lock on to wolf or White Bear",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 7,
	}


func build(r: RandomNumberGenerator) -> void:
	stage = 0
	paid = {}
	warmth = 1.0
	warming_goal = false
	weather_shifted = false
	reached_route_mid = false
	stove_lit = false
	med_heating = false
	med_heat_t = 0.0
	med_warm = false
	has_axes = false
	has_harness = false
	did_narrow_way = false
	did_find_hidden = false
	cave_entered = false
	bear_defeated = false
	glider_ring_idx = 0
	mode_now = "foot"
	lives_left = 5 if Yard.hard < 0.35 else 3
	clock = 0.0

	w = World.build_world(self, r)
	route_choice = w.weather.best
	load_kind = "light" if route_choice == "lake" else "warm"

	# Player on foot (Hero: dual ice axes enabled once collected at Hut 2!)
	var hero_model: String = "people/ranger_man" if r.randf() < 0.5 else "people/ranger_woman"
	hero = Hero.new("adventurer", {
		"model": hero_model,
		"run": 5.8,
		"sprint": 8.0,
		"jump": 1.65,
		"climb": 0.0,       # unlocked to 3.4 once Dual Ice Axes are taken at Hut 2!
		"glide": 0.0,       # gliding is exclusively the Leg 3 Hang Glider!
		"ledge": true,
		"wall_jump": true,
		"wall_slide": 2.4,
		"carry": true,
		"weapon": "sword",
		"power": 0.34,
		"reach": 2.1,
		"holds": {"right": "survival/axe_small", "left": "rpg_tools_bits/lantern"},
		"block": true,
		"roll": 3.8,
		"stamina": 6.0,
		"fall_safe": 11.0,
		"bottom": -26.0,
		"lives": 0,         # game.gd manages lives across all 3 vehicles/modes!
	})
	hero.position = w.hero_start
	add_child(hero)
	checkpoint_mode = "foot"
	checkpoint_pos = w.hero_start
	checkpoint_yaw = 0.0
	hero.checkpoint = checkpoint_pos
	hero.died.connect(_on_hero_died)

	# Third-person camera following whichever vehicle/body is active
	cam = Cam.new(hero, {"kind": "behind", "distance": 5.2, "height": 0.55, "tilt": -0.22, "fov": 66.0})
	add_child(cam)

	# Dog Sled (Leg 1) parked in Base Camp yard
	sled = Sled.new()
	add_child(sled)
	sled.setup(w.sled_start, w.sled_yaw, w.place, cam, self)
	sled.dismount_requested.connect(_on_sled_dismount_request)

	# Hang Glider (Leg 3) poised on Summit Launch Ramp
	glider = Glider.new()
	add_child(glider)
	glider.setup(w.launch_pos, 0.0, cam, self)
	glider.thermals = w.thermals
	glider.land_center = w.village_center
	glider.land_radius = 23.0
	var wind_dir := Vector3(1.0 if w.canyon_amp < 0.0 else -1.0, 0.0, 0.18).normalized()
	glider.wind_vec = wind_dir * lerpf(2.2, 5.2, Yard.hard)
	glider.landed_safely.connect(_on_glider_landed)
	glider.crashed.connect(_on_glider_crashed)

	# Interactive expedition stations
	_setup_interactables()

	# White Bear boss signals
	if is_instance_valid(w.bear):
		w.bear.phase.connect(func(_b, _n):
			Yard.did("boss phase")
			hud.say("The White Bear is enraged!", "skull"))
		w.bear.died.connect(_on_bear_died)

	# HUD (crisp sleek alpine styles, short punchy goals readable at 320x240)
	var hud_style: String = ["bars", "modern", "hearts", "paper"][r.randi() % 4]
	hud = Hud.new(hud_style, {
		"keys": true,
		"map": true,
		"compass": true,
		"accent": Color("64c8ff"),
	})
	add_child(hud)
	hud.lives(lives_left)
	hud.bar("warmth", warmth)
	hud.goal("Read the Route Map in Hut 1")
	hud.mark(map_node, "Route Map")
	hud.title("FROST SLED", "Deliver medicine across the frozen pass", "Press START or A")


func _setup_interactables() -> void:
	# 1. Hut 1 Route Map on table
	map_node = Hazards.Interactable.new()
	map_node.position = w.hut1.map_pos
	add_child(map_node)
	map_node.setup("route map", "Read Route Map", 2.4, _use_map)
	map_node.set_ring(true, Color(0.45, 0.88, 1.0), 0.75)

	# 2. Hut 1 Wood Stove (accepts firewood log -> lights fire -> warms cold medicine case!)
	stove_node = Hazards.Interactable.new()
	stove_node.position = w.hut1.stove_pos
	add_child(stove_node)
	stove_node.setup("hut wood stove", "Load Firewood / Warm Medicine", 2.3, _use_stove, _take_at_stove)

	# 3. Sled Cargo Rack / Mount point (accepts warmed medicine case, then mounts sled!)
	sled_rack_node = Hazards.Interactable.new()
	sled_rack_node.position = Vector3(0.0, 0.25, 1.0)
	sled.add_child(sled_rack_node)
	sled_rack_node.setup("dog sled", "Load Medicine / Mount Sled", 2.8, _use_sled_rack, _take_at_sled_rack)

	# 4. Hut 2 Warm Woodstove Flame & Dual Ice Axes Rack (100% deterministic CampFire inside stove!)
	hut2_fire = Hazards.CampFire.new()
	hut2_fire.position = w.hut2.stove_flame
	add_child(hut2_fire)
	hut2_fire.setup("glacier hut fire", "flame_only", true)
	w.fires.append(hut2_fire)
	axe_rack_node = Hazards.Interactable.new()
	axe_rack_node.position = w.hut2.axe_pos
	add_child(axe_rack_node)
	axe_rack_node.setup("dual ice axes", "Take Dual Ice Axes", 2.4, _use_axe_rack)

	# 5. Glacier Chest & Summit Brazier callbacks
	if is_instance_valid(w.cave.chest):
		w.cave.chest.happened.connect(func(_by):
			_gain_once("cave_key", 0.05, "found the Glacier Key in the crystal grotto")
			if not did_find_hidden:
				did_find_hidden = true
				Yard.did("find hidden")
			hud.say("Got the Glacier Key! Return to the Frost Gate", "key")
			hud.goal("Unlock the Frost Gate")
			hud.mark(w.cave.gate, "Frost Gate"))
	if is_instance_valid(w.summit_brazier):
		w.summit_brazier.happened.connect(_on_summit_brazier_lit)

	# 6. Summit Hut 3 Hearth, Glider Harness Rack & Glider Launch stand
	hut3_fire = Hazards.CampFire.new()
	hut3_fire.position = w.hut3.stove_flame
	add_child(hut3_fire)
	hut3_fire.setup("summit hut fire", "flame_only", true)
	w.fires.append(hut3_fire)
	harness_node = Hazards.Interactable.new()
	harness_node.position = w.hut3.axe_pos
	add_child(harness_node)
	harness_node.setup("glider harness", "Take Glider Harness", 2.4, _use_harness)
	glider_pad_node = Hazards.Interactable.new()
	glider_pad_node.position = w.launch_pos + Vector3(0, -1.0, 2.2)
	add_child(glider_pad_node)
	glider_pad_node.setup("hang glider", "Launch Hang Glider", 2.8, _use_glider_launch)

	# 7. Cut-Off Village Doctor (finale delivery!)
	doctor_node = Items.person(self, w.doctor_pos, {
		"model": "ultimate_animated_characters/doctor_female_young",
		"title": "Village Doctor",
		"name": "village doctor",
		"turn": PI,
		"says": ["You made it through the storm with the medicine! The village is saved!"],
		"then": _on_medicine_delivered,
	})


# ---- INTERACTION CALLBACKS -----------------------------------------------------------------------------------------
func _use_map(_by) -> bool:
	if stage > 0:
		hud.say("Weather: %s — Route: %s" % [w.weather.name, route_choice.capitalize()], "map")
		return true
	Yard.did("map")
	var lake_first: bool = (w.weather.best == "lake")
	var opt_lake := "Frozen Lake Shortcut (%s)" % ("Thick Ice — Advised" if lake_first else "Thin Ice Risk!")
	var opt_woods := "Timber Woods Trail (%s)" % ("Wolves & Deep Cold" if lake_first else "Sheltered — Advised")
	var opts := [opt_lake, opt_woods] if lake_first else [opt_woods, opt_lake]
	hud.choose("Weather: %s — %s" % [w.weather.name, w.weather.desc], opts, func(i: int):
		if lake_first:
			route_choice = "woods" if i == 1 else "lake"
		else:
			route_choice = "lake" if i == 1 else "woods"
		Yard.did("choose the way")
		_choose_sled_load()
	)
	return true


func _choose_sled_load() -> void:
	var light_first: bool = (route_choice == "lake")
	var opt_light := ["Light & Fast", "Safe on thin ice, nimble", "boot"]
	var opt_warm := ["Warm & Heavy", "Half cold drain, cracks ice faster", "fire"]
	var opts := [opt_light, opt_warm] if light_first else [opt_warm, opt_light]
	hud.choose("Choose Sled Loadout", opts, func(i: int):
		if light_first:
			load_kind = "warm" if i == 1 else "light"
		else:
			load_kind = "light" if i == 1 else "warm"
		sled.set_load_heavy(load_kind == "warm")
		Yard.did("prepare")
		Yard.did("ration")
		_gain_once("map_plan", 0.08, "studied route map and chose sled load")
		if stage < 1:
			stage = 1
		map_node.set_ring(false)
		stove_node.set_ring(true, Color(1.0, 0.58, 0.2), 0.85)
		hud.say("Route: %s | Load: %s" % [route_choice.capitalize(), load_kind.capitalize()], "map")
		hud.goal("Light Hut 1 Stove with Firewood")
		hud.mark(w.firewood_logs[0], "Firewood")
	)


func _take_at_stove(_by, thing: Node) -> bool:
	if not is_instance_valid(thing) or not ("kind" in thing):
		return false
	if thing.kind == "firewood" and not stove_lit:
		_place_in_stove(thing)
		return true
	if thing.kind == "medicine case" and stove_lit and not med_heating and not med_warm:
		_start_heating_medicine(thing)
		return true
	return false


func _use_stove(by) -> bool:
	# Allow quick-use if carrying firewood/medicine, or if standing right by stove with firewood nearby
	var held = by.hands.holds if (by and "hands" in by and by.hands) else null
	if held and _take_at_stove(by, held):
		by.hands.holds = null
		return true
	if not stove_lit:
		hud.say("Carry a firewood log from outside to light the stove", "fire")
		return false
	if med_heating:
		hud.say("Warming medicine... wait a moment", "fire")
		return true
	if not med_warm:
		hud.say("Bring the cold Medicine Case to the stove to warm it", "potion")
		return true
	# Rest & warm up at lit Hut 1 stove
	warmth = 1.0
	hero.heal(1.0, "rested by stove")
	_set_checkpoint("foot", w.hut1.center, 0.0)
	hud.say("Warm and rested by the hut stove", "fire")
	return true


func _place_in_stove(log_item: Node) -> void:
	stove_lit = true
	log_item.remove_from_group("carry")
	log_item.freeze = true
	log_item.collision_layer = 0
	log_item.global_position = w.hut1.stove_flame + Vector3(0, -0.35, 0)
	log_item.set_highlight(false)
	for l in w.firewood_logs:
		if is_instance_valid(l):
			l.set_highlight(false)
	# Deterministic stove flame (zero CPUParticles3D -> 100% lockstep between drawn and twin!)
	var sf := Hazards.CampFire.new()
	sf.position = w.hut1.stove_flame
	add_child(sf)
	sf.setup("stove flame", "flame_only", true)
	stove_flame_node = sf
	w.fires.append(stove_node)
	Yard.did("light")
	Yard.did("put down")
	Yard.did("come back with it")
	warmth = 1.0
	_set_checkpoint("foot", w.hut1.center, 0.0)
	if stage < 2:
		stage = 2
	w.med_case.set_highlight(true, Color(0.35, 1.0, 0.6))
	hud.say("Stove lit! Now warm the Medicine Case on the stove", "fire")
	hud.goal("Warm the Medicine on the Stove")
	hud.mark(w.med_case, "Medicine Case")


func _start_heating_medicine(med: Node) -> void:
	med_heating = true
	med_heat_t = 2.6
	med.remove_from_group("carry")
	med.freeze = true
	med.collision_layer = 0
	med.global_position = w.hut1.stove_flame + Vector3(0, 0.45, 0)
	med.set_highlight(false)
	Marks.burst(self, med.global_position, "smoke", 1.2, Color(1.0, 0.9, 0.75))
	hud.say("Warming medicine vials on the stove...", "fire")
	hud.goal("Wait for the Medicine Case to warm up")
	hud.mark(stove_node, "Warming...")


func _finish_heating_medicine() -> void:
	med_heating = false
	med_warm = true
	w.med_case.state = "warm"
	w.med_case.what = "warmed medicine"
	w.med_case.collision_layer = 8
	w.med_case.collision_mask = 1 | 2 | 4 | 8
	w.med_case.freeze = false
	w.med_case.sleeping = false
	w.med_case.linear_velocity = Vector3.ZERO
	w.med_case.angular_velocity = Vector3.ZERO
	w.med_case.add_to_group("carry")
	w.med_case.global_position = w.hut1.center + Vector3(0.4, 0.35, 0.4)
	w.med_case.set_highlight(true, Color(0.4, 1.0, 0.55))
	stove_node.set_ring(false)
	sled_rack_node.set_ring(true, Color(1.0, 0.85, 0.3), 1.2)
	Marks.burst(self, w.med_case.global_position, "stars", 1.6, Color(1.0, 0.9, 0.45))
	Yard.did("cook")
	_gain_once("warm_meds", 0.08, "lit hut stove and warmed the medicine")
	stage = 3
	hud.say("Medicine warmed! Carry it outside to the Dog Sled", "potion")
	hud.goal("Load Warmed Medicine onto Sled")
	hud.mark(w.med_case, "Warmed Medicine")


func _take_at_sled_rack(by, thing: Node) -> bool:
	if not is_instance_valid(thing) or not ("kind" in thing):
		return false
	if thing.kind == "medicine case" and med_warm and not sled.med_loaded:
		thing.remove_from_group("carry")
		thing.freeze = true
		thing.collision_layer = 0
		thing.visible = false
		thing.global_position = sled.global_position + Vector3(0, 0.9, 0)
		sled.set_medicine_loaded(true)
		sled_rack_node.set_ring(false)
		Yard.did("put down")
		Yard.did("come back with it")
		_gain_once("load_sled", 0.08, "loaded warmed medicine onto the dog sled")
		stage = 4
		_mount_sled()
		return true
	return false


func _use_sled_rack(by) -> bool:
	var held = by.hands.holds if (by and "hands" in by and by.hands) else null
	if held and _take_at_sled_rack(by, held):
		by.hands.holds = null
		return true
	if stage < 3:
		hud.say("Read the map and warm the medicine inside Hut 1 first!", "map")
		return false
	if not sled.med_loaded:
		hud.say("Carry the warmed Medicine Case out to the sled first!", "potion")
		return false
	if stage == 4:
		_mount_sled()
		return true
	hud.say("The huskies rest safely at Glacier Base Hut", "flag")
	return true


func _mount_sled() -> void:
	mode_now = "sled"
	hero.stop(true)
	hero.visible = false
	hero.collision_layer = 0
	hero.collision_mask = 0
	sled.mount()
	sled_rack_node.remove_from_group("use")
	sled_rack_node.remove_from_group("usable")
	cam.hero = sled
	cam.s.distance = 6.6
	cam.s.height = 1.25
	cam.s.tilt = -0.22
	cam.snap()
	_set_checkpoint("sled", sled.global_position, sled.heading)
	hud.say("Mush! Drive the sled across the %s!" % ("Frozen Lake" if route_choice == "lake" else "Timber Woods"), "flag")
	hud.goal("Sled via %s to Glacier Base" % ("Frozen Lake" if route_choice == "lake" else "Timber Woods"))
	hud.mark(w.lake_mid if route_choice == "lake" else w.woods_mid, "Frozen Lake" if route_choice == "lake" else "Timber Woods")


func _on_sled_dismount_request() -> void:
	if mode_now != "sled":
		return
	# Allow dismounting near Glacier Base Hut (or anywhere if player wants to warm up at a fire!)
	var at_hut2: bool = sled.global_position.distance_to(w.hut2_yard) < 18.0
	_dismount_sled(at_hut2)


func _dismount_sled(arrived_hut2: bool) -> void:
	var out_pos: Vector3 = sled.dismount()
	sled_rack_node.add_to_group("use")
	sled_rack_node.add_to_group("usable")
	mode_now = "foot"
	hero.visible = true
	hero.collision_layer = 2
	hero.collision_mask = 13
	hero.stop(false)
	hero.put(out_pos, sled.heading)
	Yard.me = hero
	Yard.tall = hero.s.tall
	cam.hero = hero
	cam.s.distance = 5.2
	cam.s.height = 0.55
	cam.s.tilt = -0.22
	cam.snap()
	if arrived_hut2 and stage == 4:
		_complete_leg1()


func _complete_leg1() -> void:
	_gain_once("leg1_done", 0.16, "crossed the frozen pass by dog sled")
	stage = 5
	warmth = 1.0
	hero.heal(1.0, "reached Glacier Base Hut")
	_set_checkpoint("foot", w.hut2_yard, 0.0)
	Yard.did("checkpoint")
	axe_rack_node.set_ring(true, Color(0.55, 0.9, 1.0), 0.85)
	hud.say("Reached Glacier Base! Take the Dual Ice Axes inside Hut 2", "flag")
	hud.goal("Take Dual Ice Axes in Hut 2")
	hud.mark(axe_rack_node, "Dual Ice Axes")


func _use_axe_rack(_by) -> bool:
	if has_axes:
		warmth = 1.0
		hero.heal(0.5)
		hud.say("Warmed by Hut 2's hearth", "fire")
		return true
	has_axes = true
	hero.s.climb = 3.5
	hero.wear("sword", "rpg_tools_bits/pickaxe")
	hero.s.holds = {"right": "rpg_tools_bits/pickaxe", "left": "rpg_tools_bits/pickaxe"}
	hero.look.dress()
	axe_rack_node.set_ring(false)
	warmth = 1.0
	_set_checkpoint("foot", w.hut2.door_out, 0.0)
	Yard.did("prepare")
	Yard.did("tool on obstacle")
	stage = 6
	hud.say("Dual Ice Axes equipped! Climb the blue Glacier Wall", "axe")
	hud.goal("Climb the Glacier Wall")
	hud.mark(w.glacier.top_entry, "Blue Ice Caves")
	return true


func _on_bear_died(_b) -> void:
	bear_defeated = true
	w.place.unlock("bear_pass")
	Yard.did("down a foe")
	_gain_once("white_bear", 0.16, "defeated the White Bear guarding the glacier pass")
	if stage < 9:
		stage = 9
	_set_checkpoint("foot", w.arena_center, 0.0)
	harness_node.set_ring(true, Color(1.0, 0.78, 0.3), 0.85)
	hud.say("The White Bear falls! Take the Glider Harness in Summit Hut 3", "star")
	hud.goal("Take Glider Harness in Hut 3")
	hud.mark(harness_node, "Glider Harness")


func _use_harness(_by) -> bool:
	if has_harness:
		warmth = 1.0
		hero.heal(0.5)
		hud.say("Warmed by Summit Hut's hearth", "fire")
		return true
	has_harness = true
	harness_node.set_ring(false)
	warmth = 1.0
	hero.heal(1.0, "rested at Summit Glider Hut")
	_set_checkpoint("foot", w.hut3_yard, 0.0)
	Yard.did("prepare")
	Yard.did("checkpoint")
	if is_instance_valid(w.summit_brazier) and w.summit_brazier.lit:
		if stage < 10:
			stage = 10
		glider_pad_node.set_ring(true, Color(1.0, 0.72, 0.25), 1.3)
		hud.say("Glider Harness ready! Launch the Hang Glider", "fire")
		hud.goal("Launch the Hang Glider")
		hud.mark(glider_pad_node, "Hang Glider")
	else:
		hud.say("Glider Harness strapped on! Light the Summit Signal Brazier", "fire")
		hud.goal("Light the Summit Brazier")
		hud.mark(w.summit_brazier, "Summit Brazier")
	return true


func _on_summit_brazier_lit(_by) -> void:
	warmth = 1.0
	hero.heal(1.0, "warmed at Summit Brazier")
	_set_checkpoint("foot", w.hut3_yard, 0.0)
	Yard.did("light")
	Yard.did("checkpoint")
	if has_harness:
		if stage < 10:
			stage = 10
		glider_pad_node.set_ring(true, Color(1.0, 0.72, 0.25), 1.3)
		hud.say("Summit beacon lit! Launch the Hang Glider into the Stormy Valley", "fire")
		hud.goal("Launch the Hang Glider")
		hud.mark(glider_pad_node, "Hang Glider")
	else:
		hud.say("Summit beacon lit! Grab the Glider Harness in Summit Hut 3", "fire")
		hud.goal("Take Glider Harness in Hut 3")
		hud.mark(harness_node, "Glider Harness")


func _use_glider_launch(_by) -> bool:
	if stage < 9:
		hud.say("Clear the glacier pass first!", "flag")
		return false
	if not has_harness:
		hud.say("Take the Glider Harness inside Summit Hut 3 first!", "flag")
		return false
	if stage < 10:
		_on_summit_brazier_lit(_by)
	_gain_once("summit_launch", 0.08, "lit summit beacon and launched the hang glider")
	stage = 11
	glider_ring_idx = 0
	glider_pad_node.set_ring(false)
	_launch_glider()
	return true


func _launch_glider() -> void:
	mode_now = "glider"
	warmth = 1.0
	hero.stop(true)
	hero.visible = false
	hero.collision_layer = 0
	hero.collision_mask = 0
	glider.launch(w.launch_pos + Vector3(0, 1.5, -1.5), 0.0)
	cam.hero = glider
	cam.s.distance = 5.8
	cam.s.height = 1.45
	cam.s.tilt = -0.22
	cam.snap()
	hud.say("Ride the glowing Thermal Updrafts down to the Village Bonfires!", "flag")
	hud.goal("Glide to the Cut-Off Village")
	hud.mark(w.flight_rings[0], "Thermal Updraft")


func _on_glider_landed(land_pos: Vector3) -> void:
	mode_now = "foot"
	hero.visible = true
	hero.collision_layer = 2
	hero.collision_mask = 13
	hero.stop(false)
	hero.put(land_pos + Vector3(0, 0.25, 0), glider.heading)
	Yard.me = hero
	Yard.tall = hero.s.tall
	cam.hero = hero
	cam.s.distance = 5.2
	cam.s.height = 0.55
	cam.s.tilt = -0.22
	cam.snap()
	warmth = 1.0
	_set_checkpoint("foot", land_pos + Vector3(0, 0.25, 0), glider.heading)
	stage = 12
	hud.say("Safe touchdown in the Cut-Off Village! Find the Village Doctor", "heart")
	hud.goal("Deliver Medicine to Doctor")
	hud.mark(doctor_node, "Village Doctor")


func _on_glider_crashed(why: String) -> void:
	player_died(why)


func _on_medicine_delivered(_by) -> void:
	if stage >= 13:
		return
	stage = 13
	Yard.did("talk")
	Yard.did("in time")
	_gain_once("delivered", 0.14, "soared down the stormy valley and delivered medicine to the village")
	Marks.burst(self, w.doctor_pos + Vector3(0, 1.6, 0), "stars", 2.8, Color(1.0, 0.92, 0.4))
	hud.goal("Medicine Delivered!")
	hud.mark(null)
	hud.finish(true, "VILLAGE SAVED!", "Medicine delivered across snow, glacier, and storm", func(): Yard.over(true, "delivered the medicine"))


# ---- PHYSICS LOOP: COLD, WEATHER, PROGRESSION TRIGGERS -------------------------------------------------------------
func _physics_process(d: float) -> void:
	if Yard.ended != 0:
		return
	clock += d
	water_cool = maxf(0.0, water_cool - d)

	# Keep medicine case traveling with the player once loaded onto sled (so RigidBody3D stays moved!)
	if sled.med_loaded and is_instance_valid(w.med_case):
		w.med_case.global_position = Yard.me.global_position + Vector3(0, 1.0, 0)
	elif stage in [2, 3] and not med_heating and is_instance_valid(w.med_case) and hero.hands.holds != w.med_case:
		# Safety: if thrown onto roof/out of reach before loading, drop gently back down
		if w.med_case.global_position.y > w.hut1.center.y + 3.0 or w.med_case.global_position.y < w.hut1.center.y - 4.0:
			w.med_case.linear_velocity = Vector3.ZERO
			w.med_case.global_position = w.hut1.center + Vector3(0, 0.4, 0)

	# Hut 1 stove timed heating of Medicine Case
	if med_heating:
		med_heat_t -= d
		warmth = minf(1.0, warmth + d * 0.4)
		if med_heat_t <= 0.0:
			_finish_heating_medicine()

	# Mid-expedition dynamic weather shift!
	if not weather_shifted and stage >= 4 and clock > 25.0:
		weather_shifted = true
		hud.say("Storm gust rising! Keep moving toward shelter", "snowflake-1")
		Yard.did("night falls")

	# Leg 1 progression checks
	if stage == 4 and mode_now == "sled":
		var mid_pt: Vector3 = w.lake_mid if route_choice == "lake" else w.woods_mid
		if not reached_route_mid and sled.global_position.distance_to(mid_pt) < 16.0:
			reached_route_mid = true
			hud.say("Halfway across! Push on to Glacier Base Hut", "flag")
			hud.mark(w.hut2_yard, "Glacier Base Hut")
		# Check wolf chase for play piece
		var near_wolf := Foe.near(self, 14.0)
		if near_wolf and not wolves_chasing:
			wolves_chasing = true
			Yard.did("chased")
		elif not near_wolf and wolves_chasing:
			wolves_chasing = false
			Yard.did("shake off")
		# Auto-dismount arrival at Glacier Base Hut hitching yard!
		if sled.global_position.distance_to(w.hut2_yard) < 9.5:
			_dismount_sled(true)

	# Leg 2a Glacier Wall climbing feedback & narrow ledge / cave arrival
	if stage == 6 and mode_now == "foot":
		if hero.mode == "climb" and Engine.get_physics_frames() % 20 == 0:
			Marks.burst(self, hero.global_position + Vector3(0, 1.2, 0), "splash", 0.55, Color(0.75, 0.94, 1.0))
		if not did_narrow_way and hero.global_position.y > w.glacier.tiers[0].top.y - 0.5 and hero.global_position.z < -2.0:
			did_narrow_way = true
			Yard.did("narrow way")
		if hero.global_position.y >= 20.8 and hero.global_position.z < -15.0:
			_gain_once("glacier_climb", 0.10, "climbed the glacier wall with dual ice axes")
			stage = 7
			cave_entered = true
			_set_checkpoint("foot", w.cave.entry, 0.0)
			hud.say("Blue Ice Caves! Find the Glacier Key in the crystal grotto", "key")
			hud.goal("Find Glacier Key in Blue Caves")
			hud.mark(w.cave.chest, "Glacier Key")

	# Leg 2b Blue Ice Caves -> Frost Gate -> Bear Arena
	if stage == 7 and mode_now == "foot":
		if Items.has("glacier key") and not did_find_hidden:
			did_find_hidden = true
			Yard.did("find hidden")
			hud.mark(w.cave.gate, "Frost Gate")
		if w.place.is_open("frost_gate") and hero.global_position.z < -43.0:
			_gain_once("blue_caves", 0.07, "unlocked the Frost Gate and entered Glacier Pass")
			stage = 8
			_set_checkpoint("foot", w.cave.exit, 0.0)
			hud.say("A Great White Bear guards the pass!", "skull")
			hud.goal("Defeat the White Bear")
			hud.mark(w.bear, "White Bear")

	# Leg 3 Stormy Valley glider thermal beacons
	if stage == 11 and mode_now == "glider":
		if glider_ring_idx < w.flight_rings.size():
			var rp: Vector3 = w.flight_rings[glider_ring_idx]
			if Vector2(glider.global_position.x - rp.x, glider.global_position.z - rp.z).length() < 16.0 or glider.global_position.z < rp.z - 5.0:
				glider_ring_idx += 1
				Marks.burst(self, glider.global_position, "stars", 1.2, Color(0.65, 0.95, 1.0))
				if glider_ring_idx < w.flight_rings.size():
					hud.mark(w.flight_rings[glider_ring_idx], "Thermal Updraft")
				else:
					hud.mark(w.village_center, "Cut-Off Village")

	# Cold & Warmth simulation
	_step_warmth(d)


func _step_warmth(d: float) -> void:
	if not is_instance_valid(Yard.me):
		return
	var p := Yard.me.global_position
	var near_fire := false
	for f in w.fires:
		if is_instance_valid(f):
			var lit_ok := true
			if "lit" in f:
				lit_ok = f.lit
			if lit_ok and f.global_position.distance_to(p) < 5.2:
				near_fire = true
				break
	if near_fire:
		warmth = minf(1.0, warmth + d * 0.36)
		if warmth > 0.78:
			warming_goal = false
	else:
		var base_drain := lerpf(0.006, 0.017, Yard.hard)
		var load_m := 0.58 if load_kind == "warm" else 1.0
		var shift_m := 1.25 if weather_shifted else 1.0
		var alt_m := 1.2 if p.y > 20.0 else 1.0
		# Sheltered inside huts & caves drains slower
		var sheltered := false
		for box: AABB in w.place.insides:
			if box.has_point(p + Vector3(0, 0.8, 0)):
				sheltered = true
				break
		if sheltered:
			base_drain *= 0.32
		warmth = maxf(0.0, warmth - d * base_drain * w.weather.cold * load_m * shift_m * alt_m)
		if warmth < 0.24:
			warming_goal = true
	if is_instance_valid(hud):
		hud.bar("warmth", warmth)

	if warmth <= 0.0:
		cold_tick += d
		if cold_tick >= 0.8:
			cold_tick = 0.0
			Yard.hurt(0.06, "hypothermia in the frost")
			Look.edge(Color(0.35, 0.75, 1.0))
			if Yard.health <= 0.0:
				player_died("froze to death away from fire")


func hit_freezing_water(hole_at: Vector3, rad: float) -> void:
	if water_cool > 0.0:
		return
	water_cool = 1.4
	warmth = maxf(0.0, warmth - 0.24)
	Yard.hurt(lerpf(0.10, 0.22, Yard.hard), "plunged through thin lake ice")
	Look.edge(Color(0.25, 0.68, 1.0))
	hud.say("Thin ice broke! Pull out fast!", "snowflake-2")
	# Scramble/heave back onto solid edge of the lake hole
	if is_instance_valid(Yard.me):
		var out_dir := Yard.me.global_position - hole_at
		out_dir.y = 0.0
		out_dir = out_dir.normalized() if out_dir.length() > 0.2 else Vector3.FORWARD
		Yard.me.global_position = hole_at + out_dir * (rad + 1.2) + Vector3(0, 0.25, 0)
		if "velocity" in Yard.me:
			Yard.me.velocity = out_dir * 4.5 + Vector3(0, 2.5, 0)
	if Yard.health <= 0.0:
		player_died("drowned under thin lake ice")


func _set_checkpoint(m: String, pos: Vector3, yaw_: float) -> void:
	checkpoint_mode = m
	checkpoint_pos = pos
	checkpoint_yaw = yaw_
	hero.checkpoint = pos
	hero.checkpoint_face = yaw_


func _on_hero_died(why: String) -> void:
	# Hero.die() already called Yard.died(why); enforce shared life limit & respawn cleanly
	lives_left -= 1
	hud.lives(maxi(0, lives_left))
	if lives_left <= 0:
		Yard.over(false, why)
		return
	warmth = 1.0
	hero.come_back(checkpoint_pos)


func player_died(why: String) -> void:
	if Yard.ended != 0:
		return
	Yard.died(why)
	lives_left -= 1
	hud.lives(maxi(0, lives_left))
	if lives_left <= 0:
		Yard.over(false, why)
		return
	warmth = 1.0
	if checkpoint_mode == "sled" and stage == 4:
		sled.put(checkpoint_pos, checkpoint_yaw)
		_mount_sled()
	elif stage == 11:
		# Respawn on foot right at Summit Glider Launch Ramp (ready to launch again!)
		glider.park_at(w.launch_pos, 0.0)
		mode_now = "foot"
		hero.visible = true
		hero.collision_layer = 2
		hero.collision_mask = 13
		hero.stop(false)
		hero.put(w.hut3_yard, 0.0)
		Yard.me = hero
		Yard.tall = hero.s.tall
		cam.hero = hero
		cam.s.distance = 5.2
		cam.s.height = 0.55
		cam.s.tilt = -0.22
		cam.snap()
		stage = 10
	else:
		mode_now = "foot"
		hero.visible = true
		hero.collision_layer = 2
		hero.collision_mask = 13
		hero.stop(false)
		hero.come_back(checkpoint_pos)
		Yard.me = hero
		Yard.tall = hero.s.tall
		cam.hero = hero
		cam.snap()


func _gain_once(id: String, share: float, why: String) -> void:
	if paid.has(id):
		return
	paid[id] = true
	Yard.gain(share, why)


# ---- TEACHER WANTS() -----------------------------------------------------------------------------------------------
func wants() -> Array:
	if Yard.ended != 0:
		return []
	if is_instance_valid(hud) and hud.waiting():
		return [hud.want(0)]

	# Warm up if dangerously cold on foot and a lit fire is nearby
	if mode_now == "foot" and warming_goal:
		var best_f: Node3D = null
		var best_d := 28.0
		for f in w.fires:
			if is_instance_valid(f) and (not ("lit" in f) or f.lit):
				var dd: float = f.global_position.distance_to(hero.global_position)
				if dd < best_d:
					best_d = dd
					best_f = f
		if best_f:
			return [{"what": "warm up at fire", "verb": "warm", "at": best_f, "radius": 2.2,
				"far": func(): return maxf(0.0, hero.global_position.distance_to(best_f.global_position) - 2.0) + maxf(0.0, (0.8 - warmth) * 10.0)}]

	match stage:
		0:
			return [{"what": "read route map", "verb": "use", "at": map_node, "radius": 1.6}]
		1:
			var held = hero.hands.holds
			var log0: Node3D = _nearest_firewood()
			var holding_log: bool = held != null and "kind" in held and held.kind == "firewood"
			var target_log: Node3D = held if holding_log else log0
			return [{"what": "bring firewood to stove", "verb": "use" if holding_log else "take",
				"at": stove_node if holding_log else target_log, "radius": 1.3,
				"far": func():
					if not is_instance_valid(target_log):
						return 0.0
					var d_st: float = target_log.global_position.distance_to(stove_node.global_position)
					if hero.hands.holds == target_log:
						return d_st
					return hero.global_position.distance_to(target_log.global_position) + d_st + 2.0}]
		2:
			if med_heating:
				return [{"what": "wait for warmed medicine", "verb": "wait", "at": stove_node, "radius": 2.2,
					"far": func(): return maxf(0.0, med_heat_t) * 3.0}]
			var held = hero.hands.holds
			var holding_med: bool = held != null and held == w.med_case
			return [{"what": "warm medicine on stove", "verb": "use" if holding_med else "take",
				"at": stove_node if holding_med else w.med_case, "radius": 1.3,
				"far": func():
					var d_st: float = w.med_case.global_position.distance_to(stove_node.global_position)
					if hero.hands.holds == w.med_case:
						return d_st
					return hero.global_position.distance_to(w.med_case.global_position) + d_st + 2.0}]
		3:
			var held = hero.hands.holds
			var holding_med: bool = held != null and held == w.med_case
			return [{"what": "load medicine onto dog sled", "verb": "use" if holding_med else "take",
				"at": sled_rack_node if holding_med else w.med_case, "radius": 1.5,
				"far": func():
					var d_sl: float = w.med_case.global_position.distance_to(sled_rack_node.global_position)
					if hero.hands.holds == w.med_case:
						return d_sl
					return hero.global_position.distance_to(w.med_case.global_position) + d_sl + 2.0}]
		4:
			var dest: Vector3 = (w.lake_mid if route_choice == "lake" else w.woods_mid) if not reached_route_mid else w.hut2_yard
			var label := "sled across pass" if not reached_route_mid else "sled to glacier base"
			if mode_now != "sled":
				return [{"what": label, "verb": "use", "at": sled_rack_node, "radius": 1.6,
					"far": func(): return hero.global_position.distance_to(sled_rack_node.global_position) + sled.global_position.distance_to(dest) + 60.0}]
			return [{"what": label, "verb": "ride", "at": dest, "radius": 6.0,
				"far": func(): return sled.global_position.distance_to(dest)}]
		5:
			return [{"what": "take dual ice axes", "verb": "use", "at": axe_rack_node, "radius": 1.6}]
		6:
			return [{"what": "climb glacier wall", "verb": "climb", "at": w.glacier.top_entry, "radius": 2.0}]
		7:
			if not w.place.is_open("frost_gate"):
				if not Items.has("glacier key"):
					if is_instance_valid(w.cave.barrier) and not w.cave.barrier.broken:
						return [{"what": "break ice barrier", "verb": "beat", "at": w.cave.barrier, "radius": 2.0,
							"far": func(): return maxf(0.0, hero.global_position.distance_to(w.cave.barrier.global_position) - 1.8) + (4.0 * w.cave.barrier.hp if is_instance_valid(w.cave.barrier) else 0.0)}]
					return [{"what": "open glacier chest", "verb": "open", "at": w.cave.chest, "radius": 1.6,
						"far": func(): return hero.global_position.distance_to(w.cave.chest.global_position) + (0.0 if w.cave.chest.done else 5.0)}]
				return [{"what": "unlock frost gate", "verb": "open", "at": w.cave.gate, "radius": 1.8,
					"far": func(): return hero.global_position.distance_to(w.cave.gate.global_position) + (0.0 if w.place.is_open("frost_gate") else 5.0)}]
			return [{"what": "enter glacier pass", "verb": "go", "at": w.cave.exit, "radius": 2.0}]
		8:
			if is_instance_valid(w.bear) and not w.bear.dead:
				var flee := Foe.away(self, 0.22, 12.0)
				if flee:
					return [flee]
				return [w.bear.want(2.2, 4.0)]
			return [{"what": "climb to summit hut", "verb": "go", "at": w.hut3_yard, "radius": 2.5}]
		9:
			if not has_harness:
				return [{"what": "take glider harness", "verb": "use", "at": harness_node, "radius": 1.6}]
			if is_instance_valid(w.summit_brazier) and not w.summit_brazier.lit:
				return [w.summit_brazier.want()]
			return [{"what": "launch hang glider", "verb": "use", "at": glider_pad_node, "radius": 1.8}]
		10:
			return [{"what": "launch hang glider", "verb": "use", "at": glider_pad_node, "radius": 1.8}]
		11:
			if glider_ring_idx < w.flight_rings.size():
				var rp: Vector3 = w.flight_rings[glider_ring_idx]
				return [{"what": "glide to thermal %d" % glider_ring_idx, "verb": "glide", "at": rp, "radius": 8.0,
					"far": func(): return Vector2(glider.global_position.x - rp.x, glider.global_position.z - rp.z).length()}]
			return [{"what": "land at village meadow", "verb": "glide", "at": w.village_center, "radius": 6.0,
				"far": func(): return glider.global_position.distance_to(w.village_center)}]
		12:
			return [doctor_node.want()]
	return []


func _nearest_firewood() -> Node3D:
	var best: Node3D = w.firewood_logs[0]
	var least := 1e9
	for l in w.firewood_logs:
		if is_instance_valid(l):
			var dd: float = l.global_position.distance_to(hero.global_position)
			if dd < least:
				least = dd
				best = l
	return best
