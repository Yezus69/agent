extends "res://yard/game.gd"
## Deep Blue — Underwater diving adventure: reef, kelp woods, looping sea caves,
## multi-deck shipwreck, drowned village, diving bells, boat shop, 5 relics -> Old Sea Gate -> Giant Squid.

const Place := preload("res://kit/place.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Look := preload("res://kit/look.gd")
const Items := preload("res://kit/items.gd")
const Marks := preload("res://kit/marks.gd")

const Diver := preload("res://play/deep_blue/diver.gd")
const SeaWorld := preload("res://play/deep_blue/sea_world.gd")
const WreckVillage := preload("res://play/deep_blue/wreck_village.gd")
const Props := preload("res://play/deep_blue/sea_props.gd")
const Foes := preload("res://play/deep_blue/sea_foes.gd")

var place: Place
var world: SeaWorld
var diver: Diver
var cam: Cam
var hud: Hud

var boat: Node3D
var mid_bell: Props.DivingBell
var deep_bell: Props.DivingBell
var sea_gate: Props.OldSeaGate
var squid: Foes.GiantSquidBoss

var wreck_info := {}
var village_info := {}
var trench_info := {}

var harpoon_pickup: Props.SeaPickup
var relic_pickups := []  # Array of 5 SeaPickup (or null once collected)
var shell_pickups := []
var reef_shark: Foes.CirclingShark
var kelp_shark: Foes.CirclingShark
var deep_shark: Foes.CirclingShark
var air_points := []  # Array of {pos: Vector3, active_fn: Callable}

var relics_got := 0
var shells := 0
var upgrade_bought := false
var bell_restored := false
var gate_opened := false
var won := false
var _seeking_air := false
var _blackout_t := 0.0
var _blackout_vis := 0.0
var _vent_flare_t := 0.0
var _hud_tk := 0
var _last_depth_m := -1
var _seen := DisplayServer.get_name() != "headless"


func about() -> Dictionary:
	return {
		"title": "Deep Blue",
		"manual": "Dive from your boat into a living coral reef, kelp woods, looping sea caves, a multi-deck sunken wreck, a drowned village, and the pitch-black abyssal trench. Swim freely in all directions: watch your breath and refill at the surface, ceiling air pockets, or diving bells. Depth brings pressure and darkness—toggle your headlamp (Y) and recharge at bells or the boat. Find the Harpoon (ZR) and Underwater Cutter (X on rusted grates & chains), collect Sea Shells to trade at your surface boat for one upgrade, gather five Ancient Relics to unseal the Old Sea Gate, and defeat the Giant Squid that steals the light.",
		"buttons": {
			"a": "swim up / confirm",
			"zl": "dive down / cancel",
			"r": "kick-dash (swim sprint)",
			"x": "use, open doors & chests, cut chains, pick up / place, talk to boat",
			"y": "toggle headlamp on/off",
			"zr": "fire harpoon",
			"b": "knife swipe / throw carried object",
			"l": "lock onto sea creature",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 7,
	}


func build(r: RandomNumberGenerator) -> void:
	world = SeaWorld.new()
	world.choose_layout(r)

	Lib.style = world.biome.style
	Items.start(r, world.biome.style)

	place = Place.new()
	add_child(place)
	var place_r := RandomNumberGenerator.new()
	place_r.seed = r.randi()
	place.start(place_r, {"style": world.biome.style, "theme": ["pirate", "medieval"]})

	Look.dress(self, r, {
		"where": "outdoors",
		"light": "deep",
		"weather": "bubbles",
		"style": world.biome.look_style,
		"shafts": 0.45,
		"fog": 0.9,
	})

	# Build terrain, ocean, kelp woods, coral reef, currents, looping sea caves, and surface boat
	world.build_geometry(place, self, r)
	boat = world.build_dive_boat(self, r, _open_boat_shop)

	# Build Multi-Deck Shipwreck
	var wreck_yaw := atan2(-world.wreck_dir.x, -world.wreck_dir.z) + r.randf_range(-0.45, 0.45)
	wreck_info = WreckVillage.build_wreck(place, self, r, world.wreck_pos, wreck_yaw)
	wreck_info.cutter_chest.opened.connect(_on_cutter_found)

	# Build Drowned Village + Ballast Counterweight Shrine
	var vil_yaw := atan2(-world.village_dir.x, -world.village_dir.z) + r.randf_range(-0.35, 0.35)
	village_info = WreckVillage.build_village(place, self, r, world.village_pos, vil_yaw)

	# Build Deep Trench Bell Outpost, Relic #5 Alcove, Old Sea Gate & Abyssal Sanctuary
	trench_info = WreckVillage.build_deep_trench(
		place, self, r,
		world.bell_pos, world.gate_pos, world.sanctuary_pos, world.trench_dir,
		func(): return relics_got
	)
	deep_bell = trench_info.deep_bell
	deep_bell.restored.connect(_on_deep_bell_restored)
	sea_gate = trench_info.sea_gate
	sea_gate.unsealed.connect(_on_sea_gate_unsealed)
	for v in trench_info.vents:
		v.flared.connect(func(): _vent_flare_t = 3.5)

	# Mid-depth active Diving Bell between Kelp Woods & Reef/Wreck
	var mid_bell_pos := (world.kelp_pos + world.reef_pos) * 0.5
	mid_bell_pos.y = world.ground_y(mid_bell_pos.x, mid_bell_pos.z) + 0.1
	mid_bell = Props.DivingBell.new(mid_bell_pos, true, "Reef Diving Bell")
	add_child(mid_bell)

	# Starter Reef Air Pocket
	var reef_air_pos := world.reef_pos + Vector3(3.5, 2.2, -2.5)
	var reef_air := Props.AirPocket.new(reef_air_pos, 2.8)
	add_child(reef_air)

	# Finalize batched static geometry
	place.done()

	# Spawn Diver right beside the Dive Boat in sunlit water!
	var start_pos := world.boat_pos + Vector3(-3.8, -1.6, 0.0)
	var start_yaw := atan2(-(world.reef_pos.x - start_pos.x), -(world.reef_pos.z - start_pos.z))
	diver = Diver.new()
	diver.position = start_pos
	diver.rotation.y = start_yaw
	diver.checkpoint = start_pos
	diver.checkpoint_face = start_yaw
	add_child(diver)

	cam = Cam.new(diver, {
		"kind": "behind",
		"distance": 4.6,
		"height": 0.4,
		"tilt": -0.10,
		"lowest": -1.25,
		"highest": 1.20,
		"drift": 0.35,
		"fov": 68.0,
	})
	add_child(cam)

	hud = Hud.new("modern", {
		"hide": ["keys"],
		"compass": false,
		"map": false,
		"pause": false,
		"accent": Color(0.28, 0.88, 1.0),
		"at": {"goal": "tc", "health": "bl", "breath": "bl", "stamina": "bl", "fuel": "bl", "bag": "br", "hand": "br", "lives": "tl", "left": "tr"},
	})
	add_child(hud)
	hud.lives(4)
	hud.count("star", 0, 5)
	hud.count("coin", 0)
	hud.bar("fuel", 1.0)
	hud.left(2, "m deep")
	hud.goal("Find the Harpoon & 5 Relics")

	# Register all air sources for teacher breath planning
	air_points = [
		{"pos": world.boat_pos + Vector3(-3.5, -0.9, 0.0), "open": func(): return true},
		{"pos": reef_air_pos, "open": func(): return true},
		{"pos": mid_bell_pos + Vector3(0, 1.2, 0), "open": func(): return true},
		{"pos": world.cave_data.air_north, "open": func(): return true},
		{"pos": world.cave_data.air_inner, "open": func(): return true},
		{"pos": wreck_info.air_pos, "open": func(): return true},
		{"pos": village_info.air_pos, "open": func(): return true},
		{"pos": deep_bell.position + Vector3(0, 1.2, 0), "open": func(): return bell_restored},
	]
	for vs in trench_info.vent_spots:
		air_points.append({"pos": vs, "open": func(): return gate_opened})

	# Spawn Tools, 5 Relics, Sea Shells & Healing Pearls
	_spawn_pickups(r)
	# Spawn Sea Creatures (Sharks, Morays, Jellyfish, Giant Squid Boss, Ambient Wildlife)
	_spawn_creatures(r)
	# Connect 3D navigation graph (Yard.spot & Yard.road) across all zones
	_build_navigation_graph()

	# Initial title card (quick press A/START)
	hud.title("Deep Blue", "Five relics unseal the abyss. Watch your breath.", "Press A to dive")


func _spawn_pickups(r: RandomNumberGenerator) -> void:
	# Harpoon Gun on the sunlit Reef Shelf (close to start so diver arms up early!)
	var harp_pos := world.boat_pos.lerp(world.reef_pos, 0.58)
	harp_pos.y = world.ground_y(harp_pos.x, harp_pos.z) + 1.05
	harpoon_pickup = Props.SeaPickup.new(harp_pos, "harpoon", "Harpoon Gun", "crossbow/crossbow_91d4c240", 0.9, Color(0.35, 0.92, 1.0), 2.1)
	harpoon_pickup.taken.connect(_on_harpoon_found)
	add_child(harpoon_pickup)

	# 5 Ancient Relics across the 5 distinct zones!
	var relic_specs := [
		{"pos": Vector3(world.reef_pos.x, world.ground_y(world.reef_pos.x, world.reef_pos.z) + 1.2, world.reef_pos.z), "name": "Reef Crown Relic", "model": "crown/crown_rich_gold_a01505c7", "col": Color(1.0, 0.82, 0.25), "gain": 0.10},
		{"pos": world.cave_data.inner + Vector3(0, 0.3, 0), "name": "Cavern Crystal Relic", "model": "crystal/glowing_crystal_5cfc211a", "col": Color(0.45, 0.85, 1.0), "gain": 0.10},
		{"pos": wreck_info.relic_pos, "name": "Captain's Chalice Relic", "model": "goblet/medieval_goblet_53017a1b", "col": Color(1.0, 0.62, 0.22), "gain": 0.12},
		{"pos": village_info.relic_pos, "name": "Drowned Idol Relic", "model": "mixed_bag_1/idol_a", "col": Color(0.38, 1.0, 0.65), "gain": 0.12},
		{"pos": trench_info.relic5_pos, "name": "Abyssal Star Relic", "model": "star/gold_star_15adb339", "col": Color(0.82, 0.45, 1.0), "gain": 0.10},
	]
	relic_pickups.clear()
	for i in relic_specs.size():
		var rs: Dictionary = relic_specs[i]
		var rp := Props.SeaPickup.new(rs.pos, "relic", rs.name, rs.model, 0.78, rs.col, 2.0)
		var idx := i
		var g_share: float = rs.gain
		var r_title: String = rs.name
		rp.taken.connect(func(_by): _on_relic_found(idx, r_title, g_share))
		add_child(rp)
		relic_pickups.append(rp)

	# Sea Shells (currency for Boat Upgrade — 10 placed across shallow & mid zones; only 5 needed!)
	var shell_models := [
		"seashell/purple_seashell_04d9983b",
		"seashell/seashell_9b59afbf",
	]
	var shell_spots := [
		world.reef_pos + Vector3(-4.2, 0.0, 3.0),
		world.reef_pos + Vector3(4.5, 0.0, 3.8),
		world.kelp_pos + Vector3(0.0, 0.0, 0.0),
		world.kelp_pos + Vector3(5.2, 0.0, -4.0),
		world.boat_pos.lerp(world.kelp_pos, 0.55),
		world.boat_pos.lerp(world.village_pos, 0.45),
		wreck_info.shell_1,
		wreck_info.shell_2,
		village_info.shell_1,
		village_info.shell_2,
	]
	shell_pickups.clear()
	for i in shell_spots.size():
		var sp: Vector3 = shell_spots[i]
		if i < 6:
			sp.y = world.ground_y(sp.x, sp.z) + 0.95
		var s := Props.SeaPickup.new(sp, "shell", "Sea Shell", shell_models[i % shell_models.size()], 0.48, Color(1.0, 0.78, 0.90), 2.1)
		s.taken.connect(func(_by): _on_shell_found(s))
		add_child(s)
		shell_pickups.append(s)


func _spawn_creatures(r: RandomNumberGenerator) -> void:
	# 1. Circling Sharks (Reef border, Kelp Woods, Deep Trench) — stay outside wreck & caves!
	var shark_models := ["shark/great_white_shark_f0a53b38", "pirate_kit/characters_shark"]
	var shelters := [[world.wreck_pos, 14.5], [world.cave_pos, 15.5], [world.sanctuary_pos, 16.0]]
	reef_shark = Foes.CirclingShark.new(world.reef_pos + Vector3(5.5, 2.2, 4.5), 9.5, shark_models[r.randi() % shark_models.size()], 1.0)
	reef_shark.avoid_zones = shelters
	add_child(reef_shark)

	kelp_shark = Foes.CirclingShark.new(world.kelp_pos + Vector3(0, 3.2, 0), 11.0, shark_models[r.randi() % shark_models.size()], -1.0)
	kelp_shark.avoid_zones = shelters
	add_child(kelp_shark)

	deep_shark = Foes.CirclingShark.new(world.bell_pos + world.trench_dir * 6.5 + Vector3(0, 2.6, 0), 9.0, shark_models[r.randi() % shark_models.size()], 1.0)
	deep_shark.avoid_zones = shelters
	add_child(deep_shark)

	# 2. Moray Eels lurking in rock holes (Sea Cave North Loop + Drowned Village ruin)
	var cave_moray := Foes.HoleMoray.new(world.cave_data.moray_pos, world.cave_data.moray_dir)
	add_child(cave_moray)
	var vil_moray := Foes.HoleMoray.new(village_info.moray_pos, village_info.moray_dir)
	add_child(vil_moray)

	# 3. Drifting Jellyfish in Kelp Woods, Wreck approach, and Trench
	var jf_spots := [
		world.kelp_pos + Vector3(-5.0, 3.5, 4.0),
		world.kelp_pos + Vector3(5.5, 4.2, -3.0),
		world.boat_pos.lerp(world.wreck_pos, 0.52) + Vector3(0, 3.0, 0),
		world.wreck_pos + Vector3(0, 9.5, 4.0),
		world.bell_pos - world.trench_dir * 8.0 + Vector3(3.5, 3.5, 0),
	]
	if Yard.hard > 0.45:
		jf_spots.append(world.bell_pos + world.trench_dir * 5.0 + Vector3(-4.0, 4.0, 0))
	for i in jf_spots.size():
		var jp: Vector3 = jf_spots[i]
		jp.y = minf(-2.5, maxf(jp.y, world.ground_y(jp.x, jp.z) + 2.4))
		var jf := Foes.DriftingJellyfish.new(jp, float(i) * 1.35)
		add_child(jf)

	# 4. Giant Squid Boss in Abyssal Sanctuary!
	squid = Foes.GiantSquidBoss.new(world.sanctuary_pos + Vector3(0, 3.2, 0), 15.0, hud)
	squid.awakened.connect(_on_squid_awakened)
	squid.blackout_triggered.connect(_on_squid_blackout)
	squid.defeated.connect(_on_squid_defeated)
	add_child(squid)

	# 5. Purely Visual Ambient Reef Wildlife (use dedicated visual RNG so main r never diverges!)
	var vq := RandomNumberGenerator.new()
	vq.seed = r.randi()
	var life := Foes.AmbientSeaLife.new()
	life.setup(vq, world.reef_pos, world.kelp_pos, world.wreck_pos)
	add_child(life)


func _build_navigation_graph() -> void:
	# Clean 3D swim-waypoint network so teacher paths smoothly through reefs, caves, 3 wreck decks, village & trench!
	var s_boat := world.boat_pos + Vector3(-2.6, -1.0, 0.0)
	var s_boat_under := world.boat_pos + Vector3(-2.6, -4.4, 0.0)
	var s_hub := world.boat_pos + Vector3(0, -5.2, 0)
	var s_reef_mid := world.boat_pos.lerp(world.reef_pos, 0.58)
	s_reef_mid.y = world.ground_y(s_reef_mid.x, s_reef_mid.z) + 1.5
	var s_reef := Vector3(world.reef_pos.x, world.ground_y(world.reef_pos.x, world.reef_pos.z) + 1.5, world.reef_pos.z)
	var s_mid_bell := mid_bell.position + Vector3(0, 1.4, 0)
	var s_kelp := Vector3(world.kelp_pos.x, world.kelp_pos.y + 2.2, world.kelp_pos.z)

	_add_spot("boat", s_boat, 3.6)
	_add_spot("boat_under", s_boat_under, 3.6)
	_add_spot("hub", s_hub, 4.2)
	_add_spot("reef_mid", s_reef_mid, 3.4)
	_add_spot("reef", s_reef, 3.5)
	_add_spot("mid_bell", s_mid_bell, 3.5)
	_add_spot("kelp", s_kelp, 4.0)

	_chain(["boat", "boat_under", "hub", "reef_mid", "reef"], "swim")
	_road("reef", "mid_bell", "swim")
	_road("hub", "mid_bell", "swim")
	_road("mid_bell", "kelp", "swim")

	# Looping Sea Caves
	var s_cave_app := world.boat_pos.lerp(world.cave_data.mouth_a, 0.55)
	s_cave_app.y = world.ground_y(s_cave_app.x, s_cave_app.z) + 2.2
	_add_spot("cave_app", s_cave_app, 3.6)
	_add_spot("cave_a", world.cave_data.mouth_a, 3.2)
	_add_spot("cave_entry", world.cave_data.entry, 3.2)
	_add_spot("cave_north", world.cave_data.north, 3.0)
	_add_spot("cave_south", world.cave_data.south, 3.0)
	_add_spot("cave_inner", world.cave_data.inner, 3.4)
	_add_spot("cave_b", world.cave_data.mouth_b, 3.2)
	var s_cave_out_b: Vector3 = world.cave_data.mouth_b + (world.cave_data.mouth_b - world.cave_data.inner).normalized() * 6.0
	s_cave_out_b.y = minf(-3.0, maxf(s_cave_out_b.y, world.ground_y(s_cave_out_b.x, s_cave_out_b.z) + 2.5))
	_add_spot("cave_out_b", s_cave_out_b, 3.8)

	_chain(["hub", "cave_app", "cave_a", "cave_entry"], "swim")
	_chain(["cave_entry", "cave_north", "cave_inner", "cave_b", "cave_out_b"], "swim")
	var cave_sc: Props.CuttableBarrier = world.cave_data.shortcut
	_road("cave_entry", "cave_south", "swim")
	Yard.road("cave_south", "cave_inner", "door", func(): return cave_sc.is_open)

	# Multi-Deck Shipwreck (3 decks + hull perimeter spots so diver NEVER swims into closed hull walls!)
	var s_wreck_app := world.boat_pos.lerp(wreck_info.breach_out, 0.55)
	s_wreck_app.y = lerpf(s_hub.y, wreck_info.breach_out.y, 0.5)
	_add_spot("wreck_app", s_wreck_app, 3.8)
	_add_spot("wreck_out", wreck_info.breach_out, 3.4)
	_add_spot("wreck_opp", wreck_info.hull_side_opp, 3.8)
	_add_spot("wreck_bow", wreck_info.hull_bow, 3.8)
	_add_spot("wreck_stern", wreck_info.hull_stern, 3.8)
	_add_spot("wreck_d3", wreck_info.deck3, 3.4)
	_add_spot("wreck_d2_mid", wreck_info.deck2_mid, 3.0)
	_add_spot("wreck_da_front", wreck_info.deck2_da_front, 2.4)
	_add_spot("wreck_df_front", wreck_info.deck2_df_front, 2.4)
	_add_spot("wreck_d2_fore", wreck_info.deck2_fore, 3.0)
	_add_spot("wreck_d2_aft", wreck_info.deck2_aft, 3.0)
	_add_spot("wreck_d1_fore", wreck_info.deck1_fore, 3.0)
	_add_spot("wreck_d1_mid", wreck_info.deck1_mid, 3.0)
	_add_spot("wreck_d1_vault", wreck_info.deck1_vault, 3.0)

	_chain(["hub", "wreck_app", "wreck_out", "wreck_d2_mid"], "swim")
	# Perimeter loop around the outside of the hull -> always routes cleanly to hull breach or weather deck!
	_chain(["wreck_out", "wreck_bow", "wreck_opp", "wreck_stern", "wreck_out"], "swim")
	_road("wreck_out", "wreck_d3", "swim")
	_road("wreck_opp", "wreck_d3", "swim")
	_road("wreck_bow", "wreck_d3", "swim")
	_road("wreck_stern", "wreck_d3", "swim")
	_road("wreck_d3", "wreck_d2_mid", "swim")
	# Connect cave_out_b to hub & wreck perimeter so exiting mouth B routes cleanly everywhere!
	_road("cave_out_b", "hub", "swim")
	_road("cave_out_b", "wreck_app", "swim")
	_road("cave_out_b", "kelp", "swim")
	_road("cave_out_b", "wreck_bow", "swim")
	_road("cave_out_b", "wreck_stern", "swim")
	var df: Props.SeaDoor = wreck_info.door_fore
	var da: Props.SeaDoor = wreck_info.door_aft
	var gv: Props.CuttableBarrier = wreck_info.grate_vault
	var ch: Props.CuttableBarrier = wreck_info.chain_hatch
	_road("wreck_d2_mid", "wreck_df_front", "swim")
	_road("wreck_d2_mid", "wreck_da_front", "swim")
	Yard.road("wreck_df_front", "wreck_d2_fore", "door", func(): return df.is_open)
	Yard.road("wreck_da_front", "wreck_d2_aft", "door", func(): return da.is_open)
	_chain(["wreck_d2_fore", "wreck_d1_fore", "wreck_d1_mid"], "swim")
	Yard.road("wreck_d1_mid", "wreck_d1_vault", "door", func(): return gv.is_open)
	Yard.road("wreck_d2_aft", "wreck_d1_vault", "door", func(): return ch.is_open)

	# Drowned Village & Ballast Shrine Vault
	var s_vil_app := world.boat_pos.lerp(village_info.entry, 0.55)
	s_vil_app.y = lerpf(s_hub.y, village_info.entry.y, 0.5)
	_add_spot("vil_app", s_vil_app, 3.8)
	_add_spot("vil_entry", village_info.entry, 3.6)
	_add_spot("vil_plaza", village_info.plaza, 3.6)
	_add_spot("vil_plate", village_info.plate_pos + Vector3(0, 1.2, 0), 3.0)
	_add_spot("vil_shrine", village_info.shrine_in, 3.0)
	_add_spot("vil_air", village_info.air_pos, 3.0)

	_chain(["hub", "vil_app", "vil_entry", "vil_plaza", "vil_plate"], "swim")
	_road("vil_plaza", "vil_air", "swim")
	var sd: Props.SeaDoor = village_info.shrine_door
	Yard.road("vil_plate", "vil_shrine", "door", func(): return sd.is_open)

	# Deep Trench, Diving Bell, Relic #5 Alcove, Old Sea Gate & Abyssal Sanctuary
	var s_trench_1 := world.trench_dir * 16.0
	s_trench_1.y = world.ground_y(s_trench_1.x, s_trench_1.z) + 2.4
	var s_trench_2 := world.trench_dir * 25.0
	s_trench_2.y = world.ground_y(s_trench_2.x, s_trench_2.z) + 2.4
	_add_spot("trench_1", s_trench_1, 4.0)
	_add_spot("trench_2", s_trench_2, 4.0)
	_add_spot("deep_bell", world.bell_pos + Vector3(0, 1.6, 0), 3.8)
	_add_spot("batt_rack", trench_info.batt_spot, 3.2)
	_add_spot("alcove_front", trench_info.alcove_front, 3.4)
	_add_spot("alcove_in", trench_info.alcove_in, 3.0)
	_add_spot("gate_front", trench_info.gate_front, 4.0)
	_add_spot("gate_back", trench_info.gate_back, 4.0)
	_add_spot("sanctuary", trench_info.sanctuary_mid, 5.5)

	_chain(["hub", "trench_1", "trench_2", "deep_bell", "gate_front"], "swim")
	_road("deep_bell", "batt_rack", "swim")
	_road("deep_bell", "alcove_front", "swim")
	var dg: Props.CuttableBarrier = trench_info.deep_grate
	Yard.road("alcove_front", "alcove_in", "door", func(): return dg.is_open)
	Yard.road("gate_front", "gate_back", "door", func(): return sea_gate.is_open)
	_road("gate_back", "sanctuary", "swim")

	for i in trench_info.vent_spots.size():
		var vn := "vent_%d" % i
		_add_spot(vn, trench_info.vent_spots[i], 3.4)
		_road("sanctuary", vn, "swim")


func _add_spot(n: String, pos: Vector3, rad := 3.2) -> void:
	Yard.spot(n, pos, rad)


func _road(a: String, b: String, how := "swim") -> void:
	Yard.road(a, b, how)


func _chain(names: Array, how := "swim") -> void:
	for i in names.size() - 1:
		Yard.road(names[i], names[i + 1], how)


# ---- Progression Callbacks ------------------------------------------------------------------
func _on_harpoon_found(_by: Node) -> void:
	diver.has_harpoon = true
	Yard.gain(0.06, "found the harpoon gun")
	hud.hand("spear", 1)
	hud.goal("Gather 5 Relics (%d/5)" % relics_got)
	hud.say("Harpoon Gun! Press ZR to fire", "spear")


func _on_cutter_found(_by: Node) -> void:
	diver.has_cutter = true
	Yard.gain(0.06, "found the underwater cutter")
	hud.say("Underwater Cutter! Cut rusted grates & chains with X", "wrench")


func _on_relic_found(idx: int, r_name: String, g_share: float) -> void:
	relic_pickups[idx] = null
	relics_got += 1
	Yard.gain(g_share, "found " + r_name)
	hud.count("star", relics_got, 5)
	sea_gate.update_sockets(relics_got)
	hud.say("%s (%d/5)" % [r_name, relics_got], "star")
	if relics_got >= 5:
		hud.goal("Open the Old Sea Gate")
		hud.mark(sea_gate, "Old Sea Gate")
	else:
		hud.goal("Gather 5 Relics (%d/5)" % relics_got)


func _on_shell_found(s_node: Node) -> void:
	shells += 1
	shell_pickups.erase(s_node)
	Yard.treat("sea shell")
	hud.count("coin", shells)
	if shells == 5 and not upgrade_bought:
		hud.say("5 Shells! Surface to the Dive Boat for an upgrade", "coin")


func _open_boat_shop(_by: Node) -> void:
	Yard.did("talk")
	diver.breath = 1.0
	diver.battery = 1.0
	if upgrade_bought:
		hud.talk("Skipper", ["Gear is holding steady! Gather all 5 relics and breach the Old Sea Gate below."])
		return
	if shells < 5:
		hud.talk("Skipper", ["Bring me 5 Sea Shells from the reef or wreck, and I'll fit one dive upgrade for you. (%d/5 shells)" % shells])
		return
	var opts := [
		["Deep Lung Tank (2x Breath & Pressure Suit)", "5", "droplets"],
		["Turbo Swim Fins (+30% Speed)", "5", "wave"],
		["Arc Lamp & Barbed Harpoon (2x Battery & Power)", "5", "light"],
		["Not yet", "", ""],
	]
	hud.choose("Skipper's Dive Upgrade (pick one for 5 Shells):", opts, _buy_boat_upgrade, "shell")


func _buy_boat_upgrade(choice: int) -> void:
	if choice < 0 or choice > 2 or shells < 5 or upgrade_bought:
		return
	shells -= 5
	upgrade_bought = true
	hud.count("coin", shells)
	Yard.did("buy")
	Yard.did("trade")
	Yard.did("prepare")
	Yard.did("choose the way")
	var kinds := ["lung", "fins", "lamp"]
	var labels := ["Deep Lung Tank installed!", "Turbo Swim Fins fitted!", "Arc Lamp & Barbed Harpoon ready!"]
	diver.apply_upgrade(kinds[choice])
	Yard.gain(0.08, "bought boat dive upgrade")
	hud.say(labels[choice], "star")


func _on_deep_bell_restored() -> void:
	if bell_restored:
		return
	bell_restored = true
	Yard.gain(0.08, "restored the deep diving bell")
	hud.say("Deep Diving Bell restored! Air, light & checkpoint active", "bell")


func _on_sea_gate_unsealed() -> void:
	if gate_opened:
		return
	gate_opened = true
	Yard.gain(0.06, "opened the old sea gate")
	hud.goal("Enter the Abyssal Sanctuary")
	hud.mark(squid, "Sanctuary")
	hud.say("The Old Sea Gate opens into the Abyssal Sanctuary!", "key")


func _on_squid_awakened() -> void:
	hud.goal("")
	hud.mark(null)
	hud.say("The Abyssal Leviathan awakens!", "skull")


func _on_squid_blackout(duration: float) -> void:
	_blackout_t = maxf(_blackout_t, 7.0)
	diver.snuff_lamp(duration)
	Look.flash(Color(0.06, 0.0, 0.14))
	Look.shake(0.35)
	hud.say("The Giant Squid steals the light! Press Y to relight lamp!", "skull")


func _on_squid_defeated() -> void:
	if won:
		return
	won = true
	_blackout_t = 0.0
	Yard.gain(0.12, "defeated the abyssal giant squid")
	hud.goal("The Abyss is yours!")
	hud.mark(null)
	hud.finish(true, "Abyssal Leviathan Vanquished!", "All 5 relics restored & the deep sea conquered.", func(): Yard.over(true, "defeated the giant squid"))


# ---- Per-step HUD & Dynamic Underwater Atmosphere -------------------------------------------
func _physics_process(d: float) -> void:
	if _blackout_t > 0.0:
		_blackout_t = maxf(0.0, _blackout_t - d)
	if _vent_flare_t > 0.0:
		_vent_flare_t = maxf(0.0, _vent_flare_t - d)
	_hud_tk += 1
	if _hud_tk % 6 == 0 and is_instance_valid(diver) and hud:
		hud.bar("fuel", diver.battery)
		var dm := int(roundf(diver.depth))
		if dm != _last_depth_m:
			_last_depth_m = dm
			hud.left(dm, "m deep")


func _process(d: float) -> void:
	if not _seen or not is_instance_valid(diver) or not is_instance_valid(Look.here):
		return
	# Smoothly transition underwater color, fog visibility, sun shafts, and ambient light by depth + boss blackout!
	var depth_k := clampf(diver.depth / 25.0, 0.0, 1.0)
	var target_blackout := 1.0 if _blackout_t > 0.0 else (0.55 if is_instance_valid(squid) and squid.active and squid.phase == 2 else 0.0)
	if _vent_flare_t > 0.0:
		target_blackout *= 0.25
	_blackout_vis = lerpf(_blackout_vis, target_blackout, 1.0 - exp(-2.5 * d))

	var env: Environment = Look.here.env
	if env:
		var fog_col: Color = world.biome.shallow_fog.lerp(world.biome.deep_fog, depth_k)
		fog_col = fog_col.lerp(Color(0.008, 0.005, 0.02), _blackout_vis)
		env.fog_light_color = fog_col
		var fog_dist: float = lerpf(64.0, 16.5, depth_k)
		fog_dist = lerpf(fog_dist, 9.0, _blackout_vis)
		env.fog_depth_end = fog_dist
		env.fog_depth_begin = fog_dist * 0.14
		if env.volumetric_fog_enabled:
			env.volumetric_fog_albedo = fog_col.lightened(0.22)
			env.volumetric_fog_density = lerpf(0.009, 0.036, maxf(depth_k, _blackout_vis))
		env.ambient_light_energy = lerpf(1.45, 0.15, depth_k) * lerpf(1.0, 0.14, _blackout_vis)
	if Look.here.sun:
		Look.here.sun.light_energy = lerpf(2.25, 0.06, clampf(depth_k * 1.15, 0.0, 1.0)) * (1.0 - _blackout_vis * 0.88)
		Look.here.sun.light_color = world.biome.sun_col


# ---- Teacher Guidance: wants() --------------------------------------------------------------
func wants() -> Array:
	if not is_instance_valid(diver) or won:
		return []
	# 1. Menus, title card, boat shop
	if hud.waiting():
		return [hud.want(0)]

	# 2. Breath safety with clean hysteresis (no oscillating!)
	if diver.breath < 0.34:
		_seeking_air = true
	elif diver.breath > 0.88:
		_seeking_air = false
	if _seeking_air:
		var best_air := _nearest_air()
		return [{"what": "fetch air", "verb": "breathe", "at": best_air, "radius": 2.2}]

	# 3. Relight headlamp in deep water / blackout if snuffed cleared
	if (diver.depth > 14.0 or _blackout_t > 0.0) and not diver.lamp_on and diver.lamp_snuffed <= 0.0 and diver.battery > 0.18:
		return [{"what": "relight lamp", "verb": "light", "at": diver.global_position, "press": "y", "radius": 99.0}]

	# 4. Find Harpoon Gun first
	if not diver.has_harpoon and is_instance_valid(harpoon_pickup):
		return [{"what": "harpoon gun", "verb": "take", "at": harpoon_pickup, "radius": 1.6}]

	# 5. Relic #1 (Reef Coral Arch) — defeat Reef Shark first if it's right in our face
	if is_instance_valid(relic_pickups[0]):
		if is_instance_valid(reef_shark) and not reef_shark.dead and reef_shark.global_position.distance_to(diver.global_position) < 11.0:
			return [reef_shark.want()]
		return [{"what": "reef relic", "verb": "take", "at": relic_pickups[0], "radius": 1.6}]

	# 6. Relic #2 (Looping Sea Caves)
	if is_instance_valid(relic_pickups[1]):
		return [{"what": "cave relic", "verb": "take", "at": relic_pickups[1], "radius": 1.6}]

	# 7. Multi-Deck Shipwreck: open aft bulkhead door -> open Tool Locker for Cutter -> open fore door -> cut vault grate -> Relic #3
	if not diver.has_cutter:
		var da: Props.SeaDoor = wreck_info.door_aft
		if not da.is_open:
			return [{"what": "wreck aft door", "verb": "open", "at": wreck_info.deck2_da_front, "radius": 1.6}]
		return [{"what": "cutter chest", "verb": "open", "at": wreck_info.cutter_chest, "radius": 2.0}]

	if is_instance_valid(relic_pickups[2]):
		# Cut the chained buoyant crate shortcut hatch on Deck 2 -> drops straight into Deck 1 Vault!
		var ch: Props.CuttableBarrier = wreck_info.chain_hatch
		if not ch.is_open:
			return [{"what": "chained hatch", "verb": "cut", "at": ch, "radius": 2.2}]
		return [{"what": "wreck relic", "verb": "take", "at": relic_pickups[2], "radius": 1.6}]

	# 8. Collect Shells & buy 1 Upgrade at the Surface Dive Boat!
	if not upgrade_bought:
		if shells < 5:
			var ns := _nearest_shell()
			if is_instance_valid(ns):
				return [{"what": "sea shell", "verb": "take", "at": ns, "radius": 1.6}]
		return [{"what": "dive boat upgrade", "verb": "trade", "at": boat, "radius": 3.4}]

	# 9. Drowned Village: carry Stone Ballast onto Plate -> enter Shrine -> Relic #4
	if is_instance_valid(relic_pickups[3]):
		var plate: Props.BallastPlate = village_info.plate
		if not plate.done:
			var b1: Props.SeaBody = village_info.ballast_1 if is_instance_valid(village_info.ballast_1) else village_info.ballast_2
			if diver.hands and diver.hands.holds == b1:
				return [{"what": "place ballast", "verb": "put", "at": plate, "radius": 1.8}]
			return [{
				"what": "ballast puzzle",
				"verb": "carry",
				"at": b1,
				"radius": 1.8,
				"far": func():
					if plate.done or not is_instance_valid(b1) or not is_instance_valid(diver):
						return 0.0
					return diver.global_position.distance_to(b1.global_position) + b1.global_position.distance_to(plate.global_position),
			}]
		return [{"what": "village relic", "verb": "take", "at": relic_pickups[3], "radius": 1.6}]

	# 10. Restore Deep Trench Diving Bell (slot Battery Cell + turn Air Valve)
	if not bell_restored:
		if not deep_bell.has_battery:
			var batt: Props.SeaBody = trench_info.battery_cell
			if diver.hands and diver.hands.holds == batt:
				return [{"what": "slot battery", "verb": "put", "at": deep_bell, "radius": 2.4}]
			return [{
				"what": "bell battery",
				"verb": "carry",
				"at": batt,
				"radius": 1.8,
				"far": func():
					if deep_bell.has_battery or not is_instance_valid(batt) or not is_instance_valid(diver):
						return 0.0
					return diver.global_position.distance_to(batt.global_position) + batt.global_position.distance_to(deep_bell.global_position),
			}]
		return [{"what": "bell air valve", "verb": "turn", "at": deep_bell, "radius": 2.4}]

	# 11. Deep Trench Alcove: cut rusted grate -> Relic #5
	if is_instance_valid(relic_pickups[4]):
		var dg: Props.CuttableBarrier = trench_info.deep_grate
		if not dg.is_open:
			return [{"what": "deep grate", "verb": "cut", "at": dg, "radius": 2.3}]
		return [{"what": "abyssal relic", "verb": "take", "at": relic_pickups[4], "radius": 1.6}]

	# 12. Return to Old Sea Gate with all 5 Relics & unseal it
	if not gate_opened:
		return [{"what": "old sea gate", "verb": "unlock", "at": sea_gate, "radius": 3.4}]

	# 13. Defeat the Abyssal Giant Squid Boss!
	if is_instance_valid(squid) and not squid.dead:
		return [squid.want()]

	return []


func _nearest_air() -> Vector3:
	var best := world.boat_pos + Vector3(-3.5, -0.9, 0.0)
	var best_d := 1e9
	for ap in air_points:
		if not ap.open.call():
			continue
		var d: float = diver.global_position.distance_to(ap.pos)
		if d < best_d:
			best_d = d
			best = ap.pos
	return best


func _nearest_shell() -> Node3D:
	var best: Node3D = null
	var best_d := 1e9
	for s in shell_pickups:
		if not is_instance_valid(s):
			continue
		var d := diver.global_position.distance_to(s.global_position)
		if d < best_d:
			best_d = d
			best = s
	return best
