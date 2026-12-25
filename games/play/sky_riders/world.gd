extends Node3D

const Place := preload("res://kit/place.gd")
const Actors := preload("res://play/sky_riders/sky_actors.gd")

const BIOMES := [
	{
		"name": "Redrock Mesa", "land": "desert", "lights": ["afternoon", "sunset", "dawn"],
		"trees": ["ultimate_stylized_nature/mapletree_1", "ultimate_stylized_nature/mapletree_3"],
		"rock": "sandstone rock cliff", "town_wall": "plaster #efe0c6", "roof": "terracotta tiles",
		"timber": "old wood planks", "cloud_tint": Color(1.0, 0.95, 0.88),
	},
	{
		"name": "Emerald Gorge", "land": "green", "lights": ["morning", "afternoon", "dawn"],
		"trees": ["ultimate_stylized_nature/normaltree_1", "ultimate_stylized_nature/birchtree_1"],
		"rock": "rock cliff", "town_wall": "plaster #e8e2d0", "roof": "roof tiles",
		"timber": "wood planks", "cloud_tint": Color(0.96, 0.98, 1.0),
	},
	{
		"name": "Amber Highlands", "land": "autumn", "lights": ["sunset", "afternoon", "morning"],
		"trees": ["ultimate_stylized_nature/mapletree_2", "ultimate_stylized_nature/birchtree_2"],
		"rock": "mossy stone wall", "town_wall": "plaster #f0e4cc", "roof": "red brick wall",
		"timber": "old wood planks", "cloud_tint": Color(1.0, 0.93, 0.85),
	},
	{
		"name": "Highland Limestone", "land": "green", "lights": ["morning", "noon", "afternoon"],
		"trees": ["ultimate_stylized_nature/birchtree_3", "ultimate_stylized_nature/normaltree_3"],
		"rock": "sandstone blocks wall", "town_wall": "plaster #ebe7dc", "roof": "slate roof",
		"timber": "wood floor", "cloud_tint": Color(0.98, 0.99, 1.0),
	},
]

const TOWN_NAMES := ["Galehaven", "Vaneport", "Spirecrest", "Kiteholm", "Breezemark", "Windmoor"]
const FORTRESS_NAMES := ["Iron Gale", "Dreadvane", "Stormhulk", "Cloudbreaker", "Skybastion"]
const CAPTAIN_NAMES := ["Captain Vorrik", "Admiral Skarl", "Captain Mirel", "Marshal Draven", "Commander Kael"]

var place: Node3D
var land
var biome := {}
var town_name := "Galehaven"
var fortress_name := "Iron Gale"
var captain_name := "Captain Vorrik"
var world_yaw := 0.0
var kill_y := -28.0
var seen := DisplayServer.get_name() != "headless"

# Key landmark coordinates (world space)
var town_pos := Vector3.ZERO
var hero_spawn := Vector3.ZERO
var hangar_pos := Vector3.ZERO
var hangar_yaw := 0.0
var plane_pad := Vector3.ZERO
var glider_pad := Vector3.ZERO
var balloon_pad := Vector3.ZERO
var town_return_pad := Vector3.ZERO
var belfry_pos := Vector3.ZERO
var belfry_top := Vector3.ZERO
var orin_pos := Vector3.ZERO
var fuel_chest_pos := Vector3.ZERO
var valve_pos := Vector3.ZERO
var engine_bay_pos := Vector3.ZERO

var arch_center := Vector3.ZERO
var arch_entry := Vector3.ZERO
var arch_exit := Vector3.ZERO
var arch_dir := Vector3.FORWARD

var sloop_pos := Vector3.ZERO
var sloop_pad := Vector3.ZERO
var sloop_chest_pos := Vector3.ZERO
var sloop_bird_pad := Vector3.ZERO

var cliff_pos := Vector3.ZERO
var cliff_ledge := Vector3.ZERO
var talia_pos := Vector3.ZERO

var foundry_pos := Vector3.ZERO
var bell_spawn := Vector3.ZERO

var lake_pos := Vector3.ZERO
var lake_surface := 2.0

var forest_pos := Vector3.ZERO
var fire_pos := Vector3.ZERO
var forest_roost_pad := Vector3.ZERO
var creature_path := []
var wind_crest_pos := Vector3.ZERO

var storm_center := Vector3.ZERO
var storm_gates := []

var escort_start := Vector3.ZERO
var escort_end := Vector3.ZERO

var fog_mesa_pos := Vector3.ZERO
var fog_strip_start := Vector3.ZERO
var fog_strip_end := Vector3.ZERO
var fog_pad := Vector3.ZERO
var skipper_pos := Vector3.ZERO
var fog_jet_pad := Vector3.ZERO

var fortress_pos := Vector3.ZERO
var fortress_yaw := 0.0
var fortress_deck_pad := Vector3.ZERO
var fortress_turret_pts := []
var fortress_door_pos := Vector3.ZERO
var fortress_door_yaw := 0.0
var fortress_guard_pts := []
var fortress_wing_center := Vector3.ZERO
var fortress_boss_pos := Vector3.ZERO
var fortress_wing_box := AABB()

var school_ring_pts := []
var thermals := []
var landing_pads := {}  # name -> {"pos": Vector3, "rad": float, "yaw": float}
var loose_props := []
var fire_visual: Node3D
var bell_ground_visual: Node3D
var belfry_bell_visual: Node3D
var deck_lights := []
var storm_bolt_mesh: MeshInstance3D
var wing_streaks := []
var _lighthouse_beam: Node3D
var _wind_t := 0.0
var wing_gust := Vector3.ZERO
var is_flying_cb := Callable()
var fortress_door_open_cb := Callable()


func _rot(v: Vector3) -> Vector3:
	return v.rotated(Vector3.UP, world_yaw)


func build_world(r: RandomNumberGenerator, fly_cb: Callable, door_cb: Callable) -> void:
	is_flying_cb = fly_cb
	fortress_door_open_cb = door_cb
	biome = BIOMES[r.randi() % BIOMES.size()]
	town_name = TOWN_NAMES[r.randi() % TOWN_NAMES.size()]
	fortress_name = FORTRESS_NAMES[r.randi() % FORTRESS_NAMES.size()]
	captain_name = CAPTAIN_NAMES[r.randi() % CAPTAIN_NAMES.size()]
	world_yaw = r.randf() * TAU

	place = Place.new()
	add_child(place)
	place.start(r, {"style": "painted", "theme": ["medieval", "fantasy"]})

	# 1. Terraced Canyon Terrain + Carved Arch Gorge + Alpine Lake
	land = Place.Land.new(place, {"wide": 380.0, "deep": 380.0, "step": 5.0, "kind": "canyon", "high": 32.0, "scale": 78.0, "closed": true})
	# Sample true lowest canyon valley floor at z = 36 and carve a dramatic guaranteed gorge channel!
	var arch_lx := 0.0
	var best_y := 1e9
	for sx in range(-64, 68, 8):
		var sy: float = land.y(float(sx), 36.0)
		if sy < best_y:
			best_y = sy
			arch_lx = float(sx)
	for gz in [64.0, 50.0, 36.0, 22.0, 8.0]:
		land.level(arch_lx, gz, 17.0, 1.5, 16.0)
	var lake_lx := arch_lx * 0.5 + r.randf_range(-14.0, 14.0)
	var lake_lz := r.randf_range(-62.0, -38.0)
	land.level(lake_lx, lake_lz, 28.0, 5.5, 18.0)
	lake_surface = land.lake(lake_lx, lake_lz, 25.0, 3.5, "water")
	# Rotate terrain placement via world_yaw around origin
	place.frame = Transform3D(Basis(Vector3.UP, world_yaw), Vector3.ZERO)
	land.raise(biome.land, 120.0)
	lake_pos = _rot(Vector3(lake_lx, lake_surface, lake_lz))
	kill_y = lake_surface - 24.0

	# Scatter canyon rim trees & rocks (kept light, batched, zero needless canyon-rim trunk colliders!)
	land.scatter(biome.trees, 95, {"tall": Vector2(5.5, 10.5), "woods": 0.55, "above": 16.0, "apart": 6.0, "solid": "none"})
	land.scatter(["rock"], 50, {"tall": Vector2(1.4, 3.8), "solid": "none", "steep": 55.0, "apart": 5.5})

	# Reset frame to world space for sky archipelago landmarks
	place.frame = Transform3D.IDENTITY

	# 2. Compute procedural archipelago coordinates (rotated by world_yaw + jittered per seed!)
	var jx := r.randf_range(-10.0, 10.0)
	var jz := r.randf_range(-10.0, 10.0)
	town_pos = _rot(Vector3(arch_lx - 80.0 + jx, 50.0 + r.randf_range(-2.0, 3.0), 86.0 + jz))
	arch_center = _rot(Vector3(arch_lx, 2.5, 36.0))
	arch_dir = _rot(Vector3(0.0, 0.0, -1.0)).normalized()
	arch_entry = arch_center - arch_dir * 28.0 + Vector3(0, 9.0, 0)
	arch_exit = arch_center + arch_dir * 28.0 + Vector3(0, 9.0, 0)

	sloop_pos = _rot(Vector3(arch_lx + 42.0 + r.randf_range(-8.0, 8.0), 34.0 + r.randf_range(-2.0, 3.0), -8.0 + r.randf_range(-8.0, 8.0)))
	cliff_pos = _rot(Vector3(arch_lx + 96.0 + r.randf_range(-8.0, 8.0), 50.0 + r.randf_range(-2.0, 3.0), 56.0 + r.randf_range(-8.0, 8.0)))
	foundry_pos = _rot(Vector3(arch_lx - 118.0 + r.randf_range(-8.0, 8.0), 52.0 + r.randf_range(-2.0, 3.0), 12.0 + r.randf_range(-8.0, 8.0)))
	forest_pos = _rot(Vector3(arch_lx - 48.0 + r.randf_range(-8.0, 8.0), 60.0 + r.randf_range(-2.0, 3.0), -84.0 + r.randf_range(-8.0, 8.0)))
	storm_center = _rot(Vector3(arch_lx + 76.0 + r.randf_range(-8.0, 8.0), 74.0 + r.randf_range(-2.0, 3.0), -86.0 + r.randf_range(-8.0, 8.0)))
	fog_mesa_pos = _rot(Vector3(arch_lx - 102.0 + r.randf_range(-6.0, 6.0), 58.0 + r.randf_range(-2.0, 3.0), -110.0 + r.randf_range(-6.0, 6.0)))
	fortress_pos = _rot(Vector3(arch_lx + 12.0 + r.randf_range(-14.0, 14.0), 86.0 + r.randf_range(-3.0, 4.0), -142.0 + r.randf_range(-8.0, 8.0)))
	fortress_yaw = world_yaw + r.randf_range(-0.35, 0.35)

	# 3. Build every handcrafted landmark
	var island_mat: Material = land.material(biome.land, 120.0)
	_build_canyon_arch()
	_build_flying_town(r, island_mat)
	_build_sky_sloop(r)
	_build_cliff_spire(r, island_mat)
	_build_foundry_islet(r, island_mat)
	_build_floating_forest(r, island_mat)
	_build_thunderhead_storm(r)
	_build_fog_mesa(r, island_mat)
	_build_sky_fortress(r)
	_build_school_rings_and_thermals()
	_build_ambient_clouds(r)
	_build_sky_spot_graph()

	place.done()


var _cloud_entry := {}


func _add_cloud_collar(center: Vector3, rad: float, _r: RandomNumberGenerator) -> void:
	if not seen:
		return
	if _cloud_entry.is_empty():
		var found := Lib.find("cloud/stylized_cloud_5002a16c")
		if found.is_empty():
			return
		_cloud_entry = found[0]
	var q: RandomNumberGenerator = place.q
	for i in 5:
		var a := TAU * i / 5.0 + q.randf() * 0.4
		var p := center + Vector3(cos(a) * rad * 0.72, -rad * 0.62 - q.randf_range(0.5, 2.5), sin(a) * rad * 0.72)
		place.prop(_cloud_entry, p, a, rad * 0.54, "none")


func _build_canyon_arch() -> void:
	# Colossal sculpted natural stone arch spanning the carved canyon gorge (24m wide x 20m clear height!)
	var right := arch_dir.cross(Vector3.UP).normalized()
	var ayaw := atan2(-arch_dir.x, -arch_dir.z)
	var span := 17.5
	var top_h := 22.0
	# Massive stepped rock buttresses grounded deep into the canyon floor
	for s in [-1.0, 1.0]:
		var foot: Vector3 = arch_center + right * s * (span + 1.5) - Vector3(0, 6.0, 0)
		place.box(foot, Vector3(11.0, 20.0, 13.0), biome.rock, ayaw)
		place.box(foot + right * s * 3.5 + Vector3(0, 4.0, 0), Vector3(9.0, 22.0, 11.0), biome.rock, ayaw)
	# Continuous overlapping vaulted stone arch blocks (zero gaps!)
	var segs := 14
	for i in segs:
		var a0 := lerpf(0.06 * PI, 0.94 * PI, float(i) / segs)
		var a1 := lerpf(0.06 * PI, 0.94 * PI, float(i + 1) / segs)
		var p0 := arch_center + right * cos(a0) * span + Vector3(0, sin(a0) * top_h + 2.0, 0)
		var p1 := arch_center + right * cos(a1) * span + Vector3(0, sin(a1) * top_h + 2.0, 0)
		var mid := (p0 + p1) * 0.5
		var ext := (p1 - p0).normalized() * 1.2
		place.beam(p0 - ext, p1 + ext, 10.5, 5.2, biome.rock, true)
	# Twin flaming stone watch-braziers crowning the arch crest
	for s in [-1.0, 1.0]:
		var crest: Vector3 = arch_center + right * s * 6.5 + Vector3(0, top_h + 4.4, 0)
		place.pillar(crest - Vector3(0, 0.8, 0), 3.6, 1.1, "castle wall", 8)
		place.flame(crest + Vector3(0, 3.0, 0), 1.6)


func _build_flying_town(r: RandomNumberGenerator, island_mat: Material) -> void:
	var rad := 28.0
	land.float_island(town_pos, rad, island_mat, 0.95)
	_add_cloud_collar(town_pos, rad, r)

	var to_arch := arch_entry - town_pos
	var town_yaw := atan2(-to_arch.x, -to_arch.z)
	place.frame = Transform3D(Basis(Vector3.UP, town_yaw), town_pos)

	# Cobblestone town plaza with warm timber compass inlay & aerodrome launch pier (-z)
	place.box(Vector3(0, -0.35, 0), Vector3(32.0, 0.5, 32.0), "cobblestones")
	place.box(Vector3(0, 0.14, -4.5), Vector3(9.0, 0.06, 9.0), biome.timber, PI / 4.0, "b", false)
	place.box(Vector3(0, -0.25, -21.0), Vector3(8.5, 0.45, 16.0), biome.timber)
	# Flight School timber portal archway framing the pier entrance
	for s in [-1.0, 1.0]:
		place.pillar(Vector3(s * 4.1, 0.2, -13.5), 4.6, 0.5, biome.timber, 8)
		place.railing([Vector3(s * 4.0, 0.2, -14.0), Vector3(s * 4.0, 0.2, -28.0)], biome.timber)
		place.pillar(Vector3(s * 4.0, 0.2, -28.0), 3.0, 0.35, biome.timber, 8)
		place.flame(Vector3(s * 4.0, 3.3, -28.0), 0.7)
	place.beam(Vector3(-4.4, 4.7, -13.5), Vector3(4.4, 4.7, -13.5), 0.55, 0.55, biome.timber, false)
	place.box(Vector3(0, 0.0, -29.0), Vector3(8.0, 0.3, 1.4), place.glow(Color(1.0, 0.75, 0.24), 1.2))

	# Open-Air Aerodrome Craft Hangar Pavilion on the West side (-x) — ZERO dead-end walls!
	var hx := -11.5
	var hz := 2.5
	place.box(Vector3(hx, -0.2, hz), Vector3(11.5, 0.35, 11.0), "stone paving")
	for px in [hx - 5.2, hx + 5.2]:
		for pz in [hz - 5.0, hz + 5.0]:
			place.pillar(Vector3(px, 0.15, pz), 5.2, 0.55, biome.timber, 8)
	# Only a short South back wall behind the workshop loft; East & North sides wide open to Plaza & Balloon!
	place.wall(Vector3(hx - 5.2, 0.15, hz + 5.0), Vector3(hx + 5.2, 0.15, hz + 5.0), 5.2, 0.38, {"right": biome.town_wall, "left": biome.timber, "trim": biome.timber})
	place.roof(Rect2(hx - 5.8, hz - 5.5, 11.6, 11.0), 5.35, "gable", biome.roof, biome.town_wall)
	# Workshop loft & wide timber stairs on South side of Hangar
	place.box(Vector3(hx - 2.6, 2.5, hz + 2.8), Vector3(4.8, 0.28, 3.8), biome.timber)
	place.stairs(Vector3(hx + 3.2, 0.15, hz + 2.8), Vector3(hx - 0.1, 2.78, hz + 2.8), 1.8, biome.timber)
	place.ladder(Vector3(hx - 2.6, 0.15, hz + 0.8), 2.55, Vector3(0, 0, -1))
	place.prop("fantasy_props_megakit/workbench", Vector3(hx - 3.6, 0.15, hz - 3.8), 0.0, 1.0, "none")
	place.ceiling_lamp(Vector3(hx, 5.1, hz), Color(1.0, 0.86, 0.62), 2.4, 14.0)

	# Open-Top Sky Belfry Tower on the East side (+x) so the Hot-Air Balloon lowers the Bell straight into the cradle!
	var bx := 13.5
	var bz := 4.0
	place.box(Vector3(bx, 0.0, bz), Vector3(6.8, 8.6, 6.8), "castle wall")
	for cx in [-2.8, 2.8]:
		for cz in [-2.8, 2.8]:
			place.pillar(Vector3(bx + cx, 8.6, bz + cz), 3.6, 0.7, biome.timber, 8)
	# Open perimeter crown beams (open sky overhead!) + glowing golden bell cradle
	place.beam(Vector3(bx - 2.8, 12.1, bz - 2.8), Vector3(bx + 2.8, 12.1, bz - 2.8), 0.35, 0.35, biome.timber, false)
	place.beam(Vector3(bx - 2.8, 12.1, bz + 2.8), Vector3(bx + 2.8, 12.1, bz + 2.8), 0.35, 0.35, biome.timber, false)
	place.beam(Vector3(bx - 2.8, 12.1, bz - 2.8), Vector3(bx - 2.8, 12.1, bz + 2.8), 0.35, 0.35, biome.timber, false)
	place.beam(Vector3(bx + 2.8, 12.1, bz - 2.8), Vector3(bx + 2.8, 12.1, bz + 2.8), 0.35, 0.35, biome.timber, false)

	# Town Windmills, Cottages, Lantern Posts, Pennants & Trees for rich published-game skyline
	var wm_id := "windmill/low_poly_stylised_windmill_dd0d65a5" if r.randf() < 0.5 else "windmill/windmill_0727beb9"
	place.prop(wm_id, Vector3(12.5, 0.1, -11.5), -0.6, 12.5, "box")
	place.prop("house/handpainted_house_2_8a5a4ae7", Vector3(4.5, 0.1, 14.2), PI, 6.8, "box")
	place.prop("house/handpainted_house_2_8a5a4ae7", Vector3(-11.0, 0.1, 14.2), PI * 0.88, 6.2, "box")
	for lp in [Vector3(-6.2, 0.15, -13.5), Vector3(6.8, 0.15, -13.5), Vector3(8.5, 0.15, 2.0), Vector3(-4.5, 0.15, 10.5)]:
		place.lamp_post(lp, 3.6, Color(1.0, 0.82, 0.46), false)
	# Overhead colorful sky-frontier bunting flags strung across the plaza
	var flag_cols := [Color(0.92, 0.28, 0.22), Color(0.98, 0.78, 0.2), Color(0.24, 0.64, 0.88)]
	for i in 5:
		var t := float(i + 1) / 6.0
		var bp := Vector3(-6.2, 3.6, -13.5).lerp(Vector3(6.8, 3.6, -13.5), t) - Vector3(0, sin(t * PI) * 0.55, 0)
		place.box(bp, Vector3(0.55, 0.65, 0.08), place.glow(flag_cols[i % 3], 0.4), 0.0, "", false)
	# Glowing golden cradle beacon inside Belfry Tower while awaiting the Bronze Bell
	place.box(Vector3(bx, 8.7, bz), Vector3(2.4, 0.22, 2.4), place.glow(Color(1.0, 0.78, 0.22), 2.2), 0.0, "", false)
	for tpos in [Vector3(18.5, -0.1, -4.0), Vector3(18.0, -0.1, 11.0), Vector3(-18.5, -0.1, 10.5), Vector3(-2.5, -0.1, 18.0)]:
		place.prop(biome.trees[int(absf(tpos.x)) % biome.trees.size()], tpos, r.randf() * TAU, 6.5, "trunk")
	# Balloon mooring pier flush with Northwest plaza (wide continuous floor, zero dropoff!)
	place.box(Vector3(-11.5, -0.2, -9.5), Vector3(10.0, 0.4, 10.0), biome.timber)

	# Record exact world coordinates of every Flying Town interactive spot (all safe & clear of cliff edges!)
	var xf: Transform3D = place.frame
	hero_spawn = xf * Vector3(0.0, 0.25, -4.5)
	orin_pos = xf * Vector3(6.8, 0.2, -9.5)
	glider_pad = xf * Vector3(0.0, 0.22, -23.5)
	plane_pad = xf * Vector3(hx - 1.2, 0.2, hz - 1.2)
	engine_bay_pos = xf * Vector3(hx + 3.2, 0.2, hz - 1.5)
	fuel_chest_pos = xf * Vector3(hx - 2.6, 2.8, hz + 2.8)
	valve_pos = xf * Vector3(hx + 2.8, 0.2, hz - 4.4)
	balloon_pad = xf * Vector3(-11.5, 0.25, -9.5)
	town_return_pad = xf * Vector3(2.0, 0.22, -4.0)
	belfry_pos = xf * Vector3(bx, 0.2, bz)
	belfry_top = xf * Vector3(bx, 10.6, bz)
	hangar_pos = xf * Vector3(hx, 0.2, hz)
	hangar_yaw = town_yaw

	landing_pads["town"] = {"pos": town_return_pad, "rad": 15.0, "yaw": town_yaw}
	landing_pads["town_balloon"] = {"pos": balloon_pad, "rad": 11.0, "yaw": town_yaw}

	# Clean unobstructed ground walk spots inside Flying Town (open ONLY when on foot!)
	var on_foot := func() -> bool: return not is_flying_cb.call()
	place.spot("town_center", Vector3(0.0, 0.2, -4.5), 3.0)
	place.spot("town_orin", Vector3(6.8, 0.2, -9.5), 2.2)
	place.spot("town_ramp", Vector3(0.0, 0.2, -15.5), 2.5)
	place.spot("town_glider", Vector3(0.0, 0.2, -23.5), 2.5)
	place.spot("town_engine", Vector3(hx + 3.2, 0.2, hz - 1.5), 2.4)
	place.spot("town_valve", Vector3(hx + 2.8, 0.2, hz - 4.4), 2.2)
	place.spot("town_stairs_foot", Vector3(hx + 3.8, 0.2, hz + 2.8), 1.8)
	place.spot("town_loft", Vector3(hx - 2.2, 2.8, hz + 2.8), 2.2)
	place.spot("town_balloon", Vector3(-11.5, 0.25, -9.5), 3.0)
	place.spot("town_return", Vector3(2.0, 0.22, -4.0), 3.0)
	place.road("town_center", "town_orin", "walk", on_foot)
	place.road("town_center", "town_ramp", "walk", on_foot)
	place.road("town_orin", "town_return", "walk", on_foot)
	place.road("town_ramp", "town_glider", "walk", on_foot)
	place.road("town_ramp", "town_return", "walk", on_foot)
	place.road("town_center", "town_engine", "walk", on_foot)
	place.road("town_return", "town_center", "walk", on_foot)
	place.road("town_engine", "town_valve", "walk", on_foot)
	place.road("town_engine", "town_stairs_foot", "walk", on_foot)
	place.road("town_stairs_foot", "town_loft", "walk", on_foot)
	place.road("town_valve", "town_balloon", "walk", on_foot)
	place.road("town_center", "town_balloon", "walk", on_foot)
	place.road("town_ramp", "town_balloon", "walk", on_foot)

	# Loose RigidBody3D crates & barrels around town apron/hangar
	for off in [Vector3(-2.5, 0.3, -9.0), Vector3(-6.0, 0.3, -4.5), Vector3(-9.5, 0.3, -2.5), Vector3(2.2, 0.3, -12.5)]:
		var p_id := "dungeon_remastered/barrel_large" if off.x < -5.0 else "medieval_hexagon/crate_a_small"
		loose_props.append(Actors.spawn_loose_prop(self, xf * off, p_id, 0.95, 11.0))

	# Hidden bell inside belfry (shown once Bell is delivered!)
	if seen:
		belfry_bell_visual = Lib.make("bell/bell_528a4d85", 2.4)
		belfry_bell_visual.position = belfry_top - Vector3(0, 1.3, 0)
		belfry_bell_visual.visible = false
		add_child(belfry_bell_visual)

	place.frame = Transform3D.IDENTITY


func _build_sky_sloop(r: RandomNumberGenerator) -> void:
	var sloop_yaw := world_yaw + 0.5
	place.frame = Transform3D(Basis(Vector3.UP, sloop_yaw), sloop_pos)
	# Wide solid sky-sloop flight deck + painted ship hull below + striped lift canopy above
	place.box(Vector3(0, -1.6, 0), Vector3(11.0, 1.8, 16.0), biome.timber)
	for s in [-1.0, 1.0]:
		place.railing([Vector3(s * 5.2, 0.2, -7.2), Vector3(s * 5.2, 0.2, 7.2)], biome.timber)
		place.flame(Vector3(s * 4.8, 1.4, 6.8), 0.7)
	# Glowing landing H-mark on aft deck
	place.box(Vector3(0, 0.16, 2.2), Vector3(6.0, 0.08, 6.0), place.glow(Color(0.32, 0.94, 0.62), 1.1), 0.0, "", false)
	if seen:
		var hull := Lib.make("ship/ship_b62e67c3", 6.2)
		hull.position = Vector3(0, -5.2, 0)
		hull.rotation.y = sloop_yaw
		hull.position = sloop_pos + Vector3(0, -5.0, 0)
		add_child(hull)
		# Small striped balloon canopy suspended on 4 mast cables above the foremast
		var canopy := Lib.make("hot_air_balloon/balloon_7dab0b93", 9.0)
		canopy.position = sloop_pos + Vector3(0, 10.5, 0)
		add_child(canopy)
		for cx in [-4.0, 4.0]:
			for cz in [-4.5, 4.5]:
				place.beam(Vector3(cx, 0.2, cz), Vector3(cx * 0.4, 10.8, cz * 0.4), 0.12, 0.12, biome.timber, false)

	var xf: Transform3D = place.frame
	sloop_pad = xf * Vector3(0.0, 0.24, 2.2)
	sloop_chest_pos = xf * Vector3(0.0, 0.22, -2.5)
	sloop_bird_pad = xf * Vector3(0.0, 0.24, -5.8)
	landing_pads["sloop"] = {"pos": sloop_pad, "rad": 9.5, "yaw": sloop_yaw}

	var on_foot := func() -> bool: return not is_flying_cb.call()
	place.spot("sloop_pad", Vector3(0, 0.24, 2.2), 2.5)
	place.spot("sloop_chest", Vector3(0, 0.24, -2.5), 2.0)
	place.spot("sloop_bird", Vector3(0, 0.24, -5.8), 2.2)
	place.road("sloop_pad", "sloop_chest", "walk", on_foot)
	place.road("sloop_chest", "sloop_bird", "walk", on_foot)

	for off in [Vector3(-2.6, 0.3, -0.5), Vector3(2.6, 0.3, -0.5)]:
		loose_props.append(Actors.spawn_loose_prop(self, xf * off, "dungeon_remastered/barrel_small", 0.8, 9.0))
	place.frame = Transform3D.IDENTITY


func _build_cliff_spire(r: RandomNumberGenerator, island_mat: Material) -> void:
	land.float_island(cliff_pos, 10.5, island_mat, 2.4)
	_add_cloud_collar(cliff_pos, 10.0, r)
	var to_town := town_pos - cliff_pos
	var cy := atan2(-to_town.x, -to_town.z)
	place.frame = Transform3D(Basis(Vector3.UP, cy), cliff_pos)
	place.box(Vector3(0, -0.15, -3.0), Vector3(7.6, 0.35, 7.6), biome.timber)
	for s in [-1.0, 1.0]:
		place.pillar(Vector3(s * 3.5, 0.2, -6.5), 1.4, 0.25, biome.timber, 6)
	# Pulsing crimson rescue flare brazier visible from across the canyon!
	place.pillar(Vector3(3.2, 0.2, -5.5), 1.8, 0.5, "castle wall", 8)
	place.flame(Vector3(3.2, 2.2, -5.5), 1.8)
	place.box(Vector3(3.2, 2.4, -5.5), Vector3(0.6, 12.0, 0.6), place.glow(Color(1.0, 0.22, 0.16), 2.2), 0.0, "", false)
	var xf: Transform3D = place.frame
	cliff_ledge = xf * Vector3(0.0, 0.3, -3.0)
	talia_pos = xf * Vector3(0.0, 0.25, -4.5)
	landing_pads["cliff"] = {"pos": cliff_ledge, "rad": 9.5, "yaw": cy}
	place.frame = Transform3D.IDENTITY


func _build_foundry_islet(r: RandomNumberGenerator, island_mat: Material) -> void:
	land.float_island(foundry_pos, 13.0, island_mat, 1.0)
	_add_cloud_collar(foundry_pos, 12.5, r)
	place.frame = Transform3D(Basis(Vector3.UP, world_yaw), foundry_pos)
	place.box(Vector3(0, -0.2, 0), Vector3(12.0, 0.4, 12.0), "stone paving")
	# Timber cradle & forge embers
	place.box(Vector3(0, 0.2, 0), Vector3(3.6, 0.6, 3.6), biome.timber)
	place.pillar(Vector3(-4.5, 0.2, -3.5), 4.5, 0.6, biome.timber, 8)
	place.flame(Vector3(-4.5, 4.9, -3.5), 1.0)
	var xf: Transform3D = place.frame
	bell_spawn = xf * Vector3(0.0, 0.85, 0.0)
	if seen:
		bell_ground_visual = Lib.make("bell/bell_528a4d85", 2.6)
		bell_ground_visual.position = bell_spawn
		add_child(bell_ground_visual)
	for off in [Vector3(3.5, 0.3, 2.5), Vector3(-3.5, 0.3, 2.5)]:
		loose_props.append(Actors.spawn_loose_prop(self, xf * off, "medieval_hexagon/crate_a_small", 0.9, 12.0))
	place.frame = Transform3D.IDENTITY


func _build_floating_forest(r: RandomNumberGenerator, island_mat: Material) -> void:
	# Main forested cloud island + 2 scenic satellite islets
	land.float_island(forest_pos, 22.0, island_mat, 1.05)
	_add_cloud_collar(forest_pos, 21.0, r)
	var sat1 := forest_pos + _rot(Vector3(24.0, 4.0, 12.0))
	var sat2 := forest_pos + _rot(Vector3(-22.0, -3.0, 16.0))
	land.float_island(sat1, 10.0, island_mat, 1.2)
	land.float_island(sat2, 9.5, island_mat, 1.1)

	place.frame = Transform3D(Basis(Vector3.UP, world_yaw), forest_pos)
	# Timber Fire Watchtower in the center of the forest
	place.box(Vector3(0, 0.0, -3.0), Vector3(5.6, 7.5, 5.6), biome.timber)
	place.roof(Rect2(-3.2, -6.2, 6.4, 6.4), 7.5, "hip", biome.roof, biome.timber)
	# Dense hand-painted floating forest trees around the outer rim (keeping Watchtower fire & South Roost wide open!)
	for i in 14:
		var a := TAU * i / 14.0
		var dist := r.randf_range(13.5, 19.0)
		var pt := Vector3(cos(a) * dist, -0.1, sin(a) * dist)
		if pt.distance_to(Vector3(0, 0, 12.0)) < 9.0 or pt.distance_to(Vector3(0, 0, -3.0)) < 11.5:
			continue
		place.prop(biome.trees[i % biome.trees.size()], pt, r.randf() * TAU, r.randf_range(6.5, 10.5), "none")
	# Roost pad for Dragon / Bird on South clearing
	place.box(Vector3(0, -0.1, 12.0), Vector3(9.0, 0.4, 9.0), "stone paving")
	var xf: Transform3D = place.frame
	fire_pos = xf * Vector3(0.0, 6.5, -3.0)
	forest_roost_pad = xf * Vector3(0.0, 0.35, 12.0)
	landing_pads["forest"] = {"pos": forest_roost_pad, "rad": 11.0, "yaw": world_yaw}

	# Blazing fire visual over the watchtower (extinguished in Task 7!)
	if seen:
		fire_visual = Node3D.new()
		fire_visual.position = fire_pos
		var fm := Actors._make_glow_mat(Color(1.0, 0.44, 0.08), 3.4, 0.9)
		var sm := Actors._make_glow_mat(Color(0.18, 0.16, 0.16), 0.3, 0.65)
		for i in 5:
			var cone := MeshInstance3D.new()
			var cm := CylinderMesh.new()
			cm.top_radius = 0.2
			cm.bottom_radius = 1.6
			cm.height = 5.5 + (i % 3) * 1.4
			cone.mesh = cm
			cone.position = Vector3(cos(i * 1.3) * 1.6, 2.2, sin(i * 1.3) * 1.6)
			cone.material_override = fm
			fire_visual.add_child(cone)
		for j in 3:
			var puff := MeshInstance3D.new()
			var sp := SphereMesh.new()
			sp.radius = 2.6 + j * 0.9
			puff.mesh = sp
			puff.position = Vector3(0, 7.5 + j * 3.8, 0)
			puff.material_override = sm
			fire_visual.add_child(puff)
		add_child(fire_visual)

	# Scenic Cloud Whale glide path leading from Forest to Wind Crest sanctuary!
	creature_path = [
		forest_pos + _rot(Vector3(6.0, 14.0, -14.0)),
		forest_pos + _rot(Vector3(44.0, 18.0, -24.0)),
		forest_pos + _rot(Vector3(78.0, 22.0, -6.0)),
		forest_pos + _rot(Vector3(94.0, 16.0, 18.0)),
	]
	wind_crest_pos = creature_path[-1]
	# Scenic floating rock arches/pillars along whale route
	for k in [1, 2]:
		var wp: Vector3 = creature_path[k]
		land.float_island(wp - Vector3(0, 12.0, 0), 7.5, island_mat, 1.5)
	place.frame = Transform3D.IDENTITY


func _build_thunderhead_storm(_r: RandomNumberGenerator) -> void:
	# Dramatic swirling dark storm cloud anvil + 6 glowing Storm Pylon gates
	if seen:
		var q: RandomNumberGenerator = place.q
		var storm_mat := StandardMaterial3D.new()
		storm_mat.albedo_color = Color(0.26, 0.28, 0.42)
		storm_mat.roughness = 0.95
		for i in 5:
			var a := TAU * i / 5.0
			var c := MeshInstance3D.new()
			var sp := SphereMesh.new()
			sp.radius = q.randf_range(13.0, 18.0)
			c.mesh = sp
			c.scale = Vector3(1.5, 0.7, 1.4)
			c.position = storm_center + Vector3(cos(a) * 16.0, q.randf_range(-4.0, 7.0), sin(a) * 16.0)
			c.material_override = storm_mat
			c.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(c)
		storm_bolt_mesh = MeshInstance3D.new()
		var bm := CylinderMesh.new()
		bm.top_radius = 0.35
		bm.bottom_radius = 0.7
		bm.height = 42.0
		storm_bolt_mesh.mesh = bm
		storm_bolt_mesh.position = storm_center - Vector3(0, 16.0, 0)
		storm_bolt_mesh.material_override = Actors._make_glow_mat(Color(0.68, 0.85, 1.0), 6.0)
		storm_bolt_mesh.visible = false
		add_child(storm_bolt_mesh)

	storm_gates.clear()
	var circuit_r := 44.0
	for i in 6:
		var a := world_yaw + TAU * float(i) / 6.0
		var y_off := sin(float(i) * 1.1) * 7.5
		storm_gates.append(storm_center + Vector3(cos(a) * circuit_r, y_off, sin(a) * circuit_r))
	# Escort corridor runs cleanly across the sky toward the Fog Mesa approach (leaving a crisp runway approach!)
	escort_start = storm_center + _rot(Vector3(-36.0, -4.0, -4.0))
	escort_end = fog_mesa_pos + _rot(Vector3(58.0, 14.0, 16.0))


func _build_fog_mesa(r: RandomNumberGenerator, island_mat: Material) -> void:
	land.float_island(fog_mesa_pos, 26.0, island_mat, 0.85)
	_add_cloud_collar(fog_mesa_pos, 25.0, r)
	var strip_yaw := atan2(-(fog_mesa_pos.x - escort_start.x), -(fog_mesa_pos.z - escort_start.z))
	place.frame = Transform3D(Basis(Vector3.UP, strip_yaw), fog_mesa_pos)
	# Paved beacon airstrip tarmac
	place.box(Vector3(0, -0.2, 0), Vector3(13.0, 0.45, 42.0), "stone paving")
	place.box(Vector3(0, 0.26, 0), Vector3(0.6, 0.04, 36.0), place.glow(Color(1.0, 0.92, 0.55), 1.4), 0.0, "", false)
	# Twin rows of bright pulsing amber/emerald runway landing beacons!
	for i in 6:
		var z := -16.0 + i * 6.4
		var col := Color(0.28, 1.0, 0.52) if i >= 4 else Color(1.0, 0.68, 0.16)
		for s in [-1.0, 1.0]:
			place.pillar(Vector3(s * 6.2, 0.2, z), 1.6, 0.35, "rusty metal", 8)
			place.box(Vector3(s * 6.2, 1.85, z), Vector3(0.65, 0.65, 0.65), place.glow(col, 3.6), 0.0, "", false)
	# Tall painted Lighthouse beside the airstrip
	place.prop("lighthouse/light_house_469cc00c", Vector3(10.5, 0.0, -14.0), 0.0, 20.0, "box")

	var xf: Transform3D = place.frame
	fog_strip_start = xf * Vector3(0.0, 5.0, 24.0)
	fog_strip_end = xf * Vector3(0.0, 0.35, -8.0)
	fog_pad = xf * Vector3(0.0, 0.3, -2.0)
	skipper_pos = xf * Vector3(5.0, 0.3, -6.5)
	fog_jet_pad = xf * Vector3(-4.5, 0.3, -12.0)
	landing_pads["fog"] = {"pos": fog_pad, "rad": 14.0, "yaw": strip_yaw}

	var on_foot := func() -> bool: return not is_flying_cb.call()
	place.spot("fog_pad", Vector3(0, 0.3, -2.0), 3.0)
	place.spot("fog_skipper", Vector3(5.0, 0.3, -6.5), 2.2)
	place.spot("fog_jet", Vector3(-4.5, 0.3, -12.0), 2.5)
	place.road("fog_pad", "fog_skipper", "walk", on_foot)
	place.road("fog_skipper", "fog_jet", "walk", on_foot)
	place.road("fog_pad", "fog_jet", "walk", on_foot)

	# Local mist veil & rotating lighthouse beam
	if seen:
		var mist_m := Actors._make_glow_mat(Color(0.84, 0.9, 0.94), 0.25, 0.22)
		for i in 4:
			var a := TAU * i / 4.0
			var mc := MeshInstance3D.new()
			var sp := SphereMesh.new()
			sp.radius = 14.0
			mc.mesh = sp
			mc.scale = Vector3(1.6, 0.42, 1.6)
			mc.position = fog_mesa_pos + Vector3(cos(a) * 18.0, 4.5, sin(a) * 18.0)
			mc.material_override = mist_m
			mc.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(mc)
		_lighthouse_beam = Node3D.new()
		_lighthouse_beam.position = xf * Vector3(10.5, 18.5, -14.0)
		var beam_m := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.5
		cm.bottom_radius = 4.2
		cm.height = 46.0
		beam_m.mesh = cm
		beam_m.rotation.x = PI / 2
		beam_m.position = Vector3(0, 0, -23.0)
		beam_m.material_override = Actors._make_glow_mat(Color(1.0, 0.92, 0.52), 1.8, 0.2)
		_lighthouse_beam.add_child(beam_m)
		add_child(_lighthouse_beam)
	place.frame = Transform3D.IDENTITY


func _build_sky_fortress(r: RandomNumberGenerator) -> void:
	place.frame = Transform3D(Basis(Vector3.UP, fortress_yaw), fortress_pos)
	var hull_mat := "metal #3d4652"
	var trim_mat := "metal #b88b3a"
	var deck_mat := "metal grate #4d5560"

	# 1. Aft Flight Deck (land here once 3 flak guns are silenced!)
	place.box(Vector3(0, -1.6, 16.0), Vector3(22.0, 1.8, 22.0), deck_mat)
	place.box(Vector3(0, -4.6, 8.0), Vector3(18.0, 3.0, 38.0), hull_mat)
	for s in [-1.0, 1.0]:
		place.railing([Vector3(s * 10.6, 0.2, 6.0), Vector3(s * 10.6, 0.2, 26.0)], trim_mat)

	# 2. Central Armored Bulkhead Hall (run through on foot & unlock blast door!)
	place.box(Vector3(0, -0.2, -2.0), Vector3(14.0, 0.4, 16.0), deck_mat)
	place.wall(Vector3(-6.8, 0.2, -9.8), Vector3(-6.8, 0.2, 5.8), 5.6, 0.55, {"right": hull_mat, "left": hull_mat, "trim": trim_mat})
	place.wall(Vector3(6.8, 0.2, -9.8), Vector3(6.8, 0.2, 5.8), 5.6, 0.55, {"right": hull_mat, "left": hull_mat, "trim": trim_mat})
	# Front & Back Bulkhead walls with wide doorway openings!
	place.wall(Vector3(-6.8, 0.2, 5.8), Vector3(6.8, 0.2, 5.8), 5.6, 0.55, {"right": hull_mat, "left": hull_mat, "trim": trim_mat}, [{"at": 6.8, "wide": 3.4, "high": 3.6}])
	place.wall(Vector3(-6.8, 0.2, -9.8), Vector3(6.8, 0.2, -9.8), 5.6, 0.55, {"right": hull_mat, "left": hull_mat, "trim": trim_mat}, [{"at": 6.8, "wide": 3.2, "high": 3.4}])
	place.box(Vector3(0, 5.7, -2.0), Vector3(14.6, 0.5, 16.4), hull_mat)
	# Interior brass rib frames & glowing amber warning trim inside Fortress Bulkhead Hall
	for hz_rib in [-7.0, -2.0, 3.0]:
		for sx in [-6.3, 6.3]:
			place.pillar(Vector3(sx, 0.2, hz_rib), 5.3, 0.45, trim_mat, 6)
		place.beam(Vector3(-6.3, 5.2, hz_rib), Vector3(6.3, 5.2, hz_rib), 0.4, 0.45, trim_mat, false)
	for sx in [-6.35, 6.35]:
		place.box(Vector3(sx, 1.1, -2.0), Vector3(0.08, 0.16, 13.0), place.glow(Color(1.0, 0.48, 0.16), 1.6), 0.0, "", false)
	place.ceiling_lamp(Vector3(0, 5.5, 1.0), Color(1.0, 0.72, 0.42), 2.5, 14.0)
	place.ceiling_lamp(Vector3(0, 5.5, -5.0), Color(1.0, 0.52, 0.32), 2.5, 14.0)

	# 3. Colossal Exposed Windswept Star-Wing extending forward (-z) for the Captain Duel!
	place.box(Vector3(0, -0.4, -26.0), Vector3(30.0, 0.65, 32.0), deck_mat)
	# Wing structural brass spars, crimson corsair banners & perimeter curbs
	for x in [-14.6, 14.6]:
		place.box(Vector3(x, 0.25, -26.0), Vector3(0.6, 0.5, 31.0), trim_mat)
		for bz in [-16.0, -26.0, -36.0]:
			place.pillar(Vector3(x, 0.75, bz), 4.4, 0.28, trim_mat, 6)
			place.box(Vector3(x * 0.96, 3.3, bz), Vector3(0.12, 2.2, 1.3), place.glow(Color(0.86, 0.16, 0.14), 0.7), 0.0, "", false)
	place.box(Vector3(0, 0.25, -41.6), Vector3(30.0, 0.5, 0.6), trim_mat)
	# Twin brass-ringed centerline deck stripes for visual depth
	place.box(Vector3(0, 0.26, -26.0), Vector3(1.8, 0.04, 28.0), trim_mat, 0.0, "b", false)
	# Aft glowing brass flight deck centerline
	place.box(Vector3(0, 0.22, 16.0), Vector3(1.2, 0.05, 16.0), trim_mat, 0.0, "b", false)
	# Twin Giant Armored Dirigible Gasbags suspended overhead!
	if seen:
		var iron_bag := StandardMaterial3D.new()
		iron_bag.albedo_color = Color(0.24, 0.27, 0.34)
		iron_bag.metallic = 0.55
		iron_bag.roughness = 0.48
		var brass_band := StandardMaterial3D.new()
		brass_band.albedo_color = Color(0.84, 0.64, 0.26)
		brass_band.metallic = 0.75
		brass_band.roughness = 0.32
		for s in [-1.0, 1.0]:
			var bag := MeshInstance3D.new()
			var cm := CapsuleMesh.new()
			cm.radius = 6.4
			cm.height = 46.0
			bag.mesh = cm
			bag.rotation.x = PI / 2
			bag.position = place.frame * Vector3(s * 12.5, 15.5, -4.0)
			bag.rotation.y = fortress_yaw
			bag.material_override = iron_bag
			add_child(bag)
			place.beam(Vector3(s * 9.5, 5.5, 2.0), Vector3(s * 12.0, 11.0, 2.0), 0.7, 0.7, trim_mat, false)
			place.beam(Vector3(s * 9.5, 5.5, -10.0), Vector3(s * 12.0, 11.0, -10.0), 0.7, 0.7, trim_mat, false)
		# Flight deck landing lights (switch from red to emerald when guns silenced!)
		deck_lights.clear()
		for i in 4:
			for s in [-1.0, 1.0]:
				var lt := MeshInstance3D.new()
				var bx := BoxMesh.new()
				bx.size = Vector3(0.8, 0.8, 0.8)
				lt.mesh = bx
				lt.position = place.frame * Vector3(s * 9.4, 0.6, 9.0 + i * 5.0)
				lt.material_override = Actors._make_glow_mat(Color(1.0, 0.18, 0.12), 3.2)
				add_child(lt)
				deck_lights.append(lt)
		# Visible crosswind streaks on the Wing!
		wing_streaks.clear()
		var q: RandomNumberGenerator = place.q
		var ws_mat := Actors._make_glow_mat(Color(0.88, 0.96, 1.0), 1.4, 0.38)
		for i in 12:
			var st := MeshInstance3D.new()
			var bx := BoxMesh.new()
			bx.size = Vector3(4.5, 0.08, 0.08)
			st.mesh = bx
			st.position = place.frame * Vector3(q.randf_range(-13.0, 13.0), q.randf_range(0.6, 3.4), q.randf_range(-38.0, -13.0))
			st.rotation.y = fortress_yaw
			st.material_override = ws_mat
			st.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(st)
			wing_streaks.append(st)

	var xf: Transform3D = place.frame
	fortress_deck_pad = xf * Vector3(0.0, 0.25, 16.0)
	fortress_turret_pts = [
		xf * Vector3(-12.2, 3.6, 14.0),
		xf * Vector3(12.2, 3.6, 14.0),
		xf * Vector3(0.0, 6.6, -2.0),
	]
	fortress_door_pos = xf * Vector3(0.0, 0.2, -9.8)
	fortress_door_yaw = fortress_yaw
	fortress_guard_pts = [
		xf * Vector3(-2.8, 0.25, 0.5),
		xf * Vector3(2.8, 0.25, -4.5),
	]
	fortress_wing_center = xf * Vector3(0.0, 0.3, -25.0)
	fortress_boss_pos = xf * Vector3(0.0, 0.3, -29.0)
	fortress_wing_box = AABB(fortress_wing_center - Vector3(18.0, 2.0, 18.0), Vector3(36.0, 10.0, 36.0))
	landing_pads["fortress"] = {"pos": fortress_deck_pad, "rad": 14.0, "yaw": fortress_yaw}

	# Ground walk graph across Fortress Deck -> Bulkhead -> Door -> Wing!
	var on_foot := func() -> bool: return not is_flying_cb.call()
	var through_door := func() -> bool: return not is_flying_cb.call() and fortress_door_open_cb.call()
	place.spot("fort_deck", Vector3(0, 0.25, 16.0), 3.0)
	place.spot("fort_entry", Vector3(0, 0.25, 6.5), 2.2)
	place.spot("fort_hall", Vector3(0, 0.25, -2.0), 2.5)
	place.spot("fort_door_s", Vector3(0, 0.25, -8.2), 2.0)
	place.spot("fort_door_n", Vector3(0, 0.25, -12.0), 2.0)
	place.spot("fort_wing", Vector3(0, 0.3, -25.0), 4.0)
	place.road("fort_deck", "fort_entry", "walk", on_foot)
	place.road("fort_entry", "fort_hall", "walk", on_foot)
	place.road("fort_hall", "fort_door_s", "walk", on_foot)
	place.road("fort_door_s", "fort_door_n", "door", through_door)
	place.road("fort_door_n", "fort_wing", "walk", on_foot)

	# Loose RigidBody3D powder kegs & iron supply crates on deck & wing!
	for off in [Vector3(-4.2, 0.35, 11.5), Vector3(4.2, 0.35, 11.5), Vector3(-4.0, 0.35, -3.0), Vector3(5.0, 0.35, -18.0), Vector3(-5.0, 0.35, -22.0)]:
		var p_id := "dungeon_remastered/barrel_large" if int(absf(off.z)) % 2 == 1 else "medieval_hexagon/crate_b_small"
		loose_props.append(Actors.spawn_loose_prop(self, xf * off, p_id, 0.95, 10.0))

	place.frame = Transform3D.IDENTITY


func _build_school_rings_and_thermals() -> void:
	# 5 sweeping Golden School Rings curving from Flying Town launch ramp toward Canyon Arch
	school_ring_pts.clear()
	var start := glider_pad + (arch_entry - glider_pad).normalized() * 24.0 + Vector3(0, 4.0, 0)
	var mid := start.lerp(arch_entry, 0.55) + Vector3(0, 8.0, 0)
	var right := (arch_entry - start).cross(Vector3.UP).normalized()
	for i in 5:
		var t := float(i) / 4.0
		var pt := start.lerp(arch_entry + Vector3(0, 8.0, 0), t) + right * sin(t * PI) * 18.0 + Vector3(0, sin(t * PI) * 5.0 - t * 14.0, 0)
		school_ring_pts.append(pt)
	# Visible Thermal Updraft Columns in open canyon & sky lanes (clear of landing pads!)
	var thermal_spots := [
		Vector3(arch_exit.x, 4.0, arch_exit.z) + (sloop_pos - arch_exit) * 0.45,
		Vector3(lake_pos.x, lake_surface, lake_pos.z) + (forest_pos - lake_pos) * 0.32,
		Vector3(town_pos.x, 12.0, town_pos.z) + (foundry_pos - town_pos) * 0.5,
		Vector3(fog_mesa_pos.x, 38.0, fog_mesa_pos.z) + (fortress_pos - fog_mesa_pos) * 0.48,
	]
	for tp in thermal_spots:
		var tc := Actors.ThermalColumn.new()
		tc.setup(tp, 12.0, 62.0, 10.5)
		add_child(tc)
		thermals.append(tc)


func _build_ambient_clouds(_r: RandomNumberGenerator) -> void:
	if not seen:
		return
	if _cloud_entry.is_empty():
		var found := Lib.find("cloud/stylized_cloud_5002a16c")
		if found.is_empty():
			return
		_cloud_entry = found[0]
	var q: RandomNumberGenerator = place.q
	for i in 16:
		var a := TAU * i / 16.0 + q.randf() * 0.3
		var dist := q.randf_range(120.0, 200.0)
		var pt := Vector3(cos(a) * dist, q.randf_range(40.0, 96.0), sin(a) * dist)
		place.prop(_cloud_entry, pt, q.randf() * TAU, q.randf_range(11.0, 18.0), "none")


func _build_sky_spot_graph() -> void:
	# Clean high-altitude aerial waypoints active ONLY while flying so teacher routes cleanly around canyon walls!
	var fly_only := func() -> bool: return is_flying_cb.call()
	var sky_pts := {
		"sky_town": town_pos + Vector3(0, 12.0, 0),
		"sky_arch_in": arch_entry,
		"sky_arch_mid": arch_center + Vector3(0, 5.0, 0),
		"sky_arch_out": arch_exit,
		"sky_sloop": sloop_pos + Vector3(0, 9.0, 0),
		"sky_cliff": cliff_ledge + Vector3(0, 7.0, 0),
		"sky_foundry": foundry_pos + Vector3(0, 11.0, 0),
		"sky_lake": lake_pos + Vector3(0, 16.0, 0),
		"sky_forest": forest_pos + Vector3(0, 15.0, 0),
		"sky_storm": storm_gates[0],
		"sky_escort": escort_start,
		"sky_fog": fog_strip_start + Vector3(0, 8.0, 0),
		"sky_fortress": fortress_deck_pad + Vector3(0, 16.0, 0),
	}
	for k in sky_pts:
		place.spot(k, sky_pts[k], 8.0)
	var links := [
		["sky_town", "sky_arch_in"], ["sky_arch_in", "sky_arch_mid"], ["sky_arch_mid", "sky_arch_out"],
		["sky_arch_out", "sky_sloop"], ["sky_sloop", "sky_cliff"], ["sky_cliff", "sky_town"],
		["sky_town", "sky_foundry"], ["sky_foundry", "sky_lake"], ["sky_town", "sky_lake"],
		["sky_lake", "sky_forest"], ["sky_forest", "sky_town"], ["sky_forest", "sky_storm"],
		["sky_storm", "sky_escort"], ["sky_escort", "sky_fog"], ["sky_fog", "sky_fortress"],
		["sky_storm", "sky_fortress"], ["sky_forest", "sky_fog"], ["sky_town", "sky_fortress"],
	]
	for pair in links:
		place.road(pair[0], pair[1], "ride", fly_only)


func set_fortress_lights_green() -> void:
	if not seen:
		return
	var mat := Actors._make_glow_mat(Color(0.24, 1.0, 0.45), 3.6)
	for lt in deck_lights:
		if is_instance_valid(lt):
			lt.material_override = mat


func extinguish_forest_fire() -> void:
	if is_instance_valid(fire_visual):
		fire_visual.visible = false


func show_bell_in_belfry(on: bool) -> void:
	if is_instance_valid(belfry_bell_visual):
		belfry_bell_visual.visible = on


func hide_foundry_bell() -> void:
	if is_instance_valid(bell_ground_visual):
		bell_ground_visual.visible = false


func thermal_at(pt: Vector3) -> float:
	var best := 0.0
	for tc in thermals:
		if is_instance_valid(tc):
			best = maxf(best, tc.lift_at(pt))
	return best


func current_wing_gust() -> Vector3:
	var t := float(Engine.get_physics_frames()) / 60.0
	var pulse := maxf(0.0, sin(t * 1.35))
	var wing_right := Vector3(cos(fortress_yaw), 0.0, -sin(fortress_yaw))
	return wing_right * pulse * (4.2 + 3.6 * Yard.hard)


func wind_at(pt: Vector3) -> Vector3:
	# Swirl gusts inside the Thunderhead Storm & crosswind across Fortress Wing!
	var d_storm := pt.distance_to(storm_center)
	if d_storm < 68.0:
		var tang := Vector3(-(pt.z - storm_center.z), 0.0, pt.x - storm_center.x)
		if tang.length_squared() > 0.01:
			return tang.normalized() * (4.5 + 4.0 * Yard.hard) * (1.0 - d_storm / 68.0)
	if fortress_wing_box.has_point(pt):
		return current_wing_gust()
	return Vector3.ZERO


func _process(d: float) -> void:
	if not seen:
		return
	_wind_t += d
	if is_instance_valid(_lighthouse_beam) and is_instance_valid(Yard.me) and Yard.me.global_position.distance_squared_to(fog_mesa_pos) < 22500.0:
		_lighthouse_beam.rotation.y += d * 0.9
	if is_instance_valid(storm_bolt_mesh) and is_instance_valid(Yard.me) and Yard.me.global_position.distance_squared_to(storm_center) < 28900.0:
		storm_bolt_mesh.visible = fposmod(_wind_t, 4.2) < 0.16
	if not wing_streaks.is_empty() and is_instance_valid(Yard.me) and Yard.me.global_position.distance_squared_to(fortress_wing_center) < 6400.0:
		var wing_right := Vector3(cos(fortress_yaw), 0.0, -sin(fortress_yaw))
		var spd := 12.0 + current_wing_gust().length() * 3.0
		for st in wing_streaks:
			if is_instance_valid(st):
				st.position += wing_right * spd * d
				var off: Vector3 = st.position - fortress_wing_center
				if off.dot(wing_right) > 15.0:
					st.position -= wing_right * 30.0
