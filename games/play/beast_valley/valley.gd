extends Node3D
## Procedural Valley Builder for Beast Valley.
## Generates a fresh 150m x 150m wilderness valley every seed with 4 distinct biomes,
## elevated Camp, Deep Woods, flowing River + Waterfall + Bridges, Old Sunken Arena
## with perched trap boulders, High Cave Nest with glowing crystals & bones,
## Grapple lines, swaying grass, trees, rocks, and a connected teacher spot/road graph.

const Place := preload("res://kit/place.gd")
const Land := preload("res://kit/place_land.gd")

const BIOMES := [
	{
		"id": "pine", "title": "Emerald Pine Valley",
		"ground": {"flat": "leafy grass", "steep": "rock cliff", "path": "dirt", "shore": "sand", "top": "snow",
			"root": Color(0.08, 0.16, 0.04), "tip": Color(0.38, 0.56, 0.16), "tint": Color(0.84, 1.02, 0.72), "tint2": Color(0.98, 0.96, 0.66), "path_tint": Color(0.86, 0.78, 0.68)},
		"lights": ["morning", "afternoon"], "weather": ["clear", "clear", "mist"],
		"style": "real", "place_style": "real",
		"trees": ["ultimatenature/pinetree_1", "ultimatenature/pinetree_2", "ultimatenature/commontree_1", "ultimatenature/birchtree_1"],
		"dead_trees": ["ultimatenature/commontree_dead_1"],
		"bushes": ["ultimatenature/bush_1", "ultimatenature/bushberries_1"],
		"rocks": ["nature/boulder_01", "ultimatenature/rock_1", "ultimatenature/rock_3"],
		"logs": ["ultimatenature/woodlog_moss", "ultimatenature/treestump_moss"],
		"crystal_color": Color(0.32, 0.85, 1.0),
	},
	{
		"id": "autumn", "title": "Amber Autumn Gorge",
		"ground": {"flat": "forest floor leaves", "steep": "rock cliff", "path": "dirt", "shore": "gravel", "top": "snow",
			"root": Color(0.20, 0.13, 0.04), "tip": Color(0.68, 0.46, 0.16), "tint": Color(1.06, 0.92, 0.72), "tint2": Color(1.12, 0.78, 0.52), "path_tint": Color(0.85, 0.75, 0.64)},
		"lights": ["afternoon", "dawn"], "weather": ["leaves", "leaves", "clear"],
		"style": "real", "place_style": "real",
		"trees": ["ultimatenature/commontree_autumn_1", "ultimatenature/commontree_autumn_2", "ultimatenature/birchtree_autumn_1", "ultimatenature/pinetree_2"],
		"dead_trees": ["ultimatenature/commontree_dead_2"],
		"bushes": ["ultimatenature/bush_1", "ultimatenature/bushberries_2"],
		"rocks": ["nature/boulder_01", "ultimatenature/rock_2", "ultimatenature/rock_4"],
		"logs": ["ultimatenature/woodlog", "ultimatenature/treestump"],
		"crystal_color": Color(1.0, 0.65, 0.25),
	},
	{
		"id": "frost", "title": "Frostfang Highland",
		"ground": {"flat": "snow", "steep": "rock cliff", "path": "gravel", "shore": "gravel", "top": "snow",
			"root": Color(0.42, 0.48, 0.54), "tip": Color(0.76, 0.82, 0.88), "tint": Color(0.95, 0.98, 1.04), "tint2": Color(0.88, 0.93, 1.02),
			"path_tint": Color(0.62, 0.66, 0.72), "steep_tint": Color(0.68, 0.72, 0.78)},
		"lights": ["winter", "dawn"], "weather": ["mist", "clear"],
		"style": "real", "place_style": "real",
		"trees": ["ultimatenature/pinetree_snow_1", "ultimatenature/pinetree_snow_2", "ultimatenature/birchtree_snow_1"],
		"dead_trees": ["ultimatenature/birchtree_dead_snow_1"],
		"bushes": ["ultimatenature/bush_snow_1", "ultimatenature/bush_snow_2"],
		"rocks": ["nature/boulder_01", "ultimatenature/rock_1", "ultimatenature/rock_2"],
		"logs": ["ultimatenature/woodlog_snow", "ultimatenature/treestump_snow"],
		"crystal_color": Color(0.45, 0.88, 1.0),
	},
	{
		"id": "hollow", "title": "Misty Mossy Hollow",
		"ground": {"flat": "moss", "steep": "rock cliff", "path": "dirt", "shore": "gravel", "top": "rock cliff",
			"root": Color(0.08, 0.14, 0.05), "tip": Color(0.32, 0.48, 0.16), "tint": Color(0.80, 0.90, 0.68), "tint2": Color(0.72, 0.78, 0.56), "path_tint": Color(0.78, 0.72, 0.62)},
		"lights": ["dawn", "afternoon"], "weather": ["mist", "clear"],
		"style": "real", "place_style": "real",
		"trees": ["ultimatenature/pinetree_1", "ultimatenature/pinetree_3", "ultimatenature/commontree_2", "ultimatenature/birchtree_2"],
		"dead_trees": ["halloween_bits/tree_dead_large"],
		"bushes": ["ultimatenature/bush_1", "ultimatenature/bushberries_1"],
		"rocks": ["nature/boulder_01", "ultimatenature/rock_2", "ultimatenature/rock_3"],
		"logs": ["ultimatenature/woodlog_moss", "ultimatenature/treestump_moss"],
		"crystal_color": Color(0.45, 1.0, 0.72),
	},
]

var place: Place
var land: Land
var biome := {}
var valley_yaw := 0.0
var flip := 1.0

# Key landmarks (3D positions on final terrain)
var camp_pos := Vector3.ZERO
var camp_yaw := 0.0
var cauldron_pos := Vector3.ZERO
var chest_pos := Vector3.ZERO
var whetstone_pos := Vector3.ZERO
var horse_pos := Vector3.ZERO
var woods_pos := Vector3.ZERO
var bridge_pos := Vector3.ZERO
var bridge_yaw := 0.0
var hunt_pos := Vector3.ZERO
var arena_pos := Vector3.ZERO
var nest_pos := Vector3.ZERO
var nest_entry_pos := Vector3.ZERO
var nest_yaw := 0.0
var waterfall_pos := Vector3.ZERO

var track_spots := []       # Array of Vector3 (3 tracks leading camp -> woods -> bridge -> hunt)
var herb_spots := []        # Array of Vector3 (6 herbs; [0] and [1] on camp->woods trail!)
var arena_boulders := []    # Array of {"drop": Vector3, "winch": Vector3, "top": Vector3}
var trap_spots := []        # Array of Vector3 (pre-placed traps)
var grapple_pairs := []     # Array of {"a": Vector3, "b": Vector3, "spot_a": String, "spot_b": String}
var arena_pillars := []     # Array of Vector3 (pillars beast can crash into!)
var wildlife_spawns := []   # Array of {"kind": "wolf"|"pig"|"sheep", "pos": Vector3}
var loose_spawns := []      # Array of {"kind": "barrel"|"crate"|"stone", "pos": Vector3, "yaw": float}
var trail_to_arena := []    # Array of Vector3 waypoints from hunt -> arena
var trail_to_nest := []     # Array of Vector3 waypoints from arena -> nest


func build_valley(r: RandomNumberGenerator, parent: Node) -> void:
	valley_yaw = r.randf() * TAU
	flip = 1.0 if r.randf() < 0.5 else -1.0
	var _mix := r.randf()
	biome = BIOMES[clampi(int(r.randf() * BIOMES.size()), 0, BIOMES.size() - 1)]

	place = Place.new()
	place.name = "ValleyPlace"
	parent.add_child(place)
	place.start(r, {"style": biome.place_style})

	var rot := func(v: Vector2) -> Vector2:
		return Vector2(v.x * flip, v.y).rotated(valley_yaw)

	# 5 well-separated regional centers inside [-60, 60] for a true open-valley expedition
	var p_camp: Vector2 = rot.call(Vector2(r.randf_range(-10, 10), r.randf_range(44, 52)))
	var p_woods: Vector2 = rot.call(Vector2(r.randf_range(18, 26), r.randf_range(16, 24)))
	var p_bridge: Vector2 = rot.call(Vector2(r.randf_range(6, 15), r.randf_range(-2, 5)))
	var p_hunt: Vector2 = rot.call(Vector2(r.randf_range(26, 35), r.randf_range(-26, -16)))
	var p_arena: Vector2 = rot.call(Vector2(r.randf_range(-28, -18), r.randf_range(-20, -10)))
	var p_nest: Vector2 = rot.call(Vector2(r.randf_range(-12, 10), r.randf_range(-52, -46)))
	var p_cliff_mid: Vector2 = p_arena.lerp(p_nest, 0.52) + rot.call(Vector2(r.randf_range(-10, -5), 1.5))
	var p_bridge2: Vector2 = rot.call(Vector2(r.randf_range(-25, -16), r.randf_range(6, 14)))

	var riv_pts := [
		rot.call(Vector2(-74, r.randf_range(14, 22))),
		rot.call(Vector2(-42, r.randf_range(7, 15))),
		p_bridge2,
		p_bridge,
		rot.call(Vector2(36, r.randf_range(-4, 5))),
		rot.call(Vector2(74, r.randf_range(-12, -2))),
	]

	var noise := FastNoiseLite.new()
	noise.seed = r.randi() % 100000
	noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	noise.frequency = 0.016
	noise.fractal_octaves = 4
	noise.fractal_gain = 0.45

	var ridge_noise := FastNoiseLite.new()
	ridge_noise.seed = noise.seed + 313
	ridge_noise.frequency = 0.032
	ridge_noise.fractal_octaves = 3

	var height_fn := func(x: float, z: float) -> float:
		var pt := Vector2(x, z)
		var dist := pt.length()
		var base := noise.get_noise_2d(x, z) * 3.8 + 2.4
		var nest_dir := p_nest.normalized()
		var slope_up := clampf(pt.dot(nest_dir) / 60.0, -0.4, 1.0) * 2.4
		var rim := smoothstep(60.0, 81.0, dist) * (17.0 + 6.0 * ridge_noise.get_noise_2d(x, z))
		var nest_d := pt.distance_to(p_nest + nest_dir * 16.0)
		var nest_crag := smoothstep(25.0, 9.0, nest_d) * 6.5
		return base + slope_up + rim + nest_crag

	land = Land.new(place, {"wide": 165.0, "deep": 165.0, "step": 3.0, "height": height_fn})

	# Level regions smoothly
	var camp_h := clampf(land.y(p_camp.x, p_camp.y), 3.0, 5.5)
	land.level(p_camp.x, p_camp.y, 9.5, camp_h, 6.5)

	var woods_h := clampf(land.y(p_woods.x, p_woods.y), 1.8, 4.2)
	land.level(p_woods.x, p_woods.y, 7.0, woods_h, 6.0)

	var hunt_h := clampf(land.y(p_hunt.x, p_hunt.y), 2.2, 4.5)
	land.level(p_hunt.x, p_hunt.y, 13.5, hunt_h, 7.0)

	var arena_h := clampf(land.y(p_arena.x, p_arena.y), 2.4, 4.6)
	land.level(p_arena.x, p_arena.y, 14.5, arena_h, 6.5)

	var nest_h := clampf(maxf(arena_h, hunt_h) + r.randf_range(2.6, 3.8), 5.2, 8.2)
	land.level(p_nest.x, p_nest.y, 12.5, nest_h, 8.5)

	# Carve river
	var riv_line := land.river(riv_pts, 6.0, 1.5, "water")
	var bridge_water_y := land.y(p_bridge.x, p_bridge.y) + 1.45
	var bridge2_water_y := land.y(p_bridge2.x, p_bridge2.y) + 1.45

	# Smooth walkable dirt trails connecting all regions (gentle grades <= 0.28 so walking/horse never snags!)
	var camp_woods_mid: Vector2 = p_camp.lerp(p_woods, 0.5) + rot.call(Vector2(3.5, 0))
	land.path([p_camp, camp_woods_mid, p_woods], "camp", "woods", 3.4, 0.28, true)

	var b1_dir := (p_hunt - p_woods).normalized()
	var b1_south := p_bridge - b1_dir * 6.0
	var b1_north := p_bridge + b1_dir * 6.0
	var b1_deck := maxf(maxf(land.y(b1_south.x, b1_south.y), land.y(b1_north.x, b1_north.y)), bridge_water_y + 0.35)
	land.level(b1_south.x, b1_south.y, 3.5, b1_deck, 4.5)
	land.level(b1_north.x, b1_north.y, 3.5, b1_deck, 4.5)
	land.path([p_woods, b1_south], "woods", "bridge_s", 3.2, 0.28, true)
	land.path([b1_north, p_hunt], "bridge_n", "hunt", 3.4, 0.28, true)

	var b2_dir := (p_arena - p_camp).normalized()
	var b2_south := p_bridge2 - b2_dir * 6.0
	var b2_north := p_bridge2 + b2_dir * 6.0
	var b2_deck := maxf(maxf(land.y(b2_south.x, b2_south.y), land.y(b2_north.x, b2_north.y)), bridge2_water_y + 0.35)
	land.level(b2_south.x, b2_south.y, 3.5, b2_deck, 4.5)
	land.level(b2_north.x, b2_north.y, 3.5, b2_deck, 4.5)
	land.path([p_camp, p_camp.lerp(b2_south, 0.5), b2_south], "camp", "bridge2_s", 3.2, 0.28, true)
	land.path([b2_north, p_arena], "bridge2_n", "arena", 3.4, 0.28, true)

	var ha_mid: Vector2 = p_hunt.lerp(p_arena, 0.5) + rot.call(Vector2(0, -5))
	land.path([p_hunt, ha_mid, p_arena], "hunt", "arena", 3.6, 0.28, true)

	# Arena -> Cave Nest wide cliff trail (approach enters cleanly from front of cave!)
	var nest_front_2d := p_nest + (p_arena - p_nest).normalized() * 11.5
	land.path([p_arena, p_cliff_mid, nest_front_2d, p_nest], "arena", "nest", 3.8, 0.26, true)

	var hn_mid: Vector2 = p_hunt.lerp(nest_front_2d, 0.5) + rot.call(Vector2(6, -1))
	land.path([p_hunt, hn_mid, nest_front_2d], "hunt", "nest_entry", 3.2, 0.28, true)

	# Claim clearings free of trees
	land.claim(p_camp.x, p_camp.y, 11.5, 3)
	land.claim(p_woods.x, p_woods.y, 7.5, 3)
	land.claim(p_hunt.x, p_hunt.y, 15.0, 3)
	land.claim(p_arena.x, p_arena.y, 17.5, 3)
	land.claim(p_nest.x, p_nest.y, 15.0, 3)
	land.claim(nest_front_2d.x, nest_front_2d.y, 8.0, 3)

	var snow_top := 7.5 if biome.id == "frost" else 17.0
	land.raise(biome.ground, snow_top)

	# Final exact 3D landmarks
	camp_pos = land.on(p_camp.x, p_camp.y)
	woods_pos = land.on(p_woods.x, p_woods.y)
	hunt_pos = land.on(p_hunt.x, p_hunt.y)
	arena_pos = land.on(p_arena.x, p_arena.y)
	nest_pos = land.on(p_nest.x, p_nest.y)
	nest_entry_pos = land.on(nest_front_2d.x, nest_front_2d.y)
	camp_yaw = atan2(-(p_woods.x - p_camp.x), -(p_woods.y - p_camp.y))
	nest_yaw = atan2(-(p_arena.x - p_nest.x), -(p_arena.y - p_nest.y))

	place.spot("nest_entry", nest_entry_pos, 3.0)
	place.road("nest_entry", "nest")

	# Two flush timber bridges over the river
	_build_bridge(b1_south, b1_north, b1_deck, "bridge_s", "bridge_n", "bridge_mid")
	_build_bridge(b2_south, b2_north, b2_deck, "bridge2_s", "bridge2_n", "bridge2_mid")
	bridge_pos = land.on(p_bridge.x, p_bridge.y)
	bridge_yaw = atan2(-b1_dir.x, -b1_dir.y)

	# Waterfall pouring off the upstream cliff rim
	var wf_start := riv_line[0]
	var wf_next := riv_line[mini(3, riv_line.size() - 1)]
	var wf_out := Vector3(wf_next.x - wf_start.x, 0.0, wf_next.y - wf_start.y).normalized()
	var wf_top_pt := wf_start - Vector2(wf_out.x, wf_out.z) * 4.5
	var wf_top_y := maxf(land.y(wf_top_pt.x, wf_top_pt.y), land.y(wf_start.x, wf_start.y) + 8.5)
	waterfall_pos = Vector3(wf_top_pt.x, wf_top_y, wf_top_pt.y)
	land.fall(waterfall_pos, wf_out, 4.8, wf_top_y - land.y(wf_start.x, wf_start.y) + 1.0, "water")
	for side_s: float in [-1.0, 1.0]:
		var side_v: Vector3 = wf_out.cross(Vector3.UP).normalized() * side_s * 3.6
		var rp: Vector3 = Vector3(wf_start.x, land.y(wf_start.x, wf_start.y) - 0.6, wf_start.y) + side_v
		place.prop(biome.rocks[r.randi() % biome.rocks.size()], rp, r.randf() * TAU, r.randf_range(4.2, 6.2), "box")

	# Build landmarks
	_build_camp(r, p_camp, p_woods)
	_build_arena(r, p_arena, p_hunt, p_nest)
	_build_cave_nest(r, p_nest, nest_front_2d)
	_build_grapple_lines(p_camp, p_arena, p_nest, nest_front_2d)

	# 3 Beast Tracks along the main Woods -> Bridge -> Hunt route
	var t1_2d := p_woods
	var t2_2d := p_woods.lerp(b1_south, 0.6)
	var t3_2d := b1_north.lerp(p_hunt, 0.45)
	track_spots = [
		land.on(t1_2d.x, t1_2d.y),
		land.on(t2_2d.x, t2_2d.y),
		land.on(t3_2d.x, t3_2d.y),
	]
	place.spot("track_0", track_spots[0], 2.2)
	place.spot("track_1", track_spots[1], 2.2)
	place.spot("track_2", track_spots[2], 2.2)
	place.road("woods", "track_0")
	place.road("track_0", "track_1")
	place.road("track_1", "bridge_s")
	place.road("bridge_n", "track_2")
	place.road("track_2", "hunt")

	# 6 Glowing Sun-Herbs ([0] west meadow, [1] & [2] east woods trail — safely > 40m from Beast for Stage 1 foraging!)
	var h0_2d := p_camp.lerp(b2_south, 0.58)
	var h1_2d := p_camp.lerp(camp_woods_mid, 0.65)
	var h2_2d := camp_woods_mid.lerp(p_woods, 0.80)
	var herb_2ds := [
		h0_2d,
		h1_2d,
		h2_2d,
		b2_north + rot.call(Vector2(-4.0, 2.5)),
		ha_mid + rot.call(Vector2(0.0, 4.0)),
		p_cliff_mid + rot.call(Vector2(-3.0, 0.0)),
	]
	for idx in herb_2ds.size():
		var h2: Vector2 = herb_2ds[idx]
		var hp := land.on(h2.x, h2.y)
		herb_spots.append(hp)
		if idx < 3:
			var sname := "herb_%d" % idx
			place.spot(sname, hp, 2.2)
			var anchor: String = ["camp", "camp", "woods"][idx]
			place.road(sname, anchor)
	place.road("herb_0", "bridge2_s")
	place.road("herb_1", "herb_2")
	place.road("herb_1", "cauldron")

	# Migration waypoints for retreating beast (hunt -> arena, arena -> nest via open front!)
	trail_to_arena = [hunt_pos, land.on(ha_mid.x, ha_mid.y), arena_pos]
	trail_to_nest = [arena_pos, land.on(p_cliff_mid.x, p_cliff_mid.y), nest_entry_pos, nest_pos]

	# Pre-placed Jaw Traps (1 armed in Arena, 1 un-armed in Hunting Ground)
	trap_spots = [
		arena_pos + Vector3(3.2, 0.0, 2.2),
		hunt_pos + Vector3(-4.0, 0.0, 3.0),
	]
	for i in trap_spots.size():
		trap_spots[i] = land.on(trap_spots[i].x, trap_spots[i].z)

	# Wildlife spawns
	var wolf_count := clampi(roundi(lerpf(1.0, 3.5, Yard.hard)), 1, 4)
	var wolf_bases := [
		p_woods + rot.call(Vector2(10, 5)),
		p_hunt.lerp(p_woods, 0.45) + rot.call(Vector2(12, 0)),
		p_arena + rot.call(Vector2(-15, -9)),
		hn_mid + rot.call(Vector2(7, -3)),
	]
	for i in wolf_count:
		var wp: Vector2 = wolf_bases[i % wolf_bases.size()]
		wildlife_spawns.append({"kind": "wolf", "pos": land.on(wp.x, wp.y)})

	var prey_bases := [
		p_woods + rot.call(Vector2(11, -7)),
		p_camp.lerp(p_bridge2, 0.55) + rot.call(Vector2(-7, 4)),
		p_bridge + rot.call(Vector2(13, 7)),
		ha_mid + rot.call(Vector2(-4, 10)),
	]
	for i in prey_bases.size():
		var pp: Vector2 = prey_bases[i]
		wildlife_spawns.append({"kind": "stag" if i % 2 == 0 else "deer", "pos": land.on(pp.x, pp.y)})

	# Rich organic wilderness scatter (cylindrical trunk collision on rocks prevents slope ceiling overhangs!)
	land.scatter(biome.trees, 125, {"tall": Vector2(5.5, 11.2), "solid": "trunk", "steep": 34.0, "apart": 4.0, "woods": 0.42, "sink": 0.25})
	land.scatter(biome.dead_trees, 14, {"tall": Vector2(4.2, 7.8), "solid": "trunk", "steep": 36.0, "apart": 4.5, "woods": 0.2, "sink": 0.2})
	land.scatter(biome.rocks, 44, {"tall": Vector2(1.4, 3.6), "solid": "trunk", "steep": 46.0, "apart": 3.6, "woods": 0.25, "sink": 0.35})
	land.scatter(biome.bushes, 72, {"tall": Vector2(0.85, 1.65), "solid": "none", "steep": 32.0, "apart": 1.9, "woods": 0.48, "sink": 0.12})
	land.scatter(biome.logs, 18, {"tall": Vector2(0.7, 1.25), "solid": "none", "steep": 26.0, "apart": 3.2, "woods": 0.4, "sink": 0.1})

	# Real RigidBody3D loose props placed organically beside Camp exit, Hunting Ground, Arena, and Cave Nest
	var camp_fwd := Vector3(p_woods.x - p_camp.x, 0.0, p_woods.y - p_camp.y).normalized()
	var camp_right := camp_fwd.cross(Vector3.UP).normalized()
	for lp_def in [
		["barrel", camp_pos + camp_fwd * 4.5 - camp_right * 2.4],
		["crate", camp_pos + camp_fwd * 4.8 + camp_right * 2.4],
		["barrel", hunt_pos + Vector3(3.2, 0, -2.5)],
		["crate", hunt_pos + Vector3(-3.0, 0, 2.8)],
		["barrel", arena_pos + Vector3(4.2, 0, -3.2)],
		["crate", arena_pos + Vector3(-4.2, 0, 3.0)],
		["barrel", nest_pos + Vector3(3.4, 0, -2.2)],
		["stone", nest_pos + Vector3(-3.2, 0, 2.5)],
	]:
		var lpos: Vector3 = lp_def[1]
		lpos.y = land.y(lpos.x, lpos.z) + 0.08
		loose_spawns.append({"kind": lp_def[0], "pos": lpos, "yaw": r.randf() * TAU})

	# Mountain rim crags framing the valley horizon
	for i in 22:
		var ang := TAU * i / 22.0 + r.randf_range(-0.08, 0.08)
		var rad := r.randf_range(64.0, 74.0)
		var rx := cos(ang) * rad
		var rz := sin(ang) * rad
		var rock_id: String = biome.rocks[r.randi() % biome.rocks.size()]
		place.prop(rock_id, Vector3(rx, land.y(rx, rz) - 1.5, rz), r.randf() * TAU, r.randf_range(7.0, 13.0), "none")

	var grass_count := 7200 if biome.id != "frost" else 3000
	land.grass(grass_count, {"tall": 0.52, "far": 48.0})

	# Wire every landmark, herb, track, trap, winch, and grapple spot to its nearest trail spots
	# (avoiding direct links across deep water) so Yard._path() is 100% smooth and monotonic everywhere!
	_stitch_nearby_spots()

	place.done(true)


func _stitch_nearby_spots() -> void:
	# Deduplicated sparse stitching: connect interactables to their 2 nearest walkable spots without bloating Dijkstra!
	var existing := {}
	for rd in place.roads:
		existing[String(rd.a) + "|" + String(rd.b)] = true
		existing[String(rd.b) + "|" + String(rd.a)] = true
	var names := place.spots.keys()
	for a_raw in names:
		var a_name: String = a_raw
		if not (a_name.begins_with("herb_") or a_name.begins_with("track_") or a_name.begins_with("trap_") or a_name.begins_with("boulder_winch_") or a_name.begins_with("grapple_") or a_name in ["cauldron", "camp_chest", "camp_whetstone", "horse_camp", "nest_entry"]):
			continue
		var a_pos: Vector3 = place.spots[a_name].at
		var cands := []
		for b_raw in names:
			var b_name: String = b_raw
			if b_name == a_name or existing.has(a_name + "|" + b_name):
				continue
			var b_pos: Vector3 = place.spots[b_name].at
			var d := Vector2(a_pos.x - b_pos.x, a_pos.z - b_pos.z).length()
			if d > 16.0 or absf(a_pos.y - b_pos.y) > 4.0:
				continue
			var mid := (a_pos + b_pos) * 0.5
			var z_mid := place.zone_at(mid)
			if not z_mid.is_empty() and z_mid.kind == "water":
				continue
			cands.append([d, b_name])
		cands.sort_custom(func(x, y): return x[0] < y[0])
		for k in mini(2, cands.size()):
			var b_pick: String = cands[k][1]
			place.road(a_name, b_pick, "walk", Callable(), true)
			existing[a_name + "|" + b_pick] = true
			existing[b_pick + "|" + a_name] = true


func _build_bridge(a2: Vector2, b2: Vector2, deck_y: float, spot_a: String, spot_b: String, spot_mid: String) -> void:
	var p0 := Vector3(a2.x, deck_y, a2.y)
	var p1 := Vector3(b2.x, deck_y, b2.y)
	var diff := p1 - p0
	var length := diff.length()
	var dir := diff / maxf(length, 0.01)
	var yaw := atan2(-dir.x, -dir.z)
	var mid := (p0 + p1) * 0.5
	var wide := 4.4

	# Sturdy flush plank bridge deck anchored into stone riverbank abutments (no protruding plank ends!)
	place.box(mid - Vector3(0, 0.34, 0), Vector3(wide, 0.36, length + 0.6), "planks", yaw)
	for ab_pt: Vector3 in [p0, p1]:
		place.box(Vector3(ab_pt.x, deck_y - 2.35, ab_pt.z), Vector3(wide + 0.7, 2.25, 1.9), "stone wall", yaw, "", false)
	var side := Vector3(-dir.z, 0.0, dir.x)
	for frac: float in [0.18, 0.5, 0.82]:
		var pp := p0.lerp(p1, frac)
		for s: float in [-1.0, 1.0]:
			var pier: Vector3 = pp + side * (wide * 0.42 * s)
			place.box(Vector3(pier.x, deck_y - 3.4, pier.z), Vector3(0.65, 3.4, 0.65), "stone wall", yaw, "", false)
	place.railing([p0 + side * (wide * 0.46), p1 + side * (wide * 0.46)], "planks", "planks", 0.95)
	place.railing([p0 - side * (wide * 0.46), p1 - side * (wide * 0.46)], "planks", "planks", 0.95)
	for end_pt: Vector3 in [p0, p1]:
		var post_pt: Vector3 = end_pt + side * (wide * 0.54)
		place.turned(post_pt, [[0.14, 0.0], [0.11, 2.2]], "tree bark", 8, false)
		place.prop("rpg_tools_bits/lantern", post_pt + Vector3(0, 1.9, 0), yaw, 0.48, "none")
		place.lamp(post_pt + Vector3(0, 2.05, 0), Color(1.0, 0.78, 0.42), 2.0, 10.0)

	place.spot(spot_a, p0, 2.4)
	place.spot(spot_mid, mid, 2.4)
	place.spot(spot_b, p1, 2.4)
	place.road(spot_a, spot_mid)
	place.road(spot_mid, spot_b)


func _build_camp(r: RandomNumberGenerator, p_camp: Vector2, p_woods: Vector2) -> void:
	var fwd := Vector3(p_woods.x - p_camp.x, 0.0, p_woods.y - p_camp.y).normalized()
	var right := fwd.cross(Vector3.UP).normalized()
	var yaw := atan2(-fwd.x, -fwd.z)

	# Hunter's canvas tent
	var tent_at := camp_pos - fwd * 4.5 - right * 3.2
	tent_at.y = land.y(tent_at.x, tent_at.z)
	place.prop("survival/tent", tent_at, yaw + 0.35, 2.6, "box")

	# Blazing stone-ringed campfire & Alchemy Cauldron (clear of the horse!)
	var fire_at := camp_pos + fwd * 1.6 - right * 3.0
	fire_at.y = land.y(fire_at.x, fire_at.z)
	place.prop("campfire/bonfire_lowpoly_5bfbb9ff", fire_at, r.randf() * TAU, 0.85, "none")
	place.flame(fire_at + Vector3(0, 0.35, 0), 0.78)
	place.lamp(fire_at + Vector3(0, 1.1, 0), Color(1.0, 0.65, 0.28), 3.4, 15.0, true)

	cauldron_pos = fire_at + fwd * 1.3 + right * 0.5
	cauldron_pos.y = land.y(cauldron_pos.x, cauldron_pos.z)
	place.spot("cauldron", cauldron_pos, 2.0)
	place.road("camp", "cauldron")
	# Small alchemy flasks beside the cauldron
	place.prop("fantasy_props_megakit/potion_1", cauldron_pos - right * 0.95, 0.0, 0.28, "none")
	place.prop("fantasy_props_megakit/potion_2", cauldron_pos - right * 0.75 + fwd * 0.4, 0.6, 0.34, "none")

	# Hunter's Supply Chest across camp from Cauldron (opened while herbs simmer!)
	chest_pos = camp_pos - fwd * 1.5 + right * 3.6
	chest_pos.y = land.y(chest_pos.x, chest_pos.z)
	place.spot("camp_chest", chest_pos, 2.2)
	place.road("camp", "camp_chest")
	place.road("cauldron", "camp_chest")

	# Interactive Camp Whetstone Grindstone beside the Forge (hone blade while elixir simmers!)
	whetstone_pos = camp_pos - fwd * 3.4 + right * 1.6
	whetstone_pos.y = land.y(whetstone_pos.x, whetstone_pos.z)
	place.spot("camp_whetstone", whetstone_pos, 2.2)
	place.road("camp", "camp_whetstone")
	place.road("camp_chest", "camp_whetstone")
	place.road("cauldron", "camp_whetstone")

	# Blacksmith forge, weapon rack & rustic supply props
	var anvil_at := camp_pos - fwd * 4.8 + right * 3.9
	anvil_at.y = land.y(anvil_at.x, anvil_at.z)
	place.prop("fantasy_props_megakit/anvil_log", anvil_at, yaw - 0.5, 1.05, "box")
	place.prop("fantasy_props_megakit/weaponstand", anvil_at - fwd * 1.4 - right * 1.1, yaw + 0.25, 1.25, "box")
	place.prop("containers_storage/wine_barrel_01", anvil_at + right * 1.3, 0.0, 1.05, "box")
	place.prop("fantasy_props_megakit/crate_wooden", anvil_at - fwd * 1.4 + right * 0.6, yaw, 0.95, "box")
	place.prop("survival/woodlog", fire_at - right * 1.9, yaw + 1.3, 0.55, "box")

	# Wooden palisade back-wall framing the camp
	for k: int in [-3, -2, -1, 0, 1, 2, 3]:
		var fp: Vector3 = camp_pos - fwd * 8.2 + right * (k * 2.3)
		fp.y = land.y(fp.x, fp.z) - 0.15
		place.prop("medieval_hexagon/fence_wood_straight", fp, yaw, 1.75, "box")

	# Tapered timber lantern posts flanking camp exit
	for s: float in [-1.0, 1.0]:
		var lp: Vector3 = camp_pos + fwd * 6.0 + right * (3.8 * s)
		lp.y = land.y(lp.x, lp.z)
		place.turned(lp, [[0.16, 0.0], [0.11, 2.85]], "tree bark", 8, false)
		place.prop("rpg_tools_bits/lantern", lp + Vector3(0, 2.5, 0), yaw, 0.52, "none")
		place.lamp(lp + Vector3(0, 2.65, 0), Color(1.0, 0.78, 0.45), 2.4, 12.0)

	# Horse hitching spot cleanly across camp from cauldron (> 6.5m away)
	horse_pos = camp_pos + fwd * 4.2 + right * 4.8
	horse_pos.y = land.y(horse_pos.x, horse_pos.z)
	place.spot("horse_camp", horse_pos, 2.4)
	place.road("camp", "horse_camp")


func _build_arena(r: RandomNumberGenerator, p_arena: Vector2, p_hunt: Vector2, p_nest: Vector2) -> void:
	var rad := 13.8
	var open_angles := [
		atan2(p_hunt.y - p_arena.y, p_hunt.x - p_arena.x),
		atan2(p_nest.y - p_arena.y, p_nest.x - p_arena.x),
		atan2(camp_pos.z - arena_pos.z, camp_pos.x - arena_pos.x),
	]

	# Ancient stone paving ring on the arena floor
	var slab_r := 12.2
	for i in 12:
		var a0 := TAU * i / 12.0
		var a1 := TAU * (i + 1) / 12.0
		var c0 := arena_pos + Vector3(cos(a0) * slab_r, 0.04, sin(a0) * slab_r)
		var c1 := arena_pos + Vector3(cos(a1) * slab_r, 0.04, sin(a1) * slab_r)
		var m0 := arena_pos + Vector3(cos(a0) * 4.0, 0.05, sin(a0) * 4.0)
		var m1 := arena_pos + Vector3(cos(a1) * 4.0, 0.05, sin(a1) * 4.0)
		place.quad("cobblestones", c0, c1, m1, m0, 0.9, 1.0)
		place.quad("stone tiles", m0, m1, arena_pos + Vector3(0, 0.06, 0), arena_pos + Vector3(0, 0.06, 0), 0.95, 1.0)

	var boulder_slots := []
	for i in 12:
		var ang := TAU * i / 12.0
		var is_gate := false
		for oa in open_angles:
			if absf(wrapf(ang - oa, -PI, PI)) < 0.42:
				is_gate = true
				break
		var px := arena_pos.x + cos(ang) * rad
		var pz := arena_pos.z + sin(ang) * rad
		var pp := Vector3(px, land.y(px, pz) - 0.1, pz)
		var yaw := atan2(-cos(ang), -sin(ang))

		if is_gate:
			place.prop("stone_arch/ruin_arch_var1_aa24db29", pp, yaw, 6.2, "none")
			place.lamp(pp + Vector3(0, 4.5, 0), Color(1.0, 0.68, 0.35), 2.5, 14.0)
		else:
			var h := r.randf_range(5.0, 6.8)
			place.pillar(pp, h, 1.35, "stone wall", 8)
			arena_pillars.append(pp)
			if i % 2 == 0:
				var next_ang := TAU * ((i + 0.5) / 12.0)
				var wx := arena_pos.x + cos(next_ang) * (rad + 0.8)
				var wz := arena_pos.z + sin(next_ang) * (rad + 0.8)
				var wp := Vector3(wx, land.y(wx, wz) - 0.1, wz)
				place.prop("dungeon_remastered/rubble_large", wp, r.randf() * TAU, 1.4, "box")
			if boulder_slots.size() < 2 and i % 4 == 1:
				boulder_slots.append({"pillar": pp, "ang": ang, "h": h})

	if boulder_slots.size() < 2:
		for extra_i: int in [2, 8]:
			if boulder_slots.size() >= 2:
				break
			var ang: float = TAU * extra_i / 12.0
			var pp := Vector3(arena_pos.x + cos(ang) * rad, arena_pos.y, arena_pos.z + sin(ang) * rad)
			boulder_slots.append({"pillar": pp, "ang": ang, "h": 6.2})

	for idx in mini(2, boulder_slots.size()):
		var bs: Dictionary = boulder_slots[idx]
		var inward := Vector3(-cos(bs.ang), 0.0, -sin(bs.ang))
		var drop_pt := arena_pos + (-inward) * 5.6
		drop_pt.y = land.y(drop_pt.x, drop_pt.z)
		var beam_y := maxf(bs.pillar.y + bs.h, drop_pt.y + 6.4) + 0.8
		var top_pt := Vector3(drop_pt.x, beam_y - 1.35, drop_pt.z)
		var winch_pt: Vector3 = bs.pillar + inward * 2.2
		winch_pt.y = land.y(winch_pt.x, winch_pt.z)
		var arm_root := Vector3(bs.pillar.x, beam_y, bs.pillar.z)
		var beam_tip := Vector3(drop_pt.x, beam_y, drop_pt.z)
		# Stout horizontal medieval gallows crane seated solidly on the stone pillar + knee brace!
		place.beam(Vector3(bs.pillar.x, bs.pillar.y + bs.h - 0.5, bs.pillar.z), arm_root + Vector3(0, 0.45, 0), 0.58, 0.58, "tree bark")
		place.beam(arm_root, beam_tip, 0.48, 0.48, "tree bark")
		place.beam(Vector3(bs.pillar.x, bs.pillar.y + 3.4, bs.pillar.z), arm_root.lerp(beam_tip, 0.55), 0.36, 0.36, "tree bark")
		arena_boulders.append({"drop": drop_pt, "top": top_pt, "beam_tip": beam_tip, "winch": winch_pt})
		var w_spot := "boulder_winch_%d" % idx
		place.spot(w_spot, winch_pt, 2.2)
		place.road("arena", w_spot)


func _build_cave_nest(r: RandomNumberGenerator, p_nest: Vector2, p_front: Vector2) -> void:
	# Wide-open front cavern entrance (150 degrees completely unobstructed!) backed by dramatic rocky crags & crystal grotto
	var out_dir := Vector3(p_front.x - p_nest.x, 0.0, p_front.y - p_nest.y).normalized()
	var right := out_dir.cross(Vector3.UP).normalized()
	var yaw := atan2(-out_dir.x, -out_dir.z)

	# Horseshoe of cliff crags ONLY along the back 200 degrees (generous 15.4m radius for clean camera framing!)
	var crag_count := 9
	for i in crag_count:
		var t := float(i) / float(crag_count - 1)
		var ang := lerpf(-1.72, 1.72, t)
		var d := (-out_dir).rotated(Vector3.UP, ang)
		var cp := nest_pos + d * 15.4
		cp.y = land.y(cp.x, cp.z) - 1.4
		var rock_id: String = biome.rocks[r.randi() % biome.rocks.size()]
		place.prop(rock_id, cp, r.randf() * TAU, r.randf_range(9.0, 12.5), "box")

	# High natural stone archway framing the cave mouth (11m headroom, 15m wide!)
	var left_jamb := nest_pos + out_dir * 6.5 - right * 8.4
	var right_jamb := nest_pos + out_dir * 6.5 + right * 8.4
	var arch_mid := nest_pos + out_dir * 6.5 + Vector3(0, 11.4, 0)
	place.beam(left_jamb + Vector3(0, 9.2, 0), arch_mid, 2.6, 2.2, "rock cliff")
	place.beam(right_jamb + Vector3(0, 9.2, 0), arch_mid, 2.6, 2.2, "rock cliff")
	place.beam(nest_pos - out_dir * 9.0 + Vector3(0, 11.0, 0), arch_mid, 4.2, 2.0, "rock cliff")

	# Bleached giant ribcages & skulls scattered around the perimeter of the nest
	for k in 4:
		var ang := lerpf(-1.45, 1.45, float(k) / 3.0)
		var d := (-out_dir).rotated(Vector3.UP, ang)
		var bp := nest_pos + d * 8.6
		bp.y = land.y(bp.x, bp.z)
		place.prop("halloween_bits/ribcage" if k % 2 == 0 else "halloween_bits/skull", bp, r.randf() * TAU, 1.8 if k % 2 == 0 else 1.2, "none")

	# Glowing cavern crystal clusters lighting up the nest interior!
	var crystal_id := "crystal/ruby_gemstone_crystals_8e371de0" if biome.id == "autumn" else "crystal/stylized_crystals_dda6045d"
	for k in 4:
		var ang := lerpf(-1.6, 1.6, float(k) / 3.0)
		var d := (-out_dir).rotated(Vector3.UP, ang)
		var xp := nest_pos + d * 10.6
		xp.y = land.y(xp.x, xp.z) - 0.1
		place.prop(crystal_id, xp, r.randf() * TAU, r.randf_range(2.2, 3.2), "none")
		place.lamp(xp + Vector3(0, 2.0, 0), biome.crystal_color, 3.4, 18.0)

	# Cave mouth skull-totems with blazing fires
	for s: float in [-1.0, 1.0]:
		var ep: Vector3 = nest_pos + out_dir * 8.6 + right * (7.2 * s)
		ep.y = land.y(ep.x, ep.z)
		place.prop("halloween_bits/post_skull", ep, yaw, 2.6, "none")
		place.flame(ep + Vector3(0, 2.4, 0), 0.7)
		place.lamp(ep + Vector3(0, 2.7, 0), Color(1.0, 0.58, 0.25), 3.0, 15.0)


func _build_grapple_lines(p_camp: Vector2, p_arena: Vector2, p_nest: Vector2, p_nest_front: Vector2) -> void:
	var g1a_2d := p_camp + (p_arena - p_camp).normalized() * 8.5
	var g1b_2d := p_arena + (p_camp - p_arena).normalized() * 14.8
	var g2a_2d := p_arena + (p_nest_front - p_arena).normalized() * 14.5
	var g2b_2d := p_nest_front + (p_arena - p_nest_front).normalized() * 3.0

	var defs := [
		[g1a_2d, g1b_2d, "grapple_camp", "grapple_arena", "camp", "arena"],
		[g2a_2d, g2b_2d, "grapple_arena2", "grapple_nest", "arena", "nest_entry"],
	]
	for d in defs:
		var a := land.on(d[0].x, d[0].y)
		var b := land.on(d[1].x, d[1].y)
		for pt: Vector3 in [a, b]:
			place.turned(pt, [[0.22, 0.0], [0.15, 3.2]], "tree bark", 8, false)
			place.prop("rpg_tools_bits/lantern", pt + Vector3(0, 2.8, 0), 0.0, 0.55, "none")
			place.lamp(pt + Vector3(0, 2.95, 0), Color(1.0, 0.78, 0.28), 2.4, 12.0)
		place.beam(a + Vector3(0, 2.85, 0), b + Vector3(0, 2.85, 0), 0.09, 0.09, "straw mat")
		place.spot(d[2], a, 2.4)
		place.spot(d[3], b, 2.4)
		place.road(d[4], d[2])
		place.road(d[5], d[3])
		place.road(d[2], d[3], "ride")
		grapple_pairs.append({"a": a, "b": b, "spot_a": d[2], "spot_b": d[3]})
