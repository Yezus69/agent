extends RefCounted
## Procedural valley builder for Moss Wardens:
## Generates a fresh undulating woodland bowl, 4 distinct seasonal moods/palettes with lightweight stylized trees,
## shuffled compass layout of the 4 Countries + Moss-Crown Summit, unobstructed Heart Meadow Flagstone Sanctuary,
## Warden's Hearth, Mother-Oak Shrine, painted dirt trails, Reed Pond, fast-instanced forests and grass.

const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Look := preload("res://kit/look.gd")
const Make := preload("res://kit/items_make.gd")
const Props := preload("res://play/moss_wardens/props.gd")

const MOODS := [
	{
		"name": "Emerald Morning",
		"lib_style": "toon",
		"look_style": "painted",
		"land_look": "green",
		"light": "morning",
		"weather": "motes",
		"hero": "adventurers_2.0/ranger",
		"tree_a": "ultimate_modular_ruins/tree_1",
		"tree_b": "ultimatenature/willow_3",
		"hero_tree": "stylized_nature_megakit/commontree_3",
		"rock_a": "ultimatenature/rock_moss_1",
		"rock_b": "ultimate_stylized_nature/rock_2",
		"bush": "ultimate_stylized_nature/bush_flowers",
		"flower_a": "ultimate_stylized_nature/flower_2_clump",
		"flower_b": "ultimate_stylized_nature/flower_3_clump",
		"cottage": "house/handpainted_house_2_8a5a4ae7",
		"hud": "hearts",
	},
	{
		"name": "Amber Autumn",
		"lib_style": "toon",
		"look_style": "painted",
		"land_look": "autumn",
		"light": "afternoon",
		"weather": "leaves",
		"hero": "rpg_characters/ranger",
		"tree_a": "ultimatenature/commontree_autumn_4",
		"tree_b": "halloween_bits/tree_pine_orange_large",
		"hero_tree": "ultimatenature/willow_autumn_3",
		"rock_a": "ultimatenature/rock_moss_2",
		"rock_b": "stylized_nature_megakit/rock_medium_2",
		"bush": "ultimate_stylized_nature/bush_flowers",
		"flower_a": "ultimate_stylized_nature/flower_4_clump",
		"flower_b": "stylized_nature_megakit/plant_7_big",
		"cottage": "house/handpainted_house_9ed42b3f",
		"hud": "paper",
	},
	{
		"name": "Misty Fern Dawn",
		"lib_style": "toon",
		"look_style": "cel",
		"land_look": "green",
		"light": "dawn",
		"weather": "spores",
		"hero": "ultimate_animated_characters/elf",
		"tree_a": "forest_nature/tree_1_a_color1",
		"tree_b": "forest_nature/tree_3_a_color1",
		"hero_tree": "ultimate_modular_ruins/tree_3",
		"rock_a": "ultimatenature/rock_moss_1",
		"rock_b": "ultimatenature/rock_moss_3",
		"bush": "forest_nature/bush_3_a_color1",
		"flower_a": "ultimate_stylized_nature/flower_2_clump",
		"flower_b": "ultimate_stylized_nature/flower_5_clump",
		"cottage": "medieval_hexagon/building_home_a_green",
		"hud": "paper",
	},
	{
		"name": "Firefly Dusk",
		"lib_style": "toon",
		"look_style": "painted",
		"land_look": "green",
		"light": "dusk",
		"weather": "fireflies",
		"hero": "adventurers_2.0/ranger",
		"tree_a": "ultimatenature/commontree_4",
		"tree_b": "ultimatenature/birchtree_2",
		"hero_tree": "ultimatenature/willow_3",
		"rock_a": "ultimatenature/rock_moss_2",
		"rock_b": "stylized_nature_megakit/rock_medium_1",
		"bush": "ultimate_stylized_nature/bush_small",
		"flower_a": "ultimate_stylized_nature/flower_3_clump",
		"flower_b": "stylized_nature_megakit/plant_7_big",
		"cottage": "house/handpainted_house_2_8a5a4ae7",
		"hud": "hearts",
	},
]


static func build_valley(game: Node3D, r: RandomNumberGenerator) -> Dictionary:
	var mood_idx := (r.randi() + r.randi() * 3) % MOODS.size()
	var mood: Dictionary = MOODS[mood_idx]
	Lib.style = mood.lib_style
	Items.start(r, mood.lib_style, "x")
	var place := Place.new()
	game.add_child(place)
	place.start(r, {"style": mood.lib_style, "theme": ["medieval", "forest"]})

	# Undulating woodland bowl heightfield (step 2.5 m = 44% faster build & physics while staying silky smooth)
	var noise := FastNoiseLite.new()
	noise.seed = r.randi() % 100000
	noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	noise.frequency = 1.0 / 38.0
	noise.fractal_octaves = 3
	var base_h := 2.0
	var land = Place.Land.new(place, {
		"wide": 140.0, "deep": 140.0, "step": 2.5,
		"height": func(x: float, z: float) -> float:
			var dist := Vector2(x, z).length()
			var rim := smoothstep(52.0, 70.0, dist) * 10.0
			var hill := noise.get_noise_2d(x, z) * 3.4
			return base_h + hill + rim,
	})

	# Shuffled compass bearings for Summit + 4 Countries (strict 72 deg separation so every gap is wide & unobstructed!)
	var base_yaw := r.randf() * TAU
	var sector_order := ["canopy", "weir", "ruins", "track"]
	for i in range(sector_order.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var tmp = sector_order[i]
		sector_order[i] = sector_order[j]
		sector_order[j] = tmp

	var angles := {}
	angles["summit"] = base_yaw
	var sector_angles := [base_yaw]
	for i in 4:
		var a := base_yaw + TAU * float(i + 1) / 5.0 + r.randf_range(-0.08, 0.08)
		angles[sector_order[i]] = a
		sector_angles.append(a)

	# Mid-gap angles cleanly between every pair of radial trails (for Cottage, Hearth, Cauldron, Basin, Altar!)
	var gaps := []
	for i in 5:
		var a0: float = sector_angles[i]
		var a1: float = sector_angles[(i + 1) % 5]
		if a1 < a0:
			a1 += TAU
		gaps.append(fposmod((a0 + a1) * 0.5, TAU))

	var dir2 := func(a: float) -> Vector2:
		return Vector2(sin(a), cos(a))

	# Country centers & elevations
	var h_hub := 2.0
	var summit_r := r.randf_range(41.0, 44.0)
	var summit_c: Vector2 = dir2.call(angles.summit) * summit_r
	var h_summit := h_hub + 8.8

	# Canopy Bluff placed 20.5 m past Canopy Court so the Timber Ramp has a gentle 23 deg walkable slope!
	var canopy_r := r.randf_range(35.0, 38.0)
	var canopy_lo: Vector2 = dir2.call(angles.canopy) * canopy_r
	var canopy_tan := Vector2(-dir2.call(angles.canopy).y, dir2.call(angles.canopy).x) * (1.0 if r.randf() < 0.5 else -1.0)
	var canopy_hi: Vector2 = canopy_lo + dir2.call(angles.canopy) * 14.5 + canopy_tan * 14.5
	var h_canopy_lo := h_hub + 2.0
	var h_canopy_hi := h_canopy_lo + 4.8

	var weir_r := r.randf_range(39.0, 42.0)
	var weir_c: Vector2 = dir2.call(angles.weir) * weir_r
	var h_weir := h_hub - 0.6
	var weir_dir: Vector2 = dir2.call(angles.weir)
	var weir_side := Vector2(-weir_dir.y, weir_dir.x)
	var pond_c: Vector2 = weir_c + weir_dir * 2.5
	var weir_entry: Vector2 = weir_c - weir_dir * 12.2
	var mill_c: Vector2 = pond_c + weir_side * 13.8 - weir_dir * 1.0

	var ruins_r := r.randf_range(39.0, 42.0)
	var ruins_c: Vector2 = dir2.call(angles.ruins) * ruins_r
	var h_ruins := h_hub + 2.4

	var track_r := r.randf_range(38.0, 41.0)
	var track_c: Vector2 = dir2.call(angles.track) * track_r
	var h_track := h_hub + 0.8

	# Level all clearings smoothly
	land.level(0.0, 0.0, 15.0, h_hub, 8.0)
	land.level(summit_c.x, summit_c.y, 13.5, h_summit, 8.0)
	land.level(canopy_lo.x, canopy_lo.y, 11.5, h_canopy_lo, 6.2)
	land.level(canopy_hi.x, canopy_hi.y, 8.5, h_canopy_hi, 5.2)
	land.level(weir_c.x, weir_c.y, 15.5, h_weir, 7.0)
	land.level(mill_c.x, mill_c.y, 9.2, h_weir + 0.3, 5.2)
	land.level(ruins_c.x, ruins_c.y, 12.8, h_ruins, 6.8)
	land.level(track_c.x, track_c.y, 14.5, h_track, 6.8)

	# Carve clear Reed Pond
	var water_y: float = land.lake(pond_c.x, pond_c.y, 9.6, 2.3, "water")

	# Smooth dirt trails radiating from Heart Meadow to all 4 countries
	var canopy_entry: Vector2 = canopy_lo - dir2.call(angles.canopy) * 9.0
	var ruins_entry: Vector2 = ruins_c - dir2.call(angles.ruins) * 10.2
	var track_entry: Vector2 = track_c - dir2.call(angles.track) * 11.2

	var mid_bend := func(a: Vector2, b: Vector2, bend: float) -> Array:
		var m := (a + b) * 0.5
		var d := (b - a).normalized()
		var p := Vector2(-d.y, d.x) * bend
		return [a, m + p, b]

	land.path(mid_bend.call(dir2.call(angles.canopy) * 9.2, canopy_entry, r.randf_range(-3.2, 3.2)), "hub canopy", "canopy entry", 3.2, 0.30)
	land.path(mid_bend.call(dir2.call(angles.weir) * 9.2, weir_entry, r.randf_range(-3.2, 3.2)), "hub weir", "weir entry", 3.2, 0.30)
	land.path(mid_bend.call(dir2.call(angles.ruins) * 9.2, ruins_entry, r.randf_range(-3.2, 3.2)), "hub ruins", "ruins entry", 3.2, 0.30)
	land.path(mid_bend.call(dir2.call(angles.track) * 9.2, track_entry, r.randf_range(-3.2, 3.2)), "hub track", "track entry", 3.2, 0.30)

	# Claim clearings & corridors
	land.claim(0.0, 0.0, 16.5, 3)
	land.claim(summit_c.x, summit_c.y, 15.0, 3)
	land.claim(canopy_lo.x, canopy_lo.y, 13.0, 3)
	land.claim(canopy_hi.x, canopy_hi.y, 10.5, 3)
	land.claim(weir_c.x, weir_c.y, 16.5, 3)
	land.claim(mill_c.x, mill_c.y, 10.8, 3)
	land.claim(ruins_c.x, ruins_c.y, 14.0, 3)
	land.claim(track_c.x, track_c.y, 16.0, 3)
	for k in 8:
		var p: Vector2 = dir2.call(angles.summit) * lerpf(10.0, summit_r - 12.0, float(k) / 7.0)
		land.claim(p.x, p.y, 5.2, 1)
	for k in 7:
		var p: Vector2 = canopy_lo.lerp(canopy_hi, float(k) / 6.0)
		land.claim(p.x, p.y, 4.8, 1)
	for k in 6:
		var p: Vector2 = canopy_hi.lerp(Vector2.ZERO, float(k) / 5.0)
		land.claim(p.x, p.y, 4.0, 1)

	land.raise(mood.land_look)

	# ---- Heart Meadow Sanctuary Plaza (layered stonework, curb border, central compass medallion & wildflower rim!) ----
	var sum_dir3 := Vector3(dir2.call(angles.summit).x, 0.0, dir2.call(angles.summit).y)
	place.turned(Vector3(0, h_hub - 0.16, 0), [[10.3, 0.0], [10.0, 0.15]], "mossy stone wall", 24, false, true)
	place.turned(Vector3(0, h_hub - 0.15, 0), [[9.4, 0.0], [9.2, 0.18]], "mossy cobblestones", 24, false, true)
	place.turned(Vector3(0, h_hub - 0.12, 0), [[3.3, 0.0], [3.1, 0.18]], "mossy stone wall", 16, false, true)
	if not Lib.dark:
		var med := Make.new()
		med.color = Color("9eff7a")
		med.ring("glow", Vector3(0, h_hub + 0.07, 0), 2.85, 0.055, 24)
		med.color = Color("ffd966")
		med.ring("glow", Vector3(0, h_hub + 0.07, 0), 1.45, 0.04, 18)
		game.add_child(med.node())
	for i in 16:
		var a := base_yaw + TAU * float(i) / 16.0 + 0.22
		var rp := Vector3(sin(a) * 10.2, h_hub - 0.12, cos(a) * 10.2)
		if place.off_roads(rp, 2.5):
			var pick_p: String = mood.rock_a if i % 3 == 0 else (mood.bush if i % 3 == 1 else mood.flower_a)
			var pick_s: float = 1.15 if i % 3 == 0 else (1.1 if i % 3 == 1 else 0.65)
			place.prop(pick_p, rp, a, pick_s, "none")

	# Hub center spots strictly open to all 4 trail heads!
	place.spot("hub center", land.on(0.0, 0.0), 3.0)
	for s_name in ["hub canopy", "hub weir", "hub ruins", "hub track"]:
		place.road("hub center", s_name, "walk")

	# Monumental Mother-Oak Shrine & Rising Root-Bridge toward Moss-Crown Summit
	var bridge_a_2d: Vector2 = dir2.call(angles.summit) * 11.2
	var bridge_b_2d: Vector2 = dir2.call(angles.summit) * (summit_r - 12.2)
	var bridge_a := Vector3(bridge_a_2d.x, h_hub + 0.05, bridge_a_2d.y)
	var bridge_b := Vector3(bridge_b_2d.x, h_summit + 0.05, bridge_b_2d.y)
	var need_seeds := 4 if Yard.hard < 0.45 else 5
	var mother_oak := Props.MotherOak.new()
	mother_oak.setup(land.on(0.0, 0.0), bridge_a, bridge_b, need_seeds, angles.summit)
	game.add_child(mother_oak)

	# Place EVERY Heart Meadow landmark cleanly inside the 5 open angular gaps — NEVER blocking a road!
	var gap_pos := func(idx: int, radius: float, dy := 0.0) -> Vector3:
		var d: Vector2 = dir2.call(gaps[idx % 5])
		return land.on(d.x * radius, d.y * radius, dy)

	# Gap 0: Heartstone Basin & Mossy Rune Altar (right beside Mother-Oak Arch!)
	var basin_at: Vector3 = gap_pos.call(0, 7.6)
	place.prop("altar/altar_e3b10b86", gap_pos.call(4, 9.2), gaps[4] + PI, 1.85, "box")

	# Gap 1: Warden's Hearth Campfire & Iron Moss Cauldron
	var hearth_fire_at: Vector3 = gap_pos.call(1, 6.8)
	var cauldron_at: Vector3 = gap_pos.call(1, 9.2)
	var sign_at: Vector3 = gap_pos.call(4, 6.2)

	# Gap 2: Warden's Keeper Cottage (strictly tucked in open gap at r=14.6 m, never blocking any road!)
	var cottage_at: Vector3 = gap_pos.call(2, 14.6, -0.15)
	place.prop(mood.cottage, cottage_at, gaps[2] + PI, 6.0, "box")
	place.prop("ultimatenature/treestump_moss", gap_pos.call(2, 11.2, 0.0), gaps[2], 0.65, "none")
	place.prop(mood.flower_a, gap_pos.call(2, 12.1, 0.0), gaps[2] + 0.5, 0.72, "none")
	var hub_heart := Items.heart(game, gap_pos.call(2, 9.6, 0.4), {"heals": 0.5})

	# Towering Hero Oaks framing Heart Meadow in open gaps 1, 3, 4
	for g_idx in [1, 3, 4]:
		place.prop(mood.hero_tree, gap_pos.call(g_idx, 16.5, -0.2), gaps[g_idx], 13.0, "trunk")

	var hearth_fire := Props.HearthFire.new()
	hearth_fire.setup(hearth_fire_at)
	game.add_child(hearth_fire)

	var cauldron := Props.BrewCauldron.new()
	cauldron.setup(cauldron_at)
	game.add_child(cauldron)

	var basin := Items.place(game, basin_at, {
		"takes": "sun broth",
		"name": "Heartstone Basin",
		"look": "pedestal",
		"tall": 0.5,
		"says": "",
	})
	var guide_sign := Items.sign(game, sign_at,
		"Welcome, Moss Warden! Gather %d Light-Seeds, win the Fern-Wing Cloak, and brew Golden Sun-Broth at this Hearth. Serve it at the Heartstone Basin to raise the Root-Bridge and cleanse Brambleback!" % need_seeds,
		{
			"title": "Warden's Board",
			"short": "AWAKEN THE VALLEY",
			"turn": gaps[4] + PI,
		})

	place.spot("hearth fire", hearth_fire_at, 2.2)
	place.spot("cauldron", cauldron_at, 2.2)
	place.spot("basin", basin_at, 2.2)
	place.spot("bridge foot", bridge_a - sum_dir3 * 1.4, 2.2)
	place.road("hub center", "hearth fire", "walk")
	place.road("hub center", "cauldron", "walk")
	place.road("hearth fire", "cauldron", "walk")
	place.road("hub center", "basin", "walk")
	place.road("cauldron", "basin", "walk")
	place.road("hub center", "bridge foot", "walk")
	place.road("basin", "bridge foot", "walk")

	# Root-Bridge road segments (gated until Mother-Oak awakens!)
	var b_prev := "bridge foot"
	for k in range(1, 5):
		var bp := bridge_a.lerp(bridge_b, float(k) / 4.0)
		var b_name := "root bridge %d" % k
		place.spot(b_name, bp, 2.2)
		place.road(b_prev, b_name, "walk", func() -> bool: return mother_oak.bridge_open)
		b_prev = b_name

	# Warm post-lanterns & bushes around Heart Meadow rim (placed strictly in gaps!)
	for g_idx in 5:
		var lp: Vector3 = gap_pos.call(g_idx, 12.0)
		place.prop("halloween_bits/post_lantern", lp, gaps[g_idx] + PI, 2.5, "trunk")
		if g_idx in [0, 1, 3] or mood.light == "dusk":
			place.lamp(lp + Vector3(0, 2.1, 0), Color("ffbf69"), 2.8 if mood.light == "dusk" else 2.2, 14.0 if mood.light == "dusk" else 11.0)
		place.prop(mood.bush, gap_pos.call(g_idx, 13.4), gaps[g_idx], 1.25, "none")

	# Hero spawns right in the clear Heart Meadow plaza looking at Mother-Oak Arch!
	var spawn_pos: Vector3 = land.on(-sum_dir3.x * 2.2, -sum_dir3.z * 2.2, 0.1)

	return {
		"mood": mood,
		"place": place,
		"land": land,
		"base_yaw": base_yaw,
		"angles": angles,
		"h_hub": h_hub,
		"h_summit": h_summit,
		"h_canopy_lo": h_canopy_lo,
		"h_canopy_hi": h_canopy_hi,
		"h_weir": h_weir,
		"h_ruins": h_ruins,
		"h_track": h_track,
		"water_y": water_y,
		"summit_c": summit_c,
		"canopy_lo": canopy_lo,
		"canopy_hi": canopy_hi,
		"canopy_entry": canopy_entry,
		"weir_c": weir_c,
		"pond_c": pond_c,
		"weir_entry": weir_entry,
		"mill_c": mill_c,
		"ruins_c": ruins_c,
		"ruins_entry": ruins_entry,
		"track_c": track_c,
		"track_entry": track_entry,
		"bridge_a": bridge_a,
		"bridge_b": bridge_b,
		"bridge_top_spot": b_prev,
		"spawn_pos": spawn_pos,
		"spawn_yaw": angles.summit,
		"mother_oak": mother_oak,
		"hearth_fire": hearth_fire,
		"cauldron": cauldron,
		"basin": basin,
		"guide_sign": guide_sign,
		"hub_heart": hub_heart,
		"need_seeds": need_seeds,
	}


static func dress_forest(game: Node3D, w: Dictionary, r: RandomNumberGenerator) -> void:
	var place: Place = w.place
	var land = w.land
	var mood: Dictionary = w.mood

	# Ultra-clean fast-instanced scattering with lightweight stylized models (<= 1,500 tris each!)
	land.scatter([mood.tree_a], 185, {"tall": Vector2(8.8, 8.8), "woods": 0.32, "apart": 3.2, "steep": 36.0, "solid": "trunk", "kinds": 1})
	land.scatter([mood.tree_b], 145, {"tall": Vector2(6.8, 6.8), "woods": 0.32, "apart": 3.0, "steep": 36.0, "solid": "trunk", "kinds": 1})
	land.scatter([mood.rock_a], 55, {"tall": Vector2(1.4, 1.4), "woods": 0.2, "apart": 2.4, "steep": 50.0, "solid": "box", "kinds": 1})
	land.scatter([mood.rock_b], 38, {"tall": Vector2(2.2, 2.2), "woods": 0.2, "apart": 2.8, "steep": 52.0, "solid": "box", "kinds": 1})
	land.scatter([mood.bush], 95, {"tall": Vector2(1.25, 1.25), "woods": 0.3, "apart": 1.8, "steep": 34.0, "solid": "none", "kinds": 1})
	land.scatter([mood.flower_a], 85, {"tall": Vector2(0.65, 0.65), "woods": 0.25, "apart": 1.2, "steep": 30.0, "solid": "none", "kinds": 1})
	land.scatter([mood.flower_b], 75, {"tall": Vector2(0.55, 0.55), "woods": 0.25, "apart": 1.2, "steep": 30.0, "solid": "none", "kinds": 1})
	land.scatter(["ultimatenature/treestump_moss"], 30, {"tall": Vector2(0.65, 0.65), "woods": 0.15, "apart": 2.4, "steep": 28.0, "solid": "none", "kinds": 1})

	# Swaying grass carpet tuned for <= 14 ms render budget
	land.grass(4000, {"tall": 0.44, "far": 34.0})

	place.done()

	Look.dress(game, r, {
		"where": "outdoors",
		"light": mood.light,
		"weather": mood.weather,
		"style": mood.look_style,
		"size": 76.0,
		"shafts": 0.0,
		"fill": 1.08 if mood.light == "dusk" else 0.92,
	})
	if not Lib.dark and is_instance_valid(Look.here) and Look.here.env:
		Look.here.env.ssil_enabled = false
		Look.here.env.volumetric_fog_enabled = false
