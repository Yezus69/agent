extends RefCounted
## Procedural Alpine Expedition World builder: terrain, Frozen Lake vs Timber Woods, 3 enterable timber Huts,
## tiered Glacier Wall, crystalline Blue Ice Caves, White Bear Arena, Stormy Valley Canyon, and Cut-Off Village.

const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")
const Boss := preload("res://kit/boss.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const Hazards := preload("res://play/frost_sled/hazards.gd")


static func build_world(game: Node3D, r: RandomNumberGenerator) -> Dictionary:
	var out := {}
	var place := Place.new()
	game.add_child(place)
	var style_pick: String = ["toon", "painted"][r.randi() % 2]
	place.start(r, {"style": style_pick, "theme": ["medieval", "nature", "winter"]})
	Items.start(r, style_pick, "x")
	out.place = place
	out.style = style_pick

	# Seed-varying layout topology
	var side := 1.0 if r.randf() < 0.5 else -1.0          # +1: Lake East / Woods West; -1: mirrored
	var grotto_side := 1.0 if r.randf() < 0.5 else -1.0   # Blue Cave crystal grotto branch side
	var canyon_dir := 1.0 if r.randf() < 0.5 else -1.0    # Stormy Valley S-curve direction
	var canyon_amp := r.randf_range(26.0, 38.0) * canyon_dir
	var base_x := r.randf_range(-10.0, 10.0)
	var lake_x := side * r.randf_range(34.0, 44.0)
	var lake_z := r.randf_range(76.0, 88.0)
	var woods_x := -side * r.randf_range(34.0, 44.0)
	var hut2_x := r.randf_range(-6.0, 6.0)
	var village_x := canyon_amp * 0.34
	var village_z := r.randf_range(-150.0, -142.0)

	# Weather & atmosphere roll (affects lake thin-ice fragility, cold drain, and optimal route!)
	var w_modes := [
		{"id": "freeze", "name": "Bitter Freeze", "light": "winter", "weather": "white", "thaw": 0.62, "cold": 1.28, "best": "lake",
			"desc": "Lake ice is thick & fast; deep cold in the timber woods."},
		{"id": "aurora", "name": "Polar Aurora", "light": "polar", "weather": "snow", "thaw": 0.70, "cold": 1.35, "best": "lake",
			"desc": "Clear polar freeze: Frozen Lake is solid and direct."},
		{"id": "snowfall", "name": "Heavy Snowfall", "light": "winter", "weather": "snow", "thaw": 1.30, "cold": 1.05, "best": "woods",
			"desc": "Snow squall weakens lake ice; Timber Woods offer shelter."},
		{"id": "thaw", "name": "Storm Thaw", "light": "storm", "weather": "snow", "thaw": 1.80, "cold": 0.95, "best": "woods",
			"desc": "Warm storm wind cracks lake ice quickly! Take the Timber Woods."},
	]
	var weather: Dictionary = w_modes[r.randi() % w_modes.size()]
	out.weather = weather
	out.side = side
	out.grotto_side = grotto_side
	out.canyon_amp = canyon_amp

	# ---- 1. TERRAIN HEIGHTFIELD (240 m x 360 m, step 3.0 m) ----------------------------------------------------------
	var noise := FastNoiseLite.new()
	noise.seed = r.randi() % 100000
	noise.frequency = 0.018
	noise.fractal_octaves = 3

	var h_fn := func(x: float, z: float) -> float:
		var n := noise.get_noise_2d(x, z)
		# South Leg-1 valley (z > 8)
		if z > 8.0:
			var base_h := 6.0 + n * 4.2
			# Gentle rim ridges on far left/right
			var rim := smoothstep(65.0, 112.0, absf(x)) * 22.0
			# Slight hill swell along the Woods trail side
			var woods_hill := smoothstep(42.0, 10.0, absf(x - woods_x)) * smoothstep(20.0, 68.0, z) * smoothstep(118.0, 74.0, z) * 4.5
			return base_h + rim + woods_hill
		# Glacier wall transition (z from 8 down to -18): keep corridor flat at base height so sculpted 3-tier ice wall stands cleanly proud!
		elif z > -18.0:
			var rim := smoothstep(26.0, 75.0, absf(x)) * 22.0
			var corridor := smoothstep(22.0, 14.0, absf(x))
			var natural_t := smoothstep(6.0, -14.0, z)
			var wall_t := smoothstep(-14.0, -17.5, z)
			var t := lerpf(natural_t, wall_t, corridor)
			return lerpf(6.8, 22.0, t) + n * 1.2 * (1.0 - corridor) + rim
		# Glacier Caves & White Bear Arena plateau (z from -18 to -78: stays at arena height under summit stairs!)
		elif z > -78.0:
			var rim := smoothstep(28.0, 80.0, absf(x)) * 16.0
			return 23.0 + n * 1.1 + rim
		# Summit Ridge (z from -78 to -96): smooth steep cliff drop into canyon
		elif z > -96.0:
			var t := smoothstep(-78.0, -82.0, z)
			var drop := smoothstep(-90.5, -96.0, z)
			var rim := smoothstep(24.0, 78.0, absf(x)) * 12.0
			return lerpf(lerpf(23.5, 30.0, t), 10.0, drop) + rim + n * 0.8
		# Stormy Valley Canyon down to Cut-Off Village & Northern Alpine Cirque Backdrop (z <= -96)
		else:
			var t := clampf((-96.0 - z) / 54.0, 0.0, 1.0)
			# S-curve canyon center X
			var cx := sin(t * PI * 1.25) * canyon_amp * 0.82 + lerpf(0.0, village_x, t)
			var d_canyon := absf(x - cx)
			var floor_y := lerpf(7.5, -2.5, smoothstep(0.0, 0.52, t))
			floor_y = lerpf(floor_y, 4.0, smoothstep(0.68, 0.94, t))
			var walls := smoothstep(22.0, 68.0, d_canyon) * 34.0
			# Sweeping northern mountain cirque behind the Cut-Off Village (generous snow buffer, zero world-edge horizon!)
			var north_rim := smoothstep(-166.0, -180.0, z) * (34.0 + 10.0 * absf(sin(x * 0.055)))
			return floor_y + walls + north_rim + n * 2.4

	var land = Place.Land.new(place, {"wide": 210.0, "deep": 360.0, "step": 3.5, "height": h_fn})
	out.land = land

	# Level key sites cleanly so buildings & mechanics sit flush with zero floating
	var base_z := 146.0
	var base_y: float = land.level(base_x, base_z, 18.0, 6.5, 9.0)
	land.claim(base_x, base_z, 21.0, 3)

	# Frozen Lake basin (flat solid ice sheet over sunken lake floor)
	var lake_rad := 26.0
	var lake_y := 2.4
	land.level(lake_x, lake_z, lake_rad, lake_y, 10.0)
	land.claim(lake_x, lake_z, lake_rad + 3.0, 2)

	# Glacier Base Camp plateau (Hut 2)
	var hut2_z := 16.0
	var hut2_y: float = land.level(hut2_x, hut2_z, 15.0, 7.0, 8.0)
	land.claim(hut2_x, hut2_z, 18.0, 3)

	# Glacier Cave plateau (strictly north of z=-16) + Side Crystal Grotto floor + White Bear Arena (edge >= 4.5 > step*0.75!)
	land.level(0.0, -33.0, 12.5, 22.0, 4.5)
	land.level(grotto_side * 16.0, -32.0, 8.5, 22.0, 4.5)
	land.claim(0.0, -33.0, 20.0, 3)
	land.claim(grotto_side * 16.0, -32.0, 12.0, 3)
	land.claim(hut2_x, -5.0, 16.0, 3)
	land.claim(0.0, -10.0, 16.0, 3)
	var arena_z := -59.0
	var arena_y: float = land.level(0.0, arena_z, 10.0, 23.5, 4.5)
	land.claim(0.0, arena_z, 14.0, 3)

	# Summit Glider Hut 3 plateau (edge=4.5 > step*0.75; flat z=-82..-94; blend z=-77.5..-82; stairs z=-68..-81.5 stay proud!)
	var hut3_z := -88.0
	var hut3_y: float = land.level(0.0, hut3_z, 6.2, 30.0, 4.5)
	land.claim(0.0, hut3_z, 13.0, 3)

	# Cut-Off Village basin
	var village_y: float = land.level(village_x, village_z, 25.0, 4.0, 12.0)
	land.claim(village_x, village_z, 29.0, 3)

	# Grade smooth sled trails with a clean Y-fork (shared stem -> fork_start -> Frozen Lake OR Timber Woods!)
	var sled_x := base_x + side * 6.0
	var fork_pt := Vector2(sled_x * 0.5, 122.0)
	var stem_pts := [
		Vector2(sled_x, base_z - 2.0),
		fork_pt,
	]
	var lake_pts := [
		fork_pt,
		Vector2(lerpf(fork_pt.x, lake_x, 0.65), 108.0),
		Vector2(lake_x + side * 5.0, lake_z + 14.0),
		Vector2(lake_x - side * 4.0, lake_z - 14.0),
		Vector2(lerpf(hut2_x, lake_x, 0.55), 38.0),
		Vector2(hut2_x, hut2_z + 6.0),
	]
	var woods_pts := [
		fork_pt,
		Vector2(lerpf(fork_pt.x, woods_x, 0.70), 108.0),
		Vector2(woods_x - side * 6.0, 88.0),
		Vector2(woods_x + side * 6.0, 62.0),
		Vector2(lerpf(hut2_x, woods_x, 0.62), 36.0),
		Vector2(hut2_x, hut2_z + 6.0),
	]
	land.claim(sled_x, base_z - 10.0, 12.0, 1)
	land.path(stem_pts, "sled_dock", "fork_start", 6.8, 0.25, true)
	land.path(lake_pts, "fork_lake", "hut2_lake", 6.8, 0.25, true)
	land.path(woods_pts, "fork_woods", "hut2_woods", 6.4, 0.30, true)

	# Curate clean winter surfaces (avoid muddy/striped snow_04/05 and mossy desert rocks!)
	var snow_ids := ["snow/snow_01_diff", "snow/snow_02_diff", "snow/snow_field_aerial_col"]
	var rock_ids := ["rock_cliff/dark_rock_diff", "rock_cliff/seaside_rock_diff", "rock_cliff/rock_boulder_dry_diff"]
	var pick_snow: String = snow_ids[r.randi() % snow_ids.size()]
	var pick_rock: String = rock_ids[r.randi() % rock_ids.size()]
	var clean_snow_mat: StandardMaterial3D = Lib.surface(pick_snow, place.q, 6.0).duplicate()
	var clean_rock_mat: StandardMaterial3D = Lib.surface(pick_rock, place.q, 5.0).duplicate()
	var path_snow_mat: StandardMaterial3D = Lib.surface("snow/snow_floor_diff", place.q, 4.0).duplicate()
	place.give("clean_snow", clean_snow_mat)
	place.give("alpine_rock", clean_rock_mat)
	place.give("path_snow", path_snow_mat)
	var ice_floor_mat: StandardMaterial3D = Lib.surface("snow/snow_02_diff", place.q, 4.0).duplicate()
	ice_floor_mat.albedo_color = Color(0.76, 0.90, 1.0)
	place.give("ice_floor", ice_floor_mat)
	var ice_wall_mat: StandardMaterial3D = Lib.surface("rock_cliff/marble_cliff_05_diff", place.q, 4.5).duplicate()
	ice_wall_mat.albedo_color = Color(0.32, 0.62, 0.90)
	ice_wall_mat.roughness = 0.25
	place.give("ice_wall", ice_wall_mat)
	var ice_ceil_mat: StandardMaterial3D = ice_wall_mat.duplicate()
	ice_ceil_mat.albedo_color = Color(0.20, 0.44, 0.72)
	place.give("ice_ceil", ice_ceil_mat)
	var roof_snow_mat: StandardMaterial3D = Lib.surface("snow/snow_01_diff", place.q, 4.0).duplicate()
	roof_snow_mat.albedo_color = Color(0.94, 0.97, 1.0)
	place.give("roof_snow", roof_snow_mat)
	var cabin_log_mat: StandardMaterial3D = Lib.surface("planks", place.q, 3.0).duplicate()
	cabin_log_mat.albedo_color = Color(0.66, 0.42, 0.26)
	place.give("cabin_log", cabin_log_mat)

	# Raise terrain with crisp sculpted alpine snow look (rich shadows, never blown-out pure white!)
	var snow_look := {
		"flat": "clean_snow", "steep": "alpine_rock", "path": "path_snow", "shore": "clean_snow", "top": "clean_snow",
		"root": Color(0.50, 0.58, 0.68), "tip": Color(0.80, 0.86, 0.94),
		"tint": Color(0.84, 0.89, 0.96), "tint2": Color(0.74, 0.82, 0.92), "steep_tint": Color(0.62, 0.68, 0.78),
		"path_tint": Color(0.68, 0.75, 0.84),
	}
	land.raise(snow_look, 18.0)

	# ---- 2. FROZEN LAKE SURFACE, ICE ZONE & THIN-ICE SLABS -----------------------------------------------------------
	var lake_center := Vector3(lake_x, lake_y, lake_z)
	_build_frozen_lake(game, place, lake_center, lake_rad, weather.thaw, r, out)

	# ---- 3. ENTERABLE TIMBER HUTS (Hut 1 Base Camp, Hut 2 Glacier Base, Hut 3 Summit) --------------------------------
	var hut1_pos := Vector3(base_x - side * 7.5, base_y, base_z + 2.0)
	var hut1_yaw := -PI * 0.5 if side > 0.0 else PI * 0.5  # door (-z) faces directly onto the Base Camp yard!
	out.hut1 = _build_hut(place, hut1_pos, hut1_yaw, "Base Camp Hut", true, false, r)

	var hut2_pos := Vector3(hut2_x - side * 7.0, hut2_y, hut2_z)
	var hut2_yaw := -PI * 0.5 if side > 0.0 else PI * 0.5
	out.hut2 = _build_hut(place, hut2_pos, hut2_yaw, "Glacier Base Hut", false, true, r)

	var hut3_pos := Vector3(-side * 5.2, hut3_y, hut3_z + 2.0)
	var hut3_yaw := -PI * 0.5 if side > 0.0 else PI * 0.5
	out.hut3 = _build_hut(place, hut3_pos, hut3_yaw, "Summit Glider Hut", false, false, r)

	# Key positions at Base Camp
	out.hero_start = Vector3(base_x, base_y + 0.2, base_z + 5.0)
	out.sled_start = Vector3(base_x + side * 6.0, base_y + 0.15, base_z - 2.0)
	out.sled_yaw = 0.0  # faces -z (North toward the pass)
	out.woodpile_pos = Vector3(base_x + side * 5.5, base_y, base_z + 8.0)
	out.hut2_yard = Vector3(hut2_x, hut2_y, hut2_z + 3.0)
	out.hut2_sled_park = Vector3(hut2_x + side * 5.5, hut2_y + 0.15, hut2_z + 4.5)
	out.hut3_yard = Vector3(0.0, hut3_y, hut3_z)

	# Base Camp yard atmosphere: lantern posts (only key landmarks emit real OmniLights to keep draw <15ms!)
	place.lamp_post(out.sled_start + Vector3(side * 3.5, 0.0, 2.5), 3.4, Color(1.0, 0.78, 0.42), true)
	place.lamp_post(out.hut1.door_out + Vector3(0.0, 0.0, 3.0), 3.2, Color(1.0, 0.78, 0.42), false)
	place.lamp_post(out.hut2.door_out + Vector3(0.0, 0.0, 3.0), 3.2, Color(1.0, 0.78, 0.42), false)
	place.lamp_post(out.hut3.door_out + Vector3(0.0, 0.0, 2.5), 3.2, Color(1.0, 0.78, 0.42), true)

	# Trail fork signpost & warming trailside campfire midway on the Woods route
	var fork_world: Vector3 = land.on(fork_pt.x, fork_pt.y)
	Items.sign(game, fork_world + Vector3(0, 0, -2.5), "Frozen Lake to the %s — Timber Woods to the %s." % ["East" if side > 0 else "West", "West" if side > 0 else "East"], {
		"short": "LAKE / WOODS",
		"title": "Pass Trailhead",
		"turn": PI,
	})
	# Trail lanterns & red alpine marker poles framing BOTH sled routes (wide ±8m off trail so sled never clips them!)
	var red_flag_mat := StandardMaterial3D.new()
	red_flag_mat.albedo_color = Color(0.92, 0.22, 0.18)
	red_flag_mat.emission_enabled = true
	red_flag_mat.emission = Color(0.85, 0.2, 0.15)
	red_flag_mat.emission_energy_multiplier = 0.45
	place.give("trail_red", red_flag_mat)
	for i in range(2, lake_pts.size() - 1):
		var pt: Vector2 = lake_pts[i]
		var lp: Vector3 = land.on(pt.x, pt.y)
		place.lamp_post(lp + Vector3(side * 8.2, 0.0, 0.0), 3.1, Color(0.68, 0.9, 1.0), false)
		_trail_pole(place, lp + Vector3(-side * 8.2, 0.0, 0.0))
	for i in range(2, woods_pts.size() - 1):
		var pt: Vector2 = woods_pts[i]
		var wp: Vector3 = land.on(pt.x, pt.y)
		place.lamp_post(wp + Vector3(-side * 7.8, 0.0, 0.0), 3.1, Color(1.0, 0.78, 0.42), false)
		_trail_pole(place, wp + Vector3(side * 7.8, 0.0, 0.0))

	out.lake_mid = Vector3(lake_x, lake_y + 0.1, lake_z)
	out.woods_mid = land.on(woods_x, 76.0)

	# Midway warming campfire along Timber Woods trail & outdoor Glacier Base Hut 2 yard campfire
	out.woods_fire_pos = land.on(woods_x + side * 5.0, 72.0)
	var woods_fire := Hazards.CampFire.new()
	woods_fire.position = out.woods_fire_pos
	game.add_child(woods_fire)
	woods_fire.setup("woods campfire", "camp fire", true, true)
	var hut2_yard_fire := Hazards.CampFire.new()
	hut2_yard_fire.position = out.hut2_yard + Vector3(side * 3.8, 0.0, -1.6)
	game.add_child(hut2_yard_fire)
	hut2_yard_fire.setup("glacier base campfire", "camp fire", true, true)
	out.fires = [woods_fire, hut2_yard_fire]

	# ---- 4. LEG 2A: TIERED GLACIER WALL (Vertical blue-ice climb panels, narrow ledges & avalanche) ------------------
	var wall_base := Vector3(hut2_x, hut2_y, 2.5)
	out.glacier = _build_glacier_wall(game, place, wall_base, 22.0, side, r)
	out.fires.append(out.glacier.brazier)

	# ---- 5. LEG 2B: CRYSTALLINE BLUE ICE CAVES (Vaulted ice hall, side Crystal Grotto, IceBarrier, Frost Gate) -------
	var cave_entry := Vector3(0.0, 22.0, -17.5)
	out.cave = _build_blue_caves(game, place, cave_entry, grotto_side, r)

	# ---- 6. LEG 2C: WHITE BEAR ARENA & RAMP TO SUMMIT HUT 3 ----------------------------------------------------------
	out.arena_center = Vector3(0.0, arena_y, arena_z)
	_build_bear_arena_and_summit(game, place, out.arena_center, out.hut3_yard, side, r, out)

	# ---- 7. LEG 3: GLIDER LAUNCH RAMP, STORMY VALLEY THERMALS, ROCK SPIRES & CUT-OFF VILLAGE -------------------------
	var launch_pos := Vector3(0.0, hut3_y + 1.0, -92.5)
	out.launch_pos = launch_pos
	out.village_center = Vector3(village_x, village_y, village_z)
	_build_stormy_valley_and_village(game, place, land, launch_pos, out.village_center, canyon_amp, r, out)

	# ---- 8. LOOSE RIGIDBODY3D PROPS (Firewood logs, Medicine Case, Supply Crates & Barrels) --------------------------
	out.firewood_logs = []
	for i in 3:
		var log_item := Hazards.LooseItem.new()
		log_item.position = out.woodpile_pos + Vector3((i - 1) * 0.75, 0.25, (i % 2) * 0.45)
		game.add_child(log_item)
		log_item.setup("firewood", "survival/woodlog", 0.36, 12.0, true, Vector3(0.32, 0.28, 0.9))
		log_item.set_highlight(true, Color(1.0, 0.72, 0.28))
		out.firewood_logs.append(log_item)

	# Frozen Medicine Case sits on the shelf/table inside Hut 1 (crisp handheld alpine rescue case!)
	var med_case := Hazards.LooseItem.new()
	med_case.position = out.hut1.med_pos + Vector3(0, 0.2, 0)
	game.add_child(med_case)
	med_case.setup("medicine case", "survival/firstaidkit_hard", 0.24, 8.0, true, Vector3(0.36, 0.26, 0.20), Color(0.95, 0.26, 0.22))
	med_case.state = "cold"
	out.med_case = med_case

	# Loose pushable supply crates & barrels near Base Camp sled dock, Hut 2 yard, and Village!
	var crate_spots := [
		out.sled_start + Vector3(-side * 3.0, 0.3, 1.5),
		out.sled_start + Vector3(side * 3.0, 0.3, -1.8),
		out.sled_start + Vector3(side * 2.8, 0.3, -5.5),
		out.hut2_yard + Vector3(side * 2.6, 0.3, 2.0),
		out.hut2_yard + Vector3(-side * 2.6, 0.3, -1.5),
		out.village_center + Vector3(5.0, 0.3, 3.0),
	]
	out.crates = []
	for i in crate_spots.size():
		var cr := Hazards.LooseItem.new()
		cr.position = crate_spots[i]
		game.add_child(cr)
		var mdl := "medieval_village_megakit/prop_crate" if i % 2 == 0 else "dungeon_remastered/barrel_small"
		cr.setup("supply crate" if i % 2 == 0 else "oil barrel", mdl, 0.85, 18.0, false, Vector3(0.78, 0.82, 0.78))
		out.crates.append(cr)

	# ---- 9. FOES: WOLF PACK & WHITE BEAR BOSS ------------------------------------------------------------------------
	out.wolves = _spawn_wolves(game, land, woods_pts, lake_center, side, r)
	out.bear = _spawn_white_bear(game, out.arena_center, r)

	# ---- 10. ULTRA-FAST BATCHED MULTI-MESH ALPINE FOREST & ROCKS (~15 MultiMeshes total vs 1,500!) ------------------
	var tree_where := func(x: float, z: float) -> float:
		if z < -12.0 and z > -96.0:
			return 0.04 if absf(x) < 28.0 else 0.78
		if z < -160.0:
			return 0.85
		return 0.92
	_scatter_batched(place, land, r, "stylized_nature_megakit/pine_1", 210, {
		"tall": Vector2(7.0, 12.5), "solid": "trunk", "steep": 36.0, "apart": 4.2, "woods": 0.30, "far": 120.0, "shadow": false, "where": tree_where,
	})
	_scatter_batched(place, land, r, "ultimatenature/pinetree_snow_2", 220, {
		"tall": Vector2(6.5, 11.5), "solid": "trunk", "steep": 36.0, "apart": 4.0, "woods": 0.32, "far": 125.0, "shadow": true, "where": tree_where,
	})
	_scatter_batched(place, land, r, "ultimatenature/bush_snow_1", 95, {
		"tall": Vector2(1.1, 2.1), "solid": "none", "steep": 34.0, "apart": 3.0, "woods": 0.28, "far": 65.0, "shadow": false,
	})
	_scatter_batched(place, land, r, "ultimatenature/rock_4", 90, {
		"tall": Vector2(1.0, 2.8), "solid": "box", "steep": 58.0, "apart": 4.2, "woods": 0.25, "far": 100.0, "shadow": false,
	})

	# ---- 11. BUILD COMPLETE TRUTH SPOT & ROAD GRAPH FOR TEACHER ------------------------------------------------------
	_build_spots_and_roads(place, land, out, lake_pts, woods_pts)

	# Finalize Place geometry & send spots/roads to Yard
	place.done(true)

	# ---- 12. ATMOSPHERIC WINTER LIGHTING, SNOW WEATHER & COHESIVE STYLE ----------------------------------------------
	var look_style: String = ["real", "painted", "cel"][r.randi() % 3]
	Look.dress(game, r, {
		"where": "both",
		"light": weather.light,
		"weather": weather.weather,
		"style": look_style,
		"rooms": place.insides,
		"fog": 0.40,
		"shafts": 0.0,
		"size": 55.0,
	})
	out.look_style = look_style
	return out


## Deterministic MultiMesh scatter: 1 Lib.make() + 3 Z-zone MultiMeshInstance3Ds per model -> 10x fewer draw calls & 3x faster build!
static func _scatter_batched(place, land, r: RandomNumberGenerator, model_id: String, tries: int, o: Dictionary) -> void:
	var entry: Dictionary = place.find(model_id)
	if entry.is_empty():
		return
	var tall: Vector2 = o.get("tall", Vector2(5.0, 9.0))
	var solid: String = o.get("solid", "trunk")
	var most: float = o.get("steep", 34.0)
	var apart: float = o.get("apart", 3.0)
	var woods: float = o.get("woods", 0.35)
	var far: float = o.get("far", 140.0)
	var shadow: bool = o.get("shadow", true)
	var where: Callable = o.get("where", Callable())
	var sink: float = o.get("sink", 0.14)
	var g := FastNoiseLite.new()
	g.seed = r.randi() % 100000
	g.frequency = 0.035

	var bands: Array = [[], [], []]  # 0: South valley (z>20), 1: Glacier/Peak (-94..20), 2: North Canyon/Village (z<-94)
	var hw: float = land.wide * 0.5 - 2.0
	var hd: float = land.deep * 0.5 - 2.0
	for _i in tries:
		var x := r.randf_range(-hw, hw)
		var z := r.randf_range(-hd, hd)
		var luck := r.randf()
		var grow := r.randf()
		var turn := r.randf() * TAU
		if land._busy(x, z) != 0 or g.get_noise_2d(x, z) * 1.6 + 0.35 < woods * luck * 1.4:
			continue
		var h: float = land.y(x, z)
		if h < maxf(o.get("above", -1e9), land.sea_at + 0.3) or land.steep(x, z) > most:
			continue
		if where.is_valid() and luck > float(where.call(x, z)):
			continue
		var t := lerpf(tall.x, tall.y, grow * grow)
		var size: Vector3 = place.size_of(entry, t)
		var crown := maxf(size.x, size.z) * 0.45
		if crown > 0.9 and range(8).any(func(k): return land._busy(x + sin(k * PI / 4.0) * crown, z + cos(k * PI / 4.0) * crown) in [1, 3]):
			continue
		var pos := Vector3(x, h - sink, z)
		var in_play := absf(x) < 68.0 and z > -158.0
		if in_play and solid == "box":
			place.block(pos, size, turn)
		elif in_play and solid == "trunk":
			var c := CylinderShape3D.new()
			c.radius = clampf(minf(size.x, size.z) * 0.08, 0.14, 0.55)
			c.height = maxf(size.y * 0.68, 1.0)
			place.shape(c, Transform3D(Basis(), pos + Vector3(0, c.height * 0.5, 0)))
		if apart > 0.5:
			land.claim(x, z, apart, 4)
		if place.seen:
			var bidx := 0 if z > 20.0 else (1 if z >= -94.0 else 2)
			bands[bidx].append(Transform3D(Basis(Vector3.UP, turn).scaled(Vector3.ONE * t), pos))

	if not place.seen:
		return
	var proto: Node3D = Lib.make(entry, 1.0)
	if proto == null:
		return
	var sub_meshes: Array = place._meshes(proto)
	for sub in sub_meshes:
		var mi: MeshInstance3D = sub[0]
		var local_t: Transform3D = sub[1]
		var mesh: Mesh = mi.mesh
		var over: Material = mi.material_override
		if over == null and mi.get_surface_override_material_count() > 0 and mi.get_surface_override_material(0):
			mesh = mesh.duplicate()
			for s in mesh.get_surface_count():
				if mi.get_surface_override_material(s):
					mesh.surface_set_material(s, mi.get_surface_override_material(s))
		for b_list: Array in bands:
			if b_list.is_empty():
				continue
			var mm := MultiMesh.new()
			mm.transform_format = MultiMesh.TRANSFORM_3D
			mm.mesh = mesh
			mm.instance_count = b_list.size()
			for k in b_list.size():
				var wt: Transform3D = b_list[k]
				mm.set_instance_transform(k, wt * local_t)
			var mmi := MultiMeshInstance3D.new()
			mmi.multimesh = mm
			if over:
				mmi.material_override = over
			mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			if far > 0.0:
				mmi.visibility_range_end = far
				mmi.visibility_range_end_margin = far * 0.12
				mmi.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_DISABLED
			place.add_child(mmi)
	proto.free()


static func _trail_pole(place, at: Vector3) -> void:
	place.turned(at, [[0.06, 0.0], [0.05, 2.5]], "wood", 6, false)
	place.box(at + Vector3(0.32, 2.05, 0.0), Vector3(0.62, 0.36, 0.05), "trail_red", 0.0, "", false)


static func _build_frozen_lake(game: Node3D, place, center: Vector3, rad: float, thaw_m: float, r: RandomNumberGenerator, out: Dictionary) -> void:
	# Shimmering solid arctic-blue lake ice surface covering the lake basin (high contrast vs white snow!)
	var ice_mat := StandardMaterial3D.new()
	ice_mat.albedo_color = Color(0.42, 0.74, 0.94, 0.94)
	ice_mat.roughness = 0.10
	ice_mat.metallic = 0.12
	ice_mat.clearcoat_enabled = true
	ice_mat.clearcoat = 0.85
	place.give("lake_ice", ice_mat)
	place.box(center + Vector3(0, -0.22, 0), Vector3(rad * 1.9, 0.26, rad * 1.9), "lake_ice", 0.0, "b", true)
	# Slippery ice zone over the entire lake!
	place.zone("ice", center + Vector3(0, -0.2, 0), Vector3(rad * 1.85, 2.5, rad * 1.85))

	# 5 Thin-Ice hazard slabs scattered across the lake (some offset so fast curving sled can weave!)
	out.thin_ice = []
	var offsets := [
		Vector2(0.0, 9.5),
		Vector2(-7.5, 2.0),
		Vector2(8.0, -1.5),
		Vector2(-3.5, -10.0),
		Vector2(6.5, -12.0),
	]
	for off in offsets:
		var jitter := Vector2(r.randf_range(-1.8, 1.8), r.randf_range(-1.8, 1.8))
		var patch := Hazards.ThinIcePatch.new()
		game.add_child(patch)
		patch.setup(center + Vector3(off.x + jitter.x, 0.06, off.y + jitter.y), r.randf_range(3.6, 4.6), thaw_m, game)
		out.thin_ice.append(patch)

	# Snow-dusted rock outcrops around the lake shore (leave North & South sled entry gaps wide open!)
	for i in 10:
		var a := TAU * i / 10.0 + r.randf_range(-0.12, 0.12)
		if absf(cos(a)) < 0.42:
			continue
		var rp := center + Vector3(cos(a) * (rad + 3.2), -0.4, sin(a) * (rad + 3.2))
		place.prop("ultimatenature/rock_4", rp, r.randf() * TAU, 2.4, "box")


static func _build_hut(place, at: Vector3, yaw: float, title: String, is_base: bool, is_glacier: bool, r: RandomNumberGenerator) -> Dictionary:
	var was: Transform3D = place.frame
	place.frame = Transform3D(Basis(Vector3.UP, yaw), at)
	var w := 7.2
	var d := 6.4
	var h := 3.6
	var thick := 0.35
	var log_ext := "cabin_log"
	var wood_in := "planks"
	var trim := "wood"
	var floor_s := "wood floor"
	var roof_s := "roof_snow"

	# Floor deck, porch & timber porch overhang posts
	place.box(Vector3(0, -0.35, 0), Vector3(w + 0.6, 0.55, d + 0.6), floor_s)
	place.box(Vector3(0, -0.35, -d * 0.5 - 1.1), Vector3(3.8, 0.50, 2.2), "planks")
	place.doorstep(Vector3(0, 0.16, -d * 0.5 - 2.2), Vector3(0, 0, -1), 3.4, 0.35, "planks")
	for sx in [-1.65, 1.65]:
		place.beam(Vector3(sx, 0.15, -d * 0.5 - 2.0), Vector3(sx, 2.95, -d * 0.5 - 2.0), 0.18, 0.18, trim, true)
	place.box(Vector3(0, 2.95, -d * 0.5 - 1.1), Vector3(3.9, 0.22, 2.4), roof_s)

	# Four timber walls: front (-z) has wide open 2.4m doorway; sides & back have warm glowing windows
	var win_glass: Material = place.glow(Color(1.0, 0.84, 0.54), 1.4)
	var wlook := {"right": log_ext, "left": wood_in, "trim": trim, "skirt": 0.25}
	place.wall(Vector3(-w * 0.5, 0.2, -d * 0.5), Vector3(w * 0.5, 0.2, -d * 0.5), h, thick, wlook, [
		{"at": w * 0.5, "wide": 2.4, "high": 2.6, "sill": 0.0, "arch": false},
	])
	place.wall(Vector3(w * 0.5, 0.2, -d * 0.5), Vector3(w * 0.5, 0.2, d * 0.5), h, thick, wlook, [
		{"at": d * 0.5, "wide": 1.4, "high": 1.2, "sill": 1.1, "glass": win_glass},
	])
	place.wall(Vector3(w * 0.5, 0.2, d * 0.5), Vector3(-w * 0.5, 0.2, d * 0.5), h, thick, wlook, [
		{"at": w * 0.5, "wide": 1.5, "high": 1.2, "sill": 1.1, "glass": win_glass},
	])
	place.wall(Vector3(-w * 0.5, 0.2, d * 0.5), Vector3(-w * 0.5, 0.2, -d * 0.5), h, thick, wlook, [
		{"at": d * 0.5, "wide": 1.4, "high": 1.2, "sill": 1.1, "glass": win_glass},
	])

	# Snow-laden pitched gable roof & stone chimney
	place.roof(Rect2(-w * 0.5, -d * 0.5, w, d), h + 0.2, "gable", roof_s, log_ext, 0.65, 0.65, 0.22)
	place.prop("medieval_village_megakit/prop_chimney", Vector3(w * 0.28, h + 0.8, d * 0.22), 0.0, 2.4, "none")

	# Cozy interior furniture & warm hearth light
	place.rug(Vector3(0, 0.22, 0.2), Vector2(3.0, 2.4), Color(0.58, 0.18, 0.14) if is_base else Color(0.18, 0.36, 0.52))
	place.lamp(Vector3(0, 2.7, 0), Color(1.0, 0.74, 0.42), 2.4, 10.5, false)
	place.prop("mixed_bag_1/woodstove", Vector3(2.35, 0.2, 2.05), -PI * 0.75, 1.65, "box")
	place.prop("dungeon_remastered/table_medium", Vector3(-2.15, 0.2, 1.4), 0.0, 0.78, "box")
	place.prop("furniture_bits/bed_single_a", Vector3(-2.35, 0.2, -1.65), PI * 0.5, 0.78, "box")
	place.prop("rpg_tools_bits/lantern", Vector3(-2.4, 0.98, 1.05), 0.0, 0.38, "none")
	if is_base:
		place.prop("rpg_tools_bits/map", Vector3(-1.95, 0.99, 1.45), 0.25, 0.14, "none")
	elif is_glacier:
		place.prop("rpg_tools_bits/pickaxe", Vector3(-1.95, 1.0, 1.45), 0.3, 0.9, "none")
	else:
		place.prop("survival/backpack", Vector3(-1.95, 0.98, 1.45), 0.3, 0.55, "none")

	# Register interior room AABB for Look.dress so snow stays outside!
	var p0: Vector3 = place.frame * Vector3(-w * 0.48, 0.0, -d * 0.48)
	var p1: Vector3 = place.frame * Vector3(w * 0.48, h + 1.0, d * 0.48)
	var lo := Vector3(minf(p0.x, p1.x), minf(p0.y, p1.y), minf(p0.z, p1.z))
	var hi := Vector3(maxf(p0.x, p1.x), maxf(p0.y, p1.y), maxf(p0.z, p1.z))
	place.insides.append(AABB(lo, hi - lo))

	var info := {
		"title": title,
		"center": place.frame * Vector3(0.0, 0.25, 0.0),
		"door_in": place.frame * Vector3(0.0, 0.25, -d * 0.5 + 0.9),
		"door_out": place.frame * Vector3(0.0, 0.1, -d * 0.5 - 2.8),
		"stove_pos": place.frame * Vector3(1.45, 0.25, 1.45),
		"stove_flame": place.frame * Vector3(2.35, 0.95, 2.05),
		"map_pos": place.frame * Vector3(-1.1, 0.25, 1.3),
		"med_pos": place.frame * Vector3(-0.35, 0.3, 1.95),
		"axe_pos": place.frame * Vector3(-1.1, 0.25, 1.3),
		"yaw": yaw,
	}
	place.frame = was
	return info


static func _build_glacier_wall(game: Node3D, place, base_at: Vector3, top_y: float, side: float, r: RandomNumberGenerator) -> Dictionary:
	# Three crisp climbable blue-ice cliff tiers rising from base_at.y (7m) to top_y (22m)!
	var ice_wall_mat := StandardMaterial3D.new()
	ice_wall_mat.albedo_color = Color(0.46, 0.76, 0.96)
	ice_wall_mat.roughness = 0.20
	ice_wall_mat.metallic = 0.08
	place.give("glacier_ice", ice_wall_mat)
	var ice_ledge_mat := "ice_floor"

	var tier_h := (top_y - base_at.y) / 3.0  # ~5.0 m per vertical blue-ice wall!
	var zig := side * 6.0
	var x0 := base_at.x
	var x1 := base_at.x + zig
	var x2 := 0.0

	var tiers := [
		{"foot": Vector3(x0, base_at.y, 2.0), "top": Vector3(x0, base_at.y + tier_h, -2.5), "w": 11.0},
		{"foot": Vector3(x1, base_at.y + tier_h, -4.5), "top": Vector3(x1, base_at.y + tier_h * 2.0, -9.5), "w": 10.5},
		{"foot": Vector3(x2, base_at.y + tier_h * 2.0, -11.5), "top": Vector3(x2, top_y, -16.5), "w": 12.0},
	]

	var climb_bodies := []
	for i in tiers.size():
		var t: Dictionary = tiers[i]
		var fy: float = t.foot.y
		var ty: float = t.top.y
		var cx: float = t.foot.x
		var z_face: float = t.foot.z - 1.2
		var depth := 5.5
		# Solid glacier block backing the climbable face
		place.box(Vector3(cx, fy - 0.5, z_face - depth * 0.5), Vector3(t.w + 8.0, (ty - fy) + 0.5, depth), "glacier_ice", 0.0, "b", true)
		# Snow-covered walkable top ledge shelf
		place.box(Vector3(cx, ty - 0.22, z_face - depth * 0.5), Vector3(t.w + 7.6, 0.24, depth + 0.3), ice_ledge_mat, 0.0, "b", true)
		# Dedicated climbable blue-ice wall body slightly proud of the cliff face (group "climb")
		var climb := StaticBody3D.new()
		climb.name = "GlacierIceWall_%d" % i
		climb.position = Vector3(cx, fy + (ty - fy) * 0.5, z_face + 0.08)
		climb.collision_layer = 1
		climb.collision_mask = 0
		climb.add_to_group("climb")
		var cshape := CollisionShape3D.new()
		var cbox := BoxShape3D.new()
		cbox.size = Vector3(t.w * 0.72, ty - fy, 0.35)
		cshape.shape = cbox
		climb.add_child(cshape)
		if Marks.seen:
			var mi := MeshInstance3D.new()
			var bm := BoxMesh.new()
			bm.size = Vector3(t.w * 0.72, ty - fy, 0.34)
			mi.mesh = bm
			var cm: StandardMaterial3D = Lib.surface("rock_cliff/marble_cliff_05_diff", place.q, 2.6).duplicate()
			cm.albedo_color = Color(0.42, 0.74, 0.98)
			cm.emission_enabled = true
			cm.emission = Color(0.10, 0.28, 0.48)
			cm.emission_energy_multiplier = 0.24
			cm.roughness = 0.22
			mi.material_override = cm
			climb.add_child(mi)
		game.add_child(climb)
		climb_bodies.append(climb)
		# Natural rocky/glacial ice buttresses, hanging icicles & blue crystal outcrops flanking each climb face!
		for sx in [-1.0, 1.0]:
			place.prop("ultimatenature/rock_4", Vector3(cx + sx * (t.w * 0.56), fy - 0.3, z_face - 0.5), r.randf() * TAU, 4.2, "none")
			place.prop("crystal/blue_crystals_2a7c720e", Vector3(cx + sx * (t.w * 0.42), fy, z_face + 0.35), r.randf() * TAU, 2.0, "none")
			place.prop("ice/icicle_from_poly_by_google_05f8c65d", Vector3(cx + sx * (t.w * 0.36), ty - 1.3, z_face + 0.25), 0.0, 1.5, "none")

	# Connect ledge 1 -> ledge 2 foot and ledge 2 -> ledge 3 foot with dramatic narrow ice bridges/catwalks!
	var l1_top := Vector3(x0, base_at.y + tier_h, -3.4)
	var l2_foot := Vector3(x1, base_at.y + tier_h, -4.4)
	place.box((l1_top + l2_foot) * 0.5 - Vector3(0, 0.25, 0), Vector3(absf(x1 - x0) + 7.5, 0.3, 3.6), ice_ledge_mat)
	var l2_top := Vector3(x1, base_at.y + tier_h * 2.0, -10.4)
	var l3_foot := Vector3(x2, base_at.y + tier_h * 2.0, -11.4)
	place.box((l2_top + l3_foot) * 0.5 - Vector3(0, 0.25, 0), Vector3(absf(x2 - x1) + 7.5, 0.3, 3.6), ice_ledge_mat)

	# Mid-wall warming brazier on Ledge 1/2 transition (neatly off to the side so climb path stays wide open!)
	var brazier_pos := Vector3(x0 - side * 4.5, base_at.y + tier_h, -2.5)
	var brazier := Hazards.CampFire.new()
	brazier.position = brazier_pos
	game.add_child(brazier)
	brazier.setup("glacier brazier", "brazier", true)

	# Avalanche chute flanking the Glacier Wall (real RigidBody3D tumbling boulders!)
	var chute := Hazards.AvalancheChute.new()
	game.add_child(chute)
	chute.setup(Vector3(-side * 11.5, top_y + 1.5, -14.0), Vector3(0.18 * side, -0.58, 0.8), 22.0, 5.2, 3)

	return {
		"tiers": tiers,
		"brazier": brazier,
		"brazier_pos": brazier_pos,
		"chute": chute,
		"climb_bodies": climb_bodies,
		"top_entry": Vector3(0.0, top_y, -16.2),
	}


static func _build_blue_caves(game: Node3D, place, entry: Vector3, g_side: float, r: RandomNumberGenerator) -> Dictionary:
	# Sculpted crystalline Blue Ice Cave: entrance tunnel -> cathedral hall -> side Crystal Grotto (IceBarrier + Key Chest) -> locked Frost Gate -> Bear Arena!
	var ice_floor := "ice_floor"
	var ice_wall := "ice_wall"
	var ice_ceil := "ice_ceil"
	var y0 := entry.y

	# 1. Entrance Tunnel (z = -16.5 to -26, x = 0, wide 6.0 m, high 5.2 m)
	_cave_segment(place, Vector3(0, y0, -21.2), Vector3(6.2, 5.2, 9.6), ice_floor, ice_wall, ice_ceil, true, true, false, false)

	# 2. Central Blue Ice Hall (z = -26 to -38, x = -7 to +7, wide 14 m, deep 12 m, high 6.0 m)
	var hall_c := Vector3(0, y0, -32.0)
	place.box(hall_c + Vector3(0, -0.35, 0), Vector3(14.6, 0.38, 12.6), ice_floor)
	place.box(hall_c + Vector3(0, 6.0, 0), Vector3(14.8, 0.6, 12.8), ice_ceil)
	# South wall of hall with entrance opening
	place.wall(Vector3(-7.0, y0, -26.0), Vector3(7.0, y0, -26.0), 6.0, 0.6, {"right": ice_wall, "left": ice_wall}, [
		{"at": 7.0, "wide": 5.8, "high": 4.8, "sill": 0.0, "arch": true},
	])
	# North wall of hall with Frost Gate opening
	place.wall(Vector3(7.0, y0, -38.0), Vector3(-7.0, y0, -38.0), 6.0, 0.6, {"right": ice_wall, "left": ice_wall}, [
		{"at": 7.0, "wide": 4.6, "high": 4.4, "sill": 0.0, "arch": true},
	])
	# West & East walls of hall: g_side wall has wide opening into the Side Crystal Grotto!
	var grotto_open := [{"at": 6.0, "wide": 4.8, "high": 4.4, "sill": 0.0, "arch": true}]
	place.wall(Vector3(7.0, y0, -26.0), Vector3(7.0, y0, -38.0), 6.0, 0.6, {"right": ice_wall, "left": ice_wall}, grotto_open if g_side > 0.0 else [])
	place.wall(Vector3(-7.0, y0, -38.0), Vector3(-7.0, y0, -26.0), 6.0, 0.6, {"right": ice_wall, "left": ice_wall}, grotto_open if g_side < 0.0 else [])

	# 3. Side Crystal Grotto branch (x = g_side * 7 -> g_side * 22, z = -32)
	var g_tun_c := Vector3(g_side * 10.5, y0, -32.0)
	_cave_segment(place, g_tun_c, Vector3(7.2, 4.8, 5.2), ice_floor, ice_wall, ice_ceil, false, false, true, true)
	var grotto_c := Vector3(g_side * 18.0, y0, -32.0)
	place.box(grotto_c + Vector3(0, -0.35, 0), Vector3(9.4, 0.38, 9.4), ice_floor)
	place.box(grotto_c + Vector3(0, 5.2, 0), Vector3(9.6, 0.6, 9.6), ice_ceil)
	# Three outer walls of the grotto + opening back to tunnel
	place.wall(grotto_c + Vector3(-4.5, 0, -4.5), grotto_c + Vector3(4.5, 0, -4.5), 5.2, 0.6, {"right": ice_wall, "left": ice_wall})
	place.wall(grotto_c + Vector3(4.5, 0, 4.5), grotto_c + Vector3(-4.5, 0, 4.5), 5.2, 0.6, {"right": ice_wall, "left": ice_wall})
	var far_x := grotto_c.x + g_side * 4.5
	place.wall(Vector3(far_x, y0, -36.5), Vector3(far_x, y0, -27.5), 5.2, 0.6, {"right": ice_wall, "left": ice_wall})
	var near_x := grotto_c.x - g_side * 4.5
	place.wall(Vector3(near_x, y0, -27.5), Vector3(near_x, y0, -36.5), 5.2, 0.6, {"right": ice_wall, "left": ice_wall}, [
		{"at": 4.5, "wide": 4.8, "high": 4.4, "sill": 0.0, "arch": true},
	])

	# 4. Exit Tunnel north from Frost Gate (z = -38 to -46.5, rising smoothly from 22.0 to 23.5)
	place.stairs(Vector3(0, y0, -38.5), Vector3(0, 23.5, -46.2), 5.2, ice_floor, {"solid": true})
	place.wall(Vector3(-2.7, y0, -38.0), Vector3(-2.7, y0, -46.5), 6.2, 0.6, {"right": ice_wall, "left": ice_wall})
	place.wall(Vector3(2.7, y0, -46.5), Vector3(2.7, y0, -38.0), 6.2, 0.6, {"right": ice_wall, "left": ice_wall})
	place.box(Vector3(0, y0 + 5.8, -42.2), Vector3(6.2, 0.6, 8.8), ice_ceil)

	# Register ONE combined Blue Ice Cave interior AABB for Look.dress (fewer ReflectionProbes!)
	var cave_min_x := minf(-7.2, minf(g_tun_c.x - 4.0, grotto_c.x - 4.8))
	var cave_max_x := maxf(7.2, maxf(g_tun_c.x + 4.0, grotto_c.x + 4.8))
	place.insides.append(AABB(Vector3(cave_min_x, y0 - 0.5, -46.5), Vector3(cave_max_x - cave_min_x, 7.0, 30.0)))

	# Glowing cyan cave crystals, hanging icicles & efficient atmospheric cave lighting (3 lights total!)
	var crystal_spots := [
		Vector3(-5.8, y0, -28.0), Vector3(5.8, y0, -28.5), Vector3(-5.8, y0, -36.0), Vector3(5.8, y0, -36.0),
		Vector3(-2.5, y0, -21.0), Vector3(2.5, y0, -22.5),
		grotto_c + Vector3(g_side * 3.2, 0, -3.2), grotto_c + Vector3(g_side * 3.2, 0, 3.2), grotto_c + Vector3(0, 0, -3.5),
	]
	for i in crystal_spots.size():
		var cp: Vector3 = crystal_spots[i]
		place.prop("crystal/blue_crystals_2a7c720e", cp, r.randf() * TAU, 2.0, "none")
		place.prop("ice/icicle_from_poly_by_google_05f8c65d", cp + Vector3(0, 4.1, 0), r.randf() * TAU, 1.5, "none")
	place.lamp(hall_c + Vector3(0, 4.2, 0), Color(0.42, 0.82, 1.0), 3.0, 17.0, false)
	place.lamp(grotto_c + Vector3(0, 3.6, 0), Color(0.45, 0.88, 1.0), 2.8, 15.0, false)
	# Warm amber expedition lantern glow at the Frost Gate (warm/cool focal contrast!)
	place.lamp(Vector3(0.0, y0 + 2.4, -37.0), Color(1.0, 0.72, 0.35), 2.6, 11.0, false)
	place.prop("rpg_tools_bits/lantern", Vector3(-2.8, y0, -37.2), 0.0, 0.55, "none")
	place.prop("rpg_tools_bits/lantern", Vector3(2.8, y0, -37.2), 0.0, 0.55, "none")
	place.prop("rpg_tools_bits/lantern", grotto_c + Vector3(0.0, 0.0, -2.5), 0.0, 0.55, "none")

	# Breakable Ice Barrier across the Grotto tunnel (chop with ice axes!)
	var barrier_pos := Vector3(g_side * 10.5, y0, -32.0)
	var barrier := Hazards.IceBarrier.new()
	game.add_child(barrier)
	barrier.setup(barrier_pos, PI * 0.5, 4.6, 3.8, func(): place.unlock("grotto_ice"))
	place.locks["grotto_ice"] = true

	# Hidden Supply Chest displayed clearly in the center of the Side Crystal Grotto holding the Glacier Key!
	var chest_pos := grotto_c + Vector3(g_side * 1.4, 0.0, 0.0)
	var key_chest := Items.chest(game, chest_pos, {
		"turn": PI * 0.5 if g_side > 0.0 else -PI * 0.5,
		"holds": "glacier key",
		"name": "glacier chest",
		"color": "gold",
		"tall": 1.0,
	})
	if Marks.seen:
		Look.ring(key_chest, Color(0.5, 0.95, 1.0), 1.15)

	# Locked Frost Gate sealing the North Cave Exit until the Glacier Key is brought back!
	var gate_pos := Vector3(0.0, y0, -38.0)
	var frost_gate := Items.gate(game, gate_pos, {
		"wide": 4.4,
		"high": 4.0,
		"key": "glacier",
		"color": "cyan",
		"name": "frost gate",
		"frame": false,
		"then": func(_by):
			place.unlock("frost_gate")
			Yard.did("unlock")
			Yard.did("come back with it"),
	})
	place.locks["frost_gate"] = true

	return {
		"entry": entry,
		"hall": hall_c,
		"barrier": barrier,
		"barrier_pos": barrier_pos,
		"grotto": grotto_c,
		"chest": key_chest,
		"chest_pos": chest_pos,
		"gate": frost_gate,
		"gate_pos": gate_pos,
		"exit": Vector3(0.0, 23.5, -47.0),
	}


static func _cave_segment(place, center: Vector3, size: Vector3, floor_s: String, wall_s: String, ceil_s: String, open_s: bool, open_n: bool, open_w: bool, open_e: bool) -> void:
	var hw := size.x * 0.5
	var hd := size.z * 0.5
	var h := size.y
	var y0 := center.y
	place.box(center + Vector3(0, -0.35, 0), Vector3(size.x + 0.6, 0.38, size.z + 0.6), floor_s)
	place.box(center + Vector3(0, h, 0), Vector3(size.x + 0.8, 0.6, size.z + 0.8), ceil_s)
	if not open_s:
		place.wall(center + Vector3(-hw, 0, hd), center + Vector3(hw, 0, hd), h, 0.6, {"right": wall_s, "left": wall_s})
	if not open_n:
		place.wall(center + Vector3(hw, 0, -hd), center + Vector3(-hw, 0, -hd), h, 0.6, {"right": wall_s, "left": wall_s})
	if not open_w:
		place.wall(center + Vector3(-hw, 0, -hd), center + Vector3(-hw, 0, hd), h, 0.6, {"right": wall_s, "left": wall_s})
	if not open_e:
		place.wall(center + Vector3(hw, 0, hd), center + Vector3(hw, 0, -hd), h, 0.6, {"right": wall_s, "left": wall_s})


static func _build_bear_arena_and_summit(game: Node3D, place, arena_c: Vector3, hut3_c: Vector3, side: float, r: RandomNumberGenerator, out: Dictionary) -> void:
	# Dramatic snow-rimmed glacial amphitheatre around the White Bear arena
	for i in 12:
		var a := TAU * i / 12.0
		# Leave south entrance (from Blue Cave) and north exit (up to Summit Hut 3) open!
		if absf(sin(a)) < 0.35:
			continue
		var p := arena_c + Vector3(sin(a) * 14.5, -0.4, cos(a) * 13.5)
		place.prop("ultimatenature/rock_4", p, r.randf() * TAU, 4.2, "box")
		if i % 2 == 0:
			place.prop("crystal/blue_crystals_2a7c720e", p + Vector3(0, 0.2, 0), r.randf() * TAU, 2.0, "none")

	# Arena edge warming brazier (so fighting the White Bear stays tactical and fair)
	var ab_pos := arena_c + Vector3(-side * 8.5, 0.0, 6.5)
	var ab := Hazards.CampFire.new()
	ab.position = ab_pos
	game.add_child(ab)
	ab.setup("arena brazier", "brazier", true)
	out.fires.append(ab)
	out.arena_brazier_pos = ab_pos

	# Broad snow-timber stairs ascending cleanly from Bear Arena (y=23.5, z=-68) to Summit Glider Hut (y=30.0, z=-81.5)
	place.stairs(Vector3(0.0, arena_c.y, -68.0), Vector3(0.0, hut3_c.y, -81.5), 5.8, "ice_floor", {"solid": true, "rail": "both", "rails": "wood"})
	place.locks["bear_pass"] = true

	# Summit Signal Brazier beside Hut 3 (starts UNLIT: player lights it for warmth & checkpoint!)
	var sb_pos := hut3_c + Vector3(side * 4.2, 0.0, -2.5)
	var sb := Hazards.CampFire.new()
	sb.position = sb_pos
	game.add_child(sb)
	sb.setup("summit signal brazier", "brazier", false)
	out.summit_brazier = sb
	out.summit_brazier_pos = sb_pos
	out.fires.append(sb)


static func _build_stormy_valley_and_village(game: Node3D, place, land, launch_at: Vector3, village_c: Vector3, canyon_amp: float, r: RandomNumberGenerator, out: Dictionary) -> void:
	# Dramatic timber Glider Launch Ramp jutting out over the Stormy Valley!
	var ramp_base := Vector3(launch_at.x, launch_at.y - 1.4, launch_at.z + 4.5)
	place.box(Vector3(launch_at.x, launch_at.y - 0.55, launch_at.z + 1.8), Vector3(4.6, 0.35, 7.6), "planks")
	place.railing([Vector3(launch_at.x - 2.1, launch_at.y - 0.2, launch_at.z + 5.2), Vector3(launch_at.x - 2.1, launch_at.y - 0.2, launch_at.z - 1.6)], "wood", "planks", 0.9)
	place.railing([Vector3(launch_at.x + 2.1, launch_at.y - 0.2, launch_at.z + 5.2), Vector3(launch_at.x + 2.1, launch_at.y - 0.2, launch_at.z - 1.6)], "wood", "planks", 0.9)
	for sx in [-1.8, 1.8]:
		place.beam(Vector3(launch_at.x + sx, launch_at.y - 0.6, launch_at.z - 1.2), Vector3(launch_at.x + sx, launch_at.y - 7.5, launch_at.z + 0.6), 0.32, 0.32, "wood", false)
	place.lamp_post(Vector3(launch_at.x - 2.3, launch_at.y - 0.2, launch_at.z - 1.4), 2.8, Color(1.0, 0.55, 0.22), true)
	place.lamp_post(Vector3(launch_at.x + 2.3, launch_at.y - 0.2, launch_at.z - 1.4), 2.8, Color(1.0, 0.55, 0.22), false)
	# Rugged cliff rock outcrops framing the summit drop beneath the glider launch ramp!
	for sx in [-9.0, -4.5, 4.5, 9.0]:
		var cr_y: float = land.y(launch_at.x + sx, launch_at.z - 3.5)
		place.prop("ultimatenature/rock_6", Vector3(launch_at.x + sx, cr_y - 1.5, launch_at.z - 3.5), r.randf() * TAU, 7.5, "none")

	# Three glowing Thermal Updraft pillars guiding a sweeping S-curve flight down the Stormy Valley!
	# Thermal 3 has a low ceiling (14 m) so low gliders get safely lifted while high gliders glide smoothly down to the meadow!
	var th_coords := [
		Vector2(canyon_amp * 0.40, -106.0),
		Vector2(-canyon_amp * 0.18, -121.0),
		Vector2(lerpf(-canyon_amp * 0.18, village_c.x, 0.62), -133.0),
	]
	out.thermals = []
	out.flight_rings = []
	for i in th_coords.size():
		var xy: Vector2 = th_coords[i]
		var gy: float = land.y(xy.x, xy.y)
		var th := Hazards.ThermalUpdraft.new()
		game.add_child(th)
		var lift_v := lerpf(7.8, 6.2, Yard.hard) if i < 2 else 3.8
		var th_h := 34.0 if i < 2 else 14.0
		th.setup(Vector3(xy.x, gy - 1.0, xy.y), 11.5, th_h, lift_v)
		out.thermals.append(th)
		# Target flight altitude steps cleanly down toward the village meadow
		var target_y: float = [22.0, 15.5, 9.5][i]
		out.flight_rings.append(Vector3(xy.x, target_y, xy.y))

	# Dramatic canyon rock spires flanking (never blocking) the flight corridor (merged into 1 MultiMesh bucket!)
	for i in 6:
		var t := (float(i) + 0.5) / 6.0
		var z := lerpf(-102.0, -138.0, t)
		var cx := sin(t * PI * 1.25) * canyon_amp * 0.82 + lerpf(0.0, village_c.x, t)
		for sx in [-1.0, 1.0]:
			var sp_x: float = cx + sx * r.randf_range(22.0, 32.0)
			var sp_y: float = land.y(sp_x, z)
			place.prop("ultimatenature/rock_6", Vector3(sp_x, sp_y - 1.5, z), r.randf() * TAU, 13.5, "box")

	# Cut-Off Village: bonfire-lit landing meadow + snowbound cottages + lanterns + waiting Village Doctor!
	var house_models := [
		"medieval_hexagon/building_home_a_red",
		"medieval_hexagon/building_home_a_blue",
	]
	for i in 7:
		var a := lerpf(-0.25 * PI, 1.25 * PI, float(i) / 6.0)
		var dist := r.randf_range(19.0, 24.0)
		var hp := village_c + Vector3(cos(a) * dist, -0.2, -sin(a) * dist - 2.0)
		var hyaw := atan2(-(village_c.x - hp.x), -(village_c.z - hp.z))
		place.prop(house_models[i % house_models.size()], hp, hyaw, 6.2, "box")
		place.lamp_post(hp + Vector3(-sin(hyaw) * 4.5, 0.2, -cos(hyaw) * 4.5), 3.3, Color(1.0, 0.78, 0.42), i == 1 or i == 5)

	# Four glowing Signal Bonfires marking the landing meadow clearly from high up in the storm! (2 with OmniLights, 2 flame-only)
	var bf_offs := [Vector2(-10.0, 8.0), Vector2(10.0, 8.0), Vector2(-10.0, -8.0), Vector2(10.0, -8.0)]
	for bi in bf_offs.size():
		var off: Vector2 = bf_offs[bi]
		var fp := village_c + Vector3(off.x, 0.0, off.y)
		var vf := Hazards.CampFire.new()
		vf.position = fp
		game.add_child(vf)
		vf.setup("village signal fire", "camp fire", true, bi % 2 == 0)
		out.fires.append(vf)

	# Village Clinic tent tucked neatly to the side + waiting Village Doctor clearly visible out front!
	var doc_pos := village_c + Vector3(0.0, 0.0, -9.5)
	place.prop("survival/tent", doc_pos + Vector3(-4.2, 0.0, -2.8), 0.45, 2.3, "box")
	place.prop("dungeon_remastered/table_medium", doc_pos + Vector3(2.4, 0.0, -1.2), -0.35, 0.8, "box")
	place.prop("rpg_tools_bits/lantern", doc_pos + Vector3(2.4, 0.8, -1.2), 0.0, 0.4, "none")
	place.lamp(doc_pos + Vector3(0, 2.8, 0.5), Color(1.0, 0.85, 0.55), 3.0, 14.0, false)
	out.doctor_pos = doc_pos
	out.village_fire_pos = village_c + Vector3(0.0, 0.0, -5.5)


static func _spawn_wolves(game: Node3D, land, woods_pts: Array, lake_c: Vector3, side: float, r: RandomNumberGenerator) -> Array:
	var wolves := []
	var count := 2 if Yard.hard < 0.35 else (3 if Yard.hard < 0.7 else 4)
	for i in count:
		var pt: Vector2 = woods_pts[clampi(1 + (i % (woods_pts.size() - 2)), 1, woods_pts.size() - 2)]
		var at: Vector3 = land.on(pt.x + r.randf_range(-5.0, 5.0), pt.y + r.randf_range(-5.0, 5.0), 0.1)
		var p2: Vector3 = land.on(pt.x + r.randf_range(-9.0, 9.0), pt.y - 10.0, 0.1)
		var w := Foe.new("wolf", {
			"look": ["ultimate_animated_animals/wolf"],
			"tall": 1.05,
			"hearts": 2.0 if Yard.hard < 0.4 else 3.0,
			"run": lerpf(7.0, 9.8, Yard.hard),
			"sight": 18.0,
			"does": "patrol",
			"path": [at, p2],
			"leash": 34.0,
		})
		w.position = at
		game.add_child(w)
		wolves.append(w)
	# One lone prowling wolf along the far edge of the Frozen Lake
	var lw_pos := lake_c + Vector3(side * 15.0, 0.15, -14.0)
	var lw := Foe.new("wolf", {
		"look": ["ultimate_animated_animals/wolf"],
		"tall": 1.05,
		"hearts": 2.0 if Yard.hard < 0.4 else 3.0,
		"run": lerpf(7.0, 9.5, Yard.hard),
		"sight": 16.0,
		"does": "wander",
		"roam": 10.0,
		"leash": 28.0,
	})
	lw.position = lw_pos
	game.add_child(lw)
	wolves.append(lw)
	return wolves


static func _spawn_white_bear(game: Node3D, arena_c: Vector3, r: RandomNumberGenerator) -> Node3D:
	var names := ["Frostclaw the White", "Pale Maw of the Glacier", "Rimeback the Polar"]
	var title: String = names[r.randi() % names.size()]
	var hp := lerpf(10.0, 17.0, Yard.hard)
	var vis := Hazards.WhiteBearVisual.new()
	var bear := Boss.new("bull", {
		"title": title,
		"look": vis,
		"tall": 2.35,
		"wide": 0.92,
		"hearts": hp,
		"armour": 0.45,
		"arena": 12.5,
		"run": lerpf(4.4, 6.2, Yard.hard),
		"gap": lerpf(1.2, 0.75, Yard.hard),
		"gates": [
			[Vector3(0.0, arena_c.y, -68.5), 0.0, 5.6],
		],
		"attacks": [
			{"name": "swipe", "clip": "attack1", "wind": 0.65, "reach": 2.6, "arc": 125.0, "hurts": 0.14, "push": 7.0, "rest": 0.85},
			{"name": "charge", "do": "charge", "wind": 1.0, "dash": 11.0, "long": 20.0, "near": 3.5, "far": 18.0, "reach": 1.4, "hurts": 0.20, "push": 10.0, "open": 2.8, "rest": 0.9, "mark": true, "red": true, "odds": 1.8},
			{"name": "slam", "do": "slam", "clip": "heavy", "wind": 0.95, "reach": 2.6, "wave": 7.5, "hurts": 0.16, "rest": 1.1, "mark": true, "wait": 4.5, "push": 7.0},
		],
		"phases": [{
			"below": 0.5,
			"run": lerpf(5.2, 7.0, Yard.hard),
			"gap": lerpf(0.85, 0.55, Yard.hard),
			"tint": Color(0.75, 0.9, 1.0),
			"more": [
				{"name": "icicle rain", "do": "rain", "clip": "cheer", "wind": 0.9, "far": 18.0, "count": 5, "rest": 1.0, "wait": 7.5, "hurts": 0.13},
			],
		}],
	})
	vis.setup(2.35, bear)
	bear.position = arena_c
	game.add_child(bear)
	return bear


static func _build_spots_and_roads(place, land, out: Dictionary, lake_pts: Array, woods_pts: Array) -> void:
	# Base Camp spots (Hut 1, Woodpile, Sled Dock)
	place.spot("base_yard", out.hero_start, 2.0)
	place.spot("hut1_door", out.hut1.door_out, 1.6)
	place.spot("hut1_in", out.hut1.center, 1.8)
	place.spot("hut1_map", out.hut1.map_pos, 1.4)
	place.spot("hut1_stove", out.hut1.stove_pos, 1.4)
	place.spot("woodpile", out.woodpile_pos, 2.0)
	place.spot("sled_dock", out.sled_start, 2.5)
	place.spot("fork_start", land.on(woods_pts[0].x, woods_pts[0].y), 3.0)

	place.road("base_yard", "hut1_door", "walk")
	place.road("hut1_door", "hut1_in", "walk")
	place.road("hut1_in", "hut1_map", "walk")
	place.road("hut1_in", "hut1_stove", "walk")
	place.road("base_yard", "woodpile", "walk")
	place.road("base_yard", "sled_dock", "walk")
	place.road("woodpile", "hut1_door", "walk")
	place.road("sled_dock", "hut1_door", "walk")
	place.road("fork_start", "fork_lake", "ride")
	place.road("fork_start", "fork_woods", "ride")

	# Glacier Base Camp (Hut 2)
	place.spot("hut2_approach", out.hut2_yard + Vector3(0, 0, 5.0), 3.0)
	place.road("hut2_lake", "hut2_approach", "ride")
	place.road("hut2_woods", "hut2_approach", "ride")
	place.spot("hut2_yard", out.hut2_yard, 2.5)
	place.spot("hut2_door", out.hut2.door_out, 1.6)
	place.spot("hut2_in", out.hut2.center, 1.8)
	place.spot("hut2_axes", out.hut2.axe_pos, 1.4)
	place.road("hut2_approach", "hut2_yard", "walk")
	place.road("hut2_yard", "hut2_door", "walk")
	place.road("hut2_door", "hut2_in", "walk")
	place.road("hut2_in", "hut2_axes", "walk")

	# Tiered Glacier Wall Climb spots (foot -> ledge top slightly past edge so wish points straight into -n!)
	var tiers: Array = out.glacier.tiers
	place.spot("wall0_foot", tiers[0].foot, 2.0)
	place.spot("wall0_top", tiers[0].top, 2.0)
	place.spot("wall1_foot", tiers[1].foot, 2.0)
	place.spot("wall1_top", tiers[1].top, 2.0)
	place.spot("wall2_foot", tiers[2].foot, 2.0)
	place.spot("wall2_top", tiers[2].top, 2.0)
	place.road("hut2_yard", "wall0_foot", "walk")
	place.road("wall0_foot", "wall0_top", "climb")
	place.road("wall0_top", "wall1_foot", "walk")
	place.road("wall1_foot", "wall1_top", "climb")
	place.road("wall1_top", "wall2_foot", "walk")
	place.road("wall2_foot", "wall2_top", "climb")

	# Blue Ice Caves spots
	place.spot("cave_entry", out.cave.entry, 2.2)
	place.spot("cave_hall", out.cave.hall, 2.6)
	place.spot("cave_barrier_front", out.cave.barrier_pos - Vector3(out.grotto_side * 2.4, 0, 0), 1.8)
	place.spot("cave_grotto", out.cave.grotto, 2.4)
	place.spot("cave_chest", out.cave.chest_pos - Vector3(out.grotto_side * 1.4, 0, 0), 1.6)
	place.spot("cave_gate_front", out.cave.gate_pos + Vector3(0, 0, 2.4), 1.8)
	place.spot("cave_exit", out.cave.exit, 2.2)
	place.road("wall2_top", "cave_entry", "walk")
	place.road("cave_entry", "cave_hall", "walk")
	place.road("cave_hall", "cave_barrier_front", "walk")
	place.road("cave_barrier_front", "cave_grotto", "walk", func(): return place.is_open("grotto_ice"))
	place.road("cave_grotto", "cave_chest", "walk")
	place.road("cave_hall", "cave_gate_front", "walk")
	place.road("cave_gate_front", "cave_exit", "door", func(): return place.is_open("frost_gate"))

	# White Bear Arena -> Summit Hut 3 -> Glider Launch Ramp
	place.spot("bear_arena", out.arena_center, 3.0)
	place.spot("summit_stairs_foot", Vector3(0.0, out.arena_center.y, -68.0), 2.4)
	place.spot("summit_stairs_mid", Vector3(0.0, lerpf(out.arena_center.y, out.hut3_yard.y, 0.5), -74.8), 2.4)
	place.spot("summit_stairs_top", Vector3(0.0, out.hut3_yard.y, -82.0), 2.4)
	place.spot("hut3_yard", out.hut3_yard, 2.5)
	place.spot("hut3_door", out.hut3.door_out, 1.6)
	place.spot("hut3_in", out.hut3.center, 1.8)
	place.spot("hut3_harness", out.hut3.axe_pos, 1.4)
	place.spot("hut3_brazier", out.summit_brazier_pos, 2.0)
	place.spot("glider_launch", out.launch_pos, 2.4)
	place.road("cave_exit", "bear_arena", "walk")
	place.road("bear_arena", "summit_stairs_foot", "walk", func(): return place.is_open("bear_pass"))
	place.road("summit_stairs_foot", "summit_stairs_mid", "walk")
	place.road("summit_stairs_mid", "summit_stairs_top", "walk")
	place.road("summit_stairs_top", "hut3_yard", "walk")
	place.road("hut3_yard", "hut3_door", "walk")
	place.road("hut3_door", "hut3_in", "walk")
	place.road("hut3_in", "hut3_harness", "walk")
	place.road("hut3_yard", "hut3_brazier", "walk")
	place.road("hut3_yard", "glider_launch", "walk")

	# Cut-Off Village landing meadow -> Village Doctor (plus one-way aerial glide corridor through the 3 thermals!)
	place.spot("flight_0", out.flight_rings[0], 11.0)
	place.spot("flight_1", out.flight_rings[1], 11.0)
	place.spot("flight_2", out.flight_rings[2], 11.0)
	place.spot("village_pad", out.village_center, 8.0)
	place.spot("village_doctor", out.doctor_pos + Vector3(0, 0, 2.0), 2.2)
	place.road("glider_launch", "flight_0", "glide", Callable(), false)
	place.road("flight_0", "flight_1", "glide", Callable(), false)
	place.road("flight_1", "flight_2", "glide", Callable(), false)
	place.road("flight_2", "village_pad", "glide", Callable(), false)
	place.road("village_pad", "village_doctor", "walk")
