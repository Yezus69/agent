extends Node3D
## Procedural stormy archipelago: 5 elevation-staggered islands, textured terrain via Place.Land,
## coastal cliffs, piers, enterable stone sea-forts with creaking doors, watchtowers with zip lines,
## beached tall-ship wrecks, Crown Lighthouse with rotating beam, gull flocks, fog banks, salvage,
## loose RigidBody3D barrels/crates, and complete Yard.spot / Yard.road connectivity.

const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Look := preload("res://kit/look.gd")
const MIST_SHADER := preload("res://play/storm_island/storm_mist.gdshader")

const ISLAND_NAMES := [
	"Galehook Crag", "Saltfang Shoal", "Bellrock Spit", "Rottenkeel Cove",
	"Oarbreak Holm", "Widow's Stack", "Tidewall Reach", "Mirehorn Reef",
	"Shatterwatch", "Beaconhead Crown", "Ironwake Spire", "Blackbill Head",
]

var seen := DisplayServer.get_name() != "headless"
var game: Node3D
var place: Place
var land: RefCounted  # Place.Land
var islands := []     # Array of dicts: {id, tier, name, center, radius, top_y, role, drowned, bridge_spots, shore_pos, landmark}
var bridges := []     # {a_id, b_id, start, end, deck_y, width}
var gull_flocks := [] # Array of GullFlock
var fog_banks := []   # {node, base, phase, speed}
var salvage_piles := []  # Array of SalvageNode
var loose_props := []    # Array of RigidBody3D barrels/crates
var chests := []
var creak_doors := []
var beacon_winch: Node3D
var storm_cloud: Node3D
var storm_cloud_target := Vector3.ZERO
var lighthouse_beam: Node3D
var plank_zones := []    # [{a: Vector2, b: Vector2, width: float, y: float}]
var _island_noise: FastNoiseLite
var _detail_noise: FastNoiseLite
var crown_id := 4


func build_archipelago(g: Node3D, r: RandomNumberGenerator, style_name: String) -> void:
	game = g
	place = Place.new()
	add_child(place)
	place.start(r, {"style": style_name, "theme": ["medieval", "pirate"]})
	Items.start(r, style_name)

	_island_noise = FastNoiseLite.new()
	_island_noise.seed = r.randi() % 100000
	_island_noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	_island_noise.frequency = 0.045
	_island_noise.fractal_octaves = 3

	_detail_noise = FastNoiseLite.new()
	_detail_noise.seed = r.randi() % 100000 + 313
	_detail_noise.frequency = 0.14
	_detail_noise.fractal_octaves = 2

	_plan_islands(r)
	_build_terrain(r)
	_build_bridges_and_crossings(r)
	_build_landmarks(r)
	_build_atmosphere_props(r)
	place.done()
	_register_extra_roads()


func _plan_islands(r: RandomNumberGenerator) -> void:
	islands.clear()
	var pool := ISLAND_NAMES.duplicate()
	# Shuffle names deterministically with r
	for i in range(pool.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var tmp: String = pool[i]
		pool[i] = pool[j]
		pool[j] = tmp

	# Choose macro archipelago shape per seed: 0 = Ring around Crown, 1 = Crescent Chain, 2 = Twin-Strait Cluster
	var shape_kind := r.randi() % 3
	var rot0 := r.randf() * TAU
	var centers := []
	var radii := []

	if shape_kind == 0:
		# 4 outer islands around a central-offset Crown
		var crown_off := Vector2(cos(rot0), sin(rot0)) * r.randf_range(4.0, 10.0)
		for i in 4:
			var ang := rot0 + float(i) * (TAU / 4.0) + r.randf_range(-0.22, 0.22)
			var dist := r.randf_range(38.0, 44.0)
			centers.append(Vector2(cos(ang) * dist, sin(ang) * dist))
			radii.append(r.randf_range(15.5, 18.5))
		centers.append(crown_off)
		radii.append(r.randf_range(18.5, 21.0))
	elif shape_kind == 1:
		# Sweeping crescent chain ending at Crown
		var arc := [-1.45, -0.52, 0.48, 1.42]
		for i in 4:
			var ang: float = rot0 + arc[i]
			var dist := r.randf_range(39.0, 45.0)
			centers.append(Vector2(cos(ang) * dist, sin(ang) * dist))
			radii.append(r.randf_range(15.5, 18.0))
		var c_ang := rot0 + PI
		centers.append(Vector2(cos(c_ang) * 14.0, sin(c_ang) * 14.0))
		radii.append(r.randf_range(19.0, 21.5))
	else:
		# Stepped diamond cluster
		var offsets := [Vector2(-40, -18), Vector2(38, -22), Vector2(-36, 26), Vector2(36, 24), Vector2(0, 0)]
		for i in 5:
			var v: Vector2 = offsets[i].rotated(rot0)
			if i < 4:
				v += Vector2(r.randf_range(-4.0, 4.0), r.randf_range(-4.0, 4.0))
			centers.append(v)
			radii.append(r.randf_range(15.5, 18.0) if i < 4 else r.randf_range(19.0, 21.0))

	# Permute elevation tiers & landmark roles across the 4 outer islands so drowning order differs every life!
	var outer_tiers := [0, 1, 2, 3]
	for i in range(3, 0, -1):
		var j := r.randi() % (i + 1)
		var tmp: int = outer_tiers[i]
		outer_tiers[i] = outer_tiers[j]
		outer_tiers[j] = tmp

	var role_by_tier := ["wreck", "wharf", "watchtower", "seafort", "crown"]
	var top_by_tier := [1.7, 3.1, 4.5, 5.9, 7.8]

	for i in 5:
		var tier: int = outer_tiers[i] if i < 4 else 4
		var c2: Vector2 = centers[i]
		var rad: float = radii[i]
		var ty: float = top_by_tier[tier]
		islands.append({
			"id": i,
			"tier": tier,  # 0 drowns first, 1 second, 2 third, 3 fourth, 4 is Crown Island
			"name": pool[i],
			"center2": c2,
			"center": Vector3(c2.x, ty, c2.y),
			"radius": rad,
			"top_y": ty,
			"role": role_by_tier[tier],
			"drowned": false,
			"spot_hub": "isl_%d_hub" % i,
			"shore_pos": Vector3.ZERO,
			"cannon": null,
		})
	crown_id = 4


func island_by_tier(t: int) -> Dictionary:
	for isl in islands:
		if isl.tier == t:
			return isl
	return islands[crown_id]


func height_at(x: float, z: float) -> float:
	if land != null:
		return land.y(x, z)
	return _raw_height(x, z)


func walk_height_at(x: float, z: float) -> float:
	var h := height_at(x, z)
	var p2 := Vector2(x, z)
	for br in bridges:
		if x < br.min_x or x > br.max_x or z < br.min_z or z > br.max_z:
			continue
		var a: Vector2 = br.a2
		var ab: Vector2 = br.ab2
		var t := clampf((p2 - a).dot(ab) / br.l2, 0.0, 1.0)
		var q := a + ab * t
		if p2.distance_squared_to(q) < 4.84:
			h = maxf(h, lerpf(br.start.y, br.end.y, t))
	return h


func _raw_height(x: float, z: float) -> float:
	var best_h := -3.8
	var p := Vector2(x, z)
	for isl in islands:
		var c: Vector2 = isl.center2
		var r_base: float = isl.radius
		var diff := p - c
		var dist := diff.length()
		var ang := atan2(diff.y, diff.x)
		var coast_wobble := 1.0 + 0.14 * _island_noise.get_noise_2d(cos(ang) * 14.0 + isl.id * 37.0, sin(ang) * 14.0)
		var eff_r := r_base * coast_wobble
		var u := dist / maxf(eff_r, 1.0)
		if u < 1.54:
			# Wide walkable coastal beach rising smoothly to plateau (max ~22 deg slope so swimmers always walk ashore!)
			var mound := smoothstep(1.50, 0.42, u)
			var plateau: float = isl.top_y + _detail_noise.get_noise_2d(x * 0.7, z * 0.7) * (0.45 if isl.tier < 4 else 0.85)
			if isl.tier == 4:
				plateau += smoothstep(0.65, 0.12, u) * 1.7
			var h := lerpf(-3.8, plateau, mound)
			best_h = maxf(best_h, h)
	return best_h


func _build_terrain(r: RandomNumberGenerator) -> void:
	land = Place.Land.new(place, {
		"wide": 152.0, "deep": 152.0, "step": 4.0,
		"height": func(x: float, z: float) -> float: return _raw_height(x, z),
		"closed": true,
	})
	# Flatten clean playable decks on every island hub & landmark pad
	for isl in islands:
		var c: Vector2 = isl.center2
		var rad: float = isl.radius
		var flat_h: float = land.level(c.x, c.y, rad * 0.50, isl.top_y, 6.0)
		isl.top_y = flat_h
		isl.center = Vector3(c.x, flat_h, c.y)
		var out_dir := c.normalized() if c.length() > 2.0 else Vector2(1.0, 0.0)
		var shore2 := c + out_dir * (rad * 1.02)
		isl.shore_pos = Vector3(shore2.x, maxf(0.15, land.y(shore2.x, shore2.y)), shore2.y)
		land.claim(c.x, c.y, rad * 0.58, 3)

	# Rich storm-lit coastal palettes (legible dark-emerald moorland, wet slate rock, dark driftwood gravel)
	var palettes := [
		{
			"flat": "moss", "steep": "rock cliff", "path": "gravel", "shore": "gravel", "top": "rocky ground",
			"root": Color(0.08, 0.14, 0.08), "tip": Color(0.28, 0.38, 0.24),
			"tint": Color(0.76, 0.86, 0.72), "tint2": Color(0.64, 0.70, 0.62), "steep_tint": Color(0.64, 0.68, 0.74),
		},
		{
			"flat": "leafy grass", "steep": "rock cliff", "path": "dirt", "shore": "gravel", "top": "rocky ground",
			"root": Color(0.11, 0.14, 0.07), "tip": Color(0.36, 0.40, 0.22),
			"tint": Color(0.74, 0.80, 0.62), "tint2": Color(0.68, 0.62, 0.50), "steep_tint": Color(0.60, 0.64, 0.70),
		},
		{
			"flat": "rocky ground", "steep": "rock cliff", "path": "cobblestones", "shore": "gravel", "top": "rocky ground",
			"root": Color(0.14, 0.15, 0.12), "tip": Color(0.36, 0.38, 0.28),
			"tint": Color(0.78, 0.76, 0.70), "tint2": Color(0.62, 0.66, 0.70), "steep_tint": Color(0.56, 0.60, 0.66),
		},
	]
	land.sea_at = 0.0
	land.raise(palettes[r.randi() % palettes.size()], 24.0)

	# Scatter storm-bent dark pines and craggy rocks ONLY on dry upper slopes (keep shorelines & beaches walkable!)
	var pine_models := ["stylized_nature_megakit/pine_1", "stylized_nature_megakit/pine_2"]
	var rock_models := ["stylized_nature_megakit/rock_medium_1"]
	for isl in islands:
		var c: Vector2 = isl.center2
		var rad: float = isl.radius
		var n_trees := 6 if isl.tier < 4 else 8
		for k in n_trees:
			var ang := float(k) * (TAU / float(n_trees)) + r.randf_range(-0.22, 0.22)
			var rr := rad * r.randf_range(0.70, 0.88)
			var p2 := c + Vector2(cos(ang), sin(ang)) * rr
			var py: float = land.y(p2.x, p2.y)
			if py > 0.7 and land.steep(p2.x, p2.y) < 34.0:
				place.prop(pine_models[r.randi() % pine_models.size()], Vector3(p2.x, py - 0.12, p2.y), r.randf() * TAU, r.randf_range(5.0, 8.2), "trunk")
		var n_rocks := 7 if isl.tier < 4 else 10
		for k in n_rocks:
			var ang := r.randf() * TAU
			var rr := rad * r.randf_range(0.72, 1.02)
			var p2 := c + Vector2(cos(ang), sin(ang)) * rr
			var py: float = land.y(p2.x, p2.y)
			if py > -0.2:
				place.prop(rock_models[0], Vector3(p2.x, py - 0.28, p2.y), r.randf() * TAU, r.randf_range(1.1, 2.4), "none")

	# Register hub spots for every island
	for isl in islands:
		place.spot(isl.spot_hub, isl.center + Vector3(0.0, 0.1, 0.0), 3.0)


func _build_bridges_and_crossings(r: RandomNumberGenerator) -> void:
	# Connect every outer island to Crown Island AND connect consecutive outer tiers (0->1->2->3->4)
	# so there is ALWAYS a clean walkable/zippable/boatable network as lower islands drown!
	var pairs := []
	# 1. Tier progression chain: 0->1, 1->2, 2->3, 3->4
	for t in 4:
		var a := island_by_tier(t)
		var b := island_by_tier(t + 1)
		pairs.append([a.id, b.id, "bridge"])
	# 2. Direct routes from outer islands (tiers 0, 1, 2) to Crown (tier 4)
	for t in 3:
		var a := island_by_tier(t)
		var b := island_by_tier(4)
		var exists := false
		for pr in pairs:
			if (pr[0] == a.id and pr[1] == b.id) or (pr[0] == b.id and pr[1] == a.id):
				exists = true
		if not exists:
			pairs.append([a.id, b.id, "bridge"])

	for idx in pairs.size():
		var a: Dictionary = islands[pairs[idx][0]]
		var b: Dictionary = islands[pairs[idx][1]]
		_make_bridge(a, b, idx)

	# Add 2 dramatic Zip Lines (from Crown down to Tier 1, and from Watchtower Crag to Tier 0 or 3)
	var watch := island_by_tier(2)
	var fort := island_by_tier(3)
	var crown := island_by_tier(4)
	var wharf := island_by_tier(1)
	_make_zipline(crown, wharf, "zip_crown_wharf")
	_make_zipline(fort, watch, "zip_fort_watch")

	# Moor Rowing Boats and Log Rafts in the channels between islands!
	for t in 4:
		var isl := island_by_tier(t)
		var to_crown: Vector2 = (crown.center2 - isl.center2).normalized()
		var side_v := Vector2(-to_crown.y, to_crown.x) * (1.0 if t % 2 == 0 else -1.0)
		var dock_p2: Vector2 = isl.center2 + (to_crown * 0.45 + side_v * 0.72).normalized() * (isl.radius + 2.2)
		var dock_yaw := atan2(-to_crown.x, -to_crown.y)
		var kind := "rowboat" if t % 2 == 0 else "raft"
		var b_pos := Vector3(dock_p2.x, maxf(0.1, game.sea.sea_level + 0.1), dock_p2.y)
		game.sea.spawn_boat(b_pos, dock_yaw, kind, "Rowing Skiff" if kind == "rowboat" else "Driftwood Raft")
		# Small wooden jetty leading to the boat
		var land_p2: Vector2 = isl.center2 + (to_crown * 0.45 + side_v * 0.72).normalized() * (isl.radius * 0.72)
		var j_a := Vector3(land_p2.x, land.y(land_p2.x, land_p2.y) + 0.15, land_p2.y)
		var j_b := Vector3(dock_p2.x, maxf(0.55, j_a.y - 0.5), dock_p2.y)
		_timber_walkway(j_a, j_b, 2.2, true)
		var jspot := "boat_dock_%d" % t
		place.spot(jspot, j_b + Vector3(0.0, 0.2, 0.0), 2.5)
		place.road(isl.spot_hub, jspot, "walk")


func _make_bridge(a: Dictionary, b: Dictionary, idx: int) -> void:
	var dir2: Vector2 = (b.center2 - a.center2).normalized()
	var p1_2: Vector2 = a.center2 + dir2 * (a.radius * 0.74)
	var p2_2: Vector2 = b.center2 - dir2 * (b.radius * 0.74)
	var y1: float = maxf(land.y(p1_2.x, p1_2.y) + 0.15, a.top_y - 0.35)
	var y2: float = maxf(land.y(p2_2.x, p2_2.y) + 0.15, b.top_y - 0.35)
	var start := Vector3(p1_2.x, y1, p1_2.y)
	var end := Vector3(p2_2.x, y2, p2_2.y)
	_timber_walkway(start, end, 2.7, true)

	# Register plank-footstep acoustic zone along the bridge (with fast AABB pre-check for walk_height_at!)
	plank_zones.append({"a": p1_2, "b": p2_2, "width": 3.0, "y": (y1 + y2) * 0.5})
	var ab2 := p2_2 - p1_2
	bridges.append({
		"a_id": a.id, "b_id": b.id, "start": start, "end": end,
		"a2": p1_2, "ab2": ab2, "l2": maxf(ab2.length_squared(), 0.01),
		"min_x": minf(p1_2.x, p2_2.x) - 2.5, "max_x": maxf(p1_2.x, p2_2.x) + 2.5,
		"min_z": minf(p1_2.y, p2_2.y) - 2.5, "max_z": maxf(p1_2.y, p2_2.y) + 2.5,
	})

	# Place spots along bridge (every <= 10m so teacher walks straight across reliably!)
	var total_len := start.distance_to(end)
	var segs := maxi(2, ceili(total_len / 9.0))
	var prev_spot: String = a.spot_hub
	for s in range(segs + 1):
		var frac := float(s) / float(segs)
		var sp := start.lerp(end, frac) + Vector3(0.0, 0.12, 0.0)
		var sname := "br_%d_%d" % [idx, s]
		place.spot(sname, sp, 1.8)
		place.road(prev_spot, sname, "walk")
		prev_spot = sname
	place.road(prev_spot, b.spot_hub, "walk")


func _timber_walkway(start: Vector3, end: Vector3, width: float, rails: bool) -> void:
	var diff := end - start
	var flat_len := Vector2(diff.x, diff.z).length()
	if flat_len < 1.0:
		return
	var total_len := diff.length()
	var yaw := atan2(-diff.x, -diff.z)
	var pitch := asin(clampf(diff.y / maxf(total_len, 0.01), -0.55, 0.55))
	var mid_all := (start + end) * 0.5

	# ONE single smooth sloped solid deck box for zero snagging and minimal Jolt shapes!
	var prev_frame := place.frame
	place.frame = Transform3D(Basis(Vector3.UP, yaw) * Basis(Vector3.RIGHT, pitch), mid_all)
	place.block(Vector3(0.0, -0.26, 0.0), Vector3(width, 0.28, total_len + 0.5))
	place.frame = prev_frame

	var steps := maxi(2, ceili(flat_len / 2.6))
	var deck_mat := "planks *#7c6248"
	var post_mat := "log wall *#524030"
	for i in steps:
		var t0 := float(i) / float(steps)
		var t1 := float(i + 1) / float(steps)
		var p0 := start.lerp(end, t0)
		var p1 := start.lerp(end, t1)
		var mid := (p0 + p1) * 0.5
		var seg := p1 - p0
		var seg_len := seg.length()
		var prev_f := place.frame
		place.frame = Transform3D(Basis(Vector3.UP, yaw) * Basis(Vector3.RIGHT, pitch), mid)
		place.box(Vector3(0.0, -0.22, 0.0), Vector3(width, 0.24, seg_len + 0.14), deck_mat, 0.0, "", false)
		place.frame = prev_f

		if i % 2 == 0 or i == steps - 1:
			var side := Vector3(cos(yaw), 0.0, -sin(yaw)) * (width * 0.44)
			for sgn in [-1.0, 1.0]:
				var post_top: Vector3 = p0 + side * sgn + Vector3(0.0, 1.05 if rails else 0.3, 0.0)
				var post_bot := Vector3(post_top.x, -4.5, post_top.z)
				place.beam(post_bot, post_top, 0.22, 0.22, post_mat, false)
		if rails and i < steps:
			var side := Vector3(cos(yaw), 0.0, -sin(yaw)) * (width * 0.46)
			for sgn in [-1.0, 1.0]:
				place.beam(p0 + side * sgn + Vector3(0.0, 0.92, 0.0), p1 + side * sgn + Vector3(0.0, 0.92, 0.0), 0.09, 0.09, "planks *#b09872", false)
				place.beam(p0 + side * sgn + Vector3(0.0, 0.48, 0.0), p1 + side * sgn + Vector3(0.0, 0.48, 0.0), 0.06, 0.06, "planks *#b09872", false)
	# Warm bridgehead beacon post (emissive lantern glass without extra OmniLight3D shader overhead!)
	if rails:
		var high_end := end if end.y >= start.y else start
		var side_l := Vector3(cos(yaw), 0.0, -sin(yaw)) * (width * 0.55)
		_spawn_post_beacon(high_end + side_l)


func _make_zipline(high_isl: Dictionary, low_isl: Dictionary, zname: String) -> void:
	var dir2: Vector2 = (low_isl.center2 - high_isl.center2).normalized()
	var side2 := Vector2(-dir2.y, dir2.x) * 4.5
	var from2: Vector2 = high_isl.center2 + dir2 * (high_isl.radius * 0.58) + side2
	var to2: Vector2 = low_isl.center2 - dir2 * (low_isl.radius * 0.52) + side2
	var from_p := Vector3(from2.x, land.y(from2.x, from2.y) + 0.1, from2.y)
	var to_p := Vector3(to2.x, land.y(to2.x, to2.y) + 0.1, to2.y)
	var z := Items.zip(self, from_p, {"to": to_p, "speed": 13.5, "quiet": true, "then": func(by):
		if by == Yard.me:
			Yard.did("ride")
			Yard.did("short cut")
			if game.has_method("on_player_used_zipline"):
				game.on_player_used_zipline()
	})
	place.spot(zname + "_a", from_p, 2.2)
	place.spot(zname + "_b", to_p, 2.2)
	place.road(high_isl.spot_hub, zname + "_a", "walk")
	place.road(zname + "_a", zname + "_b", "ride", Callable(), false)
	place.road(zname + "_b", low_isl.spot_hub, "walk")


func _build_landmarks(r: RandomNumberGenerator) -> void:
	for isl in islands:
		var c: Vector3 = isl.center
		var rad: float = isl.radius
		var role: String = isl.role
		var yaw_to_center := atan2(-c.x, -c.z)

		match role:
			"wreck":
				# Dramatic beached Dutch tall-ship wreck perched on the outer shoal reef (frames skyline without blocking hub!)
				var w_dir := Vector3(c.x, 0.0, c.z).normalized()
				var ship_p := c + w_dir * (rad * 0.92)
				ship_p.y = maxf(land.y(ship_p.x, ship_p.z) - 0.5, -0.4)
				if seen:
					var ship := Lib.make("vehicles_transport/dutch_ship_medium", 9.2)
					ship.position = ship_p
					ship.rotation = Vector3(0.10, yaw_to_center + 0.75, 0.22)
					add_child(ship)
				place.block(ship_p, Vector3(4.8, 3.6, 11.5), yaw_to_center + 0.75)
				place.prop("anchor/anchor_7549ebc6", c + Vector3(3.4, 0.0, 2.5), 0.7, 1.5, "box")
				_spawn_lantern(c + Vector3(-2.8, 0.0, 2.4))
				_spawn_lantern(c + Vector3(3.2, 0.0, -2.6))
				_spawn_salvage_pile(c + Vector3(2.4, 0.0, -2.2), r)
				_spawn_salvage_pile(c + Vector3(-2.6, 0.0, -1.8), r)
				_spawn_supply_chest(c + Vector3(0.5, 0.0, 3.2), yaw_to_center, r)

			"wharf":
				# Weathered fisherman's hut + pier + creaking wooden boathouse door!
				var shack_p := c + Vector3(-3.2, 0.0, -2.5)
				shack_p.y = land.y(shack_p.x, shack_p.z)
				_build_boathouse(shack_p, yaw_to_center, isl)
				_spawn_lantern(c + Vector3(3.4, 0.0, 1.8))
				_spawn_salvage_pile(c + Vector3(3.8, 0.0, -2.4), r)
				_spawn_supply_chest(c + Vector3(-1.5, 0.0, 4.2), yaw_to_center + 1.1, r)

			"watchtower":
				# Climbable timber watchtower + coastal cannon + lantern beacon!
				var tw_p := c + Vector3(3.2, 0.0, -2.5)
				tw_p.y = land.y(tw_p.x, tw_p.z)
				_build_watchtower(tw_p, yaw_to_center, isl)
				var can_p := c + Vector3(-2.8, 0.0, 1.8)
				can_p.y = land.y(can_p.x, can_p.z)
				isl.cannon = game.weapons.spawn_cannon(can_p, yaw_to_center, isl.id)
				_spawn_lantern(tw_p + Vector3(0.0, 4.3, 0.0))
				_spawn_salvage_pile(c + Vector3(-4.2, 0.0, -3.0), r)
				_spawn_supply_chest(c + Vector3(2.8, 0.0, 3.6), yaw_to_center, r)

			"seafort":
				# Enterable stone sea-fort with creaking door, battlements, and coastal cannon!
				_build_seafort(c, yaw_to_center, isl)
				var can_p := c + Vector3(cos(yaw_to_center), 0.0, -sin(yaw_to_center)) * 4.5
				can_p.y = land.y(can_p.x, can_p.z)
				isl.cannon = game.weapons.spawn_cannon(can_p, yaw_to_center, isl.id)
				_spawn_salvage_pile(c + Vector3(-5.0, 0.0, 4.0), r)
				_spawn_supply_chest(c + Vector3(0.0, 0.0, 0.5), yaw_to_center, r)

			"crown":
				# The Final Island: Towering Stone Lighthouse with rotating storm beam, stone redoubt walls, & coastal cannon!
				var lh_p := c + Vector3(-4.8, 0.0, -4.2)
				lh_p.y = land.y(lh_p.x, lh_p.z) - 0.35
				if seen:
					var lh := Lib.make("lighthouse/light_house_469cc00c", 19.5)
					lh.position = lh_p
					add_child(lh)
					_build_lighthouse_beam(lh_p + Vector3(0.0, 17.5, 0.0))
				place.block(lh_p, Vector3(6.2, 18.0, 6.2))
				# Low stone redoubt perimeter walls with 4 entry gaps so fights on the final island have real cover!
				var stone := "castle wall *#646a72"
				for k in 4:
					var ang := float(k) * (TAU / 4.0) + 0.4
					var wp := c + Vector3(cos(ang), 0.0, sin(ang)) * 8.2
					wp.y = land.y(wp.x, wp.z) - 0.1
					place.box(wp, Vector3(5.6, 1.35, 0.75), stone, -ang + PI * 0.5)
				var can_p := c + Vector3(4.8, 0.0, 3.5)
				can_p.y = land.y(can_p.x, can_p.z)
				isl.cannon = game.weapons.spawn_cannon(can_p, atan2(can_p.x - c.x, can_p.z - c.z) + PI, isl.id)
				_spawn_lantern(c + Vector3(4.5, 0.0, -4.5))
				_spawn_lantern(c + Vector3(-4.2, 0.0, 5.2))
				_spawn_salvage_pile(c + Vector3(5.6, 0.0, -1.5), r)
				_spawn_salvage_pile(c + Vector3(-5.2, 0.0, 3.6), r)
				_spawn_supply_chest(c + Vector3(0.8, 0.0, 4.6), 0.0, r)
				_spawn_supply_chest(c + Vector3(-1.4, 0.0, -5.2), PI, r)
				# Lighthouse Victory Signal Winch (unlocked once all rival crews are wiped!)
				var winch_p := lh_p + Vector3(4.5, 0.0, 3.6)
				winch_p.y = land.y(winch_p.x, winch_p.z) + 0.05
				beacon_winch = Items.lever(self, winch_p, {
					"name": "lighthouse signal winch", "color": "gold", "both_ways": true, "quiet": true,
					"then": func(by):
						if by == Yard.me:
							game.on_player_pulled_beacon_winch()
				})
				place.spot("crown_winch", winch_p, 2.2)
				place.road(isl.spot_hub, "crown_winch", "walk")

		# Scatter 3 loose RigidBody3D barrels/crates near hub & approaches (kicked/pushed/blasted/floated!)
		for k in 3:
			var ang := float(k) * (TAU / 3.0) + r.randf_range(-0.3, 0.3)
			var pp := c + Vector3(cos(ang), 0.0, sin(ang)) * r.randf_range(2.6, 6.2)
			pp.y = land.y(pp.x, pp.z) + 0.12
			_spawn_loose_prop(pp, k % 2 == 0)

		# Scatter 2–3 freshly drawn maritime weapons directly on each island!
		var w_pool: Array = game.weapons.RANGED_POOL
		for k in 3:
			var wid: String = w_pool[(isl.id * 3 + k + r.randi()) % w_pool.size()]
			var ang := float(k) * (TAU / 3.0) + r.randf_range(-0.3, 0.3)
			var wp := c + Vector3(cos(ang), 0.0, sin(ang)) * r.randf_range(3.8, 7.6)
			wp.y = land.y(wp.x, wp.z) + 0.05
			game.weapons.spawn_pickup(wid, wp)


func _build_boathouse(at: Vector3, yaw: float, isl: Dictionary) -> void:
	var prev := place.frame
	place.frame = Transform3D(Basis(Vector3.UP, yaw), at)
	var wall_s := "planks *#584738"
	var roof_s := "stone tiles *#444d56"
	place.box(Vector3(0.0, 0.0, 0.0), Vector3(6.0, 0.25, 5.4), "planks *#625040")
	# 3 walls + front wall with doorway
	place.box(Vector3(0.0, 0.25, -2.55), Vector3(6.0, 3.1, 0.3), wall_s)
	place.box(Vector3(-2.85, 0.25, 0.0), Vector3(0.3, 3.1, 5.4), wall_s)
	place.box(Vector3(2.85, 0.25, 0.0), Vector3(0.3, 3.1, 5.4), wall_s)
	place.box(Vector3(-1.95, 0.25, 2.55), Vector3(2.1, 3.1, 0.3), wall_s)
	place.box(Vector3(1.95, 0.25, 2.55), Vector3(2.1, 3.1, 0.3), wall_s)
	place.box(Vector3(0.0, 2.55, 2.55), Vector3(1.8, 0.8, 0.3), wall_s)
	# Slanted roof
	place.box(Vector3(0.0, 3.35, 0.0), Vector3(6.6, 0.28, 6.0), roof_s)
	place.frame = prev

	# Creaking hinged wooden door!
	var door_pos := at + Basis(Vector3.UP, yaw) * Vector3(0.0, 0.25, 2.55)
	var d_node := Items.door(self, door_pos, {
		"turn": yaw, "wide": 1.65, "high": 2.25, "look": "wood", "closes": true, "quiet": true,
		"then": func(by):
			if game.has_method("emit_sound"):
				game.emit_sound("Creaking Door", door_pos, 32.0, "me" if by == Yard.me else "rival")
	})
	creak_doors.append(d_node)
	plank_zones.append({"a": Vector2(at.x - 3.0, at.z), "b": Vector2(at.x + 3.0, at.z), "width": 5.4, "y": at.y + 0.25})
	place.spot("boathouse_%d" % isl.id, at + Vector3(0.0, 0.35, 0.0), 2.0)
	place.road(isl.spot_hub, "boathouse_%d" % isl.id, "walk")


func _build_watchtower(at: Vector3, yaw: float, isl: Dictionary) -> void:
	var prev := place.frame
	place.frame = Transform3D(Basis(Vector3.UP, yaw), at)
	var post_s := "log wall *#4b3828"
	var deck_s := "planks *#6c553e"
	# 4 sturdy corner posts
	for sx in [-1.6, 1.6]:
		for sz in [-1.6, 1.6]:
			place.beam(Vector3(sx, -0.4, sz), Vector3(sx, 4.9, sz), 0.26, 0.26, post_s, true)
	# Upper observation deck
	place.box(Vector3(0.0, 3.6, 0.0), Vector3(3.8, 0.25, 3.8), deck_s)
	# Low parapet rails (leaving ladder opening on +z)
	place.box(Vector3(0.0, 3.85, -1.78), Vector3(3.6, 0.95, 0.16), deck_s)
	place.box(Vector3(-1.78, 3.85, 0.0), Vector3(0.16, 0.95, 3.6), deck_s)
	place.box(Vector3(1.78, 3.85, 0.0), Vector3(0.16, 0.95, 3.6), deck_s)
	place.frame = prev

	# Climbable timber ladder up the +z face
	var lad_p := at + Basis(Vector3.UP, yaw) * Vector3(0.0, 0.0, 1.92)
	Items.ladder(self, lad_p, {"turn": yaw + PI, "high": 3.85, "wide": 0.72})
	place.spot("tower_foot_%d" % isl.id, at + Basis(Vector3.UP, yaw) * Vector3(0.0, 0.1, 2.7), 1.8)
	place.spot("tower_top_%d" % isl.id, at + Vector3(0.0, 3.9, 0.0), 1.8)
	place.road(isl.spot_hub, "tower_foot_%d" % isl.id, "walk")
	place.road("tower_foot_%d" % isl.id, "tower_top_%d" % isl.id, "climb")


func _build_seafort(at: Vector3, yaw: float, isl: Dictionary) -> void:
	var prev := place.frame
	place.frame = Transform3D(Basis(Vector3.UP, yaw), at)
	var stone := "castle wall *#5e646c"
	var trim := "stone tiles *#495058"
	# Stone courtyard floor
	place.box(Vector3(0.0, -0.1, 0.0), Vector3(8.6, 0.25, 7.4), trim)
	# Perimeter walls with front gate (+z) and back postern (-z)
	place.box(Vector3(-4.1, 0.15, 0.0), Vector3(0.55, 2.8, 7.4), stone)
	place.box(Vector3(4.1, 0.15, 0.0), Vector3(0.55, 2.8, 7.4), stone)
	for side_z in [-3.5, 3.5]:
		place.box(Vector3(-2.6, 0.15, side_z), Vector3(3.4, 2.8, 0.55), stone)
		place.box(Vector3(2.6, 0.15, side_z), Vector3(3.4, 2.8, 0.55), stone)
		place.box(Vector3(0.0, 2.45, side_z), Vector3(2.0, 0.5, 0.55), stone)
	# Battlement crenels
	for x in [-3.4, -1.6, 1.6, 3.4]:
		place.box(Vector3(x, 2.95, 3.5), Vector3(0.9, 0.6, 0.62), stone)
		place.box(Vector3(x, 2.95, -3.5), Vector3(0.9, 0.6, 0.62), stone)
	place.frame = prev

	# Two creaking sea-fort wooden doors!
	for side_z in [-3.5, 3.5]:
		var dp := at + Basis(Vector3.UP, yaw) * Vector3(0.0, 0.15, side_z)
		var d_node := Items.door(self, dp, {
			"turn": yaw, "wide": 1.85, "high": 2.25, "look": "wood", "closes": true, "quiet": true,
			"then": func(by):
				if game.has_method("emit_sound"):
					game.emit_sound("Fort Door Creak", dp, 34.0, "me" if by == Yard.me else "rival")
		})
		creak_doors.append(d_node)
	_spawn_lantern(at + Basis(Vector3.UP, yaw) * Vector3(1.5, 0.15, 4.1))
	_spawn_lantern(at + Basis(Vector3.UP, yaw) * Vector3(-1.5, 0.15, -4.1))


func _build_lighthouse_beam(origin: Vector3) -> void:
	lighthouse_beam = Node3D.new()
	lighthouse_beam.position = origin
	add_child(lighthouse_beam)
	var bulb := OmniLight3D.new()
	bulb.light_color = Color(1.0, 0.82, 0.45)
	bulb.light_energy = 7.0
	bulb.omni_range = 32.0
	lighthouse_beam.add_child(bulb)

	var m := Make.new()
	m.color = Color(1.0, 0.88, 0.52)
	m.ball("glow", Vector3.ZERO, 0.85, 1.0, 10)
	lighthouse_beam.add_child(m.node())

	# Twin sweeping soft-mist volumetric beams (custom ShaderMaterial so Look.dress never turns them opaque!)
	var cone_mesh := CylinderMesh.new()
	cone_mesh.top_radius = 0.45
	cone_mesh.bottom_radius = 6.8
	cone_mesh.height = 46.0
	var bmat := ShaderMaterial.new()
	bmat.shader = MIST_SHADER
	bmat.set_shader_parameter("tint", Color(1.0, 0.86, 0.50, 0.24))
	bmat.set_shader_parameter("soft_edge", 1.8)
	bmat.set_shader_parameter("scroll", 0.08)
	for sgn in [-1.0, 1.0]:
		var beam := MeshInstance3D.new()
		beam.mesh = cone_mesh
		beam.material_override = bmat
		beam.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		beam.position = Vector3(0.0, -3.5, sgn * 23.0)
		beam.rotation.x = sgn * (PI * 0.5 - 0.15)
		lighthouse_beam.add_child(beam)


func _spawn_lantern(at: Vector3) -> void:
	var p := Vector3(at.x, maxf(at.y, land.y(at.x, at.z)), at.z)
	place.beam(p + Vector3(0.0, -0.2, 0.0), p + Vector3(0.0, 2.3, 0.0), 0.14, 0.14, "log wall *#463628", false)
	if seen:
		Look.lamp("lantern", self, p + Vector3(0.0, 2.25, 0.0), {"color": Color(1.0, 0.72, 0.34), "power": 3.8, "reach": 16.0})


func _spawn_post_beacon(at: Vector3) -> void:
	var p := Vector3(at.x, maxf(at.y, land.y(at.x, at.z)), at.z)
	place.beam(p + Vector3(0.0, -0.2, 0.0), p + Vector3(0.0, 2.1, 0.0), 0.14, 0.14, "log wall *#463628", false)
	if seen:
		var m := Make.new()
		m.color = Color("3b3e44")
		m.box("metal", p + Vector3(0.0, 2.28, 0.0), Vector3(0.24, 0.08, 0.24), 0.01)
		m.color = Color(1.0, 0.78, 0.34)
		m.box("glow", p + Vector3(0.0, 2.12, 0.0), Vector3(0.18, 0.26, 0.18), 0.02)
		add_child(m.node())


func _spawn_salvage_pile(at: Vector3, r: RandomNumberGenerator) -> void:
	var p := Vector3(at.x, land.y(at.x, at.z) + 0.04, at.z)
	var sv := SalvageNode.new()
	sv.world = self
	sv.wood_amt = 2 + r.randi() % 2
	sv.rope_amt = 1 + r.randi() % 2
	sv.position = p
	sv.rotation.y = r.randf() * TAU
	add_child(sv)
	salvage_piles.append(sv)
	Yard.thing(sv, "wreck salvage", {"good": true, "use": true, "size": Vector3(1.2, 0.7, 1.2)})


func _spawn_supply_chest(at: Vector3, yaw: float, r: RandomNumberGenerator) -> void:
	var p := Vector3(at.x, land.y(at.x, at.z) + 0.02, at.z)
	var wid: String = game.weapons.RANGED_POOL[r.randi() % game.weapons.RANGED_POOL.size()]
	var ch := Items.chest(self, p, {
		"turn": yaw, "tall": 0.72, "quiet": true,
		"model": "treasure_chest/wooden_chest_rigged_2c7d83b1",
		"then": func(by):
			if by == Yard.me:
				Yard.did("chest")
				Yard.did("take")
				game.player_gain_salvage(2, 1)
				game.player_gain_tonic(1)
				game.weapons.spawn_pickup(wid, p + Vector3(0.0, 0.15, 0.0))
				if game.ui:
					game.ui.announce("Chest pried open! +2 Wood, +1 Rope, +1 Sea Tonic & %s!" % game.weapons.DEFS[wid].name)
	})
	chests.append(ch)


func _spawn_loose_prop(at: Vector3, is_barrel: bool) -> void:
	var rb := LooseCrate.new()
	rb.world = self
	rb.is_barrel = is_barrel
	rb.position = at + Vector3(0.0, 0.45, 0.0)
	add_child(rb)
	loose_props.append(rb)


func _build_atmosphere_props(r: RandomNumberGenerator) -> void:
	# 1. Startled Seagull Flocks perched around outer docks, rocks, & ruins!
	for isl in islands:
		var ang := r.randf() * TAU
		var gp2: Vector2 = isl.center2 + Vector2(cos(ang), sin(ang)) * (isl.radius * 0.65)
		var gp := Vector3(gp2.x, land.y(gp2.x, gp2.y) + 0.08, gp2.y)
		var flock := GullFlock.new()
		flock.world = self
		flock.position = gp
		add_child(flock)
		gull_flocks.append(flock)

	# 2. Drifting Sea-Fog Banks across straits (shared ShaderMaterial for fast rendering; uses place.q!)
	if seen:
		var vq := place.q
		var shared_fog := ShaderMaterial.new()
		shared_fog.shader = MIST_SHADER
		shared_fog.set_shader_parameter("tint", Color(0.68, 0.78, 0.86, 0.13))
		shared_fog.set_shader_parameter("soft_edge", 3.1)
		shared_fog.set_shader_parameter("scroll", 0.14)
		for i in 6:
			var ang := float(i) * (TAU / 6.0) + vq.randf_range(-0.2, 0.2)
			var dist := vq.randf_range(20.0, 44.0)
			var fb := _make_fog_bank(vq.randf_range(12.0, 18.0), shared_fog)
			var base := Vector3(cos(ang) * dist, 1.3 + float(i % 2) * 0.9, sin(ang) * dist)
			fb.position = base
			add_child(fb)
			fog_banks.append({"node": fb, "base": base, "phase": vq.randf() * TAU, "speed": vq.randf_range(0.14, 0.24)})

		# 3. Towering Storm Anvil Cloud that moves over whichever island drowns next!
		storm_cloud = _make_storm_cloud()
		storm_cloud.position = island_by_tier(0).center + Vector3(0.0, 22.0, 0.0)
		storm_cloud_target = storm_cloud.position
		add_child(storm_cloud)

	# 4. Whirlpools in the straits between outer islands & Crown
	for t in 4:
		var a := island_by_tier(t)
		var b := island_by_tier(4)
		var mid2: Vector2 = a.center2.lerp(b.center2, 0.46)
		var side2 := Vector2(-(b.center2.y - a.center2.y), b.center2.x - a.center2.x).normalized() * 8.5
		var wp2 := mid2 + side2 * (1.0 if t % 2 == 0 else -1.0)
		game.sea.spawn_whirlpool(Vector3(wp2.x, 0.0, wp2.y), 6.2)

	# 5. Kraken's Arm patrolling drowned islands (activates on Tide 1 and Tide 2!)
	var isl0 := island_by_tier(0)
	var isl1 := island_by_tier(1)
	game.sea.spawn_kraken(isl0.center, isl0.radius * 0.92, 1)
	game.sea.spawn_kraken(isl1.center, isl1.radius * 0.95, 2)


func _make_fog_bank(wide: float, mat: ShaderMaterial) -> Node3D:
	var root := Node3D.new()
	var sm := SphereMesh.new()
	sm.radius = wide * 0.45
	sm.height = 1.5
	sm.radial_segments = 10
	sm.rings = 4
	for k in 2:
		var mi := MeshInstance3D.new()
		mi.mesh = sm
		mi.material_override = mat
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mi.position = Vector3((k * 2 - 1) * wide * 0.22, float(k) * 0.35, 0.0)
		root.add_child(mi)
	return root


func _make_storm_cloud() -> Node3D:
	var root := Node3D.new()
	var cloud_mat := ShaderMaterial.new()
	cloud_mat.shader = MIST_SHADER
	cloud_mat.set_shader_parameter("tint", Color(0.14, 0.18, 0.28, 0.72))
	cloud_mat.set_shader_parameter("soft_edge", 1.3)
	cloud_mat.set_shader_parameter("scroll", 0.12)
	var sm := SphereMesh.new()
	sm.radius = 8.5
	sm.height = 6.0
	sm.radial_segments = 12
	sm.rings = 6
	var offsets := [Vector3(0, 1.5, 0), Vector3(7, 0.4, 3), Vector3(-7, 0.6, -2), Vector3(3, 0.2, -6.5), Vector3(-4, 0.0, 6.2)]
	for off in offsets:
		var mi := MeshInstance3D.new()
		mi.mesh = sm
		mi.material_override = cloud_mat
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mi.position = off
		root.add_child(mi)
	# Soft rain-curtain funnel announcing doomed island cleanly in the sky (even with bare HUD!)
	var cyl := CylinderMesh.new()
	cyl.top_radius = 7.5
	cyl.bottom_radius = 14.0
	cyl.height = 22.0
	var rmat := ShaderMaterial.new()
	rmat.shader = MIST_SHADER
	rmat.set_shader_parameter("tint", Color(0.32, 0.44, 0.62, 0.26))
	rmat.set_shader_parameter("soft_edge", 2.0)
	rmat.set_shader_parameter("scroll", 0.55)
	var curtain := MeshInstance3D.new()
	curtain.mesh = cyl
	curtain.material_override = rmat
	curtain.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	curtain.position = Vector3(0.0, -11.5, 0.0)
	root.add_child(curtain)
	return root


func _register_extra_roads() -> void:
	# All island crossings already route cleanly over bridges & zip lines; do NOT add water shortcuts!
	pass


func set_storm_cloud_island(isl: Dictionary) -> void:
	storm_cloud_target = isl.center + Vector3(0.0, 21.0, 0.0)


func is_on_planks(pos: Vector3) -> bool:
	var p2 := Vector2(pos.x, pos.z)
	for z in plank_zones:
		var a: Vector2 = z.a
		var b: Vector2 = z.b
		var ab := b - a
		var l2 := maxf(ab.length_squared(), 0.01)
		var t := clampf((p2 - a).dot(ab) / l2, 0.0, 1.0)
		var closest := a + ab * t
		if p2.distance_to(closest) < z.width * 0.55 and absf(pos.y - z.y) < 3.5:
			return true
	return false


func nearest_island(pos: Vector3) -> Dictionary:
	var best: Dictionary = islands[crown_id]
	var best_d := 1e9
	for isl in islands:
		var d: float = Vector2(pos.x - isl.center2.x, pos.z - isl.center2.y).length() - isl.radius * 0.5
		if d < best_d:
			best_d = d
			best = isl
	return best


func _physics_process(d: float) -> void:
	if lighthouse_beam:
		lighthouse_beam.rotation.y += 0.72 * d
	if storm_cloud:
		storm_cloud.position = storm_cloud.position.lerp(storm_cloud_target, 1.0 - exp(-1.1 * d))
		storm_cloud.rotation.y += 0.14 * d
	for fb in fog_banks:
		fb.phase += d * fb.speed
		fb.node.position.x = fb.base.x + sin(fb.phase) * 7.5
		fb.node.position.z = fb.base.z + cos(fb.phase * 0.7) * 5.5
		fb.node.position.y = maxf(fb.base.y, game.sea.sea_level + 1.1)


# ===================================================================================================
# WRECK SALVAGE PILE (WOOD + ROPE FOR ONE-BUTTON BUILDING)
# ===================================================================================================
class SalvageNode extends Node3D:
	var world: Node3D
	var wood_amt := 3
	var rope_amt := 2
	var taken := false

	func _ready() -> void:
		add_to_group("use")
		add_to_group("salvage")
		if world.seen:
			var planks := Lib.make("resource_bits/wood_planks_stack_small", 0.55)
			add_child(planks)
			var rope := Lib.make("fantasy_props_megakit/rope_1", 0.18)
			rope.position = Vector3(0.42, 0.02, 0.22)
			add_child(rope)

	func hint() -> String:
		return "Salvage +%d Wood, +%d Rope" % [wood_amt, rope_amt]

	func use(by: Node = null) -> bool:
		if taken or by != Yard.me:
			return false
		taken = true
		Yard.forget(self)
		world.game.player_gain_salvage(wood_amt, rope_amt)
		Yard.did("take")
		if world.seen:
			Marks.burst(world, global_position + Vector3(0.0, 0.4, 0.0), "stars", 0.9, Color("d8b46c"))
		queue_free()
		return true


# ===================================================================================================
# LOOSE RIGIDBODY3D BARRELS & CRATES (PHYSICS + SMASHABLE FOR SALVAGE!)
# ===================================================================================================
class LooseCrate extends RigidBody3D:
	var world: Node3D
	var is_barrel := true
	var hp := 0.45
	var looted := false
	var vis: Node3D = null

	func _ready() -> void:
		mass = 12.0 if is_barrel else 16.0
		collision_layer = 8
		collision_mask = 1 | 2 | 4 | 8
		add_to_group("destructible")
		var cs := CollisionShape3D.new()
		if is_barrel:
			var cyl := CylinderShape3D.new()
			cyl.radius = 0.34
			cyl.height = 0.85
			cs.shape = cyl
			cs.position.y = 0.42
		else:
			var b := BoxShape3D.new()
			b.size = Vector3(0.78, 0.78, 0.78)
			cs.shape = b
			cs.position.y = 0.39
		add_child(cs)
		if world.seen:
			var id := "containers_storage/wine_barrel_01" if is_barrel else "fantasy_props_megakit/crate_wooden"
			vis = Lib.make(id, 0.84 if is_barrel else 0.78)
			add_child(vis)

	func take_hit(share: float, from = null, _why := "", push := 5.0) -> bool:
		hp -= share
		if from is Node3D:
			var away: Vector3 = (global_position - from.global_position).normalized()
			apply_impulse((away + Vector3(0.0, 0.45, 0.0)) * maxf(push, 5.0) * 1.6)
			apply_torque_impulse(Vector3(away.z, 0.3, -away.x) * 4.5)
		if hp <= 0.0 and not looted:
			looted = true
			if from == Yard.me:
				Yard.did("break")
				world.game.player_gain_salvage(2, 1)
			if world.seen:
				Marks.burst(world, global_position + Vector3(0.0, 0.5, 0.0), "dust", 1.3, Color("9a7244"))
				if is_instance_valid(vis):
					vis.scale = Vector3(0.86, 0.82, 0.86)
		return true

	func _physics_process(d: float) -> void:
		# Float & drift dynamically on rising storm water (stays sleeping on dry ground for 0 CPU!)
		if world.game and world.game.sea and world.game.tick_count % 4 == 0:
			var sl: float = world.game.sea.sea_level
			if global_position.y < sl - 0.08:
				var depth: float = sl - global_position.y
				var drift: Vector3 = world.game.wind_dir * 45.0
				apply_central_force(Vector3(drift.x, clampf(depth * 1450.0, 0.0, 2300.0), drift.z))
				linear_velocity *= (1.0 - minf(2.0 * d * 4.0, 0.45))


# ===================================================================================================
# STARTLED SEAGULL FLOCK (SOUND TELLS MORE THAN SIGHT!)
# ===================================================================================================
class GullFlock extends Node3D:
	var world: Node3D
	var birds := []
	var startled := false
	var flight_t := 0.0
	var reset_t := 0.0

	func _ready() -> void:
		if not world.seen:
			return
		for i in 4:
			var b := Lib.make("bird/low_poly_bird_animated_82ada91f", 0.32)
			var a := float(i) * (TAU / 4.0)
			b.position = Vector3(cos(a) * 1.1, 0.05, sin(a) * 1.1)
			b.rotation.y = a
			add_child(b)
			birds.append({"node": b, "ang": a, "rad": 1.1 + 0.35 * i})

	func _physics_process(d: float) -> void:
		if startled:
			flight_t += d
			for b in birds:
				b.ang += d * 2.2
				var r_now: float = b.rad + minf(flight_t * 2.6, 8.0)
				var h_now: float = minf(flight_t * 4.5, 16.0) + sin(flight_t * 3.0 + b.ang) * 0.8
				b.node.position = Vector3(cos(b.ang) * r_now, h_now, sin(b.ang) * r_now)
				b.node.rotation.y = -b.ang + PI
				Lib.play(b.node, "fly", 0.1, 1.8)
			if flight_t > 9.0:
				startled = false
				flight_t = 0.0
				reset_t = 12.0
				for b in birds:
					b.node.position = Vector3(cos(b.ang) * 1.1, 0.05, sin(b.ang) * 1.1)
			return

		reset_t = maxf(0.0, reset_t - d)
		if reset_t > 0.0 or world.game == null:
			return
		# Check if any non-sneaking fighter walks close -> burst skyward & broadcast sound!
		if world.game.tick_count % 10 != 0:
			return
		for f in world.game.all_fighters():
			if not is_instance_valid(f) or f.get("eliminated") == true or f.get("downed") == true:
				continue
			if f.global_position.distance_to(global_position) < 7.2:
				var sneaking: bool = f.get("low") == true
				var spd: float = f.velocity.length() if "velocity" in f else 0.0
				if not sneaking and spd > 1.8:
					startled = true
					flight_t = 0.0
					var who_side: String = f.get("side") if "side" in f else "rival"
					world.game.emit_sound("Startled Gulls", global_position, 58.0, who_side)
					break
