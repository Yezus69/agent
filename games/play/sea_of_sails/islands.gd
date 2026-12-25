extends Node3D
## Procedural Archipelago Builder: 5 to 8 distinct sculpted islands, jagged reefs, on-foot quests,
## foes, multi-step hands/kitchen puzzles, loose RigidBody3D props, and the full Sea + Land navigation graph.

const Foe := preload("res://kit/foe.gd")
const Boss := preload("res://kit/boss.gd")
const Marks := preload("res://kit/marks.gd")

var seen := DisplayServer.get_name() != "headless"
var islands := []  # Array of island dicts
var reefs := []    # Array of {pos, radius, node}
var sea_spots := []  # Array of spot names on open water
var trader_isle: Dictionary = {}
var atoll_isle: Dictionary = {}
var fog_center := Vector3.ZERO
var fog_bells := []

var _rng := RandomNumberGenerator.new()
var _vis_rng := RandomNumberGenerator.new()
var _mats := {}
var _hard := 0.5
var _tide_barriers := []  # Array of {node, body, base_y, isle}
var _beacon_beams := []   # Rotating lighthouse beams once activated
var _bubble_vents := []   # Underwater air refill spots at shipwreck
var _sharks := []         # Patrolling reef sharks at shipwreck
var _loose_bodies := []   # Track loose RigidBody3D items across islands

const ISLAND_NAMES := {
	"trader": ["Saltspire Quay", "Port Brine", "Gullhaven Quay", "Copperhook Pier"],
	"grotto": ["Ebbtide Arch", "Marrow Grotto", "Whispering Cove", "Siltmouth Crag"],
	"tower": ["Brasswatch Spire", "Lantern Horn", "Cogwheel Point", "Old Windlass Rock"],
	"village": ["Driftwood Hamlet", "Kelpwatch Village", "Oarlock Bay", "Tern's Roost"],
	"jungle": ["Bramblefang Peak", "Mossback Crater", "Greenjaw Isle", "Vinecrown Ridge"],
	"smugglers": ["Cutthroat Stack", "Blackbarrel Cove", "Ropehook Den", "Bilgewater Shoal"],
	"wreck": ["Galleon's Rest", "Drowned Mast Shoal", "Barnacle Wreck", "Coral Hull Reef"],
	"atoll": ["Sovereign's Atoll", "Crown of the Trench", "Goldspire Atoll", "Sunken Crown Cay"],
}


func build_archipelago(r: RandomNumberGenerator, hard: float, game_ref: Node3D) -> Dictionary:
	_rng.seed = r.randi()
	_vis_rng.seed = _rng.randi()
	_hard = hard
	_prepare_materials()

	# Decide island count: 5 to 8 islands total (1 trader + 3..6 quest islands + 1 final atoll)
	var quest_count := 3 if hard < 0.25 else (4 if hard < 0.55 else (5 if hard < 0.80 else 6))
	if r.randf() < 0.45 and quest_count < 6:
		quest_count += 1
	var all_archetypes := ["grotto", "tower", "village", "jungle", "smugglers", "wreck"]
	# Fisher-Yates shuffle archetypes from r so every seed mixes different island quests!
	for i in range(all_archetypes.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var tmp: String = all_archetypes[i]
		all_archetypes[i] = all_archetypes[j]
		all_archetypes[j] = tmp
	var chosen_quests := all_archetypes.slice(0, quest_count)
	# First 3 of chosen_quests carry Chart Pieces 2, 3, 4! (Pirate ship holds Piece 1)
	# Remaining quest islands carry big Gold + Plank caches + Rumour clues!

	# Place islands around open sea with guaranteed clearance (>= 58 m center-to-center)
	var placed := []
	var start_ang := r.randf_range(-PI, PI)
	var trader_pos := Vector3(cos(start_ang) * r.randf_range(44.0, 58.0), 0.0, sin(start_ang) * r.randf_range(44.0, 58.0))
	placed.append({"kind": "trader", "pos": trader_pos, "radius": 17.5, "has_piece": false, "piece_idx": -1})

	var atoll_ang := wrapf(start_ang + PI + r.randf_range(-0.45, 0.45), -PI, PI)
	var atoll_pos := Vector3(cos(atoll_ang) * r.randf_range(94.0, 112.0), 0.0, sin(atoll_ang) * r.randf_range(94.0, 112.0))
	placed.append({"kind": "atoll", "pos": atoll_pos, "radius": 18.0, "has_piece": false, "piece_idx": -1})

	for qi in chosen_quests.size():
		var kind: String = chosen_quests[qi]
		var rad := 14.5 if kind == "wreck" else (18.5 if kind == "jungle" else 17.0)
		var pos := _find_island_slot(r, placed, rad, qi, chosen_quests.size(), start_ang)
		placed.append({
			"kind": kind,
			"pos": pos,
			"radius": rad,
			"has_piece": qi < 3,
			"piece_idx": qi + 1 if qi < 3 else -1,  # 1, 2, 3 (0 is Pirate Ship!)
		})

	# Build each island
	for idx in placed.size():
		var spec: Dictionary = placed[idx]
		var isl := _build_one_island(idx, spec, r, game_ref)
		islands.append(isl)
		if spec.kind == "trader":
			trader_isle = isl
		elif spec.kind == "atoll":
			atoll_isle = isl

	# Pick fog bank sector (centered on an outer channel between 2 islands, not on Trader's Quay)
	var fog_isl: Dictionary = islands[mini(2, islands.size() - 1)]
	var to_mid: Vector3 = (-fog_isl.pos).normalized()
	fog_center = fog_isl.pos + to_mid * 28.0 + Vector3(-to_mid.z, 0.0, to_mid.x) * 18.0
	fog_bells = [
		fog_center + Vector3(-16.0, 0.0, -10.0),
		fog_center + Vector3(0.0, 0.0, 4.0),
		fog_center + Vector3(16.0, 0.0, 12.0),
	]
	# Ensure bells sit on open water (pushed clear of islands)
	for bi in fog_bells.size():
		fog_bells[bi] = _push_clear_of_islands(fog_bells[bi], 10.0)

	# Place 6 to 9 jagged reefs on open water (avoiding docks & islands!)
	var reef_count := 6 if hard < 0.4 else (8 if hard < 0.75 else 10)
	for ri in reef_count:
		for tries in 25:
			var a := r.randf_range(0.0, TAU)
			var dist := r.randf_range(22.0, 118.0)
			var rp := Vector3(cos(a) * dist, 0.0, sin(a) * dist)
			if _clear_for_reef(rp):
				_build_reef(ri, rp, r)
				break

	# Build clean connected Sea Navigation Graph for the teacher's sailing pathfinder!
	_build_sea_graph(game_ref)

	return {
		"islands": islands,
		"reefs": reefs,
		"trader": trader_isle,
		"atoll": atoll_isle,
		"fog_center": fog_center,
		"fog_bells": fog_bells,
	}


func _prepare_materials() -> void:
	var sand: StandardMaterial3D = Lib.surface("sand", _vis_rng, 4.0).duplicate()
	sand.vertex_color_use_as_albedo = true
	_mats["terrain"] = sand
	var plank: StandardMaterial3D = Lib.surface("wood planks", _vis_rng, 2.4).duplicate()
	plank.albedo_color = Color(0.82, 0.68, 0.50)
	_mats["dock"] = plank
	var dark: StandardMaterial3D = Lib.surface("wood planks", _vis_rng, 2.0).duplicate()
	dark.albedo_color = Color(0.42, 0.28, 0.18)
	_mats["post"] = dark
	var stone: StandardMaterial3D = Lib.surface("stone wall", _vis_rng, 3.0).duplicate()
	stone.albedo_color = Color(0.76, 0.74, 0.68)
	_mats["stone"] = stone
	var cliff: StandardMaterial3D = Lib.surface("rock cliff", _vis_rng, 4.5).duplicate()
	cliff.albedo_color = Color(0.44, 0.43, 0.40)
	_mats["cliff"] = cliff
	var reef_m: StandardMaterial3D = Lib.surface("rock cliff", _vis_rng, 3.0).duplicate()
	reef_m.albedo_color = Color(0.22, 0.26, 0.28)
	_mats["reef"] = reef_m
	var gold := StandardMaterial3D.new()
	gold.albedo_color = Color(0.92, 0.74, 0.24)
	gold.metallic = 0.78
	gold.roughness = 0.26
	_mats["gold"] = gold
	var glow_gold := StandardMaterial3D.new()
	glow_gold.albedo_color = Color(1.0, 0.85, 0.35)
	glow_gold.emission_enabled = true
	glow_gold.emission = Color(1.0, 0.78, 0.22)
	glow_gold.emission_energy_multiplier = 2.0
	_mats["glow_gold"] = glow_gold
	var glow_cyan := StandardMaterial3D.new()
	glow_cyan.albedo_color = Color(0.32, 0.92, 1.0)
	glow_cyan.emission_enabled = true
	glow_cyan.emission = Color(0.22, 0.78, 0.95)
	glow_cyan.emission_energy_multiplier = 2.2
	_mats["glow_cyan"] = glow_cyan


func _find_island_slot(r: RandomNumberGenerator, placed: Array, rad: float, idx: int, total: int, base_ang: float) -> Vector3:
	for tries in 60:
		var sector := base_ang + TAU * (float(idx) + 0.5) / float(total + 1) + r.randf_range(-0.45, 0.45)
		var dist := r.randf_range(50.0, 108.0)
		var p := Vector3(cos(sector) * dist, 0.0, sin(sector) * dist)
		var ok := true
		for o in placed:
			if Vector2(p.x - o.pos.x, p.z - o.pos.z).length() < rad + o.radius + 32.0:
				ok = false
				break
		if ok:
			return p
	var fb_ang := base_ang + TAU * float(idx + 1) / float(total + 2)
	return Vector3(cos(fb_ang) * 86.0, 0.0, sin(fb_ang) * 86.0)


func _push_clear_of_islands(p: Vector3, margin: float) -> Vector3:
	var out := Vector3(p.x, 0.0, p.z)
	for isl in islands:
		var away := Vector2(out.x - isl.pos.x, out.z - isl.pos.z)
		var req: float = isl.hull_radius + margin
		if away.length() < req:
			var n2 := away.normalized() if away.length() > 0.1 else Vector2(1.0, 0.0)
			out.x = isl.pos.x + n2.x * req
			out.z = isl.pos.z + n2.y * req
	return out


func _clear_for_reef(p: Vector3) -> bool:
	for isl in islands:
		if Vector2(p.x - isl.pos.x, p.z - isl.pos.z).length() < isl.hull_radius + 17.0:
			return false
		if Vector2(p.x - isl.moor_pos.x, p.z - isl.moor_pos.z).length() < 16.0:
			return false
	for rf in reefs:
		if Vector2(p.x - rf.pos.x, p.z - rf.pos.z).length() < 22.0:
			return false
	return true


func _build_reef(idx: int, pos: Vector3, r: RandomNumberGenerator) -> void:
	var root := Node3D.new()
	root.name = "Reef_%d" % idx
	root.position = pos
	add_child(root)
	var rad := r.randf_range(4.2, 6.2)
	if seen:
		# Turquoise shallow shoal disc beneath waterline + 4 jagged protruding sea rocks
		var shoal := MeshInstance3D.new()
		var sc := CylinderMesh.new()
		sc.top_radius = rad + 2.2
		sc.bottom_radius = rad + 3.0
		sc.height = 0.4
		sc.radial_segments = 16
		shoal.mesh = sc
		shoal.position.y = -0.95
		var sm := StandardMaterial3D.new()
		sm.albedo_color = Color(0.18, 0.68, 0.64)
		sm.roughness = 0.9
		shoal.material_override = sm
		root.add_child(shoal)
		for k in 4:
			var a := TAU * float(k) / 4.0 + _vis_rng.randf_range(-0.4, 0.4)
			var rr := _vis_rng.randf_range(0.6, rad * 0.62)
			var rk := Lib.make("stylized_nature_megakit/rock_medium_%d" % (1 + (idx + k) % 3), _vis_rng.randf_range(1.6, 3.0))
			rk.position = Vector3(cos(a) * rr, -0.55, sin(a) * rr)
			rk.rotation.y = _vis_rng.randf_range(0.0, TAU)
			root.add_child(rk)
	reefs.append({"pos": pos, "radius": rad, "node": root})
	Yard.thing(root, "jagged reef", {"hurts": true, "size": Vector3(rad * 2.0, 2.2, rad * 2.0)})


func _build_one_island(idx: int, spec: Dictionary, r: RandomNumberGenerator, game_ref: Node3D) -> Dictionary:
	var kind: String = spec.kind
	var pos: Vector3 = spec.pos
	var rad: float = spec.radius
	var pool: Array = ISLAND_NAMES[kind]
	var iname: String = pool[(r.randi() + idx) % pool.size()]
	# Face the dock generally toward the archipelago center (open sea!)
	var to_center := (-pos).normalized()
	if to_center.length() < 0.1:
		to_center = Vector3(0.0, 0.0, 1.0)
	var dock_yaw := atan2(-to_center.x, -to_center.z)
	var dock_dir := Vector3(-sin(dock_yaw), 0.0, -cos(dock_yaw))

	var root := Node3D.new()
	root.name = "Island_%d_%s" % [idx, kind]
	root.position = pos
	add_child(root)

	var isl := {
		"idx": idx,
		"kind": kind,
		"name": iname,
		"pos": pos,
		"radius": rad,
		"hull_radius": rad + 1.5,
		"dock_yaw": dock_yaw,
		"dock_dir": dock_dir,
		"dock_pos": pos + dock_dir * (rad + 2.8) + Vector3(0.0, 1.45, 0.0),
		"moor_pos": pos + dock_dir * (rad + 12.0),
		"has_piece": spec.has_piece,
		"piece_idx": spec.piece_idx,
		"discovered": kind == "trader",
		"rumoured": false,
		"completed": false,
		"root": root,
		"spots": [],
		"quest": {},
		"reward_pos": pos + Vector3(0.0, 3.0, 0.0),
		"landmark": "",
	}

	var dock_spot := "isl_%d_dock" % idx
	var moor_spot := "isl_%d_moor" % idx
	isl["dock_spot"] = dock_spot
	isl["moor_spot"] = moor_spot

	# Build sculpted terrain & dock (shipwreck has a small coral cay + submerged tall ship!)
	if kind == "wreck":
		_build_wreck_shoal(isl, r, game_ref)
	else:
		_build_sculpted_island(isl, r)
		_build_wooden_dock(isl)
		Yard.spot(dock_spot, isl.dock_pos, 2.2)
		Yard.spot(moor_spot, Vector3(isl.moor_pos.x, 2.95, isl.moor_pos.z), 12.0)
		match kind:
			"trader":
				_populate_trader_quay(isl, r, game_ref)
			"grotto":
				_populate_tidal_grotto(isl, r, game_ref)
			"tower":
				_populate_clockwork_tower(isl, r, game_ref)
			"village":
				_populate_driftwood_village(isl, r, game_ref)
			"jungle":
				_populate_bramblefang_jungle(isl, r, game_ref)
			"smugglers":
				_populate_cutthroat_cove(isl, r, game_ref)
			"atoll":
				_populate_sovereign_atoll(isl, r, game_ref)

	return isl


func _island_height(kind: String, lx: float, lz: float, rad: float, dock_dir: Vector3, seed_off: float) -> float:
	# Gentle coastal beaches (<= 33 deg) so a swimming hero can ALWAYS wade smoothly ashore anywhere!
	var p2 := Vector2(lx, lz)
	var dist := p2.length()
	var ang := atan2(lx, lz)
	var coast_n := 1.0 + 0.12 * sin(ang * 3.0 + seed_off) + 0.06 * cos(ang * 5.0 - seed_off * 1.7)
	var r_eff := rad * coast_n
	var u := clampf(dist / r_eff, 0.0, 1.4)
	if u >= 1.32:
		return -3.6
	var base := smoothstep(1.30, 0.64, u)
	var h := -3.5 + base * 5.05  # -3.5 seabed -> +1.55 golden beach (max slope ~32 deg!)
	var inner := smoothstep(0.76, 0.18, u)
	match kind:
		"trader":
			h += inner * 1.3
		"village":
			h += inner * 1.9
		"tower":
			h += inner * 3.2
		"grotto":
			h += inner * 2.8
		"jungle":
			var rim := exp(-pow((u - 0.62) / 0.20, 2.0)) * 3.4
			h += inner * 1.6 + rim
		"smugglers":
			var ridge := exp(-pow((u - 0.68) / 0.20, 2.0)) * 3.2
			h += inner * 1.5 + ridge
		"atoll":
			var crown := exp(-pow((u - 0.68) / 0.18, 2.0)) * 3.8
			h += inner * 1.3 + crown
	# Carve a wide smooth beach cove & inner trail along the dock axis!
	var align := p2.normalized().dot(Vector2(dock_dir.x, dock_dir.z)) if dist > 0.5 else 1.0
	var side_dist := absf(lx * (-dock_dir.z) + lz * dock_dir.x)
	if align > 0.35:
		var path_k := smoothstep(0.35, 0.78, align) * smoothstep(1.15, 0.35, u)
		h = lerpf(h, 1.55, path_k * 0.85)
	elif side_dist < 4.5 and u < 0.75:
		var mid_k := smoothstep(4.5, 1.5, side_dist) * smoothstep(0.75, 0.35, u)
		h = lerpf(h, 2.1, mid_k * 0.65)
	h += sin(lx * 0.28 + seed_off) * cos(lz * 0.26 - seed_off) * 0.28 * base
	return h


func _build_sculpted_island(isl: Dictionary, r: RandomNumberGenerator) -> void:
	var rad: float = isl.radius
	var kind: String = isl.kind
	var dock_dir: Vector3 = isl.dock_dir
	var seed_off := r.randf_range(0.0, TAU)
	isl["seed_off"] = seed_off

	var span := rad * 2.78
	var grid := 18
	var step := span / float(grid)
	var half := span * 0.5

	var verts := PackedVector3Array()
	var cols := PackedColorArray()
	var uvs := PackedVector2Array()
	var norms := PackedVector3Array()
	var indices := PackedInt32Array()

	var hs := PackedFloat32Array()
	hs.resize((grid + 1) * (grid + 1))
	for j in grid + 1:
		for i in grid + 1:
			var lx := -half + float(i) * step
			var lz := -half + float(j) * step
			hs[j * (grid + 1) + i] = _island_height(kind, lx, lz, rad, dock_dir, seed_off)

	var grass_col := Color(0.32, 0.56, 0.24)
	if kind == "jungle":
		grass_col = Color(0.18, 0.48, 0.20)
	elif kind == "grotto":
		grass_col = Color(0.38, 0.48, 0.34)
	elif kind == "atoll":
		grass_col = Color(0.56, 0.52, 0.30)
	elif kind == "smugglers":
		grass_col = Color(0.34, 0.42, 0.26)
	var sand_col := Color(0.92, 0.82, 0.58)
	var wet_sand := Color(0.62, 0.54, 0.38)
	var rock_col := Color(0.46, 0.44, 0.42)

	for j in grid + 1:
		for i in grid + 1:
			var lx := -half + float(i) * step
			var lz := -half + float(j) * step
			var hy := hs[j * (grid + 1) + i]
			verts.append(Vector3(lx, hy, lz))
			uvs.append(Vector2(lx * 0.12, lz * 0.12))
			var hx0 := hs[j * (grid + 1) + maxi(0, i - 1)]
			var hx1 := hs[j * (grid + 1) + mini(grid, i + 1)]
			var hz0 := hs[maxi(0, j - 1) * (grid + 1) + i]
			var hz1 := hs[mini(grid, j + 1) * (grid + 1) + i]
			var n := Vector3(hx0 - hx1, 2.0 * step, hz0 - hz1).normalized()
			norms.append(n)
			# Vertex-blended biome color: seabed -> wet sand -> golden beach -> grass -> cliff rock
			var c := wet_sand
			if hy > 0.2:
				c = wet_sand.lerp(sand_col, clampf((hy - 0.2) / 1.1, 0.0, 1.0))
			if hy > 1.85:
				c = c.lerp(grass_col, clampf((hy - 1.85) / 1.1, 0.0, 1.0))
			var steep := clampf((0.86 - n.y) * 3.5, 0.0, 1.0)
			c = c.lerp(rock_col, steep)
			if hy > 5.8:
				c = c.lerp(rock_col.lightened(0.08), clampf((hy - 5.8) / 2.5, 0.0, 1.0))
			cols.append(c)

	var faces := PackedVector3Array()
	for j in grid:
		for i in grid:
			var a := j * (grid + 1) + i
			var b := a + 1
			var c := a + (grid + 1)
			var d := c + 1
			indices.append_array([a, b, c, b, d, c])
			faces.append_array([verts[a], verts[b], verts[c], verts[b], verts[d], verts[c]])

	var sb := StaticBody3D.new()
	sb.name = "TerrainBody"
	sb.collision_layer = 1
	sb.collision_mask = 0
	var col := CollisionShape3D.new()
	var conc := ConcavePolygonShape3D.new()
	conc.set_faces(faces)
	col.shape = conc
	sb.add_child(col)
	isl.root.add_child(sb)

	if seen:
		var arrays := []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = verts
		arrays[Mesh.ARRAY_NORMAL] = norms
		arrays[Mesh.ARRAY_COLOR] = cols
		arrays[Mesh.ARRAY_TEX_UV] = uvs
		arrays[Mesh.ARRAY_INDEX] = indices
		var am := ArrayMesh.new()
		am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
		var mi := MeshInstance3D.new()
		mi.name = "TerrainMesh"
		mi.mesh = am
		mi.material_override = _mats["terrain"]
		isl.root.add_child(mi)

	# Helper to query terrain height on this island
	isl["height_at"] = func(lx: float, lz: float) -> float:
		return _island_height(kind, lx, lz, rad, dock_dir, seed_off)


func _island_y(isl: Dictionary, lx: float, lz: float) -> float:
	if isl.has("height_at"):
		return isl.height_at.call(lx, lz)
	return 1.5


func _build_wooden_dock(isl: Dictionary) -> void:
	# Sturdy wooden jetty projecting from the beach into open harbour water
	var dir: Vector3 = isl.dock_dir
	var yaw: float = isl.dock_yaw
	var dock_len := 8.5
	var start_r: float = isl.radius - 3.6
	var mid_p := dir * (start_r + dock_len * 0.5)
	var root := Node3D.new()
	root.name = "Jetty"
	root.position = Vector3(mid_p.x, 1.45, mid_p.z)
	root.rotation.y = yaw
	isl.root.add_child(root)

	var sb := StaticBody3D.new()
	sb.collision_layer = 1
	sb.collision_mask = 0
	var c := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = Vector3(3.6, 0.35, dock_len)
	c.shape = b
	c.position = Vector3(0.0, -0.175, 0.0)
	sb.add_child(c)
	# Smooth ramp from dock end back onto sandy beach
	var rc := CollisionShape3D.new()
	var rb := BoxShape3D.new()
	rb.size = Vector3(3.4, 0.3, 3.2)
	rc.shape = rb
	rc.position = Vector3(0.0, -0.05, dock_len * 0.5 + 1.1)
	rc.rotation.x = 0.08
	sb.add_child(rc)
	root.add_child(sb)

	if seen:
		var m := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(3.6, 0.28, dock_len)
		m.mesh = bm
		m.position.y = -0.14
		m.material_override = _mats["dock"]
		root.add_child(m)
		# Batch all 6 pilings + lantern post into ONE MeshInstance3D per dock!
		var pst := SurfaceTool.new()
		pst.begin(Mesh.PRIMITIVE_TRIANGLES)
		var pc := CylinderMesh.new()
		pc.top_radius = 0.18
		pc.bottom_radius = 0.22
		pc.height = 5.0
		pc.radial_segments = 8
		for zoff in [-dock_len * 0.44, 0.0, dock_len * 0.44]:
			for sx in [-1.55, 1.55]:
				pst.append_from(pc, 0, Transform3D(Basis.IDENTITY, Vector3(sx, -1.5, zoff)))
		var lpc := CylinderMesh.new()
		lpc.top_radius = 0.09
		lpc.bottom_radius = 0.12
		lpc.height = 3.2
		lpc.radial_segments = 8
		pst.append_from(lpc, 0, Transform3D(Basis.IDENTITY, Vector3(1.55, 1.4, -dock_len * 0.42)))
		var pmesh := MeshInstance3D.new()
		pmesh.mesh = pst.commit()
		pmesh.material_override = _mats["post"]
		root.add_child(pmesh)
		var lan := Lib.make("lantern/old_lantern_70ec1b6c", 0.55)
		lan.position = Vector3(1.55, 2.95, -dock_len * 0.42)
		root.add_child(lan)
		var lgt := OmniLight3D.new()
		lgt.position = Vector3(1.55, 3.1, -dock_len * 0.42)
		lgt.light_color = Color(1.0, 0.80, 0.42)
		lgt.light_energy = 2.4
		lgt.omni_range = 15.0
		lgt.shadow_enabled = false
		root.add_child(lgt)

	isl.dock_pos = isl.pos + dir * (start_r + dock_len - 1.2) + Vector3(0.0, 1.50, 0.0)
	isl["beach_pos"] = isl.pos + dir * (start_r - 1.8) + Vector3(0.0, _island_y(isl, dir.x * (start_r - 1.8), dir.z * (start_r - 1.8)) + 0.1, 0.0)


func _scatter_palms_and_rocks(isl: Dictionary, _r: RandomNumberGenerator, palm_count: int, rock_count: int, keep_clear: Array) -> void:
	if not seen:
		return
	var rad: float = isl.radius
	for i in palm_count:
		for tries in 12:
			var a := _vis_rng.randf_range(0.0, TAU)
			var d := _vis_rng.randf_range(rad * 0.25, rad * 0.86)
			var lx := cos(a) * d
			var lz := sin(a) * d
			var hy := _island_y(isl, lx, lz)
			if hy < 1.1:
				continue
			var wp: Vector3 = isl.pos + Vector3(lx, hy, lz)
			var bad := false
			for kc in keep_clear:
				if Vector2(wp.x - kc[0].x, wp.z - kc[0].z).length() < kc[1]:
					bad = true
					break
			if bad:
				continue
			var p := Lib.make("ultimate_stylized_nature/palmtree_%d" % (1 + (i + _vis_rng.randi()) % 3), _vis_rng.randf_range(6.2, 9.6))
			p.position = Vector3(lx, hy - 0.25, lz)
			p.rotation = Vector3(_vis_rng.randf_range(-0.12, 0.12), _vis_rng.randf_range(0.0, TAU), _vis_rng.randf_range(-0.12, 0.12))
			isl.root.add_child(p)
			break
	for i in rock_count:
		for tries in 10:
			var a := _vis_rng.randf_range(0.0, TAU)
			var d := _vis_rng.randf_range(rad * 0.45, rad * 0.96)
			var lx := cos(a) * d
			var lz := sin(a) * d
			var hy := _island_y(isl, lx, lz)
			if hy < -0.4:
				continue
			var wp: Vector3 = isl.pos + Vector3(lx, hy, lz)
			var bad := false
			for kc in keep_clear:
				if Vector2(wp.x - kc[0].x, wp.z - kc[0].z).length() < kc[1]:
					bad = true
					break
			if bad:
				continue
			var rk := Lib.make("stylized_nature_megakit/rock_medium_%d" % (1 + (i % 3)), _vis_rng.randf_range(1.4, 3.0))
			rk.position = Vector3(lx, hy - 0.3, lz)
			rk.rotation.y = _vis_rng.randf_range(0.0, TAU)
			isl.root.add_child(rk)
			break


func _place_solid_cottage(parent: Node3D, local_p: Vector3, yaw: float, model_id: String, tall: float, foot: Vector3) -> void:
	# Unconditional StaticBody3D collider so drawn & headless twins have IDENTICAL physics!
	var sb := StaticBody3D.new()
	sb.collision_layer = 1
	sb.collision_mask = 0
	sb.position = local_p
	sb.rotation.y = yaw
	var col := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = foot
	col.shape = box
	col.position.y = foot.y * 0.5
	sb.add_child(col)
	if seen:
		var m := Lib.make(model_id, tall)
		sb.add_child(m)
	parent.add_child(sb)


func _add_loose_prop(parent: Node3D, world_pos: Vector3, model_id: String, tall: float, mass := 20.0) -> RigidBody3D:
	var rb := RigidBody3D.new()
	rb.name = "LooseProp_%d" % _loose_bodies.size()
	rb.mass = mass
	rb.linear_damp = 0.8
	rb.angular_damp = 1.4
	rb.collision_layer = 8
	rb.collision_mask = 1 | 2 | 4 | 8
	var col := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(tall * 0.85, tall, tall * 0.85)
	col.shape = box
	col.position.y = tall * 0.5
	rb.add_child(col)
	if seen:
		var m := Lib.make(model_id, tall)
		rb.add_child(m)
	parent.add_child(rb)
	rb.global_position = world_pos
	_loose_bodies.append(rb)
	return rb


func _make_float_label(parent: Node3D, text: String, offset: Vector3, col := Color(1.0, 0.95, 0.72), px := 0.0085) -> Label3D:
	if not seen:
		return null
	var l := Label3D.new()
	l.text = text
	l.position = offset
	l.pixel_size = px
	l.font_size = 36
	l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	l.modulate = col
	l.outline_size = 10
	l.outline_modulate = Color(0.10, 0.06, 0.03)
	l.no_depth_test = false
	parent.add_child(l)
	return l


func _make_beacon_pillar(parent: Node3D, pos: Vector3, col: Color) -> MeshInstance3D:
	if not seen:
		return null
	var m := MeshInstance3D.new()
	var c := CylinderMesh.new()
	c.top_radius = 0.25
	c.bottom_radius = 0.65
	c.height = 6.0
	m.mesh = c
	m.position = pos + Vector3(0.0, 3.0, 0.0)
	m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(col.r, col.g, col.b, 0.32)
	mat.emission_enabled = true
	mat.emission = col
	mat.emission_energy_multiplier = 2.0
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.material_override = mat
	parent.add_child(m)
	return m


func _make_chest_node(parent: Node3D, local_p: Vector3, yaw: float, label_text: String, model_id := "treasure_chest/handpainted_chest_234df5a7") -> Node3D:
	var n := Node3D.new()
	n.name = "QuestChest"
	n.position = local_p
	n.rotation.y = yaw
	parent.add_child(n)
	if seen:
		var m := Lib.make(model_id, 0.9)
		n.add_child(m)
		var ring := MeshInstance3D.new()
		var t := TorusMesh.new()
		t.inner_radius = 0.85
		t.outer_radius = 1.05
		ring.mesh = t
		ring.position.y = 0.1
		ring.material_override = _mats["glow_gold"]
		n.add_child(ring)
		_make_float_label(n, label_text, Vector3(0.0, 1.55, 0.0), Color(1.0, 0.90, 0.35))
	Yard.thing(n, "chart chest", {"good": true, "use": true, "size": Vector3(1.1, 0.9, 0.8)})
	return n


func _connect_walk_chain(isl: Dictionary, pts: Array, open_last := Callable()) -> Array:
	var names := []
	var prev := "isl_%d_dock" % isl.idx
	for i in pts.size():
		var sn := "isl_%d_p%d" % [isl.idx, i]
		Yard.spot(sn, pts[i], 2.4)
		var op := open_last if (i == pts.size() - 1 and open_last.is_valid()) else Callable()
		Yard.road(prev, sn, "walk", op, true)
		names.append(sn)
		prev = sn
	isl.spots = names
	return names


# ==============================================================================================
# 1. TRADER'S QUAY (Starting Haven, Upgrades, Rumours, Loose Dock Crates)
# ==============================================================================================
func _populate_trader_quay(isl: Dictionary, r: RandomNumberGenerator, _game: Node3D) -> void:
	isl.landmark = "Harbour"
	var dir: Vector3 = isl.dock_dir
	var side := Vector3(-dir.z, 0.0, dir.x)
	var plaza_l := -dir * 1.5
	var py := _island_y(isl, plaza_l.x, plaza_l.z)
	var plaza_w: Vector3 = isl.pos + Vector3(plaza_l.x, py, plaza_l.z)

	# Coastal cottages framing the harbour square (identical collider drawn & headless!)
	var h1l := -dir * 8.5 + side * 6.0
	_place_solid_cottage(isl.root, Vector3(h1l.x, _island_y(isl, h1l.x, h1l.z) - 0.3, h1l.z), isl.dock_yaw + 0.35, "house/handpainted_house_2_8a5a4ae7", 6.2, Vector3(6.2, 5.0, 6.2))
	var h2l := -dir * 7.5 - side * 7.0
	_place_solid_cottage(isl.root, Vector3(h2l.x, _island_y(isl, h2l.x, h2l.z) - 0.3, h2l.z), isl.dock_yaw - 0.45, "house/handpainted_house_9ed42b3f", 5.8, Vector3(4.5, 5.0, 5.8))
	if seen:
		var bell_p := dir * 4.5 + side * 5.2
		var b_y := _island_y(isl, bell_p.x, bell_p.z)
		var bell := Lib.make("bell/bell_528a4d85", 0.9)
		bell.position = Vector3(bell_p.x, b_y + 2.4, bell_p.z)
		isl.root.add_child(bell)
		var rowboat := Lib.make("boat/small_boat_64629529", 1.2)
		var rbl := dir * 9.5 - side * 5.5
		rowboat.position = Vector3(rbl.x, 0.35, rbl.z)
		rowboat.rotation.y = isl.dock_yaw + 0.6
		isl.root.add_child(rowboat)

	# Merchant Orin (gives Rumours!)
	var npc_l := plaza_l + side * 3.8
	var npc_y := _island_y(isl, npc_l.x, npc_l.z)
	var trader_node := Node3D.new()
	trader_node.name = "TraderOrin"
	trader_node.position = Vector3(npc_l.x, npc_y, npc_l.z)
	trader_node.rotation.y = isl.dock_yaw
	isl.root.add_child(trader_node)
	if seen:
		var m := Lib.make("people/villager_man", 1.78)
		trader_node.add_child(m)
		_make_float_label(trader_node, "ORIN — RUMOURS (5g)", Vector3(0.0, 2.35, 0.0), Color(1.0, 0.92, 0.55))
	Yard.thing(trader_node, "trader", {"good": true, "use": true, "size": Vector3(0.8, 1.8, 0.8)})

	# 4 Physical Shipyard Upgrade Stalls right along the harbour square!
	var stalls := []
	var goods := [
		{"id": "sails", "label": "SILK SAILS (12g)", "cost": 12, "model": "map/map_5e6aac9a", "tall": 0.85, "bought": false},
		{"id": "ram", "label": "IRON RAM (12g)", "cost": 12, "model": "anchor/anchor_7549ebc6", "tall": 1.0, "bought": false},
		{"id": "hearts", "label": "SEA-HEART +2 (10g)", "cost": 10, "model": "fantasy_props_megakit/barrel", "tall": 0.85, "bought": false},
		{"id": "planks", "label": "2 PLANKS (4g)", "cost": 4, "model": "resource_bits/wood_planks_stack_small", "tall": 0.6, "bought": false},
	]
	for gi in goods.size():
		var g: Dictionary = goods[gi]
		var off := (float(gi) - 1.5) * 3.1
		var sl := plaza_l - dir * 3.2 + side * off
		var sy := _island_y(isl, sl.x, sl.z)
		var sn := Node3D.new()
		sn.name = "Stall_%s" % g.id
		sn.position = Vector3(sl.x, sy, sl.z)
		sn.rotation.y = isl.dock_yaw
		isl.root.add_child(sn)
		if seen:
			var ped := MeshInstance3D.new()
			var pb := BoxMesh.new()
			pb.size = Vector3(1.5, 0.78, 1.1)
			ped.mesh = pb
			ped.position.y = 0.39
			ped.material_override = _mats["dock"]
			sn.add_child(ped)
			var item_m := Lib.make(g.model, g.tall)
			item_m.position.y = 0.82
			sn.add_child(item_m)
			var lbl := _make_float_label(sn, g.label, Vector3(0.0, 2.05, 0.0), Color(0.98, 0.88, 0.45))
			g["label_node"] = lbl
		g["node"] = sn
		g["world_pos"] = isl.pos + Vector3(sl.x, sy, sl.z)
		stalls.append(g)
		Yard.thing(sn, "shipyard stall", {"good": true, "use": true, "size": Vector3(1.5, 1.5, 1.1)})

	# Loose RigidBody3D barrels & crates near the jetty (pushable/rollable physics!)
	for bi in 3:
		var bl: Vector3 = dir * (float(isl.radius) - 5.2) + side * (2.6 + float(bi) * 1.15)
		var by := _island_y(isl, bl.x, bl.z)
		_add_loose_prop(isl.root, isl.pos + Vector3(bl.x, by + 0.15, bl.z), "fantasy_props_megakit/barrel" if bi % 2 == 0 else "fantasy_props_megakit/crate_wooden", 0.82, 16.0)

	_scatter_palms_and_rocks(isl, r, 6, 5, [[plaza_w, 9.0], [isl.dock_pos, 6.5]])
	_connect_walk_chain(isl, [isl.beach_pos, plaza_w])
	isl.quest = {"trader_node": trader_node, "stalls": stalls, "rumours_bought": 0}


# ==============================================================================================
# 2. TIDAL GROTTO ISLE (Cave That Only Opens at Low Tide!)
# ==============================================================================================
func _populate_tidal_grotto(isl: Dictionary, r: RandomNumberGenerator, _game: Node3D) -> void:
	isl.landmark = "Sea Arch"
	var dir: Vector3 = isl.dock_dir
	var side := Vector3(-dir.z, 0.0, dir.x)
	var mouth_l := dir * 2.5
	var cave_l := -dir * 6.5
	var my := _island_y(isl, mouth_l.x, mouth_l.z)
	var cy := _island_y(isl, cave_l.x, cave_l.z)
	var mouth_w: Vector3 = isl.pos + Vector3(mouth_l.x, my, mouth_l.z)
	var cave_w: Vector3 = isl.pos + Vector3(cave_l.x, cy, cave_l.z)

	# Build sculpted rocky Sea-Arch cavern dome over the inner cove (deep foundations so zero floating!)
	var arch_root := Node3D.new()
	arch_root.name = "SeaGrotto"
	arch_root.position = Vector3(cave_l.x, cy, cave_l.z)
	arch_root.rotation.y = isl.dock_yaw
	isl.root.add_child(arch_root)

	var sb := StaticBody3D.new()
	sb.collision_layer = 1
	sb.collision_mask = 0
	for sx in [-5.6, 5.6]:
		var wc := CollisionShape3D.new()
		var wb := BoxShape3D.new()
		wb.size = Vector3(2.4, 9.5, 12.0)
		wc.shape = wb
		wc.position = Vector3(sx, 2.5, 0.0)
		sb.add_child(wc)
	var bc := CollisionShape3D.new()
	var bb := BoxShape3D.new()
	bb.size = Vector3(13.0, 9.5, 2.4)
	bc.shape = bb
	bc.position = Vector3(0.0, 2.5, 5.6)
	sb.add_child(bc)
	var rc := CollisionShape3D.new()
	var rb := BoxShape3D.new()
	rb.size = Vector3(13.2, 2.6, 12.6)
	rc.shape = rb
	rc.position = Vector3(0.0, 7.2, 0.0)
	sb.add_child(rc)
	arch_root.add_child(sb)

	if seen:
		# Sculpted mossy rock arch formed from overlapping hand-painted boulder clusters + glowing sea crystals!
		for sz in [-4.5, -1.5, 1.5, 4.5]:
			for sx in [-5.6, 5.6]:
				var rk := Lib.make("stylized_nature_megakit/rock_medium_%d" % (1 + int(absf(sz + sx)) % 3), 5.6)
				rk.position = Vector3(sx, -0.8, sz)
				rk.rotation.y = sz * 0.4 + sx * 0.2
				arch_root.add_child(rk)
				var rk_top := Lib.make("stylized_nature_megakit/rock_medium_%d" % (1 + int(absf(sz * 2.0)) % 3), 4.6)
				rk_top.position = Vector3(sx * 0.72, 4.6, sz)
				rk_top.rotation = Vector3(0.2, sz * 0.5, -signf(sx) * 0.45)
				arch_root.add_child(rk_top)
		for sx in [-3.4, 0.0, 3.4]:
			var back_r := Lib.make("stylized_nature_megakit/rock_medium_%d" % (1 + int(absf(sx)) % 3), 6.2)
			back_r.position = Vector3(sx, -0.5, 5.8)
			back_r.rotation.y = sx * 0.6
			arch_root.add_child(back_r)
			var crown_r := Lib.make("stylized_nature_megakit/rock_medium_%d" % (1 + int(absf(sx + 1.0)) % 3), 5.2)
			crown_r.position = Vector3(sx, 6.2, 0.5)
			crown_r.rotation = Vector3(0.1, sx * 0.7, 0.15)
			arch_root.add_child(crown_r)
		# Bioluminescent cyan sea-crystals lighting the cavern interior!
		for cpos in [Vector3(-3.8, 0.8, -1.5), Vector3(3.8, 0.8, -1.0), Vector3(-3.2, 0.8, 3.2), Vector3(3.2, 0.8, 3.0)]:
			var cry := MeshInstance3D.new()
			var cc := CylinderMesh.new()
			cc.top_radius = 0.06
			cc.bottom_radius = 0.34
			cc.height = 1.8
			cc.radial_segments = 6
			cry.mesh = cc
			cry.position = cpos
			cry.rotation = Vector3(0.15, cpos.x, -signf(cpos.x) * 0.28)
			cry.material_override = _mats["glow_cyan"]
			arch_root.add_child(cry)
		var gl := OmniLight3D.new()
		gl.position = Vector3(0.0, 4.4, 1.5)
		gl.light_color = Color(0.28, 0.92, 0.98)
		gl.light_energy = 3.8
		gl.omni_range = 16.0
		arch_root.add_child(gl)

	# Tide Barrier Curtain at the cave mouth (blocks entry at HIGH tide, drops completely away at LOW tide!)
	var barrier := Node3D.new()
	barrier.name = "TideGate"
	barrier.position = Vector3(0.0, 0.0, -5.4)
	arch_root.add_child(barrier)
	var bbody := StaticBody3D.new()
	bbody.collision_layer = 1
	bbody.collision_mask = 0
	var bcol := CollisionShape3D.new()
	var bbox := BoxShape3D.new()
	bbox.size = Vector3(7.8, 5.6, 1.0)
	bcol.shape = bbox
	bcol.position.y = 2.8
	bbody.add_child(bcol)
	barrier.add_child(bbody)
	var tide_lbl: Label3D = null
	if seen:
		var wm := MeshInstance3D.new()
		var wb := BoxMesh.new()
		wb.size = Vector3(8.6, 5.2, 0.9)
		wm.mesh = wb
		wm.position.y = 2.6
		var tmat := StandardMaterial3D.new()
		tmat.albedo_color = Color(0.10, 0.56, 0.66, 0.72)
		tmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		tmat.roughness = 0.14
		tmat.emission_enabled = true
		tmat.emission = Color(0.08, 0.36, 0.48)
		wm.material_override = tmat
		barrier.add_child(wm)
		# White surf foam crest rolling across the top of the high-tide barrier!
		var foam_cap := MeshInstance3D.new()
		var fc := CylinderMesh.new()
		fc.top_radius = 0.52
		fc.bottom_radius = 0.58
		fc.height = 8.8
		foam_cap.mesh = fc
		foam_cap.position.y = 5.2
		foam_cap.rotation.z = PI * 0.5
		var fmat := StandardMaterial3D.new()
		fmat.albedo_color = Color(0.90, 0.97, 1.0, 0.86)
		fmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		foam_cap.material_override = fmat
		barrier.add_child(foam_cap)
		# Coastal Tide Stone Gauge standing beside the mouth!
		var gauge := MeshInstance3D.new()
		var gb := BoxMesh.new()
		gb.size = Vector3(0.9, 3.6, 0.9)
		gauge.mesh = gb
		gauge.position = Vector3(5.8, 1.8, -6.2)
		gauge.material_override = _mats["stone"]
		arch_root.add_child(gauge)
		tide_lbl = _make_float_label(arch_root, "HIGH TIDE — WAIT", Vector3(5.8, 4.3, -6.2), Color(0.45, 0.92, 1.0))

	_tide_barriers.append({"node": barrier, "body": bbody, "label": tide_lbl, "isle": isl, "was_open": false})

	# Brine Crabs inside the cavern
	var crabs := []
	var crab_n := 1 if _hard < 0.45 else 2
	for ci in crab_n:
		var cb := Foe.new("spider", {
			"look": ["cute_monsters/crab"],
			"tall": 0.95,
			"wide": 0.55,
			"hearts": 2.5 if _hard < 0.5 else 3.5,
			"walk": 1.6,
			"run": 3.4,
			"sight": 9.0,
			"does": "wander",
			"roam": 3.0,
			"bleeds": "splash",
		})
		cb.position = cave_w + side * (float(ci) * 2.4 - 1.2) + Vector3(0.0, 0.3, 0.0)
		add_child(cb)
		crabs.append(cb)

	# Chart / Gold Chest at the rear cavern altar
	var chest_l := cave_l - dir * 2.2
	var chest_y := _island_y(isl, chest_l.x, chest_l.z)
	var chest_node := _make_chest_node(isl.root, Vector3(chest_l.x, chest_y, chest_l.z), isl.dock_yaw, "CHART PIECE" if isl.has_piece else "GROTTO HOARD")
	isl.reward_pos = isl.pos + Vector3(chest_l.x, chest_y, chest_l.z)

	_scatter_palms_and_rocks(isl, r, 5, 6, [[mouth_w, 6.5], [cave_w, 10.5], [isl.dock_pos, 6.0]])
	# Road into cave only opens at low tide!
	_connect_walk_chain(isl, [isl.beach_pos, mouth_w, isl.reward_pos], func(): return isl.quest.get("tide_open", false))
	isl.quest = {"type": "grotto", "chest": chest_node, "mouth_pos": mouth_w, "tide_open": false, "crabs": crabs}


# ==============================================================================================
# 3. CLOCKWORK BEACON ISLE (Walkable Stone Tower + 3-Step Windlass Hands Mechanism!)
# ==============================================================================================
func _populate_clockwork_tower(isl: Dictionary, r: RandomNumberGenerator, _game: Node3D) -> void:
	isl.landmark = "Beacon Tower"
	var dir: Vector3 = isl.dock_dir
	var side := Vector3(-dir.z, 0.0, dir.x)
	var center_y := _island_y(isl, 0.0, 0.0)
	var base_w: Vector3 = isl.pos + Vector3(0.0, center_y, 0.0)

	# Measure true ground elevation at ramp foot (10.5 m toward the dock) so the ramp NEVER floats!
	var foot_off := dir * 10.5
	var foot_y := _island_y(isl, foot_off.x, foot_off.z)
	var terrace_world_y := maxf(center_y + 2.4, foot_y + 2.8)
	var deck_h := terrace_world_y - center_y  # terrace height above t_root

	var t_root := Node3D.new()
	t_root.name = "ClockworkTower"
	t_root.position = Vector3(0.0, center_y, 0.0)
	t_root.rotation.y = isl.dock_yaw
	isl.root.add_child(t_root)

	# Smooth, wide, grounded stone causeway ramp from foot_y (at z = -11.0) right up to deck_h (at z = -4.2)!
	var foot_local_y := foot_y - center_y - 0.15
	var ramp_rise := deck_h - foot_local_y
	var ramp_run := 6.8
	var ramp_len := sqrt(ramp_rise * ramp_rise + ramp_run * ramp_run) + 0.6
	var ramp_pitch := -atan2(ramp_rise, ramp_run)  # negative X rotation tilts -Z (foot) downward & +Z (bastion) upward!
	var ramp_mid := Vector3(0.0, (foot_local_y + deck_h) * 0.5 - 0.25, -7.6)

	var sb := StaticBody3D.new()
	sb.collision_layer = 1
	sb.collision_mask = 0
	# Deeply grounded main stone bastion (extends 5 m below center_y so zero gaps on slopes!)
	var pcol := CollisionShape3D.new()
	var pbox := BoxShape3D.new()
	pbox.size = Vector3(9.2, deck_h + 5.0, 9.2)
	pcol.shape = pbox
	pcol.position = Vector3(0.0, (deck_h - 5.0) * 0.5, 0.0)
	sb.add_child(pcol)
	# Wide smooth walkable ramp slab!
	var rcol := CollisionShape3D.new()
	var rbox := BoxShape3D.new()
	rbox.size = Vector3(3.8, 0.6, ramp_len)
	rcol.shape = rbox
	rcol.position = ramp_mid
	rcol.rotation.x = ramp_pitch
	sb.add_child(rcol)
	t_root.add_child(sb)

	var beam_pivot: Node3D = null
	var gate_node: Node3D = null
	var gate_body: StaticBody3D = null
	if seen:
		var base_m := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(9.2, deck_h + 5.0, 9.2)
		base_m.mesh = bm
		base_m.position.y = (deck_h - 5.0) * 0.5
		base_m.material_override = _mats["stone"]
		t_root.add_child(base_m)
		# Stone ramp + low stone parapets + decorative step risers
		var ramp_m := MeshInstance3D.new()
		var rbm := BoxMesh.new()
		rbm.size = Vector3(3.8, 0.7, ramp_len)
		ramp_m.mesh = rbm
		ramp_m.position = ramp_mid
		ramp_m.rotation.x = ramp_pitch
		ramp_m.material_override = _mats["stone"]
		t_root.add_child(ramp_m)
		for sx in [-1.8, 1.8]:
			var wall_m := MeshInstance3D.new()
			var wbm := BoxMesh.new()
			wbm.size = Vector3(0.32, 0.85, ramp_len)
			wall_m.mesh = wbm
			wall_m.position = ramp_mid + Vector3(sx, 0.52, 0.0)
			wall_m.rotation.x = ramp_pitch
			wall_m.material_override = _mats["stone"]
			t_root.add_child(wall_m)
		# Tall painted Stone Watchtower rising behind the terrace (16 m tall landmark visible across the sea!)
		var spire := Lib.make("tower/tower_4106fe83", 15.5)
		spire.position = Vector3(0.0, deck_h - 0.2, 3.6)
		t_root.add_child(spire)
		# Rotating Beacon Beam at top of the spire (lights up when mechanism is turned!)
		beam_pivot = Node3D.new()
		beam_pivot.position = Vector3(0.0, deck_h + 13.8, 3.6)
		beam_pivot.visible = false
		t_root.add_child(beam_pivot)
		var cone := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.4
		cm.bottom_radius = 3.8
		cm.height = 28.0
		cone.mesh = cm
		cone.position = Vector3(0.0, 0.0, -14.0)
		cone.rotation.x = PI * 0.5
		var bmat := StandardMaterial3D.new()
		bmat.albedo_color = Color(1.0, 0.92, 0.55, 0.30)
		bmat.emission_enabled = true
		bmat.emission = Color(1.0, 0.88, 0.45)
		bmat.emission_energy_multiplier = 2.6
		bmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		bmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		cone.material_override = bmat
		beam_pivot.add_child(cone)

	# Step 1: Oil Flask grounded squarely on terrain beside the foot of the ramp!
	var oil_off := dir * 9.8 - side * 3.8
	var oil_ground_y := _island_y(isl, oil_off.x, oil_off.z)
	var oil_w: Vector3 = isl.pos + Vector3(oil_off.x, oil_ground_y, oil_off.z)
	var oil_node := Node3D.new()
	oil_node.name = "OilFlask"
	oil_node.position = Vector3(oil_off.x, oil_ground_y, oil_off.z)
	isl.root.add_child(oil_node)
	if seen:
		var crate := Lib.make("fantasy_props_megakit/crate_wooden", 0.85)
		oil_node.add_child(crate)
		var flask := Lib.make("lantern/oil_lamp_3df2a8d0", 0.55)
		flask.position.y = 0.86
		oil_node.add_child(flask)
		_make_float_label(oil_node, "1. TAKE OIL FLASK", Vector3(0.0, 1.85, 0.0), Color(0.55, 0.95, 1.0))
	Yard.thing(oil_node, "oil flask", {"good": true, "use": true, "size": Vector3(0.8, 1.2, 0.8)})

	# Step 2: Jammed Gearbox + Brass Crank on the upper Terrace!
	var gear_l := Vector3(-2.4, deck_h, -1.2)
	var gear_node := Node3D.new()
	gear_node.name = "TowerGearbox"
	gear_node.position = gear_l
	t_root.add_child(gear_node)
	var gear_lbl: Label3D = null
	if seen:
		var ped := MeshInstance3D.new()
		var pb := BoxMesh.new()
		pb.size = Vector3(1.1, 1.0, 1.1)
		ped.mesh = pb
		ped.position.y = 0.5
		ped.material_override = _mats["stone"]
		gear_node.add_child(ped)
		var cog := Lib.make("resource_bits/parts_cog", 0.72)
		cog.position = Vector3(0.0, 1.05, 0.0)
		gear_node.add_child(cog)
		gear_lbl = _make_float_label(gear_node, "2. POUR OIL & TURN CRANK", Vector3(0.0, 2.05, 0.0), Color(1.0, 0.85, 0.38))
	Yard.thing(gear_node, "windlass gear", {"use": true, "size": Vector3(1.2, 1.6, 1.2)})

	# Iron Vault Gate shielding the Tower Chest until crank is turned!
	gate_node = Node3D.new()
	gate_node.name = "TowerVaultGate"
	gate_node.position = Vector3(2.2, deck_h, -0.4)
	t_root.add_child(gate_node)
	gate_body = StaticBody3D.new()
	gate_body.collision_layer = 1
	gate_body.collision_mask = 0
	var gc := CollisionShape3D.new()
	var gb := BoxShape3D.new()
	gb.size = Vector3(2.8, 2.4, 0.4)
	gc.shape = gb
	gc.position.y = 1.2
	gate_body.add_child(gc)
	gate_node.add_child(gate_body)
	if seen:
		var gm := MeshInstance3D.new()
		var gbm := BoxMesh.new()
		gbm.size = Vector3(2.8, 2.4, 0.25)
		gm.mesh = gbm
		gm.position.y = 1.2
		gm.material_override = _mats["gold"]
		gate_node.add_child(gm)

	var chest_node := _make_chest_node(t_root, Vector3(2.2, deck_h, 1.2), 0.0, "CHART PIECE" if isl.has_piece else "BEACON HOARD")

	# Guard skeleton on the terrace
	var guard := Foe.new("skeleton", {
		"look": ["pirate_kit/characters_skeleton"],
		"hearts": 3.0 if _hard < 0.5 else 4.5,
		"does": "stand",
		"sight": 11.0,
	})
	guard.position = t_root.global_transform * Vector3(0.0, deck_h + 0.1, -2.6)
	add_child(guard)

	var stair_foot: Vector3 = isl.pos + Vector3(foot_off.x, foot_y + 0.15, foot_off.z)
	var stair_top := t_root.global_transform * Vector3(0.0, deck_h + 0.1, -3.6)
	var gear_w := t_root.global_transform * gear_l
	var chest_w := t_root.global_transform * Vector3(2.2, deck_h + 0.1, 1.2)
	isl.reward_pos = chest_w

	# Loose supply barrel at foot of tower
	_add_loose_prop(isl.root, stair_foot + side * 3.0 + Vector3(0, 0.2, 0), "fantasy_props_megakit/barrel", 0.85, 16.0)
	_scatter_palms_and_rocks(isl, r, 5, 6, [[base_w, 12.0], [isl.dock_pos, 6.0]])

	# Clean spots & roads: dock -> beach -> stair_foot -> oil_shelf AND stair_foot -> terrace -> gear -> chest
	var s_beach := "isl_%d_beach" % isl.idx
	var s_foot := "isl_%d_foot" % isl.idx
	var s_oil := "isl_%d_oil" % isl.idx
	var s_top := "isl_%d_top" % isl.idx
	var s_gear := "isl_%d_gear" % isl.idx
	var s_chest := "isl_%d_chest" % isl.idx
	Yard.spot(s_beach, isl.beach_pos, 2.4)
	Yard.spot(s_foot, stair_foot, 2.2)
	Yard.spot(s_oil, oil_w, 2.0)
	Yard.spot(s_top, stair_top, 2.2)
	Yard.spot(s_gear, gear_w, 2.0)
	Yard.spot(s_chest, chest_w, 2.0)
	Yard.road("isl_%d_dock" % isl.idx, s_beach, "walk", Callable(), true)
	Yard.road(s_beach, s_foot, "walk", Callable(), true)
	Yard.road(s_foot, s_oil, "walk", Callable(), true)
	Yard.road(s_foot, s_top, "walk", Callable(), true)
	Yard.road(s_top, s_gear, "walk", Callable(), true)
	Yard.road(s_top, s_chest, "walk", func(): return isl.quest.get("stage", 0) >= 3, true)

	_beacon_beams.append({"pivot": beam_pivot, "isle": isl})
	isl.quest = {
		"type": "tower",
		"stage": 0,  # 0 need oil, 1 carrying oil, 2 oiled -> turn crank, 3 vault open!
		"oil_node": oil_node, "oil_pos": oil_w,
		"gear_node": gear_node, "gear_pos": gear_w, "gear_lbl": gear_lbl,
		"gate_node": gate_node, "gate_body": gate_body,
		"beam_pivot": beam_pivot,
		"chest": chest_node,
	}


# ==============================================================================================
# 4. DRIFTWOOD VILLAGE ISLE (A Village With a Wish: Catch -> Roast -> Serve!)
# ==============================================================================================
func _populate_driftwood_village(isl: Dictionary, r: RandomNumberGenerator, _game: Node3D) -> void:
	isl.landmark = "Fishing Village"
	var dir: Vector3 = isl.dock_dir
	var side := Vector3(-dir.z, 0.0, dir.x)
	var sq_l := -dir * 1.0
	var sq_y := _island_y(isl, sq_l.x, sq_l.z)
	var sq_w: Vector3 = isl.pos + Vector3(sq_l.x, sq_y, sq_l.z)

	var l1 := -dir * 7.8 + side * 5.2
	_place_solid_cottage(isl.root, Vector3(l1.x, _island_y(isl, l1.x, l1.z) - 0.3, l1.z), isl.dock_yaw + 0.3, "house/handpainted_house_2_8a5a4ae7", 5.8, Vector3(5.8, 4.8, 5.8))
	var l2 := -dir * 6.8 - side * 6.2
	_place_solid_cottage(isl.root, Vector3(l2.x, _island_y(isl, l2.x, l2.z) - 0.3, l2.z), isl.dock_yaw - 0.5, "house/handpainted_house_9ed42b3f", 5.2, Vector3(4.2, 4.6, 5.2))

	# Elder Mara standing by the village square
	var elder_l := sq_l - side * 3.4
	var elder_y := _island_y(isl, elder_l.x, elder_l.z)
	var elder_w: Vector3 = isl.pos + Vector3(elder_l.x, elder_y, elder_l.z)
	var elder := Node3D.new()
	elder.name = "ElderMara"
	elder.position = Vector3(elder_l.x, elder_y, elder_l.z)
	elder.rotation.y = isl.dock_yaw
	isl.root.add_child(elder)
	var elder_lbl: Label3D = null
	if seen:
		var m := Lib.make("people/villager_woman", 1.72)
		elder.add_child(m)
		elder_lbl = _make_float_label(elder, "ELDER MARA: BRING ROASTED FISH", Vector3(0.0, 2.35, 0.0), Color(1.0, 0.90, 0.55))
	Yard.thing(elder, "village elder", {"good": true, "use": true, "size": Vector3(0.8, 1.8, 0.8)})

	# Pier Fishing Spot right at the village jetty end! (so you can fish here OR from your ship!)
	var fish_w: Vector3 = isl.dock_pos + side * 1.1
	var fish_post := Node3D.new()
	fish_post.name = "PierFishSpot"
	fish_post.position = fish_w - isl.pos
	isl.root.add_child(fish_post)
	var fish_lbl: Label3D = null
	if seen:
		var rod := Lib.make("fishing_rod/fishing_rod_2cf6b1c0", 2.0)
		rod.position = Vector3(0.0, 0.1, 0.0)
		fish_post.add_child(rod)
		fish_lbl = _make_float_label(fish_post, "1. FISH HERE (X)", Vector3(0.0, 2.1, 0.0), Color(0.55, 0.95, 1.0))
	Yard.thing(fish_post, "fishing pier", {"use": true, "size": Vector3(1.0, 1.6, 1.0)})

	# Village Stone Cooking Hearth (multi-step kitchen timing: put raw fish -> roast 2.8s -> take before 9s -> serve!)
	var hearth_l := sq_l + side * 3.8
	var hearth_y := _island_y(isl, hearth_l.x, hearth_l.z)
	var hearth_w: Vector3 = isl.pos + Vector3(hearth_l.x, hearth_y, hearth_l.z)
	var hearth := Node3D.new()
	hearth.name = "VillageHearth"
	hearth.position = Vector3(hearth_l.x, hearth_y, hearth_l.z)
	isl.root.add_child(hearth)
	var hearth_lbl: Label3D = null
	var roast_fish_vis: Node3D = null
	if seen:
		var ring := MeshInstance3D.new()
		var tor := TorusMesh.new()
		tor.inner_radius = 0.65
		tor.outer_radius = 1.05
		ring.mesh = tor
		ring.position.y = 0.18
		ring.material_override = _mats["stone"]
		hearth.add_child(ring)
		var flame := MeshInstance3D.new()
		var fc := CylinderMesh.new()
		fc.top_radius = 0.05
		fc.bottom_radius = 0.48
		fc.height = 0.85
		flame.mesh = fc
		flame.position.y = 0.45
		var fmat := StandardMaterial3D.new()
		fmat.albedo_color = Color(1.0, 0.55, 0.12)
		fmat.emission_enabled = true
		fmat.emission = Color(1.0, 0.45, 0.08)
		fmat.emission_energy_multiplier = 2.6
		flame.material_override = fmat
		hearth.add_child(flame)
		var fl := OmniLight3D.new()
		fl.position.y = 1.1
		fl.light_color = Color(1.0, 0.65, 0.25)
		fl.light_energy = 2.2
		fl.omni_range = 10.0
		hearth.add_child(fl)
		roast_fish_vis = Lib.make("pirate_kit/prop_fish_tuna", 0.65)
		roast_fish_vis.position = Vector3(0.0, 0.85, 0.0)
		roast_fish_vis.visible = false
		hearth.add_child(roast_fish_vis)
		hearth_lbl = _make_float_label(hearth, "2. ROAST FISH HERE", Vector3(0.0, 1.95, 0.0), Color(1.0, 0.72, 0.30))
	Yard.thing(hearth, "cooking hearth", {"use": true, "size": Vector3(1.6, 1.1, 1.6)})

	_add_loose_prop(isl.root, sq_w + Vector3(0.0, 0.2, 0.0), "fantasy_props_megakit/crate_wooden", 0.78, 15.0)
	_scatter_palms_and_rocks(isl, r, 7, 5, [[sq_w, 9.5], [isl.dock_pos, 6.0]])
	isl.reward_pos = elder_w

	var s_beach := "isl_%d_beach" % isl.idx
	var s_sq := "isl_%d_sq" % isl.idx
	var s_hearth := "isl_%d_hearth" % isl.idx
	var s_elder := "isl_%d_elder" % isl.idx
	Yard.spot(s_beach, isl.beach_pos, 2.4)
	Yard.spot(s_sq, sq_w, 2.4)
	Yard.spot(s_hearth, hearth_w, 2.2)
	Yard.spot(s_elder, elder_w, 2.2)
	Yard.road("isl_%d_dock" % isl.idx, s_beach, "walk", Callable(), true)
	Yard.road(s_beach, s_sq, "walk", Callable(), true)
	Yard.road(s_sq, s_hearth, "walk", Callable(), true)
	Yard.road(s_sq, s_elder, "walk", Callable(), true)
	Yard.road(s_hearth, s_elder, "walk", Callable(), true)

	isl.quest = {
		"type": "village",
		"elder": elder, "elder_pos": elder_w, "elder_lbl": elder_lbl,
		"fish_pos": fish_w, "fish_lbl": fish_lbl, "fishing_state": "idle", "fishing_t": 0.0,
		"hearth_pos": hearth_w, "hearth_lbl": hearth_lbl, "roast_vis": roast_fish_vis,
		"cook_state": "empty",  # empty | cooking | ready
		"cook_t": 0.0,
		"has_raw_fish": false,
		"has_roast_fish": false,
	}


# ==============================================================================================
# 5. BRAMBLEFANG JUNGLE ISLE (Jungle With a Guardian Beast As Big As a Barn!)
# ==============================================================================================
func _populate_bramblefang_jungle(isl: Dictionary, r: RandomNumberGenerator, _game: Node3D) -> void:
	isl.landmark = "Jungle Peak"
	var dir: Vector3 = isl.dock_dir
	var cy := _island_y(isl, 0.0, 0.0)
	var arena_w: Vector3 = isl.pos + Vector3(0.0, cy, 0.0)

	# 4 ancient mossy ruin pillars around the jungle crater (so Mossback's bull-charge can smash into them!)
	for k in 4:
		var a := TAU * float(k) / 4.0 + 0.45
		var pl := Vector3(cos(a) * 7.8, _island_y(isl, cos(a) * 7.8, sin(a) * 7.8), sin(a) * 7.8)
		var pb := StaticBody3D.new()
		pb.collision_layer = 1
		pb.collision_mask = 0
		pb.position = pl
		var pc := CollisionShape3D.new()
		var cyl := CylinderShape3D.new()
		cyl.radius = 0.85
		cyl.height = 4.5
		pc.shape = cyl
		pc.position.y = 2.25
		pb.add_child(pc)
		if seen:
			var pm := MeshInstance3D.new()
			var pcm := CylinderMesh.new()
			pcm.top_radius = 0.78
			pcm.bottom_radius = 0.92
			pcm.height = 4.6
			pm.mesh = pcm
			pm.position.y = 2.3
			pm.material_override = _mats["stone"]
			pb.add_child(pm)
		isl.root.add_child(pb)

	# Guardian Beast as big as a barn: MOSSBACK THE COLOSSUS (4.2 m tall!)
	var beast := Boss.new("bull", {
		"look": ["golem/golem_t_pose_55583851"],
		"title": "Mossback the Colossus",
		"tall": 4.2,
		"wide": 1.3,
		"hearts": 8.0 if _hard < 0.4 else (11.0 if _hard < 0.75 else 14.0),
		"arena": 15.0,
		"armour": 0.55,
		"run": 4.6,
		"heals": false,
	})
	beast.position = arena_w + Vector3(0.0, 0.25, 0.0)
	add_child(beast)

	var chest_l := -dir * 8.2
	var chest_y := _island_y(isl, chest_l.x, chest_l.z)
	var chest_node := _make_chest_node(isl.root, Vector3(chest_l.x, chest_y, chest_l.z), isl.dock_yaw, "CHART PIECE" if isl.has_piece else "JUNGLE SHRINE")
	isl.reward_pos = isl.pos + Vector3(chest_l.x, chest_y, chest_l.z)

	_scatter_palms_and_rocks(isl, r, 15, 7, [[arena_w, 10.0], [isl.reward_pos, 4.0], [isl.dock_pos, 6.0]])
	_connect_walk_chain(isl, [isl.beach_pos, arena_w, isl.reward_pos])
	isl.quest = {"type": "jungle", "beast": beast, "beast_dead": false, "chest": chest_node}
	beast.died.connect(func(_b):
		isl.quest.beast_dead = true
	)


# ==============================================================================================
# 6. CUTTHROAT COVE (Smugglers' Den To Steal From: Catwalks, Crates, Patrolling Smugglers!)
# ==============================================================================================
func _populate_cutthroat_cove(isl: Dictionary, r: RandomNumberGenerator, _game: Node3D) -> void:
	isl.landmark = "Smugglers' Den"
	var dir: Vector3 = isl.dock_dir
	var side := Vector3(-dir.z, 0.0, dir.x)
	var mid_l := Vector3(0.0, _island_y(isl, 0.0, 0.0), 0.0)
	var mid_w: Vector3 = isl.pos + mid_l
	var den_l := -dir * 7.8
	var den_y := _island_y(isl, den_l.x, den_l.z)
	var den_w: Vector3 = isl.pos + Vector3(den_l.x, den_y, den_l.z)

	# Timber Smugglers' Gazebo + Elevated Side Catwalk shortcut!
	var den := Node3D.new()
	den.name = "SmugglersDen"
	den.position = Vector3(den_l.x, den_y, den_l.z)
	den.rotation.y = isl.dock_yaw
	isl.root.add_child(den)
	if seen:
		var roof := MeshInstance3D.new()
		var rb := BoxMesh.new()
		rb.size = Vector3(6.4, 0.35, 5.2)
		roof.mesh = rb
		roof.position = Vector3(0.0, 3.3, 0.0)
		roof.material_override = _mats["dock"]
		den.add_child(roof)
		for sx in [-2.8, 2.8]:
			for sz in [-2.2, 2.2]:
				var post := MeshInstance3D.new()
				var pc := CylinderMesh.new()
				pc.top_radius = 0.14
				pc.bottom_radius = 0.16
				pc.height = 3.4
				post.mesh = pc
				post.position = Vector3(sx, 1.7, sz)
				post.material_override = _mats["post"]
				den.add_child(post)
		var lgt := OmniLight3D.new()
		lgt.position = Vector3(0.0, 2.8, 0.0)
		lgt.light_color = Color(1.0, 0.68, 0.25)
		lgt.light_energy = 2.6
		lgt.omni_range = 12.0
		den.add_child(lgt)

	# Contraband stash chest (steal from the den!)
	var chest_node := _make_chest_node(isl.root, Vector3(den_l.x, den_y, den_l.z), isl.dock_yaw, "STEAL CHART" if isl.has_piece else "CONTRABAND")
	isl.reward_pos = den_w

	# Loose RigidBody3D crates & barrels scattered across the den for cover / pushing!
	for ci in 4:
		var cl := side * (float(ci) * 1.9 - 2.8) + dir * (1.8 if ci % 2 == 0 else -2.6)
		var cy := _island_y(isl, cl.x, cl.z)
		_add_loose_prop(isl.root, isl.pos + Vector3(cl.x, cy + 0.18, cl.z), "fantasy_props_megakit/crate_wooden" if ci % 2 == 0 else "fantasy_props_megakit/barrel", 0.88, 18.0)

	# Patrolling Shark-Kin & Skeleton Smugglers!
	var foes := []
	var fn := 2 if _hard < 0.6 else 3
	for fi in fn:
		var p1 := mid_w + side * (4.5 if fi % 2 == 0 else -4.5)
		var p2 := mid_w + side * (-4.5 if fi % 2 == 0 else 4.5) - dir * 3.0
		var sm := Foe.new("skeleton", {
			"look": ["pirate_kit/characters_mako" if fi == 0 else "pirate_kit/characters_skeleton"],
			"tall": 1.9 if fi == 0 else 1.75,
			"hearts": 3.5 if _hard < 0.5 else 5.0,
			"does": "patrol",
			"path": [p1, p2],
			"sight": 12.0,
			"cone": 110.0,
		})
		sm.position = p1 + Vector3(0.0, 0.25, 0.0)
		add_child(sm)
		foes.append(sm)

	_scatter_palms_and_rocks(isl, r, 6, 7, [[mid_w, 8.0], [den_w, 6.0], [isl.dock_pos, 6.0]])
	_connect_walk_chain(isl, [isl.beach_pos, mid_w + side * 4.5, den_w])
	isl.quest = {"type": "smugglers", "chest": chest_node, "foes": foes}


# ==============================================================================================
# 7. SUNKEN GALLEON SHOAL (Shipwreck To Dive Into Before The Air Is Gone!)
# ==============================================================================================
func _build_wreck_shoal(isl: Dictionary, r: RandomNumberGenerator, _game: Node3D) -> void:
	isl.landmark = "Shipwreck"
	var dir: Vector3 = isl.dock_dir
	var side := Vector3(-dir.z, 0.0, dir.x)
	isl.hull_radius = 12.5

	# Small sandy reef islet + mooring buoy beside the half-submerged tilted galleon!
	var cay := StaticBody3D.new()
	cay.collision_layer = 1
	cay.collision_mask = 0
	var ccol := CollisionShape3D.new()
	var ccyl := CylinderShape3D.new()
	ccyl.radius = 6.2
	ccyl.height = 5.0
	ccol.shape = ccyl
	ccol.position = Vector3(dir.x * 7.5, -1.2, dir.z * 7.5)
	cay.add_child(ccol)
	isl.root.add_child(cay)

	if seen:
		var cm := MeshInstance3D.new()
		var ccm := CylinderMesh.new()
		ccm.top_radius = 5.4
		ccm.bottom_radius = 7.4
		ccm.height = 4.6
		ccm.radial_segments = 16
		cm.mesh = ccm
		cm.position = Vector3(dir.x * 7.5, -1.1, dir.z * 7.5)
		cm.material_override = _mats["terrain"]
		isl.root.add_child(cm)
		var palm := Lib.make("ultimate_stylized_nature/palmtree_2", 7.2)
		palm.position = Vector3(dir.x * 8.2, 1.0, dir.z * 8.2)
		isl.root.add_child(palm)
		# Dramatic tilted half-sunken tall ship right in the clear turquoise coral lagoon!
		var wreck := Lib.make("ship/ship_b62e67c3", 14.5)
		wreck.position = Vector3(-dir.x * 2.5, -4.6, -dir.z * 2.5)
		wreck.rotation = Vector3(0.32, isl.dock_yaw + 0.85, 0.28)
		isl.root.add_child(wreck)

	# Flat seabed shelf at y = -4.3 m around the wreck so diving stays comfortable and fair!
	var shelf := StaticBody3D.new()
	shelf.collision_layer = 1
	shelf.collision_mask = 0
	var scol := CollisionShape3D.new()
	var sbox := BoxShape3D.new()
	sbox.size = Vector3(24.0, 1.0, 24.0)
	scol.shape = sbox
	scol.position = Vector3(0.0, -4.8, 0.0)
	shelf.add_child(scol)
	isl.root.add_child(shelf)
	if seen:
		var sm := MeshInstance3D.new()
		var sb := CylinderMesh.new()
		sb.top_radius = 13.5
		sb.bottom_radius = 15.0
		sb.height = 0.6
		sb.radial_segments = 20
		sm.mesh = sb
		sm.position = Vector3(0.0, -4.55, 0.0)
		var smat := StandardMaterial3D.new()
		smat.albedo_color = Color(0.76, 0.72, 0.54)
		smat.roughness = 0.9
		sm.material_override = smat
		isl.root.add_child(sm)

	# Underwater Drowned Strongbox at y = -4.2 m!
	var dive_l := -dir * 4.5 + side * 2.2
	var dive_w: Vector3 = isl.pos + Vector3(dive_l.x, -4.2, dive_l.z)
	var chest_node := _make_chest_node(isl.root, Vector3(dive_l.x, -4.2, dive_l.z), isl.dock_yaw, "DIVE: CHART" if isl.has_piece else "DIVE: TREASURE")
	if seen:
		_make_beacon_pillar(isl.root, Vector3(dive_l.x, -4.2, dive_l.z), Color(0.25, 0.92, 1.0))
	isl.reward_pos = dive_w

	# 2 Glowing Underwater Air-Bubble Vents (refill diver's breath!)
	for vi in 2:
		var vl := side * (float(vi) * 7.0 - 3.5) - dir * 1.2
		var vw: Vector3 = isl.pos + Vector3(vl.x, -4.1, vl.z)
		if seen:
			var vent := MeshInstance3D.new()
			var vc := CylinderMesh.new()
			vc.top_radius = 0.75
			vc.bottom_radius = 0.45
			vc.height = 3.8
			vent.mesh = vc
			vent.position = Vector3(vl.x, -2.3, vl.z)
			var vmat := StandardMaterial3D.new()
			vmat.albedo_color = Color(0.65, 0.96, 1.0, 0.36)
			vmat.emission_enabled = true
			vmat.emission = Color(0.45, 0.90, 1.0)
			vmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			vent.material_override = vmat
			isl.root.add_child(vent)
		_bubble_vents.append(vw)

	# Patrolling Reef Shark swimming circles around the sunken hull!
	var shark := Node3D.new()
	shark.name = "ReefShark"
	var sh_pos: Vector3 = isl.pos + Vector3(0.0, -2.1, 0.0)
	shark.position = sh_pos
	add_child(shark)
	if seen:
		var smod := Lib.make("pirate_kit/characters_shark", 1.55)
		shark.add_child(smod)
		Lib.play(smod, "swim")
	Yard.thing(shark, "reef shark", {"hurts": true, "size": Vector3(1.5, 1.3, 3.6)})
	_sharks.append({"node": shark, "center": isl.pos, "radius": 8.5, "angle": r.randf_range(0.0, TAU), "speed": lerpf(0.65, 1.15, _hard), "cd": 0.0})

	isl.dock_pos = isl.pos + dir * 9.5 + Vector3(0.0, 1.35, 0.0)
	isl.moor_pos = isl.pos + dir * 21.0
	isl["beach_pos"] = isl.dock_pos
	Yard.spot(isl.dock_spot, isl.dock_pos, 2.5)
	Yard.spot(isl.moor_spot, Vector3(isl.moor_pos.x, 2.95, isl.moor_pos.z), 12.0)
	var s_dive_top := "isl_%d_divetop" % isl.idx
	var s_dive_bot := "isl_%d_divebot" % isl.idx
	Yard.spot(s_dive_top, isl.pos + Vector3(dive_l.x, -0.4, dive_l.z), 3.0)
	Yard.spot(s_dive_bot, dive_w + Vector3(0.0, 0.5, 0.0), 2.5)
	Yard.road("isl_%d_dock" % isl.idx, s_dive_top, "swim", Callable(), true)
	Yard.road(s_dive_top, s_dive_bot, "swim", Callable(), true)
	isl.quest = {"type": "wreck", "chest": chest_node, "dive_pos": dive_w}


# ==============================================================================================
# 8. SOVEREIGN'S ATOLL (The Charted Final Destination: Guardian + Red X Dig Mound + Heavy Chest!)
# ==============================================================================================
func _populate_sovereign_atoll(isl: Dictionary, r: RandomNumberGenerator, _game: Node3D) -> void:
	isl.landmark = "Crown Atoll"
	var dir: Vector3 = isl.dock_dir
	var side := Vector3(-dir.z, 0.0, dir.x)
	var mid_y := _island_y(isl, 0.0, 0.0)
	var mid_w: Vector3 = isl.pos + Vector3(0.0, mid_y, 0.0)
	var dig_l := -dir * 6.0
	var dig_y := _island_y(isl, dig_l.x, dig_l.z)
	var dig_w: Vector3 = isl.pos + Vector3(dig_l.x, dig_y, dig_l.z)

	# Unmistakable Crown Spikes + Tall Stone Archway marking Sovereign's Atoll on the horizon!
	if seen:
		for k in 6:
			var a := TAU * float(k) / 6.0
			var sl := Vector3(cos(a) * 13.5, _island_y(isl, cos(a) * 13.5, sin(a) * 13.5), sin(a) * 13.5)
			if Vector2(sl.x, sl.z).normalized().dot(Vector2(dir.x, dir.z)) > 0.65:
				continue
			var spire := MeshInstance3D.new()
			var sc := CylinderMesh.new()
			sc.top_radius = 0.35
			sc.bottom_radius = 2.2
			sc.height = 10.5 + float(k % 2) * 3.5
			sc.radial_segments = 7
			spire.mesh = sc
			spire.position = sl + Vector3(0.0, sc.height * 0.45, 0.0)
			spire.material_override = _mats["cliff"]
			isl.root.add_child(spire)
		# Golden Crown Arch framing the Red X cove!
		var arch := Node3D.new()
		arch.position = Vector3(0.0, mid_y, 0.0)
		arch.rotation.y = isl.dock_yaw
		isl.root.add_child(arch)
		for sx in [-3.4, 3.4]:
			var p := MeshInstance3D.new()
			var pb := BoxMesh.new()
			pb.size = Vector3(1.5, 6.2, 1.5)
			p.mesh = pb
			p.position = Vector3(sx, 3.1, 0.0)
			p.material_override = _mats["stone"]
			arch.add_child(p)
		var lintel := MeshInstance3D.new()
		var lb := BoxMesh.new()
		lb.size = Vector3(8.8, 1.4, 1.8)
		lintel.mesh = lb
		lintel.position = Vector3(0.0, 6.5, 0.0)
		lintel.material_override = _mats["gold"]
		arch.add_child(lintel)

	# Red X Sand Mound + Spade (press X 3 times once the 4-piece chart is assembled to dig up the chest!)
	var dig_node := Node3D.new()
	dig_node.name = "RedXDigSpot"
	dig_node.position = Vector3(dig_l.x, dig_y, dig_l.z)
	isl.root.add_child(dig_node)
	var dig_lbl: Label3D = null
	var beacon: MeshInstance3D = null
	if seen:
		var mound := MeshInstance3D.new()
		var mc := CylinderMesh.new()
		mc.top_radius = 1.25
		mc.bottom_radius = 1.85
		mc.height = 0.45
		mound.mesh = mc
		mound.position.y = 0.2
		mound.material_override = _mats["terrain"]
		dig_node.add_child(mound)
		var redx := Lib.make("pirate_kit/ui_red_x", 0.3)
		redx.position = Vector3(0.0, 0.46, 0.0)
		redx.scale = Vector3(1.8, 1.0, 1.8)
		dig_node.add_child(redx)
		var spade := Lib.make("shovel/hand_painted_shovel_04e4270e", 1.35)
		spade.position = Vector3(1.05, 0.2, 0.3)
		spade.rotation = Vector3(0.25, 0.3, -0.18)
		dig_node.add_child(spade)
		dig_lbl = _make_float_label(dig_node, "ASSEMBLE 4 CHART PIECES", Vector3(0.0, 2.2, 0.0), Color(1.0, 0.85, 0.30))
		beacon = _make_beacon_pillar(dig_node, Vector3.ZERO, Color(1.0, 0.82, 0.20))
		if beacon:
			beacon.visible = false
	Yard.thing(dig_node, "red x dig site", {"good": true, "use": true, "size": Vector3(2.2, 1.4, 2.2)})

	# Coastal Sentinel guarding the Atoll's beach!
	var sentinel := Foe.new("knight", {
		"look": ["pirate_kit/characters_mako"],
		"tall": 2.2,
		"hearts": 5.0 if _hard < 0.5 else 7.5,
		"does": "patrol",
		"path": [mid_w + side * 3.5, mid_w - side * 3.5],
		"sight": 14.0,
	})
	sentinel.position = mid_w + Vector3(0.0, 0.25, 0.0)
	add_child(sentinel)

	# Heavy carryable Sovereign's Coffer (RigidBody3D, hidden until dug up!)
	var coffer := RigidBody3D.new()
	coffer.name = "SovereignCoffer"
	coffer.mass = 24.0
	coffer.freeze = true
	coffer.visible = false
	coffer.collision_layer = 8
	coffer.collision_mask = 1 | 2 | 8
	# Carried cleanly via game.gd (not kit/hero_hands.gd) so X pickup never double-toggles!
	var cc := CollisionShape3D.new()
	var cb := BoxShape3D.new()
	cb.size = Vector3(0.95, 0.65, 0.72)
	cc.shape = cb
	cc.position.y = 0.325
	coffer.add_child(cc)
	if seen:
		var cm := Lib.make("treasure_chest/chest_586ca136", 0.78)
		coffer.add_child(cm)
		_make_float_label(coffer, "SOVEREIGN'S COFFER — CARRY ABOARD!", Vector3(0.0, 1.35, 0.0), Color(1.0, 0.92, 0.35))
	add_child(coffer)
	coffer.global_position = dig_w + Vector3(0.0, -4.0, 0.0)
	_loose_bodies.append(coffer)

	_scatter_palms_and_rocks(isl, r, 7, 5, [[mid_w, 8.0], [dig_w, 5.5], [isl.dock_pos, 6.0]])
	_connect_walk_chain(isl, [isl.beach_pos, mid_w, dig_w])
	isl.reward_pos = dig_w
	isl.quest = {
		"type": "atoll",
		"dig_node": dig_node,
		"dig_pos": dig_w,
		"dig_lbl": dig_lbl,
		"beacon": beacon,
		"digs": 0,
		"dug_up": false,
		"coffer": coffer,
		"sentinel": sentinel,
	}


# ==============================================================================================
# SEA NAVIGATION GRAPH (Open-water rings & island mooring links for teacher.gd!)
# ==============================================================================================
func _build_sea_graph(game_ref: Node3D) -> void:
	var is_sailing := func(): return game_ref.is_at_helm()
	# Build two concentric rings of navigable sea spots + center point (rejecting points inside any island!)
	var pts := [Vector3.ZERO]
	for ring_r in [42.0, 82.0, 122.0]:
		var n := 8 if ring_r < 60.0 else 12
		for i in n:
			var a := TAU * float(i) / float(n)
			var p := Vector3(cos(a) * ring_r, 0.0, sin(a) * ring_r)
			var ok := true
			for isl in islands:
				if Vector2(p.x - isl.pos.x, p.z - isl.pos.z).length() < isl.hull_radius + 7.5:
					ok = false
					break
			if ok:
				pts.append(p)

	for i in pts.size():
		var sn := "sea_%d" % i
		Yard.spot(sn, pts[i] + Vector3(0.0, 2.95, 0.0), 14.0)
		sea_spots.append({"name": sn, "pos": pts[i]})

	# Connect nearby sea spots whose segment clears all islands!
	for i in sea_spots.size():
		for j in range(i + 1, sea_spots.size()):
			var a: Vector3 = sea_spots[i].pos
			var b: Vector3 = sea_spots[j].pos
			var dist := a.distance_to(b)
			if dist < 56.0 and _sea_line_clear(a, b):
				Yard.road(sea_spots[i].name, sea_spots[j].name, "ride", is_sailing, true)

	# Connect every island's moor_spot to its 3 nearest clear sea spots!
	for isl in islands:
		var mp: Vector3 = isl.moor_pos
		var cands := []
		for ss in sea_spots:
			var d := mp.distance_to(ss.pos)
			if d < 72.0 and _sea_line_clear(mp, ss.pos, isl.idx):
				cands.append([d, ss.name])
		cands.sort_custom(func(x, y): return x[0] < y[0])
		for k in mini(3, cands.size()):
			Yard.road(isl.moor_spot, cands[k][1], "ride", is_sailing, true)


func _sea_line_clear(a: Vector3, b: Vector3, ignore_idx := -1) -> bool:
	var ab := Vector2(b.x - a.x, b.z - a.z)
	var ll := ab.length_squared()
	if ll < 0.01:
		return true
	for isl in islands:
		if isl.idx == ignore_idx:
			continue
		var ap := Vector2(isl.pos.x - a.x, isl.pos.z - a.z)
		var t := clampf(ap.dot(ab) / ll, 0.0, 1.0)
		var closest := Vector2(a.x, a.z) + ab * t
		if closest.distance_to(Vector2(isl.pos.x, isl.pos.z)) < isl.hull_radius + 5.0:
			return false
	return true


# ==============================================================================================
# PER-TICK UPDATES (Tide Gates, Rotating Beacons, Village Cooking, Underwater Bubbles & Sharks)
# ==============================================================================================
func step_islands(d: float, ocean: Node3D, hero: CharacterBody3D) -> Dictionary:
	var notes := []
	# 1. Update Tidal Grotto barriers smoothly with ocean.is_low_tide
	for tb in _tide_barriers:
		var open: bool = ocean.is_low_tide
		tb.isle.quest.tide_open = open
		var target_y := -5.4 if open else 0.0
		tb.node.position.y = move_toward(tb.node.position.y, target_y, d * 4.5)
		tb.body.collision_layer = 0 if open else 1
		if open and not tb.was_open:
			if is_instance_valid(hero) and hero.global_position.distance_to(tb.isle.pos) < 34.0:
				Yard.did("raise water")
		tb.was_open = open
		if seen and tb.label:
			tb.label.text = "LOW TIDE — CAVE OPEN!" if open else "HIGH TIDE — WAIT FOR EBB"
			tb.label.modulate = Color(0.45, 1.0, 0.65) if open else Color(0.45, 0.85, 1.0)

	# 2. Spin activated Beacon Tower lighthouse beams
	if seen:
		for bb in _beacon_beams:
			if bb.pivot and bb.pivot.visible:
				bb.pivot.rotation.y += d * 0.9

	# 3. Village Pier Fishing & Cooking Hearth timers
	for isl in islands:
		if isl.kind != "village" or isl.completed:
			continue
		var q: Dictionary = isl.quest
		if q.fishing_state != "idle":
			if not is_instance_valid(hero) or hero.global_position.distance_to(q.fish_pos) > 4.2:
				q.fishing_state = "idle"
				if q.fish_lbl: q.fish_lbl.text = "1. FISH HERE (X)"
			else:
				q.fishing_t -= d
				if q.fishing_state == "cast" and q.fishing_t <= 0.0:
					q.fishing_state = "bite"
					q.fishing_t = 2.8
					if q.fish_lbl:
						q.fish_lbl.text = "BITE! PRESS X NOW!"
						q.fish_lbl.modulate = Color(1.0, 0.92, 0.25)
					if seen:
						Marks.burst(self, q.fish_pos + Vector3(0.0, -0.8, 0.0), "splash", 1.1)
				elif q.fishing_state == "bite" and q.fishing_t <= 0.0:
					q.fishing_state = "cast"
					q.fishing_t = 2.2
					if q.fish_lbl: q.fish_lbl.text = "WAITING FOR BITE..."
		if q.cook_state == "cooking":
			q.cook_t += d
			if q.cook_t >= 2.6:
				q.cook_state = "ready"
				if q.hearth_lbl:
					q.hearth_lbl.text = "ROASTED! PRESS X TO TAKE!"
					q.hearth_lbl.modulate = Color(0.45, 1.0, 0.55)
				if seen:
					Marks.burst(self, q.hearth_pos + Vector3(0.0, 0.9, 0.0), "stars", 1.0)
		elif q.cook_state == "ready":
			q.cook_t += d
			if q.cook_t >= 14.0:  # burned if forgotten too long!
				q.cook_state = "empty"
				if q.roast_vis: q.roast_vis.visible = false
				if q.hearth_lbl:
					q.hearth_lbl.text = "BURNED! CATCH ANOTHER FISH"
					q.hearth_lbl.modulate = Color(1.0, 0.45, 0.30)
				notes.append("The fish charred on the hearth! Catch another.")

	# 4. Underwater Air-Bubble Vents refill hero breath!
	if is_instance_valid(hero) and hero.mode == "swim":
		for vw in _bubble_vents:
			if hero.global_position.distance_to(vw) < 2.6:
				hero.breath = minf(1.0, hero.breath + d * 1.4)

	# 5. Patrolling Reef Sharks at Sunken Galleon Shoal
	for sh in _sharks:
		sh.angle = wrapf(sh.angle + sh.speed * d, -PI, PI)
		sh.cd = maxf(0.0, sh.cd - d)
		var sp: Vector3 = sh.center + Vector3(cos(sh.angle) * sh.radius, -2.0, sin(sh.angle) * sh.radius)
		var tangent := Vector3(-sin(sh.angle), 0.0, cos(sh.angle))
		sh.node.position = sp
		sh.node.rotation.y = atan2(-tangent.x, -tangent.z)
		if is_instance_valid(hero) and hero.mode == "swim" and sh.cd <= 0.0:
			if hero.global_position.distance_to(sp) < 2.4:
				sh.cd = 2.0
				hero.take_hit(lerpf(0.14, 0.24, _hard), sp, "bitten by a reef shark", 5.5)

	return {"notes": notes}
