extends RefCounted

const Place := preload("res://play/ashen_keep/builder.gd")
const Land := preload("res://kit/place_land.gd")
const Look := preload("res://kit/look.gd")
const Props := preload("res://play/ashen_keep/props.gd")

const Y_CELL := -4.2
const Y_GROUND := 0.0
const Y_WALL := 4.2
const Y_HALL := 0.6
const Y_DAIS := 1.2

const THEMES := [
	{
		"name": "Dying Sun",
		"light": "sunset",
		"weather": "ash",
		"style": "real",
		"land": "volcano",
		"wall": "castle_wall/castle_brick_01_diff",
		"trim": "stone_wall/rough_block_wall_diff",
		"floor": "cobblestones/medieval_blocks_05_diff",
		"tile": "stone_tiles/large_grey_tiles_diff",
		"cellar": "stone_wall/volcanic_rock_tiles_diff",
		"wood": "wood/oak_veneer_05_diff",
		"banner": "red",
	},
	{
		"name": "Cinder Twilight",
		"light": "ember",
		"weather": "ash",
		"style": "dark",
		"land": "volcano",
		"wall": "stone_wall/volcanic_rock_tiles_diff",
		"trim": "stone_wall/broken_wall_diff",
		"floor": "cobblestones/volcanic_herringbone_01_diff",
		"tile": "stone_tiles/granite_tile_04_diff",
		"cellar": "stone_wall/rock_wall_13_diff",
		"wood": "wood/oak_veneer_05_diff",
		"banner": "yellow",
	},
	{
		"name": "Ashen Dusk",
		"light": "dusk",
		"weather": "embers",
		"style": "real",
		"land": "autumn",
		"wall": "castle_wall/castle_wall_varriation_diff",
		"trim": "stone_wall/mossy_stone_wall_diff",
		"floor": "cobblestones/mossy_cobblestone_diff",
		"tile": "stone_tiles/granite_tile_diff",
		"cellar": "stone_wall/stone_brick_wall_001_diff",
		"wood": "wood/oak_veneer_05_diff",
		"banner": "blue",
	},
	{
		"name": "Pale Dawn",
		"light": "dawn",
		"weather": "ash",
		"style": "real",
		"land": "autumn",
		"wall": "castle_wall/medieval_blocks_03_diff",
		"trim": "stone_wall/rustic_stone_wall_02_diff",
		"floor": "cobblestones/cobblestone_floor_08_diff",
		"tile": "stone_tiles/stone_tiles_02_diff",
		"cellar": "stone_wall/rock_wall_11_diff",
		"wood": "wood/oak_veneer_05_diff",
		"banner": "brown",
	},
]


static func build_keep(parent: Node3D, r: RandomNumberGenerator, key_check: Callable) -> Dictionary:
	var seen := DisplayServer.get_name() != "headless"
	var theme: Dictionary = THEMES[r.randi() % THEMES.size()]
	var m: float = 1.0 if r.randi() % 2 == 0 else -1.0  # +m = Rampart side, -m = Cellar side
	var gate_shut: bool = (r.randi() % 2 == 0)
	var key_variant: int = r.randi() % 3  # 0=Deep Crypt, 1=High Armory, 2=Flank Chapel

	var cw := snappedf(r.randf_range(9.5, 11.5), 0.5)
	var cd := snappedf(r.randf_range(16.5, 20.5), 0.5)
	var cloister_d := snappedf(r.randf_range(12.0, 14.5), 0.5)
	var hall_w := snappedf(r.randf_range(9.5, 11.5), 0.5)
	var hall_d := snappedf(r.randf_range(22.0, 26.0), 0.5)
	var bend := snappedf(r.randf_range(-4.0, 4.0), 0.5)

	var z_spawn := 27.5
	var z_fire1 := 23.0
	var z_outer := 9.0
	var z_cy_s := z_outer - 0.8
	var z_cy_n := z_cy_s - cd
	var z_cl_n := z_cy_n - cloister_d
	var z_hall_n := z_cl_n - hall_d
	var cy_mid_z := (z_cy_s + z_cy_n) * 0.5
	var cl_mid_z := (z_cy_n + z_cl_n) * 0.5
	var cx := -m * (cw + 4.2)  # cellar corridor centerline X
	var rx := m * (cw + 1.8)   # rampart walkway centerline X

	var look_node := Look.dress(parent, r, {
		"where": "outdoors",
		"light": theme.light,
		"weather": theme.weather,
		"style": theme.style,
		"size": 105.0,
		"fog": 0.9,
	})

	var p := Place.new()
	p.name = "KeepPlace"
	parent.add_child(p)
	p.start(r, {"style": "real"})

	# Materials
	var mat_wall: Material = p.surface(theme.wall, 3.0)
	var mat_trim: Material = p.surface(theme.trim, 2.4)
	var mat_floor: Material = p.surface(theme.floor, 2.6)
	var mat_tile: Material = p.surface(theme.tile, 2.8)
	var mat_cellar: Material = p.surface(theme.cellar, 2.5)
	var mat_wood: Material = p.surface(theme.wood, 2.0)
	var mat_iron: Material = p.surface("rusty_metal/rusty_metal_diff", 1.8)
	var mat_carpet := _carpet_mat(theme.banner)

	# --- 1. Surrounding Ashen Landscape (Land) ---
	var land := Land.new(p, {"wide": 144.0, "deep": 144.0, "step": 3.0, "kind": "hills", "high": 6.5, "scale": 44.0})
	# Raise dramatic distant cliffs behind the Great Hall and flank hills
	for j in land.nz:
		var wz := j * land.step - land.deep * 0.5
		for i in land.nx:
			var wx := i * land.step - land.wide * 0.5
			var id := j * land.nx + i
			var h := land.ys[id]
			var north_rise := smoothstep(z_hall_n + 4.0, z_hall_n - 24.0, wz) * 16.0
			var side_rise := smoothstep(cw + 20.0, cw + 46.0, absf(wx)) * 9.0
			var south_drop := smoothstep(32.0, 52.0, wz) * -5.5
			land.ys[id] = h * 0.55 + north_rise + side_rise + south_drop
	# Level the outer approach ridge & camp fire plateau smoothly to Y = 0
	land.level(bend, z_spawn, 7.0, 0.0, 6.0)
	land.level(bend, z_fire1, 8.0, 0.0, 6.0)
	land.level(bend * 0.5, 16.5, 11.0, 0.0, 6.0)
	land.level(0.0, 12.0, cw + 4.0, 0.0, 5.0)
	# Level keep footprint & depress under cellar/crypt so terrain NEVER clips subterranean passages!
	_flatten_rect(land, -cw - 2.0, cw + 2.0, z_cl_n - 2.0, z_outer + 2.0, -0.35, 3.5)
	_flatten_rect(land, -hall_w - 3.0, hall_w + 3.0, z_hall_n - 3.0, z_cl_n + 2.0, -0.35, 4.5)
	# Depress cellar & crypt pit safely to Y = -5.6 (strictly north of Z = 13.5 so cell_top landing at Z = 18.3 stays level Y = 0!)
	var cell_x0 := minf(cx - 8.5, cx + 2.8)
	var cell_x1 := maxf(cx - 8.5, cx + 2.8)
	_flatten_rect(land, cell_x0, cell_x1, z_cl_n - 10.0, 13.5, -5.6, 2.5)
	if key_variant == 0:
		var rx0 := minf(-m * (cw + 19.5), -m * (cw + 0.5))
		var rx1 := maxf(-m * (cw + 19.5), -m * (cw + 0.5))
		_flatten_rect(land, rx0, rx1, z_cl_n - 15.5, z_cy_n + 8.5, -5.6, 3.0)
	if key_variant == 2:
		var ch_x0 := minf(m * cw, m * (cw + 16.5))
		var ch_x1 := maxf(m * cw, m * (cw + 16.5))
		_flatten_rect(land, ch_x0, ch_x1, z_cl_n - 3.0, z_cy_n + 5.0, -0.35, 4.0)
	land.level(rx + m * 0.4, 17.5, 5.5, 0.0, 4.5)
	for wx in range(int(-cw - 18), int(cw + 19), 3):
		for wz in range(int(z_hall_n - 8), int(z_spawn + 10), 3):
			land.claim(float(wx), float(wz), 3.0, 3)

	# Custom dark-ashen terrain palette per theme (fast build, no bright sandy desert look!)
	var land_palettes := {
		"volcano": {
			"flat": "burned_ground/burned_ground_01_diff",
			"steep": "rock_cliff/rock_08_diff",
			"path": "gravel/ground_grey_diff",
			"shore": "burned_ground/burned_ground_01_diff",
			"top": "rock_cliff/rock_08_diff",
			"root": Color(0.11, 0.09, 0.08),
			"tip": Color(0.32, 0.26, 0.22),
			"tint": Color(0.68, 0.62, 0.58),
			"tint2": Color(0.52, 0.48, 0.48),
			"steep_tint": Color(0.52, 0.48, 0.48),
		},
		"autumn": {
			"flat": "moss/mossy_rock_diff",
			"steep": "rock_cliff/aerial_grass_rock_diff",
			"path": "gravel/ground_grey_diff",
			"shore": "burned_ground/burned_ground_01_diff",
			"top": "rock_cliff/rock_08_diff",
			"root": Color(0.14, 0.12, 0.08),
			"tip": Color(0.42, 0.34, 0.20),
			"tint": Color(0.76, 0.72, 0.64),
			"tint2": Color(0.62, 0.56, 0.48),
			"steep_tint": Color(0.60, 0.58, 0.56),
		},
	}
	land.raise(land_palettes.get(theme.land, land_palettes.volcano))
	land.scatter(["halloween_bits/tree_dead_large", "halloween_bits/tree_dead_medium", "ultimatenature/commontree_dead_1"], 64, {"tall": Vector2(5.4, 9.0), "apart": 4.0, "steep": 28.0, "woods": 0.35})
	land.scatter(["forest_nature/rock_1_j_color1", "forest_nature/rock_2_e_color1", "forest_nature/rock_3_k_color1"], 42, {"tall": Vector2(1.8, 4.2), "solid": "box", "apart": 3.6, "steep": 38.0, "woods": 0.2})
	land.grass(4200, {"tall": 0.38, "far": 42.0, "bare": -0.05})

	var res := {
		"theme": theme,
		"mirror": m,
		"gate_shut": gate_shut,
		"key_variant": key_variant,
		"spawn_pos": Vector3(bend, 0.05, z_spawn),
		"spawn_yaw": 0.0,
		"fire1_pos": Vector3(bend - m * 2.1, 0.0, z_fire1),
		"fire2_pos": Vector3(-m * (cw - 3.8), 0.0, cl_mid_z + 1.0),
		"cloister_z": z_cy_n - 1.5,
		"hall_enter_z": z_cl_n - 2.2,
		"hall_bounds": AABB(Vector3(-hall_w, -1.0, z_hall_n), Vector3(hall_w * 2.0, 12.0, hall_d)),
		"braziers_boss": [],
		"foe_spawns": [],
		"chests": [],
		"shortcuts": [],
		"fires": [],
	}

	# --- 2. Outer Camp Fire Plaza & Paved Approach Causeway ---
	_disc_slab(p, Vector3(bend, -0.18, z_fire1), 5.6, 0.22, mat_floor, 16)
	_disc_slab(p, Vector3(bend, -0.18, z_spawn), 3.6, 0.22, mat_floor, 12)
	var cause_pts := [
		Vector2(bend, z_spawn),
		Vector2(bend, z_fire1),
		Vector2(bend * 0.65, 18.0),
		Vector2(bend * 0.25, 13.5),
		Vector2(0.0, 10.5),
	]
	for i in cause_pts.size() - 1:
		var a2: Vector2 = cause_pts[i]
		var b2: Vector2 = cause_pts[i + 1]
		var mid2 := (a2 + b2) * 0.5
		var d2 := b2 - a2
		var yaw2 := atan2(d2.x, d2.y)
		p.box(Vector3(mid2.x, -0.18, mid2.y), Vector3(4.8, 0.22, d2.length() + 1.2), mat_floor, yaw2, "b")
	# Outer Forecourt stone apron: stops cleanly BEFORE the Cellar Entry Stairwell at cx (±2.1) so stairwell is 100% OPEN!
	var fore_min_x := -cw - 1.8 if m < 0 else -cw - 5.5
	var fore_max_x := cw + 5.5 if m < 0 else cw + 1.8
	if m > 0:
		# +m is +X (Rampart), -m is -X (Cellar at cx = -(cw + 4.2)): stop forecourt west edge at -(cw + 2.0)!
		fore_min_x = -cw - 2.0
		fore_max_x = cw + 4.8
	else:
		# +m is -X (Rampart), -m is +X (Cellar at cx = +(cw + 4.2)): stop forecourt east edge at +(cw + 2.0)!
		fore_min_x = -cw - 4.8
		fore_max_x = cw + 2.0
	p.box(Vector3((fore_min_x + fore_max_x) * 0.5, -0.22, 13.5), Vector3(fore_max_x - fore_min_x, 0.24, 9.5), mat_floor, 0.0, "b")
	# Landing apron right at the TOP of the cellar descent stair (Z = 16.4 .. 21.2, strictly south of stairwell Z = 8.8..16.3!)
	p.box(Vector3(cx, -0.22, 18.8), Vector3(6.2, 0.24, 4.8), mat_floor, 0.0, "b")
	p.box(Vector3((cx + -m * (cw + 1.0)) * 0.5, -0.22, 18.8), Vector3(absf(cx - (-m * (cw + 1.0))) + 4.0, 0.24, 4.8), mat_floor, 0.0, "b")
	p.box(Vector3(rx, -0.22, 18.8), Vector3(6.8, 0.24, 4.8), mat_floor, 0.0, "b")
	p.box(Vector3((rx + m * (cw - 2.0)) * 0.5, -0.22, 18.8), Vector3(absf(rx - m * (cw - 2.0)) + 4.0, 0.24, 4.8), mat_floor, 0.0, "b")

	# Gravestones, iron cemetery fences, ruined outworks, dead trees & lanterns framing the Outer Approach & Horizon!
	p.prop("halloween_bits/arch", Vector3(bend - m * 3.8, -0.05, z_fire1 - 1.2), m * 0.35, 4.4)
	for side: float in [-1.0, 1.0]:
		var gx := bend + side * 6.2
		p.prop("halloween_bits/grave_a", Vector3(gx, -0.05, z_fire1 + 1.8), r.randf_range(-0.3, 0.3), 1.35)
		p.prop("halloween_bits/gravestone", Vector3(gx + side * 1.4, -0.05, z_fire1 - 1.4), r.randf_range(-0.4, 0.4), 1.25)
		p.prop("halloween_bits/fence_broken", Vector3(bend + side * 5.2, -0.05, z_fire1 + 4.2), side * 0.25, 1.3)
		p.prop("halloween_bits/tree_dead_medium", Vector3(bend + side * 9.0, -0.1, z_fire1 - 2.5), r.randf() * TAU, 6.2, "trunk")
		p.prop("halloween_bits/post_lantern", Vector3(bend + side * 3.2, 0.0, 17.2), 0.0, 2.8)
		p.lamp(Vector3(bend + side * 3.2, 2.6, 17.2), Color(1.0, 0.62, 0.28), 2.2, 10.0)
		# Ruined outer bastion walls, broken watchtowers & crags framing the distant flanks!
		var ox := side * (cw + 12.5)
		p.wall(Vector3(ox, -0.4, 24.0), Vector3(ox, -0.4, 15.0), 3.6, 1.1, {"right": mat_wall, "left": mat_wall, "trim": mat_trim, "top": true}, [{"at": 4.5, "wide": 2.6, "high": 2.8, "arch": true}])
		p.prop("dungeon_remastered/rubble_half", Vector3(ox - side * 1.8, -0.2, 24.2), side * 0.5, 2.6)
		p.prop("halloween_bits/tree_dead_large", Vector3(ox + side * 4.5, -0.3, 18.0), r.randf() * TAU, 7.5, "trunk")
		_watchtower(p, Vector3(side * (cw + 22.0), -0.8, 12.0), 4.4, r.randf_range(8.0, 11.0), mat_wall, mat_trim, theme.banner, false)
	p.prop("halloween_bits/grave_b", Vector3(bend - m * 4.5, -0.05, z_fire1 + 0.5), 0.4, 1.2)

	# --- 3. Outer Curtain Wall, Gatehouse Towers, Portcullis & Postern Shortcut ---
	var postern_x := -m * (cw - 2.6)
	var wall_look := {"right": mat_wall, "left": mat_wall, "trim": mat_trim, "top": true}
	var south_holes := [
		{"at": cw + 1.8, "wide": 4.2, "high": 4.2, "arch": true},  # Main Gatehouse at X = 0
		{"at": cw + 1.8 + postern_x, "wide": 2.8, "high": 3.2, "arch": true},  # Postern Shortcut Gate!
	]
	p.wall(Vector3(-cw - 1.8, 0.0, z_outer), Vector3(cw + 1.8, 0.0, z_outer), 4.6, 1.6, wall_look, south_holes)
	# Overhead South Rampart deck running along top of South Curtain Wall (Y = +4.2)
	p.box(Vector3(0.0, Y_WALL - 0.35, z_outer - 0.4), Vector3((cw + 2.0) * 2.0, 0.35, 3.2), mat_tile, 0.0, "b")
	_merlons(p, Vector3(-cw - 1.4, Y_WALL, z_outer + 0.95), Vector3(cw + 1.4, Y_WALL, z_outer + 0.95), mat_trim, 2.2)
	p.railing([Vector3(-cw + 0.5, Y_WALL, z_outer - 1.9), Vector3(cw - 0.5, Y_WALL, z_outer - 1.9)], mat_trim, "wall", 0.95)

	# Flanking Gatehouse Twin Watchtowers framing the Keep silhouette!
	var tower_h := r.randf_range(11.0, 14.0)
	for side: float in [-1.0, 1.0]:
		var tx := side * 4.2
		_watchtower(p, Vector3(tx, 0.0, z_outer + 0.6), 3.6, tower_h, mat_wall, mat_trim, theme.banner, true)
		_brazier(p, Vector3(side * 2.7, 0.0, z_outer + 2.2), mat_iron)
		_banner(p, theme.banner, Vector3(tx, 4.6, z_outer + 2.52), 0.0, 3.4)
	# Corner Bastion Towers placed cleanly OUTSIDE both the Cellar Entry Stairwell and Rampart Stair!
	_watchtower(p, Vector3(-m * (cw + 8.6), 0.0, z_outer + 0.5), 4.2, r.randf_range(9.5, 12.0), mat_wall, mat_trim, theme.banner, false)
	_watchtower(p, Vector3(m * (cw + 5.2), 0.0, z_outer + 0.5), 4.2, r.randf_range(9.5, 12.0), mat_wall, mat_trim, theme.banner, false)

	# Main Gate Portcullis (+ Winch inside if gate starts shut)
	var main_gate := Props.Portcullis.new()
	main_gate.position = Vector3(0.0, 0.0, z_outer)
	parent.add_child(main_gate)
	main_gate.setup(4.1, 4.1, 0.0, not gate_shut)
	res["main_gate"] = main_gate
	if gate_shut:
		var winch := Props.GateWinch.new()
		winch.position = Vector3(m * 3.2, 0.0, z_cy_s - 2.2)
		parent.add_child(winch)
		winch.setup(main_gate, PI * 0.5 * -m)
		res["gate_winch"] = winch

	# Shortcut Gate 1: Postern Iron Gate in South Curtain Wall (opens from courtyard side!)
	var sc1 := Props.ShortcutGate.new()
	sc1.position = Vector3(postern_x, 0.0, z_outer)
	parent.add_child(sc1)
	sc1.setup("Postern Shortcut Gate", 2.75, 3.15, 0.0, Vector3(0, 0, -1))
	res["shortcut1"] = sc1
	res.shortcuts.append(sc1)

	# --- 4. Main Ash Courtyard (Y = 0.0) ---
	p.box(Vector3(0.0, -0.3, cy_mid_z), Vector3(cw * 2.0 + 1.2, 0.3, cd + 1.2), mat_floor, 0.0, "b")
	# Flagstone cross-paths inside courtyard
	p.box(Vector3(0.0, -0.02, cy_mid_z), Vector3(4.2, 0.05, cd - 1.0), mat_tile, 0.0, "b", false)
	p.box(Vector3(0.0, -0.02, cy_mid_z), Vector3(cw * 2.0 - 2.0, 0.05, 3.6), mat_tile, 0.0, "b", false)

	# Central ruined monument / ashen shrine (visual landmark + cover from wall archers!)
	p.box(Vector3(0.0, 0.0, cy_mid_z), Vector3(3.4, 0.35, 3.4), mat_trim, 0.0, "b")
	p.prop("halloween_bits/shrine", Vector3(0.0, 0.35, cy_mid_z), 0.0, 2.8)
	_brazier(p, Vector3(0.0, 0.35, cy_mid_z + 1.3), mat_iron)
	# Courtyard cover pillars, broken crates, barrels & fallen stones (placed well off roads!)
	for side: float in [-1.0, 1.0]:
		p.pillar(Vector3(side * (cw - 3.6), 0.0, z_cy_s - 4.6), 4.0, 0.9, mat_trim, 8)
		p.pillar(Vector3(side * (cw - 3.6), 0.0, z_cy_n + 4.6), 4.0, 0.9, mat_trim, 8)
		p.prop("dungeon_remastered/barrel_large", Vector3(side * (cw - 1.4), 0.0, cy_mid_z + 3.2), r.randf() * TAU, 1.15)
		p.prop("dungeon_remastered/crates_stacked", Vector3(side * (cw - 1.5), 0.0, cy_mid_z - 3.4), r.randf() * TAU, 1.05)

	# Courtyard East/West Perimeter Walls
	# Rampart side (+m): solid courtyard wall supporting the elevated Rampart Battlement!
	p.wall(Vector3(m * cw, 0.0, z_cy_s), Vector3(m * cw, 0.0, z_cy_n), 4.2, 1.2, wall_look, [])
	# Cellar side (-m): solid courtyard wall framing the ash courtyard
	p.wall(Vector3(-m * cw, 0.0, z_cy_s), Vector3(-m * cw, 0.0, z_cy_n), 4.2, 1.2, wall_look, [])
	# Banners & wall torches along courtyard walls
	for side: float in [-1.0, 1.0]:
		for bz: float in [z_cy_s - 4.5, cy_mid_z, z_cy_n + 4.5]:
			_banner(p, theme.banner, Vector3(side * (cw - 0.72), 1.4, bz), -side * PI * 0.5, 2.7)
		p.torch(Vector3(side * (cw - 0.65), 2.3, cy_mid_z + 3.2), Vector3(-side, 0, 0))
		p.torch(Vector3(side * (cw - 0.65), 2.3, cy_mid_z - 3.2), Vector3(-side, 0, 0))

	# Courtyard North Dividing Wall (separating Courtyard from Inner Cloister, with grand central arch!)
	p.wall(Vector3(-cw - 0.5, 0.0, z_cy_n), Vector3(cw + 0.5, 0.0, z_cy_n), 4.6, 1.4, wall_look, [
		{"at": cw + 0.5, "wide": 4.4, "high": 4.0, "arch": true}
	])
	# Overhead bridge deck on North Dividing Wall (Y = +4.2)
	p.box(Vector3(0.0, Y_WALL - 0.35, z_cy_n), Vector3(cw * 2.0 + 4.0, 0.35, 3.0), mat_tile, 0.0, "b")
	p.railing([Vector3(-cw + 0.4, Y_WALL, z_cy_n + 1.35), Vector3(cw - 0.4, Y_WALL, z_cy_n + 1.35)], mat_trim, "wall", 0.95)
	p.railing([Vector3(-cw + 0.4, Y_WALL, z_cy_n - 1.35), Vector3(cw - 0.4, Y_WALL, z_cy_n - 1.35)], mat_trim, "wall", 0.95)
	_brazier(p, Vector3(-3.0, 0.0, z_cy_n + 1.5), mat_iron)
	_brazier(p, Vector3(3.0, 0.0, z_cy_n + 1.5), mat_iron)

	# --- 5. Route 2: Breached Rampart Walls & Watchtowers (Y = +4.2, side +m) ---
	# Outer Breached Bastion Stair climbing from Outer Forecourt up to South Rampart Walk!
	p.stairs(Vector3(rx, 0.0, 17.5), Vector3(rx, Y_WALL, 10.0), 3.0, mat_tile, {"side": mat_wall, "rail": "both", "rails": mat_trim, "kind": "wall"})
	p.box(Vector3(rx, Y_WALL - 0.35, 9.2), Vector3(3.8, 0.35, 2.2), mat_tile, 0.0, "b")
	# Main Flank Rampart Walkway running along +m courtyard wall (X = rx, Z = 8.5 to z_cy_n - 1.5)
	p.box(Vector3(rx, Y_WALL - 0.35, cy_mid_z), Vector3(3.6, 0.35, cd + 3.0), mat_tile, 0.0, "b")
	# Solid masonry foundation wall beneath outer side of rampart walkway so nothing floats!
	p.box(Vector3(rx + m * 1.4, -0.3, cy_mid_z), Vector3(0.9, Y_WALL + 0.3, cd + 3.0), mat_wall, 0.0, "b")
	# Crenellated outer merlons & inner waist parapet (leave clean bridge gap in Variant 2!)
	if key_variant == 2:
		var gap_z := cl_mid_z + 15.5 + 1.0
		_merlons(p, Vector3(rx + m * 1.55, Y_WALL, z_cy_s), Vector3(rx + m * 1.55, Y_WALL, gap_z + 2.2), mat_trim, 2.2)
		_merlons(p, Vector3(rx + m * 1.55, Y_WALL, gap_z - 2.2), Vector3(rx + m * 1.55, Y_WALL, z_cy_n), mat_trim, 2.2)
	else:
		_merlons(p, Vector3(rx + m * 1.55, Y_WALL, z_cy_s), Vector3(rx + m * 1.55, Y_WALL, z_cy_n), mat_trim, 2.2)
	p.railing([Vector3(rx - m * 1.55, Y_WALL, z_cy_s - 0.5), Vector3(rx - m * 1.55, Y_WALL, z_cy_n + 0.5)], mat_trim, "wall", 0.92)
	# North-flank Watchtower crowning the -m corner of Courtyard & Cloister (keeps +m Rampart Bridge 100% open!)
	_watchtower(p, Vector3(-m * (cw + 0.6), 0.0, z_cy_n), 3.8, r.randf_range(10.5, 13.0), mat_wall, mat_trim, theme.banner, false)
	# Rampart descent stair inside the Inner Cloister (+m side, descends cleanly from z_cy_n - 1.2 to z_cy_n - 8.7 so north bay stays 100% open!)
	var cl_ramp_x := m * (cw - 2.0)
	p.box(Vector3(cl_ramp_x, Y_WALL - 0.35, z_cy_n - 0.8), Vector3(3.4, 0.35, 2.2), mat_tile, 0.0, "b")
	p.stairs(Vector3(cl_ramp_x, 0.0, z_cy_n - 8.7), Vector3(cl_ramp_x, Y_WALL, z_cy_n - 1.2), 2.8, mat_tile, {"side": mat_wall, "rail": "both", "rails": mat_trim, "kind": "bars"})

	# --- 6. Route 3: Sunken Cellars & Blind-Corner Hammer Vault (Y = -4.2, side -m) ---
	var cell_w := 4.8
	# Entry stair descending north from Outer Forecourt into Sunken Cellar South Hall (100% open above!)
	p.stairs(Vector3(cx, Y_CELL, 8.8), Vector3(cx, 0.0, 16.3), 3.0, mat_cellar, {"side": mat_wall, "rail": "both", "rails": mat_trim, "kind": "wall"})
	# Carved stone archway & torches marking the Cellar Entrance!
	p.pillar(Vector3(cx - 1.9, 0.0, 16.5), 3.4, 0.65, mat_trim, 0)
	p.pillar(Vector3(cx + 1.9, 0.0, 16.5), 3.4, 0.65, mat_trim, 0)
	p.beam(Vector3(cx - 2.1, 3.55, 16.5), Vector3(cx + 2.1, 3.55, 16.5), 0.72, 0.55, mat_trim)
	p.torch(Vector3(cx - 1.9, 2.2, 16.9), Vector3(0, 0, 1))
	p.torch(Vector3(cx + 1.9, 2.2, 16.9), Vector3(0, 0, 1))
	# Full-height retaining walls around descending cellar stairwell from Y_CELL to Y = +1.35 so nothing can slip off the side!
	p.wall(Vector3(cx - 1.95, Y_CELL, 16.4), Vector3(cx - 1.95, Y_CELL, 8.6), 5.55, 0.55, wall_look, [])
	p.wall(Vector3(cx + 1.95, Y_CELL, 16.4), Vector3(cx + 1.95, Y_CELL, 8.6), 5.55, 0.55, wall_look, [])

	# Cellar main south-to-north vaulted passage + blind-corner Hammer Chamber!
	var cell_z_s := 9.2
	var cell_z_n := z_cy_n + 1.2
	var cell_mid_z := (cell_z_s + cell_z_n) * 0.5
	var cell_len := cell_z_s - cell_z_n
	# Main cellar corridor floor & roof (roof stops cleanly at cell_z_n + 1.4 BEFORE the north ascent stair so headroom is wide open!)
	p.box(Vector3(cx, Y_CELL - 0.35, cell_mid_z - 0.8), Vector3(cell_w + 1.0, 0.35, cell_len + 3.2), mat_cellar, 0.0, "b")
	var roof_z_s := 8.6
	var roof_z_n := z_cy_n + 2.4
	p.box(Vector3(cx, -0.35, (roof_z_s + roof_z_n) * 0.5), Vector3(cell_w + 1.4, 0.38, maxf(2.0, roof_z_s - roof_z_n)), mat_floor, 0.0, "b")
	# Outer blind-corner Hammer Brute alcove branching outward to cx - m * 5.4!
	var alc_x := cx - m * 5.4
	var alc_z := cy_mid_z + 2.4
	p.box(Vector3(alc_x, Y_CELL - 0.35, alc_z), Vector3(6.8, 0.35, 8.0), mat_cellar, 0.0, "b")
	p.box(Vector3(alc_x, -0.35, alc_z), Vector3(7.4, 0.38, 8.4), mat_floor, 0.0, "b")
	# Walls enclosing Hammer Alcove (with a wide arched blind corner opening into main cellar!)
	p.wall(Vector3(alc_x - m * 3.4, Y_CELL, alc_z + 4.0), Vector3(alc_x - m * 3.4, Y_CELL, alc_z - 4.0), 4.2, 0.8, wall_look, [])
	p.wall(Vector3(alc_x - m * 3.4, Y_CELL, alc_z + 4.0), Vector3(cx - m * 2.2, Y_CELL, alc_z + 4.0), 4.2, 0.8, wall_look, [])
	p.wall(Vector3(alc_x - m * 3.4, Y_CELL, alc_z - 4.0), Vector3(cx - m * 2.2, Y_CELL, alc_z - 4.0), 4.2, 0.8, wall_look, [])
	# Main cellar outer wall (wide opening into Hammer Alcove + gallery opening into Crypt Reliquary in Variant 0!)
	var alc_open_at := cell_z_s - (alc_z - 0.8)
	var gal_z := z_cy_n + 4.4
	var cell_outer_holes := [{"at": alc_open_at, "wide": 4.2, "high": 3.4, "arch": true}]
	if key_variant == 0:
		cell_outer_holes.append({"at": cell_z_s - gal_z, "wide": 3.6, "high": 3.4, "arch": true})
	p.wall(Vector3(cx - m * 2.4, Y_CELL, cell_z_s), Vector3(cx - m * 2.4, Y_CELL, cell_z_n), 4.2, 0.8, wall_look, cell_outer_holes)
	# Main cellar inner wall
	p.wall(Vector3(cx + m * 2.4, Y_CELL, cell_z_s), Vector3(cx + m * 2.4, Y_CELL, cell_z_n), 4.2, 0.8, wall_look, [])
	# North Cellar Ascent Stair climbing from Cellar north end up into Inner Cloister (-m side, run = 7.5m, open sky/cloister above)!
	p.stairs(Vector3(cx, Y_CELL, z_cy_n + 2.8), Vector3(cx, 0.0, z_cy_n - 4.7), 2.8, mat_cellar, {"side": mat_wall, "rail": "both", "rails": mat_trim, "kind": "bars"})
	# Cellar landing bridge into Inner Cloister at Y = 0
	p.box(Vector3(cx + m * 2.1, -0.3, z_cy_n - 5.6), Vector3(6.8, 0.3, 3.2), mat_floor, 0.0, "b")
	# Cellar vaulted ribs, wall torches, coffins, barrels & blind-corner chest!
	for cz: float in [5.0, cy_mid_z + 2.5, cy_mid_z - 3.5, z_cy_n + 2.5]:
		p.beam(Vector3(cx - 2.2, -0.55, cz), Vector3(cx + 2.2, -0.55, cz), 0.35, 0.45, mat_trim)
		p.torch(Vector3(cx + m * 1.9, Y_CELL + 2.3, cz), Vector3(-m, 0, 0))
	p.torch(Vector3(alc_x - m * 2.8, Y_CELL + 2.3, alc_z), Vector3(m, 0, 0))
	p.prop("dungeon_remastered/barrel_large", Vector3(alc_x - m * 2.2, Y_CELL, alc_z + 3.2), 0.4, 1.2)
	p.prop("dungeon_remastered/keg", Vector3(alc_x - m * 2.1, Y_CELL, alc_z - 3.2), 1.1, 1.0)
	p.prop("halloween_bits/coffin", Vector3(cx - m * 1.5, Y_CELL, 6.0), PI * 0.5, 0.85)
	if seen and is_instance_valid(look_node):
		look_node.room_at(AABB(Vector3(minf(cx, alc_x) - 4.0, Y_CELL - 0.5, cell_z_n - 2.0), Vector3(13.0, 4.5, cell_len + 4.0)), "torches")

	# Chest hidden in the Hammer Brute's blind-corner alcove!
	var chest1 := Props.LootChest.new()
	chest1.position = Vector3(alc_x - m * 2.1, Y_CELL, alc_z)
	parent.add_child(chest1)
	chest1.setup(140, -m * PI * 0.5)
	res.chests.append(chest1)

	# --- 7. Inner Cloister & Shortcut Hub (Y = 0.0) ---
	p.box(Vector3(0.0, -0.3, cl_mid_z), Vector3(cw * 2.0 + 1.4, 0.3, cloister_d + 1.2), mat_tile, 0.0, "b")
	# Side walls of Inner Cloister
	# Cellar side (-m): opening for the Cellar North Ascent Stair at z_cy_n - 5.6!
	var cl_cell_open := (z_cy_n - (z_cy_n - 5.6))
	var cl_west_holes := [{"at": cl_cell_open, "wide": 3.2, "high": 3.4, "arch": true}]
	if key_variant == 0:
		# Crypt Reliquary Shortcut Gate opening near the north end of Cloister (matches gate_z = z_cl_n + 2.6)!
		cl_west_holes.append({"at": cloister_d - 2.6, "wide": 3.2, "high": 3.4, "arch": true})
	p.wall(Vector3(-m * cw, 0.0, z_cy_n), Vector3(-m * cw, 0.0, z_cl_n), 4.8, 1.2, wall_look, cl_west_holes)

	# Rampart side (+m): solid unless Variant 2 (Chapel Shortcut Gate at z_cl_n + 2.2, well north of the rampart stair foot!)
	var cl_east_holes := []
	if key_variant == 2:
		cl_east_holes.append({"at": cloister_d - 2.2, "wide": 3.0, "high": 3.3, "arch": true})
	p.wall(Vector3(m * cw, 0.0, z_cy_n), Vector3(m * cw, 0.0, z_cl_n), 4.8, 1.2, wall_look, cl_east_holes)

	# Cloister arcade pillars, torches, banners & Inner Camp Fire alcove
	for side: float in [-1.0, 1.0]:
		p.pillar(Vector3(side * 5.2, 0.0, z_cy_n - 4.2), 4.6, 0.95, mat_trim, 8)
		p.pillar(Vector3(side * 5.2, 0.0, z_cl_n + 4.2), 4.6, 0.95, mat_trim, 8)
		p.beam(Vector3(side * 5.2, 4.4, z_cy_n), Vector3(side * 5.2, 4.4, z_cl_n), 0.5, 0.55, mat_trim)
		_banner(p, theme.banner, Vector3(side * 5.2, 1.6, cl_mid_z), -side * PI * 0.5, 2.6)
	p.torch(Vector3(-m * (cw - 0.7), 2.4, cl_mid_z), Vector3(m, 0, 0))
	p.torch(Vector3(m * (cw - 0.7), 2.4, cl_mid_z), Vector3(-m, 0, 0))

	# North wall of Cloister = Monumental Great Hall Facade with Grand Doors at X = 0!
	p.wall(Vector3(-cw - 0.6, 0.0, z_cl_n), Vector3(cw + 0.6, 0.0, z_cl_n), 9.5, 1.4, wall_look, [
		{"at": cw + 0.6, "wide": 3.9, "high": 4.3, "arch": true}
	])
	for side: float in [-1.0, 1.0]:
		_brazier(p, Vector3(side * 3.1, 0.0, z_cl_n + 2.0), mat_iron)
		_banner(p, theme.banner, Vector3(side * 4.4, 3.8, z_cl_n + 0.95), 0.0, 3.8)
		p.pillar(Vector3(side * 2.6, 0.0, z_cl_n + 1.1), 5.6, 0.9, mat_trim, 0)

	var hall_doors := Props.GreatHallDoors.new()
	hall_doors.position = Vector3(0.0, 0.0, z_cl_n)
	parent.add_child(hall_doors)
	hall_doors.setup(3.85, 4.25, 0.0, key_check)
	res["hall_doors"] = hall_doors

	# --- 8. Deep Key Vault (3 Truly Distinct Procedural Variants!) ---
	var knight_pos := Vector3.ZERO
	var knight_yaw := 0.0
	var key_pos := Vector3.ZERO
	var vault_spots := []

	if key_variant == 0:
		# VARIANT 0: DEEP CRYPT RELIQUARY (Y = -4.2, beneath far -m wing!)
		var vx := -m * (cw + 11.2)
		var vz := z_cl_n - 6.2
		var vw := 12.4
		var vd := 13.0
		var st_x := -m * (cw + 2.4)
		var st_vest_z := vz - 1.8  # = z_cl_n - 8.0
		var st_foot_z := st_vest_z + 1.8  # = z_cl_n - 6.2
		var st_head_z := st_foot_z + 7.5  # = z_cl_n + 1.3
		p.box(Vector3(vx, Y_CELL - 0.35, vz), Vector3(vw + 0.6, 0.35, vd + 0.6), mat_tile, 0.0, "b")
		p.box(Vector3(vx, -0.35, vz), Vector3(vw + 0.6, 0.38, vd + 0.6), mat_floor, 0.0, "b")
		# Perimeter walls of Crypt Reliquary (south opens to Cellar gallery, inner side opens cleanly into flat stair vestibule!)
		p.wall(Vector3(vx - m * vw * 0.5, Y_CELL, vz + vd * 0.5), Vector3(vx - m * vw * 0.5, Y_CELL, vz - vd * 0.5), 4.2, 0.9, wall_look, [])
		p.wall(Vector3(vx - m * vw * 0.5, Y_CELL, vz - vd * 0.5), Vector3(vx + m * vw * 0.5, Y_CELL, vz - vd * 0.5), 4.2, 0.9, wall_look, [])
		p.wall(Vector3(vx - m * vw * 0.5, Y_CELL, vz + vd * 0.5), Vector3(vx + m * vw * 0.5, Y_CELL, vz + vd * 0.5), 4.2, 0.9, wall_look, [
			{"at": vw * 0.5, "wide": 3.4, "high": 3.4, "arch": true}
		])
		p.wall(Vector3(vx + m * vw * 0.5, Y_CELL, vz + vd * 0.5), Vector3(vx + m * vw * 0.5, Y_CELL, vz - vd * 0.5), 4.2, 0.9, wall_look, [
			{"at": (vz + vd * 0.5) - st_vest_z, "wide": 3.4, "high": 3.4, "arch": true}
		])
		# Connect Cellar gallery branch (cx, Y_CELL, gal_z) via walled vaulted gallery to Crypt South Archway (vx, Y_CELL, vz + vd*0.5)!
		var gal_n_z := vz + vd * 0.5
		p.box(Vector3((cx + vx) * 0.5, Y_CELL - 0.35, gal_z), Vector3(absf(cx - vx) + 4.4, 0.35, 4.2), mat_cellar, 0.0, "b")
		p.box(Vector3((cx + vx) * 0.5, -0.35, gal_z), Vector3(absf(cx - vx) + 4.8, 0.38, 4.6), mat_floor, 0.0, "b")
		# Side walls along the east-west gallery turn (south wall solid, north wall stops at vx + m*2.0)
		p.wall(Vector3(cx - m * 2.2, Y_CELL, gal_z + 2.1), Vector3(vx - m * 2.2, Y_CELL, gal_z + 2.1), 4.2, 0.6, wall_look, [])
		p.wall(Vector3(cx - m * 2.2, Y_CELL, gal_z - 2.1), Vector3(vx + m * 2.1, Y_CELL, gal_z - 2.1), 4.2, 0.6, wall_look, [])
		# North-south vaulted gallery leading straight into Crypt South Archway
		p.box(Vector3(vx, Y_CELL - 0.35, (gal_z + gal_n_z) * 0.5), Vector3(4.4, 0.35, absf(gal_z - gal_n_z) + 3.0), mat_cellar, 0.0, "b")
		p.box(Vector3(vx, -0.35, (gal_z + gal_n_z) * 0.5), Vector3(4.8, 0.38, absf(gal_z - gal_n_z) + 3.0), mat_floor, 0.0, "b")
		p.wall(Vector3(vx - m * 2.2, Y_CELL, gal_z + 2.1), Vector3(vx - m * 2.2, Y_CELL, gal_n_z), 4.2, 0.6, wall_look, [])
		p.wall(Vector3(vx + m * 2.2, Y_CELL, gal_z - 2.1), Vector3(vx + m * 2.2, Y_CELL, gal_n_z), 4.2, 0.6, wall_look, [])
		p.torch(Vector3(vx - m * 1.85, Y_CELL + 2.3, (gal_z + gal_n_z) * 0.5), Vector3(m, 0, 0))
		# Flat stair vestibule linking Crypt inner doorway to open front of Crypt Return Stair (walled on north & inner side!)
		p.box(Vector3((vx + m * vw * 0.5 + st_x) * 0.5, Y_CELL - 0.35, st_vest_z), Vector3(absf((vx + m * vw * 0.5) - st_x) + 3.6, 0.35, 4.4), mat_cellar, 0.0, "b")
		p.wall(Vector3(vx + m * vw * 0.5, Y_CELL, st_vest_z - 2.1), Vector3(st_x + m * 1.5, Y_CELL, st_vest_z - 2.1), 4.2, 0.5, wall_look, [])
		p.wall(Vector3(st_x + m * 1.5, Y_CELL, st_vest_z - 2.1), Vector3(st_x + m * 1.5, Y_CELL, st_head_z - 0.1), 4.8, 0.5, wall_look, [])
		p.stairs(Vector3(st_x, Y_CELL, st_foot_z), Vector3(st_x, 0.0, st_head_z), 2.6, mat_tile, {"side": mat_wall, "rail": "both", "rails": mat_trim, "kind": "bars"})
		# Top landing strictly south of st_head_z, bridging seamlessly to Crypt Reliquary Gate at -m * cw!
		var gate_z := z_cl_n + 2.6
		p.box(Vector3(-m * (cw + 1.8), -0.3, st_head_z + 1.4), Vector3(4.4, 0.3, 3.0), mat_tile, 0.0, "b")
		var sc2 := Props.ShortcutGate.new()
		sc2.position = Vector3(-m * cw, 0.0, gate_z)
		parent.add_child(sc2)
		sc2.setup("Crypt Reliquary Gate", 3.0, 3.2, PI * 0.5, Vector3(-m, 0, 0))
		res["shortcut2"] = sc2
		res.shortcuts.append(sc2)

		# Crypt Pillars, Coffins, Torches & Reliquary Decor
		for px: float in [-3.4, 3.4]:
			for pz: float in [-3.4, 3.4]:
				p.pillar(Vector3(vx + px, Y_CELL, vz + pz), 4.0, 0.85, mat_trim, 8)
		p.torch(Vector3(vx - m * (vw * 0.5 - 0.6), Y_CELL + 2.3, vz), Vector3(m, 0, 0))
		p.torch(Vector3(vx, Y_CELL + 2.3, vz - vd * 0.5 + 0.6), Vector3(0, 0, 1))
		p.prop("halloween_bits/coffin_decorated", Vector3(vx - m * 4.5, Y_CELL, vz + 3.5), 0.0, 0.9)
		p.prop("halloween_bits/coffin_decorated", Vector3(vx - m * 4.5, Y_CELL, vz - 3.5), 0.0, 0.9)
		_brazier(p, Vector3(vx + m * 2.0, Y_CELL, vz - 4.2), mat_iron)
		_brazier(p, Vector3(vx - m * 2.0, Y_CELL, vz - 4.2), mat_iron)
		knight_pos = Vector3(vx, Y_CELL, vz - 0.5)
		knight_yaw = PI  # faces south toward cellar entry
		key_pos = Vector3(vx, Y_CELL, vz - 4.8)
		vault_spots = [
			["vault_gal", Vector3(vx, Y_CELL, gal_z)],
			["vault_entry", Vector3(vx, Y_CELL, vz + vd * 0.5 - 1.0)],
			["vault_center", Vector3(vx, Y_CELL, vz - 0.5)],
			["vault_key", Vector3(vx, Y_CELL, vz - 3.6)],
			["vault_door_in", Vector3(vx + m * (vw * 0.5 - 1.6), Y_CELL, st_vest_z)],
			["vault_stair_foot", Vector3(st_x, Y_CELL, st_vest_z)],
			["sc2_far", Vector3(st_x, 0.0, gate_z)],
			["sc2_near", Vector3(-m * (cw - 2.0), 0.0, gate_z)],
		]
	elif key_variant == 1:
		# VARIANT 1: HIGH WATCHTOWER ARMORY (Y = +4.2, high fortified deck on +m wing!)
		var vx := m * (cw + 6.2)
		var vz := cl_mid_z
		var vw := 13.0
		var vd := 14.0
		p.box(Vector3(vx, Y_WALL - 0.35, vz), Vector3(vw, 0.35, vd), mat_tile, 0.0, "b")
		# Stone substructure beneath Armory so it is a solid bastion, never floating!
		p.box(Vector3(vx, -0.35, vz), Vector3(vw - 0.4, Y_WALL + 0.05, vd - 0.4), mat_wall, 0.0, "b")
		# Open crenellated parapets around top deck
		_merlons(p, Vector3(vx + m * (vw * 0.5 - 0.35), Y_WALL, vz + vd * 0.5), Vector3(vx + m * (vw * 0.5 - 0.35), Y_WALL, vz - vd * 0.5), mat_trim, 2.2)
		_merlons(p, Vector3(vx - vw * 0.5, Y_WALL, vz - vd * 0.5 + 0.35), Vector3(vx + vw * 0.5, Y_WALL, vz - vd * 0.5 + 0.35), mat_trim, 2.2)
		p.railing([Vector3(vx - m * (vw * 0.5 - 0.35), Y_WALL, vz - vd * 0.5), Vector3(vx - m * (vw * 0.5 - 0.35), Y_WALL, vz + vd * 0.5 - 4.2)], mat_trim, "wall", 1.0)
		p.railing([Vector3(vx - m * (vw * 0.5 - 0.35), Y_WALL, vz + vd * 0.5 - 0.35), Vector3(vx + m * (vw * 0.5 - 0.35), Y_WALL, vz + vd * 0.5 - 0.35)], mat_trim, "wall", 1.0)
		# Elevated stone bridge connecting Rampart North End (rx, Y_WALL, z_cy_n) into Armory entrance!
		var br_z := vz + vd * 0.5 - 2.2
		p.box(Vector3(rx, Y_WALL - 0.35, (z_cy_n + br_z) * 0.5), Vector3(3.6, 0.35, absf(z_cy_n - br_z) + 3.2), mat_tile, 0.0, "b")
		p.box(Vector3((rx + vx - m * (vw * 0.5)) * 0.5, Y_WALL - 0.35, br_z), Vector3(absf(rx - (vx - m * vw * 0.5)) + 3.0, 0.35, 3.8), mat_tile, 0.0, "b")
		# Shortcut Gate 2 at the top of the Cloister Rampart Stair (framed outdoors, opens from Rampart/Armory side down into Inner Cloister!)
		var sc2 := Props.ShortcutGate.new()
		sc2.position = Vector3(cl_ramp_x, Y_WALL, z_cy_n - 0.5)
		parent.add_child(sc2)
		sc2.setup("Armory Rampart Gate", 2.8, 3.1, 0.0, Vector3(0, 0, 1), true)
		res["shortcut2"] = sc2
		res.shortcuts.append(sc2)

		# Armory Pillars, Braziers, Banners & Armor
		for px: float in [-3.5, 3.5]:
			p.pillar(Vector3(vx + px, Y_WALL, vz - 3.5), 4.2, 0.85, mat_trim, 8)
		_brazier(p, Vector3(vx - 2.4, Y_WALL, vz - 4.4), mat_iron)
		_brazier(p, Vector3(vx + 2.4, Y_WALL, vz - 4.4), mat_iron)
		_banner(p, theme.banner, Vector3(vx + m * (vw * 0.5 - 0.6), Y_WALL + 0.4, vz), -m * PI * 0.5, 3.0)
		p.prop("ultimaterpg/armor_black", Vector3(vx + m * 4.5, Y_WALL, vz + 3.0), -m * PI * 0.5, 1.55)
		p.prop("dungeon_remastered/crates_stacked", Vector3(vx + m * 4.5, Y_WALL, vz - 3.5), 0.3, 1.1)
		knight_pos = Vector3(vx, Y_WALL, vz)
		knight_yaw = m * PI * 0.5
		key_pos = Vector3(vx, Y_WALL, vz - 4.8)
		vault_spots = [
			["vault_bridge", Vector3(rx, Y_WALL, br_z)],
			["vault_mid", Vector3(vx - m * 3.0, Y_WALL, br_z)],
			["vault_center", Vector3(vx, Y_WALL, vz)],
			["vault_key", Vector3(vx, Y_WALL, vz - 3.6)],
			["sc2_far", Vector3(cl_ramp_x, Y_WALL, z_cy_n + 0.4)],
			["sc2_near", Vector3(cl_ramp_x, Y_WALL, z_cy_n - 2.0)],
		]
	else:
		# VARIANT 2: RUINED FLANK CHAPEL (Y = 0.0, side +m beside Inner Cloister, with One-Way Shortcut Gate into Cloister!)
		var vx := m * (cw + 7.6)
		var vz := cl_mid_z
		var vw := 14.0
		var vd := 15.0
		p.box(Vector3(vx, -0.3, vz), Vector3(vw + 1.0, 0.3, vd + 1.0), mat_tile, 0.0, "b")
		p.box(Vector3(vx, -0.02, vz), Vector3(3.2, 0.05, vd - 3.0), mat_carpet, 0.0, "b", false)
		# Tall ruined chapel walls with arched window openings letting sunset shafts pour in!
		p.wall(Vector3(vx + m * vw * 0.5, 0.0, vz + vd * 0.5), Vector3(vx + m * vw * 0.5, 0.0, vz - vd * 0.5), 7.2, 1.0, wall_look, [
			{"at": 4.2, "wide": 2.2, "high": 3.8, "sill": 2.2, "arch": true},
			{"at": 10.8, "wide": 2.2, "high": 3.8, "sill": 2.2, "arch": true},
		])
		p.wall(Vector3(vx - m * vw * 0.5, 0.0, vz - vd * 0.5), Vector3(vx + m * vw * 0.5, 0.0, vz - vd * 0.5), 7.8, 1.0, wall_look, [
			{"at": vw * 0.5, "wide": 2.6, "high": 4.2, "sill": 2.4, "arch": true}
		])
		p.wall(Vector3(vx - m * vw * 0.5, 0.0, vz + vd * 0.5), Vector3(vx + m * vw * 0.5, 0.0, vz + vd * 0.5), 6.2, 1.0, wall_look, [
			{"at": vw * 0.5, "wide": 3.4, "high": 4.0, "arch": true}
		])
		# Bridge from Rampart Walk (rx, Y_WALL, st_top_z) across to Chapel Stair Top (vx, Y_WALL, st_top_z)!
		var st_top_z := vz + vd * 0.5 + 8.0
		p.box(Vector3((rx + vx) * 0.5, Y_WALL - 0.35, st_top_z + 1.0), Vector3(absf(vx - rx) + 3.6, 0.35, 3.4), mat_tile, 0.0, "b")
		p.railing([Vector3(rx, Y_WALL, st_top_z + 2.55), Vector3(vx, Y_WALL, st_top_z + 2.55)], mat_trim, "wall", 0.95)
		p.railing([Vector3(rx, Y_WALL, st_top_z - 0.55), Vector3(vx - m * 1.6, Y_WALL, st_top_z - 0.55)], mat_trim, "wall", 0.95)
		# Stair descending north from (vx, Y_WALL, st_top_z) down to (vx, 0.0, vz + vd * 0.5 + 0.5) (run = 7.5m!)
		p.stairs(Vector3(vx, 0.0, vz + vd * 0.5 + 0.5), Vector3(vx, Y_WALL, st_top_z), 3.0, mat_tile, {"side": mat_wall, "rail": "both", "rails": mat_trim, "kind": "wall"})

		# Chapel One-Way Shortcut Gate 2 into Inner Cloister (strictly north of Cloister Rampart Stair foot!)
		var gate_z := z_cl_n + 2.2
		var sc2 := Props.ShortcutGate.new()
		sc2.position = Vector3(m * cw, 0.0, gate_z)
		parent.add_child(sc2)
		sc2.setup("Chapel Shortcut Gate", 2.95, 3.25, PI * 0.5, Vector3(m, 0, 0))
		res["shortcut2"] = sc2
		res.shortcuts.append(sc2)

		# Chapel roof ribs, banners, braziers & benches
		for rz: float in [vz + 3.5, vz, vz - 3.5]:
			p.beam(Vector3(vx - vw * 0.48, 6.8, rz), Vector3(vx + vw * 0.48, 6.8, rz), 0.45, 0.55, mat_trim)
		_brazier(p, Vector3(vx - 2.6, 0.0, vz - 4.5), mat_iron)
		_brazier(p, Vector3(vx + 2.6, 0.0, vz - 4.5), mat_iron)
		_banner(p, theme.banner, Vector3(vx + m * (vw * 0.5 - 0.65), 2.4, vz), -m * PI * 0.5, 3.4)
		p.prop("halloween_bits/bench", Vector3(vx + m * 5.6, 0.0, vz + 2.5), PI * 0.5, 0.65)
		p.prop("halloween_bits/bench", Vector3(vx + m * 5.6, 0.0, vz - 1.5), PI * 0.5, 0.65)
		knight_pos = Vector3(vx, 0.0, vz - 0.5)
		knight_yaw = PI
		key_pos = Vector3(vx, 0.0, vz - 5.4)
		vault_spots = [
			["chapel_ramp_link", Vector3(rx, Y_WALL, st_top_z + 1.0)],
			["chapel_ramp_top", Vector3(vx, Y_WALL, st_top_z + 1.0)],
			["vault_entry", Vector3(vx, 0.0, vz + vd * 0.5 - 1.2)],
			["vault_center", Vector3(vx, 0.0, vz - 0.5)],
			["vault_key", Vector3(vx, 0.0, vz - 4.0)],
			["sc2_far", Vector3(m * (cw + 2.0), 0.0, gate_z)],
			["sc2_near", Vector3(m * (cw - 2.0), 0.0, gate_z)],
		]

	res["knight_pos"] = knight_pos
	res["knight_yaw"] = knight_yaw

	# Key Altar inside the Key Vault!
	var altar := Props.KeyAltar.new()
	altar.position = key_pos
	parent.add_child(altar)
	altar.setup()
	res["key_altar"] = altar

	# --- 9. The Great Hall (Boss Arena, Y = 0.6 nave, Y = 1.2 dais) ---
	var hall_mid_z := (z_cl_n + z_hall_n) * 0.5
	# Entry vestibule & broad ceremonial steps up into the nave
	p.box(Vector3(0.0, -0.3, z_cl_n - 0.6), Vector3(6.2, 0.3, 2.0), mat_tile, 0.0, "b")
	p.stairs(Vector3(0.0, 0.0, z_cl_n - 1.0), Vector3(0.0, Y_HALL, z_cl_n - 3.2), 5.2, mat_tile, {"side": mat_trim})
	# Main Great Hall Stone Nave Floor
	p.box(Vector3(0.0, Y_HALL - 0.35, hall_mid_z - 1.2), Vector3(hall_w * 2.0 + 1.2, 0.35, hall_d), mat_tile, 0.0, "b")
	# Royal tattered carpet runner down the center nave
	p.box(Vector3(0.0, Y_HALL - 0.01, hall_mid_z - 1.5), Vector3(3.8, 0.04, hall_d - 6.0), mat_carpet, 0.0, "b", false)
	# Stepped Throne Dais at the far north end (Y = 1.2)
	var dais_z := z_hall_n + 3.4
	p.box(Vector3(0.0, Y_HALL, dais_z), Vector3(11.0, Y_DAIS - Y_HALL, 5.4), mat_trim, 0.0, "b")
	p.stairs(Vector3(0.0, Y_HALL, dais_z + 4.0), Vector3(0.0, Y_DAIS, dais_z + 2.6), 6.2, mat_tile, {"side": mat_trim})
	# Ruined Throne Backdrop & Shrine behind Vaelen
	p.box(Vector3(0.0, Y_DAIS, z_hall_n + 1.5), Vector3(2.4, 0.6, 1.8), mat_trim, 0.0, "b")
	p.prop("halloween_bits/arch", Vector3(0.0, Y_DAIS, z_hall_n + 1.4), 0.0, 5.5)
	_banner(p, theme.banner, Vector3(0.0, Y_DAIS + 2.2, z_hall_n + 0.9), 0.0, 4.4)

	# Monumental 10.5m Clerestory Walls around Great Hall (open arched high windows let golden sun shafts flood in!)
	var hall_side_holes := []
	for k in 3:
		hall_side_holes.append({"at": 5.5 + k * ((hall_d - 11.0) / 2.0), "wide": 2.8, "high": 4.2, "sill": 4.4, "arch": true})
	p.wall(Vector3(-hall_w, 0.0, z_cl_n), Vector3(-hall_w, 0.0, z_hall_n), 10.5, 1.4, wall_look, hall_side_holes)
	p.wall(Vector3(hall_w, 0.0, z_cl_n), Vector3(hall_w, 0.0, z_hall_n), 10.5, 1.4, wall_look, hall_side_holes)
	p.wall(Vector3(-hall_w - 0.5, 0.0, z_hall_n), Vector3(hall_w + 0.5, 0.0, z_hall_n), 11.2, 1.6, wall_look, [
		{"at": hall_w + 0.5, "wide": 3.4, "high": 4.6, "sill": 4.8, "arch": true}
	])
	# Soaring stone pillars, vaulted broken roof ribs, tall house banners & flaring braziers!
	var n_bays := 3 if hall_d > 23.5 else 2
	for k in n_bays:
		var pz := lerpf(z_cl_n - 6.5, dais_z + 5.2, float(k) / float(maxi(1, n_bays - 1)))
		for side: float in [-1.0, 1.0]:
			p.pillar(Vector3(side * (hall_w - 2.6), Y_HALL, pz), 9.4, 1.25, mat_trim, 8)
			_banner(p, theme.banner, Vector3(side * (hall_w - 0.85), Y_HALL + 2.6, pz), -side * PI * 0.5, 3.8)
			var br := _brazier(p, Vector3(side * (hall_w - 4.3), Y_HALL, pz), mat_iron)
			if br:
				res.braziers_boss.append(br)
		# Partial broken stone ceiling beams (middle gap lets sky & falling ash stream in!)
		if k != 1:
			p.beam(Vector3(-hall_w, 10.1, pz), Vector3(hall_w, 10.1, pz), 0.65, 0.75, mat_trim)
		else:
			p.beam(Vector3(-hall_w, 10.1, pz), Vector3(-3.8, 10.1, pz), 0.65, 0.75, mat_trim)
			p.beam(Vector3(3.8, 10.1, pz), Vector3(hall_w, 10.1, pz), 0.65, 0.75, mat_trim)
	# Flanking corner spires on the Great Hall (visible from the very first frame at the camp fire!)
	for side: float in [-1.0, 1.0]:
		_watchtower(p, Vector3(side * (hall_w + 1.2), 0.0, z_cl_n - 1.0), 4.0, r.randf_range(14.0, 17.5), mat_wall, mat_trim, theme.banner, false)
	if seen and is_instance_valid(look_node):
		look_node.room_at(AABB(Vector3(-hall_w, 0.0, z_hall_n), Vector3(hall_w * 2.0, 10.5, hall_d)), "evening")

	res["boss_pos"] = Vector3(0.0, Y_DAIS, dais_z)
	res["boss_yaw"] = PI  # faces south toward the Great Hall Doors!

	# --- 10. Camp Fires (Outer Ridge Fire & Inner Cloister Fire) ---
	var fire1 := Props.CampFire.new()
	fire1.position = res.fire1_pos
	parent.add_child(fire1)
	fire1.setup("Outer Ridge Fire", true)
	res["fire1"] = fire1
	res.fires.append(fire1)

	var fire2 := Props.CampFire.new()
	fire2.position = res.fire2_pos
	parent.add_child(fire2)
	fire2.setup("Inner Cloister Fire", false)
	res["fire2"] = fire2
	res.fires.append(fire2)

	# --- 11. Foe Spawn Roster (Every archetype from the brief, scaled by Yard.hard!) ---
	var hard := Yard.hard
	# Outer approach guard (Spearman ahead of the gate / breach)
	res.foe_spawns.append({"role": "spearman", "pos": Vector3(m * 2.5, 0.0, 14.2), "yaw": PI, "cfg": {"does": "patrol", "path": [Vector3(m * 3.5, 0.0, 14.5), Vector3(-m * 2.5, 0.0, 14.0)]}})
	# Pack of Ash Hounds prowling the Courtyard (2 on easy, 3 on medium/hard)
	var n_hounds := 2 if hard < 0.45 else 3
	for i in n_hounds:
		var ang := i * 2.1 + 0.5
		res.foe_spawns.append({"role": "ash_hound", "pos": Vector3(-m * (cw * 0.45) + cos(ang) * 1.6, 0.0, cy_mid_z + 2.2 + sin(ang) * 1.6), "yaw": PI})
	# Courtyard Hollow Spearman
	res.foe_spawns.append({"role": "spearman", "pos": Vector3(m * 4.5, 0.0, cy_mid_z - 1.5), "yaw": PI})
	# Courtyard Shield Bearer guarding the Inner Archway!
	res.foe_spawns.append({"role": "shield_bearer", "pos": Vector3(0.0, 0.0, z_cy_n + 3.2), "yaw": PI})
	# Wall Archers on the Rampart Battlements overlooking approach & courtyard!
	res.foe_spawns.append({"role": "wall_archer", "pos": Vector3(m * 1.2, Y_WALL, z_outer - 0.3), "yaw": PI})
	if hard >= 0.2:
		res.foe_spawns.append({"role": "wall_archer", "pos": Vector3(rx, Y_WALL, cy_mid_z), "yaw": m * PI * 0.5})
	# Rampart Spear Guard on upper wall
	if hard >= 0.35:
		res.foe_spawns.append({"role": "spearman", "pos": Vector3(rx, Y_WALL, z_cy_n + 2.5), "yaw": PI})
	# Fat Hammer Brute lurking around the blind corner in the Sunken Cellar!
	res.foe_spawns.append({"role": "hammer_brute", "pos": Vector3(alc_x + m * 0.5, Y_CELL, alc_z + 1.2), "yaw": -m * PI * 0.5})
	# Extra Cellar Spearman on harder settings
	if hard >= 0.5:
		res.foe_spawns.append({"role": "spearman", "pos": Vector3(cx, Y_CELL, cy_mid_z - 3.5), "yaw": PI})
	# Inner Cloister Guard (Shield Bearer or Spearman on higher hard)
	if hard >= 0.4:
		res.foe_spawns.append({"role": "spearman", "pos": Vector3(m * 3.8, 0.0, cl_mid_z), "yaw": PI})

	# --- 12. Truthful Teacher Spot & Road Graph ---
	# Outer Approach
	p.spot("spawn", Vector3(bend, 0.0, z_spawn), 1.6)
	p.spot("fire1", Vector3(bend, 0.0, z_fire1 + 1.8), 1.8)
	p.spot("approach_mid", Vector3(bend * 0.5, 0.0, 18.4), 2.0)
	p.spot("gate_s", Vector3(0.0, 0.0, 11.4), 1.8)
	p.spot("gate_n", Vector3(0.0, 0.0, 6.2), 1.8)
	p.road("spawn", "fire1")
	p.road("fire1", "approach_mid")
	p.road("approach_mid", "gate_s")
	p.road("gate_s", "gate_n", "door", func(): return main_gate.is_open)

	# Postern Shortcut 1
	p.spot("sc1_s", Vector3(postern_x, 0.0, 11.4), 1.6)
	p.spot("sc1_n", Vector3(postern_x, 0.0, 6.2), 1.6)
	p.road("approach_mid", "sc1_s")
	p.road("gate_s", "sc1_s")
	p.road("sc1_s", "sc1_n", "door", func(): return sc1.is_open)
	p.road("sc1_n", "gate_n")

	# Courtyard (routing cleanly around both flanks of central monument!)
	p.spot("cy_ramp", Vector3(m * 5.0, 0.0, cy_mid_z), 2.2)
	p.spot("cy_cell", Vector3(-m * 5.0, 0.0, cy_mid_z), 2.2)
	p.spot("cy_arch_s", Vector3(0.0, 0.0, z_cy_n + 2.6), 2.0)
	p.road("gate_n", "cy_ramp")
	p.road("gate_n", "cy_cell")
	p.road("sc1_n", "cy_cell")
	p.road("cy_ramp", "cy_arch_s")
	p.road("cy_cell", "cy_arch_s")

	# Route 2: Ramparts (square front approach via ramp_pre so nobody clips the stair side!)
	p.spot("ramp_pre", Vector3(m * (cw - 0.5), 0.0, 18.8), 1.8)
	p.spot("ramp_foot", Vector3(rx, 0.0, 18.8), 1.8)
	p.spot("ramp_se", Vector3(rx, Y_WALL, 9.2), 1.8)
	p.spot("ramp_gate", Vector3(0.0, Y_WALL, z_outer - 0.4), 1.6)
	p.spot("ramp_mid", Vector3(rx, Y_WALL, cy_mid_z), 1.8)
	p.spot("ramp_ne", Vector3(rx, Y_WALL, z_cy_n), 1.8)
	p.spot("cl_ramp_top", Vector3(cl_ramp_x, Y_WALL, z_cy_n - 1.2), 1.6)
	p.spot("cl_ramp_foot", Vector3(cl_ramp_x, 0.0, z_cy_n - 9.6), 1.8)
	p.road("approach_mid", "ramp_pre")
	p.road("ramp_pre", "ramp_foot")
	p.road("ramp_foot", "ramp_se")
	p.road("ramp_se", "ramp_gate")
	p.road("ramp_se", "ramp_mid")
	p.road("ramp_mid", "ramp_ne")
	if key_variant != 1:
		p.road("ramp_ne", "cl_ramp_top")
	p.road("cl_ramp_top", "cl_ramp_foot")

	# Route 3: Sunken Cellars
	p.spot("cell_pre", Vector3(-m * (cw - 0.5), 0.0, 18.4), 1.8)
	p.spot("cell_top", Vector3(cx, 0.0, 18.2), 1.8)
	p.spot("cell_s", Vector3(cx, Y_CELL, 7.6), 1.8)
	p.spot("cell_mid", Vector3(cx, Y_CELL, cy_mid_z - 1.0), 1.8)
	p.spot("cell_alc", Vector3(alc_x + m * 0.8, Y_CELL, alc_z), 2.0)
	p.spot("cell_n", Vector3(cx, Y_CELL, z_cy_n + 4.4), 1.8)
	p.spot("cl_cell_top", Vector3(-m * (cw - 2.0), 0.0, z_cy_n - 5.6), 1.8)
	p.road("approach_mid", "cell_pre")
	p.road("sc1_s", "cell_pre")
	p.road("cell_pre", "cell_top")
	p.road("cell_top", "cell_s")
	p.road("cell_s", "cell_mid")
	p.road("cell_mid", "cell_alc")
	p.road("cell_mid", "cell_n")
	p.road("cell_n", "cl_cell_top")

	# Inner Cloister & Great Hall Threshold
	p.spot("cloister_s", Vector3(0.0, 0.0, z_cy_n - 2.4), 2.2)
	p.spot("cloister_mid", Vector3(0.0, 0.0, cl_mid_z), 2.4)
	p.spot("fire2", Vector3(res.fire2_pos.x + m * 1.8, 0.0, res.fire2_pos.z), 1.8)
	p.spot("hall_s", Vector3(0.0, 0.0, z_cl_n + 2.4), 2.0)
	p.road("cy_arch_s", "cloister_s")
	p.road("cloister_s", "cloister_mid")
	p.road("cl_ramp_foot", "cloister_mid")
	p.road("cl_cell_top", "cloister_mid")
	p.road("cl_cell_top", "fire2")
	p.road("cloister_mid", "fire2")
	p.road("cloister_mid", "hall_s")

	# Key Vault spots & roads per variant
	for vs in vault_spots:
		p.spot(vs[0], vs[1], 1.8)
	if key_variant == 0:
		var sc2_ref = res.shortcut2
		p.road("cell_n", "vault_gal")
		p.road("vault_gal", "vault_entry")
		p.road("vault_entry", "vault_center")
		p.road("vault_center", "vault_key")
		p.road("vault_center", "vault_door_in")
		p.road("vault_key", "vault_door_in")
		p.road("vault_door_in", "vault_stair_foot")
		p.road("vault_stair_foot", "sc2_far")
		p.road("sc2_far", "sc2_near", "door", func(): return sc2_ref.is_open)
		p.road("sc2_near", "cloister_mid")
		p.road("sc2_near", "hall_s")
	elif key_variant == 1:
		var sc2_ref = res.shortcut2
		p.road("ramp_ne", "sc2_far")
		p.road("sc2_far", "sc2_near", "door", func(): return sc2_ref.is_open)
		p.road("sc2_near", "cl_ramp_top")
		p.road("ramp_ne", "vault_bridge")
		p.road("vault_bridge", "vault_mid")
		p.road("vault_mid", "vault_center")
		p.road("vault_center", "vault_key")
	else:
		var sc2_ref = res.shortcut2
		p.road("ramp_mid", "chapel_ramp_link")
		p.road("ramp_ne", "chapel_ramp_link")
		p.road("chapel_ramp_link", "chapel_ramp_top")
		p.road("chapel_ramp_top", "vault_entry")
		p.road("vault_entry", "vault_center")
		p.road("vault_center", "vault_key")
		p.road("vault_center", "sc2_far")
		p.road("sc2_far", "sc2_near", "door", func(): return sc2_ref.is_open)
		p.road("sc2_near", "cloister_mid")
		p.road("sc2_near", "hall_s")

	# Great Hall Arena Spots
	p.spot("hall_entry", Vector3(0.0, Y_HALL, z_cl_n - 4.2), 2.4)
	p.spot("hall_mid", Vector3(0.0, Y_HALL, hall_mid_z), 3.0)
	p.spot("hall_dais", Vector3(0.0, Y_DAIS, dais_z + 1.0), 2.6)
	p.road("hall_s", "hall_entry", "door", func(): return hall_doors.is_open)
	p.road("hall_entry", "hall_mid")
	p.road("hall_mid", "hall_dais")

	# Commit all chunked meshes, StaticBody3D colliders, props, lamps & Yard spots/roads!
	p.done(true)
	res["place"] = p
	return res


static func _flatten_rect(land, x0: float, x1: float, z0: float, z1: float, h: float, edge: float) -> void:
	for j in land.nz:
		var wz: float = j * land.step - land.deep * 0.5
		if wz < z0 - edge or wz > z1 + edge:
			continue
		var dz := maxf(0.0, maxf(z0 - wz, wz - z1))
		for i in land.nx:
			var wx: float = i * land.step - land.wide * 0.5
			if wx < x0 - edge or wx > x1 + edge:
				continue
			var dx := maxf(0.0, maxf(x0 - wx, wx - x1))
			var d := Vector2(dx, dz).length()
			var k := smoothstep(edge, 0.0, d)
			if k > 0.0:
				var id: int = j * land.nx + i
				land.ys[id] = lerpf(land.ys[id], h, k)


static func _disc_slab(p, center: Vector3, radius: float, thick: float, mat: Material, sides := 12) -> void:
	p.turned(center, [[radius, 0.0], [radius, thick]], mat, sides, true, true)


static func _merlons(p, a: Vector3, b: Vector3, mat: Material, spacing := 2.2) -> void:
	var d := b - a
	var flat := Vector2(d.x, d.z).length()
	if flat < 0.5:
		return
	var yaw := atan2(d.x, d.z)
	# Continuous waist-high parapet
	p.box((a + b) * 0.5, Vector3(0.55, 0.95, flat), mat, yaw, "b")
	# Stone merlons rising above the parapet
	var n := maxi(2, int(flat / spacing))
	for i in n:
		var t := (float(i) + 0.5) / float(n)
		var pos := a.lerp(b, t) + Vector3(0, 0.95, 0)
		p.box(pos, Vector3(0.62, 0.72, spacing * 0.48), mat, yaw, "b")


static func _watchtower(p, base: Vector3, size: float, height: float, mat_wall: Material, mat_trim: Material, banner_color: String, with_torch: bool) -> void:
	p.box(base + Vector3(0, -0.3, 0), Vector3(size, height + 0.3, size), mat_wall, 0.0, "b")
	# Stone cornice crown
	p.box(base + Vector3(0, height - 0.3, 0), Vector3(size + 0.5, 0.55, size + 0.5), mat_trim, 0.0, "b", false)
	# Corner crenellations
	var h := size * 0.5
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			p.box(base + Vector3(sx * (h - 0.15), height + 0.25, sz * (h - 0.15)), Vector3(0.85, 0.95, 0.85), mat_trim, 0.0, "b", false)
	if with_torch:
		p.torch(base + Vector3(0, 3.0, h + 0.05), Vector3(0, 0, 1))
	_banner(p, banner_color, base + Vector3(0, height - 3.6, h + 0.08), 0.0, 3.1)


static func _banner(p, color: String, at: Vector3, yaw: float, tall: float) -> void:
	p.prop("dungeon_remastered/banner_patterna_" + color, at, yaw, tall, "none")


static func _brazier(p, at: Vector3, mat_iron: Material) -> Node3D:
	p.turned(at, [[0.38, 0.0], [0.22, 0.2], [0.16, 0.95], [0.46, 1.25], [0.42, 1.42]], mat_iron, 8, true, true)
	p.flame(at + Vector3(0, 1.38, 0), 0.85)
	p.lamp(at + Vector3(0, 1.9, 0), Color(1.0, 0.55, 0.20), 2.8, 12.5)
	return null


static func _carpet_mat(banner_color: String) -> StandardMaterial3D:
	var m := Lib.surface("fabric/quatrefoil_jacquard_fabric_diff", null, 2.2)
	m = m.duplicate()
	var tints := {
		"red": Color(1.0, 0.92, 0.88),
		"yellow": Color(1.0, 0.85, 0.48),
		"blue": Color(0.55, 0.68, 1.0),
		"brown": Color(0.88, 0.70, 0.50),
	}
	m.albedo_color = tints.get(banner_color, Color(1.0, 0.92, 0.88))
	m.roughness = 0.85
	return m
