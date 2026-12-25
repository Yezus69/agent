extends RefCounted

const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")
const Look := preload("res://kit/look.gd")
const Tasks := preload("res://play/bell_harbour/tasks.gd")

const PALETTES := [
	{"name": "Aegean Cobalt", "wall": "plaster #f4efe4", "wall2": "plaster #e9e0d0", "roof": "roof tiles *#c85c3a", "trim": "plaster #2b68a8", "awning1": "#2464a8", "awning2": "#d86438", "parasol": "mixed_bag_1/umbrella_yellow", "land": "green"},
	{"name": "Amalfi Ochre", "wall": "plaster #edd3a6", "wall2": "plaster #f4e6cc", "roof": "roof tiles *#a8422a", "trim": "plaster #3a7648", "awning1": "#3a7a4a", "awning2": "#d68c2e", "parasol": "mixed_bag_1/umbrella_pink", "land": "autumn"},
	{"name": "Adriatic Coral", "wall": "plaster #f2e1d4", "wall2": "plaster #e7d5c6", "roof": "roof tiles *#486684", "trim": "plaster #b83a34", "awning1": "#c03832", "awning2": "#2a7c88", "parasol": "mixed_bag_1/umbrella_blue", "land": "green"},
	{"name": "Breton Amber", "wall": "plaster #e2d5be", "wall2": "plaster #f0e6d6", "roof": "roof tiles *#c4862e", "trim": "plaster #2a6e76", "awning1": "#2c7278", "awning2": "#c87828", "parasol": "mixed_bag_1/umbrella_green", "land": "autumn"},
]


static func build_hub(parent: Node3D, r: RandomNumberGenerator, realm_list: Array, callbacks: Dictionary) -> Dictionary:
	var root := Node3D.new()
	root.name = "Hub_PortCarillon"
	parent.add_child(root)

	var pal: Dictionary = PALETTES[r.randi() % PALETTES.size()]
	var fx := 1.0 if r.randf() < 0.5 else -1.0
	var bay_shift := r.randf_range(-2.2, 2.2)
	var pier_extra := r.randf_range(0.0, 3.5)

	var p := Place.new()
	root.add_child(p)
	p.start(r, {"style": "painted", "theme": ["medieval", "coastal"]})

	var quay_y := 1.6
	var upper_y := 4.6
	var canal_half := 3.6
	var lh_x := fx * 36.0
	var lh_z := -22.0
	var lh_base_y := 2.0

	# ---- Sculpted Bay & Coastal Hillside Terrain ----
	var hill_noise := FastNoiseLite.new()
	hill_noise.seed = r.randi() % 100000
	hill_noise.frequency = 0.024
	var isle_x := fx * 5.5 + bay_shift
	var isle_z := 34.0
	var skerry_x := fx * -25.0
	var skerry_z := 31.0

	var land = Place.Land.new(p, {
		"wide": 144.0,
		"deep": 144.0,
		"step": 3.0,
		"height": func(x: float, z: float) -> float:
			var d_isle := Vector2(x - isle_x, z - isle_z).length()
			if d_isle < 16.5:
				var k := smoothstep(16.5, 5.5, d_isle)
				return lerpf(-3.2, 1.25 + 0.35 * smoothstep(5.5, 1.0, d_isle), k)
			var d_sk := Vector2(x - skerry_x, z - skerry_z).length()
			if d_sk < 9.5:
				var k2 := smoothstep(9.5, 4.5, d_sk)
				return lerpf(-3.8, 2.9, k2)
			var d_lh := Vector2(x - lh_x, z - lh_z).length()
			if d_lh < 14.5:
				return lerpf(-3.2, lh_base_y - 0.15, smoothstep(14.5, 8.8, d_lh))
			if absf(x) < canal_half + 1.5 and z > -24.5 and z < 6.0:
				return -2.4
			if z > 1.5:
				var rim := smoothstep(46.0, 70.0, absf(x)) * 12.0
				return -3.9 + rim + hill_noise.get_noise_2d(x, z) * 0.85
			var back := smoothstep(-24.0, -32.0, z) * (upper_y - quay_y)
			var far_hills := smoothstep(-44.0, -70.0, z) * (13.0 + 7.0 * hill_noise.get_noise_2d(x, z))
			var side_hills := smoothstep(38.0, 64.0, absf(x)) * 11.0
			return quay_y - 0.12 + back + far_hills + side_hills
	})
	land.sea(0.0)
	land.claim(0.0, -18.0, 44.0)
	land.claim(lh_x, lh_z, 15.5)
	land.claim(isle_x, isle_z, 12.5)
	land.raise(pal.land)

	# ---- Quay Masonry, Canal Walls & Terraces ----
	for side: float in [-1.0, 1.0]:
		var qx: float = side * (canal_half + 17.5)
		p.box(Vector3(qx, -4.0, -10.5), Vector3(35.0, 4.0 + quay_y, 24.0), "castle wall", 0.0, "bt")
		p.box(Vector3(qx, quay_y - 0.06, -10.5), Vector3(35.2, 0.08, 24.2), "cobblestones", 0.0, "b")
		p.box(Vector3(qx, quay_y - 0.25, 1.65), Vector3(35.4, 0.32, 0.75), "granite", 0.0, "b")
		p.box(Vector3(side * (canal_half + 0.35), quay_y - 0.25, -10.5), Vector3(0.75, 0.32, 24.2), "granite", 0.0, "b")
		# Mooring bollards along sea-wall
		for bi in 4:
			var bx: float = side * (7.0 + bi * 7.5)
			p.turned(Vector3(bx, quay_y, 1.0), [[0.2, 0.0], [0.16, 0.32], [0.24, 0.44], [0.22, 0.54]], "rusty metal", 8, true)
	# Canal north head wall + canal water-escape stair so swimmers can always climb back onto the quay!
	p.box(Vector3(0, -3.0, -23.0), Vector3(canal_half * 2.0 + 2.0, 3.0 + quay_y, 2.4), "castle wall", 0.0, "b")
	p.stairs(Vector3(-canal_half + 1.3, -1.05, -10.5), Vector3(-canal_half - 0.4, quay_y, -10.5), 2.6, "stone tiles")
	p.stairs(Vector3(canal_half - 1.3, -1.05, -10.5), Vector3(canal_half + 0.4, quay_y, -10.5), 2.6, "stone tiles")

	# Upper terraced town retaining wall & decorative stone piazza
	p.box(Vector3(0, 0.0, -34.0), Vector3(64.0, upper_y, 20.0), "castle wall", 0.0, "bt")
	p.box(Vector3(0, upper_y - 0.06, -34.0), Vector3(64.2, 0.08, 20.2), "stone tiles", 0.0, "b")
	# Paved piazza inlay & flower borders in Upper Square
	p.box(Vector3(0, upper_y - 0.03, -31.5), Vector3(14.0, 0.06, 8.0), "cobblestones", 0.0, "b", false)
	p.railing([Vector3(-30, upper_y, -24.2), Vector3(-16, upper_y, -24.2)], pal.wall, "wall", 0.78)
	p.railing([Vector3(-8, upper_y, -24.2), Vector3(8, upper_y, -24.2)], pal.wall, "wall", 0.78)
	p.railing([Vector3(16, upper_y, -24.2), Vector3(30, upper_y, -24.2)], pal.wall, "wall", 0.78)
	# Flower planter boxes along Upper Square balustrade
	for px in [-22.0, -5.0, 5.0, 22.0]:
		p.box(Vector3(px, upper_y, -24.8), Vector3(2.2, 0.48, 0.8), "sandstone blocks wall", 0.0, "b")
		p.prop("stylized_nature_megakit/flower_3_group", Vector3(px, upper_y + 0.46, -24.8), r.randf() * TAU, 0.6, "none")

	# Grand stone staircases up to Upper Square (west & east)
	for sx: float in [-12.0, 12.0]:
		p.stairs(Vector3(sx, quay_y, -19.2), Vector3(sx, upper_y, -24.1), 4.4, "stone tiles", {"side": "castle wall", "rail": "both", "rails": "old wood planks"})

	# Two Arched Stone Canal Bridges
	p.bridge(Vector3(-canal_half - 0.5, quay_y + 0.02, -4.5), Vector3(canal_half + 0.5, quay_y + 0.02, -4.5), 3.6, "stone", "sandstone blocks wall", 2.2)
	p.bridge(Vector3(-canal_half - 0.5, quay_y + 0.02, -16.0), Vector3(canal_half + 0.5, quay_y + 0.02, -16.0), 3.6, "stone", "sandstone blocks wall", 2.2)

	# ---- Core Hub Spot Graph ----
	var s_start: String = p.spot("hub_start", Vector3(fx * -9.0, quay_y + 0.04, -4.5), 1.8)
	var s_br1_w: String = p.spot("bridge1_w", Vector3(-canal_half - 2.0, quay_y + 0.04, -4.5), 1.4)
	var s_br1_e: String = p.spot("bridge1_e", Vector3(canal_half + 2.0, quay_y + 0.04, -4.5), 1.4)
	var s_br2_w: String = p.spot("bridge2_w", Vector3(-canal_half - 2.0, quay_y + 0.04, -16.0), 1.4)
	var s_br2_e: String = p.spot("bridge2_e", Vector3(canal_half + 2.0, quay_y + 0.04, -16.0), 1.4)
	p.road(s_br1_w, s_br1_e)
	p.road(s_br2_w, s_br2_e)
	p.road(s_br1_w, s_br2_w)
	p.road(s_br1_e, s_br2_e)

	var s_mkt_mid: String = p.spot("market_mid", Vector3(fx * -14.0, quay_y + 0.04, -13.5), 2.2)
	var s_mkt_quay: String = p.spot("market_quay", Vector3(fx * -16.0, quay_y + 0.04, -3.5), 1.8)
	var s_mkt_west: String = p.spot("market_west", Vector3(fx * -22.5, quay_y + 0.04, -16.5), 1.8)
	var s_prom_mid: String = p.spot("prom_mid", Vector3(fx * 13.5, quay_y + 0.04, -15.5), 2.2)
	var s_prom_quay: String = p.spot("prom_quay", Vector3(fx * 15.0, quay_y + 0.04, -3.5), 1.8)
	p.road(s_start, s_br1_w if fx > 0 else s_br1_e)
	p.road(s_start, s_mkt_mid)
	p.road(s_mkt_mid, s_br2_w if fx > 0 else s_br2_e)
	p.road(s_mkt_mid, s_mkt_quay)
	p.road(s_mkt_mid, s_mkt_west)
	p.road(s_mkt_quay, s_start)
	p.road(s_prom_mid, s_br1_e if fx > 0 else s_br1_w)
	p.road(s_prom_mid, s_br2_e if fx > 0 else s_br2_w)
	p.road(s_prom_mid, s_prom_quay)
	p.road(s_prom_quay, s_br1_e if fx > 0 else s_br1_w)

	var s_st_w_f: String = p.spot("stair_w_foot", Vector3(-12.0, quay_y + 0.04, -18.2), 1.4)
	var s_st_w_h: String = p.spot("stair_w_head", Vector3(-12.0, upper_y + 0.04, -25.2), 1.4)
	var s_st_e_f: String = p.spot("stair_e_foot", Vector3(12.0, quay_y + 0.04, -18.2), 1.4)
	var s_st_e_h: String = p.spot("stair_e_head", Vector3(12.0, upper_y + 0.04, -25.2), 1.4)
	var s_up_mid: String = p.spot("upper_mid", Vector3(0.0, upper_y + 0.04, -29.0), 2.2)
	var s_up_w: String = p.spot("upper_west", Vector3(fx * -16.0, upper_y + 0.04, -31.5), 2.0)
	var s_up_e: String = p.spot("upper_east", Vector3(fx * 16.0, upper_y + 0.04, -31.5), 2.0)
	p.road(s_st_w_f, s_st_w_h)
	p.road(s_st_e_f, s_st_e_h)
	p.road(s_mkt_mid, s_st_w_f if fx > 0 else s_st_e_f)
	p.road(s_prom_mid, s_st_e_f if fx > 0 else s_st_w_f)
	p.road(s_st_w_h, s_up_mid)
	p.road(s_st_e_h, s_up_mid)
	p.road(s_st_w_h, s_up_w if fx > 0 else s_up_e)
	p.road(s_st_e_h, s_up_e if fx > 0 else s_up_w)
	p.road(s_up_mid, s_up_w)
	p.road(s_up_mid, s_up_e)

	# ---- 3 Wide Timber Piers (with water-escape steps!) + Bay Raft + Outer Island ----
	var pier_y := 1.05
	var p1_x := fx * -18.0
	var p1_len := 17.0 + pier_extra
	_build_pier(p, p1_x, pier_y, quay_y, p1_len, fx)
	var s_p1_top: String = p.spot("pier1_top", Vector3(p1_x, quay_y + 0.04, 0.2), 1.5)
	var s_p1_mid: String = p.spot("pier1_mid", Vector3(p1_x, pier_y + 0.04, 8.5), 1.6)
	var s_p1_end: String = p.spot("pier1_end", Vector3(p1_x, pier_y + 0.04, p1_len - 0.5), 1.6)
	var s_p1_water: String = p.spot("pier1_water", Vector3(p1_x + fx * 3.6, -0.2, 8.5), 2.0)
	p.road(s_mkt_quay, s_p1_top)
	p.road(s_p1_top, s_p1_mid)
	p.road(s_p1_mid, s_p1_end)
	p.road(s_p1_water, s_p1_mid, "swim")
	p.prop("ship/pirate_ship_1_259aa716", Vector3(p1_x - fx * 7.2, -0.4, p1_len * 0.72), 0.0, 12.0, "box")

	# Pier 2: Central Raft Pier
	var p2_x := isle_x
	var p2_len := 12.0
	_build_pier(p, p2_x, pier_y, quay_y, p2_len, -fx)
	var s_p2_top: String = p.spot("pier2_top", Vector3(p2_x, quay_y + 0.04, 0.2), 1.5)
	var s_p2_end: String = p.spot("pier2_end", Vector3(p2_x, pier_y + 0.04, p2_len + 1.0), 1.6)
	p.road(s_br1_e if p2_x > 0 else s_br1_w, s_p2_top)
	p.road(s_p2_top, s_p2_end)

	# Moving Wooden Bay Raft
	var raft_start := Vector3(p2_x, 0.45, p2_len + 4.2)
	var raft_end := Vector3(isle_x, 0.45, isle_z - 9.8)
	var bay_raft := Items.platform(root, raft_start, {
		"name": "bay raft",
		"track": [Vector3.ZERO, raft_end - raft_start],
		"speed": 3.5,
		"wait": 1.6,
		"size": Vector3(3.6, 0.36, 3.8),
		"look": "wood",
	})
	# Outer Bay Island landing dock + gentle water steps
	p.box(Vector3(isle_x, 0.35, isle_z - 8.2), Vector3(4.6, 0.75, 4.4), "old wood planks")
	p.stairs(Vector3(isle_x - 4.2, -1.1, isle_z - 7.8), Vector3(isle_x - 2.0, 1.1, isle_z - 7.8), 2.8, "old wood planks")
	p.stairs(Vector3(isle_x + 4.2, -1.1, isle_z - 7.8), Vector3(isle_x + 2.0, 1.1, isle_z - 7.8), 2.8, "old wood planks")
	var s_isle_dock: String = p.spot("bay_isle_dock", Vector3(isle_x, 1.15, isle_z - 7.5), 1.8)
	var s_isle_mid: String = p.spot("bay_isle_mid", Vector3(isle_x, 1.55, isle_z), 2.2)
	p.road(s_p2_end, s_isle_dock, "ride")
	p.road(s_isle_dock, s_isle_mid)
	p.prop("ultimate_stylized_nature/palmtree_1", Vector3(isle_x - 4.2, 0.9, isle_z + 2.5), 0.7, 6.2, "trunk")
	p.prop("ultimate_stylized_nature/palmtree_2", Vector3(isle_x + 4.0, 0.9, isle_z + 3.2), 2.2, 5.8, "trunk")
	p.prop("ultimate_stylized_nature/palmtree_3", Vector3(skerry_x, 2.3, skerry_z), 1.1, 6.5, "trunk")
	# Underwater Stone Arch in the bay
	var arch_pos := Vector3(p2_x - fx * 6.5, -2.5, 22.5)
	p.pillar(arch_pos + Vector3(-2.4, 0, 0), 2.6, 0.9, "sandstone blocks wall", 8)
	p.pillar(arch_pos + Vector3(2.4, 0, 0), 2.6, 0.9, "sandstone blocks wall", 8)
	p.beam(arch_pos + Vector3(-2.6, 2.5, 0), arch_pos + Vector3(2.6, 2.5, 0), 1.0, 0.6, "sandstone blocks wall", true)
	var s_bay_swim: String = p.spot("bay_dive", Vector3(arch_pos.x, -0.6, arch_pos.z), 2.5)
	p.road(s_p2_end, s_bay_swim, "swim")
	p.road(s_bay_swim, s_isle_dock, "swim")
	p.road(s_p1_water, s_bay_swim, "swim")

	# Pier 3: Lighthouse Promenade Pier
	var p3_x := fx * 20.0
	_build_pier(p, p3_x, pier_y, quay_y, 12.5, -fx)
	p.prop("boat/small_wooden_boat_b6d5e398", Vector3(p3_x + fx * 3.8, -0.1, 8.5), 0.15, 1.35, "box")
	p.prop("boat/small_boat_64629529", Vector3(-canal_half + 1.5, -0.1, -9.0), 0.05, 1.1, "box")

	# ---- Climbable Coastal Townhouses (Pitched Terracotta Gables + Rooftop Terraces + Striped Awnings!) ----
	var houses := []
	var h_specs := [
		{"at": Vector3(fx * -28.0, quay_y, -8.0), "w": 8.0, "d": 9.0, "h": 4.2, "wall": pal.wall, "awn": pal.awning1, "name": "roof_w1"},
		{"at": Vector3(fx * -16.0, upper_y, -39.5), "w": 9.5, "d": 8.0, "h": 4.0, "wall": pal.wall2, "awn": pal.awning2, "name": "roof_up_w"},
		{"at": Vector3(fx * 16.0, upper_y, -39.5), "w": 9.5, "d": 8.0, "h": 4.0, "wall": pal.wall, "awn": pal.awning1, "name": "roof_up_e"},
		{"at": Vector3(fx * 27.5, quay_y, -8.0), "w": 8.0, "d": 8.5, "h": 4.2, "wall": pal.wall2, "awn": pal.awning2, "name": "roof_e1"},
		{"at": Vector3(fx * -7.5, upper_y, -39.5), "w": 6.4, "d": 7.5, "h": 3.8, "wall": pal.wall, "awn": pal.awning1, "name": "roof_mid_w"},
		{"at": Vector3(fx * 7.5, upper_y, -39.5), "w": 6.4, "d": 7.5, "h": 3.8, "wall": pal.wall2, "awn": pal.awning2, "name": "roof_mid_e"},
	]
	for hs in h_specs:
		var roof_y: float = _build_townhouse(p, hs.at, hs.w, hs.d, hs.h, hs.wall, pal.roof, pal.trim, hs.awn, r)
		var rspot: String = p.spot(hs.name, Vector3(hs.at.x, roof_y + 0.05, hs.at.z), 2.2)
		houses.append({"spec": hs, "roof_y": roof_y, "spot": rspot, "pos": Vector3(hs.at.x, roof_y + 0.05, hs.at.z)})

	var r_w1: Dictionary = houses[0]
	var r_up_w: Dictionary = houses[1]
	var r_up_e: Dictionary = houses[2]
	var r_e1: Dictionary = houses[3]
	var r_mw: Dictionary = houses[4]
	var r_me: Dictionary = houses[5]

	var st_rw1_foot := Vector3(r_w1.spec.at.x + fx * 5.2, quay_y, r_w1.spec.at.z + 3.2)
	var st_rw1_head := Vector3(r_w1.spec.at.x + fx * 4.2, r_w1.roof_y, r_w1.spec.at.z - 2.6)
	p.stairs(st_rw1_foot, st_rw1_head, 2.0, "stone tiles", {"side": pal.wall, "rail": "right"})
	var s_rw1_f: String = p.spot("rw1_foot", st_rw1_foot + Vector3(0, 0, 1.0), 1.3)
	p.road(s_mkt_quay, s_rw1_f)
	p.road(s_rw1_f, r_w1.spot)

	p.stairs(Vector3(r_up_w.spec.at.x, upper_y, r_up_w.spec.at.z + 6.4), Vector3(r_up_w.spec.at.x, r_up_w.roof_y, r_up_w.spec.at.z + 3.9), 2.4, "stone tiles", {"side": pal.wall, "rail": "both"})
	p.road(s_up_w, r_up_w.spot)
	p.stairs(Vector3(r_up_e.spec.at.x, upper_y, r_up_e.spec.at.z + 6.4), Vector3(r_up_e.spec.at.x, r_up_e.roof_y, r_up_e.spec.at.z + 3.9), 2.4, "stone tiles", {"side": pal.wall, "rail": "both"})
	p.road(s_up_e, r_up_e.spot)

	var wj_y: float = r_up_w.roof_y
	p.box(Vector3(fx * -11.5, wj_y - 0.12, -39.5), Vector3(2.8, 0.25, 3.0), "old wood planks")
	p.box(Vector3(fx * 11.5, wj_y - 0.12, -39.5), Vector3(2.8, 0.25, 3.0), "old wood planks")
	p.road(r_up_w.spot, r_mw.spot)
	p.road(r_up_e.spot, r_me.spot)

	# Rooftop Tightropes ("narrow way")
	_build_tightrope(p, Vector3(r_mw.spec.at.x + fx * 3.1, r_mw.roof_y - 0.05, -39.5), Vector3(r_me.spec.at.x - fx * 3.1, r_me.roof_y - 0.05, -39.5))
	p.road(r_mw.spot, r_me.spot, "walk")
	_build_tightrope(p, Vector3(r_up_w.spec.at.x - fx * 4.5, r_up_w.roof_y - 0.05, -36.0), Vector3(r_w1.spec.at.x, r_w1.roof_y - 0.05, -12.2))
	var s_rope_mid: String = p.spot("rope_w_mid", Vector3((r_up_w.spec.at.x - fx * 4.5 + r_w1.spec.at.x) * 0.5, (r_up_w.roof_y + r_w1.roof_y) * 0.5 + 0.05, -24.1), 1.2)
	p.road(r_up_w.spot, s_rope_mid)
	p.road(s_rope_mid, r_w1.spot)

	p.stairs(Vector3(r_e1.spec.at.x - fx * 5.2, quay_y, r_e1.spec.at.z + 2.8), Vector3(r_e1.spec.at.x - fx * 4.2, r_e1.roof_y, r_e1.spec.at.z - 2.4), 2.0, "stone tiles", {"side": pal.wall2, "rail": "left"})
	p.road(s_prom_quay, r_e1.spot)

	# ---- Market Square: Stalls, Bunting, Cafe Umbrellas, Poster Arch ----
	var mkt_x := fx * -15.0
	p.prop("fantasy_props_megakit/stall_empty", Vector3(mkt_x - fx * 4.2, quay_y, -9.2), PI * 0.25 * fx, 2.5, "box")
	p.prop("fantasy_props_megakit/stall_cart_empty", Vector3(mkt_x + fx * 3.8, quay_y, -9.8), -PI * 0.3 * fx, 2.4, "box")
	p.prop("fantasy_props_megakit/stall_empty", Vector3(mkt_x - fx * 2.5, quay_y, -19.8), PI, 2.5, "box")
	# Seaside cafe terrace umbrellas along Promenade (lightweight toon parasols!)
	p.prop("mixed_bag_1/umbrella_blue", Vector3(fx * 9.5, quay_y + 1.05, -2.5), 0.2, 2.0, "none")
	p.prop("mixed_bag_1/umbrella_pink", Vector3(fx * 17.5, quay_y + 1.05, -2.2), 1.1, 2.0, "none")
	# Festive canal overhead bunting lines with triangular pennants
	for i in 4:
		var z_b := -6.5 - i * 3.6
		p.beam(Vector3(-canal_half - 1.2, quay_y + 4.3, z_b), Vector3(canal_half + 1.2, quay_y + 4.3, z_b), 0.06, 0.06, "old wood planks")
		for fi in 5:
			var bx := lerpf(-canal_half, canal_half, float(fi + 0.5) / 5.0)
			p.box(Vector3(bx, quay_y + 3.9, z_b), Vector3(0.45, 0.42, 0.05), "fabric " + (pal.awning1 if (fi + i) % 2 == 0 else pal.awning2), 0.0, "", false)

	# Market Archway holding Painted Travel Poster (Gateway 3)
	var poster_pos := Vector3(fx * -24.8, quay_y, -20.5)
	p.pillar(poster_pos + Vector3(0, 0, -2.0), 4.2, 0.8, "sandstone blocks wall", 8)
	p.pillar(poster_pos + Vector3(0, 0, 2.0), 4.2, 0.8, "sandstone blocks wall", 8)
	p.beam(poster_pos + Vector3(0, 4.1, -2.2), poster_pos + Vector3(0, 4.1, 2.2), 1.0, 0.7, "sandstone blocks wall", true)
	var poster_frame := Items.picture(root, poster_pos + Vector3(fx * 0.2, 0.0, 0.0), {
		"turn": -PI * 0.5 * fx,
		"wide": 2.4,
		"high": 2.2,
		"sill": 0.45,
		"sky": Color("#5cb8ee"),
		"land": Color("#52a848"),
	})
	var s_poster: String = p.spot("gw_poster", poster_pos + Vector3(fx * 2.1, 0.04, 0.0), 1.5)
	p.road(s_mkt_west, s_poster)

	# ---- Upper Square: Wishing Well (Gateway 2) & High Cliff Telescope (Gateway 5) ----
	var well_pos := Vector3(0.0, upper_y, -33.2)
	p.prop("well/stylized_well_cca0718a", well_pos, 0.0, 2.6, "box")
	var s_well: String = p.spot("gw_well", well_pos + Vector3(0, 0.04, 2.2), 1.6)
	p.road(s_up_mid, s_well)

	var tele_deck := Vector3(fx * -25.5, r_up_w.roof_y, -39.5)
	p.box(tele_deck - Vector3(0, r_up_w.roof_y - upper_y, 0), Vector3(6.2, r_up_w.roof_y - upper_y, 6.2), "castle wall")
	p.box(tele_deck - Vector3(0, 0.06, 0), Vector3(6.4, 0.08, 6.4), "stone tiles", 0.0, "b")
	p.box(Vector3(fx * -21.5, r_up_w.roof_y - 0.14, -39.5), Vector3(2.8, 0.22, 2.8), "old wood planks")
	p.prop("telescope/telescope_5c5bc5a4", tele_deck + Vector3(-fx * 1.4, 0.0, 1.4), PI * 0.25 * fx, 1.8, "box")
	var s_tele: String = p.spot("gw_telescope", tele_deck + Vector3(0, 0.04, 0), 1.8)
	p.road(r_up_w.spot, s_tele)

	# ---- Seaside Promenade: Harbour Carousel tucked in Promenade Alcove (Gateway 4) ----
	var car_pos := Vector3(fx * 16.5, quay_y, -9.2)
	var carousel := _build_carousel(root, car_pos, pal)
	var s_car: String = p.spot("gw_carousel", car_pos + Vector3(-fx * 3.6, 0.04, 0.0), 1.6)
	p.road(s_prom_quay, s_car)
	p.road(s_prom_mid, s_car)

	# ---- Great Lighthouse Promontory: Tangential Spiral Entry + 9-Bell Belfry Arch + Crown Boss Deck! ----
	# Approach causeway aligned directly to the spiral's open mouth at z = lh_z + 5.6!
	var gate_z := lh_z + 5.6
	p.box(Vector3(fx * 27.0, -2.5, gate_z), Vector3(14.0, 2.5 + lh_base_y, 6.4), "castle wall", 0.0, "bt")
	p.box(Vector3(fx * 27.0, lh_base_y - 0.05, gate_z), Vector3(14.2, 0.08, 6.6), "cobblestones", 0.0, "b")
	p.stairs(Vector3(fx * 19.6, quay_y, gate_z), Vector3(fx * 21.2, lh_base_y, gate_z), 5.6, "cobblestones")
	var s_lh_road: String = p.spot("lh_approach", Vector3(fx * 22.5, lh_base_y + 0.04, gate_z), 1.8)
	p.road(s_prom_mid, s_lh_road)

	# 9-Bell Belfry Arch & Locked Iron Gate
	var gate_pos := Vector3(fx * 26.8, lh_base_y, gate_z)
	p.pillar(gate_pos + Vector3(0, 0, -2.8), 6.0, 1.05, "sandstone blocks wall", 8)
	p.pillar(gate_pos + Vector3(0, 0, 2.8), 6.0, 1.05, "sandstone blocks wall", 8)
	p.beam(gate_pos + Vector3(0, 5.8, -3.0), gate_pos + Vector3(0, 5.8, 3.0), 1.15, 0.85, "sandstone blocks wall", true)
	var belfry_bells := []
	if DisplayServer.get_name() != "headless":
		for bi in 9:
			var bz := lerpf(-2.2, 2.2, float(bi) / 8.0)
			var bnode := Lib.make("bell/bell_528a4d85", 0.5)
			bnode.position = gate_pos + Vector3(0, 4.95 + sin(PI * float(bi) / 8.0) * 0.45, bz)
			root.add_child(bnode)
			belfry_bells.append(bnode)
	var belfry_gate := Items.gate(root, gate_pos, {
		"name": "lighthouse belfry gate",
		"turn": PI * 0.5,
		"wide": 4.4,
		"high": 4.8,
		"shut": true,
	})
	var s_lh_gate: String = p.spot("lh_gate", gate_pos + Vector3(-fx * 2.2, 0.04, 0.0), 1.6)
	var s_lh_mouth: String = p.spot("lh_mouth", Vector3(lh_x - fx * 3.8, lh_base_y + 0.04, gate_z), 1.6)
	var s_lh_foot: String = p.spot("lh_foot", Vector3(lh_x, lh_base_y + 0.06, gate_z), 1.5)
	p.road(s_lh_road, s_lh_gate)
	p.road(s_lh_gate, s_lh_mouth, "door", func(): return belfry_gate.can_pass())
	p.road(s_lh_mouth, s_lh_foot)

	# Lighthouse foundation pad & 15.6m Banded Stone Drum (y = 2.0 -> 17.6)
	p.turned(Vector3(lh_x, -2.0, lh_z), [[9.8, 0.0], [9.8, 2.0 + lh_base_y]], "castle wall", 20, true)
	var bands := [pal.wall, "plaster #c03a2e", pal.wall, "plaster #c03a2e", pal.wall]
	for bi in bands.size():
		var y0 := lh_base_y + bi * 3.12
		var r0 := lerpf(4.3, 3.6, float(bi) / 5.0)
		var r1 := lerpf(4.3, 3.6, float(bi + 1) / 5.0)
		p.turned(Vector3(lh_x, y0, lh_z), [[r0, 0.0], [r1, 3.14]], bands[bi], 20, true, bi == 4)

	# Tangential Sweeping 360° Exterior Spiral Stairway!
	# Mouth at ang = 0.0 (x = lh_x, z = lh_z + 5.6); turn = +1.0 for fx > 0 (climbs +x!), -1.0 for fx < 0 (climbs -x!)
	var lh_mid := Vector3(lh_x, lh_base_y, lh_z)
	var spiral_turn := 1.0 if fx > 0 else -1.0
	var lantern_rise := 11.6
	p.spiral(lh_mid, lantern_rise, 4.25, 7.0, "old wood planks", 0.0, spiral_turn, {"outer": true, "rails": "old wood planks", "kind": "planks"})
	# Lantern Chamber Balcony Platform right at the top of the 360° turn (ang = 0.0, y = 13.6)!
	var lantern_y := lh_base_y + lantern_rise
	var lantern_pos := Vector3(lh_x, lantern_y, lh_z + 6.4)
	p.box(lantern_pos - Vector3(0, 0.35, 0), Vector3(6.2, 0.4, 5.2), "stone tiles")
	p.railing([lantern_pos + Vector3(-2.9, 0, 2.4), lantern_pos + Vector3(2.9, 0, 2.4)], "sandstone blocks wall", "wall", 0.85)
	# Final smooth spiral flight from Lantern Balcony (y = 13.6) up to Crown Boss Deck (y = 17.6)!
	var top_turn := 0.38 * spiral_turn
	p.spiral(Vector3(lh_x, lantern_y, lh_z), 4.0, 4.1, 6.8, "stone tiles", 0.16 * spiral_turn, top_turn, {"outer": true, "rails": "sandstone blocks wall", "kind": "wall"})

	# Wide Circular Lighthouse Crown Boss Deck (y = 17.6, radius = 12.2m)
	var crown_y := lantern_y + 4.0
	var crown_center := Vector3(lh_x, crown_y, lh_z)
	p.turned(crown_center - Vector3(0, 1.4, 0), [[4.0, 0.0], [12.3, 1.1], [12.3, 1.4]], "sandstone blocks wall", 24, true, true)
	p.turned(crown_center - Vector3(0, 0.04, 0), [[12.1, 0.0], [12.1, 0.06]], "stone tiles", 24, false, true)
	var top_exit_ang := (0.16 + 0.38) * TAU * spiral_turn
	for pi in 20:
		var a0 := TAU * pi / 20.0
		var a1 := TAU * (pi + 1) / 20.0
		if absf(wrapf((a0 + a1) * 0.5 - top_exit_ang, -PI, PI)) < 0.36:
			continue
		var pa := crown_center + Vector3(sin(a0) * 11.7, 0, cos(a0) * 11.7)
		var pb := crown_center + Vector3(sin(a1) * 11.7, 0, cos(a1) * 11.7)
		p.railing([pa, pb], "sandstone blocks wall", "wall", 0.9)
	# Beacon Lantern Cupola perched on north rim of Crown Deck + rotating golden Lighthouse Beam!
	var cup_pos := crown_center + Vector3(0, 0, -9.2)
	p.turned(cup_pos, [[1.6, 0.0], [1.6, 1.2]], "plaster #c03a2e", 12, true)
	p.turned(cup_pos + Vector3(0, 1.2, 0), [[1.35, 0.0], [1.35, 2.2]], p.glow(Color("#ffe894"), 2.6), 12, false, false)
	p.turned(cup_pos + Vector3(0, 3.4, 0), [[1.9, 0.0], [0.1, 1.6]], "plaster #c03a2e", 12, false)
	var beacon_beam: Node3D = null
	if DisplayServer.get_name() != "headless":
		beacon_beam = Node3D.new()
		beacon_beam.position = cup_pos + Vector3(0, 2.3, 0)
		root.add_child(beacon_beam)
		var bmat := StandardMaterial3D.new()
		bmat.albedo_color = Color(1.0, 0.92, 0.62, 0.22)
		bmat.emission_enabled = true
		bmat.emission = Color(1.0, 0.88, 0.5)
		bmat.emission_energy_multiplier = 1.6
		bmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		bmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		bmat.cull_mode = BaseMaterial3D.CULL_DISABLED
		for side_b: float in [-1.0, 1.0]:
			var cone := MeshInstance3D.new()
			var cm := CylinderMesh.new()
			cm.top_radius = 0.55
			cm.bottom_radius = 4.6
			cm.height = 36.0
			cm.radial_segments = 10
			cone.mesh = cm
			cone.position = Vector3(0, 0, side_b * 18.5)
			cone.rotation.x = side_b * PI * 0.5
			cone.material_override = bmat
			beacon_beam.add_child(cone)

	# Dense, Clean Spiral Spot Chain (14 spots = every ~25° so path hugs stairs!)
	var prev_lh := s_lh_foot
	for step_i in 14:
		var frac := float(step_i + 1) / 14.0
		var ang := TAU * spiral_turn * frac
		var sy := lh_base_y + lantern_rise * frac + 0.08
		var sp_name: String = p.spot("lh_spiral_%d" % step_i, Vector3(lh_x + sin(ang) * 5.65, sy, lh_z + cos(ang) * 5.65), 1.6)
		p.road(prev_lh, sp_name)
		prev_lh = sp_name
	var s_lantern: String = p.spot("lh_lantern", lantern_pos + Vector3(0, 0.08, 0), 2.0)
	p.road(prev_lh, s_lantern)
	var prev_top := s_lantern
	for ti in 5:
		var frac := float(ti + 1) / 5.0
		var ang := (0.16 * spiral_turn) + TAU * top_turn * frac
		var sy := lantern_y + 4.0 * frac + 0.08
		var sp_name: String = p.spot("lh_top_%d" % ti, Vector3(lh_x + sin(ang) * 5.45, sy, lh_z + cos(ang) * 5.45), 1.6)
		p.road(prev_top, sp_name)
		prev_top = sp_name
	var s_crown: String = p.spot("lh_crown", crown_center + Vector3(0, 0.1, 3.0), 2.8)
	p.road(prev_top, s_crown)

	# ---- Street Lanterns, Coastal Palms, Benches & Soaring Seabirds ----
	var town_lamps := []
	var lamp_pts := [
		Vector3(-canal_half - 1.5, quay_y, -1.5), Vector3(canal_half + 1.5, quay_y, -1.5),
		Vector3(fx * -12.0, quay_y, -8.5), Vector3(fx * 12.0, quay_y, -13.5),
		Vector3(fx * -20.0, quay_y, -15.5), Vector3(fx * 21.0, lh_base_y, gate_z + 2.8),
		Vector3(-7.0, upper_y, -26.0), Vector3(7.0, upper_y, -26.0),
		Vector3(p1_x - 1.3, pier_y, 9.0), Vector3(gate_pos.x - fx * 3.0, lh_base_y, gate_z - 2.8),
	]
	for lp in lamp_pts:
		p.lamp_post(lp, 3.6, Color("#ffca7a"), false)
		if DisplayServer.get_name() != "headless":
			var ol := OmniLight3D.new()
			ol.position = lp + Vector3(0, 3.1, 0)
			ol.light_color = Color("#ffbe68")
			ol.light_energy = 0.0
			ol.omni_range = 13.0
			ol.omni_attenuation = 1.2
			ol.visible = false
			root.add_child(ol)
			town_lamps.append(ol)

	for tp: Vector3 in [
		Vector3(fx * -32.0, quay_y, -2.0), Vector3(fx * 31.0, quay_y, -2.0),
		Vector3(fx * -24.0, upper_y, -30.0), Vector3(fx * 24.0, upper_y, -30.0),
		Vector3(fx * -4.5, upper_y, -31.0), Vector3(fx * 4.5, upper_y, -31.0),
	]:
		p.prop("ultimate_stylized_nature/palmtree_%d" % ((r.randi() % 3) + 1), tp, r.randf() * TAU, r.randf_range(5.4, 7.0), "trunk")
	p.prop("dungeon_remastered/barrel_small", Vector3(p1_x + fx * 1.4, quay_y, -1.0), 0.4, 0.85, "box")
	p.prop("medieval_hexagon/crate_a_small", Vector3(p1_x + fx * 2.3, quay_y, -1.2), 0.1, 0.78, "box")
	p.prop("fantasy_props_megakit/bench", Vector3(fx * 9.0, quay_y, -1.6), PI, 1.0, "box")
	p.prop("fantasy_props_megakit/bench", Vector3(fx * -8.5, upper_y, -26.5), 0.0, 1.0, "box")
	# Spare Parasol Stand on Main Quay
	var stand_pos := Vector3(fx * -12.0, quay_y, -1.2)
	p.prop(pal.parasol, stand_pos + Vector3(0, 0.3, 0), 0.2, 1.35, "none")
	p.prop("dungeon_remastered/barrel_small", stand_pos, 0.0, 0.75, "box")

	# Fast, lush backdrop trees & meadow grass (kept compact for fast startup & physics!)
	land.scatter(["tree"], 38, {"tall": Vector2(5.2, 9.8), "woods": 0.55})
	land.scatter(["rock"], 18, {"tall": Vector2(0.9, 2.3), "solid": "box"})
	land.grass(2200)

	p.done(true)

	# Two soaring coastal seabirds circling above Port Carillon bay & lighthouse
	var gulls := []
	if DisplayServer.get_name() != "headless":
		for gi in 2:
			var gb := Lib.make("bird/low_poly_bird_animated_82ada91f", 0.75)
			gb.position = Vector3(0, 16.0 + gi * 2.2, 12.0)
			root.add_child(gb)
			gulls.append(gb)

	# ---- Loose Physics Props (lightweight RigidBody3D barrels & crates along active routes!) ----
	var loose_spots := [
		Vector3(fx * -7.5, quay_y, -4.5),
		Vector3(fx * -11.2, quay_y, -5.2),
		Vector3(fx * -13.5, quay_y, -11.5),
		Vector3(fx * -17.8, pier_y, 5.2),
		Vector3(p2_x, pier_y, 6.2),
		Vector3(fx * 9.5, quay_y, -15.5),
		Vector3(fx * 22.8, lh_base_y, gate_z),
		Vector3(fx * -6.0, upper_y, -28.0),
	]
	for li in loose_spots.size():
		var prop_model := "dungeon_remastered/barrel_small" if li % 2 == 0 else "medieval_hexagon/crate_a_small"
		Tasks.LooseProp.new().setup(root, loose_spots[li], prop_model, 0.72, 7.0, "harbour barrel")

	# Patrolling Coastal Foes in Port Carillon (Bay Island Pinch-Crab & Breakwater Crab)
	var bay_crab := Foe.new("spider", {
		"look": ["ultimate_platformer/crab"], "tall": 0.95, "wide": 0.55, "hearts": 2.0 + 2.0 * Yard.hard,
		"walk": 1.8, "run": 3.8, "sight": 10.0, "does": "wander", "roam": 3.5, "stomp": 1.0, "names": "Harbour Pinch-Crab",
		"attacks": [{"do": "lunge", "wind": 0.55, "hit": 0.25, "rest": 0.9, "far": 3.2, "reach": 0.85, "dash": 6.2, "hurts": 0.14, "push": 4.0, "mark": true}],
	})
	bay_crab.position = Vector3(isle_x - 2.2, 1.4, isle_z - 1.5)
	root.add_child(bay_crab)
	var pier_slime := Foe.new("slime", {
		"tall": 0.85, "hearts": 2.0 + 2.0 * Yard.hard, "sight": 9.0, "roam": 3.5, "names": "Tide Slime",
	})
	pier_slime.position = Vector3(fx * 22.0, lh_base_y + 0.1, gate_z + 1.4)
	root.add_child(pier_slime)

	# ---- Interactive Hub Entities ----
	var sundial_pos := Vector3(fx * -10.5, quay_y, -12.5)
	var sundial := Tasks.SundialBell.new().setup(root, sundial_pos, callbacks.on_sundial)

	var oil_pos := Vector3(fx * -21.5, quay_y, -13.5)
	var oil_flask := Tasks.CarryItem.new().setup(root, oil_pos, "lamp oil", "dungeon_remastered/bottle_a_labeled_brown", 0.58, Color("#ffba38"))
	var oil_cabinet := Tasks.DrawerCabinet.new().setup(root, oil_pos, -PI * 0.5 * fx, "Keeper's Oil Cabinet", oil_flask, callbacks.on_oil_open)
	var s_oil := "hub_oil_cabinet"
	Yard.spot(s_oil, oil_pos + Vector3(fx * 1.8, 0.04, 0.0), 1.5)
	Yard.road(s_mkt_west, s_oil)
	Yard.road(s_mkt_mid, s_oil)

	var lantern_basin := Tasks.LanternBasin.new().setup(root, lantern_pos + Vector3(0, 0.02, 0), callbacks.on_oil_poured, callbacks.on_beacon_lit)

	# ---- 3 Hub Tasks ----
	var hub_tasks := []
	var melon_pos := Vector3(fx * -15.5, upper_y, -30.5)
	var scales_pos := Vector3(fx * -13.5, quay_y, -17.0)
	var hub_melon := Tasks.FragileMelon.new().setup(root, melon_pos, callbacks.on_melon_crack)
	var bell_melon := Tasks.HandBell.new().setup(root, scales_pos + Vector3(0, 1.3, 1.4), "hub_melon", "Market Scales Bell", callbacks.on_bell, false)
	var hub_scales := Tasks.MarketScales.new().setup(root, scales_pos, hub_melon, func():
		bell_melon.reveal(scales_pos + Vector3(0, 0.25, 1.6))
	)
	hub_tasks.append({
		"id": "hub_melon", "zone": "hub", "kind": "melon",
		"title": "Carry prize melon to Market Scales",
		"melon": hub_melon, "scales": hub_scales, "bell": bell_melon,
	})

	var thief_route := [
		r_up_w.pos, r_mw.pos, r_me.pos, r_up_e.pos,
		Vector3(12.0, upper_y + 0.1, -26.0),
		Vector3(0.0, upper_y + 0.1, -29.0),
		Vector3(-12.0, upper_y + 0.1, -26.0),
	]
	var bell_thief := Tasks.HandBell.new().setup(root, r_up_w.pos + Vector3(0, 0.4, 0), "hub_thief", "Rooftop Thief Bell", callbacks.on_bell, false)
	var thief := Tasks.RoofThief.new().setup(root, thief_route, func(at_pos: Vector3):
		bell_thief.reveal(at_pos + Vector3(0, 0.3, 0))
	, callbacks.is_hub_active)
	hub_tasks.append({
		"id": "hub_thief", "zone": "hub", "kind": "thief",
		"title": "Catch the thief on the upper roofs",
		"thief": thief, "bell": bell_thief,
	})

	var bell_bay := Tasks.HandBell.new().setup(root, Vector3(isle_x, 1.65, isle_z + 1.0), "hub_bay", "Bay Island Bell", callbacks.on_bell, true)
	hub_tasks.append({
		"id": "hub_bay", "zone": "hub", "kind": "bell",
		"title": "Ride the bay raft to the island bell",
		"bell": bell_bay,
	})

	# ---- Hub Seashells ----
	var shell_pts := [
		[Vector3(p1_x, pier_y + 0.15, 6.0), 1], [Vector3(p1_x, pier_y + 0.15, 11.0), 1],
		[Vector3(p2_x, pier_y + 0.15, 6.5), 1], [Vector3(p3_x, pier_y + 0.15, 7.5), 1],
		[Vector3(arch_pos.x, -1.4, arch_pos.z), 5], [Vector3(arch_pos.x - 1.5, -1.2, arch_pos.z + 2.0), 1], [Vector3(arch_pos.x + 1.5, -1.2, arch_pos.z - 2.0), 1],
		[Vector3(isle_x - 2.0, 1.35, isle_z - 2.0), 5], [Vector3(isle_x + 2.2, 1.35, isle_z - 1.5), 1],
		[r_w1.pos + Vector3(0, 0.15, 0), 5], [r_e1.pos + Vector3(0, 0.15, 0), 5],
		[r_mw.pos + Vector3(0, 0.15, 0), 1], [r_me.pos + Vector3(0, 0.15, 0), 1],
		[Vector3(0.0, quay_y + 0.2, -4.5), 1], [Vector3(0.0, quay_y + 0.2, -16.0), 1],
	]
	for si in shell_pts.size():
		Tasks.ShellPickup.new().setup(root, shell_pts[si][0], shell_pts[si][1], callbacks.on_shell, float(si) * 0.7)

	# ---- Hub Townsfolk NPCs (lightweight cohesive stylized characters) ----
	var npcs := []
	var keeper := Tasks.TownFolk.new().setup(root, Vector3(fx * -7.2, quay_y, -6.5), PI * 0.25 * fx, "ultimate_animated_characters/casual2_female", "Keeper Clara", [
		"Ring enough hand-bells to open the Lighthouse Belfry Gate, then fetch Amber Oil from the Market Cabinet!"
	], callbacks.on_npc_talk)
	npcs.append(keeper)
	var grocer := Tasks.TownFolk.new().setup(root, scales_pos + Vector3(-fx * 1.8, 0, 0.4), PI * 0.5 * fx, "ultimate_animated_characters/worker_male", "Grocer Matteo", [
		"Carry my prize melon from Upper Square down to these scales unbroken!"
	], callbacks.on_npc_talk)
	grocer.day_only = true
	npcs.append(grocer)
	var night_peddler := Tasks.TownFolk.new().setup(root, Vector3(fx * 10.0, quay_y, -2.5), 0.0, "ultimate_animated_characters/casual2_male", "Lantern Peddler Ivo", [
		"When night falls over Port Carillon, the bay shells glow brightest!"
	], callbacks.on_npc_talk)
	night_peddler.night_only = true
	npcs.append(night_peddler)

	# ---- Hub Gateways (tighter 1.3m pad & 4.2m safe return offset!) ----
	var gw_slots := [
		{"kind": "ship", "pos": Vector3(p1_x, pier_y + 0.05, p1_len - 1.0), "ret": Vector3(p1_x, pier_y + 0.1, p1_len - 5.2), "spot": s_p1_end, "color": Color("#46b8e8"), "label_prefix": "Ship: "},
		{"kind": "well", "pos": well_pos + Vector3(0, 0.05, 1.8), "ret": well_pos + Vector3(0, 0.1, 5.2), "spot": s_well, "color": Color("#42d8a8"), "label_prefix": "Well: "},
		{"kind": "poster", "pos": poster_pos + Vector3(fx * 1.4, 0.05, 0.0), "ret": poster_pos + Vector3(fx * 5.0, 0.1, 0.0), "spot": s_poster, "color": Color("#ffb848"), "label_prefix": "Poster: "},
		{"kind": "carousel", "pos": car_pos + Vector3(-fx * 3.2, 0.05, 0.0), "ret": car_pos + Vector3(-fx * 6.5, 0.1, 1.5), "spot": s_car, "color": Color("#f06898"), "label_prefix": "Carousel: "},
		{"kind": "telescope", "pos": tele_deck + Vector3(0, 0.05, 0), "ret": r_up_w.pos + Vector3(0, 0.1, 0), "spot": s_tele, "color": Color("#b488ff"), "label_prefix": "Telescope: "},
		{"kind": "ferry", "pos": Vector3(isle_x + 2.8, 1.45, isle_z + 2.2), "ret": Vector3(isle_x - 1.5, 1.45, isle_z - 1.5), "spot": s_isle_mid, "color": Color("#58e0ff"), "label_prefix": "Ferry: "},
	]
	var gateways := {}
	for gi in mini(realm_list.size(), gw_slots.size()):
		var rl: Dictionary = realm_list[gi]
		var slot: Dictionary = gw_slots[gi]
		var gw := Tasks.GatewayPortal.new().setup(root, slot.pos, rl.id, slot.label_prefix + rl.title, callbacks.on_gateway, 1.35, slot.color)
		gateways[rl.id] = {"portal": gw, "pos": slot.pos, "spot": slot.spot, "return_pos": slot.ret}

	return {
		"root": root,
		"place": p,
		"palette": pal,
		"fx": fx,
		"start": Vector3(fx * -9.0, quay_y + 0.15, -4.5),
		"quay_y": quay_y,
		"upper_y": upper_y,
		"gateways": gateways,
		"tasks": hub_tasks,
		"belfry_gate": belfry_gate,
		"belfry_bells": belfry_bells,
		"belfry_pos": gate_pos + Vector3(-fx * 2.2, 0.1, 0.0),
		"oil_cabinet": oil_cabinet,
		"oil_flask": oil_flask,
		"lantern_basin": lantern_basin,
		"lantern_pos": lantern_pos + Vector3(0, 0.15, 0),
		"crown_center": crown_center,
		"parasol_stand": stand_pos,
		"sundial": sundial,
		"carousel": carousel,
		"bay_raft": bay_raft,
		"town_lamps": town_lamps,
		"npcs": npcs,
		"gulls": gulls,
		"beacon_beam": beacon_beam,
		"poster_frame": poster_frame,
	}


static func _build_pier(p: Place, x: float, pier_y: float, quay_y: float, length: float, stair_side: float) -> void:
	p.stairs(Vector3(x, pier_y, 2.8), Vector3(x, quay_y, 1.55), 3.8, "old wood planks", {"solid": false})
	p.box(Vector3(x, pier_y - 0.24, 2.5 + length * 0.5), Vector3(4.2, 0.24, length + 0.6), "old wood planks", 0.0, "b")
	# Low water-escape boat steps dipping deep into the sea on the open side of every pier!
	var step_z := 8.5
	p.stairs(Vector3(x + stair_side * 4.4, -1.1, step_z), Vector3(x + stair_side * 2.0, pier_y, step_z), 3.0, "old wood planks")
	for pi in int(length / 4.2) + 1:
		var pz := 3.2 + pi * 4.2
		if pz > 2.6 + length:
			break
		for sx: float in [-1.9, 1.9]:
			p.turned(Vector3(x + sx, -4.5, pz), [[0.18, 0.0], [0.18, 5.5 + (0.65 if pi % 2 == 0 else 0.0)]], "wood", 8, true)


static func _build_townhouse(p: Place, at: Vector3, w: float, d: float, h: float, wall_s: String, roof_s: String, trim_s: String, awn_hex: String, _r: RandomNumberGenerator) -> float:
	p.box(at - Vector3(0, 1.2, 0), Vector3(w, h + 1.2, d), wall_s)
	var roof_y := at.y + h
	# Walkable tiled terrace roof + decorative side pitched terracotta cupola roof for lively coastal silhouette!
	p.box(Vector3(at.x, roof_y - 0.08, at.z), Vector3(w + 0.3, 0.12, d + 0.3), roof_s, 0.0, "b")
	p.box(Vector3(at.x, roof_y - 0.28, at.z), Vector3(w + 0.48, 0.24, d + 0.48), trim_s, 0.0, "", false)
	# Small pitched terracotta attic dormer on the rear edge so terrace stays wide & walkable while skyline pops!
	p.box(Vector3(at.x, roof_y, at.z - d * 0.34), Vector3(w * 0.48, 1.15, d * 0.26), wall_s, 0.0, "b")
	p.roof(Rect2(at.x - w * 0.24, at.z - d * 0.47, w * 0.48, d * 0.26), roof_y + 1.15, "gable", roof_s, wall_s, 0.22, 0.72)
	# Recessed arched door & shuttered windows on front (+z)
	var dark_glass := "marble *#223044"
	var warm_glass := p.glow(Color("#ffd890"), 0.85)
	p.box(Vector3(at.x, at.y, at.z + d * 0.5 + 0.04), Vector3(1.15, 2.1, 0.08), "old wood planks *#6c4228", 0.0, "b", false)
	for wi in 2:
		var wx := at.x + (-w * 0.28 if wi == 0 else w * 0.28)
		var wy := at.y + h * 0.5
		p.box(Vector3(wx, wy, at.z + d * 0.5 + 0.03), Vector3(1.15, 1.35, 0.08), trim_s, 0.0, "", false)
		p.box(Vector3(wx, wy + 0.1, at.z + d * 0.5 + 0.06), Vector3(0.82, 1.05, 0.06), warm_glass if wi == 0 else dark_glass, 0.0, "", false)
	# Striped coastal awning (alternating color & cream!) across front
	var awn_y := at.y + 2.48
	var stripes := 5
	var sw := (w * 0.86) / float(stripes)
	for si in stripes:
		var sx := at.x - w * 0.43 + (si + 0.5) * sw
		p.box(Vector3(sx, awn_y, at.z + d * 0.5 + 0.85), Vector3(sw, 0.16, 1.6), "fabric " + (awn_hex if si % 2 == 0 else "#f6eedc"), 0.0, "", true)
	p.box(Vector3(at.x - w * 0.34, roof_y, at.z - d * 0.32), Vector3(0.95, 1.4, 0.95), "red brick wall", 0.0, "b")
	return roof_y


static func _build_tightrope(p: Place, a: Vector3, b: Vector3) -> void:
	var mid := (a + b) * 0.5
	var d := b - a
	var length := d.length()
	var flat := Vector3(d.x, 0, d.z).normalized()
	p.beam(a, b, 0.11, 0.11, "old wood planks", false)
	var bshape := BoxShape3D.new()
	bshape.size = Vector3(0.62, 0.18, length)
	var side := flat.cross(Vector3.UP).normalized()
	var fwd := d.normalized()
	var up := side.cross(fwd).normalized()
	p.shape(bshape, Transform3D(Basis(side, up, -fwd), mid - Vector3(0, 0.06, 0)))
	p.turned(a - Vector3(0, 0.2, 0), [[0.14, 0.0], [0.14, 1.1]], "wood", 8, false)
	p.turned(b - Vector3(0, 0.2, 0), [[0.14, 0.0], [0.14, 1.1]], "wood", 8, false)


static func _build_carousel(parent: Node3D, at: Vector3, pal: Dictionary) -> Node3D:
	var root := Node3D.new()
	root.name = "HarbourCarousel"
	root.position = at
	parent.add_child(root)
	var sb := StaticBody3D.new()
	var cs := CollisionShape3D.new()
	var cyl := CylinderShape3D.new()
	cyl.radius = 3.1
	cyl.height = 0.35
	cs.shape = cyl
	cs.position.y = 0.17
	sb.add_child(cs)
	root.add_child(sb)
	if DisplayServer.get_name() != "headless":
		var base := MeshInstance3D.new()
		var bm := CylinderMesh.new()
		bm.top_radius = 3.15
		bm.bottom_radius = 3.3
		bm.height = 0.35
		base.mesh = bm
		base.position.y = 0.17
		base.material_override = Lib.surface("old wood planks", null, 1.5)
		root.add_child(base)
		var spin := Node3D.new()
		spin.name = "Spin"
		root.add_child(spin)
		var center := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.36
		cm.bottom_radius = 0.44
		cm.height = 3.8
		center.mesh = cm
		center.position.y = 2.0
		center.material_override = Tasks._make_box_mat(Color("#e0b640"), 0.3)
		spin.add_child(center)
		var roof := MeshInstance3D.new()
		var rm := CylinderMesh.new()
		rm.top_radius = 0.18
		rm.bottom_radius = 3.55
		rm.height = 1.5
		roof.mesh = rm
		roof.position.y = 4.45
		roof.material_override = Lib.surface("fabric " + pal.awning1, null, 2.0)
		spin.add_child(roof)
		for i in 6:
			var a := TAU * i / 6.0
			var pole := MeshInstance3D.new()
			var pm := CylinderMesh.new()
			pm.top_radius = 0.05
			pm.bottom_radius = 0.05
			pm.height = 3.5
			pole.mesh = pm
			pole.position = Vector3(cos(a) * 2.2, 2.0, sin(a) * 2.2)
			pole.material_override = Tasks._make_box_mat(Color("#f0c848"), 0.3)
			spin.add_child(pole)
			var seat := MeshInstance3D.new()
			var sm := BoxMesh.new()
			sm.size = Vector3(0.55, 0.38, 0.85)
			seat.mesh = sm
			seat.position = Vector3(cos(a) * 2.2, 1.05 + 0.2 * (i % 2), sin(a) * 2.2)
			seat.rotation.y = -a
			seat.material_override = Lib.surface("fabric " + (pal.awning2 if i % 2 == 0 else pal.awning1), null, 1.5)
			spin.add_child(seat)
	return root
