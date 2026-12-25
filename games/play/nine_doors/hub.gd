extends Node3D
## Procedural 3-tier Stepped Atrium Hub Hall (6 completely distinct architectures) with 9 portals (doors, wells, mirrors, or pictures) + Final Sanctum Gate.
## Mathematically guaranteed unobstructed stairwells: Ground -> Mid climbs inside open center (r < 11.2), Mid -> Top climbs inside open gallery channel (11.2 < r < 14.5).

const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Look := preload("res://kit/look.gd")
const Make := preload("res://kit/items_make.gd")

var hub_def := {}
var portal_form := "door"
var lex := {}
var start_pos := Vector3(0, 0.12, 8.2)
var start_yaw := 0.0
var portals := []
var final_gate := {}
var gear_nodes := []
var _clock := 0.0
var _seen := DisplayServer.get_name() != "headless"


func build(r: RandomNumberGenerator, def: Dictionary, form: String, style_lib: String, lexicon: Dictionary, world_entries: Array, tier_needs: Array, final_need: int) -> void:
	hub_def = def
	portal_form = form
	lex = lexicon
	var place := Place.new()
	add_child(place)
	place.start(r, {"style": style_lib})

	var rad := r.randf_range(18.5, 19.8)
	var mid_r := 11.2
	var top_r := 14.8
	var mid_h := r.randf_range(3.9, 4.3)
	var top_h := mid_h + r.randf_range(3.9, 4.3)
	var twist := r.randf_range(-0.08, 0.08)

	_build_shell(place, r, rad, mid_r, top_r, mid_h, top_h, twist)
	_build_landmarks(place, r, rad, mid_r, mid_h, top_h)

	# Ground Floor spots (center ring at r = 7.4, outer arcade ring at r = 13.8)
	start_pos = Vector3(0, 0.14, 7.6)
	start_yaw = 0.0
	place.spot("hub_start", start_pos, 1.8)
	place.spot("hub_center_s", Vector3(0, 0.12, 5.2), 2.0)
	place.spot("hub_center_n", Vector3(0, 0.12, -5.2), 2.0)
	place.spot("hub_center_e", Vector3(4.2, 0.12, 0.0), 1.8)
	place.spot("hub_center_w", Vector3(-4.2, 0.12, 0.0), 1.8)
	place.road("hub_start", "hub_center_s", "walk")
	place.road("hub_center_s", "hub_center_e", "walk")
	place.road("hub_center_s", "hub_center_w", "walk")
	place.road("hub_center_e", "hub_center_n", "walk")
	place.road("hub_center_w", "hub_center_n", "walk")

	for i in 8:
		var a := TAU * i / 8.0
		place.spot("hub_g_%d" % i, Vector3(sin(a) * 13.6, 0.12, cos(a) * 13.6), 1.8)
	for i in 8:
		place.road("hub_g_%d" % i, "hub_g_%d" % ((i + 1) % 8), "walk")
	place.road("hub_center_s", "hub_g_0", "walk")
	place.road("hub_center_s", "hub_g_1", "walk")
	place.road("hub_center_s", "hub_g_7", "walk")
	place.road("hub_center_e", "hub_g_1", "walk")
	place.road("hub_center_e", "hub_g_2", "walk")
	place.road("hub_center_e", "hub_g_3", "walk")
	place.road("hub_center_w", "hub_g_5", "walk")
	place.road("hub_center_w", "hub_g_6", "walk")
	place.road("hub_center_w", "hub_g_7", "walk")
	place.road("hub_center_n", "hub_g_4", "walk")
	place.road("hub_center_n", "hub_g_3", "walk")
	place.road("hub_center_n", "hub_g_5", "walk")

	# Mid Gallery ring spots (walkable open balcony at r = 13.0!)
	for i in 8:
		var a := TAU * i / 8.0
		place.spot("hub_m_%d" % i, Vector3(sin(a) * 13.0, mid_h + 0.12, cos(a) * 13.0), 1.8)
	for i in 8:
		place.road("hub_m_%d" % i, "hub_m_%d" % ((i + 1) % 8), "walk")
	# Extra link from st1 landings straight to portal rings on East/West
	place.spot("hub_m_e_foot", Vector3(12.2, mid_h + 0.12, -3.2), 1.6)
	place.spot("hub_m_w_foot", Vector3(-12.2, mid_h + 0.12, -3.2), 1.6)
	place.road("hub_m_2", "hub_m_e_foot", "walk")
	place.road("hub_m_e_foot", "hub_m_3", "walk")
	place.road("hub_m_6", "hub_m_w_foot", "walk")
	place.road("hub_m_w_foot", "hub_m_5", "walk")

	# Top Crown Terrace ring spots (walkable top ring at r = 16.4!)
	for i in 8:
		var a := TAU * i / 8.0
		place.spot("hub_t_%d" % i, Vector3(sin(a) * 16.4, top_h + 0.12, cos(a) * 16.4), 1.8)
	for i in 8:
		place.road("hub_t_%d" % i, "hub_t_%d" % ((i + 1) % 8), "walk")

	# UNOBSTRUCTED Grand Staircases 1: Ground -> Mid Gallery (strictly inside r < 11.2, due East & West!)
	_build_straight_stair(place, "hub_st1_e", Vector3(4.0, 0.0, 0.0), Vector3(mid_r + 0.3, mid_h, 0.0), 3.0, "hub_center_e", "hub_m_2")
	_build_straight_stair(place, "hub_st1_w", Vector3(-4.0, 0.0, 0.0), Vector3(-(mid_r + 0.3), mid_h, 0.0), 3.0, "hub_center_w", "hub_m_6")

	# UNOBSTRUCTED Grand Staircases 2: Mid Gallery -> Top Crown Terrace (NE & NW open channel: 12.1 < r < 12.8, strictly clear of st1 at z=0 and Top rim at r=14.8!)
	_build_straight_stair(place, "hub_st2_e", Vector3(11.4, mid_h, -5.8), Vector3(5.8, top_h, -11.4), 2.5, "hub_m_3", "hub_t_land_e")
	place.box(Vector3(5.6, top_h - 0.55, -13.4), Vector3(3.6, 0.55, 4.4), hub_def.stairs)
	place.spot("hub_t_land_e", Vector3(5.8, top_h + 0.12, -13.4), 1.8)
	place.road("hub_t_land_e", "hub_t_4", "walk")
	place.road("hub_t_land_e", "hub_t_3", "walk")

	_build_straight_stair(place, "hub_st2_w", Vector3(-11.4, mid_h, -5.8), Vector3(-5.8, top_h, -11.4), 2.5, "hub_m_5", "hub_t_land_w")
	place.box(Vector3(-5.6, top_h - 0.55, -13.4), Vector3(3.6, 0.55, 4.4), hub_def.stairs)
	place.spot("hub_t_land_w", Vector3(-5.8, top_h + 0.12, -13.4), 1.8)
	place.road("hub_t_land_w", "hub_t_4", "walk")
	place.road("hub_t_land_w", "hub_t_5", "walk")

	# 9 Portals distributed cleanly across the 3 tiers!
	var portal_slots := [
		{"ang": PI * 0.78, "r": rad - 1.7, "y": 0.0, "tier": 0, "near": "hub_g_3"},
		{"ang": PI * 1.00, "r": rad - 1.7, "y": 0.0, "tier": 0, "near": "hub_g_4"},
		{"ang": PI * 1.22, "r": rad - 1.7, "y": 0.0, "tier": 0, "near": "hub_g_5"},
		{"ang": PI * 0.58, "r": rad - 1.6, "y": mid_h, "tier": 1, "near": "hub_m_2"},
		{"ang": PI * 0.00, "r": rad - 1.6, "y": mid_h, "tier": 1, "near": "hub_m_0"},
		{"ang": PI * 1.42, "r": rad - 1.6, "y": mid_h, "tier": 1, "near": "hub_m_6"},
		{"ang": PI * 0.68, "r": rad - 1.5, "y": top_h, "tier": 2, "near": "hub_t_3"},
		{"ang": PI * 1.32, "r": rad - 1.5, "y": top_h, "tier": 2, "near": "hub_t_5"},
		{"ang": PI * 0.00, "r": rad - 1.5, "y": top_h, "tier": 2, "near": "hub_t_0"},
	]
	for i in 9:
		var sl: Dictionary = portal_slots[i]
		var a: float = sl.ang
		var pos := Vector3(sin(a) * sl.r, sl.y, cos(a) * sl.r)
		var inward := Vector3(-sin(a), 0, -cos(a)).normalized()
		var yaw := atan2(-inward.x, -inward.z)
		var need: int = tier_needs[sl.tier]
		var winfo: Dictionary = world_entries[i]
		var p := _make_portal(i, pos, yaw, inward, need, winfo, place, sl.near)
		portals.append(p)

	# Grand Final Sanctum Gate proudly crowning the North Top Balcony (visible from spawn!)
	var fg_pos := Vector3(0.0, top_h, -(rad - 1.6))
	var fg_in := Vector3(0.0, 0.0, 1.0)
	var fg_yaw := atan2(-fg_in.x, -fg_in.z)
	_build_final_sanctum_gate(fg_pos, fg_yaw, fg_in, final_need, place, "hub_t_4")

	# Loose RigidBody3D barrels & crates right along the active paths (easy to bump & move!)
	_spawn_loose_hub_props(r, mid_h)

	place.done()


func _build_shell(place: Place, _r: RandomNumberGenerator, rad: float, mid_r: float, top_r: float, mid_h: float, top_h: float, twist: float) -> void:
	var sides := 12 if hub_def.id in ["castle", "clockwork", "tree", "volcano"] else 8
	var wall_h := top_h + 7.2
	var outer := rad + 1.2

	if hub_def.id == "volcano":
		place.box(Vector3(0, -3.5, 0), Vector3(outer * 2.2, 0.5, outer * 2.2), "burned ground *#3a2420")
		if _seen:
			var lava_m := ShaderMaterial.new()
			lava_m.shader = preload("res://kit/place_lava.gdshader")
			lava_m.set_shader_parameter("flow", Vector2(0.05, 0.03))
			var mesh := PlaneMesh.new()
			mesh.size = Vector2(outer * 2.0, outer * 2.0)
			var mi := MeshInstance3D.new()
			mi.mesh = mesh
			mi.material_override = lava_m
			mi.position.y = -2.4
			add_child(mi)
		place.zone("lava", Vector3(0, -3.4, 0), Vector3(outer * 1.9, 1.2, outer * 1.9), {"hurt": 0.4})
		_ring_slab(place, 0.0, 8.8, outer + 0.5, 0.6, hub_def.floor, sides)
		place.turned(Vector3(0, -0.6, 0), [[5.2, 0.0], [5.2, 0.6]], hub_def.stairs, 12)
		for k in 4:
			var a := k * PI * 0.5
			var dir := Vector3(sin(a), 0, cos(a))
			place.box(dir * 7.0 + Vector3(0, -0.6, 0), Vector3(4.2, 0.6, 5.2), hub_def.stairs, a)
	elif hub_def.id == "ship":
		if _seen:
			var sea_m := ShaderMaterial.new()
			sea_m.shader = preload("res://kit/place_water.gdshader")
			sea_m.set_shader_parameter("flow", Vector2(0.15, 0.08))
			var pm := PlaneMesh.new()
			pm.size = Vector2(220.0, 220.0)
			var mi := MeshInstance3D.new()
			mi.mesh = pm
			mi.material_override = sea_m
			mi.position.y = -2.8
			add_child(mi)
		place.zone("water", Vector3(0, -8.8, 0), Vector3(210.0, 6.0, 210.0))
		place.turned(Vector3(0, -0.7, 0), [[outer + 0.6, 0.0], [outer + 0.6, 0.7]], hub_def.floor, sides)
		place.turned(Vector3(0, -2.9, 0), [[outer + 1.0, 0.0], [outer + 1.0, 2.2]], hub_def.wall, sides)
		place.turned(Vector3(0, 0.0, 0), [[1.05, 0.0], [0.9, wall_h + 12.0]], hub_def.pillar, 12)
		place.box(Vector3(0, top_h + 9.2, 0), Vector3(rad * 1.3, 0.5, 0.5), hub_def.rail)
		place.box(Vector3(0, top_h + 6.4, 0), Vector3(rad * 1.05, 3.0, 0.16), "fabric *#f2ead8")
	else:
		place.turned(Vector3(0, -0.6, 0), [[outer + 0.5, 0.0], [outer + 0.5, 0.6]], hub_def.floor, sides)

	# Stepped Mid Gallery ring (r = mid_r..outer) & Top Crown Terrace ring (r = top_r..outer)
	_ring_slab(place, mid_h, mid_r, outer + 0.2, 0.55, hub_def.floor, sides)
	_ring_slab(place, top_h, top_r, outer + 0.2, 0.55, hub_def.stairs, sides)
	# North Crown Grand Landing
	place.box(Vector3(0, top_h - 0.55, -(rad - 2.6)), Vector3(9.5, 0.55, 6.2), hub_def.trim)

	var rail_orbs := Make.new()
	rail_orbs.color = hub_def.accent
	# Perimeter walls, columns, lights & inner railings (leaving East/West stair gaps clear!)
	for i in sides:
		var a0 := TAU * i / sides
		var a1 := TAU * (i + 1) / sides
		var am := (a0 + a1) * 0.5
		var p0 := Vector3(sin(a0) * outer, 0.0, cos(a0) * outer)
		var p1 := Vector3(sin(a1) * outer, 0.0, cos(a1) * outer)
		var seg_w := p0.distance_to(p1) + 0.45
		var mid_p := (p0 + p1) * 0.5
		var w_yaw := atan2(-(p1.z - p0.z), p1.x - p0.x)
		if hub_def.id == "ship":
			place.box(mid_p, Vector3(seg_w, top_h + 1.5, 0.7), hub_def.wall, w_yaw)
			place.box(mid_p + Vector3(0, top_h + 1.5, 0), Vector3(seg_w, 0.35, 0.85), hub_def.trim, w_yaw)
		else:
			place.box(mid_p, Vector3(seg_w, wall_h, 0.9), hub_def.wall, w_yaw)
			place.box(mid_p + Vector3(0, mid_h - 0.22, 0), Vector3(seg_w, 0.45, 1.15), hub_def.trim, w_yaw)
			place.box(mid_p + Vector3(0, top_h - 0.22, 0), Vector3(seg_w, 0.45, 1.15), hub_def.trim, w_yaw)
			if hub_def.id == "station":
				var g_mat := place.glow(Color("2878b8"), 1.6)
				place.box(mid_p + Vector3(0, mid_h + 1.3, 0) - Vector3(sin(am), 0, cos(am)) * 0.5, Vector3(seg_w * 0.70, 2.0, 0.14), g_mat, w_yaw)
				place.box(mid_p + Vector3(0, top_h + 1.6, 0) - Vector3(sin(am), 0, cos(am)) * 0.5, Vector3(seg_w * 0.65, 2.2, 0.14), place.glow(Color("348cd0"), 1.4), w_yaw)
				place.box(mid_p + Vector3(0, 0.2, 0) - Vector3(sin(am), 0, cos(am)) * 0.55, Vector3(seg_w * 0.85, 0.16, 0.14), place.glow(hub_def.accent, 2.2), w_yaw)
			elif hub_def.id == "castle":
				# Glowing stained-glass lancet windows high along the castle clerestory!
				var win_c := Color("4a90e8") if i % 3 == 0 else Color("f0b848") if i % 3 == 1 else Color("d85460")
				place.box(mid_p + Vector3(0, top_h + 2.2, 0) - Vector3(sin(am), 0, cos(am)) * 0.52, Vector3(1.5, 3.2, 0.14), place.glow(win_c, 1.35), w_yaw)
			elif hub_def.id == "volcano":
				# Glowing magma vents & basalt ribs illuminating the caldera hall!
				place.box(mid_p + Vector3(0, mid_h + 1.4, 0) - Vector3(sin(am), 0, cos(am)) * 0.5, Vector3(0.45, 2.6, 0.14), place.glow(Color("ff6820"), 2.0), w_yaw)
		var col_p := Vector3(sin(a0) * (outer - 0.5), 0.0, cos(a0) * (outer - 0.5))
		place.pillar(col_p, wall_h + 0.8, 1.0, hub_def.pillar, 8)
		if i % 3 == 0:
			var inward := Vector3(-sin(a0), 0, -cos(a0))
			if hub_def.lamp == "torch":
				place.torch(col_p + Vector3(0, 2.8, 0) + inward * 0.55, inward, Color(1.0, 0.78, 0.44), true)
			else:
				Look.lamp(hub_def.lamp, self, col_p + Vector3(0, mid_h + 0.3, 0) + inward * 1.1, {"power": 2.8, "reach": 22.0})
		# Inner gallery railings (skipping East & West stair openings at |cos(am)| < 0.35!)
		if absf(cos(am)) > 0.35:
			var in0 := Vector3(sin(a0) * (mid_r + 0.15), mid_h, cos(a0) * (mid_r + 0.15))
			var in1 := Vector3(sin(a1) * (mid_r + 0.15), mid_h, cos(a1) * (mid_r + 0.15))
			place.box((in0 + in1) * 0.5 + Vector3(0, 0.55, 0), Vector3(in0.distance_to(in1), 0.14, 0.18), hub_def.rail, w_yaw)
			place.turned(in0, [[0.12, 0.0], [0.12, 0.9]], hub_def.trim, 6)
			if _seen:
				rail_orbs.ball("glow", in0 + Vector3(0, 0.98, 0), 0.15)
	if _seen:
		add_child(rail_orbs.node())

	if hub_def.id in ["castle", "clockwork", "tree", "station"]:
		for i in 6:
			var a := twist + TAU * i / 6.0
			var pa := Vector3(sin(a) * (outer - 0.5), wall_h - 0.4, cos(a) * (outer - 0.5))
			var pb := Vector3(sin(a) * (rad * 0.36), wall_h + 3.2, cos(a) * (rad * 0.36))
			place.beam(pa, pb, 0.65, 0.65, hub_def.trim)
		_ring_slab(place, wall_h + 3.0, rad * 0.35, rad * 0.46, 0.7, hub_def.trim, 12)


func _build_landmarks(place: Place, r: RandomNumberGenerator, rad: float, _mid_r: float, mid_h: float, top_h: float) -> void:
	# Compact centerpiece (radius <= 2.4m so East/West stair feet at x=±4.0 are 100% clear!)
	match hub_def.id:
		"castle":
			place.turned(Vector3.ZERO, [[2.4, 0.0], [2.4, 0.65]], hub_def.trim, 12)
			place.turned(Vector3(0, 0.65, 0), [[1.1, 0.0], [0.95, 1.4]], hub_def.pillar, 10)
			place.turned(Vector3(0, 2.05, 0), [[1.6, 0.0], [1.6, 0.25]], hub_def.trim, 12)
			place.prop("ultimate_modular_ruins/statue_stag", Vector3(0, 2.3, 0), 0.0, 2.6, "box")
		"tree":
			place.turned(Vector3.ZERO, [[2.1, 0.0], [1.7, top_h + 8.0]], "tree bark *#5a3e28", 10)
			for k in 6:
				var a := k * TAU / 6.0 + 0.25
				var b_end := Vector3(sin(a) * (rad * 0.72), mid_h + 3.4, cos(a) * (rad * 0.72))
				place.beam(Vector3(sin(a) * 1.6, mid_h + 1.2, cos(a) * 1.6), b_end, 0.65, 0.55, "tree bark *#5e422a", false)
				if k % 2 == 0:
					Look.lamp("lantern", self, b_end + Vector3(0, -0.7, 0), {"color": Color("b8ff78"), "power": 2.4, "reach": 15.0})
			for k in 5:
				var a := k * 1.3
				place.prop("stylized_nature_megakit/mushroom_common", Vector3(sin(a) * 2.1, 1.2 + k * 1.9, cos(a) * 2.1), a, 1.35, "none")
		"station":
			place.turned(Vector3.ZERO, [[2.3, 0.0], [2.3, 0.45]], "metal *#526478", 10)
			place.turned(Vector3(0, 0.45, 0), [[1.5, 0.0], [1.5, 0.2]], place.glow(Color("48e2ff"), 2.4), 10)
			place.prop("crystal/stylized_crystal_0a0c75da", Vector3(0, 0.65, 0), 0.3, 2.6, "box")
			if _seen:
				# Rotating glowing holographic orrery rings high above the central spire!
				for rk in 2:
					var orn := Node3D.new()
					orn.position = Vector3(0, 3.6 + rk * 1.4, 0)
					var om := Make.new()
					om.color = Color("58e8ff") if rk == 0 else Color("ffe070")
					om.ring("glow", Transform3D(Basis(Vector3.RIGHT, 0.35 if rk == 0 else -0.45), Vector3.ZERO), 3.4 - rk * 0.8, 0.08, 28)
					orn.add_child(om.node())
					add_child(orn)
					gear_nodes.append([orn, 0.55 if rk == 0 else -0.8])
		"ship":
			place.box(Vector3(0, 0.0, 3.8), Vector3(2.8, 0.35, 1.8), hub_def.trim)
			place.prop("pirate_kit/prop_anchor", Vector3(-3.6, 0.0, 4.6), 0.6, 1.5, "box")
			place.prop("pirate_kit/prop_cannon", Vector3(3.8, 0.0, 4.2), -1.1, 1.4, "box")
			for s in [-1.0, 1.0]:
				place.beam(Vector3(s * rad * 0.52, top_h + 9.0, 0.0), Vector3(s * (rad - 1.0), top_h + 1.5, 4.5), 0.16, 0.16, "wood *#604026", false)
				place.beam(Vector3(s * rad * 0.52, top_h + 9.0, 0.0), Vector3(s * (rad - 1.0), top_h + 1.5, -4.5), 0.16, 0.16, "wood *#604026", false)
		"clockwork":
			place.turned(Vector3.ZERO, [[2.4, 0.0], [2.4, 0.32]], hub_def.trim, 16)
			# Floor brass clock-face ring & sweeping hands!
			if _seen:
				var cm := Make.new()
				cm.color = Make.COLORS.gold
				cm.ring("gold", Vector3(0, 0.04, 0), 5.8, 0.14, 32)
				cm.ring("gold", Vector3(0, 0.04, 0), 9.6, 0.10, 32)
				for h_i in 12:
					var ha := TAU * h_i / 12.0
					cm.box("gold", Transform3D(Basis(Vector3.UP, ha), Vector3(sin(ha) * 5.2, 0.05, cos(ha) * 5.2)), Vector3(0.22, 0.06, 0.8), 0.02)
				add_child(cm.node())
			for k in 2:
				var g := Lib.make("gear/simple_gear_48c52f2e", 2.8 - k * 0.7)
				if g:
					g.position = Vector3(0, 0.35 + k * 0.16, 0)
					g.rotation.x = PI * 0.5
					add_child(g)
					gear_nodes.append([g, 0.42 * (1.0 if k % 2 == 0 else -1.5)])
			for s in [-1.0, 1.0]:
				var wg := Lib.make("gear/simple_gear_48c52f2e", 5.6)
				if wg:
					wg.position = Vector3(s * (rad - 0.6), mid_h + 2.6, -rad * 0.36)
					wg.rotation.y = s * PI * 0.5
					add_child(wg)
					gear_nodes.append([wg, s * 0.32])
		"volcano":
			place.turned(Vector3.ZERO, [[1.5, 0.0], [1.3, 1.1]], "granite *#564a4a", 8)
			place.prop("cubeworldkit/big_crystal", Vector3(0, 1.1, 0), 0.4, 3.2, "box")
			Look.lamp("hearth", self, Vector3(0, 0.4, 0), {"color": Color("ff7830"), "power": 3.4, "reach": 22.0})
			for k in 4:
				var a := k * PI * 0.5
				var bp := Vector3(sin(a) * 6.8, 0.1, cos(a) * 6.8)
				Look.lamp("fire", self, bp + Vector3(cos(a) * 1.9, 0.7, -sin(a) * 1.9), {"color": Color("ff8030"), "power": 2.0, "reach": 10.0})

	# Concentric inlaid medallion ring on ground floor & vibrant grand carpet runners!
	if hub_def.id != "volcano":
		if _seen:
			var fm := Make.new()
			fm.color = hub_def.accent
			fm.ring("gold", Vector3(0, 0.03, 0), 4.6, 0.09, 28)
			fm.ring("gold", Vector3(0, 0.03, 0), 10.6, 0.08, 32)
			add_child(fm.node())
		var rug_s := "carpet *#b43038" if hub_def.id in ["castle", "clockwork"] else "carpet *#2c789c" if hub_def.id == "station" else "carpet *#3e8448"
		for ang_r in [0.0, PI * 0.78, PI, PI * 1.22]:
			var dir := Vector3(sin(ang_r), 0, cos(ang_r))
			place.box(dir * (rad * 0.44), Vector3(2.3, 0.04, rad * 0.60), rug_s, ang_r)
	# Grand overhead atrium light ring so every hall is rich, luminous & readable from ground to crown!
	Look.lamp("glow", self, Vector3(0, mid_h + 3.2, 0), {"color": hub_def.accent.lerp(Color.WHITE, 0.68), "power": 3.6, "reach": 30.0})
	Look.lamp("glow", self, Vector3(0, top_h + 3.8, -5.0), {"color": Color("fff4dc"), "power": 3.0, "reach": 28.0})

	var props: Array = hub_def.props
	for i in 8:
		var a := TAU * (i + 0.5) / 8.0
		var p := Vector3(sin(a) * (rad - 0.4), 0.05, cos(a) * (rad - 0.4))
		place.prop(props[i % props.size()], p, atan2(-sin(a), -cos(a)), r.randf_range(1.6, 2.4), "none")
	for i in 6:
		var a := TAU * (i + 0.5) / 6.0
		var p := Vector3(sin(a) * (rad - 0.4), mid_h + 0.05, cos(a) * (rad - 0.4))
		place.prop(props[(i + 1) % props.size()], p, atan2(-sin(a), -cos(a)), r.randf_range(1.5, 2.2), "none")


func _ring_slab(place: Place, y_top: float, r_in: float, r_out: float, thick: float, surf: String, sides: int) -> void:
	for i in sides:
		var a0 := TAU * i / sides
		var a1 := TAU * (i + 1) / sides
		var am := (a0 + a1) * 0.5
		var r_mid := (r_in + r_out) * 0.5
		var w := 2.0 * r_out * sin(PI / sides) + 0.55
		var d := (r_out - r_in) + 0.3
		var pos := Vector3(sin(am) * r_mid, y_top - thick, cos(am) * r_mid)
		place.box(pos, Vector3(w, thick, d), surf, atan2(-sin(am), -cos(am)))


func _build_straight_stair(place: Place, tag: String, from_p: Vector3, to_p: Vector3, width: float, spot_a: String, spot_b: String) -> void:
	var diff := to_p - from_p
	var flat := Vector3(diff.x, 0, diff.z)
	var dist := flat.length()
	var rise := diff.y
	var steps := maxi(10, int(rise / 0.28))
	var yaw := atan2(-flat.x, -flat.z)
	var fwd := flat.normalized()
	var step_d := dist / steps
	var step_h := rise / steps
	for k in steps:
		var frac := (float(k) + 0.5) / steps
		var h := (k + 1) * step_h
		var pos := Vector3(from_p.x, from_p.y, from_p.z) + fwd * (frac * dist)
		place.box(Vector3(pos.x, from_p.y, pos.z), Vector3(width, h, step_d + 0.14), hub_def.stairs, yaw)
	var side := fwd.cross(Vector3.UP).normalized() * (width * 0.5 + 0.08)
	for s in [-1.0, 1.0]:
		place.beam(from_p + side * s + Vector3(0, 0.9, 0), to_p + side * s + Vector3(0, 0.9, 0), 0.14, 0.14, hub_def.rail)
	var foot_spot := tag + "_foot"
	var mid_spot := tag + "_mid"
	var head_spot := tag + "_head"
	place.spot(foot_spot, from_p - fwd * 0.8 + Vector3(0, 0.1, 0), 1.6)
	place.spot(mid_spot, from_p.lerp(to_p, 0.5) + Vector3(0, 0.15, 0), 1.6)
	place.spot(head_spot, to_p + fwd * 0.8 + Vector3(0, 0.1, 0), 1.6)
	place.road(spot_a, foot_spot, "walk")
	place.road(foot_spot, mid_spot, "walk")
	place.road(mid_spot, head_spot, "walk")
	place.road(head_spot, spot_b, "walk")


func _make_portal(idx: int, pos: Vector3, yaw: float, inward: Vector3, need: int, winfo: Dictionary, place: Place, near_spot: String) -> Dictionary:
	var root := Node3D.new()
	root.name = "Portal_%d" % idx
	root.position = pos
	root.rotation.y = yaw
	add_child(root)

	var c_sky: Color = winfo.biome.sky_c
	var c_land: Color = winfo.biome.land_c
	var c_accent: Color = c_sky.lerp(c_land, 0.4).lightened(0.2)
	var glass_mat: ShaderMaterial = null
	var lock_vis := Node3D.new()
	var crown_vis := Node3D.new()
	var sign_lbl: Label3D = null

	if _seen:
		var m := Make.new()
		match portal_form:
			"well":
				var wm := Lib.make("well/stylized_well_d27868fe", 2.2)
				if wm:
					wm.position = Vector3(0, 0, -0.3)
					root.add_child(wm)
				m.color = hub_def.accent
				m.ring("gold", Vector3(0, 0.85, -0.3), 0.72, 0.06, 20)
				root.add_child(m.node())
				glass_mat = _add_portal_glass(root, c_sky, c_land, c_accent, "well")
			"mirror":
				var mm := Lib.make("mirror/magic_mirror_184baa16", 3.1)
				if mm:
					mm.position = Vector3(0, 0, 0.15)
					mm.scale = Vector3(1.6, 1.0, 1.2)
					root.add_child(mm)
				m.color = Make.COLORS.gold
				m.box("gold", Vector3(0, 0.08, 0.0), Vector3(2.4, 0.16, 0.9), 0.04)
				root.add_child(m.node())
				glass_mat = _add_portal_glass(root, c_sky, c_land, c_accent, "mirror")
			"picture":
				m.color = Make.COLORS.gold
				var pw := 2.75
				var ph := 2.25
				var sill := 0.50
				for a in 4:
					var b := Basis(Vector3.BACK, PI * 0.5 * a)
					var w := pw if a % 2 == 0 else ph
					var hh := ph if a % 2 == 0 else pw
					m.box("gold", Transform3D(b, Vector3(0, sill + ph * 0.5, 0) + b * Vector3(0, hh * 0.5 + 0.09, 0)), Vector3(w + 0.40, 0.22, 0.26), 0.05)
				m.color = Color("5c4430")
				m.box("wood", Vector3(0, 0.24, 0.05), Vector3(pw + 0.55, 0.48, 0.55), 0.04)
				root.add_child(m.node())
				glass_mat = _add_portal_glass(root, c_sky, c_land, c_accent, "picture")
			_:
				m.color = Color("6a6270")
				for sx in [-1.0, 1.0]:
					m.box("stone", Vector3(sx * 1.15, 1.45, 0.0), Vector3(0.38, 2.9, 0.55), 0.06)
				m.box("stone", Vector3(0, 3.05, 0.0), Vector3(2.85, 0.42, 0.65), 0.07)
				m.color = hub_def.accent
				m.box("gold", Vector3(0, 0.06, -0.1), Vector3(2.5, 0.12, 0.9), 0.02)
				root.add_child(m.node())
				glass_mat = _add_portal_glass(root, c_sky, c_land, c_accent, "door")

		var lm := Make.new()
		lm.color = Color("3a3e48")
		for bx in [-0.65, -0.22, 0.22, 0.65]:
			lm.tube("metal", Vector3(bx, 0.1, -0.35), Vector3(bx, 2.65, -0.35), 0.045, 8)
		lm.color = Make.COLORS.gold
		lm.box("gold", Vector3(0, 1.4, -0.45), Vector3(0.55, 0.48, 0.16), 0.05)
		lock_vis.add_child(lm.node())
		root.add_child(lock_vis)

		var cm := Make.new()
		cm.color = Make.COLORS.gold
		cm.cut("gold", Vector3(0, 3.55, -0.2), Make.star(0.42, 0.52), 0.16, 0.05)
		crown_vis.add_child(cm.node())
		crown_vis.visible = false
		root.add_child(crown_vis)

		sign_lbl = Label3D.new()
		sign_lbl.position = Vector3(0, 3.45, -0.35)
		sign_lbl.font_size = 44
		sign_lbl.outline_size = 14
		sign_lbl.pixel_size = 0.0055
		sign_lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		sign_lbl.outline_modulate = Color(0.08, 0.06, 0.1)
		sign_lbl.width = 720
		sign_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD
		root.add_child(sign_lbl)

	var enter_pos := pos + inward * 0.45
	var return_pos := pos + inward * 2.55 + Vector3(0, 0.1, 0)
	var pspot := "hub_portal_%d" % idx
	var pre_spot := "hub_portal_pre_%d" % idx
	place.spot(pre_spot, return_pos, 1.6)
	place.spot(pspot, enter_pos, 1.4)
	place.road(near_spot, pre_spot, "walk")
	place.road(pre_spot, pspot, "walk")

	var entry := {
		"idx": idx,
		"node": root,
		"spot": pspot,
		"enter_pos": enter_pos,
		"return_pos": return_pos,
		"return_yaw": yaw,
		"need": need,
		"open": need <= 0,
		"cleared": false,
		"glass_mat": glass_mat,
		"lock_vis": lock_vis,
		"crown_vis": crown_vis,
		"sign_lbl": sign_lbl,
		"world_info": winfo,
	}
	Yard.thing(root, winfo.biome.name, {"good": true, "use": true, "size": Vector3(2.2, 2.8, 0.8)})
	refresh_portal(entry)
	return entry


func _add_portal_glass(root: Node3D, sky_c: Color, land_c: Color, accent: Color, form: String) -> ShaderMaterial:
	var mi := MeshInstance3D.new()
	var mat := ShaderMaterial.new()
	mat.shader = Shader.new()
	if form == "picture":
		var q := QuadMesh.new()
		q.size = Vector2(2.65, 2.15)
		mi.mesh = q
		mi.position = Vector3(0, 1.62, -0.06)
		mat.shader.code = """shader_type spatial; render_mode cull_disabled;
uniform vec3 sky : source_color; uniform vec3 land : source_color; uniform vec3 accent : source_color; uniform float open_k = 1.0;
float hill(float x, float k) { return 0.5 + 0.5 * sin(x * (3.2 + k) + k * 1.7) * 0.55 + 0.18 * sin(x * 7.5 + k); }
void fragment() {
	vec2 u = UV; float r = length(u - 0.5);
	u += normalize(u - 0.5 + 0.0001) * sin(r * 28.0 - TIME * 5.0) * 0.006 * open_k;
	vec3 c = mix(sky * 1.15, sky * 0.72 + 0.18, u.y);
	c = mix(c, vec3(1.0, 0.95, 0.72), smoothstep(0.11, 0.085, length((u - vec2(0.75, 0.25)) * vec2(1.2, 1.0))));
	c = mix(c, mix(land, sky, 0.42), step(1.0 - 0.58 * hill(u.x, 1.0) + 0.08, u.y));
	c = mix(c, land * 0.82, step(1.0 - 0.38 * hill(u.x + 0.5, 2.7) + 0.04, u.y));
	c = mix(c * 0.25, c, open_k);
	ALBEDO = c; EMISSION = c * (0.35 * open_k); ROUGHNESS = 0.3;
}"""
	elif form == "well":
		var cm := CylinderMesh.new()
		cm.top_radius = 0.68
		cm.bottom_radius = 0.68
		cm.height = 0.08
		mi.mesh = cm
		mi.position = Vector3(0, 0.86, -0.3)
		mat.shader.code = _swirl_shader()
	else:
		var q := QuadMesh.new()
		q.size = Vector2(1.9, 2.7)
		mi.mesh = q
		mi.position = Vector3(0, 1.42, -0.08)
		mat.shader.code = _swirl_shader()
	mat.set_shader_parameter("sky", sky_c)
	mat.set_shader_parameter("land", land_c)
	mat.set_shader_parameter("accent", accent)
	mat.set_shader_parameter("open_k", 1.0)
	mi.material_override = mat
	root.add_child(mi)
	return mat


static func _swirl_shader() -> String:
	return """shader_type spatial; render_mode cull_disabled, unshaded;
uniform vec3 sky : source_color; uniform vec3 land : source_color; uniform vec3 accent : source_color; uniform float open_k = 1.0;
void fragment() {
	vec2 p = UV * 2.0 - 1.0; float r = length(p);
	float a = atan(p.y, p.x) + 3.2 / (r + 0.35) - TIME * 1.8 * (0.2 + 0.8 * open_k);
	float s = 0.5 + 0.5 * sin(a * 3.0 + r * 6.0);
	float q = 0.5 + 0.5 * sin(a * 5.0 - r * 8.0 + TIME * 1.4);
	vec3 c = mix(land * 0.5, accent * 1.35, s * s);
	c += sky * pow(q * s, 3.0) * 0.9 + vec3(1.0) * smoothstep(0.32, 0.0, r) * 0.55;
	c = mix(vec3(0.12, 0.12, 0.16), c, open_k);
	ALBEDO = c; ALPHA = smoothstep(1.05, 0.85, r) * 0.94;
}"""


func _build_final_sanctum_gate(pos: Vector3, yaw: float, inward: Vector3, final_need: int, place: Place, near_spot: String) -> void:
	var root := Node3D.new()
	root.name = "FinalSanctumGate"
	root.position = pos
	root.rotation.y = yaw
	add_child(root)

	var glass_mat: ShaderMaterial = null
	var lock_vis := Node3D.new()
	var lbl: Label3D = null
	var brazier_flame := Node3D.new()

	if _seen:
		var m := Make.new()
		m.color = Color("3a3446")
		for sx in [-1.0, 1.0]:
			m.box("stone", Vector3(sx * 1.7, 2.1, 0.0), Vector3(0.55, 4.2, 0.75), 0.08)
			m.color = Make.COLORS.gold
			m.ball("gold", Vector3(sx * 1.7, 4.35, 0.0), 0.34)
			m.color = Color("3a3446")
		m.box("stone", Vector3(0, 4.4, 0.0), Vector3(4.1, 0.65, 0.85), 0.08)
		m.color = Make.COLORS.gold
		m.cut("gold", Vector3(0, 4.45, -0.48), Make.star(0.55, 0.5), 0.18, 0.05)
		root.add_child(m.node())

		var mi := MeshInstance3D.new()
		var q := QuadMesh.new()
		q.size = Vector2(2.8, 3.9)
		mi.mesh = q
		mi.position = Vector3(0, 2.05, -0.05)
		glass_mat = ShaderMaterial.new()
		glass_mat.shader = Shader.new()
		glass_mat.shader.code = _swirl_shader()
		glass_mat.set_shader_parameter("sky", Color("ffd060"))
		glass_mat.set_shader_parameter("land", Color("8a1e2e"))
		glass_mat.set_shader_parameter("accent", Color("ff7a30"))
		glass_mat.set_shader_parameter("open_k", 0.0)
		mi.material_override = glass_mat
		root.add_child(mi)

		var lm := Make.new()
		lm.color = Color("282a34")
		for bx in [-1.0, -0.5, 0.0, 0.5, 1.0]:
			lm.tube("metal", Vector3(bx, 0.1, -0.45), Vector3(bx, 3.9, -0.45), 0.06, 8)
		lm.color = Color("e03c32")
		lm.box("shiny", Vector3(0, 2.0, -0.55), Vector3(0.9, 0.75, 0.22), 0.06)
		lock_vis.add_child(lm.node())
		root.add_child(lock_vis)

		for sx in [-2.35, 2.35]:
			var bm := Make.new()
			bm.color = Color("46424a")
			bm.turned("metal", Vector3(sx, 0, -0.8), [[0, 0], [0.42, 0], [0.3, 0.85], [0.5, 1.05], [0.45, 1.15], [0, 1.1]], 12)
			root.add_child(bm.node())
			Look.lamp("hearth", brazier_flame, Vector3(sx, 1.25, -0.8), {"color": Color("ff8a30"), "power": 2.4, "reach": 10.0})
		brazier_flame.visible = false
		root.add_child(brazier_flame)

		lbl = Label3D.new()
		lbl.position = Vector3(0, 5.2, -0.4)
		lbl.font_size = 50
		lbl.outline_size = 16
		lbl.pixel_size = 0.0062
		lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lbl.outline_modulate = Color(0.08, 0.04, 0.04)
		lbl.modulate = Color("ffd868")
		root.add_child(lbl)

	var enter_pos := pos + inward * 0.65
	var return_pos := pos + inward * 3.0 + Vector3(0, 0.1, 0)
	place.spot("hub_final_pre", return_pos, 1.8)
	place.spot("hub_final_gate", enter_pos, 1.6)
	place.road(near_spot, "hub_final_pre", "walk")
	place.road("hub_final_pre", "hub_final_gate", "walk")

	final_gate = {
		"node": root,
		"spot": "hub_final_gate",
		"enter_pos": enter_pos,
		"return_pos": return_pos,
		"return_yaw": yaw,
		"need": final_need,
		"open": false,
		"glass_mat": glass_mat,
		"lock_vis": lock_vis,
		"label": lbl,
		"brazier_flame": brazier_flame,
	}
	Yard.thing(root, "Final Sanctum", {"good": true, "use": true, "size": Vector3(3.6, 4.4, 1.0)})
	refresh_final(0)


func refresh_portal(p: Dictionary) -> void:
	if is_instance_valid(p.lock_vis):
		p.lock_vis.visible = not p.open
	if is_instance_valid(p.crown_vis):
		p.crown_vis.visible = p.cleared
	if p.glass_mat:
		p.glass_mat.set_shader_parameter("open_k", 1.0 if p.open else 0.0)
	if is_instance_valid(p.sign_lbl):
		var wn: String = p.world_info.biome.name
		var ds: String = p.world_info.deed.short
		if p.cleared:
			p.sign_lbl.text = "★ %s\nCLEARED" % wn
			p.sign_lbl.modulate = Color("8cff9c")
		elif p.open:
			p.sign_lbl.text = "%s\n%s" % [wn, ds]
			p.sign_lbl.modulate = Color("fff6dc")
		else:
			p.sign_lbl.text = "%s\nLOCKED (%d %s)" % [wn, p.need, lex.stars]
			p.sign_lbl.modulate = Color("ffb090")


func refresh_final(have_stars: int) -> void:
	var was_open: bool = final_gate.open
	final_gate.open = have_stars >= final_gate.need
	if is_instance_valid(final_gate.lock_vis):
		final_gate.lock_vis.visible = not final_gate.open
	if is_instance_valid(final_gate.brazier_flame):
		final_gate.brazier_flame.visible = final_gate.open
	if final_gate.glass_mat:
		final_gate.glass_mat.set_shader_parameter("open_k", 1.0 if final_gate.open else 0.0)
	if is_instance_valid(final_gate.label):
		if final_gate.open:
			final_gate.label.text = "FINAL SANCTUM — OPEN!\nFace the Strong One"
			final_gate.label.modulate = Color("ffe668")
		else:
			final_gate.label.text = "FINAL SANCTUM\nNeeds %d / %d %s" % [have_stars, final_gate.need, lex.stars]
			final_gate.label.modulate = Color("ff9a78")
	if final_gate.open and not was_open and _seen:
		Look.burst("magic", final_gate.node.global_position + Vector3(0, 2.0, 0), {"size": 1.6, "color": Color("ffd850")})


func update_unlocks(have_stars: int) -> Array:
	var newly := []
	for p in portals:
		if not p.open and have_stars >= p.need:
			p.open = true
			refresh_portal(p)
			newly.append(p.world_info.biome.name)
			if _seen:
				Look.burst("shine", p.node.global_position + Vector3(0, 1.6, 0), {"size": 1.4})
	refresh_final(have_stars)
	return newly


func _spawn_loose_hub_props(r: RandomNumberGenerator, mid_h: float) -> void:
	# Light pushable barrels & crates along carpets, Tier 1 thresholds & stair approaches (clear of spawn camera frame 1!)
	var spots_loose := [
		Vector3(-1.05, 0.05, 4.6), Vector3(1.05, 0.05, 4.6),
		Vector3(3.6, 0.05, 0.35), Vector3(-3.6, 0.05, 0.35),
		Vector3(0.0, 0.05, -6.2), Vector3(0.7, 0.05, -13.2), Vector3(-0.7, 0.05, -13.2),
		Vector3(8.5, 0.05, -10.8), Vector3(-8.5, 0.05, -10.8),
		Vector3(12.2, mid_h + 0.05, -0.4), Vector3(-12.2, mid_h + 0.05, -0.4),
	]
	for i in spots_loose.size():
		var kind: String = hub_def.loose[i % hub_def.loose.size()]
		var rb := make_loose_body(kind, r, 4.5 + r.randf_range(0.0, 2.2))
		rb.position = spots_loose[i] + Vector3(r.randf_range(-0.18, 0.18), 0.0, r.randf_range(-0.18, 0.18))
		add_child(rb)


static func make_loose_body(kind: String, r: RandomNumberGenerator, mass_kg := 12.0) -> RigidBody3D:
	var rb := RigidBody3D.new()
	rb.name = "Loose_%s" % kind
	rb.mass = mass_kg
	rb.collision_layer = 8
	rb.collision_mask = 1 | 2 | 4 | 8
	rb.add_to_group("carry")
	rb.add_to_group("weight")
	var col := CollisionShape3D.new()
	var model_id := "dungeon_remastered/barrel_large" if kind == "barrel" else "medieval_hexagon/crate_a_small"
	var tall := 0.72 if kind == "barrel" else 0.66
	var m := Lib.make(model_id, tall)
	if m == null:
		var mm := Make.new()
		mm.color = Color("9a6636")
		mm.box("wood", Vector3(0, 0.33, 0), Vector3(0.66, 0.66, 0.66), 0.03)
		m = mm.node()
	rb.add_child(m)
	if kind == "barrel":
		var cy := CylinderShape3D.new()
		cy.radius = 0.30
		cy.height = tall
		col.shape = cy
	else:
		var bx := BoxShape3D.new()
		bx.size = Vector3(0.64, tall, 0.64)
		col.shape = bx
	col.position.y = tall * 0.5
	rb.add_child(col)
	rb.rotation.y = r.randf() * TAU
	return rb


func _physics_process(d: float) -> void:
	_clock += d
	for g in gear_nodes:
		if is_instance_valid(g[0]):
			g[0].rotation.z += g[1] * d
	for p in portals:
		if is_instance_valid(p.crown_vis) and p.crown_vis.visible:
			p.crown_vis.rotation.y += 1.8 * d
