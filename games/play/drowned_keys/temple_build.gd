extends Node3D
## Builds the 3D sunken temple architecture, central 3-story Water Atrium,
## dynamic water system, Round Water Hall, lighting, props, and Yard navigation graph.

const MeshBuilder := preload("res://play/drowned_keys/temple_mesh.gd")
const Look := preload("res://kit/look.gd")
const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Gen := preload("res://play/drowned_keys/temple_gen.gd")

const CELL := Gen.CELL
const FLOOR_H := Gen.FLOOR_H
const SLAB := Gen.SLAB
const WALL_T := Gen.WALL_T
const WATER_Y := Gen.WATER_Y

var seen := DisplayServer.get_name() != "headless"
var place: Node3D
var game: Node
var plan: Dictionary
var gen: RefCounted

# Dynamic water nodes
var water_plane: MeshInstance3D
var water_zone: Area3D
var water_shape: BoxShape3D
var water_lilies := []
var loose_props := []  # Real RigidBody3D barrels/crates (buoyant in Atrium + knockable in rooms!)
var gauge_rings := []  # 3 glowing bands on Atrium obelisk (LOW/MID/HIGH)
var underwater_rect: ColorRect
var water_y_now: float = WATER_Y[1]
var water_y_target: float = WATER_Y[1]
var temple_aabb: AABB
var did_float := false

# Spot helpers for dynamic road gating
var door_nodes := {}  # link_id -> TempleDoor
var barrier_nodes := {}  # room_id -> ToolBarrier


# ---- Real RigidBody3D Loose Temple Props (Buoyant Barrels & Knockable Dungeon Kegs/Crates) ---------------------------
class TempleLooseProp extends RigidBody3D:
	var buoyant := false
	var knocked := false
	var home_y := 0.0

	func setup(model_id: String, at: Vector3, tall: float, is_buoyant: bool) -> void:
		buoyant = is_buoyant
		home_y = at.y
		mass = 12.0 if is_buoyant else 5.0
		linear_damp = 1.6 if is_buoyant else 0.7
		angular_damp = 2.0 if is_buoyant else 1.1
		can_sleep = true
		collision_layer = 8
		collision_mask = 1 | 2 | 8
		position = at
		add_to_group(&"loose_prop")
		var cs := CollisionShape3D.new()
		var cyl := CylinderShape3D.new()
		cyl.radius = tall * 0.36
		cyl.height = tall * 0.92
		cs.shape = cyl
		cs.position.y = cyl.height * 0.5
		add_child(cs)
		if Marks.seen:
			var m := Lib.make(model_id, tall)
			if m:
				add_child(m)
		if is_buoyant:
			freeze = true  # Rests calmly on water surface until water changes or struck!

	func take_hit(_share := 0.25, from = null, _why := "", push := 6.0) -> bool:
		freeze = false
		sleeping = false
		var at: Vector3 = from.global_position if from is Node3D else (from if from is Vector3 else global_position - Vector3(0, 0, 1))
		var away := Vector3(global_position.x - at.x, 0.35, global_position.z - at.z).normalized()
		apply_central_impulse(away * maxf(push, 5.5) * mass * 0.75)
		apply_torque_impulse(Vector3(away.z, 0.4, -away.x) * mass * 1.4)
		Marks.burst(get_parent(), global_position + Vector3(0, 0.5, 0), "dust", 0.9)
		if not knocked:
			knocked = true
			Yard.did("topple")
		return true


func build_temple(game_: Node, gen_: RefCounted, plan_: Dictionary, r: RandomNumberGenerator) -> void:
	game = game_
	gen = gen_
	plan = plan_
	var theme: Dictionary = plan.theme

	# Dress atmosphere & lighting with kit/look.gd
	Look.dress(game, r, {
		"where": "room",
		"light": theme.light,
		"style": theme.style,
		"weather": theme.get("weather", "motes"),
		"fill": 1.15,
		"self": 0.65,
	})

	place = MeshBuilder.new()
	add_child(place)

	# Build lookup grid of world cells per floor (excluding boss_hall)
	var wgrid := [{}, {}, {}]
	var min_c := Vector2i(999, 999)
	var max_c := Vector2i(-999, -999)
	for m in plan.rooms:
		if m.kind == "boss_hall":
			continue
		for lv in m.levels:
			var fl: int = m.floor + lv
			for wc in m.world_cells:
				wgrid[fl][wc] = m.id
				min_c = Vector2i(mini(min_c.x, wc.x), mini(min_c.y, wc.y))
				max_c = Vector2i(maxi(max_c.x, wc.x), maxi(max_c.y, wc.y))

	# Map of door links keyed by [floor, cell_a, cell_b]
	var link_map := {}
	for l in plan.links:
		var ca: Vector2i = l.world_cell
		var cb: Vector2i = ca + l.world_dir
		link_map[[l.floor, ca, cb]] = l
		link_map[[l.floor, cb, ca]] = l

	# 1. Build Central 3-Story Water Atrium
	_build_atrium(theme)

	# 2. Build all regular rooms (floors, ceilings, pits, stairs, props, torches)
	for m in plan.rooms:
		if m.kind in ["atrium", "boss_hall"]:
			continue
		_build_room(m, theme, r)

	# 3. Build shared & exterior walls across all 3 floors with arched doorways
	_build_all_walls(wgrid, link_map, theme)

	# 4. Build the Round Water Hall (Master Boss Arena)
	_build_round_water_hall(theme)

	# 5. Finalize static batched meshes & collisions!
	place.done()

	# 6. Build Dynamic Temple Water System (excluding boss hall)
	_build_water_system(min_c, max_c, theme)

	# 6b. Populate real RigidBody3D buoyant barrels in the Atrium water well & knockable kegs/crates in key rooms!
	_spawn_loose_props()

	# 7. Register all Yard spots & dynamic roads!
	_register_navigation()


func _build_atrium(theme: Dictionary) -> void:
	var wf = theme.wall
	var fl = theme.floor
	var tr = theme.trim
	var st = theme.stairs
	var ce = theme.ceil

	# Level 0 full stone basin floor (16x16 m, X in [-8..8], Z in [-8..8])
	place.box(Vector3(0, -SLAB, 0), Vector3(16.0, SLAB, 16.0), fl)
	# Raised central carved dais for Water-Level Gauge Obelisk
	place.box(Vector3(0, 0.0, 0), Vector3(3.4, 0.35, 3.4), tr)
	place.pillar(Vector3(0, 0.35, 0), 13.8, 1.35, tr, 8)
	if seen:
		# Glowing water-level gauge rings on the central obelisk!
		for i in 3:
			var ym: float = [1.4, 5.4, 10.4][i]
			var m := Make.new()
			m.color = Color("35e8ff")
			m.ring("glow", Vector3(0, ym, 0), 0.92, 0.11, 16)
			var rn := m.node()
			add_child(rn)
			gauge_rings.append(rn)
		# Ornate crown crystal atop obelisk
		var cm := Make.new()
		cm.color = theme.accent_color
		cm.turned("glow", Vector3(0, 14.15, 0), [[0, 0], [0.55, 0.45], [0, 1.1]], 6)
		add_child(cm.node())

	# 4 grand fluted columns rising from Y = 0 to Y = 15 around the central water well
	for sx in [-5.3, 5.3]:
		for sz in [-5.3, 5.3]:
			place.pillar(Vector3(sx, 0.0, sz), FLOOR_H * 3.0 - SLAB, 0.95, tr, 12)

	# Level 1 perimeter walkways (Y = 5.0, width 2.7m along all 4 sides, leaving central 10.6x10.6 open shaft!)
	var w_out := 8.0
	var w_in := 5.3
	var strip := w_out - w_in  # 2.7m
	var mid := (w_out + w_in) * 0.5  # 6.65m
	# North & South strips (full 16m width)
	place.box(Vector3(0, FLOOR_H - SLAB, -mid), Vector3(16.0, SLAB, strip), fl)
	place.box(Vector3(0, FLOOR_H - SLAB, mid), Vector3(16.0, SLAB, strip), fl)
	# East & West strips (between North & South strips)
	place.box(Vector3(-mid, FLOOR_H - SLAB, 0), Vector3(strip, SLAB, w_in * 2.0), fl)
	place.box(Vector3(mid, FLOOR_H - SLAB, 0), Vector3(strip, SLAB, w_in * 2.0), fl)

	# Level 0 -> Level 1 Grand Stone Staircase (in canonical +Z inner edge, rotated cleanly!)
	var sf: Vector3 = gen.xform_point(Vector3(-3.6, 0.0, 4.1))
	var sh: Vector3 = gen.xform_point(Vector3(3.6, FLOOR_H, 4.1))
	place.stairs(sf, sh, 2.2, st, {"side": tr, "solid": true})
	# Landing connecting stair head to canonical +X Level 1 gallery
	var ld_c: Vector3 = gen.xform_point(Vector3(4.5, FLOOR_H - SLAB, 4.1))
	place.box(ld_c, Vector3(2.0, SLAB, 2.2), fl)

	# Submerged gentle swim-out ramp on canonical -Z inner edge for Level 1 (MID water Y=4.65 -> 5.0!)
	var sr1_f: Vector3 = gen.xform_point(Vector3(0.0, 3.0, -2.5))
	var sr1_h: Vector3 = gen.xform_point(Vector3(0.0, FLOOR_H, -5.3))
	place.stairs(sr1_f, sr1_h, 3.0, st, {"side": tr, "solid": false})

	# Carved stone railings on Level 1 inner well edges (low 0.72m so camera sees cleanly over them, wide opening at stairs & ramp!)
	var r_pts_e := [gen.xform_point(Vector3(5.3, FLOOR_H, -5.0)), gen.xform_point(Vector3(5.3, FLOOR_H, 2.7))]
	var r_pts_w := [gen.xform_point(Vector3(-5.3, FLOOR_H, -5.0)), gen.xform_point(Vector3(-5.3, FLOOR_H, 5.0))]
	var r_pts_s := [gen.xform_point(Vector3(-5.0, FLOOR_H, 5.3)), gen.xform_point(Vector3(3.4, FLOOR_H, 5.3))]
	var r_pts_n1 := [gen.xform_point(Vector3(-5.0, FLOOR_H, -5.3)), gen.xform_point(Vector3(-1.7, FLOOR_H, -5.3))]
	var r_pts_n2 := [gen.xform_point(Vector3(1.7, FLOOR_H, -5.3)), gen.xform_point(Vector3(5.0, FLOOR_H, -5.3))]
	for rp in [r_pts_e, r_pts_w, r_pts_s, r_pts_n1, r_pts_n2]:
		place.railing(rp, tr, "wall", 0.72)

	# Level 2 TWO DISCONNECTED BALCONIES (canonical +X Sluice Balcony & -X High-Tide Balcony!)
	var bal_e: Vector3 = gen.xform_point(Vector3(mid, FLOOR_H * 2.0 - SLAB, 0.0))
	var bal_w: Vector3 = gen.xform_point(Vector3(-mid, FLOOR_H * 2.0 - SLAB, 0.0))
	var sz_e := Vector3(strip, SLAB, 10.6) if (gen.rot % 2 == 0) else Vector3(10.6, SLAB, strip)
	place.box(bal_e, sz_e, fl)
	place.box(bal_w, sz_e, fl)

	# Wide gentle Swim Ramps descending from both Level 2 balconies into the Atrium water (Y=8.3 -> 10.0)!
	place.stairs(gen.xform_point(Vector3(2.8, 8.3, 0.0)), gen.xform_point(Vector3(5.3, FLOOR_H * 2.0, 0.0)), 3.2, st, {"side": tr, "solid": false})
	place.stairs(gen.xform_point(Vector3(-2.8, 8.3, 0.0)), gen.xform_point(Vector3(-5.3, FLOOR_H * 2.0, 0.0)), 3.2, st, {"side": tr, "solid": false})

	# Railings flanking the Level 2 swim ramps so players don't fall off sideways
	for sgn in [-1.0, 1.0]:
		place.railing([gen.xform_point(Vector3(sgn * 5.3, FLOOR_H * 2.0, -5.2)), gen.xform_point(Vector3(sgn * 5.3, FLOOR_H * 2.0, -1.8))], tr, "wall", 0.9)
		place.railing([gen.xform_point(Vector3(sgn * 5.3, FLOOR_H * 2.0, 1.8)), gen.xform_point(Vector3(sgn * 5.3, FLOOR_H * 2.0, 5.2))], tr, "wall", 0.9)
		place.railing([gen.xform_point(Vector3(sgn * 5.3, FLOOR_H * 2.0, -5.2)), gen.xform_point(Vector3(sgn * 7.8, FLOOR_H * 2.0, -5.2))], tr, "wall", 0.9)
		place.railing([gen.xform_point(Vector3(sgn * 5.3, FLOOR_H * 2.0, 5.2)), gen.xform_point(Vector3(sgn * 7.8, FLOOR_H * 2.0, 5.2))], tr, "wall", 0.9)

	# Atrium Skylight Ceiling at Y = 15.0 with dramatic 8x8m central open skylight oculus!
	var cy := FLOOR_H * 3.0 - SLAB
	place.box(Vector3(0, cy, -6.0), Vector3(16.0, SLAB, 4.0), ce)
	place.box(Vector3(0, cy, 6.0), Vector3(16.0, SLAB, 4.0), ce)
	place.box(Vector3(-6.0, cy, 0), Vector3(4.0, SLAB, 8.0), ce)
	place.box(Vector3(6.0, cy, 0), Vector3(4.0, SLAB, 8.0), ce)
	# Overhead stone sky-beams crossing the oculus
	place.beam(Vector3(-4.2, cy + 0.15, -2.0), Vector3(4.2, cy + 0.15, -2.0), 0.35, 0.4, tr)
	place.beam(Vector3(-4.2, cy + 0.15, 2.0), Vector3(4.2, cy + 0.15, 2.0), 0.35, 0.4, tr)

	# Atrium Lighting, Wall Torches, Banners, and Waterfalls!
	var tc: Color = theme.torch_color
	place.lamp(Vector3(0, 13.5, 0), Color(0.75, 0.92, 1.0), 3.6, 22.0, true)  # Skylight shaft pool!
	place.lamp(Vector3(0, 7.8, 0), theme.accent_color.lerp(Color.WHITE, 0.35), 2.4, 18.0)
	place.lamp(Vector3(0, 2.8, 0), tc, 2.0, 16.0)
	for sx in [-7.6, 7.6]:
		for sz in [-4.0, 4.0]:
			place.torch(Vector3(sx, 7.1, sz), Vector3(-signf(sx), 0, 0), tc, absf(sz) < 5.0)
			place.torch(Vector3(sx, 2.1, sz), Vector3(-signf(sx), 0, 0), tc, false)
	for sx in [-4.0, 4.0]:
		for sz in [-7.6, 7.6]:
			place.torch(Vector3(sx, 7.1, sz), Vector3(0, 0, -signf(sz)), tc, false)
			place.prop(theme.banner, Vector3(sx, 10.6, sz - signf(sz) * 0.15), 0.0 if sz < 0 else PI, 3.0, "none")

	# Sculpted Stone Water Spouts & Grand Waterfall Curtains on the two non-balcony Level 2 walls (canonical +Z and -Z)!
	for sz_s in [-1.0, 1.0]:
		var sp: Vector3 = gen.xform_point(Vector3(0.0, 11.4, sz_s * 7.4))
		var inward: Vector3 = gen.xform_point(Vector3(0.0, 0.0, -sz_s)).normalized()
		place.box(sp - Vector3(0, 0.35, 0), Vector3(2.3, 0.85, 1.5), tr, atan2(inward.x, inward.z), "", false)
		if seen:
			var fall_mat := ShaderMaterial.new()
			fall_mat.shader = preload("res://kit/place_fall.gdshader")
			var wf_mesh := MeshInstance3D.new()
			var qm := QuadMesh.new()
			qm.size = Vector2(1.95, 11.5)
			wf_mesh.mesh = qm
			wf_mesh.material_override = fall_mat
			wf_mesh.position = sp + inward * 0.72 + Vector3(0, -5.75, 0)
			wf_mesh.rotation.y = atan2(inward.x, inward.z)
			add_child(wf_mesh)
	# Hanging temple chains in Atrium corners (deterministic & clear of walkways!)
	for sx in [-6.5, 6.5]:
		for sz in [-6.5, 6.5]:
			place.prop("mixed_bag_1/chain_hanging_a", Vector3(sx, 11.6, sz), 0.0, 3.0, "none")


func _build_room(m: Dictionary, theme: Dictionary, r: RandomNumberGenerator) -> void:
	var rect: Rect2i = m.world_rect
	var w := rect.size.x * CELL
	var d := rect.size.y * CELL
	var cx := (rect.position.x + rect.size.x * 0.5) * CELL
	var cz := (rect.position.y + rect.size.y * 0.5) * CELL
	var y: float = m.floor * FLOOR_H
	var ceil_y: float = (m.floor + m.levels) * FLOOR_H - SLAB

	# Special Floor for Stair Hall
	if m.kind == "stairs":
		_build_stair_hall(m, theme)
		return

	# Floor (with optional Abyss Pit in center for pit_lure room!)
	if m.get("has_pit", false):
		var pit := 3.4  # 3.4x3.4m central abyss pit!
		var hp := pit * 0.5
		var side_x := (w - pit) * 0.5
		var side_z := (d - pit) * 0.5
		# 4 surrounding floor strips
		place.box(Vector3(cx, y - SLAB, cz - hp - side_z * 0.5), Vector3(w, SLAB, side_z), theme.floor)
		place.box(Vector3(cx, y - SLAB, cz + hp + side_z * 0.5), Vector3(w, SLAB, side_z), theme.floor)
		place.box(Vector3(cx - hp - side_x * 0.5, y - SLAB, cz), Vector3(side_x, SLAB, pit), theme.floor)
		place.box(Vector3(cx + hp + side_x * 0.5, y - SLAB, cz), Vector3(side_x, SLAB, pit), theme.floor)
		# Deep pit walls & bottom floor 4.0m down
		var py := y - 4.0
		place.box(Vector3(cx, py - SLAB, cz), Vector3(pit + 0.8, SLAB, pit + 0.8), theme.ceil)
		place.box(Vector3(cx, py, cz - hp - 0.2), Vector3(pit + 0.4, 4.0, 0.4), theme.wall)
		place.box(Vector3(cx, py, cz + hp + 0.2), Vector3(pit + 0.4, 4.0, 0.4), theme.wall)
		place.box(Vector3(cx - hp - 0.2, py, cz), Vector3(0.4, 4.0, pit), theme.wall)
		place.box(Vector3(cx + hp + 0.2, py, cz), Vector3(0.4, 4.0, pit), theme.wall)
		# Glowing crimson pit hazard rim & carved stone masonry coping framing the pit cutout!
		place.box(Vector3(cx, y - 0.01, cz - hp - 0.14), Vector3(pit + 0.56, 0.09, 0.28), theme.trim, 0.0, "b", false)
		place.box(Vector3(cx, y - 0.01, cz + hp + 0.14), Vector3(pit + 0.56, 0.09, 0.28), theme.trim, 0.0, "b", false)
		place.box(Vector3(cx - hp - 0.14, y - 0.01, cz), Vector3(0.28, 0.09, pit), theme.trim, 0.0, "b", false)
		place.box(Vector3(cx + hp + 0.14, y - 0.01, cz), Vector3(0.28, 0.09, pit), theme.trim, 0.0, "b", false)
		place.lamp(Vector3(cx, y - 1.6, cz), Color(1.0, 0.25, 0.15), 2.4, 7.0)
		m.pit_center = Vector3(cx, y, cz)
		m.pit_half = hp
		# Spikes/darkness visual at bottom of pit
		if seen:
			var pm := Make.new()
			pm.color = Color("aa261c")
			pm.ring("glow", Vector3(cx, y + 0.04, cz), hp * 1.05, 0.07, 4)
			var pr := pm.node()
			pr.rotation.y = PI * 0.25
			add_child(pr)
	else:
		place.box(Vector3(cx, y - SLAB, cz), Vector3(w, SLAB, d), theme.floor)

	# Ceiling & overhead stone beams
	place.box(Vector3(cx, ceil_y, cz), Vector3(w, SLAB, d), theme.ceil)
	var span_x := w >= d
	var n_beams := maxi(1, int((w if span_x else d) / 4.0))
	for i in n_beams:
		var t := (i + 0.5) / n_beams
		var a := Vector3(cx - w * 0.5 + w * t, ceil_y - 0.16, cz - d * 0.5 + 0.25) if span_x else Vector3(cx - w * 0.5 + 0.25, ceil_y - 0.16, cz - d * 0.5 + d * t)
		var b := Vector3(a.x, a.y, cz + d * 0.5 - 0.25) if span_x else Vector3(cx + w * 0.5 - 0.25, a.y, a.z)
		place.beam(a, b, 0.28, 0.32, theme.trim)

	# Room lighting (warm torches + subtle ambient pool, never dark!)
	var tc: Color = theme.torch_color
	var room_tint: Color = theme.accent_color.lerp(tc, 0.5) if m.kind in ["sluice_low", "sluice_high", "tool1_sanctuary", "tool2_sanctuary", "vault"] else tc
	place.lamp(Vector3(cx, y + 3.4, cz), room_tint, 2.3, maxf(w, d) * 1.15)

	# Corner pillars, statues, altars, lanterns & mossy rocks (fast KayKit/Quaternius, clear of doors & camera!)
	var hw := w * 0.5 - 0.85
	var hd := d * 0.5 - 0.85
	var corners := [
		Vector3(cx - hw, y, cz - hd),
		Vector3(cx + hw, y, cz - hd),
		Vector3(cx - hw, y, cz + hd),
		Vector3(cx + hw, y, cz + hd),
	]
	for idx in corners.size():
		var cp: Vector3 = corners[idx]
		var to_c := Vector3(cx - cp.x, 0, cz - cp.z).normalized()
		var yaw_in := atan2(to_c.x, to_c.z)
		if _near_any_door(m, cp, 2.5):
			continue
		if m.kind in ["entry", "boss_ante", "vault", "tool1_sanctuary", "tool2_sanctuary"]:
			place.pillar(cp, FLOOR_H - SLAB, 0.55, theme.trim, 10)
			if idx % 2 == 0:
				place.torch(cp + Vector3(0, 2.2, 0), to_c * 0.34, tc, idx == 0)
			elif idx == 1 and w >= 10.0 and d >= 10.0:
				var stat: String = ["ultimate_modular_ruins/statue_fox", "ultimate_modular_ruins/statue_stag", "mixed_bag_1/idol_a"][m.id % 3]
				place.prop(stat, cp + to_c * 0.65, yaw_in, 1.55, "none")
		elif idx == 0:
			var deco: Array = [
				["ultimate_modular_ruins/statue_fox", 1.55],
				["ultimate_modular_ruins/statue_stag", 1.6],
				["statue/statue_1eda4781", 1.45],
				["mixed_bag_1/idol_a", 1.25],
				["halloween_bits/lantern_standing", 0.9],
			][m.id % 5]
			place.prop(deco[0], cp, yaw_in, deco[1], "none")
		elif idx == 2:
			var props := ["ultimatenature/rock_moss_1", "ultimatenature/rock_moss_2", "dungeon_remastered/barrel_large", "halloween_bits/lantern_standing", "dungeon_remastered/coin_stack_large"]
			var pick: String = props[(m.id * 3 + idx) % props.size()]
			var tall := 0.85 if "rock" in pick else (1.0 if "barrel" in pick else 0.72)
			place.prop(pick, cp, yaw_in, tall, "none")
		elif idx == 1:
			place.torch(cp + Vector3(0, 2.2, 0), to_c * 0.28, tc, true)
		elif idx == 3 and m.kind in ["crypt", "shrine", "gallery", "cloister", "treasury", "cistern", "sluice_low", "sluice_high"]:
			var props2 := ["ultimatenature/rock_moss_2", "mixed_bag_1/idol_b", "dungeon_remastered/barrel_large", "halloween_bits/lantern_standing"]
			place.prop(props2[m.id % props2.size()], cp, yaw_in, 0.95, "none")

	# Wall banners on free wall midpoints!
	var mid_walls := [
		[Vector3(cx, y + 1.0, cz - d * 0.5 + 0.34), 0.0],
		[Vector3(cx, y + 1.0, cz + d * 0.5 - 0.34), PI],
		[Vector3(cx - w * 0.5 + 0.34, y + 1.0, cz), PI * 0.5],
		[Vector3(cx + w * 0.5 - 0.34, y + 1.0, cz), -PI * 0.5],
	]
	for i in mid_walls.size():
		if (m.id + i) % 2 == 0 and not _near_any_door(m, mid_walls[i][0], 2.8):
			place.prop(theme.banner, mid_walls[i][0], mid_walls[i][1], 2.5, "none")

	# Clean stone floor mosaic medallions & inlaid borders across rooms (ZERO black holes!)
	if not m.get("has_pit", false):
		var mw := minf(w * 0.52, 4.2)
		var md := minf(d * 0.52, 4.2)
		if m.kind == "boss_ante":
			place.box(Vector3(cx, y - 0.01, cz), Vector3(2.8, 0.035, d - 0.8), theme.boss_floor, 0.0, "b", false)
			place.box(Vector3(cx, y - 0.015, cz), Vector3(3.3, 0.025, d - 0.4), theme.trim, 0.0, "b", false)
			place.lamp(Vector3(cx, y + 3.2, cz), Color(0.4, 0.88, 1.0), 3.0, 12.0)
		elif m.kind in ["cistern", "cloister", "sluice_low", "sluice_high", "entry", "vault", "tool1_sanctuary", "tool2_sanctuary", "map_alcove", "puzzle", "crypt", "hightide_landing"]:
			place.box(Vector3(cx, y - 0.01, cz), Vector3(mw, 0.03, md), theme.boss_floor, 0.0, "b", false)
			place.box(Vector3(cx, y - 0.018, cz), Vector3(mw + 0.45, 0.02, md + 0.45), theme.trim, 0.0, "b", false)
		else:
			place.box(Vector3(cx, y - 0.01, cz), Vector3(mw * 0.8, 0.025, md * 0.8), theme.trim, 0.0, "b", false)


func _build_stair_hall(m: Dictionary, theme: Dictionary) -> void:
	var rect: Rect2i = m.world_rect
	var w := rect.size.x * CELL
	var d := rect.size.y * CELL
	var cx := (rect.position.x + rect.size.x * 0.5) * CELL
	var cz := (rect.position.y + rect.size.y * 0.5) * CELL
	var y1 := FLOOR_H
	var y2 := FLOOR_H * 2.0
	var ceil_y := FLOOR_H * 3.0 - SLAB

	# Lower floor (L1) & top ceiling (above L2)
	place.box(Vector3(cx, y1 - SLAB, cz), Vector3(w, SLAB, d), theme.floor)
	place.box(Vector3(cx, ceil_y, cz), Vector3(w, SLAB, d), theme.ceil)

	# Wide straight staircase climbing along world_stair_dir from L1 to L2!
	var sd := Vector3(m.world_stair_dir.x, 0, m.world_stair_dir.y).normalized()
	var long_span := w if absf(sd.x) > 0.5 else d  # 3 cells = 12m
	var wide_span := d if absf(sd.x) > 0.5 else w  # 2 cells = 8m
	var foot := Vector3(cx, y1, cz) - sd * (long_span * 0.5 - 2.6)
	var head := Vector3(cx, y2, cz) + sd * (long_span * 0.5 - 3.6)
	var sw := minf(wide_span - 1.2, 4.6)
	place.stairs(foot, head, sw, theme.stairs, {"side": theme.trim, "rail": "both", "rails": theme.trim, "kind": "wall"})

	# Upper landing slab at head of stairs (3.6m deep so exit door on L2 is completely solid!)
	var land_c := Vector3(cx, y2 - SLAB, cz) + sd * (long_span * 0.5 - 1.8)
	var land_sz := Vector3(3.6, SLAB, wide_span) if absf(sd.x) > 0.5 else Vector3(wide_span, SLAB, 3.6)
	place.box(land_c, land_sz, theme.floor)

	# Guard railing on side of upper landing overlooking lower hall
	var side_v := sd.cross(Vector3.UP).normalized()
	var edge_p := head - side_v * (wide_span * 0.5 - 0.3)
	var edge_q := head - side_v * (sw * 0.5)
	if edge_p.distance_to(edge_q) > 0.3:
		place.railing([edge_p, edge_q], theme.trim, "wall", 0.9)
	edge_p = head + side_v * (sw * 0.5)
	edge_q = head + side_v * (wide_span * 0.5 - 0.3)
	if edge_p.distance_to(edge_q) > 0.3:
		place.railing([edge_p, edge_q], theme.trim, "wall", 0.9)

	# Warm stair torches
	place.lamp(Vector3(cx, y1 + 3.2, cz) - sd * 2.5, theme.torch_color, 2.2, 11.0)
	place.lamp(Vector3(cx, y2 + 3.2, cz) + sd * 2.5, theme.torch_color, 2.4, 11.0)

	m.stair_foot = foot - sd * 1.2
	m.stair_mid = (foot + head) * 0.5
	m.stair_head = head + sd * 1.6


func _build_all_walls(wgrid: Array, link_map: Dictionary, theme: Dictionary) -> void:
	for f in 3:
		var g: Dictionary = wgrid[f]
		if g.is_empty():
			continue
		var min_x := 999
		var max_x := -999
		var min_z := 999
		var max_z := -999
		for c: Vector2i in g:
			min_x = mini(min_x, c.x)
			max_x = maxi(max_x, c.x)
			min_z = mini(min_z, c.y)
			max_z = maxi(max_z, c.y)

		# Horizontal edges (along +X, facing -Z / +Z)
		for gz in range(min_z, max_z + 2):
			for gx in range(min_x, max_x + 1):
				var ca := Vector2i(gx, gz)
				var cb := Vector2i(gx, gz - 1)
				var ra: int = g.get(ca, -1)
				var rb: int = g.get(cb, -1)
				if ra == rb:
					continue
				_wall_seg(f, Vector3(gx * CELL, f * FLOOR_H, gz * CELL), Vector3((gx + 1) * CELL, f * FLOOR_H, gz * CELL), ra, rb, link_map.get([f, ca, cb]), theme)

		# Vertical edges (along +Z, facing -X / +X)
		for gx in range(min_x, max_x + 2):
			for gz in range(min_z, max_z + 1):
				var ca := Vector2i(gx, gz)
				var cb := Vector2i(gx - 1, gz)
				var ra: int = g.get(ca, -1)
				var rb: int = g.get(cb, -1)
				if ra == rb:
					continue
				_wall_seg(f, Vector3(gx * CELL, f * FLOOR_H, gz * CELL), Vector3(gx * CELL, f * FLOOR_H, (gz + 1) * CELL), ra, rb, link_map.get([f, ca, cb]), theme)


func _wall_seg(f: int, a: Vector3, b: Vector3, ra: int, rb: int, link, theme: Dictionary) -> void:
	var holes := []
	if link != null:
		var is_boss: bool = link.how == "boss_door"
		var w := 3.0 if is_boss else (2.8 if link.how == "arch" else 2.4)
		var h := 3.6 if is_boss else (3.3 if link.how == "arch" else 3.0)
		holes.append({"at": CELL * 0.5, "wide": w, "high": h, "arch": true, "frame": 0.18})
	var look := {
		"right": theme.wall if rb >= 0 else null,
		"left": theme.wall if ra >= 0 else null,
		"trim": theme.trim,
		"skirt": 0.22,
		"ends": false,
	}
	# Ensure interior faces always get wall material regardless of winding
	look.right = theme.wall
	look.left = theme.wall
	place.wall(a, b, FLOOR_H, WALL_T, look, holes)


func _build_round_water_hall(theme: Dictionary) -> void:
	var c: Vector3 = plan.boss_center
	var rad: float = plan.boss_radius  # 13.5m
	var bd: Vector3 = plan.boss_door_dir  # direction into the hall from boss_door_pos
	var right_v := bd.cross(Vector3.UP).normalized()
	var y := c.y  # 5.0
	var h := 11.5  # Soaring circular temple hall!

	# Short entry stone bridge from Master's Door to Central Dais
	var entry_p: Vector3 = plan.boss_door_pos
	place.box(entry_p + bd * 2.2 + Vector3(0, -SLAB, 0), Vector3(4.6, SLAB, 4.6) if absf(bd.z) > 0.5 else Vector3(4.6, SLAB, 4.6), theme.boss_floor)

	# Full circular hall floor (shallow sacred basin at y - 0.32 so water covers outer ring!)
	place.turned(Vector3(c.x, y - 0.8, c.z), [[rad + 0.8, 0.0], [rad + 0.8, 0.55]], theme.floor, 24, true, true)
	# Raised dry central battle dais (radius 4.6m, flush with y = 5.05) + 4 radial stone stepping piers!
	place.turned(Vector3(c.x, y - 0.3, c.z), [[4.8, 0.0], [4.6, 0.35]], theme.boss_floor, 20, true, true)
	for i in 4:
		var ang := atan2(bd.x, bd.z) + PI * 0.5 * i
		var dv := Vector3(sin(ang), 0, cos(ang))
		place.box(Vector3(c.x, y - 0.3, c.z) + dv * 8.2, Vector3(3.4, 0.32, 3.4), theme.boss_floor, ang)

	# 16-sided circular stone outer wall with arched entry opening facing -bd!
	var sides := 16
	var entry_ang := atan2(-bd.x, -bd.z)
	for i in sides:
		var a0 := entry_ang + TAU * (i - 0.5) / sides
		var a1 := entry_ang + TAU * (i + 0.5) / sides
		var wy := y if i == 0 else y - 0.3
		var wh := h - 0.3 if i == 0 else h
		var p0 := Vector3(c.x + sin(a0) * rad, wy, c.z + cos(a0) * rad)
		var p1 := Vector3(c.x + sin(a1) * rad, wy, c.z + cos(a1) * rad)
		var holes := []
		if i == 0:
			holes.append({"at": p0.distance_to(p1) * 0.5, "wide": 3.4, "high": 3.8, "arch": true})
		place.wall(p0, p1, wh, 0.8, {"right": theme.wall, "left": theme.wall, "trim": theme.trim, "skirt": 0.3}, holes)

	# 8 massive fluted stone pillars ringing the Round Water Hall + glowing turquoise temple sconces
	for i in 8:
		var ang := entry_ang + PI * 0.125 + TAU * i / 8.0
		var pp := Vector3(c.x + sin(ang) * (rad - 2.3), y - 0.3, c.z + cos(ang) * (rad - 2.3))
		place.pillar(pp, h - 0.3, 0.88, theme.trim, 12)
		var inward := (Vector3(c.x, pp.y, c.z) - pp).normalized()
		place.torch(pp + Vector3(0, 2.8, 0) + inward * 0.4, inward, theme.torch_color, i % 2 == 0)
		if i % 2 == 0:
			place.prop(theme.banner, pp + Vector3(0, 5.2, 0) + inward * 0.5, atan2(inward.x, inward.z), 3.0, "none")

	# Glowing central arena dais border ring + sacred brazier bowls on the 4 outer piers!
	if seen:
		var rm := Make.new()
		rm.color = Color("f7c531")
		rm.ring("gold", Vector3(c.x, y + 0.07, c.z), 4.68, 0.10, 32)
		rm.color = theme.accent_color
		rm.ring("glow", Vector3(c.x, y + 0.10, c.z), 4.42, 0.07, 32)
		for i in 4:
			var ang := atan2(bd.x, bd.z) + PI * 0.5 * i + PI * 0.25
			var bp := Vector3(c.x + sin(ang) * 9.8, y - 0.28, c.z + cos(ang) * 9.8)
			rm.color = Color("4f5660")
			rm.turned("stone", bp, [[0.55, 0.0], [0.35, 0.6], [0.62, 1.05], [0.5, 1.2]], 10)
			rm.color = theme.accent_color
			rm.ball("glow", bp + Vector3(0, 1.28, 0), 0.22)
		add_child(rm.node())

	# Domed ringed ceiling with dramatic circular Skylight Oculus (radius 5.5m) pouring light on the water!
	var top_y := y + h - 0.4
	for i in sides:
		var a0 := TAU * i / sides
		var a1 := TAU * (i + 1) / sides
		var o0 := Vector3(c.x + sin(a0) * (rad + 0.4), top_y, c.z + cos(a0) * (rad + 0.4))
		var o1 := Vector3(c.x + sin(a1) * (rad + 0.4), top_y, c.z + cos(a1) * (rad + 0.4))
		var i0 := Vector3(c.x + sin(a0) * 5.6, top_y, c.z + cos(a0) * 5.6)
		var i1 := Vector3(c.x + sin(a1) * 5.6, top_y, c.z + cos(a1) * 5.6)
		place.quad(theme.ceil, o0, o1, i1, i0, 0.75, 0.9)

	# Boss Hall Dramatic Lighting
	place.lamp(Vector3(c.x, y + 9.5, c.z), Color(0.7, 0.92, 1.0), 4.2, 26.0, true)
	place.lamp(Vector3(c.x, y + 4.0, c.z) + right_v * 6.0, theme.accent_color, 2.0, 16.0)
	place.lamp(Vector3(c.x, y + 4.0, c.z) - right_v * 6.0, theme.torch_color, 2.0, 16.0)

	# Shallow sacred sparkling water sheet across the Round Water Hall (Y = 4.94)
	if seen:
		var wm := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = rad - 0.2
		cm.bottom_radius = rad - 0.2
		cm.height = 0.04
		cm.radial_segments = 32
		wm.mesh = cm
		var sm := ShaderMaterial.new()
		sm.shader = preload("res://kit/place_water.gdshader")
		sm.set_shader_parameter("deep", theme.water_deep)
		sm.set_shader_parameter("shallow", theme.water_shallow)
		sm.set_shader_parameter("clear", 1.8)
		sm.set_shader_parameter("waves", 0.7)
		wm.material_override = sm
		wm.position = Vector3(c.x, y - 0.04, c.z)
		add_child(wm)


func _build_water_system(min_c: Vector2i, max_c: Vector2i, theme: Dictionary) -> void:
	# Compute exact temple AABB (excluding Round Water Hall!)
	var x0 := min_c.x * CELL - 0.25
	var x1 := (max_c.x + 1) * CELL + 0.25
	var z0 := min_c.y * CELL - 0.25
	var z1 := (max_c.y + 1) * CELL + 0.25
	temple_aabb = AABB(Vector3(x0, -2.0, z0), Vector3(x1 - x0, 18.0, z1 - z0))
	var w_center := Vector3((x0 + x1) * 0.5, 0.0, (z0 + z1) * 0.5)
	var w_size := Vector2(x1 - x0, z1 - z0)

	# Physics water zone (updated dynamically as water rises & falls!)
	water_zone = Area3D.new()
	water_zone.collision_layer = 16
	water_zone.collision_mask = 0
	water_zone.monitoring = false
	water_zone.add_to_group("zone")
	var cs := CollisionShape3D.new()
	water_shape = BoxShape3D.new()
	water_shape.size = Vector3(w_size.x, 12.0, w_size.y)
	cs.shape = water_shape
	water_zone.add_child(cs)
	water_zone.set_meta("kind", "water")
	water_zone.set_meta("push", Vector3.ZERO)
	water_zone.set_meta("hurt", 0.0)
	add_child(water_zone)

	if seen:
		water_plane = MeshInstance3D.new()
		var pm := PlaneMesh.new()
		pm.size = w_size
		pm.subdivide_width = 8
		pm.subdivide_depth = 8
		water_plane.mesh = pm
		var sm := ShaderMaterial.new()
		sm.shader = preload("res://kit/place_water.gdshader")
		sm.set_shader_parameter("deep", theme.water_deep)
		sm.set_shader_parameter("shallow", theme.water_shallow)
		sm.set_shader_parameter("clear", 2.8)
		sm.set_shader_parameter("waves", 0.9)
		sm.set_shader_parameter("foam", 1.1)
		water_plane.material_override = sm
		water_plane.position = Vector3(w_center.x, water_y_now, w_center.z)
		add_child(water_plane)

		# Floating waterlilies bobbing on the Central Atrium water surface!
		var lily_pts := [Vector2(-3.2, -2.6), Vector2(3.1, -3.0), Vector2(-3.4, 2.0), Vector2(2.8, 1.6)]
		for i in lily_pts.size():
			var lp: Vector2 = lily_pts[i]
			var ln := Lib.make("medieval_hexagon/waterlily_a" if i % 2 == 0 else "medieval_hexagon/waterlily_b", 0.14)
			if ln:
				ln.position = Vector3(lp.x, water_y_now + 0.03, lp.y)
				ln.rotation.y = i * 1.4
				add_child(ln)
				water_lilies.append(ln)

		# Underwater color overlay when camera dives under the water plane
		var cl := CanvasLayer.new()
		cl.layer = 2
		underwater_rect = ColorRect.new()
		underwater_rect.set_anchors_preset(Control.PRESET_FULL_RECT)
		underwater_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
		underwater_rect.color = Color(theme.water_shallow.r * 0.45, theme.water_shallow.g * 0.65, theme.water_shallow.b * 0.85, 0.34)
		underwater_rect.visible = false
		cl.add_child(underwater_rect)
		add_child(cl)

	_apply_water_height(WATER_Y[1])
	update_gauge(1)


func _spawn_loose_props() -> void:
	# 1. Four buoyant wooden temple barrels floating inside the Central Atrium water well!
	# When water drains to LOW they fall onto the Level 0 basin floor; when flooded to HIGH they float up to Level 2!
	var well_pts := [Vector3(-3.2, water_y_now - 0.12, -3.2), Vector3(3.2, water_y_now - 0.12, -3.2), Vector3(-3.2, water_y_now - 0.12, 2.0), Vector3(3.2, water_y_now - 0.12, 2.0)]
	for i in well_pts.size():
		var bp := TempleLooseProp.new()
		bp.setup("dungeon_remastered/barrel_large" if i % 2 == 0 else "dungeon_remastered/barrel_small", gen.xform_point(well_pts[i]), 0.95 if i % 2 == 0 else 0.78, true)
		add_child(bp)
		loose_props.append(bp)

	# 2. Knockable/pushable temple kegs & crates in key rooms and Round Water Hall rim!
	var room_targets := [plan.ids.entry, plan.ids.map, plan.ids.drain, plan.ids.big_key, plan.ids.boss_ante]
	for rid in room_targets:
		var m: Dictionary = plan.rooms[rid]
		var rect: Rect2i = m.world_rect
		var off := Vector3(minf(rect.size.x * 1.1, 2.3), 0.04, minf(rect.size.y * 1.1, 2.0))
		var pos: Vector3 = m.center + (off if rid % 2 == 0 else Vector3(-off.x, 0.04, off.z))
		if not _near_any_door(m, pos, 2.2):
			var lp := TempleLooseProp.new()
			lp.setup("dungeon_remastered/barrel_small" if rid % 2 == 0 else "dungeon_remastered/barrel_large", pos, 0.85, false)
			add_child(lp)
			loose_props.append(lp)

	# 3. Two barrels resting in the Round Water Hall shallow outer ring!
	var bc: Vector3 = plan.boss_center
	var bd: Vector3 = plan.boss_door_dir
	var side_v := bd.cross(Vector3.UP).normalized()
	for sgn in [-1.0, 1.0]:
		var bp := TempleLooseProp.new()
		bp.setup("dungeon_remastered/barrel_large", bc + side_v * (sgn * 7.8) + bd * 3.5 + Vector3(0, -0.25, 0), 0.95, false)
		add_child(bp)
		loose_props.append(bp)


func set_water_level(lvl: int) -> void:
	water_y_target = WATER_Y[clampi(lvl, 0, 2)]
	update_gauge(lvl)
	for p: TempleLooseProp in loose_props:
		if is_instance_valid(p) and p.buoyant:
			p.freeze = false
			p.sleeping = false
			# Gentle swirl impulse from the Atrium waterfalls so floating kegs drift around the basin!
			var tang := Vector3(-p.global_position.z, 0.0, p.global_position.x)
			if tang.length() > 0.2:
				p.apply_central_impulse(tang.normalized() * p.mass * 2.8)


func update_gauge(lvl: int) -> void:
	if not seen or gauge_rings.is_empty():
		return
	for i in gauge_rings.size():
		var active := (i == lvl)
		gauge_rings[i].scale = Vector3.ONE * (1.28 if active else 0.92)
		gauge_rings[i].visible = (i <= lvl) or true


func _physics_process(d: float) -> void:
	var water_moving := absf(water_y_now - water_y_target) > 0.005
	if water_moving:
		water_y_now = move_toward(water_y_now, water_y_target, d * 4.5)
		_apply_water_height(water_y_now)
	# Apply buoyancy + gentle waterfall swirl to floating Atrium barrels; sleep/freeze once settled so CPU stays tiny!
	for p: TempleLooseProp in loose_props:
		if not is_instance_valid(p) or not p.buoyant or p.freeze:
			continue
		var sub: float = water_y_now - p.global_position.y
		if sub > 0.05:
			var lift: float = clampf((sub - 0.16) * 32.0, -6.0, 26.0)
			var force := Vector3(0.0, p.mass * (9.8 + lift), 0.0)
			if water_moving:
				var tang := Vector3(-p.global_position.z, 0.0, p.global_position.x)
				if tang.length() > 0.2:
					force += tang.normalized() * p.mass * 3.2
			p.apply_central_force(force)
			if not did_float and absf(p.global_position.y - p.home_y) > 0.8:
				did_float = true
				Yard.did("float")
			if not water_moving and absf(sub - 0.16) < 0.25 and p.linear_velocity.length_squared() < 0.08:
				p.linear_velocity = Vector3.ZERO
				p.angular_velocity = Vector3.ZERO
				p.freeze = true
		elif not water_moving and p.global_position.y < 0.4 and p.linear_velocity.length_squared() < 0.04:
			p.sleeping = true
	if seen and underwater_rect:
		var cam := get_viewport().get_camera_3d()
		if cam:
			var cp := cam.global_position
			var in_temple := temple_aabb.has_point(cp)
			underwater_rect.visible = in_temple and cp.y < water_y_now - 0.05


func _apply_water_height(y_val: float) -> void:
	var c := temple_aabb.get_center()
	water_zone.position = Vector3(c.x, y_val - 6.0, c.z)
	water_zone.set_meta("top", y_val)
	if seen and water_plane:
		water_plane.position.y = y_val
		for l in water_lilies:
			l.position.y = y_val + 0.03
			l.visible = y_val > 0.0


func _register_navigation() -> void:
	# 1. Atrium spots across all 3 levels (aligned with exact doorway centers at +2.0 so zero backward ping-pong!)
	var a0_n: Vector3 = gen.xform_point(Vector3(2.0, 0.0, -5.6))
	var a0_nw: Vector3 = gen.xform_point(Vector3(-5.6, 0.0, -5.6))
	var a0_ne: Vector3 = gen.xform_point(Vector3(5.6, 0.0, -5.6))
	var a0_e: Vector3 = gen.xform_point(Vector3(5.6, 0.0, 2.0))
	var a0_w: Vector3 = gen.xform_point(Vector3(-5.6, 0.0, 2.0))
	var a0_sf: Vector3 = gen.xform_point(Vector3(-4.8, 0.0, 4.1))
	Yard.spot("atrium_l0_n", a0_n, 1.6)
	Yard.spot("atrium_l0_nw", a0_nw, 1.6)
	Yard.spot("atrium_l0_ne", a0_ne, 1.6)
	Yard.spot("atrium_l0_e", a0_e, 1.6)
	Yard.spot("atrium_l0_w", a0_w, 1.6)
	Yard.spot("atrium_l0_sf", a0_sf, 1.5)
	var is_low := func(): return game.water_level == 0
	Yard.road("atrium_l0_sf", "atrium_l0_w", "walk", is_low)
	Yard.road("atrium_l0_w", "atrium_l0_nw", "walk", is_low)
	Yard.road("atrium_l0_nw", "atrium_l0_n", "walk", is_low)
	Yard.road("atrium_l0_n", "atrium_l0_ne", "walk", is_low)
	Yard.road("atrium_l0_ne", "atrium_l0_e", "walk", is_low)

	# Atrium Level 1 perimeter walkways (aligned with exact entry & boss doorway cells + corners + stair-entry spot!)
	var l1_nx: float = (gen.entry_door_x + 0.5) * CELL
	var l1_sx: float = (gen.boss_ante_x + 0.5) * CELL
	var l1_n: Vector3 = gen.xform_point(Vector3(l1_nx, FLOOR_H, -6.65))
	var l1_s: Vector3 = gen.xform_point(Vector3(l1_sx, FLOOR_H, 6.65))
	var l1_e: Vector3 = gen.xform_point(Vector3(6.65, FLOOR_H, 2.0))
	var l1_w: Vector3 = gen.xform_point(Vector3(-6.65, FLOOR_H, 2.0))
	var l1_ne: Vector3 = gen.xform_point(Vector3(6.65, FLOOR_H, -6.65))
	var l1_nw: Vector3 = gen.xform_point(Vector3(-6.65, FLOOR_H, -6.65))
	var l1_se: Vector3 = gen.xform_point(Vector3(6.65, FLOOR_H, 6.65))
	var l1_sw: Vector3 = gen.xform_point(Vector3(-6.65, FLOOR_H, 6.65))
	var l1_se_in: Vector3 = gen.xform_point(Vector3(6.65, FLOOR_H, 4.1))
	var l1_sh: Vector3 = gen.xform_point(Vector3(4.6, FLOOR_H, 4.1))

	for pair in [["atrium_l1_n", l1_n], ["atrium_l1_s", l1_s], ["atrium_l1_e", l1_e], ["atrium_l1_w", l1_w],
		["atrium_l1_ne", l1_ne], ["atrium_l1_nw", l1_nw], ["atrium_l1_se", l1_se], ["atrium_l1_sw", l1_sw],
		["atrium_l1_se_in", l1_se_in], ["atrium_l1_sh", l1_sh]]:
		Yard.spot(pair[0], pair[1], 1.5)

	var l1_dry := func(): return game.water_level < 2
	Yard.road("atrium_l1_n", "atrium_l1_ne", "walk", l1_dry)
	Yard.road("atrium_l1_n", "atrium_l1_nw", "walk", l1_dry)
	Yard.road("atrium_l1_s", "atrium_l1_se", "walk", l1_dry)
	Yard.road("atrium_l1_s", "atrium_l1_sw", "walk", l1_dry)
	Yard.road("atrium_l1_e", "atrium_l1_ne", "walk", l1_dry)
	Yard.road("atrium_l1_e", "atrium_l1_se_in", "walk", l1_dry)
	Yard.road("atrium_l1_se", "atrium_l1_se_in", "walk", l1_dry)
	Yard.road("atrium_l1_se_in", "atrium_l1_sh", "walk", l1_dry)
	Yard.road("atrium_l1_w", "atrium_l1_nw", "walk", l1_dry)
	Yard.road("atrium_l1_w", "atrium_l1_sw", "walk", l1_dry)
	# Atrium L0 <-> L1 stairs (pure straight flight!)
	Yard.road("atrium_l0_sf", "atrium_l1_sh", "walk", is_low)

	# Atrium Level 2 balconies & HIGH-TIDE swim crossing (aligned with doorway cell +2.0!)
	var l2_e: Vector3 = gen.xform_point(Vector3(6.65, FLOOR_H * 2.0, 2.0))
	var l2_w: Vector3 = gen.xform_point(Vector3(-6.65, FLOOR_H * 2.0, 2.0))
	var l2_e0: Vector3 = gen.xform_point(Vector3(6.65, FLOOR_H * 2.0, 0.0))
	var l2_w0: Vector3 = gen.xform_point(Vector3(-6.65, FLOOR_H * 2.0, 0.0))
	var l2_re: Vector3 = gen.xform_point(Vector3(3.4, FLOOR_H * 2.0 - 0.6, 0.0))
	var l2_rw: Vector3 = gen.xform_point(Vector3(-3.4, FLOOR_H * 2.0 - 0.6, 0.0))
	var l2_mid: Vector3 = gen.xform_point(Vector3(0.0, WATER_Y[2] - 0.5, 2.4))
	Yard.spot("atrium_l2_e", l2_e, 1.5)
	Yard.spot("atrium_l2_w", l2_w, 1.5)
	Yard.spot("atrium_l2_e0", l2_e0, 1.5)
	Yard.spot("atrium_l2_w0", l2_w0, 1.5)
	Yard.spot("atrium_l2_re", l2_re, 1.6)
	Yard.spot("atrium_l2_rw", l2_rw, 1.6)
	Yard.spot("atrium_l2_mid", l2_mid, 2.2)

	var is_high := func(): return game.water_level == 2
	Yard.road("atrium_l2_e", "atrium_l2_e0", "walk")
	Yard.road("atrium_l2_w", "atrium_l2_w0", "walk")
	Yard.road("atrium_l2_e0", "atrium_l2_re", "walk", is_high)
	Yard.road("atrium_l2_re", "atrium_l2_mid", "swim", is_high)
	Yard.road("atrium_l2_mid", "atrium_l2_rw", "swim", is_high)
	Yard.road("atrium_l2_rw", "atrium_l2_w0", "walk", is_high)

	# 2. All required regular rooms + Stair Hall + Barrier Rooms + Round Water Hall!
	for m in plan.rooms:
		if m.kind == "atrium" or m.get("optional", false):
			continue
		if m.kind == "boss_hall":
			var bc: Vector3 = plan.boss_center
			var bd: Vector3 = plan.boss_door_dir
			Yard.spot("boss_entry", plan.boss_door_pos + bd * 2.8, 1.6)
			Yard.spot("boss_center", bc, 2.5)
			Yard.road("boss_entry", "boss_center", "walk")
			continue
		if m.kind == "stairs":
			Yard.spot("stair_foot", m.stair_foot, 1.5)
			Yard.spot("stair_mid", m.stair_mid, 1.5)
			Yard.spot("stair_head", m.stair_head, 1.5)
			Yard.road("stair_foot", "stair_mid", "walk", l1_dry)
			Yard.road("stair_mid", "stair_head", "walk")
			continue
		if m.kind in ["tool1_barrier", "tool2_barrier"]:
			var bdir := Vector3(m.world_barrier_dir.x, 0, m.world_barrier_dir.y).normalized()
			var c: Vector3 = m.center
			Yard.spot("r%d_near" % m.id, c - bdir * 2.5, 1.5)
			Yard.spot("r%d_far" % m.id, c + bdir * 2.5, 1.5)
			var rid: int = m.id
			Yard.road("r%d_near" % rid, "r%d_far" % rid, "walk", func(): return barrier_nodes.has(rid) and barrier_nodes[rid].is_open)
			continue
		if m.get("has_pit", false):
			var c: Vector3 = m.center
			var off := 3.1
			Yard.spot("r%d_n" % m.id, c + Vector3(0, 0, -off), 1.4)
			Yard.spot("r%d_s" % m.id, c + Vector3(0, 0, off), 1.4)
			Yard.spot("r%d_e" % m.id, c + Vector3(off, 0, 0), 1.4)
			Yard.spot("r%d_w" % m.id, c + Vector3(-off, 0, 0), 1.4)
			var fl_ok := _floor_ok(m.floor)
			Yard.road("r%d_n" % m.id, "r%d_e" % m.id, "walk", fl_ok)
			Yard.road("r%d_e" % m.id, "r%d_s" % m.id, "walk", fl_ok)
			Yard.road("r%d_s" % m.id, "r%d_w" % m.id, "walk", fl_ok)
			Yard.road("r%d_w" % m.id, "r%d_n" % m.id, "walk", fl_ok)
			continue
		Yard.spot("room_%d" % m.id, m.center, 1.8)

	# 3. Connect all required doorway links cleanly (d_a -> d_b guarantees dead-straight passage through every arch!)
	for l in plan.links:
		var ma: Dictionary = plan.rooms[l.a]
		var mb: Dictionary = plan.rooms[l.b]
		if ma.get("optional", false) or mb.get("optional", false):
			continue
		var wd := Vector3(l.world_dir.x, 0, l.world_dir.y)
		var pa: Vector3 = l.world_pos - wd * 1.15
		var pb: Vector3 = l.world_pos + wd * 1.15
		var sa := "d%d_a" % l.id
		var sb := "d%d_b" % l.id
		Yard.spot(sa, pa, 1.1)
		Yard.spot(sb, pb, 1.1)

		var lid: int = l.id
		var fl: int = l.floor
		var is_locked_door: bool = l.lock in ["small_key_1", "small_key_2", "big_key", "seal_tool1", "seal_tool2"]
		var pass_fn: Callable
		if is_locked_door:
			pass_fn = func(): return _floor_open_now(fl) and (not door_nodes.has(lid) or door_nodes[lid].is_open)
		elif l.how in ["tool1_gate", "tool2_gate"]:
			var brid: int = l.a
			pass_fn = func(): return _floor_open_now(fl) and (not barrier_nodes.has(brid) or barrier_nodes[brid].is_open)
		else:
			pass_fn = _floor_ok(fl)
		Yard.road(sa, sb, "door", pass_fn)

		var open_fl := _floor_ok(fl)
		_connect_door_to_room(sa, pa, ma, fl, open_fl)
		_connect_door_to_room(sb, pb, mb, fl, open_fl)


func _connect_door_to_room(dspot: String, dpos: Vector3, m: Dictionary, fl: int, ok: Callable) -> void:
	if m.kind == "atrium":
		var cands := []
		if fl == 0:
			cands = ["atrium_l0_n", "atrium_l0_e", "atrium_l0_w", "atrium_l0_sf"]
		elif fl == 1:
			cands = ["atrium_l1_n", "atrium_l1_s", "atrium_l1_e", "atrium_l1_w"]
		else:
			cands = ["atrium_l2_e", "atrium_l2_w"]
		Yard.road(dspot, _closest_spot(dpos, cands), "walk", ok)
	elif m.kind == "boss_hall":
		Yard.road(dspot, "boss_entry", "door", ok)
	elif m.kind == "stairs":
		Yard.road(dspot, "stair_foot" if fl == 1 else "stair_head", "walk", ok)
	elif m.kind in ["tool1_barrier", "tool2_barrier"]:
		var s1 := "r%d_near" % m.id
		var s2 := "r%d_far" % m.id
		Yard.road(dspot, _closest_spot(dpos, [s1, s2]), "walk", ok)
	elif m.get("has_pit", false):
		var cands := ["r%d_n" % m.id, "r%d_s" % m.id, "r%d_e" % m.id, "r%d_w" % m.id]
		Yard.road(dspot, _closest_spot(dpos, cands), "walk", ok)
	else:
		Yard.road(dspot, "room_%d" % m.id, "walk", ok)


func _closest_spot(p: Vector3, names: Array) -> String:
	var best: String = names[0]
	var bd := 1e9
	for n in names:
		var d: float = Yard.spots[n].pos.distance_to(p)
		if d < bd:
			bd = d
			best = n
	return best


func _floor_open_now(fl: int) -> bool:
	if fl == 0:
		return game.water_level == 0
	if fl == 1:
		return game.water_level < 2
	return true


func _floor_ok(fl: int) -> Callable:
	if fl == 2:
		return Callable()
	return func(): return _floor_open_now(fl)


func _near_any_door(m: Dictionary, p: Vector3, dist: float) -> bool:
	for lid in m.links:
		var l: Dictionary = plan.links[lid]
		if l.world_pos.distance_to(p) < dist:
			return true
	return false
