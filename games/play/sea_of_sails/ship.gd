extends Node3D
## The player's walkable, heeling, wind-driven wooden sailing ship.
## Walk freely on deck, quarterdeck, lower hold, and climb up to the crow's nest while the ship sails!

const SAIL_SHADER := preload("res://play/sea_of_sails/sail.gdshader")
const Marks := preload("res://kit/marks.gd")

signal cannon_fired(side_name: String, origin: Vector3, velocity: Vector3)
signal leak_sprung(count: int)
signal leak_repaired()
signal fish_caught()
signal crows_nest_reached()
signal chest_secured()

const DECK_Y := 2.35
const QDECK_Y := 2.95
const HOLD_Y := 0.55
const NEST_Y := 9.15

var seen := DisplayServer.get_name() != "headless"
var ship_name := "The Gilded Tern"

# Sailing physics state
var heading := 0.0  # radians, 0 = facing -Z (North)
var speed := 0.0
var turn_vel := 0.0
var velocity := Vector3.ZERO
var sail_set := 0.85  # 0.15 reefed .. 1.0 full canvas
var sail_trim := 0.0  # local yardarm yaw (-0.95..+0.95 rad)
var sail_efficiency := 0.7  # 0.22 in irons .. 1.25 broad reach
var in_irons := false
var anchored := true
var heel := 0.0
var pitch := 0.0
var heave := 0.0

# Upgrades
var has_silk_sails := false
var has_iron_ram := false
var planks := 3

# Stations & status
var at_helm := false
var port_loaded := true
var stbd_loaded := true
var port_reload := 0.0
var stbd_reload := 0.0
var leaks := []  # [{"local": Vector3, "active": bool, "node": Node3D, "jet": Node3D}]
var bilge_level := 0.0  # 0..1 water in hold
var carrying_plank := false
var fishing_state := "idle"  # "idle" | "cast" | "bite"
var fishing_t := 0.0
var nest_visited := false
var reef_scrape_cd := 0.0
var cannon_cd := 0.0
var ram_cd := 0.0
var prev_flat_xf := Transform3D.IDENTITY

# Child nodes
var hull_body: AnimatableBody3D
var visual_rig: Node3D
var yard_pivot: Node3D
var mainsail_mat: ShaderMaterial
var topsail_mat: ShaderMaterial
var jib_mat: ShaderMaterial
var pennant_node: Node3D
var wheel_node: Node3D
var compass_needle: Node3D
var wind_vane_3d: Node3D
var anchor_vis: Node3D
var ram_upgrade_node: Node3D
var port_cannon_node: Node3D
var stbd_cannon_node: Node3D
var bilge_mesh: MeshInstance3D
var rod_vis: Node3D
var bobber_vis: Node3D
var wake_mm: MultiMeshInstance3D
var wake_pts := []
var gangplank_node: Node3D
var chart_table_node: Node3D
var chest_pedestal: Node3D
var chest_secured_vis: Node3D
var deck_crates := []  # Array of RigidBody3D

# Interactive station markers (in ship local space)
const POS_HELM := Vector3(0.0, QDECK_Y, 4.3)
const POS_ANCHOR := Vector3(0.0, DECK_Y, -4.6)
const POS_PORT_CANNON := Vector3(-1.8, DECK_Y, -1.3)
const POS_STBD_CANNON := Vector3(1.8, DECK_Y, -1.3)
const POS_FISH := Vector3(0.0, QDECK_Y, 5.7)
const POS_PLANK_RACK := Vector3(-1.35, HOLD_Y, -1.2)
const POS_CHART_TABLE := Vector3(0.0, HOLD_Y, -2.35)
const POS_PEDESTAL := Vector3(0.0, DECK_Y, 1.55)
const POS_NEST := Vector3(0.0, NEST_Y, -0.5)
const POS_MAST_BASE := Vector3(0.0, DECK_Y, -0.25)

var _rng := RandomNumberGenerator.new()
var _vis_rng := RandomNumberGenerator.new()
var _sim_t := 0.0
var _trim_flash := 0.0
var _vtick := 0
var _batch := {}  # mat_key -> SurfaceTool for merging static hull geometry into ~5 draw calls!


func _batch_box(mat_key: String, pos: Vector3, size: Vector3, rot := Vector3.ZERO) -> void:
	if not _batch.has(mat_key):
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		_batch[mat_key] = st
	var bm := BoxMesh.new()
	bm.size = size
	var xf := Transform3D(Basis.from_euler(rot), pos)
	_batch[mat_key].append_from(bm, 0, xf)


func _batch_cyl(mat_key: String, pos: Vector3, r_top: float, r_bot: float, h: float, rot := Vector3.ZERO, segs := 8) -> void:
	if not _batch.has(mat_key):
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		_batch[mat_key] = st
	var cm := CylinderMesh.new()
	cm.top_radius = r_top
	cm.bottom_radius = r_bot
	cm.height = h
	cm.radial_segments = segs
	var xf := Transform3D(Basis.from_euler(rot), pos)
	_batch[mat_key].append_from(cm, 0, xf)


func _flush_batches(parent: Node3D, mats: Dictionary) -> void:
	for k in _batch:
		var st: SurfaceTool = _batch[k]
		var mi := MeshInstance3D.new()
		mi.name = "ShipBatch_" + k
		mi.mesh = st.commit()
		mi.material_override = mats[k]
		if k in ["rope", "win"]:
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		parent.add_child(mi)
	_batch.clear()


func build_ship(r: RandomNumberGenerator, start_pos: Vector3, start_yaw: float) -> void:
	_rng.seed = r.randi()
	_vis_rng.seed = _rng.randi()
	var names := ["The Gilded Tern", "The Saltlark", "The Brass Gull", "The Windweaver", "The Coral Brig", "The Suncrest"]
	ship_name = names[r.randi() % names.size()]
	position = Vector3(start_pos.x, 0.0, start_pos.z)
	heading = start_yaw
	rotation.y = heading
	prev_flat_xf = _flat_xf()
	process_physics_priority = -5  # move ship & carry hero BEFORE hero._physics_process!

	hull_body = AnimatableBody3D.new()
	hull_body.name = "ShipHullBody"
	hull_body.sync_to_physics = false
	hull_body.collision_layer = 1
	hull_body.collision_mask = 0
	hull_body.add_to_group("clear")  # camera never clips on ship rails/masts
	add_child(hull_body)

	visual_rig = Node3D.new()
	visual_rig.name = "VisualRig"
	add_child(visual_rig)

	_build_hull_colliders()
	_build_mast_and_ladders()
	if seen:
		_build_visual_hull()
		_build_sails_and_rigging()
		_build_deck_props()
		_build_wake()
	_build_leaks()
	_build_loose_deck_crates()


func _flat_xf() -> Transform3D:
	return Transform3D(Basis(Vector3.UP, heading), Vector3(position.x, heave, position.z))


func ship_forward() -> Vector3:
	return Vector3(-sin(heading), 0.0, -cos(heading))


func ship_right() -> Vector3:
	return Vector3(cos(heading), 0.0, -sin(heading))


func world_station(local_p: Vector3) -> Vector3:
	return _flat_xf() * local_p


func _add_col_box(parent: Node3D, center: Vector3, size: Vector3, rot := Vector3.ZERO) -> void:
	var c := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = size
	c.shape = b
	c.position = center
	c.rotation = rot
	parent.add_child(c)


func _build_hull_colliders() -> void:
	# Main deck split around the hold hatch opening (hatch is x in [-1.1, 1.1], z in [-0.2, 2.2])
	# Bow deck (z: -6.8 .. -0.2)
	_add_col_box(hull_body, Vector3(0.0, DECK_Y - 0.18, -3.5), Vector3(4.5, 0.36, 6.6))
	# Side deck strips flanking the hatchway (z: -0.2 .. 2.7)
	_add_col_box(hull_body, Vector3(-1.75, DECK_Y - 0.18, 1.25), Vector3(1.15, 0.36, 2.9))
	_add_col_box(hull_body, Vector3(1.75, DECK_Y - 0.18, 1.25), Vector3(1.15, 0.36, 2.9))
	# Quarterdeck (z: 2.7 .. 6.2, y = QDECK_Y)
	_add_col_box(hull_body, Vector3(0.0, QDECK_Y - 0.18, 4.45), Vector3(4.5, 0.36, 3.5))
	# Gentle stairs from main deck to quarterdeck on both sides (z = 2.45)
	_add_col_box(hull_body, Vector3(-1.75, DECK_Y + 0.15, 2.55), Vector3(1.0, 0.3, 0.55))
	_add_col_box(hull_body, Vector3(1.75, DECK_Y + 0.15, 2.55), Vector3(1.0, 0.3, 0.55))
	# Center deck bridge between hatch and quarterdeck (for Coffer Pedestal!)
	_add_col_box(hull_body, Vector3(0.0, DECK_Y - 0.18, 1.85), Vector3(2.4, 0.36, 1.6))
	# Lower Hold Floor (y = HOLD_Y = 0.55, z: -3.4 .. 2.4)
	_add_col_box(hull_body, Vector3(0.0, HOLD_Y - 0.25, -0.5), Vector3(4.2, 0.5, 6.0))
	# Smooth ramp / stairs down into the Hold from main deck (z = 0.9 down to -0.6)
	for step_i in 6:
		var t := float(step_i) / 5.0
		var sy := lerpf(DECK_Y - 0.28, HOLD_Y + 0.08, t)
		var sz := lerpf(0.95, -0.35, t)
		_add_col_box(hull_body, Vector3(0.0, sy, sz), Vector3(1.5, 0.24, 0.38))
	# Hold walls (keep hero inside hull when below deck)
	_add_col_box(hull_body, Vector3(-2.15, 1.5, -0.6), Vector3(0.3, 2.0, 6.2))
	_add_col_box(hull_body, Vector3(2.15, 1.5, -0.6), Vector3(0.3, 2.0, 6.2))
	_add_col_box(hull_body, Vector3(0.0, 1.5, -3.55), Vector3(4.2, 2.0, 0.3))
	_add_col_box(hull_body, Vector3(0.0, 1.5, 2.65), Vector3(4.2, 2.0, 0.3))
	# Low bulwark rails (0.68 m tall: low enough to jump overboard cleanly, high enough to keep deck safe!)
	_add_col_box(hull_body, Vector3(-2.32, DECK_Y + 0.34, -1.6), Vector3(0.22, 0.68, 8.6))
	_add_col_box(hull_body, Vector3(2.32, DECK_Y + 0.34, -1.6), Vector3(0.22, 0.68, 8.6))
	_add_col_box(hull_body, Vector3(-2.32, QDECK_Y + 0.34, 4.45), Vector3(0.22, 0.68, 3.5))
	_add_col_box(hull_body, Vector3(2.32, QDECK_Y + 0.34, 4.45), Vector3(0.22, 0.68, 3.5))
	_add_col_box(hull_body, Vector3(0.0, QDECK_Y + 0.34, 6.18), Vector3(4.5, 0.68, 0.22))
	_add_col_box(hull_body, Vector3(0.0, DECK_Y + 0.36, -6.75), Vector3(2.6, 0.72, 0.3))
	# Crow's nest floor platform (y = NEST_Y = 9.15)
	_add_col_box(hull_body, Vector3(0.0, NEST_Y - 0.14, -1.1), Vector3(2.4, 0.28, 2.4))
	# Mainmast trunk collider
	var mc := CollisionShape3D.new()
	var mcyl := CylinderShape3D.new()
	mcyl.radius = 0.26
	mcyl.height = 10.6
	mc.shape = mcyl
	mc.position = Vector3(0.0, DECK_Y + 5.3, -1.25)
	hull_body.add_child(mc)

	# Unconditional Mooring Gangplank body (identical in drawn & headless!)
	gangplank_node = Node3D.new()
	gangplank_node.name = "Gangplank"
	gangplank_node.visible = false
	var gp_body := StaticBody3D.new()
	gp_body.collision_layer = 1
	gp_body.collision_mask = 0
	gp_body.add_to_group("clear")
	var gpc := CollisionShape3D.new()
	var gpb := BoxShape3D.new()
	gpb.size = Vector3(1.8, 0.24, 6.0)
	gpc.shape = gpb
	gpc.position = Vector3(0.0, -0.12, -3.0)
	gp_body.add_child(gpc)
	gangplank_node.add_child(gp_body)
	add_child(gangplank_node)


func _build_mast_and_ladders() -> void:
	# Mainmast rope ladder up to Crow's Nest (aft side of mast, facing +Z so hero climbs straight onto nest)
	var mast_lad := Area3D.new()
	mast_lad.name = "MastLadder"
	mast_lad.collision_layer = 16
	mast_lad.collision_mask = 0
	mast_lad.monitoring = false
	mast_lad.monitorable = true
	mast_lad.add_to_group("climb")
	mast_lad.set_meta("kind", "ladder")
	var mlc := CollisionShape3D.new()
	var mlb := BoxShape3D.new()
	mlb.size = Vector3(0.85, NEST_Y - DECK_Y + 0.3, 0.32)
	mlc.shape = mlb
	mlc.position = Vector3(0.0, (DECK_Y + NEST_Y) * 0.5, -0.78)
	mast_lad.add_child(mlc)
	hull_body.add_child(mast_lad)
	# Port & Starboard side boarding rope ladders (so swimming overboard -> climb straight back onto deck!)
	for s in [-1.0, 1.0]:
		var side_lad := Area3D.new()
		side_lad.name = "BoardingLadder_%s" % ("Port" if s < 0.0 else "Stbd")
		side_lad.collision_layer = 16
		side_lad.collision_mask = 0
		side_lad.monitoring = false
		side_lad.monitorable = true
		side_lad.add_to_group("climb")
		side_lad.set_meta("kind", "ladder")
		var slc := CollisionShape3D.new()
		var slb := BoxShape3D.new()
		slb.size = Vector3(0.35, 3.2, 1.5)
		slc.shape = slb
		slc.position = Vector3(s * 2.52, 1.2, 0.8)
		side_lad.add_child(slc)
		hull_body.add_child(side_lad)


func _mesh_box(parent: Node3D, pos: Vector3, size: Vector3, mat: Material, rot := Vector3.ZERO) -> MeshInstance3D:
	var m := MeshInstance3D.new()
	var b := BoxMesh.new()
	b.size = size
	m.mesh = b
	m.position = pos
	m.rotation = rot
	m.material_override = mat
	parent.add_child(m)
	return m


func _mesh_cyl(parent: Node3D, pos: Vector3, r_top: float, r_bot: float, h: float, mat: Material, rot := Vector3.ZERO, segs := 12) -> MeshInstance3D:
	var m := MeshInstance3D.new()
	var c := CylinderMesh.new()
	c.top_radius = r_top
	c.bottom_radius = r_bot
	c.height = h
	c.radial_segments = segs
	m.mesh = c
	m.position = pos
	m.rotation = rot
	m.material_override = mat
	parent.add_child(m)
	return m


func _build_curved_hull_mesh(hull_mat: Material) -> void:
	# Smooth sculpted double-ended caravel/sloop hull with curved sheer line & pointed wooden bow!
	# Stations along Z from stern (+6.3) to pointed bow (-8.4): [z, half_width_top, half_width_keel, top_y, keel_y]
	var stations := [
		[6.35, 2.05, 1.15, 3.15, 0.35],
		[4.60, 2.28, 1.40, 3.05, -0.35],
		[2.75, 2.38, 1.55, 2.72, -0.75],
		[0.50, 2.42, 1.60, 2.60, -0.90],
		[-2.20, 2.32, 1.45, 2.66, -0.82],
		[-4.60, 1.85, 1.00, 2.82, -0.55],
		[-6.50, 1.02, 0.42, 3.05, -0.15],
		[-8.35, 0.10, 0.06, 3.35, 0.65],
	]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for side_s in [-1.0, 1.0]:
		for i in stations.size() - 1:
			var a: Array = stations[i]
			var b: Array = stations[i + 1]
			var a_top := Vector3(side_s * a[1], a[3], a[0])
			var a_mid := Vector3(side_s * (a[1] * 0.92 + a[2] * 0.08), lerpf(a[4], a[3], 0.42), a[0])
			var a_bot := Vector3(side_s * a[2], a[4], a[0])
			var b_top := Vector3(side_s * b[1], b[3], b[0])
			var b_mid := Vector3(side_s * (b[1] * 0.92 + b[2] * 0.08), lerpf(b[4], b[3], 0.42), b[0])
			var b_bot := Vector3(side_s * b[2], b[4], b[0])
			var u0 := float(i) * 0.45
			var u1 := float(i + 1) * 0.45
			for band in [[a_top, b_top, b_mid, a_mid, 0.0, 0.5], [a_mid, b_mid, b_bot, a_bot, 0.5, 1.0]]:
				var p0: Vector3 = band[0]
				var p1: Vector3 = band[1]
				var p2: Vector3 = band[2]
				var p3: Vector3 = band[3]
				var v0: float = band[4]
				var v1: float = band[5]
				if side_s > 0.0:
					st.set_uv(Vector2(u0, v0)); st.add_vertex(p0)
					st.set_uv(Vector2(u1, v0)); st.add_vertex(p1)
					st.set_uv(Vector2(u1, v1)); st.add_vertex(p2)
					st.set_uv(Vector2(u0, v0)); st.add_vertex(p0)
					st.set_uv(Vector2(u1, v1)); st.add_vertex(p2)
					st.set_uv(Vector2(u0, v1)); st.add_vertex(p3)
				else:
					st.set_uv(Vector2(u0, v0)); st.add_vertex(p0)
					st.set_uv(Vector2(u1, v1)); st.add_vertex(p2)
					st.set_uv(Vector2(u1, v0)); st.add_vertex(p1)
					st.set_uv(Vector2(u0, v0)); st.add_vertex(p0)
					st.set_uv(Vector2(u0, v1)); st.add_vertex(p3)
					st.set_uv(Vector2(u1, v1)); st.add_vertex(p2)
	st.generate_normals()
	var mi := MeshInstance3D.new()
	mi.name = "SculptedHull"
	mi.mesh = st.commit()
	var mat_c: StandardMaterial3D = hull_mat.duplicate()
	mat_c.cull_mode = BaseMaterial3D.CULL_DISABLED
	mi.material_override = mat_c
	visual_rig.add_child(mi)


func _build_visual_hull() -> void:
	var deck_mat: StandardMaterial3D = Lib.surface("wood planks", _vis_rng, 2.6).duplicate()
	deck_mat.albedo_color = Color(0.95, 0.84, 0.68)
	var hull_mat: StandardMaterial3D = Lib.surface("wood planks", _vis_rng, 2.2).duplicate()
	hull_mat.albedo_color = Color(0.56, 0.36, 0.21)
	var dark_wood: StandardMaterial3D = Lib.surface("wood planks", _vis_rng, 2.0).duplicate()
	dark_wood.albedo_color = Color(0.30, 0.19, 0.12)
	var trim_gold := StandardMaterial3D.new()
	trim_gold.albedo_color = Color(0.88, 0.69, 0.24)
	trim_gold.metallic = 0.72
	trim_gold.roughness = 0.30
	var crimson_mat := StandardMaterial3D.new()
	crimson_mat.albedo_color = Color(0.66, 0.15, 0.12)
	crimson_mat.roughness = 0.60

	# Smooth curved wooden hull planking + batched static timber/brass/ropes (cuts 65 draw calls -> 6!)
	_build_curved_hull_mesh(hull_mat)
	var bmats := {"deck": deck_mat, "hull": hull_mat, "dark": dark_wood, "gold": trim_gold, "crimson": crimson_mat}
	var win_mat := StandardMaterial3D.new()
	win_mat.albedo_color = Color(1.0, 0.86, 0.45)
	win_mat.emission_enabled = true
	win_mat.emission = Color(1.0, 0.76, 0.32)
	win_mat.emission_energy_multiplier = 1.6
	bmats["win"] = win_mat
	var rope_mat := StandardMaterial3D.new()
	rope_mat.albedo_color = Color(0.66, 0.54, 0.36)
	rope_mat.roughness = 0.92
	bmats["rope"] = rope_mat

	_batch_box("dark", Vector3(0.0, -0.68, -0.5), Vector3(1.1, 0.75, 13.0))
	_batch_box("hull", Vector3(0.0, 1.75, 6.28), Vector3(4.15, 2.75, 0.30))
	_batch_box("gold", Vector3(0.0, 2.95, 6.38), Vector3(4.35, 0.30, 0.24))
	_batch_box("crimson", Vector3(0.0, 1.70, 6.38), Vector3(4.15, 0.22, 0.22))
	for wx in [-1.1, 0.0, 1.1]:
		_batch_box("win", Vector3(wx, 2.35, 6.42), Vector3(0.62, 0.56, 0.08))

	for s in [-1.0, 1.0]:
		_batch_box("crimson", Vector3(s * 2.34, 2.10, -0.2), Vector3(0.14, 0.22, 10.6))
		_batch_box("gold", Vector3(s * 2.36, 2.48, -0.2), Vector3(0.14, 0.14, 10.8))
		for rz in [-2.6, -1.2, 0.2, 1.6]:
			_batch_box("dark", Vector3(s * 2.02, 1.45, rz), Vector3(0.18, 1.75, 0.22))

	# Teak main deck planks, quarterdeck, hold floor & stairs (all batched!)
	_batch_box("deck", Vector3(0.0, DECK_Y - 0.14, -3.5), Vector3(4.45, 0.28, 6.55))
	_batch_box("deck", Vector3(-1.75, DECK_Y - 0.14, 1.25), Vector3(1.12, 0.28, 2.9))
	_batch_box("deck", Vector3(1.75, DECK_Y - 0.14, 1.25), Vector3(1.12, 0.28, 2.9))
	_batch_box("deck", Vector3(0.0, DECK_Y - 0.14, 1.85), Vector3(2.4, 0.28, 1.6))
	_batch_box("deck", Vector3(0.0, QDECK_Y - 0.14, 4.45), Vector3(4.48, 0.28, 3.5))
	for s in [-1.0, 1.0]:
		_batch_box("dark", Vector3(s * 1.75, DECK_Y + 0.15, 2.55), Vector3(0.95, 0.30, 0.52))
	_batch_box("dark", Vector3(0.0, HOLD_Y - 0.16, -0.5), Vector3(4.0, 0.32, 5.8))
	for step_i in 6:
		var t := float(step_i) / 5.0
		_batch_box("deck", Vector3(0.0, lerpf(DECK_Y - 0.26, HOLD_Y + 0.1, t), lerpf(0.95, -0.35, t)), Vector3(1.45, 0.14, 0.34))
	_batch_box("dark", Vector3(-0.92, DECK_Y + 0.08, 0.45), Vector3(0.18, 0.20, 1.8))
	_batch_box("dark", Vector3(0.92, DECK_Y + 0.08, 0.45), Vector3(0.18, 0.20, 1.8))

	# Bulwark railings, bowsprit, rudder, mast rungs & boarding ladders (all batched!)
	for s in [-1.0, 1.0]:
		_batch_box("hull", Vector3(s * 2.28, DECK_Y + 0.32, -1.6), Vector3(0.22, 0.64, 8.6))
		_batch_box("dark", Vector3(s * 2.28, DECK_Y + 0.68, -1.6), Vector3(0.30, 0.12, 8.7))
		_batch_box("hull", Vector3(s * 2.28, QDECK_Y + 0.34, 4.45), Vector3(0.22, 0.68, 3.5))
		_batch_box("dark", Vector3(s * 2.28, QDECK_Y + 0.72, 4.45), Vector3(0.30, 0.12, 3.6))
		_batch_cyl("dark", Vector3(s * 2.05, QDECK_Y + 1.15, 6.05), 0.06, 0.08, 1.3)
	_batch_box("hull", Vector3(0.0, QDECK_Y + 0.38, 6.15), Vector3(4.6, 0.76, 0.24))
	_batch_box("gold", Vector3(0.0, QDECK_Y + 0.80, 6.15), Vector3(4.75, 0.14, 0.32))
	_batch_box("hull", Vector3(0.0, DECK_Y + 0.36, -6.72), Vector3(2.6, 0.72, 0.26))
	_batch_cyl("dark", Vector3(0.0, DECK_Y + 1.05, -8.35), 0.10, 0.22, 5.8, Vector3(deg_to_rad(72.0), 0.0, 0.0), 10)
	_batch_cyl("gold", Vector3(0.0, 1.9, -8.8), 0.18, 0.32, 1.2, Vector3(deg_to_rad(52.0), 0.0, 0.0), 10)
	_batch_box("dark", Vector3(0.0, 0.25, 6.45), Vector3(0.24, 2.2, 0.95))

	# Mainmast & Crow's Nest basket & shroud ropes (batched!)
	_batch_cyl("dark", Vector3(0.0, DECK_Y + 5.6, -1.25), 0.14, 0.28, 11.4, Vector3.ZERO, 10)
	_batch_cyl("dark", Vector3(0.0, NEST_Y - 0.1, -1.1), 1.25, 1.05, 0.28, Vector3.ZERO, 14)
	for i in 8:
		var a := TAU * float(i) / 8.0
		_batch_cyl("dark", Vector3(cos(a) * 1.16, NEST_Y + 0.34, -1.1 + sin(a) * 1.16), 0.045, 0.045, 0.68, Vector3.ZERO, 6)
	for s in [-1.0, 1.0]:
		_batch_cyl("rope", Vector3(s * 1.65, 5.7, -1.25), 0.03, 0.03, 7.2, Vector3(0.0, 0.0, s * 0.16), 6)
	_batch_cyl("rope", Vector3(0.0, 8.2, -5.6), 0.035, 0.035, 11.8, Vector3(deg_to_rad(-44.0), 0.0, 0.0), 6)

	# Rope ladder rungs on mainmast & sides (all batched into 2 meshes!)
	for s in [-0.32, 0.32]:
		_batch_cyl("rope", Vector3(s, (DECK_Y + NEST_Y) * 0.5, -0.82), 0.035, 0.035, NEST_Y - DECK_Y, Vector3.ZERO, 6)
	for ri in 16:
		var ry := lerpf(DECK_Y + 0.35, NEST_Y - 0.25, float(ri) / 15.0)
		_batch_box("dark", Vector3(0.0, ry, -0.82), Vector3(0.68, 0.07, 0.07))
	for side_s in [-1.0, 1.0]:
		for zoff in [0.4, 1.2]:
			_batch_cyl("rope", Vector3(side_s * 2.45, 1.15, zoff), 0.035, 0.035, 2.8, Vector3.ZERO, 6)
		for ri in 7:
			var ry := lerpf(0.05, DECK_Y + 0.1, float(ri) / 6.0)
			_batch_box("dark", Vector3(side_s * 2.45, ry, 0.8), Vector3(0.08, 0.07, 0.85))
	_flush_batches(visual_rig, bmats)

	# Iron-Shod Ram upgrade (hidden until purchased from Trader!)
	ram_upgrade_node = Node3D.new()
	ram_upgrade_node.name = "IronRam"
	ram_upgrade_node.visible = false
	var iron_mat := StandardMaterial3D.new()
	iron_mat.albedo_color = Color(0.30, 0.33, 0.37)
	iron_mat.metallic = 0.85
	iron_mat.roughness = 0.28
	_mesh_cyl(ram_upgrade_node, Vector3(0.0, 0.75, -9.8), 0.04, 0.55, 3.8, iron_mat, Vector3(deg_to_rad(88.0), 0.0, 0.0))
	_mesh_box(ram_upgrade_node, Vector3(0.0, 0.75, -8.5), Vector3(0.95, 0.65, 1.2), trim_gold)
	visual_rig.add_child(ram_upgrade_node)

	# Warm stern lanterns + hold lantern (1 stern light + 1 hold light — sleek & fast!)
	for s in [-1.0, 1.0]:
		var lan := Lib.make("lantern/old_lantern_70ec1b6c", 0.55)
		lan.position = Vector3(s * 2.05, QDECK_Y + 1.65, 6.05)
		visual_rig.add_child(lan)
	var stern_lgt := OmniLight3D.new()
	stern_lgt.position = Vector3(0.0, QDECK_Y + 2.1, 6.05)
	stern_lgt.light_color = Color(1.0, 0.78, 0.42)
	stern_lgt.light_energy = 1.8
	stern_lgt.omni_range = 12.0
	visual_rig.add_child(stern_lgt)
	var hold_light := OmniLight3D.new()
	hold_light.position = Vector3(0.0, 1.95, -1.3)
	hold_light.light_color = Color(1.0, 0.82, 0.50)
	hold_light.light_energy = 1.9
	hold_light.omni_range = 8.0
	visual_rig.add_child(hold_light)

	# Bilge water plane inside the hold (rises when leaks are active!)
	bilge_mesh = MeshInstance3D.new()
	var bp := PlaneMesh.new()
	bp.size = Vector2(3.8, 5.4)
	bilge_mesh.mesh = bp
	bilge_mesh.position = Vector3(0.0, HOLD_Y + 0.02, -0.5)
	bilge_mesh.visible = false
	var bmat := StandardMaterial3D.new()
	bmat.albedo_color = Color(0.14, 0.46, 0.56, 0.78)
	bmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	bmat.roughness = 0.12
	bilge_mesh.material_override = bmat
	visual_rig.add_child(bilge_mesh)

	# Visual planks for the Mooring Gangplank
	if gangplank_node:
		_mesh_box(gangplank_node, Vector3(0.0, -0.08, -3.0), Vector3(1.75, 0.16, 6.0), deck_mat)
		for sx in [-0.78, 0.78]:
			_mesh_box(gangplank_node, Vector3(sx, 0.05, -3.0), Vector3(0.10, 0.12, 6.0), dark_wood)


func _build_sails_and_rigging() -> void:
	var mast_mat: StandardMaterial3D = Lib.surface("wood planks", _vis_rng, 2.5).duplicate()
	mast_mat.albedo_color = Color(0.46, 0.30, 0.18)
	var trim_gold := StandardMaterial3D.new()
	trim_gold.albedo_color = Color(0.86, 0.67, 0.24)
	trim_gold.metallic = 0.72
	trim_gold.roughness = 0.32

	# Crow's nest gilded top ring
	var nring := MeshInstance3D.new()
	var tor := TorusMesh.new()
	tor.inner_radius = 1.10
	tor.outer_radius = 1.24
	tor.rings = 16
	tor.ring_segments = 6
	nring.mesh = tor
	nring.position = Vector3(0.0, NEST_Y + 0.68, -1.1)
	nring.material_override = trim_gold
	visual_rig.add_child(nring)

	# Pivoting Yardarm + Billowing Mainsail!
	yard_pivot = Node3D.new()
	yard_pivot.name = "YardPivot"
	yard_pivot.position = Vector3(0.0, DECK_Y + 5.7, -1.25)
	visual_rig.add_child(yard_pivot)

	# Upper and lower yardarms
	_mesh_cyl(yard_pivot, Vector3(0.0, 2.45, -0.35), 0.10, 0.10, 7.8, mast_mat, Vector3(0.0, 0.0, PI * 0.5))
	_mesh_cyl(yard_pivot, Vector3(0.0, -2.45, -0.35), 0.08, 0.08, 7.2, mast_mat, Vector3(0.0, 0.0, PI * 0.5))

	# Lush billowing Mainsail mesh (subdivided quad with proper top-yard reefing!)
	var sail_m := MeshInstance3D.new()
	sail_m.name = "Mainsail"
	var quad := QuadMesh.new()
	quad.size = Vector2(7.2, 4.9)
	quad.subdivide_width = 16
	quad.subdivide_depth = 12
	sail_m.mesh = quad
	sail_m.position = Vector3(0.0, 0.0, -0.44)
	mainsail_mat = ShaderMaterial.new()
	mainsail_mat.shader = SAIL_SHADER
	mainsail_mat.set_shader_parameter("cloth_color", Color(0.97, 0.92, 0.80))
	mainsail_mat.set_shader_parameter("stripe_color", Color(0.15, 0.34, 0.60))
	mainsail_mat.set_shader_parameter("striped", 1.0)
	mainsail_mat.set_shader_parameter("half_height", 2.45)
	sail_m.material_override = mainsail_mat
	yard_pivot.add_child(sail_m)

	# Upper topsail (broad billowing canvas above crow's nest!)
	var top_m := MeshInstance3D.new()
	top_m.name = "Topsail"
	var tq := QuadMesh.new()
	tq.size = Vector2(4.9, 2.6)
	tq.subdivide_width = 10
	tq.subdivide_depth = 8
	top_m.mesh = tq
	top_m.position = Vector3(0.0, 4.25, -0.36)
	topsail_mat = mainsail_mat.duplicate()
	topsail_mat.set_shader_parameter("half_height", 1.30)
	top_m.material_override = topsail_mat
	yard_pivot.add_child(top_m)
	_mesh_cyl(yard_pivot, Vector3(0.0, 5.55, -0.32), 0.07, 0.07, 5.2, mast_mat, Vector3(0.0, 0.0, PI * 0.5))

	# Fore-jib canvas on bowsprit
	var jib_m := MeshInstance3D.new()
	var jq := QuadMesh.new()
	jq.size = Vector2(3.8, 4.4)
	jq.subdivide_width = 10
	jq.subdivide_depth = 8
	jib_m.mesh = jq
	jib_m.position = Vector3(0.0, DECK_Y + 3.8, -5.8)
	jib_m.rotation = Vector3(deg_to_rad(16.0), deg_to_rad(86.0), 0.0)
	jib_mat = ShaderMaterial.new()
	jib_mat.shader = SAIL_SHADER
	jib_mat.set_shader_parameter("cloth_color", Color(0.96, 0.91, 0.78))
	jib_mat.set_shader_parameter("stripe_color", Color(0.76, 0.25, 0.16))
	jib_mat.set_shader_parameter("striped", 0.0)
	jib_mat.set_shader_parameter("half_height", 2.2)
	jib_m.material_override = jib_mat
	visual_rig.add_child(jib_m)

	# Masthead Wind Pennant (rotates in world wind direction so you ALWAYS feel the wind!)
	pennant_node = Node3D.new()
	pennant_node.name = "WindPennant"
	pennant_node.position = Vector3(0.0, DECK_Y + 11.45, -1.25)
	visual_rig.add_child(pennant_node)
	var pmat := StandardMaterial3D.new()
	pmat.albedo_color = Color(0.92, 0.24, 0.14)
	pmat.emission_enabled = true
	pmat.emission = Color(0.45, 0.12, 0.05)
	pmat.roughness = 0.65
	_mesh_box(pennant_node, Vector3(0.0, 0.0, -1.2), Vector3(0.08, 0.42, 2.3), pmat)
	_mesh_box(pennant_node, Vector3(0.0, 0.0, -2.55), Vector3(0.06, 0.22, 0.75), trim_gold)


func _build_deck_props() -> void:
	# 1. Ship's Wheel at Helm
	wheel_node = Lib.make("ship_wheel/ship_helm_019353da", 1.15)
	wheel_node.position = POS_HELM + Vector3(0.0, 0.0, -0.55)
	visual_rig.add_child(wheel_node)

	# 2. Brass Binnacle Compass right forward of the Wheel (live rotating North needle & Wind vane!)
	var bin_mat := StandardMaterial3D.new()
	bin_mat.albedo_color = Color(0.84, 0.66, 0.24)
	bin_mat.metallic = 0.75
	bin_mat.roughness = 0.28
	var face_mat := StandardMaterial3D.new()
	face_mat.albedo_color = Color(0.94, 0.89, 0.74)
	face_mat.roughness = 0.4
	_mesh_cyl(visual_rig, POS_HELM + Vector3(0.0, 0.50, -1.25), 0.24, 0.28, 1.0, bin_mat)
	_mesh_cyl(visual_rig, POS_HELM + Vector3(0.0, 1.02, -1.25), 0.20, 0.20, 0.06, face_mat)
	compass_needle = Node3D.new()
	compass_needle.position = POS_HELM + Vector3(0.0, 1.07, -1.25)
	visual_rig.add_child(compass_needle)
	var red_m := StandardMaterial3D.new()
	red_m.albedo_color = Color(0.92, 0.18, 0.14)
	red_m.emission_enabled = true
	red_m.emission = Color(0.55, 0.08, 0.05)
	_mesh_box(compass_needle, Vector3(0.0, 0.0, -0.08), Vector3(0.04, 0.03, 0.16), red_m)
	wind_vane_3d = Node3D.new()
	wind_vane_3d.position = POS_HELM + Vector3(0.0, 1.11, -1.25)
	visual_rig.add_child(wind_vane_3d)
	var cyan_m := StandardMaterial3D.new()
	cyan_m.albedo_color = Color(0.25, 0.85, 0.98)
	cyan_m.emission_enabled = true
	cyan_m.emission = Color(0.15, 0.60, 0.80)
	_mesh_box(wind_vane_3d, Vector3(0.0, 0.0, -0.09), Vector3(0.03, 0.025, 0.18), cyan_m)

	# 3. Bow Anchor Capstan + Hanging Anchor
	var cap_wood: StandardMaterial3D = Lib.surface("wood planks", _vis_rng, 1.6).duplicate()
	cap_wood.albedo_color = Color(0.50, 0.34, 0.20)
	_mesh_cyl(visual_rig, POS_ANCHOR + Vector3(0.0, 0.45, 0.0), 0.42, 0.48, 0.9, cap_wood)
	_mesh_box(visual_rig, POS_ANCHOR + Vector3(0.0, 0.86, 0.0), Vector3(1.25, 0.12, 0.12), bin_mat)
	_mesh_box(visual_rig, POS_ANCHOR + Vector3(0.0, 0.86, 0.0), Vector3(0.12, 0.12, 1.25), bin_mat)
	anchor_vis = Lib.make("anchor/anchor_7549ebc6", 1.55)
	anchor_vis.position = Vector3(2.38, 1.2, -5.0)
	anchor_vis.rotation.y = PI * 0.5
	visual_rig.add_child(anchor_vis)

	# 4. Port & Starboard Naval Cannons
	port_cannon_node = Lib.make("cannon/ship_cannon_xyz_hw_3289a66b", 0.92)
	port_cannon_node.position = POS_PORT_CANNON
	port_cannon_node.rotation.y = PI * 0.5  # points -X (port!)
	visual_rig.add_child(port_cannon_node)
	stbd_cannon_node = Lib.make("cannon/ship_cannon_xyz_hw_3289a66b", 0.92)
	stbd_cannon_node.position = POS_STBD_CANNON
	stbd_cannon_node.rotation.y = -PI * 0.5  # points +X (starboard!)
	visual_rig.add_child(stbd_cannon_node)

	# Cannonball shot rack near mast
	var balls := Lib.make("pirate_kit/prop_cannonball", 0.32)
	balls.position = Vector3(-0.75, DECK_Y, -1.65)
	visual_rig.add_child(balls)

	# 5. Stern Fishing Rod (visible while casting!) & Bobber
	rod_vis = Lib.make("fishing_rod/fishing_rod_2cf6b1c0", 2.2)
	rod_vis.position = POS_FISH + Vector3(0.35, 0.85, 0.2)
	rod_vis.rotation = Vector3(deg_to_rad(-52.0), PI, 0.0)
	rod_vis.visible = false
	visual_rig.add_child(rod_vis)
	bobber_vis = MeshInstance3D.new()
	var sph := SphereMesh.new()
	sph.radius = 0.22
	sph.height = 0.44
	bobber_vis.mesh = sph
	var bmat := StandardMaterial3D.new()
	bmat.albedo_color = Color(0.95, 0.22, 0.14)
	bmat.emission_enabled = true
	bmat.emission = Color(0.85, 0.35, 0.10)
	bobber_vis.material_override = bmat
	bobber_vis.visible = false
	visual_rig.add_child(bobber_vis)

	# 6. Lower Hold: Plank Rack & Chart Table
	var plank_pile := Lib.make("resource_bits/wood_planks_stack_small", 0.55)
	plank_pile.position = POS_PLANK_RACK
	visual_rig.add_child(plank_pile)
	chart_table_node = Node3D.new()
	chart_table_node.position = POS_CHART_TABLE
	visual_rig.add_child(chart_table_node)
	_mesh_box(chart_table_node, Vector3(0.0, 0.42, 0.0), Vector3(1.5, 0.84, 0.95), cap_wood)
	var cmap := Lib.make("map/map_5e6aac9a", 0.55)
	cmap.position = Vector3(0.0, 0.86, 0.0)
	chart_table_node.add_child(cmap)

	# 7. Sovereign Coffer Pedestal on mid-deck (glowing gold pad where you bring the final chest!)
	chest_pedestal = Node3D.new()
	chest_pedestal.position = POS_PEDESTAL
	visual_rig.add_child(chest_pedestal)
	_mesh_box(chest_pedestal, Vector3(0.0, 0.08, 0.0), Vector3(1.3, 0.16, 1.0), bin_mat)
	chest_secured_vis = Lib.make("treasure_chest/chest_586ca136", 0.85)
	chest_secured_vis.position = Vector3(0.0, 0.16, 0.0)
	chest_secured_vis.visible = false
	chest_pedestal.add_child(chest_secured_vis)


func _build_wake() -> void:
	wake_mm = MultiMeshInstance3D.new()
	wake_mm.name = "ShipWake"
	wake_mm.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.instance_count = 24
	var q := PlaneMesh.new()
	q.size = Vector2(2.8, 2.8)
	mm.mesh = q
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.92, 0.97, 1.0, 0.46)
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	wake_mm.material_override = mat
	wake_mm.multimesh = mm
	add_child(wake_mm)
	wake_mm.top_level = true
	for i in 24:
		wake_pts.append({"pos": Vector3(0, -10, 0), "age": 9.0, "yaw": 0.0})


func _build_leaks() -> void:
	var spots := [Vector3(1.15, HOLD_Y, -0.8), Vector3(-1.15, HOLD_Y, 0.65)]
	for i in spots.size():
		var lp: Vector3 = spots[i]
		var n := Node3D.new()
		n.name = "HullLeak_%d" % i
		n.position = lp
		n.visible = false
		visual_rig.add_child(n)
		var jet: MeshInstance3D = null
		if seen:
			jet = MeshInstance3D.new()
			var c := CylinderMesh.new()
			c.top_radius = 0.38
			c.bottom_radius = 0.12
			c.height = 1.45
			jet.mesh = c
			jet.position.y = 0.72
			var jmat := StandardMaterial3D.new()
			jmat.albedo_color = Color(0.35, 0.85, 1.0, 0.85)
			jmat.emission_enabled = true
			jmat.emission = Color(0.25, 0.72, 1.0)
			jmat.emission_energy_multiplier = 1.6
			jmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			jet.material_override = jmat
			n.add_child(jet)
		leaks.append({"local": lp, "active": false, "node": n, "jet": jet})


func _build_loose_deck_crates() -> void:
	# Real RigidBody3D cargo barrels on the deck & hold that physically roll/shift and can be pushed!
	var locals := [Vector3(-1.55, DECK_Y + 0.55, -3.2), Vector3(1.55, DECK_Y + 0.55, -3.4), Vector3(1.2, HOLD_Y + 0.5, 0.9)]
	var models := ["fantasy_props_megakit/barrel", "fantasy_props_megakit/crate_wooden", "fantasy_props_megakit/barrel"]
	for i in locals.size():
		var rb := RigidBody3D.new()
		rb.name = "ShipCargo_%d" % i
		rb.mass = 18.0
		rb.linear_damp = 1.2
		rb.angular_damp = 2.0
		rb.collision_layer = 8
		rb.collision_mask = 1 | 2 | 8
		var col := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(0.68, 0.78, 0.68)
		col.shape = box
		col.position.y = 0.39
		rb.add_child(col)
		if seen:
			var m := Lib.make(models[i], 0.78)
			rb.add_child(m)
		rb.position = world_station(locals[i])
		add_child(rb)
		rb.top_level = true
		deck_crates.append(rb)


func active_leak_count() -> int:
	var c := 0
	for l in leaks:
		if l.active:
			c += 1
	return c


func first_active_leak_world() -> Vector3:
	for l in leaks:
		if l.active:
			return world_station(l.local)
	return Vector3.ZERO


func spring_leak() -> bool:
	for l in leaks:
		if not l.active:
			l.active = true
			l.node.visible = true
			leak_sprung.emit(active_leak_count())
			return true
	return false


func repair_nearest_leak(from_world: Vector3) -> bool:
	var best := -1
	var best_d := 3.2
	for i in leaks.size():
		if not leaks[i].active:
			continue
		var d := world_station(leaks[i].local).distance_to(from_world)
		if d < best_d:
			best_d = d
			best = i
	if best < 0:
		return false
	if planks <= 0 and not carrying_plank:
		return false
	if carrying_plank:
		carrying_plank = false
	else:
		planks = maxi(0, planks - 1)
	leaks[best].active = false
	leaks[best].node.visible = false
	bilge_level = maxf(0.0, bilge_level - 0.55)
	Yard.did("pour")  # bailed bilge water & sealed with plank
	Yard.did("prepare")
	if seen:
		Marks.burst(self, world_station(leaks[best].local) + Vector3.UP * 0.4, "sparks", 1.2)
	leak_repaired.emit()
	return true


func apply_upgrade(kind: String) -> void:
	match kind:
		"sails":
			has_silk_sails = true
			if seen and mainsail_mat:
				for sm in [mainsail_mat, topsail_mat, jib_mat]:
					if sm:
						sm.set_shader_parameter("cloth_color", Color(0.98, 0.90, 0.62))
						sm.set_shader_parameter("stripe_color", Color(0.76, 0.14, 0.14))
		"ram":
			has_iron_ram = true
			if ram_upgrade_node:
				ram_upgrade_node.visible = true
		"planks":
			planks += 2


func is_point_aboard(p: Vector3) -> bool:
	var loc := _flat_xf().affine_inverse() * p
	return absf(loc.x) < 3.0 and loc.z > -7.8 and loc.z < 6.8 and loc.y > HOLD_Y - 0.8 and loc.y < NEST_Y + 3.5


func set_gangplank(island_dock_world: Vector3, active: bool) -> void:
	if gangplank_node == null:
		return
	var gp_body := gangplank_node.get_child(0) as StaticBody3D
	if not active:
		gangplank_node.visible = false
		if gp_body: gp_body.collision_layer = 0
		return
	var local_dock := _flat_xf().affine_inverse() * island_dock_world
	var side_x := -2.35 if local_dock.x < 0.0 else 2.35
	var start_w := world_station(Vector3(side_x, DECK_Y + 0.05, 0.6))
	var to_dock := island_dock_world - start_w
	var flat_len := Vector2(to_dock.x, to_dock.z).length()
	if flat_len < 1.5 or flat_len > 24.0:
		gangplank_node.visible = false
		if gp_body: gp_body.collision_layer = 0
		return
	gangplank_node.visible = true
	if gp_body: gp_body.collision_layer = 1
	gangplank_node.top_level = true
	gangplank_node.global_position = start_w
	var yaw := atan2(-to_dock.x, -to_dock.z)
	var slope := atan2(to_dock.y, flat_len)
	gangplank_node.rotation = Vector3(slope, yaw, 0.0)
	gangplank_node.scale = Vector3(1.0, 1.0, clampf(flat_len / 6.0, 0.45, 4.0))


func fire_cannon(side_name: String, auto_target = null) -> bool:
	if cannon_cd > 0.0:
		return false
	if side_name == "port" and not port_loaded:
		return false
	if side_name == "stbd" and not stbd_loaded:
		return false
	var local_orig := POS_PORT_CANNON + Vector3(-0.7, 0.72, 0.0) if side_name == "port" else POS_STBD_CANNON + Vector3(0.7, 0.72, 0.0)
	var orig := world_station(local_orig)
	var dir := -ship_right() if side_name == "port" else ship_right()
	var launch_v := dir * 34.0 + Vector3.UP * 5.8 + velocity * 0.35
	if auto_target is Vector3:
		var to: Vector3 = auto_target - orig
		var flat := Vector2(to.x, to.z).length()
		if flat > 2.0 and flat < 92.0:
			var t_flight := clampf(flat / 36.0, 0.25, 2.4)
			var vy: float = (to.y + 0.5 * 14.0 * t_flight * t_flight) / t_flight
			launch_v = Vector3(to.x / t_flight, clampf(vy, 2.0, 18.0), to.z / t_flight)
	if side_name == "port":
		port_loaded = false
		port_reload = 2.1
	else:
		stbd_loaded = false
		stbd_reload = 2.1
	cannon_cd = 0.35
	Yard.did("shoot")
	if seen:
		Marks.burst(self, orig, "smoke", 1.4)
		Marks.burst(self, orig, "sparks", 1.1)
	cannon_fired.emit(side_name, orig, launch_v)
	return true


func reload_cannon(side_name: String) -> bool:
	if side_name == "port" and not port_loaded:
		port_loaded = true
		port_reload = 0.0
		Yard.did("reload")
		return true
	if side_name == "stbd" and not stbd_loaded:
		stbd_loaded = true
		stbd_reload = 0.0
		Yard.did("reload")
		return true
	return false


func step_ship(d: float, ocean: Node3D, hero: CharacterBody3D, cam: Camera3D, islands: Array, reefs: Array, broadside_target = null) -> Dictionary:
	_sim_t += d
	reef_scrape_cd = maxf(0.0, reef_scrape_cd - d)
	cannon_cd = maxf(0.0, cannon_cd - d)
	ram_cd = maxf(0.0, ram_cd - d)
	_trim_flash = maxf(0.0, _trim_flash - d)

	# Auto-reload deck cannons slowly after firing (or instant when manually loaded on deck!)
	if not port_loaded:
		port_reload -= d
		if port_reload <= 0.0:
			port_loaded = true
	if not stbd_loaded:
		stbd_reload -= d
		if stbd_reload <= 0.0:
			stbd_loaded = true

	var events := {"scraped_reef": false, "waterspout_hit": false, "boundary_push": false}
	var old_xf := prev_flat_xf
	var old_heading := heading

	# 1. Read helm controls when steering!
	var stick := Vector2.ZERO
	var want_trim := false
	var want_reef := false
	if at_helm:
		stick = Input.get_vector("left", "right", "forward", "back")
		want_trim = Input.is_action_pressed("r")
		want_reef = Input.is_action_pressed("zl")
		if Input.is_action_just_pressed("a"):
			anchored = not anchored
			if not anchored:
				sail_set = maxf(sail_set, 0.88)
				Yard.did("ride")
		if Input.is_action_just_pressed("b") or Input.is_action_just_pressed("zr"):
			# Fire whichever broadside faces the target (or right/left based on camera)
			var pick_side := "stbd"
			if broadside_target is Vector3:
				var rel: float = (broadside_target - position).dot(ship_right())
				pick_side = "stbd" if rel >= 0.0 else "port"
			elif not stbd_loaded and port_loaded:
				pick_side = "port"
			if not fire_cannon(pick_side, broadside_target):
				fire_cannon("port" if pick_side == "stbd" else "stbd", broadside_target)

	# 2. Compute rudder turn & sail setting from camera-relative stick!
	var fwd := ship_forward()
	var steer_turn := 0.0
	if at_helm and stick.length() > 0.12:
		var view_yaw: float = cam.yaw if cam else heading
		var wish_w := Vector3(stick.x, 0.0, stick.y).rotated(Vector3.UP, view_yaw)
		var desired_yaw := atan2(-wish_w.x, -wish_w.z)
		var diff := wrapf(desired_yaw - heading, -PI, PI)
		steer_turn = clampf(diff * 2.1, -1.0, 1.0)
		# Automatically un-anchor if pushing stick strongly forward for >0.2s? No, keep anchor explicit with A (or allow auto-weigh if anchored and holding stick hard? Wait: keeping A explicit teaches weighing anchor, AND wants() says press A!)
		if not anchored:
			if want_reef:
				sail_set = move_toward(sail_set, 0.25, d * 1.4)
			elif absf(diff) > 2.35 and stick.length() > 0.7:
				sail_set = move_toward(sail_set, 0.45, d * 0.9)
			else:
				sail_set = move_toward(sail_set, 1.0, d * 1.0)
	elif at_helm and want_reef:
		sail_set = move_toward(sail_set, 0.20, d * 1.6)

	# 3. Wind & Sail Trim physics!
	# Angle between ship heading and wind direction (0 = wind dead astern / running, PI = dead into wind / in irons)
	var wind_d: Vector3 = ocean.wind_dir
	var wind_align := fwd.dot(wind_d)  # +1 running before wind, 0 beam reach, -1 dead into wind
	var wind_cross := fwd.cross(wind_d).y  # positive = wind from port, negative = wind from starboard
	var opt_trim := clampf(atan2(wind_cross, maxf(wind_align + 0.5, 0.1)) * 0.72, -0.92, 0.92)
	if want_trim:
		sail_trim = move_toward(sail_trim, opt_trim, d * 3.8)
		_trim_flash = 0.25
		Yard.did("wind")
	else:
		# Sails naturally adjust partway toward trim when steering, rewarding active trim (`r`) for peak speed!
		sail_trim = move_toward(sail_trim, opt_trim * 0.65, d * 0.55)

	var trim_match := 1.0 - clampf(absf(sail_trim - opt_trim) / 1.15, 0.0, 0.55)
	var irons_cut := -0.82 if has_silk_sails else -0.74
	in_irons = wind_align < irons_cut and not anchored
	if in_irons:
		# Luffing in irons! Slow creep so tacking at 40-50 deg off wind is dramatically faster!
		sail_efficiency = lerpf(0.32 if has_silk_sails else 0.24, 0.55, (wind_align + 1.0) / (irons_cut + 1.0))
	else:
		# Close reach (0.82), Beam reach (1.08), Broad reach (1.22), Dead run (1.02)
		var base_eff := 0.80 + 0.32 * sin(clampf((wind_align + 0.85) / 1.85, 0.0, 1.0) * PI) + 0.14 * maxf(wind_align, 0.0)
		sail_efficiency = base_eff * trim_match

	# Bilge leak penalty
	var active_leaks := active_leak_count()
	if active_leaks > 0:
		bilge_level = minf(1.0, bilge_level + d * 0.045 * float(active_leaks))
	else:
		bilge_level = maxf(0.0, bilge_level - d * 0.05)

	var leak_slow := lerpf(1.0, 0.62, bilge_level)
	var base_max_speed: float = (18.2 if has_silk_sails else 14.2) * lerpf(0.95, 1.28, float(ocean.storm_mix))
	var hero_aboard := is_instance_valid(hero) and (at_helm or is_point_aboard(hero.global_position))
	# If the captain goes overboard, the sloop smoothly heaves-to so it never runs away!
	var target_speed := 0.0 if (anchored or not hero_aboard) else base_max_speed * sail_set * sail_efficiency * leak_slow * (1.12 if want_trim else 1.0)
	if not at_helm and hero_aboard and not anchored:
		target_speed *= 0.65  # steady cruise while walking deck/cannons/hold
	var turn_rate := (1.45 if anchored else 1.18 + 0.25 * clampf(speed / 12.0, 0.0, 1.0)) * (1.12 if has_silk_sails else 1.0)
	turn_vel = move_toward(turn_vel, steer_turn * turn_rate, d * 4.2)
	heading = wrapf(heading + turn_vel * d, -PI, PI)
	fwd = ship_forward()
	var decel := 9.5 if anchored else (6.5 if not hero_aboard else (6.8 if target_speed > speed else 4.2))
	speed = move_toward(speed, target_speed, decel * d)
	if not hero_aboard and speed < 0.8 and not anchored:
		anchored = true
	velocity = fwd * speed

	# 4. External sea forces: Waterspouts, Outer Storm Boundary, Island Hull Collision, Reefs!
	var sp: Dictionary = ocean.waterspout_force(position)
	if not anchored:
		velocity += sp.force
		heading = wrapf(heading + sp.spin * d, -PI, PI)
	if sp.hit:
		events.waterspout_hit = true
		if reef_scrape_cd <= 0.0:
			reef_scrape_cd = 6.0
			spring_leak()
			# Toss loose deck crates!
			for rb in deck_crates:
				if is_instance_valid(rb):
					rb.apply_central_impulse(Vector3(_rng.randf_range(-50, 50), 40, _rng.randf_range(-50, 50)))

	# Move ship horizontally
	position.x += velocity.x * d
	position.z += velocity.z * d

	# Outer ocean maelstrom boundary: gently curve back toward archipelago
	var r_dist := Vector2(position.x, position.z).length()
	if r_dist > ocean.PLAY_LIMIT:
		var inward := -Vector3(position.x, 0.0, position.z).normalized()
		position.x = -inward.x * ocean.PLAY_LIMIT
		position.z = -inward.z * ocean.PLAY_LIMIT
		var in_yaw := atan2(-inward.x, -inward.z)
		heading = lerp_angle(heading, in_yaw, clampf(d * 2.5, 0.0, 1.0))
		events.boundary_push = true

	# Soft hull collision against island coastlines (glances cleanly around headlands!)
	for isl in islands:
		var away := Vector2(position.x - isl.pos.x, position.z - isl.pos.z)
		var dist := away.length()
		var keep_out: float = isl.hull_radius + 4.8
		if dist < keep_out and dist > 0.01:
			var n2 := away / dist
			position.x = isl.pos.x + n2.x * keep_out
			position.z = isl.pos.z + n2.y * keep_out
			var into := velocity.x * n2.x + velocity.z * n2.y
			if into < 0.0:
				velocity.x -= n2.x * into
				velocity.z -= n2.y * into
				speed *= 0.84
				# Gentle tangential push so bow glides around curves cleanly
				var tang := Vector2(-n2.y, n2.x)
				if tang.dot(Vector2(fwd.x, fwd.z)) < 0.0:
					tang = -tang
				position.x += tang.x * 3.0 * d
				position.z += tang.y * 3.0 * d

	# Check jagged reefs (scraping slows ship, sparks spray, and springs a leak on hard scrapes!)
	for rf in reefs:
		var rdist := Vector2(position.x - rf.pos.x, position.z - rf.pos.z).length()
		if rdist < rf.radius + 2.8 and speed > 3.5:
			speed *= 0.88
			events.scraped_reef = true
			if reef_scrape_cd <= 0.0:
				reef_scrape_cd = 8.5
				spring_leak()
				if seen:
					Marks.burst(self, position + Vector3.UP * 1.2, "splash", 1.5)
					Marks.burst(self, position + Vector3.UP * 1.4, "sparks", 1.0)

	# 5. Wave heave, storm heel, and pitch!
	var wh_mid: float = ocean.wave_height(position.x, position.z)
	var wh_bow: float = ocean.wave_height(position.x + fwd.x * 5.5, position.z + fwd.z * 5.5)
	var wh_stbd: float = ocean.wave_height(position.x + ship_right().x * 2.4, position.z + ship_right().z * 2.4)
	heave = lerpf(heave, wh_mid - bilge_level * 0.42, clampf(d * 5.5, 0.0, 1.0))
	var wind_heel: float = -wind_cross * sail_set * float(ocean.wind_strength) * (0.14 if anchored else 0.24)
	var turn_heel := -turn_vel * clampf(speed / 14.0, 0.0, 1.0) * 0.14
	var wave_roll := (wh_stbd - wh_mid) * 0.16
	heel = lerpf(heel, clampf(wind_heel + turn_heel + wave_roll, -0.30, 0.30), clampf(d * 4.5, 0.0, 1.0))
	pitch = lerpf(pitch, clampf((wh_bow - wh_mid) * 0.08 - speed * 0.004, -0.14, 0.14), clampf(d * 5.0, 0.0, 1.0))

	position.y = heave
	rotation.y = heading
	if visual_rig:
		visual_rig.rotation = Vector3(pitch, 0.0, heel)
	# Keep hull_body level in pitch/roll (or tiny 3-deg feel) so walking & climbing stays rock-solid!
	hull_body.rotation = Vector3(pitch * 0.25, 0.0, heel * 0.25)

	# 6. Carry hero & loose deck cargo smoothly with ship translation & yaw!
	var new_xf := _flat_xf()
	var delta_xf := new_xf * old_xf.affine_inverse()
	var delta_yaw := wrapf(heading - old_heading, -PI, PI)

	if is_instance_valid(hero):
		if at_helm:
			hero.global_position = world_station(POS_HELM)
			hero.face = heading
			hero.rotation.y = heading
			hero.velocity = velocity
			if cam:
				cam.yaw = wrapf(cam.yaw + delta_yaw, -PI, PI)
		elif is_point_aboard(hero.global_position) and hero.mode != "swim":
			hero.global_position = delta_xf * hero.global_position
			hero.face = wrapf(hero.face + delta_yaw, -PI, PI)
			hero.rotation.y = hero.face
			if cam and absf(delta_yaw) > 0.0001:
				cam.yaw = wrapf(cam.yaw + delta_yaw, -PI, PI)
			# Detect reaching the Crow's Nest!
			if hero.global_position.y >= heave + NEST_Y - 0.55 and not nest_visited:
				nest_visited = true
				Yard.did("find hidden")
				Yard.did("map")
				crows_nest_reached.emit()

	for rb in deck_crates:
		if is_instance_valid(rb) and is_point_aboard(rb.global_position):
			rb.global_position = delta_xf * rb.global_position
			# Slight heel gravity nudge during storms so cargo visibly shifts!
			if absf(heel) > 0.14:
				rb.apply_central_force(-ship_right() * heel * 65.0)

	# 7. Fishing timer state machine (when hero stands at stern fishing!)
	if fishing_state != "idle":
		if at_helm or not is_instance_valid(hero) or hero.global_position.distance_to(world_station(POS_FISH)) > 3.2:
			fishing_state = "idle"
			if rod_vis: rod_vis.visible = false
			if bobber_vis: bobber_vis.visible = false
		else:
			fishing_t -= d
			if fishing_state == "cast" and fishing_t <= 0.0:
				fishing_state = "bite"
				fishing_t = 2.6
				if seen:
					Marks.burst(self, world_station(POS_FISH + Vector3(0.0, -QDECK_Y + 0.1, 3.6)), "splash", 1.2)
			elif fishing_state == "bite" and fishing_t <= 0.0:
				fishing_state = "cast"
				fishing_t = 2.4

	prev_flat_xf = new_xf
	if seen:
		_update_visuals(d, ocean)
	return events


func interact_fishing() -> String:
	if fishing_state == "idle":
		fishing_state = "cast"
		fishing_t = 2.4
		if rod_vis: rod_vis.visible = true
		if bobber_vis: bobber_vis.visible = true
		return "cast"
	if fishing_state == "bite":
		fishing_state = "idle"
		if rod_vis: rod_vis.visible = false
		if bobber_vis: bobber_vis.visible = false
		Yard.did("in time")
		Yard.treat("silver reef-fish")
		fish_caught.emit()
		return "caught"
	return "waiting"


func _update_visuals(d: float, ocean: Node3D) -> void:
	_vtick += 1
	if _vtick % 2 != 0:
		return
	var vd := d * 2.0
	# Yardarm trim & sail shader parameters (30 Hz visual update — silky smooth & half the CPU cost!)
	if yard_pivot:
		yard_pivot.rotation.y = lerpf(yard_pivot.rotation.y, sail_trim, clampf(vd * 6.0, 0.0, 1.0))
	if mainsail_mat:
		var belly := 0.22 if anchored else clampf(sail_efficiency * 0.92, 0.22, 1.15)
		var luff := 1.0 if in_irons else (0.28 if anchored else 0.04)
		var rf := 0.34 if anchored else lerpf(0.38, 1.0, sail_set)
		mainsail_mat.set_shader_parameter("belly", belly)
		mainsail_mat.set_shader_parameter("luff", luff)
		mainsail_mat.set_shader_parameter("reef", rf)
		mainsail_mat.set_shader_parameter("sim_time", _sim_t)
		if topsail_mat:
			topsail_mat.set_shader_parameter("belly", belly)
			topsail_mat.set_shader_parameter("luff", luff)
			topsail_mat.set_shader_parameter("reef", rf)
			topsail_mat.set_shader_parameter("sim_time", _sim_t)
	if jib_mat:
		jib_mat.set_shader_parameter("belly", 0.1 if anchored else clampf(sail_efficiency * 0.7, 0.15, 0.9))
		jib_mat.set_shader_parameter("luff", 1.0 if in_irons else 0.1)
		jib_mat.set_shader_parameter("reef", 0.25 if anchored else lerpf(0.35, 1.0, sail_set))
		jib_mat.set_shader_parameter("sim_time", _sim_t)
	if pennant_node:
		var wind_local: float = wrapf(float(ocean.wind_angle) - heading, -PI, PI)
		pennant_node.rotation.y = wind_local + sin(_sim_t * 8.5) * 0.12
	if wheel_node:
		wheel_node.rotation.z = lerpf(wheel_node.rotation.z, -turn_vel * 0.75, clampf(vd * 7.0, 0.0, 1.0))
	if compass_needle:
		compass_needle.rotation.y = -heading
	if wind_vane_3d:
		wind_vane_3d.rotation.y = wrapf(float(ocean.wind_angle) - heading, -PI, PI)
	if anchor_vis:
		anchor_vis.position.y = lerpf(anchor_vis.position.y, -1.6 if anchored else 1.25, clampf(vd * 3.5, 0.0, 1.0))
	if bilge_mesh:
		bilge_mesh.visible = bilge_level > 0.02
		bilge_mesh.position.y = HOLD_Y + 0.02 + bilge_level * 0.58
	for l in leaks:
		if l.active and l.jet:
			l.jet.scale.y = 0.8 + 0.35 * sin(_sim_t * 14.0)
	if bobber_vis and bobber_vis.visible:
		var dip := -0.45 if fishing_state == "bite" else sin(_sim_t * 5.0) * 0.10
		bobber_vis.position = POS_FISH + Vector3(0.0, -QDECK_Y + 0.05 + dip, 3.6)
	if wake_mm and _vtick % 4 == 0:
		var stern_w := world_station(Vector3(0.0, 0.0, 6.2))
		var mm := wake_mm.multimesh
		for i in wake_pts.size():
			wake_pts[i].age += d * 4.0
		if speed > 2.0:
			var oldest := 0
			for i in wake_pts.size():
				if wake_pts[i].age > wake_pts[oldest].age:
					oldest = i
			wake_pts[oldest] = {"pos": Vector3(stern_w.x, ocean.wave_height(stern_w.x, stern_w.z) + 0.14, stern_w.z), "age": 0.0, "yaw": heading}
		for i in wake_pts.size():
			var wp: Dictionary = wake_pts[i]
			if wp.age > 2.4:
				mm.set_instance_transform(i, Transform3D(Basis.from_scale(Vector3(0.001, 0.001, 0.001)), Vector3(0, -20, 0)))
			else:
				var k: float = wp.age / 2.4
				var sc := lerpf(0.85, 2.5, k) * (1.0 - k * 0.7)
				mm.set_instance_transform(i, Transform3D(Basis(Vector3.UP, wp.yaw) * Basis.from_scale(Vector3(sc, 1.0, sc)), wp.pos))
