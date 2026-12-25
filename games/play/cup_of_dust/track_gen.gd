extends Node3D
## Procedural 3D off-road & circuit track generator for Cup of Dust.
## Strict separation of deterministic physics/gameplay (phys_r) and lazy visual dressing (vis_r)
## ensures 0.0 m twin drift, <2s initial build, and lush biome visuals.

const Place := preload("res://kit/place.gd")
const Marks := preload("res://kit/marks.gd")

const PICKUP_KINDS := ["rocket", "shield", "oil", "repair"]
const PICKUP_MODELS := {
	"rocket": ["rocket/rocket_2b70c94c", 1.15, Color(1.0, 0.35, 0.12)],
	"shield": ["fantasy_weapons_bits/shield_b", 1.05, Color(0.22, 0.78, 1.0)],
	"oil": ["resource_bits/fuel_a_jerrycan", 0.95, Color(0.92, 0.62, 0.14)],
	"repair": ["rpg_tools_bits/wrench_a", 1.05, Color(0.24, 0.95, 0.42)],
}

var race_idx := 0
var biome := "desert"
var track_name := "Dustbowl Canyon"
var arena_origin := Vector3.ZERO
var seen := DisplayServer.get_name() != "headless"

var total_len := 460.0
var pts := PackedVector3Array()
var fwds := PackedVector3Array()
var rights := PackedVector3Array()
var ups := PackedVector3Array()
var half_ws := PackedFloat32Array()
var curvs := PackedFloat32Array()
var s_vals := PackedFloat32Array()
var surfaces := PackedStringArray()
var cw_sign := 1.0

var pit_side := 1.0
var pit_entry_idx := 0
var pit_bay_idx := 0
var pit_exit_idx := 0
var pit_entry_s := 0.0
var pit_bay_s := 0.0
var pit_exit_s := 0.0
var pit_entry_pos := Vector3.ZERO
var pit_bay_pos := Vector3.ZERO
var pit_exit_pos := Vector3.ZERO
var pit_pts := PackedVector3Array()

var sc_start_idx := 0
var sc_end_idx := 0
var sc_start_s := 0.0
var sc_end_s := 0.0
var sc_pts := PackedVector3Array()
var sc_crates := []
var sc_broken := false

var mud_start_idx := 0
var mud_end_idx := 0

var jump_idx := 0
var jump_s := 0.0
var jump_pos := Vector3.ZERO
var jump_end_idx := 0

var bridge_start_idx := 0
var bridge_end_idx := 0
var bridge_center_s := 0.0
var bridge_center := Vector3.ZERO
var bridge_fwd := Vector3.FORWARD
var bridge_right := Vector3.RIGHT
var bridge_span := 20.0
var bridge_half_w := 5.6
var bridge_angle := 0.0
var bridge_state := "closed"
var bridge_timer := 0.0
var bridge_cycle := 26.0
var bridge_leaf_a: AnimatableBody3D
var bridge_leaf_b: AnimatableBody3D
var bridge_pivot_a := Vector3.ZERO
var bridge_pivot_b := Vector3.ZERO
var bridge_lamps := []
var bypass_pts := PackedVector3Array()

var pickups := []
var loose_props := []
var oil_slicks := []
var spectators := []

var minimap_pts := PackedVector2Array()
var minimap_pit := PackedVector2Array()
var minimap_sc := PackedVector2Array()
var minimap_bounds := Rect2(-100, -100, 200, 200)

var _place: Node3D
var _vis_root: Node3D
var _vis_built := false
var _vis_seed := 1
var _grid_step := 7.0
var _grid_half := 126.0
var _grid_n := 37
var _grid_ys := PackedFloat32Array()
var _active := false
var _static_bodies := []
var _oil_mesh: CylinderMesh
var _oil_mat: StandardMaterial3D
var _clock := 0.0
var _last_bridge_angle := -1.0


## Builds all deterministic geometry, physics, pickups, loose RigidBody3Ds, and Yard roads.
## Call build_visuals() when the track first becomes active (or right away for Track 0).
func build_track(phys_r: RandomNumberGenerator, idx: int, biome_in: String, origin: Vector3, hard: float) -> void:
	race_idx = idx
	biome = biome_in
	arena_origin = origin
	position = Vector3.ZERO
	name = "Track_%d_%s" % [idx, biome]

	_vis_seed = phys_r.randi()
	var names := {
		"desert": ["Dustbowl Canyon", "Red Mesa Run", "Sunburn Wash", "Scorpion Ridge"],
		"forest": ["Pinehollow Rally", "Timber Creek", "Mossback Trail", "Cedar Switchback"],
		"town": ["Redbrick GP", "Harbor Circuit", "Clocktower Loop", "Cobble Quay"],
	}
	var pool: Array = names[biome]
	track_name = pool[phys_r.randi() % pool.size()]

	_generate_spline(phys_r, hard)
	_build_pit_and_shortcut_and_bypass()
	_build_safety_apron()
	_build_road_and_walls_physics()
	_build_pit_shortcut_bypass_physics()
	_build_drawbridge_physics()
	_place_pickups(phys_r)
	_place_loose_props()
	_build_minimap_data()


func build_visuals() -> void:
	if _vis_built or not seen:
		return
	_vis_built = true
	var vr := RandomNumberGenerator.new()
	vr.seed = _vis_seed

	_vis_root = Node3D.new()
	_vis_root.name = "Visuals"
	add_child(_vis_root)

	_place = Place.new()
	_place.name = "Place_%d" % race_idx
	_vis_root.add_child(_place)
	_place.start(vr, {"style": Lib.style})

	_build_terrain_visual(vr)
	_build_road_and_walls_visual(vr)
	_build_pit_shortcut_bypass_visual(vr)
	_build_drawbridge_visual(vr)
	_build_water_visual()
	_attach_pickup_visuals()
	_attach_loose_prop_visuals()
	_dress_scenery_visual(vr)
	_place.done(false)
	# Cull far-side-of-track MultiMesh props smoothly past 165m (still visible well into fog!)
	for c in _place.get_children():
		if c is MultiMeshInstance3D:
			c.visibility_range_end = 165.0
			c.visibility_range_end_margin = 15.0

	_oil_mesh = CylinderMesh.new()
	_oil_mesh.top_radius = 3.0
	_oil_mesh.bottom_radius = 3.2
	_oil_mesh.height = 0.06
	_oil_mesh.radial_segments = 14
	_oil_mat = StandardMaterial3D.new()
	_oil_mat.albedo_color = Color(0.05, 0.05, 0.08, 0.92)
	_oil_mat.roughness = 0.08
	_oil_mat.metallic = 0.55
	_oil_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA


func set_active_track(on: bool) -> void:
	_active = on
	if on and seen and not _vis_built:
		build_visuals()
	visible = on
	var layer := 1 if on else 0
	for sb: CollisionObject3D in _static_bodies:
		if is_instance_valid(sb):
			sb.collision_layer = layer
	if is_instance_valid(bridge_leaf_a):
		bridge_leaf_a.collision_layer = layer
	if is_instance_valid(bridge_leaf_b):
		bridge_leaf_b.collision_layer = layer
	for rb: RigidBody3D in loose_props:
		if is_instance_valid(rb):
			rb.freeze = not on
			if on:
				rb.sleeping = true
	if not on:
		for s in oil_slicks:
			if is_instance_valid(s.node):
				s.node.queue_free()
		oil_slicks.clear()


func bridge_passable() -> bool:
	return bridge_angle < 0.42


func step_track(d: float) -> void:
	if not _active:
		return
	_clock += d
	_step_bridge(d)
	_step_pickups(d)
	_step_oil(d)
	_check_shortcut_crates()


func _process(d: float) -> void:
	if not seen or not _active:
		return
	var ppos := Yard.me.position if is_instance_valid(Yard.me) else Vector3.ZERO
	for p in pickups:
		if p.active and is_instance_valid(p.visual) and ppos.distance_squared_to(p.pos) < 5625.0:
			p.visual.rotation.y += d * 2.2
			p.visual.position.y = 0.72 + 0.18 * sin(_clock * 3.4 + float(p.phase))


func _step_bridge(d: float) -> void:
	bridge_timer = fposmod(bridge_timer + d, bridge_cycle)
	var closed_dur := bridge_cycle * 0.52
	var warn_dur := 3.0
	var lift_dur := 2.4
	var open_dur := bridge_cycle - closed_dur - warn_dur - 2.0 * lift_dur
	var t := bridge_timer
	var max_ang := 0.84
	var target_ang := 0.0
	if t < closed_dur:
		bridge_state = "closed"
		target_ang = 0.0
	elif t < closed_dur + warn_dur:
		bridge_state = "warning"
		target_ang = 0.0
	elif t < closed_dur + warn_dur + lift_dur:
		bridge_state = "opening"
		target_ang = smoothstep(0.0, 1.0, (t - closed_dur - warn_dur) / lift_dur) * max_ang
	elif t < closed_dur + warn_dur + lift_dur + open_dur:
		bridge_state = "open"
		target_ang = max_ang
	else:
		bridge_state = "closing"
		target_ang = (1.0 - smoothstep(0.0, 1.0, (t - closed_dur - warn_dur - lift_dur - open_dur) / lift_dur)) * max_ang
	bridge_angle = target_ang

	if absf(bridge_angle - _last_bridge_angle) > 0.0005:
		_last_bridge_angle = bridge_angle
		var b_basis := Basis(bridge_right, Vector3.UP, -bridge_fwd).orthonormalized()
		if is_instance_valid(bridge_leaf_a):
			bridge_leaf_a.global_transform = Transform3D(b_basis * Basis(Vector3.RIGHT, bridge_angle), bridge_pivot_a)
		if is_instance_valid(bridge_leaf_b):
			bridge_leaf_b.global_transform = Transform3D(b_basis * Basis(Vector3.RIGHT, -bridge_angle), bridge_pivot_b)

	if seen and bridge_lamps.size() > 0:
		var col := Color(0.18, 0.96, 0.34)
		if bridge_state == "warning":
			col = Color(1.0, 0.72, 0.10) if fmod(_clock * 6.0, 1.0) > 0.45 else Color(0.22, 0.14, 0.04)
		elif bridge_state != "closed":
			col = Color(1.0, 0.14, 0.12)
		for m: StandardMaterial3D in bridge_lamps:
			m.albedo_color = col
			m.emission = col


func _step_pickups(d: float) -> void:
	for p in pickups:
		if not p.active:
			p.respawn -= d
			if p.respawn <= 0.0:
				p.active = true
				if is_instance_valid(p.node):
					p.node.visible = true


func _step_oil(d: float) -> void:
	var keep := []
	for o in oil_slicks:
		o.ttl -= d
		if o.ttl > 0.0:
			keep.append(o)
		elif is_instance_valid(o.node):
			o.node.queue_free()
	oil_slicks = keep


func _check_shortcut_crates() -> void:
	if sc_broken:
		return
	for c in sc_crates:
		if is_instance_valid(c.body) and c.body.global_position.distance_to(c.start_pos) > 1.2:
			sc_broken = true
			return


func spawn_oil_slick(at: Vector3, owner_buggy: Node3D) -> void:
	var n: Node3D = null
	if seen and _oil_mesh != null:
		var mi := MeshInstance3D.new()
		mi.mesh = _oil_mesh
		mi.material_override = _oil_mat
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(mi)
		mi.global_position = at + Vector3(0, 0.05, 0)
		n = mi
	oil_slicks.append({"node": n, "pos": at, "owner": owner_buggy, "ttl": 10.0, "radius": 3.2})


# ---- SPLINE GENERATION (100% DETERMINISTIC FROM phys_r) ----------------------------------------------------
func _generate_spline(r: RandomNumberGenerator, hard: float) -> void:
	cw_sign = 1.0 if r.randf() < 0.5 else -1.0
	var rot_all := r.randf() * TAU
	var archetype := r.randi() % 5
	var m_ctrl := 14
	var ctrl := PackedVector3Array()

	var base_r := 58.0 if biome == "town" else (62.0 if biome == "forest" else 65.0)
	var elev_amp := 2.0 if biome == "town" else (4.8 if biome == "forest" else 3.8)
	var phase1 := r.randf() * TAU
	var phase2 := r.randf() * TAU

	for k in m_ctrl:
		var u := float(k) / float(m_ctrl)
		var ang := cw_sign * (u * TAU + r.randf_range(-0.05, 0.05))
		var rad := base_r
		match archetype:
			0:
				rad += 13.0 * cos(2.0 * u * TAU) + 8.0 * sin(3.0 * u * TAU)
			1:
				rad += 15.0 * cos(2.0 * u * TAU + 0.4) - 8.0 * cos(4.0 * u * TAU)
			2:
				rad += 14.0 * cos(3.0 * u * TAU) + 7.0 * sin(2.0 * u * TAU)
			3:
				rad += 11.0 * sin(4.0 * u * TAU) + 10.0 * cos(u * TAU)
			_:
				rad += 14.0 * cos(2.0 * u * TAU - 0.5) + 9.0 * sin(5.0 * u * TAU)
		rad += r.randf_range(-6.0, 6.0)
		if k == 0 or k == 1 or k == m_ctrl - 1:
			rad = base_r + 4.0
		if k == 9:
			rad = base_r * 0.78
		elif k == 8 or k == 10:
			rad = base_r * 1.10
		rad = clampf(rad, 46.0, 84.0)

		var x := rad * cos(ang)
		var z := rad * sin(ang)
		var h := elev_amp * (0.65 * sin(2.0 * u * TAU + phase1) + 0.35 * cos(3.0 * u * TAU + phase2))
		if k <= 1 or k == m_ctrl - 1:
			h = 0.0
		elif k == 5:
			h = -1.4
		elif k == 11 or k == 12:
			h = 1.6
		ctrl.append(Vector3(x, h, z).rotated(Vector3.UP, rot_all) + arena_origin)

	var dense := PackedVector3Array()
	var sub := 18
	for k in m_ctrl:
		var p0 := ctrl[posmod(k - 1, m_ctrl)]
		var p1 := ctrl[k]
		var p2 := ctrl[(k + 1) % m_ctrl]
		var p3 := ctrl[(k + 2) % m_ctrl]
		for j in sub:
			dense.append(_catmull(p0, p1, p2, p3, float(j) / float(sub)))

	var cum := PackedFloat32Array([0.0])
	var acc := 0.0
	for i in dense.size():
		acc += dense[i].distance_to(dense[(i + 1) % dense.size()])
		cum.append(acc)
	total_len = acc

	var n_pts := clampi(roundi(total_len / 3.2), 115, 155)
	var ds := total_len / float(n_pts)
	pts.resize(n_pts)
	s_vals.resize(n_pts)
	var di := 0
	for i in n_pts:
		var target_s := i * ds
		while di < dense.size() - 1 and cum[di + 1] < target_s:
			di += 1
		var seg := maxf(cum[di + 1] - cum[di], 0.0001)
		pts[i] = dense[di].lerp(dense[(di + 1) % dense.size()], clampf((target_s - cum[di]) / seg, 0.0, 1.0))
		s_vals[i] = target_s

	# Enforce minimum 30m non-adjacent horizontal clearance between track legs so walls can NEVER cross another road leg!
	for _rep in 4:
		for i in n_pts:
			for j in range(i + 13, n_pts):
				if n_pts - (j - i) <= 12:
					continue
				var dx := pts[i].x - pts[j].x
				var dz := pts[i].z - pts[j].z
				var d2 := dx * dx + dz * dz
				if d2 < 900.0 and d2 > 0.01:  # < 30 m
					var d := sqrt(d2)
					var push := (30.0 - d) * 0.35 / d
					pts[i].x += dx * push
					pts[i].z += dz * push
					pts[j].x -= dx * push
					pts[j].z -= dz * push
	# Gentle XY smoothing pass after repulsion so bends stay silky smooth
	var sx := PackedFloat32Array(); sx.resize(n_pts)
	var sz := PackedFloat32Array(); sz.resize(n_pts)
	for i in n_pts:
		sx[i] = 0.2 * pts[posmod(i - 1, n_pts)].x + 0.6 * pts[i].x + 0.2 * pts[(i + 1) % n_pts].x
		sz[i] = 0.2 * pts[posmod(i - 1, n_pts)].z + 0.6 * pts[i].z + 0.2 * pts[(i + 1) % n_pts].z
	for i in n_pts:
		pts[i].x = sx[i]
		pts[i].z = sz[i]

	for _pass in 2:
		var ny := PackedFloat32Array()
		ny.resize(n_pts)
		for i in n_pts:
			ny[i] = 0.25 * pts[posmod(i - 1, n_pts)].y + 0.5 * pts[i].y + 0.25 * pts[(i + 1) % n_pts].y
		for i in n_pts:
			pts[i].y = ny[i]

	for offset in range(-8, 9):
		var idx := posmod(offset, n_pts)
		var k := 1.0 - smoothstep(4.0, 8.5, absf(float(offset)))
		pts[idx].y = lerpf(pts[idx].y, 0.0, k)

	# Mud dip around 34%..43%
	mud_start_idx = int(n_pts * 0.34)
	mud_end_idx = int(n_pts * 0.43)
	for i in range(mud_start_idx, mud_end_idx + 1):
		var u := float(i - mud_start_idx) / maxf(1.0, float(mud_end_idx - mud_start_idx))
		pts[i].y -= sin(u * PI) * 0.9

	# Jump ramp sector around 50%..56% (smooth takeoff -> shallow dip -> drivable sloped exit bank!)
	jump_idx = int(n_pts * 0.50)
	jump_end_idx = jump_idx + 8
	jump_s = s_vals[jump_idx]
	var jump_base_y := 0.5 * (pts[jump_idx - 2].y + pts[(jump_end_idx + 2) % n_pts].y)
	for off in range(-3, 11):
		var idx := (jump_idx + off) % n_pts
		if off < 0:
			pts[idx].y = lerpf(pts[idx].y, jump_base_y, 0.55)
		elif off <= 3:
			pts[idx].y = jump_base_y + (float(off) / 3.0) * 2.10
		elif off == 4:
			pts[idx].y = jump_base_y - 0.55
		elif off == 5:
			pts[idx].y = jump_base_y - 0.40
		elif off == 6:
			pts[idx].y = jump_base_y - 0.05
		elif off == 7:
			pts[idx].y = jump_base_y + 0.10
		else:
			pts[idx].y = lerpf(jump_base_y, pts[idx].y, float(off - 7) / 4.0)
	jump_pos = pts[jump_idx + 2]

	# Shortcut chord around 59%..72%
	sc_start_idx = int(n_pts * 0.59)
	sc_end_idx = int(n_pts * 0.72)
	sc_start_s = s_vals[sc_start_idx]
	sc_end_s = s_vals[sc_end_idx]

	# Opening drawbridge around 81%..86%
	bridge_start_idx = int(n_pts * 0.81)
	bridge_end_idx = bridge_start_idx + 6
	var br_y := maxf(1.4, 0.5 * (pts[bridge_start_idx - 2].y + pts[bridge_end_idx + 2].y))
	var p_a := pts[bridge_start_idx]
	var p_b := pts[bridge_end_idx]
	p_a.y = br_y
	p_b.y = br_y
	for i in range(bridge_start_idx, bridge_end_idx + 1):
		pts[i] = p_a.lerp(p_b, float(i - bridge_start_idx) / float(bridge_end_idx - bridge_start_idx))
	for off: int in [1, 2, 3]:
		pts[bridge_start_idx - off].y = lerpf(br_y, pts[bridge_start_idx - off].y, float(off) / 4.0)
		pts[(bridge_end_idx + off) % n_pts].y = lerpf(br_y, pts[(bridge_end_idx + off) % n_pts].y, float(off) / 4.0)

	fwds.resize(n_pts)
	rights.resize(n_pts)
	ups.resize(n_pts)
	curvs.resize(n_pts)
	half_ws.resize(n_pts)
	surfaces.resize(n_pts)

	for i in n_pts:
		var f := (pts[(i + 1) % n_pts] - pts[posmod(i - 1, n_pts)]).normalized()
		fwds[i] = f
		rights[i] = Vector3(f.x, 0.0, f.z).normalized().cross(Vector3.UP).normalized()

	for i in n_pts:
		var f_prev := Vector3(fwds[posmod(i - 2, n_pts)].x, 0.0, fwds[posmod(i - 2, n_pts)].z).normalized()
		var f_next := Vector3(fwds[(i + 2) % n_pts].x, 0.0, fwds[(i + 2) % n_pts].z).normalized()
		curvs[i] = -f_prev.cross(f_next).y

		var base_w := 7.2 if biome == "town" else 7.8
		var surf := "main"
		if i <= 6 or i >= n_pts - 8:
			surf = "start"
			base_w = 8.4
		elif i >= mud_start_idx and i <= mud_end_idx:
			surf = "mud"
			base_w = 8.4
		elif i >= jump_idx and i <= jump_end_idx:
			surf = "jump"
			base_w = 7.0
		elif i >= bridge_start_idx and i <= bridge_end_idx:
			surf = "bridge"
			base_w = bridge_half_w
		half_ws[i] = base_w
		surfaces[i] = surf

		var bank := clampf(curvs[i] * 0.40, -0.13, 0.13) if surf in ["main", "mud"] else 0.0
		ups[i] = Vector3.UP.rotated(Vector3(fwds[i].x, 0.0, fwds[i].z).normalized(), -bank).normalized()

	bridge_center = 0.5 * (pts[bridge_start_idx] + pts[bridge_end_idx])
	bridge_fwd = (pts[bridge_end_idx] - pts[bridge_start_idx]).normalized()
	bridge_right = Vector3(bridge_fwd.x, 0.0, bridge_fwd.z).normalized().cross(Vector3.UP).normalized()
	bridge_span = pts[bridge_start_idx].distance_to(pts[bridge_end_idx])
	bridge_center_s = s_vals[(bridge_start_idx + bridge_end_idx) / 2]
	bridge_cycle = lerpf(28.0, 20.0, hard)
	bridge_timer = r.randf() * bridge_cycle * 0.35


func _catmull(p0: Vector3, p1: Vector3, p2: Vector3, p3: Vector3, t: float) -> Vector3:
	var t2 := t * t
	var t3 := t2 * t
	return 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)


func _build_pit_and_shortcut_and_bypass() -> void:
	var n := pts.size()
	pit_side = 1.0 if (pts[0] - arena_origin).dot(rights[0]) >= 0.0 else -1.0
	pit_entry_idx = posmod(-10, n)
	pit_bay_idx = 0
	pit_exit_idx = 9
	pit_entry_s = s_vals[pit_entry_idx]
	pit_bay_s = s_vals[pit_bay_idx]
	pit_exit_s = s_vals[pit_exit_idx]

	pit_pts.clear()
	for k in range(-10, 10):
		var idx := posmod(k, n)
		var u := float(k + 10) / 19.0
		var bell := sin(u * PI)
		var off := (half_ws[idx] + 5.8) * smoothstep(0.0, 0.25, u) * smoothstep(1.0, 0.75, u)
		var p := pts[idx] + rights[idx] * (pit_side * maxf(off, bell * 10.5))
		p.y = pts[idx].y
		pit_pts.append(p)
	pit_entry_pos = pit_pts[0]
	pit_bay_pos = pit_pts[10]
	pit_exit_pos = pit_pts[pit_pts.size() - 1]

	sc_pts.clear()
	var sc_a := pts[sc_start_idx]
	var sc_b := pts[sc_end_idx]
	for j in 15:
		var u := float(j) / 14.0
		var p := sc_a.lerp(sc_b, u)
		p.y += sin(u * PI) * 0.4
		sc_pts.append(p)

	# Bridge bypass built directly along station rights[idx] so it is 100% seamless & parallel to the outer wall on any curvature!
	var out_br := 1.0 if (bridge_center - arena_origin).dot(bridge_right) >= 0.0 else -1.0
	bypass_pts.clear()
	var span_idx := bridge_end_idx - bridge_start_idx
	var total_bp := span_idx + 20
	for k in total_bp + 1:
		var idx_off := k - 10
		var idx := posmod(bridge_start_idx + idx_off, n)
		var u := float(k) / float(total_bp)
		var arc := sin(u * PI)
		var off := (half_ws[idx] + 8.5) * arc
		var p := pts[idx] + rights[idx] * (out_br * off)
		p.y = pts[idx].y
		bypass_pts.append(p)


# ---- PHYSICS COLLIDERS (100% IDENTICAL HEADLESS & DRAWN) ---------------------------------------------------
func _build_safety_apron() -> void:
	var step := 12.0
	var half := 114.0
	var gn := int(round(half * 2.0 / step)) + 1
	var ys := PackedFloat32Array()
	ys.resize(gn * gn)
	var mask := PackedByteArray()
	mask.resize(gn * gn)
	var n_pts := pts.size()
	for gz in gn:
		var wz := arena_origin.z - half + gz * step
		for gx in gn:
			var wx := arena_origin.x - half + gx * step
			var best_d2 := 1e18
			var best_y := 0.0
			for i in range(0, n_pts, 3):
				var dx := wx - pts[i].x
				var dz := wz - pts[i].z
				var d2 := dx * dx + dz * dz
				if d2 < best_d2:
					best_d2 = d2
					best_y = pts[i].y
			ys[gz * gn + gx] = best_y - 0.65
			var rel := Vector3(wx - bridge_center.x, 0.0, wz - bridge_center.z)
			var in_br := absf(rel.dot(bridge_fwd)) < bridge_span * 0.45 and absf(rel.dot(bridge_right)) < bridge_half_w + 3.5
			mask[gz * gn + gx] = 1 if (best_d2 < 38.0 * 38.0 and not in_br) else 0
	var faces := PackedVector3Array()
	for gz in gn - 1:
		var wz0 := arena_origin.z - half + gz * step
		var wz1 := wz0 + step
		for gx in gn - 1:
			var a := gz * gn + gx
			var b := a + 1
			var c := a + gn
			var d := c + 1
			if mask[a] == 0 and mask[b] == 0 and mask[c] == 0 and mask[d] == 0:
				continue
			var wx0 := arena_origin.x - half + gx * step
			var wx1 := wx0 + step
			faces.append_array([Vector3(wx0, ys[a], wz0), Vector3(wx1, ys[b], wz0), Vector3(wx0, ys[c], wz1),
				Vector3(wx1, ys[b], wz0), Vector3(wx1, ys[d], wz1), Vector3(wx0, ys[c], wz1)])
	_add_concave_body("SafetyApronBody", faces, 1)


func _build_road_and_walls_physics() -> void:
	var n := pts.size()
	var road_faces := PackedVector3Array()
	var wall_faces := PackedVector3Array()
	var out_br_side := 1.0 if (bridge_center - arena_origin).dot(bridge_right) >= 0.0 else -1.0
	var in_sc_side := 1.0 if (pts[sc_end_idx] - pts[sc_start_idx]).dot(rights[sc_start_idx]) >= 0.0 else -1.0
	var margin := 2.8 if biome == "town" else 3.6

	for i in n:
		var j := (i + 1) % n
		var is_bridge_gap := i >= bridge_start_idx and i < bridge_end_idx
		var is_jump_gap := i == jump_idx + 3
		if not is_bridge_gap and not is_jump_gap:
			var lift := Vector3(0, 0.04, 0)
			var cw0 := rights[i] * (half_ws[i] + 4.4)
			var cw1 := rights[j] * (half_ws[j] + 4.4)
			var ca := pts[i] - cw0 + lift
			var cb := pts[i] + cw0 + lift
			var cc := pts[j] - cw1 + lift
			var cd := pts[j] + cw1 + lift
			road_faces.append_array([ca, cc, cb, cb, cc, cd])
		elif is_jump_gap:
			var floor_y := minf(pts[i].y, pts[j].y) - 0.1
			var cw0 := rights[i] * (half_ws[i] + 4.4)
			var cw1 := rights[j] * (half_ws[j] + 4.4)
			var ca := Vector3(pts[i].x - cw0.x, floor_y, pts[i].z - cw0.z)
			var cb := Vector3(pts[i].x + cw0.x, floor_y, pts[i].z + cw0.z)
			var cc := Vector3(pts[j].x - cw1.x, pts[j].y + 0.04, pts[j].z - cw1.z)
			var cd := Vector3(pts[j].x + cw1.x, pts[j].y + 0.04, pts[j].z + cw1.z)
			road_faces.append_array([ca, cc, cb, cb, cc, cd])

		for side: float in [-1.0, 1.0]:
			var skip_wall := is_bridge_gap
			if side == pit_side and (i >= n - 12 or i <= 11):
				skip_wall = true
			if side == out_br_side and i >= bridge_start_idx - 10 and i <= bridge_end_idx + 10:
				skip_wall = true
			if skip_wall:
				continue
			var w0 := pts[i] + rights[i] * (side * (half_ws[i] + margin))
			var w1 := pts[j] + rights[j] * (side * (half_ws[j] + margin))
			if _wall_hits_branch(0.5 * (w0 + w1), i):
				continue
			w0.y = pts[i].y - 0.4
			w1.y = pts[j].y - 0.4
			var top0 := w0 + Vector3(0, 1.9, 0)
			var top1 := w1 + Vector3(0, 1.9, 0)
			if side > 0:
				wall_faces.append_array([w0, w1, top0, w1, top1, top0])
			else:
				wall_faces.append_array([top0, top1, w0, top1, w1, w0])

	_add_concave_body("RoadBody", road_faces, 1, false)
	# One-way inward wall normals: blocks leaving track, NEVER traps a buggy outside if it ever jumps a barrier!
	_add_concave_body("WallBody", wall_faces, 1, false)


func _build_pit_shortcut_bypass_physics() -> void:
	_add_ribbon_collider(pit_pts, 6.2, "PitRoadBody")
	_add_ribbon_collider(sc_pts, 7.0, "ShortcutBody")
	_add_ribbon_collider(bypass_pts, 8.0, "BypassBody")

	# Outer wall around Pit Lane (strictly outside both main road and pit lane!)
	var n_main := pts.size()
	var margin_m := 2.8 if biome == "town" else 3.6
	var pit_wall_pts := PackedVector3Array()
	pit_wall_pts.append(pts[posmod(-12, n_main)] + rights[posmod(-12, n_main)] * (pit_side * (half_ws[posmod(-12, n_main)] + margin_m)))
	for k in range(-10, 10):
		var idx := posmod(k, n_main)
		var pit_lat := absf((pit_pts[k + 10] - pts[idx]).dot(rights[idx]))
		var wall_off := maxf(half_ws[idx] + margin_m, pit_lat + 5.2)
		var wp := pts[idx] + rights[idx] * (pit_side * wall_off)
		wp.y = pts[idx].y
		pit_wall_pts.append(wp)
	pit_wall_pts.append(pts[11 % n_main] + rights[11 % n_main] * (pit_side * (half_ws[11 % n_main] + margin_m)))
	_add_wall_strip("PitWallBody", pit_wall_pts, pit_side)

	# Outer wall around Bridge Bypass: strictly parallel to bypass_pts & seamlessly flush with main wall at both ends!
	var out_br := 1.0 if (bridge_center - arena_origin).dot(bridge_right) >= 0.0 else -1.0
	var bw_pts := PackedVector3Array()
	var span_idx := bridge_end_idx - bridge_start_idx
	var total_bp := span_idx + 20
	for k in total_bp + 1:
		var idx_off := k - 10
		var idx := posmod(bridge_start_idx + idx_off, n_main)
		var u := float(k) / float(total_bp)
		var arc := sin(u * PI)
		var bp_off := (half_ws[idx] + 8.5) * arc
		var wall_off := maxf(half_ws[idx] + margin_m, bp_off + 6.2)
		var wp := pts[idx] + rights[idx] * (out_br * wall_off)
		wp.y = pts[idx].y
		bw_pts.append(wp)
	_add_wall_strip("BypassOuterWall", bw_pts, out_br)

	# Seal the outer side of the shortcut chord so nobody ever drifts off the shortcut onto the outside of the track!
	if sc_pts.size() > 6:
		var sc_mid := sc_pts[sc_pts.size() / 2]
		var sc_f0 := (sc_pts[sc_pts.size() - 1] - sc_pts[0]).normalized()
		var sc_rt0 := Vector3(sc_f0.x, 0.0, sc_f0.z).normalized().cross(Vector3.UP).normalized()
		var hair_mid := pts[(sc_start_idx + sc_end_idx) / 2]
		var away_from_hair := 1.0 if (sc_mid - hair_mid).dot(sc_rt0) >= 0.0 else -1.0
		var sc_wall := PackedVector3Array()
		for j in range(2, sc_pts.size() - 2):
			var f := (sc_pts[j + 1] - sc_pts[j - 1]).normalized()
			var rt := Vector3(f.x, 0.0, f.z).normalized().cross(Vector3.UP).normalized()
			sc_wall.append(sc_pts[j] + rt * (away_from_hair * 6.4))
		_add_wall_strip("ShortcutOuterWall", sc_wall, away_from_hair)


func _add_wall_strip(body_name: String, line: PackedVector3Array, side: float) -> void:
	var faces := PackedVector3Array()
	var n_main := pts.size()
	for i in line.size() - 1:
		var mid := 0.5 * (line[i] + line[i + 1])
		var hits_road := false
		for k in range(0, n_main, 2):
			var dx := mid.x - pts[k].x
			var dz := mid.z - pts[k].z
			var clr := half_ws[k] + 1.8
			if dx * dx + dz * dz < clr * clr:
				hits_road = true
				break
		if hits_road:
			continue
		var w0 := line[i] - Vector3(0, 0.4, 0)
		var w1 := line[i + 1] - Vector3(0, 0.4, 0)
		var t0 := w0 + Vector3(0, 1.9, 0)
		var t1 := w1 + Vector3(0, 1.9, 0)
		if side > 0:
			faces.append_array([w0, w1, t0, w1, t1, t0])
		else:
			faces.append_array([t0, t1, w0, t1, w1, w0])
	_add_concave_body(body_name, faces, 1, false)


func _add_ribbon_collider(line: PackedVector3Array, cw: float, body_name: String) -> void:
	var faces := PackedVector3Array()
	for i in line.size() - 1:
		var a := line[i]
		var b := line[i + 1]
		var f := (b - a).normalized()
		var rt := Vector3(f.x, 0.0, f.z).normalized().cross(Vector3.UP).normalized()
		var c0 := a - rt * cw + Vector3(0, 0.04, 0)
		var c1 := a + rt * cw + Vector3(0, 0.04, 0)
		var c2 := b - rt * cw + Vector3(0, 0.04, 0)
		var c3 := b + rt * cw + Vector3(0, 0.04, 0)
		faces.append_array([c0, c2, c1, c1, c2, c3])
	_add_concave_body(body_name, faces, 1)


func _build_drawbridge_physics() -> void:
	var leaf_len := bridge_span * 0.505
	var leaf_w := bridge_half_w * 2.0
	var leaf_thick := 0.55
	bridge_pivot_a = pts[bridge_start_idx]
	bridge_pivot_b = pts[bridge_end_idx]

	bridge_leaf_a = _make_bridge_leaf_body("BridgeLeafA", leaf_w, leaf_thick, leaf_len, -leaf_len * 0.5)
	bridge_leaf_b = _make_bridge_leaf_body("BridgeLeafB", leaf_w, leaf_thick, leaf_len, leaf_len * 0.5)
	add_child(bridge_leaf_a)
	add_child(bridge_leaf_b)
	_step_bridge(0.0)


func _make_bridge_leaf_body(node_name: String, w: float, h: float, l: float, z_off: float) -> AnimatableBody3D:
	var body := AnimatableBody3D.new()
	body.name = node_name
	body.sync_to_physics = false
	body.collision_layer = 1
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(w, h, l)
	cs.shape = box
	cs.position = Vector3(0, -h * 0.5 + 0.04, z_off)
	body.add_child(cs)
	return body


# ---- PICKUPS & LOOSE RIGIDBODY3D PROPS (PHYSICS UPFRONT, VISUALS LAZY) -------------------------------------
func _place_pickups(r: RandomNumberGenerator) -> void:
	var n := pts.size()
	var slots := [int(n * 0.14), int(n * 0.27), int(n * 0.45), int(n * 0.63), int(n * 0.77), int(n * 0.92)]
	for k in slots.size():
		var idx: int = slots[k] % n
		for lane: float in [-2.6, 2.6]:
			var kind: String = PICKUP_KINDS[(k + (0 if lane < 0 else 2) + r.randi()) % PICKUP_KINDS.size()]
			var pos := pts[idx] + rights[idx] * lane
			_spawn_pickup_logic(pos, kind, r.randf() * TAU)
	if sc_pts.size() > 6:
		_spawn_pickup_logic(sc_pts[sc_pts.size() / 2], "rocket", 1.2)


func _spawn_pickup_logic(pos: Vector3, kind: String, phase: float) -> void:
	var root := Node3D.new()
	root.position = pos
	add_child(root)
	Yard.thing(root, kind + " pickup", {"good": true, "size": Vector3(1.4, 1.4, 1.4)})
	pickups.append({"node": root, "pos": pos, "kind": kind, "active": true, "respawn": 0.0, "visual": null, "phase": phase})


func _place_loose_props() -> void:
	# 3 physical wooden barricade crates across the shortcut entrance
	if sc_pts.size() > 3:
		var m_pos := sc_pts[2]
		var m_fwd := (sc_pts[3] - sc_pts[1]).normalized()
		var m_rt := Vector3(m_fwd.x, 0.0, m_fwd.z).normalized().cross(Vector3.UP).normalized()
		for off: float in [-1.5, 0.0, 1.5]:
			var cp := m_pos + m_rt * off + Vector3(0, 0.08, 0)
			var rb := _make_loose_prop_body("toonshootergamekit/crate", 1.15, cp, 35.0, "crate")
			sc_crates.append({"body": rb, "start_pos": cp})
			Yard.thing(rb, "shortcut crate", {"use": true, "size": Vector3(1.1, 1.1, 1.1)})

	# 16 knockable apex traffic cones along corners
	var n := pts.size()
	var cone_count := 0
	for i in range(6, n - 4, 5):
		if absf(curvs[i]) > 0.055 and surfaces[i] in ["main", "mud"] and cone_count < 16:
			var inside_side := 1.0 if curvs[i] > 0.0 else -1.0
			var cp := pts[i] + rights[i] * (inside_side * (half_ws[i] - 1.1))
			_make_loose_prop_body("publictransport/trafficcone", 0.85, cp, 8.0, "cone")
			cone_count += 1

	# 6 knockable oil drums on pit/jump/mud edges
	var b_indices := [posmod(-12, n), 11, (jump_end_idx + 2) % n, (mud_start_idx + 2) % n, (mud_end_idx - 1) % n, int(n * 0.22)]
	for bi: int in b_indices:
		var side := -1.0 if (bi % 2 == 0) else 1.0
		var bp := pts[bi] + rights[bi] * (side * (half_ws[bi] - 0.6))
		_make_loose_prop_body("resource_bits/fuel_a_barrel", 1.05, bp, 28.0, "barrel")


func _make_loose_prop_body(model_id: String, tall: float, pos: Vector3, mass_kg: float, kind: String) -> RigidBody3D:
	var rb := RigidBody3D.new()
	rb.collision_layer = 8
	rb.collision_mask = 1 | 8
	rb.mass = mass_kg
	rb.linear_damp = 0.35
	rb.angular_damp = 0.5
	rb.sleeping = true
	rb.set_meta("loose_kind", kind)
	rb.set_meta("model_id", model_id)
	rb.set_meta("tall", tall)
	rb.position = pos + Vector3(0, tall * 0.5 + 0.02, 0)
	var cs := CollisionShape3D.new()
	var sh := BoxShape3D.new()
	sh.size = Vector3(tall * 0.8, tall, tall * 0.8)
	cs.shape = sh
	rb.add_child(cs)
	add_child(rb)
	loose_props.append(rb)
	return rb


# ---- VISUAL BUILDING (LAZY PER TRACK, NEVER TOUCHES GAMEPLAY RNG!) -----------------------------------------
func _attach_pickup_visuals() -> void:
	var tm := TorusMesh.new()
	tm.inner_radius = 0.78
	tm.outer_radius = 1.08
	tm.rings = 16
	tm.ring_segments = 8
	var ring_mats := {}
	for k in PICKUP_MODELS:
		var rm := StandardMaterial3D.new()
		rm.albedo_color = PICKUP_MODELS[k][2]
		rm.emission_enabled = true
		rm.emission = PICKUP_MODELS[k][2]
		rm.emission_energy_multiplier = 2.2
		ring_mats[k] = rm
	for p in pickups:
		var spec: Array = PICKUP_MODELS[p.kind]
		var vis := Lib.make(spec[0], spec[1])
		vis.position.y = 0.72
		for mi in vis.find_children("*", "MeshInstance3D", true, false):
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		p.node.add_child(vis)
		p.visual = vis
		var ring := MeshInstance3D.new()
		ring.mesh = tm
		ring.material_override = ring_mats[p.kind]
		ring.position.y = 0.16
		ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		p.node.add_child(ring)


func _attach_loose_prop_visuals() -> void:
	for rb: RigidBody3D in loose_props:
		var mid: String = rb.get_meta("model_id")
		var tall: float = rb.get_meta("tall")
		var m := Lib.make(mid, tall)
		m.position.y = -tall * 0.5
		if rb.get_meta("loose_kind", "") == "cone":
			for mi in m.find_children("*", "MeshInstance3D", true, false):
				mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		rb.add_child(m)


func _build_terrain_visual(r: RandomNumberGenerator) -> void:
	var noise := FastNoiseLite.new()
	noise.seed = r.randi() % 99999
	noise.frequency = 0.013
	noise.fractal_octaves = 3
	var noise2 := FastNoiseLite.new()
	noise2.seed = noise.seed + 53
	noise2.frequency = 0.028

	_grid_n = int(round(_grid_half * 2.0 / _grid_step)) + 1
	_grid_ys.resize(_grid_n * _grid_n)
	var hill_h := 16.0 if biome == "desert" else (14.0 if biome == "forest" else 4.5)
	var n_pts := pts.size()

	for gz in _grid_n:
		var wz := arena_origin.z - _grid_half + gz * _grid_step
		for gx in _grid_n:
			var wx := arena_origin.x - _grid_half + gx * _grid_step
			var p2 := Vector2(wx, wz)

			var h_bg := noise.get_noise_2d(wx, wz) * hill_h + noise2.get_noise_2d(wx, wz) * 2.2
			var rad_c := Vector2(wx - arena_origin.x, wz - arena_origin.z).length()
			if rad_c > 96.0:
				h_bg += smoothstep(96.0, 130.0, rad_c) * (18.0 if biome != "town" else 3.5)
			if biome == "desert":
				h_bg = lerpf(h_bg, roundf(h_bg / 4.0) * 4.0, 0.35)
			elif biome == "town":
				h_bg = clampf(h_bg * 0.25, -0.8, 2.5)

			var best_d := 1e9
			var best_y := 0.0
			var best_w := 7.5
			var best_surf := "main"
			for i in range(0, n_pts, 3):
				var q := pts[i]
				var d2 := (wx - q.x) * (wx - q.x) + (wz - q.z) * (wz - q.z)
				if d2 < best_d:
					best_d = d2
					best_y = q.y
					best_w = half_ws[i]
					best_surf = surfaces[i]
			best_d = sqrt(best_d)

			for poly in [[pit_pts, 6.8, "pit"], [sc_pts, 6.8, "sc"], [bypass_pts, 7.6, "bypass"]]:
				var arr: PackedVector3Array = poly[0]
				var pw: float = poly[1]
				var ps: String = poly[2]
				for q in arr:
					var d := p2.distance_to(Vector2(q.x, q.z))
					if d < best_d:
						best_d = d
						best_y = q.y
						best_w = pw
						best_surf = ps

			var rel_br := Vector3(wx - bridge_center.x, 0.0, wz - bridge_center.z)
			var along_br := absf(rel_br.dot(bridge_fwd))
			var across_br := absf(rel_br.dot(bridge_right))
			var in_river_cut := along_br < (bridge_span * 0.48) and across_br < 38.0

			# WIDE flat terrain hug margin (best_w + 8.5 m) guarantees terrain NEVER pokes through road, pit, shortcut, or bypass!
			var y_final := h_bg
			if best_surf == "bridge" and along_br < bridge_span * 0.46 and best_d < best_w + 4.0:
				y_final = bridge_center.y - 4.3
			elif best_d < best_w + 8.5:
				y_final = best_y - (0.55 if best_surf in ["bypass", "sc", "pit"] else 0.35)
			elif best_d < best_w + 28.0:
				var k := smoothstep(best_w + 8.5, best_w + 28.0, best_d)
				y_final = lerpf(best_y - 0.38, h_bg, k)

			if in_river_cut and best_surf != "bypass":
				var rk := 1.0 - smoothstep(bridge_span * 0.28, bridge_span * 0.54, along_br)
				y_final = lerpf(y_final, minf(y_final, bridge_center.y - 4.3), rk * smoothstep(38.0, 14.0, across_br))

			_grid_ys[gz * _grid_n + gx] = y_final

	var n := _grid_n
	var verts := PackedVector3Array(); verts.resize(n * n)
	var norms := PackedVector3Array(); norms.resize(n * n)
	var uvs := PackedVector2Array(); uvs.resize(n * n)
	var cols := PackedColorArray(); cols.resize(n * n)
	var idxs := PackedInt32Array(); idxs.resize((n - 1) * (n - 1) * 6)

	var flat_col := Color(0.95, 0.76, 0.52) if biome == "desert" else (Color(0.36, 0.62, 0.28) if biome == "forest" else Color(0.46, 0.62, 0.38))
	var slope_col := Color(0.72, 0.38, 0.22) if biome == "desert" else (Color(0.36, 0.35, 0.32) if biome == "forest" else Color(0.56, 0.58, 0.60))

	for gz in n:
		var wz := arena_origin.z - _grid_half + gz * _grid_step
		for gx in n:
			var wx := arena_origin.x - _grid_half + gx * _grid_step
			var vi := gz * n + gx
			verts[vi] = Vector3(wx, _grid_ys[vi], wz)
			uvs[vi] = Vector2(wx / 14.0, wz / 14.0)
			var hl := _grid_ys[gz * n + maxi(gx - 1, 0)]
			var hr := _grid_ys[gz * n + mini(gx + 1, n - 1)]
			var hu := _grid_ys[maxi(gz - 1, 0) * n + gx]
			var hd := _grid_ys[mini(gz + 1, n - 1) * n + gx]
			var nm := Vector3(hl - hr, 2.0 * _grid_step, hu - hd).normalized()
			norms[vi] = nm
			cols[vi] = flat_col.lerp(slope_col, clampf((1.0 - nm.y) * 4.5, 0.0, 1.0))

	var ki := 0
	for gz in n - 1:
		for gx in n - 1:
			var a := gz * n + gx
			var b := a + 1
			var c := a + n
			var d := c + 1
			idxs[ki] = a; idxs[ki + 1] = b; idxs[ki + 2] = c
			idxs[ki + 3] = b; idxs[ki + 4] = d; idxs[ki + 5] = c
			ki += 6

	var surf_id := "sand/sand_01_diff_toon" if biome == "desert" else ("grass/leafy_grass_diff_toon" if biome == "forest" else "grass/grass_ground_diff_toon")
	var tmat := _make_mat(surf_id, r, 1.0, Color.WHITE, true)
	var tmi := _add_array_mesh(_vis_root, verts, norms, uvs, cols, idxs, tmat)
	tmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_build_horizon_ring(tmat)


func _build_horizon_ring(mat: Material) -> void:
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var uvs := PackedVector2Array()
	var cols := PackedColorArray()
	var idxs := PackedInt32Array()
	var segs := 44
	var rings := [126.0, 195.0, 305.0, 440.0]
	var heights := [2.0, 22.0, 46.0, 30.0] if biome != "town" else [1.0, 6.0, 15.0, 10.0]
	var col := Color(0.86, 0.56, 0.34) if biome == "desert" else (Color(0.26, 0.46, 0.24) if biome == "forest" else Color(0.42, 0.48, 0.44))
	for ri in rings.size():
		for si in segs + 1:
			var a := float(si) / float(segs) * TAU
			var rad: float = rings[ri]
			var wx := arena_origin.x + cos(a) * rad
			var wz := arena_origin.z + sin(a) * rad
			var h: float = ground_y(wx, wz) - 0.5 if ri == 0 else heights[ri] * (0.65 + 0.35 * sin(a * 5.0 + ri * 1.7) + 0.2 * cos(a * 9.0))
			verts.append(Vector3(wx, h, wz))
			norms.append(Vector3.UP)
			uvs.append(Vector2(wx / 24.0, wz / 24.0))
			cols.append(col)
	var stride := segs + 1
	for ri in rings.size() - 1:
		for si in segs:
			var a := ri * stride + si
			var b := a + 1
			var c := a + stride
			var d := c + 1
			idxs.append_array([a, c, b, b, c, d])
	var mi := _add_array_mesh(_vis_root, verts, norms, uvs, cols, idxs, mat)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


func _build_road_and_walls_visual(r: RandomNumberGenerator) -> void:
	var n := pts.size()
	var rv := PackedVector3Array(); var rn := PackedVector3Array(); var ru := PackedVector2Array(); var rc := PackedColorArray(); var ri := PackedInt32Array()
	var curb_v := PackedVector3Array(); var curb_n := PackedVector3Array(); var curb_c := PackedColorArray(); var curb_i := PackedInt32Array()
	var wall_v := PackedVector3Array(); var wall_n := PackedVector3Array(); var wall_u := PackedVector2Array(); var wall_c := PackedColorArray(); var wall_i := PackedInt32Array()

	# High-contrast biome road tint so road pops unmistakably against terrain!
	var base_road_col := Color(0.48, 0.40, 0.36) if biome == "desert" else (Color(0.84, 0.68, 0.48) if biome == "forest" else Color(0.38, 0.40, 0.46))
	var mud_col := Color(0.28, 0.19, 0.12)
	var ramp_col := Color(0.96, 0.68, 0.22)
	var out_br_side := 1.0 if (bridge_center - arena_origin).dot(bridge_right) >= 0.0 else -1.0
	var in_sc_side := 1.0 if (pts[sc_end_idx] - pts[sc_start_idx]).dot(rights[sc_start_idx]) >= 0.0 else -1.0
	var margin := 2.8 if biome == "town" else 3.6

	for i in n:
		var j := (i + 1) % n
		var is_bridge_gap := i >= bridge_start_idx and i < bridge_end_idx
		var is_jump_gap := i == jump_idx + 3
		if not is_bridge_gap and not is_jump_gap:
			var lift := Vector3(0, 0.06, 0)
			var a := pts[i] - rights[i] * half_ws[i] + lift
			var b := pts[i] + rights[i] * half_ws[i] + lift
			var c := pts[j] - rights[j] * half_ws[j] + lift
			var d := pts[j] + rights[j] * half_ws[j] + lift
			var sk := Vector3(0, -0.45, 0)
			var a_sk := a + sk - rights[i] * 0.55
			var b_sk := b + sk + rights[i] * 0.55
			var c_sk := c + sk - rights[j] * 0.55
			var d_sk := d + sk + rights[j] * 0.55

			var col := base_road_col
			if surfaces[i] == "mud":
				col = mud_col
			elif surfaces[i] == "jump":
				col = ramp_col

			var v0 := rv.size()
			var s0 := s_vals[i] / 6.0
			var s1 := (s_vals[j] if j > i else total_len) / 6.0
			rv.append_array([a_sk, a, b, b_sk, c_sk, c, d, d_sk])
			rn.append_array([-rights[i], ups[i], ups[i], rights[i], -rights[j], ups[j], ups[j], rights[j]])
			ru.append_array([Vector2(-0.2, s0), Vector2(0.0, s0), Vector2(2.0, s0), Vector2(2.2, s0), Vector2(-0.2, s1), Vector2(0.0, s1), Vector2(2.0, s1), Vector2(2.2, s1)])
			var edge_col := col.darkened(0.28)
			rc.append_array([edge_col, col, col, edge_col, edge_col, col, col, edge_col])
			for strip in 3:
				var o := v0 + strip
				ri.append_array([o, o + 4, o + 1, o + 1, o + 4, o + 5])

			# Dashed bright center line along road for crystal-clear direction & speed sense!
			if i % 2 == 0 and surfaces[i] in ["main", "start"]:
				var cl_c := Color(0.98, 0.88, 0.32) if biome == "town" else Color(0.95, 0.90, 0.78)
				var cw := 0.22
				var l0 := pts[i] - rights[i] * cw + Vector3(0, 0.10, 0)
				var l1 := pts[i] + rights[i] * cw + Vector3(0, 0.10, 0)
				var l2 := pts[j] - rights[j] * cw + Vector3(0, 0.10, 0)
				var l3 := pts[j] + rights[j] * cw + Vector3(0, 0.10, 0)
				var lv := curb_v.size()
				curb_v.append_array([l0, l1, l2, l3])
				curb_n.append_array([Vector3.UP, Vector3.UP, Vector3.UP, Vector3.UP])
				curb_c.append_array([cl_c, cl_c, cl_c, cl_c])
				curb_i.append_array([lv, lv + 2, lv + 1, lv + 1, lv + 2, lv + 3])

			if surfaces[i] == "jump":
				var g_a := Vector3(a.x, ground_y(a.x, a.z) - 0.5, a.z)
				var g_b := Vector3(b.x, ground_y(b.x, b.z) - 0.5, b.z)
				var g_c := Vector3(c.x, ground_y(c.x, c.z) - 0.5, c.z)
				var g_d := Vector3(d.x, ground_y(d.x, d.z) - 0.5, d.z)
				var sv := rv.size()
				rv.append_array([a, c, g_c, g_a, b, g_b, g_d, d])
				rn.append_array([-rights[i], -rights[j], -rights[j], -rights[i], rights[i], rights[i], rights[j], rights[j]])
				ru.append_array([Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1), Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0)])
				var sc_c := Color(0.55, 0.36, 0.20)
				rc.append_array([sc_c, sc_c, sc_c, sc_c, sc_c, sc_c, sc_c, sc_c])
				ri.append_array([sv, sv + 2, sv + 1, sv, sv + 3, sv + 2, sv + 4, sv + 6, sv + 5, sv + 4, sv + 7, sv + 6])

		# Crisp red/white rumble curbs on curves & jump approach
		if (absf(curvs[i]) > 0.045 or surfaces[i] == "jump") and not is_bridge_gap and not is_jump_gap:
			var cc := Color(0.94, 0.16, 0.14) if (i % 2 == 0) else Color(0.98, 0.98, 0.96)
			for side: float in [-1.0, 1.0]:
				var e0 := pts[i] + rights[i] * (side * (half_ws[i] - 0.12)) + Vector3(0, 0.11, 0)
				var e1 := pts[j] + rights[j] * (side * (half_ws[j] - 0.12)) + Vector3(0, 0.11, 0)
				var o0 := pts[i] + rights[i] * (side * (half_ws[i] + 0.85)) + Vector3(0, 0.05, 0)
				var o1 := pts[j] + rights[j] * (side * (half_ws[j] + 0.85)) + Vector3(0, 0.05, 0)
				var cv := curb_v.size()
				if side > 0:
					curb_v.append_array([e0, o0, e1, o1])
				else:
					curb_v.append_array([o0, e0, o1, e1])
				curb_n.append_array([Vector3.UP, Vector3.UP, Vector3.UP, Vector3.UP])
				curb_c.append_array([cc, cc, cc, cc])
				curb_i.append_array([cv, cv + 2, cv + 1, cv + 1, cv + 2, cv + 3])

		# Sleek low trackside guardrail / barrier (1.0m tall with sloped outer embankment!)
		for side: float in [-1.0, 1.0]:
			var skip_wall := is_bridge_gap
			if side == pit_side and (i >= n - 12 or i <= 11):
				skip_wall = true
			if side == out_br_side and i >= bridge_start_idx - 10 and i <= bridge_end_idx + 10:
				skip_wall = true
			if skip_wall:
				continue
			var w0 := pts[i] + rights[i] * (side * (half_ws[i] + margin))
			var w1 := pts[j] + rights[j] * (side * (half_ws[j] + margin))
			if _wall_hits_branch(0.5 * (w0 + w1), i):
				continue
			w0.y = pts[i].y - 0.35
			w1.y = pts[j].y - 0.35
			var top0 := w0 + Vector3(0, 1.02, 0) + rights[i] * (side * 0.25)
			var top1 := w1 + Vector3(0, 1.02, 0) + rights[j] * (side * 0.25)
			var back0 := top0 + rights[i] * (side * 0.65) - Vector3(0, 0.25, 0)
			var back1 := top1 + rights[j] * (side * 0.65) - Vector3(0, 0.25, 0)
			var inward := -rights[i] * side
			var wv := wall_v.size()
			var wc := (Color(0.86, 0.84, 0.80) if (i % 2 == 0) else Color(0.84, 0.24, 0.18)) if biome == "town" else (Color(0.76, 0.50, 0.34) if biome == "desert" else Color(0.56, 0.42, 0.28))
			if side > 0:
				wall_v.append_array([w0, top0, w1, top1, top0, back0, top1, back1])
			else:
				wall_v.append_array([top0, w0, top1, w1, back0, top0, back1, top1])
			wall_n.append_array([inward, inward, inward, inward, Vector3.UP, Vector3.UP, Vector3.UP, Vector3.UP])
			var ws0 := s_vals[i] / 5.0
			var ws1 := (s_vals[j] if j > i else total_len) / 5.0
			wall_u.append_array([Vector2(0, ws0), Vector2(1, ws0), Vector2(0, ws1), Vector2(1, ws1), Vector2(0, ws0), Vector2(1, ws0), Vector2(0, ws1), Vector2(1, ws1)])
			wall_c.append_array([wc, wc, wc, wc, wc.darkened(0.15), wc.darkened(0.15), wc.darkened(0.15), wc.darkened(0.15)])
			wall_i.append_array([wv, wv + 2, wv + 1, wv + 2, wv + 3, wv + 1, wv + 4, wv + 6, wv + 5, wv + 6, wv + 7, wv + 5])

	var rsurf := "asphalt/road_damaged_diff_toon" if biome == "desert" else ("gravel/gravel_road_diff_toon" if biome == "forest" else "asphalt/asphalt_track_diff_toon")
	var rmi := _add_array_mesh(_vis_root, rv, rn, ru, rc, ri, _make_mat(rsurf, r, 1.0, Color.WHITE, true))
	rmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if curb_v.size() > 0:
		var cmat := StandardMaterial3D.new()
		cmat.vertex_color_use_as_albedo = true
		cmat.roughness = 0.72
		var cmi := _add_array_mesh(_vis_root, curb_v, curb_n, PackedVector2Array(), curb_c, curb_i, cmat)
		cmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if wall_v.size() > 0:
		var wsurf := "rock_cliff/rock_boulder_dry_diff_toon" if biome == "desert" else ("planks/weathered_brown_planks_diff_toon" if biome == "forest" else "concrete/precast_concrete_wall_diff_toon")
		_add_array_mesh(_vis_root, wall_v, wall_n, wall_u, wall_c, wall_i, _make_mat(wsurf, r, 1.0, Color.WHITE, true))
	_add_checkered_start_line()
	_add_mud_puddles()


func _add_checkered_start_line() -> void:
	var im := Image.create(16, 4, false, Image.FORMAT_RGB8)
	for y in 4:
		for x in 16:
			im.set_pixel(x, y, Color.WHITE if ((x + y) % 2 == 0) else Color(0.08, 0.08, 0.1))
	var mat := StandardMaterial3D.new()
	mat.albedo_texture = ImageTexture.create_from_image(im)
	mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
	mat.roughness = 0.65
	var q := QuadMesh.new()
	q.size = Vector2(half_ws[0] * 2.0, 2.8)
	var mi := MeshInstance3D.new()
	mi.mesh = q
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.transform = Transform3D(Basis(rights[0], Vector3.UP, -fwds[0]).orthonormalized() * Basis(Vector3.RIGHT, -PI * 0.5), pts[0] + Vector3(0, 0.10, 0))
	_vis_root.add_child(mi)


func _add_mud_puddles() -> void:
	var pmat := StandardMaterial3D.new()
	pmat.albedo_color = Color(0.22, 0.15, 0.09, 0.88)
	pmat.roughness = 0.10
	pmat.metallic = 0.35
	pmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	var cyl := CylinderMesh.new()
	cyl.top_radius = 1.0
	cyl.bottom_radius = 1.0
	cyl.height = 0.04
	cyl.radial_segments = 14
	for i in range(mud_start_idx + 1, mud_end_idx, 2):
		var mi := MeshInstance3D.new()
		mi.mesh = cyl
		mi.material_override = pmat
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mi.position = pts[i] + rights[i] * (-1.4 if (i % 4 == 0) else 1.2) + Vector3(0, 0.08, 0)
		mi.scale = Vector3(3.6, 1.0, 4.2)
		_vis_root.add_child(mi)


func _build_pit_shortcut_bypass_visual(r: RandomNumberGenerator) -> void:
	_add_ribbon_visual(pit_pts, 4.4, "asphalt/asphalt_pit_lane_diff_toon", r, Color(0.76, 0.80, 0.84))
	var sc_surf := "dirt/red_dirt_mud_01_diff_toon" if biome == "desert" else ("planks/weathered_brown_planks_diff_toon" if biome == "forest" else "paving/square_brick_paving_diff_toon")
	_add_ribbon_visual(sc_pts, 4.4, sc_surf, r, Color(0.88, 0.72, 0.48))
	_add_ribbon_visual(bypass_pts, 4.8, "gravel/gravel_road_diff_toon", r, Color(0.72, 0.66, 0.58))

	# Glowing green Pit Repair Bay pad
	var bay_mat := StandardMaterial3D.new()
	bay_mat.albedo_color = Color(0.18, 0.90, 0.40)
	bay_mat.emission_enabled = true
	bay_mat.emission = Color(0.12, 0.70, 0.30)
	bay_mat.emission_energy_multiplier = 0.8
	var q := QuadMesh.new()
	q.size = Vector2(5.4, 12.0)
	var mi := MeshInstance3D.new()
	mi.mesh = q
	mi.material_override = bay_mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.transform = Transform3D(Basis(rights[0], Vector3.UP, -fwds[0]).orthonormalized() * Basis(Vector3.RIGHT, -PI * 0.5), pit_bay_pos + Vector3(0, 0.11, 0))
	_vis_root.add_child(mi)


func _add_ribbon_visual(line: PackedVector3Array, half_w: float, surf_id: String, r: RandomNumberGenerator, tint: Color) -> void:
	var v := PackedVector3Array(); var n := PackedVector3Array(); var u := PackedVector2Array(); var c := PackedColorArray(); var idx := PackedInt32Array()
	var s_acc := 0.0
	for i in line.size() - 1:
		var a := line[i]
		var b := line[i + 1]
		var f := (b - a).normalized()
		var rt := Vector3(f.x, 0.0, f.z).normalized().cross(Vector3.UP).normalized()
		var p0 := a - rt * half_w + Vector3(0, 0.07, 0)
		var p1 := a + rt * half_w + Vector3(0, 0.07, 0)
		var p2 := b - rt * half_w + Vector3(0, 0.07, 0)
		var p3 := b + rt * half_w + Vector3(0, 0.07, 0)
		var s_next := s_acc + a.distance_to(b)
		var base := v.size()
		v.append_array([p0, p1, p2, p3])
		n.append_array([Vector3.UP, Vector3.UP, Vector3.UP, Vector3.UP])
		u.append_array([Vector2(0, s_acc / 5.0), Vector2(1.5, s_acc / 5.0), Vector2(0, s_next / 5.0), Vector2(1.5, s_next / 5.0)])
		c.append_array([tint, tint, tint, tint])
		idx.append_array([base, base + 2, base + 1, base + 1, base + 2, base + 3])
		s_acc = s_next
	var rmi := _add_array_mesh(_vis_root, v, n, u, c, idx, _make_mat(surf_id, r, 1.0, Color.WHITE, true))
	rmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


func _build_drawbridge_visual(r: RandomNumberGenerator) -> void:
	var leaf_len := bridge_span * 0.505
	var leaf_w := bridge_half_w * 2.0
	var leaf_thick := 0.55
	var surf := "metal/metal_plate_diff_toon" if biome != "forest" else "planks/weathered_brown_planks_diff_toon"
	var bmat := _make_mat(surf, r, 3.0, Color(0.84, 0.78, 0.72), false)
	var rmat := StandardMaterial3D.new()
	rmat.albedo_color = Color(0.96, 0.68, 0.14)
	rmat.roughness = 0.45

	for pair in [[bridge_leaf_a, -leaf_len * 0.5], [bridge_leaf_b, leaf_len * 0.5]]:
		var body: AnimatableBody3D = pair[0]
		var z_off: float = pair[1]
		var mi := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(leaf_w, leaf_thick, leaf_len)
		mi.mesh = bm
		mi.material_override = bmat
		mi.position = Vector3(0, -leaf_thick * 0.5 + 0.04, z_off)
		body.add_child(mi)
		for sx: float in [-leaf_w * 0.48, leaf_w * 0.48]:
			var rm := MeshInstance3D.new()
			var rbm := BoxMesh.new()
			rbm.size = Vector3(0.32, 0.55, leaf_len)
			rm.mesh = rbm
			rm.material_override = rmat
			rm.position = Vector3(sx, 0.28, z_off)
			body.add_child(rm)

	# Sleek overhead bridge gateway arches + huge readable signal lights!
	var yaw := atan2(-bridge_fwd.x, -bridge_fwd.z)
	var pmat := _make_mat("concrete/precast_concrete_wall_diff_toon" if biome == "town" else "rock_cliff/rock_06_diff_toon", r, 2.5, Color(0.75, 0.72, 0.68), false)
	var b_rot := Basis(Vector3.UP, yaw)
	for end_pt: Vector3 in [bridge_pivot_a, bridge_pivot_b]:
		for side: float in [-1.0, 1.0]:
			var tp := end_pt + bridge_right * (side * (bridge_half_w + 2.2))
			var tmi := MeshInstance3D.new()
			var tbm := BoxMesh.new()
			tbm.size = Vector3(1.1, 10.0, 1.1)
			tmi.mesh = tbm
			tmi.material_override = pmat
			tmi.transform = Transform3D(b_rot, tp + Vector3(0, 2.2, 0))
			_vis_root.add_child(tmi)
		# Overhead crossbar spanning cleanly over road
		var bar := MeshInstance3D.new()
		var bbm := BoxMesh.new()
		bbm.size = Vector3((bridge_half_w + 2.4) * 2.0, 0.85, 0.9)
		bar.mesh = bbm
		bar.material_override = rmat
		bar.transform = Transform3D(b_rot, end_pt + Vector3(0, 7.0, 0))
		_vis_root.add_child(bar)
		# Central hanging signal beacon (visible 80m away!)
		var lmat := StandardMaterial3D.new()
		lmat.albedo_color = Color(0.2, 0.95, 0.35)
		lmat.emission_enabled = true
		lmat.emission = Color(0.2, 0.95, 0.35)
		lmat.emission_energy_multiplier = 3.2
		bridge_lamps.append(lmat)
		var sp := SphereMesh.new()
		sp.radius = 0.72
		sp.height = 1.44
		var lmi := MeshInstance3D.new()
		lmi.mesh = sp
		lmi.material_override = lmat
		lmi.position = end_pt + Vector3(0, 6.2, 0)
		_vis_root.add_child(lmi)


func _build_water_visual() -> void:
	if biome == "desert":
		return
	var wmat := ShaderMaterial.new()
	wmat.shader = preload("res://kit/place_water.gdshader")
	wmat.set_shader_parameter("flow", Vector2(0.18, 0.06))
	var q := QuadMesh.new()
	q.size = Vector2(76.0, bridge_span * 1.15)
	var mi := MeshInstance3D.new()
	mi.mesh = q
	mi.material_override = wmat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.transform = Transform3D(Basis(bridge_right, Vector3.UP, -bridge_fwd).orthonormalized() * Basis(Vector3.RIGHT, -PI * 0.5), bridge_center + Vector3(0, -2.5, 0))
	_vis_root.add_child(mi)


func _dress_scenery_visual(r: RandomNumberGenerator) -> void:
	var n := pts.size()
	var start_yaw := atan2(-fwds[0].x, -fwds[0].z)

	# Start/Finish Gantry Arch + Flags (strictly outside barrier so chase camera never clips poles!)
	var arch_id := "platformer/arch_wide_red" if biome == "desert" else ("platformer/arch_wide_yellow" if biome == "forest" else "platformer/arch_wide_blue")
	_place.prop(arch_id, pts[0], start_yaw, 11.4, "none")
	for side: float in [-1.0, 1.0]:
		var f_off := half_ws[0] + (5.2 if side != pit_side else 15.5)
		var fp := pts[0] + rights[0] * (side * f_off)
		_place.prop("platformer/flag_a_red" if side < 0 else "platformer/flag_a_yellow", fp, start_yaw, 4.4, "none")
		var fp2 := pts[posmod(-4, n)] + rights[0] * (side * (f_off + 0.5))
		_place.prop("platformer/flag_a_yellow" if side < 0 else "platformer/flag_a_red", fp2, start_yaw, 3.8, "none")

	# Pit Lane Canopy + Tire Stacks (strictly clear of pit road!)
	_place.prop("tent/tent_canopy_rectangular_256b7c9e", pit_bay_pos + rights[0] * (pit_side * 1.6), start_yaw, 5.2, "none")
	_place.prop("toonshootergamekit/tires", pit_bay_pos + rights[0] * (pit_side * 5.6) - fwds[0] * 3.5, start_yaw, 1.2, "none")
	_place.prop("toonshootergamekit/tires", pit_bay_pos + rights[0] * (pit_side * 5.6) + fwds[0] * 3.5, start_yaw, 1.2, "none")

	# 2 cheering spectators right by the start gantry (looping animation started once!)
	for k in 2:
		var side := -pit_side if k == 0 else pit_side
		var along := -2.0 + k * 4.0
		var dist := half_ws[0] + (5.0 if side != pit_side else 15.0)
		var sp_pos := pts[0] + fwds[0] * along + rights[0] * (side * dist)
		sp_pos.y = ground_y(sp_pos.x, sp_pos.z)
		var sp := Lib.make("ultimate_animated_characters/casual2_male", 1.75)
		sp.position = sp_pos
		sp.rotation.y = start_yaw + (PI * 0.5 if side > 0 else -PI * 0.5)
		_vis_root.add_child(sp)
		Lib.play(sp, "cheer", 0.0, 1.0)
		spectators.append(sp)

	# Chevron turn boards placed cleanly OUTSIDE the containment wall, parallel to the outer curve!
	for i in range(5, n - 5, 5):
		if absf(curvs[i]) > 0.068 and surfaces[i] in ["main", "mud"]:
			var out_side := -1.0 if curvs[i] > 0.0 else 1.0
			var yaw := atan2(-fwds[i].x, -fwds[i].z)
			var sign_pos := pts[i] + rights[i] * (out_side * (half_ws[i] + 5.2))
			if _wall_hits_branch(sign_pos, i):
				continue
			sign_pos.y = pts[i].y
			var sign_id := "platformer/signage_arrows_right" if curvs[i] > 0.0 else "platformer/signage_arrows_left"
			# Align board tangentially along the outer barrier facing inward toward the track
			_place.prop(sign_id, sign_pos, yaw + (PI * 0.5 if out_side > 0 else -PI * 0.5), 1.45, "none")
			var tire_pos := pts[i] + rights[i] * (out_side * (half_ws[i] + 2.6))
			if not _wall_hits_branch(tire_pos, i):
				tire_pos.y = pts[i].y
				_place.prop("toonshootergamekit/tires", tire_pos, yaw, 0.95, "none")

	# Jump ramp flanking flags + Bypass outer mouth marker (placed outside containment barrier!)
	var jyaw := atan2(-fwds[jump_idx + 2].x, -fwds[jump_idx + 2].z)
	for side: float in [-1.0, 1.0]:
		var jf := pts[jump_idx + 2] + rights[jump_idx + 2] * (side * (half_ws[jump_idx + 2] + 4.6))
		if not _wall_hits_branch(jf, jump_idx + 2):
			_place.prop("platformer/flag_a_yellow", jf, jyaw, 3.6, "none")
		var lf := pts[jump_end_idx] + rights[jump_end_idx] * (side * (half_ws[jump_end_idx] + 4.6))
		if not _wall_hits_branch(lf, jump_end_idx):
			_place.prop("platformer/flag_a_red", lf, jyaw, 3.6, "none")
	if bypass_pts.size() > 6:
		var out_br_f := 1.0 if (bridge_center - arena_origin).dot(bridge_right) >= 0.0 else -1.0
		var bp_f := (bypass_pts[5] - bypass_pts[3]).normalized()
		var bp_rt := Vector3(bp_f.x, 0.0, bp_f.z).normalized().cross(Vector3.UP).normalized()
		var bp_yaw := atan2(-bp_f.x, -bp_f.z)
		_place.prop("platformer/flag_a_yellow", bypass_pts[4] + bp_rt * (out_br_f * 6.8), bp_yaw, 3.6, "none")

	match biome:
		"desert": _dress_desert(r)
		"forest": _dress_forest(r)
		"town": _dress_town(r)


func _dress_desert(r: RandomNumberGenerator) -> void:
	for i in range(mud_start_idx, mud_end_idx + 1, 3):
		for side: float in [-1.0, 1.0]:
			var p := pts[i] + rights[i] * (side * (half_ws[i] + r.randf_range(6.5, 12.0)))
			p.y = ground_y(p.x, p.z) - 0.1
			if _clear_of_roads(p, 12.0):
				_place.prop("ultimate_stylized_nature/palmtree_1", p, r.randf() * TAU, r.randf_range(7.0, 10.0), "none")
	for k in 3:
		var idx := int(pts.size() * (0.18 + k * 0.30))
		var side := 1.0 if (k % 2 == 0) else -1.0
		var p := pts[idx] + rights[idx] * (side * (half_ws[idx] + 19.0))
		p.y = ground_y(p.x, p.z) - 0.3
		if _clear_of_roads(p, 16.0):
			_place.prop("farmbuildings/windmill" if k != 1 else "farmbuildings/openbarn", p, r.randf() * TAU, 13.0 if k != 1 else 9.0, "none")
	for _k in 90:
		var p := arena_origin + Vector3(r.randf_range(-124, 124), 0, r.randf_range(-124, 124))
		if not _clear_of_roads(p, 21.0):
			continue
		p.y = ground_y(p.x, p.z) - 0.25
		if r.randf() < 0.45:
			var tall_r := r.randf_range(3.0, 5.8) if not _clear_of_roads(p, 30.0) else r.randf_range(5.0, 10.0)
			_place.prop("space_base_bits/rocks_b" if r.randf() < 0.6 else "space_base_bits/rocks_a", p, r.randf() * TAU, tall_r, "none")
		else:
			_place.prop("ultimatenature/cactus_2", p, r.randf() * TAU, r.randf_range(2.4, 4.4), "none")


func _dress_forest(r: RandomNumberGenerator) -> void:
	var b1 := pts[int(pts.size() * 0.14)] - rights[int(pts.size() * 0.14)] * (half_ws[0] + 19.0)
	b1.y = ground_y(b1.x, b1.z) - 0.3
	if _clear_of_roads(b1, 16.0):
		_place.prop("farmbuildings/barn", b1, r.randf() * TAU, 9.5, "none")
	for _k in 155:
		var p := arena_origin + Vector3(r.randf_range(-126, 126), 0, r.randf_range(-126, 126))
		if not _clear_of_roads(p, 14.0):
			continue
		p.y = ground_y(p.x, p.z) - 0.2
		var roll := r.randf()
		if roll < 0.45:
			_place.prop("stylized_nature_megakit/pine_1", p, r.randf() * TAU, r.randf_range(8.0, 13.5), "none")
		elif roll < 0.82:
			_place.prop("forest_nature/tree_1_a_color1" if r.randf() < 0.5 else "forest_nature/tree_2_a_color1", p, r.randf() * TAU, r.randf_range(6.5, 10.0), "none")
		else:
			_place.prop("stylized_nature_megakit/rock_medium_1", p, r.randf() * TAU, r.randf_range(1.8, 4.0), "none")


func _dress_town(r: RandomNumberGenerator) -> void:
	var bldgs := ["city_builder_bits/building_a_withoutbase", "city_builder_bits/building_c_withoutbase", "city_builder_bits/building_e_withoutbase"]
	var n := pts.size()
	for i in range(0, n, 8):
		if surfaces[i] in ["bridge", "jump"]:
			continue
		var side := 1.0 if ((i / 8) % 2 == 0) else -1.0
		if side == pit_side and (i >= n - 12 or i <= 11):
			continue
		var p := pts[i] + rights[i] * (side * (half_ws[i] + 4.4))
		p.y = maxf(pts[i].y, ground_y(p.x, p.z)) - 0.1
		var yaw := atan2(-fwds[i].x, -fwds[i].z) + (PI * 0.5 if side > 0 else -PI * 0.5)
		_place.prop("city_builder_bits/streetlight", p, yaw, 6.2, "none")
		if i % 24 == 0:
			_place.lamp(p + Vector3(0, 5.4, 0), Color(1.0, 0.78, 0.46), 2.4, 16.0, false)
	for i in range(3, n - 3, 5):
		for side: float in [-1.0, 1.0]:
			var p := pts[i] + rights[i] * (side * (half_ws[i] + 16.5))
			if not _clear_of_roads(p, 18.5):
				continue
			p.y = ground_y(p.x, p.z) - 0.4
			var yaw := atan2(-fwds[i].x, -fwds[i].z) + (PI * 0.5 if side > 0 else -PI * 0.5)
			_place.prop(bldgs[r.randi() % bldgs.size()], p, yaw, r.randf_range(9.5, 16.0), "none")
	for _k in 50:
		var p := arena_origin + Vector3(r.randf_range(-124, 124), 0, r.randf_range(-124, 124))
		if not _clear_of_roads(p, 19.0):
			continue
		p.y = ground_y(p.x, p.z) - 0.3
		if r.randf() < 0.65:
			_place.prop(bldgs[r.randi() % bldgs.size()], p, float(r.randi() % 4) * PI * 0.5, r.randf_range(10.0, 18.0), "none")
		else:
			_place.prop("forest_nature/tree_1_a_color1", p, r.randf() * TAU, r.randf_range(6.0, 9.0), "none")


func _clear_of_roads(p: Vector3, min_d: float) -> bool:
	var p2 := Vector2(p.x, p.z)
	for i in range(0, pts.size(), 2):
		if p2.distance_to(Vector2(pts[i].x, pts[i].z)) < min_d:
			return false
	for q in pit_pts:
		if p2.distance_to(Vector2(q.x, q.z)) < min_d * 0.9:
			return false
	for q in sc_pts:
		if p2.distance_to(Vector2(q.x, q.z)) < min_d * 0.9:
			return false
	for q in bypass_pts:
		if p2.distance_to(Vector2(q.x, q.z)) < min_d * 0.9:
			return false
	return true


func ground_y(wx: float, wz: float) -> float:
	if _grid_ys.is_empty():
		return 0.0
	var fx := clampf((wx - (arena_origin.x - _grid_half)) / _grid_step, 0.0, float(_grid_n - 1) - 0.001)
	var fz := clampf((wz - (arena_origin.z - _grid_half)) / _grid_step, 0.0, float(_grid_n - 1) - 0.001)
	var ix := int(fx)
	var iz := int(fz)
	var u := fx - ix
	var v := fz - iz
	return lerpf(lerpf(_grid_ys[iz * _grid_n + ix], _grid_ys[iz * _grid_n + ix + 1], u), lerpf(_grid_ys[(iz + 1) * _grid_n + ix], _grid_ys[(iz + 1) * _grid_n + ix + 1], u), v)


# ---- YARD SPOTS & ROADS ------------------------------------------------------------------------------------
func _register_spots_and_roads() -> void:
	var n := pts.size()
	var step_s := 4
	var main_names := []
	var main_indices := []
	for i in range(0, n, step_s):
		var sname := "t%d_m%d" % [race_idx, i]
		Yard.spot(sname, pts[i], 6.5)
		main_names.append(sname)
		main_indices.append(i)
	for k in main_names.size():
		var nxt := (k + 1) % main_names.size()
		var idx_a: int = main_indices[k]
		var idx_b: int = main_indices[nxt]
		var crosses_bridge := (idx_a >= bridge_start_idx - 2 and idx_a <= bridge_end_idx) or (idx_b >= bridge_start_idx and idx_b <= bridge_end_idx)
		var open_fn := Callable(self, "bridge_passable") if crosses_bridge else Callable()
		var how := "jump" if (idx_a >= jump_idx and idx_a <= jump_end_idx) else "ride"
		Yard.road(main_names[k], main_names[nxt], how, open_fn, true)

	var p_in := "t%d_pit_in" % race_idx
	var p_bay := "t%d_pit_bay" % race_idx
	var p_out := "t%d_pit_out" % race_idx
	Yard.spot(p_in, pit_entry_pos, 5.5)
	Yard.spot(p_bay, pit_bay_pos, 5.5)
	Yard.spot(p_out, pit_exit_pos, 5.5)
	Yard.road(main_names[_nearest_spot_k(main_indices, pit_entry_idx)], p_in, "ride", Callable(), true)
	Yard.road(p_in, p_bay, "ride", Callable(), true)
	Yard.road(p_bay, p_out, "ride", Callable(), true)
	Yard.road(p_out, main_names[_nearest_spot_k(main_indices, pit_exit_idx)], "ride", Callable(), true)

	var sc_mid_a := "t%d_sc_a" % race_idx
	var sc_mid_b := "t%d_sc_b" % race_idx
	Yard.spot(sc_mid_a, sc_pts[4], 5.0)
	Yard.spot(sc_mid_b, sc_pts[sc_pts.size() - 5], 5.0)
	Yard.road(main_names[_nearest_spot_k(main_indices, sc_start_idx)], sc_mid_a, "ride", Callable(), true)
	Yard.road(sc_mid_a, sc_mid_b, "ride", Callable(), true)
	Yard.road(sc_mid_b, main_names[_nearest_spot_k(main_indices, sc_end_idx)], "ride", Callable(), true)

	var bp_a := "t%d_bp_a" % race_idx
	var bp_b := "t%d_bp_b" % race_idx
	Yard.spot(bp_a, bypass_pts[4], 5.5)
	Yard.spot(bp_b, bypass_pts[bypass_pts.size() - 5], 5.5)
	Yard.road(main_names[_nearest_spot_k(main_indices, posmod(bridge_start_idx - 8, n))], bp_a, "ride", Callable(), true)
	Yard.road(bp_a, bp_b, "ride", Callable(), true)
	Yard.road(bp_b, main_names[_nearest_spot_k(main_indices, (bridge_end_idx + 8) % n)], "ride", Callable(), true)


func _nearest_spot_k(indices: Array, target: int) -> int:
	var best_k := 0
	var best_d := 9999
	var n := pts.size()
	for k in indices.size():
		var d := mini(absi(indices[k] - target), n - absi(indices[k] - target))
		if d < best_d:
			best_d = d
			best_k = k
	return best_k


# ---- QUERIES -----------------------------------------------------------------------------------------------
func get_grid_transform(slot: int) -> Transform3D:
	var row := slot / 2
	var col := -1.0 if (slot % 2 == 0) else 1.0
	var back_s := fposmod(total_len - 7.5 - float(row) * 6.2 - (0.0 if col < 0 else 2.2), total_len)
	var sample := sample_at_s(back_s)
	var p: Vector3 = sample.pos + sample.right * (col * 2.8) + Vector3(0, 0.2, 0)
	return Transform3D(Basis(sample.right, Vector3.UP, -sample.fwd).orthonormalized(), p)


func sample_at_s(s: float) -> Dictionary:
	var n := pts.size()
	var sw := fposmod(s, total_len)
	var ds := total_len / float(n)
	var fidx := sw / ds
	var i := clampi(int(fidx), 0, n - 1)
	var j := (i + 1) % n
	var a := clampf(fidx - float(i), 0.0, 1.0)
	return {
		"idx": i, "s": sw,
		"pos": pts[i].lerp(pts[j], a),
		"fwd": fwds[i].lerp(fwds[j], a).normalized(),
		"right": rights[i].lerp(rights[j], a).normalized(),
		"up": ups[i].lerp(ups[j], a).normalized(),
		"half_w": lerpf(half_ws[i], half_ws[j], a),
		"curv": lerpf(curvs[i], curvs[j], a),
		"surface": surfaces[i],
	}


## Zero-allocation typed track projection straight into a Buggy node (replaces hot Dictionary allocations!).
func project_into(b: Node3D) -> void:
	var pos: Vector3 = b.position
	var hint_idx: int = b.last_idx
	var n := pts.size()
	var best_i := 0
	var best_d2 := 1e18
	if hint_idx >= 0 and hint_idx < n:
		for off in range(-6, 12):
			var idx := posmod(hint_idx + off, n)
			var dx := pos.x - pts[idx].x
			var dz := pos.z - pts[idx].z
			var d2 := dx * dx + dz * dz
			if d2 < best_d2:
				best_d2 = d2
				best_i = idx
	if best_d2 > 420.0 or hint_idx < 0:
		for idx in n:
			var dx := pos.x - pts[idx].x
			var dz := pos.z - pts[idx].z
			var d2 := dx * dx + dz * dz
			if d2 < best_d2:
				best_d2 = d2
				best_i = idx

	var p := pts[best_i]
	var f := fwds[best_i]
	var rt := rights[best_i]
	var rel := pos - p
	var lat := rel.dot(rt)
	var s := fposmod(s_vals[best_i] + rel.dot(f), total_len)
	var hw := half_ws[best_i]
	var surf := surfaces[best_i]
	var on_road := absf(lat) <= hw + 0.5

	var in_sc := false
	if absf(lat) > hw * 0.55 and sc_pts.size() > 4 and pos.distance_squared_to(sc_pts[sc_pts.size() / 2]) < 2600.0:
		var sc_frac := _poly_frac(pos, sc_pts)
		if sc_frac > 0.08 and sc_frac < 0.92 and _poly_dist(pos, sc_pts) < 7.2:
			in_sc = true
			on_road = true
			surf = "dirt"
			s = lerpf(sc_start_s, sc_end_s, sc_frac)

	var in_pit := false
	var in_pit_bay := false
	if absf(lat) > hw * 0.78 and pos.distance_squared_to(pit_bay_pos) < 2500.0:
		if _poly_dist(pos, pit_pts) < 6.5:
			in_pit = true
			on_road = true
			surf = "pit"
			if pos.distance_to(pit_bay_pos) < 7.5:
				in_pit_bay = true

	var in_bypass := false
	if absf(lat) > hw * 0.72 and pos.distance_squared_to(bridge_center) < 3000.0:
		if _poly_dist(pos, bypass_pts) < 7.5:
			in_bypass = true
			on_road = true
			surf = "mud"

	b.last_idx = best_i
	b.p_idx = best_i
	b.p_s = s
	b.p_lat = lat
	b.p_pos = p
	b.p_fwd = f
	b.p_right = rt
	b.p_up = ups[best_i]
	b.p_half_w = hw
	b.p_surf = surf
	b.p_on_road = on_road
	b.p_in_pit = in_pit
	b.p_in_pit_bay = in_pit_bay
	b.p_in_sc = in_sc
	b.p_in_bypass = in_bypass


func project_point(pos: Vector3, hint_idx := -1) -> Dictionary:
	var n := pts.size()
	var best_i := 0
	var best_d2 := 1e18
	if hint_idx >= 0 and hint_idx < n:
		for off in range(-6, 12):
			var idx := posmod(hint_idx + off, n)
			var dx := pos.x - pts[idx].x
			var dz := pos.z - pts[idx].z
			var d2 := dx * dx + dz * dz
			if d2 < best_d2:
				best_d2 = d2
				best_i = idx
	if best_d2 > 420.0 or hint_idx < 0:
		for idx in n:
			var dx := pos.x - pts[idx].x
			var dz := pos.z - pts[idx].z
			var d2 := dx * dx + dz * dz
			if d2 < best_d2:
				best_d2 = d2
				best_i = idx

	var p := pts[best_i]
	var f := fwds[best_i]
	var rt := rights[best_i]
	var rel := pos - p
	var lat := rel.dot(rt)
	var s := fposmod(s_vals[best_i] + rel.dot(f), total_len)
	var hw := half_ws[best_i]
	var surf := surfaces[best_i]
	var on_road := absf(lat) <= hw + 0.5

	var in_sc := false
	if absf(lat) > hw * 0.55 and sc_pts.size() > 4 and pos.distance_squared_to(sc_pts[sc_pts.size() / 2]) < 2600.0:
		var sc_frac := _poly_frac(pos, sc_pts)
		if sc_frac > 0.08 and sc_frac < 0.92 and _poly_dist(pos, sc_pts) < 7.2:
			in_sc = true
			on_road = true
			surf = "dirt"
			s = lerpf(sc_start_s, sc_end_s, sc_frac)

	var in_pit := false
	var in_pit_bay := false
	if absf(lat) > hw * 0.78 and pos.distance_squared_to(pit_bay_pos) < 2500.0:
		if _poly_dist(pos, pit_pts) < 6.5:
			in_pit = true
			on_road = true
			surf = "pit"
			if pos.distance_to(pit_bay_pos) < 7.5:
				in_pit_bay = true

	var in_bypass := false
	if absf(lat) > hw * 0.72 and pos.distance_squared_to(bridge_center) < 3000.0:
		if _poly_dist(pos, bypass_pts) < 7.5:
			in_bypass = true
			on_road = true
			surf = "mud"

	return {
		"idx": best_i, "s": s, "lat": lat, "dist_y": pos.y - p.y,
		"pos": p, "fwd": f, "right": rt, "up": ups[best_i],
		"half_w": hw, "surface": surf, "curv": curvs[best_i],
		"on_road": on_road, "in_pit": in_pit, "in_pit_bay": in_pit_bay,
		"in_shortcut": in_sc, "in_bypass": in_bypass,
	}


func _wall_hits_branch(p: Vector3, self_idx := -1) -> bool:
	# Automatically open any main-road containment wall segment crossed by shortcut, pit lane, bridge bypass, OR another non-adjacent road leg!
	if _poly_dist(p, sc_pts) < 6.8 or _poly_dist(p, pit_pts) < 6.2 or _poly_dist(p, bypass_pts) < 6.8:
		return true
	if self_idx >= 0:
		var n := pts.size()
		for k in range(0, n, 2):
			var cd := mini(absi(k - self_idx), n - absi(k - self_idx))
			if cd > 4:
				var dx := p.x - pts[k].x
				var dz := p.z - pts[k].z
				var clr := half_ws[k] + 2.2
				if dx * dx + dz * dz < clr * clr:
					return true
	return false


func _poly_dist(pos: Vector3, line: PackedVector3Array) -> float:
	var best := 1e9
	for q in line:
		var d := Vector2(pos.x - q.x, pos.z - q.z).length()
		if d < best:
			best = d
	return best


func _poly_frac(pos: Vector3, line: PackedVector3Array) -> float:
	var best_i := 0
	var best := 1e9
	for i in line.size():
		var d := Vector2(pos.x - line[i].x, pos.z - line[i].z).length()
		if d < best:
			best = d
			best_i = i
	return float(best_i) / maxf(1.0, float(line.size() - 1))


func _build_minimap_data() -> void:
	var lo := Vector2(1e9, 1e9)
	var hi := Vector2(-1e9, -1e9)
	for p in pts:
		lo.x = minf(lo.x, p.x); lo.y = minf(lo.y, p.z)
		hi.x = maxf(hi.x, p.x); hi.y = maxf(hi.y, p.z)
	for p in pit_pts:
		lo.x = minf(lo.x, p.x); lo.y = minf(lo.y, p.z)
		hi.x = maxf(hi.x, p.x); hi.y = maxf(hi.y, p.z)
	lo -= Vector2(14.0, 14.0)
	hi += Vector2(14.0, 14.0)
	minimap_bounds = Rect2(lo, (hi - lo).max(Vector2(20, 20)))
	minimap_pts.clear()
	for i in range(0, pts.size(), 4):
		minimap_pts.append(world_to_minimap(pts[i]))
	minimap_pit.clear()
	for i in range(0, pit_pts.size(), 3):
		minimap_pit.append(world_to_minimap(pit_pts[i]))
	minimap_sc.clear()
	for i in range(0, sc_pts.size(), 3):
		minimap_sc.append(world_to_minimap(sc_pts[i]))


func world_to_minimap(p: Vector3) -> Vector2:
	var sz := maxf(minimap_bounds.size.x, minimap_bounds.size.y)
	var off := (Vector2(sz, sz) - minimap_bounds.size) * 0.5
	return (Vector2(p.x, p.z) - minimap_bounds.position + off) / sz


func _make_mat(surf_id: String, r: RandomNumberGenerator, scale_m: float, tint: Color, use_vcol: bool) -> StandardMaterial3D:
	var m: StandardMaterial3D = Lib.surface(surf_id, r, scale_m).duplicate()
	m.albedo_color = tint
	m.uv1_triplanar = false
	m.uv1_world_triplanar = false
	if scale_m > 0.0:
		m.uv1_scale = Vector3.ONE / scale_m
	m.vertex_color_use_as_albedo = use_vcol
	return m


func _add_array_mesh(parent: Node3D, v: PackedVector3Array, n: PackedVector3Array, u: PackedVector2Array, c: PackedColorArray, idx: PackedInt32Array, mat: Material) -> MeshInstance3D:
	var a := []
	a.resize(Mesh.ARRAY_MAX)
	a[Mesh.ARRAY_VERTEX] = v
	a[Mesh.ARRAY_NORMAL] = n
	if u.size() == v.size():
		a[Mesh.ARRAY_TEX_UV] = u
	if c.size() == v.size():
		a[Mesh.ARRAY_COLOR] = c
	a[Mesh.ARRAY_INDEX] = idx
	var am := ArrayMesh.new()
	am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
	am.surface_set_material(0, mat)
	var mi := MeshInstance3D.new()
	mi.mesh = am
	parent.add_child(mi)
	return mi


func _add_concave_body(node_name: String, faces: PackedVector3Array, layer: int, backface := false) -> void:
	if faces.is_empty():
		return
	var sb := StaticBody3D.new()
	sb.name = node_name
	sb.collision_layer = layer
	var cs := CollisionShape3D.new()
	var sh := ConcavePolygonShape3D.new()
	sh.backface_collision = backface
	sh.set_faces(faces)
	cs.shape = sh
	sb.add_child(cs)
	add_child(sb)
	_static_bodies.append(sb)
