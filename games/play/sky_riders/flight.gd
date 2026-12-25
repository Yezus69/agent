extends CharacterBody3D

const Marks := preload("res://kit/marks.gd")
const Shots := preload("res://kit/shots.gd")

signal touched_down(craft, pad_name: String)
signal crashed(craft, why: String)
signal cargo_changed(craft, cargo: String)

const SPECS := {
	"glider": {
		"title": "Bamboo Hang Glider", "mass": 0.55, "cruise": 19.0, "max_spd": 31.0, "min_spd": 7.5,
		"stall": 6.2, "turn": 2.55, "bank": 0.72, "lift": 1.05, "climb_boost": 11.5, "sink": 0.65,
		"drag": 0.14, "thermal": 1.65, "wind": 0.55, "armed": false, "rope": 0.0, "cam_dist": 7.8, "cam_h": 1.5,
		"radius": 1.15, "tall": 1.4, "hover": false,
	},
	"bird": {
		"title": "Great Sunhawk", "mass": 0.85, "cruise": 22.0, "max_spd": 33.0, "min_spd": 6.0,
		"stall": 5.0, "turn": 2.45, "bank": 0.68, "lift": 1.12, "climb_boost": 15.0, "sink": 0.35,
		"drag": 0.22, "thermal": 1.35, "wind": 0.45, "armed": false, "rope": 0.0, "cam_dist": 8.6, "cam_h": 1.9,
		"radius": 1.25, "tall": 1.7, "hover": true,
	},
	"plane": {
		"title": "Patched-Up Biplane", "mass": 1.60, "cruise": 27.0, "max_spd": 38.0, "min_spd": 11.0,
		"stall": 9.8, "turn": 1.55, "bank": 0.78, "lift": 0.96, "climb_boost": 14.5, "sink": 0.5,
		"drag": 0.18, "thermal": 0.45, "wind": 0.35, "armed": true, "shot": "bolt", "rope": 0.0, "cam_dist": 10.6, "cam_h": 2.4,
		"radius": 1.5, "tall": 2.1, "hover": false,
	},
	"balloon": {
		"title": "Rope Hot-Air Balloon", "mass": 2.40, "cruise": 15.5, "max_spd": 20.0, "min_spd": 0.0,
		"stall": 0.0, "turn": 1.35, "bank": 0.18, "lift": 1.0, "climb_boost": 12.0, "sink": 0.0,
		"drag": 0.85, "thermal": 1.1, "wind": 0.65, "armed": false, "rope": 5.6, "cam_dist": 14.5, "cam_h": 5.5,
		"radius": 1.6, "tall": 6.8, "hover": true,
	},
	"jetpack": {
		"title": "Brass Twin Jet Pack", "mass": 0.75, "cruise": 22.0, "max_spd": 31.0, "min_spd": 0.0,
		"stall": 0.0, "turn": 3.1, "bank": 0.45, "lift": 1.0, "climb_boost": 16.5, "sink": 0.35,
		"drag": 0.45, "thermal": 0.7, "wind": 0.45, "armed": true, "shot": "bolt", "rope": 0.0, "cam_dist": 6.6, "cam_h": 1.6,
		"radius": 0.65, "tall": 1.75, "hover": true,
	},
	"dragon": {
		"title": "Cloudscale Dragon", "mass": 1.85, "cruise": 26.0, "max_spd": 37.0, "min_spd": 9.0,
		"stall": 8.0, "turn": 1.72, "bank": 0.7, "lift": 1.08, "climb_boost": 16.0, "sink": 0.3,
		"drag": 0.2, "thermal": 1.25, "wind": 0.3, "armed": true, "shot": "fireball", "rope": 0.0, "cam_dist": 11.4, "cam_h": 2.5,
		"radius": 1.55, "tall": 2.3, "hover": false,
	},
}

var kind := "glider"
var spec := {}
var piloted := false
var repaired := true
var locked_hint := ""
var model_id := ""
var airspeed := 0.0
var yaw := 0.0
var pitch := 0.0
var roll := 0.0
var aim_yaw := 0.0
var aim_pitch := 0.0
var energy := 1.0
var stalling := false
var fire_cd := 0.0
var bump_cd := 0.0
var safe_timer := 0.0
var flight_time := 0.0
var burner_heat := 0.0
var flap_timer := 0.0
var cargo := ""  # "", "bell", "water_empty", "water_full"
var side := "me"

# Swinging rope simulation (balloon)
var rope_tip := Vector3.ZERO
var rope_vel := Vector3.ZERO
var rope_links := []
var hook_node: Node3D
var cargo_visual: Node3D

var visual_root: Node3D
var model_node: Node3D
var rider_node: Node3D
var prop_node: Node3D
var burner_node: Node3D
var jet_flames := []
var marker_ring: Node3D
var _seen := DisplayServer.get_name() != "headless"
var _world_ref: Node
var _target_getter: Callable
var _kill_y := -35.0
var _park_pos := Vector3.ZERO
var _park_yaw := 0.0
var _last_anim_spd := 1.0


func is_sky_craft() -> bool:
	return true


func cam_distance() -> float:
	return spec.get("cam_dist", 9.0)


func cam_height() -> float:
	return spec.get("cam_h", 2.0)


func set_aim_view(y_ang: float, p_ang: float) -> void:
	aim_yaw = y_ang
	aim_pitch = p_ang


func setup(craft_kind: String, pos: Vector3, heading_yaw: float, chosen_model: String, world_ref: Node, rider_model: String, kill_y: float) -> void:
	kind = craft_kind
	spec = SPECS[kind].duplicate(true)
	model_id = chosen_model
	_world_ref = world_ref
	_kill_y = kill_y
	position = pos
	_park_pos = pos
	yaw = heading_yaw
	_park_yaw = heading_yaw
	aim_yaw = heading_yaw
	rotation = Vector3(0, yaw, 0)
	collision_layer = 2
	collision_mask = 1 | 8
	add_to_group("craft")
	add_to_group("fighter")
	set_meta("side", "me")
	var col := CollisionShape3D.new()
	var sh := SphereShape3D.new()
	sh.radius = spec.radius
	col.shape = sh
	col.position = Vector3(0, spec.radius, 0)
	add_child(col)
	visual_root = Node3D.new()
	add_child(visual_root)
	_build_visual(rider_model)
	if spec.rope > 0.0:
		_build_rope()
	set_physics_process(false)
	Yard.thing(self, spec.title, {"use": true, "good": true, "size": Vector3(spec.radius * 2.2, spec.tall, spec.radius * 2.2)})


func _set_anim_active(n: Node, on: bool) -> void:
	if not _seen or not is_instance_valid(n):
		return
	var p := n.find_children("*", "AnimationPlayer", true, false)
	for ap in p:
		ap.active = on


func _build_visual(rider_model: String) -> void:
	if not _seen:
		return
	match kind:
		"glider":
			model_node = _make_glider_mesh()
			visual_root.add_child(model_node)
		"jetpack":
			model_node = _make_jetpack_mesh()
			visual_root.add_child(model_node)
		"bird":
			model_node = Lib.make(model_id if model_id else "eagle/white_eagle_animation_fast_fly_30203bf3", 1.9)
			model_node.scale = Vector3.ONE * 1.9
			model_node.position = Vector3(0, 0.9, 0)
			visual_root.add_child(model_node)
			Lib.play(model_node, "fly", 0.1, 1.0)
			_add_saddle(Vector3(0, 1.55, 0.05))
		"dragon":
			model_node = Lib.make(model_id if model_id else "dragon/dragon_flying_cycle_ae083170", 2.7)
			model_node.position = Vector3(0, 0.5, 0)
			visual_root.add_child(model_node)
			Lib.play(model_node, "fly", 0.1, 1.0)
			_add_saddle(Vector3(0, 2.0, 0.1))
		"plane":
			model_node = Lib.make(model_id if model_id else "airplane/flying_circus_plane_game_art_sop_2c95c97e", 2.2)
			model_node.position = Vector3(0, 0.15, 0)
			visual_root.add_child(model_node)
			_add_plane_parts()
		"balloon":
			model_node = Lib.make(model_id if model_id else "hot_air_balloon/hot_air_balloon_a0fe31af", 9.4)
			model_node.position = Vector3(0, 0.0, 0)
			visual_root.add_child(model_node)
			_add_balloon_parts()
	# Rider shown while piloted
	rider_node = Lib.make(rider_model, 1.65)
	if kind == "glider":
		rider_node.position = Vector3(0, 0.4, 0.3)
		rider_node.rotation.x = -0.95
	elif kind == "jetpack":
		rider_node.position = Vector3(0, 0.0, 0.0)
	elif kind == "bird":
		rider_node.position = Vector3(0, 1.55, 0.15)
		rider_node.scale = Vector3.ONE * 0.85
	elif kind == "dragon":
		rider_node.position = Vector3(0, 2.05, 0.25)
		rider_node.scale = Vector3.ONE * 0.85
	elif kind == "plane":
		rider_node.position = Vector3(0, 0.85, 0.2)
		rider_node.scale = Vector3.ONE * 0.78
	elif kind == "balloon":
		rider_node.position = Vector3(0, 0.28, 0.0)
		rider_node.scale = Vector3.ONE * 0.85
	visual_root.add_child(rider_node)
	rider_node.visible = false
	_set_anim_active(rider_node, false)
	if model_node:
		_set_anim_active(model_node, false)
	# Landing/mount highlight ring when parked
	marker_ring = _make_ring(Color(1.0, 0.84, 0.28), spec.radius * 1.45)
	marker_ring.position.y = 0.08
	add_child(marker_ring)


func _make_glider_mesh() -> Node3D:
	var n := Node3D.new()
	var canvas := StandardMaterial3D.new()
	canvas.albedo_color = Color(0.95, 0.44, 0.18)
	canvas.roughness = 0.85
	canvas.cull_mode = BaseMaterial3D.CULL_DISABLED
	var cream := StandardMaterial3D.new()
	cream.albedo_color = Color(0.96, 0.9, 0.74)
	cream.roughness = 0.88
	cream.cull_mode = BaseMaterial3D.CULL_DISABLED
	var bamboo := StandardMaterial3D.new()
	bamboo.albedo_color = Color(0.62, 0.44, 0.22)
	bamboo.roughness = 0.75
	# Swept delta wing built from panels
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var nose := Vector3(0, 1.75, -1.75)
	var mid_c := Vector3(0, 1.88, 0.35)
	var tail := Vector3(0, 1.65, 1.35)
	var l_tip := Vector3(-3.3, 1.55, 0.85)
	var r_tip := Vector3(3.3, 1.55, 0.85)
	var l_mid := Vector3(-1.6, 1.78, -0.35)
	var r_mid := Vector3(1.6, 1.78, -0.35)
	for tri in [[nose, l_mid, mid_c], [nose, mid_c, r_mid], [l_mid, l_tip, mid_c], [r_mid, mid_c, r_tip], [mid_c, l_tip, tail], [mid_c, tail, r_tip]]:
		var norm: Vector3 = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalized()
		for v in tri:
			st.set_normal(norm)
			st.add_vertex(v)
	var wing := MeshInstance3D.new()
	wing.mesh = st.commit()
	wing.material_override = canvas
	n.add_child(wing)
	# Cream chevron wing stripes & bamboo ribs
	for x in [-1.8, -0.9, 0.0, 0.9, 1.8]:
		var rib := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(0.06, 0.06, 2.2 - absf(x) * 0.45)
		rib.mesh = bm
		rib.position = Vector3(x, 1.76 - absf(x) * 0.06, -0.1 + absf(x) * 0.25)
		rib.material_override = bamboo
		n.add_child(rib)
	for s in [-1.0, 1.0]:
		var trim := MeshInstance3D.new()
		var tb := BoxMesh.new()
		tb.size = Vector3(1.55, 0.04, 0.28)
		trim.mesh = tb
		trim.position = Vector3(s * 1.45, 1.78, 0.15)
		trim.rotation.y = -s * 0.38
		trim.material_override = cream
		n.add_child(trim)
		var ribbon := MeshInstance3D.new()
		var rb := BoxMesh.new()
		rb.size = Vector3(0.08, 0.03, 1.1)
		ribbon.mesh = rb
		ribbon.position = Vector3(s * 3.15, 1.54, 1.38)
		ribbon.material_override = cream
		n.add_child(ribbon)
	# Crossbar & A-frame control bar
	var bar := MeshInstance3D.new()
	var cm := CylinderMesh.new()
	cm.top_radius = 0.035
	cm.bottom_radius = 0.035
	cm.height = 5.4
	bar.mesh = cm
	bar.position = Vector3(0, 1.66, 0.25)
	bar.rotation.z = PI / 2
	bar.material_override = bamboo
	n.add_child(bar)
	for s in [-1.0, 1.0]:
		var strut := MeshInstance3D.new()
		var sm := CylinderMesh.new()
		sm.top_radius = 0.028
		sm.bottom_radius = 0.028
		sm.height = 1.15
		strut.mesh = sm
		strut.position = Vector3(s * 0.42, 1.22, -0.35)
		strut.rotation.z = s * 0.34
		strut.material_override = bamboo
		n.add_child(strut)
	var grip := MeshInstance3D.new()
	var gm := CylinderMesh.new()
	gm.top_radius = 0.03
	gm.bottom_radius = 0.03
	gm.height = 1.25
	grip.mesh = gm
	grip.position = Vector3(0, 0.72, -0.35)
	grip.rotation.z = PI / 2
	grip.material_override = cream
	n.add_child(grip)
	return n


func _make_jetpack_mesh() -> Node3D:
	var n := Node3D.new()
	var brass := StandardMaterial3D.new()
	brass.albedo_color = Color(0.84, 0.62, 0.24)
	brass.metallic = 0.75
	brass.roughness = 0.32
	var copper := StandardMaterial3D.new()
	copper.albedo_color = Color(0.76, 0.36, 0.18)
	copper.metallic = 0.65
	copper.roughness = 0.38
	var flame_m := StandardMaterial3D.new()
	flame_m.albedo_color = Color(0.42, 0.88, 1.0)
	flame_m.emission_enabled = true
	flame_m.emission = Color(0.35, 0.82, 1.0)
	flame_m.emission_energy_multiplier = 3.2
	jet_flames.clear()
	for s in [-1.0, 1.0]:
		var tank := MeshInstance3D.new()
		var cyl := CylinderMesh.new()
		cyl.top_radius = 0.14
		cyl.bottom_radius = 0.15
		cyl.height = 0.72
		tank.mesh = cyl
		tank.position = Vector3(s * 0.2, 1.12, 0.28)
		tank.material_override = copper
		n.add_child(tank)
		var noz := MeshInstance3D.new()
		var nc := CylinderMesh.new()
		nc.top_radius = 0.09
		nc.bottom_radius = 0.13
		nc.height = 0.22
		noz.mesh = nc
		noz.position = Vector3(s * 0.2, 0.68, 0.32)
		noz.rotation.x = 0.25
		noz.material_override = brass
		n.add_child(noz)
		var fl := MeshInstance3D.new()
		var fc := CylinderMesh.new()
		fc.top_radius = 0.11
		fc.bottom_radius = 0.01
		fc.height = 0.75
		fl.mesh = fc
		fl.position = Vector3(s * 0.2, 0.22, 0.42)
		fl.rotation.x = 0.25
		fl.material_override = flame_m
		fl.visible = false
		n.add_child(fl)
		jet_flames.append(fl)
	var plate := MeshInstance3D.new()
	var pb := BoxMesh.new()
	pb.size = Vector3(0.46, 0.42, 0.16)
	plate.mesh = pb
	plate.position = Vector3(0, 1.16, 0.2)
	plate.material_override = brass
	n.add_child(plate)
	return n


func _add_saddle(at: Vector3) -> void:
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(0.46, 0.24, 0.12)
	m.roughness = 0.8
	var s := MeshInstance3D.new()
	var b := BoxMesh.new()
	b.size = Vector3(0.55, 0.18, 0.75)
	s.mesh = b
	s.position = at
	s.material_override = m
	visual_root.add_child(s)


func _add_plane_parts() -> void:
	var brass := StandardMaterial3D.new()
	brass.albedo_color = Color(0.86, 0.68, 0.26)
	brass.metallic = 0.7
	brass.roughness = 0.3
	prop_node = Node3D.new()
	prop_node.position = Vector3(0, 1.15, -2.55)
	var wood := StandardMaterial3D.new()
	wood.albedo_color = Color(0.42, 0.24, 0.12)
	var blade := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(1.9, 0.14, 0.05)
	blade.mesh = bm
	blade.material_override = wood
	prop_node.add_child(blade)
	var blade2 := MeshInstance3D.new()
	var bm2 := BoxMesh.new()
	bm2.size = Vector3(0.14, 1.9, 0.05)
	blade2.mesh = bm2
	blade2.material_override = wood
	prop_node.add_child(blade2)
	visual_root.add_child(prop_node)
	for s in [-1.0, 1.0]:
		var gun := MeshInstance3D.new()
		var gc := CylinderMesh.new()
		gc.top_radius = 0.06
		gc.bottom_radius = 0.07
		gc.height = 1.25
		gun.mesh = gc
		gun.rotation.x = PI / 2
		gun.position = Vector3(s * 0.72, 1.35, -1.8)
		gun.material_override = brass
		visual_root.add_child(gun)


func _add_balloon_parts() -> void:
	var flame_m := StandardMaterial3D.new()
	flame_m.albedo_color = Color(1.0, 0.68, 0.18)
	flame_m.emission_enabled = true
	flame_m.emission = Color(1.0, 0.54, 0.12)
	flame_m.emission_energy_multiplier = 4.0
	burner_node = MeshInstance3D.new()
	var sp := SphereMesh.new()
	sp.radius = 0.42
	sp.height = 1.05
	burner_node.mesh = sp
	burner_node.position = Vector3(0, 2.35, 0)
	burner_node.material_override = flame_m
	burner_node.scale = Vector3.ONE * 0.5
	visual_root.add_child(burner_node)


func _build_rope() -> void:
	rope_tip = global_position + Vector3(0, -spec.rope, 0)
	if not _seen:
		return
	var rope_m := StandardMaterial3D.new()
	rope_m.albedo_color = Color(0.68, 0.54, 0.32)
	rope_m.roughness = 0.92
	var iron_m := StandardMaterial3D.new()
	iron_m.albedo_color = Color(0.28, 0.3, 0.34)
	iron_m.metallic = 0.8
	iron_m.roughness = 0.35
	rope_links.clear()
	for i in 5:
		var seg := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.045
		cm.bottom_radius = 0.045
		cm.height = spec.rope / 5.0 + 0.08
		seg.mesh = cm
		seg.material_override = rope_m
		add_child(seg)
		rope_links.append(seg)
	hook_node = Node3D.new()
	var hk := MeshInstance3D.new()
	var tm := TorusMesh.new()
	tm.inner_radius = 0.14
	tm.outer_radius = 0.24
	hk.mesh = tm
	hk.rotation.x = PI / 2
	hk.material_override = iron_m
	hook_node.add_child(hk)
	add_child(hook_node)


func _make_ring(col: Color, rad: float) -> Node3D:
	var n := MeshInstance3D.new()
	var tm := TorusMesh.new()
	tm.inner_radius = maxf(0.2, rad - 0.12)
	tm.outer_radius = rad
	n.mesh = tm
	var m := StandardMaterial3D.new()
	m.albedo_color = col
	m.emission_enabled = true
	m.emission = col
	m.emission_energy_multiplier = 1.6
	n.material_override = m
	n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	return n


func set_cargo(new_cargo: String) -> void:
	if cargo == new_cargo:
		return
	cargo = new_cargo
	cargo_changed.emit(self, cargo)
	if not _seen or not is_instance_valid(hook_node):
		return
	if is_instance_valid(cargo_visual):
		cargo_visual.queue_free()
		cargo_visual = null
	if cargo == "bell":
		cargo_visual = Lib.make("bell/bell_528a4d85", 1.75)
		cargo_visual.position = Vector3(0, -1.55, 0)
		hook_node.add_child(cargo_visual)
	elif cargo == "water_empty" or cargo == "water_full":
		cargo_visual = Lib.make("bucket/handpainted_wooden_bucket_480cc34e", 1.35)
		cargo_visual.position = Vector3(0, -1.2, 0)
		if cargo == "water_full":
			var cap := MeshInstance3D.new()
			var cm := CylinderMesh.new()
			cm.top_radius = 0.56
			cm.bottom_radius = 0.52
			cm.height = 0.18
			cap.mesh = cm
			cap.position = Vector3(0, 1.15, 0)
			var wm := StandardMaterial3D.new()
			wm.albedo_color = Color(0.2, 0.72, 1.0)
			wm.emission_enabled = true
			wm.emission = Color(0.18, 0.65, 1.0)
			wm.emission_energy_multiplier = 1.4
			cap.material_override = wm
			cargo_visual.add_child(cap)
		hook_node.add_child(cargo_visual)


func get_rope_tip_world() -> Vector3:
	if spec.rope <= 0.0:
		return global_position + Vector3(0, -1.0, 0)
	return rope_tip


func mount(launch_boost := true) -> void:
	piloted = true
	flight_time = 0.0
	safe_timer = 1.2
	energy = 1.0
	stalling = false
	if rider_node:
		rider_node.visible = true
		_set_anim_active(rider_node, true)
	if model_node:
		_set_anim_active(model_node, true)
		if kind in ["bird", "dragon"]:
			Lib.play(model_node, "fly", 0.1, 1.0)
	if marker_ring:
		marker_ring.visible = false
	if launch_boost:
		global_position.y += 1.8 if kind != "balloon" else 1.2
		var fwd := Vector3(-sin(yaw), 0.18, -cos(yaw)).normalized()
		airspeed = maxf(spec.cruise * 0.72, spec.stall + 4.0) if spec.stall > 0.0 else spec.cruise * 0.5
		velocity = fwd * airspeed + Vector3(0, 4.5 if kind != "balloon" else 3.2, 0)
	if spec.rope > 0.0:
		rope_tip = global_position + Vector3(0, -spec.rope, 0)
		rope_vel = Vector3.ZERO
	set_physics_process(true)
	Yard.me = self
	Yard.tall = spec.tall
	Yard.did("ride")
	if kind == "glider":
		Yard.did("glide")


func dismount(park_at: Vector3, park_yaw := INF) -> void:
	piloted = false
	velocity = Vector3.ZERO
	airspeed = 0.0
	pitch = 0.0
	roll = 0.0
	stalling = false
	global_position = park_at
	if park_yaw != INF:
		yaw = park_yaw
	rotation = Vector3(0, yaw, 0)
	if visual_root:
		visual_root.rotation = Vector3.ZERO
	if rider_node:
		rider_node.visible = false
		_set_anim_active(rider_node, false)
	if model_node:
		_set_anim_active(model_node, false)
	if marker_ring:
		marker_ring.visible = true
	if spec.rope > 0.0:
		rope_tip = global_position + Vector3(0, -spec.rope, 0)
		rope_vel = Vector3.ZERO
		_step_rope(0.016)
	set_physics_process(false)


func park_reset() -> void:
	dismount(_park_pos, _park_yaw)


func take_hit(share: float, from = null, why := "hit in midair", push := 4.0) -> bool:
	if not piloted or safe_timer > 0.0:
		return false
	safe_timer = 0.65
	Yard.hurt(share, why)
	if from is Node3D and is_instance_valid(from):
		var away: Vector3 = global_position - from.global_position
		if away.length_squared() > 0.01:
			velocity += away.normalized() * push
	Marks.burst(get_parent(), global_position + Vector3(0, 1.0, 0), "sparks", 1.2)
	if Yard.health <= 0.0:
		crashed.emit(self, why)
	return true


func _physics_process(d: float) -> void:
	fire_cd = maxf(0.0, fire_cd - d)
	bump_cd = maxf(0.0, bump_cd - d)
	safe_timer = maxf(0.0, safe_timer - d)
	flap_timer = maxf(0.0, flap_timer - d)
	if not piloted:
		if _seen and prop_node and repaired:
			prop_node.rotation.z += d * 4.0
		if spec.rope > 0.0:
			_step_rope(d)
		return

	flight_time += d
	var stick := Input.get_vector("left", "right", "forward", "back")
	var boost_on := Input.is_action_pressed("a")
	var boost_tap := Input.is_action_just_pressed("a")
	var brake_on := Input.is_action_pressed("zl")
	var shoot_on := Input.is_action_pressed("zr") or Input.is_action_pressed("b")

	# External wind & thermals from world
	var wind_v := Vector3.ZERO
	var therm := 0.0
	if is_instance_valid(_world_ref):
		if _world_ref.has_method("wind_at"):
			wind_v = _world_ref.wind_at(global_position)
		if _world_ref.has_method("thermal_at"):
			therm = _world_ref.thermal_at(global_position)
			if therm > 2.5:
				Yard.did("wind")

	# Camera-relative desired horizontal direction
	var cam := get_viewport().get_camera_3d()
	var cam_fwd := Vector3(-sin(aim_yaw), 0, -cos(aim_yaw))
	var cam_right := Vector3(cos(aim_yaw), 0, -sin(aim_yaw))
	var cam_pitch := aim_pitch
	if cam:
		var cf := -cam.global_basis.z
		var ch := Vector2(cf.x, cf.z)
		if ch.length_squared() > 1e-4:
			cam_fwd = Vector3(cf.x, 0, cf.z).normalized()
			cam_right = Vector3(-cam_fwd.z, 0, cam_fwd.x)
		cam_pitch = asin(clampf(cf.y, -0.88, 0.88))

	var wish_h := cam_right * stick.x - cam_fwd * stick.y
	var push_mag := minf(wish_h.length(), 1.0)

	if kind == "balloon":
		_step_balloon(d, wish_h, push_mag, cam_pitch, boost_on, brake_on, wind_v, therm)
	elif kind == "jetpack":
		_step_jetpack(d, wish_h, push_mag, cam_pitch, boost_on, brake_on, wind_v, therm)
	else:
		_step_winged(d, wish_h, push_mag, cam_pitch, boost_on, boost_tap, brake_on, wind_v, therm)

	# Weapons (Biplane & Dragon)
	if spec.armed and shoot_on and fire_cd <= 0.0:
		_fire_weapon()

	# Move & check collision
	var pre_v := velocity
	move_and_slide()
	if get_slide_collision_count() > 0:
		var col := get_slide_collision(0)
		var n := col.get_normal()
		if n.y > 0.55:
			# Soft slide / possible landing
			if pre_v.y < -16.0 and bump_cd <= 0.0 and safe_timer <= 0.0:
				bump_cd = 0.8
				take_hit(0.14, null, "hard crash landing", 0.0)
				Yard.did("hard landing")
			velocity.y = maxf(velocity.y, 0.5)
		else:
			# Deflect off canyon wall / rock smoothly instead of sticking
			var hit_spd := absf(pre_v.dot(n))
			velocity = pre_v.slide(n) + n * maxf(5.0, hit_spd * 0.45)
			if hit_spd > 15.0 and bump_cd <= 0.0 and safe_timer <= 0.0:
				bump_cd = 0.9
				take_hit(0.15, null, "clipped a cliff wall", 0.0)
			if Vector2(velocity.x, velocity.z).length_squared() > 1.0:
				yaw = lerp_angle(yaw, atan2(-velocity.x, -velocity.z), 0.35)

	# World altitude ceiling & kill floor
	if global_position.y > 148.0:
		global_position.y = 148.0
		velocity.y = minf(velocity.y, 0.0)
	if global_position.y < _kill_y:
		crashed.emit(self, "fell into the cloud abyss")
		return

	rotation = Vector3(0, yaw, 0)
	if visual_root:
		visual_root.rotation = Vector3(pitch, 0.0, roll)
	if _seen:
		_animate_parts(d, boost_on)
	if spec.rope > 0.0:
		_step_rope(d)


func _step_winged(d: float, wish_h: Vector3, push_mag: float, cam_pitch: float, boost_on: bool, boost_tap: bool, brake_on: bool, wind_v: Vector3, therm: float) -> void:
	var yaw_rate := 0.0
	if push_mag > 0.08:
		var target_yaw := atan2(-wish_h.x, -wish_h.z)
		var diff := wrapf(target_yaw - yaw, -PI, PI)
		var max_turn: float = spec.turn * (1.2 if brake_on else 1.0)
		yaw_rate = clampf(diff * 2.6, -max_turn, max_turn)
		yaw = wrapf(yaw + yaw_rate * d, -PI, PI)

	# Target pitch follows camera look pitch + climb boost / brake flare
	var want_pitch := clampf(cam_pitch * 0.95 + 0.06, -0.78, 0.72)
	if boost_on:
		want_pitch = clampf(want_pitch + 0.22, -0.5, 0.78)
	elif brake_on:
		want_pitch = clampf(want_pitch - 0.18, -0.65, 0.2)

	# Dive accelerates, climb bleeds airspeed (real energy trade!)
	var target_spd: float = spec.cruise
	if boost_on:
		target_spd = spec.max_spd if energy > 0.08 else spec.cruise * 1.08
		energy = maxf(0.0, energy - 0.24 * d)
		if boost_tap or flap_timer <= 0.0:
			flap_timer = 0.42
	elif brake_on:
		target_spd = spec.min_spd * 0.85
		energy = minf(1.0, energy + 0.35 * d)
	else:
		energy = minf(1.0, energy + 0.28 * d)

	var grav_accel := -sin(pitch) * 18.0
	if sin(pitch) < -0.35 and airspeed > spec.cruise * 1.05:
		Yard.did("dive")
	var thrust_accel: float = (target_spd - airspeed) * (2.3 / spec.mass)
	airspeed = clampf(airspeed + (thrust_accel + grav_accel - spec.drag * maxf(0.0, airspeed - spec.cruise)) * d, spec.min_spd * 0.55, spec.max_spd * 1.18)

	# Real stall check!
	stalling = spec.stall > 0.0 and airspeed < spec.stall and not spec.hover
	if stalling:
		want_pitch = minf(want_pitch, -0.36)
		airspeed = move_toward(airspeed, spec.stall + 3.0, 9.0 * d)
		pitch = lerpf(pitch, want_pitch, 1.0 - exp(-3.5 * d))
	else:
		pitch = lerpf(pitch, want_pitch, 1.0 - exp(-5.0 * d))

	var target_roll := clampf(yaw_rate / maxf(spec.turn, 0.5) * spec.bank, -spec.bank, spec.bank)
	roll = lerpf(roll, target_roll, 1.0 - exp(-6.0 * d))

	var fwd := Vector3(-sin(yaw) * cos(pitch), sin(pitch), -cos(yaw) * cos(pitch)).normalized()
	var lift_ratio := clampf((airspeed / maxf(spec.cruise * 0.72, 1.0)) * spec.lift, 0.45, 1.35)
	var vertical_lift := 0.0
	if stalling:
		vertical_lift = -7.5
	else:
		vertical_lift = therm * spec.thermal - spec.sink * (1.1 - 0.4 * lift_ratio)
		if boost_on:
			vertical_lift += spec.climb_boost * (0.45 if energy <= 0.08 else 0.78)
		if brake_on and spec.hover:
			airspeed = move_toward(airspeed, 5.5, 14.0 * d)
	var desired_vel: Vector3 = fwd * airspeed + Vector3(0, vertical_lift, 0) + wind_v * spec.wind
	var inertia := clampf(4.8 / spec.mass, 1.8, 7.5)
	velocity = velocity.lerp(desired_vel, 1.0 - exp(-inertia * d))


func _step_balloon(d: float, wish_h: Vector3, push_mag: float, cam_pitch: float, boost_on: bool, brake_on: bool, wind_v: Vector3, therm: float) -> void:
	stalling = false
	var heavy_mult := 0.88 if cargo in ["bell", "water_full"] else 1.0
	if push_mag > 0.08:
		var target_yaw := atan2(-wish_h.x, -wish_h.z)
		var diff := wrapf(target_yaw - yaw, -PI, PI)
		yaw = wrapf(yaw + clampf(diff * 2.4, -spec.turn, spec.turn) * d, -PI, PI)
	# Vertical buoyancy driven by camera pitch, burner (A), and top vent (ZL)
	var want_vy := clampf(cam_pitch * 18.0, -13.5, 11.5) * (0.95 if push_mag > 0.1 else 0.7)
	var venting := brake_on or cam_pitch < -0.22
	if brake_on:
		want_vy = minf(want_vy, -12.0)
		burner_heat = move_toward(burner_heat, 0.0, 3.0 * d)
		energy = minf(1.0, energy + 0.4 * d)
	elif boost_on and cam_pitch > -0.35:
		want_vy = maxf(want_vy, 11.5 * heavy_mult)
		burner_heat = move_toward(burner_heat, 1.0, 2.8 * d)
		energy = maxf(0.15, energy - 0.16 * d)
	else:
		burner_heat = move_toward(burner_heat, 0.35, 1.4 * d)
		energy = minf(1.0, energy + 0.25 * d)
	var h_target: Vector3 = wish_h.normalized() * (spec.cruise * heavy_mult * push_mag) if push_mag > 0.06 else Vector3.ZERO
	h_target += Vector3(wind_v.x, 0, wind_v.z) * spec.wind * 0.4
	var therm_lift := therm * (0.1 if venting else 0.6)
	var desired_vel := Vector3(h_target.x, want_vy + therm_lift, h_target.z)
	velocity = velocity.lerp(desired_vel, 1.0 - exp(-2.8 * d))
	airspeed = velocity.length()
	pitch = lerpf(pitch, clampf(-velocity.z * 0.008, -0.14, 0.14), 1.0 - exp(-3.0 * d))
	roll = lerpf(roll, clampf(-wish_h.cross(Vector3(-sin(yaw), 0, -cos(yaw))).y * 0.15, -0.16, 0.16), 1.0 - exp(-3.0 * d))


func _step_jetpack(d: float, wish_h: Vector3, push_mag: float, cam_pitch: float, boost_on: bool, brake_on: bool, wind_v: Vector3, therm: float) -> void:
	stalling = false
	if push_mag > 0.08:
		var target_yaw := atan2(-wish_h.x, -wish_h.z)
		var diff := wrapf(target_yaw - yaw, -PI, PI)
		yaw = wrapf(yaw + clampf(diff * 4.0, -spec.turn, spec.turn) * d, -PI, PI)
	var spd_goal: float = spec.max_spd if boost_on else (spec.cruise if push_mag > 0.1 else 0.0)
	if brake_on:
		spd_goal *= 0.35
	var h_vel := wish_h.normalized() * spd_goal * push_mag if push_mag > 0.06 else Vector3.ZERO
	var want_vy := clampf(cam_pitch * 15.0, -9.5, 11.0) * maxf(0.4, push_mag)
	if boost_on:
		want_vy = maxf(want_vy, 11.5)
		energy = maxf(0.12, energy - 0.22 * d)
	elif brake_on:
		want_vy = -8.5
		energy = minf(1.0, energy + 0.45 * d)
	else:
		energy = minf(1.0, energy + 0.32 * d)
	var desired: Vector3 = Vector3(h_vel.x, want_vy + therm * 0.5, h_vel.z) + wind_v * spec.wind * 0.35
	velocity = velocity.lerp(desired, 1.0 - exp(-5.6 * d))
	airspeed = velocity.length()
	pitch = lerpf(pitch, clampf(-push_mag * 0.28, -0.35, 0.2), 1.0 - exp(-7.0 * d))
	roll = lerpf(roll, clampf(-wish_h.cross(Vector3(-sin(yaw), 0, -cos(yaw))).y * 0.35, -0.45, 0.45), 1.0 - exp(-7.0 * d))


func _step_rope(d: float) -> void:
	var anchor := global_position + Vector3(0, 0.1, 0)
	var L: float = spec.rope
	rope_vel += Vector3(0, -18.0, 0) * d
	rope_vel *= exp(-1.6 * d)
	rope_tip += rope_vel * d
	var off := rope_tip - anchor
	var dist := off.length()
	if dist > 0.01:
		var dir := off / dist
		if dist > L:
			rope_tip = anchor + dir * L
			var radial := rope_vel.dot(dir)
			if radial > 0.0:
				rope_vel -= dir * radial
	else:
		rope_tip = anchor + Vector3(0, -L, 0)
	if not _seen:
		return
	var local_anchor := Vector3(0, 0.1, 0)
	var local_tip := to_local(rope_tip)
	var span := local_tip - local_anchor
	var seg_n := rope_links.size()
	for i in seg_n:
		var t0 := float(i) / seg_n
		var t1 := float(i + 1) / seg_n
		var p0 := local_anchor + span * t0
		var p1 := local_anchor + span * t1
		var mid := (p0 + p1) * 0.5
		var seg_d := p1 - p0
		var seg_node: Node3D = rope_links[i]
		seg_node.position = mid
		if seg_d.length_squared() > 1e-4:
			var up_dir := seg_d.normalized()
			var ref := Vector3.FORWARD if absf(up_dir.dot(Vector3.FORWARD)) < 0.95 else Vector3.RIGHT
			var right := up_dir.cross(ref).normalized()
			var fwd := right.cross(up_dir).normalized()
			seg_node.basis = Basis(right, up_dir, fwd)
	if is_instance_valid(hook_node):
		hook_node.position = local_tip


func _fire_weapon() -> void:
	fire_cd = 0.22 if kind == "plane" else (0.26 if kind == "jetpack" else 0.34)
	var fwd := -global_basis.z
	if kind == "jetpack":
		var cam := get_viewport().get_camera_3d()
		if cam:
			fwd = -cam.global_basis.z
	elif visual_root:
		fwd = -visual_root.global_basis.z
	var origin := global_position + Vector3(0, 1.5, 0) + fwd * 2.0
	var aim_pt := origin + fwd * 80.0
	if _target_getter.is_valid():
		var best_t: Variant = _target_getter.call(origin, fwd)
		if best_t is Vector3:
			aim_pt = best_t
	var shot_kind: String = spec.get("shot", "bolt")
	var col := Color(0.38, 0.92, 1.0) if kind == "jetpack" else (Color(1.0, 0.88, 0.32) if kind == "plane" else Color(1.0, 0.42, 0.12))
	Shots.fire(shot_kind, get_parent(), origin, aim_pt, {
		"by": self, "side": "me", "speed": 76.0 if kind in ["plane", "jetpack"] else 58.0,
		"wide": 0.85 if kind in ["plane", "jetpack"] else 1.0, "hurts": 0.6 if kind in ["plane", "jetpack"] else 0.72,
		"colour": col, "orb": 0.34 if kind in ["plane", "jetpack"] else 0.45, "life": 2.6, "blast": 2.4 if kind == "dragon" else 1.6,
	})
	Yard.did("shoot")
	Marks.burst(get_parent(), origin, "sparks", 0.5, col)


func _animate_parts(d: float, boost_on: bool) -> void:
	if prop_node:
		prop_node.rotation.z += d * (36.0 if boost_on else 24.0)
	if burner_node:
		var s := lerpf(0.45, 1.35, burner_heat) + 0.12 * sin(flight_time * 24.0)
		burner_node.scale = Vector3(s * 0.85, s * 1.15, s * 0.85)
	for fl in jet_flames:
		fl.visible = piloted and (boost_on or airspeed > 6.0)
		if fl.visible:
			var sc := (1.35 if boost_on else 0.7) + 0.18 * sin(flight_time * 32.0)
			fl.scale = Vector3(1.0, sc, 1.0)
	if model_node and kind in ["bird", "dragon"]:
		var want_s := 1.75 if boost_on else 1.0
		if absf(want_s - _last_anim_spd) > 0.1:
			_last_anim_spd = want_s
			Lib.play(model_node, "fly", 0.12, want_s)
