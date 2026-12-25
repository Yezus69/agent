extends RefCounted

const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")
const Look := preload("res://kit/look.gd")
const Tasks := preload("res://play/bell_harbour/tasks.gd")

const ALL_REALMS := [
	{"id": "stilt_cove", "title": "Stilt Cove", "mood": 1, "sub": "Cliff Village on Stilts"},
	{"id": "sunken_garden", "title": "Tidebloom Hollow", "mood": 0, "sub": "Sunken Garden"},
	{"id": "windmill_hill", "title": "Breeze Crest", "mood": 2, "sub": "Windmill Hill"},
	{"id": "salt_mine", "title": "Brine Deep", "mood": "mine", "sub": "Salt Mine with Carts"},
	{"id": "fairground", "title": "Tidewheel Fair", "mood": 2, "sub": "Coastal Fairground"},
	{"id": "volcano_hotel", "title": "Caldera Inn", "mood": "volcano", "sub": "Volcano with a Hotel"},
	{"id": "iceberg", "title": "Glacier Sound", "mood": "iceberg", "sub": "Frozen Iceberg"},
]


static func pick_realms(r: RandomNumberGenerator, count: int) -> Array:
	var pool := ALL_REALMS.duplicate(true)
	for i in range(pool.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var tmp = pool[i]
		pool[i] = pool[j]
		pool[j] = tmp
	return pool.slice(0, clampi(count, 4, ALL_REALMS.size()))


static func build_realm(parent: Node3D, r: RandomNumberGenerator, info: Dictionary, origin: Vector3, callbacks: Dictionary) -> Dictionary:
	var root := Node3D.new()
	root.name = "Realm_" + info.id
	parent.add_child(root)

	var p := Place.new()
	root.add_child(p)
	p.start(r, {"style": "painted", "theme": ["medieval", "coastal"]})
	p.frame = Transform3D(Basis(), origin)

	var fx := 1.0 if r.randf() < 0.5 else -1.0
	var is_active_fn: Callable = func() -> bool: return callbacks.is_zone_active.call(info.id)

	var data := {}
	match info.id:
		"stilt_cove":
			data = _build_stilt_cove(root, p, r, origin, fx, callbacks, is_active_fn)
		"sunken_garden":
			data = _build_sunken_garden(root, p, r, origin, fx, callbacks, is_active_fn)
		"windmill_hill":
			data = _build_windmill_hill(root, p, r, origin, fx, callbacks, is_active_fn)
		"salt_mine":
			data = _build_salt_mine(root, p, r, origin, fx, callbacks, is_active_fn)
		"fairground":
			data = _build_fairground(root, p, r, origin, fx, callbacks, is_active_fn)
		"volcano_hotel":
			data = _build_volcano_hotel(root, p, r, origin, fx, callbacks, is_active_fn)
		"iceberg":
			data = _build_iceberg(root, p, r, origin, fx, callbacks, is_active_fn)

	# Return Buoy at realm entrance (placed cleanly behind spawn with tight 1.3m trigger)
	var ret_pos: Vector3 = data.entry + Vector3(0, 0.05, 4.2)
	var ret_gw := Tasks.GatewayPortal.new().setup(root, ret_pos, "hub", "Return to Bell Harbour", callbacks.on_return_hub, 1.35, Color("#ffd859"))
	var ret_spot: String = info.id + "_return"
	Yard.spot(ret_spot, ret_pos, 1.8)
	Yard.road(data.entry_spot, ret_spot)

	data["id"] = info.id
	data["title"] = info.title
	data["mood"] = info.mood
	data["root"] = root
	data["origin"] = origin
	data["return_portal"] = ret_gw
	data["return_pos"] = ret_pos
	data["return_spot"] = ret_spot
	return data


static var _water_shader: Shader
static var _lava_shader: Shader

const WATER_CODE := """shader_type spatial;
render_mode blend_mix, cull_disabled;
uniform vec3 shallow : source_color = vec3(0.14, 0.72, 0.78);
uniform vec3 deep : source_color = vec3(0.06, 0.34, 0.56);
varying vec3 wp;
void vertex() {
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	VERTEX.y += sin(wp.x * 0.45 + TIME * 1.7) * 0.06 + cos(wp.z * 0.55 - TIME * 1.4) * 0.05;
}
void fragment() {
	float w1 = sin(wp.x * 0.9 + wp.z * 0.6 + TIME * 2.1);
	float w2 = cos(wp.x * 0.7 - wp.z * 1.1 - TIME * 1.6);
	float foam = smoothstep(0.62, 0.96, (w1 + w2) * 0.5 + 0.15 * sin(wp.x * 2.3 + TIME));
	vec3 col = mix(deep, shallow, 0.52 + 0.25 * w1);
	col = mix(col, vec3(0.88, 0.97, 1.0), foam * 0.42);
	ALBEDO = col;
	ALPHA = 0.74;
	ROUGHNESS = 0.14;
	METALLIC = 0.08;
	SPECULAR = 0.65;
	NORMAL = normalize(vec3(w1 * 0.08, 1.0, w2 * 0.08));
}
"""

const LAVA_CODE := """shader_type spatial;
varying vec3 wp;
void vertex() {
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	VERTEX.y += sin(wp.x * 0.35 + TIME * 1.1) * 0.05;
}
void fragment() {
	float v = sin(wp.x * 0.55 + TIME * 0.7) * cos(wp.z * 0.55 - TIME * 0.6);
	float vein = smoothstep(-0.25, 0.55, v + 0.35 * sin((wp.x - wp.z) * 1.1 + TIME * 1.4));
	vec3 crust = vec3(0.18, 0.09, 0.07);
	vec3 glow = mix(vec3(1.0, 0.28, 0.04), vec3(1.0, 0.78, 0.18), vein);
	ALBEDO = mix(crust, glow, vein);
	EMISSION = glow * (0.4 + 2.2 * vein);
	ROUGHNESS = 0.45;
}
"""


static func _add_water_sheet(root: Node3D, p: Place, origin: Vector3, w: float, d: float, y: float, kind := "water") -> void:
	p.zone(kind, Vector3(0, y - 4.5, 0), Vector3(w, 4.5, d))
	if DisplayServer.get_name() != "headless":
		var mesh := MeshInstance3D.new()
		var pl := PlaneMesh.new()
		pl.size = Vector2(w, d)
		pl.subdivide_width = 18
		pl.subdivide_depth = 18
		mesh.mesh = pl
		mesh.position = origin + Vector3(0, y, 0)
		var mat := ShaderMaterial.new()
		if kind == "lava":
			if _lava_shader == null:
				_lava_shader = Shader.new()
				_lava_shader.code = LAVA_CODE
			mat.shader = _lava_shader
		else:
			if _water_shader == null:
				_water_shader = Shader.new()
				_water_shader.code = WATER_CODE
			mat.shader = _water_shader
		mesh.material_override = mat
		root.add_child(mesh)


static func _stilt_deck(p: Place, at: Vector3, size: Vector3, s := "old wood planks") -> void:
	p.box(at - Vector3(0, 0.3, 0), Vector3(size.x, 0.3, size.z), s)
	for sx in [-1.0, 1.0]:
		for sz in [-1.0, 1.0]:
			p.turned(Vector3(at.x + sx * (size.x * 0.45), -4.5, at.z + sz * (size.z * 0.45)), [[0.18, 0.0], [0.18, at.y + 4.3]], "wood", 8, true)


static func _tightrope(p: Place, a: Vector3, b: Vector3) -> void:
	var mid := (a + b) * 0.5
	var d := b - a
	var flat := Vector3(d.x, 0, d.z).normalized()
	p.beam(a, b, 0.11, 0.11, "old wood planks", false)
	var bshape := BoxShape3D.new()
	bshape.size = Vector3(0.65, 0.18, d.length())
	var side := flat.cross(Vector3.UP).normalized()
	var fwd := d.normalized()
	var up := side.cross(fwd).normalized()
	p.shape(bshape, Transform3D(Basis(side, up, -fwd), mid - Vector3(0, 0.06, 0)))


static func _realm_npc(root: Node3D, at: Vector3, yaw: float, model_id: String, name_: String, line: String, callbacks: Dictionary) -> void:
	Tasks.TownFolk.new().setup(root, at, yaw, model_id, name_, [line], callbacks.on_npc_talk)


# =================================================================================================
# 1. STILT COVE — Cliff Village on Stilts
# =================================================================================================
static func _build_stilt_cove(root: Node3D, p: Place, r: RandomNumberGenerator, origin: Vector3, fx: float, callbacks: Dictionary, active_fn: Callable) -> Dictionary:
	var tag := "sc_"
	var y0 := 2.4
	var y_hi := 6.0
	_add_water_sheet(root, p, origin, 130.0, 130.0, 0.0, "water")
	# Seabed floor
	p.box(Vector3(0, -4.4, 0), Vector3(130.0, 0.6, 130.0), "sand")

	# Towering coastal cliff backdrop & terraced grassy cliff shelf
	p.box(Vector3(0, -4.0, -28.0), Vector3(54.0, 18.0, 16.0), "rock cliff")
	p.box(Vector3(0, 13.9, -28.0), Vector3(54.2, 0.2, 16.2), "leafy grass", 0.0, "b")
	p.box(Vector3(fx * 14.0, -4.0, -23.0), Vector3(20.0, 12.0, 8.0), "stone wall")
	p.box(Vector3(fx * 14.0, 7.9, -23.0), Vector3(20.2, 0.2, 8.2), "leafy grass", 0.0, "b")
	p.prop("ultimate_stylized_nature/palmtree_1", Vector3(fx * 10.0, 8.0, -22.0), 0.4, 5.8, "none")
	p.prop("ultimate_stylized_nature/palmtree_2", Vector3(fx * 19.0, 8.0, -21.5), 1.9, 5.4, "none")
	p.box(Vector3(fx * -15.0, -4.0, -16.0), Vector3(14.0, y_hi + 4.0, 12.0), "rock cliff")
	p.box(Vector3(fx * -15.0, y_hi - 0.05, -16.0), Vector3(13.8, 0.08, 11.8), "leafy grass", 0.0, "b")

	# Main entry stilt platform + central village square on stilts (with deep water-escape steps!)
	_stilt_deck(p, Vector3(0, y0, 16.0), Vector3(10.0, 0.3, 10.0))
	_stilt_deck(p, Vector3(0, y0, 0.0), Vector3(13.0, 0.3, 12.0))
	p.stairs(Vector3(-8.2, -1.15, 16.0), Vector3(-4.8, y0, 16.0), 3.0, "old wood planks")
	p.stairs(Vector3(8.2, -1.15, 0.0), Vector3(6.2, y0, 0.0), 3.0, "old wood planks")
	p.bridge(Vector3(0, y0, 11.0), Vector3(0, y0, 6.0), 3.2, "rope")

	# Stilt houses framing the village square
	for sx: float in [-1.0, 1.0]:
		var hx: float = sx * 8.5
		_stilt_deck(p, Vector3(hx, y0, -2.0), Vector3(5.6, 0.3, 6.4))
		p.box(Vector3(hx, y0, -2.0), Vector3(4.6, 3.6, 5.2), "plaster #f0e4ce")
		p.roof(Rect2(hx - 2.3, -4.6, 4.6, 5.2), y0 + 3.6, "gable", "roof tiles *#c45638", "plaster #f0e4ce")

	# Stairway & tightrope up to Upper Cliff Terrace (where the Birdcage Key sits!)
	p.stairs(Vector3(fx * -5.5, y0, -5.0), Vector3(fx * -12.5, y_hi, -10.5), 2.8, "old wood planks", {"solid": false, "rail": "both"})
	_tightrope(p, Vector3(fx * -8.5, y_hi - 0.04, -14.0), Vector3(fx * 10.0, y_hi - 0.04, -14.0))
	_stilt_deck(p, Vector3(fx * 14.0, y_hi, -14.0), Vector3(8.5, 0.3, 8.0))

	# West/East Wing A: Maze of Drying Nets on a wide stilt deck!
	var maze_c := Vector3(fx * 20.0, y0, 2.0)
	_stilt_deck(p, maze_c, Vector3(15.0, 0.3, 15.0))
	p.bridge(Vector3(fx * 6.5, y0, 1.0), Vector3(fx * 12.5, y0, 1.0), 3.0, "rope")
	# Net-frame walls inside the drying maze (clear navigable serpentine path!)
	var net_s := "fabric #d8c8a0"
	p.wall(maze_c + Vector3(-5.0, 0, -5.0), maze_c + Vector3(5.0, 0, -5.0), 2.6, 0.25, {"right": net_s, "left": net_s, "trim": "old wood planks"})
	p.wall(maze_c + Vector3(5.0, 0, -5.0), maze_c + Vector3(5.0, 0, 5.0), 2.6, 0.25, {"right": net_s, "left": net_s, "trim": "old wood planks"})
	p.wall(maze_c + Vector3(-5.0, 0, 5.0), maze_c + Vector3(5.0, 0, 5.0), 2.6, 0.25, {"right": net_s, "left": net_s, "trim": "old wood planks"})
	p.wall(maze_c + Vector3(-1.5, 0, -5.0), maze_c + Vector3(-1.5, 0, 1.5), 2.6, 0.25, {"right": net_s, "left": net_s, "trim": "old wood planks"})
	p.wall(maze_c + Vector3(1.8, 0, -1.5), maze_c + Vector3(1.8, 0, 5.0), 2.6, 0.25, {"right": net_s, "left": net_s, "trim": "old wood planks"})

	# Wing B: Sandy Cove Beach Arena for the Giant Cliff Crab!
	var beach_c := Vector3(fx * -22.0, 1.1, 8.0)
	p.box(beach_c - Vector3(0, 4.5, 0), Vector3(16.0, 4.5, 16.0), "sand")
	p.bridge(Vector3(fx * -6.5, y0, 4.0), Vector3(fx * -14.2, 1.15, 6.0), 3.2, "wood", "old wood planks", 4.0)
	p.prop("ultimate_stylized_nature/palmtree_1", beach_c + Vector3(-5.5, 0, -5.0), 0.5, 6.0, "trunk")
	p.prop("ultimate_stylized_nature/palmtree_2", beach_c + Vector3(5.5, 0, 5.2), 1.8, 5.5, "trunk")
	p.prop("boat/small_wooden_boat_b6d5e398", Vector3(fx * -11.0, -0.1, 16.0), 0.4, 1.3, "box")

	# Spots & Roads
	var s_entry: String = p.spot(tag + "entry", Vector3(0, y0 + 0.08, 15.0), 1.8)
	var s_mid: String = p.spot(tag + "mid", Vector3(0, y0 + 0.08, 0.0), 2.2)
	var s_cliff: String = p.spot(tag + "cliff", Vector3(fx * -14.5, y_hi + 0.08, -14.0), 2.0)
	var s_hi_far: String = p.spot(tag + "hi_far", Vector3(fx * 14.0, y_hi + 0.08, -14.0), 2.0)
	var s_maze_in: String = p.spot(tag + "maze_in", maze_c + Vector3(-fx * 5.8, 0.08, 0.0), 1.5)
	var s_maze_a: String = p.spot(tag + "maze_a", maze_c + Vector3(-3.3, 0.08, 3.2), 1.3)
	var s_maze_b: String = p.spot(tag + "maze_b", maze_c + Vector3(0.2, 0.08, 3.2), 1.3)
	var s_maze_c: String = p.spot(tag + "maze_c", maze_c + Vector3(0.2, 0.08, -3.2), 1.3)
	var s_maze_d: String = p.spot(tag + "maze_d", maze_c + Vector3(3.4, 0.08, -3.2), 1.3)
	var s_maze_goal: String = p.spot(tag + "maze_goal", maze_c + Vector3(3.4, 0.08, 2.5), 1.5)
	var s_beach: String = p.spot(tag + "beach", beach_c + Vector3(0, 0.08, 0), 2.5)
	p.road(s_entry, s_mid)
	p.road(s_mid, s_cliff)
	p.road(s_cliff, s_hi_far)
	p.road(s_mid, s_maze_in)
	p.road(s_maze_in, s_maze_a)
	p.road(s_maze_a, s_maze_b)
	p.road(s_maze_b, s_maze_c)
	p.road(s_maze_c, s_maze_d)
	p.road(s_maze_d, s_maze_goal)
	p.road(s_mid, s_beach)

	p.done(true)

	# Loose props & shells
	Tasks.LooseProp.new().setup(root, origin + Vector3(fx * 2.5, y0, 3.5), "dungeon_remastered/barrel_small", 0.78, 12.0)
	Tasks.LooseProp.new().setup(root, origin + Vector3(fx * -3.0, y0, -2.5), "medieval_hexagon/crate_a_small", 0.78, 12.0)
	for sp in [Vector3(0, y0 + 0.15, 8.5), Vector3(fx * 2.0, y_hi + 0.15, -14.0), maze_c + Vector3(0.2, 0.15, 0.0), beach_c + Vector3(4.0, 0.15, -4.0)]:
		Tasks.ShellPickup.new().setup(root, origin + sp, 5, callbacks.on_shell)

	_realm_npc(root, origin + Vector3(-2.6, y0, 13.5), 0.3, "ultimate_animated_characters/casual2_female", "Fisher Nera",
		"Welcome to Stilt Cove! Free our caged sunbird with the high-cliff key, brave the net maze, and flip Giant Barnacle Rex on its back!", callbacks)

	# 3 Tasks
	var tasks := []
	# Task 1: Free the Caged Sunbird
	var cage_pos := origin + Vector3(0, y0, -3.5)
	var key_pos := origin + Vector3(fx * 14.0, y_hi + 0.1, -14.0)
	var bell_bird := Tasks.HandBell.new().setup(root, cage_pos + Vector3(0, 0.35, 1.8), tag + "bird", "Sunbird Bell", callbacks.on_bell, false)
	var bird_key := Tasks.CageKey.new().setup(root, key_pos, "sunbird key", func(): callbacks.on_hint.call("Got the Sunbird Key! Return to unlock the birdcage."))
	var cage := Tasks.CagedBird.new().setup(root, cage_pos, "sunbird key", func(): bell_bird.reveal(cage_pos + Vector3(0, 0.3, 1.8)))
	tasks.append({"id": tag + "bird", "zone": "stilt_cove", "kind": "cage", "title": "Find the Sunbird Key on the high cliff and free the caged bird", "key": bird_key, "cage": cage, "bell": bell_bird})

	# Task 2: Maze of Nets
	var bell_maze := Tasks.HandBell.new().setup(root, origin + maze_c + Vector3(3.4, 0.25, 2.5), tag + "maze", "Net Maze Bell", callbacks.on_bell, true)
	tasks.append({"id": tag + "maze", "zone": "stilt_cove", "kind": "bell", "title": "Find your way through the Maze of Nets to the bell", "bell": bell_maze})

	# Task 3: Giant Cliff Crab
	var bell_crab := Tasks.HandBell.new().setup(root, origin + beach_c + Vector3(0, 0.35, 0), tag + "crab", "Cliff Crab Bell", callbacks.on_bell, false)
	var crab := Tasks.GiantCrab.new({"names": "Barnacle Rex"})
	crab._zone_active_fn = active_fn
	crab.position = origin + beach_c + Vector3(0, 0.15, 0)
	root.add_child(crab)
	crab.defeated.connect(func(c): bell_crab.reveal(c.global_position + Vector3(0, 0.35, 0)))
	tasks.append({"id": tag + "crab", "zone": "stilt_cove", "kind": "crab", "title": "Flip Giant Barnacle Rex on its back and defeat it", "crab": crab, "bell": bell_crab})

	return {"entry": origin + Vector3(0, y0 + 0.15, 15.0), "entry_spot": s_entry, "tasks": tasks}


# =================================================================================================
# 2. TIDEBLOOM HOLLOW — Sunken Garden
# =================================================================================================
static func _build_sunken_garden(root: Node3D, p: Place, r: RandomNumberGenerator, origin: Vector3, fx: float, callbacks: Dictionary, _active_fn: Callable) -> Dictionary:
	var tag := "sg_"
	var rim_y := 3.6
	var pool_y := 0.2
	_add_water_sheet(root, p, origin, 64.0, 64.0, pool_y, "water")
	p.box(Vector3(0, -2.9, 0), Vector3(66.0, 0.6, 66.0), "stone tiles")

	# Raised stone garden cloister rim surrounding the sunken turquoise spring!
	p.box(Vector3(0, -2.5, 22.0), Vector3(44.0, 2.5 + rim_y, 12.0), "sandstone blocks wall")
	p.box(Vector3(0, -2.5, -22.0), Vector3(44.0, 2.5 + rim_y, 12.0), "sandstone blocks wall")
	p.box(Vector3(-22.0, -2.5, 0.0), Vector3(12.0, 2.5 + rim_y, 32.0), "sandstone blocks wall")
	p.box(Vector3(22.0, -2.5, 0.0), Vector3(12.0, 2.5 + rim_y, 32.0), "sandstone blocks wall")
	# Ornate marble garden colonnade with overhead beams
	for i in 5:
		var z := -16.0 + i * 8.0
		p.pillar(Vector3(-17.0, rim_y, z), 4.6, 0.75, "sandstone blocks wall", 10)
		p.pillar(Vector3(17.0, rim_y, z), 4.6, 0.75, "sandstone blocks wall", 10)
	p.beam(Vector3(-17.0, rim_y + 4.5, -16.5), Vector3(-17.0, rim_y + 4.5, 16.5), 0.75, 0.55, "sandstone blocks wall", false)
	p.beam(Vector3(17.0, rim_y + 4.5, -16.5), Vector3(17.0, rim_y + 4.5, 16.5), 0.75, 0.55, "sandstone blocks wall", false)

	# Central Fountain Island inside the turquoise basin + water-escape stone stairs on West & East!
	p.turned(Vector3(0, -2.6, 0), [[7.2, 0.0], [7.2, 3.6]], "sandstone blocks wall", 16, true, true)
	p.stairs(Vector3(-9.2, -0.6, 0.0), Vector3(-6.8, 1.0, 0.0), 2.8, "stone tiles")
	p.stairs(Vector3(9.2, -0.6, 0.0), Vector3(6.8, 1.0, 0.0), 2.8, "stone tiles")
	p.prop("fountain/stylized_fountain_3dex_tutorial_1b88af90", Vector3(0, 1.0, 0), 0.0, 3.4, "box")
	# Sunken mossy pedestal for the underwater spring clog (clearly below surface y=0.2 so player dives!)
	p.turned(Vector3(fx * -10.5, -2.6, 5.5), [[1.8, 0.0], [1.6, 1.15]], "mossy stone wall", 10, true, true)
	# Wide mossy stone steps descending from South Entry Rim down to the Central Island
	p.stairs(Vector3(0, 1.0, 11.2), Vector3(0, rim_y, 16.0), 4.2, "stone tiles", {"side": "sandstone blocks wall"})
	p.box(Vector3(0, 0.72, 9.0), Vector3(4.2, 0.3, 4.6), "stone tiles")

	# Lily pad stepping stones leading to North Sunken Arch
	for li in 3:
		var lz := -8.8 - li * 3.0
		p.box(Vector3(fx * (1.2 if li == 1 else 0.0), 0.25, lz), Vector3(2.8, 0.22, 2.8), "moss")
		p.prop("ultimatenature/lilypad", Vector3(fx * (1.2 if li == 1 else 0.0), 0.34, lz), r.randf() * TAU, 0.25, "none")
	p.stairs(Vector3(0, 0.4, -17.5), Vector3(0, rim_y, -21.0), 3.8, "stone tiles")

	# Climbable Mossy Garden Bell-Spire on the East/West rim!
	var tw_x := fx * 21.0
	var tw_z := -6.0
	p.turned(Vector3(tw_x, rim_y, tw_z), [[3.2, 0.0], [2.8, 9.6]], "mossy stone wall", 14, true, true)
	p.spiral(Vector3(tw_x, rim_y, tw_z), 9.6, 3.15, 5.1, "stone tiles", 0.0, 1.25, {"outer": true, "rails": "sandstone blocks wall", "kind": "wall"})
	p.turned(Vector3(tw_x, rim_y + 9.5, tw_z), [[4.6, 0.0], [4.6, 0.25]], "stone tiles", 14, true, true)

	# Spots & Roads
	var s_entry: String = p.spot(tag + "entry", Vector3(0, rim_y + 0.08, 20.0), 1.8)
	var s_fount: String = p.spot(tag + "fountain", Vector3(0, 1.1, 4.8), 2.0)
	var s_fount_w: String = p.spot(tag + "fount_w", Vector3(-5.2, 1.1, 0.0), 1.6)
	var s_fount_e: String = p.spot(tag + "fount_e", Vector3(5.2, 1.1, 0.0), 1.6)
	var s_pool_dive: String = p.spot(tag + "pool_dive", Vector3(fx * -10.5, -0.9, 5.5), 2.2)
	var s_north: String = p.spot(tag + "north", Vector3(0, rim_y + 0.08, -22.5), 2.0)
	var s_rim_side: String = p.spot(tag + "rim_side", Vector3(tw_x, rim_y + 0.08, 12.0), 2.0)
	var s_tw_foot: String = p.spot(tag + "tw_foot", Vector3(tw_x, rim_y + 0.08, tw_z + 4.4), 1.6)
	p.road(s_entry, s_fount)
	p.road(s_fount, s_fount_w)
	p.road(s_fount, s_fount_e)
	p.road(s_fount_w, s_pool_dive, "swim")
	p.road(s_fount_e, s_pool_dive, "swim")
	p.road(s_fount, s_north)
	p.road(s_entry, s_rim_side)
	p.road(s_rim_side, s_tw_foot)
	var prev_t := s_tw_foot
	for ti in 8:
		var frac := float(ti + 1) / 8.0
		var ang := TAU * 1.25 * frac
		var sp: String = p.spot(tag + "tw_%d" % ti, Vector3(tw_x + sin(ang) * 4.2, rim_y + 9.6 * frac + 0.08, tw_z + cos(ang) * 4.2), 1.4)
		p.road(prev_t, sp)
		prev_t = sp
	var s_tw_top: String = p.spot(tag + "tw_top", Vector3(tw_x, rim_y + 9.8, tw_z), 2.0)
	p.road(prev_t, s_tw_top)

	# Lush greenery & flowers
	for fp in [Vector3(-19, rim_y, 18), Vector3(19, rim_y, 18), Vector3(-19, rim_y, -19), Vector3(19, rim_y, -19)]:
		p.prop("ultimate_stylized_nature/palmtree_3", fp, r.randf() * TAU, 5.5, "trunk")
	p.done(true)

	Tasks.LooseProp.new().setup(root, origin + Vector3(1.2, rim_y, 17.5), "dungeon_remastered/barrel_small", 0.72, 7.0)
	var sg_foe := Foe.new("slime", {"tall": 0.9, "hearts": 2.5 + 2.0 * Yard.hard, "sight": 10.0, "roam": 4.0, "names": "Moss Slime"})
	sg_foe.position = origin + Vector3(fx * 6.0, rim_y + 0.1, -21.0)
	root.add_child(sg_foe)
	for sp in [Vector3(-5.0, 1.2, 3.0), Vector3(5.0, 1.2, -3.0), Vector3(fx * -10.0, -1.7, 6.0), Vector3(0, rim_y + 0.2, -19.0)]:
		Tasks.ShellPickup.new().setup(root, origin + sp, 5, callbacks.on_shell)

	_realm_npc(root, origin + Vector3(-3.2, rim_y, 18.0), 0.3, "ultimate_animated_characters/casual2_female", "Gardener Livia",
		"Three moss clogs choke Tidebloom Spring — one lies deep underwater! Scrub them clean and turn the brass sluice valve, or climb our mossy bell-spire!", callbacks)

	# 3 Tasks
	var tasks := []
	# Task 1: Clean the Spring (3 plugs incl. 1 underwater + brass sluice valve!)
	var cleaned_cnt := [0]
	var bell_spring := Tasks.HandBell.new().setup(root, origin + Vector3(0, 1.4, 3.8), tag + "spring", "Tidebloom Spring Bell", callbacks.on_bell, false)
	var valve := Tasks.SluiceValve.new().setup(root, origin + Vector3(0, 1.02, -4.8), func():
		bell_spring.reveal(origin + Vector3(0, 1.35, -2.6))
	)
	var plugs := []
	var plug_pts := [Vector3(-4.8, 1.02, 0.0), Vector3(4.8, 1.02, 0.0), Vector3(fx * -10.5, -1.42, 5.5)]
	for pp in plug_pts:
		var pl := Tasks.SpringPlug.new().setup(root, origin + pp, func(_pl):
			cleaned_cnt[0] += 1
			if cleaned_cnt[0] >= 3:
				valve.set_ready()
				callbacks.on_hint.call("All 3 spring clogs washed! Turn the brass Sluice Valve!")
		)
		plugs.append(pl)
	tasks.append({"id": tag + "spring", "zone": "sunken_garden", "kind": "spring", "title": "Wash all 3 spring clogs (1 underwater) and turn the Sluice Valve", "plugs": plugs, "valve": valve, "bell": bell_spring})

	# Task 2: Climb the Outside of the Garden Bell-Spire
	var bell_spire := Tasks.HandBell.new().setup(root, origin + Vector3(tw_x, rim_y + 9.85, tw_z), tag + "spire", "Garden Spire Bell", callbacks.on_bell, true)
	tasks.append({"id": tag + "spire", "zone": "sunken_garden", "kind": "bell", "title": "Climb the outside of the mossy Garden Bell-Spire", "bell": bell_spire})

	# Task 3: North Lotus Sanctuary Bell
	var bell_lotus := Tasks.HandBell.new().setup(root, origin + Vector3(0, rim_y + 0.35, -23.0), tag + "lotus", "Lotus Cloister Bell", callbacks.on_bell, true)
	tasks.append({"id": tag + "lotus", "zone": "sunken_garden", "kind": "bell", "title": "Cross the lily-pad stepping stones to the North Cloister Bell", "bell": bell_lotus})

	return {"entry": origin + Vector3(0, rim_y + 0.15, 20.0), "entry_spot": s_entry, "tasks": tasks}


# =================================================================================================
# 3. BREEZE CREST — Windmill Hill
# =================================================================================================
static func _build_windmill_hill(root: Node3D, p: Place, r: RandomNumberGenerator, origin: Vector3, fx: float, callbacks: Dictionary, active_fn: Callable) -> Dictionary:
	var tag := "wh_"
	var y_low := 2.0
	var y_mid := 5.2
	var y_top := 10.6
	p.box(Vector3(0, -1.0, 0), Vector3(88.0, 3.0, 88.0), "leafy grass")
	# Stepped terraced wheat & meadow ridge climbing northward
	p.box(Vector3(0, y_low, -6.0), Vector3(54.0, y_mid - y_low, 24.0), "stone wall")
	p.box(Vector3(0, y_mid - 0.06, -6.0), Vector3(54.2, 0.08, 24.2), "leafy grass", 0.0, "b")
	p.box(Vector3(0, y_mid, -26.0), Vector3(36.0, y_top - y_mid, 16.0), "stone wall")
	p.box(Vector3(0, y_top - 0.06, -26.0), Vector3(36.2, 0.08, 16.2), "leafy grass", 0.0, "b")
	# Wide stone hill stairs
	p.stairs(Vector3(0, y_low, 10.5), Vector3(0, y_mid, 6.0), 4.6, "cobblestones", {"side": "stone wall"})
	p.stairs(Vector3(fx * -10.0, y_mid, -12.0), Vector3(fx * -10.0, y_top, -18.0), 4.0, "cobblestones", {"side": "stone wall"})
	# Rising Wind Updraft column beside Great Windmill for Parasol Glide!
	var wind_at := Vector3(fx * 11.0, y_mid, -14.0)
	p.zone("wind", wind_at, Vector3(4.5, 9.0, 4.5), {"push": Vector3(0, 14.5, 0)})
	if DisplayServer.get_name() != "headless":
		Look.beacon(root, Color("#a8f0ff"), 8.5, 1.1).position = origin + wind_at

	# 3 Iconic Whitewashed Portuguese Windmills + scenic stone garden walls & wildflowers!
	p.prop("windmill/low_poly_portuguese_windmill_1ef2cbaa", Vector3(0, y_top, -29.0), 0.0, 11.5, "box")
	p.prop("windmill/low_poly_portuguese_windmill_1ef2cbaa", Vector3(fx * -20.0, y_mid, -6.0), 0.6, 9.5, "box")
	p.prop("windmill/low_poly_portuguese_windmill_1ef2cbaa", Vector3(fx * 20.0, y_mid, -6.0), -0.5, 9.5, "box")
	p.railing([Vector3(-24.0, y_mid, 5.5), Vector3(-3.2, y_mid, 5.5)], "stone wall", "wall", 0.75)
	p.railing([Vector3(3.2, y_mid, 5.5), Vector3(24.0, y_mid, 5.5)], "stone wall", "wall", 0.75)
	for fi in 6:
		p.prop("stylized_nature_megakit/flower_3_group", Vector3(-16.0 + fi * 6.4, y_mid, 2.5), r.randf() * TAU, 0.65, "none")
	# Exterior wooden climb scaffolding up the Great Windmill side to its high balcony!
	var mill_balc := Vector3(fx * 6.5, y_top + 4.4, -27.0)
	p.stairs(Vector3(fx * 6.5, y_top, -20.0), mill_balc, 2.4, "old wood planks", {"solid": false, "rail": "both"})
	p.box(mill_balc - Vector3(0, 0.25, 0), Vector3(4.8, 0.3, 4.8), "old wood planks")

	# Spots & Roads
	var s_entry: String = p.spot(tag + "entry", Vector3(0, y_low + 0.08, 19.0), 1.8)
	var s_st1: String = p.spot(tag + "st1", Vector3(0, y_low + 0.08, 11.5), 1.6)
	var s_mid: String = p.spot(tag + "mid", Vector3(0, y_mid + 0.08, 0.0), 2.5)
	var s_mid_w: String = p.spot(tag + "mid_w", Vector3(fx * -10.0, y_mid + 0.08, -10.5), 2.0)
	var s_mid_e: String = p.spot(tag + "mid_e", Vector3(fx * 10.0, y_mid + 0.08, -4.0), 2.0)
	var s_top_w: String = p.spot(tag + "top_w", Vector3(fx * -10.0, y_top + 0.08, -20.0), 2.0)
	var s_top_e: String = p.spot(tag + "top_e", Vector3(fx * 6.5, y_top + 0.08, -19.5), 2.0)
	var s_mill_top: String = p.spot(tag + "mill_top", mill_balc + Vector3(0, 0.08, 0), 1.8)
	p.road(s_entry, s_st1)
	p.road(s_st1, s_mid)
	p.road(s_mid, s_mid_w)
	p.road(s_mid, s_mid_e)
	p.road(s_mid_w, s_top_w)
	p.road(s_top_w, s_top_e)
	p.road(s_top_e, s_mill_top)

	p.done(true)

	Tasks.LooseProp.new().setup(root, origin + Vector3(0.5, y_low, 13.5), "dungeon_remastered/barrel_small", 0.72, 7.0)
	var wh_foe := Foe.new("slime", {"tall": 0.9, "hearts": 2.5 + 2.0 * Yard.hard, "sight": 10.0, "roam": 4.0, "names": "Meadow Slime"})
	wh_foe.position = origin + Vector3(fx * -4.0, y_mid + 0.1, -4.0)
	root.add_child(wh_foe)
	for sp in [Vector3(0, y_mid + 0.2, 3.0), Vector3(fx * -6.0, y_top + 0.2, -22.0), mill_balc + Vector3(0, 0.2, 1.5)]:
		Tasks.ShellPickup.new().setup(root, origin + sp, 5, callbacks.on_shell)

	_realm_npc(root, origin + Vector3(-3.0, y_low, 17.5), 0.3, "ultimate_animated_characters/worker_male", "Miller Barto",
		"Breeze Crest's bells are scattered! Climb the Great Mill, bring the hilltop melon down to my scales unbroken, and catch the meadow thief!", callbacks)

	# 3 Tasks
	var tasks := []
	# Task 1: Climb Great Windmill Vane Balcony
	var bell_mill := Tasks.HandBell.new().setup(root, origin + mill_balc + Vector3(0, 0.25, 0), tag + "mill", "Great Windmill Bell", callbacks.on_bell, true)
	tasks.append({"id": tag + "mill", "zone": "windmill_hill", "kind": "bell", "title": "Climb the Great Windmill to its vane balcony bell", "bell": bell_mill})

	# Task 2: Hill Melon to Miller's Scales
	var melon_at := origin + Vector3(fx * -11.0, y_top, -23.0)
	var scales_at := origin + Vector3(fx * 9.5, y_mid, -2.5)
	var melon := Tasks.FragileMelon.new().setup(root, melon_at, callbacks.on_melon_crack)
	var bell_mel := Tasks.HandBell.new().setup(root, scales_at + Vector3(0, 0.35, 1.6), tag + "melon", "Miller's Scales Bell", callbacks.on_bell, false)
	var scales := Tasks.MarketScales.new().setup(root, scales_at, melon, func(): bell_mel.reveal(scales_at + Vector3(0, 0.3, 1.6)))
	tasks.append({"id": tag + "melon", "zone": "windmill_hill", "kind": "melon", "title": "Carry the hilltop melon down to the Miller's Scales unbroken", "melon": melon, "scales": scales, "bell": bell_mel})

	# Task 3: Mill-Thief Chase
	var t_route := [
		origin + Vector3(0, y_mid + 0.1, -2.0),
		origin + Vector3(fx * 11.0, y_mid + 0.1, -6.0),
		origin + Vector3(fx * -9.0, y_mid + 0.1, -6.0),
		origin + Vector3(0, y_mid + 0.1, 3.0),
	]
	var bell_th := Tasks.HandBell.new().setup(root, origin + Vector3(0, y_mid + 0.3, -2.0), tag + "thief", "Meadow Thief Bell", callbacks.on_bell, false)
	var thief := Tasks.RoofThief.new().setup(root, t_route, func(at_p: Vector3): bell_th.reveal(at_p + Vector3(0, 0.3, 0)), active_fn)
	tasks.append({"id": tag + "thief", "zone": "windmill_hill", "kind": "thief", "title": "Catch the rogue darting across the Windmill Hill terrace", "thief": thief, "bell": bell_th})

	return {"entry": origin + Vector3(0, y_low + 0.15, 19.0), "entry_spot": s_entry, "tasks": tasks}


# =================================================================================================
# 4. BRINE DEEP — Salt Mine with Carts
# =================================================================================================
static func _build_salt_mine(root: Node3D, p: Place, r: RandomNumberGenerator, origin: Vector3, fx: float, callbacks: Dictionary, active_fn: Callable) -> Dictionary:
	var tag := "sm_"
	var y0 := 2.0
	_add_water_sheet(root, p, origin, 96.0, 96.0, 0.2, "water")
	p.box(Vector3(0, -4.4, 0), Vector3(96.0, 0.6, 96.0), "rock cliff")
	# Dramatic grotto rock cliff walls framing the salt cavern horizon
	p.box(Vector3(0, -4.0, -34.0), Vector3(78.0, 20.0, 10.0), "rock cliff")
	p.box(Vector3(-40.0, -4.0, -4.0), Vector3(10.0, 18.0, 62.0), "rock cliff")
	p.box(Vector3(40.0, -4.0, -4.0), Vector3(10.0, 18.0, 62.0), "rock cliff")

	# Entry mine deck, timber shoring arches, glowing salt crystal spires
	p.box(Vector3(0, -2.5, 14.0), Vector3(18.0, 2.5 + y0, 14.0), "rock cliff")
	p.box(Vector3(0, y0 - 0.05, 14.0), Vector3(17.8, 0.08, 13.8), "cobblestones", 0.0, "b")
	p.stairs(Vector3(-4.0, -1.15, 3.6), Vector3(-4.0, y0, 7.2), 3.4, "old wood planks")
	# Far Crystal Vault across the Brine Chasm (reached by Salt Minecart + 3-sided water-escape stairs!)
	p.box(Vector3(0, -2.5, -18.0), Vector3(16.0, 2.5 + y0, 14.0), "rock cliff")
	p.box(Vector3(0, y0 - 0.05, -18.0), Vector3(15.8, 0.08, 13.8), "cobblestones", 0.0, "b")
	p.stairs(Vector3(fx * -4.0, -1.15, -7.6), Vector3(fx * -4.0, y0, -11.2), 3.4, "old wood planks")
	p.stairs(Vector3(11.6, -1.15, -18.0), Vector3(7.8, y0, -18.0), 4.0, "old wood planks")
	p.stairs(Vector3(-11.6, -1.15, -18.0), Vector3(-7.8, y0, -18.0), 4.0, "old wood planks")
	# Wooden Minecart Track Rails spanning the chasm (z = +7 -> z = -11)
	for rx: float in [-1.2, 1.2]:
		p.beam(Vector3(rx, y0 - 0.2, 7.0), Vector3(rx, y0 - 0.2, -11.0), 0.18, 0.22, "rusty metal", false)
	for ti in 10:
		p.beam(Vector3(-1.5, y0 - 0.35, 6.2 - ti * 1.8), Vector3(1.5, y0 - 0.35, 6.2 - ti * 1.8), 0.22, 0.14, "old wood planks", false)
	# Moving Salt Minecart
	var cart := Items.platform(root, origin + Vector3(0, y0 + 0.05, 5.2), {
		"name": "salt minecart",
		"track": [Vector3.ZERO, Vector3(0, 0, -14.8)],
		"speed": 4.2,
		"wait": 1.6,
		"size": Vector3(3.0, 0.45, 3.2),
		"look": "metal",
		"still": true,
	})
	var cart_lever := Items.lever(root, origin + Vector3(fx * 4.5, y0, 8.2), {"opens": cart, "name": "minecart track lever"})

	# Side Gallery A: Caged Mine-Canary & Key Crystal Nook (with water-escape stairs on north & east edges!)
	var gal_a := Vector3(fx * -20.0, y0, 8.0)
	p.box(gal_a - Vector3(0, 2.5 + y0, 0), Vector3(16.0, 2.5 + y0, 14.0), "rock cliff")
	p.box(gal_a - Vector3(0, 0.05, 0), Vector3(15.8, 0.08, 13.8), "cobblestones", 0.0, "b")
	p.bridge(Vector3(fx * -9.0, y0, 11.0), Vector3(fx * -12.2, y0, 11.0), 4.2, "wood", "old wood planks", 4.0)
	p.stairs(gal_a + Vector3(0.0, -y0 - 1.15, -10.4), gal_a + Vector3(0.0, 0.0, -6.8), 3.6, "old wood planks")
	p.stairs(gal_a + Vector3(fx * 11.4, -y0 - 1.15, 3.0), gal_a + Vector3(fx * 7.8, 0.0, 3.0), 3.4, "old wood planks")

	# Side Gallery B: Brine-Shell Crab Cavern (with water-escape stairs!)
	var gal_b := Vector3(fx * 22.0, y0, 8.0)
	p.box(gal_b - Vector3(0, 2.5 + y0, 0), Vector3(16.0, 2.5 + y0, 16.0), "rock cliff")
	p.box(gal_b - Vector3(0, 0.05, 0), Vector3(15.8, 0.08, 15.8), "cobblestones", 0.0, "b")
	p.bridge(Vector3(fx * 9.0, y0, 11.0), Vector3(fx * 14.2, y0, 11.0), 4.2, "wood", "old wood planks", 4.0)
	p.stairs(gal_b + Vector3(0.0, -y0 - 1.15, -11.4), gal_b + Vector3(0.0, 0.0, -7.8), 3.6, "old wood planks")

	# Glowing Crystal Clusters & Timber Shoring Arches
	for cp: Vector3 in [
		Vector3(-6.5, y0, 9.0), Vector3(6.5, y0, 9.0), Vector3(-5.5, y0, -22.0), Vector3(5.5, y0, -22.0),
		gal_a + Vector3(-5.0, 0, -4.0), gal_b + Vector3(5.0, 0, -4.0),
	]:
		p.prop("crystal/magical_glowing_crystals_76f78731" if r.randf() < 0.5 else "crystal/blue_crystals_2a7c720e", cp, r.randf() * TAU, r.randf_range(2.2, 3.6), "box")
		p.lamp(cp + Vector3(0, 2.2, 0), Color("#78d8ff"), 2.4, 14.0)
	for sz: float in [12.0, 18.0, -16.0]:
		p.pillar(Vector3(-7.0, y0, sz), 5.2, 0.55, "old wood planks", 0)
		p.pillar(Vector3(7.0, y0, sz), 5.2, 0.55, "old wood planks", 0)
		p.beam(Vector3(-7.2, y0 + 5.2, sz), Vector3(7.2, y0 + 5.2, sz), 0.6, 0.55, "old wood planks", false)
		p.lamp(Vector3(0, y0 + 4.4, sz), Color("#ffba68"), 3.2, 18.0)
	p.lamp(Vector3(0, y0 + 4.0, -21.0), Color("#ffd288"), 3.0, 18.0)

	# Spots & Roads (explicit bridge approaches + water recovery spots!)
	var s_entry: String = p.spot(tag + "entry", Vector3(0, y0 + 0.08, 16.5), 1.8)
	var s_cart_in: String = p.spot(tag + "cart_in", Vector3(0, y0 + 0.08, 8.2), 1.6)
	var s_lever: String = p.spot(tag + "lever", Vector3(fx * 4.5, y0 + 0.08, 9.5), 1.5)
	var s_vault: String = p.spot(tag + "vault", Vector3(0, y0 + 0.08, -14.5), 2.0)
	var s_vault_e: String = p.spot(tag + "vault_e", Vector3(12.2, 0.0, -18.0), 2.4)
	var s_vault_w: String = p.spot(tag + "vault_w", Vector3(-12.2, 0.0, -18.0), 2.4)
	var s_br_a_in: String = p.spot(tag + "br_a_in", Vector3(fx * -7.8, y0 + 0.08, 11.0), 1.6)
	var s_br_a_out: String = p.spot(tag + "br_a_out", Vector3(fx * -13.2, y0 + 0.08, 11.0), 1.6)
	var s_gal_a: String = p.spot(tag + "gal_a", gal_a + Vector3(0, 0.08, 2.0), 2.2)
	var s_gal_a_far: String = p.spot(tag + "gal_a_far", gal_a + Vector3(-fx * 4.5, 0.08, -4.0), 1.8)
	var s_gal_a_n: String = p.spot(tag + "gal_a_n", gal_a + Vector3(0.0, 0.08, -6.2), 1.8)
	var s_brine_w: String = p.spot(tag + "brine_w", gal_a + Vector3(0.0, -0.35, -10.8), 2.5)
	var s_br_b_in: String = p.spot(tag + "br_b_in", Vector3(fx * 7.8, y0 + 0.08, 11.0), 1.6)
	var s_br_b_out: String = p.spot(tag + "br_b_out", Vector3(fx * 15.2, y0 + 0.08, 11.0), 1.6)
	var s_gal_b: String = p.spot(tag + "gal_b", gal_b + Vector3(0, 0.08, 0.0), 2.4)
	p.road(s_entry, s_cart_in)
	p.road(s_entry, s_lever)
	p.road(s_lever, s_cart_in)
	p.road(s_cart_in, s_vault, "ride", func(): return cart_lever.on)
	p.road(s_entry, s_br_a_in)
	p.road(s_cart_in, s_br_a_in)
	p.road(s_br_a_in, s_br_a_out)
	p.road(s_br_a_out, s_gal_a)
	p.road(s_gal_a, s_gal_a_far)
	p.road(s_gal_a_far, s_gal_a_n)
	p.road(s_brine_w, s_gal_a_n, "swim")
	p.road(s_vault, s_brine_w, "swim")
	p.road(s_vault_e, s_vault, "swim")
	p.road(s_vault_w, s_vault, "swim")
	p.road(s_entry, s_br_b_in)
	p.road(s_cart_in, s_br_b_in)
	p.road(s_br_b_in, s_br_b_out)
	p.road(s_br_b_out, s_gal_b)

	p.done(true)

	Tasks.LooseProp.new().setup(root, origin + gal_a + Vector3(0, 0, -1.0), "dungeon_remastered/barrel_small", 0.8, 12.0)
	Tasks.LooseProp.new().setup(root, origin + Vector3(-3.0, y0, 12.0), "medieval_hexagon/crate_a_small", 0.8, 12.0)
	for sp in [Vector3(0, y0 + 0.2, -17.5), gal_a + Vector3(3.0, 0.2, 3.0), gal_b + Vector3(-4.0, 0.2, 4.0)]:
		Tasks.ShellPickup.new().setup(root, origin + sp, 5, callbacks.on_shell)

	_realm_npc(root, origin + Vector3(-3.5, y0, 15.5), 0.3, "ultimate_animated_characters/worker_male", "Foreman Oren",
		"Brine Deep's salt crystals are glowing! Pull the track lever to ride the minecart, free our canary, and flip the Brine-Shell Crab!", callbacks)

	# 3 Tasks
	var tasks := []
	# Task 1: Salt Minecart Vault Bell
	var bell_vault := Tasks.HandBell.new().setup(root, origin + Vector3(0, y0 + 0.35, -18.5), tag + "cart", "Salt Vault Bell", callbacks.on_bell, true)
	tasks.append({"id": tag + "cart", "zone": "salt_mine", "kind": "lever_bell", "title": "Pull the track lever and ride the Salt Minecart to the crystal vault", "lever": cart_lever, "bell": bell_vault})

	# Task 2: Free the Caged Mine-Canary
	var cage_pos := origin + gal_a + Vector3(0, 0, 2.5)
	var key_pos := origin + gal_a + Vector3(-fx * 4.5, 0.1, -4.0)
	var bell_can := Tasks.HandBell.new().setup(root, cage_pos + Vector3(0, 0.35, 1.8), tag + "canary", "Mine Canary Bell", callbacks.on_bell, false)
	var key_can := Tasks.CageKey.new().setup(root, key_pos, "canary key", func(): callbacks.on_hint.call("Got the Canary Key! Unlock the miner's birdcage."))
	var cage := Tasks.CagedBird.new().setup(root, cage_pos, "canary key", func(): bell_can.reveal(cage_pos + Vector3(0, 0.35, 1.8)))
	tasks.append({"id": tag + "canary", "zone": "salt_mine", "kind": "cage", "title": "Find the Canary Key in the crystal gallery and free the caged bird", "key": key_can, "cage": cage, "bell": bell_can})

	# Task 3: Brine-Shell Crab
	var bell_crab := Tasks.HandBell.new().setup(root, origin + gal_b + Vector3(0, 0.35, 0), tag + "crab", "Brine Crab Bell", callbacks.on_bell, false)
	var crab := Tasks.GiantCrab.new({"names": "Brine-Shell Crab", "tint": Color("#8ce0ff")})
	crab._zone_active_fn = active_fn
	crab.position = origin + gal_b + Vector3(0, 0.15, 0)
	root.add_child(crab)
	crab.defeated.connect(func(c): bell_crab.reveal(c.global_position + Vector3(0, 0.35, 0)))
	tasks.append({"id": tag + "crab", "zone": "salt_mine", "kind": "crab", "title": "Flip the Brine-Shell Crab on its back and defeat it", "crab": crab, "bell": bell_crab})

	return {"entry": origin + Vector3(0, y0 + 0.15, 16.5), "entry_spot": s_entry, "tasks": tasks}


# =================================================================================================
# 5. TIDEWHEEL FAIR — Coastal Fairground
# =================================================================================================
static func _build_fairground(root: Node3D, p: Place, r: RandomNumberGenerator, origin: Vector3, fx: float, callbacks: Dictionary, _active_fn: Callable) -> Dictionary:
	var tag := "fg_"
	var y0 := 2.4
	var y_hi := 6.6
	_add_water_sheet(root, p, origin, 120.0, 120.0, 0.0, "water")
	p.box(Vector3(0, -4.5, 0), Vector3(120.0, 0.6, 120.0), "sand")

	# Festive timber boardwalk midway + striped carnival arch & string bunting!
	_stilt_deck(p, Vector3(0, y0, 4.0), Vector3(44.0, 0.3, 30.0))
	p.stairs(Vector3(0.0, -0.5, 21.5), Vector3(0.0, y0, 18.8), 3.6, "old wood planks")
	p.railing([Vector3(-21.5, y0, 18.5), Vector3(-2.2, y0, 18.5)], "old wood planks", "planks", 0.9)
	p.railing([Vector3(2.2, y0, 18.5), Vector3(21.5, y0, 18.5)], "old wood planks", "planks", 0.9)
	# Overhead festive bunting garlands across the boardwalk
	for gz in [12.0, 5.0, -1.0]:
		p.beam(Vector3(-17.0, y0 + 4.4, gz), Vector3(17.0, y0 + 4.4, gz), 0.06, 0.06, "old wood planks")
		for gi in 9:
			var gx := lerpf(-15.0, 15.0, float(gi) / 8.0)
			p.box(Vector3(gx, y0 + 4.0, gz), Vector3(0.55, 0.45, 0.06), "fabric " + ("#d83832" if gi % 2 == 0 else "#f2c840"), 0.0, "", false)
	# Carnival booths, festive balloons & bunting lamps
	p.prop("fantasy_props_megakit/stall_empty", Vector3(fx * -14.0, y0, 10.0), 0.4 * fx, 2.6, "box")
	p.prop("fantasy_props_megakit/stall_cart_empty", Vector3(fx * 14.0, y0, 10.0), -0.4 * fx, 2.5, "box")
	p.prop("mixed_bag_1/umbrella_blue", Vector3(fx * -7.5, y0 + 1.0, 13.5), 0.3, 2.0, "none")
	p.prop("mixed_bag_1/umbrella_pink", Vector3(fx * 7.5, y0 + 1.0, 13.5), 1.4, 2.0, "none")
	for bi in 6:
		var bx := -17.0 + bi * 6.8
		p.prop("balloon/balloon_78b1016e" if bi % 2 == 0 else "balloon/dirty_balloon_f7fc5637", Vector3(bx, y0 + 2.8, -9.0), 0.0, 1.5, "none")
		p.lamp_post(Vector3(bx, y0, 14.0), 3.6, Color("#ffd480"), true)

	# High-Wire Tightrope Scaffolding & Big-Top Canopy Deck (y = 6.6)
	var scaf_a := Vector3(fx * -16.0, y_hi, -5.0)
	var scaf_b := Vector3(fx * 16.0, y_hi, -5.0)
	p.box(scaf_a - Vector3(0, y_hi - y0, 0), Vector3(6.5, y_hi - y0, 6.5), "old wood planks")
	p.box(scaf_b - Vector3(0, y_hi - y0, 0), Vector3(7.0, y_hi - y0, 7.0), "old wood planks")
	p.stairs(Vector3(fx * -16.0, y0, 4.2), Vector3(fx * -16.0, y_hi, -1.8), 2.8, "old wood planks", {"solid": false, "rail": "both"})
	_tightrope(p, Vector3(fx * -12.6, y_hi - 0.05, -5.0), Vector3(fx * 12.4, y_hi - 0.05, -5.0))
	# Giant Rotating Fair Wheel visually flanking the midway!
	Items.wheel(root, origin + Vector3(0, y0 + 5.8, -13.5), {"kind": "seats", "radius": 4.4, "speed": 0.55})

	# Spots & Roads
	var s_entry: String = p.spot(tag + "entry", Vector3(0, y0 + 0.08, 13.5), 2.0)
	var s_mid: String = p.spot(tag + "mid", Vector3(0, y0 + 0.08, 4.0), 2.4)
	var s_shoot: String = p.spot(tag + "shoot", Vector3(0, y0 + 0.08, -1.5), 2.0)
	var s_scaf_f: String = p.spot(tag + "scaf_f", Vector3(fx * -16.0, y0 + 0.08, 5.5), 1.8)
	var s_scaf_a: String = p.spot(tag + "scaf_a", scaf_a + Vector3(0, 0.08, 0), 2.0)
	var s_wire_m: String = p.spot(tag + "wire_m", Vector3(0, y_hi + 0.08, -5.0), 1.4)
	var s_scaf_b: String = p.spot(tag + "scaf_b", scaf_b + Vector3(0, 0.08, 0), 2.0)
	var s_mel_area: String = p.spot(tag + "mel_area", Vector3(fx * 14.0, y0 + 0.08, 4.0), 2.2)
	var s_scl_area: String = p.spot(tag + "scl_area", Vector3(fx * -12.0, y0 + 0.08, 10.5), 2.0)
	p.road(s_entry, s_mid)
	p.road(s_mid, s_shoot)
	p.road(s_mid, s_scaf_f)
	p.road(s_scaf_f, s_scaf_a)
	p.road(s_scaf_a, s_wire_m)
	p.road(s_wire_m, s_scaf_b)
	p.road(s_mid, s_mel_area)
	p.road(s_entry, s_scl_area)
	p.road(s_mid, s_scl_area)

	p.done(true)

	# Physics barrel pyramid around the Fairground Melon + patrolling Midway Goblin!
	for pi in 4:
		var bp := Vector3(fx * 14.0 + (pi - 1.5) * 1.1, y0, 2.2)
		Tasks.LooseProp.new().setup(root, origin + bp, "dungeon_remastered/barrel_small", 0.72, 7.0)
	Tasks.LooseProp.new().setup(root, origin + Vector3(0.8, y0, 8.2), "medieval_hexagon/crate_a_small", 0.72, 7.0)
	var fg_foe := Foe.new("goblin", {"hearts": 2.5 + 2.0 * Yard.hard, "sight": 10.0, "roam": 4.0, "names": "Midway Imp"})
	fg_foe.position = origin + Vector3(fx * 9.0, y0 + 0.1, 6.0)
	root.add_child(fg_foe)
	for sp in [Vector3(0, y_hi + 0.2, -5.0), Vector3(fx * 8.0, y0 + 0.2, 10.0), Vector3(fx * -8.0, y0 + 0.2, 10.0)]:
		Tasks.ShellPickup.new().setup(root, origin + sp, 5, callbacks.on_shell)

	_realm_npc(root, origin + Vector3(-3.2, y0, 12.5), 0.3, "ultimate_animated_characters/casual2_female", "Barker Pippa",
		"Step right up to Tidewheel Fair! Shoot 5 moving bullseyes at the Target Stand with ZR, cross the high tightrope, or weigh our prize melon!", callbacks)

	# 3 Tasks
	var tasks := []
	# Task 1: Win at the Target Stand!
	var stand_at := origin + Vector3(0, y0, -7.2)
	var bell_tgt := Tasks.HandBell.new().setup(root, origin + Vector3(0, y0 + 0.35, -1.2), tag + "target", "Target Stand Bell", callbacks.on_bell, false)
	var stand := Tasks.TargetStand.new().setup(root, stand_at, 0.0, 4 if Yard.hard < 0.4 else 5, func():
		bell_tgt.reveal(origin + Vector3(0, y0 + 0.35, -1.2))
	)
	tasks.append({"id": tag + "target", "zone": "fairground", "kind": "targets", "title": "Hit all moving bullseyes at the Target Stand with your slingshot (ZR)", "stand": stand, "bell": bell_tgt})

	# Task 2: High-Wire Tightrope Summit Bell
	var bell_wire := Tasks.HandBell.new().setup(root, origin + scaf_b + Vector3(0, 0.35, 0), tag + "wire", "High-Wire Bell", callbacks.on_bell, true)
	tasks.append({"id": tag + "wire", "zone": "fairground", "kind": "bell", "title": "Climb the fairground tower and walk the high tightrope to the bell", "bell": bell_wire})

	# Task 3: Fairground Prize Melon to Scales
	var mel_at := origin + Vector3(fx * 14.5, y0, 4.5)
	var scl_at := origin + Vector3(fx * -12.0, y0, 10.5)
	var melon := Tasks.FragileMelon.new().setup(root, mel_at, callbacks.on_melon_crack)
	var bell_mel := Tasks.HandBell.new().setup(root, scl_at + Vector3(0, 0.35, 1.5), tag + "melon", "Fair Prize Bell", callbacks.on_bell, false)
	var scales := Tasks.MarketScales.new().setup(root, scl_at, melon, func(): bell_mel.reveal(scl_at + Vector3(0, 0.3, 1.5)))
	tasks.append({"id": tag + "melon", "zone": "fairground", "kind": "melon", "title": "Carry the Fairground prize melon unbroken to the Prize Scales", "melon": melon, "scales": scales, "bell": bell_mel})

	return {"entry": origin + Vector3(0, y0 + 0.15, 13.5), "entry_spot": s_entry, "tasks": tasks}


# =================================================================================================
# 6. CALDERA INN — Volcano with a Hotel
# =================================================================================================
static func _build_volcano_hotel(root: Node3D, p: Place, r: RandomNumberGenerator, origin: Vector3, fx: float, callbacks: Dictionary, active_fn: Callable) -> Dictionary:
	var tag := "vh_"
	var y0 := 2.4
	var y_roof := 8.8
	_add_water_sheet(root, p, origin, 110.0, 110.0, -0.4, "lava")
	p.box(Vector3(0, -4.5, 0), Vector3(110.0, 0.6, 110.0), "burned ground")

	# Basalt Caldera Terrace & Grand Resort Hotel
	p.box(Vector3(0, -3.0, 8.0), Vector3(36.0, 3.0 + y0, 22.0), "rock cliff")
	p.box(Vector3(0, y0 - 0.05, 8.0), Vector3(35.8, 0.08, 21.8), "stone tiles", 0.0, "b")
	# Grand 2-storey Caldera Resort Hotel building with climbable exterior balconies & roof spire!
	var hot_c := Vector3(fx * -8.5, y0, 4.0)
	p.box(hot_c, Vector3(14.0, y_roof - y0, 11.0), "plaster #f2dcc0")
	p.box(Vector3(hot_c.x, y_roof - 0.06, hot_c.z), Vector3(14.4, 0.12, 11.4), "roof tiles *#a63828", 0.0, "b")
	# Exterior Hotel Staircase up to roof terrace + Thermal Updraft Vent!
	p.stairs(Vector3(hot_c.x + fx * 8.2, y0, 11.0), Vector3(hot_c.x + fx * 8.2, y_roof, 2.0), 2.6, "stone tiles", {"side": "plaster #f2dcc0", "rail": "both"})
	p.box(Vector3(hot_c.x + fx * 7.8, y_roof - 0.2, 1.5), Vector3(3.2, 0.3, 3.2), "stone tiles")
	# Glowing thermal vent beside the hotel
	p.zone("wind", Vector3(fx * 13.0, y0, 10.0), Vector3(4.0, 8.5, 4.0), {"push": Vector3(0, 14.0, 0)})
	p.prop("crystal/ruby_gemstone_crystals_8e371de0", Vector3(fx * 14.5, y0, 14.5), 0.3, 2.6, "box")
	p.prop("crystal/ruby_gemstone_crystals_8e371de0", Vector3(fx * -16.0, y0, 15.0), 1.4, 2.8, "box")

	# Far Basalt Island across glowing Lava Channel (reached by Moving Basalt Raft!)
	var lava_isle := Vector3(0, y0, -21.0)
	p.box(lava_isle - Vector3(0, 3.0 + y0, 0), Vector3(18.0, 3.0 + y0, 16.0), "rock cliff")
	p.box(lava_isle - Vector3(0, 0.05, 0), Vector3(17.8, 0.08, 15.8), "cobblestones", 0.0, "b")
	Items.platform(root, origin + Vector3(0, y0 - 0.1, -4.6), {
		"name": "basalt lava raft",
		"track": [Vector3.ZERO, Vector3(0, 0, -7.2)],
		"speed": 3.6,
		"wait": 1.6,
		"size": Vector3(3.8, 0.45, 3.8),
		"look": "stone",
	})

	# Spots & Roads
	var s_entry: String = p.spot(tag + "entry", Vector3(0, y0 + 0.08, 15.0), 2.0)
	var s_kitchen: String = p.spot(tag + "kitchen", Vector3(fx * 10.0, y0 + 0.08, 6.0), 2.4)
	var s_hot_f: String = p.spot(tag + "hot_f", Vector3(hot_c.x + fx * 8.2, y0 + 0.08, 12.0), 1.8)
	var s_hot_top: String = p.spot(tag + "hot_top", Vector3(hot_c.x, y_roof + 0.08, hot_c.z), 2.4)
	var s_raft_in: String = p.spot(tag + "raft_in", Vector3(0, y0 + 0.08, -2.0), 1.8)
	var s_isle: String = p.spot(tag + "isle", lava_isle + Vector3(0, 0.08, 0.0), 2.8)
	p.road(s_entry, s_kitchen)
	p.road(s_entry, s_hot_f)
	p.road(s_hot_f, s_hot_top)
	p.road(s_entry, s_raft_in)
	p.road(s_kitchen, s_raft_in)
	p.road(s_raft_in, s_isle, "ride")

	p.done(true)

	Tasks.LooseProp.new().setup(root, origin + Vector3(fx * 4.5, y0, 12.5), "dungeon_remastered/barrel_small", 0.78, 12.0)
	for sp in [Vector3(hot_c.x, y_roof + 0.25, hot_c.z + 3.0), Vector3(fx * 12.0, y0 + 0.2, 2.0), lava_isle + Vector3(5.0, 0.2, 4.0)]:
		Tasks.ShellPickup.new().setup(root, origin + sp, 5, callbacks.on_shell)

	_realm_npc(root, origin + Vector3(-3.2, y0, 14.2), 0.3, "ultimate_animated_characters/casual2_male", "Concierge Enzo",
		"Welcome to Caldera Inn! Climb the hotel spire, roast and serve our Lava-Spice Pot in the terrace kitchen, or ride the basalt raft to battle the Magma Crab!", callbacks)

	# 3 Tasks
	var tasks := []
	# Task 1: Climb Outside of the Hotel Spire
	var bell_spire := Tasks.HandBell.new().setup(root, origin + Vector3(hot_c.x, y_roof + 0.35, hot_c.z), tag + "spire", "Hotel Spire Bell", callbacks.on_bell, true)
	tasks.append({"id": tag + "spire", "zone": "volcano_hotel", "kind": "bell", "title": "Climb the exterior stairs to the Caldera Hotel rooftop bell", "bell": bell_spire})

	# Task 2: Volcano Terrace Kitchen Order (Open pantry -> Take spice pot -> Roast on Hearth -> Serve!)
	var pan_pos := origin + Vector3(fx * 13.5, y0, 3.0)
	var hearth_pos := origin + Vector3(fx * 9.5, y0, 3.0)
	var serve_pos := origin + Vector3(fx * 9.5, y0, 9.5)
	var spice_pot := Tasks.CarryItem.new().setup(root, pan_pos, "spice pot", "restaurant_bits/pot_a", 0.56, Color("#ff8838"))
	var pantry := Tasks.DrawerCabinet.new().setup(root, pan_pos, PI * 0.5 * fx, "Kitchen Pantry", spice_pot)
	var hearth := Tasks.VolcanoHearth.new().setup(root, hearth_pos, func(): callbacks.on_hint.call("Spice Pot roasted! Serve it on the Terrace Bell-Table!"))
	var bell_cook := Tasks.HandBell.new().setup(root, serve_pos + Vector3(0, 0.35, 1.6), tag + "cook", "Caldera Chef Bell", callbacks.on_bell, false)
	var serve_tbl := Tasks.ServeTable.new().setup(root, serve_pos, "spice pot", true, func(): bell_cook.reveal(serve_pos + Vector3(0, 0.35, 1.6)))
	tasks.append({"id": tag + "cook", "zone": "volcano_hotel", "kind": "cook", "title": "Open the Kitchen Pantry, roast the Spice Pot at the Hearth, and serve it", "pantry": pantry, "pot": spice_pot, "hearth": hearth, "table": serve_tbl, "bell": bell_cook})

	# Task 3: Lava Raft & Magma Crab
	var bell_crab := Tasks.HandBell.new().setup(root, origin + lava_isle + Vector3(0, 0.35, 0), tag + "crab", "Magma Crab Bell", callbacks.on_bell, false)
	var crab := Tasks.GiantCrab.new({"names": "Magma-Shell Crab", "tint": Color("#ff6230"), "burns": false})
	crab._zone_active_fn = active_fn
	crab.position = origin + lava_isle + Vector3(0, 0.15, 0)
	root.add_child(crab)
	crab.defeated.connect(func(c): bell_crab.reveal(c.global_position + Vector3(0, 0.35, 0)))
	tasks.append({"id": tag + "crab", "zone": "volcano_hotel", "kind": "crab", "title": "Cross the lava raft and flip the Magma Crab on its back", "crab": crab, "bell": bell_crab})

	return {"entry": origin + Vector3(0, y0 + 0.15, 15.0), "entry_spot": s_entry, "tasks": tasks}


# =================================================================================================
# 7. GLACIER SOUND — Iceberg
# =================================================================================================
static func _build_iceberg(root: Node3D, p: Place, r: RandomNumberGenerator, origin: Vector3, fx: float, callbacks: Dictionary, _active_fn: Callable) -> Dictionary:
	var tag := "ib_"
	var y0 := 2.0
	var y_hi := 7.2
	_add_water_sheet(root, p, origin, 120.0, 120.0, 0.0, "water")
	p.box(Vector3(0, -4.5, 0), Vector3(120.0, 0.6, 120.0), "rock cliff")

	# Main sculpted white-and-cyan Sea Iceberg shelves (with wide gentle ramp & deep water-escape stairs!)
	p.box(Vector3(0, -3.0, 10.0), Vector3(26.0, 3.0 + y0, 18.0), "snow")
	p.stairs(Vector3(16.2, -1.15, 10.0), Vector3(12.8, y0, 10.0), 3.4, "snow")
	p.stairs(Vector3(-16.2, -1.15, 10.0), Vector3(-12.8, y0, 10.0), 3.4, "snow")
	p.stairs(Vector3(fx * 5.0, -1.15, -2.2), Vector3(fx * 5.0, y0, 1.2), 3.8, "snow")
	# Upper glacier peak shelf with gentle 30° climb ramp from Main Shelf
	p.box(Vector3(fx * -14.0, -3.0, -8.0), Vector3(16.0, 3.0 + y_hi, 16.0), "snow")
	p.stairs(Vector3(fx * -10.0, y0, 6.5), Vector3(fx * -10.0, y_hi, -1.5), 4.2, "snow", {"side": "plaster #a8dcf0", "rail": "both", "rails": "snow", "kind": "wall"})
	# Slippery Ice Slide Chute descending from Upper Glacier to East Spire (with snow side-banks!)
	var chute_end := Vector3(fx * 16.0, y0 + 1.2, -10.0)
	p.box(chute_end - Vector3(0, 3.0 + y0 + 1.2, 0), Vector3(12.0, 3.0 + y0 + 1.2, 12.0), "snow")
	p.stairs(chute_end + Vector3(0, -y0 - 2.35, 9.2), chute_end + Vector3(0, 0.0, 5.8), 3.6, "snow")
	p.stairs(Vector3(fx * 10.0, y0 + 1.2, -10.0), Vector3(fx * -6.0, y_hi, -10.0), 4.4, "plaster #9adcf5", {"solid": true, "side": "snow", "rail": "both", "rails": "snow", "kind": "wall"})
	p.zone("ice", Vector3(fx * 2.0, y0 + 1.0, -10.0), Vector3(16.0, 7.0, 4.4))

	# Frozen Tall Ship & Penguin Colony Shelf
	p.prop("ship/pirate_ship_1_259aa716", Vector3(fx * -22.0, -0.4, 16.0), 0.55 * fx, 11.5, "box")
	p.prop("crystal/blue_crystals_2a7c720e", Vector3(fx * -19.0, y_hi, -13.0), 0.3, 3.6, "box")
	p.prop("crystal/magical_glowing_crystals_76f78731", Vector3(fx * 19.0, y0 + 1.2, -13.0), 0.8, 3.2, "box")
	p.prop("penguin/penguin_2c079bc4", Vector3(fx * 9.5, y0, 13.0), -0.6 * fx, 1.0, "none")
	p.prop("penguin/penguin_2c079bc4", Vector3(fx * 11.0, y0, 11.5), -0.3 * fx, 0.9, "none")

	# Drifting Ice-Floe Raft to Far Arctic Buoy Island!
	var far_floe := Vector3(0, y0 - 0.3, -27.0)
	p.box(far_floe - Vector3(0, 3.5, 0), Vector3(12.0, 3.5, 12.0), "snow")
	p.stairs(far_floe + Vector3(0, -y0 - 0.85, 8.8), far_floe + Vector3(0, 0.0, 5.8), 3.6, "snow")
	p.stairs(far_floe + Vector3(8.8, -y0 - 0.85, 0.0), far_floe + Vector3(5.8, 0.0, 0.0), 3.4, "snow")
	p.stairs(far_floe + Vector3(-8.8, -y0 - 0.85, 0.0), far_floe + Vector3(-5.8, 0.0, 0.0), 3.4, "snow")
	Items.platform(root, origin + Vector3(0, y0 - 0.4, -2.5), {
		"name": "drifting ice floe",
		"track": [Vector3.ZERO, Vector3(0, 0, -16.0)],
		"speed": 3.8,
		"wait": 1.6,
		"size": Vector3(3.8, 0.45, 3.8),
		"look": "cloud",
	})

	# Spots & Roads (explicit ramp foot/head + chute top + water recovery!)
	var s_entry: String = p.spot(tag + "entry", Vector3(0, y0 + 0.08, 13.5), 2.0)
	var s_mid: String = p.spot(tag + "mid", Vector3(0, y0 + 0.08, 6.5), 2.2)
	var s_peak_f: String = p.spot(tag + "peak_f", Vector3(fx * -10.0, y0 + 0.08, 7.2), 1.8)
	var s_peak_h: String = p.spot(tag + "peak_h", Vector3(fx * -10.0, y_hi + 0.08, -2.5), 1.8)
	var s_peak: String = p.spot(tag + "peak", Vector3(fx * -10.0, y_hi + 0.08, -10.0), 2.2)
	var s_chute_m: String = p.spot(tag + "chute_m", Vector3(fx * 2.0, (y_hi + y0 + 1.2) * 0.5 + 0.08, -10.0), 2.0)
	var s_chute: String = p.spot(tag + "chute", chute_end + Vector3(0, 0.08, 0), 2.2)
	var s_water_n: String = p.spot(tag + "water_n", Vector3(fx * 5.0, -0.25, -2.5), 2.5)
	var s_floe_in: String = p.spot(tag + "floe_in", Vector3(0, y0 + 0.08, 1.5), 1.8)
	var s_floe_far: String = p.spot(tag + "floe_far", far_floe + Vector3(0, 0.08, 0), 2.2)
	var s_peng: String = p.spot(tag + "peng", Vector3(fx * 9.5, y0 + 0.08, 10.0), 2.0)
	p.road(s_entry, s_mid)
	p.road(s_entry, s_peng)
	p.road(s_mid, s_peak_f)
	p.road(s_peak_f, s_peak_h)
	p.road(s_peak_h, s_peak)
	p.road(s_peak, s_chute_m)
	p.road(s_chute_m, s_chute)
	p.road(s_water_n, s_mid, "swim")
	p.road(s_water_n, s_chute, "swim")
	p.road(s_mid, s_floe_in)
	p.road(s_floe_in, s_floe_far, "ride")

	p.done(true)

	Tasks.LooseProp.new().setup(root, origin + Vector3(0.5, y0, 9.5), "medieval_hexagon/crate_a_small", 0.72, 7.0)
	var ib_foe := Foe.new("wasp", {"hearts": 2.0 + 2.0 * Yard.hard, "sight": 12.0, "roam": 5.0, "names": "Frost Wasp"})
	ib_foe.position = origin + Vector3(0.0, y0 + 1.4, -10.0)
	root.add_child(ib_foe)
	for sp in [Vector3(fx * 2.0, y0 + 4.5, -10.0), far_floe + Vector3(3.0, 0.2, 3.0), Vector3(fx * 8.0, y0 + 0.2, 6.0)]:
		Tasks.ShellPickup.new().setup(root, origin + sp, 5, callbacks.on_shell)

	_realm_npc(root, origin + Vector3(-3.0, y0, 12.5), 0.3, "ultimate_animated_characters/casual3_male", "Explorer Astrid",
		"Glacier Sound glitters in the cold! Slide down the ice chute, ride the drifting ice floe, or carry a warm brazier ember to thaw the Penguin's bell!", callbacks)

	# 3 Tasks
	var tasks := []
	# Task 1: Glacier Slide Chute Bell
	var bell_chute := Tasks.HandBell.new().setup(root, origin + chute_end + Vector3(0, 0.35, 0), tag + "chute", "Glacier Chute Bell", callbacks.on_bell, true)
	tasks.append({"id": tag + "chute", "zone": "iceberg", "kind": "bell", "title": "Climb the iceberg peak and dive-slide down the Glacier Chute to the bell", "bell": bell_chute})

	# Task 2: Drifting Ice-Floe Bell
	var bell_floe := Tasks.HandBell.new().setup(root, origin + far_floe + Vector3(0, 0.35, 0), tag + "floe", "Ice Floe Bell", callbacks.on_bell, true)
	tasks.append({"id": tag + "floe", "zone": "iceberg", "kind": "bell", "title": "Cross the arctic bay on the drifting ice floe for the Buoy Bell", "bell": bell_floe})

	# Task 3: Carry Brazier Ember to Thaw Penguin Bell
	var ember_pos := origin + Vector3(fx * -10.0, y0, 12.5)
	var thaw_pos := origin + Vector3(fx * 9.5, y0, 9.5)
	var ember := Tasks.CarryItem.new().setup(root, ember_pos, "brazier ember", "crystal/ruby_gemstone_crystals_8e371de0", 0.52, Color("#ff6820"))
	var bell_thaw := Tasks.HandBell.new().setup(root, thaw_pos + Vector3(0, 0.35, 1.6), tag + "thaw", "Penguin Thaw Bell", callbacks.on_bell, false)
	var thaw_tbl := Tasks.ServeTable.new().setup(root, thaw_pos, "brazier ember", false, func(): bell_thaw.reveal(thaw_pos + Vector3(0, 0.35, 1.6)))
	tasks.append({"id": tag + "thaw", "zone": "iceberg", "kind": "thaw", "title": "Carry a warm Brazier Ember across the ice to thaw the Penguin Bell", "ember": ember, "table": thaw_tbl, "bell": bell_thaw})

	return {"entry": origin + Vector3(0, y0 + 0.15, 13.5), "entry_spot": s_entry, "tasks": tasks}
