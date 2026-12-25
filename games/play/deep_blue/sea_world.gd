extends RefCounted
## Procedural underwater terrain, biome themes, caustics seabed, surface ocean,
## kelp forest shader, ocean currents, looping Place.Rock sea caves, and surface dive boat.

const Place := preload("res://kit/place.gd")
const Props := preload("res://play/deep_blue/sea_props.gd")
const WATER_SHADER := preload("res://kit/place_water.gdshader")

const BIOMES := [
	{
		"name": "coral_reef",
		"style": "painted",
		"look_style": "painted",
		"shallow_fog": Color(0.10, 0.46, 0.62),
		"deep_fog": Color(0.015, 0.045, 0.095),
		"water_shallow": Color(0.14, 0.56, 0.58),
		"water_deep": Color(0.02, 0.16, 0.28),
		"sand_tint": Color(0.96, 0.90, 0.74),
		"rock_tint": Color(0.46, 0.52, 0.56),
		"kelp_tint": Color(0.18, 0.54, 0.30),
		"sun_col": Color(0.75, 0.96, 1.0),
		"boat": "boat/small_wooden_boat_b6d5e398",
	},
	{
		"name": "kelp_fjord",
		"style": "real",
		"look_style": "real",
		"shallow_fog": Color(0.07, 0.38, 0.44),
		"deep_fog": Color(0.012, 0.04, 0.065),
		"water_shallow": Color(0.08, 0.42, 0.38),
		"water_deep": Color(0.015, 0.12, 0.18),
		"sand_tint": Color(0.76, 0.76, 0.64),
		"rock_tint": Color(0.36, 0.42, 0.44),
		"kelp_tint": Color(0.22, 0.58, 0.24),
		"sun_col": Color(0.70, 0.95, 0.88),
		"boat": "boat/small_boat_64629529",
	},
	{
		"name": "volcanic_atoll",
		"style": "painted",
		"look_style": "real",
		"shallow_fog": Color(0.09, 0.32, 0.56),
		"deep_fog": Color(0.02, 0.025, 0.08),
		"water_shallow": Color(0.10, 0.38, 0.58),
		"water_deep": Color(0.02, 0.09, 0.24),
		"sand_tint": Color(0.56, 0.54, 0.58),
		"rock_tint": Color(0.30, 0.32, 0.40),
		"kelp_tint": Color(0.16, 0.46, 0.42),
		"sun_col": Color(0.76, 0.88, 1.0),
		"boat": "boat/boat_800cecaa",
	},
	{
		"name": "limestone_shallows",
		"style": "toon",
		"look_style": "cel",
		"shallow_fog": Color(0.14, 0.52, 0.70),
		"deep_fog": Color(0.02, 0.055, 0.11),
		"water_shallow": Color(0.16, 0.62, 0.68),
		"water_deep": Color(0.03, 0.18, 0.34),
		"sand_tint": Color(0.98, 0.94, 0.82),
		"rock_tint": Color(0.68, 0.68, 0.64),
		"kelp_tint": Color(0.20, 0.58, 0.34),
		"sun_col": Color(0.84, 0.97, 1.0),
		"boat": "pirate_kit/ship_small",
	},
]

const SEABED_SHADER_CODE := """
shader_type spatial;
uniform sampler2D sand_tex : source_color, filter_linear_mipmap, repeat_enable;
uniform sampler2D rock_tex : source_color, filter_linear_mipmap, repeat_enable;
uniform vec3 sand_tint : source_color = vec3(0.95, 0.9, 0.75);
uniform vec3 rock_tint : source_color = vec3(0.45, 0.5, 0.55);
uniform vec3 caustic_col : source_color = vec3(0.65, 0.95, 1.0);
varying vec3 wp;
varying vec3 wn;

float chash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float cnoise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(chash(i), chash(i + vec2(1, 0)), f.x), mix(chash(i + vec2(0, 1)), chash(i + vec2(1, 1)), f.x), f.y);
}
vec3 tri(sampler2D t, vec3 p, vec3 n, float s) {
	vec3 w = pow(abs(n), vec3(4.0));
	w /= max(w.x + w.y + w.z, 0.001);
	return texture(t, p.yz * s).rgb * w.x + texture(t, p.xz * s).rgb * w.y + texture(t, p.xy * s).rgb * w.z;
}

void vertex() {
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	wn = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	vec3 s_col = tri(sand_tex, wp, wn, 0.14) * sand_tint;
	vec3 r_col = tri(rock_tex, wp, wn, 0.11) * rock_tint;
	float flat_k = smoothstep(0.55, 0.88, wn.y) * smoothstep(-25.0, -14.0, wp.y);
	vec3 base = mix(r_col, s_col, flat_k);
	// Smooth organic sunlight caustics dancing across shallow horizontal seabeds
	float shallow_k = smoothstep(-16.5, -2.5, wp.y) * pow(max(wn.y, 0.0), 2.2);
	float t = TIME * 0.55;
	float c1 = cnoise(wp.xz * 0.36 + vec2(t * 0.65, t * 0.35));
	float c2 = cnoise(wp.xz * 0.54 - vec2(t * 0.45, -t * 0.55));
	float caust = smoothstep(0.52, 0.92, 1.0 - abs(c1 - c2) * 1.9) * shallow_k;
	ALBEDO = base + caustic_col * caust * 0.30;
	EMISSION = caustic_col * caust * 0.14;
	ROUGHNESS = mix(0.88, 0.94, flat_k);
}
"""

const KELP_SHADER_CODE := """
shader_type spatial;
render_mode cull_disabled;
uniform vec3 base_col : source_color = vec3(0.14, 0.45, 0.24);
uniform vec3 tip_col : source_color = vec3(0.32, 0.72, 0.34);
varying float h_uv;

void vertex() {
	h_uv = UV.y;
	vec3 wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	float sway = sin(TIME * 1.55 + wp.x * 0.32 + wp.z * 0.27 + h_uv * 2.4) * 0.55 * h_uv * h_uv;
	float sway2 = cos(TIME * 1.15 + wp.z * 0.41 + h_uv * 1.8) * 0.32 * h_uv * h_uv;
	VERTEX.x += sway;
	VERTEX.z += sway2;
}

void fragment() {
	ALBEDO = mix(base_col, tip_col, h_uv);
	ROUGHNESS = 0.65;
	BACKLIGHT = tip_col * 0.35;
}
"""

const WORLD_SIZE := 180.0
const GRID_STEP := 4.0

var biome := {}
var nx := 61
var nz := 61
var ys := PackedFloat32Array()
var noise := FastNoiseLite.new()

# Procedural landmark anchors (all world-space)
var boat_pos := Vector3.ZERO
var reef_pos := Vector3.ZERO
var kelp_pos := Vector3.ZERO
var cave_pos := Vector3.ZERO
var wreck_pos := Vector3.ZERO
var village_pos := Vector3.ZERO
var bell_pos := Vector3.ZERO
var gate_pos := Vector3.ZERO
var sanctuary_pos := Vector3.ZERO

var kelp_dir := Vector3.FORWARD
var cave_dir := Vector3.RIGHT
var wreck_dir := Vector3.BACK
var village_dir := Vector3.LEFT
var trench_dir := Vector3.FORWARD

var cave_data := {}
var currents := []  # [{center, dir, length, radius, speed}]
var seabed_mat: Material


func choose_layout(r: RandomNumberGenerator) -> void:
	biome = BIOMES[r.randi() % BIOMES.size()]
	noise.seed = r.randi() % 100000
	noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	noise.frequency = 0.028
	noise.fractal_octaves = 3

	# Shuffle 5 distinct compass sectors (72 deg apart + jitter) so every seed is a different map!
	var base_ang := r.randf() * TAU
	var slots := [0, 1, 2, 3, 4]
	for i in range(slots.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var tmp = slots[i]
		slots[i] = slots[j]
		slots[j] = tmp
	var angs := []
	for s in slots:
		angs.append(base_ang + float(s) * (TAU / 5.0) + r.randf_range(-0.14, 0.14))

	kelp_dir = Vector3(cos(angs[0]), 0, sin(angs[0]))
	cave_dir = Vector3(cos(angs[1]), 0, sin(angs[1]))
	wreck_dir = Vector3(cos(angs[2]), 0, sin(angs[2]))
	village_dir = Vector3(cos(angs[3]), 0, sin(angs[3]))
	trench_dir = Vector3(cos(angs[4]), 0, sin(angs[4]))

	boat_pos = Vector3(r.randf_range(-3.0, 3.0), 0.0, r.randf_range(-3.0, 3.0))
	var reef_ang: float = float(angs[0]) + r.randf_range(-0.4, 0.4)
	reef_pos = Vector3(cos(reef_ang) * 14.5, -7.2, sin(reef_ang) * 14.5)
	kelp_pos = kelp_dir * r.randf_range(26.0, 30.0)
	kelp_pos.y = -11.5
	cave_pos = cave_dir * r.randf_range(28.0, 32.0)
	cave_pos.y = -13.0
	wreck_pos = wreck_dir * r.randf_range(29.0, 33.0)
	wreck_pos.y = -16.5
	village_pos = village_dir * r.randf_range(28.0, 32.0)
	village_pos.y = -14.5
	bell_pos = trench_dir * 33.0
	bell_pos.y = -21.0
	gate_pos = trench_dir * 46.0
	gate_pos.y = -24.5
	sanctuary_pos = trench_dir * 63.0
	sanctuary_pos.y = -26.0

	_build_heightfield()


func _build_heightfield() -> void:
	nx = int(WORLD_SIZE / GRID_STEP) + 1
	nz = int(WORLD_SIZE / GRID_STEP) + 1
	ys.resize(nx * nz)
	var half := WORLD_SIZE * 0.5
	for j in nz:
		var z := float(j) * GRID_STEP - half
		for i in nx:
			var x := float(i) * GRID_STEP - half
			ys[j * nx + i] = _eval_height(x, z)


func _eval_height(x: float, z: float) -> float:
	var p2 := Vector2(x, z)
	var r_dist := p2.length()
	var n := noise.get_noise_2d(x, z) * 2.4 + noise.get_noise_2d(x * 2.3 + 40.0, z * 2.3 - 20.0) * 0.75
	# Base bowl: shallow reef shelf in center (-7.5m) sloping to -14m mid-ring
	var h := lerpf(-7.5, -14.2, smoothstep(10.0, 32.0, r_dist)) + n
	# Trench channel sloping smoothly down along trench_dir toward Bell -> Gate -> Sanctuary
	var td := Vector2(trench_dir.x, trench_dir.z)
	var along := p2.dot(td)
	var across := absf(p2.x * td.y - p2.y * td.x)
	if along > 14.0:
		var trench_w := smoothstep(22.0, 7.0, across)
		var trench_d := lerpf(-14.0, -26.5, smoothstep(16.0, 56.0, along))
		h = lerpf(h, trench_d + n * 0.35, trench_w)
	# Flatten key landmark pads smoothly
	h = _blend_pad(h, p2, Vector2(reef_pos.x, reef_pos.z), 7.0, 12.0, reef_pos.y)
	h = _blend_pad(h, p2, Vector2(kelp_pos.x, kelp_pos.z), 8.0, 14.0, kelp_pos.y)
	h = _blend_pad(h, p2, Vector2(cave_pos.x, cave_pos.z), 12.0, 18.0, cave_pos.y)
	h = _blend_pad(h, p2, Vector2(wreck_pos.x, wreck_pos.z), 13.0, 19.0, wreck_pos.y)
	h = _blend_pad(h, p2, Vector2(village_pos.x, village_pos.z), 12.0, 18.0, village_pos.y)
	h = _blend_pad(h, p2, Vector2(bell_pos.x, bell_pos.z), 7.5, 13.0, bell_pos.y)
	h = _blend_pad(h, p2, Vector2(gate_pos.x, gate_pos.z), 7.5, 12.5, gate_pos.y)
	h = _blend_pad(h, p2, Vector2(sanctuary_pos.x, sanctuary_pos.z), 15.5, 21.0, sanctuary_pos.y)
	# High enclosing outer seabed rim cliffs (except where sanctuary extends out to r=79)
	var d_sanc := p2.distance_to(Vector2(sanctuary_pos.x, sanctuary_pos.z))
	var outer_k := smoothstep(46.0, 62.0, r_dist) * smoothstep(17.5, 25.0, d_sanc)
	h = lerpf(h, -1.5 + n * 1.4, outer_k)
	# Sanctuary enclosing canyon walls behind & around the arena
	if d_sanc > 16.5 and along > 48.0:
		var wall_k := smoothstep(16.5, 23.0, d_sanc)
		h = maxf(h, lerpf(sanctuary_pos.y, -4.0, wall_k))
	return clampf(h, -28.0, -0.8)


func _blend_pad(h: float, p: Vector2, c: Vector2, r_in: float, r_out: float, target_y: float) -> float:
	var d := p.distance_to(c)
	if d >= r_out:
		return h
	var k := smoothstep(r_out, r_in, d)
	return lerpf(h, target_y, k)


func ground_y(x: float, z: float) -> float:
	var half := WORLD_SIZE * 0.5
	var u := clampf((x + half) / GRID_STEP, 0.0, float(nx - 1) - 0.001)
	var v := clampf((z + half) / GRID_STEP, 0.0, float(nz - 1) - 0.001)
	var i := int(u)
	var j := int(v)
	u -= float(i)
	v -= float(j)
	var a := ys[j * nx + i]
	var b := ys[j * nx + i + 1]
	var c := ys[(j + 1) * nx + i]
	var d := ys[(j + 1) * nx + i + 1]
	return lerpf(lerpf(a, b, u), lerpf(c, d, u), v)


func build_geometry(place: Node3D, parent: Node3D, r: RandomNumberGenerator) -> void:
	var seen := DisplayServer.get_name() != "headless"
	var vq := RandomNumberGenerator.new()
	vq.seed = r.randi()
	seabed_mat = _make_seabed_material(vq) if seen else null

	# 1. Seabed Mesh + Collision
	_build_seabed_node(parent, seen)
	# 2. Invisible outer world boundary walls (safety so diver stays in ocean basin)
	_build_world_bounds(parent)
	# 3. Ocean Water Volume Zone (layer 5, group "zone") + Shimmering Water Surface at y=0
	_build_water_and_surface(parent, seen)
	# 4. Kelp Woods (1 MultiMesh draw call, GPU sway shader!)
	if seen:
		_build_kelp_woods(parent, vq)
	# 5. Coral Reef, Rocks & Starfish Dressing (solid boulders unconditional; visual-only "none" props use vq & skip when headless!)
	_dress_reef_and_seabed(place, r, vq, seen)
	# 6. Ocean Currents (push zones + streaming visual bubbles)
	_build_currents(parent, r, seen)
	# 7. Looping Sea Caves (Place.Rock voxel cavern with 2 mouths + interior loop)
	_build_looping_caves(place, parent, r, vq, seen)


func _make_seabed_material(vq: RandomNumberGenerator) -> ShaderMaterial:
	var sand := Lib.surface("sand", vq, 3.0)
	var rock := Lib.surface("rock cliff", vq, 4.0)
	var m := ShaderMaterial.new()
	m.shader = Shader.new()
	m.shader.code = SEABED_SHADER_CODE
	if sand and sand.albedo_texture:
		m.set_shader_parameter("sand_tex", sand.albedo_texture)
	if rock and rock.albedo_texture:
		m.set_shader_parameter("rock_tex", rock.albedo_texture)
	m.set_shader_parameter("sand_tint", biome.sand_tint)
	m.set_shader_parameter("rock_tint", biome.rock_tint)
	m.set_shader_parameter("caustic_col", biome.sun_col)
	return m


func _build_seabed_node(parent: Node3D, seen: bool) -> void:
	var half := WORLD_SIZE * 0.5
	var verts := PackedVector3Array()
	verts.resize(nx * nz)
	for j in nz:
		for i in nx:
			verts[j * nx + i] = Vector3(float(i) * GRID_STEP - half, ys[j * nx + i], float(j) * GRID_STEP - half)
	var ix := PackedInt32Array()
	ix.resize((nx - 1) * (nz - 1) * 6)
	var ptr := 0
	for j in nz - 1:
		for i in nx - 1:
			var a := j * nx + i
			var b := a + 1
			var c := a + nx
			var d := c + 1
			ix[ptr] = a; ix[ptr + 1] = b; ix[ptr + 2] = c
			ix[ptr + 3] = b; ix[ptr + 4] = d; ix[ptr + 5] = c
			ptr += 6
	# Fast O(1) Jolt HeightMapShape3D collision matching heightfield vertices 1-to-1
	var hm := HeightMapShape3D.new()
	hm.map_width = nx
	hm.map_depth = nz
	hm.map_data = ys
	var body := StaticBody3D.new()
	body.name = "Seabed"
	body.collision_layer = 1
	var cs := CollisionShape3D.new()
	cs.shape = hm
	cs.scale = Vector3(GRID_STEP, 1.0, GRID_STEP)
	body.add_child(cs)
	parent.add_child(body)
	if not seen:
		return
	var norms := PackedVector3Array()
	norms.resize(verts.size())
	for k in range(0, ix.size(), 3):
		var v0 := verts[ix[k]]
		var v1 := verts[ix[k + 1]]
		var v2 := verts[ix[k + 2]]
		var n := (v2 - v0).cross(v1 - v0)
		norms[ix[k]] += n
		norms[ix[k + 1]] += n
		norms[ix[k + 2]] += n
	for k in norms.size():
		norms[k] = norms[k].normalized() if norms[k].length_squared() > 1e-6 else Vector3.UP
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_NORMAL] = norms
	arr[Mesh.ARRAY_INDEX] = ix
	var am := ArrayMesh.new()
	am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	am.surface_set_material(0, seabed_mat)
	var mi := MeshInstance3D.new()
	mi.mesh = am
	body.add_child(mi)


func _build_world_bounds(parent: Node3D) -> void:
	var body := StaticBody3D.new()
	body.name = "OceanBounds"
	body.collision_layer = 1
	var half := WORLD_SIZE * 0.48
	var walls := [
		[Vector3(half, -15, 0), Vector3(2, 40, WORLD_SIZE)],
		[Vector3(-half, -15, 0), Vector3(2, 40, WORLD_SIZE)],
		[Vector3(0, -15, half), Vector3(WORLD_SIZE, 40, 2)],
		[Vector3(0, -15, -half), Vector3(WORLD_SIZE, 40, 2)],
	]
	for w in walls:
		var cs := CollisionShape3D.new()
		var b := BoxShape3D.new()
		b.size = w[1]
		cs.shape = b
		cs.position = w[0]
		body.add_child(cs)
	parent.add_child(body)


func _build_water_and_surface(parent: Node3D, seen: bool) -> void:
	# Water volume Area3D (layer 5 = 16, group "zone")
	var area := Area3D.new()
	area.name = "OceanWater"
	area.collision_layer = 16
	area.collision_mask = 0
	area.add_to_group("zone")
	area.set_meta("kind", "water")
	area.set_meta("top", 0.0)
	var cs := CollisionShape3D.new()
	var bx := BoxShape3D.new()
	bx.size = Vector3(WORLD_SIZE + 20.0, 56.0, WORLD_SIZE + 20.0)
	cs.shape = bx
	cs.position = Vector3(0, -28.0, 0)
	area.add_child(cs)
	parent.add_child(area)
	if not seen:
		return
	var surf := MeshInstance3D.new()
	surf.name = "WaterSurface"
	var pm := PlaneMesh.new()
	pm.size = Vector2(240.0, 240.0)
	pm.subdivide_width = 40
	pm.subdivide_depth = 40
	surf.mesh = pm
	surf.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var wm := ShaderMaterial.new()
	wm.shader = WATER_SHADER
	wm.set_shader_parameter("shallow", biome.water_shallow)
	wm.set_shader_parameter("deep", biome.water_deep)
	wm.set_shader_parameter("clear", 12.0)
	wm.set_shader_parameter("waves", 0.55)
	wm.set_shader_parameter("foam", 0.45)
	surf.material_override = wm
	parent.add_child(surf)


func _build_kelp_woods(parent: Node3D, vq: RandomNumberGenerator) -> void:
	# Build one curved kelp stalk mesh (6 vertical segments, crossed ribbons -> full 3D look)
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var segs := 6
	for plane_i in 2:
		var ang := float(plane_i) * PI * 0.5
		var side := Vector3(cos(ang), 0, sin(ang))
		for s in segs:
			var t0 := float(s) / float(segs)
			var t1 := float(s + 1) / float(segs)
			var w0 := lerpf(0.24, 0.06, t0) * (1.0 + 0.35 * sin(t0 * PI * 3.0))
			var w1 := lerpf(0.24, 0.06, t1) * (1.0 + 0.35 * sin(t1 * PI * 3.0))
			var o0 := side * sin(t0 * 3.2) * 0.14
			var o1 := side * sin(t1 * 3.2) * 0.14
			var a := Vector3(0, t0, 0) + o0 - side * w0
			var b := Vector3(0, t0, 0) + o0 + side * w0
			var c := Vector3(0, t1, 0) + o1 + side * w1
			var d := Vector3(0, t1, 0) + o1 - side * w1
			st.set_uv(Vector2(0, t0)); st.add_vertex(a)
			st.set_uv(Vector2(1, t0)); st.add_vertex(b)
			st.set_uv(Vector2(1, t1)); st.add_vertex(c)
			st.set_uv(Vector2(0, t0)); st.add_vertex(a)
			st.set_uv(Vector2(1, t1)); st.add_vertex(c)
			st.set_uv(Vector2(0, t1)); st.add_vertex(d)
	st.generate_normals()
	var kelp_mesh := st.commit()
	var kmat := ShaderMaterial.new()
	kmat.shader = Shader.new()
	kmat.shader.code = KELP_SHADER_CODE
	var kc: Color = biome.kelp_tint
	kmat.set_shader_parameter("base_col", kc * 0.65)
	kmat.set_shader_parameter("tip_col", kc.lightened(0.28))

	var transforms := []
	# Dense grove around kelp_pos (leaving central clearings so diver weaves through tall stalks!)
	for i in 260:
		var ang := vq.randf() * TAU
		var rad := vq.randf_range(3.5, 17.5)
		var x := kelp_pos.x + cos(ang) * rad
		var z := kelp_pos.z + sin(ang) * rad
		var gy := ground_y(x, z)
		if gy > -3.5:
			continue
		var h := minf(-gy - 1.4, vq.randf_range(4.5, 9.5))
		var b := Basis(Vector3.UP, vq.randf() * TAU).scaled(Vector3(vq.randf_range(0.9, 1.5), h, vq.randf_range(0.9, 1.5)))
		transforms.append(Transform3D(b, Vector3(x, gy - 0.15, z)))
	# Secondary clusters around reef & village outskirts
	var extras := [reef_pos, village_pos, (kelp_pos + wreck_pos) * 0.5]
	for ec in extras:
		for i in 45:
			var ang := vq.randf() * TAU
			var rad := vq.randf_range(7.0, 15.0)
			var x: float = ec.x + cos(ang) * rad
			var z: float = ec.z + sin(ang) * rad
			var gy := ground_y(x, z)
			if gy > -4.0 or gy < -20.0:
				continue
			var h := minf(-gy - 1.8, vq.randf_range(3.0, 6.5))
			var b := Basis(Vector3.UP, vq.randf() * TAU).scaled(Vector3(1.1, h, 1.1))
			transforms.append(Transform3D(b, Vector3(x, gy - 0.15, z)))

	var mmi := MultiMeshInstance3D.new()
	mmi.name = "KelpForest"
	mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = kelp_mesh
	mm.instance_count = transforms.size()
	for idx in transforms.size():
		mm.set_instance_transform(idx, transforms[idx])
	mmi.multimesh = mm
	mmi.material_override = kmat
	parent.add_child(mmi)


func _dress_reef_and_seabed(place: Node3D, r: RandomNumberGenerator, vq: RandomNumberGenerator, seen: bool) -> void:
	# Solid rocky seabed outcrops & boulders (unconditional, uses gameplay r so collision matches 100%!)
	var rocks := ["pirate_kit/environment_rock_1", "pirate_kit/environment_rock_2"]
	var rock_sizes := [1.8, 2.6, 3.4]
	var avoid := [reef_pos, kelp_pos, cave_pos, wreck_pos, village_pos, bell_pos, gate_pos, sanctuary_pos]
	for i in 44:
		var ang := r.randf() * TAU
		var rad := r.randf_range(9.0, 48.0)
		var x := cos(ang) * rad
		var z := sin(ang) * rad
		var p2 := Vector2(x, z)
		var ok := true
		for av in avoid:
			if p2.distance_to(Vector2(av.x, av.z)) < 11.5:
				ok = false
				break
		if not ok:
			continue
		var gy := ground_y(x, z)
		place.prop([rocks[r.randi() % rocks.size()]], Vector3(x, gy - 0.3, z), r.randf() * TAU, rock_sizes[r.randi() % rock_sizes.size()], "box")

	# Purely decorative non-solid reef dressing (uses dedicated visual vq, skipped when headless for blazing start-up!)
	if not seen:
		return
	var saved_r: RandomNumberGenerator = place.r
	place.r = vq
	var tall_corals := ["coral/coral_3f051742", "coral/coral_6987bd1a", "coral/coral_c26e4785"]
	var flat_coral := "coral/low_poly_red_coral_2135043d"
	var stars := ["starfish/starfish_10d31cb0", "starfish/starfish_6b5629bc"]
	var crystals := ["crystal/blue_crystals_2a7c720e", "crystal/magical_glowing_crystals_76f78731"]

	# Coral reef archway landmark framing Relic #1
	place.prop(["stone_arch/stone_arch_e9d3c7d0"], Vector3(reef_pos.x, ground_y(reef_pos.x, reef_pos.z) - 0.3, reef_pos.z), vq.randf() * TAU, 5.2, "none")

	var flat_sizes := [0.30, 0.42, 0.52]
	var tall_sizes := [0.95, 1.35, 1.85]
	for i in 95:
		var ang := vq.randf() * TAU
		var rad := vq.randf_range(3.5, 24.5)
		var x := cos(ang) * rad
		var z := sin(ang) * rad
		if Vector2(x, z).distance_to(Vector2(reef_pos.x, reef_pos.z)) < 2.8:
			continue
		var gy := ground_y(x, z)
		if gy < -16.5:
			continue
		if i % 4 == 0:
			var fh: float = flat_sizes[vq.randi() % flat_sizes.size()]
			place.prop([flat_coral], Vector3(x, gy - 0.05, z), vq.randf() * TAU, fh, "none")
		else:
			var cid: String = tall_corals[vq.randi() % tall_corals.size()]
			var th: float = tall_sizes[vq.randi() % tall_sizes.size()]
			place.prop([cid], Vector3(x, gy - 0.08, z), vq.randf() * TAU, th, "none")

	var star_sizes := [0.18, 0.26]
	for i in 30:
		var ang := vq.randf() * TAU
		var rad := vq.randf_range(4.0, 22.0)
		var x := cos(ang) * rad
		var z := sin(ang) * rad
		var gy := ground_y(x, z)
		place.prop([stars[i % stars.size()]], Vector3(x, gy + 0.02, z), vq.randf() * TAU, star_sizes[i % 2], "none")

	var crys_sizes := [1.3, 1.9]
	var side_v := Vector3(-trench_dir.z, 0, trench_dir.x)
	for step_i in 10:
		var dist := 21.0 + float(step_i) * 3.2
		for sgn in [-1.0, 1.0]:
			var pt: Vector3 = trench_dir * dist + side_v * (sgn * vq.randf_range(6.0, 10.0))
			pt.y = ground_y(pt.x, pt.z) - 0.15
			place.prop([crystals[(step_i + (0 if sgn > 0 else 1)) % crystals.size()]], pt, vq.randf() * TAU, crys_sizes[step_i % 2], "none")
	place.r = saved_r


func _build_currents(parent: Node3D, r: RandomNumberGenerator, seen: bool) -> void:
	# Current 1: Sweeping through Kelp Woods canyon
	var k_side := Vector3(-kelp_dir.z, 0, kelp_dir.x)
	var c1_center := Vector3(kelp_pos.x, kelp_pos.y + 3.0, kelp_pos.z) + k_side * 4.5
	var c1_dir := (wreck_pos - kelp_pos)
	c1_dir.y = 0.0
	c1_dir = c1_dir.normalized()
	_add_current(parent, c1_center, c1_dir, 16.0, 3.8, lerpf(3.4, 5.2, Yard.hard), seen)

	# Current 2: Cross-current near the Deep Trench rim
	var t_side := Vector3(-trench_dir.z, 0, trench_dir.x)
	var c2_center := trench_dir * 24.0
	c2_center.y = ground_y(c2_center.x, c2_center.z) + 3.2
	_add_current(parent, c2_center, t_side * (1.0 if r.randf() < 0.5 else -1.0), 15.0, 3.5, lerpf(3.0, 4.8, Yard.hard), seen)


func _add_current(parent: Node3D, center: Vector3, dir: Vector3, length: float, radius: float, spd: float, seen: bool) -> void:
	var n_dir := dir.normalized()
	var yaw := atan2(-n_dir.x, -n_dir.z)
	var area := Area3D.new()
	area.collision_layer = 16
	area.collision_mask = 0
	area.position = center
	area.rotation.y = yaw
	area.add_to_group("zone")
	area.set_meta("kind", "wind")
	area.set_meta("push", n_dir * spd)
	var cs := CollisionShape3D.new()
	var bx := BoxShape3D.new()
	bx.size = Vector3(radius * 2.0, radius * 1.6, length)
	cs.shape = bx
	area.add_child(cs)
	parent.add_child(area)
	currents.append({"center": center, "dir": n_dir, "length": length, "radius": radius, "speed": spd})
	if not seen:
		return
	# Animated translucent flow ribbons so the diver immediately sees the current direction!
	var vis := CurrentVisual.new(n_dir, length, radius, spd)
	vis.position = center
	vis.rotation.y = yaw
	parent.add_child(vis)


class CurrentVisual extends Node3D:
	var _streaks := []
	var _len := 14.0
	var _spd := 4.0

	func _init(_dir: Vector3, length: float, radius: float, spd: float) -> void:
		_len = length
		_spd = spd
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.65, 0.94, 1.0, 0.32)
		mat.emission_enabled = true
		mat.emission = Color(0.45, 0.88, 1.0)
		mat.emission_energy_multiplier = 1.4
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		var cyl := CylinderMesh.new()
		cyl.top_radius = 0.04
		cyl.bottom_radius = 0.07
		cyl.height = 2.6
		cyl.radial_segments = 6
		for i in 12:
			var m := MeshInstance3D.new()
			m.mesh = cyl
			m.rotation.x = PI * 0.5
			m.material_override = mat
			m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			var a := float(i) * 2.399
			var r_off := radius * 0.65 * sqrt(float(i + 1) / 12.0)
			var z_off := (float(i) / 12.0 - 0.5) * length
			m.position = Vector3(cos(a) * r_off, sin(a) * r_off * 0.65, z_off)
			add_child(m)
			_streaks.append(m)

	func _process(d: float) -> void:
		var half := _len * 0.5
		for m in _streaks:
			m.position.z -= _spd * 1.45 * d
			if m.position.z < -half:
				m.position.z += _len


func _build_looping_caves(place: Node3D, parent: Node3D, r: RandomNumberGenerator, _vq: RandomNumberGenerator, seen: bool) -> void:
	# Hollowed rocky headland with 2 open mouths & a true interior loop (North open + South cuttable shortcut)
	var base_y := cave_pos.y
	var yaw := atan2(-cave_dir.x, -cave_dir.z) + r.randf_range(-0.35, 0.35)
	var xf := Transform3D(Basis(Vector3.UP, yaw), Vector3(cave_pos.x, base_y, cave_pos.z))
	place.frame = xf
	var rock := Place.Rock.new(place, Vector3(-16.5, -1.5, -16.5), Vector3(16.5, 11.5, 16.5), 2.0)

	# Sculpt natural underwater rocky headland dome in voxel field (positive = rock, negative = open water)
	for k in rock.sz:
		for j in rock.sy:
			var id := (k * rock.sy + j) * rock.sx
			for i in rock.sx:
				var q: Vector3 = rock.a + Vector3(i, j, k) * rock.step
				var dome := Vector3(q.x / 14.2, (q.y - 0.5) / 9.2, q.z / 14.2).length() - 1.0
				var crag := rock.g.get_noise_3dv(q * 0.9) * 0.22
				# Solid inside dome (positive), water outside (negative); always solid floor under y=0
				var val := -(dome + crag) * 8.0
				if q.y < 0.1:
					val = maxf(val, 2.5)
				rock.f[id] = val
				id += 1

	# Local coordinates of the looping cave graph (floor at y=0.6..2.0 inside rock)
	var mouth_a := Vector3(0.0, 0.8, 15.0)       # faces inward toward center/reef
	var entry_grotto := Vector3(0.0, 1.0, 7.2)
	var loop_north := Vector3(-6.2, 1.4, 0.0)    # open loop branch (Moray + Air Pocket)
	var loop_south := Vector3(6.2, 1.4, 0.0)     # cuttable shortcut loop branch!
	var inner_chamber := Vector3(0.0, 1.0, -6.5) # Crystal Chamber with Relic #2 + Air Pocket
	var mouth_b := Vector3(-12.5, 0.8, -10.5)    # second exit mouth!

	rock.room(entry_grotto, 4.2, 5.2)
	rock.room(inner_chamber, 4.8, 5.8)
	rock.room(loop_north, 3.6, 4.8)
	rock.room(loop_south, 3.4, 4.5)
	rock.tunnel([mouth_a + Vector3(0, 0, 2.5), mouth_a, entry_grotto], 3.1)
	rock.tunnel([entry_grotto, loop_north, inner_chamber], 2.9)
	rock.tunnel([entry_grotto, loop_south, inner_chamber], 2.8)
	rock.tunnel([inner_chamber, mouth_b, mouth_b + Vector3(-3.0, 0, -2.5)], 3.1)

	var vq := RandomNumberGenerator.new()
	vq.seed = r.randi()
	var cave_mat: Material = seabed_mat if seabed_mat else Lib.surface("rock cliff", vq, 3.5)
	rock.raise(cave_mat)
	place.frame = Transform3D()

	# Convert key cave locations to world space
	var to_w := func(v: Vector3) -> Vector3: return xf * v
	var w_mouth_a: Vector3 = to_w.call(mouth_a + Vector3(0, 1.2, 2.2))
	var w_entry: Vector3 = to_w.call(entry_grotto + Vector3(0, 1.2, 0))
	var w_north: Vector3 = to_w.call(loop_north + Vector3(0, 1.2, 0))
	var w_south: Vector3 = to_w.call(loop_south + Vector3(0, 1.2, 0))
	var w_inner: Vector3 = to_w.call(inner_chamber + Vector3(0, 1.0, 0))
	var w_mouth_b: Vector3 = to_w.call(mouth_b + Vector3(-1.5, 1.2, -1.2))

	# Cuttable chain/grate shortcut across South Loop Tunnel!
	var south_yaw := atan2(-(w_inner - w_entry).x, -(w_inner - w_entry).z)
	var shortcut := Props.CuttableBarrier.new(to_w.call(loop_south + Vector3(0, 0.2, 0)), south_yaw, "grate", 3.6, 3.4, true)
	parent.add_child(shortcut)

	# Glowing crystals inside Inner Crystal Chamber (visual-only non-solid props; safe to place when seen because they use exact IDs without touching r!)
	if seen:
		var saved_r: RandomNumberGenerator = place.r
		place.r = _vq
		var c_ids := ["crystal/blue_crystals_2a7c720e", "crystal/magical_glowing_crystals_76f78731"]
		for k in 6:
			var ca := float(k) * TAU / 6.0
			var cp: Vector3 = to_w.call(inner_chamber + Vector3(cos(ca) * 3.6, 0.1, sin(ca) * 3.6))
			place.prop([c_ids[k % c_ids.size()]], cp, ca, 1.45, "none")
		place.r = saved_r
		var c_light := OmniLight3D.new()
		c_light.light_color = Color(0.35, 0.85, 1.0)
		c_light.light_energy = 3.2
		c_light.omni_range = 15.0
		c_light.position = w_inner + Vector3(0, 2.4, 0)
		parent.add_child(c_light)

	var air_north := Props.AirPocket.new(to_w.call(loop_north + Vector3(0, 2.7, 0)), 2.8)
	var air_inner := Props.AirPocket.new(to_w.call(inner_chamber + Vector3(0, 3.2, 0)), 3.0)
	parent.add_child(air_north)
	parent.add_child(air_inner)

	# Moray hole embedded in outer wall of North Loop
	var moray_pos: Vector3 = to_w.call(loop_north + Vector3(-2.6, 0.8, 0.0))
	var moray_dir: Vector3 = (w_north - moray_pos).normalized()

	cave_data = {
		"mouth_a": w_mouth_a,
		"entry": w_entry,
		"north": w_north,
		"south": w_south,
		"inner": w_inner,
		"mouth_b": w_mouth_b,
		"shortcut": shortcut,
		"moray_pos": moray_pos,
		"moray_dir": moray_dir,
		"air_north": air_north.position,
		"air_inner": air_inner.position,
	}


func build_dive_boat(parent: Node3D, r: RandomNumberGenerator, on_talk: Callable) -> Node3D:
	var seen := DisplayServer.get_name() != "headless"
	var boat_root := DiveBoat.new(boat_pos, biome.boat, on_talk, r.randi())
	parent.add_child(boat_root)
	if seen:
		# Mooring buoy floating nearby
		var buoy := Lib.make("vehicles_transport/ocean_buoy", 2.8)
		buoy.position = boat_pos + Vector3(6.2, -0.7, -3.5)
		parent.add_child(buoy)
		# Seabed anchor right below the boat connected by a chain
		var gy := ground_y(boat_pos.x + 2.0, boat_pos.z + 1.0)
		var anc := Lib.make("anchor/old_anchor_826db133", 1.7)
		anc.position = Vector3(boat_pos.x + 2.0, gy + 0.1, boat_pos.z + 1.0)
		anc.rotation.z = 0.25
		parent.add_child(anc)
		var chain := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.045
		cm.bottom_radius = 0.045
		cm.height = maxf(2.0, -gy)
		chain.mesh = cm
		var cmat := StandardMaterial3D.new()
		cmat.albedo_color = Color(0.24, 0.24, 0.26)
		cmat.metallic = 0.7
		cmat.roughness = 0.55
		chain.material_override = cmat
		chain.position = Vector3(boat_pos.x + 2.0, gy * 0.5, boat_pos.z + 1.0)
		parent.add_child(chain)
	return boat_root


class DiveBoat extends Node3D:
	var reach := 4.4
	var _on_talk: Callable
	var _hull: Node3D
	var _skipper: Node3D
	var _t := 0.0
	var _boat_id := ""
	var _seed := 1

	func _init(at: Vector3, boat_id: String, cb: Callable, seed_val: int) -> void:
		position = at
		_boat_id = boat_id
		_on_talk = cb
		_seed = seed_val

	func _ready() -> void:
		add_to_group("use")
		add_to_group("usable")
		Yard.thing(self, "dive boat", {"good": true, "use": true, "size": Vector3(3.4, 2.5, 5.4)})
		if DisplayServer.get_name() == "headless":
			return
		_hull = Node3D.new()
		add_child(_hull)
		var b_tall := 2.4 if _boat_id.contains("800cecaa") else 1.55
		var b := Lib.make(_boat_id, b_tall)
		b.position.y = -0.45
		_hull.add_child(b)
		# Floating wooden dive platform beside boat
		var plat := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(1.8, 0.22, 2.8)
		plat.mesh = bm
		var vq := RandomNumberGenerator.new(); vq.seed = _seed
		plat.material_override = Lib.surface("planks", vq, 2.0)
		plat.position = Vector3(-2.1, -0.05, 0.0)
		_hull.add_child(plat)
		# Boat Skipper NPC standing aboard
		_skipper = Lib.make("pirate_kit/characters_captain_barbarossa", 1.72)
		_skipper.position = Vector3(0.0, 0.45, 0.3)
		_skipper.rotation.y = -PI * 0.5
		_hull.add_child(_skipper)
		Lib.play(_skipper, "wave")
		# Warm boat lantern visible from below & above
		var lamp := OmniLight3D.new()
		lamp.light_color = Color(1.0, 0.88, 0.58)
		lamp.light_energy = 2.6
		lamp.omni_range = 14.0
		lamp.position = Vector3(-1.2, 2.1, 0.0)
		_hull.add_child(lamp)

	func hint() -> String:
		return "Talk to Skipper (Upgrades & Air)"

	func use(by: Node = null) -> bool:
		if _on_talk.is_valid():
			_on_talk.call(by)
			return true
		return false

	func _process(d: float) -> void:
		if not _hull:
			return
		_t += d
		_hull.position.y = 0.14 * sin(_t * 1.4)
		_hull.rotation.z = 0.045 * sin(_t * 1.15)
		_hull.rotation.x = 0.025 * cos(_t * 0.9)
