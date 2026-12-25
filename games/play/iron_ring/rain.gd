extends Node3D
## The tower has its own weather: whoever climbs it walks into the rain, and the light goes grey. Only looks.

var g: Node3D
var roof: Node3D
var much := 0.0
var _drops: MultiMeshInstance3D
var _m: ShaderMaterial
var _suns := []
var _rings: MultiMeshInstance3D
var _floor: ShaderMaterial
var _air: Environment
var _sky: ShaderMaterial
var _was := {}
var _clear := {}
var _shown := -1.0
var _flash := 0.0
var _next := 4.0

const STORM := {"top": Color("39414f"), "side": Color("76808b"), "cover": 1.0, "cloud_lit": Color("828d9a"), "cloud_dark": Color("2f3642"), "sun_glow": 0.05, "stars": 0.0}


func set_up(game: Node3D) -> void:
	g = game
	for o in g.world.rings:
		if o.place == "roof":
			roof = o
	if roof == null:
		return
	var s := Shader.new()
	s.code = """shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never, shadows_disabled;
uniform float much = 0.0;
varying float a;
void vertex() {
	vec4 q = INSTANCE_CUSTOM;
	vec3 mid = CAMERA_POSITION_WORLD;
	vec3 size = vec3(18.0, 12.0, 18.0);
	vec3 at = q.xyz * size + vec3(-TIME * 1.6, -TIME * (13.0 + 4.0 * q.w), 0.0);
	at = mod(at - mid + size * 0.5, size) + mid - size * 0.5;
	vec3 to = normalize(vec3(mid.x - at.x, 0.0, mid.z - at.z) + vec3(0.0001));
	vec3 side = normalize(cross(vec3(0.0, 1.0, 0.0), to));
	vec3 wp = at + side * VERTEX.x + vec3(0.12, 1.0, 0.0) * VERTEX.y;
	VERTEX = (VIEW_MATRIX * vec4(wp, 1.0)).xyz;
	float d = distance(at, mid);
	a = much * smoothstep(0.8, 2.0, d) * (1.0 - smoothstep(6.0, 9.0, d));
	POSITION = PROJECTION_MATRIX * vec4(VERTEX, 1.0);
}
void fragment() { ALBEDO = vec3(0.78, 0.85, 0.95); ALPHA = a * 0.34 * (1.0 - abs(UV.x - 0.5) * 2.0); }"""
	_m = ShaderMaterial.new()
	_m.shader = s
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_custom_data = true
	var quad := QuadMesh.new()
	quad.size = Vector2(0.018, 0.55)
	mm.mesh = quad
	mm.instance_count = 1400
	var q := RandomNumberGenerator.new()
	q.seed = 5
	for i in mm.instance_count:
		mm.set_instance_transform(i, Transform3D())
		mm.set_instance_custom_data(i, Color(q.randf(), q.randf(), q.randf(), q.randf()))
	_drops = MultiMeshInstance3D.new()
	_drops.multimesh = mm
	_drops.material_override = _m
	_drops.custom_aabb = AABB(Vector3.ONE * -400, Vector3.ONE * 800)
	_drops.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_drops.visible = false
	add_child(_drops)
	_splashes()
	for l in g.find_children("*", "DirectionalLight3D", true, false):
		_suns.append([l, l.light_energy])
	for e in g.find_children("*", "WorldEnvironment", true, false):
		_air = e.environment
		_was = {"fog_light_color": _air.fog_light_color, "fog_density": _air.fog_density}
		if _air.sky and _air.sky.sky_material is ShaderMaterial:
			_sky = _air.sky.sky_material
			for k in STORM:
				_clear[k] = _sky.get_shader_parameter(k)


func _splashes() -> void:
	var s := Shader.new()
	s.code = """shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never, shadows_disabled;
uniform float much = 0.0;
varying float life;
float h(float n) { return fract(sin(n) * 43758.5453); }
void vertex() {
	float t = TIME * 1.7 + INSTANCE_CUSTOM.w;
	float n = floor(t);
	life = fract(t);
	float k = float(INSTANCE_ID);
	vec2 at = vec2(h(n * 12.9 + k * 3.1), h(n * 7.7 + k * 5.3)) - 0.5;
	VERTEX.xz = VERTEX.xz * (0.25 + 0.75 * life) + at * INSTANCE_CUSTOM.xy * 40.0;
}
void fragment() {
	float d = length(UV * 2.0 - 1.0);
	float ring = smoothstep(0.55, 0.8, d) * (1.0 - smoothstep(0.8, 1.0, d));
	ALBEDO = vec3(0.85, 0.9, 1.0);
	ALPHA = ring * (1.0 - life) * 0.5 * much;
}"""
	_floor = ShaderMaterial.new()
	_floor.shader = s
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_custom_data = true
	var card := PlaneMesh.new()
	card.size = Vector2(0.17, 0.17)
	mm.mesh = card
	mm.instance_count = 260
	var q := RandomNumberGenerator.new()
	q.seed = 9
	for i in mm.instance_count:
		mm.set_instance_transform(i, roof.global_transform.translated_local(Vector3(0, 0.03, 0)))
		mm.set_instance_custom_data(i, Color(roof.half.x / 20.0, roof.half.y / 20.0, 0.0, q.randf()))
	_rings = MultiMeshInstance3D.new()
	_rings.multimesh = mm
	_rings.material_override = _floor
	_rings.custom_aabb = AABB(Vector3.ONE * -400, Vector3.ONE * 800)
	_rings.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_rings.visible = false
	add_child(_rings)


func _process(d: float) -> void:
	if roof == null or not is_instance_valid(Yard.me):
		return
	var far: float = Vector2(Yard.me.global_position.x - roof.global_position.x, Yard.me.global_position.z - roof.global_position.z).length()
	var to := 1.0 - smoothstep(9.0, 16.0, far)
	much = move_toward(much, to, 0.8 * d)
	_drops.visible = much > 0.01
	_rings.visible = much > 0.01
	if much > 0.9:  # now and then lightning far away
		_next -= d
		if _next <= 0.0:
			_next = 5.0 + fmod(Time.get_ticks_msec() * 0.00137, 6.0)
			_flash = 0.35
	if _flash > 0.0:
		_flash = maxf(0.0, _flash - d)
		_shown = -1.0
	if absf(much - _shown) < 0.004:
		return
	_shown = much
	_m.set_shader_parameter("much", much)
	_floor.set_shader_parameter("much", much)
	var bolt := (0.5 + 0.5 * sin(_flash * 70.0)) * _flash / 0.35
	for l in _suns:
		if is_instance_valid(l[0]):
			l[0].light_energy = l[1] * (1.0 - 0.72 * much) + 1.6 * bolt
	if _sky:
		for k in STORM:
			if _clear[k] != null:
				_sky.set_shader_parameter(k, lerp(_clear[k], STORM[k], much))
	if _air:
		_air.fog_light_color = _was.fog_light_color.lerp(Color("66707b"), 0.85 * much)
		_air.fog_density = _was.fog_density * (1.0 + 0.7 * much)
