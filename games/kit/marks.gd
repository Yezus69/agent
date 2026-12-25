extends Node3D
## MARKS: everything one sees of a fight and that decides nothing. Sparks, dust, smoke, flames, rings, marks on the ground that
## warn of a blow, a glow or a white flash over a creature, signs above heads, small health bars.
##
## Nothing here ever uses randf() (so a game with pictures and its twin without stay the same) and without pictures every call
## does nothing and returns null, at no cost. Do the same in your own effects: Godot's particle nodes draw from randf() when they
## are made, so never make one only when there are pictures. Use these bursts instead.
##
##     const Marks := preload("res://kit/marks.gd")
##     Marks.burst(self, at, "sparks")                      # sparks blood dust smoke stars magic leaves splash; a fourth thing: how big (1.0)
##     Marks.burst(self, at, "magic", 1.5, Color.CYAN)      # in another colour
##     Marks.wave(self, at, 6.0, 0.6)                       # a ring running outwards over the ground, 6 m far in 0.6 s
##     Marks.say(foe, "!", 2.0)                            # a sign above a head, 2 m up, gone after 0.9 s
##     Marks.dizzy(foe, 2.0, 1.5)                           # little stars circling 2 m up for 1.5 s
##     Marks.flash(model)                                   # white for a moment: it was hit
##     Marks.glow(model, Color(1, 0.5, 0.1), 0.6)           # a coloured glow that stays until glow(model, Color(), 0)
##     var m := Marks.ground(self, "circle", at, 0.0, 2.5)  # a warning on the ground: circle (radius), cone (reach, degrees), lane (length, width)
##     if m: m.fill = 0.7                                   # how far the blow has come, 0 to 1; m.queue_free() when it falls
##     var b := Marks.bar(foe, 2.0)                         # a health bar 2 m up; if b: b.fill = 0.5
##     var f := Marks.flame(self, 1.0)                      # a burning flame at a node, 1 m high, until freed

const KINDS := {  # colour, how many, speed, falls, size, seconds, soft (smoke) or bright (sparks), upward
	"sparks": [Color(1.0, 0.75, 0.3), 16, 5.0, -9.0, 0.13, 0.4, false, 0.4],
	"blood": [Color(0.75, 0.05, 0.05), 14, 3.4, -10.0, 0.13, 0.5, true, 0.6],
	"dust": [Color(0.72, 0.64, 0.52, 0.5), 12, 1.5, 0.7, 0.55, 0.6, true, 0.15],
	"smoke": [Color(0.85, 0.85, 0.9, 0.65), 18, 1.7, 1.2, 0.7, 0.8, true, 0.7],
	"stars": [Color(1.0, 0.95, 0.4), 10, 3.0, -2.0, 0.2, 0.6, false, 1.0],
	"magic": [Color(0.55, 0.45, 1.0), 20, 2.6, 1.0, 0.16, 0.6, false, 0.6],
	"leaves": [Color(0.35, 0.6, 0.2), 14, 2.4, -3.0, 0.16, 0.9, true, 0.9],
	"splash": [Color(0.7, 0.85, 1.0, 0.8), 18, 3.4, -9.0, 0.16, 0.6, true, 1.4],
}
static var seen := DisplayServer.get_name() != "headless"  ## are there pictures?
static var kept := {}  # meshes and materials, made once

var kind := ""
var life := 0.0  # seconds it lasts, 0: until freed
var age := 0.0
var fill := 0.0
var was := 1.0
var rest := 0.0
var high := 0.0
var far := 0.0
var mesh: MeshInstance3D
var label: Label3D


func _process(d: float) -> void:
	age += d
	if life > 0.0 and age >= life:
		queue_free()
		return
	match kind:
		"burst":
			mesh.set_instance_shader_parameter("age", age / life)
		"wave":
			var k := age / life
			var wide := maxf(0.2, far * k)
			mesh.scale = Vector3(wide, high * (1.0 - 0.5 * k), wide)
			mesh.set_instance_shader_parameter("tint", Color(was, fill, rest, 1.0 - k * k))
		"ground":
			mesh.set_instance_shader_parameter("fill", clampf(fill, 0.0, 1.0))
		"say":
			label.position.y = high + 0.25 * minf(age * 6.0, 1.0) + 0.05 * sin(age * 12.0)
			label.scale = Vector3.ONE * (1.0 + 0.7 * maxf(0.0, 1.0 - age * 6.0))
		"dizzy":
			for i in get_child_count():
				var a := age * 5.0 + TAU * i / get_child_count()
				get_child(i).position = Vector3(cos(a) * far, high + 0.05 * sin(age * 9.0 + i), sin(a) * far)
		"bar":
			was = move_toward(was, fill, d * 0.6) if was > fill else fill
			mesh.set_instance_shader_parameter("level", Vector2(fill, was))
		"flash":
			if age > 0.13:
				_cover(get_parent(), null)
				queue_free()


## A burst of small things flying apart.
static func burst(parent: Node, at: Vector3, what := "sparks", big := 1.0, colour = null) -> Node3D:
	if not seen or not is_instance_valid(parent) or not parent.is_inside_tree():
		return null
	var k: Array = KINDS[what]
	var m := _new(parent, "burst", at)
	m.life = k[5] * (0.7 + 0.3 * big)
	m._show(_grains(), _paint("soft" if k[6] else "bright", SMOKE if k[6] else SPARK))
	m.mesh.set_instance_shader_parameter("tint", k[0] if colour == null else Color(colour, k[0].a))
	m.mesh.set_instance_shader_parameter("how", Vector4(k[2] * big, k[3], k[4] * (0.4 + 0.6 * big), m.life))
	m.mesh.set_instance_shader_parameter("up", k[7])
	m.mesh.set_instance_shader_parameter("many", k[1] / 24.0)
	return m


## A ring running outwards over the ground.
static func wave(parent: Node, at: Vector3, far_ := 5.0, seconds := 0.6, colour := Color(1.0, 0.6, 0.2), high_ := 0.6) -> Node3D:
	if not seen:
		return null
	var m := _new(parent, "wave", at + Vector3(0, 0.03, 0))
	m.life = seconds
	m.far = far_
	m.high = high_
	m.was = colour.r
	m.fill = colour.g
	m.rest = colour.b
	if not kept.has("hoop"):
		var c := CylinderMesh.new()
		c.top_radius = 1.0
		c.bottom_radius = 1.0
		c.height = 1.0
		c.cap_top = false
		c.cap_bottom = false
		c.radial_segments = 48
		c.rings = 1
		kept["hoop"] = c
	m._show(kept["hoop"], _paint("hoop", HOOP))
	m.mesh.scale = Vector3(0.2, high_, 0.2)
	return m


## A warning painted on whatever ground is there. circle: a is the radius; cone: a the reach, b the angle; lane: a the length, b the width.
static func ground(parent: Node, shape: String, at: Vector3, yaw := 0.0, a := 2.0, b := 90.0, colour := Color(1.0, 0.25, 0.1)) -> Node3D:
	if not seen:
		return null
	var m := _new(parent, "ground", at)
	m.rotation.y = yaw
	if not kept.has("box"):
		kept["box"] = BoxMesh.new()
	m._show(kept["box"], _paint("ground", GROUND))
	m.mesh.scale = Vector3(2.0 * a, 1.6, 2.0 * a) if shape != "lane" else Vector3(b, 1.6, a)
	if shape == "lane":
		m.mesh.position.z = -a / 2.0
	m.mesh.set_instance_shader_parameter("tint", colour)
	m.mesh.set_instance_shader_parameter("shape", Vector2(["circle", "cone", "lane"].find(shape), deg_to_rad(b) / 2.0))
	return m


## A sign above a head: "!", "?", "zzz".
static func say(node: Node3D, text: String, up := 2.0, colour := Color(1.0, 0.85, 0.2), seconds := 0.9) -> Node3D:
	if not seen:
		return null
	var m := _new(node, "say", Vector3.ZERO, false)
	m.life = seconds
	m.high = up
	var l := Label3D.new()
	l.text = text
	l.font_size = 130
	l.outline_size = 36
	l.pixel_size = 0.0055
	l.modulate = colour
	l.outline_modulate = Color(0.1, 0.05, 0.05)
	l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	l.no_depth_test = true
	l.position.y = up
	m.label = l
	m.add_child(l)
	return m


## Little stars circling over a head.
static func dizzy(node: Node3D, up := 2.0, seconds := 1.5, far_ := 0.35) -> Node3D:
	if not seen:
		return null
	var m := _new(node, "dizzy", Vector3.ZERO, false)
	m.life = seconds
	m.high = up
	m.far = far_
	if not kept.has("star"):
		var q := QuadMesh.new()
		q.size = Vector2.ONE
		kept["star"] = q
	for i in 4:
		var s := MeshInstance3D.new()
		s.mesh = kept["star"]
		s.material_override = _paint("star", STAR)
		s.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		s.scale = Vector3.ONE * (0.2 + 0.35 * far_)
		m.add_child(s)
	return m


## A small health bar above a head. Set fill, it follows.
static func bar(node: Node3D, up := 2.0, wide := 0.9, colour := Color(0.85, 0.15, 0.12)) -> Node3D:
	if not seen:
		return null
	var m := _new(node, "bar", Vector3(0, up, 0), false)
	m.fill = 1.0
	if not kept.has("quad"):
		kept["quad"] = QuadMesh.new()
	m._show(kept["quad"], _paint("bar", BAR))
	m.mesh.set_instance_shader_parameter("size", Vector2(wide, 0.13))
	m.mesh.set_instance_shader_parameter("tint", colour)
	m.mesh.custom_aabb = AABB(Vector3(-1, -1, -1), Vector3(2, 2, 2))
	return m


## A flame that burns until it is freed.
static func flame(node: Node3D, high_ := 0.8, colour := Color(1.0, 0.45, 0.1), bright := true) -> Node3D:
	if not seen:
		return null
	var m := _new(node, "flame", Vector3.ZERO, false)
	if not kept.has("quad"):
		kept["quad"] = QuadMesh.new()
	m._show(kept["quad"], _paint("flame", FLAME))
	m.mesh.scale = Vector3(0.75, 1.0, 0.75) * high_
	m.mesh.position.y = 0.45 * high_
	m.mesh.set_instance_shader_parameter("tint", colour)
	var l := OmniLight3D.new()
	l.light_color = colour
	l.light_energy = 0.8 if bright else 0.0
	l.visible = bright
	l.omni_range = 3.0 + 2.0 * high_
	l.position.y = 0.6 * high_
	m.add_child(l)
	return m


## White all over for a moment.
static func flash(model: Node3D, colour := Color(1, 1, 1)) -> void:
	if not seen or not is_instance_valid(model):
		return
	_cover(model, _paint("cover", COVER), Color(colour, 0.85))
	var m := _new(model, "flash", Vector3.ZERO, false)
	m.life = 0.5


## A coloured glow over a whole creature, until strength is 0 again.
static func glow(model: Node3D, colour: Color, strength := 0.5) -> void:
	if not seen or not is_instance_valid(model):
		return
	_cover(model, _paint("cover", COVER) if strength > 0.0 else null, Color(colour, strength))


static func _cover(model: Node, m: Material, tint := Color()) -> void:
	if not model.has_meta("skins"):
		model.set_meta("skins", model.find_children("*", "MeshInstance3D", true, false))
	for s in model.get_meta("skins"):
		if is_instance_valid(s):
			s.material_overlay = m
			if m:
				s.set_instance_shader_parameter("tint", tint)


static func _new(parent: Node, what: String, at: Vector3, world := true) -> Node3D:
	var m: Node3D = load("res://kit/marks.gd").new()
	m.kind = what
	parent.add_child(m)
	if world:
		m.top_level = true
		m.global_position = at
	else:
		m.position = at
	return m


func _show(what: Mesh, paint: Material) -> void:
	mesh = MeshInstance3D.new()
	mesh.mesh = what
	mesh.material_override = paint
	mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if kind == "burst":
		mesh.custom_aabb = AABB(Vector3(-4, -4, -4), Vector3(8, 8, 8))
	add_child(mesh)


static func _paint(as_name: String, code: String) -> ShaderMaterial:
	var key := "paint " + as_name  # the meshes are kept under their bare names
	if not kept.has(key):
		var m := ShaderMaterial.new()
		m.shader = Shader.new()
		m.shader.code = code
		m.render_priority = 2
		kept[key] = m
	return kept[key]


## 24 small squares, each with its own way to fly (in its normal) and its own number (in its colour).
static func _grains() -> Mesh:
	if kept.has("grains"):
		return kept["grains"]
	var t := SurfaceTool.new()
	t.begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in 24:
		var y := 1.0 - 2.0 * (i + 0.5) / 24.0
		var way := Vector3(cos(i * 2.39996) * sqrt(1 - y * y), y, sin(i * 2.39996) * sqrt(1 - y * y))
		var c := Color(fmod(i * 0.618, 1.0), fmod(i * 0.377, 1.0), i / 24.0)
		for q in [Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 0), Vector2(1, 1), Vector2(0, 1)]:
			t.set_normal(way)
			t.set_color(c)
			t.set_uv(q)
			t.add_vertex(way * 0.01)
	kept["grains"] = t.commit()
	return kept["grains"]


const GRAIN := """
shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, depth_draw_never, %s;
instance uniform vec4 tint : source_color = vec4(1.0);
instance uniform vec4 how = vec4(3.0, -6.0, 0.12, 0.5);
instance uniform float age = 0.0;
instance uniform float up = 0.5;
instance uniform float many = 1.0;
varying float left;
varying float mine;
void vertex() {
	float t = age * how.w;
	float ease = t * (1.0 - 0.45 * age);
	vec3 way = NORMAL + vec3(0.0, up, 0.0);
	vec3 p = way * how.x * ease * (0.35 + 0.9 * COLOR.r) + vec3(0.0, 0.5 * how.y * t * t, 0.0);
	mine = COLOR.g;
	left = COLOR.b < many ? 1.0 - age : 0.0;
	vec4 v = MODELVIEW_MATRIX * vec4(p, 1.0);
	float turn = COLOR.g * 6.28 + age * (COLOR.r - 0.5) * 4.0;
	vec2 c = mat2(vec2(cos(turn), sin(turn)), vec2(-sin(turn), cos(turn))) * (UV - 0.5);
	v.xy += c * how.z * %s;
	POSITION = PROJECTION_MATRIX * v;
}
"""
const SPARK := (GRAIN % ["blend_add", "(0.6 + COLOR.r) * (0.35 + 0.65 * left) * step(0.001, left) * 2.6"]) + """
void fragment() {
	vec2 c = abs(UV - 0.5) * 2.0;
	float r = length(c);
	float a = 1.3 * exp(-14.0 * r * r) + max(0.0, 1.0 - r) * (exp(-22.0 * c.x) + exp(-22.0 * c.y));
	ALBEDO = mix(tint.rgb, vec3(1.0), clamp(0.8 * exp(-30.0 * r * r), 0.0, 1.0)) * 1.5;
	ALPHA = clamp(a, 0.0, 1.0) * min(1.0, left * 2.5) * tint.a;
}
"""
const SMOKE := (GRAIN % ["blend_mix", "(left > 0.0 ? 1.0 : 0.0) * (0.6 + 0.7 * age) * (0.6 + 0.8 * COLOR.r)"]) + """
void fragment() {
	float r = length(UV - 0.5) * 2.0;
	float a = smoothstep(1.0, 0.55, r);
	ALBEDO = tint.rgb * (0.75 + 0.4 * mine) * (1.15 - 0.5 * UV.y);
	ALPHA = a * min(1.0, left * 1.7) * tint.a;
}
"""
const HOOP := """
shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, depth_draw_never, blend_mix;
instance uniform vec4 tint : source_color = vec4(1.0);
void fragment() {
	float low = clamp(UV.y * 2.0, 0.0, 1.0);
	float a = UV.x * 6.2831853;
	float crest = 0.5 + 0.2 * sin(a * 17.0 + TIME * 9.0) + 0.17 * sin(a * 31.0 - TIME * 14.0) + 0.13 * sin(a * 53.0 + TIME * 21.0);
	float body = smoothstep(0.0, 0.5, low - 0.75 * crest);
	float hot = smoothstep(0.72, 1.0, low);
	ALBEDO = mix(tint.rgb, vec3(1.0, 0.98, 0.9), 0.75 * hot) * (0.9 + 0.35 * hot);
	ALPHA = clamp(0.75 * body + 0.35 * hot, 0.0, 0.95) * tint.a;
}
"""
const GROUND := """
shader_type spatial;
render_mode unshaded, cull_front, shadows_disabled, depth_draw_never, depth_test_disabled, blend_mix;
uniform sampler2D drawn : hint_depth_texture, filter_nearest, repeat_disable;
instance uniform vec4 tint : source_color = vec4(1.0, 0.2, 0.1, 1.0);
instance uniform vec2 shape = vec2(0.0, 0.8);
instance uniform float fill = 0.0;
void fragment() {
	vec4 v = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, textureLod(drawn, SCREEN_UV, 0.0).r, 1.0);
	vec3 w = (INV_VIEW_MATRIX * vec4(v.xyz / v.w, 1.0)).xyz;
	vec3 n = normalize(cross(dFdy(w), dFdx(w)));
	vec3 p = (inverse(MODEL_MATRIX) * vec4(w, 1.0)).xyz * 2.0;
	float inside;
	float come;
	if (shape.x < 1.5) {
		float r = length(p.xz);
		inside = 1.0 - r;
		if (shape.x > 0.5) {
			float a = abs(atan(p.x, -p.z));
			inside = min(inside, (shape.y - a) * r);
		}
		come = r;
	} else {
		inside = min((1.0 - abs(p.x)) * 0.35, 1.0 - abs(p.z));
		come = 0.5 - 0.5 * p.z;
	}
	if (inside < 0.0 || abs(p.y) > 1.0 || abs(n.y) < 0.55) discard;
	float rim = smoothstep(0.07, 0.03, inside);
	float body = come < fill ? 0.42 : 0.16;
	float front = smoothstep(0.08, 0.0, abs(come - fill)) * 0.4;
	ALBEDO = mix(tint.rgb, vec3(1.0, 0.95, 0.8), 0.35 * rim + front);
	ALPHA = clamp(max(rim * 0.9, body + front), 0.0, 1.0) * tint.a;
}
"""
const COVER := """
shader_type spatial;
render_mode unshaded, shadows_disabled, depth_draw_never, blend_mix;
instance uniform vec4 tint : source_color = vec4(1.0, 1.0, 1.0, 0.0);
void fragment() {
	float edge = 1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0);
	ALBEDO = tint.rgb * 1.3;
	ALPHA = tint.a * (0.45 + 0.55 * edge);
}
"""
const BAR := """
shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, depth_draw_never, depth_test_disabled;
instance uniform vec4 tint : source_color = vec4(0.8, 0.1, 0.1, 1.0);
instance uniform vec2 size = vec2(0.9, 0.12);
instance uniform vec2 level = vec2(1.0, 1.0);
void vertex() {
	vec4 v = MODELVIEW_MATRIX * vec4(0.0, 0.0, 0.0, 1.0);
	v.xy += VERTEX.xy * size * max(1.0, -v.z / 9.0);
	POSITION = PROJECTION_MATRIX * v;
}
void fragment() {
	vec2 e = min(UV, 1.0 - UV) * size / size.y;
	vec3 c = UV.x < level.x ? tint.rgb * (1.25 - 0.5 * UV.y) : (UV.x < level.y ? vec3(1.0, 0.9, 0.6) : vec3(0.12, 0.08, 0.08));
	ALBEDO = min(e.x, e.y) < 0.16 ? vec3(0.02) : c;
	ALPHA = 0.95;
}
"""
const FLAME := """
shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, depth_draw_never, blend_mix;
instance uniform vec4 tint : source_color = vec4(1.0, 0.45, 0.1, 1.0);
float n2(vec2 p) {
	vec2 i = floor(p);
	vec2 f = smoothstep(0.0, 1.0, fract(p));
	vec4 h = fract(sin(vec4(dot(i, vec2(127.1, 311.7)), dot(i + vec2(1, 0), vec2(127.1, 311.7)), dot(i + vec2(0, 1), vec2(127.1, 311.7)), dot(i + vec2(1, 1), vec2(127.1, 311.7)))) * 43758.5);
	return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y);
}
void vertex() {
	vec4 v = MODELVIEW_MATRIX * vec4(0.0, 0.0, 0.0, 1.0);
	vec3 s = vec3(length(MODEL_MATRIX[0].xyz), length(MODEL_MATRIX[1].xyz), 1.0);
	POSITION = PROJECTION_MATRIX * (v + vec4(VERTEX.xy * s.xy, 0.0, 0.0));
}
void fragment() {
	float up = 1.0 - UV.y;
	float n = n2(vec2(UV.x * 5.0, UV.y * 4.0 + TIME * 4.0)) * 0.6 + n2(vec2(UV.x * 10.0, UV.y * 8.0 + TIME * 7.0)) * 0.4;
	float w = abs(UV.x - 0.5 + (n - 0.5) * 0.35 * up) * 2.0;
	float body = smoothstep(0.0, 0.25, (1.0 - w * 1.5) * (1.05 - up) - 0.35 * n * up) * smoothstep(0.0, 0.08, up);
	vec3 deep = tint.rgb * vec3(1.0, 0.5, 0.4);
	vec3 heart = mix(tint.rgb, vec3(1.0, 0.92, 0.45), 0.7);
	ALBEDO = mix(deep, heart, clamp(body * (1.25 - 1.3 * up) - 0.25 * w, 0.0, 1.0)) * 1.1;
	ALPHA = body * 0.9;
}
"""
const STAR := """
shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled;
void vertex() {
	vec4 v = MODELVIEW_MATRIX * vec4(0.0, 0.0, 0.0, 1.0);
	POSITION = PROJECTION_MATRIX * (v + vec4(VERTEX.xy * length(MODEL_MATRIX[0].xyz), 0.05, 0.0));
}
void fragment() {
	vec2 p = (UV - 0.5) * 2.0;
	float a = atan(p.x, -p.y);
	float k = 6.2831853 / 5.0;
	float ray = abs(mod(a + 0.5 * k, k) / k - 0.5) * 2.0;
	float r = length(p) / mix(0.95, 0.42, ray);
	if (r > 1.0) discard;
	ALBEDO = r > 0.78 ? vec3(0.45, 0.25, 0.02) : mix(vec3(1.0, 0.95, 0.45), vec3(1.0, 0.75, 0.1), r);
}
"""
