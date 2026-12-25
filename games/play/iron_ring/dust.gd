extends ColorRect
## Sand in the eyes, and the picture going dark at the edges when one is nearly done for.

var _t := 0.0


func _ready() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	var s := Shader.new()
	s.code = """shader_type canvas_item;
uniform float much = 0.0;
uniform float seed = 0.0;
float hash(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 43758.5); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
void fragment() {
	vec2 p = UV * vec2(4.0, 3.0) + seed;
	float n = noise(p * 1.6) * 0.6 + noise(p * 5.0) * 0.28 + noise(p * 40.0) * 0.18;
	float a = smoothstep(0.75 - 0.75 * much, 1.0 - 0.45 * much, n + 0.25 * much);
	COLOR = vec4(mix(vec3(0.62, 0.48, 0.27), vec3(0.86, 0.72, 0.46), noise(p * 9.0)), a * min(1.0, much * 1.4) * 0.93);
}"""
	var m := ShaderMaterial.new()
	m.shader = s
	material = m
	visible = false


func _process(d: float) -> void:
	_t += d
	var me = Yard.me
	if not is_instance_valid(me):
		return
	var much: float = clampf(me.blind / 1.4, 0.0, 1.0)
	visible = much > 0.01
	if visible:
		material.set_shader_parameter("much", much)
		material.set_shader_parameter("seed", floorf(_t * 0.5) * 3.7)
