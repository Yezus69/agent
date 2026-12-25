// A sheet of falling water (or anything that streams down): white threads running, clear at its sides.
shader_type spatial;
render_mode cull_disabled, depth_draw_never;
uniform vec3 tone : source_color = vec3(0.55, 0.78, 0.85);
uniform float speed = 1.0;
uniform float shine = 0.0;
varying vec3 wp;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
void fragment() {
	vec2 u = UV;
	float t = TIME * speed;
	float a = noise(vec2(u.x * 5.0, u.y * 0.7 - t * 2.2)) * 0.5 + noise(vec2(u.x * 13.0, u.y * 1.1 - t * 3.1)) * 0.35 + noise(vec2(u.x * 31.0, u.y * 2.0 - t * 4.0)) * 0.15;
	float side = smoothstep(0.0, 0.16, UV2.x + (a - 0.5) * 0.2) * smoothstep(1.0, 0.84, UV2.x + (a - 0.5) * 0.2);
	ALBEDO = mix(tone * 0.8, vec3(1.0), smoothstep(0.42, 0.75, a));
	EMISSION = ALBEDO * shine;
	ALPHA = side * clamp(0.45 + a * 0.75, 0.0, 0.96);
	ROUGHNESS = 0.3;
}
