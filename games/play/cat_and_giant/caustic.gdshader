shader_type spatial;
// Not seen itself: it holds the sun back and lets it through in thin moving nets, as water does.
render_mode unshaded, cull_disabled;
uniform float open = 0.055;
varying vec3 w;
float h1(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float n1(vec2 p) { vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
	return mix(mix(h1(i), h1(i + vec2(1, 0)), f.x), mix(h1(i + vec2(0, 1)), h1(i + vec2(1, 1)), f.x), f.y); }
void vertex() { w = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; }
void fragment() {
	vec2 p = w.xz * 0.75;
	vec2 q = p + 0.8 * vec2(n1(p * 1.3 + TIME * 0.33), n1(p.yx * 1.2 - TIME * 0.28));
	float a = abs(n1(q) - 0.5);
	float b = abs(n1(q * 1.63 + 4.0 - TIME * 0.17) - 0.5);
	if (min(a, b * 1.25) < open) { discard; }
	ALBEDO = vec3(0.0);
}
