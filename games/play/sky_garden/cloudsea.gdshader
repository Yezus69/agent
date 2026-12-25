// The sea of clouds far below everything.
shader_type spatial;
render_mode cull_disabled, unshaded, shadows_disabled;
uniform vec3 lit : source_color = vec3(1.0, 0.99, 0.96);
uniform vec3 shade : source_color = vec3(0.62, 0.72, 0.88);
uniform vec3 haze : source_color = vec3(0.75, 0.85, 0.94);
uniform vec3 glow : source_color = vec3(1.0, 0.86, 0.7);
uniform vec2 sun = vec2(0.5, 0.5);
uniform float reach = 330.0;
varying vec3 wp;
float hash2(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise2(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
	return mix(mix(hash2(i), hash2(i + vec2(1, 0)), f.x), mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), f.x), f.y);
}
float puffs(vec2 p) {
	float v = 0.0, a = 0.52;
	for (int i = 0; i < 5; i++) {
		float k = noise2(p);
		v += a * (1.0 - abs(2.0 * k - 1.0)) * (i > 1 ? 0.8 : 1.0);
		p = mat2(vec2(0.8, 0.6), vec2(-0.6, 0.8)) * p * 2.07 + 3.7;
		a *= 0.5;
	}
	return v;
}
void vertex() {
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}
void fragment() {
	vec2 p = wp.xz * 0.013 + TIME * vec2(0.004, 0.0025);
	float h = puffs(p);
	float h2 = puffs(p - sun * 0.09);
	float light = clamp(0.62 + (h - h2) * 2.6 + (h - 0.5) * 0.55, 0.0, 1.0);
	vec3 col = mix(shade, lit, light);
	col = mix(col, glow, smoothstep(0.62, 1.0, light) * 0.35);
	float d = length(wp.xz - CAMERA_POSITION_WORLD.xz);
	col = mix(col, haze, smoothstep(0.25, 1.0, d / reach));
	ALBEDO = col;
	ALPHA = 1.0 - smoothstep(0.55, 0.98, d / 745.0); // it melts into the sky
}
