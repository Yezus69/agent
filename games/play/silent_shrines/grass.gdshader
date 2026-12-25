// Blades that sway in the wind; they shrink away with distance instead of popping.
shader_type spatial;
render_mode cull_disabled, shadows_disabled, specular_disabled;
uniform vec3 root : source_color = vec3(0.10, 0.20, 0.05);
uniform vec3 tip : source_color = vec3(0.42, 0.60, 0.18);
uniform float wind = 1.0;
uniform float far = 45.0;
varying float up;
varying float tone;
void vertex() {
	vec3 at = MODEL_MATRIX[3].xyz;
	up = UV.y;
	tone = fract(dot(at.xz, vec2(0.37, 0.71)));
	float gust = sin(TIME * 1.4 + at.x * 0.23 + at.z * 0.17) * 0.6 + sin(TIME * 3.1 + at.x * 0.9 + at.z * 1.1) * 0.25;
	float d = distance(at, INV_VIEW_MATRIX[3].xyz);
	VERTEX *= smoothstep(0.85, 2.25, d) * (1.0 - smoothstep(far*0.7, far, d));
	VERTEX.xz += vec2(0.22, 0.12) * gust * wind * up * up * VERTEX.y;
	NORMAL = vec3(0.0, 1.0, 0.0);
}
void fragment() {
	ALBEDO = mix(root, tip, up) * (0.8 + 0.4 * tone) * COLOR.rgb;
	ROUGHNESS = 1.0;
	BACKLIGHT = vec3(0.1, 0.12, 0.03);
}
