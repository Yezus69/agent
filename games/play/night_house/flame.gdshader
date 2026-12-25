shader_type spatial;
render_mode unshaded, blend_add, cull_disabled, shadows_disabled, depth_draw_never;
uniform vec4 tint : source_color = vec4(1.0, 0.62, 0.22, 1.0);
instance uniform float seed = 0.0;
void vertex() {  // it stands upright and turns to the eye
	vec3 to = normalize((INV_VIEW_MATRIX[3].xyz - MODEL_MATRIX[3].xyz) * vec3(1.0, 0.0, 1.0));
	vec3 side = normalize(cross(vec3(0.0, 1.0, 0.0), to));
	float k = 1.0 + 0.08 * sin(TIME * 11.0 + seed) + 0.05 * sin(TIME * 23.0 + 2.0 * seed);
	vec3 p = MODEL_MATRIX[3].xyz + side * VERTEX.x + vec3(0.0, VERTEX.y * k, 0.0) + side * 0.12 * VERTEX.y * sin(TIME * 7.0 + seed);
	POSITION = PROJECTION_MATRIX * VIEW_MATRIX * vec4(p, 1.0);
}
void fragment() {
	vec2 p = vec2(UV.x * 2.0 - 1.0, 1.0 - UV.y);
	p.x += 0.12 * sin(p.y * 9.0 - TIME * 13.0 + seed) * p.y;
	float w = 0.62 * sqrt(max(p.y, 0.0)) * (1.0 - p.y) * 1.9;
	float a = smoothstep(0.0, 0.35, w - abs(p.x)) * smoothstep(0.0, 0.08, p.y);
	float core = smoothstep(0.1, 0.5, w - abs(p.x) * 1.7);
	ALBEDO = mix(tint.rgb * 1.3, vec3(1.5, 1.35, 1.0), core) * a * 1.6;
	ALPHA = a;
}
