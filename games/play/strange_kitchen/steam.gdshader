shader_type spatial;
render_mode unshaded, blend_mix, cull_disabled, depth_draw_never, shadows_disabled;
// steam and smoke: a soft rag of air that turns its face to the eye
instance uniform vec4 colour : source_color = vec4(1.0, 1.0, 1.0, 0.3);
instance uniform float much = 1.0;
instance uniform float luck = 0.0;
instance uniform vec2 big = vec2(0.2, 0.5);
float h2(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float n2(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }
void vertex() {
	vec3 at = MODEL_MATRIX[3].xyz;
	vec3 side = normalize(cross(vec3(0.0, 1.0, 0.0), CAMERA_POSITION_WORLD - at));
	vec3 p = at + side * VERTEX.x * big.x + vec3(0.0, 1.0, 0.0) * (VERTEX.y + 0.5) * big.y;
	POSITION = PROJECTION_MATRIX * VIEW_MATRIX * vec4(p, 1.0);
}
void fragment() {
	vec2 u = UV;
	float up = 1.0 - u.y;
	float t = TIME * 0.45 + luck * 17.0;
	float x = (u.x - 0.5) * 2.0 + (n2(vec2(luck * 9.0, up * 2.2 - t)) - 0.5) * 1.1 * up;
	float n = n2(vec2(x * 2.4 + luck * 5.0, up * 3.6 - t * 2.1)) * 0.65 + n2(vec2(x * 5.0, up * 7.0 - t * 3.0)) * 0.35;
	float wide = mix(0.35, 0.95, up);
	float a = smoothstep(wide, wide * 0.15, abs(x)) * smoothstep(0.0, 0.12, up) * smoothstep(1.0, 0.45, up) * smoothstep(0.25, 0.75, n);
	ALBEDO = colour.rgb;
	ALPHA = clamp(a * colour.a * much, 0.0, 1.0);
}
