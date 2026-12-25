shader_type spatial;
render_mode unshaded, blend_add, cull_disabled, depth_draw_never, shadows_disabled;
// a crown of gas flames on an open ring, and (tall = 1) the fire of a burning pan
instance uniform float power = 1.0;
instance uniform float fire = 0.0;
float h1(float n) { return fract(sin(n * 91.7) * 43758.5); }
void vertex() {
	float up = 1.0 - UV.y;
	float w = sin(TIME * (9.0 + 5.0 * h1(floor(UV.x * 24.0))) + UV.x * 60.0);
	VERTEX.xz += normalize(VERTEX.xz + vec2(0.0001)) * up * (0.012 + 0.012 * power) * (1.0 - fire) + up * fire * 0.03 * vec2(w, cos(TIME * 7.0 + UV.x * 40.0));
	VERTEX.y *= mix(0.5 + 0.35 * power, 2.6 + 2.6 * power + 0.6 * w, fire);
}
void fragment() {
	float n = mix(24.0, 7.0, fire);
	float k = fract(UV.x * n) * 2.0 - 1.0;
	float id = floor(UV.x * n);
	float up = 1.0 - UV.y;
	float top = 0.62 + 0.3 * sin(TIME * (11.0 + 6.0 * h1(id)) + id * 2.1) * 0.5;
	float a = smoothstep(1.0, 0.1, abs(k) + up * 0.55) * smoothstep(top, top * 0.35, up);
	vec3 gas = mix(vec3(0.10, 0.30, 1.0), vec3(0.55, 0.8, 1.0), smoothstep(0.0, 0.5, up) * 0.6);
	gas = mix(gas, vec3(1.0, 0.55, 0.2), smoothstep(0.55, 0.9, up) * 0.5);
	vec3 hot = mix(vec3(1.0, 0.75, 0.25), vec3(1.0, 0.25, 0.04), smoothstep(0.1, 0.9, up));
	ALBEDO = mix(gas * 1.5, hot * 2.0, fire);
	ALPHA = a * clamp(power * 1.2, 0.0, 1.0);
}
