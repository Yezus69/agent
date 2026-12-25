// A small living flame on a card that always faces the viewer.
shader_type spatial;
render_mode unshaded, blend_add, depth_draw_never, cull_disabled, shadows_disabled, fog_disabled;
varying float seed;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

void vertex() {
	vec3 at = MODEL_MATRIX[3].xyz;
	seed = fract(dot(at, vec3(0.37, 0.71, 0.53))) * 50.0;
	float size = length(MODEL_MATRIX[1].xyz);
	vec3 side = normalize(cross(vec3(0, 1, 0), INV_VIEW_MATRIX[3].xyz - at));
	vec3 p = at + side * VERTEX.x * size + vec3(0, 1, 0) * (VERTEX.y + 0.5) * size;
	POSITION = PROJECTION_MATRIX * VIEW_MATRIX * vec4(p, 1.0);
}

void fragment() {
	vec2 u = vec2(clamp(UV.x, 0.0, 1.0) * 2.0 - 1.0, clamp(1.0 - UV.y, 0.0, 0.999));
	float t = TIME * 1.7 + seed;
	float wob = (noise(vec2(u.x * 2.0, u.y * 2.5 - t * 1.6)) - 0.5) * u.y * 1.1;
	float wide = 0.62 * pow(1.0 - u.y, 0.75) * smoothstep(-0.05, 0.22, u.y) + 0.02;
	float body = 1.0 - smoothstep(wide * 0.35, wide, abs(u.x + wob));
	body *= 0.75 + 0.5 * noise(vec2(u.x * 5.0, u.y * 5.0 - t * 3.0));
	vec3 hot = mix(vec3(1.0, 0.28, 0.03), vec3(1.0, 0.85, 0.35), clamp(body * 1.3 - u.y * 0.7, 0.0, 1.0));
	body *= smoothstep(1.0, 0.86, u.y) * smoothstep(1.0, 0.8, abs(u.x));
	ALBEDO = hot * body * 2.2;
}
