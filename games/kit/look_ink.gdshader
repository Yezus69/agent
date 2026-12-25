shader_type spatial;
render_mode unshaded, blend_mix, depth_test_disabled, depth_draw_never, cull_disabled, fog_disabled, shadows_disabled;
// Ink lines of look.gd over the whole picture: where the depth jumps and where a surface bends.

uniform sampler2D deep : hint_depth_texture, filter_nearest, repeat_disable;
uniform sampler2D bent : hint_normal_roughness_texture, filter_nearest, repeat_disable;
uniform vec3 ink : source_color = vec3(0.05, 0.04, 0.08);
uniform float strong = 0.9;
uniform float wide = 1.0;
uniform float far_end = 60.0;

void vertex() {
	POSITION = vec4(VERTEX.xy * 2.0, 1.0, 1.0);
}

float d(vec2 uv) {
	return textureLod(deep, uv, 0.0).r;
}

vec3 n(vec2 uv) {
	return normalize(textureLod(bent, uv, 0.0).xyz * 2.0 - 1.0);
}

void fragment() {
	vec2 x = vec2(wide, 0.0) / VIEWPORT_SIZE, y = vec2(0.0, wide) / VIEWPORT_SIZE;
	float c = d(SCREEN_UV);
	float l = d(SCREEN_UV - x), r = d(SCREEN_UV + x), u = d(SCREEN_UV - y), b = d(SCREEN_UV + y);
	float nearest = max(c, max(max(l, r), max(u, b)));
	// along a flat face the stored depth is a straight line, so only jumps and creases are left
	float jump = (abs(l + r - 2.0 * c) + abs(u + b - 2.0 * c)) / max(nearest, 0.00001);
	vec3 m = n(SCREEN_UV);
	float bend = max(1.0 - dot(m, n(SCREEN_UV + x)), 1.0 - dot(m, n(SCREEN_UV + y)));
	vec4 v = INV_PROJECTION_MATRIX * vec4(0.0, 0.0, nearest, 1.0);
	float away = -v.z / v.w;
	float line = max(smoothstep(0.03, 0.09, jump), 0.8 * smoothstep(0.35, 0.6, bend) * step(0.0000001, c));
	ALBEDO = ink;
	ALPHA = line * strong * smoothstep(far_end, far_end * 0.3, away);
}
