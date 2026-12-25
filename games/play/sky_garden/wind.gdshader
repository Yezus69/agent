// Rising air: soft streaks that climb a wide tube.
shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never, shadows_disabled, blend_mix;
uniform vec4 tone : source_color = vec4(0.86, 0.97, 1.0, 1.0);
uniform float high = 10.0;
uniform float on = 1.0;
float hash2(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise2(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash2(i), hash2(i + vec2(1, 0)), f.x), mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), f.x), f.y);
}
void fragment() {
	float y = (1.0 - UV.y) * high;
	float x = UV.x * 14.0 + y * 0.42;
	float s = noise2(vec2(x * 1.6, y * 0.32 - TIME * 3.4));
	float k = smoothstep(0.60, 0.86, s) + 0.35 * smoothstep(0.5, 0.8, noise2(vec2(x * 3.7, y * 0.5 - TIME * 5.0)));
	float ends = smoothstep(0.0, 0.12, UV.y) * smoothstep(1.0, 0.86, UV.y);
	float rim = 1.0 - abs(dot(normalize(NORMAL), normalize(VIEW)));
	ALBEDO = tone.rgb;
	ALPHA = clamp(k * ends * (0.28 + 0.4 * rim) + 0.05 * ends * rim, 0.0, 0.8) * tone.a * on;
}
