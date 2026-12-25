shader_type spatial;
render_mode blend_mix, depth_draw_never, cull_disabled, unshaded;

uniform vec4 tint : source_color = vec4(0.62, 0.72, 0.78, 0.22);
uniform float soft_edge = 2.2;
uniform float scroll = 0.22;
uniform float density = 1.0;

float hash(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(
		mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
		mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
		f.y
	);
}

void fragment() {
	float ndv = abs(dot(normalize(NORMAL), normalize(VIEW)));
	float fres = pow(clamp(ndv, 0.0, 1.0), soft_edge);
	float wisp = noise(UV * 4.5 + vec2(TIME * scroll, -TIME * scroll * 0.45)) * 0.65
		+ noise(UV * 9.0 - vec2(TIME * scroll * 0.8, TIME * scroll * 0.3)) * 0.35;
	float edge_v = smoothstep(0.0, 0.25, UV.y) * smoothstep(1.0, 0.75, UV.y);
	ALBEDO = tint.rgb * (0.85 + 0.3 * wisp);
	ALPHA = clamp(tint.a * fres * edge_v * (0.45 + 0.75 * wisp) * density, 0.0, 0.82);
}
