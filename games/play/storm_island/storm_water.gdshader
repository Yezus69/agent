shader_type spatial;
render_mode cull_back, depth_draw_always;

uniform vec3 deep : source_color = vec3(0.02, 0.075, 0.125);
uniform vec3 shallow : source_color = vec3(0.065, 0.21, 0.255);
uniform vec3 foam_col : source_color = vec3(0.76, 0.84, 0.89);
uniform float wave_amp = 0.20;
uniform float storm_flash = 0.0;
uniform vec2 doom_pos = vec2(9999.0, 9999.0);
uniform float doom_radius = 18.0;
uniform float doom_strength = 0.0;
uniform float clear_depth = 3.2;
uniform sampler2D depth_tex : hint_depth_texture, filter_nearest, repeat_disable;

varying vec3 wp;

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

float swell(vec2 p, float t) {
	// Layered directional North-Sea swells instead of blotchy isotropic noise
	float w1 = sin(p.x * 0.34 + p.y * 0.19 + t * 2.1);
	float w2 = sin(p.x * -0.22 + p.y * 0.41 + t * 2.5) * 0.65;
	float w3 = sin(p.x * 0.68 - p.y * 0.52 + t * 3.1) * 0.32;
	float fine = (noise(p * 0.85 + vec2(t * 0.65, t * 0.35)) - 0.5) * 0.42;
	return (w1 + w2 + w3) * 0.42 + fine;
}

void vertex() {
	vec3 world_v = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	float h = swell(world_v.xz, TIME);
	VERTEX.y += h * wave_amp;
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	float e = 0.20;
	float t = TIME;
	float h0 = swell(wp.xz, t);
	float hx = swell(wp.xz + vec2(e, 0.0), t);
	float hz = swell(wp.xz + vec2(0.0, e), t);
	vec2 g = vec2(hx - h0, hz - h0) / e;
	float dist = length(VERTEX);
	vec3 n = normalize(vec3(-g.x * 0.38, 1.0 + dist * 0.015, -g.y * 0.38));
	NORMAL = normalize((VIEW_MATRIX * vec4(n, 0.0)).xyz);

	float d = texture(depth_tex, SCREEN_UV).r;
	vec4 v = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, d, 1.0);
	float thick = max(0.0, VERTEX.z - v.z / v.w);
	float down = thick * abs(dot(normalize(VERTEX), (VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz)) + 0.12 * thick;
	float k = 1.0 - exp(-down / clear_depth * 1.65);

	// Crisp coastal surf & delicate directional wind-blown whitecap streaks
	float streak = noise(vec2(wp.x * 1.8 + t * 0.9, wp.z * 0.55 - t * 0.35));
	float shore = smoothstep(0.95, 0.0, down) * smoothstep(0.32, 0.72, streak + 0.45 * smoothstep(0.32, 0.0, down));
	float whitecap = smoothstep(0.62, 0.98, h0 * 0.85 + streak * 0.32) * 0.38;

	float dd = length(wp.xz - doom_pos);
	float ring = doom_strength * exp(-pow((dd - doom_radius) / 2.4, 2.0)) * (0.55 + 0.45 * sin(dd * 1.2 - t * 4.0));
	float inside_doom = doom_strength * smoothstep(doom_radius + 3.0, doom_radius - 5.0, dd);

	vec3 base = mix(shallow, deep, k);
	base = mix(base, vec3(0.025, 0.04, 0.08), inside_doom * 0.42);
	vec3 col = mix(base, foam_col, clamp(shore * 0.78 + whitecap + ring * 0.48, 0.0, 0.82));
	col += vec3(0.20, 0.27, 0.38) * storm_flash * (0.28 + 0.55 * whitecap);

	ALBEDO = col;
	EMISSION = vec3(0.14, 0.28, 0.38) * ring * 0.35 + vec3(0.18, 0.24, 0.34) * storm_flash * 0.28;
	ALPHA = clamp(0.80 + 0.18 * k + shore * 0.20, 0.0, 0.98) * smoothstep(0.0, 0.04, thick);
	ROUGHNESS = 0.26;
	METALLIC = 0.04;
	SPECULAR = 0.32;
}
