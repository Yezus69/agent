shader_type spatial;
render_mode cull_disabled, depth_draw_always;

uniform vec3 deep_color : source_color = vec3(0.03, 0.17, 0.30);
uniform vec3 shallow_color : source_color = vec3(0.11, 0.56, 0.56);
uniform vec3 foam_color : source_color = vec3(0.92, 0.97, 0.99);
uniform vec2 wind_dir = vec2(0.8, 0.6);
uniform float wave_amp = 0.45;
uniform float storm_mix = 0.0;
uniform float sim_time = 0.0;
uniform float clear_depth = 4.2;
uniform sampler2D depth_tex : hint_depth_texture, filter_nearest, repeat_disable;

varying vec3 world_pos;
varying float crest_val;

float hash2(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float vnoise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	float a = hash2(i);
	float b = hash2(i + vec2(1.0, 0.0));
	float c = hash2(i + vec2(0.0, 1.0));
	float d = hash2(i + vec2(1.0, 1.0));
	return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float macro_wave(vec2 xz, float t) {
	vec2 d1 = normalize(wind_dir + vec2(0.0001));
	vec2 d2 = vec2(-d1.y, d1.x) * 0.65 + d1 * 0.76;
	float w1 = sin(dot(xz, d1) * 0.16 - t * 1.45);
	float w2 = sin(dot(xz, d2) * 0.27 - t * 1.95 + 1.3) * 0.55;
	float w3 = sin((xz.x * 0.11 - xz.y * 0.13) + t * 1.1) * 0.35;
	return (w1 + w2 + w3) * 0.52 * wave_amp;
}

float detail_swell(vec2 p, float t) {
	vec2 drift = wind_dir * t * 1.35;
	float h = vnoise(p * 0.32 - drift * 0.55) * 0.55;
	h += vnoise(p * 0.85 + vec2(drift.y, -drift.x) * 0.7 + vec2(t * 0.4, -t * 0.3)) * 0.30;
	h += vnoise(p * 2.1 - drift * 1.2 + vec2(-t * 0.6, t * 0.7)) * 0.15;
	return h;
}

void vertex() {
	vec3 wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	float dist_fade = 1.0 - smoothstep(140.0, 320.0, length(wp.xz));
	float h = macro_wave(wp.xz, sim_time) * dist_fade;
	VERTEX.y += h;
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	crest_val = clamp((h / max(wave_amp, 0.12)) * 0.5 + 0.5, 0.0, 1.0);
}

void fragment() {
	float e = 0.22;
	float h0 = detail_swell(world_pos.xz, sim_time);
	float hx = detail_swell(world_pos.xz + vec2(e, 0.0), sim_time);
	float hz = detail_swell(world_pos.xz + vec2(0.0, e), sim_time);
	vec2 g = vec2(hx - h0, hz - h0) / e;
	float rough_wave = mix(0.65, 1.35, storm_mix);
	float far_d = length(VERTEX);
	vec3 n_world = normalize(vec3(-g.x * rough_wave, 1.0 + far_d * 0.014, -g.y * rough_wave));
	NORMAL = normalize((VIEW_MATRIX * vec4(n_world, 0.0)).xyz) * (FRONT_FACING ? 1.0 : -1.0);

	float raw_d = texture(depth_tex, SCREEN_UV).r;
	vec4 view_back = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, raw_d, 1.0);
	float thick = max(0.0, VERTEX.z - view_back.z / view_back.w);
	float down = thick * abs(dot(normalize(VERTEX), (VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz)) + 0.14 * thick;
	float depth_k = 1.0 - exp(-down / clear_depth * 1.45);

	vec3 d_col = mix(deep_color, vec3(0.03, 0.09, 0.14), storm_mix * 0.65);
	vec3 s_col = mix(shallow_color, vec3(0.10, 0.28, 0.30), storm_mix * 0.55);
	vec3 base_col = mix(s_col, d_col, depth_k);

	float shore_foam = smoothstep(0.95, 0.0, down) * smoothstep(0.32, 0.72, vnoise(world_pos.xz * 1.9 - wind_dir * sim_time * 1.4) + 0.4 * smoothstep(0.35, 0.0, down));
	float whitecap = smoothstep(0.68 - 0.12 * storm_mix, 0.86, h0 * 0.6 + crest_val * 0.45) * (0.28 + 0.42 * storm_mix);
	float streak = smoothstep(0.76, 0.90, vnoise(vec2(dot(world_pos.xz, wind_dir) * 0.12 - sim_time * 0.6, dot(world_pos.xz, vec2(-wind_dir.y, wind_dir.x)) * 0.55))) * (0.14 + 0.22 * storm_mix);
	float foam = clamp(shore_foam + whitecap + streak, 0.0, 0.92);

	float fres = pow(1.0 - clamp(dot(normalize(VIEW), NORMAL), 0.0, 1.0), 3.6);
	vec3 sky_glint = mix(vec3(0.62, 0.84, 0.96), vec3(0.38, 0.46, 0.54), storm_mix);
	ALBEDO = mix(mix(base_col, sky_glint, fres * 0.32), foam_color, foam);
	ALPHA = clamp(0.48 + 0.50 * depth_k + foam * 0.5 + fres * 0.24, 0.0, 0.98) * smoothstep(0.0, 0.06, thick);
	ROUGHNESS = mix(0.09, 0.22, storm_mix) + foam * 0.45;
	METALLIC = 0.0;
	SPECULAR = mix(0.75, 0.45, storm_mix);
}
