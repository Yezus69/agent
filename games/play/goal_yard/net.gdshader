shader_type spatial;
render_mode cull_disabled, depth_draw_opaque;

uniform vec4 net_color : source_color = vec4(0.95, 0.97, 1.0, 1.0);
uniform vec4 team_tint : source_color = vec4(0.25, 0.65, 1.0, 1.0);
uniform float cells_per_m = 4.2;
uniform vec3 hit_pos = vec3(0.0, 1.0, 0.0);
uniform float hit_power = 0.0;
uniform float hit_age = 10.0;

varying vec3 world_pos;
varying vec3 local_pos;

void vertex() {
	local_pos = VERTEX;
	vec3 wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	float dist = length(wp - hit_pos);
	float env = hit_power * exp(-hit_age * 2.6) * exp(-dist * 0.85);
	float wave = sin(dist * 7.0 - hit_age * 20.0) * env;
	float pin = clamp(VERTEX.y * 1.4, 0.0, 1.0);
	VERTEX += NORMAL * (wave * 0.32 + env * 0.28) * pin;
	VERTEX.x += sin(TIME * 2.2 + wp.y * 2.0 + wp.z) * 0.012 * pin;
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec2 p = UV * cells_per_m;
	vec2 d = vec2(p.x + p.y, p.x - p.y);
	vec2 f = abs(fract(d) - 0.5);
	float cord = min(f.x, f.y);
	float mask = 1.0 - smoothstep(0.085, 0.135, cord);
	float border = step(0.965, UV.y) + step(UV.y, 0.025);
	float alpha = clamp(mask + border * 0.85, 0.0, 1.0);
	if (alpha < 0.32) {
		discard;
	}
	float stripe = smoothstep(0.78, 0.94, UV.y);
	ALBEDO = mix(net_color.rgb, team_tint.rgb, stripe * 0.45);
	ROUGHNESS = 0.82;
	SPECULAR = 0.15;
}
