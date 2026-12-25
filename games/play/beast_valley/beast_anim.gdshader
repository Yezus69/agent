shader_type spatial;
render_mode cull_back, depth_draw_opaque;

uniform sampler2D albedo_tex : source_color, filter_linear_mipmap_anisotropic;
uniform vec4 tint_color : source_color = vec4(1.0);
uniform float rough : hint_range(0.0, 1.0) = 0.72;
uniform float metal : hint_range(0.0, 1.0) = 0.08;

// Bounding box in mesh-local space so deformation axes align with beast anatomy
uniform vec3 bb_min = vec3(-1.0, 0.0, -2.0);
uniform vec3 bb_size = vec3(2.0, 2.0, 4.0);
// Axis mapping: fwd_axis points toward beast head (-Z in beast space), right_axis toward right (+X)
uniform vec3 fwd_axis = vec3(0.0, 0.0, -1.0);
uniform vec3 right_axis = vec3(1.0, 0.0, 0.0);
uniform vec3 up_axis = vec3(0.0, 1.0, 0.0);

// Live animation drivers updated from beast.gd
uniform float anim_time = 0.0;
uniform float stride_phase = 0.0;
uniform float stride_amp = 0.0;
uniform float limp_amt = 0.0;
uniform float rear_amt = 0.0;
uniform float tail_whip = 0.0;
uniform float wing_flap = 0.0;
uniform float has_wings = 0.0;
uniform float dig_sink = 0.0;
uniform float hit_flash = 0.0;
uniform float glow_amt = 0.0;
uniform vec3 glow_color : source_color = vec3(1.0, 0.45, 0.1);
uniform float wet = 0.0;
uniform float snow = 0.0;

varying vec3 v_world_n;

void vertex() {
	vec3 center = bb_min + bb_size * 0.5;
	vec3 rel = VERTEX - center;
	float len_fwd = max(abs(dot(bb_size, fwd_axis)), 0.001);
	float len_right = max(abs(dot(bb_size, right_axis)), 0.001);
	float len_up = max(abs(dot(bb_size, up_axis)), 0.001);

	// Normalized anatomy coordinates:
	// f in [-0.5, 0.5] (+0.5 = nose/head, -0.5 = tail tip)
	// s in [-0.5, 0.5] (+0.5 = right flank/wing, -0.5 = left flank/wing)
	// u in [0.0, 1.0]  (0.0 = soles of feet, 1.0 = crown/back)
	float f = dot(rel, fwd_axis) / len_fwd;
	float s = dot(rel, right_axis) / len_right;
	float u = clamp((dot(VERTEX - bb_min, up_axis)) / len_up, 0.0, 1.0);

	vec3 disp = vec3(0.0);

	// 1. Living breathing (ribcage expands & rises gently)
	float chest_mask = smoothstep(-0.25, 0.05, f) * smoothstep(0.45, 0.1, f) * smoothstep(0.15, 0.65, u);
	float breath = sin(anim_time * 2.4) * 0.025 * chest_mask;
	disp += up_axis * (breath * len_up) + right_axis * (sign(s) * breath * len_right * 0.6);

	// 2. Alternating leg stride (lower 42% of height swings fore/aft + lifts)
	float leg_mask = smoothstep(0.45, 0.08, u);
	float phase_off = (s > 0.0 ? 0.0 : 3.14159) + (f > 0.0 ? 0.0 : 1.5708);
	float step_sin = sin(stride_phase + phase_off);
	float step_lift = max(0.0, cos(stride_phase + phase_off));
	float limp_scale = (s < 0.0 && f > 0.0) ? (1.0 - 0.55 * limp_amt) : 1.0;
	disp += fwd_axis * (step_sin * 0.095 * stride_amp * limp_scale * leg_mask * len_fwd);
	disp += up_axis * (step_lift * 0.075 * stride_amp * limp_scale * leg_mask * len_up);

	// Body bob & limp sway
	float body_bob = abs(sin(stride_phase)) * 0.045 * stride_amp;
	float limp_drop = max(0.0, sin(stride_phase)) * 0.10 * limp_amt;
	disp += up_axis * ((body_bob - limp_drop) * len_up * smoothstep(0.05, 0.35, u));
	disp += right_axis * (sin(stride_phase) * (0.025 * stride_amp + 0.07 * limp_amt) * len_right * u);

	// 3. Tail sway + dramatic tail whip (rear half bends sideways)
	float tail_mask = smoothstep(0.05, -0.48, f);
	float idle_sway = sin(anim_time * 1.9 - f * 5.0) * 0.055;
	float whip_bend = tail_whip * 0.42 * tail_mask * tail_mask;
	disp += right_axis * ((idle_sway * tail_mask + whip_bend) * len_fwd);

	// 4. Head/neck bob and rearing up for roars & slams
	float front_mask = smoothstep(-0.22, 0.48, f);
	float head_nod = sin(anim_time * 2.1 + 1.0) * 0.02 * smoothstep(0.15, 0.48, f);
	disp += up_axis * ((rear_amt * 0.45 * front_mask + head_nod) * len_up);
	disp -= fwd_axis * (rear_amt * 0.14 * front_mask * u * len_fwd);

	// 5. Wing flapping (for winged Wyrm or sail quiver)
	if (has_wings > 0.5) {
		float wing_mask = smoothstep(0.14, 0.46, abs(s)) * smoothstep(0.25, 0.65, u);
		float flap = sin(anim_time * (2.5 + 8.0 * wing_flap)) * (0.04 + 0.28 * wing_flap);
		disp += up_axis * (flap * wing_mask * len_up * 1.4);
		disp -= right_axis * (sign(s) * abs(flap) * 0.12 * wing_mask * len_right);
	}

	// 6. Digging tremor & sink
	if (dig_sink > 0.001) {
		float shake = sin(anim_time * 42.0 + f * 9.0) * 0.03 * dig_sink;
		disp += right_axis * (shake * len_right);
		disp -= up_axis * (dig_sink * len_up * 1.35);
	}

	VERTEX += disp;
	v_world_n = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	vec4 tex = texture(albedo_tex, UV);
	vec3 col = tex.rgb * tint_color.rgb;
	// Subtle snow dusting on upper surfaces in frost biome
	if (snow > 0.01) {
		float up_cov = smoothstep(0.45, 0.85, v_world_n.y) * snow * 0.45;
		col = mix(col, vec3(0.92, 0.95, 0.99), up_cov);
	}
	float r = mix(rough, 0.22, wet * 0.65);
	// Crisp Fresnel wind-up / enrage rim glow
	float fresnel = pow(1.0 - clamp(dot(normalize(NORMAL), normalize(VIEW)), 0.0, 1.0), 2.2);
	vec3 emis = glow_color * (glow_amt * (0.25 + 1.35 * fresnel));
	col = mix(col, vec3(1.0, 0.96, 0.9), clamp(hit_flash, 0.0, 1.0));
	emis += vec3(0.9, 0.85, 0.8) * hit_flash * 0.8;

	ALBEDO = col;
	ROUGHNESS = r;
	METALLIC = metal;
	EMISSION = emis;
}
