// Cloth in the wind: bellied out, fluttering at its lower edge, with a red stripe and patches.
shader_type spatial;
render_mode cull_disabled;
uniform sampler2D tex : source_color, repeat_enable, filter_linear_mipmap;
uniform vec3 tone : source_color = vec3(0.93, 0.86, 0.71);
uniform vec3 stripe : source_color = vec3(0.68, 0.2, 0.15);
uniform float belly = 0.42;
uniform float ragged = 0.0;

void vertex() {
	vec2 u = UV - 0.5;
	float b = (1.0 - 4.0 * u.x * u.x) * (1.0 - 3.2 * u.y * u.y);
	float w = sin(TIME * 5.0 + UV.x * 9.0 + UV.y * 6.0) * 0.04 * (0.3 + UV.y);
	VERTEX.z -= belly * b + w;
	NORMAL = normalize(NORMAL + vec3(-u.x * 1.2 * belly, 0.0, 0.0) + vec3(cos(TIME * 5.0 + UV.x * 9.0 + UV.y * 6.0) * 0.12, 0.0, 0.0));
}

void fragment() {
	if (ragged > 0.0 && UV.x > 1.0 - ragged * (0.35 + 0.3 * sin(UV.y * 23.0) + 0.2 * sin(UV.y * 51.0))) {
		discard;
	}
	vec3 c = texture(tex, UV * 3.0).rgb;
	float g = dot(c, vec3(0.35));
	vec3 col = tone * (0.55 + 0.75 * g);
	float s = smoothstep(0.012, 0.0, abs(UV.y - 0.5) - 0.13);
	col = mix(col, stripe * (0.55 + 0.75 * g), s);
	float seam = smoothstep(0.006, 0.0, min(abs(fract(UV.x * 4.0) - 0.5), 0.5) / 4.0);
	ALBEDO = col * (1.0 - 0.25 * seam);
	ROUGHNESS = 0.95;
	BACKLIGHT = vec3(0.35, 0.3, 0.22);
	if (!FRONT_FACING) {
		NORMAL = -NORMAL;
	}
}
