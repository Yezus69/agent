shader_type spatial;
render_mode cull_disabled;

uniform vec3 cloth_color : source_color = vec3(0.97, 0.92, 0.80);
uniform vec3 stripe_color : source_color = vec3(0.76, 0.20, 0.14);
uniform float belly = 0.85;     // 0..1.2 wind fill
uniform float luff = 0.0;       // 0..1 flapping in irons
uniform float reef = 1.0;       // 0.28..1.0 vertical deployment (furls cleanly UP toward top yard!)
uniform float sim_time = 0.0;
uniform float striped = 1.0;
uniform float half_height = 2.55;

varying vec2 suv;

void vertex() {
	suv = UV;
	// QuadMesh VERTEX.y spans [-half_height .. +half_height]; furl cleanly UP toward +half_height!
	float dist_from_top = half_height - VERTEX.y;
	VERTEX.y = half_height - dist_from_top * reef;

	float cx = sin(clamp(UV.x, 0.0, 1.0) * 3.14159265);
	float cy = sin(clamp(UV.y, 0.0, 1.0) * 3.14159265);
	// Broad sunlit sail belly curving forward (-Z) into the wind!
	float billow = cx * cy * belly * 1.45 * reef;
	float ripple = sin(UV.x * 8.5 + sim_time * (5.5 + 10.0 * luff) + UV.y * 4.5) * (0.04 + 0.24 * luff) * cx * UV.y;
	VERTEX.z -= (billow + ripple);
}

void fragment() {
	float seam_v = smoothstep(0.95, 1.0, abs(sin(suv.y * 15.708)));
	float seam_h = smoothstep(0.97, 1.0, abs(sin(suv.x * 12.566)));
	float band1 = striped * step(0.32, suv.y) * step(suv.y, 0.50);
	float band2 = striped * step(0.56, suv.y) * step(suv.y, 0.68);
	float border = step(0.05, suv.x) * step(suv.x, 0.95) * step(0.04, suv.y) * step(suv.y, 0.96);
	vec3 col = mix(cloth_color, stripe_color, clamp(band1 + band2, 0.0, 1.0) * border);
	float grain = 0.96 + 0.04 * sin(suv.x * 64.0) * sin(suv.y * 54.0);
	col *= grain * (1.0 - 0.14 * seam_v - 0.08 * seam_h);
	float sun_through = sin(suv.x * 3.14159) * sin(suv.y * 3.14159);
	ALBEDO = col * (0.96 + 0.12 * sun_through);
	ROUGHNESS = 0.84;
	METALLIC = 0.0;
	BACKLIGHT = col * 0.48;
}
