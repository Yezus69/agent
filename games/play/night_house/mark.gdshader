shader_type spatial;
render_mode blend_mix, depth_draw_never, cull_disabled, shadows_disabled, specular_disabled;
// Signs painted on walls with a wide brush: 0 bolt, 1 arrow (to the right), 2 eye, 3 cross, 4 moon, 5 sun, 6 star, 7 key, 8 hand. They glow a little by themselves.
instance uniform int sign_ = 0;
instance uniform vec4 tint : source_color = vec4(1.0, 0.2, 0.15, 1.0);
instance uniform float seed = 0.0;
instance uniform float shine = 0.35;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float line(vec2 p, vec2 a, vec2 b, float w) {
	vec2 d = b - a;
	float k = clamp(dot(p - a, d) / dot(d, d), 0.0, 1.0);
	return length(p - a - d * k) - w;
}
void fragment() {
	vec2 p = vec2(UV.x * 2.0 - 1.0, 1.0 - UV.y * 2.0);
	p += 0.05 * (vec2(noise(p * 4.0 + seed), noise(p * 4.0 + seed + 9.0)) - 0.5);
	float d = 9.0;
	float w = 0.085;
	if (sign_ == 0) {
		d = min(d, line(p, vec2(0.28, 0.85), vec2(-0.32, 0.02), w));
		d = min(d, line(p, vec2(-0.32, 0.02), vec2(0.32, 0.06), w));
		d = min(d, line(p, vec2(0.32, 0.06), vec2(-0.26, -0.85), w));
	} else if (sign_ == 1) {
		d = min(d, line(p, vec2(-0.82, 0.0), vec2(0.8, 0.0), w));
		d = min(d, line(p, vec2(0.8, 0.0), vec2(0.28, 0.45), w));
		d = min(d, line(p, vec2(0.8, 0.0), vec2(0.28, -0.45), w));
	} else if (sign_ == 2) {
		float lid = abs(abs(p.y) - 0.42 * (1.0 - p.x * p.x / 0.72)) - 0.06 + step(0.86, abs(p.x)) * 1.0;
		d = min(lid, length(p) - 0.2);
	} else if (sign_ == 3) {
		d = min(line(p, vec2(-0.6, -0.6), vec2(0.6, 0.6), w), line(p, vec2(-0.6, 0.6), vec2(0.6, -0.6), w));
	} else if (sign_ == 4) {
		d = max(length(p) - 0.72, 0.62 - length(p - vec2(0.36, 0.1)));
	} else if (sign_ == 5) {
		float a = atan(p.y, p.x);
		d = min(length(p) - 0.36, max(abs(mod(a, 0.7854) - 0.3927) * length(p) - 0.06, max(0.5 - length(p), length(p) - 0.85)));
	} else if (sign_ == 6) {
		float a = mod(atan(p.x, p.y) + 0.6283, 1.2566) - 0.6283;
		vec2 q = length(p) * vec2(cos(a), abs(sin(a)));
		d = dot(q - vec2(0.8, 0.0), normalize(vec2(0.42, 0.86)));
	} else if (sign_ == 7) {
		d = min(abs(length(p - vec2(-0.45, 0.0)) - 0.27) - 0.08, line(p, vec2(-0.15, 0.0), vec2(0.8, 0.0), 0.08));
		d = min(d, min(line(p, vec2(0.5, 0.0), vec2(0.5, -0.3), 0.07), line(p, vec2(0.76, 0.0), vec2(0.76, -0.34), 0.07)));
	} else {
		d = length((p - vec2(0.0, -0.3)) * vec2(1.0, 0.85)) - 0.36;
		for (int i = 0; i < 4; i++) {
			float x = -0.33 + 0.22 * float(i);
			d = min(d, line(p, vec2(x, -0.1), vec2(x * 1.25, 0.62 - 0.35 * abs(x + 0.02)), 0.085));
		}
		d = min(d, line(p, vec2(0.3, -0.35), vec2(0.72, 0.05), 0.09));
	}
	float rough = 0.09 * (noise(p * 11.0 + seed) - 0.4) + 0.05 * (noise(p * vec2(4.0, 38.0) + seed) - 0.5);
	float a = 1.0 - smoothstep(-0.012, 0.03, d + rough);
	float drip = 0.0;
	for (int i = 0; i < 3; i++) {
		float x = -0.4 + 0.38 * float(i) + 0.1 * sin(seed + float(i) * 3.0);
		float lon = 0.25 + 0.35 * hash(vec2(seed, float(i)));
		drip = max(drip, (1.0 - smoothstep(0.012, 0.026, abs(p.x - x))) * step(p.y, -0.1) * step(-0.35 - lon, p.y));
	}
	a = max(a, drip * 0.55 * step(sign_ == 1 ? 9.0 : 0.0, 0.5));
	a *= 0.72 + 0.4 * noise(p * vec2(6.0, 46.0) + seed);
	ALBEDO = tint.rgb;
	EMISSION = tint.rgb * shine;
	ALPHA = clamp(a, 0.0, 1.0) * 0.95;
	ROUGHNESS = 0.8;
}
