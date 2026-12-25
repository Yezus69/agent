shader_type spatial;
// Old wallpaper: the colour of the points is its ground, their alpha which pattern; dirt, damp and torn places come from the place in the world.
uniform sampler2D grime : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D bumps : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
varying vec3 at;
varying vec3 way;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float leaf(vec2 p, float turn, float len, float wide) {  // a pointed leaf from the origin along the turned axis, below 0 inside
	float c = cos(turn), s = sin(turn);
	p = vec2(c * p.x + s * p.y, -s * p.x + c * p.y);
	float k = clamp(p.y / len, 0.0, 1.0);
	return abs(p.x) - wide * sin(k * 3.1416) * (1.0 - 0.35 * k) + step(p.y, 0.0) * 1.0 + step(len, p.y) * 1.0;
}
float motif(vec2 q) {
	q.x = abs(q.x);
	float d = leaf(q - vec2(0.0, -0.1), 0.0, 0.82, 0.17);
	d = min(d, leaf(q - vec2(0.02, -0.15), -0.75, 0.62, 0.12));
	d = min(d, leaf(q - vec2(0.02, -0.3), -1.45, 0.5, 0.1));
	d = min(d, leaf(q - vec2(0.03, -0.45), -2.2, 0.42, 0.09));
	d = min(d, abs(length(q - vec2(0.0, -0.62)) - 0.13) - 0.035);
	d = min(d, abs(length(q - vec2(0.3, 0.52)) - 0.09) - 0.03);
	return d;
}
void vertex() {
	at = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	way = normalize(MODEL_NORMAL_MATRIX * NORMAL);
	TANGENT = normalize(vec3(abs(NORMAL.z), 0.0, abs(NORMAL.x)));
	BINORMAL = vec3(0.0, 1.0, 0.0);
}
void fragment() {
	float u = abs(way.x) > 0.5 ? at.z + at.x * 0.37 : at.x + at.z * 0.37;
	float h = mod(at.y, 3.3);  // height over the floor
	vec2 p = vec2(u, h);
	vec3 ground = pow(COLOR.rgb, vec3(2.2));
	int kind = int(COLOR.a * 4.0 + 0.5);
	vec3 ink = ground * 0.52;
	float d;
	if (kind == 1) {  // damask, every second row shifted
		vec2 c = p / vec2(0.36, 0.5);
		float row = floor(c.y);
		c.x += 0.5 * mod(row, 2.0);
		vec2 q = (fract(c) - 0.5) * 2.0;
		d = motif(q * vec2(1.0, 1.0));
		float w = fwidth(d) + 0.02;
		ground = mix(ink, ground, smoothstep(-w, w, d));
	} else if (kind == 2) {  // stripes with a thin line beside
		float s = abs(fract(u / 0.24) - 0.5);
		float w = fwidth(u / 0.24);
		float a = smoothstep(0.24 - w, 0.24 + w, s) - 0.55 * (smoothstep(0.17 - w, 0.17 + w, s) - smoothstep(0.19 - w, 0.19 + w, s));
		ground = mix(ground, ink * 1.25, clamp(a, 0.0, 1.0) * 0.75);
	} else if (kind == 3) {  // small flowers between a net of lines
		vec2 c = p / 0.3;
		vec2 k = vec2(c.x + c.y, c.x - c.y);
		vec2 g = abs(fract(k) - 0.5);
		float w = fwidth(k.x) + 0.01;
		float net = 1.0 - smoothstep(0.02, 0.02 + w, min(g.x, g.y));
		vec2 q = (fract(k + 0.5) - 0.5) * 2.0;
		float a = atan(q.y, q.x);
		float fl = length(q) - 0.26 - 0.09 * cos(5.0 * a);
		ground = mix(ground, ink, max(net * 0.6, 1.0 - smoothstep(-w, w, fl)));
	} else if (kind == 4) {  // plain paint
		ground *= 0.95 + 0.1 * noise(p * 1.5);
	}
	vec3 old = texture(grime, p / 2.5).rgb;
	float light = dot(old, vec3(0.33)) / 0.42;
	float damp = noise(p * vec2(1.1, 0.7) + 3.0) * 0.6 + noise(p * vec2(4.0, 2.2)) * 0.4;
	ground *= mix(1.0, clamp(light, 0.4, 1.4), 0.75);
	ground = mix(ground, ground * vec3(0.52, 0.47, 0.38), smoothstep(0.52, 0.86, damp + 0.28 * smoothstep(1.7, 3.0, h)));
	float torn = noise(p * vec2(1.7, 1.1) + 17.0) + 0.35 * noise(p * vec2(9.0, 7.0)) + 0.22 * smoothstep(2.2, 3.0, h);
	float gone = kind == 4 ? 0.0 : smoothstep(1.13, 1.145, torn);
	float edge = kind == 4 ? 0.0 : smoothstep(1.09, 1.13, torn) - gone;
	ground = mix(ground, vec3(0.2, 0.17, 0.13) * (0.7 + 0.5 * noise(p * 30.0)), gone);
	ground = mix(ground, ground * 1.7 + 0.03, edge * 0.7);
	ground *= mix(0.55, 1.0, smoothstep(0.0, 0.35, 2.98 - h)) * mix(0.7, 1.0, smoothstep(0.9, 1.25, h));
	ALBEDO = ground;
	NORMAL_MAP = texture(bumps, p / 2.5).rgb;
	NORMAL_MAP_DEPTH = 0.9;
	ROUGHNESS = mix(0.72, 0.95, gone);
	SPECULAR = 0.3;
}
