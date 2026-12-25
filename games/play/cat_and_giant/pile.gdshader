shader_type spatial;
// Deep pile of a carpet: a wood of soft threads, bent by whoever wades through.
render_mode cull_disabled, diffuse_burley, specular_disabled;
uniform vec3 col_a : source_color = vec3(0.55, 0.16, 0.12);
uniform vec3 col_b : source_color = vec3(0.86, 0.72, 0.5);
uniform vec3 col_c : source_color = vec3(0.12, 0.2, 0.34);
uniform bool plain = false;
uniform float reach = 1.5;
uniform vec2 mid = vec2(0.0);
uniform vec2 half_size = vec2(18.0, 13.0);
uniform vec3 who = vec3(0.0, -99.0, 0.0);
uniform vec3 cat = vec3(0.0, -99.0, 0.0);
varying float up;
varying vec3 tone;
varying float rnd;
float h1(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
vec3 pattern(vec2 q) { // an oriental rug, seen from far enough
	vec2 u = (q - mid) / half_size;
	vec2 a = abs(u);
	float rim = max(a.x * 1.0, a.y * 1.0);
	float dia = a.x * 1.15 + a.y * 1.15;
	vec3 c = col_a;
	if (rim > 0.93) { c = col_b; }
	else if (rim > 0.84) { c = mix(col_c, col_b, step(0.5, fract((u.x + u.y) * 7.0))); }
	else if (rim > 0.80) { c = col_b; }
	else if (dia < 0.30) { c = col_b; }
	else if (dia < 0.52) { c = col_c; }
	else if (dia < 0.58) { c = col_b; }
	else { vec2 g = fract(u * vec2(7.0, 6.0)) - 0.5; if (abs(g.x) + abs(g.y) < 0.2) { c = col_b; } }
	return c;
}
void vertex() {
	vec3 o = (MODEL_MATRIX * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
	vec3 p = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	up = UV.y;
	rnd = h1(floor(o.xz * 7.0));
	tone = plain ? mix(col_a, rnd > 0.5 ? col_b : col_c, 0.45 * h1(o.zx * 3.1)) : pattern(o.xz) * (0.8 + 0.4 * rnd);
	float k = up * up;
	p.x += k * (0.22 * sin(TIME * 0.9 + o.x * 0.35 + o.z * 0.2) * 0.35 + (rnd - 0.5) * 0.5);
	p.z += k * (0.22 * cos(TIME * 0.8 + o.z * 0.33) * 0.35 + (h1(o.zx) - 0.5) * 0.5);
	for (int i = 0; i < 2; i++) {
		vec3 b = i == 0 ? who : cat;
		float far = i == 0 ? reach : 4.2;
		vec2 d = o.xz - b.xz;
		float l = length(d);
		float push = (1.0 - smoothstep(0.2, far, l)) * step(abs(o.y - b.y), 3.0);
		p.xz += normalize(d + vec2(0.001)) * push * k * (i == 0 ? 1.1 : 2.2);
		p.y -= push * k * (i == 0 ? 0.55 : 1.1);
	}
	float seen = smoothstep(0.8, 5.0, distance(o, CAMERA_POSITION_WORLD));
	p = mix(o, p, vec3(mix(0.45, 1.0, seen), seen, mix(0.45, 1.0, seen)));  // right before the eye they are low
	VERTEX = (inverse(MODEL_MATRIX) * vec4(p, 1.0)).xyz;
}
void fragment() {
	vec3 c = tone * mix(0.26, 0.84, up);
	ALBEDO = c;
	ROUGHNESS = 1.0;
	BACKLIGHT = tone * 0.16 * up;
	NORMAL = normalize(mix(NORMAL, (VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz, 0.75));
}
