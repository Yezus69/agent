shader_type spatial;
// Floors and walls of a giant house: boards, parquet, tiles, checkers or paper, drawn from world space so that they stay sharp however near one is.
render_mode diffuse_burley, specular_schlick_ggx;
uniform int kind = 0; // 0 boards, 1 herringbone, 2 tiles, 3 checkers, 4 plain (plaster), 5 striped paper with flowers, 6 paper with big leaves
uniform sampler2D tex : source_color, repeat_enable, filter_linear_mipmap_anisotropic;
uniform sampler2D nor : hint_normal, repeat_enable, filter_linear_mipmap_anisotropic;
uniform sampler2D fine : source_color, repeat_enable, filter_linear_mipmap_anisotropic;
uniform vec3 level = vec3(1.0);
uniform vec3 tint : source_color = vec3(1.0);
uniform vec3 tint2 : source_color = vec3(0.2);
uniform vec3 joint : source_color = vec3(0.12, 0.09, 0.07);
uniform vec2 size = vec2(2.4, 19.0);
uniform float gap = 0.05;
uniform float metres = 9.0;
uniform float fine_metres = 2.2;
uniform float rough = 0.42;
uniform float vary = 0.16;
uniform float bump = 0.6;
uniform float shine = 0.4;
uniform float wet = 0.0;
varying vec3 w;
varying vec3 wn;
float h1(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float n1(vec2 p) { vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
	return mix(mix(h1(i), h1(i + vec2(1, 0)), f.x), mix(h1(i + vec2(0, 1)), h1(i + vec2(1, 1)), f.x), f.y); }
// wallpapers, drawn sharp at any distance. gives x: second colour, y: a darker line
float leaf(vec2 q, float a, float l, float wd) { float c = cos(a); float s = sin(a); q = vec2(c * q.x + s * q.y, -s * q.x + c * q.y); q.x -= l * 0.5;
	float k = 1.0 - pow(abs(q.x) / (l * 0.5), 2.0); return k <= 0.0 ? 1.0 : abs(q.y) - wd * k; }
vec2 paper(vec2 p, vec2 s, float aa) {
	if (kind == 5) {
		float x = fract(p.x / s.x);
		float st = smoothstep(0.0, aa / s.x, abs(x - 0.5) - 0.25);
		float line = 1.0 - smoothstep(0.02, 0.02 + aa / s.x, abs(abs(x - 0.5) - 0.21));
		vec2 c = vec2(fract(p.x / s.x + 0.5) - 0.5, 0.0);
		float row = p.y / s.y + 0.5 * mod(floor(p.x / s.x + 0.5), 2.0);
		c = vec2(c.x * s.x, (fract(row) - 0.5) * s.y);
		float fl = 1e3;
		for (int i = 0; i < 5; i++) { fl = min(fl, leaf(c, float(i) * 1.2566 + 0.3, 0.17 * s.x, 0.045 * s.x)); }
		fl = min(fl, leaf(c - vec2(0.0, -0.05 * s.x), 1.35, 0.34 * s.x, 0.02 * s.x));
		fl = min(fl, leaf(c - vec2(0.02 * s.x, 0.2 * s.x), 0.6, 0.17 * s.x, 0.04 * s.x));
		float f = 1.0 - smoothstep(0.0, aa, fl);
		return vec2(max(st * 0.55, f), max(line * 0.6, f * 0.35));
	}
	vec2 g = p / s; g.x += 0.5 * mod(floor(g.y), 2.0);
	vec2 c = (fract(g) - 0.5) * s; c.y = -c.y;
	float m = 1e3; // a sprig: a stem with pairs of leaves, a round blossom above
	m = min(m, abs(c.x - 0.03 * s.x * sin(c.y / s.y * 9.0)) - (abs(c.y + 0.10 * s.y) < 0.29 * s.y ? 0.008 * s.x : -9.0));
	for (int i = 0; i < 4; i++) {
		float h = (-0.32 + 0.13 * float(i)) * s.y; float l = (0.30 - 0.045 * float(i)) * s.x;
		m = min(m, leaf(c - vec2(0.01 * s.x, h), 0.75, l, 0.15 * l)); m = min(m, leaf(c - vec2(-0.01 * s.x, h + 0.05 * s.y), 2.39, l, 0.15 * l)); }
	vec2 bl = c - vec2(0.0, 0.29 * s.y); float an = atan(bl.y, bl.x);
	m = min(m, length(bl) - (0.105 + 0.02 * cos(an * 6.0)) * s.x);
	m = max(m, -(abs(length(bl) - 0.055 * s.x) - 0.008 * s.x));
	float f = 1.0 - smoothstep(0.0, aa, m);
	float o = smoothstep(-0.10, -0.02, m) * f;
	return vec2(f, o * 0.5);
}
void vertex() { w = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; wn = normalize(mat3(MODEL_MATRIX) * NORMAL); }
void fragment() {
	vec3 a = abs(wn);
	vec2 p = a.y > 0.6 ? w.xz : (a.x > 0.6 ? vec2(w.z, -w.y) : vec2(w.x, -w.y));
	vec3 tx = a.y > 0.6 ? vec3(1, 0, 0) : (a.x > 0.6 ? vec3(0, 0, 1) : vec3(1, 0, 0));
	vec3 ty = a.y > 0.6 ? vec3(0, 0, 1) : vec3(0, -1, 0);
	vec2 uv = p / metres;
	vec2 edge = vec2(1e3); // metres to the nearest joint
	float id = 0.0;
	vec2 grain = vec2(0.0);
	vec2 lp = vec2(0.0);
	if (kind == 0) {
		float col = floor(p.x / size.x);
		float off = h1(vec2(col, 3.7)) * size.y;
		float row = floor((p.y + off) / size.y);
		id = h1(vec2(col, row));
		lp = vec2(p.x - col * size.x, p.y + off - row * size.y);
		edge = min(lp, size - lp);
		uv = vec2(lp.y, lp.x) / metres + vec2(id * 7.0, h1(vec2(row, col)) * 5.0);
	} else if (kind == 1) {
		float W = size.x; float n = floor(size.y / size.x + 0.5); // long side = n widths
		vec2 g = p / W; float L = n;
		float c = floor(g.x); float r = floor(g.y);
		float m = mod(c - r, 2.0 * L);
		if (m < L) { // lies along x
			vec2 o = vec2(c - m, r); lp = vec2(g.y - o.y, g.x - o.x) * W; id = h1(o + 0.5); }
		else { // along y
			vec2 o = vec2(c, r - (2.0 * L - 1.0 - m)); lp = vec2(g.x - o.x, g.y - o.y) * W; id = h1(o + 17.5); }
		edge = min(lp, vec2(W, L * W) - lp);
		uv = vec2(lp.y, lp.x) / metres + vec2(id * 7.0, id * 13.0);
	} else if (kind == 2 || kind == 3) {
		vec2 c = floor(p / size);
		lp = p - c * size;
		edge = min(lp, size - lp);
		id = h1(c);
		uv = p / metres + vec2(id * 3.0, id * 5.0) * step(0.001, vary);
		if (kind == 3) { id = mod(c.x + c.y, 2.0); }
	}
	vec3 col = texture(tex, uv).rgb * level;
	vec3 nm = texture(nor, uv).rgb * 2.0 - 1.0;
	vec3 det = texture(fine, p / fine_metres).rgb;
	float d = clamp(dot(det, vec3(0.333)) * 0.62, 0.0, 1.0);
	col *= mix(1.0, d * 2.0, 0.38);
	vec3 t = tint;
	if (kind == 3) { t = mix(tint, tint2, id); } else if (kind < 3) { t *= 1.0 + (id - 0.5) * 2.0 * vary; }
	float pap = 0.0;
	if (kind >= 5) { vec2 k = paper(p, size, (fwidth(p.x) + fwidth(p.y)) * 0.6 + 0.004); t = mix(tint, tint2, k.x) * (1.0 - 0.35 * k.y); pap = k.x; }
	col *= t;
	float e = min(edge.x, edge.y);
	float aa = fwidth(p.x) + fwidth(p.y);
	float j = kind >= 4 ? 0.0 : 1.0 - smoothstep(gap * 0.5, gap * 0.5 + 0.015 + aa * 0.5, e);
	float bev = kind >= 4 ? 0.0 : 1.0 - smoothstep(gap * 0.5, gap * 0.5 + 0.12 + aa, e);
	float dirt = n1(p * 0.13) * 0.6 + n1(p * 0.9) * 0.4;
	col *= 0.86 + 0.2 * dirt;
	col = mix(col, joint, j * 0.9);
	col *= 1.0 - (kind < 2 ? 0.12 : 0.22) * bev;
	vec3 n = normalize(wn + (tx * nm.x + ty * nm.y) * bump);
	if (kind < 4) {
		vec2 s = edge.x < edge.y ? vec2(lp.x < edge.x + 0.0001 ? -1.0 : 1.0, 0.0) : vec2(0.0, lp.y < edge.y + 0.0001 ? -1.0 : 1.0);
		vec3 dirx = kind == 0 || kind > 1 ? tx * s.x + ty * s.y : vec3(0.0);
		n = normalize(n + dirx * bev * 0.5);
	}
	float puddle = wet * smoothstep(0.35, 0.65, n1(p * 0.21) * 0.7 + n1(p * 0.6) * 0.3 + wet * 0.35);
	col *= 1.0 - 0.35 * puddle;
	NORMAL = normalize((VIEW_MATRIX * vec4(normalize(mix(n, wn, puddle * 0.9)), 0.0)).xyz);
	ALBEDO = col;
	ROUGHNESS = mix(clamp(rough + (0.5 - d) * 0.35 + 0.25 * j + 0.12 * dirt, 0.06, 1.0), 0.06, puddle);
	SPECULAR = mix(shine, 0.6, puddle);
	if (kind >= 5) { ROUGHNESS -= 0.2 * pap; }
}
