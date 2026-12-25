// Grass on top that hangs over the edge, layered painted rock below, worn paths. UV.y: metres below the rim, UV.x: metres along it.
shader_type spatial;
render_mode cull_back;
uniform vec3 grass_a : source_color = vec3(0.16, 0.40, 0.12);
uniform vec3 grass_b : source_color = vec3(0.45, 0.68, 0.22);
uniform vec3 rock_a : source_color = vec3(0.42, 0.37, 0.36);
uniform vec3 rock_b : source_color = vec3(0.76, 0.68, 0.57);
uniform vec3 path_a : source_color = vec3(0.80, 0.68, 0.47);
uniform vec3 below : source_color = vec3(0.42, 0.50, 0.72);
uniform vec4 ways[14];
uniform int n_ways = 0;
uniform float wide = 0.8;
uniform float deep = 8.0;
uniform float bare = 0.0;  // 1: paved ground instead of grass
uniform float wet = 0.0;
uniform float snow = 0.0;
varying vec3 lp;
varying vec3 ln;

float hash2(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float hash3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise2(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash2(i), hash2(i + vec2(1, 0)), f.x), mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), f.x), f.y);
}
float noise3(vec3 p) {
	vec3 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(mix(hash3(i), hash3(i + vec3(1, 0, 0)), f.x), mix(hash3(i + vec3(0, 1, 0)), hash3(i + vec3(1, 1, 0)), f.x), f.y),
		mix(mix(hash3(i + vec3(0, 0, 1)), hash3(i + vec3(1, 0, 1)), f.x), mix(hash3(i + vec3(0, 1, 1)), hash3(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
vec2 cells(vec2 p) {  // distance to the nearest stone, its number
	vec2 i = floor(p), f = fract(p);
	float best = 9.0, second = 9.0, id = 0.0;
	for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
		vec2 g = vec2(float(x), float(y));
		vec2 o = 0.2 + 0.6 * vec2(hash2(i + g), hash2(i + g + 17.3));
		float d = length(g + o - f);
		if (d < best) { second = best; best = d; id = hash2(i + g + 5.1); } else if (d < second) second = d;
	}
	return vec2(second - best, id);
}

void vertex() {
	lp = VERTEX;
	ln = NORMAL;
}

void fragment() {
	vec3 n = normalize(ln);
	float patchy = noise2(lp.xz * 0.21) * 0.6 + noise2(lp.xz * 0.83 + 3.0) * 0.4;
	float fine = noise2(lp.xz * 5.0) * 0.5 + noise2(lp.xz * vec2(17.0, 11.0)) * 0.5;
	vec3 grass = mix(grass_a, grass_b, clamp(patchy * 1.25 - 0.12 + (fine - 0.5) * 0.42, 0.0, 1.0));
	grass = mix(grass, grass_b * 1.12, smoothstep(0.66, 0.8, noise2(lp.xz * 2.3 + 9.0)) * 0.35);
	// worn ways
	float d = 99.0;
	for (int i = 0; i < n_ways; i++) {
		vec2 a = ways[i].xy, ab = ways[i].zw - ways[i].xy;
		float t = clamp(dot(lp.xz - a, ab) / max(dot(ab, ab), 0.001), 0.0, 1.0);
		d = min(d, distance(lp.xz, a + ab * t));
	}
	float edge = (noise2(lp.xz * 1.7) - 0.5) * 0.7 + (noise2(lp.xz * 6.0) - 0.5) * 0.35;
	float way = 1.0 - smoothstep(wide - 0.12, wide + 0.12, d + edge);
	vec2 peb = cells(lp.xz * 1.9);
	vec3 sand = path_a * (0.82 + 0.26 * noise2(lp.xz * 3.1)) * (0.93 + 0.1 * fine);
	float slab = smoothstep(0.05, 0.13, peb.x) * step(0.42, peb.y);
	sand = mix(sand, mix(rock_b, vec3(0.86, 0.82, 0.74), 0.45) * (0.82 + 0.3 * peb.y), slab * 0.85);
	vec3 flag = mix(rock_b, path_a, 0.25);
	vec2 big = cells(lp.xz * 0.95);
	vec3 paved = flag * (0.78 + 0.34 * big.y) * (0.9 + 0.16 * fine) * mix(0.5, 1.0, smoothstep(0.02, 0.09, big.x));
	paved = mix(paved, grass_a, smoothstep(0.08, 0.02, big.x) * 0.5 * step(0.45, patchy));
	vec3 upper = mix(grass, sand, way);
	upper = mix(upper, paved, bare);
	upper *= mix(1.0, 0.82, smoothstep(0.35, 0.0, d + edge - wide) * (1.0 - way) * (1.0 - bare));
	// rock
	float bend = noise3(lp * vec3(0.35, 0.2, 0.35)) * 2.4;
	float s = lp.y * 0.85 + bend;
	float band = noise2(vec2(s * 1.9, 3.0)) * 0.6 + noise2(vec2(s * 5.1, 11.0)) * 0.4;
	float lump = noise3(lp * 1.15) * 0.6 + noise3(lp * 2.9) * 0.4;
	vec3 rock = mix(rock_a, rock_b, clamp(band * 0.75 + lump * 0.75 - 0.25, 0.0, 1.0));
	float crack = smoothstep(0.045, 0.0, abs(noise3(lp * vec3(0.8, 0.45, 0.8) + 5.0) - 0.5));
	rock *= 1.0 - 0.38 * crack;
	rock = mix(rock, rock * vec3(0.72, 0.76, 0.98), smoothstep(0.0, 1.0, UV.y / deep) * 0.75);
	rock = mix(rock, below * 0.7, smoothstep(0.55, 1.35, UV.y / deep) * 0.6);
	float moss = smoothstep(0.55, 0.7, noise3(lp * 0.7 + 2.0) + 0.25 * n.y - UV.y * 0.05);
	rock = mix(rock, mix(grass_a, rock_a, 0.35), moss * 0.55);
	// the grass hangs over the edge in locks
	float lock = 0.22 + 0.5 * noise2(vec2(UV.x * 1.3, 1.0)) + 0.38 * pow(noise2(vec2(UV.x * 4.2, 7.0)), 2.0);
	lock = mix(lock, 0.12, bare);
	float hang = 1.0 - smoothstep(lock - 0.035, lock, UV.y);
	vec3 fringe = mix(grass_a * 0.8, grass_b, 1.0 - UV.y / max(lock, 0.05));
	fringe = mix(fringe, flag * 0.8, bare);
	float side = 1.0 - smoothstep(0.52, 0.72, n.y);
	vec3 col = mix(upper, mix(rock * mix(0.62, 1.0, smoothstep(lock, lock + 0.5, UV.y)), fringe, hang), side);
	// relief
	float h = mix(fine * 0.05 * (1.0 - way) + way * (slab * 0.05), lump * 0.5 + band * 0.22 - crack * 0.16, side * (1.0 - hang)) + bare * (1.0 - side) * smoothstep(0.0, 0.1, big.x) * 0.06;
	vec3 px = dFdx(VERTEX), py = dFdy(VERTEX);
	float hx = dFdx(h), hy = dFdy(h);
	vec3 r1 = cross(py, NORMAL), r2 = cross(NORMAL, px);
	float det = dot(px, r1);
	NORMAL = normalize(abs(det) * NORMAL - 0.75 * sign(det) * (hx * r1 + hy * r2));
	col = mix(col, vec3(0.93, 0.95, 1.0), snow * smoothstep(0.5, 0.8, n.y));
	ALBEDO = col * mix(1.0, 0.72, wet);
	ROUGHNESS = mix(0.95, 0.4, wet);
	SPECULAR = 0.2;
	BACKLIGHT = vec3(0.0);
}
