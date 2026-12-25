shader_type spatial;
// Paintings nobody has ever painted: hills under a sun, the sea, a still life, a portrait, colour fields. luck chooses.
render_mode cull_disabled;
instance uniform float luck = 0.0;
float h(float n) { return fract(sin(n * 127.1 + floor(luck) * 11.7) * 43758.5453); }
float g(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7)) + floor(luck)) * 43758.5453); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
	return mix(mix(g(i), g(i + vec2(1, 0)), f.x), mix(g(i + vec2(0, 1)), g(i + vec2(1, 1)), f.x), f.y); }
vec3 hue(float x, float s, float v) { vec3 k = abs(fract(x + vec3(0.0, 0.667, 0.333)) * 6.0 - 3.0) - 1.0; return v * mix(vec3(1.0), clamp(k, 0.0, 1.0), s); }
void fragment() {
	vec2 u = vec2(UV.x, 1.0 - UV.y);
	float stroke = noise(u * vec2(46.0, 30.0)) * 0.16 + noise(u * vec2(12.0, 90.0)) * 0.08;
	u += (vec2(noise(u * 24.0), noise(u * 24.0 + 7.0)) - 0.5) * 0.022;
	float kind = floor(h(1.0) * 5.0);
	float a = h(2.0);
	vec3 c;
	if (kind < 2.0) { // land or sea
		float line = 0.38 + 0.2 * h(3.0);
		vec3 top = hue(0.55 + 0.2 * a, 0.45, 0.62), low = hue(0.04 + 0.1 * h(4.0), 0.5, 0.95);
		c = mix(low, top, smoothstep(line, 1.0, u.y));
		vec2 s = vec2(0.2 + 0.6 * h(5.0), line + 0.12 + 0.15 * h(6.0));
		c = mix(c, vec3(1.0, 0.93, 0.7), 1.0 - smoothstep(0.05, 0.075, length((u - s) * vec2(1.35, 1.0))));
		if (kind < 1.0) {
			for (float i = 0.0; i < 4.0; i += 1.0) {
				float y = line - 0.1 * i + 0.13 * noise(vec2(u.x * (2.2 + i) + i * 9.0, i)) ;
				c = mix(c, hue(0.24 + 0.12 * h(7.0 + i), 0.45, 0.55 - 0.1 * i), step(u.y, y));
			}
		} else {
			float w = step(u.y, line);
			c = mix(c, mix(hue(0.5 + 0.1 * a, 0.6, 0.35), low * 0.8, 0.5 * noise(vec2(u.x * 6.0, u.y * 60.0))), w);
			vec2 b = (u - vec2(0.3 + 0.4 * h(8.0), line - 0.02)) * vec2(6.0, 5.0);
			c = mix(c, vec3(0.92, 0.88, 0.8), step(b.y, 1.0 - abs(b.x) * 2.0) * step(0.1, b.y));
			c = mix(c, vec3(0.25, 0.14, 0.1), step(abs(b.y), 0.1) * step(abs(b.x), 0.6));
		}
	} else if (kind < 3.0) { // a portrait before a dark ground
		c = hue(0.05 + 0.6 * a, 0.35, 0.22 + 0.12 * u.y);
		vec2 q = (u - vec2(0.5, 0.62)) * vec2(1.0, 0.8);
		float body = step(length((u - vec2(0.5, 0.02)) * vec2(1.0, 0.8)), 0.34);
		c = mix(c, hue(h(9.0), 0.55, 0.42), body);
		float hair = step(length(q - vec2(0.0, 0.03)), 0.165);
		c = mix(c, hue(0.07, 0.6, 0.15 + 0.5 * h(10.0)), hair);
		float face = step(length(q * vec2(1.25, 1.0) + vec2(0.0, 0.03)), 0.13);
		c = mix(c, mix(vec3(0.85, 0.64, 0.5), vec3(0.5, 0.33, 0.24), h(11.0)) * (1.05 - 1.6 * (q.x + 0.05)), face);
		c = mix(c, vec3(0.1), face * step(length((abs(q + vec2(0.0, 0.0)) - vec2(0.042, 0.0)) * vec2(1.0, 1.6)), 0.012));
	} else if (kind < 4.0) { // fruit on a table
		c = mix(hue(0.08 + 0.5 * a, 0.4, 0.3), hue(0.07, 0.45, 0.5), step(u.y, 0.36));
		for (float i = 0.0; i < 5.0; i += 1.0) {
			vec2 at = vec2(0.24 + 0.13 * i, 0.38 + 0.07 * h(20.0 + i));
			float r = 0.075 + 0.04 * h(30.0 + i);
			vec2 d = (u - at) * vec2(1.25, 1.0);
			float in_ = 1.0 - smoothstep(r - 0.008, r, length(d));
			c = mix(c, hue(0.02 + 0.28 * h(40.0 + i), 0.75, 0.85) * (0.75 + 3.0 * (d.y - d.x) ), in_);
		}
	} else { // fields of colour
		c = hue(a, 0.3, 0.8);
		for (float i = 0.0; i < 6.0; i += 1.0) {
			vec2 p = vec2(h(50.0 + i), h(60.0 + i)), s = 0.12 + 0.3 * vec2(h(70.0 + i), h(80.0 + i));
			c = mix(c, hue(a + 0.16 * i, 0.65, 0.35 + 0.6 * h(90.0 + i)), step(abs(u.x - p.x), s.x) * step(abs(u.y - p.y), s.y));
		}
	}
	ALBEDO = c * (0.82 + stroke);
	ROUGHNESS = 0.55;
	SPECULAR = 0.35;
}
