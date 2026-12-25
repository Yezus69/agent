shader_type sky;
// The sky of look.gd: a drawn one (colours from top to horizon, sun, moon, stars, drifting clouds, a planet, northern lights)
// or a panorama photo, both with the same sun, haze and lightning.

uniform vec3 top : source_color = vec3(0.12, 0.36, 0.8);
uniform vec3 side : source_color = vec3(0.65, 0.8, 0.95);
uniform vec3 ground : source_color = vec3(0.3, 0.3, 0.28);
uniform float bright = 1.0;
uniform float fall = 2.2; // how fast the horizon colour gives way to the top
uniform vec3 sun_way = vec3(0.0, 0.5, -0.8);
uniform vec3 sun_color : source_color = vec3(1.0, 0.95, 0.85);
uniform float sun_size = 0.03;
uniform float sun_glow = 0.6;
uniform float moon = 0.0; // 1: the sun is a moon
uniform float stars = 0.0;
uniform float cover = 0.4; // share of the sky under clouds
uniform float softness = 0.35; // 0.02 drawn with an edge, 0.4 like cotton
uniform float cloud_size = 1.0;
uniform vec3 cloud_lit : source_color = vec3(1.0);
uniform vec3 cloud_dark : source_color = vec3(0.55, 0.6, 0.7);
uniform vec2 wind = vec2(0.01, 0.004);
uniform float planet = 0.0;
uniform vec3 planet_way = vec3(0.6, 0.35, -0.6);
uniform vec3 planet_color : source_color = vec3(0.8, 0.5, 0.4);
uniform float nebula = 0.0;
uniform float lights = 0.0; // northern lights
uniform float flash = 0.0; // lightning
uniform float inside = 0.0; // 1: the soft light is that of a room (the three colours below); the sky is only seen through windows
uniform vec3 room_top : source_color = vec3(0.5);
uniform vec3 room_side : source_color = vec3(0.5);
uniform vec3 room_ground : source_color = vec3(0.5);
uniform float room_light = 0.6;
uniform sampler2D photo : filter_linear, repeat_enable, hint_default_black;
uniform float photo_light = 0.0; // 0: drawn
uniform float photo_turn = 0.0;
uniform vec3 photo_tint : source_color = vec3(1.0);

float chance(vec2 p) { // whole numbers inside, so that neighbours agree to the last bit
	uvec2 v = floatBitsToUint(p) * 1664525u + 1013904223u;
	v.x += v.y * 1664525u;
	v.y += v.x * 1664525u;
	v ^= v >> 16u;
	v.x += v.y * 1664525u;
	v.y += v.x * 1664525u;
	v ^= v >> 16u;
	return float(v.x >> 8u) / 16777216.0;
}

float bumps(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(chance(i), chance(i + vec2(1, 0)), f.x), mix(chance(i + vec2(0, 1)), chance(i + vec2(1, 1)), f.x), f.y);
}

float waves(vec2 p) { // smoother than bumps, without a grid to be seen
	vec2 i = floor(p), f = fract(p);
	vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
	vec4 a = TAU * vec4(chance(i), chance(i + vec2(1, 0)), chance(i + vec2(0, 1)), chance(i + vec2(1, 1)));
	float low = mix(dot(vec2(cos(a.x), sin(a.x)), f), dot(vec2(cos(a.y), sin(a.y)), f - vec2(1, 0)), u.x);
	float high = mix(dot(vec2(cos(a.z), sin(a.z)), f - vec2(0, 1)), dot(vec2(cos(a.w), sin(a.w)), f - vec2(1, 1)), u.x);
	return 0.5 + 0.75 * mix(low, high, u.y);
}

float cloud(vec2 p, int n) {
	float s = 0.0, a = 0.5;
	p += 0.35 * vec2(waves(p * 0.8 + 11.0), waves(p * 0.8 + 47.0));
	for (int i = 0; i < n; i++) {
		s += a * waves(p);
		p = mat2(vec2(1.62, 1.17), vec2(-1.17, 1.62)) * p + 3.7;
		a *= 0.5;
	}
	return s;
}

float star(vec3 d, float n) {
	vec3 q = d * n;
	vec3 c = floor(q);
	float h = chance(c.xy + c.z * 17.3);
	vec3 at = c + 0.3 + 0.4 * vec3(chance(c.yz + 3.1), chance(c.zx + 7.7), chance(c.xy + 5.5));
	float r = length(q - normalize(at) * n);
	float big = pow(chance(c.zy + 9.2), 6.0);
	return step(0.965, h) * smoothstep(0.16 + 0.3 * big, 0.0, r) * (0.35 + 2.5 * big) * (0.75 + 0.25 * sin(TIME * (1.0 + 4.0 * h) + h * 99.0));
}

void sky() {
	vec3 d = EYEDIR;
	float high = 1.0 - clamp(d.y, 0.0, 1.0);
	if (inside > 0.5 && AT_CUBEMAP_PASS) {
		COLOR = room_light * (d.y > 0.0 ? mix(room_side, room_top, smoothstep(0.0, 0.7, d.y)) : mix(room_side, room_ground, smoothstep(0.0, 0.7, -d.y)));
	} else {
		vec3 c = mix(top, side, pow(high, fall));
		float near = dot(d, sun_way);
		float s = max(near, 0.0);
		vec3 halo = sun_color * sun_glow * (0.22 * pow(s, 6.0) + 0.4 * pow(s, 60.0) + 0.5 * pow(s, 600.0));
		if (photo_light > 0.0) {
			float a = atan(d.x, -d.z) + photo_turn;
			c = textureLod(photo, vec2(a / TAU + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI), 0.0).rgb * photo_tint * photo_light;
			c = min(c, vec3(AT_CUBEMAP_PASS ? 2.0 : 5.0));
			c += stars * 0.8 * star(d, 90.0) * smoothstep(0.0, 0.2, d.y);
		} else {
			vec2 p = d.xz / (max(d.y, 0.0) + 0.2) * 1.5 / cloud_size;
			vec2 move = wind * TIME;
			float thick = 0.0, lit = 0.0;
			if (cover > 0.0 && d.y > 0.0) {
				float n = cloud(p + move, AT_CUBEMAP_PASS ? 2 : 5);
				float edge = 0.66 - 0.46 * cover;
				thick = smoothstep(edge, edge + softness, n);
				float toward = cloud(p + move + normalize(sun_way.xz + 0.001) * 0.22, AT_CUBEMAP_PASS ? 2 : 4);
				lit = clamp(0.62 + (n - toward) * 4.0 - 0.45 * smoothstep(edge, edge + 0.35, n), 0.0, 1.0);
				if (softness < 0.1) {
					lit = smoothstep(0.42, 0.5, lit);
				}
				thick *= smoothstep(0.0, 0.09, d.y);
			}
			if (stars > 0.0 && !AT_CUBEMAP_PASS) {
				float band = nebula * smoothstep(0.35, 0.75, cloud(d.xy * 3.0 + d.z * 2.0, 4)) * exp(-6.0 * pow(dot(d, normalize(vec3(0.5, 0.45, 0.7))), 2.0));
				c += stars * (star(d, 60.0) + star(d.zxy, 110.0) * (0.6 + 2.0 * band)) * (1.0 - thick) * smoothstep(-0.05, 0.25, d.y + nebula);
				c += band * stars * mix(vec3(0.1, 0.12, 0.25), vec3(0.4, 0.15, 0.35), bumps(d.yx * 5.0));
			}
			if (planet > 0.0) {
				vec3 w = normalize(planet_way);
				vec3 x = normalize(cross(w, vec3(0, 1, 0))), y = cross(x, w);
				vec2 q = vec2(dot(d, x), dot(d, y)) / planet;
				float r = length(q);
				if (dot(d, w) > 0.0 && r < 1.0) {
					vec3 n = vec3(q, sqrt(1.0 - r * r));
					float shine = clamp(dot(n, normalize(vec3(-0.6, 0.6, 0.45))), 0.0, 1.0);
					vec3 stripes = planet_color * (0.75 + 0.5 * cloud(vec2(q.x * 1.5, q.y * 7.0 + 0.6 * bumps(q * 4.0)), 3));
					c = mix(c, c * 0.35 + stripes * shine, smoothstep(1.0, 0.97, r));
				}
			}
			if (lights > 0.0 && d.y > 0.05) {
				float w = bumps(vec2(p.x * 0.9 + TIME * 0.04, p.y * 0.35)) * 3.0;
				float veil = pow(abs(sin(p.x * 1.2 + w + TIME * 0.05)), 14.0) * smoothstep(0.05, 0.3, d.y) * smoothstep(0.95, 0.4, d.y);
				c += lights * veil * mix(vec3(0.1, 0.9, 0.5), vec3(0.5, 0.2, 0.9), smoothstep(0.2, 0.7, d.y));
			}
			c += halo;
			if (!AT_CUBEMAP_PASS && near > 0.0) { // the disc itself; the light it throws comes from the sun of the world
				float r = acos(min(near, 1.0)) / sun_size;
				float disc = smoothstep(1.0, 0.9, r);
				if (moon > 0.5) {
					vec3 x = normalize(cross(sun_way, vec3(0, 1, 0)));
					vec2 q = vec2(dot(d, x), dot(d, cross(x, sun_way))) / sun_size;
					c = mix(c, vec3(0.95, 0.97, 1.0) * (1.1 - 0.5 * smoothstep(0.35, 0.7, cloud(q * 1.7 + 4.0, 3))), disc);
				} else {
					c += disc * sun_color * 3.0;
				}
			}
			vec3 lining = halo * 1.5;
			c = mix(c, mix(cloud_dark, cloud_lit, lit) + lining + flash * 0.8, thick * 0.96);
			c = mix(c, ground, smoothstep(0.0, 0.3, -d.y));
		}
		c += flash * vec3(0.3, 0.33, 0.42);
		if (AT_CUBEMAP_PASS) { // the light of a coloured sky is much paler than the sky, or everything would have one colour
			c = mix(vec3(dot(c, vec3(0.3, 0.55, 0.15))), c, 0.5);
		}
		COLOR = c * bright;
	}
}
