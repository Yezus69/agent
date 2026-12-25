// The sea and the river: long swell, crossing ripples, clear over the sand, lace of foam that rolls up the beach.
shader_type spatial;
render_mode cull_disabled, depth_draw_always;
uniform vec3 deep : source_color = vec3(0.02, 0.16, 0.22);
uniform vec3 shallow : source_color = vec3(0.12, 0.45, 0.45);
uniform float clear = 3.0;  // metres one sees down
uniform float waves = 1.0;
uniform vec2 flow = vec2(0.0);  // metres a second
uniform float foam = 1.0;
uniform sampler2D depth_picture : hint_depth_texture, filter_nearest, repeat_disable;
varying vec3 wp;

vec2 hash(vec2 p) {
	return -1.0 + 2.0 * fract(sin(vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)))) * 43758.5453);
}

// Smooth noise and its slope.
vec3 noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
	vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
	vec2 ga = hash(i), gb = hash(i + vec2(1, 0)), gc = hash(i + vec2(0, 1)), gd = hash(i + vec2(1, 1));
	float a = dot(ga, f), b = dot(gb, f - vec2(1, 0)), c = dot(gc, f - vec2(0, 1)), d = dot(gd, f - vec2(1, 1));
	float k = a - b - c + d;
	return vec3(a + u.x * (b - a) + u.y * (c - a) + u.x * u.y * k, ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd) + du * (u.yx * k + vec2(b, c) - a));
}

// Height and slope of the water here.
vec3 swell(vec2 p, float calm) {
	const mat2 r = mat2(vec2(0.79, 0.61), vec2(-0.61, 0.79));
	vec3 s = vec3(0.0);
	float t = TIME;
	vec2 q = p - flow * t;
	float bend = noise(p * 0.09).x * 3.0;
	vec4 w[3] = {vec4(0.94, 0.34, 0.62, 0.075), vec4(0.55, 0.83, 0.95, 0.05), vec4(-0.4, 0.92, 1.45, 0.028)};
	for (int i = 0; i < 3; i++) {
		float ph = dot(w[i].xy, p) * w[i].z + t * (0.7 + 0.35 * float(i)) + bend;
		s += calm * w[i].w * vec3(sin(ph), cos(ph) * w[i].z * w[i].xy);
	}
	float a = 0.17, f = 0.62;
	vec2 drift = vec2(0.23, 0.16) * t;
	for (int i = 0; i < 4; i++) {
		vec3 n = noise(q * f + drift);
		s.x += a * n.x;
		s.yz += a * f * n.yz;
		q = r * q;
		drift = -drift.yx * 1.35;
		f *= 1.9;
		a *= 0.46;
	}
	return s;
}

void vertex() {
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	float still = clamp(length(flow) * 3.0, 0.0, 1.0);
	vec3 s = swell(wp.xz, 1.0 - still);
	float far = length(VERTEX);
	vec3 n = normalize(vec3(-s.y * waves * 1.6, 1.0 + far * 0.012, -s.z * waves * 1.6));
	NORMAL = normalize((VIEW_MATRIX * vec4(n, 0.0)).xyz) * (FRONT_FACING ? 1.0 : -1.0);
	float d = texture(depth_picture, SCREEN_UV).r;
	vec4 v = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, d, 1.0);
	float thick = max(0.0, VERTEX.z - v.z / v.w);
	float down = thick * abs(dot(normalize(VERTEX), (VIEW_MATRIX * vec4(0, 1, 0, 0)).xyz)) + 0.08 * thick;
	float k = 1.0 - exp(-down / clear * 1.5);
	vec2 q = wp.xz - flow * TIME;
	float a = noise(q * 1.7 + vec2(TIME * 0.12, -TIME * 0.09)).x;
	float b = noise(q * 4.3 - vec2(TIME * 0.2, TIME * 0.05)).x;
	float lace = smoothstep(0.62, 0.98, 1.0 - 2.6 * abs(a + 0.45 * b));
	float roll = smoothstep(0.35, 0.95, sin(down * 11.0 + TIME * 1.15 + a * 2.4)) * smoothstep(0.62, 0.12, down);
	float reach = (0.055 + 0.03 * sin(TIME * 0.75 + 2.5 * a) + 0.13 * a + 0.05 * b) * (1.0 - still);  // how far the wash runs up just now
	float sea = smoothstep(0.0, 0.03, down - reach);
	float edge = smoothstep(0.16, 0.02, down - reach) * 0.75;
	float white = foam * clamp(edge + roll * (0.35 + 0.65 * lace) * (1.0 - 0.6 * still) + lace * smoothstep(0.75, 0.15, down) * 0.55, 0.0, 1.0);
	white += foam * smoothstep(0.16, 0.34, s.x * waves * (1.0 - still)) * (0.25 + 0.75 * lace) * smoothstep(0.9, 2.2, waves) + 0.35 * still * lace * smoothstep(0.15, 0.4, a + 0.4);
	vec3 body = mix(shallow, deep, k);
	body = mix(body, shallow * 1.25, clamp(s.x * 1.6, 0.0, 0.35) * (1.0 - 0.6 * k));
	ALBEDO = mix(body, vec3(0.93, 0.97, 1.0), clamp(white, 0.0, 0.92));
	float rim = pow(1.0 - clamp(dot(normalize(VIEW), NORMAL), 0.0, 1.0), 4.0);
	ALPHA = clamp(0.3 + 0.68 * k + white + 0.3 * rim, 0.0, 0.985) * mix(sea, smoothstep(0.0, 0.05, thick), still);
	ROUGHNESS = mix(0.07, 0.6, clamp(white, 0.0, 1.0));
	METALLIC = 0.0;
	SPECULAR = 0.6;
}
