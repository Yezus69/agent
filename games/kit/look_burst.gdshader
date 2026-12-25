shader_type spatial;
render_mode unshaded, blend_premul_alpha, depth_draw_never, cull_disabled, shadows_disabled, skip_vertex_transform;
// Little clouds of flying bits for look.gd: dust, drops, sparks, smoke, fire, magic, confetti. The path of every bit is worked out
// from its luck and the age of the burst, so a burst is one still mesh and a handful of numbers.

instance uniform float age = 0.0;
instance uniform float life = 1.0;
instance uniform vec4 start_color : source_color = vec4(1.0);
instance uniform vec4 end_color : source_color = vec4(1.0, 1.0, 1.0, 0.0);
instance uniform vec4 speed = vec4(1.0, 3.0, 1.0, 1.0); // slowest, fastest, lift, how flat (0: only up, 1: all round, 2: along the ground)
instance uniform vec4 force = vec4(-9.0, 2.0, 3.0, 0.0); // pull, drag, turning, swirl
instance uniform vec4 size = vec4(0.1, 0.2, 1.0, 0.1); // at first, at last, stretch along the way, radius it starts from
instance uniform vec4 kind = vec4(0.0, 1.0, 1.0, 0.0); // form, share of the bits, glow power, luck
// forms: 0 soft puff, 1 spark, 2 star, 3 drop, 4 paper, 5 ring, 6 flame

varying vec4 tint;
varying float shape;
varying float turn_of;
varying float glowing;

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

float lumps(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(chance(i), chance(i + vec2(1, 0)), f.x), mix(chance(i + vec2(0, 1)), chance(i + vec2(1, 1)), f.x), f.y);
}

void vertex() {
	vec4 a = fract(CUSTOM0 + kind.w * vec4(0.731, 0.417, 0.913, 0.277));
	float mine = life * (0.55 + 0.45 * a.w);
	float t = max(age - (life - mine) * 0.3 * a.x, 0.0);
	float k = clamp(t / mine, 0.0, 1.0);
	float round_ = a.x * TAU, lift = a.y * 2.0 - 1.0;
	vec3 way = vec3(cos(round_) * sqrt(1.0 - lift * lift), lift, sin(round_) * sqrt(1.0 - lift * lift));
	way.y = speed.w > 1.5 ? abs(way.y) * 0.12 : speed.w > 0.5 ? way.y : abs(way.y);
	way.xz *= speed.w < 0.5 ? 0.45 : 1.0;
	vec3 v = normalize(way) * mix(speed.x, speed.y, a.z) + vec3(0.0, speed.z, 0.0);
	float drag = max(force.y, 0.001);
	float slow = (1.0 - exp(-drag * t)) / drag;
	vec3 p = way * size.w + v * slow + vec3(0.0, force.x * t * t * 0.5 / (1.0 + drag * 0.4 * t), 0.0);
	float s_ = sin(force.w * t), c_ = cos(force.w * t);
	p.xz = mat2(vec2(c_, s_), vec2(-s_, c_)) * p.xz;
	vec3 now = v * exp(-drag * t) + vec3(0.0, force.x * t, 0.0);
	vec4 middle = MODELVIEW_MATRIX * vec4(p, 1.0);
	vec3 along = mat3(MODELVIEW_MATRIX) * now;
	float r = mix(size.x, size.y, sqrt(k)) * (0.6 + 0.8 * a.z);
	vec2 up = vec2(0.0, 1.0);
	float long_ = 1.0;
	if (size.z > 1.0 && length(along.xy) > 0.001) {
		up = normalize(along.xy);
		long_ = 1.0 + (size.z - 1.0) * clamp(length(along) / max(speed.y, 0.1), 0.0, 1.0);
	} else {
		float turn = force.z * t * (a.y - 0.5) * 2.0 + a.x * TAU;
		up = vec2(sin(turn), cos(turn));
	}
	r *= step(a.w, kind.y) * step(t, mine) * step(0.0001, age);
	if (kind.x > 4.5 && kind.x < 5.5) { // a ring along the ground: only one face of the mesh
		vec3 flat_ = vec3(VERTEX.x, 0.0, VERTEX.y) * mix(size.x, size.y, sqrt(clamp(age / life, 0.0, 1.0))) * step(float(VERTEX_ID), 3.5);
		middle = MODELVIEW_MATRIX * vec4(flat_, 1.0);
		k = clamp(age / life, 0.0, 1.0);
	} else {
		middle.xy += (vec2(up.y, -up.x) * VERTEX.x + up * VERTEX.y * long_) * r;
	}
	tint = mix(start_color, end_color, k);
	shape = kind.x;
	glowing = kind.z;
	turn_of = a.x * 19.0;
	VERTEX = middle.xyz;
	NORMAL = vec3(0.0, 0.0, 1.0);
}

uniform sampler2D deep : hint_depth_texture, filter_nearest, repeat_disable;

void fragment() {
	vec2 q = UV * 2.0 - 1.0;
	float r = length(q);
	float a;
	float mixed = 1.0; // 1 covers what is behind, 0 only adds light
	if (shape < 0.5) {
		a = smoothstep(1.0, 0.25, r + 0.55 * (lumps(q * 2.2 + turn_of) - 0.5));
	} else if (shape < 1.5) {
		a = smoothstep(1.0, 0.0, abs(q.x)) * (1.0 - q.y * q.y);
		mixed = 0.0;
	} else if (shape < 2.5) {
		a = clamp(0.05 / (abs(q.x * q.y) * 3.0 + 0.04) - 0.12, 0.0, 1.0) * smoothstep(1.0, 0.3, r);
		mixed = 0.0;
	} else if (shape < 3.5) {
		a = smoothstep(1.0, 0.7, r);
		mixed = 0.8;
	} else if (shape < 4.5) {
		a = step(max(abs(q.x), abs(q.y) * 1.6), 0.8);
	} else if (shape < 5.5) {
		a = smoothstep(0.7, 0.9, r) * smoothstep(1.0, 0.95, r);
		mixed = 0.2;
	} else {
		a = smoothstep(1.0, 0.1, r + 0.8 * (lumps(q * 2.6 + turn_of) - 0.5));
		mixed = 0.35;
	}
	if (shape < 0.5 || shape > 5.5) { // no hard cut where a puff meets the ground
		vec4 v = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, textureLod(deep, SCREEN_UV, 0.0).r, 1.0);
		a *= clamp((VERTEX.z - v.z / v.w) / 0.25, 0.0, 1.0);
	}
	a *= tint.a;
	ALBEDO = tint.rgb * glowing;
	ALPHA = a * mixed;
	PREMUL_ALPHA_FACTOR = a;
}
