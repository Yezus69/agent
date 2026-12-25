shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled, skip_vertex_transform;
// Things in the air for look.gd: rain, snow, leaves, dust, embers, fireflies. One mesh of many small faces that travels with the
// eye; where each one is follows from the time alone, so it always rains already and nothing has to be simulated.

uniform vec3 box = vec3(24.0, 12.0, 24.0); // around the eye
uniform vec3 fall = vec3(0.0, -9.0, 0.0);
uniform vec2 size = vec2(0.012, 0.35);
uniform float swing = 0.0; // sideways, metres
uniform float turn = 0.0; // tumbling
uniform int form = 0; // 0 streak, 1 soft dot, 2 flake, 3 leaf, 4 firefly
uniform vec4 color : source_color = vec4(0.8, 0.88, 1.0, 0.35);
uniform vec4 color_b : source_color = vec4(0.8, 0.88, 1.0, 0.35);
uniform float power = 1.0;
uniform float share = 1.0; // of all faces shown
uniform vec3 room_from[8];
uniform vec3 room_to[8];
uniform int rooms = 0;
uniform float indoors = 0.0; // 1: only inside the rooms, 0: only outside, 2: everywhere

varying vec4 tint;

void vertex() {
	vec4 luck = CUSTOM0;
	vec3 low = CAMERA_POSITION_WORLD - box * 0.5;
	vec3 speed = fall * (0.75 + 0.5 * luck.w);
	vec3 p = low + mod(luck.xyz * box + speed * TIME - low, box);
	float t = TIME * (0.6 + 0.8 * luck.w) + luck.x * 40.0;
	p += swing * vec3(sin(t * 1.7 + luck.y * 9.0), 0.35 * sin(t * 1.1 + luck.z * 9.0), cos(t * 1.3 + luck.z * 9.0));
	bool in_room = false;
	for (int i = 0; i < rooms; i++) {
		in_room = in_room || (all(greaterThan(p, room_from[i])) && all(lessThan(p, room_to[i])));
	}
	vec3 to_eye = CAMERA_POSITION_WORLD - p;
	float away = length(to_eye);
	float shown = step(luck.w, share) * (indoors > 1.5 ? 1.0 : float(in_room == (indoors > 0.5)));
	vec3 side = normalize(cross(vec3(0.0, 1.0, 0.0), to_eye) + vec3(0.0001, 0.0, 0.0));
	vec3 up = normalize(cross(to_eye, side));
	if (form == 0) {
		up = normalize(speed);
		side = normalize(cross(up, to_eye));
	} else if (turn > 0.0) {
		float a = t * turn, b = t * turn * 0.7 + luck.y * 6.0;
		vec3 x = vec3(cos(a), sin(a) * 0.6, sin(a) * 0.8);
		vec3 y = normalize(cross(x, vec3(sin(b), cos(b), 0.3)));
		side = normalize(x);
		up = y;
	}
	vec2 s = size * (0.7 + 0.6 * luck.y);
	s.x = max(s.x, away * 0.0011); // never thinner than about half a dot
	p += (side * VERTEX.x * s.x + up * VERTEX.y * s.y) * shown;
	tint = mix(color, color_b, step(0.5, fract(luck.x * 7.0 + luck.y * 3.0)));
	tint.a *= smoothstep(0.4, 1.6, away) * smoothstep(box.x * 0.5, box.x * 0.32, length(to_eye.xz)) * shown * min(1.0, size.x * (0.7 + 0.6 * luck.y) / (away * 0.0011) + 0.35);
	if (form == 4) {
		tint.a *= smoothstep(0.2, 0.9, sin(t * 2.0 + luck.z * 30.0));
	}
	VERTEX = (VIEW_MATRIX * vec4(p, 1.0)).xyz;
	NORMAL = vec3(0.0, 0.0, 1.0);
}

void fragment() {
	vec2 q = UV * 2.0 - 1.0;
	float r = length(q);
	float a = 1.0;
	if (form == 0) {
		a = (1.0 - q.y * q.y) * (1.0 - abs(q.x));
	} else if (form == 1) {
		a = smoothstep(1.0, 0.1, r);
	} else if (form == 2) {
		a = smoothstep(1.0, 0.45, r);
	} else if (form == 3) {
		a = step(abs(q.x), 0.62 * (1.0 - q.y * q.y) * (1.0 - 0.3 * q.y));
	} else {
		a = smoothstep(1.0, 0.0, r) * 0.35 + smoothstep(0.35, 0.1, r);
	}
	ALBEDO = tint.rgb * power;
	ALPHA = clamp(tint.a * a, 0.0, 1.0);
}
