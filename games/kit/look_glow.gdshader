shader_type spatial;
render_mode unshaded, blend_add, depth_draw_never, cull_disabled, shadows_disabled, fog_disabled;
// Shining things without a body for look.gd: flames, halos, rings on the ground, beams of light, the trail of a blade.

instance uniform vec4 color : source_color = vec4(1.0, 0.55, 0.15, 1.0);
instance uniform vec4 hot : source_color = vec4(1.0, 0.9, 0.6, 1.0);
instance uniform float power = 1.0;
instance uniform float form = 0.0; // 0 flame, 1 halo, 2 ring on the ground, 3 beam, 4 blade trail, 5 bolt or tube
instance uniform float luck = 0.0;
instance uniform float age = 0.0; // 0 to 1, for the blade trail
instance uniform vec2 big = vec2(1.0);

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
	POSITION = PROJECTION_MATRIX * MODELVIEW_MATRIX * vec4(VERTEX, 1.0);
	if (form > 1.5 && form < 2.5) {
		POSITION.z *= 1.03; // a little nearer, so that rough ground does not swallow it
	}
	if (form < 1.5) { // turned to the eye; a flame stays upright
		vec3 at = MODEL_MATRIX[3].xyz;
		vec3 to_eye = normalize(CAMERA_POSITION_WORLD - at);
		vec3 side = normalize(cross(vec3(0.0, 1.0, 0.0), to_eye));
		vec3 up = form < 0.5 ? normalize(mix(vec3(0.0, 1.0, 0.0), cross(to_eye, side), 0.4)) : cross(to_eye, side);
		float s = length(MODEL_MATRIX[1].xyz);
		vec3 p = at + s * (side * VERTEX.x * big.x + up * (VERTEX.y + (form < 0.5 ? 0.42 : 0.0)) * big.y) + to_eye * 0.03;
		POSITION = PROJECTION_MATRIX * VIEW_MATRIX * vec4(p, 1.0);
	}
}

void fragment() {
	vec2 q = UV * 2.0 - 1.0;
	float a = 0.0;
	vec3 c = color.rgb;
	if (form < 0.5) {
		float h = 1.0 - UV.y; // 0 at the foot
		float t = TIME * 2.2 + luck * 10.0;
		float bent = (lumps(vec2(luck * 9.0, h * 2.4 - t)) - 0.5) * 0.7 * h;
		float x = q.x + bent;
		float wide = 0.62 * sqrt(max(h, 0.0) * 2.6) * pow(1.0 - h, 0.75) + 0.02;
		float n = lumps(vec2(x * 2.6 + luck * 7.0, h * 3.2 - t * 1.7));
		a = smoothstep(wide, wide * 0.35, abs(x) + 0.28 * n * h) * smoothstep(1.0, 0.75, h) * smoothstep(0.0, 0.05, h);
		c = mix(color.rgb, hot.rgb, smoothstep(0.25, 0.95, a * (1.25 - h)));
		a = a * (1.4 - 0.5 * h);
	} else if (form < 1.5) {
		float r = length(q);
		a = pow(max(1.0 - r, 0.0), 2.2);
	} else if (form < 2.5) {
		float r = length(q);
		float t = fract(TIME * 0.7 + luck);
		a = smoothstep(0.10, 0.0, abs(r - 0.82)) + 0.5 * smoothstep(0.08, 0.0, abs(r - 0.82 * t)) * (1.0 - t) + 0.22 * smoothstep(0.85, 0.2, r);
		a *= smoothstep(1.0, 0.93, r);
	} else if (form < 3.5) { // open at the near end, gone at the far one
		float dust = 0.7 + 0.6 * lumps(vec2(UV.x * 7.0 + luck * 5.0, UV.y * 2.0 - TIME * 0.07));
		a = smoothstep(0.0, 0.25, UV.x) * smoothstep(1.0, 0.75, UV.x) * pow(1.0 - UV.y, 1.3) * dust;
		float side = abs(dot(NORMAL, VIEW));
		a *= smoothstep(0.02, 0.45, side);
	} else if (form < 4.5) {
		float head = age * 1.5;
		float along = UV.x;
		a = smoothstep(head - 0.75, head, along) * step(along, head) * smoothstep(0.0, 0.25, UV.y) * smoothstep(1.0, 0.93, UV.y) * (1.0 - smoothstep(0.55, 1.0, age));
		c = mix(color.rgb, hot.rgb, pow(UV.y, 3.0));
	} else {
		a = 1.0;
		c = mix(color.rgb, hot.rgb, 0.5);
	}
	ALBEDO = c * power;
	ALPHA = clamp(a * color.a, 0.0, 1.0);
}
