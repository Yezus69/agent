// Water: waves, clear at the edge, deep colour further out, foam where it meets things.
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

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float swell(vec2 p) {
	p -= flow * TIME;
	float t = TIME * 0.8;
	float h = noise(p * 0.45 + vec2(t * 0.35, t * 0.2)) * 0.6;
	h += noise(p * 1.1 - vec2(t * 0.5, -t * 0.3)) * 0.28;
	h += noise(p * 2.7 + vec2(-t * 0.8, t * 0.9)) * 0.12;
	return h;
}

void vertex() {
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	float e = 0.12;
	float h = swell(wp.xz);
	vec2 g = vec2(swell(wp.xz + vec2(e, 0.0)) - h, swell(wp.xz + vec2(0.0, e)) - h) / e;
	float far = length(VERTEX);
	vec3 n = normalize(vec3(-g.x * waves, 1.0 + far * 0.02, -g.y * waves));
	NORMAL = normalize((VIEW_MATRIX * vec4(n, 0.0)).xyz) * (FRONT_FACING ? 1.0 : -1.0);
	float d = texture(depth_picture, SCREEN_UV).r;
	vec4 v = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, d, 1.0);
	float thick = max(0.0, VERTEX.z - v.z / v.w);
	float down = thick * abs(dot(normalize(VERTEX), (VIEW_MATRIX * vec4(0, 1, 0, 0)).xyz)) + 0.12 * thick;
	float k = 1.0 - exp(-down / clear * 1.6);
	float edge = foam * smoothstep(0.55, 0.0, down) * smoothstep(0.35, 0.75, noise(wp.xz * 3.0 - flow * TIME * 3.0 + TIME * 0.4) + 0.35 * smoothstep(0.25, 0.0, down));
	float crest = foam * 0.35 * smoothstep(0.72, 0.85, h) * step(0.2, waves);
	ALBEDO = mix(mix(shallow, deep, k), vec3(0.92, 0.97, 1.0), clamp(edge + crest, 0.0, 0.9));
	float rim = pow(1.0 - clamp(dot(normalize(VIEW), NORMAL), 0.0, 1.0), 4.0);
	ALPHA = clamp(0.35 + 0.63 * k + edge + 0.3 * rim, 0.0, 0.98) * smoothstep(0.0, 0.05, thick);
	ROUGHNESS = 0.08;
	METALLIC = 0.0;
	SPECULAR = 0.65;
}
