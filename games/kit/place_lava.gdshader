// Lava: a dark crust drifting over glowing rock.
shader_type spatial;
render_mode cull_disabled;
uniform vec2 flow = vec2(0.15, 0.05);
uniform vec3 hot : source_color = vec3(1.0, 0.42, 0.06);
uniform vec3 crust : source_color = vec3(0.09, 0.03, 0.02);
varying vec3 wp;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float layers(vec2 p) { return noise(p) * 0.5 + noise(p * 2.1 + 3.0) * 0.3 + noise(p * 4.7 + 9.0) * 0.2; }
void vertex() { wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; }
void fragment() {
	vec2 p = wp.xz * 0.35 - flow * TIME;
	vec2 q = vec2(layers(p + TIME * 0.03), layers(p + 5.2));
	float h = layers(p * 1.6 + q * 1.8);
	float vein = pow(1.0 - abs(h * 2.0 - 1.0), 5.0);
	float glow = clamp(vein * 1.2 + smoothstep(0.55, 0.75, h) * 0.55, 0.0, 1.3);
	ALBEDO = mix(crust, hot, glow);
	EMISSION = hot * glow * (2.0 + 0.5 * sin(TIME * 1.3 + h * 9.0)) + vec3(1.0, 0.75, 0.2) * pow(glow, 4.0);
	ROUGHNESS = 0.85;
}
