shader_type spatial;
// Bath water and the flood: small waves, foam where it meets something, the bottom shining through.
render_mode cull_disabled, specular_schlick_ggx;
uniform sampler2D depth_tex : hint_depth_texture, filter_nearest;
uniform sampler2D screen_tex : hint_screen_texture, filter_linear_mipmap;
uniform vec3 shallow : source_color = vec3(0.45, 0.78, 0.8);
uniform vec3 deep : source_color = vec3(0.08, 0.34, 0.42);
uniform float murk = 0.16;
uniform float foam = 0.5;
uniform float wave = 0.06;
uniform float shine = 0.35;
varying vec3 w;
float h1(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float n1(vec2 p) { vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
	return mix(mix(h1(i), h1(i + vec2(1, 0)), f.x), mix(h1(i + vec2(0, 1)), h1(i + vec2(1, 1)), f.x), f.y); }
float high(vec2 p, float t) { return n1(p * 0.45 + vec2(t * 0.35, t * 0.2)) + 0.5 * n1(p * 1.1 - vec2(t * 0.5, -t * 0.3)) + 0.22 * n1(p * 2.7 + vec2(-t * 0.8, t * 0.7)); }
void vertex() {
	w = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	VERTEX.y += (high(w.xz, TIME) - 0.85) * wave;
}
void fragment() {
	float t = TIME; float e = 0.12;
	float h = high(w.xz, t);
	vec3 n = normalize(vec3((h - high(w.xz + vec2(e, 0.0), t)) * 0.9, 1.0, (h - high(w.xz + vec2(0.0, e), t)) * 0.9));
	NORMAL = normalize((VIEW_MATRIX * vec4(n * (FRONT_FACING ? 1.0 : -1.0), 0.0)).xyz);
	float z = texture(depth_tex, SCREEN_UV).r;
	vec4 v = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, z, 1.0);
	float thick = max(0.0, length(v.xyz / v.w) - length(VERTEX));
	vec2 off = n.xz * 0.035 * clamp(thick, 0.0, 1.0);
	vec3 under = textureLod(screen_tex, SCREEN_UV + off, 0.0).rgb;
	float k = 1.0 - exp(-thick * murk);
	vec3 c = mix(under * mix(vec3(1.0), shallow, 0.5), deep, k);
	vec2 fp = w.xz * 1.5 + 0.9 * vec2(n1(w.xz * 0.9 + t * 0.25), n1(w.zx * 0.8 - t * 0.2));
	float lace = 1.0 - smoothstep(0.03, 0.16, abs(n1(fp) - 0.5));  // foam runs in thin threads
	float edge = foam * (1.0 - smoothstep(0.05, 0.5, thick)) * max(lace, 1.0 - smoothstep(0.02, 0.14, thick));
	float fr = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 4.0);
	ALBEDO = vec3(edge * 0.9);
	EMISSION = c * (1.0 - edge) * (1.0 - 0.5 * fr);
	ROUGHNESS = 0.16;
	SPECULAR = shine;
	METALLIC = 0.0;
}
