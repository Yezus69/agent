// Ground of place_land.gd: up to five surfaces laid over each other by slope, height and painted ways.
shader_type spatial;
render_mode cull_back;
uniform sampler2D flat_a : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D flat_n : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D steep_a : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D steep_n : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D path_a : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D path_n : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D shore_a : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D top_a : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D mask : filter_linear, repeat_disable, hint_default_black;
uniform vec4 area = vec4(0.0, 0.0, 1.0, 1.0);  // x, z, width, depth of the painted part
uniform vec4 scale_a = vec4(0.4, 0.3, 0.4, 0.3);  // repeats per metre of flat, steep, path, shore
uniform vec3 flat_tint = vec3(1.0);
uniform vec3 flat_tint2 = vec3(1.0);
uniform vec3 steep_tint = vec3(1.0);
uniform vec3 path_tint = vec3(1.0);
uniform float shore = -1000.0;  // below this height the shore surface lies
uniform float top = 1000.0;  // above this height the top surface (snow) lies
uniform float steep0 = 0.22;  // where rock begins and where it is all rock (0 level, 1 upright)
uniform float steep1 = 0.38;
uniform float bump = 0.8;
uniform float wet = 0.0;  // rain and snow, set by look.gd
uniform float snow = 0.0;
varying vec3 wp;
varying vec3 wn;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

void vertex() {
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	wn = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

vec3 often(sampler2D t, vec2 u, float away) {  // two sizes of the same picture, and only its mean colour far away, so that the repeat is not seen
	return mix(mix(texture(t, u).rgb, texture(t, u.yx * 0.31 + 0.37).rgb, 0.42), textureLod(t, u, 8.0).rgb, away);
}

void fragment() {
	vec3 n = normalize(wn);
	float away = 0.8 * smoothstep(15.0, 90.0, distance(CAMERA_POSITION_WORLD, wp));
	float far = noise(wp.xz * 0.06) * 0.65 + noise(wp.xz * 0.23) * 0.35;
	float rough = noise(wp.xz * 1.3) * 0.6 + noise(wp.xz * 4.1) * 0.4;
	vec4 m = texture(mask, (wp.xz - area.xy) / area.zw);
	vec3 col = often(flat_a, wp.xz * scale_a.x, away) * mix(flat_tint, flat_tint2, smoothstep(0.3, 0.7, far));
	vec2 tn = texture(flat_n, wp.xz * scale_a.x).xy * 2.0 - 1.0;
	float low = smoothstep(shore + 1.2, shore + 0.2, wp.y + (rough - 0.5) * 1.0);
	col = mix(col, often(shore_a, wp.xz * scale_a.w, away), low);
	float damp = max(smoothstep(shore + 0.1, shore - 0.5, wp.y), wet * 0.6);
	float way = smoothstep(0.35, 0.65, m.r + (rough - 0.5) * 0.45 * step(0.02, m.r));
	col = mix(col, often(path_a, wp.xz * scale_a.z, away) * path_tint, way);
	tn = mix(tn, texture(path_n, wp.xz * scale_a.z).xy * 2.0 - 1.0, way);
	float slope = 1.0 - n.y;
	float rock = smoothstep(steep0, steep1, slope + (rough - 0.5) * 0.16) * (1.0 - 0.7 * way);
	vec3 w = pow(abs(n), vec3(3.0));
	w /= w.x + w.y + w.z;
	vec3 stone = texture(steep_a, wp.zy * vec2(1, -1) * scale_a.y).rgb * w.x + texture(steep_a, wp.xy * vec2(1, -1) * scale_a.y).rgb * w.z + texture(steep_a, wp.xz * scale_a.y).rgb * w.y;
	stone = mix(stone, texture(steep_a, vec2(wp.x + wp.z, -wp.y) * scale_a.y * 0.23).rgb, 0.35) * steep_tint;
	col = mix(col, stone, rock);
	vec2 sx = texture(steep_n, wp.zy * vec2(1, -1) * scale_a.y).xy * 2.0 - 1.0;
	vec2 sz = texture(steep_n, wp.xy * vec2(1, -1) * scale_a.y).xy * 2.0 - 1.0;
	float white = max(smoothstep(top - 1.5, top + 1.5, wp.y + (rough - 0.5) * 3.0), smoothstep(0.15, 0.6, snow + (rough - 0.5) * 0.4) * step(0.01, snow)) * smoothstep(0.42, 0.25, slope);
	col = mix(col, texture(top_a, wp.xz * 0.3).rgb, white);
	col *= 0.86 + 0.28 * noise(wp.xz * 0.5 + 7.0);
	vec3 t = vec3(tn.x, 0.0, -tn.y) * (1.0 - rock) + rock * (vec3(0.0, sx.y, sx.x) * w.x + vec3(sz.x, sz.y, 0.0) * w.z);
	n = normalize(n + t * bump * (1.0 - 0.8 * white));
	NORMAL = normalize((VIEW_MATRIX * vec4(n, 0.0)).xyz);
	ALBEDO = col * (1.0 - 0.4 * damp) * mix(0.75, 1.0, COLOR.r);
	ROUGHNESS = mix(0.95, 0.35, damp);
	SPECULAR = 0.3;
}
