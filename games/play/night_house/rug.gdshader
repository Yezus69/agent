shader_type spatial;
// A woven carpet: borders and medallions from its own width and length (UV2-like in the colour of the instance), worn in the middle.
instance uniform vec2 size = vec2(2.0, 3.0);
instance uniform vec4 tone_a : source_color = vec4(0.35, 0.05, 0.05, 1.0);
instance uniform vec4 tone_b : source_color = vec4(0.62, 0.45, 0.2, 1.0);
instance uniform vec4 tone_c : source_color = vec4(0.08, 0.09, 0.16, 1.0);
uniform sampler2D weave : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
void fragment() {
	vec2 p = UV * size;
	vec2 e = min(p, size - p);
	float edge = min(e.x, e.y);
	float px = max(fwidth(p.x), fwidth(p.y)) + 0.002;
	vec3 c = tone_a.rgb;
	// field: a net of diamonds with a flower in each
	vec2 k = vec2(p.x + p.y, p.x - p.y) / 0.42;
	vec2 g = abs(fract(k) - 0.5);
	float net = 1.0 - smoothstep(0.03, 0.03 + px * 3.0, min(g.x, g.y));
	vec2 q = (fract(k + 0.5) - 0.5) * 2.0;
	float a = atan(q.y, q.x);
	float fl = length(q) - 0.36 - 0.13 * cos(4.0 * a);
	c = mix(c, tone_b.rgb, net * 0.55);
	c = mix(c, tone_c.rgb, 1.0 - smoothstep(-0.03, 0.03, fl));
	c = mix(c, tone_b.rgb, 1.0 - smoothstep(-0.03, 0.03, fl + 0.22));
	// borders
	float along = e.x < e.y ? p.y : p.x;
	float wave = abs(fract(along / 0.16) - 0.5) * 2.0;
	vec3 band = mix(tone_c.rgb, tone_b.rgb, smoothstep(0.45, 0.55, wave) * step(0.09, edge) * step(edge, 0.17));
	c = mix(band, c, smoothstep(0.24, 0.24 + px, edge));
	c = mix(c, tone_b.rgb, smoothstep(0.22, 0.22 + px, edge) - smoothstep(0.245, 0.245 + px, edge));
	c = mix(tone_b.rgb * 0.8, c, smoothstep(0.03, 0.03 + px, edge));
	float worn = noise(p * 1.7) * 0.6 + noise(p * 6.0) * 0.4;
	c *= 0.55 + 0.75 * worn;
	c *= 0.75 + 0.5 * texture(weave, p / 0.5).r;
	ALBEDO = c;
	ROUGHNESS = 1.0;
	SPECULAR = 0.05;
}
