shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;
// eggs, batter, butter, honey: a round pool (or a lump) whose looks follow from a few numbers. The grain comes from two small pictures
// made at the start (food.gd), sixteen cells across, so that the card has little to work out. All sizes are metres
instance uniform float firm = 0.0;   // 0 liquid, 1 set
instance uniform float curd = 0.0;   // how much it has been stirred while setting
instance uniform float burnt = 0.0;  // 0 none, 0.4 brown spots, 1 black
instance uniform float froth = 0.0;  // bubbles
instance uniform vec4 tint : source_color = vec4(0.98, 0.78, 0.25, 1.0);
instance uniform float thick = 0.012; // height of the lumps
instance uniform float swirl = 0.0;
uniform sampler2D grain : repeat_enable, filter_linear_mipmap;  // soft clouds
uniform sampler2D foam : repeat_enable, filter_linear_mipmap;  // 0 in the middle of a bubble, 1 at its rim
varying vec3 q;
float high(vec2 p) {
	float a = textureLod(grain, p * 2.3, 0.0).r;
	float b = 1.0 - textureLod(foam, p * 2.9 + 0.3, 0.0).r;
	float c = 1.0 - textureLod(foam, p * 5.2 + 0.7, 0.0).r;
	float lumps = 0.35 * a + 0.55 * b * b + 0.2 * c * c;
	float skin = 0.12 * textureLod(grain, p * 1.1 + 0.4, 0.0).r;  // a little of it even when nobody has stirred
	return thick * (mix(skin, lumps, curd * firm) + 0.3 * froth * c * c);
}
vec2 turn(vec2 p) {
	float a = 2.4 * sin(swirl * 1.1) * (1.0 - smoothstep(0.015, 0.11, length(p)));  // forth and back, as one stirs
	return mat2(vec2(cos(a), sin(a)), vec2(-sin(a), cos(a))) * p;
}
void vertex() {
	q = vec3(VERTEX.x * length(MODEL_MATRIX[0].xyz), VERTEX.y, VERTEX.z * length(MODEL_MATRIX[2].xyz));
	VERTEX.y += high(turn(q.xz)) * step(0.5, NORMAL.y);
}
void fragment() {
	vec2 p = turn(q.xz);
	const float e = 0.0022;
	float h0 = high(p);
	vec3 n = normalize(vec3(h0 - high(p + vec2(e, 0.0)), e, h0 - high(p + vec2(0.0, e))));
	NORMAL = normalize(mat3(VIEW_MATRIX) * mat3(normalize(MODEL_MATRIX[0].xyz), normalize(MODEL_MATRIX[1].xyz), normalize(MODEL_MATRIX[2].xyz)) * n);
	float clouds = texture(grain, p * 1.7 + 0.13).r;
	float fine = texture(foam, p * 9.0).r;
	float wide = texture(foam, p * 4.6 + 0.21).r;
	float rim = smoothstep(0.42, 0.62, fine) + smoothstep(0.5, 0.7, wide);  // the walls between bubbles
	float mid = smoothstep(0.2, 0.05, wide);  // light in the middle of the big ones
	vec3 c = tint.rgb;
	c = mix(c, c * 1.04 + vec3(0.03, 0.03, 0.02), firm * 0.5);
	c *= 0.74 + 0.5 * clouds;
	c *= 1.0 - 0.45 * curd * firm * smoothstep(0.35, 0.75, texture(foam, p * 2.9 + 0.3).r);  // darker in the folds
	float patches = smoothstep(0.62 - 0.6 * froth, 0.9 - 0.45 * froth, texture(grain, p * 2.4 + 0.6).r);
	c = mix(c, vec3(1.0, 0.95, 0.8), clamp(froth * 1.3, 0.0, 1.0) * patches * clamp(0.35 + 0.65 * rim + 0.5 * mid, 0.0, 1.0));
	float spots = smoothstep(0.62 - 0.5 * burnt, 0.85 - 0.35 * burnt, texture(grain, p * 2.6 + 0.25).r + 0.35 * burnt);
	c = mix(c, vec3(0.5, 0.24, 0.06), spots * smoothstep(0.0, 0.35, burnt));
	c = mix(c, vec3(0.045, 0.03, 0.022), smoothstep(0.55, 1.0, burnt) * (0.5 + 0.5 * spots));
	ALBEDO = c;
	ROUGHNESS = mix(0.2, 0.42, firm) + 0.3 * burnt + 0.2 * froth;
	SPECULAR = 0.5;
}
