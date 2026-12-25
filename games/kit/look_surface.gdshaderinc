// Any surface of a game drawn in one of the looks of look.gd, which writes the first lines (render modes and the defines) itself.
// Everything that can be a number is one: every further kind of shader costs seconds the first time it is seen on a machine.
// STYLE: 0 as made, 1 painted, 2 cel, 3 clay, 5 early console, 6 early 32 bit, 7 flat low poly

uniform vec4 color : source_color = vec4(1.0);
uniform sampler2D tex : source_color, TEXELS, repeat_enable, hint_default_white;
uniform sampler2D tex_bumps : hint_normal, TEXELS, repeat_enable;
uniform sampler2D tex_rough : TEXELS, repeat_enable, hint_default_white;
uniform sampler2D tex_metal : TEXELS, repeat_enable, hint_default_white;
uniform sampler2D tex_shade : TEXELS, repeat_enable, hint_default_white;
uniform sampler2D tex_glow : source_color, TEXELS, repeat_enable, hint_default_black;
uniform vec4 rough_from = vec4(1.0, 0.0, 0.0, 0.0);
uniform vec4 metal_from = vec4(1.0, 0.0, 0.0, 0.0);
uniform vec4 shade_from = vec4(1.0, 0.0, 0.0, 0.0);
uniform float rough = 1.0;
uniform float metal = 0.0;
uniform float shine = 0.5;
uniform float bumps = 0.0; // 0: no bump picture
uniform float shade_light = 0.0;
uniform vec4 glow : source_color = vec4(0.0);
uniform float glow_power = 1.0;
uniform float glow_times = 0.0;
uniform vec3 uv_size = vec3(1.0);
uniform vec3 uv_shift = vec3(0.0);
uniform float cut = 0.5;
uniform float tinted = 0.0; // 1: the colours of the corners count
uniform int three_ways = 0; // the picture is laid on from three sides: 1 along the axes of the thing, 2 along those of the world
uniform float sharp = 1.0; // how fast one side gives way to the next
uniform float texels = 0.0; // the texture is shown this many dots wide, 0 as it is
uniform float alive = 0.0; // 1 for bodies that move: a light edge lifts them off the background
uniform vec3 edge_color : source_color = vec3(1.0);
uniform float wet = 0.0;
uniform float snow = 0.0;
uniform vec3 room_from[8];
uniform vec3 room_to[8];
uniform int rooms = 0;

varying vec3 place; // in the world
varying vec3 upright; // the plain normal in the world
varying vec3 way;
varying vec3 weight;
#if STYLE == 6
varying vec3 warped;
#endif
#if STYLE == 7
varying flat vec4 face;
#endif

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

float lumps3(vec3 p) { // laid on from the side the face looks to
	vec3 w = pow(abs(upright), vec3(4.0));
	return (lumps(p.xy) * w.z + lumps(p.yz + 5.1) * w.x + lumps(p.zx + 9.7) * w.y) / (w.x + w.y + w.z);
}

float outside(vec3 p) {
	for (int i = 0; i < rooms; i++) {
		if (all(greaterThan(p, room_from[i])) && all(lessThan(p, room_to[i]))) {
			return 0.0;
		}
	}
	return 1.0;
}

vec4 dots(sampler2D t, vec2 uv) {
#if STYLE == 0
	return texture(t, uv);
#elif STYLE == 5 // three neighbours are mixed, as early texture units did
	float lod = max(log2(max(float(textureSize(t, 0).x) / texels, 1.0)), textureQueryLod(t, uv).y);
	vec2 n = max(vec2(textureSize(t, 0)) / exp2(floor(lod)), vec2(1.0));
	vec2 p = uv * n - 0.5, f = fract(p);
	p = (floor(p) + 0.5) / n;
	vec4 b = textureLod(t, p + vec2(1.0, 0.0) / n, floor(lod)), c = textureLod(t, p + vec2(0.0, 1.0) / n, floor(lod));
	if (f.x + f.y < 1.0) {
		vec4 a = textureLod(t, p, floor(lod));
		return a + f.x * (b - a) + f.y * (c - a);
	}
	vec4 e = textureLod(t, p + 1.0 / n, floor(lod));
	return e + (1.0 - f.x) * (c - e) + (1.0 - f.y) * (b - e);
#else
	return textureLod(t, uv, max(log2(max(float(textureSize(t, 0).x) / max(texels, 1.0), 1.0)), textureQueryLod(t, uv).y - (STYLE == 6 ? 1.0 : 0.0)));
#endif
}

vec4 look(sampler2D t, vec2 uv) {
	if (three_ways > 0) {
		return dots(t, way.xy) * weight.z + dots(t, way.xz) * weight.y + dots(t, way.zy * vec2(-1.0, 1.0)) * weight.x;
	}
	return dots(t, uv);
}

void vertex() {
	upright = normalize(MODEL_NORMAL_MATRIX * NORMAL);
	place = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	if (three_ways > 0) {
		vec3 n = abs(three_ways == 2 ? upright : NORMAL);
		way = ((three_ways == 2 ? place : VERTEX) * uv_size + uv_shift) * vec3(1.0, -1.0, 1.0);
		weight = pow(n, vec3(sharp));
		weight /= dot(weight, vec3(1.0));
		mat3 back = three_ways == 2 ? inverse(mat3(MODEL_MATRIX)) : mat3(1.0);
		TANGENT = back * normalize(vec3(0.0, 0.0, -1.0) * n.x + vec3(1.0, 0.0, 0.0) * n.y + vec3(1.0, 0.0, 0.0) * n.z);
		BINORMAL = back * normalize(vec3(0.0, 1.0, 0.0) * n.x + vec3(0.0, 0.0, -1.0) * n.y + vec3(0.0, 1.0, 0.0) * n.z);
	} else {
		UV = UV * uv_size.xy + uv_shift.xy;
	}
#if STYLE == 7
	face = textureLod(tex, UV, max(log2(float(textureSize(tex, 0).x) / max(texels, 1.0)), 0.0));
#endif
#if STYLE == 6
	POSITION = PROJECTION_MATRIX * MODELVIEW_MATRIX * vec4(VERTEX, 1.0);
	if (!IN_SHADOW_PASS && POSITION.w > 0.1) { // corners jump from dot to dot of a small picture
		POSITION.xy = floor(POSITION.xy / POSITION.w * vec2(160.0, 120.0) + 0.5) / vec2(160.0, 120.0) * POSITION.w;
	}
	warped = vec3(UV * max(POSITION.w, 0.1), max(POSITION.w, 0.1));
#endif
}

void fragment() {
	vec2 uv = UV;
#if STYLE == 6
	uv += clamp(warped.xy / warped.z - uv, vec2(-0.05), vec2(0.05)); // textures bend a little over big faces
#endif
#if STYLE == 1
	uv += 0.004 * (vec2(lumps(uv * 60.0), lumps(uv * 60.0 + 7.0)) - 0.5);
#endif
	vec4 c = look(tex, uv);
#if STYLE == 5 || STYLE == 6 || STYLE == 1 || STYLE == 2 || STYLE == 3
	if (three_ways == 0) {
		c.a = texture(tex, uv).a; // holes in leaves stay as fine as they were made
	}
#endif
#if STYLE == 7
	c.rgb = face.rgb;
	if (three_ways > 0) { // wide ground and walls: a net of flat triangles
		vec2 q = weight.y > 0.5 ? place.xz : weight.x > 0.5 ? place.zy : place.xy;
		q = q * 0.8 + 0.35 * vec2(lumps(q * 0.9), lumps(q * 0.9 + 3.0));
		vec2 f = fract(q);
		vec2 cell = floor(q) + (f.x + f.y > 1.0 ? 0.37 : 0.0);
		c = textureLod(tex, cell * 0.31, max(log2(float(textureSize(tex, 0).x) / 6.0), 0.0));
		c.rgb *= 0.9 + 0.2 * chance(cell);
	}
#endif
	c *= color;
	c *= mix(vec4(1.0), COLOR, tinted);
	vec3 plain = normalize(cross(dFdx(VERTEX), dFdy(VERTEX)));
	plain *= sign(dot(plain, VIEW));
	float r = clamp(dot(look(tex_rough, uv), rough_from) * rough, 0.0, 1.0);
	float m = clamp(dot(look(tex_metal, uv), metal_from) * metal, 0.0, 1.0);
	float s = shine;

	// what the weather does here
	float open = wet + snow > 0.0 ? outside(place) * (1.0 - 0.75 * alive) : 0.0;
	float up = upright.y;
	float damp = wet * open;
	float pool = damp > 0.0 ? damp * smoothstep(0.75, 0.95, up) * smoothstep(0.42, 0.62, lumps(place.xz * 0.45) * 0.7 + lumps(place.xz * 1.9) * 0.3) : 0.0;
	float drift = 0.0, white = 0.0;
	if (snow * open > 0.0) {
		drift = lumps(place.xz * 1.3) * 0.6 + lumps(place.xz * 5.0) * 0.4;
		white = open * smoothstep(0.0, 0.25, snow * 1.3 - 0.75 + up * 0.75 - 0.55 * drift) * smoothstep(0.25, 0.6, up);
	}

#if STYLE == 0 || STYLE == 1 || STYLE == 3
	if (bumps > 0.0) {
		vec2 b = look(tex_bumps, uv).xy * 2.0 - 1.0;
		float z = sqrt(max(1.0 - dot(b, b), 0.0));
		b *= bumps * (1.0 - 0.9 * pool) * (1.0 - 0.7 * white);
		vec3 t = TANGENT, k = BINORMAL;
		if (three_ways == 0) { // which way the picture lies on the face, found from its neighbours: works for every mesh
			vec3 x = dFdx(VERTEX), y = dFdy(VERTEX);
			vec2 u = dFdx(uv), v = dFdy(uv);
			vec3 p = cross(y, NORMAL), q = cross(NORMAL, x);
			float s_ = sign(dot(x, p));
			t = (p * u.x + q * v.x) * s_;
			k = -(p * u.y + q * v.y) * s_;
			float size = inversesqrt(max(max(dot(t, t), dot(k, k)), 1e-20));
			t *= size;
			k *= size;
		}
		NORMAL = normalize(t * b.x + k * b.y + NORMAL * z);
	}
#endif
	AO = dot(look(tex_shade, uv), shade_from);
	AO_LIGHT_AFFECT = shade_light;
	vec3 g = look(tex_glow, uv).rgb;
	g = (glow_times > 0.5 ? g * glow.rgb : g + glow.rgb) * glow_power;
	float lum = dot(c.rgb, vec3(0.3, 0.6, 0.1));

#if STYLE == 1 // painted: fewer greys, brush marks in the colour
	float brush = lumps3(place * vec3(2.3, 5.0, 2.3)) * 0.6 + lumps3(place * vec3(9.0, 17.0, 9.0)) * 0.4;
	c.rgb = mix(vec3(lum), c.rgb, 1.12);
	c.rgb = max(c.rgb * (0.78 + 0.44 * brush), vec3(0.0));
	c.rgb = mix(c.rgb, c.rgb * vec3(0.85, 0.92, 1.2), smoothstep(0.55, 0.35, brush) * 0.6);
	r = max(r, 0.6);
	s *= 0.5;
#elif STYLE == 2
	c.rgb = max(mix(vec3(lum), c.rgb, 1.3), vec3(0.0));
	r = clamp(r, 0.35, 1.0);
	m *= 0.3;
#elif STYLE == 3 // clay: one dull stuff with dents and finger marks
	c.rgb = max(mix(vec3(lum), c.rgb, 1.15), vec3(0.0)) * 0.95 + 0.02;
	{
		vec3 p = place * 5.0;
		vec3 dent = vec3(lumps3(p + vec3(0.12, 0.0, 0.0)), lumps3(p + vec3(0.0, 0.12, 0.0)), lumps3(p + vec3(0.0, 0.0, 0.12))) - lumps3(p);
		p = place * 26.0;
		dent += 0.35 * (vec3(lumps3(p + vec3(0.3, 0.0, 0.0)), lumps3(p + vec3(0.0, 0.3, 0.0)), lumps3(p + vec3(0.0, 0.0, 0.3))) - lumps3(p));
		NORMAL = normalize(NORMAL - 2.6 * (VIEW_MATRIX * vec4(dent, 0.0)).xyz);
	}
	r = 0.62;
	m = 0.0;
	s = 0.35;
#elif STYLE == 5 || STYLE == 6
	r = 1.0;
	m = 0.0;
	s = 0.0;
#elif STYLE == 7
	{ // soft bright colours, never grey, never black
		float top = max(c.r, max(c.g, c.b));
		c.rgb = mix(vec3(top), c.rgb, 1.05);
		c.rgb = mix(c.rgb, vec3(0.62, 0.55, 0.56), 0.1) * mix(1.5, 0.85, smoothstep(0.0, 0.5, top)) + 0.015;
	}
	NORMAL = plain;
	r = 0.95;
	m = 0.0;
	s = 0.2;
#endif

	if (damp > 0.0) {
		c.rgb *= mix(1.0, 0.62, damp * (1.0 - 0.4 * m));
		r = mix(r, 0.35 * r + 0.1, damp * 0.8);
		r = mix(r, 0.13, pool);
		s = mix(s, 0.6, damp);
		vec2 q = place.xz * 2.6; // rings where drops fall
		vec2 ring = vec2(0.0);
		for (int i = 0; i < 2; i++) {
			vec2 cell = floor(q);
			float t = TIME * 1.6 + chance(cell) * 7.0;
			vec2 d = fract(q) - 0.25 - 0.5 * vec2(chance(cell + floor(t)), chance(cell + floor(t) + 31.0));
			float a = length(d) - 0.4 * fract(t);
			ring += normalize(d + 0.0001) * sin(a * 40.0) * smoothstep(0.09, 0.0, abs(a)) * (1.0 - fract(t));
			q = q * 1.37 + 5.3;
		}
		NORMAL = normalize(NORMAL + 0.35 * damp * smoothstep(0.7, 0.95, up) * (VIEW_MATRIX * vec4(ring.x, 0.0, ring.y, 0.0)).xyz);
	}
	if (white > 0.0) {
		c.rgb = mix(c.rgb, vec3(0.66, 0.71, 0.8) * (0.86 + 0.2 * drift), white);
		r = mix(r, 0.75, white);
		m *= 1.0 - white;
		g *= 1.0 - white;
	}

	ALBEDO = c.rgb;
	ROUGHNESS = r;
	METALLIC = m;
	SPECULAR = s;
	EMISSION = g;
#if STYLE != 0
	EMISSION += alive * edge_color * c.rgb * pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 3.0) * 0.5;
#endif
#ifdef HOLES
	ALPHA = c.a;
	ALPHA_SCISSOR_THRESHOLD = cut;
#endif
#ifdef GLASS
	ALPHA = c.a;
#endif
}

#if STYLE == 1 || STYLE == 2 || STYLE == 3 || STYLE == 7
void light() {
	float n = dot(NORMAL, LIGHT);
	float a = ATTENUATION;
	vec3 l = LIGHT_COLOR / PI;
#if STYLE == 2 // two tones with an edge, lamps in rings
	if (LIGHT_IS_DIRECTIONAL) {
		a = smoothstep(0.35, 0.6, a);
	} else {
		a *= 3.0;
		a = (floor(a) + smoothstep(0.3, 0.6, fract(a))) / 3.0;
	}
	DIFFUSE_LIGHT += l * a * (0.72 * smoothstep(0.02, 0.07, n) + 0.28 * smoothstep(0.55, 0.6, n));
	SPECULAR_LIGHT += l * a * 0.7 * (1.0 - ROUGHNESS) * smoothstep(0.55, 0.65, pow(max(dot(NORMAL, normalize(LIGHT + VIEW)), 0.0), 40.0));
#elif STYLE == 1 // light creeps round the edge, the border between light and shade is warm
	float w = clamp((n + 0.25) / 1.25, 0.0, 1.0);
	w = mix(w, smoothstep(0.1, 0.75, w), 0.6);
	DIFFUSE_LIGHT += l * a * w * mix(vec3(1.15, 0.72, 0.62), vec3(1.0), smoothstep(0.05, 0.5, w));
	SPECULAR_LIGHT += l * a * 0.12 * pow(max(dot(NORMAL, normalize(LIGHT + VIEW)), 0.0), 12.0);
#elif STYLE == 3
	float w = clamp((n + 0.4) / 1.4, 0.0, 1.0);
	DIFFUSE_LIGHT += l * a * mix(w * w * ALBEDO * 0.6 + w * 0.7, vec3(w), 0.4);
	SPECULAR_LIGHT += l * a * 0.16 * pow(max(dot(NORMAL, normalize(LIGHT + VIEW)), 0.0), 9.0) * step(0.0, n);
#else
	DIFFUSE_LIGHT += l * a * clamp((n + 0.15) / 1.15, 0.0, 1.0);
#endif
}
#endif
