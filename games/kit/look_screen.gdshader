shader_type canvas_item;
render_mode unshaded, blend_disabled;
// The last touch of look.gd over the finished 3D picture, under the bars and texts of the game:
// colour mood, brush strokes, miniature blur, old consoles, cameras, film, flashes. Every part that is 0 costs nothing.

uniform sampler2D screen : hint_screen_texture, filter_linear, repeat_disable;
uniform vec3 shade : source_color = vec3(0.5); // tint of the dark parts, grey: none
uniform vec3 light : source_color = vec3(0.5); // tint of the bright parts
uniform float colors = 1.0; // 0 grey, 1 as it is
uniform float contrast = 1.0;
uniform float floor_light = 0.0; // the darkest there is, so that shapes in the dark can still be told apart
uniform float vignette = 0.0;
uniform float grain = 0.0;
uniform float brush = 0.0; // brush strokes, radius in dots
uniform float mini = 0.0; // blur above and below, as in a photo of something small
uniform vec2 low = vec2(0.0); // size of the small picture it is shown from
uniform float hard = 0.0; // 1: that picture's dots have edges
uniform float smear = 0.0; // sideways blur of an old video cable
uniform float steps = 0.0; // shades per colour
uniform float dither = 0.0;
uniform float bend = 0.0; // lens
uniform float split = 0.0; // coloured edges
uniform float lines = 0.0; // of a tube
uniform float noise = 0.0;
uniform float mono = 0.0; // one colour only
uniform vec3 mono_dark : source_color = vec3(0.0);
uniform vec3 mono_light : source_color = vec3(1.0);
uniform float gain = 1.0;
uniform float film = 0.0; // scratches, dust, flicker
uniform vec4 flash : source_color = vec4(0.0);
uniform vec4 border : source_color = vec4(0.0); // coloured edge, when hurt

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

vec3 pick(vec2 uv) {
	return textureLod(screen, uv, 0.0).rgb;
}

vec3 strokes(vec2 uv, vec2 dot_size) { // the calmest of four corners: edges stay, the inside becomes flat strokes
	vec3 best = vec3(0.0);
	float least = 1000.0;
	int n = int(brush);
	for (int k = 0; k < 4; k++) {
		vec2 side = vec2(k % 2 == 0 ? 1.0 : -1.0, k < 2 ? 1.0 : -1.0);
		vec3 sum = vec3(0.0), squares = vec3(0.0);
		for (int i = 0; i <= n; i++) {
			for (int j = 0; j <= n; j++) {
				vec3 c = pick(uv + side * vec2(float(i), float(j)) * dot_size);
				sum += c;
				squares += c * c;
			}
		}
		float m = float((n + 1) * (n + 1));
		sum /= m;
		squares = abs(squares / m - sum * sum);
		float v = squares.r + squares.g + squares.b;
		if (v < least) {
			least = v;
			best = sum;
		}
	}
	return best;
}

void fragment() {
	vec2 uv = SCREEN_UV;
	vec2 size = 1.0 / SCREEN_PIXEL_SIZE;
	vec2 middle = uv - 0.5;
	float tick = floor(TIME * 12.0);
	if (bend != 0.0) {
		uv = 0.5 + middle * (1.0 - bend * 0.5 + bend * 2.0 * dot(middle, middle));
	}
	if (film > 0.0) {
		uv += film * 0.0016 * (vec2(chance(vec2(tick, 1.0)), chance(vec2(tick, 2.0))) - 0.5);
	}
	vec2 dot_at = floor(uv * size);
	if (low.x > 0.0) {
		dot_at = floor(uv * low);
		if (hard > 0.5) {
			uv = (dot_at + 0.5) / low;
		}
	}
	vec3 c;
	if (brush > 0.0) {
		c = strokes(uv, SCREEN_PIXEL_SIZE * 1.0);
		c = mix(c, pick(uv), 0.15);
	} else if (smear > 0.0) {
		float w = smear * SCREEN_PIXEL_SIZE.x;
		c = 0.4 * pick(uv) + 0.24 * (pick(uv - vec2(w, 0.0)) + pick(uv + vec2(w, 0.0))) + 0.06 * (pick(uv - vec2(2.0 * w, 0.0)) + pick(uv + vec2(2.0 * w, 0.0)));
	} else {
		c = pick(uv);
	}
	if (split > 0.0) {
		vec2 off = middle * split * 0.012;
		c.r = pick(uv + off).r;
		c.b = pick(uv - off).b;
	}
	if (mini > 0.0) {
		float w = mini * smoothstep(0.16, 0.5, abs(uv.y - 0.56));
		if (w > 0.02) {
			vec3 sum = c;
			for (int i = 1; i < 14; i++) {
				float a = float(i) * 2.4;
				sum += pick(uv + vec2(cos(a), sin(a)) * sqrt(float(i) / 13.0) * w * 5.0 * SCREEN_PIXEL_SIZE);
			}
			c = sum / 14.0;
		}
	}
	float lum = dot(c, vec3(0.299, 0.587, 0.114));
	if (contrast != 1.0) {
		c = max(mix(vec3(0.42), c, contrast), vec3(0.0));
	}
	c = mix(vec3(lum), c, colors);
	c *= mix(shade * 2.0, light * 2.0, smoothstep(0.05, 0.75, lum));
	if (mono > 0.0) {
		float g = clamp(lum * gain, 0.0, 1.0);
		c = mix(c, mix(mono_dark, mono_light, g), mono);
	}
	if (film > 0.0) {
		c *= 1.0 - film * 0.14 * chance(vec2(tick, 5.0));
		float x = chance(vec2(floor(TIME * 3.0), 3.0));
		c += film * 0.25 * step(0.6, chance(vec2(floor(TIME * 3.0), 8.0))) * smoothstep(0.0016, 0.0, abs(uv.x - x)) * step(0.3, chance(vec2(floor(uv.y * 14.0), tick)));
		vec2 cell = floor(uv * vec2(12.0, 9.0));
		vec2 at = fract(uv * vec2(12.0, 9.0)) - 0.2 - 0.6 * vec2(chance(cell + tick), chance(cell + tick + 9.0));
		c *= 1.0 - film * 0.8 * step(0.985, chance(cell + tick * 0.37)) * smoothstep(0.07, 0.03, length(at * vec2(1.0, 0.7 + chance(cell))));
	}
	if (noise > 0.0) {
		float w = chance(floor(uv * size * 0.5) + fract(TIME * 7.13) * 91.7) - 0.5;
		c += noise * w * (0.35 + 0.65 * lum);
	}
	if (grain > 0.0) {
		c += grain * (chance(uv * size + fract(TIME * 3.77) * 53.1) - 0.5) * (0.4 + 0.6 * (1.0 - lum));
	}
	if (lines > 0.0) {
		c *= 1.0 - lines * (0.5 + 0.5 * cos(uv.y * size.y * PI));
	}
	c = floor_light + c * (1.0 - floor_light);
	if (vignette > 0.0) {
		c *= 1.0 - vignette * smoothstep(0.12, 0.6, dot(middle, middle) * 1.25);
	}
	if (steps > 0.0) {
		float b = 0.0;
		if (dither > 0.0) { // ordered pattern, four by four
			ivec2 p = ivec2(mod(dot_at, 4.0));
			int m[16] = int[16](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
			b = (float(m[p.y * 4 + p.x]) + 0.5) / 16.0 - 0.5;
		}
		c = floor(c * steps + 0.5 + dither * b) / steps;
	}
	c = mix(c, border.rgb, border.a * smoothstep(0.12, 0.5, dot(middle, middle)));
	c = mix(c, flash.rgb, flash.a);
	COLOR = vec4(c, 1.0);
}
