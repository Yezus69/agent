shader_type canvas_item;
render_mode unshaded;
uniform sampler2D scene : hint_screen_texture, repeat_disable, filter_nearest;
uniform int mode;
float grain(vec2 p) {
	return fract(52.982 * fract(dot(floor(p), vec2(0.06711, 0.00584)))) - 0.5;
}
void fragment() {
	vec2 uv = SCREEN_UV;
	vec2 px = SCREEN_PIXEL_SIZE;
	if (mode == 3) {
		uv = (floor(uv / (px * 2.0)) * 2.0 + 0.5) * px;
	}
	vec3 rgb = texture(scene, uv).rgb;
	float l = dot(rgb, vec3(0.24, 0.63, 0.13));
	float g = grain(FRAGCOORD.xy);
	float rim = dot(uv - 0.5, uv - 0.5);
	if (mode == 0) {
		vec3 q = texture(scene,uv+px*1.8).rgb;
		float edge = smoothstep(0.13, 0.48, length(rgb-q));
		rgb = mix(vec3(l),rgb,1.23) * (1.0 - edge * 0.21);
	} else if (mode == 1) {
		vec3 a = texture(scene,uv+vec2(g,1.0)*px).rgb;
		vec3 b = texture(scene,uv+vec2(-1.0,g)*px).rgb;
		rgb = mix(rgb, (a+b)*0.5, 0.32);
		rgb = mix(rgb, floor(rgb*16.0+0.5)/16.0,0.36);
		rgb += vec3(0.04,0.015,0.052) * (1.0-l) + g*0.027;
	} else if (mode == 2) {
		rgb = mix(rgb,vec3(0.78,0.92,1.0),0.095);
		rgb *= vec3(0.98,1.01,1.07);
	} else if (mode == 3) {
		rgb = floor(rgb * 25.0 + 0.55 + 0.89*grain(FRAGCOORD.xy * 0.5)) / 25.0;
		rgb *= 0.963+0.037*mod(floor(FRAGCOORD.y),2.0);
	} else if (mode == 4) {
		rgb += vec3(0.035,0.04,0.11) * (1.0-l);
		rgb *= vec3(1.0,0.95,0.92);
	} else {
		rgb = mix(vec3(l), rgb, 0.91) + g*0.015;
	}
	rgb = (rgb-0.46)*1.11+0.44;
	COLOR = vec4(rgb * (1.03-0.39*rim), 1.0);
}

