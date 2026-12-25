shader_type canvas_item;
// The eye is under water: green light, soft bright places, everything sways a little.
uniform sampler2D screen : hint_screen_texture, filter_linear_mipmap;
void fragment() {
	vec2 uv = SCREEN_UV + vec2(sin(SCREEN_UV.y * 21.0 + TIME * 1.7), cos(SCREEN_UV.x * 17.0 + TIME * 1.3)) * 0.003;
	vec3 c = textureLod(screen, uv, 0.0).rgb;
	float l = dot(c, vec3(0.3, 0.5, 0.2));
	c = mix(c, vec3(l), 0.2) / (0.6 + 0.8 * l * l);
	c = c * vec3(0.34, 0.70, 0.74) + vec3(0.0, 0.05, 0.07);
	vec2 v = UV - 0.5;
	COLOR = vec4(c * (1.0 - 0.7 * dot(v, v)), 1.0);
}
