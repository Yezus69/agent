// Clouds one can touch: soft light that also goes through them, so that they stay bright in the shade of an island.
shader_type spatial;
render_mode diffuse_lambert_wrap, specular_disabled;
uniform float through = 0.34;
varying float up;
void vertex() {
	up = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz).y * 0.5 + 0.5;
}
void fragment() {
	vec3 c = pow(COLOR.rgb, vec3(2.2));
	ALBEDO = c;
	ROUGHNESS = 1.0;
	EMISSION = c * through * mix(vec3(0.55, 0.66, 0.95), vec3(1.0, 0.98, 0.94), up);
}
