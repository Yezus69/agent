shader_type spatial;
// What is still missing: only the edge of the thing is seen, like a drawing in the air.
render_mode unshaded, cull_back, depth_draw_always, shadows_disabled;

uniform vec3 tone : source_color = vec3(1.0, 0.93, 0.72);

void fragment() {
	float edge = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 2.4);
	float walk = 0.5 + 0.5 * sin(UV.y * 40.0 - TIME * 2.0);
	ALBEDO = tone;
	ALPHA = clamp(edge * 0.75 + 0.05 + 0.05 * walk, 0.0, 0.8);
}
