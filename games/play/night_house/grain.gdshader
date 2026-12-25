shader_type canvas_item;
// Dark corners, darker still when breath is short or life is.
void fragment() {
	vec2 q = UV - 0.5;
	float v = smoothstep(0.45, 0.95, length(q * vec2(1.15, 1.0)) * 1.25);
	COLOR = vec4(0.0, 0.0, 0.012, v * 0.45);
}
