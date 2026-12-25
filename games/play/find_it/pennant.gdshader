shader_type spatial;

uniform vec4 dye : source_color;

void fragment() {
	if (length(VERTEX) < 1.15) {
		discard;
	}
	ALBEDO = dye.rgb * (0.84 + 0.055 * sin(UV.x * 85.0));
	ROUGHNESS = 0.92;
}
