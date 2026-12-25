// A stiff model of a bird with spread wings that beats them. Body along z, wings along x.
shader_type spatial;
render_mode cull_disabled;
uniform sampler2D tex : source_color, hint_default_white, filter_linear_mipmap;
uniform vec4 tone : source_color = vec4(1.0);
uniform vec4 shade : source_color = vec4(0.0);  // rgb and how much of it
uniform float span = 1.0;  // half a wing span in the units of the mesh
uniform float beat = 0.0;  // where in the stroke, radians
uniform float much = 0.6;
uniform float fold = 0.0;  // 1: wings pulled in
uniform vec4 shine : source_color = vec4(0.0);
uniform float hot = 0.0;  // white flash
void vertex() {
	float a = abs(VERTEX.x) / span;
	float w = smoothstep(0.12, 1.0, a);
	float up = sin(beat - a * 1.5) * much * w * span + w * w * 0.10 * span;
	VERTEX.x *= 1.0 - 0.10 * w * abs(sin(beat)) - 0.62 * fold * w;
	VERTEX.y += up * (1.0 - fold) - fold * w * 0.35 * span;
	VERTEX.z += fold * w * 0.45 * span;
	NORMAL = normalize(NORMAL + vec3(-sign(VERTEX.x) * cos(beat - a * 1.5) * much * w * 0.6, 0.0, 0.0));
}
void fragment() {
	vec4 t = texture(tex, UV) * tone * COLOR;
	vec3 c = mix(t.rgb, shade.rgb * (0.35 + 0.95 * dot(t.rgb, vec3(0.33))), shade.a);
	ALBEDO = mix(c, vec3(1.0), hot);
	EMISSION = shine.rgb * shine.a + vec3(hot);
	ROUGHNESS = 0.8;
}
