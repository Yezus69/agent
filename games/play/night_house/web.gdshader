shader_type spatial;
render_mode blend_mix, cull_disabled, shadows_disabled, depth_draw_never;
// A cobweb across a corner: threads from the corner (uv 0,0) outward, rings that sag between them.
instance uniform float seed = 0.0;
float hash(float p) { return fract(sin(p * 127.1 + seed * 7.3) * 43758.5453); }
void fragment() {
	float r = length(UV);
	float a = atan(UV.y, UV.x) / 1.5708 * 7.0;
	float k = floor(a), f = fract(a);
	float px = fwidth(r) + 0.004;
	float ray = 1.0 - smoothstep(0.0, 0.05 + px * 5.0 / max(r, 0.05) * 0.4, min(f, 1.0 - f));
	float sag = r + 0.045 * (1.0 - 4.0 * (f - 0.5) * (f - 0.5)) * r * 2.0;
	float n = sag * 6.5;
	float ring = 1.0 - smoothstep(0.06, 0.06 + fwidth(n) * 1.2, abs(fract(n) - 0.5) * 0.9);
	float hole = step(0.16, hash(k + 13.0 * floor(n)));
	float edge = 1.0 - smoothstep(0.72, 0.95, r + 0.18 * hash(k));
	ALBEDO = vec3(0.62, 0.64, 0.68);
	ALPHA = clamp(max(ray * 0.75, ring * hole) * edge * 0.2 + 0.035 * edge, 0.0, 1.0);
	ROUGHNESS = 1.0;
}
