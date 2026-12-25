shader_type spatial;
render_mode unshaded, depth_draw_never;
void fragment() {
	float a = 1.-smoothstep(.0,.5,length(UV-.5));
	ALBEDO=vec3(0.002,0.01,0.02);
	ALPHA=.77*a;
}
