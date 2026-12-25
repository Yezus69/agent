shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never;
void fragment() {
	float r=length(UV*2.-1.);
	ALBEDO=vec3(.09,.045,.038);
	ALPHA=.44*(1.-smoothstep(.2,1.,r));
}
