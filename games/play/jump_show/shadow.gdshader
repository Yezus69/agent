shader_type spatial;
render_mode unshaded,depth_draw_never;
void fragment(){
	float d=length(UV-.5);
	ALBEDO=vec3(.035,.008,.088);
	ALPHA=(1.-smoothstep(.12,.48,d))*.68+.2*(1.-smoothstep(.015,.04,abs(d-.38)));
}