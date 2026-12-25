shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, depth_draw_never;
void fragment(){
	float d = length(UV-.5)*2.0;
	ALBEDO = vec3(.025,.012,.045);
	ALPHA = .68 * pow(1.-smoothstep(.0,1.,d),1.5);
}
