shader_type spatial;
render_mode blend_add, unshaded, cull_disabled, depth_draw_never, fog_disabled, shadows_disabled;
uniform vec3 hue:source_color;
void vertex(){
	float n = (1.-UV.y);
	vec3 axis = INV_VIEW_MATRIX[0].xyz;
	axis.y=0.;
	vec3 bill = normalize(axis)*(UV.x-.5)*12.;
	VERTEX=bill+vec3(0.,n*65.,0.)+vec3(sin(n*12.+TIME),0.,cos(n*13.+TIME))*(.22+n*1.65);
}
void fragment(){
	float n=1.-UV.y;
	float u=UV.x-.5;
	float c=abs(u);
	float h = 1.-smoothstep(.56,1.,n);
	float a = exp(-c*12.)*.36;
	a+=exp(-c*105.)*.75;
	for(int j=0;j<3;j++){
		float k=float(j);
		float line = abs(u+.178*sin(k*2.094+n*19.-TIME*1.1)*sin(n*2.5));
		a+=exp(-line*142.)*.69;
	}
	float fade=smoothstep(6.,38.,length(VERTEX));
	ALBEDO=hue*vec3(1.6,1.45,1.1);
	ALPHA=a*h*smoothstep(.04,.22,n)*(.15+fade*.85);
}
