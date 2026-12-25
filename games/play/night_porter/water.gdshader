shader_type spatial;
render_mode cull_disabled, depth_draw_never;
void fragment(){
	vec2 p=(UV-.5)*2.0;
	float d=length(p);
	float a=atan(p.x,p.y);
	float edge=0.85+0.062*sin(5.*a)+0.064*cos(7.*a+TIME*0.62);
	float rings=smoothstep(.91,1.,sin(d*32.-TIME*5.));
	ALBEDO=mix(vec3(.017,.18,.275),vec3(.36,.83,.92),rings*.31+smoothstep(edge-.065,edge,d));
	ROUGHNESS=0.085;
	ALPHA=.66*(1.-smoothstep(edge-.012,edge+.012,d));
}
