shader_type spatial;
render_mode blend_add,unshaded,depth_draw_never,shadows_disabled,cull_disabled;
varying float lum;
void vertex(){
	float seed=float(INSTANCE_ID)*1.324;
	vec3 p=MODEL_MATRIX[3].xyz;
	p.x+=sin(TIME*.67+seed)*.39;
	p.y+=sin(TIME*.98+seed)*.18;
	p.z+=cos(TIME*.84+seed)*.31;
	vec3 v=(VIEW_MATRIX*vec4(p,1.)).xyz;
	lum=(.45+.39*sin(seed+TIME*1.85))*smoothstep(.0,1.7,-v.z);
	v.xy+=VERTEX.xy*(.034+.018*sin(seed*3.44));
	POSITION=PROJECTION_MATRIX*vec4(v,1.);
}
void fragment(){
	ALBEDO=vec3(1.3,.95,.52)*lum*(1.-smoothstep(.0,.5,length(UV-.5)));
}
