shader_type spatial;
render_mode unshaded,cull_disabled,shadows_disabled,depth_draw_never;
uniform vec3 color : source_color;
uniform bool rain;
varying float fade;
void vertex(){
	vec3 p=MODEL_MATRIX[3].xyz;
	vec3 vel=rain ? vec3(2.,-13.,1.) : vec3(1.,-.76,.38);
	vec3 x=mod(p+TIME*vel,24.)-12.;
	float t=p.x*6.+TIME*3.;
	if(!rain){x.x+=cos(t)*.44;x.y+=sin(t)*.22;}
	fade=1.-smoothstep(6.,12.,length(x));
	mat4 mv=VIEW_MATRIX*MODEL_MATRIX;
	mv[3]=VIEW_MATRIX*vec4(x+CAMERA_POSITION_WORLD,1.);
	MODELVIEW_MATRIX=mv;
	if(!rain) VERTEX.xy=mat2(vec2(cos(t),sin(t)),vec2(-sin(t),cos(t)))*VERTEX.xy;
}
void fragment(){
	ALBEDO=color*1.5;
	ALPHA=fade*(rain?.28:.88)*(1.-smoothstep(.32,.51,length(UV-.5)));
}
