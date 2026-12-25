shader_type spatial;
render_mode cull_disabled,diffuse_lambert,specular_disabled;
uniform float wind;
uniform float clock;
void vertex(){
	vec3 here=MODEL_MATRIX[3].xyz;
	float w=sin(dot(here.xz,vec2(.41,.68))+clock*1.83)+.66*sin(here.z*2.+clock*3.);
	VERTEX.x+=UV.y*UV.y*(.25+w*.21)*wind;
	NORMAL=vec3(0.,1.,0.);
	COLOR.rgb*=INSTANCE_CUSTOM.rgb;
}
void fragment(){
	if(!FRONT_FACING) NORMAL=-NORMAL;
	ALBEDO=COLOR.rgb;
	EMISSION=COLOR.rgb*UV.y*.14;
}
