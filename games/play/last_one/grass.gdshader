shader_type spatial;
render_mode cull_disabled, diffuse_lambert_wrap, specular_disabled;
void vertex() {
	float tip=max(0.,VERTEX.y);
	vec3 p=MODEL_MATRIX[3].xyz;
	float wind=sin(p.x*1.8+p.z+TIME*2.2)*0.09+0.12;
	VERTEX.x+=tip*tip*wind;
	float d=distance(p,CAMERA_POSITION_WORLD);
	if(MODEL_MATRIX[1].y<0.8){
		VERTEX.y*=1.-smoothstep(36.,63.,d);
	}
	NORMAL=vec3(0.,1.,0.);
}
void fragment(){
	ALBEDO=COLOR.rgb;
	EMISSION=COLOR.rgb*0.115;
	ROUGHNESS=1.;
}
