shader_type spatial;
uniform float cheer;
void vertex(){
	float p=MODEL_MATRIX[3].x*.5+MODEL_MATRIX[3].z*.77;
	float wave=sin(p*9.+TIME*6.);
	VERTEX.y+=max(0.,wave)*(.14+cheer*.37);
	VERTEX.x+=VERTEX.y*.09*sin(TIME*4.+p);
}
void fragment(){
	ALBEDO=pow(COLOR.rgb,vec3(2.2));
	ROUGHNESS=.62;
}
