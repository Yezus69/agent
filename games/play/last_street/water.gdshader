shader_type spatial;
render_mode cull_disabled;
uniform vec3 deep:source_color=vec3(0.035,0.45,0.62);
varying vec3 p;
void vertex(){
	p=(MODEL_MATRIX*vec4(VERTEX,1.0)).xyz;
	VERTEX.y+=0.045*sin(p.x*2.0+TIME)*sin(p.z*1.3-TIME*1.3);
}
void fragment(){
	float wave=sin(p.x*1.71+p.z*4.4+TIME)+sin(p.z*5.07-TIME)+sin(3.01*p.z+0.86*p.x+1.5*TIME);
	ALBEDO=deep*(1.0+wave*0.082)+smoothstep(2.64,2.9,wave)*vec3(0.21,0.28,0.33);
	ROUGHNESS=0.26;
	SPECULAR=0.56;
}
