shader_type spatial;
render_mode unshaded;
varying vec3 wp;
void vertex(){
	wp=(MODEL_MATRIX*vec4(VERTEX,1.0)).xyz;
}
void fragment(){
	vec2 p=wp.xz;
	float a=sin(3.2*p.x+sin(p.y*4.+TIME))+cos(4.*p.y+sin(p.x*3.-TIME));
	float b=sin(4.3*p.y+sin(p.x*4.-TIME))+.6*sin(p.x*5.+TIME);
	float v=pow(1.-min(abs(a*b),1.),7.);
	ALBEDO=mix(vec3(.001,.08,.19),vec3(.24,.95,1.07),.19+v*.34+.08*b);
}
