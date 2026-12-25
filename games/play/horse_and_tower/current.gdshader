shader_type spatial;
render_mode cull_disabled;
uniform float clock;
varying vec2 p;
void vertex(){
	p=(MODEL_MATRIX*vec4(VERTEX,1.)).xz;
	VERTEX.y+=.036*sin(p.x*2.2+p.y*4.+clock*3.);
}
void fragment(){
	float a=sin(p.x*2.+sin(p.y*5.+clock*2.))*cos(p.y*9.+clock*4.);
	float b=cos(p.x*2.3+sin(p.y*7.+clock*1.7));
	ALBEDO=mix(vec3(.021,.243,.289),vec3(.114,.493,.516),a*.37+.4);
	ALBEDO+=vec3(.69,.74,.65)*smoothstep(1.3,1.57,a+b);
	ROUGHNESS=.23;
	SPECULAR=.65;
}
