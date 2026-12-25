shader_type spatial;
render_mode cull_disabled,unshaded;
uniform sampler2D relief : filter_linear,repeat_disable;
varying vec2 p;
void vertex(){
	p=VERTEX.xz;
}
void fragment(){
	float h=texture(relief,p/386.+0.5).r;
	float t=TIME*1.25;
	vec2 uv=p*1.42;
	float a=sin(uv.x*2.+sin(uv.y*0.7+t)+t)*sin(uv.y*5.-uv.x+t);
	float b=sin(uv.y*1.41+cos(uv.x*0.43+t*0.47)-t)*0.4+0.5;
	float beach=smoothstep(-1.2,-0.02,h+b*0.18);
	vec3 col=mix(vec3(0.017,0.245,0.46),vec3(0.085,0.8,0.73),beach);
	col+=0.035*b;
	col+=smoothstep(0.85,1.0,a*b+0.15)*0.44;
	col+=smoothstep(0.83,0.87,beach+a*0.13)*0.36;
	ALBEDO=col;
}
