shader_type spatial;
render_mode cull_disabled, unshaded, depth_draw_never, shadows_disabled;
varying vec3 v;
void vertex(){
	v=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;
}
void fragment(){
	float t=TIME*0.88;
	float arch=sin(dot(v.xz,vec2(1.7,-0.53))+v.y*0.33+t);
	float a=sin(v.z*2.8+sin(v.y*0.66+t)*0.48+t*5.)+sin(v.x*1.4+v.y*0.65-t);
	float fleck=pow(abs(sin(v.y*0.6-t*3.2+arch*0.49+a*0.3)),42.);
	float bolt=pow(abs(sin(arch*0.6+a*0.08+t*0.8+v.x*0.36)),60.);
	ALBEDO=mix(vec3(0.24,0.077,0.62),vec3(0.18,0.71,1.),fleck+bolt);
	ALPHA=(0.4+0.08*a+0.24*bolt+0.15*fleck)*(1.-smoothstep(11.,45.,v.y));
}
