shader_type spatial;
render_mode unshaded, cull_disabled;
uniform float time;
uniform vec3 tint: source_color;
void fragment(){
	vec2 uv=(UV-.5)*2.;
	float a=atan(uv.x,uv.y);
	float d=length(uv);
	float r=d+.036*sin(6.*a-time*1.9+d*7.);
	float arch=1.-max(abs(uv.x),abs(uv.y));
	float m=.12+.31*pow(max(0.,cos(d*32.+a*3.+time*3.4)),4.)+.9*pow(1.-clamp(arch*3.,.0,1.),4.);
	vec3 base=mix(tint,vec3(.18,.95,1.),m);
	base+=vec3(.19,.72,1.)*.35*smoothstep(.93,.98,cos(11.*a+r*14.+time*3.));
	base+=vec3(.32,.93,1.)*exp(-r*r*12.);
	ALBEDO=base;
}
