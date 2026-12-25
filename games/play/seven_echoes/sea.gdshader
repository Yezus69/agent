shader_type spatial;
render_mode unshaded, cull_disabled;
varying vec3 wp;
void vertex(){
	wp=(MODEL_MATRIX*vec4(VERTEX,1.0)).xyz;
}
float rnd(vec2 p){
	vec3 b=fract(p.xyx*vec3(.1031,.1030,.0973));
	b+=dot(b,b.yzx+33.33);
	return fract((b.x+b.y)*b.z);
}
float shoal(vec2 p, float t){
	vec2 id=floor(p);
	float f=rnd(id);
	vec2 q=(fract(p)-vec2(.47+.38*(f-.5),.5+.56*(rnd(id+1.)-.5)));
	q.y+=.035*sin(t+id.x);
	q*=4.2+2.8*f;
	float body=length(q*vec2(1.,1.95))-.55;
	float tail=max(abs(q.x-.65)-.16,abs(q.y)-.54*(q.x-.34));
	return step(.38,f)*smoothstep(-.034,.04,-min(body,tail));
}
float cliff(float u){
	return .48*sin(2.*u+sin(u*1.73))+.26*cos(u*4.4)+.13*sin(u*13.5)+.048*sin(34.*u);
}
void fragment(){
	vec2 p = vec2(wp.x+wp.z,wp.y);
	float depth = 1.-UV.y;
	float u = p.x * .87 + depth*1.72;
	float t = TIME*.25;
	float shafts = .12+.08*cos(u*1.8+t+sin(3.*u))+.08*sin(u*4.-t)+.06*sin(10.*u-t)+.04*sin(33.*u+t);
	vec3 aqua=mix(vec3(.003,.018,.045),vec3(.018,.76,1.2),pow(depth,1.8));
	aqua+=vec3(.48,1.,1.14)*max(0.,shafts)*depth;
	float ridge=depth-.38-cliff(p.x*.42)*.32;
	aqua*=mix(.42,1.,smoothstep(-.05,.03,ridge));
	float school=shoal(vec2((p.x+t*.9)*.98,p.y*2.1+.7*sin(p.x*.49)),t*6.);
	aqua*=1.-school*.61*smoothstep(.5,-.55,sin(p.x*.45+t)+cos(p.y*1.94));
	float ridge2=depth-.16-cliff(p.x*1.3)*.17;
	aqua*=mix(.15,1.,smoothstep(-.03,.01,ridge2));
	vec2 d=vec2(4.*p.x,p.y*3.5-t);
	float dots=rnd(floor(d));
	aqua+=vec3(.65,.94,1.)*step(.87,dots)*smoothstep(.095,.021,length(fract(d)-.5))*.44;
	ALBEDO=aqua;
}
