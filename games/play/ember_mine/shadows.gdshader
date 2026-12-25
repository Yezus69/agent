shader_type canvas_item;
render_mode unshaded;
uniform float depth;
uniform vec2 head;
uniform float fuel;
uniform float heat;
uniform float shock;
float hash(vec2 p){
	vec3 p3=fract(vec3(p.xyx)*.1031);
	p3+=dot(p3,p3.yzx+33.33);
	return fract((p3.x+p3.y)*p3.z);
}
void fragment(){
	float d=length((UV-head)*vec2(1.33,1.));
	float edge=smoothstep(.17,.85,d);
	float v=depth*(.5*edge + .66*(1.-fuel)*smoothstep(.04,.45,d));
	vec3 tint=mix(vec3(.04,.026,.104),vec3(.38,.012,.025),heat*.74);
	vec2 xy=18.*UV+vec2(sin(UV.y*4.+TIME*.45)*.45,TIME*.73);
	vec2 id=floor(xy);
	float t=hash(id);
	vec2 center=.18+.62*vec2(t,hash(id+vec2(.1)));
	float a=max(0.,1.-length((fract(xy)-center)*vec2(1.,.84))*18.);
	a*=smoothstep(.73,1.,t)*(.49+.42*sin(TIME*2.3+t*53.));
	COLOR=vec4(mix(tint,vec3(1.,.81,.46),a),max(a*.79,min(.79,v+shock*edge*.37)));
}
