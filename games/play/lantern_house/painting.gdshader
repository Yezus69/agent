shader_type spatial;
render_mode unshaded, cull_disabled;
uniform vec3 zenith : source_color;
uniform vec3 land : source_color;
uniform vec3 horizon : source_color;
uniform int kind;
float hill(float x, float s) {
	return abs(fract(x*s)-0.5)*2.;
}
float hash(float x) {return fract(sin(x * 43.28)*138.7);}
float box(vec2 p,vec2 b) {
	return 1.0-smoothstep(0.,.005,max(abs(p.x)-b.x,abs(p.y)-b.y));
}
void fragment() {
	vec2 p=vec2(UV.x,1.-UV.y);
	p.x+=sin(p.y*8.+TIME*1.3)*.005;
	vec3 sky=mix(horizon,zenith,smoothstep(.38,1.,p.y));
	vec2 a=(p-vec2(.69,.7))*vec2(1.44,1.);
	sky+=vec3(1.,.75,.4)*(.07/(.12+length(a)) + 1.9*(1.-smoothstep(.132,.14,length(a))));
	float s=p.x*3.+sin(p.y*30.)*.1+TIME*.04;
	float cloud=.74+.12*cos(s*4.)+.05*sin(s*12.);
	sky=mix(sky,vec3(1.35),.4*box(vec2(fract(s+.2)-.5,p.y-cloud),vec2(.4,.036)));
	vec3 col=sky;
	float k=float(kind);
	float x=p.x+k*.331;
	float hills=.3+.35*hill(x,1.85)+.05*sin(32.*x);
	if(kind==4){hills=floor(hills*7.)/7.;}
	if(p.y<hills){col=mix(zenith,land,.3)*.65;}
	if(p.y<hills && p.y>.54+.025*sin(x*49.) && (kind==0 || kind==2)){col=vec3(1.4);}
	float coast=.28+.12*sin(x*12.)+.036*cos(x*21.);
	if(kind==1){coast=.24;}
	if(p.y<coast){col=land*.63;}
	if(kind==1 || kind==3) {
		vec2 w=p-vec2(.36,.47);
		if(box(w,vec2(.062,.194))>0.){col=vec3(.97,.76,.49);}
		if(box(w-vec2(0,.035),vec2(.03,.057))>0.){col=vec3(.13,.12,.23);}
		if(abs(w.x)<.1 && w.y>.175 && w.y<.32-abs(w.x)*1.32){col=vec3(.94,.15,.11);}
		float t=TIME*.48;
		vec2 vane=mat2(vec2(cos(t),sin(t)),vec2(-sin(t),cos(t)))*(w-vec2(0.,.137))*vec2(1.44,1.);
		if(kind==3 && (box(vane,vec2(.02,.215))+box(vane,vec2(.215,.02))>.5)){col=vec3(1.65,1.14,.37);}
	}
	if(p.y<.29 && kind!=4){
		float r=sin(130.*p.y+cos(p.x*12.+TIME*1.2)*2.)*.08;
		col=mix(vec3(.028,.4,.69),horizon,.34+r)+.58*smoothstep(.965,1.,sin(138.*p.y+sin(21.*p.x+TIME*1.4)));
	}
	float n=hash(floor(x*12.));
	vec2 tree=vec2(fract(x*12.)-.5,p.y-.1-.11*cos(x*7.));
	if(kind!=1 && kind!=4 && tree.y < .41*n-abs(tree.x)*.59+.034*floor(tree.y*19.)*.24 && tree.y>0.) {col=land*.25;}
	if(p.y<.13+.09*cos(x*7.)+.25*smoothstep(.35,.55,abs(p.x-.5))) {col=mix(land*.25,land,p.y*3.+.1);}
	float light=sin(TIME*1.5+x*7.-p.y*4.);
	float edge=length(vec2(1.,1.1)*(p-.5));
	col*=1.36-.93*smoothstep(.39,.82,edge)+.09*light;
	col+=vec3(.022,.018,.014)*sin(p.y*317.)*sin(x*482.);
	ALBEDO=col;
}
