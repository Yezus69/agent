shader_type sky;
uniform vec3 zenith : source_color = vec3(0.08,0.04,0.28);
uniform vec3 rim : source_color = vec3(0.56,0.47,0.96);
uniform vec3 rock : source_color = vec3(1.0,0.38,0.16);
uniform vec3 ring : source_color = vec3(1.0,0.7,0.35);
uniform vec3 pole = vec3(0.33,0.23,-1.0);
uniform float radius = 0.27;
float hash(vec2 v) {
	vec3 p=fract(v.xyx*vec3(.1031,.1030,.0973));
	p+=dot(p,p.yzx+33.33);
	return fract((p.x+p.y)*p.z);
}
float cloud(vec2 v) {
	vec2 f=fract(v);
	f=f*f*(3.0-2.0*f);
	vec2 p=floor(v);
	return mix(mix(hash(p),hash(p+vec2(1,0)),f.x),mix(hash(p+vec2(0,1)),hash(p+1.0),f.x),f.y);
}
float stars(vec2 st,float size) {
	vec2 g=floor(st);
	vec2 p=fract(st)-0.16-vec2(hash(g),hash(g+17.7))*.68;
	float b=hash(g+3.9);
	float r=length(p);
	float sp=smoothstep(0.0,.025,.025-abs(p.x*p.y)*40.0);
	return (1.-smoothstep(0.,size,r))*(.23+b*b*1.2)+step(.93,b)*(.24*exp(-12.*r)+sp*(1.-smoothstep(.0,.17,r)));
}
void sky() {
	vec3 d=EYEDIR;
	float y=d.y;
	vec2 uv=vec2(atan(d.x,-d.z),asin(d.y));
	float mist=cloud(uv*vec2(4.,7.))+0.5*cloud(uv*vec2(10.,21.))+.14*cloud(uv*55.);
	float m=exp(-7.*abs(y-.36-.21*sin(uv.x*3.0)-mist*.085));
	vec3 bg=mix(zenith,rim,exp(-5.6*max(y,0.)-3.*max(-y,0.)));
	bg+=vec3(.056,.051,.22)*mist*m+vec3(.08,.013,.1)*m;
	bg+=smoothstep(-.12,.25,y)*(stars(uv*26.,.052)+stars(uv*67.,.072)*.46)*vec3(.95,1.,1.22);
	vec3 center=normalize(pole);
	vec3 right=normalize(cross(center,vec3(-.23,1.,.08)));
	vec3 high=cross(right,center);
	vec2 p=vec2(dot(d,right),dot(d,high))/radius;
	float l=length(p);
	float v=length(p*vec2(1.,5.1));
	float band=(1.-smoothstep(1.97,2.0,v))*smoothstep(1.21,1.25,v);
	band*=.73+.18*sin(v*61.)+.09*sin(v*207.);
	band*=1.-smoothstep(1.48,1.50,v)*(1.-smoothstep(1.57,1.58,v));
	if(dot(d,center)>0.) {
		bg+=ring*.38*exp(-6.*abs(l-1.0));
		if(l<1.0) {
			vec3 n=vec3(p,sqrt(1.-l*l));
			float t=n.y+.043*cloud(p*5.0)+.025*sin(n.x*6.0);
			float layers=.75+.13*sin(t*16.)+.1*sin(t*32.)+.06*sin(t*98.);
			vec3 gas=mix(rock,ring,smoothstep(.80,.94,layers))*(layers+.4);
			float lambert=dot(n,normalize(vec3(-.78,.64,.22)));
			vec3 planet=mix(zenith+.035*rock,gas,smoothstep(-.16,.45,lambert));
			planet+=ring*pow(1.-n.z,2.)*.65;
			bg=mix(bg,planet,(1.-smoothstep(.98,1.,l))*.98);
		}
		if(l>1.0||p.y<0.0) bg=mix(bg,ring*1.44,band);
	}
	vec3 moon=normalize(vec3(-.63,.34,-.91));
	float r=length(d-moon);
	bg+=vec3(.21,.56,.94)*exp(-18.*r);
	bg=mix(bg,vec3(1.25,1.32,1.6),1.-smoothstep(.044,.047,r));
	COLOR=bg;
}
