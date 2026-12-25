shader_type canvas_item;

uniform float clock;
uniform float turn;
uniform float pitch;
uniform float depth;
uniform float spray;
uniform float hurt;
uniform float rain;
uniform float snow;
uniform float night;
uniform vec3 warm : source_color;
float hash(vec2 p){
	vec3 t=fract(p.xyx*vec3(.107,.159,.131));
	t+=dot(t,t.yxz+11.);
	return fract((t.x+t.y)*t.z);
}
void fragment(){
	vec2 v=UV-.5;
	float edge=smoothstep(.22,.68,length(v*vec2(.86,1.)));
	vec4 fog=vec4(.12,.025,.19,.085*edge);
	vec2 p=v*vec2(1.333,1.)+vec2(turn,pitch);
	if(depth>0.){
		fog=mix(fog,vec4(.0,.26,.44,.19+.22*edge),.7);
		float beam=sin(p.x*11.-UV.y*3.+clock*.8)+sin(p.x*22.+clock*.43);
		fog=mix(fog,vec4(.4,.91,.94,.1),smoothstep(.85,1.85,beam)*(1.-UV.y));
	}
	if(depth+spray+rain+snow+night>0.){
		for(int i=0;i<2;i++){
			float k=float(i);
			float fall=rain>0.?1.9:(snow>0.?.17:-.114);
			if(depth>0.) fall=-.16;
			vec2 a=p*vec2(1.+.33*k,1.)+vec2(sin(clock*1.22+k)*.018,-clock*(1.+k*.26)*fall);
			if(fall>1.)a.x+=UV.y*.17;
			a*=vec2(12.,8.)*(1.+k*.5);
			float seed=hash(floor(a));
			float move=fract(clock*.3+seed);
			vec2 d=fract(a)-.2-.6*vec2(seed,fract(seed*33.));
			if(depth>0. || spray>0.){
				float r=(.013+seed*seed*.037);
				float h=1.-smoothstep(.003,.014,abs(length(d*vec2(.7,1.))-r));
				fog=mix(fog,vec4(.73,1.,1.,.43),h*max(depth,spray)*smoothstep(.3,1.,seed));
			}else if(snow>0. || rain>0.){
				d.x*=.68;
				d.y*=1.-rain*.9;
				float h=1.-smoothstep(.004,.026,length(d));
				fog=mix(fog,vec4(.94,.99,1.,.8-.61*rain),h*seed*max(rain,snow));
			}else if(night>0.){
				float h=1.-smoothstep(.006,.031,length(d));
				fog=mix(fog,vec4(warm,.94),h*smoothstep(.74,1.,move)*seed);
			}
		}
	}
	fog=mix(fog,vec4(.95,.084,.06,.63),hurt*edge);
	COLOR=fog;
}
