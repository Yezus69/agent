shader_type spatial;
render_mode cull_disabled;
uniform sampler2D china : source_color, repeat_enable, filter_linear_mipmap_anisotropic;
uniform sampler2D roof : source_color, repeat_enable, filter_linear_mipmap_anisotropic;
uniform float tilt = 0.;
uniform vec3 silk : source_color = vec3(.025,.5,.48);
varying vec3 world;
void vertex() {
	float kind = round(COLOR.r*20.);
	float u=COLOR.g;
	if (kind==8.) VERTEX.y+=tilt*clamp(2.-4.*u,-1.,1.)*smoothstep(0.,.18,min(u,1.-u));
	world = VERTEX;
}
float hash(vec2 p) { return fract(52.982*fract(dot(p, vec2(0.06711056,0.00583715)))); }
float line(float x, float r) {
	float a = max(fwidth(x)*.62,.002);
	return 1.-smoothstep(r-a,r+a,abs(x));
}
void fragment() {
	int k=int(round(COLOR.r*20.));
	vec2 uv=vec2(UV.x*3.,UV.y*.58);
	float edge=abs(UV.x);
	vec2 id=floor(uv);
	vec2 a=fract(uv)-.5;
	float f=hash(id);
	float n=texture(china,world.xz*.25).r;
	float bevel = max(abs(a.x),abs(a.y));
	float seam=line(.5-bevel,.009);
	vec3 biscuit = vec3(.94,.755,.47);
	vec3 c=mix(biscuit,vec3(.54,.81,.78),.18+.1*sin(world.x*.42));
	c*=.79+.22*n+f*.12;
	if(k==0) {
		c=mix(c,mix(vec3(.08,.38,.22),vec3(.42,.69,.11),n*n),smoothstep(.61,.63,edge));
		if(edge>.61) seam=0.;
	}
	if(k==1) {c=texture(roof,uv*.31).rgb*vec3(1.6,1.0,.7)+vec3(.17,.038,.02); seam=0.;}
	if(k==2) {
		c=vec3(.89,.92,.9)*(.62+.38*n);
		float step=fract(UV.y);
		seam=line(step,.027);
		c*=.78+.22*step;
	}
	if(k==3||k==4||k==5) {
		c=mix(silk,vec3(.38,.78,.8),.12+.42*n);
		if(k==4) c=mix(c,vec3(.14,.21,.48),.67);
		c*=.9+.1*cos(UV.x*38.);
	}
	if(k==6){c=vec3(.52,.87,1.)*(.7+.3*n);seam=0.;}
	if(k==7) {c=vec3(1.,.59,.21)*(.84+.16*n+.05*sin(uv.y*22.+uv.x*5.));seam=0.;}
	if(k==8||k==9||k==10) {
		c=mix(vec3(.25,.085,.047),vec3(.91,.43,.1),n*.7+f*.25);
		if(k==9) c=mix(c,vec3(.02,.09,.19),.72);
	}
	if(k==11 || k==12 || k==13) {
		c=mix(c,silk,.6);
		float zig = line(fract(uv.y*.75+edge*.72)-.5,.07);
		c=mix(c,vec3(.92,1.,.86),zig*step(edge,.43));
	}
	if(k==14) {
		vec2 p=world.xz;
		float light=sin(p.y*4.+sin(p.x*5.-TIME)+TIME)+sin(p.x*4.7+sin(p.y*3.)-TIME);
		c=mix(vec3(.01,.32,.57),vec3(.13,.87,.79),.42+n*.44+.14*light);
		c+=vec3(.28,.36,.32)*smoothstep(1.68,2.,light);
		c=mix(c,vec3(.84,1.,.97),smoothstep(.76,.94,edge+.055*light));
		seam=0.;
	}
	c*=1.-seam*.32;
	float diamond = abs(abs(UV.x)-.746)*2.6+abs(fract(uv.y*.78)-.5);
	vec3 gold=vec3(1.,.58,.085);
	c=mix(c,silk,line(edge-.75,.066));
	c=mix(c,gold,line(edge-.68,.011)+line(edge-.82,.01));
	c=mix(c,vec3(1.,.91,.59),line(diamond,.085));
	c=mix(c,vec3(.032,.065,.138),smoothstep(.89,.91,edge));
	c=mix(c,gold,line(edge-.939,.023));
	if(k==0 && edge<.61) c=mix(c,vec3(.14,.45,.34),line(edge-.59,.01));
	if(k==15) {
		float r=length(UV);
		float theta=atan(UV.y,UV.x);
		float rose=cos(8.*theta)*.045;
		c=mix(vec3(.015,.055,.115),silk,.35+.42*n);
		c+=.06*sin(theta*16.)+.04*cos(r*51.);
		float petal=line(r-.38-rose,.008)+line(r-.54-rose,.006)+line(r-.15,.02)+line(r-.82,.014);
		c=mix(c,gold,min(petal,1.));
		c=mix(c,vec3(.98,.24,.09),smoothstep(.90,.95,r));
		c=mix(c,vec3(1.,.91,.64),line(r-.98,.012));
	}
	ALBEDO=c;
	ROUGHNESS=(k==6 || k==14)?.21:.62;
	SPECULAR=.38;
}
