shader_type sky;
uniform float night = 0.0;
uniform float dusk = 0.0;
uniform vec3 disc = vec3(0.2,0.4,-0.8);
uniform float phase = 0.0;
float h(vec2 p){ return fract(sin(dot(p,vec2(24.124,57.182)))*43758.5453); }
float smooth_noise(vec2 p){
	vec2 i=floor(p); vec2 f=fract(p); f=f*f*(3.0-2.0*f);
	return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+1.0),f.x),f.y);
}
void sky(){
	vec3 e=EYEDIR;
	float u=max(0.0,e.y);
	vec3 top=mix(vec3(0.045,0.26,0.56),vec3(0.105,0.074,0.26),dusk);
	vec3 horizon=mix(vec3(1.03,0.94,0.87),vec3(1.5,0.43,0.18),dusk);
	top=mix(top,vec3(0.005,0.009,0.048),night);
	horizon=mix(horizon,vec3(0.10,0.22,0.35),night);
	vec3 skycol=mix(horizon,top,smoothstep(0.0,0.83,pow(u,0.65)));
	vec2 a = e.xz/(u+0.10);
	vec2 w = a*vec2(1.7,3.4) + vec2(phase,2.0);
	float n=smooth_noise(w)*0.56+0.27*smooth_noise(w*2.7)+0.17*smooth_noise(w*6.0);
	float cloud = smoothstep(0.51,0.75,n)*smoothstep(0.02,0.22,u);
	skycol=mix(skycol,horizon*0.7+top*0.45,cloud*0.84);
	vec2 star=e.xz/(u+1.05)*340.0;
	skycol+=vec3(0.7,0.96,1.0)*night*step(0.991,h(floor(star)))*(1.0-smoothstep(0.05,0.32,length(fract(star)-0.5)));
	float f = sin(a.x*1.2+1.5*sin(2.2*a.y)+phase);
	skycol+=night*(vec3(0.015,0.27,0.225)*smoothstep(0.0,0.9,u)*exp(-abs(f)*3.0));
	float d=distance(e,normalize(disc));
	skycol+=mix(vec3(1.0,0.72,0.34),vec3(0.37,0.72,1.0),night)*(1.65*(1.0-smoothstep(.047,.05,d)) + 0.62*exp(-d*6.2));
	COLOR=skycol;
}
