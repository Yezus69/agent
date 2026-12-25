shader_type sky;
uniform vec3 zenith : source_color;
uniform vec3 horizon : source_color;
uniform vec3 clouds : source_color;
uniform float night;

float hash(vec2 p){
	vec3 v=fract(p.xyx*.1031); v+=dot(v,v.yzx+33.33);
	return fract((v.x+v.y)*v.z);
}
float noise(vec2 p){
	vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
	return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1)),f.x),f.y);
}
void sky(){
	vec3 v=EYEDIR;
	float h=clamp(v.y,0.,1.);
	vec3 c=mix(horizon,zenith,smoothstep(-.075,.6,h));
	vec2 p=v.xz/(h+.18)*1.53;
	float n=noise(p)+.43*noise(p*2.6)+.15*noise(p*6.);
	float density=smoothstep(.71,.76,n)*smoothstep(.01,.2,h);
	c=mix(c,mix(clouds,horizon,smoothstep(.9,1.28,n)*.51),density*.84);
	float d=length(v-normalize(vec3(-.41,.34,-1.)));
	vec3 sun=mix(vec3(1.4,1.17,.63),vec3(1.1,.99,.82),night);
	c+=sun*(.26*exp(-7.*d)+.19*exp(-40.*abs(d-.155)));
	c=mix(c,sun,1.-smoothstep(.118,.122,d));
	vec2 s=p*11.;
	float star = smoothstep(.945,.951,hash(floor(s)))*(1.-smoothstep(.02,.09,length(fract(s)-.5)));
	COLOR=c+star*night;
}
