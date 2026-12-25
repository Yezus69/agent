shader_type sky;
uniform vec3 horizon: source_color = vec3(.98,.94,.79);
uniform vec3 zenith: source_color = vec3(.115,.62,.96);
float noise(vec2 p){
	vec3 p3=fract(p.xyx*vec3(.1031,.103,.0973));
	p3+=dot(p3,p3.yzx+33.33);
	return fract((p3.x+p3.y)*p3.z);
}
float n(vec2 p){
	vec2 i=floor(p), f=fract(p);
	f=f*f*(3.-2.*f);
	return mix(mix(noise(i),noise(i+vec2(1,0)),f.x),mix(noise(i+vec2(0,1)),noise(i+1.),f.x),f.y);
}
void sky(){
	float y=max(.01,EYEDIR.y);
	vec3 skycol=mix(horizon,zenith,smoothstep(.0,.62,pow(y,.7)));
	vec2 uv=EYEDIR.xz/(y+.04)*1.65;
	float t=n(uv)+.43*n(uv*2.8)+.14*n(uv*7.);
	float show=smoothstep(.88,.94,t)*smoothstep(.02,.18,y);
	COLOR=mix(skycol,mix(vec3(.8,.9,1.),vec3(1.26,1.2,1.),smoothstep(.89,1.06,t)),show);
}
