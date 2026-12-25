shader_type sky;

uniform vec3 ink : source_color = vec3(0.055,0.055,0.22);
uniform vec3 mist : source_color = vec3(0.54,0.22,0.75);
uniform vec3 gleam : source_color = vec3(0.05,0.68,0.94);

float rand3(vec3 p){
	p = fract(p * vec3(.1031,.1030,.0973));
	p += dot(p,p.yxz+33.33);
	return fract((p.x+p.y)*p.z);
}
float fog(vec3 u) {
	vec3 i=floor(u), f=fract(u);
	f=f*f*(3.-2.*f);
	return mix(mix(mix(rand3(i),rand3(i+vec3(1,0,0)),f.x),mix(rand3(i+vec3(0,1,0)),rand3(i+vec3(1,1,0)),f.x),f.y),
	mix(mix(rand3(i+vec3(0,0,1)),rand3(i+vec3(1,0,1)),f.x),mix(rand3(i+vec3(0,1,1)),rand3(i+1.),f.x),f.y),f.z);
}
vec3 spark(vec3 p) {
	vec3 k=floor(p);
	vec3 v=fract(p)-0.25-0.5*vec3(rand3(k-42.),rand3(k-21.),rand3(k-5.));
	float l=length(v), a=rand3(k);
	float z=max(0.,1.-l/(0.18+0.14*a));
	return mix(vec3(.36,.91,1.4),vec3(1.5,1.05,.46),rand3(k+7.))*(pow(z,14.)*9.+pow(z,3.)*.24)*step(.76,a);
}
void sky(){
	vec3 d=EYEDIR;
	float a=fog(d*3.1);
	float b=fog(d*7.+a*1.4);
	float c=fog(d*16.+b)+0.4*fog(d*27.);
	float band=1.-abs(d.y+.28*d.x+.6*(a-.5)+.45*(b-.5)+.17*(c-.6));
	float flare=pow(max(0.,band),4.);
	vec3 blue=mix(ink,mist,.13+a*.36+b*.18);
	blue=mix(blue,gleam,flare*(.2+c*.44));
	blue+=mist*pow(a*b,2.)*1.6;
	COLOR=blue+spark(d*21.)+.45*spark(d*46.);
}
