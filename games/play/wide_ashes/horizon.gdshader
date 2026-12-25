shader_type sky;
uniform float light = 1.;
uniform float rain = 0.;
uniform float timeofday = 0.;
uniform vec3 sun;
uniform float opening = 0.;
float hash(vec2 p){
	vec3 t=fract(p.xyx*vec3(.1031,.11369,.13787));
	t+=dot(t,t.yzx+19.19);
	return fract((t.x+t.y)*t.z);
}
float field(vec2 p){
	vec2 i=floor(p);
	vec2 f=fract(p);
	f=f*f*(3.-2.*f);
	return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
float clouds(vec2 p) {
	return field(p)*.52+field(p*2.2)*.27+field(p*4.8)*.14+field(p*10.)*.07;
}
void sky(){
	vec3 d=EYEDIR;
	float h=max(0.,d.y);
	float e=length(sun-d);
	float band=exp(-4.*h);
	vec3 rim=mix(vec3(.28,.22,.35),vec3(1.65,.78,.32),light);
	vec3 vault=mix(vec3(.014,.019,.065),vec3(.068,.185,.28),light);
	vec3 background=mix(vault,rim,band);
	vec2 p=d.xz/(h+.06)*vec2(.67,1.35)+vec2(timeofday*.009,0.);
	float stratus=clouds(p+clouds(.6*p)*.63);
	float veil=smoothstep(.40,.76,stratus+rain*.14);
	vec3 cloud=mix(vec3(.094,.081,.16),vec3(.56,.32,.30),light);
	cloud*=mix(.43,1.5,band)*(1.7-stratus);
	float star=step(.9978,hash(floor(d.xz/(h+.75)*530.)));
	background+=star*vec3(.9,.75,.58)*(1.-light)*smoothstep(.03,.31,h);
	vec3 glow=mix(vec3(.68,.38,.58),vec3(1.,.46,.1),light);
	background+=glow*.2/(.06+e);
	background=mix(background,cloud,veil*.9);
	background=mix(background,vec3(.19,.235,.31)*(.45+band),rain*.75);
	float r=.103+opening*.22;
	vec3 disc=mix(vec3(.073,.028,.051),vec3(7.,3.,1.),opening);
	float fire=abs(e-r);
	background=mix(disc,background,smoothstep(r-.004,r,e));
	background+=glow*(.014/(fire+.002)+1.1*exp(-24.*fire))*(1.-veil*.37);
	COLOR=mix(background,vec3(.21,.145,.15),smoothstep(.0,.22,-d.y));
}
