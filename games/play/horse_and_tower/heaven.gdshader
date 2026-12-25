shader_type sky;
uniform vec3 sun;
uniform float rain;
uniform float late;
float n(vec2 x) {
	vec3 p=fract(x.xyx*vec3(.113,.097,.133));
	p+=dot(p,p.yzx+33.33);
	return fract((p.x+p.y)*p.z);
}
float f(vec2 p) {
	vec2 i=floor(p),r=fract(p);
	r=smoothstep(vec2(0.),vec2(1.),r);
	return mix(mix(n(i),n(i+vec2(1,0)),r.x),mix(n(i+vec2(0,1)),n(i+vec2(1)),r.x),r.y);
}
void sky(){
	vec3 e=EYEDIR;
	float h=clamp(e.y,0.,1.);
	float d=length(sun-e);
	float flare=pow(max(0.,1.-d*.76),5.);
	vec3 bg=mix(vec3(1.16,.867,.55),vec3(.033,.34,.565),smoothstep(.0,.62,sqrt(h)));
	vec3 eve=mix(vec3(1.23,.328,.118),vec3(.07,.075,.224),smoothstep(.0,.67,sqrt(h)));
	bg=mix(bg,eve,late);
	bg+=vec3(1.,.66,.23)*flare;
	vec2 p=e.xz/(h+.07)*vec2(1.55,3.6);
	float a=f(p)+.45*f(p*2.3)+.18*f(p*5.5)+.09*f(p*11.);
	float clouds=smoothstep(.8,.835,a+rain*.55)*smoothstep(.0,.07,h);
	vec3 silver=mix(vec3(1.6,1.35,1.),vec3(.822,.382,.215),late);
	vec3 shadow=mix(vec3(.59,.686,.77),vec3(.254,.195,.31),late);
	vec3 c=mix(silver,shadow,smoothstep(.87,1.09,a+.25*rain));
	c=mix(c,shadow*.52,rain);
	bg=mix(bg,mix(vec3(.4,.46,.56),vec3(.1,.14,.24),h),rain*.9);
	bg=mix(bg,c,clouds);
	bg+=(1.-rain)*vec3(1.,.63,.26)*(flare*.8+3.5*(1.-smoothstep(.053,.055,d)));
	COLOR=bg;
}
