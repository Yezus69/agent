shader_type spatial;
render_mode cull_disabled;
uniform sampler2D stone : source_color, repeat_enable, filter_linear_mipmap_anisotropic;
uniform vec3 sand : source_color;
uniform vec3 dye : source_color;
uniform vec3 sun : source_color;
uniform vec3 wells[4];
uniform float bridge;
uniform float center;
uniform float lava;
uniform float skew;
uniform float liquid;
uniform float time;
varying vec3 point;
void vertex(){
	point = VERTEX;
	VERTEX.y += VERTEX.z*skew;
}
float band(float x, float w){
	return 1.-smoothstep(w-.012,w+.012,abs(x));
}
float hash(vec2 p){
	vec3 p3=fract(vec3(p.xyx)*vec3(.1031,.103,.0973));
	p3+=dot(p3,p3.yzx+33.33);
	return fract((p3.x+p3.y)*p3.z);
}
void fragment(){
	vec2 p=point.xz;
	float r=length(p);
	if(r>12.45) discard;
	float a=atan(p.x,p.y);
	float angle=a/TAU;
	float edge=20.;
	for(int i=0;i<4;i++){
		edge=min(edge,length(p-wells[i].xz)-wells[i].y);
	}
	if(bridge>0.) edge=min(edge,max(abs(p.y)-2.5,bridge-abs(p.x-center)));
	if(edge<0.) discard;
	vec3 t=texture(stone,p/6.).rgb;
	float noise=texture(stone,p*.24+p.y*.05).g;
	float grain=clamp(noise*1.7+.37,.55,1.3);
	float shade=hash(floor(vec2(angle*(12.+floor(r*.5)*6.),r*.5)));
	float ring=abs(fract(r*.5)-.5);
	float spoke=abs(fract(angle*(12.+floor(r*.5)*6.))-.5);
	float joints=max(band(ring-.5,.004),band(spoke-.5,.004));
	vec3 stonecol=sand*(.86+shade*.18-.28*joints);
	vec3 base=stonecol;
	vec3 cream=vec3(.98,.84,.53);
	vec3 ink=dye;
	float ray=abs(fract(angle*16.)-.5)*2.;
	float tip=3.4+2.13*ray;
	float tooth=abs(fract(angle*32.)-.5)*2.;
	if(r<tip){
		base=mix(dye,stonecol,.27);
		if(r<tip-.12) base=mix(sun,stonecol,.32);
		if(r<tip-.48) base=stonecol;
	}
	if(r<3.21) base=mix(ink,stonecol,.18);
	if(r<2.88) base=mix(cream,stonecol,.5);
	if(r<1.47+.99*ray) base=mix(sun,ink,.08);
	if(r<1.43) base=dye;
	if(r<1.28) base=sun;
	if(r<.98) base=cream;
	if(r>5.78 && r<6.14) base=mix(sun,stonecol,.32);
	if(r>6.25 && r<6.4) base=mix(ink,stonecol,.4);
	if(r>8.85+.7*tooth) base=mix(sun,stonecol,.38);
	if(r>9.01+.7*tooth) base=stonecol;
	if(r>9.83) base=dye;
	if(r>9.99) base=sun;
	if(r>10.2) base=dye*.83;
	if(abs(r-10.84)+tooth*.63<.51) base=sun;
	if(abs(r-10.84)+tooth*.66<.29) base=ink;
	if(r>11.47) base=sun;
	if(r>11.62) base=stonecol*.84;
	if(edge<.38) base=ink;
	if(edge<.23) base=sun;
	if(edge<.13) base=vec3(.075,.058,.075);
	if(bridge>0. && abs(p.y)<2.62){
		base=vec3(.62,.276,.094)*(.7+.3*hash(floor(p*vec2(.18,2.45))));
		if(fract(p.y*2.45)<.058) base*=.4;
		if(abs(p.x-center)>bridge-.27) base=sun;
	}
	base=mix(base,stonecol,.24*joints)*(t*.78+.62)*grain;
	if(r>lava){
		float crack=sin(r*5.5+time*2.1+sin(11.*a+time)*1.4)+sin(19.*a+time+noise*7.)+noise*3.;
		base=mix(vec3(.35,.017,.038),vec3(1.,.33,.007),smoothstep(-.25,2.,crack));
		EMISSION=base*(.63+smoothstep(1.8,2.4,crack));
	}
	if(liquid>0. && (liquid<1.5 || p.x>center)){
		float w=sin(p.x*4.-time+sin(p.y*5.+time*1.2))+sin(p.y*6.+p.x*.9+time*2.8+noise*5.);
		base=mix(base,vec3(.02,.26,.44),.48)+.15*smoothstep(1.56,1.97,w);
	}
	ALBEDO=base*(1.-.25*smoothstep(11.4,12.3,r));
	ROUGHNESS=.78;
	NORMAL=normalize(mat3(VIEW_MATRIX)*vec3(0.,1.,-skew));
}
