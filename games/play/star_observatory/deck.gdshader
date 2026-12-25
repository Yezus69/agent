shader_type spatial;
render_mode diffuse_burley, specular_schlick_ggx;
varying vec3 local;
void vertex() {local=VERTEX;}
float stripe(float x,float w) {
	float aa=max(.003,fwidth(x)*.7);
	return 1.-smoothstep(w-aa,w+aa,abs(x));
}
void fragment() {
	vec2 p=local.xz;
	float r=length(p);
	float a=atan(p.x,-p.y)/6.283185+.5;
	float sector=a*24.0;
	float panel=floor((r+1.)/3.);
	float seam=abs(fract(sector+mod(panel,2.)*.5+.5)-.5)*r*.262;
	float gap=abs(fract((r+1.)/3.+.5)-.5)*3.;
	float grain=sin(p.x*215.0)*sin(p.y*193.);
	vec3 navy=vec3(.018,.047,.12);
	vec3 steel=vec3(.23,.38,.56);
	vec3 pearl=vec3(.62,.78,.90);
	vec3 orange=vec3(.99,.24,.021);
	vec3 cyan=vec3(.08,.87,1.);
	float light=0.;
	vec3 c=steel;
	float check=mod(floor(sector+mod(panel,2.)*.5)+panel,3.);
	if(r>3.3) {
		c=mix(pearl,steel,.23+.055*check);
		if((r>5.5&&r<7.3)||(r>12.0&&r<17.3)) c=mix(navy,steel,.24+.1*check);
		if(r>18.0) c=navy;
		c=mix(c,navy,.76*stripe(min(seam,gap),.018));
		float dash=step(.12,fract(sector*2.));
		c=mix(c,pearl,stripe(r-6.36,.026)*dash);
		c=mix(c,orange,stripe(r-7.1,.074)+stripe(r-17.52,.12));
		c=mix(c,navy,stripe(r-11.64,.17));
		light=stripe(r-11.64,.036)*dash+stripe(r-18.6,.04);
		c=mix(c,orange,stripe(r-19.25,.29)*step(.5,fract(sector*6.+r*.85)));
		float tab=stripe(seam-.16,.065)*stripe(gap-.17,.024);
		c=mix(c,navy,tab*.72);
	}else{
		c=mix(navy,steel,.26);
		c=mix(c,pearl,stripe(r-3.,.1));
		c=mix(c,orange,stripe(r-2.65,.067));
		float star=min(abs(p.x)+.22*abs(p.y),abs(p.y)+.22*abs(p.x));
		light=stripe(star,.43)+stripe(r-2.31,.026);
	}
	ALBEDO=mix(c,cyan,light)+grain*.007;
	METALLIC=.18;
	ROUGHNESS=.49;
	EMISSION=cyan*light*1.4;
}
