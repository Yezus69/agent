shader_type spatial;
render_mode cull_disabled;
uniform vec3 soil : source_color;
uniform vec3 trail : source_color;
uniform vec3 stone : source_color;
uniform vec3 vein : source_color;
uniform int kind;
varying vec3 pos;

float noise_hash(vec2 p) {
	vec3 v=fract(p.xyx*vec3(.1031,.1030,.0973));
	v+=dot(v,v.yzx+33.33);
	return fract((v.x+v.y)*v.z);
}
float cloud(vec2 p) {
	vec2 u=fract(p);
	vec2 b=floor(p);
	u=u*u*(3.-2.*u);
	return mix(mix(noise_hash(b),noise_hash(b+vec2(1,0)),u.x),mix(noise_hash(b+vec2(0,1)),noise_hash(b+1.),u.x),u.y);
}
void vertex(){pos=VERTEX;}
void fragment(){
	vec2 p=pos.xz;
	float r=UV.x;
	float blot=cloud(p*.34);
	float grain=cloud(p*1.9);
	float bed=cloud(p*.12);
	float speck=cloud(p*11.);
	float patches=blot*.7+grain*.24+speck*.06;
	float h=pos.y+.65*blot+.85*bed+.15*grain;
	float stripe=fract(h*.66);
	vec3 paint=soil;
	float distance_to_edge=UV.y;
	if(distance_to_edge<0.5) {
		float dark=smoothstep(.18,.94,r);
		float path=1.-smoothstep(.25,.86,patches+.05*r);
		path=round(path*4.)*.25;
		paint=mix(soil,trail,path*.76);
		paint*=.93+(.19*grain+.085*speck)-.13*dark;
		paint=mix(paint,trail,.58*smoothstep(.82,.98,r+grain*.06));
		float fleck=smoothstep(.8,.88,speck)*.18;
		paint+=fleck*trail;
		if(kind==3) paint*=.91+.09*smoothstep(-.2,.3,sin(p.y*5.+p.x+blot*7.));
		if(kind==5){
			vec2 v=fract(p*.55);
			float line=smoothstep(.465,.49,max(abs(v.x-.5),abs(v.y-.5)));
			paint=mix(paint,stone,line*.36);
		}
	} else {
		float strata=.4*step(.23,stripe)+.4*step(.51,stripe)+.2*step(.82,stripe);
		paint=mix(stone,vein,.29*(strata+patches*.8));
		paint*=.72+.25*blot+.32*cloud(vec2(p.x+p.y,pos.y)*.78);
		paint=mix(paint,soil*.75,(1.-smoothstep(.49,.65,distance_to_edge)));
		float lip=(1.-smoothstep(.53,.58,distance_to_edge-.06*grain));
		paint=mix(paint,trail,lip*.85);
		if(kind==1) EMISSION=vein*(1.-smoothstep(.016,.05,abs(stripe-.5)))*.72;
		if(kind==2) EMISSION=vein*lip*.28;
	}
	ALBEDO=paint;
	ROUGHNESS=kind==4?.44:.84;
}
