shader_type spatial;
render_mode cull_disabled, specular_disabled;
uniform vec3 turf : source_color = vec3(0.51,0.78,0.31);
uniform vec3 sunlit : source_color = vec3(0.81,0.88,0.36);
uniform vec3 pond;
varying vec3 pos;
float hash(vec2 p) {
	vec3 a = fract(p.xyx * vec3(.1031,.103,.0973));
	a += dot(a, a.yzx+33.33);
	return fract((a.x+a.y)*a.z);
}
float smudge(vec2 p) {
	vec2 i=floor(p), f=fract(p);
	f=f*f*(3.-2.*f);
	return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
void vertex(){
	pos=VERTEX;
}
void fragment(){
	vec2 p=pos.xz;
	float d=smudge(p*.29)+.48*smudge(p*1.3);
	float s=smudge(p*5.);
	float b=hash(floor(p*12.));
	float light=mix(smudge(p*.08),d*.66,.54);
	vec3 meadow=mix(turf,sunlit,smoothstep(.31,.84,light));
	meadow*=.92+.13*s+.04*b+.075*step(.7,d)+.04*step(.63,s);
	float path=smoothstep(.48,.62,COLOR.r+(s-.5)*.22+(d-.7)*.17);
	vec3 grit=mix(vec3(.71,.403,.16),vec3(.99,.705,.343),d*.69);
	grit*=0.94+0.12*s+.035*b+.05*step(.75,s);
	vec3 soil=mix(meadow,grit,path);
	float shore=distance(p,pond.xz)+d*.9;
	soil=mix(soil,vec3(.92,.733,.387)*(.8+.18*d),1.-smoothstep(9.1,9.5,shore));
	vec2 cell = floor(p*2.);
	vec2 peb = fract(p*2.)-.5 + (vec2(hash(cell),hash(cell+11.))-.5)*.57;
	float size = .06+.145*hash(cell-16.);
	float mark = (1.-smoothstep(size,size+.024,length(peb*vec2(.9,1.28))))*step(.75,hash(cell+4.));
	soil=mix(soil,soil*(.62+.74*hash(cell+8.)),mark);
	float radius=length(p);
	if (radius < 4.4){
		float ring = floor(radius/.46);
		float arc = atan(p.y,p.x)*.159155;
		float wedges = ring*6.+6.;
		vec2 tile = vec2(radius/.46,arc*wedges+ring*.5);
		float dye = hash(floor(tile));
		vec2 uv = abs(fract(tile)-.5);
		float grout = smoothstep(.44,.49,max(uv.x,uv.y));
		vec3 stone=mix(vec3(.61,.32,.17),vec3(.99,.68,.34),dye);
		if (ring==7. || ring==8.) stone=mix(vec3(.07,.32,.33),vec3(.09,.63,.57),dye);
		if (ring==6. || ring==9.) stone=mix(vec3(.81,.63,.42),vec3(1.,.89,.62),dye);
		soil=mix(stone,vec3(.51,.31,.21),grout*.58)*(.92+.1*s+.05*b);
	}
	float cloud=smudge(p*.046+vec2(TIME*.013,0.17));
	ALBEDO=soil*(.86+.17*smoothstep(.1,.55,cloud));
	ROUGHNESS=.98;
}
