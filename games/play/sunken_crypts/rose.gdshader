shader_type spatial;
render_mode unshaded, cull_disabled;
uniform vec3 blue:source_color=vec3(.08,.61,.91);
uniform vec3 red:source_color=vec3(.89,.20,.09);
uniform bool lancet=false;
float ring(float d,float r,float w){
	return 1.0-smoothstep(w,w+.004,abs(d-r));
}
void fragment() {
	vec2 p = UV*2.-1.;
	if (lancet) {
		if(abs(p.x)>0.94 || (p.y<-.42 && length(vec2(abs(p.x)+.29,(p.y+.42)*2.))>1.24)) discard;
		p.y*=3.;
	}
	float d=length(p);
	if(!lancet && d>1.) discard;
	float a=atan(p.y,p.x);
	float angle=mod(a+.261799,.523599)-.261799;
	vec2 fan=vec2(cos(angle),sin(angle))*d;
	float arc=length((fan-vec2(.55,0))*vec2(1.,2.7));
	float fret=length(fan-vec2(.78,.208));
	float line=max(ring(d,.93,.024),ring(d,.27,.014));
	line=max(line,ring(arc,.32,.022));
	line=max(line,ring(fret,.103,.011));
	line=max(line,ring(arc,.23,.012));
	float gold=ring(d,.985,.019)+ring(d,.22,.014)+ring(d,.897,.008)+ring(arc,.28,.01);
	float petal=step(.245,arc);
	float sun=step(d,.205);
	float fill=step(.95,cos(a*12.))*step(d,.18);
	if(lancet){
		p.y=mod(p.y+1.,2.)-1.;
		d=length(p);
		line=max(ring(abs(p.x),.78,.044),ring(d,.6,.042));
		gold=ring(d,.48,.018)+ring(abs(p.x),.91,.045);
		petal=step(.4,d);
		sun=step(d,.29);
		fill=0.;
	}
	vec2 cell=vec2(p.x+p.y,p.x-p.y)*(lancet?3.5:12.);
	vec2 seam=abs(fract(cell)-.5);
	float texture_light=.5+.5*fract(sin(dot(floor(cell),vec2(31.271,11.207)))*4567.31);
	float solder=smoothstep(.44,.49,max(seam.x,seam.y));
	vec3 c=mix(blue,blue*.18,petal)+red*(sun+.42*petal*step(.86,texture_light));
	c*=3.5*texture_light*(1.-solder*.89);
	c=mix(c,vec3(.009,.012,.024),line);
	ALBEDO=c+vec3(2.7,1.24,.38)*(gold+fill);
}
