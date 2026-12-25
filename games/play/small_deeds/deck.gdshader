shader_type spatial;
uniform vec3 wood:source_color;
uniform float weave;
varying vec3 local;
float h(vec2 a){ return fract(52.982 * fract(dot(a,vec2(.06711056,.00583715)))); }
float n(vec2 a){
	vec2 f=fract(a);
	f=f*f*(3.-2.*f);
	vec2 k=floor(a);
	return mix(mix(h(k),h(k+vec2(1,0)),f.x),mix(h(k+vec2(0,1)),h(k+1.),f.x),f.y);
}
void vertex(){local=VERTEX;}
void fragment(){
	vec2 p=local.xz;
	float stone=step(.5,weave);
	vec2 q=p*mix(vec2(.31,2.45),vec2(.92,1.32),stone);
	q.x+=mod(floor(q.y),2.)*.51;
	vec2 f=fract(q);
	vec2 edge=abs(f-.5);
	float grain=n(p*vec2(1.6,17.)+n(p*1.7)*.62)*.5+n(p*vec2(3.6,66.))*.5;
	float v=mix(grain,n(p*6.)*.7+n(p*29.)*.3,stone);
	float a=h(floor(q));
	float line=max(smoothstep(.490,.499,edge.x),smoothstep(.465,.49,edge.y));
	float rim=max(smoothstep(.484,.49,edge.x),smoothstep(.424,.47,edge.y));
	float nail=1.-smoothstep(.019,.031,length((edge-vec2(.461,.29))*vec2(2.8,.45)));
	vec3 rgb=wood*(.79+a*.29+(v-.5)*.38+n(p*.55)*.12);
	rgb=mix(rgb,rgb*vec3(.81,.91,.92),step(.68,a)*stone);
	ALBEDO=rgb*(1.+rim*.17-line*.6-nail*.42*(1.-stone));
	ROUGHNESS=.87;
}
