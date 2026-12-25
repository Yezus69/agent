shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled;
uniform float clock;
uniform float wind;
varying float faded;
void vertex(){
	float height=fract(INSTANCE_CUSTOM.x+clock*.101);
	float size=2.0+height*8.;
	vec3 q=vec3(height*wind*1.54+sin(height*18.+clock)*.42,2.+height*22.,cos(height*17.)*.95);
	vec3 view=(MODELVIEW_MATRIX*vec4(q,1.)).xyz;
	VERTEX=vec3(0.);
	POSITION=PROJECTION_MATRIX*vec4(view+vec3((UV-.5)*size,0.),1.);
	faded=(1.-height)*smoothstep(0.,.1,height);
}
void fragment(){
	float a=length(UV-.5);
	float n=sin(UV.x*24.+UV.y*17.+clock)*cos(UV.y*18.-clock);
	ALPHA=(1.-smoothstep(.18,.49,a+.032*n))*.47*faded;
	ALBEDO=mix(vec3(.362,.325,.293),vec3(.109,.088,.105),faded);
}
