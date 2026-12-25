shader_type spatial;
render_mode cull_disabled;
varying vec2 p;
void vertex(){p=VERTEX.xz;}
void fragment(){
	float h=length(p);
	float ripple=sin(p.y*6.+2.*sin(p.x*2.+TIME)+TIME*1.4)+cos(p.x*3.4+p.y*3.+TIME*2.);
	float edge=h+.11*ripple;
	vec3 col=mix(vec3(.015,.325,.54),vec3(.055,.857,.83),smoothstep(2.,8.,edge));
	ALBEDO=mix(col, vec3(.77,.99,1.), max(smoothstep(1.84,1.93,ripple),smoothstep(7.32,7.5,edge)));
	ROUGHNESS=.28;
}
