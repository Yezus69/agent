shader_type spatial;
render_mode cull_disabled;
void fragment(){
	if(length(UV-.5)>.50) discard;
	vec2 p=UV*60.;
	float t=TIME*.91;
	float a=sin(p.x*4.+p.y*2.7+sin(p.y*2.+t)+t);
	float b=sin(3.*p.x-1.3*p.y+sin(p.x*5.-t));
	float foam=smoothstep(1.58,2.,a+b);
	float rim=pow(1.-abs(dot(VIEW,NORMAL)),3.);
	ALBEDO=mix(vec3(.025,.13,.096),vec3(.37,.49,.22),foam+.55*rim);
	EMISSION=vec3(.02,.14,.061)*(.25+foam);
	ROUGHNESS=.21;
	SPECULAR=.65;
	ALPHA=.84;
}
