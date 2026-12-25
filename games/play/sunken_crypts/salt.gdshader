shader_type spatial;
uniform sampler2D stone:source_color,filter_linear_mipmap_anisotropic,repeat_enable;
varying vec3 p;
varying vec3 n;
void vertex(){
	p=VERTEX*.89;
	n=abs(NORMAL);
}
void fragment(){
	vec3 axis=normalize(pow(n,vec3(4.)));
	float ash=(texture(stone,p.zy).r*axis.x+texture(stone,p.xz).r*axis.y+texture(stone,p.xy).r*axis.z);
	float vein=sin(dot(p,vec3(6.,5.,2.))+sin(11.*p.z+3.*p.x)+sin(13.*p.y+8.*p.z)+ash*9.);
	float crack=smoothstep(.968,.997,vein);
	ALBEDO=mix(vec3(.08,.105,.14)+ash*vec3(.32,.39,.48),vec3(.42,.15,.018),crack);
	METALLIC=.38;
	ROUGHNESS=.47;
	EMISSION=crack*vec3(1.8,.48,.067)*(.73+.25*sin(TIME*4.));
}
