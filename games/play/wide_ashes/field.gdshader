shader_type spatial;
uniform sampler2D stones : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D dust : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D basalt : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform float ochre;
varying vec3 w;
varying vec3 norm;
void vertex(){
	w=VERTEX;
	norm=NORMAL;
}
void fragment(){
	vec3 grass=texture(dust,w.xz*0.29).rgb;
	vec3 cob=texture(stones,w.xz*0.22).rgb;
	vec3 rock=texture(basalt,(w.xz+vec2(.41,.69)*w.y)*.185).rgb;
	float grain=texture(dust,w.zx*0.049).r;
	float path=smoothstep(0.07,.76,COLOR.r+(grain-.55)*1.35+0.53*(grass.r-.5));
	float ridge=1.-smoothstep(.57,.91,norm.y);
	float island=COLOR.b;
	vec3 turf=mix(vec3(.18,.117,.082),vec3(.94,.51,.118),COLOR.g+ochre*.12);
	turf=mix(turf,vec3(.081,.24,.136),island);
	vec3 field=mix(grass*turf,cob*vec3(.64,.53,.49),path);
	ALBEDO=mix(field,rock*vec3(.32,.33,.43),ridge)*(.64+.66*grain);
	ROUGHNESS=mix(.92,.43,island);
	SPECULAR=.25;
}
