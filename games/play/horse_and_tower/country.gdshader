shader_type spatial;
render_mode cull_disabled, diffuse_lambert, specular_disabled;
uniform sampler2D sand : source_color,repeat_enable,filter_linear_mipmap_anisotropic;
uniform vec3 straw : source_color;
uniform vec3 meadow : source_color;
uniform float wet;
uniform float brook;
uniform float farm;
varying vec3 pos;
float hash21(vec2 x){
	vec3 p = fract(x.xyx*vec3(.133,.139,.141));
	p+=dot(p,p.yzx+19.19);
	return fract((p.x+p.y)*p.z);
}
float noise(vec2 p){
	vec2 i=floor(p),f=fract(p);
	f=f*f*(3.-2.*f);
	return mix(mix(hash21(i),hash21(i+vec2(1.,0.)),f.x),mix(hash21(i+vec2(0.,1.)),hash21(i+vec2(1.)),f.x),f.y);
}
void vertex() {pos=VERTEX;}
void fragment(){
	vec2 p = pos.xz;
	float n = noise(p*.105)+.38*noise(p*.45)+.13*noise(p*2.2);
	float r = noise(p*1.7);
	float sandiness = smoothstep(.24,.76,COLOR.r+(r-.5)*.42+(n-.72)*.3);
	vec3 grass=mix(meadow,straw,smoothstep(.27,1.18,n));
	float grain=texture(sand,p*.23).r;
	grass*=.66+grain*.63;
	vec3 path = mix(vec3(.34,.156,.071),vec3(.86,.52,.245),grain);
	path*=.76+.38*noise(p*.55)+.06*r;
	path*=.8+.2*smoothstep(.07,.15,abs(COLOR.r-.69));
	vec3 albedo=mix(grass,path,sandiness);
	albedo=mix(albedo,vec3(.085,.178,.11)*(.44+grain),smoothstep(.15,.8,COLOR.g+.14*r));
	albedo=mix(albedo,vec3(.20,.166,.147)*(.35+grain),smoothstep(.25,.8,COLOR.b+.12*n));
	ALBEDO=albedo*(1.-wet*.26);
	ROUGHNESS=.99-wet*.23;
}
