shader_type spatial;
render_mode diffuse_lambert_wrap, specular_disabled;
uniform sampler2D turf : source_color,filter_linear_mipmap_anisotropic,repeat_enable;
uniform sampler2D grit : source_color,filter_linear_mipmap_anisotropic,repeat_enable;
uniform vec3 meadow : source_color;
uniform vec3 deep : source_color;
varying vec3 pos;

float hash(vec2 v) {
	return fract(sin(dot(v, vec2(41.85,87.4)))*2097.2);
}
float noise(vec2 p) {
	vec2 b=floor(p), t=smoothstep(vec2(0.),vec2(1.),fract(p));
	return mix(mix(hash(b), hash(b+vec2(1.,0.)),t.x),mix(hash(b+vec2(0.,1.)),hash(b+1.),t.x),t.y);
}
void vertex() {
	pos=VERTEX;
}
void fragment() {
	vec2 p=pos.xz;
	vec3 a=texture(turf,p*0.245).rgb;
	vec3 b=texture(grit,p*0.13).rgb;
	float patch=noise(p*0.062)*0.61+noise(p*0.36)*0.26+noise(p*1.8)*0.13;
	float cover=smoothstep(0.21,0.8,patch);
	vec3 grass=mix(deep,meadow,cover)*(0.52+1.35*a.g);
	float sand=max(1.-smoothstep(0.58,1.63,pos.y+patch-0.6),smoothstep(0.32,0.74,COLOR.r+patch*0.45));
	vec3 path=b*vec3(1.38,1.05,0.82)*(0.73+patch*0.51);
	vec3 col=mix(grass,path,sand);
	col*=1.-COLOR.g*0.38;
	col*=0.77+smoothstep(0.03,0.55,pos.y)*0.23;
	ALBEDO=col;
	ROUGHNESS=1.;
}
