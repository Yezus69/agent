shader_type spatial;
render_mode cull_disabled, unshaded, depth_prepass_alpha;
uniform vec3 deep : source_color;
uniform vec3 shallow : source_color;
uniform vec3 light : source_color;
uniform float opacity = .87;
uniform float speed = 1.;
uniform float heat = .0;
varying vec3 pos;
float hash(vec2 p){
	vec3 v=fract(p.xyx*vec3(.1031,.1030,.0973));
	v+=dot(v,v.yzx+33.33);
	return fract((v.x+v.y)*v.z);
}
float noise(vec2 p) {
	vec2 b=floor(p);
	vec2 u=fract(p);
	u=u*u*(3.-2.*u);
	return mix(mix(hash(b),hash(b+vec2(1,0)),u.x),mix(hash(b+vec2(0,1)),hash(b+1.),u.x),u.y);
}
void vertex() {pos=VERTEX;}
void fragment() {
	vec2 p=pos.xz;
	float t=TIME*speed;
	float h=noise(p*.33+t*.13);
	float r=noise(vec2(p.x*.67,p.y*2.1)+h+t*.24);
	float n=noise(p*.097-h*.13);
	float shore=noise(p*.48+vec2(t*.08,h))+.08*r;
	float foam=smoothstep(.72,.77,shore)+.32*smoothstep(.68,.81,r);
	vec3 c=mix(deep,shallow,n*.58+.42*h);
	c=mix(c,light*(1.+heat),foam);
	ALBEDO=c;
	ALPHA=min(1.,opacity+foam*.16);
}
