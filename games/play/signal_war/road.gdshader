shader_type spatial;
render_mode world_vertex_coords;
uniform sampler2D pave : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
varying vec3 pos;
void vertex(){
	pos = VERTEX;
}
float hash(vec2 a) {
	vec3 p = fract(a.xyx*0.1031);
	p += dot(p, p.yzx+33.33);
	return fract((p.x+p.y)*p.z);
}
float noise(vec2 p) {
	vec2 q = floor(p), t = smoothstep(0.0,1.0,fract(p));
	return mix(mix(hash(q),hash(q+vec2(1,0)),t.x),mix(hash(q+vec2(0,1)),hash(q+1.),t.x),t.y);
}
void fragment() {
	vec2 uv=pos.xz;
	float n=noise(uv*.34)*.67+noise(uv)*.25+noise(uv*7.)*.08;
	vec3 c=texture(pave,uv*.31).rgb;
	c*=.93+.17*noise(uv*21.);
	vec3 dust=vec3(.74,.47,.25)*(.77+.25*noise(uv*13.));
	ALBEDO=mix(dust,c*vec3(.92,.83,.78),smoothstep(.3,.51,n))*(.83+.24*noise(uv*.1));
	ROUGHNESS=1.;
	SPECULAR=.1;
}
