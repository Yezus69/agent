shader_type spatial;
render_mode cull_disabled;
uniform float center;
uniform float time;
varying vec2 p;
void vertex(){
	p=VERTEX.xz;
	VERTEX.y+=.028*sin(2.*p.x+time*2.)+.042*cos(p.y*3.-time*2.);
}
void fragment(){
	float r=length(p);
	if(r>12.4 || p.x<center) discard;
	float glow=sin(p.y*4.+time+sin(3.*p.x-time))+cos(p.x*5.-time*1.5+sin(p.y*2.+time));
	float foam=max(smoothstep(1.85,2.,glow),smoothstep(.22,.0,min(12.15-r,p.x-center)));
	ALBEDO=mix(vec3(.032,.46,.62),vec3(.8,1.,1.),foam);
	ALPHA=.22+.55*foam;
	ROUGHNESS=.55; SPECULAR=.13;
}
