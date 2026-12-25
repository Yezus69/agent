shader_type spatial;
render_mode cull_disabled,depth_draw_never;
uniform vec3 tint:source_color=vec3(.05,.52,.55);
varying vec3 p;
void vertex(){
	p=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;
}
void fragment(){
	vec2 q=p.xz;
	float s=sin(TIME+q.x*4.+sin(2.*q.y))+cos(1.9*TIME-q.y*6.+cos(q.x*3.2));
	float wave=sin(q.x*11.+q.y*18.+s*2.)+cos(q.y*22.-1.2*TIME+s*2.);
	float glint=pow(clamp(.5*wave,0.,1.),5.);
	float rim=pow(1.-max(0.,dot(NORMAL,VIEW)),3.);
	ALBEDO=tint*(.33+.08*s);
	EMISSION=tint*(.12+rim*1.3+glint*.82);
	NORMAL=normalize(NORMAL+vec3(.12*s,.05*wave,.08*wave));
	METALLIC=.35;
	ROUGHNESS=.18;
	ALPHA=clamp(.49+rim+glint,.38,.94);
}
