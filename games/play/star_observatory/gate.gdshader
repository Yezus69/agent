shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never;
uniform vec3 tint : source_color;
uniform float online = 1.0;
void fragment(){
	vec2 p = UV*2.-1.;
	float r=length(p);
	if (r>1.) discard;
	float a=atan(p.x,p.y);
	float d=sin(a*6.+r*21.-TIME*2.)*.035;
	float s=pow(max(0.,sin(r*24.+d*8.-TIME*2.)),12.);
	vec3 c=tint*(.24+d+.6*s+pow(r,5.)*1.8);
	ALBEDO=mix(vec3(.012,.028,.072),c,online);
	ALPHA=.7+.24*r;
}
