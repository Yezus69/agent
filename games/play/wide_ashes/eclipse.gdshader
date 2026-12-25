shader_type spatial;
render_mode blend_mix, unshaded, cull_disabled;
uniform float open=0.;
uniform vec3 arcs;
void fragment() {
	vec2 p=UV-.5;
	float dist=length(p*vec2(1.,1.47));
	float a=atan(p.y*1.47,p.x);
	float t=mod(a+6.28318,6.28318);
	float seg=t/2.09439;
	float lit=seg<1.?arcs.x:(seg<2.?arcs.y:arcs.z);
	float bright=1.-smoothstep(.01,.035,abs(dist-.331));
	bright*=step(.027,fract(seg));
	float halo=.007/(.009+abs(dist-.332));
	float fire=sin(a*17.+dist*24.+TIME*2.)+cos(a*9.-TIME*2.6+dist*55.);
	float warp=sin(a*4.+TIME+dist*100.);
	float edge=halo*(.64+.12*fire+.19*warp);
	vec3 gold=vec3(1.,.47,.10);
	vec3 cloud=vec3(.13,.052,.026)*(.83+warp*.12+fire*.15);
	vec3 base=mix(vec3(.018,.009,.024),cloud,smoothstep(.22,.42,dist));
	vec3 color=base+gold*(bright*(.4+lit*3.)+edge);
	if (UV.y<.31 && dist>.51) discard;
	ALBEDO=mix(color,vec3(6.,3.,1.),open);
	ALPHA=clamp((1.-open)*1.2,0.,1.);
}
