shader_type spatial;
render_mode cull_disabled, depth_draw_never, unshaded;
void fragment(){
	float rim = 1.-abs(dot(NORMAL,VIEW));
	float stripe = smoothstep(.89,.99,cos(UV.x*50.265482));
	float side=smoothstep(.024,.0,abs(fract(UV.y*.25)-.5));
	float glint = smoothstep(.91,1.,cos(UV.x*18.85+.42));
	ALBEDO=mix(vec3(.01,.5,.72),vec3(.67,1.,1.),stripe+glint*.53);
	ALPHA=(.075+rim*rim*.29+stripe*.22+side*.19+glint*.14)*smoothstep(2.85,5.65,-VERTEX.z);
}
