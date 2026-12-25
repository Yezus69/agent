shader_type spatial;
render_mode unshaded, shadows_disabled, cull_disabled;

varying float value;
void vertex(){
	vec3 p = INSTANCE_CUSTOM.xyz;
	p.x = fract(p.x + TIME * .31 + 0.024 * cos(TIME*2. + p.y*12.));
	p.y = fract(p.y - TIME * (.21 + INSTANCE_CUSTOM.w * .19));
	vec3 off=(p-.5)*vec3(36.,19.,36.);
	value=1.-smoothstep(10.,18.,length(off));
	vec3 v = VERTEX;
	v.x += v.y * -.85;
	VERTEX=off+mat3(INV_VIEW_MATRIX)*v;
}
void fragment(){
	float d=length(UV-.5);
	ALBEDO=vec3(.87,.97,1.);
	ALPHA=value*smoothstep(.49,.10,d)*.9;
}
