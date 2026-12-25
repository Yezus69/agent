shader_type spatial;
render_mode unshaded, cull_disabled, blend_add, depth_draw_never;
uniform vec3 tone : source_color;
uniform float fall;
uniform float extent;
varying float fade;
void vertex(){
	vec3 p=MODEL_MATRIX[3].xyz;
	float seed=float(INSTANCE_ID)*63.47;
	p.y+=TIME*fall;
	p.x+=sin(.78*TIME+seed)*1.2;
	p.z+=cos(.61*TIME+seed)*1.6;
	vec3 d=mod(p-CAMERA_POSITION_WORLD+18.,36.)-18.;
	vec3 at=CAMERA_POSITION_WORLD+d;
	fade=smoothstep(2.,6.,length(d))*(1.-smoothstep(12.,18.,length(d)));
	float glow=.5+.4*sin(3.*TIME+seed);
	POSITION=PROJECTION_MATRIX*(VIEW_MATRIX*vec4(at,1.)+vec4(VERTEX.xy*extent*vec2(1.,1.+glow),0.,0.));
}
void fragment(){
	float g=1.-smoothstep(.06,.47,length(UV-.5));
	ALBEDO=tone*1.6;
	ALPHA=g*fade;
}
