shader_type spatial;
render_mode unshaded, blend_add, cull_disabled, shadows_disabled, depth_draw_never;
uniform vec3 hue : source_color;
uniform float snow;
varying float power;
float rand(float x) {
	return fract(sin(x * 52.321) * 2431.29);
}
void vertex() {
	float id = float(INSTANCE_ID)+.1;
	float a = rand(id);
	float b = rand(id+17.);
	float phase = TIME*(.36+a) + id*5.;
	vec3 p = vec3(36.*(a-.5),12.*rand(id+2.),36.*(b-.5));
	p.xz += vec2(sin(phase),cos(phase*1.2))*.9;
	p.y = mod(p.y+TIME*mix(.17,-1.82,snow)*(a+.66),12.)-3.;
	vec3 d = mod(p-CAMERA_POSITION_WORLD,vec3(36.,12.,36.))-vec3(18.,6.,18.);
	float r = length(d);
	power = (.66+.34*cos(phase*2.5))*smoothstep(1.3,3.5,r)*(1.-smoothstep(11.,19.,r))*(1.-smoothstep(4.8,6.,abs(d.y)));
	vec3 q = (VIEW_MATRIX*vec4(CAMERA_POSITION_WORLD+d,1.)).xyz;
	VERTEX = q+vec3(VERTEX.xy*(.05+a*.13),0.);
	MODELVIEW_MATRIX=mat4(1.);
}
void fragment() {
	float r = length(UV-.5);
	ALBEDO = hue*1.72;
	ALPHA = power*(1.-smoothstep(.07,.46,r));
}
