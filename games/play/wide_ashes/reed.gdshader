shader_type spatial;
render_mode cull_disabled;
varying float blade;
void vertex() {
	vec3 w=MODEL_MATRIX[3].xyz;
	blade=clamp(VERTEX.y*2.6,0.,1.);
	float gust=sin(w.z*.73+w.x*.88+TIME*2.4)+.35*sin(w.z*2.7+TIME*4.);
	float f=1.-smoothstep(28.,43.,length(w-CAMERA_POSITION_WORLD));
	VERTEX.y=(VERTEX.y+.07)*f-.07;
	VERTEX.x+=gust*.21*blade*blade;
	NORMAL=vec3(0.,1.,0.);
}
void fragment(){
	NORMAL=VIEW_MATRIX[1].xyz;
	ALBEDO=pow(COLOR.rgb,vec3(1.85))*mix(.32,0.85,blade);
	BACKLIGHT=ALBEDO*.25;
	ROUGHNESS=1.;
}
