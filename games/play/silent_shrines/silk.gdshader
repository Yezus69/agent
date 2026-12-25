shader_type spatial;
render_mode cull_disabled;
uniform vec3 dye : source_color;
void vertex(){
	float a=TIME*2.+MODEL_MATRIX[3].x;
	VERTEX.z+=UV.y*(.5+.17*sin(a+UV.x*5.+UV.y*7.));
	VERTEX.x+=UV.y*sin(a+UV.y*3.)*.25;
}
void fragment(){
	vec2 uv=abs(UV-.5);
	float stripe=step(.42,uv.x)+step(.46,uv.y)+step(.45,uv.x);
	float sigil=step(.135,uv.x*.55+uv.y*1.35)*step(uv.x*.55+uv.y*1.35,.17);
	ALBEDO=mix(dye,vec3(1.,.69,.21),clamp(sigil+stripe,0.,1.));
	EMISSION=ALBEDO*.22;
}
