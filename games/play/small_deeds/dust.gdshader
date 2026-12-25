shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled;
uniform vec3 hue : source_color;
uniform float drift;
void vertex(){
	float id=float(INSTANCE_ID);
	float u=TIME*(.76+fract(id*.717)*.28)+id;
	VERTEX.x+=sin(u*.87)*.64;
	VERTEX.z+=cos(u*.36)*.9;
	VERTEX.y+=mod(7.0+sin(id*12.43)*5.0+TIME*drift,12.)-5.;
}
void fragment(){ ALBEDO=hue*1.7; }
