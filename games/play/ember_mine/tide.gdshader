shader_type spatial;
render_mode unshaded, cull_disabled;
instance uniform float covered;
varying vec3 point;
void vertex(){
	point=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;
	VERTEX.y+=.07*sin(point.x*5.+TIME*4.)+.05*sin(point.x*3.-TIME*2.);
}
void fragment(){
	float f=sin(point.x*6.2+point.y*13.+TIME*3.)*sin(point.y*19.+point.x*2.6+TIME*1.47);
	vec3 c=mix(vec3(.006,.09,.34),vec3(.025,.6,.84),1.-UV.y);
	c+=.18*smoothstep(.65,.94,f);
	if(UV.y<.06 && covered<.5) c=vec3(.54,1.,1.5);
	ALBEDO=c;
	ALPHA=(UV.y<.06)?.90:.52;
}
