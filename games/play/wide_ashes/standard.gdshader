shader_type spatial;
render_mode cull_disabled;
uniform vec3 hue : source_color=vec3(.62,.09,.04);
void vertex(){
	float sway=sin(TIME*3.+UV.y*4.+MODEL_MATRIX[3].x)+.4*sin(UV.x*13.+UV.y*6.+TIME*3.);
	VERTEX.z+=sway*.26*UV.y;
	VERTEX.x+=.4*UV.y;
}
void fragment(){
	vec2 p=UV-.5;
	float y=UV.y+.035*sin(42.*UV.x);
	float x=abs(p.x);
	if(y>.99-.26*x) discard;
	float r=length(p*vec2(1.,2.4));
	float trim=step(abs(x-.43),.022)+step(abs(r-.262),.032)+step(x,.019)*step(.264,r);
	ALBEDO=mix(hue,vec3(.85,.42,.11),trim)*(.82+.18*sin(UV.x*16.+UV.y*6.));
	ROUGHNESS=.95;
}
