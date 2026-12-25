shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never;
varying vec3 world;
void vertex() {
	world=(MODEL_MATRIX*vec4(VERTEX,1.0)).xyz;
}
void fragment(){
	float y=world.y;
	float band=step(0.93,fract(0.87*y-0.7*TIME));
	float hashmark=step(0.53,fract(64.0*UV.x+y*0.58+TIME));
	float ground=1.0-smoothstep(0.0,0.26,abs(y));
	ALBEDO=mix(vec3(1.3,0.026,0.105),vec3(2.4,0.56,0.09),ground+band*0.6);
	ALPHA=(0.16+0.06*hashmark+band*0.26+0.5*ground)*(1.0-smoothstep(2.0,8.0,y));
}
