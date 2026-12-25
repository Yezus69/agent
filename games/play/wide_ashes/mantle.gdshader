shader_type spatial;
render_mode cull_disabled;
uniform float speed;
void vertex(){
	float u=UV.y;
	float side=UV.x-.5;
	float wave=sin(TIME*6.+u*5.)*.06+cos(TIME*4.+u*12.+side*9.)*.05;
	VERTEX=vec3(side*(.38+.41*u)+u*u*(wave+.15),-u*(.98-speed*.43)+wave*u,.11+u*(.24+speed*.65)+wave*u+.03*sin(side*20.));
	NORMAL=normalize(vec3(.15*sin(side*20.),.55,1.));
}
void fragment(){
	vec2 p=UV-.5;
	if (p.y>.45-abs(p.x)*.26-.032*sin(p.x*51.)) discard;
	float trim=step(.444,abs(p.x))+step(abs(p.y-.355+abs(p.x)*.26),.014);
	float sun=abs(length(p*vec2(1.,1.4)+vec2(0.,.18))-.18);
	trim+=step(sun,.027)+step(abs(p.x),.014)*step(.19,abs(p.y+.14));
	ALBEDO=mix(vec3(.7,.018,.008),vec3(1.,.55,.12),clamp(trim,0.,1.))*(.75+.21*sin(p.x*23.+p.y*2.));
	EMISSION=ALBEDO*.22;
	ROUGHNESS=1.;
}
