shader_type spatial;
render_mode cull_disabled, specular_disabled;
uniform float clock;
uniform vec3 tint : source_color;
uniform float reach=1.;
uniform float wind=1.;
uniform bool flag=false;
void vertex(){
	float u=UV.y;
	if(flag){
		VERTEX.x+=u*wind*reach;
		VERTEX.z+=u*.42*sin(clock*5.-u*6.+MODEL_MATRIX[3].x);
		VERTEX.y+=u*.25*cos(clock*3.-u*5.);
	}else{
		VERTEX.x+=u*(.41*sin(clock*2.5-u*6.)+.35*wind);
		VERTEX.z+=u*(reach+.09*cos(clock*5.-u*7.));
		VERTEX.y-=u*(.9-.46*reach+.11*sin(clock*6.-u*8.));
	}
}
void fragment(){
	float mark=step(.46,abs(UV.x-.5))+step(.87,UV.y)*step(UV.y,.91);
	if(flag){
		float v=abs(UV.x-.5)+abs(UV.y-.3)*1.52;
		mark+=step(.24,v)*step(v,.30)+step(v,.11);
	}
	ALBEDO=mix(tint,vec3(1.,.67,.16),clamp(mark,0.,1.));
	EMISSION=ALBEDO*.28;
}
