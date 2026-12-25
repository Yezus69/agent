shader_type spatial;
render_mode unshaded;
uniform float dawn = 0.;
varying vec3 pos;
void vertex(){pos=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;}
float hash(vec2 q){
	q=fract(q*vec2(.1031,.1030));
	q+=dot(q,q.yx+33.33);
	return fract((q.x+q.y)*q.x);
}
void fragment(){
	vec3 view=normalize(pos-CAMERA_POSITION_WORLD);
	vec2 uv=vec2(atan(view.x,view.z),view.y);
	uv.x+=dot(pos.xz,vec2(.021));
	vec3 sky=mix(vec3(.21,.155,.48),vec3(.008,.035,.14),smoothstep(-.18,.32,uv.y));
	sky+=vec3(.76,.32,.13)*dawn;
	vec2 st=uv*36.;
	sky+=step(0.91,hash(floor(st)))*(1.-smoothstep(0.02,0.102,length(fract(st)-0.5)))*2.;
	for (int i=0;i<3;i++){
		float k=float(i);
		float x=uv.x*(14.-k*3.)+95.*k;
		float h=hash(vec2(floor(x),k))*0.21-0.038-0.12*k;
		float win=hash(floor(vec2(x*5.,uv.y*38.)));
		vec2 q=abs(fract(vec2(x*5.,uv.y*38.))-0.5);
		if (uv.y<h-0.04*step(.21,abs(fract(x)-0.5))){
			sky=vec3(.014,.031,.114)*(1.25-0.41*k);
			if(q.x<.219 && q.y<.32 && win>.7) sky+=vec3(1.,.59,.19)*(win-0.63)*1.4;
		}
	}
	ALBEDO=sky*1.7+vec3(.014,.052,.125);
}
