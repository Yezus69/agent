shader_type spatial;
render_mode diffuse_lambert;
varying vec2 p;
float hash(vec2 k){
	vec3 p3=fract(vec3(k.xyx)*.1031);
	p3+=dot(p3,p3.yzx+33.33);
	return fract((p3.x+p3.y)*p3.z);
}
void vertex(){p=(MODEL_MATRIX*vec4(VERTEX,1.)).xy;}
void fragment(){
	vec2 u=p*vec2(.66,.5);
	u.y+=u.x*.29;
	vec2 n=floor(u);
	vec2 f=fract(u);
	float size=1.5;
	float v=0.;
	float plane=0.;
	for(int i=-1;i<=1;i++){
		for(int j=-1;j<=1;j++){
			vec2 a=vec2(float(i),float(j));
			float z=hash(n+a);
			vec2 d=f-a-.8*vec2(z,hash(n+a+43.8))-.10;
			float length2=max(abs(d.x*.7)+abs(d.y),abs(d.x*1.11));
			if(length2<size){
				size=length2;
				v=z;
				plane= step(abs(d.x),abs(d.y))*sign(d.y)+sign(d.x)*.45;
			}
		}
	}
	vec3 hue=mix(vec3(.083,.079,.17),vec3(.028,.11,.17),smoothstep(15.,32.,-p.y));
	hue=mix(hue,vec3(.12,.042,.16),smoothstep(38.,58.,-p.y));
	hue=mix(hue,vec3(.17,.041,.065),smoothstep(66.,86.,-p.y));
	float shade=max(.05,.63+.56*v+.16*plane-.74*size+.11*hash(floor(p*18.)));
	ALBEDO=hue*shade;
	EMISSION=hue*shade*.11;
}
