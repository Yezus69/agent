shader_type spatial;
uniform vec3 base : source_color;
varying vec2 p;
void vertex(){p=UV;}
void fragment(){
	vec2 uv=p*vec2(1.32,1.78);
	float f=0.;
	float shade=0.;
	for(int i=0;i<2;i++){
		vec2 q=vec2(fract(uv.x+float(i)*0.5)-0.5,fract((uv.y+float(i))*0.5)*2.);
		q.y*=0.51;
		float r=length(q);
		float a=atan(q.x,0.51-q.y);
		float petal=smoothstep(0.91,1.0,cos(a*22.0))*0.43;
		f = r<0.501 ? max(f,max(petal,smoothstep(0.475,0.487,r))) : f;
		shade+=sin(r*7.5)*0.056;
	}
	vec3 dye=base*(0.96+shade+cos(p.x*188.0)*0.05);
	ALBEDO=mix(dye,vec3(0.68,0.49,0.19),0.19*f);
	ROUGHNESS=0.82;
}
