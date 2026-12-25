shader_type spatial;
render_mode diffuse_lambert;
uniform vec3 banks[5];
varying vec2 world;
void vertex(){
	world=(MODEL_MATRIX*vec4(VERTEX,1.)).xz;
}
float hash(vec2 p){return fract(52.982*fract(dot(p,vec2(0.06711,0.005837))));}
float n(vec2 p){
	vec2 a=floor(p), b=fract(p);
	b=b*b*(3.-2.*b);
	return mix(mix(hash(a),hash(a+vec2(1.,0)),b.x),mix(hash(a+vec2(0.,1)),hash(a+1.),b.x),b.y);
}
void fragment(){
	vec2 p=world;
	float t=TIME*0.7;
	float d=100.;
	for(int i=0;i<5;i++){
		d=min(d,distance(banks[i].xy,p)-banks[i].z);
	}
	float rip=n(p*vec2(1.2,4.)+vec2(-t,0.7*t));
	float swell=n(p*0.61-vec2(0.56*t,0.13*t));
	float edge=d+0.19*rip-0.1*sin(t*3.+p.y*1.4+p.x*1.21);
	float wave=sin(edge*8.-3.*t+swell*3.);
	vec3 deep=mix(vec3(0.008,0.1,0.26),vec3(0.018,0.38,0.49),0.72*swell+0.28*rip);
	vec3 col=mix(vec3(0.08,0.59,0.52),deep,smoothstep(0.1,3.9,edge));
	float sparkle=smoothstep(0.886,0.94,rip)*smoothstep(0.40,0.68,swell);
	float crest=(1.-smoothstep(0.52,0.61,edge))+0.6*smoothstep(0.72,0.91,wave)*smoothstep(0.88,0.96,swell*0.66+rip*0.38+0.25)*(1.-smoothstep(0.5,2.,d));
	col=mix(col,vec3(0.68,0.92,0.86),min(1.,crest+sparkle));
	ALBEDO=col;
	EMISSION=col*0.14+vec3(0.64,0.95,1.)*sparkle;
	ROUGHNESS=0.34;
	SPECULAR=0.14;
}
