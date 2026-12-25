shader_type spatial;
render_mode cull_disabled;
uniform vec3 deep : source_color;
uniform vec3 foam : source_color;
uniform float rim;
varying vec2 surf;
float hash(vec2 p){
	vec3 p3=fract(p.xyx*.1031);
	p3+=dot(p3,p3.yzx+33.33);
	return fract((p3.x+p3.y)*p3.z);
}
float noise(vec2 p){
	vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
	return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1)),f.x),f.y);
}
void vertex(){
	surf=(MODEL_MATRIX*vec4(VERTEX,1.)).xz;
}
void fragment(){
	vec2 pos=surf*vec2(.4,1.);
	float a=noise(pos+vec2(TIME*.36,0.));
	float b=noise(pos*1.8-vec2(.2,TIME*.29));
	float f=.4*a+.6*b;
	float sides=length(surf);
	float edge=smoothstep(rim-1.2,rim,sides+f*.48)*(1.-smoothstep(rim,rim+.52,sides));
	float shine=smoothstep(.74,.8,f)+edge;
	vec3 c=mix(deep,foam,.08+f*.14+.19*smoothstep(.59,.64,f));
	ALBEDO=c;
	EMISSION=foam*shine*.63+c*.14;
	ROUGHNESS=.39;
	SPECULAR=.25;
}
