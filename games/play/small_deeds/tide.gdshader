shader_type spatial;
uniform vec3 deep:source_color;
uniform vec3 crest:source_color;
varying vec3 place;
void vertex(){
	place=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;
	VERTEX.y+=sin(place.x*1.25+TIME*1.4+sin(place.z*0.82))*0.045;
}
void fragment(){
	vec2 p=place.xz*vec2(1.2,3.7);
	float t=TIME*1.4;
	float n=sin(p.y+t+sin(p.x*1.1+t*.7)*2.)+sin(p.y*1.7+p.x+sin(t-p.x)*1.6);
	float l=sin(p.x*.34+sin(p.y*.19+t*.55))*0.12+sin(p.y*.06+t*.26)*.07;
	ALBEDO=mix(deep,crest,clamp(.41+l+n*.065,0.,1.)) + smoothstep(1.78,1.97,n)*.27;
	ROUGHNESS=.34;
	SPECULAR=.35;
}
