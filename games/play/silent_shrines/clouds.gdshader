shader_type sky;
uniform vec3 high : source_color;
uniform vec3 low : source_color;
uniform vec3 puff : source_color;
uniform vec3 mist : source_color;
uniform sampler2D grain : repeat_enable,filter_linear_mipmap;
void sky(){
	vec3 d=EYEDIR;
	float h=clamp(d.y,0.,1.);
	vec2 uv=d.xz / (max(.03,h)+.09);
	float c=texture(grain,uv*.09).g*.6+texture(grain,uv*.25).g*.26+texture(grain,uv*.54).g*.14;
	vec3 base=mix(low,high,smoothstep(0.,.56,h));
	vec3 cloud=mix(mist,puff,smoothstep(.44,.65,c));
	base=mix(base,cloud,smoothstep(.53,.59,c)*smoothstep(.015,.17,h));
	float a=dot(d,normalize(vec3(.58,.31,-.8)));
	COLOR=base+vec3(1.,.66,.32)*(.45*pow(max(0.,a),12.)+1.5*smoothstep(.9978,.9981,a));
}
