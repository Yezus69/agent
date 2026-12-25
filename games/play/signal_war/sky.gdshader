shader_type sky;
render_mode use_quarter_res_pass;
uniform vec3 zenith : source_color = vec3(0.1,0.45,0.76);
uniform vec3 haze : source_color = vec3(1.0,0.92,0.7);
float hash(vec2 uv) {
	vec3 a=fract(uv.xyx*.11369);
	a+=dot(a,a.yzx+19.19);
	return fract((a.x+a.y)*a.z);
}
float value(vec2 uv){
	vec2 i=floor(uv),f=smoothstep(0.0,1.,fract(uv));
	return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
void sky(){
	if(AT_QUARTER_RES_PASS){
		float y=clamp(EYEDIR.y,0.,1.);
		vec2 v=EYEDIR.xz/(.12+y)*2.;
		float n=value(v)*.71+value(v*2.25)*.21+value(v*5.)*.08;
		vec3 c=mix(haze,zenith,1.0-exp(-y*6.5));
		vec3 clouds=mix(haze*0.85,vec3(1.35,1.2,1.1),smoothstep(.55,.65,n));
		COLOR=mix(c,clouds,smoothstep(.525,.535,n)*smoothstep(.04,.22,y));
	} else {
		COLOR=QUARTER_RES_COLOR.rgb;
	}
}
