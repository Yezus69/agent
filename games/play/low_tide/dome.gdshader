shader_type sky;
uniform vec3 high : source_color;
uniform vec3 haze : source_color;
uniform vec3 light : source_color;
uniform vec3 sun;
uniform float cloud;
float rand(vec2 uv){
	vec3 k=fract(uv.xyx*vec3(.201,.139,.167));
	k+=dot(k,k.zxy+9.17);
	return fract(k.x*k.y+k.z);
}
float noise(vec2 p){
	vec2 i=floor(p),u=fract(p);
	u=u*u*(3.-2.*u);
	return mix(mix(rand(i),rand(i+vec2(1,0)),u.x),mix(rand(i+vec2(0,1)),rand(i+1.),u.x),u.y);
}
void sky(){
	float h=max(EYEDIR.y,0.);
	float lu=max(0.,dot(sun,EYEDIR));
	vec3 sky=mix(haze,high,smoothstep(.0,.73,h));
	vec2 uv=EYEDIR.xz*2.6/(h+.07);
	float a=noise(uv)*.64+noise(uv*2.8)*.26+noise(uv*7.)*.10;
	sky=mix(sky,mix(haze,light,smoothstep(cloud,cloud+.22,a)),smoothstep(cloud-.055,cloud,a)*smoothstep(0.,.15,h));
	sky+=light*(pow(lu,18.)*.42+smoothstep(.997,.998,lu));
	COLOR=sky;
}
