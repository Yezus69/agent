shader_type spatial;
render_mode cull_disabled, diffuse_burley;
uniform vec3 grass : source_color;
uniform vec3 bright : source_color;
uniform vec3 shadows : source_color;
varying vec3 world;

float hash(vec2 p){
	vec3 p3=fract(vec3(p.xyx)*0.1031);
	p3+=dot(p3,p3.yzx+33.33);
	return fract((p3.x+p3.y)*p3.z);
}
float n(vec2 p){
	vec2 a=floor(p), b=fract(p);
	b=b*b*(3.-2.*b);
	return mix(mix(hash(a),hash(a+vec2(1.,0)),b.x),mix(hash(a+vec2(0.,1)),hash(a+1.),b.x),b.y);
}
void vertex(){world=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;}
void fragment(){
	vec2 p=world.xz;
	float a=n(p*0.61), b=n(p*2.8+19.), c=n(p*12.6);
	float lightmix=0.58*n(p*0.28)+0.32*a+0.15*b+0.08*c;
	vec3 ground=mix(shadows,grass,smoothstep(0.22,0.5,lightmix));
	ground=mix(ground,bright,smoothstep(0.52,0.85,lightmix));
	float d=UV.x+0.47*a+0.37*b+0.2*c;
	ground=mix(ground,mix(vec3(0.45,0.222,0.066),vec3(1.,0.716,0.35),0.35*a+0.4*b+0.25*c),1.0-smoothstep(1.12,1.62,d));
	ground*=0.86+0.23*c;
	float edge=world.y+0.2*b+0.1*c;
	float line=step(0.00,edge);
	vec3 dirt=mix(vec3(0.245,0.090,0.05),vec3(0.44,0.2,0.083),smoothstep(-0.56,-0.02,edge));
	dirt*=0.68+0.45*a+0.12*c+0.14*step(0.56,b);
	ground=mix(dirt,ground,smoothstep(-0.035,0.055,edge));
	ALBEDO=ground*(0.58+0.42*smoothstep(-0.34,0.07,edge));
	ROUGHNESS=0.93;
	SPECULAR=0.16;
}
