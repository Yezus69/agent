shader_type sky;
uniform bool night = false;
uniform vec2 shift = vec2(0.0);

float hash(vec2 p) {
	vec3 a = fract(vec3(p.xyx) * vec3(0.1031, 0.1137, 0.1379));
	a += dot(a,a.yzx + 19.19);
	return fract((a.x+a.y)*a.z);
}

float mist(vec2 pos) {
	vec2 p = floor(pos);
	vec2 r = smoothstep(vec2(0.0),vec2(1.0),fract(pos));
	return mix(mix(hash(p),hash(p+vec2(1,0)),r.x),mix(hash(p+vec2(0,1)),hash(p+1.),r.x),r.y);
}

void sky() {
	vec3 low = night ? vec3(0.128,0.176,0.28) : vec3(1.63,1.26,0.88);
	vec3 high = night ? vec3(0.009,0.015,0.058) : vec3(0.027,0.184,0.46);
	float y = max(0., EYEDIR.y);
	vec3 base = mix(low,high,1.-exp(-4.9*y));
	vec2 q = shift+EYEDIR.xz/(0.13+y)*vec2(1.6,4.0);
	float ice = mist(q)*0.54 + mist(q*2.15)*0.28 + mist(q*4.6)*0.12 + mist(q*10.2)*0.06;
	float density = smoothstep(0.44,0.74,ice)*smoothstep(0.,0.22,y);
	base = mix(base,mix(high,low,0.8-0.38*ice),density*0.77);
	if (night) {
		float spark = step(0.998,hash(floor(EYEDIR.xz/(0.44+y)*385.)));
		base += vec3(0.47,0.63,0.89)*spark*(1.0-density)*smoothstep(0.12,0.48,y);
	}
	if (LIGHT0_ENABLED) {
		float sun = max(0., dot(EYEDIR,LIGHT0_DIRECTION));
		vec3 light = night ? vec3(0.63,0.76,1.0) : vec3(1.,0.69,0.39);
		base += light*((night?0.32:1.7)*pow(sun,22.)+smoothstep(0.99952,0.9996,sun)*4.);
	}
	COLOR = base;
}
