shader_type spatial;
render_mode cull_disabled, blend_mix, depth_draw_never, specular_schlick_ggx;

uniform sampler2D scene_depth : hint_depth_texture, repeat_disable, filter_nearest;
uniform vec3 shoal : source_color;
uniform vec3 abyss : source_color;
uniform vec3 gleam : source_color;
uniform float clarity;
uniform float clock;
uniform vec3 wake;
uniform vec3 intake;
uniform float run;
uniform float rip;
varying vec3 w;
float hash(vec2 p){
	vec3 u=fract(vec3(p.xyx)*vec3(.1031,.11369,.13787));
	u+=dot(u,u.yzx+19.19);
	return fract((u.x+u.y)*u.z);
}
float noise(vec2 p){
	vec2 i=floor(p),u=fract(p);
	u=u*u*(3.-2.*u);
	return mix(mix(hash(i),hash(i+vec2(1,0)),u.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),u.x),u.y);
}
void vertex(){
	w=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;
	VERTEX.y+=.038*sin(w.z*2.8+clock*2.)+.035*cos(w.x*2.+w.z*.7+clock*2.8);
}
void fragment(){
	vec2 p=w.xz;
	float z=textureLod(scene_depth,SCREEN_UV,0.).x;
	vec4 at=INV_PROJECTION_MATRIX*vec4(SCREEN_UV*2.-1.,z,1.);
	float d=clamp(-at.z/at.w+VERTEX.z,0.,50.);
	float t=clock*.47;
	float da=length(p-intake.xz);
	float dw=length(p-wake.xz);
	float a=noise(p*vec2(.87,2.2)+vec2(t,-t));
	float b=noise((p+vec2(.4*a,0.))*vec2(1.35,4.2)-vec2(.6*t,-t*.7));
	float f=a*.72+b*.28;
	float foam=1.-smoothstep(.075,.29,d-.39*(b-.3));
	foam+=step(.835,f)*.65;
	foam+=step(.947,cos(d*11.+b*6.-t*4.))*smoothstep(1.6,.1,d)*.44;
	foam+=smoothstep(.82,.935,b)*.65;
	foam+=smoothstep(1.6,.3,dw)*smoothstep(.5,1.,sin(dw*14.+2.*a-clock*7.))*run;
	foam+=smoothstep(5.,.5,da)*smoothstep(.55,.97,sin(da*5.+a*6.+clock*4.))*rip;
	float edge=pow(1.-abs(dot(VIEW,NORMAL)),3.);
	vec3 col=mix(shoal,abyss,clamp(d*.105+f*.35,0.,1.));
	col=mix(col,gleam,edge*.48+smoothstep(.5,.54,f)*.065);
	col=mix(col,vec3(.85,1.,1.),clamp(foam,0.,1.));
	ALBEDO=col*.47;
	EMISSION=col*.38;
	ROUGHNESS=.29;
	SPECULAR=.18;
	NORMAL=normalize(NORMAL+vec3(.12*a-.06,.13*b-.065,.13*f-.065));
	ALPHA=clamp(.19+clarity*(1.-exp(-d*.27))+.48*edge+foam*.66,.24,.985);
}
