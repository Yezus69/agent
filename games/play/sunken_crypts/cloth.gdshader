shader_type spatial;
render_mode cull_disabled;
uniform float flow=0.;
uniform float banner=0.;
void vertex(){
	float x=UV.x;
	float y=UV.y;
	float folds=sin(x*23.+sin(y*3.+TIME*3.)*.7);
	float edge=sin(x*53.)*.022+sin(x*10.)*.04;
	VERTEX.y+=pow(y,5.)*(edge+abs(x-.5)*.32);
	if(banner<.5){
		VERTEX.x*=.67+y*.52;
		VERTEX.z+=.045*folds+.02+sin(y*2.7)*.073 + y*(.18+.31*flow)+y*y*.08*sin(y*6.4-TIME*5.);
		VERTEX.y+=flow*.39*y*y;
	}else{
		VERTEX.z+=.046*folds+y*y*.09*sin(y*3.+TIME*1.8);
	}
	NORMAL=normalize(vec3(-cos(x*23.+sin(y*3.+TIME*3.)*.7)*.75,.22,1.0));
}
void fragment(){
	float x=abs(UV.x-.5);
	float y=UV.y;
	float grain=fract(sin(dot(floor(UV*vec2(134.,172.)),vec2(39.132,71.73)))*3346.32);
	if(y>.92+grain*.08&& sin(x*75.)>.1)discard;
	float stripe=step(.419,x)*step(x,.438)+step(.471,x)*step(x,.494);
	vec2 p=vec2(x,(y-.38)*1.75);
	float rose=step(abs(length(p)-.18),.013)+step(p.y,-.08)*step(abs(p.x+p.y*.35),.012);
	float needle=step(p.x,.075*(1.-smoothstep(.0,.38,abs(p.y))));
	float hem=step(.816,y)*step(y,.836)+step(.847,y)*step(y,.86);
	vec3 col=mix(vec3(.34,.009,.018),vec3(.58,.24,.043),clamp(stripe+hem+needle+rose,0.,1.));
	ALBEDO=col*(.67+.36*grain)*(1.-y*y*.55);
	ROUGHNESS=.73;
}
