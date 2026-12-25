shader_type canvas_item;
uniform float pain;
uniform float dying;
uniform float rain;
uniform float end;
uniform float now;
float hash(vec2 p) {return fract(sin(dot(p,vec2(132.2,53.145)))*4583.153);}
void fragment(){
	vec2 pos = UV-0.5;
	float shade=smoothstep(.12,.76,length(pos));
	float alpha=shade*shade*.45;
	vec3 tone = mix(vec3(.015,.01,.068),vec3(.68,.04,.025),pain);
	alpha = max(alpha,pain*shade*.88);
	vec3 fog=vec3(.76,.85,.95);
	if(rain>.01){
		vec2 q = vec2(UV.x+UV.y*.13,UV.y-now*1.64)*vec2(192,8);
		q.y+=hash(floor(q.xx))*18.;
		float drops=step(.72,hash(floor(q)))*smoothstep(.30,0.,abs(fract(q.x)-.5))*smoothstep(.30,.01,abs(fract(q.y)-.4));
		alpha+=drops*rain*.14;
		tone=mix(tone,fog,drops*rain);
	}
	tone=mix(tone,vec3(.014,.009,.024),dying);
	tone=mix(tone,vec3(1.,.9,.65),end);
	COLOR=vec4(tone,max(alpha,max(dying*.93,end)));
}
