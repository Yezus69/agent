shader_type spatial;
render_mode blend_mix, unshaded, shadows_disabled, depth_draw_never;
uniform vec3 tint : source_color = vec3(.25,.89,1.);
uniform float damage = 0.;
uniform float flash = 0.;
varying vec3 ball;
void vertex() {ball=NORMAL;}
float hash(vec3 p) {return fract(sin(dot(p,vec3(52.67,17.34,81.46)))*338.234);}
float crack(vec3 pos) {
	vec3 grid=floor(pos);
	vec2 ds=vec2(15.);
	for(int i=0;i<27;i++){
		vec3 p=grid+vec3(float(i%3),float(i/3%3),float(i/9))-1.;
		vec3 d=p+vec3(hash(p),hash(p.yzx+13.),hash(p+22.))-pos;
		float r=dot(d,d);
		ds.y=min(ds.y,max(ds.x,r)); ds.x=min(ds.x,r);
	}
	return smoothstep(.05,.005,ds.y-ds.x);
}
void fragment(){
	vec3 n = normalize(NORMAL);
	float edge = 1.-max(0.,dot(n,VIEW));
	float f = pow(edge,1.72);
	vec2 p = vec2(n.x*.8+n.y*.6,n.y*.8-n.x*.6);
	float spot=1.-smoothstep(.87,1.,length((p-vec2(.02,.72))*vec2(3.3,11.)));
	spot+=1.-smoothstep(.7,1.,length((p-vec2(.39,.59))*vec2(13.,17.)));
	spot+=.75*(1.-smoothstep(.1,.16,length(p-vec2(-.73,-.24))));
	spot+=.83*(1.-smoothstep(.013,.034,abs(edge-.41)))*smoothstep(.34,.78,n.y);
	float band=1.-smoothstep(.015,.033,abs(ball.y));
	float etch=0.;
	if(damage>.04) etch=crack(ball*3.6)*smoothstep(.3-damage*1.3,.56-damage*.86,ball.x);
	float white=spot+etch+flash;
	vec3 c=mix(tint,vec3(.96,1.,1.),f);
	c=mix(c,vec3(.008,.082,.17),smoothstep(.56,.84,edge));
	c=mix(c,vec3(1.,.68,.17),band*.75);
	ALBEDO=c+vec3(white);
	ALPHA=clamp(.074+f*1.58+spot*.87+band*.39+etch*.94+flash,0.,1.);
}
