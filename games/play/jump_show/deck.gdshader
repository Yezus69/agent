shader_type spatial;

uniform vec2 span;
uniform vec3 rubber : source_color;
uniform vec3 trim : source_color;
uniform int mark;
uniform int finish;
uniform int stuff;
uniform float travel;
uniform float clock;
uniform bool disc;
uniform bool track;
varying vec3 local;

void vertex(){
	local=VERTEX;
}

float band(float x, float center, float width){
	float aa=min(fwidth(x),0.05)+0.001;
	return 1.-smoothstep(width-aa,width+aa,abs(x-center));
}

void fragment(){
	vec2 p=local.xz;
	vec2 r=abs(p);
	vec2 edge=span*0.5-r;
	float rim=min(edge.x,edge.y);
	float dist=length(p);
	if(disc){rim=min(span.x,span.y)*.5-dist;}
	vec3 white=vec3(.95,.96,.9);
	float dotpattern=length(fract(p*6.)-.5);
	vec3 col=rubber*(.94+.06*smoothstep(.18,.3,dotpattern));
	float gloss=.55;
	if (stuff==1){
		float stripe=fract(p.x*3.1);
		col*=.9+.08*stripe+.035*sin(p.y*2.+sin(p.x*45.)*.8+p.x*100.);
		col*=.88+.12*smoothstep(0.,.04,stripe);
		gloss=.42;
	}
	if(stuff==2){
		col*=.95+.06*step(1.,mod(floor(p.x*1.6)+floor(p.y*1.6),2.));
		gloss=.37;
	}
	if(mark==1){
		float v=p.x*.6+p.y;
		float glint=band(mod(v,2.8),1.,.25)+band(mod(v,2.8),1.48,.085);
		col=mix(vec3(.14,.66,.94),vec3(.9,1.,1.),glint*.5+.15*sin(p.x*3.1));
		gloss=.12;
	}
	if(mark==2){
		float v=fract(p.x*3.);
		float crack=r.y-abs(sin(p.x*9.)*.2+p.x*.56);
		col*=1.-.54*band(crack,0.,.031)-.25*band(v,.5,.012);
	}
	if(mark==3){
		float v=p.y+clock*travel;
		col*=.8+.2*smoothstep(0.,.06,fract(v*2.));
		col=mix(col,white,band(mod(v-sign(travel)*r.x*.64,1.5),.65,.16)*.86);
	}
	if(mark==4){
		col=mix(col,white,.8*(band(dist,1.12,.05)+band(dist,.77,.18)+band(dist,.24,.22)));
	}
	if(mark==5){
		float stripe=fract((p.x+p.y)*1.65);
		col=mix(col,trim,band(stripe,.5,.25)*.5);
	}
	if(mark==6){
		col=mix(col,white,.6*band(dist,1.43,.12));
	}
	if(track && rim>.25){
		float lane=mod(p.x+1.11,2.22);
		col=mix(col,white,band(lane,1.88,.053)*.8);
	}
	if(mark==0 && rim>.25 && !track){
		float ring=band(dist,min(span.x,span.y)*.28,.022);
		col=mix(col,white,ring*.29);
	}
	if(finish==1 && r.x<1.27){
		col=mix(col,white,.92*(band(p.y-r.x*.63,-2.36,.21)+band(p.y-r.x*.63,-1.6,.21)));
	}
	if(finish==2 && r.y<.73){
		col=mix(vec3(.025,.012,.058),white,step(1.,mod(floor(p.x/.48)+floor(p.y/.48+.5),2.)));
	}
	col=mix(trim,col,smoothstep(.14,.17,rim));
	col=mix(col,white,band(rim,.18,.046)+.54*band(rim,.26,.013));
	if(disc && rim<.16 && sin(atan(p.y,p.x)*16.)>.05) col=white;
	if(!disc && edge.x<.145 && sin(p.y*5.55)>.14){col=mix(col,white,.8);}
	if(!disc && edge.y<.14 && mod(p.x+.18,1.)<.36){col=mix(col,white,.85);}
	ALBEDO=col;
	ROUGHNESS=gloss;
}
