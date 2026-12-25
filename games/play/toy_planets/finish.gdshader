shader_type spatial;

uniform int mode;
uniform vec3 dye : source_color;
uniform vec3 edge : source_color;
uniform float size = 1.;
varying vec3 p;
varying vec3 n;

float noise(vec2 xy){
	vec3 q=fract(vec3(xy.xyx)*vec3(.1031,.103,.0973));
	q+=dot(q,q.yzx+33.33);
	return fract((q.x+q.y)*q.z);
}
float line(float d,float t){
	float a=max(.001,fwidth(d)*.66);
	return 1.-smoothstep(t-a,t+a,abs(d));
}
void vertex(){
	p=VERTEX;
	n=NORMAL;
}
void fragment(){
	vec2 v=p.xz;
	float rad=length(v);
	float theta=atan(v.x,v.y);
	float speck=noise(floor(v*139.));
	vec3 outc=dye;
	float metal=0.;
	float gloss=.72;
	vec3 gold=vec3(1.,.61,.16);
	if(mode==0){
		// Planks and a round, woven rug with an inlaid compass.
		vec2 xy=mat2(vec2(.707,.707),vec2(-.707,.707))*v;
		xy.y+=floor(xy.x)*3.17;
		vec2 cell=floor(xy*vec2(1.,.154));
		float light=noise(cell);
		float s=xy.x+.024*sin(xy.y*2.+light*6.)+.025*sin(xy.y*.83+2.);
		outc*=.58+.53*light+.048*sin(31.*s)+.033*sin(45.*s+.8*cos(28.*s));
		outc*=1.-.6*max(line(fract(xy.x+.5)-.5,.015),line(fract(xy.y*.154+.5)-.5,.0023));
		if(rad<11.0){
			outc=edge*(.85+.16*step(0.,sin(theta*16.)));
			if(rad>9.2 || rad<3.1)outc=vec3(.04,.034,.13);
			float bands=max(max(line(rad-9.25,.09),line(rad-10.75,.18)),max(line(rad-8.95,.026),line(rad-3.2,.09)));
			float inlay=abs(fract(theta*10.1859)-.5);
			if(abs(rad-10.)+inlay<.41) bands=1.;
			float star=3.1-abs(fract(theta*1.27324)-.5)*4.;
			if(rad<star)bands=1.;
			outc=mix(outc,gold,bands);
			outc*=.84+.16*speck;
		}
		gloss=.55;
	}else if(mode==1){
		// Printed fabric. Coordinates are attached to the rotating globe.
		vec3 w=p/size;
		vec2 uv=vec2(atan(w.x,w.z)*3.81972,asin(clamp(w.y,-1.,1.))*3.81972);
		vec2 c=floor(uv);
		vec2 q=fract(uv)-.5;
		float d=length(q);
		float knit=sin(uv.x*111.)*cos(uv.y*92.);
		outc=mix(dye,edge,.20+.15*sin(w.z*7.+sin(w.x*6.))+.07*noise(c));
		outc*=.88+.12*mod(c.x+c.y,2.);
		outc=mix(outc,edge,.26*line(d-.24,.04));
		outc*=.82+.08*speck+.08*knit+.10*sin(w.y*9.+w.x*4.);
		outc=mix(outc,vec3(1.,.87,.6),.55*max(line(q.x,.019)*line(q.y,.08),line(q.y,.019)*line(q.x,.08)));
		outc=mix(outc,dye*.5,.6*line(max(abs(q.x),abs(q.y))-.49,.01));
	}else{
		vec2 xy=v/size;
		vec2 c=floor(xy);
		vec2 q=fract(xy)-.5;
		float l=max(abs(q.x),abs(q.y));
		float z=mod(c.x+c.y,2.);
		outc=mix(dye,edge,.02+.14*noise(c));
		if(mode==2){
			outc=mix(dye,edge,.22+.64*z);
			outc*=1.-.44*line(l-.495,.009);
			outc=mix(outc,gold,.39*line(l-.434,.005));
		}else if(mode==3){
			outc=mix(dye,edge,.22*z+.1*noise(c));
			outc*=1.-.33*line(l-.5,.012);
			outc=mix(outc,dye*1.35,.7*line(l-.465,.013));
			gloss=.33;
		}else if(mode==4){
			outc=mix(dye,edge,.23+.18*sin(v.x*1.9+cos(v.y*1.41))+.12*cos(v.x+v.y));
			outc*=1.-.3*line(fract(xy.y)-.5,.005);
		}else{
			outc=mix(dye,edge,.18+.15*cos(v.x*1.8+sin(v.y))+.13*sin(v.y*2.1+v.x*.67));
			outc*=.91+.09*sin((v.x+v.y)*17.);
		}
		outc*=.88+.12*speck;
	}
	ALBEDO=outc;
	ROUGHNESS=gloss;
	METALLIC=metal;
}
