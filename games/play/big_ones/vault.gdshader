shader_type sky;
uniform vec3 zenith : source_color;
uniform vec3 horizon : source_color;
uniform vec3 glow : source_color;
uniform vec3 tint : source_color;
uniform bool night;
uniform vec3 disk;
float hash(vec2 p){
	vec3 p3=fract(vec3(p.xyx)*0.1031);
	p3+=dot(p3,p3.yzx+33.33);
	return fract((p3.x+p3.y)*p3.z);
}
float noise(vec2 p){
	vec2 i=floor(p),f=fract(p);
	f=f*f*(3.0-2.0*f);
	return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
void sky(){
	vec3 d = EYEDIR;
	float h = max(d.y,0.);
	vec3 col=mix(horizon,zenith,pow(clamp(h*1.6,0.,1.),.67));
	float s = distance(d,disk);
	col+=glow*(.09/(.03+s*s));
	col+=glow*(1.0-smoothstep(.117,.12,s))*2.35;
	col+=glow*(1.-smoothstep(.001,.002,abs(s-.156)))*.72;
	if(night){
		vec2 grid=d.xz*140./(h+.27);
		col+=vec3(1.,.86,.54)*step(.992,hash(floor(grid)))*(1.-smoothstep(.01,.35,length(fract(grid)-.5)));
	}
	vec2 q=d.xz/(abs(d.y)+.09)*2.4;
	float n=noise(q)*.56+noise(q*2.3)*.27+noise(q*5.)*.12+noise(q*10.3)*.05;
	float clouds=smoothstep(.50,.65,n);
	if(d.y<-.01)clouds=.80+.20*clouds;
	col=mix(col,mix(tint,horizon,smoothstep(.57,.8,n)),clouds*(night?.35:.7));
	COLOR=col;
}
