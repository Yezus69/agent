shader_type sky;
uniform float stars = 0.;
uniform vec3 high : source_color = vec3(.04,.38,.72);
uniform vec3 mid : source_color = vec3(.12,.63,.99);
uniform vec3 haze : source_color = vec3(.89,.81,.68);
uniform vec3 below : source_color = vec3(.12,.38,.80);
float hash(vec2 p) {return fract(sin(dot(p,vec2(41.3,289.1)))*431.381);}
float noise(vec2 p) {
	vec2 a=floor(p),b=fract(p);
	b=b*b*(3.-2.*b);
	return mix(mix(hash(a),hash(a+vec2(1,0)),b.x),mix(hash(a+vec2(0,1)),hash(a+1.),b.x),b.y);
}
void sky(){
	vec3 v=EYEDIR;
	float h=v.y;
	vec3 c=mix(haze,mid,smoothstep(-.08,.22,h));
	c=mix(c,high,smoothstep(.1,.85,h));
	c=mix(c,below,smoothstep(.05,.78,-h));
	vec2 p=v.xz*3./(abs(h)+.075);
	float n=noise(p)*.53+noise(p*2.6)*.27+noise(p*5.)*.14+noise(p*11.)*.06;
	float blend=smoothstep(-.045,.1,abs(h));
	c=mix(c,mix(mid,haze,.64+.3*n),blend*smoothstep(.39,.64,n)*(h<0.?.87:.57));
	float sun = dot(v,normalize(vec3(-.52,.37,-.73)));
	c+=vec3(1.,.65,.3)*(.28*pow(max(sun,0.),12.)+.86*smoothstep(.994,.995,sun));
	vec2 cell = v.xy*116.+v.z*43.;
	c+=stars*step(.976,hash(floor(cell)))*smoothstep(.18,.0,length(fract(cell)-.5))*(.42+h);
	COLOR=c;
}
