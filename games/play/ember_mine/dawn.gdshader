shader_type spatial;
render_mode unshaded;
uniform float shift;
uniform vec3 noon:source_color;
varying vec2 p;
float hash(float n) { return fract(sin(n*121.41+shift)*437.12); }
float noise(float x) {return mix(hash(floor(x)),hash(floor(x)+1.),fract(x));}
void vertex(){p=(MODEL_MATRIX*vec4(VERTEX,1.)).xy;}
void fragment(){
	float h = p.y;
	vec3 color = mix(vec3(1.0,.52,.24),noon,smoothstep(.3,12.,h));
	float sun = length(vec2(mod(p.x+14.,27.)-9.,h-7.1));
	color += vec3(.65,.34,.12)*exp(-.54*sun) + vec3(1.1,.75,.43)*smoothstep(.92,.83,sun);
	for(int i=0;i<3;i++){
		float j=float(i);
		float x = p.x*.075 + j*5.4;
		float k = 2.1 + 3.5*noise(x) + 1.21*noise(x*3.)+0.45*noise(x*7.) - j*1.5;
		vec3 mist = mix(vec3(.22,.18,.36),vec3(.018,.062,.102),j*.5);
		float treeX=p.x*(1.5-.24*j)+j*4.5;
		float tree=hash(floor(treeX)+j*4.51);
		float s=abs(fract(treeX)-.5);
		float f=(h-k+.1)/(1.2+tree*1.04);
		if(j>.5 && f>0. && f<1. && s<(.29-.21*f)+.09*fract(1.-f*4.)) color=mist*1.02;
		if(h<k) color = mist * vec3(1.+(k-h)*.1,1.0+(k-h)*.18,1.+(k-h)*.18);
	}
	ALBEDO=color;
}
