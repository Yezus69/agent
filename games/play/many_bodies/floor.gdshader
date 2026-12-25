shader_type spatial;
uniform sampler2D grain : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 ground : source_color;
uniform vec3 rim : source_color;
uniform vec3 line : source_color;
uniform vec3 bright : source_color;
uniform float radius;
uniform float style;
uniform float scale;
uniform float long_track;
varying vec2 p;
varying vec2 world;
void vertex(){
	p = VERTEX.xz;
	world = (MODEL_MATRIX*vec4(VERTEX,1.)).xz;
}
float band(float x, float y, float w){
	return 1.-smoothstep(w, w+.018,abs(x-y));
}
void fragment(){
	float d=length(p);
	float angle=atan(p.y,p.x+0.00001);
	float edge=radius-d;
	vec2 uv = world/scale;
	vec3 raw=texture(grain,uv).rgb;
	float v = dot(raw,vec3(.25,.55,.2));
	float grains = (v - dot(textureLod(grain,uv,5.).rgb, vec3(.25,.55,.2)));
	vec3 mat = ground*clamp(.79+.18*v+grains*2.45,.24,1.39)+raw*.072;
	float n=texture(grain,world/18.).r;
	mat*=.87+.25*n;
	mat*=.89+.16*smoothstep(0.,.48,1.-d/radius);
	float slices = radius>7.?48.:20.;
	float seg=angle*slices*.159155;
	float rays=abs(fract(seg*.25)-.5);
	float k=d/radius;
	float spoke=fract(seg*.5);
	if(style==2.){
		float b=mod(floor(world.x*.76)+floor(world.y*.76),2.);
		mat=mix(ground,bright,.26*b)*(1.+.13*v);
	}
	if(style==6.){
		vec2 a=floor(world*2.)/2.;
		mat*=.75+.35*texture(grain,a*.18).r;
	}
	if(long_track<.5) {
		float star=1.-smoothstep(.03,.04,k-(.17+pow(2.*rays,4.)*.15));
		float pattern=star*.55+band(k,.338,.002)*.5+band(d,radius*.38,.037)*.73;
		pattern+=float(spoke<.15)*band(k,.41,.011)*.54;
		pattern+=band(k,.83+.016*cos(seg*3.14159),.001)*.53;
		pattern+=band(k,.77,.015)*.24;
		mat=mix(mat,line,clamp(pattern,0.,.76));
		mat=mix(mat,bright,.037*float(rays<.25));
	}else{
		mat=mix(mat,line,.4*band(d,1.9,.065));
	}
	float seam=1.-smoothstep(.08,.13,abs(fract(seg)-.5));
	float b=radius>7.?1.:.63;
	float e=edge/b;
	mat=mix(mat,rim*(.89+.28*v),1.-smoothstep(.66,.71,e));
	mat=mix(mat,line,clamp(band(e,.92,.025)+band(e,.69,.05)+band(e,.11,.068)+seam*band(e,.42,.105),0.,1.));
	mat=mix(mat,bright,band(e,.39,.095)*(1.-smoothstep(.017,.04,abs(fract(seg)-.5))));
	ALBEDO=mat;
	ROUGHNESS=.76;
	EMISSION=mat*.045;
}
