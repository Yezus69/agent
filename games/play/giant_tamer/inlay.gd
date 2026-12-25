extends RefCounted

const CODE := "
shader_type spatial;
uniform sampler2D grain: source_color, repeat_enable, filter_linear_mipmap_anisotropic;
uniform vec3 tint: source_color;
uniform vec3 ink: source_color;
uniform float radius;
uniform int style;
varying vec3 p;
void vertex(){ p=VERTEX; }
float cut(float dist,float width){ float aa=max(.003,fwidth(dist)*.62); return 1.-smoothstep(width-aa,width+aa,abs(dist)); }
float hash(vec2 v){return fract(sin(dot(v,vec2(71.29,113.51)))*5723.13);}
float wood(vec2 uv){
	uv.y += .012*sin(uv.x*2.);
	vec2 q=vec2(uv.x*.34+floor(uv.y)*.34,uv.y*2.);
	float seam=min(abs(fract(q.x)-.5)*4.,abs(fract(q.y)-.5));
	float grains=.03*sin(q.y*61.+sin(q.x*3.)*3.+sin(q.x*18.));
	return .89+hash(floor(q+.5))*.25-.38*cut(seam,.012)+grains;
}
float rosette(float d,float a,float n){
	float r=1.-.59*pow(abs(sin(a*n)),.55);
	return 1.-smoothstep(r-.02,r+.02,d);
}
void fragment(){
	vec2 uv=p.xz;
	float a=atan(uv.x,uv.y+.00001);
	float d=length(uv);
	vec3 tex=texture(grain,uv*.48).rgb;
	float l=dot(tex,vec3(.24,.65,.11));
	float light=clamp(.8+.57*l,.71,1.26);
	float mark=0.;
	float trim=0.;
	if(style==1 || style==7){
		light*=wood(uv);
	} else if(style==3){
		vec2 q=uv*1.6+vec2(.19*sin(uv.y*2.),.24*sin(uv.x*3.));
		light+=cut(sin(q.y*.75+q.x+sin(q.x*.5)),.017)*.42;
		light+=.125*cos(dot(uv,vec2(1.5,.77)));
	} else if(style==6 || style==5){
		vec2 q=vec2(uv.x+floor(uv.y/1.6)*.33,uv.y)/vec2(3.2,1.6);
		light*=.96-.29*cut(min(abs(fract(q.x)-.5),abs(fract(q.y)-.5)),.01);
	} else {
		vec2 q=uv/1.73;
		q.x+=.5*floor(q.y+.5);
		float seam=min(abs(fract(q.x)-.5),abs(fract(q.y)-.5));
		light*=1.-.17*cut(seam,.011)+.14*(hash(floor(q+.5))-.5);
	}
	if(style!=9){
		float n=style==5 ? 3. : (style==3 ? 6. : 8.);
		mark+=.8*rosette(d*.57,a,n)+.55*cut(d-.42,.08);
		vec2 q=vec2((d-radius+1.69)*.91,sin(a*12.)*.71);
		float r=length(q);
		mark+=cut(r-.56,.026)+cut(r-.41,.019)+cut(r-.29,.014);
		float b=abs(fract(a*3.81972)-.5);
		trim+=cut(d-radius+1.12,.06);
		trim+=cut(d-3.08,.022);
		trim+=.5*cut(d-3.93,.055)*step(.16,b);
		float fan=4.44+abs(cos(a*6.))*.75;
		mark+=.85*cut(d-fan,.045)+.75*cut(d-fan-.17,.02);
	} else {
		mark = .66*rosette(d*.8,a,4.)+cut(d-radius+.55,.039);
	}
	vec3 surface=mix(tint,ink,min(1.,mark)*.57);
	surface=mix(surface,vec3(1.,.74,.44),min(1.,trim)*.55);
	surface*=light*(1.06-.35*pow(min(d/radius,1.),3.5));
	ALBEDO=mix(ink*.63,surface,step(.0,p.y));
	ROUGHNESS=style==3 ? .57:.9;
}"
var shade := Shader.new()

func _init():
	shade.code = CODE

func make(base: Material,rad: float,tint: Color,ink: Color,style: int) -> ShaderMaterial:
	var mat := ShaderMaterial.new()
	mat.shader = shade
	mat.set_shader_parameter("grain",base.albedo_texture)
	mat.set_shader_parameter("radius",rad)
	mat.set_shader_parameter("tint",tint)
	mat.set_shader_parameter("ink",ink)
	mat.set_shader_parameter("style",style)
	return mat

