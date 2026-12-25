shader_type spatial;
render_mode cull_disabled;
uniform sampler2D tiles : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 enamel : source_color;
uniform vec3 wash : source_color;
uniform vec3 accent : source_color;
uniform int world;
uniform float spokes = 8.0;
uniform vec2 size;
uniform float repeat = 4.8;
uniform bool coarse = false;
varying vec2 p;

void vertex(){
	p = VERTEX.xz;
}

float ink(float x, float s, float blur){
	return 1.0-smoothstep(s,s+blur,abs(x));
}

void fragment(){
	vec2 uv = p / size;
	float r = length(uv);
	float a = atan(uv.y,uv.x+0.00001);
	if(world==3)r=mix(r,max(abs(uv.x),abs(uv.y)),smoothstep(.42,.85,r));
	float w = clamp(fwidth(r),0.001,0.009);
	vec2 tex = p/repeat;
	if(coarse)tex=floor(tex*42.0)/42.0;
	vec3 mat = texture(tiles,tex).rgb;
	float grain = dot(mat,vec3(.3,.57,.13));
	float shift=0.5+0.5*cos(a*spokes);
	float sector = abs(fract(a*spokes/TAU+0.5)-0.5);
	float tooth=abs(fract(a*spokes*6.0/TAU+0.5)-0.5);
	float patina=texture(tiles,tex*.37+0.324).g;
	vec3 stone = (mat*1.1+0.107)*wash*(0.77+0.43*patina);
	if(world==3){
		vec2 boards = p*vec2(1.92,0.36);
		boards.y+=fract(floor(boards.x)*.72);
		float seam = max(ink(fract(boards.x)-.5,.004,.021),ink(fract(boards.y)-.5,.003,.006));
		stone = vec3(.62,.295,.143)*(.57+1.9*grain)*(.9+.16*sin(floor(boards.x+.5)*74.0));
		stone *= 1.-seam*.68;
	}
	if(world==5)stone*=mix(.82,1.12,mod(floor(p.x*.86)+floor(p.y*.86),2.));
	if(world==1)stone=mix(stone,vec3(.46,.7,.91),.25);
	if(world==4)stone*=vec3(.84,.72,.75)*(.7+.29*patina);
	if(world==0)stone*=.88;
	vec3 shade = enamel*(grain*0.81+0.59);
	vec3 gold = vec3(.97,.56,.145)*(grain*.75+.8);
	float petal=abs(r-.226)+sector*.62;
	float spike=abs(r-.25)+sector*1.25;
	vec3 col = stone*mix(.93,1.06,step(.5,shift));
	col=mix(col,shade,.71*ink(petal,.156,w));
	col=mix(col,shade,ink(spike,.224,w));
	col=mix(col,accent*(grain+.4),.58*ink(spike,.17,w));
	col=mix(col,shade,ink(r,.117,w)+ink(r-.918,.082,w));
	col=mix(col,shade,.8*ink(r-.727,.019,w));
	float metal = ink(r-.118,.006,w)+ink(r-.148,.003,w)+ink(r-.453,.004,w)+ink(r-.475,.002,w);
	metal+=ink(spike-.221,.005,w)+ink(petal-.157,.004,w);
	metal+=ink(r-.707,.003,w)+ink(r-.745,.003,w)+ink(r-.844,.006,w)+ink(r-.873,.0025,w)+ink(r-.968,.006,w);
	metal+=ink(r-.903,.028,w)*ink(tooth,.065,.055);
	metal+=ink(r-.915,.04,w)*ink(sector,.021,.009);
	metal+=ink(r-.726,.01,w)*ink(tooth,.121,.1);
	float jewel=abs(r-.605)+sector*.95;
	metal+=ink(jewel-.074,.004,w)+ink(r-.524,.003,w)*ink(sector,.013,.008);
	col=mix(col,shade,ink(jewel,.064,w));
	col=mix(col,gold,ink(jewel,.036,w));
	metal=clamp(metal,0.,1.);
	if(world==3)metal*=.69;
	if(world==1)gold=vec3(.86,.93,1.0);
	if(world==2)gold=vec3(.37,.85,.97);
	col=mix(col,gold,metal*.89);
	col*=1.0-.25*smoothstep(.78,1.,r);
	ALBEDO=col;
	ROUGHNESS=.84-metal*.27;
	METALLIC=metal*.28;
	EMISSION=metal*vec3(.1,.038,.005);
}
