shader_type spatial;
render_mode diffuse_burley, specular_schlick_ggx;
uniform sampler2D atlas : source_color, filter_linear;
instance uniform float kind;
instance uniform vec4 pigment : source_color;
instance uniform float chip;
varying vec3 place;
varying vec3 local;
float hash(vec2 p) {
	vec3 p3 = fract(vec3(p.xyx) * 0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.x + p3.y) * p3.z);
}
void vertex(){
	place = (MODEL_MATRIX * vec4(VERTEX,1.)).xyz;
	local = VERTEX;
}
void fragment(){
	vec3 src = texture(atlas, UV).rgb;
	vec2 p = place.xy;
	float fleck = hash(floor(p*22.0));
	float streak = hash(floor(vec2(3.0,10.0)*(p + 0.05*vec2(4.,1.) * sin(p.yx*5.5) + vec2(0,0.18*p.x))));
	float pattern = .91 + .17*streak + 0.10*fleck;
	float grain = floor((sin(p.x*1.45+p.y*5.5)+sin(1.3*p.x+p.y*11.)+sin(p.x*.42+p.y*2.0))*2.)*.025;
	float d = max(abs(local.x),abs(local.y));
	float edge = 1.-0.42*smoothstep(.875,1.01,d);
	vec3 rock = pigment.rgb * (pattern+grain) * edge;
	vec3 c = rock * (src.g + 0.32);
	vec3 glow = vec3(0.);
	if (kind==1. || kind==8. || kind==9.) {
		c = rock * (src.g * 1.5 + .42);
		vec2 stone=p*vec2(4.,7.);
		float shape=length(fract(stone)-.5);
		if(hash(floor(stone))>.89 && shape<.27) c*=.73+step(.5,fract(stone).y)*.59;
		if (src.g>src.r*1.15 && kind==8.) {c=src*1.2;}
	} else if(kind==3. || kind==4. || kind==5.) {
		if (src.r > 1.21*src.b) {
			c = kind==4.?vec3(.12,1.,.82):vec3(1.,.51,.045);
			if(kind==5.) c=vec3(1.,.065,.004)+vec3(.8,.42,.0)*smoothstep(.04,.6,src.g);
			vec2 g=p*3.6;
			vec2 k=floor(g);
			float facet=hash(k+step(fract(g).x,fract(g).y));
			float cut=step(.64,facet)*.39+facet*.54;
			if(kind!=5.) {
				c=mix(c*vec3(.70,.44,.32),c+vec3(.27,.3,.125),cut);
			}
			glow = c * (.46 + .23*sin(p.x*2.6+2.2*TIME+p.y) + float(kind==5.)*.78);
			glow += vec3(1.,.91,.6) * pow(max(.0,sin(TIME*2.5+p.x*3.14-p.y*2.7)),24.)*.38;
		}
	} else if(kind==7. || kind==6.) {
		c = rock * (src.r+0.47);
	}
	if (chip > 0.) {
		vec2 uv = fract(p/2.3+vec2(.5,0.))-.5;
		float a = atan(uv.y,uv.x);
		float cracks = abs(sin(a*3. + 3.*length(uv)+.35*floor(16.*length(uv))));
		if (cracks < .14 && length(uv) < chip*.68) c*=.12;
	}
	ALBEDO = c;
	ROUGHNESS=.84;
	EMISSION = glow + c*.055;
}
