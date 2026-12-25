shader_type spatial;
varying vec2 at;
uniform vec3 shallow : source_color = vec3(.14,.85,.88);
uniform vec3 deep : source_color = vec3(.03,.35,.64);

void vertex(){
	at=(MODEL_MATRIX*vec4(VERTEX,1.)).xz;
}
void fragment(){
	vec2 p = at*vec2(1.13,1.74);
	float t=TIME*.74;
	float a=sin(p.x*1.54+sin(p.y+t)*1.6+t)+cos(p.y*2.7-p.x*.7+t*.88)+sin(p.y*4.2-p.x*.41+sin(p.x+t));
	float b=sin(p.y*.83+.81*sin(p.x*1.2+t)+t);
	vec3 col=mix(deep,shallow,.42+b*.08+a*.07+.09*sin(at.x*.56+at.y*.22));
	float fres=pow(1.-max(0.,dot(VIEW,NORMAL)),3.);
	col+=smoothstep(2.25,2.65,a)*vec3(.65,.78,.82)+.14*fres;
	col+=.065*smoothstep(.96,1.,b);
	float far_water=smoothstep(45.,170.,length(VERTEX));
	col=mix(col,mix(deep,shallow,.34),far_water);
	ALBEDO=col*.81;
	EMISSION=col*.27;
	ROUGHNESS=.29;
	SPECULAR=.28;
}
