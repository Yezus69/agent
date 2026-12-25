shader_type spatial;
render_mode diffuse_lambert, specular_disabled;
uniform sampler2D ground : repeat_enable, filter_linear_mipmap;
uniform sampler2D soil : source_color, repeat_enable, filter_linear_mipmap;
uniform vec3 light_field : source_color;
uniform vec3 deep_field : source_color;
uniform vec3 trail : source_color;
varying vec3 w;
void vertex(){
	w=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;
}
float fleck(vec2 p) {
	return texture(ground,p).g;
}
void fragment(){
	vec2 q=w.xz;
	float tufts=fleck(q*0.09);
	float clouds=fleck(q*0.005+TIME*vec2(0.003,0.001));
	float flecks=fleck(q*0.023+q.yx*0.008);
	float stripe=sin(q.x*0.15+q.y*0.25+flecks*9.);
	vec3 grass=mix(deep_field,light_field,smoothstep(.315,.735,clouds*.76+flecks*.33+stripe*.06));
	float dirt=1.-smoothstep(0.58,1.94,COLOR.r*9.+(tufts-0.4)*3.+(flecks-0.4)*2.);
	dirt=max(dirt,1.-smoothstep(-0.1,0.97,w.y));
	vec3 col=mix(grass,trail,dirt);
	vec3 stone=mix(vec3(.106,.171,.2),vec3(.29,.37,.38),smoothstep(.05,.68,tufts));
	col=mix(col,stone,1.-smoothstep(.62,.84,COLOR.g));
	float rock=texture(soil,q*.53).g;
	col*=.46+.38*tufts+.44*flecks+.41*rock;
	col=mix(col,col*.70,smoothstep(.57,.62,fleck(q*.31))*.5);
	col+=.046*smoothstep(.51,.59,fleck(q*.2+flecks*.12));
	col*=.61+.4*smoothstep(.35,.57,clouds);
	ALBEDO=col;
	ROUGHNESS=1.;
}
