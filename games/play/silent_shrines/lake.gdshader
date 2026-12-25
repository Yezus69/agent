shader_type spatial;
render_mode diffuse_lambert, cull_disabled;
uniform sampler2D grain : repeat_enable,filter_linear_mipmap;
uniform sampler2D depth_texture:hint_depth_texture,filter_nearest,repeat_disable;
varying vec3 w;
void vertex(){
	w=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;
}
void fragment(){
	vec2 uv=w.xz;
	float t=TIME*.24;
	float a=texture(grain,uv*vec2(.084,.24)+t*.16).g;
	float b=texture(grain,uv*vec2(.052,.17)+vec2(t*-.14,.18*t)).g;
	float z=textureLod(depth_texture,SCREEN_UV,0.).r;
	vec4 px=INV_PROJECTION_MATRIX*vec4(SCREEN_UV*2.-1.,z,1.);
	float h=max(0.,VERTEX.z-px.z/px.w);
	float tilt=1.-max(0.,dot(VIEW,NORMAL));
	vec3 lake=mix(vec3(.067,.59,.49),vec3(.008,.225,.3),smoothstep(.15,1.65,h));
	lake=mix(lake,vec3(.16,.43,.54),pow(tilt,2.2));
	float u=(a+b)*.5;
	lake+=.09*(a-b)+.045*sin(w.z*3.8+t*2.+u*14.);
	float froth=1.-smoothstep(.04,.28,h-.51*(u-.56));
	float sun=smoothstep(.71,.724,u);
	lake=mix(lake,vec3(.76,1.,.95),max(froth,.88*sun));
	ALBEDO=lake; ALPHA=0.94;
	ROUGHNESS=.58;
	SPECULAR=.18;
	EMISSION=.19*lake;
}
