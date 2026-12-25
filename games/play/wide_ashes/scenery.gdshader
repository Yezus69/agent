shader_type spatial;
render_mode cull_disabled,specular_disabled;
uniform sampler2D coat : source_color,filter_linear_mipmap,repeat_enable;
uniform vec4 tint : source_color=vec4(1.);
uniform float cut;
uniform float painted;
void fragment(){
	vec4 col=texture(coat,UV)*tint;
	float grain=fract(52.982*fract(dot(FRAGCOORD.xy,vec2(.06711,.00584))));
	if(col.a<cut || -VERTEX.z<.83+grain*2.25) discard;
	ALBEDO=col.rgb*mix(vec3(1.),COLOR.rgb,painted);
	ROUGHNESS=.98;
	if(!FRONT_FACING) NORMAL=-NORMAL;
}
