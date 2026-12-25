shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;
uniform sampler2D snow : source_color,repeat_enable,filter_linear_mipmap_anisotropic;
uniform sampler2D rock : source_color,repeat_enable,filter_linear_mipmap_anisotropic;
varying vec3 at;
varying vec3 norm;
void vertex(){
	at=(MODEL_MATRIX*vec4(VERTEX,1.0)).xyz;
	norm = MODEL_NORMAL_MATRIX*NORMAL;
}
void fragment(){
	vec3 a = pow(abs(norm),vec3(4.0));
	a/=max(a.x+a.y+a.z,0.001);
	vec2 uv = vec2(at.x+at.z*0.63,at.y*1.2+at.z*0.21-at.x*0.14);
	vec2 cap = at.xz*0.18 + at.xy*0.04;
	vec3 ice = texture(snow, cap).rgb;
	vec3 grain = texture(rock,at.zy*0.18).rgb*a.x+texture(rock,at.xy*0.18).rgb*a.z+texture(rock,at.xz*0.18).rgb*a.y;
	float grit = texture(rock,uv*0.063+cap*0.33).r;
	vec3 dust = ice * (0.82+0.56*texture(snow,cap*3.3).r);
	float distance_frost = 0.29*smoothstep(38.0,95.0,length(VERTEX));
	float frost = smoothstep(0.55,0.78,norm.y+grit*0.30+(grain.g-0.19)*0.65+distance_frost);
	vec3 stone = vec3(0.021,0.042,0.074)+pow(grain,vec3(1.42))*vec3(1.6,1.8,2.4)+grit*vec3(0.12,0.08,0.05);
	ALBEDO = mix(stone, dust * vec3(0.87,0.952,1.0),frost)*COLOR.rgb;
	ROUGHNESS = mix(0.81,0.56,frost);
	SPECULAR = 0.31;
}
