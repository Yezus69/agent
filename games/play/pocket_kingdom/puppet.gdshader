shader_type spatial;
render_mode unshaded, cull_disabled;
uniform sampler2D fabric : source_color,filter_linear_mipmap, hint_default_white;
uniform vec4 paint : source_color;
uniform bool dyed;
varying vec3 shade;
void vertex(){
	vec3 n = normalize(MODEL_NORMAL_MATRIX * NORMAL);
	float t = clamp(0.61 + 0.49*dot(n,vec3(0.42,0.78,0.46)),0.14,1.0);
	shade = mix(vec3(0.26,0.23,0.47), vec3(1.21,1.08,0.93),t);
	if(dyed){ shade *= COLOR.rgb; }
}
void fragment(){
	vec4 c=texture(fabric,UV)*paint;
	ALBEDO=c.rgb*shade;
}
