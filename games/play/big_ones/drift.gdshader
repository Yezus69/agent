shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_never, shadows_disabled;
uniform float clock;
uniform float size;
uniform float speed;
uniform vec3 color : source_color;
varying float weight;

void vertex() {
	float id = float(INSTANCE_ID);
	vec3 p = MODEL_MATRIX[3].xyz;
	float t = clock * (0.7 + 0.22 * sin(id)) + id;
	p.x += sin(t*1.8 + id)*1.4;
	p.z += cos(t);
	p.y = mod(p.y + clock*speed*(1.0+sin(id)*.32),14.0)-1.0;
	weight = smoothstep(0.,1.,p.y)*(0.48+0.4*sin(t*3.));
	float k = size*(.7+.5*sin(id*3.));
	VERTEX.y *= 0.68+cos(t*3.0)*.26;
	VERTEX.xy = mat2(vec2(cos(t),sin(t)),vec2(-sin(t),cos(t))) * VERTEX.xy;
	MODELVIEW_MATRIX = VIEW_MATRIX*mat4(vec4(INV_VIEW_MATRIX[0].xyz*k,0.),vec4(INV_VIEW_MATRIX[1].xyz*k,0.),vec4(INV_VIEW_MATRIX[2].xyz*k,0.),vec4(p,1.0));
}

void fragment(){
	ALBEDO = color*1.8;
	ALPHA = weight*(1.0-smoothstep(.18,.49,length(UV-.5)));
}
