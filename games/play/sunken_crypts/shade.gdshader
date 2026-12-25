shader_type canvas_item;
uniform float injury;
uniform float poison;
void fragment(){
	vec2 p=UV*2.0-1.0;
	float d=dot(p,p);
	float fall=pow(d*.5,1.55);
	float top=1.0-smoothstep(.0,.18,UV.y);
	float bottom=smoothstep(.82,1.,UV.y);
	COLOR=vec4(mix(vec3(.014,.018,.045),vec3(.63,.014,.025),injury)+vec3(.17,.33,.0)*poison,
		clamp(fall*(.58+injury+poison)+top*.52+bottom*.41,0.,.94));
}
