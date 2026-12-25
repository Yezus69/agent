shader_type canvas_item;
uniform sampler2D image : hint_screen_texture, repeat_disable, filter_nearest;
uniform bool retro;
uniform float corners;
void fragment(){
	vec2 uv = SCREEN_UV;
	if(retro){ uv = (floor(uv*vec2(320.,240.))+.5)/vec2(320.,240.); }
	vec3 c=texture(image,uv).rgb;
	if(retro){
		float n=mod(floor(uv.x*320.)+floor(uv.y*240.),2.)*.42+.26;
		c=floor(c*31.+n)/31.;
	}
	float vig=dot(uv-.5,uv-.5);
	c*=1.-corners*smoothstep(.12,.56,vig);
	COLOR=vec4(c,1.);
}
