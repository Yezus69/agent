shader_type spatial;
uniform vec3 velvet : source_color = vec3(0.63,0.056,0.16);
uniform vec3 thread : source_color = vec3(1,0.725,0.32);
uniform float width = 1.62;
varying vec2 coord;
void vertex(){coord=VERTEX.xz;}
float line(float v, float r){
	float a = max(fwidth(v)*0.64,0.002);
	return 1.-smoothstep(r-a,r+a,abs(v));
}
void fragment(){
	float x=abs(coord.x);
	float y=coord.y;
	float hem=width-x;
	float dim=0.87+0.045*sin(128.*y)+0.045*cos(210.*x);
	vec3 col=velvet*dim;
	float border=line(hem-0.205,0.115);
	col=mix(col,col*0.41,border);
	float edge=max(max(line(hem-0.07,0.027),line(hem-0.335,0.017)),line(hem-0.4,0.009));
	float p=abs(fract(y*2.45)-0.5);
	float braid=line(abs(hem-0.2)+p*0.24-0.098,0.012)*border;
	float t=abs(fract(y/2.65)-0.5)*2.65;
	float star=line(pow(x,0.64)+pow(t,0.64)-0.754,0.017)*0.27;
	float motif=line(x+t-1.18,0.018)*0.15;
	col+=velvet*(motif+star)*3.;
	ALBEDO=mix(col,thread,max(edge,braid*0.78));
	ROUGHNESS=0.82;
}
