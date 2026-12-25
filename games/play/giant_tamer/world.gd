extends RefCounted

const Make = preload("res://kit/items_make.gd")
const U := Vector3.UP
const O := Vector3.ZERO
const Scarlet := Color("b93332")
const Wine := Color("642436")
const Gold := Color("ffb541")
const Cream := Color("ffedc4")
const Night := Color("1b233c")
const Teal := Color("176d70")
const High := ["4f879a","399ba9","8f6478","adbddc","5a384e","8878aa","569589","497796","994463"]
const Low := ["303166","1a4464","643747","3c648b","2a1838","482e62","21445a","23305b","331737"]
const Grass := ["5f9772","5e974a","da8745","fffffa","342344","b0516c","73ac40","39836b","923256"]
const Water := ["63aea7","08b9b2","59afa4","3abcd0","ff5314","cf7ca1","32978c","2e82b6","ea3c22"]
const SkyCode := "
shader_type sky;
uniform vec3 high : source_color;
uniform vec3 low : source_color;
uniform vec3 orb;
float cloud(vec2 p){
	p.y*=5.;
	return max(0.,sin(p.x*6.+sin(p.y*6.4))*0.32+sin(p.x*25.+p.y*5.)*.07+cos(p.y*8.)*.42+cos(9.*p.x-p.y*11.)*.21);
}
void sky(){
	vec3 dir=EYEDIR;
	float y=max(0.,dir.y);
	vec3 c = mix(low,high,smoothstep(-.04,.48,y));
	float dis = length(dir-orb);
	c += vec3(.58,.22,.07)*exp(-dis*4.8);
	c = mix(c,vec3(1.,.84,.4)*1.3,1.-smoothstep(.12,.123,dis));
	vec2 p=dir.xz/max(.05,y+.1);
	float cl = cloud(p*.17);
	c=mix(c,low*1.24,smoothstep(.42,.49,cl)*smoothstep(.04,.19,y)*.58);
	COLOR = c;
}"
const WaveCode := "
shader_type spatial;
render_mode unshaded, cull_disabled;
uniform vec3 tint:source_color;
uniform vec3 edge:source_color;
uniform float tide;
varying vec3 p;
void vertex(){p=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;}
void fragment(){
	vec2 uv=p.xz*.46;
	float a = .7*sin(uv.x+uv.y+sin(uv.x+2.*uv.y)+tide)+.38*cos(uv.y*1.7+2.*uv.x+sin(uv.y*2.+tide)*1.8);
	float w = a+.37*sin(uv.y*2.8+uv.x*1.2+tide+sin(uv.x*2.28));
	float t = .16*smoothstep(.07,.15,w)+.7*smoothstep(.86,.94,w);
	ALBEDO=mix(tint,edge,t);
}"
var air
var a
var r
var field
var k := 0
var lake
var flecks
var rotors := []


func _init(art):
	a = art
	air = a.hills
	field = a.field
	k = a.k
	r = a.r
	var sky := ShaderMaterial.new()
	sky.shader = Shader.new()
	sky.shader.code = SkyCode
	sky.set_shader_parameter("high",Color(a.Zenith[k]))
	sky.set_shader_parameter("low",Color(a.Fog[k]))
	sky.set_shader_parameter("orb",Vector3(-.28,.151,-1).normalized())
	a.world.environment.sky.sky_material = sky
	lake = ShaderMaterial.new()
	lake.shader = Shader.new()
	lake.shader.code = WaveCode
	lake.set_shader_parameter("tint",Color(Water[k]))
	lake.set_shader_parameter("edge",Color("ffdf52") if k in [4,8] else Color("ffe6cc"))
	var plane := PlaneMesh.new()
	plane.size = Vector2(290,290)
	a.mesh(air,plane,-U*(5.45 if k in [1,3,4,7] else 9.8),lake)
	var landscape := Make.new()
	for i in 57:
		var rot := i*2.399
		var loc: Vector3 = Vector3.FORWARD.rotated(U,rot)*r.randf_range(42,89)+Vector3.BACK*14
		if absf(loc.x)<16 and loc.z>21 and loc.z<54: continue
		var width: float = r.randf_range(4,11)
		var elevation: float = r.randf_range(7,40)
		island(landscape,loc,width,elevation)
		if i%5==1: pagoda(landscape,loc+U*elevation,r.randf_range(.8,1.8),3)
	for i in 18:
		var loc: Vector3 = Vector3.FORWARD.rotated(U,i*TAU/18)*r.randf_range(23.0,29.0)
		if absf(loc.x)<16 and loc.z>10: continue
		var h: float = r.randf_range(-.7,7)
		if k in [1,7]: h = r.randf_range(-2,2)
		island(landscape,loc,4.5,h)
		topping(landscape,loc+U*h,i)
	for s in [-1,1]:
		for i in 3:
			var loc := Vector3(s*(19+i%2*4),0,19+i*12)
			island(landscape,loc,4,1+i*1.5)
			topping(landscape,loc+U*(1+i*1.5),1+3*i)
	a.put(air,landscape.node())
	if k in [1,7]:
		for s in [-1,1]: a.model(air,"ships/sail_ship",16,Vector3(s*29,-6.5,-10),1.1)
	deck()
	decorate()
	dust()

func island(m,p: Vector3,w: float,h: float):
	m.base = Transform3D(Basis(U,r.randf()*6),p)
	m.color = Color(Low[k])
	m.turned("paint",O,[[w*1.7,-19],[w*1.16,-3],[w,h*.55],[w*.91,h-.2],[0,h-.2]],8,true)
	m.color = Color(High[k])
	m.turned("paint",O,[[w*1.14,h-4.1],[w*1.06,h-2.85],[w*.95,h-.23],[0,h-.2]],8,true)
	for j in 6:
		var dir := Vector3.BACK.rotated(U,j*1.047)
		var height: float = h-r.randf_range(1.2,6.5)
		m.color = Color(High[k]).lerp(Color(Low[k]),r.randf_range(.12,.78))
		m.turned("paint",dir*w,[[w*.51,-16],[w*.31,height-1],[w*.23,height],[0,height]],5,true)
	m.color = Color(Grass[k])
	m.turned("paint",O,[[w*.95,h-.43],[w*.98,h-.11],[w*.88,h],[0,h]],8,true)

func topping(m,p: Vector3,i: int):
	if k==6 and i%3!=0:
		for j in 6:
			var q := p+Vector3(sin(j*38),-.31,cos(j*11))*1.86
			var cane = a.model(air,"ultimatecrops/bamboo_4",r.randf_range(6.2,10.8),q,r.randf()*6)
			cane.rotation.z = r.randf_range(-.23,.23)
	elif i%3==0:
		pagoda(m,p,r.randf_range(.69,1.18),2+i%2)
	elif k in [3,4,8,2]:
		if k==3:
			for j in 3:
				a.model(air,"pine_tree/low_poly_pine_107e3eab",r.randf_range(4,9),p+Vector3(j*1.8-1.8,-.2,0))
		else:
			m.base = Transform3D(Basis.IDENTITY,p)
			for j in 5:
				m.color = Color(High[k]).darkened(j*.097)
				var t: float = r.randf_range(2.0,5.0)
				m.turned("stone",Vector3(j*1.05-2,0,sin(j)*.8),[[1,-1],[.92,t*.5],[.6,t],[0,t]],6,true)
	else:
		var n = a.model(air,"cherry_blossom_tree/cherry_blossoms_7d8cb01c",r.randf_range(5,9),p-U*.21,i)
		for s in n.find_children("*","MeshInstance3D",true,false):
			for j in s.mesh.get_surface_count():
				var mat = s.get_active_material(j)
				if mat is StandardMaterial3D:
					var tint = mat.duplicate()
					tint.albedo_color = Color("ff8eaa") if k!=6 else Color("85c956")
					s.set_surface_override_material(j,tint)

func pagoda(m,p: Vector3,size: float,storeys: int):
	for j in storeys:
		var w := size*(1-.1*j)
		m.base = Transform3D(Basis(U,.17).scaled(Vector3.ONE*w),p)
		m.color = Scarlet
		m.box("wood",U*1.5,Vector3(4.5,3,4.5))
		for side in 4:
			var rot := Basis(U,side*PI/2)
			m.color = Wine
			m.box("wood",Transform3D(rot,rot*Vector3(0,1.67,2.26)),Vector3(3.95,1.96,.14))
			m.color = Cream if k in [4,8] else Gold
			for col in 4:
				m.box("glow",Transform3D(rot,rot*Vector3(col*.91-1.36,1.73,2.35)),Vector3(.57,1.24,.07))
		m.color = Night
		m.turned("paint",O,[[0,2.7],[4.36,2.7],[5.2,3.22],[4.44,3.2],[2.33,4.25],[0,4.25]],8,true)
		m.color = Gold
		m.turned("paint",O,[[4.68,2.95],[5.08,3.08],[5.14,3.2]],8)
		p += U*4.17*w
	m.color = Night
	m.turned("paint",O,[[2.8,4],[.34,5.97],[0,7.6]],8,true)
	m.color = Gold
	m.ball("gold",U*6.45,.36)

func deck():
	var m := Make.new()
	var rad: float = a.rad
	var base := rad-2.36 if k in [0,3] else rad
	m.color = Night
	m.turned("stone",O,[[base-.6,-15],[base-.5,-1.4],[base,-.88],[base,-.43]],32,true)
	m.color = Wine
	m.turned("wood",O,[[base,-1.3],[base+.09,-1.12],[base+.09,-.31],[base,-.19]],32)
	m.color = Gold
	m.turned("paint",O,[[base+.12,-.32],[base+.12,-.18],[base,-.12]],32)
	if k==1:
		for s in [-1,1]:
			m.color = Wine
			var far := Vector3(0,0,-rad-2)
			for j in 8:
				var p := Vector3(s*(rad-.46),-.5,j-4)
				m.box("wood",p,Vector3(1.3,1.25,1.05))
			m.box("wood",far-U*1.28,Vector3(7,3.2,6))
			m.tube("wood",far,far+U*15,.31)
			m.color = Night
			m.tube("wood",far+U*12,far+Vector3(s*7,12,0),.17)
			m.tube("cloth",far+U*14,Vector3(s*rad,0,2),.06)
			for i in 9:
				var p := far+Vector3(s*3.1,12-i,.75*sin(i*PI/9))
				m.color = Cream if i not in [1,7] else Scarlet
				m.box("cloth",p,Vector3(6.23,1.07,.28))
	elif k==2:
		for s in [-1,1]:
			var p := Vector3(s*12,-5,-14)
			m.color = Wine
			for z in [-1,1]:
				m.tube("wood",p+Vector3(z*2,0,0),p+U*14,.33)
			m.tube("wood",p+Vector3(-5,12,0),p+Vector3(5,13,0),.31)
			m.color = Night
			m.tube("paint",p+Vector3(-4,12,0),p+Vector3(-4,6,0),.047)
			m.color = Color("514765")
			m.box("stone",p+Vector3(-4,5.1,0),Vector3(2.6,2.1,2.6))
	elif k==3:
		for i in 35:
			var loc: Vector3 = Vector3.FORWARD.rotated(U,i*2.4)*(rad+r.randf_range(4,14))
			if absf(loc.x)<11 and loc.z>8: continue
			m.color = Color("afdde9")
			m.turned("paint",loc,[[2.3,-6],[1.98,-5.0],[1.74,-4.84],[0,-4.84]],6,true)
	elif k==7:
		for s in [-1,1]:
			var axle := Vector3(13*s,2,-12)
			m.color = Wine
			m.box("wood",axle-U*4,Vector3(2,9,2))
			var rotor := Make.new()
			for i in 12:
				rotor.base = Transform3D(Basis(Vector3.BACK,i*TAU/12),O)
				rotor.color = Night
				rotor.box("wood",U*2.9,Vector3(.24,5.8,.33))
				rotor.color = Scarlet
				rotor.box("wood",U*5.5,Vector3(2.8,.64,1.8))
			rotors.append(a.put(air,rotor.node(),axle+Vector3.BACK*1.4))
	a.put(field,m.node())

func decorate():
	var m := Make.new()
	var rad: float = a.rad
	for j in 16:
		if j in [0,1,15] or k==1 and j in [7,8,9]: continue
		var yaw := j*TAU/16
		var at := Vector3.BACK.rotated(U,yaw)*(rad+.86)
		m.base = Transform3D(Basis(U,yaw),at)
		m.color = Night
		m.turned("wood",O,[[.52,-10],[.4,-1.4],[.44,-1.33],[.44,-.23],[.36,0],[0,0]],8,true)
		lamp(m,1.18 if j%2 else 2.5)
		if j%2==0:
			m.color = Wine
			m.tube("wood",U*1.7,U*4.45,.08)
			m.tube("wood",Vector3(-.78,4.35,0),Vector3(.78,4.35,0),.07)
			m.color = Scarlet if j%4 else Teal
			m.box("cloth",Vector3(0,3.34,0),Vector3(1.25,2.0,.047))
			m.color = Cream
			m.cut("paint",Vector3(0,3.45,0),Make.star(.47,.66,9),.074)
			m.color = Wine
			m.cut("paint",Vector3(0,3.45,0),Make.circle(.21,10),.08)
			m.color = Gold
			for i in 2: m.box("paint",Vector3(0,2.49+i*.11,0),Vector3(1.25,.053,.075))
	if k in [4,8]:
		for side in [-1,1]:
			for i in 7:
				var point := Vector3((15+i*3)*side,-5,-14-i*1.8)
				var tip := 5.0+4*sin(i+side)
				m.color = Night
				m.base = Transform3D(Basis(U,i*2.61),point)
				m.turned("stone",O,[[3,-1],[2.1,tip],[1.78,tip+.25],[0,tip+.25]],6,true)
				m.color = Color("ff7c20")
				m.turned("glow",O,[[2.37,tip-.75],[2.25,tip-.28]],6,true)
	for s in [-1,1]:
		var loc: Vector3 = a.g.shrine+Vector3(s*3.04,0,-1.4)
		m.base = Transform3D(Basis.IDENTITY,loc)
		lamp(m,2.85)
		m.base = Transform3D(Basis.IDENTITY,a.g.start+Vector3(3.74*s,0,.34))
		lamp(m,2.4)
	a.put(field,m.node())

func lamp(m,h: float):
	m.color = Scarlet
	m.turned("wood",O,[[.22,0],[.17,.63],[.149,h-.34]],8,true)
	m.color = Night
	m.turned("paint",O,[[.34,0],[.28,.38],[.21,.5],[.19,h-.41],[.37,h-.39],[.37,h-.29]],8,true)
	m.color = Gold
	m.turned("gold",O,[[.27,.39],[.26,.48],[.176,.54]],8,true)
	m.color = Color("ff8a28")
	m.turned("glow",U*h,[[.21,-.34],[.34,-.24],[.39,0],[.34,.26],[.22,.39]],10)
	m.color = Night
	m.turned("wood",U*h,[[0,.33],[.48,.34],[.47,.42],[.14,.55],[0,.71]],8,true)

func tick():
	lake.set_shader_parameter("tide",a.g.age*.86)
	flecks.set_shader_parameter("seconds",a.g.age)
	for m in rotors: m.rotation.z = a.g.age*.31

func dust():
	flecks = ShaderMaterial.new()
	flecks.shader = Shader.new()
	flecks.shader.code = "
shader_type spatial;
render_mode unshaded,cull_disabled;
uniform float seconds;
uniform float drift;
uniform vec3 color : source_color;
void vertex(){
	vec3 p = MODEL_MATRIX[3].xyz;
	float f = seconds+p.x*.4;
	vec3 offset=vec3(1.4*sin(f*.64+p.y),mod(p.y+drift*seconds*(1.+.33*sin(p.z)),14.)-p.y-2.,cos(f*.86));
	VERTEX.y *= sin(f*3.);
	VERTEX.z += VERTEX.y*cos(f*2.);
	VERTEX += offset;
}
void fragment(){ ALBEDO=color; }
"
	flecks.set_shader_parameter("drift",1.2 if k in [4,8] else -.92)
	flecks.set_shader_parameter("color",Color("ffb848") if k in [4,8] else Color("ffb0bc") if k in [0,5] else Color("fff3cc"))
	var dustmesh := MultiMesh.new()
	dustmesh.transform_format = MultiMesh.TRANSFORM_3D
	var quad := QuadMesh.new()
	quad.size = Vector2(.068,.125)
	dustmesh.mesh = quad
	dustmesh.instance_count = 290 if k in [0,3,4,5,8] else 106
	for i in dustmesh.instance_count:
		var point := Vector3(r.randf_range(-18,18),r.randf_range(0,14),r.randf_range(-16,43))
		dustmesh.set_instance_transform(i,Transform3D(Basis.IDENTITY,point))
	var cloud := MultiMeshInstance3D.new()
	cloud.multimesh = dustmesh
	cloud.material_override = flecks
	cloud.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	field.add_child(cloud)
