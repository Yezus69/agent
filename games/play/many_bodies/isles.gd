extends Node3D

const Make = preload("res://kit/items_make.gd")
const FLOOR = preload("res://play/many_bodies/floor.gdshader")
const SKY = preload("res://play/many_bodies/sky.gdshader")
const WATER = preload("res://play/many_bodies/water.gdshader")
const GOLD := Color("ffbf51")
const IVORY := Color("fff2c0")
const RED := Color("ef3950")
const MINT := Color("66ffdb")
const INK := Color("20203d")
# sky, horizon, sea, bank, rock, deck, lacquer, filigree, grain, tree, landmark, house
const PAL := [
	["239aea","9fe2ff","2296b1","a5d852","6c7650","75b649","16686a","ffefa1","grass/leafy_grass_diff","ultimatenature/commontree_2","medieval_hexagon/building_windmill_red","medieval_hexagon/building_home_b_blue"],
	["4771d4","ffdfce","4894c8","f8ffff","6884a5","92c4e5","2967af","ffffff","snow/snow_floor_diff_painted","ultimatenature/pinetree_snow_1","medieval_hexagon/building_castle_blue","medieval_hexagon/building_home_a_red"],
	["e38df3","ffe4c7","fb7e9f","fff7c8","cf7091","eb537c","a32e65","ffebb4","home/checkers_toon","ultimate_platformer/tree_fruit","holiday_bits/gingerbread_house_decorated","holiday_bits/gingerbread_house"],
	["0d0b36","9267ac","272252","604576","282643","544463","be2246","ffae49","wood/red_wood_planks_painted","ultimatenature/commontree_autumn_3","temple/japanese_temple_9e296178","torii_gate/japanese_torii_gate_2027a248"],
	["fa6a46","ffbc67","c34430","f6ad56","9a4934","ce773b","94412b","ffeba5","stone_tiles/sandstone_cracks_diff_painted","ultimatenature/cactusflowers_3","farmbuildings/towerwindmill","farmbuildings/barn"],
	["007be2","94e3ff","0aaeb1","ffe896","937564","c29565","038289","fffad6","planks/brown_planks_04_diff_painted","ultimate_stylized_nature/palmtree_1","lighthouse/low_poly_lighthouse_c8699147","pirate_kit/environment_house1"],
	["3349ba","ffc193","424893","76c45e","675471","bca997","4d3681","ffe176","stone_tiles/square_floor_diff_retro","cubeworldkit/tree","medieval_hexagon/building_castle_yellow","medieval_hexagon/building_home_a_green"],
	["211043","5ea7b0","193466","2e8e89","263555","3f7786","303063","a3ffcb","paving/mossy_brick_floor_diff_painted","mushroom/mushroom_988a513f","mushroom/mushroom_759d4ab0","mushroom/mushroom_99cd3901"]
]
var style: int
var pal: Array
var random := RandomNumberGenerator.new()
var motes: MultiMeshInstance3D
var sea: ShaderMaterial

func node(parent: Node3D,at := Vector3.ZERO) -> Node3D:
	var child := Node3D.new()
	parent.add_child(child)
	child.position = at
	return child

func model(parent: Node3D,id: String,at: Vector3,h: float,yaw := 0.0) -> Node3D:
	var n := Lib.make(id,h)
	parent.add_child(n)
	n.position = at
	n.rotation.y = yaw
	return n

func shade(shader: Shader,values: Dictionary) -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = shader
	for k in values: m.set_shader_parameter(k,values[k])
	return m

func scenery(g,number: int):
	style = g.theme
	pal = PAL[style]
	random.seed = number+13561
	var night := style in [3,7]
	var env := Environment.new()
	var sky := Sky.new()
	sky.radiance_size = Sky.RADIANCE_SIZE_64
	sky.sky_material = shade(SKY,{"zenith":Color(pal[0]),"horizon":Color(pal[1]),"clouds":Color("ba84be") if night else Color("fff7e4"),"night":float(night)})
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("bdbce9") if night else Color("d1dbff")
	env.ambient_light_energy = 0.46 if night else 0.52
	env.ambient_light_sky_contribution = 0
	env.fog_enabled = true
	env.fog_light_color = Color(pal[1]).darkened(0.4 if night else 0.08)
	env.fog_mode = Environment.FOG_MODE_DEPTH
	env.fog_depth_begin = 10
	env.fog_depth_end = 104
	env.fog_depth_curve = 1.12
	env.fog_density = 0.96
	env.fog_sky_affect = 0
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_white = 3.1
	env.tonemap_exposure = .96
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.17
	env.adjustment_contrast = 1.07
	env.glow_enabled = night
	env.glow_intensity = 0.65
	env.glow_bloom = 0.09
	g.cam.environment = env
	var edge := ColorRect.new()
	edge.size = Vector2(640,480)
	edge.mouse_filter = Control.MOUSE_FILTER_IGNORE
	edge.material = shade(preload("res://play/many_bodies/finish.gdshader"),{"retro":style==6,"corners":.36 if night else .19})
	edge.z_index = -1
	add_child(edge)
	var sun := DirectionalLight3D.new()
	add_child(sun)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 63
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	sun.shadow_bias = 0.035
	sun.rotation_degrees = Vector3(-39 if style in [4,6] else -51,random.randf_range(-74,-34),0)
	sun.light_energy = 1.04 if night else 1.46
	sun.light_color = Color("a5d2ff") if night else (Color("ffd398") if style in [4,6] else Color("fff1dc"))
	var rim := DirectionalLight3D.new()
	rim.light_color = Color("ff9a7e") if night else Color("ffefd8")
	rim.light_energy = 0.47 if night else 0.26
	rim.rotation_degrees = Vector3(-18,144,0)
	add_child(rim)
	var surf := MeshInstance3D.new()
	var pond: bool = g.task == "tide"
	surf.mesh = PlaneMesh.new()
	surf.mesh.size = Vector2(410,410)
	surf.position.y = -0.12 if pond else (-.58 if g.task=="raft" else -3.1)
	sea = shade(WATER,{"deep":Color(pal[2]),"foam":Color(pal[1]),"rim":17.0 if pond else -10.0})
	surf.material_override = sea
	add_child(surf)
	var center: Vector3 = g.discs.back().at*0.5
	_horizon(center)
	var course: bool = g.discs.size()>1
	var long_run: bool = g.task in ["bars","race","escape"]
	for i in g.discs.size():
		var d: Dictionary = g.discs[i]
		if d.moving: _raft(d.node)
		elif not pond: _deck(d.node,d.r,i,long_run)
		if not course:
			for j in 12:
				var angle := TAU*(j+0.5)/12
				var at := Vector3(sin(angle),0,cos(angle))
				_bank(at*random.randf_range(24.0,28.0),j)
				if not pond:
					_border(at*(d.r-0.22),angle,j)
				else:
					_post(at*17.0,j,true)
		elif i%2==0:
			for s in [-1.0,1.0]:
				_bank(d.at+Vector3(s*random.randf_range(17.0,22.0),-0.6,random.randf_range(-3,3)),i+int(s))
		if course and not d.moving:
			for s in [-1,1]:
				_post(d.at+Vector3((d.r-0.14)*s,0,0),i,false)
	if style in [0,1,3,5,7]: _weather(g.player)
	if g.player.kind=="Puppet" or g.player.kind=="Spider": _beam(g)
	if style in [0,2,3,4,5,6] and g.task!="climb":
		_garland(g,course)
	if night:
		var l := OmniLight3D.new()
		l.light_color = Color("ffbb76")
		l.light_energy = 1.65
		l.omni_range = 6.5
		g.player.add_child(l)
		l.position = Vector3(1.26,maxf(2.7,g.player.height+1.15),0.8)

func _horizon(center: Vector3):
	var faraway := Make.new()
	for i in 48:
		var a := TAU*i/48.0
		var p := center+Vector3(sin(a),0,cos(a))*random.randf_range(63.0,93.0)
		var h := random.randf_range(6,24)
		var r := random.randf_range(8,17)
		faraway.color = Color(pal[4]).lerp(Color(pal[2]),random.randf_range(0,0.5))
		if style==4 or style==6:
			faraway.turned("clay",p,[[r*1.2,-20],[r,0],[r*.72,h*.42],[r*.53,h*.5],[r*.46,h*.96],[r*.39,h],[0,h]],7,true)
		else:
			faraway.turned("clay",p,[[r*1.5,-20],[r,0],[r*.69,h*.55],[r*.31,h*.87],[r*.18,h*.98],[0,h]],8,true)
			if style in [0,1,5]:
				faraway.color = IVORY if style!=1 else Color.WHITE
				faraway.turned("clay",p,[[r*.52,h*.705],[r*.32,h*.879],[r*.185,h*.988],[0,h*1.01]],8,true)
	add_child(faraway.node())
	if style in [0,2,4,6]:
		for j in 9:
			var dir := Vector3.FORWARD.rotated(Vector3.UP,j*TAU/9)
			model(self,"hot_air_balloon/balloon_7dab0b93" if j%2 else "hot_air_balloon/hot_air_balloon_7dc8c30e",center+dir*random.randf_range(37,55)+Vector3.UP*random.randf_range(7,20),random.randf_range(4.2,9.0))

func _bank(p: Vector3,i: int):
	var island := node(self,p)
	var r := random.randf_range(5.5,7.3)
	var h := random.randf_range(-0.43,2.0)
	var m := Make.new()
	m.color = Color(pal[4])
	var sides := 6 if style==6 else 11
	m.turned("clay",Vector3.ZERO,[[r*.79,-22],[r*.85,h-3.6],[r,h-1.0],[r*.98,h-.36]],sides,true)
	for j in 9:
		var dir := Vector3.FORWARD.rotated(Vector3.UP,TAU*j/9)
		var size := random.randf_range(.72,1.78)
		var high := h-random.randf_range(.48,1.8)
		var foot := size*1.8
		m.color = Color(pal[4]).lightened(random.randf_range(-.08,.23))
		m.turned("clay",dir*r*.92,[[foot*.88,-18],[foot,high-2],[size,high-.43],[size*.73,high],[0,high]],6,true)
	m.color = Color(pal[3])
	m.turned("clay",Vector3.ZERO,[[r*1.01,h-0.81],[r*1.02,h-0.39],[r*.94,h],[0,h]],sides,true)
	island.add_child(m.node())
	var large := i%3==0
	var house := i%3==1
	var big: String = pal[10] if large else (pal[11] if house else pal[9])
	var size := random.randf_range(8.8,13.0) if large else random.randf_range(4.8,7.1)
	if style==2: size *= 0.64
	model(island,big,Vector3(0,h-0.05,0),size,atan2(p.x,p.z))
	for j in 5:
		var a := (j+random.randf_range(0,.37))*TAU/5
		var spot := Vector3(sin(a)*r*.76,h-.08,cos(a)*r*.76)
		var tall := random.randf_range(2.9,6.1) if style!=7 else random.randf_range(1.2,3.5)
		if j%2 or not (large or house): model(island,pal[9],spot,tall,a)
		else: model(island,"ultimatenature/rock_snow_2" if style==1 else "ultimatenature/rock_2",spot,tall*.21,a)

func _deck(parent: Node3D,r: float,i: int,track: bool):
	var m := Make.new()
	var rim := Color(pal[6])
	var line := Color(pal[7])
	var steps := 64 if r>7 else 40
	m.color = rim.darkened(0.36)
	m.turned("paint",Vector3.ZERO,[[r*.82,-1.41],[r*.96,-1.1],[r,-.96],[r,-.04]],steps)
	m.color = rim
	m.turned("paint",Vector3.ZERO,[[r+.025,-.8],[r+.025,-.27]],steps)
	m.color = Color(pal[4])
	m.turned("stone",Vector3.ZERO,[[r*.57,-24],[r*.67,-2.1],[r*.79,-1.9],[r*.81,-1.36]],12,true)
	m.color = GOLD
	for y in [-.99,-.26,-.07]:
		m.turned("gold",Vector3.ZERO,[[r,y-.055],[r+.06,y],[r,y+.048]],steps)
	if not track:
		for j in 16:
			var a := TAU*j/16
			var at := Vector3(sin(a)*r,-.52,cos(a)*r)
			m.color = line
			m.cut("glow",Transform3D(Basis(Vector3.UP,a),at),Make.shape("diamond",.197),.12)
	parent.add_child(m.node())
	var floor_mesh := MeshInstance3D.new()
	var cap := CylinderMesh.new()
	cap.top_radius = r
	cap.bottom_radius = r
	cap.radial_segments = steps
	cap.height = .08
	cap.cap_bottom = false
	floor_mesh.mesh = cap
	floor_mesh.position.y = -.04 + (0.01*(i%2) if track else 0.)
	var tex := Lib.surface(pal[8],null,4.0)
	floor_mesh.material_override = shade(FLOOR,{"radius":r,"style":float(style),"long_track":float(track),"grain":tex.albedo_texture,"ground":Color(pal[5]),"rim":rim,"line":line,"bright":IVORY,"scale":6.1 if style!=1 else 9.5})
	parent.add_child(floor_mesh)

func _border(p: Vector3,a: float,i: int):
	_post(p,i,false)
	for j in [1,-1]:
		var offset: float = a+j*0.1
		var q := Vector3(sin(offset),0,cos(offset))*13.54
		var f: String = ["ultimatenature/flowers","ultimatenature/rock_snow_1","ultimatecrops/mushroom_3","ultimatenature/grass_short","ultimatenature/cactusflower_1","ultimatenature/grass","cubeworldkit/flowers","mushroom/mushroom_99cd3901"][style]
		model(self,f,q,random.randf_range(.27,.53),a)

func _post(p: Vector3,i: int,buoy: bool,parent: Node3D=self):
	var m := Make.new()
	var c := Color(pal[6])
	m.color = RED if buoy else c
	m.turned("paint",p,[[.3,-.33],[.3,.12],[.19,.18],[.13,.64],[.18,.69],[.18,.81],[0,.81]],10)
	m.color = IVORY
	m.tube("gold",p+Vector3.UP*.28,p+Vector3.UP*.44,.2,10)
	m.color = Color(pal[7])
	m.ball("glow",p+Vector3.UP*.94,.2,1.09,10)
	if style in [3,7]:
		m.color = RED if style==3 else MINT
		m.turned("glow",p,[[.11,.8],[.28,.925],[.29,1.28],[.18,1.42]],10)
		m.color = INK
		m.turned("metal",p,[[.32,1.38],[.16,1.49],[0,1.57]],10)
		if i%2==0:
			var l := OmniLight3D.new()
			parent.add_child(l)
			l.position = p+Vector3.UP*1.28
			l.omni_range = 4.5
			l.light_energy = 1.76
			l.light_color = Color("ff7834") if style==3 else MINT
	parent.add_child(m.node())


func _raft(parent: Node3D):
	var m := Make.new()
	for i in range(-7,8):
		var x := i*.474
		var length := sqrt(3.57*3.57-x*x)
		m.color = Color("bd7239").lightened(.12*((i+7)%3))
		m.tube("wood",Vector3(x,-.24,-length),Vector3(x,-.24,length),.247,10)
		for s in [-1,1]:
			m.color = Color("643632")
			m.tube("wood",Vector3(x,-.24,s*length),Vector3(x,-.24,s*(length+.057)),.142,10)
	for s in [-1,1]:
		m.color = Color("653e38")
		m.tube("wood",Vector3(-3.34,-.57,s*1.45),Vector3(3.34,-.57,s*1.45),.29)
		for j in [-1,1]:
			var p := Vector3(2.87*s,-.45,j*1.43)
			m.tube("wood",p,p+Vector3.UP*1.1,.18)
			m.color = IVORY
			m.coil("cloth",p+Vector3.UP*.58,.185,.27,3,.049)
			m.color = Color("663331")
	parent.add_child(m.node())

func _garland(g,course: bool):
	var m := Make.new()
	var n := 16 if not course else 2
	for i in n:
		var a: Vector3
		var b: Vector3
		if course:
			var q: Vector3 = g.discs[(i+1)*g.discs.size()/3].at
			a = q+Vector3(-8.2,8.5,0)
			b = q+Vector3(8.2,8.5,0)
		else:
			a = Vector3.FORWARD.rotated(Vector3.UP,TAU*i/n)*18.3+Vector3.UP*5.95
			b = Vector3.FORWARD.rotated(Vector3.UP,TAU*(i+1)/n)*18.3+Vector3.UP*5.95
		for side in ([a,b] if course else [a]):
			m.color = Color("744041")
			m.tube("wood",side+Vector3.DOWN*16,side,.116,7)
			m.color = GOLD
			m.ball("gold",side,.182,1.4,8)
		var pieces := 12 if course else 7
		var from := a
		var basis_ := Basis(Vector3.UP,atan2(a.z-b.z,b.x-a.x))
		for j in pieces:
			var t := (j+1.)/pieces
			var to := a.lerp(b,t)+Vector3.DOWN*sin(t*PI)*(1.08 if course else .75)
			var mid := (to+from)*.5
			m.color = Color("493348")
			m.tube("paint",from,to,.024,5)
			m.color = [RED,IVORY,Color("10a99b"),GOLD][(i+j)%4]
			if style==3:
				m.color = Color("ff6e46") if j%2 else Color("ffdc81")
				m.turned("glow",mid,[[.12,-.49],[.215,-.4],[.22,-.11],[.13,0]],8)
			else:
				var shape := PackedVector2Array([Vector2(-.32,-.01),Vector2(.32,-.01),Vector2(0,-.66)])
				m.cut("cloth",Transform3D(basis_*Basis(Vector3.BACK,atan2(to.y-from.y,(to-from).length())),mid),shape,.035,.007)
			from = to
	add_child(m.node())

func _weather(body: Node3D):
	motes = MultiMeshInstance3D.new()
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	var gem := PrismMesh.new()
	gem.size = Vector3(.071,.105,.074)
	var tint: Color = [IVORY,Color.WHITE,GOLD,Color("ff9ba5"),GOLD,Color("fffcea"),IVORY,MINT][style]
	var s := Shader.new()
	s.code = """shader_type spatial;
	render_mode unshaded;
	uniform vec3 col : source_color;
	uniform float rate;
	void vertex(){
		float k=float(INSTANCE_ID);
		vec3 p=MODEL_MATRIX[3].xyz;
		vec3 relative=CAMERA_POSITION_WORLD-p;
		vec3 drift=vec3(TIME*0.61+cos(k+TIME),TIME*rate,sin(k+TIME*.6));
		vec3 offset=relative+mod(drift-relative+vec3(18.),vec3(36.))-vec3(18.);
		VERTEX+=offset*mat3(MODEL_MATRIX);
	}
	void fragment(){ALBEDO=col*1.32;}
	"""
	var mat := shade(s,{"col":tint,"rate":-2.4 if style==1 else (.52 if style==7 else -.84)})
	gem.material = mat
	mm.mesh = gem
	mm.instance_count = 220 if style==1 else 90
	for j in mm.instance_count:
		var q := Vector3(random.randf_range(-19,19),random.randf_range(-11,11),random.randf_range(-19,19))
		mm.set_instance_transform(j,Transform3D(Basis(Vector3.FORWARD,float(j)),q))
	motes.multimesh = mm
	motes.extra_cull_margin = 120.0
	motes.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(motes)
	motes.position = body.position


func _beam(g):
	var m := Make.new()
	for i in g.discs.size():
		var a: Vector3 = g.discs[i].at+Vector3.UP*8.4
		var b: Vector3 = a
		if i<g.discs.size()-1: b = g.discs[i+1].at+Vector3.UP*8.4
		else: b.z -= 5.
		if g.discs.size()==1:
			a.z = 15.0
			b.z = -15.0
		m.color = INK
		m.tube("metal",a,b,.15,8)
		if i%2==0:
			for side in [-1,1]:
				var q: Vector3 = a+Vector3.RIGHT*side*7.45
				m.color = Color("854344")
				m.tube("wood",q+Vector3.DOWN*29,q,.18)
				m.color = GOLD
				m.tube("paint",q,a,.12)
				m.tube("gold",q+Vector3.DOWN*2.,q-Vector3.RIGHT*side*2.,.095)
			m.color = INK
			m.box("metal",a,Vector3(.65,.67,.95))
		if g.discs.size()==1:
			m.tube("wood",b-Vector3.UP*20,b,.23)
	add_child(m.node())

