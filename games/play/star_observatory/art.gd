extends Node3D

const Make = preload("res://kit/items_make.gd")
const NAVY = Color("192548")
const BLACK = Color("11152f")
const CREAM = Color("eff8ff")
const HEAT = Color("ff712c")
const CYAN = Color("41edff")
const UP = Vector3.UP
var w
var rng := RandomNumberGenerator.new()
var terrain
var lids := []
var hoops := []
var materials := {}
var env := Environment.new()
var orbs := []
var gates := []
var sun: DirectionalLight3D
var cosmos: ShaderMaterial
var dial: Node3D
var time := 0.0
var history := -1
var lit := -1
var shoal := []
var motes: MultiMeshInstance3D
var font: Font

func begin(owner_, s):
	w = owner_
	rng.seed = s
	set_process(not Lib.dark)
	if not Lib.dark:
		font = Lib.font("fonts/lilitaone-regular")
		if w.biome>=0: terrain = preload("terrain.gd").new(self)

func mat(c: Color, e := 0.0):
	var key = [c,e]
	if not materials.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.roughness = 0.69
		if e:
			m.emission_enabled = true
			m.emission = c
			m.emission_energy_multiplier = e
		materials[key] = m
	return materials[key]

func mesh(parent, shape: Mesh, p: Vector3, m) -> MeshInstance3D:
	var node := MeshInstance3D.new()
	node.mesh = shape
	node.material_override = m
	parent.add_child(node)
	node.position = p
	return node

func tube(parent, p: Vector3, rad: float, height: float, c: Color, e := 0.0, sides := 24):
	var s := CylinderMesh.new()
	s.radial_segments = sides
	s.rings = 0
	s.height = height
	s.top_radius = rad
	s.bottom_radius = rad
	return mesh(parent,s,p,mat(c,e))

func hoop(parent, p: Vector3, rad: float, thickness: float, c: Color, e := 0.0, vert := false):
	var s := TorusMesh.new()
	s.inner_radius = rad-thickness
	s.outer_radius = rad+thickness
	s.rings = 48
	s.ring_segments = 6
	var obj := mesh(parent,s,p,mat(c,e))
	if vert:
		obj.rotation.x = PI/2
	return obj

func model(parent,id: String, height: float, pos: Vector3, yaw := 0.0) -> Node3D:
	var m := Lib.make(id,height)
	parent.add_child(m)
	m.position = pos
	m.rotation.y = yaw
	if w.index<0 and pos.length_squared()>650:
		for part in m.find_children("*","MeshInstance3D",true,false):
			part.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	return m

func light():
	if Lib.dark: return
	var a := WorldEnvironment.new()
	w.game.add_child(a)
	a.environment = env
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	env.sky.radiance_size = Sky.RADIANCE_SIZE_64
	cosmos = ShaderMaterial.new()
	cosmos.shader = preload("stars.gdshader")
	env.sky.sky_material = cosmos
	env.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED
	env.glow_enabled = true
	env.glow_intensity = 0.62
	env.glow_bloom = 0.055
	env.glow_hdr_threshold = 1.15
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 0.93
	env.fog_enabled = true
	env.fog_sky_affect = 0.0
	env.fog_light_energy = 0.95
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("c0caee")
	env.ambient_light_energy = 0.66
	sun = DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-42,-35,0)
	sun.light_energy = 1.35
	sun.light_color = Color("ffedd8")
	sun.shadow_enabled = true
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	sun.directional_shadow_split_1 = .32
	sun.directional_shadow_max_distance = 52
	w.game.add_child(sun)
	sky_for(w)

func sky_for(place):
	if Lib.dark: return
	var b: int = place.biome
	var data: Array = [
		["245ed1","99f9ff","ff5728","ffce7e","a4f8ff"],
		["301652","ff8263","9118a3","ffc5a2","ffaeb5"],
		["100f47","bd6af4","2a95d1","65fff1","cd8ef2"],
		["4369bf","ffdca4","be5571","ffce76","ffe29c"],
		["213379","7fe1f8","c977ff","fcfcff","ace5ff"],
		["0c0a32","7764cb","ea4e28","ffbb59","907cca"],
		["100e38","6e6bd9","e94f40","ffca77","787ce4"]][b]
	var i := 0
	for key in ["zenith","rim","rock","ring"]:
		cosmos.set_shader_parameter(key,Color(data[i]))
		i += 1
	cosmos.set_shader_parameter("pole",Vector3(0.45 if b%2 else -0.52,0.22,-1.0))
	cosmos.set_shader_parameter("radius",0.315 if b == -1 else 0.26)
	env.fog_light_color = Color(data[4])
	env.fog_density = 0.0034 if b>=0 else 0.0032
	env.ambient_light_color = Color("c1d5ff") if b!=1 else Color("f596bd")
	env.ambient_light_energy = 0.55 if b not in [1,2] else 0.43
	sun.light_energy = 1.26 if b!=1 else 1.76
	sun.light_color = Color("ffefd9") if b!=1 else Color("ffb481")
	sun.rotation_degrees = Vector3(-46 if b<0 else -40,-36+b*21,0)

func isle(p: Vector3,r: float,h: float,_kind: int):
	if Lib.dark: return
	if w.index < 0:
		var deck = tube(self,p-UP*h/2,r,h,CREAM,0.0,96)
		var m := ShaderMaterial.new()
		m.shader = preload("deck.gdshader")
		deck.material_override = m
		return
	terrain.mesa(p,r,h)

func tag(n, p: Vector3, s: String, tint := CREAM, tall := 0.53) -> Label3D:
	var label := Label3D.new()
	label.font = font
	label.font_size = 54
	label.visibility_range_begin = 4.4
	label.visibility_range_end = 44.
	label.visibility_range_begin_margin = .2
	label.visibility_range_end_margin = 2.0
	label.outline_size = 14
	label.outline_modulate = BLACK
	label.modulate = tint
	label.text = s
	label.pixel_size = tall/54.0
	label.position = p
	label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	label.double_sided = true
	n.add_child(label)
	return label

func portal(m):
	if Lib.dark: return
	var col: Color = w.COLORS[m.biome]
	var g: Node3D = m.gate
	var p := UP*2.32
	hoop(g,p,2.59,0.335,NAVY,0.0,true)
	hoop(g,p,2.85,0.15,CREAM,0.0,true)
	hoop(g,p,2.36,0.14,col,1.35,true)
	hoop(g,p+Vector3.BACK*.29,2.59,.048,col,2.2,true)
	var mkr = Make.new()
	for i in 12:
		var a := TAU*i/12
		var b := Basis(Vector3.FORWARD,a)
		mkr.color = CREAM if i%3 else HEAT
		mkr.box("paint",Transform3D(b,p+b.y*2.78),Vector3(0.44,0.5,0.89),0.1)
		mkr.color = NAVY
		mkr.box("metal",Transform3D(b,p+b.y*2.76+Vector3.BACK*.445),Vector3(.21,.23,.08),.04)
		mkr.color = col
		mkr.box("glow",Transform3D(b,p+b.y*2.76+Vector3.BACK*.49),Vector3(.07,.14,.015))
	mkr.color = NAVY
	mkr.turned("metal",Vector3.ZERO,[[3.45,0],[3.39,.08],[3.08,.18]],48)
	mkr.color = col
	mkr.ring("glow",UP*.18,3.0,.04,48)
	for side in [-1,1]:
		mkr.color = CREAM
		mkr.box("paint",Vector3(side*2.21,.57,0),Vector3(1.1,1.2,1.56),.16)
		mkr.color = col
		mkr.box("glow",Vector3(side*2.21,.64,.785),Vector3(.62,.14,.035))
	g.add_child(mkr.node())
	var quad := QuadMesh.new()
	quad.size = Vector2.ONE*4.62
	var field := ShaderMaterial.new()
	field.shader = preload("gate.gdshader")
	field.set_shader_parameter("tint",col)
	mesh(g,quad,p+Vector3.FORWARD*.46,field)
	var orb = model(g,"ultimatespacekit/planet_"+str([1,11,7,2,9,10][m.biome]),[2.6,2.9,1.96,2.9,2.86,2.7][m.biome],UP*.94)
	var title := tag(g,UP*6.07,m.title,CREAM,.95)
	var sub := tag(g,UP*.65+Vector3.BACK*1.73,"",col,.77)
	gates.append([m,orb,field,title,sub,false])
	var halo := OmniLight3D.new()
	halo.position = Vector3(0,1.8,1.5)
	halo.light_color = col
	halo.light_energy = 1.8
	halo.omni_range = 4
	g.add_child(halo)

func battery(m):
	var hull = BoxMesh.new()
	hull.size = Vector3.ONE*.80
	var node := mesh(m.cell,hull,UP*.40,mat(NAVY))
	if Lib.dark: return
	node.visible = false
	var mk = Make.new()
	var hue: Color = w.COLORS[m.biome]
	mk.color = BLACK
	mk.box("metal",UP*.40,Vector3.ONE*.76,.08)
	for y in [.085,.715]:
		mk.color = CREAM
		mk.box("paint",UP*y,Vector3(.8,.17,.8),.04)
		mk.color = hue
		mk.box("glow",UP*(.4+(y-.4)*.62),Vector3(.775,.075,.775))
	mk.color = hue
	for i in 4:
		var side := Basis(UP,TAU*i/4)
		mk.box("glow",Transform3D(side,UP*.4+side.z*.379),Vector3(.24,.2,.016))
	m.cell.add_child(mk.node())

func socket(m):
	if Lib.dark: return
	var mk = Make.new()
	var hue: Color = w.COLORS[m.biome]
	mk.color = BLACK
	mk.turned("metal",Vector3.ZERO,[[1.58,0],[1.48,.27],[1.28,.33],[1.17,.53],[.89,.58]],18)
	mk.color = CREAM
	mk.ring("paint",UP*.22,1.41,.1)
	mk.color = hue
	mk.ring("glow",UP*.52,1.12,.075)
	mk.ring("glow",UP*.04,1.68,.04)
	for i in 4:
		var b := Basis(UP,i*TAU/4+PI/4)
		mk.box("paint",Transform3D(b,UP*.52+b.z*1.1),Vector3(.41,.54,.39))
	m.socket.add_child(mk.node())
	tag(m.socket,UP*2.05,"%02d"%(m.index+1),hue,.84)

func board(parent):
	var mk = Make.new()
	mk.color = NAVY
	mk.turned("metal",Vector3.ZERO,[[.56,0],[.41,.16],[.09,.21],[.09,1.63]])
	mk.box("paint",UP*1.36,Vector3(1.45,1.05,.18),.065)
	mk.color = CYAN
	mk.box("glow",UP*1.36,Vector3(1.22,.84,.20))
	parent.add_child(mk.node())
	tag(parent,UP*1.36+Vector3.BACK*.12,"?",CREAM,.86)

func base():
	if Lib.dark: return
	Lib.play(model(w.guide,"animatedalien/alien",1.83,Vector3.ZERO,PI-.6),"wave")
	tag(w.guide,UP*2.28,"Nix",CYAN,.42)
	board(w.signpost)
	var c: Node3D = w.special
	tube(c,UP*.4,.93,.8,BLACK)
	tube(c,UP*.84,1.07,.17,CREAM)
	hoop(c,UP*.84,1.06,.055,CYAN,1.2)
	dial = model(c,"ultimatespacekit/roof_radar",1.5,UP*.94)
	var mk = Make.new()
	for i in 48:
		var a := i*TAU/48
		var b := Basis(UP,a)
		var p := b.z*19.74
		mk.color = CREAM
		mk.box("paint",Transform3D(b,p+UP*.47),Vector3(.24,1.01,.38),.06)
		mk.color = HEAT
		mk.box("paint",Transform3D(b,p+UP*.85),Vector3(.27,.18,.4))
		if i%4==0:
			mk.color = NAVY
			mk.box("metal",Transform3D(b,p+UP*1.69),Vector3(.38,3.4,.48))
			mk.color = CYAN
			mk.box("glow",Transform3D(b,p+UP*3.43),Vector3(.31,.24,.43))
			mk.color = CREAM
			mk.box("paint",Transform3D(b,p+UP*2.15),Vector3(.42,1.7,.52))
	for y in [.46,.91]:
		mk.color = BLACK
		mk.ring("metal",UP*y,19.74,.057,96)
	mk.color = CYAN
	mk.ring("glow",UP*.975,19.74,.03,96)
	add_child(mk.node())
	for i in 12:
		var a := TAU*i/12 + .22
		var d := Vector3.FORWARD.rotated(UP,a)
		var p := d*rng.randf_range(32,48) - UP*rng.randf_range(4,10)
		var tower := rng.randf_range(7.8,13.5)
		tube(self,p-UP*22,5,44,NAVY,0,12)
		if i%3==0:
			model(self,"space_base_bits/basemodule_e",tower,p,a)
		else:
			model(self,"space_base_bits/basemodule_b",7.6,p,a)
			model(self,"ultimatespacekit/roof_antenna" if i%2 else "ultimatespacekit/roof_radar",tower,p+UP*7.25,a)
	tube(self,Vector3(2,-18.,27),5.1,36.,NAVY,0,16)
	tube(self,Vector3(2,-.26,27),5.25,.54,CREAM)
	model(self,"space_base_bits/lander_a",7.5,Vector3(2,0,27),PI)
	for i in 5:
		var a := i*TAU/5
		var p := Vector3.RIGHT.rotated(UP,a)*71
		tube(self,p-UP*30,7,71,NAVY,0,12)
		model(self,"satellite_dish/satellite_comms_4be56951",24,p+UP*4.95,a+PI/2)
	repaint()

func repaint():
	if Lib.dark: return
	history = w.game.stars
	lit = w.game.cells
	for g in gates:
		var m = g[0]
		var open: bool = history>=m.need
		g[2].set_shader_parameter("online",float(open))
		g[1].visible = open
		g[3].modulate = CREAM if open else Color("c8c0d5")
		g[4].text = "%02d"%(m.index+1) if open else "%d STARS"%m.need
		if m.fitted:
			g[4].text = "%d / 6"%m.count

func prize(n):
	if Lib.dark: return
	orbs.append(model(n,"platformer/star_yellow",1.9,UP*.72))
	hoop(n,UP*.05,1.5,.056,Color.YELLOW,1.35)
	hoop(n,UP*.16,1.28,.04,Color.GOLD,1.5)
	var l := OmniLight3D.new()
	l.light_color = Color("ffd500")
	l.omni_range = 5
	l.light_energy = 2.45
	l.position = UP*1.8
	n.add_child(l)
	beacon(n,Color("ffe052"))

func beacon(n,c: Color):
	var m = mat(c,1.25).duplicate()
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.albedo_color.a = .18
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	var t = tube(n,UP*9,.16,18.0,c)
	t.material_override = m
	t.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF

func cache(n,i):
	if Lib.dark: return
	var c: Color = [Color("ff9e27"),CYAN,Color("73ff60")][i]
	var lid := model(n,"ultimate_platformer/chest",1.06,Vector3.ZERO,PI)
	hoop(n,UP*.08,1.43,.074,c,.77)
	var text := tag(n,UP*1.95,w.SYMBOL[i],c,.62)
	var beam := Node3D.new()
	n.add_child(beam)
	beacon(beam,c)
	lids.append([lid,text,beam,false])

func note(n):
	if Lib.dark: return
	var m := model(n,"platformer/star_blue",.94,UP*.62)
	orbs.append(m)
	hoop(n,UP*1.1,.61,.031,CYAN,1.35,true)
	var dot = tube(n,UP*.012,.23,.015,NAVY)
	dot.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF

func coin(n):
	if Lib.dark: return
	hoop(n,UP*.81,.38,.074,Color("d4fff7"),.54,true)
	tube(n,UP*.01,.27,.018,Color("364153"))

func flag(n,i):
	if Lib.dark: return
	var q = hoop(n,UP*1.22,1.90,.087,Color("ff4c93"),1.3,true)
	var s := tag(n,UP*3.48,str(i),Color("ff81d9"),.6)
	for a in [-1,1]:
		tube(n,Vector3(a*1.52,.23,0),.2,.46,NAVY)
		tube(n,Vector3(a*1.52,.37,0),.21,.10,Color("ff68ad"),1.0)
	hoops.append([q,s])

func field():
	if Lib.dark: return
	Lib.play(model(w.guide,"animatedalien/alien",1.67,Vector3.ZERO,PI),"wave")
	tag(w.guide,UP*2.22,"Pip",Color("ff85c7"),.56)
	board(w.signpost)
	terrain.trim()
	var b: int = w.biome
	var scheme: Array = [
		["004aa7","00ced1","a0fcff",.73,1.0],["ab1530","ff5810","ffcd21",1.,.54],["211342","532787","f4a7ff",.98,.36],
		["cb5345","ff9d48","ffcca2",1.,.25],["182f9d","1376b7","64ddef",.77,.45],["301d5e","14143c","644aae",1.,.12]][b]
	var water := PlaneMesh.new()
	water.size = Vector2.ONE*480
	var mat_ := ShaderMaterial.new()
	mat_.shader = preload("sea.gdshader")
	mat_.set_shader_parameter("deep",Color(scheme[0]))
	mat_.set_shader_parameter("shallow",Color(scheme[1]))
	mat_.set_shader_parameter("light",Color(scheme[2]))
	mat_.set_shader_parameter("speed",scheme[4])
	mat_.set_shader_parameter("opacity",scheme[3])
	mat_.set_shader_parameter("heat",.85 if b==1 else 0.)
	var q := mesh(self,water,w.origin-UP*(.36 if b in [0,4] else 4.5),mat_)
	q.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if b==0:
		for i in 4:
			var animal := model(self,"animated_fish/whale" if i==0 else "animated_fish/manta_ray",3.1 if i==0 else .45,w.origin)
			Lib.play(animal,"swim")
			shoal.append(animal)
	if b!=5:
		var m := ShaderMaterial.new()
		m.shader = preload("dust.gdshader")
		m.set_shader_parameter("tone",[Color("61c5ed"),HEAT,Color("ff87d7"),Color("ffac51"),CREAM][b])
		m.set_shader_parameter("fall",[.63,1.91,-.29,-.9,-2.9][b])
		m.set_shader_parameter("extent",[.076,.102,.125,.079,.117][b])
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.mesh = QuadMesh.new()
		mm.instance_count = [134,480,400,380,920][b]
		for j in mm.instance_count:
			mm.set_instance_transform(j,Transform3D(Basis.IDENTITY,Vector3(rng.randf(),rng.randf(),rng.randf())*36.))
		motes = MultiMeshInstance3D.new()
		motes.multimesh = mm
		motes.material_override = m
		motes.custom_aabb = AABB(Vector3(-196,-196,-196),Vector3.ONE*392.)
		motes.position = w.origin
		motes.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(motes)

func refresh():
	for i in lids.size():
		var on: bool = w.sequence.find(i)<w.opened
		if lids[i][3] != on:
			lids[i][3] = on
			Lib.play(lids[i][0],"open" if on else "close")
			lids[i][1].text = "OK" if on else w.SYMBOL[i]
			lids[i][2].visible = not on
	for i in hoops.size():
		var bright: bool = w.course == i+1
		hoops[i][0].material_override = mat(CYAN,1.6) if bright else mat(Color("ff4c93"),1.3)
		hoops[i][1].modulate = CYAN if bright else Color("ff95e1")

func _process(dt):
	time += dt
	if w.biome>=0 and history != w.course*8+w.opened:
		history = w.course*8+w.opened
		refresh()
	if w == w.game.home and dial:
		dial.rotation.y = time*(.2+.34*w.game.cells)
		if history != w.game.stars or lit != w.game.cells:
			repaint()
		for g in gates:
			g[1].rotation.y += dt*.57
			var eye: Vector3 = w.game.cam.position
			var near_cam: bool = eye.distance_squared_to(g[0].gate.position+UP*2.5)<13.
			if near_cam != g[5]:
				g[5] = near_cam
				for part in g[0].gate.get_children():
					if part is MeshInstance3D or part is Label3D:
						part.visible = not near_cam
				g[1].visible = not near_cam and history>=g[0].need
			var caption: Label3D = g[3]
			var camera: Camera3D = w.game.cam
			caption.visible = not near_cam and not camera.is_position_behind(caption.global_position) and camera.unproject_position(caption.global_position).y>81
	for i in shoal.size():
		var a := .057*time+i*.112
		var ray = shoal[i]
		ray.position = w.origin + Vector3(sin(a)*89,19+i*2.6+sin(time*.36+i)*2.,-42+cos(a)*80)
		ray.rotation.y = a-PI*.5
		ray.rotation.z = sin(.63*time+i)*.14
	for n in orbs:
		n.rotation.y += 2.3*dt
