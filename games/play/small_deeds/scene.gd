extends Node3D
const Make = preload("res://kit/items_make.gd")
const Marks = preload("res://kit/marks.gd")
const Book = preload("book.gd")
const Props = preload("props.gd")
const Festival = preload("festival.gd")
const DECK = preload("deck.gdshader")
const TIDE = preload("tide.gdshader")
const STYLES = [
	["Bonbon","29acd4","ffefbf","f3b16f","f74465","0a86a0","forest_nature/tree_1_c_color1","medieval_hexagon/building_home_b_red"],
	["Petal Reach","658ddd","ffe4ca","c49374","e73f6d","513567","cherry_blossom_tree/cherry_blossoms_7d8cb01c","house/handpainted_house_2_8a5a4ae7"],
	["Gull Cove","3897d9","ffebcf","d4c5ad","dd4522","205577","stylized_nature_megakit/commontree_1","house/cottage_af460ab4"],
	["Sunbrick","f77655","ffe3a5","e5a359","f65536","86384a","halloween_bits/tree_pine_orange_large","medieval_hexagon/building_home_b_yellow"],
	["Glow Quay","1c1552","93559e","a57a8e","ff5a3d","342664","forest_nature/tree_3_c_color1","house/fantasy_house_cd86d0aa"],
	["Frostfall","426dae","e3fffa","c5dce9","dd3346","4364a4","stylized_nature_megakit/pine_1","medieval_hexagon/building_home_b_blue"],
	["Lime Key","05bedd","fff8bc","eeb979","ff6827","04737a","ultimate_stylized_nature/palmtree_2","hut/large_beach_hut_1_fde51449"]
]
const CREAM = Color("fff1bd")
const GOLD = Color("ffb62c")
const INK = Color("303044")
var g
var env := Environment.new()
var sun := DirectionalLight3D.new()
var sky := ProceduralSkyMaterial.new()
var water := ShaderMaterial.new()
var tool
var launched := []
var snow := MultiMeshInstance3D.new()
var lights := []
var glove
var hand_pos := Vector3.ZERO
var cover := []
var view_port := -1
var shadow
var particles := ShaderMaterial.new()
var docks := {}
var avatar
var cargo
var clock := 0.0
var made := {}
var rng := RandomNumberGenerator.new()
var focus_light := OmniLight3D.new()

func setup(game):
	g = game
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	env.sky.sky_material = sky
	sky.sky_curve = 0.19
	sky.sun_angle_max = 2.8
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_sky_contribution = 0
	env.fog_enabled = true
	env.fog_density = 0.013
	env.fog_sky_affect = 0.05
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_white = 3.1
	env.tonemap_exposure = 1.02
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.15
	g.cam.environment = env
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 36
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	sun.rotation = Vector3(-0.85,-0.9,0)
	add_child(sun)
	focus_light.light_color = Color("ffcb81")
	focus_light.omni_range = 7
	add_child(focus_light)
	water.shader = TIDE
	var sea := MeshInstance3D.new()
	sea.mesh = PlaneMesh.new()
	sea.mesh.size = Vector2(390,1000)
	sea.mesh.subdivide_width = 110
	sea.mesh.subdivide_depth = 240
	sea.position = Vector3(0,-1.45,-330)
	sea.material_override = water
	add_child(sea)
	for j in 2:
		var bulb := OmniLight3D.new()
		bulb.light_color = Color("ff9e55")
		bulb.light_energy = 3.7
		bulb.omni_range = 6.6
		lights.append(bulb)
		add_child(bulb)
	snow.multimesh = MultiMesh.new()
	snow.multimesh.transform_format = MultiMesh.TRANSFORM_3D
	snow.multimesh.instance_count = 470
	var flake := SphereMesh.new()
	flake.radius = 0.032
	flake.height = 0.037
	flake.radial_segments = 5
	flake.rings = 2
	particles.shader = preload("dust.gdshader")
	flake.material = particles
	snow.multimesh.mesh = flake
	rng.seed = 717
	for j in snow.multimesh.instance_count:
		snow.multimesh.set_instance_transform(j,Transform3D(Basis(Vector3.RIGHT,j*1.1),Vector3(rng.randf_range(-12,12),0,rng.randf_range(-12,12))))
	snow.extra_cull_margin = 8.0
	add_child(snow)
	glove = Make.once("postal-glove",Festival.glove)
	glove.visible = false
	add_child(glove)
	shadow = MeshInstance3D.new()
	var mat := ShaderMaterial.new()
	mat.shader = Shader.new()
	mat.shader.code = "shader_type spatial; render_mode unshaded,shadows_disabled,depth_draw_never; void fragment(){ ALBEDO=vec3(.047,.017,.034); ALPHA=.4*(1.-smoothstep(.07,.5,length(UV-.5))); }"
	shadow.mesh = PlaneMesh.new()
	shadow.mesh.size = Vector2(1.5,1.26)
	shadow.material_override = mat
	shadow.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(shadow)

func light():
	var id: int = g.port.style
	var palette = STYLES[id]
	var night := id == 4
	var dusk := id in [1,3]
	var fog := Color(palette[2])
	sky.sky_top_color = Color(palette[1])
	sky.sky_horizon_color = Color(["a7f1ff","ffab8e","b6e4ff","ffcb72","744687","bfdeff","7cecff"][id])
	sky.ground_horizon_color = sky.sky_horizon_color
	env.fog_light_color = fog
	env.fog_light_energy = 0.65 if night else 0.81
	env.fog_density = 0.009 if id in [4,5] else 0.005
	env.ambient_light_color = Color("8499de" if night else "d7e5ff")
	env.ambient_light_energy = 0.65 if night else 0.46
	sun.light_energy = 0.79 if night else 1.53
	sun.light_color = Color("87b3ff" if night else ("ffce95" if dusk else "fff4db"))
	sun.rotation.x = -0.57 if dusk else -0.94
	sun.rotation.y = [-0.72,0.85,1.74,-1.08,-0.54,0.65,1.1][id]
	env.adjustment_contrast = 1.045 if id in [1,2,5] else 1.1
	env.adjustment_saturation = [1.18,1.04,0.93,1.12,1.21,0.94,1.17][id]
	snow.visible = id in [1,3,4,5]
	particles.set_shader_parameter("hue",Color("fff8c9" if id in [3,4] else ("ff9ab5" if id==1 else "ffffff")))
	particles.set_shader_parameter("drift",1.18 if night or id==3 else -1.64)
	for lamp in lights:
		lamp.visible = night
		lamp.position = g.port.p+Vector3(-4 if lamp==lights[0] else 4,2.5,-0.3)
	water.set_shader_parameter("deep",Color("103679" if night else "126794"))
	water.set_shader_parameter("crest",Color("308bce" if night else "3fe6dd"))
	focus_light.light_energy = 5.1 if night else 0.38
	focus_light.position = g.port.site + Vector3.UP*3.2+g.port.normal*1.4

func change():
	light()
	if is_instance_valid(avatar):
		avatar.queue_free()
	avatar = model_at(g.hero,g.body[1],Vector3.ZERO,g.body[2])
	var satchel = Make.once("satchel",Festival.satchel)
	satchel.position = Vector3(0,g.body[2]*0.46,g.body[2]*[0.23,0.23,0.27,0.26,0.16,0.16,0.15,0.22,0.15][g.port.keeper])
	avatar.add_child(satchel)
	cargo = null
	tool = null
	window(g.i)

func window(index: int):
	view_port = index
	for k in docks.keys():
		if abs(k-index)>2 and k!=g.port.n:
			docks[k].queue_free()
			docks.erase(k)
	for k in range(maxi(0,index-1),mini(index+3,g.docks.size())):
		if not docks.has(k):
			build_port(g.docks[k])
	cover = cover.filter(func(record): return is_instance_valid(record[0]) and not record[0].is_queued_for_deletion())

func model_at(where, id: String, p: Vector3, height: float, turn:=0.0):
	var m := Lib.make(id,height)
	m.position = p
	m.rotation.y = turn
	where.add_child(m)
	return m

func group(where, p: Vector3, angle:=0.0) -> Node3D:
	var n := Node3D.new()
	n.position = p
	n.rotation.y = angle
	where.add_child(n)
	return n

func floor_at(root, p: Vector3, size: Vector3, col: Color, stone:=false):
	var b := MeshInstance3D.new()
	b.mesh = BoxMesh.new()
	b.mesh.size = size
	b.position = p
	var m := ShaderMaterial.new()
	m.shader = DECK
	m.set_shader_parameter("wood",col)
	m.set_shader_parameter("weave",float(stone))
	b.material_override = m
	root.add_child(b)
	return b

func build_port(a: Dictionary):
	var root := group(self,a.p)
	docks[a.n] = root
	rng.seed = a.seed
	var pal = STYLES[a.style]
	var hot := Color(pal[4])
	var cold := Color(pal[5])
	Festival.dress(self,root,a,hot,cold)
	root.add_child(Make.once("fascia"+str(a.style),func(mesh): Festival.skirt(mesh,cold)))
	var floor_mesh = floor_at(root,Vector3.DOWN*0.47,Vector3(14,0.94,15),Color(pal[3]),a.style in [1,2,5])
	if a.style==2:
		floor_mesh.material_override = Lib.surface("cobblestones/mossy_cobblestone_diff",rng,3.0,"real")
	elif a.style==5:
		var snowfield := Lib.surface("snow/snow_02_diff",rng,3.85,"real").duplicate()
		snowfield.albedo_color = Color("c8e1ff")
		floor_mesh.material_override = snowfield
	var m = Make.new()
	for s in [-1,1]:
		m.color = cold
		m.box("wood",Vector3(s*6.89,-0.21,0),Vector3(0.32,0.53,15.1))
		m.color = CREAM
		m.box("paint",Vector3(s*6.65,0,0),Vector3(0.12,0.02,15))
		for z in [-7.2,-3.6,0,3.6,7.2]:
			var p := Vector3(s*6.83,0,z)
			m.color = Color("673c3d")
			m.tube("wood",p+Vector3.DOWN*6,p+Vector3.UP*0.85,0.14,8)
			m.color = hot
			m.tube("paint",p+Vector3.UP*0.64,p+Vector3.UP*0.93,0.17,8)
			m.color = GOLD
			m.tube("gold",p+Vector3.UP*0.80,p+Vector3.UP*0.86,0.18,8)
			if z<7.1:
				m.color = CREAM
				m.tube("cloth",p+Vector3.UP*0.57,p+Vector3(0,0.57,3.6),0.043,6)
		var pos := Vector3(12*s,-0.77,-1.8)
		m.color = Color("5c4542")
		m.box("wood",pos-Vector3.UP*0.47,Vector3(8.5,0.94,9.4))
		m.color = cold
		m.box("paint",pos-Vector3.UP*0.17,Vector3(8.6,0.17,9.5))
		for x in [-3.9,3.9]:
			for z in [-4.15,4.15]:
				m.tube("wood",pos+Vector3(x,-6,z),pos+Vector3(x,-0.7,z),0.24,8)
		model_at(root,pal[7],pos,4.18 if a.style in [2,6] else 5.55,s*1.58)
		for z in [-4.8,5.1]:
			var tree = model_at(root,pal[6],Vector3(5.88*s,-0.03,z),rng.randf_range(4.9,6.8),rng.randf()*TAU)
			cover.append([tree,3.2,0.0,8.0])
			model_at(root,"forest_nature/bush_1_e_color1",Vector3(6.05*s,0,z),0.69)
		for j in 4:
			model_at(root,"medieval_hexagon/mountain_b_grass_trees",Vector3(s*rng.randf_range(28,58),-3,rng.randf_range(-13,13)),rng.randf_range(9,23),rng.randf()*TAU)
		model_at(root,"hot_air_balloon/balloon_7dab0b93",Vector3(18*s,rng.randf_range(9,17),rng.randf_range(-8,4)),rng.randf_range(4.6,6.7))
	root.add_child(m.node())
	if a.n+1<g.docks.size():
		bridge(root,a,cold)
	elif a.n==g.docks.size()-1:
		for j in 3:
			model_at(root,"hot_air_balloon/hot_air_balloon_7dc8c30e",Vector3((j-1)*4.4,0.3,-6.43),3.3,j*0.6)
	var desk := group(root,a.site-a.p,atan2(a.normal.x,a.normal.z))
	cover.append([desk,1.05,0.0,1.86])
	a.desk = desk
	a.prop = outfit(desk,a.task[2],hot,cold)
	if a.n<g.port.n:
		a.prop.visible = false
		model_at(desk,"mini_game_variety/star",Vector3.UP*(0.25 if a.task[2] in Props.FLOOR else 1.0),0.68,PI)
	if a.crab:
		a.critter = model_at(root,"ultimate_platformer/crab",a.entry-a.p,0.95,PI)
	if a.has("second"):
		var second := group(root,a.other-a.p,PI/2*a.side)
		a.otherdesk = second
		if a.has("spare"):
			model_at(second,"dungeon_remastered/barrel_large",Vector3.ZERO,0.84)
			a.piece2 = Props.build(self,second,a.spare,0.85)
			mat(second,Color("1dbeb5"))
		else:
			var second_kind: String = {"till":"piggy","chick":"coop"}.get(a.task[2],a.task[2])
			a.piece2 = outfit(second,second_kind,hot,cold)
	if a.has("tool"):
		var rack := group(root,a.store-a.p,PI/2*a.side)
		model_at(rack,"dungeon_remastered/barrel_large",Vector3.ZERO,0.84)
		a.item = Props.build(self,rack,a.task[5],0.85)
		a.item.visible = a.tool.visible
		mat(rack,Color("1dbeb5"))

func outfit(desk,kind,hot,cold):
	var y := 0.0
	if kind in Props.FLOOR:
		if kind!="plate":
			mat(desk,hot)
	elif kind in Props.STAND:
		var m = Make.new()
		m.color = cold
		m.turned("wood",Vector3.ZERO,[[0,0],[0.67,0],[0.71,0.09],[0.55,0.15],[0.5,0.59],[0.71,0.62],[0.74,0.77],[0,0.77]],12,true)
		m.color = GOLD
		for level in [0.13,0.58,0.75]:
			m.ring("gold",Vector3.UP*level,0.725 if level>0.6 else (0.53 if level>0.4 else 0.6),0.038,12)
		m.color = hot
		m.turned("cloth",Vector3.ZERO,[[0,0.76],[0.68,0.76],[0.68,0.79],[0,0.79]],12)
		desk.add_child(m.node())
		y = 0.79
		mat(desk,hot)
	else:
		station(desk,hot,cold)
		y = 0.97
	return Props.build(self,desk,kind,y)

func bridge(root,a,col):
	var delta: Vector3 = a.next-a.p
	var b := group(root,delta/2)
	b.rotation.x = atan2(delta.y,6)
	var l := sqrt(36+delta.y*delta.y)+0.16
	floor_at(b,Vector3.DOWN*0.18,Vector3(4.32,0.36,l),Color("c5885a"))
	var m = Make.new()
	for s in [-1,1]:
		for z in [-0.49,0.0,0.49]:
			m.color = col
			m.box("wood",Vector3(s*2.12,0.3,z*l),Vector3(0.24,1.5,0.24))
			m.color = GOLD
			m.ball("glow",Vector3(s*2.12,1.07,z*l),0.18)
		m.color = Color("b74329")
		for y in [0.28,0.8]:
			m.box("wood",Vector3(s*2.12,y,0),Vector3(0.18,0.17,l))
	b.add_child(m.node())

func station(desk,hot,cold):
	var m = Make.new()
	m.color = cold
	for x in [-0.62,0.62]:
		for z in [-0.34,0.34]:
			m.box("wood",Vector3(x,0.46,z),Vector3(0.18,0.92,0.18))
	m.box("wood",Vector3(0,0.27,0),Vector3(1.48,0.1,0.87))
	m.color = Color("784339")
	m.box("wood",Vector3(0,0.87,0),Vector3(1.82,0.16,1.14))
	m.color = hot
	m.box("cloth",Vector3(0,0.69,0.566),Vector3(1.72,0.50,0.03))
	m.box("cloth",Vector3(0,0.95,0),Vector3(1.72,0.025,1.12))
	m.color = CREAM
	for x in [-0.76,-0.61,0.61,0.76]:
		m.box("cloth",Vector3(x,0.69,0.59),Vector3(0.063,0.5,0.025))
	m.cut("paint",Vector3(0,0.69,0.59),Make.star(0.23,0.68,8),0.045)
	m.color = GOLD
	m.ball("gold",Vector3(0,0.69,0.6),0.106)
	desk.add_child(m.node())
	mat(desk,hot)

func mat(root,col):
	var m = Make.new()
	var p := Vector3(0,0,1.44)
	m.color = col
	m.turned("cloth",p,[[0,0],[0.87,0],[0.86,0.015],[0,0.015]],36)
	m.color = CREAM
	m.ring("glow",p+Vector3.UP*0.023,0.75,0.038,32)
	m.cut("paint",Transform3D(Basis(Vector3.RIGHT,-PI/2),p+Vector3.UP*0.024),Make.star(0.53,0.68,10),0.01,0.002)
	root.add_child(m.node())

func take():
	tone(3)
	g.port.item.visible = false
	cargo = Props.build(self,avatar,g.job[5],0.0)
	cargo.position = Vector3(0.32,g.body[2]*0.44,-0.55)
	Marks.burst(self,g.port.store+Vector3.UP,"stars")

func won():
	tone(10)
	if is_instance_valid(cargo):
		cargo.queue_free()
		cargo = null
		var released = Props.build(self,g.port.parcel,g.job[5],-0.18)
		released.scale *= 0.71
		if not g.port.parcel.freeze:
			var base_height := float(Props.MODELS[g.job[5]][1])
			released.scale = Vector3.ONE*minf(0.84,0.48/base_height)
			released.position.y = -0.24
		elif g.job[2]=="pizza":
			released.scale.y *= 0.26
		if is_instance_valid(tool):
			tool.queue_free()
			tool = null
	match g.job[2]:
		"hearth","fire":
			Marks.flame(g.port.prop,1.25)
		"coals","cake":
			g.port.prop.get_meta("flame").queue_free()
		"lamp","camera":
			Marks.burst(self,g.subject+Vector3.UP*1.7,"magic",1.2)
		"plant":
			g.port.prop.scale *= 1.3
		"mug","cup","soup","stew","dish":
			Marks.burst(self,g.subject+Vector3.UP*1.45,"splash",1.0)
		"dig","leaves","plank","chest":
			Marks.burst(self,g.subject+Vector3.UP*0.53,"dust",1.1)
	if g.i==g.docks.size()-1:
		for j in range(-5,6):
			var skyboat = model_at(self,"hot_air_balloon/hot_air_balloon_7dc8c30e" if j%2 else "hot_air_balloon/balloon_7dab0b93",g.subject+Vector3(j*2.28,0.63+(j%3)*0.78,-7.5+sin(j)*2.4),1.2)
			launched.append([skyboat,clock])
	var balloon = model_at(self,"hot_air_balloon/balloon_7dab0b93",g.subject+Vector3.UP*1.8,0.7)
	launched.append([balloon,clock])
	Marks.burst(self,g.subject+Vector3.UP*1.42,"stars",1.5,GOLD)

func update(d):
	clock += d
	var v: Vector3 = g.hero.velocity
	if absf(g.hero.position.z+21*view_port)>16:
		var region := clampi(roundi(-g.hero.position.z/21.0),0,g.docks.size()-1)
		if region!=view_port:
			window(region)
	var a = g.port
	if a.crab:
		a.critter.global_position = a.snip.position
		Lib.play(a.critter,"attack1" if a.claw>0 else "walk")
		if a.alert>0.2 and a.claw<=0.0:
			Marks.glow(a.critter,Color("ff3322"),a.alert*1.9)
		else:
			Marks.glow(a.critter,Color.RED,0.0)
	for data in launched:
		var elapsed: float = clock-data[1]
		var balloon = data[0]
		balloon.position.y += d*minf(3,elapsed*3+0.2)
		balloon.position.x += sin(elapsed*0.7)*d
		balloon.scale = Vector3.ONE*(1.0 + minf(5,elapsed*1.4))
	if launched.size()>0 and clock-launched[0][1]>14:
		launched.pop_front()[0].queue_free()
	if cargo and g.working and not tool:
		tool = Props.build(self,a.desk,g.job[5],1.1)
	if cargo:
		cargo.visible = not g.working
	if tool:
		tool.visible = g.working
	Props.react(self,d)
	hand(d)
	occlusion()
	snow.position = g.hero.position
	var ground: float = a.p.y
	if g.i>0 and not g.pending:
		ground = lerpf(g.docks[g.i-1].p.y,a.p.y,clampf((a.p.z+13.5-g.hero.position.z)/6.0,0.0,1.0))
	shadow.position = g.hero.position
	shadow.position.y = ground+0.049
	shadow.visible = not g.working and not g.pending and not a.eyes and absf(g.hero.position.z-a.p.z)<7.3
	avatar.visible = not a.eyes and not g.working and (not g.pending or g.job[2]=="plate")
	var speed := Vector2(v.x,v.z).length()
	var clip := "idle"
	if not g.hero.is_on_floor():
		clip = "jump" if v.y>0 else "fall"
	elif speed>0.3:
		clip = "run" if speed>2.6 else "walk"
	Lib.play(avatar,clip,0.1,1.35 if clip=="run" else 1.0)


func tone(n: int):
	if not made.has(n):
		var wave := AudioStreamWAV.new()
		wave.format = AudioStreamWAV.FORMAT_16_BITS
		wave.mix_rate = 16000
		var frames := 5100 if n<10 else 11200
		var sound := PackedByteArray()
		sound.resize(frames*2)
		var freq := 330.0*pow(2.0,[0,2,4,7,9,12,14,16,19,21,12][mini(n,10)]/12.0)
		for j in frames:
			var t := j/16000.0
			var v := sin(TAU*freq*t)+0.27*sin(TAU*freq*2.01*t)
			if n>=10 and t>0.12:
				v += 1.55*sin(TAU*freq*1.5*(t-0.12))
			sound.encode_s16(j*2,int(4900.0*minf(1.0,t*170)*exp(-8.5*t)*v))
		wave.data = sound
		made[n] = wave
	var player := AudioStreamPlayer.new()
	player.stream = made[n]
	add_child(player)
	player.finished.connect(player.queue_free)
	player.play()


func hand(d):
	var first: bool = g.port.eyes
	glove.visible = g.working or first and not g.pending
	if g.working:
		var bench = g.port.otherdesk if g.other else g.port.desk
		var piece = g.port.piece2 if g.other else g.port.prop
		var home: Vector3 = piece.get_meta("origin")
		var y: float = clampf(home.y+0.37,0.78,1.53)
		var stick: Vector2 = g.h.stick if g.h.DIRS.has(g.h.action) else Vector2.ZERO
		var p := Vector3(0.34+stick.x*0.34,y-stick.y*0.32,0.56)
		if g.h.action in ["g","x","h","y","b","k"]:
			p += Vector3(-0.23,0.21,-0.34)*g.h.value
		p += Vector3(-0.19,-0.11,-0.24)*(g.h.glow/0.25)
		if tool:
			p = tool.position+Vector3(0.20,0.18,0.25)
		if g.job[2]=="juice":
			p = home+Vector3(0.13,0.56*(1.14-g.h.fraction()*0.65),0.15)
		if g.job[2]=="helm":
			p = Vector3(0,0.58,0.25).rotated(Vector3.BACK,piece.rotation.z)+home
		hand_pos = p if hand_pos==Vector3.ZERO else hand_pos.lerp(p,d*19)
		glove.transform = bench.global_transform*Transform3D(Basis(Vector3.UP,0.34),hand_pos)
	else:
		hand_pos = Vector3.ZERO
		if first:
			glove.transform = g.cam.global_transform*Transform3D(Basis(Vector3.UP,0.3).scaled(Vector3.ONE*0.6),Vector3(0.38,-0.33+sin(clock*6.0)*0.017,-0.64))

func occlusion():
	var eye: Vector3 = g.cam.position
	for record in cover:
		var node = record[0]
		if not is_instance_valid(node):
			continue
		var p: Vector3 = eye-node.global_position
		var close: bool = absf(p.z)<record[1] and absf(p.x)<record[1]
		if record[1]>5.0:
			close = absf(p.z)<1.48 and absf(p.x)<7.4
		node.visible = not (close and p.y>record[2] and p.y<record[3])
