extends Node3D

const Horizon = preload("res://play/big_ones/horizon.gd")
const Make = preload("res://kit/items_make.gd")
const B = preload("res://play/big_ones/book.gd")
const UP = Vector3.UP
const GOLD = Color("ffc46a")
const INK = Color("21253b")
const PEARL = Color("fff1ce")
const TEAL = Color("67ffee")
const HOUR = [
	["Apricot Court","2548af","c8e7ff","c44459","52283f","e4a39a","stone_tiles/stone_tiles_diff_painted","cherry_blossom_tree/cherry_tree_d88b0b86","temple/japanese_temple_9e296178"],
	["Winter Spires","4265ae","cdf6ff","226797","203657","b4d0ed","stone_tiles/granite_tile_diff","ultimatenature/pinetree_snow_1","medieval_hexagon/building_castle_blue"],
	["Lantern Fen","171042","65458f","47ccaf","17214e","8285a0","stone_tiles/grey_cartago_02_diff","crystal/stylized_crystal_0a0c75da","temple/temple_0a956ffd"],
	["Flotsam Reach","1768b8","aedfe7","218086","19344a","ffdaac","planks/weathered_brown_planks_diff","pirate_kit/environment_palmtree_2","ships/sail_ship"],
	["Saffron Waste","af3a4c","ffb85a","c34627","45334c","ffbd74","stone_tiles/sandstone_cracks_diff_retro","ultimatecrops/cactus_4","temple/greek_temple_6909cd9b"],
	["Tinker Vale","1e97c7","cef2ee","df3845","136271","ffe5b5","stone_tiles/square_floor_diff_toon","stylized_nature_megakit/commontree_1","medieval_hexagon/building_castle_red"]
]
var g
var s
var style
var theme
var ink
var accent
var rng = RandomNumberGenerator.new()
var obstruction = []
var gate_wheel
var cog
var motes
var springs = []
var seals = []
var gate_glow
var env
var sun

func create(game):
	g = game
	s = g.layout
	style = g.region
	theme = HOUR[style]
	ink = Color(theme[4])
	accent = Color(theme[3])
	rng.seed = s.seed
	sky()
	motes = Horizon.motes(self)
	ground()
	scenery()
	path()
	if g.mode!="home":
		var m = Make.new()
		m.color = GOLD
		m.cut("gold",Vector3.ZERO,Make.gear(0.51,10),0.22)
		m.color = TEAL
		m.cut("glow",Vector3.BACK*0.13,Make.star(0.29,0.4,4),0.09)
		m.cut("glow",Vector3.FORWARD*0.13,Make.star(0.29,0.4,4),0.09)
		cog = m.node()
		g.cog.add_child(cog)

func group(parent,at=Vector3.ZERO):
	var node = Node3D.new()
	parent.add_child(node)
	node.position = at
	return node

func prop(parent,id,at,height,yaw=0.0):
	var n = Lib.make(id,height)
	parent.add_child(n)
	n.position = at
	n.rotation.y = yaw
	return n

func sky():
	var we = WorldEnvironment.new()
	env = Environment.new()
	var sky_mat = ShaderMaterial.new()
	sky_mat.shader = preload("res://play/big_ones/vault.gdshader")
	sky_mat.set_shader_parameter("zenith",Color(theme[1]))
	sky_mat.set_shader_parameter("horizon",Color(theme[2]))
	sky_mat.set_shader_parameter("tint",Color("674690") if style==2 else Color("ffffff"))
	sky_mat.set_shader_parameter("night",style==2)
	sky_mat.set_shader_parameter("glow",Color("5fcffd") if style==2 else Color("ffcf92"))
	sky_mat.set_shader_parameter("disk",Vector3(-0.74,0.45,-1).normalized())
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	env.sky.sky_material = sky_mat
	env.sky.radiance_size = Sky.RADIANCE_SIZE_64
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("b9befa") if style!=2 else Color("af9bff")
	env.ambient_light_energy = 0.82 if style!=2 else 0.72
	env.ambient_light_sky_contribution = 0.16
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 1.12
	env.tonemap_white = 4.0
	env.fog_enabled = true
	env.fog_mode = Environment.FOG_MODE_DEPTH
	env.fog_depth_begin = 14.0
	env.fog_depth_end = 98.0
	env.fog_depth_curve = 1.55
	env.fog_density = 0.86
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.14
	env.adjustment_contrast = 1.09
	env.fog_light_color = Color(theme[2]).lerp(Color(theme[1]),0.19)
	env.fog_sky_affect = 0.18
	env.fog_light_energy = 0.87
	env.glow_enabled = true
	env.glow_intensity = 0.65
	env.glow_bloom = 0.025
	env.glow_hdr_threshold = 1.35
	we.environment = env
	add_child(we)
	sun = DirectionalLight3D.new()
	sun.light_color = Color("92dbff") if style==2 else (Color("fff9e7") if style==1 else Color("ffdfaf"))
	sun.light_energy = 1.05 if style==2 else 2.0
	sun.rotation_degrees = Vector3(-42,-34,0)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 48.0
	sun.shadow_blur = 1.1
	add_child(sun)
	var rim = DirectionalLight3D.new()
	rim.rotation_degrees = Vector3(-23,155,0)
	rim.light_color = Color("ff885c") if style==2 else Color("ffe9ce")
	rim.light_energy = 0.76
	add_child(rim)

func ground():
	var dial = MeshInstance3D.new()
	var st = SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var resolution = 192 if g.sides<5 else g.sides*32
	for i in resolution:
		var d = Vector3.FORWARD.rotated(UP,i*TAU/resolution)
		var e = Vector3.FORWARD.rotated(UP,(i+1)*TAU/resolution)
		st.set_normal(UP)
		for v in [Vector3.ZERO,e*g.edge(e),d*g.edge(d)]: st.add_vertex(v)
	dial.mesh = st.commit()
	var mat = ShaderMaterial.new()
	mat.shader = preload("res://play/big_ones/inlay.gdshader")
	mat.set_shader_parameter("size",Vector2(g.width,g.radius))
	mat.set_shader_parameter("world",style)
	mat.set_shader_parameter("enamel",ink)
	mat.set_shader_parameter("accent",accent)
	mat.set_shader_parameter("wash",Color(theme[5]))
	mat.set_shader_parameter("tiles",Lib.surface(theme[6]).albedo_texture)
	mat.set_shader_parameter("spokes",[8.0,6.0,12.0,8.0,5.0,10.0][style])
	mat.set_shader_parameter("coarse",style==4)
	mat.set_shader_parameter("repeat",4.1)
	dial.material_override = mat
	add_child(dial)
	for n in g.wells:
		var base = Make.new()
		base.color = ink
		base.turned("stone",n.position,[[1.32,0],[1.19,0.09],[0.96,0.09],[0.88,0.04],[0,0.04]],12)
		base.color = GOLD
		base.ring("gold",n.position+UP*0.08,1.05,0.039,12)
		add_child(base.node())
		var pool = Make.new()
		pool.color = Color("17caca")
		pool.turned("glow",n.position,[[0.95,0.052],[0,0.059]],24)
		pool.color = Color("dafff7")
		pool.cut("glow",Transform3D(Basis(Vector3.RIGHT,-PI/2),n.position+UP*0.073),Make.star(0.68,0.36,4),0.01)
		var water = pool.node()
		add_child(water)
		springs.append(water)
	var border = Make.new()
	var edges = 64 if style==3 else (42 if style==4 else 48)
	for i in edges:
		var a = TAU*i/edges
		var d = Vector3.FORWARD.rotated(UP,a)
		var p = d*g.edge(d)
		var e = Vector3.FORWARD.rotated(UP,a+TAU/edges)
		var q = e*g.edge(e)
		var o = (p+q)*0.5
		if o.normalized().dot(g.exit_dir)>0.979: continue
		border.color = ink if style!=3 else Color("653436")
		var basis = Basis.looking_at((p-q).normalized(),UP)
		var tr = Transform3D(basis,o-UP*0.045)
		border.box("stone",tr,Vector3(0.49,0.84,p.distance_to(q)+0.02),0.07)
		border.color = GOLD
		border.box("gold",Transform3D(basis,o+UP*0.39),Vector3(0.52,0.068,p.distance_to(q)-0.045))
		if i%3==0:
			Horizon.crown(border,self,p)
		if style in [0,3]:
			border.color = Color("a8293b") if style==0 else Color("dab787")
			border.tube("wood",p+UP*0.79,q+UP*0.79,0.052,6)
	add_child(border.node())
	for p in g.posts:
		var pillar = group(self,p)
		Horizon.pillar(self,pillar)
		obstruction.append(pillar)

func scenery():
	var far = Make.new()
	var count = 14
	for i in count:
		var a = (i+rng.randf_range(-0.18,0.18))*TAU/count
		var d = Vector3.FORWARD.rotated(UP,a)
		var p = d*rng.randf_range(39,59)
		var h = rng.randf_range(-6,7)
		var r = rng.randf_range(4.0,9.0)
		var tower = i%3==0
		if style!=3 or not tower: Horizon.crag(far,self,p,r,h)
		var height = rng.randf_range(10,19) if tower else rng.randf_range(5,11)
		var landmark = prop(self,theme[8 if tower else 7],p+UP*(h-0.13),height,-a+PI+0.64)
		if style==3 and tower:
			landmark.position.y = -1.6
		if not tower:
			for j in 2:
				prop(self,theme[7],p+UP*(h-0.14)+d.rotated(UP,j*PI+1.6)*r*0.58,height*rng.randf_range(0.4,0.72),a+j*0.8)
	for i in 14:
		var a = (i+0.5)*TAU/14
		var d = Vector3.FORWARD.rotated(UP,a)
		if d.dot(g.exit_dir)>0.92: continue
		var p = d*rng.randf_range(21,26)
		var h = rng.randf_range(-2.9,-0.51)
		var r = rng.randf_range(2.4,4.2)
		Horizon.crag(far,self,p,r,h)
		prop(self,theme[7],p+UP*(h-0.02),rng.randf_range(4.7,8.9),a)
		if style==2:
			Make.lamp(self,p+UP*2,TEAL,9,4.0)
		if style==5 or style==1:
			for j in 2:
				var pos = p + d.rotated(UP,PI*(j+0.5))*r*0.6
				prop(self,theme[7],pos+UP*h,rng.randf_range(2.7,4.1),-a)
		if (style==0 or style==5) and d.rotated(UP,TAU/14).dot(g.exit_dir)<0.9:
			var tip = p+UP*(h+4.95)
			far.color = Horizon.DUSK
			far.tube("wood",p+UP*h,tip,0.072,6)
			var other = Vector3.FORWARD.rotated(UP,a+TAU/14)*21+UP*4
			if d.rotated(UP,TAU/14).dot(g.exit_dir)<0.9:
				var last = tip
				for j in 9:
					var u = float(j+1)/9
					var nxt = tip.lerp(other,u)-UP*sin(PI*u)*1.18
					far.color = Horizon.DUSK
					far.tube("wood",last,nxt,0.026,5)
					last = nxt
					far.color = [Color("c6393e"),Color("ffe277"),Color("28b3bc")][j%3]
					far.cut("cloth",Transform3D(Basis(UP,a),nxt-UP*0.22),Make.star(0.42,0.6,3),0.041)
				far.color = Horizon.DUSK
				far.tube("wood",other-UP*6,other,0.07,6)
				Horizon.crag(far,self,other-UP*6,1.28,0.0)
	if style==2:
		for i in 84:
			var p = Vector3.RIGHT.rotated(UP,rng.randf()*TAU)*rng.randf_range(15,34)+UP*rng.randf_range(1,16)
			far.color = Color("ff9648")
			far.turned("glow",p,[[0.11,0],[0.22,0.48],[0,0.5]],6,true)
	if style==3:
		var sea = MeshInstance3D.new()
		sea.mesh = PlaneMesh.new()
		sea.mesh.size = Vector2(160,160)
		sea.position.y = -1.54
		var water = Lib.surface("planks/wood_table_worn_diff",null,46.0).duplicate()
		water.albedo_color = Color("3eade1")
		water.emission_enabled = true
		water.emission = Color("126999")
		water.roughness = 0.37
		sea.material_override = water
		add_child(sea)
	add_child(far.node())

func path():
	var bridge = group(self,g.exit_dir*g.edge(g.exit_dir))
	bridge.rotation.y = s.angle
	var run = s.bridge-2.6
	var m = Make.new()
	var length = Vector2(run,s.rise).length()
	var rise = Basis(Vector3.RIGHT,atan2(s.rise,run))
	var top = Vector3(0,s.rise,-s.bridge)
	m.color = ink
	m.box("stone",top-UP*0.42,Vector3(11,0.8,5.32),0.15)
	m.color = GOLD
	m.box("gold",top-UP*0.28,Vector3(11.1,0.14,5.36))
	m.color = ink
	m.box("paint",top-UP*0.064,Vector3(10.55,0.13,5.25))
	m.color = GOLD
	m.ring("gold",top,1.43,0.058,32)
	m.ring("gold",top,1.69,0.028,32)
	for j in [-1,1]:
		m.tube("gold",top+Vector3(-4.94,0,2.25*j),top+Vector3(4.94,0,2.25*j),0.048,6)
		m.tube("gold",top+Vector3(j*4.94,0,-2.25),top+Vector3(j*4.94,0,2.25),0.048,6)
		for i in 9:
			m.ball("gold",top+Vector3(j*4.95,0.04,-2.1+i*0.52),0.061,0.7,6)
	m.color = Color("af6660") if style!=3 else Color("72452d")
	var n = ceili(length*2.2)
	for i in n+1:
		var p = rise*Vector3(0,-0.12,-length*i/n)
		m.box("wood",Transform3D(rise,p),Vector3(3.86,0.26,length/n))
	for side in [-1,1]:
		m.color = GOLD
		m.box("gold",Transform3D(rise,rise*Vector3(side*1.58,0,-length*0.5)),Vector3(0.08,0.065,length))
		m.tube("gold",Vector3(side*1.87,0.8,0),Vector3(side*1.87,s.rise+0.8,-run),0.073)
		for i in 5:
			var p = Vector3(side*1.86,s.rise*i/4.0,-run*i/4.0)
			m.color = ink
			m.tube("paint",p,p+UP*0.91,0.12,8)
			m.color = GOLD
			m.ball("gold",p+UP*0.93,0.145)
	bridge.add_child(m.node())
	var base = group(bridge,top)
	var home = g.mode=="home"
	if not home:
		for i in 2:
			var p = Vector3.RIGHT*(i*2-1)*3.6*s.side
			var stand = Make.new()
			stand.color = GOLD if i==0 else TEAL
			stand.turned("paint",p,[[1.35,0],[1.3,0.17],[0.92,0.22],[0,0.22]],16)
			stand.ring("glow",p+UP*0.22,1.15,0.052)
			base.add_child(stand.node())
			prop(base,["fantasy_props_megakit/anvil_log","ultimaterpg/potion1_filled"][i],p+UP*0.22,1.57)
			Make.lamp(base,p+UP*1.85,GOLD if i==0 else TEAL,4,1.3)
	var m2 = Make.new()
	var center = Vector3(0,2.29,-0.84)
	var upright = Transform3D(Basis(Vector3.RIGHT,PI/2),center)
	m2.color = ink
	m2.ring("metal",upright,2.47,0.22,48)
	m2.color = GOLD
	for rad in [2.24,2.69,2.94]: m2.ring("gold",upright,rad,0.054,56)
	for j in 24:
		var dir = UP.rotated(Vector3.BACK,j*TAU/24)
		m2.color = GOLD
		m2.tube("gold",center+dir*2.31,center+dir*(3.62 if j%3==0 else 3.08),0.123,6,0.024)
	base.add_child(m2.node())
	gate_wheel = group(base,center)
	var wheel = Make.new()
	wheel.color = GOLD
	wheel.ring("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.ZERO),1.78,0.091,48)
	for i in 8:
		var p = UP.rotated(Vector3.BACK,i*TAU/8)*1.79
		wheel.cut("gold",p,Make.star(0.32,0.42,4),0.11)
	gate_wheel.add_child(wheel.node())
	gate_glow = Make.lamp(base,center+Vector3.BACK*1.2,TEAL,6,2)
	for i in (3 if home else 1):
		var plate = Make.new()
		plate.color = ink
		plate.cut("metal",Vector3.ZERO,Make.gear(1.12,18),0.25)
		plate.color = GOLD
		plate.ring("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.BACK*0.131),0.84,0.054,32)
		plate.color = GOLD if not home else [GOLD,TEAL,Color("ff84b4")][i]
		plate.cut("glow",Vector3.BACK*0.176,Make.shape(B.SIGNS[i if home else g.seal].to_lower() if home or g.stage==0 else "diamond",0.68),0.11)
		var disk = plate.node()
		base.add_child(disk)
		disk.position = Vector3((i-1)*3.5,1.34,-0.5) if home else center+Vector3.BACK*0.17
		seals.append(disk)

func update(dt):
	motes.set_shader_parameter("clock",g.time)
	for water in springs: water.visible = g.fountain_cool<=0
	gate_wheel.rotation.z += dt*(1.35 if g.mode in ["place","finish","travel"] else 0.14)
	gate_glow.visible = g.mode in ["place","travel","home","finish"]
	if is_instance_valid(cog):
		cog.position.y = 1.18+0.16*sin(4*g.time)
		cog.rotation.y = g.time*2.4
	for i in g.spent:
		if i<seals.size(): seals[i].visible=false
	var eye = g.cam.position
	for n in obstruction:
		var closest = Geometry3D.get_closest_point_to_segment(n.position,g.flat(eye),g.flat(g.h.position))
		var near_view = g.dist(n.position,eye)<2.45 and not g.h.eyes
		var buffer = (1.91 if style==3 else 1.36) if near_view else 0.92
		n.visible = g.dist(closest,n.position)>buffer and not near_view
	if g.mode=="finish":
		env.tonemap_exposure = lerpf(env.tonemap_exposure,2.15,dt)
