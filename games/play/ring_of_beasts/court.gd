extends Node3D

const Make = preload("res://kit/items_make.gd")
const Book = preload("res://play/ring_of_beasts/book.gd")
const INK = Color("223252")
const BRONZE = Color("a55036")
const GOLD = Color("ffbd3f")
const MILK = Color("ffecc6")
const PALETTES = [
	["f1c38e","146782","ffa739","ec4e39","4bbbd6"],
	["efaca0","843760","ffcc5e","398fa9","728fe4"],
	["acded5","235382","ffc452","ed4748","40a5c7"],
	["f4c687","ab4935","ffe088","187773","ff9261"],
	["c2b2dd","473672","f8be46","ee505c","8783cf"]
]
var g
var f
var paint:ShaderMaterial
var sea:ShaderMaterial
var root:Node3D
var covers:=[]
var sections:=[]
var crowds:=[]
var arc:Node3D
var cameo:Node3D
var portal:Node3D
var sun:=DirectionalLight3D.new()
var env:=Environment.new()
var sails:=[]
var palette:Array
var deck:MeshInstance3D
var window:ShaderMaterial
var moon:Node3D
var trees:=[]
var towers:=[]
var lamps:=[]
var light:=DirectionalLight3D.new()

func setup(game):
	g=game
	var we:=WorldEnvironment.new()
	add_child(we)
	we.environment=env
	get_viewport().screen_space_aa=Viewport.SCREEN_SPACE_AA_FXAA
	env.ssao_enabled=true
	env.ssao_intensity=2.2
	env.ssao_radius=1.47
	env.ssao_power=1.55
	env.ssao_detail=.68
	env.adjustment_enabled=true
	env.adjustment_saturation=1.08
	env.background_mode=Environment.BG_SKY
	env.sky=Sky.new()
	var sky:=ProceduralSkyMaterial.new()
	sky.sky_top_color=Color("2065b8")
	sky.sky_horizon_color=Color("b8eff6")
	sky.sky_curve=.11
	sky.sky_energy_multiplier=.68
	sky.ground_horizon_color=Color("ffe7c4")
	sky.ground_bottom_color=Color("7fc6e6")
	env.sky.sky_material=sky
	env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color=Color("c3c9ff")
	env.ambient_light_energy=.46
	env.tonemap_mode=Environment.TONE_MAPPER_ACES
	env.tonemap_exposure=.89
	env.fog_enabled=true
	env.fog_light_color=Color("c9dcff")
	env.fog_density=.0045
	env.fog_sky_affect=.15
	env.fog_height=-6.
	env.fog_height_density=.13
	add_child(sun)
	sun.shadow_enabled=true
	sun.directional_shadow_mode=DirectionalLight3D.SHADOW_ORTHOGONAL
	sun.directional_shadow_max_distance=47.
	sun.shadow_bias=.045
	sun.shadow_normal_bias=1.3
	sun.light_angular_distance=.46
	sun.light_energy=1.45
	sun.light_color=Color("ffe3bd")
	add_child(light)
	light.rotation_degrees=Vector3(-25,151,0)
	light.light_color=Color("ffefe1")
	light.light_energy=.3
	var tile:=PlaneMesh.new()
	tile.size=Vector2(25,25)
	deck=MeshInstance3D.new()
	deck.mesh=tile
	deck.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	deck.extra_cull_margin=3.
	add_child(deck)
	paint=ShaderMaterial.new()
	paint.shader=preload("res://play/ring_of_beasts/dial.gdshader")
	paint.set_shader_parameter("stone",Lib.surface("plaster/white_plaster_02_diff").albedo_texture)
	deck.material_override=paint
	var m=Make.new()
	m.color=INK
	m.turned("paint",Vector3.ZERO,[[12.32,.01],[12.55,.17],[13.1,.16],[13.1,-.32],[13.42,-.51],[13.42,-.9],[13.05,-1.2],[12.9,-11.]],96)
	m.color=GOLD
	m.ring("gold",Vector3.UP*-.42,13.31,.15,96)
	m.ring("gold",Vector3.UP*-.95,13.31,.15,96)
	var rim=m.node()
	rim.name="Rim"
	add_child(rim)
	stands()
	scenery()

func scenery():
	var a:=RandomNumberGenerator.new()
	a.seed=g.stages[0].seed
	for i in 24:
		var v:=Vector3.FORWARD.rotated(Vector3.UP,TAU*i/24.)
		var cloud=Lib.make("medieval_hexagon/cloud_big",a.randf_range(8,23))
		add_child(cloud)
		cloud.position=v*a.randf_range(68,108)+Vector3.UP*a.randf_range(-20,3)
		cloud.rotation.y=i
		cloud.scale=Vector3(1.6,.65,1.)
		if i%4==1:
			var balloon=Lib.make("hot_air_balloon/balloon_7dab0b93" if i%3 else "hot_air_balloon/hot_air_balloon_7dc8c30e",a.randf_range(6.5,12.))
			add_child(balloon)
			balloon.position=v*a.randf_range(39.,73.)+Vector3.UP*a.randf_range(4.,10.)
			sails.append(balloon)
	var m=Make.new()
	m.color=Color("fff5ad")
	m.ball("glow",Vector3.ZERO,6.5)
	moon=m.node()
	moon.position=Vector3(19,19,-66)
	add_child(moon)
	var spire=Make.new()
	spire.color=Color("f4a87e")
	spire.turned("stone",Vector3.ZERO,[[3.,-16],[2.45,4],[3.,4.3],[2.7,4.8],[1.94,5.],[1.94,9.],[2.43,9.5],[2.42,10.]],10,true)
	spire.color=Color("237682")
	spire.turned("paint",Vector3.ZERO,[[2.86,10],[2.4,10.6],[1.8,11.6],[.45,14.],[.11,14.2]],10,true)
	spire.color=GOLD
	spire.ring("gold",Vector3.UP*9.71,2.55,.22)
	spire.tube("gold",Vector3.UP*13.6,Vector3.UP*16.2,.3,8,.05)
	spire.ball("gold",Vector3.UP*14.47,.5)
	for i in 10:
		var x=TAU*i/10.
		spire.base=Transform3D(Basis(Vector3.UP,x),Vector3.ZERO)
		spire.color=INK
		spire.box("paint",Vector3(0,7.4,1.88),Vector3(.55,2.5,.16))
	var mesh=spire.mesh()
	for i in 18:
		var tower:=MeshInstance3D.new()
		tower.mesh=mesh
		tower.position=Vector3.FORWARD.rotated(Vector3.UP,TAU*(i+.72)/18.)*a.randf_range(32.,58.)
		tower.position.y=a.randf_range(-9.,-1.)
		add_child(tower)
		towers.append(tower)

func scene():
	if root: root.queue_free()
	root=Node3D.new()
	add_child(root)
	covers.clear()
	f=g.flooring
	var s=g.stage
	$Rim.rotation.x=-atan(f.slope)
	palette=PALETTES[s.hue].map(func(a):return Color(a))
	var tone:int=s.hue
	var night:=tone==4
	var dusk:=tone==1 or tone==3
	sun.rotation_degrees=Vector3(-46. if night else -26. if dusk else -41.,32.+s.turn*161.,0.)
	sun.light_energy=.92 if night else 1.61
	sun.light_color=Color("b6cdff") if night else Color("ffbb82") if dusk else Color("ffe7bd")
	env.ambient_light_energy=.42 if night else .5
	env.ambient_light_color=Color("b38eef") if night else Color("c4caff")
	light.light_color=Color("ce9def") if night else Color("ffe4ea")
	env.sky.sky_material.sky_top_color=Color("161249") if night else Color("842d74") if dusk else Color("0460ad")
	env.sky.sky_material.sky_horizon_color=Color("56469d") if night else Color("ffae61") if dusk else Color("89e9ff")
	env.fog_light_color=Color("7c68ef") if night else Color("ffb383") if dusk else Color("bbe2fb")
	env.fog_density=.008 if night or dusk else .0049
	env.sky.sky_material.sky_energy_multiplier=.95
	for n in trees: n.visible=not (night or tone==3)
	for i in towers.size(): towers[i].visible=(night or tone==3 or i%4==2)
	for n in lamps: n.visible=night or dusk
	for n in sails: n.visible=not night
	moon.visible=night or dusk
	if night or dusk:
		for i in 6:
			var lamp:=OmniLight3D.new()
			lamp.position=Vector3.FORWARD.rotated(Vector3.UP,TAU*i/6.)*11.2+Vector3.UP*3.4
			lamp.omni_range=8.9
			lamp.light_energy=4.2 if night else 1.25
			lamp.light_color=Color("ff9549")
			root.add_child(lamp)
	light.light_energy=.32 if not night else .25
	var pits:=PackedVector3Array(f.holes)
	while pits.size()<4: pits.append(Vector3(50.,-1.,50.))
	for pair in [["sand",palette[0]],["dye",palette[1]],["sun",palette[2]],["wells",pits],["bridge",f.span],["center",f.offset],["lava",f.heat],["skew",f.slope],["liquid",float(1 if f.court==2 else 2 if f.court==8 else 0)]]:
		paint.set_shader_parameter(pair[0],pair[1])
	sea=null
	if f.pool:
		var water:=MeshInstance3D.new()
		water.mesh=PlaneMesh.new()
		water.mesh.size=Vector2(25,25)
		water.mesh.subdivide_depth=45
		water.mesh.subdivide_width=45
		sea=ShaderMaterial.new()
		sea.shader=preload("res://play/ring_of_beasts/water.gdshader")
		sea.set_shader_parameter("center",-25. if f.court==2 else f.offset)
		water.material_override=sea
		water.position.y=.41
		root.add_child(water)
	var m=Make.new()
	for v in f.holes:
		m.color=INK
		m.turned("stone",Vector3(v.x,0,v.z),[[v.y,0],[v.y,-.35],[v.y+.44,-.7],[v.y+.44,-7.]],40)
		m.color=GOLD
		m.ring("gold",Vector3(v.x,-.15,v.z),v.y,.09,32)
	if f.span:
		for side in [-1,1]:
			m.color=INK
			m.box("stone",Vector3(0,-3.,2.98*side),Vector3(23.,5.98,1.))
			m.color=GOLD
			m.box("gold",Vector3(f.offset+side*(f.span-.11),.045,0),Vector3(.18,.15,5.35))
			for i in [-1,1]:
				var v=Vector3(f.offset+side*(f.span+.18),0,i*2.68)
				m.turned("wood",v,[[.21,-1.],[.19,.66],[.22,.71],[0,.78]],8)
				m.ring("gold",v+Vector3.UP*.53,.21,.05)
	if f.span or f.holes: root.add_child(m.node())
	for i in f.posts.size():
		var v:Vector3=f.posts[i]
		var n=pillar(v.y,(3.24+.42*sin(i*3.4+s.side))*s.width,i)
		n.position=f.on(v)
		root.add_child(n)
		covers.append(n)
	for n in sections:
		n.position.y=n.position.z*f.slope
		n.rotation.z=atan(f.slope*n.basis.x.z)
	gatehouse()

func pillar(r:float,t:float,num:int):
	var m=Make.new()
	m.color=INK
	m.turned("stone",Vector3.ZERO,[[r*1.2,-.29],[r*1.2,.22],[r,.31],[r,.48],[r*.87,.57]],10,true)
	m.color=MILK.darkened(.15)
	m.turned("paint",Vector3.ZERO,[[r*.88,.49],[r*.79,t-.35],[r*1.04,t-.2],[r*1.05,t],[0,t]],10,true)
	m.color=Color("ffdea3")
	for i in 10:
		var q:=Vector3.FORWARD.rotated(Vector3.UP,(i+.5)*TAU/10.)
		m.tube("paint",q*r*.813+Vector3.UP*1.36,q*r*.74+Vector3.UP*(t-.24),r*.086,5)
	m.color=palette[1]
	m.turned("paint",Vector3.ZERO,[[r*.896,.67],[r*.884,1.35]],10,true)
	m.color=GOLD
	for h in [.45,1.37,t-.24]:
		m.ring("gold",Vector3.UP*h,r*(.87 if h==1.37 else 1.),.067,16)
	for i in 5:
		m.base=Transform3D(Basis(Vector3.UP,TAU*i/5.),Vector3.ZERO)
		m.cut("gold",Vector3(0,1.,r*.88),Make.shape("diamond",.26),.08)
	if num%2==0:
		m.base=Transform3D.IDENTITY
		m.color=palette[3]
		m.turned("paint",Vector3.UP*t,[[r*.73,0],[r*.67,.19],[r*.4,.26],[0,.26]],10,true)
		m.color=GOLD
		m.turned("gold",Vector3.UP*t,[[r*.4,.26],[r*.27,.41],[0,.82]],10,true)
	return m.node()

func gatehouse():
	arc=Node3D.new()
	root.add_child(arc)
	arc.position=Vector3(0,-12.*f.slope,-12.)
	var m=Make.new()
	for side in [-1.,1.]:
		var v:=Vector3(2.18*side,0,0)
		m.color=INK
		m.turned("paint",v,[[.72,-.55],[.72,.45],[.57,.61],[.48,4.4],[.64,4.57],[.52,4.9],[0,5.]],8,true)
		m.color=GOLD
		for h in [.4,1.08,3.8,4.53]: m.ring("gold",v+Vector3.UP*h,.57,.092,12)
		m.turned("gold",v,[[.39,4.86],[.36,5.25],[0.,6.04]],8,true)
		m.color=palette[3]
		m.cut("cloth",v+Vector3(0,3.53,.57),PackedVector2Array([Vector2(-.39,0),Vector2(-.39,-1.85),Vector2(0,-2.26),Vector2(.39,-1.85),Vector2(.39,0)]),.045)
		m.color=GOLD
		m.cut("gold",v+Vector3(0,2.24,.62),Make.star(.38,.54,8),.06)
	m.color=INK
	m.box("stone",Vector3(0,3.52,0),Vector3(5.5,.58,1.1),.14)
	m.color=GOLD
	m.box("gold",Vector3(0,3.22,.33),Vector3(5.42,.12,.61))
	m.cut("gold",Vector3(0,4.8,0),Make.star(2.75,.75,16),.21)
	m.color=INK
	m.cut("paint",Vector3(0,4.8,.31),Make.circle(2.08,48),.43)
	m.color=GOLD
	m.cut("gold",Vector3(0,4.8,.59),Make.circle(1.93,48),.12)
	m.color=palette[1]
	m.cut("paint",Vector3(0,4.8,.69),Make.circle(1.78,48),.07)
	arc.add_child(m.node())
	var veil:=MeshInstance3D.new()
	veil.mesh=QuadMesh.new()
	veil.mesh.size=Vector2(3.92,3.57)
	veil.position=Vector3(0,1.55,-.35)
	window=ShaderMaterial.new()
	window.shader=preload("res://play/ring_of_beasts/pass.gdshader")
	window.set_shader_parameter("tint",Color("123682"))
	veil.material_override=window
	arc.add_child(veil)
	portal=Node3D.new()
	arc.add_child(portal)
	var door=Make.new()
	door.color=INK.lightened(.09)
	door.box("wood",Vector3(0,1.39,.04),Vector3(3.77,3.73,.33))
	door.color=GOLD
	door.cut("gold",Vector3(0,1.57,.28),Make.star(1.18,.64,12),.15)
	door.color=palette[3]
	door.cut("paint",Vector3(0,1.57,.4),Make.circle(.57),.1)
	door.color=GOLD
	door.cut("gold",Vector3(0,1.57,.54),Make.shape("diamond",.42),.09)
	portal.add_child(door.node())
	if g.bout<9:
		var rival=Book.CAST[g.stages[g.bout+1].pack[0]]
		cameo=Lib.make("ultimate_monsters/"+rival[0],2.63)
		cameo.position=Vector3(0,3.51,.94)
		cameo.scale.z=.26
		cameo.rotation.y=PI-.26
		arc.add_child(cameo)
	else:
		cameo=Lib.make("ultimaterpg/crown2",1.65)
		cameo.position=Vector3(0,4.,1.15)
		arc.add_child(cameo)

func stands():
	var models:=[]
	var fans:=[]
	for i in 3:
		models.append(balcony(i))
		fans.append(crowd(i))
	for i in 16:
		var n:=Node3D.new()
		add_child(n)
		n.rotation.y=TAU*i/16.
		n.position=-n.basis.z*12.35
		sections.append(n)
		if i==0: continue
		var wall:=MeshInstance3D.new()
		n.add_child(wall)
		wall.mesh=models[i%3]
		var group:=MeshInstance3D.new()
		n.add_child(group)
		group.mesh=fans[i%3]
		crowds.append(group)
		if i%2==1:
			var palm=Lib.make("ultimate_stylized_nature/palmtree_"+str(1+i%3),8.+sin(i*11.)*1.6)
			n.add_child(palm)
			palm.position=Vector3(-2.,-.5,-5.4)
			palm.rotation.y=i*2.
			trees.append(palm)
		var m=Make.new()
		m.color=Color("f07a21")
		var v:=Vector3(2.67,3.56,-1.87)
		m.turned("glow",v,[[0,-.43],[.26,-.34],[.35,0],[.26,.34],[0,.43]],10,true)
		m.color=GOLD
		m.tube("gold",v+Vector3.UP*.43,v+Vector3.UP*.97,.035)
		m.ring("gold",v+Vector3.UP*.34,.24,.05,10)
		m.ring("gold",v-Vector3.UP*.34,.24,.05,10)
		m.tube("gold",v-Vector3.UP*.37,v-Vector3.UP*.69,.046,6,.092)
		var lantern=m.node()
		n.add_child(lantern)
		lamps.append(lantern)

func balcony(i:int):
	var m=Make.new()
	var fabric:Color=[Color("e94445"),Color("12728a"),Color("f39c31")][i]
	m.color=Color("db7a4e")
	m.box("stone",Vector3(0,-1.14,-.4),Vector3(5.09,4.26,1.08),.065)
	m.color=INK
	m.box("paint",Vector3(0,.75,.15),Vector3(4.98,.49,.21))
	m.box("paint",Vector3(0,.092,.16),Vector3(4.99,.15,.21))
	m.color=GOLD
	m.box("gold",Vector3(0,1.06,-.17),Vector3(5.04,.15,.97))
	for a in range(-2,3):
		m.cut("gold",Vector3(a,.76,.272),Make.shape("diamond",.24),.045)
	for j in 3:
		m.color=Color("97604b")
		m.box("wood",Vector3(0,.11+j*.57,-1.28-j*1.18),Vector3(5.54+j*.48,1.15,1.35))
	m.color=INK
	for side in [-1.,1.]:
		var v:=Vector3(side*2.88,0,-2.93)
		m.tube("paint",v,v+Vector3.UP*5.28,.094,6)
		m.color=GOLD
		m.ball("gold",v+Vector3.UP*5.29,.2,1.42,6)
		m.color=INK
	if i!=2:
		for j in 7:
			m.color=fabric if j%2==0 else MILK
			var pos:=Vector3((j-3)*.84,4.63,-3.)
			m.box("cloth",Transform3D(Basis(Vector3.RIGHT,.26),pos),Vector3(.86,.082,3.06))
			m.ball("cloth",pos+Vector3(0,-.39,1.43),.42,.62,8)
		m.color=GOLD
		m.tube("gold",Vector3(-2.93,4.28,-1.52),Vector3(2.93,4.28,-1.52),.06)
	else:
		m.color=INK
		m.tube("paint",Vector3(2.9,4.63,-2.93),Vector3(2.67,4.53,-1.87),.048)
		for j in 7:
			var rope:=Vector3((j-3)*.82,4.2+.09*pow(j-3,2.),-2.96)
			m.tube("paint",rope+Vector3(-.45,0,0),rope+Vector3(.45,0,0),.029,6)
			if j<6: m.tube("paint",rope+Vector3(.38,0,0),rope+Vector3(.47,.09*(2*j-5),0),.029,6)
			m.color=fabric if j%2 else Color("e94445")
			m.cut("cloth",Vector3((j-3)*.82,4.2+.09*pow(j-3,2.),-2.96),PackedVector2Array([Vector2(-.41,0),Vector2(.41,0),Vector2(0,-.74)]),.053)
	return m.mesh()

func crowd(i:int):
	var m=Make.new()
	var colors=["ffbd57","f37270","7ce0cb","8192d4","fae6bc","c18ed6","86c95f"]
	for row in 3:
		for j in (5+row):
			var v:=Vector3((j-2.-row*.5)*(.98-.029*row),.68+row*.57,-1.16-row*1.12)
			var kind:=(row*11+j*7+i*4)%5
			m.color=Color(colors[(j*4+i+row*6)%7]).darkened(.075+row*.035)
			m.turned("paint",v,[[.3,0],[.33,.39],[.39,.78],[.27,.99],[0,1.05]],8)
			for side in [-1.,1.]:
				var y:=.87+.105*kind
				m.tube("paint",v+Vector3(side*.19,.73,0),v+Vector3(side*.28,y,0),.126,5,.02 if kind%2 else .086)
				m.ball("paint",v+Vector3(.34*side,.47+.14*sin(i+j),.09),.118,1.11,5)
			m.color=INK
			m.ball("paint",v+Vector3(0,.645,.225),.28,.83,7)
			m.color=MILK
			for side in [-1.,1.]: m.ball("paint",v+Vector3(side*.108,.666,.475),.043,1.8,5)
	return m.mesh()

func frame():
	paint.set_shader_parameter("time",g.clock)
	window.set_shader_parameter("time",g.clock)
	if sea: sea.set_shader_parameter("time",g.clock)
	var p:Vector3=g.cam.position
	var a:Vector3=g.hero.position+Vector3.UP
	for n in sections:
		var eye:=Vector2(p.x,p.z)
		var at:=Vector2(n.position.x,n.position.z)
		var close:=Geometry2D.get_closest_point_to_segment(at,eye,Vector2(a.x,a.z))
		n.visible=at.dot(eye)<148. or close.distance_to(at)>3.52
	arc.visible=p.z> -11.36
	for n in covers:
		var at:=Vector2(n.position.x,n.position.z)
		var near:=Geometry2D.get_closest_point_to_segment(at,Vector2(p.x,p.z),Vector2(a.x,a.z))
		n.visible=at.distance_to(near)>1.32 or (n.position-a).dot(p-a)<0.
	for i in crowds.size(): crowds[i].position.y=.054*sin(g.clock*5.+i)
	if g.state!="fight" and g.state!="dead": portal.position.y=move_toward(portal.position.y,4.1,.095)
