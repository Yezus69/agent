extends Node3D

const M=preload("res://kit/items_make.gd")
const U=Vector3.UP
const R=Vector3.RIGHT
const F=Vector3.FORWARD
const Z=Vector3.ZERO
const GOLD=Color("ffbc48")
const CREAM=Color("fff0c9")
const RED=Color("e23d54")
const INK=Color("24204a")
const MINT=Color("4cd9b6")
const ICONS=["toy_animal/bunny_racer","dice/dice_d796ac8f","toy_castle/castle_blocks","toy_boat/coast_guard_boat","holiday_bits/train_locomotive","holiday_bits/snowman_b","holiday_bits/gingerbread_house_decorated"]
var g
var sky:ShaderMaterial
var sun:DirectionalLight3D
var env:Environment
var r:=RandomNumberGenerator.new()
var tags:=[]
var hoops:=[]
var tokens:=[]
var clock:Label3D
var rotors:=[]
var storm:MultiMeshInstance3D

func setup(game,number:int) -> void:
	g=game
	r.seed=number
	if Lib.dark: return
	var world:=WorldEnvironment.new()
	env=Environment.new()
	world.environment=env
	add_child(world)
	sky=ShaderMaterial.new()
	sky.shader=preload("midnight.gdshader")
	env.sky=Sky.new()
	env.sky.sky_material=sky
	env.background_mode=Environment.BG_SKY
	env.reflected_light_source=Environment.REFLECTION_SOURCE_DISABLED
	env.ssao_enabled=true
	env.ssao_radius=1.3
	env.ssao_intensity=2.0
	env.ssao_power=1.3
	env.tonemap_white=4.0
	env.background_color=Color("251956")
	env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color=Color("cdcafe")
	env.ambient_light_energy=0.65
	env.tonemap_mode=Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure=1.18
	env.glow_enabled=true
	env.glow_intensity=0.72
	env.fog_enabled=true
	env.fog_sky_affect=0.075
	env.fog_light_color=Color("67529a")
	env.fog_density=0.004
	sun=DirectionalLight3D.new()
	add_child(sun)
	sun.rotation_degrees=Vector3(-48,-33,0)
	sun.shadow_enabled=true
	sun.directional_shadow_max_distance=48
	sun.light_color=Color("ffdea9")
	sun.light_energy=1.65
	g.cam.far=90
	winder(g.hero.look._body)
	tray(g.hero)
	storm=MultiMeshInstance3D.new()
	var mm:=MultiMesh.new()
	mm.transform_format=MultiMesh.TRANSFORM_3D
	mm.use_custom_data=true
	var q:=QuadMesh.new()
	q.size=Vector2(.123,.162)
	var mat:=ShaderMaterial.new()
	mat.shader=preload("weather.gdshader")
	q.material=mat
	mm.mesh=q
	mm.instance_count=1200
	for i in 1200:
		mm.set_instance_transform(i,Transform3D.IDENTITY)
		mm.set_instance_custom_data(i,Color(r.randf(),r.randf(),r.randf(),r.randf()))
	storm.multimesh=mm
	storm.custom_aabb=AABB(Vector3.ONE*-20,Vector3.ONE*40)
	storm.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(storm)
	storm.hide()

func light(k:int) -> void:
	if Lib.dark: return
	storm.visible=k==5
	sun.light_energy=0.75 if k<0 else 1.65
	env.ambient_light_energy=0.44 if k<0 else 0.61
	env.ambient_light_color=Color("c5b6e9") if k<0 else Color("cdcafe")
	env.fog_light_color=Color("413973") if k<0 else Color("67529a")
	env.fog_density=0.009 if k<0 else 0.003
	env.sky_rotation=Vector3.ZERO
	sky.set_shader_parameter("mist",Color(["744ab2","b03988","9a386b","335fac","85257b","555da0","ce478e","b62546","363879"][k]))
	sky.set_shader_parameter("gleam",Color(["13c2c6","fea28d","ffb355","2af9f5","f09b72","53ffc8","ffa977","ff8928","7c9bea"][k]))

func node(parent:Node3D,p:Vector3,yaw:=0.0) -> Node3D:
	var n:=Node3D.new()
	parent.add_child(n)
	n.position=p
	n.rotation.y=yaw
	return n

func model(parent:Node3D,id:String,p:Vector3,h:float,yaw:=0.0) -> Node3D:
	var n:=Lib.make(id,h)
	parent.add_child(n)
	n.position=p
	n.rotation.y=yaw
	return n

func label(parent:Node3D,p:Vector3,string:String,size:=0.013) -> Label3D:
	var t:=Label3D.new()
	parent.add_child(t)
	t.position=p
	t.font=Lib.font("fonts/lilitaone-regular")
	t.font_size=56
	t.pixel_size=size
	t.render_priority=2
	t.texture_filter=BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	t.text=string
	t.outline_modulate=INK
	t.outline_size=19
	t.modulate=CREAM
	t.billboard=BaseMaterial3D.BILLBOARD_FIXED_Y
	return t

func gate(parent:Node3D,p:Vector3,theta:float,w) -> void:
	if Lib.dark: return
	var stand:=node(parent,p,theta)
	
	lamp(stand,U*3.7-F*2.4,w.hue.lightened(.28),7,2.7)
	var m:=M.new()
	m.color=GOLD
	m.tube("wood",-U*0.12,U*0.16,2.5,40)
	m.ring("gold",Transform3D(Basis(R,PI/2),U*2.05),2.23,0.24,40)
	m.color=INK
	m.ring("paint",Transform3D(Basis(R,PI/2),U*2.05),2.22,0.265,40)
	m.tube("paint",U*0.15,U*0.34,2.38,40)
	m.color=GOLD
	for i in 28:
		var v:=U*2.05+U.rotated(F,i*TAU/28.)*2.23
		m.ball("glow",v-F*.26,.092,1,6)
	m.ring("gold",U*0.35,2.27,0.052,32)
	m.color=w.hue
	m.tube("paint",U*0.33,U*0.4,2.23,40)
	stand.add_child(m.node())
	model(stand,ICONS[w.kind],U*0.4,2.52,PI+0.36)
	if w.kind==5 or w.kind==3:
		var shell:=M.new()
		shell.color=Color("b0ecff")
		shell.ball("glass",U*1.93,1.79,.88,32)
		shell.color=GOLD
		shell.ring("gold",U*.43,1.01,.11)
		stand.add_child(shell.node())
	tags.append(label(stand,U*5.47,"",0.012))
	var tube:=M.new()
	tube.color=w.hue
	tube.ring("glow",Transform3D(Basis(R,PI/2),U*2.0),1.93,0.10,40)
	var hoop:=tube.node()
	stand.add_child(hoop)
	hoops.append(hoop)

func update_shop() -> void:
	if Lib.dark: return
	for w in g.toys:
		var i:int=w.index
		var open:bool=g.stars>=g.PRICE[i]
		tags[i].text= g.NAMES[w.kind]+"   "+str(w.got.size())+"/5"+"\n"+"Song   %d  %d  %d" % w.chime.code if open else "Need %d" % g.PRICE[i]
		hoops[i].visible=open
		tags[i].modulate=CREAM if open else Color("df96ae")
	clock.text="%d / %d" % [g.stars,g.need]

func present(box:Node3D,i:int) -> void:
	if Lib.dark:return
	model(box,"holiday_bits/present_a_"+["red","green","yellow","blue"][i],-U*0.46,1.05)

func shop(parent:Node3D) -> void:
	if Lib.dark:return
	preload("emporium.gd").new().build(self,parent)

func arena(at:Vector3) -> void:
	if Lib.dark:return
	var root:=node(self,at)
	scenery(root,7,false)
	var m:=M.new()
	m.color=Color("652338")
	m.tube("wood",-U*2.4,-U*.18,17.13,88)
	m.color=GOLD
	m.ring("gold",-U*.19,17,.34,88)
	m.color=INK
	m.tube("cloth",-U*.24,Z,16.94,80)
	m.color=CREAM
	m.ring("paint",Z,15.85,.052,88)
	m.ring("paint",Z,12.63,.06,80)
	m.color=Color("915234")
	m.cut("wood",Transform3D(Basis(R,PI/2),Z),M.gear(8.5,22),.018)
	m.color=GOLD
	m.ring("gold",Z,7.1,.12,64)
	m.tube("paint",Z,U*.032,5.5,64)
	m.color=RED
	m.cut("paint",Transform3D(Basis(R,PI/2),U*.032),M.star(5.3,.62,12),.04)
	for j in 60:
		m.base=Transform3D(Basis(U,j*TAU/60),Z)
		if j%5==0:
			m.color=GOLD
			m.box("glow",F*14.2,Vector3(.36,.094,2.2))
			m.color=CREAM
			m.cut("glow",Transform3D(Basis(R,-PI/2),F*11.71),M.star(.62),.1)
			var p:=F*21.8
			m.color=RED
			m.tube("wood",p-U*18,p+U*4.22,1.42,16)
			m.color=GOLD
			for y in [-.65,2.7,4.22]:m.ring("gold",p+U*y,1.44,.28,18)
			m.color=CREAM
			m.ball("glow",p+U*5,1.22,1,14)
			if j%10==0:model(root,"holiday_bits/bell_decorated",m.base*(p+U*6),3.55,j*TAU/60+PI)
		else:
			m.color=GOLD
			m.box("paint",F*14.83,Vector3(.16,.065,1.01))
	root.add_child(m.node())
	m=M.new()
	m.color=GOLD
	m.tube("gold",Z,U*.45,.83,24)
	m.color=RED
	m.box("paint",U*.26-F*8.53,Vector3(.59,.38,13.2),.15)
	m.color=Color("ff6034")
	m.tube("glow",U*.44-F*2,U*.44-F*15.35,.104,8)
	m.cut("glow",Transform3D(Basis(R,PI*.5),U*.39-F*14.95),M.arrow(.97),.44)
	g.hand.add_child(m.node())
	lamp(root,U*6,Color("ffb37c"),18,2.1)
	winder(g.boss,3.8)

func token(t:Node3D,type:String) -> void:
	if Lib.dark:return
	var m:=M.new()
	m.color={"ruby":RED,"gold":GOLD,"star":GOLD}[type]
	if type=="star": m.cut("glow",Z,M.star(1.0),0.35)
	else:
		m.cut("gold" if type=="gold" else "shiny",Z,M.circle(0.4 if type=="gold" else 0.62),0.17)
		if type=="ruby":
			m.color=Color("ed163d")
			m.ball("gem",Z,.65,1.0,14)
			m.color=GOLD
			m.ring("gold",U*-.035,.72,.06,20)
			m.color=CREAM
			m.cut("glow",Z,M.star(.38),1.27)
		else:
			m.color=CREAM
			m.cut("glow",Z,M.star(0.25),0.21)
	var n:=m.node()
	t.add_child(n)
	n.position=U*(1.3 if type=="star" else 0.85)
	n.set_meta("ruby",type=="ruby")
	tokens.append(n)

func pad(t:Node3D,i:int,color:Color) -> void:
	if Lib.dark:return
	model(t,"holiday_bits/bell_decorated",Z,1.6)
	label(t,U*2.25,str(i+1))

func moon(w) -> void:
	if Lib.dark:return
	var skin:=SphereMesh.new()
	skin.radius=w.radius
	skin.height=2*w.radius
	skin.radial_segments=80
	skin.rings=56
	var primary:Color=Color(["64c952","347c9a","3ba890","38b5db","5a8e96","b2dcf8","ec9cbb"][w.kind])
	skin.material=finish(1,primary,Color(["1b8059","6950cf","b7d84f","2071c9","498d65","3c89dd","ffbd7a"][w.kind]),w.radius)
	var mesh:=MeshInstance3D.new()
	mesh.mesh=skin
	w.planet.add_child(mesh)
	var path:=M.new()
	var dirs:=[U]
	for t in w.studs:dirs.append(t.position.normalized())
	dirs.append(U)
	for j in dirs.size()-1:
		var u:Vector3=dirs[j]
		var v:Vector3=dirs[j+1]
		var across:=u.cross(v).normalized()
		var len_:float=u.angle_to(v)*w.radius
		var steps:=ceili(len_/.64)
		for i in steps:
			var p:=u.slerp(v,float(i)/steps)
			var q:=u.slerp(v,(i+.54)/steps)
			path.color=CREAM
			path.tube("paint",p*(w.radius+.028),q*(w.radius+.028),.067,5)
		for sign_ in [-1,1]:
			var l:Vector3=u.slerp(v,r.randf_range(.2,.8))
			var loc:Vector3=(l+across*sign_*r.randf_range(.36,.65)).normalized()
			var h:=r.randf_range(1.7,3.4)
			var base:=node(w.planet,loc*(w.radius-.09))
			base.basis=Basis(Quaternion(U,loc))
			var yaw:float=r.randf_range(-1,1)
			if j%3==0 and sign_==1:
				model(base,ICONS[w.kind],Z,h,yaw)
			else:
				sprout(base,w.kind,j,h,yaw)
			for i in 3:
				var p:Vector3=(loc+l*.26+Vector3(r.randf_range(-.08,.08),0,r.randf_range(-.1,.1))).normalized()
				path.base=Transform3D(Basis(Quaternion(U,p)),p*w.radius)
				path.color=[GOLD,CREAM,RED][i]
				path.cut("paint",Transform3D(Basis(R,PI*.5),Z),M.star(.21,.66),.061,.01)
			path.base=Transform3D.IDENTITY
	w.planet.add_child(path.node())
	scenery(w.planet,w.kind,true)

func table(w) -> void:
	if not Lib.dark:preload("theatre.gd").new().build(self,w)

func prize(h) -> void:
	if Lib.dark:return
	var s:=model(h,"mini_game_variety/star",U*2.1,1.1)
	var tw:=s.create_tween()
	tw.tween_property(s,"rotation:y",TAU,0.95)
	tw.tween_property(s,"scale",Vector3.ONE*0.001,0.35)
	tw.tween_callback(s.queue_free)

func _process(_d:float) -> void:
	if Lib.dark:return
	if storm.visible:storm.position=g.hero.position
	for n in tokens:
		if n.is_visible_in_tree():
			n.rotation.y=0.55*sin(g.clock*3) if n.get_meta("ruby") else g.clock*2.7
	for n in rotors:
		if n.is_visible_in_tree(): n.rotation.z=g.clock*1.5
	if g.active and g.active.orbit:
		env.sky_rotation=g.active.planet.basis.get_euler()

func lamp(parent:Node3D,p:Vector3,tint:Color,reach:float,power:float) -> void:
	var n:=OmniLight3D.new()
	parent.add_child(n)
	n.position=p
	n.light_color=tint
	n.light_energy=power
	n.omni_range=reach
	n.omni_attenuation=1.25

func finish(mode:int,dye:Color,edge:Color,size:=1.0) -> Material:
	var mat:=ShaderMaterial.new()
	mat.shader=preload("finish.gdshader")
	mat.set_shader_parameter("mode",mode)
	mat.set_shader_parameter("dye",dye)
	mat.set_shader_parameter("edge",edge)
	mat.set_shader_parameter("size",size)
	return mat

func surface(parent:Node3D,p:Vector3,size:Vector2,mat:Material) -> void:
	var mesh:=PlaneMesh.new()
	mesh.size=size
	mesh.material=mat
	var n:=MeshInstance3D.new()
	n.mesh=mesh
	n.position=p
	parent.add_child(n)

func sprout(parent:Node3D,k:int,i:int,h:float,yaw:float):
	var n:=node(parent,Z,yaw)
	match k:
		0:
			var stem:=M.new()
			stem.color=Color("4c9459")
			stem.tube("wood",Z,U*h,.068,7)
			stem.color=GOLD
			stem.ball("gold",U*h,.24)
			n.add_child(stem.node())
			var rotor:=M.new()
			for j in 6:
				rotor.color=[RED,CREAM,Color("ff7744")][(i+j)%3]
				rotor.base=Transform3D(Basis(F,j*PI/3.),Z)
				rotor.ball("paint",U*.54,.26,1.9,8)
			var flower:=rotor.node()
			n.add_child(flower)
			flower.position=U*h
			rotors.append(flower)
		1:
			var pawn:=M.new()
			pawn.color=[RED,MINT,GOLD,CREAM][i%4]
			pawn.turned("paint",Z,[[0,0],[.52,0],[.54,.18],[.38,.26],[.2,.88],[.22,1.1]])
			pawn.ball("shiny",U*1.28,.38)
			pawn.color=GOLD
			pawn.ring("gold",U*.89,.23,.056)
			n.add_child(pawn.node())
			n.scale*=h/1.66
		2:
			turret(n,Z,h,i)
		3:
			if i%3==0:model(n,"lighthouse/low_poly_lighthouse_c8699147",Z,h*1.8)
			else:model(n,"toy_boat/coast_guard_boat",Z,h*.72)
		4:
			model(n,"pine_tree/low_poly_pine_107e3eab",Z,h*1.42)
		5:
			if i%2==1:model(n,"holiday_bits/snowman_b",Z,h)
			else:model(n,"holiday_bits/christmas_tree",Z,h*1.55)
		6:
			model(n,["holiday_bits/candycane_small","candy/spiral_lollipop_4130b2aa"][i%2],Z,h,PI)

func turret(parent:Node3D,p:Vector3,h:float,i:int):
	var m:=M.new()
	m.color=CREAM
	m.tube("wood",Z,U*2.4,.78,14)
	m.color=[RED,MINT,Color("457dcf")][i%3]
	m.tube("paint",U*2.4,U*3.85,1.05,14,.05)
	m.ring("paint",U*.15,.76,.1,16)
	m.color=INK
	for j in 4:
		m.base=Transform3D(Basis(U,j*PI/2.),Z)
		m.box("paint",U*1.63+F*.77,Vector3(.29,.61,.05))
	m.color=GOLD
	m.ball("gold",U*3.85,.15)
	var n:=m.node()
	parent.add_child(n)
	n.position=p
	n.scale*=h/4

func scenery(parent:Node3D,k:int,spherical:bool,steps:=[]) -> void:
	var base:=node(parent,Z)
	for i in (13 if spherical else 19):
		var v:=F.rotated(U,i*2.4)
		v.y=r.randf_range(-.25,.58) if not spherical else -0.9+1.8*i/12.0
		var p:=v.normalized()*r.randf_range(53,72)
		if not spherical:p.z-=24
		var rad:=r.randf_range(2.8,8.7)
		if not spherical:
			for step in steps:
				if step.p.distance_to(p)<rad*2+16:p.y-=rad*2+27
		var m:=M.new()
		m.color=[Color("fc958e"),Color("7168ce"),Color("69d4d2"),Color("f3b155")][(k+i)%4]
		m.ball("paint",Z,rad,1,22)
		if i%3!=0:
			m.color=CREAM
			m.ring("paint",Z,rad*1.58,rad*.095,40)
			m.color=GOLD
			m.ring("glow",Z,rad*1.8,rad*.018,40)
		var n:=m.node()
		base.add_child(n)
		n.position=p
		n.rotation=Vector3(.2,0,r.randf_range(-1.0,1.0))
		n.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		if i%3==0:
			var id:="rocket/low_poly_rocket_cb7bd0af" if i%2 else "holiday_bits/gingerbread_house"
			model(n,id,U*rad*.94,rad*1.2,1.0)

func block(b:Node3D,tint:Color,i:int):
	if Lib.dark:return
	var m:=M.new()
	m.color=tint
	m.box("wood",Z,Vector3.ONE*1.5,.09)
	for j in 4:
		m.base=Transform3D(Basis(U,j*PI/2),Z)
		m.color=CREAM
		m.box("paint",F*.74,Vector3(1.26,1.26,.04))
		m.color=tint
		m.cut("paint",F*.785,M.star(.54,.6,4+i),.06)
	b.add_child(m.node())

func train(cart:Node3D,side:float):
	if Lib.dark:return
	var m:=M.new()
	m.color=RED
	m.box("wood",U*.85,Vector3(6.6,.81,4.4),.12)
	m.color=GOLD
	m.box("paint",U*1.26,Vector3(6.6,.12,4.4))
	m.color=Color("a85130")
	for i in range(-4,5):
		m.box("wood",R*i*.69+U*1.32,Vector3(.65,.05,3.94),.019)
	m.color=CREAM
	m.cut("paint",Transform3D(Basis(R,PI/2),U*1.35),M.star(1.26,.62),.036)
	for j in [-1,1]:
		m.color=RED
		m.box("paint",F*2.12*j+U*1.29,Vector3(6.6,.16,.23))
		m.color=GOLD
		for i in range(-4,5):
			m.ball("gold",F*2.12*j+R*i*.71+U*1.38,.067,.5,6)
	m.color=INK
	for x in [-2.4,2.4]:
		m.tube("paint",R*x+U*.56+F*2.21,R*x+U*.56-F*2.21,.56)
		m.color=GOLD
		m.tube("gold",R*x+U*.56+F*2.28,R*x+U*.56-F*2.28,.25)
		m.color=INK
	m.color=GOLD
	m.box("wood",R*3.8*side+U*.74,Vector3(2,.28,.22))
	var wagon:=m.node()
	wagon.add_to_group("keep_opaque")
	cart.add_child(wagon)
	model(cart,"holiday_bits/train_locomotive",R*7.1*side,4.75,-PI*.5*side)

func winder(parent:Node3D,sz:=1.0):
	if Lib.dark:return
	var m:=M.new()
	m.color=GOLD
	m.tube("gold",U*.84-F*.19,U*.84-F*.58,.055)
	for j in [-1,1]:m.ring("gold",Transform3D(Basis(R,PI*.5),U*.84-F*.56+R*j*.14),.135,.047,14)
	var n:=m.node()
	parent.add_child(n)
	n.scale*=sz


func tail(parent:Node3D):
	var m:=M.new()
	m.color=GOLD
	m.tube("gold",U*1.25,U*1.25-F*1.54,.125)
	m.color=Color("ffb73b")
	m.ring("glow",Transform3D(Basis(R,PI/2),U*1.26-F*1.55),.42,.118)
	parent.add_child(m.node())

func local_train(engine:Node3D):
	if Lib.dark:return
	model(engine,"holiday_bits/train_locomotive",Z,1.85)
	lamp(engine,F*1.7+U*.65,Color("ff9b55"),4,3.2)
	var m:=M.new()
	m.color=CREAM
	m.ball("glow",F*1.18+U*.83,.128,1,9)
	m.color=RED
	m.ring("glow",F*.08+U*.09,1.42,.034,20)
	engine.add_child(m.node())

func tray(hero:Node3D):
	var m:=M.new()
	m.color=RED
	m.tube("paint",U*1.455,U*1.55,.245,14)
	m.color=GOLD
	m.tube("gold",U*1.54,U*1.596,.54,24)
	m.color=CREAM
	m.ring("glow",U*1.565,.546,.015)
	var n:=m.node()
	hero.look.add_child(n)
	n.hide()
	hero.picked.connect(func(_item):n.show())
	hero.let_go.connect(func(_item,_how):n.hide())
