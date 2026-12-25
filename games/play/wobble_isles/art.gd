extends Node3D

const Loom=preload("res://play/wobble_isles/loom.gd")
const U=Vector3.UP
const X=Vector3.RIGHT
const F=Vector3.FORWARD
const cream=Color("fff3b0")
const lemon=Color("ffc534")
const gold=Color("ef862b")
const red=Color("ed4251")
const leaf=Color("a2dd41")
const teal=Color("1faea5")
const ink=Color("37233c")
const blue=Color("3563a7")
const wood=Color("a5583d")
const pink=Color("ff44a2")
const ivory=Color("fff5da")
const SKY=[["238de6","ffe7ad","95d6ff"],["9657da","ffc791","ffb692"],["234597","97ebf2","92bbf8"]]
var game
var h
var s
var colors:Dictionary
var r:=RandomNumberGenerator.new()
var sun:=DirectionalLight3D.new()
var env:=Environment.new()
var clouds:Node3D
var channels:={}
var hud
var yard := []
var chimes := []
var sprites := {}
var skin
var board
var carry
var shadow
var tail
var feet:=[]
var mitts:=[]
var sleeves:=[]
var cogs:=[]
var pops:=[]
var gate_art:=[]
var air := []
var motes:=[]
var drapes:=[]
var hue:=0
var windmills:=[]
var crown_bell
var pads:=[]
var chains:=[]
var returned:=[]
var horizon:StandardMaterial3D

func make(g,seed_r):
	game=g
	h=g.hero
	r.seed=seed_r.state
	hue=g.look
	colors=Loom.materials()
	sky()
	if hue==1:
		sun.light_color=Color("ffddc1")
		env.ambient_light_color=Color("fff2f5")
		sun.light_energy=1.22
		env.ambient_light_energy=0.47
		for mat in colors.values():
			mat.diffuse_mode=BaseMaterial3D.DIFFUSE_TOON
	if hue==2:
		sun.light_color=Color("ffeddf")
		env.ambient_light_color=Color("c1ccff")
		env.ambient_light_energy=0.66
		env.glow_enabled=true
		env.glow_intensity=0.46
		env.glow_bloom=0.13
		colors.shine.emission_enabled=true
		colors.shine.emission=Color("d08056")
		colors.shine.emission_energy_multiplier=0.29
		colors.check.texture_filter=BaseMaterial3D.TEXTURE_FILTER_NEAREST_WITH_MIPMAPS
	voice()
	mouse()
	hud=preload("res://play/wobble_isles/signs.gd").new()
	add_child(hud)
	hud.make(g)

func visit():
	s=game.isle
	if not yard.has(s):
		yard.append(s)
		for p in s.ground:
			if p.kind=="flume": continue
			if p.kind=="bridge": bridge(p)
			else: island(p)
		if s.level:
			flume()
			actors()
			district()
		else:
			house()
			locks()
	if game.clock>0.5: sound("door")
	sky_color()
	hud.update_text()
	draw_game()

func sky():
	var scene:=WorldEnvironment.new()
	scene.environment=env
	add_child(scene)
	env.background_mode=Environment.BG_SKY
	env.sky=Sky.new()
	var mat:=ProceduralSkyMaterial.new()
	mat.sky_curve=0.21
	mat.sun_angle_max=9
	env.sky.sky_material=mat
	env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color=Color("f4e0ff")
	env.ambient_light_energy=0.54
	env.reflected_light_source=Environment.REFLECTION_SOURCE_DISABLED
	env.tonemap_mode=Environment.TONE_MAPPER_LINEAR
	env.fog_enabled=true
	env.fog_mode=Environment.FOG_MODE_DEPTH
	env.fog_depth_begin=9
	env.fog_depth_end=125
	env.fog_depth_curve=0.85
	env.fog_density=0.9
	env.fog_sky_affect=0.0
	sun.shadow_enabled=true
	sun.shadow_bias=0.04
	sun.directional_shadow_mode=DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	sun.directional_shadow_max_distance=46
	sun.light_energy=1.03
	sun.light_color=Color("fff4dc")
	sun.rotation_degrees=Vector3(-48, -33 if hue!=2 else 40,0)
	add_child(sun)
	clouds=Node3D.new()
	add_child(clouds)
	horizon=colors.ink.duplicate()
	horizon.disable_fog=true
	horizon.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
	var m:=Loom.new({"ink":horizon})
	for i in 25:
		var p:=X.rotated(U,i*2.4)*r.randf_range(130,176)
		p.y=r.randf_range(-54.0,-21.0)
		var height:=r.randf_range(22,77)
		var rad:=r.randf_range(8,24)
		m.drum(Color("839aff"),p-U*180,rad*1.45,rad,180,9)
		m.drum(Color("b2ceef"),p,rad,rad*0.7,height*0.68,9)
		m.drum(Color("c9dcf4"),p+U*height*0.68,rad*0.7,rad*0.42,height*0.24,9)
		m.drum(ivory,p+U*height*0.92,rad*0.42,0.12,height*0.08,9)
	for i in 52:
		var p:=X.rotated(U,i*2.4)*r.randf_range(34,94)
		p.y=r.randf_range(-21,-13) if i%3 else r.randf_range(9,27)
		bill( clouds,"puff",p,r.randf_range(11,25)).cast_shadow=0
	m.hang(clouds).cast_shadow=0

func sky_color():
	var pal=SKY[(hue+maxi(s.level-1,0))%3]
	var sky_mat=env.sky.sky_material
	sky_mat.sky_top_color=Color(pal[0])
	sky_mat.sky_horizon_color=Color(pal[1])
	sky_mat.ground_horizon_color=Color(pal[1])
	sky_mat.ground_bottom_color=Color(pal[2])
	env.fog_light_color=Color(pal[2])
	horizon.albedo_color=Color(pal[2]).lerp(Color.WHITE,0.4)
	env.fog_light_energy=1.0

func bill(parent,key:String,p:Vector3,height:float):
	if not sprites.has(key):
		var mat:=StandardMaterial3D.new()
		mat.albedo_texture=load("res://play/wobble_isles/"+key+".res")
		mat.billboard_mode=BaseMaterial3D.BILLBOARD_FIXED_Y
		mat.billboard_keep_scale=true
		mat.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
		mat.cull_mode=BaseMaterial3D.CULL_DISABLED
		mat.transparency=BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
		mat.alpha_scissor_threshold=0.48
		var q:=QuadMesh.new()
		q.size=Vector2(mat.albedo_texture.get_width()/float(mat.albedo_texture.get_height()),1)
		q.material=mat
		sprites[key]=q
	var item:=MeshInstance3D.new()
	item.mesh=sprites[key]
	item.scale=Vector3.ONE*height
	item.position=p+U*height*0.48
	parent.add_child(item)
	return item

func model(parent,key,at,height,angle:=0.0):
	var node:=Lib.make(key,height)
	parent.add_child(node)
	node.position=at
	node.rotation.y=angle
	return node

func island(p):
	var m:=Loom.new(colors)
	var a:float=p.radius
	var k:String=p.kind
	var n:=24 if a>5 else 16
	var top:Color=[Color("94e551"),Color("a8ef46"),Color("ffdb70"),Color("ffa4b7")][s.level]
	var rock:Color=[Color("b4493b"),Color("c56341"),Color("c55b53"),Color("8265b7")][s.level]
	var rim:Color=[teal,Color("228a65"),Color("bf6735"),Color("993d7c")][s.level]
	var tex:="grass"
	var detail:=0.33
	if k in ["drum","lift","arena","cage","clock","tilt"]:
		top= {"arena":Color("ffcc86"),"drum":Color("ff8256"),"lift":Color("7bf4f2"),"clock":Color("d499ff"),"tilt":Color("ffcd61"),"cage":Color("95b9f0")}[k]
		rim={"arena":red,"drum":red,"lift":blue,"clock":Color("9544bf"),"tilt":gold,"cage":blue}[k]
		tex="check" if k!="arena" else "plank"
		rock=ink.lerp(rim,0.55)
		detail=0.22
	elif k=="sand":
		top=Color("ffb557")
		tex="wave"
	if s.level==0:
		tex="plank"
		top=Color("f5c681")
		m.drum(red,U*0.016,5.55,5.5,0.01,32,"patch",true,1.34)
		for i in 3: m.ring(cream if i!=1 else ink,U*0.035,5.56-i*0.19,0.1,32)
	m.drum(rock.darkened(0.35),-U*5.6,0.12,a*0.55,2.1,n,"cobble",false)
	m.drum(rock,-U*3.5,a*0.55,a*0.94,2.35,n,"cobble",false)
	m.drum(ink.lerp(rock,0.46),-U*1.15,a*0.94,a*0.99,0.28,n)
	m.drum(lemon,-U*0.87,a*0.99,a+0.08,0.16,n)
	m.drum(rim,-U*0.71,a+0.08,a+0.04,0.52,n,"check",false)
	m.drum(top,-U*0.19,a+0.04,a,0.19,n,tex,true,a*detail)
	m.ring(cream,U*0.018,a,0.11,n)
	if tex=="grass":
		for j in n:
			var angle:=j*TAU/n
			var dir:=X.rotated(U,angle)
			var x:=dir*(a-0.34)
			if r.randf()<0.58:
				m.oval(top.darkened(0.15),x-U*0.20,Vector3(0.56,0.28,0.38),6)
			if j%4==0:
				bill(p,"flowers",x,r.randf_range(0.43,0.88))
	elif k!="sand":
		for j in n:
			var v:=X.rotated(U,TAU*j/n)
			m.box(cream if j%2 else rim,v*(a-0.48)+U*0.015,Vector3(0.54,0.04,a*PI/n*1.65),"ink",Basis(U,TAU*j/n))
		m.ring(rim,U*0.038,a-0.81,0.1,n)
		m.ring(cream,U*0.018,a*0.32,0.12,n)
		if k=="drum":
			for j in 6:
				m.base=Transform3D(Basis(U,TAU*j/6),Vector3.ZERO)
				m.beam(cream,U*0.025+X*0.45,U*0.025+X*(a-0.82),0.16,0.025)
			m.base=Transform3D.IDENTITY
		if k=="lift":
			m.drum(blue,-U*2.4,a*0.7,a,1.52,8,"wave")
			for j in 4:
				m.box(blue,X.rotated(U,j*PI/2)*1.3+U*0.04,Vector3(1.45,0.04,0.35),"ink",Basis(U,PI*j/2))
	if k=="wind" or k=="sand":
		for j in 4:
			var drift:=Loom.new(colors)
			var v:=Vector3(r.randf_range(-1,1),0.1+j*0.29,r.randf_range(-1,1))
			drift.beam(ivory,Vector3.ZERO,p.breeze.normalized()*1.8,0.055)
			air.append([p,drift.hang(p,v),v])
	if k=="tilt":
		m.drum(gold,-U*4.35,0.06,a*1.25,3.55,4,"check")
		m.drum(ink,-U*4.9,0.48,0.71,0.6)
	if k=="clock":
		m.box(ink,U*0.04+F*0.46,Vector3(0.21,0.07,1.14))
		m.box(ink,U*0.04+X*0.67,Vector3(1.5,0.07,0.2))
		var edge:=Loom.new(colors)
		edge.ring(Color("f39afe"),Vector3.ZERO,a-0.1,0.16,n,"shine")
		edge.hang(s.root,p.rest-U*0.12)
	if p.fire:
		m.drum(ink,Vector3.ZERO,0.46,0.41,0.53)
		m.drum(lemon,U*0.53,0.53,0.35,0.21)
		var fire:=Loom.new(colors)
		for j in range(-floori(a*2),floori(a*2)+1):
			if j==0: continue
			var v:=Vector3(0,0.48,j*0.46)
			fire.oval(Color("ff440b"),v,Vector3(0.29,0.38,0.27),7,"shine")
			fire.oval(Color("ffea21"),v+U*0.14,Vector3(0.26,0.35,0.23),7,"shine")
		p.fire_arm=fire.hang(s.root,p.rest)
	p.art=m.hang(p)
	if p.linked: trellis(p)

func trellis(p):
	var delta:Vector3=p.linked.rest-p.rest
	var m:=Loom.new(colors)
	var v:=delta.normalized().cross(U).normalized()
	for j in [-1,1]:
		var d:Vector3=v*1.52*j
		for t in [Vector3.ZERO,delta]:
			m.beam(wood,d+t,d+t+U*2.98,0.22)
		m.beam(red,d+U*2.92,d+delta+U*2.92,0.23)
	for i in 7:
		var d:=v*0.51*(i-3)+U*2.85
		m.beam(cream,d,delta+d,0.085)
	for i in 18:
		var d:=delta*i/17+U*2.85
		m.beam(gold,d-v*1.56,d+v*1.56,0.11)
	var overhead:=m.hang(p)
	motes.append([s,p,overhead])

func bridge(p):
	var span:float=p.span/p.planks.size()
	for i in p.planks.size():
		var m:=Loom.new(colors)
		m.box(Color("e9af76") if i%2 else Color("d3895c"),U*-0.14,Vector3(p.width*2,0.28,span-0.055),"plank")
		for k in [-1,1]:
			m.drum(ink,X*(p.width-0.24)*k,0.1,0.07,0.035,6)
		var part:=m.hang(p,p.way*(span*(i+0.5)-p.span*0.5))
		part.rotation.y=atan2(p.way.x,p.way.z)
		pads.append([p,part,i])
	var ropes:=Loom.new(colors)
	for k in [-1,1]:
		var a:Vector3=p.way.cross(U)*p.width*k*0.93-p.way*p.span*0.5
		var b:Vector3=a+p.way*p.span
		ropes.beam(cream,a-U*0.27,b-U*0.27,0.13)
		for v in [a,b]:
			ropes.beam(wood,v-U*0.6,v+U*0.99,0.3)
			ropes.box(lemon,v+U,Vector3(0.36,0.2,0.36))
	ropes.hang(p)

func flume():
	var m:=Loom.new(colors)
	for p in s.course:
		var q:Vector3=p.rest+Vector3(p.next_x,-p.depth,-p.span)
		var b:Vector3=X*p.width
		m.quad(Color("67deed"),p.rest-b,q-b,q+b,p.rest+b,"wave",1.6,1.6)
		for j in [-1,1]:
			var v:Vector3=b*j
			m.quad(red,p.rest+v,q+v,q+v-U*0.88,p.rest+v-U*0.88,"check",3)
			m.quad(cream,p.rest+v+U*0.02,q+v+U*0.02,q+v-X*j*0.53+U*0.02,p.rest+v-X*j*0.53+U*0.02,"check",4)
	for base in [s.course.front().rest,s.finish.rest]:
		for i in [-1,1]:
			var a:Vector3=base+X*4.2*i
			m.beam(wood,a-U*1.5,a+U*4.9,0.37)
			m.oval(lemon,a+U*4.95,Vector3.ONE*0.33)
		m.box(red,base+U*4.2,Vector3(8.4,1,0.15),"check",Basis.IDENTITY,4)
	m.hang(s.root)


func house():
	var m:=Loom.new(colors)
	for i in [-1,0,1]:
		var high:=9.4 if i==0 else 6.2
		var w:=3.55
		var shift:=Vector3(i*6.85,0,-9+absi(i))
		m.base=Transform3D(Basis(Vector3.BACK,i*0.077),shift)
		m.box(Color("ffeca6"),U*high*0.5-U*0.32,Vector3(w*2,high+0.76,3.6),"patch",Basis.IDENTITY,2.0)
		for k in [-1,1]:
			var a:Vector3=X*w*k+Vector3.BACK*1.92
			m.beam(wood,a-U,a+U*high,0.46)
			var b:Vector3=X*k*1.37+Vector3.BACK*1.94+U*(high-1.66)
			m.box(wood,b,Vector3(1.65,2.08,0.3))
			m.box(blue,b-F*0.16,Vector3(1.28,1.69,0.1))
			m.box(cream,b-F*0.28,Vector3(0.11,1.86,0.08))
			m.box(cream,b-F*0.28,Vector3(1.36,0.11,0.08))
			var tip:=Vector3(-0.51,high+2.73,0)
			var brim:=Vector3(k*(w+0.68),high-0.36,0)
			m.beam(teal if i else red,brim,tip,5.32,0.42,"check")
			m.beam(gold,brim-F*2.75,tip-F*2.75,0.39)
			m.beam(lemon,brim-F*2.91,tip-F*2.91,0.14)
		m.beam(wood,Vector3(-w,high-0.18,1.84),Vector3(w,high-0.18,1.84),0.47)
		m.oval(lemon,Vector3(-0.51,high+2.8,0),Vector3.ONE*0.67)
		m.tri(wood,Vector3(-w,high,1.99),Vector3(-0.51,high+2.72,1.99),Vector3(w,high,1.99),"plank")
	m.base=Transform3D.IDENTITY
	var door:Vector3=game.portals[2].position
	var picture:Vector3=game.portals[0].position
	var gong:Vector3=game.bell.position
	for point in [door,picture]:
		var painting:bool=point==picture
		var wid:=1.87 if painting else 1.35
		var tall:=3.76
		m.box(wood,point+U*tall/2+F*0.22,Vector3(2*wid+0.65,tall+0.34,0.68),"plank")
		m.box(lemon,point+U*tall/2-F*0.21,Vector3(2*wid+0.26,tall+0.18,0.19))
		m.box(red if not painting else ivory,point+U*tall/2-F*0.35,Vector3(2*wid-0.08,tall-0.15,0.18),"scene" if painting else "plank")
		if not painting:
			m.box(ink,point+U*tall/2-F*0.48,Vector3(0.065,tall,0.072))
			for j in [-1,1]: m.oval(lemon,point-F*0.56+U*1.6+X*0.37*j,Vector3.ONE*0.21)
		for j in [-1,1]:
			for v in [0.08,3.78]:
				m.oval(cream,point+U*v-F*0.41+X*wid*j,Vector3.ONE*0.19)
	for k in [-1,1]:
		m.beam(wood,gong+X*1.48*k,gong+X*1.48*k+U*4.75,0.36)
		m.drum(teal,gong+X*1.48*k,0.49,0.33,0.75,8,"check")
	m.box(teal,gong+U*4.4,Vector3(3.69,0.57,0.77),"check")
	crown_bell=model(s.root,"holiday_bits/bell",gong+U*1.62,2.7)
	m.oval(gold,gong+U*1.56,Vector3.ONE*0.43)
	m.drum(teal,gong,1.48,1.36,0.09,24,"check")
	var well:Vector3=game.portals[1].position
	model(s.root,"medieval_hexagon/building_well_blue",well,4.3,0.85)
	for i in 18:
		var v:=X.rotated(U,i*TAU/18)
		var q:=v*11.6
		if q.z> -4.0 and q.z<5.9:
			s.trees.append(bill(s.root,"tree"+str((i+hue)%3),q,5.7+(i%3)))
			bill(s.root,"flowers",q*0.89,1.5)
		if q.z> -3.6:
			m.beam(wood,q,q+U*1.06,0.26)
			m.oval(lemon,q+U*1.06,Vector3.ONE*0.23)
			m.beam(wood,q+U*0.7,q.rotated(U,TAU/18)+U*0.7,0.15)
	for j in 2:
		var a:Vector3=Vector3(8.57*(-1 if j else 1),5.9,-4)
		for t in 9:
			var p:=a.lerp(gong+U*5.85,(t+1)/10.0)-U*sin((t+1)/10.0*PI)*1.25
			var b:=a.lerp(gong+U*5.85,(t+2)/10.0)-U*sin((t+2)/10.0*PI)*1.25
			m.tri([teal,red,lemon][t%3],p,b,(p+b)*0.5-U*0.82)
			m.beam(ink,p,b,0.05)
	m.hang(s.root)

func actors():
	for here in s.trees_at:
		s.trees.append(bill(s.root,"tree"+str((s.level+hue-1)%3),here,r.randf_range(3.8,6.5)))
		bill(s.root,"flowers",here+X*0.32,0.92)
	var m:=Loom.new(colors)
	var mom=model(s.mother,"mini_game_variety/duck",Vector3.ZERO,2.18,PI*0.95)
	Lib.play(mom,"wave")
	var chick=model(s.chick,"mini_game_variety/duck",Vector3.ZERO,1.03,PI)
	Lib.play(chick,"dance")
	for target in [s.mother,s.chick]:
		var pos:Vector3=target.position
		m.drum(wood,pos,1.0,1.23,0.24,14,"plank",false)
		m.drum(lemon,pos+U*0.24,1.23,0.88,0.18,14,"check",false)
		m.ring(cream,pos+U*0.417,1.11,0.22,14)
	var back=model(s.mother,"mini_game_variety/duck",Vector3(0.89,0.26,0.29),0.77,PI)
	Lib.play(back,"cheer")
	returned.append([s,back])
	var q:Vector3=s.gun.position
	var tube:=Loom.new(colors)
	tube.drum(ink,Vector3.ZERO,0.62,0.71,1.85)
	tube.drum(teal,U*0.17,0.69,0.73,1.25,12,"check")
	tube.drum(lemon,U*1.53,0.81,0.81,0.32)
	tube.drum(ink,U*1.86,0.61,0.61,0.03)
	var barrel:=tube.hang(s.gun,U*0.65)
	barrel.rotation.x=-0.78
	s.gun.rotation.y=atan2(q.x,q.z)
	m.drum(wood,q,1.1,0.88,0.85,10,"plank")
	if s.shell:
		shell(s.shell)
	model(s.peak,"holiday_bits/bell",U*0.7,1.85)
	model(s.lid,"holiday_bits/bell",U*0.37,1.32)
	var cage:=Loom.new(colors)
	for i in 14:
		var p:=X.rotated(U,i*TAU/14)*1.87
		cage.beam(blue,p,p+U*1.94,0.18)
		cage.oval(cream,p+U*1.95,Vector3.ONE*0.16)
	cage.drum(red,U*1.79,2,2,0.21,14,"plank")
	cage.ring(cream,U*2.025,1.79,0.1,14)
	cage.beam(ink,U*2.03-X*0.94,U*2.03+F*0.35,0.1)
	cage.beam(ink,U*2.03+F*0.35,U*2.03-F*0.45+X*0.4,0.1)
	cage.beam(ink,U*2.03-F*0.45+X*0.4,U*2.03+X*1.5,0.1)
	cage.hang(s.lid)
	var bird=model(s.bird,"ultimate_monsters/pigeon_2555",Vector3.ZERO,1.78,PI)
	Lib.play(bird,"fly")
	var bully:=Loom.new(colors)
	bully.oval(ink,U*1.0,Vector3(1.24,1.04,1.13),12)
	bully.drum(red,U*0.57,1.19,1.18,0.37,12,"check")
	bully.oval(Color("d45e41"),U*0.91+F*1.0,Vector3(0.67,0.42,0.46),10)
	for i in [-1,1]:
		bully.oval(ink,Vector3(i*0.22,0.96,-1.42),Vector3(0.088,0.115,0.046),7)
		bully.oval(gold,Vector3(i*0.63,0.21,0),Vector3(0.44,0.25,0.62),8)
		bully.oval(cream,Vector3(i*0.43,1.42,-0.88),Vector3(0.33,0.32,0.15),8,"shine")
		bully.oval(ink,Vector3(i*0.39,1.39,-1.02),Vector3(0.13,0.21,0.04),8)
		bully.beam(red,Vector3(i*0.81,1.79,-0.77),Vector3(i*0.11,1.49,-1.05),0.19)
		bully.drum(lemon,Vector3(i*0.81,1.72,0),0.36,0.0,0.82,6)
	s.wild.skin=bully.hang(s.wild)
	for t in s.tokens:
		var seed:=Loom.new(colors)
		seed.oval(pink,U*0.7,Vector3(0.4,0.54,0.4),8,"shine")
		seed.oval(cream,U*0.9+F*0.29,Vector3(0.12,0.18,0.11),6,"shine")
		seed.oval(leaf,U*1.27+X*0.18,Vector3(0.31,0.13,0.14),6,"ink",Basis(F,-0.35))
		seed.hang(t)
	m.hang(s.root)

func shell(parent):
	var m:=Loom.new(colors)
	m.drum(cream,Vector3.ZERO,0.88,0.91,0.21,12)
	m.drum(teal,U*0.21,0.86,0.53,0.28,12,"check")
	m.drum(blue,U*0.49,0.53,0.28,0.08,12)
	return m.hang(parent)

func mouse():
	skin=Node3D.new()
	h.add_child(skin)
	var m:=Loom.new(colors)
	var coat:=Color("ff7727")
	m.oval(coat,Vector3.ZERO,Vector3(0.59,0.62,0.53),14)
	m.oval(cream,F*0.31-U*0.17,Vector3(0.46,0.39,0.32))
	m.oval(ink,F*0.63+U*0.015,Vector3(0.108,0.07,0.064))
	for i in [-1,1]:
		var eye:=Vector3(i*0.235,0.16,-0.48)
		m.oval(ink,eye,Vector3(0.105,0.174,0.064),10)
		m.oval(Color.WHITE,eye+U*0.062+F*0.055,Vector3.ONE*0.038,6,"shine")
		var ear:=Vector3(i*0.43,0.46,0.02)
		m.oval(ink,ear,Vector3(0.236,0.29,0.16))
		m.oval(Color("ffaf77"),ear+F*0.086,Vector3(0.159,0.209,0.116))
		m.oval(gold,ear-F*0.073,Vector3(0.17,0.2,0.139))
		m.oval(Color("ff5052"),eye-U*0.22+X*i*0.17-F*0.07,Vector3(0.11,0.062,0.07))
		m.oval(wood,Vector3(i*0.23,0.41,0.25),Vector3(0.054,0.124,0.27),7)
		var foot:=Loom.new(colors)
		foot.oval(ink,Vector3(0,-0.07,0),Vector3(0.22,0.12,0.32),9)
		foot.oval(Color("db2946"),U*0.02,Vector3(0.23,0.18,0.31),9)
		foot.drum(cream,U*0.09,0.18,0.19,0.11,8)
		feet.append(foot.hang(h))
		var sleeve:=Loom.new(colors)
		sleeve.oval(coat,Vector3.ZERO,Vector3(0.13,0.61,0.13),8)
		sleeves.append(sleeve.hang(h))
		var hand:=Loom.new(colors)
		hand.oval(ink,Vector3.ZERO,Vector3(0.17,0.21,0.18))
		hand.oval(cream,U*-0.07,Vector3(0.175,0.165,0.19))
		mitts.append(hand.hang(h))
	m.drum(blue,-U*0.29,0.55,0.61,0.21,16)
	m.drum(Color("2de5ea"),-U*0.18,0.618,0.619,0.065,16)
	m.oval(lemon,U*-0.16+F*0.601,Vector3.ONE*0.137,8)
	m.beam(ink,U*0.45,U*0.81+X*0.11,0.085)
	m.oval(leaf,U*0.81+X*0.28,Vector3(0.32,0.09,0.126),8,"ink",Basis(F,-0.36))
	m.oval(teal,U*0.75-X*0.14,Vector3(0.21,0.081,0.12),8,"ink",Basis(F,0.14))
	m.hang(skin)
	var scarf:=Loom.new(colors)
	scarf.beam(blue,Vector3.ZERO,Vector3(0.15,0,0.52),0.31,0.11)
	scarf.beam(Color("29e1e8"),Vector3(0.15,0,0.46),Vector3(0.25,0.13,0.82),0.31,0.11)
	scarf.beam(blue,Vector3(0.22,0.1,0.69),Vector3(0.31,0.14,0.99),0.31,0.11)
	tail=scarf.hang(skin,Vector3(0,-0.18,0.46))
	carry=model(h,"mini_game_variety/duck",U*1.49,0.74,PI)
	Lib.play(carry,"jump")
	board=shell(h)
	var sm:=Loom.new(colors)
	sm.drum(ink,Vector3.ZERO,0.64,0.64,0.001,16)
	shadow=sm.hang(self)
	var mat:=StandardMaterial3D.new()
	mat.albedo_color=Color(0.09,0.015,0.07,0.46)
	mat.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.transparency=BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.cull_mode=BaseMaterial3D.CULL_DISABLED
	shadow.material_override=mat
	shadow.cast_shadow=0


func effect(kind:String,point:Vector3):
	sound(kind)
	var splash:=kind in ["prize","seed","hit","slam"]
	var m:=Loom.new(colors)
	for i in (13 if splash else 6):
		var v:=X.rotated(U,i*2.43)*r.randf_range(0.4,1)
		var col:Color=red if kind=="hit" else lemon if splash else ivory
		m.oval(col if i%2 else ivory,v+U*r.randf_range(-0.25,0.6),Vector3(0.061,0.124,0.061) if splash else Vector3.ONE*0.083,5,"shine")
	pops.append([m.hang(self,point),game.clock,splash])

func draw_game():
	var t:float=game.clock
	clouds.position=h.position*Vector3(0.91,0.56,0.91)+Vector3(sin(t*0.06)*8,0,0)
	var stride:float=h.move*2.13
	var speed:float=clampf(Vector2(h.velocity.x,h.velocity.z).length()/6,0,1)
	var step:float=sin(stride)*speed if h.floor_at else 0.85
	board.visible=h.riding
	carry.visible=h.carrying
	h.visible=not h.cannon
	var blink:float=0.43 if h.flash>0 and fmod(h.flash,0.15)>0.08 else 0.0
	for part in [feet[0],feet[1],mitts[0],mitts[1],tail,skin.get_child(0)]: part.transparency=blink
	var skate:=0.47 if h.riding else 0.0
	var sliding:bool=h.slide>0 or h.floor_at and h.floor_at.kind=="flume"
	var y:float=skate+0.81+absf(step)*0.108+sin(t*4)*0.034
	skin.position=U*(y if not sliding else skate+0.56)
	skin.rotation.x=0.95 if sliding else -0.21*speed
	skin.rotation.z=step*0.12
	if h.turn: skin.rotation.x=h.turn*TAU*minf(1,(h.stand-h.leap)/0.85)
	if h.slam: skin.rotation.x=PI
	if h.swing>0: skin.rotation.y=TAU*h.swing/0.34
	else: skin.rotation.y=0
	tail.rotation.x=lerpf(0.61,0.05,speed)+0.14*cos(t*15)
	tail.rotation.y=0.63+sin(t*7)*0.28
	skin.scale.y=1-0.31*maxf(0.0,1-h.landed*6)
	for j in 2:
		var sign_x:=2*j-1
		feet[j].position=Vector3(sign_x*0.25,skate+0.19+maxf(step*sign_x,0)*0.23,0.36*sign_x*step if not sliding else 0.54)
		feet[j].rotation.x=step*0.49*sign_x
		mitts[j].position=Vector3((0.94 if h.swing>0 else 0.58)*sign_x,y-0.19,-0.29*step*sign_x)
		if h.grip or h.carrying:
			mitts[j].position=Vector3(0.43*sign_x,1.56+skate,0.17*sign_x*sin(t*12))
	shadow.visible=h.under> -900 and not h.cannon
	shadow.position=Vector3(h.position.x,h.under+0.068,h.position.z)
	shadow.scale=Vector3.ONE*clampf(1.02-(h.position.y-h.under)*0.08,0.5,1.0)
	for a in pops.duplicate():
		var dt:float=t-a[1]
		if dt>0.52:
			pops.erase(a)
			a[0].queue_free()
		else:
			a[0].scale=Vector3.ONE*(0.12+dt*(5.5 if a[2] else 2.5))
			a[0].rotation.y=dt*3.1
	if s.level:
		returned[s.level-1][1].visible=s.won.has("Nest")
		var f=s.wild
		f.rotation.y=atan2(-f.face.x,-f.face.z)
		f.skin.rotation.z=sin(t*9)*0.11
		f.skin.position.y=absf(sin(t*9))*0.12
		f.skin.scale=Vector3(1.2,0.71,1.2) if f.mode=="wind" else Vector3.ONE
		if f.mode=="fall": f.skin.rotation.z=t*13
		s.peak.rotation.y=t*1.7
		s.peak.rotation.z=sin(t*3.5)*0.31
		s.chick.rotation.y=PI+sin(t*3)*0.39
		if h.cannon:
			s.gun.rotation.y=h.yaw
			s.gun.get_child(0).rotation.x=-0.78-(h.pitch-0.47)*0.65
		if s.shell: s.shell.visible=not h.riding
		for v in s.tokens: v.rotation.y=t*2
		for p in s.machines:
			if p.fire: p.fire_arm.rotation.y=p.sweep
			if p.kind=="clock":
				p.art.scale.y=1.0 if fmod(s.time+p.phase,4.65-s.hard*1.15)<4.1-s.hard*1.15 else 0.7+0.26*cos(t*28)
		for b in pads:
			var drop:float=b[0].planks[b[2]]
			b[1].position.y= -pow(maxf(0,2.27-drop),2)*7 if drop>0 else 0
			b[1].rotation.z=0 if drop<0 else sin(20*t)*0.1
		for a in air:
			a[1].position=a[2]+a[0].breeze.normalized()*fmod(t*6+a[2].y*4,3.7)-a[0].breeze.normalized()*2.6
		for tree in s.trees:
			var v:Vector3=h.view.position
			var mid:Vector3=Geometry3D.get_closest_point_to_segment(tree.global_position,v,h.position)
			tree.visible=mid.distance_to(tree.global_position)>1.75
	motions(t)
	for j in 2:
		var shoulder:Vector3=skin.position+X*(j*2-1)*0.39
		var elbow:Vector3=mitts[j].position-shoulder
		var normal:=elbow.normalized()
		if elbow.length()>0.005:
			sleeves[j].basis=Basis(Quaternion(U,normal)).scaled_local(Vector3(1,elbow.length(),1))
		sleeves[j].position=shoulder+elbow*0.5
		sleeves[j].transparency=blink
	hud.update_text()


func nut(body:Node3D,j:int):
	var m:=Loom.new(colors)
	var c:Color=[lemon,teal,pink][j%3]
	m.oval(c,Vector3.ZERO,Vector3.ONE*0.52,12)
	m.drum(cream,-U*0.11,0.528,0.528,0.2,12,"check")
	m.drum(wood,U*0.23,0.49,0.37,0.18,10,"check")
	m.drum(ink,U*0.41,0.37,0.16,0.13,10)
	m.beam(wood,U*0.47,U*0.69+X*0.12,0.1)
	m.oval(leaf,U*0.56-X*0.1,Vector3(0.26,0.05,0.13),8,"ink",Basis(Vector3.BACK,-0.38))
	for i in [-1,1]:m.oval(ink,F*0.42+X*0.16*i-U*0.23,Vector3(0.047,0.094,0.044),6)
	m.hang(body)


func voice():
	for k in ["song","jump","hit","slam","swat","prize","finale","door","seed"]:
		var a:=AudioStreamPlayer.new()
		a.stream=load("res://play/wobble_isles/"+k+".res")
		add_child(a)
		a.volume_db=-19.0 if k=="song" else -11.0
		channels[k]=a
	channels.song.play()

func sound(k:String):
	if k=="jump": channels.jump.pitch_scale=1.0+0.1*h.combo
	if k=="prize" and game.end>0: k="finale"
	channels[k].play()

func written(parent:Node3D,words:String,p:Vector3,sz:float,tilt:=0.0):
	var text:=Label3D.new()
	text.text=words
	text.font=Lib.font("fonts/titanone-regular")
	text.font_size=52
	text.pixel_size=sz/52.0
	text.outline_size=15
	text.outline_modulate=ink
	text.modulate=cream
	text.rotation.y=tilt
	parent.add_child(text)
	text.position=p
	return text

func locks():
	for i in [1,2]:
		var p:Vector3=game.portals[i].position
		var yaw:float= -s.side*1.21 if i==1 else 0.0
		var facing:=Vector3.BACK.rotated(U,yaw)
		var obj:=Node3D.new()
		s.root.add_child(obj)
		obj.position=p+facing*(1.73 if i==1 else 0.81)+U*2.05
		obj.rotation.y=yaw
		var m:=Loom.new(colors)
		for j in [-1,1]:
			m.beam(ink,Vector3(-1.31,j*1.17,0),Vector3(1.31,-j*1.17,0),0.24)
			for k in 10:
				var mid:=Vector3(-1.25+0.278*k,j*(1.125-k*0.25),0)
				m.oval(gold if k%2 else lemon,mid,Vector3(0.158,0.15,0.134),6)
		m.box(ink,Vector3.BACK*0.15,Vector3(1.59,1.53,0.4))
		m.box(lemon,Vector3.BACK*0.22,Vector3(1.36,1.35,0.4))
		m.hang(obj)
		written(obj,str(i*4),Vector3.BACK*0.46,1.13)
		chains.append(obj)
	var z:=Loom.new(colors)
	for k in 12:
		var p:=X.rotated(U,k*TAU/12)*4.91+U*0.064
		z.drum(ink,p,0.32,0.32,0.01,10)
		var tile:=Loom.new(colors)
		tile.drum(lemon,U*0.022,0.253,0.253,0.02,10,"shine")
		chimes.append(tile.hang(s.root,p))
	z.hang(s.root)

func district():
	var m:=Loom.new(colors)
	var skylands:=[]
	var prop:Color=[cream,red,teal,Color("8c40a6")][s.level]
	for p in s.ground:
		if p.kind in ["flume","bridge","clock","drum","lift","tilt"]: continue
		if p.kind in ["lawn","grove","peak","arena","finish"] or p.slot%2==0:
			var mark:Vector3=p.rest+X.rotated(U,r.randf_range(-PI,PI))*r.randf_range(26.0,42.0)-U*r.randf_range(6,18)
			for j in 14:
				var clear:=true
				for other in s.ground:
					if (mark-other.rest).length()<22.0: clear=false
				for v in skylands:
					if v.distance_to(mark)<20.0: clear=false
				if clear: break
				mark=p.rest+(mark-p.rest).rotated(U,1.74)
				if j==13:mark.y=-500
			if mark.y> -100:
				skylands.append(mark)
				landmark(m,mark,p.rest,prop)
		if p.kind in ["stone","lawn","grove","peak","bough","finish"]:
			var a:float=p.radius
			for j in 6:
				var v:=X.rotated(U,j*PI/3+0.4)
				var pt:Vector3=p.rest+v*(a-0.5)
				if s.level==2:
					m.oval(wood,pt-U*0.07,Vector3(0.39,0.19,0.48),7)
				else:
					for k in 3:
						var base:Vector3=pt+v.cross(U)*k*0.15
						m.tri(leaf.darkened(k*0.16),base-X*0.1,base+U*(0.29+0.17*k)+v*0.21,base+X*0.19)
			if p.kind in ["grove","lawn"]:
				var tag:Vector3=p.rest+(Vector3(-s.side*2.8,0,3.82) if p==s.nest else Vector3(-s.side*1.9,0,2.52))
				var yr:float=-s.side*0.7 if p!=s.nest else s.side*0.6
				m.base=Transform3D(Basis(U,yr),tag)
				m.box(wood,U*0.92,Vector3(0.25,1.84,0.25),"plank")
				m.box(ink,U*1.57,Vector3(2.82,1.31,0.27))
				m.box(teal if p==s.nest else red,U*1.57-F*0.1,Vector3(2.72,1.18,0.21))
				m.base=Transform3D.IDENTITY
				var text:String=["Pick any 4","Four to go","Get 4 notes"][r.randi()%3] if p==s.nest else ["X   Load","X   Hop in","X   Cannon"][r.randi()%3]
				written(s.root,text,tag+U*1.57-F.rotated(U,yr)*0.24,0.38,yr)
		if p.kind=="wind":
			var w:Vector3=p.breeze.normalized()
			var edge:Vector3=p.rest+w.cross(U)*(p.radius-0.47)
			m.beam(wood,edge,edge+U*2.82,0.13)
			m.oval(lemon,edge+U*2.86,Vector3.ONE*0.15,6)
			var cloth:=Loom.new(colors)
			for i in 5:
				cloth.drum(red if i%2==0 else cream,U*0.39*i,0.38-i*0.05,0.33-i*0.05,0.39,8,"ink",false)
			var sock:=cloth.hang(s.root,edge+U*2.45)
			drapes.append([sock,w,s])
		if p.kind=="sand":
			for j in 4:
				m.ring(Color("c86533"),p.rest+U*0.018,p.radius*(0.25+j*0.19),0.092,18,"wave")
		if p.kind=="arena":
			var crest:=Loom.new(colors)
			for j in 8:
				var a:=TAU*j/8
				crest.tri(gold,X.rotated(U,a)*1.94,X.rotated(U,a-0.25)*0.87,X.rotated(U,a+0.25)*0.87)
			crest.ring(red,U*0.01,1.08,0.29)
			crest.hang(p,U*0.042)
	m.hang(s.root)

func landmark(m,base:Vector3,facing:Vector3,c:Color):
	var angle:=atan2(facing.x-base.x,facing.z-base.z)
	var frame:=Transform3D(Basis(U,angle),base)
	m.base=frame
	m.drum(wood,-U*16,0.42,6.4,12,8,"cobble")
	m.drum(c,-U*4,6.4,7.4,3.5,12,"check")
	m.drum(lemon,-U*0.5,7.4,7.2,0.5,12)
	if s.level==1:
		m.drum(ivory,Vector3.ZERO,4.6,3.2,10.4,10,"plank")
		m.drum(c,U*10.35,4.91,0.11,4.53,10,"check")
		m.drum(teal,U*2.7,4.86,4.72,0.71,10)
		m.box(wood,Vector3(0,1.96,4.33),Vector3(2.12,3.92,0.47))
		var mill:=Loom.new(colors)
		for k in 4:
			mill.base=Transform3D(Basis(Vector3.BACK,k*PI/2),Vector3.ZERO)
			mill.beam(wood,Vector3.ZERO,U*6.42,0.32)
			mill.box(cream,U*4.1+X*0.89,Vector3(1.62,4.87,0.23),"check")
		mill.oval(lemon,Vector3.ZERO,Vector3.ONE*0.81)
		var blades:=mill.hang(s.root,frame*Vector3(0,8.1,5.1))
		windmills.append([blades,angle,s])
		for j in [-1,1]:bill(s.root,"tree"+str(hue),frame*Vector3(j*5.5,0,1.6),6.4)
	elif s.level==2:
		for j in [-1,1]:
			m.drum(cream,X*j*4.51,2.2,1.31,14.8,8,"cobble")
			m.drum(c,X*j*4.51+U*13.4,2.81,0.09,3.89,8,"check")
			m.oval(gold,X*j*4.51+U*17.5,Vector3.ONE*0.61)
		m.box(cream,U*9.3,Vector3(9.35,2.63,2.19),"cobble")
		m.drum(blue,U*10.2,3.46,0.32,3.73,8,"check")
		for j in 5:
			m.box(Color("6ef0ec").darkened(j%2*0.24),Vector3(j-2,-4,4.25),Vector3(1,14+j%2*2.45,0.68),"wave")
	else:
		m.drum(Color("583363"),Vector3.ZERO,5.0,3.83,13.22,8,"cobble")
		m.drum(c,U*13.16,5.88,0.11,7.79,8,"check")
		m.oval(lemon,U*21.17,Vector3.ONE*0.85)
		m.base=frame*Transform3D(Basis(X,PI/2),Vector3(0,8.47,4.2))
		m.drum(lemon,Vector3.ZERO,3.83,3.83,0.51,16)
		m.drum(ink,U*0.51,3.32,3.32,0.15,16)
		for i in 12:
			m.drum(cream,U*0.72+X.rotated(U,i*PI/6)*2.84,0.15,0.15,0.1,6,"shine")
		var hand:=Loom.new(colors)
		hand.beam(cream,U*-0.81,U*2.5,0.26)
		hand.beam(red,Vector3.ZERO,X*1.91,0.44)
		cogs.append([hand.hang(s.root,frame*Vector3(0,8.47,5.16)),angle,s])
	m.base=Transform3D.IDENTITY

func motions(t:float):
	if game.end>0:
		var joy:=absf(sin(game.end*6.2))
		skin.rotation=Vector3(0,PI,0.16*sin(game.end*8))
		skin.position.y=0.83+joy*0.33
		for j in 2:
			mitts[j].position=Vector3((j*2-1)*0.62,1.03+joy*0.53,0)
			feet[j].position=Vector3((j*2-1)*0.32,0.19+joy*0.34,0.11)
			feet[j].rotation.x=0.0
	if not s.level:
		for i in chains.size():chains[i].visible=game.count<(i+1)*4
		for i in chimes.size():chimes[i].visible=i<game.count
		crown_bell.position.y=1.62+minf(game.end*1.7,0.23)
		crown_bell.rotation.z=sin(t*6.5)*(0.32 if game.end>0 else 0.055)
		if game.end>0 and fmod(t,0.46)<0.017: effect("seed",game.bell.position+Vector3(r.randf_range(-2,2),2.8,0.6))
		return
	for a in motes:
		if a[0]!=s: continue
		var bar:Vector3=Geometry3D.get_closest_point_to_segment(h.position,a[1].rest,a[1].linked.rest)
		a[2].transparency=0.61 if bar.distance_to(h.position)<4.5 and h.view.position.y>bar.y+2.75 else 0.0
	for a in windmills:
		if a[2]==s:a[0].rotation=Vector3(0,a[1],t*0.82)
	for a in cogs:
		if a[2]==s:a[0].rotation=Vector3(0,a[1],-t*0.48)
	for a in drapes:
		if a[2]==s:a[0].basis=Basis(Quaternion(U,(a[1]+U*sin(t*5.3)*0.19).normalized()))

