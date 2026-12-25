extends Node3D
const Diorama=preload("res://play/five_bridges/diorama.gd")
const Models=preload("res://play/five_bridges/models.gd")
const Make=preload("res://kit/items_make.gd")
const Marks=preload("res://kit/marks.gd")
var g
var land
var garden:=Diorama.new()
var captain:Node3D
var huts:Node3D
var ring:Node3D
var cursor:Node3D
var ripple:Node3D
var hero_ring:Node3D
var bridges:=[]
var voices:=preload("res://play/five_bridges/voices.gd").new()
var mobs:Array[MultiMesh]=[]
var shadow_mesh:Mesh
var shadow_mat:ShaderMaterial

func setup(game,r):
	g=game
	land=g.land
	add_child(voices)
	add_child(garden)
	garden.build(g,r)
	shadow_mesh=PlaneMesh.new()
	shadow_mat=ShaderMaterial.new()
	var shader:=Shader.new()
	shader.code="shader_type spatial; render_mode unshaded,depth_draw_never; void fragment(){ ALBEDO=vec3(0.078,0.036,0.041); ALPHA=(1.-smoothstep(0.04,0.5,length(UV-0.5)))*0.48; }"
	shadow_mat.shader=shader
	captain=Models.folk(3,Color.WHITE)
	g.hero.add_child(captain)
	captain.scale=Vector3.ONE*1.64
	shadow(g.hero,0.86)
	hero_ring=circle(.63,Color("fff994"),.028)
	for k in 4:
		var mm:=MultiMesh.new()
		mm.transform_format=MultiMesh.TRANSFORM_3D
		mm.instance_count=40
		var batch:=MultiMeshInstance3D.new()
		if k<3:
			var model:=Models.folk(k,g.TINT[k])
			mm.mesh=model.mesh
			model.free()
		else:
			mm.mesh=shadow_mesh
			batch.material_override=shadow_mat
			batch.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		batch.multimesh=mm
		add_child(batch)
		mobs.append(mm)
	huts=Models.nursery(g.season_hue)
	add_child(huts)
	var pos:Vector2=land.rocks[0][0][0]
	huts.position=land.at(pos,0)
	huts.look_at(g.camp.position,Vector3.UP)
	huts.rotation.x=0
	ring=circle(g.HAVEN,Color("ffca38"),0.05)
	ring.position=g.camp.position
	ring.position.y=land.height(g.home+g.normal*g.HAVEN,0)+0.09
	cursor=circle(1.45,Color("faff7e"),0.048)
	ripple=circle(1.0,Color("95ffff"),0.036)
	for e in land.bridges:
		bridges.append(build_link(e,g.bridges[e.id]))
	for s in g.sites:
		make_site(s)
	animate(0.0)

func shadow(parent,size):
	var sh:=MeshInstance3D.new()
	sh.mesh=shadow_mesh
	sh.material_override=shadow_mat
	sh.scale=Vector3(size,1,size)
	sh.position.y=0.065
	sh.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(sh)

func circle(radius:float,color:Color,thick:float) -> Node3D:
	var m:=Make.new()
	m.color=color
	m.ring("glow",Vector3.ZERO,radius,thick,52)
	var obj:=m.node()
	add_child(obj)
	return obj

func sprout(f):
	if g.elapsed>1: Marks.burst(self,f.position,"stars",0.5,g.TINT[f.kind])

func make_site(s):
	s.art=Node3D.new()
	s.add_child(s.art)
	var m:=Make.new()
	match s.kind:
		"food":
			s.art.add_child(Lib.make("strawberry/fragola_963a56c7",1.77))
		"bell":
			s.art.add_child(Lib.make("holiday_bits/bell",2.35))
			m.color=Color("c9452c")
			m.ring("paint",Vector3(0,.43,0),.8,.08)
			m.color=Color("fbea60")
			m.ring("glow",Vector3(0,.3,0),.91,.047)
		"stone":
			for stone in s.stones:
				var slab:=Lib.make("stylized_nature_megakit/pebble_square_1",0.69)
				slab.position.y=-0.38
				slab.scale=Vector3(1.26,1,0.8)
				stone.add_child(slab)
		"fire":
			for k in 5:
				m.color=Color("552c36")
				m.tube("wood",Vector3(-1.45,.15+k*.14,-.58+k*.28),Vector3(1.45,.18+k*.15,.58-k*.28),.22)
				Make.fire(s.art,Vector3(k*.56-1.12,.3,0),1.65+k%2*.44,Color(1,.5,.12),k==2)
		"tree":
			var tree:=Lib.make("ultimate_platformer/tree_fruit",6.5)
			s.art.add_child(tree)
			m.color=Color("ed5433")
			m.ring("paint",Vector3(0,1,0),.39,.098)
		"gate":
			m.color=Color("926842")
			m.planks(Vector3(0,1.44,0),3.18,3.0,.27,9)
			for side in [-1,1]:
				m.color=Color("39535b")
				m.tube("stone",Vector3(1.68*side,-.25,0),Vector3(1.68*side,3.8,0),.35,8)
				m.color=Models.GOLD
				m.ball("gold",Vector3(1.68*side,3.95,0),.32)
			m.color=Models.GOLD
			m.box("gold",Vector3(0,2.78,0),Vector3(3.6,.29,.52))
			m.box("gold",Vector3(0,.35,0),Vector3(3.6,.26,.52))
			for i in 2:
				var x:float=(i-.5)*1.35
				m.color=Color("253747")
				m.tube("metal",Vector3(x,1.65,-.12),Vector3(x,1.65,-.29),.593,16)
				m.color=Models.GOLD if i==0 else Color("57e2ff")
				m.cut("glow",Vector3(x,1.65,-.3),Make.shape("sun" if i==0 else "moon",.449),.068)
				m.color=Color("84502d")
				m.turned("stone",Vector3(x,0,-.51),[[1.,-.14],[.98,.21],[.56,.64],[0,.75]],10,true)
		"pin":
			m.color=Color("a66232")
			m.turned("stone",Vector3.ZERO,[[1.6,-.26],[1.5,.28],[.94,.75],[.38,.99],[0,.99]],12,true)
			m.color=Models.GOLD if s==g.mounds[0] else Color("76eeff")
			m.tube("gold",Vector3(0,.9,0),Vector3(0,1.8,0),.12)
			m.cut("glow",Vector3(0,1.95,0),Make.shape("sun" if s==g.mounds[0] else "moon",.69),.14)
		"crab":
			s.art.add_child(Lib.make("ultimate_platformer/crab",1.86))
		"beetle","king":
			s.art.add_child(Models.beetle(s.boss))
			s.art.add_child(Models.legs(1))
			s.art.add_child(Models.legs(-1))
			s.art.scale=Vector3.ONE*(1.64 if s.boss else 1.14)
	if m.parts: s.art.add_child(m.node())
	if s.link>=0:
		var d:Vector2=land.bridges[s.link].dir
		s.art.rotation.y=atan2(d.x,d.y)
	if s.kind!="stone": shadow(s,s.reach*1.18)

func build_link(e,s):
	var root:=Node3D.new()
	root.position=land.at(e.u,e.a)
	root.rotation.y=atan2(e.dir.x,e.dir.y)
	add_child(root)
	var m:=Make.new()
	for sign in [-1.,1.]:
		for z in [0.,e.span]:
			var x:float=sign*(e.wide+.23)
			m.color=Color("79442d")
			m.tube("wood",Vector3(x,-1.3,z),Vector3(x,1.18,z),.151,8)
			m.color=Color("ffe7a8")
			m.tube("wood",Vector3(x,.71,z),Vector3(x,.92,z),.159,8)
			m.color=Models.GOLD
			m.ball("gold",Vector3(x,1.23,z),.182)
			if z==0:
				m.color=Color("88471f")
				m.tube("wood",Vector3(x,1.2,z),Vector3(x,2.24,z),.047,7)
				m.color=[Color("c63a44"),Color("e2512b"),Color("286f92"),Color("268384"),Color("853861")][e.id]
				var shape:=PackedVector2Array([Vector2(0,.37),Vector2(.73,.34),Vector2(.52,.12),Vector2(.72,-.1),Vector2(0,-.14)])
				m.cut("cloth",Models.pose(x,1.8,z,0,PI if sign<0 else 0),shape,.032,.006)
				m.color=Models.GOLD
				m.ball("gold",Vector3(x,2.27,z),.08,1.13,7)
	if s.kind=="stone":
		for k in 3:
			var z:float=e.span*(k+.5)/3.
			m.color=Color("9e7150")
			for side in [-1.,1.]:
				m.tube("wood",Vector3(side*.86,-1.7,z),Vector3(side*.86,-.4,z),.23,8)
			m.box("wood",Vector3(0,-.4,z),Vector3(2.87,.22,1.57))
	root.add_child(m.node())
	var deck:=Make.new()
	var n:=ceili(e.span/(1.13 if s.kind=="stone" else .57))
	var step:float=e.span/n
	for k in n:
		var z:=step*(k+.5)
		var y:=.16+.29*sin(PI*z/e.span)
		deck.color=Color("e9ae62").darkened(0.07*(k%3))
		if s.kind=="stone":
			deck.color=Color("99a8a2").darkened(0.055*(k%4))
			deck.box("stone",Vector3(0,y-.25,z),Vector3(e.wide*2.12,.62,step+.012),.074)
		else:
			deck.box("wood",Vector3(.036*sin(k*9.),y-.122,z),Vector3(e.wide*2.13+.072*cos(k*4.7),.244,step-.03),.04)
			for side in [-1.,1.]:
				deck.color=Color("774129")
				deck.tube("wood",Vector3(side*e.wide*.85,y-.031,z),Vector3(side*e.wide*.85,y+.024,z),.058,7)
		if s.kind=="tree":
			for side in [-1.,1.]:
				deck.color=Color("904422")
				deck.tube("wood",Vector3(.68*side,y-.54,z-step*.51),Vector3(.68*side,y-.54,z+step*.51),.46,9)
	for sign in [-1.,1.]:
		deck.color=Color("714526")
		deck.tube("wood",Vector3(sign*e.wide,-.42,0),Vector3(sign*e.wide,-.42,e.span),.16)
		if s.kind!="tree":
			for k in range(1,4):
				var z:float=e.span*k/4.
				var x:float=sign*(e.wide+.22)
				deck.color=Color("7b4a2d")
				deck.tube("wood",Vector3(x,-.49,z),Vector3(x,.97,z),.112,8)
				deck.color=Color("f1de9f")
				deck.tube("wood",Vector3(x,.71,z),Vector3(x,.84,z),.125,8)
			for j in 10:
				var a:=j/10.
				var b:=a+.1
				deck.color=Color("eec287")
				deck.tube("wood",Vector3(sign*(e.wide+.23),.96-.25*sin(a*PI),a*e.span),Vector3(sign*(e.wide+.23),.96-.25*sin(b*PI),b*e.span),.052,6)
	var floor_mesh:=deck.node()
	root.add_child(floor_mesh)
	floor_mesh.visible=false
	return floor_mesh

func flash_bug(s):
	Marks.flash(s.art,Color("ffda91"))

func complete(s):
	if s.link>=0: bridges[s.link].visible=true
	if s.kind in ["tree","gate","beetle","king","crab"]:
		s.anim=0.67
	elif s.kind!="bell": s.visible=false

func _process(dt):
	animate(dt)

func animate(dt):
	var t:float=g.elapsed
	garden.daylight()
	var ray:=Geometry3D.get_closest_point_to_segment(huts.position+Vector3.UP*2.4,g.hero.position+Vector3.UP*.84,g.camera.position)
	var cover:float=huts.position.distance_to(ray-Vector3.UP*2.4)
	huts.transparency=clampf((2.58-cover)*1.8,0,.79)
	if fmod(t,1.55)<dt and huts.transparency<.05:
		Marks.burst(self,huts.position+Vector3.UP*4,"smoke",.48,Color("ffefcd"))
	hero_ring.position=g.hero.position+Vector3.UP*.08
	captain.position.y=abs(sin(t*13.))*minf(g.speed.length()*.023,.12)+0.87*(1.-cos(TAU*g.dash/.30))
	captain.rotation.x=-TAU*g.dash/.3+g.order*.8
	captain.rotation.y=sin(g.swing*8.73)*2.34
	captain.rotation.z=g.stun*.95
	var counts:=[0,0,0,0]
	for f in g.crew:
		if f.position.distance_squared_to(g.hero.position)>1024.: continue
		var k:int=f.kind
		var phase:float=t*(13+k)+f.serial
		f.display_yaw=lerp_angle(f.display_yaw,f.yaw,minf(1.,dt*20.))
		var lean:float=sin(phase)*(.22 if f.walking else .044)
		var bob:float=(sin(phase)*.49-.25 if f.busy else 0.)+f.stagger*2.2
		var pos:Vector3=f.previous.lerp(f.position,(g.tick%5)*.2)
		var basis:=Basis.from_euler(Vector3(bob,f.display_yaw,lean)).scaled(Vector3.ONE*[1.02,.83,.93][k])
		var lift:float=abs(sin(phase))*(.12 if f.walking or f.busy else .024)
		mobs[k].set_instance_transform(counts[k],Transform3D(basis,pos+Vector3.UP*lift))
		mobs[3].set_instance_transform(counts[3],Transform3D(Basis.from_scale(Vector3(.42,1,.42)),pos+Vector3.UP*.062))
		counts[k]+=1
		counts[3]+=1
	for j in 4: mobs[j].visible_instance_count=counts[j]
	for s in g.sites:
		if s.done:
			if s.anim>0.:
				s.anim=maxf(0,s.anim-dt)
				var u:float=1.-s.anim/.67
				if s.kind=="tree":
					s.art.rotation.x=u*u*1.57
					s.art.position.y=-u*u
				elif s.kind=="gate": s.art.position.y=-u*u*5.
				else:
					s.art.rotation.z=3.14*u
					s.art.position.y=sin(PI*u)*1.4
				if s.anim<=0: s.visible=false
			elif s.kind=="bell": s.art.position.y=0.04
			continue
		if s.position.distance_squared_to(g.hero.position)>900: continue
		if s.enemy:
			var rot:=atan2(-s.heading.x,-s.heading.y)
			s.art.rotation.y=lerp_angle(s.art.rotation.y,rot,minf(1.,dt*13.))
			s.art.rotation.x=.26 if s.mode=="wind" else -.18 if s.mode=="rush" else 0.
			s.art.position=(s.previous-s.position)*(1.-(g.tick%5)*.2)
			s.art.position.y+=sin(t*3.)*.052 if s.mode=="sleep" else abs(sin(t*10))*.15
			if s.kind!="crab":
				s.art.get_child(1).rotation.x=sin(t*19.)*(.29 if s.mode=="chase" else .03)
				s.art.get_child(2).rotation.x=-s.art.get_child(1).rotation.x
			else:
				Lib.play(s.art.get_child(0),{"sleep":"sleep","rush":"attack1","wind":"attack1","chase":"run"}.get(s.mode,"idle"))
		elif s.kind in ["food","bell"]:
			
			s.art.position.y=s.lift+abs(sin(t*3.))*.037
			if s==g.bell and fmod(t,.63)<dt:
				Marks.burst(self,s.position+Vector3.UP*1.6,"stars",.57,Models.GOLD)
			s.art.rotation.y=0.24*sin(t*3.4)
		elif s.kind=="pin":
			s.art.rotation.y=g.yaw+PI+sin(t)*.5
			s.art.position.y=-0.58*s.work/s.total
	cursor.visible=g.target!=null or g.aiming
	if cursor.visible:
		cursor.position=(g.target.position if g.target else Vector3(g.aim.x,land.height(g.aim,g.zone),g.aim.y))+Vector3.UP*.15
		cursor.scale=Vector3.ONE*(1.+.05*sin(t*5.))
	ripple.visible=g.whistle>0
	if ripple.visible:
		ripple.position=g.hero.position+Vector3.UP*.21
		ripple.scale=Vector3.ONE*(.76-g.whistle)*11.

func sound(key): voices.play(key)
