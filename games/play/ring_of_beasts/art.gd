extends Node3D

const Court=preload("res://play/ring_of_beasts/court.gd")
const Make=preload("res://kit/items_make.gd")
const Marks=preload("res://kit/marks.gd")
const HUD=preload("res://play/ring_of_beasts/hud.gd")
const GOLD=Color("ffbf39")
const BLUE=Color("78faff")
const RED=Color("ff263a")
const TEAL=Color("0c857b")
var court=Court.new()
var g
var h
var hud
var slash:MeshInstance3D
var trail:=0.
var blade:Node3D
var shadow:MeshInstance3D
var guard:Node3D
var insignia:Node3D
var links:=[]
var crown
var footstep:=0.
var confetti:=0.

func setup(game):
	g=game
	h=g.hero
	add_child(court)
	court.setup(g)
	h.body=Lib.make("adventurers_2.0/ranger",1.7)
	h.add_child(h.body)
	arm()
	var canvas:=CanvasLayer.new()
	add_child(canvas)
	hud=HUD.new()
	hud.g=g
	canvas.add_child(hud)
	shadow=disc(h,.64,Color(.06,.04,.14,.32))
	var m:=Make.new()
	m.color=GOLD
	m.ring("glow",Vector3.ZERO,.92,.035,48)
	guard=m.node()
	h.add_child(guard)
	guard.position=Vector3(0,.91,-.58)
	guard.rotation.x=PI*.5
	var stamp=Make.new()
	stamp.color=GOLD
	stamp.cut("gold",Vector3.ZERO,Make.star(.21,.68,9),.052)
	stamp.color=TEAL
	stamp.cut("paint",Vector3(0,0,.056),Make.circle(.115),.05)
	stamp.color=GOLD
	stamp.cut("glow",Vector3(0,0,.094),Make.shape("diamond",.092),.04)
	insignia=stamp.node()
	insignia.position=Vector3(-.12,.65,.44)
	h.add_child(insignia)

func disc(node,r:float,col:Color):
	var mesh:=MeshInstance3D.new()
	mesh.mesh=PlaneMesh.new()
	mesh.mesh.size=Vector2.ONE*2.*r
	var shader:=Shader.new()
	shader.code="""shader_type spatial;
render_mode unshaded, depth_draw_never, shadows_disabled;
uniform vec4 tint:source_color;
void fragment(){
	ALBEDO=tint.rgb; ALPHA=tint.a*(1.-smoothstep(.08,.5,length(UV-.5)));
}"""
	var mat:=ShaderMaterial.new()
	mat.shader=shader
	mat.set_shader_parameter("tint",col)
	mesh.material_override=mat
	mesh.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	node.add_child(mesh)
	mesh.position.y=.035
	return mesh

func arm():
	var m:=Make.new()
	if h.arm=="Fists": return
	var bow:bool=h.arm=="Bow"
	var skeleton:Skeleton3D=h.body.find_children("*","Skeleton3D",true,false)[0]
	var index:=-1
	for piece in ["handslot","hand","wrist"]:
		for i in skeleton.get_bone_count():
			var bone:=skeleton.get_bone_name(i).to_lower()
			if bone.contains(piece) and (bone.ends_with(".l" if bow else ".r") or bone.ends_with("_l" if bow else "_r")):
				index=i
				break
		if index>=0: break
	if index<0: return
	var joint:=BoneAttachment3D.new()
	skeleton.add_child(joint)
	joint.bone_idx=index
	var local:Transform3D=h.body.global_transform.affine_inverse()*skeleton.global_transform*skeleton.get_bone_global_rest(index)
	var grip=Node3D.new()
	joint.add_child(grip)
	grip.basis=local.basis.inverse()*Basis(Vector3.RIGHT,-PI*.5)
	match h.arm:
		"Sabre": blade=Lib.make("adventurers_2.0/sword_2handed_color",1.47)
		"Maul": blade=Lib.make("fantasy_weapons_bits/hammer_a",1.39)
		"Pike": blade=Lib.make("fantasy_weapons_bits/spear_a",2.58)
		"Bow":
			blade=Lib.make("adventurers_2.0/bow_withstring")
			blade.rotation.x=-PI*.5
		"Chain":
			m.color=Color("95513a")
			m.turned("wood",Vector3.ZERO,[[.08,0],[.055,.67],[.09,.74],[0,.77]])
			m.color=GOLD
			blade=m.node()
			for i in 9:
				var link=Make.new()
				if i==8:
					link.color=Court.INK
					link.ball("metal",Vector3.ZERO,.22)
					link.color=GOLD
					link.ring("gold",Vector3.ZERO,.217,.022)
				else:
					link.color=GOLD
					var tr:=Basis(Vector3.UP,i*PI*.5)*Basis(Vector3.RIGHT,PI*.5)
					link.ring("gold",Transform3D(tr,Vector3.ZERO),.075,.023,10)
				var piece:=link.node()
				blade.add_child(piece)
				links.append(piece)
	blade.position.y=-1.1 if h.arm=="Pike" else -.23 if not bow else 0.
	grip.add_child(blade)

func scene():
	court.scene()
	h.body.visible=true
	if is_instance_valid(slash): slash.visible=false

func actor(e):
	e.body=Lib.make("ultimate_monsters/"+e.d[0],e.tall)
	e.add_child(e.body)
	e.set_meta("parts",e.body.find_children("*","MeshInstance3D",true,false))
	var blob=disc(e,e.radius*1.55,Color(.09,.05,.1,.38))
	e.set_meta("shadow",blob)
	if e.guard:
		var board=Lib.make("adventurers_2.0/shield_spikes_color",1.49)
		e.add_child(board)
		board.position=Vector3(0,.25,-e.radius-.19)
	if e.armour in ["back","shield"]:
		var m=Make.new()
		m.color=GOLD
		m.cut("glow",Vector3(0,e.tall*.57,e.radius),Make.shape("diamond",.3),.07)
		e.add_child(m.node())

func perform(who):
	var clip:String={"stagger":"hit","knife":"throw","cut":["attack1","attack2","attack3"][h.combo]}.get(h.action,h.action)
	if h.action in ["cut","heavy"]:
		if h.air_hit: clip="slam"
		elif h.arm=="Bow": clip="bow_shoot"
		elif h.arm=="Fists": clip="kick" if h.action=="heavy" else "punch"
		elif h.arm=="Maul": clip="hammer"
	animate(who.body,clip,who.duration)

func animate(model,clip:String,seconds:float):
	var player:AnimationPlayer=Lib._player(model)
	var name_=Lib.can(model,clip)
	if name_:
		player.stop(true)
		player.play(name_,.056,clampf(player.get_animation(name_).length/seconds,.44,3.3))

func hop(who): animate(who.body,"jump",.73)

func cut(who,heavy:bool):
	if is_instance_valid(slash): slash.queue_free()
	trail=.22 if heavy else .16
	var m=Make.new()
	var r:float=minf(3.,who.reach())
	for i in 22:
		var v=Vector3.FORWARD.rotated(Vector3.UP,-1.32+i*.12)
		var w=Vector3.FORWARD.rotated(Vector3.UP,-1.2+i*.12)
		m.color=GOLD if heavy else BLUE
		m.tube("glow",v*r,w*r,.016+.044*sin(i*.145),5)
	slash=m.node()
	who.add_child(slash)
	slash.rotation.z=-.38 if who.combo%2 else .38
	slash.position.y=.94

func telegraph(e):
	var choice:String={"rush":"sprint","dash":"attack2","bite":"attack1","dive":"attack3","erupt":"jump","spin":"attack2","wave":"heavy","cut":"attack1","double":"attack2","feint":"taunt","bomb":"throw","rain":"cast","fan":"attack3","pull":"punch","heal":"cheer","leap":"jump","shot":"shoot","burst":"heavy"}.get(e.move,"attack1")
	animate(e.body,choice,e.duration+.2)
	if is_instance_valid(e.marker): e.marker.queue_free()
	var color=Color("ff9323")
	var shape="circle"
	var a:float=e.area
	var b:=187.
	match e.move:
		"rush","dash","shot","pull":
			shape="lane"
			a=9.3 if e.move in ["rush","dash"] else 17.
			b=e.area*1.52 if e.move in ["rush","dash"] else 1.26
		"cut","bite","feint","double","fan":
			shape="cone"
			if e.move=="bite": b=124.
			if e.move=="fan":
				a=12.
				b=78.
		"heal":
			color=Color("37ff9a")
		"erupt","burst","leap","wave","rain","bomb": color=RED
	e.marker=Marks.ground(e,shape,e.position,e.rotation.y,a,b,color)

func hit(e,amount,heavy):
	Marks.glow(e.body,Color("fff2bc"),.48 if heavy else .34)
	Marks.burst(self,e.position+Vector3.UP*minf(e.tall*.52,1.67),"sparks",1.64 if heavy else .86)
	hud.number(e.position+Vector3.UP*minf(e.tall*.63,2.2),str(int(amount)),heavy)
	g.quake=.082 if heavy else .024

func hurt():
	Marks.flash(h.body,RED)
	hud.blood=.35

func missile(m):
	var n
	match m.kind:
		"rain":
			n=Lib.make("forest_nature/rock_1_a_color1",1.02)
			m.effect=Marks.ground(m,"circle",m.dest,0.,2.02,90.,RED)
		"bomb":
			n=Lib.make("platformer/bomb_a_red",.8)
			m.effect=Marks.ground(m,"circle",m.dest,0.,2.85,90.,RED)
			Marks.flame(n,.38)
		"wave":
			Marks.wave(m,m.position,14.5,1.61,Color("ff5b31"),.52)
			return
		"knife","arrow","piercer":
			n=Lib.make("adventurers_2.0/dagger" if m.kind=="knife" else "adventurers_2.0/arrow_bow")
			n.scale*=1.55
			n.basis=Basis.looking_at(m.velocity.normalized())*n.basis
			if m.kind=="knife": n.rotate_object_local(Vector3.RIGHT,-PI*.5)
		_:
			var deco=Make.new()
			deco.color=RED if m.kind=="shot" else Color("a25cff")
			deco.cut("glow",Vector3.ZERO,Make.star(.41,.49,7),.26)
			n=deco.node()
	m.model=n
	m.add_child(n)

func fly(m):
	if m.kind in ["shot","pull"]: m.model.rotate_z(.21)
	if m.kind in ["bomb","rain"]: m.effect.fill=m.t/m.lifetime

func sent(m):
	m.effect.queue_free()
	Marks.glow(m.model,BLUE,.47)

func prize(item,id):
	var m=Make.new()
	m.color=Court.INK
	m.turned("paint",Vector3.ZERO,[[.69,0],[.56,.18],[.41,.36],[.59,.49],[0,.5]],12)
	m.color=GOLD
	m.ring("gold",Vector3.UP*.48,.58,.057)
	m.cut("gold",Vector3.UP*1.3,Make.star(.68,.77,12),.15)
	m.color=Color("18335c")
	m.cut("paint",Vector3(0,1.3,.11),Make.circle(.48),.14)
	m.color=Color("7fffd4") if id>=0 else GOLD
	m.cut("glow",Vector3(0,1.3,.22),Make.shape(["star","circle","moon","diamond","cross","heart","sun"][id],.34),.08)
	item.add_child(m.node())

func open_gate():
	court.paint.set_shader_parameter("lava",100.)
	Marks.burst(self,g.gate.position+Vector3.UP,"magic",2.)

func win():
	crown=Lib.make("ultimaterpg/crown2",.49)
	h.add_child(crown)
	crown.position=Vector3.UP*1.62
	Marks.burst(self,h.position+Vector3.UP*2.,"stars",3.)

func frame(dt:float):
	court.frame()
	for item in g.audience.piles:
		if item.age<0.: continue
		var p:Node3D=item.node
		p.get_child(1).visible=p.position.distance_squared_to(g.cam.position)>2.56
	for missile_ in g.shots:
		if missile_.model:
			missile_.model.visible=missile_.position.distance_squared_to(g.cam.position)>1.69
	if g.state=="won":
		confetti-=dt
		if confetti<=0:
			confetti=.27
			Marks.burst(self,h.position+Vector3(2.3*cos(g.clock*9.),1.7+sin(g.clock*4.),.66),"stars",1.55)
		crown.position.y=1.62+.25*maxf(0.,g.waiting-1.5)
		if g.waiting<2.32: Lib.play(h.body,"idle",.26)
	if links:
		var point:=Vector3.UP*.74
		var down:=blade.global_basis.inverse()*Vector3.DOWN
		var force:float=clampf(1.-absf(h.elapsed-h.impact)*4.2,0.,1.) if h.action in ["heavy","cut"] else 0.
		for i in links.size():
			var k:=float(i)/8.
			var ang:=k*(1.-force)*2.25
			var delta:=Vector3(sin(ang)*.6,cos(ang),sin(ang)*.64).lerp(down.normalized(),k*(1.-force)*.64)
			point+=delta.normalized()*(.24 if i==8 else .121+.057*force)
			links[i].position=point
	footstep-=dt
	if h.is_on_floor() and h.velocity.length()>2.3 and footstep<=0.:
		var wet:bool=g.flooring.water(h.position)
		footstep=.21
		Marks.burst(self,h.position+Vector3.UP*(.42 if wet else .03),"splash" if wet else "dust",.42 if wet else .29)
	hud.update_game(dt)
	trail-=dt
	if is_instance_valid(slash):
		slash.visible=trail>0.
		slash.rotation.y=trail*4.-.4
		slash.scale=Vector3.ONE*(.92+(.2-maxf(0.,trail))*1.11)
	guard.visible=h.block
	insignia.visible=g.carried and h.action!="roll"
	insignia.position.y=.64+sin(g.clock*9.)*.03
	var depth:float=g.flooring.slope*h.position.z
	shadow.position.y=depth-h.position.y+.04
	var speed:float=h.velocity.length()
	if (h.action=="" or h.action=="cheer" and speed>1.) and not h.air:
		Lib.play(h.body,"block" if h.block else "run" if speed>3. else "walk" if speed>.52 else "idle",.084,clampf(speed/4.8,.68,1.32) if speed>.52 else 1.)
	for e in g.foes+g.fallen:
		var mode:String=e.mode
		if e.flash<=0 and e.flash>-.045: Marks.glow(e.body,Color.WHITE,0.)
		if mode=="dead" and .12<e.tilt() and e.tilt()<.15: Marks.glow(e.body,Color.WHITE,0.)
		if e.get_meta("prev","")!=mode:
			if mode=="dead": animate(e.body,"die",1.06)
			if mode=="dizzy": animate(e.body,"hit",.5)
			if mode=="roar": animate(e.body,"taunt",1.)
			if mode=="active": animate(e.body,"attack1" if e.move!="spin" else "heavy",.48)
			if mode=="dizzy": Marks.dizzy(e,e.tall+.23,e.duration)
			e.set_meta("prev",mode)
		if mode=="dead": e.body.scale=Vector3.ONE*maxf(.001,minf(1.,e.timer*1.84))
		if e.giant or e.tall>1.:
			var p:Vector3=g.cam.position
			var to:Vector3=h.position-p
			var mid:Vector3=e.position+Vector3.UP*e.tall*.45
			var near:Vector3=Geometry3D.get_closest_point_to_segment(mid,p,h.position+Vector3.UP)
			var behind:bool=to.dot(e.position-h.position)<-.2
			var cover:float=near.distance_to(mid)
			var fade:float=.71 if behind and cover<e.radius*1.36 else 0.
			if fade!=e.get_meta("fade",0.):
				e.set_meta("fade",fade)
				for mesh in e.get_meta("parts"): mesh.transparency=fade
		var blob=e.get_meta("shadow")
		blob.position.y=g.flooring.slope*e.position.z-e.position.y+.04
		e.body.visible=mode!="under"
		if mode=="under" and fmod(e.time,.13)<dt: Marks.burst(self,g.flooring.on(e.position),"dust",.55)
		if mode=="hunt" or mode=="rest":
			Lib.play(e.body,"fly" if e.wings>.45 else "run" if e.speed.length()>2. else "walk" if e.speed.length()>.4 else "idle",.11)
		var t:float=e.tilt()
		var turn:=.0
		var lean:=.0
		var twist:=.0
		if mode=="tell":
			var k:float=sin(PI*t*.88)
			if e.move=="feint": k=sin(PI*t*2.6)
			var beat:float=k*(1.+.13*sin((2+e.id%4)*PI*t))
			match e.move:
				"leap","rush","dive","dash","erupt": lean=-.37*beat
				"rain","shot","heal","fan","bomb","wave","burst","pull": lean=.32*beat
				_: turn=.88*beat*(1. if e.id%2 else -1.)
			twist=.23*beat*sin(e.id*4.55)
			if e.mode=="tell" and e.move!="erupt":
				e.body.scale=Vector3(1.+.07*beat,1.-.12*beat,1.+.07*beat)
		elif mode!="dead": e.body.scale=e.body.scale.lerp(Vector3.ONE,minf(1.,dt*18.))
		if mode=="rest": lean=-.19*sin(t*PI)
		if mode=="active" and e.move=="spin": turn=t*TAU*2.
		e.body.rotation=Vector3(lean,turn,twist)
		if is_instance_valid(e.marker):
			if mode=="tell":
				e.marker.rotation.y=e.rotation.y
				e.marker.position=g.flooring.on(e.aim if e.move in ["leap","dive","rain","bomb"] else e.position)
				e.marker.fill=t
			else:
				e.marker.queue_free()
				e.marker=null
