extends Node3D

const M = preload("res://kit/items_make.gd")
const Scene = preload("res://play/runaway_park/scenery.gd")
const Hud = preload("res://play/runaway_park/hud.gd")
const U = Vector3.UP
const Z = Vector3.ZERO
var g
var scene := Scene.new()
var hud := Hud.new()
var bold:Font
var keeper
var net
var apple
var pack
var models := []
var friends := []
var bees := []
var imps := []
var copies := []
var tracks := []
var foot
var warmth := 0.0
var audio := preload("res://play/runaway_park/sound.gd").new()
var shadows := []
var shade := ShaderMaterial.new()
var last_time := 0.0
var pant := 0.0
var bubbles
var wild_markers := []
var bones:Skeleton3D
var hand := -1
var back := -1
var players := []

func build(game,r):
	g = game
	bold = Lib.font("fonts/lilitaone-regular")
	scene.build(self)
	add_child(audio)
	shade.shader = preload("res://play/runaway_park/contact.gdshader")
	keeper = actor(g.me,g.KEEPER,1.77)
	bones = keeper.find_children("*","Skeleton3D",true,false)[0]
	for j in bones.get_bone_count():
		var bone := bones.get_bone_name(j).to_lower()
		if "hand" in bone and ("right" in bone or bone.ends_with(".r") or bone.ends_with("_r")) and "ik" not in bone and hand==-1:
			hand = j
		if "spine" in bone and back==-1:
			back = j
	_shadow(1.25)
	_gear()
	for i in 12:
		var a = g.wild[i]
		var n = actor(a.n,a.model,a.size)
		_tint(n,a.tint)
		_shadow(a.size*1.24)
		models.append(n)
		if i==10:
			var crown := M.new()
			crown.color = Color("ffce26")
			crown.turned("gold",U*(a.size-.1),[[.09,0],[.21,.22],[.19,.24],[.15,.13],[0,.1]],8)
			scene._add(crown,Z,Basis.IDENTITY,a.n)
		var copy = actor(g.me,a.model,.68)
		_tint(copy,a.tint)
		copy.visible = false
		copies.append(copy)
	for n in g.flock.twins:
		var lookalike = actor(n,g.wild[10].model,.91)
		_tint(lookalike,g.wild[10].tint)
		imps.append(lookalike)
	for a in g.flock.bees:
		bees.append(actor(a.n,"ultimate_platformer/bee",.81))
	for j in 6:
		var p = g.land.visitors[j]
		p.rotate_y(2.28)
		friends.append(actor(p,"ultimate_animated_characters/"+["casual_male","casual3_female","casual2_male","casual_female","casual3_male","casual2_female"][j],1.7))
	_transport()
	var foam := M.new()
	foam.color = Color("d8fffb")
	for j in 3:
		foam.ring("paint",Vector3.RIGHT.rotated(U,j*2.1)*.31+U*.015,.2+j*.12,.026,18)
	bubbles = scene._add(foam)
	for i in 3:
		var braid := M.new()
		braid.color = Color("ffca3d")
		braid.ring("glow",Z,.75,.028,24)
		wild_markers.append(scene._add(braid))
	foot = _print_mesh()
	add_child(hud)
	hud.setup(g,self)

func actor(parent,id,h):
	var a := Lib.make(id,h)
	parent.add_child(a)
	Lib.play(a,"idle")
	for player in a.find_children("*","AnimationPlayer",true,false):
		if player is AnimationPlayer:
			player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
			players.append([a,player])
			player.advance(0)
	return a

func _shadow(size):
	var plane := PlaneMesh.new()
	plane.size = Vector2.ONE*size
	var shadow = scene._mesh(plane,shade,Z)
	shadow.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	shadows.append(shadow)

func _plant(i:int,p:Vector3):
	var s:MeshInstance3D = shadows[i]
	if not g.near(p,22) or i>0 and not g.wild[i-1].n.visible:
		s.visible = false
		return
	var ray := PhysicsRayQueryParameters3D.create(p+U*.25,p-U*5,1)
	var hit := get_world_3d().direct_space_state.intersect_ray(ray)
	s.visible = not hit.is_empty() and hit.normal.y>.6
	if s.visible:
		s.transform = Transform3D(Basis(Quaternion(U,hit.normal)),hit.position+hit.normal*.054)

func _tint(a,color):
	for m in a.find_children("*","MeshInstance3D",true,false):
		for j in m.mesh.get_surface_count():
			var mat = m.get_active_material(j)
			if mat is StandardMaterial3D:
				mat = mat.duplicate()
				mat.albedo_color *= Color.from_hsv(color,.28,1.0)
				m.set_surface_override_material(j,mat)

func _gear():
	var m := M.new()
	m.color = Color("a5552a")
	m.tube("wood",Vector3(0,-.32,0),Vector3(0,1.12,0),.046)
	m.color = Color("f5aa22")
	m.tube("paint",Vector3(0,.9,0),Vector3(0,1.14,0),.07)
	m.color = Color("f95135")
	m.ring("paint",Transform3D(Basis(Vector3.RIGHT,PI/2),U*1.53),.45,.047)
	m.color = Color("fffadd")
	for i in 12:
		var a := TAU*i/12.0
		var p := U*1.53+Vector3(.445*cos(a),.445*sin(a),0)
		for j in 4:
			var b := a+0.28
			var q := U*1.53+Vector3(.44*cos(b)*(1-(j+1)*.2),.44*sin(b)*(1-(j+1)*.2)-.042*(j+1),.145*(j+1))
			m.tube("cloth",p,q,.012,4)
			p = q
			a = b
	for i in range(1,5):
		m.ring("cloth",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3(0,1.53-.042*i,.145*i)),.44*(1-i*.2),.012,12)
	net = scene._add(m,Vector3(.36,.81,-.12),Basis.IDENTITY,g.me)
	m = M.new()
	m.color = Color("d7823c")
	m.turned("wood",Z,[[0,0],[.24,0],[.37,.48],[.32,.48],[.24,.12],[0,.12]],14)
	m.color = Color("fece69")
	for i in 5:
		m.ring("wood",U*(.08+.097*i),.26+.026*i,.021,14)
	m.color = Color("dc5933")
	m.ring("paint",U*.44,.36,.05,14)
	pack = scene._add(m,Vector3(0,.58,.36),Basis.IDENTITY,g.me)
	apple = actor(g.me,"ultimatefood/apple",.39)
	apple.position = Vector3(-.41,.71,-.15)

func _transport():
	for cart in g.carts:
		var m := M.new()
		scene._box(m,"1f7585",U*.43,Vector3(1.68,.41,2.35))
		scene._box(m,"ffca39",Vector3(0,.78,-.75),Vector3(1.7,.41,.84))
		scene._box(m,"ffca39",Vector3(0,.68,.82),Vector3(1.7,.36,.74))
		scene._box(m,"663e36",Vector3(0,.66,.06),Vector3(1.42,.24,.68),Basis.IDENTITY,"paint")
		scene._box(m,"b76337",Vector3(0,.92,.37),Vector3(1.4,.56,.18),Basis(Vector3.RIGHT,.13),"paint")
		scene._box(m,"26384a",Vector3(0,.41,-1.24),Vector3(1.84,.16,.18),Basis.IDENTITY,"paint")
		m.color = Color("26384a")
		m.tube("metal",Vector3(0,.88,-.71),Vector3(0,1.22,-.44),.055)
		m.ring("paint",Transform3D(Basis(Vector3.RIGHT,.6),Vector3(0,1.22,-.44)),.24,.038)
		for s in [-1,1]:
			scene._box(m,"e13428",Vector3(s*.59,.69,1.2),Vector3(.39,.19,.11),Basis.IDENTITY,"shiny")
			scene._box(m,"fff5ce",Vector3(s*.33,.815,.83),Vector3(.15,.13,.67),Basis.IDENTITY,"paint")
			for f in [-1,1]:
				var p := Vector3(.77*s,.34,.74*f)
				m.color = Color("24314a")
				m.tube("paint",p,p+Vector3(.26*s,0,0),.345)
				m.color = Color("f4e2b0")
				m.tube("paint",p,p+Vector3(.3*s,0,0),.185)
			m.ball("gold",Vector3(.51*s,.8,-1.18),.116)
		scene._add(m,Z,Basis.IDENTITY,cart)
	var cab := M.new()
	scene._box(cab,"e44729",Z,Vector3(2.35,.3,2.35))
	for s in [-1,1]:
		for j in [-1,1]:
			scene._box(cab,"f8d496",Vector3(s,1.2,j),Vector3(.13,2.4,.13))
		scene._box(cab,"ef4b32",Vector3(s,.49,0),Vector3(.16,.78,2.22))
	scene._box(cab,"ee5234",U*2.4,Vector3(2.36,.29,2.3))
	scene._box(cab,"334858",U*3,Vector3(.13,1.3,.13))
	scene._add(cab,Z,g.land.ds[4].b,g.car)
	var m := M.new()
	m.color = Color("2c3f49")
	var p:Vector3 = g.car_at(0)+U*3.55
	for i in range(1,25):
		var q:Vector3 = g.car_at(i/24.0)+U*3.55
		m.tube("metal",p,q,.055)
		p = q
	var tower:Vector3 = g.car_at(.375)+U*3.55
	var top:Vector3 = tower-g.land.ds[4].b.x*1.85
	var foot_point:Vector3 = g.land.land(top)-U*.38
	m.tube("metal",foot_point,top,.22)
	m.tube("metal",top,tower,.14)
	m.tube("metal",top-U*1.22,tower,.095)
	m.color = Color("ffb82e")
	m.tube("metal",foot_point,foot_point+U*1.68,.29)
	m.color = Color("2c3f49")
	for pt in g.lift:
		var q:Vector3 = pt-g.land.ds[4].b.x*1.56
		m.tube("metal",q-U*.4,q+U*4.21,.19)
		m.tube("metal",q+U*4.21,pt+U*4.21,.12)
		m.tube("metal",q+U*3.27,pt+U*4.21,.08)
		m.color = Color("ffc128")
		m.ring("paint",Transform3D(Basis(Vector3.BACK,PI/2),pt+U*4.21),.32,.07)
		m.color = Color("2c3f49")
	scene._add(m)

func effect(kind:String,p:Vector3):
	audio.event(kind)
	match kind:
		"catch","pick","safe","unload":
			M.sparkle(self,p,Color("ffce31"),1.35)
		"hurt":
			M.bits(self,p,Color("ff413a"))
		"stun":
			M.sparkle(self,p,Color("ecfc54"))
		"dust","dash":
			M.puff(self,p,Color("f7dc9d"),.6)

func _print_mesh():
	var m := M.new()
	m.color = Color("855333")
	m.ball("clay",U*.02,.126,.14,8)
	for j in 3:
		m.ball("clay",Vector3((j-1)*.114,.03,-.15+.05*abs(j-1)),.056,.18,6)
	return m.mesh()

func track(a):
	var k:int = g.wild.find(a)
	if k in [5,6,8] or a.n.position.distance_to(a.last)>3:
		return
	var f := MeshInstance3D.new()
	f.mesh = foot
	f.position = a.n.position+U*.012
	f.rotation.y = a.n.rotation.y
	add_child(f)
	tracks.append([f,g.t+5])

func show_play():
	var elapsed:float = g.t-last_time
	last_time = g.t
	audio.tick(elapsed)
	_plant(0,g.me.position)
	for header in scene.headers:
		var eye:Vector3 = header.to_local(g.cam.position)
		var body:Vector3 = header.to_local(g.me.position)
		var min_y := 2.04 if header.get_parent()!=self else 2.9
		header.visible = absf(eye.x)>3.6 or (absf(eye.z)>1.32 and eye.z*body.z>0) or eye.y<min_y
	pant -= elapsed
	if g.speed>2 and g.me.is_on_floor() and g.ride==-1 and not g.sneak and pant<0:
		pant = .24
		M.puff(self,g.me.position,Color("fff4c2"),.32)
	var dusk := smoothstep(.53,.96,g.t/g.duration)
	if absf(dusk-warmth)>.015:
		warmth = dusk
		scene.sun.light_color = Color("fff1cb").lerp(Color("ffad6c"),dusk)
		scene.sun.rotation.x = -.96+.63*dusk
		scene.env.fog_light_color = Color("a0e2f5").lerp(Color("ffad99"),dusk)
		scene.env.sky.sky_material.set_shader_parameter("horizon",Color("fff3c9").lerp(Color("ff9656"),dusk))
		scene.env.sky.sky_material.set_shader_parameter("zenith",Color("239eec").lerp(Color("7a64a8"),dusk))
	var anim := "idle"
	if g.daze>0: anim="hit"
	elif g.ride>=0: anim="drive"
	elif g.dash>0: anim="sprint"
	elif g.swing>0.23: anim="attack1"
	elif not g.me.is_on_floor() and g.cable<0: anim = "jump" if g.me.velocity.y>0 else "fall"
	elif g.speed>0.55: anim = "sneak" if g.sneak else ("walk" if g.speed<3.5 else "run")
	Lib.play(keeper,anim,.09,1.36 if anim in ["run","sprint"] else 1.0)
	keeper.position.y = .48 if g.ride>=0 else 0.0
	keeper.scale.y = .78 if g.sneak else 1.0
	keeper.visible = g.boom>1.15
	pack.visible = g.ride<0 and keeper.visible
	net.visible = g.ride<0 and keeper.visible and g.loadout.is_empty()
	apple.visible = g.fruit and g.ride<0 and keeper.visible
	var sw := clampf((.64-g.swing)/.6,0,1)
	var ease := sin(PI*sw)
	net.rotation = Vector3(.19-1.72*ease+clampf(g.dash*2,0,.47),.35+1.7*ease*(sw-.5),-.39+.52*ease)
	net.position.y = (.72 if g.sneak else .86)+sin(g.t*9)*.042
	var pose:Transform3D = g.me.global_transform.affine_inverse()*bones.global_transform
	if hand>=0:
		net.position = pose*bones.get_bone_global_pose(hand).origin
	if back>=0:
		pack.position = pose*bones.get_bone_global_pose(back).origin+Vector3(0,-.23,.32)
	while tracks and tracks[0][1]<g.t:
		tracks.pop_front()[0].queue_free()
	for i in 12:
		var a = g.wild[i]
		_plant(i+1,a.n.position)
		copies[i].visible = i in g.loadout and keeper.visible
		if copies[i].visible:
			copies[i].position = (pack.position+Vector3(0,.32,.04) if g.ride<0 else Vector3(0,.93,.82))
			if g.loadout.size()>1:
				copies[i].position.x = .24*(g.loadout.find(i)*2-1)
			copies[i].rotation.y = PI
		var move:String = "walk" if a.fast else "idle"
		if a.state=="sleep": move="sleep"
		if a.state=="wind": move="attack1"
		if a.state=="rest": move="hit"
		if i==8: move="fly"
		if a.saved or i==g.latch: move="cheer"
		if g.near(a.n.position,12) and int((g.t+i)/4.0)!=int((g.t+i-elapsed)/4.0) and not a.saved and a.n.visible:
			audio.play("bark",.73+.11*i,-11)
		if g.near(a.n.position,32):
			Lib.play(models[i],move,.12,1.5 if a.fast else 1.0)
			models[i].rotation.z = 1.35 if move=="sleep" else 0.0
			models[i].position.y = a.size*.42 if move=="sleep" else 0.0
	for j in 6:
		var open:bool = g.latch>=0 and g.wild[g.latch].home==j
		scene.doors[j].rotation.y = lerp_angle(scene.doors[j].rotation.y,1.41 if open else 0.0,1-exp(-12*elapsed))
		if g.near(friends[j].global_position,15):
			Lib.play(friends[j],"wave" if g.near(friends[j].global_position,6) else "idle")
	for j in bees.size():
		if g.near(bees[j].global_position,32):
			Lib.play(bees[j],"attack1" if g.flock.bees[j].state=="wind" else "fly")
	for pair in players:
		if pair[0].is_visible_in_tree() and g.near(pair[0].global_position,32):
			pair[1].advance(elapsed)
	var diver = g.wild[6]
	bubbles.visible = not diver.saved and diver.n.visible and g.latch!=6
	if bubbles.visible:
		bubbles.position = diver.n.position
		bubbles.position.y = g.land.lake.y-.392
		bubbles.rotation.y = g.t
		bubbles.scale = Vector3.ONE*(.86+.19*sin(g.t*7))
		if diver.state=="dive" and g.near(bubbles.position,15) and g.sim%18==0:
			M.puff(self,bubbles.position,Color("d4fffc"),.38)
	for j in 3:
		var part = g.parts[j]
		wild_markers[j].visible = not part.freeze
		wild_markers[j].position = part.position-U*.32
		wild_markers[j].scale = Vector3.ONE*(1+.11*sin(g.t*5))
	scene.snare.visible = g.trap>=0 and not g.wild[5].saved and g.latch!=5 and 5 not in g.loadout
	if scene.snare.visible:
		scene.snare.position = g.pins[g.trap].position
		scene.snare.scale.y = 1.0 if g.wild[5].held else .19
	scene.barrier.rotation.z = 0.0 if g.shut else 1.42
	hud.update_screen()
