extends Node3D

const Make=preload("res://kit/items_make.gd")
const Marks=preload("res://kit/marks.gd")
const U=Vector3.UP
const R=Vector3.RIGHT
const B=Vector3.BACK
const HERO="knight/knight_for_game_project_old_8551c2af"
const SWORD="sword/sword_e0212152"
const SHIELD="shield/shield_a2f8f755"
const STAFF="rpg_characters/cleric_staff"
const CHEST="fantasy_props_megakit/chest_wood"
const SKULL="skull/skull_152ed467"
const POLE="fantasy_weapons_bits/halberd"
const STATUE="statue/angel_statue_ad7d6f9a"
const PEOPLE={"Orra":"golem/golem_t_pose_55583851","Veyr":"ultimatemodularcharacters/king","Drifter":"zombie/zombie_73ef58af","Beadle":HERO,"Widow":"spider/spider_enemy_427ddd9d","Chanter":"rpg_characters/cleric","Teeth":CHEST}
const AMBER=Color("ffae52")
const BLUE=Color("62eaff")
const BRASS=Color("b47539")
const BLOOD=Color("bd2134")
const BLACK=Color("222739")
var g
var h
var figure
var light
var halo
var sword
var glaive
var pool
var hud
var handles:={}
var lids:={}
var icons:={}
var port:={}
var silks:={}
var fangs
var cape
var suit
var collar_bone
var cloak
var cinder
var warnings:={}
var overlays:={}
var grave
var trail
var trail_age:=0.0
var relic_light
var water_wake:=0.0


func start(game):
	g=game
	h=g.hero
	lighting()
	figure=model(h,HERO,1.78)
	sword=hold(figure,SWORD,1.34)
	glaive=hold(figure,POLE,2.15)
	hold(figure,SHIELD,0.81,true)
	mantle()
	for e in g.enemies:
		e.skin=model(e,PEOPLE[e.kind],e.tall)
		if e.rest_mode=="hang":
			var silk=MeshInstance3D.new()
			var thread=CylinderMesh.new()
			thread.height=1
			thread.top_radius=0.01
			thread.bottom_radius=0.021
			silk.mesh=thread
			silk.material_override=g.abbey.art.pale
			e.add_child(silk)
			silks[e]=silk
			var length=6.36
			for id in g.abbey.lower:
				if g.where(id).distance_to(e.home)<8:length=3.36
			silk.scale.y=length
			silk.position.y=length/2+0.56
		if e.kind=="Teeth":
			var teeth=Make.new()
			teeth.color=Color("eedda9")
			for i in range(-7,8):
				var p=Vector3(i*0.095,0.43,-0.49)
				teeth.tube("shiny",p,p+U*(0.27 if i%2 else 0.19),0.056,5,0.003)
				teeth.tube("shiny",p+U*0.39,p+U*0.17,0.05,5,0.003)
			teeth.color=BLOOD
			teeth.tube("paint",Vector3(0,0.52,-0.31),Vector3(0,0.32,-1.1),0.093,8,0.063)
			fangs=teeth.node()
			e.skin.add_child(fangs)
		if e.kind=="Orra":
			var stone=ShaderMaterial.new()
			stone.shader=preload("res://play/sunken_crypts/salt.gdshader")
			stone.set_shader_parameter("stone",g.abbey.art.pale.albedo_texture)
			for mesh in e.skin.find_children("*","MeshInstance3D",true,false):
				mesh.material_override=stone
			shine(e,U*2.4-B*1.2,AMBER,2.0,5)
		if e.kind=="Veyr":
			corona(e)
			recolor(e.skin,Color("d1cbfa"))
			hold(e.skin,SWORD,2.55)
			hold(e.skin,STAFF,2.85,true)
		if e.kind=="Beadle":
			hold(e.skin,POLE,2.43)
			recolor(e.skin,Color("ad694a"))
		if e.kind=="Chanter":hold(e.skin,STAFF,1.94)
	for n in g.loose:model(n,SKULL,0.36,-U*0.18)
	for id in g.gates:gate(id)
	for id in g.features:feature(id,g.features[id].node)
	if g.ghost_wall:
		var panel=MeshInstance3D.new()
		var mesh=BoxMesh.new()
		mesh.size=Vector3(6,6.6,0.07)
		panel.mesh=mesh
		panel.position.y=3.25
		panel.material_override=Lib.surface(g.abbey.brick,null,3)
		g.ghost_wall.add_child(panel)
		Marks.flame(g.ghost_wall,0.6,BLUE)
	platform()
	pool=g.abbey.art.pool_top
	grave=Marks.flame(g.grave,1.24,BLUE)
	hud=preload("res://play/sunken_crypts/hud.gd").new()
	hud.g=g
	add_child(hud)

func lighting():
	var world=WorldEnvironment.new()
	var env=Environment.new()
	world.environment=env
	env.background_mode=Environment.BG_COLOR
	env.background_color=Color("284266")
	env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color=Color("9cb9eb")
	env.ambient_light_energy=0.51
	env.tonemap_mode=Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure=1.12
	env.fog_enabled=true
	env.fog_light_color=g.abbey.art.mist
	env.fog_light_energy=0.55
	env.fog_density=0.019
	env.fog_aerial_perspective=0
	env.ssao_enabled=true
	env.ssao_radius=1.22
	env.ssao_intensity=3.4
	env.ssao_power=1.9
	env.ssao_light_affect=0.65
	env.glow_enabled=true
	env.glow_blend_mode=Environment.GLOW_BLEND_MODE_ADDITIVE
	env.glow_intensity=0.63
	env.glow_hdr_threshold=0.85
	env.adjustment_enabled=true
	env.adjustment_contrast=1.09
	env.adjustment_saturation=0.99
	add_child(world)
	light=OmniLight3D.new()
	light.shadow_enabled=true
	light.light_color=Color("afdfff")
	light.light_energy=1.8
	light.omni_range=11
	add_child(light)
	halo=OmniLight3D.new()
	halo.light_color=Color("ffb060")
	halo.light_energy=0.95
	halo.omni_range=4.2
	add_child(halo)

func model(parent,words,tall,at=Vector3.ZERO,yaw=0.0):
	var node=Lib.make(words,tall)
	parent.add_child(node)
	node.position=at
	node.rotation.y=yaw
	return node

func recolor(n,col):
	for m in n.find_children("*","MeshInstance3D",true,false):
		for i in m.mesh.get_surface_count():
			var mat=m.get_active_material(i)
			if mat is StandardMaterial3D:
				var dupe=mat.duplicate()
				dupe.albedo_color*=col
				m.set_surface_override_material(i,dupe)

func hold(n,words,size,left=false):
	var bones=n.find_children("*","Skeleton3D",true,false)[0]
	for i in bones.get_bone_count():
		var k=bones.get_bone_name(i).to_lower()
		var side="left" if left else "right"
		if ("hand" not in k and "wrist" not in k) or ("finger" in k or "thumb" in k) or (side not in k and not k.ends_with("_"+side[0]) and not k.ends_with("."+side[0])):continue
		var a=BoneAttachment3D.new()
		bones.add_child(a)
		a.bone_idx=i
		var t=n.global_transform.affine_inverse()*bones.global_transform
		var rest=t*bones.get_bone_global_rest(i)
		var grip=Node3D.new()
		a.add_child(grip)
		var turn=Basis(R,-PI/2)
		var obj=model(grip,words,size)
		if words==SHIELD:
			var before=t*bones.get_bone_global_rest(bones.get_bone_parent(i))
			var arm=(rest.origin-before.origin).normalized()
			turn=Basis.looking_at((U-arm*arm.y).normalized(),-arm)
			obj.position=Vector3(0,-size*0.5,-0.081)
		else:
			obj.position.y=-size*(0.39 if words in [POLE,STAFF] else 0.14)
		grip.basis=rest.basis.inverse()*turn
		if words==SWORD:
			obj.rotate_x(-0.29)
			obj.rotate_z(-0.29)
		return a
	return null

func mantle():
	suit=figure.find_children("*","Skeleton3D",true,false)[0]
	collar_bone=suit.find_bone("mixamorig_Neck_032")
	cape=MeshInstance3D.new()
	var cloth=PlaneMesh.new()
	cloth.size=Vector2(0.73,1.18)
	cloth.orientation=PlaneMesh.FACE_Z
	cloth.subdivide_width=26
	cloth.subdivide_depth=15
	cape.mesh=cloth
	cloak=ShaderMaterial.new()
	cloak.shader=preload("res://play/sunken_crypts/cloth.gdshader")
	cape.material_override=cloak
	figure.add_child(cape)
	cape.position=Vector3(0,0.865,0.134)
	var pin=Make.new()
	pin.color=BLOOD.darkened(0.36)
	pin.ring("cloth",Vector3(0,1.469,0),0.19,0.071)
	pin.color=BRASS
	pin.ring("gold",Vector3(0,1.483,0),0.24,0.013)
	cinder=pin.node()
	figure.add_child(cinder)

func corona(e):
	var m=Make.new()
	var disk=Vector3(0,2.7,0.39)
	m.color=Color("e67736")
	m.ring("glow",Transform3D(Basis(R,PI/2),disk),0.7,0.017,36)
	m.color=BRASS
	m.ring("gold",Transform3D(Basis(R,PI/2),disk),0.78,0.043,36)
	for i in 21:
		var dir=U.rotated(B,TAU*i/21)
		m.tube("gold",disk+dir*0.73,disk+dir*(1.14 if i%3==0 else 0.92),0.062,6,0.001)
	e.add_child(m.node())
	relic_light=shine(e,disk,Color("ff501d"),2.1,5.4)

func gate(id):
	var node=g.gates[id]
	var m=Make.new()
	var ornate=id=="Names"
	m.color=Color("513437")
	if ornate:
		m.planks(Vector3(0,3.14,0),5.98,6.28,0.29,16)
	for k in range(-7,8):
		m.color=BRASS if k%4==0 else Color("454458")
		m.tube("metal",Vector3(k*0.395,0,0),Vector3(k*0.395,6.25,0),0.086,7)
	for y in [0.21,1.0,3.17,5.27,6.1]:
		m.color=BRASS
		m.box("gold",Vector3(0,y,0),Vector3(6,0.125,0.41))
	for z in [-1,1]:
		var mid=Vector3(0,2.64,z*0.24)
		m.color=BLACK
		m.cut("metal",mid,Make.circle(1.41,32),0.17)
		m.color=BRASS
		m.ring("gold",Transform3D(Basis(R,PI/2),mid+B*z*0.11),1.26,0.083,40)
		m.cut("gold",mid+B*z*0.12,Make.star(1.04,0.54,12),0.08)
		m.color=AMBER if ornate else BLUE
		m.cut("glow",mid+B*z*0.18,Make.circle(0.39,20),0.064)
		m.color=BLACK
		m.cut("metal",mid+B*z*0.23,Make.star(0.32,0.53,4),0.05)
	port[id]=m.node()
	node.add_child(port[id])
	if ornate:
		for k in [-1,1]:
			var p=Vector3(k*2.25,0,-1.15)
			model(node,STATUE,3.45,p)
			shine(node,p-B*0.7+U*1.4,AMBER,2.6,6)

func shine(node,p,c,power,dist):
	var l=OmniLight3D.new()
	l.light_color=c
	l.light_energy=power
	l.omni_range=dist
	node.add_child(l)
	l.position=p
	l.distance_fade_enabled=true
	l.distance_fade_begin=22
	l.distance_fade_length=5
	return l

func platform():
	var m=Make.new()
	m.color=Color("473331")
	m.base=Transform3D(Basis(R,PI/2),Vector3.DOWN*0.17)
	m.planks(Vector3.ZERO,4.76,4.76,0.34,11)
	m.base=Transform3D.IDENTITY
	m.color=BRASS
	for k in [-1,1]:
		m.box("metal",Vector3(k*2.36,-0.22,0),Vector3(0.14,0.43,4.8))
		m.box("metal",Vector3(0,-0.22,k*2.36),Vector3(4.8,0.43,0.14))
		for z in [-1,1]:
			var p=Vector3(k*2.13,0,z*2.13)
			m.tube("metal",p,p+U*15,0.061)
			for i in 25:m.tube("metal",p+U*0.58*i,p+U*(0.58*i+0.08),0.091,6)
	m.ring("gold",U*0.028,1.77,0.05,40)
	g.hoist.add_child(m.node())

func feature(id,n):
	var m=Make.new()
	if id.ends_with("fire"):
		m.color=BLACK
		m.turned("metal",Vector3.ZERO,[[0.69,0],[0.7,0.14],[0.45,0.28],[0.23,0.44],[0.52,0.57],[0.63,0.83],[0.51,0.8],[0.25,0.62]])
		m.color=BRASS
		for y in [0.17,0.73,0.84]: m.ring("gold",U*y,0.62,0.047)
		for i in 9:
			var p=B.rotated(U,i*TAU/9)*0.59
			m.tube("gold",p+U*0.72,p*1.2+U*(1.26 if i%2 else 1.04),0.066,6,0.005)
		var flame=Marks.flame(n,1.7,AMBER)
		flame.position.y=0.75
		shine(n,U*1.49,AMBER,4.3,8)
	elif id in ["Sun","Tide","Hush"]:
		lids[id]=model(n,CHEST,0.86,Vector3.ZERO,PI)
		var c=AMBER if id=="Sun" else BLUE
		icons[id]=model(n,"fantasy_props_megakit/key_gold",0.09,U*1.4)
		icons[id].rotation.x=PI/2
		Marks.glow(icons[id],c,0.9)
		shine(n,U*1.35,c,3.7,6.8)
		return
	elif id in ["Drain","Chain","Call"]:
		m.color=BLACK
		m.turned("metal",Vector3.ZERO,[[0.55,0],[0.54,0.15],[0.28,0.4],[0.32,0.89],[0.47,0.98]])
		m.color=BRASS
		m.ring("gold",U*0.94,0.45,0.06)
		var lever=Make.new()
		lever.color=BRASS
		lever.tube("gold",Vector3.ZERO,U*1.02,0.085)
		lever.color=BLOOD
		lever.tube("paint",U*1.05-B*0.34,U*1.05+B*0.34,0.13)
		handles[id]=lever.node()
		n.add_child(handles[id])
		handles[id].position.y=0.96
		handles[id].rotation.z=0.81
		shine(n,U*1.66,AMBER,2.25,5)
	elif id=="Smith":
		var man=model(n,"rpg_characters/monk",1.74,Vector3.ZERO,g.abbey.sign_x*PI/4)
		Lib.play(man,"talk")
		m.color=BRASS
		for i in 14:
			var p=B.rotated(U,i*TAU/14)*1.03
			m.tube("metal",p,p+U*2.19,0.049)
			m.tube("metal",p+U*2.19,U*2.76,0.044)
		for y in [0.12,1.17,2.19]:m.ring("gold",U*y,1.03,0.069,28)
		shine(n,U*1.96,AMBER,1.35,6)
	else:return
	n.add_child(m.node())

func use(id):
	if id in lids:
		Lib.play(lids[id],"open")
		icons[id].hide()

func shot(n,mine):
	var m=Make.new()
	var col=BLUE if mine else Color("ff473e")
	m.color=col
	m.cut("glow",Vector3.ZERO,Make.star(0.22,0.48,5),0.22)
	n.add_child(m.node())
	shine(n,Vector3.ZERO,col,1.9,3.2)

func slash(heavy,reach):
	if trail:trail.queue_free()
	var m=Make.new()
	m.color=AMBER if heavy else BLUE
	for i in 14:
		var p=-B.rotated(U,(i-7)*0.184)*reach
		var t=-B.rotated(U,(i-6)*0.184)*reach
		m.tube("glow",p+U*(0.56+i*0.058),t+U*(0.62+i*0.058),sin(i*PI/14)*0.042+0.003,5)
	trail=m.node()
	add_child(trail)
	trail.transform=h.transform
	trail_age=0.145

func animate():
	var clip="idle"
	var speed=1.0
	var run=h.velocity.slide(U).length()
	if g.lost>0:clip="die"
	elif g.win>0:clip="cheer"
	elif h.stun>0:clip="hit"
	elif h.mode:
		clip={"heavy":"heavy","cut":"attack"+str(h.combo),"cast":"cast","jump":"jump","roll":"roll","drink":"eat","draw":"pick"}[h.mode]
		var player=Lib._player(figure)
		speed=player.get_animation(Lib.can(figure,clip)).length/h.duration
	elif h.guarding:clip="block"
	elif run>0.26:
		clip="run" if run>2 else "walk"
		speed=clampf(run/(3.1 if run>2 else 1.15),0.56,1.55)
	Lib.play(figure,clip,0.068,speed)
	figure.visible=h.camera_d>1.25
	cape.visible=h.camera_d>1.65
	cape.scale.y=0.31 if clip in ["roll","die"] else 1.0
	cinder.visible=cape.visible
	var flowing=clampf(run*0.24,0,1)
	cloak.set_shader_parameter("flow",flowing)
	if collar_bone>=0:
		var attach=figure.global_transform.affine_inverse()*suit.global_transform*suit.get_bone_global_pose(collar_bone)
		var pin=attach.origin-Vector3(0,0.045,0)
		cinder.position=pin-U*1.469
		cape.position=pin-U*0.60*cape.scale.y+B*0.132
		cape.rotation.x=-clampf(-pin.z,0,0.66)
	if sword:sword.visible=not h.glaive
	if glaive:glaive.visible=h.glaive

func foe(e):
	var name_=e.mode
	var speed=1.0
	var clip="idle"
	if e in silks:
		silks[e].visible=name_=="hang"
		e.skin.rotation.z=PI if name_=="hang" else 0.0
		e.skin.position.y=e.tall if name_=="hang" else 0.0
	if e.kind=="Veyr":
		relic_light.visible=not e.dead()
		relic_light.light_energy=4.0 if e.phase else 2.1
		for c in e.get_children():
			if c is MeshInstance3D:c.visible=not e.dead()
	if e.kind=="Teeth":
		fangs.visible=e.awake and not e.dead()
		clip="open" if e.awake else "idle"
		e.skin.position.y=absf(sin(g.time*7))*0.23 if e.awake and not e.dead() else 0.0
	elif name_ in ["feign","dead"]:clip="die"
	elif name_=="hang":clip="idle"
	elif name_=="wind" or name_=="lunge":
		clip={"rush":"attack2","sweep":"attack3","toll":"heavy","bolt":"cast","wait":"heavy","grasp":"cast"}.get(e.action,"attack1")
		var player=Lib._player(e.skin)
		var anim=Lib.can(e.skin,clip)
		if anim:speed=player.get_animation(anim).length*0.63/e.period
	elif name_=="stun" or e.flash>0:clip="hit"
	elif name_=="second":clip="cheer"
	elif e.velocity.slide(U).length()>0.2:clip="walk" if e.speed<2.3 else "run"
	Lib.play(e.skin,clip,0.12,speed)
	var c=Color("ff3418") if e.action in ["toll","grasp"] else (Color("72d9ff") if e.action=="sweep" else AMBER)
	if name_=="wind":
		if not warnings.has(e):
			var arc=rad_to_deg(acos(e.BLOWS[e.action][2]))*2
			var shape="circle" if arc>350 else "cone"
			if e.action in ["rush","bolt"]:shape="lane"
			warnings[e]=Marks.ground(e,shape,e.position,e.rotation.y,5.1 if e.action=="rush" else e.reach,1.3 if shape=="lane" else arc,c)
		warnings[e].position=e.position
		warnings[e].rotation.y=e.rotation.y
		warnings[e].fill=clampf(e.age/e.period,0,1)
	elif e in warnings:
		warnings[e].queue_free()
		warnings.erase(e)
	var tint=0 if name_!="wind" else (1 if e.age<e.period*0.8 else 2)
	if e.phase and tint==0:tint=3
	if e.flash>0:tint=4
	if overlays.get(e,0)!=tint:
		overlays[e]=tint
		Marks.glow(e.skin,[Color.WHITE,c,c,BLOOD,Color.WHITE][tint],[0.0,0.105,0.39,0.074,0.35][tint])

func tick(dt):
	animate()
	water_wake-=dt
	if water_wake<0 and h.is_on_floor() and h.velocity.slide(U).length()>1.3:
		water_wake=0.27
		for id in g.abbey.blue_arm:
			var p=h.position-g.where(id)
			if maxf(absf(p.x),absf(p.z))<g.abbey.rooms[id].rad:
				Marks.burst(self,h.position+U*0.1,"splash",0.45)
				Marks.wave(self,h.position,0.68,0.47,BLUE,0.069)
				break
	for e in g.enemies:
		if e.visible and e.position.distance_squared_to(h.position)<900:foe(e)
	light.position=h.position-h.basis.z*1.65+U*4.6
	halo.position=h.position+g.cam.basis.z*1.65+U*1.8+g.cam.basis.x
	for id in icons:
		icons[id].rotation.y+=dt*1.8
		icons[id].position.y=1.49+sin(g.time*3)*0.11
	for id in port:
		if g.open(id): port[id].position.y=move_toward(port[id].position.y,6.8,dt*8.46)
	for id in handles:
		if id in g.done: handles[id].rotation.z=move_toward(handles[id].rotation.z,-0.81,dt*3.9)
	if "Drain" in g.done:pool.position.y=move_toward(pool.position.y,g.where("Sluice").y+0.063,dt*0.35)
	if trail:
		trail_age-=dt
		if trail_age<=0:
			trail.queue_free()
			trail=null
	hud.queue_redraw()
