extends CharacterBody3D

const U=Vector3.UP
const Marks=preload("res://kit/marks.gd")
var g
var cam:Camera3D
var yaw=0.0
var tilt=-.32
var skin
var wet=false
var deep=false
var frozen=false
var air=1.0
var stroke=0.0
var grace=0.0
var flash=0.0
var climb=0.0
var from:Vector3
var to:Vector3
var normal:Vector3
var ferry_platform
var grip_offset=Vector3.ZERO
var zoom=5.0
var dead=0.0
var safe:Vector3
var shadow:MeshInstance3D
var turn=0.0
var on_span=false
var view:Vector3
var cam_query=PhysicsRayQueryParameters3D.new()
var art:Node3D
var act=0.0
var prop:Node3D
var force=Vector3.ZERO

func start(game,p:Vector3,face:Vector3):
	g=game
	Yard.me=self
	Yard.tall=1.48
	collision_layer=2
	collision_mask=1+8
	floor_snap_length=.29
	var hull=CollisionShape3D.new()
	var cap=CapsuleShape3D.new()
	cap.radius=.33
	cap.height=1.36
	hull.shape=cap
	hull.position.y=.68
	add_child(hull)
	art=Node3D.new()
	add_child(art)
	if !Lib.dark:
		skin=Lib.make("sushirestaurantkit/rabbit_blond",1.62)
		art.add_child(skin)
		satchel()
		shadow=MeshInstance3D.new()
		var disc=CylinderMesh.new()
		disc.top_radius=.39
		disc.bottom_radius=.39
		disc.height=.01
		var mat=StandardMaterial3D.new()
		mat.albedo_color=Color("29173866")
		mat.transparency=BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
		disc.material=mat
		shadow.mesh=disc
		g.add_child(shadow)
	cam=Camera3D.new()
	cam.fov=62.0
	cam.near=.055
	cam.far=175
	cam.current=true
	g.add_child(cam)
	cam_query.collision_mask=1
	safe=p
	put(p,face)

func put(p,face):
	position=p+U*.04
	velocity=Vector3.ZERO
	force=Vector3.ZERO
	air=1.0
	grace=0.0
	wet=false
	deep=false
	climb=0.0
	yaw=atan2(-face.x,-face.z)
	rotation.y=yaw
	tilt=-.32
	zoom=5.35
	view=position+U*1.79
	camera(0)

func near_ladder():
	if position.y<g.tide-2.1: return {}
	var best=1.64
	var found={}
	for e in g.town.exits:
		if !wet and (e.h<4 or position.y>=4):continue
		var d=position-e.p
		d.y=0
		var dist=d.length()
		if dist<best and d.dot(e.n)>-.05:
			found=e
			best=dist
	return found

func ascend(e):
	normal=e.n
	rotation.y=atan2(normal.x,normal.z)
	from=position
	to=e.p-normal*.86+U*(e.h+.06)
	climb=absf(to.y-from.y)/4.6+.38
	ferry_platform=e.get("float")
	if ferry_platform:grip_offset=to-ferry_platform.position
	turn=climb
	velocity=Vector3.ZERO
	wet=false
	Yard.did("climb")
	if ferry_platform:Yard.did("ledge grab")
	elif e.get("bank",false):Yard.did("ledge grab")
	elif !e.get("rope",false):Yard.did("ladder")

func move(d):
	if dead>0:
		dead-=d
		if dead<=0:
			g.respawn()
		return
	if climb>0:
		climb=maxf(0,climb-d)
		if ferry_platform:to=ferry_platform.position+grip_offset
		var edge=to+normal*1.32
		if climb>.34:
			var t=1.0-(climb-.34)/(turn-.34)
			position=from.lerp(edge,minf(1,t*2))
			position.y=lerpf(from.y,edge.y,t)
		else:
			position=edge.lerp(to,1-climb/.34)+U*.22*sin(climb*PI/.34)
		air=minf(1,air+d)
		return
	flash=maxf(0,flash-d)
	act=maxf(0,act-d)
	stroke=maxf(0,stroke-d)
	grace=maxf(0,grace-d)
	var s=Input.get_vector("left","right","forward","back")
	var move_dir=Vector3(s.x,0,s.y).rotated(U,yaw)
	var v=velocity*Vector3(1,0,1)
	var down=Input.is_action_pressed("b")
	var jump=Input.is_action_pressed("a")
	var water=g.tide
	var was=wet
	wet=position.y<water-.5 and g.inside==""
	deep=wet and position.y<water-1.45
	if deep:
		air=maxf(0,air-d/lerpf(19,10,Yard.hard))
		if air<=0 and flash<=0: hurt(.09,"out of air")
	else: air=minf(1,air+d*.65)
	if !wet and Input.is_action_just_pressed("x") and g.inside=="":
		var ladder=near_ladder()
		if ladder:
			ascend(ladder)
			return
	if wet:
		if !was:
			Yard.did("swim")
			Marks.burst(g,position+U*.7,"splash",1.1)
			if velocity.y<0: velocity.y*=.31
		var e=near_ladder()
		if e and !down and (move_dir.dot(e.n)<-.08 or jump or Input.is_action_pressed("x")):
			ascend(e)
			return
		if !deep and !down:
			var bank=g.town.low_grip(position,move_dir)
			if bank:
				ascend(bank)
				return
		if !deep and !down and jump and g.cargo!="skiff":
			var grip=g.port.board(move_dir)
			if grip:
				ascend(grip)
				return
		if jump and stroke<=0:
			stroke=.6
			if !deep: Marks.burst(g,position+U,"splash",.42)
		var speed=3.35+maxf(0,stroke-.18)*5.2
		if frozen: speed*=.69
		if g.cargo=="skiff": speed*=.7
		if down:
			if Input.is_action_just_pressed("b") or !was: Yard.did("dive")
			velocity.y=move_toward(velocity.y,-4.2,20*d)
		else:
			var rise=5.25 if jump else 1.42
			velocity.y=move_toward(velocity.y,clampf((water-.95-position.y)*5,-2,rise),18*d)
		v=v.move_toward(move_dir*speed+g.flow,11*d)
		grace=0
	else:
		var grounded=is_on_floor()
		if grounded:
			grace=.135
			if v.length()>3 and move_dir.dot(v)<-2: Yard.did("skid")
		var fast=5.25 if g.cargo!="letter" else 4.55
		v=v.move_toward(move_dir*fast,(29 if grounded else 11)*d)
		velocity.y-=22*d
		if grace>0 and Input.is_action_just_pressed("a"):
			velocity.y=7.45
			grace=0
		if grounded:
			var before=on_span
			on_span=false
			for walk in g.town.walks:
				var delta=position-walk[0]
				var path=walk[1]-walk[0]
				var f=delta.dot(path)/path.length_squared()
				if f>.04 and f<.96 and (delta-path*f).length()<3.2:
					on_span=true
					if !before and walk[2]<2.9:Yard.did("narrow way")
					break
		if grounded and !on_span and g.inside=="" and position.y>-.08:
			for k in g.town.point:
				if position.distance_squared_to(g.town.point[k])<10: safe=g.town.point[k]
	if move_dir.length()>.1:
		rotation.y=lerp_angle(rotation.y,atan2(-s.x,-s.y)+yaw,1-exp(-d*12))
	velocity.x=v.x+force.x
	velocity.z=v.z+force.z
	force=force.move_toward(Vector3.ZERO,18*d)
	move_and_slide()
	if wet:
		for j in get_slide_collision_count():
			var c=get_slide_collision(j)
			var body=c.get_collider()
			if body is RigidBody3D:
				var push=maxf(0,-move_dir.dot(c.get_normal()))
				if push>.12:
					body.apply_central_impulse(-c.get_normal()*push*1.1)
					Yard.did("push")
	velocity.x-=force.x
	velocity.z-=force.z
	if position.y< -10 or (g.inside=="" and position.length()>115):
		hurt(1.0,"swept out to sea")

func hurt(share:float,why:String):
	if dead>0:return
	Yard.hurt(share,why)
	if g.sound:g.sound.play_sound("sting")
	flash=.82
	g.say(why.to_upper(),1.25)
	if !Lib.dark: Marks.flash(skin)
	if Yard.health<=0:
		Yard.died(why)
		dead=1.6
		if Yard.deaths>=3: g.end(false)

func camera(d):
	var s=Input.get_vector("look_left","look_right","look_up","look_down")
	yaw-=s.x*2.84*d
	tilt=clampf(tilt-s.y*1.95*d,-1.07,.44)
	var height=1.84 if !wet else (1.04 if deep else 1.36)
	var focus=position+U*height
	view=view.lerp(focus,1-exp(-d*16))
	view.y=clampf(view.y,position.y+.66,position.y+height+.16)
	var dir=Vector3.BACK.rotated(Vector3.RIGHT,tilt).rotated(U,yaw)
	var dist=4.5 if wet else 5.35
	cam_query.from=position+U*.82
	if deep:
		var gap=g.tide-.29-cam_query.from.y
		var rise=view.y+dir.y*dist-cam_query.from.y
		if rise>gap and rise>0.0: dist=clampf(dist*gap/rise,.84,dist)
	cam_query.to=view+dir*dist
	var result=get_world_3d().direct_space_state.intersect_ray(cam_query)
	var fraction=1.0
	if result: fraction=maxf(.015,(cam_query.from.distance_to(result.position)-(.5 if g.inside else .28))/cam_query.from.distance_to(cam_query.to))
	zoom=minf(fraction*dist,zoom+d*10)
	cam.position=cam_query.from.lerp(cam_query.to,zoom/dist)
	cam.rotation=Vector3(tilt,yaw,0)
	if Lib.dark: return
	for key in prize: prize[key].visible=g.cargo==key
	art.visible=zoom>1.36
	var speed=Vector2(velocity.x,velocity.z).length()
	var anim="idle"
	if dead>0: anim="die"
	elif climb>0: anim="climb"
	elif wet: anim="swim" if speed>1 or deep else "float"
	elif !is_on_floor(): anim="fall" if velocity.y<0 else "jump"
	elif act>0: anim="pick"
	elif speed>.35: anim="run" if speed>2 else "walk"
	Lib.play(skin,anim,.13,clampf(speed/3.45,.8,1.65) if anim=="run" else 1)
	shadow.visible=!wet and climb<=0 and is_on_floor()
	if shadow.visible:shadow.position=position+U*.018


var package
var prize={}

func satchel():
	var spine=skin.find_children("*","Skeleton3D",true,false)[0]
	var hook=BoneAttachment3D.new()
	spine.add_child(hook)
	hook.bone_name="Torso"
	package=Node3D.new()
	hook.add_child(package)
	package.scale=Vector3.ONE/spine.global_basis.get_scale().x
	var m=preload("res://kit/items_make.gd").new()
	m.color=Color("782136")
	m.box("cloth",Vector3(0,-.015,-.25),Vector3(.465,.39,.25),.06)
	m.color=Color("ed3421")
	m.box("cloth",Vector3(0,.016,-.26),Vector3(.454,.37,.275),.055)
	m.color=Color("ff8538")
	for sign_ in [-1,1]:
		m.tube("cloth",Vector3(.146*sign_,0,-.24),Vector3(.146*sign_,.225,-.13),.044)
		m.tube("cloth",Vector3(.146*sign_,.225,-.13),Vector3(.146*sign_,.2,.096),.044)
	m.color=Color("ffebbb")
	m.box("cloth",Vector3(0,0,-.4),Vector3(.316,.192,.03),.012)
	m.color=Color("a74422")
	for sign_ in [-1,1]:
		m.tube("paint",Vector3(.151*sign_,.088,-.418),Vector3(0,-.015,-.418),.011)
	m.color=Color("ff9224")
	m.ball("gold",Vector3(0,-.014,-.42),.038)
	package.add_child(m.node())
	for a in [["cat","ultimate_monsters/cat",.37],["key","modular_platformer/key",.18],["clapper","holiday_bits/bell",.31],["letter","parcel",.16]]:
		var obj=Lib.make(a[1],a[2])
		package.add_child(obj)
		obj.position=Vector3(0,.095,-.374)
		obj.visible=false
		prize[a[0]]=obj
		if a[0]=="cat":Lib.play(obj,"idle")

