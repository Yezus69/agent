extends Area3D

const U=Vector3.UP
const Marks=preload("res://kit/marks.gd")
var m
var g
var big:=false
var sleeping:=false
var mode:="patrol"
var origin:=Vector3.ZERO
var heading:=Vector3.FORWARD
var axis:=Vector3.RIGHT
var phase:=0.0
var clock:=0.0
var stride:=0.0
var velocity:=Vector3.ZERO
var att:=0
var hearts:=1
var held:=false
var swing:=0.0
var old:=Vector2.ZERO
var range_:=0.0
var model
var radius:=0.0
var missed:=0
var chain
var attack_no:=0
var wave:=0.0

func setup(map,p,way,boss):
	m=map
	g=m.g
	origin=p
	position=p
	big=boss
	axis=way.cross(U)
	heading=-way
	rotation.y=atan2(-heading.x,-heading.z)
	collision_mask=0
	monitoring=false
	collision_layer=4
	var c:=CollisionShape3D.new()
	c.shape=SphereShape3D.new()
	c.shape.radius=0.86 if big else 0.5
	c.position.y=c.shape.radius
	add_child(c)
	hearts=(2 if m.level>0.5 else 1) if big else 1
	radius=5.1 if big else 2.55
	Yard.thing(self,"The Glutton" if big else "Biter",{"hurts":true,"use":big,"size":Vector3.ONE*(2.6 if big else 1.25)})

func reset():
	position=origin
	mode="patrol"
	clock=0
	wave=0
	held=false
	swing=0
	if chain: chain.hide()

func change(state:String,t:=0.0):
	mode=state
	clock=t
	if not model: return
	match state:
		"run","patrol": Lib.play(model,"walk",0.12,1.6 if state=="run" else 0.9)
		"wind":
			Lib.play(model,"taunt")
			Marks.glow(model,Color("ff3915"),0.55)
		"rush","slam":
			Lib.play(model,"attack1",0.05)
			Marks.glow(model,Color(),0)
		"rest":
			Lib.play(model,"hit",0.12,0.5)
			if big: Marks.dizzy(self,2.7,t)
		"held","fly": Lib.play(model,"fall")
		"dead": Lib.play(model,"die",0.05,1.5)

func take_hit(_amount,_by,_why,push):
	if mode=="dead" or big or sleeping: return false
	change("dead",0.47)
	velocity=heading*(-push)+U*5.0
	g.sparkle(position+U*0.7)
	Yard.treat("Biter beaten")
	collision_layer=0
	return true

func can_grab():
	return mode=="rest" and (g.hero.position-position).slide(U).dot(heading)<-0.13 and g.near(position,2.45,1.65)

func wants():
	if held: return g.need("Throw the glutton",g.hero,0,"b")
	if mode=="fly": return g.need("Glutton in flight",g.hero)
	var rear := position-heading*1.55
	return g.need("Glutton's back",rear,0.4,"x" if can_grab() else "")

func grab():
	held=true
	old=Input.get_vector("left","right","forward","back")
	velocity=Vector3.ZERO
	phase=g.hero.face
	change("held")
	if chain: chain.show()
	g.portion(0.56,"Lifted the glutton")
	Yard.did("carry")
	Yard.did("weak spot")
	g.hero.look.play("carry",3)

func whip(dt):
	var h=g.hero
	var stick:=Input.get_vector("left","right","forward","back")
	if old.length()>0.42 and stick.length()>0.42:
		var turn:=clampf(old.angle_to(stick),-0.55,0.55)
		swing=clampf(swing-turn*1.8,-12.0,12.0)
		if absf(swing)>5.0 and not mode=="spin":
			Yard.did("swing")
			mode="spin"
	swing=move_toward(swing,0,dt*1.55)
	phase=lerp_angle(phase,h.face,dt*9.0) if absf(swing)<1 else phase+dt*swing
	old=stick
	var v:=Vector3.FORWARD.rotated(U,phase)
	var length:=clampf(absf(swing)*0.29,0,3.3)
	position=position.lerp(h.position+U*(1.88-length*0.27)+v*length,minf(1,dt*14))
	rotation.y=phase+PI
	if Input.is_action_just_pressed("b"):
		velocity=(v+U.cross(v)*swing*0.34).normalized()*(8.5+absf(swing)*1.3)+U*5.4
		held=false
		change("fly",0.9)
		if chain: chain.hide()
		Yard.did("throw")
		g.hero.look.play("throw",0.35)

func advance(dt):
	if sleeping: return
	if mode=="dead" and clock<=0: return
	var h=g.hero
	var offset:Vector3=h.position-position
	var dist:=offset.length()
	if dist>19 and not big and mode=="patrol": return
	clock-=dt
	stride+=dt
	if held:
		whip(dt)
		return
	if mode=="dead" or mode=="fly":
		position+=velocity*dt
		velocity.y-=24*dt
		rotation.x+=dt*7
		if clock<=0 or position.y<origin.y-0.4:
			if not big:
				hide()
				clock=-1
			else:
				rotation.x=0.0
				hearts-=2 if absf(swing)>6.0 else 1
				if hearts<=0:
					g.sparkle(position)
					Yard.did("down a foe")
					hide()
					g.win_deed()
				else:
					Yard.did("boss phase")
					g.portion(0.75,"Glutton enraged")
					reset()
		return
	var enraged:bool=big and m.level>0.5 and hearts==1
	var target:=offset.slide(U).normalized()
	if wave>0:
		wave-=dt
		if absf((0.9-wave)*8.0-offset.slide(U).length())<0.52 and absf(offset.y)<0.6:
			h.take_hit(0.21,self,"Belch",4)
	match mode:
		"patrol","search":
			var wander:Vector3 = origin + axis*1.85*sin(stride*1.6)
			if dist<(10 if big else 6) and absf(offset.y)<3:
				change("run")
				Yard.did("chased")
			elif mode=="search":
				if clock<=0: change("patrol")
			else:
				heading=position.direction_to(wander)
				position=position.move_toward(wander,dt*1.55)
		"run":
			if dist>11 or absf(offset.y)>4:
				change("search",1.5)
				Yard.did("shake off")
			elif dist<(6.7 if big else 3.55):
				heading=target
				change("wind",(0.85 if big else 0.67)-m.level*0.28)
			else:
				heading=target
				position+=heading*dt*(2.6+m.level*1.85)
		"wind":
			if clock<=0:
				attack_no+=1
				if big and (enraged or attack_no%2==0):
					wave=0.9
					Marks.wave(g,position,7.2,0.9)
				change("rush",0.52)
		"rush":
			position+=heading*dt*(10+m.level*4)
			if dist<(1.92 if big else 1.28):
				h.take_hit((0.24 if big else 0.14)+m.level*0.12,self,"Charged",4.3+m.level*3)
			if clock<=0 or origin.distance_to(position)>=radius:
				change("rest",(3.85 if big else 1.1)-0.6*m.level)
		"rest":
			if big and can_grab():
				g.explain="X  Grab tail"
				if Input.is_action_just_pressed("x"): grab()
			elif clock<=0: change("run")
	if not big and offset.y>0.32 and offset.y<1.36 and offset.slide(U).length()<1.0 and h.velocity.y < -0.5 and h.mode in ["air","pound"]:
		take_hit(1,h,"stomp",3.0)
		h._jump(1.65,"stomp")
		Yard.did("down a foe")
	position=origin+(position-origin).limit_length(radius)
	if heading.length()>0.01: rotation.y=atan2(-heading.x,-heading.z)

