extends Node3D

const Marks=preload("res://kit/marks.gd")
const KINDS=["red apple","green apple","stone"]
const MODELS=["ultimatefood/apple","ultimatefood/apple_green","forest_nature/rock_1_b_color1"]
var g
var piles:=[]
var board=StaticBody3D.new()
var boundary:Node3D
var counter:=0
var timer:=0.
var rng=RandomNumberGenerator.new()

func setup(game):
	g=game
	add_child(board)
	var shape:=CollisionShape3D.new()
	shape.shape=CylinderShape3D.new()
	shape.shape.height=.44
	shape.shape.radius=12.3
	shape.position.y=-.22
	board.add_child(shape)
	for i in 6:
		var body:=RigidBody3D.new()
		body.freeze=true
		body.mass=2.25 if i%3==2 else .44
		body.collision_mask=1+8
		body.collision_layer=8
		body.physics_material_override=PhysicsMaterial.new()
		body.physics_material_override.bounce=.28
		body.linear_damp=.59
		body.angular_damp=1.25
		body.position=Vector3(0,-8.-i,0)
		body.visible=false
		add_child(body)
		var radius:=.32 if i%3==2 else .26
		var hull:=CollisionShape3D.new()
		hull.shape=SphereShape3D.new()
		hull.shape.radius=radius
		body.add_child(hull)
		if g.showing:
			var prop=Lib.make(MODELS[i%3],radius*2.09)
			body.add_child(prop)
			prop.position.y=-radius
		piles.append({"node":body,"kind":i%3,"age":-1.,"warning":null})

func reset():
	rng.seed=g.stage.seed
	board.rotation.x=-atan(g.flooring.slope)
	timer=2.85
	counter=g.bout%6
	for p in piles:
		if p.age>=0: stash(p)
	if boundary: boundary.queue_free()
	boundary=StaticBody3D.new()
	add_child(boundary)
	for v in g.flooring.posts:
		var pillar:=CollisionShape3D.new()
		pillar.shape=CylinderShape3D.new()
		pillar.shape.radius=v.y
		pillar.shape.height=3.
		pillar.position=g.flooring.on(v)+Vector3.UP*1.5
		boundary.add_child(pillar)

func stash(p):
	p.age=-1.
	p.node.visible=false
	p.node.freeze=true
	p.node.position=Vector3(0,-7.-piles.find(p)*1.5,-1.)
	Yard.forget(p.node)
	if is_instance_valid(p.warning):
		p.warning.queue_free()
		p.warning=null

func lob(p):
	if p.age>=0.: stash(p)
	var b:RigidBody3D=p.node
	var angle:=rng.randi_range(1,15)*TAU/16.
	var a:Vector3=g.flooring.on(Vector3.FORWARD.rotated(Vector3.UP,angle)*13.43)+Vector3.UP*2.2
	var target:Vector3=g.hero.position
	if p.kind!=2: target+=Vector3.RIGHT.rotated(Vector3.UP,rng.randf_range(0,TAU))*1.7
	else: target+=g.hero.velocity*.29
	var aim:Vector3=g.flooring.on(g.flooring.bound(target,.65,true))+Vector3.UP*.32
	var span:=1.22
	p.age=0.
	b.position=a
	b.freeze=false
	b.visible=true
	b.linear_velocity=(aim-a)/span+Vector3.UP*(12.*span+.19)
	b.angular_velocity=Vector3(2.4,5.,4.)
	b.linear_damp_mode=RigidBody3D.DAMP_MODE_REPLACE
	b.linear_damp=0.
	Yard.thing(b,KINDS[p.kind],{"good":p.kind!=2,"hurts":p.kind==2,"size":Vector3.ONE*.6})
	if g.showing:
		p.warning=Marks.ground(self,"circle",aim-Vector3.UP*.32,0.,1.2,0.,[Color("ff6179"),Color("23ed90"),Color("ff4125")][p.kind])
		Marks.burst(self,a,"stars",.74)

func tick(dt):
	timer-=dt
	if timer<=0. and g.state=="fight":
		lob(piles[counter%6])
		counter+=1
		timer=rng.randf_range(3.7,5.6)-Yard.hard
	for p in piles:
		if p.age<0.: continue
		var b:RigidBody3D=p.node
		p.age+=dt
		if p.age>1.1: b.linear_damp=3.8
		if is_instance_valid(p.warning):
			p.warning.fill=p.age/1.2
			if p.age>1.26:
				p.warning.queue_free()
				p.warning=null
		var low:float=b.position.y-b.position.z*g.flooring.slope
		if low<-.1 or (low<.5 and g.flooring.pit(b.position)) or p.age>12. or (p.kind==2 and p.age>1.48):
			g.spark(b.position,"dust",.68)
			stash(p)
			continue
		if p.age<.64 or g.state!="fight": continue
		var dist:float=g.flooring.flat(b.position-g.hero.position).length()
		if dist<1.04 and absf(g.hero.position.y+.77-b.position.y)<1.04:
			if p.kind==2:
				g.damage(null,b.position,.11+.069*Yard.hard,false,"stone")
			else:
				if p.kind==0:
					if Yard.health>=1.: continue
					Yard.heal(.225,"Sun apple")
					Yard.did("heal in danger")
					g.notice("Health restored",.92)
				else:
					if g.hero.wind>=97.: continue
					g.hero.wind=minf(g.hero.wind+54.,100.)
					g.notice("Breath restored",.92)
				Yard.did("helped")
				Yard.did("take")
				Yard.treat(KINDS[p.kind])
				g.spark(b.position,"magic",1.2)
			stash(p)
