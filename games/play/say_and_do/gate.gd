extends Node3D

const Make = preload("res://kit/items_make.gd")
var wings = []
var gap = 0.0
var locked = false
var passed = false

func _ready():
	for s in [-1,1]:
		var b = StaticBody3D.new()
		var c = CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(2.47,3.28,0.21)
		c.position.y=1.64
		b.add_child(c)
		b.position.x=s*1.23
		add_child(b)
		wings.append(b)
		if Lib.dark:continue
		var m = Make.new()
		for i in 6:
			m.color = Color("90482d") if i%2 else Color("a55837")
			m.box("wood",Vector3((i-2.5)*0.41,1.64,0),Vector3(0.404,3.28,0.17))
		m.color = Color("43334a")
		for y in [0.29,2.88]:
			m.box("metal",Vector3(0,y,0),Vector3(2.45,0.24,0.23))
		m.box("metal",Vector3(-s*0.92,1.47,0),Vector3(0.3,0.62,0.24))
		m.color = Color("ffc158")
		for i in [-1,1]:
			m.ball("gold",Vector3(-s*0.91,1.47,i*0.18),0.122)
			for j in [-1,0,1]:
				for y in [0.29,2.88]:
					m.ball("gold",Vector3(j*1.0,y,i*0.12),0.05)
		b.add_child(m.node())

func step(dt,g):
	var local = to_local(g.hero.position)
	var open = not locked and abs(local.z)<4.7 and abs(local.x)<5.25
	if not open and not locked:
		var dog = to_local(g.things.dog.node.position)
		open = abs(dog.z)<3 and abs(dog.x)<3 or g.company.started
	var next = move_toward(gap,1.0 if open else 0.0,dt*2.2)
	if next!=gap:
		gap = next
		for wing in wings:
			wing.position.x=signf(wing.position.x)*(1.23+smoothstep(0,1,gap)*2.46)
	if open and gap>0.96 and abs(local.z)<0.6 and abs(local.x)<2.4 and not passed:
		Yard.did("open")
		passed=true
