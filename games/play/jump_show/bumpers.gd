extends Node3D

const Make = preload("res://kit/items_make.gd")
var balls := []
var kicked := []
var plate := StaticBody3D.new()
var shape := BoxShape3D.new()
var finish: Node3D
var scored := false

func _ready():
	add_child(plate)
	var collider := CollisionShape3D.new()
	collider.shape = shape
	plate.add_child(collider)
	for i in 5:
		var ball := RigidBody3D.new()
		var hit := CollisionShape3D.new()
		var sphere := SphereShape3D.new()
		sphere.radius = .306
		hit.shape = sphere
		ball.add_child(hit)
		ball.physics_material_override = PhysicsMaterial.new()
		ball.physics_material_override.bounce = .52
		ball.mass = .52
		ball.collision_layer = 8
		ball.collision_mask = 9
		add_child(ball)
		balls.append(ball)
		if not Lib.dark:
			var m := Make.new()
			m.color = [Color("ff3561"),Color("25cff9"),Color("ffbd18"),Color("ff3561"),Color("25cff9")][i]
			m.ball("paint",Vector3.ZERO,.31)
			m.color = Color("fff5e1")
			m.ring("paint",Vector3.ZERO,.25,.068,16)
			m.cut("paint",Vector3.BACK*.296,Make.star(.115,.6),.038)
			ball.add_child(m.node())

func reset(d):
	finish = d
	plate.transform = d.transform.translated(Vector3.DOWN*.28)
	shape.size = Vector3(d.size.x,.56,d.size.y)
	kicked.clear()
	scored = false
	for i in balls.size():
		var b: RigidBody3D = balls[i]
		b.freeze = false
		b.position = d.to_global(Vector3((i-2)*.8,.39,2.37+.27*abs(i-2)))
		b.rotation = d.rotation
		b.linear_velocity = Vector3.ZERO
		b.angular_velocity = Vector3.ZERO
		b.sleeping = false
		b.show()
		Yard.thing(b,"star ball",{"good":true,"size":Vector3.ONE*.62})

func roll(runner):
	if not finish: return
	for b in balls:
		if not b.visible: continue
		var p: Vector3 = finish.to_local(b.position)
		if p.y< -4:
			b.hide()
			b.freeze = true
			Yard.forget(b)
			continue
		if b in kicked:
			if not scored and absf(p.x)<2.12 and p.z<0 and p.y>0:
				Yard.did("roll a ball")
				Yard.treat("ball through finish")
				if Yard.health<.99: Yard.heal(.2,"finish kick")
				scored = true
			continue
		if b.position.distance_to(runner.position+Vector3.UP*.42)<.94:
			kicked.append(b)
			b.apply_central_impulse((runner.velocity*Vector3(1,0,1)+Vector3.UP*4.65)*b.mass)
			Yard.did("push")

