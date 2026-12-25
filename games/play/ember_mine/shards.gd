extends Node3D

const Make = preload("res://kit/items_make.gd")
var pieces := []
var cursor := 0

func _ready():
	for i in 6:
		var b=RigidBody3D.new()
		b.mass=.22
		b.gravity_scale=0
		b.collision_layer=0
		b.collision_mask=0
		b.position=Vector3(0,-148-i,0)
		add_child(b)
		var col = CollisionShape3D.new()
		col.shape=SphereShape3D.new()
		col.shape.radius=.12
		b.add_child(col)
		b.sleeping=true
		if not Lib.dark:
			var mesh=Make.new()
			mesh.color=Color("ffbf35")
			mesh.tube("gold",Vector3(0,-.13,0),Vector3(0,.06,0),.064,5,.17)
			mesh.color=Color("ffe977")
			mesh.tube("glow",Vector3(0,.06,0),Vector3(0,.12,0),.17,5,.06)
			b.add_child(mesh.node())
		pieces.append([b,0.0])

func scatter(at,dir):
	for i in 3:
		var chunk = pieces[cursor]
		var b:RigidBody3D = chunk[0]
		b.visible=true
		b.position=at+Vector3((i-1)*.24,.1,.55)
		b.sleeping=false
		b.gravity_scale=.94
		b.linear_velocity=Vector3(dir*(1+i*.85),3.1+.67*i,1.24)
		b.angular_velocity=Vector3(7.9,3.8,5.6+i)
		chunk[1]=.72
		cursor=(cursor+1)%pieces.size()

func tick(dt,at):
	for chunk in pieces:
		if chunk[1]<=0: continue
		var b:RigidBody3D=chunk[0]
		chunk[1]-=dt
		if chunk[1]<.44:
			b.gravity_scale=0
			b.linear_velocity=(at-b.position)*11
		if chunk[1]<=0:
			b.visible=false
			b.sleeping=true
