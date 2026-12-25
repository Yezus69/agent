extends Node3D

var nuts:=[]
var struck:={}
var live:=true

func build(g,r):
	var deck:=StaticBody3D.new()
	add_child(deck)
	var base:=CollisionShape3D.new()
	base.shape=CylinderShape3D.new()
	base.shape.radius=12.4
	base.shape.height=0.5
	base.position.y=-0.22
	deck.add_child(base)
	for j in 16:
		var bulwark:=CollisionShape3D.new()
		bulwark.shape=BoxShape3D.new()
		bulwark.shape.size=Vector3(4.95,2,0.28)
		bulwark.position=Vector3.BACK.rotated(Vector3.UP,TAU*j/16)*11.2
		bulwark.rotation.y=TAU*j/16
		deck.add_child(bulwark)
	for j in 6:
		var body:=RigidBody3D.new()
		var ball:=CollisionShape3D.new()
		ball.shape=SphereShape3D.new()
		ball.shape.radius=0.52
		body.mass=1.35
		body.linear_damp=0.69
		body.angular_damp=0.69
		body.physics_material_override=PhysicsMaterial.new()
		body.physics_material_override.bounce=0.37
		body.add_child(ball)
		var lane:=(j%3-1)*1.09
		body.position=Vector3(lane-g.lands[0].side*(1.5*(1-j/3)),0.56,3.9-2.87*(j/3))
		add_child(body)
		body.rotation.y=r.randf_range(-PI,PI)
		nuts.append(body)
		Yard.thing(body,"Rattle nut",{"size":Vector3.ONE})
		if g.design: g.design.nut(body,j)

func tick(h):
	for n in nuts:
		var delta:Vector3=n.position-h.position-Vector3.UP*0.52
		var far:=delta.length()
		if far<(2.4 if h.swing>0 or h.clonk>0 else 1.23):
			var d:=Vector3(delta.x,0,delta.z).normalized()
			var force:float=clampf(h.velocity.dot(d),1.5,8.0)
			if h.clonk>0 or h.swing>0:force=10
			if d.dot(n.linear_velocity)<force*0.76:
				n.apply_central_impulse((d+Vector3.UP*0.34)*force*1.3)
				if not struck.has(n):
					Yard.did("roll a ball")
					struck[n]=true
			h.velocity-=d*maxf(h.velocity.dot(d),0)*0.022

