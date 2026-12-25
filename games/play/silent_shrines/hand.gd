extends RefCounted
const U=Vector3.UP
const Marks=preload("res://kit/marks.gd")
var g
var objects := {}
var held
var still
var stored := Vector3.ZERO
var time := 0.0
var cooldown := 0.0
var ice
var life := 0.0
var rising := 0.0
var origin:Vector3
var last_blow := 0.0
var reach := 0.0

func setup(game):
	g=game
	ice=g.block(g,Vector3(0,-30,0),Vector3(3.2,3.12,3.2),"ice")
	ice.collision_layer=0
	g.thing(ice,Vector3(0,-1.56,0),"ice pillar",Vector3(3.2,3.12,3.2))
	ice.hide()

func add(node,c):
	objects[node]=c

func nearest(limit:=6.8):
	var best
	for o in objects:
		if not o.visible or o==still or o==held: continue
		var d=g.body.position.distance_to(o.global_position)
		if d<limit:
			limit=d
			best=o
	return best

func drop():
	if not held:return
	g.body.remove_collision_exception_with(held)
	held.linear_velocity*=0.22
	held.angular_velocity*=0.15
	held=null
	Yard.did("put down")

func step(dt):
	var p=g.body.position
	cooldown-=dt
	last_blow-=dt
	if life>0:
		life-=dt
		if life<=0:
			ice.hide()
			ice.collision_layer=0
			Marks.burst(g,ice.position+U,"magic")
		elif rising<3.12:
			var delta=minf(dt*6.4,3.12-rising)
			if g.flat(p,origin)<1.95 and absf(p.y-origin.y-rising)<0.28:
				g.body.position.y+=delta
			rising+=delta
			ice.position.y+=delta
	if still:
		time-=dt
		if time<=0:
			still.freeze=false
			still.linear_velocity=stored.limit_length(33.0)
			still.sleeping=false
			still=null
			Yard.did("throw")
	if g.dead>0 or g.climb:return
	var c=g.visit
	if Input.is_action_just_pressed("y") and g.wet and (life<=0 or rising>=3.12):
		origin=p
		life=5.6-g.hard*1.2
		rising=0
		ice.position=p-U*1.56
		ice.collision_layer=1
		ice.show()
		Yard.did("lift")
		g.chimes.play("ice")
		g.cast=0.35
		Marks.burst(g,p,"splash",2)
	if Input.is_action_just_pressed("x"):
		if g.flat(g.tower,p)<4 and p.y>g.tower.y+10:
			if not g.marked:
				g.marked=true
				Yard.did("map")
				Yard.treat("valley survey")
				g.announce("Four suns marked")
		elif held:drop()
		elif c and not c.solved and c.kind==7:
			c.grip=not c.grip
			g.cast=0.3
		else:
			held=nearest()
			if held:
				g.cast=0.25
				Yard.did("carry")
				g.chimes.play("catch")
				g.body.add_collision_exception_with(held)
				held.sleeping=false
				Marks.burst(g,held.global_position,"magic")
	if held:
		reach=move_toward(reach,3.6 if Input.is_action_pressed("l") else 0.0,dt*7)
		var dest:Vector3 = p + U*2.03 - g.body.basis.z*0.84 - g.cam.global_basis.z*reach
		var diff = dest-held.global_position
		held.apply_central_force(held.mass*(diff*126-held.linear_velocity*20+U*24).limit_length(180))
		held.angular_velocity*=0.84
		if diff.length()>10:drop()
	if Input.is_action_just_pressed("zr") and not still and cooldown<=0:
		var obj=held if held else nearest(4.8)
		if g.keep.awake and g.flat(g.body.position,g.keep.mid)<13:obj=null
		var foe=g.keep.near(9)
		if obj:
			still=obj
			stored=Vector3.ZERO if obj==held else obj.linear_velocity
			if held:g.body.remove_collision_exception_with(held)
			held=null
			still.freeze=true
			time=2.45
			Yard.did("tool on obstacle")
		elif c and c.kind>=4:c.stop_time()
		elif foe:g.keep.freeze_foe(foe)
		elif g.keep.awake:g.keep.freeze_boss()
		else:return
		g.chimes.play("still")
		cooldown=3.6+g.hard
		g.cast=0.3
	if Input.is_action_pressed("b") and last_blow<=0:
		last_blow=0.4
		g.chimes.play("air")
		g.cast=0.32
		if still and p.distance_to(still.global_position)<8:
			stored+=launch(still,8.0)
			Marks.burst(g,still.global_position,"sparks")
			Yard.did("prepare")
		elif held:
			g.body.remove_collision_exception_with(held)
			held.linear_velocity=launch(held,10.0)
			held=null
			Yard.did("throw")
		else:
			var obj=nearest(6)
			if obj:
				var v:Vector3=obj.global_position-p
				v.y=0
				obj.apply_central_impulse(obj.mass*(v.normalized()*7+U*4))
				Yard.did("push")
			if c and c.kind in [4,5,6] and g.flat(c.mover.global_position,p)<6:c.gust()
			g.keep.blow()
			g.art.gust()
			Marks.burst(g,p+U-g.body.basis.z,"magic",0.6,Color("6bffe0"))

func launch(obj,speed):
	var c=objects[obj]
	var v:Vector3=-g.body.basis.z
	var end=obj.global_position+v*6
	if c and c.kind in [2,3]:
		end=c.target
		if c.kind==2:speed=9.8
	elif g.keep.awake:
		end=g.keep.heart()
		speed=13.0
	else:
		var foe=g.keep.near(10)
		if foe:end=foe.node.position+U
	if not c and not g.keep.awake:return v*speed+U*5
	var aim=end-g.body.position
	aim.y=0
	if aim.normalized().dot(-g.cam.basis.z)<0.12:
		return v*speed+U*5
	var d:Vector3=end-obj.global_position
	var h=Vector2(d.x,d.z).length()
	if c and c.kind==3:return d.normalized()*speed+U*1.13
	var t=clampf(h/speed,0.3,1.28)
	return Vector3(d.x*1.05/t,d.y/t+12.25*t,d.z*1.05/t)
