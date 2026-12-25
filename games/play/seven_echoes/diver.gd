extends CharacterBody3D

const Marks = preload("res://kit/marks.gd")
var camera := Camera3D.new()
var shape := CapsuleShape3D.new()
var hitbox := CollisionShape3D.new()
var diver: Node3D
var crab: Node3D
var world
var yaw := 0.0
var pitch := -0.18
var heading := 0.0
var spring := false
var mini := false
var heavy := 0.0
var inv := 0.0
var roll := 0.0
var dash := Vector3.ZERO
var guard := 0.0
var swing := 0.0
var cool := 0.0
var combo := 0
var tool_cd := 0.0
var edge_jump := 0.0
var cast := 0.0
var travel := {}
var shake := 0.0
var last_ground := 0.0
var walking := 0.0
var clearance := 0.0

func build(g, at: Vector3, forward: Vector3):
	world = g
	collision_layer = 2
	collision_mask = 1 | 8
	floor_snap_length = 0.4
	floor_max_angle = 0.96
	shape.radius = 0.34
	hitbox.shape = shape
	add_child(hitbox)
	scale_body(false)
	position = at
	heading = atan2(-forward.x,-forward.z)
	yaw = heading
	camera.near = 0.06
	camera.far = 42.0
	camera.fov = 79 if g.plan.helmet else 68
	g.add_child(camera)
	Yard.me = self
	if not Lib.dark:
		diver = Lib.make("ultimatemodularcharacters/astronaut",1.79)
		crab = Lib.make("animated_robot/robot",0.78)
		add_child(diver)
		add_child(crab)
		crab.hide()
		crab.process_mode = Node.PROCESS_MODE_DISABLED
	look(0.01)

func scale_body(small):
	mini = small
	Yard.tall = 0.8 if mini else 1.79
	shape.height = Yard.tall
	hitbox.position.y = Yard.tall/2
	if not Lib.dark and crab:
		crab.visible = small
		diver.visible = not small

func drive(d):
	inv -= d
	cool -= d
	tool_cd -= d
	guard -= d
	cast -= d
	shake = maxf(0.0,shake-d)
	roll -= d
	swing -= d
	heavy -= d
	edge_jump -= d
	if travel:
		riding(d)
		return
	var stick = Input.get_vector("left","right","forward","back")
	var wish = Vector3(stick.x,0,stick.y).rotated(Vector3.UP,yaw)
	var slow = heavy > 0
	var speed = 3.0 if slow else (4.4 if mini else 6.25)
	var v = velocity * Vector3(1,0,1)
	if is_on_floor():
		spring = world.bag.has(0)
		last_ground = 0.095
	else:
		last_ground -= d
	if roll <= -0.36 and Input.is_action_just_pressed("r") and not mini and not slow:
		roll = 0.32
		dash = wish.normalized() if wish else Vector3.FORWARD.rotated(Vector3.UP,yaw)
		Yard.did("roll")
	if roll > 0:
		v = dash*9.8
	else:
		if v.dot(wish) < -4.4 and is_on_floor():
			Yard.did("skid")
		v = v.move_toward(wish*speed,(33.0 if is_on_floor() else 21.0)*d)
	if wish:
		heading = lerp_angle(heading,atan2(-wish.x,-wish.z),minf(1,14*d))
	velocity.x = v.x
	velocity.z = v.z
	velocity.y -= d*(34.0 if slow else 22.0)
	if Input.is_action_just_pressed("a") and not slow and roll <= 0:
		if last_ground > 0 or spring and edge_jump < 0:
			if last_ground <= 0:
				spring = false
				Yard.did("double jump")
				Marks.wave(world,position,1.15,0.32,Color.CYAN)
			last_ground = 0
			velocity.y = 4.3 if mini else 7.55
			edge_jump = 0.18
	move_and_slide()
	for i in get_slide_collision_count():
		var target = get_slide_collision(i).get_collider()
		if target is RigidBody3D and v.length() > 1.0:
			target.apply_central_impulse((v.normalized()*2.4 + Vector3.UP)*target.mass)
			Yard.did("push")
	if inv <= 0.0 and Input.is_action_just_pressed("zl"):
		guard = 0.24
	if Input.is_action_pressed("b") and cool <= 0 and not mini and roll <= 0.0:
		combo = (combo+1)%3 if cool > -0.47 else 1
		swing = 0.36
		cool = 0.45 if combo != 0 else 0.68
		world.strike(combo)
	if is_on_floor() and v.length() > 0.5:
		walking += d*v.length()
		if walking > 2.1:
			walking = 0.0

func riding(d):
	travel.t = minf(1,travel.t + d/travel.length)
	var t = travel.t
	var e = travel.edge
	var p = travel.from.lerp(travel.to,t)
	match e.lock:
		1: p.y += sin(PI*t)*2.0
		6:
			var wall = e.a + e.d*7.24
			p = travel.from.lerp(wall,smoothstep(0.0,0.25,t)).lerp(travel.to,smoothstep(0.76,1.0,t))
			p.y = lerpf(travel.from.y,e.b.y+0.36,smoothstep(0.12,0.78,t))-0.36*smoothstep(0.8,1.0,t)
		9:
			p.y = e.a.y + e.level*4.0
	position = p
	velocity = Vector3.ZERO
	if t >= 1:
		if e.lock != 9:
			world.unseal(e)
		travel = {}

func ride(e, to:Vector3, seconds:float):
	travel = {"from":position,"to":to,"t":0.0,"length":seconds,"edge":e}
	velocity = Vector3.ZERO
	roll = 0

func harm(power, reason, source:Vector3, block=true):
	if inv > 0 or travel:
		return
	if block and roll > 0:
		Yard.did("dodge a strike")
		return
	if block and Input.is_action_pressed("zl"):
		if guard > 0:
			inv = 0.42
			Marks.wave(world,position,2,0.36,Color.GOLD)
			Yard.did("parry")
			return
		Yard.did("block")
		power *= 0.32
	inv = 0.84
	shake = 0.19
	Yard.hurt(power,reason)
	if block:
		velocity += (position-source).normalized()*5
		Yard.did("knocked back")
	if not Lib.dark:
		Marks.flash(diver)

func look(d):
	var stick = Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= stick.x*d*2.85
	pitch = clampf(pitch-stick.y*d*2.15,-1.05 if world.plan.helmet else -0.79,0.91)
	rotation.y = heading
	var first:bool = world.plan.helmet
	var focus = position + Vector3.UP * (Yard.tall * (0.89 if first else 0.74))
	var rot = Basis.from_euler(Vector3(pitch,yaw,0))
	var dst = focus
	var pull = 0.0
	if first:
		var room = world.rooms[world.here]
		if room.has("foe"):
			var f = room.foe
			if f.hp>0:
				var safe = 2.85 if f.kind>=2 else 1.25
				var v = f.position-position
				v.y = 0
				if v.length() < safe and v.dot(rot.z)<0.45:
					pull = safe*(1.0-smoothstep(0.3,safe,v.length()))
		clearance = move_toward(clearance,pull,11*d)
	var offset = rot*Vector3(0.46,0.51,3.8 if not mini else 2.2) if not first else rot.z*clearance
	if offset.length()>0.001:
		var q = PhysicsRayQueryParameters3D.create(focus,focus+offset,1)
		var hit = get_world_3d().direct_space_state.intersect_ray(q)
		if hit:
			offset = offset.limit_length(maxf(0.0,focus.distance_to(hit.position)-0.79))
		dst += offset
		first = first or offset.length()<1.08
	camera.position = dst + Vector3.UP*(shake*0.45*sin(world.time*68))
	camera.basis = rot
	if Lib.dark:
		return
	diver.visible = not first and not mini
	crab.visible = not first and mini
	diver.process_mode = Node.PROCESS_MODE_INHERIT if diver.visible else Node.PROCESS_MODE_DISABLED
	crab.process_mode = Node.PROCESS_MODE_INHERIT if crab.visible else Node.PROCESS_MODE_DISABLED
	if first: return
	var model = crab if mini else diver
	var speed = Vector2(velocity.x,velocity.z).length()
	var anim = "idle"
	var rate = 1.0
	if travel and travel.edge.lock==6:
		anim = "climb"
	elif roll > 0:
		anim = "roll"
		rate = 2.2
	elif swing > 0:
		anim = ["heavy","attack1","attack2"][combo]
		rate = 1.9
	elif cast > 0:
		anim = "cast"
	elif Input.is_action_pressed("zl"):
		anim = "block"
	elif not is_on_floor() or travel:
		anim = "jump" if velocity.y > 0 else "fall"
	elif speed > 0.25:
		anim = "run" if speed > 2 else "walk"
		rate = clampf(speed/(3.3 if speed > 2 else 1.1),0.7,1.95)
	Lib.play(model,anim,0.09,rate)

