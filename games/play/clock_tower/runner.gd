extends CharacterBody3D
const UP := Vector3.UP
const FLAT := Vector3(1,0,1)
var g
var yaw := 0.0
var pitch := -0.34
var gap := 5.5
var facing := Vector3.FORWARD
var wind := Vector3.ZERO
var impulse := Vector3.ZERO
var dodge := 0.0
var evading := Vector3.ZERO
var buffer := 0.0
var grace := 0.0
var swing := 0.0
var immunity := 0.0
var stun := 0.0
var dead := false
var fall_time := 0.0
var speed := Vector3.ZERO
var grounded: StaticBody3D
var model
var camera: Camera3D
var cast: PhysicsRayQueryParameters3D

func start(game, at: Vector3, d: Vector3):
	g = game
	camera = g.view
	camera.near = 0.07
	camera.fov = 66
	camera.far = 260
	camera.current = true
	cast = PhysicsRayQueryParameters3D.create(Vector3.ZERO,Vector3.ZERO,1)
	collision_layer = 2
	collision_mask = 1|32
	floor_snap_length = 0.32
	floor_constant_speed = true
	var capsule := CapsuleShape3D.new()
	capsule.radius = 0.34
	capsule.height = 1.64
	var c := CollisionShape3D.new()
	c.shape = capsule
	c.position = UP*0.82
	add_child(c)
	Yard.me = self
	Yard.tall = 1.7
	if g.art: model = g.art.player(self)
	spawn(at,d)

func spawn(at: Vector3, d: Vector3):
	position = at+UP*0.03
	velocity = Vector3.ZERO
	speed = Vector3.ZERO
	impulse = Vector3.ZERO
	facing = d
	yaw = atan2(-d.x,-d.z)
	pitch = -0.32
	basis = Basis.looking_at(d)
	grounded = null
	dead = false
	aim(0.0)

func aim(dt: float):
	var stick := Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= stick.x*3.1*dt
	pitch = clampf(pitch-stick.y*2.15*dt,-1.12,0.11 if g.rising else 0.72)
	var dir := Basis(UP,yaw)*Basis(Vector3.RIGHT,pitch)
	var at := position+UP*1.36
	var arm := dir.z*5.6
	cast.from = at
	cast.to = at+arm
	var hit := get_world_3d().direct_space_state.intersect_ray(cast)
	var dist := maxf(0.45,at.distance_to(hit.position)-0.22) if hit else 5.6
	gap = minf(gap+dt*7.5,dist)
	camera.position = at+dir.z*gap
	camera.basis = dir

func move(dt: float):
	aim(dt)
	immunity -= dt
	stun -= dt
	swing -= dt
	dodge -= dt
	if dead:
		if stun<=0:
			var d: Vector3 = (g.houses[g.home].base-g.checkpoint) if g.home<3 else g.roof-g.checkpoint
			if g.home==3 and not g.fighting: d=g.first_step-g.checkpoint
			if (d*FLAT).length()<0.1: d = g.houses[g.home].heading if g.home<3 else Vector3.FORWARD
			spawn(g.checkpoint,(d*FLAT).normalized())
			immunity = 1.9
		else:
			animate("die")
		return
	if g.rising or g.victory>0:
		velocity = Vector3.ZERO
		speed = Vector3.ZERO
		animate("cheer" if g.victory>0 else "idle")
		return
	var stick := Input.get_vector("left","right","forward","back")
	var run := Basis(UP,yaw)*Vector3(stick.x,0,stick.y)
	var air := not is_on_floor()
	var prev := grounded
	if not air:
		grace = 0.14
	else:
		grace -= dt
	buffer -= dt
	if Input.is_action_just_pressed("a"): buffer = 0.16
	if run.length_squared()>0.01 and dodge<0.54:
		facing = run.normalized()
	basis = Basis(UP,lerp_angle(rotation.y,atan2(-facing.x,-facing.z),minf(dt*16.0,1.0)))
	if stun<=0:
		if Input.is_action_just_pressed("r") and dodge<=0 and not air:
			dodge = 0.87
			Yard.did("roll")
			evading = facing
			swing = 0.0
		if buffer>0 and grace>0:
			velocity.y = 10.45
			if g.art: g.art.audio.sound("leap",-18)
			grace = 0.0
			buffer = 0.0
			grounded = null
			air = true
		if Input.is_action_pressed("b") and swing<=0 and dodge<0.54:
			swing = 0.56
			if g.art: g.art.audio.sound("swish",-12)
			for f in g.foes:
				if f.hp>0 and position.distance_to(f.position)<2.95:
					var vec: Vector3 = (f.position-position)*FLAT
					if vec.length()>0.15: facing = vec.normalized()
					f.hit()
	var target := run*5.15
	if dodge>0.54: target = evading*8.4
	if stun>0.0: target = Vector3.ZERO
	speed = speed.move_toward(target,(22.0 if air else 40.0)*dt)
	var carry := Vector3.ZERO
	if grounded and g.gears.has(grounded):
		var wheel: Dictionary = g.gears[grounded]
		if wheel.piston:
			position.y += grounded.position.y - wheel.get("last_y",grounded.position.y)
			wheel.last_y = grounded.position.y
		else:
			carry = UP.cross(position-grounded.position)*wheel.rate
	impulse = impulse.move_toward(Vector3.ZERO,dt*12)
	velocity = speed + impulse + carry + wind + UP*(velocity.y-24.0*dt)
	wind = Vector3.ZERO
	move_and_slide()
	grounded = null
	if is_on_floor():
		if get_slide_collision_count(): grounded = get_slide_collision(0).get_collider()
		if grounded and g.gears.has(grounded):
			g.gears[grounded].last_y = grounded.position.y
			if prev!=grounded: Yard.did("moving platform")
	if not model: return
	var anim := "run" if speed.length()>2.0 else ("walk" if speed.length()>0.1 else "idle")
	if not is_on_floor(): anim = "jump" if velocity.y>0.0 else "fall"
	if swing>0.08: anim = "attack1"
	if dodge>0.5: anim = "roll"
	if stun>0: anim = "hit"
	animate(anim)

func animate(anim: String):
	if model: Lib.play(model,anim,0.09,1.4 if anim=="roll" else 1.0)

func harm(amount: float, d: Vector3, why: String, force:=4.0):
	if immunity>0 or dead or g.rising or g.victory>0: return
	if dodge>0.54:
		Yard.did("dodge a strike")
		return
	if force>0: Yard.did("knocked back")
	Yard.hurt(amount,why)
	immunity = 1.25
	stun = 0.22
	impulse = (d*FLAT).normalized()*force
	velocity.y = 3.0
	if g.art: g.art.hurt(model)
	if Yard.health<=0: kill(why)

func kill(why: String):
	if dead: return
	dead = true
	Yard.died(why)
	stun = 0.95
	g.message("Lost footing • "+why)

