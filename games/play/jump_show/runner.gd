extends Node3D

const MODELS = ["rabbit_cyan_hair","panda","rabbit_with_pigtails"]
var model: Node3D
var velocity := Vector3.ZERO
var floor_deck
var speed: float
var g: float
var takeoff: float
var grip: float
var extra := true
var grace := 0.0
var charge := 0.0
var boost := 0.0
var crouch := false
var pull := 0.0
var hook
var ledge: Vector3
var stun := 0.0
var hit := 0.0
var swim := false
var face := 0.0
var cam := Camera3D.new()
var yaw := 0.0
var pitch := 0.48
var descent := 0.0
var focus := Vector3.ZERO
var mode := 0
var zoom := 7.1
var costume: int
var steer_time := 0.0
var attached := {}
var release := 0.0
var skid := false

func create(b: int, view: int):
	costume = b
	mode = view
	speed = [6.9,6.15,6.4][b]
	g = [26.0,28.0,20.2][b]
	takeoff = sqrt(2*g*[1.82,1.94,1.87][b])
	grip = [44,29,35][b]
	Yard.me = self
	Yard.tall = [1.45,1.74,1.57][b]
	if not Lib.dark:
		model = Lib.make("sushirestaurantkit/"+MODELS[b],Yard.tall)
		add_child(model)
	get_parent().add_child(cam)
	cam.current = true
	cam.fov = 62
	cam.near = 0.08
	cam.far = 890

func reset(c):
	position = c.origin
	floor_deck = c.start
	velocity = Vector3.ZERO
	face = 0.0
	rotation.y = face
	charge = 0
	boost = 0
	grace = 0.12
	stun = 0
	hit = 0
	pull = 0
	attached = {}
	release = 0
	hook = null
	extra = true
	swim = false
	crouch = false
	focus = position
	descent = 0.0
	yaw = -PI*0.5*c.sign_x if c.radius > 0 else 0.0
	if mode == 3 and not c.radius: yaw = 1.05*c.sign_x
	pitch = [0.46,0.68,0.48,0.55][mode]
	zoom = [6.45,7.86,7.03,8.0][mode]
	steer_time = 0.5
	camera(c,0.0)

func camera(c, dt: float):
	var stick := Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= stick.x * dt * 2.95
	pitch = clampf(pitch + stick.y*dt*1.88,0.25,1.12)
	steer_time -= dt
	if absf(stick.x)>0.08:
		steer_time = 0.72
	if steer_time<=0 and (mode<2 or c.radius) and Vector2(velocity.x,velocity.z).length()>2.5:
		yaw = lerp_angle(yaw,face,dt*2.3)
	focus.x = position.x
	focus.z = position.z
	focus.y = lerpf(focus.y,position.y,1.0-exp(-dt*8.0))
	var grade := 0.0
	if c.title=="Snow Chute":
		for d in c.decks:
			if d.type!="slide": continue
			var ahead: float = d.position.z-position.z
			if ahead>=-7 and ahead<11:
				grade = maxf(grade,smoothstep(-7.,-2.,ahead)*(1.-smoothstep(5.,11.,ahead)))
	descent = move_toward(descent,grade,dt*3.7)
	cam.rotation = Vector3(-lerpf(pitch,maxf(pitch,.91),descent),yaw,0)
	var aim := focus+Vector3.UP*1.38
	cam.position = aim + cam.basis.z*zoom
	if c.radius:
		var off: Vector3 = (cam.position-c.core)*Vector3(1,0,1)
		var depth: float = c.radius-2.88
		if off.length() < depth:
			cam.position += off.normalized()*(depth-off.length())
			cam.look_at(aim)

func is_on_floor() -> bool:
	return floor_deck != null

func move(c, dt: float):
	var stick := Input.get_vector("left","right","forward","back")
	var forward := (-cam.basis.z * Vector3(1,0,1)).normalized()
	var dir := cam.basis.x*stick.x-forward*stick.y
	var a := Input.is_action_just_pressed("a")
	var b := Input.is_action_just_pressed("b")
	var low := Input.is_action_pressed("zl")
	if stick.length()>0.05 or a or b: c.running = true
	if a or b: charge = 0.14
	else: charge -= dt
	stun -= dt
	hit -= dt
	boost -= dt
	release -= dt
	if attached:
		var n: Node3D = attached.node
		velocity = Vector3.ZERO
		position.z = n.global_position.z+.24
		position.x = move_toward(position.x,n.global_position.x,dt*4)
		var up := clampf(-dir.z+absf(dir.x)*.45,-1,1)
		if up<0 or low:
			attached = {}
			release = .32
			velocity.z = 2.7
			return
		var high: float = attached.deck.position.y
		position.y += (3.45+up*1.87)*dt
		if position.y>=high or (a and high-position.y<1.24):
			velocity = Vector3(0,takeoff*.73,-3.2)
			release = .55
			attached = {}
			extra = true
		return
	if pull > 0:
		pull = maxf(pull-dt,0)
		position = hook.to_global(ledge) - Vector3.UP * 0.94*pull/0.22
		if pull <= 0:
			land(hook)
			hook = null
		return
	var flat := velocity * Vector3(1,0,1)
	if dir.length()>0.05 and stun<=0:
		face = lerp_angle(face,atan2(-dir.x,-dir.z),dt*16)
		rotation.y = face
	if floor_deck:
		grace = 0.115
		extra = true
	else:
		grace -= dt
	crouch = low and is_on_floor()
	var stride := speed
	var accel := grip if floor_deck else grip*0.52
	var flow := Vector3.ZERO
	if floor_deck:
		match floor_deck.type:
			"ice": accel = 7.5
			"tilt": flow.x = -sin(floor_deck.rotation.z)*4.2
			"belt": flow = floor_deck.flow
			"slide":
				accel *= 0.16
				flat.z -= g*absf(sin(floor_deck.rotation.x))*dt
				flat.z = maxf(flat.z,-10.7)
			"spring":
				velocity.y = sqrt(2*g*6.2)
				floor_deck = null
				grace = 0
				Yard.did("bounce")
	if swim:
		stride *= 0.6
		accel = 12
	if crouch:
		if flat.length()>4:
			accel *= 0.33
			if Input.is_action_just_pressed("zl"): Yard.did("slide")
		stride *= 0.48
	if dir.dot(flat)<-3.2 and floor_deck:
		if not skid: Yard.did("skid")
		skid = true
		accel *= 0.71
	else:
		skid = false
	if stun<=0:
		if charge>0 and (grace>0 or extra or swim):
			if b and grace>0 and flat.length()>speed*0.46:
				boost = 0.72
				flat = flat.normalized()*speed*1.57
				Yard.did("long jump")
			elif grace<=0 and not swim:
				extra = false
				Yard.did("double jump")
			velocity.y = takeoff*(1.09 if boost>0 and floor_deck else (0.9 if not extra else 1.0))
			floor_deck = null
			grace = 0.0
			charge = 0.0
			crouch = false
			swim = false
		flat = flat.move_toward(dir*stride*(1.55 if boost>0 else 1.0),dt*accel)
	velocity = flat + Vector3.UP*(velocity.y - g*dt)
	var old := position
	position += (velocity+flow)*dt
	if c.radius:
		var off: Vector3 = (position-c.core)*Vector3(1,0,1)
		var edge: float = c.radius-4.15
		if off.length()<edge:
			position += off.normalized()*(edge-off.length())
	if release<=0 and stun<=0:
		for f in c.posts:
			var n: Node3D = f.node
			var off := position-n.global_position
			var high: float = f.deck.position.y
			if off.y<-.92 or position.y>=high-.29 or absf(off.x)>3.15 or off.z>1.06 or off.z<-.82: continue
			if dir.z>.05: continue
			if f.type=="wall":
				if off.z<.46:
					position.z = n.global_position.z+.46
					velocity.z = 0.0
					if off.y>.22:
						velocity.y=maxf(velocity.y,-1.1)
						if charge>0 or a:
							velocity.y = sqrt(2*g*5.65)
							velocity.z = 3.15
							charge = 0
							boost = 0
							extra = true
							release = .56
							Yard.did("wall kick")
			elif absf(off.x)<(2.7 if f.type=="net" else 1.28) and dir.z<-.08:
				attached = f
				floor_deck = null
				Yard.did("climb")
				return
			elif off.z<.35:
				position.z = n.global_position.z+.35
				velocity.z = 0.0
	var found
	var top := -INF
	var catch
	for d in c.decks:
		if d.gone or absf(position.z-d.position.z)>d.size.y+d.size.x: continue
		var y: float = d.height(position)
		if y < top or position.y > y+0.19 or position.y < y-1.2: continue
		if not d.over(position,0.14): continue
		if velocity.y<=0 and old.y>=y-(0.39 if floor_deck else 0.10):
			found = d
			top = y
		elif not floor_deck and velocity.y<1.5 and position.y>y-0.98 and position.y<y and dir.dot(d.position-position)>0:
			catch = d
	if found:
		if found != floor_deck:
			land(found)
		position.y = top
		velocity.y = 0
	elif catch and stun<=0 and not swim:
		hook = catch
		ledge = hook.here(position)
		ledge.y = 0
		ledge.x = clampf(ledge.x,-hook.size.x*0.5+0.26,hook.size.x*0.5-0.26)
		ledge.z = clampf(ledge.z,-hook.size.y*0.5+0.26,hook.size.y*0.5-0.26)
		if hook.disc: ledge = ledge.limit_length(minf(hook.size.x,hook.size.y)*.5-.24)
		pull = 0.22
		velocity = Vector3.ZERO
		Yard.did("ledge grab")
	else:
		floor_deck = null

	if c.water:
		if not floor_deck and position.y<=c.sea-.62:
			if not swim: Yard.did("swim")
			swim = true
			position.y = c.sea-.62
			velocity.y = 0.0
			extra = true
		else: swim = false
	if floor_deck and floor_deck.type=="slide" and not floor_deck.counted:
		Yard.did("slide")
		floor_deck.counted = true

func land(d):
	floor_deck = d
	boost = 0
	velocity.y = 0
	extra = true
	if d.size.x<=2: Yard.did("narrow way")
	if d.type in ["turn","shuttle","ferry","tilt","bob"]: Yard.did("moving platform")

func animate():
	if not model: return
	model.scale.y = lerpf(model.scale.y,0.57 if crouch else 1.0,0.41)
	var v := Vector2(velocity.x,velocity.z).length()
	var action := "idle"
	if stun>0: action = "hit"
	elif pull>0 or attached: action = "climb"
	elif swim: action = "swim"
	elif not floor_deck: action = "float" if velocity.y<-1 else "jump"
	elif crouch: action = "slide" if v>3 else "sneak"
	elif v>0.22: action = "run" if v>2.6 else "walk"
	Lib.play(model,action,0.09,clampf(v/3.8,0.9,1.75) if action=="run" else 1)

