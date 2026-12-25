extends Node3D

const FLAT := Vector3(1,0,1)
const R := 0.73
const GRAVITY := 22.0
var velocity := Vector3.ZERO
var contact := true
var power := 1.0
var brake := false
var weight := 0
var floor_info := {}
var dir := Vector3.FORWARD
var lean := Vector3.ZERO
var grace := 0.0
var hurt := 0.0
var jump_wait := 0.0
var spring := 0.0
var buffer := 0.0
var dive := 0.0
var traveled := 0.0
var skid := 0.0
var off := 0.0
var from_y := 0.0
var mass: float:
	get: return 2.45 if weight == 1 else (0.56 if weight == -1 else 1.0)

func is_on_floor() -> bool:
	return contact

func reset(p: Vector3, f: Vector3):
	position = p
	dir = f
	velocity = Vector3.ZERO
	lean = Vector3.ZERO
	power = 1.0
	hurt = 1.25
	weight = 0
	contact = true
	off = 0.0
	dive = 0.0
	brake = false
	grace = 0.1
	jump_wait = 0
	buffer = 0
	spring = 0
	floor_info = {}
	from_y = p.y

func crack(g, impact: float, why: String):
	if hurt > 0: return
	hurt = 1.0
	Yard.hurt(impact*(0.77+Yard.hard*0.52),why)
	g.event("CRACK!", "hurt", position)

func step(g, dt: float):
	var track = g.track
	hurt -= dt
	jump_wait -= dt
	spring -= dt
	skid -= dt
	grace -= dt
	buffer -= dt
	if g.level >= 2 and Input.is_action_just_pressed("x"):
		weight = -1 if weight == 1 else 1
		g.event("HEAVY" if weight == 1 else "LIGHT","shift",position)
	var stick := Input.get_vector("left","right","forward","back")
	var forward: Vector3 = (-g.cam.basis.z*FLAT).normalized()
	var push := forward.cross(Vector3.UP)*stick.x-forward*stick.y
	lean = lean.lerp(push,dt*11)
	var v := velocity*FLAT
	var f := floor_info
	var surface: String = f.get("type","air")
	var water := surface == "water" and contact
	var heavy := weight == 1
	var light := weight == -1
	if Input.is_action_just_pressed("a"): buffer = 0.14
	if buffer > 0 and grace > 0 and jump_wait <= 0 and dive < 0.4:
		velocity.y = (7.0 if light else (5.1 if heavy else 6.2)) + maxf(0,velocity.y*0.55)
		contact = false
		grace = 0.0
		jump_wait = 0.35
		buffer = 0
		g.fx("hop",position)
	brake = Input.is_action_pressed("b") and power > 0.006 and contact
	if brake:
		power = maxf(power-dt*0.46,0.0)
		if power <= 0.006: Yard.did("stamina gone")
		v = v.move_toward(Vector3.ZERO,dt*22)
	elif not Input.is_action_pressed("b"):
		power = minf(1.0,power+dt*0.23)
	var accel := 11.4 if heavy else (12.8 if light else 12.2)
	var drag := 0.35
	if not contact:
		accel *= 0.37
		drag = 0.07
	elif water:
		accel *= 0.62
		drag = 0.98
		v += f.side*(2.8*sin(g.clock*1.15+track.phase))*dt
	elif surface == "sand":
		drag = 2.1
	elif surface == "ice":
		accel *= 0.55
		drag = 0.035
	if contact:
		var slope: Vector3 = f.get("grad",Vector3.ZERO)
		if surface == "climb":
			accel /= 1.0+slope.length_squared()*.95
		v -= slope * (GRAVITY/(1.0+slope.length_squared()))*dt
		if surface == "wheel":
			v += (f.side*(6.0-12*f.u)+f.f*f.x)*dt*1.75
		if surface == "stairs":
			drag += 0.44
		if v.dot(push) < -4.0 and skid <= 0:
			Yard.did("skid")
			skid = 0.65
			g.fx("skid",position)
	if surface == "magnet":
		v += f.side * (7.8*mass*sin(g.clock*2.5+track.phase))*dt
	if surface == "wind":
		var jet := smoothstep(.0,.29,minf(f.u,1.-f.u))
		var gust := .64+.36*cos(g.clock*2.5+track.phase)
		v += (f.f*9.5+f.side*3.0)*jet*gust*dt/mass
		if light and f.u > 0.24 and f.u < 0.66:
			velocity.y += 30*dt
			if contact:
				velocity.y += 2.8
				contact = false
	if surface == "drum" and absf(f.u-0.38) < 0.075 and absf(f.x) < 2.1 and contact and spring <= 0:
		velocity.y = 10.5
		v += f.f*signf(v.dot(f.f))*2.2
		contact = false
		spring = 1.4
		grace = 0
		Yard.did("bounce")
		g.fx("drum",position)
	v += push*accel*dt
	var resist := 0.122 if contact and surface != "ice" else 0.066
	v *= maxf(0.0,1.0-(drag+resist*v.length())*dt)
	if v.length_squared() > 0.35:
		dir = dir.lerp(v.normalized(),dt*9).normalized()
		rotation.y = atan2(-dir.x,-dir.z)
	if contact:
		velocity.y = v.dot(f.get("grad",Vector3.ZERO))
	else:
		velocity.y -= GRAVITY*dt*(0.81 if light else 1.0)
	velocity = v+Vector3.UP*velocity.y
	position += velocity*dt
	var new_floor: Dictionary = track.floor_at(position+Vector3.UP*dive)
	if not new_floor.is_empty() and new_floor.rail and absf(new_floor.x) > new_floor.w-0.48 and position.y-new_floor.y < 0.68:
		var normal: Vector3 = new_floor.side*signf(new_floor.x)
		var hit := v.dot(normal)
		position -= normal*(absf(new_floor.x)-new_floor.w+0.48)
		if hit > 0:
			velocity -= normal*hit*1.44
			if hit > 6.1: crack(g,0.29,"struck the rim")
	var was := contact
	contact = false
	if not new_floor.is_empty():
		off = 0
		from_y = new_floor.y
		var gap: float = position.y+dive-new_floor.y
		if gap < (0.36 if was else 0.04) and (was or velocity.y <= v.dot(new_floor.grad)+0.1):
			contact = true
			grace = 0.1
			if not was and velocity.y < -11.8 and spring < 0:
				Yard.did("hard landing")
				crack(g,0.22,"hard landing")
			if new_floor.type == "water":
				dive = move_toward(dive,1.75 if heavy else (0.18 if light else 0.36),dt*1.6)
			else:
				dive = move_toward(dive,0,dt*5)
			position.y = new_floor.y-dive
			velocity.y = v.dot(new_floor.grad)
			if new_floor.type != surface or not was:
				match new_floor.type:
					"cut","rail": Yard.did("narrow way")
					"ice": Yard.did("slide")
					"wheel","tilt": Yard.did("moving platform")
					"wind": Yard.did("wind")
					"water":
						Yard.did("float" if not heavy else "dive")
						g.fx("splash",position)
			traveled += v.length()*dt
			if traveled > 5:
				traveled -= 5
				Yard.did("roll")
	else:
		off += dt
	floor_info = new_floor
	if dive > 1.45: crack(g,0.58,"sank in the basin")
	if position.y < track.low-5 or position.y < from_y-3.2 and off > 0.2:
		g.die("fell through the sky")
