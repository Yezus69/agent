extends Node3D
const Book = preload("res://play/big_ones/book.gd")
const UP = Vector3.UP
var g
var body
var arm
var tall
var pace
var gain
var spring
var velocity = Vector3.ZERO
var grounded = true
var climbing = false
var wind = 1.0
var roll = 0.0
var safe = 0.0
var stun = 0.0
var guard = false
var guard_age = 0.0
var rest = 0.0
var wait = 0.0
var strike = 0.0
var chain = 0
var chain_time = 0.0
var attack = ""
var sip = 0.0
var reload = 0.0
var snared = 0.0
var flashed = 0.0
var impact = 0.0
var slash = 0.0
var facing = Vector3.FORWARD
var yaw = 0.0
var pitch = 0.0
var yaw_bias = 0.0
var eyes
var step_height = 0.0

func setup(game,s):
	g = game
	body = Book.BODIES[s.body]
	arm = Book.ARMS[g.weapon]
	tall = body[2]
	pace = body[3]*Yard.feel.get("run",1.0)
	gain = body[4]*Yard.feel.get("gain",1.0)
	spring = body[5]*sqrt(Yard.feel.get("jump",1.0))
	eyes = s.eyes
	g.cam.fov = (87 if eyes else 61)+clampf(Yard.feel.get("fov",0),-4,5)

func is_on_floor():
	return grounded

func reset_at(p):
	position = p
	wind = 1.0
	safe = 0.8
	climbing = false
	velocity = Vector3.ZERO
	attack = ""
	roll = 0.0
	sip = 0.0
	rest = 0.0
	stun = 0.0
	wait = 0.0
	guard = false
	chain_time = 0.0
	snared = 0.0
	reload = 0.0
	grounded = true
	impact = 0.0

func snap(dir):
	facing = dir
	yaw = atan2(-dir.x,-dir.z)
	rotation.y = yaw
	pitch = 0
	yaw_bias = 0
	step_height = position.y
	view(0.0)

func view(dt):
	var cam = g.cam
	var s = g.layout
	var enemy = g.b
	var fighting = g.mode=="fight"
	var aim = enemy.view_target() if fighting else (g.cog.position if g.mode=="cog" else g.gate)
	var delta = g.flat(aim-position)
	var look = Input.get_vector("look_left","look_right","look_up","look_down")
	var center = Input.is_action_just_pressed("l")
	if center:
		yaw_bias = 0
		pitch = 0
		if fighting: Yard.did("lock on")
	if dt>0:
		var turn = atan2(-delta.x,-delta.z)
		if delta.length_squared()>0.2 and (fighting or center or g.mode=="cog" or g.mode in ["choose","home"] and delta.length()>4.0):
			yaw_bias = clampf(yaw_bias-look.x*dt*3.2,-2.4,2.4)
			if absf(look.x)<0.05:
				yaw_bias = move_toward(yaw_bias,0,dt*1.6)
			yaw = lerp_angle(yaw,turn+yaw_bias,1-exp(-dt*(20.0 if center else s.lag)))
		else:
			yaw -= look.x*dt*3.8
			yaw_bias = 0
		pitch = clampf(pitch-look.y*dt*1.9,-0.32 if fighting else -0.56,0.48 if fighting else 0.65)
		if absf(look.y)<0.05: pitch = move_toward(pitch,0,dt*0.59)
	var f = Vector3.FORWARD.rotated(UP,yaw)
	var d = delta.length()
	var head = position+UP*tall*0.87
	var eye_line = aim.y+enemy.tall*0.43 if fighting else aim.y+0.9
	var bob = sin(g.time*13.0)*minf(velocity.length(),6.0)*0.005
	var knock = Vector3(sin(g.time*51),cos(g.time*66),0)*g.shake*0.32
	if eyes:
		var near = clampf((enemy.rad+2.9-d)/2.45,0,1) if fighting else 0.0
		var room = near*minf(1.94,enemy.rad*1.14)
		cam.position = head+UP*(bob+near*0.32)+knock-f*room
		var y = atan2(eye_line-cam.position.y,maxf(2.6,d+room)) if fighting else -0.06
		cam.rotation = Vector3(clampf(y+pitch*(1.0-0.36*near),-1.2,1.1),yaw,0)
	else:
		step_height = lerpf(step_height,position.y,1.0-exp(-dt*8.0))
		var boom = s.cam*clampf(Yard.feel.get("distance",1.0),0.92,1.19)
		var high = s.elev+1.75+maxf(0,4-d)*0.32
		if not fighting: high += 0.85
		var center_y = (step_height*0.5+eye_line*0.5+0.45) if fighting else step_height+0.97
		var focus_d = minf(3.9,d*0.45) if fighting else 1.75
		if fighting and enemy.kind==Book.TOWER:
			center_y = maxf(center_y,2.7)
			boom += 1.0
		var ang = atan2(center_y-step_height-high,boom+focus_d)
		var lean = f.cross(UP)*(0.55 if d<4 and fighting else 0.18)
		cam.position = g.flat(position)-f*boom+UP*(step_height+high+pitch*1.7)+lean+knock
		cam.rotation = Vector3(ang+pitch*0.58,yaw,0)
	cam.rotation.z = -g.slope*0.76

func spend(cost):
	if wind<cost:
		return false
	wind -= cost
	rest = 0.47
	if wind<0.10:
		Yard.did("stamina gone")
	return true

func step(dt):
	tick_timers(dt)
	var enemy = g.b
	var fight = g.mode=="fight"
	var move = Input.get_vector("left","right","forward","back")
	var move3 = Vector3(move.x,0,move.y).rotated(UP,yaw)
	var target = enemy.focus() if fight else position+move3
	var direct = g.flat(target-position).normalized()
	var free = stun<=0 and roll<=0 and wait<=0 and sip<=0
	guard = free and Input.is_action_pressed("zl") and wind>=0.08
	guard_age = guard_age+dt if guard else 0
	if sip>0:
		sip -= dt
		if sip<=0:
			g.flask -= 1
			Yard.heal(0.46,"Drank dew")
			g.burst(position+UP,"magic")
			if fight: Yard.did("heal in danger")
			Yard.did("ration")
	if free:
		if Input.is_action_pressed("y") and g.flask>0 and Yard.health<0.93:
			sip = 0.64
		elif Input.is_action_just_pressed("r") and not climbing and spend(0.215):
			roll = 0.46
			var way = move3.normalized() if move.length()>0.1 else -facing
			velocity = way*10.5
			Yard.did("roll")
		elif not guard and fight:
			if Input.is_action_pressed("x") and reload<=0 and spend(0.13):
				swing("spark",0.23,0.58)
				reload = 2.25
			elif Input.is_action_pressed("zr") and spend(arm[6]*1.72):
				swing("heavy",arm[4]*1.63+0.11,arm[5]*1.6+0.17)
			elif Input.is_action_pressed("b") and spend(arm[6]):
				chain = (chain+1)%3 if chain_time>0 else 0
				chain_time = arm[5]+0.68
				swing("light",arm[4],arm[5])
		if Input.is_action_just_pressed("a") and (grounded or climbing):
			velocity.y = spring
			climbing = false
			grounded = false
			g.burst(position,"dust",0.6)
	if attack:
		strike -= dt
		if strike<=0:
			land_hit(enemy)
			attack = ""
			if g.mode!="fight": return
	var face = direct if fight and (roll<=0 or guard) else move3.normalized()
	if face.length_squared()>0.1 and stun<=0:
		rotation.y = lerp_angle(rotation.y,atan2(-face.x,-face.z),1.0-exp(-dt*18))
		facing = -basis.z
	if stun<=0 and roll<=0:
		var factor = 0.21 if snared>0 else (0.42 if guard or sip>0 or wait>0 else 1.0)
		var goal = move3*pace*factor
		if goal.dot(g.flat(velocity)) < -pace*pace*0.64 and grounded and roll<=-0.12 and velocity.length()<=pace+0.2:
			Yard.did("skid")
		var v = g.flat(velocity).move_toward(goal,dt*gain*(1.0 if grounded else 0.36))
		velocity.x = v.x
		velocity.z = v.z
		if g.slope!=0: velocity.x -= g.slope*14
	if climbing and (not fight or stun>0 or move3.dot(direct)<-0.55):
		climbing = false
	if fight and enemy.kind==Book.TOWER and g.dist(position,enemy.position)<enemy.rad+0.75 and move3.dot(direct)>0.18 and stun<=0 and roll<=0 and not climbing:
		climbing = true
		Yard.did("climb")
		Yard.did("ladder")
		grounded = false
	if climbing:
		position = enemy.position + enemy.forward*(enemy.rad+0.32)+UP*minf(position.y+dt*3.7,4.35)
		velocity = Vector3.ZERO
	else:
		velocity.y -= dt*24.0*Yard.feel.get("gravity",1.0)
		var next = position+velocity*dt
		if fight and enemy.position.y < 1.7 and roll<=0:
			var gap = g.flat(next-enemy.position)
			if gap.length() < enemy.rad+0.42:
				next += gap.normalized()*(enemy.rad+0.42-gap.length())
			if enemy.has_helper(): next = enemy.separate(next)
		position = g.constrain(next,0.42,true)
		var floor_y = g.floor_at(position)
		grounded = position.y<=floor_y+0.065 and velocity.y<=0
		if grounded:
			position.y = floor_y
			velocity.y = 0
	if not fight and g.flat(position).length()>g.edge(position) and not g.had_bridge:
		g.had_bridge = true
		Yard.did("narrow way")

func tick_timers(dt):
	rest -= dt
	wait -= dt
	stun -= dt
	roll -= dt
	safe -= dt
	chain_time -= dt
	reload -= dt
	snared -= dt
	flashed -= dt
	impact -= dt
	slash -= dt
	if rest<=0:
		wind = minf(wind+dt*(0.125 if guard else 0.39),1.0)

func swing(which,t,duration):
	strike = t
	attack = which
	wait = duration
	if g.art: g.art.swing(which,duration)

func land_hit(enemy):
	var strong = attack=="heavy"
	var spark = attack=="spark"
	var ranged = spark or arm[7]>0
	var reach = arm[2]+(0.46 if strong else 0.0)
	var force = arm[3]*(2.04 if strong else (1.36 if chain==2 else 1.0))
	force *= 1.0+g.level*0.105
	if spark: force = 0.94+0.08*g.level
	if strong: Yard.did("heavy strike")
	var at = enemy.focus()
	var dist = g.dist(position,at)
	if enemy.kind==Book.WITCH and enemy.decoy(position,reach,ranged): return
	if strong and g.weapon==1 and not climbing:
		var thrust = g.flat(at-position).normalized()*clampf(dist-1.6,0,1.17)
		position = g.constrain(position+thrust,0.42,true)
		dist = g.dist(position,at)
	if strong and g.weapon==2:
		g.knock(position,9,3.6)
		g.burst(position,"dust",1.2)
	if not strong and g.weapon==4 and chain==2: wind=minf(wind+0.08,1)
	if ranged:
		var speed = 24.0 if spark else float(arm[7])
		var p = position+UP*tall*0.62
		var dest = at+UP*enemy.tall*0.4
		if enemy.kind==Book.LENS and enemy.open<=0: dest = at+UP*2.71+enemy.forward*0.96
		if enemy.kind==Book.TOWER and climbing: dest = at+UP*5.3
		if enemy.kind==Book.GIANT and enemy.knots>0: dest = at+UP*0.5
		var path = dest-p
		if g.weapon==3 and strong: speed=42
		var locked = g.flat(path).normalized().dot(Vector3.FORWARD.rotated(UP,yaw))>0.42 or dist<2.25
		var v = path.normalized()*speed if locked else -g.cam.basis.z*speed
		g.fire("spark" if spark else ("arrow" if g.weapon==3 else ("comet" if strong else "bolt")),p,v,0.94 if spark else (reach+1.5)/speed,force,0.31,true)
		Yard.did("shoot")
	else:
		slash = 0.22
		if (climbing or facing.dot(g.flat(at-position).normalized())>0.05) and dist<=reach+enemy.target_radius() and not g.blocked(position,at) and at.y-position.y<2.8:
			if chain==2 and not strong: Yard.did("combo")
			enemy.struck(force,attack,position)
		else:
			g.knock(position,10.2,reach+0.8)

func hurt(amt,at,why,push):
	if safe>0 or g.mode in ["dead","finish","travel"]: return
	if roll>0.13:
		Yard.did("dodge a strike")
		safe = 0.23
		return
	if guard and (g.flat(at-position).normalized().dot(facing)>-0.3 or why=="wave"):
		if guard_age<=0.18:
			Yard.did("parry")
			safe = 0.55
			g.burst(position+UP,"sparks",1.4)
			if g.dist(g.b.position,position)<4.9 and g.b.kind not in [Book.DRAKE,Book.GIANT,Book.TOWER,Book.LENS,Book.CRAB]:
				g.b.stun(1.68)
			return
		if spend(0.16 if g.weapon==0 else 0.26):
			Yard.did("block")
			safe = 0.43
			g.burst(position+UP,"sparks")
			velocity = g.flat(position-at).normalized()*push*0.36
			stun = 0.08
			return
	Yard.hurt(amt,why)
	g.burst(position+UP,"blood")
	g.shake = 0.43
	flashed = 0.19
	impact = 0.44
	safe = 0.91
	stun = 0.33
	sip = 0
	attack = ""
	guard = false
	climbing = false
	velocity = g.flat(position-at).normalized()*push+UP*3.0
	Yard.did("knocked back")
	if Yard.health<=0: die(why)

func die(why):
	if g.mode=="dead": return
	Yard.died(why)
	g.mode = "dead"
	g.delay = 2.3
	g.retries -= 1
	g.say("The road goes dark" if g.retries<0 else "Rise again",2.25)
	velocity = Vector3.ZERO
