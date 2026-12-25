extends "res://yard/game.gd"

const Guard = preload("guard.gd")
const Town = preload("town.gd")
const Squad = preload("squad.gd")
const Art = preload("art.gd")
const JOBS := ["RIGGER","PATCH","KITE"]
const RADIO := ["A","B","C"]
const RING := 3.85
const KITS := [
	[["Clatter",18,0.144,0.235,34.0],["Tack",11,0.23,0.36,41.0]],
	[["Fizz",24,0.112,0.19,33.0],["Puff",14,0.19,0.29,38.0]],
	[["Whisper",10,0.235,0.39,43.0],["Sigh",7,0.33,0.56,48.0]]
]
var town := Town.new()
var squad := Squad.new()
var guards: Array[Guard] = []
var player: Guard
var masts := []
var cases := []
var balls := []
var props := []
var nests := []
var drop: Node3D
var drop_site := -1
var drop_time := 21.0
var car: StaticBody3D
var armor := 0.0
var driving := false
var fixing := 0.0
var car_ready := 0.0
var depot_run := false
var camera := Camera3D.new()
var boom := PhysicsShapeQueryParameters3D.new()
var view
var first := false
var yaw := 0.0
var tilt := -0.09
var zoom := 0.0
var recoil := 0.0
var hook := 0.0
var anchor := Vector3.ZERO
var alert := 0.0
var hit_dir := Vector3.ZERO
var hit_mark := 0.0
var hit_kind := ""
var topic := ""
var report := ""
var message := ""
var expires := 0.0
var until := 0.0
var clock := 0.0
var frame := 0
var colors := []
var weapons := []
var score := [0.0,0.0]
var limit: float
var stage := 0
var hot := 0
var shift := 0.0
var fog := 0.0
var period: float
var sight := 44.0
var kills := 0
var sends := 0
var job: int
var reload_time := 1.4
var pending := 0.0
var target := -1
var chosen := -1
var aim_lock := -1
var order := -1
var order_end := 0.0
var held := [false,false,false]
var hot_order := 1
var linked := [0.0,0.0]

func about() -> Dictionary:
	return {"title":"Gale Post  /  Signal War",
	"manual":"You're Rook, captain of five wind-up couriers. Fill your left signal bar first! Run into the painted radio rings. Only one team in a ring can send. The gold frequency pays triple and moves. Captains charge the team link by holding a clear radio. It stores up to 25 seconds. A low link runs at a third of normal speed. Catch the striped air drop and carry its cell back to a clear ring for a burst. Fog hides long shots. Lead cork bolts with the right stick, use the left stick to strafe. Guns reload when empty. Walk over cases to resupply. Duck behind bags. Hold or tap X repeatedly beside the armored van to mend it and board, tap to leave. Change kit with L at your depot or while down. Y builds a gun and wall as Rigger, heals and revives nearby friends as Patch, or grapples ahead as the quiet Kite. R calls your wing to the radio closest to your sights. Enemy lookouts learn your routes. Get patched up before your spring runs down or return at the depot.",
	"buttons":{"zr":"Fire","a":"Jump","y":"Use class tool","x":"Reload / fix and board / exit","b":"Crouch or slide","zl":"Aim precisely","r":"Rally at radio","l":"Switch kit at base or down"},
	"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":7}

func build(r: RandomNumberGenerator):
	Lib.style = "toon"
	town.build(self,r)
	limit = roundf(840+Yard.hard*90)
	period = r.randf_range(66,94)
	shift = r.randf_range(29,37)
	hot_order = r.randi_range(1,2)
	colors = [[Color("26ebff"),Color("ff4350")],[Color("60ff99"),Color("fe4695")],[Color("ffcd39"),Color("8e70ff")],[Color("58aaff"),Color("ff782f")]][r.randi()%4]
	first = r.randf() < 0.48 or Yard.feel.get("eyes",false)
	for k in 3:
		weapons.append(KITS[k][r.randi()%2])
		var node := Node3D.new()
		add_child(node)
		node.position = town.sites[town.stops[k]]
		var base := Vector3(-2.15 if k%2 else 2.15,0,2.0)
		var pole := town.solid(node.position+base,Vector3(1.04,1.32,1.04))
		pole.get_child(0).position.y = 0.66
		town.solid(pole.position+Vector3.UP*3.65,Vector3(0.32,4.66,0.32))
		masts.append({"node":node,"pole":pole,"pos":node.position,"team":-1,"flags":0,"leader":false})
		Yard.thing(pole,"radio "+RADIO[k],{"good":true,"size":Vector3(1,6,1)})
	for c in town.cases:
		var node := Node3D.new()
		node.position = c[0]
		add_child(node)
		cases.append({"node":node,"kind":c[1],"ready":0.0,"lane":c[2]})
		Yard.thing(node,"aid" if c[1] else "ammo",{"good":true})
	drop = Node3D.new()
	drop.visible = false
	add_child(drop)
	Yard.thing(drop,"express cell",{"good":true})
	car = town.solid(town.depot,Vector3(2.3,1.85,3.5),Basis(Vector3.UP,PI/2),8)
	car.get_child(0).position.y = 0.94
	Yard.thing(car,"armored van",{"use":true,"size":Vector3(2.3,2,3.5)})
	job = r.randi()%3
	for i in 10:
		var side := int(i >= 5)
		var p: Vector3 = town.depots[side]+Vector3([0,-1.7,1.65,-3.7,3.65][i%5],0,[1.6,-0.5,-1.45,-2.1,-2.4][i%5]*(1-2*side))
		var f := Guard.new(i,job if not i else [0,1,2,0,1][i%5],p)
		add_child(f)
		guards.append(f)
		f.rotation.y = PI*side
		supply(f)
		if i:
			Yard.thing(f,("opponent " if side else "wing ")+f.call,{"hurts":side==1,"good":not side,"size":Vector3(1,1.85,1)})
	player = guards[0]
	Yard.me = player
	Yard.tall = 1.85
	yaw = bearing(masts[0].pos-player.position)
	squad.start(self)
	add_child(camera)
	var sphere := SphereShape3D.new()
	sphere.radius = 0.27
	boom.shape = sphere
	boom.collision_mask = 1|8|16
	camera.near = 0.045
	camera.far = 260
	camera.current = true
	lens()
	for i in 3:
		for s in [-1,1]:
			var b := RigidBody3D.new()
			b.position = masts[i].pos+Vector3(1.85*s,0.12,-1.6)
			b.collision_layer = 8
			b.collision_mask = 1|8
			b.mass = 2.2
			var c := CollisionShape3D.new()
			c.shape = CylinderShape3D.new()
			c.shape.height = 0.86
			c.shape.radius = 0.33
			c.position.y = 0.43
			b.add_child(c)
			add_child(b)
			props.append(b)
			Yard.thing(b,"mail drum",{"size":Vector3(0.7,0.86,0.7)})
	var palette := r.randi()
	if not Lib.dark:
		view = Art.new()
		add_child(view)
		view.build(self,palette)
	refresh()

func supply(f: Guard):
	f.rounds = weapons[f.job][1]
	f.stock = f.rounds*3
	f.reload = 0

func bearing(v: Vector3) -> float:
	return atan2(-v.x,-v.z)

func flat(v: Vector3) -> Vector3:
	return Vector3(v.x,0,v.z)

func ray(a: Vector3, b: Vector3, mask := 1) -> Dictionary:
	if a.is_equal_approx(b):
		return {}
	return get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(a,b,mask))

func say(f: Guard, text: String, force := false):
	if f.team == 0 and (force or clock >= expires):
		topic = f.call.to_upper()
		report = text
		expires = clock+2.6

func note(text: String):
	message = text
	until = clock+1.9

func eye(f: Guard) -> Vector3:
	return f.position+Vector3.UP*(2.26 if f==player and driving else (0.84 if f.low else 1.32))

func lens():
	var back := Basis(Vector3.UP,yaw).z
	var right := Basis(Vector3.UP,yaw).x
	var h := 1.5 if first else 1.72
	var focus := player.position+Vector3.UP*(3.38 if driving else (h*player.stance + maxf(0,0.55*(1-player.stance))))
	var dist := (5.7 if driving else (0.0 if first else 3.12-zoom*1.45))
	var pos := focus+(back*cos(tilt)-Vector3.UP*sin(tilt))*dist+right*(0.8 if not driving and not first else 0.0)
	if dist>0:
		boom.transform = Transform3D(Basis.IDENTITY,focus)
		boom.motion = pos-focus
		var sweep := get_world_3d().direct_space_state.cast_motion(boom)
		if sweep.size()==2:
			pos = focus.lerp(pos,sweep[0])
		var line := PhysicsRayQueryParameters3D.create(focus,pos,1|8|16)
		line.hit_from_inside = true
		if not pos.is_equal_approx(focus) and get_world_3d().direct_space_state.intersect_ray(line):
			pos = focus
	camera.position = pos
	camera.rotation = Vector3(tilt+recoil*0.034,yaw,0)
	camera.fov = (69.0 if first else 62.0) - zoom*17.0 + (3 if player.sliding>0 else 0)
	player.rotation.y = yaw

func controls(d: float):
	var s := Input.get_vector("left","right","forward","back")
	var look := Input.get_vector("look_left","look_right","look_up","look_down")
	var action := Input.is_action_just_pressed("x")
	var firing := Input.is_action_pressed("zr")
	zoom = move_toward(zoom,float(Input.is_action_pressed("zl")),6*d)
	yaw -= look.x * d*(3.9-zoom*1.9)
	tilt = clampf(tilt-look.y*d*(2.65-zoom),-0.42-zoom*0.88,1.02)
	var f := player
	var speed: float = (7.25+0.35*f.job)*Yard.feel.get("run",1.0)
	var dir := Vector3(s.x,0,s.y).rotated(Vector3.UP,yaw)
	if f.position.y>2.7 and f.is_on_floor() and absf(f.position.x-town.bridge.x)<4.0 and absf(f.position.z-town.bridge.z)<1.3 and frame%20==0:
		Yard.did("narrow way")
	var duck := Input.is_action_pressed("b") and not driving
	if duck and not f.low and flat(f.velocity).length()>5.0 and f.is_on_floor():
		f.sliding = 0.46
		f.velocity += flat(f.velocity).normalized()*3.1
		Yard.did("slide")
	f.crouch(duck or f.sliding>0)
	f.stance = move_toward(f.stance,0.52 if f.low else 1.0,d*5.0)
	if f.low and s.length()>0.2 and frame%30==0:
		Yard.did("sneak")
	if not driving and f.is_on_floor() and Input.is_action_just_pressed("a"):
		f.velocity.y = 9.0
		f.sliding = 0.0
	if flat(f.velocity).dot(dir)<-5.0 and f.is_on_floor() and not driving:
		Yard.did("skid")
	if driving:
		speed = 11.8
		car.position = f.position
		car.rotation.y = lerp_angle(car.rotation.y,bearing(dir) if dir.length()>0.2 else yaw,0.09)
		if action and f.is_on_floor() and clock>car_ready:
			unload()
	elif car.visible and f.position.distance_to(car.position)<3.4 and clock>car_ready:
		if Input.is_action_pressed("x"):
			fixing += d*(1.7 if action else 1.0)
			speed = 0.0
			if fixing > 1.35 or armor>0.9:
				board()
		else:
			fixing = maxf(0,fixing-d*0.19)
	else:
		fixing = 0
		if action:
			load_gun(f)
	f.walk = dir*speed*(0.46 if f.low else (1.0-zoom*0.48))
	if hook>0:
		var toward := anchor + Vector3.UP*1.62 - f.position
		hook -= d
		if toward.length() < 1.6:
			hook = 0
		else:
			f.velocity = toward.normalized()*19+Vector3.UP*3.8
	f.motor(d)
	lens()
	if driving:
		car.position = f.position
	if Input.is_action_just_pressed("r"):
		var best := -2.0
		for k in 3:
			var fit := flat(masts[k].pos-f.position).normalized().dot(-f.basis.z)
			if fit > best:
				best = fit
				order = k
		order_end = clock+16
		Yard.did("command")
		say(f,"Rally at "+RADIO[order]+"!",true)
	if Input.is_action_just_pressed("y") and not driving:
		tool(f)
	if f.reload>0:
		f.reload -= d
		if f.reload<=0:
			var amount := mini(f.stock,weapons[f.job][1]-f.rounds)
			f.stock -= amount
			f.rounds += amount
			Yard.did("reload")
			if f.rounds>amount:
				Yard.did("prepare")
		return
	if firing:
		pending = clock+0.25
	if clock<pending and f.fire<=clock:
		if not f.rounds and not driving:
			load_gun(f)
		else:
			shoot()

func load_gun(f: Guard):
	if f.stock>0 and f.rounds<weapons[f.job][1] and f.reload<=0:
		f.reload = reload_time
		pending = 0

func board():
	if armor<0.9:
		Yard.did("tool on obstacle")
		Yard.treat("mended the van")
	armor = 1.0
	depot_run = false
	car_ready = clock+0.69
	driving = true
	fixing = 0
	car.collision_layer = 0
	player.position = car.position
	tilt = -0.23
	player.velocity = Vector3.ZERO
	player.crouch(false)
	player.cap.shape = CylinderShape3D.new()
	player.cap.shape.height = 2.15
	player.cap.shape.radius = 1.25
	player.cap.position.y = 1.075
	Yard.tall = 2.15
	Yard.did("ride")
	note("VAN READY   /   X  Exit")

func unload():
	driving = false
	player.cap.shape = CapsuleShape3D.new()
	player.cap.shape.radius = 0.47
	player.cap.shape.height = 1.86
	player.cap.position.y = 0.93
	Yard.tall = 1.85
	car.collision_layer = 8
	car_ready = clock+1.1
	for side in [car.basis.x,-car.basis.x,car.basis.z,-car.basis.z,Vector3.UP]:
		var point: Vector3 = car.position+side*(2.15 if side==Vector3.UP else 2.55)
		if not ray(eye(player),point+Vector3.UP):
			player.position = point
			break
	player.velocity = Vector3.ZERO

func lock_on() -> int:
	var best := 0.0
	var who := -1
	var ahead := -camera.basis.z
	for i in range(5,10):
		var f := guards[i]
		if f.dead>0:
			continue
		var v := eye(f)-camera.position
		var distance := v.length()
		var fit := v.normalized().dot(ahead)
		var cone := (0.31-0.12*Yard.hard+1.0/maxf(2,distance))*(1-zoom*0.78)
		if distance<sight+2 and fit>cos(cone) and fit>best and not ray(eye(player),eye(f),1|8):
			best = fit
			who = i
	return who

func shoot():
	var f := player
	var gun: Array = weapons[f.job]
	var from := eye(f)
	var speed: float = 49 if driving else gun[4]
	var shot := -camera.basis.z
	var point := camera.position+shot*70
	var h := ray(camera.position,point,1|8|4)
	if h:
		point = h.position
	aim_lock = lock_on()
	if aim_lock>=0 and zoom < 0.9:
		var t := guards[aim_lock]
		point = eye(t)+t.velocity*(minf(0.22,from.distance_to(eye(t))/speed)*0.72)
		Yard.did("lock on")
	f.aim = from.direction_to(point)
	f.fire = clock+(0.38 if driving else gun[2])
	recoil = 1.0
	if not driving:
		f.rounds -= 1
		if f.rounds == 0:
			load_gun(f)
	Yard.did("shoot")
	launch(f,from,f.aim,speed,0.69 if driving else gun[3],driving)

func launch(f: Guard, from: Vector3, dir: Vector3, speed: float, power: float, big := false, sentry := false):
	if not sentry:
		f.last_fire = clock
	balls.append([from,dir*speed,power,f.id,clock+1.58,big])
	if view:
		view.shot(from,dir,f,big)

func project(d: float):
	for i in range(balls.size()-1,-1,-1):
		var p: Array = balls[i]
		var a: Vector3 = p[0]
		var b: Vector3 = a+p[1]*d
		var f := guards[p[3]]
		var h := ray(a,b,(4 if f.team==0 else 2)|1|8)
		if h:
			var body = h.collider
			var pos: Vector3 = h.position
			if body is Guard:
				var head: bool = pos.y-body.position.y > (0.9 if body.low else 1.51)
				hurt(body,f,p[2]*(1.52 if head else 1.0),p[1].normalized())
				if f==player:
					if head:
						Yard.did("headshot")
					if flat(body.velocity).length()>2:
						Yard.did("moving target")
			elif body is RigidBody3D:
				body.apply_impulse(p[1]*0.17,pos-body.position)
				if f==player:
					Yard.did("topple")
			elif body.has_meta("nest"):
				body.set_meta("hp",body.get_meta("hp")-p[2])
			if p[5]:
				for t in guards:
					if t.team!=f.team and t!=body and eye(t).distance_to(pos)<2.6 and not ray(pos+h.normal*0.06,eye(t)):
						hurt(t,f,0.4,pos.direction_to(eye(t)))
			if view:
				view.pop(pos,colors[f.team],p[5])
			balls.remove_at(i)
		elif p[4]<clock:
			balls.remove_at(i)
		else:
			p[0] = b

func hurt(t: Guard, f: Guard, pain: float, dir: Vector3):
	if t.dead>0 or t.shield>clock:
		return
	t.last_hit = clock
	t.shove += dir*1.8
	if t == player:
		if driving:
			armor -= pain*0.55
			pain *= 0.12
			if armor<=0:
				unload()
				note("VAN DISABLED")
		alert = 0.6
		hit_dir = f.position-t.position
		Yard.hurt(pain,"tagged by "+f.call)
		t.hp = Yard.health
		Yard.did("knocked back")
	else:
		t.hp -= pain
	if f == player:
		hit_mark = 0.28
		hit_kind = "-%d" % roundi(pain*100)
		Yard.did("hit")
		Yard.treat("tagged "+t.call)
	if t.hp>0:
		return
	t.dead = 6.0-1.9*Yard.hard if t.team else 5.1
	t.collision_layer = 0
	t.velocity = Vector3.ZERO
	t.shove = Vector3.ZERO
	t.cell = false
	t.target = -1
	t.crouch(false)
	t.held = -1
	if t==player:
		hook = 0
		aim_lock = -1
		if driving:
			unload()
		note("TAGGED BY "+f.call.to_upper())
	if f==player:
		hit_kind = "OUT"
		kills += 1
		Yard.treat("downed "+t.call)
		Yard.did("down a foe")

func return_to_field(f: Guard, revive := false):
	f.dead = 0
	f.hp = 0.62 if revive else 1.0
	f.shield = clock+(1.1 if revive else 2.3)
	f.collision_layer = 2 if not f.team else 4
	if not revive:
		f.position = f.base
		f.gear = 0
		supply(f)
	if f==player:
		if revive:
			Yard.heal(f.hp,"revived")
			Yard.did("helped")
			note("BACK ON AIR")
		else:
			Yard.died("spring reset")
			depot_run = hot!=0 and car.position.distance_to(f.position)<8.0
			yaw = bearing(masts[hot].pos-f.position)
			tilt = -0.09
		f.job = job
		f.low = true
		f.crouch(false)
		f.stance = 1
		supply(f)

func heal(f: Guard, amount: float):
	if f == player:
		Yard.heal(amount)
		if clock-f.last_hit<3:
			Yard.did("heal in danger")
	f.hp = minf(f.hp+amount,1)

func tool(f: Guard):
	if clock<f.gear:
		return
	match f.job:
		0:
			var face := -f.basis.z
			var p := f.position+face*1.6
			if ray(eye(f),p+Vector3.UP*1.2,1|8) or f.position.y>0.5 or ray(p-f.basis.x*1.35+Vector3.UP*0.54,p+f.basis.x*1.35+Vector3.UP*0.54,1|8):
				if f==player:
					note("Find open ground")
				return
			p.y = 0
			for other in guards:
				if other.position.distance_to(p)<1.42 and other.dead<=0:
					return
			var b := town.solid(p,Vector3(2.6,1.18,0.54),Basis(Vector3.UP,f.rotation.y),8)
			b.get_child(0).position.y = 0.59
			b.set_meta("nest",true)
			b.set_meta("hp",1.75)
			nests.append({"body":b,"id":f.id,"ends":clock+17,"fire":clock+0.6})
			Yard.thing(b,"cover turret",{"hurts":bool(f.team),"size":Vector3(2.6,1.8,0.6)})
			if view:
				view.nest(b,f.team)
			f.gear = clock+21
			if f==player:
				Yard.did("craft")
				note("SENTRY ONLINE")
		1:
			var used := false
			for t in guards:
				if t.team!=f.team or t.position.distance_to(f.position)>5.7 or t.hp>=1 or ray(eye(f),eye(t)):
					continue
				used = true
				if t.dead>0:
					return_to_field(t,true)
					if f==player:
						Yard.treat("revived "+t.call)
				else:
					heal(t,0.46)
					if t==player and t!=f:
						Yard.did("helped")
				if view:
					view.pop(eye(t),Color("72ff70"),true)
			if not used and f==player:
				note("No injuries nearby")
			if used:
				f.gear = clock+12
				say(f,"Fresh springs!",true)
		2:
			var to := -camera.basis.z if f==player else f.walk.normalized()
			var h := ray(eye(f),eye(f)+to*16)
			var point: Vector3 = h.position if h else eye(f)+to*13
			if f==player:
				if not h:
					var ground := ray(point,point+Vector3.DOWN*18)
					if ground:
						point = ground.position
				anchor = point
				hook = minf(0.69,point.distance_to(f.position)/19)
				Yard.did("swing")
			else:
				f.velocity = to*10+Vector3.UP*8
			f.gear = clock+6.5

func sentries():
	for i in range(nests.size()-1,-1,-1):
		var n: Dictionary = nests[i]
		var b: StaticBody3D = n.body
		if n.ends<clock or b.get_meta("hp")<=0:
			Yard.forget(b)
			b.free()
			nests.remove_at(i)
		elif n.fire<=clock:
			var f := guards[n.id]
			var p := b.position+Vector3.UP*1.57
			var best := minf(17,sight)
			var target_id := -1
			for t in guards:
				var dist := p.distance_to(eye(t))
				if t.team!=f.team and t.dead<=0 and dist<best and not ray(p,eye(t),1|8):
					best = dist
					target_id = t.id
			if target_id>=0:
				var dir := p.direction_to(eye(guards[target_id]))
				launch(f,p,dir,30,0.12,false,true)
				n.fire = clock+0.54
				if view:
					view.swivel(b,dir)

func freight(d: float):
	if clock>=drop_time:
		if drop_site<0:
			drop_site = town.drops[Yard.r.randi()%town.drops.size()]
			drop.position = town.sites[drop_site] + Vector3.UP*20
			drop.visible = true
			drop_time = clock+23
			say(guards[1],"Express incoming!",true)
		else:
			drop_site = -1
			drop.visible = false
			drop_time = clock+28
	if drop_site>=0:
		var landing: float = town.sites[drop_site].y
		drop.position.y = maxf(landing,drop.position.y-d*3.5)
		for f in guards:
			if f.dead<=0 and not f.cell and f.position.distance_to(drop.position)<1.95 and drop.position.y-landing<1.9:
				f.cell = true
				supply(f)
				heal(f,0.4)
				drop_site = -1
				drop.visible = false
				drop_time = clock+37
				if f==player:
					Yard.did("race")
					Yard.did("take")
					Yard.did("carry")
					Yard.treat("caught express")
					note("CELL   /   Return to a radio")
				else:
					say(guards[1],"They got the cell!" if f.team else f.call+" has the cell.",true)
				break
	for c in cases:
		if clock<c.ready:
			continue
		c.node.visible = true
		for f in guards:
			if f.dead>0 or f.position.distance_squared_to(c.node.position)>2.9:
				continue
			if c.kind==1 and f.hp<0.96:
				heal(f,0.48)
			elif c.kind==0 and f.stock<weapons[f.job][1]*2:
				f.stock = weapons[f.job][1]*3
			else:
				continue
			c.ready = clock+16
			c.node.visible = false
			if f==player:
				Yard.did("take")
				Yard.treat("aid" if c.kind else "ammo")
				note("PATCHED UP" if c.kind else "AMMO FULL")
			break

func transmit(d: float):
	if clock>=shift:
		hot = (hot+hot_order)%3
		shift = clock+Yard.r.randf_range(28,39)
		chosen = -1
		say(guards[2],"Triple band on "+RADIO[hot]+"!",true)
	for m in masts:
		m.flags = 0
		m.leader = false
	for f in guards:
		if f.dead>0:
			continue
		f.held = -1
		for k in 3:
			var m: Dictionary = masts[k]
			if f.position.distance_squared_to(m.pos) < RING*RING:
				f.held = k
				m.flags |= (1 << f.team)
				if f.id%5==0:
					m.leader = true
				if not f.team and f==player and not held[k]:
					held[k] = true
					Yard.did("choose the way")
	for k in 3:
		var m: Dictionary = masts[k]
		m.team = m.flags-1 if m.flags in [1,2] else -1
		if m.team<0:
			continue
		if m.leader:
			linked[m.team] = minf(clock+25,maxf(clock,linked[m.team])+5*d)
		var scale := 1.0 if linked[m.team]>=clock else 0.32
		score[m.team] += d*scale*((3 if k==hot else 1)+int(m.leader))
		for f in guards:
			if f.held==k and f.cell:
				f.cell = false
				score[m.team] += roundf(48*scale)
				if f==player:
					sends += 1
					Yard.did("put down")
					if f.knows==k:
						Yard.did("come back with it")
					note("EXPRESS   +48")
					Yard.treat("cell delivered")
				else:
					say(guards[3],"Rivals sent a cell!" if f.team else f.call+" sent a cell!",true)
			if f.held==k:
				f.knows = k
	while stage<20 and score[0]>=limit*(stage+1)/20.0:
		stage += 1
		Yard.gain(0.05,"signal %d%%" % (stage*5))
	if score[0]>=limit or score[1]>=limit:
		Yard.over(score[0]>=limit,"signal complete")

func _physics_process(d: float):
	if Yard.ended:
		return
	frame += 1
	clock += d
	fog = smoothstep(0.45,0.94,cos(TAU*(clock/period-0.55)))
	sight = lerpf(43,14,fog)
	alert = maxf(0,alert-d)
	hit_mark = maxf(0,hit_mark-d)
	recoil = maxf(0,recoil-d*6)
	if (player.dead>0 or player.position.distance_to(player.base)<6) and Input.is_action_just_pressed("l") and not driving:
		job = (job+1)%3
		player.job = job
		supply(player)
		if view:
			view.change_kit()
		note(JOBS[job]+"   /   "+weapons[job][0])
	for f in guards:
		if f.dead>0:
			f.dead -= d
			if f.dead<=0:
				return_to_field(f)
			continue
		if f.position.y < -6:
			f.shield = 0
			hurt(f,guards[5-f.team*5],20,Vector3.ZERO)
			continue
		if f==player:
			f.sliding -= d
			controls(d)
		else:
			if (frame+f.id)%10==0:
				squad.think(f)
			if (frame+f.id)%2==0:
				f.motor(2*d)
	if frame%2==0:
		project(2*d)
	if frame%6==0:
		freight(6*d)
		sentries()
		transmit(6*d)
		refresh()
	if view:
		view.update(d)

func refresh():
	if player.dead>0:
		target = -1
		return
	if depot_run and (player.position.distance_to(player.base)>9.0 or hot==0):
		depot_run = false
	if chosen<0 or chosen!=hot and player.held==chosen and not player.cell:
		chosen = hot
	if player.cell:
		var best := 9999.0
		for i in 3:
			var cost: float = player.position.distance_to(masts[i].pos)+ (9 if masts[i].flags&2 else 0)
			if cost<best:
				best = cost
				chosen = i
	var nearest := 22.0
	var pick := -1
	for i in range(5,10):
		var f := guards[i]
		if f.dead>0:
			continue
		var dist := f.position.distance_to(player.position)
		if dist>sight or dist>22:
			continue
		var k := dist- (6 if target==i else 0) - (6 if f.held==chosen else 0)
		if k<nearest and not ray(eye(player),eye(f),1|8):
			nearest = k
			pick = i
	target = pick

func pack(health: bool) -> Node3D:
	var best: Node3D
	var gap := INF
	for c in cases:
		if c.kind==int(health) and c.ready<=clock:
			var d := player.position.distance_to(c.node.position)
			if d<gap:
				gap = d
				best = c.node
	return best

func wants() -> Array:
	if not player or Yard.ended:
		return []
	if player.dead>0:
		return [{"what":"regroup","at":player}]
	var k := maxi(chosen,0)
	var m: Dictionary = masts[k]
	if target>=0 and (player.rounds>0 or player.stock>0 or driving):
		var t := guards[target]
		return [{"what":"tag "+t.call,"verb":"shoot","at":eye(t),"press":"zr",
			"far":func(): return 12*t.hp+maxf(0,player.position.distance_to(t.position)-14)+maxf(0,player.position.distance_to(m.pos)-2)*0.52}]
	if depot_run and not driving and car_ready<clock:
		return [{"what":"mail van","verb":"repair","at":car,"radius":2.8,"press":"x" if player.position.distance_to(car.position)<3.4 else "",
			"far":func(): return maxf(0.0,player.position.distance_to(car.position)-3.0)+6*(1.35-fixing)}]
	if drop_site>=0 and not player.cell and drop.position.distance_to(player.position)<25 and (not driving or drop.position.y<2.5):
		return [{"what":"express","verb":"take","at":town.sites[drop_site],"radius":0.75}]
	var dry := not player.rounds and not player.stock and not driving
	if player.hp<0.37 or dry:
		var at := pack(not dry)
		if at and (dry or player.position.distance_to(at.position)<17):
			return [{"what":"ammo" if dry else "first aid","verb":"take","at":at,"radius":0.8}]
	return [{"what":"radio "+RADIO[k],"at":m.pos+Vector3.UP*1.5,"verb":"hold","radius":1.6}]

