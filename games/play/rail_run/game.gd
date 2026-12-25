extends "res://yard/game.gd"

const Gang = preload("res://play/rail_run/gang.gd")
const Art = preload("res://play/rail_run/art.gd")
const DisplayHUD = preload("res://play/rail_run/panel.gd")
const Marks = preload("res://kit/marks.gd")
const HIGH := 3.15
const EDGE := 2.25
const SPEED := 3.55
const COLORS := ["dc4230","31a6c7","ffb627"]
const NUM := ["1","2","3"]

var hero := CharacterBody3D.new()
var cam := Camera3D.new()
var art
var mixer
var panel
var gang
var h: float
var cars := []
var jobs := []
var stations := {}
var boxes := []
var food := []
var passengers := []
var ladder: Node3D
var rear := Node3D.new()
var pin_s := 0.0
var cut := false
var drift := 0.0
var tunnel: Node3D
var bore := 0.0
var next_bore := 0.0
var bores := 0
var hit_bore := false
var switches := []
var crossing := -1
var code := [0,1,2]
var valve := 0
var best_valve := 0
var key := false
var door: StaticBody3D
var finish := 0.0
var braking := 0.0
var joint: CollisionShape3D
var limit: float
var clock := 0.0
var time := 0.0
var lives: int
var ammo: int
var checkpoint := Vector3.ZERO
var current: Dictionary
var world_s := 0.0
var climb := 0.0
var hatches := []
var hatch := {}
var on_steps := 0.0
var down := false
var hatch_time := 0.0
var reading := 0.0
var relock := false
var crouch := false
var duck_until := 0.0
var stun := 0.0
var immune := 0.0
var red := 0.0
var rope := 0.0
var action := ""
var busy := 0.0
var strike := 0.0
var combo := 0
var last_blow := -1.0
var push := Vector3.ZERO
var held: RigidBody3D
var yaw := 0.0
var pitch := 0.0
var look_idle := 0.0
var focus := Vector3.ZERO
var shake := 0.0
var note := ""
var note_t := 0.0
var end_text := ""
var hud_goal := ""
var active := 0
var near_use := ""
var chosen := ""
var last_spot := ""
var link := "walk"
var jumped := false
var jump_at := Vector3.ZERO
var grace := 0.0
var buffered := 0.0
var reverse := false
var last_floor := 0.0

func about() -> Dictionary:
	return {
		"title":"Red Mesa Express",
		"manual":"Stop the runaway before the broken bridge! Run with the left stick, look with the right. A jumps. Take a run-up at broken couplings. X works a marked object, grabs the moving ladder or takes a hatch into shelter. Hold B to chain punches or shake off a rope. Y throws a nearby outlaw or picks up and throws cargo. ZR fires a scarce round toward an enemy in view. Never shoot the passengers! ZL gets flat under tunnels, high punches and ropes. Throw the brass points before the other engine hits. Recover the conductor's seal for the mail safe. Keep the key, cut the rear loose, take the roofs and defeat Cinder Vale on the tender. Unlock the cab, read its plate and turn the numbered wheels in order. Food restores health. A fall costs a life. The bridge clock never waits.",
		"buttons":{"a":"jump","x":"use / climb","b":"punch","zl":"lie flat","y":"lift / throw","zr":"pistol"},
		"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":7
	}

func point(s: float, x := 0.0, y := 0.0) -> Vector3:
	return Vector3(x,y,-s)

func shuffle(a: Array, r: RandomNumberGenerator) -> Array:
	for i in range(a.size()-1,0,-1):
		var j := r.randi_range(0,i)
		var temp = a[i]
		a[i] = a[j]
		a[j] = temp
	return a

func build(r: RandomNumberGenerator) -> void:
	Lib.style = "toon"
	h = Yard.hard
	lives = 5 - roundi(2*h)
	ammo = 5 - roundi(h*3)
	code = shuffle(code,r)
	add_child(rear)
	add_child(hero)
	hero.collision_layer = 2
	hero.collision_mask = 1
	var shape := CollisionShape3D.new()
	shape.shape = CapsuleShape3D.new()
	shape.shape.radius = 0.31
	shape.shape.height = 1.62
	shape.position.y = 0.81
	hero.add_child(shape)
	hero.floor_snap_length = 0.16
	hero.position = point(2.6,0,0.05)
	Yard.me = hero
	Yard.tall = 1.72
	checkpoint = hero.position
	add_child(cam)
	cam.current = true
	cam.fov = 65
	cam.near = 0.06
	cam.far = 230
	focus = hero.position
	gang = Gang.new(self)
	var paint_seed := r.randi()
	var early := shuffle(["Drovers","Dining","Timber"],r)
	if r.randf() < h:
		early.insert(1,"Freight")
	var middle := shuffle(["Sleeper","Freight","Dining"],r)
	if r.randf() < 0.35+h*0.5:
		middle.insert(2,"Drovers")
	var roof := ["Bullion"] + shuffle(["Express","Boxcar"],r)
	if h > 0.5:
		roof.insert(2,"Powder")
	var order := ["Guard","Outrider"] + early + ["Points","Mail"] + middle + ["Prison","Crane"] + roof + ["Summit","Coal","Tender","Engine"]
	var s := 0.0
	var roof_n := 0
	for i in order.size():
		var kind: String = order[i]
		var length := float(r.randi_range(16,20))
		if kind == "Engine":
			length = 10
		var broken := kind in ["Outrider","Boxcar","Coal"] or (kind == "Timber" and h > 0.45)
		var gap := (1.45 + h*0.52) if broken else 0.85
		if i > 0:
			s += gap
		var top := HIGH if kind in roof or kind == "Summit" else 0.0
		if top > 0:
			roof_n += 1
		var c := {"i":i,"kind":kind,"a":s,"b":s+length,"m":s+length/2,"len":length,"y":top,"gap":gap,"jump":broken,"side":1.0 if r.randf()<0.5 else -1.0,"ground":StaticBody3D.new(),"room":kind in ["Mail","Dining","Sleeper","Prison","Engine","Express"],"blocks":[]}
		cars.append(c)
		if kind == "Crane":
			pin_s = s
		var parent = rear if pin_s == 0.0 else self
		parent.add_child(c.ground)
		layout(c,parent,r)
		s += length
	finish = s
	limit = roundf(410 - h * 134 + finish - 350)
	clock = limit
	tunnel = Node3D.new()
	add_child(tunnel)
	tunnel.position = point(finish+240,0,4.0)
	Yard.thing(tunnel,"low tunnel",{"hurts":true,"size":Vector3(6,1,5)})
	current = cars[0]
	if not Lib.dark:
		art = Art.new()
		add_child(art)
		art.make(self,paint_seed)
		panel = DisplayHUD.new()
		add_child(panel)
		panel.setup(self)
		mixer = preload("res://play/rail_run/sound.gd").new()
		add_child(mixer)
	camera(0.0)
	say("STOP THE TRAIN   /   BRIDGE OUT",3.0)

func solid(parent: CollisionObject3D, at: Vector3, size: Vector3) -> void:
	var q := CollisionShape3D.new()
	q.shape = BoxShape3D.new()
	q.shape.size = size
	q.position = at
	parent.add_child(q)

func block(c: Dictionary, a: float, b: float, x: float, w: float, height: float, what: String, level := 0.0) -> void:
	var p := point((a+b)*0.5,x,level)
	var dim := Vector3(w,height,b-a)
	solid(c.ground,p+Vector3.UP*height*0.5,dim)
	c.blocks.append([p,dim,what])

func spot(id: String, at: Vector3, radius := 1.15) -> void:
	Yard.spot(id,at,radius)
	if last_spot:
		var before := last_spot
		var open := Callable()
		if link == "release":
			open = func():return not cut
			link = "walk"
		if link == "door":
			open = func():return stations.Door.done
		Yard.road(before,id,link,open)
	last_spot = id
	link = "walk"

func station(c: Dictionary, kind: String, s: float, x: float, what: String, share: float, reach := 1.65) -> Node3D:
	var n := Node3D.new()
	(rear if c.a < pin_s or pin_s == 0.0 else self).add_child(n)
	n.position = point(s,x,c.y)
	Yard.thing(n,kind,{"good":true,"use":true,"size":Vector3(0.85,1.55,0.7)})
	var job := {"id":kind,"text":what,"node":n,"gain":share,"done":false,"reach":reach,"car":c}
	stations[kind] = job
	if not kind.begins_with("Wheel"):
		jobs.append(job)
	return n

func layout(c: Dictionary, parent: Node3D, r: RandomNumberGenerator) -> void:
	var a: float = c.a
	var b: float = c.b
	var m: float = c.m
	var x: float = c.side
	var y: float = c.y
	var k: String = c.kind
	var name_ := str(c.i)+" "
	solid(c.ground,point(m,0,(0.0 if k=="Express" else y)-0.21),Vector3(4.5,0.42,c.len))
	if k == "Express":
		solid(c.ground,point(m,0,HIGH-0.16),Vector3(4.5,0.32,c.len))
		for d in [-1,1]:
			var pos := point(m+(c.len*0.5-2.1)*d,1.04*x)
			var n := Node3D.new()
			add_child(n)
			n.position = pos
			hatches.append({"node":n,"pos":pos,"car":c})
			Yard.thing(n,"roof hatch",{"use":true,"size":Vector3(1.48,HIGH,1.7)})
		for end in [a+0.36,b-0.36]:
			block(c,end-0.12,end+0.12,0,2.16,2.79,"bulkhead")
		snack(parent,point(m,-x*0.72,0.8))
	if c.i:
		var prev: Dictionary = cars[c.i-1]
		if not c.jump and y == prev.y:
			solid(c.ground,point(a-c.gap*0.5,0,y-0.12),Vector3(1.92,0.24,c.gap+0.04))
			if k=="Crane":
				joint = c.ground.get_child(-1)
		elif y > prev.y:
			solid(c.ground,point(a-c.gap*0.5,0,-0.12),Vector3(2.6,0.24,c.gap+0.1))
			block(c,a,a+1,0,4.5,HIGH-0.4,"bulk")
			link = "climb"
		elif y < prev.y:
			link = "drop"
		elif c.jump:
			link = "jump"
	if k == "Crane":
		link = "release"
	spot(name_+"rear",point(a+1.1,0,y))
	if c.room:
		for side in [-1,1]:
			block(c,a+0.25,b-0.25,side*2.2,0.15,2.85,"wall")
			for end in [a+0.35,b-0.35]:
				block(c,end-0.1,end+0.1,1.61*side,1.12,2.9,"vestibule")
		if k != "Express":
			solid(c.ground,point(m,0,HIGH-0.14),Vector3(4.5,0.28,c.len-0.44))
	if k in ["Guard","Outrider","Points","Freight","Coal","Timber","Crane","Tender"]:
		for side in [-1,1]:
			for end in [a+1.6,b-1.6]:
				block(c,end-1.3,end+1.3,side*2.19,0.12,0.91,"rail")
	match k:
		"Guard","Freight","Outrider","Coal":
			for j in 3:
				var at := a+4+j*4.0
				block(c,at-1.3,at+1.3,x*(-1 if j%2 else 1)*1.63,1.13,1.1,"coal" if k=="Coal" else "stack")
				cargo(parent,point(at+0.2,r.randf_range(-0.34,0.34),0.34),j==1)
			if k == "Outrider" or k == "Coal" or (k=="Freight" and r.randf()<0.55+h*0.4):
				gang.add(c,"Rider" if k!="Freight" else "Roper",true)
		"Timber","Drovers":
			for side in [-1,1]:
				block(c,a+1,b-1,side*1.58,1.31,1.43 if k=="Timber" else 1.14,k)
			if k=="Timber":
				block(c,m-0.27,m+0.27,0,1.9,0.55,"log")
			else:
				gang.add(c,"Roper",false)
		"Dining","Sleeper","Prison","Mail":
			for side in [-1,1]:
				block(c,a+1.4,b-1.4,side*1.55,1.13,1.14 if k!="Prison" else 2.6,k)
			if k == "Dining":
				snack(parent,point(a+4,0.66*x,0.82))
				if r.randf()<h:
					gang.add(c,"Thug",false)
			if k == "Sleeper":
				for j in 3:
					var n := Node3D.new()
					parent.add_child(n)
					n.position = point(a+3.4+4.0*j,(1 if j%2 else -1)*1.47)
					Yard.thing(n,"passenger",{"good":true,"size":Vector3(0.65,1.6,0.65)})
					passengers.append(n)
				gang.add(c,"Thug",false)
			if k == "Mail":
				station(c,"Safe",m-2,1.21*x,"Inspect mail safe",0.06,1.85)
			if k == "Prison":
				gang.add(c,"Warden",false)
				station(c,"Seal",b-3,1.06*x,"Take seal in prison",0.10,1.8)
				station(cars[stations.Safe.car.i],"Key",-stations.Safe.node.position.z,stations.Safe.node.position.x,"Return to mail safe",0.14,1.85)
		"Points","Summit":
			var id := "West" if k=="Points" else "East"
			var st := station(c,id,m,1.26*x,"Throw "+id+" switch",0.09)
			switches.append({"at":st,"id":id,"s":m,"left":0.0,"age":0.0,"side":x})
			block(c,m-0.38,m+0.38,1.27*x,0.56,0.9,"switch",y)
			if k=="Points":
				snack(parent,point(b-4,-x*1.2,0.8))
		"Crane":
			station(c,"Pin",a+3,1.18*x,"Uncouple rear cars",0.09)
			block(c,a+2.6,a+3.4,x*1.25,0.55,0.8,"switch")
			block(c,m-2,m+2,-x*1.54,1.26,1.65,"crane")
			gang.add(c,"Roper",true)
			ladder = station(c,"Ladder",b+0.35,0,"Catch the ladder",0.07,1.58)
		"Bullion","Powder","Boxcar","Express":
			if k=="Bullion" or k=="Powder":
				gang.add(c,"Thug",false)
			for j in 2:
				var at := m-3+6*j
				block(c,at-1,at+1,1.5*x*(1 if j else -1),0.94,0.67,"vent",y)
		"Tender":
			for side in [-1,1]:
				block(c,a+2,b-1,side*2.04,0.4,1.1,"coal")
			gang.add(c,"Vale",false)
			jobs.append({"id":"Vale","text":"Defeat Cinder Vale","node":gang.boss.node,"gain":0.16,"done":false,"reach":1.5,"car":c})
		"Engine":
			door = StaticBody3D.new()
			add_child(door)
			door.position = point(a+0.35)
			solid(door,Vector3(0,1.4,0),Vector3(2.12,2.8,0.18))
			station(c,"Door",a,0,"Unlock the engine",0.05)
			station(c,"Plate",a+2.4,1.5*x,"Read brake plate",0.03,2.0)
			for j in 3:
				station(c,"Wheel"+str(j),a+5+j*1.65,(1.55 if j!=1 else -1.55)*x,"Turn wheel "+NUM[j],0.04,1.7)
			block(c,b-0.8,b,0,4.3,2.82,"boiler")
	spot(name_+"centre",point(m,0,y))
	spot(name_+"front",point(b-0.85,0,y))
	if k == "Express":
		Yard.spot("hatch down",hatches[0].pos)
		Yard.spot("hatch up",hatches[1].pos)
		Yard.spot("express hold",point(m))
		Yard.road(name_+"rear","hatch down","climb")
		Yard.road("hatch down","express hold")
		Yard.road("express hold","hatch up")
		Yard.road("hatch up",name_+"front","climb")
	if k == "Crane":
		spot("bottom rung",point(b+0.18))
	if k == "Tender":
		link = "door"

func snack(parent: Node3D, at: Vector3) -> void:
	var n := Node3D.new()
	parent.add_child(n)
	n.position = at
	food.append(n)
	Yard.thing(n,"lunch",{"good":true,"size":Vector3(0.45,0.45,0.45)})

func cargo(parent: Node3D, at: Vector3, keg: bool) -> void:
	var body := RigidBody3D.new()
	parent.add_child(body)
	body.position = at
	body.mass = 4.0 if keg else 2.5
	body.collision_layer = 8
	body.collision_mask = 9
	body.set_meta("keg",keg)
	solid(body,Vector3.ZERO,Vector3(0.57,0.59,0.57))
	boxes.append(body)
	Yard.thing(body,"barrel" if keg else "parcel",{"use":true,"size":Vector3.ONE*0.6})

func sound(id: String, db := -6.0, rate := 1.0) -> void:
	if mixer:
		mixer.sound(id,db,rate)

func say(message: String, t := 1.8) -> void:
	note = message
	note_t = t


func job_now() -> Dictionary:
	if active < jobs.size():
		return jobs[active]
	return stations["Wheel"+str(code[mini(valve,2)])]

func wants() -> Array:
	if Yard.ended or braking>0:
		return []
	var j := job_now()
	if bore>0 and bore-world_s < 7.6 and bore-world_s > -6.5 and hero.position.y>2.7:
		return [{"what":"lie flat","press":"zl","at":hero.position,"verb":"duck"}]
	if current.kind == "Express" and hero.position.y < 1.65:
		return [{"what":"up through hatch","at":hatches[1].node,"press":"x" if hero.position.distance_to(hatches[1].pos)<1.42 else ""}]
	if climb > 0.0:
		return [{"what":"climb ladder","at":point(stations.Ladder.car.b+2.0,0,HIGH)}]
	var f: Dictionary = gang.threat(j)
	if f:
		return [gang.want(f)]
	var at: Vector3 = j.node.global_position
	var d := hero.position.distance_to(at)
	var w := {"what":j.id,"at":j.node,"verb":"use","radius":j.reach-0.25}
	if d < j.reach and j.id != "Vale":
		w.press = "x"
	return [w]

func _physics_process(dt: float) -> void:
	if Yard.ended:
		return
	time += dt
	if braking>0:
		braking += dt
		if braking>0.22:
			final_view()
		if braking>1.94:
			Yard.over(true,end_text)
		if panel:
			panel.update()
		return
	clock -= dt
	red = maxf(red-dt,0)
	note_t -= dt
	shake = maxf(shake-dt,0.0)
	stun -= dt
	immune -= dt
	rope -= dt
	busy -= dt
	world_s = -hero.position.z
	while current.i < cars.size()-1 and world_s >= current.b+0.5:
		current = cars[current.i+1]
	while current.i > 0 and world_s < current.a-0.55:
		current = cars[current.i-1]
	var j := job_now()
	hud_goal = j.text
	if clock <= 0.0:
		final_view()
		lose("BRIDGE OUT")
		return
	events(dt)
	if Yard.ended:
		return
	gang.update(dt)
	if Yard.ended:
		return
	motion(dt)
	objects()
	if hero.position.y < -1.85:
		die("Fell from the train")
	camera(dt)
	if art:
		art.update(dt)
		panel.update()

func events(dt: float) -> void:
	ladder.position.x = sin(time*(1.55+h))*(0.92+h*0.67)
	if cut and drift < 91:
		drift += dt * minf(12,1.3+drift*0.95)
		rear.position.z = drift
		if drift >= 90:
			rear.visible = false
	for i in switches.size():
		var sw: Dictionary = switches[i]
		if sw.age == 0.0 and world_s >= sw.s-18.0 and job_now().id == sw.id:
			crossing = i
			sw.left = 28.0-h*10
			sound("whistle")
			say("ONCOMING TRAIN!",2.1)
		if crossing == i:
			sw.age += dt
			sw.left -= dt
			if not stations[sw.id].done and sw.left <= 0:
				lose("HEAD-ON COLLISION")
			if stations[sw.id].done and sw.left < -(finish-sw.s+143.0)/31.0:
				crossing = -1
	if climb > 0.0 or not stations.Ladder.done:
		return
	if next_bore == 0.0:
		next_bore = time+1.9
	if time > next_bore and bore == 0 and world_s < switches[1].s-26.0 and bores < 4:
		sound("warning")
		bores += 1
		bore = world_s+42
		hit_bore = false
	if bore > 0:
		bore -= 11.0*dt
		tunnel.position = point(bore,0,HIGH+0.86)
		var d := bore-world_s
		if d < 0.75 and d > -6.5 and hero.position.y>2.75 and not hit_bore:
			if crouch:
				if d < -5.7:
					Yard.did("sneak")
					hit_bore = true
			else:
				hit_bore = true
				hurt(0.44+h*0.23,"Tunnel beam",Vector3.BACK*4.0)
		if d < -18:
			bore = 0
			tunnel.position = point(finish+240,0,4.0)
			next_bore = time+5.8-h*2.3

func motion(dt: float) -> void:
	if on_steps>0:
		on_steps = maxf(0.0,on_steps-dt)
		var amount := smoothstep(0.0,1.1,on_steps)
		hero.position = hatch.pos+Vector3.UP*(0.045+HIGH*(amount if down else 1.0-amount))
		hero.velocity = Vector3.ZERO
		last_floor = hero.position.y
		hatch_time = time+0.5
		return
	if climb > 0:
		near_use = ""
		climb = maxf(0.0,climb-dt*0.65)
		var p := 1.0-climb
		hero.position = ladder.position + Vector3(-ladder.position.x*p, HIGH*minf(1,p*1.2)+0.12,0.24-1.8*smoothstep(0.76,1.0,p))
		hero.rotation.y = 0
		hero.velocity = Vector3.ZERO
		if climb == 0:
			complete(stations.Ladder)
			save(point(stations.Ladder.car.b+2,0,HIGH+0.04))
		return
	var stick := Input.get_vector("left","right","forward","back")
	var dir := Vector3(stick.x,0,stick.y).rotated(Vector3.UP,yaw)
	var grounded := hero.is_on_floor()
	var v := hero.velocity
	var speed := Vector2(v.x,v.z).length()
	if grounded:
		grace = 0.115
		if jumped and hero.position.distance_to(jump_at) > 2.4:
			Yard.did("long jump")
		jumped = false
		last_floor = hero.position.y
	else:
		grace -= dt
	if stun > 0.0:
		dir = Vector3.ZERO
	if Input.is_action_just_pressed("a"):
		buffered = 0.16
	buffered -= dt
	var was_low := crouch
	if Input.is_action_pressed("zl"):
		duck_until = time+0.51
	if Input.is_action_just_pressed("a"):
		duck_until = 0.0
	crouch = grounded and time<duck_until and stun <= 0.0
	if crouch and not was_low and speed > 3.0:
		push += v*0.62
		Yard.did("slide")
	if crouch != was_low:
		Yard.tall = 0.73 if crouch else 1.72
	if buffered > 0 and grace > 0.0 and stun <= 0.0 and not crouch and rope <= 0.0:
		grace = 0
		buffered = 0
		sound("jump")
		v.y = 7.35
		jump_at = hero.position
		jumped = true
		grounded = false
	if not grounded:
		v.y -= dt*19.5
	var goal := dir*SPEED
	if crouch or rope > 0:
		goal *= 0.5 if crouch else 0.24
	if held:
		goal *= 0.75
	if speed>2.9 and goal.dot(v)<-6:
		Yard.did("skid")
	var horiz := Vector3(v.x,0,v.z).move_toward(goal,(17.0 if grounded else 7.0)*dt)
	if dir.length_squared()>0.03 and busy<0.12 and stun<0.0:
		hero.rotation.y = lerp_angle(hero.rotation.y,atan2(-dir.x,-dir.z),minf(1.0,14*dt))
	hero.velocity = horiz+Vector3.UP*v.y+push
	hero.move_and_slide()
	hero.velocity -= push
	push = push.move_toward(Vector3.ZERO,dt*18)
	if current.kind!="Express" and last_floor>2.7 and hero.position.y < 1.45 and world_s < stations.East.car.b-0.1:
		die("Missed the roof")
		return
	if grounded and absf(hero.position.x)<1.0 and world_s>current.b and not current.jump and not current.get("crossed",false):
		current.crossed = true
		Yard.did("narrow way")
	var j := job_now()
	near_use = ""
	if j.id!="Vale" and hero.position.distance_to(j.node.global_position)<j.reach:
		near_use = j.text
	if active >= jobs.size():
		chosen = nearest_wheel()
		if chosen:
			near_use = stations[chosen].text
	if current.kind=="Express" and time>hatch_time:
		for h_ in hatches:
			if (hero.position-h_.pos).slide(Vector3.UP).length()<1.43:
				down = hero.position.y>2.55
				near_use = "Hatch  /  shelter" if down else "Climb to roof"
				if Input.is_action_just_pressed("x") and grounded and stun<=0:
					hatch = h_
					Yard.did("ladder")
					if down:
						Yard.did("choose the way")
					on_steps = 1.1
					push = Vector3.ZERO
				return
	if stun<=0:
		if not Input.is_action_pressed("x"):
			relock = false
		if Input.is_action_pressed("x") and busy<=0 and not relock and active>=jobs.size() and hero.position.distance_to(stations.Plate.node.position)<1.85:
			reading = time+4.0
			relock = true
			return
		if Input.is_action_pressed("x") and busy<=0 and near_use and not relock:
			if active >= jobs.size():
				turn_wheel(chosen)
				relock = true
			else:
				interact(j)
		elif busy <= 0 and not crouch:
			if Input.is_action_pressed("b"):
				if rope > 0:
					rope = 0.0
					Yard.did("shake off")
				combo = (combo+1)%3 if time-last_blow<0.85 else 0
				last_blow = time
				play(["punch","attack1","heavy"][combo],0.39+0.075*combo)
				strike = 0.12+0.03*combo
				gang.face_near()
			elif Input.is_action_just_pressed("y"):
				toss()
			elif Input.is_action_just_pressed("zr") and ammo>0 and not held:
				sound("gun",-3.0)
				ammo -= 1
				Yard.did("shoot")
				play("shoot",0.5)
				gang.shoot()
	if strike > 0:
		strike -= dt
		if strike <= 0.0 and stun<=0:
			gang.punch(combo)

func play(clip: String, t: float) -> void:
	busy = t
	action = clip

func objects() -> void:
	for body in boxes:
		if body == held:
			body.global_position = hero.position-hero.basis.z*0.68+Vector3.UP*1.0
			continue
		if not body.visible:
			continue
		var at: Vector3 = body.global_position
		if at.y < -2.6 or (cut and body.get_parent()==rear):
			body.freeze = true
			body.visible = false
			continue
		var d := at-hero.position
		if d.length_squared()<1.05 and d.y>0.05 and hero.velocity.dot(d)>0.15 and body.linear_velocity.length_squared()<7:
			body.apply_impulse((Vector3(d.x,0,d.z).normalized()+Vector3.UP*0.52)*body.mass*3.6,Vector3.UP*0.13)
			if not body.get_meta("pushed",false):
				body.set_meta("pushed",true)
				Yard.did("push")
		if body.get_meta("flying",false):
			if body.linear_velocity.length()<1 or gang.missile(at):
				body.set_meta("flying",false)
	for n in food:
		if n.visible and hero.position.distance_to(n.global_position)<1.47 and (Yard.health<0.94 or ammo<2):
			n.visible = false
			Yard.heal(0.32,"lunch")
			ammo += 1
			Yard.treat("lunch")
			Yard.did("take")
			sound("chime")
			say("LUNCH   +HP   +1 ROUND")
			Marks.burst(self,n.global_position,"stars")

func toss() -> void:
	if held:
		play("throw",0.62)
		held.freeze = false
		held.collision_layer = 8
		held.set_meta("flying",true)
		held.linear_velocity = -hero.basis.z*12+Vector3.UP*4.0
		held.angular_velocity = Vector3(5,2,0)
		held = null
		Yard.did("throw")
	elif gang.grab():
		play("throw",0.8)
	else:
		for b in boxes:
			if b.visible and hero.position.distance_to(b.global_position)<1.38:
				held = b
				b.freeze = true
				b.collision_layer = 0
				play("pick",0.4)
				Yard.did("carry")
				return

func interact(j: Dictionary) -> void:
	match j.id:
		"Safe":
			say("LOCKED   /   GET THE PRISON SEAL",2.5)
		"Seal":
			if gang.guarding():
				say("BEAT THE WARDEN")
				return
			reverse = true
			Yard.did("take")
			say("SEAL TAKEN   /   BACK TO MAIL")
		"Key":
			reverse = false
			Yard.did("come back with it")
			Yard.did("chest")
			Yard.did("unlock")
			key = true
			say("ENGINE KEY   /   HEAD FORWARD")
		"West","East":
			Yard.did("lever")
			Yard.did("timed switch")
			if crossing>=0:
				switches[crossing].left = minf(1.55,switches[crossing].left)
			say("TRACK DIVERTED")
		"Pin":
			cut = true
			joint.disabled = true
			Yard.did("lever")
			Yard.did("cut")
			say("REAR CARS RELEASED")
		"Ladder":
			if held:
				toss()
			climb = 0.999
			Yard.did("ladder")
			Yard.did("climb")
			return
		"Door":
			if not key:
				return
			door.collision_layer = 0
			Yard.did("unlock")
			Yard.did("open")
			say("CAB OPEN")
		"Plate":
			reading = time+3.4
			say("REMEMBER THE ORDER",1.4)
	play("interact",0.48)
	complete(j)

func complete(j: Dictionary) -> void:
	if j.done:
		return
	Yard.gain(j.gain,j.text)
	sound("switch" if j.id in ["Pin","West","East","Door"] else "chime")
	j.done = true
	if j.id in ["Safe","West","Seal","Key","Pin","East","Vale"]:
		var s: float = j.car.m
		if j.id=="Pin":
			s = j.car.a + 3
		if j.id=="Vale":
			s = j.car.b - 2
		save(point(s,0,j.car.y+0.04))
	while active < jobs.size() and jobs[active].done:
		active += 1
	Marks.burst(self,j.node.global_position+Vector3.UP,"stars")

func save(at: Vector3) -> void:
	checkpoint = at
	Yard.did("checkpoint")

func nearest_wheel() -> String:
	var best := 1.78
	var id := ""
	for i in 3:
		var q := "Wheel"+str(i)
		var dist := hero.position.distance_to(stations[q].node.position)
		if dist < best:
			id = q
			best = dist
	return id

func turn_wheel(id: String) -> void:
	if not id:
		return
	play("work",0.58)
	sound("wheel")
	Yard.did("turn knob")
	var j: Dictionary = stations[id]
	if j != job_now():
		valve = 0
		hurt(0.16,"Steam vent",Vector3.BACK*2)
		say("STEAM!   /   RESET")
		return
	valve += 1
	if valve>best_valve:
		Yard.gain(0.04,"Brake "+str(valve))
		best_valve = valve
	Marks.burst(self,j.node.position+Vector3.UP,"smoke")
	if valve==3:
		Yard.did("code")
		Yard.did("in time")
		end_text = "TRAIN STOPPED"
		sound("steam")
		sound("whistle",-8,1.25)
		braking = 0.001
		hero.velocity = Vector3.ZERO
	else:
		say("BRAKE  "+str(valve)+" / 3",0.5)

func hurt(share: float, why: String, force: Vector3) -> void:
	if immune>0 or climb>0 or on_steps>0 or Yard.ended:
		return
	sound("hit",-4,0.62)
	red = 0.47
	immune = 1.15
	stun = 0.32
	shake = 0.26
	strike = 0
	push = force
	Yard.hurt(share,why)
	if art:
		Marks.flash(art.model)
	if Yard.health<=0:
		die(why)

func die(why: String) -> void:
	if Yard.ended:
		return
	sound("fall")
	Yard.died(why)
	lives -= 1
	if lives<=0:
		lose(why.to_upper())
		return
	if held:
		toss()
	say("LIFE LOST   /   "+why.to_upper())
	last_floor = checkpoint.y
	hero.position = checkpoint
	hero.velocity = Vector3.ZERO
	push = Vector3.ZERO
	immune = 2.5
	stun = 0.3
	climb = 0
	rope = 0
	focus = checkpoint
	yaw = PI if reverse else 0.0

func final_view() -> void:
	cam.fov = 54
	cam.position = point(finish+14.0+minf(braking,2.0)*2.4,-15,5.2)
	cam.look_at(point(finish+5,0,1.8))

func lose(why: String) -> void:
	end_text = why
	Yard.over(false,why)
	if panel:
		panel.update()

func camera(dt: float) -> void:
	var look := Input.get_vector("look_left","look_right","look_up","look_down")
	if look.length()>0.08:
		look_idle = 0
	else:
		look_idle += dt
	yaw -= look.x*dt*2.9
	pitch = clampf(pitch+look.y*dt*1.35,-0.27,0.46)
	if look_idle>0.55 and hero.velocity.length()>1.0:
		pitch = move_toward(pitch,0,dt*0.6)
		yaw = lerp_angle(yaw,PI if reverse else 0.0,dt*2.2)
	focus += (hero.position-focus)*Vector3(0.28,0.16,0.28)
	var inside: bool = hero.position.y < 2.8 and (current.room or (current.i>0 and cars[current.i-1].room and world_s<current.a+4) or (current.i+1<cars.size() and cars[current.i+1].room and world_s>current.b-4))
	var length := 3.2 if inside else 4.65
	var tilt := clampf((0.19 if inside else 0.32)+pitch,0.06,0.78)
	var dir := Vector3(sin(yaw),0,cos(yaw))
	cam.position = focus+Vector3.UP*1.0+length*(dir*cos(tilt)+Vector3.UP*sin(tilt))
	if inside:
		cam.position.y = minf(cam.position.y,2.36)
		tilt = atan2(cam.position.y-focus.y-1.0,length*cos(tilt))
	if world_s>stations.East.car.b and world_s<stations.East.car.b+5.0 and dir.z>0.4:
		cam.position.y = maxf(cam.position.y,4.7)
		tilt = atan2(cam.position.y-focus.y-1.0,length*cos(tilt))
	if bore>0 and absf(bore-world_s+5.0)<9.0 and crouch:
		cam.position.y = HIGH+0.72
		tilt = 0.12
	if climb>0:
		cam.position.x += stations.Ladder.car.side*2.12*sin(climb*PI)
		cam.position.y += 0.42
		cam.look_at(focus+Vector3.UP*1.35)
		return
	if inside and absf(dir.x)>0.44:
		cam.position.y = lerpf(cam.position.y,2.36,smoothstep(0.44,0.86,absf(dir.x)))
		tilt = atan2(cam.position.y-focus.y-1.0,length*cos(tilt))
	if inside and absf(cam.position.x)>0.82:
		var pivot := focus+Vector3.UP*1.3
		var ray := PhysicsRayQueryParameters3D.create(pivot,cam.position,1)
		var hit := get_world_3d().direct_space_state.intersect_ray(ray)
		if hit:
			cam.position = pivot.lerp(cam.position,clampf((pivot.distance_to(hit.position)-0.22)/maxf(0.1,pivot.distance_to(cam.position)),0.45,1))
	if current.kind=="Express" and on_steps>0:
		cam.position.y = focus.y+1.55
	cam.rotation = Vector3(-tilt+0.095+shake*0.09*sin(time*65),yaw,0.009*sin(time*3.7))

