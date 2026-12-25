extends "res://yard/game.gd"

const Track := preload("res://play/glass_ball/track.gd")
const Ball := preload("res://play/glass_ball/ball.gd")
const Show := preload("res://play/glass_ball/show.gd")
const N := Track.N
const FLAT := Ball.FLAT
var player := Ball.new()
var cam := Camera3D.new()
var courses := []
var track
var level := 0
var yaw := 0.0
var pitch := 0.44
var clock := 0.0
var timer := 0.0
var time_left := 0.0
var show
var props := Node3D.new()
var lamps := []
var route := []
var goal: Dictionary
var have := 0
var need := 0
var plate: Node3D
var latched := false
var spun := false
var vane: Node3D
var arrival := 0.0
var clashes := 0
var armor := 1
var wave := -1.0
var source := Vector3.ZERO
var bounced := false
var power := 0.0
var gate: Node3D
var opened := false
var checkpoint := 0
var cut := false
var bar: Node3D
var pins := []
var feet := []
var round_no := 0
var foe: Node3D
var visitors
var foe_v := Vector3.ZERO
var action := "wait"
var mood := 0.0
var aim := Vector3.ZERO
var stunned := 0.0
var charged := false
var race := 0.0
var race_speed := 0.0
var stone_clear := true
var message := ""
var note_time := 0.0
var direction := 1
var flash := 0.0

func about() -> Dictionary:
	return {"title":"Kiteglass | The Dawn Circuit","minutes":6,"skills":[1,2,3,4,5,6,7,8,9,10],
	"steer":"camera","buttons":{"a":"hop","b":"hold to brake","x":"change weight from course 3"},
	"manual":"Wake five sky mills, then push the pearl off the Cloud Dial twice. Lean with the left stick to accelerate. Turn and tilt the view with the right stick. Coast for a run-up, hop red rails with A and hold B to stop before a bend. The green brake band refills when released. Roll into sun lights in either order and return to the starting arch. Narrow flutes cut corners. Watch for thieving birds and hopping prickles. Spare suns add four seconds. Beat Copper for fifteen extra seconds. Outrun the millstone on the last descent. Hard hits crack your shell. A fall costs time but you keep lights. From the third mill, X switches heavy and light. Coast light through the wind chime, and rest heavy on the anvil latch. Both release the arch. Heavy hits harder and sinks in water. Light catches wind. Ram the pearl to break its gold guards. Hop the shock rings or brake heavy. Dodge the red charge, then knock it out of the dial."}

func build(r: RandomNumberGenerator):
	Lib.style = "toon"
	for s in 6: courses.append(Track.new(s,r))
	time_left = 440 - Yard.hard*174
	Yard.me = player
	Yard.tall = 1.46
	add_child(player)
	add_child(cam)
	cam.fov = 63
	cam.near = 1.25
	cam.far = 260
	cam.current = true
	add_child(props)
	if not Lib.dark:
		show = Show.new()
		add_child(show)
		show.start(self)
	_pins()
	enter()

func _pins():
	var ground := StaticBody3D.new()
	add_child(ground)
	for course in courses.slice(0,5):
		var floor_shape := CollisionShape3D.new()
		floor_shape.shape = BoxShape3D.new()
		floor_shape.shape.size = Vector3(8,0.6,11)
		floor_shape.position = course.at(4)-Vector3.UP*0.3
		ground.add_child(floor_shape)
		for side in [-1,0,1]:
			var pin := RigidBody3D.new()
			var shape := CollisionShape3D.new()
			shape.shape = CylinderShape3D.new()
			shape.shape.radius = 0.36
			shape.shape.height = 1.1
			pin.add_child(shape)
			var underside := Node3D.new()
			underside.position = Vector3.DOWN*.55
			feet.append(underside)
			pin.add_child(underside)
			pin.mass = 0.6
			pin.position = course.at(4,side*1.12)+Vector3.UP*0.56+course.lines[4].f*(0.7-abs(side)*0.7)
			pin.visible = false
			pin.freeze = true
			pins.append(pin)
			add_child(pin)
			if show: show.pin(pin)

func enter():
	for n in props.get_children():
		Yard.forget(n)
		n.free()
	track = courses[level]
	track.roads()
	timer = 0
	pitch = 0.45
	checkpoint = 0
	foe = null
	message = ""
	note_time = 0
	lamps = []
	route = []
	goal = {}
	direction = 1
	power = 0
	cut = false
	spun = level < 2
	vane = null
	latched = level < 2
	opened = false
	arrival = 0
	have = 0
	plate = null
	bar = null
	race = 0
	action = "wait"
	mood = 0
	for j in pins.size():
		var active := j/3 == level
		var pin: RigidBody3D = pins[j]
		pin.visible = active
		pin.freeze = not active
		if active:
			Yard.thing(feet[j],"skittle",{"size":Vector3(.7,1.1,.7)})
		elif j/3==level-1:
			Yard.forget(feet[j])
	if level < 5:
		for i in range(6,12*N,N):
			var form: String = track.lines[i].type
			if form in ["tilt","wheel","magnet","drum","wind"] and i!=track.fan_i:
				var names := {"wheel":"turntable","tilt":"seesaw","magnet":"magnet","wind":"fan","drum":"spring drum"}
				var at: Vector3 = track.at(i)
				if form == "drum": at = track.at(i-2).lerp(track.at(i-1),.56)
				thing(names[form],at,form=="drum",form=="magnet",Vector3(4,.7,4))
		gate = thing("dawn arch",track.origin,true,false,Vector3(6,4.5,1))
		need = track.lamp_indices.size()-3+int(Yard.hard>0.42)+int(Yard.hard>0.87)
		for i in track.lamp_indices:
			var a := thing("sun light",track.at(i),true)
			var lamp := {"node":a,"i":i,"got":false,"kind":"sun"}
			lamps.append(lamp)
			if i < 12*N: route.append(lamp)
		if track.phase<2.65 and level in [1,3]:
			for j in route.size():
				if route[j].i==4*N: route[j]=lamps[-1]
		if not latched:
			vane = thing("wind chime",track.at(track.fan_i),true,false,Vector3(4,4,2))
			route.append({"node":vane,"i":track.fan_i,"got":false,"kind":"vane"})
			plate = thing("anvil latch",track.at(track.plate_i),true,false,Vector3(3,0.2,3))
			route.append({"node":plate,"i":track.plate_i,"got":false,"kind":"plate"})
			route.sort_custom(func(a,b):return (a.i if a.i<12*N else 4*N) < (b.i if b.i<12*N else 4*N))
		bar = thing("hurdle",track.at(1*N+6),false,true,Vector3(6,0.5,0.32))
		goal = route[0]
		if level == 3: foe = thing("copper racer",track.at(0,1.8),false,false,Vector3.ONE*1.5)
		if level == 4: foe = thing("millstone",track.at(6*N-6)+Vector3.UP*4.8,false,true,Vector3.ONE*4)
		visitors = preload("res://play/glass_ball/visitors.gd").new()
		visitors.start_at(self)
	else:
		foe = thing("black pearl",track.origin+Vector3.FORWARD*2.5,false,true,Vector3.ONE*2)
	reset_player()
	if show: show.course()

func thing(title: String, p: Vector3, good := false, danger := false, size := Vector3.ONE) -> Node3D:
	var a := Node3D.new()
	props.add_child(a)
	a.position = p
	Yard.thing(a,title,{"good":good,"hurts":danger,"size":size})
	return a

func reset_player():
	if level == 5:
		player.reset(track.origin+Vector3.BACK*4.4,Vector3.FORWARD)
		foe.position = track.origin+Vector3.FORWARD*2.5
		foe_v = Vector3.ZERO
		charged = false
		stunned = 0.0
		mood = 0.55
		clashes = 0
		wave = -1
		if round_no == 1:
			foe.position += Vector3.RIGHT*track.mirror*3.5
			foe_v = Vector3.LEFT*track.mirror*3.8
		action = "watch"
	else:
		player.reset(track.at(checkpoint),track.lines[checkpoint].f*direction)
	yaw = atan2(-player.dir.x,-player.dir.z)
	camera(0)

func wants() -> Array:
	if Yard.ended: return []
	if level == 5:
		return [{"at":foe,"what":"push pearl %d" % round_no,"verb":"push","far":duel_left}]
	if goal.is_empty(): return []
	var w := {"what":track.title+" "+str(goal.i)+" "+goal.kind,"at":goal.node,"radius":1.4,"verb":"take"}
	if goal.kind == "plate":
		w.verb = "press"
		if player.position.distance_to(plate.position) < 4 and player.weight != 1: w.press = "x"
		w.far = plate_left
	if goal.kind == "vane":
		w.verb = "glide"
		if player.position.distance_to(vane.position)<7 and player.weight != -1: w.press = "x"
		w.far = wind_left
	if goal.kind == "gate": w.verb = "go"
	return [w]

func wind_left() -> float:
	return maxf(0,((player.position-vane.position)*FLAT).length()-3) + (1.3 if player.weight != -1 else 0.0)

func plate_left() -> float:
	return maxf(0,player.position.distance_to(plate.position)-1.3) + (1.2 if player.weight != 1 else 0.0)+1.5*(1-power)

func duel_left() -> float:
	return 5.*armor + maxf(0,(player.position-foe.position).length()-1.7)+(0.45 if armor>0 else 1.65)*(track.arena_radius()-(foe.position-track.origin).length())

func camera(dt: float):
	var look := Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= look.x*dt*3.2
	pitch = clampf(pitch+look.y*dt*1.45,0.27,1.03)
	var back := Vector3(sin(yaw),0,cos(yaw))
	var d := 6.0 if level != 5 else 7.8
	var target := player.position + Vector3.UP*(0.88+player.dive*0.66)
	cam.position = target + d*(back*cos(pitch)+Vector3.UP*sin(pitch))
	cam.rotation = Vector3(-pitch+0.18,yaw,0)

func _physics_process(dt: float):
	if not track or Yard.ended: return
	clock += dt
	timer += dt
	time_left -= dt
	note_time -= dt
	flash = maxf(0,flash-dt)
	if time_left <= 0:
		Yard.over(false,"Dawn passed")
		return
	player.step(self,dt)
	if level < 5: circuit(dt)
	else: duel(dt)
	if Yard.health <= 0: die("glass shattered")
	camera(dt)
	if show: show.tick(dt)

func event(msg: String, kind: String, p: Vector3):
	message = msg
	note_time = 1.3
	if kind == "hurt": flash = 0.28
	fx(kind,p)

func fx(kind: String, p: Vector3):
	if show: show.burst(kind,p)

func die(why: String):
	Yard.died(why)
	time_left -= 9
	reset_player()
	event("RECAST   -9s","hurt",player.position)

func circuit(dt: float):
	var f := player.floor_info
	var p := player.position
	var moment := 0.0
	if f and f.type == "tilt" and player.contact:
		moment = clampf((0.5-f.u)*4,-1,1)*-player.mass
	track.tilt_v += (moment*11.0-track.tilt*16.0-track.tilt_v*5.6)*dt
	track.tilt = clampf(track.tilt+track.tilt_v*dt,-0.95,0.95)
	if f and f.type == "cut" and f.u > 0.35 and f.u < 0.65 and not cut:
		cut = true
		Yard.did("short cut")
		Yard.did("choose the way")
	if f and f.i >= N+5 and f.i <= N+7:
		var l: Dictionary = track.lines[N+6]
		var dist := (p-bar.position).dot(l.f)
		if absf(dist) < 0.61 and absf(f.x) < 3.2 and p.y-f.y < 0.43:
			var hit := player.velocity.dot(l.f)
			if hit*dist <= 0:
				player.position += l.f*(signf(dist)*0.63-dist)
				player.velocity -= l.f*hit*1.35
				if absf(hit)>5: player.crack(self,0.22,"struck the hurdle")
	for i in range(level*3,level*3+3):
		var pin: RigidBody3D = pins[i]
		if pin.freeze: continue
		if pin.position.y < track.origin.y-6:
			pin.freeze = true
			pin.hide()
		elif (p+Vector3.UP*0.68).distance_to(pin.position) < 1.15:
			var n := ((pin.position-p)*FLAT).normalized()
			var impulse := (player.velocity-pin.linear_velocity).dot(n)
			if impulse > 0.2:
				pin.apply_impulse((n+Vector3.UP*0.32)*impulse*0.7,Vector3.UP*0.36)
				player.velocity -= n*impulse*0.16/player.mass
				Yard.did("push")
				fx("pin",pin.position)
	visitors.tick(self,dt,f)
	if foe: run_foe(dt,f)
	var changed := false
	for l in lamps:
		if l.got: continue
		var v: Vector3 = p-l.node.position
		if (v*FLAT).length() < 1.76 and absf(v.y-0.4) < 1.85:
			l.got = true
			if l.i in [4*N,12*N+6]:
				for j in route.size():
					if route[j].i in [4*N,12*N+6]: route[j]=l
			l.node.hide()
			have += 1
			if have <= need:
				Yard.gain((0.12 if level < 2 else 0.07)/need,track.title+" sunlight")
			else:
				time_left += 4
				Yard.treat("spare light")
				message = "EXTRA SUN   +4s"
				note_time = 1.1
			Yard.did("take")
			fx("sun",l.node.position)
			if have == 1 and l.i >= 8*N and l.i < 12*N:
				direction = -1
				route.reverse()
				Yard.did("choose the way")
			if l.i < 12*N and l.i >= 2*N and have%3 == 0 and have<=need:
				checkpoint = l.i
				event("CHECKPOINT","save",p)
				Yard.did("checkpoint")
			changed = true
	if not spun and f and f.type=="wind" and f.u>.22 and f.u<.78 and player.weight==-1 and absf(f.i-track.fan_i)<5:
		spun = true
		Yard.gain(.02,"rang the chime")
		Yard.did("glide")
		event("CHIME RUNG","save",p)
		changed = true
	if not latched:
		if p.distance_to(plate.position) < 2.1 and player.contact and player.weight == 1:
			power = minf(1,power+dt/(.48+Yard.hard*.23))
		else: power = maxf(0,power-dt*1.8)
		if power >= 1:
			latched = true
			Yard.gain(0.03,"pressed the anvil latch")
			Yard.did("weigh down")
			event("LATCH SET","save",plate.position)
			changed = true
	if changed:
		if have >= need and latched and spun:
			if not opened:
				Yard.did("unlock")
				event("ARCH OPEN","save",p)
			opened = true
			goal = {"node":gate,"i":0,"kind":"gate"}
		else:
			for l in route:
				if l.kind == "plate" and not latched or l.kind == "vane" and not spun or l.kind == "sun" and not l.got and have < need:
					goal = l
					break
	if opened:
		arrival = minf(1.,arrival+dt)
	if opened and p.distance_to(gate.position) < 2.2:
		Yard.gain(0.05,"lit "+track.title)
		Yard.did("come back with it")
		Yard.did("portal")
		Yard.heal(0.38)
		if level == 4 and action == "chase" and stone_clear:
			Yard.did("shake off")
		if level == 3 and action != "done":
			Yard.did("outplay")
			Yard.treat("first at the arch")
			time_left += 15
		level += 1
		enter()
		event("NEW MILL" if level < 5 else "FINAL DUEL","save",player.position)

func run_foe(dt: float,f: Dictionary):
	if action == "done": return
	if action == "wait":
		if level == 3 and timer > 1.6:
			action = "race"
			Yard.did("race")
		if level == 4 and f and f.i in range(6*N,6*N+6):
			action = "fall"
			mood = 0
			race = track.lines[6*N-6].s
			Yard.did("chased")
	if action=="fall":
		mood+=dt
		foe.position = track.at(6*N-6)+Vector3.UP*maxf(0,4.8-11*mood*mood)
		if mood>.67:
			action="chase"
			race_speed=6.6
			fx("hit",foe.position)
	if action in ["race","chase"]:
		var lane: Dictionary = track.sample(race)
		var grade: float = track.lines[lane.i].slope
		var desired := 5.4+Yard.hard*2.6 if level == 3 else 8.1+Yard.hard*2.15
		race_speed = move_toward(race_speed,desired-clampf(grade*3.,-1.2,1.2),dt*6.)
		race += dt*race_speed
		var q: Dictionary = track.sample(race)
		foe.position = q.at+q.side*(1.2*sin(race*0.23) if level == 3 else 0.0)
		if race >= track.ends[N*12-1]-2:
			action = "done"
			foe.hide()
		var delta := (player.position-foe.position)*FLAT
		if level==4:
			if delta.length()>3.8: stone_clear=true
			if not stone_clear: return
		if delta.length() < (1.45 if level == 3 else 2.6) and absf(player.position.y-foe.position.y)<2.2 and player.hurt <= 0:
			if level == 4:
				player.crack(self,0.52,"the millstone")
				stone_clear=false
				player.velocity += q.f*2.5+q.side*signf(delta.dot(q.side))*2.
			else:
				player.velocity += delta.normalized()*3.0
				player.hurt = 0.5
				race -= 1.2
			Yard.did("knocked back")

func duel(dt: float):
	var p := player.position
	var center: Vector3 = track.origin
	var diff := (foe.position-p)*FLAT
	var n := diff.normalized() if not diff.is_zero_approx() else Vector3.FORWARD
	var radius: float = track.arena_radius()
	mood -= dt
	stunned -= dt
	if wave>=0:
		wave += dt*(6.5+2*Yard.hard)
		var gap := (p-source)*FLAT
		if not bounced and absf(gap.length()-wave)<.44:
			bounced = true
			if p.y-center.y > .44:
				Yard.did("dodge a strike")
			elif player.brake and player.weight==1:
				Yard.did("block")
			elif player.hurt<=0:
				player.velocity += gap.normalized()*4.7
				player.crack(self,.22,"ring shock")
				Yard.did("knocked back")
		if wave>12: wave=-1.
	match action:
		"watch":
			foe_v += ((center-foe.position)*0.7 - n*2.0)*dt
			if mood < 0:
				action = "warn"
				mood = 0.82-Yard.hard*0.28
				aim = -n
		"warn":
			if mood > 0.28: aim = -n
			if round_no>0 and clashes%2 == 0: foe_v += Vector3(-n.z,0,n.x)*dt*7.0*track.mirror
			if mood < 0:
				action = "rush"
				foe_v = aim*(8.9+Yard.hard*4.6+round_no*1.5)
				mood = 0.58
		"rush":
			if mood < 0 or (foe.position-center).length() > radius-1.4:
				if round_no > 0 and clashes%2==0:
					action = "warn"
					clashes += 1
					mood = .52
				else:
					action = "rest"
				foe_v *= 0.31
				if action=="rest": mood = 1.36-Yard.hard*0.48
		"rest":
			if mood < 0:
				action = "watch"
				mood = 0.72
	if action != "rush": foe_v *= 1-dt*(1.6 if stunned < 0 else 1.05)
	if action in ["watch","warn"] and (foe.position-center).length()>4:
		foe_v += (center-foe.position)*dt*1.55
	foe.position += foe_v*dt
	if diff.length() < 1.83 and p.y >= center.y-0.24:
		var impact := (player.velocity-foe_v).dot(n)
		var mass := 1.5+0.64*round_no+Yard.hard*0.45
		if action in ["warn","rush"]: mass *= 1.66
		var share := player.mass/(mass+player.mass)
		var depth := 1.83-diff.length()
		foe.position += n*depth*share
		player.position -= n*depth*(1-share)
		if impact > 0:
			foe_v += n*impact*share*1.58
			player.velocity -= n*impact*(1-share)*1.58
			if impact > 2.5 and stunned <= 0:
				Yard.did("hit")
				Yard.did("roll a ball")
				if player.weight == 1: Yard.did("heavy strike")
				if action == "rush":
					if player.weight != 1 or impact > 16.8: player.crack(self,0.36,"pearl charge")
					else: Yard.did("block")
				action = "rest"
				clashes += 1
				mood = 1.4-Yard.hard*.38
				stunned = 0.65
				if armor > 0:
					armor -= 1
					foe_v = foe_v*.23+(center-foe.position)*.76
					player.velocity = -n*(6.4 if player.weight==1 else 9.6)
					wave = 0.
					source = foe.position
					bounced = false
					event("GUARD BREAK","hit",foe.position)
					Yard.did("break")
					Yard.gain(.01,"broke a guard ring")
				else:
					charged = true
				fx("hit",foe.position)
	if (foe.position-center).length() >= radius:
		if armor > 0 or not charged:
			foe.position = center+(foe.position-center).limit_length(radius-0.1)
			foe_v *= -0.3
			return
		Yard.gain(0.065-0.01*round_no,"rang out the pearl")
		if round_no == 0:
			Yard.did("boss phase")
			round_no = 1
			armor = 2
			reset_player()
			event("FINAL ROUND","save",player.position)
		else:
			Yard.did("down a foe")
			Yard.did("in time")
			Yard.over(true,"the dawn bell rings")
