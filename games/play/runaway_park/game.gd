extends "res://yard/game.gd"

const Land = preload("res://play/runaway_park/land.gd")
const Flock = preload("res://play/runaway_park/flock.gd")
const View = preload("res://play/runaway_park/view.gd")
const U = Vector3.UP
const KEEPER = "ultimate_animated_characters/cowboy_female"
const PLACES = ["Dash Downs", "Apple Rise", "Tumble Tor", "Lily Lake", "High Street", "Velvet Maze"]
const HOMES = ["Cherry", "Lagoon", "Honey", "Iris", "Fern", "Peach"]
const COLORS = ["e94157","219de0","f6b41f","a269e4","30b67b","ff7841"]

var land = Land.new()
var flock = Flock.new()
var view
var me := CharacterBody3D.new()
var cam := Camera3D.new()
var yaw := 0.0
var pitch := -0.235
var boom := 5.3
var t := 0.0
var frame := 0
var duration := 0.0
var wind: Vector3
var home := []
var wild := []
var pins := []
var base := Vector3.ZERO
var selected := 0
var safe := 0
var loadout := []
var latch := -1
var wait := 0.0
var fruit := false
var shut := false
var parts := []
var bits := 0
var trap := -1
var ride := -1
var carts := []
var car := Node3D.new()
var lift := []
var cable := -1.0
var stall: Node3D
var turnstile: Node3D
var swing := 0.0
var dash := 0.0
var kick := Vector3.ZERO
var daze := 0.0
var guard := 0.0
var sneak := false
var wet := false
var book := false
var page := 0
var run := 0.0
var speed := 0.0
var notice := ""
var expiry := 0.0
var recall := 0.0
var sim := 0

func about() -> Dictionary:
	return {"title":"Bellweather Park", "minutes":9, "steer":"camera", "skills":[1,2,3,4,5,6,7,8,9,10],
	"manual":"Twelve puffs on the loose! Bring them home before the supper bell. Follow prints and calls. Visitors have tips. Hold SELECT for your keeper’s book, left/right to choose a puff. Move with the left stick and turn with the right. B sweeps the net ahead. Try to get two together. A jumps and can catch from above. R dashes past a charge, ZL sneaks. X takes fruit or parts, sets a trap at a hole, lowers a barrier, unloads at the matching lodge and shuts the gate. Latch it before they bolt! Y drives or parks a cart and boards the lift. Bees and horns hurt. Lose all hearts and you lose your cargo and daylight. Saving a puff restores a heart.",
	"buttons":{"a":"jump and scoop from above","b":"sweep net","x":"use or latch","r":"dodge dash","zl":"creep","y":"ride or park","select":"hold field book","d_left":"previous puff","d_right":"next puff"}}

func pin(p:Vector3, label:String, hostile:=false, size:=Vector3.ONE) -> Node3D:
	var n := Node3D.new()
	add_child(n)
	n.position = p
	Yard.thing(n,label,{"good":not hostile,"use":true,"hurts":hostile,"size":size})
	return n

func build(r: RandomNumberGenerator) -> void:
	Lib.style = "toon"
	duration = lerpf(600,360,Yard.hard)
	wind = Vector3.RIGHT.rotated(U,r.randf_range(-PI,PI))
	land.build(self,r)
	flock.build(self,r)
	add_child(me)
	me.collision_layer = 2
	me.collision_mask = 1
	me.floor_snap_length = 0.48
	me.floor_max_angle = 1.0
	me.floor_constant_speed = true
	var body := CollisionShape3D.new()
	var capsule := CapsuleShape3D.new()
	capsule.height = 1.61
	capsule.radius = 0.38
	body.shape = capsule
	body.position.y = 0.81
	me.add_child(body)
	Yard.me = me
	Yard.tall = 1.73
	add_child(cam)
	cam.fov = 61
	cam.near = 0.09
	cam.far = 260
	cam.current = true
	base = land.ds[0].b.z * 2.0
	yaw = land.ds[0].b.get_euler().y
	me.rotation.y = yaw
	me.position = base + U*0.15
	_camera(0.0)
	if not Lib.dark:
		view = View.new()
		add_child(view)
		view.build(self,r)

func say(msg:String, secs:=2.1):
	notice = msg
	expiry = t + secs

func effect(kind:String, at:Vector3):
	if view:
		view.effect(kind,at)

func near(p:Vector3, dist:float) -> bool:
	return me.position.distance_squared_to(p) < dist*dist

func _physics_process(dt:float):
	if Yard.ended or wild.is_empty():
		return
	frame += 1
	var reading := Input.is_action_pressed("select") and latch<0 and cable<0
	var choose := int(Input.is_action_just_pressed("d_right")) - int(Input.is_action_just_pressed("d_left"))
	if reading and not book:
		page = selected
	if choose and reading:
		page = posmod(page+choose,12)
		if not wild[page].saved:
			selected = page
	book = reading
	if not book:
		sim += 1
		for piece in parts:
			if piece.freeze:
				piece.position = me.position+U if trap<0 and not wild[5].caught else pins[maxi(0,trap)].position
		t += dt
		if t >= duration:
			Yard.did("night falls")
			Yard.over(false,"Supper bell")
		if latch != -1:
			wait -= dt
			if wait <= 0.0:
				_escape(latch)
				latch = -1
		guard -= dt
		daze -= dt
		_move(dt)
		if sim % 3 == 0:
			flock.step(dt*3)
		if daze <= 0 and cable < 0:
			if Input.is_action_just_pressed("y"):
				_mount()
			if Input.is_action_just_pressed("x"):
				_use()
			if ride == -1:
				_sweep(dt)
		if ride>=0:
			var cart:Node3D = carts[ride]
			cart.position = me.position
			var normal := me.get_floor_normal() if me.is_on_floor() else U
			cart.basis = cart.basis.slerp(Basis.looking_at(-me.basis.z.slide(normal),normal),.31).orthonormalized()
		_camera(dt)
	if view and (Yard.ended or (Yard.tick==Yard.EVERY-1 if Yard.role=="stage" else frame%2==0)):
		view.show_play()

func _move(dt:float):
	if recall>0:
		recall = maxf(0,recall-dt*.23)
		car.position = car_at(recall)
	if cable >= 0:
		cable = minf(1.0,cable+dt/5.0)
		car.position = car_at(cable)
		me.position = car.position + U*0.15
		if cable >= 1:
			cable = -1
			recall = 1.0
			me.position = lift[1] - land.ds[4].b.z * 1.7
			Yard.did("short cut")
		return
	var step := Input.get_vector("left","right","forward","back")
	var dir := Vector3(step.x,0,step.y).rotated(U,yaw)
	if daze > 0:
		dir = Vector3.ZERO
	sneak = Input.is_action_pressed("zl") and ride == -1
	wet = land.in_lake(me.position)
	var v := me.velocity.slide(U)
	dash -= dt
	if Input.is_action_just_pressed("r") and dash <= -0.72 and ride < 0 and daze <= 0 and not sneak:
		dash = 0.27
		kick = (dir.normalized() if step.length()>0.2 else -me.basis.z) * 13.8
		effect("dash",me.position)
	var pace := 7.6 if not loadout else 6.3
	if ride != -1:
		pace = 15.0
	elif sneak:
		pace = 2.7
	if wet:
		pace *= 0.6
	var grip := 28.0 if me.is_on_floor() else 17.0
	if ride != -1:
		grip = 19.0
	var aim := dir*pace
	if dash > 0 or daze > 0:
		aim = kick
		grip = 100
	if v.dot(aim) < -25 and speed > 5.5 and me.is_on_floor():
		if run > 0.22:
			Yard.did("skid")
			effect("dust",me.position)
		run = 0
	v = v.move_toward(aim,dt*grip)
	speed = v.length()
	run = run+dt if speed > 5 else 0.0
	if speed > 0.5:
		me.rotation.y = lerp_angle(me.rotation.y,atan2(-v.x,-v.z),minf(dt*(8.0 if ride>=0 else 18.0),1.0))
	v.y = me.velocity.y - 24.0*dt
	if me.is_on_floor():
		if Input.is_action_just_pressed("a") and daze <= 0 and ride < 0:
			v.y = 9.55
			effect("dust",me.position)
		else:
			v.y = -0.3
	var falling := v.y < -1.0
	me.velocity = v
	me.move_and_slide()
	if me.position.y < -18:
		hurt(1.0,"Over the edge",Vector3.ZERO,true)
	if falling and ride < 0 and daze <= 0 and not loadout:
		for i in 12:
			var a = wild[i]
			var h:Vector3 = me.position-a.n.position
			if not a.saved and latch!=i and h.y < a.size and h.y > 0.06 and h.slide(U).length() < 1.17 and flock.can(i,true):
				_catch(i)
				Yard.did("stomp")
				me.velocity.y = 5.2
				break

func _camera(dt:float):
	var look := Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= look.x*dt*3.25
	pitch = clampf(pitch-look.y*dt*2.3,-0.87,-0.105)
	cam.rotation = Vector3(pitch,yaw,0)
	var focus := me.position + U*(1.22 if ride < 0 else 1.7)
	var ideal := 5.25 if ride < 0 else 6.9
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(focus,focus+cam.basis.z*ideal,1))
	var limit := ideal if not hit else maxf(0.65,focus.distance_to(hit.position)-0.3)
	boom = minf(limit,boom + dt*10)
	cam.position = focus + cam.basis.z * boom

func _sweep(dt:float):
	if swing <= 0.0:
		if Input.is_action_pressed("b") and not loadout:
			swing = 0.64
			effect("swing",me.position)
		return
	var was := swing
	swing -= dt
	if was > 0.34 and swing <= 0.51 and not loadout:
		var hits := []
		for i in 12:
			var a = wild[i]
			if a.saved or i == latch or not a.n.visible:
				continue
			var h:Vector3 = a.n.position-me.position
			var flat := h.slide(U)
			if flat.length() > 3.25-0.75*Yard.hard or absf(h.y)>1.66 or flat.dot(-me.basis.z) < 0.22*flat.length()-0.68:
				continue
			if get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(me.position+U,a.n.position+U*0.55,1)):
				continue
			if flock.can(i,false):
				hits.append(i)
			elif swing < 0.4:
				say(flock.tip(i),1.4)
		for i in hits.slice(0,2):
			_catch(i)
		if hits.size()>1:
			say("Twin scoop!  Two in the basket")
			Yard.did("outplay")

func _catch(i:int):
	var a = wild[i]
	effect("catch",a.n.position+U*0.6)
	if not a.caught:
		Yard.gain(0.42/12,"caught "+a.tag)
		a.caught = true
	if a.fast:
		Yard.did("moving target")
	Yard.did("carry")
	loadout.append(i)
	a.n.visible = false
	if i == 3:
		fruit = false
	if i == 5:
		a.held = false
	if sneak:
		Yard.did("sneak")
	if i==10:
		Yard.did("find hidden")
	say(a.tag+" in the basket!")

func _escape(i:int):
	var a = wild[i]
	a.n.visible = true
	a.n.position = a.start
	a.timer = 0.0
	selected = i
	say(a.tag+" got away!",2.8)
	effect("dust",me.position)

func _use():
	if latch >= 0:
		if near(home[wild[latch].home].position,3.0):
			var a = wild[latch]
			a.saved = true
			safe += 1
			Yard.did("in time")
			Yard.gain(0.35/12,"latched "+a.tag)
			Yard.heal(0.25,"safe return")
			say("%s is home!   %d / 12" % [a.tag,safe])
			effect("safe",a.n.position+U)
			latch = -1
			if wild[selected].saved:
				_next(1)
			if safe == 12:
				Yard.over(true,"All twelve ready for supper")
		return
	if loadout:
		for i in loadout:
			var a = wild[i]
			var gate:Node3D = home[a.home]
			if near(gate.position,2.6):
				a.n.position = gate.position + gate.basis*Vector3(-1.8 if i%2 else 1.8,0,-2.1)
				a.n.rotation.y = gate.rotation.y + PI
				a.n.visible = true
				loadout.erase(i)
				if not a.delivered:
					Yard.gain(0.23/12,"returned "+a.tag)
					a.delivered = true
				latch = i
				wait = lerpf(5.5,2.25,Yard.hard)
				say("X   Shut the gate!",1.0)
				Yard.did("open")
				Yard.did("sort")
				Yard.did("put down")
				Yard.did("come back with it")
				effect("unload",gate.position+U)
				return
		for gate in home:
			if near(gate.position,2.7):
				say("Wrong lodge!  Find "+HOMES[wild[loadout[0]].home])
		return
	if near(stall.position,2.85) and not fruit:
		fruit = true
		Yard.did("take")
		Yard.did("prepare")
		effect("pick",stall.position+U)
		say("Sweet apple!  Follow your nose")
	elif near(turnstile.position,2.55) and not shut:
		shut = true
		land.crossbar.disabled = false
		Yard.did("lever")
		say("Lane closed!  Cut off the runner")
		effect("pick",turnstile.position+U)
	elif bits == 3 and trap == -1 and not wild[5].saved:
		for k in 3:
			if near(pins[k].position,2.7):
				trap = k
				Yard.did("craft")
				Yard.did("tie")
				say("Snare set!  Watch the wicker")
				effect("pick",pins[k].position)
				return
	if bits < 3:
		for piece in parts:
			if not piece.freeze and near(piece.position,2.35):
				bits += 1
				piece.freeze = true
				piece.collision_layer = 0
				piece.visible = false
				effect("pick",piece.position)
				Yard.did("take")
				say("Snare parts   %d / 3" % bits)
				break

func _mount():
	if ride >= 0:
		var side := me.basis.x*1.51
		if me.test_move(me.transform,side):
			side = -side
		me.move_and_collide(side)
		ride = -1
		say("Cart parked")
	elif near(lift[0],2.8) and cable < 0 and recall<=0:
		cable = 0.0
		me.velocity = Vector3.ZERO
		Yard.did("lift")
		Yard.did("ride")
	else:
		for j in carts.size():
			if near(carts[j].position,2.4):
				me.move_and_collide(carts[j].position-me.position)
				ride = j
				Yard.did("ride")
				say("Cart   •   Y to park")
				return

func cable_weight(q:float) -> float:
	return minf(q/.375,(1-q)/.625)

func car_at(q:float) -> Vector3:
	var w := cable_weight(q)
	return lift[0].lerp(lift[1],q)+U*(0.66+w*land.cable_rise-.24*sin(PI*w))

func hurt(damage:float,why:String,away:Vector3,force:=false):
	if not force and (guard>0 or dash>0 or cable>=0):
		return
	Yard.hurt(damage,why)
	guard = 2.0
	daze = 0.3
	kick = away*9
	effect("hurt",me.position+U)
	Yard.did("knocked back")
	if Yard.health <= 0:
		Yard.died(why)
		for i in loadout:
			_escape(i)
		loadout.clear()
		t += 24
		ride = -1
		daze = 0
		me.velocity = Vector3.ZERO
		me.position = base+U*0.1
		say("First aid   •   24 seconds lost")

func _next(dir:int):
	for j in 12:
		selected = posmod(selected+dir,12)
		if not wild[selected].saved:
			break

func goal() -> Dictionary:
	if latch>=0:
		return task(home[wild[latch].home],"Shut gate","latch",2.85,"x")
	if loadout:
		var a = wild[loadout[0]]
		return task(home[a.home],HOMES[a.home]+" lodge","return",2.44,"x")
	var i := selected
	if i==1 and not shut:
		return task(turnstile,"Close race lane","lever",2.4,"x")
	if i==3 and not fruit:
		return task(stall,"Take sweet apple","take",2.6,"x")
	if i==5 and bits<3:
		var next
		for piece in parts:
			if not piece.freeze and (next==null or me.position.distance_to(next.position)>me.position.distance_to(piece.position)):
				next = piece
		return task(next,"Snare part "+str(bits+1),"take",2.15,"x")
	if i==5 and trap<0:
		return task(pins[0],"Build snare","craft",2.4,"x")
	if i==5 and not wild[i].held:
		return task(pins[trap],"Wait at snare","wait",1.2)
	if i==8 and ride<0 and cable<0 and recall<=0 and near(lift[0],2.6):
		return task(car,"Ride to High Street","ride",3.0,"y")
	var a = wild[i]
	return task(a.n,a.tag,"catch",0.48)

func task(target,what:String,verb:String,radius:float,key:="") -> Dictionary:
	var w := {"at":target,"what":what,"verb":verb,"radius":radius}
	if key and near(target.position,radius):
		w.press = key
	return w

func wants() -> Array:
	return [goal()] if not Yard.ended else []
