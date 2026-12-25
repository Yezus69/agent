extends "res://yard/game.gd"

const Ridge = preload("res://play/red_ridge/ridge.gd")
const Squad = preload("res://play/red_ridge/squad.gd")
const Visor = preload("res://play/red_ridge/visor.gd")
const Fx = preload("res://kit/marks.gd")
const GUNS = ["CARBINE", "PUMP", "LAUNCHER"]
const CLIPS = [24, 6, 2]
const LOAD = [1.5, 2.0, 2.3]
const RATE = [0.128, 0.74, 1.1]
const UP = Vector3.UP

var ridge
var squad
var visor
var hero := CharacterBody3D.new()
var cam := Camera3D.new()
var time := 0.0
var checkpoint: Vector3
var respawn := 0.0
var shielding := 0.0
var lives := 5
var pitch := 0.0
var look := Vector2.ZERO
var ads := 0.0
var moving := 0.0
var kick := 0.0
var weapon := 0
var owned := [true,false,false]
var mag := [24,0,0]
var ammo := [96,0,0]
var frags := 3
var cool := 0.0
var reload := 0.0
var burst := 0
var flash := 0.0
var marker := 0.0
var red := 0.0
var wound := Vector3.ZERO
var kills := 0
var hint := ""
var toast := ""
var saying := 0.0
var stock := []
var cans := []
var sites := []
var key := false
var online := 0
var code := ""
var digits := ""
var door := {}
var wreck := {}
var objective := {}
var near := {}
var focus
var clock := 0
var won := 0.0
var audio
var footfall := 0.0
var butt := 0.0

func sound(name_:String,db:=0.0):
	if audio: audio.play(name_,db)


func about() -> Dictionary:
	return {
		"title":"Red Ridge  /  Cold Start",
		"manual":"Take the service key at the hangar. Find three starter cases in the passes. X opens a case, takes the cell, fits it to the matching generator and winds the fuel valve. Hold to keep working. Each live relay saves your place. Both low passes are open. Follow the amber diamond, or pick your own route. Once all three are running, search the crashed convoy, return to the hangar with the code and bring down the walker. Move with the left stick, look with the right. Tap ZR for a burst or hold for continuous fire, ZL to sight, B to reload, Y to cycle, L to throw a grenade, R to sprint and A to jump. Walk over weapons, ammo or green kits. Duck behind cargo when a red light flares. Move out of blast rings. Use X behind a sentry to steal it. Watch your reserves. Death costs a reinforcement.",
		"buttons":{"zr":"fire", "x":"use / hold to work", "b":"reload", "zl":"aim down sights", "l":"throw grenade", "y":"next weapon", "a":"jump", "r":"sprint"},
		"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":9
	}

func build(r: RandomNumberGenerator) -> void:
	lives = 6 - roundi(3 * Yard.hard)
	digits = str(r.randi_range(1000,9999))
	hero.collision_layer = 2
	hero.collision_mask = 1 | 4 | 8
	hero.floor_snap_length = 0.42
	hero.floor_constant_speed = true
	add_child(hero)
	capsule(hero,1.78,0.37)
	Yard.me = hero
	Yard.tall = 1.78
	hero.add_child(cam)
	cam.position.y = 1.62
	cam.fov = 72
	cam.near = 0.035
	cam.far = 400
	cam.current = true
	squad = Squad.new()
	add_child(squad)
	squad.g = self
	ridge = Ridge.new()
	add_child(ridge)
	ridge.construct(self,r)
	checkpoint = hero.position
	objective = door
	if not Lib.dark:
		visor = Visor.new()
		add_child(visor)
		visor.start(self)
		audio = preload("res://play/red_ridge/sound.gd").new()
		add_child(audio)

func capsule(body,h:float,radius:float):
	var shape := CapsuleShape3D.new()
	shape.height = h
	shape.radius = radius
	var c := CollisionShape3D.new()
	c.shape = shape
	c.position.y = h*0.5
	body.add_child(c)
	return c

func trace(a:Vector3,b:Vector3,mask:=1) -> Dictionary:
	return get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(a,b,mask))

func point(p:Vector3,what:String,size:Vector3,good:=false):
	var root := Node3D.new()
	root.position = p
	add_child(root)
	Yard.thing(root,what,{"size":size,"use":not good,"good":good})
	return root

func supply(p:Vector3,kind:String):
	var n = point(p,kind,Vector3(0.85,0.55,0.85),true)
	stock.append({"node":n,"pos":p,"kind":kind})
	if not Lib.dark:
		ridge.loot(n,kind)

func say(msg:String):
	toast = msg
	saying = 2.1

func get_supply(s):
	match s.kind:
		"TRAUMA KIT":
			if Yard.health > 0.93: return
			Yard.heal(0.55 - 0.19*Yard.hard)
			if focus: Yard.did("heal in danger")
		"AMMO":
			if ammo[0] > 100 and frags >= 3: return
			ammo[0] += 48
			if owned[1]: ammo[1] += 9
			if owned[2]: ammo[2] += 3
			frags = mini(5,frags+1)
		_:
			var i := GUNS.find(s.kind)
			owned[i] = true
			mag[i] = CLIPS[i]
			ammo[i] += 18 if i == 1 else 6
			equip(i)
	sound("pickup")
	Yard.treat(s.kind)
	Yard.did("take")
	say("+  "+s.kind)
	Fx.burst(self,s.pos+UP*0.35,"stars",0.75)
	Yard.forget(s.node)
	s.node.queue_free()
	stock.erase(s)

func choose():
	if not key:
		objective = door
	elif online < 3:
		var pending := []
		for s in sites:
			if s.step < 4 and (not s.has("needs") or s.needs.step == 4):
				pending.append(s)
		pending.sort_custom(func(a,b):
			if a.step != b.step: return a.step > b.step
			return hero.position.distance_squared_to(a.pos)<hero.position.distance_squared_to(b.pos))
		objective = pending.front()
	elif code == "": objective = wreck
	elif not door.open: objective = door
	else: objective = {}

func interactable() -> Dictionary:
	if close(door.pos) and not door.open: return door
	if close(wreck.pos) and code == "": return wreck
	for s in sites:
		if s.step < 4 and close(s.pos):
			return s
	return {}

func close(p:Vector3) -> bool:
	return absf(p.y-hero.position.y)<1.6 and hero.position.distance_squared_to(p)<5.45

func prompt(o:Dictionary) -> String:
	if not o: return ""
	match o.kind:
		"hangar":
			if not key: return "TAKE SERVICE KEY"
			if code == "": return "LOCKED   /   NEED CODE"
			return "ENTER  "+code
		"convoy":
			if online < 3: return "NO POWER"
			return "RECOVER CODE"
	if not key: return "NEED SERVICE KEY"
	return ["OPEN CASE","TAKE STARTER","FIT STARTER","WIND VALVE","ONLINE"][o.step]

func save_at(p:Vector3):
	checkpoint = p+0.1*UP
	Yard.did("checkpoint")

func work(o:Dictionary,dt:float):
	match o.kind:
		"hangar":
			if not key:
				key = true
				if visor: door.keycard.hide()
				Yard.gain(0.06,"service key")
				Yard.did("take")
				save_at(door.pos+Vector3.BACK*3)
				say("KEY   /   PASSES OPEN")
			elif code != "":
				door.open = true
				ridge.release(door)
				Yard.gain(0.10,"hangar open")
				Yard.did("unlock")
				Yard.did("come back with it")
				save_at(door.pos+Vector3.BACK*3)
				say("HANGAR BREACHED")
			else: return
		"convoy":
			if online < 3: return
			code = digits
			Yard.did("code")
			Yard.gain(0.12,"convoy code "+code)
			save_at(wreck.spawn)
			say("CODE   /   "+code)
		_:
			if not key: return
			o.work += dt
			if o.step == 3 and not Lib.dark:
				o.wheel.rotate_y(dt*4.5)
			if o.work < duration(o): return
			o.work = 0.0
			o.step += 1
			match o.step:
				1:
					Yard.did("open")
					Yard.did("chest")
					if online==0: Yard.did("choose the way")
					Yard.gain(0.02,o.kind+" case")
					ridge.open_case(o)
				2:
					o.pos = o.gen
					Yard.did("take")
					Yard.did("carry")
					Yard.gain(0.03,o.kind+" starter")
					say(o.kind+"   /   CELL TAKEN")
					if not Lib.dark: o.cell.hide()
				3:
					Yard.did("put down")
					Yard.did("tool on obstacle")
					Yard.gain(0.03,o.kind+" fitted")
					ridge.eject(o)
				4:
					online += 1
					Yard.did("turn knob")
					Yard.gain(0.10,o.kind+" online")
					if o.has("gate"): ridge.release(o.gate)
					if online == 3: ridge.release(wreck.gate)
					ridge.light_up(o)
					save_at(o.spawn)
					say(o.kind+" ONLINE   /   SAVED")
	sound("online" if o.get("step",0)==4 else "click")
	Fx.burst(self,hero.position-hero.basis.z*1.25+UP,"sparks",0.65)
	choose()

func duration(o) -> float:
	return [0.65,0.48,1.1,3.0+Yard.hard][o.step]

func task() -> String:
	if not objective: return "DESTROY WALKER"
	if objective.kind == "hangar": return "OPEN HANGAR  "+code if key else "GET SERVICE KEY"
	if objective.kind == "convoy": return "SEARCH WRECK"
	return objective.kind+"  /  "+["CASE","STARTER","GENERATOR","VALVE"][objective.step]

func wants() -> Array:
	if respawn > 0.0 or won > 0.0: return []
	if focus and focus.hp > 0 and not focus.ally:
		var f = focus
		var aim:Vector3 = f.center()
		return [{"what":f.kind+str(f.num),"verb":"shoot","at":aim,"press":"zr",
			"far":func(): return maxf(0.0,hero.position.distance_to(aim)-9.0)+f.hp*0.29+1.8*(1.0+cam.global_basis.z.dot(cam.global_position.direction_to(aim)))}]
	if not objective:
		return [{"what":"walker","verb":"fight","at":squad.boss.center(),"radius":7.5}]
	var o = objective
	var w := {"what":task(),"verb":"use","at":o.pos+UP*1.05,"radius":1.55}
	if close(o.pos):
		w.press = "x"
	if o.has("work"):
		w.far = func(): return maxf(0.0,hero.position.distance_to(o.pos)-1.6)+maxf(0.0,duration(o)-o.work)*3.0
	return [w]

func _physics_process(dt):
	if Yard.ended: return
	time += dt
	clock += 1
	saying -= dt
	red = move_toward(red,0,dt*1.8)
	flash -= dt
	marker -= dt
	shielding -= dt
	if won > 0.0:
		if visor:
			squad.fade(dt)
			visor.update_view(dt)
		won -= dt
		if won <= 0.0: Yard.over(true,"ridge secured")
		return
	if respawn > 0:
		respawn -= dt
		if respawn <= 0:
			hero.position = checkpoint
			hero.velocity = Vector3.ZERO
			pitch = 0.0
			if objective: hero.rotation.y = atan2(hero.position.x-objective.pos.x,hero.position.z-objective.pos.z)
			else: hero.rotation.y = 0
			ammo[0] = maxi(72,ammo[0])
			mag[0] = 24
			shielding = 3.0
			equip(0)
			focus = null
	else:
		walk(dt)
		if hero.position.y < -12:
			hit(2.0,"fell off the ridge",hero.position)
			if visor: visor.update_view(dt)
			return
		if clock%3==1 or Input.is_action_just_pressed("x"):
			near = interactable()
			hint = prompt(near)
		if near and Input.is_action_pressed("x"):
			work(near,dt)
			near = interactable()
		if clock % 5 == 0:
			for i in range(stock.size()-1,-1,-1):
				var s = stock[i]
				if hero.position.distance_squared_to(s.pos)<2.9: get_supply(s)
		gun(dt)
	if clock%3==1:
		squad.step(dt*3)
		focus = squad.threat()
	if visor: visor.update_view(dt)

func walk(dt):
	var stick := Input.get_vector("look_left","look_right","look_up","look_down")
	look = look.move_toward(stick,dt*11)
	ads = move_toward(ads,float(Input.is_action_pressed("zl") and reload<=0),dt*6)
	var turn:float = dt*(3.45-1.56*ads)
	hero.rotation.y -= turn*look.x
	pitch = clampf(pitch-look.y*turn*0.77,-1.22,1.22)
	if absf(stick.y)<0.04 and ads<0.1:
		pitch = move_toward(pitch,-0.045,0.35*dt)
	kick = move_toward(kick,0,dt*0.43)
	cam.rotation.x = pitch+kick
	cam.fov = 72-25*ads
	var move := Input.get_vector("left","right","forward","back")
	var speed := 4.85+(2.0 if Input.is_action_pressed("r") else 0.0)-ads*1.55
	var want := hero.basis*Vector3(move.x,0,move.y)*speed
	var vel := hero.velocity
	var v := Vector3(vel.x,0,vel.z)
	if v.dot(want)<-9.0 and hero.is_on_floor(): Yard.did("skid")
	v = v.move_toward(want,dt*(24.5 if hero.is_on_floor() else 6.0))
	v.y = vel.y-24*dt
	if hero.is_on_floor() and Input.is_action_just_pressed("a"): v.y = 7.55
	hero.velocity = v
	hero.move_and_slide()
	moving = Vector2(v.x,v.z).length()
	if hero.is_on_floor():
		footfall += moving*dt
		if footfall>1.67:
			sound("step",-11)
			footfall = 0
	for i in hero.get_slide_collision_count():
		var c := hero.get_slide_collision(i)
		var body = c.get_collider()
		if body is RigidBody3D and moving>0.2:
			body.apply_impulse(-c.get_normal()*dt*moving*14.0,c.get_position()-body.position)
			Yard.did("push")

func equip(i:int):
	weapon = i
	cool = 0.32
	reload = 0
	burst = 0

func gun(dt):
	butt -= dt
	cool -= dt
	if Input.is_action_just_pressed("y"):
		for j in range(1,4):
			var i := (weapon+j)%3
			if i!=weapon and owned[i] and mag[i]+ammo[i]>0:
				equip(i)
				break
	if Input.is_action_just_pressed("l") and frags>0 and cool<0.18:
		frags -= 1
		cool = 0.48
		squad.lob(cam.global_position,-cam.global_basis.z*17.0+UP*6.3,true)
		Yard.did("throw")
		Yard.did("throw at")
	if reload>0:
		reload -= dt
		if reload<=0:
			var n := mini(CLIPS[weapon]-mag[weapon],ammo[weapon])
			mag[weapon] += n
			ammo[weapon] -= n
			Yard.did("reload")
		return
	if (mag[weapon]==0 or Input.is_action_just_pressed("b")) and mag[weapon]<CLIPS[weapon] and ammo[weapon]>0:
		sound("reload")
		reload = LOAD[weapon]
		burst = 0
		return
	if Input.is_action_just_pressed("zr"): burst = 3 if weapon==0 else 1
	if cool<=0 and (burst>0 or Input.is_action_pressed("zr")):
		if mag[weapon]==0:
			for i in 3:
				if owned[i] and mag[i]+ammo[i]>0:
					equip(i)
					return
			cool = 0.55
			butt = 0.48
			sound("click")
			squad.fire(-1)
			return
		burst = maxi(0,burst-1)
		mag[weapon] -= 1
		cool = RATE[weapon]
		squad.fire(weapon)
		sound(["rifle","pump","rocket"][weapon])
		Yard.did("shoot")
		flash = 0.07
		kick = minf(0.12,kick+(0.029+0.025*weapon)*(1-0.45*ads))

func hit(amount:float,why:String,from:Vector3):
	if (shielding>0 and amount<1) or respawn>0 or won>0 or Yard.ended: return
	sound("damage")
	Yard.hurt(amount,why)
	wound = from
	red = 0.66
	if Yard.health<=0:
		Yard.died(why)
		lives -= 1
		if lives<=0: Yard.over(false,"station lost")
		respawn = 1.8
		say("DOWN   /   "+why.to_upper())

