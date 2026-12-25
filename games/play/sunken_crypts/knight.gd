extends CharacterBody3D

const U=Vector3.UP
var game
var yaw:=0.0
var tilt:=-0.165
var wind:=1.0
var recover:=0.0
var slots:=3
var gulps:=3
var locked
var guarding:=false
var guard_age:=0.0
var iframe:=0.0
var stun:=0.0
var mode:=""
var duration:=0.0
var impact:=0.0
var hit:=false
var age:=0.0
var glaive:=false
var edge:=[65,52]
var blessed:=false
var push:=Vector3.ZERO
var roll_dir:=Vector3.ZERO
var flash:=0.0
var combo:=0
var chain:=0.0
var spell:=0.0
var fast:=false
var camera_d:=4.6
var free_look:=0.0
var buffered:=""
var buffer_time:=0.0
var strained:=false
var last_kick:=0.0
var last_step:=0.0

func refill():
	wind=1
	gulps=slots
	mode=""
	push=Vector3.ZERO
	stun=0
	iframe=1.2
	buffered=""
	guarding=false
	spell=0

func target(limit:float):
	if locked and locked.position.distance_to(position)<limit and not locked.dead():return locked
	var closest=null
	var score=limit+1.0
	for e in game.enemies:
		if e.dead() or e.mode=="hang":continue
		var dif:Vector3=e.position-position
		var d=dif.length()
		var rank=d+0.55*(1.0+game.cam.basis.z.dot(dif.normalized()))
		if d<limit and rank<score and game.clear_line(position,e.position):
			closest=e
			score=rank
	return closest

func cost(amount):
	if wind+0.001<amount:
		if not strained:
			Yard.did("stamina gone")
			strained=true
		return false
	recover=0.52
	wind=maxf(0.0,wind-amount)
	return true

func start(act,seconds,when:=0.0):
	mode=act
	age=0
	duration=seconds
	impact=when
	hit=false
	guarding=false
	guard_age=0

func strike_target():
	var heavy=mode=="heavy"
	var reach=(3.1 if glaive else 2.24)+(0.36 if heavy else 0.0)
	var power=(2.8 if heavy else 1.3)*(1.23 if glaive else 1.0)*(1.3 if blessed else 1.0)
	if edge[int(glaive)]<=0:power*=0.59
	if combo==3 and not heavy:power*=1.38
	var landed=false
	for e in game.enemies:
		if e.dead() or e.mode=="hang" or e.mode=="second": continue
		var vec:Vector3=e.position-position
		if vec.length()>reach+e.radius-0.4 or absf(vec.y)>1.75: continue
		var dir=vec.slide(U).normalized()
		if -basis.z.dot(dir)<(-0.13 if heavy else 0.19) or not game.clear_line(position,e.position):continue
		e.suffer(power,dir,heavy,false)
		landed=true
		Yard.did("hit")
		if combo>1 and not heavy:Yard.did("combo")
		if heavy:Yard.did("heavy strike")
	if landed:
		game.cue("iron",0.78 if heavy else 1.0)
		game.camera_hit=0.075 if heavy else 0.035
		edge[int(glaive)]=maxi(0,edge[int(glaive)]-1)
		if not edge[int(glaive)] and game.timer<=0:game.say("Dull edge  /  Hone at a vigil")
	kick(reach,6 if heavy else 4)
	if game.scene: game.scene.slash(heavy,reach)

func kick(reach,force):
	for skull in game.loose:
		var vec:Vector3=skull.position-position
		if vec.length()<reach and vec.length()>0.02:
			skull.apply_central_impulse((vec.normalized()+U*0.37)*force)
			Yard.did("push")

func wound(e,damage,move):
	if iframe>0:return
	if mode=="roll" and age>=0.04 and age<=0.39:
		Yard.did("dodge a strike")
		return
	var dir=(e.position-position).slide(U).normalized()
	if guarding and -basis.z.dot(dir)>-0.08 and move not in ["grasp","toll","sweep"]:
		if guard_age<0.235 and move!="bolt":
			Yard.did("parry")
			game.cue("shield")
			Yard.did("stun")
			e.change("stun",1.55)
			game.say("Parry",0.74)
			game.spark(position+U,"stars")
			wind=minf(1,wind+0.25)
			return
		if cost(damage*1.34):
			Yard.did("block")
			game.cue("iron",0.81)
			game.spark(position+U,"sparks")
			push=-dir*2.4
			return
		wind=0
		game.say("Guard broken",0.8)
	game.cue("hurt")
	Yard.hurt(damage,e.title+" / "+move)
	iframe=0.62
	flash=0.34
	stun=0.7 if move=="grasp" else 0.29
	if move=="grasp": game.say("Caught",0.63)
	mode=""
	guarding=false
	push=-dir*(7 if move=="toll" else 4.7)
	game.camera_hit=0.29
	game.spark(position+U,"blood")
	Yard.did("knocked back")

func try_act(key,move):
	if key=="x" and game.nearby:
		game.action(game.nearby)
	elif key=="d_right":
		glaive=not glaive
		start("draw",0.33)
		game.say("Glaive" if glaive else "Estuary sword",0.8)
	elif key=="d_up" and game.nearby.ends_with("fire"):
		if game.souls>0 and (edge[0]<65 or edge[1]<52):
			game.souls-=1
			edge=[65,52]
			Yard.did("prepare")
			game.say("Both edges restored")
		elif edge[0]<26 or edge[1]<26:
			edge=[maxi(26,edge[0]),maxi(26,edge[1])]
			Yard.did("prepare")
			game.say("Rough grind  /  Spend a soul for a full edge")
		else:game.say("Need a soul and a worn edge")
	elif key=="d_down" and gulps>0 and Yard.health<0.98:
		start("drink",0.85,0.56)
		game.cue("flask")
	elif key=="a" and is_on_floor() and cost(0.13):
		velocity.y=6.8
		start("jump",0.45)
	elif key=="r" and is_on_floor() and cost(0.225):
		roll_dir=move.normalized() if move.length()>0.01 else basis.z
		start("roll",0.56)
		Yard.did("roll")
		game.cue("breath")
	elif key=="y" and spell<=0 and cost(0.26):
		start("cast",0.69,0.33)
		spell=1.6
	elif key in ["b","zr"]:
		var heavy=key=="zr"
		if cost((0.315 if heavy else 0.17)+(0.038 if glaive else 0.0)):
			var speed=1.26 if glaive else 1.0
			combo=1 if heavy or chain<=0 else combo%3+1
			chain=0.98*speed
			game.cue("swing",0.64 if heavy else 1.05)
			start("heavy" if heavy else "cut",(0.91 if heavy else 0.47)*speed,(0.53 if heavy else 0.19)*speed)

func tick(dt):
	recover-=dt
	stun-=dt
	iframe-=dt
	flash-=dt
	chain-=dt
	spell-=dt
	buffer_time-=dt
	if recover<=0 and mode!="roll":
		wind=minf(1.0,wind+dt*(0.16 if guarding else 0.395))
		if wind>0.34:strained=false
	if locked and (locked.dead() or position.distance_to(locked.position)>15 or not game.clear_line(position,locked.position)):locked=null
	if Input.is_action_just_pressed("l"):
		locked=null if locked else target(13.0)
		if locked:Yard.did("lock on")
	var stick=Input.get_vector("left","right","forward","back")
	var move=Vector3(stick.x,0,stick.y).rotated(U,yaw)
	age+=dt
	if mode and not hit and age>=impact:
		hit=true
		match mode:
			"cut","heavy": strike_target()
			"cast":
				game.fire(self,1.4)
				Yard.did("shoot")
			"drink":
				gulps-=1
				Yard.heal(0.52,"salt flask")
				if game.foe: Yard.did("heal in danger")
				Yard.did("ration")
				game.spark(position+U,"magic")
	if age>=duration:mode=""
	for k in ["x","d_down","d_up","r","a","zr","b","y","d_right"]:
		if Input.is_action_just_pressed(k):
			buffered=k
			buffer_time=0.17
			break
	if stun<=0 and mode=="" and game.ride<=0 and game.flame_wait<=0:
		if buffer_time>0:try_act(buffered,move)
		elif Input.is_action_pressed("b"):try_act("b",move)
		elif Input.is_action_pressed("zr"):try_act("zr",move)
		buffer_time=0
	guarding=Input.is_action_pressed("zl") and not mode and stun<=0
	guard_age=guard_age+dt if guarding else 0.0
	fast=not mode and not guarding and Input.is_action_pressed("r") and stick.length()>0.1 and wind>0.04
	if fast:cost(0.145*dt)
	var aim=locked
	if guarding or mode in ["cut","heavy","cast"]: aim=target(13.0 if mode=="cast" else 4.2)
	var dir=move
	if aim:dir=aim.position-position
	if mode=="roll": dir=roll_dir
	if dir.slide(U).length()>0.03 and stun<=0 and (mode not in ["cut","heavy"] or not hit):
		rotation.y=rotate_toward(rotation.y,atan2(-dir.x,-dir.z),dt*(17 if aim else 12))
	var speed=5.65 if fast else 3.68
	if mode in ["heavy","cut","drink","cast"]:speed=1.12 if hit else 1.48
	if guarding: speed=1.97
	var to=move*speed
	if game.flame_wait>0 or stun>0:to=Vector3.ZERO
	if mode=="roll":to=roll_dir*(7.6 if age<0.36 else 2.35)
	var flat=velocity.slide(U)
	if flat.dot(to)<-9:Yard.did("skid")
	flat=flat.move_toward(to,dt*(36.0 if is_on_floor() else 12.0))
	if game.ride>0:
		flat=(game.lift_low-position).slide(U)*3.0
		position.y=game.hoist.position.y+0.03
	velocity=flat+push+U*maxf(-20,velocity.y-22*dt)
	push=push.move_toward(Vector3.ZERO,dt*19)
	move_and_slide()
	if is_on_floor() and flat.length()>1.1 and mode!="roll" and game.time-last_step>0.32:
		last_step=game.time
		game.cue("step",1.02+0.1*sin(game.time*8.5))
	if game.time>0.5 and game.time - last_kick>0.08:
		last_kick=game.time
		kick(0.71,1.25)

func view(dt,snap=false):
	var stick=Input.get_vector("look_left","look_right","look_up","look_down")
	if locked:
		var dir=locked.position-position
		yaw=rotate_toward(yaw,atan2(-dir.x,-dir.z),dt*4.9)
		tilt=move_toward(tilt,-0.23,dt)
	else:
		free_look-=dt
		if stick.length()>0.01:free_look=1.25
		elif free_look<=0 and velocity.slide(U).length()>2.6 and not mode and not guarding:
			yaw=rotate_toward(yaw,rotation.y,dt*1.1)
			tilt=move_toward(tilt,-0.19,dt*0.35)
		yaw=wrapf(yaw-stick.x*dt*3.3,-PI,PI)
		tilt=clampf(tilt-stick.y*dt*1.8,-0.53,0.21)
	var camera=game.cam
	var pivot=position+U*1.32
	camera.rotation=Vector3(tilt,yaw,0)
	var rod=camera.basis.z
	var dist=4.65 if not locked else 5.05
	var space=get_world_3d().direct_space_state
	for side in [0.0,0.28,-0.28]:
		var off=camera.basis.x*side
		var ray=PhysicsRayQueryParameters3D.create(pivot+off,pivot+off+rod*(dist+0.4),1)
		var wall=space.intersect_ray(ray)
		if wall:dist=minf(dist,maxf(0.28,(pivot+off).distance_to(wall.position)-0.44))
	camera_d=dist if snap or dist<camera_d else move_toward(camera_d,dist,dt*8.0)
	camera.position=pivot+rod*camera_d
	if game.camera_hit>0:
		camera.position+=U*game.camera_hit*0.14*sin(game.time*78)
