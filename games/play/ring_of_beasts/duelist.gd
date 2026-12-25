extends Node3D

var velocity:=Vector3.ZERO

const Book = preload("res://play/ring_of_beasts/book.gd")
var g
var arm:String
var stats:Array
var wind := 100.
var pause := 0.
var immune := 0.
var safe := 0.
var block := false
var parry := 0.
var lock = null
var action := ""
var timer := 0.
var elapsed := 0.
var duration := 1.
var impact := 0.
var spent := false
var air := false
var air_hit := false
var high := 0.
var fall := false
var face := Vector3.FORWARD
var roll := Vector3.ZERO
var shots := 3
var combo := 0
var chain := 0.
var queue := ""
var buffered := 0.
var lag := 0.
var last_hit := ""
var body

func _init(world,weapon):
	g=world
	arm=weapon
	stats=Book.ARMS[arm]

func is_on_floor() -> bool:
	return not air and not fall

func new_round(p:Vector3):
	position=p
	velocity=Vector3.ZERO
	face=Vector3.FORWARD
	rotation=Vector3.ZERO
	shots=3+g.perks[3]*3
	action=""
	lock=null
	block=false
	air=false
	fall=false
	high=0.
	chain=0.
	wind=100.
	immune=0.
	safe=0.
	pause=0.
	lag=0.
	buffered=0.
	queue=""

func spend(cost:float) -> bool:
	if wind<cost:
		if pause<=0 and action=="": g.notice("Catch your breath",.43)
		return false
	wind-=cost
	if wind<10.: Yard.did("stamina gone")
	pause=.39+cost*.004
	return true

func reach() -> float:
	return stats[0]

func start(act:String,secs:float,hit:=-1.):
	action=act
	timer=secs
	elapsed=0.
	duration=secs
	impact=hit
	spent=false
	block=false
	if g.showing: g.art.perform(self)

func closest(cone:=false):
	if lock and is_instance_valid(lock) and lock in g.foes: return lock
	var best=null
	var score=999.
	for e in g.foes:
		var v:Vector3=g.flooring.flat(e.position-position)
		var dot:=face.dot(v.normalized())
		var weight:float=v.length()-e.radius-dot*1.3
		if cone and dot<.02: continue
		if weight<score and e.mode!="under":
			score=weight
			best=e
	return best

func tick(dt:float):
	var f=g.flooring
	var stick:=Input.get_vector("left","right","forward","back")
	var dir:=Vector3(stick.x,0,stick.y).rotated(Vector3.UP,g.yaw)
	var combat:bool=g.state=="fight"
	immune-=dt
	safe-=dt
	timer-=dt
	elapsed+=dt
	pause-=dt
	lag-=dt
	parry-=dt
	chain-=dt
	buffered-=dt
	if lock and (not is_instance_valid(lock) or not lock in g.foes): lock=null
	if combat and Input.is_action_just_pressed("l"):
		lock=null if lock else closest()
		if lock: Yard.did("lock on")
	if action and not spent and impact>=0 and elapsed>=impact:
		spent=true
		strike()
	if timer<=0: action=""
	if pause<=0 and action!="roll":
		wind=minf(100.,wind+dt*(26.+g.perks[2]*10.)*(.4 if block else 1.))
	var target=closest()
	if Input.is_action_just_pressed("a") and not air and not action and not fall:
		air=true
		high=9.
		if g.showing: g.art.hop(self)
	for button in ["r","x","y","zr","b"]:
		if Input.is_action_just_pressed(button):
			queue=button
			buffered=.19
			break
	if combat and not action and not fall:
		if buffered<=0: queue=""
		if queue=="x" and g.bomb_near() and spend(9.):
			g.return_bomb()
			start("throw",.39)
		elif queue=="r" and not air and spend(23.):
			roll=dir.normalized() if stick.length()>.18 else -face
			safe=.29
			start("roll",.48)
			g.sound("roll")
			Yard.did("roll")
		elif queue=="y" and shots>0 and spend(13.):
			shots-=1
			air_hit=false
			start("knife",.48,.14)
		elif queue in ["b","zr"] or Input.is_action_pressed("b") or Input.is_action_pressed("zr"):
			var heavy:=queue=="zr" or Input.is_action_pressed("zr")
			var cost:float=stats[4]*(1.65 if heavy else 1.)
			if spend(cost):
				air_hit=air
				combo=(combo+1)%3 if chain>0 else 0
				var windup:float=stats[1]*(1.55 if heavy else 1.)
				if air_hit: windup=minf(.19,windup)
				start("heavy" if heavy else "cut",windup+stats[2]*(1.43 if heavy else 1.),windup)
				chain=duration+.46
		queue=""
		block=Input.is_action_pressed("zl") and not air and not action and wind>4.
		if block and Input.is_action_just_pressed("zl"): parry=.175
	else: block=false
	var turn:=dir
	if target and (lock or block or action in ["cut","heavy","knife"] and not spent):
		var to:Vector3=f.flat(target.position-position)
		if lock or block or to.normalized().dot(face)>-.34 or dir.dot(to)>0 or to.length()<2.3:
			turn=to
	if action=="roll": turn=roll
	if turn.length_squared()>.016 and action!="stagger" and not (spent and action in ["cut","heavy"]):
		face=face.rotated(Vector3.UP,clampf(face.signed_angle_to(turn.normalized(),Vector3.UP),-dt*14.,dt*14.)).normalized()
	rotation.y=atan2(-face.x,-face.z)
	var pace:=6.15
	if block: pace*=.46
	if f.water(position) and not air: pace*=.68
	if action in ["heavy","cut","knife","throw"]: pace*=.36 if air else .23
	if action=="stagger": pace=0.
	if fall: pace=0.
	if velocity.dot(dir)<-4.6 and not air and not action: Yard.did("skid")
	velocity=velocity.move_toward(dir*pace,dt*(12. if action=="stagger" or air else 34.))
	if action=="roll": velocity=roll*(9.5 if elapsed<.31 else 4.3)
	elif not air and f.slope: velocity.z-=dt*f.slope*28.
	position=f.bound(position+velocity*dt,.44)
	var ground:float=position.z*f.slope
	if air or fall:
		high-=dt*24.
		position.y+=high*dt
		if position.y<=ground and not fall:
			air=false
			high=0.
	if not air and not fall:
		if not combat and f.pit(position):
			position=f.on(f.bound(position,.44,true))
		elif f.pit(position):
			fall=true
			last_hit="Lost in the clouds"
		else: position.y=ground
	if position.y<ground-3.5 and Yard.health>0: Yard.hurt(Yard.health,last_hit)
	if f.span and absf(position.z)<2.5 and not air and not fall and lag<=0.:
		Yard.did("narrow way")
		lag=2.
	if combat and position.length()>f.heat and not air and not fall and immune<=0.:
		g.damage(null,position.normalized()*(f.heat+3.),.18,true,"lava")
		Yard.did("burn")

func strike():
	if air_hit and not air: air_hit=false
	g.sound("cut" if arm!="Bow" or air_hit else "bow",.77 if action=="heavy" else 1.1)
	if action=="knife" or arm=="Bow" and not air_hit:
		var e=closest(true)
		var ray:=face
		if e:
			var d:Vector3=g.flooring.flat(e.position-position)
			if d.normalized().dot(face)>.56: ray=d.normalized()
		g.shoot(ray,action=="knife",action=="heavy",attack_power())
		return
	var heavy:=action=="heavy"
	if g.showing: g.art.cut(self,heavy)
	g.melee=true
	for e in g.foes.duplicate():
		var v:Vector3=g.flooring.flat(e.position-position)
		var dist:=v.length()
		if dist>e.radius+(2.24 if arm=="Bow" else reach())+(.46 if heavy or air_hit else .0): continue
		if face.dot(v.normalized())<(-.53 if arm=="Chain" or air_hit else .61 if arm=="Pike" else .03): continue
		if not g.flooring.clear(position,e.position): continue
		if e.strike(attack_power(),position,heavy,air_hit):
			landed(heavy)
			if air_hit: Yard.did("stomp")
	g.melee=false

func attack_power() -> float:
	return roundf(stats[3]*(1.98 if action=="heavy" else 1.22 if combo==2 else 1.)*(1.+g.perks[0]*.25)*(1.34 if air_hit else 1.))

func landed(heavy:bool):
	Yard.did("hit")
	if heavy: Yard.did("heavy strike")
	elif combo>0: Yard.did("combo")
	if g.perks[5] and Yard.health<1.:
		Yard.heal(.023*g.perks[5],"Fang")
		Yard.did("heal in danger")
