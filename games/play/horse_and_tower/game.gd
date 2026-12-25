extends "res://yard/game.gd"

class Body extends Node3D:
	var velocity := Vector3.ZERO
	var grounded = true
	func is_on_floor():
		return grounded

var land = preload("res://play/horse_and_tower/country.gd").new()
var body = Body.new()
var mare = Body.new()
var cam := Camera3D.new()
var art
var hud
var sound
var route := []
var current = 0
var t: Dictionary
var captain
var step_name = "road"
var ride = true
var breath = 1.0
var fear = 0.0
var call = false
var drink = false
var crouch = false
var winded = false
var guest = false
var rescued = false
var silver = 1
var map = false
var time = 0.0
var limit: float
var storm = 0.0
var dusk = 0.0
var saved: Vector3
var yaw = 0.0
var pitch = -0.21
var shake = 0.0
var zone = ""
var flash = 0.0
var safe = 0.0
var swing = 0.0
var shoot = 0.0
var last_note = ""
var note_time = 0.0
var climb := {}
var sneaked = false
var unlatched = false
var delay = 0.0
var dead = 0.0
var player_goal = ""
var hint = ""
var foes = []
var fights
var hand = 0.0
var hitch_at: Vector3
var wick = false
var jump_guard = false
var damage_from = ""
var gap = false
var leaping = false
var nest_time=0.
var ringing=0.0
var marked = -1
var survey=0.
var shy=0.
var wind_tip=0.
var trail=[]
var scout

func about() -> Dictionary:
	return {
	"title":"The Last Sun of Aer",
	"manual":"The sun posts of Aer must burn before the drums reach the city bridge. Keep every hill fire lit. Steer with the left stick and turn the view with the right. White mare Linn leaps low rails and brooks on a straight gallop. Stop in the ford to drink. Y gets on or off, or whistles if she is far. At a gold ladder X hitches her and starts climbing. A jumps, including the break in a stair. X turns a winch or moves a nest to its perch. Creep to silence a bell. On the roof take a jar with X, pour with X by the coals and strike with B. X at a lit fire marks the next watch and takes the rope down. When there are two routes, Y marks the other. A squall may leave a tower dark. Bring back a storm wick. Select unfolds your chart. Ride past raiders or shoot while moving. B cuts close, ZR shoots, ZL steadies aim or sneaks on foot. Turn to shoot behind. Refill after every five arrows. Orra guards while preparing a charge or volley. Watch for the red flash before an attack. Fire, deep water, falls and blades kill. Death costs time. A courier needs a lift. A toll can be paid with X, bluffed with ZL or fought with B. Defeat the captain at the last keep.",
	"buttons":{"x":"use / climb / pour / survey","y":"whistle / saddle / second route","b":"sword / spark","zr":"loose arrow","a":"jump","r":"gallop","zl":"creep / aim / bluff","select":"unfold chart"},
	"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":6}

func build(r: RandomNumberGenerator):
	Lib.style = "painted"
	land.layout(r)
	route = [0,1,0]
	for i in range(2,land.towers.size()): route.append(i)
	t = land.towers[0]
	limit = 435.0 - Yard.hard*120 + (route.size()-4)*28
	add_child(body)
	add_child(mare)
	body.position = land.farm
	mare.position = body.position
	Yard.me = body
	Yard.tall = 2.55
	saved = land.farm
	thing(mare,"Linn",Vector3(0.8,1.95,2.5),true)
	for tw in land.towers:
		counterweight(tw)
		tw.fire = marker(tw.bowl,tw.title+" beacon",Vector3(1.8,2,1.8))
		tw.entry = marker(tw.low,["ivy","broken stairs","crane"][tw.kind],Vector3(1.8,5,1))
		tw.tool = marker(tw.gear,["windlass","falcon nest","alarm bell"][tw.kind])
		tw.pitch = marker(tw.pitchpot,"pitch jar")
		if tw.kind==1: marker(tw.roost,"empty roost")
		tw.ladder = marker(tw.high,"roof ladder",Vector3(1.4,6,0.6))
	keeper = marker(land.toll+Vector3(0,0,1.65),"toll guard",Vector3(0.9,1.8,0.9))
	stranger = marker(land.passenger,"wounded rider",Vector3(0.8,1.25,0.8))
	scout=marker(land.pt(land.towers[0],2,0,6),"post archer",Vector3(.8,1.7,.8))
	scout.visible=false
	fights=preload("res://play/horse_and_tower/battle.gd").new()
	fights.muster(self,r)
	add_child(cam)
	cam.fov = 61
	cam.near = 0.08
	cam.far = 670
	cam.current = true
	camera(0.01)
	if not Lib.dark:
		art = preload("res://play/horse_and_tower/art.gd").new()
		add_child(art)
		art.paint(self)
		hud = preload("res://play/horse_and_tower/hud.gd").new()
		add_child(hud)
		hud.g = self
		sound=preload("res://play/horse_and_tower/sound.gd").new()
		add_child(sound)
		sound.create()
	prompts()

var keeper
var stranger
func thing(n,what,size,good=false):
	Yard.thing(n,what,{"size":size,"good":good,"use":true})
func marker(p,what,size=Vector3.ONE):
	var n = Node3D.new()
	add_child(n)
	n.position = p
	thing(n,what,size)
	return n

func _physics_process(dt):
	if Yard.ended: return
	time += dt
	storm = maxf(0,storm-dt)
	dusk = maxf(dusk,smoothstep(limit*0.44,limit*0.72,time))
	note_time -= dt
	safe -= dt
	shake = maxf(0,shake-dt)
	flash = maxf(0,flash-dt)
	swing -= dt
	shoot -= dt
	hand -= dt
	ringing -= dt
	shy -= dt
	wind_tip-=dt
	delay -= dt
	if time>=limit:
		Yard.over(false,"The drums reached the bridge")
		if hud: hud.queue_redraw()
		return
	if dead>0:
		dead-=dt
		if dead<=0: revive()
	else:
		controls(dt)
		if fights: fights.update(dt)
		if body.position.y< -14 or Yard.health<=0: fall()
	camera(dt)
	if art:
		prompts()
		art.update(dt)
		sound.update(self,dt)
		hud.queue_redraw()

func controls(dt):
	map = Input.is_action_pressed("select") and not Yard.feel.get("bare",false)
	if map and Input.is_action_just_pressed("select"): Yard.did("map")
	if survey>0:
		survey-=dt
		if survey<=0:
			start_move(t.foot,3.25,"road","rope")
		return
	if climb:
		advance(dt)
		return
	var stick = Input.get_vector("left","right","forward","back")
	var d = Vector3(stick.x,0,stick.y).rotated(Vector3.UP,yaw)
	crouch = Input.is_action_pressed("zl") and not ride
	if crouch and not sneaked and stick.length()>0.1:
		Yard.did("sneak")
		sneaked = true
	if not crouch: sneaked = false
	if step_name in ["road","duel"] and Input.is_action_just_pressed("y"):
		mount()
	if alternate() and Input.is_action_just_pressed("y") and delay<=0:
		route[3]=3
		route[4]=2
		Yard.did("choose the way")
		use()
	elif Input.is_action_just_pressed("x") and delay<=0:
		use()
	if climb or survey>0: return
	if step_name=="nest" and time-nest_time>4.5:
		nest_time=time
		harm(.14,"falcon")
		say("The falcon dives!")
	if step_name=="spark" and close(t.bowl,2.3) and hand<=.1 and Input.is_action_just_pressed("b"):
		ignite()
	elif Input.is_action_just_pressed("b") and near_toll() and not fights.awake:
		duel_toll()
	elif fights: fights.weapon()
	if near_toll() and not fights.awake and Input.is_action_pressed("zl"): pass_toll("bluff")
	var v = Vector3(body.velocity.x,0,body.velocity.z)
	var running = ride and Input.is_action_pressed("r") and not winded
	var top = (13.3 if running else (5.4 if winded else 8.6)) if ride else (2.0 if crouch else 5.3)
	var p = body.position
	var was = zone
	zone = terrain(p)
	if zone=="bog": top*=0.48
	if zone=="ford": top*=0.66
	if zone=="scree" and was!=zone and v.length()>1: Yard.did("slide")
	if zone=="bridge" and was!=zone: Yard.did("narrow way")
	fear = maxf(0,fear-dt*0.095)
	drink = ride and zone=="ford" and d.length()<0.1
	if ride:
		if running and v.length()>8: breath -= dt*(0.158 if guest else 0.108)
		else: breath += dt*(0.82 if drink else (0.12 if v.length()<4 else 0.044))
		if drink: fear = maxf(0,fear-dt*0.45)
		if Input.is_action_pressed("zl"): fear=maxf(0,fear-dt*.2)
		if breath<=0 and not winded:
			Yard.did("stamina gone")
			winded = true
		if breath>0.35: winded = false
		if fear>0.72: top*=0.62
		if v.length()>6 and v.dot(d)<-3 and not jump_guard:
			Yard.did("skid")
			jump_guard = true
		if v.length()<4: jump_guard = false
	else: breath+=dt*0.12
	breath = clampf(breath,0,1)
	var accel = (25 if ride else 38) if body.grounded else 9
	if zone=="scree" and body.grounded: accel=15
	v = v.move_toward(d*top,accel*dt)
	if zone=="scree":
		v+=downhill(p)*dt*7.0
	if ride and fear>0.4: v.x+=sin(time*5)*fear*dt*8
	if ride and shy>0: v*=.8
	if v.length()>0.25:
		body.rotation.y = rotate_toward(body.rotation.y,atan2(-v.x,-v.z),dt*(4.6 if ride else 10.0))
	if body.grounded and Input.is_action_just_pressed("a") and (not ride or v.length()>5.4 and not winded):
		jump()
	var q = p+v*dt
	if step_name in ["road","duel"]:
		q = outside(p,q,v,dt)
	else:
		var a = land.local(t,q)
		if step_name in ["tool","ladder","nest"]:
			a.x = clampf(a.x,-4,4)
			a.z = clampf(a.z,-2.5,5.65)
			if a.z<4.1:
				if t.s*a.x<2.34 or step_name!="ladder": a.z=4.1
				else: a.x = t.s*clampf(t.s*a.x,2.34,3.95)
			a.y = 5
		else:
			a.x = clampf(a.x,-4.5,4.5)
			a.z = clampf(a.z,-3.65,3.65)
			a.y = t.h
			if Vector2(a.x,a.z).length()<1.42:
				var off=Vector2(a.x,a.z).normalized()*1.42
				a.x=off.x
				a.z=off.y
		q = land.pt(t,a.x,a.y,a.z)
	var yvel = body.velocity.y
	if not body.grounded:
		yvel -= 23*dt
		if p.y+yvel*dt>q.y: q.y = p.y+yvel*dt
		else:
			if yvel< -15:
				Yard.did("hard landing")
				harm(0.27,"landing")
			yvel = 0
			body.grounded = true
	body.position = q
	body.velocity = Vector3((q.x-p.x)/dt,yvel,(q.z-p.z)/dt)
	horse(dt)
	if current==route.size()-1 and step_name=="road" and close(t.foot,22) and captain and captain.hp>0:
		step_name="duel"
		say("Orra   /   Break the siege!")

func downhill(p):
	return Vector3(land.ground(p.x-1,p.z)-land.ground(p.x+1,p.z),0,land.ground(p.x,p.z-1)-land.ground(p.x,p.z+1)).limit_length(1)

func terrain(p):
	if abs(p.x-land.gorge)<14: return "bridge"
	if abs(p.x-land.river)<6: return "ford"
	if abs(p.z-land.brook)<1.5 and abs(p.x-land.farm.x)<15: return "brook"
	if p.z< -61 and p.z> -100 and abs(p.x)<46: return "scree"
	for b in land.bogs:
		if Vector2(b.x-p.x,b.z-p.z).length()<9: return "bog"
	return ""

func outside(p,q,v,dt):
	var forward = abs(v.z)>5.45 and abs(v.x)<abs(v.z)*0.58
	var rail_d = abs(q.z-land.rail)
	var brook_d = abs(q.z-land.brook)
	var farm_x=abs(q.x-land.farm.x)
	if q.z<land.farm.z+3 and q.z>land.farm.z-39 and farm_x<7:
		if abs(p.x-land.farm.x)<5 and farm_x>4.6 or abs(p.x-land.farm.x)>5 and farm_x<5.4:
			if p.y<land.ground(q.x,q.z)+1.03:
				if ride and abs(v.x)>6.6 and abs(v.z)<3 and body.grounded and not winded: jump()
				q.x=p.x
	if (farm_x<5 and rail_d<2.5) or (farm_x<14 and brook_d<3.0):
		if ride and forward and body.grounded and not winded and (q.z-p.z)*((land.rail if rail_d<3 else land.brook)-p.z)>0:
			jump()
		if not unlatched and rail_d<0.48 and p.y<land.ground(q.x,land.rail)+0.82:
			q.z = p.z
	if abs(q.x-land.gorge)<13.7:
		if not land.toll_open or abs(q.z-land.span)>2.0:
			if abs(p.x-land.gorge)>=13.7:
				q.x=p.x
				if ride and v.length()>5 and shy<-.4:
					shy=.38
					fear=minf(1,fear+.25)
					say("Linn refuses the edge")
			else: q.z=p.z
		if not ride and abs(q.z-land.span)>2.1 and land.toll_open:
			harm(1,"the chasm")
	if abs(q.x-land.river)<6.6 and (abs(q.z-land.ford)>4.6 or current==0):
		if abs(p.x-land.river)>=6.6: q.x=p.x
		else: q.z=p.z
		if not ride: harm(dt*0.6,"the current",true)
		elif wind_tip<0:
			wind_tip=3.5
			say("Blue flags mark the ford" if current>0 else "Lark commands the ford")
	if zone=="brook" and body.grounded: q=p.lerp(q,0.28)
	q = land.on(land.collide(q))
	return q

func jump():
	body.velocity.y = 8.2 if ride else 7.15
	body.grounded = false
	if ride:
		breath = maxf(0,breath-0.05)
		if body.velocity.length()>10: Yard.did("long jump")

func mount():
	if ride:
		if not body.grounded or zone=="bridge" or body.velocity.length()>7.2: return
		ride = false
		trail=[mare.position]
		Yard.tall = 1.7
		body.position = land.on(land.collide(body.position+Vector3(1,0,0).rotated(Vector3.UP,body.rotation.y)))
		body.velocity*=0.5
	elif close(mare.position,2.65):
		ride = true
		trail=[]
		call = false
		Yard.did("ride")
		Yard.tall = 2.55
		body.position = mare.position
		body.grounded = true
		body.velocity.y=0
	else:
		call = true
		Yard.did("command")
		say("Linn is coming")

func horse(dt):
	if ride:
		mare.position = body.position
		mare.rotation = body.rotation
		mare.velocity = body.velocity
	else:
		mare.velocity = Vector3.ZERO
		if step_name not in ["road","duel"]: return
		if not trail or trail.back().distance_squared_to(body.position)>2.25:
			trail.append(body.position)
		if call:
			var p = mare.position
			while trail and p.distance_squared_to(trail[0])<3: trail.pop_front()
			var d = (body.position if trail.is_empty() else trail[0])-p
			if close(p,1.65): call=false
			else:
				var q = p.move_toward(p+d,10*dt)
				mare.position = land.on(land.collide(q,.38))
				mare.velocity = (mare.position-p)/dt
				mare.rotation.y = atan2(-d.x,-d.z)

func close(at,rad):
	return body.position.distance_squared_to(at)<rad*rad

func near_fence():
	return not unlatched and abs(body.position.x-land.farm.x)<5 and abs(body.position.z-land.rail)<1.55 and body.grounded

func near_toll():
	return not land.toll_open and close(land.toll,4.3) and current>=3

func use():
	match step_name:
		"road":
			if near_fence():
				unlatched=true
				Yard.did("open")
			elif not rescued and not guest and ride and close(land.passenger,4.0):
				guest = true
				stranger.visible = false
				Yard.did("talk")
				Yard.treat("took the injured post rider")
				say("Take me to Lark!")
			elif near_toll():
				if silver>0 and not fights.awake: pass_toll("pay")
			elif close(t.low,3.45) and body.grounded:
				if guest:
					guest = false
					rescued = true
					silver += 1
					Yard.did("helped")
					Yard.heal(0.25,"courier's salve")
				ride = false
				call = false
				Yard.tall=1.7
				hitch_at = t.foot+Vector3(-2*t.s,0,0).rotated(Vector3.UP,t.yaw)
				mare.position = land.on(hitch_at)
				mare.velocity = Vector3.ZERO
				mare.rotation.y = t.yaw
				gap=false
				leaping=false
				trail=[mare.position]
				if t.kind==2: Yard.did("lift")
				elif t.kind==0: Yard.did("climb")
				start_move(t.mid,3.0,"tool","ascent")
		"tool":
			if close(t.gear,1.65):
				if t.kind==1:
					Yard.did("take")
					Yard.did("carry")
					step_name="nest"
					nest_time=time
					say("Carry the eggs across")
				elif t.kind==2:
					if not crouch: ring()
					else:
						Yard.did("hide")
						say("Bell muffled")
					release()
				else:
					Yard.did("turn knob")
					say("Counterweight released")
					release()
		"nest":
			if close(t.roost,1.62):
				Yard.did("put down")
				say("The falcon is calm")
				release()
		"ladder":
			if close(t.high,1.45):
				Yard.did("ladder")
				start_move(t.hatch,(t.h-5.0)/2.6,"jar","ladder")
		"jar":
			if close(t.pitchpot,1.52):
				hand=.28
				Yard.did("take")
				step_name="pitch"
		"pitch":
			if close(t.bowl,2.25):
				Yard.did("pour")
				Yard.did("prepare")
				hand=0.75
				t.oil=true
				step_name="spark"
		"down":
			if close(t.bowl,3):
				marked = route[current+1]
				survey=1.36
				hand=0.0
				body.velocity=Vector3.ZERO

func alternate():
	return current==2 and step_name=="down" and land.towers.size()==5 and close(t.bowl,3)

func release():
	lower(t)
	t.used=true
	hand=.44
	Yard.did("open")
	step_name="ladder"

func ring():
	if t.bell: return
	t.bell=true
	ringing=2.
	time+=8
	say("Alarm!   Drums gain 8 seconds")
	if fights.guard.has(t.title): fights.guard[t.title].chase=9.

func start_move(to,dur,after,kind):
	climb = {"from":body.position,"to":to,"dur":dur,"after":after,"kind":kind,"elapsed":0.0}
	body.velocity = Vector3.ZERO
	body.grounded = false
	body.rotation.y = t.yaw

func advance(dt):
	if gap:
		if not Input.is_action_just_pressed("a"): return
		leaping=true
		gap=false
		Yard.did("climb")
	climb.elapsed += dt
	var f = clampf(climb.elapsed/climb.dur,0,1)
	var a = climb.from
	var b = climb.to
	var q = a.lerp(b,f)
	if climb.kind=="rope":
		var lip = land.pt(t,0,t.h,5.95)
		if f<0.32: q=a.lerp(lip,f/0.32)
		else: q=lip.lerp(b,(f-0.32)/0.68)
	elif climb.kind=="ascent":
		if t.kind==1:
			if not leaping and f>=.40: gap=true
			var lip=t.foot+Vector3.UP*.12
			q=a.lerp(lip,minf(1,f*10)).lerp(b,clampf((f-.1)/.90,0,1))
			if f>.40 and f<.78: q.y+=sin((f-.4)/.38*PI)*1.12
		else:
			q = a.lerp(t.low,clampf(f*4,0,1)).lerp(b,clampf((f-0.25)/0.75,0,1))
	elif climb.kind=="ladder":
		q= a.lerp(t.high,minf(1,f*6))
		q.y = lerpf(t.high.y,b.y,clampf((f-0.16)/0.77,0,1))
		q = q.lerp(b,clampf((f-0.9)*10,0,1))
	body.position = q
	if f>=1:
		step_name=climb.after
		climb={}
		body.grounded=true
		if step_name=="road":
			next_watch()
			delay=0.2
		elif step_name=="tool" and t.used: step_name="ladder"

func next_watch():
	current+=1
	t=land.towers[route[current]]
	if current==2:
		storm=33.0
		t.lit=false
		t.oil=false
		wick=true
		say("Storm wick   /   Relight Lark",4)
	if current==3:
		dusk=.78
		Yard.did("night falls")

func ignite():
	if art:
		art.burst(t)
	if current==2 and wick:
		Yard.did("come back with it")
		wick=false
	if current==1: wick=true
	Yard.did("light")
	t.lit=true
	t.done=true
	Yard.gain(0.82/route.size(),("relit " if current==2 else "lit ")+t.title)
	saved=t.foot
	safe=3.0
	Yard.did("checkpoint")
	Yard.heal(0.3,"warmth")
	if current==route.size()-1:
		assert(captain.hp<=0)
		Yard.did("in time")
		Yard.over(true,"Aer closes its gates")
	else:
		step_name="down"
		say(["Ford open","Storm wick taken","Bridge road open"][current] if current<3 else ("Hunters called" if t.title=="Snowcap" else "Fire arrows ready"))
		delay=0.78

func pass_toll(method):
	if method=="pay":
		silver-=1
		Yard.did("trade")
	elif method=="bluff": Yard.did("outplay")
	land.toll_open=true
	Yard.gain(0.05,"passed the toll")
	Yard.did("unlock")
	say("The bridge is yours")

func duel_toll():
	fights.awake=true
	fights.warden.chase=7
	Yard.did("talk")
	say("No silver?  Draw!")

func harm(share,why,constant=false):
	if (safe>0 and not constant) or dead>0: return
	Yard.hurt(share,why)
	flash = 0.32
	shake = 0.24
	if not constant: safe=0.85
	damage_from=why
	if ride: fear+=share

func fall():
	Yard.died(damage_from if damage_from else "fell")
	dead=1.6
	climb={}
	gap=false
	say("Down!   The drums march on",2)

func revive():
	body.position=saved
	body.velocity=Vector3.ZERO
	body.grounded=true
	ride=true
	Yard.tall=2.55
	horse(0)
	time+=10
	safe=4.0
	fear=0
	breath=1
	step_name="road"
	if t.lit and current+1<route.size(): next_watch()

func say(msg,secs=2.2):
	last_note=msg
	note_time=secs

func camera(dt):
	var look = Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= look.x*dt*2.7
	pitch = clampf(pitch-look.y*dt*1.55,-0.82,0.37)
	var base = body.position
	var distance = 5.25 if ride else 4.3
	var up = 1.78 if ride else 1.23
	var angle = pitch
	if survey>0:
		var d=land.towers[marked].base-base
		yaw=lerp_angle(yaw,atan2(-d.x,-d.z),dt*6)
		distance=5.8
		up=2.04
		angle=-.24
	elif step_name in ["tool","ladder","nest"] or climb and climb.kind in ["ascent","ladder"]:
		yaw = lerp_angle(yaw,t.yaw,dt*8)
		angle = 0.05 if climb else -0.35
		distance=5.1
		if climb and climb.kind=="ascent" and t.kind==1:
			yaw=t.yaw
			angle=-.17
		if climb and climb.kind=="ladder":
			yaw=t.yaw
			var crest=t.bowl.y-base.y
			distance=lerpf(1.66,3.05,smoothstep(1.55,3.55,crest))
			angle=lerpf(-0.45,0.16,smoothstep(1.1,3.25,crest))
			up=.94
	elif step_name in ["jar","pitch","spark","down"] and not climb:
		angle = minf(pitch,-0.31)
		distance=4.4
	elif climb and climb.kind=="rope":
		yaw = lerp_angle(yaw,t.yaw+0.55,dt*5)
		angle=-0.32
		distance=7.2
	elif ride:
		angle=clampf(angle,-0.52,0.15)
		if look.length()<0.1: pitch=lerpf(pitch,-0.19,dt*1.6)
	cam.rotation = Vector3(angle,yaw,0)
	var aim = base+Vector3.UP*up
	if ride: aim+=cam.basis.x*.59
	var eye = aim+cam.basis.z*distance
	var floor_y=land.ground(eye.x,eye.z)+1.0
	if not climb and step_name in ["road","duel"]:
		for f in [.4,.6,.8,1.0]:
			var p=aim.lerp(eye,f)
			floor_y=maxf(floor_y,aim.y+(land.obstruction(p)+.64-aim.y)/f)
		for tw in land.towers:
			if base.distance_squared_to(tw.base)>225: continue
			for f in [.2,.4,.6,.8,1.0]:
				var p=land.local(tw,aim.lerp(eye,f))
				if abs(p.x)<4.92 and p.z<4.04 and p.z> -3.97:
					eye=aim.lerp(eye,f-.14)
					break
	if zone=="bridge" and abs(eye.z-land.span)>1.7:
		floor_y=maxf(floor_y,land.bridge(eye.x)+4.75)
	if abs(abs(eye.x-land.gorge)-14.4)<1.2 and abs(eye.z-land.span)<3.6:
		eye=aim.lerp(eye,.65)
	eye.y = maxf(eye.y,floor_y)
	if shake>0: eye+=cam.basis.x*sin(time*62)*shake*.42
	cam.position=eye
	if eye.y>aim.y+distance*.1 and (eye-aim).length_squared()>.01:
		cam.rotation.x=maxf(-1.2,-asin(clampf((eye.y-aim.y)/eye.distance_to(aim),0,1)))

func wants() -> Array:
	if Yard.ended or dead>0: return []
	if survey>0: return [{"what":"survey","at":body,"verb":"survey"}]
	if gap: return [objective("jump",body,1,"a")]
	if climb:
		var left = (1.0-climb.elapsed/climb.dur)*climb.from.distance_to(climb.to)
		return [{"what":climb.kind+" "+t.title,"at":body,"verb":"descend" if climb.kind=="rope" else "climb","far":func():return left}]
	match step_name:
		"road":
			if near_fence(): return [objective("latch",body.position,1)]
			if not ride and not close(t.low,5.0):
				return [objective("saddle",mare,2.55,"y")]
			if need_toll():
				if fights.awake: return [fights.want(fights.warden)]
				return [objective("toll",land.toll,4.1)]
			return [objective("foot",t.low,3.3)]
		"duel":
			return [fights.want(captain)]
		"tool": return [objective("gallery",t.gear,1.55)]
		"ladder": return [objective("ladder",t.high,1.4)]
		"nest": return [objective("roost",t.roost,1.56)]
		"jar": return [objective("jar",t.pitchpot,1.46)]
		"pitch": return [objective("pitch",t.bowl,2.15)]
		"spark": return [objective("spark",t.bowl,2.25,"b")]
		"down": return [objective("rope",t.bowl,2.9)]
	return []

func need_toll():
	return not land.toll_open and route[current]>=land.towers.size()-1-int(land.towers.size()==5)

func objective(what,at,radius,button="x"):
	var p = at.global_position if at is Node3D else at
	var pressed = close(p,radius) or what=="saddle" and not call and not close(p,3.5)
	return {"what":t.title+" "+what,"at":at,"radius":radius,"verb":what,"press":button if pressed else ""}

func prompts():
	if Yard.ended:
		player_goal=""
		hint=""
		return
	player_goal = "Light "+t.title
	hint = "R   Gallop     Y   Dismount     SELECT   Chart" if ride else "Y   Mount or whistle"
	if Yard.feel.get("bare",false) and ride: hint="R   Gallop     Y   Dismount"
	if need_toll(): player_goal="Reach the toll"
	if near_fence(): hint = "X   Unhook the rail"
	if close(land.passenger,4) and not guest and not rescued: hint="X   Take rider to Lark"
	match step_name:
		"tool": hint=["X   Turn wheel","X   Move falcon nest","ZL   Creep     X   Muffle bell"][t.kind]
		"nest": hint="X   Set nest on far perch"
		"jar": hint="X   Take pitch jar"
		"ladder": hint="X   Climb ladder"
		"pitch": hint="X   Pour resin"
		"spark": hint="B   Strike steel"
		"down": hint="X   Mark & descend"
	if climb: hint={"ascent":["Ivy wall","Broken steps","Freight crane"][t.kind],"ladder":"Watch ladder","rope":"Rappel"}[climb.kind]
	if gap: hint="A   Leap the gap"
	if step_name=="duel":
		player_goal="Orra"
		hint="B   Cut    ZR   Shoot    ZL   Aim"
	elif step_name=="road" and not climb and fights.nearest(14):
		hint="B   Cut    ZR   Shoot    ZL   Aim"
	if near_toll() and fights.awake: hint="B   Cut    ZR   Shoot"
	if step_name=="road" and zone=="ford" and ride: hint="Rest to let Linn drink"
	if step_name=="road" and zone=="bridge" and not land.toll_open: hint="Light Lark for passage"
	if step_name=="road" and close(t.low,3.45) and not climb: hint="X   Climb"
	if step_name in ["jar","pitch","spark"]: player_goal=t.title+" pyre"
	if step_name=="road" and near_toll() and not fights.awake: hint="X   Pay    ZL   Bluff    B   Fight"
	if step_name=="down": player_goal="Survey"
	if step_name=="spark" and hand>0.1: hint="Pouring pitch…"
	if alternate() and not climb: hint="X   Snowcap first     Y   Fox first"
	if survey>0:
		hint="Marked on your chart" if not Yard.feel.get("bare",false) else "Next watch"
		player_goal=land.towers[marked].title
	if step_name=="road" and not climb and not close(t.low,12) and not near_toll():
		if current==1 and (body.position.x-land.river)*land.sign_x<0: player_goal="Find the ford"
		if current==2: player_goal="Relight Lark"
		if shy>0: hint="Seek the bridge"


func shape_on(n,shape):
	var child=CollisionShape3D.new()
	child.shape=shape
	n.add_child(child)

func counterweight(tw):
	var cask=RigidBody3D.new()
	add_child(cask)
	cask.position=land.pt(tw,-tw.s*5.58,4.61,4.81)
	cask.rotation.y=tw.yaw
	cask.freeze=true
	cask.mass=22
	cask.collision_layer=8
	cask.collision_mask=1
	cask.linear_damp=.82
	cask.angular_damp=1.3
	var shape=CylinderShape3D.new()
	shape.height=1.16
	shape.radius=.44
	shape_on(cask,shape)
	if not Lib.dark:
		var barrel=Lib.make("fantasy_props_megakit/barrel",1.16)
		barrel.position.y=-.58
		cask.add_child(barrel)
	var floor_body=StaticBody3D.new()
	add_child(floor_body)
	floor_body.position=land.pt(tw,0,-.53,0)
	var size=BoxShape3D.new()
	size.size=Vector3(23,1,23)
	shape_on(floor_body,size)
	tw.cask=cask

func lower(tw):
	tw.cask.freeze=false
	tw.cask.apply_central_impulse(Vector3(-tw.s*18,0,0).rotated(Vector3.UP,tw.yaw))
	tw.cask.apply_torque_impulse(Vector3(2,0,tw.s*4))
	Yard.did("weigh down")

