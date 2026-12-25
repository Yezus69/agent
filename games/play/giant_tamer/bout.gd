extends RefCounted

const U := Vector3.UP
var g
var boss: Node3D
var twin: Node3D
var rock: Node3D
var goal: Node3D
var kind := 0
var part := 0
var mode := ""
var t := 0.0
var age := 0.0
var turn := 0
var height := 4.0
var speed := 1.0
var gaze := Vector3.BACK
var here := Vector3.ZERO
var p := Vector3.ZERO
var delta := Vector3.ZERO
var d := 0.0
var start := Vector3.ZERO
var end := Vector3.ZERO
var dot := 0.0
var climb := 0.0
var noise := 0.0
var wheel := 0.0
var momentum := 0.0
var angle := 0.0
var hand := Vector2.ZERO
var roll := 0.0
var bad := false
var hits := 0
var interact := false
var ready := false
var lock := Vector3.ZERO
var feint := false
var warn := ""
var mark := Vector3.ZERO
var reach := 0.0
var fill := 0.0
var echo := Vector3.ZERO
var echo_time := -1.0
var echo_at := 4.0
var wave := 0.0
var anim := "idle"
var vital := false

func start_bout(game,k: int,j: int):
	g = game
	kind = k
	part = j
	height = g.Heights[k]
	speed = 1.0+g.fury*.4
	boss = g.node(Vector3.ZERO,g.Names[k],{"hurts":true,"use":true,"size":Vector3(3.5,height,3.5)})
	twin = g.node(Vector3.ZERO,"twin cap",{"hurts":true,"use":true})
	rock = g.node(Vector3.ZERO,"basalt",{"hurts":true,"use":true})
	var off := Vector3.FORWARD.rotated(U,g.plan.angle+part*.4)
	if k==2: off = Vector3.RIGHT.rotated(U,signf(g.plan.angle)*.05+(PI if g.plan.angle<0 else 0.0))
	if k==6: off = Vector3.FORWARD.rotated(U,signf(g.plan.angle)*1.18)
	goal = g.node(off*(g.radius-2.15),{1:"gold post",2:"bull wall",6:"bed"}.get(k,""),{"good":true})
	if k in [0,8]: goal.position = Vector3.ZERO
	if k not in [0,1,2,6]: goal.hide()
	reset()

func clear():
	for n in [boss,twin,rock,goal]:
		Yard.forget(n)
		n.free()

func reset():
	boss.position = Vector3.FORWARD*1.1
	if kind==6: boss.position = -goal.position*.36
	if kind==2: boss.position = -goal.position*.52
	if kind in [7,8]: start = boss.position
	if kind==5: twin.scale = Vector3.ONE*.53
	twin.hide()
	rock.hide()
	boss.scale = Vector3.ONE
	gaze = Vector3.BACK
	boss.rotation.y = PI
	turn = 0
	age = 0
	hits = 0
	noise = 0
	bad = false
	momentum = 0
	roll = 0
	echo_time = -1
	echo_at = 3.9-g.fury
	shift("idle")
	anim = "sleep" if kind==6 else "idle"

func shift(m: String):
	mode = m
	t = 0
	warn = ""
	interact = false
	vital = false

func loaded() -> bool:
	return mode in ["lift","bear","rock","half"]

func pinned() -> bool:
	return mode in ["spin","climb","flight","toss","flip","finish"]

func grip() -> Vector3:
	return boss.position-gaze*([1.25,2.02,1.4,1.43,0,0,0,0,1.36][kind] as float)

func camera_target() -> Vector3:
	if mode in ["bear","lift","rock","half"]:
		return g.player.position+target_dir()*3+U*1.45
	if mode=="climb": return boss.position+U*(g.player.position.y+.75)
	if mode=="split": return (boss.position+twin.position)*.5+U
	return boss.position+U*height*.39

func target_dir() -> Vector3:
	var dest := target_point()
	var v: Vector3 = g.flat(dest-g.player.position)
	return v.normalized() if v.length()>.15 else g.face

func target_point() -> Vector3:
	if kind==4: return boss.position
	if kind==5: return twin.position
	return goal.position

func warn_at(s: String,at: Vector3,r: float,k: float):
	warn = s
	mark = at
	reach = r
	fill = clampf(k,0,1)

func tick(dt: float):
	t += dt
	age += dt
	p = g.flat(g.player.position)
	here = g.flat(boss.position)
	delta = p-here
	d = delta.length()
	dot = gaze.dot(delta.normalized())
	anim = "idle"
	warn = ""
	interact = false
	vital = false
	wave = 0
	if not pinned():
		if kind==1 and p.distance_to(goal.position)<1.02:
			g.player.position += (p-goal.position).normalized()*(1.02-p.distance_to(goal.position))
		if kind==2:
			var front := goal.position.normalized()
			var off := p-goal.position
			var side := front.cross(U)
			if absf(off.dot(front))<.77 and absf(off.dot(side))<3.48:
				g.player.position += front*(signf(off.dot(front))*.77-off.dot(front))
		if kind in [4,5,6] and mode in ["sleep","awake","lob","rock","stone","divide"] and d<1.52:
			push_out(1.52)
	if mode=="idle":
		if kind==6: anim = "sleep"
		if t>.5:
			if kind in [0,1,2,3]: Yard.did("chased")
			shift(["hunt","hunt","aim","hunt","lob","divide","sleep","jump","jump"][kind])
	if mode in ["hunt","lash","rest"]: hunt(dt)
	elif mode in ["aim","rush","dizzy","flip"]: bull(dt)
	elif mode in ["spin","lift","bear","rock","half"]: carry(dt)
	elif mode=="stagger":
		anim = "hit"
		boss.scale.y = lerpf(boss.scale.y,1.0,dt*4)
		if t>.85:
			boss.scale.y = 1
			shift("hunt")
	elif mode=="climb": climb_back(dt)
	elif mode in ["lob","stone"]: stone()
	elif mode in ["divide","split"]: split(dt)
	elif mode in ["sleep","awake"]: sleep()
	elif mode in ["jump","squash"]: stomp(dt)
	elif mode in ["flight","toss"]: fly()
	elif mode=="finish":
		anim = "die"
		if t>.26: g.won_hold()
	if (g.level>=2 or Yard.hard>.67) and not pinned() and mode!="idle":
		if age>=echo_at and echo_time<0:
			echo = p
			echo_time = 0
			echo_at = age+5.7-g.fury
	if echo_time>=0:
		echo_time += dt
		if echo_time>1.45-.42*g.fury:
			if not pinned() and p.distance_to(echo)<1.58 and g.player.position.y<1:
				g.hit("Aftershock",p-echo)
				if mode=="bear": noise += .45
			if g.art: g.art.impact(echo)
			echo_time = -1
	boss.rotation.y = atan2(-gaze.x,-gaze.z)
	
func aim_at(dir: Vector3,by: float):
	if dir.length()>.1:
		gaze = gaze.rotated(U,clampf(gaze.signed_angle_to(dir.normalized(),U),-by,by)).normalized()

func hunt(dt: float):
	if mode=="hunt":
		if d>2.7 or dot>-.16:
			aim_at(delta,(.84+g.fury*.73)*dt)
		if d>3.55 and dot>.4:
			anim = "walk"
			boss.position = (here+gaze*(1.45+g.fury)*dt).limit_length(g.radius-4)
		if d<3.45 and dot>.25:
			feint = g.level>=2 and turn%2==0
			turn += 1
			shift("lash")
	if mode=="lash":
		var wind := (.95 if not feint else 1.4)/speed
		anim = "block" if t<wind*.67 else "attack1"
		if feint and t<.55: aim_at(delta,dt*2.1)
		warn_at("sweep",here,3.95,t/wind)
		if t>=wind:
			if dot>-.06 and d<3.95 and g.player.position.y<1.28: g.hit("Swept!",delta,8)
			elif d<4.8: Yard.did("dodge a strike")
			shift("rest")
	if mode=="rest":
		anim = "crouch"
		if t>1.26/speed: shift("hunt")
	if d<1.55: push_out(1.55)
	vital = dot<-.28
	interact = vital and g.flat(grip()-p).length()<1.55 and g.player.position.y<1.8
	if interact and g.tapped("x"):
		Yard.did("weak spot")
		Yard.did("shake off")
		g.pose("pick",.4)
		g.player.velocity = Vector3.ZERO
		start = boss.position
		match kind:
			0,8:
				shift("lift")
				Yard.did("carry")
			1:
				angle = atan2(here.x-p.x,here.z-p.z)
				hand = Vector2.ZERO
				wheel = 0
				momentum = 0
				shift("spin")
			3:
				climb = 0
				shift("climb")
				Yard.did("climb")

func push_out(distance: float):
	g.player.position += delta.normalized()*(distance-d)

func bull(dt: float):
	if mode=="aim":
		var wind := (2.7 if turn==0 else 2.15)/speed
		feint = turn%2==1 and g.level>=2
		if feint: wind += .48
		if t<wind-.52/speed:
			aim_at(delta,dt*4)
			lock = gaze
		warn_at("lane",here,-here.dot(gaze)+sqrt(maxf(0,g.radius*g.radius-here.length_squared()+pow(here.dot(gaze),2))),t/wind)
		anim = "eat" if feint and t<.55 else "attack1"
		if d<2: push_out(2)
		if t>wind:
			turn += 1
			bad = false
			shift("rush")
	elif mode=="rush":
		anim = "sprint"
		var dir := goal.position.normalized()
		var front := here+gaze*1.9
		boss.position += gaze*dt*11*speed
		if (p-front).length()<1.48 or d<1.35:
			if g.player.position.y<1.62:
				g.hit("Horns!",gaze,9)
				bad = true
		var off := front-goal.position
		if off.dot(dir)>-.68 and absf(off.dot(dir.cross(U)))<3.15:
			Yard.did("lure")
			Yard.did("stun")
			if not bad: Yard.did("dodge a strike")
			shift("dizzy")
			if g.art: g.art.impact(front+U)
		elif here.length()>g.radius-2.05 or t>2.1:
			boss.position = here.limit_length(g.radius-2.6)
			shift("aim")
	elif mode=="dizzy":
		anim = "hit"
		vital = true
		interact = d<2.9
		if interact and g.tapped("x"):
			shift("flip")
			g.pose("heavy",.76)
			Yard.did("flip")
			start = here
		elif t>3.7/speed: shift("aim")
	elif mode=="flip":
		anim = "hit"
		var a := minf(t/.73,1)
		roll = PI*a
		boss.position = start.lerp(start*.4,a)+U*(a*height+sin(PI*a)*2.1)
		if a>=1:
			Yard.did("topple")
			win()

func shake_at() -> float:
	return fposmod(t*speed,2.25)

func climb_back(dt: float):
	var a := shake_at()
	var brace := Input.is_action_pressed("zl")
	var shaking := a>1.46
	anim = "attack2" if shaking else "walk"
	if not brace:
		if shaking: climb -= dt*.65
		else: climb -= g.stick.y*dt*.37
	elif shaking and not ready:
		Yard.did("block")
		ready = true
	if a<1: ready = false
	aim_at(gaze.rotated(U,sin(4*t)*.75),dt*(2.7 if shaking else .5))
	roll = sin(t*27)*.12 if shaking else 0
	g.player.position = here-gaze*(1.43+.57*sin(climb*PI)-.1*climb)+U*(.38+climb*4.05)
	g.player.rotation.y = atan2(-gaze.x,-gaze.z)
	if climb<-.08:
		roll = 0
		shift("hunt")
		g.hit("Shaken loose!",-gaze,7)
	if climb>=1:
		roll = 0
		g.pose("heavy",.75)
		Yard.did("weak spot")
		win()

func carrying_dir() -> Vector3:
	return g.axis.normalized() if g.axis.length()>.18 else g.face

func carry(dt: float):
	var caught: Vector3 = U*1.16+g.face*.66
	var place: Vector3 = g.player.position+caught
	var dir := carrying_dir()
	var align := dir.dot(target_dir())
	ready = align > .72+.14*g.fury
	if mode=="spin":
		spin(dt)
	elif mode=="bear":
		anim = "sleep"
		noise = maxf(0,noise+dt*(maxf(0,g.flat(g.player.velocity).length()-2.25)*.43-.08))
		boss.position = start.lerp(place+U*.14,minf(1,t*3))
		if noise>1:
			shift("awake")
			g.hit("Wide awake!",-dir)
		elif p.distance_to(goal.position)<1.85 and g.tapped("x"):
			boss.position = goal.position
			Yard.did("put down")
			win()
	elif mode=="lift":
		anim = "hit"
		boss.position = start.lerp(g.player.position+U*1.39,minf(1,t*2.6))
		roll = minf(t*3,1)*1.46
		var dist := p.length()
		ready = (align>.46+g.fury*.17 or dist<1.15) and (p+dir*4.4).length()<g.radius-1
		if g.tapped("b") and t>.3:
			bad = not ready
			launch(p+dir*4.4)
	elif mode=="rock":
		rock.position = place+U*.19
		gaze = delta.normalized()
		if t>.15 and g.tapped("b"):
			bad = not ready and d>1.85
			throw_at(rock,boss.position+U*height*.5,dir)
	elif mode=="half":
		boss.position = place
		anim = "hit"
		if t>.18 and g.tapped("b"):
			bad = not ready and p.distance_to(twin.position)>1.8
			throw_at(boss,twin.position+U*.8,dir)
		if t>6.0/speed: rejoin()

func spun() -> bool:
	return momentum>=TAU*(.92+g.fury*.45)

func spin(dt: float):
	anim = "hit"
	var next: Vector2 = g.stick
	if next.length()>.45:
		if hand.length()>.35:
			var diff := hand.angle_to(next)
			if absf(diff)<2.85:
				if signf(diff)*wheel<0 and absf(diff)>.32: momentum *= .64
				wheel += diff
				momentum += absf(diff)
		hand = next
	momentum = clampf(momentum-dt*.27,0,TAU*2.2)
	angle -= signf(wheel)*dt*minf(6.4,1.5+.49*momentum)
	var radial := Vector3.BACK.rotated(U,angle)
	gaze = radial
	roll = 0
	boss.position = p+radial*(2.05+minf(.49,t))+U*(.12+minf(momentum*.036,.31))
	g.player.rotation.y = angle+PI
	ready = spun() and radial.dot(target_dir())>.78+.1*g.fury
	if g.tapped("b") and spun():
		Yard.did("swing")
		bad = not ready
		launch(goal.position if ready else (p+radial*7.5))

func throw_at(which: Node3D,dest: Vector3,dir: Vector3):
	start = which.position
	end = start+dir*start.distance_to(dest) if bad else dest
	Yard.did("throw")
	g.pose("throw",.63)
	shift("toss")

func launch(dest: Vector3):
	start = boss.position
	end = dest
	Yard.did("throw")
	g.pose("throw",.66)
	shift("flight")

func fly():
	var a := minf(1,t/.68)
	var it := rock if mode=="toss" and kind==4 else boss
	it.position = start.lerp(end,a)+U*sin(a*PI)*2.25
	if mode=="flight":
		anim = "hit"
		roll = PI*(.5+1.5*a)
	if a<1: return
	roll = 0
	if g.art: g.art.impact(it.position)
	if bad:
		g.say("Ring-out!" if kind in [0,8] and end.length()>g.radius else "Miss! Try again.")
		if kind==4:
			rock.hide()
			shift("lob")
		else: reset()
		return
	Yard.did("throw at" if kind not in [0,8] else "topple")
	if kind==4:
		rock.hide()
		hits += 1
		if hits<2 and g.kind!=8:
			Yard.did("boss phase")
			g.say("One more catch!")
			shift("lob")
			return
	if kind==5: twin.hide()
	win()

func stone():
	if mode=="lob":
		gaze = delta.normalized()
		anim = "throw" if t>.72/speed else "pick"
		if t>1.22/speed:
			start = boss.position+U*(height*.71)
			end = p.limit_length(g.radius-1)
			rock.position = start
			rock.show()
			shift("stone")
		return
	var a := minf(1,t*speed/1.62)
	rock.position = start.lerp(end,a)+U*sin(PI*a)*2.86
	warn_at("drop",end,1.85,a)
	vital = a>.72
	interact = can_catch()
	if interact and g.tapped("x"):
		shift("rock")
		Yard.did("parry")
		Yard.did("take")
		g.pose("block",.2)
	elif a>=1:
		if p.distance_to(end)<2.1: g.hit("Rockfall!",delta)
		if g.art: g.art.impact(end)
		rock.hide()
		shift("lob")

func can_catch() -> bool:
	return vital and p.distance_to(end)<1.9 and g.player.position.y<1.72

func rejoin():
	twin.hide()
	boss.scale = Vector3.ONE
	boss.position = Vector3.ZERO
	shift("divide")

func split(dt: float):
	var along := Vector3.RIGHT.rotated(U,g.plan.angle)
	if mode=="divide":
		anim = "heavy"
		warn_at("drop",here,4,t*speed/1.6)
		if t*speed>1.6:
			if d<4 and g.player.position.y<1.2: g.hit("Spore burst!",delta)
			twin.show()
			boss.scale = Vector3.ONE*.53
			shift("split")
	elif mode=="split":
		var a := t*speed
		anim = "run"
		var loc := along.rotated(U,.47*a)*minf(3.6,a*6)
		boss.position = loc
		twin.position = -loc
		if p.distance_to(-loc)<p.distance_to(loc):
			if a>.48 and p.distance_to(twin.position)<1.92 and g.tapped("x"):
				boss.position = -loc
				twin.position = loc
		interact = p.distance_to(boss.position)<1.92 and a>.48
		vital = true
		if interact and g.tapped("x"):
			shift("half")
			Yard.did("take")
			Yard.did("carry")
			g.pose("pick",.24)
		elif a>9.5: rejoin()

func sleep():
	anim = "sleep"
	if mode=="awake":
		anim = "attack2"
		boss.position = here.limit_length(g.radius-3)
		if t>1.7:
			noise = 0
			shift("sleep")
	else:
		vital = true
		interact = d<2.15
		if interact and g.tapped("x"):
			start = here
			shift("bear")
			Yard.did("carry")
			g.pose("pick",.31)

func stomp(dt: float):
	if mode=="jump":
		if t<.18: end = p.limit_length(g.radius-4)
		anim = "jump"
		var a := minf(t*speed/1.74,1)
		boss.position = start.lerp(end,a)+U*sin(a*PI)*5.0
		warn_at("drop",end,2.3,a)
		if a>=1:
			if end.distance_to(p)<2.25 and g.player.position.y<1.1: g.hit("Body drop!",delta)
			shift("squash")
			boss.scale.y = .21 if kind==8 else .34
	else:
		anim = "hit"
		vital = true
		wave = t*speed*6
		if absf(wave-d)<.38 and g.player.position.y<.67 and d>1.4:
			g.hit("Tidal wave!",delta)
		if d<1.72 and g.player.position.y>.63 and g.player.velocity.y<-.12:
			Yard.did("stomp")
			Yard.did("weak spot")
			if kind==8:
				shift("stagger")
				g.say("Now take the belt!",1.7)
				g.player.velocity = U*5-gaze*4
				g.gain("cracked the sun shell",.01)
				if g.art: g.art.impact(here+U)
				return
			win()
		if t>3.6/speed:
			shift("jump")
			start = here
			boss.scale = Vector3.ONE

func win():
	Yard.did("hit")
	if g.art: g.art.impact(boss.position+U)
	shift("finish")

func want() -> Dictionary:
	var w := {"what":g.Names[kind]+" hold","at":boss,"verb":"grapple","radius":.35}
	var at := boss.position
	var left := 0.0
	var pos: Vector3 = g.flat(g.player.position)
	var near := pos.distance_to(g.flat(boss.position))
	match mode:
		"idle": at = Vector3.BACK*4
		"hunt","lash","rest":
			at = grip()
			var side := gaze.cross(U)
			var r := pos-here
			if r.dot(-gaze)<.48:
				at = here+side*(2.05 if r.dot(side)>=0 else -2.05)-gaze*.55
			left = 8+pos.distance_to(grip())+maxf(0,dot+0.35)*1.6
			if interact: w.press = "x"
		"lift","half","rock","bear":
			at = target_point()
			left = pos.distance_to(at)
			if mode!="bear":
				left = 2+2*(1-carrying_dir().dot(target_dir()))
				if t>.28 and (ready or mode in ["half","rock"] and pos.distance_to(g.flat(at))<1.8): w.press = "b"
			elif left<1.98: w.press = "x"
		"spin":
			var off := Vector3(hand.x,0,hand.y).rotated(U,g.yaw)
			if off.length()<.3: off = gaze
			at = pos+off.rotated(U,-.48 if wheel>=0 else .48)*2.3
			left = maxf(0,TAU*(.92+g.fury*.45)-momentum)+2
			if spun():
				at = goal.position
				left = 1.1-gaze.dot(target_dir())
				if ready: w.press = "b"
		"climb":
			at = pos+g.forward()
			left = (1-climb)*8
			if shake_at()>1.35: w.press = "zl"
		"aim","rush":
			at = goal.position*.75
			if mode=="rush" or fill>.84:
				var side := gaze.cross(U)
				at = g.flat(at+side*(3.35 if delta.dot(side)>=0 else -3.35))
			left = pos.distance_to(at)+6
		"dizzy","sleep":
			left = near+(10 if kind==6 else 2)
			if interact: w.press = "x"
		"lob","stone":
			at = end if mode=="stone" else pos.limit_length(g.radius-3)
			left = pos.distance_to(at)+6
			if interact: w.press = "x"
		"divide","jump":
			at = Vector3.BACK*4.5 if mode=="divide" else (end+Vector3.BACK*2.85).limit_length(g.radius-1.7)
			left = pos.distance_to(at)+6
		"split":
			if pos.distance_to(twin.position)<near: at = twin.position
			left = pos.distance_to(at)+6
			if left<7.9: w.press = "x"
		"squash":
			left = near+1
			if near<4: w.press = "a"
		_: at = g.player.position
	w.at = at
	w.far = func(): return left
	return w

