extends Node3D
var g
var hp := 2
var full := 0
var flying := false
var boss := false
var base: Vector3
var axis: Vector3
var model
var mode := "patrol"
var left := 0.0
var stagger := 0.0
var index := 0
var mark: Vector3
var last: Vector3
var beat := 0.0
var wave := -1.0

func spawn(game,at: Vector3,forward: Vector3,bird: bool,final: bool):
	g = game
	flying = bird
	boss = final
	hp = (10+roundi(Yard.hard*8)) if boss else (1 if flying else 2+int(Yard.hard*2))
	full = hp
	base = at
	position = base
	axis = forward
	index = g.rng.randi_range(0,3)
	if g.art: model = g.art.enemy(self)
	Yard.thing(self,"regulator" if boss else ("dive bird" if bird else "clock sentry"),{"hurts":true,"size":Vector3.ONE*(3.6 if boss else 1.5)})

func act(dt: float,p: Vector3):
	if hp<=0:
		left -= dt
		if left<0: visible = false
		return
	if boss:
		if g.fighting and p.y>base.y-3.2: battle(dt,p)
		return
	var v := p-base
	var near := absf(v.y)<3.5 and v.length()<9.0
	left -= dt
	stagger -= dt
	var toward := p-position
	toward.y = 0
	var prev := position
	match mode:
		"patrol":
			var t: float = g.clock*(0.63+0.42*Yard.hard)+index
			position = base+axis*sin(t)*4.2
			if flying: position += Vector3.UP*(1.5+0.45*cos(t*3))
			if near:
				mode="hunt"
				Yard.did("chased")
		"hunt":
			if not near:
				mode="search"
				Yard.did("shake off")
				left=2.0
			else:
				last=p
				var goal := base+axis*clampf(v.dot(axis),-5.1,5.1)+Vector3.UP.cross(axis)*clampf(v.dot(Vector3.UP.cross(axis)),-1.45,1.45)
				if flying: goal.y += 0.8
				position = position.move_toward(goal,dt*(2.5+Yard.hard*1.65))
				if toward.length()< (5.1 if flying else 2.5):
					mode="warn"
					left=0.87-0.45*Yard.hard
					mark = goal
					if g.art: g.art.warn(self)
		"search":
			position = position.move_toward(base+axis*clampf((last-base).dot(axis),-4.5,4.5),dt*2.0)
			if near:
				mode="hunt"
				Yard.did("chased")
			elif left<0: mode="return"
		"return":
			position = position.move_toward(base+axis*sin(g.clock*(0.63+0.42*Yard.hard)+index)*4.2,dt*3.5)
			if near:
				mode="hunt"
				Yard.did("chased")
			elif left< -2.4: mode="patrol"
		"warn":
			if left<=0:
				mode="strike"
				left=0.38
		"strike":
			position=position.move_toward(mark,dt*(15.0 if flying else 4.0))
			if p.distance_to(position)<(1.45 if flying else 1.92):
				g.hero.harm(0.17+0.16*Yard.hard,toward,"diving bird" if flying else "sentry",7.0 if flying else 5.0)
			if left<=0:
				mode="rest"
				left=1.3-0.45*Yard.hard
		"rest":
			if left<=0: mode="hunt"
	if not model: return
	if mode!="warn" and has_meta("alarm"):
		g.art.relax(self)
	var d := toward if mode in ["warn","strike","hunt"] else position-prev
	d.y = 0
	if d.length()>0.0001: rotation.y=lerp_angle(rotation.y,atan2(-d.x,-d.z),dt*9)
	var anim := "fly" if flying else ("walk" if position!=prev else "idle")
	if mode=="strike": anim = "attack1"
	if stagger>0: anim="hit"
	Lib.play(model,anim)

func hit():
	if hp<=0 or stagger>0: return
	if boss and (not g.fighting or mode!="rest"): return
	hp -= 1
	Yard.did("hit")
	if boss:
		Yard.did("weak spot")
		if hp==full/2: Yard.did("boss phase")
	stagger = 0.34
	if g.art: g.art.hurt(model)
	if boss: Yard.gain(0.12/full,"cracked the escapement")
	if hp<=0:
		left=1.2
		Yard.did("down a foe")
		Yard.forget(self)
		if not boss: Yard.treat("broke a sentry")
		if model: Lib.play(model,"die")
	elif not boss:
		mode="rest"
		left=0.8

func battle(dt: float,p: Vector3):
	var fast := hp*2<=full
	stagger -= dt
	var d := p-position
	d.y=0
	if d.length()>0.001: rotation.y=lerp_angle(rotation.y,atan2(-d.x,-d.z),dt*7)
	var period := (2.65 if fast else 3.15) - Yard.hard*0.46
	beat += dt/period
	if mode=="patrol" or beat>=1.0:
		mode="warn"
		index += 1
		mark = p
		mark.y = base.y
		beat = 0
	if beat>0.36 and mode=="warn":
		mode="strike"
		if index%2==0 or fast: wave=0
		if index%2 or fast:
			if mark.distance_to(p)<2.15: g.hero.harm(0.17+0.17*Yard.hard,d,"hammer strike",6.5)
	if wave>=0:
		wave += dt*(6.8+Yard.hard*2)
		if absf(d.length()-wave)<0.5 and p.y<position.y+0.7: g.hero.harm(0.16+0.17*Yard.hard,d,"shock wave",5.5)
		if wave>9.5: wave=-1.0
	if beat>0.49: mode="rest"
	if model:
		Lib.play(model,"attack1" if mode=="strike" else "idle")
		g.art.battle(self)

