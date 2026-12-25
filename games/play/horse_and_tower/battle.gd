extends RefCounted

const Marks = preload("res://kit/marks.gd")
var g
var l
var player
var darts=[]
var fires=[]
var enemies=[]
var warden
var captain
var hard: float
var target
var look=0.0
var attack=0
var wind=0.0
var awake=false
var guard={}
var arrows=0
var recover=0.
var scare=0.
var parry=0.0
var assist=0.0

func muster(game,r):
	g=game
	l=g.land
	player=g.body
	hard=Yard.hard
	for i in l.camps.size():
		var p=l.camps[i]
		spawn("chief",l.on(p+Vector3(0,0,5)),3+int(hard*2))
		spawn("rider",l.on(p+Vector3(5,0,-3)),2+int(hard*2))
		if hard>.45: spawn("scout",l.on(p+Vector3(-5,0,3)),2)
	var scout=spawn("rider",l.on(l.path_start+Vector3(-7*l.sign_x,0,-3)),2)
	scout.phase=r.randf()*TAU
	for i in 2+int(3*hard):
		var t=l.towers[2+i%(l.towers.size()-2)]
		var a=t.foot.lerp(l.ridge if t.title=="Snowcap" else l.toll,.34)
		a+=Vector3(i*3-3,0,6)
		if abs(a.x-l.gorge)<20: a.x=l.gorge-l.sign_x*21
		spawn("wolf",l.on(a),2)
	warden=spawn("keeper",g.keeper.position,3,g.keeper)
	for t in l.towers:
		if t.kind==2:
			guard[t.title]=spawn("sentry",l.pt(t,-3*t.s,5,4.42),3)
	var keep=l.towers.back()
	captain=spawn("captain",l.pt(keep,0,0,16),8+int(8*hard))
	g.captain=captain
	g.foes=enemies

func spawn(role,p,hp,unit=null):
	if unit==null:
		unit=g.Body.new()
		g.add_child(unit)
		unit.position=p
	var mount=role in ["captain","rider"]
	var h=2.6 if mount else (1 if role=="wolf" else 1.78)
	if role!="keeper": Yard.thing(unit,role,{"hurts":true,"size":Vector3(1,h,1.9 if mount else 1)})
	var e={"unit":unit,"hp":hp,"life":hp,"role":role,"mount":mount,"h":h,"home":p,"last":p,
	"rest":0.0,"state":"idle","phase":enemies.size()*2.43,"rage":false,"tell":0.0,"kind":"","near":false,
	"vel":Vector3.ZERO,"push":Vector3.ZERO,"hit":0.0,"chase":0.0,"struck":false,"count":0,"dur":1.0}
	enemies.append(e)
	return e

func want(enemy):
	var f=func():
		return maxf(0,player.position.distance_to(enemy.unit.position)-2.1)+6*enemy.hp
	return {"what":"Orra","verb":"duel","at":enemy.unit,"radius":2.2,"far":f}

func nearest(distance,aim=false):
	var best=distance
	var got
	for e in enemies:
		if e.hp<=0 or (e==warden and not awake) or (e==captain and g.step_name!="duel"): continue
		if e.role=="sentry" and g.step_name not in ["ladder","tool"]: continue
		var a=e.unit.position-player.position
		if absf(a.y)>6 or a.length()>distance: continue
		var alignment=a.normalized().dot(-g.cam.basis.z)
		if aim and alignment<.52: continue
		if not aim and alignment<-.64 and a.length()>8: continue
		var d=a.length()+(1-alignment)*2
		if e==captain or (e==warden and awake): d*=.32
		if d<best and clear(player.position+Vector3.UP*1.55,e.unit.position+Vector3.UP*.93):
			best=d
			got=e
	return got

func clear(a,b):
	for i in [0.25,0.5,0.75]:
		var u=a.lerp(b,i)
		if l.ground(u.x,u.z)>u.y+.17: return false
		for t in l.towers:
			if t.base.distance_squared_to(u)>324: continue
			var off=l.local(t,u)
			if abs(off.x)<4.22 and abs(off.z)<3.58 and off.y<t.h: return false
	return true

func weapon():
	if Input.is_action_just_pressed("zl"): parry=.25
	if g.step_name not in ["road","duel","tool","ladder"]: return
	if Input.is_action_pressed("b") and g.swing<=0 and g.shoot<.23:
		g.swing=.54
		target=nearest(4.1)
		attack=1
		if target: look=heading(target.unit.position-player.position)
		else: look=player.rotation.y
	elif Input.is_action_pressed("zr") and g.shoot<=0 and recover<=0 and g.swing<.17:
		g.shoot=.88
		var aiming=Input.is_action_pressed("zl")
		target=nearest(38 if aiming else 24,aiming)
		var from=player.position+Vector3.UP*(2.27 if g.ride else 1.31)
		var to=from-g.cam.basis.z*32
		if target:
			to=target.unit.position+Vector3.UP*target.h*.58
			to+=target.vel*from.distance_to(to)/49.0
			if aiming: Yard.did("lock on")
		look=heading(to-from)
		attack=0
		fire_arrow(from,to,true,(2 if aiming else 1)+int(l.towers.size()==5 and l.towers[3].lit))
		Yard.did("shoot")
		arrows+=1
		if arrows>=5: recover=2.42

func heading(v):
	return atan2(-v.x,-v.z)

func cut():
	attack=0
	var v=Vector3.FORWARD.rotated(Vector3.UP,look)
	for e in enemies:
		if e.hp<=0 or (e==warden and not awake) or (e==captain and g.step_name!="duel"): continue
		if e.role=="sentry" and g.step_name not in ["ladder","tool"]: continue
		var a=e.unit.position-player.position
		if a.length()<(3.14 if g.ride else 2.58) and (a.normalized().dot(v)>-.16 or a.length()<1.4):
			if e==captain and e.state in ["wind","strike"] and e.kind=="charge":
				if g.art: Marks.burst(g,e.unit.position+Vector3.UP*1.79,"sparks")
				continue
			if e.state=="wind" and e.tell<.26 and e.kind!="charge":
				Yard.did("parry")
				e.state="recover"
				e.rest=1.33
			var stealth=g.crouch and e.state=="idle"
			if stealth: Yard.did("backstab")
			hit(e,4 if stealth else 2,a.normalized()*5)
			Yard.did("hit")

func fire_arrow(a,b,mine,power):
	var dist=a.distance_to(b)
	var speed=46.0 if mine else (18+hard*12)
	var v=(b-a).normalized()*speed
	v.y+=dist*4.0/speed
	var node=Node3D.new()
	g.add_child(node)
	node.position=a
	if not Lib.dark:
		var model=Lib.make("medievalweapons/arrow")
		node.add_child(model)
		model.scale=Vector3.ONE*1.54
		var trace=BoxMesh.new()
		trace.size=Vector3(.049,.051,1.28)
		g.art.mesh(node,trace,g.art.mats.fire).position.z=.37
		node.look_at(a+v)
	darts.append({"n":node,"v":v,"mine":mine,"pow":power,"life":2.6,"start":a})

func fly(dt):
	for i in range(darts.size()-1,-1,-1):
		var a=darts[i]
		var p=a.n.position
		a.v+=Vector3(wind,-8,0)*dt
		var q=p+a.v*dt
		a.n.position=q
		a.life-=dt
		if a.mine:
			for e in enemies:
				if e.hp<=0 or e==warden and not awake or e==captain and g.step_name!="duel": continue
				if q.distance_squared_to(e.unit.position+Vector3.UP*e.h*.57)<(1.73 if e.mount else 1.08):
					if e==captain and e.state in ["wind","strike"] and e.kind!="slash":
						if g.art:
							Marks.burst(g,q,"sparks")
							Marks.say(e.unit,"GUARD",3.3)
						a.life=0
						break
					if e.vel.length()>2: Yard.did("moving target")
					if abs(wind)>.7 and q.distance_to(a.start)>5: Yard.did("wind")
					hit(e,a.pow,a.v.normalized()*3)
					a.life=0
					break
		elif q.distance_to(player.position+Vector3.UP*Yard.tall*.54)<(1.12 if g.ride else .82):
			g.harm(a.pow,"arrow")
			a.life=0
		if q.y<l.ground(q.x,q.z):
			if g.storm<=0 and ((not a.mine and a.pow>.12) or (a.mine and l.towers.size()==5 and l.towers[3].lit)): kindle(l.on(q))
			a.life=0
		if a.life<=0:
			a.n.queue_free()
			darts.remove_at(i)

func hit(e,n,impulse):
	e.hp-=n
	e.hit=.24
	e.push+=impulse
	e.chase=6
	if g.art: Marks.burst(g,e.unit.position+Vector3.UP*e.h*.63,"sparks",1.3)
	if e.hp<=0:
		e.state="dead"
		Yard.did("down a foe")
		Yard.forget(e.unit)
		if e==captain:
			Yard.gain(.13,"Orra unhorsed")
			g.step_name="road"
			g.say("Orra falls   /   Kindle Crown")
		elif e==warden: g.pass_toll("fight")
		elif e.role=="chief":
			g.silver+=1
			if Yard.health<.95: Yard.did("heal in danger")
			Yard.heal(.23,"seized rations")
			Yard.treat("raider silver")
			g.say("Rations   +   1 silver")
		else: Yard.treat("road cleared")
	elif e==captain and not e.rage and e.hp<=e.life*.5:
		Yard.did("boss phase")
		g.say("Orra   /   Fire volley")
		e.rage=true
		e.rest=.26
		e.state="recover"
		e.count=0


func update(dt):
	recover-=dt
	scare-=dt
	if recover<=0 and arrows>=5:
		arrows=0
		Yard.did("reload")
	wind=l.wind*(1.0+.42*sin(g.time*.83))*(2.2 if g.storm>0 else 1.0)
	parry-=dt
	assist-=dt
	if attack and g.swing<.38: cut()
	if darts: fly(dt)
	if fires: burn(dt)
	var here=player.position
	for e in enemies:
		if e.state=="dead": continue
		if e.role=="wolf" and g.dusk<.58 or e==captain and g.step_name!="duel" or e==warden and not awake: continue
		if e.role=="sentry" and e.chase<=0: continue
		if e.unit.position.distance_squared_to(here)>3600 and e.chase<=0:
			if e.state=="idle": e.unit.position=patrol(e)
			continue
		think(e,dt,here)
	escort(dt)

func patrol(e):
	var a=e.phase+g.time*(.47 if e.mount else .32)
	var rad=4.3 if e.mount else 2.15
	return l.on(e.home+Vector3(cos(a)*rad,0,sin(a)*rad))

func think(e,dt,p):
	var n=e.unit
	var old=n.position
	var diff=p-old
	var d=diff.length()
	e.hit-=dt
	e.rest-=dt
	e.chase-=dt
	var on_wall=e.role=="sentry"
	var sees=(not g.climb and g.step_name in ["road","duel"] and d<(29 if e.mount else 17)*(0.45 if g.crouch else 1.0) and absf(diff.y)<8) or (on_wall and g.step_name in ["tool","ladder"] and d<12)
	if sees and (e.chase>0 or clear(old+Vector3.UP*1.3,p+Vector3.UP)):
		if e.chase<=0:
			if e.role=="wolf" and g.ride and scare<=0:
				g.fear=clampf(g.fear+.59,0,1)
				scare=4
			Yard.did("chased")
			if g.art: Marks.say(n,"!",e.h+.36)
		e.chase=4 if e!=captain else 10
		e.last=p
	elif e.chase<=0 and e.near:
		Yard.did("shake off")
		e.near=false
	var direction=Vector3(diff.x,0,diff.z).normalized()
	var v=Vector3.ZERO
	if e.state=="wind":
		e.tell-=dt
		if e.tell>e.dur*.34:
			e.dir=direction
			n.rotation.y=heading(direction)
		if e.tell<=0:
			e.state="strike"
			e.struck=false
			e.rest=.48 if e.kind=="charge" else .32
			if e.kind=="bow":
				var from=old+Vector3.UP*e.h*.91
				var goal=e.last+Vector3.UP*(1.42 if g.ride else .96)+player.velocity.limit_length(12)*minf(.76,d/26.)*hard
				fire_arrow(from,goal,false,.11+.085*hard)
				if e.rage:
					for j in [-1,1]: fire_arrow(from,goal+e.dir.rotated(Vector3.UP,1.57)*j*2.2,false,.14+.07*hard)
	elif e.state=="strike":
		if e.kind!="bow":
			var charge=e.kind=="charge"
			v=e.dir*(16.0 if charge else 4.5)
			if not e.struck and d<(3.1 if e.mount else 2.28) and direction.dot(e.dir)>-.23:
				e.struck=true
				if parry>0 and not charge:
					Yard.did("block")
					e.push=-direction*7
				else:
					g.harm((.27 if charge else .115)+.17*hard,e.role)
					g.body.velocity+=v*.53
					Yard.did("knocked back")
					if e.role=="wolf": g.fear+=.35
		if e.rest<=0:
			if e.kind!="bow" and not e.struck and d<8: Yard.did("dodge a strike")
			e.state="recover"
			e.rest=(.77 if e.rage else 1.28)-hard*.41
	elif e.chase>0:
		e.near=true
		if e.rest<=0: e.state="hunt"
		var goal=e.last-old
		goal.y=0
		n.rotation.y=rotate_toward(n.rotation.y,heading(goal),dt*5)
		var speed=(10.2 if e.mount else (8.3 if e.role=="wolf" else 4.05))+hard*2.4
		if e.state=="hunt":
			var archer=e.mount and (e.count%2==0 and d>5 or e.rage and e.count%3==0)
			if sees and (d<3.6 or e.mount and d<11 or archer and d<22):
				e.kind="bow" if archer else ("charge" if e.mount and d>3 else "slash")
				e.count+=1
				e.state="wind"
				e.dir=direction
				e.dur=(.93 if e.mount else .76)-hard*.28
				e.tell=e.dur
			elif goal.length()>1.0: v=goal.normalized()*speed
			else: v=direction.rotated(Vector3.UP,1.57)*1.2
		elif e.mount:
			v=(direction.rotated(Vector3.UP,1.28) if d<9 else direction)*speed*.68
	else:
		e.state="idle"
		var q=e.home if on_wall else patrol(e)
		v=(q-old).limit_length(2*dt)/dt
		if v.length()>.1: n.rotation.y=rotate_toward(n.rotation.y,heading(v),dt*3)
	if not on_wall:
		if d<1.38 and d>.01:
			v-=direction*(1.38-d)*10
		for f in fires:
			var a=old-f.p
			if a.length()<4.2:
				v=a.normalized()*7
				if a.length()<1.5 and e.hit<=0: hit(e,1,v)
				break
	e.push=e.push.move_toward(Vector3.ZERO,dt*13)
	e.vel=v+e.push
	var q=old+e.vel*dt
	if on_wall:
		q.y=e.home.y
		q.z=e.home.z
		q.x=clampf(q.x,e.home.x-6,e.home.x+6)
	else:
		if abs(q.x-l.gorge)<13.7 and abs(q.z-l.span)>2 or abs(q.x-l.river)<6.6 and abs(q.z-l.ford)>4.6: q=old
		q=l.on(l.collide(q))
	n.position=q

func kindle(p):
	if fires.size()>15 or abs(p.x-l.gorge)<14 or abs(p.x-l.river)<7: return
	for f in fires:
		if p.distance_to(f.p)<1.4: return
	var n=Node3D.new()
	g.add_child(n)
	n.position=p
	Yard.thing(n,"wildfire",{"hurts":true,"size":Vector3(3,2,3)})
	if g.art: g.art.blaze(n)
	fires.append({"p":p,"age":0.0,"node":n})
	Yard.did("burn")

func burn(dt):
	for i in range(fires.size()-1,-1,-1):
		var f=fires[i]
		f.age+=dt
		if g.storm>0 or f.age>5:
			Yard.forget(f.node)
			f.node.queue_free()
			fires.remove_at(i)
		elif f.age>.92 and f.age<=.92+dt:
			kindle(l.on(f.p+Vector3(signf(wind)*2.35,0,sin(g.time*2.19))))
		elif g.close(f.p,2.05):
			g.harm(.08,"wildfire")
			g.fear=minf(1,g.fear+dt)


func escort(dt):
	var help=g.rescued and g.current>0 or l.towers.size()>=4 and l.towers[2].lit
	if g.scout.visible!=help:
		g.scout.visible=help
		g.scout.position=l.on(player.position+player.basis.z*4.)
	if help:
		var to=l.on(player.position+player.basis.z*5.3+player.basis.x*1.4)
		if abs(to.x-l.gorge)<14: to=l.on(Vector3(to.x,0,l.span))
		if abs(to.x-l.river)<7: to=l.on(Vector3(to.x,0,l.ford))
		var n=g.scout
		if g.step_name in ["road","duel"] and not g.climb:
			var v=to-n.position
			if v.length_squared()>2.25:
				n.rotation.y=heading(v)
				var q=l.on(l.collide(n.position.move_toward(to,dt*12.6)))
				if abs(q.x-l.gorge)<13.6: q=l.on(Vector3(q.x,0,clampf(q.z,l.span-1.5,l.span+1.5)))
				n.position=q
		if assist<0 and g.step_name in ["road","duel"]:
			var a=nearest(16)
			if a and a.chase>0 and a.unit.position.distance_to(n.position)<26:
				assist=6.2
				n.rotation.y=heading(a.unit.position-n.position)
				fire_arrow(n.position+Vector3.UP*2.15,a.unit.position+Vector3.UP,true,1)
				Yard.did("helped")

