extends RefCounted
const U=Vector3.UP
const Marks=preload("res://kit/marks.gd")
var g
var foes := []
var mid:Vector3
var awake := false
var node
var gate
var orb
var start:Vector3
var hp := 4
var wave := -1.0
var won := 0.0
var surge := false
var freeze := 0.0
var clock := 0.0
var attack := 0
var mark:Vector3
var ring
var warning := false
var shield := 0.0
var last := 0.0

func setup(game,r):
	g=game
	mid=g.land.base
	gate=g.block(g,g.gate+U*3,Vector3(7,6,0.58),"door")
	g.thing(gate,-U*3,"hollow sun",Vector3(7,6,1),"good")
	g.block(g,mid-U*0.67,Vector3(24,1.1,24),"tile")
	g.block(g,g.gate+Vector3(0,-0.4,-1.65),Vector3(6,0.68,7),"tile")
	node=g.thing(g,mid-U*0.12,"the old keeper",Vector3(6,6,3),"hurts")
	start=mid+Vector3(0,0.7,7)
	orb=RigidBody3D.new()
	g.add_child(orb)
	orb.position=start
	orb.collision_mask=1|8
	orb.collision_layer=8
	orb.continuous_cd=true
	var ball=SphereShape3D.new()
	ball.radius=0.57
	g.shape(orb,ball,Vector3.ZERO)
	g.hand.add(orb,null)
	g.thing(orb,Vector3.ZERO,"keeper's iron sun")
	g.art.core(orb,true)
	g.art.boss(self)
	for s in [-1,1]:
		g.block(g,g.gate+Vector3(4.28*s,3.9,0),Vector3(1.61,8.3,1.61),"none")
	var n=4+roundi(3*g.hard)
	for j in n+1:
		var at:Vector3=g.land.stops[j%4][1 if j<4 else 2]
		if j==n:at=g.gate+Vector3(-g.land.side*9,0,4)
		at=g.land.on_ground(at)
		var sentry=g.thing(g,at,"echo wasp",Vector3(1.6,1.8,1.6),"hurts")
		g.art.sentry(sentry)
		foes.append({"node":sentry,"home":at,"watch":j==n,"hp":3+roundi(g.hard*4),"stock":0,"search":false,"flash":0.0,"wake":false,"freeze":0.0,
			"timer":0.0,"push":Vector3.ZERO,"red":false,"at":at,"phase":r.randf_range(0,TAU),"ring":null})

func near(limit:float):
	var got
	for f in foes:
		if f.hp<=0:continue
		var d=f.node.position.distance_to(g.body.position)
		if d<limit:
			got=f
			limit=d
	return got

func hunt(f):
	return {"what":"echo wasp "+str(foes.find(f)),"at":f.node,"verb":"fight","far":func():return maxf(0,f.node.position.distance_to(g.body.position)-4.5)+4*f.hp}

func blow():
	for f in foes:
		if f.hp<=0:continue
		var p:Vector3=f.node.position
		if p.distance_to(g.body.position)>6.7:continue
		var dir:Vector3=g.body.position.direction_to(p)
		if dir.dot(-g.body.basis.z)< -0.44 and g.flat(p,g.body.position)>2.4:continue
		if f.freeze>0:
			f.stock+=1
			Yard.did("prepare")
		else:
			f.hp-=1
			f.push=dir*5.3
		f.flash=0.17
		Marks.burst(g,p+U,"sparks")
		Yard.did("hit")
		if f.hp<=0:
			destroy(f)

func destroy(f):
	f.node.hide()
	Yard.forget(f.node)
	if f.ring:f.ring.queue_free()
	Marks.burst(g,f.node.position+U,"smoke",0.83)
	Yard.did("down a foe")
	Yard.treat("quiet wasp")

func freeze_foe(f):
	f.freeze=1.8
	Yard.did("stun")
	Marks.burst(g,f.node.position+U,"magic")

func freeze_boss():
	freeze=2.7
	Yard.did("stun")
	Marks.burst(g,heart(),"magic",2)

func step(dt):
	var p:Vector3=g.body.position
	for f in foes:
		if f.hp<=0: continue
		f.flash-=dt
		if not f.wake:
			var patrol=f.home
			if f.watch:
				patrol+=Vector3(2*sin(g.clock*.5),0,6.2-6.2*cos(g.clock*.48))
			else:
				patrol+=Vector3(sin(f.phase+g.clock*.61),0,cos(f.phase+g.clock*.61))*1.6
			var v=patrol-f.node.position
			if f.search and v.length()<1.5:f.search=false
			f.node.position=f.node.position.move_toward(patrol,dt*3.2)
			f.node.position.y=g.land.on_ground(f.node.position).y+0.18
			f.node.rotation.y=atan2(v.x,v.z)
		var d=p.distance_to(f.node.position)
		if not f.wake and (d>16 or f.search):continue
		if d<13 and not f.wake and (not f.watch or g.clock>3.2):
			f.wake=true
			f.timer=0.5
			Yard.did("chased")
		if d>20 or g.flat(f.node.position,f.home)>24:
			f.wake=false
			f.search=true
			if f.ring:f.ring.queue_free()
			f.ring=null
			f.red=false
			Yard.did("shake off")
			continue
		if not f.wake:continue
		f.freeze-=dt
		if f.freeze>0:continue
		if f.stock>0:
			f.hp-=f.stock*2
			f.push=g.body.position.direction_to(f.node.position)*minf(f.stock*3,13)
			f.stock=0
			if f.hp<=0:
				destroy(f)
				continue
		f.timer-=dt
		var dir:Vector3=f.node.position.direction_to(p)
		f.node.rotation.y=atan2(dir.x,dir.z)
		if not f.red:
			if f.timer<=0 and d<9:
				f.red=true
				g.chimes.play("warning")
				f.at=p
				f.timer=1.08-0.42*g.hard
				f.ring=Marks.ground(g,"circle",p,0,2.55)
			elif d>2.9:
				f.node.position+=dir*dt*(2.8+g.hard*2.2)
		elif f.timer>0:
			if f.ring:f.ring.fill=1.0-f.timer/(1.08-0.42*g.hard)
		else:
			if f.ring:f.ring.queue_free()
			f.ring=null
			f.red=false
			f.timer=1.41-0.67*g.hard
			Marks.burst(g,f.at,"sparks",1.7)
			if p.distance_to(f.at)<2.65:g.hit(0.23+0.13*g.hard,"echo burst",dir*6)
			else:Yard.did("dodge a strike")
		f.node.position+=f.push*dt
		f.push=f.push.move_toward(Vector3.ZERO,dt*18)
		f.node.position.y=g.land.on_ground(f.node.position).y+0.25+sin(g.clock*4+f.phase)*0.16
	if g.seals<4:return
	gate.position.y=move_toward(gate.position.y,10,dt*3)
	if not awake and g.flat(mid,p)<13.8:
		awake=true
		g.save=g.gate+Vector3(0,0.5,3)
		Yard.gain(0.04,"returned the four suns")
		Yard.did("unlock")
		Yard.did("come back with it")
		clock=2
		g.announce("Iru   ·   Keeper of the Hollow Sun")
	if not awake:return
	freeze-=dt
	last-=dt
	node.rotation.y=atan2(p.x-mid.x,p.z-mid.z)
	if freeze<=0:
		shield+=dt*4.2
		clock-=dt
		if not warning and clock<=0 and g.flat(p,mid)<16:
			warning=true
			g.chimes.play("warning",0.65)
			surge=attack%2==1 or hp==1
			mark=p
			clock=1.38-0.45*g.hard
			ring=Marks.ground(g,"circle",mid+U*0.06 if surge else mark,0,3.35)
		elif warning:
			if ring:ring.fill=1.0-clock/(1.38-0.45*g.hard)
			if clock<=0:
				warning=false
				if ring:ring.queue_free()
				ring=null
				attack+=1
				clock=(1.1 if hp>2 else 0.79)-g.hard*0.41
				if surge:
					wave=1
					Marks.wave(g,mid+U*0.09,14.0,1.55)
				elif p.distance_to(mark)<3.4:g.hit(0.24+0.14*g.hard,"keeper's hammer",mid.direction_to(p)*8)
				else:Yard.did("dodge a strike")
				Marks.burst(g,mid if surge else mark,"sparks",2)
				g.shake=0.28
	if wave>=0:
		wave+=dt*8.6
		if absf(g.flat(mid,p)-wave)<0.64 and p.y<0.63:
			g.hit(0.18+g.hard*0.15,"stone wave",mid.direction_to(p)*7)
		if wave>14:wave=-1
	if orb==g.hand.held or orb==g.hand.still:return
	var d=orb.position.distance_to(heart())
	var h=g.flat(orb.position,mid)
	var incoming=orb.linear_velocity.dot(orb.position.direction_to(mid))>1.0
	if incoming and h<3.75 and (hp<=2 and freeze<=0 or hp==1 and orb.position.y<5.23):
		repel()
	elif d<1.48 and orb.linear_velocity.length()>6 and last<=0:
		var spot=heart()
		hp-=1
		last=1.75
		Yard.did("throw at")
		Yard.did("weak spot")
		g.chimes.play("sun",0.75 if hp>0 else 1.5,-4.)
		if hp==2 or hp==1:
			freeze=0
			Yard.did("boss phase")
		Yard.gain(0.06,"rang the stone heart")
		Marks.burst(g,spot,"stars",2.8)
		g.shake=0.38
		repel()
		if hp==0:
			Yard.did("down a foe")
			freeze=0
			warning=false
			if ring:ring.queue_free()
			ring=null
			orb.hide()
			orb.collision_layer=0
			orb.freeze=true
			Yard.forget(orb)
			Yard.forget(node)
			g.chimes.play("chord",1.0,-4.0)
	if h>13 or orb.position.y< -1.0 or h<1.72 and orb.linear_velocity.length()<2.2:
		orb.position=start
		orb.linear_velocity=Vector3.ZERO
		Marks.burst(g,start,"splash")

func repel():
	var dir=orb.position-mid
	dir.y=0
	orb.linear_velocity=dir.normalized()*8+U*3
	Marks.burst(g,orb.position,"sparks")

func heart()->Vector3:
	return mid+U*(6.3 if hp==1 else 2.85)

func want():
	var p:Vector3=g.body.position
	if not awake:return {"what":"lake gate","at":mid+Vector3(0,0,11)}
	var dock=mid+Vector3(0,0,6.8)
	if g.hand.held!=orb:
		return {"what":"sun","at":orb,"press":"x" if p.distance_to(orb.position)<6 and (last<1.36 or g.flat(orb.position,mid)>4) else ""}
	var key=""
	if g.flat(p,dock)<2.1:
		if hp==1 and p.y<2.46:key="y"
		elif hp<=2 and freeze<=0:key="zr"
		elif last<0.54:key="b"
	return {"what":"keeper","at":dock,"press":key}
