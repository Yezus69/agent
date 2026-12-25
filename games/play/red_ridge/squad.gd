extends Node3D

const Fx = preload("res://kit/marks.gd")
const U = Vector3.UP
const MODELS = {"raider":"ultimatemodularcharacters/swat","grenadier":"ultimatemodularcharacters/swat","sniper":"ultimatemodularwomen/soldier","drone":"scifiessentialskit/enemy_eyedrone","sentry":"turret/turret_a9b231ad","walker":"animated_mech/leela"}
var g
var crew := []
var active := []
var bombs := []
var boss
var phase := false

class Unit extends CharacterBody3D:
	var kind:String
	var num:int
	var hp:float
	var full:float
	var home:Vector3
	var last:Vector3
	var patrol:Vector3
	var forward:Vector3
	var h:float
	var cool:float
	var aim:Vector3
	var wind := 0.0
	var warm := 0.0
	var memory := 0.0
	var seen := false
	var ally := false
	var hit := 0.0
	var recoil := Vector3.ZERO
	var count := 0
	var style := ""
	var act := 0.0
	var model
	var glow
	var old := ""
	var rifle
	var hand := -1
	var bones
	func center() -> Vector3:
		return position + Vector3.UP*h*(0.65 if kind!="walker" else 0.68)

func deploy(kind:String,p:Vector3,dir:Vector3,r):
	var f := Unit.new()
	f.num = crew.size()
	f.kind = kind
	f.h = {"drone":0.95,"walker":5.9,"sentry":1.6}.get(kind,1.82)
	f.hp = {"walker":545,"drone":24,"sentry":67,"sniper":30}.get(kind,37)*(0.86+Yard.hard*0.66)
	f.full = f.hp
	f.home = p+U*(2.75 if kind=="drone" else 0.02)
	f.forward = dir
	f.position = f.home
	f.rotation.y = atan2(-dir.x,-dir.z)
	f.patrol = dir.cross(U)*r.randf_range(1.4,2.5)
	f.collision_layer = 4
	f.collision_mask = 9
	f.floor_snap_length = 0.4
	f.cool = r.randf_range(0.35,1.3)
	add_child(f)
	var rad:float = {"drone":0.46,"walker":1.78,"sentry":0.87}.get(kind,0.4)
	g.capsule(f,f.h,rad)
	Yard.thing(f,kind,{"hurts":true,"use":kind=="sentry","size":Vector3(rad*2,f.h,rad*2)})
	if kind=="walker": boss = f
	crew.append(f)
	if not Lib.dark:
		f.model = Lib.make(MODELS[kind],f.h)
		f.add_child(f.model)
		present(f)
		f.model.process_mode = Node.PROCESS_MODE_DISABLED
		f.model.hide()
		if f.rifle: f.rifle.hide()

func threat():
	if g.respawn>0: return null
	var best = null
	var score := 1e5
	for f in active:
		if not f.seen or f.ally or f.hp<=0: continue
		var d:float = f.position.distance_to(g.hero.position)
		if d>26 and f.kind!="sniper": continue
		var k:float = d-12*int(f==g.focus)-5*int(f.wind>0)
		if k<score:
			best = f
			score = k
	return best

func step(dt:float):
	if g.clock%12==1:
		if not Lib.dark:
			for f in active:
				if f.hp>0 and f.position.distance_squared_to(g.hero.position)>=1700:
					f.model.hide()
					f.model.process_mode = Node.PROCESS_MODE_DISABLED
					if f.rifle: f.rifle.hide()
		active.clear()
		for f in crew:
			if f.hp<=0: continue
			if f==boss and not g.door.open: continue
			if f.position.distance_squared_to(g.hero.position)<1700.0:
				active.append(f)
				if not Lib.dark and not f.model.visible:
					f.model.show()
					f.model.process_mode = Node.PROCESS_MODE_INHERIT
					if f.rifle: f.rifle.show()
			elif f.kind in ["raider","grenadier","drone"]:
				march(f,0.2,false)
	for f in active:
		if f.hp<=0: continue
		if f.ally:
			friend(f,dt)
			continue
		var d:float = f.position.distance_to(g.hero.position)
		if (g.clock/3+f.num)%3==0:
			var had:bool = f.seen
			var los:bool = d<({"sniper":39,"sentry":21,"walker":34}.get(f.kind,19)+Yard.hard*6.0) and g.trace(f.center(),g.cam.global_position).is_empty()
			f.seen = los and g.respawn<=0 and (f.kind!="sentry" or f.forward.dot(f.position.direction_to(g.hero.position))>0)
			if had and not f.seen and not los: Yard.did("hide")
			if f.seen and f.memory<=0 and f.kind in ["raider","drone","grenadier"]: Yard.did("chased")
		if f.seen:
			f.last = g.hero.position
			f.memory = 5.0
		elif f.memory>0:
			f.memory -= dt
			if f.memory<=0: Yard.did("shake off")
		if f.kind=="sentry" and d<2.65 and f.forward.dot(f.position.direction_to(g.hero.position))<-0.28:
			g.hint = "HACK SENTRY"
			if Input.is_action_pressed("x"):
				f.ally = true
				if f.glow: f.glow.hide()
				f.wind = 0
				g.say("SENTRY   /   LINKED")
				Yard.did("steal")
				Yard.forget(f)
				Yard.thing(f,"allied sentry",{"good":true,"size":Vector3(2,1.6,2)})
				continue
		f.hit -= dt
		f.act -= dt
		f.cool -= dt
		if f.wind>0:
			f.wind -= dt
			if f.wind>0.3 and f.seen: f.aim = g.hero.position
			if f.wind<=0: attack(f)
		elif f.seen and f.cool<=0:
			f.style = "shot"
			if f.kind=="grenadier" and f.count%2==0 and d>4: f.style = "bomb"
			if f==boss: f.style = "stomp" if d<6.5 else ("bomb" if f.count%2 else "cannon")
			f.warm = (1.58 if f.kind=="sniper" else (1.36 if f==boss else 1.04))*(1.0-0.4*Yard.hard)
			f.aim = g.hero.position
			if f==boss or f.kind=="sniper": g.sound("alarm",-6)
			f.wind = f.warm
		if f.kind!="sentry":
			march(f,dt,true)
		if f.memory>0:
			var to:Vector3 = f.last-f.position
			f.rotation.y = rotate_toward(f.rotation.y,atan2(-to.x,-to.z),dt*(2.2 if f==boss else 5.0))
		if not Lib.dark: animate(f)
	for b in bombs.duplicate(): fly(b,dt)
	if not Lib.dark: fade(dt)

func march(f,dt:float,close_by:bool):
	var p:Vector3 = f.position
	var chase:bool = f.memory>0
	var dest:Vector3 = f.home+f.patrol*sin(g.time*0.62+f.num)
	var speed := 1.05
	if chase:
		var d:Vector3 = f.last-p
		d.y = 0
		var flank:Vector3 = d.normalized().cross(U)*sin(g.time*1.36+f.num)
		speed = 2.15+1.1*Yard.hard
		if f==boss:
			speed = 2.5 if phase else 1.4
			dest = Vector3(clampf(f.last.x,-3,3),0,clampf(f.last.z-4,f.home.z-2,f.home.z+11))
		elif f.kind!="sniper":
			var gap := 8.0 if f.hp>f.full*0.58 else 12.0
			dest = f.last-d.normalized()*(gap if f.seen else 0.5)+flank*4.5
			dest = f.home+(dest-f.home).limit_length(12)
			if f.wind>0: speed *= 0.28
	elif close_by:
		f.rotation.y = rotate_toward(f.rotation.y,atan2(-f.forward.x,-f.forward.z),dt*2)
	if f.kind=="sniper": dest = f.home
	var v := dest-p
	v.y = 0
	if v.length_squared()>0.04:
		v = v.normalized()*speed
	else: v = Vector3.ZERO
	if f.kind=="drone":
		v.y = clampf(f.home.y-p.y+sin(g.time*2.1),-1.3,1.3)
	else:
		if not v.is_zero_approx() and (not close_by or (g.clock+f.num)%5==0):
			var test := p+v.normalized()*1.1+U*0.38
			if g.trace(test,test-U*1.65).is_empty(): v = Vector3.ZERO
		v.y = maxf(-16,f.velocity.y-24.0*minf(dt,0.05))
	f.recoil = f.recoil.move_toward(Vector3.ZERO,dt*12)
	f.velocity = v+f.recoil
	var frames := 3 if close_by else 12
	f.velocity *= frames
	f.move_and_slide()
	f.velocity /= frames
	if p.y < -11: strike(f,9999,false,Vector3.ZERO)

func attack(f):
	g.sound("rifle" if f!=boss else "pump",-8)
	f.act = 0.38
	f.count += 1
	f.cool = (1.45 if f==boss and not phase else 1.2)*(1.0-0.5*Yard.hard)
	var origin:Vector3 = f.center()
	var target:Vector3 = f.aim+U*1.15
	var gap:float = g.hero.position.distance_to(f.aim)
	var dmg := 0.064+0.085*Yard.hard
	var hit = g.trace(origin,target,9)
	var end:Vector3 = hit.get("position",target)
	match f.style:
		"bomb":
			var t := 1.16
			lob(origin,(f.aim-origin)/t+U*(12*t+0.38),false)
			if f==boss and phase:
				lob(origin,(f.aim-origin)/t+U*(12*t+0.38)+Vector3.RIGHT*3,false)
		"stomp":
			Fx.wave(self,f.position,7,0.45)
			if f.position.distance_to(g.hero.position)<7 and g.hero.position.y<0.86:
				g.hit(dmg*2.4,"stomp",origin)
				g.hero.velocity += f.position.direction_to(g.hero.position)*8+U*5
				Yard.did("knocked back")
		_:
			if f.style=="cannon":
				boom(end,false,4.0)
			elif hit.is_empty() and gap<0.95+Yard.hard*0.35:
				g.hit(dmg*(2.4 if f.kind=="sniper" else 1.0),f.kind,origin)
			else:
				if hit.has("collider") and hit.collider is RigidBody3D: hit.collider.apply_central_impulse(origin.direction_to(end)*6)
				if gap>1 and gap<4 and hit.is_empty(): Yard.did("dodge a strike")
			line(origin,end,false)
			Fx.burst(self,end,"sparks",0.6)

func friend(f,dt:float):
	f.cool -= dt
	if f.cool>0: return
	f.cool = 0.54
	for e in active:
		if e.ally or e.hp<=0 or e.position.distance_to(f.position)>25: continue
		if not g.trace(f.center(),e.center()).is_empty(): continue
		f.look_at(Vector3(e.position.x,f.position.y,e.position.z))
		line(f.center(),e.center(),true)
		strike(e,24,false,f.position.direction_to(e.position))
		Yard.did("helped")
		break

func strike(f,amount:float,head:bool,dir:Vector3):
	if f.hp<=0: return
	if head:
		amount *= 1.85
		Yard.did("weak spot" if f==boss else "headshot")
	f.hp -= amount
	f.hit = 0.17
	if f!=boss and f.kind!="sentry": f.recoil = (dir*1.8).slide(U)
	if not Lib.dark: Fx.flash(f.model)
	if f.velocity.length()>1.0: Yard.did("moving target")
	Yard.did("hit")
	g.marker = 0.22
	if f==boss and f.hp<f.full*0.52 and not phase:
		phase = true
		g.say("ARMOUR DOWN  /  HIT CORE")
		Yard.did("boss phase")
	if f.hp>0: return
	Yard.did("down a foe")
	g.kills += 1
	Yard.forget(f)
	f.collision_layer = 0
	if not Lib.dark:
		Lib.play(f.model,"die",0.06)
		if f.glow: f.glow.hide()
		if f.rifle: f.rifle.hide()
		settle(f)
		if f.kind in ["drone","sentry"]: f.hide()
	Fx.burst(self,f.center(),"sparks",2.0)
	if f==boss:
		Yard.gain(0.18,"walker destroyed")
		g.won = 2.6
	else: Yard.treat("down "+f.kind)

func fire(w:int):
	var p:Vector3 = g.cam.global_position
	var forward:Vector3 = -g.cam.global_basis.z
	var end := p+forward*(2.3 if w<0 else 65.0)
	var best := 0.964 if w!=1 else 0.94
	var foe
	for f in active:
		if f.hp<=0 or f.ally: continue
		var d:Vector3 = f.center()-p
		if w<0 and d.length()>2.35: continue
		var dot := forward.dot(d.normalized())+minf(0.13,0.2/d.length_squared())
		if dot<best or not g.trace(p,f.center(),9).is_empty(): continue
		best = dot
		foe = f
	var head := false
	var hit = g.trace(p,end,13)
	if hit.has("collider") and hit.collider is Unit and not hit.collider.ally:
		foe = hit.collider
		head = hit.position.y>foe.position.y+foe.h*0.8 and foe.kind in ["sniper","grenadier","raider"]
		end = hit.position
	elif foe: end = foe.center()
	elif hit:
		end = hit.position
		if w!=2 and hit.collider is RigidBody3D: hit.collider.apply_impulse(forward*7,end-hit.collider.position)
	if w==2:
		lob(p,p.direction_to(end)*44.0+U*0.36,true,true)
		return
	elif foe:
		var dmg := 12.0 if w==0 else (clampf(73.0-p.distance_to(end)*4.4,9,64) if w==1 else 17.0)
		if foe==boss: head = phase and (p+forward*p.distance_to(foe.center())).distance_to(foe.center())<1.1
		strike(foe,dmg,head,forward)
	if w==1:
		var spread:float = 0.112-0.044*g.ads
		for i in 7:
			var offset := Vector2.from_angle(TAU*i/7.0)*spread
			var ray:Vector3 = p.direction_to(end)+g.cam.global_basis*Vector3(offset.x,offset.y,0)
			var pellet = g.trace(p,p+ray*27,13)
			if pellet:
				if pellet.collider is Unit and not pellet.collider.ally: strike(pellet.collider,6,false,ray)
				elif pellet.collider is RigidBody3D: pellet.collider.apply_central_impulse(ray*1.5)
				if i%2==0: Fx.burst(self,pellet.position,"sparks",0.36)
	Fx.burst(self,end,"sparks",0.75)
	line(p+g.cam.global_basis*Vector3(0.18,-0.16,-0.76),end,true)

func lob(where:Vector3,v:Vector3,own:bool,impact:=false):
	var n := Node3D.new()
	add_child(n)
	n.position = where
	if not Lib.dark: n.add_child(Lib.make("scifiessentialskit/prop_grenade",0.27))
	Yard.thing(n,"shell" if impact else "grenade",{"hurts":true,"size":Vector3.ONE*0.3})
	var mark = null if impact else Fx.ground(self,"circle",where,0,4.3)
	bombs.append({"n":n,"v":v,"own":own,"t":1.72,"mark":mark,"impact":impact})

func fly(b,dt:float):
	var p:Vector3 = b.n.position
	b.v.y -= (1.75 if b.impact else 24)*dt
	var dest:Vector3 = p+b.v*dt
	var hit = g.trace(p,dest,13 if b.impact else 9)
	if hit:
		if b.impact: b.t = 0
		b.v = b.v.bounce(hit.normal)*0.24
		dest = hit.position+hit.normal*0.06
	if b.impact and g.clock%4==0: line(dest-b.v*0.09,dest,true)
	b.n.position = dest
	b.t -= dt
	if b.mark:
		var ground = g.trace(dest,dest-12*U)
		b.mark.global_position = ground.get("position",dest)+U*0.04
		b.mark.fill = 1.0-b.t/1.72
	if b.t<=0:
		boom(dest,b.own,5.7 if b.impact else 4.5)
		Yard.forget(b.n)
		b.n.queue_free()
		if b.mark: b.mark.queue_free()
		bombs.erase(b)

func boom(p:Vector3,ours:bool,radius:float):
	g.sound("blast")
	Fx.burst(self,p,"sparks",2.6)
	Fx.burst(self,p,"smoke",2)
	Fx.wave(self,p,radius,0.35,Color.ORANGE)
	if ours:
		Yard.did("blow up")
		for f in active:
			var d:float = f.center().distance_to(p)
			if d<radius and not f.ally and g.trace(p+U*0.05,f.center()).is_empty():
				strike(f,139.0-17*d,false,p.direction_to(f.center()))
	var gap:float = p.distance_to(g.hero.position+U)
	if gap<radius and g.trace(p+U*0.1,g.cam.global_position).is_empty():
		g.hit((1.0-gap/radius)*((0.18 if ours else 0.33)+0.22*Yard.hard),"blast",p)
	for c in g.cans:
		if c.position.distance_to(p)<radius: c.apply_central_impulse((p.direction_to(c.position)+U)*10)


func settle(f):
	await get_tree().create_timer(1.7).timeout
	if is_instance_valid(f):
		f.model.process_mode = Node.PROCESS_MODE_DISABLED

const Make = preload("res://kit/items_make.gd")
func present(f):
	if f.kind in ["raider","sniper","grenadier"]:
		var bones:Skeleton3D = f.model.find_children("*","Skeleton3D",true,false)[0]
		for j in bones.get_bone_count():
			var bone := bones.get_bone_name(j).to_lower().replace("_","")
			if "righthand" in bone or "handr" in bone or "rhand" in bone:
				f.hand = j
				f.bones = bones
				break
		f.rifle = Lib.make("ultimategun/assaultrifle2_1")
		f.add_child(f.rifle)
		f.rifle.rotation.y = PI*0.5
		f.rifle.position = Vector3(0.16,1.04,-0.39)
	var m := Make.new()
	m.color = Color("ff3a0a")
	if f.kind=="walker":
		m.box("glow",Vector3(0,4.13,-1.35),Vector3(1.42,0.26,0.12))
	elif f.kind=="sentry":
		m.box("glow",Vector3(0,1.14,-0.67),Vector3(0.51,0.18,0.32))
	elif f.kind=="drone":
		m.ball("glow",Vector3(0,0.47,-0.385),0.14)
	else:
		m.ball("glow",Vector3(0.17,1.41,-0.33),0.087)
	f.glow = m.node()
	f.add_child(f.glow)
	f.glow.hide()
	Lib.play(f.model,"idle")

func animate(f):
	f.glow.visible = f.wind>0 or (f==boss and phase)
	var clip := "idle"
	var speed := 1.0
	if f.hit>0 and f!=boss: clip = "hit"
	elif f.act>0: clip = "throw" if f.style=="bomb" and f!=boss else ("heavy" if f.style=="stomp" else "shoot")
	elif f.wind>0: clip = "aim" if f!=boss else "attack1"
	elif f.velocity.length()>0.4:
		clip = "run" if f.velocity.length()>1.6 and f!=boss else "walk"
		speed = clampf(f.velocity.length()/(2.8 if clip=="run" else 1.1),0.6,1.4)
	if f.kind=="sentry":
		f.model.rotation.x = 0.10*maxf(f.act,0)
	else:
		if clip!=f.old:
			Lib.play(f.model,clip,0.13,speed)
			f.old = clip
	if f.rifle and f.hand>=0:
		var p:Vector3 = f.to_local(f.bones.to_global(f.bones.get_bone_global_pose(f.hand).origin))
		f.rifle.position = p+Vector3(0,-0.11,-0.18)
		f.rifle.rotation.z = -0.4 if f.wind<=0 and f.act<=0 else 0.0

var streaks := []
func line(a:Vector3,b:Vector3,own:bool):
	if Lib.dark or a.distance_squared_to(b)<0.01: return
	var m := Make.new()
	m.color = Color("ffeb86" if own else "ff3c14")
	m.tube("glow",a,b,0.013 if own else 0.036,5)
	var tracer := m.node()
	tracer.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(tracer)
	streaks.append([tracer,0.06 if own else 0.15])

func fade(dt):
	for i in range(streaks.size()-1,-1,-1):
		streaks[i][1] -= dt
		if streaks[i][1]<=0:
			streaks[i][0].queue_free()
			streaks.remove_at(i)

