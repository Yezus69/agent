extends RefCounted

const Marks = preload("res://kit/marks.gd")
var g
var men := []
var boss := {}
var target := {}
var tracer := 0.0
var shot_at := Vector3.ZERO

func _init(game) -> void:
	g = game

func add(c: Dictionary, title: String, rides: bool) -> void:
	var n := Node3D.new()
	(g.rear if g.pin_s == 0 else g).add_child(n)
	n.position = g.point(c.m,0,c.y)
	if rides:
		n.position.x = c.side*4.5
	var hp := 2 + int(g.h*2.6)
	if title == "Vale":
		hp = 11 + roundi(g.h*10)
	elif title=="Warden":
		hp += 2
	var l := {"node":n,"car":c,"name":title,"hp":hp,"full":hp,"state":"ride" if rides else "patrol","timer":0.0,"move":"idle","speed":Vector3.ZERO,"watch":0.0,"attack":"","phase":1,"seq":0,"side":c.side,"rides":rides,"mark":Vector3.ZERO,"recover":0.0,"last":0.0,"air":0.0,"wind":0.0,"flash":0.0,"saw":false}
	men.append(l)
	if title=="Vale":
		boss = l
	Yard.thing(n,title,{"hurts":true,"size":Vector3(0.85,1.9,0.85)})

func guarding() -> bool:
	for m in men:
		if m.name=="Warden" and m.hp>0:
			return true
	return false

func threat(job: Dictionary) -> Dictionary:
	if job.id=="Vale":
		return boss
	if target and target.hp>0 and target.node.global_position.distance_to(g.hero.position)<9:
		return target
	if job.id=="Seal" and g.world_s>job.car.a-1:
		for m in men:
			if m.name=="Warden" and m.hp>0:
				return m
	return {}

func want(m: Dictionary) -> Dictionary:
	return {"what":m.name+str(m.car.i),"at":m.node,"verb":"fight","far":func():return 4.0*m.hp + maxf(0,m.node.global_position.distance_to(g.hero.position)-1.1)}

func update(dt: float) -> void:
	tracer -= dt
	for m in men:
		var c: Dictionary = m.car
		var n: Node3D = m.node
		var p := n.global_position
		if m.state=="dead":
			if m.timer>0:
				m.timer -= dt
				if m.air>0:
					m.speed.y -= 13*dt
					n.position += m.speed*dt
				if m.timer<=0:
					n.visible = false
			continue
		if g.cut and c.a<g.pin_s:
			continue
		var ds: float = g.world_s-c.m
		if absf(ds)>24 and m.state!="ride":
			continue
		m.timer -= dt
		m.recover -= dt
		m.flash -= dt
		if m.state=="ride":
			if ds < -36:
				continue
			n.position = g.point(c.m+sin(g.time*2.2)*1.9,m.side*4.45,-0.36+0.075*sin(g.time*15))
			if ds > -11.7:
				m.state = "board"
				m.timer = 1.85
				m.mark = n.position
			continue
		if m.state=="board":
			var t: float = clampf(1-m.timer/1.85,0,1)
			var step: Vector3 = g.point(c.m-1.9,m.side*2.23,0.43)
			if t<0.54:
				n.position = m.mark.lerp(step,t/0.54)+Vector3.UP*sin(t*PI/0.54)*0.56
				m.move = "jump"
			else:
				n.position = step.lerp(g.point(c.m-2.3,m.side*0.75),(t-0.54)/0.46)+Vector3.UP*sin((t-0.54)*PI/0.46)*0.56
				m.move = "climb"
			n.rotation.y = m.side*PI/2
			if m.timer<=0:
				m.state = "patrol"
			continue
		var d: Vector3 = g.hero.position-p
		var dist := d.length()
		if dist<0.78 and g.stun<=0 and m.state not in ["board","ride","dead"] and absf(d.y)<0.3:
			var separate := Vector3(d.x,0,d.z).normalized() if absf(d.x)+absf(d.z)>0.001 else Vector3.BACK
			advance(m,-separate*minf(0.78-dist,dt*3.0))
		d.y = 0
		var dir := d.normalized()
		var active: bool = g.world_s>c.a-0.65 and g.world_s<c.b+0.65 and absf(g.hero.position.y-c.y)<2.1
		var chief: bool = m==boss
		if m.state=="hurt":
			m.move = "hit"
			m.speed = m.speed.move_toward(Vector3.ZERO,dt*15)
			advance(m,m.speed*dt)
			if m.timer<=0:
				m.state = "chase"
			continue
		if m.state=="wind":
			if m.timer>m.wind*0.5:
				m.mark = g.hero.position
			if m.timer<=0:
				m.state = "strike"
				m.timer = 0.38
				m.move = "throw" if m.attack=="LASSO" else ("heavy" if m.attack=="RUSH" else "attack1")
				m.last = 0.0
			continue
		if m.state=="strike":
			var md: Vector3 = m.mark-p
			md.y = 0
			if m.attack=="RUSH" and md.length()>0.5:
				advance(m,md.normalized()*dt*9.0)
			if not m.last and m.timer<0.23 and active:
				if m.attack=="LASSO":
					m.last = 1.0
					if m.mark.distance_to(g.hero.position)<1.62 and not g.crouch:
						g.rope = 1.7
						g.hurt(0.12+g.h*0.08,"Lasso",dir*-5.0)
					else:
						Yard.did("dodge a strike")
				elif dist < (2.55 if m.attack=="SWEEP" else 2.03):
					m.last = 1.0
					if (g.crouch and m.attack=="HOOK") or (m.attack=="SWEEP" and g.hero.position.y-p.y>0.54):
						Yard.did("dodge a strike")
					else:
						g.hurt((0.19 if chief else 0.1)+g.h*0.12,m.attack,dir*(5.1 if chief else 3.3))
			if m.timer<=0:
				m.state = "recover"
				m.timer = (1.0-g.h*0.53) if m.phase==1 else 0.57-g.h*0.24
			continue
		if m.state=="recover" and m.timer>0:
			m.move = "idle"
			continue
		if not active:
			m.state = "search" if m.watch>g.time else "patrol"
			var to: Vector3 = m.mark-p if m.state=="search" else g.point(c.m+sin(g.time*0.56+c.i)*3,0,c.y)-p
			to.y = 0
			m.move = "walk"
			if to.length()>0.06:
				advance(m,to.normalized()*dt)
				n.rotation.y = lerp_angle(n.rotation.y,atan2(-to.x,-to.z),dt*5)
			continue
		m.watch = g.time+2.4
		m.mark = g.hero.position
		m.state = "chase"
		target = m
		if not m.saw:
			Yard.did("chased")
			Marks.say(n,"!",2.18)
			m.saw = true
		n.rotation.y = lerp_angle(n.rotation.y,atan2(-d.x,-d.z),dt*12)
		var rope: bool = m.name=="Roper" and dist>2.25 and dist<7.5
		var rush: bool = chief and dist>2.2 and dist<5.8
		if (dist<1.58 or rope or rush) and m.recover<=0:
			m.seq += 1
			m.attack = "LASSO" if rope else ("RUSH" if rush else ("SWEEP" if chief and m.seq%2==0 else "HOOK"))
			m.state = "wind"
			m.move = "guard_idle" if m.attack=="HOOK" else "aim"
			m.wind = 0.87 - g.h*0.34 - 0.16*(m.phase-1)
			m.timer = m.wind
		else:
			m.move = "run"
			advance(m,dir*dt*(2.05+g.h*0.98) if dist>0.98 else -dir*dt*1.3)

func advance(m: Dictionary, delta: Vector3) -> void:
	var pos: Vector3 = m.node.position+delta
	var w := 0.69 if m.car.room or m.car.kind in ["Drovers","Timber"] else (1.52 if m==boss else 0.86)
	pos.x = clampf(pos.x,-w,w)
	pos.z = clampf(pos.z,1.0-m.car.b,-m.car.a-1.0)
	m.node.position = pos

func near(reach: float) -> Dictionary:
	var pick := {}
	for m in men:
		if m.hp<=0 or m.state=="ride":
			continue
		var dist: float = m.node.global_position.distance_to(g.hero.position)
		if dist<reach:
			pick = m
			reach = dist
	return pick

func turn_to(n: Node3D) -> void:
	var d: Vector3 = g.hero.position - n.global_position
	if d.length_squared()>0.001:
		g.hero.rotation.y = atan2(d.x,d.z)

func face_near() -> void:
	var m := near(2.3)
	if m:
		turn_to(m.node)

func shoot() -> void:
	var m := near(13)
	var aim: Vector3 = -g.cam.basis.z
	aim.y = 0
	aim = aim.normalized()
	shot_at = g.hero.position+Vector3.UP+aim*14
	if m:
		var d: Vector3 = m.node.global_position-g.hero.position
		if aim.dot(d.normalized())<0.38 and d.length()>2 or absf(d.y)>1.8:
			m = {}
		else:
			aim = d.normalized()
			turn_to(m.node)
			shot_at = m.node.global_position+Vector3.UP*1.1
	var muzzle: Vector3 = g.hero.position+Vector3.UP*1.08
	var ray := PhysicsRayQueryParameters3D.create(muzzle,shot_at,1)
	var hit: Dictionary = g.get_world_3d().direct_space_state.intersect_ray(ray)
	if hit:
		shot_at = hit.position
		m = {}
		Marks.burst(g,shot_at,"sparks")
	tracer = 0.14
	for n in g.passengers:
		var d: Vector3 = n.global_position-g.hero.position
		if d.dot(aim)>0 and d.dot(aim)<muzzle.distance_to(shot_at) and d.cross(aim).length()<0.68:
			g.lose("PASSENGER HIT")
			return
	if m:
		if m.move=="run":
			Yard.did("moving target")
		damage(m,3,false)

func grab() -> bool:
	var m := near(1.4)
	if m.is_empty() or m==boss or m.car.room or m.car.kind in ["Drovers","Timber"]:
		return false
	turn_to(m.node)
	Yard.did("throw")
	m.air = 1.0
	damage(m,m.hp,true)
	m.speed = Vector3(5.5 if m.node.position.x>0 else -5.5,4,-1.5)
	return true

func punch(chain: int) -> void:
	var m := near(1.87)
	if m:
		turn_to(m.node)
		if chain:
			Yard.did("combo")
		if chain==2:
			Yard.did("heavy strike")
		damage(m,2 if chain==2 else 1,false)

func missile(at: Vector3) -> bool:
	for m in men:
		if m.hp>0 and m.node.global_position.distance_to(at-Vector3.UP*0.8)<1.12:
			Yard.did("throw at")
			damage(m,3,true)
			return true
	return false

func damage(m: Dictionary, amount: int, strong: bool) -> void:
	if m.state=="board":
		m.node.position.y = m.car.y
		advance(m,Vector3.ZERO)
	var n: Node3D = m.node
	g.sound("hit",-5.0,1.25 if amount==1 else 0.86)
	Marks.flash(n)
	Marks.burst(g,n.global_position+Vector3.UP,"sparks")
	m.hp = maxi(0,m.hp-amount)
	m.flash = 0.16
	Yard.did("hit")
	g.shake = 0.12
	if m.hp<=0:
		Yard.did("down a foe")
		m.state = "dead"
		m.move = "die"
		m.timer = 1.75
		Yard.treat("outlaw")
		if m==boss:
			for j in g.jobs:
				if j.id=="Vale":
					g.complete(j)
			g.say("VALE DEFEATED")
		return
	if m==boss and m.hp*2<=m.full and m.phase==1:
		m.phase = 2
		Yard.did("boss phase")
		g.say("VALE   /   LAST STAND")
	if m!=boss and m.state!="wind" or strong:
		m.speed = (n.global_position-g.hero.position).normalized()*3.8
		m.speed.y = 0
		m.timer = 0.27
		m.state = "hurt"
		Yard.did("knocked back")

