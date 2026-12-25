extends "res://yard/game.gd"

const Garden = preload("res://play/five_bridges/garden.gd")
const Marks = preload("res://kit/marks.gd")
const Art = preload("res://play/five_bridges/art.gd")
const Hud = preload("res://play/five_bridges/hud.gd")
const TYPES = ["Brawn","Zip","Cinder","All"]
const TINT = [Color("49ccff"),Color("ffdf48"),Color("ff5848"),Color("fff6ce")]
const HAVEN = 5.25
const REACH = 6.4
const SPEED = 4.55

class Folk extends Node3D:
	var p: Vector2
	var zone := 0
	var kind := 0
	var offset: Vector2
	var job: Node3D
	var walking := false
	var yaw := 0.0
	var display_yaw := 0.0
	var stagger := 0.0
	var pace := 0.0
	var busy := false
	var strength := 1
	var bruises := 0
	var serial := 0
	var previous: Vector3

class Site extends Node3D:
	var kind: String
	var title: String
	var p: Vector2
	var start: Vector2
	var zone: int
	var birth: int
	var link := -1
	var total := 1.0
	var work := 0.0
	var crew := []
	var power := 0
	var goal := 0
	var done := false
	var enemy := false
	var boss := false
	var mode := "sleep"
	var clock := 0.0
	var heading := Vector2.UP
	var aim: Vector2
	var slam := false
	var rage := false
	var attack := 0
	var hit := 0.0
	var lift := 0.0
	var sent := false
	var stones := []
	var landed := 0
	var blocked_by: Site
	var room := 40
	var reach := 1.4
	var ready_at := 0.0
	var art: Node3D
	var previous: Vector3
	var road := ""
	var hauling := false
	var placed := 0
	var anim := 0.0

class Captain extends Node3D:
	var velocity := Vector3.ZERO

var land: Garden
var hero := Captain.new()
var camp := Node3D.new()
var camera := Camera3D.new()
var p: Vector2
var zone := 0
var speed := Vector2.ZERO
var yaw := 0.0
var zoom := 0.22
var face := Vector2.UP
var aim := Vector2.ZERO
var aiming := false
var target: Site
var chosen := 3
var cooldown := 0.0
var dash := 0.0
var dash_cool := 0.0
var flash := 0.0
var swing := 0.0
var whistle := 0.0
var knock := Vector2.ZERO
var stun := 0.0
var order := 0.0
var map := false
var crew: Array[Folk] = []
var serial := 0
var sites: Array[Site] = []
var crops: Array[Site] = []
var bridges: Array[Site] = []
var mounds: Array[Site] = []
var bugs: Array[Site] = []
var bell: Site
var king: Site
var gate: Site
var pins := 0
var built := 0
var sleep := 0.0
var brood := 0
var day := 1
var season := 6
var duration := 120.0
var left := 0.0
var elapsed := 0.0
var tick := 0
var turn_home := false
var lost := 0
var ended := false
var won := false
var banner := ""
var note_time := 0.0
var objective: Site
var side := 0
var art
var home: Vector2
var normal: Vector2
var season_hue := 0

func about() -> Dictionary:
	return {"title":"Dewbell • Five Bridges", "minutes":8, "steer":"camera","skills":[1,2,4,5,6,7,8,9,10],
	"buttons":{"x":"Send all to the marked job","a":"Send up to five","b":"Whistle everyone back","zr":"Staff strike","r":"Dash through danger","y":"Change crew type","zl":"Hold to point with right stick","l":"Hold for garden map","start":"Sleep inside the home ring"},
	"manual":"Bring the lost bell back to the mushroom nursery. Move with the left stick. Turn and zoom with the right, or hold ZL to point. X sends a whole crew to the highlighted job, A sends five. Y chooses their kind. B whistles everyone back, dropping any load. Blue Brawn lift double, yellow Zips move fast, red Cinders alone can clear fires. Fruit carried home hatches more, up to 40. Repair four crossings in either order and dig up both pins. Dig the gate for the last bridge. Dodge red warnings with R, strike with ZR or send help. Defeat the horned king and lift the bell together. Keep carriers safe on the way home. Hold L for a map. All outside the gold nursery ring at sundown are eaten. Hold Start to rest at home. Lose three captains or run out of days and the garden falls silent."}

func build(r:RandomNumberGenerator):
	Lib.style = "toon"
	land = Garden.new(r)
	home = land.hub[0]
	normal = home.direction_to(land.hub[3])
	p = home-normal*1.7
	face = normal
	yaw = atan2(-face.x,-face.y)
	duration = roundf(132-37*Yard.hard)
	left = duration
	season = 6 if Yard.hard < 0.6 else 5
	add_child(hero)
	add_child(camera)
	add_child(camp)
	hero.position = land.at(p,0)
	camp.position = land.at(home,0)
	Yard.me = hero
	Yard.tall = 1.45
	Yard.thing(camp,"nursery",{"good":true,"size":Vector3(5,2,5)})
	land.roads()
	var lateral := normal.orthogonal()
	var bank_side := lateral
	season_hue=r.randi_range(0,3)
	var h := r.randi_range(0,1)
	if bank_side.dot(land.bridges[h].dir)<0: bank_side=-bank_side
	land.rocks[0].append([home+normal*2.3+bank_side*3.64,1.55])
	var fire := r.randi_range(0,1)
	side = h
	for i in 5:
		var e: Dictionary = land.bridges[i]
		var kind := ("tree" if i == h else "stone") if i<2 else ("fire" if i == 2+fire else ("stone" if r.randf()<0.63 else "tree"))
		if i==4: kind = "gate"
		var pos: Vector2 = e.u-e.dir*(4.2 if kind=="stone" else 0.55)
		var title: String = {"tree":"Fell the elder","stone":"Haul bridge stones","fire":"Clear hot coals","gate":"Dig out the gate"}[kind]
		var job := site(kind,title,pos,e.a)
		job.link = i
		job.total = {"tree":109,"stone":92,"fire":48,"gate":230}[kind]*(1.0+Yard.hard*0.4)
		if kind=="tree": e.wide = 1.0
		bridges.append(job)
		if i == 4: gate = job
		if kind == "stone": quarry(job,e)
	for i in 2:
		var z := i+1
		var out := lateral*(1 if i == 0 else -1)
		var at := land.hub[z]+out.rotated(r.randf_range(-0.8,0.8))*r.randf_range(4.4,6.9)
		var mound := site("pin","Dig the "+("sun" if i==0 else "moon")+" pin",at,z)
		mound.total = 112+50*Yard.hard
		mounds.append(mound)
		mound.blocked_by = beast("beetle",at-out*3.6+normal*r.randf_range(-1,1),z)
		food(land.hub[z]-out*5.7,z)
		if r.randf() < 0.26+0.46*Yard.hard:
			beast("crab",land.hub[z]-out*5.6-normal*2,z)
	food(home+normal*3.8-bank_side*3.5,0)
	food(home-normal*6.5+lateral*r.randf_range(-4,4),0)
	var off := lateral*(6.2 if r.randf()<0.5 else -6.2)
	food(land.hub[3]+off,3)
	beast("crab",land.hub[3]+off*0.63,3)
	var final_dir: Vector2 = land.bridges[4].dir
	bell = site("bell","Carry the bell",land.hub[4]+final_dir.rotated(r.randf_range(-0.9,0.9))*5.9,4)
	bell.goal = 18+roundi(Yard.hard*10)
	king = beast("king",land.hub[4]-final_dir*1.6,4)
	bell.blocked_by = king
	hatch(12)
	for f in crew:
		f.p=land.confine(p+f.offset,0)
		f.position=land.at(f.p,0)
		f.previous=f.position
	update_view()
	if not Lib.dark:
		art = Art.new()
		add_child(art)
		art.setup(self,r)
		var hud = Hud.new()
		hud.g = self
		add_child(hud)
	think()

func site(kind:String,title:String,where:Vector2,z:int) -> Site:
	var s := Site.new()
	s.kind = kind
	s.title = title
	s.p = where
	s.start = where
	s.zone = z
	s.birth = z
	s.enemy = kind in ["beetle","king","crab"]
	s.position = land.at(where,z)
	s.previous = s.position
	s.road = kind+str(sites.size())
	add_child(s)
	sites.append(s)
	Yard.thing(s,kind,{"hurts":s.enemy or kind=="fire","good":not s.enemy,"use":true,"size":Vector3(2,1.6,2)})
	if kind in ["food","bell","pin","crab","beetle","stone"]:
		Yard.spot(s.road,s.position,2.0)
		Yard.road("garden%d"%z,s.road)
		for e in land.exits[z]:
			Yard.road(s.road,("near" if z==e.a else "far")+str(e.id))
	return s

func food(where:Vector2,z:int):
	var s := site("food","Gather fruit",where,z)
	s.goal = 3
	s.room = 5
	crops.append(s)

func beast(kind:String,where:Vector2,z:int) -> Site:
	var s := site(kind,{"king":"Defeat Crownjaw","crab":"Fight the crab","beetle":"Fight the beetle"}[kind],where,z)
	s.boss = kind == "king"
	s.reach = 2.2 if s.boss else 1.42
	s.total = (370 if s.boss else (105 if kind=="crab" else 148))*(0.92+Yard.hard*0.7)
	bugs.append(s)
	return s

func quarry(s:Site,e:Dictionary):
	for i in 3:
		var stone := RigidBody3D.new()
		stone.mass = 6.0
		stone.linear_damp_mode=RigidBody3D.DAMP_MODE_REPLACE
		stone.linear_damp=0
		stone.freeze = true
		stone.collision_layer = 8
		stone.collision_mask = 1
		stone.lock_rotation = true
		var c := CollisionShape3D.new()
		var shape := BoxShape3D.new()
		shape.size = Vector3(2.5,0.62,1.2)
		c.shape = shape
		stone.add_child(c)
		stone.position = s.position+Vector3.UP*(0.32+0.64*i)
		stone.rotation.y = atan2(-e.dir.x,-e.dir.y)
		add_child(stone)
		s.stones.push_front(stone)
		Yard.thing(stone,"millstone",{"use":true})
		var base := StaticBody3D.new()
		var foot := CollisionShape3D.new()
		foot.shape = shape
		base.add_child(foot)
		base.position = socket(e,i)-Vector3.UP*0.62
		base.rotation.y = stone.rotation.y
		add_child(base)

func socket(e:Dictionary,i:int) -> Vector3:
	return land.at(e.u.lerp(e.v,(i+0.5)/3.0),5+e.id)-Vector3.UP*0.31

func hatch(n:int):
	for i in mini(40-crew.size(),n):
		var f := Folk.new()
		f.serial = serial
		f.kind = serial%3
		f.strength = 2 if f.kind == 0 else 1
		f.pace = [5.35,7.65,5.85][f.kind]
		serial += 1
		f.p = land.confine(home+Vector2.from_angle(serial*2.4)*(1.0+0.21*(serial%10)),0)
		add_child(f)
		f.position = land.at(f.p,0)
		f.previous = f.position
		Yard.thing(f,TYPES[f.kind],{"good":true,"size":Vector3(0.6,0.8,0.6)})
		crew.append(f)
		if art: art.sprout(f)
	formation()

func formation():
	for i in crew.size():
		crew[i].offset = Vector2.from_angle(i*2.4)*sqrt(i+3)*0.63

func say(text:String,t:=2.1):
	banner = text
	note_time = t

func fx(pos:Vector3,kind:String,color:Color,size:=1.0):
	if art: Marks.burst(self,pos,kind,size,color)

func sound(key:String):
	if art: art.sound(key)

func clear(s:Site):
	for f in s.crew: f.job = null
	s.crew.clear()
	s.power = 0

func call_back():
	whistle = 0.72
	chosen = 3
	for s in sites:
		if s.crew:
			clear(s)
			Yard.did("command")
	sound("whistle")

func locked(s:Site) -> bool:
	if s==gate: return built<4 or pins<2
	return s.blocked_by != null and not s.blocked_by.done

func selectable(s:Site) -> bool:
	if s.done or s.crew.size()>=s.room or locked(s): return false
	if s.zone!=zone and s.zone<5:
		if zone<5: return false
		if s.zone not in [land.bridges[zone-5].a,land.bridges[zone-5].b]: return false
	if s.kind=="food" and ((s.crew and s.power>=s.goal) or (crew.size()==40 and Yard.health>=0.999 and not s.sent)): return false
	return p.distance_squared_to(s.p) <= (9.6 if aiming else REACH)**2

func point() -> Site:
	var found: Site
	var best := INF
	for s in sites:
		if not selectable(s): continue
		var d := aim.distance_to(s.p)
		if not aiming and s.crew and s.crew.size()>=crew.size(): continue
		if not aiming and s.enemy: d -= 2.2
		if not aiming and s==objective: d-=1.4
		if not aiming and s.crew and s.power >= s.goal: d += 2.5
		if d < best:
			found = s
			best = d
	return found

func send(s:Site,n:int):
	if not s: return
	if crew.is_empty():
		say("Rest at home for a new brood")
		return
	if s.crew.size()==crew.size(): return
	var assigned := 0
	var filter := chosen
	if s.kind=="fire": filter=2
	for f in crew:
		if f.job or (filter<3 and f.kind!=filter): continue
		s.crew.append(f)
		f.job = s
		assigned += 1
		if assigned==n or s.crew.size()>=s.room: break
	if assigned:
		Yard.did("command")
		if filter!=3: Yard.did("sort")
		if s.link in [0,1] and not s.sent and built==0: Yard.did("choose the way")
		order = 0.38
		chosen = 3
		sound("order")
		if s.link in [0,1] and not s.sent: side=s.link
		if s.link>=0: s.sent=true
		if s.kind=="fire": say("Cinders on the coals",1.2)
	else:
		say("B   Whistle for help",1.0)

func _physics_process(dt:float):
	if ended: return
	tick += 1
	left -= dt
	if left<30 and left+dt>=30: sound("sunset")
	elapsed += dt
	cooldown = maxf(0,cooldown-dt)
	dash_cool = maxf(0,dash_cool-dt)
	dash = maxf(0,dash-dt)
	swing = maxf(0,swing-dt)
	order = maxf(0,order-dt)
	flash = maxf(0,flash-dt)
	stun = maxf(0,stun-dt)
	whistle = maxf(0,whistle-dt)
	note_time -= dt
	controls(dt)
	for s in bridges:
		if s.placed<s.landed:
			var body:RigidBody3D=s.stones[s.placed]
			var goal:=socket(land.bridges[s.link],s.placed)
			if body.position.y<goal.y+.13 and body.linear_velocity.y<=.01:
				body.linear_velocity=(goal-body.position)*14.0
				if body.position.distance_to(goal)<.08:
					body.freeze=true
					body.position=goal
					fx(goal+Vector3.UP*.3,"splash",Color("c4ffff"))
					sound("hit")
					Yard.did("put down")
					s.placed+=1
	if tick%5==0:
		var step := dt*5.0
		for s in sites:
			if s.crew: s.power = 0
		for f in crew: run_to(f,step)
		for s in sites:
			if s.done:
				if s.kind=="food" and elapsed>=s.ready_at:
					s.done = false
					s.visible = true
					s.p = s.start
					s.position = land.at(s.p,s.zone)
				continue
			if s.crew: work(s,step)
			elif s.placed==3 and s.work>=s.total: complete(s)
			elif s.lift>0.0: s.lift = maxf(0.0,s.lift-step*2.0)
			if s.enemy and not s.done: hunt(s,step)
		if at_home() and Yard.health < 0.999 and tick%30==0:
			Yard.heal(0.085,"rest at home")
		think()
	sleep = sleep+dt if at_home() and Input.is_action_pressed("start") else 0.0
	if left<=0 or sleep>1.2: sunset()
	if hero.position.y < -8 or Yard.health<=0: die("Lost in the garden")
	if bell.done and at_home() and not ended:
		Yard.did("come back with it")
		Yard.gain(0.18,"Rang the bell at home")
		finish(true)
	update_view()

func at_home() -> bool:
	return p.distance_squared_to(home)<=HAVEN*HAVEN

func controls(dt:float):
	var look := Input.get_vector("look_left","look_right","look_up","look_down")
	var stick := Input.get_vector("left","right","forward","back")
	map = Input.is_action_pressed("l")
	aiming = Input.is_action_pressed("zl")
	if not aiming:
		yaw -= look.x*dt*2.5
		zoom = clampf(zoom-look.y*dt*0.72,0.0,1.0)
	var move := stick.rotated(-yaw)
	if Input.is_action_just_pressed("r") and dash_cool<=0 and stun<=0:
		dash = 0.3
		dash_cool = 1.55
		speed = (face if move.length()<0.1 else move.normalized())*10.8
		Yard.did("roll")
		sound("dash")
	elif dash<=0:
		var want := move*SPEED if stun<=0 else Vector2.ZERO
		if speed.dot(want)<-15.0: Yard.did("skid")
		speed = speed.move_toward(want,dt*(23 if want.length()>0.3 else 30))
	if speed.length()>0.5: face = speed.normalized()
	knock = knock.move_toward(Vector2.ZERO,dt*25)
	var prev := p
	var next := p+(speed+knock)*dt
	var region := land.enter(next,zone)
	if zone!=region and region>=5: Yard.did("narrow way")
	zone = region
	p = land.confine(next,zone)
	for s in land.exits[zone] if zone<5 else []:
		if s.open or zone!=s.a: continue
		var site_here:=bridges[s.id]
		var rad:float={"stone":1.86,"fire":1.53,"tree":0.97,"gate":1.65}[site_here.kind]
		var delta:=p-site_here.start
		if delta.length_squared()<rad*rad:
			p=land.confine(site_here.start+delta.normalized()*rad,zone)
		if site_here.kind=="fire" and delta.length_squared()<3.6 and dash<=0.0:
			hurt(0.09,"Scorched by coals")
	for s in sites:
		if s.done or s.zone!=zone or s.p.distance_squared_to(p)>4.5: continue
		var gap:float=0.
		match s.kind:
			"king","crab","beetle": gap=s.reach*.88
			"pin": gap=1.45
			"bell": gap=1.25
			"food": gap=0.79
		if s.p.distance_squared_to(p)<gap*gap:
			p=land.confine(s.p+s.p.direction_to(p)*gap,zone)
	hero.velocity = Vector3(p.x-prev.x,0,p.y-prev.y)/dt
	hero.position = land.at(p,zone)
	aim = p+look.rotated(-yaw)*9.3 if aiming else p
	if aiming and look.length()>0.1: face=look.rotated(-yaw).normalized()
	hero.rotation.y = lerp_angle(hero.rotation.y,atan2(-face.x,-face.y),minf(1,dt*15))
	target = point()
	if Input.is_action_just_pressed("l"): Yard.did("map")
	if Input.is_action_just_pressed("y"): chosen=(chosen+1)%4
	if Input.is_action_just_pressed("b"): call_back()
	elif Input.is_action_just_pressed("x"): send(target,40)
	elif Input.is_action_just_pressed("a"): send(target,5)
	if Input.is_action_pressed("zr") and cooldown<=0.0 and stun<=0:
		cooldown = 0.58
		swing = 0.36
		sound("dash")
		for s in bugs:
			if not s.done and p.distance_to(s.p)<s.reach+1.5:
				face = p.direction_to(s.p)
				damage(s,5.5)

func update_view():
	var d := Vector2.UP.rotated(-yaw)
	var back := 8.65+4.7*zoom
	var focus := hero.position+Vector3(d.x*2.2,0.45,d.y*2.2)
	camera.position = focus+Vector3(-d.x*back,7.5+8.0*zoom,-d.y*back)
	camera.look_at(focus,Vector3.UP)
	camera.fov = 47
	camera.far = 56

func run_to(f:Folk,dt:float):
	var s: Site = f.job
	var end := zone
	var q := p
	var radius := 0.0
	var dest := p
	f.busy = false
	f.stagger = maxf(0,f.stagger-dt)
	if s:
		q = s.p
		end = s.zone
		radius = s.reach+0.12 if s.enemy else (0.82 if s.kind=="food" else 1.12)
		if s.kind=="bell": radius=1.17
		if s.kind=="stone": radius=1.6
		var spread:=f.offset.length()
		dest = q+f.offset.normalized()*(radius-0.39+spread*0.44)
		if s.kind=="stone":
			dest=q+f.offset.normalized()*(0.47+spread*.4)
			if s.landed<2 and s.p.distance_to(s.start)<1.45: dest=q+f.offset.normalized()*(1.3+spread*.38)
	else:
		dest += f.offset - face*(minf(1.85,speed.length()*0.34)) if not at_home() else f.offset
	if end>=5:
		var e: Dictionary = land.bridges[end-5]
		var w: Vector2 = e.dir.orthogonal()
		dest = q+w*clampf(f.offset.x*0.6,-0.9,0.9)+e.dir*(dest-q).dot(e.dir)
	if f.zone!=end: dest = land.toward(f.p,f.zone,q,end)
	else: dest = land.confine(dest,end)
	var diff := dest-f.p
	f.walking = diff.length_squared()>0.022 and f.stagger<=0
	f.previous = f.position
	if f.walking:
		var next := f.p+diff.limit_length(dt*f.pace)
		f.zone = land.enter(next,f.zone)
		f.p = land.confine(next,f.zone)
		f.yaw = atan2(-diff.x,-diff.y)
		f.position = land.at(f.p,f.zone)
	if s and f.p.distance_squared_to(q)<(radius+1.64)**2 and f.stagger<=0:
		f.busy = true
		s.power += f.strength
		f.yaw = atan2(f.p.x-q.x,f.p.y-q.y)

func work(s:Site,dt:float):
	if s.power == 0: return
	if s.enemy:
		damage(s,dt*s.power*(1.45 if s.mode=="rest" else 1.0))
		return
	if s.kind in ["food","bell"]:
		if s.power>=s.goal:
			if not s.sent:
				Yard.did("carry")
				s.sent = true
			var v := (2.7 if s.kind=="food" else 1.65) + minf(1.2,(s.power-s.goal)*0.1)
			var dest := land.toward(s.p,s.zone,home,0)
			s.previous=s.position
			s.lift = move_toward(s.lift,0.74,dt*2.2)
			var next := s.p.move_toward(dest,v*dt)
			s.zone = land.enter(next,s.zone)
			s.p = land.confine(next,s.zone)
			s.position = land.at(s.p,s.zone)
			if s.p.distance_squared_to(home)<1.6:
				Yard.did("put down")
				complete(s)
		return
	var old := s.work
	s.work += dt*pow(float(s.power),0.80)*(1.25 if s.p.distance_to(p)<4.5 else 1.0)
	if s.kind=="stone" and s.landed<3 and s.work*3./s.total>=s.landed:
		var i:=s.landed
		var body: RigidBody3D=s.stones[i]
		var f:=clampf(s.work*3./s.total-i,0,1.)
		var e:Dictionary=land.bridges[s.link]
		if not s.hauling:
			s.hauling=true
			Yard.did("carry")
		var u:=smoothstep(.04,.63,f)
		s.p=s.start.lerp(e.u-e.dir*.58,u)
		s.position=land.at(s.p,s.zone)
		body.position=s.position+Vector3.UP*(lerpf(1.6-i*.64,1.19,smoothstep(0,.21,f))+.16*sin(f*PI))
		if f>=.66:
			var end:=socket(e,i)
			var delta:=end-body.position
			var flight:=.42+delta.length()*.025
			body.freeze=false
			body.linear_velocity=delta/flight+Vector3.UP*(.5*24.*(flight-1./60.))
			s.hauling=false
			s.landed+=1
			Yard.did("throw")
			fx(body.position,"dust",Color("fff7b2"))
			sound("hit")
	elif s.kind=="stone" and s.landed<3 and s.work*3.0/s.total>s.landed-0.14:
		s.p=s.start
		s.position=land.at(s.p,s.zone)
	elif int(old/4)!=int(s.work/4):
		fx(s.position+Vector3.UP*0.6,"leaves" if s.kind=="tree" else "dust",Color("ffdd94"),0.65)
	if s.work>=s.total:
		if s.kind=="stone" and s.placed<3:
			s.work=s.total
			return
		complete(s)

func complete(s:Site):
	clear(s)
	s.done = true
	fx(s.position+Vector3.UP*0.85,"stars",Color("ffde55"),1.6)
	sound("complete")
	if s.link>=0:
		land.bridges[s.link].open = true
		land.paths()
		built+=1
		match s.kind:
			"tree":
				Yard.did("cut")
				Yard.did("topple")
			"fire": Yard.did("tool on obstacle")
			"gate":
				Yard.did("unlock")
				Yard.did("dig")
				Yard.did("open")
			"stone": Yard.did("craft")
		Yard.gain(0.12 if s==gate else 0.08,"Opened bridge "+str(built))
		say("Crossing open   %d / 5"%built)
		if built==4: Yard.did("short cut")
		
	elif s.kind == "pin":
		pins+=1
		Yard.did("dig")
		Yard.gain(0.08,s.title)
		say("Sun pin found" if s==mounds[0] else "Moon pin found")
	elif s.kind == "food":
		s.visible=false
		brood+=1
		s.sent=false
		s.ready_at=elapsed+52
		s.zone = s.birth
		s.lift=0.0
		var n := mini(40-crew.size(),9)
		hatch(n)
		Yard.did("prepare")
		Yard.treat("Fed the nursery")
		if n: say("+%d   New hatchlings"%n)
		else:
			Yard.heal(.16,"Shared fruit")
			say("Brood full   •   Shared fruit")
	elif s==bell:
		say("Ring the bell at home!")
	elif s.enemy:
		Yard.did("down a foe")
		if s.kind=="crab":
			Yard.treat("Cleared the orchard")
			Yard.heal(0.32,"crab nectar")
			say("Nectar   + health")
		else:
			Yard.gain(0.14 if s.boss else 0.04,s.title)
			say("Crownjaw fell!" if s.boss else "Beetle down!")
		if not art: s.visible=false
	if art: art.complete(s)

func damage(s:Site,how:float):
	if s.hit<=0:
		Yard.did("hit")
		s.hit = 0.36
		if art: art.flash_bug(s)
		fx(s.position+Vector3.UP*s.reach*0.76,"sparks",Color("ffdf91"),1.1)
		sound("hit")
	s.work += how
	if s.boss and not s.rage and s.work>=s.total*0.5:
		s.rage=true
		Yard.did("boss phase")
		say("Crownjaw   •   Fury!")
		sound("alarm")
	if s.work>=s.total: complete(s)

func hunt(s:Site,dt:float):
	s.clock -= dt
	s.hit = maxf(0,s.hit-dt)
	var dist := s.p.distance_to(p)
	var old := s.p
	var alert := (8.5 if s.boss else 5.3)+Yard.hard*1.45
	var target_pos := p
	var victim := dist<alert and zone==s.zone
	if not victim:
		for f in crew:
			if f.zone==s.zone and f.p.distance_squared_to(s.p)<alert*alert*0.62:
				target_pos = f.p
				victim = true
				break
	var rate := (2.5 if s.boss else 2.0)+Yard.hard*1.65
	if s.rage: rate *= 1.32
	match s.mode:
		"sleep":
			if victim or s.power>0:
				s.mode="wake"
				s.clock=0.82-Yard.hard*0.35
				Yard.did("chased")
				sound("alarm")
		"wake","rest":
			if s.clock<=0: s.mode="chase"
		"chase":
			if not victim and s.power==0:
				s.mode="search"
				s.clock=2
			else:
				s.heading = s.p.direction_to(target_pos)
				if s.heading.length_squared()<0.1: s.heading=Vector2.UP
				if s.p.distance_to(target_pos) < s.reach+1.65 or (s.power>0 and s.p.distance_to(target_pos)>alert):
					s.mode="wind"
					s.slam = s.attack%2==1 or s.kind=="crab"
					s.attack+=1
					s.clock=(1.36-0.62*Yard.hard)*(0.8 if s.rage else 1.0)
					s.aim = s.p+s.heading*(6.2 if s.boss else 4.4)
					sound("wind")
				else: s.p = s.p.move_toward(target_pos,rate*dt)
		"search":
			if victim: s.mode="chase"
			elif s.clock<0:
				s.p = s.p.move_toward(s.start,dt*rate)
				if s.p.distance_to(s.start)<0.15:
					s.mode="sleep"
					Yard.did("shake off")
			else: s.heading=s.heading.rotated(dt*2)
		"wind":
			if s.clock<=0:
				s.mode="rush"
				s.clock=0.38
				if s.slam: s.clock=0
		"rush":
			if not s.slam: s.p=s.p.move_toward(s.aim,dt*(16.5 if s.boss else 12.0))
			s.p = land.confine(s.p,s.zone)
			var radius := s.reach+(1.98 if s.slam else 0.5)
			if p.distance_to(s.p)<radius:
				if dash>0: Yard.did("dodge a strike")
				elif flash<=0.0:
					knock = s.p.direction_to(p)*10.0
					stun = 0.24
					Yard.did("knocked back")
					hurt((0.26 if s.boss else 0.17)+0.15*Yard.hard,"Struck by "+s.kind)
			var count := 0
			for i in range(crew.size()-1,-1,-1):
				var f := crew[i]
				if f.stagger>0 or f.p.distance_to(s.p)>radius: continue
				if s.rage and s.slam and f.kind==2: continue
				f.stagger=0.67
				if count<1+int(s.boss):
					f.bruises+=1
					if f.bruises>=2+(1 if f.kind==0 else 0): eat(f)
				count+=1
			if s.clock<=0 or s.p.distance_to(s.aim)<0.1:
				s.mode="rest"
				s.clock=(1.68-Yard.hard*0.7)*(0.66 if s.rage else 1.0)
				fx(s.position,"dust",Color("ffc580"),2)
				sound("crash")
	s.previous=s.position
	if s.p!=old:
		s.p=land.confine(s.p,s.zone)
		s.position=land.at(s.p,s.zone)

func eat(f:Folk):
	if f.job: f.job.crew.erase(f)
	fx(f.position,"magic",TINT[f.kind])
	Yard.forget(f)
	crew.erase(f)
	f.queue_free()

func hurt(amount:float,why:String):
	if flash>0: return
	flash=1.2
	Yard.hurt(amount,why)
	fx(hero.position+Vector3.UP,"sparks",Color("ff562c"))
	sound("hurt")

func die(why:String):
	Yard.died(why)
	if Yard.deaths>=3: finish(false)
	else:
		call_back()
		p=home
		zone=0
		speed=Vector2.ZERO
		hero.position=land.at(p,zone)
		flash=1.5
		say("Captain lost   •   %d left"%(3-Yard.deaths))

func sunset():
	var safe := at_home()
	lost=0
	for i in range(crew.size()-1,-1,-1):
		var f := crew[i]
		if f.p.distance_to(home)>HAVEN:
			eat(f)
			lost+=1
		else: f.bruises=0
	for s in sites: clear(s)
	Yard.did("night falls")
	if not safe:
		Yard.hurt(Yard.health,"Out after dark")
		die("Eaten after dark")
	else:
		Yard.did("in time")
		Yard.heal(1.0,"A good night")
	if ended: return
	if day>=season:
		finish(false)
		return
	day+=1
	sleep=-1.0
	left=duration
	turn_home=false
	hatch(maxi(0,9-crew.size()))
	var cinders := 0
	for f in crew: cinders+=int(f.kind==2)
	if cinders==0: hatch(3)
	formation()
	say("Dawn   •   %d lost at dusk"%lost if lost else "Dawn   •   Everyone safe!",3.3)
	sound("complete")

func finish(win:bool):
	ended=true
	won=win
	sound("won" if win else "hurt")
	Yard.over(win,"Dewbell rings" if win else "The garden falls silent")

func think():
	var time_home := land.distance_home(p,zone)/SPEED*1.16+5.0
	if left<time_home and day<season and not bell.done:
		turn_home = true
	if not crew: turn_home=true
	if bell.done: turn_home=false
	if turn_home or bell.done:
		objective=null
		return
	var strength := 0
	var red := 0
	for f in crew:
		strength+=f.strength
		red+=int(f.kind==2)
	var fruit_needed := (brood<2 or strength<bell.goal+4 or red==0) and crew.size()<38
	if fruit_needed:
		for i in [2,3,0,1,4]:
			var s := crops[i]
			if not s.done and is_finite(land.cost[s.zone][0]) and (s.crew.is_empty() or s.power<s.goal):
				objective=s
				return
	for i in [side,1-side]:
		if not bridges[i].done:
			objective=bridges[i]
			return
		if not mounds[i].blocked_by.done:
			objective=mounds[i].blocked_by
			return
		if not mounds[i].done:
			objective=mounds[i]
			return
		if not bridges[i+2].done:
			objective=bridges[i+2]
			return
	if not gate.done: objective=gate
	elif not king.done: objective=king
	else: objective=bell

func wants() -> Array:
	if ended: return []
	if not objective:
		var w := {"at":camp,"what":"Bring everyone home","verb":"return","radius":1.4}
		if turn_home and at_home() and not bell.done and left>2.0:
			var ready:=true
			for f in crew:
				if f.p.distance_to(home)>HAVEN: ready=false
			if not ready and whistle<=0: w.press="b"
		return [w]
	var s:=objective
	var goal := {"what":s.title+str(sites.find(s)),"verb":"command","at":s,"radius":3.3}
	var lifters := 0
	if s==bell:
		for f in s.crew: lifters+=f.strength
	if s==bell and s.sent and lifters>=s.goal:
		goal.verb="escort"
		goal.far=func(): return maxf(0,hero.position.distance_to(s.position)-3.5)+land.distance_home(s.p,s.zone)
		return [goal]
	var can_send := false
	var workers := 0
	for f in crew:
		if (s.kind!="fire" or f.kind==2) and not f.job:
			workers+=f.strength
			if chosen in [3,f.kind] or s.kind=="fire": can_send=true
	if target==s and s.crew.size()<s.room and can_send:
		goal.press="x"
	elif (s.crew.is_empty() or (s==bell and lifters<s.goal)) and workers==0 and not s.enemy:
		goal.press="b"
	if s.enemy and p.distance_to(s.p)<s.reach+1.3 and s.crew: goal.press="zr"
	if s.kind in ["food","bell"]:
		var need:=maxf(0,s.goal-(lifters if s==bell else s.power))
		goal.far=func(): return maxf(0,hero.position.distance_to(s.position)-2.2)+land.distance_home(s.p,s.zone)+need
	else:
		goal.far=func(): return maxf(0,hero.position.distance_to(s.position)-(2.0 if s.enemy else 3.2))+0.46*(s.total-s.work)
	return [goal]
