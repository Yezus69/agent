extends "res://yard/game.gd"

const Book = preload("book.gd")
const Scene = preload("scene.gd")
const Hands = preload("hands.gd")
const WishPanel = preload("panel.gd")
var h = Hands.new()
var art
var hero: CharacterBody3D
var cam: Camera3D
var docks := []
var i := 0
var port: Dictionary
var body: Array
var job: Array
var signs := true
var stage := "job"
var working := false
var goal: Vector3
var face: Vector3
var subject: Vector3
var yaw := 0.0
var pitch := 0.46
var look_time := 0.0
var aim: Vector3
var time := 0.0
var timer := 0.0
var previous := {}
var casting := false
var pattern := ""
var show_pattern := 0.0
var capsule: CollisionShape3D
var blows := 0.0
var spawn: Vector3
var near := false
var last_dir := Vector3.FORWARD
var splashed := 0.0
var control := Vector2.ZERO
var held := {}
var press := ""
var other := false
var flawless := 0
var missed := false
var linger := 0.0
var pending := false

func itinerary(r: RandomNumberGenerator) -> Array:
	var jobs := []
	var tasks := mixed(Book.JOBS,r)
	var supplies := tasks.filter(func(row): return row.size()>5)
	var stations := tasks.filter(func(row): return row[3].contains("@"))
	var codes := tasks.filter(func(row): return row[4]=="code")
	var local := tasks.filter(func(row): return row.size()==5 and not row[3].contains("@") and row[4]!="code")
	var chapters := 8+roundi(Yard.hard*2)
	for n in chapters:
		var group := [supplies.pop_back(),codes.pop_back() if n in [1,5,8] else local.pop_back(),stations.pop_back() if (n+1)%3==0 else local.pop_back()]
		jobs.append_array(mixed(group,r))
	return jobs


func about() -> Dictionary:
	return {"title":"Wishwake","manual":Book.MANUAL,"buttons":Book.BUTTONS.duplicate(),"steer":"camera","skills":[1,2,3,4,5,7,8,9,10],"minutes":6}

func mixed(a: Array,r: RandomNumberGenerator) -> Array:
	var out := a.duplicate()
	for n in out.size():
		var k := r.randi_range(n,out.size()-1)
		var old = out[n]
		out[n] = out[k]
		out[k] = old
	return out

func build(r: RandomNumberGenerator):
	Lib.style = "toon"
	signs = r.randf() < 0.5
	var list := itinerary(r)
	var p := Vector3.ZERO
	var prev_style := -1
	var last_hero := -1
	var supplies := Book.JOBS.filter(func(row): return row.size()>5)
	for n in list.size():
		var s := 1 if r.randf() < 0.5 else -1
		var style := r.randi_range(0,6) if prev_style<0 else (prev_style+r.randi_range(1,6))%7
		prev_style = style
		last_hero = r.randi_range(0,Book.HEROES.size()-1) if last_hero<0 else (last_hero+r.randi_range(1,Book.HEROES.size()-1))%Book.HEROES.size()
		var site := p + Vector3(s*r.randf_range(2.75,3.5),0,r.randf_range(-1.55,0.1))
		var normal := Vector3(-s*r.randf_range(0.42,1.2),0,1).normalized()
		var store := p + Vector3(-s*3.75,0,3.1)
		var next := p+Vector3((1 if r.randf()<0.5 else -1)*r.randf_range(4.5,6.6),clampf(p.y+r.randf_range(-1.65,1.65),0,3.0)-p.y,-21)
		var data := {"n":n,"p":p,"side":s,"site":site,"normal":normal,"store":store,"other":p+Vector3(-s*3.7,0,-2.2),
			"task":list[n],"style":style,"keeper":last_hero,"next":next,"eyes":r.randf()<0.13,"dist":r.randf_range(3.8,5.4),
			"tilt":r.randf_range(0.34,0.62),"lag":r.randf_range(4.4,14),"corner":r.randi_range(0,3),"saying":r.randi()%2,
			"seed":r.randi(),"entry":p+Vector3(0,0,5.75),"exit":p+Vector3(0,0,-6)}
		if list[n].size()>5:
			data.spare = supplies[(supplies.find(list[n])+r.randi_range(1,supplies.size()-1))%supplies.size()][5]
			if data.seed%2:
				var first = data.store
				data.store = data.other
				data.other = first
		data.crab = n>1 and r.randf() < 0.17+Yard.hard*0.47
		if n > 0:
			var was: Dictionary = docks.back()
			data.entry.x = (was.p.x+p.x)/2
			was.exit.x = data.entry.x
		docks.append(data)
		p = next
	for a in docks:
		land(a)
	hero = CharacterBody3D.new()
	hero.collision_layer = 2
	hero.collision_mask = 1|8
	hero.floor_snap_length = 0.32
	hero.floor_constant_speed = true
	add_child(hero)
	var shape := CapsuleShape3D.new()
	shape.radius = 0.32
	shape.height = 1.25
	collider(hero,shape,Vector3.UP*0.625)
	capsule = hero.get_child(0)
	Yard.me = hero
	cam = Camera3D.new()
	cam.near = 0.055
	cam.far = 150
	add_child(cam)
	spawn = docks[0].entry
	hero.position = spawn+Vector3.UP*0.06
	if not Lib.dark:
		art = Scene.new()
		add_child(art)
		art.setup(self)
		var ui = WishPanel.new()
		ui.game = self
		add_child(ui)
	begin()
	camera(1.0,true)

func collider(parent, shape, pos: Vector3):
	var c := CollisionShape3D.new()
	c.shape = shape
	c.position = pos
	parent.add_child(c)

func box(at: Vector3, size: Vector3, angle:=0.0, slope:=0.0):
	var b := StaticBody3D.new()
	b.position = at
	b.rotation = Vector3(slope,angle,0)
	add_child(b)
	var sh := BoxShape3D.new()
	sh.size = size
	collider(b,sh,Vector3.ZERO)
	return b

func mark(at: Vector3, title: String, good: bool):
	var m := Node3D.new()
	m.position = at
	add_child(m)
	Yard.thing(m,title,{"use":true,"good":good,"size":Vector3(1.35,1.5,1.35)})
	return m

func land(a: Dictionary):
	box(a.p-Vector3.UP*0.46,Vector3(14,0.92,15))
	if a.n < docks.size()-1:
		var mid: Vector3 = (a.next+a.p)/2
		var dy: float = a.next.y-a.p.y
		var slope := atan2(dy,6)
		box(mid-Vector3.UP*0.15,Vector3(4.4,0.3,sqrt(36+dy*dy)+0.18),0,slope)
		for side in [-1,1]:
			box(mid+Vector3(side*2.15,0.38,0),Vector3(0.18,0.86,6.2),0,slope)
	a.node = mark(a.site,a.task[0],true)
	if a.task[2]!="plate":
		var kind: String = a.task[2]
		var height := (2.11 if kind in ["door","hatch","bolt"] else 1.24) if kind in Scene.Props.FLOOR else (0.79 if kind in Scene.Props.STAND else 0.97)
		if kind in ["leaves","dig"]:
			height = 0.15
		box(a.site+Vector3.UP*height*0.5,Vector3(1.6,height,1.06),atan2(a.normal.x,a.normal.z))
	for side in [-1,1]:
		for z in [-4.8,5.1]:
			box(a.p+Vector3(5.95*side,1.1,z),Vector3(1.6,2.2,1.55))
		box(a.p+Vector3(6.9*side,0.37,0),Vector3(0.25,0.8,15))
	for side in [-1,1]:
		if side==a.side or (not a.has("spare") and not a.task[3].contains("@")):
			box(a.p+Vector3(5.95*side,0.78,-0.74 if side==a.side else -1.8),Vector3(1.26,1.56,3.02))
		if side==a.side or not a.has("spare"):
			box(a.p+Vector3(5.91*side,0.5,2.41),Vector3(1.06,1.0,1.12))
	if a.crab:
		var c = mark(a.entry,"Snipper",false)
		Yard.things.back().hurts = true
		Yard.things.back().use = false
		a.snip = c
	if a.task[3].contains("@") or a.has("spare"):
		a.second = mark(a.other,a.task[0]+" second" if not a.has("spare") else a.spare,not a.has("spare"))
		if a.task[2]!="plate":
			box(a.other+Vector3.UP*0.44,Vector3(1.0,0.88,1.0))

	if a.task.size()>5:
		a.tool = mark(a.store,a.task[5],true)
		var parcel := RigidBody3D.new()
		parcel.mass = 0.68
		parcel.position = a.store + Vector3.UP*1.1
		parcel.collision_layer = 8
		parcel.collision_mask = 1
		parcel.freeze = true
		add_child(parcel)
		var block := BoxShape3D.new()
		block.size = Vector3(0.35,0.48,0.38)
		collider(parcel,block,Vector3.ZERO)
		a.parcel = parcel
		box(a.store+Vector3.UP*0.4,Vector3(1.05,0.8,1.05))

func roads():
	Yard.spots.clear()
	Yard.here = ""
	var a := maxi(0,i-1)
	for n in range(a,i+1):
		var q: Dictionary = docks[n]
		var tag := str(n)
		Yard.spot(tag+"in",q.entry,2.0)
		Yard.spot(tag+"mid",q.p+Vector3(0,0,1.45),2.1)
		Yard.spot(tag+"back",q.p+Vector3(0,0,-3.8),2.2)
		Yard.spot(tag+"out",q.exit,1.8)
		var reach := 0.0 if q.task[2]=="plate" else 1.42
		Yard.spot(tag+"work",q.site+q.normal*reach,1.1)
		Yard.road(tag+"in",tag+"mid")
		Yard.road(tag+"mid",tag+"work")
		Yard.road(tag+"mid",tag+"back")
		Yard.road(tag+"back",tag+"out")
		if q.has("second"):
			Yard.spot(tag+"second",q.other+Vector3.RIGHT*q.side*reach,1.2)
			if q.other.z<q.p.z:
				Yard.road(tag+"back",tag+"second")
			Yard.road(tag+"mid",tag+"second")
		if q.has("tool"):
			Yard.spot(tag+"tool",q.store+Vector3.RIGHT*q.side*1.42,1.3)
			Yard.road(tag+"mid",tag+"tool")
		if n > a:
			Yard.road(str(n-1)+"out",tag+"in")

func begin():
	port = docks[i]
	job = port.task
	body = Book.HEROES[port.keeper]
	Yard.tall = body[2]
	capsule.shape.height = Yard.tall
	capsule.position.y = Yard.tall/2
	pitch = port.tilt
	stage = "read" if job.size()>5 else "job"
	other = false
	missed = false
	if port.crab:
		port.alert = 0.0
		port.claw = 0.0
	casting = job[4]=="code"
	pattern = ""
	if casting:
		var seed_code: int = port.seed
		for j in (4 if Yard.hard>0.6 else 3):
			pattern += "XBY"[seed_code%3]
			seed_code /= 3
	var sequence: String = job[3][0]+pattern if casting else job[3]
	h.start(sequence,Yard.hard)
	show_pattern = 0
	roads()
	choose()
	timer = 0
	if art:
		art.change()

func choose():
	if stage == "take":
		subject = port.store
		face = Vector3.RIGHT*port.side
	elif other:
		subject = port.other
		face = Vector3.RIGHT*port.side
	else:
		subject = port.site
		face = port.normal
	goal = subject+face*(0.0 if job[2]=="plate" else 1.42)

func distance() -> float:
	return hero.position.distance_to(goal)

func wants() -> Array:
	if Yard.ended or pending:
		return []
	var name_: String = str(i+1)+" "+job[0]
	var go := goal
	if other:
		name_ += " / second"
	var key := ""
	if stage == "take":
		name_ += " / take "+job[5]
		key = "x"
	elif stage == "read":
		name_ += " / request"
	else:
		key = "x" if not working and not h.button() and h.action!="!" else h.press()
		if working and h.DIRS.has(h.action):
			var motion: Vector2 = h.DIRS[h.action]
			go = hero.position + (cam.global_basis.x*motion.x + Vector3(cam.basis.z.x,0,cam.basis.z.z).normalized()*motion.y)*0.57
	return [{"what":name_,"verb":"work" if working else stage,"at":go,"radius":0.65,"press":key if (near or working) else "","far":remaining}]

func remaining():
	return (0.0 if working else distance()) + (h.remaining() if stage == "job" else 0.0)

func _physics_process(d: float):
	if not hero or Yard.ended:
		return
	time += d
	splashed = maxf(0,splashed-d)
	if pending:
		linger -= d
		if i==docks.size():
			cam.position = subject+Vector3(0,4.5,9.1)
			cam.look_at(subject+Vector3(0,3.65,0))
		if art:
			art.update(d)
		if linger <= 0:
			pending = false
			if i == docks.size():
				Yard.over(true,"Every wish aloft")
			else:
				begin()
		return
	timer += d
	show_pattern = maxf(0,show_pattern-d)
	blows = maxf(0,blows-d)
	control = Input.get_vector("left","right","forward","back")
	press = ""
	for k in ["x","y","b","a"]:
		held[k] = Input.is_action_pressed(k)
		if held[k] and not previous.get(k,false):
			press = k
		previous[k] = held[k]
	if port.crab:
		snipper(d)
	if working:
		if press == "a":
			working = false
			yaw = atan2(face.x,face.z)
			h.new_move()
		else:
			work(d)
	else:
		walk(d)
		if hero.position.y < -2.8:
			die("The tide")
		near = distance() < 1.02-0.23*Yard.hard and hero.is_on_floor() and (job[2]=="plate" or (hero.position-subject).dot(face) > 0.67)
		if stage=="take" and press=="x" and hero.position.distance_to(port.other)<2.1:
			h.fail("Wrong supply")
		if press in ["x","y","b"] and not near and hero.position.distance_to(subject)<2.25:
			h.fail("Stand on the sun")
		if near:
			if stage == "read":
				stage = "take"
				if art:
					art.tone(1)
				choose()
				near = false
				Yard.did("prepare")
			elif stage == "take" and press == "x":
				stage = "job"
				choose()
				near = false
				Yard.did("take")
				Yard.did("carry")
				port.tool.visible = false
				port.parcel.collision_layer = 0
				if art:
					art.take()
			elif stage == "job" and h.action=="!":
				h.advance()
				work(d)
			elif stage == "job" and press and (press == h.button() or not h.button() and press=="x"):
				working = true
				hero.velocity = Vector3.ZERO
				work(d)
			elif press and press != "a":
				h.fail("Try the other hand")
		h.red = maxf(0,h.red-d)
	if h.red>0:
		missed = true
	if not pending and job.size()>5 and stage=="job":
		port.parcel.position = hero.position + Vector3.UP*Yard.tall*0.5-hero.basis.z*0.6
	camera(d)
	if art:
		art.update(d)

func work(d: float):
	hero.position = hero.position.move_toward(goal,d*4.5)
	hero.rotation.y = lerp_angle(hero.rotation.y,atan2(face.x,face.z),minf(d*14,1))
	if casting and h.index>0 and press and press!=h.button() and h.delay<=0:
		h.index = 1
		h.new_move()
		h.fail("Watch the order")
		show_pattern = 1.4
		return
	var last: int = h.index
	h.tick(d,held,press,control)
	if h.index!=last:
		if casting and h.index==1:
			show_pattern = 0.85
		if art and h.index<h.path.length():
			art.tone(h.index)

	if h.action == "@":
		other = true
		working = false
		near = false
		h.advance()
		choose()
	elif h.index >= h.path.length():
		seal()

func seal():
	working = false
	near = false
	for deed in job[4].split(",",false):
		Yard.did(deed)
	if job.size()>5:
		Yard.did("come back with it")
		if job[2] in ["lock","snare","dig","plank","leaves","fire","tuner"]:
			Yard.did("tool on obstacle")
		release_tool()
	if not missed and h.red<=0:
		flawless += 1
	if i%3==2 and Yard.health<1:
		Yard.heal(0.25,"Balloon aloft")
	Yard.gain(1.0/docks.size(),job[0])
	if art:
		art.won()
	spawn = goal
	i += 1
	pending = true
	linger = 0.58 if i<docks.size() else 1.55
	Yard.did("checkpoint")

func release_tool():
	var b: RigidBody3D = port.parcel
	var landing := face.cross(Vector3.UP)
	b.position = subject + face*0.07 + Vector3.UP*1.59 + landing*0.55
	if job[2] in ["baker","rabbit","basket","pizza","vase","lamp","stag","stew","pond","cleat","coil","lock"]:
		var y: float = {"baker":1.06,"rabbit":0.64,"basket":1.42,"pizza":1.36,"vase":1.93,"lamp":1.67,"stag":2.07,"stew":1.39,"pond":0.36,"cleat":0.43,"coil":1.35,"lock":1.2}[job[2]]
		var out: float = 0.61 if job[2] in ["rabbit","baker","pond"] else 0.21
		b.position = subject + Vector3.UP*y + face*out
		b.rotation.y = atan2(face.x,face.z)
		return
	b.freeze = false
	b.collision_layer = 4
	b.linear_velocity = face*0.25+Vector3.UP*0.33
	match job[2]:
		"gong":
			b.position = goal + Vector3.UP*1.38
			b.linear_velocity = -face*4.2+Vector3.UP*4.3
		"cannon":
			b.position = subject + face*0.36 + Vector3.UP*1.68
			b.linear_velocity = face*7.5+Vector3.UP*7.4

	b.angular_velocity = Vector3(1.4,0,0.76)

func snipper(d: float):
	var mid: Vector3 = port.entry+Vector3.FORWARD*0.8
	var crab: Node3D = port.snip
	var period := 2.6-0.82*Yard.hard
	var phase := fmod(time + port.n*0.27,period)/period
	port.alert = clampf((phase-0.55)*3.7,0,1)
	port.claw = sin(PI*clampf((phase-0.82)/0.18,0,1))
	crab.position = mid+Vector3.RIGHT*2.4*sin(time*(1.76+Yard.hard))
	if blows<=0 and port.claw>0.35 and hero.position.distance_to(crab.position)<1.32+0.25*Yard.hard and hero.position.y-crab.position.y<0.82:
		Yard.hurt(0.25,"Pinched")
		blows = 1.4
		if Yard.health<=0:
			die("Pinched")
		else:
			hero.velocity += (hero.position-crab.position).normalized()*4


func die(why: String):
	Yard.died(why)
	splashed = 1.3
	missed = true
	working = false
	hero.position = spawn+Vector3.UP*0.1
	hero.velocity = Vector3.ZERO
	blows = 1.5
	if Yard.deaths >= 4:
		Yard.over(false,"Adrift")
	camera(1.0,true)

func walk(d: float):
	var vec := Vector3(control.x,0,control.y).rotated(Vector3.UP,cam.rotation.y)
	var speed: float = body[3]*(0.83 if job.size()>5 and stage=="job" else 1.0)
	var v := hero.velocity
	var xz := Vector3(v.x,0,v.z)
	var turn: float = body[4]*(1.0 if hero.is_on_floor() else 0.44)
	if vec.dot(xz)<-4 and hero.is_on_floor() and last_dir.dot(vec)<-0.6:
		Yard.did("skid")
	xz = xz.move_toward(vec*speed,d*turn)
	if vec.length()>0.1:
		last_dir = vec.normalized()
		hero.rotation.y = lerp_angle(hero.rotation.y,atan2(-vec.x,-vec.z),minf(d*12,1))
	v.y = -1.0 if hero.is_on_floor() else v.y-d*23.0
	if press == "a" and hero.is_on_floor():
		v.y = body[5]
	hero.velocity = xz+Vector3.UP*v.y
	hero.move_and_slide()

func camera(d: float, snap:=false):
	var right := Input.get_vector("look_left","look_right","look_up","look_down")
	if right.length() > 0.06:
		look_time = 0.7
	else:
		look_time -= d
	yaw -= right.x*d*2.85
	pitch = clampf(pitch+right.y*d*1.9,-0.34 if port.eyes else 0.20,1.18)
	if look_time <= 0:
		pitch = lerpf(pitch,port.tilt,d*1.7)
		var dest := subject-hero.position
		if dest.length() > 0.2:
			yaw = lerp_angle(yaw,atan2(-dest.x,-dest.z),minf(1,d*2.5))
	var first: bool = port.eyes
	var focus := hero.position+Vector3.UP*Yard.tall*(0.92 if first else 0.77)
	var angle := yaw
	var lift := pitch*0.64
	var dist: float = 0 if first else port.dist
	if working or pending and job[2]!="plate":
		var ground: bool = job[2] in Scene.Props.FLOOR
		var tall: bool = job[2] in ["scope","flag","bolt","hatch","door","fox","stag","grate"]
		var low: bool = job[2] in ["pan","dish","plank","pizza","towel","grill","bowl","keys","sign","piano"]
		var level := (1.06 if tall else 0.68) if ground else (1.06 if low else 1.21)
		focus = subject+Vector3.UP*level
		angle = atan2(face.x,face.z)-0.26
		lift = 0.71 if low else (0.22 if tall else 0.39)
		dist = 3.32 if tall else 2.53
		snap = true
	elif first:
		lift = clampf(pitch-0.27,-0.65,0.75)
	else:
		focus -= Vector3(sin(angle),0,cos(angle))*1.06
		if look_time>0:
			lift = clampf(lift,-0.21,0.49)
	aim = focus if snap or first else aim.lerp(focus,minf(1,port.lag*d))
	cam.rotation = Vector3(-lift,angle,0)
	cam.position = aim+cam.basis.z*dist
	cam.fov = 51 if working or pending else (72 if first else 60)

