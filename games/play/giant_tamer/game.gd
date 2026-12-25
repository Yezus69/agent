extends "res://yard/game.gd"

const Bout = preload("res://play/giant_tamer/bout.gd")
const Art = preload("res://play/giant_tamer/art.gd")
const Names = ["Dapple", "Rudder", "Brindle", "Rime", "Kiln", "Bud", "Pillow", "Tock", "Daybreak"]
const Courts = ["Nine Roofs", "The Windship", "Ox Quarry", "Glass Lake", "Cinder Isle", "Orchid Field", "Bamboo Inn", "Tide Mill", "The Sun Gate"]
const Models = ["ultimate_monsters/orc", "ultimate_monsters/dino", "ultimate_animated_animals/bull", "ultimate_monsters/yeti", "golem/golem_t_pose_55583851", "ultimate_monsters/mushroomking", "sushirestaurantkit/panda", "ultimate_monsters/greenblob","ultimate_monsters/demon"]
const Heights = [4.0,3.8,3.1,5.6,5.0,4.3,3.1,2.8,5.0]
const Tips = [
	["Outrun his gaze. X behind his belt, then B toward the inner ring!", "Get behind him and X to lift. Throw inwards with B. No ring-outs!"],
	["X on her tail. Circle the stick fast, then B as she lines up with the post!", "Get the tail with X. Wind the stick round and fling her at the gold post with B."],
	["Stand before the wall and step aside at the rush. X to flip him!", "Lure him into the timber wall. Dodge the horns and grab with X."],
	["X on the shaggy back. Push up to climb, hold ZL when he shakes!", "Circle behind, X to grab on. Climb up and brace with ZL through the shakes."],
	["Catch the falling rock with X. Aim at Kiln and throw with B.", "Stand in the circle. X catches the stone, B sends it right back!"],
	["Grab one little cap with X. Throw it at its twin with B before they fuse!", "Wait for the split. X on either half, then bowl the other over with B."],
	["X to lift. Tread softly with ZL to the gold bed, then X to lay her down.", "Carry her back to her mat with X. Soft steps with ZL, X to tuck her in!"],
	["Jump over the ripple and land on the little cap while it is flat.", "Leap the shock wave with A. Come down on his crown!"],
	["Four bells make one sun. Remember their tricks and break each mask.", "Every bell you won is a face of the sun. Use the old holds again."]
]

var player := CharacterBody3D.new()
var cap := CapsuleShape3D.new()
var collider := CollisionShape3D.new()
var cam := Camera3D.new()
var art
var arena: Node3D
var bout
var order := []
var plans := []
var level := 0
var kind := 0
var phase := "road"
var age := 0.0
var elapsed := 0.0
var plan: Dictionary
var fury := 0.0
var radius := 10.0
var shrine: Vector3
var start: Vector3
var fork := []
var cross := []
var bell: Node3D
var guide: Node3D
var stamp: Node3D
var path_side := -1
var steps := {}
var stick := Vector2.ZERO
var axis := Vector3.ZERO
var low := false
var slide := 0.0
var grounded := false
var grace := 0.0
var jump_time := 0.0
var daze := 0.0
var immunity := 0.0
var gesture := ""
var posing := 0.0
var face := Vector3.FORWARD
var cue := ""
var cue_time := 0.0
var yaw := 0.0
var pitch := 0.0
var aim := Vector3.ZERO
var zoom := 6.0
var swing := 0.0
var broke := []
var edge := []
var danger := []
var hazards := []
var rolled := []
var lives := 0
var balls := []

func about() -> Dictionary:
	return {"title":"Dawn Wrestlers", "steer":"camera", "skills":[1,2,3,4,5,6,7,8,9,10], "minutes":6,
		"buttons":{"a":"jump", "x":"grab, lift, catch or set down", "b":"throw", "zl":"slide, crawl, tiptoe or brace"},
		"manual":"Win four bells and wrestle the rising sun! Run with the left stick, turn the view with the right. A jumps, ZL slides then crawls. Cross either bridge and listen to Hare at the drum. Dodge the red warnings. X grabs, lifts or catches. Point the stick and B throws. Circle the stick for a tail swing. On a giant's back push up to climb and brace with ZL. ZL also muffles footsteps. Bring each bell back to the drum and set it down with X. Fall or lose your health and try again from the last shrine. Remember the four secret holds for dawn."}

func build(r: RandomNumberGenerator) -> void:
	Lib.style = "toon"
	var pool := range(8)
	for i in 4:
		order.append(pool.pop_at(r.randi_range(0,pool.size()-1)))
	order.append(8)
	for i in 5:
		var s := 1 if r.randf() < .5 else -1
		plans.append({"seed":r.randi(),"side":s,"rise":r.randf_range(1.8,3.6),"length":r.randf_range(8,11),"bend":r.randf_range(3.7,6.4),"offset":r.randf_range(-4,4),"width":r.randf_range(3.8,4.6)-Yard.hard*.6, "angle":r.randf_range(-1.32,1.32),"size":r.randf_range(9.6,11.2),"tip":r.randi()%2, "delay":r.randf()*4})
	Yard.me = player
	Yard.tall = 1.72
	add_child(player)
	player.collision_layer = 2
	player.collision_mask = 1
	player.floor_snap_length = .38
	player.floor_constant_speed = true
	cap.radius = .33
	cap.height = 1.72
	collider.shape = cap
	collider.position.y = .86
	player.add_child(collider)
	add_child(cam)
	cam.fov = 58
	cam.far = 200
	cam.current = true
	if not Lib.dark:
		art = Art.new()
		add_child(art)
		art.init(self)
	make_stage()

func node(p: Vector3, title := "", flags := {}) -> Node3D:
	var n := Node3D.new()
	arena.add_child(n)
	n.position = p
	if title: Yard.thing(n,title,flags)
	return n

func solid(p: Vector3, shape: Shape3D, axes := Basis.IDENTITY) -> StaticBody3D:
	var b := StaticBody3D.new()
	var c := CollisionShape3D.new()
	c.shape = shape
	b.add_child(c)
	b.transform = Transform3D(axes,p)
	arena.add_child(b)
	return b

func box(p: Vector3, size: Vector3, axes := Basis.IDENTITY) -> StaticBody3D:
	var shape := BoxShape3D.new()
	shape.size = size
	return solid(p,shape,axes)

func disc(p: Vector3, rad: float) -> StaticBody3D:
	var shape := CylinderShape3D.new()
	shape.radius = rad
	shape.height = 1.2
	return solid(p-Vector3.UP*.6,shape)

func span(a: Vector3,b: Vector3,w: float,bar := 0):
	var f := (b-a).normalized()
	var right := f.cross(Vector3.UP).normalized()
	var frame := Basis(right,right.cross(f),-f)
	var mid := (a+b)*.5
	var length := a.distance_to(b)
	var base := box(mid-frame.y*.22,Vector3(w,.44,length+.12),frame)
	if bar:
		var size := Vector3(w+.25,1.9 if bar==2 else .85,.55)
		var at := mid+frame.y*(2.02 if bar==2 else .425)
		var obst := box(at,size,frame)
		Yard.thing(obst,"low shutter" if bar==2 else "hurdle",{"size":size})
		cross.append([mid,frame,w,bar])
	if art: art.bridge(base,w,length,bar)
	if not bar and a.y<-.1:
		for i in 3:
			var at := mid+frame*Vector3((i-1)*.93,.37,1.13+.37*(i%2))
			var n: int = rolled.size()
			if n>=balls.size():
				var ball := RigidBody3D.new()
				ball.mass = 3
				ball.collision_layer = 8
				ball.collision_mask = 9
				var c := CollisionShape3D.new()
				var sphere := SphereShape3D.new()
				sphere.radius = .36
				c.shape = sphere
				ball.add_child(c)
				balls.append(ball)
				add_child(ball)
				if art: art.orb(ball,i)
			var ball: RigidBody3D = balls[n]
			ball.freeze = true
			ball.position = at
			ball.linear_velocity = Vector3.ZERO
			ball.angular_velocity = Vector3.ZERO
			rolled.append(false)
			Yard.thing(ball,"rolling bell",{"hurts":true,"size":Vector3.ONE*.72})

func make_stage():
	if arena:
		for t in Yard.things.duplicate():
			Yard.forget(t.node)
		arena.free()
		Yard.spots.clear()
		Yard.here = ""
	arena = Node3D.new()
	add_child(arena)
	kind = order[level]
	plan = plans[level]
	radius = plan.size
	fury = minf(1.0, .56*Yard.hard+.13*level)
	shrine = Vector3(0,0,radius+8)
	start = shrine+Vector3(plan.offset,-plan.rise,2*plan.length)
	age = 0
	path_side = -1
	rolled.clear()
	edge.clear()
	broke.clear()
	cross.clear()
	danger.clear()
	hazards.clear()
	fork.clear()
	if art: art.begin()
	make_ring()
	var p := disc(start,4.35)
	var q := disc(shrine,4.15)
	if art:
		art.terrace(p,4.35)
		art.terrace(q,4.15)
	Yard.spot("trailhead",start,3)
	Yard.spot("drum",shrine,3.5)
	Yard.spot("ring",Vector3.ZERO,radius+.4)
	Yard.spot("threshold",Vector3.BACK*(radius-.7),2.4)
	Yard.road("drum","threshold")
	Yard.road("threshold","ring")
	for i in 2:
		var side: int = plan.side*(1 if i==0 else -1)
		var bend := Vector3(start.x*.45+side*(plan.bend+i*1.7),-plan.rise*(.4+.2*i),shrine.z+plan.length+side)
		fork.append(bend)
		var corner := disc(bend,2.8)
		if art: art.terrace(corner,2.8)
		var foot := start.lerp(bend,.226)
		foot.y = start.y-.03
		var head := bend.lerp(start,.132)
		head.y = bend.y+.025
		span(foot,head,plan.width,1+i)
		foot = bend.lerp(shrine,.118)
		foot.y = bend.y-.01
		head = shrine.lerp(bend,.181)
		head.y = .025
		span(foot,head,plan.width)
		var k := "high road" if i==0 else "low road"
		Yard.spot(k,bend,2.6)
		Yard.road("trailhead",k,"jump" if i==0 else "walk")
		Yard.road(k,"drum")
		var loc := bend.lerp(shrine,.51)
		var trap := node(loc,"steam vent",{"hurts":true,"size":Vector3(2,2,2)})
		var dir := (head-foot).normalized()
		trap.position.y = foot.y+(head.y-foot.y)*(.51-.118)/(.819-.118)
		trap.rotation = Vector3(asin(dir.y),atan2(bend.x,bend.z-shrine.z),0)
		hazards.append(trap)
	span(shrine-Vector3.BACK*3.6,Vector3.BACK*(radius-.45),3.8)
	guide = node(shrine+Vector3(1.65,0,.25),"Hare",{"use":true})
	stamp = node(shrine+Vector3(-1.65,0,.25),"shrine drum",{"use":true})
	bell = node(Vector3.ZERO,"sun bell",{"good":true,"use":true})
	bell.hide()
	bout = Bout.new()
	bout.start_bout(self,kind if kind!=8 else order[0],0)
	if art: art.finish_stage()
	move_to(start)
	set_phase("road")
	camera(1,true)

func make_ring():
	var fragile := kind in [0,3]
	var inner := radius-2.3 if fragile else radius
	disc(Vector3.ZERO,inner)
	if art: art.floor_disc(inner)
	if fragile:
		for i in 16:
			var pts := PackedVector3Array()
			for j in 2:
				var d := Vector3.BACK.rotated(Vector3.UP,(i+j-.5)*TAU/16)
				for dist in [inner-.19,radius]:
					for h in [-.9,0]:
						pts.append(d*dist+Vector3.UP*h)
			var shape := ConvexPolygonShape3D.new()
			shape.points = pts
			var tile := solid(Vector3.ZERO,shape)
			edge.append(tile)
			broke.append(-1.0)
			if art: art.plate(tile,pts,i)
	if kind in [4,7,8]:
		for i in 3:
			var n := node(Vector3.FORWARD.rotated(Vector3.UP,i*TAU/3+plan.angle)*(radius-3),"hot spring",{"hurts":true})
			danger.append(n)

func set_phase(s: String):
	phase = s
	elapsed = 0

func move_to(p: Vector3):
	player.position = p+Vector3.UP*.04
	player.velocity = Vector3.ZERO
	daze = 0
	immunity = 0
	slide = 0
	posing = 0
	face = Vector3.FORWARD
	grounded = false
	yaw = 0
	pitch = 0
	low = false
	cap.height = 1.72
	Yard.tall = cap.height
	collider.position.y = .86

func say(message: String, time := 1.6):
	cue = message
	cue_time = time

func pose(anim: String, time: float):
	gesture = anim
	posing = time

func gain(key: String, amount: float):
	var id := str(level)+" "+key
	if not steps.has(id):
		steps[id] = true
		Yard.gain(amount,key)

func hit(why: String,dir: Vector3,force := 6.0):
	if immunity>0 or phase=="down": return
	Yard.hurt(.21+Yard.hard*.135,why)
	immunity = 1.3
	daze = .32
	pose("hit",.36)
	player.velocity = flat(dir).normalized()*force+Vector3.UP*3
	Yard.did("knocked back")
	say(why,.95)
	if art: art.impact(player.position+Vector3.UP,true)

func die():
	Yard.died("fell from the pass" if player.position.y < -4 else "knocked out")
	lives += 1
	if lives >= 9-ceili(Yard.hard*4):
		set_phase("lost")
		cue_time = 0
		return
	if phase in ["road","guide"]:
		set_phase("road")
		path_side = -1
		move_to(start)
	else:
		if phase=="fight":
			bout.reset()
			set_phase("entry")
		move_to(shrine)
		if phase=="carry": yaw=PI
	say("Back on your feet!",1.4)
	immunity = 1
	camera(1,true)

func flat(a: Vector3) -> Vector3:
	return Vector3(a.x,0,a.z)

func tapped(k: String) -> bool:
	return Input.is_action_just_pressed(k) and daze<=0

func forward() -> Vector3:
	return Vector3.FORWARD.rotated(Vector3.UP,yaw)

func _physics_process(dt: float):
	if Yard.ended: return
	if phase=="lost":
		elapsed += dt
		if art: art.tick(dt)
		if elapsed>1.15: Yard.over(false,"The sun set")
		return
	age += dt
	elapsed += dt
	cue_time -= dt
	posing -= dt
	immunity -= dt
	daze -= dt
	stick = Input.get_vector("left","right","forward","back")
	axis = Vector3(stick.x,0,stick.y).rotated(Vector3.UP,yaw)
	var pinned: bool = phase in ["down","offering","rise","win"] or phase=="fight" and bout.pinned()
	if not pinned:
		motor(dt)
	else:
		player.velocity = Vector3.ZERO
	if phase!="win" and (player.position.y < -6.3 or Yard.health<=0):
		die()
	else:
		stage_tick(dt)
	if Yard.ended: return
	camera(dt)
	if art: art.tick(dt)

func motor(dt: float):
	var down := Input.is_action_pressed("zl")
	var sneaking: bool = phase=="fight" and bout.mode=="bear"
	var load: bool = phase=="carry" or phase=="fight" and bout.loaded()
	var v := player.velocity
	var h := flat(v)
	if down and not low and grounded and h.length()>4 and not load:
		slide = .47
		Yard.did("slide")
	var duck := down and not load and grounded
	if low and not duck:
		for c in cross:
			if c[3]==2:
				var off: Vector3 = c[1].inverse()*(player.position-c[0])
				if absf(off.z)<.72 and absf(off.x)<c[2]*.5+.45: duck = true
	if low != duck:
		low = duck
		cap.height = .87 if low else 1.72
		Yard.tall = cap.height
		collider.position.y = cap.height*.5
		if low: Yard.did("sneak")
	slide -= dt
	if not low: slide = 0
	var speed := 6.6
	if low: speed = 2.6
	if load: speed = 4.2
	if sneaking and down: speed = 1.95
	if daze<=0:
		var pull := 31.0 if grounded else 16.0
		if h.dot(axis)<-5.85 and grounded: Yard.did("skid")
		if kind==3 and player.position.z<radius: pull *= .52
		if slide>0:
			h = h.move_toward(axis*7.6,10*dt)
		else:
			h = h.move_toward(axis*speed,pull*dt)
		if axis.length()>.1:
			face = face.rotated(Vector3.UP,clampf(face.signed_angle_to(axis.normalized(),Vector3.UP),-dt*12,dt*12))
	if kind==1 and player.position.z<radius:
		var roll := sin(age*2.1)
		h.x += roll*dt*22
		if grounded: h.x += roll*dt*11
	if grounded: grace = .1
	else: grace -= dt
	jump_time -= dt
	if tapped("a"): jump_time = .13
	if grace>0 and jump_time>0 and not low and not load and daze<=0:
		v.y = 8.65
		jump_time = 0
		grace = 0
		if h.length()>5.1: Yard.did("long jump")
		if art: art.dust(player.position)
	else:
		v.y -= 24.0*dt
	player.velocity = h+Vector3.UP*v.y
	player.rotation.y = atan2(-face.x,-face.z)
	player.move_and_slide()
	grounded = player.is_on_floor()
	if grounded and v.y < -6:
		if art: art.dust(player.position)
		if v.y < -10: Yard.did("hard landing")
	
func vent(i: int) -> float:
	var interval := 3.8-fury*1.25
	return fposmod(age+plan.delay+i*1.22,interval)/interval

func stage_tick(dt: float):
	var p := player.position
	var loc := flat(p)
	for i in balls.size():
		var ball: RigidBody3D = balls[i]
		if not rolled[i] and age>.65+i*.16:
			rolled[i] = true
			ball.freeze = false
			ball.linear_velocity = (fork[i/3]-ball.position).normalized()*3.1
		if ball.freeze: continue
		if ball.position.y < -12:
			ball.freeze = true
		if (p+Vector3.UP*.42).distance_to(ball.position)<.76 and p.y<0 and not ball.freeze:
			var dir := flat(p-ball.position).normalized()
			if slide>0 or ball.linear_velocity.length()<1.7:
				ball.apply_central_impulse(-dir*16+Vector3.UP*6)
				Yard.did("roll a ball")
			else:
				hit("Bell strike!",dir,3)
				ball.apply_central_impulse(-dir*14)
	if phase in ["road","guide"]:
		if path_side<0 and p.z<start.z-4:
			path_side = 0 if p.distance_to(fork[0])<p.distance_to(fork[1]) else 1
			Yard.did("choose the way")
		for i in 2:
			if phase=="road" and p.distance_to(fork[i])<2.85:
				set_phase("guide")
				Yard.did("narrow way")
			var a: Node3D = hazards[i]
			if vent(i)>.73 and p.y<a.position.y+1.14 and flat(p-a.position).length()<1.26:
				hit("Steam!",p-a.position,3)
		if p.distance_to(shrine)<3.55 or p.z<shrine.z-2.5 and grounded:
			set_phase("entry")
			Yard.did("talk")
			Yard.did("checkpoint")
			say(Tips[kind][plan.tip],5)
			gain("learned the hold",.009 if kind!=8 else .014)
	if phase in ["guide","entry","carry","road"]:
		for npc in [guide,stamp]:
			var diff := flat(p-npc.position)
			if diff.length()<.72 and p.y<1 and p.y>-.3:
				player.position += diff.normalized()*(.72-diff.length())
	if phase=="entry" and loc.length()<radius-1.25 and grounded:
		cue_time = 0
		gain("accepted the challenge",.006)
		set_phase("rise" if kind==8 and bout.part in [0,4] else "fight")
	if phase=="rise" and elapsed>2.3: set_phase("fight")
	if phase=="fight":
		if loc.length()>radius+.1 and p.z>radius-.6 and absf(p.x)<2.1:
			player.position.z = radius-.15
		break_edge(dt)
		for i in danger.size():
			if vent(i)>.72 and loc.distance_to(danger[i].position)<1.32 and p.y<1.05:
				hit("Geyser!",p-danger[i].position)
		bout.tick(dt)
	if phase=="down":
		grounded = player.position.y<.1
		player.position.y = maxf(0,player.position.y-17*elapsed*dt)
	if phase=="down" and elapsed>1.15:
		if kind==8:
			if bout.part==4:
				set_phase("win")
				pose("cheer",3)
				return
			var next: int = bout.part+1
			bout.clear()
			bout = Bout.new()
			bout.start_bout(self,order[next],next)
			Yard.did("boss phase")
			set_phase("fight")
			if next==4:
				set_phase("rise")
				say("The heart of the sun!",1.9)
				Yard.heal(.22,"the four bells")
			if art: art.new_giant()
		else:
			bell.position = flat(bout.boss.position).limit_length(radius-3)
			bell.show()
			set_phase("bell")
			cue_time = 0
	if phase=="bell" and p.distance_to(bell.position)<1.65 and tapped("x"):
		set_phase("carry")
		Yard.did("take")
		Yard.did("carry")
		gain("lifted the sun bell",.02)
		pose("pick",.32)
	elif phase=="carry":
		bell.position = p+Vector3.UP*1.15+face*.67
		if p.distance_to(stamp.position)<1.95 and tapped("x"):
			Yard.did("put down")
			Yard.did("come back with it")
			bell.position = stamp.position+Vector3.UP*1.02
			pose("cheer",1.4)
			gain("offered "+Names[kind]+"'s bell",.045)
			Yard.heal(.38,"shrine rest")
			set_phase("offering")
	elif phase=="offering" and elapsed>1.35:
		level += 1
		make_stage()
	elif phase=="win" and elapsed>3.3:
		Yard.over(true,"Daybreak")

func break_edge(dt: float):
	var p := flat(player.position)
	for i in edge.size():
		if i==0: continue
		if broke[i]<0:
			if grounded and p.length()>radius-2.1 and posmod(roundi(atan2(p.x,p.z)*16/TAU),16)==i:
				broke[i] = 0
				say("Cracking!",.8)
		else:
			broke[i] += dt
			if broke[i]>1.12-.41*fury and edge[i].position.y>-15:
				if edge[i].collision_layer:
					edge[i].collision_layer = 0
					Yard.did("break")
				edge[i].position.y -= 12*dt

func won_hold():
	Yard.did("down a foe" if kind!=8 or bout.part==4 else "hit")
	if kind==8:
		if bout.part==4: gain("wrestled the sun",.03)
		else: gain("broke mask "+str(bout.part+1),.045)
	else: gain("tamed "+Names[kind],.11)
	if art: art.impact(bout.boss.position+Vector3.UP)
	set_phase("down")
	say("Hold won!",1.15)

func camera(dt: float,snap := false):
	var look := Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= look.x*dt*2.6
	pitch = clampf(pitch-look.y*dt,-.18,.32)
	if absf(look.y)<.1: pitch = move_toward(pitch,0,dt*.32)
	var p := player.position
	var focus := p+Vector3.UP*(1.2-.6*maxf(p.y,0))
	var dist := 6.05
	var tilt := .28
	if phase in ["fight","down","rise","bell","win"]:
		var f: Vector3 = bout.camera_target() if phase!="bell" else bell.position+Vector3.UP*.55
		var line := flat(f-p)
		dist = 6.7+line.length()*.56
		focus = focus.lerp(f,.43)+Vector3.UP*.16
		tilt = .46
		if phase=="fight" and bout.mode=="spin":
			dist = 11.0
			tilt = .83
			focus = p.lerp(bout.goal.position,.27)+Vector3.UP
	elif phase=="carry":
		if elapsed<1.1 and absf(look.x)<.24:
			yaw = lerp_angle(yaw,PI,minf(1,dt*5))
		dist = 6.3
		tilt = .44
	else: focus += forward()*1.3
	var blend := 1.0 if snap else 1-exp(-dt*10)
	aim = aim.lerp(focus,blend)
	zoom = lerpf(zoom,dist,blend)
	swing = lerpf(swing,tilt,blend)
	if phase=="rise":
		yaw = lerp_angle(yaw,PI*.14,blend*.5)
		aim = aim.lerp(Vector3.UP*2.48,.96*minf(elapsed*2,1))
		zoom = lerpf(zoom,10.0,blend)
	var a := clampf(swing+pitch,.13,1.2)
	if phase=="rise": a = lerpf(a,.14,minf(elapsed,1))
	if phase=="win":
		player.rotation.y = lerp_angle(player.rotation.y,yaw+PI,blend)
		aim = aim.lerp(player.position+Vector3.UP*1.2,minf(1,elapsed*1.3))
		zoom = lerpf(zoom,4.3,minf(1,elapsed/1.7))
		a = lerpf(a,.07,minf(1,elapsed/1.7))
	if phase=="fight":
		if bout.mode=="climb":
			yaw = lerp_angle(yaw,atan2(-bout.gaze.x,-bout.gaze.z),minf(dt*5,1))
			a = .21
		elif bout.mode=="spin":
			a = .9
	var back := -forward()*cos(a)+Vector3.UP*sin(a)
	cam.position = aim+back*zoom
	cam.look_at(aim)

func wants() -> Array:
	var w := {"what":"the pass","at":shrine,"radius":1.0}
	match phase:
		"road":
			w.what = "bridge fork"
			w.at = fork[maxi(0,path_side)]
		"guide": w.what = "meet Hare"
		"entry","rise":
			w.at = Vector3.BACK*(radius-4.8)
			w.radius = .1
			w.what = "enter ring"
		"fight": w = bout.want()
		"down","offering","win","lost":
			w.at = player
			w.what = "bow"
		"bell":
			w = {"what":"sun bell","at":bell,"verb":"take","radius":1.2}
			if player.position.distance_to(bell.position)<1.8: w.press = "x"
		"carry":
			w = {"what":"offer bell","at":stamp,"verb":"put down","radius":1.4}
			if player.position.distance_to(stamp.position)<2.3: w.press = "x"
	return [w]

