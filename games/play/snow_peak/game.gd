extends "res://yard/game.gd"

const Mountain = preload("knives.gd")
const Painter = preload("ridge.gd")
const Climber = preload("climber.gd")
const Dial = preload("dial.gd")
const UP := Vector3.UP
enum {LOCK, KEY, OPEN, ASCEND, DIG, LAY, FIRE, FILL, SEARCH, LASH, LAUNCH, RIDE, HOME, WON}
var land = Mountain.new()
var art
var hiker
var dial
var body := CharacterBody3D.new()
var eye := Camera3D.new()
var stage := LOCK
var p := Vector3.ZERO
var v := Vector3.ZERO
var yaw := 0.0
var pitch := 0.0
var face := 0.0
var time := 0.0
var hour := 7.0
var cold := 1.0
var stock := 2
var hooks := 2
var grip := 1.0
var invul := 0.0
var life := 3
var reset := 0.0
var check: Vector3
var leap := 0.0
var stride := 0.0
var wall := 0
var path := -1
var row := 0
var reach := 0.0
var swing := false
var rope := 0.9
var angle := 0.0
var spin := 0.0
var anchored := Vector3.ZERO
var wind := 0.0
var forecast := 0.0
var brace := false
var lens := false
var map := false
var notice := ""
var duration := 0.0
var wait := 0.0
var flask := 0.0
var swept := false
var busy := ""
var dogs := []
var goat := Vector3.ZERO
var guides := false
var axe := 0.0
var checkpoint_gate := 0
var gate := 0
var speed := 0.0
var goat_wp := 0
var hard: float
var goal_nodes := {}
var walked := 0.0
var use_now := false

func about() -> Dictionary:
	return {"title":"Bellweather  /  The Knives",
		"manual":"Bring lamp keeper Tarn back to the bell house alive. Read the timber hut lock and track the missing key. Remember the lamp in the log. Take the goat's blue line for rests or the exposed red route to save time. Push the stick toward the next hold. Tap X to sound blue ice, jump across a broken reach with A. Stop on wide lips for grip. Hang on a Y hook to rest, swing sideways or lower with back. A grabs again. Brace through gusts and wait for avalanches. Run across cracked snow before it breaks. Dig in at the high pennant, make a fire, melt snow and fill a flask for Tarn. Follow tracks to the right lamp. Strap in, head for the chute, then weave between flags downhill. Slow before sharp turns and slide home. Watch your heat and eat before you freeze. Three lives.",
		"buttons":{"x":"use / test ice", "a":"jump / grab", "b":"swing pick", "y":"hammer hook", "zl":"brace / brake", "r":"eat", "l":"field glass", "select":"survey"},
		"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":7}

func marker(at: Vector3, name_: String, good := true, harm := false) -> Node3D:
	var node := Node3D.new()
	node.position = at
	add_child(node)
	Yard.thing(node,name_,{"use":good,"good":good,"hurts":harm})
	goal_nodes[name_] = node
	return node

func build(r: RandomNumberGenerator):
	Lib.style = "toon"
	hard = Yard.hard
	land.generate(r,hard)
	land.roads()
	p = land.home
	check = p
	body.position = p
	body.collision_layer = 2
	Yard.me = body
	Yard.tall = 1.78
	add_child(body)
	add_child(eye)
	eye.current = true
	eye.near = 0.08
	eye.far = 650
	marker(land.hut,"lockbox")
	marker(land.home,"bell house")
	marker(land.pack,"lost pack")
	marker(land.den,"bivouac")
	marker(land.tarn,"Tarn")
	marker(land.sled_at(land.channel(land.end),land.end),"chute")
	goat = land.walls[0].path[-1]
	marker(goat,"guide",false)
	for i in 1 + int(hard*2.6) + r.randi_range(0,1):
		var origin: Vector3 = land.route[2+i%3]
		var at: Vector3 = land.pt(origin.x+(3.5+i)*(-1 if i%2 else 1),-origin.z)
		dogs.append({"node":marker(at,"wolf "+str(i+1),false,true),"at":at,"v":Vector3.ZERO,"mode":"prowl","t":0.0,"heading":0.0,"aim":Vector3.ZERO})
	for c in land.caches: marker(c,"food "+str(land.caches.find(c)))
	for b in land.crossings: marker(land.pt(b.x,b.s),"snow bridge "+str(b.wall),false,true)
	for i in land.slides.size(): marker(land.pt(0,land.slides[i].s),"avalanche "+str(i),false,true)
	hooks = 2 if hard<0.65 else 1
	_camera(0.0)
	if not Lib.dark:
		art = Painter.new()
		add_child(art)
		art.setup(self,r)
		hiker = Climber.new()
		body.add_child(hiker)
		hiker.equip(self)
		dial = Dial.new()
		add_child(dial)
		dial.setup(self)
	_bridge_ice()
	_sync()

func _bridge_ice():
	for b in land.crossings:
		b.chunks = []
		for k in 6:
			var lump:=RigidBody3D.new()
			lump.collision_layer = 8
			lump.collision_mask = 8
			lump.mass = 26
			lump.freeze = true
			var at:Vector3 = land.pt(b.x+(b.w-0.43)*(1.0 if k%2 else -1.0),b.s+(k/2+0.5)*b.length/3.0)-UP*0.23
			lump.position = at
			var shape:=CollisionShape3D.new()
			shape.shape=BoxShape3D.new()
			shape.shape.size=Vector3(0.84,0.51,1.06)
			lump.add_child(shape)
			if not Lib.dark:
				var snow=Lib.make("ultimatenature/rock_snow_5",0.68)
				snow.position=-UP*0.36
				lump.add_child(snow)
			b.chunks.append([lump,at])
			add_child(lump)

func fracture(b):
	for i in b.chunks.size():
		var block:RigidBody3D = b.chunks[i][0]
		block.freeze = false
		block.apply_central_impulse(Vector3(signf(block.position.x-b.x)*17,12,7*(i-2)))
		block.angular_velocity = Vector3(1.6,-0.54,2-i)
	Yard.did("break")
	sound("ice")

func settle(b):
	b.time = -1.0
	for chunk in b.chunks:
		var block:RigidBody3D = chunk[0]
		block.freeze = true
		block.transform = Transform3D(Basis.IDENTITY,chunk[1])

func note(words: String, seconds := 2.2):
	notice = words
	duration = seconds

func sound(which: String):
	if art: art.sound(which)

func award(amount: float, reason: String, how: Array):
	for piece in how: Yard.did(piece)
	Yard.gain(amount, reason)
	sound("bell")

func hit(damage: float, reason: String, fatal := false):
	if (invul>0 and not fatal) or reset>0: return
	Yard.hurt(minf(damage,Yard.health),reason)
	note(reason,1.6)
	invul = 1.45
	sound("hit")
	if Yard.health<=0:
		life -= 1
		Yard.died(reason)
		reset = 1.65
		if life==0: Yard.over(false,reason)

func recover():
	v = Vector3.ZERO
	p = check
	if stage==RIDE: gate = checkpoint_gate
	swing = false
	path = -1
	row = 0
	leap = 0
	reach = 0
	cold = 1
	grip = 1
	speed = 0
	invul = 3
	yaw = PI if stage==RIDE else 0
	pitch = 0
	for c in land.crossings:
		if c.wall>=wall: settle(c)
	for d in dogs: d.t = 5.0; d.mode = "flee"
	note("Back at shelter  /  %d lives" % life)

func interact():
	busy = "use"
	wait = 0.53
	match stage:
		LOCK:
			award(0.035,"read the lock tag",["prepare"])
			note("Key in the red pack • follow the tracks",3)
			stage = KEY
		KEY:
			award(0.055,"found the keeper's key",["take","find hidden"])
			goal_nodes["lost pack"].visible = false
			stage = OPEN
			note("Brass key  /  Return to the shuttered hut")
		OPEN:
			award(0.10,"unlocked the rescue box",["come back with it","unlock","chest","open"])
			note("Tarn's log   /   "+clue()+" lamp. Changing the wick.",5)
			stage = ASCEND
			cold = 1.0
			check = land.hut
		DIG:
			busy = "dig"
			wait = 1.65
			award(0.045,"dug a snow shelter",["dig","checkpoint"])
			stage = LAY
			check = land.den
		LAY:
			award(0.03,"laid the kindling",["put down"])
			stage = FIRE
		FIRE:
			award(0.05,"lit the stove",["light","burn"])
			stage = FILL
			wait = 0.65
			flask = 4.5
			sound("fire")
		FILL:
			if flask>0: return
			award(0.055,"filled a hot flask",["pour","take"])
			stage = ASCEND
			cold = 1
			Yard.heal(0.5,"warm soup")
			hooks += 1
			note("Hot flask ready   /   "+clue()+" lamp",3.5)
		SEARCH:
			award(0.095,"gave Tarn the hot drink",["serve","helped"])
			stage = LASH
			note("“I can feel my hands again.”")
			cold = 1
			Yard.heal(0.3,"rested")
		LASH:
			award(0.065,"strapped Tarn into the litter",["tie"])
			stage = LAUNCH
			note("Get to the striped chute gate")
		LAUNCH:
			award(0.045,"launched the rescue sled",["ride","slide"])
			stage = RIDE
			p = goal_nodes.chute.position
			check = p
			v = Vector3.ZERO
			yaw = PI
			pitch = 0
			wait = 0.8
			note("Steer through flags   /   ZL brake",3.5)
		HOME:
			award(0.085,"both home at the bell house",["come back with it","helped"])
			stage = WON
			Yard.over(true,"Both home")

func clue() -> String:
	return Mountain.LAMPS[land.tint]+" • "+("east" if land.line>0 else "west")

func _physics_process(dt: float):
	if not is_instance_valid(Yard.me) or Yard.ended: return
	time += dt
	if reset>0:
		reset = maxf(0,reset-dt)
		if reset==0: recover()
		_sync()
		return
	var old := p
	var stick := Input.get_vector("left","right","forward","back")
	var move := (Basis(UP,yaw)*Vector3(stick.x,0,stick.y))
	brace = Input.is_action_pressed("zl")
	map = Input.is_action_pressed("select") and not Yard.feel.get("bare",false)
	lens = Input.is_action_pressed("l") and stage!=RIDE
	if map and Input.is_action_just_pressed("select"): Yard.did("map")
	use_now = Input.is_action_just_pressed("x")
	wait = maxf(0,wait-dt)
	if wait==0: busy = ""
	duration -= dt
	axe = maxf(0,axe-dt)
	invul = maxf(0,invul-dt)
	_weather(dt)
	if Input.is_action_just_pressed("r") and stock>0 and (cold<0.78 or Yard.health<0.8 or grip<0.3):
		stock -= 1
		cold = minf(1,cold+0.49)
		grip = minf(1,grip+0.38)
		if Yard.health<0.45: Yard.did("heal in danger")
		Yard.heal(0.24,"berry cake")
		note("Berry cake  /  warmth restored")
		Yard.did("ration")
		sound("take")
	if time>0.32:
		if stage==RIDE:
			_sled(move,dt)
		elif path>=0:
			_climb(move,dt)
		else:
			_walk(move,dt)
	_pack(dt)
	_guide(dt)
	if p.y < -10 or absf(p.x)>70: hit(1,"Lost over the edge",true)
	var displacement := p-old
	var flat := Vector2(displacement.x,displacement.z).length()
	walked += flat
	body.velocity = displacement/dt
	if path>=0: face = lerp_angle(face, 0, dt*12)
	elif stage==RIDE: face = lerp_angle(face, PI+atan2(v.x,maxf(speed,4)), dt*7)
	elif flat>0.002: face = lerp_angle(face,atan2(-displacement.x,-displacement.z),minf(1,dt*13))
	_camera(dt)
	_sync()

func _sync():
	body.position = p
	body.rotation.y = face
	if art:
		hiker.step()
		art.update_scene()
		dial.queue_redraw()

func _camera(dt: float):
	var look := Input.get_vector("look_left","look_right","look_up","look_down")
	yaw = wrapf(yaw-look.x*dt*(0.95 if lens else 2.65),-PI,PI)
	pitch = clampf(pitch-look.y*dt*1.65,-0.66,1.05)
	if absf(look.y)<0.1 and not lens: pitch = move_toward(pitch,0,dt*0.43)
	var mount := path>=0
	var downhill := stage==RIDE
	if mount and not lens: yaw = clampf(yaw,-0.56,0.56)
	if downhill: yaw = PI+clampf(wrapf(yaw-PI,-PI,PI),-0.55,0.55)
	var dir := -Basis(UP,yaw).z
	var focus := p+UP*(1.05 if not downhill else 1.6)
	var dist := 5.2 if mount else 4.8
	var tilt := (-0.19 if not mount else -0.14)+clampf(pitch*0.6,-0.34,0.28)
	if stage in [HOME,LAUNCH]: dist=6.3; tilt=-0.39+pitch*0.2
	if stage in [DIG,LAY,FIRE,FILL] and p.distance_to(land.den)<5:
		tilt=-0.48+pitch*0.15
		dist=5.86
	if downhill: dist = 6.3; tilt = -0.49+pitch*0.19
	var target_tilt := tilt + (0.09 if mount else 0.094)
	var back := -dir*dist*cos(tilt) - UP*dist*sin(tilt)
	var at := focus+back
	if mount and at.y < land.ground(-at.z)+0.7: at.y = land.ground(-at.z)+0.7
	if not downhill and not mount:
		for i in range(1,7):
			var test := focus+back*(i/6.0)
			if test.y<land.ground(-test.z)+0.45 and stage!=HOME and stage!=LAUNCH:
				at = focus+back*((i-0.65)/6.0)
				break
	if lens:
		at = p+UP*1.55+dir*0.18
		target_tilt = pitch
	eye.position = at
	eye.rotation = Vector3(target_tilt,yaw,0)
	eye.fov = 27 if lens else (65 if downhill else 57)

func _walk(move: Vector3,dt: float):
	if wait>0: move = Vector3.ZERO
	var spd := (2.28 if stage in [LAUNCH,HOME] else 3.6)
	if brace: spd *= 0.44
	if lens: spd *= 0.25
	var drift := wind if stage==ASCEND else 0.0
	if brace: drift *= 0.05
	var wanted := move*spd + Vector3.RIGHT*drift
	var airborne := leap>0.0
	v = v.move_toward(wanted,(6 if airborne else 17)*dt)
	if not airborne and Input.is_action_just_pressed("a") and wait<=0 and stage!=LAUNCH and stage!=HOME:
		leap = 0.75
		if v.length()>2.8: Yard.did("long jump")
		sound("jump")
	leap = maxf(0,leap-dt)
	var offset := 7.7*leap*(0.75-leap)
	var next := p + v*dt
	var limit: float = land.end+9
	if stage<=OPEN: limit = land.timber+10
	elif stage in [DIG,LAY,FIRE,FILL]: limit = -land.den.z+5
	elif stage==ASCEND: limit = land.walls[wall].lo
	var back := -7.0
	if wall>0 and stage<LAUNCH: back = land.walls[wall-1].hi+0.3
	if stage==LAUNCH: back = land.end-8
	if stage==HOME: limit = 9
	if stage==LAUNCH: limit = land.end+8
	next.z = clampf(next.z,-limit,-back)
	if stage in [LAUNCH,HOME]:
		var center:float=land.channel(land.end if stage==LAUNCH else 5)
		next.x=clampf(next.x,minf(-17,center-5),maxf(17,center+5))
	elif absf(next.x)>18:
		if stage<ASCEND: next.x = clampf(next.x,-18,18)
		else: hit(1,"Over the cornice",true); return
	if -next.z < land.timber+14 and stage!=LAUNCH:
		for t in land.firs:
			if t.distance_squared_to(next)<1.2: next = _outside(next,t,0.69)
		for center in [land.hut,land.home]:
			var sign_: float = signf(land.hut.x) if center==land.hut else -land.side*1.0
			var c: Vector3 = center + Vector3(sign_*4.1,0,-1.6)
			if absf(next.x-c.x)<3.15 and absf(next.z-c.z)<2.52:
				if absf(p.x-c.x)>=3.15: next.x = p.x
				else: next.z = p.z
	next.y = land.ground(-next.z)+offset
	p = next
	stride += dt*v.length()*3.5
	if stage==ASCEND:
		var w = land.walls[wall]
		var idx := -1
		for j in 2:
			if p.distance_to(w.ways[j][0].p)<1.36 and move.z<0.44: idx = j
		if idx>=0:
			path = idx
			row = 0
			v = Vector3.ZERO
			leap = 0
			p = w.ways[idx][0].p
			reach = 0
			Yard.did("choose the way")
			if idx==1: Yard.did("short cut")
			if guides and idx==0: Yard.did("guide")
			Yard.did("climb")
			sound("pick")
		for i in land.caches.size():
			var cache: Node3D = goal_nodes["food "+str(i)]
			if cache.visible and cache.position.distance_to(p)<1.45:
				stock = mini(4,stock+1)
				cache.visible = false
				Yard.treat("food cache")
				Yard.did("take")
				note("Cache   /   +1 berry cake")
				sound("take")
	else:
		var at := destination()
		if p.distance_to(at)<2.25 and wait<=0 and use_now and flask<=0:
			interact()
		# The litter is tied to the rescuer on the two flat stretches.
		if stage in [LAUNCH,HOME]: goal_nodes.Tarn.position = p+Basis(UP,face).z*2.06+UP*0.31
	grip = minf(1,grip+dt*0.32)

func _outside(q: Vector3,t: Vector3,radius: float):
	var diff := Vector3(q.x-t.x,0,q.z-t.z)
	if diff.length()<radius: return q + diff.normalized()*(radius-diff.length())
	return q

func destination() -> Vector3:
	match stage:
		LOCK,OPEN: return land.hut
		KEY: return land.pack
		DIG,LAY,FIRE,FILL: return land.den
		SEARCH,LASH: return land.tarn
		LAUNCH: return goal_nodes.chute.position
		RIDE: return land.course[gate].p
		HOME,WON: return land.home
	return land.walls[wall].ways[0][0].p

func holds() -> Array:
	return land.walls[wall].ways[path]

func _climb(move: Vector3,dt: float):
	var way := holds()
	var here = way[row]
	var next = way[row+1]
	var a: Vector3 = here.p
	var b: Vector3 = next.p
	var delta := b-a
	var aim := Vector3(delta.x,0,delta.z).normalized()
	var pushing := move.dot(aim)
	var lip: bool = here.kind==Mountain.SHELF and reach<=0
	if swing:
		_pendulum(move,dt)
		return
	if Input.is_action_just_pressed("y") and hooks>0 and not lip and wait<=0:
		hooks -= 1
		swing = true
		rope = 0.8
		spin = move.x*0.5
		angle = 0
		anchored = p+UP*rope
		Yard.did("tie")
		sound("pick")
		return
	if lip:
		grip = minf(1,grip+dt*0.41)
		if row==0 and move.z>0.55:
			p.z+=1.45
			path = -1
			return
	else:
		grip -= dt*(0.009+absf(wind)*0.038)*(0.17 if brace else 1.0)
		if grip<=0:
			Yard.did("stamina gone")
			hit(1,"Grip lost",true)
			return
	if next.kind==Mountain.GLAZE and not next.tested:
		if use_now:
			next.tested = true
			if int(land.front+wall+row)%3==0:
				next.kind = Mountain.LEAP
				note("Hollow ice    /    Jump the seam")
				sound("ice")
			else:
				note("Solid ice",0.84)
			Yard.did("tool on obstacle")
			sound("pick")
			wait = 0.44
			busy = "pick"
		else: return
	if wait>0: return
	if lip and grip<0.94: return
	if next.kind==Mountain.LEAP and reach<=0:
		if not Input.is_action_pressed("a") or pushing<0.18: return
		Yard.did("long jump")
		sound("jump")
		reach = 0.001
	if pushing< -0.69 and reach<=0 and row>0:
		row -= 1
		reach = 0.995
		return
	if next.kind==Mountain.LEAP and reach>0: pushing = 1.0
	if absf(wind)>1.25 and not lip and not brace:
		pushing -= 0.86
	if brace: pushing *= 0.12
	var old := reach
	var rate := (2.95 if next.kind==Mountain.LEAP else 1.32)
	reach = clampf(reach + pushing*rate*dt/delta.length(),0,1)
	var gap := (reach-old)*delta.length()
	grip = maxf(0,grip-absf(gap)*(0.057+hard*0.019))
	stride += gap*4.2
	p = a.lerp(b,reach)
	if next.kind==Mountain.LEAP: p+=Vector3(0,0.32,0.55)*sin(PI*reach)
	if reach>=1 or Vector2(p.x-b.x,p.z-b.z).length()<0.17 and reach>0.72:
		p = b
		row += 1
		reach = 0
		if next.kind==Mountain.SHELF: Yard.did("ledge grab")
		sound("pick")
		if row>=way.size()-1: _crest()

func _pendulum(move: Vector3,dt: float):
	var clearance: float = anchored.y - holds()[0].p.y - 0.04
	rope = clampf(rope+move.z*dt*1.55,0.68,minf(4.8,clearance))
	spin += (-12.5*sin(angle)/rope+move.x*3.5-0.4*spin)*dt
	angle = clampf(angle+spin*dt,-1.47,1.47)
	if absf(angle)>1.46: spin*=0.9
	p = anchored + Vector3(sin(angle),-cos(angle),0)*rope
	p.z = anchored.z+maxf(0,(anchored.y-p.y-0.8)*0.43)+0.45
	if absf(angle)>0.45 and not swept:
		swept = true
		Yard.did("swing")
	grip = minf(1,grip+dt*0.48)
	if Input.is_action_just_pressed("a") or Input.is_action_just_pressed("y"):
		var best := 2.85
		var take := -1
		for i in range(maxi(row-3,0),mini(row+3,holds().size())):
			var b = holds()[i]
			if b.kind==Mountain.GLAZE and not b.tested: continue
			var d := p.distance_to(b.p)
			if d<best and b.p.y<=p.y+1.85:
				take = i
				best = d
		if take<0: note("Swing closer to the rock"); return
		row = take
		reach = 0
		p = holds()[row].p
		swing = false
		swept = false
		Yard.did("ledge grab")
		if row==holds().size()-1: _crest()

func _crest():
	award(0.34/land.walls.size(),"secured pitch "+str(wall+1),["checkpoint"])
	wall += 1
	path = -1
	p.z -= 0.52
	goat_wp=1 if wall==land.camp else 0
	check = p
	grip = 1.0
	guides = false
	if wall==land.camp: stage = DIG
	elif wall==land.walls.size(): stage = SEARCH
	else: note("Pitch secured  /  %d of %d" % [wall, land.walls.size()])

func _weather(dt: float):
	var cycle := fposmod(time+land.front,land.gust_cycle)
	forecast = land.gust_cycle-cycle
	var exposed := stage==ASCEND and wall>0
	var last := wind
	wind = 0
	if exposed and cycle<2.1+hard:
		wind = (1.74+hard)*sin(PI*cycle/(2.1+hard))*signf(cos(time*0.25-cycle*0.25))
		if last==0: Yard.did("wind"); sound("gust")
	var prev := hour
	hour = maxf(hour, minf(22.0, 7.0+time*0.095))
	if stage in [DIG,LAY,FIRE,FILL]: hour = move_toward(hour,21,dt*1.1)
	if stage==RIDE: hour = lerpf(23,31,clampf(1+p.z/land.end,0,1))
	if prev<18 and hour>=18: Yard.did("night falls")
	if stage==FILL:
		flask = maxf(0,flask-dt)
		cold = minf(1,cold+dt*0.25)
	elif stage!=HOME:
		cold = maxf(0,cold-dt*(0.0052+0.0026*hard)*(1+0.14*absf(wind)+0.16*float(hour>=18)))
	if cold<=0 and invul<=0: hit(0.13,"Freezing  /  R eat")
	for b in land.crossings:
		if wall!=b.wall and b.time<0: continue
		if b.time>=0:
			b.time += dt
			if b.time>5.6:
				for chunk in b.chunks:
					if not chunk[0].freeze: chunk[0].freeze=true
			if b.time>8.0 and b.wall==wall and -p.z<b.s: settle(b)
		if stage==ASCEND and -p.z>b.s and -p.z<b.s+b.length:
			if (absf(p.x-b.x)>b.w or b.time>3.45-hard) and leap<=0:
				hit(1,"Fell into blue ice",true)
			elif b.time<0 and leap<=0:
				b.time = 0.0
				Yard.did("narrow way")
				sound("ice")
		if b.time>=3.45-hard and b.time<3.45-hard+dt:
			fracture(b)
	for i in land.slides.size():
		var a = land.slides[i]
		var t := fposmod(time+a.t,a.period)
		var x: float = (t-4.1)*12*a.dir
		goal_nodes["avalanche "+str(i)].position = land.pt(clampf(x,-22,22),a.s)
		if stage==ASCEND and absf(-p.z-a.s)<24:
			if (t<dt or not a.get("heard",false)) and t<3.6:
				sound("slide")
				a.heard=true
			if absf(-p.z-a.s)<3.35 and absf(x-p.x)<4:
				hit(0.47+0.3*hard,"Caught by the slide")
				v.x = a.dir*6.0
				Yard.did("knocked back")

func _pack(dt: float):
	if stage>ASCEND or wall>0: return
	if Input.is_action_just_pressed("b") and axe<=0:
		axe = 0.68
		sound("axe")
	for d in dogs:
		var at: Vector3 = d.node.position
		var gap := p-at
		var dist := gap.length()
		var dir := gap.normalized()
		var run := Vector3.ZERO
		d.t -= dt
		if axe<0.6 and axe>0.41 and dist<2.65 and d.mode!="flee":
			d.mode = "flee"
			d.t = 5.5
			d.v = -dir*6
			Yard.did("hit")
			Yard.did("shake off")
			sound("hit")
		match d.mode:
			"prowl":
				run = (d.at+Vector3(3*sin(time),0,2*cos(time))-at).limit_length()*1.4
				if -p.z<land.timber+9 and dist<9+2*hard and not (brace and dist>4):
					d.mode = "hunt"
					Yard.did("chased")
					sound("wolf")
			"hunt":
				run = dir*(3.9+hard*1.35)
				if dist>16 or -p.z>land.timber+9: d.mode = "prowl"
				elif dist<2.3:
					d.mode = "warn"
					d.t = 0.76-hard*0.28
					d.aim = dir
					sound("wolf")
			"warn":
				if d.t<=0: d.mode = "bite"; d.t = 0.36
			"bite":
				run = d.aim*7.8
				if dist<1.27 and p.y-at.y<0.95:
					if brace and invul<=0: Yard.did("block"); invul = 0.55
					elif invul<=0:
						hit(0.2+0.16*hard,"Wolf bite")
						v = dir*3.2
					d.t = 0
				if d.t<=0: d.mode = "rest"; d.t = 1.55
			"rest":
				if d.t<=0: d.mode = "hunt"
			"flee":
				run = -dir*3.7 if dist<10 else Vector3.ZERO
				if d.t<=0: d.mode = "prowl"
		d.v = d.v.move_toward(run, dt*25)
		if d.v.length()>0.15: d.heading = atan2(-d.v.x,-d.v.z)
		at += d.v*dt
		d.node.position = land.pt(clampf(at.x,-16,16),clampf(-at.z,7,land.timber+9))

func _guide(dt: float):
	if stage in [DIG,LAY,FIRE,FILL]:
		goat=goat.move_toward(land.den+Vector3(4.5,0,-3),dt*4.3)
		goal_nodes.guide.position=goat
		return
	if stage!=ASCEND: return
	var w = land.walls[wall]
	var a: Vector3 = w.ways[0][0].p
	if goat.distance_to(p)<10: guides = true
	var goal: Vector3 = a if guides else w.path[-1]
	if wall>0 and goat_wp<w.path.size():
		goal=w.path[goat_wp]
		if goal.distance_to(goat)<0.4: goat_wp+=1
	if path>=0:
		goal = w.ways[0][mini(row+2,w.n)].p
		if row>=w.n-2: goal=w.exit+Vector3(4.5 if wall+1==land.camp else 0.0,0,-1.0)
	goat = goat.move_toward(goal,dt*4.3)
	if -goat.z>=w.hi or -goat.z<=w.lo: goat.y=land.ground(-goat.z)
	goal_nodes.guide.position = goat

func _sled(move: Vector3,dt: float):
	if wait>0: return
	var s := -p.z
	var turn := clampf(move.x*1.66,-1,1)
	speed = move_toward(speed,3.5 if brace else (8.4+hard*3.7),dt*(9 if brace else 3.2))
	v.x = move_toward(v.x,turn*(7.8+hard),dt*(19 if brace else 13))
	var x := p.x+v.x*dt
	s -= dt*speed
	if absf(x-land.channel(s))>9:
		hit(0.21+0.2*hard,"Hit the bank")
		x = land.channel(s)+signf(x-land.channel(s))*8.8
		v.x *= -0.35
		speed *= 0.48
	var g = land.course[gate]
	if s<=-g.p.z:
		if absf(x-g.p.x)>g.w:
			var harm := 0.2 if not g.cleft else 0.37
			hit((harm+0.2*hard)*clampf(speed/7.0,0.4,1.2),"Crevasse" if g.cleft else "Struck a fir")
			speed *= 0.3
			v.x *= -0.2
			g.hit = true
		else: sound("gate")
		if reset>0: return
		gate += 1
		if gate==land.course.size():
			stage = HOME
			speed = 0
			v = Vector3.ZERO
			yaw = land.side*PI*0.5
			note("Pull Tarn to the house")
		elif gate%5 == 0:
			checkpoint_gate = gate
			check = land.sled_at(g.p.x,s)
	p = land.sled_at(x,s)
	goal_nodes.Tarn.position = p+Vector3(0,0.4,0.82)

func target_hold() -> Dictionary:
	return holds()[row+1]

func wants() -> Array:
	if stage==WON or reset>0: return []
	if stage==RIDE:
		var g = land.course[gate]
		var spot: Vector3 = g.p
		return [{"what":"clear flags "+str(gate),"verb":"ride","at":spot,
			"far":func(): return absf(p.x+v.x*0.18-spot.x)+0.45*absf(p.z-spot.z)}]
	if path>=0:
		var h := target_hold()
		var name_ := "scale pitch %d" % [wall+1]
		var press := ""
		if swing:
			press = "a" if grip>0.85 else ""
			return [{"what":"rest on hook","at":p,"press":press,"far":func(): return (1-grip)*5}]
		if h.kind==Mountain.GLAZE and not h.tested: press = "x"
		elif h.kind==Mountain.LEAP and reach<=0: press = "a"
		if not is_zero_approx(wind) and absf(wind)>1.16: press = "zl"
		if grip<0.24 and hooks>0 and (reach>0 or holds()[row].kind!=Mountain.SHELF): press = "y"
		var cost = func(): return 2.3*(holds().size()-1-row-reach)+maxf(0.0,0.68-grip)*2.3+ (0.65 if h.kind==Mountain.GLAZE and not h.tested else 0.0)
		return [{"what":name_,"verb":"climb","at":h.p,"press":press,"far":cost}]
	var dest := destination()
	var w := {"what":["lock tag","keeper's key","unlock box","goat line "+str(wall),"dig hollow","lay kindling","light fire","hot flask","revive Tarn","secure litter","chute","sled","bell house"][stage],"verb":"use","at":dest,"radius":0.55}
	if stage==ASCEND:
		w.verb = "climb"
		for b in land.crossings:
			if wall!=b.wall: continue
			if -p.z<b.s-0.55:
				w.at = land.pt(b.x,b.s)
			elif -p.z<b.s+b.length:
				w.at = land.pt(b.x,b.s+b.length+2)
				w.what = "cross the cornice"
				var exit: Vector3 = w.at
				w.far = func(): return p.distance_to(exit)+absf(p.x-b.x)
	elif p.distance_to(dest)<2.25 and wait<=0 and flask<=0: w.press = "x"
	if cold<0.24 and stock>0: w.press = "r"
	return [w]
