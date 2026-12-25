extends "res://yard/game.gd"

const Body = preload("res://play/many_bodies/body.gd")
const Stage = preload("res://play/many_bodies/stage.gd")
const Overlay = preload("res://play/many_bodies/panel.gd")
const PARTS := 16
const POOLS := {
	"tide":["Goldfish","Skiff"],
	"climb":["Snail","Spider","Balloon","Puppet"],
	"bars":["Ghost","Mole","Scoop"],
	"raft":["Kite","Bee","Frog","Roo"],
	"race":["Axle","Skater","Rider","Wolf"],
	"leap":["Roo","Frog","Lynx","Kid","Spark"],
	"lights":["Snowman","Magnet","Marble","Puffin"],
	"keeper":["Giant","Panda","Spark","Kid","Lynx","Wolf"],
	"tag":["Mouse","Crab","Wolf","Frog","Skater","Lynx"],
	"escape":["Rider","Puffin","Axle","Jelly","Kite","Ghost","Mouse"],
	"hill":["Crab","Jelly","Giant","Panda","Spark","Spider","Bee"],
	"pins":["Kid","Giant","Mouse","Crab","Marble","Panda","Roo","Frog","Spark","Lynx","Skater","Magnet","Jelly","Puffin","Wolf","Rider"],
}
const ICONS := ["heart","moon","star"]
var recipe := []
var home_sign := 0
var part := 0
var task := ""
var theme := 0
var mode := 0
var phrase := 0
var hard := 0.0
var world: Node3D
var player: Body
var cam: Camera3D
var view := Vector3.ZERO
var yaw := 0.0
var pitch := 0.0
var distance := 5.0
var eye := false
var lag := 0.0
var aim := 0.0
var art
var song
var hud
var age := 0.0
var wait := 0.0
var cleared := false
var tries := 0
var failure := ""
var rng := RandomNumberGenerator.new()
var discs := []
var home := Vector3.ZERO
var start := Vector3.ZERO
var goal := []
var selected := 0
var need := 0
var earned := 0
var count := 0
var pins := []
var gates := []
var rival: Node3D
var hunter: Node3D
var patrol := Vector3.ZERO
var state := ""
var lock := Vector3.ZERO
var clock := 0.0
var deadline := 0.0
var hold := 0.0
var foe_hp := 0
var foe_max := 0
var radius := 0.0
var warning := 0.0
var cycle := 0
var flinch := 0.0
var bag := ""
var hurdles := []
var push := 0.0
var time_left := 0.0
var ring := Vector3.ZERO
var spawn := Vector3.ZERO
var rolling := 0.0
var flash := 0.0

func about() -> Dictionary:
	return {"title":"Borrowed Dawn","steer":"camera","minutes":6,"skills":[1,2,3,4,5,6,7,8,9,10],
	"manual":"Win sixteen notes and ring the bell to wake the sun. Remember the symbol in the first dream! Move with the left stick, look with the right. Your next body will be different. Read its moves on the ribbon. A jumps or lifts, B strikes or uses your gift. X takes, fits and lights things up close. Hold buttons to keep acting. Touch glowing suns and flags. Red circles warn of blows. Jump, counter or move away. A spill or a catch restarts that dream. There is always another try.",
	"buttons":{"a":"jump or lift","b":"strike or body trick","x":"take, fit or light"}}

func shuffle(a: Array,r: RandomNumberGenerator) -> Array:
	var out := a.duplicate()
	for k in range(a.size()-1,0,-1):
		var j := r.randi_range(0,k)
		var tmp = out[j]
		out[j] = out[k]
		out[k] = tmp
	return out

func build(r: RandomNumberGenerator):
	Lib.style = "toon"
	hard = Yard.hard
	home_sign = r.randi_range(0,2)
	var tasks := ["pins"] + shuffle(["leap","lights","race","tide","tag","climb"],r) + shuffle(["hill","watch","bars","deliver","raft","torches","escape"],r) + ["keeper","dawn"]
	var forms := {}
	var available := Body.FORMS.keys()
	for t in POOLS.keys()+["watch","deliver","torches","dawn"]:
		var options = POOLS.get(t,available)
		var pool := shuffle(options,r).filter(func(f): return f in available and (POOLS.has(t) or f not in ["Goldfish","Skiff","Snowman","Snail","Balloon"]))
		if pool.is_empty():
			pool = shuffle(available,r).filter(func(f): return f not in ["Goldfish","Skiff","Snowman"])
		forms[t] = pool[0]
		available.erase(pool[0])
	var looks := shuffle(range(8),r) + shuffle(range(8),r)
	var eyes := [r.randi_range(1,6),r.randi_range(7,13)]
	for i in PARTS:
		var t: String = tasks[i]
		if i > 0 and looks[i] == looks[i-1]: looks[i] = (looks[i]+r.randi_range(1,7))%8
		recipe.append({"task":t,"form":forms[t],"theme":looks[i],"seed":r.randi(),"mode":r.randi_range(0,3),
			"phrase":r.randi_range(0,2),"eye":i in eyes,"lag":r.randf_range(4.6,17.0),"range":r.randf_range(3.5,6.9),
			"up":r.randf_range(0.21,0.49),"fov":r.randf_range(54.0,69.0)})
	recipe.back().seed = recipe[0].seed
	recipe.back().theme = recipe[0].theme
	cam = Camera3D.new()
	add_child(cam)
	cam.near = 0.06
	cam.far = 245
	cam.current = true
	if not Lib.dark:
		song = preload("res://play/many_bodies/chimes.gd").new()
		add_child(song)
		hud = Overlay.new()
		add_child(hud)
	_begin()

func _begin():
	if world:
		world.free()
	Yard.things.clear()
	Yard.spots.clear()
	Yard.here = ""
	world = Node3D.new()
	add_child(world)
	var spec: Dictionary = recipe[part]
	task = spec.task
	theme = spec.theme
	mode = spec.mode
	phrase = spec.phrase
	rng.seed = spec.seed
	age = 0
	wait = 0
	count = 0
	hold = 0
	selected = 0
	flinch = 0
	cleared = false
	goal.clear()
	discs.clear()
	gates.clear()
	hunter = null
	rival = null
	hurdles.clear()
	push = 0
	state = ""
	clock = 0
	deadline = 0
	cycle = 0
	time_left = 0
	flash = 0
	bag = ""
	rolling = 0
	var a := _point(0.0,0.0)
	var bend := rng.randf_range(-3.5,3.5)
	start = _point(bend,10.2)
	var sign_x := -1.0 if rng.randf()<0.5 else 1.0
	var spread := rng.randf_range(0.88,1.08)
	player = Body.new()
	world.add_child(player)
	player.setup(spec.form,start)
	if task in ["leap","climb","raft","bars","race","escape"]:
		_course(sign_x)
	else:
		var wide := 14.0 if task != "tide" else 17.0
		_disc(a,wide)
		match task:
			"pins","dawn":
				home = _point(-sign_x*(5.45+bend*.48),-10.35+spread*.4)
				for j in 3:
					var p := _point((j-1)*8.8*sign_x*spread, -7.2 if j == 1 else rng.randf_range(-1.0,3.8))
					_target("pin" if task=="pins" else ICONS[j],p)
				if task == "dawn":
					selected = home_sign
					_target("bell",home)
			"lights","tide","torches","watch":
				var n := {"lights":5,"tide":6,"torches":4,"watch":3}[task] as int
				var angle := rng.randf_range(0.55,1.06)
				for i in n:
					var u := angle + i * (TAU - 1.5)/(n-1) + rng.randf_range(-0.14,0.14)
					var v := rng.randf_range(6.3,wide-2.6)
					var p := _point(sign_x*sin(u)*v,cos(u)*v)
					_target("torch" if task=="torches" else ("flag" if task=="watch" else "sun"),p)
				if task=="torches": deadline = 0
				if task=="watch" or (task=="tide" and hard > 0.5):
					_enemy(a,"sleep")
				elif task=="lights" and player.kind != "Snowman": _enemy(a,"patrol")
			"tag":
				_target("hare",_point(sign_x*5,-4))
				ring = goal[0].node.position
			"deliver":
				for i in 2:
					var place := _point(sign_x*(8.2 if i==0 else -8.2),-6.5*spread)
					_target(["heart","star"][i],place)
					_target(["heart nest","star nest"][i],_point(-place.x,6))
				_enemy(a,"patrol")
			"hill":
				ring = _point(-bend,-3.7)
				_target("ring",ring)
				_enemy(_point(5,-8),"patrol")
			"keeper":
				_enemy(_point(-bend,-6),"hunt")
				foe_hp = 7 + int(5*hard)
				foe_max = foe_hp
				_target("keeper",hunter.position,hunter)
	if task=="pins" and pins.is_empty(): _make_pins()
	if task=="pins":
		for j in 3:
			var b: RigidBody3D = pins[j]
			b.freeze = true
			b.transform = Transform3D(Basis.IDENTITY,goal[j].node.position+Vector3.UP*0.95)
			b.visible = true
	need = goal.size()
	if task=="dawn": need = 2
	if task=="keeper": need = foe_max+1
	if task=="tag": need = 3
	if task=="hill": need = 10
	_spots()
	player.position = start
	yaw = atan2(start.x-target().position.x,start.z-target().position.z)
	if task=="dawn": yaw = atan2(start.x,start.z)
	player.rotation.y = yaw
	player.face = -player.basis.z
	eye = spec.eye
	lag = spec.lag
	distance = spec.range + player.height * 0.87
	aim = spec.up
	pitch = -0.13 if eye else -aim
	cam.fov = 78.0 if eye else spec.fov
	_camera(0,true)
	if not Lib.dark:
		art = Stage.new()
		world.add_child(art)
		art.dress(self,spec.seed)
		hud.setup(self)

func _point(x: float,z: float) -> Vector3:
	return Vector3(x,0,z)

func _disc(p: Vector3,r: float,moving := false):
	var n := Node3D.new()
	world.add_child(n)
	n.position = p
	discs.append({"node":n,"at":p,"r":r,"moving":moving})

func _course(side: float):
	var jump := task in ["leap","climb","raft"]
	var n := 7 if jump else (6 if task=="bars" else 10+2*rng.randi_range(0,1))
	var x := rng.randf_range(-3,3)
	var z := 5.0
	var y := 0.0
	var r := 3.55 if jump else 5.7
	var path := 0.0
	for i in n:
		if i>0:
			var dx := side*rng.randf_range(0.2,3.2)
			if rng.randf()<0.53 or absf(x+dx)>7: side *= -1
			var length := 2*r + (rng.randf_range(0.7,1.2)+hard*0.96 if jump else -2.25)
			if task=="climb":
				y += rng.randf_range(1.3,1.75)+hard*0.42
				length = 2*r+0.16
			elif jump:
				y += rng.randf_range(-0.52,0.62)
			z -= sqrt(length*length-dx*dx)
			x += dx
			path += length
		var p := Vector3(x,y,z)
		var raft := task=="raft" and i%2==1
		if task=="raft": p.y = 0.0 if raft else .22
		_disc(p,r,raft)
		if i == 0:
			start = p
		elif task=="bars" and i%2 == 1:
			_target("barrier",p)
			gates.append(goal.back())
		elif task in ["race","escape"] and i%2 and i<n-1:
			if (i + 1)%4==0 or hard>0.62:
				hurdles.append(_thing(p,"hurdle"))
				discs.back().rail = true
		elif task!="bars" and (jump or i%2==0 or i==n-1):
			_target("raft" if raft else ("flag" if i==n-1 or not jump else "sun"),p)
			goal.back().disc = i
	if task == "bars":
		_target("flag",discs.back().at+Vector3.FORWARD*3.2)
	if task == "race":
		rival = _thing(start+Vector3.RIGHT*1.6,"runner")
		deadline = path/player.speed * (1.66 - hard*0.47) + 1.0
	if task == "escape": _enemy(start+Vector3.BACK*4.9,"hunt")

func _thing(p: Vector3,k: String) -> Node3D:
	var n := Node3D.new()
	world.add_child(n)
	n.position = p
	Yard.thing(n,k,{"hurts":k in ["warden","keeper"],"good":k not in ["runner","warden","keeper","barrier","hurdle"],"use":k in ["bell","torch","heart","moon","star","heart nest","star nest"],"size":Vector3(1.5,2.3,1.5)})
	return n

func _target(k: String,p: Vector3,n: Node3D=null):
	goal.append({"kind":k,"node":_thing(p,k) if not n else n,"done":false,"disc":0})

func _enemy(p: Vector3,s: String):
	hunter = _thing(p,"keeper" if task=="keeper" else "warden")
	spawn = p
	patrol = p
	state = s

func _make_pins():
	var table := StaticBody3D.new()
	table.collision_layer = 8
	add_child(table)
	var c := CollisionShape3D.new()
	c.shape = CylinderShape3D.new()
	c.shape.height = 1.0
	c.shape.radius = 14.0
	c.position.y = -0.5
	table.add_child(c)
	for j in 3:
		var b := RigidBody3D.new()
		b.freeze = true
		b.collision_layer = 8
		b.collision_mask = 8
		add_child(b)
		var shape := CollisionShape3D.new()
		shape.shape = CylinderShape3D.new()
		shape.shape.height = 1.9
		shape.shape.radius = 0.45
		b.add_child(shape)
		pins.append(b)

func _spots():
	if discs.size() > 1:
		for i in discs.size():
			Yard.spot(str(i),discs[i].at,discs[i].r-.15)
			if i==0: continue
			var way := "jump" if task in ["raft","leap","climb"] or discs[i].has("rail") else "walk"
			if task=="climb" and player.kind=="Snail": way = "climb"
			Yard.road(str(i-1),str(i),way)
	else:
		Yard.spot("wake",start,2.2)
		Yard.spot("hub",Vector3.ZERO,3)
		Yard.road("wake","hub")
		for i in goal.size():
			Yard.spot(str(i),goal[i].node.position,2.1)
			for k in Yard.spots:
				if k!=str(i): Yard.road(k,str(i),"swim" if task=="tide" else "walk")


func target() -> Node3D:
	return goal[selected].node

func wants() -> Array:
	if wait > 0 or Yard.ended: return []
	var k: String = goal[selected].kind
	var w := {"at":target(),"what":"%s %s %d" % [task,k,count],"radius":0.55}
	if task in ["leap","raft","climb"]:
		w.verb = "land"
		w.far = func():
			var d := player.position-target().position
			return maxf(flat(d)-1.65,0.)+absf(d.y)*.65+(.52 if player.ground<0 else 0.)
	if task=="hill":
		w.far = func(): return maxf(0,gap(player,target())-1) + (10-hold)*3
	if k=="keeper":
		w.far = func(): return maxf(0,gap(player,hunter)-player.reach*0.68) + foe_hp*5
		w.what = "Night Keeper"
	if task=="leap" and player.kind in ["Frog","Roo"] and player.ground>=0 and gap(player,target())>5.0:
		w.verb = "jump"
		w.press = "a"
	if task=="climb" and player.kind=="Snail" and player.position.y<target().position.y-.08 and gap(player,target())<4.4:
		w.verb = "climb"
		w.press = "a"
	if k in ["keeper","pin","barrier"]:
		w.verb = "strike" if player.kind!="Ghost" else "phase"
		if gap(player,target()) < player.reach+0.65: w.press = "b"
	if k in ICONS or k in ["bell","torch","heart nest","star nest"]:
		w.verb = "take" if k in ICONS else "use"
		if gap(player,target())<2.5: w.press = "x"
	return [w]

func gap(a: Node3D,b: Node3D) -> float:
	return flat(a.position-b.position)

func flat(v: Vector3) -> float:
	return sqrt(v.x*v.x+v.z*v.z)

func travel(p: Body,dt: float,hold_a: bool):
	var old := p.position
	var to := old+p.velocity*dt
	var high := -50.0
	var land := -1
	p.at_wall = false
	for d in discs.size():
		var item: Dictionary = discs[d]
		var q: Vector3 = item.node.position
		if flat(to-q)>item.r+0.12: continue
		if q.y <= old.y+0.12:
			if q.y>high:
				high = q.y
				land = d
		elif old.y>-1.8 and (flat(old-q)>item.r+0.115 or task=="climb"):
			if p.kind=="Snail" and hold_a and old.y >= q.y-3.5:
				if p.lift==0: Yard.did("climb")
				p.lift += dt
				p.velocity.y = 4.7
				to.y = old.y + dt*4.7
				p.at_wall = true
			to.x = old.x
			to.z = old.z
	for h in hurdles:
		var delta: float = old.z-h.position.z
		if absf(delta)>0.67: continue
		if to.y<0.58 and old.y>-.45 and absf(to.z-h.position.z)<.32:
			to.z = h.position.z + (.32 if delta>=0 else -.32)
			p.velocity.z = 0
		elif delta>0 and to.z<=h.position.z and to.y>1.45:
			Yard.did("high jump")
	for wall in gates:
		var q: Vector3 = wall.node.position
		if not wall.done and to.z<q.z+0.45:
			if (p.kind=="Ghost" and p.phase>0) or p.buried():
				wall.done = true
				_finish_item(wall)
				Yard.did("hidden way")
			else:
				to.z = q.z+0.45
				p.velocity.z = maxf(p.velocity.z,0)
	var prior := p.ground
	p.ground = -1
	if land>=0 and to.y<=high and p.velocity.y<=0:
		to.y = high
		p.ground = land
		if prior<0:
			if discs[land].moving: Yard.did("moving platform")
			if not Lib.dark: art.land(to,p.velocity.y)
			if p.velocity.y < -12: Yard.did("hard landing")
		p.velocity.y = 0
	p.position = to

func _physics_process(dt: float):
	if Yard.ended: return
	if wait>0:
		wait -= dt
		if wait<=0:
			if cleared:
				part += 1
				earned = 0
				tries = 0
			if part >= PARTS:
				Yard.over(true,"Rang the sun awake")
				return
			if part==1:
				for b in pins:
					b.visible = false
					b.freeze = true
			_begin()
		else:
			if task=="dawn" and cleared:
				cam.fov = 56.
				cam.position = home-home.normalized()*(10.9+1.3*(2.6-wait))+Vector3.UP*3.5
				cam.look_at(home+Vector3.UP*3.6)
			elif not eye:
				cam.position += cam.basis.z*dt*.66
			if not Lib.dark:
				art.rest(self,dt)
				hud.update_view(self)
		return
	age += dt
	flash -= dt
	flinch -= dt
	if task == "raft":
		for i in discs.size():
			var d: Dictionary = discs[i]
			if d.moving:
				var x: float = d.at.x + (1.3+hard*0.7)*sin(age*(1.2+hard)+i*2)
				if player.ground == i: player.position.x += x-d.node.position.x
				d.node.position.x = x
				goal[i-1].node.position.x = x
				Yard.spots[str(i)].pos.x = x
	player.tick(dt,yaw,self)
	if song:
		if player.jumped: song.play("jump",int(4.-player.height*3),-21.)
		elif player.strike: song.play("swish",int(4.-player.height*4),-17.)
	if player.position.y < -2.9 or (discs.size()>1 and player.ground<0 and player.velocity.y < -17):
		_fail("Over the edge")
	if player.melting>=1: _fail("Melted in the sun")
	if wait<=0 and hunter: _hunt(dt)
	if wait<=0:
		_play(dt)
	if wait<=0:
		_camera(dt)
	if not Lib.dark:
		art.animate(self,dt)
		hud.update_view(self)

func _camera(dt: float,snap := false):
	var stick := Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= stick.x*dt*2.96
	pitch = clampf(pitch-stick.y*dt*1.95,-1.16 if eye else -0.94,0.82 if eye else 0.05)
	var p := player.position
	if eye:
		view = p+Vector3.UP*maxf(1.1,player.height*0.89)
		cam.position = view
		cam.rotation = Vector3(pitch,yaw,0)
	else:
		if stick.length()<0.05: pitch = lerpf(pitch,-aim,dt*1.25)
		var want := p + Vector3.UP*(player.height*0.54+0.36)
		view = want if snap else view.lerp(want,1.0-exp(-lag*dt))
		var above := clampf(-pitch+0.14,0.21,1.23)
		if task=="keeper":
			var offset := hunter.position-p
			view = view.lerp(p+offset*.36+Vector3.UP*1.25,1.0-exp(-7.*dt))
			above = maxf(above,0.69)
			distance = maxf(distance,8.45)
		cam.position = view + Vector3(0,sin(above),cos(above)).rotated(Vector3.UP,yaw)*distance
		cam.rotation = Vector3(-above+0.092,yaw,0)
		for wall in gates:
			if wall.done or cam.position.z>wall.node.position.z: continue
			var along: float = (p.z-wall.node.position.z)/maxf(.01,p.z-cam.position.z)
			var head := p+Vector3.UP*player.height
			if head.lerp(cam.position,along).y<3.75:
				cam.position = head.lerp(cam.position,maxf(.04,along-.12))

func _play(dt: float):
	var g: Dictionary = goal[selected]
	var near := gap(player,target())
	var hit := player.strike
	var grab := Input.is_action_pressed("x")
	var p := player.position
	var diff := absf(p.y-target().position.y)
	match task:
		"pins","lights","tide","torches","watch":
			if task=="torches" and deadline>0:
				time_left = deadline-age
				if time_left<=0: _fail("The fire went out"); return
			for j in goal.size():
				var item: Dictionary = goal[j]
				if item.done: continue
				var dist := gap(player,item.node)
				if task=="pins":
					if (hit and player.reaches(item.node) and p.y<2.45) or (player.kind=="Marble" and dist<1.1 and player.velocity.length()>3.0):
						var b: RigidBody3D = pins[j]
						b.freeze = false
						var away: Vector3 = item.node.position-p
						away.y = 0
						if away.length()<0.01: away = player.face
						b.apply_impulse(away.normalized()*8.5+Vector3.UP*4.1,Vector3.UP*0.69)
						Yard.did("topple")
						Yard.did("hit")
						if player.kind=="Marble": Yard.did("roll a ball")
					else: continue
				elif task=="torches":
					if not grab or dist>1.9 or absf(p.y)>1.9: continue
					if deadline<=0:
						deadline = age+(11.0-4.2*hard)*6.6/player.speed
						Yard.did("timed switch")
					Yard.did("light")
				else:
					if player.kind=="Magnet" and hit and dist<=player.reach:
						if not Lib.dark: art.pull(item.node.position,player)
						Yard.did("take")
					elif dist>1.32 or absf(p.y)>2.4: continue
				if count==0: Yard.did("choose the way")
				_finish_item(item)
				if wait>0: return
				if task=="torches" and count==need-1: time_left = deadline-age
				break
		"race","escape","leap","climb","raft","bars":
			if rival:
				if rolling>0 or player.velocity.length()>0.3:
					rolling += dt
				var progress := rolling/deadline*(discs.size()-1)
				var i := mini(int(progress),discs.size()-2)
				var from: Vector3 = discs[i].at
				var to: Vector3 = discs[i+1].at
				rival.position = from.lerp(to,clampf(progress-i,0,1))+Vector3.RIGHT*1.6
				for h in hurdles:
					var d := absf(rival.position.z-h.position.z)
					if d<2.85: rival.position.y = 1.52*(1.-d*d/8.1225)
				rival.rotation.y = atan2(from.x-to.x,from.z-to.z)
				time_left = deadline-rolling
				if time_left<=0: _fail("Outrun"); return
			if g.kind=="barrier":
				if player.kind=="Scoop" and hit and near < player.reach:
					_finish_item(g)
					Yard.did("tool on obstacle")
					Yard.did("break")
					Yard.did("dig")
			elif task in ["leap","climb","raft"]:
				if player.ground==g.disc and (g.kind=="raft" or near<=2.85):
					_finish_item(g)
			elif near<=2.05 and diff<2.9: _finish_item(g)
		"tag":
			var t := age * (0.52+hard*0.36)
			var dir := 1.0 if ring.x>0 else -1.0
			var q := _point(8.4*dir*sin(t+0.65),7.5*sin(1.42*t-0.46))
			if flinch<=0:
				var delta := q-target().position
				target().rotation.y = atan2(-delta.x,-delta.z)
				target().position = q+Vector3.UP*absf(sin(age*5))*1.26
				if gap(player,target()) < 1.32 and absf(p.y-target().position.y)<1.84:
					credit("Caught the hopper")
					flinch = 1.5
					Yard.did("moving target")
					if wait<=0:
						ring.x *= -1
						lock = target().position
			else:
				var u := 1.-flinch/1.5
				target().position = lock.lerp(q,smoothstep(0.,1.,u))+Vector3.UP*sin(PI*u)*3.6
		"hill":
			if near<3.6 and p.y<2.4:
				hold = minf(10.0,hold+dt)
				if floori(hold)>count: credit("Held the circle")
		"deliver","dawn":
			if task=="dawn" and count==0 and grab:
				for j in 3:
					if gap(player,goal[j].node)<1.7 and j!=home_sign:
						_fail("Wrong seal"); return
			if grab and near<1.85 and diff<1.9:
				if count%2==0:
					bag = g.kind
					player.dragging = true
					Yard.did("take")
					Yard.did("carry")
				else:
					Yard.did("put down")
					if task=="deliver": Yard.did("sort")
					else:
						Yard.did("come back with it")
						Yard.did("unlock")
					bag = ""
					player.dragging = false
				_finish_item(g)
		"keeper":
			if foe_hp>0:
				if hit and player.reaches(hunter,0.91) and p.y<3.2 and flinch<=0:
					foe_hp -= 1
					flinch = 0.27
					Yard.did("hit")
					if player.kind in ["Giant","Panda"]: Yard.did("heavy strike")
					if foe_hp == foe_max/2: Yard.did("boss phase")
					credit("Hit the keeper")
					if foe_hp<=0:
						Yard.did("down a foe")
						state = "down"
						_target("key",hunter.position)
						selected = 1
			elif near<1.55 and diff<2.1: Yard.did("take"); credit("Winding key")

func _finish_item(g: Dictionary):
	g.done = true
	if g.kind not in ["torch","bell","star nest","heart nest","barrier"]: g.node.hide()
	if task=="dawn":
		selected = 3
	elif task in ["lights","pins","tide","torches","watch"]:
		var best := 1e8
		for j in goal.size():
			if not goal[j].done and gap(player,goal[j].node)<best:
				best = gap(player,goal[j].node)
				selected = j
	elif selected<goal.size()-1:
		selected += 1
	credit(g.kind)

func credit(label: String):
	count += 1
	if count>earned:
		earned = count
		Yard.gain(1.0/(PARTS*need),"%02d %s / %s" % [part+1,player.kind,label])
	flash = 0.36
	if not Lib.dark:
		art.reward(self)
		song.win(part,count%need)
	if count>=need:
		if task=="race": Yard.did("race")
		if task in ["race","torches"]: Yard.did("in time")
		if task in ["watch","escape"]: Yard.did("shake off")
		if task=="keeper": Yard.did("outplay")
		Yard.did("checkpoint")
		if Yard.health<1: Yard.heal(1-Yard.health,"New dream")
		wait = 1.05 if part<PARTS-1 else 2.6
		cleared = true

func _fail(why: String):
	if wait>0: return
	failure = why
	if song: song.play("drum",-5)
	tries += 1
	if Yard.health>0: Yard.hurt(Yard.health,why)
	Yard.died(why)
	wait = 0.94

func _hunt(dt: float):
	var d := gap(player,hunter)
	var to := player.position-hunter.position
	to.y = 0
	var boss := task=="keeper"
	var furious := boss and foe_hp<=foe_max/2
	var touch := task in ["escape","watch"]
	push -= dt
	clock -= dt
	if state=="down": return
	if d<1.8 and boss:
		var away := to.normalized() if d>.01 else Vector3.BACK
		hunter.position = (hunter.position-away*(1.8-d)).limit_length(12.5)
	if player.strike and player.reaches(hunter,.5) and player.position.y<2.2 and not boss and state not in ["sleep","stunned"] and push<=0:
		push = 1.87+hard*.48
		state = "stunned"
		clock = 1.15-hard*0.42
		flinch = 0.21
		if task!="escape": hunter.position = (hunter.position-to.normalized()*1.48).limit_length(12.9)
		Yard.did("stun")
	if state=="stunned":
		if clock<=0: state = "hunt"
		return
	if state=="sleep":
		if d < (4.8+hard*4)*clampf(player.velocity.length()/3.0,0.28,1.0) or d<1.5:
			state = "hunt"
			Yard.did("chased")
		elif d < 6.2 and player.velocity.length()>0.1 and player.velocity.length()<2.1: Yard.did("sneak")
		return
	if state=="patrol":
		patrol = spawn+_point(sin(age*0.68)*5.0,cos(age*0.91)*3.0)
		hunter.position = hunter.position.move_toward(patrol,dt*2.6)
		if d<8 or task=="hill" and hold>0:
			state = "hunt"
			Yard.did("chased")
		return
	if state=="hunt":
		if task=="escape" and rolling==0:
			if player.velocity.length()<0.3: return
			rolling = age
			Yard.did("chased")
		var speed := (2.45+hard*1.3) if not touch else player.speed*(0.62+hard*0.31)
		if boss: speed = 3.0 + 1.6*hard + float(furious)
		hunter.rotation.y = atan2(-to.x,-to.z)
		if d>(2.95 if boss else (1.23 if touch else 1.9)):
			hunter.position += to.normalized()*dt*speed
			if d>12 and not boss and not touch and task!="hill": state="patrol"
		else:
			state = "wind"
			cycle += 1
			warning = (0.53 if touch else (0.62 if furious else 0.93))-0.21*hard
			clock = warning
			if song: song.play("warn",-4)
			radius = (2.15 if touch else 2.85) if not boss else (5.0 if cycle%2 else 3.7)
			lock = hunter.position if not boss or cycle%2 else hunter.position+to.limit_length(3.2)
	elif state=="wind" and clock<=0:
		state = "slam"
		if song: song.play("drum")
		clock = 0.64 if not furious else 0.34
		if flat(player.position-lock)<radius and player.position.y < (1.15 if touch else .81) and not player.buried() and player.immune<=0 and not (player.kind=="Ghost" and player.phase>0):
			if touch: _fail("Caught"); return
			Yard.hurt(0.17+hard*0.18,"Keeper's blow" if boss else "Warden's blow")
			player.immune = 1.05
			player.velocity = to.normalized()*maxf(2.5,8-player.height*1.75)+Vector3.UP*4
			player.hurt = 0.25
			Yard.did("knocked back")
			if Yard.health<=0: _fail("Knocked out")
		else: Yard.did("dodge a strike")
	elif state=="slam" and clock<=0: state = "hunt"

