extends "res://yard/game.gd"

const Moth = preload("res://play/night_porter/moth.gd")
const Hotel = preload("res://play/night_porter/hotel.gd")
const Show = preload("res://play/night_porter/show.gd")
const H = 5.2
const UP = Vector3.UP
const F = Vector3.FORWARD
const NAMES = ["Plum","Pipkin","Coil","Hush","Clove","Fig","Nettle","Wren","Lark","Clover","Crook","Tilt","Fife","Rill","Cloud","Aster","Soot","Sol","Tuck","Moss","Haze","Thimble","Bill","Twig"]
const VALVES = ["Red","Blue","Gold"]
var hotel
var show
var me: CharacterBody3D
var cam: Camera3D
var cart: CharacterBody3D
var yaw = 0.0
var pitch = 0.285
var face = 0.0
var time = 0.0
var left = 0.0
var end = ""
var w = 14.0
var d = 14.0
var stair = 1
var rise = -1
var ramp = 1
var goods = 1
var style = 0
var rooms = []
var wings = []
var jobs = []
var lifts = []
var valves = []
var suspects = []
var chase = -1
var stolen = true
var culprit = 0
var clues = 0
var desk: Vector3
var start: Vector3
var cafe: Vector3
var boots: Vector3
var chute: Vector3
var wet: Vector3
var leak = 0
var work = {}
var marked = {}
var briefed = false
var quota = 6
var happy = 0
var loaded = []
var hand = {}
var hitched = true
var roll = 0.0
var sway = 0.0
var spill = 0.0
var quiet = false
var skidding = false
var cooldown = 0.0
var invincible = 0.0
var message = ""
var notice = 0.0
var ride = {}
var phase = ""
var timer = 0.0
var from: Vector3
var to: Vector3
var book = false
var pick = {}
var target = {}
var monsters = []
var swing = 0.0
var laundry = false
var slide_time = -1.0
var washing = -1.0
var steam = 0.0
var steam_at: Vector3
var tipped = 0.0
var brake_hint = false
var waves = []
var high_window
var pipe
var sleeper
var wash
var opening = 0.0
var dawn = 0.0
var floor_wet = false
var boiler = false
var diagnosed = false

func about() -> Dictionary:
	return {"title":"The Velvet Comet", "minutes":8, "steer":"camera", "skills":[1,2,4,5,6,7,8,9,10],
	"buttons":{"x":"ring, take, serve or operate","zl":"soft steps and cart brake","y":"park or hitch trolley","b":"swat moth","r":"dash","select":"guest book","d_left":"previous bell","d_right":"next bell"},
	"manual":"Work one night as Pip. Left stick walks, right looks. Ring X at the north desk. Match room tags to doors. 1 rooms are downstairs, 2 upstairs. X loads the cart, serves and helps. Stop and press Y to park. Y hitches or rights it. Inspect wet tiles by the ramp to learn the cellar valve. The cafe may need hot water. After sending linens down, park the cart and X to slide down. Use the freight lift for heavy loads, X calls and closes the gate. Keep corners wide or the pile tips. Hold ZL on slopes and with soup. R dashes. Take guests by the wing. Watch the wet floor and cellar steam. B swats attacking moths. Hold Select for the guest book. D-pad left or right highlights a bell, X tracks it. Win both clues from guests, match scarf and hat on a false moustache in the lobby and catch the runner with X. Wrong guesses, falls and bites hurt. Three knockouts lose the job. Fill the quota and catch the thief before dawn, then see the owner."}

func shuffled(a, r):
	a = a.duplicate()
	for i in range(a.size()-1,0,-1):
		var k = r.randi_range(0,i)
		var tmp = a[i]
		a[i] = a[k]
		a[k] = tmp
	return a

func marker(p, label, flags = {}):
	var n = Node3D.new()
	n.position = p
	add_child(n)
	Yard.thing(n,label,flags)
	return n

func body(p, radius, tall):
	var b = CharacterBody3D.new()
	b.collision_layer = 2
	b.collision_mask = 1
	b.floor_snap_length = 0.55
	b.floor_constant_speed = true
	var s = CollisionShape3D.new()
	s.shape = CapsuleShape3D.new()
	s.shape.radius = radius
	s.shape.height = tall
	s.position.y = tall/2
	b.add_child(s)
	add_child(b)
	b.position = p
	return b

func build(r: RandomNumberGenerator) -> void:
	Lib.style = "toon"
	style = r.randi_range(0,2)
	w = r.randi_range(13,15)
	d = r.randi_range(13,15)
	stair = 1 if r.randf()<0.5 else -1
	rise = 1 if r.randf()<0.5 else -1
	ramp = 1 if r.randf()<0.5 else -1
	goods = 1 if r.randf()<0.5 else -1
	start = Vector3(-stair*2,0,4.1)
	desk = Vector3(0,0,-d+3.4)
	marker(desk,"register",{"use":true})
	var guests = shuffled(NAMES,r)
	for level in 2:
		for side in [-1,1]:
			var lane = randi_lane(r)
			var bays = r.randi_range(2,3)
			var wing = {"side":side,"y":level*H,"z":lane,"bays":bays,"len":bays*6.4+2,"rooms":[]}
			wings.append(wing)
			for bay in bays:
				for sign_ in [-1,1]:
					var no = 101 + 100*level + (10 if side==1 else 0)+2*bay+int(sign_>0)
					var pos = Vector3((w+4.6+bay*6.4)*side,H*level,lane+sign_*3.7)
					var door = {"no":no,"guest":guests.pop_back(),"at":pos-Vector3.BACK*sign_*1.05,"sign":sign_,"wall":pos,"node":marker(pos,"suite "+str(no),{"use":true}),"open":0.0}
					rooms.append(door)
					wing.rooms.append(door)
	quota = 6 + roundi(3*Yard.hard)
	left = 460 - 155 * Yard.hard
	leak = r.randi_range(0,2)
	for i in 3:
		var p = Vector3((i-1)*6,-H,d+19.8)
		valves.append(marker(p,VALVES[i]+" valve",{"use":true}))
	chute = Vector3(-ramp*(w-4),H,d-1.2)
	marker(chute,"laundry slide",{"use":true})
	for s in [-1,1]:
		var p = Vector3(s*(w-4),0,-d+3.65)
		lifts.append({"at":p,"goods":s==goods,"floor":1 if s==goods else 0,"y":H if s==goods else 0.0,"node":marker(p+F*1.6,"goods lift" if s==goods else "lift",{"use":true}),"gate":1.0})
	me = body(start,0.39,1.63)
	Yard.me = me
	Yard.tall = 1.72
	cart = body(start+Vector3.BACK*1.36,0.5,1.25)
	Yard.thing(cart,"brass trolley",{"use":true,"size":Vector3(1.15,1.7,1.25)})
	cam = Camera3D.new()
	cam.fov = 63
	cam.near = 0.06
	add_child(cam)
	cam.current = true
	yaw = atan2(start.x, start.z-desk.z)
	make_jobs(r)
	roads()
	hotel = Hotel.new()
	add_child(hotel)
	hotel.construct(self,r)
	show = Show.new()
	add_child(show)
	show.setup(self)
	camera(0)
	decide()
	pick = nearby()

func randi_lane(r):
	return [0.0,d-4.5,-d+5.5][r.randi_range(0,2)]

func job(kind, p, door):
	var j = {"kind":kind,"at":p,"base":p,"door":door,"state":0,"no":door.no if door else 0,"node":null,"ready":0.0}
	jobs.append(j)
	if kind in ["Trunk","Shoes"]:
		var b = RigidBody3D.new()
		b.mass = 8
		b.collision_layer = 8
		b.collision_mask = 9
		var s = CollisionShape3D.new()
		s.shape = BoxShape3D.new()
		s.shape.size = Vector3(0.94,0.45,0.64) if kind=="Trunk" else Vector3(0.54,0.18,0.4)
		s.position.y = s.shape.size.y*0.5
		b.add_child(s)
		add_child(b)
		b.position = p+UP*0.025
		j.node = b
		Yard.thing(b,kind+" "+str(j.no),{"use":true,"good":true,"size":s.shape.size})
	else:
		j.node = marker(p,kind,{"use":true,"good":true})
	return j

func make_jobs(r):
	var down = shuffled(rooms.filter(func(o): return o.no<200),r)
	var up = shuffled(rooms.filter(func(o): return o.no>200),r)
	var n = 3 + int(Yard.hard>0.53)
	for i in n:
		var door = up.pop_back() if i%2==0 else down.pop_back()
		job("Trunk",Vector3((i-1.5)*2.35,0,d-3.2),door)
	var s = 1 if r.randf()<0.5 else -1
	cafe = Vector3(s*5,0,-d+2.4)
	boots = Vector3(-s*5,0,-d+2.4)
	wet = Vector3(ramp*(w-4),0,d-3.7)
	job("Soup",cafe+F*0.86+UP*0.982,up.pop_back())
	job("Shoes",boots+F*0.91+UP*0.94,down.pop_back())
	var c = wings[r.randi_range(0,1)]
	job("Child",Vector3((w+c.len-1.6)*c.side,0,c.z),up.pop_back())
	var a = wings[r.randi_range(2,3)]
	high_window = job("Window",Vector3((w+a.len-1.1)*a.side,H,a.z),{})
	pipe = job("Pipe",valves[leak].position,{})
	sleeper = job("Sleepwalker",Vector3(0,H,d-3.7),up.pop_back())
	wash = job("Laundry",chute,{})
	steam_at = Vector3(ramp*(w-4),-H,d+14.0)
	marker(steam_at,"steam grate",{"hurts":true})
	marker(wet,"wet tiles",{"hurts":true})
	steam = r.randf()*4
	var orders = shuffled(jobs.slice(n),r)
	for i in orders.size():
		var j = orders[i]
		j.ready = 0 if i<3 else (i-2)*r.randf_range(12,25)
		j.rung = false
		waves.append(j)
	for i in 2+roundi(Yard.hard*2):
		var t = [2,1,3,0][i]
		monsters.append(Moth.new(self,wings[t],r.randf()))
	culprit = r.randi_range(0,2)
	var scarves = shuffled(["Mint","Rose","Blue"],r)
	var hats = shuffled(["Crown","Top hat","Beret"],r)
	for i in 3:
		var p = Vector3(-stair*(w-4.5),0,(i-1)*6)
		suspects.append({"node":marker(p,"moustache",{"use":true}),"scarf":scarves[int(i==(culprit+1)%3)],"hat":hats[int(i==(culprit+2)%3)],"angle":i*TAU/3.0,"out":false})

	boiler = r.randf()<0.53
	if boiler: pipe.ready = 0

func roads():
	var a = w-4
	var b = d-4
	for k in 2:
		var tag = str(k)
		for i in [-1,0,1]:
			for j in [-1,0,1]:
				if i==0 and j==0:
					continue
				var id = tag+str(i)+"/"+str(j)
				Yard.spot(id, Vector3(a*i,k*H,b*j),3.25)
				if i==1 or i==-1:
					if j>-1: Yard.road(id,tag+str(i)+"/"+str(j-1))
				if j==1 or j==-1:
					if i>0 or i==0: Yard.road(id,tag+str(i-1)+"/"+str(j))
				if k==0 and i==-stair and j==0:
					Yard.spot("court",Vector3(-stair*2,0,0),4.0)
					Yard.road("court",id)
		var foot = Vector3(stair*(w-9.6),k*H,(d-6.6)*rise*(2*k-1))
		var key = "stairs"+tag
		Yard.spot(key,foot,1.85)
		for i in [0,stair]:
			Yard.road(key,tag+str(i)+"/"+str(rise*(2*k-1)))
		if k==0:
			for j in [-1,1]:
				for i in [0,-stair]:
					Yard.road("court",tag+str(i)+"/"+str(j))
					Yard.road(tag+str(-stair)+"/0",tag+"0/"+str(j))
	Yard.spot("flight",Vector3(stair*(w-9.6),H/2,0),2)
	Yard.road("stairs0","flight")
	Yard.road("stairs1","flight")
	for v in wings:
		var prev = str(int(v.y>1))+str(v.side)+"/"+str(int(sign(v.z)))
		for i in v.bays:
			var key = str(v.rooms[i*2].no)
			Yard.spot(key, Vector3((w+4.6+i*6.4)*v.side,v.y,v.z),3.4)
			Yard.road(prev,key)
			prev = key
	Yard.spot("ramp",Vector3(ramp*a,-H/2,d+6),3)
	Yard.road("0"+str(ramp)+"/1","ramp")
	Yard.spot("landing",Vector3(ramp*a,-H,d+16),3)
	Yard.road("landing","ramp")
	for i in 3:
		var p = valves[i].position+F*2.3
		Yard.spot(VALVES[i],p,3)
		if i>0: Yard.road(VALVES[i-1],VALVES[i])
	Yard.road("landing",VALVES[1+ramp])
	for l in lifts:
		var id = str(int(sign(l.at.x)))+"/-1"
		Yard.road("0"+id,"1"+id,"ride",func():return not ride.is_empty() and ride==l)

func ready(j):
	return briefed and (j.kind=="Trunk" or opening>=j.ready)

func choose():
	if happy>=quota: return {}
	if hand: return hand
	if loaded: return loaded[0]
	if boiler and not pipe_fixed(): return pipe
	var best = {}
	var cost = INF
	for j in jobs:
		if j.state==2 or not ready(j) or j.kind=="Soup" and boiler and not pipe_fixed(): continue
		var v = j.node.position.distance_to(me.position)
		if j.kind=="Trunk": v -= 45
		if j.kind=="Pipe":
			v = me.position.distance_to(wet) if not diagnosed else v
		if j.kind=="Window" and me.position.y>H-1: v -= 8
		if j.kind=="Laundry" and laundry: continue
		if v<cost:
			cost = v
			best = j
	return best

func task(kind, p, title, data = {}):
	return {"kind":kind,"p":p,"title":title,"data":data}

func call_for(j):
	if j.state==1:
		return task("deliver",j.door.at,"%s   /   %s  %d"%[j.kind,j.door.guest,j.no],j)
	var title = j.kind
	match j.kind:
		"Trunk": title = "Arrivals   /   load %d"%j.no
		"Pipe":
			if not diagnosed: return task("leak",wet,"Inspect leak   /   cellar ramp",j)
			title = "Cellar   /   %s valve"%VALVES[leak]
		"Child": title = "Lost chick   /   "+("East" if j.at.x>0 else "West")+" lobby"
		"Soup": title = "Cafe   /   soup for %d"%j.no
		"Shoes": title = "Shine   /   shoes for %d"%j.no
		"Window": title = ("East" if j.at.x>0 else "West")+" gallery   /   latch window"
		"Laundry": title = "Gallery   /   slide the linens"
		"Sleepwalker": title = "Gallery   /   sleepwalker"
	return task("take",j.node.position,title,j)

func decide():
	if not briefed:
		target = task("desk",desk,"Ring at reception")
	elif happy>=quota and not stolen:
		target = task("count",desk,"Report to the owner")
	elif chase>=0 or happy>=quota:
		var v = suspects[culprit]
		target = task("catch",v.node.position,"Catch the thief!" if chase>=0 else v.scarf+" scarf   /   "+v.hat,v)
	else:
		if not work or work.state==2: work = choose()
		if not work: return
		if work.kind=="Soup" and boiler and not pipe_fixed(): work=pipe
		target = call_for(work)
		if not hitched and (work in loaded or work.kind in ["Trunk","Shoes"]):
			target = task("cart",cart.position,"Right the trolley" if tipped else "Hitch the trolley")
	var p = me.position
	if slide_time>=0:
		target = task("wait",p,"Slide to the cellar")
	elif phase!="":
		target = task("wait",p,"Shut freight gate" if phase=="gate" else "Lift in motion")
	elif target.p.y>H-1 and p.y<1 or target.p.y<1 and p.y>H-1:
		if p.y<-0.8 or target.p.y<-0.8: return
		var k = int(p.y>H/2)
		var l = lifts[int(goods==1)] if loaded else lifts[int(goods==-1)]
		var stop = l.at+UP*k*H
		var foot = Yard.spots["stairs"+str(k)].pos
		if not loaded and p.distance_to(foot)<p.distance_to(stop)+4: return
		target = task("lift",stop,"Call "+("freight" if l.goods else "passenger")+" lift",l)

func wants() -> Array:
	if not target or end: return []
	var w_ = {"what":target.title,"verb":target.kind,"at":target.p,"radius":0.45}
	if phase and ride.trip or target.kind=="lift":
		w_.what = "Ride "+("freight lift" if (ride if phase else target.data).goods else "passenger lift")
		w_.far = ride_left
	elif phase in ["gate","shut"]:
		w_.what = "Close the safety gate"
		w_.far = func(): return 1.7*(1.0-ride.gate)
	if phase=="gate": w_.press="x"
	elif pick and pick.kind=="valve" and pick.data.i==leak and target.data==pipe: w_.press="x"
	elif phase=="" and me.position.distance_to(target.p)<1.88 and pick and pick.kind==target.kind:
		w_.press="y" if pick.kind=="cart" else "x"
	if hand and hand.kind=="Soup" and not phase and target.kind=="deliver":
		w_.far = func(): return me.position.distance_to(target.p)+spill*16
	return [w_]

func ride_left():
	if not phase:
		return me.position.distance_to(target.p)+absf(target.data.y-target.p.y)+H+6.0
	match phase:
		"call": return absf(ride.y-to.y)+H+5.2
		"board": return H+2.6+timer*3.1
		"gate": return H+2.6
		"shut": return H+1.4+(1-ride.gate)*1.2
		"rise": return absf(ride.y-(H-to.y))+1.4
	return maxf(0,timer*1.55)

func nearby():
	if phase: return {}
	var options = [task("desk" if not briefed or stolen or happy<quota else "count",desk,"Ring desk")]
	for l in lifts:
		options.append(task("lift",l.at+UP*H*int(me.position.y>H/2),"Call "+("freight" if l.goods else "passenger")+" lift",l))
	if briefed:
		for j in jobs:
			if j.state==2 or not ready(j): continue
			if j.state==0:
				if j.kind=="Pipe":
					if not diagnosed: options.append(call_for(j))
					for i in 3: options.append(task("valve",valves[i].position,VALVES[i]+" valve",{"i":i,"job":j}))
					continue
				if j.kind in ["Trunk","Shoes"] and (not hitched or loaded.size()>=4): continue
				if j.kind in ["Child","Sleepwalker","Soup"] and hand: continue
			elif j in loaded and not hitched: continue
			options.append(call_for(j))
		if stolen and clues==2:
			for v in suspects:
				if not v.out and (chase<0 or v==suspects[culprit]):
					options.append(task("catch",v.node.position,"Grab!" if chase>=0 else "Accuse  "+v.scarf+" "+v.hat,v))
	if not hitched and (not laundry or me.position.distance_to(chute)>2.12): options.append(task("cart",cart.position,"Right trolley" if tipped else "Hitch trolley"))
	if laundry and not hand and not hitched: options.append(task("slide",chute,"Slide to cellar"))
	var best = {}
	var near = 2.12
	for o in options:
		var dist = me.position.distance_to(o.p)
		if dist<near:
			near = dist
			best = o
	if not best and briefed:
		for door in rooms:
			if me.position.distance_squared_to(door.at)<2.1:
				return task("knock",door.at,"Knock  "+str(door.no),door)
	return best

func say(t,secs=2.6):
	message = t
	notice = secs
	show.bell()

func use(o):
	cooldown = 0.33
	var j = o.data
	match o.kind:
		"leak":
			diagnosed = true
			work = pipe
			say("Burst line!   "+VALVES[leak]+" valve in cellar",3.2)
			Yard.did("prepare")
		"knock":
			j.open = 3.9
			Yard.did("open")
			Yard.did("talk")
			say("%s   /   Room %d"%[j.guest,j.no])
		"slide":
			Yard.did("short cut")
			Yard.did("slide")
			from = me.position
			slide_time = 0
		"desk":
			if not briefed:
				briefed = true
				Yard.gain(0.05,"read guest register")
				Yard.did("talk")
				Yard.did("choose the way")
				say("Pipe burst!   Cafe closed" if boiler else "A stolen watch!   Start with the trunks.")
			else: say("SELECT   /   Guest book")
		"take":
			if j.kind=="Soup" and boiler and not pipe_fixed():
				say("No hot water!   Mend the pipe first")
				work = pipe
				return
			match j.kind:
				"Window","Laundry":
					if j.kind=="Laundry":
						laundry = true
						washing = 0
					Yard.did("push" if j.kind=="Laundry" else "lever")
					serve(j)
					return
				"Trunk","Shoes":
					j.node.freeze = true
					j.node.collision_layer = 0
					loaded.append(j)
					Yard.did("stack" if loaded.size()>1 else "carry")
					say("Tag  %d   /   %s"%[j.no,j.door.guest])
				_:
					hand = j
					spill = 0
					if j.kind=="Soup":
						Yard.did("carry")
						say("Hold ZL   /   Keep soup level")
					else:
						Yard.did("talk")
						say("Home to %s   /   %d"%[j.door.guest,j.no])
			j.state = 1
			work = j
			Yard.did("take")
		"deliver":
			j.door.open = 4.5
			Yard.did("open")
			if j in loaded:
				loaded.erase(j)
				Yard.did("sort")
				Yard.did("put down")
				var b = j.node
				b.position = j.door.at+Vector3.RIGHT*0.9+UP*0.09
				b.rotation = Vector3(0,PI if j.door.sign<0 else 0,0)
				b.collision_layer = 8
				b.freeze = false
				b.linear_velocity = Vector3.ZERO
				b.angular_velocity = Vector3.ZERO
			elif j==hand:
				hand = {}
				if j.kind!="Soup": Yard.did("guide")
				else: Yard.did("serve")
			serve(j)
		"valve":
			Yard.did("turn knob")
			if j.i==leak and diagnosed:
				Yard.did("riddle")
				serve(j.job)
			elif not diagnosed:
				say("Read the burst line at the ramp first")
			else:
				hurt(0.19,"Steam!   Wrong valve")
		"lift":
			if loaded and hitched and not j.goods:
				say("Luggage needs the freight cage")
				return
			j.trip = target.kind=="lift" and target.data==j
			ride = j
			phase = "call"
			timer = 0.55
			Yard.did("lever")
			Yard.did("choose the way")
			me.velocity = Vector3.ZERO
			from = me.position
			to = o.p+F*2.19-Vector3.RIGHT*0.46
			j.cart_from = cart.position
		"catch":
			if j!=suspects[culprit]:
				j.out = true
				hurt(0.32,"Innocent guest!   Check the clues")
				left -= 12
			elif chase<0:
				chase = 0
				Yard.gain(0.1,"unmasked the thief")
				Yard.did("riddle")
				say("False whiskers!   Catch him!")
			elif chase>0:
				stolen = false
				chase = -1
				Yard.gain(0.15,"caught the watch thief")
				Yard.did("outplay")
				say("Watch recovered!")
		"count":
			Yard.did("come back with it")
			Yard.did("in time")
			Yard.gain(0.10,"owner's dawn count")
			show.burst(desk+UP*1.88)
			end = "The watch is home"
			Yard.over(true,end)

func serve(j):
	j.state = 2
	if happy<quota: Yard.gain(0.60/quota,j.kind+" "+str(j.no))
	else: Yard.treat("Extra service")
	happy += 1
	if happy in [1,4]:
		clues += 1
		var thief = suspects[culprit]
		say("Witness   /   "+("A "+thief.scarf+" scarf!" if clues==1 else thief.hat+" and false whiskers!"),4)
		Yard.did("talk")
	else:
		say("%s   /   +1 happy guest"%j.kind)
	Yard.heal(0.08)
	show.burst(me.position+UP)
	if hand: work = hand
	elif loaded: work = loaded[0]
	else: work = {}

func hurt(amount,why):
	if invincible>0: return
	Yard.hurt(amount,why)
	invincible = 1.6
	say(why)
	if Yard.health<=0:
		Yard.died(why)
		if Yard.deaths>=3:
			end = "Last call"
			Yard.over(false,end)
			return
		me.position = start
		slide_time = -1
		phase = ""
		ride = {}
		me.velocity = Vector3.ZERO
		if hitched: cart.position = start+Vector3.BACK*1.4
		left -= 22
		say("Back at the desk   /   -22 seconds")

func elevator(dt):
	var l = ride

	timer -= dt
	match phase:
		"call":
			l.y = move_toward(l.y,to.y,2.3*dt)
			if timer<0 and is_equal_approx(l.y,to.y):
				timer = 0.83
				phase = "board"
		"board":
			l.gate = maxf(0,l.gate-3.5*dt)
			me.position = from.lerp(to,smoothstep(0.75,0.0,timer))
			if timer<0:
				phase = "gate" if l.goods else "shut"
		"gate":
			if Input.is_action_just_pressed("x"):
				Yard.did("lever")
				phase = "shut"
		"shut":
			l.gate = minf(1,l.gate+2.6*dt)
			if l.gate==1:
				phase = "rise"
				timer = 0
				Yard.did("lift")
				Yard.did("ride")
		"rise":
			l.y = move_toward(l.y,H-to.y,dt*(2.05 if l.goods else 1.38))
			me.position.y = l.y
			if is_equal_approx(l.y,H-to.y):
				phase = "leave"
				timer = 0.9
				from = me.position
				Yard.did("moving platform")
		"leave":
			l.gate = maxf(0,l.gate-4*dt)
			me.position = from+Vector3.BACK*smoothstep(0.8,0,timer)*3.28
			if timer<0:
				phase = ""
				ride = {}
				cooldown = 0.45
	l.node.position.y = l.y
	if phase in ["board","shut","rise","gate","leave"]:
		face = rotate_toward(face,PI,dt*4.8)
		me.rotation.y = face
	if hitched:
		var next = me.position+Vector3.RIGHT*1.22
		if phase=="call": next = l.cart_from
		elif phase=="board": next = l.cart_from.lerp(next,smoothstep(0.75,0,timer))
		cart.position = next
		cart.velocity = Vector3.ZERO
		cart.rotation.y = 0

func camera(dt):
	if Yard.ended==2 and me.position.distance_to(desk)<2.5:
		cam.position = desk+Vector3(-stair*2.82,2.28,4.08)
		cam.look_at(me.position.lerp(desk,0.36)+UP*0.84)
		var view = me.position-cam.position
		me.rotation.y = atan2(view.x,view.z)
		return
	if slide_time>0.45 and slide_time<2.58:
		cam.position = me.position+Vector3(0,2.68,-1.39)
		cam.look_at(me.position+UP*0.74)
		yaw = PI
		return
	var look = Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= look.x*dt*2.85
	pitch = clampf(pitch+dt*1.95*look.y,0.15,0.89)
	var focus = me.position+UP*1.32
	var back = Vector3.BACK.rotated(Vector3.RIGHT,-pitch).rotated(UP,yaw)
	var q = PhysicsRayQueryParameters3D.create(focus,focus+back*5.25,1)
	var hit = get_world_3d().direct_space_state.intersect_ray(q)
	var dist = 5.25 if hit.is_empty() or phase in ["board","leave"] else maxf(0.1,hit.position.distance_to(focus)-0.56)
	if phase in ["gate","shut","rise"]:
		cam.position = Vector3(ride.at.x-1.42,ride.y+2.17,-d+3.061)
		cam.look_at(Vector3(ride.at.x,ride.y+0.97,-d+1.26))
		return
	if phase in ["board","leave"]:
		yaw = rotate_toward(yaw,0,dt*3.6)
		pitch = move_toward(pitch,0.28,dt*1.2)
		back = Vector3.BACK.rotated(Vector3.RIGHT,-pitch).rotated(UP,yaw)
		dist = 4.0
	cam.near = minf(0.36,dist*0.24)
	cam.position = focus+back*dist
	cam.rotation = Vector3(-pitch,yaw,0)

func walk(dt):
	var stick = Input.get_vector("left","right","forward","back")
	var wish = Vector3(stick.x,0,stick.y).rotated(UP,yaw)
	floor_wet = not pipe_fixed() and me.position.distance_squared_to(wet)<8.5
	var runner = me.position.y>-0.1 and ((absf(me.position.x)<1.75 and me.position.y<1) or absf(absf(me.position.x)-(w-4))<1.5)
	if absf(me.position.x)>w:
		var t = wings[2*int(me.position.y>2)+int(me.position.x>0)]
		runner = absf(me.position.z-t.z)<1.64
	var mass = loaded.size() if hitched else 0
	quiet = Input.is_action_pressed("zl")
	var speed = (2.15 if quiet else 6.0 if Input.is_action_pressed("r") else 4.4)/(1+0.11*mass)
	if runner: speed *= 0.82
	if hand and hand.kind!="Soup": speed *= 0.75
	if hand and hand.kind=="Soup" and not Input.is_action_pressed("r"): speed = minf(speed,2.58)
	var v = me.velocity*Vector3(1,0,1)
	var delta_v = v.move_toward(wish*speed,dt*(4.4 if floor_wet else 21.0)/(1+0.3*mass))-v
	v += delta_v
	if wish.length()>0.1:
		face = rotate_toward(face,atan2(-wish.x,-wish.z),dt*7)
	if quiet and v.length()>0.5 and not brake_hint: Yard.did("sneak")
	brake_hint = quiet
	if v.dot(wish)<-1 and not skidding: Yard.did("skid")
	skidding = v.dot(wish)<-1
	if me.is_on_floor() and hitched:
		var n = me.get_floor_normal()
		if n.y<0.97 and not quiet:
			v += Vector3(n.x,0,n.z)*dt*8*(1+mass)
	me.rotation.y = face
	me.velocity = v+UP*(minf(0,me.velocity.y)-24*dt)
	me.move_and_slide()
	if hand and hand.kind=="Soup":
		var slosh = maxf(0,v.length()-2.65)*0.12+maxf(0,v.cross(delta_v).length()/dt-19)*0.012
		spill = maxf(0,spill+dt*(slosh-0.028))
		if spill>=1:
			hurt(0.2,"Scalded!")
			hand.state = 0
			hand.node.position = hand.base
			work = hand
			hand = {}
			say("Soup spilled!   Refill at cafe")
	tow(dt,v)
	if Input.is_action_just_pressed("y"):
		if hitched and v.length()>=1.0:
			say("Stop to park",0.92)
			return
		if hitched or cart.position.distance_to(me.position)<2.2:
			hitched = not hitched
			tipped = 0.0
			say("Trolley hitched" if hitched else "Trolley parked",1.2)

func pipe_fixed():
	return pipe.state==2

func tow(dt,v):
	var to_me = me.position-cart.position
	to_me.y = 0
	var dir = to_me.normalized()
	var wheel = cart.velocity*Vector3(1,0,1)
	var slope = cart.get_floor_normal() if cart.is_on_floor() else UP
	wheel += Vector3(slope.x,0,slope.z)*dt*18.0
	if hitched:
		var stretch = to_me.length()-1.35
		wheel += dir*(stretch*95+(v-wheel).dot(dir)*9)*dt
		wheel = wheel.lerp(dir*wheel.dot(dir),dt*4)
		if to_me.length()<0.78:
			wheel -= dir*dt*20
		if to_me.length()>2.6 or absf(cart.position.y-me.position.y)>2.3:
			hitched = false
			say("Snagged!   Y to hitch again")
		else:
			cart.rotation.y = atan2(-dir.x,-dir.z)
			me.velocity -= dir*maxf(0,stretch)*dt*(13+9*loaded.size())
	else:
		wheel = wheel.move_toward(Vector3.ZERO,dt*3)
	cart.velocity = wheel.limit_length(8)+UP*(minf(0,cart.velocity.y)-24*dt)
	cart.move_and_slide()
	roll = lerpf(roll,v.cross(dir).y*0.085,dt*5)
	if hitched and loaded.size()>2:
		sway = maxf(0,sway+(absf(roll)*(loaded.size()-1)*2.7-0.46)*dt)
		if sway>0.53:
			hitched = false
			tipped = sign(roll)
			for j in loaded:
				j.node.collision_layer = 8
				j.node.freeze = false
				j.node.linear_velocity = wheel*0.6+Vector3.RIGHT.rotated(UP,cart.rotation.y)*sign(roll)*1.8
				j.node.angular_velocity = Vector3(2,0,1)
				j.state = 0
			Yard.did("topple")
			loaded.clear()
			sway = 0
			hurt(0.17,"Cart tipped!   Recover the luggage")
	else: sway = 0

func cargo():
	var h = 0.34
	for j in loaded:
		j.node.transform = cart.transform*Transform3D(Basis(F,roll*h),Vector3(roll*h,h,0.02))
		h += 0.46 if j.kind=="Trunk" else 0.19
	if hand:
		if hand.kind=="Soup":
			hand.node.position = me.transform*Vector3(0,0.99,-0.61)
		else:
			var p = me.transform*Vector3(0.942,0,0.096)
			if phase: p = me.position-Vector3.RIGHT*0.815
			else:
				var space = get_world_3d().direct_space_state
				var q = PhysicsRayQueryParameters3D.create(me.position+UP*0.64,p+UP*0.64,1)
				if space.intersect_ray(q):
					p = me.transform*Vector3(-0.89,0,0.025)
				q.from = p+UP*0.68
				q.to = p-UP*0.9
				var ground = space.intersect_ray(q)
				if ground: p.y = ground.position.y
			hand.node.position = p
		hand.node.rotation.y = face
	if sleeper.state==0:
		sleeper.node.position.x = (w-5.4)*sin(time*0.27)
	for door in rooms:
		door.open = maxf(0,door.open-1.0/60.0)

func guests(dt):
	for i in suspects.size():
		var v = suspects[i]
		if v.out or not stolen and i==culprit: continue
		var old = v.node.position
		v.angle += dt*(0.59+0.11*Yard.hard if i==culprit and chase>=0 else 0.137)
		var a = v.angle
		v.node.position = Vector3(-stair*(w-8+3.5*cos(a)),0,(d-6)*sin(a))
		var diff = v.node.position-old
		v.node.rotation.y = atan2(-diff.x,-diff.z)
		if i==culprit and chase>=0:
			chase += 1
			if chase<65: cooldown = 0.15

func _physics_process(dt):
	if end: return
	time += dt
	left -= dt
	cooldown -= dt
	notice -= dt
	invincible -= dt
	swing -= dt
	book = Input.is_action_pressed("select")
	guests(dt)
	world(dt)
	if slide_time>=0:
		slide_time += dt
		face = PI
		me.rotation.y = PI
		me.velocity = Vector3.ZERO
		me.position = from.lerp(chute,smoothstep(0.0,0.46,slide_time)) if slide_time<0.46 else descend(slide_time-0.46)
		tow(dt,Vector3.ZERO)
		if slide_time>=2.93:
			slide_time = -1
			cooldown = 0.42
	elif phase: elevator(dt)
	else:
		walk(dt)
		if Input.is_action_just_pressed("x") and cooldown<=0 and not book:
			pick = nearby()
			if pick and pick.kind!="cart": use(pick)
	cargo()
	if me.position.y<-12: hurt(1,"Fell below the hotel")
	if left<=0 and not end:
		if happy>=quota and not stolen:
			Yard.gain(0.1,"owner's dawn count")
			end = "The watch is home"
			Yard.over(true,end)
		else:
			end = "Dawn on the roof"
			Yard.over(false,end)
	camera(dt)
	decide()
	if phase=="" and slide_time<0 and target and target.p.distance_squared_to(me.position)<5: pick = nearby()
	else: pick = {}

func descend(t):
	var z = clampf(4.5*t*t,0,15.25)
	return Vector3(chute.x,H-2*H*clampf((z-1.2)/12,0,1),d-1.2+z)

func world(dt):
	if briefed: opening += dt
	if not book: marked = {}
	if book and marked and Input.is_action_just_pressed("x") and marked.state<2:
		work = marked
		say(call_for(work).title,1.4)
	if book and briefed and happy<quota and chase<0 and (Input.is_action_just_pressed("d_left") or Input.is_action_just_pressed("d_right")):
		var i = jobs.find(marked if marked else work)
		var dir = 1 if Input.is_action_just_pressed("d_right") else -1
		for k in jobs.size():
			i = posmod(i+dir,jobs.size())
			var j = jobs[i]
			if ready(j) and j.state<2 and (j.state==1 or not hand or j.kind not in ["Child","Sleepwalker","Soup"]):
				marked = j
				break
	for j in waves:
		if j.rung or not ready(j): continue
		j.rung = true
		if j.ready>0 and notice<=0:
			say("Bell   /   "+call_for(j).title)
	if washing>=0:
		washing += dt
		wash.node.position = descend(washing)
		wash.node.rotation.x = 0.714 if washing>0.5 and washing<1.72 else 0.0
		if washing>1.88: washing = -1
	if Input.is_action_just_pressed("b") and swing< -0.35 and not phase:
		swing = 0.32
		if hand and hand.kind=="Soup": spill += 0.25
	for m in monsters: m.tick(dt)
	steam = fmod(steam+dt,4.4)
	if steam<0.86 and not pipe_fixed() and me.position.distance_squared_to(steam_at)<3.61:
		hurt(0.27,"Steam jet!   Watch the grate")
	dawn = smoothstep(0,46,46-left)

