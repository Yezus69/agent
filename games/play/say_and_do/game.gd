extends "res://yard/game.gd"

const Hero = preload("res://kit/hero.gd")
const Cam = preload("res://kit/cam.gd")
const Foe = preload("res://kit/foe.gd")
const Look = preload("res://kit/look.gd")
const Festival = preload("festival.gd")
const Town = preload("town.gd")
const Shelf = preload("shelf.gd")
const Screen = preload("screen.gd")
const U = Vector3.UP
var town
var r: RandomNumberGenerator
var hero
var camera
var robot = false
var things = {}
var loose = []
var cards = []
var job = {}
var target = {}
var index = 0
var held = {}
var audio
var door
var loft_heart
var pulse = 0.0
var clock = 0.0
var age = 0.0
var cooldown = 0.0
var feedback = ""
var happy = true
var fade = 0.0
var near = {}
var hud
var wolves = []
var lamp
var elapsed = 0.0
var step_id = 0
var deck
var visitors = []
var local_word = ""
var company
var seat_time = 0.0
var leave_seat
var start_side = Vector3.ZERO
var crossed = false
var wheel = 0.0
var arc = 0.0
var orbit = false
var pushed = false
var thrown = 0.0
var egg
var flip_time = 0.0
var heat = 0.0
var frames = 0
var press_left = 0.0
var order_chosen = false

func about():
	return {"title":"Bell & Bramble","minutes":7,"skills":[1,2,3,4,5,6,7,8,9,10],"steer":"camera",
		"buttons":{"x":"touch, use, take, set down or talk","a":"jump or climb","b":"punch","y":"throw","zl":"crouch","r":"sprint"},
		"manual":"Finish the errand cards and beat the flying courier to the feast bell. Read each request. Find the named district by its coloured signs. Walk or run with the left stick, look with the right. Hold R to sprint, A jumps and climbs, ZL ducks. Use X beside an object to touch it, read, talk, switch, take or set it down. Y throws what you carry. B punches. Wrong answers sting. Flip the egg when the pan sizzles. Bring the pan to the table. Approach ladders to climb for a heart. Dodge the rolling barrel and hit wolves before they bite. Three lives."}

func pick(a):
	return a[r.randi()%a.size()]

func build(rng):
	r = rng
	town = Town.new(self,r)
	robot = Yard.feel.get("eyes",false) or r.randf()<0.21
	var skin = "" if robot else Shelf.CORE[pick(["runner","runner","runner2","knight"])]
	hero = Hero.new("custom",{"model":skin,"tall":1.53,"run":4.8,"sprint":6.9,"jump":1.55,"tap":0.75,"weapon":"fists","heavy":0,"power":0.46,"bottom":-3.5,"lives":3,"ledge":true,"push":50.0,"hands":"robot" if robot else "","buttons":{"use":"","throw":"","left":"","right":""}})
	hero.position = Vector3(0,0.09,r.randf_range(0.2,1.6))
	add_child(hero)
	if robot:hero.hands = preload("hands.gd").new(hero)
	else:Festival.pack(hero)
	camera = Cam.new(hero,{"kind":"robot","speed":2.75,"fov":80.0,"tilt":-0.16} if robot else {"distance":4.35,"height":0.13,"tilt":-0.39,"speed":3.1,"fov":65.0})
	add_child(camera)
	furnish()
	Festival.feast(self)
	if town.inside or town.biome in [0,6]:
		door = preload("gate.gd").new()
		door.position = things.arch.home
		add_child(door)
		Yard.thing(door,"double door",{"use":true,"size":Vector3(4.9,3.3,0.23)})
	company = preload("company.gd").new(self)
	town.finish()
	deck = preload("deck.gd").new(self)
	cards = deck.cards
	var aim = things[cards[0].key].node.position - hero.position
	hero.face = atan2(-aim.x,-aim.z)
	hero.rotation.y = hero.face
	hero.checkpoint_face = hero.face
	camera.yaw = hero.face
	hero.view = hero.face
	camera.snap()
	var t = things[deck.food]
	anchor("empty stand",t.home-U*t.lift,t.room,Vector3(1,t.lift,1),t.stand)
	for i in 1+int(Yard.hard*2.3):
		var c = town.rooms[i+1].at
		var wolf = Foe.new("wolf",{"look":[Shelf.CORE.wolf],"run":3.1+Yard.hard*1.7,"leash":14.0,"sight":9.0,"hearing":6.5,"hearts":2.0,"does":"patrol","path":[c+Vector3.LEFT*3,c+Vector3.RIGHT*3]})
		wolf.position = c
		wolves.append(wolf)
		add_child(wolf)
	for entry in Yard.things:entry.was=entry.node.global_position
	hero.let_go.connect(lost)
	hero.died.connect(on_death)
	if not Lib.dark:
		audio=preload("sound.gd").new()
		add_child(audio)
		hero.hurt.connect(func(_share,_why):audio.play("bite"))
		hero.jumped.connect(func(_how):audio.play("step",-3))
		hud = Screen.new()
		hud.g = self
		add_child(hud)
	process_physics_priority = 15
	begin()

func furnish():
	var pool = Shelf.VISITORS.keys()
	for k in ["painting","lantern","egg","teddy bear","bench"]:
		if k in Shelf.CORE or k in Shelf.VISITORS:
			if not k in pool:pool.append(k)
	for exclude in ["pan","fried egg","egg","frying pan","stove","ladder","saucepan","heart"]:
		pool.erase(exclude)
	var common = ["sword","coin","painting","pumpkin","drum","wheel","box","lantern","cat","teddy bear","shovel","cow","guitar","kettle","bird house","watering can","strawberry"]
	var start = [0,1]
	if r.randf()<0.5:start.reverse()
	var chef = spawn("chef",0,1.82,start[0])
	spawn("table",0,0.85,start[1])
	things.table.node.rotation.y = 0
	var tint = pick([2,7])
	spawn("blue mushroom",0,0.88,tint)
	spawn("red mushroom",0,0.88,9-tint)
	local_word = pick(common)
	pool.erase(local_word)
	var f = extra(local_word,town.rooms[0])
	local_word = f.word
	chef.node.position -= (chef.node.position.normalized()*r.randf_range(0.76,1.43))
	chef.home = chef.node.position
	chef.node.rotation.y = atan2(chef.home.x,chef.home.z)
	spawn("basket",0,0.88)
	spawn("bell",0,0.92,-1,0.69)
	spawn("chair",0,1.23)
	var n = town.rooms.size()
	var plan = range(1,n)
	var ids = []
	while plan:ids.append(plan.pop_at(r.randi()%plan.size()))
	var suite = [
		[["large chest",1.02],["small chest",0.56],["sign",1.75],["barrel",1.32]],
		[["dog",0.84],["lamp",1.78],["crate",0.94],["blue star",0.55]],
		[["ball",0.56],["target",1.8],["horse",1.65],["red star",0.55]],
		[["flag",2.43],["book",0.53],["cup",0.34],["apple",0.44]]]
	for j in suite.size():
		var id = ids[j]
		for item in suite[j]:
			var k = item[0]
			var t = spawn(k,id,item[1],-1,0.68 if k in ["book","apple","cup","blue star","red star"] else 0.0,k in ["crate","ball","blue star","red star","book","cup","apple"])
			if k=="crate":rail(t)
			if k=="barrel":
				var dir = (t.home-t.room.at).normalized()
				t.node.position -= dir*1.65
				t.home = t.node.position
				t.back = t.home+dir*1.14
			if k=="small chest":
				t.node.position -= (t.home-t.room.at).normalized()*0.85
				t.home=t.node.position
			if k in ["large chest","small chest"] and not Lib.dark:
				t.lid = Lib.make(Shelf.CORE.opened,t.size.y)
				t.node.add_child(t.lid)
				t.lid.visible = false
	if r.randf()<0.5:
		swap_places(things.book,things["blue star"])
		swap_places(things.apple,things["red star"])
	if r.randf()<0.5:swap_places(things.cup,things["blue star"])
	var guest = ids.back() if n>5 else ids[1]
	var cart = spawn("cart",guest,1.04)
	var closest_slot = town.rooms[guest].slots[0]
	for off in cart.room.slots:
		if (off+cart.room.at).distance_to(cart.home)<(closest_slot+cart.room.at).distance_to(cart.home):closest_slot = off
	var pot = spawn("pot",guest,0.81,Town.SLOTS.find(closest_slot))
	pot.node.position = pot.home.lerp(cart.home,0.26)
	pot.home = pot.node.position
	spawn("key",ids[0],0.84,-1,0.63,true)
	var far = ids.duplicate()
	far.sort_custom(func(x,y):return town.rooms[x].at.length_squared()>town.rooms[y].at.length_squared())
	var stove_room = far[0]
	far.sort_custom(func(x,y):return town.rooms[x].at.distance_squared_to(town.rooms[stove_room].at)>town.rooms[y].at.distance_squared_to(town.rooms[stove_room].at))
	spawn("egg",far[0],0.43,-1,0.71,true)
	var cooker = spawn("stove",stove_room,0.92)
	var pan = spawn("pan",stove_room,0.126,-1,0.0,true)
	pan.home = cooker.home + U*cooker.size.y - cooker.node.basis.z*0.15
	pan.node.position = pan.home
	pan.node.rotation.y = cooker.yaw
	pan.lift = cooker.size.y
	pan.anchor=true
	pan.node.collision_layer=0
	egg = Node3D.new() if Lib.dark else Lib.make(Shelf.VISITORS["fried egg"],0.073)
	pan.node.add_child(egg)
	egg.position=Vector3(0,0.062,0.16)
	egg.hide()
	Yard.thing(egg,"fried egg",{"good":true,"size":Vector3(0.45,0.073,0.45)})
	for room in town.rooms.slice(1):
		while room.slots.size()>min(3,n-5+int(n==7 and room.id%2==0)):
			var k = pick(common) if common and r.randf()<0.34 else pick(pool)
			if k not in pool:k=pick(pool)
			pool.erase(k)
			common.erase(k)
			var thing = extra(k,room)
			visitors.append(thing.word)
	lamp = Look.lamp("glow",self,things.lamp.node.position+U*1.53,{"color":Color("ffcb68"),"reach":8.0,"power":7.0})
	lamp.on = false
	anchor("arch",town.rooms[0].at+Vector3.FORWARD*town.half,town.rooms[0],Vector3(5,4,0.4))

func extra(word,room):
	var e = Lib.find(Shelf.CORE.get(word,Shelf.VISITORS.get(word,"")))[0]
	var h = clamp(e.size[1],0.56,1.82)
	if word in ["sword","guitar","hammer","axe"]:h=1.36
	if word in ["coin","egg","lemon","apple","key","lamp","lantern"]:h=0.42
	var broad = max(e.size[0],e.size[2])
	var lift = 0.0
	if not e.clips and h<0.71 and broad<1.0:
		lift = 0.74
		h = min(h,0.92*e.size[1]/max(broad,0.02))
	if word in ["sword","guitar","hammer","axe","painting","shield"]:lift=0.44
	var t=spawn(word,room.id,h,-1,lift)
	if t.size.y<0.035:
		if t.model:t.model.scale.y=0.035/t.size.y
		t.size.y=0.035
		t.truth.size=t.size
	if word in ["sword","guitar","axe","painting","shield","hammer"]:
		var z = t.node.basis.z
		var y = t.size.y
		var center = t.home+z*(t.size.z*0.5+0.075)
		town.p.box(center,Vector3(maxf(t.size.x+0.2,0.72),y+0.16,0.12),"wood #633839",t.yaw,"",false)
		town.p.box(center+U*(y+0.16),Vector3(maxf(t.size.x+0.31,0.85),0.09,0.18),"metal #f3b759",t.yaw,"",false)
	return t

func swap_places(a,b):
	for k in ["room","home","yaw","stand"]:
		var old = a[k]
		a[k]=b[k]
		b[k]=old
	for t in [a,b]:
		t.node.position=t.home
		t.node.rotation.y=t.yaw

func anchor(word,at,room,size,b=null):
	if not b:
		b = Node3D.new()
		add_child(b)
	b.position=at
	Yard.thing(b,"stand" if word=="empty stand" else word,{"size":size,"use":true})
	things[word]={"word":word,"node":b,"room":room,"truth":Yard.things.back(),"size":size,"home":at,"lift":0.0,"model":null,"anchor":true}

func rail(t):
	var v = (t.room.at-t.home).normalized()
	var s = v.cross(U)
	t.dest = t.home+v*2.55
	for j in [-1,1]:
		town.p.beam(t.home+s*j*0.37,t.dest+s*j*0.37,0.065,0.035,"metal #ab8250")
	town.p.rug(t.dest,Vector2(1.43,1.43),Color("ffc83d"),t.yaw)
	t.node.lock_rotation = true
	t.node.mass = 10.0
func spawn(word,i,h,slot=-1,lift=0.0,movable=false):
	var room = town.rooms[i]
	var off = room.slots.pop_at(r.randi()%room.slots.size()) if slot<0 else Town.SLOTS[slot]
	if slot>=0:room.slots.erase(off)
	var e = Lib.find(Shelf.CORE.get(word,Shelf.VISITORS.get(word,"")))[0]
	var size = Vector3(e.size[0],e.size[1],e.size[2])
	var k = min(h/max(0.001,e.get("body",size.y)),2.06/max(size.x,size.z))
	size *= k
	var at = room.at+off
	var body = RigidBody3D.new() if movable else StaticBody3D.new()
	if movable:
		body.freeze = true
		body.continuous_cd = true
		body.mass = 0.65
		body.angular_damp = 2.5
	body.collision_layer = 8 if movable else 1
	body.collision_mask = 1 if movable else 0
	body.position = at + U*lift
	body.rotation.y = atan2(off.x,off.z)
	var col = CollisionShape3D.new()
	if word=="ball":
		col.shape = SphereShape3D.new()
		col.shape.radius = size.y/2
	else:
		col.shape = BoxShape3D.new()
		col.shape.size = size.max(Vector3.ONE*0.035)
		if word=="dog":col.shape.size=Vector3(0.45,0.78,0.65)
		if word=="flag":col.shape.size=Vector3(0.28,2.37,0.28)
		if word=="chair":col.shape.size.y*=0.53
	col.position.y = size.y*0.5
	body.add_child(col)
	add_child(body)
	var model = null
	if not Lib.dark:
		model = Lib.make(e,k*e.get("body",e.size[1]))
		body.add_child(model)
		if e.clips:Lib.play(model,"idle")
	var stand = null
	if lift>0:
		stand = StaticBody3D.new()
		var surface = CollisionShape3D.new()
		surface.shape = CylinderShape3D.new()
		surface.shape.radius = 0.53
		surface.shape.height = lift
		surface.position.y=lift*0.5
		stand.position=at
		stand.add_child(surface)
		add_child(stand)
		town.p.turned(at,[[0.53,0],[0.53,0.11],[0.4,0.15],[0.4,lift-0.12],[0.53,lift-0.1],[0.53,lift]],town.trim,12,false)
	var t = {"stand":stand,"node":body,"word":word,"room":room,"model":model,"size":size,"home":body.position,"yaw":body.rotation.y,"lift":lift}
	things[word] = t
	Yard.thing(body,word,{"use":true,"size":size,"good":true})
	t.truth = Yard.things.back()
	if movable:loose.append(t)
	return t

func begin():
	job = cards[index]
	target = things[job.key]
	age = 0.0
	elapsed = 0.0
	step_id = 0
	crossed = false
	start_side = Vector3.ZERO
	wheel = 0.0
	if job.verb=="circle":
		orbit=false
		arc=0
		wheel = atan2(hero.position.z-target.home.z,hero.position.x-target.home.x)
	if job.verb=="follow":
		var room = town.rooms[pick(target.room.exits.values())]
		company.path = company.route(target.room,room)
	if job.verb=="lead":company.path=[]
	if index==deck.finale:company.fly()

func current():
	if job.source and not held and thrown<=0:return things[job.source]
	return target

func wants() -> Array:
	if Yard.ended or not job:return []
	var t = current()
	var button = job.button
	var v = job.verb
	var at = t.node
	var hidden = not t.truth.seen
	if t!=target:
		button="x"
		v="take"
	var d = gap(t)
	var press = d<1.8 and cooldown<=0.02
	var radius = 0.85
	if not hidden:
		match v:
			"flip":press = d<1.91 and heat>=2.6
			"stand","jump":
				press = d<2.4 and hero.is_on_floor()
				radius=0.13
				if v=="jump" and start_side!=Vector3.ZERO:
					at=t.node.position-start_side*1.0
			"hide":
				at=t.back
				press=d<1.85
				radius=0.12
			"circle":
				var aim=wheel+(signf(arc if abs(arc)>0.16 else 1.0)*PI/4 if orbit else 0.0)
				at=t.home+Vector3(cos(aim),0,sin(aim))*1.61
				radius=0.22
			"through":at=t.home+(Vector3.FORWARD if crossed else Vector3.BACK)*1.1
			"hit":press=d<1.65
			"throw":press=d<4.3 and thrown<=0
			"push":press=d<1.75 and not pushed
			"look":radius=0.95
			"lead","follow","wait":radius=0.45
	var w = {"what":str(index+1)+" "+v+" "+t.word,"verb":v,"at":at,"radius":radius,"hidden":hidden}
	if button and press:w.press = button
	if v=="circle":
		w.far=func():return abs(gap(target)-1.6)+1.6*maxf(0,TAU-abs(arc))
	if v=="through":w.what+=" across" if crossed else " enter"
	if v=="throw":
		w.far=func():return things.ball.node.position.distance_to(target.node.position+U) if thrown>0 else maxf(0,gap(target)-3.4)+4.6
	if v=="lead":
		w.far=func():return 0.65*hero.position.distance_to(target.home)+0.35*company.dog.node.position.distance_to(target.home)
	if v=="flip":
		w.far=func():return maxf(0.0,gap(target)-1.45)+maxf(0,2.6-heat)*4
	if v=="wait":
		w.far=func():return maxf(0.0,gap(target)-1.5)+maxf(0,1.9-elapsed)*4
	if v=="push":
		w.far=func():return maxf(0.0,gap(target)-1.5)+target.node.position.distance_to(target.dest)
	return [w]

func flat(v):
	return Vector3(v.x,0,v.z)

func gap(t):
	return flat(hero.position-t.node.position).length()

func closest():
	var best = 2.18
	var res = {}
	for t in things.values():
		if (t.word=="stove" and not things.pan.anchor) or t==held or t.get("anchor",false) or t.get("done",false):continue
		var v = t.node.position-hero.position
		if abs(v.y)>1.95 or v.length_squared()>9.0:continue
		v.y = 0
		var d = v.length()+0.18*(1.0-v.normalized().dot(hero.forward()))
		if d<best:
			res = t
			best = d
	return res

func say(line,ok=true):
	feedback = line
	happy = ok
	fade = 1.7

func wrong(t):
	if audio:audio.play("wrong")
	say("That is the "+t.word+".",false)
	if hero.mode!="dead":
		Yard.hurt(0.058,"wrong thing")
		if Yard.health<=0:hero.die("wrong answer")
	cooldown = 0.62

func on_death(_why):
	say("Try again!  Back at "+town.nearest(hero.checkpoint).name+".",false)
	if job.verb=="lead":
		company.path = company.route(town.nearest(company.dog.node.position),town.nearest(hero.checkpoint))
	if job.verb=="jump":
		start_side=Vector3.ZERO

func lost(body,_how):
	held = {}
	body.freeze = false

func take(t):
	held = t
	hero.hands.take(t.node)
	if robot:hero.hands.right = t.node
	else:Yard.did("take")
	Look.burst("shine",t.node.position+U*0.25)
	cooldown=0.37

func release(at,v,place=false):
	var b = held.node
	hero.hands._free(b,v)
	hero.hands.holds = null
	hero.hands.right = null
	b.rotation = Vector3.ZERO
	b.position = at
	b.linear_velocity = v
	b.freeze = place
	if place:
		held.done = true
		b.collision_layer=0
	held = {}

func complete():
	var t = target
	var w = t.word
	var v = job.verb
	var line = ""
	var anim = "use"
	if audio:audio.play("chord" if v=="ring" else "bell" if v=="wait" else "stamp")
	match v:
		"talk","read":
			if t.model and v=="talk":Lib.play(t.model,"wave")
			if v=="talk":Yard.did("talk")
		"open","shut":
			if not Lib.dark:
				t.model.visible = v=="shut"
				t.lid.visible = not t.model.visible
			if v=="open":
				Yard.did("open")
				Yard.did("chest")
				Look.burst("sparks",t.node.position+U*t.size.y)
		"switch":
			lamp.on = true
			Yard.did("light")
			Look.burst("magic",t.node.position+U*1.45)
		"crack":
			var raw = held.node
			release(t.home+U*0.94,Vector3.ZERO,true)
			raw.hide()
			Yard.forget(raw)
			egg.show()
			heat = 0
			Yard.did("crack")
			line="The egg is sizzling!"
		"flip":
			flip_time=0.63
			Yard.did("flip")
			Yard.did("cook")
			line="A perfect fried egg!"
		"take":
			take(t)
			anim=""
		"put","give","sort":
			var pos = t.node.position + U*(t.size.y+0.015)
			if v=="put" and job.source=="pan":
				pos+=Vector3(0,0.016,0)
				Yard.did("serve")
			elif v=="put":
				pos += Vector3(-0.42 if job.source==deck.food else 0.42,0.01,0)
				Yard.did("serve")
			elif v=="give":
				pos=t.node.position+U*0.85-0.225*t.node.basis.z
				if held.model:held.model.scale=Vector3.ONE*0.54
				if t.model:Lib.play(t.model,"cheer")
				Yard.did("helped")
			else:
				pos+=Vector3(0.21 if job.source=="red star" else -0.21,-0.34,0)
				Yard.did("sort")
			if t.room.id==0:Yard.did("come back with it")
			release(pos,Vector3.ZERO,true)
			Yard.did("put down")
			line=job.source.capitalize()+" delivered!"
		"catch":
			if company.walks:Yard.did("moving target")
			company.rest()
		"follow","lead":
			company.rest()
			if v=="lead":Yard.did("guide")
		"return":
			line="Right where the "+deck.food+" was!"
		"hit","throw","jump","stand","through","hide","circle":
			anim=""
			if v=="hide":Yard.did("hide")
			if v=="through" and town.links.size()>=town.rooms.size():Yard.did("choose the way")
			if v=="throw":Yard.did("throw at")
			if v=="hit":Yard.did("hit")
		"push":Yard.did("push")
		"wait":Look.burst("magic",things.bell.home+U)
		"sit":
			leave_seat=hero.position
			hero.stop()
			hero.put(t.home-t.node.basis.z*0.36+U*0.12,t.yaw)
			hero.look.play("sit_chair",1.15)
			seat_time=1.12
			anim=""
		"ring":
			Yard.did("outplay")
			Yard.did("in time")
			anim="cheer"
	if w in deck.CLUES and deck.CLUES[w] in job.line.to_lower():Yard.did("riddle")
	Yard.gain(1.0/cards.size(),v+" "+w)
	if line=="":line=pick(["That's the "+w+"!","Yes, the "+w+"!","Well done!  "+w.capitalize()+"!"])
	say(line)
	Look.burst("shine",t.node.position+U*t.size.y)
	if anim:hero.look.act(anim,0.38)
	var back = town.nearest(hero.position).at+U*0.1
	if back.distance_to(hero.checkpoint)>6:
		hero.checkpoint=back
		Yard.did("checkpoint")
	if job.part==job.length and Yard.health<1:hero.heal(0.04,"errand")
	index += 1
	cooldown = 0.45
	press_left=0
	if index==cards.size():
		Look.burst("confetti",t.node.position+U*1.4)
		say("The feast is ready!")
		Yard.over(true,"Feast day!")
	else:
		begin()

func use():
	if job.verb=="take" and deck.stars and job.key=="blue star" and not order_chosen and near and near.word in ["blue star","red star"]:
		order_chosen=true
		if near.word=="red star":
			cards[index].key="red star"
			cards[index+1].source="red star"
			cards[index+2].key="blue star"
			cards[index+3].source="blue star"
			target=near
	if near and near.word==current().word:
		if near!=target:
			take(near)
			say("Got the "+near.word+" back.")
		elif job.button=="x":
			if job.verb=="flip" and heat<2.6:
				say("Too soon! Wait for the sizzle.",false)
				return
			if job.verb=="look":
				var d = target.node.position+U*target.size.y*0.5-camera.position
				if d.normalized().dot(-camera.global_basis.z)<0.68:
					say("Turn to face the "+target.word+".",false)
					return
			if job.verb=="push":
				if not pushed:
					pushed=true
					target.node.freeze=false
					hero.look.act("push",0.85)
				return
			complete()
		elif not held:say("Yes, the "+near.word+".  "+job.hint+"!")
	elif held:
		if near:wrong(near)
		else:
			release(hero.position+hero.forward()*0.76+U*0.63,Vector3.ZERO)
			Yard.did("put down")
			cooldown=0.35
	elif near:wrong(near)

func toss():
	var pos = hero.position+U*1.28
	var v = hero.forward()*8.5+U*3.3
	if job.verb=="throw" and gap(target)<5.2:
		var aim = target.node.position+U*1.02
		var dir = flat(aim-pos).normalized()
		pos += dir*0.42
		var dt = clampf(pos.distance_to(aim)/8.0,0.23,0.56)
		v = (aim-pos)/dt+U*12*dt
		thrown = 1.05
	else:pos+=hero.forward()*0.66
	release(pos,v)
	hero.look.act("throw",0.5)
	Yard.did("throw")
	cooldown=0.39

func active(dt):
	var v = job.verb
	var d = gap(target)
	var point = target.node.position
	var dif = hero.position-point
	if v=="throw" and thrown>0:
		thrown-=dt
		if things.ball.node.position.distance_to(point+U*0.95)<0.83:
			thrown=0.0
			Look.burst("sparks",point+U)
			complete()
		return
	if v=="push" and pushed:
		var dest = target.dest-point
		if dest.length()<0.11:
			target.node.freeze=true
			pushed=false
			complete()
		else:
			target.node.linear_velocity=dest.normalized()*2.7
		return
	if cooldown>0:return
	if press_left>0 and (near or held) and flip_time<=0:
		press_left=0
		use()
		return
	if Input.is_action_just_pressed("y") and held:
		toss()
		return
	match v:
		"return","go":
			if d<1.56 and abs(dif.y)<1.56:complete()
		"stand":
			if hero.is_on_floor() and d<0.73 and abs(dif.y-target.size.y)<0.13:complete()
		"jump":
			if hero.is_on_floor() and d>0.8:start_side=flat(dif).normalized()
			if start_side==Vector3.ZERO:start_side=flat(dif).normalized()
			if dif.y>target.size.y-0.05 and d<0.72 and not hero.is_on_floor():crossed=true
			if crossed and d<2.25 and flat(dif).dot(start_side)<-0.39:complete()
			elif hero.is_on_floor() and d>1.1:crossed=false
		"wait":
			elapsed = elapsed+dt if d<1.85 else 0.0
			if elapsed>=1.9:complete()
		"lead":
			if d<1.93 and company.dog.node.position.distance_to(point)<3.35:complete()
		"follow":
			if company.path.is_empty() and d<2.8:complete()
		"hit":
			if d<1.77 and hero.fight.now and hero.fight.t>=hero.fight.now.wind and hero.fight.t<=hero.fight.now.wind+hero.fight.now.hit:
				if hero.fight.toward.dot(-flat(dif).normalized())>0.26:
					Look.burst("sparks",point+U)
					complete()
		"circle":
			var angle = atan2(dif.z,dif.x)
			if d<2.65 and d>0.49 and abs(dif.y)<1.15:
				if orbit:arc += wrapf(angle-wheel,-PI,PI)
				orbit=true
				step_id=mini(100,roundi(100*abs(arc)/TAU))
				if abs(arc)>TAU-0.09:complete()
			else:orbit=false
			wheel=angle
		"hide":
			if hero.low and flat(hero.position-target.back).length()<0.94:complete()
		"through":
			if abs(dif.x)<2.37 and abs(dif.z)<1.8 and abs(dif.y)<1.5:
				if dif.z>0:crossed=true
				elif crossed:complete()

func _physics_process(dt):
	if Yard.ended or not hero or not job:return
	clock += dt
	frames+=1
	age += dt
	cooldown -= dt
	fade -= dt
	company.step(dt)
	if door:door.step(dt,self)
	if loft_heart and loft_heart.visible and hero.position.distance_to(loft_heart.position)<1.15:
		loft_heart.hide()
		Yard.treat("heart")
		hero.heal(0.46,"loft heart")
		say("A heart for the climb!")
		Look.burst("heal",hero.position+U)
	if audio and hero.is_on_floor():
		pulse+=dt*flat(hero.velocity).length()
		if pulse>2.15:
			pulse=0.0
			audio.play("step",-15)
	if job.verb=="flip":
		heat+=dt
		if heat>=2.6 and heat-dt<2.6:
			if audio:audio.play("bell")
			Look.burst("sparks",things.pan.home+U*0.1)
		if heat>9.0 and gap(target)<2.2:
			hero.take_hit(0.08,null,"hot oil",0)
			heat=3.0
	if flip_time>0:
		flip_time=maxf(0,flip_time-dt)
		var k=1.0-flip_time/0.63
		egg.rotation.x=TAU*k
		egg.position.y=0.062+3.85*k*(1-k)
		if flip_time<=0:
			things.pan.anchor=false
			things.pan.node.collision_layer=8
	if seat_time>0:
		seat_time-=dt
		if seat_time<=0:
			hero.put(leave_seat)
			hero.stop(false)
	if frames%9==0:
		for t in loose:
			if t!=held and not t.get("done",false):
				var b=t.node
				if b.position.y < -1.65 or (not b.freeze and town.nearest(b.position).at.distance_to(b.position)>12.6):
					b.freeze=true
					b.position=t.home
					b.rotation=Vector3(0,t.yaw,0)
	if hero.mode in ["dead","stun","off"] or Yard.ended:return
	press_left-=dt
	if Input.is_action_just_pressed("x"):press_left=0.15
	if (not Lib.dark and frames%5==0) or press_left>0:near=closest()
	active(dt)
