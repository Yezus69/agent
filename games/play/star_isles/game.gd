extends "res://yard/game.gd"

const Pilot := preload("res://play/star_isles/pilot.gd")
const Islands := preload("res://play/star_isles/pageant.gd")
const Deeds := preload("res://play/star_isles/deeds.gd")
const Card := preload("res://play/star_isles/card.gd")
const Cam := preload("res://kit/cam.gd")
const Look := preload("res://kit/look.gd")
const Boss := preload("res://kit/boss.gd")
const FINISH := Vector3(0,0,12)
const COATS := [
	["cel","noon","clear"],["painted","morning","petals"],["clay","candy","clear"],
	["console","afternoon","leaves"],["real","sunset","clear"],["painted","night","fireflies"],
	["lowpoly","winter","motes"],["real","desert","dust"],["cel","dusk","fireflies"]]
var hub: Islands
var land: Islands
var hero: Pilot
var cam: Cam
var jobs: Deeds
var screen: Card
var chimes = preload("res://play/star_isles/chimes.gd").new()
var boss: Boss
var manifest := []
var parcels := []
var stars := 0
var stamped := [false,false,false]
var gates := [0,4,9]
var quota := 16
var place := -1
var home := {}
var flight := -2
var travel := 0.0
var select_time := 0.0
var plan := 0
var target := 0
var topic := ""
var line := ""
var timer := 0.0
var toast := ""
var toast_time := 0.0
var ended := 0.0
var age := 0.0
var phrasing := 0
var featured := ""
var medal: Node3D
var basket: Node3D
var sparkle := 0.0

func about() -> Dictionary:
	return {"title":"Airmail • The Lost Constellation", "minutes":12, "skills":[1,2,3,4,5,6,7,8,9,10], "steer":"camera",
	"manual":"The North Wind blew our stars away! Post each parcel on a flight pad of its colour. More stars let you send more mail. Visit open isles in any order. Each has five stamps. Meet your star quota and post all three gifts, then take the gold arch at the station to beat the Wind. Hold D-pad up for the flight book. Hold Y to change errands. Match the number above your goal. Hold Select to fly home. Keep stamps if you fall. Move with the left stick and look with the right. A jumps, hold it to jump higher. Link three running jumps, kick off walls or scramble up ledges. Reverse and jump for a side flip, crouch and jump for a backflip or slide and jump for distance. R dives in flight. Roll just before landing to survive a drop. ZL stamps from the air. Swim up with A, down with ZL. Hit angry beasts with B and jump their shock waves. X picks things up and uses them. B throws. Jump over rotating red arms. Beware of long falls and the red attack marks.",
	"buttons":{"a":"jump, climb or swim up","x":"post, carry or use","b":"strike or throw","r":"roll or dive","zl":"crawl, slide, stamp or swim down","zr":"heavy strike","l":"lock on","y":"hold for next request","d_up":"hold to read flight book","select":"call home balloon"}}

func build(r: RandomNumberGenerator):
	quota = 16+roundi(10*Yard.hard)
	var bag := range(Islands.THEMES.size())
	var people := range(Pilot.PILOTS.size())
	var sky := range(COATS.size())
	hub = Islands.new()
	add_child(hub)
	var gardening := RandomNumberGenerator.new()
	gardening.seed = r.randi()
	hub.start(gardening,{"style":"toon"})
	hub.garden()
	home = {"seed":r.randi(),"actor":people.pop_at(r.randi()%people.size()),"sky":r.randi()%3,"id":-1}
	for i in 8:
		var id: int = bag.pop_at(r.randi()%bag.size())
		var port: Dictionary = hub.ports[i]
		var post := Node3D.new()
		post.position = port.at
		hub.add_child(post)
		Yard.thing(post,"balloon to "+Islands.THEMES[id][0],{"use":true,"size":Vector3(3,3,3)})
		var label := hub.tag(port.at+Vector3.UP*2.65,"",Color.WHITE,true)
		manifest.append({"id":id,"seed":r.randi(),"actor":people.pop_at(r.randi()%people.size()),"sky":sky.pop_at(r.randi()%sky.size()),"port":post,"label":label,"band":port.band,"won":[],"state":{},"first":r.randi()%3})
	manifest.append({"seed":r.randi(),"actor":r.randi()%9,"sky":8,"id":-2})
	var finish := Node3D.new()
	finish.position = FINISH
	hub.add_child(finish)
	Yard.thing(finish,"North Wind arch",{"use":true,"size":Vector3(4,4,2)})
	home.label = hub.tag(FINISH+Vector3.UP*2.6,"",Color.GOLD,true)
	for i in 3:
		var p := RigidBody3D.new()
		p.position = Vector3([0,-3,3][i],0.12,[1.7,0,0][i])
		p.set_meta("home",p.position)
		p.set_meta("colour",i)
		p.collision_layer = 8
		p.collision_mask = 9
		p.mass = 4.0
		var shape := CollisionShape3D.new()
		shape.shape = BoxShape3D.new()
		shape.shape.size = Vector3(0.81,0.71,0.81)
		shape.position.y = 0.36
		p.add_child(shape)
		if not Lib.dark:
			p.add_child(Lib.make("holiday_bits/present_a_"+Islands.COLOURS[i],1.05))
		hub.add_child(p)
		p.add_to_group("carry")
		parcels.append(p)
		Yard.thing(p,Islands.COLOURS[i]+" parcel",{"good":true,"use":true})
	home.things = Yard.things
	screen = Card.new()
	add_child(screen)
	add_child(chimes)
	process_physics_priority = -2
	_arrive(-1)

func _arrive(index: int):
	age = 0
	timer = 0
	select_time = 0
	if is_instance_valid(basket):
		basket.free()
	if hero:
		hero.free()
		cam.free()
	if land and land != hub:
		if jobs:
			jobs.leave()
		land.free()
	jobs = null
	place = index
	hub.visible = place == -1
	Yard.things = home.things if place == -1 else []
	Yard.spots = {}
	Yard.here = ""
	var row: Dictionary = home if place < 0 else manifest[place]
	var r := RandomNumberGenerator.new()
	r.seed = row.seed
	var lens := RandomNumberGenerator.new()
	lens.seed = row.seed+7
	if place == -1:
		featured = ""
		land = hub
		_plan()
		_labels()
	else:
		land = Islands.new()
		add_child(land)
		land.start(r,{"style":"toon"})
		if place == 8:
			land.arena()
		else:
			land.peak = Deeds.BOOK[row.id][0]
			land.islands(row.id)
	hero = Pilot.new(row.actor)
	hero.position = land.landing + Vector3.UP*0.12
	add_child(hero)
	chimes.arrive(row.id,hero)
	hero.safe = 0.28
	hero.died.connect(func(why): message("Back to the flag!  "+why))
	hero.picked.connect(func(_p): Yard.did("take"))
	if Yard.health<1:
		hero.heal(1.0,"fresh flight")
	phrasing = row.seed%3
	var first := place in range(8) and lens.randf()<0.1
	cam = Cam.new(hero,{"kind":"first","tilt":-0.15} if first else {"distance":lens.randf_range(4.1,6.2),"height":lens.randf_range(0.36,1.0),"lag":lens.randf_range(0.06,0.21),"tilt":-0.32,"fov":lens.randf_range(60,72),"drift":lens.randf_range(0.3,1.15)})
	add_child(cam)
	cam.far = 215
	if place == 8:
		boss = Boss.new("ogre",{"look":["ultimate_monsters/yeti"],"title":"The North Wind","hearts":18.0+roundf(16*Yard.hard),"arena":16.0,"tall":4.5,"heals":false,"bleeds":"magic"})
		boss.position = Islands.ORIGIN
		boss.rotation.y = PI
		land.add_child(boss)
		boss.died.connect(_victory)
		boss.phase.connect(_phase)
	elif place >= 0:
		jobs = Deeds.new()
		land.add_child(jobs)
		jobs.start(self,row)
		featured = Deeds.TITLES[jobs.acts[jobs.chosen].kind]
		land.done()
	var coat: Array = COATS[row.sky]
	Look.dress(land,lens,{"style":coat[0],"light":coat[1],"weather":coat[2],"side":-125,"fill":1.18,"sky":"drawn","fog":0.61,"shafts":0.36})
	if not Lib.dark:
		Look.here.sky.set_shader_parameter("ground",Color("62659a") if coat[1] in ["dusk","night"] else Color("82bdde"))
		screen.start(self,lens)
		medal = Lib.make("mini_game_variety/star",1.26)
		medal.visible = false
		hero.add_child(medal)
		sparkle = 0.0
	_update_text()

func _labels():
	if Lib.dark:
		return
	home.label.text = "North Wind   %d / %d"%[stars,quota]
	for row in manifest.slice(0,8):
		var i: int = row.band
		row.label.text = Islands.THEMES[row.id][0]+"\n"+(("%d / 5"%row.won.size()) if stamped[i] else ("Post "+Islands.COLOURS[i] if stars >= gates[i] else "%d stars"%gates[i]))
		row.label.modulate = Color.WHITE if stamped[i] else Color(Islands.BADGE[i]).lightened(0.32)

func _plan():
	plan = -1
	for i in 3:
		if not stamped[i] and gates[i]<=stars:
			plan = i
			break
	target = -1
	var min_score := 100
	for i in 8:
		var row: Dictionary = manifest[i]
		if plan>=0 and row.band!=plan or plan<0 and not stamped[row.band]:
			continue
		var score: int = row.won.size()*12 + i
		if score < min_score:
			target = i
			min_score = score
	if stars >= quota and plan == -1:
		target = 8

func message(t: String):
	toast = t
	toast_time = 1.9

func _depart(which: int):
	flight = which
	travel = 0.72
	hero.stop()
	if not Lib.dark:
		basket = land.gondola()
	Yard.did("ride")
	Yard.did("choose the way")
	toast_time = 0
	if place == -1:
		Yard.things = []

func _physics_process(d: float):
	age += d
	toast_time -= d
	if ended>0:
		ended -= d
		if ended<=0:
			Yard.over(true,"The mail went through")
		return
	if flight != -2:
		travel -= d
		hero.position.y += d*7.5
		if not Lib.dark:
			basket.position = hero.position
		if travel<=0:
			_arrive(flight)
			flight = -2
		return
	if place == -1:
		_post()
	elif jobs and hero.mode != "dead":
		if Input.is_action_pressed("select"):
			select_time += d
			if select_time>0.8 or (ready_to_go() and Input.is_action_just_pressed("select")):
				_depart(-1)
		else:
			select_time = 0
		jobs.step(d)
	if not Lib.dark:
		_update_text()
		if sparkle>0:
			sparkle = maxf(0,sparkle-d)
			medal.rotation.y = 7.0*sparkle
			medal.position.y = hero.tall+0.35+0.5*sin(sparkle*PI)
			medal.visible = sparkle>0.0 and cam.s.kind!="first"

func _post():
	for p in parcels:
		if p.position.y < -9:
			p.linear_velocity = Vector3.ZERO
			p.angular_velocity = Vector3.ZERO
			p.transform = Transform3D(Basis(),p.get_meta("home"))
	if hero.mode == "dead" or age<0.25:
		return
	var carried = hero.hands.holds
	if carried:
		var band: int = carried.get_meta("colour")
		for i in 8:
			var row: Dictionary = manifest[i]
			if band!=row.band or hero.position.distance_to(row.port.position)>2.1:
				continue
			if stars<gates[band]:
				message("Post at %d stars"%gates[band])
				return
			stamped[band] = true
			hero.hands._kept.erase(carried.get_instance_id())
			hero.hands.holds = null
			carried.remove_from_group("carry")
			carried.visible = false
			carried.position = row.port.position+Vector3.UP*2
			Yard.forget(carried)
			home.things = Yard.things
			Yard.gain(0.04,Islands.COLOURS[band]+" mail posted")
			Yard.did("sort")
			Yard.did("unlock")
			message("Posted!  X to fly")
			_plan()
			target = i
			_labels()
			return
	elif Input.is_action_just_pressed("x"):
		if hero.position.distance_to(FINISH)<2.6 and stars>=quota and not false in stamped:
			Yard.did("come back with it")
			_depart(8)
			return
		for i in 8:
			var row: Dictionary = manifest[i]
			if hero.position.distance_to(row.port.position)<2.35 and stamped[row.band]:
				_depart(i)
				return

func ready_to_go() -> bool:
	return stars>=quota or manifest[place].won.size()>=ceili(quota/8.0)

func earn(index: int,title: String):
	var row: Dictionary = manifest[place]
	if index in row.won:
		return
	row.won.append(index)
	stars+=1
	if stars<=quota:
		Yard.gain(0.72/quota,title)
	else:
		Yard.treat(title)
	hero.heal(0.18,"star light")
	message("Star stamp!   "+title)
	chimes.flourish()
	sparkle = 1.0
	Look.burst("confetti",hero.position+Vector3.UP,{"size":1.6})
	var best := INF
	for j in land.nodes.size():
		if j==4 or j==8:
			continue
		var safe: Vector3 = land.nodes[j]+Vector3(1.75,0.15,1.75)
		if hero.position.distance_squared_to(safe)<best:
			hero.checkpoint = safe
			best = hero.position.distance_squared_to(safe)
	Yard.did("checkpoint")

func _phase(_f,_number):
	Yard.did("boss phase")
	message("Watch the sky!")

func _victory(_f):
	Yard.gain(0.16,"The North Wind yields")
	ended = 2.3
	chimes.flourish(true)
	hero.stop()
	hero.look.play("cheer",2.3)
	Look.burst("confetti",hero.position+Vector3.UP,{"size":3.0})

func _update_text():
	if place == -1:
		topic = "Sunstamp Station"
		if target==8:
			line = "X   Gold arch • Face the Wind"
		elif plan>=0 and hero.hands.holds==null:
			line = ["X   Take the %s parcel","X   Lift the %s gift","X   Grab the %s mail"][phrasing] % Islands.COLOURS[plan]
		elif hero.hands.holds:
			var band: int = hero.hands.holds.get_meta("colour")
			line = "Post at a "+Islands.COLOURS[band]+" pad" if stars>=gates[band] else "X  Drop it • Need %d stars"%gates[band]
		else:
			line = ["X   Fly to ","X   Board for ","X   Visit "][phrasing]+Islands.THEMES[manifest[target].id][0]
		if hero.hands.holds==null:
			for i in 8:
				var row: Dictionary = manifest[i]
				if hero.position.distance_to(row.port.position)<2.35 and stamped[row.band]:
					line = "X   Fly to "+Islands.THEMES[row.id][0]
					break
	elif place == 8:
		topic = "Crown of the sky"
		line = "Dodge the blows • B to hit"
	else:
		topic = Islands.THEMES[manifest[place].id][0]
		line = jobs.hint()

func wants() -> Array:
	if Yard.ended or ended>0 or flight!=-2:
		return []
	if place == 8:
		return [boss.want(1.95)] if is_instance_valid(boss) else []
	if place>=0:
		if ready_to_go():
			return [{"what":"call the post balloon","press":"select"}]
		return [jobs.want()]
	if target==8:
		return [approach("Fly to the Wind",FINISH,2.5)]
	if hero.hands.holds:
		var colour: int = hero.hands.holds.get_meta("colour")
		if colour != plan:
			return [{"what":"Set down the other mail","press":"x"}]
		return [{"what":"Deliver "+Islands.COLOURS[plan],"at":manifest[target].port,"verb":"give","radius":1.2}]
	if plan>=0:
		return [approach("Take "+Islands.COLOURS[plan],parcels[plan],1.55)]
	return [approach("Board "+str(target),manifest[target].port,2.1)]

func approach(what: String,at,radius: float,button := "x") -> Dictionary:
	var goal: Vector3 = at.position if at is Node3D else at
	var result := {"at":at,"what":what,"radius":0.25,"verb":"use"}
	if hero.position.distance_to(goal) <= radius:
		result.press = button
	return result
