extends "res://yard/game.gd"

const Hero = preload("hero.gd")
const Map = preload("map.gd")
const Pantry = preload("pantry.gd")
const Art = preload("art.gd")
const Screen = preload("screen.gd")
const Marks = preload("res://kit/marks.gd")
const TITLES = ["Honeycomb Hill","Pickle Port","Rock Candy Pit","Sugar Snow","Pepper Press","Sour Orchard","Cloud Meringue"]
const JOBS = ["Top of the tiers","Outrun Dash","Eight red berries","Free the cook","Ten-second bridge","Spice cannon","Toss the glutton"]
const BRIEF = [
	"Climb the winding road. Find the gold spoon on the very top!",
	"Dash says, 'You hop like cold porridge!' Beat him to the summit.",
	"Find all eight red berries. Look on the side paths too!",
	"Get the key up on the road. X at the cage to free our cook!",
	"Step on the blue switch. Cross before the ten seconds run out!",
	"Gather powder on the high road. Bring it to the cannon and fire with X!",
	"Dodge his charge. X at his back to lift. Circle the stick, B to throw!"
]
const NEXT = ["Climb to the spoon","Beat Dash to the top","Red berries","Fetch the cage key","Find the blue switch","Fetch the powder","Lift his back  X"]
const VEG = ["Carrot","Pumpkin","Cabbage"]
const FOOD = ["restaurant_bits/food_ingredient_carrot","halloween_bits/pumpkin_orange","cabbage/cabbage_from_poly_by_google_c8022f0b"]
const UP = Vector3.UP

var hero
var lens
var art
var hud
var home
var maps := []
var land
var mode := "home"
var stamp := 0
var ink := 0
var total := 7
var spoons := 0
var coins := 0
var paid := {}
var cook := 0
var recipe := [0,1,2]
var pot_time := 0.0
var note := ""
var note_time := 0.0
var elapsed := 0.0
var freeze := 0.0
var return_hold := 0.0
var flash := 0.0
var choice := 0
var task := -1
var frames := 0
var explain := ""

func about() -> Dictionary:
	return {"title":"Pocket Kingdom • Ladle & Leap",
		"manual":"Pip's supper house has lost its golden spoons. Enter numbered cupboards with X, choose a deed with Y and accept with A. A spoon sends you home. Hold Y in a country for a trip home. Collect every spoon, follow the recipe at the kettle, carry the vegetables back in order and stir at the boil. Coins restore hearts. Watch out for charging thieves, fire, long falls and deep water. Right stick clicks the camera around. Push gently to creep. Time three running jumps on landing. ZL crouches, slides at speed and slams in air. A from crouch flips backwards, or leaps long while running. A kicks off a wall, climbs a lip or strokes in water. Push into poles to climb. B hits or dives at speed. Grab a stunned glutton by the tail with X, circle the stick for power and tap B to fling. You can throw straight too.",
		"buttons":{"a":"Jump, swim, accept","x":"Use, lift, set down, stir","b":"Strike, dive, throw, cancel","zl":"Slide, crouch, slam, sink","y":"Change deed or return"},
		"steer":"camera","minutes":10,"skills":[1,2,3,4,5,6,7,8,9,10]}

func shuffled(a:Array, r:RandomNumberGenerator) -> Array:
	a = a.duplicate()
	for i in range(a.size()-1,0,-1):
		var j := r.randi_range(0,i)
		var t = a[j]
		a[j] = a[i]
		a[i] = t
	return a

func build(r:RandomNumberGenerator) -> void:
	stamp = r.randi()
	ink = r.randi_range(0,2)
	recipe = shuffled(recipe,r)
	var kinds := shuffled(range(7),r)
	var jobs := shuffled([1,2,3,4,5,6],r)
	jobs.push_front(0)
	var count := 4 if Yard.hard >= 0.55 or r.randf() < 0.33 else 3
	if count == 4: jobs.append(0)
	if Yard.hard > 0.65: jobs.append(1)
	if Yard.hard > 0.9: jobs.append(4)
	total = jobs.size()
	home = Pantry.new()
	add_child(home)
	home.setup(self,r,count)
	for i in count:
		var m = Map.new()
		add_child(m)
		maps.append(m)
		m.setup(self,r,i,kinds[i])
		m.hide()
	for m in maps:
		for c in m.coins:
			Yard.thing(c,"Honey coin",{"good":true,"size":Vector3.ONE*0.6})
	for j in jobs.size():
		var i := j % count
		if jobs[j] in maps[i].jobs:
			for k in count:
				if not jobs[j] in maps[k].jobs:
					i = k
					break
		maps[i].jobs.append(jobs[j])
	hero = Hero.new("acrobat", {"model":"sushirestaurantkit/rabbit_cyan_hair","tall":1.65,"run":7.6,"gain":24.0,"brake":26.0,"air":0.76,"jump":2.05,"long_jump":8.4,"tap":0.67,"bottom":-10.5,"reach":1.8,"lives":9,"swim":4.3,"heavy":0.0,"fall_safe":10.0,"mercy":1.3})
	hero.position = home.start
	add_child(hero)
	hero.let_go.connect(home.release)
	hero.died.connect(_died)
	hero.returned.connect(_back)
	hero.hurt.connect(func(_a,_b): flash = 0.35)
	lens = preload("camera.gd").new()
	add_child(lens)
	lens.h = hero
	lens.snap(0.0)
	if not Lib.dark:
		art = Art.new()
		add_child(art)
		art.paint(self)
		hud = Screen.new()
		hud.g = self
		add_child(hud)
	home.activate()
	say("Find %s spoons for supper!"%total,3.7)

func handle(parent, p:Vector3, kind:String, flags:Dictionary) -> Node3D:
	var n := Node3D.new()
	n.position = p
	parent.add_child(n)
	Yard.thing(n,kind,flags)
	return n

func block(parent,p:Vector3,size:Vector3,angle:=Basis.IDENTITY,body=null):
	if not body:
		body = StaticBody3D.new()
		parent.add_child(body)
	var shape := CollisionShape3D.new()
	shape.shape = BoxShape3D.new()
	shape.shape.size = size
	shape.transform = Transform3D(angle,p)
	body.add_child(shape)
	return body

func check(at:Vector3,yaw:float):
	hero.checkpoint = at + UP * 0.06
	hero.checkpoint_face = yaw

func warp(at:Vector3,yaw:float):
	check(at,yaw)
	hero.stop(false)
	hero.put(hero.checkpoint,yaw)
	hero.safe = 1.2
	hero._felt = -100
	hero._depth = -1.0
	hero.last_safe = at
	hero._ask = 0.0
	hero._row = 0
	hero.fight.stop()
	lens.snap(yaw)
	if art: art.scene()

func say(s:String,secs:=2.0):
	note = s
	note_time = secs

func sparkle(p:Vector3,c:=Color("ffed58")):
	if art: Marks.burst(self,p,"stars",0.78,c)

func near(p:Vector3,r:=1.8,up:=1.7) -> bool:
	var d:Vector3 = hero.position - p
	return absf(d.y) < up and d.x*d.x + d.z*d.z < r*r

func need(s:String,at,rad:=0.7,b:="") -> Array:
	return [{"what":s,"verb":"use" if b!="" else "reach","at":at,"radius":rad,"press":b}]

func wants() -> Array:
	if Yard.ended or hero.mode=="dead": return []
	match mode:
		"home": return home.wants()
		"menu": return need("Accept deed",hero,0,"a")
		"leave": return need("Stay",hero,0,"b")
		"play": return land.wants()
		"award","finish": return need("Celebrate",hero)
	return []

func enter(m):
	land = m
	mode = "menu"
	freeze=0.75
	choice = m.first()
	home.hide()
	land.show()
	warp(m.start,m.yaw)
	hero.stop()
	note_time = 0
	Yard.did("portal")
	Yard.did("open")

func begin():
	task = choice
	return_hold = 0.0
	mode = "play"
	hero.stop(false)
	hero._ask = 0.0
	land.begin()
	Yard.did("choose the way")

func portion(to:float,why:String):
	var id := "%s:%s"%[land.idx,task]
	var was:float = paid.get(id,0.0)
	if to > was:
		paid[id] = to
		Yard.gain((to-was)*0.79/total,why)

func win_deed():
	if mode!="play": return
	portion(1.0,TITLES[land.kind]+" / "+JOBS[task])
	land.done.append(task)
	spoons += 1
	for door in home.doors:
		if door.cost == spoons:
			Yard.did("unlock")
	mode = "award"
	freeze = 1.4
	hero.stop()
	hero.look.play("cheer",1.4)
	sparkle(hero.chest())
	Yard.heal(1.0,"hot broth")
	note_time = 0

func leave():
	mode = "home"
	land.depart()
	land.hide()
	land = null
	task = -1
	home.show()
	home.activate()
	warp(home.start,0.0)
	if spoons==total: say("Time to cook! Check the recipe",3)
	elif spoons>0: say("Spoons  %d / %d"%[spoons,total],1.3)

func _died(_reason):
	if land: land.interrupt()
	say("Oh crumbs!",1.2)

func _back():
	lens.snap(hero.face)
	if land: land.retry()

func _physics_process(dt):
	if Yard.ended: return
	frames += 1
	elapsed += dt
	flash -= dt
	note_time -= dt
	freeze -= dt
	explain = ""
	if hero.mode=="dead": return
	var use := Input.is_action_just_pressed("x")
	var yes := Input.is_action_just_pressed("a")
	var no := Input.is_action_just_pressed("b")
	var y := Input.is_action_just_pressed("y")
	match mode:
		"menu":
			if yes: begin()
			elif no and freeze<=0: leave()
			elif y: choice = land.another(choice)
		"home": home.step(dt,use)
		"play":
			return_hold=return_hold+dt if Input.is_action_pressed("y") else 0.0
			if return_hold>0.55 and land.can_leave():
				return_hold=0
				mode = "leave"
				hero.stop()
			else: land.step(dt,use)
		"leave":
			if yes: leave()
			elif no or y:
				hero.stop(false)
				mode = "play"
		"award":
			if freeze<=0: leave()
		"finish":
			if freeze<=0: Yard.over(true,"Supper served")

