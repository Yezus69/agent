extends "res://yard/game.gd"

const Runner = preload("runner.gd")
const Cam = preload("camera.gd")
const Toy = preload("toy.gd")
const Art = preload("art.gd")
const Card = preload("card.gd")
const Boss = preload("res://kit/boss.gd")
const M = preload("res://kit/items_make.gd")
const U := Vector3.UP
const NAMES := ["Clover Works","House of Sixes","Poplar Keep","Suds Sound","Parcel Line","Frostbell","Sugar Loft"]
const COLORS := ["56d390","f76780","fd944c","44ddeb","ff594e","94bbff","ff86bb"]
const PRICE := [0,0,3,6,10,14]
const DOOR := Vector3(0,0,-16)
var hero:Runner
var cam:Cam
var art:Art
var music=preload("boxmusic.gd").new()
var hand:Node3D
var card:Card
var shop:Node3D
var toys := []
var active
var boss
var final := false
var stars := 0
var need := 0
var gates := []
var gong:Node3D
var clock := 0.0
var pause := 0.0
var finished := 0.0
var dial := Vector3.ZERO
var money := []
var coins := 0
var title := ""
var tip := ""
var flash := ""
var duration := 0.0
var scene := ""
var count := ""
var target:Vector3
var spin := 0.0
var express:Node3D
var warning:=0.0
var retreat := 0.0

func about() -> Dictionary:
	return {"title":"Thimble and the Midnight Orrery", "steer":"camera", "skills":[1,2,3,4,5,6,7,8,9,10], "minutes":12,
	"buttons":{"a":"jump, swim up","b":"punch or throw","x":"take, use or set down","zr":"heavy punch","y":"dive","zl":"crouch, pound or swim down","l":"lock on","d_left":"turn left","d_right":"turn right","select":"hold to return to shop","start":"hold for star cards"},
	"manual":"You are Thimble, a pocket astronaut. The clock eater has scattered the shop's stars! Jump into a lit toy hoop. Run right around tiny worlds, even underneath. Hold Start to see the cards. Remember the song numbers on each hoop for the high bells. Grab a winding tail with X and let go to fling. Earn stars from the cards, choose another toy by holding Select and return to the big clock with its price to fight the clock eater. Move with the left stick and look with the right or turn in steps with the D-pad. Hold A for height, take a run-up, jump on landing three times or spring off a wall. Push into a ledge or striped pole to climb. ZL to crouch, slide at speed or pound from the air. From a crouch jump backwards or running for distance. Reverse and jump for a side flip. Dive with Y. Swim with A and ZL. X handles toys, B throws or punches. Jump on heads or use ZR for a heavy hit. L locks onto a foe. Red warnings and falls hurt. Gold coins heal. Your stars survive a fall."}

func build(r:RandomNumberGenerator) -> void:
	Lib.style = "toon"
	process_physics_priority = 3
	hero = Runner.new()
	add_child(hero)
	add_child(music)
	music.setup(self)
	cam = Cam.new(hero,{"distance":6.2,"tilt":-0.34,"height":0.38,"fov":62.0,"speed":3.65,"lag":0.07,"cross":false})
	add_child(cam)
	art = Art.new()
	add_child(art)
	art.setup(self,r.randi())
	var n := 4 + int(Yard.hard > 0.35 or r.randf() < 0.27) + int(Yard.hard > 0.7 and r.randf()<0.55)
	need = 4*n - (3 if Yard.hard<0.65 else 2)
	var kinds := [0,1,2,3,4,5,6]
	shop = Node3D.new()
	add_child(shop)
	solid(shop,Vector3(0,-0.55,0),Vector3(40,1.1,40))
	for j in 4:
		var b := Basis(U, j*PI/2.0)
		solid(shop,b*Vector3(16.15,2,-16),Vector3(3.2,4,3.2),true)
		solid(shop,b*Vector3(0,5,-18.8),(b*Vector3(38,11,2.4)).abs())
		solid(shop,b*Vector3(0,4,20), (b*Vector3(42,9,1)).abs())
	for j in n:
		var k:int = kinds.pop_at(r.randi_range(0,kinds.size()-1))
		var theta := (1.0 if j%2==0 else -1.0) * (0.77 + floori(j*0.5) * (1.66/(ceilf(n*0.5)-1.0))) + r.randf_range(-0.09,0.09)
		var p := Vector3.FORWARD.rotated(U,theta) * r.randf_range(12.45,13.9)
		var w := Toy.new()
		w.position.x = (j+1)*240
		add_child(w)
		toys.append(w)
		w.start(self,k,j,p,r)
		gates.append(marker(shop,p,NAMES[k],Vector3(4,4,2)))
		art.gate(shop,p,theta,w)
	gong = marker(shop,DOOR,"Midnight clock",Vector3(6,7,2))
	art.shop(shop)
	express=art.node(shop,Vector3(0,0,-9.96))
	Yard.thing(express,"shop express",{"size":Vector3(1.42,1.9,2.6),"hurts":true})
	art.local_train(express)
	solid(shop,DOOR+Vector3(0,4,.2),Vector3(7.8,8,3.25))
	for i in range(-2,3):
		for j in 2:
			var gift := rigid(shop,Vector3((1 if j else -1)*(4.7+i*0.93),0.5,2.6+0.45*i),0.92)
			art.present(gift,(i+j+4)%4)
			gift.add_to_group("carry")
	dial = Vector3(-r.randf_range(190,250),0,0)
	solid(self,dial-U,Vector3(34,2,34),true)
	boss = Boss.new("ogre",{"title":"Ticktock  /  Clock Eater","look":["monster/monster_641b463c"],
		"tall":4.8,"wide":1.46,"arena":17.0,"hearts":26.0+19*Yard.hard,"gap":0.7,"poise":6.0,"turn":3.8,
		"phases":[{"below":.58,"run":4.5,"gap":.62,"tint":Color(1,.4,.3),
		"more":[{"do":"rain","clip":"cheer","wind":.9,"far":22.0,"count":6,"rest":.7,"wait":6.0,"hurts":.13,"odds":2.5},
		{"do":"slam","clip":"heavy","wind":.85,"reach":3.6,"wave":10.0,"mark":true,"hurts":.18,"wait":3.6,"odds":1.7}]}]})
	boss.position = dial + Vector3.FORWARD*3
	boss.rotation.y = PI
	add_child(boss)
	boss.died.connect(_winner)
	for i in 9:
		money.append(coin(self,dial+Vector3(10,0,0).rotated(U,i*TAU/9)))
	hand=art.node(self,dial)
	Yard.thing(hand,"second hand",{"size":Vector3(1,.6,16),"hurts":true})
	art.arena(dial)
	boss.phase.connect(_phase)
	hero.returned.connect(cam.snap)
	hero.hurt.connect(func(_amount,_why): cam.shake(0.38))
	card = Card.new()
	add_child(card)
	card.setup(self)
	_shop(true)

func solid(parent:Node3D,p:Vector3,size:Vector3,round_body:=false) -> StaticBody3D:
	var b := StaticBody3D.new()
	parent.add_child(b)
	b.position = p
	var c := CollisionShape3D.new()
	if round_body:
		var shape := CylinderShape3D.new()
		shape.radius = size.x*0.5
		shape.height = size.y
		c.shape = shape
	else:
		var shape := BoxShape3D.new()
		shape.size = size
		c.shape = shape
	b.add_child(c)
	return b

func rigid(parent:Node3D,p:Vector3,w:float) -> RigidBody3D:
	var b := preload("parcel.gd").new()
	b.collision_layer = 8
	b.collision_mask = 9
	b.mass = 1.2
	parent.add_child(b)
	b.position = p
	var c := CollisionShape3D.new()
	var shape := BoxShape3D.new()
	shape.size = Vector3.ONE*w
	c.shape = shape
	b.add_child(c)
	return b

func marker(parent:Node3D,p:Vector3,what:String,sz:=Vector3.ONE,use:=true) -> Node3D:
	var node := Node3D.new()
	parent.add_child(node)
	node.position = p
	Yard.thing(node,what,{"good":true,"use":use,"size":sz})
	return node

func coin(parent:Node3D,p:Vector3) -> Node3D:
	var node := marker(parent,p,"star coin",Vector3.ONE*0.65,false)
	art.token(node,"gold")
	return node

func collect(group:Array) -> void:
	for t in group:
		if t.visible and close(t.global_position,1.05,1.65):
			coins+=1
			Yard.did("take")
			Yard.treat("coin")
			if Yard.health < 1:
				hero.heal(0.22,"coin")
			remove(t)

func close(p:Vector3,radius:float,high:=2.35) -> bool:
	var d := hero.position - p
	return d.x*d.x+d.z*d.z<=radius*radius and d.y>=-0.82 and d.y<=high

func remove(t:Node3D) -> void:
	note(1.16+coins%5*.13)
	M.sparkle(self,t.global_position+U*0.8,Color("ffdd4d"))
	Yard.forget(t)
	t.hide()

func place(p:Vector3,yaw:=0.0) -> void:
	hero.put(p+U*0.08,yaw)
	hero.checkpoint = hero.position
	hero.checkpoint_face = yaw
	hero.last_safe = hero.position
	hero.safe = 0 if not active and not final else 0.6
	cam.snap()
	if clock>1.:music.play(1,.58,-7)
	pause = 0.36

func clear_roads() -> void:
	Yard.spots.clear()
	Yard.here=""

func _shop(first:=false) -> void:
	clear_roads()
	var point := Vector3(0,0,8.6)
	var yaw := 0.0
	if active:
		hero.hands.jolt(99.0)
		point = active.entry*0.56
		yaw = atan2(point.x,point.z)
		active.leave()
		active = null
	place(point,yaw)
	shop.show()
	art.light(-1)
	art.update_shop()
	scene = "Midnight Toys"
	count=""
	if not first and Yard.health<1.0: hero.heal(1.0,"home")
	Yard.spot("rotunda",Vector3.ZERO,4)
	for w in toys:
		Yard.spot(NAMES[w.kind],w.entry,2)
		Yard.road("rotunda",NAMES[w.kind])
	Yard.spot("clock",DOOR,2)
	Yard.road("rotunda","clock")
	_shop_goal()

func _shop_goal() -> int:
	if stars>=need:
		title="The midnight door"
		tip="Jump through the clock • Beat Ticktock"
		target=DOOR
		return -1
	for w in toys:
		if not w.main_clear() and stars>=PRICE[w.index]:
			title=NAMES[w.kind]
			tip="Jump into a lit hoop • %d stars open the clock" % need
			target=w.entry
			return w.index
	return -1

func _shop_tick() -> void:
	_shop_goal()
	var offset:Vector3=express.to_local(hero.position)
	if absf(offset.x)<1.06 and absf(offset.z)<1.36 and offset.y<1.65:
		hero.take_hit(.20+.09*Yard.hard,express,"the shop express",6.0)
	elif offset.z< -1.36 and offset.z> -5.0 and absf(offset.x)<1.85:
		tip="A jump clears the shop express!"
		if warning<clock:
			warning=clock+1
			note(.82)
	for w in toys:
		if not close(w.entry,2.25,3.8):
			continue
		if stars<PRICE[w.index]:
			tip="%s needs %d stars" % [NAMES[w.kind],PRICE[w.index]]
		elif (hero.position.y>0.32 and hero.mode=="air" and hero._leapt) or Input.is_action_just_pressed("x"):
			if w.got.size()==5:
				notice("All five stars claimed")
				return
			Yard.did("portal")
			Yard.did("choose the way")
			clear_roads()
			hero.hands.jolt(99.0)
			shop.hide()
			active=w
			w.enter()
		return
	if close(DOOR,3.5,4.5):
		if stars<need:
			tip="The clock needs %d more stars" % (need-stars)
		elif (hero.position.y>0.32 and hero.mode=="air" and hero._leapt) or Input.is_action_just_pressed("x"):
			final=true
			clear_roads()
			hero.hands.jolt(99.0)
			shop.hide()
			Yard.did("come back with it")
			Yard.did("unlock")
			Yard.gain(0.05,"opened the great clock")
			scene="Twelve strikes"
			title="Ticktock"
			tip="Jump the shock rings • ZR heavy punch"
			place(dial+Vector3.BACK*11)
			art.light(7)
			target=boss.position

func award(label:String) -> void:
	stars+=1
	if stars<=need:
		Yard.gain(0.8/need,label)
	else:
		Yard.treat(label)
	notice(label+"  +1")
	M.sparkle(self,hero.position+U,Color("ffcc39"),2.0)
	art.prize(hero)
	music.play(0,1.5,-6)
	note(1.92)

func notice(label:String) -> void:
	flash=label
	duration=1.55

func _phase(_b,_i):
	Yard.did("boss phase")
	tip="Watch the floor • Dodge falling parts"
	cam.shake(.64)

func _winner(_who) -> void:
	if finished>0: return
	Yard.gain(0.15,"saved the shop")
	finished=2.0
	title="Midnight is yours!"
	tip="%d stars   •   %d coins" % [stars,coins]
	hero.stop()
	hero.look.play("cheer",2.0)
	M.sparkle(self,hero.position+U,Color("ffea79"),4.0)

func _physics_process(d:float) -> void:
	clock+=d
	var spin_at:float=clock*(.58+.21*Yard.hard)+.38
	express.position=Vector3.FORWARD.rotated(U,spin_at)*9.96
	express.rotation.y=spin_at+PI*.5
	pause-=d
	duration-=d
	if finished>0:
		finished-=d
		if finished<=0:
			Yard.over(true,"daybreak")
			finished=0.01
		return
	if hero.mode=="dead" or Yard.ended: return
	if Input.is_action_just_pressed("d_left"): spin=PI*0.25
	if Input.is_action_just_pressed("d_right"): spin=-PI*0.25
	cam.yaw+=spin*0.21
	spin*=0.79
	if final:
		collect(money)
		target=boss.position
		hand.rotation.y-=d*(.37+Yard.hard*.33+boss.at_phase*.36)
		var offset:=hand.to_local(hero.position)
		if offset.z>2 and offset.z<15.5 and absf(offset.x)<.51 and offset.y<.74 and offset.y>=-.2:
			hero.take_hit(.15+.07*Yard.hard,dial,"the second hand",4.2)
		if boss.at_phase==0:tip="Jump the red hand • Hit with ZR"
	elif active:
		active.step(d)
		retreat=retreat+d if Input.is_action_pressed("select") else 0.0
		if pause<=0 and (active.done or retreat>0.85):
			_shop()
	elif pause<=0:
		_shop_tick()

func wants() -> Array:
	if finished>0 or Yard.ended: return []
	if final: return [boss.want(1.8,4.5)]
	if active: return [active.goal()]
	var which := _shop_goal()
	var gate:Node3D = gong if which<0 else gates[which]
	var w := {"what":title, "verb":"enter","at":gate,"radius":0.2}
	if close(gate.position,4.0):
		w.press="a"
	return [w]

func note(tone:float):
	music.play(0,tone*2,-6)
