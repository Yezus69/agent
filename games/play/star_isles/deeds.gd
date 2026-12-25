extends Node3D

const Islands := preload("res://play/star_isles/machines.gd")
const Foe := preload("res://kit/foe.gd")
const Look := preload("res://kit/look.gd")
const Make := preload("res://kit/items_make.gd")
const UP := Vector3.UP
const STAR := "mini_game_variety/star"
const BELL := "holiday_bits/bell"
const BLUE := "medieval_hexagon/flag_blue"
const RED := "medieval_hexagon/flag_red"
const GREEN := "medieval_hexagon/flag_green"
const BOX := "medieval_hexagon/crate_a_small"
const CHEST := "dungeon_remastered/chest"
const DUCK := "mini_game_variety/duck"
const BOAR := "ultimate_monsters/yeti"
const APPLE := "ultimatefood/apple"
const TEA := "fantasy_props_megakit/cauldron"
const MAGE := "adventurers_2.0/mage"
const CRYSTAL := "crystal/blue_crystals_2a7c720e"
const MOTH := "ultimate_monsters/armabee"
const BIRD := "ultimate_monsters/birb"
const COG := "resource_bits/parts_cog"
const KEY := "dungeon_remastered/key"
const FLAME := "dungeon_remastered/torch_lit"
const HEART := "mini_game_variety/heart_teamred"
const BOOK := [
	[2,9,12,18,28],[1,7,16,23,31],[4,8,15,19,28],
	[3,11,14,18,30],[0,6,12,22,27],[5,8,16,21,30],
	[5,7,17,20,25],[3,6,13,22,27],[0,10,15,23,24],
	[4,9,14,21,26],[3,7,13,19,31],[2,9,16,19,29],
	[4,7,15,23,31],[1,8,17,20,25],[5,6,12,21,29],
	[2,10,13,20,27],[1,11,14,22,26],[0,10,17,18,24]
]
const TITLES := [
	"Cake of stone","Down in the blue","Sky hoist","Whale rider","Spring fever","Up the bell tower",
	"The red harvest","Lock & key","Smash the freight","Missing gear","Brew for two","Heavy enough",
	"Little one lost","A giant lullaby","Soft steps","The stamp thief","Free the scout","Express mail",
	"Race the swift","Pitch perfect","Carry the flame","Skipping stones","Break the seal","Three notes",
	"The low door","Cannon post","Bucket brigade","A feast for one","Build a way","Kick to the sky","Buried gold","Read the stars"]
const TINT := [Color("ffd52e"),Color("50ffde"),Color("ff99d3"),Color("a4dbff"),Color("ff9975")]
var game
var land: Islands
var h
var row: Dictionary
var acts := []
var chosen := 0
var last_switch := 0.0
var foe
var time := 0.0
var idle := 0.0
var distance := INF
var manual := false
var following
var swift
var thrown
var rock
var home: Vector3
var active := -1
var boing := 0.0
var master := -1
var route := []
var rivals := []
var cooldown := 0.0
var deaths := 0
var fly := 0.0
var spin := []

func start(g,data):
	game = g
	land = g.land
	h = g.hero
	row = data
	deaths = Yard.deaths
	chosen = row.first
	var list: Array = BOOK[row.id]
	var rng := RandomNumberGenerator.new()
	rng.seed = row.seed+130
	var points := land.nodes
	var high := land.high_place(list[0])
	land.climate()
	for i in 5:
		var k: int = list[i]
		var a := {"kind":k,"index":i,"items":[],"done":int(row.state.get(i,0))}
		acts.append(a)
		if i in row.won:
			continue
		match i:
			0:
				var clues := ["Jump up the layers","ZL  Dive to the chest","Ride the gold lift","Ride the sky whale","A  Leap off the spring","Climb the tower"]
				add(a,high,CHEST if k==1 else STAR,clues[k],"dive" if k==1 else "reach")
			1: _work(a,points[1],points[5],points[2])
			2: _friend(a,points[3],points[6],points[1]+Vector3.RIGHT*3.6)
			3: _sport(a,points[0]+Vector3.FORWARD*2.8,points[7],points[1],rng)
			4: _secret(a,points[8],points[2]+Vector3.LEFT*3.5,points[7]+Vector3.RIGHT*3.7)
		for j in a.items.size():
			if j<a.done:
				_hide(a.items[j])
	_refresh()
	_enemy(points[5]+Vector3.FORWARD*2.2,0)
	if Yard.hard>0.24:
		_enemy(points[1]+Vector3.LEFT*3,1)
	if Yard.hard>0.57:
		_enemy(points[7]+Vector3.BACK*2.2,2)
	for j in [3,8]:
		var berry := token(points[j]+Vector3.BACK*3.3,HEART,0.6,"heart",true)
		rivals.append(berry)
	_move_focus()

func _work(a,p,q,s):
	match a.kind:
		6:
			for at in [p,q,s]:
				add(a,at,APPLE,"Gather red apples","collect")
		7:
			add(a,p,KEY,"Find the brass key","key")
			add(a,s,CHEST,"X  Unlock the chest","unlock")
		8:
			for at in [p,q,s]:
				add(a,at,BOX,"B  Smash marked crates","smash")
		9:
			add(a,p,COG,"Recover the cog","gear")
			add(a,q,"rpg_tools_bits/hammer","X  Fit the cog","fit")
			add(a,q,COG,"X  Wind up the engine","crank")
		10:
			add(a,p,"dungeon_remastered/bottle_a_green","Pick up the mint flask","flask")
			add(a,s,TEA,"X  Pour at the kettle","pour")
			add(a,s,TEA,"X  Stir when golden","stir")
		11:
			add(a,p,BOX,"X  Lift the freight","lift")
			add(a,s,COG,"X  Weigh down the gear","weigh")

func _friend(a,p,q,s):
	match a.kind:
		12:
			add(a,p,DUCK,"X  Call the lost duck","call")
			add(a,q,"mini_game_variety/bear","Guide duck to Bear","guide")
		13:
			add(a,s,BELL,"B  Sound the low bell","ring")
			add(a,p,BELL,"B  Sound the high bell","ring")
			add(a,q,BOAR,"X  Calm the giant","calm",3.3)
		14:
			add(a,s,"restaurant_bits/food_ingredient_carrot","Bring a carrot","snack")
			add(a,p,DUCK,"ZL  Creep to the duck","sneak")
		15:
			add(a,p,BIRD,"Catch the blue thief","catch")
			add(a,q,MAGE,"X  Give back the stamp","return")
		16:
			if a.done==0:
				foe = _enemy(p,3)
				foe.died.connect(_down)
				a.items.append({"node":foe,"text":"B  Beat the scout's captor","verb":"beat","point":p})
			else:
				a.items.append({})
			add(a,q,"adventurers_2.0/ranger","X  Release the scout","free")
		17:
			add(a,p,"holiday_bits/present_a_blue","X  Take the swift mail","haste")
			add(a,q,MAGE,"Reach the mage in 20s","rush")

func _sport(a,p,q,s,rng):
	match a.kind:
		18:
			add(a,p,BLUE,"X  Challenge the swift","race")
			add(a,s+Vector3.BACK*3,RED,"Pass the red flag","pass")
			add(a,land.nodes[2]+Vector3.BACK*3,GREEN,"Beat swift to green","win")
			swift = token(p+Vector3.RIGHT*1.8,BIRD,1.22,"swift")
			route = [p,s,land.nodes[2]]
		19:
			add(a,p,BOX,"X  Get a throwing box","toss")
			add(a,p+Vector3.BACK*6,"medieval_hexagon/target","B  Throw at the target","bullseye",1.95)
		20:
			add(a,p,"survival/bonfire_fire","X  Take a flame","fire")
			add(a,q,"survival/bonfire","Light the wood in time","burn")
		21:
			var side: Vector3 = (q-Islands.ORIGIN).slide(UP).normalized()
			var end: Vector3 = land.ferry(q,side)
			add(a,end,STAR,"Leap the moving decks","cross")
		22:
			add(a,p,"rpg_tools_bits/hammer","Take a stone hammer","hammer")
			land.disc(q+UP*0.13,1.8,Islands.RED,0.15,true)
			add(a,q,COG,"Jump, then ZL on seal","pound")
		23:
			var order := [0,1,2]
			var spots := [p,q,s+Vector3.BACK*3]
			for j in 3:
				var ix: int = order.pop_at(rng.randi()%order.size())
				var key: String = ["Sky","Sun","Leaf"][ix]
				add(a,spots[ix],BELL,"Ring "+key+"  •  B","tone")
				var obj: Node3D = a.items[-1].node
				var t = land.tag(obj.position+UP*2,"4 • "+key,TINT[3],true)
				if t:
					t.reparent(obj)

func _secret(a,p,q,s):
	match a.kind:
		24:
			add(a,s,"rpg_tools_bits/hammer","Take the hammer","hammer")
			land.tunnel(p)
			add(a,p+Vector3.BACK*1.4,BOX,"B  Break the low door","smash")
			add(a,p,STAR,"ZL  Crawl for the star","crawl")
		25:
			add(a,q,"pirate_kit/prop_cannon","X  Shoot from the cannon","cannon",1.4)
			add(a,p+UP*6.0,STAR,"Catch the high star","arc")
		26:
			add(a,q,"medieval_hexagon/bucket_empty","X  Collect a pail","pail")
			add(a,s,"medieval_hexagon/bucket_water","X  Fill it at the well","fill")
			add(a,p,"survival/bonfire_fire","X  Douse the blaze","douse")
		27:
			add(a,q,APPLE,"Gather a red apple","fruit")
			add(a,s,"ultimatefood/egg_whole","Find the egg","egg")
			add(a,p,BOAR,"X  Serve the hungry giant","serve",3.3)
		28:
			add(a,s,"rpg_tools_bits/hammer","Recover the bridge tools","hammer")
			add(a,p,BOX,"X  Build the gangway","build")
			var end: Vector3 = land.islet(p,false)
			if a.done>1:
				land.link(p,end)
			add(a,end,STAR,"Cross to the little isle","across")
		29:
			land.shaft(p)
			add(a,p+UP*6.7,STAR,"A  Kick between walls","kick")
		30:
			add(a,s,"rpg_tools_bits/shovel","Get the blue spade","dig")
			add(a,p,CRYSTAL,"X  Dig at the crystal","buried")
		31:
			add(a,p,"telescope/telescope_5c5bc5a4","X  Look through the lens","see",2.5)
			add(a,s,"platformer/star_blue","Jump into the blue star","sky")

func _enemy(p: Vector3,n: int) -> Node:
	var species: String = ["slime","wasp","ghost","giant"][n]
	var look: String = ["slime/slime_3f97fc43",MOTH,"ultimate_monsters/ghost",BOAR][n]
	var f := Foe.new(species,{"look":[look],"does":"patrol","path":[p-Vector3.RIGHT*2.0,p+Vector3.RIGHT*2.0],"sight":8.0+Yard.hard*5,"hearing":5.0,"leash":12.0,"hearts":2+Yard.hard*3 if n!=3 else 5+Yard.hard*5,"drops":["heart"],"tall":[1.0,0.85,1.65,2.8][n]})
	f.position = p+UP*0.1
	add_child(f)
	return f

func _down(_f):
	if 2 not in row.won:
		advance(acts[2])

func token(point: Vector3,id: String,size: float,kind: String,turn:=false,loose:=false) -> Node3D:
	var n: Node3D = RigidBody3D.new() if loose else Node3D.new()
	if loose:
		n.collision_layer = 8
		n.collision_mask = 9
		n.mass = 4.5
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3.ONE*size
		c.position.y = 0.5*size
		n.add_child(c)
	add_child(n)
	n.position = point
	Yard.thing(n,kind,{"good":true,"use":true,"size":Vector3(1,size,1)})
	if not Lib.dark:
		var model := Lib.make(id,size)
		n.add_child(model)
		model.rotation.y = PI
		if Lib.has(model,"idle"):
			Lib.play(model,"idle")
		if turn:
			spin.append(model)
	return n

func add(a: Dictionary,at: Vector3,id: String,text: String,verb: String,size:=1.05):
	var rotate := verb in ["collect","key","gear","snack","flask","fruit","egg","hammer","dig"] or id in [STAR,"platformer/star_blue"]
	if id in [DUCK,MAGE,"mini_game_variety/bear","adventurers_2.0/ranger"]:
		size = 1.6
	if verb=="sky":
		at.y += 2.3
	var n := token(at,id,size,TITLES[a.kind]+" • "+verb,rotate,verb in ["lift","toss"])
	a.items.append({"node":n,"text":text,"verb":verb,"point":at})
	if verb in ["lift","toss"]:
		rock = n
		home = at
		n.add_to_group("carry")
		h.let_go.connect(_release)
	if verb=="call":
		following = n
	if verb in ["pour","stir","calm","guide","return","serve","free","rush","unlock","smash","sneak"]:
		var body := StaticBody3D.new()
		body.collision_layer = 8
		var c := CollisionShape3D.new()
		c.shape = CylinderShape3D.new()
		c.shape.radius = clampf(size*0.31,0.43,0.87)
		c.shape.height = size*0.92
		c.position.y = c.shape.height*0.5
		body.add_child(c)
		n.add_child(body)
		a.items[-1].body = body
	if Lib.dark:
		return
	var m := Make.new()
	m.color = TINT[a.index]
	m.ring("glow",Vector3.UP*0.079,1.12,0.045)
	n.add_child(m.node())
	if verb!="tone":
		var label := land.tag(at+UP*(size+0.62),str(1+a.index),TINT[a.index],true)
		label.reparent(n)
	if id in [STAR,"platformer/star_blue"]:
		Look.beacon(n,TINT[a.index])

func _release(n,how):
	if n!=rock:
		return
	thrown = n if how=="threw" else null

func _hide(obj: Dictionary):
	if not obj or not is_instance_valid(obj.node):
		return
	if obj.has("body"):
		obj.body.collision_layer = 0
	obj.node.hide()
	Yard.forget(obj.node)

func _refresh():
	for a in acts:
		if a.index in row.won:
			continue
		for i in range(a.done,a.items.size()):
			var cur: Dictionary = a.items[i]
			if cur.verb=="beat":
				continue
			cur.node.visible = i==a.done or a.kind in [6,8,18,23] or cur.verb in ["unlock","return","guide","serve","rush","free","calm","burn","weigh","pound","douse","bullseye"]
			if cur.has("body"):
				cur.body.collision_layer = 8 if cur.node.visible else 0

func _move_focus():
	idle = 0
	distance = INF
	for i in 5:
		if chosen not in row.won:
			return
		chosen = (chosen+1)%5

func focus() -> Dictionary:
	var a: Dictionary = acts[chosen]
	return a.items[a.done] if a.done<a.items.size() else {}

func want() -> Dictionary:
	var cur := focus()
	if not cur:
		return {"what":"home","press":"select"}
	var n: Node3D = cur.node
	if master==chosen and not h.hands.holds:
		return game.approach("Recover the box",rock,1.6)
	if cur.verb=="beat":
		return n.want(1.9)
	var w := {"what":cur.text+str(acts[chosen].done),"verb":cur.verb,"at":n,"radius":0.44}
	var d: float = h.position.distance_to(n.position)
	var flat: float = (h.position-n.position).slide(UP).length()
	if cur.verb=="dive" and flat<3 and h.mode=="swim":
		w.press = "zl"
	elif cur.verb=="pound" and flat<1.65:
		w.press = "zl" if h.mode=="air" else "a"
	elif cur.verb=="sneak" and d<4.2 or cur.verb=="crawl" and d<2.6:
		w.press = "zl"
	elif cur.verb=="reach" and land.peak in [0,4] and flat<5.7:
		w.press = "a"
	elif cur.verb in ["ring","tone","smash","bullseye"] and d<2.0:
		w.press = "b"
	elif cur.verb in USE and d<1.83:
		w.press = "x"
	return w

func hint() -> String:
	if row.won.size()==5:
		return "All five!  SELECT to fly home"
	var text: String = focus().text
	if master==chosen and not h.hands.holds:
		text = "X  Recover the box"
	if focus().verb=="stir" and time<cooldown:
		text = "Steeping…  wait for gold"
	if acts[chosen].kind in [6,8]:
		text += " %d/3"%acts[chosen].done
	if game.phrasing==1:
		text = text.replace("Find","Seek").replace("Reach","Run to").replace("Gather","Collect").replace("Take","Grab").replace("Beat","Defeat").replace("Smash","Break").replace("Ride","Board").replace("Climb","Scale").replace("Give back","Return").replace("Dive to","Swim to")
	elif game.phrasing==2:
		text = text.replace("Find","Get").replace("Gather","Pick").replace("Climb","Ascend").replace("Smash","Crack").replace("Beat the scout","Fight the scout").replace("Creep","Sneak").replace("Call","Whistle to").replace("Take","Pick up")
	return str(chosen+1)+"  •  "+text

const USE := ["unlock","fit","crank","pour","stir","lift","weigh","call","calm","return","free","haste","race","toss","fire","cannon","pail","fill","douse","serve","build","buried","see"]
const ACTION := {"unlock":"unlock","fit":"craft","crank":"turn knob","pour":"pour","stir":"stir","weigh":"weigh down","call":"talk","guide":"guide","ring":"hit","calm":"helped","sneak":"sneak","catch":"moving target","return":"come back with it","free":"helped","haste":"prepare","rush":"in time","win":"race","bullseye":"throw at","burn":"light","cross":"moving platform","pound":"break","tone":"code","crawl":"hidden way","arc":"ride","fill":"pour","douse":"pour","serve":"serve","build":"craft","across":"short cut","buried":"dig","see":"find hidden","smash":"break","key":"take","collect":"take","dig":"take","gear":"take","flask":"take","hammer":"take","egg":"take","fruit":"take","snack":"take","pail":"take"}

func advance(a: Dictionary):
	var i: int = a.index
	var cur: Dictionary = a.items[a.done]
	var verb: String = cur.verb
	var n: Node3D = cur.node
	if ACTION.has(verb):
		Yard.did(ACTION[verb])
	if verb=="call":
		if not Lib.dark:
			Lib.play(following.get_child(0),"run")
			following.get_child(1).hide()
			following.get_child(2).hide()
	elif verb not in ["lift","toss","beat"]:
		_hide(cur)
	if verb in ["guide","return","calm","serve","free","rush","sneak"]:
		n.show()
		cur.body.collision_layer = 8
		if not Lib.dark:
			var actor := n.get_child(0)
			Lib.play(actor,"sleep" if verb=="calm" else "cheer")
			n.get_child(2).hide()
			n.get_child(3).hide()
	if verb in ["lift","toss"]:
		master = i
		if not Lib.dark:
			rock.get_child(2).hide()
			rock.get_child(3).hide()
	if verb in ["weigh","bullseye"]:
		h.hands._kept.erase(rock.get_instance_id())
		h.hands.holds = null
		rock.remove_from_group("carry")
		rock.freeze = true
		rock.transform = Transform3D(Basis(),n.position+UP*0.06)
		rock.hide()
		Yard.forget(rock)
		master = -1
		thrown = null
		if verb=="weigh":
			Yard.did("put down")
			rock.show()
	if verb=="guide":
		following.hide()
		Yard.forget(following)
		following = null
	if verb=="pour":
		cooldown = time+1.45
	if verb=="stir":
		Yard.did("cook")
	if verb=="build":
		land.link(cur.point,a.items[-1].point)
		land.done()
	if verb=="dive" or verb=="unlock":
		Yard.did("open")
		Yard.did("chest")
	if verb=="pound":
		h.impact = -1.0
	if verb in ["haste","race","fire"]:
		active = i
		game.timer = {"haste":20.0,"race":10.5-4.1*Yard.hard,"fire":17-6*Yard.hard}[verb]
		if verb=="haste":
			h.s.run = h.base_run*1.45
	if verb=="cannon":
		var dist: Vector3 = a.items[1].point-h.position
		fly = 1.65
		var course := dist.slide(UP)/fly
		h.launch(course+UP*(dist.y/fly+h.s.gravity*fly*0.5))
		h._no_say = fly
		h._rising = false
		Yard.did("shoot")
	if verb in USE and verb not in ["lift","toss"]:
		h.look.act("use",0.39)
	Look.burst("chips" if verb in ["pound","smash","bullseye"] else "shine",n.position+UP*0.75)
	idle = 0
	distance = INF
	a.done += 1
	row.state[i] = a.done
	if a.done==a.items.size():
		if active==i:
			_stop_clock()
		game.earn(i,TITLES[a.kind])
		if i == chosen:
			_move_focus()
	else:
		if not row.state.has(verb+str(a.done)):
			Yard.treat(cur.text)
			row.state[verb+str(a.done)] = true
		if i==chosen:
			game.message({"pour":"Wait for the gold sparks", "key":"Brass key!", "catch":"Stamp recovered!", "gear":"Got the cog!", "flask":"Mint in hand", "haste":"Tailwind!  20 seconds", "snack":"Steady now…", "fire":"Keep it burning!", "fit":"One last turn", "dig":"Spade ready", "lift":"Freight loaded", "cannon":"Up you go!", "call":"Follow me!", "egg":"Supper is ready", "ring":"Ding!", "collect":"Apple!", "smash":"Crack!"}.get(verb,TITLES[a.kind]))
	_refresh()

func _stop_clock():
	active = -1
	game.timer = 0.0
	h.s.run = h.base_run
	if swift:
		swift.hide()

func reset(i: int):
	if i<0 or i in row.won:
		return
	var a: Dictionary = acts[i]
	if active==i:
		_stop_clock()
		if swift and a.kind==18:
			swift.show()
			swift.position = route[0]+Vector3.RIGHT*1.8
	if a.kind in [11,19]:
		rock.linear_velocity = Vector3.ZERO
		rock.angular_velocity = Vector3.ZERO
		rock.transform = Transform3D(Basis(),home+UP*0.06)
		if not Lib.dark:
			rock.get_child(2).show()
			rock.get_child(3).show()
		thrown = null
		master = -1
	if a.done:
		for j in a.done:
			var obj: Dictionary = a.items[j]
			if not obj.node.visible:
				Yard.thing(obj.node,obj.text,{"good":true,"use":true})
			obj.node.show()
	a.done = 0
	row.state[i] = 0
	_refresh()

func step(d: float):
	time += d
	if row.won.size()<4 and not manual and not game.ready_to_go() and active<0:
		var left: float = h.position.distance_to(focus().node.position)
		if left<distance-1.0:
			idle = 0
			distance = left
		idle += d
		if idle>32.0:
			chosen = (chosen+1)%5
			_move_focus()
			game.message("Another lead • "+TITLES[acts[chosen].kind])
	land.tick(d)
	if Yard.deaths!=deaths:
		deaths = Yard.deaths
		reset(active)
		if master!=-1:
			reset(master)
	if Input.is_action_pressed("y"):
		last_switch += d
		if last_switch>=0.4 and last_switch-d<0.4 and row.won.size()<5:
			chosen = (chosen+1)%5
			manual = true
			_move_focus()
			game.message(TITLES[acts[chosen].kind])
	else:
		last_switch = 0
	if is_instance_valid(rock) and rock.visible and rock.position.y < -10 and master<0:
		rock.linear_velocity = Vector3.ZERO
		rock.angular_velocity = Vector3.ZERO
		rock.transform = Transform3D(Basis(),home+UP*0.1)
	if active>=0:
		game.timer -= d
		if acts[active].kind==18:
			var k: float = clampf(1.0-game.timer/(10.5-4.1*Yard.hard),0,1)*2
			swift.position = (route[0].lerp(route[1],k) if k<1 else route[1].lerp(route[2],k-1))+UP*(1+0.32*sin(time*7))
		if game.timer<=0:
			reset(active)
			game.message("Time up!  Try again")
	if cooldown>0.0 and time>=cooldown:
		cooldown = 0.0
		if acts[1].kind==10 and acts[1].done==2:
			Look.burst("shine",acts[1].items[2].point+UP)
	if fly>0:
		fly -= d
		if fly<=0 and acts[4].kind==25 and 4 not in row.won:
			if h.position.distance_to(acts[4].items[-1].point)>1.66:
				reset(4)
				game.message("Missed it! Cannon reloaded")
	if land.peak==4 and h.mode=="air" and h.velocity.y>0 and h.position.distance_to(land.nodes[4])<2.15 and boing<time:
		h.launch(UP*sqrt(14.0*h.s.gravity))
		h._rising = false
		boing = time+0.6
	if following and acts[2].done==1:
		var off: Vector3 = h.position-following.position
		if off.length()>1.2:
			following.position += off.normalized()*minf(off.length(),7*d)
			following.rotation.y = atan2(-off.x,-off.z)
	for b in rivals:
		if b.visible and h.position.distance_squared_to(b.position)<1.85 and Yard.health<1:
			h.heal(0.35,"heart")
			Look.burst("heal",b.position)
			b.hide()
			Yard.forget(b)
	if master>=0 and not h.hands.holds:
		if rock.position.y < -10:
			reset(master)
		elif thrown and rock.linear_velocity.length()<0.6:
			thrown = null
	for a in acts:
		if a.index in row.won:
			continue
		if a.kind in [6,8]:
			for j in range(a.done+1,a.items.size()):
				if h.position.distance_squared_to(a.items[j].point)<3:
					var old: Dictionary = a.items[j]
					a.items[j] = a.items[a.done]
					a.items[a.done] = old
		if _test(a):
			advance(a)

func _test(a: Dictionary) -> bool:
	var cur: Dictionary = a.items[a.done]
	var n: Node3D = cur.node
	var verb: String = cur.verb
	if verb=="beat":
		return false
	if verb=="catch":
		n.position = cur.point+Vector3(cos(time*1.5)*3.1,0.45+sin(time*3)*0.35,sin(time*1.5)*3.1)
		n.rotation.y = -time*1.5
	if verb=="weigh" and not h.hands.holds and rock.position.distance_to(n.position)<1.68:
		return true
	if verb=="bullseye":
		if thrown and thrown.position.distance_to(n.position+UP*0.7)<2.2:
			return true
		if thrown and h.hands.holds==rock:
			thrown = null
		return false
	var dd: Vector3 = h.position-n.position
	if dd.length_squared()>5.25:
		return false
	var d := dd.length()
	var x := Input.is_action_just_pressed("x")
	match verb:
		"lift","toss": return h.hands.holds==n
		"weigh": return x and h.hands.holds==rock and d<2.1
		"sneak": return h.low and not h.sliding and h.velocity.length()<2.8 and d<1.9
		"crawl": return h.low and d<1.15
		"smash","tone","ring": return (h.impact>0 or h.fight.now and h.fight.t>=h.fight.now.wind and h.fight.t<=h.fight.now.wind+h.fight.now.hit) and d<2.2
		"guide": return following.position.distance_to(n.position)<3.4
		"reach": return dd.slide(UP).length()<1.64 and dd.y> -0.55 and dd.y<1.82
		"dive": return h.mode=="swim" and d<1.7
		"pound": return h.impact>0
		"stir": return x and time>=cooldown
		"sky","arc": return h.mode=="air" and d<1.65
	if verb in USE:
		return x and d<2.0
	return d<1.54

func _process(_d: float):
	if Lib.dark or not game:
		return
	for n in spin:
		if is_instance_valid(n) and n.is_visible_in_tree():
			n.rotation.y = time*2.35
			n.position.y = 0.39+0.18*sin(time*3.5)

func leave():
	for a in acts:
		if a.index not in row.won and a.kind in [6,8,11,12,17,18,19,20,25]:
			row.state[a.index] = 0
