extends "res://yard/game.gd"

const Hero = preload("res://play/lantern_house/miri.gd")
const Cam = preload("res://kit/cam.gd")
const House = preload("res://play/lantern_house/house.gd")
const Realm = preload("res://play/lantern_house/realm.gd")
const Guard = preload("res://play/lantern_house/guard.gd")
const Marks = preload("res://kit/marks.gd")
const Art = preload("res://play/lantern_house/art.gd")
const Dial = preload("res://play/lantern_house/dial.gd")
const PLACES = ["Kite Fell","Copperwake","Glasspine","Tick Orchard","Honey Mesa","Cinderwood"]
const DEEDS = ["Hill keeper","Summit","Bell run","Blue race","Eight sparks","Secret pool"]
const SUN = Vector3(0,0,-9.4)
const LOFT = Vector3(0,14,-48)
var h: Hero
var cam: Cam
var house: House
var world: Realm
var worlds: Array[Realm] = []
var thief: Guard
var art: Art
var tune = preload("res://play/lantern_house/chimes.gd").new()
var lights := 0
var seals := 0
var need := 0
var entry := 4
var clock := 0.0
var wait := 0.0
var homeward := 0.0
var returning := false
var loft := false
var toast := ""
var toast_time := 0.0
var target := 0
var life_count := 5
var finished := false

func about() -> Dictionary:
	return {
		"title":"Lantern House  •  The Bell at Daybreak",
		"manual":"Miri must bring back the morning. Jump into the landscapes. Light the stair gate with lanterns, then bring enough gold and a flame from every frame back to the sun door downstairs. Each picture has six ways to earn a lantern. Climb to the top, beat the helmeted keeper, carry the bronze bell and put it in the gold ring with X, race the duck through the blue flags, find all eight sparks or dive and open the chest in the pool with X. Hold Select to read the deeds. Hold Y to come home. The left stick walks or runs and the right stick looks around. Hold A for height and tap again in air. Push into ledges and ladders to climb. A rises in water, ZL dives. Jump from a running crouch for distance. Jump over red rings or roll away. Bones, deep water and falls can cost a life. In the attic dodge the thief, then hold X to grab and B to throw while he sees stars. Three throws ring in the day.",
		"buttons":{"a":"jump twice, swim up","b":"punch, throw","x":"grab or put down","zl":"crouch, ground pound, dive","zr":"heavy blow","r":"roll","y":"hold to leave picture","select":"hold to see deeds"},
		"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":9
	}

func build(r: RandomNumberGenerator) -> void:
	var pool := [0,1,2,3,4,5]
	var n := r.randi_range(3,5)
	need = mini(4*n,3*n + maxi(0,5-n) + roundi(2*Yard.hard))
	life_count = 7-roundi(4*Yard.hard)
	art = Art.new()
	add_child(art)
	art.init(r.randi())
	add_child(tune)
	for i in n:
		var w := Realm.new()
		worlds.append(w)
		add_child(w)
		w.form(self, i, pool.pop_at(r.randi_range(0,pool.size()-1)), r.randi())
	house = House.new()
	add_child(house)
	house.form(self,r)
	thief = Guard.new()
	add_child(thief)
	thief.form(self, LOFT, 10, 2)
	h = Hero.new("platformer",{"model":"adventurers_2.0/mage","tall":1.4,"run":6.35,"tap":0.68,"jump":2.1,"gravity":22.0,"grace":0.16,"air":0.93,"turn":14.0,"reach":1.9,"roll":3.4,"wall_jump":false,"wall_slide":0.0,"stomp":2.0,"climb":3.2,"mercy":1.25,"swim":4.6,"bottom":-6.0,"lives":life_count,"throw":8.0})
	h.position = Vector3(0,0.05,6)
	add_child(h)
	h.died.connect(_died)
	h.returned.connect(_back)
	h.hurt.connect(func(_a,_b): cam.shake(0.46))
	cam = Cam.new(h,{"distance":5.55,"tilt":-0.09,"height":0.14,"lag":0.07,"fov":61.0,"drift":1.04,"speed":3.3,"lowest":-1.12,"highest":0.52})
	cam.far = 170
	add_child(cam)
	map_for(house)
	if not Lib.dark:
		tune.setup(h)
		var dial := Dial.new()
		add_child(dial)
		dial.init(self)
	art.sky(-1)
	house.update_gates()
	next_frame()

func map_for(region):
	Yard.spots = {}
	Yard.here = ""
	if region:
		for k in region.spots:
			var s: Dictionary = region.spots[k]
			Yard.spot(k,s.at,s.radius)
		for e in region.roads:
			Yard.road(e.a,e.b,e.how,e.open,e.both)

func unlocked():
	return lights >= need and seals == worlds.size()

func next_frame():
	var least := 99
	for w in worlds:
		if w.idx >= 2 and lights < entry:
			continue
		if w.won.size() < least:
			least = w.won.size()
			target = w.idx

func go(p: Vector3, face: float):
	h.put(p+Vector3.UP*0.06,face)
	h.fight.stop()
	h.checkpoint = h.position
	h.checkpoint_face = face
	h.safe = 0.65
	cam.s.tilt = -0.26 if world or loft else -0.09
	cam.snap()
	wait = 0.55
	homeward = 0.0
	returning = false
	Marks.burst(self,p+Vector3.UP,"magic",1.35)

func enter(w):
	Yard.did("portal")
	tune.peal([0,7,16])
	world = w
	art.sky(w.kind)
	map_for(w)
	go(w.base,0)
	w.begin()
	say(PLACES[w.kind],1.65)

func home():
	var w := world
	w.leave()
	world = null
	art.sky(-1)
	map_for(house)
	next_frame()
	var face := 0.0 if w.idx<2 else PI
	go(w.frame_pos+Vector3.BACK.rotated(Vector3.UP,face)*4.5,face)
	house.update_gates()

func say(words: String, duration := 1.6):
	toast = words
	toast_time = duration

func award(deed: int):
	if world.won.has(deed) or returning:
		return
	if world.won.is_empty():
		seals += 1
		Yard.gain(0.18/worlds.size(),"first flame of "+PLACES[world.kind])
	world.won.append(deed)
	lights += 1
	Yard.did("take")
	tune.peal([4,7,12,16,19,24])
	art.celebrate()
	if lights==entry or unlocked():
		Yard.did("unlock")
	if deed==5:
		Yard.did("find hidden")
	if deed==3:
		Yard.did("race")
	if lights <= need:
		Yard.gain(0.60/need,PLACES[world.kind]+" • "+DEEDS[deed])
	else:
		Yard.treat("spare lantern")
	h.heal(0.5,"golden lantern")
	Marks.burst(self,h.position+Vector3.UP,"stars",1.7)
	say(DEEDS[deed]+"   +1")
	house.update_gates()
	if deed==0 and 1 not in world.won and not unlocked():
		world.goal = 1
		h.safe = 1.2
	else:
		returning = true
		h.stop(true)
		h.look.play("cheer",1.0)
		wait = 1.0

func _died(_why):
	homeward = 0
	if world:
		world.on_death()
	if loft:
		if thief.hp==0:
			finished = true
			wait = 1.55
		else:
			thief.reset()

func _back():
	cam.s.tilt = -0.26 if world or loft else -0.09
	cam.snap()
	wait = 0.4

func _physics_process(d):
	if not h or Yard.ended:
		return
	clock += d
	wait -= d
	toast_time -= d
	if returning:
		if wait <= 0:
			h.stop(false)
			home()
		return
	if loft:
		if finished:
			if wait < 0:
				Yard.over(true,"daybreak")
		elif h.mode!="dead":
			thief.advance(d)
		return
	if world:
		world.advance(d)
		if not returning and h.mode!="dead" and wait<0:
			homeward = homeward+d if Input.is_action_pressed("y") else 0.0
			if homeward >= 0.9:
				home()
		return
	if wait>0 or h.mode=="dead":
		return
	if unlocked() and h.position.distance_to(SUN)<1.75:
		loft = true
		Yard.did("come back with it")
		map_for(null)
		art.sky(-2)
		go(LOFT+Vector3.BACK*8,0)
		h.s.bottom = 8
		h.heal(1.0,"sun door")
		say("The bell thief")
		tune.peal([-12,-5,0,-2])
		return
	for w in worlds:
		var v: Vector3 = h.position-w.frame_pos
		if (w.idx<2 or lights>=entry) and absf(v.x)<2.32 and absf(v.z)<1.25 and v.y>0.36 and v.y<4.65 and h.mode in ["air","pound","ledge","pull"]:
			enter(w)
			return

func wants() -> Array:
	if not h or returning or finished or h.mode=="dead":
		return []
	if loft:
		return [thief.want()]
	if world:
		return [world.want()]
	if unlocked():
		return [{"what":"sun door","at":SUN,"verb":"enter","radius":1.4}]
	var w := worlds[target]
	return [{"what":"jump into "+PLACES[w.kind],"at":w.portal,"verb":"jump","radius":0.45}]
