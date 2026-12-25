extends "res://yard/game.gd"

const Hero = preload("hero.gd")
const Cam = preload("res://kit/cam.gd")
const Marks = preload("res://kit/marks.gd")
const Land = preload("land.gd")
const Screen = preload("screen.gd")
const UP = Vector3.UP
const DEEDS = ["Reach the high star","Beat ","Crack three caches","Find eight blue notes","Run the time hoops","Survey the valley"]
var h: Hero
var cam: Cam
var home: Land
var world: Land
var worlds: Array[Land] = []
var hud
var stars := 0
var needed := 0
var cells := 0
var task := 0
var dialog := ""
var speaker := ""
var delay := 0.0
var message := ""
var toast := 0.0
var prompt := ""
var flash := 0.0
var mode := 0
var phase := 1
var boss
var use_lock := 0.0
var win_time := 0.0
var held

func about() -> Dictionary:
	return {"title":"Star Tuner  •  The Silent Array","steer":"camera","minutes":12,"skills":[1,2,3,4,5,6,7,8,9,10],
		"buttons":{"a":"jump, swim up, confirm","b":"punch, combo kick, throw","x":"use, talk, take, put down","y":"call station","zl":"crouch, slide, dive, air slam","zr":"heavy strike","r":"dodge","l":"target foe","select":"field chart"},
		"manual":"Zip is a repair bot. Restart the Array by earning gold stars and fitting the first power cell from every moon. Enter a coloured hoop with X. Do any deeds on the chart in any order. Y calls the station. A returns, B cancels. At home pick up the numbered cell and fit it in the matching socket with X. More stars open more moons. Start the console when full and stop Hush. Left stick runs, right looks. Hold A for height, chain three running jumps or kick off a wall. Grab lips and poles by pushing into them. ZL crouches or slides. Add A for a flip or a running long jump. In air ZL slams. In water A rises and ZL dives. B punches and kicks, ZR winds up, R rolls through blows, L locks on. X talks, reads, opens and carries. A closes text. B throws. Orange windups, long falls, lava, cold and drowning hurt. Silver charge heals. Death costs a spare bot. Select recalls the chart."}

func build(r: RandomNumberGenerator):
	Lib.style = "toon"
	h = Hero.new("acrobat",{"model":"animated_robot/robot","tall":1.55,"run":7.15,"jump":2.05,"tap":0.68,"gain":24.0,"brake":29.0,"air":0.8,"gravity":24.0,"step":0.38,
		"swim":4.2,"breath":10.0,"climb":3.6,"wall_slide":2.5,"power":0.34,"reach":2.05,"roll":3.2,"lock":12.0,"fall_safe":8.0,"fall_hurt":0.07,"lives":8-int(Yard.hard*4),"bottom":-8.0})
	h.position = Vector3(r.randf_range(-1.0,1.0),0.12,6.0)
	add_child(h)
	h.picked.connect(func(n): held = n; Yard.did("take"); use_lock = 0.32)
	h.let_go.connect(func(_n,_how): use_lock = 0.3; held = null)
	h.landed.connect(func(_v):
		if world and world!=home: world.trip.slam())
	h.died.connect(func(_why): world.course = 0)
	h.returned.connect(func(): Yard.here = ""; cam.snap())
	h.hurt.connect(func(_d,_s): flash = 0.26; cam.shake(0.23))
	cam = Cam.new(h,{"distance":6.8,"height":0.85,"tilt":-0.26,"fov":65.0,"lag":0.10,"speed":2.8,"drift":0.85})
	add_child(cam)
	var options := [0,1,2,3,4,5]
	var n := 3 if Yard.hard < 0.3 else 4 if Yard.hard < 0.75 else 5
	needed = 2*n + 2
	home = Land.new()
	add_child(home)
	home.setup(self,r,-1,-1)
	world = home
	for i in n:
		var moon := Land.new()
		worlds.append(moon)
		add_child(moon)
		moon.need = [0,0,3,6,9][i]
		moon.setup(self,r,i,options.pop_at(r.randi_range(0,options.size()-1)))
		moon.hide()
		moon.process_mode = PROCESS_MODE_DISABLED
	Yard.spots = home.graph
	home.station(worlds)
	home.art.light()
	if not Lib.dark:
		hud = Screen.new()
		hud.g = self
		add_child(hud)
		var radio = preload("radio.gd").new()
		radio.g = self
		add_child(radio)

func say(s: String, duration := 2.0):
	message = s
	toast = duration

func talk(who: String, words: String):
	speaker = who
	dialog = words
	delay = 0.38
	h.stop()
	world.process_mode = PROCESS_MODE_DISABLED

func ready_to_play() -> bool:
	return stars >= needed and cells == worlds.size()

func transfer(to: Land):
	world.hide()
	world.process_mode = PROCESS_MODE_DISABLED
	world.course = 0
	var from := world
	world = to
	world.show()
	world.process_mode = PROCESS_MODE_INHERIT
	Yard.spots = world.graph
	Yard.here = ""
	h.foe = null
	h.fight.stop()
	use_lock = 0.45
	var p := world.origin
	var yaw := 0.0
	if world == home:
		p = from.gate.position*(0.55 if from.count and not from.fitted else 0.44)
		yaw = atan2(p.x,p.z)
		if from.count and not from.fitted:
			yaw += PI
		if from.count and not from.fitted and not from.cell.visible:
			from.eject()
		say("Cell %d ready   •   X to lift"%(from.index+1) if not from.fitted and from.count else "Back at the Array")
	else:
		p.z += 3.0
		Yard.did("choose the way")
		talk(to.title,"chart")
	h.put(p+UP*0.08,yaw)
	h.checkpoint = p+UP*0.08
	h.checkpoint_face = yaw
	h.last_safe = p
	h.safe = 1.4
	h.heal(0.25)
	world.checkpoint = 0
	Yard.did("portal")
	Yard.did("checkpoint")
	cam.snap()
	home.art.sky_for(world)
	select_job()

func select_job():
	if world == home:
		return
	var priority := [1,0,2,3,4,5]
	if world.index == 0:
		priority = [4,1,0,2,3,5]
	elif world.index == 1:
		priority = [1,2,0,3,4,5]
	for k in priority:
		if not world.stars[k]:
			task = k
			return
	task = -1

func award(i: int):
	if world == home or world.stars[i]:
		return
	world.stars[i] = true
	world.count += 1
	stars += 1
	if stars <= needed:
		Yard.gain(0.68/needed,world.title+" • "+deed(i))
	else:
		Yard.treat("encore star")
	h.heal(0.3)
	Marks.burst(self,h.position+UP,"stars",2.1)
	say("Star %02d    %s"%[stars,deed(i)],2.7)
	select_job()

func deed(i: int) -> String:
	if i == 5:
		return world.trip.SPECIAL[world.biome]
	if i == 1:
		return DEEDS[1]+Land.RULERS[world.biome]
	return DEEDS[i]

func install(w: Land):
	w.fitted = true
	cells += 1
	w.cell.visible = true
	w.cell.remove_from_group("carry")
	w.cell.freeze = true
	w.cell.collision_layer = 0
	w.cell.collision_mask = 0
	w.cell.rotation = Vector3.ZERO
	w.cell.position = w.socket.position + UP*0.58
	Yard.did("sort")
	Yard.did("put down")
	Yard.did("come back with it")
	Yard.did("light")
	Yard.gain(0.20/worlds.size(),"power channel %d"%(w.index+1))
	say("Channel %d online"%(w.index+1))
	Marks.burst(self,w.cell.position,"sparks",1.4)

func start_fight():
	mode = 1
	Yard.gain(0.04,"woke the array")
	Yard.did("lever")
	h.heal(1)
	home.special.hide()
	for part in home.special.get_children():
		if part is StaticBody3D:
			part.collision_layer = 0
	boss = home.enemy(Vector3(0,0,-11),true,true)
	boss.died.connect(func(_foe): mode = 2; win_time = 1.35; h.safe = 4.0)
	say("Jump the wave!   Strike after the flash",3.45)

func _physics_process(dt: float):
	if Yard.ended:
		return

	use_lock -= dt
	toast -= dt
	flash -= dt
	prompt = ""
	if dialog:
		delay -= dt
		var dock := speaker == "RETURN TO THE ARRAY?"
		if delay <= 0 and (Input.is_action_pressed("a") or dock and Input.is_action_pressed("b")):
			dialog = ""
			h.stop(false)
			world.process_mode = PROCESS_MODE_INHERIT
			use_lock = 0.3
			if dock and Input.is_action_pressed("a"):
				transfer(home)
		return
	if mode == 2:
		win_time -= dt
		if win_time <= 0:
			Yard.gain(0.08,"The moons sing again")
			Yard.over(true)
		return
	if h.mode == "dead":
		return
	if mode == 1:
		if phase == 1 and boss.hearts <= boss.hearts_max*0.5:
			Yard.did("boss phase")
			phase = 2
			boss.run *= 1.4
			boss.gap *= 0.6
			for m in boss.attacks:
				m.wind *= 0.78
				if m.do == "slam":
					m.wave = 12.0
			boss.safe = 1.18
			boss.do_blow("crescendo")
			say("Hush   /   Overdrive")
			Marks.burst(self,boss.position+UP,"magic",1.8)
		return
	var p := h.position
	var use := use_lock <= 0 and Input.is_action_just_pressed("x")
	if world == home:
		at_home(p,use)
	else:
		away(p,use,dt)

func at_home(p: Vector3, use: bool):
	for w in worlds:
		if w.fitted or not w.cell.visible:
			continue
		var c := w.cell
		if c.position.y < -3.0:
			w.eject()
		if c == held:
			prompt = "Cell %02d     X  Fit or drop     B  Throw"%(w.index+1)
			if p.distance_to(w.socket.position) < 2.15:
				prompt = "X  Fit cell "+str(w.index+1)
			return
		if c.position.distance_to(w.socket.position + UP*0.45) < 1.6 and c.linear_velocity.length() < 6.0:
			install(w)
			return
		if p.distance_to(c.position)<2.2:
			prompt = "X  Lift cell "+str(w.index+1)
			return
	for w in worlds:
		if p.distance_to(w.gate.position) < 2.5:
			if stars < w.need:
				prompt = "Needs %d stars"%w.need
			else:
				prompt = "X  "+w.title
				if use:
					transfer(w)
			return
		if p.distance_to(w.socket.position) < 2.2:
			prompt = "Channel %d   /   %s"%[w.index+1,"online" if w.fitted else w.title]
	if p.distance_to(home.special.position)<2.4:
		prompt = "X  Broadcast" if ready_to_play() else "Collect stars and fit all cells"
		if use and ready_to_play():
			start_fight()
	elif p.distance_to(home.guide.position) < 2.2:
		prompt = "X  Nix"
		if use:
			Yard.did("talk")
			talk("NIX    /    Station chief","Someone swallowed the music!\nWin stars in the hoops. Bring each\nmoon’s cell to its numbered pad.")
	elif p.distance_to(home.signpost.position) < 2.1:
		prompt = "X  Flight school"
		if use:
			talk("FLIGHT SCHOOL","Chain three running jumps to spin.\nZL + A flips or long jumps at speed.\nPress ZL in midair to slam.")

func near(a: Vector3,b: Vector3,r: float,height: float) -> bool:
	var d := a-b
	return absf(d.y)<height and d.x*d.x+d.z*d.z<r*r

func away(p: Vector3, use: bool, dt: float):
	var w := world
	if h.mode in ["ground","swim"] and Input.is_action_just_pressed("select"):
		talk(w.title,"chart")
		return
	if Input.is_action_just_pressed("y") and h.mode in ["ground","swim"] and use_lock <= 0:
		talk("RETURN TO THE ARRAY?","Your stars and caches are safe.\nA    Fly home         B    Stay here")
		return
	if h.mode == "ground" and h._ticks % 6 == 0:
		for k in w.basic:
			var at: Vector3 = w.spots[k]
			if k != w.checkpoint and near(p,at,2.15,0.2):
				w.checkpoint = k
				h.checkpoint = at+UP*0.12
				h.checkpoint_face = h.face
				Yard.did("checkpoint")
				break
	w.trip.step(dt,p,use)
	if not w.stars[0] and near(p,w.peak.position,1.65,1.7) and p.y >= w.peak.position.y-0.3:
		w.peak.hide()
		award(0)
	for item in w.notes:
		if item.visible and near(p,item.position,1.18,1.4):
			item.hide()
			Yard.treat("blue note")
			Marks.burst(self,item.position+UP,"magic")
			if notes_left()==0:
				award(3)
			else:
				say("Blue notes   %d / 8"%(8-notes_left()),1.45)
	for item in w.coins:
		if item.visible and near(p,item.position,1.05,1.3):
			item.hide()
			Yard.treat("charge")
			h.heal(0.18)
			Marks.burst(self,item.position+UP*0.7,"stars")
	if p.distance_to(w.guide.position)<2:
		prompt = "X  Start hoop race"
		if use:
			w.course = 1
			w.clock = w.limit
			Yard.did("talk")
			Yard.did("race")
			talk("PIP    /    Course marshal","Run the pink hoops in order.\nYou have %d seconds from here.\nMiss one? Come back and try again."%int(w.limit))
			return
	elif p.distance_to(w.signpost.position)<2.0:
		prompt = "X  Read cache code"
		if use:
			talk("FIELD LOG","Three chests. One melody.\n"+code()+"\nA wrong note resets the locks.")
	if w.course > 0:
		w.clock -= dt
		if w.clock <= 0:
			w.course = 0
			if task == 4: task = 1 if not w.stars[1] else 0 if not w.stars[0] else 2
			say("Out of time")
		elif near(p,w.flags[w.course-1].position,2,2.1):
			w.course += 1
			Yard.treat("time hoop")
			if w.course > w.flags.size():
				w.course = 0
				Yard.did("in time")
				award(4)
	if not w.stars[2]:
		for i in 3:
			var n: Node3D = w.caches[i]
			if near(p,n.position,2.05,1.55) and p.y>n.position.y-0.45:
				prompt = "X  "+Land.SYMBOL[i]+" cache"
				if use:
					if w.sequence[w.opened] == i:
						w.opened += 1
						Yard.treat("cache")
						Yard.did("open")
						Yard.did("chest")
						Marks.burst(self,n.position+UP,"magic")
						say(Land.SYMBOL[i]+"   /   %d of 3"%w.opened)
						if w.opened == 3:
							Yard.did("code")
							award(2)
					elif w.opened == 0 or w.sequence[w.opened-1] != i:
						w.opened = 0
						say("Reset!   Read the field log")
					use_lock = 0.38

func code() -> String:
	var list := PackedStringArray()
	for i in world.sequence:
		list.append(Land.SYMBOL[i])
	return "   ›   ".join(list)

func notes_left() -> int:
	var left := 0
	for m in world.notes:
		left += int(m.visible)
	return left

func go(what: String, at, verb := "go", radius := 0.75, key := "") -> Array:
	var w := {"what":what,"at":at,"verb":verb,"radius":radius}
	var pos: Vector3 = at.position if at is Node3D else at
	if key and h.position.distance_to(pos)<radius:
		w.press = key
	return [w]

func quota(w: Land) -> int:
	return 3 if w.index<2 else 2

func wants() -> Array:
	if not h or Yard.ended or mode == 2:
		return []
	if dialog:
		return [{"what":"read "+speaker,"press":"a"}]
	if mode == 1:
		return [boss.want(1.25,6.0)]
	if world == home:
		for w in worlds:
			if w.fitted or not w.cell.visible:
				continue
			if held == w.cell:
				return go("fit "+w.title,w.socket,"put",1.77,"x")
			return go("lift "+w.title,w.cell,"take",1.3,"x")
		if ready_to_play():
			return go("broadcast",home.special,"use",1.65,"x")
		for w in worlds:
			if w.count < quota(w) and w.need<=stars and (not w.fitted or stars<needed):
				return go("visit "+w.title,w.gate,"enter",1.85,"x")
		for w in worlds:
			if w.need <= stars and (w.count == 0 or w.count < 6 and stars<needed):
				return go("visit "+w.title,w.gate,"enter",1.85,"x")
		return []
	var w := world
	if w.count>=quota(w) or w.count>0 and stars>=needed:
		return [{"what":"recall","press":"y"}]
	match task:
		0: return go("high star",w.peak)
		1: return [w.boss.want(1.25,5.0)]
		2:
			var i: int = w.sequence[w.opened]
			return go("open "+Land.SYMBOL[i],w.caches[i],"open",1.6,"x")
		3:
			for m in w.notes:
				if m.visible:
					return go("note "+str(notes_left()),m)
		4:
			if w.course:
				return go("hoop "+str(w.course),w.flags[w.course-1])
			return go("race",w.guide,"talk",1.55,"x")
	return go(deed(5),w.trip.star)
