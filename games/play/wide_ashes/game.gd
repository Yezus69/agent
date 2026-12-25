extends "res://yard/game.gd"

const Land := preload("res://play/wide_ashes/country.gd")
const Hunter := preload("res://play/wide_ashes/hunter.gd")
const FX := preload("res://kit/marks.gd")
const UP := Vector3.UP
const WEAPONS := ["rpg_characters/warrior_sword","axe/axe_296c1036","sword/sword_e0212152"]
const NAMES := ["Briar","Bell axe","Longsun"]
const REACH := [2.0,2.48,3.06]
const WEIGHT := [1.0,1.85,1.50]
const TEMPO := [0.51,0.91,0.69]
const STATS := ["Life","Breath","Force"]
var hero := CharacterBody3D.new()
var land := Land.new()
var cam := Camera3D.new()
var skin: Node3D
var stag: Node3D
var blade: Node3D
var fires := {}
var lords := {}
var foes := []
var loot := []
var vaults := []
var kindled := [false,false,false]
var coals := 0
var hunt := {}
var voice
var gate_body: StaticBody3D
var casks := []
var gate: Node3D
var camp: Node3D
var grave: Node3D
var coins := 0
var lost := 0
var stats := [0,0,0]
var gear := [0]
var weapon := 0
var flasks := 3
var arcs := 0
var clock := 0.0
var yaw := 0.0
var pitch := -0.025
var focus
var riding := false
var sneak := false
var blocked := false
var lockout := 0.0
var stun := 0.0
var captor
var invincible := 0.0
var roll := 0.0
var frost := 0.0
var direction := Vector3.ZERO
var energy := 1.0
var tired := 0.0
var chain := 0
var combo_timer := 0.0
var hit_at := 0.0
var swing := ""
var poison := 0.0
var danger := 0.0
var toast := ""
var toast_time := 0.0
var guard_time := 0.0
var heal_timer := 0.0
var nearest
var info := ""
var death := 0.0
var last_floor := Vector3.ZERO
var respawn := Vector3.ZERO
var climbing := 0.0
var climb_a: Vector3
var climb_b: Vector3
var display
var day := 0.0
var rain := 0.0
var cycle := 0.0
var opened := false
var end_time := 0.0
var goal_id := 0

func about() -> Dictionary:
	return {"title":"The Sun in Cinders","steer":"camera","minutes":9,"skills":[1,2,3,4,5,6,7,8,9,10],
	"manual":"Three lords stole the sun's rim. A gold flame over a pass or cave marks a coffer. Kill its keeper and open it for a cold coal. X puts a coal in a lord’s fire. Stoke it with Y to make that lord mortal. Follow the coloured spires of cinders, defeat each lord and bring all three arcs to the great ring at the first fire. Choose any order. Armoured foes turn weak cuts. Find heavier blades or spend cinders on Force. X rests at a fire, heals and refills flasks but revives common foes. At a fire spend cinders with Left for Life, Down for Breath, Right for Force. Death drops unspent cinders. Touch the blue flame before dying again. Sneak behind a foe and strike. Face a blow with your shield or roll through it. Red attacks ignore shields. Breath fuels attacks, rolls and magic. Y fires a bolt. Down away from fire stuns nearby guards with frost and slows a lord’s windup. Leave green water before the poison fills. Cliffs kill. Release a folded ladder from above.",
	"buttons":{"b":"strike / combo","x":"rest, open, take, climb or set arcs","zr":"heavy blow","r":"evade","y":"cast ember / stoke","d_up":"drink flask","l":"lock or release","a":"jump","zl":"guard, sneak when quiet","select":"call or dismiss hart","d_left":"Life at fire / change weapon","d_down":"Breath at fire / frost ring","d_right":"Force at fire / change weapon"}}

func build(r:RandomNumberGenerator):
	day = r.randf_range(0.03,0.40)
	cycle = r.randf_range(0,TAU)
	add_child(land)
	land.lay(self,r)
	_choose_vault()
	gate = object(land.gate,"Eclipse Gate",Vector3(6,10,1))
	camp = fires[-1]
	respawn = land.start_at
	last_floor = respawn
	hero.collision_layer = 2
	hero.collision_mask = 1|4|8
	hero.floor_snap_length = 0.6
	hero.floor_max_angle = 0.91
	var col := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.39
	cap.height = 1.75
	col.shape = cap
	col.position.y = 0.875
	hero.add_child(col)
	add_child(hero)
	hero.position = respawn
	Yard.me = hero
	Yard.tall = 1.75
	cam.fov = 61
	cam.far = 410
	add_child(cam)
	cam.make_current()
	if not Lib.dark:
		_art()
		voice = preload("res://play/wide_ashes/voice.gd").new()
		add_child(voice)
	_camera(0.0)

func _sound(key:String,level:=0.0,tone:=1.0):
	if voice: voice.strike(key,level,tone)

func object(at:Vector3,kind:String,size:Vector3) -> Node3D:
	var n := Node3D.new()
	n.position = at
	add_child(n)
	Yard.thing(n,kind,{"use":true,"good":true,"size":size})
	return n

func fire(at:Vector3,id:int):
	var f := object(at,"Rest fire",Vector3(1.2,1.4,1.2))
	fires[id] = f
	if Lib.dark: return
	f.add_child(Lib.make("campfire/bonfire_lowpoly_5bfbb9ff",0.62))
	FX.flame(f,1.55)

func vault(at:Vector3,guard_at:Vector3,tag:String,dir:Vector3):
	var guard = _foe(guard_at,6 if vaults.size()>0 else 5)
	guard.guarding = true
	var side := dir.cross(UP)
	cask(land.on(at+dir*1.24+side*0.52))
	cask(land.on(at-dir*1.32-side*0.42))
	guard.title = "Kiln keeper "+str(vaults.size()+1)
	var chest := object(at,"Sun coffer",Vector3(1.5,0.8,0.9))
	chest.rotation.y = atan2(dir.z,-dir.x)
	if not Lib.dark: chest.add_child(Lib.make("fantasy_props_megakit/chest_wood",0.81))
	chest.set_meta("weapon",[1,2,-1][vaults.size()])
	chest.set_meta("guardian",guard)
	chest.set_meta("coffer",true)
	var v := {"chest":chest,"guard":guard,"name":tag,"done":false}
	vaults.append(v)
	loot.append(chest)
	return guard

func _choose_vault():
	hunt = {}
	var best := INF
	for v in vaults:
		if v.done: continue
		var pos: Vector3 = v.chest.position
		var weight: float = hero.position.distance_to(pos)+pos.distance_to(fires[goal_id].position)+v.guard.ward*12
		if weight<best:
			best = weight
			hunt = v

func _take_coal(n:Node3D):
	if n.get_meta("guardian").hp>0:
		say("The kiln keeper holds the seal")
		return
	if not Lib.dark: Lib.play(n.get_child(0),"open")
	for v in vaults:
		if v.chest==n: v.done = true
	Yard.did("chest")
	_sound("arc",-5,1.4)
	Yard.did("open")
	Yard.did("take")
	Yard.gain(0.05,"cold coal")
	coals += 1
	loot.erase(n)
	var w:int = n.get_meta("weapon")
	if w>0 and w not in gear:
		gear.append(w)
		equip(w)
	else:
		coins += 2
	say("Cold coal   /   kindle a lord’s fire")
	FX.burst(self,n.position+UP,"stars",1.45)
	if hunt and hunt.done: _choose_vault()

func _kindle(f:Node3D):
	var id: int = fires.find_key(f)
	if not true in kindled: Yard.did("choose the way")
	kindled[id] = true
	goal_id = id
	f.remove_meta("coal")
	Yard.did("light")
	Yard.did("burn")
	Yard.gain(0.04,"burnt the binding of "+lords[id].title)
	FX.wave(self,f.position,5,0.6,Color("fff78c"))
	_play("cast")
	lockout = 0.73
	say(lords[id].title+"   /   unbound")

func _can_set(f:Node3D) -> bool:
	var id:int = fires.find_key(f)
	return id>=0 and not kindled[id] and not f.has_meta("coal") and coals>0


func _drop(at:Vector3,kind:int):
	if kind in gear: return
	var n := object(at,NAMES[kind],Vector3(0.7,1.4,0.7))
	n.set_meta("weapon",kind)
	loot.append(n)
	if not Lib.dark:
		n.add_child(Lib.make(WEAPONS[kind],1.5))
		FX.flame(n,0.8,Color("ffd568"))

func cask(at:Vector3):
	var b := RigidBody3D.new()
	add_child(b)
	b.mass = 1.45
	b.collision_layer = 8
	b.collision_mask = 1|8
	var col := CollisionShape3D.new()
	var shape := CylinderShape3D.new()
	shape.radius = 0.36
	shape.height = 0.92
	col.shape = shape
	b.add_child(col)
	b.position = at+UP*0.53
	casks.append(b)
	if not Lib.dark:
		var m := Lib.make("fantasy_props_megakit/barrel",0.93)
		b.add_child(m)
		m.position = -UP*0.46

func jostle(at:Vector3,radius:float):
	for b in casks:
		var d:Vector3 = b.position-at
		if d.length()<radius:
			b.apply_impulse((flat(d).normalized()+UP*0.48)*7.0,UP*0.31)

func _foe(at:Vector3,id:int):
	var f := Hunter.new()
	add_child(f)
	f.setup(self,at,id)
	foes.append(f)
	return f

func lord(at:Vector3,id:int):
	lords[id] = _foe(at,id)

func sentry(at:Vector3,id:int):
	_foe(at,id+3)

func summon(by):
	for f in foes:
		if f.summoned and f.hp>0: return
	var pet = _foe(land.on(by.position+by.basis.x*3),3 if by.id==0 else 4)
	pet.summoned = true
	pet._wake()
	FX.burst(self,pet.position+UP,"magic",2)

func flat(v:Vector3) -> Vector3:
	return Vector3(v.x,0,v.z)

func clear(a:Vector3,b:Vector3) -> bool:
	return get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(a+UP,b+UP,1)).is_empty()

func say(words:String):
	toast = words
	toast_time = 2.8

func felled(f):
	_sound("arc" if f.boss else "blow")
	Yard.did("down a foe")
	coins += 5 if f.boss else (3 if f.id==6 else 1)
	if f==focus: focus = null
	if f.boss:
		arcs += 1
		Yard.gain(0.14,f.title+"   /   sun arc")
		say("Sun arc recovered     %d / 3"%arcs)
		if f.id==0: _drop(land.on(f.position),1)
		if f.id==1: _drop(land.on(f.position),2)
		_choose()
		_choose_vault()
	else: Yard.treat(f.title)
	FX.burst(self,f.position+UP,"stars",2.0)

func _choose():
	var best := INF
	for i in 3:
		var f = lords[i]
		if f.hp<=0: continue
		var value: float = hero.position.distance_to(f.home)+f.ward*maxf(0,240-stats[2]*45)-(500 if kindled[i] or fires[i].has_meta("coal") else 0)
		if value<best:
			best = value
			goal_id = i

func _refill(f):
	camp = f
	respawn = land.on(f.position+flat(hero.position-f.position).normalized()*1.65)
	flasks = 3
	poison = 0
	energy = 1
	Yard.heal(1.0,"fire")
	Yard.did("checkpoint")
	focus = null
	for foe in foes:
		if not foe.summoned and not foe.boss: foe.reset()
		elif foe.summoned:
			foe.hp = 0
			foe.collision_layer = 0
			foe.alert = false
			foe.mode = "dead"
			foe.hide()
	say("Rested   /   the fallen wake")
	lockout = 0.6
	_sound("fire")
	_play("sit")

func _pay(i:int):
	if coins<cost(): return
	coins -= cost()
	stats[i] += 1
	Yard.did("prepare")
	Yard.did("buy")
	Yard.treat(STATS[i])
	say(STATS[i]+"   +1")
	FX.burst(self,hero.position+UP,"stars")

func cost() -> int:
	return 2+int((stats[0]+stats[1]+stats[2])/2.0)

func _scan():
	var p := hero.position
	nearest = null
	info = ""
	var dis := INF
	if p.distance_to(gate.position)<3.6:
		nearest = gate
		info = "X    Set the sun arcs" if arcs==3 else "Eclipse Gate   /   needs three arcs"
	for n in loot:
		var d := p.distance_to(n.position)
		if d<2.6 and d<dis:
			dis = d
			nearest = n
			if n.has_meta("coffer"):
				info = "X    Open sun coffer" if n.get_meta("guardian").hp<=0 else "Sealed by the kiln keeper"
			else: info = "X    Take "+NAMES[n.get_meta("weapon")]
	for n in fires.values():
		if p.distance_to(n.position)<3.1 and dis==INF:
			nearest = n
			info = "X    Rest"
			if _can_set(n): info = "X    Rest and place coal"
			if n.has_meta("coal"): info = "Y    Stoke the coal"
	if p.distance_to(land.ladder_head)<2.6:
		nearest = land
		info = "X    Descend" if land.lowered else "X    Release ladder"
	elif p.distance_to(land.ladder_foot)<2.6 and land.lowered:
		nearest = land
		info = "X    Climb"
	if grave and p.distance_to(grave.position)<2.4:
		coins += lost
		Yard.did("take")
		Yard.treat("recovered cinders")
		say("Recovered   +%d"%lost)
		grave.queue_free()
		grave = null

func _use():
	if nearest==gate:
		if arcs<3: return
		riding = false
		if stag:
			stag.visible = false
			skin.position.y = 0.0
		focus = null
		hero.rotation.y = atan2(hero.position.x-gate.position.x,hero.position.z-gate.position.z)
		_sound("arc")
		Yard.did("unlock")
		Yard.did("come back with it")
		Yard.did("open")
		Yard.gain(0.13,"daylight")
		opened = true
		gate_body.collision_layer = 0
		_play("cheer")
	elif nearest==land:
		if not land.lowered:
			land.lowered = true
			Yard.did("short cut")
			Yard.did("lever")
			say("The chain falls")
		else:
			var down := hero.position.distance_to(land.ladder_head)<3.0
			climb_a = land.ladder_head if down else land.ladder_foot
			climb_b = land.ladder_foot if down else land.ladder_head
			climbing = 3
			riding = false
			Yard.did("ladder")
			_play("climb")
	elif nearest in loot:
		if nearest.has_meta("coffer"):
			_take_coal(nearest)
			return
		var w: int = nearest.get_meta("weapon")
		loot.erase(nearest)
		nearest.queue_free()
		if not w in gear: gear.append(w)
		equip(w)
		Yard.treat(NAMES[w])
		Yard.did("take")
		nearest = null
	elif nearest in fires.values():
		_refill(nearest)
		if _can_set(nearest):
			nearest.set_meta("coal",true)
			coals -= 1
			Yard.did("put down")
			say("Stoke the coal with Y")


func equip(w:int):
	weapon = w
	if blade: blade.queue_free()
	if skin: blade = hold(skin,WEAPONS[w],[1.1,1.55,1.72][w])
	say(NAMES[w]+"   /   equipped")

func _die():
	if grave: grave.queue_free()
	grave = null
	lost = coins
	coins = 0
	if lost>0:
		grave = object(last_floor,"Lost cinders",Vector3.ONE)
		FX.flame(grave,1.6,Color("66ddff"))
	_sound("lose")
	death = 2.0
	riding = false
	if stag:
		stag.hide()
		skin.position.y = 0
	focus = null
	swing = ""
	captor = null
	heal_timer = 0
	roll = 0
	_play("die")
	say("Fallen     /     %d cinders left behind"%lost)

func damage(amount:float,enemy):
	if invincible>0 or death>0 or climbing>0:
		if roll>0: Yard.did("dodge a strike")
		return
	var push := 0.0
	if enemy:
		var f := flat(enemy.position-hero.position).normalized()
		if blocked and f.dot(-hero.basis.z)>-0.1 and not enemy.unblockable() and energy>=0.12:
			FX.burst(self,hero.position+UP+f*0.5)
			if guard_time<0.25:
				enemy.stun(1.45)
				_sound("parry")
				Yard.did("parry")
			else:
				_spend(0.12)
				Yard.did("block")
			return
		_sound("hurt")
		if enemy.strike=="seize":
			stun = 0.91
			captor = enemy
			enemy.timer = maxf(enemy.timer,1.3)
			riding = false
		else:
			push = 4.5 if enemy.boss else 2.7
			hero.velocity -= f*push
			stun = 0.26
			Yard.did("knocked back")
		_play("hit")
		swing = ""
		lockout = 0
		invincible = 0.61
	danger = 0.4
	Yard.hurt(amount/(1+stats[0]*0.32),enemy.title if enemy else "poison")
	if Yard.health<=0: _die()

func _spend(cost_:float) -> bool:
	var price:float = cost_/(1.0+stats[1]*0.27)
	if energy<price:
		if tired>0.66: Yard.did("stamina gone")
		return false
	energy -= price
	tired = 0.68
	return true

func target(reach:float):
	var best = null
	var low := INF
	for f in foes:
		if f.hp<=0: continue
		var gap:Vector3 = f.position-hero.position
		var d := gap.length()
		if d>reach: continue
		var value := d+1.5*cam.basis.z.dot(gap.normalized())
		if value<low and clear(hero.position,f.position):
			low = value
			best = f
	return best

func _attack(kind:String):
	var heavy := kind=="heavy"
	var magic := kind=="cast"
	var pace: float = TEMPO[weapon]*(1.46 if heavy else 1.0)
	if magic: pace = 0.8
	if not _spend(0.43 if magic else ((0.29 if heavy else 0.155)*sqrt(WEIGHT[weapon]))): return
	chain = (chain+1)%3 if combo_timer>0 and not heavy else 0
	combo_timer = pace+0.42
	lockout = pace
	hit_at = pace*(0.58 if heavy else 0.41)
	swing = kind
	var f = focus if focus else target(14.0 if magic else 4.6)
	if f:
		var to: Vector3 = f.position-hero.position
		hero.rotation.y = atan2(-to.x,-to.z)
	_play(kind if heavy or magic else "attack"+str(chain+1),(1.53 if heavy else 0.75)/pace)

func _strike():
	var heavy := swing=="heavy"
	var magic := swing=="cast"
	var range_: float = REACH[weapon]+(0.4 if heavy else 0.0)+(0.65 if riding else 0.0)
	var force: float = WEIGHT[weapon]*(1.0+0.18*stats[2])*(1.88 if heavy else (1.4 if chain==2 else 1.0))
	if magic:
		_sound("cast")
		Yard.did("shoot")
		range_ = 14
		force = 1.3+stats[2]*0.3
		FX.burst(self,hero.position+UP-hero.basis.z,"magic",1.0,Color("ff9343"))
	else:
		_sound("cut",0.0,0.7 if heavy else 1.2)
		if display: display.slash(hero,range_,heavy,chain%2==1)
		for b in casks:
			var offset: Vector3 = b.position-hero.position
			if offset.length()<range_ and hero.basis.z.dot(offset)<0:
				b.apply_impulse((flat(offset).normalized()+UP*0.45)*(8 if heavy else 5),UP*0.31)
				Yard.did("push")
	swing = ""
	for f in foes.duplicate():
		if f.hp<=0: continue
		var to: Vector3 = f.position-hero.position
		if absf(to.y)>2.4 or to.length()>range_+f.radius: continue
		if -hero.basis.z.dot(flat(to).normalized())<(0.9 if magic else (-0.35 if heavy else 0.0)): continue
		if not clear(hero.position,f.position): continue
		var back: bool = not magic and not f.alert and f.basis.z.dot(to.normalized())< -0.4
		if back: Yard.did("backstab")
		if heavy: Yard.did("heavy strike")
		if chain>0 and not magic: Yard.did("combo")
		f.hurt(force*(3.6 if back else 1.0),heavy,back)
		if magic:
			if display: display.ray(hero.position+UP*1.3,f.position+UP)
			break


func _physics_process(dt):
	if Yard.ended: return
	clock += dt
	day = fmod(day+dt/218.0,1.0)
	if day>=0.53 and day-dt/218.0<0.53: Yard.did("night falls")
	rain = smoothstep(0.35,0.82,sin(cycle+clock*0.062))
	toast_time -= dt
	danger -= dt
	if opened:
		end_time += dt
		if end_time>=2.4: Yard.over(true)
	elif death>0:
		death -= dt
		if death<=0:
			Yard.died("returned to the fire")
			hero.position = respawn
			hero.velocity = Vector3.ZERO
			last_floor = respawn
			stun = 0
			invincible = 2
			for f in lords.values(): f.reset()
			_refill(camp)
	elif climbing>0:
		climbing -= dt
		var amount := clampf(1.0-climbing/3.0,0,1)
		var along := flat(land.ladder_head-land.ladder_foot).normalized()
		hero.position = climb_a.lerp(climb_b,amount)-along*sin(amount*PI)*0.72+UP*0.4
		hero.rotation.y = atan2(-along.x,-along.z)
		hero.velocity = Vector3.ZERO
	else:
		_scan()
		_move(dt)
		if death<=0:
			for f in foes:
				f.advance(dt)
				if death>0: break
	_camera(dt)
	if display:
		voice.walk(dt,hero,riding,rain)
		if land.lowered: land.ladder_art.scale.y = move_toward(land.ladder_art.scale.y,1.0,dt)


func _move(dt:float):
	lockout -= dt
	stun -= dt
	invincible -= dt
	roll -= dt
	combo_timer -= dt
	frost -= dt
	tired -= dt
	if tired<=0: energy = minf(1,energy+dt*0.39)
	if heal_timer>0:
		heal_timer -= dt
		if heal_timer<=0:
			Yard.heal(0.55,"sun flask")
			FX.burst(self,hero.position+UP,"stars")
	if focus and (focus.hp<=0 or hero.position.distance_to(focus.position)>19): focus = null
	if Input.is_action_just_pressed("l"):
		focus = null if focus else target(17.0)
		if focus: Yard.did("lock on")
	if Input.is_action_just_pressed("select") and lockout<=0 and stun<=0 and roll<=0:
		riding = not riding
		if riding: Yard.did("ride")
		FX.burst(self,hero.position,"leaves",1.5,Color("ffc472"))
	var wish := Input.get_vector("left","right","forward","back")
	var move := Vector3(wish.x,0,wish.y).rotated(UP,yaw)
	blocked = Input.is_action_pressed("zl") and lockout<=0 and stun<=0 and roll<=0
	guard_time = guard_time+dt if blocked else 0
	sneak = blocked and not riding and not focus
	if sneak and wish.length()>0.1 and guard_time<=dt: Yard.did("sneak")
	if lockout<=0 and stun<=0 and roll<=0:
		if Input.is_action_just_pressed("x") and nearest: _use()
		elif Input.is_action_just_pressed("d_up") and flasks>0 and Yard.health<0.98:
			flasks -= 1
			lockout = 0.84
			heal_timer = 0.54
			_play("eat")
			Yard.did("ration")
			_sound("brew")
			if target(10): Yard.did("heal in danger")
		elif Input.is_action_just_pressed("r") and hero.is_on_floor() and _spend(0.21):
			roll = 0.56
			invincible = 0.40
			direction = -hero.basis.z if move.length()<0.1 else move.normalized()
			if not riding: Yard.did("roll")
			_sound("roll")
			_play("roll" if not riding else "sit",1.4)
		elif Input.is_action_just_pressed("a") and hero.is_on_floor() and _spend(0.13):
			hero.velocity.y = 8.4 if riding else 7.1
			_play("jump")
		elif Input.is_action_just_pressed("d_down") and nearest not in fires.values() and frost<=0 and _spend(0.52):
			lockout = 0.63
			frost = 3.6
			_sound("cast",0,0.66)
			_play("cast")
			jostle(hero.position,5.6)
			FX.wave(self,hero.position,5.6,0.41,Color("79e8ff"),1.44)
			for f in foes:
				if f.hp<=0 or hero.position.distance_to(f.position)>5.6 or not clear(hero.position,f.position): continue
				f._wake()
				if not f.boss:
					f.stun(1.7)
					Yard.did("stun")
				elif f.mode=="wind":
					f.timer+=0.65
					f.wind+=0.65
				FX.burst(self,f.position+UP,"magic",1.0,Color("99eeff"))
		elif Input.is_action_pressed("zr"): _attack("heavy")
		elif Input.is_action_pressed("b"): _attack("cut")
		elif Input.is_action_pressed("y"):
			if nearest and nearest.has_meta("coal"): _kindle(nearest)
			else: _attack("cast")
		else:
			for i in 3:
				if Input.is_action_just_pressed(["d_left","d_down","d_right"][i]):
					if nearest in fires.values(): _pay(i)
					elif i!=1 and gear.size()>1: equip(gear[posmod(gear.find(weapon)+i-1,gear.size())])
	if swing:
		hit_at -= dt
		if hit_at<=0: _strike()
	var speed := 7.4 if riding else (1.9 if blocked else 4.7)
	if lockout>0: speed *= 0.54 if riding else 0.28
	var v := flat(hero.velocity)
	if captor:
		var pull := flat(captor.position-hero.position).normalized()
		if stun>0.28:
			v = pull*5.6
			hero.rotation.y = atan2(-pull.x,-pull.z)
		else:
			captor = null
			v = -pull*8.3
			hero.velocity.y = 4.6
			Yard.did("knocked back")
	elif roll>0:
		v = direction*(10 if riding else 7.3)
	elif stun<=0:
		if v.dot(move)< -3.0 and hero.is_on_floor() and v.dot(move)> -3.5: Yard.did("skid")
		v = v.move_toward(move*speed,(17 if riding else 28)*dt)
		var face: Vector3 = flat(focus.position-hero.position) if focus else move
		if face.length()>0.12 and lockout<=0:
			hero.rotation.y = rotate_toward(hero.rotation.y,atan2(-face.x,-face.z),dt*(6 if riding else 12))
	else: v = v.move_toward(Vector3.ZERO,8*dt)
	if skin:
		skin.position.y = 0.70 if riding else 0.0
		if riding: Lib.play(stag,"run" if v.length()>3 else ("walk" if v.length()>0.3 else "idle"))
		if lockout<=0 and roll<=0 and stun<=0 and hero.is_on_floor():
			_play("sit" if riding else ("sneak" if sneak and v.length()>0.2 else ("block" if blocked else ("run" if v.length()>3 else ("walk" if v.length()>0.3 else "idle")))))
	hero.velocity = v+UP*(hero.velocity.y-dt*24.0)
	var impact := hero.velocity.y
	hero.move_and_slide()
	for j in hero.get_slide_collision_count():
		var body := hero.get_slide_collision(j).get_collider()
		if body is RigidBody3D and v.length()>0.2:
			body.apply_central_impulse(v*0.68+UP*0.6)
			Yard.did("push")
	if hero.is_on_floor():
		if impact< -19:
			Yard.did("hard landing")
			Yard.hurt(1.0,"fell")
			_die()
			return
		if impact> -6: last_floor = hero.position
	if hero.position.y< -14:
		Yard.hurt(1,"chasm")
		_die()
		return
	if land.poisoned(hero.position):
		poison = minf(1,poison+dt*(0.24+Yard.hard*0.22)*(0.42 if riding else 1.0))
		if poison>=1:
			damage(0.13,null)
			poison = 0.68
	else:
		poison = maxf(0,poison-dt*0.19)

func _camera(dt:float):
	var stick := Input.get_vector("look_left","look_right","look_up","look_down")
	if opened:
		yaw = lerp_angle(yaw,hero.rotation.y,dt*4.0)
		pitch = lerpf(pitch,0.11,dt*3.4)
	elif focus:
		var diff:Vector3 = focus.position-hero.position
		yaw = lerp_angle(yaw,atan2(-diff.x,-diff.z),dt*7)
		pitch = lerpf(pitch,-0.22,dt*5)
	else:
		yaw -= dt*stick.x*3.25
		pitch = clampf(pitch-dt*stick.y*1.9,-0.62,0.34)
		if absf(stick.y)<0.05: pitch = move_toward(pitch,-0.20,dt*0.22)
	cam.rotation = Vector3(pitch,yaw,0)
	var pivot := hero.position+UP*(1.52+(0.56 if riding else 0.0))
	var arm := cam.basis.z*(5.5 if riding or focus else 4.85)
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(pivot,pivot+arm,1))
	if hit: arm = (hit.position-pivot)*0.91
	cam.position = pivot+arm
	if skin:
		skin.visible = arm.length()>1.48
		stag.visible = riding and arm.length()>1.6

func wants() -> Array:
	if opened or death>0: return []
	if Yard.health<0.52 and flasks>0 and heal_timer<=0 and lockout<=0:
		return [{"what":"drink flask","press":"up","verb":"heal"}]
	var p := hero.position
	var foe
	var distance := INF
	for f in foes:
		if f.hp<=0 or not f.alert or f.boss and not kindled[f.id]: continue
		var d := p.distance_to(f.position)
		if d<distance and (d<7 or f.boss):
			foe = f
			distance = d
	if foe: return [_battle(foe)]
	for n in loot:
		if not n.has_meta("coffer") and n.get_meta("weapon") not in gear and p.distance_to(n.position)<7:
			return [_interact(n,"recover sword")]
	if arcs==3: return [_interact(gate,"restore the sun")]
	if nearest in fires.values() and coins>=cost():
		return [{"what":"spend cinders","verb":"buy","at":nearest,"press":"right" if stats[2]<3 else "left","radius":2.8}]
	var hearth:Node3D = fires[goal_id]
	if not riding and p.distance_to(lords[goal_id].position)>27 and lockout<=0 and (nearest==null or nearest==fires[-1]):
		return [{"what":"call the hart","verb":"ride","press":"select"}]
	if not kindled[goal_id]:
		if hearth.has_meta("coal"):
			var w:Dictionary = _interact(hearth,"stoke "+Land.REGIONS[goal_id])
			if nearest==hearth: w.press = "y"
			return [w]
		if coals<1 and hunt:
			if hunt.guard.hp>0: return [_battle(hunt.guard)]
			return [_interact(hunt.chest,"coal in "+hunt.name)]
		return [_interact(hearth,"kindle "+Land.REGIONS[goal_id])]
	return [_battle(lords[goal_id])]

func _interact(n:Node3D,what:String):
	var w := {"what":what,"verb":"use","at":n,"radius":1.3}
	if nearest==n: w.press = "x"
	return w

func _battle(f):
	return {"what":f.title,"verb":"fight","at":f,"far":func():return maxf(0,hero.position.distance_to(f.position)-2.0)+3.5*f.hp}

func _play(move:String,speed:=1.0):
	if skin: Lib.play(skin,move,0.1,speed)

func hold(model:Node3D,words:String,tall:float,left:=false) -> Node3D:
	var bones:Skeleton3D = model.find_children("*","Skeleton3D",true,false)[0]
	for i in bones.get_bone_count():
		var n := bones.get_bone_name(i).to_lower()
		var fist := "fist_l" if left else "fist_r"
		if n!=fist and ("hand" not in n or ("left" if left else "right") not in n): continue
		var a := BoneAttachment3D.new()
		bones.add_child(a)
		a.bone_idx = i
		var thing := Lib.make(words,tall)
		var rest := model.global_transform.affine_inverse()*bones.global_transform*bones.get_bone_global_rest(i)
		a.add_child(thing)
		var orient := Basis.looking_at(UP,Vector3.RIGHT) if left else Basis(Vector3.RIGHT,-PI/2)
		thing.basis = rest.basis.inverse()*orient
		thing.position = thing.basis*Vector3(0,-tall*(0.5 if left else 0.16),0)
		return a
	return null

func _art():
	skin = Lib.make("rpg_characters/rogue",1.75)
	hero.add_child(skin)
	for m in skin.find_children("*","MeshInstance3D",true,false):
		if "Dagger" in m.name: m.hide()
	stag = Lib.make("ultimate_animated_animals/stag",2.2)
	hero.add_child(stag)
	stag.hide()
	for model in [skin,stag]:
		Lib._player(model).callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_IDLE
	equip(0)
	hold(skin,"fantasy_props_megakit/shield_wooden",0.72,true)
	display = preload("res://play/wide_ashes/display.gd").new()
	add_child(display)
	display.dress(self)
