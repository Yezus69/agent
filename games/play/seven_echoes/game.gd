extends "res://yard/game.gd"

const Marks = preload("res://kit/marks.gd")
const Keeper = preload("res://play/seven_echoes/keeper.gd")
var plan = preload("res://play/seven_echoes/district.gd").new()
var stone = preload("res://play/seven_echoes/stone.gd").new()
var hero = preload("res://play/seven_echoes/diver.gd").new()
var rooms := []
var edges := []
var cache := {}
var bag := []
var scored := {}
var reliquaries := {}
var foes := []
var lifts := []
var here = 0
var last = 0
var near := {}
var along := 0.0
var time := 0.0
var beat := 0
var heat := 0.0
var escaping = false
var air := 0.0
var checkpoint := Vector3.ZERO
var last_gain := 0.0
var msg := ""
var msg_time := 0.0
var prompt := ""
var map_open := false
var map_hold := 0.0
var last_hint := 0.0
var art
var hud
var plugs := []
var voices := 0
var choir := []
var dials := []

func about() -> Dictionary:
	return {"title":"Seven Echoes",
		"manual":"Salvage the pearl from a sunken carillon. Five instruments and two keeper voices wake the Seventh Bell. Read the arches. Remember each missing device and bring it back. Select shows your survey while held. Move with the left stick, look with the right. X opens reliquaries, retrieves their tools, works lifts and turns latches. A jumps, Spring jumps again in midair. Y uses the matching device near a threshold or a keeper. Hook crosses gaps, Crab fits low passages, Ballast sinks plates, Prism shows bridges, Frost freezes pools and hunters, Magnet scales iron. B pulses in combos, R rolls, ZL guards. Use Y on Basalt's raised fist. Break the Veil's anchor with the matching tool or double jump. Seat the voices in the order you won them. Dodge red rings and hurry through hot halls. Checkpoints remember your finds. Take the pearl back to the diving bell before your air runs out.",
		"buttons":{"a":"Jump","x":"Use / take","y":"Instrument","b":"Pulse","r":"Roll","zl":"Guard","select":"Survey"},
		"steer":"camera","minutes":9,"skills":[1,2,3,4,5,6,7,8,9,10]}

func build(r: RandomNumberGenerator):
	Lib.style = "toon"
	plan.generate(r)
	rooms = plan.rooms
	edges = plan.edges
	stone.build(self)
	for e in edges:
		if e.lock == 9: lifts.append(e)
	add_child(hero)
	checkpoint = -edges[0].d*3.1
	hero.build(self,checkpoint,edges[0].d)
	rooms[0].visited = true
	for room in rooms:
		var k = room.prize
		if k in [5,6]:
			enemy(room,k-3,false)
		elif k >= 0 or room.id == 0:
			var n = Node3D.new()
			add_child(n)
			n.position = room.p
			reliquaries[k] = {"node":n,"open":false}
			if k in range(5):
				cover(k,n.position)
			var what = (plan.TOOLS[plan.tools[k]] if k >= 0 and k < 5 else ("Pearl" if k == 7 else "Diving bell"))
			Yard.thing(n,what,{"good":true,"use":true,"size":Vector3(1.6,2,1.6)})
		elif room.id == 1:
			enemy(room,1,true)
		elif r.randf() < 0.5+0.42*Yard.hard:
			enemy(room,1 if r.randf() < 0.41 else 0,r.randf()<0.55)
	for sign in [-1,1]:
		var stop = Node3D.new()
		stop.position = rooms[24].p + edges[23].side * sign * 4.0
		add_child(stop)
		Yard.thing(stop,"Voice socket",{"use":true,"size":Vector3(1,1.8,1)})
		dials.append(stop)
	if not Lib.dark:
		art = preload("res://play/seven_echoes/temple.gd").new()
		art.build(self)
		hud = preload("res://play/seven_echoes/visor.gd").new()
		add_child(hud)
		hud.build(self)
	message("Find five tools and two voices. Ring the bell.",5)

func cover(k,p):
	var lid = RigidBody3D.new()
	lid.mass = 1.35
	lid.freeze = true
	lid.collision_layer = 8
	lid.collision_mask = 1 | 8
	add_child(lid)
	lid.position = p+Vector3.UP*1.28
	var col = CollisionShape3D.new()
	col.shape = CylinderShape3D.new()
	col.shape.radius = 0.83
	col.shape.height = 0.83
	lid.add_child(col)
	plugs.append(lid)
	reliquaries[k].lid = lid
	Yard.thing(lid,"Brass cover",{"use":true,"size":Vector3(1.66,0.83,1.66)})

func enemy(room,type,repeat):
	var f = Keeper.new()
	add_child(f)
	f.build(self,room,type,repeat)
	foes.append(f)
	room.foe = f

func passable(e):
	if e.solved or e.lock == 9:
		return true
	if e.lock == 7:
		return scored.size() >= 7
	return bag.has(e.lock)

func next_room(start, target, hunters=false):
	if start == target: return target
	var key = start*50+target + (2000 if hunters else 0)
	if key in cache: return cache[key]
	var queue = [start]
	var via = {start:-1}
	for i in queue:
		for j in rooms[i].links:
			if j in via: continue
			var e = rooms[i].links[j]
			if not (e.solved if hunters else passable(e)): continue
			via[j] = j if i == start else via[i]
			if j == target:
				cache[key] = via[j]
				return via[j]
			queue.append(j)
	cache[key] = -1
	return -1

func location():
	var p = hero.position
	var c = Vector2i(roundi(p.x/plan.PITCH),roundi(p.z/plan.PITCH))
	here = plan.cells.get(c,last)
	var room = rooms[here]
	near = {}
	for j in room.links:
		var e = room.links[j]
		var t = e.d.dot(p-e.a)
		if t > -3.75 and t < 14.55 and absf(e.side.dot(p-e.a)) < 3.4:
			near = e
			along = t
			break
	if not near or along < 0.1 or along > 10.7:
		if last != here:
			if rooms[last].links.has(here):
				var e = rooms[last].links[here]
				if not e.crossed and e.lock == 8: Yard.did("short cut")
				e.crossed = true
			last = here
		if not room.visited:
			room.visited = true

func _physics_process(d):
	if not rooms or Yard.ended: return
	time += d
	msg_time -= d
	map_hold = map_hold+d if Input.is_action_pressed("select") else 0
	if map_hold > 0.27 and not map_open: Yard.did("map")
	map_open = map_hold > 0.27
	if time-maxf(last_gain,last_hint)>63 and not escaping:
		last_hint = time
		var target = rooms[target_id()]
		message("Radio    /    "+("I hear the echo in "+target.title if target.visited else "Listen for "+target.title),6.0)
	for e in lifts:
		if e.level != e.dest:
			e.level = move_toward(e.level,e.dest,d*0.8)
			e.lift.position.y = e.level*4.0-0.32
	hero.drive(d)
	location()
	prompt = ""
	if not hero.travel:
		if hero.mini and (not near or near.lock != 2) and hero.tool_cd <= 0:
			hero.scale_body(false)
		if near and near.lock >= 0 and not near.solved:
			threshold(near,along)
		use_room(rooms[here])
	var h = rooms[here].hot and hero.position.distance_to(rooms[here].p) < 8.4
	heat = clampf(heat + (d/(5.8-2.6*Yard.hard) if h else -d*0.36),0,1)
	if heat >= 1:
		hero.harm(0.23,"steam",hero.position,false)
	beat += 1
	for f in foes:
		if f.state != "patrol" or f.room.id == here or beat%24 == 0:
			f.fight(d)
	if escaping:
		air -= d
		if air <= 0:
			Yard.over(false,"the vault flooded")
	if Yard.health <= 0 or hero.position.y < rooms[here].p.y-6.5:
		respawn()
	hero.look(d)

func _process(_d):
	if art and art.cable: art.sync()

func respawn():
	Yard.died("lost in the undertow")
	if escaping:
		Yard.over(false,"the pearl went dark")
		return
	hero.position = checkpoint
	hero.velocity = Vector3.ZERO
	hero.travel = {}
	hero.scale_body(false)
	hero.inv = 3.0
	heat = 0
	location()
	message("Recalled to safety",2)

func threshold(e,t):
	e.visited = true
	var y = Input.is_action_just_pressed("y")
	var x = Input.is_action_just_pressed("x")
	var m = e.lock
	if m < 7 and not bag.has(m):
		e.found_locked = true
		prompt = "Needs  " + plan.TOOLS[m]
		return
	if m == 0:
		prompt = "A   Jump again in the air"
		if t >= 8.2 and hero.position.y >= e.b.y-0.1:
			unseal(e)
	elif m == 1:
		prompt = "Y   Cast hook"
		if t >= -1.8 and t < 5 and y and hero.position.y>=e.a.y-0.35:
			hero.ride(e,e.b,1.18)
			Yard.did("swing")
	elif m == 2:
		prompt = "Y   Enter crab shell"
		if y and t < 4 and not hero.mini:
			hero.scale_body(true)
		if hero.mini and (t > 6.65 or t < -2.6):
			hero.scale_body(false)
			if t > 6.65:
				unseal(e)
				Yard.did("narrow way")
	elif m == 3:
		prompt = "Y   Sink the plate" if t >= 1.15 else "Stand on the ballast plate"
		if y and t >= 1.15 and t < 5:
			hero.heavy = 1.36
			hero.velocity.y = -10
		if hero.heavy > 0 and hero.is_on_floor() and t >= 1.15:
			Yard.did("weigh down")
			unseal(e)
	elif m == 4 or m == 5:
		prompt = "Y   Reveal crossing" if m == 4 else "Y   Freeze the tide"
		if y and t > -2.4 and t < 4 and hero.position.y>=e.a.y-0.35:
			if m == 4:
				Yard.did("light")
				Yard.did("hidden way")
			else:
				Yard.did("shoot")
			unseal(e)
	elif m == 6:
		prompt = "Y   Climb iron" if t>=3.6 else "Approach the iron wall"
		if y and t >= 3.6:
			hero.heading = atan2(-e.d.x,-e.d.z)
			hero.ride(e,e.b,1.28)
			Yard.did("climb")
	elif m == 7:
		prompt = ("X   Ring the seal" if passable(e) else "Seven echoes open the seal")
		if passable(e) and x and t > 1.3:
			unseal(e)
	elif m == 8:
		var can = t < 5.4 and rooms[e.j].visited
		prompt = "X   Turn latch" if can else "Barred from within"
		if can and x and t > 1.5:
			Yard.did("turn knob")
			unseal(e)
	else:
		lift(e,t,x)

func lift(e,t,x):
	var high = hero.position.y > e.a.y+2.5
	if e.level != e.dest:
		prompt = "Lift moving"
		return
	if (e.level > 0.5) != high:
		prompt = "X   Call lift"
		if x: e.dest = float(high)
		return
	prompt = "X   Ride lift"
	if x and t > 3.58 and t < 7.22:
		e.dest = 1.0-e.dest
		hero.ride(e,(e.a+e.b)/2,1.26)
		Yard.did("lift")
		Yard.did("moving platform")

func unseal(e):
	if e.solved: return
	e.solved = true
	e.motion = time
	cache.clear()
	if e.door: e.door.collision_layer = 0
	if e.has("curtain"): e.curtain.collision_layer = 0
	if e.deck: e.deck.collision_layer = 1
	Yard.did("unlock")
	if e.lock == 7:
		Yard.gain(0.04,"opened the choir")
	elif e.lock < 7:
		Yard.gain(0.02,"crossed with "+plan.TOOLS[e.lock])
		Yard.did("tool on obstacle")
		if e.get("found_locked",false): Yard.did("come back with it")
		last_gain = time
	Marks.wave(self,hero.position,3,0.55,Color.AQUAMARINE)

func use_room(room):
	var k = room.prize
	var x = Input.is_action_just_pressed("x")
	var y = Input.is_action_just_pressed("y")
	if k in [5,6] and not scored.has(k):
		var f = room.foe
		if f.shield:
			var need = plan.TOOLS[f.weak]
			if not f.weak in bag:
				prompt = "Needs  "+need
			elif k == 5:
				var actions = {1:"Hook the fist",5:"Freeze the fist",6:"Pull the armour"}
				prompt = "Y   "+actions[f.weak] if f.state == "wind" else "Wait for the raised fist"
				if y and f.state == "wind" and hero.position.distance_to(f.position) < 6:
					f.expose()
			else:
				var actions = {0:"A   Jump twice to ring the high bell",2:"Y   Send Crab into the anchor",3:"Y   Sink the anchor with Ballast",4:"Y   Expose the anchor with Prism"}
				prompt = actions[f.weak]
				var flat = (hero.position-f.resonator.position)*Vector3(1,0,1)
				if flat.length() < 2.35:
					if f.weak == 0 and hero.position.y-room.p.y > 1.65:
						f.expose()
					elif f.weak != 0 and y:
						if f.weak == 3:
							hero.heavy = 1.24
							hero.velocity.y = -13
							Yard.did("weigh down")
						elif f.weak == 4:
							Yard.did("light")
						elif f.weak == 2:
							hero.scale_body(true)
							hero.tool_cd = 0.48
						f.expose()
		else:
			prompt = "B   Strike the core"
		return
	if not near and y and hero.tool_cd <= 0:
		if 5 in bag: frost()
		if 6 in bag:
			for cap in plugs:
				var pull = hero.position-cap.position
				if not cap.freeze and pull.length()<9:
					cap.apply_central_impulse((pull.normalized()+Vector3.UP*0.6)*10)
					hero.tool_cd = 0.58
					Marks.wave(self,cap.position,1.4,0.28,Color.CYAN)
					Yard.did("push")
	if k == 7 and voices<2:
		var socket = dials[choir[voices]]
		prompt = "X   Seat "+["Basalt","Veil"][choir[voices]]+" voice"
		if hero.position.distance_to(socket.position)<1.7 and x:
			socket.hide()
			Yard.did("put down")
			Yard.did("sort")
			Marks.wave(self,socket.position,3.0,0.65,Color.GOLD)
			voices += 1
			Yard.gain(0.025,"installed voice")
		return
	if room.id != 0 and (k<0 or scored.has(k)): return
	if room.p.distance_to(hero.position) > 2.25: return
	if room.id == 0:
		if escaping:
			prompt = "X   Ascend"
			if x:
				Yard.did("in time")
				Yard.gain(0.11,"brought the pearl home")
				Yard.over(true,"the carillon sings")
	elif k == 7:
		prompt = "X   Release pearl"
		if x:
			award(7)
	else:
		var box = reliquaries[k]
		if not box.open:
			prompt = "X   Open reliquary"
			if x:
				box.open = true
				var lid = box.lid
				var away = (room.p-hero.position)*Vector3(1,0,1)
				lid.freeze = false
				lid.apply_central_impulse(away.normalized()*5.1 + Vector3.UP*8.7)
				lid.apply_torque_impulse(Vector3(1.52,0.56,1.46))
				Marks.burst(self,room.p+Vector3.UP,"sparks",2)
				Yard.did("chest")
				Yard.did("open")
		else:
			prompt = "X   Take "+plan.TOOLS[plan.tools[k]]
			if x: award(k)

func award(k):
	if k in scored: return
	scored[k] = true
	var r = rooms[plan.prizes[k]]
	if r.has("plinth"): r.plinth.collision_layer = 0
	for e in edges:
		if e.lock >= 0 and not e.solved and rooms[e.i].visited:
			e.found_locked = true
	cache.clear()
	var item = ""
	if k < 5:
		var m = plan.tools[k]
		bag.append(m)
		item = plan.TOOLS[m]
		Yard.did("take")
		if bag.size()==1: Yard.did("choose the way")
		Yard.gain(0.08,"attuned "+item)
	elif k < 7:
		item = "Voice of " + Keeper.NAMES[k-3]
		choir.append(k-5)
		Yard.gain(0.12,item)
	else:
		Yard.gain(0.06,"released the pearl")
		escaping = true
		item = "Return to the Diving Bell!"
		air = (rooms[24].depth*5.7+14.0)*(1.7-0.65*Yard.hard)
		Yard.did("take")
	if k < 7:
		checkpoint = rooms[plan.prizes[k]].p
		Yard.did("checkpoint")
	Yard.heal(0.46)
	last_gain = time
	message(item,3.2)
	Marks.burst(self,hero.position+Vector3.UP,"magic",2,Color.GOLD)

func strike(combo):
	var pos = hero.position
	var range_m = 3.5 if combo == 0 else 3.0
	var hit = false
	for f in foes:
		if f.hp <= 0 or f.position.distance_to(pos)>range_m or f.frozen>0: continue
		var v = f.position-pos
		hero.heading = atan2(-v.x,-v.z)
		f.damage(2 if combo==0 else 1)
		hit = true
	if hit:
		if combo == 0: Yard.did("heavy strike")
		if combo != 1: Yard.did("combo")
	Marks.wave(self,pos+Vector3.UP*0.55,range_m,0.31,Color(0.25,0.94,1),0.18)

func frost():
	for f in foes:
		if f.hp > 0 and f.kind < 2 and hero.position.distance_to(f.position) < 7.0 and f.frozen <= 0 and not get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(hero.position+Vector3.UP, f.position+Vector3.UP,1)):
			f.clear_warning()
			f.state = "hurt"
			f.clock = 0.3
			f.frozen = 5.5
			f.ice.position = f.position+Vector3.UP*0.52
			f.ice.collision_layer = 1
			f.ice.show()
			if f.model: f.model.scale.y = 0.7
			hero.tool_cd = 2.2
			Yard.did("shoot")
			Yard.did("stun")
			break

func message(text,seconds):
	msg = text
	msg_time = seconds

func target_id():
	for k in 8:
		if not k in scored: return plan.prizes[k]
	return 0

func wants() -> Array:
	var id = target_id()
	var dest = rooms[id]
	var w = {"what":dest.title,"at":dest.p,"verb":"take","radius":1.5}
	var distance = hero.position.distance_to(dest.p)
	if distance < 2.25: w.press = "x"
	if hero.travel: return [w]
	if dest.prize == 7 and voices < 2 and distance < 6.5:
		w.at = dials[choir[voices]]
		w.radius = 0.9
		w.verb = "install"
		w.press = "x"
		w.what = "Socket "+str(voices)
	elif dest.prize in [5,6] and distance < 9:
		var f = dest.foe
		w.verb = "beat"
		w.at = f.resonator if f.kind == 3 and f.shield else f
		w.far = keeper_left.bind(f)
		if f.shield:
			if f.kind == 3:
				if hero.position.distance_to(f.resonator.position)<3.4:
					w.press = "a" if f.weak==0 else "y"
			elif f.state=="wind":
				w.press = "y"
		else: w.press = "b"
	elif near and not near.solved and near.lock != 8:
		var e = near
		var j = next_room(last,id)
		if j == e.j and last == e.i or j == e.i and last == e.j:
			match e.lock:
				0:
					if along >= 4.6 and hero.position.y < e.b.y:
						w.press = "a"
				1,2,3,4,5,6: w.press = "y"
				7: w.press = "x"
				9:
					var high = hero.position.y > e.a.y+2.5
					if high == (e.i == j):
						w.press = "x"
	return [w]

func keeper_left(f):
	var p = f.resonator.position if f.kind==3 and f.shield else f.position
	return maxf(0,hero.position.distance_to(p)-1.4) + f.hp*5 + (7 if f.shield else 0)

