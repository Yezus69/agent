extends Node3D
const Marks = preload("res://kit/marks.gd")
const MODELS = ["ultimate_monsters/fish","ultimate_monsters/ghost_skull","golem/golem_t_pose_55583851","ultimate_monsters/hywirl"]
const NAMES = ["Reef sentry","Hush","BASALT","THE VEIL"]
var g
var room
var kind: int
var hp: int
var max_hp: int
var clock = 0.0
var state = "patrol"
var shield = false
var broken := 0.0
var weak: int
var wind = 0.0
var phase = 1
var aim := Vector3.ZERO
var delta_v := Vector3.ZERO
var mem = 0.0
var respawns = false
var model
var bar
var circle
var ice
var frozen := 0.0
var home: Vector3
var resonator: Node3D
var mark_id = 0
var turns = 0
var sector: int
var size: float
var freq: float
var crossing := {}
var ambush = false

func build(game,r,type,repeat):
	g = game
	room = r
	kind = type
	sector = room.id
	home = room.p
	position = home + (Vector3.ZERO if kind >= 2 else Vector3(2,0,2))
	respawns = repeat
	freq = float(r.id)*2.73
	max_hp = (9+roundi(6*Yard.hard)) if kind >= 2 else (2+roundi(2*Yard.hard))
	hp = max_hp
	weak = g.plan.tools[0 if kind == 2 else 1]
	shield = kind >= 2
	size = [1.48,1.68,3.35,3.0][kind]
	Yard.thing(self,NAMES[kind],{"hurts":true,"size":Vector3(1.4,size,1.4)})
	ice = g.stone.slab(g,position+Vector3.UP*0.52,Vector3(1.5,1.04,1.5))
	ice.collision_layer = 0
	ice.hide()
	if kind == 3:
		resonator = Node3D.new()
		g.add_child(resonator)
		locate()
		Yard.thing(resonator,"Veil anchor",{"use":true,"size":Vector3.ONE*1.6})
	if not Lib.dark:
		model = Lib.make(MODELS[kind],size)
		add_child(model)
		if kind < 2:
			bar = Marks.bar(self,size+0.26)
			bar.visible = false

func locate():
	resonator.position = home + Vector3(2.9,0,2.9).rotated(Vector3.UP,(room.id+mark_id)*PI/2)
	resonator.visible = shield

func fight(d):
	var p:Vector3 = g.hero.position
	var off = p-position
	var far = off.length_squared()
	clock -= d
	if state == "dead":
		if clock < 0:
			visible = false
			if respawns and clock < -30.0 and far > 400 and g.here != room.id:
				state = "patrol"
				position = home
				hp = max_hp
				sector = room.id
				crossing = {}
				visible = true
		return
	if frozen > 0:
		frozen -= d
		if frozen <= 0:
			ice.collision_layer = 0
			ice.hide()
			if model: model.scale = Vector3.ONE
		return
	if room.id == 1 and state == "patrol" and not ambush and g.time>17 and g.here==0:
		ambush = true
		mem = 22.0
		state = "hunt"
		Yard.did("chased")
	if state == "patrol" and far > 200:
		if kind<2:
			var t = g.time*0.57+freq
			position = home + Vector3(cos(t),0,sin(t))*2.75
		return
	if kind >= 2 and not shield:
		broken -= d
		if broken <= 0:
			restore()
	var in_hall:bool = g.here == room.id and maxf(absf(p.x-home.x),absf(p.z-home.z)) < 7.6
	if state == "patrol":
		if in_hall and far < 100:
			mem = 10.0
			state = "hunt"
			Yard.did("chased")
			Marks.say(self,"!",size+0.15,Color.ORANGE)
		elif kind < 2:
			var a = g.time*0.57 + freq
			step_to(home+Vector3(cos(a),0,sin(a))*2.75,1.6,d)
		else:
			return
	elif state == "wind":
		if circle:
			circle.fill = clampf(1-clock/wind,0,1)
		if clock <= 0:
			strike(p)
	elif state == "hunt":
		mem = (10.0 if kind==1 else 2.0) if in_hall else mem-d
		if not in_hall and kind != 1:
			mem = 0.0
		if mem <= 0 and sector == room.id and not crossing:
			state = "patrol"
			if bar: bar.hide()
			step_to(home,3.0,d)
		elif kind == 1 and (not in_hall or sector != room.id or crossing):
			pursue(p,d)
		elif far < [4.4,5.5,14.0,121.0][kind]:
			begin(p)
		else:
			step_to(p,2.9+Yard.hard*1.85+0.45*phase,d)
	else:
		if clock <= 0:
			state = "hunt"
	if delta_v.length_squared() > 0.05:
		position += delta_v*d
		delta_v = delta_v.move_toward(Vector3.ZERO,d*17.0)
	if kind != 1:
		position = position.clamp(home-Vector3(4.4,0,4.4),home+Vector3(4.4,0,4.4))
	if model and far < 600:
		if state != "patrol" and bar:
			bar.visible = true
			bar.fill = float(hp)/max_hp
		var clip = "walk"
		if state == "wind":
			clip = "heavy" if kind != 3 else "cast"
		elif state == "rest": clip = "attack1"
		elif state == "hurt": clip = "hit"
		elif state == "hunt": clip = "run"
		Lib.play(model,clip,0.13,1.15)

func pursue(p,d):
	var dest:int = g.here if mem > 0 else room.id
	if crossing:
		step_to(crossing.p,5.7+Yard.hard*1.5,d)
		if position.distance_to(crossing.p)<0.32:
			sector = crossing.room
			crossing = {}
	elif dest != sector:
		var next = g.next_room(sector,dest,true)
		if next < 0:
			mem = 0
			return
		var edge = g.rooms[sector].links[next]
		var a = edge.a if edge.i == sector else edge.b
		var b = edge.b if edge.i == sector else edge.a
		if position.distance_to(a)<0.4:
			crossing = {"room":next,"p":b}
		else:
			step_to(a,5.3+Yard.hard*1.8,d)
	elif mem <= 0:
		step_to(home,4,d)
	elif position.distance_squared_to(p) < 5.0:
		begin(p)
	else:
		step_to(p,5.2+Yard.hard*1.8,d)

func step_to(to,speed,d):
	var v = to-position
	if kind != 1:
		v.y = 0
	rotation.y = lerp_angle(rotation.y,atan2(-v.x,-v.z),minf(1,8*d))
	position += v.limit_length(speed*d)

func begin(p):
	state = "wind"
	turns += 1
	wind = (1.45 if kind >= 2 else 0.84)-0.33*Yard.hard-0.12*(phase-1)
	clock = wind
	rotation.y = atan2(position.x-p.x,position.z-p.z)
	aim = p if kind == 3 else position
	aim.y = position.y
	circle = Marks.ground(g,"circle",aim,0,radius())

func radius():
	return [2.55,2.95,4.1,2.7][kind] + (0.55 if phase == 2 else 0.0)

func clear_warning():
	if circle:
		circle.queue_free()
		circle = null

func strike(p):
	clear_warning()
	var hit = p.distance_to(aim) < radius()
	var wave = kind >= 2 and (phase == 2 or turns % 2 == 0)
	if wave:
		Marks.wave(g,position,7,0.6,Color.CORAL)
		hit = hit or (position.distance_to(p)<7 and p.y < position.y+0.55)
	if hit:
		g.hero.harm((0.16+0.16*Yard.hard)*(1.6 if kind>=2 else 1.0),NAMES[kind],aim)
	Marks.burst(g,aim+Vector3.UP*0.25,"sparks",2.0,Color.ORANGE_RED)
	state = "rest"
	clock = 1.2-0.32*Yard.hard

func expose():
	shield = false
	broken = 4.7-Yard.hard
	g.hero.cast = 0.24
	if kind == 2:
		var pull = (g.hero.position-position)*Vector3(1,0,1)
		match weak:
			1:
				delta_v = pull.normalized()*7
			5:
				broken += 1.55
				Yard.did("shoot")
				Marks.burst(g,position+Vector3.UP,"splash",2,Color.CYAN)
			6:
				delta_v = pull.normalized()*4.0
		if g.art: g.art.counter(self)
	clear_warning()
	state = "hurt"
	clock = 1.55
	Yard.did("weak spot")
	Yard.did("stun")
	if kind == 3:
		resonator.hide()
	Marks.dizzy(self,size,clock)
	Marks.wave(g,position,3,0.47,Color.AQUAMARINE)

func restore():
	shield = true
	if kind == 3:
		mark_id += 1
		locate()

func damage(n):
	if shield or hp <= 0:
		return
	Yard.did("hit")
	hp -= n
	if model: Marks.flash(model)
	Marks.burst(g,position+Vector3.UP,"sparks",1.3)
	if hp <= 0:
		clear_warning()
		hp = 0
		Yard.did("down a foe")
		state = "dead"
		clock = 1.3
		if model: Lib.play(model,"die")
		if bar: bar.hide()
		if kind >= 2:
			g.award(kind+3)
		else:
			Yard.heal(0.065)
			Yard.treat("silenced a hunter")
	elif kind < 2:
		clear_warning()
		state = "hurt"
		clock = 0.32
		delta_v = (position-g.hero.position).normalized()*3.0
		delta_v.y = 0
	elif hp*2 <= max_hp and phase == 1:
		phase = 2
		restore()
		Yard.did("boss phase")
		Marks.wave(g,home,6,0.7,Color.ORANGE_RED)

