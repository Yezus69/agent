extends RefCounted

const Shelf = preload("shelf.gd")
const U = Vector3.UP
var g
var dog
var gull
var roller
var race = []
var path = []
var left = 0.0
var wait = 0.0
var started = false
var race_speed = 2.1
var walks = false
var chase_time = 0.0
var home
var drum
var roll_room

func _init(game):
	g = game
	dog = g.things.dog
	home = dog.node.position
	gull = actor("gull",0.47,g.town.rooms[0].at+U*2.7,Vector3(1.8,0.54,1.12))
	roll_room = g.town.rooms[g.r.randi_range(1,g.town.rooms.size()-1)]
	roller = actor("barrel2",1.3,roll_room.at,Vector3(1.3,1.13,1.13))
	if not Lib.dark:
		for v in [-0.79,0.79]:
			for j in 11:
				g.town.p.box(roll_room.at+Vector3(v,0.066,j*0.64-3.2),Vector3(0.14,0.014,0.43),"metal #ff9b32",0.25,"",false)

func actor(key,h,pos,size):
	var b = Node3D.new()
	g.add_child(b)
	b.position = pos
	var m = null
	if not Lib.dark:
		m = Lib.make(Shelf.CORE[key],h)
		b.add_child(m)
		if key=="gull":Lib.play(m,"fly")
		else:
			drum = Node3D.new()
			b.add_child(drum)
			drum.position.y = 0.56
			m.reparent(drum,false)
			m.rotation.z = PI/2
			m.position=Vector3(h/2,0,0)
	Yard.thing(b,"rolling barrel" if key=="barrel2" else "seagull",{"size":size,"hurts":key=="barrel2"})
	return b

func route(a,b):
	var q = [[a.id]]
	var seen = [a.id]
	while q:
		var line = q.pop_front()
		var room = g.town.rooms[line[-1]]
		if room.id==b.id:
			var points = [a.at]
			var last = a
			for i in line.slice(1):
				var next = g.town.rooms[i]
				var d = next.cell-last.cell
				points += [last.at+d*g.town.half,next.at-d*g.town.half,next.at]
				last = next
			return points
		for i in room.exits.values():
			if not i in seen:
				q.append(line+[i])
				seen.append(i)
	return []

func fly():
	started = true
	var here = g.hero.position
	gull.position = here + U*2.3
	var room = g.town.nearest(here)
	for j in g.cards.slice(g.deck.finale):
		var t = g.things[j.key]
		if room.id!=t.room.id:
			race += route(room,t.room)
		race.append(t.node.position-U*t.lift)
		room = t.room
	var prev = here
	for pos in race:
		left+=prev.distance_to(pos)
		prev = pos
	race_speed = lerpf(2.45,3.65,Yard.hard)
	wait = 4.0
	Yard.did("race")

func step(dt):
	var hero = g.hero
	var phase = g.clock*(0.86+Yard.hard*0.71)
	roller.position = roll_room.at+Vector3(0,0.07,sin(phase)*3.18)
	if drum:drum.rotation.x = sin(phase)*3.18/0.56
	var mid = roller.position+U*0.56
	var rel = hero.position-mid
	if abs(rel.x)<0.9 and abs(rel.z)<0.79 and rel.y>-1.5 and rel.y<0.52:
		hero.take_hit(0.13+0.11*Yard.hard,mid,"rolling barrel",4.2)
	if not started:
		gull.position = Vector3(cos(g.clock)*3.0,2.55+sin(g.clock*2)*0.18,sin(g.clock)*3.0)
		gull.rotation.y = PI-g.clock
	else:
		wait -= dt
		if wait<=0 and race:
			var dest = race[0]+U*2.3
			var dist = gull.position.distance_to(dest)
			var step_dist = min(dist,dt*race_speed)
			var v = dest-gull.position
			if v.x*v.x+v.z*v.z>0.01:gull.rotation.y = atan2(-v.x,-v.z)
			gull.position = gull.position.move_toward(dest,step_dist)
			left -= step_dist
			if dist<=step_dist+0.01:race.pop_front()
		if not race and not Yard.ended:
			g.say("The gull got there first!",false)
			Yard.over(false,"the gull rang the bell")
	if g.job.verb in ["catch","follow","lead"]:pet(dt)

func pet(dt):
	var pos = dog.node.position
	var to = g.hero.position
	var gap = pos.distance_to(to)
	var v = Vector3.ZERO
	var speed = 0.0
	match g.job.verb:
		"catch":
			if gap<5.6:chase_time+=dt
			var mark = home.lerp(dog.room.at,0.45+0.4*sin(1.6*chase_time-PI/2))
			v = mark-pos
			speed = 1.6+1.4*Yard.hard
		"lead":
			if gap>1.45:
				if not path or path[-1].distance_to(to)>0.55:path.append(to)
				if path and path[0].distance_to(pos)<0.45:path.pop_front()
				if path:
					v = path[0]-pos
					speed = 5.8
			else:path.clear()
		"follow":
			if gap<5.4 and path:
				v = path[0]-pos
				speed = 2.5+Yard.hard
				if v.length()<0.2:path.pop_front()
	if speed>0 and v.length()>0.008:
		if not walks and dog.model:Lib.play(dog.model,"run",0.1,1.3)
		walks = true
		dog.node.rotation.y = atan2(-v.x,-v.z)
		var next = pos.move_toward(pos+v,dt*speed)
		if g.job.verb=="lead":
			var ray = PhysicsRayQueryParameters3D.create(next+U*1.8,next-U*4,1,[dog.node.get_rid()])
			var hit = g.get_world_3d().direct_space_state.intersect_ray(ray)
			if hit:next.y = hit.position.y
		dog.node.position = next
	else:rest()

func rest():
	if walks and dog.model:Lib.play(dog.model,"idle")
	walks = false
