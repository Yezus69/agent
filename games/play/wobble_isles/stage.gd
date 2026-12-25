extends RefCounted

class Deck extends Node3D:
	var kind: String
	var rest: Vector3
	var radius: float
	var slot: int
	var phase: float
	var angular := 0.0
	var tilt := Vector2.ZERO
	var lean := Vector2.ZERO
	var drift := Vector3.ZERO
	var breeze := Vector3.ZERO
	var drop := -1.0
	var live := true
	var fire := false
	var sweep := 0.0
	var linked: Deck
	var clip: Node3D
	var art: Node3D
	var fire_arm: Node3D
	var planks: Array = []
	var way: Vector3
	var span: float
	var depth: float
	var width: float
	var next_x: float
	var offset: float
	var weight := 0.0

	func height(at: Vector3) -> float:
		var x := at.x-position.x
		var z := at.z-position.z
		if kind == "flume":
			var t := -z / span
			if t < -0.015 or t > 1.015 or absf(x-t*next_x) > width+0.12:
				return -1000.0
			return position.y-depth*t
		if kind == "bridge":
			var along := x*way.x + z*way.z
			if absf(along) > span*0.5 or absf(x*way.z-z*way.x)>width:
				return -1000.0
			var i := clampi(floori((along/span+0.5)*planks.size()),0,planks.size()-1)
			if planks[i] > 0.0 and planks[i] < 2.1:
				return -1000.0
			return position.y
		if live and x*x+z*z <= (radius+0.15)*(radius+0.15):
			return position.y+tilt.dot(Vector2(x,z))
		return -1000.0

class Resident extends Node3D:
	var home: Vector3
	var vel := Vector3.ZERO
	var mode := "sleep"
	var clock := 0.0
	var face := Vector3.FORWARD
	var hits := 0
	var skin: Node3D
	var flash := 0.0

var level: int
var root := Node3D.new()
var ground: Array[Deck] = []
var course: Array[Deck] = []
var machines: Array[Deck] = []
var connections := []
var gate: Node3D
var nest: Deck
var arena: Deck
var perch: Deck
var crown: Deck
var cage: Deck
var finish: Deck
var mother: Node3D
var chick: Node3D
var peak: Node3D
var lid: Node3D
var gun: Node3D
var shell: Node3D
var wild: Resident
var tokens := []
var won := {}
var collected := 0
var clock := -1.0
var limit := 0.0
var name: String
var side: float
var size: float
var flume_swing: float
var checkpoint: Deck
var rest_yaw := 0.0
var races := 0
var bird: Node3D
var trees := []
var trees_at := []
var message: String
var hard: float
var theme: int
var time := 0.0

func make(r: RandomNumberGenerator, chapter: int, style: int):
	level = chapter
	theme = style
	hard = Yard.hard
	side = [-1.0,1.0][r.randi()%2]
	size = 1.0-hard*0.16
	name = ["Crookbell House","Quince Spinney","Silt Baths","Cinder Loft"][level]
	nest = deck(Vector3.ZERO, 8.2 if level else 13.0, "lawn")
	checkpoint = nest
	if not level:
		return
	mother = thing("Nana", Vector3(side*3.8,0,2.4), "use")
	message = ["Bring my little one home!", "Who'll fetch my fluff?", "My chick flew the nest!", "Please find my peep!"][r.randi()%4]
	var n := r.randi_range(4,6)
	var kinds := [["drum","bridge","tilt","wind"],["sand","wind","drum","sand"],["clock","tilt","wind","drum"]][level-1] as Array
	var d := nest
	var theta := r.randf_range(-0.55,0.55)
	var bend := r.randf_range(-0.3,0.3)
	for i in n:
		var dir := Vector3(side*cos(theta),0,sin(theta))
		var k: String = kinds.pop_at(r.randi()%kinds.size()) if kinds else "stone"
		var rad := r.randf_range(3.4,4.5)*size
		if i==n-1:
			k="grove"
			rad=6.1
		if k == "bridge":
			bridge(r,d,dir,rad)
			d = ground.back()
		else:
			d = step(r,d,dir,rad,k,r.randf_range(0.4,1.38))
		theta = clampf(theta+bend+r.randf_range(-0.18,0.18),-0.79,0.79)
	perch = d
	chick = thing("Pip",perch.rest,"use")
	gun = thing("Acorn cannon",perch.rest+Vector3(side*2.6,0,1.4),"use")
	if level == 2:
		shell = thing("Skate shell",Vector3(side*4.8,0,-0.3),"use")
	d = nest
	n = r.randi_range(4,6)
	theta = r.randf_range(0.22,0.9)
	bend = r.randf_range(-0.25,0.24)
	kinds = [["bridge","drum","wind","tilt"],["sand","drum","lift","wind"],["drum","clock","lift","bridge"]][level-1] as Array
	for i in n:
		var dir := Vector3(-side*sin(theta),0,-cos(theta))
		var rad := r.randf_range(3.5,4.4)*size
		var k: String = kinds.pop_at(r.randi()%kinds.size()) if kinds else "stone"
		if k=="bridge" and d.kind!="lift":
			bridge(r,d,dir,rad)
			d = ground.back()
		else:
			d = step(r,d,dir,rad,"stone" if k=="bridge" else k, r.randf_range(0.35,1.35))
		theta = clampf(theta+bend+r.randf_range(-0.22,0.22),0.22,1.0)
	arena = step(r,d,Vector3(-side*sin(theta),0,-cos(theta)),7.4,"arena",1.1)
	wild = Resident.new()
	wild.position = arena.rest
	wild.home = arena.rest
	root.add_child(wild)
	Yard.thing(wild,"Clatter",{"hurts":true,"size":Vector3(2,2,2)})
	d = arena
	n = r.randi_range(6,8)
	theta = r.randf_range(-0.75,0.75)
	bend = -signf(theta)*r.randf_range(0.12,0.44)
	kinds = [["tilt","drum","lift","drum","clock"],["lift","wind","tilt","drum","sand"],["clock","wind","drum","clock","lift"]][level-1] as Array
	for i in n:
		var dir := Vector3(sin(theta),0,-cos(theta))
		var k: String = kinds.pop_at(r.randi()%kinds.size()) if kinds else "stone"
		var rad := r.randf_range(3.1,4.35)*size
		d=step(r,d,dir,rad,k,r.randf_range(0.88,1.58))
		theta += bend
		if absf(theta)>0.96:
			bend = -signf(theta)*absf(bend)
		theta=clampf(theta,-1,1)
	crown = step(r,d,Vector3.FORWARD,7.0,"peak",1.3)
	peak = thing("High chime",crown.rest,"good")
	var flank := -signf(theta) if absf(theta)>0.15 else side
	var away := Vector3(flank,0,-0.15).normalized()
	var stem := step(r,crown,away,4.0,"bough",1.0)
	var branch := step(r,stem,away,4.2,"bough",0.9)
	cage = step(r,branch,away,5.8,"cage",-1.75)
	lid = thing("Crack the cage",cage.rest,"use")
	# Alongside the stones, an overhead way out to the cage.
	stem.linked=branch
	Yard.thing(stem,"Hand grid",{"use":true})
	bird = thing("Gustwing",arena.rest+Vector3(side*3.8,1.65,-1.5),"use")
	var places := [nest,perch,arena,crown,cage]
	var pool := ground.filter(func(p): return p.kind in ["stone","grove","bough","sand","wind"] and p!=perch)
	while places.size()<8:
		if pool.is_empty(): pool=[nest,arena,perch]
		places.append(pool.pop_at(r.randi()%pool.size()))
	for place in places:
		var a := r.randf_range(-PI,PI)
		var pos:Vector3
		for j in 12:
			pos=place.rest+Vector3(cos(a),0,sin(a))*(place.radius-0.92)
			if pos.distance_to(gun.position)>2.15 and pos.distance_to(mother.position)>2.15 and pos.distance_to(bird.position)>2.0: break
			a+=1.618
		tokens.append(thing("Sound seed",pos,"good"))
	flume(r)
	for p in [nest,perch,crown,finish]:
		for j in 6:
			var v:=Vector3.RIGHT.rotated(Vector3.UP,j*TAU/6+0.23)
			var at:Vector3=p.rest+v*(p.radius-1.05)
			var block:=false
			for c in connections:
				if (c[0]==p and v.dot(p.position.direction_to(c[1].position))>0.76) or (c[1]==p and v.dot(p.position.direction_to(c[0].position))>0.76): block=true
			for t in tokens:
				if t.position.distance_to(at)<1.95: block=true
			if block or (p==crown and v.z< -0.5): continue
			if p==perch and v.x*side>0.45: continue
			if at.distance_to(mother.position)<2.1 or at.distance_to(gun.position)<2.05: continue
			trees_at.append(at)
	for p in ground:
		p.phase=r.randf_range(0,TAU)
		if p.kind=="drum" or (level>1 and p.kind=="stone" and r.randf()<hard*0.7):
			p.angular=(0.65+hard*0.85)*signf(p.phase-PI) if p.kind=="drum" else 0.0
			p.fire=p.kind!="drum" or r.randf()<0.58+hard*0.6 or level==3
		if p.kind in ["wind","sand"]:
			p.breeze=Vector3(cos(p.phase),0,sin(p.phase))*(1.6+2.55*hard)
		if p.kind in ["drum","lift","clock","tilt","bridge"] or p.fire:
			machines.append(p)
		if p.fire:
			Yard.thing(p,"Fire spindle",{"hurts":true})
		elif p.kind in ["lift","clock","tilt","bridge","sand","wind"]:
			Yard.thing(p,p.kind,{"use":true})

func deck(at: Vector3, radius: float, kind: String) -> Deck:
	var d := Deck.new()
	d.position=at
	d.rest=at
	d.radius=radius
	d.kind=kind
	d.slot=ground.size()
	root.add_child(d)
	ground.append(d)
	return d

func step(r: RandomNumberGenerator, start: Deck, dir: Vector3, radius: float, kind: String, rise: float) -> Deck:
	var gap := r.randf_range(1.32,2.28)+hard*1.44
	if start.kind=="lift": rise+=2.85
	var d := deck(start.rest+dir*(start.radius+radius+gap)+Vector3.UP*rise,radius,kind)
	start.way=dir
	connections.append([start,d,"ride" if start.kind=="lift" else "jump"])
	return d

func bridge(r: RandomNumberGenerator, start: Deck, dir: Vector3, radius: float):
	var dist := r.randf_range(9,13)
	var p := deck(start.rest+dir*(start.radius+dist*0.5-0.36),dist*0.5,"bridge")
	p.span = dist
	p.width = 1.92-hard*0.85
	p.way=dir
	p.planks.resize(ceili(dist))
	p.planks.fill(-1.0)
	var end := deck(p.rest+dir*(dist*0.5+radius-0.36),radius,"stone")
	connections.append([start,p,"walk"])
	connections.append([p,end,"walk"])

func flume(r: RandomNumberGenerator):
	flume_swing=r.randf_range(7.0,11.0)+hard*2
	var period := r.randf_range(58.0,79.0)
	var last := crown
	var slope := r.randf_range(0.18,0.32)
	var start := crown.rest+Vector3.FORWARD*5.95
	var n := r.randi_range(14,17)
	limit = snappedf(n*(1.49-hard*0.68),0.1)
	for i in n:
		var t := (i+1)*7.6
		var end := crown.rest+Vector3(flume_swing*sin(t*TAU/period),-slope*t,-5.95-t)
		var p := deck(start,4.5,"flume")
		p.span = 7.6
		p.depth = start.y-end.y
		p.width = 5.25-2.08*hard
		p.next_x = end.x-start.x
		connections.append([last,p,"drop"])
		course.append(p)
		last=p
		start=end
	finish = deck(start+Vector3.FORWARD*5,7.0,"finish")
	connections.append([last,finish,"walk"])
	Yard.thing(finish,"Finish arch",{"good":true})

func thing(what: String, at: Vector3, flag: String)-> Node3D:
	var node := Node3D.new()
	root.add_child(node)
	node.position=at
	Yard.thing(node,what,{flag:true})
	return node

func roads():
	Yard.here=""
	Yard.spots.clear()
	for p in ground:
		var pos := p.rest
		if p.kind=="flume": pos+=Vector3(p.next_x,-p.depth,-p.span)*0.45
		Yard.spot(str(p.slot),pos,maxf(2.25,p.radius*0.84))
	for c in connections:
		Yard.road(str(c[0].slot),str(c[1].slot),c[2])

func move(dt: float, body):
	time+=dt
	for p in machines:
		
		var here: bool = body.floor_at==p
		var v: Vector3=body.position-p.rest
		match p.kind:
			"drum":
				p.rotation.y=p.angular*time
				if here: body.position=p.rest+v.rotated(Vector3.UP,dt*p.angular)
			"tilt":
				var aim := -Vector2(v.x,v.z).limit_length(p.radius)*(0.31/p.radius) if here else Vector2.ZERO
				p.lean+=((aim-p.tilt)*38.0-p.lean*5.5)*dt
				p.tilt+=p.lean*dt
				p.basis=Basis(Quaternion(Vector3.UP,Vector3(-p.tilt.x,1,-p.tilt.y).normalized()))
			"lift":
				var was := p.position
				p.weight=move_toward(p.weight,3.15 if here else 0.0,dt*(3.4 if here else 1.7))
				var steer := Vector3(v.x,0,v.z).limit_length(2.0) if here else Vector3.ZERO
				p.drift=p.drift.move_toward(steer*0.88,dt*3.8)
				p.position=p.rest+Vector3.UP*p.weight+p.drift
				if here: body.position+=p.position-was
			"clock":
				var t := fmod(time+p.phase,4.65-hard*1.15)
				p.live=t>0.82+hard*0.36
				p.visible=p.live
			"bridge":
				if here:
					var i := clampi(floori((v.dot(p.way)/p.span+0.5)*p.planks.size()),0,p.planks.size()-1)
					if p.planks[i]<0: p.planks[i]=2.8-hard*0.37
				for i in p.planks.size():
					if p.planks[i]>0:
						p.planks[i]-=dt
		if p.fire:
			p.sweep=time*(1.26+hard*1.6)+p.phase
			if absf(v.y)<0.85 and v.length()<p.radius+0.38 and absf(v.dot(Vector3(cos(p.sweep),0,-sin(p.sweep))))<0.49:
				body.hurt("scorch",Vector3(v.x,0,v.z).normalized()*3.0)

