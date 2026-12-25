extends "res://play/lantern_house/builder.gd"

const Guard = preload("res://play/lantern_house/guard.gd")
const Marks = preload("res://kit/marks.gd")
const UP = Vector3.UP
var g
var idx: int
var kind: int
var frame_pos: Vector3
var portal: Node3D
var base: Vector3
var won := []
var goal := 0
var guards := []
var keeper: Guard
var ridge := []
var run := []
var roadbed := []
var stars := []
var hearts := []
var peak: Node3D
var secret: Node3D
var cache: Node3D
var unsealed := false
var bell: RigidBody3D
var rest: Vector3
var stand: Node3D
var duck: Node3D
var racing := false
var flag := 0
var lap := 0.0
var record := 0.0
var length := 0.0
var lost := 0.0
var surface_mat
var stone
var wood
var side: float
var dressed := false
var rings := []
var ferry: AnimatableBody3D
var ferry_at: Vector3
var ferry_axis: Vector3
var clocks := 0
var sweepers := []
var checkpoint := 0
var places := []
var trails := []

func form(game,i,k,seed_):
	g = game
	idx = i
	kind = k
	base = Vector3((i+1)*280,0,0)
	var random := RandomNumberGenerator.new()
	random.seed = seed_
	start(random)
	surface_mat = g.art.surface(["turf","plank","snow","garden","sand","leaves"][k])
	stone = g.art.surface(["rock","rock","ice","bricks","bricks","rock"][k])
	wood = g.art.surface("plank")
	side = 1.0 if r.randi()%2 else -1.0
	var start_at = land(base,8.4,"start")
	ridge.append(start_at)
	roadbed.append(start_at)
	var steps := r.randi_range(9,11)+roundi(3*Yard.hard)
	var fort := r.randi_range(4,steps-4)
	var bend := r.randf_range(-0.8,0.8)
	var rise := 0.0
	for j in range(1,steps+1):
		var arena := j==fort
		var arc := sin(PI*2.4*j/steps)*bend+r.randf_range(-0.34,0.34)
		if j<=2:
			arc *= 0.42
		var radius := 6.4 if arena else (4.4 if j==steps else r.randf_range(3.0,4.35)-Yard.hard*0.52)
		var span := j==1 or j==fort-1 or (j!=steps and r.randf()<0.29)
		if j==fort+2:
			span = false
		var gap := r.randf_range(2.7,4.3) if span else r.randf_range(0.6,1.45)+1.25*Yard.hard
		rise = r.randf_range(0.65,1.55)+Yard.hard*0.35
		if j==fort+2:
			gap = 6.2+Yard.hard*1.85
		var a = connect_land(ridge,"ridge"+str(j),Vector3.FORWARD.rotated(UP,arc),radius,rise,gap,span)
		if arena:
			keeper = sentry(a,1)
		elif j!=steps and j!=fort+2 and (j==2 or r.randf()<0.16+0.4*Yard.hard):
			sentry(a,0)
	peak = pickup(ridge[-1].p,"summit lantern")
	for j in [1,fort-1,fort+1,steps-1]:
		stars.append(pickup(ridge[j].p+Vector3.RIGHT*r.randf_range(-1.3,1.3),"spark",stars.size()))
	hearts.append(pickup(ridge[fort+2].p+Vector3.RIGHT*1.2,"heart"))
	for j in range(1,r.randi_range(5,7)+roundi(2*Yard.hard)):
		var angle := r.randf_range(-0.48,0.5)
		var a = connect_land(roadbed,"bell"+str(j),Vector3.LEFT.rotated(UP,angle*0.8 if j<=2 else angle)*side,r.randf_range(3.2,4.2),r.randf_range(-0.35,0.8),r.randf_range(3.5,5.7),true)
		if j==2 or (j==4 and Yard.hard>0.48):
			sentry(a,0)
	spinner(roadbed[1])
	if Yard.hard>0.52:
		spinner(roadbed[-2])
	rest = base+Vector3.LEFT*4.6*side
	cargo()
	stand = pickup(roadbed[-1].p,"bell stand")
	for j in [2,roadbed.size()-1]:
		stars.append(pickup(roadbed[j].p+Vector3.BACK*1.5,"spark",stars.size()))
	run.append(start_at)
	for j in range(1,r.randi_range(6,8)+roundi(2*Yard.hard)):
		var angle := r.randf_range(-0.58,0.58)
		var bridge := j==1 or r.randf()<0.55
		var a = connect_land(run,"race"+str(j),Vector3.RIGHT.rotated(UP,angle*0.75 if j<=2 else angle)*side,r.randf_range(3.3,4.3),r.randf_range(-0.15,1.15),r.randf_range(2.0,4.0) if bridge else 1.2+Yard.hard,bridge)
		a.m = length
		length += run[-2].p.distance_to(a.p)
		a.bridge = bridge
		rings.append(pickup(a.p,"race flag"))
	for j in [2,run.size()-1]:
		stars.append(pickup(run[j].p+Vector3.FORWARD*1.25,"spark",stars.size()))
	duck = pickup(base+Vector3.RIGHT*4.8*side,"racer")
	record = (length-4.8)/(3.3+Yard.hard*1.65)
	pool()
	lookout()
	done(false)
	hide()

func land(p: Vector3,rad: float,key: String):
	var a = {"p":p,"r":rad,"key":key}
	places.append(a)
	spot(key,p,minf(2.6,rad*0.68))
	turned(p,[[rad*0.84,-14-p.y],[rad*0.93,-0.6],[rad,-0.4]],stone,14,false,false)
	turned(p,[[rad,-0.42],[rad,0]],surface_mat,20,false)
	var shape_ := CylinderShape3D.new()
	shape_.radius = rad*0.99
	shape_.height = 12+p.y
	shape(shape_,Transform3D(Basis.IDENTITY,p-UP*shape_.height*0.5))
	return a

func connect_land(list,key,dir,rad: float,rise: float,gap: float,bridge: bool):
	var old: Dictionary = list[-1]
	var p: Vector3 = old.p+dir*(old.r+rad+gap)+UP*rise
	var a = land(p,rad,key)
	list.append(a)
	if bridge:
		var tail: Vector3 = old.p+dir*(old.r-0.8)
		var tip: Vector3 = p-dir*(rad-0.8)
		var wid := 3.55-1.1*Yard.hard
		beam(tail-UP*0.155,tip-UP*0.155,wid,0.31,wood,true)
		trails.append([tail,tip,wid])
		if p.distance_to(old.p)>12:
			var mid := spot(key+" bridge",tail.lerp(tip,0.5),1.75)
			road(old.key,mid)
			road(mid,key)
		else:
			road(old.key,key)
	elif gap>5:
		ferry_at = old.p+dir*(old.r+gap*0.5)+UP*rise*0.5
		ferry_axis = dir
		var mid := spot("ferry",ferry_at,1.7)
		road(old.key,mid,"jump")
		road(mid,key,"jump")
		make_ferry()
	else:
		road(old.key,key,"jump")
	return a

func sentry(a,rank):
	var f := Guard.new()
	add_child(f)
	f.form(g,a.p,a.r,rank)
	guards.append(f)
	return f

func pickup(p: Vector3,label_: String,id:=0):
	var n := Node3D.new()
	add_child(n)
	n.position = p
	Yard.thing(n,label_,{"good":true,"size":Vector3(0.9,1.55,0.9)})
	if seen:
		g.art.token(n,label_,id)
	return n

class BrassBell extends RigidBody3D:
	func stand() -> Vector3:
		return global_position+Vector3.UP*0.87

func cargo():
	bell = BrassBell.new()
	bell.position = rest+UP*0.04
	bell.mass = 22.0
	bell.collision_layer = 8
	bell.collision_mask = 1
	bell.lock_rotation = true
	bell.set_meta("heavy",true)
	bell.add_to_group("carry")
	var c := CollisionShape3D.new()
	c.shape = CylinderShape3D.new()
	c.shape.radius = 0.37
	c.shape.height = 0.94
	c.position.y = 0.47
	bell.add_child(c)
	bell.add_child(Lib.make("holiday_bits/bell",1.05))
	add_child(bell)
	Yard.thing(bell,"bronze bell",{"use":true,"good":true,"size":Vector3(0.8,1.05,0.8)})

func pool():
	var pool_pos := base+Vector3(0,-3.45,14)
	ladder(base+Vector3(0,-3,8.35),3.0,Vector3.BACK,wood)
	box(base+Vector3(0,-3.45,21.3),Vector3(10,6,0.45),stone)
	for s in [-1,1]:
		box(base+Vector3(4.85*s,-3.45,14.7),Vector3(0.45,5.75,13.5),stone)
	box(base+Vector3(0,1.94,18.6),Vector3(10,0.7,6.1),surface_mat)
	box(pool_pos,Vector3(10,0.45,15),stone)
	zone("water",pool_pos,Vector3(10,3,15))
	cache = Node3D.new()
	add_child(cache)
	cache.position = pool_pos+Vector3(0,0.46,5)
	Yard.thing(cache,"diving chest",{"use":true,"size":Vector3(1.35,1,1.2)})
	if seen:
		cache.add_child(Lib.make("dungeon_remastered/chest_gold",0.98))
	secret = pickup(cache.position+Vector3(0,1.04,0),"hidden lantern")
	secret.hide()
	spot("water",base+Vector3(0,-1.5,11),2)
	spot("pool",secret.position,2)
	road("start","water","swim")
	road("water","pool","swim")

func begin():
	show()
	if seen and not dressed:
		decorate()
		done(false)
		dressed = true
	checkpoint = 0
	goal = 0
	for choice in ([0,1,3,2,4,5] if idx>=3 else [0,1,2,3,4,5]):
		if choice not in won:
			goal = choice
			break

func leave():
	hide()
	if g.h.hands.holds:
		g.h.hands.jolt(60)
	racing = false
	flag = 0

func on_death():
	racing = false
	flag = 0

func near(p: Vector3, dist: float, up:=1.62):
	var v: Vector3 = g.h.position-p
	return absf(v.y)<up and Vector2(v.x,v.z).length()<dist

func take(n):
	n.hide()
	Yard.forget(n)
	Marks.burst(self,n.position+UP,"stars",1.0)

func advance(d: float):
	clocks += 1
	var h = g.h
	if 2 not in won and bell.position.y < -5:
		bell.position = rest+UP*0.1
		bell.linear_velocity = Vector3.ZERO
	for f in guards:
		if not f.visible:
			continue
		if f.position.distance_squared_to(h.position)<225 or f.state not in ["patrol","search"]:
			f.advance(d)
		elif clocks%12==0:
			f.advance(d*12)
	if h.mode=="dead":
		return
	for trap in sweepers:
		var t: float = (0.48+0.39*Yard.hard)*g.clock+trap.position.z
		trap.rotation.y = t
		var dist: Vector3 = h.position-trap.position
		if dist.length_squared()<13 and absf(dist.y)<0.57:
			var rel := dist.rotated(UP,-t)
			if absf(rel.z)<0.39 and absf(rel.x)<3.03:
				h.take_hit(0.2,trap,"ember sweep",2.4)
	if 0 not in won and keeper.hp<=0:
		g.award(0)
		return
	if peak.visible and near(peak.position,1.25):
		take(peak)
		g.award(1)
		return
	if not unsealed and near(cache.position,1.85,1.91) and Input.is_action_pressed("x"):
		unsealed = true
		take(cache)
		Yard.did("chest")
		secret.show()
	elif secret.visible and near(secret.position,1.35):
		take(secret)
		g.award(5)
		return
	for n in stars:
		if n.visible and near(n.position,1.04,1.85):
			take(n)
			Yard.treat("coloured spark")
			g.tune.sound(6+sparks()*2,"chime",-11)
			if sparks()==8:
				g.award(4)
				return
	for n in hearts:
		if n.visible and Yard.health<0.99 and near(n.position,1.15):
			take(n)
			h.heal(0.4,"heart")
	if 2 not in won and h.hands.holds!=bell and bell.position.distance_to(stand.position)<1.45:
		Yard.did("set down")
		bell.freeze = true
		bell.position = stand.position+UP*0.15
		bell.remove_from_group("carry")
		bell.collision_layer = 0
		g.award(2)
		return
	if 3 not in won:
		race(d)
	if h.is_on_floor() and goal in [0,1] and clocks%4==0:
		for j in range(checkpoint+1,ridge.size()-1):
			if near(ridge[j].p,1.9,0.3):
				checkpoint = j
				h.checkpoint = ridge[j].p+UP*0.1
				Yard.did("checkpoint")

func sparks():
	var n := 0
	for s in stars:
		if not s.visible:
			n += 1
	return n

func race(d):
	lost -= d
	if not racing:
		if lost>0:
			return
		duck.position = base+Vector3.RIGHT*4.8*side
		if seen:
			Lib.play(duck.get_child(0),"wave")
		if near(duck.position,2.2,2.6):
			racing = true
			lap = 0
			flag = 0
		return
	lap += d
	var dist := lerpf(4.8,length,lap/record)
	for j in range(1,run.size()):
		var a = run[j]
		var prev: Vector3 = run[j-1].p
		var dif: Vector3 = a.p-prev
		var u: float = (dist-a.m)/dif.length()
		if u<=1:
			duck.position = prev.lerp(a.p,u)
			duck.position.y = lerpf(prev.y,a.p.y,smoothstep(0.26,0.74,u))+(0.0 if a.bridge else sin(u*PI)*1.6)
			duck.rotation.y = atan2(-dif.x,-dif.z)
			if seen:
				Lib.play(duck.get_child(0),"run" if a.bridge else "jump",1.6*d,1.45)
			break
	if near(rings[flag].position,2.35,3.7):
		Marks.burst(self,rings[flag].position+UP,"magic")
		flag += 1
		g.tune.sound(4+flag*2,"chime",-13)
		if flag>=rings.size():
			racing = false
			g.award(3)
			return
	if lap>record:
		lost = 1.3
		racing = false
		flag = 0
		g.say("Duck wins!   Race again?")

func want():
	match goal:
		0:
			return keeper.want()
		1:
			return {"what":"summit","at":peak,"verb":"take","radius":0.85}
		2:
			if g.h.hands.holds!=bell:
				var in_reach: bool = near(bell.position,0.35,1.46) and g.h.mode=="ground"
				return {"what":"deliver bell","at":bell,"verb":"grab","far":bell_distance,"press":"x" if in_reach else ""}
			return {"what":"deliver bell","at":stand,"verb":"put down" if near(stand.position,1.8) else "carry","far":bell_distance}
		3:
			if racing:
				return {"what":"blue flag "+str(flag),"at":rings[flag],"verb":"race","radius":1.4}
			return {"what":"meet duck","at":base+Vector3.RIGHT*4.8*side if lost>0 else duck,"verb":"race","radius":1.2}
		4:
			for j in stars.size():
				if stars[j].visible:
					return {"what":"spark "+str(j),"at":stars[j],"verb":"take"}
	return {"what":"secret pool","at":secret if unsealed else cache,"verb":"take" if unsealed else "open","hidden":not unsealed}

const Make = preload("res://kit/items_make.gd")
const WAVES = preload("res://kit/place_water.gdshader")
const TREES = ["pinetree_4","palmtree_1","pinetree_snow_4","commontree_1","cactusflowers_2","birchtree_autumn_3"]
const SMALL = ["bushberries_1","plant_1","bush_snow_1","bush_1","cactusflower_1","bushberries_1"]
const SIDES = ["rock_moss_1","rock_1","rock_snow_1","rock_moss_1","rock_1","rock_moss_1"]
const SHORE = ["3da79f","35ccde","739bcf","289297","3bbfb8","bd5460"]
const TOWNS = ["tower_b_red","tower_a_blue","home_b_blue","windmill_red","tower_b_yellow","home_b_red"]
const WILD = ["flowers","grass_short","rock_snow_3","flowers","plant_1","grass_short"]

func detail(key,p,h,yaw=0.0):
	prop(key,p,yaw,h,"none")

func plank(p,size,mat,yaw=0.0):
	box(p,size,mat,yaw,"",false)

func decorate():
	var gold = g.art.surface("gold")
	var oak = g.art.surface("oak")
	var path = g.art.surface("path")
	var ocean := ShaderMaterial.new()
	ocean.shader = WAVES
	ocean.set_shader_parameter("shallow",Color(SHORE[kind]))
	ocean.set_shader_parameter("deep",Color(SHORE[kind]).darkened(0.36))
	ocean.set_shader_parameter("flow",Vector2(0.4,0.24))
	quad(ocean,base+Vector3(-156,-7,142),base+Vector3(156,-7,142),base+Vector3(156,-7,-215),base+Vector3(-156,-7,-215))
	var p := base+Vector3(0,-0.45,14)
	quad(ocean,p+Vector3(-5,0,7.5),p+Vector3(5,0,7.5),p+Vector3(5,0,-7.5),p+Vector3(-5,0,-7.5))
	lamp(secret.position+UP,Color("92fff7"),4,7)
	for s in [-1,1]:
		for z in range(9,23,3):
			var v := base+Vector3(5.2*s,-7.5,z)
			detail("ultimatenature/"+SIDES[kind],v,7.8,q.randf_range(-0.5,0.5))
		detail("crystal/magical_glowing_crystals_76f78731",base+Vector3(2*s,-3,19),1.9)
	for a in places:
		var pos: Vector3 = a.p
		var rad: float = a.r
		var dock := kind==1
		if dock:
			turned(pos,[[rad+0.06,-0.54],[rad+0.06,-0.11]],oak,20,false,false)
			turned(pos,[[rad+0.09,-0.28],[rad+0.09,-0.22]],gold,20,false,false)
		else:
			turned(pos,[[rad*0.98,-0.71],[rad+0.12,-0.53],[rad+0.06,-0.17]],surface_mat,20,false,false)
		var bias := q.randf_range(0.1,1.5)
		var cnt := 15 if rad>6 else 8
		for j in cnt:
			var t := TAU*j/cnt+bias
			var v := Vector3(sin(t),0,cos(t))
			if q.randf()<0.46:
				var depth := float(q.randi_range(2,4))
				detail("ultimatenature/"+SIDES[kind],pos+v*(rad-0.96)-UP*(depth+0.27),depth,t)
			if a==places[0] and (absf(v.x)<0.51 or absf(v.z)<0.52):
				continue
			if a in ridge and absf(v.x)<0.72 or a not in ridge and absf(v.z)<0.75:
				continue
			var k := pos+v*(rad-0.57)
			if dock:
				if j%3==0 and absf(v.z)>0.8 and a not in ridge:
					detail("dungeon_remastered/barrel_large",k,1.0,t)
				else:
					turned(k,[[0.155,-1],[0.16,0.53],[0.18,0.56],[0.16,0.66]],oak,8,false)
				continue
			if j%3!=1 and kind!=4:
				detail("ultimatenature/"+SMALL[kind],k,0.85 if rad>4 else 0.63,t)
			for l in 4:
				var pt := k-v*q.randf_range(0.18,1.0)+v.cross(UP)*q.randf_range(-0.58,0.58)
				detail("ultimatenature/"+WILD[kind],pt,0.32 if l%2==0 else 0.46,t+l*2.2)
		if a in ridge and a!=places[0] and a!=ridge[-1] and q.randf()<0.6:
			var off := Vector3.RIGHT*(rad-0.64)*(1 if q.randi()%2 else -1)
			if kind==3:
				gear(pos+off,1.27)
			else:
				detail("holiday_bits/lantern",pos+off,2.5)
		if a in run and a!=places[0]:
			var index := run.find(a)
			var dir: Vector3 = (pos-run[index-1].p).normalized()
			var axis := atan2(dir.x,dir.z)
			if index==run.size()-1:
				detail("platformer/signage_finish",pos,3.35,axis)
			else:
				for s in [-1,1]:
					detail("platformer/flag_a_blue",pos+Vector3(s*2.2,0,0).rotated(UP,axis),1.74,axis+PI/2*s)
		if a in roadbed and a!=places[0]:
			turned(pos,[[1.45,0],[1.45,0.028]],path,12,false)
			detail("holiday_bits/lantern",pos+Vector3.BACK*(rad-0.62),2.42)
	for t in trails:
		var offset: Vector3 = (t[1]-t[0]).cross(UP).normalized()*(t[2]*0.5-0.07)
		for s in [-1,1]:
			var a: Vector3 = t[0]+offset*s
			var b: Vector3 = t[1]+offset*s
			beam(a-UP*0.12,b-UP*0.12,0.22,0.31,oak)
			var post_count := 4 if a.distance_to(b)>5 else 3
			for j in post_count:
				var post := a.lerp(b,float(j)/(post_count-1))
				beam(post-UP*0.92,post+UP*0.78,0.19,0.19,oak)
				plank(post+UP*0.71,Vector3(0.23,0.13,0.23),gold)
			for ht in [0.34,0.63]:
				beam(a+UP*ht,b+UP*ht,0.087,0.09,wood)
	for s in [-1,1]:
		var v := Vector3(s*5.32,0,-4.6)
		detail("ultimatenature/"+TREES[kind],base+v,5.8 if kind!=4 else 3.45,s*0.55)
		detail("ultimatenature/"+SMALL[kind],base+v+Vector3(0.87*s,0,1.16),0.58 if kind in [1,4] else 1.16)
		if kind==1:
			detail("dungeon_remastered/crates_stacked",base+Vector3(4*s,0,-4.1),1.28,1.9)
		if kind==2:
			detail("crystal/magical_glowing_crystals_76f78731",base+Vector3(s*4.15,0,-4.9),1.8)
		if kind==3:
			gear(base+Vector3(s*4.06,0,-4.09),1.6)
		detail("dungeon_remastered/banner_patternb_red",ridge[-1].p+Vector3(s*2,0.74,-1.64),PI,2.6)
		var a: Vector3 = ridge[-1].p+Vector3(s*2,0,-1.8)
		beam(a,a+UP*3.9,0.15,0.15,oak)
		beam(a+UP*3.36-Vector3.RIGHT*0.8,a+UP*3.36+Vector3.RIGHT*0.8,0.12,0.12,oak)
	detail("platformer/flag_b_blue",base+Vector3(5.88*side,0,-1.3),2.65,0.62)
	turned(base,[[2.43,0],[2.43,0.01]],gold,28,false)
	turned(base,[[2.28,0],[2.28,0.02]],path,28,false)
	turned(peak.position,[[1.43,0],[1.4,0.22],[1.05,0.31]],gold,12,false)
	turned(keeper.center,[[3.95,0],[3.95,0.018]],path,32,false)
	for i in 20:
		var t := i*PI/10
		plank(keeper.center+Vector3(3.77*sin(t),0.025,3.77*cos(t)),Vector3(0.31,0.02,0.31),gold,t+PI/4)
	for j in 6:
		var v: Vector3 = (ridge[1].p-base).normalized()
		var pt: Vector3 = base+v*(2.9+j*0.92)
		pt.y = 0.01
		turned(pt,[[0.71,0],[0.7,0.015]],wood if kind==1 else path,7,false)
	for j in 2:
		detail("holiday_bits/lantern",base+Vector3(3.14*(j*2-1),0,-5.75),2.95)
	if kind==2:
		detail("holiday_bits/snowman_a",base+Vector3(-3.2,0,-4),1.7,2.6)
	scenery()

func gear(p,rad):
	var m = Make.once("lh cog",func(b):
		b.color = Color("be6922")
		b.cut("metal",Vector3.ZERO,Make.gear(1,13),0.19)
		b.color = Color("ffd679")
		b.ring("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3(0,0,0.14)),0.67,0.068)
		b.cut("gold",Vector3(0,0,0.19),Make.star(0.4,0.55,6),0.23))
	add_child(m)
	m.position = p+UP*rad*0.74
	m.scale = Vector3.ONE*rad
	m.rotation.y = q.randf_range(-0.6,0.6)
	g.art.spinning.append(m)

func scenery():
	var summit: Vector3 = peak.position
	for k in 32:
		var p := base+Vector3(0,-8,-24)+Vector3.FORWARD.rotated(UP,k*PI/16)*q.randf_range(82,124)
		var sz := float(q.randi_range(2,5)*10)
		if kind==1:
			sz *= 0.41
		var spread := sz*0.54+5.0
		if not clear_of_path(p,spread):
			p += Vector3.FORWARD.rotated(UP,k*PI/16)*(spread+15)
			if not clear_of_path(p,spread):
				continue
		if kind==2:
			detail("cliff/icy_cliff_rock_6_lowpoly_1f360c26",p,sz,k*2.8)
		else:
			detail("ultimatenature/"+SIDES[kind],p,sz,k*1.2)
		if k%3==0:
			detail("medieval_hexagon/cloud_big",p+UP*(sz+8),6.5,k)
	for j in ridge.size():
		var a = ridge[j]
		for s in [-1,1]:
			if j==0 or (j>2 and q.randf()<0.17):
				continue
			var p: Vector3 = a.p + Vector3(q.randf_range(20,37)*s,q.randf_range(-4.1,4.7),q.randf_range(-4,4))
			if kind==1:
				if j%3==0 and clear_of_path(p,11):
					var sea := Vector3(p.x,-7.22,p.z)
					detail("ships/sail_ship",sea,14.1,j*1.17)
					continue
				p.y = q.randf_range(-4.5,0)
			if j==1:
				p = Vector3(base.x+s*(16 if s*side<0 else 20),q.randf_range(-1,1),-19)
			if clear_of_path(p,9.4) and not (j>1 and j%2==0 and s<0):
				village(p,j==1 and s<0 or j%4==0,s)
	for t in 10:
		var p := base+Vector3(-66+t*14,-1,q.randf_range(16,28))
		if clear_of_path(p,10):
			village(p,t%2==0,1)
	var castle := summit+Vector3(0,-4,-18)
	if clear_of_path(castle,8):
		village(castle,true,1)

func clear_of_path(p,space):
	if Vector2(p.x-base.x,p.z-17).length()<space+7:
		return false
	for a in places:
		if Vector2(a.p.x-p.x,a.p.z-p.z).length()<a.r+space:
			return false
	return true

func village(p: Vector3,house: bool,s: int):
	var rad := q.randf_range(5.1,6.9)
	turned(p,[[rad*0.84,-9-p.y],[rad*1.02,-1.1],[rad,-0.4]],stone,12,false,false)
	turned(p,[[rad,-0.6],[rad+0.17,-0.34],[rad,0]],surface_mat,12,false)
	if house:
		var facing := PI-s*0.76
		if kind==1:
			detail("lighthouse/low_poly_lighthouse_c8699147",p,13.0,facing)
		else:
			detail("medieval_hexagon/building_"+(TOWNS[kind] if q.randf()<0.66 else "home_a_red"),p,7.4 if kind not in [0,4] else 10.2,facing)
	for i in 4:
		var v := Vector3.RIGHT.rotated(UP,PI*0.5*i+0.3)*rad*0.79
		if not house or i==0:
			detail("ultimatenature/"+TREES[kind],p+v,5.0 if kind!=4 else 3.8,i*2.03)
		else:
			detail("ultimatenature/"+SMALL[kind],p+v,0.85,i*1.38)
	if kind==3:
		gear(p+Vector3.BACK*(rad+0.15)-UP*4,2.8)

func make_ferry():
	ferry = AnimatableBody3D.new()
	ferry.sync_to_physics = false
	ferry.position = ferry_at
	var c := CollisionShape3D.new()
	c.shape = CylinderShape3D.new()
	c.shape.radius = 1.91
	c.shape.height = 0.56
	c.position.y = -0.28
	ferry.add_child(c)
	if seen:
		ferry.add_child(Make.once("lh ferry",func(b):
			b.color = Color("82354a")
			b.turned("wood",Vector3.ZERO,[[0,-0.95],[0.42,-0.9],[1.8,-0.57],[1.97,-0.51],[1.97,-0.12],[1.89,0.0],[0,0.0]],20)
			b.color = Color("f2b44b")
			b.ring("gold",Vector3.DOWN*0.08,1.88,0.105)
			b.color = Color("7ffffe")
			b.ring("glow",Vector3.DOWN*0.4,1.96,0.061)
			b.cut("gold",Transform3D(Basis(Vector3.RIGHT,-PI/2),Vector3.ZERO),Make.star(1.48,0.47,8),0.042)))
	add_child(ferry)
	Yard.thing(ferry,"moving sun disc",{"size":Vector3(3.8,0.6,3.8)})

func _physics_process(_d):
	if g.world!=self:
		return
	var t: float = g.clock*(1.5+0.6*Yard.hard)+kind
	ferry.position = ferry_at+ferry_axis*sin(t)*(0.65+Yard.hard)+UP*0.37*cos(t)

func lookout():
	var p := base+Vector3(0,2.64,18.6)
	var edge := base+Vector3(0,-3,15.5)
	ladder(edge,5.64,Vector3.FORWARD,wood)
	spot("rungs",edge+Vector3(0,1.5,-0.7),1.6)
	spot("roof",p+Vector3.FORWARD*1.85,1.8)
	road("water","rungs","swim")
	road("rungs","roof","climb")
	if seen:
		for s in [-1,1]:
			detail("ultimatenature/"+TREES[kind],p+Vector3(3*s,0,0.5),4.2)
			detail("crystal/blue_crystals_2a7c720e",base+Vector3(2*s,-3,17),1.8)
			detail("holiday_bits/lantern",p+Vector3(s*1.45,0,-1.9),2.4)
		detail("dungeon_remastered/chest_gold",p,0.85)
	hearts.append(pickup(p+UP*0.7,"heart"))


func bell_distance():
	if g.h.hands.holds==bell:
		return g.h.position.distance_to(stand.position)
	return g.h.position.distance_to(bell.position)+bell.position.distance_to(stand.position)+4.0

func spinner(a):
	var arm := Node3D.new()
	add_child(arm)
	arm.position = a.p
	if seen:
		arm.add_child(Make.once("lh ember",func(m):
			m.color = Color("652f39")
			m.turned("metal",Vector3.ZERO,[[0,0],[0.5,0],[0.5,0.18],[0.24,0.32],[0,0.32]])
			m.color = Color("ff622e")
			m.tube("glow",Vector3(-2.86,0.27,0),Vector3(2.86,0.27,0),0.092)
			for i in range(-6,7):
				m.color = Color("ec4930")
				m.ball("shiny",Vector3(i*0.46,0.27,0),0.207,1.0,8)
				m.color = Color("ffbc48")
				m.ring("glow",Vector3(i*0.46,0.33,0),0.18,0.04,10)))
	Yard.thing(arm,"ember sweep",{"hurts":true,"size":Vector3(6,0.55,0.45)})
	sweepers.append(arm)
