extends Node3D

const Foe = preload("sentry.gd")
const Art = preload("art.gd")
const UP = Vector3.UP
const FRONT = Vector3.FORWARD
const NAMES = ["Anemone Sound","Cinder Crown","Sporelight","Saffron Dig","Glass Floe","Bone Yard"]
const RULERS = ["Brine Claw","Ash Eye","Blue Cap","Prickle","Cold Snap","Scrapper"]
const CAST = ["cute_monsters/crab","cute_monsters/cyclops","ultimate_monsters/mushroomking","cute_monsters/cactus","golem/golem_t_pose_55583851","animated_mech/mike"]
const COLORS = [Color("34e4fd"),Color("ff6648"),Color("ff6bd1"),Color("ffba32"),Color("9a9aff"),Color("77f982")]
const SYMBOL = ["SUN","WAVE","LEAF"]
var art = Art.new()
var trip = preload("expedition.gd").new()
var basic := 0
var routes = preload("routes.gd").new()
var game
var r: RandomNumberGenerator
var biome := -1
var index := -1
var origin := Vector3.ZERO
var graph := {}
var ground := []
var spots := []
var arms := []
var stars := [false,false,false,false,false,false]
var count := 0
var gate: Node3D
var cell: RigidBody3D
var socket: Node3D
var fitted := false
var need := 0
var peak: Node3D
var boss
var caches := []
var sequence := [0,1,2]
var opened := 0
var notes := []
var coins := []
var flags := []
var course := 0
var limit := 0.0
var clock := 0.0
var guide: Node3D
var special: Node3D
var checkpoint := -1
var signpost: Node3D
var title: String:
	get: return NAMES[biome] if biome >= 0 else "The Array"

func setup(g, random: RandomNumberGenerator, slot: int, kind: int):
	game = g
	index = slot
	biome = kind
	r = random
	origin = Vector3(300 * (index + 1),0,0)
	Yard.spots = graph
	add_child(art)
	art.begin(self, r.randi())
	if index >= 0:
		landscape()

func body(at: Vector3, shape: Shape3D, shift: Vector3, root: Node3D = null) -> StaticBody3D:
	var b := StaticBody3D.new()
	var c := CollisionShape3D.new()
	c.shape = shape
	c.position = shift
	b.add_child(c)
	(root if root else self).add_child(b)
	b.position = at
	return b

func post(at: Vector3, radius: float, height: float, parent_: Node3D = null):
	var shape := CylinderShape3D.new()
	shape.height = height
	shape.radius = radius
	return body(at,shape,UP*height*.5,parent_)

func disc(at: Vector3, rad: float, bottom: float, kind := 0) -> StaticBody3D:
	var h := at.y - bottom
	var s := CylinderShape3D.new()
	s.height = h
	s.radius = rad
	var b := body(at, s, -UP*h*0.5)
	ground.append([at,rad,kind])
	art.isle(at,rad,h,kind)
	return b

func mark(at: Vector3, label: String, size := 1.5, friendly := true) -> Node3D:
	var n := Node3D.new()
	add_child(n)
	n.position = at
	Yard.thing(n,label,{"size":Vector3.ONE*size,"good":friendly,"use":true})
	return n

func key(i: int) -> String:
	return "%d %s"%[i,title]

func point(p: Vector3, radius := 2.2) -> int:
	var i := spots.size()
	spots.append(p)
	Yard.spot(key(i),p,radius)
	graph[key(i)].id = i
	return i

func road(i: int, j: int, how := "walk"):
	Yard.road(key(i),key(j),how)

func station(worlds: Array):
	disc(Vector3.ZERO,20,-3)
	point(Vector3.ZERO,4)
	var angle := r.randf_range(-0.2,0.2)
	var n := worlds.size()
	var slots := [0,1,2,3,4].slice(0,n)
	for i in n:
		var j := r.randi_range(i,n-1)
		var k: int = slots[i]
		slots[i] = slots[j]
		slots[j] = k
	var spread := 0.84 if n == 5 else 0.94
	for w in worlds:
		var i: int = w.index
		var a: float = (i - (n-1)*0.5)*spread + angle
		var d := FRONT.rotated(UP,a)
		var p := d * r.randf_range(14.0,15.8)
		w.gate = mark(p,w.title,4)
		w.gate.rotation.y = a
		art.portal(w)
		for sign_ in [-1,1]:
			post(Vector3(2.22*sign_,0,0),.59,2.7,w.gate)
		var prong := Vector3.BACK.rotated(UP,(slots[i] - (n-1)*0.5)*0.5)
		w.socket = mark(prong * 11,"receiver %d"%(i+1))
		w.socket.set_script(preload("receiver.gd"))
		w.socket.channel = w
		w.socket.add_to_group("use")
		w.socket.rotation.y = atan2(prong.x,prong.z)
		art.socket(w)
		post(Vector3.ZERO,1.04,.48,w.socket)
		w.cell = RigidBody3D.new()
		w.cell.freeze = true
		w.cell.collision_layer = 8
		w.cell.collision_mask = 1 | 8
		w.cell.mass = 2.0
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3.ONE * 0.8
		c.position.y = 0.4
		w.cell.add_child(c)
		add_child(w.cell)
		w.cell.position = w.source() - UP*6
		w.cell.add_to_group("carry")
		w.cell.visible = false
		Yard.thing(w.cell,"cell %d"%(i+1),{"good":true,"use":true,"size":Vector3.ONE*0.8})
		art.battery(w)
	guide = mark(Vector3(-3,0,3.3),"Nix")
	signpost = mark(Vector3(3,0,3.3),"flight school")
	special = mark(Vector3(0,0,-4.5),"broadcast console")
	post(Vector3.ZERO,.35,1.48,guide)
	post(Vector3.ZERO,.29,1.4,signpost)
	post(Vector3.ZERO,.83,1.15,special)
	for i in 32:
		var dir := FRONT.rotated(UP,i*TAU/32)
		var box := BoxShape3D.new()
		box.size = Vector3(3.94,.92,.19)
		var bar := body(dir*19.65,box,UP*.46)
		bar.rotation.y = TAU*i/32
	art.base()
	for m in worlds:
		point(m.gate.position,2.1)
		point(m.socket.position,2.0)
	for i in spots.size():
		for j in i:
			if j==0 or spots[i].distance_to(spots[j])<14.:
				road(i,j)

func source() -> Vector3:
	return gate.position * 0.76 + UP*0.12

func eject():
	cell.visible = true
	cell.position = source()
	cell.rotation = Vector3.ZERO
	cell.freeze = false
	cell.sleeping = false
	cell.linear_velocity = UP*1.5
	cell.angular_velocity = Vector3.ZERO

func landscape():
	disc(origin,10.5,-9)
	point(origin,4.0)
	var hand := 1 if r.randf() < 0.5 else -1
	var swing := r.randf_range(-0.29,0.29)
	var lengths := [r.randi_range(11,14)+int(3*Yard.hard),r.randi_range(7,9)+int(2*Yard.hard),r.randi_range(5,7)]
	var widths := [1.0,1.08,0.88]
	for k in 3:
		var path := [0]
		var p := origin
		var last := 10.5
		var side := hand if k == 0 else -hand if k == 1 else 0
		var n: int = lengths[k]
		var bend := r.randf_range(0.65,1.05)
		var amp := r.randf_range(0.05,0.25)
		var wave := r.randf_range(0,TAU)
		for j in n:
			var t := float(j)/(n-1)
			var a: float = swing + side*(1.24 - bend*t*(1.0 if k == 1 else 1.95)) + amp*sin(t*TAU+wave)
			if biome == 3:
				a += 0.24*sin(t*TAU*2.0)
			if biome == 5:
				a = snappedf(a,PI/4)
			if k == 2:
				a = swing + 0.35*sin(t*TAU+wave)
			var dir := FRONT.rotated(UP,a)
			var rad: float = widths[k] * r.randf_range(3.85,5.65) - 0.6*Yard.hard
			if j == n-1:
				rad = [5.0,10.0,6.0][k]
			var step := r.randf_range(0.8,1.42) + 0.27*Yard.hard if k == 0 else r.randf_range(0.35,1.0) if k == 1 else 0.0
			if k == 2 and j > 0:
				step = 0.7 if j%2 else -0.7
			var gap := -1.35 if j == 0 or (j+biome)%3 != 0 else r.randf_range(0.55,1.15)+Yard.hard
			if k == 1 and j == n-1:
				gap = -1.4
			var dist := last+rad+gap
			p += dir*dist + UP*step
			disc(p,rad,-9,1+k)
			var id := point(p,minf(rad*0.78,3.0))
			road(path.back(),id,"jump" if step>0.34 or gap>0 else "walk")
			path.append(id)
			last = rad
		arms.append(path)
	peak = mark(spots[arms[0].back()],"high star")
	art.prize(peak)
	boss = enemy(spots[arms[1].back()],true)
	boss.died.connect(func(_b): game.award(1))
	for k in 3:
		var chain: Array = arms[k]
		var mid := int(chain.size()*0.55)
		var cache_at: Vector3 = spots[chain[mid]]
		var cross_dir: Vector3 = (spots[chain[mid+1]]-spots[chain[mid-1]]).cross(UP).normalized()
		var side := -1 if cross_dir.dot(cache_at-spots[arms[2].back()])<0.0 else 1
		if k==2: side = -hand
		cache_at += cross_dir * side * 1.37
		var cache := mark(cache_at,"cache "+SYMBOL[k])
		post(Vector3.ZERO,.64,.87,cache)
		var view: Vector3 = (cache_at - spots[chain[mid]]).normalized()
		cache.rotation.y = atan2(-view.x,-view.z)
		caches.append(cache)
		art.cache(cache,k)
		var j := r.randi_range(k,2)
		var temp: int = sequence[k]
		sequence[k] = sequence[j]
		sequence[j] = temp
		for u in range(1,chain.size()):
			var at: Vector3 = spots[chain[u]]
			var dir: Vector3 = (at - spots[chain[u-1]]).cross(UP).normalized()
			if (u in [1,mid+1,chain.size()-2] and k < 2) or (k == 2 and u in [1,chain.size()-2]):
				var n := at+dir*1.7
				if not clear_at(n):
					n = at-dir*1.7 if clear_at(at-dir*1.7) else at
				add_note(n)
			if u % 2 == 1:
				add_coin(at - dir*1.55)
			if u == mid-1 or (u == mid+2 and Yard.hard > 0.45):
				enemy(at+dir,false)
		for u in range(1,chain.size()-1):
			if k == 1 and u%2 == 1:
				var at: Vector3 = spots[chain[u]]
				var node := mark(at,"time hoop",3)
				var way: Vector3 = spots[chain[u+1]] - spots[chain[u-1]]
				node.rotation.y = atan2(way.x,way.z)
				flags.append(node)
				art.flag(node,flags.size())
	limit = (spots[arms[1].back()] as Vector3).distance_to(origin) * lerpf(0.36,0.21,Yard.hard)
	signpost = mark(origin+Vector3(2.8,0,0),"cache code")
	guide = mark(origin+Vector3(-2.8,0,0),"timekeeper")
	special = mark(spots[arms[2].back()],"survey")
	post(Vector3.ZERO,.34,1.53,guide)
	post(Vector3.ZERO,.31,1.44,signpost)
	basic = ground.size()
	routes.setup(self,hash([origin,sequence,biome,spots[1]]))
	trip.setup(self)
	art.field()

func clear_at(p: Vector3) -> bool:
	for t in ground:
		var d: Vector3 = t[0]-p
		if d.y>0.1 and Vector2(d.x,d.z).length()<t[1]+.32:
			return false
	for n in caches:
		if n.position.distance_squared_to(p)<1.35:
			return false
	return true

func add_note(p: Vector3):
	var node := mark(p,"blue note",0.8)
	notes.append(node)
	art.note(node)

func add_coin(p: Vector3):
	if not clear_at(p):
		return
	for item in notes:
		if item.position.distance_squared_to(p)<1.0: return
	var n := Node3D.new()
	n.position = p
	add_child(n)
	coins.append(n)
	art.coin(n)

func enemy(at: Vector3, major: bool, final := false):
	var life: float = (19.0+10*Yard.hard if final else 7.0+6*Yard.hard) if major else 1.0 + roundf(Yard.hard)
	var model: String = "ultimate_monsters/alien" if final else CAST[biome] if major else "ultimatespacekit/enemy_large"
	var title_: String = "Hush" if final else RULERS[biome] if major else "scavenger"
	var size := 3.4 if final else 2.8 if major else 1.1
	var moves := [{"wind":0.66,"reach":2.6,"arc":145,"hurts":0.104,"push":5.4,"mark":true},
		{"do":"slam","clip":"heavy","wind":1.04,"reach":2.9,"wave":6.0,"hurts":0.125,"rest":1.1,"mark":true,"wait":3.8,"push":7.0}]
	if major and not final:
		if biome in [1,4,5]:
			moves.append({"do":"shoot","shot":"rock","clip":"throw","near":4.0,"far":12.0,"wind":1.04,"hurts":0.10,"mark":true})
		else:
			moves.append({"do":"spin","clip":"spin","reach":1.96,"dash":1.15,"wind":.92,"hit":.83,"hurts":.094,"mark":true,"wait":3.6})
	if final:
		moves[1].name = "crescendo"
		moves.append({"do":"spin","clip":"spin","reach":2.42,"dash":2.2,"wind":.92,"hit":1.33,"hurts":.095,"mark":true,"wait":4.2})
		moves.append({"do":"shoot","shot":"rock","clip":"throw","near":4.0,"far":18.0,"wind":0.9,"hurts":0.11,"mark":true})
	if not major:
		moves = [{"do":"lunge","wind":0.63,"reach":1.4,"dash":4.5,"far":2.8,"hurts":0.085,"push":4.8,"mark":true}]
	var creature = Foe.new("giant" if major else "rat",{"names":title_,"look":[model],"tall":size,"wide":size*0.34,"hearts":life,
		"poise":12.0 if final else 4.0 if major else 1.0,"weight":5.0 if major else 1.2,"attacks":moves,"press":true,"calls":0.0,
		"leash":11.0 if major else 7.0,"hearing":10.0 if major else 5.0,"sight":17.0 if major else 9.0,
		"does":"stand" if major else "patrol","path":[] if major else [at,at+Vector3.RIGHT*1.4],"run":3.1+Yard.hard,
		"gap":1.16,"walk":1.5,"touch":0.0})
	creature.position = at + UP*0.05
	creature.rotation.y = PI
	add_child(creature)
	return creature
