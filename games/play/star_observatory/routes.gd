extends RefCounted

const Make = preload("res://kit/items_make.gd")
const UP = Vector3.UP
const FLAT = Vector3(1,0,1)
const STEEL = Color("283155")
const CREAM = Color("ebf2ff")
const STRIPE = Color("ff882a")

var w
var art
var biome: int
var rng := RandomNumberGenerator.new()

func setup(home,seed_):
	w = home
	art = w.art
	biome = w.biome
	rng.seed = seed_
	var path: Array = w.arms[2]
	for k in 2:
		var other: Array = w.arms[k]
		var i: int = other[int(other.size()*.55)]
		var j: int = path[mini(path.size()-2,int(path.size()*.55)+rng.randi_range(-1,1))]
		var p: Vector3 = w.spots[i]
		var q: Vector3 = w.spots[j]
		if p.distance_to(q)<13.0: continue
		var d: Vector3 = ((q-p)*FLAT).normalized()
		var a: Vector3 = p+d*(w.ground[i][1]-.62)
		var b: Vector3 = q-d*(w.ground[j][1]-.62)
		if a.distance_to(b)<5.: continue
		var n := ceili(a.distance_to(b)/9.5)
		var last := i
		for t in n+1:
			var x: Vector3 = a.lerp(b,float(t)/n)
			var next: int = w.point(x,1.65)
			w.road(last,next)
			last = next
		w.road(last,j)
		span(a,b,lerpf(3.25,2.1,Yard.hard),false)
		for t in range(1,n):
			w.add_coin(a.lerp(b,float(t)/n)+UP*.03)
	grow()
	if biome in [0,4]:
		zone(w.origin-UP*.36,Vector3(185,9,235),"water",0.0 if biome==0 else .06+Yard.hard*.07)
		var floor_ := BoxShape3D.new()
		floor_.size = Vector3(185,.8,235)
		w.body(w.origin-UP*6.6,floor_,-UP*.4)
	elif biome==1:
		zone(w.origin-UP*4.5,Vector3(220,5,230),"lava",.7)
	if biome == 4:
		for j in range(2,path.size(),2):
			zone(w.spots[path[j]]+UP*.13,Vector3(5.,.2,4.),"ice")

func zone(top: Vector3,size: Vector3,kind: String,hurt := 0.0):
	var area := Area3D.new()
	var box := BoxShape3D.new()
	box.size = size
	var c := CollisionShape3D.new()
	c.shape = box
	area.collision_layer = 16
	area.collision_mask = 0
	area.monitoring = false
	area.add_child(c)
	w.add_child(area)
	area.position = top-UP*(size.y*.5)
	area.add_to_group("zone")
	area.set_meta("top",top.y)
	area.set_meta("kind",kind)
	area.set_meta("hurt",hurt)

func grow():
	for j in w.ground.size():
		var at: Vector3 = w.ground[j][0]
		var rad: float = w.ground[j][1]
		var path = w.graph[w.key(j)].roads
		if j>0 and path.size()>2: continue
		var dist := 2.75
		for side in [-1,1]:
			var dir: Vector3 = Vector3.RIGHT*side if j==0 else ((w.spots[w.graph[path[0].to].id] as Vector3) - at).cross(UP).normalized()*side
			var pos := at + dir*rad*.82
			if j==0: pos += Vector3.BACK*3.25
			if j>0 and (rad<dist+.86 or rng.randf()<.48): continue
			var bad := false
			for e in path:
				if (w.spots[w.graph[e.to].id]-at).normalized().dot(dir)>.56:
					bad = true
			if bad: continue
			var height := rng.randf_range(2.6,5.4)
			if biome==3: height *= .58
			var shape := CylinderShape3D.new()
			shape.height = height*.75
			shape.radius = .23 if biome!=2 else .39
			var trunk = w.body(pos,shape,UP*shape.height*.5)
			trunk.add_to_group("climb")
			trunk.add_to_group("pole")
			if not Lib.dark:
				art.model(w,art.terrain.TREES[biome],height,pos-UP*.05,art.rng.randf_range(-PI,PI))

func span(a: Vector3,b: Vector3,width: float,slide: bool):
	var basis := Basis.looking_at(b-a,UP)
	var length := a.distance_to(b)
	var deck := BoxShape3D.new()
	deck.size = Vector3(width,.34,length)
	var obj = w.body((a+b)/2.,deck,-UP*.17)
	obj.basis = basis
	if Lib.dark: return
	var m = Make.new()
	var n := ceili(length/1.38)
	var u := length/n
	m.color = STEEL
	m.box("metal",Vector3(0,-.235,0),Vector3(width,.2,length))
	for j in n:
		var p := Vector3(0,-.069,(j-(n-1)*.5)*u)
		m.color = Color("a1b7e1") if not slide else Color("91efff")
		m.box("paint",p,Vector3(width,.14,u-.026))
		if j % 4 == 0:
			m.color = CREAM
			for i in [-1,1]:
				var tr := Transform3D(Basis(UP,.52*i),p+Vector3(i*.23,.066,0))
				m.box("paint",tr,Vector3(.58,.014,.14))
		if j%5 == 0 and j<n-1 and not slide:
			var foot: Vector3 = obj.position+obj.basis*p
			art.tube(art,foot-UP*(foot.y+9.)*.5,.51,foot.y+8.94,STEEL,0.,8)
			art.tube(art,foot-UP*.53,.72,.31,STRIPE,0.,8)
	for side in [-1,1]:
		var q := Vector3(side*(width*.5-.135),.005,0)
		m.color = STEEL
		m.box("metal",q,Vector3(.26,.13,length))
		m.color = STRIPE if not slide else Color("24fafa")
		m.box("glow",q+UP*.07,Vector3(.075,.018,length))
		if not slide:
			for j in n:
				if j%3!=1: continue
				var p := q+Vector3(0,.26,(j-(n-1)*.5)*u)
				m.color = STEEL
				m.box("metal",p,Vector3(.24,.64,.24))
				m.color = CREAM
				m.box("glow",p+UP*.24,Vector3(.256,.082,.256))
	obj.add_child(m.node())
