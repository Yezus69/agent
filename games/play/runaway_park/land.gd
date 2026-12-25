extends RefCounted

const U = Vector3.UP
const HALF = 101
var g
var ds := []
var blocks := []
var paths := []
var ground := PackedFloat32Array()
var lake:Vector3
var floor_body := StaticBody3D.new()
var maze_sign := 1
var season := 0
var rngseed := 0
var crossbar:CollisionShape3D
var cable_rise := 0.0
var trees := []
var stones := []
var visitors := []

func build(game,r:RandomNumberGenerator):
	g = game
	season = r.randi_range(0,2)
	rngseed = r.randi()
	g.add_child(floor_body)
	var offset := r.randf_range(-PI,PI)
	var order = [1,2,3,4,5]
	for i in 5:
		var j = r.randi_range(i,4)
		var keep = order[j]
		order[j] = order[i]
		order[i] = keep
	order.push_front(0)
	ds.resize(6)
	for k in 6:
		var i:int = order[k]
		var b := Basis(U,offset-k*TAU/6.0)
		var h := r.randf_range(2.0,8.8) if i!=3 else r.randf_range(-3.0,0.5)
		var dist := r.randf_range(52,60)+Yard.hard*9
		var p := -b.z*dist+U*h + b.x*r.randf_range(-3,3)
		ds[i] = {"b":b,"p":p,"dist":dist,"bend":r.randf_range(-4,4),"k":k}
		var hb := b.rotated(U,-PI/6)
		var door:Node3D = g.pin(-hb.z*15.4,g.HOMES[k]+" gate",false,Vector3(3,2.5,0.5))
		door.basis = hb
		g.home.append(door)
		block(door.position-hb.z*2.8, hb, Vector3(9.5,2.4,5.65),"pen")
		block(door.position-hb.z*8.35,hb,Vector3(4.65,4.8,4.65),"house")
	lake = at(3,-9,0)
	maze_sign = 1 if r.randf()<0.5 else -1
	_terrain()
	_paths()
	_setpieces()
	_woods(r)

func at(i:int,x:float,z:float,h:=0.0) -> Vector3:
	return ds[i].p + ds[i].b*Vector3(x,h,z)

func block(pos:Vector3,b:Basis,size:Vector3,kind:String):
	var c := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = size
	c.shape = box
	c.transform = Transform3D(b,pos + b.y*size.y*0.5)
	floor_body.add_child(c)
	blocks.append({"p":pos,"b":b,"s":size,"kind":kind})
	return c

func _terrain():
	var n := HALF*2+1
	ground.resize(n*n)
	for z in range(-HALF,HALF+1):
		for x in range(-HALF,HALF+1):
			var q := Vector3(x,0,z)
			var radius := q.length()
			var h := 0.0
			if radius>21:
				var rise := 0.0
				var weight := 0.0
				for d in ds:
					var space:float = q.distance_squared_to(d.p.slide(U))
					if space<2025:
						if space<=441:
							h = d.p.y
							rise = 1.0
							weight = 1.0
							break
						var w := 1.0-smoothstep(21,45,sqrt(space))
						var influence := w/maxf(0.0001,1.0-w)
						h += influence*d.p.y
						weight += influence
						rise = maxf(rise,w)
				if weight>0:
					h *= rise/weight
				h += (1.0-rise)*smoothstep(21,42,radius)*(1.8*sin(x*0.115)*cos(z*0.13)+1.25)
				h *= smoothstep(21,30,radius)
				h += smoothstep(76,103,radius)*(10.0+5.0*sin(z*0.21+x*0.17))
				h -= (1.0-smoothstep(5.4,9.0,q.distance_to(lake.slide(U))))*1.35
			ground[(z+HALF)*n+x+HALF] = h
	var c := CollisionShape3D.new()
	var m := HeightMapShape3D.new()
	m.map_width = n
	m.map_depth = n
	m.map_data = ground
	c.shape = m
	floor_body.add_child(c)
	for i in 4:
		var b := Basis(U,i*PI/2)
		block(-b.z*91.0-U*7,b,Vector3(188,36,1),"rim")

func in_lake(q:Vector3) -> bool:
	return q.distance_squared_to(lake)<55.0 and q.y<lake.y-0.24

func land(p:Vector3) -> Vector3:
	var pos := p+Vector3(HALF,0,HALF)
	var n := 2*HALF+1
	var i := clampi(floori(pos.x),0,n-2)+clampi(floori(pos.z),0,n-2)*n
	var x := pos.x-floorf(pos.x)
	var z := pos.z-floorf(pos.z)
	p.y = lerpf(lerpf(ground[i],ground[i+1],x),lerpf(ground[i+n],ground[i+n+1],x),z)
	return p

func _spot(key,p,prev:="",rad:=2.65,paint:=true):
	Yard.spot(key,p,rad)
	if prev:
		_link(key,prev,paint)
	return key

func _link(a,b,paint:=true):
	Yard.road(a,b)
	if paint:
		paths.append([Yard.spots[a].pos,Yard.spots[b].pos])

func _paths():
	_spot("green",Vector3.ZERO)
	for k in 6:
		var d = ds[k]
		var b:Basis = d.b
		var key:String = g.PLACES[k]
		var j:int = d.k
		_spot("door"+str(j),-g.home[j].basis.z*13.8,"green")
		var start:String = _spot("arch"+str(j),-b.z*10,"green",4.0)
		var last := start
		for i in 5:
			var p:Vector3 = (-b.z*10).lerp(at(k,0,11),(i+1)*0.2)+b.x*d.bend*sin((i+1)*PI/5.0)
			last = _spot(key+str(i),land(p),last,4.0)
		var fork := last
		if k==0:
			_spot("dash",at(0,0,0),"",4)
			paths.append([Yard.spots[fork].pos,at(0,0,0)])
			Yard.road(fork,"dash","walk",func(): return not g.shut)
			Yard.road(fork,"dash","jump",func(): return g.shut)
			_spot("end",at(0,0,-9),"dash",4)
		elif k==4:
			_spot("foot",at(4,-9,12),fork,2.2)
			_spot("roof",at(4,-9,3,3.2),"foot",2,false)
			_spot("perch",at(4,-9,-2,3.2),"roof",3,false)
		elif k==5:
			var last_bend:String = _spot("linden",at(5,-9+maze_sign*4.55,9),fork,2)
			last_bend = _spot("hedge",at(5,-9+maze_sign*4.55,1.3),last_bend,1.7)
			last_bend = _spot("turn",at(5,-9-maze_sign*4.55,1.3),last_bend,1.7)
			_spot("twins",at(5,-9-maze_sign*4,-5.5),last_bend,1.8)
		else:
			_spot(key+" west",at(k,-7,5),fork,3.2)
			_spot(key+" left",at(k,-6 if k==1 else -9,-2),key+" west",3.2,k!=3)
		if k:
			_spot(key+" east",at(k,7,5),fork,3.5)
			_spot(key+" right",at(k,9,-1),key+" east",3.5)
		var man:Node3D = g.pin(land(-b.z*23.0+b.x*(d.bend*0.45+3.6)),key+" visitor")
		man.basis = b
		visitors.append(man)
		if j%2==0:
			var cart:Node3D = g.pin(-b.z*17.6-b.x*3.6,"Ranger cart",false,Vector3(1.6,1.6,2.5))
			cart.basis = b
			g.carts.append(cart)
	for j in 6:
		for side in [j,(j+1)%6]:
			_link("door"+str(j),"arch"+str(side))
	g.stall = g.pin(ds[0].b*Vector3(-5.8,0,-5),"Orchard stall")
	g.stall.basis = ds[0].b
	block(g.stall.position-g.stall.basis.z*0.65,g.stall.basis,Vector3(2.8,1.0,1.25),"stall")

func _setpieces():
	g.turnstile = g.pin(at(0,0,7.3),"Race lever")
	g.turnstile.basis = ds[0].b
	crossbar = block(at(0,0,7.3),ds[0].b,Vector3(8,1.14,.2),"bar")
	crossbar.disabled = true
	for k in 6:
		for s in [-1,1]:
			block(ds[k].b*Vector3(s*3.1,0,-14.6),ds[k].b,Vector3(.49,4.35,.49),"post")
		for i in 3:
			var p := land(at(k,12-12*i,-15))
			block(p-U,ds[k].b,Vector3(4.35,6.3,4.85),"house")
	for s in [-1,1]:
		block(at(0,s*4.5,0),ds[0].b,Vector3(0.22,1.14,20),"rail")
	block(at(1,-9,0),ds[1].b,Vector3(0.87,4,0.87),"tree")
	for q in [Vector2(6,1),Vector2(13,4),Vector2(11,-5)]:
		g.pins.append(g.pin(at(2,q.x,q.y),"Burrow exit"))
	for i in 3:
		var piece := RigidBody3D.new()
		piece.collision_mask = 1
		piece.collision_layer = 8
		piece.mass = 0.9
		piece.position = at(2,[-2,4,11][i],[9,12,9][i],0.44)
		var c := CollisionShape3D.new()
		c.shape = SphereShape3D.new()
		c.shape.radius = 0.39
		piece.add_child(c)
		g.add_child(piece)
		g.parts.append(piece)
		Yard.thing(piece,["reeds","twine","wicker"][i],{"use":true,"good":true})
	block(at(4,-9,-1.5),ds[4].b,Vector3(15,3.2,9),"roof")
	var angle := atan2(3.2,9)
	var ramp:Basis = ds[4].b*Basis(Vector3.RIGHT,angle)
	block(at(4,-9,7.5,1.6)-ramp.y*0.3,ramp,Vector3(4.8,0.3,sqrt(81+3.2*3.2)),"ramp")
	g.lift = [land(-ds[4].b.z*21.2-ds[4].b.x*4.8),at(4,-14,2.7,3.2)]
	cable_rise = 3.3
	for i in range(1,60):
		var q := i/60.0
		var p:Vector3 = g.car_at(q)
		for x in [-1,1]:
			for z in [-1,1]:
				var ground_y := land(p+ds[4].b*Vector3(x*1.2,0,z*1.2)).y
				var extra:float = (ground_y+.29-p.y)/g.cable_weight(q)
				cable_rise += maxf(0,extra)
				p.y += maxf(0,extra)*g.cable_weight(q)
	g.add_child(g.car)
	g.car.position = g.car_at(0)
	Yard.thing(g.car,"Cable car",{"use":true,"size":Vector3(2.3,2.5,2.3)})
	for a in [[-7,0,1,17],[7,0,1,17],[0,-8,14,1],[-2.25,5,9.5,1],[2.25,-2.4,9.5,1],[1,-4.1,1,3.4],[-4,6.5,1,3],[4,-6.4,1,3]]:
		block(at(5,-9+a[0]*maze_sign,a[1]),ds[5].b,Vector3(a[2],2.4,a[3]),"hedge")

func _woods(r:RandomNumberGenerator):
	for i in 1150:
		var p := Vector3(r.randf_range(-97,97),0,r.randf_range(-97,97))
		var radius := p.length()
		if radius<26: continue
		var cable:Vector3 = (ds[4].b as Basis).transposed()*p
		if -cable.z < ds[4].dist and -cable.z>21 and absf(cable.x+4.8+(-cable.z-21.2)*.27)<4.6:
			continue
		var clear := true
		for d in ds:
			if d.p.slide(U).distance_squared_to(p)<525 or absf(d.b.x.dot(p)-d.bend)<6.5 and -d.b.z.dot(p)>0 and radius<d.dist:
				clear = false
				break
		if not clear: continue
		p = land(p)
		if i<842:
			var h := r.randf_range(4.2,10.7)
			trees.append([p,h])
			if radius<88:
				block(p-U*.32,Basis.IDENTITY,Vector3(.65,h*.63,.65),"trunk")
		else:
			var h := r.randf_range(.87,2.6)
			stones.append([p,h])
			if radius<88:
				block(p-U*.3,Basis.IDENTITY,Vector3(h*.78,h*.9,h*.78),"stone")
