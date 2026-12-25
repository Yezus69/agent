extends "res://kit/place.gd"

const U = Vector3.UP
const O = Vector3.ZERO
const X = Vector3.RIGHT
const Z = Vector3.BACK
const SIGN = [-1,1]
var game
var night := false
var points := []
var paths := []
var pads := []
var gates := []
var livery := "cc3b25"
var names := ["SUMMIT","QUARRY","RADAR"]

func construct(g,rng):
	game = g
	start(rng,{"style":"real"})
	night = r.randf()<0.36
	livery = ["dd432d","e35325","ce263e","f38425"][r.randi()%4]
	if seen: finishes()
	var start_z := r.randi_range(30,40)+int(10*Yard.hard)
	game.hero.position = Z*start_z+U*0.15
	var h := spot_at(O)
	var entry := Z*(start_z+4)
	flooring(entry,Z*11,16,"snow")
	link(spot_at(Z*start_z),h)
	platform(O)
	hangar(h)
	var first := SIGN[r.randi()%2] as int
	for i in 2:
		var side:int = first if i==0 else -first
		var turn:int = SIGN[r.randi()%2]
		var a = site(h,side,turn,i)
		var d:int = (1 if r.randf()>0.45 else -1)
		var lock = gate(a.spawn+X*side*13,X*side,6)
		if seen: label3(lock.node,Vector3(0,3.86,-0.32),PI,"PASS" if i==0 else "CONVOY",0.75)
		if i==0:
			a.gate = lock
			var c = site(a.last,side,d,2,lock)
			c.needs = a
		else:
			convoy(a.last,side,lock)
	deploy(entry)
	rims()
	if seen:
		landscape()
		for mesh in game.find_children("*","GeometryInstance3D",true,false):
			if mesh is Label3D: continue
			mesh.visibility_range_end = 46
			mesh.visibility_range_end_margin = 3
	done(false)
	if seen:
		for node in get_children():
			if node is MultiMeshInstance3D:
				node.visibility_range_end = 56
				node.visibility_range_end_margin = 5
				if node.multimesh.mesh.get_aabb().size.y>3:
					node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			elif node is MeshInstance3D:
				var center:Vector3 = node.get_aabb().get_center()
				if center.y>16 or node.get_aabb().size.x>260:
					node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
				else:
					node.visibility_range_end = 79

var distant := false
func _heap(s,where:Vector3) -> Heap:
	var part := Vector2i.ZERO if distant else Vector2i(roundi(where.x/66),roundi(where.z/66))
	var k = [s,part,distant]
	if not _heaps.has(k):
		var h := Heap.new()
		h.m = _mat(s)
		_heaps[k] = h
	return _heaps[k]

func spot_at(p:Vector3) -> String:
	var id = str(points.size())
	points.append(p)
	Yard.spot(id,p,1.65)
	return id

func at(k:String) -> Vector3:
	return points[int(k)]

func link(a:String,b:String,lock:Dictionary={}):
	var length := at(a).distance_to(at(b))
	var n := ceili(length/12.0)
	var prev := a
	var door_segment := 0
	if lock:
		var crossing:float = (lock.node.position-at(a)).dot(at(a).direction_to(at(b)))
		door_segment = clampi(ceili(n*crossing/length),1,n)
	for i in range(1,n+1):
		var next := b if i==n else spot_at(at(a).lerp(at(b),float(i)/n))
		var active := Callable()
		if i==door_segment: active = func(): return lock.clear
		Yard.road(prev,next,"door" if active.is_valid() else "walk",active)
		prev = next

func platform(p:Vector3):
	pads.append(p)
	box(p-4*U,Vector3(22,4,22),"snow")

func flooring(a:Vector3,b:Vector3,width:float,s:String):
	var v := b-a
	var yaw := atan2(v.x,v.z)
	paths.append([a,b,width])
	box((a+b)*0.5-U*2,Vector3(width,2,v.length()),s,yaw)

func ascent(root:String,side:int,lock:Dictionary={},last:=false) -> String:
	var p := at(root)
	var along := X*side
	var run := r.randi_range(10,15)+int(Yard.hard*7)
	var after := r.randi_range(9,14)+int(Yard.hard*6)
	var rise := float(r.randi_range(4,6))
	if last: rise = -4
	var foot := p+along*(11+run)
	var head := foot+U*rise+along*11
	var dest := head+along*(11+after)
	flooring(p+11*along,foot,12,"snow")
	flooring(head,dest-11*along,12,"snow")
	paths.append([foot,head,12])
	stairs(foot if rise>0 else head,head if rise>0 else foot,9,"grate")
	platform(dest)
	var j := spot_at(foot)
	var k := spot_at(head)
	var stop := spot_at(dest)
	link(root,j,lock)
	link(j,k)
	link(k,stop)
	for s in SIGN:
		var edge:Vector3 = Z*s*4.4
		rail(foot+edge,head+edge)
		rail(p+11*along+Z*5.9*s,foot+Z*5.9*s)
		rail(head+Z*5.9*s,dest-11*along+Z*5.9*s)
	var offset := SIGN[r.randi()%2] as int
	cargo(foot-along*4+Z*offset*3.8,0)
	crates(head+along*5-Z*offset*3.7)
	game.supply(head+along*4+Z*offset*1.1,"AMMO")
	game.supply(dest-along*6-Z*offset*2.3,"TRAUMA KIT")
	guard("drone" if r.randf()<0.5 else "raider",foot-along*7-Z*offset*2,-along)
	if r.randf()<0.27+0.66*Yard.hard:
		guard("sentry" if r.randf()<0.55 else "grenadier",head+along*5+Z*offset*2.8,-along)
	pass_trim(foot,head,side)
	return stop

func site(root:String,side:int,turn:int,index:int,lock:Dictionary={}) -> Dictionary:
	var corner := ascent(root,side,lock)
	var start_p := at(corner)
	var along := Z*turn
	var forward := X*side
	var reach := r.randi_range(25,32)+int(14*Yard.hard)
	var end := start_p+along*(reach+22)
	var end_k := spot_at(end)
	platform(end)
	var a := start_p+along*11
	var b := end-along*11
	flooring(a,b,14,"slab" if index==1 else "snow")
	var hand := side if r.randf()>0.5 else -side
	var lane := X*hand*3.4
	var high := U*4
	var f := spot_at(a+lane)
	var t := spot_at(b+lane)
	link(corner,f)
	link(f,t)
	link(t,end_k)
	var v := spot_at(a-lane)
	var w := spot_at(b-lane)
	var top := spot_at(a-lane+along*8+high)
	var other := spot_at(b-lane-along*8+high)
	link(corner,v)
	link(v,top)
	link(top,other)
	link(other,w)
	link(w,end_k)
	stairs(at(v),at(top),5,"grate",{"solid":false})
	stairs(at(w),at(other),5,"grate",{"solid":false})
	box((at(top)+at(other))/2-U*0.4,Vector3(5,0.4,reach-16),"grate")
	for sideway in SIGN:
		var offset:Vector3 = X*sideway*2.4
		rail(at(v)+offset,at(top)+offset)
		rail(at(top)+offset,at(other)+offset)
		rail(at(other)+offset,at(w)+offset)
		rail(a+X*sideway*6.85,b+X*sideway*6.85)
	var center := (a+b)*0.5
	var len := reach-15
	box(center+U*3.64+X*hand*3.25,Vector3(7.5,0.36,len),"slab")
	for i in [-0.56,6.6]:
		box(center+X*hand*i,Vector3(0.55,3.64,len),"slab")
	var nameplate:String = names.pop_at(r.randi()%names.size())
	var depot := start_p+forward*2.4
	var plant := end+along*2.6
	var s := {"kind":nameplate,"pos":depot,"gen":plant,"spawn":end,"step":0,"work":0.0,"last":end_k}
	game.sites.append(s)
	s.spent = barrel(plant+X*2.32)
	s.chest = game.point(depot,nameplate+" locker",Vector3(1.6,1.25,1.6))
	s.machine = game.point(plant,nameplate+" generator",Vector3(3,1.9,2))
	block(depot,Vector3(1.52,1.45,1.52))
	block(plant,Vector3(3.76,2.55,1.94))
	var bumper := plant-Z*turn*1.62
	block(bumper,Vector3(3.8,0.84,0.17))
	if seen:
		skin(bumper+U*0.74,Vector3(3.8,0.105,0.13),"yellow")
		skin(bumper+U*0.18,Vector3(3.8,0.117,0.11),"steel")
		for j in SIGN:
			beam(bumper+X*1.82*j,bumper+X*1.82*j+U*0.8,0.13,0.13,"yellow")
			beam(bumper+X*1.82*j+U*0.76,plant+X*1.82*j+U*0.76,0.117,0.12,"yellow")
	if seen: machinery(s,side,turn)
	cargo(start_p-along*7,0)
	crates(start_p+forward*6+along*4)
	cargo(end-forward*7,PI/2)
	crates(end+forward*6+along*5)
	barrel(start_p-forward*3.7)
	game.supply(start_p-forward*1.6,"PUMP" if index<2 else "LAUNCHER")
	game.supply(end-along*5-lane*0.46,"TRAUMA KIT")
	game.supply(at(other)+along,"AMMO")
	guard("grenadier" if index!=1 else "raider",start_p+along*5,-forward)
	guard("sniper",at(top)+along*2,-along)
	guard(["sentry","raider","drone"][r.randi()%3],end-along*3+forward*3,-along)
	if Yard.hard>0.32 or r.randf()<0.22:
		guard("raider",center+lane,-along)
	if Yard.hard>0.66: guard("drone",end-along*9,-along)
	post(end+X*side*7-Z*turn*6,-X*side,6.2,AMBER)
	post(start_p+Z*turn*6-X*side*6,X*side,5,BLUE)
	var tower := end-X*side*7+Z*turn*7.6
	block(tower,Vector3(1.9,1,1.9))
	if seen:
		skin(tower,Vector3(2.36,1,2.36),"slab")
		mast(tower+U,12)
		gallery(center,len,hand,s)
	return s

func convoy(root:String,side:int,lock:Dictionary):
	var k := ascent(root,side,lock,true)
	var p := at(k)
	var truck := p+X*3.5*side
	game.wreck = {"kind":"convoy","pos":truck-X*side,"spawn":p,"gate":lock}
	game.wreck.node = game.point(truck,"wreck",Vector3(3,2.7,7.5))
	block(truck,Vector3(2.65,2.32,7.5))
	cargo(p+Z*7,0)
	crates(p-Z*6)
	guard("grenadier",p+Z*4,-side*X)
	guard("sentry",p-Z*3-side*X*4,-side*X)
	game.supply(p-side*X*2,"AMMO")
	post(truck+X*2*side+Z*7,-Z,7)
	if seen: crash(truck,side)

func hangar(h:String):
	var extension := 6.0*(int(game.digits)%5)
	var offset := -Z*extension
	if extension>0:
		flooring(-Z*11,offset-Z*10,16,"slab")
		for side in SIGN:
			var edge:Vector3 = X*side*7.86
			rail(edge-Z*11,edge+offset-Z*10)
			rail(edge-Z*11,X*side*10.9-Z*11)
			if extension>9:
				crates(X*side*5-Z*(14+extension*0.35))
				post(X*side*7-Z*13,-X*side,5,AMBER)
			if seen:
				var stripe:Vector3 = X*side*3.65+U*0.01
				beam(stripe-Z*11,stripe+offset-Z*10,0.14,0.01,"yellow")
	var door := gate(offset-Z*10,-Z,7)
	door.kind = "hangar"
	door.pos = offset-Z*9
	game.door = door
	if seen:
		var m = Make.new()
		m.color = Color("1b2733")
		m.box("metal",O,Vector3(0.55,0.4,0.18))
		m.color = Color("ffc42b")
		m.box("glow",Z*0.115,Vector3(0.43,0.265,0.049))
		m.color = Color("252527")
		m.box("paint",Z*0.14+U*0.05,Vector3(0.42,0.055,0.019))
		door.keycard = m.node()
		door.node.add_child(door.keycard)
		door.keycard.position = -Z*0.4+U*1.38
		door.keycard.rotation.y = PI
	var access := spot_at(door.pos)
	link(h,access)
	var center := spot_at(offset-Z*27)
	link(access,center,door)
	link(center,spot_at(offset-Z*36))
	frame.origin = offset
	box(Vector3(0,-2,-28),Vector3(36,2,36),"slab")
	for s in SIGN:
		box(Vector3(10.75*s,0,-10),Vector3(14.5,10,1),"red")
		box(Vector3(17.75*s,0,-28),Vector3(0.5,10,36),"wall")
		crates(Vector3(6*s,0,-21))
		cargo(Vector3(12*s,0,-32),PI/2)
		game.supply(offset+Vector3(s*4,0,-16),"TRAUMA KIT" if s<0 else "AMMO")
		post(X*s*10-Z*8,-X*s,5.6,AMBER if s<0 else BLUE)
	box(Vector3(0,0,-45.8),Vector3(36,10,0.4),"wall")
	box(Vector3(0,5.6,-10),Vector3(7,4.4,1),"red")
	box(Vector3(0,10,-28),Vector3(37,0.5,37),"wall")
	guard("walker",offset+Vector3(int(game.digits)%7-3,0,-35),Z)
	if seen: hangar_trim()
	frame = Transform3D.IDENTITY
	for s in SIGN:
		cargo(Vector3(s*7,0,7),0)
		crates(Vector3(s*8,0,-6))

func gate(p:Vector3,dir:Vector3,width:float) -> Dictionary:
	var yaw := atan2(dir.x,dir.z)
	var door := StaticBody3D.new()
	add_child(door)
	door.position = p
	door.rotation.y = yaw
	var panel := CollisionShape3D.new()
	var shape := BoxShape3D.new()
	shape.size = Vector3(width,5.6,0.48)
	panel.shape = shape
	panel.position = 2.8*U
	door.add_child(panel)
	Yard.thing(door,"blast door" if width==7 else "pass gate",{"size":shape.size,"use":true})
	var g := {"node":door,"open":false,"pos":p,"clear":false}
	gates.append(g)
	if width!=7:
		for s in SIGN:
			box(p+Z*s*4.55,Vector3(1,5.6,3.1),"wall")
		box(p+U*5.6,Vector3(1.8,0.6,12.5),"red")
	if seen: gate_face(door,width)
	return g

func release(g):
	g.open = true
	if seen:
		for mark in g.node.get_children():
			if mark is Label3D: mark.text = "OPEN"
		if g.has("keycard"): g.keycard.hide()
	Yard.did("open")

func guard(kind:String,p:Vector3,dir:Vector3):
	game.squad.deploy(kind,p,dir,r)

func deploy(entry:Vector3):
	for s in SIGN:
		rail(Z*11+X*s*7.9,entry+X*s*7.9)
	rail(entry-X*7.9,entry+X*7.9)
	var side:int = SIGN[r.randi()%2]
	cargo(entry-Z*12+X*side*4.9,PI/2)
	crates(Z*15-X*side*4.9)
	barrel(entry-Z*9+X*0.25)
	barrel(Z*13-X*0.28)
	game.supply(Z*14+X*1.3,"AMMO")
	guard("raider",entry-Z*19-X*side*1.7,Z)
	if Yard.hard>0.3: guard("drone",Z*6+X*4*side,Z)
	post(entry-Z*7-X*side*6.5,X*side,6.5,BLUE)
	post(Z*17+X*side*7.2,-X*side,7.5,AMBER)
	if seen: entry_trim(entry,side)

func cargo(p:Vector3,yaw:float):
	var id := "zombieapocalypsekit/container_"+("red" if r.randf()<0.54 else "green")
	var cargo_box = prop(id,p,yaw,2.5)
	if not seen or not cargo_box: return
	var half:float = cargo_box.size.x*0.5+0.03
	var axis := X.rotated(U,yaw)
	var across := Z.rotated(U,yaw)
	for s in SIGN:
		var face:Vector3 = p+s*axis*half
		skin(face+U*0.07,Vector3(0.11,2.36,2.39),"wall",yaw)
		for j in SIGN:
			var bar:Vector3 = face+j*across*0.79+axis*s*0.087
			beam(bar+U*0.23,bar+U*2.28,0.067,0.063,"white")
			beam(bar+U,bar+U+across*j*0.3,0.06,0.06,"yellow")
		skin(face+U*0.28+axis*s*0.066,Vector3(0.03,0.29,1.32),"yellow",yaw)
		skin(face+U*0.08+axis*s*0.071,Vector3(0.045,2.35,0.05),"steel",yaw)
		label3(self,face+U*1.77+axis*s*0.076,PI*0.5*s+yaw,"R  "+str(q.randi_range(100,999)),0.32)
	skin(p+U*2.5,Vector3(half*2.06,0.088,2.52),"ice",yaw)

func crates(p:Vector3):
	prop("scifiessentialskit/prop_crate",p,0,1.35)
	prop("scifiessentialskit/prop_crate",p+1.3*X,0.04,1.0)
	if r.randf()<0.5: prop("scifiessentialskit/prop_crate",p+1.35*U,0.08,1.0)

func barrel(p:Vector3) -> RigidBody3D:
	var body := RigidBody3D.new()
	game.add_child(body)
	body.position = p+0.47*U
	body.mass = 2.3
	body.collision_layer = 8
	body.collision_mask = 15
	var c := CylinderShape3D.new()
	c.radius = 0.295
	c.height = 0.91
	var col := CollisionShape3D.new()
	col.shape = c
	body.add_child(col)
	var base := Node3D.new()
	body.add_child(base)
	base.position = -U*0.46
	Yard.thing(base,"drum",{"size":Vector3(0.59,0.92,0.59)})
	if seen:
		var model := Lib.make("containers_storage/barrel_01",0.92)
		body.add_child(model)
		model.position = -0.46*U
	game.cans.append(body)
	return body

const AMBER = Color("ff9632")
const BLUE = Color("a3e7ff")
const Make = preload("res://kit/items_make.gd")

func rail(a:Vector3,b:Vector3):
	var line := b-a
	var solid := BoxShape3D.new()
	var dir := line.normalized()
	var right := dir.cross(U).normalized()
	solid.size = Vector3(0.14,1.05,line.length()+0.04)
	shape(solid,Transform3D(Basis(right,right.cross(dir),-dir),(a+b)*0.5+U*0.49))
	if not seen: return
	beam(a+U*0.08,b+U*0.08,0.23,0.21,"steel")
	beam(a+U*1.03,b+U*1.03,0.096,0.09,"yellow")
	beam(a+U*0.58,b+U*0.58,0.05,0.06,"steel")
	var n := ceili(a.distance_to(b)/2.35)
	for i in n+1:
		var p := a.lerp(b,float(i)/n)
		beam(p,p+U*1.025,0.11,0.115,"steel")
		if i%3==0: beam(p+U*0.8,p+U*0.92,0.125,0.13,"yellow")

func rims():
	for p in pads:
		for d in [X,Z,-X,-Z]:
			var mid:Vector3 = p+d*10.9
			if p==O and d==-Z: continue
			var clear := 0.0
			for path in paths:
				if mid.distance_to(path[0])<1 or mid.distance_to(path[1])<1: clear = path[2]*0.5
			var side:Vector3 = d.cross(U)
			if clear>0:
				for s in SIGN: rail(mid+side*s*clear,mid+side*s*10.86)
			else:
				rail(mid-side*10.86,mid+side*10.86)
				if seen: bank(mid,d,21)
	for path in paths:
		var a:Vector3 = path[0]
		var b:Vector3 = path[1]
		if a.y!=b.y: continue
		var right := a.direction_to(b).cross(U)
		if seen:
			for s in SIGN:
				var offset:Vector3 = right*s*(path[2]/2)
				bank((a+b)/2+offset,right*s,a.distance_to(b))
			if path[2]!=14 and (a.z>=-11 or a.z==b.z): tracks(a,b)

func skin(p:Vector3,size:Vector3,s,yaw:=0.0):
	box(p,size,s,yaw,"",false)

func finishes():
	var skins := {"snow":"snow/snow_01_diff","grate":"metal/metal_plate_diff#7892a1","steel":"concrete/brushed_concrete_diff#374658","red":"corrugated_metal/corrugated_iron_diff#"+livery,"slab":"concrete/concrete_diff*#a1b1c5","wall":"corrugated_metal/corrugated_iron_diff#566579","yellow":"concrete/brushed_concrete_diff#ffac28","white":"concrete/concrete_diff#edf3ff","rock":"rock_cliff/dark_rock_diff","ice":"snow/snow_02_diff","track":"snow/snow_05_diff*#a8b5ca"}
	for k in skins:
		var m = surface(skins[k],{"snow":6.8,"rock":11.0,"red":2.5,"grate":1.7,"ice":7.0,"track":2.8}.get(k,3.8))
		give(k,m)

func tracks(a:Vector3,b:Vector3):
	var right := a.direction_to(b).cross(U)
	for s in SIGN:
		var line:Vector3 = right*1.15*s+U*0.004
		beam(a+line,b+line,0.45,0.004,"track")

func model(id:String,p:Vector3,h:float,yaw:float=0.0):
	var entry:Dictionary = Lib.find(id)[0]
	var was := frame
	frame = frame*Transform3D(Basis(U,yaw).scaled(Vector3.ONE*h/entry.size[1]),p)
	prop(entry,O,0.0,0.0,"none")
	frame = was

func bank(mid:Vector3,d:Vector3,length:float):
	var lat := d.cross(U)
	var n := ceili(length/5.6)
	for i in n:
		var p := mid+lat*((i+0.5)/n-0.5)*length
		var h := q.randf_range(0.8,3.8)
		var a := p+d*3.7
		if q.randf()<0.61:
			model("pine_tree/pine_tree_lowpoly_16477725",a+d*2.1-U*1.15,8+q.randi_range(0,2)*2,q.randf()*TAU)
		boulder(a-U*1.1,Vector3(3.9,h+1.5,3.7))
		if q.randf()<0.5: boulder(p+d*0.67-U*0.37,Vector3.ONE*q.randf_range(0.7,1.32))

func boulder(p:Vector3,scale3:Vector3):
	var angle := q.randf()*TAU
	var last := []
	var n := 5
	for level in 4:
		var ring := []
		var y:float = [-8.0,0.04,0.66,0.93][level]
		for j in n:
			var v := X.rotated(U,angle+j*TAU/n+q.randf_range(-0.12,0.12))
			var pos:Vector3 = p+(v*[1.5,1.0,0.84,0.48][level]*q.randf_range(0.85,1.18)+U*(y+q.randf_range(-0.1,0.1)))*scale3
			ring.append(pos)
		for j in n:
			if level>0:
				quad("ice" if level==3 else "rock",last[j-1],last[j],ring[j],ring[j-1],0.72)
			if level==3: tri("ice",p+U*scale3.y,ring[j-1],ring[j])
		last = ring

func landscape():
	var world := WorldEnvironment.new()
	var env := Environment.new()
	world.environment = env
	add_child(world)
	env.background_mode = Environment.BG_SKY
	var sky := Sky.new()
	var sky_paint := ShaderMaterial.new()
	sky_paint.shader = preload("res://play/red_ridge/alpine.gdshader")
	sky_paint.set_shader_parameter("night",night)
	sky_paint.set_shader_parameter("shift",Vector2(game.digits.to_int()%197,game.digits.to_int()%59))
	sky.radiance_size = Sky.RADIANCE_SIZE_64
	sky.sky_material = sky_paint
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("7f9ee7" if night else "bfd5ff")
	env.ambient_light_energy = 0.42 if night else 0.59
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_white = 4.0
	env.tonemap_exposure = 1.18 if night else 1.02
	env.fog_enabled = true
	env.fog_light_color = Color("536687" if night else "b2c9e4")
	env.fog_density = 0.0064 if night else 0.0036
	env.fog_sky_affect = 0.18
	env.glow_enabled = true
	env.glow_intensity = 0.48
	env.glow_bloom = 0.014
	var sun := DirectionalLight3D.new()
	add_child(sun)
	sun.rotation = Vector3(-0.59,q.randf_range(0.4,1.4)*SIGN[q.randi()%2],0)
	sun.light_color = Color("9ab6ff" if night else "ffdfae")
	sun.light_energy = 0.48 if night else 2.4
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 49
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	distant = true
	for i in 32:
		var d := Z.rotated(U,i*TAU/32)
		mountain(d*q.randf_range(213,281)-U*26,q.randf_range(63,154))
	distant = false
	skin(Vector3(0,-26,0),Vector3(720,8,720),"ice")
	for p in pads:
		skin(p-U*21,Vector3(21.7,17,21.7),"rock")
	for way in paths:
		var a:Vector3 = way[0]
		var b:Vector3 = way[1]
		var mid := (a+b)*0.5
		skin(Vector3(mid.x,-20,mid.z),Vector3(way[2]-0.12,18+minf(a.y,b.y),Vector2(a.x-b.x,a.z-b.z).length()),"rock",atan2(a.x-b.x,a.z-b.z))

func mountain(center:Vector3,h:float):
	var peak := center+U*h+X*q.randf_range(-21,21)
	var rows := []
	for j in range(7):
		var ring := []
		for i in 11:
			var v := Z.rotated(U,TAU*i/11)
			var dx := 1.0-j*0.14
			var vtx := peak.lerp(center+v*89,dx)+U*q.randf_range(-9,8)+v*q.randf_range(-9,11)
			ring.append(vtx)
		for i in 11:
			if j:
				for fac in [[rows[i-1],rows[i],ring[i]],[rows[i-1],ring[i],ring[i-1]]]:
					var normal:Vector3 = (fac[1]-fac[0]).cross(fac[2]-fac[0]).normalized()
					tri("ice" if normal.y>0.51 or (j>4 and normal.y>0.32) else "rock",fac[0],fac[1],fac[2])
			if j==6: tri("ice",ring[i-1],ring[i],peak)
		rows = ring


func post(p:Vector3,dir:Vector3,h:=6.0,tone:=BLUE):
	block(p,Vector3(0.38,h,0.38))
	if not seen: return
	turned(p,[[0.32,0],[0.32,0.45],[0.18,0.56],[0.102,h],[0.06,h+0.08]],"steel",8,false)
	var side := dir.cross(U)
	var top := p+U*h
	beam(top-side*0.95,top+side*0.95,0.14,0.15,"steel")
	for i in SIGN:
		var light:Vector3 = top+side*0.48*i
		beam(light+dir*0.1,light+dir*0.51-U*0.19,0.84,0.61,"steel")
		beam(light+dir*0.512-U*0.19,light+dir*0.54-U*0.203,0.72,0.47,glow(tone,4))
	for j in 3:
		turned(p+U*(0.55+j*0.35),[[0.185,0],[0.17,0.18]],"yellow",8,false)
	lamp(top+dir*1.8-U*0.65,tone,6.7 if night else 2.2,12.5)

func label3(parent:Node3D,p:Vector3,yaw:float,text:String,h:float,c:=Color("ffedd1")):
	var l := Label3D.new()
	l.font = Lib.font("fonts/anton-regular")
	l.font_size = 112
	l.outline_size = 0
	l.pixel_size = h/104
	l.text = text
	l.modulate = c
	l.position = frame*p if parent==self else p
	l.rotation.y = yaw
	l.double_sided = false
	l.shaded = false
	l.visibility_range_end = 85
	parent.add_child(l)
	return l

func mast(p:Vector3,height:float):
	for n in 4:
		var d := (X+Z).rotated(U,n*PI/2)
		var e := d.rotated(U,PI/2)
		beam(p+d,p+d*0.27+U*height,0.16,0.16,"steel")
		for i in 8:
			var low := float(i)/8
			var high := float(i+1)/8
			var a := p+U*height*low
			var b := p+U*height*high
			var ra := 1-0.73*low
			var rb := 1-0.73*high
			beam(a+d*ra,a+e*ra,0.09,0.1,"white")
			beam(a+d*ra,b+e*rb,0.115,0.108,"red" if i%4<2 else "white")
			beam(a+e*ra,b+d*rb,0.115,0.108,"red" if i%4<2 else "white")
	turned(p+U*height,[[0.3,0],[0.08,3.5]],"steel",8,false)
	skin(p+U*(height+3.5),Vector3(0.33,0.45,0.33),glow(Color("ff2003"),6))
	model("cyberpunkgamekit/antenna_e4ed",p+U*(height-3)+Z*0.7,3.9,-2.6)

func entry_trim(entry,side):
	mast(Z*15-X*side*9.9-U*3,16)
	for i in SIGN:
		for j in 4:
			var p:Vector3 = X*i*7.2+Z*(19+4*j)
			skin(p,Vector3(0.18,1.55,0.18),"red")
			skin(p+U*1.27,Vector3(0.2,0.17,0.2),"white")
			skin(p+U*1.54,Vector3(0.18,0.15,0.18),glow(AMBER,2))
	bank(entry,Z,15)

func pass_trim(a,b,side):
	for s in SIGN:
		var off:Vector3 = Z*s*5.6
		post(b+off+side*X,-s*Z,5,AMBER)
		if not seen: continue
		for j in 4:
			var pos:Vector3 = a.lerp(b,(j+0.5)/4.0)+off
			boulder(pos-U*1.1,Vector3(1.6,1.4,1.2))

func hangar_trim():
	for i in SIGN:
		var p:Vector3 = X*i*13.6
		mast(p-Z*17+U*10.5,16 if i==-1 else 11)
		for j in [4.0,8.9,13.8,17.6]:
			skin(Vector3(j*i,0,-9.45),Vector3(0.39,10.4,0.62),"steel")
			skin(Vector3(j*i,0,-9.33),Vector3(0.62,1.9,0.8),"slab")
		for j in 3:
			skin(Vector3(i*11,1.7+j*2.85,-9.47),Vector3(14,0.16,0.21),"steel")
		for j in 6:
			skin(Vector3((4.9+1.48*j)*i,7.9,-9.44),Vector3(1.32,1.23,0.17),"steel")
			skin(Vector3((4.9+1.48*j)*i,8.02,-9.34),Vector3(1.14,0.98,0.025),glow(Color("ffbc68") if j%3==0 else Color("436581"),0.93))
		label3(self,Vector3(i*6.5,4,-9.27),0,"07" if i>0 else "RR",2.6)
		skin(Vector3(i*11,0,-9.49),Vector3(14,0.84,0.36),"slab")
		skin(Vector3(i*6.5,6.1,-9.42),Vector3(4.8,0.58,0.2),"white")
		for j in 4:
			var z := -17-j*7
			skin(Vector3(17.25*i,0,z),Vector3(0.8,10,0.64),"steel")
			beam(Vector3(i*17,6.9,z),Vector3(i*13,9.7,z),0.5,0.58,"steel")
			skin(Vector3(i*6,9.71,z),Vector3(5,0.15,0.59),glow(BLUE))
			lamp(Vector3(i*6,8.5,z),AMBER if j==3 else BLUE,4.7,13)
			skin(Vector3(i*9,0.005,z),Vector3(0.24,0.005,6.1),"yellow")
		skin(Vector3(i*14.5,6.2,-28),Vector3(6,0.27,34),"grate")
		for j in 12:
			beam(Vector3(i*11.6,6.4,-44+j*2.8),Vector3(i*11.6,7.6,-44+j*2.8),0.09,0.08,"yellow")
		beam(Vector3(i*11.6,7.6,-44),Vector3(i*11.6,7.6,-13),0.1,0.1,"yellow")
	skin(Vector3(0,10,-10),Vector3(37.6,0.72,1.75),"steel")
	skin(Vector3(0,10.7,-10),Vector3(37.7,0.19,1.8),"ice")
	skin(Vector3(0,6.0,-9.26),Vector3(8.8,3.28,0.52),"steel")
	label3(self,Vector3(0,7.6,-8.95),0,"HANGAR",1.75)
	skin(Vector3(0,5.66,-9.1),Vector3(8.7,0.36,2.6),"steel")
	skin(Vector3(0,5.59,-8.18),Vector3(6.8,0.27,0.2),glow(BLUE,3))
	lamp(Vector3(0,5,-7.4),BLUE,4.6,8)
	label3(self,Vector3(0,5.1,-45.4),0,"07",7.0)
	for i in 4:
		beam(Vector3(-17,9.6,-17-i*7),Vector3(17,9.6,-17-i*7),0.47,0.52,"steel")
	skin(Vector3(0,9,-31),Vector3(35,0.8,1.5),"yellow")
	for j in range(-12,13):
		beam(Vector3(j,9,-30.23),Vector3(j+0.41,9.81,-30.23),0.06,0.41,"steel")

func gate_face(n,w):
	var m = Make.new()
	m.color = Color("3b4654")
	m.box("metal",U*2.8,Vector3(w,5.6,0.48))
	for i in 15:
		m.color = Color("5d6973")
		m.box("metal",U*(0.17+i*0.37),Vector3(w-0.07,0.346,0.56))
	for i in SIGN:
		for j in range(-4,5):
			m.color = Color("fac046")
			var origin:Vector3 = X*j*0.65+Z*i*0.29+U*0.45
			m.box("paint",Transform3D(Basis(Z,-0.38),origin),Vector3(0.3,0.78,0.028))
		m.color = Color("272f39")
		m.box("metal",Vector3(0,2.26,i*0.29),Vector3(2.8,1.0,0.08))
		label3(n,Vector3(0,2.27,i*0.345),0 if i==1 else PI,"LOCKED",0.67,AMBER)
	n.add_child(m.node())


func gallery(p,l,h,s):
	for i in SIGN:
		var off:Vector3 = Z*i*(l*0.5+0.15)
		skin(p+off+Vector3(3*h,3.26,0),Vector3(7.8,0.83,0.48),"red")
		label3(self,p+off+Vector3(3*h,3.66,0.26*i),0 if i>0 else PI,s.kind,0.68)
		for j in [-0.54,6.6]:
			skin(p+off+X*j*h,Vector3(0.63,3.6,0.51),"steel")
			skin(p+off+X*j*h,Vector3(0.68,1.1,0.58),"yellow")
		beam(p+Z*l*0.5+X*h*(3.4+i*1.17),p-Z*l*0.5+X*h*(3.4+i*1.17),0.75,0.02,"grate")
	for j in range(1,5):
		var c:Vector3 = p+Z*(j/5.0-0.5)*l+X*3.1*h
		skin(c+U*3.54,Vector3(3.2,0.12,0.42),glow(AMBER if j%2==0 else BLUE))
		lamp(c+U*3.4,AMBER if j%2==0 else BLUE,2.0,5.8)
	for i in SIGN:
		beam(p+X*h*6.24+Z*i*l/2+U*2.0,p+X*h*6.24-Z*i*l/2+U*2.0,0.16,0.27,"red")


func crash(p,side):
	var truck := Lib.make("truck/supply_truck_mk_1_6671c502",2.6)
	add_child(truck)
	truck.position = p-0.18*U
	truck.rotation = Vector3(0.04,0.07,-0.23*side)
	for i in 3:
		flame(p+Vector3(0.3*i,0.94,-3.6+i*0.58),3.1)
	lamp(p+U*1.8-Z*3,AMBER,5.3)
	model("containers_storage/barrel_01",p-X*1.7*side+Z*2,0.88)
	var radio:Vector3 = p-X*1.46*side
	skin(radio+U*0.7,Vector3(0.45,0.75,1.24),"steel")
	skin(radio+U*0.81-X*side*0.23,Vector3(0.05,0.54,1.0),glow(BLUE))
	label3(self,radio+U*1.1-X*side*0.266,-side*PI/2,"REC",0.37,Color("153859"))

func loot(n,k):
	var id:String = {"TRAUMA KIT":"apparel_personal_items/medical_box","AMMO":"scifiessentialskit/prop_ammo","PUMP":"survival/shotgun_2","LAUNCHER":"toonshootergamekit/grenade_launcher"}[k]
	var h:float = {"TRAUMA KIT":0.16,"AMMO":0.39,"PUMP":0.23,"LAUNCHER":0.42}[k]
	var m = Lib.make(id,h)
	n.add_child(m)
	var color := Color("43ffc1") if k=="TRAUMA KIT" else Color("ffd258")
	var ring = Make.new()
	ring.color = color
	ring.ring("glow",U*0.033,0.61,0.017)
	n.add_child(ring.node())
	lamp(n.position+U*0.37,color,0.83,2.1)
	var tag = label3(n,U*(h+0.41),0,"+" if k=="TRAUMA KIT" else k,0.38 if k=="TRAUMA KIT" else 0.18,color)
	tag.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	tag.visibility_range_end = 14

func machinery(o,side,turn):
	o.chest.rotation.y = -side*PI/2
	o.machine.rotation.y = 0 if turn<0 else PI
	var casebody = Make.new()
	casebody.color = Color("344350")
	casebody.box("metal",U*0.42,Vector3(1.51,0.84,1.34))
	casebody.color = Color("f89215")
	for i in SIGN:
		casebody.box("paint",X*i*0.61+U*0.42,Vector3(0.14,0.86,1.4))
	o.chest.add_child(casebody.node())
	o.cell = Lib.make("scifiessentialskit/prop_barrel2_closed",0.52)
	o.cell.position.y = 0.84
	o.chest.add_child(o.cell)
	var cover = Make.new()
	cover.color = Color("e39227")
	cover.box("metal",Z*0.68+U*0.3,Vector3(1.54,0.62,1.4))
	cover.color = Color("efe3bd")
	cover.box("paint",Z*0.68+U*0.61,Vector3(0.29,0.04,1.44))
	o.lid = cover.node()
	o.chest.add_child(o.lid)
	o.lid.position = U*0.83-Z*0.68
	label3(o.chest,U*0.42+Z*0.686,0,o.kind,0.24)
	var gen = Lib.make("generator/generator_1cc720c2",1.52)
	o.machine.add_child(gen)
	gen.position = U*0.2
	var base = Make.new()
	base.color = Color("404550")
	base.box("metal",U*0.12,Vector3(3.67,0.24,1.93))
	base.box("metal",U*1.36+Z*0.88,Vector3(0.88,0.93,0.15))
	base.color = Color("ffae21")
	for i in SIGN:
		base.box("paint",X*i*1.83+U*1.22,Vector3(0.17,2.44,1.9))
	base.box("metal",U*2.37,Vector3(3.8,0.42,1.87))
	o.machine.add_child(base.node())
	label3(o.machine,U*2.36+Z*0.95,0,o.kind+"  /  POWER",0.34)
	o.wheel = Lib.make("valve/valve_9fe11064",0.15)
	o.machine.add_child(o.wheel)
	o.wheel.position = U*1.45+Z*0.96
	o.wheel.rotation.x = PI/2
	var beacon = Make.new()
	beacon.color = Color("ff4918")
	beacon.box("glow",U*1.1+Z*0.99,Vector3(0.52,0.118,0.05))
	o.red = beacon.node()
	o.machine.add_child(o.red)
	lamp(o.gen-Z*turn*2+U*2.9,BLUE,2.8,6)

func open_case(o):
	if seen: o.lid.rotation.x = -1.63

func eject(o):
	var body = o.spent
	if body.position.distance_to(o.gen)<3.5:
		body.apply_impulse(X*6.1+U*10.5,U*0.27)
	if seen:
		o.cell.reparent(o.machine)
		o.cell.position = X*1.27+U*0.24+Z*0.75
		o.cell.show()

func light_up(o):
	if not seen: return
	o.red.hide()
	var beacon = Make.new()
	beacon.color = Color("38ffaf")
	beacon.box("glow",U*1.1+Z*0.99,Vector3(0.52,0.118,0.05))
	o.machine.add_child(beacon.node())

func _physics_process(dt):
	for g in gates:
		if g.open and g.node.position.y<g.pos.y+5.55:
			g.node.position.y = minf(g.pos.y+5.55,g.node.position.y+dt*5.8)
			g.clear = g.node.position.y-g.pos.y>2.0


func _meshes(n:Node,t:=Transform3D(),root:=true) -> Array:
	var parts := super._meshes(n,t,root)
	if not root or parts.size()<4: return parts
	var groups := {}
	for part in parts:
		var source:MeshInstance3D = part[0]
		for i in source.mesh.get_surface_count():
			var material := source.get_active_material(i)
			if not groups.has(material):
				var batch := SurfaceTool.new()
				batch.begin(Mesh.PRIMITIVE_TRIANGLES)
				batch.set_material(material)
				groups[material] = batch
			groups[material].append_from(source.mesh,i,part[1])
	var instances := []
	for batch in groups.values():
		var joined := MeshInstance3D.new()
		joined.mesh = batch.commit()
		n.add_child(joined)
		instances.append([joined,Transform3D.IDENTITY])
	return instances
