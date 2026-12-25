extends RefCounted

var world
var solids = StaticBody3D.new()

func box(parent, center, size, angle=0.0):
	var s = CollisionShape3D.new()
	var block = BoxShape3D.new()
	block.size = size
	s.shape = block
	s.rotation.x = angle
	s.position = center
	parent.add_child(s)
	return s

func slab(parent, center, size):
	var part = StaticBody3D.new()
	parent.add_child(part)
	part.position = center
	box(part,Vector3.ZERO,size)
	return part

func build(g):
	world = g
	g.add_child(solids)
	for room in g.rooms:
		box(solids,room.p+Vector3.DOWN*0.4,Vector3(13.6,0.8,13.6))
		box(solids,room.p+Vector3.UP*room.height,Vector3(14,0.4,14))
		for k in 4:
			var c = room.cell + g.plan.DIR[k]
			var connected = room.links.has(g.plan.cells.get(c,-1))
			var rot = Basis(Vector3.UP,-k*PI/2)
			for sign in [-1,1] if connected else [0]:
				var w = 4.1 if connected else 14.0
				var s = box(solids,room.p+rot*Vector3(4.75*sign,5,-7.0),Vector3(w,11,0.4))
				s.basis = rot
			if not connected:
				var inner = 5.06 if room.motif in ["garden","kiln","works","choir","archive"] else 5.72
				var s = box(solids,room.p+rot*Vector3(0,1.68,-inner-0.63),Vector3(8.3,3.36,1.26))
				s.basis = rot
			if connected:
				var s = box(solids,room.p+rot*Vector3(0,8.2,-7.0),Vector3(5.5,6,0.4))
				s.basis = rot
			var bevel = box(solids,room.p+rot*Vector3(4.87,5,-4.87),Vector3(4.32,11,2.52))
			bevel.basis = rot*Basis(Vector3.UP,-PI/4)
		if room.prize in [0,1,2,3,4,7]:
			room.plinth = slab(g,room.p+Vector3.UP*0.42,Vector3(1.32,0.84,1.32))
		Yard.spot(room.title,room.p,2.3)
	for e in g.edges:
		link(e)
		roads(e)

func ramp(parent, start, finish, dy):
	var angle = -atan2(dy,finish-start)
	var c = Vector3(0,dy/2,(start+finish)/2)
	box(parent,c + Vector3.DOWN.rotated(Vector3.RIGHT,angle)*0.25,Vector3(5.5,0.5,Vector2(dy,finish-start).length()),angle)

func link(e):
	var root = e.node
	world.add_child(root)
	var fixed = StaticBody3D.new()
	root.add_child(fixed)
	var rise = e.b.y - e.a.y
	for side in [-1,1]:
		box(fixed,Vector3(2.97*side,2,5.4),Vector3(0.55,16,11))
	box(fixed,Vector3(0,maxf(rise,0)+5.6,5.4),Vector3(5.6,0.4,11))
	if e.lock in [-1,7,8]:
		ramp(fixed,0.0,10.8,rise)
		if e.lock in [7,8]:
			e.door = slab(root,Vector3(0,rise*0.5+2.4,5.4),Vector3(5.5,5.4,0.55))
	elif e.lock in [0,6,9]:
		box(fixed,Vector3(0,-0.35,1.55),Vector3(5.5,0.7,3.1))
		box(fixed,Vector3(0,rise-2.7,9.35),Vector3(5.5,5.4,3.3))
		if e.lock == 9:
			e.lift = slab(root,Vector3(0,-0.32,5.4),Vector3(5.5,0.64,4.6))
		else:
			box(fixed,Vector3(0,-0.35,5.4),Vector3(5.5,0.7,4.6))
			e.deck = StaticBody3D.new()
			root.add_child(e.deck)
			ramp(e.deck,0.3,7.7,rise)
			e.deck.collision_layer = 0
	elif e.lock in [2,3]:
		ramp(fixed,0.0,10.8,0.0)
		var y = 0.96 if e.lock == 2 else 0.0
		e.door = slab(root,Vector3(0,2.7+y,5.4),Vector3(5.5,5.4,1.45))
	else:
		for z in [0.85,9.95]:
			box(fixed,Vector3(0,-0.45,z),Vector3(5.5,0.9,1.7))
		e.curtain = slab(root,Vector3(0,2.6,9.17),Vector3(5.5,5.4,0.25))
		e.deck = slab(root,Vector3(0,-0.22,5.4),Vector3(5.5,0.44,7.4))
		e.deck.collision_layer = 0
	if e.lock != -1:
		var what = (world.plan.TOOLS+["Chorus seal","Bronze latch","Lift"])[e.lock]
		Yard.thing(root,what,{"use":true,"size":Vector3(4,3,1)})

func roads(e):
	var a = world.rooms[e.i].title
	var b = world.rooms[e.j].title
	var left = a+"/"+b
	var right = b+"/"+a
	Yard.spot(left,e.a,1.9)
	Yard.spot(right,e.b,1.9)
	Yard.road(a,left)
	Yard.road(b,right)
	var how = "walk"
	if e.lock in [0,1]: how = "jump"
	if e.lock in [6,9]: how = "ride"
	Yard.road(left,right,how,world.passable.bind(e))

