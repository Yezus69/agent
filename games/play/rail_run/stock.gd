extends Node3D

const Make = preload("res://kit/items_make.gd")
const PEOPLE = "ultimate_animated_characters/"
const ANIMALS = "ultimate_animated_animals/"
const INK := Color("252137")
const STEEL := Color("3a4150")
const BRASS := Color("f4b957")
const RED := Color("ba3631")
const CREAM := Color("ffe4ad")
const TEAL := Color("23505b")
const OAK := Color("94472b")
const GLOW := Color("ffcb61")
var g
var r := RandomNumberGenerator.new()
var scribe: Font
var decks := []
var sides := []
var levers := {}
var wheels := []
var slab: Node3D
var dial: Node3D
var strongbox: Node3D
var seal: Node3D
var pendant: Node3D
var hook: Node3D
var batches := {}
var sources := {}
var palette := [TEAL,RED,Color("33705c"),Color("693043")]

func prop(parent: Node3D, id: String, p: Vector3, height := 0.0, yaw := 0.0) -> Node3D:
	if parent.has_meta("batch") and not id.begins_with(PEOPLE) and not id.begins_with(ANIMALS) and not id.ends_with("/woodlog"):
		batch(parent,id,p,height,yaw)
		return null
	var n := Lib.make(id,height)
	n.position = p
	n.rotation.y = yaw
	parent.add_child(n)
	return n

func batch(parent: Node3D, id: String, p: Vector3, height: float, yaw: float) -> void:
	if not sources.has(id):
		var scene := Lib.make(id)
		var parts := []
		var dims := Lib.size(scene)
		for mi in scene.find_children("*","MeshInstance3D",true,false):
			var t := Transform3D.IDENTITY
			var up: Node3D = mi
			while up!=scene:
				t = up.transform*t
				up = up.get_parent()
			parts.append([mi.mesh,t,mi.material_override])
		sources[id] = [parts,dims.y]
		scene.free()
	if not batches.has(parent):
		batches[parent] = {}
	if not batches[parent].has(id):
		batches[parent][id] = []
	var scale_ := height/float(sources[id][1]) if height>0 else 1.0
	batches[parent][id].append(Transform3D(Basis(Vector3.UP,yaw).scaled(Vector3.ONE*scale_),p))

func commit_batches() -> void:
	for parent in batches:
		for id in batches[parent]:
			var items: Array = batches[parent][id]
			for piece in sources[id][0]:
				var multi := MultiMesh.new()
				multi.transform_format = MultiMesh.TRANSFORM_3D
				multi.mesh = piece[0]
				multi.instance_count = items.size()
				for j in items.size():
					multi.set_instance_transform(j,items[j]*piece[1])
				var n := MultiMeshInstance3D.new()
				n.multimesh = multi
				n.material_override = piece[2]
				n.visibility_range_end = 74
				parent.add_child(n)
	batches.clear()
	sources.clear()

func node(parent: Node3D, p := Vector3.ZERO, yaw := 0.0) -> Node3D:
	var n := Node3D.new()
	n.position = p
	n.rotation.y = yaw
	parent.add_child(n)
	return n

func plate(parent: Node3D, word: String, p: Vector3, scale_: float, color := CREAM, yaw := 0.0) -> Label3D:
	var l := Label3D.new()
	l.font = scribe
	l.text = word
	l.font_size = 48
	l.pixel_size = scale_/48.0
	l.modulate = color
	l.outline_size = 6
	l.outline_modulate = INK
	l.position = p
	l.rotation.y = yaw
	l.double_sided = false
	parent.add_child(l)
	return l

func box(m, stuff: String, color: Color, p, sx: float, sy: float, sz: float) -> void:
	m.color = color
	m.box(stuff,p,Vector3(sx,sy,sz),0.018)

func rod(m, color: Color, p: Vector3, q: Vector3, rad: float, stuff := "metal") -> void:
	m.color = color
	m.tube(stuff,p,q,rad,8)

func stamp(parent: Node3D, m, at := Vector3.ZERO) -> MeshInstance3D:
	var mesh: MeshInstance3D = m.node()
	parent.add_child(mesh)
	mesh.position = at
	return mesh

func board(parent: Node3D, at: Vector3, dim: Vector3, mat: Material) -> MeshInstance3D:
	var n := MeshInstance3D.new()
	n.mesh = BoxMesh.new()
	n.mesh.size = dim
	n.material_override = mat
	n.position = at
	parent.add_child(n)
	return n

func lamp(parent: Node3D, p: Vector3, reach: float, power: float, tone := Color("ffb565")) -> OmniLight3D:
	var l := OmniLight3D.new()
	l.position = p
	l.omni_range = reach
	l.light_color = tone
	l.light_energy = power
	l.distance_fade_enabled = true
	l.distance_fade_begin = 15
	l.distance_fade_length = 6
	parent.add_child(l)
	return l

func trains() -> void:
	scribe = Lib.font("fonts/rye-regular")
	var start := r.randi_range(0,3)
	for c in g.cars:
		var layer := node(c.ground)
		c.layer = layer
		layer.set_meta("batch",true)
		decks.append(layer)
		var shade: Color = palette[(c.i+start)%4]
		var m := Make.new()
		var a: float = c.a
		var b: float = c.b
		var p: float = c.m
		var y: float = c.y
		var mat := Lib.surface("planks/brown_planks_05_diff_painted",null,1.7).duplicate() as StandardMaterial3D
		mat.albedo_color = [Color("bb8767"),Color("dab385"),Color("b48067")][c.i%3]
		board(layer,g.point(p,0,-0.125),Vector3(4.5,0.25,c.len),mat)
		box(m,"metal",INK,g.point(p,0,-0.48),4.0,0.53,c.len-0.12)
		for side in [-1,1]:
			var x: float = side*2.16
			box(m,"metal",shade,g.point(p,x,-0.26),0.2,0.56,c.len)
			box(m,"metal",BRASS,g.point(p,x,-0.09),0.22,0.08,c.len)
			box(m,"metal",STEEL,g.point(p,x,0.016),0.19,0.05,c.len)
			for end in [a+0.12,b-0.12]:
				box(m,"metal",STEEL,g.point(end,0,-0.11),4.53,0.28,0.23)
				box(m,"paint",BRASS,g.point(end,0,0.039),3.75,0.022,0.09)
				box(m,"metal",INK,g.point(end,x*0.62,-0.46),0.48,0.38,0.72)
			for end in [a+2.5,b-2.5]:
				box(m,"metal",STEEL,g.point(end,side*1.51,-0.91),0.34,0.37,3.0)
				for d in [-0.91,0.91]:
					rod(m,INK,g.point(end+d,x*0.54,-1.17),g.point(end+d,x*0.72,-1.17),0.59)
					rod(m,STEEL,g.point(end+d,x*0.72,-1.17),g.point(end+d,x*0.77,-1.17),0.29)
		if c.kind=="Crane":
			var bridge := Make.new()
			box(bridge,"metal",STEEL,g.point(a-c.gap*0.5,0,-0.11),1.96,0.22,c.gap)
			stamp(g.rear,bridge)
		elif c.i>0:
			box(m,"metal",INK,g.point(a-c.gap*0.5,0,-0.48),0.5,0.4,c.gap+0.15)
			if c.kind=="Bullion":
				box(m,"metal",STEEL,g.point(a-c.gap*0.5,0,-0.1),2.59,0.2,c.gap)
			elif not c.jump and c.kind!="Coal":
				box(m,"metal",STEEL,g.point(a-c.gap*0.5,0,y-0.1),1.95,0.2,c.gap)
				for side in [-1,1]:
					box(m,"paint",BRASS,g.point(a-c.gap*0.5,0.89*side,y+0.01),0.1,0.02,c.gap)
		if c.jump:
			for j in range(-3,4):
				box(m,"paint",RED,g.point(a+0.13,j*0.53,y+0.05),0.27,0.03,0.18)
		if c.room:
			cabin(c,m,shade)
		elif y>0:
			box(m,"wood",shade,g.point(p,0,1.45),4.32,2.9,c.len)
			for side in [-1,1]:
				box(m,"metal",STEEL,g.point(a-0.02,side*2.0,1.4),0.19,3.0,0.14)
				box(m,"metal",BRASS,g.point(a-0.025,side*0.92,1.4),0.06,2.9,0.08)
			plate(layer,c.kind.to_upper(),g.point(a-0.06,0,2.44),0.32)
		if y>0:
			if c.kind=="Express":
				c.roof = Make.new()
				var low = m
				m = c.roof
				c.low = low
			box(m,"metal",STEEL,g.point(p,0,y-0.145),4.5,0.29,c.len)
			box(m,"wood",Color("ba7542"),g.point(p,0,y+0.012),1.18,0.045,c.len)
			for side in [-1,1]:
				box(m,"metal",shade,g.point(p,2.12*side,y+0.02),0.24,0.08,c.len)
			for j in int(c.len):
				var t: float = a+j+0.5
				box(m,"metal",INK,g.point(t,0,y+0.037),1.19,0.018,0.024)
				for side in [-1,1]:
					box(m,"metal",INK,g.point(t,1.4*side,y+0.02),1.54,0.064,0.09)
					box(m,"gold",BRASS,g.point(t,side*0.57,y+0.04),0.065,0.035,0.065)
		if c.kind=="Express":
			c.roof = stamp(layer,m)
			m = c.low
			c.erase("low")
			for hatch in g.hatches:
				var t: Node3D = hatch.node
				var lid := Make.new()
				box(lid,"metal",INK,Vector3.UP*3.21,1.48,0.13,1.68)
				box(lid,"paint",TEAL,Vector3.UP*3.29,1.36,0.07,1.56)
				for u in [-0.57,0.57]:
					box(lid,"gold",BRASS,Vector3(u,3.34,0),0.11,0.07,1.54)
				stamp(t,lid)
				var label := plate(t,"HATCH",Vector3.UP*3.355,0.26)
				label.rotation.x = -PI/2
				var x: float = signf(t.position.x)*1.84
				for z in [-0.5,0.5]:
					rod(m,BRASS,Vector3(x,0,t.position.z+z),Vector3(x,2.89,t.position.z+z),0.07)
				for rung in 8:
					rod(m,CREAM,Vector3(x,rung*0.35+0.24,t.position.z-0.52),Vector3(x,rung*0.35+0.24,t.position.z+0.52),0.06)
			for j in 3:
				var sec := p-3.0+j*3.0
				box(m,"glow",GLOW,g.point(sec,0,2.72),0.34,0.11,0.36)
				lamp(layer,g.point(sec,0,2.35),5.7,1.7)
				prop(layer,"fantasy_props_megakit/barrel",g.point(sec,1.54*c.side),1.1)
		fittings(c,m,shade)
		stamp(layer,m)
	for body in g.boxes:
		prop(body,"dungeon_remastered/barrel_small" if body.get_meta("keg") else "ultimate_modular_ruins/crate",Vector3.DOWN*0.295,0.59)
	for n in g.food:
		var m := Make.new()
		box(m,"wood",OAK,Vector3.DOWN*0.41,0.6,0.82,0.6)
		box(m,"paint",RED,Vector3.UP*0.18,0.55,0.36,0.43)
		box(m,"glow",CREAM,Vector3(0,0.18,0.22),0.24,0.08,0.02)
		box(m,"glow",CREAM,Vector3(0,0.18,0.22),0.08,0.24,0.02)
		stamp(n,m)
	mechanisms()


func cabin(c: Dictionary, m, shade: Color) -> void:
	var layer: Node3D = c.layer
	var a: float = c.a
	var b: float = c.b
	for side in [-1,1]:
		var x: float = 2.2*side
		var skin := Make.new()
		box(skin,"wood",shade,g.point(c.m,x,0.48),0.16,0.96,c.len-0.44)
		box(skin,"wood",shade,g.point(c.m,x,2.6),0.16,0.55,c.len-0.44)
		for y in [0.23,0.89,2.33,2.7]:
			box(skin,"gold",BRASS,g.point(c.m,x,y),0.21,0.067,c.len-0.42)
		for j in 9:
			var st: float = lerpf(a+0.45,b-0.45,j/8.0)
			box(skin,"wood",OAK,g.point(st,x,1.57),0.18,1.5,0.24)
			box(skin,"paint",CREAM,g.point(st,x,1.57),0.2,1.5,0.09)
		for j in 8:
			var st: float = lerpf(a+0.45,b-0.45,(j+0.5)/8.0)
			box(skin,"wood",OAK,g.point(st,x*0.985,0.94),0.28,0.08,(c.len-1)/8)
			box(skin,"paint",BRASS,g.point(st,x,2.02),0.07,0.045,(c.len-1)/8)
		sides.append([stamp(layer,skin),side,c])
		for st in [a+0.35,b-0.35]:
			box(m,"wood",shade,g.point(st,1.62*side,1.44),1.18,2.87,0.21)
			box(m,"paint",CREAM,g.point(st,1.045*side,1.34),0.11,2.68,0.26)
			box(m,"metal",BRASS,g.point(st,1.14*side,1.35),0.047,2.7,0.23)
			for hgt in [0.13,0.99,2.55]:
				box(m,"gold",BRASS,g.point(st,1.68*side,hgt),1.04,0.063,0.24)
			prop(layer,"halloween_bits/lantern_standing",g.point(st+(-0.24 if st<a+2 else 0.24),side*1.58,1.59),0.43)
			box(m,"wood",OAK,g.point(st,side*1.58,1.55),0.44,0.09,0.8)
	for st in [a+0.35,b-0.35]:
		box(m,"wood",shade,g.point(st,0,2.65),2.14,0.42,0.24)
		plate(layer,c.kind.to_upper(),g.point(st-0.14,0,2.65),0.24)
		plate(layer,c.kind.to_upper(),g.point(st+0.14,0,2.65),0.24,CREAM,PI)
	if c.kind!="Express":
		box(m,"metal",INK,g.point(c.m,0,3.0),4.67,0.31,c.len-0.35)
		for j in 6:
			var st: float = lerpf(a+1,b-1,j/5.0)
			box(m,"wood",OAK,g.point(st,0,2.79),4.35,0.14,0.15)
			box(m,"gold",BRASS,g.point(st,0,2.7),0.5,0.1,0.53)
			box(m,"glow",GLOW,g.point(st,0,2.62),0.34,0.11,0.36)
			if j%2:
				lamp(layer,g.point(st,0,2.35),5.8,2.05)
	if c.kind in ["Sleeper","Dining","Engine"]:
		box(m,"cloth",RED.darkened(0.25),g.point(c.m,0,0.01),1.68,0.034,c.len-1)
		for side in [-1,1]:
			for x in [0.71,0.79]:
				box(m,"cloth",BRASS,g.point(c.m,side*x,0.035),0.032,0.016,c.len-1)

func fittings(c: Dictionary, m, shade: Color) -> void:
	var layer: Node3D = c.layer
	for it in c.blocks:
		var p: Vector3 = it[0]
		var dim: Vector3 = it[1]
		var side := signf(p.x)
		match it[2]:
			"rail":
				for j in [-1,1]:
					rod(m,STEEL,p+Vector3(0,0,j*1.2),p+Vector3(0,0.91,j*1.2),0.062)
				for ht in [0.42,0.9]:
					rod(m,BRASS,p+Vector3(0,ht,-1.2),p+Vector3(0,ht,1.2),0.045)
			"stack":
				var id := "ultimate_modular_ruins/crate" if p.x>0 else "fantasy_props_megakit/barrel"
				for j in [-1,1]:
					prop(layer,id,p+Vector3(0,0,j*0.57),1.08,0.04*j)
				for y in [0.68,0.89]:
					for side_ in [-1,1]:
						box(m,"metal",STEEL,p+Vector3(0.53*side_,y,0),0.05,0.06,2.27)
			"coal":
				box(m,"metal",STEEL,p+Vector3.UP*0.52,dim.x,1.04,dim.z)
				box(m,"metal",INK,p+Vector3.UP*1.02,dim.x+0.075,0.15,dim.z)
				for j in ceili(dim.z*1.6):
					m.color = INK.lightened(r.randf()*0.12)
					m.ball("stone",p+Vector3(0,1.06,dim.z/2-0.35-j*0.61),minf(dim.x*0.65,0.49),r.randf_range(0.45,1.1),6)
			"Timber":
				for j in 3:
					var log_ := prop(layer,"ultimatenature/woodlog",p+Vector3((j-1)*0.33,0.55 if j==1 else 0.,0),0.69)
					log_.scale.z = dim.z/2.5
				for off in [-0.35,0.0,0.35]:
					box(m,"metal",STEEL,p+Vector3(0,0.65,dim.z*off),1.36,1.3,0.15)
			"log":
				var l := prop(layer,"ultimatenature/woodlog",p,0.58,PI/2)
				l.scale.z = 1.2
			"Drovers":
				for j in 4:
					var cow := prop(layer,ANIMALS+"cow",p+Vector3(0,0,dim.z*(j-1.5)/4.2),1.4,PI if j%2==0 else 0.)
					Lib.play(cow,"eat" if j%2 else "idle")
				for x in [-0.58,0.58]:
					for y in [0.3,0.74,1.14]:
						box(m,"wood",OAK,p+Vector3(x,y,0),0.11,0.21,dim.z)
					for j in 6:
						box(m,"wood",shade,p+Vector3(x,0.67,dim.z*(j/5.0-0.5)),0.16,1.34,0.14)
			"Dining":
				for j in 4:
					var t := p+Vector3(0,0,dim.z*(j-1.5)/4)
					for z in [-1,1]:
						box(m,"cloth",shade,t+Vector3(0,0.31,z*0.97),1.08,0.61,0.59)
						box(m,"cloth",shade.lightened(0.14),t+Vector3(0,0.68,z*1.22),1.09,1.13,0.18)
					box(m,"wood",OAK,t+Vector3.UP*0.4,0.5,0.8,0.6)
					box(m,"cloth",CREAM,t+Vector3.UP*0.83,1.14,0.14,1.24)
					box(m,"cloth",RED,t+Vector3.UP*0.89,1.16,0.04,0.36)
					prop(layer,"halloween_bits/lantern_standing",t+Vector3(0.26*side,0.91,0),0.32)
					for z in [-0.39,0.39]:
						rod(m,Color.WHITE,t+Vector3(0,0.91,z),t+Vector3(0,0.95,z),0.22,"paint")
						m.color = RED
						m.ball("paint",t+Vector3(0,1.02,z),0.105)
			"Sleeper":
				for j in 4:
					var t := p+Vector3(0,0,dim.z*(j-1.5)/4)
					prop(layer,"furniture_bits/bed_single_a",t,0.69)
					box(m,"wood",OAK,t+Vector3(0,0.93,1.21),1.06,1.86,0.12)
					box(m,"cloth",shade,t+Vector3(-0.5*side,1.83,1.03),0.12,1.66,0.37)
			"Mail","Prison":
				box(m,"wood",OAK,p+Vector3.UP*0.39,1.07,0.78,dim.z)
				if c.kind=="Prison":
					for j in int(dim.z*4):
						if absf(p.z+j*0.25-dim.z/2-g.stations.Seal.node.position.z)<0.55 and side==c.side:
							continue
						rod(m,STEEL,p+Vector3(-side*0.51,0.7,j*0.25-dim.z/2),p+Vector3(-side*0.51,2.91,j*0.25-dim.z/2),0.045)
					box(m,"metal",STEEL,p+Vector3(-side*0.51,2.12,0),0.12,0.13,dim.z)
				else:
					for j in int(dim.z/1.26):
						var t := p+Vector3(0,0.79,dim.z/2-0.7-j*1.26)
						if t.distance_to(g.stations.Safe.node.position)<1.43:
							continue
						prop(layer,"ultimate_modular_ruins/crate",t,r.randf_range(0.58,0.85))
					for ht in [0.11,0.63]:
						box(m,"gold",BRASS,p+Vector3(0,ht,0),1.11,0.054,dim.z)
			"vent","switch":
				box(m,"metal",STEEL,p+Vector3.UP*dim.y*0.5,dim.x,dim.y,dim.z)
				box(m,"metal",BRASS,p+Vector3.UP*dim.y,dim.x+0.06,0.09,dim.z+0.08)
				if it[2]=="vent":
					for j in 6:
						box(m,"metal",INK,p+Vector3(0,dim.y+0.05,0.67-j*0.27),0.64,0.05,0.13)
						box(m,"metal",STEEL,p+Vector3(-0.47*side,0.33,0.67-j*0.27),0.12,0.41,0.08)
				else:
					for j in 3:
						box(m,"paint",RED,p+Vector3(0,0.25+j*0.13,0),dim.x+0.02,0.055,dim.z+0.035)
			"crane":
				box(m,"metal",STEEL,p+Vector3.UP*0.68,1.35,1.36,4.0)
				rod(m,BRASS,p+Vector3.UP,p+Vector3.UP*3.4,0.44)
				for y in [1.7,2.0,3.2]:
					rod(m,INK,p+Vector3.UP*y,p+Vector3.UP*(y+0.14),0.49)
				var tip: Vector3 = g.point(c.b+0.32,0,4.85)
				for off in [-0.13,0.13]:
					rod(m,BRASS,p+Vector3(off,2.7,0),tip+Vector3(off,0,0),0.13)
				rod(m,STEEL,p+Vector3.UP*4,tip,0.05)
				rod(m,STEEL,p+Vector3.UP*4,p+Vector3.UP*3,0.08)
				rod(m,INK,tip,tip+Vector3.DOWN*1.75,0.046)
			"bulkhead":
				box(m,"wood",shade,p+Vector3.UP*1.36,2.15,2.72,0.27)
			"boiler":
				box(m,"metal",STEEL,p+Vector3.UP*1.4,4.3,2.8,0.8)
				rod(m,BRASS,p+Vector3.UP*1.3,p+Vector3(0,1.3,0.52),1.08)
	for passenger in g.passengers:
		if c.kind=="Sleeper" and absf(passenger.position.z+c.m)<c.len*0.5:
			var id: String = ["oldclassy_male","casual3_female","suit_male"][g.passengers.find(passenger)%3]
			var model_ := prop(passenger,PEOPLE+id,Vector3(0,0.05,0),1.62,signf(passenger.position.x)*PI/2)
			Lib.play(model_,"sit")


func mechanisms() -> void:
	for id in ["West","East","Pin"]:
		var n: Node3D = g.stations[id].node
		var lever := node(n,Vector3.UP*0.95)
		var m := Make.new()
		rod(m,BRASS,Vector3.ZERO,Vector3.UP*0.85,0.077)
		rod(m,RED,Vector3(-0.29,0.86,0),Vector3(0.29,0.86,0),0.13,"paint")
		stamp(lever,m)
		levers[id] = lever
	var m := Make.new()
	for side in [-1,1]:
		rod(m,BRASS,Vector3(0.43*side,0,0),Vector3(0.43*side,3.56,0),0.062)
	for j in 10:
		rod(m,CREAM,Vector3(-0.45,j*0.34+0.21,0),Vector3(0.45,j*0.34+0.21,0),0.052)
	hook = stamp(g.ladder,m)
	var safe: Node3D = g.stations.Safe.node
	var front := node(safe,Vector3.UP*0.8,signf(-safe.position.x)*PI/2)
	m = Make.new()
	box(m,"metal",STEEL,Vector3(0,0.67,-0.19),1.39,1.34,0.7)
	box(m,"gold",BRASS,Vector3(0,0.67,0.16),1.24,1.25,0.11)
	box(m,"metal",INK,Vector3(0,0.67,0.23),1.14,1.17,0.095)
	stamp(front,m)
	strongbox = node(front,Vector3(-0.55,0,0.3))
	m = Make.new()
	box(m,"metal",TEAL,Vector3(0.55,0.67,0.032),1.11,1.12,0.105)
	stamp(strongbox,m)
	dial = node(strongbox,Vector3(0.55,0.71,0.115))
	valve(dial,BRASS)
	plate(front,"MAIL",Vector3(0,1.55,0.05),0.28)
	m = Make.new()
	box(m,"gold",BRASS,Vector3.UP*1.17,0.84,0.72,0.66)
	box(m,"metal",TEAL,Vector3.UP*1.54,0.86,0.12,0.68)
	stamp(g.stations.Seal.node,m)
	m = Make.new()
	m.color = GLOW
	m.cut("glow",Vector3.ZERO,Make.star(0.32),0.1)
	seal = stamp(g.stations.Seal.node,m,Vector3.UP*2)
	m = Make.new()
	m.color = GLOW
	m.ring("glow",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.LEFT*0.23),0.14,0.053)
	box(m,"glow",GLOW,Vector3.RIGHT*0.12,0.54,0.09,0.073)
	for i in 2:
		box(m,"glow",GLOW,Vector3(0.37-i*0.14,-0.07,0),0.06,0.16,0.073)
	pendant = stamp(safe,m,Vector3.UP*1.46)
	pendant.visible = false
	m = Make.new()
	m.color = RED
	m.planks(Vector3.UP*1.32,2.14,2.64,0.21,9)
	for y in [0.13,1.15,2.53]:
		box(m,"gold",BRASS,Vector3.UP*y,2.16,0.1,0.26)
	m.color = BRASS
	m.cut("gold",Vector3(0,1.72,0.16),Make.star(0.36),0.07)
	slab = stamp(g.door,m)
	var sign_ := g.stations.Plate.node as Node3D
	sign_.rotation.y = -signf(sign_.position.x)*PI/2
	m = Make.new()
	box(m,"wood",OAK,Vector3.UP*1.4,2,2.8,0.28)
	box(m,"gold",BRASS,Vector3.UP*1.55,1.83,1.26,0.33)
	box(m,"metal",INK,Vector3.UP*1.55,1.72,1.16,0.37)
	stamp(sign_,m)
	plate(sign_,"BRAKE",Vector3(0,1.86,0.2),0.25)
	for i in 3:
		plate(sign_,g.NUM[g.code[i]],Vector3((i-1)*0.49,1.38,0.21),0.55,Color(g.COLORS[g.code[i]]))
		var wheel: Node3D = g.stations["Wheel"+str(i)].node
		wheel.rotation.y = -signf(wheel.position.x)*PI/2
		var col := Color(g.COLORS[i])
		m = Make.new()
		rod(m,STEEL,Vector3.ZERO,Vector3.UP*2.88,0.23)
		rod(m,BRASS,Vector3.UP*1.3,Vector3(0,1.3,0.36),0.17)
		stamp(wheel,m)
		plate(wheel,str(i+1),Vector3(0,2.05,0.27),0.58,col)
		var rim := node(wheel,Vector3(0,1.3,0.35))
		wheels.append(rim)
		valve(rim,col)

func valve(parent: Node3D, col: Color) -> void:
	var m := Make.new()
	m.color = col
	m.ring("paint",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.ZERO),0.36,0.065)
	for i in 6:
		rod(m,col,Vector3.ZERO,Vector3.RIGHT.rotated(Vector3.BACK,i*PI/3)*0.36,0.037,"paint")
	rod(m,BRASS,Vector3.ZERO,Vector3.BACK*0.09,0.11)
	stamp(parent,m)

