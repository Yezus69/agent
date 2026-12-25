extends RefCounted
const C := preload("res://play/glass_ball/craft.gd")
const Make := C.Make
const UP := Vector3.UP
const O := Vector3.ZERO
const JADE := C.JADE
const INK := C.INK
const GOLD := C.GOLD
const MILK := C.MILK
const RED := C.RED
const TREE := ["forest_nature/tree_1_c_color1","forest_nature/tree_3_c_color1","forest_nature/tree_4_c_color1"]
const BUSH := "forest_nature/bush_1_f_color1"
const FLOWERS := ["ultimate_stylized_nature/flower_2_clump","ultimate_stylized_nature/flower_4_clump","ultimate_stylized_nature/flower_5_clump"]
const CLOUD := "medieval_hexagon/cloud_big"
var t
var root
var r: RandomNumberGenerator
var batches := {}
var breeze := []
var sails := []
var islands := []
var close := []
var color: Color

func plant(id: String, p: Vector3, h: float, stretch := Vector3.ONE):
	if not batches.has(id): batches[id] = []
	batches[id].append(Transform3D(Basis(UP,r.randf()*TAU).scaled(stretch*h),p))

func flush():
	for id in batches:
		var model := Lib.make(id,1.0)
		root.add_child(model)
		for item in model.find_children("*","MeshInstance3D",true,false):
			var mm := MultiMesh.new()
			mm.transform_format = MultiMesh.TRANSFORM_3D
			mm.mesh = item.mesh
			mm.instance_count = batches[id].size()
			for i in batches[id].size():
				mm.set_instance_transform(i,batches[id][i]*item.global_transform)
			var node := MultiMeshInstance3D.new()
			node.multimesh = mm
			node.material_override = item.material_override
			if id == CLOUD or id.begins_with("hot_air"): node.cast_shadow = 0
			root.add_child(node)
		model.free()
	batches.clear()

func build(parent, track, rng, silk):
	t = track
	root = parent
	r = rng
	color = silk
	var center: Vector3 = t.origin
	if t.id != 10:
		center = O
		for p in t.points: center += p
		center /= t.points.size()
	for i in 70:
		var a := i*2.4
		var d := r.randf_range(16,105)
		var v := Vector3(cos(a)*d,r.randf_range(-32,-19)-t.stage*1.2,sin(a)*d)
		v.y=minf(v.y,t.low-center.y-18.)
		plant(CLOUD,center+v,r.randf_range(6,14),Vector3(1.55,.8,1.75))
	for i in 30:
		var a := i*TAU/30
		var d := r.randf_range(73,125)
		var v := Vector3(cos(a)*d,r.randf_range(-18,4),sin(a)*d)
		if not clear(center+v,32.): v += (v*C.FLAT).normalized()*34.
		plant(CLOUD,center+v,r.randf_range(7,15),Vector3(1.65,.74,1.75))
	for i in 15:
		var a := i*2.4
		var d := r.randf_range(58,107) if t.id != 10 else r.randf_range(22,56)
		var v := Vector3(cos(a)*d,r.randf_range(-8,15),sin(a)*d)
		if not clear(center+v,15.): v += (v*C.FLAT).normalized()*22.
		plant("hot_air_balloon/balloon_7dab0b93" if i%3==0 else "hot_air_balloon/hot_air_balloon_7dc8c30e",center+v,r.randf_range(4,11))
	for i in 65:
		var a := i*2.4
		var d := r.randf_range(12,81) if t.id != 10 else r.randf_range(35,65)
		var point := center+Vector3(cos(a)*d,r.randf_range(-13.,.0),sin(a)*d)
		if clear(point,12.2):
			islands.append(point)
			if islands.size()%4 == 1:
				mill(point,true)
			else:
				isle(point)
		if islands.size()>=18: break
	if t.id != 10:
		verges()
	flush()

func clear(p: Vector3, dist: float) -> bool:
	for pt in t.points:
		if ((p-pt)*C.FLAT).length_squared()<dist*dist: return false
	for pt in islands:
		if ((p-pt)*C.FLAT).length_squared()<(dist+3)*(dist+3): return false
	if t.id!=10:
		for j in range(144,156):
			if ((p-t.lines[j].a)*C.FLAT).length_squared() < dist*dist: return false
	return true

func isle(p):
	var radius := r.randf_range(3.,6.)
	var island := C.place(root,Make.once("garden isle",island_mesh),p)
	island.scale = Vector3.ONE*radius
	plant("medieval_hexagon/building_windmill_red" if r.randf()<.5 else "medieval_hexagon/building_tower_a_blue",p,radius*2.25)
	for j in 5:
		var side := Vector3.RIGHT.rotated(UP,1.75*j)
		var q: Vector3 = p+side*radius*.73
		plant(TREE[2],q,radius*r.randf_range(.56,1.26))
		plant(BUSH,q,radius*.24)

static func island_mesh(m):
	m.color=INK
	m.turned("paint",O,[[.06,-1.78],[.19,-1.34],[.34,-1.12],[.89,-.39],[.99,-.16],[.9,-.02]],16,true)
	m.color=JADE
	m.turned("paint",O,[[.11,-1.44],[.44,-1.04],[.53,-.75],[.67,-.66]],16,true)
	m.color=GOLD
	m.ring("gold",UP*-.31,.92,.04,24)
	m.ball("gold",UP*-1.76,.09,1.5,10)
	m.color=Color("76b636")
	m.turned("paint",O,[[1.,-.18],[.96,0],[0,0]],24)

func mill(p: Vector3,big: bool):
	var size := r.randf_range(1.2,2.26) if big else .73
	var m := C.place(root,Make.once("glass mill",mill_mesh),p,r.randf_range(-.86,.86))
	m.scale = Vector3.ONE*size
	var blade := C.place(m,Make.once("wind petal",blades),Vector3(0,5.5,2.08),r.randf()*TAU)
	blade.rotation.y=0
	sails.append(blade)
	var island := C.place(root,Make.once("garden isle",island_mesh),p)
	island.scale = Vector3.ONE*size*3.2
	for i in 5:
		var u := Vector3.RIGHT.rotated(UP,i*TAU/5)
		plant(BUSH,p+u*2.19*size,size*1.2)

static func mill_mesh(m):
	m.color = MILK
	m.turned("paint",O,[[2.36,0],[2.16,.42],[1.52,5.8],[1.7,6.58]],18)
	m.color = RED
	m.turned("paint",O,[[2.08,1.36],[2.02,2.1],[1.87,3.02],[1.8,3.69]],18)
	m.color = JADE
	m.turned("paint",O,[[2.14,6.42],[2.13,6.72],[.8,7.72],[.06,9.3]],18,true)
	m.color = GOLD
	for y in [.5,4.2,6.4,6.73]:
		m.ring("gold",UP*y,2.2 if y!=4.2 else 1.8,.09)
	m.ball("gold",UP*9.15,.29,1.36)
	for i in 9:
		var q := Vector3.RIGHT.rotated(UP,TAU*i/9.)
		m.color = INK
		m.ball("paint",UP*5.36+q*1.59,.29,1.74,8)
	m.color = INK
	m.tube("paint",UP*5.5,Vector3(0,5.5,2.2),.31)

static func blades(m):
	for j in 5:
		m.base = Transform3D(Basis(Vector3.BACK,TAU*j/5.),O)
		m.color = RED
		m.cut("paint",O,PackedVector2Array([Vector2(-.24,1),Vector2(-.63,3.9),Vector2(.69,3.63),Vector2(.13,1)]),.084)
		m.color = GOLD
		m.tube("gold",O,UP*4,.082,6)
		m.color = MILK
		for y in [2.85,3.26]:
			m.box("paint",UP*y,Vector3(y*.31,.24,.131))
	m.color = GOLD
	m.ball("gold",O,.51)

func verge_side(l: Dictionary, side: int, m):
	var f: Vector3 = l.f
	var v: Vector3 = l.side*side
	var q: Vector3 = l.a+v*l.w+UP*l.bank
	if l.type in ["garden","roof","stairs","water","sand","ice"] and l.i%6==3:
		var pos := q+v*2.3-UP*.22
		if clear(pos,5.7):
			var base := C.place(root,Make.once("garden isle",island_mesh),pos)
			base.scale = Vector3.ONE*2.85
			islands.append(pos)
			var tree := Lib.make(TREE[(l.i/6+t.id)%3],r.randf_range(4.5,7.8))
			C.place(root,tree,pos,r.randf_range(-PI,PI))
			close.append(tree)
			for j in 5:
				var d := Vector3.RIGHT.rotated(UP,j*TAU/5)
				plant(BUSH,pos+d*1.65,r.randf_range(.82,1.13))
				plant(FLOWERS[j%3],pos+d*1.65+UP*.75,.8)
	if l.type=="garden" or l.type=="stairs" and l.rail:
		for j in 3:
			var loc := q+v*.21+f*(j-1)*.56
			plant(BUSH,loc-UP*.22,r.randf_range(.76,1.08))
			plant(FLOWERS[(j+l.i/3)%3],loc+UP*.49-v*.21,r.randf_range(.34,.73))
		m.color = INK
		m.tube("paint",q+v*.18-UP*.36,q+v*.18+f*l.len-UP*.36,.58,6)
	if l.type=="water":
		plant("medieval_hexagon/waterplant_c",q-v*.47,.9)
		plant("medieval_hexagon/waterlily_a",q-v*1.2+UP*.03,.12)
	if l.i%12==2 and l.type not in ["tube","cut","rail","tilt"]:
		m = Make.new()
		m.color = GOLD
		m.tube("gold",q-UP*.38,q+UP*2.6,.059,7)
		m.ball("gold",q+UP*2.67,.122,1.42,8)
		m.color = color if side==1 else RED
		var axis := Basis(v,UP,v.cross(UP))
		m.cut("paint",Transform3D(axis,q+UP*2.55),PackedVector2Array([Vector2(0,0),Vector2(1.54,-.32),Vector2(0,-.72)]),.05)
		m.color = MILK
		m.cut("paint",Transform3D(axis,q+UP*2.21+v*.39),Make.star(.23),.079)
		var flag: MeshInstance3D = m.node()
		flag.visibility_range_begin = 3.8
		root.add_child(flag)

func verges():
	var m := Make.new()
	for l in t.lines:
		for s in [-1,1]:
			verge_side(l,s,m)
		if l.i%12==0 and l.i < 144:
			var p: Vector3 = l.a
			m.color=INK
			m.turned("paint",p,[[.17,-6.9],[.84,-4.7],[1.26,-3.56],[l.w-.32,-1.25],[l.w-.61,-.67]])
			m.color = color
			m.turned("paint",p,[[.34,-6.5],[.91,-4.58],[1.09,-4.39]])
			m.color=GOLD
			m.ball("gold",p-UP*6.9,.35,1.45,10)
			m.ring("gold",p-UP*1.5,l.w-.59,.135)
	root.add_child(m.node())

func tick(clock: float, cam):
	for j in sails.size():
		sails[j].rotation.z = j+clock*(.36+j*.07)
	for n in close:
		var offset: Vector3 = (cam.position-n.position)*C.FLAT
		var look: Vector3 = (cam.basis.z*C.FLAT).normalized()
		n.visible = (offset-look*clampf(offset.dot(look),0,3.5)).length_squared()>15.
