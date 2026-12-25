extends "res://yard/game.gd"
const Make = preload("res://kit/items_make.gd")
const U = Vector3.UP
const F = Vector3.BACK
const X = Vector3.RIGHT
const H = 3.12
const DIR = [Vector2i.UP,Vector2i.RIGHT,Vector2i.DOWN,Vector2i.LEFT]
const USES = ["Kitchen","Dining","Lounge","Nursery","Laundry","Porch","Study","Bath","Sunroom"]
const FAMILIES = ["Finch","Mallow","Rowan","Dune","Petal","Salvia","Pippin","Moss"]
const STYLES = ["Sorbet","Wildflower","Polar","Marigold","Blue hour","Orchard"]
var r: RandomNumberGenerator
var art := RandomNumberGenerator.new()
var rooms := {}
var grid := {}
var sites := {}
var doors := []
var motions := []
var unit := 6.0
var family: String
var theme: int
var luxury: int
var clutter: int
var shade: Color
var cream := Color("fff1cc")
var walnut := Color("864a36")
var gold := Color("ecac53")
var ink := Color("253442")
var plate := Color("f2f2db")
var blind: bool
var lamps := {}
var pens := {}
var mats := {}
var switches := {}
var windows := {}
var impulse := [.0,.0]
var grips := []
var chassis: Color
var outdoor: int
var light_on := {}
var loose := []
var hands := [null,null]
var pieces := {}
var friends := []
var me: CharacterBody3D
var cam: Camera3D
var here := "Kitchen"
var start: Vector3
var tick := 0
var day := 0.0

func pick(a):return a[r.randi()%a.size()]

func perm(a: Array) -> Array:
	a = a.duplicate()
	for i in range(a.size()-1,0,-1):
		var j := r.randi_range(0,i)
		var tmp = a[i]
		a[i] = a[j]
		a[j] = tmp
	return a

func zone(p: Vector3) -> String:
	return grid.get(Vector2i(roundi(p.x/unit),roundi(p.z/unit)),here)

func node(parent: Node, t := Transform3D.IDENTITY) -> Node3D:
	var n := Node3D.new()
	parent.add_child(n)
	n.transform = t
	return n

func collision(parent: Node3D, center: Vector3, size: Vector3) -> CollisionShape3D:
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = size
	parent.add_child(c)
	c.position = center
	return c

func solid(t: Transform3D, at: Vector3, size: Vector3) -> StaticBody3D:
	var b := StaticBody3D.new()
	add_child(b)
	b.transform = t
	collision(b,at,size)
	return b

func paint(t: Transform3D, at: Vector3, size: Vector3, color: Color, stuff := "paint", bevel := .012):
	if blind:return
	var cell := Vector2i(roundi(t.origin.x/unit),roundi(t.origin.z/unit))
	if not pens.has(cell):pens[cell] = Make.new()
	var pen = pens[cell]
	pen.base=t
	pen.color=color
	pen.box(stuff,at,size,bevel)

func slab(t: Transform3D,at: Vector3,size: Vector3,color: Color,texture: String,repeat := 2.5):
	if blind:return
	var key = [texture,color,repeat]
	if not mats.has(key):
		var mat = Lib.surface(texture,null,repeat).duplicate()
		mat.albedo_color = color
		mats[key] = mat
	var m := MeshInstance3D.new()
	m.mesh = BoxMesh.new()
	m.mesh.size=size
	m.material_override=mats[key]
	add_child(m)
	m.transform=t.translated_local(at)

func model(parent: Node3D,id: String,at: Vector3,height: float,yaw := PI,width := 0.0,depth := 0.0):
	if blind:return null
	var n := Lib.make(id,height)
	parent.add_child(n)
	n.position=at
	n.rotation.y=yaw
	var s := Lib.size(n)
	if width>0:n.scale.x=width/maxf(s.x,.001)
	if depth>0:n.scale.z=depth/maxf(s.z,.001)
	return n

func prop(t: Transform3D,id: String,at: Vector3,height: float,yaw := PI,width := 0.0,depth := 0.0):
	if not blind:return model(node(self,t),id,at,height,yaw,width,depth)

func plaque(parent: Node3D,title: String,at: Vector3,scale_: float,col := Color.WHITE,angle := 0.0):
	if blind:return null
	var f := Label3D.new()
	f.font = Lib.font("fonts/archivoblack-regular")
	f.text=title
	f.outline_size=0
	f.font_size=48
	f.pixel_size=scale_/48.0
	f.modulate=col
	f.double_sided=false
	parent.add_child(f)
	f.position=at
	f.rotation.y=angle
	return f

func plan(random):
	r=random
	art.seed=r.randi()
	blind=Lib.dark
	theme=r.randi_range(0,5)
	luxury=r.randi_range(0,2)
	clutter=r.randi_range(0,3)
	family=pick(FAMILIES)
	outdoor=art.randi()%3
	shade=Color(["228b83","527385","51849a","b05448","456097","5a833e"][theme])
	var count := r.randi_range(6,9)
	unit=r.randf_range(5.98,6.62)
	var names=perm(USES.slice(0,count))
	var shift=r.randi_range(-1,1)
	var split=count/2
	for i in count:
		var cell = Vector2i(i,0) if i<split else Vector2i(i-split+shift,1)
		var p = Vector3(cell.x,0,cell.y)*unit
		var key = names[i]
		grid[cell]=key
		rooms[key]={"p":p,"cell":cell,"links":{},"faces":[],"left":false}
		Yard.spot(key,p,unit*.66)
	var joins = perm(grid.keys().filter(func(c):return grid.has(c+Vector2i.DOWN)))
	var cross = joins.slice(0,r.randi_range(1,joins.size()))
	for key in rooms:
		var area = rooms[key]
		for side in 4:
			var other = grid.get(area.cell+DIR[side],"")
			var connected = other!="" and (side%2==1 or (area.cell if side==2 else area.cell+Vector2i.UP) in cross)
			var axes = Basis(U,-side*PI/2.0)
			var t=Transform3D(axes,area.p-axes.z*(unit*.5-.08))
			area.faces.append({"t":t,"exterior":other=="","door":connected,"to":other})
		var main = pick(area.faces.filter(func(w):return w.exterior))
		var j = area.faces.find(main)
		area.faces=area.faces.slice(j)+area.faces.slice(0,j)
		for wall in area.faces:
			if wall.door and not area.links.has(wall.to):passage(key,wall.to,wall.t.translated_local(-F*.08))
		area.reverse = -1 if r.randf()<.5 else 1
		light_on[key]=true
	start=rooms.Kitchen.p+Vector3(r.randf_range(-.65,.65),.03,r.randf_range(-.6,.6))

func passage(a,b,t):
	var id: String=a+" / "+b
	var panel=r.randf()<.7
	var shut=panel and r.randf()<.5+Yard.hard*.45
	var d={"id":id,"a":a,"b":b,"t":t,"pos":t*U,"open":not shut,"progress":float(not shut),"panel":panel,"type":"door","room":a}
	doors.append(d)
	rooms[a].links[b]=d
	rooms[b].links[a]=d
	Yard.spot(id,t.origin,1.32)
	Yard.road(a,id,"door",func():return d.open)
	Yard.road(id,b,"door",func():return d.open)
	if not panel:return
	var n=node(self,t)
	d.node=n
	d.block=solid(t,U*1.14,Vector3(1.65,2.28,.09))
	d.block.collision_layer=1 if shut else 0
	model(n,"ultimatehomeinterior/door_5",Vector3.ZERO,2.29,PI,1.71,.11)
	n.position=t*(X*1.72*d.progress)
	Yard.thing(n,"sliding door",{"use":true,"size":Vector3(1.7,2.3,.12)})

const ROWS = {
	"Kitchen":[["fridge","fridge",1.95],["drawer","drawer"],["range","stove"],["tap","sink"],["dishwasher","dishwasher"]],
	"Dining":[[],[],["table","table",.79,1.36,2.32]],
	"Lounge":[[],[],["sofa","sofa",.5,1.05,2.52]],
	"Nursery":[[],[],["bed","bed",.56,1.46,2.48]],
	"Laundry":[[],["washer","washer",1.03],["basin","sink"],["linen","drawer"]],
	"Porch":[["doorstep","entry",2.21,.48,.99],[],["post","drawer",.79],[],["recycling","bin",.87,.63,.63]],
	"Bath":[[],[],["bath","bath",.59,.82,1.91]],
	"Study":[[],[],["writing desk","desk",.78,.84,1.85]],
	"Sunroom":[[],[],["potting table","desk",.78,.84,1.85]]
}
const SIDES = {
	"Kitchen":[["pantry","cupboard",1.78],["board","board"],["brewer","coffee"],["cupboard","cupboard",1.62],["waste","bin",.66,.5,.51]],
	"Dining":[["hutch","cupboard",1.75],["sideboard","drawer"],["cat bowl","bowl",.13,.57,.51],["dog bowl","bowl",.14,.57,.51],["tray","top"],["fern","plant",.56,.53,.54]],
	"Lounge":[["console","tv",.68],["bookcase","books",1.07],["lamp","lamp",1.44,.48,.5],["end table","drawer",.76],["palm","plant",.51,.52,.55],["spill","spill",.02,1.06]],
	"Nursery":[["toy box","drawer",.65],["desk","top"],["bag","bag",.5],["wardrobe","cupboard",1.95],[],["bedside","clock",.71]],
	"Laundry":[["line","line",1.37,.42,1.14],["iron","iron",.91,.62,1.31],["tools","cupboard",1.8],["hamper","basket",.57,.53,.57]],
	"Porch":[["shoe rack","shelf",.45],["bench","sofa",.49,.85,1.42],[],["hall stand","drawer"],["cactus","plant",.62,.54,.55]]
}

func station(id: String,key: String,t: Transform3D,kind := "top",h := .9,deep := .72,wide := .95):
	var face=t.translated_local(F*deep)
	var s={"id":id,"t":face,"room":key,"type":kind,"h":h,"width":wide,"deep":deep,"pos":face*Vector3(0,h,0),"open":true,"progress":1.0,"stock":[],"on":false}
	sites[id]=s
	s.node=node(self,face.translated_local(U*h))
	Yard.thing(s.node,id,{"use":true,"size":Vector3(wide*.65,.3,.2)})
	if kind not in ["spill","rug","switch","bell","pane","line","person"]:
		solid(face,Vector3(0,h*.5,-deep*.5),Vector3(wide,h,deep))
	if kind in ["drawer","fridge","cupboard","washer","dishwasher","entry"]:
		s.open=false
		s.progress=0.0
		s.panel=node(self,face)
	return s

func furnish(key,f):
	var row: Transform3D=f[0].t
	var parts = [ROWS[key],SIDES.get(key,[[],[key+" chest","drawer"],[key+" shelf","books"],[],[key+" plant","plant",.55,.59,.59]])]
	for side in 2:
		var pieces_=parts[side]
		if key=="Kitchen" and side==0:
			pieces_=[pieces_[0]]+perm(pieces_.slice(1))
		if side==1 and key!="Lounge":pieces_=perm(pieces_)
		for i in pieces_.size():
			var e=pieces_[i]
			if e.is_empty():continue
			var face = row.translated_local(X*(i-2)*.95*rooms[key].reverse) if not side else f[[1,3,2][i/2]].t.translated_local(X*(i%2*2-1)*1.54)
			station.callv([e[0],key,face]+e.slice(1))
	if key=="Dining":
		var t=sites.table.t
		for k in [-1,1]:solid(t,Vector3(1.37*k,.4,-.65),Vector3(.4,.8,.42))
	var latch= .79 if key in ["Nursery","Dining","Lounge"] else .26
	station(key+" window",key,row,"pane",1.44,latch,1.87)
	station(key+" light",key,f[2].t.translated_local(-X*.985),"switch",1.27,.07,.15)

