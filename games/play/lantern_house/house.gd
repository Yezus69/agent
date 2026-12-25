extends "res://play/lantern_house/builder.gd"

var g
var gate: StaticBody3D
var sun_door: Node3D
var oak
var floor_mat
var plaster
var gold
var carpet_mat
var high := 6.0
var end := 29.0
var side := 12.0

func form(game,rand):
	g = game
	start(rand)
	oak = g.art.surface("oak")
	plaster = g.art.surface("paper")
	floor_mat = g.art.surface("parquet")
	gold = g.art.surface("gold")
	carpet_mat = g.art.surface("rug")
	side = r.randf_range(11.7,13.2)
	end = r.randf_range(26,30)
	var width := 2*side+6
	box(Vector3(0,-0.5,2),Vector3(width,0.5,24),floor_mat)
	box(Vector3(0,high-0.6,(8+end)*0.5),Vector3(width,0.6,end-8),floor_mat)
	box(Vector3(0,0,-10.25),Vector3(width,15,0.5),plaster)
	box(Vector3(0,0,14.25),Vector3(width,high,0.5),oak)
	box(Vector3(0,high,end+0.25),Vector3(width,9,0.5),plaster)
	box(Vector3(0,15,end*0.5-5),Vector3(width,0.5,end+10),oak)
	spot("foyer",Vector3(0,0,5),2.8)
	spot("sun",g.SUN+Vector3.BACK*2,2.5)
	spot("rose",Vector3(0,0,-2),2.5)
	road("foyer","rose")
	road("rose","sun")
	spot("upper",Vector3(0,high,11),2.5)
	spot("gate",Vector3(0,high,15),1.8)
	spot("hall",Vector3(0,high,21),3)
	road("upper","gate","door",func():return g.lights>=g.entry)
	road("gate","hall","door",func():return g.lights>=g.entry)
	for s in [-1,1]:
		var x: float = s*side
		var tag := str(s)
		box(Vector3(x+3.25*s,0,end*0.5-5),Vector3(0.5,15,end+10),plaster)
		box(Vector3((width*0.25+1.15)*s,high,15),Vector3(width*0.5-2.3,9,0.48),plaster)
		var foot := Vector3(x,0,-4)
		var top := Vector3(x,high,8)
		stairs(foot,top,4.5,floor_mat,{"solid":true,"side":oak,"rail":"both","rails":oak})
		spot("foot"+tag,foot+Vector3.FORWARD*1.1,2.0)
		spot("stair"+tag,foot.lerp(top,0.5),2.0)
		spot("top"+tag,top+Vector3.BACK*2,2.4)
		spot("rail"+tag,Vector3(x*0.5,high,11),2.3)
		road("foot"+tag,"stair"+tag)
		road("stair"+tag,"top"+tag)
		road("top"+tag,"rail"+tag)
		road("rail"+tag,"upper")
		railing([Vector3(0,high,8.1),Vector3(x-2.28*s,high,8.1)],oak)
	gate = StaticBody3D.new()
	gate.position = Vector3(0,high,15)
	add_child(gate)
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(4.6,8,0.4)
	c.position.y = 4
	gate.add_child(c)
	Yard.thing(gate,"gallery gate",{"use":true,"size":Vector3(4.6,5,0.5)})
	sun_door = Node3D.new()
	add_child(sun_door)
	sun_door.position = g.SUN
	Yard.thing(sun_door,"attic door",{"use":true,"size":Vector3(4.4,5,0.6)})
	for w in g.worlds:
		var i: int = w.idx
		var top := i>=2
		var x: float = 8*(i-2-(g.worlds.size()-3)*0.5) if top else (-6.5 if i==0 else 6.5)
		w.frame_pos = Vector3(x,high,end-0.45) if top else Vector3(x,0,-9.55)
		w.portal = Node3D.new()
		add_child(w.portal)
		w.portal.position = w.frame_pos
		if top:
			w.portal.rotation.y = PI
		Yard.thing(w.portal,g.PLACES[w.kind],{"use":true,"size":Vector3(5,4.6,0.36)})
		var a := "painting"+str(i)
		spot(a,w.frame_pos+Vector3.BACK*(-1 if top else 1),2.2)
		if top:
			road(a,"hall")
		else:
			road(a,"rose")
			road(a,"sun")
			road(a,"foot"+str(-1 if i==0 else 1))
	turned(g.LOFT,[[11.0,-1.5],[11.0,0.0]],floor_mat,48)
	for s in [-1,1]:
		for p in [Vector3(5.1*s,0,12.4),Vector3(7.8*s,0,13.45),Vector3(side*s,0,-9.25),Vector3(s*(side+2.6),high,19),Vector3(s*(side+2.6),high,23)]:
			var t: bool = p.y>1
			var sz := Vector3(0.68,3.4,1.95) if t else (Vector3(1.38,1.57,1.2) if absf(p.x)<6 else Vector3(1.8,3.4,0.67))
			obstacle(p,sz)
	obstacle(Vector3(0,0,13.45),Vector3(6.8,5.5,1.1))
	if seen:
		decorate()
	done(false)

func update_gates():
	if seen:
		for i in bulbs.size():
			bulbs[i].visible = i<g.seals
		for w in g.worlds:
			for i in 6:
				w.portal.get_node("Mark"+str(i)).visible = i in w.won
	gate.collision_layer = 1 if g.lights<g.entry else 0
	gate.visible = g.lights<g.entry
	sun_door.visible = not g.unlocked()

const Make = preload("res://kit/items_make.gd")
const Painting = preload("res://play/lantern_house/painting.gdshader")
const UP = Vector3.UP
const AMBER = Color("ffbc63")
var bulbs := []

func trim(p,sz,mat,yaw:=0.0):
	box(p,sz,mat,yaw,"",false)

func decorate():
	for w in g.worlds:
		canvas(w)
	door(sun_door,true)
	door(gate,false)
	for s in [-1,1]:
		var x: float = side*s
		for j in [0.0,1.15,5.8,13.3,14.5]:
			trim(Vector3(0,j,-9.86),Vector3(2*side+6,0.22,0.28),oak)
			trim(Vector3(0,j+0.22,-9.81),Vector3(2*side+6,0.05,0.3),gold)
			trim(Vector3(x+2.88*s,j,9),Vector3(0.27,0.3,38),oak)
		for z in range(-8,29,5):
			trim(Vector3(x+2.82*s,0,z),Vector3(0.38,15,0.58),oak)
			for j in [1.3,6,10,13]:
				trim(Vector3(x+2.82*s,j,z),Vector3(0.45,0.22,0.68),gold)
			if z<12 or z>15:
				window(Vector3(x+2.99*s,7.1,z+2.5),-s*PI/2)
		for a in [2.84,10.1,side+2.25]:
			var pos := Vector3(a*s,0,-9.67)
			trim(pos,Vector3(0.46,15,0.64),oak)
			for j in [0.0,0.61,1.24,5.65,6,13.2,14.3]:
				trim(pos+UP*j,Vector3(0.64,0.18,0.77),gold)
			sconce(pos+Vector3(0,2.6,0.49))
		for a in [x,5.9*s]:
			window(Vector3(a,7.1,-9.93),0)
		for a in [-8.2,7.1]:
			prop("ultimatefurniture/bookcase_books",Vector3(x,0,a-1.05) if a<0 else Vector3(s*7.8,0,13.45),PI if a<0 else 0.0,3.4,"none")
		prop("dungeon_remastered/banner_patternb_red",Vector3(s*1.93,6.1,-9.64),PI,4.5,"none")
		sconce(Vector3(s*3.4,high+2.6,14.53))
		window(Vector3(s*6,7.1,14.7),PI)
		window(Vector3(s*11.3,7.1,14.7),PI)
		trim(Vector3(x,high-0.7,8),Vector3(5.4,0.7,0.4),oak)
		trim(Vector3(x,high-0.13,8),Vector3(5.4,0.12,0.43),gold)
		for z in range(0,4):
			var u := Vector3(x+2.1*s,z*1.5,-4+3*z)
			sconce(u+UP*1.24)
		for z in [19,23]:
			prop("ultimatefurniture/bookcase_books",Vector3(x+s*2.6,high,z),s*PI/2,3.2,"none")
		trim(Vector3(s*2.65,high,14.92),Vector3(0.52,9,0.86),oak)
		trim(Vector3(s*1.65,0.02,-0.8),Vector3(0.1,0.02,18),gold)
		trim(Vector3(s*1.83,0.02,-0.8),Vector3(0.04,0.02,18),gold)
		for z in range(-9,9,2):
			trim(Vector3(s*1.65,0.035,z),Vector3(0.23,0.01,0.23),gold,PI*0.25)
		trim(Vector3(s*5.1,5.57,8),Vector3(10.2,0.4,0.4),oak)
		for j in [6,7.35,12.2]:
			trim(Vector3(0,j,end-0.13),Vector3(2*side+6,0.16,0.25),oak)
		for a in [4,11]:
			trim(Vector3(a*s,high,end-0.1),Vector3(0.35,9,0.33),oak)
		for z in range(-8,30,6):
			trim(Vector3(0,14.45,z),Vector3(2*side+6,0.59,0.62),oak)
			beam(Vector3(x+2.95*s,11.0,z),Vector3(x-0.5*s,14.75,z),0.47,0.42,oak)
	var open_mat = glow(Color("ffb23d"),2.15)
	trim(Vector3(0,0,-9.95),Vector3(4,4.75,0.14),open_mat)
	trim(Vector3(0,high+5.45,15),Vector3(4.63,3.55,0.45),oak)
	trim(Vector3(0,0.001,-1),Vector3(4,0.018,18),carpet_mat)
	trim(Vector3(0,high+0.001,(end+8)*0.5),Vector3(4,0.018,end-8),carpet_mat)
	turned(Vector3(0,0.03,-2),[[5,0],[5,0.007]],gold,48,false)
	turned(Vector3(0,0.04,-2),[[4.84,0],[4.84,0.007]],carpet_mat,48,false)
	for i in 24:
		var t := i*PI/12
		trim(Vector3(4.5*sin(t),0.051,-2+4.5*cos(t)),Vector3(0.25,0.01,0.25),gold,t+PI/4)
	for z in [-2,21]:
		var pos := Vector3(0,7.1 if z<0 else 11,z)
		prop("fantasy_props_megakit/chandelier",pos,0,3.7,"none")
		beam(pos+UP*3.5,pos+UP*8,0.08,0.09,oak)
		lamp(pos+Vector3.DOWN*0.5,Color("ffd394"),4.8,14,true)
	lamp(Vector3(1,4.5,5),Color("87c9ff"),3.6,11,true)
	lamp(Vector3(-5,3,10),Color("ffa563"),2.4,10)
	lamp(Vector3(0,9,10),Color("97aeff"),3,12)
	reading_room()
	attic()

func sconce(pos):
	prop("halloween_bits/lantern_standing",pos,0.0,0.92,"none")
	lamp(pos+UP*0.47+Vector3.BACK*0.4,AMBER,2.8,5.8)
	trim(pos-UP*0.15,Vector3(0.57,0.16,0.63),gold)

func window(p,yaw):
	var m := Make.once("lh window",func(b):
		b.color = Color("69c2fe")
		b.box("glow",UP*2.05,Vector3(2.32,4.1,0.1))
		b.cut("glow",UP*4.1,Make.circle(1.16),0.1)
		b.color = Color("482436")
		b.ring("wood",Transform3D(Basis(Vector3.RIGHT,PI/2),UP*4.1),1.2,0.11)
		for x in [-1.2,-0.42,0.42,1.2]:
			b.box("wood",Vector3(x,2.04,0.08),Vector3(0.12,4.32,0.16))
		for y in [0.0,1.55,3.05]:
			b.box("wood",Vector3(0,y,0.09),Vector3(2.7,0.15,0.18))
		b.color = AMBER
		b.cut("gold",Vector3(0,4.1,0.14),Make.star(0.84,0.42,8),0.1))
	add_child(m)
	m.position = p
	m.rotation.y = yaw

func canvas(w):
	var pic := MeshInstance3D.new()
	pic.mesh = QuadMesh.new()
	pic.mesh.size = Vector2(5.88,4.06)
	pic.position = Vector3(0,2.96,0.02)
	var mat := ShaderMaterial.new()
	mat.shader = Painting
	mat.set_shader_parameter("kind",w.kind)
	mat.set_shader_parameter("land",Color(g.art.INK[w.kind]))
	mat.set_shader_parameter("zenith",Color(g.art.DAWN[w.kind]))
	mat.set_shader_parameter("horizon",Color(g.art.HAZE[w.kind]))
	pic.material_override = mat
	w.portal.add_child(pic)
	var frame_ := Make.once("lh frame",func(b):
		b.color = Color("52212d")
		b.box("wood",Vector3(0,2.96,-0.2),Vector3(6.65,4.8,0.37),0.1)
		b.color = AMBER
		for s in [-1,1]:
			for j in 3:
				var a := Vector3(s*(2.96+0.14*j),2.96,0.12)
				var c := Vector3(0,2.96+s*(2.06+0.14*j),0.12)
				b.box("gold",a,Vector3(0.12,4.24+0.28*j,0.24))
				b.box("gold",c,Vector3(6.04+0.28*j,0.12,0.24))
			for u in [-1,1]:
				var v := Vector3(s*3.08,2.96+u*2.2,0.3)
				b.cut("gold",v,Make.star(0.48,0.56,4),0.18)
				b.ball("glow",v+Vector3.BACK*0.1,0.106)
		b.box("wood",Vector3(0,0.66,0.18),Vector3(3.9,0.57,0.25))
		b.cut("gold",Vector3(0,5.36,0.22),Make.shape("sun",0.57),0.15)
		for i in 6:
			b.ball("metal",Vector3((i-2.5)*0.55,0.65,0.32),0.145))
	w.portal.add_child(frame_)
	for i in 6:
		var m := Make.once("lh lamp pearl",func(b):
			b.color = AMBER
			b.ball("glow",Vector3.ZERO,0.14))
		m.name = "Mark"+str(i)
		m.position = Vector3((i-2.5)*0.55,0.65,0.41)
		w.portal.add_child(m)
	lamp(w.frame_pos+Vector3(0,3.5,2 if w.idx<2 else -2),Color(g.art.INK[w.kind]).lerp(Color.WHITE,0.4),2.6,7.4)

func door(root,sun):
	var m := Make.new()
	m.color = Color("74342f")
	m.planks(Vector3(0,2.6,0),4.6,5.2,0.36,12)
	for s in [-1,1]:
		m.color = Color("ffb73a")
		m.box("gold",Vector3(2.16*s,2.6,0),Vector3(0.25,5.35,0.57))
		m.box("gold",Vector3(0,2.6+s*2.52,0),Vector3(4.65,0.21,0.57))
		for y in [0.74,4.45]:
			m.box("metal",Vector3(1.61*s,y,0.22),Vector3(1.3,0.18,0.22))
		for f in [-1,1]:
			m.ball("gold",Vector3(0.34*s,1.3,f*0.32),0.14)
	m.color = Color("ffc447")
	var center := UP*3
	m.cut("gold",center,Make.star(1.55,0.68,12),0.55)
	m.color = Color("342148")
	m.cut("paint",center,Make.circle(0.94),0.61)
	m.color = AMBER
	m.cut("glow",center,Make.shape("sun" if sun else "star",0.59),0.69)
	root.add_child(m.node())
	if sun:
		for i in g.worlds.size():
			var p := Vector3(0.62*(i-(g.worlds.size()-1)*0.5),4.8,0.36)
			var bulb := Make.once("lh seal",func(b):
				b.color = Color("fff18b")
				b.ball("glow",Vector3.ZERO,0.19))
			add_child(bulb)
			bulb.position = g.SUN+p
			bulbs.append(bulb)

func attic():
	var c: Vector3 = g.LOFT
	turned(c,[[12,-2],[12,-0.24]],oak,32,false)
	turned(c,[[10.85,0],[10.85,0.025]],gold,48,false)
	turned(c,[[10.49,0.026],[10.49,0.032]],carpet_mat,48,false)
	turned(c,[[8.2,0.033],[8.2,0.04]],floor_mat,48,false)
	lamp(c+UP*7,AMBER,5.2,17,true)
	lamp(c+Vector3(-6,5,4),Color("a4afff"),4,13,true)
	prop("holiday_bits/bell",c+UP*8,0,4.8,"none")
	for i in 16:
		var t := i*TAU/16
		var v := Vector3(sin(t),0,cos(t))
		var p := c+v*14
		beam(p-UP*10,p+UP*9,0.93,0.94,oak)
		beam(p+UP*9,c+UP*14,0.45,0.38,oak)
		beam(p+UP*6,c+Vector3(sin(t+PI/8),0,cos(t+PI/8))*14+UP*6,0.6,0.44,oak)
		beam(c+v*9-UP*1.0,p-UP*1.0,0.7,0.7,oak)
		if i%4!=0:
			prop("dungeon_remastered/banner_patternb_red",p-v*0.65+UP*2,t,4.7,"none")
		else:
			clock_face(p-v*0.76+UP*5.3,PI+t)
		var a: Vector3 = c+v*15
		var b: Vector3 = c+v.rotated(UP,PI/8)*15
		quad(plaster,b-UP*10,a-UP*10,a+UP*9.5,b+UP*9.5)
		quad(oak,b+UP*9.5,a+UP*9.5,c+UP*14.5,c+UP*14.5)
		beam(a+UP*8.8,b+UP*8.8,0.58,0.36,gold)
		beam(a+UP*0.2,b+UP*0.2,0.48,0.65,oak)
		trim(c+v*9.4+UP*0.05,Vector3(0.56,0.02,0.56),gold,t+PI*0.25)
		if i%2==0:
			lamp(p-v*2.6+UP*4,Color("6d87ff"),3.6,8)
		sconce(p-v*0.69+UP*1.1)
	trim(c+UP*12.7,Vector3(0.32,1.6,0.32),oak)

func obstacle(p,sz):
	var c := BoxShape3D.new()
	c.size = sz
	shape(c,Transform3D(Basis.IDENTITY,p+UP*sz.y/2))

func clock_face(p,t):
	var clock := Make.once("lh face",func(m):
		m.color = Color("ffcc5f")
		m.cut("gold",Vector3.ZERO,Make.gear(3.04,26),0.3)
		m.color = Color("fff3b3")
		m.cut("glow",Vector3.BACK*0.23,Make.circle(2.62,48),0.12)
		m.color = Color("653444")
		for j in 12:
			var v := Vector3.UP.rotated(Vector3.BACK,j*PI/6)
			m.tube("metal",v*2.02+Vector3.BACK*0.4,v*2.45+Vector3.BACK*0.4,0.075)
		m.tube("metal",Vector3.BACK*0.42,Vector3(-1.1,0.8,0.42),0.13)
		m.tube("metal",Vector3.BACK*0.42,Vector3(0.36,1.99,0.42),0.09)
		m.ball("gold",Vector3.BACK*0.55,0.25))
	add_child(clock)
	clock.position = p
	clock.rotation.y = t

func reading_room():
	var shelf := "ultimatefurniture/bookcase_books"
	var stone = g.art.surface("rock")
	trim(Vector3(0,0.01,11),Vector3(14,0.05,5.8),carpet_mat)
	trim(Vector3(0,0,13.55),Vector3(6.8,5.5,1.0),oak)
	for s in [-1,1]:
		prop("holiday_bits/chair_large_red",Vector3(s*5.1,0.06,12.4),s*0.82,1.6,"none")
		prop(shelf,Vector3(s*2.37,0.05,12.93),0,3.35,"none")
		sconce(Vector3(3.62*s,2.38,13.45))
		for i in 6:
			trim(Vector3((0.81+0.42*i)*s,3.47,13.01),Vector3(0.22,1.55,0.15),gold)
		trim(Vector3(3.28*s,0.05,12.99),Vector3(0.29,5.25,0.33),oak)
		trim(Vector3(6.85*s,0.068,11),Vector3(0.08,0.01,5.62),gold)
	trim(Vector3(0,3.37,12.86),Vector3(6.9,0.19,0.85),oak)
	trim(Vector3(0,5.02,12.86),Vector3(6.9,0.15,0.85),gold)
	trim(Vector3(0,0.04,12.96),Vector3(2.76,0.27,0.85),stone)
	prop("dungeon_remastered/sword_shield_gold",Vector3(0,2.2,12.8),PI,1.05,"none")
	for s in [-1,1]:
		trim(Vector3(1.12*s,0.1,12.96),Vector3(0.45,1.8,0.89),stone)
	trim(Vector3(0,1.7,12.79),Vector3(2.85,0.28,0.84),stone)
	for i in 3:
		Make.fire(self,Vector3(0.42*(i-1),0.31,12.68),0.9,Color("ffa336"),false)
	lamp(Vector3(0,1.04,12.26),AMBER,3.8,7,true)

