extends "res://kit/place.gd"

const H = 5.2
const UP = Vector3.UP
const R = Vector3.RIGHT
const B = Vector3.BACK
const F = Vector3.FORWARD
const FLOOR = "wood_floor/herringbone_parquet_diff_painted"
const MARBLE = "marble/marble_01_diff_painted"
const TRIM = "wood_floor/wood_table_001_diff_painted"
const GRID = "metal_grate/rusty_metal_grid_diff_painted"
const WALL = "damask"
const INK = "midnight"
const GOLD = "brass"
const GILT = "gilt"
const SKY = "sky_view"
const Make = preload("res://kit/items_make.gd")
const NIGHT = ["1b6170","463972","17645a"]
const COVER = ["ab1436","21598b","921d56"]
var sky_mat
var movers = []
var lightbulb
var dial
var frost
const RUG = "carpet #ac203f"
var g
var w
var d
var u
var v

func construct(game, random):
	g = game
	w = g.w
	d = g.d
	u = w-7.5
	v = d-7.5
	start(random,{"style":"toon"})
	if seen: prepare()
	box(Vector3(0,-0.35,0),Vector3(w*2,0.35,d*2),MARBLE)
	box(Vector3(0,H*2-0.25,0),Vector3(w*2,0.25,d*2),INK)
	for s in [-1,1]:
		box(Vector3(s*(w-3.75),H-0.35,1.65),Vector3(7.5,0.35,d*2-3.3),FLOOR)
		for side in [-1,1]:
			var len_ = 1.55+side*0.25
			box(Vector3(s*(w-4+side*(2.2+len_/2)),H-0.35,-d+1.65),Vector3(len_,0.35,3.3),FLOOR)
		box(Vector3(0,H-0.35,s*(d-3.75)),Vector3(2*u,0.35,7.5),FLOOR)
		rail(Vector3(s*u,H,-v),Vector3(s*u,H,v))
		var a = -u
		var b = u
		if s==g.rise:
			if g.stair==1: b -= 4.2
			else: a += 4.2
		rail(Vector3(a,H,s*v),Vector3(b,H,s*v))
	wall(Vector3(0,0,-d),2*w,H,0)
	wall(Vector3(0,H,-d),2*w,H,0)
	chute_wall(H,d,PI)
	var foot = Vector3(g.stair*(u-2.1),0,-v*g.rise)
	var head = foot+Vector3(0,H,2*v*g.rise)
	stairs(foot,head,4.2,RUG,{"side":TRIM})
	for s in [-1,1]:
		rail(foot+R*s*2.02,head+R*s*2.02)

	for l in g.lifts:
		for k in 2:
			block(l.at+F*1.95+UP*k*H,Vector3(4.5,H,3.15))
	for wing in g.wings: branch(wing)
	cellar()
	box(g.desk+F*1.2,Vector3(6,1.08,1.05),TRIM)
	for p in [g.cafe,g.boots]: box(p+F*1.05,Vector3(2.6,0.9,1.25),TRIM)
	finish()
	done(false)

func wall(p,length,h,yaw):
	if length<=0.02: return
	box(p,Vector3(length,h,0.3),GRID if p.y<-1 else WALL,yaw)
	if seen: panel(p,length,h,yaw)

func rail(a,b):
	beam(a+UP*0.54,b+UP*0.54,0.09,1.1,INK,true)
	if not seen: return
	beam(a+UP*1.1,b+UP*1.1,0.158,0.116,GOLD)
	beam(a+UP*0.17,b+UP*0.17,0.14,0.19,TRIM)
	var n = ceili(a.distance_to(b)/1.58)
	for i in n+1:
		var p = a.lerp(b,float(i)/n)
		beam(p,p+UP*1.21,0.168,0.168,TRIM)
		turned(p,[[0.124,1.12],[0.14,1.19],[0.082,1.24],[0,1.28]],GOLD,8,false)
		if i==n: continue
		var m = a.lerp(b,(i+0.5)/n)
		var off = (b-a)/n*0.389
		for s in [-1,1]:
			beam(m+off*s+UP*0.6,m+UP*1.06,0.14,0.044,GOLD)
			beam(m+off*s+UP*0.6,m+UP*0.18,0.14,0.044,GOLD)

func branch(t):
	var s = t.side
	var z = t.z
	var x = (w+t.len*0.5)*s
	var y = t.y
	for k in [-1,1]:
		var a = z+3.7*k
		var b = k*d
		wall(Vector3(s*w,y,(a+b)/2),absf(b-a),H,-s*PI/2)
		wing_wall(t,k)
	box(Vector3(x,y-0.35,z),Vector3(t.len,0.35,7.4),FLOOR)
	if y>0: box(Vector3(x,y+H-0.3,z),Vector3(t.len,0.3,7.4),INK)
	else: box(Vector3(x,y+H-0.4,z),Vector3(t.len,0.05,7.4),INK)
	wall(Vector3(s*(w+t.len),y,z),7.4,H,-s*PI/2)

func cellar():
	var x = g.ramp*(w-4)
	var a = Vector3(x,0,d)
	var b = Vector3(x,-H,d+12)
	for s in [-1,1]:
		var t = x+3.4*s
		wall(Vector3((t+w*s)/2,0,d),absf(w*s-t),H,PI)
		wall(Vector3(t,-H,d+6),12,H*2,-s*PI/2)
		if s==g.ramp: wall(Vector3((t+w*s)/2,-H,d+12),absf(w*s-t),H,0)
		else: chute_wall(-H,d+12,0,t)
		wall(Vector3(s*w,-H,d+16.5),9,H,-s*PI/2)
	beam(a-UP*0.11,b-UP*0.11,6.8,0.2,GRID,true)
	beam(a+UP*4.75,b+UP*4.75,6.8,0.2,WALL,true)
	box(Vector3(0,-H-0.3,d+16.5),Vector3(w*2,0.3,9),GRID)
	box(Vector3(0,-0.3,d+16.5),Vector3(w*2,0.3,9),WALL)
	wall(Vector3(0,-H,d+21),w*2,H,PI)
	for s in [-1,1]:
		block(Vector3(s*(w-0.71),-H,d+16.5),Vector3(1.15,4.1,8.65))
		var pt = Vector3(s*(w-3.29),-H,d+19.7)
		prop("fantasy_props_megakit/barrel_holder",pt,PI,1.57)
	for a_ in g.valves:
		block(a_.position+B*0.47,Vector3(0.87,4.21,0.84))
	for i in 6:
		var foot = Vector3((i-2.5)*1.36,-H,d+12.835)
		prop("washing_machine/washing_machine_a7fc42a0",foot,PI,1.29)
		if i%2==1: prop("kitchen_objects/basket039",foot+UP*1.3,0.12,0.45,"none")
	deco(Vector3(0,-H+2.28,d+12.47),8.71,0.6,0.35,INK)
	text3(self,"THE   COMET      /      WASH   HOUSE",Vector3(0,-H+2.58,d+12.685),0,0.425)

func finish():
	if seen: dress()
	else: court()
	for x in [-1,1]:
		for z in [-1,1]:
			block(Vector3(u*x,0,v*z),Vector3(0.62,4.84,0.62))

func text3(parent, letters, pos, turn, height=0.38, ink=Color("ffe5a3")):
	if not seen: return
	var l = Label3D.new()
	l.font = Lib.font("fonts/oswald-variable")
	l.font_size = 60
	l.pixel_size = height/53
	l.text = letters
	l.outline_size = 2
	l.modulate = ink
	l.no_depth_test = false
	l.position = pos
	l.rotation.y = turn
	l.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	parent.add_child(l)

func prepare():
	var damask = ShaderMaterial.new()
	damask.shader = preload("res://play/night_porter/wall.gdshader")
	damask.set_shader_parameter("base",Color(NIGHT[g.style]))
	give(WALL,damask)
	sky_mat = ShaderMaterial.new()
	sky_mat.shader = preload("res://play/night_porter/city.gdshader")
	give(SKY,sky_mat)
	for n in [[GOLD,"ecaa48",0.49],[INK,"202338",0.08],[GILT,"ffda73",0.21]]:
		var m = StandardMaterial3D.new()
		m.albedo_color = Color(n[1])
		m.metallic = n[2]
		m.roughness = 0.34
		if n[0]!=INK:
			m.emission_enabled = true
			m.emission = Color("f39636")
			m.emission_energy_multiplier = 0.15 if n[0]==GOLD else 0.33
		give(n[0],m)
	lightbulb = glow(Color("ffcb76"),2.33)
	surface(MARBLE,3.12).roughness = 0.29
	surface(FLOOR,3.7).roughness = 0.73
	surface(FLOOR).normal_scale = 0.4
	surface(GRID,2.4).albedo_color=Color("91acb1")
	surface(MARBLE).normal_scale = 0.46

func deco(p,x,y,z,m,yaw=0.0):
	box(p,Vector3(x,y,z),m,yaw,"",false)

func panel(p,length,h,yaw):
	var save = frame
	frame = Transform3D(Basis(UP,yaw),p)
	deco(B*0.167,length,1.16,0.082,TRIM)
	deco(B*0.223,length,0.19,0.092,INK)
	deco(B*0.215+UP*0.194,length,0.043,0.074,GOLD)
	deco(B*0.215+UP*1.116,length,0.1,0.106,INK)
	deco(B*0.225+UP*1.213,length,0.04,0.106,GOLD)
	deco(B*0.215+UP*(h-0.67),length,0.33,0.24,TRIM)
	deco(B*0.23+UP*(h-0.712),length,0.056,0.23,GOLD)
	var count = maxi(1,roundi(length/1.44))
	for i in count:
		var x = (i+0.5)*length/count-length*0.5
		deco(Vector3(x,0.26,0.215),length/count-0.1,0.8,0.056,INK)
		deco(Vector3(x,0.315,0.252),length/count-0.196,0.69,0.021,TRIM)
	frame = save

func wing_wall(t,k):
	var s = t.side
	var y = t.y
	var z = t.z+k*3.7
	var x = s*(w+t.len/2)
	var yaw = 0 if k<0 else PI
	block(Vector3(x,y,z),Vector3(t.len,H,0.29))
	if not seen: return
	var prev = w
	for door in t.rooms:
		if door.sign!=k: continue
		var xx = absf(door.wall.x)
		piece(prev,xx-0.823,s,z,y,yaw)
		prev = xx+0.823
		doorway(door,yaw)
	piece(prev,w+t.len,s,z,y,yaw)

func piece(a,b,s,z,y,turn):
	var p = Vector3((a+b)*s*0.5,y,z)
	deco(p,b-a,H,0.3,WALL,turn)
	panel(p,b-a,H,turn)

func doorway(o,yaw):
	frame = Transform3D(Basis(UP,yaw),o.wall)
	deco(UP*2.67,1.66,H-2.67,0.3,WALL)
	deco(UP*2.61+B*0.175,2.05,0.16,0.35,TRIM)
	deco(UP*2.77+B*0.175,2.18,0.063,0.46,GOLD)
	deco(UP*2.87+B*0.16,1.43,0.53,0.094,INK)
	deco(UP*3.41+B*0.18,1.56,0.046,0.118,GOLD)
	text3(self,str(o.no),frame*Vector3(0,3.165,0.228),yaw,0.46)
	text3(self,o.guest,frame*Vector3(0,2.467,0.27),yaw,0.223)
	deco(UP*2.32+B*0.194,1.75,0.29,0.13,INK)
	for s in [-1,1]:
		deco(Vector3(s*0.892,0,0.13),0.204,2.65,0.39,TRIM)
		deco(Vector3(s*0.841,0.159,0.329),0.06,2.42,0.042,GOLD)
		deco(Vector3(s*1.03,0,-1.5),0.12,3,3.3,WALL)
	deco(Vector3(0,-0.15,-1.53),2.14,0.16,3.4,RUG)
	deco(Vector3(0,0,-3.2),2.02,3.1,0.18,TRIM)
	deco(Vector3(0,2.615,-1.58),2.08,0.12,3.3,TRIM)
	deco(Vector3(0,1.9,-3.02),0.67,0.332,0.13,lightbulb)
	var parent = Node3D.new()
	add_child(parent)
	parent.transform = frame
	var hinge = Node3D.new()
	parent.add_child(hinge)
	hinge.position = Vector3(-0.796,0,0.13)
	var door = Make.once("comet-suite",func(m):
		m.color = Color("753632")
		m.box("wood",Vector3(0.797,1.202,0),Vector3(1.618,2.405,0.126))
		for pair in [[0.507,0.62],[1.578,1.18]]:
			m.color = Color("ce8845")
			m.box("gold",Vector3(0.793,pair[0],0.064),Vector3(1.27,pair[1],0.048))
			m.color = Color("532735")
			m.box("wood",Vector3(0.793,pair[0],0.081),Vector3(1.2,pair[1]-0.075,0.048))
		m.color = Color("ffcb5f")
		m.ball("gold",Vector3(1.417,1.04,0.146),0.101)
		m.cut("gold",Vector3(0.79,1.61,0.121),Make.star(0.286,0.38,4),0.024))
	hinge.add_child(door)
	o.hinge = hinge
	var guest = Node3D.new()
	parent.add_child(guest)
	guest.position = Vector3(0.24,0,-1.29)
	guest.rotation.y = PI
	movers.append([o,guest])
	frame = Transform3D.IDENTITY

func rug(p,half,long,turn=0.0,colour=""):
	var a = MeshInstance3D.new()
	a.mesh = PlaneMesh.new()
	a.mesh.size = Vector2(half*2,long)
	var mat = ShaderMaterial.new()
	mat.shader = preload("res://play/night_porter/carpet.gdshader")
	mat.set_shader_parameter("width",half)
	mat.set_shader_parameter("velvet",Color(colour if colour else COVER[g.style]))
	a.material_override = mat
	a.transform = Transform3D(Basis(UP,turn),p+UP*0.019)
	add_child(a)

func dress():
	for t in g.wings:
		var p = Vector3((w+t.len*0.5)*t.side,t.y,t.z)
		rug(p,1.64,t.len,PI/2)
		for i in t.bays:
			var pt = Vector3((w+4.6+6.4*i)*t.side,t.y,t.z)
			lamp(pt+UP*3.35,Color("ffbc80"),3.8,6.75)
	rug(Vector3.ZERO,1.735,d*2-0.46)
	for s in [-1,1]:
		for y in [0,H]:
			rug(Vector3((w-4)*s,y,1.57),1.46,2*d-4.05)
			for z in [-1,1]:
				lamp(Vector3(s*(w-4),y+3.52,z*(d-4.5)),Color("ffbd78"),4,9)

	court()
	clock_face()
	reception()
	for l in g.lifts:
		lift(l)
	service()

func window(p,yaw,wide,broken=false):
	if not seen: return
	frame = Transform3D(Basis(UP,yaw),p)
	deco(UP*0.9+B*0.266,wide,3.01,0.096,INK)
	deco(UP*0.99+B*0.321,wide-0.22,2.83,0.02,SKY)
	for i in [-1,0,1]:
		deco(Vector3(i*wide*0.25,1,0.351),0.048,2.87,0.061,GOLD)
	deco(UP*3.16+B*0.353,wide,0.069,0.075,GOLD)
	deco(UP*0.85+B*0.346,wide+0.33,0.16,0.53,TRIM)
	deco(UP*3.95+B*0.346,wide+0.7,0.098,0.26,GOLD)
	for s in [-1,1]:
		for i in 4:
			var pt = Vector3(s*(wide*0.5-0.19+i*0.148),0,0.43)
			turned(pt,[[0.153,0.05],[0.094,1.47],[0.134,3.97]],RUG,8,false)
			turned(pt,[[0.1,1.42],[0.106,1.57]],GOLD,8,false)
		if broken and not frost:
			var hinge = Node3D.new()
			hinge.transform = frame*Transform3D(Basis(),Vector3(-wide*0.239,1,0.4))
			if not frost:
				add_child(hinge)
				frost = hinge
				var m = Make.new()
				m.color = Color("eda346")
				for z in [0.0,2.14]:
					m.box("gold",Vector3(wide*0.24,z,0),Vector3(wide*0.48,0.089,0.09))
				for x in [0.0,wide*0.48]:
					m.box("gold",Vector3(x,1.06,0),Vector3(0.092,2.2,0.09))
				m.color = Color("57aeeb")
				m.box("glass",Vector3(wide*0.24,1.055,0),Vector3(wide*0.48,2.14,0.03))
				hinge.add_child(m.node())
			else: hinge.free()
	lamp(B*0.93+UP*2.5,Color("67afff"),3.4,6)
	frame = Transform3D.IDENTITY

func sconce(p,yaw):
	if not seen: return
	frame = Transform3D(Basis(UP,yaw),p+UP*2.56)
	deco(F*0.012+B*0.227-UP*0.65,0.21,1.21,0.124,GOLD)
	deco(B*0.33-UP*0.38,0.39,0.76,0.28,lightbulb)
	for s in [-1,1]:
		deco(B*0.34+UP*s*0.394,0.45,0.08,0.33,GOLD)
		deco(B*0.48+R*s*0.14-UP*0.4,0.038,0.88,0.031,TRIM)
	lamp(B*0.85,Color("ffb25b"),2.25,4.45)
	frame = Transform3D.IDENTITY

func column(p):
	if not seen: return
	deco(p,0.75,0.5,0.75,INK)
	deco(p+UP*0.5,0.75,0.096,0.75,GOLD)
	deco(p+UP*0.598,0.59,3.69,0.59,TRIM)
	for s in [-1,1]:
		for t in [-1,1]: deco(p+Vector3(s*0.282,0.58,t*0.282),0.064,3.77,0.064,GOLD)
	for pair in [[4.28,0.69,GOLD],[4.37,0.83,INK],[4.47,0.98,GILT],[4.57,1.08,TRIM],[4.67,1.16,TRIM],[4.77,1.16,TRIM]]:
		deco(p+UP*pair[0],pair[1],0.115,pair[1],pair[2])

func court():
	for t in g.wings:
		var yaw = -PI/2*t.side
		var end = Vector3((w+t.len)*t.side,t.y,t.z)
		window(end,yaw,4.25,g.high_window.at.distance_to(end)<2)
		var post = Vector3(w*t.side,t.y,t.z)
		block(post+UP*3.52,Vector3(0.76,1.34,7.4))
		for k in [-1,1]:
			var a = t.z+k*3.7
			var b = k*d
			var size = absf(a-b)
			if seen and size>12:
				for sign_ in [-1,1]: mural(Vector3(t.side*(w-0.2),t.y+2.84,(a+b)/2+sign_*size*0.339),yaw,g.style)
			if size>5:
				var p = Vector3(t.side*w,t.y,(a+b)/2)
				window(p,yaw,minf(4.6,size-1.85))
				for z in [-1,1]:
					lounge(p+Vector3(-t.side*0.96,0,z*minf(3.76,size*0.32)),yaw+PI,z*k>0)
			column(post+B*k*3.48)
			block(post+B*k*3.48,Vector3(0.7,4.82,0.7))
			for i in t.bays:
				var s = -1 if k>0 else 1
				var pt = Vector3((w+1.46+i*6.4)*t.side,t.y,t.z+k*3.7)
				sconce(pt,PI if k>0 else 0.0)
				lounge(pt+B*s*0.86,PI if k<0 else 0,i%2==0)
		if seen:
			for j in t.bays:
				var x = (w+7.68+j*6.4)*t.side
				if j==t.bays-1:
					for s in [-1,1]: mural(Vector3(x-t.side*0.312,t.y+2.62,t.z+3.483*s),0 if s<0 else PI,g.style)
		var nums = "%d   -   %d"%[t.rooms[0].no,t.rooms[-1].no]
		deco(post+UP*3.86,7.42,0.98,0.48,TRIM,yaw)
		deco(post+UP*3.788,7.42,0.092,0.61,GOLD,yaw)
		deco(post+UP*3.53,4.55,0.96,0.755,INK,yaw)
		text3(self,nums,post+UP*4-R*t.side*0.403,yaw,0.584)
	for s in [-1,1]:
		for t in [-1,1]:
			column(Vector3(s*u,0,v*t))
			var p = Vector3(s*(w-3.9),0,t*(d-7.4))
			prop("chandelier/chandelier_lowpoly_e7a99b90",p+UP*3.28,0,1.57,"none")
		window(Vector3(s*4.56,H,-d),0,3.41)
		window(Vector3(s*3.25,H,d),PI,4.6)
		deco(Vector3(s*u,H-0.46,0),0.26,0.125,2*v,GOLD)
		deco(Vector3(0,H-0.46,s*v),2*u,0.125,0.26,GOLD)
		window(Vector3(s*2.95,0,d),PI,4.37)
		for y in [0,H]:
			sconce(Vector3(s*(w-1.3),y,-d),0)
		var x = s*(w-4)
		if s!=g.ramp:
			window(Vector3(x,0,d),PI,4.38)
			lounge(Vector3(x+s*2.04,0,d-1.14),s*0.39,true)
			lounge(Vector3(x-s*2.04,0,d-1.14),-s*0.39,false)
		else:
			window(Vector3(x,H,d),PI,4.38)
			deco(Vector3(x,3.74,d),6.8,1.15,0.52,INK)
			text3(self,"CELLAR",Vector3(x,4.19,d-0.299),PI,0.55)
	text3(self,"ARRIVALS",Vector3(0,3.99,d-0.628),PI,0.66)
	if not seen: return
	var ch = Vector3(-g.stair*1.68,0,0)
	for i in 3:
		var y = 6.25+i*0.64
		var rad = 1.78-i*0.44
		for j in 16:
			var p = B.rotated(UP,j*PI/8)*rad+UP*y+ch
			beam(p,ch+UP*y+B.rotated(UP,(j+1)*PI/8)*rad,0.098,0.104,GOLD)
			beam(p,p+UP*0.42,0.085,0.085,lightbulb)
			if j%4==0: beam(p,ch+UP*(y+0.51),0.061,0.064,GOLD)
	beam(ch+UP*6.28,ch+UP*10.24,0.136,0.166,GOLD)
	lamp(ch+UP*6.35,Color("ffbc70"),7.6,13)
	var pt = Vector3(g.stair*(u-2.1),0,-v*g.rise)
	for i in 27:
		var at = pt+Vector3(0,H*(i+1)/27.0,2*v*g.rise*(i+0.1)/27.0)
		deco(at,3.98,0.017,0.066,GOLD)
	for k in [-1,1]:
		for i in [0,1]:
			var z = lerpf(v*0.016,v*0.6,i)*g.rise
			var p = Vector3(g.stair*(u-2.1)+k*2.098,0,z)
			sconce(p-R*k*0.16,k*PI/2)
			deco(p+UP*0.15,0.094,2.05,1.18,INK)
		var p = pt+R*k*1.99
		turned(p,[[0.19,0],[0.19,0.4],[0.093,0.57],[0.128,1.4],[0.18,1.41]],GOLD,12,false)
		turned(p,[[0.156,1.41],[0.239,1.69],[0.169,1.94],[0.004,2.075]],lightbulb,12,false)
		lamp(p+UP*1.81,Color("ffba67"),2.4,5)

func lounge(p,yaw,plant):
	if plant:
		prop("potted_plant/potted_plant_2_ba0911be",p,yaw,1.17,"none")
	else:
		prop("holiday_bits/chair_large_red",p,yaw,1.24,"none")
	block(p,Vector3(0.9,1.04,0.76),yaw)

func reception():
	var pos = g.desk+F*1.2
	deco(pos+UP*1.026,6.29,0.11,1.26,MARBLE)
	deco(pos+UP*0.963,6.19,0.07,1.19,GOLD)
	deco(pos+UP*0.05,6.13,0.139,1.17,GOLD)
	for i in 5:
		var p = pos+Vector3((i-2)*1.17,0.233,0.53)
		deco(p,1.107,0.665,0.099,GOLD)
		deco(p+UP*0.037+B*0.058,1.03,0.588,0.06,INK)
		var m = glow(Color("ffc258"),0.68)
		for a in [-1,1]:
			for b in [-1,1]:
				var c = p+B*0.14+UP*0.334
				beam(c+R*a*0.22,c+UP*b*0.201,0.037,0.043,m)
	prop("bell/desk_bell_mqtt_ringer_e20f8582",pos+Vector3(0.71,1.142,0.272),0,0.31,"none")
	prop("fantasy_props_megakit/book_stack_1",pos+Vector3(-1.45,1.14,0),0.28,0.34,"none")
	for s in [-1,1]:
		var p = pos+Vector3(s*2.68,1.139,0)
		turned(p,[[0.24,0],[0.175,0.09],[0.04,0.168],[0.04,0.51]],GOLD,16,false)
		turned(p,[[0.346,0.49],[0.21,0.891],[0,0.91]],lightbulb,12,false)
		lamp(p+UP*0.84,Color("ffac4c"),1.54,4.5)
	var board = Vector3(0,1.26,-d+0.3)
	deco(board,6.32,2.92,0.18,TRIM)
	deco(board+UP*0.055+B*0.087,6.15,2.79,0.097,INK)
	for i in 4:
		var list = g.wings[i].rooms
		for j in list.size():
			var p = board+Vector3((i-1.5)*1.466,2.1-j*0.334,0.151)
			deco(p-UP*0.137,1.41,0.3,0.11,TRIM)
			text3(self,"%d  %s"%[list[j].no,list[j].guest],p+B*0.062,0,0.198)
	for i in 5:
		deco(board+Vector3((i-2)*1.466,0.068,0.21),0.032,2.184,0.069,GOLD)
	text3(self,"THE  VELVET  COMET",board+Vector3(0,2.536,0.266),0,0.417)
	lamp(board+UP*1.89+B*1.71,Color("ffc270"),3.6,6)
	for p in [g.cafe,g.boots]:
		deco(p+F*1.05+UP*0.86,2.71,0.069,1.34,GOLD)
		deco(p+F*2.02,2.69,3.23,0.31,TRIM)
		deco(p+F*1.834+UP*1.24,2.54,1.77,0.105,INK)
		text3(self,"CAFE" if p==g.cafe else "SHINE",p+UP*2.644+F*1.717,0,0.48)
		deco(p+F*1.5+UP*1.601,2.52,0.087,0.56,GOLD)
		lamp(p+UP*2.4+F*0.49,Color("ffbf74"),1.72,4.1)
		if p==g.cafe:
			prop("ultimatefood/cookingpot2_soup",p+R*0.754+F*1.04+UP*0.94,PI,0.263,"none")
			prop("teapot/teapot_255e4a26",p-R*0.73+F*1.046+UP*0.94,PI,0.287,"none")
			prop("kitchen_objects/fruitbowl001",p+F*1.48+UP*1.7,0,0.233,"none")
		else:
			for s in [-1,1]:
				prop("fantasy_props_megakit/bookgroup_medium_2",p+R*0.59*s+F*1.486+UP*1.69,PI,0.29,"none")

func lift(l):
	var p = l.at+F*0.32
	for s in [-1,1]:
		deco(p+R*2.19*s+F*1.44,0.21,2*H,3.01,TRIM)
		deco(p+R*2.12*s,0.31,2*H,0.285,GOLD)
		deco(p+R*2.131*s+B*0.145,0.147,2*H,0.14,INK)
		deco(p+R*1.897*s,0.101,2*H,0.092,GILT)
		deco(p+R*1.75*s+F*0.12,0.216,2*H,0.215,TRIM)
	for k in 2:
		var head = p+UP*k*H
		deco(head+UP*3.37,4.34,1.81,0.46,TRIM)
		deco(head+UP*3.51+B*0.21,3.84,0.926,0.216,INK)
		deco(head+UP*3.32+B*0.108,4.17,0.093,0.351,GOLD)
		text3(self,"FREIGHT" if l.goods else "LIFT",head+UP*3.965+B*0.348,0,0.525)
		for s in [-1,1]:
			deco(head+R*s*1.537+UP*3.82+B*0.356,0.114,0.325,0.123,lightbulb)
		deco(head+R*1.83+UP*1.08+B*0.19,0.18,0.51,0.152,INK)
		deco(head+R*1.83+UP*1.231+B*0.278,0.118,0.184,0.055,lightbulb)
		lamp(head+UP*3.12+B*1.214,Color("ffd594"),2.35,5.4)
	var m = Make.new()
	m.color = Color("57313a")
	m.box("wood",UP*0.011,Vector3(4.12,0.102,3.24))
	m.color = Color("ffca62")
	for y in [0.094,0.953,2.653]:
		m.box("gold",Vector3(0,y,-1.31),Vector3(4,0.11,0.07))
	m.color = Color("542b34")
	m.box("wood",Vector3(0,1.91,-1.43),Vector3(4.1,3.79,0.14))
	m.color = Color("ecb559")
	for i in 9:
		m.box("gold",Vector3((i-4)*0.47,1.78,-1.319),Vector3(0.028,3.56,0.06))
	m.color = Color("511d36")
	m.box("cloth",Vector3(0,1.66,-1.243),Vector3(1.5,1.5,0.092))
	m.color = Color("ffee73")
	m.cut("gold",Vector3(0,1.66,-1.141),Make.star(0.574,0.4,8),0.04)
	l.node.add_child(m.node())
	l.screen = []
	for k in 2:
		var gate = Make.new()
		gate.color = Color("3e2433" if l.goods else "523044")
		for s in range(-5,6):
			gate.box("metal",Vector3(s*0.316,1.7,0),Vector3(0.121 if l.goods else 0.314,3.4,0.086))
		gate.color = Color("ffb94e")
		for s in [-1,1]:
			gate.tube("gold",Vector3(-1.71,1.71,0.104),Vector3(0,1.71+s*1.57,0.104),0.055)
			gate.tube("gold",Vector3(1.71,1.71,0.104),Vector3(0,1.71+s*1.57,0.104),0.055)
			gate.box("gold",Vector3(0,1.7+1.61*s,0.057),Vector3(3.526,0.091,0.127))
		gate.cut("gold",Vector3(0,1.72,0.095),Make.gear(0.48) if l.goods else Make.star(0.51,0.42,8),0.057)
		var node = gate.node()
		node.position = p+UP*H*k
		add_child(node)
		l.screen.append(node)

func chute_wall(y,z,turn,edge=null):
	var x = g.chute.x
	for s in [-1,1]:
		var a = x+1.39*s
		var b = edge if edge!=null and s==g.ramp else w*s
		wall(Vector3((a+b)*0.5,y,z),absf(a-b),H,turn)
	block(Vector3(x,y,z),Vector3(2.79,H,0.29))
	deco(Vector3(x,y+3.43,z),2.79,H-3.43,0.31,WALL)

func service():
	var p = Vector3(g.ramp*(w-4),0,d)
	for s in [-1,1]:
		var edge = p+R*s*2.56+UP*0.027
		beam(edge,edge+B*12-UP*H,0.104,0.025,GOLD)
		for i in 9:
			var stripe = edge+(B*12-UP*H)*((i+0.55)/9.0)
			beam(stripe,stripe+R*s*0.656+B*0.33-UP*0.143,0.188,0.031,GOLD)
	for k in 4:
		var pt = p+(B*12-UP*H)*((k+0.5)*0.25)
		lamp(pt+UP*3.26,Color("ff8d50"),3.83,5.8)
		deco(pt+UP*4.47,2.95,0.196,0.281,lightbulb)
	for s in [-1,1]:
		for h in [0.64,1.13,3.19]:
			var pt = p+UP*h+R*3.155*s
			beam(pt,pt+B*12-UP*H,0.175,0.18,GOLD)
		lamp(Vector3(8*s,-1.85,d+16),Color("6ed1ec"),5.64,8.57)
		for i in 6:
			var pt = Vector3(s*(w-0.72),-H,d+12.85+1.39*i)
			turned(pt,[[0.432,0],[0.51,0.4],[0.51,3.85],[0.38,4.1],[0.09,4.31]],TRIM,12,false)
			for y in [0.4,0.91,3.09,3.83]:
				turned(pt,[[0.54,y],[0.54,y+0.155]],GOLD,12,false)
	for h in [0.39,0.86,3.26,3.77]:
		deco(Vector3(0,-H+h,d+20.44),2*w-0.75,0.24,0.24,GOLD)
	for i in 3:
		var c = [Color("ff363a"),Color("239eff"),Color("ffca3d")][i]
		var a = g.valves[i].position+B*0.398
		turned(a,[[0.45,0],[0.45,0.33],[0.215,0.52],[0.215,4.84]],TRIM,14,false)
		for y in [0.59,1.564,3.27]:
			turned(a,[[0.29,y],[0.29,y+0.205]],GOLD,14,false)
		deco(a+UP*2.33+F*0.24,2.96,0.811,0.176,INK)
		text3(self,g.VALVES[i].to_upper(),a+UP*2.745+F*0.358,PI,0.554,c)
		var m = Make.new()
		m.color = c
		m.ring("paint",Transform3D(Basis(R,PI/2),Vector3.ZERO),0.486,0.081)
		for j in 5:
			m.tube("paint",Vector3.ZERO,UP.rotated(B,j*TAU/5)*0.45,0.055)
		m.color = Color("e8bf6a")
		m.tube("gold",F*0.113,B*0.331,0.124)
		var knob = m.node()
		g.valves[i].add_child(knob)
		knob.position = UP*1.29
		g.valves[i].set_meta("wheel",knob)
		lamp(a+UP*2.34+F*1.46,c,3.7,5)
	lamp(Vector3(0,-1.7,d+15.5),Color("ffc78a"),4.1,9.9)
	var puddle = MeshInstance3D.new()
	puddle.mesh = PlaneMesh.new()
	puddle.mesh.size = Vector2(6.73,6.33)
	var mat = ShaderMaterial.new()
	mat.shader = preload("res://play/night_porter/water.gdshader")
	puddle.material_override = mat
	puddle.position = g.wet+UP*0.032
	add_child(puddle)
	g.pipe.water = puddle
	var spout = g.wet+B*3.34+R*2.94
	turned(spout,[[0.144,0],[0.144,3.43]],GOLD,12,false)
	beam(spout+UP*1.9,spout+UP*1.9+F*1.04,0.197,0.181,GOLD)
	beam(spout+UP*1.9,spout+UP*1.9+R*0.64,0.182,0.183,GOLD)
	var a = Vector3(g.chute.x,H,d)
	var b = Vector3(g.chute.x,-H,d+12)
	for s in [-1,1]:
		beam(a+R*1.41*s+UP*1.85,b+R*1.41*s+UP*1.85,0.19,4.33,INK)
		beam(a+R*1.21*s+UP*0.68,b+R*1.21*s+UP*0.68,0.124,0.157,GOLD)
		deco(a+R*1.49*s,0.282,3.48,0.76,TRIM)
		deco(a+R*1.46*s+F*0.41,0.14,3.48,0.06,GOLD)
		deco(b+R*1.44*s,0.23,3.78,0.71,GOLD)
	for i in 6:
		var mid = a.lerp(b,(i+0.5)/6.0)
		deco(mid+UP*3.23,2.52,0.09,0.2,lightbulb)
		if i%2==0: lamp(mid+UP*2.42,Color("ffae50"),2.1,4.3)
	beam(a-UP*0.1,b-UP*0.1,2.864,0.15,GOLD)
	beam(a+UP*3.57,b+UP*3.57,2.864,0.26,INK)
	deco(a+UP*3.18,3.42,0.937,0.8,INK)
	text3(self,"LAUNDRY",a+F*0.42+UP*3.62,PI,0.45)
	text3(self,"LINENS",b+B*0.42+UP*3.6,0,0.46)
	var bin = g.wash.node
	bin.add_child(Lib.make("basket/clothes_basket_8a3f51d3",0.97))
	var towel = Lib.make("towel/provence_bath_towel_royal_blue",0.16)
	bin.add_child(towel)
	towel.position.y = 0.89

func clock_face():
	var m = Make.new()
	m.color = Color("16253d")
	m.tube("paint",F*0.11,B*0.03,1.82,48)
	m.color = Color("f7bb4b")
	for radius in [1.83,1.62,1.551,1.19,0.42]:
		m.ring("gold",Transform3D(Basis(R,PI/2),B*0.048),radius,0.035 if radius<1.72 else 0.077,48)
	for i in 48:
		var t = Basis(B,i*TAU/48)
		m.box("gold",Transform3D(t,t*UP*1.389+B*0.064),Vector3(0.052,0.29 if i%4==0 else 0.086,0.038))
	for i in 12:
		m.cut("gold",UP.rotated(B,i*TAU/12)*1.036+B*0.071,Make.star(0.093,0.34,4),0.027)
	m.cut("gold",B*0.084,Make.star(0.76,0.41,12),0.039)
	m.color = Color("ffc967")
	m.ball("glow",B*0.18,0.163)
	var disk = m.node()
	disk.position = Vector3(0,H+2.52,-d+0.656)
	add_child(disk)
	dial = []
	for i in 2:
		m = Make.new()
		m.color = Color("fff5ae")
		m.tube("glow",Vector3(0,-0.19,0.166),Vector3(0,0.93+i*0.52,0.166),0.063,8,0.021)
		var n = m.node()
		disk.add_child(n)
		dial.append(n)
	lamp(disk.position+B*1.86,Color("ffbf69"),1.93,4.6)

func mural(p,turn,key):
	var m = Make.once("Comet landscape "+str(key),func(a):
		a.color = Color("edb054")
		a.box("gold",Vector3.ZERO,Vector3(2.61,1.67,0.122))
		a.color = Color("2a1632")
		a.box("paint",B*0.042,Vector3(2.49,1.55,0.131))
		a.color = Color(["51598d","23828a","9a385d"][key])
		a.box("cloth",B*0.11,Vector3(2.28,1.34,0.027))
		a.color = Color("ffce6a")
		a.cut("gold",Vector3(0.46,0.19,0.139),Make.circle(0.352,28),0.023)
		a.color = Color("36244d")
		a.cut("paint",B*0.165,PackedVector2Array([Vector2(-1.14,-0.67),Vector2(1.14,-0.67),Vector2(1.14,0.13),Vector2(0.44,-0.185),Vector2(-0.257,0.15),Vector2(-0.516,0.04),Vector2(-0.826,0.253),Vector2(-1.14,0.15)]),0.024)
		a.color = Color("e19364")
		for i in 4:
			a.box("paint",Vector3(0.46,-0.295-i*0.096,0.198),Vector3(0.44-i*0.086,0.034,0.023))
		a.color = Color("fff4ad")
		for q in [Vector3(-0.31,0.37,0.179),Vector3(-0.85,0.469,0.18),Vector3(0.88,0.46,0.186)]:
			a.cut("gold",q,Make.star(0.075,0.38,4),0.016))
	m.transform = Transform3D(Basis(UP,turn),p)
	add_child(m)

