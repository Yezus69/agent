extends RefCounted

const M=preload("res://kit/items_make.gd")
const U=Vector3.UP
const R=Vector3.RIGHT
const B=Vector3.BACK
const Z=Vector3.ZERO
const BRASS=Color("e89c3b")
const LIGHT=Color("ffe59b")
const WOOD=Color("713843")
const BERRY=Color("ac2044")
const TEAL=Color("105769")
const INK=Color("211534")
const PACK=["holiday_bits/present_a_green","mixed_bag_1/chicken_plushie_a","holiday_bits/present_b_red","holiday_bits/gingerbread_house","holiday_bits/train_locomotive","holiday_bits/present_a_yellow","teddy_bear/teddy_bear_db618e3f","rocket/low_poly_rocket_cb7bd0af","holiday_bits/snowman_b","holiday_bits/present_c_blue"]
var a
var m
var r
var shop

func build(art,parent):
	a=art
	r=art.r
	shop=parent
	a.surface(shop,Z,Vector2(41,41),a.finish(0,Color("da9755"),Color("be1f3c")))
	for j in 4:
		var wall:Node3D=a.node(shop,Z,j*PI/2)
		m=M.new()
		for i in [-2,-1,0,1,2]:
			m.base=Transform3D(Basis.IDENTITY,Vector3(7.7*i,0,-19.65))
			if (abs(i)==1 and j%2==0) or (i==0 and j%2!=0):
				_window()
			else:
				_shelf(wall,i==0 and j==0)
		m.base=Transform3D.IDENTITY
		m.color=BRASS
		m.box("wood",Vector3(0,13.7,-19),Vector3(40.6,0.58,2.35))
		m.color=INK
		m.box("cloth",Vector3(0,19,-20),Vector3(41,10,1))
		_string(Vector3(-20,13,-14.7),Vector3(0,12.4,-14.7),j)
		_string(Vector3(0,12.4,-14.7),Vector3(20,13,-14.7),j)
		var mesh=m.node()
		mesh.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		wall.add_child(mesh)
		a.lamp(wall,Vector3(-13,6,-15),Color("ffb467"),13.0,3.2)
		a.lamp(wall,Vector3(13,7,-15),Color("ffd280"),13.0,3.2)
		a.lamp(wall,Vector3(0,6,-16),Color("ffcc75"),12.0,2.9)
		a.model(wall,"holiday_bits/christmas_tree_decorated",Vector3(16.15,0,-16),10.8,2.5)
	_clock()
	a.lamp(shop,Vector3(0,4.2,9),Color("ffce88"),13.0,3.8)
	a.lamp(shop,Vector3(0,6.2,-3),Color("ffcb78"),16.0,4.0)
	var rail:=M.new()
	rail.color=BRASS
	for radius in [9.58,10.34]:
		rail.ring("gold",Z,radius,.054,112)
	rail.color=Color("6e352c")
	for i in 94:
		rail.base=Transform3D(Basis(U,i*TAU/94),Z)
		rail.box("wood",B*9.96,Vector3(.25,.05,1.39),0.015)
	shop.add_child(rail.node())

func _shelf(wall:Node3D,back:bool):
	m.color=INK
	m.box("paint",U*6.8,Vector3(7.9,14,.4))
	for x in [-3.8,3.8]:
		m.color=WOOD
		m.box("wood",R*x+U*6.75+B,Vector3(.44,13.5,2))
		m.color=BRASS
		m.box("paint",R*x+U*6.75+B*2,Vector3(.17,13.45,.1))
	for j in 4:
		var h:=.41+j*3.32
		m.color=WOOD.lightened(.03*j)
		m.box("wood",U*h+B,Vector3(7.55,.48,2.16))
		m.color=BRASS
		m.box("paint",U*h+B*2.08,Vector3(7.38,.12,.11))
		if back and j<3:continue
		for k in 3:
			var id:String=PACK[r.randi()%PACK.size()]
			var tall:float=r.randf_range(1.4,2.36)
			if id in [PACK[4],PACK[9]]:tall=1.26
			var p:=Vector3((k-1)*2.32,h+.24,1.12)
			a.model(wall,id,m.base*p,tall,PI+r.randf_range(-.45,.45))

func _window():
	m.color=Color("303075")
	m.box("glow",U*7,Vector3(7.8,14,.4))
	for j in 42:
		m.color=[LIGHT,Color("84c5fa"),Color("ffc28b")][j%3]
		var p:=Vector3(r.randf_range(-3.62,3.62),r.randf_range(3.0,13.7),.22)
		m.cut("glow",p,M.star(r.randf_range(.045,.17),.38,4),.035,.004)
	for x in [-3.7,-1.3,1.3,3.7]:
		m.color=TEAL
		m.box("paint",R*x+U*6.9+B*.49,Vector3(.22,13.9,.5))
	for y in [2.8,7.2,11.6]:
		m.box("paint",U*y+B*.49,Vector3(7.7,.21,.51))
	m.color=WOOD
	m.box("wood",U*1.4+B,Vector3(7.8,2.84,2))
	m.color=BRASS
	m.box("paint",U*2.87+B,Vector3(7.8,.3,2.4))
	m.color=BERRY
	for x in [-3.55,3.55]:
		m.tube("cloth",R*x+U*3+B,R*x+U*13.65+B,.32,10,.96)

func _string(p:Vector3,q:Vector3,j:int):
	var last:=p
	for k in range(1,17):
		var t:=k/16.0
		var cur:=p.lerp(q,t)-U*(sin(t*PI)*3.5)
		m.color=BRASS
		m.tube("paint",last,cur,.046,5)
		m.color=LIGHT if (k+j)%3 else Color("ff784b")
		m.ball("glow",cur-U*.1,.165,1.2,7)
		if k%4==2:
			m.color=BRASS
			m.tube("gold",cur,cur-U*1.05,.028,5)
			m.color=LIGHT
			m.cut("glow",cur-U*1.4,M.star(.51),.12)
		last=cur

func _clock():
	var root:Node3D=a.node(shop,a.g.DOOR)
	m=M.new()
	m.color=WOOD
	m.box("wood",U*4.4,Vector3(8.0,8.8,2.8),.26)
	m.color=BERRY
	m.box("wood",U*4+B*1.41,Vector3(6.3,8,.27),.12)
	for s in [-1,1]:
		var p:Vector3=s*R*3.66+B*1.38
		m.color=BRASS
		m.turned("gold",p,[[.55,0],[.55,.7],[.35,.8],[.35,7.2],[.56,7.6],[.56,8.1]])
		m.color=LIGHT
		m.ball("glow",p+U*8.54,.43)
	var center:=U*6.58+B*1.85
	var tr:=Transform3D(Basis(R,PI*.5),center)
	m.color=BRASS
	m.ring("gold",tr,3.76,.38,48)
	m.color=INK
	m.tube("paint",center-B*.47,center+B*.06,3.55,56)
	m.color=LIGHT
	m.ring("glow",tr,3.36,.066,48)
	for k in 12:
		var v:=U.rotated(B,k*PI/6)
		m.tube("glow",center+v*2.51+B*.1,center+v*3.08+B*.1,.09,7)
	m.color=BRASS
	for v in [U.rotated(B,.28)*2.6,U.rotated(B,-1.82)*1.85]:
		m.tube("gold",center+B*.21,center+v+B*.21,.155,10,.035)
	m.color=LIGHT
	m.cut("glow",center+B*.3,M.star(.59),.17)
	var foot:=U*1.84+B*1.88
	m.color=BRASS
	m.box("gold",foot,Vector3(5.45,3.72,.6),.26)
	m.color=TEAL
	m.box("paint",foot+B*.31,Vector3(4.94,3.44,.35),.18)
	m.color=LIGHT
	m.cut("glow",foot-R*1.65+B*.57,M.star(.67),.15)
	a.clock=a.label(root,foot+B*.66+R*.63,"",.023)
	a.clock.billboard=BaseMaterial3D.BILLBOARD_DISABLED
	root.add_child(m.node())
	a.lamp(root,U*4.2+B*4,Color("ffb955"),9,4.2)
