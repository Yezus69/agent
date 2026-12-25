extends RefCounted

const M=preload("res://kit/items_make.gd")
const U=Vector3.UP
const X=Vector3.RIGHT
const Z=Vector3.BACK
var w
var code:=[]
var keys:=[]
var lights:=[]
var played:=0
var p:Vector3
var side:float

func build(world,r):
	w=world
	var g=w.game
	var a=w.art
	var root=w.deck
	var remaining:=[1,2,3]
	while remaining:code.append(remaining.pop_at(r.randi_range(0,remaining.size()-1)))
	side=-w.side
	p=Vector3(side*23.4,4.9,9.3)
	g.solid(root,p-U*.55,Vector3(8.8,1.1,12.8))
	for z in [-4,4]:
		g.solid(root,p-U*4.65+X*side*1.5+Z*z,Vector3(1.36,7.3,1.36),true)
	var start:=Vector3(side*18.25,0,9.3)
	var pole:Node3D=g.solid(root,start+U*3.4,Vector3(.53,6.8,.53),true)
	pole.add_to_group("climb")
	pole.add_to_group("pole")
	for j in 3:
		var t:Node3D=g.marker(root,p+Z*(j-1)*4,"bell "+str(j+1))
		keys.append(t)
		if Lib.dark:continue
		var m:=M.new()
		m.color=[a.RED,a.MINT,a.GOLD][j]
		m.tube("wood",Vector3.ZERO,U*.23,1.5,24)
		m.color=a.GOLD
		m.ring("gold",U*.21,1.51,.08,24)
		t.add_child(m.node())
		a.model(t,"holiday_bits/bell_decorated",U*.22,1.57,PI*.5*side)
		a.label(t,U*2.35,str(j+1))
		m=M.new()
		m.color=a.CREAM
		m.ring("glow",U*.34,1.44,.074,24)
		var light:=m.node()
		t.add_child(light)
		lights.append(light)
		light.hide()
	if Lib.dark:return
	var m:=M.new()
	for z in [-4,4]:
		var place:Vector3=p+X*side*1.5+Z*z
		m.color=w.hue
		m.tube("wood",place-U*8.3,place-U*.94,.68,12)
		m.color=a.GOLD
		for y in [-.98,-4.7,-7.16]:
			m.ring("gold",place+U*y,.71,.17)
		m.color=a.INK
		m.tube("metal",place-U*9.16,place-U*7.3,.26)
	m.color=a.INK
	m.box("wood",p-U*.55,Vector3(8.8,1.1,12.8),.16)
	m.color=a.GOLD
	for s in [-1,1]:
		m.box("paint",p+X*s*4.19-U*.12,Vector3(.23,.48,12.31),.05)
		m.box("paint",p+Z*s*6.15-U*.12,Vector3(8.62,.48,.23),.05)
	for j in 17:
		m.color=a.RED if j%2==0 else a.CREAM
		m.tube("paint",start+U*j*.4,start+U*(j+1)*.4,.265,10)
	m.color=a.GOLD
	m.ball("gold",start+U*6.94,.38)
	a.label(root,p+U*3.72+X*side*1.3,"CHIMES  /  X")
	root.add_child(m.node())

func roads():
	var foot:Vector3=w.position+Vector3(side*18.25,0,9.3)
	Yard.spot("pole",foot,1.0)
	Yard.spot("pole top",foot+U*5.8,1.0)
	Yard.spot("chimes",w.position+p,3.6)
	Yard.road(str(int(side),"/1"),"pole")
	Yard.road("pole","pole top","climb")
	Yard.road("pole top","chimes","jump")

func step():
	if 4 in w.got:return
	var h=w.hero
	var g=w.game
	if h.position.distance_to(w.position+p)>7.65:return
	g.title="Shop song"
	g.tip="X ring the bells in the order on the hoop"
	g.count="%d / 3" % played
	if not Input.is_action_just_pressed("x"):return
	for j in 3:
		if not g.close(keys[j].global_position,1.95):continue
		if code[played]!=j+1:
			played=0
			for n in lights:n.hide()
			g.notice("Wrong note!")
			h.take_hit(.12,keys[j],"a sour note",2.0)
		else:
			if lights:lights[j].show()
			played+=1
			g.note(1.0+played*.22)
			if played==3:
				Yard.did("code")
				Yard.did("riddle")
				w.win(4,"Shop song")
		return
