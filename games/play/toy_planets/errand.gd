extends RefCounted

const M = preload("res://kit/items_make.gd")
const U:=Vector3.UP
const X:=Vector3.RIGHT
const Z:=Vector3.BACK
const O:=Vector3.ZERO
const LABELS:=["Safe in the nest","Off the felt","Breach the keep","Veil of foam","The night mail","Lights in the storm","The doll's supper"]
const FLAVORS:=["berry","lemon","mint"]
const TINTS:=[Color("ed4b6d"),Color("ffbe29"),Color("42d697")]
var w
var g
var a
var k:int
var h
var home:Node3D
var stops:=[]
var goods:=[]
var sources:=[]
var spotlights:=[]
var covered:=[]
var batch:=[]
var cart:AnimatableBody3D
var next:=0
var left:=0.0
var traveled:=0.0

func make(world,r:RandomNumberGenerator):
	w=world
	g=w.game
	a=w.art
	k=w.kind
	h=w.hero
	home=w.deck
	for j in 3:
		var p:=Vector3((1 if j%2==0 else -1)*w.side*r.randf_range(11,16),0,r.randf_range(10,14)-j*9)
		stops.append(p)
	match k:
		0,6:_deliveries(r)
		1,2:_barricades()
		3:_bath()
		4:_express()
		5:_lamps()

func _deliveries(r):
	var colors:=[0,1,2]
	for i in (2 if k==0 else 3):
		var f:int=colors.pop_at(r.randi_range(0,colors.size()-1))
		var p:Vector3=stops[i]
		var dest:Vector3=Vector3(-w.side*14,0,12) if k==0 else Vector3(-w.side*6,0,15)
		dest+=X*(i-1)*3.8 if k==6 else X*w.side*(i*4.0-1.2)
		var t:Node3D=g.marker(home,dest,"nest" if k==0 else FLAVORS[f]+" plate",Vector3(3,1,3))
		var b:RigidBody3D=g.rigid(home,p+U*.5,.91)
		b.add_to_group("carry")
		b.collision_mask=9
		b.set_meta("fruit",f)
		goods.append(b)
		sources.append(p)
		batch.append(t)
		Yard.thing(b,"lost chick" if k==0 else FLAVORS[f]+" cake",{"size":Vector3.ONE,"good":true,"use":true})
		if not Lib.dark:
			var m:=M.new()
			if k==0:
				a.model(b,"mixed_bag_1/chicken_plushie_a",-U*.46,.98,PI)
				m.color=Color("ad5837")
				m.tube("wood",O,U*.22,1.48,24)
				m.color=a.GOLD
				for j in 3:m.ring("cloth",U*(.22+j*.15),1.26+j*.05,.11,24)
				a.model(t,"mixed_bag_1/chicken_plushie_b",U*.2-X*.87,1.59,PI+.52)
				a.label(t,U*2.29,"NEST",.009)
			else:
				cake(b,f)
				m.color=TINTS[f]
				m.tube("paint",O,U*.16,1.66,28)
				m.color=a.CREAM
				m.ring("paint",U*.16,1.43,.11,28)
				a.label(t,U*(1.49+i*.38),FLAVORS[f].to_upper(),.01)
			t.add_child(m.node())
	if k==6:
		for i in goods.size():
			covered.append(false)
			var cabinet:Node3D=g.marker(home,sources[i],"sweet drawer",Vector3(2,1,2))
			spotlights.append(cabinet)
			goods[i].hide()
			if Lib.dark:continue
			var m:=M.new()
			m.color=a.RED
			m.box("wood",U*.66,Vector3(1.95,1.35,1.8),.12)
			m.color=a.CREAM
			m.box("paint",U*.64+Z*.91,Vector3(1.67,.96,.1),.08)
			m.color=a.GOLD
			m.ball("gold",U*.66+Z*1.03,.2)
			cabinet.add_child(m.node())
			a.label(cabinet,U*1.9,"X")

func cake(b,f):
	var m:=M.new()
	m.color=TINTS[f]
	m.tube("cloth",-U*.45,U*.1,.44,14,.55)
	m.color=a.CREAM
	m.ball("paint",U*.12,.51,.54)
	m.color=TINTS[f]
	m.ball("shiny",U*.43,.2)
	b.add_child(m.node())

func _barricades():
	for j in 3:
		var stack:=[]
		var p:Vector3=stops[j]
		var t:Node3D=g.marker(home,p,"dice circle" if k==1 else "block tower",Vector3(3,3,3))
		batch.append(t)
		if not Lib.dark:
			var m:=M.new()
			m.color=a.GOLD
			m.ring("gold",O,1.87,.091,32)
			m.color=a.CREAM
			m.ring("paint",O,1.62,.042,32)
			t.add_child(m.node())
		for i in (2 if k==1 else 4):
			var pos:=Vector3(0,.78+i*1.52,0) if k==1 else Vector3((i%2-.5)*1.54,.78+floori(i/2)*1.52,0)
			var b:RigidBody3D=g.rigid(home,p+pos,1.5)
			stack.append(b)
			Yard.thing(b,"die" if k==1 else "block",{"size":Vector3.ONE*1.5,"use":true})
			if Lib.dark:continue
			if k==1:
				a.model(b,"dice/dice_d796ac8f",-U*.75,1.5,i*PI/2)
			else:
				a.block(b,TINTS[(j+i)%3],i)
		goods.append(stack)

func _bath():
	for d in [-1,1]:
		g.solid(home,Vector3(0,-1.7,d*14),Vector3(42,3.4,14))
	g.solid(home,-U*3.5,Vector3(42,1,14))
	var zone:=Area3D.new()
	zone.collision_layer=16
	zone.collision_mask=0
	zone.set_meta("kind","water")
	zone.set_meta("top",0.22)
	zone.add_to_group("zone")
	home.add_child(zone)
	var c:=CollisionShape3D.new()
	var shape:=BoxShape3D.new()
	shape.size=Vector3(42,3.65,14)
	c.position.y=-1.48
	c.shape=shape
	zone.add_child(c)
	stops=[Vector3(w.side*12,-1,4),Vector3(-w.side*10,-1,1),Vector3(w.side*16,-1,-4)]
	for p in stops:
		var pearl:Node3D=g.marker(home,p,"pearl",Vector3.ONE,false)
		batch.append(pearl)
		if not Lib.dark:
			var m:=M.new()
			m.color=a.CREAM
			m.ball("gem",U*1.55,.54)
			m.color=a.GOLD
			m.ring("gold",U*1.5,.83,.075)
			pearl.add_child(m.node())

func _express():
	var lever:Node3D=g.marker(home,stops[0],"station bell")
	batch.append(lever)
	a.pad(lever,0,w.hue)
	cart=AnimatableBody3D.new()
	cart.sync_to_physics=false
	home.add_child(cart)
	cart.position=Vector3(w.side*13,0,1)
	var c:=CollisionShape3D.new()
	var box:=BoxShape3D.new()
	box.size=Vector3(6.6,1.32,4.4)
	c.position.y=.66
	c.shape=box
	cart.add_child(c)
	Yard.thing(cart,"mail train",{"size":box.size,"good":true})
	a.train(cart,w.side)

func _lamps():
	for j in 3:
		var t:Node3D=g.marker(home,stops[j],"frost lantern")
		batch.append(t)
		if not Lib.dark:
			a.model(t,"holiday_bits/lantern_decorated",O,2.56)
			a.label(t,U*3.2,str(j+1))
			var m:=M.new()
			m.color=a.GOLD
			m.ring("glow",U*.15,1.5,.085)
			m.ball("glow",U*1.3,.69)
			var light:=m.node()
			t.add_child(light)
			a.lamp(light,U*1.3,a.GOLD,7,4)
			light.hide()
			spotlights.append(light)

func _clear(j:int) -> bool:
	var p:Vector3=stops[j]
	for b in goods[j]:
		var q:Vector3=b.position-p
		if q.y>1.7 and absf(q.x)<1.45 and absf(q.z)<1.45:return false
		if k==1 and Vector2(q.x,q.z).length()<1.97:return false
	return true

func _advance():
	Yard.treat(LABELS[k])
	M.sparkle(g,h.position+U,a.GOLD)
	next+=1
	if next>=batch.size():
		w.win(1,LABELS[k])

func _delivery():
	for i in range(next,goods.size()):
		var item:RigidBody3D=goods[i]
		if h.hands.holds==item:continue
		if item.position.y < -3.0 or absf(item.position.x)>20.5 or absf(item.position.z)>20.5:
			item.position=sources[i]+U*.6
			item.linear_velocity=O
			item.angular_velocity=O
		if k==6 and not covered[i] and Input.is_action_just_pressed("x") and g.close(spotlights[i].global_position,2.15):
			covered[i]=true
			g.remove(spotlights[i])
			item.show()
			Yard.did("open drawer")
			Yard.treat("revealed a cake")
		var d:Vector3=item.global_position-batch[i].global_position
		if d.y<-.5 or d.y>1.6 or Vector2(d.x,d.z).length()>1.72:continue
		Yard.did("helped" if k==0 else "serve")
		if k==6:Yard.did("sort")
		item.freeze=true
		item.remove_from_group("carry")
		item.collision_layer=0
		item.collision_mask=0
		item.position=batch[i].position+U*.68
		item.rotation=O
		Yard.forget(item)
		for list in [goods,sources,batch,covered,spotlights]:
			if list.size()>i:
				var tmp=list[next]
				list[next]=list[i]
				list[i]=tmp
		_advance()
		break

func step(d):
	if k==4:
		var prev:=cart.position.x
		cart.position.x=w.side*13.0*cos(g.clock*.46)
		if next==1 and not 1 in w.got and h.is_on_floor() and g.close(cart.global_position+U*1.32,3.45,.28) and h.position.y>1.23:
			traveled+=absf(cart.position.x-prev)
			if traveled>=14:
				Yard.did("ride")
				w.win(1,LABELS[k])
	if 1 in w.got:return
	match k:
		0,6:_delivery()
		1,2:
			for i in range(next,3):
				if _clear(i):
					Yard.did("topple" if k==2 else "push")
					g.remove(batch[i])
					for list in [stops,batch,goods]:
						var tmp=list[next]
						list[next]=list[i]
						list[i]=tmp
					_advance()
					break
		3:
			if g.close(batch[next].global_position,1.7,2.45):
				if next==2:Yard.did("find hidden")
				Yard.did("take")
				g.remove(batch[next])
				_advance()
		4:
			if next==0 and g.close(batch[0].global_position,1.8) and Input.is_action_just_pressed("x"):
				g.remove(batch[0])
				Yard.treat("rang the bell")
				next=1
		5:
			left-=d
			if left<0 and next>0:
				next=0
				for n in spotlights:n.hide()
				g.notice("The storm blew them out!")
			if g.close(batch[next].global_position,1.85) and Input.is_action_just_pressed("x"):
				if next==0:left=23.0-10.0*Yard.hard
				if next==2:Yard.did("in time")
				if spotlights:spotlights[next].show()
				Yard.did("light")
				Yard.did("timed switch")
				_advance()

func want() -> Dictionary:
	var at=batch[mini(next,batch.size()-1)]
	var press:=""
	var action:="wind"
	var radius:=.4
	match k:
		0,6:
			if h.hands.holds:
				var i:=goods.find(h.hands.holds)
				if i>=0:at=batch[i]
				action="deliver"
				press="x"
			elif k==6 and not covered[next]:
				at=spotlights[next]
				action="open"
				press="x"
			else:
				at=goods[next]
				action="pick up"
				press="x"
		1,2:
			action="knock down"
			var best:=INF
			for b in goods[next]:
				var d:Vector3=b.position-stops[next]
				if Vector2(d.x,d.z).length()<(2.0 if k==1 else 1.82) and d.length()<best:
					at=b
					best=d.length()
			press="zr"
		3:action="swim"
		4:
			if next==0:press="x"
			else:
				return {"what":"ride the train","at":cart.global_position+U*1.32,"verb":"ride",
					"far":func():return h.position.distance_to(cart.global_position+U*1.32)+2*(14-traveled)}
		5:press="x"
	var info:={"what":action+" "+str(next),"at":at,"verb":action,"radius":radius}
	if press and h.position.distance_to(at.global_position)<(2.6 if press=="zr" else 1.72):
		info.press=press
	return info

func guide():
	g.title=LABELS[k]
	g.count="%d / %d" % [next,batch.size()]
	match k:
		0,6:
			var i:=goods.find(h.hands.holds)
			if i>=0:
				g.tip="X set down in nest • B to toss" if k==0 else "X serve on the "+FLAVORS[goods[i].get_meta("fruit")]+" plate"
			elif k==6 and not covered[next]:
				g.tip="Open a sweet drawer with X"
			else:
				g.tip="Pick up a lost chick with X" if k==0 else "X take a cake • Match its plate"
		1:g.tip="Punch both dice out of each gold circle"
		2:g.tip="Knock over the three block towers • ZR"
		3:g.tip="Swim for pearls • Look behind the foam"
		4:
			g.tip="X ring the station bell" if next==0 else "Jump aboard • Stay on the mail car"
			g.count="" if next==0 else "%d / 14 m" % traveled
		5:
			g.tip="X light the lamps in order before they go out"
			if next>0:g.count="%d / 3    %d s" % [next,ceili(left)]
