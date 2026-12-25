extends RefCounted

const M=preload("res://kit/items_make.gd")
const U=Vector3.UP
const R=Vector3.RIGHT
const B=Vector3.BACK
const O=Vector3.ZERO
const GOLD=Color("ffbc48")
const CREAM=Color("fff0c9")
const RED=Color("e23d54")
const INK=Color("24204a")
const MINT=Color("4cd9b6")
const BROWN=Color("864137")
const GRASS=Color("329666")
const PINK=Color("fe819c")
const DECK:=["7fca4f","294468","fcb074","78e6f2","bf7045","b3d9fa","ffbe96"]
const PATTERN:=["168777","427f80","af4646","5dc2fb","ffba6d","effbff","f594aa"]
const TRIM:=[GRASS,RED,Color("3878d1"),MINT,RED,Color("5091cc"),PINK]
var a
var w
var k
var deck
var m
var r

func build(art,world):
	a=art
	r=a.r
	w=world
	k=w.kind
	deck=w.deck
	m=M.new()
	a.scenery(deck,k,false,w.peaks)
	var material:Material=a.finish([5,2,3,3,4,5,2][k],Color(DECK[k]),Color(PATTERN[k]),[4.,4.2,3.,2.1,1.5,3.,5.25][k])
	if k==3:
		for sign_ in [-1,1]:
			a.surface(deck,B*sign_*14,Vector2(42,14),material)
		_pool()
	else:
		a.surface(deck,O,Vector2(42,42),material)
		m.color=BROWN
		m.box("wood",-U*1.1,Vector3(42,2.15,42),.15)
	for i in 4:
		m.base=Transform3D(Basis(U,i*PI/2.),O)
		m.color=TRIM[k]
		m.box("wood",B*20.9-U*.4,Vector3(42.8,.94,.8),.12)
		m.color=GOLD
		m.box("gold",B*21.31-U*.39,Vector3(42.5,.19,.08))
		m.color=CREAM
		m.box("paint",B*20.03,Vector3(40,.012,.09),.01)
		for j in range(-9,10):
			m.color=GOLD
			m.ball("gold",B*20.92+R*j*2.15,.145,1.22,7)
	m.base=Transform3D.IDENTITY
	_wings()
	match k:
		0:_garden()
		1:_gameboard()
		2:_keep()
		4:_rail()
		5:_snow()
		6:_sweets()
	_gate()
	var all=m.node()
	deck.add_child(all)
	for pl in w.peaks:_step(pl)

func _wings():
	for i in 12:
		var dir:=B.rotated(U,TAU*(i+.5)/12.)
		var p:Vector3=dir*19.25/maxf(absf(dir.x),absf(dir.z))
		if p.distance_to(Vector3(-w.side*18,0,9.3))<8.2 or p.distance_to(w.base)<5.6 or absf(p.z-1)<4 and k==4 or absf(p.x)>18 and absf(p.z)>17:continue
		var height:float=r.randf_range(3.4,6.5)
		var yaw:=atan2(dir.x,dir.z)
		if k==3 and absf(p.z)<7:continue
		a.sprout(a.node(deck,p),k,i,height,yaw)
	for j in 4:
		var p:Vector3=Vector3(18.1,0,18.1).rotated(U,j*PI*.5)
		if k in [0,5,6]:
			var house:="holiday_bits/gingerbread_house_decorated" if k==6 else "holiday_bits/christmas_tree_decorated" if k==5 else "toy_animal/bunny_racer"
			a.model(deck,house,p,5.35,atan2(p.x,p.z))
		if k==2:a.turret(deck,p,10.,j)
		if k==1:a.model(deck,"dice/dice_d796ac8f",p,4.83,.08)
		if k==3:a.model(deck,"lighthouse/low_poly_lighthouse_c8699147",p,9.5)
		if k==4:a.model(deck,"holiday_bits/gingerbread_house_decorated",p,5.75,atan2(p.x,p.z))

func _gate():
	for s in [-1,1]:
		var p:Vector3=w.base+R*s*3.1-B*2.05
		m.color=GOLD
		m.tube("gold",p,p+U*4.3,.082,9)
		m.ball("glow",p+U*4.34,.19,1,9)
		m.color=TRIM[k]
		m.box("cloth",p+U*3.7+R*s*.66,Vector3(1.32,.97,.11))
		m.color=CREAM
		m.cut("paint",p+U*3.72+R*s*.66,M.star(.36),.16)
	for j in 3:
		m.color=GOLD
		m.cut("paint",Transform3D(Basis(R,-PI/2),w.base+B*j*1.5+U*.022),M.arrow(.66),.044)

func _garden():
	for j in 128:
		var p:=Vector3(r.randf_range(-19,19),0,r.randf_range(-19,19))
		if p.distance_to(w.base)<3 or absf(p.x)<2:continue
		m.color=GRASS if j%2 else Color("c6ea67")
		m.tube("paint",p,p+U*.35+R*.13,.1,5,.016)
		m.tube("paint",p,p+U*.2-R*.12,.08,4,.016)
		if j%3==0:
			m.color=CREAM if j%2 else GOLD
			m.cut("paint",Transform3D(Basis(R,-1.35),p+U*.3),M.star(.28,.57,6),.055)
	gear(Vector3(0,.035,5),3.75)
	gear(Vector3(-6,.035,-5),2.9)
	a.model(deck,"toy_animal/chicken_racer",Vector3(0,0,-17.5),3.8,PI-.45)

func gear(p:Vector3,rad:float):
	m.color=Color("b6763c")
	m.cut("wood",Transform3D(Basis(R,-PI/2),p),M.gear(rad,16),.11)
	m.color=GOLD
	m.ring("gold",p+U*.05,rad*.68,.083,40)
	m.color=TRIM[k]
	m.tube("paint",p,p+U*.11,rad*.44,24)
	m.color=CREAM
	m.cut("paint",Transform3D(Basis(R,-PI/2),p+U*.136),M.star(rad*.37),.05)

func _keep():
	for i in [-1,1]:
		a.turret(deck,Vector3(5.9*i,4.38,6),4.7,i+1)
		m.color=RED
		m.box("wood",Vector3(i*5.9,2.04,6),Vector3(3.2,4.08,3.2),.12)
		m.color=CREAM
		m.box("wood",Vector3(i*5.9,4.17,6),Vector3(3.4,.48,3.4))
		for j in 3:
			m.color=TRIM[k]
			m.box("paint",Vector3(i*19.5,.48,j*3-4),Vector3(1.3,.96,2.91),.08)
	m.color=GOLD
	m.box("wood",Vector3(0,3.8,6),Vector3(8.62,1.26,2.8),.1)
	for j in 7:
		m.color=RED if j%2 else CREAM
		m.box("wood",Vector3(j*1.25-3.75,4.86,6),Vector3(.96,1.22,2.52),.1)
	for i in range(-3,4):
		m.color=CREAM
		m.cut("paint",Vector3(i*1.26,3.8,7.41),M.star(.43),.08)

func _gameboard():
	for p in w.errand.stops:
		m.color=RED
		m.tube("cloth",p-U*.095,p+U*.031,1.91,28)
	for j in range(-4,5):
		for i in range(-4,5):
			m.color=Color("9ecdc5")
			var p:=Vector3(i*4.2,0,j*4.2)
			if j%2==0 and i%2==0:
				m.cut("paint",Transform3D(Basis(R,-PI/2),p),M.star(.52,.61),.029)
			else:m.ring("paint",p,.24,.04,12)

func _pool():
	for s in [-1,1]:
		m.color=Color("53a7cb")
		m.box("paint",B*s*14-U*1.74,Vector3(42,3.39,14))
		m.color=CREAM
		m.tube("paint",B*s*7-R*21,B*s*7+R*21,.17)
	m.color=Color("1a659f")
	m.box("paint",-U*3.26,Vector3(42,.5,14))
	a.surface(deck,U*.2,Vector2(42,14),preload("res://play/toy_planets/water.tres"))
	for j in range(-3,4,2):
		var p:=Vector3(j*4.4,-.02,4 if j%3 else -4)
		if p.distance_to(w.errand.stops[0])>4 and p.distance_to(w.errand.stops[2])>4:
			a.model(deck,"toy_boat/coast_guard_boat",p,2.55,r.randf_range(0,TAU))
	var x:float=w.side
	var stem:=R*x*20.1-B*4
	m.color=CREAM
	m.tube("paint",stem-U*3,stem+U*8,.69)
	m.color=GOLD
	m.tube("gold",stem+U*7.5,stem+U*7.5-R*x*6,.67)
	m.color=Color("60dafa")
	for j in 14:
		var p:Vector3=stem-R*x*5.73+B*(j-6.5)*.27
		m.tube("glass",p,p+U*7.4,.24,8)
		m.color=Color("cbf7ff")
		m.ball("paint",p+U*.38,.39,1,7)
		m.color=Color("60dafa")

func _rail():
	for z in [-.06,2.06]:
		m.color=INK
		m.box("metal",Vector3(0,.085,z),Vector3(42,.14,.14))
		m.color=CREAM
		m.box("paint",Vector3(0,.16,z),Vector3(42,.01,.12))
	for j in range(-18,19):
		m.color=BROWN
		m.box("wood",Vector3(j*1.12,.02,1),Vector3(.46,.12,3.4))
	for z in [-4.2,6.1]:
		m.color=INK
		m.box("paint",Vector3(0,0,z),Vector3(41,.04,.34))
		m.color=GOLD
		for j in range(-16,17):
			m.box("paint",Vector3(j*1.22,.025,z),Vector3(.76,.033,.26),.008)
	for j in range(-3,4):
		a.model(deck,"holiday_bits/present_a_"+["red","green","yellow","blue"][j%4],Vector3(j*2,0,19),1.95,.15*j)
	a.model(deck,"holiday_bits/train_locomotive",Vector3(4,0,-15),3.2,PI*.5)

func _snow():
	for i in 35:
		var p:=Vector3(r.randf_range(-19,19),0,r.randf_range(-19,19))
		m.color=Color("d3f1ff")
		m.ball("cloth",p,r.randf_range(.5,1.95),.12,9)
	for i in 7:
		a.model(deck,"holiday_bits/snowball_pile",Vector3(-18,0,-12+4*i),1.2)

func _sweets():
	for i in 28:
		var p:=Vector3(r.randf_range(-19,19),.018,r.randf_range(-19,19))
		m.color=CREAM
		m.ring("paint",p,.98,.052,14)
		m.color=[RED,MINT,Color("b7784f")][i%3]
		m.cut("paint",Transform3D(Basis(R,-PI/2),p),M.heart(.56),.033)
	for i in range(-2,3):
		a.model(deck,"holiday_bits/candycane_small",Vector3(3*i,0,-18),4.7,PI)

func _step(pl):
	var z:float=pl.z*.5
	var root:Node3D=a.node(pl.node,U*.66)
	var q:=M.new()
	q.color=TRIM[k]
	q.turned("wood",O,[[0,-1.32],[z-.25,-1.32],[z,-1.08],[z,-.17],[z-.14,-.08],[0,-.08]],32)
	q.color=GOLD
	q.ring("gold",U*-.85,z,.077,32)
	q.ring("gold",U*-.19,z,.052,32)
	q.color=Color(DECK[k])
	q.tube("cloth",U*-.13,O,z-.073,32)
	q.color=CREAM
	q.ring("paint",O,z-.34,.05,32)
	if k==1:
		q.color=CREAM
		for j in pl.i%6+1:
			var p:=R.rotated(U,j*TAU/(pl.i%6+1))*z*.45
			q.tube("paint",p-U*.062,p+U*.03,z*.094,10)
	elif k==6:
		q.color=CREAM
		for j in 15:
			var p:=B.rotated(U,j*TAU/15.)*(z-.12)
			q.ball("paint",p-U*.23,.39,.74,7)
	elif k in [0,4]:
		q.color=GOLD
		q.cut("paint",Transform3D(Basis(R,PI/2),O),M.gear(z*.66),.03)
	else:
		q.color=CREAM
		q.cut("paint",Transform3D(Basis(R,PI/2),O),M.star(z*.61,.48,6 if k==5 else 5),.028)
	if pl.i%3==0:
		q.color=MINT
		q.ring("glow",-U*.46,z,.095,28)
	q.color=INK
	q.turned("metal",O,[[0,-2.5],[z*.28,-2.3],[z*.39,-1.32]],18)
	q.color=GOLD
	q.ring("glow",-U*2.32,z*.28,.09,18)
	var landing:=q.node()
	landing.add_to_group("keep_opaque")
	root.add_child(landing)
