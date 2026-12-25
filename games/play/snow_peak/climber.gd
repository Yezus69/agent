extends Node3D
const Make = preload("res://kit/items_make.gd")
const COAT := Color("fa4b1c")
const GOLD := Color("ffae29")
const INK := Color("1d2235")
const BOOT := Color("502f31")
const JADE := Color("206467")
const FUR := Color("ffedc6")
const V := Vector3.UP

var g
var trunk
var head
var scarf
var limbs := []
var pick
var phase := 0.0
var mount := 0.0
var walking := 0.0
var old := 0.0

func part(m,root=self):
	var q = m.node()
	root.add_child(q)
	return q

func line(m, color:Color, a:Vector3,b:Vector3,w:float,k:=0.0):
	m.color = color
	m.tube("cloth",a,b,w,10,w if k==0 else k)

func angled(at:Vector3,rot:=0.0) -> Transform3D:
	return Transform3D(Basis(Vector3.BACK,rot),at)

func equip(game):
	g=game
	var m := Make.new()
	m.color = COAT
	m.turned("cloth",Vector3.ZERO,[[0,-0.11],[0.235,-0.11],[0.23,0.03],[0.19,0.08],[0.25,0.38],[0.22,0.51],[0.15,0.56],[0,0.57]],12)
	m.color = Color("c73410")
	m.turned("cloth",Vector3.ZERO,[[0.212,0.06],[0.236,0.1],[0.23,0.18],[0.21,0.19],[0.246,0.21],[0.244,0.28],[0.235,0.29]],12)
	line(m,INK,Vector3.ZERO,0.073*V,0.237)
	m.color = GOLD
	m.box("metal",Vector3(0,0.04,-0.24),Vector3(0.13,0.082,0.04))
	for j in [-1.0,1.0]:
		line(m,INK,Vector3(j*0.14,0.03,-0.17),Vector3(j*0.167,0.48,-0.183),0.034)
		line(m,INK,Vector3(j*0.167,0.48,-0.183),Vector3(j*0.148,0.47,0.2),0.042)
		m.color = GOLD
		m.box("metal",Vector3(j*0.145,0.24,-0.184),Vector3(0.07,0.05,0.042))
	m.color = Color("193749")
	m.box("cloth",Vector3(0,0.29,0.246),Vector3(0.402,0.50,0.278),0.075)
	m.color = JADE
	m.box("cloth",Vector3(0,0.31,0.33),Vector3(0.388,0.39,0.16),0.06)
	m.color = Color("3e8981")
	m.box("cloth",Vector3(0,0.427,0.39),Vector3(0.395,0.15,0.107),0.045)
	line(m,BOOT,Vector3(-0.24,0.599,0.28),Vector3(0.24,0.599,0.28),0.111)
	line(m,GOLD,Vector3(-0.22,0.599,0.28),Vector3(0.22,0.599,0.28),0.115)
	for j in [-1.0,1.0]:
		m.color = BOOT
		m.box("cloth",Vector3(j*0.132,0.36,0.44),Vector3(0.038,0.23,0.028))
		line(m,INK,Vector3(j*0.117,0.599,0.28),Vector3(j*0.155,0.599,0.28),0.119)
	m.color = FUR
	m.cut("cloth",Vector3(0,0.41,0.458),Make.shape("cross",0.061),0.015,0.002)
	for j in 3:
		m.color = GOLD
		m.ring("cloth",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3(-0.076,0.18,0.426+0.021*j)),0.124-j*0.005,0.016,18)
	line(m,INK,Vector3(0.23,0.018,0.26),Vector3(0.239,0.49,0.28),0.037)
	line(m,GOLD,Vector3(0.235,0.26,0.27),Vector3(0.24,0.53,0.28),0.04)
	m.color = FUR
	for j in 16:
		var a := TAU*j/16
		m.ball("cloth",Vector3(0.212*cos(a),0.546+0.052*sin(a),0.212*sin(a)),0.078,0.92,7)
	line(m,Color("b71927"),0.54*V,0.66*V,0.204,0.185)
	trunk=part(m)
	m=Make.new()
	m.color=Color("b4102e")
	m.cut("cloth",Vector3.ZERO,PackedVector2Array([Vector2(-0.04,0),Vector2(-0.24,-0.06),Vector2(-0.48,0),Vector2(-0.72,-0.065),Vector2(-0.68,0.095),Vector2(-0.48,0.15),Vector2(-0.21,0.08),Vector2(0.02,0.11)]),0.035)
	m.color=GOLD
	m.box("cloth",angled(Vector3(-0.59,0.05,0.022),-0.19),Vector3(0.032,0.161,0.017))
	scarf=part(m,trunk)
	scarf.position=Vector3(-0.05,0.55,0.17)
	m=Make.new()
	m.color=Color("a75333")
	m.ball("cloth",Vector3.ZERO,0.206,1.15)
	line(m,INK,-0.18*V,-0.045*V,0.171,0.22)
	line(m,Color("e02d21"),-0.166*V,-0.096*V,0.20,0.218)
	line(m,INK,-0.035*V,0.071*V,0.221)
	m.color=Color("ffa738")
	m.box("shiny",Vector3(0,0.02,-0.185),Vector3(0.343,0.12,0.114),0.052)
	m.color=GOLD
	m.turned("cloth",Vector3.ZERO,[[0.216,0.055],[0.223,0.135],[0.195,0.21],[0.122,0.28],[0.035,0.31],[0,0.31]],14)
	line(m,Color("f86114"),V*0.058,V*0.148,0.235,0.228)
	m.color=FUR
	m.ball("cloth",Vector3(0,0.333,0.02),0.082,1.0,8)
	m.color=INK
	m.box("metal",Vector3(0,0.105,-0.222),Vector3(0.136,0.096,0.066))
	m.color=FUR
	m.box("glow",Vector3(0,0.113,-0.254),Vector3(0.088,0.064,0.028))
	head=part(m,trunk)
	head.position=Vector3(0,0.767,-0.025)
	m=Make.new()
	line(m,BOOT,-0.14*V,V*0.35,0.024)
	line(m,GOLD,0.08*V,V*0.36,0.028)
	m.color=Color("a7cbd9")
	m.cut("metal",Transform3D(Basis(V,PI/2),0.35*V),PackedVector2Array([Vector2(-0.126,0.058),Vector2(0.11,0.035),Vector2(0.305,-0.085),Vector2(0.1,-0.029),Vector2(-0.131,-0.012)]),0.055,0.006)
	pick=part(m)
	for j in [-1.0,1.0]:
		var pieces := []
		for arm in [false,true]:
			for i in 2:
				m=Make.new()
				m.color=COAT if arm else Color("273247")
				m.turned("cloth",Vector3.ZERO,[[0,-0.12],[0.082,-0.09],[0.11,0.14],[0.094,0.75],[0.086,1.03],[0,1.11]],10)
				if arm:
					line(m,GOLD,V*0.49,V*0.65,0.11)
					if i==1: line(m,INK,V*0.74,V*0.95,0.101)
				elif i==1:
					line(m,BOOT,V*0.34,V*0.96,0.112,0.095)
					line(m,GOLD,V*0.39,V*0.49,0.115)
				pieces.append(part(m))
			m=Make.new()
			if not arm:
				m.color=BOOT
				m.box("cloth",Vector3(0,-0.016,-0.05),Vector3(0.186,0.159,0.306),0.055)
				m.color=INK
				m.box("cloth",Vector3(0,-0.082,-0.052),Vector3(0.2,0.067,0.334))
				m.color=GOLD
				m.box("cloth",Vector3(0,0.016,-0.092),Vector3(0.19,0.068,0.055))
			else:
				m.color=INK
				m.ball("cloth",Vector3.ZERO,0.094,1.13,10)
				m.color=Color("a24e29")
				m.ball("cloth",Vector3(-j*0.067,0.012,-0.047),0.046)
			pieces.append(part(m))
		limbs.append(pieces)

func bone(piece, a: Vector3,b: Vector3):
	var d:=b-a
	var x:= d.normalized().cross(Vector3.BACK)
	if x.length()<0.001: x=Vector3.RIGHT
	x=x.normalized()
	piece.transform=Transform3D(Basis(x,d,x.cross(d).normalized()),a)

func bend(pieces,i:int,a:Vector3,c:Vector3,axis:Vector3,l:float):
	var u:=c-a
	var b:=(a+c)*0.5+axis.slide(u.normalized()).normalized()*sqrt(maxf(0.001,l*l-0.25*u.length_squared()))
	bone(pieces[i],a,b)
	bone(pieces[i+1],b,c)
	pieces[i+2].position = c

func step():
	var dt:float=g.time-old
	old=g.time
	var riding:bool=g.stage==g.RIDE
	var climbing:bool=g.path>=0
	var resting:bool=climbing and not g.swing and g.holds()[g.row].kind==1 and g.reach<=0.001
	var jumping:bool=climbing and g.target_hold().kind==3 and g.reach>0
	var airborne:bool=g.leap>0
	var swing:bool=g.swing
	mount=move_toward(mount,float(climbing),dt*4)
	walking=move_toward(walking,float(not riding and not climbing and g.v.length()>0.3),dt*7)
	phase=g.stride
	visible=not g.lens
	var dig := 0.0
	if g.busy!="": dig=sin(PI*clampf(g.wait/(1.65 if g.busy=="dig" else 0.55),0,1))
	var pose := 0.0
	if g.axe>0: pose=sin(PI*g.axe/0.68)
	var up:float=0.84+0.046*walking*absf(cos(phase))-0.21*dig-0.07*mount
	if riding: up=1.09
	if g.brace: up-=0.15
	trunk.position=Vector3(0,up,0.07*mount)
	trunk.rotation=Vector3(-0.21*walking-0.28*mount-0.56*dig,0.17*sin(phase)*walking-0.65*pose,clampf(-g.v.x*0.038,-0.3,0.3) if riding else 0.06*sin(phase)*mount)
	if g.reset>0: trunk.rotation.x-=0.8
	head.rotation=Vector3(0.1+mount*0.49+0.1*sin(g.time*2),0.18*sin(g.time*1.6),0)
	scarf.rotation=Vector3(0,0.82+0.28*sin(g.time*5)+0.18*g.wind,0.42-0.29*walking+0.19*sin(g.time*8))
	pick.visible = not riding
	for k in 2:
		var j:=2.0*k-1
		var cycle:float=phase+PI*k
		var hip: Vector3 = trunk.position+Vector3(j*0.13,-0.012,0)
		var foot := Vector3(j*0.15,0.11+walking*maxf(sin(cycle),0)*0.26,walking*cos(cycle)*0.35)
		if climbing:
			foot=_contact(k,false)
			if resting: foot=Vector3(j*0.18,0.108,-0.04)
			if swing: foot=Vector3(j*0.21,-0.03,0.03)
			if jumping: foot=Vector3(j*0.18,0.24+0.12*j,0.12)
		if airborne: foot.y+=0.16+j*0.09
		if riding: foot=Vector3(j*0.32,0.456,0.09*j)
		bend(limbs[k],0,hip,foot,Vector3(j*0.21,0,-1),0.375)
		var shoulder:Vector3=trunk.transform*Vector3(j*0.237,0.421,0)
		var hand := shoulder+Vector3(j*0.094,-0.48+0.14*walking,-0.11-0.34*walking*cos(cycle))
		if climbing:
			hand=_contact(k,true)
			if jumping: hand=shoulder+Vector3(j*0.11,0.37,-0.32)
			if resting: hand=shoulder+Vector3(j*0.1,-0.21,-0.36)
		if swing: hand=shoulder+Vector3(-j*0.18,0.4,-0.23)
		if airborne: hand=shoulder+Vector3(j*0.36,0.29,-0.18)
		if riding: hand=Vector3(j*0.315,0.86,-0.67)
		if k==1:
			hand+=Vector3(-pose*0.48,pose*0.68+dig*0.2,-0.25*pose-dig*0.26)
			pick.position=hand
			pick.rotation=Vector3(-0.4+0.32*cos(cycle)-pose*1.56,-0.25,-0.16)
		bend(limbs[k],3,shoulder,hand,Vector3(j*0.62,-1,0.6),0.295)

func _contact(k:int,hand:bool) -> Vector3:
	var from:Vector3=g.holds()[g.row].p
	var to:Vector3=g.target_hold().p
	var steps:=ceili(from.distance_to(to)/0.47)
	var phase_:float=steps*g.reach
	var offset:float=(k+int(hand))%2
	var plant:=floorf((phase_-offset+0.75)/2)*2+offset
	var u:=smoothstep(0.75,1.25,phase_-plant)
	var local:Vector3=from.lerp(to,clampf((plant+2*u)/steps,0,1))-g.p
	var lift:=sin(u*PI)
	if hand: return local+Vector3((k*2-1)*0.29,1.37+0.086*lift,-0.64+0.18*lift)
	return local+Vector3((k*2-1)*0.19,0.23+lift*0.18,-0.16+0.09*lift)
