extends RefCounted
const Make = preload("res://kit/items_make.gd")
const INK = Color("271d39")
const IVORY = Color("fff2bb")
const GOLD = Color("ffb12e")
const SCARLET = Color("e6304d")
const GREEN = Color("78ce59")

static func pose(x,y,z,rx=0.,ry=0.,rz=0.) -> Transform3D:
	return Transform3D(Basis.from_euler(Vector3(rx,ry,rz)),Vector3(x,y,z))

static func folk(kind:int,tint:Color) -> MeshInstance3D:
	return Make.once("dewfolk%d"%kind,func(m):
		var leader:=kind==3
		m.color=Color("154464") if leader else IVORY
		m.turned("paint",Vector3.ZERO,[[0,.06],[.18,.07],[.205,.16],[.15,.33],[.12,.39],[0,.39]],12)
		m.color=INK
		m.ball("paint",Vector3(0,.418,-.03),.231,.93,12)
		for side in [-1,1]:
			m.color=IVORY
			m.ball("paint",Vector3(.088*side,.44,-.237),.036,1.58,8)
			m.color=Color("ff7462")
			m.ball("paint",Vector3(.16*side,.373,-.177),.032,.66,8)
			m.color=Color("693727")
			m.ball("paint",Vector3(.102*side,.075,-.066),.092,.79,8)
			m.color=IVORY
			m.ball("paint",Vector3(.2*side,.19,-.073),.069,1.09,8)
		m.color=SCARLET if leader else tint.darkened(0.22)
		m.ring("paint",Vector3(0,.278,0),.184,.055,14)
		m.color=GOLD if leader else tint
		if leader:
			m.turned("paint",Vector3.ZERO,[[0,.57],[.38,.52],[.428,.56],[.4,.59],[.25,.63],[.2,.78],[.08,.815],[0,.815]],20)
			m.color=SCARLET
			m.turned("paint",Vector3.ZERO,[[.247,.636],[.238,.69]],20)
			m.cut("paint",pose(.18,.9,.03,.09,.16,-.41),[Vector2(-.065,-.26),Vector2(-.075,.03),Vector2(.045,.19),Vector2(.09,.02),Vector2(.056,-.12)],.041)
			m.color=IVORY
			m.ball("paint",Vector3(0,.812,0),.081,.49,10)
			m.color=Color("913d28")
			m.tube("paint",Vector3(.27,.02,-.12),Vector3(.317,.82,-.12),.028,8)
			m.color=GOLD
			m.ring("paint",pose(.318,.9,-.12,PI/2),.095,.024,12)
			m.color=Color("54fff5")
			m.ball("paint",Vector3(.316,.89,-.12),.048,1.0,8)
			m.color=SCARLET
			m.cut("paint",pose(-.12,.225,.29,-1.13,.34,.36),[Vector2(-.105,-.23),Vector2(.0,-.16),Vector2(.105,-.23),Vector2(.063,.18),Vector2(-.063,.18)],.04)
		elif kind==0:
			m.turned("paint",Vector3.ZERO,[[0,.51],[.29,.50],[.33,.53],[.32,.57],[.27,.6],[.24,.71],[.15,.769],[0,.77]],12)
			m.color=IVORY
			for side in [-1,1]: m.tube("paint",Vector3(.195*side,.66,0),Vector3(.29*side,.82,0),.075,7,.012)
		elif kind==1:
			m.turned("paint",Vector3.ZERO,[[0,.54],[.28,.51],[.295,.55],[.26,.62],[.16,.73],[.045,.84],[0,.86]],12)
			m.color=GREEN
			for side in [-1,1]: m.ball("paint",pose(.072*side,.831,.02,.17,0,-.9*side),.057,2.3,7)
		else:
			m.turned("paint",Vector3.ZERO,[[0,.52],[.33,.49],[.347,.55],[.3,.68],[.235,.76],[.136,.806],[0,.83]],14)
			m.color=IVORY
			for i in 5:
				var a:=TAU*i/5
				m.ball("paint",pose(.248*sin(a),.717,.248*cos(a),.77,a),.059,.28,8)
			m.ball("paint",Vector3(0,.822,0),.076,.26,8)
	)

static func beetle(boss:bool) -> MeshInstance3D:
	return Make.once("dew_king" if boss else "dew_bug",func(m):
		m.color=INK
		m.ball("shiny",Vector3(0,.66,.15),.91,.73)
		m.ball("shiny",Vector3(0,.59,-.68),.64,.83)
		for side in [-1.,1.]:
			m.color=Color("80245b") if boss else Color("cc384b")
			m.ball("shiny",pose(.42*side,.94,.18,.05,-side*.16,-.35*side).scaled_local(Vector3(1,1,1.8)),.508,1.08)
			for j in 3:
				m.color=GOLD if boss else INK
				m.ball("paint",pose((.49 if j!=1 else .62)*side,1.38 if j==1 else 1.39,-.26+j*.46,.24*(j-1),0,-.57*side),.141,.27,10)
			m.color=GOLD
			m.ball("glow",pose(.28*side,.689,-1.22,0,0,.34*side),.093,1.63,10)
			m.color=IVORY
			m.tube("paint",Vector3(.4*side,.4,-.97),Vector3(.6*side,.38,-1.41),.148,8,.09)
			m.tube("paint",Vector3(.6*side,.38,-1.41),Vector3(.41*side,.6,-1.63),.095,8,.01)
			m.color=INK
			m.tube("paint",Vector3(.24*side,.95,-.88),Vector3(.56*side,1.39,-1.3),.034,7)
			m.ball("paint",Vector3(.56*side,1.39,-1.3),.08,1.,9)
		if boss:
			m.color=GOLD
			m.turned("gold",Vector3(0,1.06,-.68),[[.33,0],[.46,.25],[.386,.27],[.31,.02]],10)
			for j in 6:
				var a:=j*PI/3
				m.tube("gold",Vector3(sin(a)*.4,1.23,-.68+cos(a)*.4),Vector3(sin(a)*.49,1.67,-.68+cos(a)*.49),.15,6,.014)
			m.color=Color("4ee9ff")
			m.ball("gem",Vector3(0,1.32,-1.15),.144,1.4)
		else:
			m.color=Color("493260")
			m.tube("shiny",Vector3(0,.9,-.97),Vector3(0,1.31,-1.49),.24,10,.104)
			m.tube("shiny",Vector3(0,1.31,-1.49),Vector3(0,1.7,-1.45),.12,10,.01)
	)

static func legs(side:int) -> MeshInstance3D:
	return Make.once("dew_legs%d"%side,func(m):
		m.color=Color("382945")
		for j in 3:
			var v:=Vector3(side*1.1,.58,j*.71-.64)
			m.tube("paint",Vector3(side*.34,.41,(j-1)*.25),v,.112,8,.079)
			m.tube("paint",v,Vector3(side*1.28,0,j*.85-.72),.085,8,.04)
			m.ball("paint",v,.115,1.,8)
	)

static func nursery(hue:int) -> MeshInstance3D:
	var m:=Make.new()
	m.color=Color("ffe2a4")
	m.turned("clay",Vector3.ZERO,[[1.23,-.35],[1.28,.24],[1.08,1.65],[1.3,2.24],[0,2.24]],24)
	m.color=Color("a84425")
	m.ring("wood",Vector3(0,.18,0),1.24,.082)
	m.color=IVORY
	m.turned("paint",Vector3.ZERO,[[0,1.96],[1.69,1.91],[1.96,2.12],[1.81,2.23],[0,2.26]],32)
	m.color=[Color("d93138"),Color("e7582f"),Color("a22a73"),Color("bb3131")][hue]
	m.turned("paint",Vector3.ZERO,[[1.97,2.1],[2.01,2.22],[1.82,2.78],[1.5,3.18],[.99,3.55],[.5,3.74],[0,3.8]],32)
	for i in 9:
		var a:=TAU*i/9
		m.color=IVORY
		m.ball("paint",pose(sin(a)*1.77,2.846,cos(a)*1.77,1.0,a),.223,.27,10)
		if i%2:
			m.ball("paint",pose(sin(a)*.91,3.57,cos(a)*.91,.44,a),.26,.29,10)
	m.color=Color("a9442d")
	m.tube("wood",Vector3(.85,2.77,.28),Vector3(.85,4.04,.28),.236)
	m.tube("wood",Vector3(.85,3.92,.28),Vector3(.85,4.16,.28),.304)
	m.color=Color("602e27")
	m.tube("wood",Vector3(0,.68,-.74),Vector3(0,.68,-1.28),.64,20)
	m.box("wood",Vector3(0,.28,-1.15),Vector3(1.26,.86,.236))
	m.color=Color("157884")
	m.tube("wood",Vector3(0,.62,-1.23),Vector3(0,.62,-1.36),.5,20)
	m.box("wood",Vector3(0,.29,-1.31),Vector3(.99,.73,.13))
	m.color=GOLD
	m.ball("gold",Vector3(.33,.47,-1.42),.083)
	m.cut("gold",pose(0,.82,-1.36),Make.star(.211,.62),.08)
	for i in [1,2,3,4,5]:
		var a:float=i*TAU/6
		m.base=pose(0,0,0,0,a,0)
		m.color=Color("ffc042")
		m.tube("glow",Vector3(0,.94,-1.02),Vector3(0,.94,-1.212),.315)
		m.color=Color("833927")
		m.ring("wood",pose(0,.94,-1.199,PI/2),.353,.066)
		m.box("wood",Vector3(0,.94,-1.233),Vector3(.058,.696,.05))
		m.box("wood",Vector3(0,.94,-1.233),Vector3(.69,.062,.05))
	return m.node()

