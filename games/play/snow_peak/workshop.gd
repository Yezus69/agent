extends RefCounted

const Make = preload("res://kit/items_make.gd")
const WOOD := Color("743824")
const BEAM := Color("361f20")
const BRASS := Color("ffae39")
const CAP := Color("d4eeff")
const METAL := Color("324257")
const RED := Color("cf2716")
const V := Vector3.UP

static func t(at:Vector3,a:float) -> Transform3D:
	return Transform3D(Basis(Vector3.BACK,a),at)

static func house(red:bool) -> Node3D:
	var m:=Make.new()
	m.color=BEAM
	m.box("wood",Vector3(0,1.09,0),Vector3(5.61,2.88,4.05))
	m.color=WOOD
	m.cut("wood",Vector3(0,2.44,0),PackedVector2Array([Vector2(-2.8,0),Vector2(2.8,0),Vector2(0,1.58)]),4.01)
	for i in 12:
		m.color=Color("a43921") if red else Color("794626")
		m.color=m.color.lightened(0.035*(i%3))
		m.box("wood",Vector3(0,0.076+0.207*i,0),Vector3(5.73,0.202,4.16),0.03)
	for j in [-1.0,1.0]:
		for k in [-1.0,1.0]:
			m.color=BEAM
			m.box("wood",Vector3(j*2.78,1.2,k*2.02),Vector3(0.24,2.79,0.31))
		m.color=BEAM
		m.box("wood",t(Vector3(j*1.56,3.24,0),-j*0.51),Vector3(3.73,0.27,5.12))
		m.color=RED if red else METAL
		m.box("paint",t(Vector3(j*1.56,3.38,0),-j*0.51),Vector3(3.73,0.12,5.14))
		m.color=CAP
		m.box("cloth",t(Vector3(j*1.56,3.53,0),-j*0.51),Vector3(3.75,0.226,5.17),0.07)
		for i in 17:
			var h:=0.26+0.19*sin(i*14.5)
			m.tube("shiny",Vector3(j*3.079,2.42,0.3*i-2.49),Vector3(j*3.079,2.41-h,0.3*i-2.49),0.058,6,0.002)
		for k in [0,1,2]:
			var at:=Vector3(1.66*j,1.42,2.16)
			if k>0: at=Vector3(j*2.89,1.42,(k-1.5)*2)
			m.base=Transform3D(Basis(V,0 if k==0 else j*PI/2),at)
			m.color=BEAM
			m.box("wood",Vector3.ZERO,Vector3(1.18,1.24,0.18))
			m.color=Color("ff9529")
			m.box("glow",Vector3.BACK*0.105,Vector3(0.948,0.926,0.05))
			m.color=BEAM
			m.box("wood",Vector3.BACK*0.14,Vector3(0.055,1.06,0.087))
			m.box("wood",Vector3.BACK*0.14,Vector3(1.04,0.071,0.087))
			m.color=CAP
			m.box("cloth",Vector3(0,-0.54,0.13),Vector3(1.27,0.13,0.30))
			m.base=Transform3D.IDENTITY
	m.color=METAL
	m.box("stone",Vector3(1.71,3.64,-1.19),Vector3(0.67,1.99,0.62))
	m.box("metal",Vector3(1.71,4.61,-1.19),Vector3(0.85,0.21,0.78))
	m.color=BEAM
	m.box("wood",Vector3(0,1.13,2.15),Vector3(1.43,2.35,0.12))
	for i in 6:
		m.color=Color("965534")
		m.box("wood",Vector3((i-2.5)*0.185,1.05,2.249),Vector3(0.178,2.1,0.098))
	m.color=BRASS
	m.ball("gold",Vector3(0.37,1.05,2.33),0.085)
	m.color=BEAM
	m.box("wood",Vector3(0,2.61,2.14),Vector3(5.7,0.192,0.181))
	m.color=BRASS
	m.turned("metal",Vector3(0,2.7,2.28),[[0,0],[0.33,0],[0.28,0.08],[0.19,0.34],[0.07,0.42],[0.045,0.62],[0,0.62]])
	m.ball("metal",Vector3(0,2.68,2.28),0.078)
	return m.node()

static func sled():
	var m:=Make.new()
	for j in [-1.0,1.0]:
		var x:float=0.408*j
		m.color=WOOD
		m.box("wood",Vector3(x,0.10,-0.85),Vector3(0.118,0.135,2.77))
		m.color=RED
		m.tube("metal",Vector3(x,0.1,-2.23),Vector3(x,0.34,-2.62),0.078)
		m.tube("metal",Vector3(x,0.34,-2.62),Vector3(x,0.44,-2.39),0.066)
		m.tube("metal",Vector3(x,0.1,-0.4),Vector3(x,1,-0.56),0.047)
		for z in [-1.96,-0.85,0]:
			m.tube("wood",Vector3(x,0.1,z),Vector3(x,0.32,z),0.055)
	for i in 13:
		m.color=Color("ac602e") if i%2 else Color("bd7539")
		m.box("wood",Vector3(0,0.31,0.21-i*0.194),Vector3(0.98,0.095,0.175))
	m.color=BEAM
	m.tube("wood",Vector3(-0.47,1,-0.56),Vector3(0.47,1,-0.56),0.064)
	m.color=RED
	m.box("cloth",Vector3(0,0.435,-1.37),Vector3(0.83,0.2,1.72),0.08)
	for i in 3:
		m.color=BRASS
		m.box("cloth",Vector3(0,0.49,-1.24-i*0.35),Vector3(0.85,0.15,0.074))
	m.color=CAP
	m.cut("paint",Vector3(0,0.44,0.256),Make.shape("cross",0.119),0.11,0.01)
	return m.node()

static func flag_pair(w:float,cleft:bool):
	var m:=Make.new()
	for j in [-1.0,1.0]:
		var base:=Vector3(w*j,-0.21,0)
		m.color=METAL
		m.tube("metal",base,base+V*2.58,0.062,8)
		for i in 9:
			m.color=Color("ff5024") if i%2 else Color.WHITE
			m.tube("paint",base+V*(0.2+i*0.26),base+V*(0.46+i*0.26),0.072,8)
		m.color=Color("14eee0")
		m.cut("cloth",base+V*2.16,PackedVector2Array([Vector2(0,0.4),Vector2(0,-0.35),Vector2(-0.94*j,0)]),0.03,0.006)
		if cleft:
			m.color=Color("061328")
			m.box("stone",t(base+Vector3(j*4.41,0.18,0),j*0.007),Vector3(9.0,0.26,2.23))
			for i in 17:
				m.color=Color("4992b6") if i%2 else Color("93e4ea")
				var a:=base+Vector3(j*(i*0.51+0.31),0.21,0.65)
				m.tube("shiny",a,a+Vector3(0.028,0.46+0.24*sin(i*3.7),-0.29),0.32,5,0.01)
	return m.node()
