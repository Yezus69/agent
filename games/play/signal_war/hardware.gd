extends RefCounted
const M = preload("res://kit/items_make.gd")
const BLUE := Color("1e3046")
const BLACK := Color("142035")
const CREAM := Color("fff1c4")
const BRASS := Color("f5a531")
const RED := Color("df4934")
const TAN := Color("b8713a")

static func tower():
	var m := M.new()
	m.color = BLUE
	m.turned("metal",Vector3.ZERO,[[0.68,0],[0.68,0.17],[0.48,0.27],[0.48,1.16],[0.39,1.35],[0.16,1.4],[0.16,5.7],[0.07,6.4]],12)
	for i in 3:
		m.color = BRASS
		m.ring("metal",Vector3.UP*(0.27+i*0.38),0.48,0.055)
	m.color = RED
	for i in 6:
		m.tube("paint",Vector3.UP*(1.6+i*0.65),Vector3.UP*(1.93+i*0.65),0.173)
		m.color = CREAM if i%2==0 else RED
	for i in 4:
		m.base = Transform3D(Basis(Vector3.UP,i*PI/2),Vector3.ZERO)
		m.color = CREAM
		m.box("paint",Vector3(0,0.72,-0.47),Vector3(0.33,0.38,0.086))
		m.color = RED
		for s in [-1,1]:
			m.box("paint",Transform3D(Basis(Vector3.BACK,0.55*s),Vector3(-s*0.069,0.72,-0.52)),Vector3(0.168,0.045,0.02))
		m.color = BLUE
		m.tube("metal",Vector3(0,5.65,0),Vector3(0,5.85,-0.46),0.17)
		m.color = BRASS
		m.tube("metal",Vector3(0,5.85,-0.46),Vector3(0,6.04,-1.04),0.16,12,0.49)
		m.color = BLACK
		m.tube("paint",Vector3(0,6.04,-1.04),Vector3(0,6.05,-1.07),0.41)
		m.color = RED
		m.ball("glow",Vector3(0,6.05,-1.09),0.122)
	m.base = Transform3D.IDENTITY
	m.color = BRASS
	m.ring("metal",Vector3.UP*5.4,0.46,0.12)
	m.ball("glow",Vector3.UP*6.47,0.2)
	return m.node()

static func van():
	var m := M.new()
	m.color = BLUE
	m.box("metal",Vector3(0,0.75,0),Vector3(2.08,0.83,3.52),0.18)
	m.color = BRASS
	m.box("paint",Vector3(0,1.07,0),Vector3(2.23,0.54,3.43),0.14)
	m.color = CREAM
	m.box("paint",Vector3(0,1.57,0.19),Vector3(1.88,0.8,2.48),0.18)
	m.color = BLUE
	m.box("metal",Vector3(0,1.57,0.17),Vector3(1.94,0.45,2.55),0.12)
	for s in [-1,1]:
		m.color = BLACK
		for z in [-1,1]:
			m.tube("paint",Vector3(0.78*s,0.52,1.01*z),Vector3(1.26*s,0.52,1.01*z),0.52)
			m.color = TAN
			m.tube("metal",Vector3(1.26*s,0.52,1.01*z),Vector3(1.29*s,0.52,1.01*z),0.3)
			m.color = BLACK
		m.color = CREAM
		m.box("glow",Vector3(0.76*s,1.0,-1.72),Vector3(0.42,0.23,0.15))
		m.color = RED
		m.box("paint",Vector3(0.72*s,1,1.72),Vector3(0.43,0.23,0.13))
		m.color = CREAM
		m.box("paint",Vector3(s*1.08,0.91,0),Vector3(0.14,0.57,0.71))
		m.color = RED
		for j in [-1,1]:
			m.box("paint",Transform3D(Basis(Vector3.RIGHT,j*0.53),Vector3(1.16*s,0.98,j*0.16)),Vector3(0.025,0.07,0.4))
	m.color = BLUE
	m.box("metal",Vector3(0,0.5,-1.79),Vector3(2.34,0.22,0.28))
	for i in 6:
		m.box("metal",Vector3(i*0.14-0.35,1.04,-1.73),Vector3(0.087,0.36,0.09))
	m.tube("metal",Vector3.UP*1.95,Vector3.UP*2.12,0.55)
	return m.node()

static func rifle(color: Color,role: int,alt: bool):
	var m := M.new()
	var length := [0.82,0.67,0.98][role] as float
	var long := 0.1 if alt else 0.0
	m.color = BLACK
	m.box("metal",Vector3(0,0,0),Vector3(0.156,0.17,0.62),0.038)
	m.color = color
	m.box("paint",Vector3(0,0.014,-0.04),Vector3(0.177,0.14,0.43),0.025)
	m.color = BLUE
	m.box("metal",Vector3(0,0.09,-0.048),Vector3(0.107,0.077,0.53))
	m.box("metal",Vector3(-0.02,-0.11,-0.27),Vector3(0.18,0.22,0.16))
	m.tube("metal",Vector3(0,0,-0.29),Vector3(0,0,-length-long),0.059)
	m.color = BRASS
	m.tube("metal",Vector3(0,0,-0.31),Vector3(0,0,-0.47),0.075)
	m.color = color
	m.tube("paint",Vector3(0,0,-length-long+0.14),Vector3(0,0,-length-long),0.084)
	m.color = CREAM
	for i in 3:
		m.box("paint",Transform3D(Basis(Vector3.RIGHT,0.33),Vector3(0,0.013,0.094-i*0.051)),Vector3(0.182,0.13,0.023))
	m.color = BLACK
	for j in 5:
		m.box("metal",Vector3(0,0.13,0.17-j*0.05),Vector3(0.134,0.022,0.027))
	if role==2 or alt:
		m.tube("metal",Vector3(0,0.17,0.084),Vector3(0,0.17,-0.32),0.085,16,0.074)
		m.color = BRASS
		m.tube("metal",Vector3(0,0.17,0.076),Vector3(0,0.17,0.11),0.09)
		m.color = Color("315174")
		m.tube("gem",Vector3(0,0.17,0.1),Vector3(0,0.17,0.116),0.069)
	else:
		m.color = BLUE
		for s in [-1,1]:
			m.box("metal",Vector3(s*0.052,0.17,-0.15),Vector3(0.032,0.117,0.025))
		m.box("metal",Vector3(0,0.225,-0.15),Vector3(0.12,0.026,0.025))
		m.color = BRASS
		m.box("glow",Vector3(0,0.1,-length+0.12),Vector3(0.026,0.089,0.03))
	m.color = BLUE
	m.tube("cloth",Vector3(-0.22,-0.32,0.08),Vector3(-0.09,-0.1,-0.34),0.112,12,0.079)
	m.color = color
	m.tube("paint",Vector3(-0.175,-0.23,-0.06),Vector3(-0.135,-0.169,-0.18),0.112)
	m.color = TAN
	m.ball("cloth",Vector3(-0.075,-0.072,-0.36),0.105)
	for j in 4:
		m.tube("cloth",Vector3(-0.091,-0.067,-0.29-j*0.04),Vector3(-0.07,0.02,-0.29-j*0.04),0.022)
	return m.node()

static func ammo():
	var m := M.new()
	m.color = BLUE
	m.box("metal",Vector3.UP*0.215,Vector3(0.69,0.43,0.4))
	m.color = BRASS
	m.box("paint",Vector3.UP*0.43,Vector3(0.74,0.08,0.45))
	for i in [-1,0,1]:
		m.tube("glow",Vector3(i*0.145,0.1,0.2),Vector3(i*0.145,0.27,0.2),0.046)
		m.tube("glow",Vector3(i*0.145,0.27,0.2),Vector3(i*0.145,0.35,0.2),0.046,8,0.002)
	return m.node()


static func helmet(role: int,leader: bool):
	var m := M.new()
	m.color = BLUE
	m.turned("paint",Vector3(0,0.26,0),[[0.303,0.07],[0.34,0.1],[0.333,0.151],[0.27,0.19]],20)
	m.color = BRASS if leader else CREAM
	m.ring("metal",Vector3(0,0.375,0),0.338,0.023)
	for sign_ in [-1,1]:
		var s: int = sign_
		m.color = BLUE
		m.tube("metal",Vector3(s*0.285,0.245,0.03),Vector3(s*0.37,0.245,0.03),0.134,12)
		m.color = BRASS
		m.tube("metal",Vector3(s*0.368,0.245,0.03),Vector3(s*0.396,0.245,0.03),0.079)
		m.color = CREAM
		for j in (3 if role==2 else 2):
			var start := Vector3(s*0.365,0.26+j*0.063,0.06)
			var end := start+Vector3(s*(0.076+0.034*j),0.065+0.031*j,0.082*(j+1))
			m.tube("paint",start,end,0.05,6,0.022)
	m.color = BLUE
	if role==0:
		m.tube("metal",Vector3(0,0.47,0),Vector3(0,0.69,0),0.046)
		m.color = BRASS
		m.cut("metal",Vector3(0,0.73,0),M.gear(0.126,8),0.048)
	elif role==1:
		m.turned("paint",Vector3(0,0.42,0),[[0.21,0],[0.23,0.13],[0.19,0.16]],12)
		m.color = CREAM
		for sign_ in [-1,1]:
			m.cut("paint",Vector3(0,0.487,0.229*sign_),M.shape("cross",0.079),0.026)
	else:
		for sign_ in [-1,1]:
			m.tube("paint",Vector3(sign_*0.12,0.42,0),Vector3(sign_*0.21,0.72,0.16),0.11,5,0.018)
	m.color = BRASS if leader else CREAM
	m.cut("paint",Vector3(0,0.38,0.338),M.star(0.075),0.037)
	return m.node()
