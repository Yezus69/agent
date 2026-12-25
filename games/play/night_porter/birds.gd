extends RefCounted

const Make = preload("res://kit/items_make.gd")
const G = Color("ffca55")
const INK = Color("19243e")
const MILK = Color("fff2cf")
const RED = Color("ec2142")
const AMBER = Color("ff9526")
const UP = Vector3.UP
const R = Vector3.RIGHT
const B = Vector3.BACK
const F = Vector3.FORWARD
const HUES = {"Mint":"27e5ba","Rose":"fe4770","Blue":"359dff","Porter":"e8233e","Boss":"d49746","Cream":"f7e4bd","Plum":"925dac","Ivory":"ead497","Leaf":"64b971"}

static func kernel(at, scale_, axis=UP, angle=0.0):
	return Transform3D(Basis(axis,angle)*Basis.from_scale(scale_),at)

static var cache = {}

static func bird(root, outfit="Cream", hat="", size=1.0, disguise=false):
	var puppet = Node3D.new()
	puppet.scale = Vector3.ONE*size
	root.add_child(puppet)
	var key = outfit+hat+str(disguise)
	if not cache.has(key):
		cache[key] = sculpt(outfit,hat,disguise)
	var parts = cache[key]
	var torso = MeshInstance3D.new()
	torso.mesh = parts[0]
	puppet.add_child(torso)
	var arms = []
	var feet = []
	for s in [-1,1]:
		var arm = MeshInstance3D.new()
		arm.mesh = parts[1]
		arm.position = Vector3(0.435*s,0.839,0)
		torso.add_child(arm)
		arms.append(arm)
		var foot = MeshInstance3D.new()
		foot.mesh = parts[2]
		puppet.add_child(foot)
		foot.position.x = 0.18*s
		feet.append(foot)
	return {"body":torso,"arms":arms,"feet":feet,"stride":0.0,"root":root,"prev":root.position}

static func sculpt(outfit,hat,disguise):
	var m = Make.new()
	var hue = Color(HUES[outfit])
	var coat = hue.darkened(0.12) if not disguise else Color("50415a")
	var skin = INK if outfit in ["Porter","Boss"] or disguise else Color("754153")
	m.color = skin
	m.ball("paint",UP*0.61,0.395,1.21)
	m.ball("paint",kernel(Vector3(0,0.4,0.37),Vector3(0.65,0.3,1),R,0.38),0.27)
	m.color = coat
	m.turned("cloth",Vector3.ZERO,[[0,0.25],[0.32,0.25],[0.41,0.38],[0.426,0.57],[0.39,0.81],[0.31,0.96],[0,1.01]],24)
	m.color = G
	for y in [0.38,0.81]:
		m.ring("gold",UP*y,0.414 if y<0.5 else 0.39,0.016)
	for s in [-1,1]:
		for i in 3:
			m.ball("gold",Vector3(s*0.113,0.5+0.113*i,-0.401),0.035)
	if outfit=="Porter":
		m.cut("gold",B*0.425+UP*0.6,Make.star(0.145,0.45,4),0.023)
		m.ball("gold",B*0.44+UP*0.6,0.044)
	m.color = hue
	m.turned("cloth",UP*0.87,[[0,0],[0.34,0],[0.404,0.045],[0.408,0.16],[0.37,0.19],[0,0.19]])
	if disguise:
		m.box("cloth",Vector3(-0.21,0.79,-0.346),Vector3(0.16,0.42,0.125))
	m.color = skin
	m.ball("paint",UP*1.269,0.461,0.933,24)
	for s in [-1,1]:
		m.color = MILK
		m.ball("paint",kernel(Vector3(0.139*s,1.24,-0.257),Vector3(0.88,1,0.73)),0.29)
		var p = Vector3(0.188*s,1.286,-0.459)
		m.color = Color("140f24")
		m.ball("shiny",p,0.061,1.35)
		m.color = Color.WHITE
		m.ball("paint",p+Vector3(0.012,0.031,-0.054),0.017)
		m.color = Color("fc9276")
		m.ball("paint",Vector3(0.268*s,1.177,-0.435),0.054,0.49)
	m.color = AMBER
	m.tube("paint",Vector3(0,1.17,-0.41),Vector3(0,1.14,-0.644),0.124,10,0.017)
	if disguise:
		m.color = Color("351a23")
		for s in [-1,1]:
			m.ball("paint",kernel(Vector3(0.13*s,1.113,-0.56),Vector3(1,0.49,0.43),B,s*0.14),0.155)
			m.tube("paint",Vector3(s*0.235,1.12,-0.56),Vector3(s*0.33,1.22,-0.513),0.056,10,0.006)
	if hat=="Cap":
		m.color = RED
		m.turned("cloth",UP*1.55,[[0,0],[0.305,0],[0.314,0.19],[0.26,0.23],[0,0.23]],24)
		m.color = G
		for y in [1.593,1.71]: m.ring("gold",UP*y,0.309,0.019)
		m.cut("gold",UP*1.66+F*0.327,Make.star(0.068),0.022)
		m.color = INK
		m.ball("paint",kernel(UP*1.574+F*0.25,Vector3(1.0,0.08,0.75)),0.265)
	elif hat=="Crown":
		m.color = G
		m.turned("gold",UP*1.57,[[0,0],[0.275,0],[0.313,0.12],[0,0.12]])
		for i in 8:
			var p = UP*1.68+B.rotated(UP,PI*i/4)*0.273
			m.tube("gold",p,p+UP*0.153,0.099,6,0.012)
			m.ball("gold",p+UP*0.153,0.032)
	elif hat=="Top hat":
		m.color = Color("291932")
		m.turned("cloth",UP*1.596,[[0,0],[0.413,0],[0.423,0.06],[0.254,0.06],[0.281,0.46],[0,0.46]],24)
		m.color = hue
		m.turned("cloth",UP*1.656,[[0.265,0],[0.268,0.1]],24)
	elif hat=="Beret":
		m.color = hue
		m.ball("cloth",kernel(UP*1.63+R*0.074,Vector3(1,0.398,1),B,-0.21),0.37)
		m.ball("cloth",UP*1.785+R*0.121,0.047)
	else:
		m.color = skin
		for i in 3: m.ball("paint",kernel(UP*1.66+B*0.125+R*(i-1)*0.09,Vector3(0.54,1,0.6),R,0.47),0.154)
	var torso = m.mesh()
	m = Make.new()
	m.color = coat
	m.ball("cloth",kernel(UP*-0.15,Vector3(0.65,1.39,1.05)),0.183)
	m.color = G
	m.ring("gold",kernel(UP*-0.277,Vector3(0.63,1,1)),0.166,0.021)
	m.color = MILK if outfit=="Porter" else skin
	m.ball("paint",kernel(UP*-0.365,Vector3(0.75,1.36,1)),0.132)
	var arm = m.mesh()
	m = Make.new()
	m.color = AMBER
	m.ball("paint",kernel(F*0.07+UP*0.089,Vector3(0.85,0.45,1.32)),0.191)
	m.tube("paint",UP*0.12,UP*0.32,0.064)
	return [torso,arm,m.mesh()]

static func move(b,t,dt,pose=""):
	var change = b.root.position-b.prev
	b.prev = b.root.position
	var walk = minf(1,change.length()/maxf(dt,0.001)*0.72)
	b.stride += minf(0.95,change.length()*4.15)
	var step = sin(b.stride)*walk
	b.body.position.y = absf(step)*0.084+sin(t*3)*0.013
	b.body.rotation.z = step*0.097
	b.body.rotation.x = -0.13*walk if pose!="sleep" else 0.23
	for i in 2:
		var a = step*(2*i-1)
		b.feet[i].position.z = 0.223*a
		b.feet[i].position.y = maxf(0,-cos(b.stride)*(2*i-1))*walk*0.14
		var arm = b.arms[i]
		arm.rotation.x = a*0.82
		arm.rotation.z = (2*i-1)*(0.19+0.12*walk)
		if pose in ["soup","sleep"]: arm.rotation.x = 1.63
		if pose=="wave" and i==1: arm.rotation.z = 2.5+sin(t*8)*0.3
		if pose=="swat": arm.rotation.x = 2.1
		if pose=="lead" and i==1: arm.rotation.z = 1.24

static func trolley():
	var m = Make.new()
	m.color = G
	m.box("gold",UP*0.267,Vector3(1.167,0.122,1.35),0.048)
	m.color = Color("ab2034")
	m.box("cloth",UP*0.333,Vector3(1.07,0.05,1.26))
	for s in [-1,1]:
		for z in [-1,1]:
			var p = Vector3(s*0.469,0.119,z*0.526)
			m.color = INK
			m.tube("paint",p-R*0.055,p+R*0.055,0.118,16)
			m.color = G
			m.tube("gold",p-R*0.059,p+R*0.059,0.064)
		var h = Vector3(s*0.521,0.31,0.548)
		m.tube("gold",h,h+UP*0.825,0.038)
		m.ball("gold",h+UP*0.825,0.067)
		m.tube("gold",h+UP*0.65,h+F*0.93,0.028)
		m.tube("gold",Vector3(0.42*s,0.32,-0.59),Vector3(0.28*s,0.715,-1),0.043)
		for y in [0.52,1.09]:
			m.tube("gold",Vector3(-0.52,y,0.55),Vector3(0.52,y,0.55),0.032)
	m.color = INK
	m.tube("paint",Vector3(-0.32,0.72,-1),Vector3(0.32,0.72,-1),0.052)
	return m.node()

