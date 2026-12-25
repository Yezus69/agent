extends RefCounted
const Make = preload("res://kit/items_make.gd")
const UP = Vector3.UP
const GOLD = Color("ffca72")
const DUSK = Color("41273e")
const SNOW = Color("e2f6ff")

static func motes(scene):
	var style = scene.style
	var mat = ShaderMaterial.new()
	mat.shader = preload("res://play/big_ones/drift.gdshader")
	mat.set_shader_parameter("speed",[-1.15,-1.9,0.72,0.65,1.06,-1.2][style])
	mat.set_shader_parameter("size",[0.155,0.105,0.088,0.064,0.086,0.122][style])
	mat.set_shader_parameter("color",Color(["ff95ae","f5fffe","ffc666","a4faff","ffbe75","ffaf34"][style]))
	var drift = MultiMeshInstance3D.new()
	var mm = MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = QuadMesh.new()
	mm.instance_count = [680,980,510,280,370,355][style]
	for i in mm.instance_count:
		var p = Vector3(scene.rng.randf_range(-17,17),scene.rng.randf_range(-1,13),scene.rng.randf_range(-19,17))
		mm.set_instance_transform(i,Transform3D(Basis.IDENTITY,p))
	drift.multimesh = mm
	drift.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	drift.material_override = mat
	scene.add_child(drift)
	return mat

static func crag(m,scene,p,r,h):
	var style = scene.style
	var rng = scene.rng
	var base = Color(["655064","537292","392860","6f6153","a35035","784047"][style])
	var cap = Color(["819052","e9faff","385570","e7bb71","ffbe68","76bc53"][style])
	var sides = [8,6,5,9,6,10][style]
	m.color = base
	var tr = Transform3D(Basis(UP,rng.randf_range(0,2)),p+UP*h)
	m.turned("stone",tr,[[0,-2.9*r],[r*0.46,-1.95*r],[r*0.9,-1.1*r],[r,-0.38*r],[r*0.94,-0.06*r],[0,-0.06*r]],sides,true)
	m.color = cap
	m.turned("stone",tr,[[r*0.9,-r*0.24],[r*1.03,-r*0.09],[0.92*r,0],[0,0]],sides,true)
	for i in 6:
		var d = Vector3.RIGHT.rotated(UP,TAU*i/6)
		var v = p + UP*h+d*r*0.82
		var l = rng.randf_range(0.65,1.91)
		var k = r*rng.randf_range(0.17,0.48)
		m.color = base.lightened(rng.randf_range(0.04,0.2))
		m.turned("stone",v,[[0,-l*r*1.7],[k,-l*r*0.75],[k*0.75,-0.31*r],[0,-0.2*r]],5,true)
		if i%2==0:
			m.color = cap
			m.turned("stone",v,[[k*0.86,-0.35*r],[k*0.96,-0.17*r],[0,0]],6,true)
	if style==4:
		for j in 3:
			m.color = base.lightened(0.15*j)
			m.turned("stone",tr,[[r*0.97,-r*(0.43+j*0.13)],[r*1.03,-r*(0.38+j*0.13)]],sides,true)

static func crown(m,scene,p):
	var rng = scene.rng
	var style = scene.style
	if style==1:
		m.color = SNOW
		for i in 3:
			var v = p+Vector3.UP*rng.randf_range(0.21,0.4)+Vector3.RIGHT.rotated(UP,i*TAU/3)*0.2
			m.ball("stone",v,0.19+i*0.08,0.68,7)
	elif style==2:
		m.color = Color("eb7147")
		m.turned("glow",p,[[0.12,0.36],[0.18,0.6],[0.174,0.87],[0.121,0.94]],6)
		m.color = GOLD
		m.turned("gold",p,[[0.22,0.95],[0.15,1.04],[0,1.11]],6)
	elif style==0 or style==3:
		m.color = Color("903637") if style==0 else DUSK
		m.turned("wood",p,[[0.105,0.36],[0.124,0.84],[0.101,0.96],[0,0.96]],8)
		m.color = GOLD
		m.ball("gold",p+UP*0.92,0.14,0.84,8)
	elif style==5:
		m.color = Color("f14a43")
		m.turned("paint",p,[[0.17,0.4],[0.17,0.77],[0.24,0.8],[0.24,0.9],[0,0.9]],8,true)
		m.color = GOLD
		m.ball("gold",p+UP*0.98,0.13,1,8)
	else:
		m.color = Color("b45a35")
		m.turned("stone",p,[[0.3,0.34],[0.21,0.76],[0.28,0.86],[0,0.87]],4,true)
		m.color = GOLD
		m.turned("gold",p,[[0.28,0.87],[0,1.14]],4,true)

static func pillar(scene,pillar):
	var m = Make.new()
	match scene.style:
		0:
			m.color=Color("b12930")
			m.tube("wood",Vector3.ZERO,UP*4.03,0.49,10)
			m.color=DUSK
			m.turned("stone",Vector3.ZERO,[[0.77,0],[0.71,0.32],[0.46,0.78]],6,true)
			m.color=GOLD
			for y in [0.7,2.75,3.21]: m.ring("gold",UP*y,0.49,0.055,10)
			m.color=DUSK
			for j in 2:
				m.turned("paint",UP*(3.1+j*0.53),[[1.14-j*0.23,0],[1.23-j*0.25,0.1],[0.45,0.5],[0.15,0.71],[0,0.74]],4,true)
			m.color=GOLD
			m.ball("gold",UP*4.4,0.18,1.9)
			for x in [-1,1]:
				var v = Vector3(x*0.94,3.14,0)
				m.tube("gold",v,v-UP*0.34,0.033,6)
				m.color=Color("fe6e37")
				m.ball("glow",v-UP*0.48,0.18,1.25,8)
		1:
			m.color=Color("3277a5")
			m.turned("stone",Vector3.ZERO,[[0.73,0],[0.65,0.42],[0.48,2.62],[0.64,3.0],[0,3.0]],6,true)
			m.color=SNOW
			m.turned("stone",Vector3.ZERO,[[0.57,2.67],[0.82,2.82],[0.86,3.12],[0.51,3.24],[0,3.26]],7,true)
			m.turned("stone",Vector3.ZERO,[[0.89,0],[0.85,0.23],[0.54,0.59]],8,true)
			for i in 7:
				var p = UP*2.89+Vector3.RIGHT.rotated(UP,i*TAU/7)*0.73
				m.tube("paint",p,p-UP*(0.46+0.18*sin(i*7)),0.119,5,0)
			m.color=Color("b8feff")
			m.turned("gem",Vector3.ZERO,[[0,3.13],[0.4,3.71],[0.31,4.16],[0,4.73]],5,true)
		2:
			m.color=scene.ink
			m.turned("stone",Vector3.ZERO,[[0.72,0],[0.69,0.34],[0.49,0.55],[0.44,2.4],[0.71,2.66],[0,2.68]],8,true)
			m.color=GOLD
			for j in [0.24,0.57,2.42,2.64]: m.ring("gold",UP*j,0.48 if j>0.3 and j<2.6 else 0.67,0.058,8)
			m.color=Color("ff8834")
			m.turned("glow",Vector3.ZERO,[[0.41,2.67],[0.53,2.98],[0.46,3.56],[0.22,3.73]],8,true)
			m.color=DUSK
			m.turned("metal",Vector3.ZERO,[[0.74,3.62],[0.78,3.7],[0.17,4.02],[0,4.31]],6,true)
			for j in 4:
				var v = Vector3.RIGHT.rotated(UP,j*PI/2)
				m.color = scene.accent
				m.tube("gem",v*0.51+UP*0.62,v*0.45+UP*2.41,0.058,6)
				m.color = GOLD
				m.tube("gold",v*0.53+UP*2.54,v*0.55+UP*3.67,0.055,6)
			Make.lamp(pillar,UP*3.26,Color("ff9532"),6.7,3.4)
		3:
			m.color=Color("653332")
			m.tube("wood",Vector3.ZERO,UP*6.4,0.51,10,0.27)
			m.color=Color("ffe5a0")
			for i in 6:
				m.ring("wood",UP*(0.4+i*0.12),0.49,0.082)
			m.color=DUSK
			for j in [1.31,3.28,5.24]: m.ring("metal",UP*j,0.52-j*0.034,0.09)
			m.tube("wood",Vector3(-1.62,4.92,0),Vector3(1.62,4.92,0),0.128)
			for side in [-1,1]:
				m.color=Color("b8262f")
				m.box("cloth",Vector3(side*0.96,4.03,0),Vector3(1.01,1.86,0.064))
				m.color=Color("feda92")
				m.cut("paint",Vector3(side*0.96,4.07,0),Make.star(0.39),0.11)
		4:
			m.color=Color("ac4b35")
			m.turned("stone",Vector3.ZERO,[[0.84,0],[0.81,0.46],[0.67,0.84],[0.45,3.23],[0.59,3.34],[0,3.34]],5,true)
			m.color=GOLD
			m.turned("gold",Vector3.ZERO,[[0.57,3.34],[0,4.33]],5,true)
			m.color=Color("41223c")
			for j in [0.46,0.87,2.83,3.0]: m.ring("metal",UP*j,0.74-j*0.083,0.073,5)
			for j in 5:
				var n = Vector3.RIGHT.rotated(UP,TAU*j/5)
				m.color=GOLD
				m.tube("gold",n*0.67+UP*0.83,n*0.48+UP*2.8,0.052,5)
		5:
			m.color = Color("c52d44")
			m.turned("paint",Vector3.ZERO,[[0.71,0],[0.71,0.52],[0.49,0.61],[0.48,2.4],[0.71,2.52],[0.71,2.91],[0,2.91]])
			m.color = Color("fff1cc")
			for i in 3: m.tube("paint",UP*(0.62+i*0.59),UP*(0.91+i*0.59),0.51)
			m.color = GOLD
			m.ball("gold",UP*3.07,0.34)
			m.color = Color("ffdd68")
			m.cut("paint",UP*3.82,Make.star(0.66),0.28)
	pillar.add_child(m.node())
