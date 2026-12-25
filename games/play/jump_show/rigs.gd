extends RefCounted

const Make = preload("res://kit/items_make.gd")
const INK := Color("241849")
const MILK := Color("fff5de")
const SUN := Color("ffc02c")
const RED := Color("ff264b")
const COOL := Color("2ee9ed")

static func frame(d, high: float, wide: float):
	var m := Make.new()
	for s in [-1,1]:
		var p := Vector3((d.size.x*.5-.18)*s,0,0)
		m.color = INK
		m.box("paint",p+Vector3.UP*high*.5,Vector3(.24,high,wide))
		m.color = SUN
		for i in 4:
			m.box("paint",p+Vector3.UP*(.2+i*.28),Vector3(.275,.124,wide+.02))
	m.color = INK
	m.box("paint",Vector3.UP*high,Vector3(d.size.x,.32,wide+.15),.08)
	m.color = RED
	for s in 7:
		m.box("glow",Vector3((s-3)*d.size.x/7,high,wide*.5+.09),Vector3(d.size.x*.073,.11,.044))
	var rig := m.node()
	rig.name = "gantry"
	d.add_child(rig)

static func machine(c,f):
	var d = f.deck
	var n = f.node
	var w: float = d.size.x
	var m := Make.new()
	match f.type:
		"fence":
			m.color = INK
			for s in [-1,1]:
				m.box("paint",Vector3((w*.5-.22)*s,.54,0),Vector3(.16,1.08,.3))
			m.color = MILK
			m.box("paint",Vector3.UP*.81,Vector3(w,.38,.28),.086)
			for i in 7:
				m.color = RED
				m.box("paint",Vector3((i-3)*w/7,.81,0),Vector3(w/14,.396,.304),.071)
		"hammer":
			frame(d,4.52,.41)
			m.color = INK
			m.tube("paint",Vector3.ZERO,Vector3.UP*3.7,.14)
			m.color = RED
			m.tube("paint",Vector3.FORWARD*.67,Vector3.BACK*.67,.82)
			for s in [-1,1]:
				m.color = SUN
				m.tube("paint",Vector3.BACK*.49*s,Vector3.BACK*.6*s,.847)
				m.color = MILK
				m.cut("paint",Vector3.BACK*.7*s,Make.star(.54,.56),.09)
		"sweep":
			m.color = INK
			m.tube("paint",Vector3.ZERO,Vector3.UP*1.14,.38)
			m.color = RED
			m.ball("paint",Vector3.UP*1.12,.41,.57)
			m.tube("paint",Vector3(-w*.52,.54,0),Vector3(w*.52,.54,0),.25)
			for i in [-3,-2,-1,1,2,3]:
				m.color = MILK if abs(i)!=3 else SUN
				m.tube("paint",Vector3(i*w*.144-.12,.54,0),Vector3(i*w*.144+.12,.54,0),.275)
		"log":
			m.color = Color("be622d")
			m.tube("wood",Vector3.LEFT*w/2,Vector3.RIGHT*w/2,.57)
			for i in 7:
				m.color = Color("803e29")
				var p := Vector3(0,.54,0).rotated(Vector3.RIGHT,i*TAU/7)
				m.tube("paint",p+Vector3.LEFT*w*.48,p+Vector3.RIGHT*w*.48,.045,6)
			for s in [-1,1]:
				m.color = SUN
				m.tube("paint",Vector3.RIGHT*s*w*.42,Vector3.RIGHT*s*w*.46,.61)
				m.color = Color("fcc672")
				m.tube("wood",Vector3.RIGHT*s*w*.497,Vector3.RIGHT*s*w*.506,.43)
		"press","tunnel":
			var shutter: bool = f.type=="press"
			var z := 1.61 if shutter else 2.69
			frame(d,5.1 if shutter else 2.66,z+.09)
			var mid := .73 if shutter else 1.84
			m.color = RED if shutter else Color("7053c2")
			m.box("paint",Vector3.UP*mid,Vector3(w-.42,1.42,z),.14)
			m.color = INK
			m.box("paint",Vector3.UP*(mid-.52),Vector3(w-.38,.19,z+.05))
			for i in 5:
				m.color = MILK if not shutter else SUN
				m.cut("glow",Transform3D(Basis(Vector3.BACK,PI),Vector3((i-2)*1.12,mid+.085,z*.51)),Make.arrow(.39),.093)
		"hot":
			m.color = RED
			for i in 6:
				m.box("glow",Vector3(0,.057,i*.42-1.05),Vector3(w,.18,.25))
			var signpost := Make.new()
			signpost.color=INK
			for s in [-1,1]:
				signpost.box("paint",Vector3(w*s*.48,.25,0),Vector3(.25,.5,2.65))
			d.add_child(signpost.node())
		"doors":
			frame(d,4.8,.54)
			for i in [-1,0,1]:
				var part := Make.new()
				var passable: bool = i==f.lane
				part.color = Color("7d41d2")
				part.box("paint",Vector3.UP*2.35,Vector3(1.94,4.7,.39),.155)
				part.color = RED
				part.box("paint",Vector3.UP*1.81,Vector3(1.78,3.45,.44),.17)
				part.color = SUN
				part.cut("glow",Vector3(0,2.27,.26),Make.star(.68,.58) if passable==(c.sign_x>0) else Make.heart(.61),.11)
				part.color = INK
				part.tube("paint",Vector3(-.74,.41,.25),Vector3(.74,.41,.25),.075)
				var piece := part.node()
				n.add_child(piece)
				piece.position.x = i*2
				if passable: f.panel = piece
			return
		"fan":
			var root := Make.new()
			var p: Vector3 = n.position
			root.color = INK
			root.tube("paint",Vector3(f.side*(w*.5-.25),-.5,0),p,.15)
			f.streams = []
			for i in 5:
				var stream := Make.once("gust",func(mist):
					mist.color = MILK
					mist.box("glow",Vector3.ZERO,Vector3(1.12,.024,.039))
				)
				d.add_child(stream)
				stream.position = Vector3(p.x,.65+i*.41,sin(i*2.7)*.94)
				f.streams.append(stream)
			root.color = COOL
			root.ring("glow",Transform3D(Basis(Vector3.BACK,PI*.5),p),1.44,.105)
			d.add_child(root.node())
			m.color = INK
			m.ball("paint",Vector3.ZERO,.31)
			for i in 5:
				var b := Basis(Vector3.RIGHT,TAU*i/5)
				m.color = MILK
				m.box("paint",Transform3D(b,b*Vector3.UP*.78),Vector3(.2,1.09,.32),.08)
		"pole","rope","net","wall":
			var high: float = -n.position.y
			var mid := Vector3.UP*high*.5
			if f.type=="wall":
				m.color = Color("4161bc")
				m.box("paint",mid+Vector3.FORWARD*.09,Vector3(6,high,.36),.1)
				m.color = SUN
				for i in [1,3]:
					for s in [-1,0,1]:
						m.cut("glow",Vector3(1.84*s,i+.51,.12),Make.arrow(.69),.07)
			elif f.type=="net":
				m.color = INK
				for s in [-1,1]:
					var p := Vector3(2.65*s,0,0)
					m.tube("paint",p,p+Vector3.UP*(high+.3),.119)
				m.color = SUN
				for i in 11:
					var p := Vector3((i-5)*.524,0,0)
					m.tube("paint",p,p+Vector3.UP*high,.047,6)
				for i in 12:
					var p := Vector3.UP*high*i/11
					m.tube("paint",p+Vector3.LEFT*2.72,p+Vector3.RIGHT*2.72,.05,6)
			else:
				var rad := .17 if f.type=="pole" else .073
				m.color = SUN
				m.tube("paint",Vector3.ZERO,Vector3.UP*(high+.68),rad)
				for i in 10:
					m.color = RED if f.type=="pole" else Color("b56039")
					m.ball("paint",Vector3.UP*(.4+high*i/10),rad+.066,.63,8)
				m.color = INK
				m.tube("paint",Vector3.UP*(high+.54),Vector3(0,high,-.64),.105)
	if m.parts: n.add_child(m.node())

static func update(c,body):
	for f in c.traps:
		if f.type=="doors" and f.open and f.panel.visible:
			f.panel.hide()
			Make.bits(c,f.panel.global_position+Vector3.UP*1.1,RED)
		if f.type=="hot":
			f.node.get_child(0).set_instance_shader_parameter("power",2.0 if f.angle>.1 else (.75 if f.angle>-.5 else .1))
		if f.type=="fan":
			for i in 5:
				var stream: Node3D = f.streams[i]
				var run := fmod(c.clock*1.1+i*.37,1.0)
				stream.position.x = f.node.position.x-f.side*(.38+run*4.4)
				stream.scale.x = .9*sin(run*PI)+.02
		if f.type in ["hammer","tunnel","doors","press"]:
			var d = f.deck
			var off: Vector3 = d.here(body.position)
			var eye: Vector3 = d.here(body.cam.position)
			var between := off.z<.25 and eye.z>-.9 or off.z>0 and eye.z<0
			d.get_node("gantry").visible = not between
			if f.type!="hammer":
				f.node.visible = not between
			else:
				f.node.visible = not between or absf(off.z)<.86
