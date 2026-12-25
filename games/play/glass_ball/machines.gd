extends RefCounted
const C := preload("res://play/glass_ball/craft.gd")
const Make := C.Make
const JADE := C.JADE
const GOLD := C.GOLD
const RED := C.RED
const INK := C.INK
const MILK := C.MILK
const MINT := Color("77ffe6")
const UP := Vector3.UP
const O := Vector3.ZERO
const N := 12

var root
var t
var rotors := []
var wheels := []
var magnets := []
var leaks := []
var vanes := []
var drum
var chime
var frame_node: MeshInstance3D
var door
var light
var rim
var guards := []
var ripple
var arrow
var mask
var shadow
var warning

static func frame(l) -> Basis:
	var zz: Vector3 = -(l.f+UP*l.slope).normalized()
	var xx: Vector3 = l.side
	return Basis(xx,zz.cross(xx),zz)

static func fan(m):
	for j in 5:
		m.base = Transform3D(Basis(Vector3.BACK,j*TAU/5),O)
		m.color = JADE if j%2 else RED
		m.cut("shiny",O,PackedVector2Array([Vector2(-.1,0),Vector2(-.48,.73),Vector2(-.3,1.04),Vector2(.29,1.),Vector2(.28,.75),Vector2(.12,0)]),.116,.07)
		m.color = MILK
		m.box("paint",Vector3(-.03,.86,0),Vector3(.61,.095,.13))
	m.color=GOLD
	m.ball("gold",O,.26)
	m.color=INK
	m.ball("shiny",Vector3(0,0,.16),.17)

static func tube(m):
	m.color = INK
	m.ring("paint",O,1,.047)
	m.color = GOLD
	m.ring("gold",O,.963,.021)
	for i in 12:
		var u := Vector3.RIGHT.rotated(UP,i*PI/6)
		m.color=MINT
		m.ball("glow",u*.96,.034,1,6)

static func rotor(m):
	m.color=GOLD
	m.turned("gold",O,[[.88,-.33],[1.,-.06],[1.,0],[0,0]],48)
	m.color=INK
	m.turned("paint",O,[[.91,0],[.91,.01],[0,.01]],48)
	for j in 12:
		m.base=Transform3D(Basis(UP,TAU*j/12.),O)
		m.color=JADE if j%2 else RED
		m.cut("paint",Transform3D(Basis(Vector3.RIGHT,-PI/2),UP*.022),PackedVector2Array([Vector2(0.,.18),Vector2(-.14,.77),Vector2(.16,.8),Vector2(.16,.6)]),.014,.008)
	m.color = GOLD
	m.ring("paint",UP*.026,.85,.011,36)
	m.ball("gold",UP*.017,.16,.17,20)

static func bounce(m):
	m.color = INK
	m.turned("paint",O,[[1.57,-.7],[1.94,0],[1.9,.13],[0,.14]],32)
	m.color = RED
	m.turned("shiny",O,[[1.72,.11],[1.72,.166],[0,.166]],32)
	m.color = GOLD
	m.ring("gold",UP*.14,1.81,.093,40)
	m.color = MILK
	m.cut("paint",Transform3D(Basis(Vector3.RIGHT,-PI/2),UP*.18),Make.star(1.44,.56,8),.02)
	m.color = GOLD
	m.ball("shiny",UP*.18,.53,.13)

static func magnet(m):
	m.color = INK
	m.turned("paint",O,[[.49,-1.1],[.21,0],[.16,.8],[0,.82]])
	for j in 13:
		var a := (float(j)/12-.5)*PI
		var q := Vector3(.78*sin(a),1.68+.78*cos(a),0)
		m.color = Color("3a74f5") if j<6 else RED
		m.box("shiny",Transform3D(Basis(Vector3.BACK,-a),q),Vector3(.27,.4,.48))
	for i in [-1,1]:
		m.color = RED if i==1 else Color("3a74f5")
		m.box("paint",Vector3(i*.78,1.29,0),Vector3(.38,.86,.48))
		m.color = MILK
		m.box("metal",Vector3(i*.78,.73,0),Vector3(.41,.38,.52))

static func chimes(m):
	m.color = JADE
	m.turned("paint",O,[[.59,0],[.4,.14],[.32,.77],[.15,.98],[.0,1.]])
	m.color = GOLD
	m.ball("gold",UP*-.06,.16)
	m.ring("gold",UP*.045,.54,.08)
	m.ring("gold",UP*.42,.36,.04)
	m.color=MINT
	m.cut("glow",Vector3(0,.43,.36),Make.star(.21,.48,4),.09)

static func ram(m):
	for i in [-1,1]:
		m.color = GOLD
		var a := Vector3(.63*i,.32,-.49)
		for j in 11:
			var th := j*.45
			var b := Vector3(i*(.79+.29*sin(th)),.35+.49*sin(th),-.28+.49*cos(th))
			m.tube("gold",a,b,.235-.015*j,8)
			a=b
		m.color=INK
		m.ball("paint",Vector3(i*.31,.043,-.92),.35,.91)
		m.color=RED
		m.ball("glow",Vector3(i*.32,.038,-1.14),.19,.75)
		m.color = MILK
		m.box("paint",Transform3D(Basis(Vector3.BACK,i*.31),Vector3(i*.36,.24,-1.185)),Vector3(.46,.083,.1))
	m.color=GOLD
	m.ball("gold",Vector3(0,-.22,-1.07),.24,.85)
	m.cut("gold",Vector3(0,.54,-.88),Make.shape("diamond",.2),.08)

func build(parent,g):
	root=parent
	t=g.track
	if g.level==5:
		var m := Make.new()
		m.color=RED
		for j in 4:
			m.cut("glow",Transform3D(Basis(Vector3.RIGHT,-PI/2),Vector3(0,.056,-1.7-1.35*j)),Make.arrow(.56),.03)
		arrow=C.place(g.foe,m.node())
		for i in 2:
			var ward:=C.hoop(g.foe,1.31+.26*i,.085,GOLD,"glow")
			guards.append(ward)
		ripple=C.hoop(root,1.,.034,RED,"glow",56)
		shadow=C.disc(g.foe,1.8,Color(.04,.01,.04,.66))
		shadow.position.y=.05
		mask=C.place(g.foe,Make.once("dial ram",ram),UP*1.1)
		warning=C.hoop(g.foe,1.46,.082,RED,"glow")
		return
	var arch := Make.new()
	arch.color=INK
	for j in 7:
		arch.box("paint",Vector3((j-3)*.81,2.72,0),Vector3(.78,.37,.12))
		arch.color=GOLD
		arch.ball("gold",Vector3((j-3)*.81,2.48,0),.095)
		arch.color=INK
	door = C.place(g.gate,arch.node())
	light=C.hoop(g.gate,2.47,.13,MINT,"glow",48)
	light.rotation.x=PI/2
	light.position.y=.44
	rim=C.hoop(g.gate,1.98,.09,MINT,"glow",48)
	rim.position.y=.11
	var m := Make.new()
	if g.level==4:
		var line: Dictionary = t.lines[6*N-6]
		for side in [-1,1]:
			var a: Vector3=line.a+side*line.side*(line.w-.05)
			m.color=INK
			m.tube("paint",a-UP*.39,a+UP*7.33,.23,10)
			m.color=GOLD
			m.ball("gold",a+UP*7.34,.34,1.25)
			for y in [2.,4.,6.]: m.ring("gold",a+UP*y,.24,.06)
		m.color=RED
		m.tube("paint",line.a+line.side*line.w+UP*7.03,line.a-line.side*line.w+UP*7.03,.24,10)
	for k in 12:
		var l: Dictionary=t.lines[k*N+6]
		var base := frame(l)
		match l.type:
			"tube":
				tunnel(k*N)
				for i in range(k*N+1,k*N+N,2):
					var v: Dictionary=t.lines[i]
					var f := C.place(root,Make.once("sun pipe",tube),v.a+UP*.13)
					f.basis=frame(v)*Basis(Vector3.RIGHT,PI/2)
					f.scale=Vector3.ONE*(v.w+.03)
					leaks.append(f)
			"wheel":
				var w:=C.place(root,Make.once("sun wheel",rotor),l.a+UP*.064)
				w.basis=base
				w.scale=Vector3.ONE*(l.w-.12)
				wheels.append([w,base,l.w-.12])
			"drum":
				l=t.lines[k*N+4]
				drum=C.place(root,Make.once("sun drum",bounce),l.a.lerp(l.b,.56))
				drum.basis=frame(l)
			"tilt":
				m.color = INK
				m.tube("metal",l.a-l.side*(l.w+.55)-UP*.57,l.a+l.side*(l.w+.55)-UP*.57,.49)
				for i in [-1,1]:
					m.color=GOLD
					m.ball("gold",l.a+i*l.side*(l.w+.42)-UP*.25,.49)
				m.color=RED
				m.turned("paint",l.a,[[.45,-4.7],[1.9,-.63],[0,-.63]])
			"magnet":
				for i in [-1,1]:
					var q: Vector3=l.a+l.side*i*(l.w+.3)
					var a := C.place(root,Make.once("sky magnet",magnet),q)
					a.basis=base
					var field := C.hoop(a,.84,.05,RED if i>0 else Color("598aff"),"glow")
					field.rotation.z=PI/2
					magnets.append([field,i])
			"wind":
				var mount := Make.new()
				for i in [-1,1]:
					var q: Vector3=l.a+l.side*i*(l.w+.16)
					mount.color = INK
					mount.tube("metal",q-UP*.49,q+UP*3.86,.15)
					mount.color = GOLD
					mount.ball("gold",q+UP*3.93,.24)
					var f := C.place(root,Make.once("kite fan",fan),q+UP*1.55)
					f.basis=base
					var outer:=C.hoop(f,1.15,.08,GOLD)
					outer.rotation.x=PI/2
					rotors.append([f,base])
				mount.color = GOLD
				mount.tube("gold",l.a+l.side*l.w+UP*3.86,l.a-l.side*l.w+UP*3.86,.09)
				frame_node = mount.node()
				root.add_child(frame_node)
				chime=C.place(root,Make.once("wind chime",chimes),l.a+UP*2.89)
				chime.basis=base
				for j in 4:
					var a:=C.hoop(root,1.2,.04,MINT,"glow")
					vanes.append([a,l])
	if not m.parts.is_empty(): root.add_child(m.node())

func tick(g):
	var tm: float = g.clock
	if g.level==5:
		arrow.visible=g.action=="warn"
		arrow.rotation.y=atan2(-g.aim.x,-g.aim.z)
		mask.rotation.y=atan2(g.foe.position.x-g.player.position.x,g.foe.position.z-g.player.position.z)
		mask.rotation.z=sin(tm*23)*.13 if g.action=="warn" else 0.
		for i in 2:
			guards[i].visible=i<g.armor
			guards[i].position.y=1.+.28*i
			guards[i].rotation.z=.32*cos(tm*2.+i*PI)
		ripple.visible=g.wave>0
		if ripple.visible:
			ripple.scale=Vector3(maxf(g.wave,.1),2,maxf(g.wave,.1))
			ripple.position=g.source+UP*.17
		warning.visible=g.action in ["warn","rush"]
		warning.position.y=.14+.1*sin(tm*14.)
		return
	door.position.y=.53+g.arrival*.61
	light.visible=g.opened
	rim.visible=g.opened
	light.rotation.z=tm*2
	for pair in rotors: pair[0].basis=pair[1]*Basis(Vector3.BACK,tm*5.+sin(tm*2.5+t.phase))
	for pair in wheels:
		pair[0].basis=(pair[1]*Basis(UP,tm*1.3)).scaled(Vector3.ONE*pair[2])
	for pair in magnets:
		var v: float = sin(tm*2.5+t.phase)*pair[1]
		pair[0].visible=v>0
		pair[0].position=Vector3(-pair[1]*(1.-v)*2,1,0)
	if drum: drum.scale.y=.68 if g.player.spring>1.22 else 1.
	if chime:
		chime.rotation.z=.44*sin(tm*(10 if g.spun else 2))
		var offset: Vector3 = chime.position-g.cam.position
		var behind := offset.dot(-g.cam.basis.z)
		frame_node.transparency=1.-maxf(smoothstep(3.6,5.5,behind),smoothstep(6.8,8.0,offset.length()))
		chime.transparency=frame_node.transparency
		for pair in rotors:
			pair[0].transparency=frame_node.transparency
			pair[0].get_child(0).transparency=frame_node.transparency
	for j in vanes.size():
		var l: Dictionary=vanes[j][1]
		var lift := fposmod(tm*1.52+j*.25,1.0)
		var a: Node3D=vanes[j][0]
		a.position=l.a+l.side*(1.97 if j%2 else -1.97)+UP*(.09+lift*.88)
		a.scale=Vector3.ONE*maxf(1.-lift,.01)
	for ring in leaks:
		ring.visible = (ring.position-g.cam.position).dot(-g.cam.basis.z)>5.6 or ring.position.distance_squared_to(g.cam.position)>65.0

func tunnel(i: int):
	var wall := Make.new()
	var part := wall._part("paint")
	for a in range(i,i+N+1):
		var l: Dictionary = t.lines[a]
		var base: Basis = frame(l)
		for q in 25:
			var u := float(q)/24
			var ray := base.x*cos(PI*u)+base.y*sin(PI*u)
			var j: int = part.v.size()
			wall._v(part,Transform3D.IDENTITY,l.a+UP*.13+ray*l.w,ray,Vector2(u,a-i))
			if q>0 and a>i: wall._quad(part,j-26,j-25,j,j-1)
	var obj := C.instance(root,wall.mesh(),C.material(preload("res://play/glass_ball/tunnel.gdshader")))
	obj.cast_shadow=0

