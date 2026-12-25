extends RefCounted
const Make := preload("res://kit/items_make.gd")
const GOLD := Color("ffba39")
const INK := Color("173458")
const JADE := Color("028b8c")
const MILK := Color("fff1cd")
const RED := Color("ef4539")
const SUN := Color("fff679")
const UP := Vector3.UP
const O := Vector3.ZERO
const FLAT := Vector3(1,0,1)

static func place(parent: Node, n: Node3D, p := Vector3.ZERO, turn := 0.0) -> Node3D:
	parent.add_child(n)
	n.position = p
	n.rotation.y = turn
	return n

static func instance(parent: Node, mesh: Mesh, mat: Material, at := Vector3.ZERO) -> MeshInstance3D:
	var item := MeshInstance3D.new()
	item.mesh = mesh
	item.material_override = mat
	place(parent,item,at)
	return item

static func material(shader: Shader, params := {}) -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = shader
	for k in params: m.set_shader_parameter(k,params[k])
	return m

static func disc(parent: Node, radius: float, color: Color) -> Node3D:
	var p := PlaneMesh.new()
	p.size = Vector2.ONE*radius*2
	var m := ShaderMaterial.new()
	m.shader = Shader.new()
	m.shader.code = """shader_type spatial;
	render_mode unshaded, depth_draw_never, shadows_disabled;
	uniform vec4 ink:source_color;
	void fragment(){ALBEDO=ink.rgb; ALPHA=ink.a*(1.-smoothstep(.16,.5,length(UV-.5)));}"""
	m.set_shader_parameter("ink",color)
	var obj := instance(parent,p,m)
	obj.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	return obj

static func hoop(p,r: float,wire: float,c: Color,mat := "gold",sides := 32) -> Node3D:
	var m := Make.new()
	m.color = c
	m.ring(mat,O,r,wire,sides)
	return place(p,m.node())

static func pin(n):
	var pin_model := Make.once("kiteglass pin",func(m):
		m.color = JADE
		m.turned("paint",O,[[0,-.55],[.29,-.55],[.35,-.45],[.33,-.26],[.17,.24],[.17,.43],[.23,.52],[0,.52]])
		m.color = GOLD
		for y in [-.45,-.36,.22,.51]:
			m.ring("gold",UP*y,.32 if y < 0 else (.17 if y<.3 else .21),.031,12)
		m.color = RED
		m.ball("shiny",UP*.52,.16)
		m.color = MILK
		m.turned("paint",O,[[.333,-.25],[.287,-.10]])
	)
	n.add_child(pin_model)

static func pilot(parent: Node, is_player := true) -> Dictionary:
	var core := place(parent,Node3D.new(),UP*.73)
	var seat := Make.new()
	seat.color = INK
	seat.turned("metal",O,[[0,-.66],[.2,-.62],[.38,-.5],[.48,-.32],[.4,-.23],[0,-.24]])
	seat.color = RED
	seat.turned("shiny",O,[[.31,-.54],[.46,-.41],[.49,-.31],[.46,-.29]])
	seat.color = GOLD
	seat.ring("gold",UP*-.31,.462,.034)
	for side in [-1,1]:
		seat.tube("gold",Vector3(side*.31,-.4,0),Vector3(side*.53,-.08,0),.039,8)
		seat.ball("shiny",Vector3(side*.53,-.08,0),.085)
	seat.color = MILK
	seat.cut("paint",Vector3(0,-.399,.458),Make.star(.113),.045)
	seat.color = RED if is_player else JADE
	seat.ball("paint",Vector3(0,-.01,.11),.23,.39,20)
	for i in [-1,1]:
		seat.cut("paint",Transform3D(Basis(Vector3.BACK,.45*i),Vector3(.109*i,-.067,.27)),Make.shape("diamond",.149),.044)
	seat.color = MILK
	seat.ball("paint",Vector3(0,-.147,.29),.089)
	var gondola := place(core,seat.node())
	var model := Lib.make("sushirestaurantkit/rabbit_cyan_hair" if is_player else "sushirestaurantkit/rabbit_blond",1.02)
	place(gondola,model,UP*-.4)
	Lib.play(model,"sit")
	var sphere := SphereMesh.new()
	sphere.radius=.73
	sphere.height=1.46
	var mat := material(preload("res://play/glass_ball/glass.gdshader"))
	if not is_player: mat.set_shader_parameter("tint",RED)
	var shell := instance(core,sphere,mat)
	shell.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	return {"seat":gondola,"shell":shell,"model":model,"mat":mat,"core":core}

static func sun(m):
	m.color = Color("fb7708")
	m.cut("shiny",O,Make.star(.77,.66,10),.18,.047)
	m.color = GOLD
	m.cut("glow",O,Make.star(.68,.68,10),.22,.03)
	m.color = Color("fff8a4")
	m.ball("glow",O,.37,1,18)
	for i in 4:
		var a := TAU*i/4+PI/4
		m.ball("glow",Vector3(cos(a),sin(a),0)*.78,.043,1,6)

static func rosette(m,p: Vector3,r: float,c: Color):
	m.color = c
	m.ring("paint",p,r,.045,28)
	m.color = GOLD
	m.ring("gold",p,r*.84,.022,28)
	for i in 8:
		var v := Vector3(cos(PI*i/4),0,sin(PI*i/4))
		m.color = c if i%2 == 0 else GOLD
		m.cut("paint",Transform3D(Basis(UP,-i*PI/4)*Basis(Vector3.RIGHT,-PI/2),p+v*r*.93),Make.star(.17*r,.44,4),.033)

static func arch(m):
	for i in [-1,1]:
		var a := Vector3(i*3.12,0,0)
		m.color = INK
		m.turned("paint",a,[[0,0],[.68,0],[.57,.29],[.48,.5],[.39,3.38],[.53,3.59],[0,3.65]])
		m.color = JADE
		m.turned("paint",a,[[.47,.62],[.43,3.17]])
		m.color = GOLD
		for y in [.33,.62,3.17,3.45]:
			m.ring("gold",a+UP*y,.48,.06)
		m.ball("gold",a+UP*3.84,.25,1.6)
	m.color = RED
	m.box("shiny",UP*3.53,Vector3(7.7,.34,.5),.1)
	m.color = INK
	m.box("paint",UP*3.81,Vector3(8.44,.28,.84),.13)
	m.color = GOLD
	m.box("gold",UP*3.97,Vector3(8.49,.07,.88))
	for i in 17:
		m.color = GOLD
		m.ball("gold",Vector3((i-8)*.42,3.55,0),.115)
	m.base = Transform3D(Basis.IDENTITY.scaled(Vector3.ONE*.59),UP*3.55+Vector3.BACK*.42)
	sun(m)

static func hurdle(m):
	m.color = Color("922642")
	m.box("paint",UP*.24,Vector3(6.4,.42,.33))
	for i in range(-5,6):
		m.color = MILK
		m.box("paint",Transform3D(Basis(Vector3.BACK,-.38),Vector3(i*.55,.24,0)),Vector3(.22,.39,.36))
	for s in [-1,1]:
		m.color = INK
		m.turned("paint",Vector3(s*3.13,0,0),[[0,0],[.22,0],[.21,.65],[.16,.8],[0,.8]])
		m.color = RED
		m.ball("glow",Vector3(s*3.13,.79,0),.16)

static func pearl(m, enemy: bool):
	m.color = Color("2d254d") if enemy else Color("672038")
	m.ball("shiny",O,1,1,32)
	for h in [-.6,-.52,.52,.6]:
		m.color = GOLD
		m.ring("gold",UP*h,sqrt(1-h*h),.032,30)
	for i in 14:
		var b := Basis(UP,i*TAU/14)
		m.color = RED if i%2 else GOLD
		m.cut("paint",Transform3D(b,b.z),Make.shape("diamond",.29),.034,.012)
	m.color = RED
	m.ring("paint",O,1.0,.022)

