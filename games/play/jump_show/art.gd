extends Node3D

const Rigs = preload("res://play/jump_show/rigs.gd")
const Make = preload("res://kit/items_make.gd")
const Arena = preload("res://play/jump_show/arena.gd")
const INK := Color("232042")
const MILK := Color("fff5de")
const SUN := Color("ffbd18")
const PINK := Color("ff275d")
const LIME := Color("98ed36")
const COOL := Color("27dfec")
const PALETTES := [
	["fd9e27","fa5169","7641c7"],
	["25cdc4","34baff","3250ae"],
	["ff6682","ffaf39","923283"],
	["a18bff","ff6eb8","6232ba"],
	["acd646","1fcbaa","188b95"]]
var game
var bay := Arena.new()
var music := preload("res://play/jump_show/sound.gd").new()
var shadow: MeshInstance3D
var medals := []
var mats := []
var hud
var carried: Node3D
var past_velocity := 0.0
var celebrating := false
var in_water := false
var last_health := 1.0
var spray: MeshInstance3D
var t := 0.0

func _ready():
	add_child(bay)
	add_child(music)
	var canvas := CanvasLayer.new()
	add_child(canvas)
	hud = preload("res://play/jump_show/hud.gd").new()
	canvas.add_child(hud)
	shadow = MeshInstance3D.new()
	add_child(shadow)
	shadow.mesh = PlaneMesh.new()
	shadow.mesh.size = Vector2(1.45,1.45)
	shadow.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	shadow.material_override = ShaderMaterial.new()
	shadow.material_override.shader = preload("res://play/jump_show/shadow.gdshader")
	spray = Make.once("wake",func(m):
		m.color = MILK
		m.ring("glow",Vector3.ZERO,.7,.033)
		m.ring("glow",Vector3.ZERO,.94,.018)
	)
	add_child(spray)
	carried = jewel("battery")
	add_child(carried)

func dress(g):
	game = g
	hud.game = g
	var c = g.c
	var part: float = 1.0 if c.finale else g.round_no/float(maxi(1,g.draw.size()-1))
	bay.layout(c,part)
	medals.clear()
	mats.clear()
	for d in c.decks:
		deck(c,d)
	for f in c.traps+c.posts:
		Rigs.machine(c,f)
	for i in c.rivals.size():
		var m := Lib.make("sushirestaurantkit/"+["rabbit_grey","rabbit_blond","rabbit"][i],1.57)
		c.rivals[i].node.add_child(m)
	for it in c.items:
		var model := jewel(it[1])
		it[0].add_child(model)
		if it[1]!="socket": medals.append(model)
	arch(c)
	if c.radius: lighthouse(c)
	refresh()

func deck(c,d):
	var i: int = int(d.key.get_slice(" ",1))
	var w: float = d.size.x
	var z: float = d.size.y
	var pal: Array = PALETTES[c.flavor]
	var shade := Color(pal[int(i%4==2)])
	var edge := Color(pal[2])
	var pattern := 0
	if c.title=="Red Alert": shade = Color("3898de")
	match d.type:
		"start": shade = Color("ff9845"); edge = PINK
		"goal": shade = Color("62ec91"); edge = Color("109f97")
		"bonus": shade = SUN; edge = PINK
		"ice": pattern = 1; edge = Color("5372df")
		"crack": pattern = 2; shade = Color("f8794a"); edge = Color("b72950")
		"belt","slide": pattern = 3; shade = Color("267fcc"); edge = INK
		"spring": pattern = 4; shade = Color("fc397b")
		"tilt": pattern = 5
		"turn","lift","bob","shuttle","ferry": pattern = 6
	var m := Make.new()
	var rad := minf(w,z)*.5
	if d.disc:
		m.color = INK
		m.tube("paint",Vector3.DOWN*.85,Vector3.DOWN*.39,rad*.72,24,rad*.98)
		m.color = edge
		m.tube("paint",Vector3.DOWN*.51,Vector3.DOWN*.21,rad,28)
		m.color = MILK
		m.ring("paint",Vector3.DOWN*.26,rad-.044,.064,28)
		for j in 12:
			var rot := Basis(Vector3.UP,j*TAU/12)
			m.box("glow",Transform3D(rot,rot*Vector3(0,-.4,rad-.01)),Vector3(.28,.09,.06))
	else:
		m.color = INK
		m.box("paint",Vector3(0,-.62,0),Vector3(w-.28,.38,z-.28),.14)
		m.color = edge
		m.box("paint",Vector3(0,-.385,0),Vector3(w+.025,.395,z+.025),.15)
		m.color = MILK
		m.box("paint",Vector3(0,-.25,0),Vector3(w+.04,.083,z+.04),.03)
		for a in [-1,1]:
			for b in [-1,1]:
				m.color = MILK
				m.box("glow",Vector3(a*(w*.5-.46),-.43,b*(z*.5+.009)),Vector3(.46,.105,.04),.02)
	if c.fog and not d.disc:
		for side in [-1,1]:
			var p := Vector3(side*(w*.5-.17),0,-z*.5+.17)
			m.color = INK
			m.tube("paint",p,p+Vector3.UP*.64,.081,8)
			m.color = SUN
			m.ball("glow",p+Vector3.UP*.7,.185,1.42,8)
	var apron := m.node()
	d.add_child(apron)
	d.supports.append(apron)
	var top := Make.new()
	if d.disc:
		top.turned("paint",Vector3.ZERO,[[0,-.24],[rad,-.24],[rad,-.062],[rad-.051,0],[0,0]],32)
	else:
		top.box("paint",Vector3.DOWN*.116,Vector3(w,.232,z),.08)
	var pad := top.node()
	var mat := ShaderMaterial.new()
	mat.shader = preload("res://play/jump_show/deck.gdshader")
	mat.set_shader_parameter("span",d.size)
	mat.set_shader_parameter("disc",d.disc)
	mat.set_shader_parameter("track",not c.rivals.is_empty())
	mat.set_shader_parameter("rubber",shade)
	mat.set_shader_parameter("trim",edge)
	mat.set_shader_parameter("mark",pattern)
	mat.set_shader_parameter("stuff",c.flavor%3 if pattern==0 else 0)
	mat.set_shader_parameter("finish",1 if d==c.start else (2 if d==c.end else 0))
	if pattern==3:
		mat.set_shader_parameter("travel",-d.flow.z)
		mats.append(mat)
	pad.material_override = mat
	d.add_child(pad)
	d.supports.append(pad)
	var foot := Make.new()
	var depth: float = d.home.y-c.sea+1.5
	if d.type in ["shuttle","ferry","crack","bob"]:
		foot.color = COOL
		foot.tube("glow",Vector3(0,-.93,0),Vector3(0,-.72,0),minf(1.31,w*.43))
		foot.color = INK
		foot.tube("paint",Vector3(0,-1.28,0),Vector3(0,-.92,0),minf(.8,w*.39),12,minf(1.11,w*.41))
		var base := foot.node()
		d.add_child(base)
		d.supports.append(base)
	elif c.radius and d!=c.start:
		var anchor: Vector3 = Vector3(c.core.x,d.home.y-2.3,c.core.z)
		var v: Vector3 = (d.home-anchor)*Vector3(1,0,1)
		foot.color = INK
		foot.tube("paint",anchor+v*.41,d.home-Vector3.UP,.37,8)
		foot.color = SUN
		foot.tube("paint",d.home-Vector3.UP*1.3,d.home-Vector3.UP*.58,.74,12)
		if d.type=="lift":
			var ram := Make.new()
			ram.color = INK
			ram.tube("paint",Vector3.DOWN*(d.sway+1),Vector3.DOWN*.64,.53)
			ram.color = SUN
			for j in 6:
				var p := Vector3.DOWN*(1+.63*j)
				ram.tube("paint",p,p+Vector3.UP*.19,.56)
			d.add_child(ram.node())
		var bracket := foot.node()
		c.add_child(bracket)
		d.supports.append(bracket)
	else:
		var stem := minf(1.15,w*.29)
		foot.color = INK
		foot.tube("paint",Vector3.DOWN*depth,Vector3.DOWN*.7,stem,12)
		foot.color = edge
		foot.tube("paint",Vector3.DOWN*1.52,Vector3.DOWN*.76,stem*1.22,12,stem*1.38)
		foot.color = MILK
		foot.tube("paint",Vector3.DOWN*1.67,Vector3.DOWN*1.47,stem*1.28,12)
		if d.type=="spring":
			foot.color = PINK
			for j in 3:
				foot.ring("paint",Vector3.DOWN*(1.86+.31*j),stem*.96,.114,16)
		if d.type=="lift":
			foot.color = SUN
			foot.tube("paint",Vector3.DOWN*(depth+7),Vector3.DOWN*1.6,.63)
			d.add_child(foot.node())
		else:
			var post := foot.node()
			c.add_child(post)
			post.position = d.home
			d.supports.append(post)

func jewel(what: String) -> Node3D:
	return Make.once("bay "+what,func(m):
		if what=="heart":
			m.color = PINK
			m.cut("gem",Vector3.ZERO,Make.heart(.41),.21,.052)
			m.color = MILK
			m.ball("glow",Vector3(-.19,.19,.11),.068)
		elif what in ["socket","battery"]:
			m.color = INK
			m.tube("paint",Vector3.DOWN*.29,Vector3.UP*.28,.39,8)
			m.color = LIME if what=="battery" else PINK
			m.tube("glow",Vector3.DOWN*.22,Vector3.UP*.22,.42,8)
			m.tube("paint",Vector3.UP*.26,Vector3.UP*.4,.205,8)
		else:
			var size := .55 if what=="medal" else .37
			var a := Transform3D(Basis(Vector3.RIGHT,PI*.5),Vector3.ZERO)
			m.color = Color("ff9e00")
			m.cut("paint",Vector3.ZERO,Make.circle(size),.16,.045)
			m.color = SUN
			m.ring("gem",a,size*.83,size*.15,16)
			if what=="medal":
				m.color = PINK
				for s in [-1,1]:
					m.box("paint",Transform3D(Basis(Vector3.BACK,s*.24),Vector3(.23*s,-.48,0)),Vector3(.32,.66,.09))
			m.color = MILK
			m.cut("glow",Vector3.ZERO,Make.star(size*.59,.57),.192,.01)
	)

func arch(c):
	var m := Make.new()
	for s in [-1,1]:
		var p := Vector3(2.38*s,0,0)
		m.color = INK
		m.tube("paint",p,p+Vector3.UP*4.4,.255)
		m.color = SUN
		m.tube("paint",p,p+Vector3.UP*.51,.4)
		m.color = LIME
		m.tube("glow",p+Vector3.UP*.8,p+Vector3.UP*3.4,.29)
		m.color = PINK
		m.ball("paint",p+Vector3.UP*4.32,.42)
	m.color = INK
	m.box("paint",Vector3.UP*3.97,Vector3(5.6,1.19,.57),.18)
	for i in 12:
		m.color = MILK
		m.box("paint",Vector3((i-5.5)*.436,3.745+.442*(i%2),.296),Vector3(.434,.443,.035))
	m.color = SUN
	m.cut("glow",Vector3(0,4.23,.49),Make.star(1.11,.58),.38,.07)
	c.gate.add_child(m.node())
	if c.finale:
		var cup := Lib.make("trophy/trophy_2e32184e",2.18)
		c.gate.add_child(cup)
		cup.position = Vector3(0,0,-1.5)

func lighthouse(c):
	var m := Make.new()
	var p: Vector3 = c.core
	var rad: float = c.radius-4.51
	for i in range(-2,ceili(c.highest/3.0)+1):
		m.color = PINK if i%2 else MILK
		m.tube("paint",p+Vector3.UP*(i*3),p+Vector3.UP*(i*3+3),rad,32)
		m.color = INK
		m.tube("paint",p+Vector3.UP*(i*3),p+Vector3.UP*(i*3+.18),rad+.11,32)
	var high: float = (ceili(c.highest/3.0)+1)*3
	m.color = INK
	m.tube("paint",p+Vector3.UP*high,p+Vector3.UP*(high+.74),rad+.4,32)
	m.color = SUN
	m.tube("glow",p+Vector3.UP*(high+.73),p+Vector3.UP*(high+4),rad*.75,24)
	m.color = PINK
	m.tube("paint",p+Vector3.UP*(high+4),p+Vector3.UP*(high+7),rad+.46,32,.04)
	c.add_child(m.node())

func _physics_process(_dt):
	if game and game.c: refresh()

func refresh():
	var b = game.body
	var c = game.c
	t = c.clock
	Rigs.update(c,b)
	bay.crowd.set_shader_parameter("cheer",float(game.clear))
	carried.visible = c.relay==2
	carried.position = b.position+Vector3.UP*(Yard.tall+.46)
	for n in medals:
		n.rotation.y = sin(3*t+n.global_position.x)*1.18 + b.cam.rotation.y
		n.position.y = .28+.115*sin(t*4+n.global_position.z)
	for m in mats: m.set_shader_parameter("clock",t)
	spray.visible = b.swim
	if b.swim:
		spray.position = Vector3(b.position.x,c.sea+.044,b.position.z)
		spray.scale = Vector3.ONE*(.87+fmod(t*1.13,.42))
	if b.swim and not in_water:
		Make.puff(c,spray.position,MILK,.86)
	in_water = b.swim
	if game.clear and not celebrating:
		music.cue("win" if Yard.ended else "clear")
		Lib.play(b.model,"cheer",.12)
		for s in [-1,1]:
			var at: Vector3 = c.gate.to_global(Vector3(s*2.22,2.64,.38))
			Make.bits(c,at,SUN,1.45)
			Make.bits(c,at,COOL if s>0 else PINK,1.3)
			Make.sparkle(c,at,MILK)
	if game.waiting>0 and not game.clear and not celebrating:
		music.cue("splash")
		Make.puff(c,b.position+Vector3.UP*.63,MILK,1.6)
		Make.bits(c,b.position+Vector3.UP,COOL)
	celebrating = game.waiting>0
	if last_health>Yard.health+.01:
		hud.flash = .28
		if game.waiting<=0: music.cue("bonk")
		Make.bits(c,b.position+Vector3.UP,PINK,.66)
	last_health = Yard.health
	if b.floor_deck and past_velocity< -5 and not game.clear:
		Make.puff(c,b.position+Vector3.UP*.07,MILK,.56)
	if b.velocity.y>6 and past_velocity<b.velocity.y-3 and b.stun<=0:
		music.cue("jump" if b.extra else "kick")
		Make.burst(c,b.position,{"n":10,"life":.36,"size":.22,"color":COOL if not b.extra else MILK,"speed":2.2})
	past_velocity = b.velocity.y
	var sight: Vector3 = b.cam.position-b.position-Vector3.UP
	for d in c.decks:
		var occludes := false
		if d!=b.floor_deck and d!=b.hook and d.position.y>b.position.y+.48 and d.position.distance_squared_to(b.position)<120 and sight.y>.2:
			var scale_y := clampf((d.position.y-b.position.y-1.4)/sight.y,.05,1)
			var p: Vector3 = b.position+Vector3.UP+sight*scale_y
			occludes = d.over(p,.32) and p.y>d.position.y-1.65
		for part in d.supports:
			part.visible = not occludes
	shadow.visible = false
	var best := float(c.sea)
	shadow.basis = Basis.IDENTITY
	for d in c.decks:
		if d.gone or not d.over(b.position,0): continue
		var y: float = d.height(b.position)
		if y<=b.position.y+.08 and y>best:
			best = y
			shadow.basis = d.basis
	shadow.position = Vector3(b.position.x,best+.024,b.position.z)
	shadow.visible = b.position.y>best-.13
	hud.queue_redraw()

