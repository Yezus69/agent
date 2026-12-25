extends RefCounted
const Make = preload("res://kit/items_make.gd")
const UP = Vector3.UP
const B = Vector3.BACK
var g
var wing
var node
var mode = "lurk"
var wait = 0.0
var aim = Vector3.ZERO
var stride = 0.0
var ends
var turn = 0
var wings = []
var enemy
var ring
var warning

func _init(game,t,offset):
	g = game
	wing = t
	stride = offset
	ends = [Vector3((g.w+1.1)*t.side,t.y,t.z),Vector3((g.w+t.len-3.25)*t.side,t.y,t.z)]
	node = game.marker(ends[0].lerp(ends[1],offset),"velvet moth",{"hurts":true,"size":Vector3(1.29,1.78,0.73)})
	if Lib.dark: return
	enemy = Node3D.new()
	node.add_child(enemy)
	var m = Make.new()
	m.color = Color("432444")
	m.ball("cloth",Vector3.ZERO,0.235,1.361)
	m.ball("paint",UP*0.175,0.313,0.91)
	for s in [-1,1]:
		var tip = Vector3(0.29*s,0.65,-0.14)
		m.tube("paint",UP*0.296,tip,0.029)
		m.color = Color("ff552d")
		m.ball("glow",tip,0.065)
		m.ball("glow",Vector3(0.118*s,0.195,-0.257),0.089,1.29)
		m.color = Color("351b38")
		m.ball("paint",Vector3(0.114*s,0.199,-0.326),0.047)
	enemy.add_child(m.node())
	for s in [-1,1]:
		var a = Make.new()
		for k in [1,-1]:
			var pt = Vector3(s*(0.429+0.078*k),0.235*k,0.041)
			var b = Basis(B,s*k*0.565)*Basis.from_scale(Vector3(1.34,0.72,0.18))
			a.color = Color("8b2a68")
			a.ball("cloth",Transform3D(b,pt),0.36)
			a.color = Color("ed5764")
			a.ball("cloth",Transform3D(b,pt-0.013*B),0.288)
			a.color = Color("ffc649")
			a.ball("paint",pt-B*0.071,0.129)
			a.color = Color("4e2655")
			a.ball("paint",pt-B*0.133,0.083)
		var wingtip = a.node()
		enemy.add_child(wingtip)
		wings.append(wingtip)
	m = Make.new()
	m.color = Color("ff4829")
	m.ring("glow",UP*0.054,1.03,0.045)
	ring = m.node()
	g.add_child(ring)
	warning = Label3D.new()
	warning.text = "!"
	warning.font = Lib.font("fonts/lilitaone-regular")
	warning.font_size = 98
	warning.pixel_size = 0.009
	warning.modulate = Color("ff7747")
	warning.outline_size = 18
	warning.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	warning.position.y = 2.32
	node.add_child(warning)

func tick(dt):
	wait -= dt
	var pos = node.position
	var p = g.me.position
	var dist = pos.distance_to(p)
	var local = absf(p.y-wing.y)<0.5 and wing.side*p.x>g.w-0.24 and absf(wing.z-p.z)<3.56
	if g.swing>0 and dist<2.54 and local and mode!="sleep":
		mode = "sleep"
		wait = 9-3*Yard.hard
		g.show.burst(pos+UP)
		Yard.did("hit")
		Yard.did("stun")
		if not Lib.dark: g.show.bell()
	match mode:
		"lurk":
			var delta = ends[turn]-pos
			if delta.length()<0.065: turn = 1-turn
			else: node.position = pos.move_toward(ends[turn],dt*1.15)
			if local and dist<(2.0 if g.quiet else 6.6):
				mode = "chase"
				Yard.did("chased")
		"chase":
			if not local or g.quiet and dist>3.1:
				mode = "rest"
				wait = 1.35
				Yard.did("shake off")
			elif dist<3.6:
				aim = p+g.me.velocity.limit_length(3.1)*0.37
				aim.y = wing.y
				mode = "wind"
				wait = 0.88-Yard.hard*0.35
			else:
				node.position = pos.move_toward(p,dt*(2.8+1.35*Yard.hard))
		"wind":
			if wait<0:
				mode = "dive"
				wait = 0.45
		"dive":
			node.position = pos.move_toward(aim,dt*(9+Yard.hard*4))
			if local and dist<1.18:
				g.hurt(0.16+0.13*Yard.hard,"Moth bite!   B to swat")
				mode = "rest"
				wait = 2.8
			elif wait<0 or pos.distance_to(aim)<0.09:
				mode = "rest"
				wait = 2.35
				if local: Yard.did("dodge a strike")
		"sleep","rest":
			if wait<0: mode = "lurk"
	var dir = p-pos if mode in ["chase","wind"] else node.position-pos
	if dir.length()>0.001: node.rotation.y = rotate_toward(node.rotation.y,atan2(-dir.x,-dir.z),dt*7)

func animate():
	var t = g.time+stride
	enemy.position.y = 1.31+sin(t*4)*0.22
	enemy.visible = g.cam.position.distance_to(node.position+UP*1.3)>1.39
	enemy.rotation.z = 0
	if mode=="wind": enemy.position.y = 1.76
	if mode=="dive": enemy.position.y = 0.87
	if mode=="sleep":
		enemy.position.y = 0.47
		enemy.rotation.z = PI
	for i in 2: wings[i].rotation.y = (2*i-1)*(sin(t*26)*0.72 if mode!="sleep" else 0.1)
	warning.visible = mode=="wind"
	ring.visible = mode in ["wind","dive"]
	ring.position = aim

