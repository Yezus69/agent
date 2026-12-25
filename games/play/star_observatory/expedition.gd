extends RefCounted

const Make = preload("res://kit/items_make.gd")
const Marks = preload("res://kit/marks.gd")
const UP = Vector3.UP
const SPECIAL = ["Dive for the reef star","Fire the volcano cannon","Bounce up the bloom","Slam three sun seals","Ride the ice chute","Cross the ferry docks"]
const CLUE = ["ZL dives. Follow the sunken lights.","X fires. Steer left or right in flight.","Land on the pink pads to bounce.","Jump, then ZL on each sun.","X to ride up. Take all three gates.","Climb the mast. Time the ferries."]
var w
var g
var art
var h
var b: int
var post: Vector3
var forward: Vector3
var star: Node3D
var markers := []
var ferries := []
var air_time := 0.
var clock := 0.
var top := Vector3.ZERO
var rings := 0
var touched := 0
var swing: Node3D
var launch := Vector3.ZERO
var next_id := -1

func setup(owner_):
	w = owner_
	g = w.game
	h = g.h
	art = w.art
	b = w.biome
	post = w.special.position
	var rng = w.routes.rng
	var n := -1000000.
	for i in 13:
		var a := Vector3.FORWARD.rotated(UP,(i-6)*.21)
		var score := 100.
		for section in w.ground:
			for offset in [13.,26.,38.]:
				var d := post+a*offset-section[0] as Vector3
				d.y = 0
				score = minf(score,d.length()-section[1])
		score += rng.randf()*.5
		if score > n:
			forward = a
			n = score
	var right := forward.cross(UP)
	var end: int = w.arms[2].back()
	next_id = end
	star = w.mark(post,SPECIAL[b])
	if not Lib.dark:
		art.tag(w.special,UP*3.4,SPECIAL[b],Color("ffdc58"),.65)
	match b:
		0:
			for k in 4:
				var p := post+forward*(9+k*4.)
				p.y = -1.4-1.23*k
				var i: int = w.point(p)
				w.road(next_id,i,"swim")
				next_id = i
				if not Lib.dark:
					var hoop = art.hoop(art,p+UP*.57,1.32,.105,Color("ffe37a"),1.2,true)
					hoop.rotation.y = atan2(forward.x,forward.z)
					for side in [-1,1]:
						var coral: Vector3 = p+right*(side*2.1)
						coral.y = -6.61
						art.model(art,"coral/coral_c26e4785",2.8,coral,k+side)
			star.position = post+forward*25
			star.position.y = -6.12
			platform(star.position,3.85,"swim")
			if not Lib.dark:
				for i in 5:
					var p := star.position+right.rotated(UP,i*PI/4)*3.
					art.tube(art,p+UP*1.25,.31,2.5,Color("cd9a70"),0,8)
					art.tube(art,p+UP*2.57,.49,.2,Color("ffeec4"),0,8)
		1:
			launch = post + forward*3.2
			top = launch + forward*27.0 + UP*9
			platform(top,7.0,"ride")
			star.position = top+forward*4.9
			if not Lib.dark:
				cannon(launch)
			swing = w.mark(top,"fire sweep",1.0,false)
			Yard.things.back().hurts = true
			if not Lib.dark:
				art.tube(swing,UP*.62,.66,1.24,Color("362232"),0.,10)
				var m = Make.new()
				m.color = Color("ff7019")
				for i in 18:
					m.ball("glow",Vector3.RIGHT*(i-8.5)*.69+UP*.59,.39,1.,8)
				swing.add_child(m.node())
		2:
			for i in 4:
				var p := post+forward*(3.0+i*6)+UP*(i*3.5)+right*sin(i*1.32)*1.7
				if i: platform(p,2.6,"jump")
				var spring = w.mark(p,"pollen spring")
				markers.append(spring)
				if not Lib.dark:
					art.tube(spring,UP*.11,1.54,.22,Color("b22176"))
					art.hoop(spring,UP*.24,1.33,.08,Color("ff80da"),1.6)
					art.hoop(spring,UP*.26,.81,.07,Color("ffeb79"),1.2)
			star.position = post + forward*27 + UP*13.8
			platform(star.position,3.6,"jump")
		3:
			for i in 3:
				var p := post + forward*(10.+i*7.4)+right*sin(i*2.7+1)*2.3+UP*(i*.94)
				platform(p,4.0,"jump")
				var pad = w.mark(p,"sun seal")
				markers.append(pad)
				if not Lib.dark:
					var m = Make.new()
					m.color = Color("bf5130")
					m.turned("clay",Vector3.ZERO,[[2.1,0],[2.,.17],[1.68,.22]],24)
					m.color = Color("ffe351")
					m.cut("glow",Transform3D(Basis(Vector3.RIGHT,-PI/2),UP*.221),Make.star(1.6,.55,9),.05)
					pad.add_child(m.node())
					art.hoop(pad,UP*.19,1.84,.055,Color("ffc70e"),1.8)
					for side in [-1,1]:
						art.model(art,"ultimatenature/cactusflowers_2",2.2,p+right*side*3.3,side)
			star.position = markers.back().position
			star.hide()
		4:
			launch = post + forward*3.2
			top = post+forward*35.0+UP*17
			platform(top,4.0,"ride")
			var a := top-forward*3.6
			var z := post+forward*5.
			w.routes.span(a,z,4.5,true)
			var from := next_id
			for i in 3:
				var p := a.lerp(z,(i+1.)/4.)
				var gate = w.mark(p,"slalom hoop",2.5)
				markers.append(gate)
				gate.rotation.y = atan2(forward.x,forward.z)
				if not Lib.dark:
					art.flag(gate,i+1)
				var id: int = w.point(p,2.1)
				w.road(from,id,"drop")
				from = id
			w.road(from,end,"drop")
			star.position = post
			star.hide()
			if not Lib.dark: cannon(launch)
		5:
			var first := post+forward*7.+UP*4.1
			platform(first,3.45,"climb")
			var base: Vector3 = first-forward*3.59
			base.y = post.y
			var pole := CylinderShape3D.new()
			pole.height = 4.12
			pole.radius = .3
			var obj = w.body(base,pole,UP*2.06)
			obj.add_to_group("climb")
			obj.add_to_group("pole")
			if not Lib.dark:
				art.tube(obj,UP*2.06,.31,4.12,Color("ffad24"))
				for k in 9: art.hoop(obj,UP*(.27+.44*k),.32,.042,Color("463455"))
			for k in 3:
				var pos := first+forward*(6.1+5.6*k)
				ferry(pos,right,k)
			star.position = first+forward*23.7
			platform(star.position,3.8,"ride")
	if not Lib.dark: art.prize(star)

func platform(p: Vector3,rad: float,how: String):
	var k: int = w.point(p,minf(rad*.7,2.2))
	w.road(next_id,k,how)
	next_id = k
	w.disc(p,rad,-9,4)

func cannon(p: Vector3):
	var m = Make.new()
	m.color = Color("18284a")
	m.turned("metal",Vector3.ZERO,[[1.32,0],[1.24,.22],[.76,.35],[.74,1.]])
	m.color = Color("ef6855")
	var axis := (forward+UP*1.85).normalized()
	m.tube("paint",UP*.86,UP*.86+axis*1.1,.68)
	m.color = Color("ffcf49")
	m.tube("gold",UP*.86+axis,UP*.86+axis*1.31,.8)
	m.color = Color("2a1434")
	m.tube("metal",UP*.86+axis*1.3,UP*.86+axis*1.33,.52)
	var n = m.node()
	art.add_child(n)
	n.position = p

func ferry(p: Vector3,d: Vector3,i: int):
	var ferry_ := AnimatableBody3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(3.8,.48,3.8)
	var shape := CollisionShape3D.new()
	shape.shape = box
	shape.position.y = -.24
	ferry_.position = p
	ferry_.rotation.y = atan2(forward.x,forward.z)
	ferry_.add_child(shape)
	w.add_child(ferry_)
	Yard.thing(ferry_,"shuttle",{"size":box.size})
	var j: int = w.point(p)
	w.road(next_id,j,"ride")
	next_id = j
	ferries.append([ferry_,p,d,i*2.1])
	if Lib.dark: return
	var m = Make.new()
	m.color = Color("242c4e")
	m.box("metal",-UP*.27,box.size,.1)
	m.color = Color("e3e6f4")
	m.box("paint",-UP*.05,Vector3(3.42,.11,3.52))
	m.color = Color("44fafa")
	m.ring("glow",UP*.04,1.34,.048)
	for side in [-1,1]:
		m.box("glow",Vector3(side*1.8,-.05,0),Vector3(.12,.08,3.6))
	ferry_.add_child(m.node())

func slam():
	if b!=3 or w.stars[5] or h.mode!="stun": return
	for n in markers:
		if n.visible and n.position.distance_to(h.position)<2.22:
			n.hide()
			touched += 1
			Yard.did("dig")
			Yard.treat("sun seal")
			Marks.burst(w,n.position,"dust",2.2)
			g.say("Seals   %d / 3"%touched)
			if touched==3:
				star.show()
				g.say("The last seal reveals a star!")
			return

func flight():
	var target := top-forward*2.0
	var high := top.y+6.5
	var v := sqrt(2.*h.s.gravity*(high-h.position.y))
	air_time = v/h.s.gravity+sqrt(2.*(high-target.y)/h.s.gravity)
	var vel: Vector3 = ((target-h.position)*Vector3(1,0,1))/air_time
	h.launch(vel + UP*v)
	h._no_say = air_time*.72
	h._rising = false
	h._peak = top.y
	g.cam.shake(.38)
	Marks.burst(w,h.position+UP,"sparks",2.)
	Yard.did("shoot")
	g.say("Airborne!")

func step(d:float,p:Vector3,use:bool):
	clock += d
	if b==5:
		for ferry_ in ferries:
			ferry_[0].position = ferry_[1]+ferry_[2]*sin(clock*1.26+ferry_[3])*(2.1+Yard.hard)
	if b==1:
		swing.rotation.y = clock*(1.13+Yard.hard)
		if absf(p.y-top.y)<1.14 and p.distance_to(top)<6.5 and absf(swing.to_local(p).z)<.66:
			h.take_hit(.14,top,"fire sweep",4.0)
	if air_time>0.0:
		air_time -= d
		if h.mode!="air": air_time = 0.0
	if w.stars[5]: return
	if p.distance_to(post)<5.:
		g.prompt = CLUE[b]
	if b in [1,4] and p.distance_to(launch)<2.7 and use and air_time<=0.:
		rings = 0
		flight()
	elif b==2 and h.velocity.y<=0.1:
		for n in markers:
			if g.near(p,n.position,1.55,.34):
				h.launch(UP*sqrt(2.*h.s.gravity*5.6)+forward*5.)
				Marks.burst(w,n.position,"magic",1.3)
	elif b==4 and rings<3:
		if g.near(p,markers[rings].position,2.6,2.3):
			rings += 1
			Yard.treat("chute hoop")
			g.say("Chute   %d / 3"%rings)
			if rings==3:
				Yard.did("slide")
				star.show()
	if star.visible and g.near(p,star.position,1.65,1.7) and p.y>=star.position.y-.34:
		star.hide()
		g.award(5)
