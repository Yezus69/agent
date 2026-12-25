extends StaticBody3D

const Marks = preload("res://kit/marks.gd")
const UP = Vector3.UP
var g
var role := 0
var hp := 1
var full := 1
var center: Vector3
var edge: float
var tall: float
var model: Node3D
var state := "patrol"
var timer := 0.0
var cycle := 0
var immune := 0.0
var wind: float
var reach: float
var last: Vector3
var start: Vector3
var aim: Vector3
var marker
var bar
var wave := -1.0
var origin: Vector3
var phase := 0.0
var recoil := Vector3.ZERO

func form(game,p,r,k):
	g = game
	role = k
	center = p
	position = p
	phase = p.z + p.x
	edge = r-[0.65,1.15,0.9][k]
	tall = [1.35,2.55,2.25][k]
	full = [1+roundi(Yard.hard),4+roundi(4*Yard.hard),3][k]
	hp = full
	collision_layer = 4
	collision_mask = 0
	var c := CollisionShape3D.new()
	c.shape = CylinderShape3D.new()
	c.shape.radius = [0.37,0.72,0.51][k]
	c.shape.height = tall*0.88
	c.position.y = c.shape.height*0.5
	add_child(c)
	if not Lib.dark:
		model = Lib.make("skeletons_1.0/skeleton_"+["rogue","warrior","mage"][k],tall)
		add_child(model)
		if k<2:
			bar = Marks.bar(self,tall+0.35,[0.85,1.9][k])
	Yard.thing(self,["red hood","hill keeper","bell thief"][k],{"hurts":true,"use":k==2,"size":Vector3(tall*0.55,tall,tall*0.55)})

func reset():
	clear_mark()
	state = "patrol"
	timer = 0
	immune = 0
	wave = -1
	collision_layer = 4
	position = center
	if model:
		model.rotation = Vector3.ZERO
		model.position = Vector3.ZERO

func play(clip,speed:=1.0):
	if model:
		Lib.play(model,clip,0.1,speed)

func clear_mark():
	if is_instance_valid(marker):
		marker.queue_free()
		marker = null

func take_hit(power, _by, _why, push):
	if hp<=0 or immune>0 or role==2:
		return false
	hp = maxi(0,hp-maxi(1,roundi(power*4)))
	recoil = (position-g.h.position).normalized()*push/(1+role)
	recoil.y = 0
	if bar:
		bar.fill = float(hp)/full
	if model:
		Marks.flash(model)
	immune = 0.25
	if hp<=0:
		vanish()
	elif role==0 or push>4 or state!="wind":
		clear_mark()
		state = "hit"
		timer = 0.3
		play("hit")
	return true

func vanish():
	clear_mark()
	collision_layer = 0
	state = "gone"
	Yard.did("down a foe")
	timer = 1.15
	if bar:
		bar.hide()
	play("die")
	Yard.forget(self)
	if role==0:
		Yard.treat("scattered bones")

func face(v):
	if v.length_squared()>0.01:
		rotation.y = atan2(-v.x,-v.z)

func move(p,s,d):
	var v: Vector3 = p-position
	v.y = 0
	face(v)
	position = center+(position-center+v.limit_length(s*d)).limit_length(edge)
	play("run" if s>2 else "walk",1.15)

func advance(d):
	timer -= d
	immune -= d
	if state=="gone":
		if visible and timer<=0:
			Marks.burst(self,position+UP*0.6,"magic",1.1)
			hide()
		return
	var h = g.h
	if bar:
		bar.visible = position.distance_to(h.position)<11
	if recoil.length_squared()>0.001:
		position = center+(position-center+recoil*d).limit_length(edge)
		recoil = recoil.move_toward(Vector3.ZERO,11*d)
	var p: Vector3 = h.position
	var v := p-position
	var flat := Vector3(v.x,0,v.z)
	var dist := flat.length()
	var boss := role==2
	if wave>=0:
		wave += d*8
		var a := p-origin
		if absf(Vector2(a.x,a.z).length()-wave)<0.48 and absf(a.y)<0.55:
			h.take_hit(0.2,self,"attic shockwave",4.5)
		if wave>13:
			wave = -1
	var close = boss or (Vector2(p.x-center.x,p.z-center.z).length() < edge+1.2 and absf(p.y-center.y)<3.6 and h.mode!="dead")
	match state:
		"patrol","search":
			if close:
				state = "chase"
				Yard.did("chased")
				Marks.say(self,"!",tall,Color.ORANGE_RED)
			elif state=="search" and timer>0:
				move(last,1.85,d)
			else:
				state = "patrol"
				var t: float = phase + g.clock*0.85
				move(center+Vector3(cos(t),0,sin(t))*edge*0.48,1.25,d)
		"chase":
			if not close:
				state = "search"
				timer = 2.0
				return
			last = p
			if dist < [1.65,2.55,3.5][role] or boss and hp<3 and dist<8:
				attack(p)
			else:
				move(p,2.2+2.0*Yard.hard+role*0.6,d)
		"wind","leap":
			var t := clampf(1-timer/wind,0,1)
			if marker:
				marker.fill = t
			if state=="leap":
				position = start.lerp(aim,t)+UP*sin(t*PI)*4
			if timer<=0:
				clear_mark()
				play("heavy",1.6)
				if role>0:
					Marks.wave(self,position,reach,0.35,Color.ORANGE_RED)
					g.cam.shake(0.36)
				if Vector2(p.x-position.x,p.z-position.z).length()<reach:
					if absf(p.y-position.y)>=1.1:
						Yard.did("dodge a strike")
					if absf(p.y-position.y)<1.1:
						h.take_hit(0.2 if role<2 or Yard.hard<0.65 else 0.4,self,["hood swipe","hill slam","bell smash"][role],3.5+role)
				if boss and hp<3:
					origin = position
					wave = 0
					Marks.wave(self,origin,13,13.0/8,Color("ff4772"),0.95)
				state = "open"
				timer = (3.6-Yard.hard*1.4) if boss else (1.1-0.6*Yard.hard)
				if boss:
					Marks.say(self,"X",tall,Color.YELLOW,timer)
		"open","hit":
			if boss:
				play("hit",0.65)
			if boss and dist<2.5 and absf(v.y)<2 and Input.is_action_pressed("x") and h.mode not in ["stun","dead"]:
				state = "held"
				Yard.did("carry")
				collision_layer = 0
				timer = 0.28
				h.look.act("pick",0.3)
			elif timer<=0:
				state = "chase"
		"held":
			position = p+UP*1.65
			if model:
				model.rotation.z = PI*0.5
				model.position = Vector3(1.0,0.48,0)
			if timer<0 and Input.is_action_pressed("b"):
				if model:
					model.position = Vector3.ZERO
				state = "thrown"
				start = position
				aim = center + Vector3(p.x-center.x,0,p.z-center.z).limit_length(edge-1)
				aim = center+(aim+h.forward()*7-center).limit_length(edge-0.3)
				h.look.act("throw",0.5)
				timer = 0.75
				hp -= 1
				Yard.did("throw")
				if hp>0:
					Yard.did("boss phase")
				Yard.gain(0.22/3,"rang bell "+str(3-hp))
		"thrown":
			var t := clampf(1-timer/0.75,0,1)
			position = start.lerp(aim,t)+UP*sin(PI*t)*3
			if model:
				model.rotation.z = PI*0.5+PI*1.5*t
			if timer<=0:
				collision_layer = 4
				Marks.burst(self,position+UP,"stars",1.6)
				g.cam.shake(0.65)
				g.tune.peal([-20,-12,0])
				state = "chase"
				if hp<=0:
					vanish()
					g.finished = true
					g.tune.peal([-12,-8,0,4,7,12,14,16,19,24])
					g.wait = 2.5
					g.say("Daybreak!",4)
					h.stop(true)
					h.look.play("cheer",2.5)

func attack(p: Vector3):
	cycle += 1
	face(p-position)
	state = "leap" if role==2 and (hp==2 or cycle%2==0) else "wind"
	wind = [0.64,0.88,1.04][role]-Yard.hard*0.28
	timer = wind
	start = position
	aim = position
	if state=="leap":
		aim = center+Vector3(p.x-center.x,0,p.z-center.z).limit_length(edge)
	reach = [1.9,2.9,3.75][role]
	play("jump" if state=="leap" else "cast",1.0/wind)
	marker = Marks.ground(self,"circle",aim,0,reach)

func work():
	var left := maxf(0,g.h.position.distance_to(position)-1.55)
	if role==2:
		left = 0 if state in ["held","thrown"] else left + (3 if state=="open" else 5)
	return left + hp*5.0

func want():
	return {"what":"throw bell thief" if role==2 else "beat hill keeper","at":self,"verb":("throw" if state=="held" else "grab") if role==2 else "fight","far":work}

