extends Node3D

const B = preload("res://play/big_ones/book.gd")
const UP = Vector3.UP
var g
var kind
var data
var tall
var rad
var speed
var hp
var maximum
var phase
var phases
var state
var attack
var move
var span
var left
var age
var pattern
var forward = Vector3.BACK
var aim
var source
var open = 0.0
var flashed = 0.0
var flinch = 0.0
var vel = Vector3.ZERO
var mate
var helper = ""
var other_max = 0.0
var other_hp = 0.0
var other_time = 0.0
var other_flash = 0.0
var copies = []
var swing_dir = 1
var knots = 2
var exposed = false
var fire_spot
var ray_end = Vector3.ZERO
var swallowed = false

func setup(game,id):
	g = game
	kind = id
	data = B.BEASTS[id]
	tall = data[2]
	rad = data[3]
	speed = data[4]*(0.88+Yard.hard*0.37)
	maximum = (17.5+9*Yard.hard+g.stage*1.6)*(0.78 if kind in [B.CRAB,B.TOWER,B.DRAKE,B.STONE,B.OX] else 1.0)
	phases = 3 if Yard.hard>0.5 and g.stage>=3 else 2
	Yard.thing(self,data[0],{"hurts":true,"size":Vector3(rad*2,tall,rad*2)})
	helper = {B.TWINS:"ultimate_monsters/demon",B.PUPPET:"skeletons_1.0/skeleton_warrior",B.JELLY:data[1]}.get(kind,"")
	if helper:
		mate = Node3D.new()
		g.add_child(mate)
		Yard.thing(mate,"twin" if kind==B.TWINS else ("doll" if kind==B.PUPPET else "drop"),{"hurts":true,"size":Vector3(2,2.9,2)})
	if kind==B.WITCH:
		for i in 2:
			var c = Node3D.new()
			g.add_child(c)
			copies.append(c)
			Yard.thing(c,"reflection",{"hurts":true,"size":Vector3(2,tall,2)})

func retire():
	Yard.forget(self)
	if is_instance_valid(mate):
		Yard.forget(mate)
		mate.free()
	for c in copies:
		Yard.forget(c)
		c.free()
	copies.clear()

func reset_at(p):
	position = p
	forward = Vector3.BACK
	rotation.y = PI
	hp = maximum
	phase = 1
	pattern = 0
	knots = 2
	attack = ""
	vel = Vector3.ZERO
	other_hp = 0.0
	other_time = 2.8
	if helper:
		mate.visible = false
		if kind!=B.JELLY: summon()
	for c in copies: c.hide()
	open = 0.0
	exposed = false
	swallowed = false
	fire_spot = null
	flashed = 0
	flinch = 0
	enter("hunt",0.93)

func summon():
	other_max = maximum*(0.4 if kind==B.TWINS else 0.235)
	other_hp = other_max
	mate.position = g.constrain(position+Vector3.RIGHT*3.5,1.1)
	mate.show()
	other_time = 2.3

func has_helper():
	return other_hp>0

func view_target():
	if kind==B.WITCH and copies[0].visible:
		var aim_at = position
		for c in copies:
			if c.visible and g.dist(c.position,g.h.position)<g.dist(aim_at,g.h.position):
				aim_at = c.position
		return aim_at
	return focus()

func decoy(p,reach,ranged):
	var fake = view_target()
	if fake==position or g.dist(p,fake)>reach+rad and not ranged: return false
	for c in copies:
		if c.position==fake:
			g.burst(c.position+UP,"magic",1.5)
			c.hide()
			if not copies[0].visible and copies[1].visible: copies.reverse()
			return true
	return false

func focus():
	if has_helper(): return mate.position
	if kind==B.GIANT and knots>0: return boot()
	return position

func boot():
	return position+forward*0.71+forward.cross(UP)*(0.91 if knots==2 else -0.91)

func target_radius():
	return 0.92 if has_helper() or kind==B.GIANT and knots>0 else rad

func contact(p,r):
	return g.dist(p,focus()) < r+target_radius() and p.y>focus().y-0.3 and p.y<focus().y+(6.3 if kind==B.TOWER else tall+0.5)

func separate(p):
	var d = g.flat(p-mate.position)
	return p+d.normalized()*maxf(0,1.27-d.length())

func behind():
	return g.flat(g.h.position-position).normalized().dot(forward) < -0.17

func can_hit():
	match kind:
		B.TOWER: return g.h.climbing and g.h.position.y>=3.74
		B.CRAB: return behind()
		B.STONE: return state=="live" or state=="wind" and left<0.55
		B.DRAKE,B.OX,B.LENS: return open>0
		B.GIANT: return knots==0
	return true

func want():
	var me = g.h.position
	var point = focus()
	var reach = g.h.arm[2]+target_radius()
	var gap = maxf(0.0,g.dist(me,point)-reach+0.23)
	var verb = "fight"
	var buttons = ""
	var prep = 0.0
	if kind==B.CRAB:
		var side = forward.cross(UP)
		var sign_side = 1 if side.dot(me-position)>0 else -1
		var dot = forward.dot(g.flat(me-position).normalized())
		if dot>=-0.17:
			point = position+(side*sign_side-forward*0.32)*(rad+1)
		else:
			point = position-forward*(rad+0.55)
		gap = maxf(0,g.dist(me,point)-0.7)
		prep = maxf(0,dot+0.17)*3.6
	elif kind==B.TOWER:
		point = position+forward*rad
		verb = "climb" if not can_hit() else "strike"
		prep = maxf(0,4.12-me.y)*1.9
		gap = maxf(0,g.dist(me,point)-0.5)
	elif kind==B.GIANT and knots>0:
		prep = knots*4.0
	elif kind==B.LENS and not can_hit():
		prep = 5.5
		gap = maxf(0,g.dist(me,point)-7.5)
		if g.h.reload<=0 and gap<1: buttons = "x"
	elif kind==B.DRAKE and not can_hit():
		if fire_spot!=null and g.dist(position,fire_spot)>0.2:
			point = g.constrain(fire_spot+g.flat(fire_spot-position).normalized()*2.65,0.6)
			verb = "lure"
		gap = maxf(0,g.dist(me,point)-0.88)
		prep = 5.5
	elif kind==B.OX and open<=0:
		prep = 4.0
	if g.blocked(me,point) and g.dist(me,point)>2.0:
		gap += 1.5
	var far = (hp+other_hp)*3.5+gap+prep
	return {"what":data[0],"verb":verb,"at":point,"press":buttons,"far":func(): return far}

func stun(t):
	if state=="rise" or hp<=0: return
	position.y = 0
	vel = Vector3.ZERO
	open = t
	enter("rest",t)
	Yard.did("stun")
	g.burst(position+UP*1.7,"stars",1.2)

func struck(power,how,where):
	if state=="rise" or hp<=0: return
	var hit_at = focus().lerp(g.h.position,0.42)+UP*1.26
	if has_helper():
		if how=="bomb" and g.dist(where,mate.position)>3.5: return
		other_hp = maxf(0,other_hp-power)
		other_flash = 0.18
		g.burst(mate.position+UP,"sparks")
		if other_hp<=0:
			mate.hide()
			Yard.did("down a foe")
			stun(2.0)
		Yard.did("hit")
		return
	if kind==B.LENS and not can_hit() and how in ["arrow","spark","bolt","comet"]:
		stun(4.9)
		g.say("Lamp shattered",0.95)
		Yard.did("weak spot")
		return
	if kind==B.GIANT and knots>0:
		if how=="bomb": return
		g.burst(boot()+UP*0.5,"sparks")
		knots -= 1
		Yard.did("cut")
		if knots==0:
			stun(3.4)
			g.say("Down on one knee")
		return
	if not can_hit():
		g.burst(hit_at,"smoke",0.46)
		return
	var factor = 1.0
	if kind in [B.CRAB,B.OX,B.TOWER,B.DRAKE,B.STONE,B.LENS]:
		Yard.did("weak spot")
		if kind==B.CRAB: Yard.did("backstab")
	elif state in ["hunt","wind","live"] and how!="bomb":
		factor = 0.18 if kind==B.KNIGHT else (0.35 if state=="live" else 0.52)
	elif kind==B.HUNTER and state=="rest":
		factor = 1.27
	if how=="bomb": factor = 1.0
	if kind==B.TOWER: hit_at = position+forward*rad+UP*4.9
	Yard.did("hit")
	if how in ["arrow","bolt","spark"] and vel.length_squared()>1: Yard.did("moving target")
	if how=="heavy": g.shake = 0.195
	g.burst(hit_at,"sparks",1.24 if how=="heavy" else 0.82)
	flashed = 0.105
	if state=="rest": flinch = 0.16
	var barrier = maximum*(phases-phase)/float(phases)
	hp = maxf(barrier,hp-power*factor)
	if hp<=0:
		for c in copies: c.hide()
		enter("fallen",1.0)
		position.y = 0
		g.slain()
	elif hp<=barrier:
		phase += 1
		pattern = 0
		open = 0
		attack = ""
		vel = Vector3.ZERO
		position.y = 0
		if kind==B.GIANT: knots=2
		if kind==B.JELLY or kind==B.PUPPET: summon()
		enter("rise",1.1)
		Yard.did("boss phase")
		g.knock(position,7.5,5)
		g.burst(position+UP*1.5,"magic",2)
		g.shake = 0.29
		g.say(["","", "Second wind","Last stand"][phase],1.02)

func enter(next,t):
	state = next
	span = t
	left = t
	age = 0.0
	exposed = false
	if g.art: g.art.motion()

func step(dt):
	left -= dt
	age += dt
	open -= dt
	flashed -= dt
	flinch -= dt
	other_flash -= dt
	if has_helper(): _partner(dt)
	var d = g.flat(g.h.position-position)
	var way = d.normalized()
	var scale_t = (1.05-0.27*Yard.hard-0.07*(phase-1))
	if state=="rise":
		if left<=0: enter("hunt",0.18)
		return
	if state=="rest":
		if left<=0:
			enter("hunt",0.18+0.2*(1-Yard.hard))
			if kind==B.CRAB: swing_dir *= -1
		return
	if state=="hunt":
		var row = data[5 if phase==1 else 6]
		var next = row[pattern%row.size()]
		var reach = B.MOVES[next][3]
		var pace = speed*(1.0+0.1*(phase-1))
		var goal = way
		if kind in [B.SNAKE,B.WASP,B.MOTH,B.CRAB,B.HUNTER]:
			goal = (way*clampf((d.length()-4)*0.45,-0.6,1.0)+way.cross(UP)*swing_dir*0.94).normalized()
		elif d.length()<rad+1.3:
			goal = Vector3.ZERO
		elif kind in [B.WITCH,B.LENS,B.CHIME,B.MINER] and d.length()<6:
			goal = -way
		if g.blocked(position,g.h.position):
			goal = (goal+way.cross(UP)*swing_dir*1.2).normalized()
		vel = vel.move_toward(goal*pace,dt*14)
		position = g.constrain(position+vel*dt,rad)
		turn(way,dt*(1.48 if kind==B.CRAB else 4.7))
		if age<=dt*1.1 and goal.dot(way)>0.35: Yard.did("chased")
		var orbit = kind in [B.WASP,B.SNAKE,B.MOTH,B.HUNTER]
		if left<=0 and (d.length()<reach+0.21 and (not orbit or age>1.28) or age>2.25):
			attack = next
			move = B.MOVES[attack]
			pattern += 1
			if kind!=B.CRAB: turn(way,PI)
			vel = Vector3.ZERO
			enter("wind",move[0]*scale_t)
			if attack=="mirror": _mirror()
	elif state=="wind":
		if left>span*0.48: turn(way,dt*(0.44 if kind==B.CRAB else 2.5))
		if attack in ["leap","dive"]:
			position.y = pow(age/span,2)*1.25
		if left<=0:
			source = position
			aim = g.flat(g.h.position)
			swallowed = false
			enter("live",move[1])
			_launch()
	elif state=="live":
		_live(dt,d)
		if left<=0 and state=="live":
			position.y = 0
			vel = Vector3.ZERO
			enter("rest",move[2]*(1.06-0.23*Yard.hard-0.06*(phase-1)))

func turn(way,limit):
	if way.length_squared()>0.01:
		rotation.y = rotate_toward(rotation.y,atan2(-way.x,-way.z),limit)
		forward = -basis.z

func _partner(dt):
	var d = g.flat(g.h.position-mate.position)
	other_time -= dt
	if other_time>0.82:
		var go = d.normalized() if d.length()>2.4 else d.normalized().cross(UP)
		mate.position = g.constrain(mate.position+go*dt*(3.65 if kind==B.PUPPET else 2.7),1.0)
		if d.length()>0.1: mate.rotation.y = atan2(-d.x,-d.z)
	elif other_time<=0:
		other_time = 2.45-Yard.hard*0.5
		if d.length()<3.4 and not g.blocked(mate.position,g.h.position):
			g.h.hurt(0.105+0.08*Yard.hard,mate.position,"second blade",4)
			g.burst(mate.position+UP,"sparks")
		else:
			g.fire("shard",mate.position+UP,d.normalized()*7.5,2.8,0.12)

func _mirror():
	var origin = Vector3.BACK.rotated(UP,g.local_time)
	var all = copies+[self]
	for i in 3:
		var m = all[i]
		m.position = g.constrain(origin.rotated(UP,TAU*i/3)*5.25,rad)
		m.show()
		g.burst(m.position+UP,"magic")
		var d = g.flat(g.h.position-m.position)
		if d.length_squared()>0.1: m.rotation.y = atan2(-d.x,-d.z)
	forward = -basis.z

func damage():
	return move[4]*(0.116+0.131*Yard.hard+0.006*g.stage)

func _launch():
	var power = damage()
	match attack:
		"spit","fan","nova","salvo","mirror":
			var n = {"spit":1,"fan":3+2*(phase-1),"nova":10+phase*2,"salvo":5,"mirror":1}[attack]
			for i in n:
				var j = i-(n-1)*0.5
				var dir = forward.rotated(UP,j*0.33 if attack=="fan" else (TAU*i/n if attack=="nova" else 0.0))
				var p = position+UP*(1.0 if attack!="salvo" else 0.52)
				if attack=="salvo": p += forward.cross(UP)*j*1.85
				g.fire("cannon" if attack=="salvo" else "shard",p,dir*(8+Yard.hard*3),2.8,power)
			if attack=="mirror":
				for c in copies:
					if not c.visible: continue
					g.fire("shard",c.position+UP,g.flat(aim-c.position).normalized()*6,3,power)
		"fire","venom","roots","mine":
			var k = {"fire":"ember","venom":"venom","roots":"root","mine":"thorn"}[attack]
			var count = 1 if attack=="fire" else (4 if attack=="mine" else 3)
			for i in count:
				var p = aim+Vector3.RIGHT.rotated(UP,TAU*i/count+pattern)*(0 if i==0 else 2.65)
				p = g.constrain(p,1.5)
				g.fire(k,p,Vector3.ZERO,7 if attack in ["fire","mine"] else 4,power,1.48)
				if attack=="fire": fire_spot = p
		"ice","rain":
			for i in 3+phase:
				var p = aim + (Vector3.ZERO if i==0 else Vector3.RIGHT.rotated(UP,i*2.4)*2.9)
				g.fire("ice" if attack=="ice" else "rock",p+UP*(7.5+2.6*i),Vector3.DOWN*9,2.6,power,1.67)
		"quake","hymn":
			g.fire("wave",position,Vector3.ZERO,2.75,power,0.55)
			if attack=="hymn" and phase>=2:
				g.fire("wave",position,Vector3.ZERO,3.5,power,-4.55)
		"rush":
			vel = forward*(14.0+phase*1.8)
		"leap","dive":
			vel = g.flat(aim-source)/span
	if attack in ["stomp","slam","quake","kick"]:
		g.shake = 0.27
		g.knock(position,8.0,6.3)
		g.burst(position,"dust",2.1)

func _live(dt,d):
	var hero = g.h
	var t = age/span
	var power = damage()
	var hits = false
	match attack:
		"slash","cleave","pinch","kick","thrust","whirl":
			var spin = attack=="whirl"
			vel = forward*(10.8 if attack=="thrust" else (2.15 if spin else 1.2))
			position = g.constrain(position+vel*dt,rad)
			hits = d.length()<move[3] and (spin or d.normalized().dot(forward)>(0.65 if attack=="thrust" else 0.02))
		"rush":
			var p = position+vel*dt
			position = g.constrain(p,rad)
			if d.length()<rad+0.64: hits=true
			if p.distance_to(position)>0.014:
				g.shake = 0.34
				g.burst(position+forward*rad,"dust",2.4)
				g.knock(position,8,5)
				if kind!=B.DRAKE:
					stun(3.45 if kind==B.OX else 1.7)
					Yard.did("lure")
				else:
					left = 0
		"slam","quake","stomp":
			hits = d.length()<move[3] and hero.position.y<0.85
		"leap","dive":
			position = g.constrain(source.lerp(aim,minf(1,t)),rad)
			position.y += sin(minf(t,1)*PI)*(4 if attack=="leap" else 1.5)
			if left<=0:
				g.shake = 0.31
				g.knock(position,8.0,6.0)
				g.burst(position,"dust",2.1)
				hits = d.length()<3.8 and hero.position.y<1.0
				if phase>1: g.fire("wave",g.flat(position),Vector3.ZERO,2.3,power*0.8,0.6)
		"drain":
			if d.length()<7.0:
				hero.wind = maxf(0,hero.wind-1.3*dt)
				hits = hero.wind<=0.03
		"ray":
			var dir = forward.rotated(UP,(t-0.5)*1.65)
			ray_end = position+dir*19
			for p in g.posts:
				if g.dist(p,Geometry3D.get_closest_point_to_segment(p,position,ray_end))<0.7:
					ray_end = position+dir*g.dist(p,position)
			hits = g.dist(hero.position,Geometry3D.get_closest_point_to_segment(g.flat(hero.position),position,ray_end))<0.64 and hero.position.y<1.08
		"pull","gulp":
			if swallowed or d.length()<move[3] and not g.blocked(position,hero.position):
				if hero.roll<=0 and not hero.guard:
					hero.position = g.constrain(hero.position-d.normalized()*dt*5.95,0.42)
					if attack=="gulp" and d.length()<rad+0.6: swallowed=true
				if swallowed and Input.is_action_just_pressed("a"):
					swallowed = false
					hero.position = position+forward*(rad+1.0)
					hero.velocity = forward*6.0+UP*9.2
					hero.safe = 0.75
					hero.stun = 0.23
					stun(1.9)
					return
				if swallowed:
					hero.position = position+UP*1.65+forward*(rad-0.12)
					hero.stun = 0.15
				if left<=0:
					hits = d.length()<4.8
					if swallowed:
						hero.position = position+forward*(rad+0.5)
						swallowed = false
					if attack=="gulp": g.fire("spittle",position+UP,forward*10,2.4,power)
	if hits and not exposed and not g.blocked(position,hero.position):
		hero.hurt(power,position,attack,11.5 if attack in ["kick","rush","gulp"] else 5.8)
		exposed = true
