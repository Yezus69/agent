extends Node3D

const U = Vector3.UP
const Mob = preload("mob.gd")
var g
var idx := 0
var kind := 0
var jobs := []
var done := []
var start := Vector3.ZERO
var yaw := 0.0
var pads := []
var road := []
var spans := []
var poles := []
var trees := []
var cut_path := []
var ramp_used := false
var coins := []
var berries := []
var guards := []
var red := 0
var key
var powder
var cage
var cannon
var target
var button
var prize
var full := false
var unlocked := false
var cut := -1
var cross := -1
var outpost := -1
var goal := -1
var bridge := []
var timer := 0.0
var aim := Vector3.ZERO
var flight := 0.0
var arrive := false
var fastest := 0.0
var rival
var race_time := 0.0
var splits := []
var chief
var level := 0.0
var floor_body
var lift
var lift_at := -1
var rise := 0.0
var high := 0.0
var lift_base := Vector3.ZERO
var used_lift := false
var checkpoint := 0
var beat := 0.0
var side := 1
var width := 0.0
var outer := Vector3.ZERO
var along := Vector3.ZERO
var pipe := Vector3.ZERO
var decor := []
var chimney := []

func first():
	for j in jobs:
		if j not in done: return j
	return -1

func another(t):
	for k in jobs.size():
		var j = jobs[(jobs.find(t)+1+k)%jobs.size()]
		if j not in done: return j
	return t

func label(i):
	return "country%d station%d"%[idx,i]

func tile(p:Vector3,w:float,id:int) -> int:
	var i := pads.size()
	var node = floor_body
	var bottom:float = -7.0
	if id==1 or id==2: bottom=p.y-1.1
	if id==3:
		node=AnimatableBody3D.new()
		node.sync_to_physics=false
		add_child(node)
		node.position = p
		g.block(node,-U*0.52,Vector3(w,1.04,w),Basis.IDENTITY,node)
		lift=node
		lift_base=p
	elif id==1:
		node=StaticBody3D.new()
		add_child(node)
		node.position=p
		g.block(node,-U*0.55,Vector3(w,1.1,w),Basis.IDENTITY,node)
		bridge.append(node)
		node.hide()
		node.collision_layer=0
	else:
		g.block(self,p-U*(p.y-bottom)*0.5,Vector3(w,p.y-bottom,w),Basis.IDENTITY,floor_body)
	pads.append({"p":p,"w":w,"type":id,"node":node,"bottom":bottom})
	Yard.spot(label(i),p,clampf(w*0.36,1.6,3.1))
	return i

func link(a:int,b:int,how:String):
	var pa:Vector3 = pads[a].p
	var pb:Vector3 = pads[b].p
	if how=="walk":
		var f:Vector3 = (pb-pa).slide(U).normalized()
		var l:Vector3 = pa+f*(pads[a].w*0.5-0.04)
		var r:Vector3 = pb-f*(pads[b].w*0.5-0.04)
		var axis := Basis.looking_at(r-l,U)
		var size := Vector3(width,0.36,l.distance_to(r)+0.08)
		var centre := (l+r)/2-axis.y*0.18
		g.block(self,centre,size,axis,floor_body)
		spans.append({"p":centre,"basis":axis,"size":size,"a":a,"b":b})
	if how=="timed":
		Yard.road(label(a),label(b),"walk",func():return timer>0)
	elif how=="shot":
		Yard.road(label(a),label(b),"ride",func():return full,false)
	else:
		Yard.road(label(a),label(b),how)

func prop(p,k,flags={}):
	return g.handle(self,p,k,flags)

func setup(game,r:RandomNumberGenerator,index,type):
	g=game
	idx=index
	kind=type
	level=Yard.hard
	width=r.randf_range(3.9,5.6)-1.65*level
	floor_body=StaticBody3D.new()
	add_child(floor_body)
	start=Vector3(180*(idx+1),0,0)
	side = 1 if r.randi()%2 else -1
	yaw=r.randi_range(0,3)*PI/2
	var axis := Basis(Vector3.UP,yaw)
	var forward := -axis.z
	var across := axis.x*side
	along = forward
	outer = across
	var n := r.randi_range(2,3)
	var back := r.randi_range(2,3)
	var depth := r.randi_range(2,3)
	var z := 2 + int(level*1.35)
	var stride := r.randf_range(8.8,9.9)
	var sections := [[forward,n],[across,z+depth],[-forward,n+back],[-across,depth],[forward,back]]
	var route := []
	for section in sections:
		for _i in section[1]:
			route.append(section[0])
	cut=n
	cross=n+z+depth
	goal=route.size()
	if kind==2: lift_at = cross+2
	var p := start
	road.append(tile(p,8.4,0))
	var d := 0.0
	for i in range(1,goal+1):
		var step:Vector3 = route[i-1]
		var w:float = stride-r.randf_range(0.65,1.35)-level*0.8
		var delta:float = r.randf_range(0.4,0.98)
		var jump:bool = r.randf() < 0.28 + 0.32*level or i==2 or i==goal-2
		if kind==1 and i<4: delta=0.06
		if i==lift_at or i==lift_at+1 and lift_at>0:
			jump=false
			delta=0.0
		if i==goal:
			w=13.4
			jump=false
		var length:float = (pads.back().w+w)*0.5+(r.randf_range(0.85,1.35)+level*1.25 if jump else r.randf_range(1.65,2.55))
		var q:Vector3 = p+step*length+U*delta
		if kind==1 and i==1:
			q+=step*4.6
			jump=true
			var water_step:Vector3 = q-step*(0.5*w+2.18)-U*0.56
			g.block(self,water_step-U,Vector3(4.4,2,4.4),Basis.IDENTITY,floor_body)
			decor.append([water_step,4.4])
		var spot := tile(q,w,3 if i==lift_at else 0)
		road.append(spot)
		if i==lift_at+1 and lift_at>0:
			var top := lift_base+U*high
			Yard.spot(label(90),top,2)
			Yard.road(label(lift_at),label(90),"ride")
			Yard.road(label(90),label(i),"jump")
		else: link(i-1,i,"jump" if jump else "walk")
		if i==lift_at:
			high=5
			q.y+=high
		p=q
		if jump: d+=0.25
		d+=length/(3.8+level*1.65)
		splits.append(d)
		if i<goal and i!=lift_at:
			var next_step:Vector3=route[i]
			var away:Vector3 = (step+next_step).normalized().cross(U)*side
			if i%3==1 and i!=cut and kind not in [2,4]:
				var place:=q+(next_step.cross(U)-next_step)*w*0.34
				trees.append(place)
				climber(place,4.55)
			if i!=cut and i!=cross and i!=goal-1 and i%2==0:
				var pole:Vector3=p+away*minf(w*0.34,2.6)
				climber(pole,5)
				poles.append(pole)
			for j in range(-1,2):
				var c:Vector3 = q + step*1.24*j + U*0.36
				var token:=Node3D.new()
				token.position=c
				add_child(token)
				coins.append(token)
		if i>1 and i<goal-1 and i!=lift_at and (i%4==2 or level>0.45 and i%4==0):
			var mob=Mob.new()
			add_child(mob)
			mob.setup(self,p,step,false)
			guards.append(mob)
	fastest=d
	if kind not in [1,2] and z==2:
		var entry:Vector3=pads[cut+z].p
		var highland:Vector3=pads[goal].p
		var mid:Vector3=entry.lerp(highland,0.5)
		var gap:float=(mid-entry).slide(U).length()
		if maxf(absf(mid.x-highland.x),absf(mid.z-highland.z))>9.9 and gap<11.3 and highland.y-entry.y<8.5 and (mid-start).slide(U).length()>9:
			var ledge=tile(mid,5.8,2)
			var dir:Vector3=(entry-mid).slide(U).normalized()
			var stake:=mid+dir*3.26
			climber(stake-U*5,9)
			poles.append(stake)
			Yard.road(label(goal),label(ledge),"drop",Callable(),false)
			Yard.road(label(ledge),label(cut+z),"drop",Callable(),false)
			Yard.road(label(cut+z),label(ledge),"climb",func():return g.hero.mode=="climb" and g.near(stake,1.2,6),false)
			Yard.road(label(ledge),label(goal),"jump",Callable(),false)
			cut_path=[ledge,entry,highland]
	var a:Vector3=pads[cut].p
	var b:Vector3=pads[cross].p
	var dir := -across
	var prev:=cut
	for k in r.randi_range(2,3):
		var new:Vector3=pads[prev].p+dir*9+U*r.randf_range(-0.65,0.35)
		outpost=tile(new,7.8,0)
		link(prev,outpost,"walk" if k!=1 else "jump")
		prev=outpost
		if k==1: dir=forward if side>0 else -forward
	cage=prop(pads[outpost].p,"Caged cook",{"use":true,"size":Vector3(2,3,2)})
	key=prop(pads[cross+1].p+U*0.28,"Pantry key",{"good":true})
	powder=prop(pads[cross].p+U*0.15,"Powder sack",{"good":true})
	cannon=prop(a+forward*1.6,"Spice cannon",{"use":true,"size":Vector3.ONE*2})
	pipe=a+forward*30+U*5.5
	var port:=tile(pipe,9.2,0)
	link(cut,port,"shot")
	target=tile(pipe+across*9.7+U*1.05,7.5,0)
	link(port,target,"jump")
	prev = cross
	button=prop(b,"Blue switch",{"use":true,"size":Vector3(2.7,0.4,2.7)})
	for k in range(1,6):
		var landing:Vector3 = b+across*7.2*k
		var other:=tile(landing,7.18 if k<5 else 7.0,1 if k<5 else 0)
		link(prev,other,"timed")
		prev=other
	aim=pads[prev].p
	prize=prop(p,"Gold spoon",{"good":true,"size":Vector3(1.4,2.2,1.4)})
	for i in [1,cut,outpost,cut+2,cross,cross+1,goal-3,goal]:
		var perch:Vector3 = pads[i].p
		if i==lift_at: perch=pads[i+1].p
		berries.append(prop(perch+axis.z*r.randf_range(-1.75,1.75)+U*0.25,"Red berry",{"good":true}))
	rival = prop(start,"Dash",{"size":Vector3.ONE*1.7})
	chief=Mob.new()
	add_child(chief)
	chief.setup(self,p,forward,true)
	if kind==1:
		zone(start+outer*17.0-U*5.45,Vector3(153,10.4,153),"water")
	elif kind==3:
		for i in range(2,goal-1,4):
			zone(pads[i].p+U*0.5,Vector3(pads[i].w,1.6,pads[i].w),"ice")
	if kind==4:
		for i in range(3,goal-1,4):
			chimney.append(prop(pads[i].p,"Hot jet",{"hurts":true,"size":Vector3(2.4,2,2.4)}))
	depart()

func climber(p:Vector3,height:float):
	var stick:=StaticBody3D.new()
	add_child(stick)
	stick.position=p
	g.block(stick,U*height*0.5,Vector3(0.42,height,0.42),Basis.IDENTITY,stick)
	stick.add_to_group("climb")
	stick.add_to_group("pole")

func zone(p,size,k):
	var a:=Area3D.new()
	a.collision_layer=16
	a.collision_mask=0
	a.add_to_group("zone")
	a.set_meta("kind",k)
	a.set_meta("top",p.y+0.5*size.y)
	add_child(a)
	g.block(a,p,size,Basis.IDENTITY,a)

func depart():
	for n in [key,powder,button,cage,cannon,prize,rival,chief]+berries: n.hide()
	interrupt()
	for mob in guards: mob.sleeping=true

func begin():
	var t:int=g.task
	checkpoint=0
	if t==2:
		for b in berries: b.show()
	if t==3:
		key.visible=not unlocked
		cage.show()
	if t==4: button.show()
	if t==5:
		cannon.show()
		powder.visible=not full
	if t==6:
		chief.show()
		chief.sleeping=false
	if t in [0,1,4,5]:
		prize.position=(aim if t==4 else pads[target].p if t==5 else pads[goal].p)
		prize.show()
	for mob in guards:
		mob.sleeping=false
	retry()

func interrupt():
	if timer>0: set_bridge(false)
	arrive=false
	flight=0
	chief.reset()
	if lift:
		rise=0
		lift.position=lift_base
		used_lift=false

func retry():
	if g.task==1:
		rival.show()
		race_time=-1.2
		rival.position=start+outer*1.65
		Yard.did("race")
	if g.task==6: chief.reset()
	if lift and checkpoint>=lift_at+1:
		rise=high
		lift.position=lift_base+U*high
		used_lift=true

func set_bridge(on:bool):
	timer=10.0 if on else 0.0
	for tile_ in bridge:
		tile_.visible=on
		tile_.collision_layer=1 if on else 0

func can_leave():
	return flight<=0 and not chief.held

func launch():
	var h=g.hero
	var from:Vector3=cannon.position+U*1.48
	h.put(from,yaw)
	flight=1.88
	h.launch((pipe-from)/flight+U*0.5*h.s.gravity*flight)
	h._no_say=flight
	h._rising=false
	h._peak=pipe.y
	h.safe=flight
	g.sparkle(from)
	Yard.did("shoot")

func step(dt,use):
	var h=g.hero
	beat+=dt
	if lift:
		var on:bool = g.near(lift.position,3.6,0.42) and h.is_on_floor()
		if on and not used_lift:
			used_lift=true
			Yard.did("lift")
			Yard.did("moving platform")
		if used_lift:
			var dy:float=minf(dt*1.65,high-rise)
			rise+=dy
			lift.position=lift_base+U*rise
			if on and dy>0: h.position.y+=dy
			if not on and h.position.y<lift_base.y+0.7 and not g.near(lift_base,4.0):
				used_lift=false
		else:
			rise=maxf(0,rise-dt*2.8)
			lift.position=lift_base+U*rise
	if flight>0:
		flight-=dt
		if flight<0.55: h._peak=pipe.y
		if flight<=0: arrive=true
		return
	for mob in guards:
		mob.advance(dt)
	for n in chimney:
		if is_hot(n) and g.near(n.position,1.32,1.7):
			h.take_hit(0.2,n.position,"Singed",4.8)
	if h.mode=="dead": return
	if g.frames%3==0:
		for c in coins:
			if c.visible and g.near(c.position,0.77,1.5):
				c.hide()
				g.coins+=1
				Yard.treat("Honey coin")
				if Yard.health<1: h.heal(0.05,"Honey")
				if g.art: g.Marks.burst(self,c.position+U*0.38,"stars",0.38)
	if cut_path and not ramp_used and g.near(pads[cut_path[0]].p,3.12,0.38) and h.is_on_floor():
		Yard.did("short cut")
		ramp_used=true
	if h.is_on_floor() and g.task!=1:
		for i in range(checkpoint+1,goal+1):
			if i==lift_at: continue
			if g.near(pads[i].p,2.8,0.25):
				if i>checkpoint and (i%3==0 or i==cross or i==cut or i==lift_at+1 or i==goal):
					g.check(pads[i].p-(along*4.4 if i==goal else Vector3.ZERO),h.face)
					checkpoint=i
					Yard.did("checkpoint")
				break
	match g.task:
		0,1:
			if g.task==1: race(dt)
			if g.near(prize.position,1.57,2.3):
				if g.task==1: Yard.did("outplay")
				g.win_deed()
		2:
			for b in berries:
				if g.near(b.position,1.24,1.95):
					b.hide()
					g.sparkle(b.position,Color.ORANGE_RED)
					berries.erase(b)
					red+=1
					g.portion(red*0.115,"Red berry %d"%red)
					Yard.did("take")
					if red==8: g.win_deed()
					break
		3:
			if not unlocked and g.near(key.position,1.4,2.2):
				unlocked=true
				key.hide()
				g.portion(0.38,"Cage key")
				g.sparkle(key.position)
				g.say("Key! Back to the cage")
			if g.near(cage.position,2.4):
				g.explain="X  Open" if unlocked else "Locked!"
				if unlocked and use:
					Yard.did("helped")
					Yard.did("unlock")
					Yard.did("come back with it")
					g.win_deed()
		4:
			if timer>0:
				timer-=dt
				if timer<=0: set_bridge(false)
			if g.near(button.position,1.62,0.6) and timer<0.15:
				set_bridge(true)
				g.portion(0.42,"Blue bridge")
				Yard.did("timed switch")
				g.sparkle(button.position)
			if timer>0 and g.near(aim,1.72,2.35):
				Yard.did("in time")
				g.win_deed()
		5:
			if not full and g.near(powder.position,1.55,2.35):
				powder.hide()
				full=true
				g.portion(0.35,"Spice powder")
				g.sparkle(powder.position)
				g.say("Cannon ready!")
			if g.near(cannon.position,2.48):
				g.explain="X  Fire!" if full else "Needs powder"
				if full and use:
					launch()
					g.portion(0.58,"Fire the spice cannon")
					Yard.did("come back with it")
			if g.near(prize.position,1.6,2.35): g.win_deed()
		6:
			chief.advance(dt)

func race(dt):
	race_time+=dt
	var prev:=0.0
	for i in goal:
		if race_time>splits[i]:
			prev=splits[i]
			continue
		var fr:float=clampf((race_time-prev)/(splits[i]-prev),0,1)
		var a:Vector3=pads[i].p
		var b:Vector3=pads[i+1].p
		var v:=b-a
		rival.position=a.lerp(b,fr)+U*sin(fr*PI)*(4.5 if i==lift_at else 1.5)+v.slide(U).normalized().cross(U)*0.96
		rival.rotation.y=atan2(-v.x,-v.z)
		return
	g.say("Dash won! Race again",2)
	g.warp(start,yaw)
	retry()

func is_hot(n):
	return fmod(beat+n.position.z+120.0,3.8-level)>1.95-0.5*level

func objective() -> String:
	match g.task:
		1: return "Dash   %.1f"%maxf(0,fastest-race_time)
		2: return "Red berries   %d / 8"%red
		3: if unlocked: return "Open the cage  X"
		4: if timer>0: return "Bridge   %.1f"%timer
		5: if full: return "Reach the spoon" if arrive else "Fire the cannon  X"
		6: if chief.held: return "Circle stick   B throw!"
	return g.NEXT[g.task]

func wants() -> Array:
	match g.task:
		2: return g.need("Red berry %d"%(red+1),berries[0])
		3:
			if not unlocked: return g.need("Key",key)
			return g.need("Cage",cage,1.4,"x" if g.near(cage.position,2.35) else "")
		4:
			if timer<=0: return g.need("Switch",button)
		5:
			if not full: return g.need("Powder",powder)
			if not arrive and flight<=0: return g.need("Fire",cannon,1.0,"x" if g.near(cannon.position,2.4) else "")
		6: return chief.wants()
	return g.need("Gold spoon",prize,1)

