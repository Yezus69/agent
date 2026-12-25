extends Node3D
const U=Vector3.UP
const Titles=["The Toll","The Scales","The Nest","Bronze Sky","Contrary Wind","High Water","The Eye","The Labyrinth","The Crossing"]
const Marks=preload("res://kit/marks.gd")
var g
var kind:int
var title:String
var side:float
var entry:Vector3
var index:int
var solved := false
var taken := false
var active := false
var gate
var opening := 0.0
var seal
var token
var target:Vector3
var mover
var hinge := 0.0
var omega := 0.0
var timer := 0.0
var level := 0.0
var water
var grip := false
var frozen := 0.0
var charge := 0.0
var board
var ball_start:Vector3
var goal
var shaft
var tilt := Vector2.ZERO
var center := Vector3.ZERO
var mirror_ray := Vector3.ZERO
var tray_step := 0
var halo
var lintel
var elevated := false

func point(x:float,z:float,y:=0.0)->Vector3:
	return to_global(Vector3(x,y,z))

func part(p:Vector3,s:Vector3,m:="stone"):
	return g.block(self,p,s,m)

func setup(game,r,k,j):
	g=game
	kind=k
	title=Titles[k]
	index=j
	side = 1 if r.randf()>0.5 else -1
	elevated = kind in [1,4,5,6]
	entry = point(0,8.25)
	Yard.spot(title,entry,2)
	var lip = 0.7 if kind in [2,3,8] else -5.5
	part(Vector3(0,-0.5,(10+lip)/2),Vector3(14,1,10-lip),"tile")
	if lip>0:
		part(Vector3(0,-1.98,(10+lip)/2),Vector3(14,2.96,10-lip),"stone")
	var ramp=part(Vector3(0,-0.4,10.88),Vector3(9,0.5,2.0),"tile")
	ramp.rotation.x=0.16
	for x in [-7.15,7.15]:
		part(Vector3(x,0.32,0.0),Vector3(0.44,1.45,20),"trim")
	if lip>0:
		part(Vector3(0,-2.32,-2.38),Vector3(14,0.6,6.2))
		water = g.art.water(self,Vector3(0,-1.52,-2.38),Vector2(14,6.2))
		if kind!=8:
			for x in [-5.8,5.8]:
				part(Vector3(x,-0.25,-2.4),Vector3(2.4,0.5,6.4),"tile")
	if elevated:
		part(Vector3(0,-0.66,-4.25),Vector3(14,0.6,2.5),"tile")
		water = g.art.water(self,Vector3(0,0.08,-4.1),Vector2(14,2.8))
	var h=2.45 if elevated else 0.0
	part(Vector3(0,h-1.5,-7.75),Vector3(14,3,4.5),"tile")
	for x in [-4.66,4.66]:
		part(Vector3(x,h+0.94,-5.76),Vector3(4.7,2.35,0.54),"trim")
	gate = part(Vector3(0,h+1.74,-5.77),Vector3(4.7,3.62,0.36),"door")
	g.thing(gate,Vector3(0,-1.75,0),"seal gate",Vector3(4.6,3.5,0.4))
	seal = g.thing(self,Vector3(0,h,-8),title+" seal",Vector3(1,2,1),"good")
	goal = Vector3(side*3.6,0,0.05)
	match kind:
		0,1:
			goal=Vector3(side*r.randf_range(2.4,3.45),0,1.1)
			spawn(Vector3(-side*r.randf_range(2,4),0.64,5.2),false)
			if kind==1:
				mover = part(Vector3(0,0.44,1.1),Vector3(9,0.31,2.9),"beam")
				mover.rotation.z=side*0.085
				hinge=0.085
			else: mover=part(goal+U*0.025,Vector3(3.4,0.14,3.4),"plate")
		2,3:
			goal = Vector3(side*r.randf_range(1.5,3.2),1.12 if kind==2 else 2.25,-4.1)
			spawn(Vector3(-side*2,0.56,5.1))
			if kind==2:
				part(goal-U*0.39,Vector3(3,0.33,2.6),"plate")
				for n in 12:
					var a=n*TAU/12
					var wall = part(goal+Vector3(1.41*sin(a),0.08,1.41*cos(a)),Vector3(0.81,0.68,0.16),"rim")
					wall.rotation.y=a
			else:
				mover=g.thing(self,goal-U*1.5,"gong",Vector3(3.55,3.55,0.42))
		4,5,6:
			center = Vector3(0 if k!=5 else -side*3.5,2.42,0.42)
			mover = g.thing(self,center,"mirror" if k==6 else "sail wheel",Vector3(4.4,4.4,0.6))
			if k==6:
				goal=Vector3(side*5.6,2.42,2.2)
				hinge=r.randf_range(-0.15,0.17)
				omega=0
			else: omega=0.85*side
			if k==5:
				goal=Vector3(side*3.4,3.6,0.9)
				spawn(Vector3(side*3.4,0.65,0.9),false)
				for off in [Vector3(0,0,1.62),Vector3(0,0,-1.62),Vector3(1.62,0,0),Vector3(-1.62,0,0)]:
					part(Vector3(goal.x,0.83,goal.z)+off,Vector3(3.5 if off.z else 0.24,1.8,3.5 if off.x else 0.24),"trim")
				water = g.art.water(self,Vector3(goal.x,0.16,goal.z),Vector2(3.16,3.16))
		7:
			board=part(Vector3(0,0.76,2),Vector3(10,0.28,8),"tray")
			for i in [-1,1]:
				g.block(board,Vector3(5*i,0.45,0),Vector3(0.24,0.7,8.2),"rim")
				g.block(board,Vector3(0,0.45,4*i),Vector3(10,0.7,0.24),"rim")
			g.block(board,Vector3(-side*1.6,0.45,0),Vector3(6.8,0.71,0.32),"rim")
			spawn(Vector3(-side*2.9,1.47,4))
			goal=Vector3(-side*3.4,1.4,-0.42)
		8:
			mover=part(Vector3(0,-0.21,-2.4),Vector3(3.35,0.4,7.1),"beam")
			omega=side*(0.8+g.hard*0.4)
			hinge=r.randf_range(0.7,2.4)
			mover.rotation.y=hinge
	target=point(goal.x,goal.z,goal.y)
	if k!=8: g.thing(self,goal,"resonator",Vector3(1.6,1.5,1.6))
	g.art.court(self)
	Yard.spot(title+" bell",seal.global_position,1.45)
	Yard.spot(title+" lip",point(0,1.45),1.85)
	Yard.road(title,title+" lip")
	Yard.spot(title+" arch",point(0,-4.95),1.36)
	Yard.road(title+" arch",title+" bell","jump" if elevated else "walk",func():return solved)
	Yard.road(title+" lip",title+" arch","jump" if kind in [2,3,8] else "walk")

func spawn(at:Vector3,sphere:=true):
	ball_start=at
	token=RigidBody3D.new()
	add_child(token)
	token.position=at
	token.mass=1.8 if sphere else 3.2
	token.collision_layer=8
	token.collision_mask=1|8
	token.continuous_cd=true
	token.linear_damp=0.16
	token.angular_damp=0.6
	var s
	if sphere:
		s=SphereShape3D.new()
		s.radius=0.49
	else:
		s=BoxShape3D.new()
		s.size=Vector3.ONE*1.16
	g.shape(token,s,Vector3.ZERO)
	if kind==7:
		g.thing(token,Vector3.ZERO,"clay marble")
		g.art.marble(token)
		return
	g.thing(token,Vector3.ZERO,"iron sun" if sphere else "loadstone")
	g.art.core(token,sphere)
	g.hand.add(token,self)

func inside()->bool:
	var p=to_local(g.body.position)
	return absf(p.x)<7.85 and absf(p.z)<10.6 and p.y>-3

func wet()->bool:
	var p=to_local(g.body.position)
	if elevated: return p.z<-2.78 and p.z>-5.52 and p.y<0.21
	if kind in [2,3,8]:return p.z<0.7 and p.z>-5.55 and p.y< -1.32
	return false

func open():
	if solved:return
	solved=true
	Yard.did("riddle")
	g.chimes.play("sun",0.54 if kind==3 else 1.0)
	Yard.did("open")
	Yard.gain(0.11,title+" sounded")
	Marks.burst(self,target,"magic",2.0)
	g.shake=0.25

func gust():
	if kind in [4,5,6]:
		var dx=to_local(g.body.position).x-center.x
		var impulse=clampf(dx,-2.35,2.35)*(0.41 if kind==6 else -1.45)
		if frozen>0: charge+=impulse
		else: omega+=impulse
		Yard.did("turn knob" if kind==6 else "wind")
		Marks.burst(self,mover.global_position,"sparks")

func stop_time():
	frozen=3.4-g.hard*0.6
	Yard.did("tool on obstacle")

func aligned()->bool:
	return absf(sin(hinge))<0.33

func p_z():
	return to_local(g.body.position).z

func step(dt:float):
	if solved:
		if opening<1 and (kind!=0 or timer>0 or taken or p_z()<= -5.1):
			opening=minf(1.0,opening+dt*1.65)
			gate.position.y=(2.45 if elevated else 0.0)+1.74-opening*3.7
		if not taken and g.body.position.distance_to(seal.global_position)<1.55 and g.dead<=0: g.collect(self)
		if kind==7:
			board.rotation=board.rotation.move_toward(Vector3.ZERO,dt*0.4)
			board.position.y=move_toward(board.position.y,-0.13,dt*1.2)
		if kind!=0:return
	var p=to_local(g.body.position)
	if token:
		var v:Vector3=token.position
		if v.y < -1 or absf(v.z)>11 or absf(v.x)>7.65 or kind==5 and g.flat(v,goal)>1.68 and token!=g.hand.held:
			if token==g.hand.held:g.hand.drop()
			token.linear_velocity=Vector3.ZERO
			token.angular_velocity=Vector3.ZERO
			token.position=ball_start
			token.rotation=Vector3.ZERO
			Marks.burst(self,token.global_position,"magic")
	if p.length()>20 and not active and kind not in [4,5,6,8]: return
	active=p.length()<20
	if frozen>0:
		frozen-=dt
		if frozen<=0:
			omega+=charge
			charge=0
	match kind:
		0,1:
			var w:Vector3=token.position
			var onplate=g.flat(w,goal)<1.65 and w.y<0.98 and g.hand.held!=token
			if kind==1:
				var load = -w.x*side if w.y<1.29+side*w.x*hinge and absf(w.z-1.1)<1.68 else 0.0
				if absf(p.z-1.1)<1.52 and p.y<1.12:load-=0.45*p.x*side
				omega+=(load+0.56-6*omega)*dt
				hinge=clampf(hinge+omega*dt,-0.096,0.096)
				mover.rotation.z=side*hinge
				onplate=hinge< -0.074
			if onplate:
				timer+=dt
				if timer>0.22:
					if not solved:Yard.did("weigh down")
					open()
			else:timer=0
			if kind==0:
				mover.position.y=0.025-minf(timer*0.3,0.075)
				if solved and not onplate and not taken and p.z>-5.1:
					opening=maxf(0,opening-3*dt)
					gate.position.y=1.74-opening*3.7
		2:
			if g.flat(token.position,goal)<1.09 and token.position.y<1.72 and token.position.y>0.81 and token!=g.hand.held:
				timer+=dt
				if timer>0.22: open()
			else:timer=0
		3:
			var v:Vector3=token.position-goal
			if Vector2(v.x,v.y).length()<1.95 and absf(v.z)<0.59 and local_v().z< -11.5:
				token.linear_velocity=global_basis*Vector3(0,4,5)
				Yard.did("heavy strike")
				open()
		4,5,6,8:
			if frozen<=0:
				if kind==6: omega=move_toward(omega,0.0,0.39*dt)
				elif kind!=8: omega=move_toward(omega,0.9*side,1.15*dt)
				omega=clampf(omega,-5,5)
				hinge+=omega*dt
			if kind==8:
				mover.rotation.y=hinge
				if p.z< -4.5 and p.z> -5.64 and absf(p.x)<2.4 and p.y>=-0.4 and p.y<1.6:
					Yard.did("narrow way")
					open()
			elif kind==6:
				mover.rotation.y=hinge
				var ray=Vector3.FORWARD.bounce(mover.basis.z)
				mirror_ray=center+ray*7.6
				if ray.dot(center.direction_to(goal))>0.974+0.018*g.hard:
					timer+=dt
					if timer>0.28:
						Yard.did("light")
						open()
				else:timer=maxf(0,timer-dt*0.55)
			else:
				mover.rotation.z=hinge
				if frozen<=0:level=maxf(0.0,level-omega*side*dt)
				if kind==4 and level>=4.8+g.hard*2:open()
				if kind==5:
					water.position.y=0.16+clampf(level*0.45,0,3.25)
					if g.flat(token.position,goal)<1.6:
						var sub=water.position.y-token.position.y+0.48
						if sub>0:
							token.apply_central_force(U*token.mass*(minf(52,sub*50)-7*token.linear_velocity.y))
							if token.position.y>3.0:
								Yard.did("float")
								Yard.did("raise water")
								open()
		7:
			if frozen<=0:
				var load=Vector2(p.x,p.z-2).limit_length(4) if absf(p.x)<5.5 and absf(p.z-2)<4.5 and p.y<2.0 else Vector2.ZERO
				if not inside():grip=false
				if grip:
					var stick=Input.get_vector("left","right","forward","back")
					load=stick.rotated(rotation.y-g.yaw)*4.3
				tilt=tilt.move_toward(load*0.036,dt*0.36)
				board.rotation=Vector3(tilt.y,0,-tilt.x)
				if tilt.length_squared()>0.0001 and token.sleeping:token.sleeping=false
			var relative:Vector3=board.to_local(token.global_position)
			if absf(relative.x)>5.3 or absf(relative.z)>4.4:
				token.linear_velocity=Vector3.ZERO
				token.position=ball_start
			if relative.x*side>2.78:tray_step=1
			if relative.z< -1.55:tray_step=2
			if relative.z>0.7 and relative.x*side<1.8:tray_step=0
			if g.flat(token.position,goal)<1.33 and relative.y<0.98 and relative.z< -1.09:
				Yard.did("roll a ball")
				open()

func local_v()->Vector3:
	return global_basis.inverse()*token.linear_velocity

func aim(what:String,at:Vector3,press:="",left:=-1.0):
	var w={"what":title+" "+what,"at":at,"press":press,"verb":"use" if press else "go","radius":0.3}
	if left>=0:w.far=func():return left
	return w

func want():
	var p=to_local(g.body.position)
	if solved:
		if kind==0 and timer<=0 and p.z> -5.1:
			return aim("reload",target if g.hand.held else token.global_position,"x" if (g.hand.held and g.flat(token.global_position,target)<1.16 or not g.hand.held and g.flat(g.body.position,token.global_position)<5.3) else "")
		if elevated and p.y<1.65 and p.z> -5.5:
			return aim("spring",point(0,-4.55),"y" if wet() and p.z< -3.5 else "")
		if kind in [2,3] and p.z>-4.9:
			var lane= -side*5.8
			if p.z>0.25 and absf(p.x-lane)>1.1:return aim("bank",point(lane,1.6))
			return aim("causeway",point(lane,-4.98))
		return aim("seal",seal.global_position)
	match kind:
		0,1,2,3:
			var pos:Vector3=token.global_position
			if kind==3 and g.hand.still==token:
				return aim("charge",pos,"b",maxf(0,20-g.hand.stored.length()))
			if g.hand.held!=token:
				if kind<2 and g.flat(pos,target)<1.5 and token.position.y<2.4:
					return aim("settle",point(0,-2))
				if kind>=2 and local_v().z< -3.8:return aim("strike",target)
				return aim("lift",pos,"x" if g.body.position.distance_to(pos)<5.3 else "")
			if kind<2:
				var d=g.flat(pos,target)
				return aim("load",target,"x" if d<1.16 else "",d+0.24*g.flat(g.body.position,target))
			var dock=point(goal.x,2.1)
			return aim("cast",dock,("b" if kind==2 else "zr") if g.flat(dock,g.body.position)<1.65 else "")
		4,5,6:
			var at=point(center.x+side*2,3.45)
			var press=""
			var left=g.flat(g.body.position,at)
			if left<1.7:
				if kind==6:
					var diff=wrapf((atan2(goal.x,goal.z-center.z)*0.5-hinge)*side,0,PI)
					if diff<0.084 or diff>PI-0.09: press="zr" if frozen<=0 else ""
					elif omega*side<0.3 and (diff>0.32 or absf(omega)<0.05):press="b"
				else:press="b"
			return aim("sail",at,press)
		7:
			var x=side*(3.8 if tray_step<2 else -3.65)
			var z=4.25 if tray_step==0 else -0.81
			var at=point(x,z,1.0)
			var focus=g.flat(at,token.global_position)
			return aim("tilt"+str(tray_step),at,"a" if p.y<0.3 and not grip else "",focus*1.7+0.5*g.flat(g.body.position,at))
		8:
			if p.y< -1.2:return aim("ice",point(0,-4.1),"y" if p.z< -2.8 else "")
			if frozen>0 and aligned() or p.z<0.75:return aim("cross",point(0,-5.01))
			return aim("wait",point(0,1.85),"zr" if aligned() and p.z<4 else "")
	return aim("enter",entry)
