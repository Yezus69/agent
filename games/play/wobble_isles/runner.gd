extends Node3D

const G := 27.0
var velocity := Vector3.ZERO
var floor_at
var grace := 0.0
var buffered := 0.0
var combo := 0
var landed := 5.0
var skid := 0.0
var slam := false
var slide := 0.0
var flash := 0.0
var swing := 0.0
var recoil := 0.0
var leap := 0.0
var turn := 0.0
var wall := Vector3.ZERO
var wall_for := 0.0
var launch := 0.0
var riding := false
var carrying := false
var cannon := false
var grip := ""
var grip_deck
var reach := 0.0
var cool := 0.0
var old := Vector3.ZERO
var under := -1000.0
var home
var view := Camera3D.new()
var yaw := 0.0
var pitch := 0.48
var lift := 0.0
var tremor := 0.0
var art
var move := 0.0
var stand := 0.0
var bounce := 0.0
var clonk := 0.0

func is_on_floor()->bool:
	return floor_at!=null

func put(at: Vector3, p, angle:=0.0):
	position=at
	velocity=Vector3.ZERO
	floor_at=p
	yaw=angle
	rotation.y=angle
	pitch=0.33 if home.isle.level else 0.26
	lift=position.y
	grip=""
	cannon=false
	launch=0
	slide=0
	slam=false
	recoil=0
	swing=0
	buffered=0
	grace=0
	wall_for=0
	combo=0
	landed=5
	riding=false
	under=at.y
	old=position
	camera(0.0)

func hurt(cause: String, push: Vector3):
	if flash>0 or cannon or launch>0: return
	Yard.hurt(0.25,cause)
	Yard.did("knocked back")
	tremor=0.26
	flash=1.85
	recoil=0.21
	velocity=push+Vector3.UP*6.0
	floor_at=null
	slam=false
	grip=""
	riding=false
	home.effect("hit",position+Vector3.UP)

func camera(dt: float):
	var look:=Input.get_vector("look_left","look_right","look_up","look_down")
	yaw-=look.x*dt*(1.55 if cannon else 3.7)
	pitch=clampf(pitch+look.y*dt*2.25,0.255,1.12)
	if look.y==0 and pitch<0.31 and not cannon: pitch=move_toward(pitch,0.31,dt*0.28)
	tremor=maxf(0,tremor-dt)
	var dir:=Vector3.BACK.rotated(Vector3.UP,yaw)
	var length:=7.1 if not home.isle.level else 6.85
	if floor_at and floor_at.kind=="flume": length=8.35
	if launch>0: length=9.4
	lift=lerpf(lift,position.y,1.0-exp(-dt*(15.0 if floor_at else 8.0)))
	var focus:=Vector3(position.x,lift+(1.37 if home.isle.level else 1.76),position.z)
	var aim:=pitch if home.isle.level else maxf(0.17,pitch-0.12)
	if cannon:
		length=4.35
		aim=0.06+(pitch-0.26)*0.66
	if launch>0: aim=maxf(aim,0.51)
	if not home.isle.level and position.z<0:
		if dir.z<0: length=minf(length,maxf(2.6,(-7.4-position.z)/dir.z))
	view.position=focus+dir*(length*cos(aim))+Vector3.UP*(sin(aim)*length)
	if not cannon:
		for p in home.isle.ground:
			if p.position.distance_squared_to(view.position)>240: continue
			var h: float=p.height(view.position)
			if h>view.position.y-0.65 and h<view.position.y+4.2:
				view.position.y=h+0.68
	if tremor>0:
		view.position+=Vector3(sin(tremor*100),cos(tremor*83),0)*tremor*0.45
	view.look_at(focus,Vector3.UP)

func tick(dt:float,s):
	var analog := Input.get_vector("left","right","forward","back")
	var wish := Vector3(analog.x,0,analog.y).rotated(Vector3.UP,yaw)
	var crouch:=Input.is_action_pressed("zl")
	var a:=Input.is_action_just_pressed("a")
	var b:=Input.is_action_just_pressed("b")
	var x:=Input.is_action_pressed("x")
	stand+=dt
	flash-=dt
	recoil-=dt
	swing-=dt
	cool-=dt
	launch-=dt
	slide-=dt
	skid-=dt
	wall_for-=dt
	buffered-=dt
	grace-=dt
	landed+=dt
	clonk-=dt
	old=position
	if cannon:
		if a: shoot(s)
		elif b: put(s.perch.rest,s.perch)
		return
	if grip:
		grasp(dt,s,wish,x)
		return
	if a: buffered=0.18
	if b and swing< -0.14 and recoil<=0:
		swing=0.34
		home.effect("swat",position+Vector3.UP)
	if floor_at:
		grace=0.145
		if floor_at.kind in ["lift","drum","tilt","bridge"] and landed<dt*1.1:
			Yard.did("moving platform" if floor_at.kind!="bridge" else "narrow way")
			if floor_at.kind=="lift": Yard.did("lift")
		if floor_at.kind=="wind" and landed<dt*1.1: Yard.did("wind")
	var v:=Vector3(velocity.x,0,velocity.z)
	var fast:=v.length()
	var speed:=7.65 if not carrying else 6.92
	var sand: bool=floor_at and floor_at.kind=="sand" and not riding
	var run: bool=floor_at and floor_at.kind=="flume"
	if sand: speed=4.65
	if riding: speed=12.4
	if run: speed=12.6
	if wish.length_squared()>0.04 and recoil<=0:
		rotation.y=lerp_angle(rotation.y,atan2(-wish.x,-wish.z),1.0-exp(-dt*16))
	if floor_at and Input.is_action_just_pressed("zl") and fast>3.5 and not run:
		slide=0.68
		v=v.normalized()*11.8
		Yard.did("slide")
	if buffered>0.0 and recoil<=0 and launch<=0:
		if sand: floor_at.weight=0
		if grace>0:
			combo=mini(combo+1,3) if landed<0.46 and fast>2.35 else 1
			velocity.y=[0,11.6,13.35,15.0][combo]
			turn=0
			if crouch:
				if fast>3.65:
					v=v.normalized()*13.15
					velocity.y=10.4
					slide=0.84
					Yard.did("long jump")
				else:
					velocity.y=15.45
					turn=-1
					Yard.did("high jump")
			elif combo>1:
				Yard.did("double jump" if combo==2 else "triple jump")
				if combo==3: turn=1
			leap=stand
			buffered=0
			floor_at=null
			grace=0
			home.effect("jump",position)
		elif wall_for>0.0:
			velocity.y=12.5
			v=wall*9
			recoil=0.16
			turn=-1
			leap=stand
			buffered=0
			wall_for=0
			Yard.did("wall kick")
			home.effect("jump",position)
	if not floor_at and grace<=0.0 and Input.is_action_just_pressed("zl") and launch<=0 and not a:
		slam=true
		velocity.y=-21.5
		v*=0.25
		slide=0
	if recoil<=0 and launch<=0:
		if floor_at and fast>5.9 and wish.dot(v)<-3.8 and skid<=0:
			skid=0.18
			Yard.did("skid")
			home.effect("jump",position)
		var accel:=35.5 if floor_at else 19.0
		if wish.is_zero_approx(): accel=42.0 if floor_at else 10.0
		if riding: accel=21.0
		if skid>0: accel=21
		if slide>0: accel=6.5
		if floor_at and floor_at.kind=="tilt":
			v-=Vector3(floor_at.tilt.x,0,floor_at.tilt.y)*dt*32.0
			accel=17.5
		if slam: accel=2.0
		if run:
			if old.z>s.crown.rest.z-18 and not riding: v.z=minf(v.z,-6)
			v.x=move_toward(v.x,wish.x*14.0,dt*39)
			v.z=move_toward(v.z,-10.0+wish.z*4.2,dt*13)
		else:
			v=v.move_toward(wish*speed,accel*dt)
	velocity.x=v.x
	velocity.z=v.z
	move+=v.length()*dt
	if floor_at and floor_at.kind in ["wind","sand"]:
		if not sand:
			if not riding: position+=floor_at.breeze*dt*(1.15+0.5*sin(s.time*2))
		else:
			position+=floor_at.breeze*dt
			floor_at.weight+=dt
			if floor_at.weight>2.8:
				hurt("sunk in silt",floor_at.breeze)
				floor_at.weight=0
	velocity.y-=G*dt
	position+=velocity*dt
	if not s.level:
		if position.y<1.1 and position.z> -3.6:
			var ring:=Vector2(position.x,position.z).limit_length(11.04)
			position.x=ring.x
			position.z=ring.y
		position.x=clampf(position.x,-10.0,10.0)
		position.z=maxf(position.z,-5.85)
		for i in 3:
			var gate:Vector3=home.portals[i].position
			if i==1:
				var diff:=Vector2(position.x-gate.x,position.z-gate.z)
				if diff.length()<1.86 and position.y<3.2:
					var out:=diff.normalized()*1.86
					position.x=gate.x+out.x
					position.z=gate.z+out.y
			elif absf(position.x-gate.x)<(2.5 if not i else 1.87):
				position.z=maxf(position.z,gate.z+1.04)
	if s.level and launch<=0:
		for p in s.trees_at:
			avoid(p,0.49,2.5)
		avoid(s.mother.position,1.32,2.08)
		if s.chick.visible: avoid(s.chick.position,0.93,1.22)
		avoid(s.gun.position,1.33,2.3)
		if s.shell and not riding: avoid(s.shell.position,1.04,0.52)
	if s.level and s.lid.visible:
		var away: Vector3=position-s.cage.rest
		if away.y<1.94 and away.y> -0.5 and Vector2(away.x,away.z).length()<2.08 and old.y<s.cage.rest.y+1.9:
			var normal:=Vector3(away.x,0,away.z).normalized()
			position=s.cage.rest+normal*2.08+Vector3.UP*away.y
			wall=normal
			wall_for=0.17
	find_floor(s)
	if x and cool<=0 and not floor_at and not carrying and s.level and not slam:
		if position.distance_to(s.bird.position-Vector3.UP*1.5)<2.6:
			floor_at=null
			grip="bird"
			reach=0.0
			Yard.did("ride")
		for p in s.ground:
			if p.linked:
				var line:=Geometry3D.get_closest_point_to_segment(position,p.rest,p.linked.rest)
				if Vector2(line.x-position.x,line.z-position.z).length()<1.9 and position.y-line.y>0.55 and position.y-line.y<2.38:
					grip="net"
					grip_deck=p
					Yard.did("climb")
	

func avoid(at:Vector3,radius:float,tall:float):
	if position.y>at.y+tall or position.y<at.y-1.6: return
	var delta:=Vector3(position.x-at.x,0,position.z-at.z)
	if delta.length_squared()<radius*radius:
		position+=delta.normalized()*(radius-delta.length())

func find_floor(s):
	var best:= -1000.0
	var next=null
	under=-1000
	for p in s.ground:
		var d:Vector3=position-p.position
		if absf(d.x)>p.radius+8.0 or absf(d.z)>p.radius+6.0: continue
		var h:float=p.height(position)
		if h< -900: continue
		if h>position.y+0.38 and h>old.y+0.27:
			if not p.kind in ["flume","bridge"] and h<position.y+3.65:
				var n:=Vector3(d.x,0,d.z).normalized()
				if not n.is_zero_approx():
					position=p.position+n*(p.radius+0.16)+Vector3.UP*d.y
					wall=n
					wall_for=0.16
					if velocity.dot(n)<0: velocity=velocity.slide(n)
			continue
		if h>under: under=h
		if h>best and velocity.y<=0 and position.y<=h+(0.25 if floor_at else 0.0):
			next=p
			best=h
	if s.level and s.lid.visible:
		var u: Vector3=position-s.cage.rest
		if Vector2(u.x,u.z).length()<2.1 and old.y>=s.cage.rest.y+1.91:
			under=s.cage.rest.y+2.0
			if velocity.y<=0 and position.y<=under:
				next=s.cage
				best=under
				if slam:
					Yard.did("break")
					s.lid.hide()
					home.earn("Cage")
					best=s.cage.rest.y
	if next:
		position.y=best
		velocity.y=0
		if floor_at!=next:
			landed=0
			if next.kind=="flume" and (not floor_at or floor_at.kind!="flume"): Yard.did("slide")
			if slam:
				Yard.did("hard landing")
				clonk=0.23
				home.effect("slam",position)
				tremor=0.2
			slam=false
			turn=0
	floor_at=next

func shoot(s):
	cannon=false
	var range_m:=Vector2(position.x,position.z).length()
	var duration:=2.12
	var h:=position.y
	var power:=range_m/duration
	velocity=Vector3.FORWARD.rotated(Vector3.UP,yaw)*power
	velocity.y=0.5*G*duration-h/duration+(0.47-pitch)*9
	launch=1.78
	floor_at=null
	Yard.did("shoot")
	home.effect("slam",position)

func grasp(dt:float,s,wish:Vector3,x:bool):
	if not x or Input.is_action_just_pressed("a"):
		cool=0.55
		grip=""
		velocity=wish*6+Vector3.UP*(7.0 if x else 0.0)
		return
	if grip=="bird":
		under=-1000
		reach+=dt
		s.bird.position+=dt*(wish*10+Vector3.UP*(3.75 if reach<5.0 else -2.5))
		position=s.bird.position-Vector3.UP*1.36
		if reach>=6:
			grip=""
			cool=1.0
	else:
		var p=grip_deck
		var dest:Vector3=position+wish*dt*4.85
		var line:=Geometry3D.get_closest_point_to_segment(dest,p.rest,p.linked.rest)
		position=line+Vector3.UP*1.26
		move+=position.distance_to(old)
	velocity=(position-old)/dt

