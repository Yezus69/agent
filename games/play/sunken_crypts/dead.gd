extends CharacterBody3D

const VITAL = {
	"Widow":[0.62,0.51,2.0,3.3,["bite","rush"]],
	"Drifter":[1.74,0.38,3.0,1.9,["hook","grasp"]],
	"Beadle":[1.95,0.42,4.3,1.6,["wait","hew","rush"]],
	"Chanter":[1.84,0.38,3.0,1.5,["bolt","hook"]],
	"Teeth":[0.95,0.55,5.0,2.6,["grasp","bite"]],
	"Orra":[3.38,0.87,22,2.0,["toll","sweep","grasp","wait"]],
	"Veyr":[2.85,0.68,19,2.6,["hew","sweep","rush","grasp","toll"]]
}
# Wind, range, cosine of half-angle, recovery, wound
const BLOWS = {
	"bite":[0.48,1.85,0.13,0.75,0.13],
	"hook":[0.82,2.15,0.05,0.82,0.17],
	"rush":[0.82,2.0,0.30,0.96,0.22],
	"hew":[0.72,2.65,-0.2,0.76,0.23],
	"bolt":[0.92,10.5,-1.0,1.7,0.15],
	"wait":[1.65,3.0,0.0,1.2,0.29],
	"grasp":[1.22,2.42,-0.18,1.48,0.32],
	"sweep":[1.24,4.9,-1.0,1.12,0.25],
	"toll":[2.15,4.15,-1.0,2.25,0.36]
}
var game
var kind:String
var title:String
var home:Vector3
var track:Vector3
var mode:String
var rest_mode:String
var tall:float
var radius:float
var hp:float
var full:float
var speed:float
var boss:bool
var phase:=0
var awake:=false
var last:Vector3
var lost:=0.0
var age:=0.0
var period:=0.0
var seq:=[]
var cursor:=0
var action:=""
var reach:=0.0
var delay:=1.0
var flash:=0.0
var push:=Vector3.ZERO
var origin_yaw:=0.0
var dir:=1
var skin
var scored:=false
var sanctuary:=Vector3.ZERO

func setup(g,who,where,stance,path,rng):
	game=g
	kind=who
	home=where
	track=path
	rest_mode=stance
	origin_yaw=rng.randf_range(-PI,PI)
	boss=kind in ["Orra","Veyr"]
	if boss:sanctuary=game.where("Throne" if kind=="Veyr" else "Orra")
	title={"Veyr":"Veyr, Regent of Silt","Orra":"Orra, the Sounding Stone"}.get(kind,kind)
	var stats=VITAL[kind]
	tall=stats[0]
	radius=stats[1]
	full=stats[2]*(0.9+0.48*Yard.hard)
	speed=stats[3]*(0.92+0.32*Yard.hard)
	seq=stats[4].duplicate()
	if boss:
		seq.append(["rush","hew","wait","sweep"][rng.randi()%4])
	for i in seq.size():
		var j=rng.randi_range(0,i)
		var swap=seq[j]
		seq[j]=seq[i]
		seq[i]=swap
	delay=rng.randf_range(0.92,1.14)
	game.body(self,maxf(tall,2.0*radius),radius,4,1|2|4)
	floor_snap_length=0.48
	reset()
	Yard.thing(self,title,{"hurts":true,"size":Vector3(radius*2,tall,radius*2)})

func reset():
	if boss and game.done.has(kind): return
	hp=full
	phase=0
	awake=false
	cursor=0
	lost=0
	flash=0
	mode=rest_mode
	action=""
	age=0
	visible=true
	collision_layer=4
	velocity=Vector3.ZERO
	push=velocity
	position=home
	rotation.y=origin_yaw
	if mode=="hang":
		position.y+=4.6
	if mode in ["hang","feign","chest"]: collision_layer=0

func change(next,duration:=0.0):
	mode=next
	period=duration
	age=0

func dead():
	return mode=="dead"

func notice():
	if not awake:
		awake=true
		Yard.did("chased")
	lost=3.6
	last=game.hero.position
	if mode in ["feign","hang","chest"]:
		collision_layer=4
		change("rise",0.82)
	elif mode in ["patrol","home","stand","search"]:
		change("chase")

func tick(dt:float,hero:Vector3):
	age+=dt
	flash=maxf(0,flash-dt)
	if dead():
		if age>2.2: visible=false
		return
	var v:Vector3=hero-position
	var distance=v.length()
	if distance>21 and not awake: return
	if mode=="hang":
		if v.slide(Vector3.UP).length()<3.7 and absf(hero.y-home.y)<1.7: notice()
		return
	if mode in ["feign","chest"]:
		if distance<(2.8 if mode=="feign" else 1.65): notice()
		return
	var flat=v.slide(Vector3.UP).normalized()
	var step=Vector3.ZERO
	var facing_me=-basis.z.dot(flat)
	var sees=false
	if mode in ["patrol","stand","home","chase","search"]:
		var sense=9.6 if boss else (9 if kind=="Chanter" else 7.6)
		if distance<(15.0 if awake else sense) and absf(v.y)<4.2:
			if awake or boss or facing_me>0.05 or distance<(4.6 if game.fast() else 2.4):
				sees=game.clear_line(position,hero)
		if sees: notice()
	match mode:
		"rise","rest","stun","second":
			if age>=period: change("chase")
		"patrol","home":
			var target=track if mode=="patrol" and dir==1 else home
			if position.distance_to(target)<0.6:
				if mode=="home":
					change(rest_mode if rest_mode=="patrol" else "stand")
					if boss: hp=full
				else: dir*=-1
			else:
				step=(target-position).slide(Vector3.UP).normalized()*(1.6 if mode=="home" else 0.78)
				face(step,dt*3.6)
		"chase","search":
			if not sees:
				lost-=dt
				if lost<0 or home.distance_to(position)>17:
					awake=false
					change("home")
					Yard.did("shake off")
				else:
					if mode!="search": change("search")
					if position.distance_to(last)>0.8: step=(last-position).slide(Vector3.UP).normalized()*speed
					else: rotation.y+=dt*2
			else:
				face(flat,dt*(2.9 if boss else 4.2))
				action=seq[cursor%seq.size()]
				if kind=="Chanter": action="hook" if distance<2.4 else "bolt"
				reach=BLOWS[action][1]+(0.55 if boss and action!="sweep" else 0.0)
				var far=reach*(0.81 if action!="rush" else 2.25)
				if distance<=far and facing_me>0.33:
					cursor+=1
					change("wind",BLOWS[action][0]*delay*(1.2-0.38*Yard.hard)*(0.84 if phase else 1.0))
				elif distance>1.28:
					step=flat*speed
		"wind":
			if age<period*(0.78 if action=="grasp" else 0.62):
				face(flat,dt*3)
			if age>=period:
				if action=="rush":
					change("lunge",0.31)
				else:
					strike()
		"lunge":
			step=-basis.z*10.0
			if age>=period or distance<1.48: strike()
	velocity.x=step.x+push.x
	velocity.z=step.z+push.z
	push=push.move_toward(Vector3.ZERO,dt*15)
	velocity.y=maxf(velocity.y-dt*24,-20)
	move_and_slide()
	if boss:
		var edge=8.45 if kind=="Orra" else 9.0
		var delta=position-sanctuary
		if absf(delta.x)>edge or absf(delta.z)>edge:
			position=sanctuary+Vector3(clampf(delta.x,-edge,edge),0,clampf(delta.z,-edge,edge))
	if position.y < -16: reset()

func face(d:Vector3,turn:float):
	if d.length_squared()>0.01:
		rotation.y=rotate_toward(rotation.y,atan2(-d.x,-d.z),turn)

func strike():
	var spec=BLOWS[action]
	var pause:float=spec[3]
	if phase and action in ["hew","rush"]: pause=0.24
	change("rest",pause)
	var w:Vector3=game.hero.position-position
	var damage:float=spec[4]*(0.64+0.87*Yard.hard)*(1.16 if boss else 1.0)
	if action=="bolt":
		game.fire(self,damage)
		return
	game.impact(self)
	if w.slide(Vector3.UP).length()>reach or absf(w.y)>1.65 or -basis.z.dot(w.slide(Vector3.UP).normalized())<spec[2] or not game.clear_line(position,game.hero.position): return
	if action=="sweep" and w.y>0.32:
		Yard.did("dodge a strike")
		return
	game.wound(self,damage,action)

func vulnerable():
	return mode=="stun" or (mode=="rest" and action=="toll")

func suffer(dmg:float,force:Vector3,heavy:bool,spell:bool):
	if dead() or mode=="second":return
	if boss and spell and (game.hero.position-sanctuary).slide(Vector3.UP).length()>11.7:
		game.say("His ward turns distant spells",0.65)
		return
	var back = -basis.z.dot(force.normalized())>0.56
	if not spell and back and mode not in ["lunge","wind"]:
		dmg*=1.5 if boss else 2.6
		Yard.did("backstab")
		game.say("Backstab",0.65)
	elif vulnerable():
		dmg*=1.84
		Yard.did("weak spot")
	elif mode=="wind" and boss:
		dmg*=0.54
	elif kind=="Beadle" and not heavy and mode=="chase" and not back:
		dmg*=0.36
	notice()
	hp=maxf(hp-dmg,0)
	flash=0.16
	push=force*(0.42 if boss else (4.1 if heavy else 2.3))
	game.spark(position+Vector3.UP*(tall*0.56),"sparks")
	if hp<=0:
		if kind=="Veyr" and not phase:
			phase=1
			hp=full
			change("second",2.1)
			game.mark("Rebirth",0.08,"broke the regent's shell")
			Yard.did("boss phase")
			game.say("The tide takes a second breath",2)
		else:
			change("dead")
			collision_layer=0
			game.killed(self)
	elif not boss and heavy and mode!="stun" and mode!="rest" and action!="wait":
		change("stun",0.62)
		Yard.did("stun")
