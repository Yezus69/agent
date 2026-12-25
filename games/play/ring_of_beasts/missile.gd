extends Node3D

var g
var owner_beast
var kind:String
var start:Vector3
var dest:Vector3
var velocity:=Vector3.ZERO
var lifetime:=2.
var t:=0.
var power:float
var alive:=true
var radius:=0.
var model
var effect

func _init(world,what:String,who,at:Vector3,aim:Vector3,damage:float):
	g=world
	kind=what
	owner_beast=who
	power=damage
	start=at
	position=at
	dest=aim
	match kind:
		"shot","pull":
			velocity=(aim-at).normalized()*(8.+Yard.hard*4.)
			lifetime=2.7
		"arrow","piercer","knife":
			velocity=(aim-at).normalized()*(22. if kind=="knife" else 27.)
			lifetime=.76
		"wave": lifetime=1.61
		"rain": lifetime=.89
		"bomb": lifetime=3.47-.47*Yard.hard

func send():
	kind="returned"
	t=0.
	lifetime=.56
	start=position+Vector3.UP*.53
	dest=owner_beast.position+Vector3.UP
	Yard.did("throw")
	Yard.did("throw at")
	g.notice("Sent back!",.72)
	if g.showing: g.art.sent(self)

func tick(dt:float):
	t+=dt
	var h=g.hero
	var f=g.flooring
	var d:=t/lifetime
	var next:=position+velocity*dt
	if kind in ["shot","pull","arrow","piercer","knife"] and not f.clear(position,next,.08):
		g.spark(position,"sparks",.54)
		alive=false
		return
	position=next
	var gap:float=f.flat(position-h.position).length()
	match kind:
		"bomb","returned":
			var a:=minf(1.,t/(.82 if kind=="bomb" else lifetime))
			position=start.lerp(dest,a)+Vector3.UP*3.*sin(a*PI)
			if d>=1.:
				g.spark(position,"sparks",2.2)
				Yard.did("blow up")
				if kind=="returned":
					if owner_beast in g.foes and owner_beast.position.distance_to(position)<3.7:
						owner_beast.strike(73.,h.position,true,false,true)
				elif gap<2.85: g.damage(owner_beast,position,power*1.42,true,"bomb")
		"rain":
			position=start.lerp(dest,d*d)
			if d>=1.:
				g.spark(position,"dust",1.32)
				if gap<2.02: g.damage(owner_beast,position,power,true,"rain")
		"wave":
			radius=t*9.
			if absf(gap-radius)<.46 and h.position.y-h.position.z*f.slope<.53:
				g.damage(owner_beast,position,power,true,"wave")
				alive=false
		"shot","pull":
			position.y=position.z*f.slope+.91
			if gap<.77 and absf(position.y-h.position.y-.86)<1.:
				g.damage(owner_beast,position,power,false,kind)
				alive=false
		_:
			position.y=position.z*f.slope+1.06
			for e in g.foes.duplicate():
				if f.flat(e.position-position).length()<e.radius+.4 and e.mode!="under":
					if e.strike(power,start,kind=="piercer",false):
						h.landed(kind=="piercer")
						if e.speed.length()>1.85: Yard.did("moving target")
					alive=false
					break
	if d>=1. or position.length()>27.: alive=false
	if g.showing and alive: g.art.fly(self)
