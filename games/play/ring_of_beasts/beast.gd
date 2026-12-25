extends Node3D
const Book = preload("res://play/ring_of_beasts/book.gd")
var g
var f
var id:int
var d:Array
var title:String
var tall:float
var radius:float
var maxhp:float
var hp:float
var gait:String
var armour:String
var giant:bool
var phase := 0
var mode := "hunt"
var move := ""
var facing := Vector3.BACK
var speed := Vector3.ZERO
var aim := Vector3.ZERO
var origin := Vector3.ZERO
var timer := 0.0
var duration := 1.0
var delay:float
var side:float
var count := 0
var tell := 0.0
var area := 0.0
var hit := false
var again := false
var flash := 0.
var time := 0.
var seen := true
var last:Vector3
var guard := false
var body
var marker
var wings := 0.

func _init(game,num:int,index:int,at:Vector3):
	g=game
	f=g.flooring
	id=num
	d=Book.CAST[num]
	title=d[1]
	tall=d[2]
	giant=id>=34
	radius=clampf(.305*tall,.42,1.85)
	gait=d[5]
	armour=d[9]
	maxhp=ceilf(d[3]*(1.+Yard.hard*.36+g.bout*.024))
	hp=maxhp
	position=at
	last=g.hero.position
	facing=f.flat(last-at).normalized()
	delay=.6+index*.73
	side=-1. if index%2 else 1.
	if gait=="dig": mode="under"
	guard=armour=="shield"

func transition(state:String,secs:float):
	mode=state
	timer=secs
	duration=maxf(.001,secs)

func tilt() -> float:
	return clampf(1.-timer/duration,0.,1.)

func exposes(back:bool,jumping:bool,bomb:bool) -> bool:
	match armour:
		"bomb": return bomb
		"above": return jumping
		"rest": return mode=="rest" or mode=="dizzy"
		"shield","back": return back
	return true

func strike(amount:float,source:Vector3,heavy:bool,jumping:bool,bomb:=false) -> bool:
	if hp<=0 or mode in ["under","roar"]: return false
	var away:Vector3=f.flat(position-source).normalized()
	var back := facing.dot(away) > (.1 if armour=="back" else -.07)
	if not exposes(back,jumping,bomb):
		g.spark(position+Vector3.UP,"sparks",.6)
		g.notice(Book.HINTS[armour],.95)
		return false
	if wings>1.36 and not jumping and not bomb and g.melee: return false
	if armour in ["back","shield"]: Yard.did("backstab")
	if armour in ["back","above","shield","rest","bomb"]: Yard.did("weak spot")
	if mode=="dizzy": amount*=1.27
	hp=maxf(0,hp-amount)
	flash=.16
	g.sound("blunt",.71 if heavy else 1.1)
	speed+=away*(4.5 if heavy else 1.65)/maxf(1.,radius*1.9)
	if g.showing: g.art.hit(self,amount,heavy)
	if hp<=0:
		Yard.did("down a foe")
		transition("dead",1.15)
		g.killed(self)
	elif giant and phase<2 and hp<=maxhp*(2-phase)/3.:
		phase+=1
		count=phase*2
		transition("roar",1.13)
		Yard.did("boss phase")
		g.notice("Phase %d   •   %s" % [phase+1,title],1.1)
		g.spark(position,"magic",2.4)
	elif not giant and heavy and mode=="hunt":
		dizzy(.47)
	return true

func dizzy(t:float):
	transition("dizzy",t)
	Yard.did("stun")
	g.spark(position+Vector3.UP*tall,"stars",1.)

func tick(dt:float):
	time+=dt
	timer-=dt
	delay-=dt
	flash-=dt
	var p:Vector3=g.hero.position
	var dist:float=f.flat(p-position).length()
	var to:Vector3=f.flat(p-position).normalized()
	if to==Vector3.ZERO: to=facing
	var walk:=Vector3.ZERO
	var y:=0.
	var elapsed:=tilt()
	var turn:=false
	if mode=="hunt" or mode=="under":
		if mode!="under" and not f.clear(position,p):
			if seen: Yard.did("hide")
			seen=false
		else:
			seen=true
			last=p
		var way:Vector3=f.path(position,last,radius)
		if not seen and f.flat(last-position).length()<.5: last=p
		walk=way
		turn=true
		var seq:Array=d[6]
		var next:String=seq[count%(2+phase*2 if giant else seq.size())]
		var range_:float=radius+2.32
		match next:
			"rush","dash","dive","leap": range_+=5.5
			"heal","bomb","rain","shot","fan","pull": range_=18.
			"burst","wave","spin","erupt": range_+=1.14
		if gait=="fly": wings=lerpf(wings,1.28+.32*sin(time*3),dt*3.)
		if seen and f.clear(position,p,.52) and not f.span:
			var flank:=to.cross(Vector3.UP)*side
			match gait:
				"circle": walk=(to*(.68 if dist>range_ else .14)+flank*.78).normalized()
				"side","fly": walk=(to+flank*.64*sin(time*2.)).normalized()
				"weave": walk=(to+flank*1.12*cos(time*3.)).normalized()
				"hop": walk*=1.+.36*sin(10.*time)
				"kite":
					if dist<7.: walk=flank*.59-to*.4
					if dist<3.3: walk*=.65
				"wait":
					if dist<range_+1 and g.hero.action=="" and delay>-.95: walk=flank*.41
		var waiting:bool=gait=="wait" and delay>-.95 and g.hero.action==""
		if delay<=0 and seen and dist<range_ and not waiting and g.can_start(self):
			wind(next,p,to)
			turn=false
			walk=Vector3.ZERO
	elif mode=="tell":
		if elapsed<(.67 if move=="feint" else .41):
			turn=true
			aim=f.on(p)
		if move=="erupt": y=-tall*(1.-elapsed)
		if move=="dive": wings=1.25+1.4*elapsed
		if timer<=0:
			fire()
	elif mode=="active":
		if move in ["leap","dive"]:
			position=origin.lerp(aim,elapsed)
			y=sin(elapsed*PI)*(2.7 if move=="leap" else 1.25)
			wings*=.87
		if move in ["rush","dash"]:
			position+=facing*dt*(14. if move=="rush" else 17.)
		if move=="spin": position+=to*dt*2.1
		if not hit:
			var close:bool=f.flat(g.hero.position-position).length()<=area
			var front:=to.dot(facing)
			var lands:=false
			match move:
				"rush","dash": lands=close and front>-.35
				"spin","burst","erupt": lands=close
				"leap","dive": lands=close and elapsed>=.83
				"bite","cut","feint","double": lands=close and front>(.47 if move=="bite" else -.06)
			if lands:
				hit=true
				g.damage(self,position,power(),move in ["burst","erupt","leap"],move)
		if timer<=0 and mode=="active":
			if move in ["leap","dive","burst","erupt"]: g.spark(position,"dust",1.65)
			if move=="double" and not again:
				again=true
				transition("tell",.44-.12*Yard.hard)
				if g.showing: g.art.telegraph(self)
				aim=f.on(p)
			else:
				transition("rest",d[8]*(1.-.19*Yard.hard-.06*phase))
				delay=timer+.32
	elif timer<=0:
		if mode=="roar": delay=.15
		transition("under" if gait=="dig" and count%len(d[6])==0 else "hunt",0.)
		side *= -1.
		if mode=="under": g.spark(position,"dust",1.)
	if turn:
		var ang:=facing.signed_angle_to(to,Vector3.UP)
		var limit:=dt*(2.65 if armour in ["shield","back"] else 6.7)
		facing=facing.rotated(Vector3.UP,clampf(ang,-limit,limit)).normalized()
	if mode not in ["hunt","under","tell"]: wings=move_toward(wings,0.,dt*4.)
	var pace:float=d[4]*(.93+.24*Yard.hard+.12*phase)
	if f.water(position) and not gait in ["fly","dig"]: pace*=.78
	speed=speed.move_toward(walk*pace,dt*(11. if giant else 21.))
	position+=speed*dt
	position=f.on(f.bound(position,radius,true))+Vector3.UP*(y+wings)
	if mode=="under": position.y-=tall
	rotation.y=atan2(-facing.x,-facing.z)

func power() -> float:
	return (.145+.145*Yard.hard)* (1.34 if giant else 1.) * (1.25 if move in ["leap","burst"] else .82 if move in ["fan","double","shot"] else 1.)

func wind(which:String,p:Vector3,to:Vector3):
	move=which
	g.sound("wind",.71 if giant else 1.,-9.)
	facing=to
	aim=f.on(p)
	again=false
	count+=1
	tell=d[7]*(1.14-.32*Yard.hard-.09*phase)
	if move=="feint": tell*=1.71
	if move in ["bite","dash"]: tell*=.81
	if move in ["rain","wave","leap","heal"]: tell*=1.18
	area=radius+2.26
	match move:
		"bite": area-=.43
		"spin","burst","erupt": area+=.98
		"leap","dive": area=radius+1.59
		"rush","dash": area=radius+.94
		"rain": area=2.02
		"bomb": area=2.85
		"wave": area=radius+1.22
	transition("tell",tell)
	if g.showing: g.art.telegraph(self)

func fire():
	hit=false
	origin=position
	speed=Vector3.ZERO
	transition("active",.23)
	g.sound("cut",.57 if giant else .84)
	match move:
		"rush","dash": transition("active",.64 if move=="rush" else .46)
		"leap","dive":
			transition("active",.64 if move=="leap" else .46)
			aim=f.on(f.bound(aim,radius,true))
		"spin": transition("active",.89)
		"heal":
			var mate=null
			for e in g.foes:
				if e!=self and e.hp<e.maxhp and (not mate or e.hp/e.maxhp<mate.hp/mate.maxhp): mate=e
			if mate:
				mate.hp=minf(mate.maxhp,mate.hp+30.)
				g.spark(mate.position+Vector3.UP,"magic",1.4)
				g.notice("Mended   +30",.7)
			else: g.launch(self,"shot",facing)
		"fan":
			for n in range(-2,3): g.launch(self,"shot",facing.rotated(Vector3.UP,n*.3))
		"shot","pull","wave","bomb": g.launch(self,move,facing)
		"rain":
			for i in (5 if giant else 3): g.launch(self,"rain",Vector3.RIGHT.rotated(Vector3.UP,i*2.4)*(3.1 if i else 0.))
