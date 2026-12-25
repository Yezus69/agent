extends "res://yard/game.gd"

const Book = preload("res://play/ring_of_beasts/book.gd")
const Ground = preload("res://play/ring_of_beasts/ground.gd")
const Hero = preload("res://play/ring_of_beasts/duelist.gd")
const Beast = preload("res://play/ring_of_beasts/beast.gd")
const Missile = preload("res://play/ring_of_beasts/missile.gd")
const Art = preload("res://play/ring_of_beasts/art.gd")
const Marks = preload("res://kit/marks.gd")

var stages:Array
var bout:=0
var stage
var state:="fight"
var hero
var flooring
var gate:Node3D
var seal:Node3D
var carried:=false
var choices:=[]
var perks:=[0,0,0,0,0,0]
var foes:=[]
var fallen:=[]
var shots:=[]
var melee:=false
var clock:=0.
var waiting:=0.
var restarts:=4
var cam:=Camera3D.new()
var yaw:=0.
var pitch:=.42
var showing:=false
var art
var message:=""
var remain:=0.
var why:=""
var victim:Vector3
var drift:=0.
var last_turn:=0.
var music
var cleared:=-1
var gift_delay:=0.
var victory_camera:=Vector3.ZERO
var quake:=0.
var camera_range:=5.7
var camera_lift:=0.
var audience=preload("res://play/ring_of_beasts/crowd.gd").new()

func about() -> Dictionary:
	return {"title":"Ring of Beasts • The High Fair",
		"manual":"Win ten bouts under the sun. You get one weapon for the whole fair and four returns to the start of a lost bout. Left stick to move, right stick to look, L to fix your view on a foe. B chains light blows. ZR hits hard. With a bow these loose arrows. Jump with A and strike in the air to hit down. Y throws a knife, with three per bout. Raise ZL just in time to parry or hold to guard the front. R rolls through danger. Spend breath wisely and pause to refill. Watch the beasts wind up. Get round shields, strike tired hides after a blow, jump waves and return live bombs with X. Stone columns stop shots. Avoid pits, lava and falling stones. Red apples heal, green restore breath. Choose one gift on foot every third win. Take the fifth champion's seal back to the sun gate for the last giant. At each gate see your next foe and press X to travel.",
		"buttons":{"b":"light blow","zr":"heavy blow","a":"jump","x":"return bomb or use gate","r":"roll","zl":"guard or parry","y":"knife","l":"lock on"},
		"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":7}

func build(r:RandomNumberGenerator):
	showing=not Lib.dark
	hero=Hero.new(self,Book.ARMS.keys()[r.randi()%6])
	add_child(hero)
	Yard.me=hero
	Yard.tall=1.7
	stages=Book.draw(r)
	add_child(cam)
	cam.current=true
	cam.near=.13
	cam.far=175.
	cam.fov=59.
	if showing and Yard.role=="human":
		music=preload("res://play/ring_of_beasts/music.gd").new()
		add_child(music)
	add_child(audience)
	audience.setup(self)
	if showing:
		art=Art.new()
		add_child(art)
		art.setup(self)
	begin()

func thing(label:String,at:Vector3,use:=false) -> Node3D:
	var n:=Node3D.new()
	add_child(n)
	n.position=at
	Yard.thing(n,label,{"use":use,"good":true,"size":Vector3(1.15,1.6,1.15)})
	return n

func retire(n):
	Yard.forget(n)
	n.queue_free()

func sound(s:String,rate:=1.,gain:=-8.):
	if music: music.play(s,rate,gain)

func begin():
	sound("gong")
	for prize in choices: retire(prize)
	choices.clear()
	if is_instance_valid(seal): retire(seal)
	stage=stages[bout]
	flooring=Ground.new(stage)
	audience.reset()
	if gate: retire(gate)
	gate=thing("sun gate",flooring.gate,true)
	for e in foes+fallen: retire(e)
	foes.clear()
	fallen.clear()
	clear_shots()
	clock=0.
	waiting=0.
	state="fight"
	yaw=0.
	pitch=.33
	drift=0.
	last_turn=0.
	hero.new_round(flooring.on(Vector3(stage.side*.7,0,7.7)))
	if showing: art.scene()
	for i in stage.pack.size():
		var at:=Vector3([.0,-3.45,3.45][i]+stage.side*.4,0.,-4.55-i*.88)
		at=Vector3(0,0,-4.2) if stage.pack[i]>=34 else at
		spawn(stage.pack[i],i,at)
	camera_range=5.45
	camera_lift=0.
	notice(Book.COURTS[stage.court],1.76)
	view(.016)

func spawn(num:int,index:int,at:Vector3):
	var e=Beast.new(self,num,index,flooring.on(flooring.bound(at,Book.CAST[num][2]*.31,true)))
	add_child(e)
	foes.append(e)
	Yard.thing(e,e.title,{"hurts":true,"size":Vector3(2*e.radius,e.tall,2*e.radius)})
	if showing: art.actor(e)

func notice(line:String,secs:float):
	message=line
	remain=secs

func spark(at:Vector3,style:String,scale_:float):
	if showing: Marks.burst(self,at,style,scale_)

func can_start(who) -> bool:
	if Yard.hard>=.68: return true
	for e in foes:
		if e!=who and e.mode=="tell" and e.tilt()<.58-.47*Yard.hard: return false
	return true

func damage(attacker,source:Vector3,amount:float,red:bool,how:String):
	if state!="fight" or Yard.health<=0. or hero.fall: return
	if hero.safe>0:
		Yard.did("dodge a strike")
		return
	if hero.immune>0: return
	var away:Vector3=flooring.flat(hero.position-source).normalized()
	if hero.block and not red and hero.face.dot(away)<.16:
		if hero.parry>0.:
			sound("clang",1.47)
			Yard.did("parry")
			if attacker and attacker in foes: attacker.dizzy(1.66)
			hero.wind=minf(hero.wind+23,100)
			notice("Parry",.7)
		elif hero.spend(17.):
			sound("clang",.75)
			Yard.did("block")
		else:
			hero.block=false
		if hero.block:
			spark(hero.position+Vector3.UP,"sparks",1.4)
			hero.immune=.26
			return
	var label:String=(attacker.title+"  •  " if attacker and attacker in foes else "")+Book.TELLS.get(how,how)
	var amount_lost:float=amount/(1.+.32*perks[1])
	Yard.hurt(amount_lost,label)
	hero.last_hit=label
	sound("hurt",1.,-13.)
	hero.immune=.78
	hero.start("stagger",.28)
	hero.velocity=away*(-10. if how=="pull" else 5.1)
	Yard.did("knocked back")
	spark(hero.position+Vector3.UP,"sparks",1.)
	quake=.19
	if showing: art.hurt()

func killed(e):
	if e==hero.lock: hero.lock=null
	foes.erase(e)
	Yard.forget(e)
	fallen.append(e)
	victim=e.position
	if e.armour=="split":
		for i in 2:
			spawn(32 if e.id==9 else 33,i,e.position+Vector3.RIGHT*(2*i-1)*.98)
	quake=.15

func create_shot(m):
	add_child(m)
	shots.append(m)
	var selfshot:bool=m.owner_beast==null
	Yard.thing(m,m.kind,{"hurts":not selfshot,"use":m.kind=="bomb","size":Vector3.ONE*.56})
	if showing: art.missile(m)

func launch(e,kind:String,direction:Vector3):
	var a:Vector3=flooring.on(e.position)+Vector3.UP*.94
	var b:Vector3=a+direction*20.
	if kind=="rain":
		b=flooring.on(e.aim+direction)
		a=b+Vector3.UP*11.
	if kind=="bomb":
		a=e.position+Vector3.UP*e.tall*.72
		b=flooring.on(flooring.bound(e.aim,.34,true))
	if kind=="wave":
		a=flooring.on(e.position)
		b=a
	create_shot(Missile.new(self,kind,e,a,b,e.power()))

func shoot(dir:Vector3,knife:bool,heavy:bool,power:float):
	var a:Vector3=hero.position+Vector3.UP
	var k:="knife" if knife else ("piercer" if heavy else "arrow")
	create_shot(Missile.new(self,k,null,a,a+dir*20.,33.+perks[0]*7. if knife else power))
	Yard.did("throw at" if knife else "shoot")
	if knife: Yard.did("throw")

func bomb_near():
	for s in shots:
		if s.kind=="bomb" and s.position.distance_to(hero.position)<2.24 and s.t>.51 and s.owner_beast in foes: return s
	return null

func return_bomb():
	var m=bomb_near()
	if m: m.send()

func clear_shots():
	for s in shots: retire(s)
	shots.clear()

func won_bout():
	clear_shots()
	sound("cheer")
	sound("bell",.81)
	if cleared<bout:
		cleared=bout
		Yard.gain(.1,"Won bout %d at %s" % [bout+1,Book.COURTS[stage.court]])
	hero.lock=null
	hero.start("cheer",.94)
	if bout==9:
		state="won"
		victory_camera=cam.position
		hero.velocity=Vector3.ZERO
		hero.position=flooring.on(hero.position)
		hero.rotation.y=yaw+PI
		waiting=3.3
		if showing: art.win()
		return
	state="gate"
	hero.wind=100.
	Yard.heal(.18+.11*perks[4],"Bell")
	notice("Bout won",1.46)
	if bout==4:
		state="seal"
		seal=thing("sun seal",flooring.on(flooring.bound(victim,.6,true)))
		if showing: art.prize(seal,-1)
	if bout in [2,5,8]:
		state="gifts"
		gift_delay=.58
		for i in 3:
			var p:Vector3=flooring.on(flooring.bound(Vector3((i-1)*3.53,0,-8.06),.85,true))
			var n=thing(Book.BOONS[stage.gifts[i]],p)
			choices.append(n)
			if showing: art.prize(n,stage.gifts[i])
	if showing: art.open_gate()

func interlude():
	if hero.fall: return
	if state=="seal" and hero.position.distance_to(seal.position)<1.55:
		retire(seal)
		carried=true
		Yard.did("take")
		Yard.did("carry")
		Yard.treat("Sun seal")
		state="gate"
		notice("Seal won  •  Keep until 10",1.6)
	elif state=="gifts" and gift_delay<=0.:
		for i in choices.size():
			if hero.position.distance_to(choices[i].position)<1.19:
				var id:int=stage.gifts[i]
				perks[id]+=1
				sound("bell",1.23)
				Yard.treat(Book.BOONS[id])
				Yard.did("choose the way")
				Yard.did("take")
				Yard.did("prepare")
				notice(Book.BOONS[id]+"  •  "+Book.GIFTS[id],1.7)
				spark(choices[i].position+Vector3.UP,"magic",1.8)
				for n in choices: retire(n)
				choices.clear()
				state="gate"
				return
	elif state=="gate" and hero.position.distance_to(gate.position)<1.85 and Input.is_action_just_pressed("x"):
		if bout==8:
			if not carried: return
			carried=false
			Yard.did("come back with it")
			Yard.did("put down")
			Yard.did("unlock")
		Yard.did("portal")
		Yard.did("checkpoint")
		state="travel"
		waiting=.59

func _physics_process(dt:float):
	if Yard.ended: return
	clock+=dt
	waiting-=dt
	remain-=dt
	quake-=dt
	gift_delay-=dt
	for e in fallen.duplicate():
		e.timer-=dt
		if e.timer<=0.:
			fallen.erase(e)
			e.queue_free()
	if state in ["dead","travel","won"]:
		if waiting<=0.:
			if state=="won": Yard.over(true,"Crowned at the High Fair")
			elif state=="dead" and restarts<0: Yard.over(false,why)
			else:
				if state=="travel": bout+=1
				begin()
	else:
		if music and state=="fight": music.pulse(dt,foes[0].giant)
		hero.tick(dt)
		audience.tick(dt)
		if state=="fight":
			for e in foes:
				e.tick(dt)
				if e.mode=="under": continue
				for other in foes:
					if other==e or other.mode=="under": continue
					var apart:Vector3=flooring.shove(e.position,other.position,e.radius+other.radius+.16)
					e.position=flooring.bound(e.position.lerp(apart,.48),e.radius,true)
				if hero.air or hero.fall or e.wings>1.65: continue
				var collision:Vector3=flooring.shove(hero.position,e.position,e.radius+.46)
				if not collision.is_equal_approx(hero.position):
					var delta:Vector3=collision-hero.position
					var weight:=.13 if e.giant else .45
					e.position=flooring.bound(e.position-delta*weight,e.radius,true)
					hero.position=flooring.bound(collision-delta*weight,.44)
			for s in shots.duplicate():
				s.tick(dt)
				if not s.alive:
					retire(s)
					shots.erase(s)
			if foes.is_empty() and Yard.health>0.: won_bout()
		else: interlude()
		if Yard.health<=0.:
			why=hero.last_hit
			Yard.died(why)
			restarts-=1
			state="dead"
			waiting=1.76
			hero.start("die",1.76)
	view(dt)
	if showing: art.frame(dt)

func view(dt:float):
	if state=="won":
		var focus:Vector3=hero.position+Vector3.UP*1.07
		var end:=focus+Vector3.BACK.rotated(Vector3.UP,yaw)*3.74+Vector3.UP*.57
		cam.position=victory_camera.lerp(end,smoothstep(3.27,1.69,waiting))
		cam.look_at(focus)
		return
	var look:=Input.get_vector("look_left","look_right","look_up","look_down")
	var h:Vector3=hero.position
	var big=foes.size() and foes[0].giant
	var track=hero.lock
	last_turn-=dt
	if absf(look.x)>.12: last_turn=.57
	if not track and big and last_turn<=0.: track=foes[0]
	if track and not is_instance_valid(track): track=null
	if track:
		var v:Vector3=track.position-h
		yaw=rotate_toward(yaw,atan2(-v.x,-v.z),dt*(4.6 if hero.lock else 2.45))
	else:
		yaw=wrapf(yaw-look.x*dt*2.95,-PI,PI)
	pitch=clampf(pitch+look.y*dt*1.34,.11,.83)
	if absf(look.y)<.08: pitch=move_toward(pitch,.36,dt*.18)
	var forward:=Vector3.FORWARD.rotated(Vector3.UP,yaw)
	var lift:float=.93 if big else 0.
	var shoulder:=Vector3.RIGHT.rotated(Vector3.UP,yaw)
	var side:=.0
	if state=="fight":
		var nearest=hero.closest()
		if nearest:
			var rel:Vector3=nearest.position-h
			if rel.dot(forward)>-.6:
				side=clampf((8.-rel.length())*.28,.4,1.27)*(.73 if not big else 1.2)
	drift=move_toward(drift,side,dt*3.5)
	camera_lift=lerpf(camera_lift,lift,dt*4.)
	camera_range=lerpf(camera_range,8.12 if big else 5.34,dt*4.)
	var y:float=h.z*flooring.slope+.36*maxf(0.,h.y-h.z*flooring.slope)
	var at:=Vector3(h.x,y+.94,h.z)+shoulder*drift
	var eye:Vector3=at-forward*camera_range*cos(pitch)+Vector3.UP*(camera_range*sin(pitch)+.66+camera_lift*.97)
	eye.y=maxf(eye.y,eye.z*flooring.slope+2.)
	cam.position=eye
	cam.look_at(at+forward*2.28-shoulder*drift*.39+Vector3.UP*(camera_lift+maxf(quake,0)*sin(clock*76.)))

func wants() -> Array:
	if state=="seal": return [{"what":"sun seal","verb":"take","at":seal,"radius":1.25}]
	if state=="gifts":
		var pick:int=0
		for i in 3:
			if [6,5,2,1,3,4][stage.gifts[i]]>[6,5,2,1,3,4][stage.gifts[pick]]: pick=i
		return [{"what":"take gift","verb":"take","at":choices[pick],"radius":1.}]
	if state=="gate":
		return [{"what":"sun gate","verb":"use","at":gate,"press":"x" if hero.position.distance_to(gate.position)<1.85 else "","radius":1.1}]
	if state!="fight" or not foes: return []
	var e=foes[0]
	var goal:Variant=e
	var button:=""
	var pos:Vector3=hero.position
	if e.armour in ["back","shield"]:
		goal=flooring.on(flooring.bound(e.position-e.facing*(e.radius+1.15),.55,true))
	if e.armour=="bomb":
		for s in shots:
			if s.kind=="bomb" and s.owner_beast==e:
				goal=s.dest
				if bomb_near(): button="x"
				break
	var at:Vector3=goal.position if goal is Node3D else goal
	var dist:float=flooring.flat(at-pos).length()
	var gap:float=maxf(0.,dist-(.55 if goal is Vector3 else minf(hero.reach(),2.)*.78+e.radius))
	var left:=gap
	for enemy in foes: left+=enemy.hp*.18
	if e.armour=="bomb":
		for s in shots:
			if s.kind=="returned" and s.owner_beast==e: left-=minf(e.hp,73.)*.18
	return [{"what":"Bout %d" % [bout+1],"verb":"fight","at":goal,"far":func():return left,"press":button}]
