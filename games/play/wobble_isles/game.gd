extends "res://yard/game.gd"

const Stage = preload("res://play/wobble_isles/stage.gd")
const Runner = preload("res://play/wobble_isles/runner.gd")
var hero := Runner.new()
var lands := []
var isle: Stage
var portals: Array[Node3D]=[]
var bell: Node3D
var count := 0
var clock := 0.0
var last := 0
var stow := 0.0
var hint := ""
var banner := ""
var flare := 0.0
var fade := 0.0
var ticket := 0
var plan := 0
var tip := 0
var design
var look := 0
var nuts := preload("res://play/wobble_isles/nuts.gd").new()
var end := 0.0
var restarting := 0.0

func about()->Dictionary:
	return {"title":"Kitt and the Cloud Chimes",
	"manual":"Wake the dawn bell at Crookbell House. Collect four different chimes on each island. Use the picture, blue well and red door with X. A jumps. Run and jump again on landing for more height. Jump off walls. ZL slides, ZL+A vaults or long jumps, ZL in the air slams. B swats. Turn the view with the right stick. X takes or delivers a chick, rides a shell and boards the cannon. Aim it with the right stick, fire with A or leave with B. Jump and hold X to hang from a grid or a bird. Stand off centre to steer lifts. Escape quicksand by jumping. Avoid fire, gaps and Clatter's rush. Knock Clatter off, reunite the birds, collect eight pink seeds, reach the peak, beat the flume clock or smash the cage from above. Select shows the six tasks. Hold Y to return to the house. X rings the dawn bell.",
	"buttons":{"a":"jump or fire","b":"swat or leave cannon","x":"use or hold on","zl":"slide or slam","y":"return home","select":"chime book"},
	"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":8}

func build(r:RandomNumberGenerator):
	look=r.randi()%3
	plan=r.randi()%3
	for i in 4:
		var s:=Stage.new()
		lands.append(s)
		add_child(s.root)
		s.root.position=Vector3(i*500,0,0)
		s.make(r,i,look)
	var h:Stage=lands[0]
	var wing:float=h.side
	var z:=r.randf_range(-1.6,1.6)
	portals.append(h.thing("Orchard picture",Vector3(-wing*6.9,0,-4.7+z*0.6),"use"))
	portals.append(h.thing("Well",Vector3(wing*7.8,0,0.8+z),"use"))
	portals.append(h.thing("Vermilion door",Vector3(wing*3.85,0,-5.55),"use"))
	bell=h.thing("Dawn bell",Vector3(-wing*1.75,0,-5.9),"use")
	add_child(hero)
	add_child(hero.view)
	hero.view.fov=58.5
	hero.view.near=0.08
	hero.view.far=248
	hero.home=self
	Yard.me=hero
	Yard.tall=1.48
	if not Lib.dark:
		design=preload("res://play/wobble_isles/art.gd").new()
		add_child(design)
		design.make(self,r)
	add_child(nuts)
	nuts.build(self,r)
	visit(0)
	say("Find 12 chimes. Wake the bell!",3.2)

func visit(i:int):
	last=isle.level if isle else 0
	isle=lands[i]
	nuts.visible=i==0
	for s in lands:
		s.root.visible=s==isle
		s.root.position=Vector3.ZERO if s==isle else Vector3(s.level*500+500,0,0)
	isle.roads()
	hero.carrying=false
	hero.flash=0.0
	if i:
		isle.chick.visible=not isle.won.has("Nest")
		hero.put(Vector3(0,0,3.6),isle.nest)
		isle.checkpoint=isle.nest
		isle.clock=-1
		say(isle.message,2.9)
		Yard.did("portal")
		if isle.won.is_empty(): Yard.did("choose the way")
	else:
		hero.put(Vector3(0,0,6.35 if not last else 2.9),isle.nest)
		if last:
			Yard.did("portal")
			if lands[last].won.size()>=4: Yard.did("come back with it")
			say("Home again!",1.1)
	if Yard.health<1: Yard.heal(1.0-Yard.health,"home")
	fade=0.41 if i or last else 0.0
	if design: design.visit()

func say(line:String, secs:=2.0):
	banner=line
	flare=secs

func effect(k:String,where:Vector3):
	if design: design.effect(k,where)

func earn(key:String):
	if isle.won.has(key): return
	isle.won[key]=true
	if isle.won.size()<=4:
		count+=1
		Yard.gain(1.0/13.0,isle.name+" / "+key)
		if isle.won.size()==4: Yard.did("unlock")
	else: Yard.treat("encore "+key)
	say(key+" chime!",2.0)
	if Yard.health<1: Yard.heal(0.25,"chime")
	effect("prize",hero.position+Vector3.UP)
	hero.bounce=clock

func fail(reason:String):
	if Yard.health>0: Yard.hurt(Yard.health,reason)
	Yard.died(reason)
	Yard.did("checkpoint")
	var point:=isle.checkpoint
	hero.put(point.rest,point,isle.rest_yaw)
	hero.flash=2
	isle.clock=-1
	fade=0.56
	if isle.level:
		isle.chick.visible=not isle.won.has("Nest") and not hero.carrying
		if isle.wild.mode!="out":
			isle.wild.position=isle.wild.home
			isle.wild.hits=0
			isle.wild.mode="sleep"
			isle.wild.vel=Vector3.ZERO
	say("Back on your feet!",1.3)

func _physics_process(dt:float):
	if Yard.ended: return
	clock+=dt
	flare-=dt
	fade-=dt
	if end>0:
		end+=dt
		if end>2.6: Yard.over(true,"The sky sings again")
		if design: design.draw_game()
		return
	isle.move(dt,hero)
	hero.tick(dt,isle)
	hint=""
	if isle.level:
		island_play(dt)
	else:
		at_home()
	var h:=hero.position.y
	if h< -8 and not isle.level or isle.level and (h<minf(isle.finish.position.y-6.0,-9.0) or h< -7 and hero.position.z>isle.crown.rest.z-3):
		fail("lost in clouds")
	elif Yard.health<=0:
		fail("bruised")
	hero.camera(dt)
	if design: design.draw_game()

func at_home():
	nuts.tick(hero)
	if hero.position.distance_to(bell.position)<2.55:
		hint="X   Ring the dawn bell" if count>=12 else "The bell needs 12"
		if count>=12 and Input.is_action_just_pressed("x"):
			Yard.did("come back with it")
			Yard.gain(1.0/13.0,"rang the dawn bell")
			say("A new day sings!",4.0)
			end=0.01
			effect("prize",bell.position+Vector3.UP)
	for n in 3:
		if hero.position.distance_to(portals[n].position)>2.55: continue
		hint="X   "+lands[n+1].name if count>=4*n else "Needs %d chimes"%(4*n)
		if Input.is_action_just_pressed("x") and count>=4*n:
			Yard.did("open")
			visit(n+1)
			return

func island_play(dt:float):
	var s:=isle
	var p:=hero.position
	var use:=Input.is_action_just_pressed("x")
	stow=stow+dt if Input.is_action_pressed("y") else 0.0
	if (stow>1.2 or (s.won.size()>=4 and stow>0)) and fade<=0:
		stow=0
		visit(0)
		return
	if hero.grip!="bird":
		s.bird.position=s.bird.position.move_toward(s.arena.rest+Vector3(s.side*3.8,2.0+sin(s.time*2.5)*0.43,-1.5),dt*7)
	if hero.cannon:
		hint="Aim     A  Fire     B  Back"
		return
	if hero.floor_at and hero.floor_at.kind in ["arena","peak","grove","lawn","finish"]:
		var stop=hero.floor_at
		if stop!=s.checkpoint:
			s.checkpoint=stop
			s.rest_yaw=hero.yaw
			Yard.did("checkpoint")
	if hero.floor_at==s.nest and not s.won.has("Nest") and flare<=0 and not hero.carrying:
		hint="Find Pip   /   SELECT   Chime book"
	if not s.won.has("Nest"):
		if not hero.carrying and p.distance_to(s.chick.position)<2.1:
			hint="X   Scoop up Pip"
			if use:
				hero.carrying=true
				s.chick.hide()
				Yard.did("take")
				Yard.did("carry")
				say("Pip wants Nana")
				effect("prize",p+Vector3.UP)
				use=false
		elif p.distance_to(s.mother.position)<2.45:
			if hero.carrying:
				hint="X   Tuck Pip in"
				if use:
					hero.carrying=false
					Yard.did("put down")
					Yard.did("helped")
					Yard.did("come back with it")
					earn("Nest")
			elif flare<=0:
				hint="X   Ask Nana"
				if use:
					say(["Pink seeds sing in eights.","See the planks? Don't stop!","The cannon likes high shots.","Four different chimes will do."][tip%4],2.55)
					tip+=1
					Yard.did("talk")
	if s.shell and not hero.riding and p.distance_to(s.shell.position)<2.25:
		hint="X   Shell skate"
		if use:
			hero.riding=true
			Yard.did("ride")
	if p.distance_to(s.gun.position)<2.1:
		hint="X   Load cannon"
		if use:
			hero.put(s.gun.position+Vector3.UP*1.65,null,atan2(s.gun.position.x,s.gun.position.z))
			hero.cannon=true
			hero.pitch=0.47
			Yard.did("prepare")
	if s.peak.visible and p.distance_to(s.peak.position)<1.85:
		s.peak.hide()
		Yard.did("take")
		earn("Summit")
	if hero.floor_at==s.crown: s.clock=-1
	if hero.floor_at and hero.floor_at.kind=="flume" and s.clock<0 and not s.won.has("Race"):
		s.clock=s.limit
		Yard.did("race")
	if s.clock>=0 and not s.won.has("Race"):
		s.clock=maxf(0,s.clock-dt)
		if hero.floor_at==s.finish:
			if s.clock>0:
				Yard.did("in time")
				earn("Race")
			else: say("Time up! Try again")
			s.clock=-1
	if hero.floor_at==s.finish:
		hint="X   Back to summit"
		if use:
			hero.put(s.crown.rest,s.crown)
			Yard.did("portal")
	if p.distance_to(s.bird.position)<3.65 and not hero.grip and s.won.has("Clatter"): hint="Jump and hold X for a ride"
	if hero.floor_at:
		match hero.floor_at.kind:
			"bough": hint="Jump and hold X to grab the mesh"
			"lift": hint="Steer with your weight"
			"sand":
				if not hero.riding: hint="Sinking! Jump!"
			"peak":
				if s.won.has("Summit") and not s.won.has("Race"): hint="The slide starts the clock"
	if hero.floor_at==s.cage and s.lid.visible:
		hint="Jump, then ZL to crack the lid"
	for t in s.tokens:
		if t.visible and p.distance_to(t.position+Vector3.UP*0.5)<1.28:
			t.hide()
			s.collected+=1
			effect("seed",t.position+Vector3.UP)
			Yard.treat("sound seed")
			Yard.did("find hidden")
			if s.collected==8: earn("Seed")
	clatter(dt)

func clatter(dt:float):
	var f:=isle.wild
	if f.mode=="out": return
	var delta:=hero.position-f.position
	var flat:=Vector3(delta.x,0,delta.z)
	var dist:=flat.length()
	var dir:=flat.normalized()
	var near:=dist<11 and absf(delta.y)<4
	f.clock-=dt
	f.flash-=dt
	if f.mode=="pounce":
		var up:=clampf(1.0-f.clock/0.68,0.0,1.0)
		f.position.y=f.home.y+sin(PI*up)*3.3
		if f.clock<=0:
			effect("slam",f.position)
			f.mode="rest"
			f.clock=1.04
			if dist<4.65 and hero.position.y<f.home.y+1.1: hero.hurt("drumbeat",dir*8.7)
		return
	if f.mode=="fall":
		f.vel.y-=27.0*dt
		f.position+=f.vel*dt
		if f.position.y<f.home.y-4.5:
			f.mode="out"
			f.hide()
			Yard.did("down a foe")
			earn("Clatter")
		return
	if near and f.flash<=0 and hero.recoil<=0:
		var stomp:=dist<1.4 and delta.y>0.7 and delta.y<1.98 and hero.velocity.y< -1
		var heavy:bool=hero.clonk>0 and dist<4.1
		var slap:=hero.swing>0 and dist<2.5 and delta.y<2.25
		if stomp or heavy or slap or (dist<1.74 and hero.slide>0 and delta.y<1.6):
			f.mode="stunned"
			f.hits+=1
			f.clock=0.82
			f.flash=0.45
			f.vel=-dir*(15.0+f.hits*2.0-Yard.hard*4.6+(6.0 if heavy else 0.0))
			if stomp:
				hero.velocity.y=9.0
				hero.slam=false
				Yard.did("stomp")
			Yard.did("hit")
			Yard.did("stun")
			effect("hit",f.position+Vector3.UP)
	if f.mode=="stunned":
		f.vel=f.vel.move_toward(Vector3.ZERO,dt*19)
		if f.clock<=0: f.mode="seek"
	elif f.mode=="wind":
		if f.clock<0:
			if isle.level==3 and f.hits>0 and f.hits%2==1:
				f.mode="pounce"
				f.hits+=1
				f.clock=0.68
				f.vel=Vector3.ZERO
				Yard.did("boss phase")
			else:
				f.mode="rush"
				f.clock=0.46
				f.vel=f.face*(10.2+4.0*Yard.hard)
	elif f.mode=="rush":
		if dist<1.72 and absf(delta.y)<1.44: hero.hurt("Clatter",f.face*9.0)
		if f.clock<=0:
			f.clock=0.8
			f.mode="rest"
	elif f.mode=="rest":
		f.vel=f.vel.move_toward(Vector3.ZERO,dt*45)
		if f.clock<=0: f.mode="seek"
	elif near:
		if f.mode=="sleep": Yard.did("chased")
		f.mode="seek"
		f.vel=f.vel.move_toward(dir*(2.36+2*Yard.hard),dt*18)
		f.face=dir
		if dist<4.7:
			f.mode="wind"
			f.clock=0.82-Yard.hard*0.31
			f.vel=Vector3.ZERO
	else:
		f.mode="sleep"
		f.vel=f.position.direction_to(f.home+Vector3(sin(clock),0,cos(clock))*1.55)*1.55
		f.face=f.vel.normalized()
	f.position+=f.vel*dt
	var offset:=f.position-f.home
	if offset.length()>isle.arena.radius-0.2:
		if f.mode in ["rush","stunned","rest"]:
			f.mode="fall"
			f.vel=offset.normalized()*2.5
		else: f.position=f.home+offset.limit_length(isle.arena.radius-0.3)

func target(key:String,obj,verb:="go",rad:=0.6)->Array:
	var at:Vector3=obj.global_position if obj is Node3D else obj
	var what:={"what":key,"at":obj,"verb":verb,"radius":rad}
	if verb=="use" and hero.position.distance_to(at)<1.99: what.press="x"
	return [what]

func wants()->Array:
	if end: return []
	if not isle.level:
		if count>=12: return target("Dawn bell",bell,"use")
		var i:=count/4
		return target(["Picture","Well","Door"][i],portals[i],"use")
	var s:=isle
	if s.won.size()>=4: return [{"what":"Home","press":"y"}]
	if hero.cannon: return [{"what":"Fire","at":s.mother,"press":"a"}]
	if not s.won.has("Nest"):
		if hero.carrying:
			if s.level==1 and hero.position.distance_to(s.perch.rest)<7 and hero.launch<=0:
				return target("Cannon",s.gun,"use")
			return target("Nana",s.mother,"use")
		return target("Pip",s.chick,"use")
	if not s.won.has("Clatter"):
		var f=s.wild
		var way:=target("Clatter",f,"hit")
		way[0].far=func(): return maxf(0,hero.position.distance_to(f.position)-1.45)+maxf(0,7.2-f.position.distance_to(f.home))*1.42
		return way
	if not s.won.has("Summit"): return target("Summit",s.peak,"take")
	if plan==s.level-1:
		if hero.floor_at==s.finish: return [{"what":"Retry","at":s.finish,"press":"x"}]
		return target("Flume",s.finish,"race")
	return target("Cage lid",s.lid.position+Vector3.UP*2.0,"break",0.15)

