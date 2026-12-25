extends "res://yard/game.gd"

const Abbey = preload("res://play/sunken_crypts/abbey.gd")
const Dead = preload("res://play/sunken_crypts/dead.gd")
const Marks = preload("res://kit/marks.gd")
const Knight = preload("res://play/sunken_crypts/knight.gd")
const U = Vector3.UP
var abbey
var hero
var sound
var cam:Camera3D
var scene
var enemies:=[]
var features:={}
var gates:={}
var done:={}
var loose:=[]
var bolts:=[]
var vigil:="Wakefire"
var souls:=0
var remains:=0
var grave:Node3D
var foe
var nearby:=""
var message:=""
var timer:=0.0
var time:=0.0
var lost:=0.0
var poison:=0.0
var venom:=0.0
var win:=0.0
var hoist:AnimatableBody3D
var ride:=0.0
var lift_level:=0.0
var lift_low:Vector3
var top_stop:Vector3
var lift_dest:=0.0
var ghost_wall:Node3D
var veil_at:Vector3
var flame_wait:=0.0
var camera_hit:=0.0
var next_wing:="Sun"
var buy_flask:=false

func about()->Dictionary:
	return {"title":"The Salt Vow","steer":"camera","minutes":8,"skills":[1,2,3,4,5,6,7,8,9,10],
	"buttons":{"b":"strike","zr":"heavy strike","r":"roll, hold to sprint","zl":"guard, tap into a blow to parry","a":"jump","y":"salt dart","x":"use, open or rest","d_down":"drink","l":"lock on","d_right":"switch weapon","d_up":"hone at a flame"},
	"manual":"The sea swallowed the abbey. Unbolt the Door of Names from inside and return to the first vigil. Gold and blue lights mark the two key wings. The round choir lock takes both keys. Cross bitter water on exposed stones. Work handles, search coffers and rest at fires with X. Rest heals and refills your flask but wakes the lesser dead. Drowned souls stay at your last fall. Pick them up before dying again. The caged founder sells flask space. Up at a fire spends one soul to mend both edges or gives a rough free grind when penniless. Right trades the swift sword for a longer, slower glaive. Move with the left stick and look with the right. L tracks a foe. B cuts and ZR smashes. Strike from behind or while the foe reels. Y casts a salt dart. The green bar is breath, spent on attacks, blocks, running, roll and jump. Lower your guard to recover. Raise ZL just as a cut arrives to parry. A clears a low sweep. Roll with R through a blow or hold it and run clear of a grab. Red blows break guard. Drink with Down while there is time. Watch for a second life."}

func build(r:RandomNumberGenerator):
	hero=Knight.new()
	hero.game=self
	body(hero,1.78,0.36,2,1|4)
	hero.floor_snap_length=0.46
	hero.floor_max_angle=0.93
	hero.floor_constant_speed=true
	Yard.me=hero
	Yard.tall=1.78
	cam=Camera3D.new()
	cam.near=0.09
	cam.far=86
	cam.fov=62
	add_child(cam)
	cam.current=true
	abbey=Abbey.new()
	add_child(abbey)
	abbey.raise_abbey(self,r)
	var side=Vector3.RIGHT*abbey.sign_x
	var cross=where("Fork")
	var start=where("Wake")
	var low=where("Landing")
	hero.position=start+Vector3.BACK*4.8+U*0.06
	feature("Wakefire","Rest at First Vigil",start+Vector3.BACK*2.6-side*2.5)
	feature("Choirfire","Rest at Choir Vigil",cross-side*3+Vector3.FORWARD*2.5)
	feature("Lowfire","Rest at Last Vigil",low+Vector3.BACK*2.2-side*2.8)
	feature("Smith","Buy a flask slot  /  6 souls",cross+side*3.68+Vector3.BACK*3.68,2.6)
	feature("Chain","Pull the counterweight",lift_low+Vector3.FORWARD*3.45)
	feature("Lock","Turn both keys",gates.Choir.position+Vector3.BACK*1.15,2.2)
	feature("Bolt","Unbolt the Door of Names",gates.Names.position+Vector3.FORWARD*1.05,2.25)
	feature("Drain","Drain the cistern",where("Sluice"))
	feature("Sun","Open the sun reliquary",where("Sun"))
	feature("Tide","Open the tide reliquary",where("Tide"))
	if abbey.rooms.has("Hush"):
		feature("Hush","Take the founder's steel",where("Hush"))
	if not abbey.sun_first: next_wing="Tide"
	grave=Node3D.new()
	add_child(grave)
	grave.visible=false
	Yard.thing(grave,"lost souls",{"good":true})
	for arm in [abbey.sun_arm,abbey.blue_arm,abbey.lower]:
		for id in arm:
			var p=where(id)
			if id=="Orra":
				spawn("Orra",p,"stand",r)
				continue
			var picks=["Beadle","Chanter","Widow","Drifter"]
			var k=picks[r.randi()%4]
			if id=="Sun0": k="Drifter"
			if id=="Sluice": k="Widow"
			if id==abbey.lower[0]: k="Beadle"
			var mode={"Drifter":"feign","Widow":"hang"}.get(k,"patrol")
			spawn(k,p+Vector3(r.randf_range(1.3,2.4),0,1.3),mode,r)
			if id=="Sun":
				spawn("Teeth",p+Vector3(-2.4,0,-1),"chest",r)
			elif r.randf()<0.26+Yard.hard*0.61:
				spawn(["Drifter","Widow","Chanter"][r.randi()%3],p+Vector3(-3.3,0,-1.5),"stand",r)
			if id in ["Sun0","Sluice",abbey.lower[0],"Tide",abbey.lower[-1]]:
				for j in 3:
					relic(p+Vector3(j*0.48-0.5,0.28,-0.92))
	spawn("Veyr",where("Throne")+Vector3.FORWARD*2,"stand",r)
	spawn("Drifter",cross-side*3.8+Vector3.BACK*1.5,"patrol",r)
	if not Lib.dark:
		scene=preload("res://play/sunken_crypts/scene.gd").new()
		add_child(scene)
		scene.start(self)
		if Yard.role=="human":
			sound=preload("res://play/sunken_crypts/voices.gd").new()
			add_child(sound)
			sound.play("toll")
	hero.view(0.0,true)

func cue(id,pitch:=1.0):
	if sound:sound.play(id,pitch)

func where(id)->Vector3:
	return abbey.rooms[id].p

func body(node,h,rad,layer,mask):
	var capsule=CapsuleShape3D.new()
	capsule.height=h
	capsule.radius=rad
	var hit=CollisionShape3D.new()
	hit.shape=capsule
	hit.position.y=h/2
	node.add_child(hit)
	node.collision_layer=layer
	node.collision_mask=mask
	add_child(node)

func slab(node,p,size):
	var shape=BoxShape3D.new()
	shape.size=size
	var col=CollisionShape3D.new()
	col.shape=shape
	col.position=p
	node.add_child(col)

func spawn(k,p,stance,r):
	var enemy=Dead.new()
	enemy.setup(self,k,p,stance,p+Vector3(-3.0,0,-2.5),r)
	enemies.append(enemy)

func relic(p):
	var n=RigidBody3D.new()
	n.position=p
	n.mass=0.7
	n.collision_layer=8
	n.collision_mask=9
	var s=SphereShape3D.new()
	s.radius=0.18
	var c=CollisionShape3D.new()
	c.shape=s
	n.add_child(c)
	add_child(n)
	loose.append(n)

func gate(id,p,d):
	var node=StaticBody3D.new()
	node.position=p
	node.basis=Basis.looking_at(d)
	slab(node,U*3.2,Vector3(6,6.4,0.46))
	add_child(node)
	Yard.thing(node,id+" door",{"use":true,"size":Vector3(6,6,0.5)})
	gates[id]=node
	if id=="Names":
		for k in [-1,1]:abbey.block(Vector3(k*2.25,0,-(p-abbey.frame.origin).length()-1.15),Vector3(1,3.46,1))

func open(id):
	return id=="" or gates[id].collision_layer==0

func raise_gate(id):
	gates[id].collision_layer=0
	Yard.did("open")

func lift(p,side):
	lift_low=p
	top_stop=p+Vector3.RIGHT*side*4.15+U*5.5
	hoist=AnimatableBody3D.new()
	hoist.sync_to_physics=false
	slab(hoist,Vector3.DOWN*0.25,Vector3(4.8,0.5,4.8))
	hoist.position=p
	add_child(hoist)
	Yard.thing(hoist,"chain lift",{"use":true,"size":Vector3(4.8,0.3,4.8)})
	abbey.frame=Transform3D(Basis(),top_stop)
	abbey.box(Vector3(side*0.05,-0.38,0),Vector3(3.6,0.38,6),abbey.stones)
	feature("Lift","Call or ride the lift",p,2.3)
	feature("Call","Call the lift",top_stop+Vector3.BACK*1.53,2.15)

func veil(p,d):
	ghost_wall=Node3D.new()
	ghost_wall.position=p
	ghost_wall.basis=Basis.looking_at(d)
	add_child(ghost_wall)
	veil_at=p
	Yard.thing(ghost_wall,"veil of dust",{"size":Vector3(6,5,0.2)})

func feature(id,label,p,radius=2.0):
	var node=Node3D.new()
	node.position=p
	add_child(node)
	Yard.thing(node,label,{"use":true,"good":true,"size":Vector3(1.0,1.4,1.0)})
	features[id]={"node":node,"text":label,"radius":radius}
	if id in ["Bolt","Lock","Lift"]:return
	var solid=StaticBody3D.new()
	node.add_child(solid)
	var col=CollisionShape3D.new()
	var cylinder=CylinderShape3D.new()
	cylinder.radius=1.03 if id=="Smith" else (0.62 if id.ends_with("fire") else 0.43)
	cylinder.height=2.45 if id=="Smith" else (0.87 if id in ["Sun","Tide","Hush"] else 1.48)
	col.shape=cylinder
	col.position.y=cylinder.height/2
	solid.add_child(col)

func choose():
	nearby=""
	var closest=10.0
	for id in features:
		if id in done and id!="Chain":continue
		if id=="Chain" and id in done and lift_level<0.1:continue
		var data=features[id]
		var dist=hero.position.distance_to(data.node.position)
		if dist<data.radius and dist<closest:
			nearby=id
			closest=dist

func mark(id,amount,why):
	if done.has(id):return
	done[id]=true
	Yard.gain(amount,why)
	cue("toll" if id in ["Rebirth","Lock","Chain","Orra","Veyr","Bolt"] else "glass")

func say(words,duration=1.75):
	message=words
	timer=duration

func fast():
	return hero.velocity.length()>3.0

func clear_line(a:Vector3,b:Vector3):
	var ray=PhysicsRayQueryParameters3D.create(a+U*1.05,b+U,1)
	return get_world_3d().direct_space_state.intersect_ray(ray).is_empty()

func action(id):
	if not id: return
	if id=="Chain" and "Chain" in done:
		lift_dest=0
		say("Lift descending")
		return
	if id.ends_with("fire"):
		if foe and foe.awake and foe.position.distance_to(hero.position)<6:
			say("Drive the dead away first")
			return
		vigil=id
		cue("hymn")
		flame_wait=0.6
		refresh()
		Yard.did("checkpoint")
		if not features[id].has("lit"): Yard.treat("rested")
		features[id].lit=true
		say("Flask filled  /  The dead rise")
		return
	match id:
		"Lift","Call":
			if not done.has("Chain"):
				say("Chained from below")
				return
			if id=="Call":
				lift_dest=5.5
				say("Lift at upper landing" if lift_level>5.48 else "Lift ascending")
			elif lift_level==lift_dest:
				lift_dest=5.5-lift_level
				ride=1.9
				cue("stone")
				Yard.did("lift")
				Yard.did("ride")
				Yard.did("short cut")
			return
		"Smith":
			Yard.did("talk")
			if souls>=6 and hero.slots<6:
				souls-=6
				hero.slots+=1
				buy_flask=false
				hero.gulps+=1
				Yard.did("buy")
				Yard.did("trade")
				Yard.treat("flask lined")
				cue("glass")
				say("One more draught  /  The founder bows")
			else:
				say("Full flask" if hero.slots==6 else "Six souls for another draught")
			return
		"Drain":
			mark(id,0.07,"drained the blue aisle")
			Yard.did("lever")
			say("The spine of stones lies bare")
		"Sun","Tide":
			if id=="Tide" and not done.has("Drain"):
				say("The sluice holds this lock")
				return
			if not done.has("Sun") and not done.has("Tide"): Yard.did("choose the way")
			mark(id,0.11,id+" key")
			if "Sun" in done and "Tide" in done and souls>=6 and hero.slots==3:buy_flask=true
			Yard.did("chest")
			Yard.did("take")
			say(id+" key recovered")
		"Hush":
			done[id]=true
			hero.blessed=true
			Yard.treat("tempered steel")
			Yard.did("find hidden")
			say("Founder’s steel  /  Both blades tempered")
		"Lock":
			if not done.has("Sun") or not done.has("Tide"):
				say("Two locks  /  Sun and Tide")
				return
			mark(id,0.1,"opened the choir")
			Yard.did("come back with it")
			Yard.did("unlock")
			raise_gate("Choir")
			say("The choir answers")
		"Chain":
			features.Chain.text="Call the lift down"
			mark(id,0.12,"released the chain")
			Yard.did("lever")
			raise_gate("Hoist")
			raise_gate("Chain")
			say("Lift freed  /  High choir open")
		"Bolt":
			if not done.has("Veyr"):
				say("The regent holds the bolt")
				return
			mark(id,0.07,"unbolted the Door of Names")
			raise_gate("Names")
			Yard.did("unlock")
			say("Take the drowned home")
	if scene:scene.use(id)
	spark(features[id].node.position+U,"magic")

func refresh():
	Yard.heal(1.0,"vigil")
	hero.refill()
	for enemy in enemies: enemy.reset()
	for b in bolts: b.node.queue_free()
	bolts.clear()
	foe=null
	hero.locked=null
	venom=0
	poison=0

func killed(e):
	Yard.did("down a foe")
	cue("hurt",0.52)
	souls+=8 if e.boss else (3 if e.kind=="Teeth" else 1)
	if e.boss:
		if e.kind=="Orra":
			mark("Orra",0.14,"silenced Orra")
			raise_gate("Grave")
		else:
			mark("Veyr",0.14,"put Veyr to rest")
		say(e.title+" falls",2)
	elif not e.scored:
		e.scored=true
		Yard.treat(e.title+" stilled")
	if foe==e: foe=null
	if hero.locked==e: hero.locked=null

func wound(e,dmg,move):
	hero.wound(e,dmg,move)

func impact(e):
	cue("stone" if e.boss else "swing",0.73)
	spark(e.position-e.basis.z*1.2,"dust")
	if e.action in ["toll","sweep"]:
		Marks.wave(self,e.position,e.reach,0.25)
		camera_hit=0.19

func spark(p,kind):
	if not Lib.dark: Marks.burst(self,p,kind)

func fire(e,dmg):
	cue("salt")
	var n=Node3D.new()
	add_child(n)
	var mine=e==hero
	var enemy=hero.target(13.0) if mine else hero
	var p=e.position+U*1.27
	var aim=(enemy.position+U*0.84-p).normalized() if enemy else -cam.basis.z
	n.position=p
	bolts.append({"node":n,"v":aim*(16 if mine else 6.2),"from":e,"victim":enemy,"dmg":dmg,"life":1.75})
	if scene:scene.shot(n,mine)

func missiles(dt):
	for i in range(bolts.size()-1,-1,-1):
		var b=bolts[i]
		b.life-=dt
		var p=b.node.position
		var end=p+b.v*dt
		if not get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(p,end,1)).is_empty():
			b.life=0
		b.node.position=end
		var e=b.victim
		if e and b.life>0 and end.distance_to(e.position+U*0.86)<(0.67 if e==hero else e.radius+0.49):
			if e==hero:
				wound(b.from,b.dmg,"bolt")
			else:
				e.suffer(b.dmg,b.v.slide(U).normalized(),false,true)
				Yard.did("hit")
			b.life=0
		if b.life<=0:
			spark(end,"magic")
			b.node.queue_free()
			bolts.remove_at(i)

func perish():
	lost=1.9
	cue("toll",0.62)
	buy_flask=false
	remains=souls
	souls=0
	grave.position=hero.position if hero.position.y>-11 else features[vigil].node.position
	grave.visible=remains>0
	hero.velocity=Vector3.ZERO
	hero.locked=null
	say("Lost to the tide",1.9)
	Yard.died("taken by the water" if venom>0 else "fell in the crypt")

func _physics_process(dt):
	time+=dt
	timer-=dt
	camera_hit=maxf(0,camera_hit-dt)
	flame_wait=maxf(0,flame_wait-dt)
	if Yard.ended:return
	if win>0:
		win-=dt
		if win<=0: Yard.over(true,"the drowned walked home")
	elif lost>0:
		lost-=dt
		if lost<=0:
			refresh()
			hero.position=features[vigil].node.position+U*0.12+Vector3.BACK*1.38
			hero.yaw=0
			hero.view(0,true)
	else:
		choose()
		if ride>0: ride-=dt
		if lift_level!=lift_dest:
			lift_level=move_toward(lift_level,lift_dest,dt*3.25)
			hoist.position=lift_low+U*lift_level
			features.Lift.node.position=hoist.position
		hero.tick(dt)
		for e in enemies: e.tick(dt,hero.position)
		missiles(dt)
		if not foe or foe.dead() or not foe.awake:
			foe=null
			var best=99.0
			for e in enemies:
				if e.awake and not e.dead() and e.position.distance_to(hero.position)<best:
					foe=e
					best=e.position.distance_to(hero.position)
		if abbey.wet(hero.position):
			venom=1.65
			poison+=dt
			if poison>0.36:
				poison=0
				Yard.hurt((0.045+Yard.hard*0.07) if done.has("Drain") else 0.34,"bitter water")
		else:
			venom=maxf(0,venom-dt)
			poison=0
		if ghost_wall and ghost_wall.visible and hero.position.distance_to(veil_at)<2:
			ghost_wall.visible=false
			Yard.did("hidden way")
			say("The wall is made of dust")
		if remains and hero.position.distance_to(grave.position)<1.75:
			souls+=remains
			remains=0
			grave.visible=false
			say("Souls reclaimed")
			Yard.treat("reclaimed souls")
		if hero.position.y < -14: Yard.hurt(1.0,"the deep")
		if Yard.health<=0: perish()
		if done.has("Bolt") and hero.position.distance_to(features.Wakefire.node.position)<2.5:
			mark("Home",0.06,"guided the drowned to the first fire")
			Yard.did("come back with it")
			win=2.8
			cue("hymn",1.5)
		hero.view(dt)
	if scene: scene.tick(dt)

func quest():
	if not done.has("Sun") and (next_wing=="Sun" or done.has("Tide")):return "Sun"
	if not done.has("Drain"):return "Drain"
	for id in ["Tide","Lock","Orra","Chain","Veyr","Bolt","Wakefire"]:
		if not done.has(id):return id
	return "Wakefire"

func lord(id):
	for e in enemies:
		if e.kind==id:return e
	return null

func wants()->Array:
	if lost>0 or win>0: return []
	var id=quest()
	if buy_flask and souls>=6 and id=="Lock":id="Smith"
	if done.has("Lock") and not features.Choirfire.has("lit") and not done.has("Orra"): id="Choirfire"
	if done.has("Chain") and not features.Lowfire.has("lit") and not done.has("Veyr"): id="Lowfire"
	if Yard.health<0.56 and hero.gulps and not lost and hero.mode!="drink":
		return [{"what":"drink","at":hero,"verb":"heal","press":"d_down"}]
	if nearby.ends_with("fire") and not foe and (hero.edge[0]<38 or hero.edge[1]<29) and (souls>0 or hero.edge[0]<26 or hero.edge[1]<26):
		return [{"what":"hone","at":hero,"verb":"mend","press":"d_up"}]
	if hero.edge[int(hero.glaive)]<=0 and hero.edge[int(not hero.glaive)]>0:
		return [{"what":"change weapon","at":hero,"verb":"equip","press":"d_right"}]
	var enemy=foe
	if not enemy and id in ["Orra","Veyr"]:enemy=lord(id)
	if enemy:
		return [{"at":enemy,"what":"defeat "+enemy.title,"verb":"fight","radius":1.6,
			"far":func():return maxf(0,hero.position.distance_to(enemy.position)-1.75)+3.1*(enemy.hp+(enemy.full if enemy.kind=="Veyr" and enemy.phase==0 else 0.0))}]
	var node=features[id].node
	var w={"at":node,"what":id,"verb":"use","radius":1.35}
	if id!="Wakefire" and nearby==id:w.press="x"
	return [w]
