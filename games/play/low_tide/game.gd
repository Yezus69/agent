extends "res://yard/game.gd"

const Town=preload("res://play/low_tide/town.gd")
const Pip=preload("res://play/low_tide/pip.gd")
const Marks=preload("res://kit/marks.gd")
const U=Vector3.UP
const F=Vector3.FORWARD
const E=Vector3.RIGHT
var town
var pip
var steps=[]
var stage=0
var tide=-1.8
var age=0.0
var limit=520.0
var open=false
var inside=""
var cargo=""
var key
var crank
var captain
var hud:Control
var message=""
var show_for=0.0
var cool=0.0
var flow=Vector3.ZERO
var district=""
var bare=false
var deed=1
var total=0
var earned={}
var finale=0.0
var victory=false
var port
var keeper
var box
var letter
var seal_color=""
var presses=[]
var chest_open
var destination
var pouring=0.0
var ferry
var chimed=false

func about()->Dictionary:
	return {"title":"Low Tide • The Last Ferry","minutes":8,"skills":[1,2,3,4,5,6,7,8,9,10],"steer":"camera",
	"buttons":{"a":"Jump / swim stroke / surface","b":"Dive","x":"Speak / take / use / climb"},
	"manual":"Pip is the new postie. Help the quays and ring the bell before the second tide runs out. Read the current errand and the place names. Walk with the left stick. Turn and look down with the right. A jumps. In water hold A to swim hard or rise, B to dive. Swim into yellow rungs or press X to climb. Mind the air bubbles, cold water, stinging jellies and the pull of the mill. Press X beside people, doors and objects. Keep the letter dry. Three rescues end your shift."}

func model(id:String,p:Vector3,h:float,kind:String,angle=0.0,flags={}):
	var n=Node3D.new()
	if !Lib.dark:
		var obj=Lib.make(id,h)
		n.add_child(obj)
		for item in obj.find_children("*","GeometryInstance3D",true,false):
			item.visibility_range_end=clampf(h*31,28,115)
		if Lib.has(obj,"idle"):Lib.play(obj,"idle")
	n.position=p
	n.rotation.y=angle
	add_child(n)
	if !kind.is_empty():
		Yard.thing(n,kind,flags if flags else {"use":true,"size":Vector3(.9,h,.9)})
	return n

func cube(parent,p,size,c):
	if Lib.dark:return
	var obj=MeshInstance3D.new()
	var m=BoxMesh.new()
	m.size=size
	var mat=StandardMaterial3D.new()
	mat.albedo_color=Color(c)
	m.material=mat
	obj.mesh=m
	parent.add_child(obj)
	obj.position=p
	return obj

func build(r:RandomNumberGenerator):
	bare=Yard.feel.get("bare",r.randf()<.5)
	town=Town.new()
	add_child(town)
	town.lay(self,r)
	var options=town.ring.filter(func(k):return k not in ["Post","Mill",town.last])
	var spots=town.shuffle(options)
	district=spots[0]
	var start_pos=town.point.Post
	var f=-town.out.Post
	captain=model("sushirestaurantkit/panda",start_pos+f*1.15,1.78,"Harbourmaster",town.yaw(-f))
	keeper=model("sushirestaurantkit/rabbit_grey",town.mill+town.axis,1.72,"Miller",town.yaw(-town.axis))
	key=model("modular_platformer/key",town.outer[district]+U*(Town.PIT+.25),.82,"Brass key",town.yaw(-town.out[district]),{"good":true,"use":true})
	Yard.spot("Key",key.position,1.4)
	Yard.road(district+" pool","Key","swim")
	crank=model("ship_wheel/ship_helm_019353da",town.mill+town.axis*2+U*Town.PIT,1.98,"Lock wheel",town.yaw(town.axis))
	box=model("modular_dungeon/chest",town.homes.Post+F*3,1.08,"Post chest",PI)
	letter=model("parcel",town.homes.Post+F*3+U*.7,.41,"Dispatch")
	letter.visible=false
	var lord=model("sushirestaurantkit/rabbit_grey",town.homes.Keep+F*2.7,1.75,"Warden",PI)
	ferry=model("ships/sail_ship",town.hub,9.6,"Ferry")
	ferry.visible=false
	task("brief",captain,"Post  /  Meet the captain","X   Speak")
	task("salvage",key,district+"  /  Dive for the brass key","X   Take key")
	task("return",captain,"Post  /  Bring back the key","X   Show key",true)
	task("mill",keeper,"Mill  /  Ask about the lock","X   Speak")
	task("inlet",Yard.spots.inlet.pos,"Mill  /  Dive by the outer ladder","",false,2.25)
	task("turn",crank,"Cellar  /  Turn the lock wheel","X   Open sluice")
	task("outlet",town.inner-U*5.8,"Swim through the open grate","",false,2.45)
	task("escape",town.mill-town.axis*7.6,"Mill  /  Climb to fresh air","",true,2.25)
	port=preload("res://play/low_tide/harbour.gd").new()
	add_child(port)
	port.setup(self,spots,r)
	business(spots)
	town.marsh()
	town.done(false)
	task("office",town.gate.Post,"Post  /  Enter the red office","X   Enter")
	task("unlock",box,"Use the brass key on the chest","X   Unlock")
	task("mail",letter,"Take the dispatch","X   Take letter")
	postal(r)
	task("stamp",destination,"Seal it with "+seal_color+" wax","X   Stamp",false,2.0)
	task("leave",town.homes.Post-F*5.5,"Exit with the letter","X   Go out")
	task("deliver",town.gate.Keep,"Keep  /  Deliver dry to the hall","X   Enter")
	task("hand",lord,"Give the warden the post","X   Deliver",true)
	task("home",town.homes.Keep-F*5.5,"Take the clapper to the bell","X   Go out")
	task("haven",town.mill-town.axis*7.7,"Mill  /  Reach the inner quay","",false,3.4)
	task("tower",town.rope-U*2.65,"Bell  /  Find the yellow ladder","X   Climb",false,1.9)
	task("ring",town.bell,"Fit the clapper and ring!","X   Ring bell",true,2.15)
	pip=Pip.new()
	add_child(pip)
	port.p=pip
	pip.start(self,start_pos-f*4,f)
	var style=r.randi()%5
	var side=r.randf_range(0,360)
	var mud=r.randf_range(.58,.93)
	if !Lib.dark:
		var ui=CanvasLayer.new()
		add_child(ui)
		hud=preload("res://play/low_tide/view.gd").new()
		ui.add_child(hud)
		hud.setup(self,style,side,mud)
		sound=preload("res://play/low_tide/sound.gd").new()
		add_child(sound)

var boy
var course=[]
var mile=0
var sprint=0.0
var race_time=0.0
var wheel
var finish
var sound

func business(spots):
	var kid=model("sushirestaurantkit/rabbit_with_pigtails",town.point[spots[1]],1.44,"Kit",town.yaw(town.out[spots[1]]))
	var pilot=model("sushirestaurantkit/rabbit_cyan_hair",town.point[spots[2]],1.66,"Pilot",town.yaw(town.out[spots[2]]))
	var race_start=spots[3]
	var start_index=town.ring.find(race_start)
	var direction=1 if town.r.randi()%2 else -1
	for i in 5:
		var idx=posmod(start_index+i*direction,8)
		var k=town.ring[idx]
		if i:
			var span=town.walks[posmod(idx-1,8) if direction==1 else idx]
			course.append((span[0]+span[1])*.5+U*span[3])
		course.append(town.point[k])
	boy=model("ultimate_animated_characters/chef_hat",course[0],1.58,"Baker's boy",town.yaw(town.out[race_start]))
	var goal=town.ring[(start_index+4)%8]
	finish=model("dungeon_remastered/barrel_large",course[-1]+town.out[goal].cross(U)*1.54,1.07,"Race drum")
	var goal_name=town.lock_land
	wheel=model("ship_wheel/ship_helm_019353da",town.handles,1.35,"Bridge winch",town.yaw(-town.lock_dir))
	var seal=model("sushirestaurantkit/rabbit",town.gate_end,1.73,"Toll keeper",town.yaw(-town.lock_dir))
	var jobs=town.shuffle(["cat","tow","gate","race"])
	var count=2+int(Yard.hard>.32)+int(Yard.hard>.72)
	if Yard.hard<.3 and town.r.randf()<.24:count=1
	for job in jobs.slice(0,count):
		match job:
			"cat":
				task("ask",kid,spots[1]+"  /  Meet Kit","X   Speak")
				task("cat",port.cat,"Rescue Soot on the barge","X   Scoop up",false,2.97)
				task("kit",kid,"Bring Soot back to Kit","X   Give cat",true)
			"tow":
				task("pilot",pilot,spots[2]+"  /  Find the pilot","X   Speak")
				task("take_rope",port.skiff,"Swim to the loose skiff","X   Take rope",false,2.9)
				task("mooring",port.wharf-U*2.85,"Tow it to the yellow rungs","X   Tie off",true,2.46)
			"race":
				task("race",boy,race_start+"  /  Race the baker's boy","X   Start")
				task("win",course[-1],"Beat him to "+goal+" square!","",true,2.9)
			"gate":
				task("winch",wheel,goal_name+"  /  Turn the lock winch","X   Raise bridge")
				task("gate",seal,"Reach Toll while the bridge is up","X   Claim pass",true,2.26)
	limit=lerpf(610,436,Yard.hard)-maxi(0,3-count)*37

func clocks(d):
	town.locks(d)
	if steps[stage].id=="gate" and town.duty<=0:
		say("Too late! Turn the winch again.")
		seek("winch")
	if sprint<=0:return
	sprint-=d
	var end=course[mile]
	var delta=end-boy.position
	boy.rotation.y=town.yaw(delta)
	boy.position=boy.position.move_toward(end,d*race_time)
	if boy.position==end:
		mile+=1
		if mile>=course.size():
			sprint=0
			boy.position=course[0]
			say("He won! Meet him for a rematch.")
			seek("race")
			if !Lib.dark:Lib.play(boy.get_child(0),"idle")
	
func postal(r):
	seal_color="red" if r.randf()<.5 else "blue"
	chest_open=model("modular_dungeon/chest_gold",box.position,1.12,"",PI)
	chest_open.visible=false
	for i in [-1,1]:
		var at=town.homes.Post+E*i*3.57+U*.86
		var name_="red" if i==-1 else "blue"
		var press=Node3D.new()
		add_child(press)
		press.position=at
		presses.append(press)
		if name_==seal_color:destination=press
		Yard.thing(press,name_+" seal",{"use":true})
		if !Lib.dark:
			var maker=preload("res://kit/items_make.gd").new()
			maker.color=Color("bb2726" if i==-1 else "265bb8")
			maker.box("wood",U*.095,Vector3(.86,.19,1.06))
			maker.color=Color("ffd670")
			maker.tube("gold",U*.19,U*.33,.36)
			maker.tube("metal",U*.33,U*.71,.13)
			maker.color=Color("bb2726" if i==-1 else "265bb8")
			maker.ball("paint",U*.75,.24)
			press.add_child(maker.node())

func task(tag,at,title,action="",last=false,reach=1.9):
	steps.append({"id":tag,"at":at,"title":title,"action":action,"last":last,"reach":reach,"deed":total+1})
	if last: total+=1

func pos(step):
	return step.at.global_position if step.at is Node3D else step.at

func say(s,t=2.4):
	message=s
	show_for=t

func end(won):
	if finale>0:return
	finale=4.6 if won else 3.0
	victory=won
	say("THE FERRY IS HOME" if won else "MISSED THE FERRY",3.0)

func complete(s):
	var id=s.id
	deed=s.deed+int(s.last)
	if !earned.has(id):
		earned[id]=true
		Yard.gain(1.0/steps.size(),s.title)
	if s.last:
		Yard.heal(.23)
		Yard.did("checkpoint")
	match id:
		"brief":
			Yard.did("talk")
			say("Captain   •   Dive under the casks at "+district+"!",4.0)
		"salvage":
			key.visible=false
			cargo="key"
			Yard.did("take")
		"return":
			Yard.did("come back with it")
			say("Captain   •   Remember the "+seal_color+" seal!",4)
		"mill":
			Yard.did("talk")
			say("Miller   •   Open the grate and swim through!",3.4)
		"turn":
			open=true
			town.arch.collision_layer=0
			Yard.did("turn knob")
			say("Lock open! Swim on.",1.3)
		"outlet":Yard.did("hidden way")
		"ask":
			Yard.did("talk")
			say("Kit   •   Soot's on that raft!")
		"cat":
			s.at.visible=false
			cargo="cat"
			Yard.did("carry")
		"kit":
			port.cat.position=s.at.position+port.shore*.85
			port.cat.visible=true
			cargo="key"
			Yard.did("put down")
			Yard.did("come back with it")
		"race":
			mile=1
			race_time=lerpf(2.19,4.44,Yard.hard)
			sprint=200
			if !Lib.dark:Lib.play(boy.get_child(0),"run",.15,1.45)
			say("Baker   •   Any route. Go!")
			Yard.did("race")
			Yard.did("choose the way")
		"win":
			sprint=0
			if !Lib.dark:Lib.play(boy.get_child(0),"cheer")
			Yard.did("outplay")
			say("You beat him!")
		"winch":
			town.duty=lerpf(25,12,Yard.hard)
			say("Toll   •   Swim to the yellow rungs!")
			Yard.did("timed switch")
			Yard.did("turn knob")
		"gate":
			say("Toll   •   A pass for the ferry.")
			town.duty=0
			Yard.did("in time")
			Yard.did("talk")
		"pilot":
			Yard.did("talk")
			say("Pilot   •   My skiff broke loose!")
		"take_rope":
			cargo="skiff"
			Yard.did("take")
		"mooring":
			port.tied=true
			cargo="key"
			Yard.did("tie")
		"office","deliver":
			inside="Post" if id=="office" else "Keep"
			pip.put(town.homes[inside]-F*4,F)
			Yard.did("open")
		"leave","home":
			pip.put(town.gate[inside]+town.out[inside],town.out[inside])
			inside=""
		"unlock":
			Yard.did("chest")
			Yard.did("unlock")
			letter.visible=true
			box.visible=false
			chest_open.visible=true
		"mail":
			letter.visible=false
			cargo="letter"
			Yard.did("carry")
		"stamp":
			Yard.did("prepare")
			pouring=.62
			say("Sealed for the warden.")
		"hand":
			cargo="clapper"
			Yard.did("trade")
			say("Warden   •   The bronze tongue is yours!")
		"tower":
			if pip.position.y<5:pip.ascend({"p":town.rope-town.axis*.45,"n":town.axis,"h":6.0})
		"ring":
			ferry.visible=true
			if !Lib.dark:
				Lib.play(pip.skin,"cheer")
				Marks.burst(self,pip.position+U*2,"stars",2.1)
			Yard.did("in time")
			end(true)
	if sound:sound.play_sound("bell" if id=="ring" else "lap" if s.last else "click")
	if s.action:
		cool=.38
		pip.act=.36
		Marks.burst(self,pip.position+U,"stars",.56)
	stage+=1

func respawn():
	if cargo=="letter":rewind()
	if cargo=="skiff":
		cargo="key"
		seek("take_rope")
	if steps[stage].id in ["outlet","escape"]:seek("inlet")
	if inside: pip.put(town.homes[inside],F)
	else: pip.put(pip.safe,F)

func seek(id):
	for i in steps.size():
		if steps[i].id==id:
			stage=i
			return

func rewind():
	cargo=""
	say("Ink washed away! Get a fresh copy.")
	letter.visible=true
	seek("office")

func ready_for(s):
	var delta=pos(s)-pip.position
	if s.id=="haven" and pip.position.distance_to(town.hub)<8:return true
	if s.id=="tower" and pip.position.y>5 and pip.position.distance_to(town.bell)<5:return true
	if s.id=="tower":return pip.wet and absf(delta.y)<1.75 and Vector2(delta.x,delta.z).length()<1.4
	if s.id=="mooring":
		return delta.length()<2.46 and Vector2(port.skiff.position.x-port.wharf.x,port.skiff.position.z-port.wharf.z).length()<4.55
	if s.id=="salvage":return pip.deep and delta.length()<1.85
	if s.id=="turn":return pip.deep and delta.length()<2.62
	return delta.length()<s.reach

func wants()->Array:
	if stage>=steps.size() or finale>0:return []
	var s=steps[stage]
	var result={"what":s.id,"at":s.at,"verb":s.action if s.action else "go","radius":s.reach*.6}
	if ready_for(s) and s.action: result.press="x"
	return [result]

func physics(d):
	port.update(d)
	clocks(d)
	var s=steps[stage]
	if s.id=="unlock" and earned.has("unlock"):
		stage+=1
		return
	pip.frozen=pip.position.distance_squared_to(town.point.Rime)<320
	flow=(town.mill-pip.position)*Vector3(1,0,1)
	if flow.length()<18:flow=flow.normalized()*.7 if !open else -town.axis*.65
	else:flow=E*.14*sin(age*.3)
	pip.move(d)
	if pip.dead>0 or pip.climb>0:return
	if s.id=="stamp" and Input.is_action_pressed("x") and cool<=0 and !ready_for(s):
		for press in presses:
			if press!=destination and press.position.distance_to(pip.position)<2:
				say("That wax is for a different house!")
				cool=.72
	if cargo=="letter" and pip.wet:
		rewind()
		return
	if s.id=="tower" and pip.position.y>5 and pip.position.distance_to(town.bell)<5:
		complete(s)
		return
	if ready_for(s) and (!s.action or cool<=0 and Input.is_action_pressed("x")):
		complete(s)

func _physics_process(d):
	if !pip or Yard.ended:return
	if finale>0:
		finale-=d
		if victory: arrival()
		if hud:hud.queue_redraw()
		if finale<=0:Yard.over(victory)
		return
	age+=d
	tide=-1.75-1.04*cos(age*TAU*2/limit)
	show_for-=d
	cool-=d
	if open:town.arch.position.y=move_toward(town.arch.position.y,-13.2,4*d)
	physics(d)
	for heart in town.marsh_hearts:
		if !heart.visible:continue
		heart.rotation.y=age*1.72
		if Yard.health<1 and pip.position.distance_squared_to(heart.position)<2.4:
			heart.visible=false
			Yard.heal(.33,"Lotus heart")
			Yard.treat("Lotus heart")
			Marks.burst(self,heart.position,"stars")
			say("A warm heart!",1.6)
	pip.camera(d)
	if age>=limit:end(false)
	if hud:
		sound.movement(pip,d)
		if pouring>0:
			pouring=maxf(0,pouring-d)
			destination.scale.y=1.0-.52*sin(PI*pouring/.62)
		hud.update_view()


func arrival():
	var t=4.6-finale
	var side=town.axis.cross(U)
	var dock=town.hub+side*9.2
	town.gong.rotation.z=sin(t*4.2)*1.15*exp(-t*.39)
	if t>1.48 and !chimed:
		if sound:sound.play_sound("bell",-4,.82)
		chimed=true
	var f=smoothstep(0,4.6,t)
	ferry.position=dock+town.axis*(12-12*f)+U*(tide-1.18+.09*sin(t*3))
	ferry.rotation.y=town.yaw(-town.axis)
	pip.cam.position=town.hub+town.axis*(14+6*f)+side*(.8+9*f)+U*(9+6*f)
	pip.cam.look_at(town.bell.lerp(dock+U*2,.18+.44*f))
