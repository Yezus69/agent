extends "res://yard/game.gd"

const Art = preload("res://play/grand_workshop/art.gd")
const Dial = preload("res://play/grand_workshop/dial.gd")
const NAMES = ["KEEL", "SPRING", "COG", "LEFT WING", "RIGHT WING", "MASK", "CROWN", "FUSE", "KEY"]
const PETS = ["Parcel Owl", "Lumen Bee", "Chime Hare"]
const COLORS = ["f45e36", "f6ad28", "339ccf", "87ba4b"]
const DYES = ["Poppy", "Honey", "Lake", "Pear"]
const JOBS = ["Carry my letters past the cliffs!", "Light the way for the night fleet!", "Ring the morning bell at the port!"]
const TOOLS = ["DRILL", "PLIERS", "SPANNER", "GLUE", "GLUE", "DRIVER", "SPANNER"]
const ZERO = Vector3.ZERO
const UP = Vector3.UP

var body: CharacterBody3D
var cam: Camera3D
var look := Vector2(0, -0.12)
var pace := 0.0
var eye: Transform3D
var elapsed := 0.0
var time_left := 600.0
var hurt_time := 0.0
var theme := 0
var pet := 0
var dye := 0
var measure := 0
var pattern := []
var racks := []
var stock := []
var bench: Node3D
var saw: Node3D
var panel: Node3D
var patron: Node3D
var cat: Node3D
var key: RigidBody3D
var bobbins := []
var offcut: RigidBody3D
var frame: Node3D
var spark: Node3D
var room := Vector2()
var annex := []
var spawn: Vector3
var art
var hud
var peek := false
var toast := ""
var say_for := 0.0
var focus: Node3D
var aim: Node3D
var mode := "walk"
var ease := 0.0
var page := false
var contract := false
var rack := 0
var cursor := 0
var in_hand := -1
var fitted := [-1,-1,-1,-1,-1,-1,-1]
var loose := [false,false,false,false,false,false,false]
var recorded := {}
var prepared := false
var outage := false
var fuse_done := false
var dark_at := 0.0
var paw := -1.0
var key_down := false
var painted := false
var glue := 0.0
var dry := 0.0
var trial := false
var repair := -1
var job := 0
var angle := 0.0
var mark := 0.0
var grip := 0.0
var depth := 0.0
var heat := 0.0
var charge := 0.0
var press_delay := 0.0
var tested := 0.0
var stroke := 0.0
var mixing := 0
var grade := 0
var dirty := -1
var old_hand := -1
var tick := 0
var skip_hold := 0.0
var return_hold := 0.0
var cut_grade := 0
var cut_length := 0.0

func about() -> Dictionary:
	return {"title":"Bellwind • The Aeronaut's Workshop",
	"manual":"Make the flying clockwork animal on the order before the last airship leaves. Move with the left stick. Look with the right. X reads the order, pulls drawers, takes or sets a part. Y checks your pattern again. A or the stick moves the hand along a drawer. Match the stamped numbers. Hold B to back out or send stock back. Set the saw stop to the printed length. Turn parts with A or the stick. When the marks line up, squeeze ZL to brace and push, then work ZR while keeping your grip. Ease off when hot. Holding X can skip a fastener but it may fail the flight test. Jump live wires. The breaker needs the fuse on the sheet. Look on the floor if the key is missing. Paint, dry, wind and test. Pull out faulty joints with the pliers and replace them. Burns and shocks hurt. Two knockouts end the shift.",
	"buttons":{"x":"read / use / take / confirm","a":"jump / turn or select","zl":"grip and push","zr":"operate right tool","b":"back / return part","y":"show or fold pattern"},
	"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":8}

func pin(parent, p, yaw=0.0) -> Node3D:
	var n := Node3D.new()
	parent.add_child(n)
	n.position = p
	n.rotation.y = yaw
	return n

func collider(parent, p, size, yaw=0.0):
	var b := StaticBody3D.new()
	parent.add_child(b)
	b.position = p
	b.rotation.y = yaw
	shape(b, ZERO, size)
	return b

func shape(b, p, size):
	var c := CollisionShape3D.new()
	var q := BoxShape3D.new()
	q.size = size
	c.shape = q
	c.position = p
	b.add_child(c)

func prop(k, n, p) -> RigidBody3D:
	var b := RigidBody3D.new()
	add_child(b)
	b.freeze = true
	b.position = p
	b.collision_layer = 8
	b.collision_mask = 1
	shape(b, ZERO, Vector3(.23,.115,.16) if k != 8 else Vector3(.20,.065,.12))
	b.set_meta("grade",n)
	b.set_meta("type",k)
	Yard.thing(b, NAMES[k].to_lower()+" "+str(n), {"use":true,"size":Vector3(.3,.16,.2)})
	return b

func shuffled(a, r):
	var out := []
	while a.size(): out.append(a.pop_at(r.randi_range(0,a.size()-1)))
	return out

func station(p, yaw, wide, deep, high, title) -> Node3D:
	var n = pin(self,p,yaw)
	collider(n,Vector3(0,high/2,deep/2),Vector3(wide,high,deep))
	Yard.thing(n,title,{"use":true,"size":Vector3(wide,high,deep)})
	return n

func build(r: RandomNumberGenerator) -> void:
	Lib.style = "painted"
	theme = r.randi_range(0,3)
	pet = r.randi_range(0,2)
	dye = r.randi_range(0,3)
	measure = r.randi_range(24,40)
	time_left = 640 - 335 * Yard.hard
	for i in 8: pattern.append(r.randi_range(1,4))
	room = Vector2(r.randf_range(4.2,5.2),r.randf_range(5.1,6.3))
	var w := room.x
	var d := room.y
	var bx := r.randf_range(-w+3.14,w-3.14)
	bench = station(Vector3(bx,0,-d),0,4.0,1.38,.9,"flight bench")
	frame = pin(self, bench.position + Vector3(0,1.00,.82))
	patron = pin(self, Vector3(bx-1.42,0,-d+.5))
	cat = pin(self, bench.position + Vector3(1.36,.9,.719))
	key = prop(8,1,bench.position+Vector3(1.37,.949,1.22))
	for i in 2:
		var spool := RigidBody3D.new()
		spool.freeze=true
		spool.collision_layer=8
		spool.collision_mask=1
		shape(spool,ZERO,Vector3(.085,.129,.085))
		add_child(spool)
		spool.position=bench.position+Vector3(1.126+i*.459,.967,1.213)
		bobbins.append(spool)
	spark = pin(self,ZERO)
	Yard.thing(patron,"customer",{"good":true,"size":Vector3(.6,1.72,.5)})
	Yard.thing(cat,"Moth the cat",{"size":Vector3(.42,.45,.5)})
	Yard.thing(spark,"live cable",{"hurts":true,"size":Vector3(w*2,.2,.2)})
	Yard.thing(frame,"automaton",{"good":true,"size":Vector3(1.2,.82,.48)})
	collider(self,Vector3(0,-.13,0),Vector3(w*2+.2,.26,d*2+.2))
	for s in [-1,1]: collider(self,Vector3(0,2,s*(d+.12)),Vector3(w*2+.5,4,.24))
	var locations = []
	var saw_side := 1 if r.randf()>.5 else -1
	var hall = []
	for i in 5:
		var l := "loft"+str(i)
		hall.append(l)
		Yard.spot(l,Vector3(0,0,lerpf(-d+2.15,d-2.,i*.25)),2.8)
		for j in i: Yard.road(l,hall[j])
	for s in [-1,1]:
		var z := r.randf_range(.48,d-3.5)*(1 if r.randf()>.5 else -1)
		var length := r.randf_range(5.1,7.7)
		var half := 2.85
		annex.append([s,z,length,half])
		collider(self,Vector3(s*(w+length*.5),-.13,z),Vector3(length+.1,.26,half*2+.1))
		collider(self,Vector3(s*(w+length+.12),2,z),Vector3(.24,4,half*2+.4))
		var side := "sun" if s<0 else "wind"
		Yard.spot(side, Vector3(s*(w-.58),0,z),2.6)
		for h in hall: Yard.road(h,side)
		var hub := side+" store"
		Yard.spot(hub,Vector3(s*(w+length*.51),0,z),2.2)
		Yard.road(side,hub)
		for t in [-1,1]:
			collider(self,Vector3(s*(w+length-.57),.401,z+t*2.21),Vector3(.78,.812,.793))
			collider(self,Vector3(s*(w+.49),.39,z+t*2.22),Vector3(.57,.78,.58))
			var gap: float = d-half-t*z
			collider(self,Vector3(s*(w+.12),2,t*(d-gap*.5)),Vector3(.24,4,gap))
			collider(self,Vector3(s*(w+length*.5),2,z+t*(half+.12)),Vector3(length+.04,4,.24))
			locations.append([Vector3(s*(w+length*.47),0,z+t*half),PI if t==1 else 0.,hub])
		locations.append([Vector3(s*(w+length),0,z),-s*PI*.5,hub])
		locations.append([Vector3(s*w*.403,0,d),PI,hall[4]])
		var p := Vector3(s*w,0,-signf(z)*(d+half-absf(z))*.5)
		if s == saw_side: saw = station(p,-s*PI*.5,2.15,1.02,.91,"saw")
		else: panel = station(p,-s*PI*.5,1.68,.58,1.9,"breaker")
	offcut=RigidBody3D.new()
	offcut.freeze=true
	offcut.collision_layer=8
	offcut.collision_mask=1
	shape(offcut,ZERO,Vector3(.23,.14,.23))
	add_child(offcut)
	offcut.visible=false
	offcut.position=saw.to_global(Vector3(.381,1.027,.65))
	var spots = shuffled(locations,r)
	for k in 8:
		var a = spots[k]
		var c = station(a[0],a[1],2.5,1.05,1.12,NAMES[k]+" drawer")
		var line = shuffled([1,2,3,4],r)
		var tray = pin(c,Vector3(0,1.00,.36))
		racks.append({"node":c,"line":line,"tray":tray,"open":0.0})
		var name_ = "shelf"+str(k)
		Yard.spot(name_,c.to_global(Vector3(0,0,1.92)),1.65)
		Yard.road(a[2],name_)
		if a[2] == hall[4]:
			for h in hall.slice(0,4): Yard.road(h,name_)
		for i in 4:
			var b = prop(k,line[i],tray.to_global(Vector3((i-1.5)*.56,.08,0)))
			b.rotation.y = c.rotation.y
			stock.append(b)
	body = CharacterBody3D.new()
	add_child(body)
	body.collision_layer = 2
	body.collision_mask = 1
	shape(body,UP*.84,Vector3(.48,1.68,.48))
	spawn = bench.position+Vector3(0,.02,3.6)
	body.position = spawn
	Yard.me = body
	Yard.tall = 1.68
	cam = Camera3D.new()
	add_child(cam)
	cam.near = .025
	cam.fov = 68
	cam.current = true
	eye = Transform3D(Basis(Vector3.RIGHT,-.12),spawn+UP*1.56)
	cam.transform = eye
	var decoration_seed := r.randi()
	if not Lib.dark:
		art = Art.new()
		add_child(art)
		art.build(self,decoration_seed)
		hud = Dial.new()
		add_child(hud)
		hud.setup(self)
	update_stock()

func goal() -> int:
	if outage: return 7
	if repair>=0: return repair
	for k in 7:
		if fitted[k]<0: return k
	return 8

func acceptable(k:int) -> bool:
	var i = goal()
	return i==k or (repair<0 and ((i==1 and k==2) or (i==3 and k==4)) and fitted[k]<0)

func target(k:int) -> Node3D:
	if not contract or (repair>=0 and fitted[repair]>=0): return bench
	if k==8 and (not painted or in_hand>=0): return bench
	if k==8: return key
	if in_hand<0: return racks[k].node
	if k==7: return panel
	if k==0 and not prepared: return saw
	return bench

func at(n:Node3D) -> Vector3:
	if n==bench: return n.to_global(Vector3(0,1.26,1.0))
	if n==saw: return n.to_global(Vector3(0,1.,.74))
	if n==panel: return n.to_global(Vector3(0,1.38,.57))
	if n==key: return key.position
	return n.to_global(Vector3(0,1.25,.90))

func reach(n:Node3D) -> float:
	if n==key: return 1.55
	return 1.64 if n==bench else 1.45

func near(n:Node3D) -> bool:
	var v := at(n)-body.position
	return Vector2(v.x,v.z).length() < reach(n) and (n==key or n.to_local(body.position).z>.5) and body.position.y<.45

func choose() -> Node3D:
	var best := .64
	var hit: Node3D
	var list = [bench,saw,panel]
	if key_down and in_hand<0 and painted and goal()==8: list.append(key)
	for a in racks: list.append(a.node)
	for n in list:
		if near(n):
			var q := -cam.basis.z.dot((at(n)-cam.position).normalized())
			if n==key and q>.72: return n
			if q>best:
				hit = n
				best = q
	return hit

func gain(id:String, amount:float, why:String):
	if not recorded.has(id):
		Yard.gain(amount,why)
		recorded[id] = true

func message(t:String,secs:=1.7):
	toast=t
	say_for=secs

func enter(state:String,n:Node3D=null):
	mode=state
	ease=0.
	press_delay=.22
	if n: focus=n
	body.velocity=ZERO

func leave():
	look = Vector2(cam.rotation.y,cam.rotation.x)
	enter("walk")
	page=false

func hurt(amount:float,why:String):
	if hurt_time>0: return
	hurt_time=1.6
	Yard.hurt(amount,why)
	message(why)
	if Yard.health<=.001:
		Yard.died(why)
		if Yard.deaths>=2:
			Yard.over(false,why)
			return
		time_left-=22
		heat=0.
		body.position=spawn
		look=Vector2(0,-.12)
		leave()
		message("Back at the bench   -22s",2.)

func walk(dt:float):
	var turn := Input.get_vector("look_left","look_right","look_up","look_down")
	look.x-=turn.x*dt*3.9
	look.y=clampf(look.y-turn.y*dt*2.65,-1.19,1.08)
	body.rotation.y=look.x
	var move := Input.get_vector("left","right","forward","back")
	var dest := body.basis*Vector3(move.x,0,move.y)*(2.22 if in_hand>=0 else 3.15)
	var vel := body.velocity
	var next := Vector3(vel.x,0,vel.z).move_toward(dest,dt*(14. if body.is_on_floor() else 5.))
	next.y=vel.y-20*dt
	if body.is_on_floor() and Input.is_action_just_pressed("a") and press_delay<=0:
		next.y=5.85
	body.velocity=next
	body.move_and_slide()
	pace+=Vector2(next.x,next.z).length()*dt*3.5
	aim=choose()
	if Input.is_action_just_pressed("y") and contract:
		page=true
		enter("plan",bench)
	elif press_delay<=0 and Input.is_action_pressed("b") and in_hand>=0 and in_hand!=32:
		return_hold+=dt
		if return_hold>=.75: send_back()
	elif press_delay<=0 and Input.is_action_just_pressed("x") and aim:
		use(aim)

func send_back():
	in_hand=-1
	message("Returned to stock")
	Yard.did("put down")

func use(n:Node3D):
	if not contract:
		if n==bench:
			enter("plan",bench)
			page=true
			Yard.did("talk")
		else: message("Read the order at the bench first")
		return
	if n==key:
		in_hand=32
		key.freeze=true
		Yard.did("take")
		gain("key",.03,"recovered winding key")
		message("Key recovered")
		return
	if n==saw:
		if in_hand>=0 and in_hand<4 and not prepared:
			job=0
			begin("saw",saw)
			Yard.did("put down")
		else: message("Bring the uncut keel")
		return
	if n==panel:
		if outage and in_hand>=28 and in_hand<32:
			if grade!=pattern[7]:
				hurt(.24,"Wrong fuse rating")
				send_back()
			else:
				job=7
				begin("align",panel)
		else: message("Insert the rated fuse" if outage else "Breaker on")
		return
	if n==bench:
		if outage: message("No power")
		elif repair>=0 and fitted[repair]>=0:
			job=repair
			begin("remove",bench)
		elif in_hand==32:
			if glue>.01: message("Let the glue set")
			elif dry>.01: message("Paint drying   %d s"%ceili(dry))
			else:
				job=8
				begin("wind",bench)
		elif in_hand>=0:
			job=in_hand/4
			if not acceptable(job): message("Wrong part   Hold B to return")
			elif job==0 and not prepared: message("Cut to length at the saw")
			else: begin("align",bench)
		elif goal()==8 and not painted:
			if glue>0.:
				message("Waiting for wing glue",.65)
				return
			job=8
			begin("paint",bench)
		else: message("Bring the winding key" if painted else "Bring  "+NAMES[goal()])
		return
	for k in 8:
		if n!=racks[k].node: continue
		if in_hand>=0:
			message("B to return stock")
		else:
			rack=k
			cursor=0
			enter("drawer",n)
			Yard.did("open drawer")
			Yard.did("open")
		return

func browse():
	if press_delay>0:return
	var axis := Input.get_axis("left","right")
	if absf(axis)>.5 or Input.is_action_just_pressed("a"):
		cursor=posmod(cursor+(-1 if axis<-.5 else 1),4)
		press_delay=.22
	elif Input.is_action_just_pressed("x"):
		var i := rack*4+cursor
		grade=racks[rack].line[cursor]
		if i in fitted:
			message("Already installed")
			return
		in_hand=i
		if rack==0: prepared=grade==cut_grade
		Yard.did("take")
		Yard.did("carry")
		if grade==pattern[rack]:
			Yard.did("sort")
			if rack<7 and acceptable(rack): gain("pick"+str(rack),.02,"matched "+NAMES[rack])
			elif rack==7 and outage: gain("fuse",.02,"found rated fuse")
		message(NAMES[rack]+"   No. %d"%grade)
		leave()

func begin(state,n):
	enter(state,n)
	angle=0.
	mark=measure/50. if state=="saw" else .34+.09*((pattern[mini(7,job)]+job*3)%6)
	grip=0.
	depth=0.
	charge=0.
	heat=0.
	stroke=0.
	mixing=0
	if state=="align": Yard.did("come back with it")

func tolerance():
	return lerpf(.107,.045,Yard.hard) if mode!="saw" else .038

func aligned():
	return absf(angle-mark)<=tolerance()

func turning():
	return mode in ["align","saw","wind"]

func tighten(dt):
	var hand := Input.get_action_strength("zl")
	var wrench := Input.get_action_strength("zr")
	var shift := Input.get_axis("left","right")
	if Input.is_action_pressed("a"): shift=1.
	if mode=="paint" and depth==0.:
		if press_delay<=0 and (absf(shift)>.5 or Input.is_action_just_pressed("a")):
			mixing=posmod(mixing+(-1 if shift<-.5 else 1),4)
			press_delay=.23
		if Input.is_action_pressed("x"):
			if mixing==dye:
				depth=.01
				Yard.did("prepare")
			else: message("Check the paint swatch",.75)
		return
	if turning():
		if hand>.15 and aligned():
			grip=minf(1.,grip+hand*dt*2.65)
			depth=minf(1.,depth+hand*dt*1.14)
			if depth>=1.:
				Yard.did("turn knob")
				Yard.did("push")
				if mode=="wind":
					enter("test")
					tested=0.
					return
				if mode=="saw":
					cut_length=angle
					enter("cut")
				else:
					if job<7: gain("press"+str(job),.04,"seated "+NAMES[job])
					enter("tool")
				message("Click!",.72)
		else:
			if aligned() and depth>0: shift=0.
			angle=fposmod(angle+shift*dt*(.31 if mode=="saw" else .426),1.)
			grip=maxf(0.,grip-dt*.27)
			depth=maxf(0.,depth-dt*.06)
		return
	if mode=="tool" and job<7 and Input.is_action_pressed("x"):
		skip_hold+=dt
		if skip_hold>.85:
			finish_part(true)
			return
	else: skip_hold=0.
	if hand>0 or mode=="paint":
		grip=minf(1.,grip+dt*3.2*maxf(hand,.7))
	else: grip=maxf(0.,grip-dt*.28)
	if wrench>0 and grip>.18:
		charge=minf(1.,charge+dt*wrench*(.58+.42*grip)*(.29 if mode in ["cut","paint"] else .39))
		stroke+=dt*11*wrench
		heat+=dt*wrench*wrench*(.42+Yard.hard*.35)
		if heat>=1.:
			heat=.16
			grip=.0
			charge=maxf(0.,charge-.22)
			if mode=="paint" or (mode=="tool" and job in [3,4]): message("Overflow!   Ease off ZR",1.)
			else: hurt(.24,"Hot tool!  Ease off ZR")
	else:
		heat=maxf(0.,heat-dt*.9)
	if charge>=1.:
		match mode:
			"cut":
				prepared=true
				cut_grade=grade
				offcut.position=saw.to_global(Vector3((cut_length+.05)*.5,1.06,.659))
				offcut.rotation=saw.rotation
				offcut.visible=true
				offcut.freeze=false
				offcut.linear_velocity=saw.basis*Vector3(.576,1.,1.89)
				offcut.angular_velocity=Vector3(3.,-1.65,4.35)
				Yard.did("cut")
				gain("cut",.05,"cut keel to mark")
				message("Cut to length")
				leave()
			"paint":
				Yard.did("spread")
				painted=true
				dry=6.
				gain("paint",.06,"painted the shell")
				message("Let dry  •  Find the key")
				leave()
			"remove":
				Yard.did("tool on obstacle")
				dirty=repair
				fitted[repair]=-1
				loose[repair]=false
				in_hand=-1
				message("Socket clear")
				leave()
			"tool":
				if job==7:
					gain("fuse",.02,"found rated fuse")
					fuse_done=true
					outage=false
					in_hand=-1
					Yard.did("light")
					Yard.did("lever")
					gain("power",.05,"reset breaker")
					message("Power restored")
					leave()
				else: finish_part(false)

func finish_part(skip):
	fitted[job]=in_hand
	loose[job]=skip
	in_hand=-1
	if grade==pattern[job]: gain("pick"+str(job),.02,"matched "+NAMES[job])
	if not skip:
		if job in [3,4]: Yard.did("spread")
		Yard.did("craft")
		gain("fixed"+str(job),.04,"fastened "+NAMES[job])
		message(NAMES[job]+"   secured")
	else: message("Skipped fastener")
	if repair>=0: repair=-1
	if job in [3,4]: glue=34.+9.*Yard.hard
	leave()
	if not outage and not fuse_done and fitted.count(-1)<=4:
		outage=true
		dark_at=elapsed
		paw=0.
		enter("cat",bench)
		message("Short circuit!   Replace fuse",3.6)

func flight(dt):
	tested+=dt
	if tested<1.75:return
	if not trial:
		for k in 7:
			if loose[k] or stock[fitted[k]].get_meta("grade")!=pattern[k]:
				repair=k
				hurt(.20,"Test failed")
				message("Fault   •   "+NAMES[k]+"   Pull it out",3.)
				in_hand=-1
				tested=0.
				key.freeze=true
				key.position=bench.position+Vector3(.92,.966,1.17)
				key.rotation=Vector3(-PI*.5,0,0)
				for i in 7:
					stock[fitted[i]].transform=Transform3D(Basis.IDENTITY,bench.position+Vector3(0,1.,.82)+socket(i))
				leave()
				return
		trial=true
		Yard.did("lift")
	if tested>6.:
		Yard.did("in time")
		gain("flight",.05,"first flight")
		Yard.over(true,"Order delivered")

func world(dt):
	if not trial: time_left-=dt
	elapsed+=dt
	hurt_time=maxf(0.,hurt_time-dt)
	say_for=maxf(0.,say_for-dt)
	press_delay=maxf(0.,press_delay-dt)
	glue=maxf(0.,glue-dt)
	dry=maxf(0.,dry-dt)
	ease+=dt
	if time_left<=0.:
		Yard.over(false,"Missed the last flight")
		return
	if body.position.y< -3: hurt(1.,"Fell from the loft")
	if mode=="walk" and not outage and not fuse_done and in_hand<0 and time_left<(640-335*Yard.hard)*.48:
		outage=true
		dark_at=elapsed
		paw=0.
		message("Short circuit!   Replace fuse",3.)
	if paw>=0:
		paw+=dt
		cat.position.z=bench.position.z+.719+minf(paw,.9)*.37
		if paw>.84 and not key_down:
			key.freeze=false
			key.linear_velocity=Vector3(-1.17+.24*pet,.61,2.39+.15*theme)
			key.angular_velocity=Vector3(3,2,-1)
			key_down=true
			for i in 2:
				var b=bobbins[i]
				b.freeze=false
				b.linear_velocity=Vector3(-1.8+2.8*i,.78+float(i),1.49+i*.663)
				b.angular_velocity=Vector3(3.68,6.12*i,-10.)
	if key.position.y< -1: key.position=bench.position+Vector3(1,.4,2.)
	spark.visible=outage
	if outage:
		var phase := maxf(0.,elapsed-dark_at-1.8)*(1.65+Yard.hard*.75)
		spark.position=Vector3(0,.13,room.y-1.-fposmod(phase,room.y*2-2.))
		if mode in ["walk","plan"] and absf(body.position.x)<room.x and absf(body.position.z-spark.position.z)<.2 and body.position.y<.23:
			hurt(.19,"Jump the live arc!")

func view(dt):
	var b := Transform3D(Basis.from_euler(Vector3(look.y,look.x,0)),body.position+UP*(1.56+.017*sin(pace)))
	var fov := 68.
	if mode!="walk" and mode!="plan":
		var offset := Vector3(0,1.63,1.97)
		var pitch := -.32
		fov=48.
		if focus==bench:
			offset=Vector3(0,1.72,2.55)
			pitch=-.215
			if mode=="cat":
				offset=Vector3(1.33,1.49,2.57)
				pitch=-.205-.387*clampf((paw-.9)*2.,0.,1.)
			elif mode=="test":
				offset=Vector3(0,1.64,2.85+minf(tested,2.)*.31)
				pitch=lerpf(-.1,.12,clampf((tested-1.7)*.7,0.,1.))
			elif job<7:
				var p:Vector3 = socket(job)
				offset=Vector3(p.x*.83,1.68+p.y*.46,2.29)
				pitch=-atan2(offset.y-.94-p.y,offset.z-1.02)
		elif focus==saw:
			offset=Vector3(0,1.81,1.67)
			pitch=-.63
		elif focus==panel:
			offset=Vector3(0,1.55,1.83)
			pitch=-.235
		else:
			offset=Vector3(0,2.32,2.92)
			pitch=-.56
			fov=51.
		b=focus.transform*Transform3D(Basis(Vector3.RIGHT,pitch),offset)
	var rate:= 1.-exp(-dt*(10. if mode!="walk" or ease<.38 else 32.))
	eye=eye.interpolate_with(b,rate)
	cam.transform=eye
	cam.fov=lerpf(cam.fov,fov,rate)

func socket(k):
	return [Vector3(0,.17,0),Vector3(0,.215,.169),Vector3(0,.204,.288),Vector3(-.217,.32,0),Vector3(.217,.32,0),Vector3(0,.535,.01),Vector3(0,.72,.01)][k]

func drawn_tick():
	tick+=1
	return tick%3==0

func update_stock():
	for k in 8:
		var a=racks[k]
		if tick>0 and absf(a.tray.position.z-.36-a.open*.897)<.0001 and (in_hand<0 or k!=in_hand/4) and (old_hand<0 or k!=old_hand/4) and k!=dirty and k!=repair and mode!="test":continue
		a.tray.position.z=.36+a.open*.897
		for j in 4:
			var index:= k*4+j
			var b:RigidBody3D=stock[index]
			var turning_part := mode in ["tool","align"] and job==k and in_hand==index
			if turning_part and k==7:
				b.transform=panel.transform*Transform3D(Basis(Vector3.BACK,(angle-mark)*TAU if mode=="align" else 0.),Vector3(0,1.21,.75+.14*(1.-depth)))
			elif k<7 and (fitted[k]==index or turning_part):
				var p: Vector3 = socket(k)
				if turning_part: p.z+=.185*(1.-depth)
				var roll=(angle-mark)*TAU if turning_part and mode=="align" else 0.
				if repair==k and fitted[k]==index:
					p.z+=.165+charge*.2 if mode=="remove" else .17
					roll=-.55+.093*sin(elapsed*12.)
				b.transform=frame.transform*Transform3D(Basis(Vector3.BACK,roll),p)
			elif in_hand==index:
				b.transform=cam.transform*Transform3D(Basis(Vector3.UP,-.17),Vector3(.17,-.135,-.47))
			else:
				b.transform=a.tray.global_transform*Transform3D(Basis.IDENTITY,Vector3((j-1.5)*.56,.103,0))
			b.visible=a.open>.03 or in_hand==index or (k<7 and fitted[k]==index)
	old_hand=in_hand
	dirty=-1
	if in_hand==32:
		if mode in ["test","wind"]:
			key.transform=frame.transform*Transform3D(Basis(Vector3.BACK,-angle*TAU),Vector3(0,.205,.38))
		else:key.transform=cam.transform*Transform3D(Basis.IDENTITY,Vector3(.17,-.13,-.42))

func _physics_process(dt:float):
	if not body or Yard.ended: return
	world(dt)
	peek=mode not in ["plan","walk","test"] and Input.is_action_pressed("y")
	if not Input.is_action_pressed("b"): return_hold=0.
	elif mode not in ["walk","drawer","plan"]: return_hold+=dt
	match mode:
		"walk": walk(dt)
		"plan":
			if press_delay<=0 and (Input.is_action_just_pressed("x") or Input.is_action_just_pressed("a") or Input.is_action_just_pressed("y") or Input.is_action_just_pressed("b")):
				if not contract: gain("plan",.04,"accepted order")
				contract=true
				leave()
		"test": flight(dt)
		"cat":
			if paw>1.8:
				leave()
				look=Vector2(0,-.38)
		_:
			if press_delay<=0 and (return_hold>.75 or (mode=="drawer" and Input.is_action_just_pressed("b"))): leave()
			elif peek: pass
			elif mode=="drawer": browse()
			else: tighten(dt)
	view(dt)
	var rising=clampf((tested-.24)/1.28,0.,1.)
	var airborne=clampf((tested-1.75)*.84,0.,1.)
	frame.position=bench.position+Vector3(sin(tested*2.69)*.36*airborne,1.+rising*.115+(.694+sin(tested*5.)*.102)*airborne,.82+.4*airborne)
	frame.rotation.y=.48*sin(tested*2.2)*airborne
	if drawn_tick():
		for i in 8:
			var a=racks[i]
			a.open=move_toward(a.open,1. if rack==i and mode=="drawer" else 0.,dt*5.)
		update_stock()
	if art: art.chimes.update(self,dt)

func _process(dt):
	if art:
		art.animate(minf(dt,.1))
		hud.queue_redraw()



func wants() -> Array:
	if not body or Yard.ended: return []
	var k := goal()
	if in_hand>=0 and in_hand<28 and acceptable(in_hand/4): k=in_hand/4
	var n := target(k)
	var what :String = "fit "+NAMES[k]
	var p := at(n)
	var left := Vector2(body.position.x-p.x,body.position.z-p.z).length()
	var press := ""
	var verb := "take"
	var steps := 0
	var idle := mode in ["walk","drawer","plan","cat"]
	if not contract:
		what="order"
	elif repair>=0 and fitted[repair]>=0: what="extract "+NAMES[repair]
	elif k==8: what="wind up" if painted else "paint"
	elif k==0 and not prepared: what="cut keel"
	if idle:
		left+=1.-(-cam.basis.z).dot((p-cam.position).normalized())
		if near(n): press="x"
		if n in [bench,saw,panel]:
			if contract: left+=11.
			if k==8: left+=.5*(dry if painted else glue)
			verb="use"
		else:
			var dest=panel if k==7 else (saw if k==0 and not prepared else bench)
			var gap := p.distance_to(at(dest))
			if k<8: steps=posmod(racks[k].line.find(pattern[k])-(cursor if mode=="drawer" and rack==k else 0),4)
			if mode=="drawer" and rack==k:
				press="a" if steps else "x"
				left=0.
			left+=gap+11.5+steps*.41
		if mode=="drawer" and rack!=k: press="b"
		if mode=="plan": press="x"
		if in_hand>=0 and in_hand<32 and (not acceptable(in_hand/4) or grade!=pattern[in_hand/4]):
			press="b"
			what="return spare"
			left=maxf(0.,.75-return_hold)*5.
	else:
		p=at(focus)
		verb="use"
		if turning():
			var turn_left:=0. if aligned() else fposmod(mark-angle,1.)
			left=turn_left*3.+(1.-depth)*2.+6.2
			press="zl" if aligned() else "a"
		elif mode=="test":
			left=maxf(0.,6.-tested)
		elif mode=="paint" and depth==0:
			steps=posmod(dye-mixing,4)
			left=steps*.71+6.4
			press="a" if steps else "x"
		else:
			left=(1.-charge)*5.+(1.-grip)*1.1+maxf(heat-.7,0.)
			press="zl" if grip<.38 and mode!="paint" else "zr"
	return [{"what":what,"verb":verb,"at":p,"far":func():return left,"press":press}]

