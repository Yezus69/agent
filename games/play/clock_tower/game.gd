extends "res://yard/game.gd"

const Runner = preload("runner.gd")
const Art = preload("art.gd")
const HUD = preload("hud.gd")
const Watch = preload("watch.gd")
const LEVEL := 17.0
const RETURN := 7.2
const NAMES := ["Sun", "Tide", "Rose"]
const HUES := [Color("ffb438"), Color("35e4ff"), Color("ff6389")]
const UP := Vector3.UP
const FLAT := Vector3(1,0,1)

var art
var hero
var view: Camera3D
var rng: RandomNumberGenerator
var houses := []
var foes := []
var traps := []
var wheels := []
var gears := {}
var detours := []
var charts := []
var tick := 0
var first_step: Vector3
var on_spiral := false
var fall_ride := false
var elevator: StaticBody3D
var returning := false
var dock := 0
var rising := false
var home := 0
var checkpoint: Vector3
var crowns := 0
var roof: Vector3
var boss
var fighting := false
var clock := 0.0
var note := ""
var note_time := 0.0
var callout := ""
var count := 0
var tint := 0
var victory := 0.0

func about() -> Dictionary:
	return {
		"title":"The Thirteenth Bell",
		"manual":"The city is trapped at 11:59! Wind three clock trains and silence the regulator on the roof. Follow the gold chevrons round each storey to its glowing weight. Hold X to open its case and collect it. Look down for the matching chain below the high overlook. Bring the weight back with X, cross the open bridge and stand in the middle of the hoist. Your satchel and winding work survive a fall. Look around with the right stick. Take running jumps, ride the spinning gears and wait for pistons to line up. Avoid the swinging brass, gusts, hot grates, sentries and diving birds. Green crystals mend wounds. B swings the hammer, R dodges through danger. On the roof, jump over waves, dodge red marks and strike when the eye opens.",
		"buttons":{"a":"jump","b":"swing hammer","x":"take or hang a weight","r":"dodge"},
		"steer":"camera", "skills":[1,2,3,4,5,6,7,8,9,10], "minutes":7
	}

func build(r: RandomNumberGenerator) -> void:
	rng = r
	tint = r.randi_range(0,2)
	if not Lib.dark:
		art = Art.new()
		add_child(art)
		art.setup(self, r.randi(), tint)
	else:
		r.randi()
	var start := r.randi_range(0,3)
	var radius := r.randf_range(15.8,18.8) + 1.6 * Yard.hard
	if art: art.shell(radius)
	for j in 4:
		box(corner(j)*(radius+6.65)+UP*20,Vector3(6,70,6))
	var turns := [0,1,2]
	var spurs := []
	for j in 3:
		spurs.append([r.randi_range(0,1),r.randi_range(1,2)])
	var variety := ["gallery","gust","steam","gears","broken","bob","pistons","aviary","vault"]
	shuffle(turns)
	shuffle(variety)
	for i in 3:
		Yard.spots = {}
		charts.append(Yard.spots)
		var dir := 1 if r.randi()%2 else -1
		var kinds := variety.slice(3*i,3*i+3)
		kinds.insert(turns[i], "stairs" if i != 1 else "works")
		house(i, radius, start, dir, kinds,spurs[i])
		start = posmod(start + r.randi_range(1,3),4)
	Yard.spots = {}
	charts.append(Yard.spots)
	bridge_up(start, radius)
	change_floor(0)
	elevator = disk(Vector3.ZERO, 3.25)
	if art: art.hoist(elevator)
	Yard.thing(elevator,"chain hoist",{"good":true,"size":Vector3(6,0.3,6)})
	hero = Runner.new()
	add_child(hero)
	view = Camera3D.new()
	add_child(view)
	checkpoint = houses[0].base
	hero.start(self,checkpoint,houses[0].heading)
	if art:
		art.finish()
		var hud = HUD.new()
		hud.g = self
		add_child(hud)

func change_floor(index: int):
	# Each hoist landing has its own routes. Keep the old chart for falls.
	home = index
	Yard.spots = charts[home]
	Yard.here = ""

func shuffle(list: Array):
	for i in range(list.size()-1,0,-1):
		var j := rng.randi_range(0,i)
		var tmp = list[i]
		list[i] = list[j]
		list[j] = tmp

func flat(p: Vector3) -> Vector3:
	return p*FLAT

func spot(p: Vector3, rad:=1.65) -> String:
	count += 1
	var k := str(count)
	Yard.spot(k,p,rad)
	return k

func connect_to(prev: String, p: Vector3, mode:="walk", rad:=1.65) -> String:
	var k := spot(p,rad)
	Yard.road(prev,k,mode)
	return k

func anchor(p: Vector3) -> Node3D:
	var a := Node3D.new()
	add_child(a)
	a.position = p
	return a

func shape(at: Vector3, rot: Basis, mesh: Shape3D, offset:=Vector3.ZERO) -> StaticBody3D:
	var body := StaticBody3D.new()
	body.transform = Transform3D(rot,at)
	add_child(body)
	var c := CollisionShape3D.new()
	c.shape = mesh
	c.position = offset
	body.add_child(c)
	return body

func box(at: Vector3, size: Vector3, rot:=Basis.IDENTITY) -> StaticBody3D:
	var s := BoxShape3D.new()
	s.size = size
	return shape(at,rot,s)

func disk(at: Vector3, radius: float) -> StaticBody3D:
	var c := CylinderShape3D.new()
	c.height = 0.56
	c.radius = radius
	return shape(at,Basis.IDENTITY,c,-UP*0.28)

func floor_piece(p: Vector3, q: Vector3, width: float, style: String, trim:=true):
	var aim := Basis.looking_at(q-p)
	var length := p.distance_to(q)
	var t := Transform3D(aim,(p+q)*0.5)
	box(t*Vector3(0,-0.32,0),Vector3(width,0.64,length+0.025),aim)
	if art: art.floor_piece(t,width,length,style,trim)

func corner(a: int) -> Vector3:
	return [Vector3(1,0,1),Vector3(-1,0,1),Vector3(-1,0,-1),Vector3(1,0,-1)][posmod(a,4)]

func house(i: int, radius: float, start: int, dir: int, kinds: Array,spur: Array):
	var origin := UP*LEVEL*i
	var base := corner(start)*radius+origin
	var heading := (corner(start+dir)-corner(start)).normalized()
	var face := (origin-base).normalized()
	var h := {"climbed":false,"base":base,"heading":heading,"face":face,"taken":false,"hung":false,"latched":false,"lid":-1.0,"open":i>0,"level":i,"kinds":kinds,"spur":spur}
	houses.append(h)
	var width := 5.0 - 1.65*Yard.hard
	var a := base
	var first := spot(a,2.1)
	var path := first
	var weight_side := rng.randi_range(3,4)
	var y := origin.y
	for j in 5:
		var next := (corner(start+dir*(j+1))-corner(start+dir*j)).normalized()
		floor_piece(a-next*4.0,a+next*4.0,8,"court",false)
		if j == weight_side:
			h.weight = weight_body(a)
			Yard.thing(h.weight,NAMES[i]+" weight",{"good":true,"use":true,"size":Vector3(1,2,1)})
			if art: art.weight(h,i)
		if art: art.court(a,next,j,i)
		if j==4: break
		var kind: String = kinds[j]
		if kind in ["stairs","works"]: y += RETURN
		var b := corner(start+dir*(j+1))*radius+UP*y
		if kind in ["stairs","works"]: h.stair = b
		var out := flat(a+b).normalized()
		var outside := kind in ["aviary","broken","gust"]
		var mid := (a+b)*0.5
		var wall := mid + out*(-0.85 if outside else 6.1)
		wall.y = origin.y+3.9
		box(wall,Vector3(radius*2.0-(13.0 if outside else -8.0),17.0,1.5),Basis.looking_at(out))
		if not outside and kind not in ["vault","gallery"]:
			var pillar: Vector3 = flat(mid)-out*4.77+UP*(i*LEVEL)
			box(pillar+UP*4,Vector3(1.6,17,1.8),Basis.looking_at(out))
		if art: art.gallery(a,b,next,out,kind,i)
		path = gallery(path,a,b,next,out,width,kind,i)
		a = b
	var landing := base + face*8.25
	floor_piece(base+face*3.0,landing+face*2.2,5.8,"apron",false)
	h.hook = anchor(landing)
	Yard.thing(h.hook,NAMES[i]+" chain",{"good":true,"use":true,"size":Vector3(1.3,3,1.3)})
	var hook := connect_to(first,landing)
	Yard.road(path,hook,"drop",Callable(),false)
	var middle := landing.lerp(origin,0.48)
	var pin := spot(middle)
	var key := spot(origin,2.4)
	h.dock = key
	Yard.road(hook,pin,"door",func():return h.hung or h.open,false)
	if i>0: Yard.road(pin,hook,"door",Callable(),false)
	Yard.road(pin,key)
	var upper := spot(origin+UP*LEVEL,2.4)
	Yard.road(key,upper,"ride",func():return h.hung,false)
	var lock := landing+face*2.1
	floor_piece(lock,origin-face*2.7,4.6,"bridge")
	h.gate = box(lock+UP*2.65,Vector3(5.7,5.3,0.32),Basis.looking_at(face))
	Yard.thing(h.gate,"hoist gate",{"use":true,"size":Vector3(5,4,0.5)})
	if art: art.station(h,lock)
	if h.open:
		h.gate.collision_layer = 0
		h.gate.visible = false

func gallery(path: String, a: Vector3, b: Vector3, d: Vector3, out: Vector3, w: float, kind: String, i: int) -> String:
	var p := a+d*4
	var q := b-d*4
	var mid := (p+q)*0.5
	var length := flat(q-p).length()
	if kind in ["gears","pistons","works"]:
		var steps := 5 if kind=="works" else 4
		var pitch := length/steps
		var rad := pitch*0.5-0.48-0.45*Yard.hard
		var drift := rng.randf_range(0.35,0.85)+0.45*Yard.hard
		for k in steps:
			var top := p.lerp(q,(k+0.5)/steps)+out*(1 if k%2 else -1)*drift
			var body := disk(top,rad)
			var piston := kind=="pistons" or (kind=="works" and k%2==1)
			var rate := (1.05+Yard.hard)*(-1 if k%2 else 1)
			var wheel := {"body":body,"top":top,"rate":rate,"piston":piston,"phase":k*1.7,"size":0.38 if kind=="works" else 0.85}
			wheels.append(wheel)
			gears[body] = wheel
			Yard.thing(body,"piston" if piston else "gear",{"good":true,"size":Vector3(rad*2,0.5,rad*2)})
			if art: art.wheel(body,rad,piston)
			path = connect_to(path,top,"jump",rad*0.68)
	elif kind in ["broken","gust","aviary"]:
		var bend := out*rng.randf_range(4.75,6.4)
		var l := p.lerp(q,0.29)+bend
		var r := p.lerp(q,0.71)+bend
		w -= 0.55
		floor_piece(p-d*1.45,l+d*0.45,w,"outer")
		if kind=="broken":
			var gap := 0.88+0.74*Yard.hard
			floor_piece(l-d*0.8,mid+bend-d*gap,w,"outer")
			floor_piece(mid+bend+d*gap,r+d*0.8,w,"outer")
		else:
			floor_piece(l-d*0.8,r+d*0.8,w,"outer")
		floor_piece(r-d*0.45,q+d*1.45,w,"outer")
		path = connect_to(path,l)
		path = connect_to(path,r,"jump" if kind=="broken" else "walk")
		if kind=="gust": trap(mid+bend,d,"wind",out)
		if kind=="aviary" or (i>0 and kind!="broken"): watch(mid+bend,d,true)
	elif kind=="stairs":
		floor_piece(p,q,w+0.5,"stairs")
		for k in 3: path = connect_to(path,p.lerp(q,0.17+0.33*k))
	else:
		floor_piece(p,q,w,kind)
		var left := connect_to(path,p.lerp(q,0.17))
		path = connect_to(left,mid)
		path = connect_to(path,p.lerp(q,0.83))
		if kind in ["gallery","vault"]:
			var offset: float = 5.2+houses[i].spur[0]
			var spur := mid-out*offset
			var from := mid-d*length*0.29
			var to := mid+d*length*0.29
			var x := spur-d*3.6
			var z := spur+d*3.6
			floor_piece(from-out*1.86,x,2.7,"outer")
			floor_piece(x-d*1.15,z+d*1.15,3.05,"bridge")
			floor_piece(z,to-out*1.86,2.7,"outer")
			var alt := connect_to(left,x,"jump")
			alt = connect_to(alt,z)
			Yard.road(alt,path,"jump")
			var gem := anchor(spur)
			Yard.thing(gem,"repair crystal",{"good":true})
			detours.append({"reward":gem,"at":mid,"axis":d,"done":false,"chosen":false})
			if art: art.detour(gem)
		if kind in ["gallery","vault"] or (i>0 and Yard.hard>0.35): watch(mid,d,false)
		if kind=="steam" or kind=="bob":
			trap(mid-d*length*0.22,d,kind,out)
			trap(mid+d*length*0.22,d,kind,out)
	return connect_to(path,b,"jump" if kind in ["gears","pistons","works"] else "walk",2.0)

func bridge_up(start: int, radius: float):
	var origin := UP*(3*LEVEL)
	var last := spot(origin,2.0)
	var radial := corner(start).normalized()
	var a := origin+radial*(radius-2.0)
	first_step = a
	floor_piece(origin+radial*2.6,a,4.4,"bridge")
	last = connect_to(last,origin.lerp(a,0.55))
	last = connect_to(last,a)
	var delta := PI/6*(1 if rng.randi()%2 else -1)
	var flights := rng.randi_range(13,17)+roundi(2*Yard.hard)
	for i in flights:
		var b := origin+radial.rotated(UP,delta*(i+1))*(radius-2.0)+UP*1.1*(i+1)
		floor_piece(a-flat(b-a).normalized()*0.22,b+flat(b-a).normalized()*0.22,4.6-1.3*Yard.hard,"stairs")
		last = connect_to(last,b)
		if i in [4,9,12]: trap((a+b)*0.5,flat(b-a).normalized(),"steam",Vector3.ZERO)
		a = b
	roof = UP*a.y+flat(a).normalized()*rng.randf_range(-1.45,1.6)
	var inward := (roof-a).normalized()
	floor_piece(a-inward*0.7,roof-inward*6.6,4.6,"bridge")
	last = connect_to(last,roof-inward*7.6)
	connect_to(last,roof)
	var stage := disk(roof,8.4)
	var hull := CylinderShape3D.new()
	hull.height=3.3
	hull.radius=1.38
	shape(roof+UP*1.65,Basis.IDENTITY,hull).collision_layer=32
	if art: art.dial(stage)
	boss = watch(roof,Vector3.FORWARD,false,true)

func trap(at: Vector3, d: Vector3, kind: String, out: Vector3):
	var n := anchor(at)
	n.basis = Basis.looking_at(d)
	var t := {"node":n,"type":kind,"edge":out,"offset":rng.randf_range(0,TAU),"at":at}
	traps.append(t)
	Yard.thing(n,kind,{"hurts":true,"size":Vector3(4,2,1.4)})
	if art: art.hazard(t)

func watch(at: Vector3, toward: Vector3, flying: bool, final:=false):
	var f = Watch.new()
	add_child(f)
	f.spawn(self,at,toward,flying,final)
	foes.append(f)
	return f

func message(s: String):
	note = s
	note_time = 1.85

func wants() -> Array:
	if not hero or Yard.ended: return []
	if rising:
		return [{"what":"Ride to landing "+str(dock+2),"at":UP*LEVEL*(dock+1),"verb":"ride","radius":0.5}]
	if home<3:
		var h: Dictionary = houses[home]
		if not h.hung:
			var obj: Node3D = h.hook if h.taken else h.weight
			if not h.climbed and not h.taken:
				return [{"what":"Ascend "+NAMES[home]+" gallery","at":h.stair,"verb":"climb","radius":2.9}]
			var w := {"what":("Hang " if h.taken else "Take ")+NAMES[home]+" weight","at":obj,"verb":"use" if h.taken else "take","radius":1.45}
			if hero.position.distance_to(obj.position)<1.95: w.press="x"
			return [w]
		return [{"what":"Board hoist "+str(home+1),"at":UP*LEVEL*home,"verb":"ride","radius":1.55}]
	if not on_spiral:
		return [{"what":"Reach the spiral","verb":"climb","at":first_step,"radius":2.75}]
	return [{"what":"Break the regulator","verb":"attack","at":boss,"radius":2.4,
		"far":func():return maxf(0.0,hero.position.distance_to(boss.position)-2.4)+boss.hp*5.0}]

func _physics_process(dt: float):
	if hero==null or Yard.ended: return
	clock += dt
	tick += 1
	note_time -= dt
	callout = ""
	var p: Vector3 = hero.position
	for w in wheels:
		if w.piston:
			if tick%6!=0 and p.distance_squared_to(w.top)>121: continue
			w.body.position.y = w.top.y + w.size*sin(clock*w.rate+w.phase)
		elif art: w.body.get_child(1).rotation.y = clock*w.rate
	if rising:
		var lift := minf(dt*4.8,(dock+1)*LEVEL-elevator.position.y)
		elevator.position.y += lift
		hero.position.y = elevator.position.y+0.01
		if elevator.position.y >= (dock+1)*LEVEL-0.001:
			rising = false
			dock += 1
			change_floor(dock)
			Yard.did("ride")
			Yard.did("checkpoint")
			checkpoint = elevator.position
			if home<3:
				houses[home].open = true
				houses[home].gate.visible = false
				houses[home].gate.collision_layer = 0
			message(["","Second winding","Last winding","Climb to the dial"][home])
	if returning:
		elevator.position.y = maxf(home*LEVEL,elevator.position.y-dt*8.0)
		if elevator.position.y<=home*LEVEL:
			returning=false
			dock=home
	if not hero.dead and not rising:
		for path in detours:
			if path.done: continue
			if not path.chosen and (p.distance_to(path.at)<2.6 or p.distance_to(path.reward.position)<2.6):
				path.chosen=true
				Yard.did("choose the way")
			if p.distance_to(path.reward.position)<1.55:
				Yard.treat("repair crystal")
				Yard.heal(0.4,"repair crystal")
				message("Repaired")
				path.reward.visible=false
				Yard.forget(path.reward)
				path.done = true
				if art: art.take(houses[mini(home,2)])
		if home>0 and hero.is_on_floor() and p.y<home*LEVEL-5.0:
			hero.harm(0.13+0.16*Yard.hard,Vector3.ZERO,"long fall")
			change_floor(home-1)
			on_spiral=false
			Yard.did("hard landing")
			returning=true
			checkpoint=houses[home].hook.position
			message("Caught a ledge • Hoist returning")
		if home<3:
			var h: Dictionary = houses[home]
			if home>0 and not h.hung:
				if (h.open and p.distance_to(h.base)<4.2) or (not h.open and (p-h.hook.position).dot(h.face)>3.1 and p.distance_to(elevator.position)<7.0):
					h.open = not h.open
					h.gate.visible = not h.open
					h.gate.collision_layer = int(not h.open)
			if not h.hung:
				if not h.climbed and (p.distance_to(h.stair)<3.3 or p.distance_to(h.weight.position)<2.05):
					h.climbed=true
					Yard.did("climb")
					Yard.gain(0.04,"climbed "+NAMES[home]+" gallery")
				mechanism(h,p,dt)

			elif not returning and p.distance_to(elevator.position)<1.7 and hero.is_on_floor():
				rising = true
				Yard.did("lift")
		elif not on_spiral and p.distance_to(first_step)<3.2:
			if not fall_ride:
				Yard.gain(0.025,"reached the spiral")
				fall_ride = true
			on_spiral = true
		elif not fighting and p.distance_to(roof)<8.4:
			checkpoint = roof+flat(p-roof).normalized()*6.7
			fighting = true
			Yard.heal(1.0,"at the dial")
			Yard.gain(0.035 if fall_ride else 0.06,"reached the dial")
			fall_ride=true
			Yard.did("checkpoint")
		if p.y < maxf(-6.5,home*LEVEL-19.0) or flat(p).length()>36: hero.kill("fell into the city")
	for t in traps:
		if not art and p.distance_squared_to(t.at)>50: continue
		var cycle: float = clock*(1.9+Yard.hard*0.9)+t.offset
		var diff: Vector3 = p-t.at
		var phase := sin(cycle)
		var x: float = t.node.basis.x.dot(diff)
		var z: float = t.node.basis.z.dot(diff)
		if absf(diff.y)<2.0 and absf(x)<3.3:
			match t.type:
				"bob":
					if absf(z)<0.74 and absf(x-3.2*phase)<0.95: hero.harm(0.17+0.13*Yard.hard,t.node.basis.x*signf(cos(cycle)),"pendulum")
				"steam":
					if absf(z)<0.88 and diff.y<1.38 and phase>0.55: hero.harm(0.16+0.18*Yard.hard,-t.node.basis.z,"steam")
				"wind":
					if absf(z)<5.0:
						if hero.wind==Vector3.ZERO and not t.get("gust",false):
							Yard.did("wind")
							t.gust=true
						hero.wind = t.edge*(1.05+0.68*phase)*(1.0+Yard.hard)
		if art: art.move_trap(t,phase,cycle)
	for f in foes:
		if p.distance_squared_to(f.base)>256 and not f.boss and f.mode=="patrol":
			if tick%6==0: f.act(dt,p)
		else: f.act(dt,p)
	hero.move(dt)
	if art: art.animate(dt)
	if boss.hp<=0:
		victory += dt
		if victory>=1.2:
			Yard.gain(0.10,"struck midnight")
			Yard.over(true,"The thirteenth bell")

func weight_body(at: Vector3) -> RigidBody3D:
	var part := RigidBody3D.new()
	part.freeze=true
	part.position=at+UP*0.1
	part.mass=12.0
	part.axis_lock_linear_x=true
	part.axis_lock_linear_z=true
	part.lock_rotation=true
	part.collision_layer=8
	part.collision_mask=1
	var collider := CollisionShape3D.new()
	var s := CylinderShape3D.new()
	s.height=1.34
	s.radius=0.46
	collider.shape=s
	collider.position.y=0.67
	part.add_child(collider)
	add_child(part)
	return part

func mechanism(h: Dictionary,p: Vector3,dt: float):
	var obj: RigidBody3D = h.weight
	if h.latched:
		if obj.position.y<h.hook.position.y+0.23:
			h.hung = true
			crowns += 1
			h.gate.collision_layer = 0
			h.gate.visible = false
			Yard.forget(h.gate)
			Yard.gain(0.14,"hung the "+NAMES[home]+" weight")
			checkpoint = h.hook.position
			Yard.heal(0.35,"chain wound")
			Yard.did("weigh down")
			Yard.did("unlock")
			Yard.did("checkpoint")
			message("Chain wound • Hoist open")
			if art: art.take(h)
		return
	if h.lid>=0.0: h.lid = minf(1.0,h.lid+dt*2.8)
	if p.distance_to(h.hook.position if h.taken else obj.position)>=2.05: return
	callout = ("Hang " if h.taken else "Take ")+NAMES[home]+" weight"
	if h.lid<0: callout="Open weight case"
	if not Input.is_action_pressed("x"): return
	if h.taken:
		h.latched = true
		obj.position=h.hook.position+Basis.looking_at(h.face)*Vector3(1.94,2.04,-0.53)
		obj.visible = true
		obj.freeze=false
		obj.sleeping=false
		Yard.did("put down")
		Yard.did("come back with it")
	elif h.lid<0:
		h.lid=0.0
		Yard.did("chest")
		Yard.did("open")
		Yard.gain(0.02,"opened the weight case")
		if art: art.take(h)
		return
	elif h.lid>=0.95:
		h.taken = true
		obj.visible = false
		Yard.forget(obj)
		Yard.did("take")
		Yard.did("carry")
		Yard.gain(0.04,callout)
		message("Return to the "+NAMES[home]+" chain")
	else:
		return
	if art: art.take(h)
	callout = ""

