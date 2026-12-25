extends Node3D

class Deck extends Node3D:
	var home: Vector3
	var size: Vector2
	var type: String
	var key: String
	var supports: Array[Node3D] = []
	var phase := 0.0
	var rate := 1.0
	var sway := 1.0
	var flow := Vector3.ZERO
	var sink := 0.0
	var rise := 0.0
	var gone := false
	var last := Transform3D.IDENTITY
	var counted := false
	var disc := false

	func here(p: Vector3) -> Vector3:
		return basis.transposed() * (p - position)

	func height(p: Vector3) -> float:
		return p.y - basis.y.dot(p - position) / basis.y.y

	func over(p: Vector3, extra: float) -> bool:
		var q := here(Vector3(p.x, height(p), p.z))
		if disc: return Vector2(q.x,q.z).length() <= minf(size.x,size.y)*.5+extra
		return absf(q.x) <= size.x * 0.5 + extra and absf(q.z) <= size.y * 0.5 + extra

	func update(t: float, dt: float, riding: bool):
		last = transform
		var a := t * rate + phase
		match type:
			"shuttle": position.x = home.x + sin(a) * sway
			"ferry": position.z = home.z + sin(a) * sway
			"bob": position.y = home.y + sin(a) * sway
			"turn": rotation.y = a
			"tilt": rotation.z = sin(a) * sway
			"lift":
				rise = move_toward(rise, sway if riding else 0.0, 3.6 * dt)
				position.y = home.y + rise
			"crack":
				if riding or sink > 0.0:
					sink += dt
					gone = sink > sway
					position.y = home.y - (minf(12, pow((sink - sway) * 4, 2)) if gone else 0.04 * sin(sink * 48))
					visible = sink < sway + 0.7
					if sink > sway + 2.6:
						reset()
		Yard.spots[key].pos = position if not gone else home

	func reset():
		position = home
		gone = false
		sink = 0
		rise = 0
		visible = true
		last = transform

var r: RandomNumberGenerator
var h: float
var title: String
var tip: String
var start: Deck
var end: Deck
var prev: Deck
var decks: Array[Deck] = []
var moving: Array[Deck] = []
var route: Array[Deck] = []
var items := []
var posts := []
var traps := []
var rivals := []
var water := false
var sea := -5.0
var fog := false
var limit := 0.0
var core: Vector3
var radius := 0.0
var highest := 0.0
var clock := 0.0
var running := false
var relay := 0
var earned_cell := false
var cell: Node3D
var socket: Node3D
var elevator: Deck
var sign_x := 1.0
var origin := Vector3.ZERO
var gate: Node3D
var flavor := 0
var finale := false

func pad(p: Vector3, x: float, z: float, kind := "mat", yaw := 0.0, way := "jump") -> Deck:
	var d := Deck.new()
	d.key = "float %d" % decks.size()
	d.size = Vector2(x,z)
	d.type = kind
	d.disc = kind in ["bob","spring","bonus"] or (kind=="mat" and title in ["Skip Stones","The Whisk","Surf School"])
	d.home = p
	d.position = p
	d.rotation.y = yaw
	d.last = d.transform
	d.phase = r.randf_range(0,TAU)
	d.rate = r.randf_range(0.85,1.2) * (1.15 + h * 0.9)
	d.sway = 1.3 + h
	add_child(d)
	decks.append(d)
	highest = maxf(highest,p.y)
	Yard.spot(d.key,p,minf(2.1,minf(x,z)*0.54))
	if prev:
		Yard.road(prev.key,d.key,"jump" if way=="bonus" else way)
	if way != "bonus":
		route.append(d)
		prev = d
	if kind in ["shuttle","ferry","bob","turn","tilt","lift","crack"]:
		moving.append(d)
		Yard.thing(d,kind,{"size": Vector3(x,0.4,z)})
		if kind == "crack": d.sway = 1.04 - 0.53*h
		if kind == "tilt": d.sway = 0.24 + h*0.33
		if kind == "bob": d.sway = 0.7 + h*0.65
	return d

func prize(parent: Node3D, p: Vector3, what: String) -> Node3D:
	var n := Node3D.new()
	n.name = what
	parent.add_child(n)
	n.position = p
	Yard.thing(n,what,{"good":true,"size":Vector3(0.6,0.72,0.6)})
	items.append([n,what])
	return n

func make(gen: RandomNumberGenerator, event: String, level: float):
	r = gen
	title = event
	h = level
	sign_x = [-1.0,1.0][r.randi()%2]
	flavor = r.randi()%5
	origin = Vector3(r.randf_range(-4,4),0,0)
	start = pad(origin,7,7,"start")
	tip = "A  Jump   /   A again in air"
	match title:
		"Power Play": _relay()
		"Grand Beacon","Time Spiral","Helter Skelter": _spire()
		_: _lanes()
	gate = Node3D.new()
	end.add_child(gate)
	Yard.thing(gate,"finish arch",{"good":true,"size":Vector3(4,4,0.5)})
	var has_heart := false
	for i in range(1,route.size()-1):
		var d := route[i]
		var busy := traps.any(func(f):return f.deck==d)
		if busy:
			if d.size.y>6.45 and i%3==1:
				prize(d,Vector3(0,.4,2.47),"coin")
			if i>=route.size()/2 and d.size.y>6.45 and not has_heart:
				has_heart = true
				prize(d,Vector3(sign_x*1.68,.42,-2.51),"heart")
			continue
		if i%3==1 and d.type not in ["lift","spring","slide"]:
			prize(d,Vector3.UP*0.42,"coin")
		if i>=route.size()/2 and d.size.x>=2.5 and not has_heart:
			has_heart = true
			prize(d,Vector3(0.32*d.size.x*sign_x,0.38,0),"heart")
	var j := r.randi_range(2,route.size()-3)
	var from := route[j]
	prev = from
	var side := Vector3(sign_x,0,0)
	if radius > 0:
		side = (from.home - core) * Vector3(1,0,1) / radius
	if not radius and (from.home.x-origin.x)*sign_x < 0: side *= -1
	var pos := from.home+side*(from.size.x*0.5+4.45)+Vector3.DOWN*(.07 if water else 1.6)
	var bonus := pad(pos,3.2,3.2,"bonus",0.0,"bonus")
	prize(bonus,Vector3.UP*0.48,"medal")
	for d in moving:
		d.update(0,0,false)

func _lanes():
	var n := r.randi_range(15,18)
	var delta := r.randf_range(.57,.9)
	var spread := r.randf_range(2.8,4.3)+h*1.45
	var drift := sign_x*spread
	var base := 0.0
	var choice := 0
	var side_path: Deck
	if title in ["Skip Stones","Undertow","Surf School"]:
		water = true
		sea = -0.45
	if title in ["Whiteout","Blind Date"]: fog = true
	if title in ["Cloud Nine","Tall Order","Punch Cards","Dive School","Runway"]: n -= 3
	if title in ["Pole Position","Rigging","Cargo Nets","Kickback","Express Lift"]: n = 13
	if title in ["Low Profile","Open Sesame","Steam Press","Log Jam","Hammer Time","The Whisk","Blind Date","Limbo"]:
		n = 11
	if title=="Photo Finish":
		n = r.randi_range(15,18)
		start.size.x = 11.8
		tip = "Beat the three runners to the tape"
		for i in 3:
			var racer := Node3D.new()
			add_child(racer)
			racer.position = origin+Vector3([-4.25,-2.21,2.45][i],0,.85)
			Yard.thing(racer,"rival",{"size":Vector3(1,1.5,1)})
			rivals.append({"node":racer,"x":racer.position.x,"speed":r.randf_range(4.08,4.57)+h*1.42,"delay":r.randf_range(.09,.3),"leg":0})
	for i in n:
		var x := sin(i*delta)*drift
		var y := sin(i*0.55)*0.9+1.1
		var kind := "mat"
		var w := r.randf_range(4.2,5.6)-h*1.7
		var length := r.randf_range(3.95,5.3)-h*0.65
		var gap := r.randf_range(1.05,2.05)+h*1.27
		var yaw := 0.0
		var obstacle := ""
		var way := "jump"
		var step := i%4
		var phase := i%3
		var alt := 1.0 if i%2 else -1.0
		match title:
			"Sky Steps":
				base += r.randf_range(.48,1.16)
				y = base
				gap *= .68
			"Skip Stones":
				w = r.randf_range(3.37,4.25)-h*.68
				x *= 1.45
				y *= .24
				length = w
				yaw = PI/4
				tip = "Jump the stones or swim   /   A  Climb out"
				way = "swim"
			"Catwalk":
				w = 2.05-h*.96
				length = 6.1
				gap *= .53
				y *= .43
				x = roundi(i/4.0)%2 * drift
			"S Bend":
				w = 2.68-h*1.35
				x = drift*sin(i*.83)
				yaw = -atan2(drift*.83*cos(i*.83),5.8)
				y = 0
				length = 6.25
				gap = -.61
				way = "walk"
			"Broken Pier":
				y = .25*phase
				x = drift*alt*.38
				w = 6.6-h*2.1
				length = 2.35 if step else 8.0
				gap = .35 if step else 3.25+h
				if step==2: kind = "crack"
			"Split Decision":
				x = drift*.29 if step==0 else -3.3*sign_x
				y = 0
				w = 8.1 if step==0 else 4.3
				length = 5.5
				gap = .93+h
				tip = "Choose a lane   /   Gold on the narrow side"
			"High Hurdles":
				x *= .6
				gap = 0
				length = 6.8
				y = 0
				if phase: obstacle = "fence"
			"Double Trouble":
				tip = "Jump late   /   A again in air"
				gap = 3.95+h*1.5 if step else 2.65
				y *= .43
			"Runway":
				tip = "Build speed then B   /   A for extra reach"
				w = 5.9-h
				length = 6.6
				gap = 5.81+h*.94 if phase else 1.65
				y = 0
				x *= .53
			"Dive School":
				kind = "spring" if step==0 else "mat"
				y = [0.,4.34,2.55,1.7][step]
				if step==2:
					gap = 4.6+h
					w += 1.3
				tip = "Bounce up, then dive for the low deck"
			"Tall Order":
				tip = "A twice   /   Steer into the rim to pull up"
				if phase==1: base+=3.42+h*.38
				elif phase==0: base-=.68
				y = base
				gap = .84+h*.48
				if phase==1:
					kind = "ledge"
					length = 6
					w = 6
			"Punch Cards":
				y = [.0,2.4,.94,1.5][step]
				var climb := maxf(0,y-prev.position.y)
				var pace: float = Yard.me.speed
				var flight: float = Yard.me.takeoff/Yard.me.g
				var reach := pace*(flight*1.92+sqrt(maxf(0,2*(3.29-climb)/Yard.me.g)))
				x = alt*sign_x*minf(absf(drift)*.72,reach*(.258+.079*h))
				kind = "crack" if step in [0,2] else "mat"
				gap *= .72
			"Cloud Nine":
				kind = "spring" if phase==0 else "mat"
				if phase==1: base += 4.6
				if phase==2: base -= 1.26
				y = base
				gap = 2.55+h*1.25 if phase==1 else 1.7
				w = 5.65-h
				tip = "Land on the pink trampolines"
			"Ticker Tape":
				kind = "crack"
				if step==3: w *= .62
				tip = "Cracked floats sink   /   Keep moving"
			"Cross Current":
				kind = "shuttle"
				x *= .63
				tip = "Lead the moving decks"
			"Tilt Parade":
				kind = "tilt"
				x = drift*sin(i*1.19)
				length = 5.73
				gap *= .63
				tip = "Balance against the tilt"
			"Spinners":
				kind = "turn"
				w = 3.1-h*.77
				length = 5.9
				gap = 1.07+h*.8
			"Drum Roll":
				kind = "bob"
				length = w
				x = drift*(phase-1)*.73
				y = 1
			"Last Ferry":
				kind = "ferry" if i%2==0 else "mat"
				gap = 3.18+h*.44
				y = 0
				tip = "Catch a ride across the channel"
				way = "ride"
			"Turnstiles":
				kind = "turn" if step==1 else "mat"
				if kind=="turn":
					w = 6.35
					length = 6.35
					obstacle = "sweep"
				x = alt*drift*.73
				y = 0.0
			"Express Lift","Pole Position","Cargo Nets","Rigging","Kickback":
				if step==1:
					length = 6.25
					w = 6
					gap = .3
					x = prev.home.x-origin.x
					base += 5.54+h*.67
					way = "climb"
					if title=="Express Lift":
						tip = "Ride the piston   /   Jump off at the top"
						prev.type = "lift"
						prev.sway = 5.31
						moving.append(prev)
						Yard.thing(prev,"lift",{"size":Vector3(prev.size.x,.8,prev.size.y)})
						way = "ride"
					else:
						obstacle = {"Pole Position":"pole","Cargo Nets":"net","Rigging":"rope","Kickback":"wall"}[title]
						kind = "cliff"
						tip = "Jump against the wall   /   A to kick up" if obstacle=="wall" else "Push into the "+obstacle+" to climb"
				elif step==0:
					length = 5.6
					w = 5.65
				else:
					base -= 1.4 if step==2 else .42
					if title=="Rigging": kind = "shuttle"
					if title=="Cargo Nets": w = 2.56
					if title=="Pole Position": x = prev.home.x-origin.x+alt*3.64
				y = base
			"Ring Road":
				kind = "turn" if i%2 else "shuttle"
				w = 3.6
				x = sin(i*.46)*drift*1.9
				yaw = i*.7
			"Drop Beats":
				kind = "bob" if phase else "crack"
				y = 1.65 if phase==1 else 0.0
				x = drift*alt*.55
				gap *= .78
			"Slipstream":
				kind = "ice"
				x *= 1.45
				length = 6
				gap *= .52
				tip = "Icy turns   /   Brake early"
			"Headwind":
				x *= .45
				if i%2==0: obstacle="fan"
				tip = "Watch the streamers   /   Lean into the wind"
			"Whiteout":
				x = sin(i*1.23)*drift
				y = sin(i*1.58)*.87
				yaw = alt*.48
				tip = "Follow the lamps in the mist"
			"Rush Hour":
				kind = "belt"
				length = 7.85
				x = drift*alt*.45
				y = 0
				tip = "Watch the conveyor arrows"
			"Undertow":
				x = drift*alt
				y = 0
				gap = 6.8 if phase==1 else 1.45
				if phase==1: obstacle="fan"
				tip = "Swim across   /   A jumps from water"
				way = "swim"
			"Black Ice":
				kind = "ice"
				gap = 0
				length = 6.5
				y = 0
				if phase==1: obstacle="log"
			"Surf School":
				kind = "bob" if step!=2 else "mat"
				w = 3.25
				length = 4
				gap += 1.17
				y = .52
				tip = "Swim or hop the waves"
			"Snow Chute":
				y = [0.,4.4,2.04,0.][step]
				kind = ["spring","ice","slide","ice"][step]
				x = 0 if step==2 else drift*.55
				length = 6 if step==2 else 5
				gap = 0 if step>=2 else 1.28
				tip = "Spring to the top   /   Steer down the slide"
			"Hammer Time","Log Jam","Low Profile","Open Sesame","Limbo","The Whisk","Red Alert","Steam Press","Blind Date":
				y = 0
				length = r.randf_range(7.5,9.1)
				x = 0 if title in ["Open Sesame","Low Profile","Blind Date"] else x*.51
				w = 6.4 if title!="The Whisk" else 7.4
				gap = .0 if i%3 or title in ["Open Sesame","Low Profile","Blind Date"] else 1.55+h
				match title:
					"Hammer Time":
						obstacle = "hammer"
						tip = "Time the swinging mallets"
					"Log Jam":
						obstacle = "log"
						tip = "Vault the rolling logs"
					"Low Profile":
						if i%2==0: obstacle = "tunnel"
						tip = "ZL  Duck under the shutters"
					"Open Sesame","Blind Date":
						if i%2==0: obstacle = "doors"
						tip = "Only "+("star" if sign_x>0 else "heart")+" doors break"
					"Limbo":
						obstacle = "tunnel" if i%2==0 else "fence"
						tip = "ZL  Duck   /   A  Hurdle"
					"The Whisk":
						obstacle = "sweep"
						tip = "Hop over the spinning arms"
					"Red Alert":
						obstacle = "hot"
						tip = "Red burns   /   Jump the pulse"
					"Steam Press":
						obstacle = "press"
						tip = "Slip under the rising press"
			"Photo Finish":
				y = 0
				x = 0
				w = 11.8
				length = 5.4
				gap = 1.37+h*.81 if phase!=1 else 0.0
				if phase==1: obstacle="fence"
		var p := Vector3(origin.x+x,y,prev.home.z-(prev.size.y*cos(prev.rotation.x)+length)*.5-gap)
		var d := pad(p,w,length,kind,yaw,way)
		if kind=="belt": d.flow = Vector3.BACK*alt*(2.45+1.6*h)
		if kind=="slide":
			d.rotation.x = -atan(4.4/6)
			d.size.y = 6.0/cos(d.rotation.x)
			d.flow = Vector3.FORWARD*4
		if kind=="ferry": d.sway = 2.03+h*.63
		if title=="Surf School": d.sway = .51
		if obstacle: machine(d,obstacle)
		if title=="Split Decision":
			if step:
				prev = side_path
				side_path = pad(Vector3(origin.x+sign_x*3.3,.24,p.z),2.76-h*.6,length-1.23,"crack",0,"bonus")
				prize(side_path,Vector3.UP*.47,"coin")
				prev = d
			else:
				if side_path: Yard.road(side_path.key,d.key,"jump")
				side_path = d
	end = pad(prev.home+Vector3(0,0,-prev.size.y*.5-4.91),11.8 if rivals else 7.,7,"goal")
	if rivals:
		limit = INF
		for racer in rivals:
			limit = minf(limit,(origin.z-end.home.z-.95-2.7*2.3)/racer.speed+racer.delay)
	if side_path and side_path!=prev: Yard.road(side_path.key,end.key,"jump")

func machine(d: Deck, kind: String):
	var n := Node3D.new()
	d.add_child(n)
	var data := {"node":n,"deck":d,"type":kind,"phase":d.phase,"side":sign_x*(1 if traps.size()%2==0 else -1),"speed":d.rate,"open":false,"lane":0,"angle":0.0}
	if kind in ["pole","rope","net","wall"]:
		n.position = Vector3(0,-5.54-h*.67,d.size.y*.5+.22)
		posts.append(data)
		Yard.thing(n,kind,{"size":Vector3(2,5.54+h*.67,.5),"use":true})
		return
	if kind=="doors":
		data.lane = r.randi_range(-1,1)
		Yard.spots[d.key].pos.x += data.lane*2
		if data.lane!=0: data.side = -data.lane
	if kind=="fan":
		n.position = Vector3(data.side*(d.size.x/2+.27),1.6,0)
	traps.append(data)
	Yard.thing(n,kind,{"size":Vector3(d.size.x,2,1),"hurts":kind in ["sweep","hammer","log","hot","press"]})


func _relay():
	relay = 1
	tip = "Bring the battery back to the dock"
	for i in 7:
		pad(prev.home + Vector3(r.randf_range(-2,2),sin(i*1.15)*0.66,-6.4-h),4.9-h,5.0,"mat" if i%3!=1 else "tilt")
	prev.size = Vector2(6.7,6.95)
	cell = prize(prev,Vector3.UP*0.35,"battery")
	socket = prize(start,Vector3(0,0.29,1.6),"socket")
	prev = start
	elevator = pad(origin+Vector3(0,0,6.6),5,4.6,"lift",0,"ride")
	elevator.sway = 6.5
	end = pad(origin+Vector3(0,7.5,13.8),7,7,"goal",PI)
	Yard.spots[start.key].roads.back().open = func(): return relay == 3

func _spire():
	finale = title == "Grand Beacon"
	tip = "Climb to the cup" if finale else "Beat the clock"
	if title=="Helter Skelter": tip = "Follow the winding stairs"
	radius = r.randf_range(9.7,11.4)
	core = origin+Vector3.FORWARD*radius
	start.rotation.y = -sign_x*PI*.5
	var count := r.randi_range(21,25) if finale else (36 if title=="Helter Skelter" else 16)
	if title=="Time Spiral": limit = 41.0-13*h
	var y := 0.0
	for i in range(1,count+1):
		var a := i * TAU/(24 if title=="Helter Skelter" else 10) * sign_x
		y += .28 if title=="Helter Skelter" else r.randf_range(0.86,1.52)
		var p := core+Vector3(sin(a)*radius,y,cos(a)*radius)
		var kind: String = ["mat","crack","tilt","ice","bob","mat","turn","crack"][i%8] if finale else "mat"
		if finale and i==8: kind = "spring"
		if finale and i==9:
			y += 2.54
			p.y = y
		if finale and i==15: kind = "lift"
		if finale and i==16:
			y += 3.45
			p.y = y
		if i==count:
			end = pad(p,6,6,"goal",a-PI/2*sign_x)
		else:
			if title=="Helter Skelter":
				pad(p,3.35-h,3.1,"stair",a-PI/2*sign_x,"walk")
			else:
				var d := pad(p,4.85-h*1.35,r.randf_range(4,4.9),kind,a-PI/2*sign_x)
				if kind=="lift": d.sway = 3.88
				if finale and i in [5,13,19]: machine(d,{5:"sweep",13:"hammer",19:"log"}[i])

func reset():
	running = false
	clock = 0
	race_lost = false
	for o in rivals: o.leg = 0
	for d in moving:
		d.reset()
		d.update(0,0,false)

func advance(dt: float, body):
	if running: clock += dt
	for d in moving:
		d.update(clock,dt,d == body.floor_deck and (d != elevator or relay == 3))
		if body.floor_deck == d and not d.gone:
			body.position = d.transform * (d.last.affine_inverse()*body.position)
			if d.type == "lift" and d.rise>0.4 and not d.counted:
				Yard.did("lift")
				d.counted = true


func machines(body, dt: float):
	for f in traps:
		var d: Deck = f.deck
		var a: float = f.phase+clock*f.speed
		var n: Node3D = f.node
		match f.type:
			"hammer":
				f.angle = sin(a*1.41)*1.08
				n.position = Vector3(sin(f.angle)*3.7,4.52-3.7*cos(f.angle),0)
				n.rotation.z = f.angle
			"sweep":
				f.angle = a*f.side
				n.rotation.y = f.angle
			"log":
				n.position = Vector3(0,.57,2.75*sin(a))
				n.rotation.x = n.position.z/.57
			"hot":
				f.angle = sin(a*1.6)
				n.position.y = .0 if f.angle>.1 else -.22
			"press":
				n.position.y = 3.75*smoothstep(-.6,.68,sin(a))
			"fan":
				n.rotation.x = a*7.0
		var q := d.here(body.position)
		if absf(q.z)>6.5 or absf(q.x)>d.size.x*.5+.36 or q.y<-.66: continue
		var hit := false
		var local := n.transform.affine_inverse()*q
		match f.type:
			"hammer": hit = absf(local.x)<1.02 and absf(local.z)<.93 and local.y<.98 and local.y>-Yard.tall-.55
			"log": hit = absf(local.z*local.z+local.y*local.y)<.77 or (absf(q.z-n.position.z)<.72 and q.y<.94)
			"sweep": hit = absf(local.z)<.44 and absf(local.x)<d.size.x*.51 and q.y<.92
			"hot": hit = f.angle>.1 and absf(q.z)<1.31 and q.y<.36
			"press": hit = absf(q.z)<.92 and local.y>-Yard.tall+.21 and local.y<1.6
			"fan":
				if q.y<4 and absf(q.z)<3.2:
					body.position.x -= f.side*(2.6+2.7*h)*dt
					if not d.counted:
						Yard.did("wind")
						d.counted = true
			"fence":
				if absf(q.z)<.41 and q.y<.95:
					block(body,d,q,.41)
			"tunnel":
				if absf(q.z)<1.51:
					if body.crouch or (absf(q.z)<1.26 and body.floor_deck==d):
						body.crouch = true
						if not d.counted:
							d.counted = true
							Yard.did("sneak")
					else:
						block(body,d,q,1.51)
			"doors":
				if absf(q.z)<.58:
					if absf(q.x-2*f.lane)<.89:
						if not f.open:
							f.open = true
							Yard.did("break")
							Yard.did("open")
							Yard.treat("right door")
					else:
						block(body,d,q,.58)
		if hit and body.hit<=0:
			body.velocity = d.basis*Vector3(3.4*f.side,6.7,3.4)
			body.stun = .27
			body.hit = 1.35
			body.floor_deck = null
			body.boost = 0
			body.pull = 0
			Yard.did("knocked back")
			Yard.hurt(.2,"struck by "+f.type)
	for o in rivals:
		var race_time: float = maxf(0,clock-o.delay)
		var run: float = race_time*o.speed+minf(race_time,2.7)*2.3
		var z: float = origin.z-run
		if z<=end.position.z+.95:
			race_lost = true
			continue
		var d: Deck = route[o.leg]
		if o.leg<route.size()-1 and z<d.position.z-d.size.y/2-.8:
			o.leg += 1
			d = route[o.leg]
		var jump := 0.0
		for i in range(maxi(0,o.leg-1),mini(o.leg+1,route.size()-1)):
			var mid := (route[i].position.z-route[i].size.y/2+route[i+1].position.z+route[i+1].size.y/2)*.5
			if route[i].position.z-route[i].size.y/2 > mid+.08:
				jump = maxf(jump,1.5*(1-pow((z-mid)/2.4,2)))
		if o.leg%3==2 and d!=end:
			jump = maxf(jump,1.68*(1-pow((z-d.position.z)/2.15,2)))
		o.node.position = Vector3(o.x,jump,z)
		if not Lib.dark:
			Lib.play(o.node.get_child(0),"jump" if jump>.08 else ("run" if run>0 else "idle"),.09,1.5)
	if title=="Split Decision" and body.floor_deck and body.floor_deck!=start and not chosen:
		Yard.did("choose the way")
		chosen = true
	if relay and body.floor_deck==elevator and relay!=3:
		tip = "Lift locked   /   Find the battery"

func block(body,d: Deck,q: Vector3,depth: float):
	q.z = depth*signf(q.z)
	body.position = d.to_global(q)
	body.velocity.z = 0.0

var race_lost := false
var chosen := false

