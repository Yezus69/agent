extends "res://yard/game.gd"

const Book = preload("res://play/big_ones/book.gd")
const Runner = preload("res://play/big_ones/runner.gd")
const Keeper = preload("res://play/big_ones/keeper.gd")
const Art = preload("res://play/big_ones/dial.gd")
const Overlay = preload("res://play/big_ones/overlay.gd")
const Marks = preload("res://kit/marks.gd")
const UP = Vector3.UP

var course = []
var stage = 0
var seal = 0
var weapon = 0
var level = 0
var flask = 3
var retries = 3
var mode = "fight"
var delay = 0.0
var workshop = -1
var time = 0.0
var local_time = 0.0
var notice = ""
var message_time = 0.0
var shake = 0.0
var h
var b
var art
var ui
var cam = Camera3D.new()
var layout
var radius = 10.0
var width = 10.0
var exit_dir = Vector3.FORWARD
var gate = Vector3.ZERO
var posts = []
var sites = []
var sockets = []
var spent = []
var cog
var pieces = []
var bombs = []
var shots = []
var sides = 0
var region = 0
var wells = []
var fountain_cool = 0.0
var had_bridge = false
var slope = 0.0
var mainland = StaticBody3D.new()

func about():
	return {"title":"Sunspindle","manual":"Restart the sun. Remember the first seal. Beat every keeper, take its cog up the bridge and choose the amber anvil for permanent strength or the blue still for a sip. Fit the cog in the wheel between them. Your weapon and flask last the whole road, even when your body changes. Move with the left stick, look with the right and tap L to face the keeper. B chains quick strikes, ZR commits to a heavy one. X fires a spark or works a nearby device. R rolls through danger, A jumps, ZL guards or parries just before impact. Fighting and guarding spend breath. Rest to refill it. Y drinks a sip. Read the keeper's movement, then strike in recovery. Blue springs refill breath. Knock powder bombs into foes, shelter behind pillars, jump low waves. Defeat costs a return. Fit the final heart in the seal you remember.",
		"buttons":{"b":"light strike","zr":"heavy strike","r":"dodge","zl":"guard","x":"spark or use","a":"jump","y":"drink","l":"face keeper"},
		"steer":"camera","skills":[1,2,3,4,5,6,7,8,9],"minutes":9}

func build(r):
	var n = 7 + roundi(Yard.hard * 2)
	weapon = r.randi_range(0,5)
	retries = 4 - roundi(2*Yard.hard)
	seal = r.randi_range(0,2)
	var foes = range(Book.BEASTS.size())
	var heroes = range(Book.BODIES.size())
	var looks = range(6)
	var prev = -1
	for i in n:
		if looks.is_empty():
			looks = range(6)
			looks.erase(prev)
		prev = looks.pop_at(r.randi_range(0,looks.size()-1))
		var s = {"id":foes.pop_at(r.randi_range(0,foes.size()-1)), "body":heroes.pop_at(r.randi_range(0,heroes.size()-1)),
			"style":prev, "r":r.randf_range(9.3,11.6),"w":r.randf_range(9.1,12.6),"rise":r.randf_range(1.4,2.9),
			"bridge":r.randf_range(6,10), "angle":r.randf_range(-0.69,0.69),"side":1 if r.randf()<0.5 else -1,
			"posts":r.randi_range(2,4),"offset":r.randf_range(-0.38,0.38),"seed":r.randi(),
			"cam":r.randf_range(4.45,6.45),"elev":r.randf_range(1.25,3.75),"lag":r.randf_range(3.8,10.5),
			"eyes": r.randf() < 0.12 or Yard.feel.get("eyes",false), "type":r.randi_range(0,3)}
		course.append(s)
	add_child(cam)
	cam.near = 0.055
	cam.far = 195
	cam.current = true
	add_child(mainland)
	var c = CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(38,1,38)
	c.position.y = -0.5
	mainland.add_child(c)
	_make_bombs()
	h = Runner.new()
	add_child(h)
	Yard.me = h
	if not Lib.dark:
		art = Art.new()
		add_child(art)
		ui = Overlay.new()
		add_child(ui)
		ui.g = self
	_begin(0)

func _make_bombs():
	for i in 5:
		var ball = RigidBody3D.new()
		ball.collision_layer = 8
		ball.collision_mask = 9
		ball.linear_damp = 1.15
		ball.angular_damp = 1.45
		var c = CollisionShape3D.new()
		c.shape = SphereShape3D.new()
		c.shape.radius = 0.38
		ball.add_child(c)
		add_child(ball)
		if not Lib.dark:
			var skin = Lib.make("mini_game_variety/bomb_teamred",0.95)
			skin.position.y = -0.39
			ball.add_child(skin)
		bombs.append({"node":ball,"live":true,"hot":0.0})
		Yard.thing(ball,"powder bomb",{"use":true,"hurts":true,"size":Vector3.ONE*0.8})

func _begin(idx,home=false):
	stage = idx
	mode = "home" if home else "fight"
	layout = course[0 if home else stage]
	radius = layout.r
	width = layout.w
	region = 3 if layout.id==Book.SKIPPER else layout.style
	sides = [8,6,0,4,7,12][region]
	if region==3:
		width *= 0.88
		radius *= 1.16
	exit_dir = Vector3.FORWARD.rotated(UP,layout.angle)
	gate = exit_dir*(edge(exit_dir)+layout.bridge)+UP*layout.rise
	var right = exit_dir.cross(UP)
	sites = [gate-right*3.6*layout.side,gate+right*3.6*layout.side]
	sockets = [gate-right*3.5,gate,gate+right*3.5]
	posts.clear()
	had_bridge = false
	local_time = 0.0
	slope = 0.0
	clear_shots()
	for t in pieces:
		Yard.forget(t)
		t.free()
	pieces.clear()
	if b:
		b.retire()
		b.free()
	b = Keeper.new()
	add_child(b)
	b.setup(self,layout.id)
	wells.clear()
	fountain_cool = 0.0
	if not home:
		for side in [-1,1]:
			var d = exit_dir.rotated(UP,2.21*side)
			var p = d*edge(d)*0.72
			wells.append(item(p,"wind spring",Vector3(2.4,0.3,2.4)))
	for i in layout.posts:
		var a = (0.68+0.82*floori(i/2.0)+layout.offset*0.36)*(1 if i%2==0 else -1)
		var p = exit_dir.rotated(UP,a)
		p *= edge(p)*0.73
		posts.append(p)
		item(p,"sun pillar",Vector3(1.25,3.5,1.25),false)
	if home:
		b.hide()
		b.retire()
		for i in 3:
			item(sockets[i],Book.SIGNS[i]+" socket",Vector3(1.5,2,1.5))
	else:
		item(gate,"sun wheel",Vector3(2.8,3.7,1.0))
		item(sites[0],"anvil",Vector3(1.3,1,1.3))
		item(sites[1],"still",Vector3(1.3,1.5,1.3))
		cog = item(Vector3.ZERO,"sun cog",Vector3.ONE)
		cog.hide()
	h.setup(self,layout)
	Yard.tall = h.tall
	if home:
		b.hp = 0
		for q in bombs:
			q.node.hide()
			q.node.freeze = true
			q.live = false
		h.reset_at(Vector3(0,0,radius*0.53))
		h.snap(exit_dir)
	else:
		reset_fight()
	_map()
	if art:
		art.rebuild(self)
		ui.configure()
	if stage>0 or home:
		Yard.did("portal")
		Yard.did("checkpoint")

func item(p,kind,size,can_use=true):
	var t = Node3D.new()
	add_child(t)
	t.position = p
	pieces.append(t)
	Yard.thing(t,kind,{"use":can_use,"good":can_use,"size":size})
	return t

func _map():
	Yard.spots.clear()
	Yard.here = ""
	Yard.spot("dial",Vector3.ZERO,12.4)
	if mode in ["fight","dead"]:
		return
	Yard.spot("bridge",exit_dir*(edge(exit_dir)-0.95),2.2)
	Yard.spot("crest",gate-exit_dir*1.5,2.0)
	Yard.road("dial","bridge")
	Yard.road("bridge","crest")
	for i in 2:
		var label = ["anvil","still"][i]
		Yard.spot(label,sites[i],1.6)
		Yard.road("crest",label)

func reset_fight():
	clear_shots()
	h.reset_at(Vector3(0,0,radius*0.6))
	b.reset_at(Vector3(0,0,-radius*0.3))
	for i in bombs.size():
		var q = bombs[i]
		var p = Vector3.FORWARD.rotated(UP,i*TAU/5.0+layout.offset+1.9)
		q.node.freeze = false
		q.node.visible = mode != "home"
		q.live = q.node.visible
		q.hot = 0.0
		q.node.position = constrain(p*(4.4+sin(i+layout.offset)*0.73),0.42)+UP*0.4
		q.node.linear_velocity = Vector3.ZERO
		q.node.angular_velocity = Vector3.ZERO
		q.node.sleeping = false
	h.snap(Vector3.FORWARD)

func edge(v):
	var n = flat(v).normalized()
	var uv = Vector2(n.x/width,n.z/radius)
	if sides==4:
		return 1.0/maxf(0.001,maxf(maxf(absf(uv.x),absf(uv.y)),(absf(uv.x)+absf(uv.y))*0.63))
	var reach = 1.0/maxf(0.001,uv.length())
	if sides>0:
		var a = fposmod(uv.angle()+PI/sides,TAU/sides)-PI/sides
		reach *= cos(PI/sides)/cos(a)
	return reach

static func flat(p):
	return Vector3(p.x,0,p.z)

static func dist(a,c):
	return Vector2(a.x-c.x,a.z-c.z).length()

func floor_at(p):
	if mode in ["fight","cog","dead"]: return 0.0
	var d = p.dot(exit_dir) - edge(exit_dir)
	var width_here = 5.4 if d>layout.bridge-2.75 else 2.0
	return clampf(d/(layout.bridge-2.6),0,1)*layout.rise if absf(p.dot(exit_dir.cross(UP)))<width_here else 0.0

func constrain(p,rad,hero=false):
	var at = flat(p)
	for post in posts:
		var d = at-post
		if d.length_squared() < (0.63+rad)**2:
			at = post+d.normalized()*(0.63+rad)
	var reach = edge(at)-rad
	if at.length_squared() > reach*reach:
		var r = exit_dir.cross(UP)
		var along = at.dot(exit_dir)
		var across = at.dot(r)
		var end = edge(exit_dir)+layout.bridge
		var wide = 5.0 if along>end-2.45 else 1.61
		if hero and mode in ["choose","place","home","finish"] and along>edge(exit_dir)-1.8 and absf(across)<wide+0.55:
			at = exit_dir*minf(along,end+2.1) + r*clampf(across,-wide,wide)
		elif hero and mode in ["choose","place","home","finish"] and h.position.dot(exit_dir)>end-2.45:
			at = exit_dir*maxf(along,end-2.43) + r*clampf(across,-5,5)
		else:
			at = at.normalized()*reach
	return at+UP*p.y

func blocked(a,c):
	for p in posts:
		if Geometry3D.get_closest_point_to_segment(flat(p),flat(a),flat(c)).distance_to(p)<0.66:
			return true
	return false

func say(word,span=1.45):
	notice = word
	message_time = span

func burst(at,kind="sparks",size=1.0):
	if not Lib.dark:
		Marks.burst(self,at,kind,size)

func _physics_process(dt):
	if not h or Yard.ended:
		return
	time += dt
	local_time += dt
	message_time -= dt
	shake = maxf(0,shake-dt*2.0)
	if mode in ["dead","finish","travel","work"]:
		delay -= dt
		if delay<=0:
			if mode=="dead":
				if retries<0:
					Yard.over(false,"The road went dark")
				else:
					if b.hp<=0:
						mode = "home"
						h.reset_at(Vector3.ZERO)
						h.snap(exit_dir)
					else:
						mode = "fight"
						reset_fight()
			elif mode=="work":
				mode = "place"
				h.snap(exit_dir)
			elif mode=="finish":
				Yard.over(true,"Dawn turns again")
			else:
				_begin(stage+1,stage+1==course.size())
	else:
		if b.kind==Book.SKIPPER and mode=="fight":
			slope = sin(local_time*1.32)*0.115
		h.step(dt)
		if mode=="fight":
			b.step(dt)
			if mode=="fight":
				_fly(dt)
				if mode=="fight": _powder(dt)
		elif mode!="dead":
			_journey()
		if h.position.y < -8:
			h.die("Fell below the clouds")
	h.view(dt)
	if art:
		art.update_frame(dt)
		ui.refresh()

func knock(at,force,r):
	for q in bombs:
		if q.live and q.hot<=0 and dist(q.node.position,at)<r:
			var v = flat(q.node.position-at).normalized()
			q.node.apply_central_impulse(v*force+UP*2.9)
			q.hot = 1.75

func _powder(dt):
	fountain_cool -= dt
	if fountain_cool<=0 and h.grounded and h.wind<0.64:
		for w in wells:
			if dist(w.position,h.position)<1.25:
				h.wind = 1.0
				fountain_cool = 8.0
				burst(w.position,"splash",1.45)
				Yard.treat("caught breath")
				break
	for q in bombs:
		if mode!="fight": return
		if not q.live:
			continue
		var n = q.node
		var p = n.position
		if q.hot>0:
			q.hot -= dt
			if dist(p,b.position)<b.rad+0.4 or q.hot<=0 or p.length()>edge(p):
				burst(p,"sparks",2.4)
				if dist(p,b.position)<b.rad+2.35:
					b.struck(3.2,"bomb",p)
					Yard.did("blow up")
				if mode=="fight" and dist(p,h.position)<2.35:
					h.hurt(0.11,p,"powder",4)
				n.hide()
				n.freeze = true
				q.live = false
		elif dist(p,h.position)<0.93 and h.position.y<0.75:
			n.apply_central_impulse(flat(b.position-p).normalized()*10.8+UP*2.75)
			q.hot = 1.6
			Yard.did("roll a ball")
		elif dist(p,b.position)<b.rad+0.38:
			knock(b.position,6.7,b.rad+0.4)

func slain():
	if mode!="fight":
		return
	Yard.gain(0.72/course.size(),b.data[0]+" fell")
	Yard.did("down a foe")
	mode = "cog"
	clear_shots()
	cog.position = flat(b.position)
	cog.show()
	say("Keeper fallen",1.0)
	burst(cog.position+UP,"stars",2)
	shake = 0.23

func _journey():
	var use = Input.is_action_pressed("x")
	if mode=="cog" and dist(h.position,cog.position)<1.55:
		Yard.did("take")
		cog.hide()
		burst(cog.position+UP,"magic")
		mode = "choose" if stage+1<course.size() else "place"
		if mode=="place":
			Yard.gain(0.13/course.size(),"Took the last cog")
		_map()
	elif mode=="choose" and use:
		for i in 2:
			if h.grounded and h.position.distance_to(sites[i])<=1.9:
				if i==0:
					level += 1
					Yard.did("craft")
					burst(sites[0]+UP,"sparks",2)
					say("Tempered   +1",1.4)
				else:
					flask += 1
					Yard.did("pour")
					burst(sites[1]+UP,"magic",2)
					say("Flask   +1",1.4)
				Yard.did("choose the way")
				Yard.gain(0.13/course.size(),["Tempered weapon","Bottled dew"][i])
				workshop = i
				h.velocity = Vector3.ZERO
				h.rotation.y = atan2(h.position.x-sites[i].x,h.position.z-sites[i].z)
				mode = "work"
				delay = 0.89
				break
	elif mode=="place" and use and h.position.distance_to(gate)<1.85:
		Yard.did("put down")
		Yard.did("unlock")
		if stage+1<course.size():
			Yard.gain(0.15/course.size(),"Fitted the cog")
		mode = "travel"
		Yard.heal(0.26-0.12*Yard.hard,"Rest at the wheel")
		burst(gate+UP,"stars",2)
		delay = 0.85
	elif mode=="home" and use:
		for i in 3:
			if i in spent or h.position.distance_to(sockets[i])>1.78:
				continue
			if i==seal:
				Yard.did("come back with it")
				Yard.did("sort")
				Yard.gain(0.15/course.size(),"Restarted the sun")
				mode = "finish"
				delay = 2.9
				burst(sockets[i]+UP,"stars",3)
			else:
				spent.append(i)
				h.hurt(0.22,sockets[i],"wrong seal",5)
				say("Wrong seal")
			break

func wants():
	var target
	var word
	match mode:
		"fight":
			if Yard.health<0.46 and flask>0:
				return [{"what":"flask","verb":"heal","press":"y","at":h}]
			return [b.want()]
		"cog":
			return [{"what":"sun cog","verb":"take","at":cog,"radius":1.45}]
		"choose":
			var i = int(flask==0 or flask<2 and level>0 and Yard.health<0.72)
			word = ["temper weapon","pour dew"][i]
			target = sites[i]
		"place":
			word = "fit cog"
			target = gate
		"home":
			target = sockets[seal]
			word = Book.SIGNS[seal]+" seal"
		_:
			return []
	var w = {"what":word,"at":target,"verb":"use","radius":1.45}
	if h.position.distance_to(target)<1.8:
		w.press = "x"
	return [w]

func fire(kind,at,v,life,power,r=0.35,friend=false):
	var n = Node3D.new()
	add_child(n)
	n.position = at
	var s = {"node":n,"v":v,"life":life,"age":0.0,"kind":kind,"power":power,"r":r,"friend":friend}
	shots.append(s)
	Yard.thing(n,kind,{"hurts":not friend,"size":Vector3.ONE*r*2})
	if art:
		art.projectile(s)
	return s

func clear_shots():
	for s in shots:
		Yard.forget(s.node)
		s.node.free()
	shots.clear()

func _fly(dt):
	for i in range(shots.size()-1,-1,-1):
		if mode!="fight": return
		var s = shots[i]
		var n = s.node
		var k = s.kind
		s.age += dt
		s.life -= dt
		n.position += s.v*dt
		var p = n.position
		var d = dist(p,h.position)
		if s.friend:
			if b.contact(p,s.r):
				s.life = 0
				b.struck(s.power,k,p)
				if k=="comet" and mode=="fight":
					knock(p,9,3.9)
					burst(p,"magic",1.8)
				if mode!="fight": return
			elif blocked(p-s.v*dt,p):
				s.life = 0
		elif k=="wave":
			s.r += dt*7.6
			if absf(d-s.r)<0.39 and h.position.y<0.62 and not blocked(p,h.position):
				h.hurt(s.power,p,k,4)
		elif k in ["ember","root","thorn","venom"]:
			if k=="ember" and b.kind==Book.DRAKE and dist(p,b.position)<b.rad+1.25 and b.open<=0:
				b.stun(3.9)
				Yard.did("lure")
				Yard.did("burn")
				s.life = 0
			elif s.age>0.65 and d<s.r and h.position.y<0.58:
				h.hurt(s.power,p,k,3.2)
				if k=="thorn": s.life=0
				if k=="root" and h.stun>0: h.snared = 0.82
		elif k in ["ice","rock"]:
			if p.y<0.35:
				if d<s.r: h.hurt(s.power,p,k,4)
				burst(p,"smoke",1.2)
				s.life=0
		elif blocked(p-s.v*dt,p):
			s.life = 0
		elif d<0.46+s.r and p.y>h.position.y-0.15 and p.y<h.position.y+h.tall+0.25:
			h.hurt(s.power,p,k,4)
			s.life = 0
		if mode!="fight": return
		if s.life<=0:
			Yard.forget(n)
			n.queue_free()
			shots.remove_at(i)
