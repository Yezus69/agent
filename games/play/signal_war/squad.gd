extends RefCounted
const Guard = preload("guard.gd")
var g
var town
var camp := [0,0,0]
var lanes := [-1,-1,-1]
var entries := [-1,-1,-1]
var report := 0.0
var remembered := -1
var next_count := 0.0
var flank_lane := -1

func start(game):
	g = game
	town = g.town

func radio(f: Guard) -> int:
	var k := f.id%5
	if not f.team and g.order_end>g.clock and k in [1,2]:
		return g.order
	if f.team and k==0 and g.linked[1]-g.clock<7 and g.hot==0 and f.position.z<g.masts[2].pos.z+2:
		return 2
	if k==1 and f.team and g.hot==0:
		return 1
	if k==3:
		return 2 if f.team else 0
	if k==4:
		return 0 if f.team else 2
	return g.hot

func watch(t: Guard):
	if t.held<0:
		for k in 3:
			var delta: Vector3 = t.position-g.masts[k].pos
			if delta.length()>12:
				continue
			var best := 0.0
			for i in town.link[town.stops[k]]:
				var dir: Vector3 = town.sites[i]-g.masts[k].pos
				var align := dir.normalized().dot(delta.normalized())
				if align>best:
					best = align
					entries[k] = i
		return
	var k := t.held
	if entries[k]<0 or g.clock<next_count:
		return
	if lanes[k]==entries[k]:
		camp[k] += 1
	else:
		lanes[k] = entries[k]
		camp[k] = 1
	if camp[k]>=2 and remembered!=k:
		g.say(g.guards[1],"They know our route to "+g.RADIO[k]+"!",true)
		remembered = k
		flank_lane = lanes[k]
	next_count = g.clock+8
	entries[k] = -1

func clear(a: Vector3,b: Vector3) -> bool:
	var v: Vector3 = g.flat(b-a).normalized().cross(Vector3.UP)*0.54
	var h := Vector3.UP*0.7
	return not g.ray(a+h+v,b+h+v) and not g.ray(a+h-v,b+h-v)

func think(f: Guard):
	var now: float = g.clock
	var team := f.team
	var k := f.id%5
	var goal := radio(f)
	var p: Vector3 = g.masts[goal].pos
	var target: Vector3 = p
	var mode := "hold"
	var skill: float = (0.32+0.67*Yard.hard) if team else 0.38
	var flank := k==2
	var wounded := f.hp<0.29 and now-f.last_hit<6
	if f.job==1 and now>f.gear:
		for t in g.guards:
			if t.team==team and (t.dead>0 or t.hp<0.52) and t.position.distance_to(f.position)<9:
				if t.position.distance_to(f.position)<5.5:
					g.tool(f)
					wounded = f.hp<0.29
				elif t.dead>0:
					target = t.position
					mode = "help"
				break
	if f.cell:
		var best := 9999.0
		for m in g.masts:
			var d: float = f.position.distance_to(m.pos)+(11 if m.flags & (2-team) else 0)
			if d<best:
				best = d
				target = m.pos
		mode = "deliver"
	elif wounded:
		mode = "retreat"
		var best := f.base.distance_to(f.position)
		target = f.base
		for c in g.cases:
			if c.kind==1 and c.ready<=now and c.node.position.distance_to(f.position)<best:
				best = c.node.position.distance_to(f.position)
				target = c.node.position
		if f.mode!=mode:
			g.say(f,"Hit! Falling back.")
	elif mode=="hold":
		if g.drop_site>=0 and (k==2 or (k==4 and f.position.distance_to(g.drop.position)<18)):
			target = town.sites[g.drop_site]
			mode = "race"
			if f.mode!=mode:
				g.say(f,"Going for the crate!")
		elif k==1 and not team and now>=g.order_end and g.player.dead<=0 and g.player.held<0:
			target = g.player.position
			mode = "escort"
		elif flank and team and remembered==goal and flank_lane>=0 and g.masts[goal].team!=0:
			target = town.sites[flank_lane]
			mode = "intercept"
		else:
			target += Vector3.RIGHT.rotated(Vector3.UP,f.id*2.48)*1.85
	if f.mode!=mode or f.goal!=goal:
		f.course = -1
		f.mode = mode
		f.goal = goal
	if now-f.last_hit>5.5 and f.hp<0.6:
		f.hp += 0.028
	var best := 100.0
	var mark := -1
	for t in g.guards:
		if t.team==team or t.dead>0:
			continue
		var d := f.position.distance_to(t.position)
		if d>g.sight or d>31.0:
			continue
		var noisy: bool = t.job!=2 and now-t.last_fire<1.6
		if d>8 and not noisy and t.id!=f.target and -f.basis.z.dot(f.position.direction_to(t.position))<(-0.46 if t.job!=2 else 0.05):
			continue
		var cost := d-4*int(t.id==f.target)-5*int(t.cell)-4*int(t.held==goal)
		if cost<best and not g.ray(g.eye(f),g.eye(t),1|8):
			mark = t.id
			best = cost
	var visible := mark>=0
	if visible:
		var t: Guard = g.guards[mark]
		if mark!=f.target:
			f.fire = maxf(f.fire,now+0.65-0.38*skill)
			if team and mark==0:
				Yard.did("chased")
			if not team and now>report:
				report = now+4.8
				g.say(f,"Contact at "+g.RADIO[t.held]+"!" if t.held>=0 else "Contact! Covering you.")
		f.target = mark
		f.memory = g.eye(t)
		f.seen = now
		if mark==0:
			watch(t)
	elif now-f.seen>1.35 or f.target<0 or g.guards[f.target].dead>0:
		if team and f.target==0 and g.player.dead<=0:
			Yard.did("shake off")
		f.target = -1
	if f.low and now>f.stand_up:
		f.crouch(false)
	elif not f.low and f.target>=0 and f.hp<0.58 and f.fire-now>0.26 and f.is_on_floor():
		var cover: Dictionary = g.ray(f.position+Vector3.UP*0.76,f.memory,1|8)
		if cover and cover.position.distance_to(f.position)<2.35:
			f.crouch(true)
			f.stand_up = now+0.58
	var offset := target-f.position
	var here : int = town.nearest(f.position)
	var dest : int = town.nearest(target)
	var going: Vector3 = g.flat(offset)
	var blocked := false
	if going.length()>3.3:
		blocked = not clear(f.position,target)
		if (blocked or target.y-f.position.y>1.6) and here!=dest:
			if f.course<0 or f.position.distance_to(town.sites[f.course])<1.6 or g.flat(f.position-town.sites[f.course]).length()<1.3:
				f.course = town.next[dest][here]
				if flank and mode=="hold" and absf(f.position.z-p.z)>13 and here<25 and absf(p.x-f.position.x)>8:
					for way in town.link[here]:
						var v2: Vector3 = town.sites[way]-town.sites[here]
						if v2.x*(p.x-f.position.x)>0:
							f.course = way
			going = g.flat(town.sites[f.course]-f.position)
			if here!=f.course and g.flat(town.sites[here]-f.position).length()>1.0 and not clear(f.position,town.sites[f.course]):
				going = g.flat(town.sites[here]-f.position)
		else:
			f.course = -1
	if f.target>=0:
		var t: Guard = g.guards[f.target]
		var sightline: Vector3 = f.memory-g.eye(f)
		var dist := sightline.length()
		f.rotation.y = g.bearing(sightline)
		if f.job==0 and f.gear<=now and (f.held>=0 or wounded) and dist>5 and visible:
			g.tool(f)
		if not f.low and now>=f.fire and dist>0.1 and (visible or f.job!=2):
			var speed := 25.0+skill*8
			var lead := t.velocity*dist/speed*(0.22+skill*0.76) if visible else Vector3.ZERO
			var aim := sightline+lead
			var scatter := (0.104-0.084*skill)*maxf(6,dist)
			aim.x += Yard.r.randfn()*scatter
			aim.z += Yard.r.randfn()*scatter
			aim.y += Yard.r.randfn()*scatter*0.61
			f.aim = aim.normalized()
			var power := (0.118+0.073*skill) * (1.35 if f.job==2 else 1.0)
			g.launch(f,g.eye(f),f.aim,speed,power)
			f.rounds -= 1
			f.fire = now + (0.49 if f.job!=2 else 0.69) - skill*0.23
			if f.rounds<=0:
				f.fire += 1.8
				f.rounds = g.weapons[f.job][1]
			if not visible:
				g.say(f,"Pinning them. Move!")
		if mode=="hold" and f.held==goal and dist>2.8:
			var strafe: Vector3 = g.flat(sightline).normalized().cross(Vector3.UP)*sin(now*2.35+f.id)
			going = strafe*2.2+(p-f.position)*0.79
		elif flank and visible and dist>7 and not blocked and mode=="hold":
			going = going.normalized()+sightline.normalized().cross(Vector3.UP)*0.64
		elif mode=="intercept" and offset.length()<3:
			going = sightline.normalized().cross(Vector3.UP)*cos(now*3.5)*1.5
	else:
		f.rotation.y = g.bearing(going) if going.length()>1 else PI*team
	if mode=="escort" and offset.length()<3.2:
		going = Vector3.ZERO
	var run := 4.65+1.5*skill
	var travel: Vector3 = g.flat(going).normalized()*run*minf(1.0,going.length()*0.78)
	if f.position.distance_to(f.old)<0.21 and f.is_on_floor() and travel.length()>2.8 and now>f.until:
		f.velocity.y = 8.9
		f.course = -1
		f.until = now+0.55
	if now<f.until:
		var sign_ := 1 if f.id%2 else -1
		travel = travel.rotated(Vector3.UP,sign_*1.1)
	if flank and f.gear<=now and going.length()>7 and not blocked and f.is_on_floor():
		f.walk = going
		g.tool(f)
	for t in g.guards:
		if t!=f and t.dead<=0 and t.position.distance_squared_to(f.position)<1.38:
			travel += g.flat(f.position-t.position).normalized()*4.35
	if f.target<0 and f.held==goal and travel.length()<1.5:
		f.rotation.y = lerp_angle(f.rotation.y,PI*team+sin(now*0.86+f.id)*1.1,0.53)
	f.walk = Vector3.ZERO if f.low else travel.limit_length(run)
	f.old = f.position

