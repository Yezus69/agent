extends RefCounted

const Runner := preload("res://play/last_one/runner.gd")
const U := Vector3.UP
var g

func step():
	for f in g.fighters:
		if not f.number or f.hp<=0:
			continue
		if (g.ticks+f.number*5)%9 == 0:
			think(f)

func think(f: Runner):
	var t: float = g.elapsed
	if f.gliding:
		var to := g.flat(f.dest-f.position) as Vector3
		f.velocity = to.limit_length(5.0)-U*(5+f.daring)
		f.position += f.velocity*0.15
		var p: Vector3 = g.island.ground(f.position)
		if f.position.y<=p.y:
			var c: Vector2i = g.island.free_cell(f.position)
			f.position = g.island.ground(Vector3(c.x,0,c.y))
			f.gliding = false
		return
	var danger: bool = g.flat(f.position-g.center).length() > g.radius-3
	var run: bool = danger or (g.closing and g.flat(f.position-g.next).length()>g.RINGS[g.phase+1]*0.94 and g.remains<21+f.skill*7)
	if f.healing and t>=f.healing:
		g.heal(f)
	if f.hand>=3 and f.ammo<=0:
		if f.spare:
			f.exchange()
		else:
			f.hand = 0
	if (g.ticks+f.number*5)%36 == 0 or f.focus>=0:
		notice(f)
	if f.focus>=0:
		var e: Runner = g.fighters[f.focus]
		var d := e.position.distance_to(f.position)
		if not danger or d<4:
			if fight(f,e,d,run):
				return
	if f.hp<62 and f.dressings and not f.healing and f.focus<0:
		f.healing = t+2.1
	if f.wind:
		f.wind = 0
	if run and f.reconsider > t+2:
		f.reconsider = 0
	if f.reconsider <= t:
		select(f,run)
	if is_instance_valid(f.target_loot):
		if f.position.distance_squared_to(f.target_loot.position)<3.5 and g.ray(f.eye(),f.target_loot.position+U*0.5).is_empty():
			g.take(f,f.target_loot)
			f.target_loot = null
			f.route.clear()
			f.rest = t+1.1+Yard.r.randf()*3
			f.reconsider = f.rest
	f.low = not run and f.hand>0 and (f.daring<0.48 or f.rest>t or f.search_until>t)
	var speed := (5.9 if run else (1.85 if f.low else 3.65))+f.skill
	if f.healing:
		speed *= 0.5
	if f.position.y < 0.08:
		speed *= 0.55
	f.velocity = Vector3.ZERO
	if (f.rest<t or run) and f.leg<f.route.size():
		var target := f.route[f.leg]
		var delta: Vector3 = g.flat(target-f.position)
		for d in g.island.doors:
			if not d.open and d.p.distance_squared_to(f.position)<3.24 and d.p.distance_squared_to(target)<d.p.distance_squared_to(f.position)+1:
				g.island.slide(d)
		travel(f,delta.limit_length(speed*0.15))
		if delta.length()<=speed*0.15+0.01:
			f.leg += 1
	else:
		f.reconsider = minf(f.reconsider,t+0.95) if run else f.reconsider
	g.update_grass(f)

func travel(f: Runner,delta: Vector3):
	f.velocity = delta/0.15
	f.position = g.island.ground(f.position+delta)
	if delta.length_squared()>0.001:
		f.face = atan2(-delta.x,-delta.z)

func select(f: Runner,run: bool):
	var t: float = g.elapsed
	var to: Vector3 = g.next
	f.target_loot = null
	if run:
		var radial: Vector3 = g.flat(f.position-g.next).normalized()
		to += radial.rotated(U,Yard.r.randf_range(-0.45,0.45))*lerpf(0.82,0.47,f.daring)*g.RINGS[g.phase+1]
		f.rest = 0
		f.reconsider = t+2.0
	elif f.search_until>t and f.hand:
		to = f.memory
		f.rest = 0
		f.reconsider = t+2.5
	else:
		var hungry := f.hand<3 or f.armor<10 or (f.ammo<6 and f.hand>=3)
		var best := 114.0 if f.hand==0 else (39.0 if hungry else 7.0)
		for n in g.loot:
			var gap := f.position.distance_to(n.position)
			if gap>=best or n == g.island.vault:
				continue
			if g.flat(n.position-g.center).length()>g.radius-2:
				continue
			if f.hand>=3 and n.get_meta("gear")[0]<3:
				continue
			f.target_loot = n
			best = gap
		if f.target_loot:
			to = f.target_loot.position
			f.reconsider = t+6.5
		else:
			f.rest = t+Yard.r.randf_range(1.0,10.0)*(1.1-f.daring)
			to = f.position+g.island.polar(Yard.r.randf()*TAU,Yard.r.randf_range(7,32))
			if g.flat(to-g.center).length()>g.radius*0.95 or to.length()>151:
				to = f.position.lerp(g.next,0.22)
			if f.daring<0.48 and f.hand:
				var gap := 34.0
				for p in g.island.grass:
					var dist: float = p.distance_to(f.position)
					if dist<gap and g.flat(p-g.center).length()<g.radius-2:
						gap = dist
						to = p
				if gap<3.0:
					f.rest = t+Yard.r.randf_range(14.0,27.0)
			f.reconsider = f.rest+Yard.r.randf_range(6.0,12.0)
	f.dest = to
	f.route = g.island.path(f.position,to)
	f.leg = 0

func notice(f: Runner):
	var best := 13+f.skill*11
	var focus := -1
	var t: float = g.elapsed
	for e in g.fighters:
		if e == f or e.hp<=0 or e.gliding:
			continue
		var d := f.position.distance_squared_to(e.position)
		if d>2500:
			continue
		var sound: bool = (t-e.reported < 0.7 and d<(2401 if e.hand>=5 else 289)) or (not e.low and e.velocity.length_squared()>8 and d<100)
		if sound and f.daring>0.34 and f.focus<0 and f.search_until<t:
			f.memory = e.position
			f.search_until = t+4.5
			f.reconsider = 0
		if d>=best*best:
			continue
		if f.hidden_in_grass and f.daring<0.42 and d>92 and t-f.last_seen>5:
			continue
		if d>81 and not sound and e.number!=f.focus and Vector3.FORWARD.rotated(U,f.face).dot(f.position.direction_to(e.position))<0.25:
			continue
		if not g.seen(f,e):
			continue
		best = sqrt(d)
		focus = e.number
	if f.focus != focus:
		f.wind = 0
		f.reconsider = 0
	f.focus = focus
	if focus>=0:
		f.memory = g.fighters[focus].position
		f.search_until = t+4
		f.last_seen = t

func fight(f: Runner,e: Runner,d: float,run: bool) -> bool:
	var w := f.hand
	var t: float = g.elapsed
	if d>g.REACH[w]-0.25:
		if run or not w and d>3:
			return false
		if f.reconsider<t:
			f.route = g.island.path(f.position,e.position)
			f.leg = 0
			f.reconsider = t+0.75
		return false
	f.low = w>=3 and f.daring<0.45
	f.velocity = Vector3.ZERO
	if not f.wind and f.ready_at<=t and not f.healing:
		f.wind = t+(0.44 if w<3 else 1.12)-f.skill*(0.27 if w<3 else 0.81)
		f.aim = e.eye()-U*0.25
		f.act("attack1" if w<3 else ("bow_aim" if w==3 else "rifle_aim"),f.wind)
	elif f.wind and t>=f.wind:
		var spread := (1.06-0.92*f.skill)*(0.57+d*0.044)
		var point := f.aim.lerp(e.eye()-U*0.24,0.57+f.skill*0.38)
		if w==3 or w==4:
			var flight := d/(39 if w==3 else 62)
			point += (U*5*flight+e.velocity)*flight*f.skill
		if w>=3:
			point += Vector3(Yard.r.randfn(),Yard.r.randfn()*0.7,Yard.r.randfn())*spread
		g.fire(f,point,w)
		f.ready_at += (1-f.skill)*0.74
		f.wind = 0
	elif not f.wind and w>=3:
		var dir := f.position.direction_to(e.position).rotated(U,1.82 if sin(t*1.76+f.number)>0 else -1.82)
		var step := dir*0.32
		if not g.island.grid.is_point_solid(g.island.cell(f.position+step)):
			travel(f,step)
	f.face = atan2(f.position.x-e.position.x,f.position.z-e.position.z)
	return true

