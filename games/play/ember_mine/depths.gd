extends RefCounted

const DOWN = Vector2i.DOWN
const UP = Vector2i.UP
const SIDES = [Vector2i.LEFT,Vector2i.RIGHT]
var beasts := []
var cadence := 0
var wave := 0
var boss := Node3D.new()
var pursuit := 0.0
var phase := 0
var stun := 0.0
var bore := Vector2i.ZERO
var warning := {}
var fuses := {}
var spent := {}
var rumble := 0.0
var mote := Vector3.ZERO
var event := ""
var serial := 0

func build(g):
	for it in g.mine.nests:
		var n=Node3D.new()
		g.add_child(n)
		n.position = g.world(it[0])
		Yard.thing(n,"Blind coil" if it[1] else "Belfry bat",{"hurts":true,"size":Vector3(1.5,.84,1.1)})
		beasts.append({"node":n,"worm":it[1],"home":n.position,"goal":n.position,"hp":(3 if it[1] else 2)+int(Yard.hard>.62),"kind":"idle","wait":0.0,"ear":0.0,"offset":it[0].x*3.0,"point":n.position})
	g.add_child(boss)
	boss.position = g.world(g.mine.hearts[3])+Vector3.DOWN*10
	boss.hide()
	Yard.thing(boss,"The Maw",{"hurts":true,"size":Vector3(6,6,4)})

func mark(what,pos):
	event = what
	mote = pos
	serial += 1

func wake(g):
	phase = 1
	boss.show()
	rumble = 1
	Yard.did("boss phase")

func chase(g,dt):
	pursuit += dt
	var diff: Vector3 = g.miner.position-boss.position
	if phase == 1 and (g.mode=="lift" or g.cell.y == 0):
		phase = 2
		rumble = .7
		Yard.did("boss phase")
	if phase == 2 and g.cell.y == 0 and g.mode!="lift":
		phase = 3
		rumble = .7
	var speed = lerpf(2.0,3.58,Yard.hard)
	if phase == 1:
		var p=Vector2i(roundi(boss.position.x/g.S),roundi(-boss.position.y/g.S))
		if bore!=p:
			if bore.x!=0 and g.mine.tile(bore) and g.mine.hp(bore,g.grade)<1000:
				g.mine.tiles[bore]=g.mine.AIR
				g.mine.ores.erase(bore)
				g.mine.damage.erase(bore)
				flood(g.mine,bore)
				mark("fall",g.world(bore)+Vector3.UP)
				rumble=.22
			bore=p
		if g.mine.tile(p)!=g.mine.AIR:
			speed*=.57
	if phase == 2:
		var rise:float = g.mine.depths[3]*g.S
		speed = rise/(.18*g.mine.depths[3]+.5+lerpf(1.83,.96,Yard.hard))
	if phase == 3:
		speed = lerpf(4.0,5.3,Yard.hard)
	stun = maxf(0,stun-dt)
	if pursuit > 1.5 and stun<=0:
		boss.position = boss.position.move_toward(g.miner.position,speed*dt)
	if diff.length_squared()<9:
		g.die("Swallowed by the Maw")

func close(g) -> bool:
	for f in beasts:
		if f.hp>0 and f.kind!="idle" and f.node.position.distance_squared_to(g.miner.position)<5.9:
			return true
	return false

func noise(g,at):
	for f in beasts:
		if f.hp<=0 or not f.worm or f.node.position.distance_squared_to(at)>240: continue
		f.ear = 4.0 + 2*Yard.hard
		f.goal = at
		if f.kind == "idle":
			f.kind = "hunt"
			Yard.did("chased")

func hit(g,p:Vector3,splash=false):
	var got = false
	for f in beasts:
		if f.hp<=0 or f.node.position.distance_squared_to(p)>(31.0 if splash else 6.9):
			continue
		if f.kind=="idle" and f.worm and not splash: continue
		got=true
		f.hp -= 5 if splash else 1+int(g.grade>1)
		f.kind = "hurt"
		f.wait = 0.24
		f.node.position += (f.node.position-p).normalized()*.54
		Yard.did("hit")
		if f.hp<=0:
			Yard.did("down a foe")
			Yard.treat("Coil" if f.worm else "Bat")
			f.node.hide()
			g.air = minf(1,g.air+.12)
		mark("blood",f.node.position+Vector3.UP*.6)
	return got

func open(g,p):
	var m=g.mine
	for d in [UP,Vector2i.LEFT,Vector2i.RIGHT,DOWN]:
		if m.water.has(p+d):
			m.flow[p+d]=true
	if p.y<=1 or p in m.stairs or p in m.boards: return
	var length = 1
	for side in SIDES:
		for i in range(1,6):
			var q = p+i*side
			if q.x == 0 or m.tile(q) or q in m.stairs or q in m.boards:
				break
			length+=1
	if length < (5 if Yard.hard>.55 else 6): return
	var roof = p+UP
	if m.tile(roof) not in [m.SOIL,m.ROCK,m.RUBBLE] or p in spent or m.hearts.has(p): return
	spent[p]=true
	warning[p]=2.35-Yard.hard
	g.tell("Loose roof   •   L  Brace",1.3)
	rumble = .22

func tick(g,dt):
	rumble=maxf(0,rumble-dt)
	if phase:
		chase(g,dt)
	cadence+=1
	if cadence<6: return
	cadence=0
	wave+=1
	var m=g.mine
	var p:Vector2i=g.cell
	var pos:Vector3=g.miner.position
	var diving = m.water.get(p,0)>=3
	if p.y>0 and g.mode!="dead":
		if p.x==0:
			g.air=minf(1,g.air+.012)
		else:
			g.air=maxf(0,g.air-(.1+float(diving)*.53+.05*m.water.get(p,0))/(76.0-32*Yard.hard+g.grade*4))
		g.oil=maxf(0,g.oil-.1/(42+g.grade*8+8*g.wick-12*Yard.hard))
		if g.air<=0: g.hurt(.22,"Out of air")
		if m.tile(p+DOWN)==m.LAVA and not m.boards.has(p):
			g.hurt(.24,"Scorched")
		if diving:
			g.oil=maxf(0,g.oil-.005)
			if g.mode=="move" and g.dest!=p: Yard.did("swim")
	for f in beasts:
		if f.hp<=0: continue
		var near = f.node.position.distance_squared_to(pos)
		if near > 480 and f.kind=="idle": continue
		creature(g,f,pos,near)
	if wave%2==0:
		flow(m)
	for q in warning.keys():
		warning[q]-=.1
		if m.boards.has(q) or m.stairs.has(q) or not m.tile(q+UP):
			warning.erase(q)
		elif warning[q]<=0:
			var at=g.world(q)
			if pos.distance_to(at)<1.95:
				g.hurt(.33,"Cave-in")
			if q!=g.dest and q!=p and m.tile(q)==m.AIR and not q in m.water:
				m.tiles[q]=m.RUBBLE
				m.tiles[q+UP]=m.AIR
				flood(m,q+UP)
				m.damage.erase(q+UP)
			warning.erase(q)
			mark("fall",at+Vector3.UP)
			rumble = .42
	for q in fuses.keys():
		fuses[q]-=.1
		if fuses[q]>0: continue
		var at=g.world(q)
		fuses.erase(q)
		for d in [UP,DOWN,Vector2i.ZERO,Vector2i.LEFT,Vector2i.RIGHT,Vector2i(-1,1),Vector2i(1,1),Vector2i(1,-1),Vector2i(-1,-1)]:
			var t=q+d
			if m.tile(t) and m.hp(t,g.grade)<1000 and t.x!=0:
				g.dig(t)
		if phase and boss.position.distance_to(at)<6.8:
			stun=1.8
			Yard.did("stun")
		hit(g,at,true)
		if pos.distance_to(at)<4.25:
			g.hurt(.46,"Caught in blast")
		rumble=.65
		mark("boom",at+Vector3.UP)
		Yard.did("blow up")

func flood(m,p):
	for d in [UP,Vector2i.ZERO,Vector2i.LEFT,Vector2i.RIGHT]:
		if p+d in m.water:
			m.flow[p+d]=true

func pour(m,p,q,amt):
	m.water[p]-=amt
	if m.water[p]<=0:
		m.water.erase(p)
	if m.tile(q)==m.LAVA:
		m.tiles[q]=m.ROCK
	elif q.x!=0:
		m.water[q]=m.water.get(q,0)+amt
	flood(m,p)
	flood(m,q)

func flow(m):
	for p in m.flow.keys():
		m.flow.erase(p)
		if not m.water.has(p): continue
		var q=p+DOWN
		if m.tile(q)==m.LAVA:
			pour(m,p,q,1)
			continue
		if m.tile(q)==m.AIR and m.water.get(q,0)<4:
			pour(m,p,q,mini(m.water[p],4-m.water.get(q,0)))
			continue
		for d in SIDES:
			var t=p+d
			var diff=m.water[p]-m.water.get(t,0)
			if diff>=2 and m.tile(t) in [m.AIR,m.LAVA]:
				pour(m,p,t,diff/2)
				break

func clear(g,a:Vector3,b:Vector3):
	var k = ceili(a.distance_to(b))
	for i in range(1,k):
		var at = a.lerp(b,float(i)/k)/g.S
		if g.mine.tile(Vector2i(roundi(at.x),-roundi(at.y))):
			return false
	return true

func creature(g,f,pos:Vector3,near:float):
	var n:Node3D=f.node
	var at=n.position
	var worm:bool=f.worm
	f.wait -= .1
	f.ear -= .1
	if f.kind=="wind":
		if f.wait<=0:
			f.kind="bite"
			f.wait=.3
		return
	if f.kind=="bite":
		n.position=at.move_toward(f.point,1.24)
		if n.position.distance_squared_to(pos)<2.75 and g.mode!="lift":
			g.hurt((.15+Yard.hard*.16) if worm else (.13+Yard.hard*.11),"Blind coil" if worm else "Bat bite")
			f.kind="rest"
			f.wait=1.1
		elif f.wait<=0:
			Yard.did("dodge a strike")
			f.kind="rest"
			f.wait=.95
		return
	if f.wait>0: return
	if not worm and near<110 and g.mode!="lift" and clear(g,at,pos):
		if f.kind=="idle": Yard.did("chased")
		f.ear=2.4
		f.goal=pos
	if f.ear>0:
		f.kind="hunt"
		if near<8.3 and g.mode!="lift" and pos.y<-.5 and (worm or clear(g,at,pos)):
			f.kind="wind"
			f.point=pos
			f.wait=.8-Yard.hard*.35
			return
		var q = at.move_toward(f.goal,.1*((2.7 if worm else 3.6)+Yard.hard*1.8))
		if worm or clear(g,at,q):
			n.position=q
	else:
		f.kind="idle"
		var t=g.clock+f.offset
		if worm:
			n.position=at.move_toward(f.home,.26)
		else:
			n.position=at.move_toward(f.home+Vector3(.82*sin(t),.46+.26*cos(2*t),0),.26)

