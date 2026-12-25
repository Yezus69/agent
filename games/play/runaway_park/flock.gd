extends RefCounted

const NAMES = [
	["Pip","mini_game_variety/dog","Peep","mini_game_variety/duck","PIP?"],
	["Zip","cute_monsters/deer","Skip","ultimate_monsters/bunny","ZOOOM!"],
	["Tango","ultimate_monsters/monkroose","Mango","ultimate_monsters/cat","Ki ki!"],
	["Nib","cute_monsters/pig","Crumb","mini_game_variety/bear","Mmm?"],
	["Flop","ultimate_monsters/dog","Dozy","cute_monsters/panda","Zzz..."],
	["Root","cute_monsters/mushroom","Spud","ultimate_monsters/mushnub","Pop!"],
	["Skim","cute_monsters/penguin","Finn","ultimate_monsters/fish","Splish!"],
	["Bump","ultimate_platformer/crab","Bud","cute_monsters/cactus","BOING"],
	["Flick","ultimate_monsters/pigeon_2555","Flare","ultimate_monsters/dragon","Wheee!"],
	["Rumble","cute_monsters/yeti","Thunder","ultimate_monsters/dino","GRRR!"],
	["Dapple","cute_monsters/chicken","Dot","ultimate_monsters/chicken","Cheep!"],
	["Zig","ultimate_monsters/frog","Zag","ultimate_monsters/birb","Tik tik!"]]
const TIPS = [
	"Curious. Wait for a sniff, then swing B.",
	"X lowers the rail. Cut across the sprint.",
	"Cut inside the turn around the tree.",
	"Take a red apple. Let it come to you.",
	"Plays dead. Wait for it to blink.",
	"Find 3 parts. X sets a snare at a hole.",
	"Sweep when it comes up for air.",
	"Jump onto its shell. Nets bounce off.",
	"Ramp or cable car. Sweep on the roof.",
	"Dodge the charge. Net it while dazed.",
	"Find the gold tuft among the lookalikes.",
	"ZL creeps. Get behind it, out of the wind."]
const U = Vector3.UP
var g
var land
var bees := []
var twins := []

func build(game,r):
	g = game
	land = g.land
	var homes = [0,1,2,3,4,5]
	for k in 6:
		var j:int = r.randi_range(k,5)
		var v = homes[j]
		homes[j] = homes[k]
		homes[k] = v
	for i in 12:
		var k := i/2
		var a := NAMES[i] as Array
		var alt:int = 2*r.randi_range(0,1)
		var size:float = [1.05,1.36,1.25,1.25,1.2,1.0,1.1,1.2,0.95,1.82,0.94,1.25][i]
		var p:Vector3 = land.at(k,-9 if i%2==0 else 9,0)
		match i:
			0: p = land.ds[0].b*Vector3(-1.55,0,-5.8)
			1: p = land.at(0,0,2)
			5: p = g.pins[0].position
			8: p = land.at(4,-9,-1.5,3.2)
			10: p = land.at(5,-9-land.maze_sign*4,-5.5)
		var n:Node3D = g.pin(p,a[alt],i==9,Vector3(1,size,1))
		n.rotation.y = land.ds[k].b.get_euler().y+PI
		g.wild.append({"n":n,"start":p,"tag":a[alt],"model":a[alt+1],"size":size,"call":a[4],"home":homes[k],
			"phase":r.randf_range(0,TAU),"timer":0.0,"state":"idle","dir":Vector3.ZERO,"fast":false,"caught":false,
			"saved":false,"delivered":false,"held":false,"last":p,"active":false,"v":Vector3.ZERO,"tint":r.randf()})
		if i==10:
			for dx in [-1,1]:
				twins.append(g.pin(p+Vector3.RIGHT*dx,"Lookalike"))
	for k in range(1,6):
		var d = land.ds[k]
		var pos:Vector3 = land.land(-d.b.z*32+d.b.x*d.bend)
		bees.append({"n":g.pin(pos,"Stinging bee",true),"start":pos,"timer":0.0,"state":"idle","dir":Vector3.ZERO})

func tip(i:int) -> String:
	var a = g.wild[i]
	match i:
		1: if g.shut: return "Rail down! Sweep as it doubles back."
		2: if g.fruit: return "Herd both together for a twin scoop!"
		4: if a.state=="sleep": return "Wait for the blink..."
		5: if a.held: return "Caught in the snare!  B to scoop"
		6: if a.state == "dive": return "Underwater. Watch the bubbles"
		9: if a.state=="rest": return "Dizzy!  B to scoop"
	return TIPS[i]

func can(i:int,above:bool) -> bool:
	var a = g.wild[i]
	match i:
		1: return g.shut or not a.fast
		3: return g.fruit and a.state=="eat"
		4: return a.state=="blink"
		5: return a.held
		6: return a.state!="dive"
		7: return above
		8: return g.me.position.y>=a.start.y-0.45
		9: return a.state=="rest"
		11:
			var gap:Vector3 = (g.me.position-a.n.position).slide(U).normalized()
			return a.timer>0 or above or (g.sneak and (gap.dot(g.wind)>0 or gap.dot(-a.n.basis.z)<0))
	return true

func _advance(a,p:Vector3,dt:float):
	var n:Node3D = a.n
	var v := (p-n.position)/dt
	a.fast = v.slide(U).length_squared()>6.0
	if v.slide(U).length_squared()>0.01:
		n.rotation.y = lerp_angle(n.rotation.y,atan2(-v.x,-v.z),0.52)
	n.position = p
	if g.view and p.distance_squared_to(a.last)>1.9 and g.near(p,25):
		g.view.track(a)
		a.last = p

func step(tick:float):
	for i in 12:
		var a = g.wild[i]
		if a.saved or i==g.latch:
			continue
		if i in g.loadout:
			a.n.position = g.me.position
			continue
		var n:Node3D = a.n
		var start:Vector3 = a.start
		var gap:Vector3 = (g.me.position-n.position).slide(U)
		var dist := gap.length()
		var p := n.position
		var b:Basis = land.ds[i/2].b
		var pace := 1.0 + Yard.hard*0.52
		var dt := tick
		a.timer -= dt
		var q:float = g.t+a.phase
		if i>0 and dist>26 and not a.active:
			if g.sim%12 != 3*(i%4):
				continue
			dt *= 4
		match i:
			0:
				if dist<8 and dist>1.32 and g.me.position.length()<9 and g.speed<6.0:
					p += gap.normalized()*dt*2.8
				elif dist>6:
					p = p.move_toward(start,dt*1.6)
				else:
					n.rotation.y = atan2(-gap.x,-gap.z)
			1:
				a.phase += dt*(0.28 if dist>10 else 0.99*pace)
				var z := -0.6+8.4*sin(a.phase)
				if g.shut:
					z = clampf(z,-8,5.85)
				p = land.at(0,1.55*cos(a.phase),z)
			2:
				a.phase += dt*(1.35*pace if dist<8 else 0.35)
				p = start+Vector3(4.3,0,0).rotated(U,a.phase)
			3:
				if g.fruit and dist<19:
					if not a.active:
						Yard.did("lure")
					a.active = true
					a.state = "eat" if dist<3.9 else "run"
					if dist>1.27:
						p += gap.normalized()*dt*4.6
					p = start+(p-start).limit_length(16.8)
				else:
					a.state = "idle"
					a.active = false
					p = p.move_toward(start+b*Vector3(2*cos(q),0,1.4*sin(q)),dt*3)
			4:
				if dist<7 and a.timer<=0:
					if a.state=="sleep":
						a.state = "blink"
						a.timer = 2.25-Yard.hard
					else:
						a.state = "sleep"
						a.timer = 1.24+0.4*Yard.hard
				if dist>9:
					a.state = "idle"
					p = start+b.z*sin(q)
				if a.state=="blink":
					p -= gap.normalized()*dt*2
					p = start + (p-start).limit_length(4)
			5:
				if not a.held:
					if a.timer<=0.0:
						a.phase = float((int(a.phase)+1)%3)
						a.timer = 1.95
					var hole = int(a.phase)
					p = g.pins[hole].position
					if g.trap==hole:
						a.held = true
						g.effect("pick",p)
					n.visible = a.held or a.timer>0.68
			6:
				a.phase += dt*pace*(1.1 if dist<7 else 0.35)
				a.state = "dive" if fmod(q,4.8)<1.3+Yard.hard else "swim"
				p = start+Vector3(4.5,-1.45 if a.state=="dive" else -0.82,0).rotated(U,a.phase)
			7:
				p = start+b*Vector3(sin(q*1.5*pace)*1.75,0,cos(q)*1.1)
			8:
				p = start+b*Vector3(5.2*sin(q*pace),0.14+0.77*absf(cos(q*pace)),sin(2*q)*1.3)
			9:
				p = _charge(a,gap,dt,false)
			10:
				p = start+b*Vector3(0,0,sin(q)*0.86)
				for j in 2:
					twins[j].position = start+b*Vector3(1.62*cos(q+PI*j),0,1.32*sin(q+PI*j))
			11:
				var quiet:bool = g.sneak and (gap.normalized().dot(g.wind)>0 or gap.dot(-n.basis.z)<0)
				if dist<6 and not quiet and a.timer<=0:
					if not a.active:
						a.active = true
						a.phase = 0.0
					a.phase += dt
					var direction:Vector3 = -gap.normalized().rotated(U,signf(sin(a.phase*8))*0.89)
					a.v = a.v.lerp(direction*7*pace,0.42)
					if a.phase>2.1:
						a.timer = 1.5-0.6*Yard.hard
						a.active = false
					p = start+(p+a.v*dt-start).limit_length(6.6)
				elif dist>8:
					p = p.move_toward(start,dt*2)
		_advance(a,p,dt)
	for j in bees.size():
		var a = bees[j]
		var p:Vector3 = a.n.position
		var gap:Vector3 = (g.me.position-p).slide(U)
		if gap.length_squared()>240 and a.state=="idle":
			continue
		a.timer -= tick
		var next:Vector3 = land.land(_charge(a,gap,tick,true))+U*(0.84+0.13*sin(g.t*6))
		if p.distance_squared_to(next)>0.001:
			a.n.rotation.y = atan2(p.x-next.x,p.z-next.z)
		a.n.position = next

func _charge(a,gap:Vector3,dt:float,bee:bool) -> Vector3:
	var p:Vector3 = a.n.position
	var d := gap.length()
	var hard := Yard.hard
	var start:Vector3 = a.start
	var far := (p-start).slide(U).length()
	var area := 8.0 if bee else 7.0
	match a.state:
		"idle":
			if d<area and far<area and (not bee or not g.sneak):
				a.state = "chase"
				Yard.did("chased")
			else:
				p = p.move_toward(start+Vector3.RIGHT.rotated(U,g.t)*1.4,dt*3.0)
		"chase":
			p += gap.normalized()*dt*(3+2*hard)
			if d>10 or far>area:
				a.state = "idle"
			elif d<5.7:
				a.state = "wind"
				a.timer = 0.78-hard*0.32
				g.effect("warn",p+U)
				a.dir = gap.normalized()
		"wind":
			if a.timer<=0:
				a.state = "hit"
				a.timer = 0.48
		"hit":
			p += a.dir*(12+hard*3)*dt
			if d<(1.18 if bee else 1.65) and absf(g.me.position.y-p.y)<1.45:
				if g.dash>0:
					Yard.did("dodge a strike")
				else:
					g.hurt(0.25 if bee else 0.5,"Bee sting" if bee else "Charge",a.dir)
			if a.timer<=0 or far>area:
				a.state = "rest"
				a.timer = 2.7-hard
				g.effect("stun",p+U)
		"rest":
			if a.timer<=0:
				a.state = "idle"
	return p
