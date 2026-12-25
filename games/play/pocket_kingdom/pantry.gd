extends Node3D

const U = Vector3.UP
var g
var start := Vector3(0,0.05,5)
var doors := []
var pot
var foods := []
var places := []
var mirror := 1.0
var span := 9.0
var long := 10.0
var floor_body
var was_held
var accepted := []
var served
var kettle := Vector3.ZERO
var fire := 0.0

func release(f,how):
	if how=="put" and g.near(kettle,2.85): served=f

func setup(game,r,n):
	g = game
	mirror = 1.0 if r.randi()%2 else -1.0
	span = r.randf_range(8.4,10.1)
	long = r.randf_range(9.3,11.2)
	kettle = Vector3(4.8*mirror,0,-3.6)
	pot = g.handle(self,kettle,"Supper pot",{"use":true,"size":Vector3(2.6,1.7,2.6)})
	g.block(pot,U*0.66,Vector3(2.25,1.32,2.25))
	floor_body = g.block(self,Vector3(0,-0.5,0),Vector3(2*span,1,2*long))
	box(0,4.9,-long-0.3,2*span+1,10,0.6)
	box(0,10,0,2*span+1,0.45,2*long+1)
	door(Vector3(0,0,-long+0.52),0,0)
	Yard.spot("runner",start,2.0)
	Yard.spot("kitchen",Vector3.ZERO,2.5)
	Yard.spot("hearth",kettle,2.4)
	Yard.road("runner","kitchen")
	Yard.road("hearth","kitchen")
	Yard.road("hearth","runner")
	Yard.road("kitchen","door0")
	Yard.road("hearth","door0")
	var thresholds := [0,1,3,5]
	var outside:float = long+6.5
	for s in [-1,1]:
		box(s*(span+0.25),4.8,0.5*long+1.5,0.5,10,long-3)
		box(s*(span+0.25),4.8,-0.5*long-1.5,0.5,10,long-3)
		box(s*(span+0.25),8,0,0.5,4,6.05)
		box(s*(span/2+1.5),5,long+0.24,span-3,10,0.5)
		box(s*span,1.4,outside,0.6,3.5,13)
		var m:float = mirror*s
		var h:float = 4.0*s
		var foot := Vector3(m*span,0,0)
		var rise := foot + Vector3(m*8,h,0)
		var middle := rise+Vector3(m*4.0,0,0)
		var id := str(s)
		Yard.spot("foot"+id,foot,2)
		Yard.spot("head"+id,rise,2)
		Yard.spot("room"+id,middle,2.2)
		Yard.road("kitchen","foot"+id)
		Yard.road("runner","foot"+id)
		Yard.road("foot"+id,"head"+id)
		Yard.road("head"+id,"room"+id)
		var angle := Basis(Vector3.BACK,atan(0.5*mirror))
		g.block(self,foot.lerp(rise,0.5)-U*0.24,Vector3(sqrt(80.0),0.4,6),angle,floor_body)
		for t in [-1,1]:
			box(m*(span+4),1.7,t*3.25,8,14,0.5)
			box(m*(span+13),h+3.8,t*5.75,10,8,0.55)
			box(m*(span+8),h+3.8,t*4.25,0.45,8,2.5)
		box(m*(span+13),h-0.5,0,10,1,11.5)
		box(m*(span+18.22),h+3.8,0,0.5,8,12)
		box(m*(span+13),h+7.7,0,10,0.36,12)
		for t in [-1,1]: box(m*(span+12),h+1,t*4.72,6,2,1.6)
		box(m*(span+4),7.8,0,8.1,0.4,7)
		var place := middle + Vector3(m*2,0,3.2)
		var slot := 1 if s<0 else 3
		if slot<n:
			door(middle+Vector3(5.4*m,0,-1),-m*PI/2,thresholds[slot],slot)
			Yard.road("room"+id,"door"+str(slot))
		places.append(place)
		Yard.spot("veg"+id,place,1.8)
		Yard.road("room"+id,"veg"+id)
	for side in [-1,1]:
		box(side*5.35,0.61,-long+1.58,4.35,1.22,1.7)
		box(side*(span-0.96),2,6.32,1.58,4,4.5)
	box(0,7.7,long+0.24,6,4.6,0.5)
	box(0,-0.5,outside,2*span,1,13)
	box(0,1.4,long+13,span*2,3.5,0.5)
	var p := Vector3(-mirror*4,0,outside)
	places.push_front(p)
	Yard.spot("garden",Vector3(0,0,outside),2.2)
	Yard.spot("arch",Vector3(0,0,long),1.7)
	Yard.spot("carrot",p,1.8)
	Yard.road("runner","arch")
	Yard.road("arch","garden")
	Yard.road("carrot","garden")
	door(Vector3(0,0,outside+5.9),PI,thresholds[2],2)
	Yard.road("garden","door2")
	doors.sort_custom(func(a,b):return a.id<b.id)
	for i in 3:
		var f := RigidBody3D.new()
		f.mass = 2.5
		f.collision_layer = 8
		f.collision_mask = 9
		f.position = places[i]+U*0.03
		f.freeze = true
		add_child(f)
		g.block(f,U*0.44,Vector3(0.84,0.88,0.84),Basis.IDENTITY,f)
		Yard.thing(f,g.VEG[i],{"good":true,"use":true})
		foods.append(f)

func door(at,yaw,cost,id:=0):
	var node = g.handle(self,at,"Country cupboard",{"use":true,"size":Vector3(4,4.8,3)})
	node.rotation.y = yaw
	Yard.spot("door"+str(id),at+node.basis.z*0.9,1.7)
	doors.append({"id":id,"node":node,"cost":cost})

func box(x,y,z,w,h,d):
	g.block(self,Vector3(x,y,z),Vector3(w,h,d),Basis.IDENTITY,floor_body)

func activate():
	for i in 3:
		if i not in accepted and g.spoons>=g.total:
			foods[i].freeze=false
			foods[i].add_to_group("carry")
	if g.art: g.art.doors()

func free_door():
	for entry in doors:
		if entry.cost<=g.spoons and g.maps[entry.id].first()>=0: return entry
	return null

func wants():
	if g.spoons < g.total:
		var entry = free_door()
		if entry:
			return g.need("Enter "+g.TITLES[g.maps[entry.id].kind],entry.node,1.1,"x" if g.near(entry.node.position,2.4) else "")
	elif g.cook<3:
		var i:int = g.recipe[g.cook]
		if g.hero.hands.holds==foods[i]:
			return g.need("Add "+g.VEG[i],pot,1.5,"x" if g.near(kettle,2.6) else "")
		return g.need("Get "+g.VEG[i],foods[i],0.8,"x" if g.near(foods[i].position,1.75) else "")
	else: return g.need("Stir",pot,1.5,"x" if fire>=2.0 else "")
	return []

func objective() -> String:
	if g.spoons==g.total:
		if g.cook==3: return "Stir at the boil!" if fire>=2.0 else "Simmer..."
		return "Recipe   "+g.VEG[g.recipe[g.cook]]
	var entry = free_door()
	if not entry: return ""
	return ["Hall","Cellar","Garden","Loft"][entry.id]+"   "+g.TITLES[g.maps[entry.id].kind]

func restore(i):
	var f = foods[i]
	f.freeze = false
	f.linear_velocity = Vector3.ZERO
	f.angular_velocity = Vector3.ZERO
	f.collision_layer = 8
	f.collision_mask = 9
	f.transform = Transform3D(Basis.IDENTITY,places[i]+U*0.03)

func step(dt,use):
	var h = g.hero
	if g.spoons<g.total:
		for entry in doors:
			if g.near(entry.node.position,2.55):
				var m = g.maps[entry.id]
				var lock:bool = entry.cost>g.spoons
				g.explain = ("Needs %d spoons"%entry.cost) if lock else ("X  "+g.TITLES[m.kind] if m.first()>=0 else "All done!")
				if use and not lock and m.first()>=0:
					g.enter(m)
					return
		if g.near(kettle,2.8): g.explain = "Pot needs all %d spoons"%g.total
		return
	if g.cook==3:
		fire+=dt
		if g.near(kettle,2.8):
			if fire>=2:
				g.explain = "X  Stir!"
				if use:
					g.mode="finish"
					g.freeze=2.0
					h.stop()
					h.look.play("cheer",2)
					g.sparkle(kettle+U*2)
					Yard.did("stir")
					Yard.did("cook")
					Yard.gain(0.045,"Supper is ready")
			else: g.explain="Wait for bubbles..."
		return
	for i in 3:
		if i in accepted: continue
		var f = foods[i]
		if h.hands.holds == f:
			if was_held!=f: Yard.did("take")
			continue
		if f.position.y < -6 or absf(f.position.x)>span+18 or f.position.z>long+13 or f.position.z< -long:
			restore(i)
		if g.near(f.position,1.9) and not h.hands.holds:
			g.explain = "X  Lift "+g.VEG[i]
			if use and not was_held and not served:
				h.hands.take(f)
				continue
		if served==f or (f.position.distance_to(kettle+U*1.6)<1.48 and f.linear_velocity.y<=0.15):
			served=null
			if i==g.recipe[g.cook]:
				f.freeze = true
				f.collision_layer = 0
				f.collision_mask = 0
				f.position = kettle+U*1.25
				f.hide()
				f.remove_from_group("carry")
				Yard.forget(f)
				accepted.append(i)
				g.cook+=1
				g.sparkle(kettle+U*1.8)
				Yard.did("sort")
				Yard.did("come back with it")
				Yard.gain(0.055,g.VEG[i]+" in the pot")
				g.say(g.VEG[i]+" in!",1.5)
			else:
				restore(i)
				g.say("First, "+g.VEG[g.recipe[g.cook]]+"!")
			break
	if h.hands.holds and g.near(kettle,2.85): g.explain = "X  Add to pot"
	was_held = h.hands.holds

