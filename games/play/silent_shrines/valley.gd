extends RefCounted
const Court = preload("res://play/silent_shrines/court.gd")
const N = 163
const U = Vector3.UP
var g
var heights := PackedFloat32Array()
var trail := PackedFloat32Array()
var stops := []
var segments := []
var peaks := []
var seed_a:float
var seed_b:float
var side:float
var base:Vector3
var tower:Vector3
var ring := []
var pastures := []

func setup(game,r):
	g=game
	seed_a=r.randf_range(1,60)
	seed_b=r.randf_range(1,60)
	side=1 if r.randf()>0.5 else -1
	base=Vector3(r.randf_range(-8,8),0,r.randf_range(-8,8))
	g.gate = base+Vector3(0,0.28,15)
	g.start = base+Vector3(side*5.5*cos(seed_a),2.4,33+sin(seed_b)*4.5)
	tower=base+Vector3(side*10,2,26)
	g.tower=tower
	var types = [0,1,2,3,4,5,6,7,8]
	for j in 4:
		var a = PI*0.5*(j+0.5)+r.randf_range(-0.32,0.32)
		var radius = r.randf_range(76,94)+g.hard*21
		var dir = Vector3(sin(a),0,cos(a))
		var pos = base+dir*radius+U*r.randf_range(5,17)
		var c = Court.new()
		g.add_child(c)
		c.position = pos
		c.rotation.y = a+PI+r.randf_range(-0.32,0.32)
		c.setup(g,r,types.pop_at(r.randi_range(0,types.size()-1)),j)
		g.courts.append(c)
		var foot:Vector3 = c.to_global(Vector3(0,-0.25,14))
		var elbow:Vector3 = base + dir.rotated(U,r.randf_range(-0.19,0.19))*radius*0.64 + U*r.randf_range(3,10)
		var hub:Vector3=base+dir*30+U*2
		if j in [0,3]: hub.z = maxf(hub.z,base.z+19)
		ring.append(hub)
		stops.append([hub,elbow,foot,c.entry])
		pastures.append(elbow+dir.cross(U)*7)
		for i in 3: segments.append([stops[j][i],stops[j][i+1]])
	segments.append([g.gate,g.start])
	var spine = [g.start,ring[0],base+Vector3(31,0,0),ring[1],base+Vector3(0,2,-29),ring[2],base+Vector3(-31,0,0),ring[3],g.start]
	for j in spine.size()-1: segments.append([spine[j],spine[j+1]])
	for j in 36:
		var a = TAU*j/36
		peaks.append([Vector3(sin(a),0,cos(a))*r.randf_range(152,218), r.randf_range(26,90)])
	heights.resize(N*N)
	trail.resize(N*N)
	trail.fill(120.0)
	for i in N:
		for j in N:
			var x := float(2*j-N+1)
			var z := float(2*i-N+1)
			var d := Vector2(x,z).length()
			var h = 7.0 + 3*sin(seed_a+x*0.13+z*0.09)+3*sin(z*0.16+seed_b)+4*cos(x*0.066-z*0.123+seed_a)
			h += 0.6*sin(x*0.47 + z*0.28+seed_b)+0.45*cos(x*0.36-z*0.37)
			h=lerpf(2,maxf(h,1.6),smoothstep(29,58,d))
			heights[i*N+j]=h+maxf(d-122,0)*0.78
	for s in segments: carve(s[0]-base,s[1]-base)
	for i in N:
		for j in N:
			var x := float(2*j-N+1)
			var z := float(2*i-N+1)
			var d := Vector2(x,z).length()
			var h := heights[i*N+j]
			var river := absf(z-stream(x))
			h = lerpf(-0.45,h,smoothstep(2,9,river))
			h = lerpf(-1.25,h,smoothstep(15,23,d))
			if absf(x)<5 and z>12: h=lerpf(h,0.18+1.82*smoothstep(16,26,z),1-smoothstep(3,5,absf(x)))
			for c in g.courts:
				var dist = g.flat(Vector3(x,0,z)+base,c.position)
				if dist<24: h=lerpf(c.position.y-0.24,h,smoothstep(16,24,dist))
				if dist<14 and c.kind in [2,3,8]: h-=2.8*(1-smoothstep(9,14,dist))
			var td = g.flat(Vector3(x,0,z)+base,tower)
			h = lerpf(2,h,smoothstep(5,8,td))
			heights[i*N+j]=h
	var floor_body = StaticBody3D.new()
	g.add_child(floor_body)
	floor_body.position=base
	floor_body.scale=Vector3.ONE*2
	var field = HeightMapShape3D.new()
	field.map_width=N
	field.map_depth=N
	var data:=heights.duplicate()
	for i in data.size(): data[i]*=0.5
	field.map_data=data
	g.shape(floor_body,field,Vector3.ZERO)
	for k in 4:
		var a = k*PI*0.5
		var edge = g.block(g,base+Vector3(0,30,159).rotated(U,a),Vector3(330,140,2),"none")
		edge.rotation.y = a
	g.block(g,tower+U*5.87,Vector3(4,11.74,4),"tower")
	g.block(g,tower+U*11.79,Vector3(5.45,0.42,5.45),"stone")
	g.thing(g,tower,"survey tower",Vector3(5,12,5))
	Yard.spot("ladder",tower+Vector3(0,0,3.32))
	Yard.spot("fork",g.start,3.1)
	Yard.road("ladder","fork")
	Yard.spot("lookout",tower+Vector3(0,12,1.6))
	Yard.road("ladder","lookout","climb")
	Yard.spot("gate",g.gate,2.6)
	Yard.spot("basin",base+Vector3(0,0,6.8),4)
	Yard.road("gate","basin","door",func():return g.seals==4)
	Yard.spot("stone heart",base,3)
	Yard.road("basin","stone heart")
	line("fork","gate")
	var last="fork"
	for j in range(1,spine.size()):
		var node = "fork" if j==spine.size()-1 else "shore%d"%j
		if node!="fork": Yard.spot(node,on_ground(spine[j]),3.0)
		line(last,node)
		last=node
	for j in 4:
		var cs = stops[j]
		var name:String = g.courts[j].title
		last="shore%d"%(1+j*2)
		for k in [1,2,3]:
			var node = name if k==3 else name+str(k)
			if k<3: Yard.spot(node,on_ground(cs[k]),2.8)
			line(last,node)
			last=node

	scatter(r)
func line(a,b):
	var p:Vector3=Yard.spots[a].pos
	var q:Vector3=Yard.spots[b].pos
	var n=ceil(g.flat(p,q)/11)
	var last=a
	for j in range(1,int(n)):
		var key=a+"."+str(j)+"."+b
		Yard.spot(key,on_ground(p.lerp(q,j/n)),2.9)
		Yard.road(last,key)
		last=key
	Yard.road(last,b)

func carve(a:Vector3,b:Vector3):
	var start := Vector2(a.x,a.z)
	var end := Vector2(b.x,b.z)
	var diff := end-start
	for i in range(maxi(0,int((minf(a.z,b.z)+N-15)/2)),mini(N,int((maxf(a.z,b.z)+N+15)/2))):
		for j in range(maxi(0,int((minf(a.x,b.x)+N-15)/2)),mini(N,int((maxf(a.x,b.x)+N+15)/2))):
			var p := Vector2(2*j-N+1,2*i-N+1)
			var t := clampf((p-start).dot(diff)/diff.length_squared(),0,1)
			var d := p.distance_to(start+t*diff)
			var id = i*N+j
			if d>trail[id]: continue
			trail[id]=d
			heights[id]=lerpf(lerpf(a.y,b.y,t),heights[id],smoothstep(3.0,13.0,d))

func stream(x:float)->float:
	return sin(seed_a+x*0.071)*4+sin(seed_b+x*0.025)*5

func on_ground(p:Vector3)->Vector3:
	var x=clampf((p.x-base.x+N-1)*0.5,0,N-1.01)
	var z=clampf((p.z-base.z+N-1)*0.5,0,N-1.01)
	var i=int(z)*N+int(x)
	p.y=lerpf(lerpf(heights[i],heights[i+1],x-int(x)),lerpf(heights[i+N],heights[i+N+1],x-int(x)),z-int(z))
	return p

func wet(p:Vector3):
	return p.y<0.18 and (g.flat(p,base)<19 or absf(p.z-base.z-stream(p.x-base.x))<6)

var plants := []

func in_court(p:Vector3,radius:float):
	for c in g.courts:
		if p.distance_squared_to(c.position)<radius*radius:return true
	return false

func scatter(r):
	var floor=StaticBody3D.new()
	g.add_child(floor)
	var occupied={}
	for i in 1040:
		var x=r.randf_range(-123,123)
		var z=r.randf_range(-123,123)
		var id=roundi((z+N-1)*0.5)*N+roundi((x+N-1)*0.5)
		var p=on_ground(base+Vector3(x,0,z))
		if p.y<0.55 or p.y>30 or trail[id]<5.7 or in_court(p,16.8) or g.flat(p,tower)<6 or g.flat(p,g.start)<5:continue
		var cell=Vector2i(roundi(x/6),roundi(z/6))
		if occupied.has(cell):continue
		occupied[cell]=true
		var kind=r.randi_range(0,3)
		var h=r.randf_range(5,10.8) if kind<2 else r.randf_range(1.0,3.75)
		if kind==3 and trail[id]>11:h*=r.randf_range(1.2,3.1)
		var s=CylinderShape3D.new()
		s.height=h*0.72
		s.radius=0.26 if kind<2 else h*(0.49 if kind==2 else 0.23)
		g.shape(floor,s,p+U*s.height*0.4)
		plants.append([kind,p-U*(0.23 if kind<2 else h*0.22),h])
