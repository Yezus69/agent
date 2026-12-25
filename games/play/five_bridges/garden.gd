extends RefCounted

const LINKS = [[0,1],[0,2],[1,3],[2,3],[3,4]]
var hub: Array[Vector2] = []
var radius: Array[float] = []
var hill: Array[float] = []
var phase: Array[float] = []
var bridges: Array = []
var exits := [[],[],[],[],[]]
var cost := []
var first := []
var rocks := [[],[],[],[],[]]

func _init(r: RandomNumberGenerator):
	var base := Vector2(r.randf_range(-9,9), r.randf_range(-6,6))
	var spin := r.randf_range(-0.85,0.85)
	var length := r.randf_range(37,50)
	var bend := r.randf_range(-7,7)
	var offset := r.randf_range(-16,16)
	for i in 5:
		var v := Vector2.ZERO
		match i:
			1,2:
				v.y = -length*r.randf_range(0.38,0.62)
				v.x = (1 if i == 2 else -1)*r.randf_range(23,30) + bend*0.5
			3: v = Vector2(bend,-length)
			4: v = Vector2(bend+offset,-length-r.randf_range(29,35))
		hub.append(base+v.rotated(spin))
		radius.append(r.randf_range(12.8,14.2) if i == 0 else r.randf_range(10.2,12.4))
		hill.append(r.randf_range(0.7,2.0) if i else 0.75)
		phase.append(r.randf()*TAU)
	for i in [1,2]:
		var out := Vector2.RIGHT.rotated(spin)*(1.0 if i==2 else -1.0)
		while hub[i].distance_to(hub[0]) < radius[i]+radius[0]+4.5 or hub[i].distance_to(hub[3]) < radius[i]+radius[3]+4.5:
			hub[i]+=out*1.5
	for i in 5:
		var a: int = LINKS[i][0]
		var b: int = LINKS[i][1]
		var d := hub[a].direction_to(hub[b])
		var u := hub[a]+d*(radius[a]-1.2)
		var v := hub[b]-d*(radius[b]-1.2)
		var e := {"a":a,"b":b,"u":u,"v":v,"dir":d,"span":u.distance_to(v),"id":i,"open":false,"wide":1.38}
		bridges.append(e)
		exits[a].append(e)
		exits[b].append(e)
	paths()

func paths():
	cost.clear()
	first.clear()
	for i in 5:
		cost.append([INF,INF,INF,INF,INF])
		first.append([-1,-1,-1,-1,-1])
		cost[i][i] = 0.0
	for e in bridges:
		if e.open:
			cost[e.a][e.b] = hub[e.a].distance_to(hub[e.b])
			cost[e.b][e.a] = cost[e.a][e.b]
			first[e.b][e.a] = e.id
			first[e.a][e.b] = e.id
	for k in 5:
		for i in 5:
			for j in 5:
				if cost[i][k]+cost[k][j] < cost[i][j]:
					cost[i][j] = cost[i][k]+cost[k][j]
					first[i][j] = first[i][k]

func height(p:Vector2, zone:int) -> float:
	if zone >= 5:
		var e: Dictionary = bridges[zone-5]
		return 0.16 + 0.29*sin(PI*clampf((p-e.u).dot(e.dir)/e.span,0,1))
	var x := clampf((radius[zone]-hub[zone].distance_to(p)-1.2)/ (radius[zone]-2.2),0,1)
	return x*x*(3-2*x)*(hill[zone]+0.21*sin(p.x*0.54+phase[zone])*sin(p.y*0.6))

func at(p:Vector2, zone:int) -> Vector3:
	return Vector3(p.x,height(p,zone),p.y)

func confine(p:Vector2, zone:int) -> Vector2:
	if zone >= 5:
		var e: Dictionary = bridges[zone-5]
		var rel: Vector2 = p-e.u
		var w: Vector2 = e.dir.orthogonal()
		return e.u + e.dir*clampf(rel.dot(e.dir),0,e.span) + w*clampf(rel.dot(w),-e.wide,e.wide)
	for o in rocks[zone]:
		var away: Vector2 = p-o[0]
		if away.length_squared() < o[1]*o[1]:
			p = o[0]+away.normalized()*o[1]
	return hub[zone]+(p-hub[zone]).limit_length(radius[zone]-0.45)

func enter(p:Vector2, zone:int) -> int:
	if zone >= 5:
		var e: Dictionary = bridges[zone-5]
		var value: float = (p-e.u).dot(e.dir)
		if value <= 0: return e.a
		if value >= e.span: return e.b
	elif p.distance_squared_to(hub[zone]) >= (radius[zone]-1.5)**2:
		for e in exits[zone]:
			if not e.open: continue
			var rel: Vector2 = p-e.u if zone == e.a else p-e.v
			if absf(rel.cross(e.dir)) < e.wide+0.08 and rel.dot(e.dir)*(1 if zone == e.a else -1) > 0.0:
				return e.id+5
	return zone

func toward(p:Vector2, zone:int, q:Vector2, end:int) -> Vector2:
	if zone == end: return q
	if zone >= 5:
		var e: Dictionary = bridges[zone-5]
		var target: int = end
		if end >= 5:
			var link: Dictionary = bridges[end-5]
			target = link.a if link.a == e.a or link.a == e.b else link.b
		return e.u-e.dir*0.6 if cost[e.a][target] < cost[e.b][target] else e.v+e.dir*0.6
	var id: int
	if end >= 5:
		var link: Dictionary = bridges[end-5]
		if zone in [link.a,link.b]: id = link.id
		else: id = first[zone][link.a if cost[zone][link.a]<cost[zone][link.b] else link.b]
	else: id = first[zone][end]
	if id < 0: return hub[zone]
	var e: Dictionary = bridges[id]
	if e.a == zone:
		return e.u if p.distance_squared_to(e.u)>1.0 else e.v
	return e.v if p.distance_squared_to(e.v)>1.0 else e.u

func distance_home(p:Vector2, zone:int) -> float:
	if not zone: return p.distance_to(hub[0])
	if zone >= 5:
		var e: Dictionary = bridges[zone-5]
		return minf(p.distance_to(e.u)+cost[e.a][0]+radius[e.a]-1.2,p.distance_to(e.v)+cost[e.b][0]+radius[e.b]-1.2)
	var id: int = first[zone][0]
	if id < 0: return INF
	var e: Dictionary = bridges[id]
	return cost[zone][0] - radius[zone]+1.2 + p.distance_to(e.u if zone == e.a else e.v)

func roads():
	for i in 5:
		Yard.spot("garden%d"%i,at(hub[i],i),5.6)
	for e in bridges:
		var a := "near%d"%e.id
		var b := "far%d"%e.id
		Yard.spot(a,at(e.u,e.a),2.3)
		Yard.spot(b,at(e.v,e.b),2.3)
		Yard.road("garden%d"%e.a,a)
		Yard.road("garden%d"%e.b,b)
		var middle := "span%d"%e.id
		Yard.spot(middle,at((e.u+e.v)*0.5,e.id+5),minf(e.span*0.34,5.0))
		Yard.road(a,middle,"walk",func(): return e.open)
		Yard.road(middle,b,"walk",func(): return e.open)
