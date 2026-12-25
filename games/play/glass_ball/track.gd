extends RefCounted

const N := 12
const TITLES := ["Apricot Rise","Swallow Eaves","Sleet Orchard","Lily Basin","Copper Fold","Spindle Crown","Pennant Bend","Twin Kites","Thunder Loom","Rattle Gorge","Cloud Dial"]
# Horizontal control points, relative to the home arch. The fourth and sixth have a shared chord.
const PLANS := [
	[[0,0],[0,-21],[13,-37],[32,-40],[49,-57],[64,-37],[78,-19],[64,-1],[44,-7],[33,12],[16,25],[0,17]],
	[[0,0],[0,-22],[-15,-37],[-7,-56],[9,-78],[25,-60],[18,-36],[39,-23],[54,-3],[36,15],[18,29],[0,17]],
	[[0,0],[0,-23],[13,-43],[34,-37],[56,-52],[67,-27],[50,-7],[37,8],[25,26],[5,37],[-16,32],[-16,12]],
	[[0,0],[0,-24],[-18,-38],[-5,-58],[15,-78],[30,-55],[50,-43],[49,-24],[28,-21],[32,2],[19,19],[1,17]],
	[[0,0],[0,-23],[18,-39],[39,-29],[62,-37],[63,-12],[46,4],[25,-5],[3,-22],[-21,-17],[-24,6],[-6,18]],
	[[0,0],[0,-23],[-14,-44],[3,-62],[25,-81],[41,-60],[29,-35],[7,-28],[-14,-19],[-25,1],[-9,22],[11,15]],
	[[0,0],[0,-25],[17,-36],[39,-36],[60,-55],[78,-36],[70,-11],[47,-6],[37,12],[24,33],[3,38],[-11,21]],
	[[0,0],[0,-25],[-14,-45],[5,-60],[22,-85],[43,-64],[29,-42],[26,-18],[45,-3],[40,20],[15,30],[1,18]],
	[[0,0],[0,-25],[16,-46],[40,-42],[61,-64],[77,-44],[70,-23],[46,-17],[37,6],[50,27],[24,35],[1,20]],
	[[0,0],[0,-25],[-18,-41],[-10,-66],[13,-83],[31,-60],[49,-42],[29,-22],[45,-1],[27,13],[13,36],[-6,24]]
]
const HEIGHTS := [
	[0,0,2,5,5,5,9,7,3,4,1,0], [0,0,4,8,8,8,3,1,-3,0,3,0],
	[0,0,-4,-5,-5,-5,-4,0,0,4,4,0], [0,0,4,4,4,4,0,-2,-2,-2,3,0],
	[0,0,2,6,6,6,11,11,9,6,3,0], [0,0,3,9,9,9,12,9,9,6,3,0],
	[0,0,5,6,6,6,9,4,1,-4,1,0], [0,0,-4,-6,-6,-6,-2,1,2,7,3,0],
	[0,0,7,12,12,12,18,13,7,1,-4,0], [0,0,5,11,11,11,17,10,3,-3,-6,0]
]
const TYPES := [
	["garden","stairs","garden","roof","roof","climb","pipe","garden","stairs","sand","rail","garden"],
	["garden","roof","climb","garden","garden","pipe","roof","rail","stairs","roof","sand","garden"],
	["garden","ice","ice","water","water","sand","wind","water","stairs","ice","pipe","garden"],
	["garden","stairs","sand","ice","ice","wind","pipe","water","water","sand","rail","garden"],
	["garden","tilt","wind","magnet","tube","drum","wheel","pipe","stairs","roof","rail","garden"],
	["garden","wheel","climb","tilt","tube","drum","magnet","wheel","ice","pipe","wind","garden"],
	["garden","drum","tube","tilt","ice","wind","pipe","magnet","roof","climb","rail","garden"],
	["garden","pipe","ice","water","water","drum","wheel","wind","climb","tube","rail","garden"],
	["garden","climb","wind","tilt","magnet","drum","pipe","tube","ice","pipe","rail","garden"],
	["garden","wind","climb","tube","tilt","drum","pipe","roof","tube","ice","stairs","garden"]
]

var id: int
var stage: int
var title: String
var origin: Vector3
var mirror: float
var lines := []
var bins := {}
var width: float
var phase: float
var low := 0.0
var tilt := 0.0
var tilt_v := 0.0
var lamp_indices := []
var plate_i := 0
var fan_i := 0
var points := PackedVector3Array()
var ends := PackedFloat32Array()

func _init(s: int, rng: RandomNumberGenerator):
	stage = s
	id = 10 if s == 5 else s*2+rng.randi_range(0,1)
	title = TITLES[id]
	origin = Vector3(rng.randi_range(-18,18),s*5,rng.randi_range(-13,13))
	mirror = -1.0 if rng.randf() < 0.5 else 1.0
	phase = rng.randf()*TAU
	width = 4.5 - 1.15*Yard.hard - s*0.13
	low = origin.y
	if s == 5:
		return
	var stretch := Vector3(rng.randf_range(0.91,1.16)*mirror, rng.randf_range(0.88,1.16),rng.randf_range(0.92,1.16))
	var controls := PackedVector3Array()
	for i in 12:
		var p: Array = PLANS[id][i]
		var q := Vector3(p[0], HEIGHTS[id][i], p[1])
		if i > 1 and i < 11:
			q += Vector3(rng.randf_range(-3,3),0,rng.randf_range(-3,3))
		controls.append(origin + q*stretch)
		low = minf(low,controls[-1].y)
	for i in 12:
		var a := controls[i]
		var b := controls[(i+1)%12]
		for j in N:
			var u := float(j)/N
			var p := a.cubic_interpolate(b,controls[(i+11)%12],controls[(i+2)%12],u)
			if i == 0 or i == 11 or a.y == b.y:
				p.y = a.y
			elif TYPES[id][i] == "climb":
				p.y = lerpf(a.y,b.y,smoothstep(0.23,0.78,u))
			else:
				p.y = lerpf(a.y,b.y,smoothstep(-0.04,1.04,u))
			points.append(p)
	points.append(points[0])
	for i in 12*N:
		_add(i,points[i],points[i+1],TYPES[id][i/N])
	for i in N:
		_add(12*N+i,controls[3].lerp(controls[5],float(i)/N),controls[3].lerp(controls[5],float(i+1)/N),"cut")
	for j in [3*N,5*N]:
		for k in range(j-4,j+5):
			var l: Dictionary = lines[k]
			var chord: Vector3 = controls[5]-controls[3]
			var d: Vector3 = l.a-controls[3]
			var dist := (d-chord*clampf(d.dot(chord)/chord.length_squared(),0,1)).length()
			if dist < width+4: l.rail = false
	if stage>=2:
		fan_i = TYPES[id].find("wind")*N+6
	plate_i = (6 if stage == 4 else rng.randi_range(7,9))*N
	for j in 11:
		var i := (j+1)*N
		if i != plate_i or stage < 2:
			lamp_indices.append(i + rng.randi_range(-2,1) if j not in [2,3,4] else i)
	lamp_indices.push_front(4)
	lamp_indices.append(12*N+N/2)

func _add(i: int, a: Vector3, b: Vector3, kind: String):
	var d := (b-a)*Vector3(1,0,1)
	var f := d.normalized()
	var side := f.cross(Vector3.UP)
	var u := float(i%N)/N
	var w := width
	var crown := 0.0
	var lip := smoothstep(0.0,0.24,minf(u,1.0-u))
	match kind:
		"cut": w = 1.48-0.42*Yard.hard
		"rail": w -= lip*(width-2.15+0.45*Yard.hard)
		"tilt": w -= lip*0.8
		"tube": w -= lip*0.45
		"wheel","water","garden": w += lip*0.9
	if kind in ["rail","pipe","tube","cut"]:
		crown = lip*(0.65 if kind in ["rail","cut"] else 2.3)
	var rail := kind in ["tube","pipe","water","roof","garden","climb"] or (Yard.hard < 0.45 and kind not in ["cut","rail","tilt"])
	var l := {"i":i,"a":a,"b":b,"f":f,"side":side,"len":d.length(),"slope":(b.y-a.y)/d.length(),"w":w,"bank":crown,"type":kind,"rail":rail,"s":ends[-1] if ends.size() else 0.0}
	ends.append(l.s + d.length())
	lines.append(l)
	var key := Vector2i(floori(a.x/8), floori(a.z/8))
	for x in range(-1,2):
		for z in range(-1,2):
			var k := key + Vector2i(x,z)
			if not bins.has(k): bins[k] = []
			bins[k].append(l)

func next_i(i: int) -> int:
	if i == N*12-1: return 0
	if i == N*13-1: return i
	return i+1

func axis(i: int) -> Vector3:
	var l: Dictionary = lines[i]
	if i >= N*12: return l.side
	var p: Dictionary = lines[(i+12*N-1)%(12*N)]
	var joint: Vector3 = (l.side+p.side).normalized()
	return joint/maxf(0.8,joint.dot(l.side))

func at(i: int, offset := 0.0) -> Vector3:
	return lines[i].a + lines[i].side * offset

func sample(distance: float) -> Dictionary:
	var i := clampi(ends.bsearch(distance),0,12*N-1)
	var l: Dictionary = lines[i]
	return {"at":l.a.lerp(l.b,clampf((distance-l.s)/l.len,0,1)), "f":l.f,"side":l.side, "i":i}

func edge(kind: String, u: float) -> float:
	if kind == "tilt":
		return clampf(2.0-4.0*u,-1.,1.)*smoothstep(0.,.18,minf(u,1.-u))*tilt
	return 0.0

func floor_at(p: Vector3) -> Dictionary:
	if id == 10:
		if flat(p-origin).length() > arena_radius()+0.1: return {}
		return {"type":"table","x":0.0,"w":arena_radius(),"y":origin.y,"i":0,"grad":Vector3.ZERO,"rail":false,"u":0.0,"side":Vector3.RIGHT,"f":Vector3.FORWARD}
	var best := 1e6
	var pick: Dictionary = {}
	var t := 0.0
	var x := 0.0
	for l in bins.get(Vector2i(floori(p.x/8),floori(p.z/8)),[]):
		var d: Vector3 = p-l.a
		var a := d.dot(l.f)
		var b := d.dot(l.side)
		if absf(b) > l.w+1.3: continue
		if a < -2.0 or a>l.len+2.: continue
		var q := clampf(a,0,l.len)
		var y: float = l.a.y+q*l.slope
		if l.type=="tilt": y+=edge("tilt",(int(l.i)%N+q/l.len)/N)
		if y-p.y > 0.65: continue
		var dist := b*b + (q-a)*(q-a) + (y-p.y)*(y-p.y)*0.8
		if l.type == "cut": dist += 0.8
		if dist < best:
			best = dist
			pick = l
			t = q/l.len
			x = b
	if pick.is_empty(): return {}
	var k: int = pick.i
	if k >= 12*N and absf(x) > pick.w and pick.bank>0.2:
		return {}
	var nxt: Dictionary = lines[next_i(k)]
	var w := lerpf(pick.w,nxt.w,t)
	var bank := lerpf(pick.bank,nxt.bank,t)
	var shape := x*x/(w*w)
	var h := lerpf(pick.a.y,pick.b.y,t)+bank*shape
	var u := (k%N+t)/N
	var slope: float = pick.slope+(nxt.bank-pick.bank)*shape/pick.len
	var kind: String = pick.type
	if kind == "tilt":
		h += edge(kind,u)
		slope += (edge(kind,u+.005)-edge(kind,u-.005))/(.01*N*pick.len)
	elif kind=="stairs":
		h += step_offset(pick,t)
	if absf(x) > w+0.12 and not pick.rail: return {}
	return {"type":kind,"i":k,"x":x,"w":w,"y":h,"u":u,"rail":pick.rail,"f":pick.f,"side":pick.side,"grad":pick.f*slope + pick.side*(2.0*x*bank/(w*w))}

func step_offset(line: Dictionary,t: float) -> float:
	var u := fposmod(t*2.,1.)
	return line.slope*(smoothstep(.72,1.,u)-u)*line.len*.5

func arena_radius() -> float:
	return 9.2-1.5*Yard.hard

func roads():
	Yard.spots.clear()
	Yard.here = ""
	if id == 10: return
	for i in range(0,lines.size(),4):
		Yard.spot(str(i),at(i),minf(3.6,lines[i].w+0.6))
	for i in range(0,lines.size(),4):
		var other: int = i+4
		if other == N*12: other = 0
		if other == N*13: other = 5*N
		var kind: String = lines[i].type
		var how := "jump" if i == 16 else ("ride" if kind in ["wheel","tilt"] else ("swim" if kind == "water" else "walk"))
		Yard.road(str(i),str(other),how)
	Yard.road(str(3*N),str(N*12))

static func flat(v: Vector3) -> Vector3:
	return Vector3(v.x,0,v.z)
