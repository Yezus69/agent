extends RefCounted

const STONE := 0
const SHELF := 1
const GLAZE := 2
const LEAP := 3
const LAMPS := ["Turquoise", "Amber"]
var hut: Vector3
var pack: Vector3
var home: Vector3
var den: Vector3
var tarn: Vector3
var line: int
var tint: int
var side: int
var tops := []
var where := []
var walls := []
var crossings := []
var slides := []
var firs := []
var stumps := []
var caches := []
var course := []
var alt := PackedFloat32Array()
var timber: int
var camp: int
var end: int
var height: float
var gust_cycle: float
var front: float
var storm: float
var rotation: float
var paths := []
var route := []
var rng: RandomNumberGenerator
var hard: float

func ground(s: float) -> float:
	s = clampf(s, 0, alt.size() - 1.01)
	return lerpf(alt[int(s)], alt[int(s) + 1], fmod(s, 1))

func pt(x: float, s: float) -> Vector3:
	return Vector3(x, ground(s), -s)

func _slope(to: int, rise: float):
	var y := alt[-1]
	for i in range(alt.size(), to+1):
		y += rise
		alt.append(y)

func _sign() -> int:
	return (rng.randi_range(0, 1)*2)-1

func generate(r: RandomNumberGenerator, h: float):
	rng = r
	hard = h
	front = r.randf_range(0, 10)
	gust_cycle = r.randf_range(10, 15) - hard*2
	storm = r.randf()
	rotation = r.randf_range(-0.4, 0.4)
	side = _sign()
	tint = r.randi_range(0, 1)
	line = _sign()
	alt.append(0)
	_slope(10, 0.0)
	timber = r.randi_range(31, 43)
	_slope(timber-5, r.randf_range(0.09, 0.18))
	_slope(timber+7, 0.0)
	home = pt(r.randf_range(-4, 4), 0)
	hut = pt(r.randf_range(4, 8)*_sign(), timber)
	pack = pt(-signf(hut.x)*r.randf_range(9, 14), timber+r.randi_range(-4, 5))
	route = [home]
	var bend := r.randf_range(3, 8)*_sign()
	for k in range(1, 5):
		var u := k*0.2
		route.append(pt(lerpf(home.x,hut.x,u)+sin(u*PI*1.4)*bend, timber*u))
	route.append(hut)
	paths.append(route)
	paths.append([hut, hut.lerp(pack, 0.5), pack])
	var n := 5 + int(h*2) + r.randi_range(0,1)
	camp = n/2 + 1
	var start := hut
	for k in n:
		var first := k == 0
		var distance := r.randi_range(20, 27) if first else r.randi_range(28, 40)
		var lo := alt.size()-1+distance
		_slope(lo-3,r.randf_range(0.09, 0.22))
		_slope(lo,0)
		var count := r.randi_range(7,10) + int(h*2) + int(k>1)
		if first: count = 7
		var tall := count*r.randf_range(1.32,1.63)
		var hi := lo + ceili(count*0.63)
		_slope(hi, tall/(hi-lo))
		_slope(hi+5,0)
		var center := r.randf_range(-5, 5)
		var lean := r.randf_range(-2, 2)
		var safe := _sign()
		var wall := {"lo":float(lo), "hi":float(hi), "x":center,"safe":safe, "ways":[], "n":count}
		for j in [safe, -safe]:
			var way := []
			var zig := _sign()
			var x0: float = center+j*r.randf_range(4.0,5.9)
			var test := r.randi_range(2,4)
			var skip := r.randi_range(4, count-2)
			for i in count+1:
				var q := float(i)/count
				var x := x0 + lean*q
				if j == safe: x += zig * (1.48*asin(sin(i*1.31)) + r.randf_range(-0.45,0.45))
				else: x += r.randf_range(-0.52,0.52)
				var kind := STONE
				if i == 0 or i == count or (j == safe and i%3 == 0):
					kind = SHELF
				elif i == skip and (j != safe or k%2 != 0): kind = LEAP
				elif i == test or (i == count-1 and k>1): kind = GLAZE
				way.append({"p":pt(x, lerpf(lo,hi,q)), "kind":kind, "tested":false})
			if way.all(func(v): return v.kind != GLAZE): way[1].kind = GLAZE
			wall.ways.append(way)
		walls.append(wall)
		var pos: Vector3 = wall.ways[0][0].p
		var a := -start.z
		var arc := r.randf_range(-9,9)
		var is_bridge: bool = k>0 and (k%2 == int(front>5) or k == n-1)
		wall.path = [start]
		if is_bridge:
			var s := roundf((a+lo)/2)
			var width := r.randf_range(2.0,2.55)-0.86*h
			var l := r.randi_range(5,7)
			crossings.append({"x":arc,"s":s,"length":float(l),"w":width,"time":-1.0,"wall":k})
			wall.path.append(pt(arc, s-3))
			wall.path.append(pt(arc, s))
			wall.path.append(pt(arc, s+l))
			wall.path.append(pt(arc,s+l+2))
		elif k>0:
			var s := (a+lo)*0.5
			slides.append({"s":s, "t":r.randf_range(0,6), "period":r.randf_range(9,13)-2*h, "dir":_sign()})
			wall.path.append(pt(arc, s-5))
			wall.path.append(pt(arc, s+5))
		wall.path.append(pt(center,lo-3))
		paths.append(wall.path)
		var high := pt(center+lean, hi+4)
		wall.exit = high
		start = high
		if k == camp-1:
			den = high
			_slope(hi+11,0)
		else:
			caches.append(pt(pos.x+1.7*safe, lo-2))
	end = alt.size()+r.randi_range(21,29)
	_slope(end-10,0.14)
	_slope(end+13,0)
	height = ground(end)
	for j in [-1, 1]:
		tops.append(pt(j*r.randf_range(7,13), end+r.randi_range(-3,6)))
	tarn = tops[int(line>0)]
	paths.append([start,pt(-line*3,end-13),pt(line*3,end-7),tarn])
	_generate_run()
	_forest()

func _generate_run():
	for i in range(0, end+1, 1):
		where.append((40.0 + sin(i*0.09+front)*2.4 + sin(i*0.038)*4.5)*side)
	var s := end-14.0
	var sign_ := _sign()
	while s > 14:
		var spread := rng.randf_range(2.3,4.2)
		var p := sled_at(channel(s)+spread*sign_,s)
		var width := rng.randf_range(3.6,4.4)-hard*1.2
		course.append({"p":p,"w":width,"cleft":rng.randf()<0.38,"hit":false})
		s -= rng.randf_range(14,20) - hard*3
		if rng.randf()<0.77: sign_ *= -1
	course.append({"p":sled_at(channel(5),5), "w":5.5,"cleft":false,"hit":false})

func channel(s: float) -> float:
	s = clampf(s, 0, end-0.01)
	return lerpf(where[int(s)],where[int(s)+1],fmod(s,1))

func sled_at(x: float, s: float) -> Vector3:
	var t := clampf((s-5.0)/(end-8.0),0,1)
	return Vector3(x,height*t+0.27*sin(32*t)*sin(PI*t),-s)

func _forest():
	for i in 200:
		var x := rng.randf_range(-21,21)
		var s := rng.randf_range(-11,timber+15)
		if s>timber-6 and s<timber+7 and absf(x)<16: continue
		if absf(s-2)<5.3 and side*x>1: continue
		var p := pt(x,s)
		if p.distance_to(home)<7 or p.distance_to(hut)<6: continue
		var free := true
		for j in route.size()-1:
			if p.distance_to(Geometry3D.get_closest_point_to_segment(p,route[j],route[j+1]))<3.3: free = false
		for tree in firs:
			if tree.distance_to(p)<2.0: free = false
		if free and (s<timber-6 or absf(x)>13): firs.append(p)
	for i in 6:
		var t: Vector3 = route[1+i%3]
		stumps.append(pt(t.x+_sign()*rng.randf_range(2.5,4),-t.z+rng.randf_range(-2,2)))

func roads():
	for i in paths.size():
		var last := ""
		var j := 0
		for p in paths[i]:
			var id := str(p)
			if not Yard.spots.has(id): Yard.spot(id,p,1.7)
			if last: Yard.road(last,id)
			last = id
			j += 1
	for w in walls:
		for way in w.ways:
			var last := str(w.path[-1])
			for grip in way:
				var id := str(grip.p)
				Yard.spot(id,grip.p,0.39)
				Yard.road(last,id,"climb")
				last = id
			Yard.road(last,str(w.exit))
	var prev := "chute"
	Yard.spot(prev,sled_at(channel(end),end),3)
	Yard.road(str(tarn),prev)
	for i in course.size():
		var k := "slalom "+str(i)
		Yard.spot(k,course[i].p,6)
		Yard.road(prev,k,"ride",Callable(),false)
		prev = k
	Yard.road(prev,str(home),"walk",Callable(),false)
