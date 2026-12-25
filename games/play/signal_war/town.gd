extends RefCounted

var game
var xs := []
var zs := []
var lots := []
var sites := []
var roads := []
var link := []
var stops := []
var drops := []
var cases := []
var breaks := []
var depots := []
var next := []
var depot: Vector3
var bridge: Vector3

func point(x: int, z: int) -> Vector3:
	return Vector3(xs[x], 0, zs[z])

func solid(at: Vector3, size: Vector3, turn := Basis.IDENTITY, layer := 1) -> StaticBody3D:
	var b := StaticBody3D.new()
	b.position = at
	b.basis = turn
	b.collision_layer = layer
	var c := CollisionShape3D.new()
	var s := BoxShape3D.new()
	s.size = size
	c.shape = s
	b.add_child(c)
	game.add_child(b)
	return b

func spot(p: Vector3) -> int:
	var n := sites.size()
	sites.append(p)
	link.append([])
	Yard.spot("lane%d" % n, p, 2.55)
	return n

func join(a: int, b: int):
	link[a].append(b)
	link[b].append(a)
	Yard.road("lane%d" % a,"lane%d" % b)

func nearest(p: Vector3) -> int:
	var best := 1e8
	var k := 0
	for i in sites.size():
		var d := p.distance_squared_to(sites[i])+3.0*absf(p.y-sites[i].y)
		if d < best:
			best = d
			k = i
	return k

func routes():
	for dest in sites.size():
		var dirs := PackedInt32Array()
		dirs.resize(sites.size())
		dirs.fill(-1)
		var work := [dest]
		dirs[dest] = dest
		while work:
			var a = work.pop_front()
			for b in link[a]:
				if dirs[b] < 0:
					dirs[b] = a
					work.append(b)
		next.append(dirs)

func build(g, r: RandomNumberGenerator):
	game = g
	xs = [-r.randf_range(27,34)]
	zs = [-r.randf_range(27,34)]
	for i in 4:
		xs.append(xs[-1]+r.randf_range(13.5,17.5))
		zs.append(zs[-1]+r.randf_range(13.5,17.5))
	var mid := (point(0,0) + point(4,4)) * 0.5
	var size := point(4,4) - point(0,0) + Vector3(10,0,10)
	solid(mid-Vector3.UP*0.6,Vector3(size.x+4,1.2,size.z+4))
	for i in [-1,1]:
		solid(mid+Vector3(i*(size.x/2+0.5),6,0),Vector3(1,14,size.z+2))
		solid(mid+Vector3(0,6,i*(size.z/2+0.5)),Vector3(size.x+2,14,1))
	for z in 5:
		for x in 5:
			spot(point(x,z))
	var near_x := 1 if r.randf() < 0.5 else 3
	var far_x := [2,4-near_x][r.randi()%2] as int
	stops = [15+near_x,10+6-near_x-far_x,5+far_x]
	if r.randf() < 0.4:
		stops[1] = 10+near_x
		stops[0] = 15+2
	if r.randf() < 0.35:
		stops[2] += 5
		if stops[2] == stops[1]:
			stops[2] -= 5
	for z in 5:
		for x in 5:
			for h in [1,5]:
				if (h == 1 and x == 4) or (h == 5 and z == 4):
					continue
				var a := z * 5 + x
				var b: int = a + h
				var p: Vector3 = (sites[a]+sites[b])*0.5
				var side := Vector3.BACK if h == 1 else Vector3.RIGHT
				var id := spot(p)
				join(a,id)
				join(id,b)
				roads.append([a,b])
				if h == 1 and z in [1,2,3] and x in [1,2]:
					drops.append(id)
				if (h == 1 and z in [1,3] or h == 5 and x in [0,2,4]) and (x+z)%2 == 0:
					cases.append([p+side*1.65,r.randi()%2,id])
				elif a in stops or b in stops or r.randf() < 0.21:
					var t := -1 if r.randf() < 0.5 else 1
					var c := p+side*2.05*t
					var tall := 1.22 if r.randf()<0.67 else 1.92
					breaks.append([c, h == 5, tall])

	var first_pack := r.randi()%2
	for i in cases.size():
		cases[i][1] = (i+first_pack)%2
	var row := r.randi_range(1,2)
	var col := r.randi_range(0,2)
	var pair := []
	for z in 4:
		for x in 4:
			var p := (point(x,z)+point(x+1,z+1))*0.5
			var w: float = xs[x+1]-xs[x]-7.6
			var l: float = zs[z+1]-zs[z]-7.6
			var kind := r.randi()%5
			var high := r.randi_range(1,3)*3.0 + 0.3
			if (x == 1 or x == 2) and (z == 1 or z == 2):
				kind = (x+z+r.randi()%2)%3
			var span := z==row and x in [col,col+1]
			if span:
				kind = 0
			if kind == 0:
				high = 2.9
				w -= 0.7
				solid(p+Vector3.UP*1.45, Vector3(w,2.9,l))
				var dir := (-1 if x==col else 1) if span else (-1 if r.randf()<0.5 else 1)
				var foot := p+Vector3(dir*(w*0.5+1.1),0,l/2)
				var run := minf(l,6.2)
				var rot := Basis(Vector3.RIGHT,atan2(high,run))
				solid(foot+Vector3(0,high*0.5,-run*0.5)-rot.y*0.15,Vector3(2,0.3,Vector2(high,run).length()),rot)
				var up := spot(foot+Vector3(0,high,-run))
				var down := spot(foot+Vector3.BACK*0.7)
				join(down,(z+1)*5+x+int(dir>0))
				join(down,up)
				var top := spot(p+Vector3.UP*high)
				join(up,top)
				if span:
					pair.append(top)
				for sign_ in [-1,1]:
					solid(p+Vector3(0,high+0.4,sign_*(l/2-0.14)),Vector3(w-0.62,0.8,0.34))
				lots.append([p,w,l,high,kind,dir])
			elif kind == 1:
				var d := r.randf_range(-1.2,1.2)
				var q := p + Vector3(d,0,0)
				for sign_ in [-1,1]:
					var h := 1.52 if sign_ == 1 else 3.51
					solid(q+Vector3(0,h/2,sign_*(l/2-0.45)),Vector3(w-1.8,h,0.9))
				var alley := spot(q+Vector3.BACK*0.44)
				if l>7.0:
					solid(q+Vector3(0,0.56,-l/2+1.77),Vector3(3.62,1.12,1.72))
				for i in [-1,1]:
					var center := p+Vector3((w*0.5+3.8)*i,0,0)
					join(alley,nearest(center))
					for b in breaks.duplicate():
						if b[0].distance_to(center)<2.15 and (b[0].x-center.x)*i<0:
							breaks.erase(b)
				lots.append([q,w-1.8,l,high,kind,0])
			else:
				solid(p+Vector3.UP*high*0.5,Vector3(w,high,l))
				lots.append([p,w,l,high,kind,0])
				solid(p+Vector3.UP*2.7,Vector3(w+2.9,0.85,l+2.9),Basis.IDENTITY,16)
				solid(p+Vector3.UP*(high+0.7),Vector3(w+1.0,1.86,l+1.0),Basis.IDENTITY,16)
				if kind==3 and high>5:
					solid(p+Vector3.UP*3.87,Vector3(w+1.76,1.16,l+1.76),Basis.IDENTITY,16)
			if kind>0:
				solid(p+Vector3(w/2-0.24,3.45,l/2+0.9),Vector3(1.58,3.9,1.68),Basis.IDENTITY,16)
	bridge = Vector3(xs[col+1],2.9,sites[pair[0]].z)
	solid(bridge-Vector3.UP*0.1,Vector3(8.3,0.2,2.6))
	var span_mid := spot(bridge)
	for i in drops.size():
		if sites[drops[i]].distance_to(bridge)<3.1:
			drops[i] = span_mid
	for end in pair:
		join(end,span_mid)
		drops.append(end)
	for b in breaks:
		solid(b[0]+Vector3.UP*b[2]*0.5, Vector3(2.65,b[2],0.65),Basis(Vector3.UP,0 if b[1] else PI/2))
	depots = [point(2,4),point(2,0)]
	depot = depots[0]+Vector3(5.6 if near_x == 1 else -5.6,0,3.25)
	routes()

