extends RefCounted

const R := 11.75
var court:int
var posts:Array[Vector3] = []
var holes:Array[Vector3] = []
var span:float
var offset:float
var slope:float
var heat:float
var pool:float
var gate:Vector3

func _init(bout):
	court = bout.court
	span = 2.36*bout.width if court==1 else 0.0
	offset = bout.side
	heat = (9.55+.32*bout.side) if court in [3,7] else 100.0
	slope = -.168*bout.width if court==5 else 0.0
	pool = .45 if court in [2,8] else 0.
	gate = on(Vector3(0,0,-10.6))
	var count = [3,0,2,0,0,2,5,3,3,2][court]
	for i in count:
		var v = Vector3.RIGHT.rotated(Vector3.UP,(bout.turn*.42-.81 if court==9 else bout.turn) + TAU*i/count)
		var pt:Vector3 = v*(5.3+sin(i*71.+offset)*1.23)
		if absf(pt.x)<3.35: pt.x = 3.35 * (-1 if pt.x<0 else 1)
		posts.append(Vector3(pt.x,.84*bout.width,pt.z))
	if court in [4,9]:
		for i in (4 if court==4 else 2):
			var a := i*PI*.5 if court==4 else PI*i
			var pt := Vector3.RIGHT.rotated(Vector3.UP,a+.76+bout.turn*.42)*6.
			holes.append(Vector3(pt.x,1.88*bout.width,pt.z))
	Yard.spots.clear()
	Yard.here = ""
	Yard.spot("entry",on(Vector3(0,0,7.7)),1.8)
	Yard.spot("sun gate",gate,1.85)
	if span:
		Yard.spot("north bank",Vector3(offset,0,-3.1),2.0)
		Yard.spot("south bank",Vector3(offset,0,3.1),2.0)
		Yard.road("north bank","south bank")
		Yard.road("entry","south bank")
		Yard.road("north bank","sun gate")
	else:
		Yard.spot("dial",Vector3.ZERO,2.1)
		Yard.road("entry","dial")
		Yard.road("dial","sun gate")

func water(p:Vector3) -> bool:
	return pool>0.0 and (court==2 or p.x>offset)

func on(p:Vector3) -> Vector3:
	p.y = p.z*slope
	return p

func flat(p:Vector3) -> Vector3:
	return Vector3(p.x,0,p.z)

func pit(p:Vector3,margin:=0.0) -> bool:
	if span and absf(p.z)<2.5+margin and absf(p.x-offset)>span-margin: return true
	for v in holes:
		if flat(p-v).length_squared() < (v.y+margin)*(v.y+margin): return true
	return false

func clear(a:Vector3,b:Vector3,pad:=.04) -> bool:
	for v in posts:
		if Geometry2D.get_closest_point_to_segment(Vector2(v.x,v.z),Vector2(a.x,a.z),Vector2(b.x,b.z)).distance_squared_to(Vector2(v.x,v.z)) < (v.y+pad)*(v.y+pad):
			return false
	return true

func shove(p:Vector3, v:Vector3, radius:float) -> Vector3:
	var d := flat(p-v)
	if d.length_squared()>=radius*radius: return p
	return p+(d.normalized() if d.length_squared()>.00001 else Vector3.RIGHT)*(radius-d.length())

func bound(p:Vector3, body:float, safe:=false) -> Vector3:
	var rim := minf(heat-.2,R) if safe else R
	var y := p.y
	p = flat(p).limit_length(rim-body)
	p.y = y
	for v in posts:
		p = shove(p,v,body+v.y)
	if safe:
		for v in holes: p = shove(p,v,v.y+body*.42)
		if span and pit(p,.17):
			if absf(p.z)>2.4: p.z=signf(p.z)*2.68
			else: p.x=clampf(p.x,offset-span+.22,offset+span-.22)
	return p

func path(p:Vector3,t:Vector3,body:float) -> Vector3:
	if span and absf(p.x-offset)>span-.45 and p.z*signf(t.z)<2.5:
		t = Vector3(offset,0,signf(p.z)*3.0)
	elif span and absf(p.z)<2.7: t.x=clampf(t.x,offset-span+.55,offset+span-.55)
	var to := flat(t-p).normalized()
	for arr in [posts,holes]:
		for v in arr:
			var d := flat(v-p)
			var ahead := d.dot(to)
			if ahead<=.02 or ahead>5.+body: continue
			var side := to.cross(Vector3.UP)
			var radius:float = v.y + (body if arr==posts else body*.42)
			if absf(d.dot(side))<radius and d.length() < radius+2.2:
				to = (to*.25 - side * (1. if d.dot(side)>0 else -1.) - d.normalized()*maxf(0.,1.-(d.length()-radius))).normalized()
				if d.length() < radius+.05:
					to = (to - d.normalized()*to.dot(d.normalized())).normalized()
				break
	return to
