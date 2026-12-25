extends RefCounted

const EDGE = Vector2(184, 148)
const STRIDE = 187
const STEP = 2.0
var sign_x: int
var river: float
var gorge: float
var ford: float
var span: float
var farm: Vector3
var gate: Vector3
var toll: Vector3
var passenger: Vector3
var brook: float
var rail: float
var hills: Vector2
var bogs: Array = []
var towers: Array = []
var roads: Array = []
var points := {}
var blocks := {}
var screens := {}
var shrubs: Array = []
var sites: Array = []
var grid := PackedFloat32Array()
var wind: float
var style: int
var seedling: int
var camps := []
var path_start: Vector3
var ridge: Vector3

func layout(r: RandomNumberGenerator):
	sign_x = 1 if r.randf()<0.5 else -1
	river = sign_x * r.randf_range(55,79)
	gorge = -sign_x * r.randf_range(60,86)
	ford = r.randf_range(-57,42)
	span = r.randf_range(-55,49)
	hills = Vector2(r.randf_range(-100,100), r.randf_range(-100,100))
	wind = r.randf_range(2.5,5.5)*sign_x
	style = r.randi()%3
	seedling = r.randi()
	gate = Vector3(r.randf_range(-10,10),0,r.randf_range(-3,15))
	farm = Vector3(r.randf_range(-36,36),0,r.randf_range(109,131))
	brook = farm.z-56
	rail = farm.z-26
	toll = Vector3(gorge+sign_x*18,0,span)
	ridge = Vector3(r.randf_range(-26,26),0,-90)
	var n = 3 + int(Yard.hard>0.32 or r.randf()<0.28) + int(Yard.hard>0.73)
	var mirror = 1 if r.randf()<0.5 else -1
	tower("Lark",gate,0,0,mirror,14)
	var far_z = ford + (r.randf_range(32,74) if ford<0 else -r.randf_range(34,84))
	tower("Reed",Vector3(sign_x*r.randf_range(119,155),0,far_z),-sign_x*PI/2,1,-mirror,16)
	if n>=4:
		tower("Snowcap",Vector3(r.randf_range(-34,34),0,-122),0,2,mirror,18)
	if n>=5:
		tower("Fox",Vector3(-sign_x*r.randf_range(120,150),0,span-56),sign_x*PI/2,r.randi()%3,-mirror,15)
	tower("Crown",Vector3(-sign_x*r.randf_range(125,156),0,span+r.randf_range(33,76)),sign_x*PI/2,r.randi()%3,mirror,19)
	for i in 4:
		bogs.append(Vector3((river+sign_x*r.randf_range(27,44)) if i<2 else gorge-sign_x*r.randf_range(31,55),0, (ford if i<2 else span) + (28 if i%2==0 else -27)))
	grid.resize(STRIDE*151)
	for iz in 151:
		var z = iz*STEP-150
		for ix in STRIDE:
			var x = ix*STEP-186
			grid[iz*STRIDE+ix] = shape(x,z)
	farm = on(farm)
	gate = on(gate)
	toll = on(toll)
	ridge = on(ridge)
	for t in towers:
		t.foot = on(t.foot)
		t.base = on(t.base)
		t.low = pt(t,0,0,8.62 if t.kind==1 else 4.65)
		t.mid = pt(t,0,5,4.8)
		t.gear = pt(t,2.55*t.s,5,4.8)
		t.roost = pt(t,-3.1*t.s,5,4.8)
		t.pitchpot = pt(t,-2.84*t.s,t.h,1.78)
		t.high = pt(t,3*t.s,5,0.2)
		t.hatch = pt(t,3*t.s,t.h,-1.15)
		t.bowl = pt(t,0,t.h,0)
		node(t.title,t.foot)
		node(t.title+"nest",t.roost,1.25)
		node(t.title+"pot",t.pitchpot,1.25)
		var prev = t.title
		for k in ["low","mid","gear","high","hatch","bowl"]:
			var id = t.title+k
			node(id,t[k],1.1)
			Yard.road(prev,id,"climb" if k in ["mid","hatch"] else "walk")
			prev = id
		Yard.road(t.title+"nest",t.title+"mid")
		Yard.road(t.title+"pot",t.title+"bowl")
		node(t.title+"rim",pt(t,1.8*t.s,t.h,1.95),1.4)
		Yard.road(t.title+"rim",t.title+"hatch")
		Yard.road(t.title+"rim",t.title+"pot")
	path_start = Vector3(farm.x,0,brook-8)
	passenger = on(farm.lerp(path_start,0.24)+Vector3(2.4,0,0))
	route("Home","Lark",[farm,path_start,gate+Vector3(0,0,8),gate])
	var l = gate + Vector3(0,0,8)
	var bank = Vector3(river-sign_x*16,0,ford)
	var wood = Vector3(river+sign_x*18,0,ford)
	route("Lark","Reed",[gate,l,Vector3(32*sign_x,0,l.z),bank,wood,towers[1].foot])
	var west = Vector3(gorge-sign_x*22,0,span)
	route("Lark","Toll",[gate,l,Vector3(-32*sign_x,0,l.z),toll])
	route("Toll","Arch",[toll,west])
	route("Arch","Crown",[west,towers.back().foot])
	if n>=4:
		var bend = Vector3((32 if ridge.x>=0 else -32),0,-44)
		var saddle=Vector3(ridge.x,0,-56)
		route("Lark","Snowcap",[gate,l,Vector3(bend.x,0,l.z),bend,saddle,ridge,towers[2].foot])
		if bend.x*sign_x>0:
			route("Toll",find_point(saddle),[toll,Vector3(-32*sign_x,0,-51),saddle])
		else:
			route("Toll",find_point(bend),[toll,bend])
	if n>=5:
		route("Arch","Fox",[west,towers[3].foot])
		route("Fox","Crown",[towers[3].foot,towers.back().foot])
	camps = [on(wood.lerp(towers[1].foot,0.48)),on(west.lerp(towers.back().foot,0.55))]
	sites = [on(Vector3(farm.x+15*sign_x,0,farm.z-15)),on(Vector3(farm.x-17*sign_x,0,farm.z-38)),on(Vector3(river+sign_x*32,0,ford-5)),on(toll+Vector3(0,0,10))]
	forest(r)

func tower(title,foot,yaw,kind,s,h):
	var base = foot+Vector3(0,0,-8).rotated(Vector3.UP,yaw)
	var t = {"title":title,"foot":foot,"base":base,"yaw":yaw,"kind":kind,"h":h,"s":s,
		"lit":false,"used":false,"done":false,"oil":false,"bell":false,"height":0.0}
	t.height = wave(base.x,base.z)
	towers.append(t)

func pt(t,x,y,z):
	return t.base + Vector3(x,y,z).rotated(Vector3.UP,t.yaw)

func local(t,p: Vector3):
	return (p-t.base).rotated(Vector3.UP,-t.yaw)

func wave(x,z):
	return 3.6*sin(x*0.054+hills.x)*cos(z*0.042)+2.3*sin(z*0.081+hills.y)+1.6*cos(x*0.095+z*0.052)+smoothstep(51,122,-z)*12.0

func shape(x,z):
	var h = wave(x,z)
	var d = abs(x-river)
	h = lerpf(-1.6 if d<6 else -0.2, h, smoothstep(6,30,d))
	if d<=6:
		h -= smoothstep(3,8,abs(z-ford))*3.0
	d = abs(x-gorge)
	if d<30:
		h = lerpf(2 if d>=11 else -22+sin(z*0.1)*2.0,h,smoothstep(13,30,d))
	if z<-61 and z>-102:
		h += 15.0*smoothstep(22,0,abs(z+81))*smoothstep(5,26,abs(x-ridge.x))*smoothstep(54,32,abs(x))
	if abs(x-farm.x)<20 and abs(z-brook)<8:
		h = lerpf(h,-0.4-1.6*(1.0-smoothstep(0,2.8,abs(z-brook))),smoothstep(20,13,abs(x-farm.x))*smoothstep(8,4,abs(z-brook)))
	for t in towers:
		var dist = Vector2(t.base.x-x,t.base.z-z).length_squared()
		if dist<625:
			h = lerpf(t.height,h,smoothstep(145,625,dist))
	h += 20*maxf(smoothstep(163,186,abs(x)),smoothstep(134,150,abs(z)))
	return h

func ground(x: float,z: float) -> float:
	var u = clampf((x+186)*0.5,0,185.999)
	var v = clampf((z+150)*0.5,0,149.999)
	var k = int(v)*STRIDE + int(u)
	var a = u-int(u)
	var b = v-int(v)
	var p = grid[k]
	if a+b<1:
		return p+(grid[k+1]-p)*a+(grid[k+STRIDE]-p)*b
	p = grid[k+STRIDE+1]
	return p+(grid[k+1]-p)*(1-b)+(grid[k+STRIDE]-p)*(1-a)

func on(p: Vector3) -> Vector3:
	p.y = ground(p.x,p.z)
	if abs(p.x-gorge)<14 and abs(p.z-span)<2.5:
		p.y = bridge(p.x)
	return p

func bridge(x):
	return 2.1-1.3*(1-clampf(pow((x-gorge)/14.0,2),0,1))

func node(id,p,rad=3.0):
	points[id] = p
	Yard.spot(id,p,rad)

func find_point(p):
	p=on(p)
	for k in points:
		if points[k].distance_to(p)<0.01:
			return k
	return ""

func route(a,b,path):
	if not a in points:
		node(a,on(path[0]))
	var prev = a
	if not b in points:
		node(b,on(path.back()))
	for j in range(1,path.size()):
		var p = path[j-1]
		var q = path[j]
		var count = ceili(p.distance_to(q)/12.0)
		roads.append([Vector2(p.x,p.z),Vector2(q.x,q.z)])
		for i in range(1,count+1):
			var place = on(p.lerp(q,float(i)/count))
			var label = b if j==path.size()-1 and i==count else find_point(place)
			if not label:
				label = a+str(points.size())
				node(label,place)
			if prev!=label:
				if a=="Toll" and b=="Arch" and prev==a:
					Yard.road(prev,label,"ride",func(): return toll_open)
				else:
					Yard.road(prev,label,"ride")
			prev = label

var toll_open = false
func road_dist(p: Vector3):
	var d = 10000.0
	var u = Vector2(p.x,p.z)
	for e in roads:
		d = minf(d,u.distance_squared_to(Geometry2D.get_closest_point_to_segment(u,e[0],e[1])))
	return sqrt(d)

func block(p: Vector3,radius: float,h: float):
	for x in range(floori((p.x-radius-1)/6),floori((p.x+radius+1)/6)+1):
		for z in range(floori((p.z-radius-1)/6),floori((p.z+radius+1)/6)+1):
			var key = Vector2i(x,z)
			if not blocks.has(key): blocks[key] = []
			blocks[key].append(Vector3(p.x,radius,p.z))
			if not screens.has(key): screens[key]=[]
			screens[key].append(Vector4(p.x,p.y+h,p.z,radius))

func obstruction(p):
	var key = Vector2i(floori(p.x/6),floori(p.z/6))
	var y = ground(p.x,p.z)
	if screens.has(key):
		for b in screens[key]:
			var a=Vector2(b.x-p.x,b.z-p.z).length()
			if a<b.w+0.4:
				y=maxf(y,minf(b.y,y+2.7))
	if abs(p.z-farm.z+15)<15 and abs(p.x-farm.x)>5 and abs(p.x-farm.x)<14: y+=1.18
	return y

func forest(r):
	for k in 1350:
		var p = on(Vector3(r.randf_range(-181,181),0,r.randf_range(-142,142)))
		var type = r.randi()%6
		if abs(p.x-river)<9 or abs(p.x-gorge)<14 or road_dist(p)<5 or p.distance_to(toll)<10: continue
		var skip = false
		for t in towers:
			if p.distance_to(t.base)<13: skip = true
		for s in sites:
			if p.distance_to(s)<9: skip = true
		if skip: continue
		var woods = cos(p.z*0.09+hills.y)+sin(p.x*0.075+hills.x)>0.3 or (p.x-river)*sign_x>0
		if not woods and type>1: continue
		var h = r.randf_range(4,10) if type>1 else r.randf_range(0.45,2.5)
		if type==1 and p.z<-60: h*=2.5
		shrubs.append([type,p,h,r.randf()*TAU])
		block(p,h*.045 if type>1 else h*.48,h)
	for k in sites.size():
		block(sites[k],[3.55,4.42,3.1,1.4][k],[13,6.5,4.5,2.6][k])

func collide(p: Vector3,rad=0.47) -> Vector3:
	p.x = clampf(p.x,-181,181)
	p.z = clampf(p.z,-144,144)
	var key = Vector2i(floori(p.x/6),floori(p.z/6))
	if blocks.has(key):
		for b in blocks[key]:
			var v = Vector3(p.x-b.x,0,p.z-b.z)
			if v.length_squared()<pow(b.y+rad,2): p+=v.normalized()*(b.y+rad-v.length())
	for t in towers:
		if t.base.distance_squared_to(p)>125: continue
		var a = local(t,p)
		if abs(a.x)<4.5+rad and abs(a.z)<3.55+rad:
			if abs(a.x)-4.5>abs(a.z)-3.55: a.x = signf(a.x)*(4.5+rad)
			else: a.z = signf(a.z)*(3.55+rad)
			p = pt(t,a.x,a.y,a.z)
	return p
