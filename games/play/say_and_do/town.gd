extends RefCounted

const Place = preload("res://kit/place.gd")
const Look = preload("res://kit/look.gd")
const Shelf = preload("shelf.gd")
const U = Vector3.UP
const SIDES = [Vector3.FORWARD, Vector3.RIGHT, Vector3.BACK, Vector3.LEFT]
const INK = ["bd4150","147e8e","9045a1","d5782f","4c8b43","4255a7","ae426a"]
const NAMES = ["Rose","Pool","Plum","Sun","Leaf","Sky","Berry"]
const SLOTS = [Vector3(-3.2,0,-5.15),Vector3(3.2,0,-5.15),Vector3(5.15,0,-3.2),Vector3(5.15,0,3.2),Vector3(3.2,0,5.15),Vector3(-3.2,0,5.15),Vector3(-5.15,0,3.2),Vector3(-5.15,0,-3.2)]
const MODES = ["Village Green","High House","Gull Harbour","Crystal Cave","Play Park","Parcel Works","Crown Keep","Snow Camp","Orbit Nine","Vine Temple","Big Kitchen","Reed Islands"]
var game
var r: RandomNumberGenerator
var p = Place.new()
var rooms = []
var links = []
var biome: int
var title: String
var inside: bool
var unit: float
var half = 7.35
var rise: float
var trim = "wood #693c31"
var floor_mat = "grass #8cbf5e"
var path_mat = "cobblestones #dfbb83"
var wall_mat = "stone wall #b59878"
var light = "morning"
var weather = "petals"

func pick(a):
	return a[r.randi()%a.size()]

func _init(g, rng):
	game = g
	r = rng
	game.add_child(p)
	p.start(r,{"style":"toon"})
	biome = r.randi()%12
	title = MODES[biome]
	inside = biome in [1,3,5,8,10]
	rise = r.randf_range(2.4,3.5)
	unit = r.randf_range(23.8,26.4)
	var axis = pick([1,-1])
	var cells = [Vector3.ZERO,Vector3.FORWARD,Vector3(axis,0,-1),Vector3(axis,0,0)]
	if r.randf()<0.46:
		cells[3]=pick([Vector3(axis,0,-2),Vector3(axis*2,0,-1),Vector3(-axis,0,0),Vector3(0,0,-2)])
	for k in 1+roundi(Yard.hard*2):
		var options = []
		for c in cells:
			for d in SIDES:
				if c+d not in cells and (c+d).length()<3.5:
					options.append(c+d)
		cells.append(pick(options))
	var high = pick([1,2,3])
	for i in cells.size():
		var c = cells[i]
		var h = rise if (c.x != 0 if high==1 else c.z < 0 if high==2 else i >= 2) else 0.0
		var at = c*unit + U*h
		var room = {"id":i,"name":NAMES[i],"at":at,"exits":{},"ink":INK[i],"slots":SLOTS.duplicate(),"cell":c}
		rooms.append(room)
		Yard.spot(room.name,at,2.9)
	for a in rooms:
		for b in rooms:
			if a.id < b.id and a.cell.distance_to(b.cell)==1:
				var dir = b.cell-a.cell
				a.exits[dir] = b.id
				b.exits[-dir] = a.id
				var x = a.at + dir*half
				var y = b.at - dir*half
				var u = a.name+" to "+b.name
				var v = b.name+" to "+a.name
				Yard.spot(u,x,2.1)
				Yard.spot(v,y,2.1)
				Yard.road(a.name,u)
				Yard.road(u,v)
				Yard.road(v,b.name)
				links.append([a,b,x,y])
	dress()
	for a in rooms:
		district(a)
	for l in links:
		crossing(l[2],l[3])

const THEMES = [
	["grass #83b75c","paving #e7bd81","brick wall #a66947","wood #713d32","morning","petals","tree","house","windmill"],
	["wood floor #985943","wood #d69864","plaster #f8db9f","wood #61313a","evening","motes","books","cabinet","sofa"],
	["planks #b58161","wood #eac089","stone wall #708292","wood #513c38","noon","clear","palm","hut","ship"],
	["gravel #767395","stone tiles #9088b0","rock cliff #544974","stone wall #463756","crystals","spores","crystal","spire","rock"],
	["grass #8bc676","sand #f4bd84","brick wall #bb604f","wood #466486","candy","petals","blossom","swing","slide"],
	["concrete #91979e","paving #d6cdad","brick wall #b36a51","metal #365373","bright","motes","cargo","cargo","forklift"],
	["cobblestones #ad9789","stone tiles #d9baa0","stone wall #8f8792","wood #553043","afternoon","leaves","column","tower","house"],
	["snow #ecfaff","planks #b38b71","rock cliff #7389a5","wood #584042","winter","snow","pine","igloo","snowman"],
	["metal #456088","metal #9ab3ba","metal #405278","metal #253758","neon","motes","cargo","spaceship","rocket"],
	["forest floor #5e954a","stone tiles #c2b387","stone wall #6a755b","stone wall #777a52","morning","mist","palm","palace","spire"],
	["tiles #d1b98d","tiles #fff5df","tiles #98d8c6","wood #714131","daylight","motes","cabinet","oven","teapot"],
	["grass #82be50","dirt #ebb579","rock cliff #8e7258","wood #76523a","noon","leaves","oak","boat","palm"]]
var theme
var gold = "metal #f6b849"
var glow
var alt = false
var small = false
var loft_done = false

func dress():
	theme = THEMES[biome]
	floor_mat = theme[0]
	path_mat = theme[1]
	wall_mat = theme[2]
	trim = theme[3]
	light = theme[4]
	weather = theme[5]
	alt = r.randf()<0.5
	if alt and biome in [0,2,4,6,9,11]: light = pick(["morning","afternoon","noon"])
	if alt and biome==7:light="polar"
	if biome==9:weather="spores"
	if biome==10:
		small = alt
		if small:title="Little Kitchen"
	Look.dress(game,r,{"where":"room" if inside else "outdoors","style":"painted","light":light,"weather":weather,"sky":"drawn","fill":1.32 if inside else 1.2 if biome==7 else 1.02,"fog":0.87,"shafts":0.38,"thick":0.47})
	glow = p.glow(Color("70eaff") if biome in [3,8] else Color("ffd475"),1.8)
	for mat in [floor_mat,path_mat,wall_mat,trim]:
		if not Lib.dark:p.surface(mat,3.5 if inside else 4.5)
	if not inside:landscape()

func landscape():
	var water = biome in [2,11,9]
	var ground = -1.35 if water else -2.75
	p.box(U*(ground-0.3),Vector3(380,0.3,380),floor_mat if not water else "sand #8fbeaa",0,"",false)
	if water:
		var mat = ShaderMaterial.new()
		mat.shader = preload("res://kit/place_water.gdshader")
		mat.set_shader_parameter("clear",1.25)
		p.quad(mat,Vector3(-195,-0.44,195),Vector3(195,-0.44,195),Vector3(195,-0.44,-195),Vector3(-195,-0.44,-195))
	for j in 38:
		var d = Vector3.FORWARD.rotated(U,0.166*j)
		var b = d*r.randf_range(72,124)
		var high = r.randf_range(10,40)
		p.turned(b-U*5,[[18,0],[15,high*0.58],[7,high*0.93],[3,high]],wall_mat,7,false)
		if biome!=2:prop("pine" if biome==7 else "oak",b*0.87,0,high*0.65)
	for a in rooms:
		for d in SIDES:
			if a.exits.has(d):continue
			var t = d.cross(U)
			var b = flat(a.at)+d*(half+4.1)+U*ground
			var yaw = atan2(d.x,d.z)
			var key = pick([theme[7],theme[8]])
			var h = [6.8,1,5.2,1,3.8,1,10.5,3.6,1,6.7,1,6.8][biome]
			if key=="snowman":h=2.2
			if key=="ship":h=9.3
			if biome==4:b.y=-0.15
			if key=="boat":h=4.6
			if key=="ship" or key=="boat":b.y=-0.63
			if key=="palace":b.y=-1.55
			if biome==4:p.box(b-U*3,Vector3(7,3,7),floor_mat,0,"",false)
			prop(key,b,yaw,h)
			for s in [-1,1]:
				var pos = flat(b)+t*s*5.9+U*ground
				prop("rock",pos-U*0.28,0,r.randf_range(1.2,2.9))
				if water:
					for i in 4:
						var waterline = flat(pos)+d*r.randf_range(-3,3)+t*r.randf_range(-2.8,2.8)-U*0.42
						prop("lily",waterline,yaw+i,0.11)
				else:
					prop("pine" if biome==7 else "red tree" if biome==6 else "oak",pos+d*r.randf_range(3.0,6.0),yaw,r.randf_range(6.0,13.0))

func flat(v):
	return Vector3(v.x,0,v.z)

func district(a):
	var c = a.at
	var w = 2*half
	p.box(c-U*0.42,Vector3(w,0.42,w),floor_mat)
	p.box(c-U*6.0,Vector3(w-0.12,5.58,w-0.12),wall_mat)
	p.rug(c,Vector2(4.65,4.65),Color(a.ink))
	var circle = c+U*0.051
	p.turned(circle,[[1.59,0],[1.59,0.008]],gold,24,false)
	p.turned(circle,[[1.49,0],[1.49,0.01]],"fabric #"+a.ink,24,false)
	for i in 8:
		var d = Vector3.FORWARD.rotated(U,i*PI/4)
		var t = d.cross(U)
		var v = circle+U*0.014
		p.quad(gold,v,v+d*0.56+t*0.23,v+d*(1.41 if i%2==0 else 1.0),v+d*0.56-t*0.23)
	var k = 0
	for d in SIDES:
		var t = d.cross(U)
		var end = c+d*half
		var yaw = atan2(d.x,d.z)
		var way = a.exits.has(d)
		var balcony = not way and not loft_done and a.id>0 and a.id<4
		if balcony:loft(end,d,t,yaw)
		if way:
			p.box(c+d*(half+2.29)/2-U*0.025,Vector3(3.55,0.035,half-2.29),path_mat,yaw,"",false)
			for s in [-1,1]:
				p.beam(c+d*2.33+t*1.76*s,end+t*1.76*s,0.115,0.037,trim)
		if inside:
			var holes = [{"at":half,"wide":5.0,"high":4.85,"arch":biome not in [5,8,10]}] if way else []
			p.wall(end-t*half,end+t*half,5.95,0.32,{"right":wall_mat,"trim":trim,"skirt":0.52},holes)
			inside_wall(a,end,d,t,yaw,way or balcony)
		else:
			var rail = "wall" if biome in [6,9] else "rope" if biome in [2,11] else "planks"
			var wood = wall_mat if rail=="wall" else trim
			if way:
				for s in [-1,1]:p.railing([end+t*s*2.5,end+t*s*half],wood,rail,1.06)
			else:
				p.railing([end-t*half,end+t*half],wood,rail,1.06)
				if biome==6:
					p.battlement(end-t*half+U,end+t*half+U,wall_mat)
				if biome not in [2,6,7] and not balcony:
					for s in [-1,1]:
						prop("leaves",end-d*0.62+t*s*0.92,yaw,0.91)
						prop("flowers",end-d*1.35+t*s*1.38,yaw,0.55)
		if way:portal(a,end,d,t,yaw)
		corner(c+(d+t)*6.36,yaw)
		if not Lib.dark and biome in [0,1,2,4,6,7,10,11] and (a.id==0 or (k+a.id)%2==1):
			var height = 5.7 if way else 4.8
			var ends = [end-d*0.99+t*6.42,end-d*0.99-t*6.42]
			if not inside:
				for v in ends:
					p.beam(v,v+U*(height+0.04),0.088,0.088,trim)
			preload("festival.gd").garland(p,ends[0]+U*height,ends[1]+U*height,["fabric #f45253","fabric #ffce46","fabric #299da5","fabric #fff3d8"])
		k+=1
	if inside:
		p.box(c+U*5.95,Vector3(w,0.3,w),trim)
		var tint = Color("a0e9ff") if biome in [3,8] else Color("ffedc4")
		p.ceiling_lamp(c+U*5.94,tint,3.6,14.0)
		for i in [-4.6,-2.25,2.25,4.6]:
			p.box(c+Vector3(i,5.59,0),Vector3(0.32,0.39,w),trim,0,"",false)

func inside_wall(a,end,d,t,yaw,way):
	var color = "plaster #"+a.ink
	for side in [-1,1]:
		var v = end + t*4.92*side-d*0.2
		if biome in [1,5,10]:
			window(v,d,t,yaw)
		elif biome==8:
			p.box(v+U*1.0,Vector3(3.62,3.51,0.25),trim,yaw,"",false)
			for i in range(4):
				p.box(v+U*(3.25+i*0.2)-d*0.14,Vector3(2.95-i*0.56,0.09,0.06),glow,yaw,"",false)
		else:
			for j in [-1,0,1]:
				prop("spire",v-U*0.4+t*j*1.2,yaw,r.randf_range(4.0,7.2))
		p.box(v+U*4.68,Vector3(4.78,0.53,0.18),color,yaw,"",false)
		p.box(v+U*4.63,Vector3(4.8,0.065,0.2),gold,yaw,"",false)
		p.box(v+U*1.15,Vector3(4.82,0.14,0.21),trim,yaw,"",false)
	if way:return
	for s in [-1,1]:p.pillar(end-d*0.23+t*2.55*s,5.8,0.49,trim,6)
	if biome==1:
		prop("sofa",end-d*1.14,yaw,1.23,"box")
		window(end-d*0.2,d,t,yaw)
	elif biome==3:
		prop("crystal",end-d*1.2,yaw,2.35)
		p.lamp(end-d*2.0+U*2,Color("a576ff"),3.1,6.0)
	else:
		var name_ = (["oven","teapot","stove","cabinet"][a.id%4] if biome==10 else ("spaceship" if biome==8 else "forklift"))
		var e = Lib.find(Shelf.CORE[name_])[0]
		var h = min(1.3 if small else 3.2,3.7*e.size[1]/max(e.size[0],e.size[2]))
		prop(name_,end-d*(0.25+e.size[2]*h/e.size[1]*0.5),yaw,h,"box")
		p.box(end+U*4.4-d*0.24,Vector3(4.3,0.25,0.35),glow,yaw,"",false)

func window(v,d,t,yaw):
	var lightmat = p.glow(Color("ffd689") if biome==1 else Color("c2f4ff"),1.15)
	p.box(v+U*1.65,Vector3(2.65,2.59,0.16),lightmat,yaw,"",false)
	for i in [-1,0,1]:
		p.box(v+t*1.34*i+U*1.58-d*0.12,Vector3(0.13,2.74,0.18),trim,yaw,"",false)
		p.box(v+U*(2.9+i*1.31)-d*0.12,Vector3(2.9,0.12,0.22),trim,yaw,"",false)
	p.box(v+U*1.49-d*0.14,Vector3(3.19,0.16,0.48),trim,yaw,"",false)

func corner(v,yaw):
	var key = theme[6]
	if inside:
		var high = [2.2,2.5,2.3,1.9,2.3,1.1,1.2,2.0,1.4,3.8,2.6,2.1][biome]
		var e = Lib.find(Shelf.CORE[key])[0]
		high = min(high,1.64*e.size[1]/max(e.size[0],e.size[2]))
		prop(key,v,yaw-PI/4,high,"box")
		if biome in [5,8]:
			for i in 2:prop(key,v+U*high*(1+i),yaw-PI/4,high,"box")
	else:
		if biome==6:
			p.pillar(v,4.3,0.85,wall_mat,8)
			p.torch(v+U*2.8,-flat(v).normalized())
		else:
			prop(key,v,r.randf()*TAU,r.randf_range(4.3,6.6),"trunk")
			if biome not in [7,2]:
				for j in range(4):
					var pos = v - (Vector3.FORWARD.rotated(U,yaw+PI/4+r.randf_range(-1.0,1.0)))*r.randf_range(0.48,0.99)
					prop("flowers" if j%2==0 else "bush",pos,r.randf()*TAU,r.randf_range(0.42,0.82))

func portal(a,end,d,t,yaw):
	var b = rooms[a.exits[d]]
	if a.id==0 and b.id==1 and (inside or biome in [0,6]):
		for s in [-1,1]:
			p.box(end+t*3.8*s,Vector3(2.6,3.44,0.29),wall_mat,yaw,"",not inside)
			p.box(end+t*3.8*s+U*3.44,Vector3(2.63,0.16,0.49),trim,yaw,"",false)
	var color = "fabric #"+b.ink
	for s in [-1,1]:
		var v = end+t*2.53*s
		p.pillar(v,4.35,0.46,trim,4)
		p.box(v+U*3.14,Vector3(0.56,0.16,0.57),gold,yaw,"",false)
		p.beam(v+U*2.88,v-t*s*1.12+U*4.15,0.23,0.24,trim)
		p.box(v+U*2.45-d*0.29,Vector3(0.28,0.5,0.21),glow,yaw,"",false)
		p.box(v+U*2.93-d*0.29,Vector3(0.39,0.1,0.31),trim,yaw,"",false)
		if inside:p.lamp(v+U*2.9-d,Color("ffce86") if biome not in [3,8] else Color("72ccff"),1.65,5)
	p.box(end+U*4.12,Vector3(6.3,0.36,0.59),trim,yaw)
	p.box(end+U*4.42,Vector3(6.56,0.1,0.64),gold,yaw,"",false)
	p.box(end+U*3.3-d*0.29,Vector3(3.54,1.05,0.17),gold,yaw)
	p.box(end+U*3.37-d*0.34,Vector3(3.4,0.91,0.17),color,yaw,"",false)
	signpost(end+U*3.83-d*0.457,yaw,b.name)
	if not inside and biome not in [6,9]:
		for j in 2:
			p.beam(end-d*0.73+U*4.41+t*3.25*(j*2-1),end+d*0.73+U*4.41+t*3.25*(j*2-1),0.18,0.21,trim)
		p.beam(end-t*3.2+U*4.59,end+t*3.2+U*4.59,1.47,0.23,color)

func crossing(x,y):
	if x.y>y.y:
		crossing(y,x)
		return
	var d = flat(y-x).normalized()
	var t = d.cross(U)
	var width = 4.85
	if inside:
		p.beam(x+U*5.64,y+U*5.64,5.5,0.54,trim,true)
		for s in [-1,1]:
			var v = t*s*2.6+U*2.7
			p.beam(x+v-d*0.04,y+v+d*0.04,0.42,6.1,wall_mat,true)
			if biome in [3,8]:
				p.beam(x+v-d*0.04-t*s*0.23,y+v+d*0.04-t*s*0.23,0.09,0.15,glow)
			p.beam(x+t*s*2.35+U*0.27,y+t*s*2.35+U*0.27,0.14,0.22,trim)
		for j in [0.25,0.5,0.75]:
			var mark=x.lerp(y,j)
			p.beam(mark-t*2.42+U*5.06,mark+t*2.42+U*5.06,0.29,0.29,trim)
			for s in [-1,1]:
				var post=mark+t*s*2.4
				p.beam(post,post+U*5.13,0.27,0.3,trim)
				p.beam(post+U*3.93,post-t*s*1.14+U*5.06,0.18,0.15,trim)
				p.box(post-t*s*0.18+U*2.64,Vector3(0.26,0.58,0.26),glow,0,"",false)
				for h in [2.57,3.19]:p.box(post-t*s*0.18+U*h,Vector3(0.34,0.09,0.34),gold,0,"",false)
				if j==0.5:p.lamp(post-t*s*0.52+U*2.8,Color("8adaff") if biome in [3,8] else Color("ffd691"),1.65,5.5)
	if x.y!=y.y and biome not in [5,8]:
		p.stairs(x,y,width,path_mat,{"rail":"both" if not inside else "","rails":trim})
	elif inside:
		p.beam(x-U*0.18-d*0.05,y-U*0.18+d*0.05,5.05,0.35,path_mat,true)
	else:
		p.bridge(x,y,width,"rope" if biome in [9,11] else "stone" if biome==6 else "wood",trim)
	var node = Node3D.new()
	p.add_child(node)
	node.position = (x+y)*0.5
	Yard.thing(node,"stairs" if x.y!=y.y and biome not in [5,8] else "ramp" if x.y!=y.y else "hallway" if inside else "bridge",{"size":Vector3(4.8,0.3,5.5)})

func signpost(at,yaw,words):
	if Lib.dark:return
	var text = Label3D.new()
	p.add_child(text)
	text.text = words.to_upper()
	text.font = Lib.font("lilitaone")
	text.font_size = 68
	text.outline_size = 8
	text.pixel_size = 0.0105
	text.position = at
	text.rotation.y = yaw+PI

func prop(k,at,yaw,h,how="none"):
	p.prop(Lib.find(Shelf.CORE[k])[0],at,yaw,h,how)

func nearest(pos):
	var best = rooms[0]
	for a in rooms:
		if pos.distance_squared_to(a.at) < pos.distance_squared_to(best.at):
			best = a
	return best

func finish():
	p.done(false)

func loft(end,d,t,yaw):
	loft_done=true
	var front=end-d*2.86
	p.box(front+d*1.24+U*2.27,Vector3(3.94,0.28,2.52),trim,yaw)
	for s in [-1,1]:
		p.pillar(front+d*0.29+t*s*1.75,2.3,0.28,trim,6)
		p.railing([front+U*2.55+t*1.86*s,front+U*2.55+t*1.86*s+d*2.48],trim,"planks")
	if not inside:p.railing([front+U*2.55+t*1.86+d*2.48,front+U*2.55-t*1.86+d*2.48],trim,"planks")
	p.ladder(front,2.55,-d,"wood #f2ba64")
	var at=front+U*2.55+d*1.54
	game.loft_heart=Lib.make(Lib.find("heart","toon")[0],0.59) if not Lib.dark else Node3D.new()
	game.add_child(game.loft_heart)
	game.loft_heart.position=at
	game.loft_heart.rotation.y=yaw
	Yard.thing(game.loft_heart,"heart",{"good":true,"size":Vector3.ONE*0.59})
	var climb=Node3D.new()
	p.add_child(climb)
	climb.position=front-d*0.12
	Yard.thing(climb,"ladder",{"use":true,"size":Vector3(0.72,3.0,0.1)})
