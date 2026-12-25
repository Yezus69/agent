extends "res://kit/place.gd"

var game
var rooms := {}
var routes := []
var cells := {}
var sign_x := 1
var span := 28.0
var offset := Vector3.ZERO
var flooded := Transform3D.IDENTITY
var ford := []
var channel := 0.0
var sun_first := true
var sun_arm := []
var blue_arm := []
var lower := []
var stones := "stone_tiles/large_grey_tiles_diff"
var brick := "castle_wall/medieval_blocks_03_diff"
var trim := "marble/dark_marble"
var art

func raise_abbey(g, rng):
	game = g
	start(rng, {"style":"real"})
	span = r.randf_range(27,31)
	sign_x = [-1,1][r.randi()%2]
	offset = Vector3(r.randf_range(-12,12),0,r.randf_range(-12,12))
	room("Wake",0,0,0,9)
	room("Fork",1,0,0,8)
	room("Throne",0,-1,0,10)
	room("Landing",-1,-1,-5.5,7)
	room("Well",-1,0,-5.5,6)
	join("Wake","Fork")
	join("Landing","Well")
	join("Landing","Throne","Chain")
	join("Throne","Wake","Names")
	join("Wake","Well","Hoist")
	var depth = r.randi_range(2,3)
	var wide = r.randi_range(1,2)
	var path = [Vector2i(1,-1)]
	if wide == 2:
		path.append(Vector2i(2,-1))
	for z in range(2,depth+1):
		path.append(Vector2i(wide,-z))
	for x in range(wide-1,-2,-1):
		path.append(Vector2i(x,-depth))
	if depth == 3:
		path.append(Vector2i(-1,-2))
	var index = r.randi_range(1,mini(2,path.size()-2))
	var prior = "Fork"
	for i in path.size():
		var id = "Orra" if i == index else "Crypt"+str(i)
		var h = [-3.0,0.0,2.5][r.randi()%3] if i < index and i>0 else -minf(5.5,2.75*maxi(0,i-index-1))
		room(id,path[i].x,path[i].y,h,9.5 if id=="Orra" else r.randf_range(6,8.5))
		join(prior,id,"Choir" if prior=="Fork" else ("Grave" if prior=="Orra" else ""))
		lower.append(id)
		prior = id
	join(prior,"Landing")
	sun_first = r.randf()<0.5
	sun_arm = grow(0 if sun_first else 1,"Sun",r.randi_range(2,3))
	blue_arm = grow(1 if sun_first else 0,"Tide",r.randi_range(2,3))
	var secret = sun_arm[0]
	var cell: Vector2i = rooms[secret].cell
	for d in [Vector2i.LEFT,Vector2i.RIGHT,Vector2i.DOWN,Vector2i.UP]:
		if not cells.has(cell+d):
			room("Hush",cell.x+d.x,cell.y+d.y,rooms[secret].p.y,5.5)
			join(secret,"Hush","Veil")
			break
	if not Lib.dark:
		art = preload("res://play/sunken_crypts/glass.gd").new()
		art.begin(self)
	for id in rooms:
		build_room(id)
	for e in routes:
		build_link(e)
	frame = Transform3D.IDENTITY
	done(false)

func grow(arm, name_, count):
	var list = []
	var axis = Vector2i.RIGHT if arm==0 else Vector2i.DOWN
	var cell = Vector2i(1,0)
	var prev = "Fork"
	var h = 0.0
	for i in count:
		var options = [axis,axis]
		if i>0:
			for side in [Vector2i(axis.y,axis.x),Vector2i(-axis.y,-axis.x)]:
				var p = cell+side
				if not cells.has(p) and ((arm==0 and p.y<=1 and cell.x>=3) or (arm==1 and p.x<=2 and cell.y>=2)):
					options.append(side)
		var d = options[r.randi()%options.size()]
		if cells.has(cell+d):
			d = axis
		cell += d
		var id = name_ if i==count-1 else ("Sluice" if name_=="Tide" and i==count-2 else name_+str(i))
		if prev!="Sluice":
			h = clampf(h+[-3.5,0.0,3.5][r.randi()%3],-7,7)
		room(id,cell.x,cell.y,h,r.randf_range(6.0,7.8))
		join(prev,id,"Poison" if prev=="Sluice" else "")
		list.append(id)
		prev = id
	return list

func room(id,x,z,h,rad):
	var cell = Vector2i(x,z)
	cells[cell]=id
	var p = offset+Vector3(span*x*sign_x,h,span*z)
	rooms[id]={"id":id,"p":p,"cell":cell,"rad":rad,"ways":{}}
	Yard.spot(id,p,2.5)

func join(a,b,gate=""):
	var u = rooms[a]
	var v = rooms[b]
	var d: Vector3 = (v.p-u.p).slide(Vector3.UP).normalized().round()
	u.ways[d]=gate
	v.ways[-d]=gate
	var s: Vector3 = u.p+d*u.rad
	var t: Vector3 = v.p-d*v.rad
	if gate=="Hoist":
		t.y=s.y
	routes.append({"a":a,"b":b,"dir":d,"s":s,"t":t,"gate":gate})

func build_room(id):
	var m = rooms[id]
	var w:float = m.rad
	var p:Vector3 = m.p
	var high = 15.0 if id in ["Wake","Throne","Orra","Well"] else (8.5 if id.begins_with("Crypt") else 11.5)
	frame = Transform3D(Basis(),p)
	var floor_type=stones
	if id.begins_with("Crypt") or id in ["Well","Landing","Hush"]:
		floor_type="cobblestones/volcanic_herringbone_01_diff"
	elif id in sun_arm or id=="Orra":floor_type="stone_tiles/grey_cartago_02_diff"
	box(Vector3.DOWN*0.8,Vector3(2*w,0.8,2*w),floor_type)
	for x in [-1,1]:
		for z in [-1,1]:
			var axis=Vector3(x,0,z)
			block(axis*(w-1.45),Vector3(1.42,high,1.42))
			if id in ["Wake","Throne","Orra"] or (id=="Fork" and x*z<0):
				block(axis*(w-2.74),Vector3(1.38,4.5,1.38))
			elif id!="Well":block(axis*(w-2.3),Vector3(0.72,1.14,0.72))
	box(Vector3.UP*high,Vector3(2*w,0.5,2*w),brick)
	if art: art.flooring(m,high)
	for d in [Vector3.FORWARD,Vector3.BACK,Vector3.RIGHT,Vector3.LEFT]:
		var hole = m.ways.has(d)
		var h = 5.5 if id=="Well" and m.ways.get(d)=="Hoist" else 0.0
		frame = Transform3D(Basis.looking_at(d),p+d*w)
		if hole:
			for side in [-1,1]:
				block(Vector3(side*3.29,0,0.27),Vector3(0.88,4.3+h,1))
				block(Vector3(side*3.27,h+1,0.95),Vector3(0.66,1.7,0.67))
				box(Vector3((w+3)*0.5*side,0,-0.3),Vector3(w-3,high,0.6),brick)
			if h:
				box(Vector3(0,0,-0.3),Vector3(6,h,0.6),brick)
			box(Vector3(0,h+6.2,-0.3),Vector3(6,high-h-6.2,0.6),brick)
		else:
			box(Vector3(0,0,-0.3),Vector3(w*2,high,0.6),brick)
			if id in ["Well","Landing","Hush"] or id.begins_with("Crypt"):
				block(Vector3(0,0,0.6),Vector3(6.6,4.33,1.22))
			else:
				block(Vector3(0,0,1.23),Vector3(2.6,0.62,1.05))
				for k in [-1,1]:block(Vector3(2.74*k,0,0.35),Vector3(0.8,high,0.98))
		if art: art.wall(m,d,hole,high,h)
	if id=="Well":
		game.lift(p,sign_x)

func build_link(e):
	var a:Vector3=e.s
	var b:Vector3=e.t
	var d:Vector3=e.dir
	var length = (b-a).dot(d)
	var center = (a+b)*0.5
	var h = b.y-a.y
	var slope = absf(h)>0.01
	frame=Transform3D(Basis.looking_at(d),a)
	var link:String=e.a+"-"+e.b
	var start_id=link+"a"
	var last_id=link+"b"
	Yard.spot(start_id,a,1.8)
	Yard.spot(last_id,b,1.8)
	approach(e.a,start_id,a,d)
	if e.gate=="Hoist":
		Yard.spot("Crown",Vector3(rooms.Well.p.x,0,rooms.Well.p.z),1.7)
		Yard.road(last_id,"Crown")
		Yard.road("Crown","Well","ride",func():return game.done.has("Chain"))
	else:
		approach(e.b,last_id,b,-d)
	if slope:
		if e.gate:
			game.gate(e.gate,a,d)
		var low = Vector3.ZERO if h>0 else Vector3(0,h,-length)
		var top = Vector3(0,h,-length) if h>0 else Vector3.ZERO
		stairs(low,top,6.0,stones)
		Yard.spot(link,center,1.8)
		Yard.road(start_id,link,"walk",func():return game.open(e.gate))
		Yard.road(link,last_id)
	else:
		box(Vector3(0,-0.8,-length/2),Vector3(6,0.8,length),stones)
		if e.gate=="Poison":
			flooded=frame
			channel=length
			var last=start_id
			var bend=[-1,1][r.randi()%2]
			for i in 7:
				var p = Vector3(bend*sin(PI*i/3)*1.42,0,-length*(i+0.5)/7)
				ford.append(p)
				var name_ = "ford"+str(i)
				Yard.spot(name_,frame*p,0.92)
				Yard.road(last,name_)
				last=name_
			Yard.road(last,last_id)
			if art: art.pool()
		else:
			var gate=e.gate
			if gate and gate!="Veil":
				game.gate(gate,center,d)
				Yard.road(start_id,last_id,"door",func():return game.open(gate))
			else:
				Yard.road(start_id,last_id)
				if gate=="Veil": game.veil(center,d)
	if e.a=="Wake" and e.b=="Fork":
		for s in [-1,1]:
			block(Vector3(s*2.88,0,-length/2),Vector3(0.29,1.39,length))
			block(Vector3(s*10.6,-6,-length/2),Vector3(0.6,21,length))
			for f in [0.2,0.8]:
				block(Vector3(s*2.88,0,-length*f),Vector3(0.86,9.0,0.9))
		for z in [-0.33,-length+0.33]:
			for s in [-1,1]:
				block(Vector3(s*6.8,-6,z),Vector3(7.6,21,0.6))
		if art:art.bridge(length)
		return
	for s in [-1,1]:
		for t in [0.24,0.76]:
			block(Vector3(s*2.72,h*t,-length*t),Vector3(0.62,4.43,0.58))
			if s==1 and t<0.5 or s==-1 and t>0.5:
				block(Vector3(s*2.27,h*t+1.65,-length*t),Vector3(0.5,1.36,0.44))
		if not e.gate and not h:
			block(Vector3(s*2.42,0,-length*0.5),Vector3(1.0,1.72,0.98))
		box(Vector3(s*3.28,minf(0,h)-0.1,-length/2),Vector3(0.56,7.4+absf(h),length-1.2),brick)
	box(Vector3(0,maxf(h,0)+7,-length/2),Vector3(6,0.5,length),brick)
	if art: art.hall(e,length,h)

func approach(id,which,p,d):
	var inner=which+" inside"
	Yard.spot(inner,p-d*3.7,2.65)
	Yard.road(id,inner)
	Yard.road(inner,which)

func wet(p):
	var v:Vector3 = flooded.affine_inverse()*p
	if v.z>=0 or v.z<=-channel or absf(v.x)>3.05 or v.y>0.23:
		return false
	if game.done.has("Drain"):
		for f in ford:
			if absf(f.z-v.z)<channel/14+0.15 and absf(f.x-v.x)<1.13:
				return false
	return true
