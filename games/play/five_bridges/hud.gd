extends Node2D
const INK=Color("132c3a")
const PAPER=Color("fff7d5")
const GOLD=Color("ffd457")
const RED=Color("ff6654")
const PANEL=Color("12323af2")
const CLEAR=Color("13243460")
const Make=preload("res://kit/items_make.gd")
var g
var title:Font
var shapes:={}
var bell:Texture2D
var back:Node2D
var board:=false
var prev:=[]
var free:=[0,0,0]
var safe:=0

func _ready():
	title=Lib.font("fonts/lilitaone-regular")
	bell=Lib.icon("ringing bell")
	if board: return
	z_index=20
	back=get_script().new()
	back.board=true
	back.g=g
	back.show_behind_parent=true
	add_child(back)

func _process(_dt):
	if not board:
		queue_redraw()
		return
	free.fill(0)
	safe=0
	for f in g.crew:
		if not f.job: free[f.kind]+=1
		if f.p.distance_to(g.home)<g.HAVEN: safe+=1
	var state:=[g.day,ceili(g.left),g.chosen,free[0],free[1],free[2],g.crew.size(),Yard.health,Yard.deaths,g.pins,g.built,g.turn_home,g.objective,g.bell.crew.size(),g.bell.sent,safe if g.left<30 else 0]
	if prev!=state:
		prev=state
		queue_redraw()

func box(x,y,w,h,r,c):
	var id=Vector2i(int(r),c.to_rgba32())
	if not shapes.has(id):
		var b:=StyleBoxFlat.new()
		b.bg_color=c
		b.set_corner_radius_all(r)
		b.corner_detail=5
		shapes[id]=b
	draw_style_box(shapes[id],Rect2(x,y,w,h))

func plaque(x,y,w,h,r=18):
	box(x,y+3,w,h,r,CLEAR)
	box(x,y,w,h,r,PANEL)

func word(txt:String,x:float,y:float,size:int,c=PAPER,center=false,outline=0):
	var v:=Vector2(x,y)
	if center: v.x-=roundf(title.get_string_size(txt,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x*.5)
	if outline>0: draw_string_outline(title,v,txt,HORIZONTAL_ALIGNMENT_LEFT,-1,size,outline,INK)
	draw_string(title,v,txt,HORIZONTAL_ALIGNMENT_LEFT,-1,size,c)

func line(a:Vector2,b:Vector2,c,w):
	draw_line(a,b,c,w,true)

func dot(at:Vector2,r:float,c:Color):
	draw_circle(at,r,c,true,-1,true)

func polygon(points:PackedVector2Array,c:Color):
	if Geometry2D.triangulate_polygon(points).is_empty(): return
	draw_colored_polygon(points,c)

func badge(at:Vector2,k:int,amount:int,lit:bool):
	var c:Color=g.TINT[k]
	if lit: dot(at,18,GOLD)
	dot(at,15,c)
	dot(at+Vector2(0,3),10,INK)
	for d in [-4.,4.]: dot(at+Vector2(d,3),2.1,PAPER)
	match k:
		0:
			for dir in [-1.,1.]: line(at+Vector2(dir*8,-9),at+Vector2(dir*12,-15),PAPER,3.8)
		1:
			line(at+Vector2(0,-10),at+Vector2(4,-18),Color("9eed65"),5.5)
		2:
			for kx in [-5,5]: dot(at+Vector2(kx,-8),2.3,PAPER)
	word(str(amount),at.x+20,at.y+7,21,c)

func counters():
	plaque(12,12,252,60,19)
	dot(Vector2(44,42),23,GOLD)
	draw_texture_rect(bell,Rect2(27,25,34,34),false,INK)
	word("BRING THE BELL HOME",77,36,17,GOLD)
	var task: String="Home before sunset!" if g.turn_home else ("Ring the bell!" if not g.objective else g.objective.title)
	if g.objective==g.bell and g.bell.sent and g.bell.crew: task="Escort the bell"
	if not g.crew: task="Rest at home"
	word(task,77,59,20,RED if g.turn_home else PAPER)
	plaque(12,79,153,28,14)
	for i in 5:
		var transform2=Transform2D(PI,Vector2(32+i*22,93))
		var hp:float=clampf(Yard.health*5-i,0,1)
		polygon(transform2*Make.heart(9),Color("556875").lerp(RED,hp))
	word("×%d"%(3-Yard.deaths),131,99,17)
	plaque(271,12,94,40)
	for i in 5:
		line(Vector2(285+i*8,26),Vector2(285+i*8,39),GOLD if i<g.built else PAPER,5.2)
	for h in [27,37]: line(Vector2(280,h),Vector2(322,h),GOLD if g.built==5 else PAPER,1.4)
	word(str(g.built)+"/5",326,39,18)
	for i in 2:
		var at:=Vector2(387+i*36,32)
		dot(at,16,PANEL)
		polygon(Transform2D(PI,at)*Make.shape("sun" if i==0 else "moon",10),[GOLD,Color("80ecff")][i] if g.mounds[i].done else Color("6f8d90"))
	plaque(493,12,135,58)
	var light:=Vector2(523,41)
	var col:=RED if g.left<30 else GOLD
	draw_arc(light,19,0,TAU,40,Color("426169"),4,true)
	draw_arc(light,19,-PI/2,-PI/2+TAU*g.left/g.duration,40,col,4,true)
	polygon(Transform2D(g.elapsed*.28,light)*Make.shape("sun",12),col)
	word("DAY %d/%d"%[g.day,g.season],553,34,16,col)
	var sec:=ceili(g.left)
	word("%d:%02d"%[sec/60,sec%60],553,58,26)
	plaque(12,422,253,46)
	for i in 3: badge(Vector2(37+61*i,445),i,free[i],g.chosen==i)
	line(Vector2(212,433),Vector2(212,457),Color("59747b"),2)
	word(str(g.crew.size()),235,453,24,PAPER,true)
	if g.chosen<3: word(g.TYPES[g.chosen],34+61*g.chosen,414,17,g.TINT[g.chosen],true,5)
	if g.left<30 or g.turn_home:
		word("%d / %d SAFE"%[safe,g.crew.size()],552,96,19,GOLD if safe==g.crew.size() else RED,true,5)

func prompt():
	if g.note_time>0: word(g.banner,320,122,21,GOLD,true,6)
	if g.elapsed<4.0:
		plaque(183,378,274,32,16)
		word("ZL   Aim      A   Send 5      B   Whistle",320,400,17,PAPER,true)
	elif g.sleep>0.0:
		box(238,393,164,10,5,INK)
		box(240,395,160*minf(1.0,g.sleep/1.2),6,3,GOLD)
	if g.dash_cool>0 and g.dash<=0:
		var anchor:=project(g.hero.position)
		draw_arc(anchor,20,1.,1.+1.15*(1.-g.dash_cool/1.55),14,PAPER,3,true)
	var s=g.target
	if s:
		var label:String=s.title
		if s.kind=="bell": label+="  %d/%d"%[s.power,s.goal]
		if s.kind=="fire": label="Send Cinders"
		var width:=title.get_string_size(label,HORIZONTAL_ALIGNMENT_LEFT,-1,19).x+62.
		plaque(628-width,423,width,45)
		dot(Vector2(652-width,445),14,Color("68deff"))
		word("X",652-width,452,20,INK,true)
		word(label,675-width,452,19)
	elif g.at_home() and g.left<30: word("Hold START   Rest",620-title.get_string_size("Hold START   Rest",0,-1,19).x,454,19,PAPER,false,5)
	elif g.objective and g.objective.enemy and g.objective.p.distance_to(g.p)<7:
		word("ZR   Hit     R   Roll",536,454,19,PAPER,true,5)
	else: word("B   Whistle     L   Map",530,454,18,PAPER,true,5)

func project(p:Vector3) -> Vector2:
	return g.camera.unproject_position(p)

func world():
	for s in g.sites:
		if s.done: continue
		if s.position.distance_squared_to(g.hero.position)>19*19: continue
		var h:=2.45 if s.enemy else 2.04
		if s.boss: h=3.5
		if s.kind=="gate": h=4.4
		if s.kind=="tree": h=3.1
		if g.camera.is_position_behind(s.position+Vector3.UP*h): continue
		var at:=project(s.position+Vector3.UP*h)
		if not Rect2(-160,-200,960,880).has_point(at): continue
		if s.enemy and s.mode=="wind":
			var a:=project(s.position)
			if s.slam:
				var points:=PackedVector2Array()
				for i in 32:
					var dir:Vector2=Vector2.from_angle(TAU*i/32)*(s.reach+1.98)
					points.append(project(s.position+Vector3(dir.x,0,dir.y)))
				polygon(points,Color("ff412457"))
				points.append(points[0])
				draw_polyline(points,RED,3,true)
			else:
				var b:=project(Vector3(s.aim.x,s.position.y,s.aim.y))
				line(a,b,Color("ff341f70"),66)
				line(a,b,RED,4)
		if s.enemy and s.mode=="sleep":
			word("Z z",at.x,at.y+sin(g.elapsed*2.8)*4,19,PAPER,true,4)
		if s.crew or (s.enemy and s.mode!="sleep") or s.work>0:
			var n:float=s.work/s.total if not s.goal else float(s.power)/s.goal
			if s.enemy: n=1.-n
			box(at.x-34,at.y-6,68,12,6,INK)
			if n>.02: box(at.x-31,at.y-3,62*clampf(n,0,1),6,3,RED if s.enemy else GOLD)
			if s.crew: word(str(s.crew.size()),at.x+47,at.y+5,16,PAPER,true,4)
	if g.aiming:
		var pos:Vector2=project(g.land.at(g.aim,g.zone))
		var from:=project(g.hero.position+Vector3.UP*.4)
		for i in range(1,9): dot(from.lerp(pos,i/9.),2.3,PAPER)
		draw_arc(pos,12,0,TAU,24,INK,5,true)
		draw_arc(pos,12,0,TAU,24,PAPER,2,true)
	if Yard.feel.get("bare", false): return
	var waypoint:Vector3=g.objective.position if g.objective else g.camp.position
	var area:int=g.objective.zone if g.objective else 0
	if g.objective==g.bell and g.bell.crew and g.bell.power>=g.bell.goal:
		waypoint=g.camp.position
		area=0
	var via:bool=g.zone!=area
	if via:
		var next:Vector2=g.land.toward(g.p,g.zone,Vector2(waypoint.x,waypoint.z),area)
		waypoint=Vector3(next.x,0,next.y)
	var pos:=project(waypoint+Vector3.UP*1.3)
	var offset:=pos-Vector2(320,240)
	if g.camera.is_position_behind(waypoint+Vector3.UP*1.3) or not offset.is_finite():
		offset=Vector2(waypoint.x-g.p.x,waypoint.z-g.p.y).rotated(g.yaw)*100.
	var k:=maxf(absf(offset.x)/284.,absf(offset.y)/154.)
	if k>1:
		var here:=Vector2(320,240)+offset/k
		if here.x>487 and here.y<120 and g.left<30: here.y=127
		var move:=Transform2D(offset.angle()+PI*.5,here)
		dot(here,18,INK)
		var arrow:=move*PackedVector2Array([Vector2(0,-13),Vector2(12,9),Vector2(0,4),Vector2(-12,9)])
		polygon(arrow,GOLD)
	elif via or (not g.objective and not g.at_home()) or (g.objective and g.objective.crew.is_empty() and not g.objective.enemy):
		pos.y-=30+4*sin(g.elapsed*4)
		var v:=PackedVector2Array([pos+Vector2(-10,-5),pos+Vector2(0,2),pos+Vector2(10,-5)])
		draw_polyline(v,INK,10,true)
		draw_polyline(v,GOLD,5,true)

func chart():
	box(0,0,640,480,0,Color("0d2939bb"))
	plaque(66,64,508,404,27)
	word("THE FIVE BRIDGES",320,94,22,GOLD,true)
	var center:Vector2=(g.home+g.land.hub[4])*.5
	var scale_map:=2.76
	for i in 5:
		var point:Vector2=(g.land.hub[i]-center).rotated(g.yaw)
		scale_map=minf(scale_map,131./(absf(point.y)+g.land.radius[i]))
	var mp:=func(p): return Vector2(320,236)+(p-center).rotated(g.yaw)*scale_map
	for e in g.land.bridges:
		var a:Vector2=mp.call(g.land.hub[e.a])
		var b:Vector2=mp.call(g.land.hub[e.b])
		line(a,b,GOLD if e.open else Color("658388"),7.0)
		if not e.open: word("×",(a.x+b.x)/2,(a.y+b.y)/2+5,22,RED,true,3)
	for i in 5:
		var p:Vector2=mp.call(g.land.hub[i])
		dot(p,g.land.radius[i]*scale_map*.84,Color("447e5e"))
		dot(p,g.land.radius[i]*scale_map*.84-3,Color("7dbd6a"))
	for s in g.sites:
		if s.done: continue
		var p:Vector2=mp.call(s.p)
		if s.enemy: dot(p,5,RED)
		elif s.kind=="food": dot(p,4,PAPER)
		elif s.kind=="pin": polygon(Transform2D(PI,p)*Make.star(9),GOLD)
		elif s==g.bell: draw_texture_rect(bell,Rect2(p-Vector2(11,11),Vector2(22,22)),false,GOLD)
	for f in g.crew: dot(mp.call(f.p),2,g.TINT[f.kind])
	var here:Vector2=mp.call(g.p)
	dot(here,7,INK)
	dot(here,4,PAPER)
	var hp:Vector2=mp.call(g.home)
	word("HOME",hp.x,hp.y+17,14,PAPER,true,4)
	word("Fruit",139,387,15)
	dot(Vector2(127,382),4,PAPER)
	word("Beast",234,387,15)
	dot(Vector2(222,382),4,RED)
	word("Open",336,387,15)
	dot(Vector2(324,382),4,GOLD)
	word("Closed",441,387,15)
	word("×",424,387,17,RED)
	line(Vector2(102,403),Vector2(538,403),Color("477174"),1.5)
	word("Blue lifts twice",165,427,16,g.TINT[0],true)
	word("Yellow runs fast",318,427,16,g.TINT[1],true)
	word("Red resists fire",474,427,16,Color("ff9886"),true)
	word("Y  Change crew    •    Hold START to rest at home",320,452,16,PAPER,true)

func _draw():
	if board:
		counters()
		return
	world()
	prompt()
	if g.map and not g.ended: chart()
	if g.ended:
		box(0,0,640,480,0,Color("0d29399a"))
		plaque(106,154,428,172,30)
		draw_texture_rect(bell,Rect2(295,166,50,50),false,GOLD)
		word("Dewbell rings!" if g.won else "The garden falls silent",320,257,34,GOLD,true)
		word("Day %d   •   %d crossings   •   %d folk"%[g.day,g.built,g.crew.size()],320,294,21,PAPER,true)

