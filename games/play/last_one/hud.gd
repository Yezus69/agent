extends Control

const INK := Color("101c32ed")
const PALE := Color("fff9eb")
const GOLD := Color("ffca58")
const AQUA := Color("50dbff")
const GREEN := Color("8be556")
const RED := Color("ff5956")
const MAP := Vector2(568,72)
const SCALE := 0.308
var g
var bold: Font
var display: Font
var chart := PackedVector2Array()
var map_points := []
var land := Control.new()  # what never changes on the map is drawn only once


func _ready():
	size = Vector2(640,480)
	bold = Lib.font("fonts/archivoblack-regular")
	display = Lib.font("fonts/anton-regular")
	for i in 120:
		var dir := Vector2.from_angle(i*TAU/120)
		chart.append(MAP+dir*g.island.edges[i*3]*SCALE)
	for i in range(0,g.island.trees.size(),2):
		var t = g.island.trees[i]
		if not t[2]:
			map_points.append(map_pos(t[0]))
	land.show_behind_parent = true
	land.draw.connect(_land)
	add_child(land)

func panel(x: float,y: float,w: float,h: float,c: Color = INK):
	draw_colored_polygon(PackedVector2Array([Vector2(x+4,y),Vector2(x+w,y),Vector2(x+w-4,y+h),Vector2(x,y+h)]),c)

func label(s: String,x: float,y: float,h: int,c := PALE,mid := false,face: Font = null,outline := 0):
	if face == null:
		face = bold
	var p := Vector2(x,y)
	if mid:
		p.x -= face.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,h).x*0.5
	p = p.round()
	if outline:
		draw_string_outline(face,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,h,outline,INK)
	draw_string(face,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,h,c)

func map_pos(p: Vector3) -> Vector2:
	return MAP+Vector2(p.x,p.z)*SCALE

func arrow(pos: Vector2,angle: float,color: Color,scale := 1.0):
	var pts := PackedVector2Array()
	for offset in [Vector2(0,-9),Vector2(6,6),Vector2(0,3),Vector2(-6,6)]:
		pts.push_back(pos+offset.rotated(angle)*scale)
	draw_colored_polygon(pts,color)

func _land():
	land.draw_circle(MAP,64,INK,true,-1,true)
	land.draw_circle(MAP,61,Color("236079"),true,-1,true)
	land.draw_colored_polygon(chart,Color("9ac37a"))
	for p in map_points:
		land.draw_rect(Rect2(p-Vector2(1.3,1.3),Vector2(2.6,2.6)),Color("397960b7"))
	land.draw_circle(map_pos(g.island.lake),7.64,Color("236079"))
	land.draw_line(map_pos(g.island.lake)-Vector2(9,0),map_pos(g.island.lake)+Vector2(9,0),GOLD,1.5)
	for t in g.island.towns:
		var p := map_pos(t)
		for d in [Vector2(-4,0),Vector2(5,0),Vector2(0,4),Vector2(0,-4)]:
			land.draw_rect(Rect2(p+d-Vector2(2,2),Vector2(4,4)),Color("ba5935"))

func chart_map():
	if (g.studied and not g.fitted and not g.seal) or not g.me.hand:
		for n in g.loot:
			if n.get_meta("gear")[4]==1 and n.position.distance_squared_to(g.me.position)<12000:
				var tile := map_pos(n.position)
				draw_rect(Rect2(tile-Vector2(2,2),Vector2(4,4)),INK)
				draw_rect(Rect2(tile-Vector2(1.3,1.3),Vector2(2.6,2.6)),GOLD)
	var c := map_pos(g.center)
	draw_arc(c,maxf(1,g.radius*SCALE),0,TAU,100,Color("b67aff"),3,true)
	draw_arc(map_pos(g.next),maxf(1.5,g.RINGS[g.phase+1]*SCALE),0,TAU,96,Color.WHITE,1.9,true)
	if is_instance_valid(g.island.vault):
		var target := map_pos(g.island.mast)
		draw_circle(target,5.0,INK)
		draw_circle(target,3.5,GOLD)
		if g.me.hand and not g.studied or g.seal and g.phase>=2:
			draw_arc(target,6+2*sin(4*g.elapsed),0,TAU,24,PALE,1.5,true)
	var p := map_pos(g.me.position)
	arrow(p,-g.yaw,INK,1.23)
	arrow(p,-g.yaw,Color.WHITE,0.87)
	label("N",568,18,13,PALE,true,bold,4)
	var left := ceili(g.remains)
	panel(511,136,114,24)
	label(("MOVE" if g.closing else "RING "+str(g.phase+1)),521,153,13,Color("e2adff"))
	label("%d:%02d"%[left/60,left%60],599,154,17,PALE,true,display)

func inventory():
	var me = g.me
	panel(12,407,203,59)
	panel(20,415,140,16,Color("384663"))
	if me.armor>0:
		panel(20,415,maxf(5,140*me.armor*0.01),16,AQUA)
	panel(18,437,140,21,Color("384663"))
	panel(18,437,maxf(5,140*Yard.health),21,GREEN if Yard.health>0.29 else RED)
	for i in range(1,4):
		draw_line(Vector2(19+35*i,437),Vector2(17+35*i,458),INK,1.5)
		draw_line(Vector2(21+35*i,415),Vector2(19+35*i,431),INK,1.5)
	label(str(ceili(me.armor)),184,430,18,AQUA,true,display)
	label(str(ceili(Yard.health*100)),182,457,23,PALE,true,display)
	if g.seal:
		panel(14,380,124,23)
		label("MAST SEAL",24,397,14,GOLD)
	panel(353,417,68,49)
	draw_rect(Rect2(365,439,21,7),PALE)
	draw_rect(Rect2(372,432,7,21),PALE)
	label(str(me.dressings),399,451,22,PALE,true,display)
	label("B",364,430,14,GOLD,true,bold,3)
	panel(421,417,205,49)
	panel(424,417,200,4,GOLD)
	label(g.WEAPONS[me.hand].to_upper(),435,451,17)
	label(str(me.ammo) if me.hand>=3 else "–",595,454,27,GOLD,true,display)
	if me.spare:
		panel(469,386,155,28,Color("101c32cb"))
		label("Y",485,406,15,GOLD,true)
		label(g.WEAPONS[me.spare].to_upper(),504,406,14)
	if me.healing:
		draw_arc(Vector2(320,240),22,-PI*0.5,TAU*(1-(me.healing-g.elapsed)/1.65)-PI*0.5,40,GREEN,5,true)

func status():
	panel(14,14,125,44)
	label("%02d"%g.alive,42,49,33,PALE,true,display)
	label("ALIVE",70,43,17)
	panel(139,14,70,44,Color("101c32d4"))
	draw_arc(Vector2(158,36),7,0,TAU,24,GOLD,2,true)
	draw_line(Vector2(147,36),Vector2(169,36),GOLD,1.8,true)
	draw_line(Vector2(158,25),Vector2(158,47),GOLD,1.8,true)
	label(str(g.me.kills),187,47,25,PALE,true,display)
	for i in 2:
		if g.logbook.size()<=i or g.logbook[i][0]+5<g.elapsed:
			break
		var msg: Array = g.logbook[i]
		label(msg[1]+"   >   "+msg[2],18,102+i*19,14,PALE,false,bold,4)
	var angle := -rad_to_deg(g.yaw)
	for i in range(-3,4):
		var k := roundi(angle/15)+i
		var x := 320+(k*15-angle)*1.85
		if k%3==0:
			label(["N","NE","E","SE","S","SW","W","NW"][posmod(k/3,8)],x,30,15,PALE,true,bold,4)
		else:
			draw_line(Vector2(x,22),Vector2(x,27),INK,4,true)
			draw_line(Vector2(x,22),Vector2(x,27),PALE,1.5,true)
	arrow(Vector2(320,39),PI,GOLD,0.46)

func reticle():
	var aim := Vector2(320,240)
	if g.notice_until<=g.elapsed and g.me.hand and (not g.studied or g.seal and g.phase>=2) and g.watch<0:
		var target: Vector3 = g.island.mast+Vector3.UP*4.0
		var diff: float = g.cam.global_position.distance_to(target)
		if diff>9 and not g.cam.is_position_behind(target) and not Yard.feel.get("bare", false):
			var pt: Vector2 = g.cam.unproject_position(target)
			pt.x = clampf(pt.x,49,490)
			pt.y = clampf(pt.y,123,314)
			arrow(pt,PI,INK,1.2)
			arrow(pt,PI,GOLD,0.9)
			label("MAST  %dm"%roundi(diff),pt.x,pt.y-12,13,GOLD,true,bold,4)
	if not g.me.gliding:
		for i in 4:
			var dir := Vector2.from_angle(i*PI*0.5)
			draw_line(aim+dir*5,aim+dir*12,INK,4,true)
			draw_line(aim+dir*5,aim+dir*12,PALE,1.8,true)
			if g.hit_until>g.elapsed:
				dir = dir.rotated(0.785)
				draw_line(aim+dir*7,aim+dir*15,RED,3,true)
		draw_circle(aim,1.6,PALE)
		if g.hit_until>g.elapsed:
			label(g.hit_text,343,225,20,GOLD,false,bold,4)
	if g.damage_at+1.25>g.elapsed:
		var d: Vector3 = g.damage_dir.rotated(Vector3.UP,-g.yaw)
		var angle := atan2(d.z,d.x)
		draw_arc(aim,65,angle-0.39,angle+0.39,20,RED,6,true)
	if g.watch>=0:
		var f = g.fighters[g.watch]
		var p: Vector3 = f.position+Vector3.UP*2.12
		if f.hp>0 and not g.cam.is_position_behind(p):
			var q: Vector2 = g.cam.unproject_position(p)
			arrow(q,PI,RED,0.64)
			if f.wind>0:
				label("!",q.x,q.y-11,24,GOLD,true,display,5)
			else:
				draw_rect(Rect2(q.x-21,q.y-16,42,6),INK)
				draw_rect(Rect2(q.x-20,q.y-15,40*f.hp*0.01,4),RED)
	if g.outside():
		draw_rect(Rect2(0,0,640,480),Color("9455ef38"))
		label("STORM   •   GET INSIDE",320,83,19,PALE,true,bold,5)
	elif g.flat(g.me.position-g.next).length()>g.RINGS[g.phase+1]:
		var d: Vector3 = (g.next-g.me.position).rotated(Vector3.UP,-g.yaw)
		var dir := Vector2(d.x,d.z).normalized()
		arrow(aim+dir*105,dir.angle()+PI/2,INK,1.4)
		arrow(aim+dir*105,dir.angle()+PI/2,PALE,1.0)

func prompt():
	var msg := ""
	if g.me.gliding:
		msg = "GLIDE   /   R  DIVE"
		label("BE THE LAST ONE",320,79,24,PALE,true,display,5)
	elif g.current_loot:
		var a: Array = g.current_loot.get_meta("gear")
		msg = "X   "+("OPEN CHEST" if a[4]==1 else "TAKE  "+g.WEAPONS[a[0]].to_upper())
		if a[4]==2:
			if not g.studied:
				msg = "X   READ MAST LOCK"
			elif g.seal:
				msg = "X   FIT SUN SEAL"
			elif not g.fitted:
				msg = "FIND SUN SEAL"
			else:
				msg = "X   TURN KEY" if g.phase>=2 else "LOCKED   /   RING 3"
	elif g.current_door:
		msg = "X   "+("CLOSE" if g.current_door.open else "OPEN")
	elif g.me.hidden_in_grass:
		msg = "HIDDEN"
	elif g.me.hp<60 and g.me.dressings and not g.me.healing:
		msg = "B   BANDAGE"
	elif g.me.ammo<=0 and g.me.hand>=3:
		msg = "OUT OF AMMO"
	elif g.seal and g.phase==2:
		msg = "GOLD MARK   /   MAST CACHE"
	if msg:
		var w := bold.get_string_size(msg,HORIZONTAL_ALIGNMENT_LEFT,-1,15).x+28
		var y := 349 if not g.me.gliding else 363
		panel(320-w/2,y,w,31)
		label(msg,320,y+21,15,GOLD,true)
	var hint := "STAY IN THE WHITE RING"
	if g.me.gliding:
		hint = "STEER TO A CHEST"
	elif g.watch>=0:
		hint = "ZL  AIM    ZR  ATTACK"
	elif g.outside():
		hint = "RUN TO SAFETY"
	elif not g.me.hand:
		hint = "FIND A CHEST"
	elif not g.studied:
		hint = "CHECK THE GOLD MAST"
	elif not g.seal and not g.fitted:
		hint = "FIND A SEAL IN A CHEST"
	elif is_instance_valid(g.island.vault):
		hint = "RETURN TO THE MAST" if g.phase>=2 else "SURVIVE TO RING 3"
	elif g.alive<=3:
		hint = "BE THE LAST ONE"
	panel(13,61,196,22,Color("101c32bd"))
	label(hint,22,77,12,GOLD)
	if g.notice_until>g.elapsed:
		label(g.notice,320,121,17,GOLD,true,bold,5)

func _draw():
	chart_map()
	inventory()
	status()
	reticle()
	prompt()
	if Yard.ended:
		draw_rect(Rect2(0,0,640,480),Color("101c3244"))
		panel(120,176,400,113)
		label("LAST ONE" if Yard.ended==2 else "PLACED  #%d"%(g.alive+1),320,244,52,GOLD,true,display)
		label("%d  ELIMINATIONS"%g.me.kills,320,274,17,PALE,true)

