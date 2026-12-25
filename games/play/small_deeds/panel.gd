extends Control
const INK := Color("182342")
const WHITE := Color("fff5d6")
const SUN := Color("ffbc39")
const MINT := Color("54ecc3")
const PINK := Color("ff5165")
const Scene = preload("scene.gd")
var game
var font
var faces := []
var styles := {}

func _ready():
	size = Vector2(640,480)
	font = Lib.font("fonts/fredoka-variable")
	for face in ["chewy-regular","lilitaone-regular","archivoblack-regular","bangers-regular","baloo2-variable","rye-regular","boogaloo-regular"]:
		faces.append(Lib.font("fonts/"+face))

func _process(_d):
	queue_redraw()

func tile(x,y,w,h,c,r:=12):
	var key = [c,r]
	if not styles.has(key):
		var st := StyleBoxFlat.new()
		st.bg_color = c
		st.set_corner_radius_all(r)
		styles[key] = st
	draw_style_box(styles[key],Rect2(x,y,w,h))

func words(txt,x,y,sz,col:=WHITE,ft=null,align:=0,width:=0):
	if not ft:
		ft = font
	if width:
		while sz>13 and ft.get_string_size(txt,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x > width:
			sz -= 1
	draw_string(ft,Vector2(x,y),txt,align,width if width else -1,sz,col)

func star(pos: Vector2, r: float, col: Color):
	var pts := PackedVector2Array()
	for i in 16:
		pts.append(pos+Vector2.from_angle(i*PI/8)*r*(1.0 if i%2==0 else 0.69))
	draw_colored_polygon(pts,col)

func arrow(pos: Vector2, angle: float, r: float, col: Color):
	var v := Vector2.from_angle(angle)*r
	var n := v.orthogonal()
	draw_line(pos-v*0.8,pos+v*0.72,col,r*0.42,true)
	draw_polyline([pos-v*0.02+n*0.76,pos+v*0.8,pos-v*0.02-n*0.76],col,r*0.4,true)

func button_color(key: String):
	return {"x":Color("50c7ff"),"y":SUN,"b":Color("ff705b")}.get(key.to_lower(),MINT)

func bead(pos,key,r,show):
	draw_circle(pos,r+3,INK)
	draw_circle(pos,r,button_color(key))
	if show:
		words(key.to_upper(),pos.x-r,pos.y+r*0.49,int(r*1.42),INK,faces[1],1,r*2)
	else:
		draw_circle(pos-Vector2(3,4),r*0.22,WHITE)

func code(y):
	var pattern: String = game.pattern
	var origin := Vector2(320,141 if y<100 else 119)
	if game.working:
		origin = Vector2(320,133)
	var show: bool = game.show_pattern>0 or not game.working
	var count: int = pattern.length()
	tile(320-count*24-9,origin.y-27,count*48+18,54,INK,19)
	for j in count:
		var pt := origin+Vector2((j-0.5*(count-1))*48,0)
		if show or j<game.h.index-1:
			bead(pt,pattern[j],18,game.signs)
		else:
			draw_circle(pt,17,Color("54557a"))
			words("?",pt.x-17,pt.y+8,24,WHITE,faces[1],1,34)

func _draw():
	var g = game
	if not g or not g.hero:
		return
	var a = g.port
	var hand = g.h
	var goal: String = g.job[a.saying]
	var corner: int = a.corner
	var y := 16 if corner < 2 or g.working else 389
	var x := 16 if corner%2 == 0 else 318
	var rx := 493 if x==16 else 16
	var title = faces[a.style]
	var sub = Scene.STYLES[a.style][0]
	if g.stage=="take":
		goal = ("Fetch the " if a.saying else "Find the ")+g.job[5]
		sub = g.job[0]
	elif g.other:
		sub = "Second sun"
	elif g.stage=="job" and g.job.size()>5:
		sub = "With "+g.job[5]
	tile(x,y+4,306,72,Color("12203e7a"),18)
	tile(x,y,306,72,INK,18)
	tile(x+3,y+3,300,66,WHITE,15)
	draw_circle(Vector2(x+36,y+36),24,INK)
	star(Vector2(x+36,y+36),19,SUN)
	draw_circle(Vector2(x+36,y+36),6,INK)
	words(sub.to_upper(),x+69,y+25,16,Color("a23c32"),faces[1],0,221)
	words(goal,x+68,y+55,26,INK,title,0,228)
	tile(rx,y,131,72,INK,16)
	star(Vector2(rx+19,y+19),12,SUN)
	words("WISHES",rx+37,y+24,15,WHITE,faces[1])
	words("%02d / %02d"%[g.i,g.docks.size()],rx+13,y+51,24,WHITE,faces[1])
	for j in 4:
		draw_circle(Vector2(rx+118,y+13+j*12),4.6,PINK if j<ceil(Yard.health*4) else Color("5d5672"))
		var col := MINT if j<4-Yard.deaths else Color("53577a")
		tile(rx+13+26*j,y+58,21,6,col,3)
	if g.splashed>0:
		tile(216,136,208,38,INK,17)
		words("Life lost",216,162,22,PINK,faces[1],1,208)
	if g.blows>0.75:
		draw_rect(Rect2(4,4,632,472),Color(1,0.16,0.11,0.62),false,9)
	if g.i==0 and g.timer<2.8 and not g.working and not g.near and not g.casting:
		var pos := 18 if y>300 else 416
		tile(173,pos,294,44,INK,18)
		words("Launch all "+str(g.docks.size())+" wishes",173,pos+30,21,SUN,faces[1],1,294)
	if Yard.ended:
		tile(111,180,418,115,INK,28)
		words("Every wish aloft!" if Yard.ended==2 else "Lost at sea",111,236,42,SUN,faces[1],1,418)
		words("%d perfect   /   %d lost lives"%[g.flawless,Yard.deaths],111,273,22,WHITE,font,1,418)
		return
	if g.casting and not g.pending and (g.working or g.distance()<4.6):
		code(y)
	if not g.pending and not g.working and not Yard.feel.get("bare",false) and not g.near:
		var at: Vector3 = g.subject+Vector3.UP*(2.12+0.09*sin(g.time*4))
		var pt: Vector2 = g.cam.unproject_position(at)
		var inner := Rect2(30,32,580,424)
		var out: bool = not inner.has_point(pt) or g.cam.is_position_behind(at)
		var rot := PI/2
		if out:
			var dir: Vector3 = g.cam.to_local(at)
			rot = atan2(dir.z,dir.x)
			pt = Vector2(320,240)+Vector2.from_angle(rot)*minf(280.0/maxf(0.01,absf(cos(rot))),134.0/maxf(0.01,absf(sin(rot))))
		if not out and y<100:
			pt.y = maxf(110,pt.y)
		draw_circle(pt,17,INK)
		draw_circle(pt,14,SUN)
		arrow(pt,rot,10,INK)
	if g.near or g.working:
		var act: String = hand.action if g.stage=="job" else "X"
		if not g.working and not hand.button():
			act = "X"
		var text: String = {"X":"Touch","Y":"Use tool","B":"Strike","x":"Hold","y":"Hold tool","b":"Hold push","g":"Release on green","h":"Release on green","k":"Release on green","1":"Tap on green","2":"Hit on green","3":"Call on green","p":"Tap fast","q":"Call fast","f":"Hit fast",".":"Wait"}.get(act,"Move stick")
		if g.stage=="take":
			text = "Take "+g.job[5]
		var btn: String = hand.ACT.get(act,"")
		if g.casting:
			text = "Repeat the code" if g.working else "Remember the beads"
			if g.working:
				btn = ""
		elif hand.DIRS.has(act):
			if g.job[2] in ["duck","helm","robot","valve","tuner","soup"]:
				text = "Rotate stick"
			elif g.job[2] in ["plank","leaves","sign","dish"]:
				text = "Sweep stick"
		elif act=="Y" and g.job.size()==5:
			text = "Call"
		var sy := 404 if y<300 else 23
		if not g.working and btn and g.signs:
			var sign: Vector2 = g.cam.unproject_position(g.subject+Vector3.UP*1.62)
			sign = sign.clamp(Vector2(45,149),Vector2(595,294))
			bead(sign,btn,18,true)
		tile(171,sy+3,298,60,Color("16243a77"),23)
		tile(171,sy,298,60,INK,23)
		if hand.DIRS.has(act):
			draw_circle(Vector2(202,sy+30),20,MINT)
			arrow(Vector2(202,sy+30),hand.DIRS[act].angle(),16,INK)
		elif btn:
			bead(Vector2(202,sy+30),btn,20,g.signs)
		else:
			star(Vector2(202,sy+30),18,SUN)
		words(text,237,sy+28,21,WHITE,faces[1],0,217)
		tile(237,sy+38,206,10,Color("505572"),4)
		if act in ["g","h","k","1","2","3"]:
			tile(237+206*hand.lower(),sy+38,206*(hand.upper()-hand.lower()),10,MINT,3)
			draw_circle(Vector2(237+206*hand.value,sy+43),7,WHITE)
		elif hand.value>0.01:
			tile(237,sy+38,206*hand.value,10,MINT,4)
		if g.working and hand.DIRS.has(act):
			var centre := Vector2(83,364)
			draw_circle(centre,41,INK)
			draw_circle(centre,35,Color("3e5372"))
			draw_circle(centre,20,INK)
			draw_arc(centre,29,hand.DIRS[act].angle()-0.55,hand.DIRS[act].angle()+0.55,14,MINT,8,true)
			var tip: Vector2 = centre+hand.stick*28.0
			draw_circle(tip,11,INK)
			draw_circle(tip,8,WHITE)
		if g.working:
			for j in hand.path.length():
				draw_circle(Vector2(320+(j-(hand.path.length()-1)*0.5)*17,sy-12),6,INK)
				draw_circle(Vector2(320+(j-(hand.path.length()-1)*0.5)*17,sy-12),4,MINT if j<hand.index else (SUN if j==hand.index else WHITE))
	if hand.red>0 or g.pending:
		tile(212,322,216,35,INK)
		words(("Page complete!" if g.i%3==0 else "Wish sealed!") if g.pending else hand.error,212,347,20,MINT if g.pending else SUN,faces[1],1,216)

