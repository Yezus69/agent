extends Node2D
const INK := Color("172344")
const CREAM := Color("fff5d5")
const HONEY := Color("ffca32")
const ROSE := Color("f44757")
const MINT := Color("76ffdc")
const FONT := ["lilitaone","chewy","titanone","carterone","fredoka","bubblegumsans","boogaloo"]
var game
var face: Font
var read: Font
var style := 0
var glow := 0.0
var last := 1.0
var heart := PackedVector2Array()
var star := PackedVector2Array()
var home_at := Vector2(20,424)
var clock := 0.0

func start(g,r):
	game = g
	read = Lib.font("lilitaone")
	face = Lib.font(FONT[r.randi()%FONT.size()])
	style = r.randi()%3
	home_at = [Vector2(20,423),Vector2(242,423),Vector2(129,84)][style]
	if game.place == 8:
		home_at = Vector2(126,423)
	if star.is_empty():
		for i in 10:
			star.append(Vector2.UP.rotated(i*PI/5)*(1 if i%2==0 else 0.54))
		for i in 32:
			var a := i*TAU/32
			heart.append(Vector2(pow(sin(a),3),-(13*cos(a)-5*cos(2*a)-2*cos(3*a)-cos(4*a))/16.0))

func _process(d):
	if game:
		clock += d
		if Yard.health<last:
			glow = 0.36
		glow -= d
		last = Yard.health
		queue_redraw()

func stamp(shape: PackedVector2Array,p: Vector2,r: float,hue: Color,angle:=0.0):
	var v := Transform2D(angle,Vector2.ONE*r,0,p)*shape
	draw_colored_polygon(v,hue)
	v.append(v[0])
	draw_polyline(v,INK,2.9,true)
	draw_circle(p-Vector2(0.4,0.38)*r,0.14*r,CREAM,true,-1,true)

func word(msg: String, p: Vector2, s: int, c:=CREAM, f: Font=null, w:=0, stroke:=0):
	if not f:
		f = read
	if w>0:
		s = mini(s,int(s*w/maxf(1,f.get_string_size(msg,HORIZONTAL_ALIGNMENT_LEFT,-1,s).x)))
		p.x += (w-f.get_string_size(msg,HORIZONTAL_ALIGNMENT_LEFT,-1,s).x)*0.5
	if stroke:
		draw_string_outline(f,p,msg,HORIZONTAL_ALIGNMENT_LEFT,-1,s,stroke,INK)
	draw_string(f,p,msg,HORIZONTAL_ALIGNMENT_LEFT,-1,s,c)

func ribbon(p: Vector2,w: float,h: float,c: Color,tip:=10.0):
	var poly := PackedVector2Array([Vector2(0,0),Vector2(w+tip,0),Vector2(w,h*0.5),Vector2(w+tip,h),Vector2(0,h),Vector2(-tip,h*0.5)])
	var points := Transform2D(0,p-Vector2(0,h*0.5))*poly
	draw_colored_polygon(points,c)
	points.append(points[0])
	draw_polyline(points,INK,3,true)

func _draw():
	if not game:
		return
	if glow>0:
		draw_rect(Rect2(0,0,640,480),Color(1,0.1,0.12,glow*0.62),false,32)
	for i in 5:
		var f := clampf(Yard.health*5-i,0,1)
		stamp(heart,Vector2(29+i*30,28),14,Color("442846").lerp(ROSE,f))
	if game.hero.breath < 0.99:
		draw_rect(Rect2(16,49,150,10),INK)
		draw_rect(Rect2(18,51,146*game.hero.breath,6),MINT)
	ribbon(Vector2(510,29),108,33,INK)
	stamp(star,Vector2(508,28),21,HONEY,-0.2)
	word("%02d / %d"%[game.stars,game.quota],Vector2(532,38),24,CREAM,null,81)
	if game.place == -1:
		word("Beat the North Wind",Vector2(469,63),16,HONEY,null,161,5)
		if game.age < 5:
			word("D-pad up   Flight book",Vector2(9,62),16,CREAM,null,166,5)
	elif game.jobs:
		for i in 5:
			stamp(star,Vector2(526+i*20,60),9,HONEY if i in game.manifest[game.place].won else Color("536583"))
	if game.ended>0 or Yard.ended==2:
		ribbon(Vector2(93,230),454,80,INK)
		word("The stars are home!",Vector2(96,243),44,HONEY,face,448)
		word("%d of 40 stamps     •     %d deaths"%[game.stars,Yard.deaths],Vector2(95,302),24,CREAM,read,450,6)
		return
	var pos := home_at
	if game.place==8:
		word("R  Dodge    B  Strike",Vector2(191,34),20,CREAM,read,258,7)
	else:
		if home_at.y<200:
			pos.y = 111 if game.place==-1 else 100
		ribbon(pos+Vector2(2,6),371,48,INK)
		ribbon(pos+Vector2(0,2),371,48,CREAM)
		var text: String = game.topic
		var wide := clampf(face.get_string_size(text,HORIZONTAL_ALIGNMENT_LEFT,-1,20).x+46,154,313)
		ribbon(pos+Vector2(8,-25),wide,27,Color("136678") if style==1 else Color("bf354a"),8)
		word(text,pos+Vector2(17,-18),20,Color.WHITE,face,int(wide-20))
		word(game.line,pos+Vector2(6,13),23,INK,null,356)
	if game.jobs:
		var right := 416 if pos.x<40 else 14
		var y := 419 if pos.y>200 else 444
		word("Hold Y   New deed",Vector2(right,y),18,CREAM,null,206,6)
		word("SELECT    Fly home",Vector2(right,y+21),19,HONEY if game.ready_to_go() else CREAM,null,206,6)
	if game.timer>0:
		word("%.1f"%game.timer,Vector2(260,43),28,HONEY,null,120,6)
	if game.toast_time>0:
		word(game.toast,Vector2(50,175 if pos.y<200 else 80 if game.place==8 else 102),26,HONEY,read,540,8)
	elif game.featured and game.age < 2.4:
		word(game.featured,Vector2(60,176 if pos.y<200 else 112),32,CREAM,face,520,9)
	elif not Yard.feel.get("bare",false) and game.place!=8:
		_pointer()
	if game.place!=8 and Input.is_action_pressed("d_up"):
		_book()
	if game.flight != -2 or game.age<0.45 and not (game.place==-1 and game.stars==0 and game.plan==0):
		var t: float = clampf(1.0-(game.travel if game.flight!=-2 else game.age)/0.43,0,1)
		draw_rect(Rect2(0,0,640,480),Color(CREAM,t*t))

func _pointer():
	var w: Array = game.wants()
	if w.is_empty() or not w[0].has("at"):
		return
	var at = w[0].at
	var a: Vector3 = at.global_position if at is Node3D else at
	var cam: Camera3D = game.cam
	var delta := a-cam.global_position
	if a.distance_to(game.hero.position)<1.35:
		return
	var p := cam.unproject_position(a+Vector3.UP*2.5)
	var angle := 0.0
	if cam.is_position_behind(a) or not Rect2(42,86,556,304).has_point(p):
		var v := cam.global_basis.inverse()*delta
		var d := Vector2(v.x,v.z).normalized()
		p = Vector2(320,242)+d*Vector2(277,119)
		angle = d.angle()-PI/2
	else:
		p.y -= sin(clock*4)*4
	var v := Transform2D(angle,p)*PackedVector2Array([Vector2(-11,-9),Vector2(0,-5),Vector2(11,-9),Vector2(0,6),Vector2(-11,-9)])
	draw_colored_polygon(v,HONEY)
	draw_polyline(v,INK,2.5,true)

func _book():
	draw_rect(Rect2(0,0,640,480),Color(0.04,0.07,0.13,0.57))
	ribbon(Vector2(79,231),480,346,CREAM,13)
	ribbon(Vector2(61,80),516,52,Color("176779"),16)
	word(game.topic,Vector2(87,90),30,Color.WHITE,face,466)
	if game.jobs:
		for i in 5:
			var a: Dictionary = game.jobs.acts[i]
			var done: bool = i in game.manifest[game.place].won
			var y := 145+51*i
			stamp(star,Vector2(107,y),17,HONEY if done else game.jobs.TINT[i])
			word(str(i+1)+"   "+game.jobs.TITLES[a.kind],Vector2(137,y),21,INK)
			word("Posted!" if done else a.items[a.done].text,Vector2(164,y+21),17,Color("206075"))
			if i==game.jobs.chosen:
				word("NOW",Vector2(464,y),17,ROSE)
		word("Hold Y to change deed  •  SELECT to fly home",Vector2(103,394),17,INK,read,427)
	else:
		for i in 8:
			var row: Dictionary = game.manifest[i]
			var k: int = row.band
			var y := 133+31*i
			stamp(star,Vector2(105,y-4),11,Color(game.land.BADGE[k]))
			word(game.land.THEMES[row.id][0],Vector2(135,y+3),20,INK)
			var status: String = "%d of 5"%row.won.size() if game.stamped[k] else ("Post "+game.land.COLOURS[k] if game.stars>=game.gates[k] else "%d stars"%game.gates[k])
			word(status,Vector2(374,y+3),20,Color("206075"),read,151)
		word("Send 3 gifts and earn %d stars to open the arch"%game.quota,Vector2(87,393),18,INK,read,467)

