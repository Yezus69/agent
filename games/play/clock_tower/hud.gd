extends CanvasLayer
const GOLD := Color("ffcf72")
const INK := Color("171227ed")
const EDGE := Color("ffd99c")
const CREAM := Color("fff6d4")
const RED := Color("ff4d57")
var g
var canvas: Control
var face: Font
var sans: Font

func _ready():
	layer=7
	face=Lib.font("fonts/cinzel-variable")
	sans=Lib.font("fonts/lilitaone-regular")
	canvas = Control.new()
	add_child(canvas)
	canvas.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	canvas.draw.connect(paint)

func _process(_dt):
	canvas.queue_redraw()

func line(a: Vector2,b: Vector2,c: Color,w:=2.0):
	canvas.draw_line(a,b,c,w,true)

func circle(at: Vector2,r: float,c: Color):
	canvas.draw_circle(at,r,c,true,-1,true)

func ring(at: Vector2,r: float,c: Color,w:=1.0):
	canvas.draw_arc(at,r,0,TAU,64,c,w,true)

func gem(at: Vector2,s: float,col: Color):
	canvas.draw_colored_polygon(PackedVector2Array([at+Vector2(0,-s),at+Vector2(s*0.8,0),at+Vector2(0,s),at+Vector2(-s*0.8,0)]),col)

func panel(p: Vector2,w: float,h: float,c:=INK,frame:=GOLD):
	var u := minf(8,h/3.0)
	var outline := PackedVector2Array([p+Vector2(u,0),p+Vector2(w-u,0),p+Vector2(w,u),p+Vector2(w,h-u),p+Vector2(w-u,h),p+Vector2(u,h),p+Vector2(0,h-u),p+Vector2(0,u),p+Vector2(u,0)])
	canvas.draw_colored_polygon(outline,c)
	canvas.draw_polyline(outline,frame,1.4,true)

func text(s: String,at: Vector2,size:=20,col:=CREAM,font: Font=sans):
	at.x -= font.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x*0.5
	canvas.draw_string_outline(font,at,s,HORIZONTAL_ALIGNMENT_LEFT,-1,size,5,Color("171224"))
	canvas.draw_string(font,at,s,HORIZONTAL_ALIGNMENT_LEFT,-1,size,col)

func clock(at: Vector2):
	var hp := Yard.health
	panel(at+Vector2(5,-23),138,22)
	var start := at+Vector2(24,-18)
	if hp>0:
		canvas.draw_rect(Rect2(start,Vector2(112*hp,12)),Color("fa5661"))
		canvas.draw_rect(Rect2(start+Vector2(0,1),Vector2(112*hp,3)),Color("ffb182"))
	for j in range(1,5):
		line(start+Vector2(22*j,0),start+Vector2(22*j,12),INK)
	for j in 3:
		var p := at+Vector2(46+37*j,13)
		var c: Color = g.HUES[j]
		var h: Dictionary = g.houses[j]
		circle(p,13,INK)
		ring(p,12,c,1.8)
		gem(p,8.5,c if h.taken else Color("5f5363"))
		if h.hung:
			line(p+Vector2(-5,0),p+Vector2(-1,4),CREAM,2.8)
			line(p+Vector2(-1,4),p+Vector2(6,-5),CREAM,2.8)
	circle(at,32,INK)
	ring(at,30,GOLD,2.5)
	ring(at,26,Color("976040"),1.0)
	for j in 12:
		var ray:=Vector2.from_angle(j*PI/6)
		line(at+ray*21,at+ray*25,GOLD,2.5)
	line(at,at+Vector2(-2,-21),GOLD,2.6)
	line(at,at+Vector2(-8,-13),CREAM,2.4)
	circle(at,4,GOLD)

func bearing(at: Vector3, col: Color):
	var v: Vector3 = at-g.view.position
	var flat := Vector2(v.x,v.z)
	var eye: Vector3 = -g.view.basis.z
	var angle := Vector2(eye.x,eye.z).angle_to(flat)
	var pos := Vector2(320+clampf(angle*170,-292,292),85)
	var edge := absf(angle)>1.65
	if edge: pos.y=178
	var s: float = signf(angle)
	var d := Vector2(s,0) if edge else Vector2.DOWN
	var offset := d.orthogonal()
	circle(pos,13,INK)
	ring(pos,11.5,col,1.4)
	line(pos+d*4,pos-d*3+offset*5,col,2.5)
	line(pos+d*4,pos-d*3-offset*5,col,2.5)

func paint():
	var f = g.boss
	var h = g.houses[mini(g.home,2)]
	var col: Color = g.HUES[h.level]
	var aim: String = "Find the weight"
	if h.lid>=0.0: aim = "Take the weight"
	if h.taken: aim = "Return to the chain"
	if h.hung: aim = "Ride the hoist"
	if g.home==3:
		aim="Climb to the dial"
		if g.fighting: aim="Strike the open eye"
		if g.victory>0: aim="Midnight"
	if g.hero.stun>0:
		var k: float = clampf(g.hero.stun*4,0,1)
		for i in 16:
			canvas.draw_rect(Rect2(2*i,2*i,640-4*i,480-4*i),Color(0.99,0.1,0.12,k*(16-i)/28),false,2.1)
	clock(Vector2(47,45))
	var center:=Vector2(514,39)
	panel(center-Vector2(109,26),218,52,INK,col)
	text("THE DIAL" if g.home==3 else ["SUN GALLERY","TIDE WORKS","ROSE SPIRE"][g.home],center+Vector2(0,-5),16,col,face)
	text(aim,center+Vector2(0,18),21)
	if g.home<3 and not g.rising:
		if h.hung: bearing(g.elevator.position,col)
		elif h.taken: bearing(h.hook.position,col)
		elif h.weight.position.distance_to(g.hero.position)<13.5: bearing(h.weight.position,col)
	if g.fighting and f.hp>0:
		var c := Vector2(320,420)
		panel(c-Vector2(157,9),314,22)
		canvas.draw_rect(Rect2(c-Vector2(150,3),Vector2(300.0*f.hp/f.full,10)),Color("ee5063"))
		text("THE REGULATOR",c-Vector2(0,17),19,CREAM,face)
		var cue := "STRIKE" if f.mode=="rest" else ("JUMP" if f.index%2==0 else "DODGE")
		if f.hp*2<=f.full and f.mode!="rest": cue="DODGE + JUMP"
		text(cue,c+Vector2(0,39),22,GOLD if f.mode=="rest" else RED)
		var point := Vector2(320,41)
		circle(point,25,INK)
		ring(point,23,GOLD,2)
		var warning: bool=f.mode=="warn"
		var pct: float=clampf(f.beat/0.36 if warning else (f.beat-0.36)/0.64,0.0,1.0)
		var tint := RED if warning else Color("45f9de")
		canvas.draw_arc(point,18,-PI*0.5,TAU*pct-PI*0.5,42,tint,4.0,true)
		line(point,point+Vector2.from_angle(TAU*pct-PI*0.5)*15,CREAM,2.0)
		circle(point,3.5,GOLD)
	if g.callout:
		panel(Vector2(182,394),276,43)
		circle(Vector2(209,416),15,Color("3886da"))
		text("X",Vector2(209,423),21)
		text(g.callout,Vector2(335,423),22)
	elif g.note_time>0:
		text(g.note,Vector2(320,122),24,GOLD)
	elif g.clock<5.5:
		text("11:59   •   Wind all 3 chains and strike midnight",Vector2(320,419),22,GOLD)
		text("A  Jump      B  Hammer      R  Dodge",Vector2(320,449),19)
	if g.victory>0:
		panel(Vector2(94,172),452,119)
		text("MIDNIGHT",Vector2(320,230),42,GOLD,face)
		text("The city wakes",Vector2(320,268),24)

