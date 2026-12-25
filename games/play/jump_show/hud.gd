extends Node2D

const Make = preload("res://kit/items_make.gd")
const INK := Color("191432")
const GOLD := Color("ffcd24")
const PINK := Color("ff3461")
const MINT := Color("54f5cd")
const WHITE := Color("fffcf1")
var game
var font: Font
var wide: Font
var flash := 0.0

func _physics_process(dt: float):
	flash = maxf(0,flash-dt)

func _ready():
	font = Lib.font("fonts/lilitaone-regular")
	wide = Lib.font("fonts/archivoblack-regular")

func panel(x: float,y: float,w: float,h: float,col: Color):
	draw_colored_polygon(PackedVector2Array([Vector2(x+7,y),Vector2(x+w,y),Vector2(x+w-7,y+h),Vector2(x,y+h)]),col)

func label(s: String,x: float,y: float,size: int,col: Color=WHITE,middle:=false,f: Font=font):
	if middle: x -= f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x*.5
	draw_string(f,Vector2(round(x),round(y)),s,HORIZONTAL_ALIGNMENT_LEFT,-1,size,col)

func emblem(p: Vector2,poly: PackedVector2Array,col: Color):
	draw_colored_polygon(Transform2D(0,Vector2(1,-1),0,p)*poly,col)

func _draw():
	if not game: return
	if flash>0:
		draw_rect(Rect2(0,0,640,480),Color(PINK,flash))
	var c = game.c
	var n: int = game.round_no+1
	var heading: String = c.title.to_upper()
	var w := font.get_string_size(heading,HORIZONTAL_ALIGNMENT_LEFT,-1,22).x
	panel(11,14,113+w,34,INK)
	panel(13,10,91,34,GOLD)
	label("%02d / %02d"%[n,game.draw.size()],57,35,22,INK,true)
	label(heading,109,39,22)
	panel(13,48,140,26,INK)
	for i in 5:
		var p := Vector2(33+25*i,60)
		var full := Yard.health>i*.2+.05 and Yard.ended!=1
		emblem(p,Make.heart(10.4),PINK if full else Color("635877"))
		if full: draw_circle(p+Vector2(-4,-4),2,WHITE)
	panel(488,13,143,36,INK)
	draw_circle(Vector2(511,31),11,Color("ff8a00"))
	draw_circle(Vector2(511,30),9.4,GOLD)
	emblem(Vector2(511,30),Make.star(6),WHITE)
	label(str(game.score),529,38,22)
	emblem(Vector2(578,31),Make.star(13,.64),PINK)
	emblem(Vector2(578,31),Make.star(8),WHITE)
	label(str(game.medals),595,38,22)
	if c.limit>0:
		panel(532,52,94,32,PINK)
		label("%.1f s"%maxf(0,c.limit-c.clock),579,76,22,WHITE,true)
	if c.rivals:
		var pos := 1
		for racer in c.rivals:
			if racer.node.position.z<game.body.position.z-.01: pos += 1
		panel(443,52,89,32,INK)
		label(["1ST","2ND","3RD","4TH"][pos-1],488,76,22,MINT if pos==1 else WHITE,true)
	var tip: String = c.tip
	if n==1 and c.clock<2.8: tip = "Win every heat for the High Tide Cup!"
	if c.relay==2: tip = "Return to the dock   /   X  Fit battery"
	if c.relay==3: tip = "Ride the lift to the finish"
	var near: bool = game.body.position.distance_to(c.end.position)<10 and c.relay in [0,3]
	if near and not c.finale and not c.limit: tip = "Kick a ball through for a heart!"
	if (c.relay or c.clock<4.8 or c.finale or c.limit>0 or near) and game.waiting<=0 and not Yard.ended:
		var length := font.get_string_size(tip,HORIZONTAL_ALIGNMENT_LEFT,-1,20).x+38
		panel(320-length*.5,429,length,35,INK)
		label(tip,320,453,20,WHITE,true)
	if game.waiting>0 or Yard.ended:
		var msg: String = "HEAT CLEAR!" if game.clear else game.reason.to_upper()
		if Yard.ended: msg = "CUP CHAMPION!" if Yard.ended==2 else "SHOW OVER"
		if game.clear and game.bumpers.scored:
			panel(218,237,205,33,INK)
			label("FINISH KICK  +1",319,260,21,MINT,true)
		panel(122,167,396,72,INK)
		panel(117,162,396,72,GOLD if game.clear else PINK)
		label(msg,316,210,36,INK,true,wide)

