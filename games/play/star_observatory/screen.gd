extends Control

const INK = Color("111630")
const SKY = Color("56f6ff")
const GOLD = Color("ffe455")
const PINK = Color("ff6580")
const WHITE = Color("f8faff")
const PANEL = Color("131b3dea")
var g
var f: Font
var paint := 0.0
var last_state := []
var star := PackedVector2Array()
var stamp := PackedVector2Array()

func _ready():
	f = Lib.font("fonts/lilitaone-regular")
	set_size(Vector2(640,480))
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	star = spark(17.0)
	stamp = spark(11.0)
	queue_redraw()

func spark(r: float):
	var a := PackedVector2Array()
	for i in 10:
		a.append(Vector2.from_angle(i*PI/5-PI/2)*r*(1.0 if i%2==0 else 0.55))
	return a

func plaque(x,y,width,height,c,cut := 8.0):
	var b = x+width
	var d = y+height
	draw_colored_polygon(PackedVector2Array([Vector2(x+cut,y),Vector2(b-cut,y),Vector2(b,y+cut),Vector2(b,d-cut),Vector2(b-cut,d),Vector2(x+cut,d),Vector2(x,d-cut),Vector2(x,y+cut)]),c)

func words(s: String,x,y,sz,c := WHITE,center := false,edge := 0):
	var p := Vector2(x,y)
	if center: p.x -= roundf(f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x*0.5)
	if edge: draw_string_outline(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,edge,INK)
	draw_string(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,c)

func icon(at: Vector2,big: bool,clr: Color):
	draw_set_transform(at)
	var path := star if big else stamp
	draw_colored_polygon(path,clr)
	var stroke := path.duplicate()
	stroke.append(path[0])
	draw_polyline(stroke,INK,2.3,true)
	draw_set_transform(Vector2.ZERO)

func _process(_dt):
	var w = g.world
	var enemy = g.boss if g.mode == 1 else w.boss
	var hp := 0.0
	if is_instance_valid(enemy):
		if enemy.position.distance_to(g.h.position)<19.0 and not enemy.dead:
			hp = enemy.hearts/enemy.hearts_max
	var state := [Yard.health,Yard.deaths,g.stars,g.cells,w,g.prompt,g.toast>0,g.message,g.dialog,g.mode,g.phase,hp,g.h.breath,w.course,int(w.clock*10),w.opened,g.notes_left(),g.held,g.flash,Yard.ended,g.task]
	if last_state != state:
		last_state = state
		paint = hp
		queue_redraw()

func _draw():
	if last_state.is_empty(): return
	var w = g.world
	if g.flash>0:
		draw_rect(Rect2(0,0,640,480),Color(1,.07,.09,g.flash*.84),false,22)
	plaque(14,14,206,45,PANEL,12)
	plaque(20,20,33,33,Color("ffb222"),7)
	plaque(23,27,27,14,INK,5)
	for x in [30,43]:
		draw_circle(Vector2(x,34),3.1,SKY)
	words(str(maxi(0,g.h.s.lives-Yard.deaths)),62,45,23)
	for i in 5:
		var pos := Vector2(84+i*25,28)
		draw_rect(Rect2(pos,Vector2(21,17)),Color("394167"))
		draw_rect(Rect2(pos,Vector2(21*clampf(Yard.health*5.0-i,0,1),17)),SKY if Yard.health>.28 else PINK)
	if g.h.breath<1:
		plaque(17,62,198,21,PANEL)
		draw_rect(Rect2(24,69,182*g.h.breath,7),SKY)
	plaque(510,14,116,45,PANEL,12)
	icon(Vector2(531,36),true,GOLD)
	words("%d / %d"%[g.stars,g.needed],556,44,23,GOLD)
	words(w.title,320,44,24,WHITE,true,7)
	if g.mode>1 or Yard.ended:
		var win: bool = g.mode == 2 or Yard.ended == 2
		plaque(65,145,510,164,PANEL,25)
		icon(Vector2(320,172),true,GOLD if win else PINK)
		words("ON THE AIR!" if win else "SIGNAL LOST",320,233,47,GOLD if win else PINK,true,7)
		words("The moons sing again" if win else "No spare bodies left",320,272,25,WHITE,true)
		return
	if g.dialog:
		if g.dialog=="chart":
			plaque(81,93,478,303,INK,20)
			plaque(86,98,468,293,Color("202c56"),16)
			words("FIELD CHART",320,136,29,SKY,true)
			for i in 6:
				var y := 170+i*29
				icon(Vector2(130,y-7),false,GOLD if w.stars[i] else Color("6876a1"))
				words(g.deed(i),157,y,22,GOLD if w.stars[i] else WHITE)
			words("Cache order    "+g.code(),320,347,19,SKY,true)
			words("A    Go       •       Y to fly home",320,378,19,GOLD,true)
		else:
			plaque(44,278,552,164,PANEL,18)
			words(g.speaker,72,311,22,SKY)
			var y := 346
			for line in g.dialog.split("\n"):
				words(line,72,y,23)
				y += 29
			words("A",550,420,26,GOLD)
		return
	if paint > 0:
		plaque(189,68,262,46,PANEL)
		words("HUSH   /   "+str(g.phase) if g.mode else w.RULERS[w.biome],320,91,20,WHITE,true)
		draw_rect(Rect2(202,98,236*paint,7),PINK)
	if w == g.home:
		words("%d / %d  CELLS"%[g.cells,g.worlds.size()],566,82,18,SKY,true,6)
	else:
		words("%d / 8   NOTES"%(8-g.notes_left()),565,82,18,SKY,true,6)
		if g.h.breath>=1:
			for i in 6:
				icon(Vector2(32+29*i,79),false,GOLD if w.stars[i] else Color("516795"))
		if w.course:
			words("Hoop %d      %.1f"%[w.course,w.clock],320,140 if paint>0 else 87,24,PINK,true,6)
	var s := ""
	if g.h.mode=="dead":
		s = "Rebuilding Zip..."
	elif g.mode==1:
		s = "Strike Hush   •   Jump the wave"
	elif g.prompt:
		s = g.prompt
	elif w == g.home:
		if g.ready_to_play():
			s = "X  Start the broadcast at the dish"
		elif g.cells<g.worlds.size():
			s = "X   Enter a moon    /    Win stars to power the Array"
		else:
			s = "Find more stars to power the Array"
	else:
		if w.course:
			s = "Run through the cyan hoop"
		elif w.count>=g.quota(w) or g.stars>=g.needed and w.count>0:
			s = "Select   More stars       Y   Fly home"
		elif g.task == 4:
			s = "Talk to Pip to race    /    Select   All stars"
		elif g.task == 2:
			s = "Caches   %d / 3     •     Select   Code     Y   Home"%w.opened
		elif g.task == 1:
			s = "Find "+w.RULERS[w.biome]+"     •     Select   Chart     Y   Home"
		elif g.task == 0:
			s = "Climb to the high star     •     Select   Chart     Y   Home"
		else:
			s = "Select   Chart       Y   Fly home"
	if g.toast > 0.0:
		words(g.message,320,395,24,GOLD,true,7)
	if s:
		var wide := minf(610,f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,21).x + 38)
		plaque(320-wide/2,420,wide,42,PANEL,12)
		words(s,320,448,21,WHITE,true)
