extends Control

const INK := Color("1e1b29")
const GOLD := Color("ffca67")
const PAPER := Color("fff5da")
const CYAN := Color("66ebe0")
const RED := Color("f94f36")
const PLATE := Color("1c1822ef")
var g
var font: Font
var title: Font
var draw_time := 0.0

func setup(game) -> void:
	g = game
	font = Lib.font("fonts/anton-regular")
	title = Lib.font("fonts/rye-regular")
	size = Vector2(640,480)
	mouse_filter = Control.MOUSE_FILTER_IGNORE

func update() -> void:
	if Yard.ended:
		queue_redraw()

func _process(_dt: float) -> void:
	if g.time!=draw_time:
		draw_time = g.time
		queue_redraw()

func text(t: String, x: float, y: float, pt := 18, color := PAPER, fancy := false, centre := false) -> void:
	var f := title if fancy else font
	var pos := Vector2(x,y)
	if centre:
		pos.x -= f.get_string_size(t,HORIZONTAL_ALIGNMENT_LEFT,-1,pt).x*0.5
	pos = pos.round()
	draw_string_outline(f,pos,t,HORIZONTAL_ALIGNMENT_LEFT,-1,pt,4,INK)
	draw_string(f,pos,t,HORIZONTAL_ALIGNMENT_LEFT,-1,pt,color)

func rect(x: float, y: float, w: float, h: float, col: Color) -> void:
	draw_rect(Rect2(x,y,w,h),col)

func ribbon(x: float, y: float, w: float, h: float, col := PLATE) -> void:
	draw_colored_polygon(PackedVector2Array([Vector2(x+6,y),Vector2(x+w,y),Vector2(x+w-6,y+h),Vector2(x,y+h)]),col)
	rect(x+5,y+h-2,w-12,2,GOLD.darkened(0.24))

func badge(c: Vector2, rad: float, col: Color) -> void:
	var p := PackedVector2Array()
	for j in 12:
		p.append(c+Vector2.from_angle(PI*j/6-PI/2)*rad*(0.55 if j%2 else 1.0))
	draw_colored_polygon(p,col)

func word(t: String, y: float, tone := GOLD) -> void:
	var w := font.get_string_size(t,HORIZONTAL_ALIGNMENT_LEFT,-1,20).x+36
	ribbon(320-w*0.5,y-25,w,35)
	text(t,320,y,20,tone,false,true)

func _draw() -> void:
	if g.braking>0.22:
		ribbon(77,19,486,78)
		text("RED MESA EXPRESS",320,46,18,GOLD,true,true)
		text("TRAIN STOPPED" if Yard.ended else "BRAKES ENGAGED",320,82,30,PAPER,true,true)
		word("%d s  TO SPARE     /     %d  LIVES"%[int(g.clock),g.lives],439,CYAN)
		return
	if g.red>0:
		for j in 7:
			draw_rect(Rect2(j*6,j*6,640-j*12,480-j*12),Color(0.9,0.1,0.05,g.red*(1-j/7.0)),false,7)
	var j: Dictionary = g.job_now()
	var loc: Vector3 = j.node.global_position
	var solving: bool = g.stations.Plate.done
	if solving:
		loc = g.point(g.finish-3.5)
	var dist: float = loc.distance_to(g.hero.position)
	ribbon(15,13,187,48)
	rect(56,22,129,12,Color("59282c"))
	rect(56,22,129*Yard.health,12,Color("ec5134"))
	rect(56,22,129*Yard.health,3,Color("ff9c69"))
	for i in 4:
		rect(80+i*26,22,2,12,INK)
	for i in mini(8,g.ammo):
		var x := 57+i*11
		rect(x,41,6,10,GOLD)
		draw_circle(Vector2(x+3,41),3,GOLD)
		rect(x-1,52,8,2,GOLD)
	if g.ammo==0:
		text("EMPTY",58,54,15,RED)
	if g.key:
		draw_arc(Vector2(155,46),5,0,TAU,16,GOLD,3)
		rect(160,45,20,3,GOLD)
		rect(172,48,3,6,GOLD)
		rect(178,48,3,6,GOLD)
	badge(Vector2(36,36),22,GOLD)
	draw_circle(Vector2(36,36),10,INK)
	text(str(g.lives),36,43,16,PAPER,false,true)
	ribbon(458,13,167,45)
	text("BRIDGE",474,42,17,GOLD)
	var sec := maxi(0,ceili(g.clock))
	text("%d:%02d" % [sec/60,sec%60],539,46,26,RED if sec<60 else PAPER,true)
	if g.world_s>g.gang.boss.car.a-2 and g.gang.boss.hp>0:
		var b: Dictionary = g.gang.boss
		ribbon(209,13,242,48)
		text("CINDER VALE",322,37,19,RED if b.phase>1 else GOLD,true,true)
		rect(222,45,212,7,Color("723a34"))
		rect(222,45,212*float(b.hp)/b.full,7,RED)
	else:
		text(g.current.kind.to_upper(),320,39,19,PAPER,true,true)
	var alarm := ""
	if g.crossing>=0 and not g.stations[g.switches[g.crossing].id].done:
		alarm = "ONCOMING   /   %d s" % ceili(g.switches[g.crossing].left)
	if g.bore>0 and g.bore-g.world_s > -6.5:
		alarm = "ZL    LIE FLAT   /   TUNNEL"
	elif g.rope>0:
		alarm = "B    BREAK FREE"
	elif g.current.kind=="Express" and g.hero.position.y<2.4:
		alarm = "SHELTER   /   EXIT AT HATCH"
	elif g.current.kind=="Sleeper":
		alarm = "NO GUNS    /    PASSENGERS"
	elif g.current.i+1<g.cars.size() and g.cars[g.current.i+1].jump and g.current.b-g.world_s<6.0:
		alarm = "A    JUMP THE GAP"
	if alarm:
		word(alarm,99,CYAN if g.crouch else GOLD)
	elif g.note_t>0:
		word(g.note,99)
	elif solving and g.hero.position.distance_to(g.stations.Plate.node.position)<1.85:
		word("X    READ PLATE",99)
	if g.stations.Plate.done and g.time < g.reading:
		ribbon(230,115,180,48)
		for i in 3:
			var k: int = g.code[i]
			draw_circle(Vector2(267+53*i,138),17,Color(g.COLORS[k]))
			text(str(k+1),267+i*53,146,22,PAPER,false,true)
			if i<g.valve:
				rect(250+i*53,155,34,4,CYAN)
	for m in g.gang.men:
		if m.hp<=0 or m.node.global_position.distance_to(g.hero.position)>13:
			continue
		var q: Vector3 = m.node.global_position+Vector3.UP*2.12
		if g.cam.is_position_behind(q):
			continue
		var at: Vector2 = g.cam.unproject_position(q)
		if m!=g.gang.boss:
			draw_rect(Rect2(at-Vector2(21,4),Vector2(42,8)),INK)
			draw_rect(Rect2(at-Vector2(19,2),Vector2(38.0*m.hp/m.full,4)),RED)
		if m.state=="wind":
			text(m.attack,at.x,at.y-12,19,GOLD,false,true)
			draw_arc(at+Vector2(0,23),19,-PI/2,-PI/2+TAU*(1-m.timer/m.wind),32,RED,4,true)
	var bare: bool = Yard.feel.get("bare", false)
	if not bare and not solving and dist<14 and j.id!="Vale" and not g.cam.is_position_behind(loc):
		var p: Vector2 = g.cam.unproject_position(loc+Vector3.UP*1.95)
		if p.y>72:
			var a := Vector2(p.x,p.y+3*sin(6*g.time))
			draw_colored_polygon(PackedVector2Array([a+Vector2(-10,-8),a+Vector2(10,-8),a+Vector2(0,5)]),INK)
			draw_colored_polygon(PackedVector2Array([a+Vector2(-7,-7),a+Vector2(7,-7),a+Vector2(0,2)]),GOLD)
	if g.near_use:
		word("X    "+g.near_use.to_upper(),369,CYAN)
	ribbon(13,411,614,56)
	var angle: float = atan2(loc.x-g.hero.position.x,g.hero.position.z-loc.z)+g.yaw
	var centre := Vector2(48,438)
	draw_circle(centre,18,INK)
	draw_arc(centre,18,0,TAU,32,GOLD,2,true)
	var arrow := PackedVector2Array()
	for offset in [Vector2(0,-14),Vector2(10,10),Vector2(0,5),Vector2(-10,10)]:
		arrow.append(centre+offset.rotated(angle))
	if not bare: draw_colored_polygon(arrow,GOLD)
	text(("BRAKES   %d / 3"%g.valve) if solving else g.hud_goal.to_upper(),81,447,21)
	if not bare: text("%d m"%roundi(dist),393,446,18,GOLD,false,true)
	for i in g.cars.size():
		var x: float = 433 + 172*i/float(g.cars.size())
		var w: float = 172.0/g.cars.size()-1.4
		var col := Color("897868")
		if g.cut and g.cars[i].a<g.pin_s:
			col = INK
		if i==j.car.i and not bare:
			col = GOLD
			draw_circle(Vector2(x+w*0.5,426),3.5,GOLD)
		if i==g.current.i:
			col = CYAN
			rect(x,449,w,4,CYAN)
		rect(x,432,w,13,col)
	if Yard.ended:
		rect(0,0,640,480,Color(0.08,0.06,0.1,0.42))
		ribbon(34,176,578,128)
		text("RED MESA EXPRESS",320,213,21,GOLD,true,true)
		text(g.end_text,320,268,32,CYAN if Yard.ended==2 else PAPER,true,true)

