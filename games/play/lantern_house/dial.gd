extends CanvasLayer

const Make = preload("res://kit/items_make.gd")
const INK := Color("20152f")
const GOLD := Color("ffca51")
const MILK := Color("fff4cd")
const AQUA := Color("81f3ff")
var ink := Control.new()
var font: Font
var g
var hurt := 0.0
var journal := 0.0

func init(game):
	g = game
	font = Lib.font("fonts/lilitaone-regular")
	add_child(ink)
	ink.set_anchors_preset(Control.PRESET_FULL_RECT)
	ink.draw.connect(paint)
	g.h.hurt.connect(func(_v,_w): hurt=0.4)

func _physics_process(d):
	journal = journal+d if Input.is_action_pressed("select") else 0.0

func _process(d):
	hurt = maxf(hurt-d,0)
	ink.queue_redraw()

func text(s:String,x:float,y:float,size:=22,c:=MILK):
	var p := Vector2(roundf(x-font.get_string_size(s,0,-1,size).x*0.5),y)
	ink.draw_string_outline(font,p+Vector2(0,1),s,0,-1,size,6,INK)
	ink.draw_string(font,p,s,0,-1,size,c)

func shape(list,at,col,edge:=2.0):
	var vs: PackedVector2Array = Transform2D(Vector2.RIGHT,Vector2.UP,at)*PackedVector2Array(list)
	ink.draw_colored_polygon(vs,col)
	vs.append(vs[0])
	ink.draw_polyline(vs,INK,edge,true)

func ribbon(s,c:=MILK,y:=437,sz:=23):
	var w := font.get_string_size(s,0,-1,sz).x*0.5+28
	shape([Vector2(-w,0),Vector2(-w+14,20),Vector2(w-14,20),Vector2(w,0),Vector2(w-14,-20),Vector2(-w+14,-20)],Vector2(320,y),Color("20152fdb"))
	for f in [-1,1]:
		ink.draw_line(Vector2(340-w,y+f*17),Vector2(300+w,y+f*17),Color("cc8951"),1.8)
	text(s,320,y+8,sz,c)

func lantern(x,y):
	var p := Vector2(x,y)
	ink.draw_circle(p+Vector2(0,-14),7,INK)
	ink.draw_arc(p+Vector2(0,-14),5,0,TAU,18,GOLD,2.5,true)
	shape([Vector2(-12,-9),Vector2(-4,-14),Vector2(4,-14),Vector2(12,-9),Vector2(10,9),Vector2(12,13),Vector2(-12,13),Vector2(-10,9)],p,GOLD,3.5)
	ink.draw_rect(Rect2(x-7,y-7,14,15),Color("ff780c"))
	ink.draw_colored_polygon(Transform2D(0,p)*Make.star(8,0.55,4),Color("fffaad"))

func action():
	var p: Vector3 = g.h.position
	if g.finished:
		return "Daybreak!"
	if g.h.mode=="dead":
		return "Lights out" if g.life_count==Yard.deaths else "Back to the checkpoint"
	if g.loft:
		match g.thief.state:
			"open": return "X   Grab the dizzy thief!"
			"held": return "B   Throw!"
			"wind","leap": return "Jump the red ring!"
			_: return "Dodge, then grab with X"
	if g.world:
		var w = g.world
		if g.returning:
			return "Lantern lit!"
		if g.homeward>0:
			return "Hold Y to go home"
		if w.near(w.cache.position,2,2.1):
			return "X   Open the diving chest"
		if g.h.mode=="swim":
			return "A   Swim up      ZL   Dive"
		if w.racing:
			return "Race   %d / %d      %.1f s" % [w.flag,w.rings.size(),maxf(0,w.record-w.lap)]
		for trap in w.sweepers:
			if p.distance_to(trap.position)<6:
				return "Jump the embers"
		if g.h.hands.holds:
			return "X   Set down the bell" if w.near(w.stand.position,2.1) else "Bring the bell to the gold ring"
		if 2 not in w.won and w.near(w.bell.position,2.8):
			return "X   Lift the bell"
		if w.keeper.hp>0 and w.near(w.keeper.position,8,4):
			return "B   Strike    ZR   Heavy blow"
		if w.near(w.base,8):
			return "Peak   •   Bell   •   Race    /    Select for deeds"
		if p.distance_to(w.roadbed[-1].p)<10:
			return "Bring the bell here" if 2 not in w.won else "Bell delivered"
		if w.sparks()==7:
			return "One more spark!"
		return ["Beat the hill keeper","Reach the summit","Return the bell","Race the duck","Gather eight sparks","Dive for the chest"][w.goal]
	if g.unlocked():
		return "Return to the sun door downstairs"
	for w in g.worlds:
		if w.frame_pos.distance_to(p)<6.3:
			return "A   "+g.PLACES[w.kind]+"    "+str(w.won.size())+"/6"
	if p.z>15 and p.y>4:
		return "Jump into a painting   •   Select for seals"
	if p.z>7 and p.y>2 or absf(p.x)>9:
		return "Gallery gate    %d / %d" % [g.lights,g.entry] if g.lights<g.entry else "More paintings upstairs"
	if p.distance_to(g.SUN)<5:
		return "Sun door    %d lights   +   every seal"%g.need
	if g.lights>=g.entry and g.seals<g.worlds.size():
		return "Light a seal in each painting"
	if g.lights==0:
		return "A    Jump into a painting"
	return "Find %d lights to open the gallery"%g.entry if g.lights<g.entry else "Collect lanterns for the sun door"

func paint():
	if not g.h:
		return
	if hurt>0:
		ink.draw_rect(Rect2(0,0,640,480),Color(1,0,0,hurt*0.48))
	for i in 5:
		var p := Vector2(29+i*28,29)
		var on := Yard.health>(i+0.01)*0.2
		shape(Make.heart(12.4),p,Color("fc3259") if on else Color("43314d"),3.5)
		if on:
			ink.draw_circle(p+Vector2(-5,-5),2.9,Color("ffbec0"))
	text("x "+str(g.life_count-Yard.deaths),181,38,23)
	lantern(525,31)
	text(str(g.lights)+" / "+str(g.need),582,40,28,GOLD)
	var w = g.world
	if not w:
		for i in g.worlds.size():
			var c := GOLD if not g.worlds[i].won.is_empty() else Color("5f5476")
			shape(Make.star(10,0.66,8),Vector2(609-i*23,62),c)
	else:
		text("Y  Home",56,67,20)
		shape(Make.shape("diamond",12),Vector2(547,64),AQUA)
		text("%d / 8"%w.sparks(),591,71,21,AQUA)
		if g.h.breath<0.99:
			ink.draw_rect(Rect2(220,390,200,14),INK)
			ink.draw_rect(Rect2(222,392,196*g.h.breath,10),AQUA)
	if g.loft:
		text("BELL THIEF",320,39,25)
		for i in 3:
			shape(Make.shape("diamond",12),Vector2(290+i*30,64),Color("eb396a") if i<g.thief.hp else INK)
	elif g.toast_time>0:
		text(g.toast,320,99,29,GOLD)
	elif w:
		text(g.PLACES[w.kind],335,38,24)
	elif g.h.position.y>4:
		text("High Gallery",333,38,24)
	elif g.lights==0:
		text("Relight the attic",340,38,23,GOLD)
	elif g.lights<g.entry:
		text("Gallery  "+str(g.lights)+" / "+str(g.entry),340,38,22,GOLD)
	else:
		text("Sun door",340,38,23,GOLD)
	var line: String = action()
	if line:
		ribbon(line,GOLD if g.loft or g.returning else MILK)
	if g.homeward>0:
		ink.draw_line(Vector2(205,460),Vector2(205+230*g.homeward/0.9,460),GOLD,5.0)
	if g.finished:
		ribbon("The morning bell rings again",GOLD,222,32)
	elif journal>0.22 and not g.loft:
		ink.draw_rect(Rect2(100,76,440,302),Color("20152fee"))
		ink.draw_rect(Rect2(104,80,432,294),GOLD,false,2)
		if w:
			text(g.PLACES[w.kind],320,119,29,GOLD)
			var tasks := ["Beat the keeper on the hill","Climb to the summit","Carry the bell to its ring","Race the duck to the finish","Gather eight coloured sparks","Look below the pool"]
			for i in 6:
				text(tasks[i],320,162+i*36,23,GOLD if i in w.won else MILK)
		else:
			text("The sun door needs every seal",320,118,25,GOLD)
			for i in g.worlds.size():
				var a = g.worlds[i]
				text(g.PLACES[a.kind]+"   %d/6"%a.won.size()+("   Upstairs" if i>=2 else "   Foyer"),320,162+i*40,23,GOLD if a.won else MILK)

