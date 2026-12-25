extends Control

const GOLD = Color("ffc76f")
const WHITE = Color("fff7dd")
const AQUA = Color("5bf5ec")
const RED = Color("ff5c44")
const DARK = Color("071721ea")
const FAINT = Color("46626d")
const TOOL = ["SP","HK","CR","BA","PR","FR","MG"]
var g
var main
var fine
var large
var snapshot = []

func build(world):
	g = world
	main = Lib.font("fonts/kanit-regular")
	fine = Lib.font("fonts/lato-regular")
	large = Lib.font("fonts/cinzel-variable")
	mouse_filter = MOUSE_FILTER_IGNORE
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)

func _process(_d):
	var key = [g.here, g.scored.size(), Yard.health, g.prompt, g.msg, g.msg_time > 0, g.hero.inv>0.68, g.map_open, Yard.ended]
	if key != snapshot or g.escaping or g.map_open or g.heat>0 or g.rooms[g.here].prize in [5,6]:
		snapshot = key
		queue_redraw()

func panel(x,y,w,h,ink=DARK):
	var cut = minf(8,h/2)
	var a = Vector2(x,y)
	draw_colored_polygon(PackedVector2Array([a+Vector2(cut,0),a+Vector2(w,0),a+Vector2(w,h-cut),
		a+Vector2(w-cut,h),a+Vector2(0,h),a+Vector2(0,cut)]),ink)

func text(words,x,y,sz,ink=WHITE,align=0,font=null):
	if not font: font = main
	var p = Vector2(roundf(x-font.get_string_size(words,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x*align*0.5),y)
	draw_string_outline(font,p,words,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,4,Color("061420d9"))
	draw_string(font,p,words,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,ink)

func arc(pos,r,color,width=2.0,t=1.0):
	draw_arc(pos,r,-PI*0.5,TAU*t-PI*0.5,48,color,width,true)

func diamond(pos,r,ink):
	var a = Vector2(r,0)
	var b = Vector2(0,r)
	draw_colored_polygon(PackedVector2Array([pos+a,pos+b,pos-a,pos-b]),ink)

func meter(x,y,w,ratio,ink):
	draw_rect(Rect2(x,y,w,7),FAINT)
	draw_rect(Rect2(x,y,w*ratio,7),ink)
	for j in range(1,5):
		draw_rect(Rect2(x+floorf(w*j/5.0),y,2,7),DARK)

func _draw():
	if not g: return
	if g.map_open:
		survey()
		return
	var room = g.rooms[g.here]
	panel(13,13,190,49)
	var centre = Vector2(39,37)
	arc(centre,16,GOLD)
	arc(centre,12,AQUA,2.6,Yard.health)
	diamond(centre,6,GOLD)
	meter(67,26,121,Yard.health,AQUA if Yard.health>0.3 else RED)
	for j in 7:
		diamond(Vector2(73+j*18,47),5,GOLD if g.scored.has(j) else FAINT)
	var length = main.get_string_size(room.title.to_upper(),HORIZONTAL_ALIGNMENT_LEFT,-1,18).x+35
	panel(627-length,13,length,33)
	draw_rect(Rect2(622,13,5,24),room.ink)
	text(room.title.to_upper(),609,36,18,WHITE,2)
	if g.escaping:
		panel(227,13,186,40)
		text("AIR   %02d:%02d"%[int(g.air)/60,int(g.air)%60],320,42,24,RED if g.air < 16 else AQUA,1)
	elif room.prize in [5,6] and room.prize not in g.scored:
		var f = room.foe
		panel(216,13,208,49)
		text(f.NAMES[f.kind]+("    II" if f.phase == 2 else ""),320,36,20,GOLD if f.shield else WHITE,1)
		meter(232,44,176,float(f.hp)/f.max_hp,GOLD if f.shield else RED)
	elif g.heat>0.04:
		panel(238,13,164,45)
		text("STEAM",320,35,18,RED,1)
		meter(249,43,141,g.heat,RED)
	if g.bag.size()>0:
		panel(12,436,12+g.bag.size()*36,31)
		for i in g.bag.size():
			text(TOOL[g.bag[i]],36+36*i,458,17,AQUA if i%2 else GOLD,1)
	if g.plan.helmet:
		arc(Vector2(320,240),4,Color("ffffffb0"),1.5)
	if g.time<15 or g.bag.size()>0:
		panel(505,436,122,31)
		text("SELECT",517,457,14,GOLD)
		text("Map",581,458,17,WHITE)
	if g.msg_time>0:
		var col = WHITE if g.time<5 else GOLD
		banner(g.msg,378 if g.prompt else 404,col)
	if g.prompt:
		banner(g.prompt,411,AQUA)
	if g.hero.inv > 0.68 and g.hero.inv<=0.84:
		draw_rect(Rect2(0,0,640,480),Color(1,0.19,0.06,0.14))
	if Yard.ended:
		draw_rect(Rect2(0,0,640,480),Color("061420cd"))
		text("THE BELLS SING" if Yard.ended==2 else "LOST TO THE TIDE",320,236,35,GOLD,1,large)
		text("Seven voices carried home" if Yard.ended==2 else "The pearl went dark",320,273,22,WHITE,1)

func banner(words,y,ink):
	var sz = 20
	var w = main.get_string_size(words,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x+36
	if w>596:
		sz = 17
		w = main.get_string_size(words,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x+36
	panel(320-w/2,y-23,w,32)
	text(words,320,y,sz,ink,1)

func survey():
	draw_rect(Rect2(0,0,640,480),Color("031222f4"))
	var found = g.rooms.filter(func(r):return r.visited)
	text("S E V E N   E C H O E S",26,41,22,GOLD,0,large)
	text("SURVEY   /   %02d"%found.size(),612,41,19,AQUA,2)
	draw_line(Vector2(24,52),Vector2(616,52),FAINT)
	draw_line(Vector2(419,65),Vector2(419,422),FAINT)
	var mn = Vector2.ZERO
	var mx = Vector2.ZERO
	for r in found:
		mn = mn.min(Vector2(r.cell))
		mx = mx.max(Vector2(r.cell))
	var step = minf(74,minf(375/(mx.x-mn.x+1),302/(mx.y-mn.y+1)))
	var org = Vector2(215,226)-(mx+mn)*step*0.5
	var marks = []
	for e in g.edges:
		var a = g.rooms[e.i]
		var b = g.rooms[e.j]
		if not (a.visited or b.visited): continue
		var start = org+Vector2(a.cell)*step
		var end = org+Vector2(b.cell)*step
		var mid = start.lerp(end,0.5)
		draw_line(start if a.visited else mid,end if b.visited else mid,FAINT,5)
		if not e.solved and e.lock>=0:
			marks.append([(TOOL+["VII","X","L"])[e.lock],mid])
	var row = minf(25,364.0/found.size())
	for i in found.size():
		var r = found[i]
		var p = org+Vector2(r.cell)*step
		var s = minf(13,step*0.272)
		var now = r.id == g.here
		var color = RED if r.hot else r.ink
		draw_rect(Rect2(p-Vector2.ONE*s,Vector2.ONE*s*2),color.darkened(0.6))
		draw_rect(Rect2(p-Vector2.ONE*s,Vector2.ONE*s*2),WHITE if now else color,false,2)
		var num = str(i+1)
		text(num,p.x,p.y+5,14,WHITE,1)
		var y = 76+roundf(i*row)
		if now: panel(428,y-14,195,18,Color("316264"))
		text(num,456,y,14,color,2)
		text(r.title,464,y,clampi(int(row-1),14,17),WHITE if now else Color("b9d6de"))
		if r.prize>=0:
			diamond(Vector2(607,y-5),5,GOLD if r.prize in g.scored else FAINT)
	for pair in marks:
		text(pair[0],pair[1].x,pair[1].y+5,13,GOLD,1)
	var pos = org + Vector2(g.hero.position.x,g.hero.position.z)*step/g.plan.PITCH
	arc(pos,9,WHITE)
	draw_line(pos,pos+Vector2.UP.rotated(-g.hero.yaw)*19,WHITE,3,true)
	text(g.rooms[g.here].title+"    /    %+.1f m"%g.rooms[g.here].p.y,215,411,20,WHITE,1)
	draw_line(Vector2(24,430),Vector2(616,430),FAINT)
	var gear = []
	for k in g.bag: gear.append(TOOL[k]+" "+g.plan.TOOLS[k])
	text("   ·   ".join(gear) if gear else "X   Latch        L   Lift        VII   Seal",320,460,16,GOLD,1)
