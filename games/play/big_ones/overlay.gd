extends Node2D
const B = preload("res://play/big_ones/book.gd")
const INK = Color("10162b")
const DARK = Color("0d1124e8")
const GOLD = Color("ffcf72")
const IVORY = Color("fff3d8")
const RED = Color("fe5165")
const AQUA = Color("58ead5")
const SALT = Color("98c4ec")
var g
var title
var face
var small
var place
var accent
var side
var kind
var h
var b
var camera
var last_frame = []

func configure():
	h = g.h
	b = g.b
	camera = g.cam
	kind = g.layout.type
	place = g.art.scene.theme[0]
	title = Lib.font("fonts/"+["carterone","lilitaone-regular","jersey10-regular","anton-regular"][kind])
	face = Lib.font("fonts/lilitaone-regular")
	small = Lib.font("fonts/kanit-regular")
	side = kind in [1,2]
	accent = [GOLD,IVORY,AQUA,Color("ffad66")][kind]
	queue_redraw()

func refresh():
	var key = [g.mode,Yard.health,g.level,g.flask,g.retries,int(h.wind*135),int(maxf(0,h.reload)*24),
		maxf(h.impact,0),b.hp,b.other_hp,b.knots,b.swallowed,b.open>0,g.message_time>0,g.notice,g.local_time<3.9,h.climbing and h.position.y>=3.74]
	if key!=last_frame or g.mode in ["choose","home","travel"]:
		last_frame = key
		queue_redraw()

func label(font,word,at,size,color=IVORY,align=0,limit=640):
	var width = font.get_string_size(word,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x
	if width>limit:
		size = maxi(12,floori(size*limit/width))
		width = font.get_string_size(word,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x
	at = (at-Vector2(width*align,0)).round()
	draw_string_outline(font,at,word,HORIZONTAL_ALIGNMENT_LEFT,-1,size,4,INK)
	draw_string(font,at,word,HORIZONTAL_ALIGNMENT_LEFT,-1,size,color)

func lozenge(p,r,c):
	draw_colored_polygon(PackedVector2Array([p+Vector2(-r,0),p+Vector2(0,-r),p+Vector2(r,0),p+Vector2(0,r)]),c)

func band(x,y,w,d,c,s=7.0):
	var poly = PackedVector2Array([Vector2(x+s,y),Vector2(x+w,y),Vector2(x+w-s,y+d),Vector2(x,y+d)])
	draw_colored_polygon(poly,c)

func frame(x,y,w,d,c):
	band(x-2,y-2,w+4,d+4,INK)
	band(x-1,y-1,w+2,d+2,c)
	band(x,y,w,d,DARK)

func meter(x,y,w,hgt,f,c):
	frame(x,y,w,hgt,GOLD)
	if f>0.01:
		band(x+2,y+2,6+(w-10)*f,hgt-4,c,5)
		band(x+6,y+2,(w-11)*f,2,c.lightened(0.4),1)

func courier():
	var x = 409 if side else 14
	meter(x+19,19,176,15,Yard.health,RED)
	meter(x+18,39,136,10,h.wind,AQUA)
	for j in 4:
		draw_line(Vector2(x+56+j*34,20),Vector2(x+51+j*34,33),Color("17172988"),1.5)
	var p = Vector2(x+18,34)
	lozenge(p,25,INK)
	lozenge(p,22,GOLD)
	lozenge(p,20,INK)
	var v = Color("ff7187")
	draw_circle(p+Vector2(0,3),8,v)
	draw_rect(Rect2(p-Vector2(4,10),Vector2(8,11)),IVORY)
	draw_rect(Rect2(p-Vector2(6,12),Vector2(12,4)),GOLD)
	draw_circle(p+Vector2(-3,1),2.1,IVORY)
	label(face,str(g.flask),p+Vector2(10,18),19)
	label(face,h.arm[0]+(" +"+str(g.level) if g.level else ""),Vector2(x+46,69),17)
	for j in maxi(0,g.retries):
		lozenge(Vector2(x+135+j*16,63),8.2,INK)
		lozenge(Vector2(x+135+j*16,63),5.2,GOLD)
	if h.reload>0:
		band(x+44,74,61*(1-h.reload/2.25),3,BLUE,2)

const BLUE = Color("7dcfff")
func _draw():
	if not title or not is_instance_valid(b): return
	if h.impact>0:
		for i in 6: draw_rect(Rect2(i*5,i*5,640-i*10,480-i*10),Color(1,0.02,0.1,h.impact*(0.5-i*0.078)),false,6)
	var fighting = g.mode in ["fight","dead"] and b.hp>0
	courier()
	var x = 16 if side else 624
	var align = 0 if side else 1
	var stamp = "%d / %d" % [mini(g.stage+1,g.course.size()),g.course.size()]
	var main = ["Restart the sun","Bring back dawn","Wake the sun","Restore daylight"][kind]
	label(face,main.to_upper()+"   "+stamp,Vector2(x,29),17,accent,align)
	var goal = ""
	if fighting:
		goal = b.data[7]
		if b.kind==B.GIANT and b.knots==0: goal="Strike while it kneels"
		if b.kind==B.TOWER and b.can_hit(): goal="Strike the high bell"
		if b.kind==B.LENS and b.open>0: goal="Hit the broken engine"
		if b.kind in [B.TWINS,B.PUPPET,B.JELLY] and not b.has_helper(): goal="Beat "+b.data[0]
		if g.stage==0 and g.local_time<3.9: goal="Remember the "+B.SIGNS[g.seal]+" seal"
		if b.swallowed: goal="A   Leap out!"
		if Yard.health<0.42 and not b.swallowed and g.flask>0: goal="Y   Drink from the flask"
		if g.layout.type in [1,3]:
			placard(b.data[0],goal,x,align)
		else:
			label(title,goal,Vector2(x,56),23,IVORY,align,343)
			label(small,place+"    /    "+h.body[0],Vector2(x,77),16,accent,align)
			boss_bar(b.data[0],446)
	else:
		label(title,place,Vector2(x,58),24,IVORY,align)
		match g.mode:
			"cog": goal = ["Take the sun cog","Collect the gear","Recover the cog","Claim the gear"][kind]
			"choose": goal = ["X   Anvil or flask","X   Forge steel or fill flask","X   More power or one sip","X   Temper weapon  /  Pour a sip"][kind]
			"work": goal = "Tempering" if g.workshop==0 else "Filling flask"
			"place": goal = ["X   Fit the cog in the wheel","X   Turn the wheel","X   Set the gear","X   Wind the sun wheel"][kind]
			"home": goal = "X   Fit the heart in the first seal"
			"travel": goal = "Turning the wheel"
		if goal:
			frame(136,424,368,39,accent)
			label(title,goal,Vector2(320,452),23,IVORY,0.5,335)
		if g.mode=="choose":
			for i in 2:
				site(g.sites[i],["Power +1","Sip +1"][i],[GOLD,AQUA][i])
		if g.mode=="home":
			for i in 3:
				if i not in g.spent: site(g.sockets[i],B.SIGNS[i],IVORY)
	if g.mode=="finish" or g.mode=="dead":
		frame(97,193,446,90,accent)
		label(title,"DAWN TURNS AGAIN" if g.mode=="finish" else ("THE SKY GOES DARK" if g.retries<0 else "RISE AGAIN"),Vector2(320,240),34,accent,0.5,400)
		label(face,str(g.course.size())+" keepers fallen" if g.mode=="finish" else ("%d returns left" % maxi(0,g.retries)),Vector2(320,267),19,IVORY,0.5)
	elif g.message_time>0:
		label(title,g.notice,Vector2(320,124),26,GOLD,0.5)
	if g.mode=="travel":
		draw_rect(Rect2(0,0,640,480),Color(1,0.9,0.6,clampf(1-g.delay*2.5,0,1)))

func site(p,word,c):
	if Yard.feel.get("bare",false) or camera.is_position_behind(p): return
	var at = camera.unproject_position(p+Vector3.UP*2.2)
	if at.y>84 and at.y<408 and at.x>42 and at.x<598:
		label(face,word,at,18,c,0.5)

func placard(word,goal,x,align):
	label(title,word,Vector2(x,56),25,IVORY,align,322)
	bar(x-align*272,66,272)
	var span = clampf(title.get_string_size(goal,HORIZONTAL_ALIGNMENT_LEFT,-1,22).x+42,212,402)
	band(320-span*0.5,423,span,40,Color("0c1225da"),13)
	for a in [-1,1]:
		lozenge(Vector2(320+a*span*0.5,443),6.2,INK)
		lozenge(Vector2(320+a*span*0.5,443),4,accent)
	label(title,goal,Vector2(320,452),22,IVORY,0.5,span-25)

func boss_bar(word,y):
	label(title,word,Vector2(320,y-7),25,IVORY,0.5)
	bar(131,y,378)

func bar(x,y,w):
	meter(x,y,w,13,b.hp/b.maximum,Color("fd6259") if b.phase==1 else Color("ff9940"))
	for i in b.phases-1:
		var p = Vector2(x+w*(i+1)/float(b.phases),y+6)
		lozenge(p,7,INK)
		lozenge(p,4.2,GOLD)
	for j in [x-5,x+w+5]:
		lozenge(Vector2(j,y+6),10,INK)
		lozenge(Vector2(j,y+6),7,GOLD)
		lozenge(Vector2(j,y+6),4,RED)
	if b.has_helper():
		meter(x+w*0.25,y+17,w*0.5,8,b.other_hp/b.other_max,Color("c590ff"))

