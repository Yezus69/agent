extends Control
const M=preload("res://play/grand_workshop/model.gd")
const INK=Color("162534")
const BLACK=Color("0c1827db")
const SEA=Color("295a68")
const BLUE=Color("2b5770")
const PAPER=Color("ffeec8")
const GOLD=Color("ffcb62")
const MINT=Color("64efc4")
const RED=Color("ff5a40")
const WHITE=Color("fffbee")
var title
var pen
var mono
var g
var boxes={}

func setup(game):
	g=game
	title=Lib.font("lilitaone")
	pen=Lib.font("patrickhand")
	mono=Lib.font("oswald")
	size=Vector2(640,480)
	mouse_filter=Control.MOUSE_FILTER_IGNORE

func box(x,y,w,h,c,r=5,line=Color.TRANSPARENT):
	var k=[c,r,line]
	if not boxes.has(k):
		var s=StyleBoxFlat.new()
		s.bg_color=c
		s.set_corner_radius_all(r)
		if line.a>0:
			s.set_border_width_all(2)
			s.border_color=line
		boxes[k]=s
	draw_style_box(boxes[k],Rect2(x,y,w,h))

func text(str_,x,y,sz,c=WHITE,center=false,w=0,font=null):
	if not font:font=title
	var string=str(str_)
	var a=font.get_string_size(string,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x
	if w>0 and a>w:
		sz=floori(sz*w/a)
		a=font.get_string_size(string,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x
	draw_string(font,Vector2(round(x-a*.5 if center else x),y),string,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,c)

func poly(shape,p,c):
	var points=PackedVector2Array()
	for a in shape: points.append(p+Vector2(a.x,-a.y))
	draw_colored_polygon(points,c)

func icon(k,p,r,c):
	match k:
		0:
			draw_circle(p,r,c,true,-1,true)
			draw_circle(p,r*.7,PAPER)
			for i in 3: draw_line(p+Vector2(-r*.85,(i-1)*.63*r),p+Vector2(r*.85,(i-1)*.63*r),c,3)
		1:
			for i in 4: draw_arc(p+Vector2(0,(i-1.5)*r*.4),r*.65,-PI*.5,1.27*PI,16,c,3,true)
		2:
			poly(M.gear(r*1.19,9),p,c)
			draw_circle(p,r*.45,PAPER)
		3,4:
			var s=-1. if k==3 else 1.
			for i in 3:
				draw_line(p+Vector2(s*-r*.88,.3*r),p+Vector2(s*r*(1.4-i*.39),r*(-.83+i*.63)),c,r*.33,true)
		5,8:
			for s in [-1,1]:
				draw_circle(p+Vector2(.57*s*r,0),.7*r,c,true,-1,true)
				draw_circle(p+Vector2(.57*s*r,0),.43*r,PAPER)
				draw_circle(p+Vector2(.57*s*r,0),.24*r,c)
			poly(M.shape("diamond",.37*r),p+Vector2(0,.42*r),c)
		6: poly(M.star(r*1.1,.59),p,c)
		7:
			draw_line(p+Vector2(0,-r),p+Vector2(0,r),c,r*1.13)
			for s in [-1,1]:draw_line(p+Vector2(-.68*r,.81*r*s),p+Vector2(.68*r,.81*r*s),c,5)

func plan():
	draw_rect(Rect2(0,0,640,480),Color("0715219e"))
	box(43,28,555,431,INK,12)
	box(40,21,554,431,PAPER,12,Color("dbac61"))
	for i in 20:draw_line(Vector2(52,51+19*i),Vector2(583,51+19*i),Color("88674520"),1)
	draw_line(Vector2(70,24),Vector2(70,449),Color("d5785b87"),1)
	for y in [70,190,310,410]:
		draw_circle(Vector2(56,y),6,INK)
		box(32,y-4,27,7,GOLD)
	text("BELLWIND   /   FLIGHT PATTERN",84,51,16,SEA,false,310,mono)
	text(g.PETS[g.pet],83,91,39,INK)
	text(g.JOBS[g.pet],84,119,23,SEA,false,435,pen)
	var p=Vector2(510,72)
	for k in [3,4]:icon(k,p+Vector2(-33 if k==3 else 33,7),15,BLUE)
	icon(0,p+Vector2(0,16),17,BLUE)
	icon(5,p,24,INK)
	icon(6,p-Vector2(0,20),12,RED)
	for i in 8:
		var x=80+i%4*125
		var y=134+i/4*100
		var done=g.fitted[i]>=0 if i<7 else g.fuse_done
		box(x,y,117,92,Color("e3d4aa") if done else Color("fff6dc"),5,SEA if i!=g.goal() else RED)
		icon(i,Vector2(x+31,y+32),18,SEA)
		text("%02d"%g.pattern[i],x+81,y+48,39,INK,true)
		text(g.NAMES[i],x+58,y+77,17,BLUE,true,106)
		if done:
			draw_line(Vector2(x+71,y+33),Vector2(x+85,y+51),Color("499752"),6,true)
			draw_line(Vector2(x+85,y+51),Vector2(x+110,y+10),Color("499752"),6,true)
	text("Cut   %d cm"%g.measure,87,366,24,INK)
	draw_circle(Vector2(307,356),14,Color(g.COLORS[g.dye]))
	text(g.DYES[g.dye]+" enamel",332,365,24,INK)
	text("Keel   >   Drive pair   >   Wings   >   Head   >   Paint   >   Test",85,398,21,BLUE,false,487,pen)
	box(192,414,250,48,INK,21,GOLD)
	text("Release Y" if g.peek else "X    Fold pattern",318,445,23,GOLD,true)

func goal_text():
	if not g.contract: return "Read the bench order"
	if g.outage and g.mode!="cat": return "Replace the fuse" if g.in_hand<28 else "Restore the breaker"
	if g.repair>=0 and g.fitted[g.repair]>=0:return "Pull faulty "+g.NAMES[g.repair]
	if g.mode=="cat":return "Power failure"
	if g.mode=="test":return "Flight trial"
	if g.mode=="paint":return "Enamel the shell"
	if g.in_hand==32:return "Wind up at the bench"
	if g.in_hand>=0:
		if not g.acceptable(g.in_hand/4):return "Return wrong stock"
		if g.in_hand<4 and not g.prepared:return "Cut keel at saw"
		return "Fit "+g.NAMES[g.in_hand/4]
	if g.goal()==8: return "Find the dropped key" if g.painted else "Paint at the bench"
	return "Find "+g.NAMES[g.goal()]

func directions():
	if Yard.feel.get("bare",false):return
	var n=g.target(g.goal())
	if g.near(n) and g.aim==n:return
	var pt=g.cam.to_local(g.at(n))
	var off=atan2(pt.x,-pt.z)
	if absf(off)<.39:return
	var s=1 if off>0 else -1
	var p=Vector2(320+296*s,223)
	draw_circle(p,16,BLACK)
	for j in [-1,1]: draw_line(p+Vector2(-3*s,j*8),p+Vector2(5*s,0),GOLD,4,true)

func hud():
	box(12,12,218,65,BLACK,12)
	box(22,21,5,38,GOLD,2)
	text("Build "+g.PETS[g.pet],35,36,19,GOLD,false,184)
	text(goal_text(),35,58,20,WHITE,false,184)
	for i in 7:box(23+i*28,66,25,4,MINT if g.fitted[i]>=0 else Color("748084"),2)
	box(500,12,128,64,BLACK,12)
	var t=maxi(0,ceili(g.time_left))
	draw_arc(Vector2(521,34),11,0,TAU,24,GOLD,2,true)
	draw_line(Vector2(521,26),Vector2(521,34),GOLD,2)
	draw_line(Vector2(521,34),Vector2(527,38),GOLD,2)
	text("%d:%02d"%[t/60,t%60],573,43,27,RED if t<60 else WHITE,true)
	poly(M.heart(9.),Vector2(522,61),RED)
	box(538,55,79,10,INK)
	if Yard.health>0.:box(538,55,79*Yard.health,10,RED)
	if g.mode not in ["walk","test","drawer","cat"]:
		box(259,13,122,32,BLACK,12)
		text("Y   Pattern",320,36,18,PAPER,true)
	if g.mode=="walk":
		directions()
		draw_circle(Vector2(320,240),5.5,BLACK)
		draw_circle(Vector2(320,240),3.2,MINT if g.aim else WHITE)
		if g.contract:
			box(14,433,105,33,BLACK,13)
			text("Y   Pattern",66,456,18,PAPER,true)
		if g.in_hand>=0:
			box(452,413,175,55,BLACK,10)
			text(g.NAMES[g.in_hand/4]+("  %02d"%g.grade if g.in_hand<32 else ""),539,436,20,GOLD,true)
			text("Hold B   Return" if g.in_hand<32 else "Wind at bench",539,457,17,WHITE,true)
		if g.aim:
			var label="X    "
			if g.aim==g.bench:
				if not g.contract: label+="Read order"
				elif g.repair>=0 and g.fitted[g.repair]>=0: label+="Repair"
				elif g.in_hand==32:label+="Test"
				elif g.goal()==8 and g.painted:label+="Need key"
				elif g.goal()==8:label+="Paint"
				else:label+="Assembly bench"
			elif g.aim==g.key:label+="Take key"
			elif g.aim==g.saw:label+="Saw"
			elif g.aim==g.panel:label+="Breaker"
			else: label+="Open drawer" if g.in_hand<0 else "Hands full"
			banner(label,363)
		elif g.outage:banner("A   Jump live arc",368)
		if maxf(g.glue,g.dry)>0:
			box(500,83,128,31,BLACK,11)
			text(("Glue" if g.glue>0 else "Paint")+"   %d s"%ceili(maxf(g.glue,g.dry)),563,105,18,PAPER,true)
		if g.say_for>0:banner(g.toast,111)
	if g.hurt_time>1.:draw_rect(Rect2(0,0,640,480),Color(1,.08,0,.3),false,25)

func banner(t,y):
	var w=minf(454.,title.get_string_size(t,HORIZONTAL_ALIGNMENT_LEFT,-1,21).x+42.)
	box(320-w*.5,y-26,w,39,INK,18,GOLD)
	text(t,320,y+1,21,PAPER,true,w-20)

func work():
	box(68,370,504,94,BLACK,15)
	if g.mode=="drawer":
		var x=320+(g.cursor-1.5)*136
		box(x-36,316,72,39,INK,8,GOLD)
		text("%02d"%g.racks[g.rack].line[g.cursor],x,344,26,GOLD,true)
		text(g.NAMES[g.rack]+"    /    SELECT PART",320,402,21,GOLD,true)
		text("A  Next     X  Take     Y  Plan     B  Back",320,440,23,PAPER,true)
	elif g.turning():
		text({"align":"ALIGN COLLAR","saw":"SET SAW STOP","wind":"WIND KEY"}[g.mode],176,397,19,GOLD,true)
		var unit="%d cm"%roundi(g.angle*50.) if g.mode=="saw" else "%d°"%roundi(g.angle*360)
		text(unit,321,398,22,WHITE,true)
		text("ZL   Push" if g.aligned() else "A   Turn",465,398,22,MINT if g.aligned() else GOLD,true)
		box(99,413,442,17,SEA)
		box(99+442*(g.mark-g.tolerance()),411,884*g.tolerance(),21,MINT,3)
		box(95+442*g.angle,406,8,30,WHITE,3,INK)
		text("Stick adjusts   •   Hold ZL in green",320,454,18,PAPER,true)
		if g.depth>0.:draw_arc(Vector2(320,232),41,-PI/2,g.depth*TAU-PI/2,32,MINT,6,true)
	elif g.mode=="paint" and g.depth==0.:
		text("A   Choose       "+g.DYES[g.mixing]+"       X   Apply",320,400,21,PAPER,true)
		for i in 4:
			draw_circle(Vector2(200+i*80,432),21,WHITE if i==g.mixing else INK)
			draw_circle(Vector2(200+i*80,432),16,Color(g.COLORS[i]))
	else:
		var task="SAW" if g.mode=="cut" else ("BRUSH" if g.mode=="paint" else ("PLIERS" if g.mode=="remove" else ("BREAKER" if g.job==7 else g.TOOLS[g.job])))
		text("ZL    Grip",157,400,19,WHITE,true)
		text("ZR    "+task,315,400,20,GOLD,true)
		var soft=task in ["GLUE","BRUSH"]
		text("Ease off" if g.heat>.69 else ("Flow" if soft else "Heat"),488,400,19,RED if g.heat>.69 else WHITE,true)
		for b in [[93,124,g.grip,MINT],[230,178,g.charge,GOLD],[421,123,g.heat,RED]]:
			box(b[0],411,b[1],13,SEA)
			if b[2]>.01: box(b[0],411,b[1]*b[2],13,b[3])
		if g.skip_hold>.01: text("Keep holding X to leave loose",320,449,19,RED,true)
		else:text("Brace ZL   •   Pulse ZR   •   Hold B back",320,449,19,PAPER,true)

func _draw():
	if g.page or g.peek:
		plan()
		return
	hud()
	if g.mode in ["tool","cut","paint"] and g.say_for>.0 and g.toast in ["Overflow!   Ease off ZR","Hot tool!  Ease off ZR","Click!"]:banner(g.toast,111)
	if g.mode=="cat":banner("Moth!   The winding key!",409)
	elif g.mode not in ["walk","test"]:work()
	if g.trial or Yard.ended:
		var status=["Mail away!","Light aloft!","Bells away!"][g.pet]+"   Order delivered"
		banner(status if g.trial else "Shift over",403)

