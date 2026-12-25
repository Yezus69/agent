extends Node2D

const Book=preload("res://play/ring_of_beasts/book.gd")
const INK=Color("14162f")
const DARK=Color("25253e")
const GOLD=Color("ffcb58")
const LIGHT=Color("fff3cd")
const COOL=Color("46efd8")
const RED=Color("ff5060")
const WHITE=Color("fffdf1")
var g
var blood:=0.
var numbers:=[]
var bold:Font
var text:Font
var hp:=1.
var h
var cam
var placed:=[]

func _ready():
	h=g.hero
	cam=g.cam
	bold=Lib.font("fonts/lilitaone-regular")
	text=Lib.font("fonts/anton-regular")

func number(at:Vector3,amount:String,heavy:bool):
	numbers.append([at,amount,heavy,.61])

func update_game(dt):
	blood-=dt
	hp=move_toward(hp,Yard.health,dt*.41) if hp>Yard.health else Yard.health
	for row in numbers: row[3]-=dt
	while numbers and numbers[0][3]<=0.: numbers.pop_front()
	queue_redraw()

func label(s:String,x:float,y:float,sz:int=18,c:=WHITE,center:=true,out:=3,face:Font=null):
	if not face: face=bold
	var p:=Vector2(roundf(x-face.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x*.5 if center else x),roundf(y))
	if out>0: draw_string_outline(face,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,out,INK)
	draw_string(face,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,c)

func lozenge(at:Vector2,w:float,h_:float,c:Color):
	draw_set_transform_matrix(Transform2D(Vector2(w,h_),Vector2(-w,h_),at))
	draw_rect(Rect2(-.5,-.5,1.,1.),c)
	draw_set_transform_matrix(Transform2D.IDENTITY)

func tag(x:float,y:float,w:float,height:float,c:Color,k:=7.):
	draw_set_transform_matrix(Transform2D(Vector2.RIGHT,Vector2(-k/height,1.),Vector2(x,y)))
	draw_rect(Rect2(0,0,w,height),c)
	draw_set_transform_matrix(Transform2D.IDENTITY)

func box(x:float,y:float,w:float,height:float,c:Color):
	draw_rect(Rect2(x,y,w,height),c)

func meter(x:float,y:float,w:float,height:float,ratio:float,c:Color,prev:=0.,slant:=5.):
	tag(x-3.,y-3.,w+6.,height+6.,INK,slant)
	tag(x,y,w,height,Color("57374c"),slant)
	if prev>ratio: tag(x,y,w*prev,height,GOLD,slant)
	if ratio>.001:
		tag(x,y,w*ratio,height,c,slant)
		tag(x,y,w*ratio,2.,c.lightened(.49),slant*.23)

func crest(p:Vector2,r:float):
	draw_circle(p,r+3.,INK)
	draw_circle(p,r,GOLD)
	draw_circle(p,r-2.,DARK)
	for i in 12:
		var v:=Vector2.from_angle(i*TAU/12.)
		var s:=v.orthogonal()
		draw_set_transform_matrix(Transform2D(v,s,p))
		draw_rect(Rect2(.51*r,-1.13,r*(.39 if i%3==0 else .21),2.26),GOLD)
	draw_set_transform_matrix(Transform2D.IDENTITY)
	draw_circle(p,r*.43,GOLD)
	draw_circle(p,r*.33,Color("d84a3d"))
	lozenge(p,r*.17,r*.31,LIGHT)

func status():
	tag(34,14,193,21,INK)
	meter(48,18,174,13,Yard.health,RED,hp)
	meter(53,39,137,7,h.wind*.01,COOL if h.wind>=20. else GOLD)
	for i in range(1,5): draw_line(Vector2(48+i*34.8,18),Vector2(43+i*34.8,31),Color(INK,.48),1.)
	crest(Vector2(35,32),22.)
	for i in 4:
		lozenge(Vector2(20+14*i,67),8.,9.,INK)
		lozenge(Vector2(20+14*i,67),5.,6.,GOLD if i<g.restarts else Color("57374c"))
	if g.carried: label("SEAL",103,73,15,GOLD)
	tag(508,13,124,38,INK,10.)
	tag(509,48,113,3,GOLD,2.)
	label("BOUT",536,38,17,GOLD,true,0)
	label("%02d" % [g.bout+1],581,43,30,WHITE,true,0,text)
	label("/10",610,39,16,LIGHT,true,0)
	var loc:String=Book.COURTS[g.stage.court]
	label(loc.to_upper(),565,69,16,LIGHT)
	tag(19,430,112,35,INK,9.)
	tag(18,430,5,35,GOLD,9.)
	label(h.arm.to_upper(),28,453,19,WHITE,false,0)
	tag(133,430,61,35,DARK,9.)
	var v:=Vector2(143,451)
	draw_line(v+Vector2(-3,5),v+Vector2(8,-7),GOLD,3.,true)
	draw_line(v+Vector2(-4,-4),v+Vector2(5,4),GOLD,3.,true)
	draw_line(v+Vector2(2,-2),v+Vector2(12,-13),WHITE,5.,true)
	draw_line(v+Vector2(9,-10),v+Vector2(15,-17),WHITE,2.,true)
	label(str(h.shots),172,454,21,WHITE,true,0)
	for i in g.perks.size():
		if not g.perks[i]: continue
		var p=Vector2(23+i*23,414)
		lozenge(p,12,12,INK)
		label(Book.BOONS[i][0],p.x,p.y+5,15,GOLD,true,0)

func point(p:Vector3) -> Vector2:
	return cam.unproject_position(p)

func offscreen(p:Vector3,color:Color):
	if Yard.feel.get("bare",false): return
	var v:Vector3=cam.global_basis.inverse()*(p-cam.position)
	var dir:=Vector2(v.x,maxf(-.37,v.z*.39)).normalized()
	var a:=Vector2(320,236)+dir*minf(296./maxf(.01,absf(dir.x)),181./maxf(.01,absf(dir.y)))
	var w:=dir.orthogonal()
	draw_circle(a,12.,INK)
	draw_colored_polygon(PackedVector2Array([a+dir*10.,a-dir*6.+w*7.,a-dir*6.-w*7.]),color)

func reserve(p:Vector2,w:float,high:float) -> Vector2:
	var at:=Vector2(clampf(p.x,w*.5+6.,634.-w*.5),clampf(p.y,116. if high>40 else 105.,397.))
	for j in 7:
		var rect:=Rect2(at.x-w*.5,at.y-high+7.,w,high)
		var free:=true
		for r in placed:
			if rect.intersects(r):
				free=false
				break
		if free:
			placed.append(rect)
			break
		at.y+=high*(j+1)*(-1 if j%2==0 else 1)
		if at.y<93 or at.y>406: at.y=clampf(at.y,93,406)
	return at

func foe(e):
	var center:Vector3=e.position+Vector3.UP*e.tall*.46
	var visible_:bool=cam.is_position_in_frustum(center)
	var wind:bool=e.mode=="tell"
	var i:String=Book.HINTS.get(e.armour,"")
	var name_:String=e.title
	var red:bool=e.move in ["wave","bomb","rain","erupt","burst","leap"]
	var hue:Color=RED if red else GOLD
	if e.move=="heal": hue=COOL
	if not visible_: offscreen(center,hue if wind else RED)
	if e.giant:
		tag(216,421,405,48,Color(INK,.94),12.)
		meter(228,450,372,11,e.hp/e.maxhp,RED)
		for j in [1,2]: box(227+j*124,448,3,15,INK)
		label(e.title.to_upper(),228,442,18,LIGHT,false,0)
		label("PHASE %d" % [e.phase+1],551,442,16,GOLD,true,0)
		if wind: label(Book.TELLS[e.move].to_upper(),320,101,24,hue)
	elif visible_ and e.mode!="under":
		var pos:=point(e.position+Vector3.UP*(e.tall+.19))
		
		var width:=69. if h.lock!=e else 85.
		if not wind and i and e.mode!="dizzy": name_=i
		if wind: name_=Book.TELLS[e.move]
		if (e.mode=="rest" and e.armour=="rest") or e.mode=="dizzy": name_="OPEN"
		var w:=maxf(width+8.,bold.get_string_size(name_,HORIZONTAL_ALIGNMENT_LEFT,-1,17).x+12.)
		var p:=reserve(pos,w,37.)
		var y:=p.y
		if pos.distance_to(p)>24.:
			draw_line(p,pos,Color(INK,.78),2.,true)
		tag(p.x-w*.5+3.,y-23.,w,23.,Color(INK,.7),4.)
		label(name_,p.x,y-6,17,hue if wind else COOL if name_=="OPEN" else WHITE)
		meter(p.x-width*.5+2,y,width,5,e.hp/e.maxhp,RED,0.,2.)
		if wind: box(p.x-width*.5,y+7,width*e.tilt(),3,hue)
	if e==h.lock and visible_:
		var p:=point(center)
		draw_arc(p,16,0.,TAU,32,INK,4.,true)
		draw_arc(p,16,0.,TAU,32,LIGHT,2.,true)
		lozenge(p,4.,6.,GOLD)

func prompt():
	var state:String=g.state
	if state=="fight":
		if h.block: label("GUARD",320,398,17,COOL)
		if g.bomb_near(): label("X   RETURN BOMB",320,384,22,GOLD)
		if g.bout==0 and g.clock<6.:
			tag(434,407,197,59,Color(INK,.68),12.)
			label("Win ten bouts",526,430,20,GOLD)
			label("B   Strike     ZR   Heavy",523,454,17,WHITE)
		elif not g.foes[0].giant:
			var hints=["R   Roll    ZL   Guard","A + B   Jump attack","Y   Knife    L   Lock","Rest to refill breath","Jump the red wave"]
			tag(435,433,196,30,Color(INK,.7))
			label(hints[g.bout%5],529,454,17,LIGHT)
	elif state in ["gate","seal","gifts"]:
		var target:Vector3=g.gate.position
		var line:="Return to the sun gate"
		if state=="seal":
			target=g.seal.position
			line="Take the sun seal"
		if state=="gifts":
			line="Walk to one gift"
			target=g.choices[1].position
			for i in 3:
				var p:Vector3=g.choices[i].position+Vector3.UP*2.22
				if cam.is_position_in_frustum(p):
					var at:=reserve(point(p),148.,51.)
					var id:int=g.stage.gifts[i]
					draw_line(at,point(p-Vector3.UP*.33),GOLD,2.)
					tag(at.x-68,at.y-42,143,44,Color(INK,.9))
					label(Book.BOONS[id],at.x,at.y-23,20,GOLD)
					label(Book.GIFTS[id],at.x,at.y-5,15)
		if state=="gate":
			var next=Book.CAST[g.stages[g.bout+1].pack[0]]
			var hint=Book.HINTS.get(next[9],Book.TELLS[next[6][0]])
			tag(398,423,235,49,Color(INK,.9),11.)
			label("NEXT    "+next[1].to_upper(),510,443,18,GOLD)
			label(hint,506,463,17,LIGHT)
			if target.distance_to(h.position)<1.85: line="X    Fit the sun seal" if g.bout==8 else "X    Enter"
		if not cam.is_position_in_frustum(target): offscreen(target,COOL)
		var w:float=bold.get_string_size(line,HORIZONTAL_ALIGNMENT_LEFT,-1,21).x+33.
		tag(324-w*.5,384,w,33,Color(INK,.88))
		label(line,320,408,21,LIGHT)
	if g.remain>0. and g.clock>1.78 and state not in ["gifts","dead","travel","won"] and g.message!="Bout won":
		label(g.message,320,112 if state!="fight" else 64,18,GOLD)
	if state=="won":
		tag(106,361,450,87,Color(INK,.96),20.)
		tag(106,358,450,4,GOLD,1.)
		label("CROWN OF THE FAIR",320,405,37,GOLD)
		label("10 bouts   /   %s   /   %d returns left" % [h.arm,g.restarts],320,432,19)
		return
	if state=="dead":
		box(0,161,640,127,Color(INK,.9))
		box(0,161,640,3,GOLD)
		box(0,285,640,3,GOLD)
		label("FALLEN" if g.restarts>=0 else "THE FAIR IS OVER",320,215,38,GOLD)
		label(g.why,320,246,21)
		if g.restarts>=0: label("%d returns left" % g.restarts,320,271,17,GOLD)
	if state=="travel":
		var a:=clampf(1.-g.waiting/.59,0.,1.)
		var title:String=Book.COURTS[g.stages[g.bout+1].court]
		box(0,0,640,480,Color(INK,.78*a))
		tag(194-229*a,202,276+458*a,76,Color(INK,.94),24.)
		crest(Vector2(320,194),21.)
		label(title.to_upper(),320,253,32,GOLD)

func _draw():
	if blood>0.:
		for i in 9:
			var w:=i*3.
			draw_rect(Rect2(w,w,640.-2*w,480.-2*w),Color(RED,blood*(1.-i*.11)),false,4.)
	placed.clear()
	for e in g.foes: foe(e)
	for entry in numbers:
		if not cam.is_position_in_frustum(entry[0]): continue
		var p:=point(entry[0])
		label(entry[1],p.x+42.,p.y-54.+entry[3]*90.,25 if entry[2] else 21,GOLD if entry[2] else WHITE)
	if g.state!="won": status()
	prompt()
