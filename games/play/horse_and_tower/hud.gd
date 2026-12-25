extends Control

const INK = Color("16232b")
const BLACK = Color("0b1720e4")
const GOLD = Color("ffcb65")
const CREAM = Color("ffefcc")
const HEALTH = Color("ee5537")
const MINT = Color("70dbca")
var g
var letters=Lib.font("fonts/oswald-variable")
var gothic=Lib.font("fonts/pirataone-regular")
var heading=Lib.font("fonts/uncialantiqua-regular")

func label(s,x,y,pt=18,c=CREAM,align=0,font=letters,outline=true):
	var pos=Vector2(x,y)
	if align: pos.x-=roundf(font.get_string_size(s,0,-1,pt).x*(.5 if align==1 else 1.0))
	if outline: draw_string_outline(font,pos,s,0,-1,pt,5,Color("0a111bde"))
	draw_string(font,pos,s,0,-1,pt,c)

func rect(x,y,w,h,c): draw_rect(Rect2(x,y,w,h),c)
func stroke(a,b,c,w=1.5): draw_line(a,b,c,w,true)
func kite(p,w,h,c):
	draw_colored_polygon(PackedVector2Array([p+Vector2(0,h),p+Vector2(w,0),p-Vector2(0,h),p-Vector2(w,0)]),c)

func bar(x,y,w,h,f,c):
	draw_colored_polygon(PackedVector2Array([Vector2(x,y-2),Vector2(x+w+7,y-2),Vector2(x+w,y+h+2),Vector2(x-7,y+h+2)]),BLACK)
	var z=x+maxf(0,w*f)
	draw_colored_polygon(PackedVector2Array([Vector2(x,y),Vector2(z+4,y),Vector2(z,y+h),Vector2(x-4,y+h)]),c)
	stroke(Vector2(x,y),Vector2(z+3,y),c.lightened(.5),1.0)

func beacon(p,c,lit):
	draw_colored_polygon(PackedVector2Array([p+Vector2(-9,0),p+Vector2(9,0),p+Vector2(6,5),p+Vector2(-6,5)]),c)
	stroke(p+Vector2(0,5),p+Vector2(0,10),c,3)
	stroke(p+Vector2(-6,10),p+Vector2(6,10),c,2)
	if lit:
		kite(p+Vector2(0,-8),5,8,HEALTH)
		kite(p+Vector2(1,-5),2.5,4,GOLD)
	else: stroke(p+Vector2(-5,-3),p+Vector2(5,-3),c,1)

func _draw():
	if not g: return
	if g.map and not Yard.ended:
		chart()
		return
	if g.flash>0:
		draw_rect(Rect2(0,0,640,480),Color(.9,.13,.06,g.flash*1.35),false,22)
	var p=Vector2(35,34)
	kite(p,23,26,BLACK)
	kite(p,19,21,GOLD)
	kite(p,17,19,INK)
	kite(p,8,12,HEALTH)
	kite(p,4,8,GOLD)
	bar(55,21,124,10,Yard.health,HEALTH)
	bar(55,38,104,7,g.breath,MINT if not g.winded else GOLD)
	if g.fear>.08: bar(54,51,81,4,g.fear,Color("ffaa37"))
	if g.drink: label("Drinking",36,79,17)
	draw_colored_polygon(PackedVector2Array([Vector2(461,11),Vector2(630,11),Vector2(617,50),Vector2(474,50)]),BLACK)
	for i in g.land.towers.size():
		var tw=g.land.towers[i]
		beacon(Vector2(495+i*21+(4-g.land.towers.size())*8,33),GOLD if tw==g.t or tw.lit else Color("aebac0"),tw.lit)
	var secs=ceili(maxf(0,g.limit-g.time))
	label("%d:%02d"%[secs/60,secs%60],610,38,22,GOLD if secs>60 else HEALTH,2)
	stroke(Vector2(474,49),Vector2(616,49),Color("927039"),2)
	stroke(Vector2(474,49),Vector2(474+142*g.time/g.limit,49),HEALTH,3)
	label(g.player_goal,320,40,28,CREAM,1,gothic)
	if g.note_time>0:
		label(g.last_note,320,84,21,GOLD,1)
	elif g.time<6:
		label("Light every watch before the drums reach Aer",320,80,18,GOLD,1)
	if g.step_name=="road" and g.zone in ["scree","ford","bog","bridge"]:
		label({"ford":"Rill Ford","bridge":"Harp Bridge","bog":"The Mires","scree":"Slate Pass"}[g.zone],18,411,23,CREAM,0,gothic)
	if g.ride and g.step_name=="road" and g.delay<=0:
		if g.guest: label("Courier",32,76,17,GOLD)
		elif g.wick: label("Storm wick",32,76,17,GOLD)
		elif g.fear>.48: label("Spooked",32,76,17,GOLD)
		elif g.winded: label("Winded",32,76,17,GOLD)
	if g.fights.arrows>0 and g.step_name in ["road","duel"]:
		for i in 5:
			var shaft=Vector2(538+18*i,395)
			var c=CREAM if i<5-g.fights.arrows else Color("16232b99")
			stroke(shaft,shaft+Vector2(-7,16),BLACK,4)
			stroke(shaft,shaft+Vector2(-7,16),c,2)
			kite(shaft,3,4,c)
		if g.fights.recover>0: label("Refill",619,383,17,GOLD,2)
	if g.near_toll(): label(str(g.silver)+" silver",588,90,19,GOLD,2)
	if Input.is_action_pressed("zl") and g.ride:
		draw_arc(Vector2(320,240),11,0,TAU,24,Color(1.,.92,.77,.8),1.5,true)
		draw_circle(Vector2(320,240),2,GOLD)
	if g.hint:
		var wide=letters.get_string_size(g.hint,0,-1,19).x*.5+24
		draw_colored_polygon(PackedVector2Array([Vector2(320-wide,425),Vector2(325+wide,425),Vector2(320+wide,461),Vector2(315-wide,461)]),BLACK)
		kite(Vector2(320-wide+7,443),3,6,GOLD)
		kite(Vector2(320+wide-7,443),3,6,GOLD)
		label(g.hint,320,451,19,CREAM,1)
	if g.step_name=="duel":
		bar(205,53,225,8,clampf(float(g.captain.hp)/g.captain.life,0,1),HEALTH)
		if g.captain.state=="wind":
			label({"bow":"VOLLEY   /   Guard up","slash":"CUT","charge":"CHARGE   /   Guard up"}[g.captain.kind],320,119,24,GOLD,1)
	if g.dead>0 or Yard.ended:
		rect(0,176,640,122,BLACK)
		label(("Aer stands" if Yard.ended==2 else "The gates fall") if Yard.ended else "Fallen",320,245,49,GOLD,1,heading)
		label(("The watches burn together" if Yard.ended==2 else "The drums reached the bridge") if Yard.ended else "Ride again from shelter",320,274,18,CREAM,1)

func paper(p):
	return Vector2(320+p.x*1.54,248+p.z*1.33)

func chart():
	var l=g.land
	rect(0,0,640,480,Color("131a1ec5"))
	rect(29,23,586,442,Color("36201d"))
	rect(25,19,586,442,Color("edce91"))
	draw_rect(Rect2(33,27,570,426),Color("8f5a38"),false,2)
	for j in 24: rect(35,38+j*17,565,1,Color("9c622014"))
	for i in range(1,4): rect(25+i*146,30,3,416,Color("6e4d3019"))
	for x in [l.gorge,l.river]:
		var p=paper(Vector3(x,0,0))
		rect(p.x-9,46,18,390,Color("5896a8") if x==l.river else Color("866345"))
		rect(p.x-6,46,2,390,Color("fff7b473"))
	for j in range(0,l.shrubs.size(),6):
		var t=l.shrubs[j]
		if t[0]<2: continue
		var p=paper(t[1])
		if p.y<95 or p.y>401 or p.x<59 or p.x>584: continue
		ink_tree(p,4+.32*t[2])
	for bog in l.bogs:
		var a=paper(bog)
		for j in 4:
			var x=cos(j*8.)*6.
			stroke(a+Vector2(x-7,j*3),a+Vector2(x+8,j*3),Color("618178bf"),1.)
	for camp in l.camps:
		var p=paper(camp)
		for j in [-1,1]: stroke(p+Vector2(-4,4*j),p+Vector2(4,-4*j),Color("89321b"),2.)
	var fort=paper(Vector3(0,0,-146))
	stroke(fort,fort+Vector2(155*l.sign_x,0),Color("996747"),3.)
	rect(fort.x-10,fort.y-8,20,12,INK)
	for j in [-1,1]: rect(fort.x+9*j-3,fort.y-13,6,17,INK)
	var army=fort+Vector2(l.sign_x*lerpf(155,12,g.time/g.limit),0)
	kite(army,6,8,HEALTH)
	stroke(army+Vector2(0,9),army-Vector2(0,9),Color("964133"))
	for k in 28:
		var p=Vector2(243+k*5.4,142+sin(k*12)*8)
		if abs(p.x-paper(l.ridge).x)<12: continue
		stroke(p+Vector2(-7,4),p-Vector2(0,6),Color("9d7246"))
		stroke(p+Vector2(7,4),p-Vector2(0,6),Color("9d7246"))
	for e in l.roads:
		var a=paper(Vector3(e[0].x,0,e[0].y))
		var b=paper(Vector3(e[1].x,0,e[1].y))
		stroke(a,b,Color("805434"),3)
		stroke(a,b,Color("ffdf98"),1)
	for i in l.towers.size():
		var t=l.towers[i]
		var p=paper(t.foot)
		if i==g.marked or t==g.t: draw_arc(p,18,.28,6.5,24,Color("bd3b1a"),2,true)
		beacon(p,INK,t.lit)
		label(t.title,p.x,p.y+32,21,INK,1,gothic,false)
	for v in [[l.toll,"Toll"],[Vector3(l.river,0,l.ford),"Ford"],[l.farm,"Mill"]]:
		var p=paper(v[0])
		label(v[1],p.x,p.y-10,18,INK,1,letters,false)
	var at=paper(g.body.position)
	draw_circle(at,7,INK)
	draw_circle(at,5,Color("ef481a"))
	if not g.ride: kite(paper(g.mare.position),4,6,Color.WHITE)
	label("A E R",53,76,27,INK,0,heading,false)
	label("X    Raiders",55,102,16,Color("863725"),0,letters,false)
	label("N",567,71,23,INK,1,heading,false)
	rect(209,415,222,33,Color("edce91"))
	label(g.player_goal,320,439,21,INK,1,heading,false)


func ink_tree(p,h):
	var col=Color("4363449c")
	stroke(p,p-Vector2(0,h),col,1.3)
	for d in [-1,1]:
		stroke(p+Vector2(d*h*.45,-2),p-Vector2(0,h),col,1.)
		stroke(p+Vector2(d*h*.33,-5),p-Vector2(0,h+2),col,1.)
