extends Control

const INK = Color("1d142a")
const HONEY = Color("ffc559")
const CREAM = Color("fff5d4")
const CORAL = Color("ff5d54")
const BLUE = Color("58e8f6")
const DUSK = Color("634052")
var g
var font
var small
var frame
var cached = -1

func setup(game):
	g = game
	font = Lib.font("fonts/lilitaone-regular")
	small = Lib.font("fonts/archivoblack-regular")
	frame = StyleBoxFlat.new()
	frame.set_corner_radius_all(10)
	frame.set_border_width_all(2)
	frame.bg_color = Color("211930f7")
	frame.border_color = Color("cf8452")
	frame.shadow_color = Color("130c23a0")
	frame.corner_detail=3
	frame.shadow_size = 3
	frame.shadow_offset = Vector2(0,2)
	mouse_filter = MOUSE_FILTER_IGNORE
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)

func _process(_dt):
	if g.cell.y==0 and not g.last() and g.heat==0 and g.mode in ["","move"] and not g.reading:
		var stamp=hash([g.returning(),g.grade,g.metal,g.cell.x==0,g.miner.position.x>=0,g.alert if g.alert_time>0 else "",g.air,g.oil,Yard.health])
		if cached==stamp: return
		cached=stamp
	else:
		cached=-1
	queue_redraw()

func label(x,y,txt,px,col=CREAM,wide=false):
	var f = small if wide else font
	var p = Vector2(roundf(x-f.get_string_size(txt,HORIZONTAL_ALIGNMENT_LEFT,-1,px).x*.5),y)
	draw_string_outline(f,p,txt,HORIZONTAL_ALIGNMENT_LEFT,-1,px,4,INK)
	draw_string(f,p,txt,HORIZONTAL_ALIGNMENT_LEFT,-1,px,col)

func plate(x,y,w,h):
	draw_style_box(frame,Rect2(x,y,w,h))

func bar(x,y,w,h,value,col):
	draw_rect(Rect2(x,y,w,h),Color("574458"))
	if value > 0:
		draw_rect(Rect2(x,y,w*value,h),col)
		draw_rect(Rect2(x,y,w*value,2),col.lightened(.45))

func gem(x,y,s,c):
	draw_colored_polygon(PackedVector2Array([Vector2(x,y-s),Vector2(x+s*.82,y-.15*s),Vector2(x,y+s),Vector2(x-.82*s,y-s*.15)]),c)
	draw_colored_polygon(PackedVector2Array([Vector2(x,y-s),Vector2(x,y),Vector2(x-.82*s,y-.15*s)]),c.lightened(.55))

func heart(x,y,s,c):
	for a in [-1,1]:
		draw_circle(Vector2(x+a*.43*s,y-.32*s),.56*s,c)
	draw_colored_polygon(PackedVector2Array([Vector2(x-.94*s,y-.1*s),Vector2(x+.94*s,y-.1*s),Vector2(x,y+s)]),c)
	draw_circle(Vector2(x-s*.55,y-s*.47),s*.17,c.lightened(.5))

func _draw():
	if not g: return
	if g.ending:
		draw_rect(Rect2(0,0,640,480),Color("160d247a"))
		label(320,135,"THE FORGE SINGS" if Yard.ended==2 else "LOST BELOW",46,HONEY)
		label(320,175,"THE BELL BELOW" if Yard.ended==2 else g.alert,23)
		label(320,416,"%d m   •   %d:%02d   •   %d / 4 hearts"%[int(g.deepest),int(g.clock)/60,int(g.clock)%60,g.count],20)
		return
	var m=g.mine
	danger()
	var n=g.grade
	var p=g.cell
	plate(11,10,150,71)
	heart(29,26,10,CORAL)
	bar(47,20,102,12,Yard.health,CORAL)
	for i in 4:
		draw_line(Vector2(67+i*20,20),Vector2(67+i*20,32),INK,2)
	label(29,52,"AIR",14,BLUE)
	bar(47,42,102,9,g.air,BLUE)
	label(29,71,"OIL",14,HONEY)
	bar(47,61,102,9,g.oil,HONEY)
	plate(480,10,149,71)
	for i in 4:
		var taken = i<g.count
		heart(503+34*i,30,13,CORAL if taken else DUSK)
		if taken: heart(503+34*i,30,7,HONEY)
	gem(498,61,10,HONEY)
	label(533,67,"%d/%d"%[g.metal,g.price()] if n<3 else str(g.metal),19,HONEY)
	label(588,67,"BAG %d/6"%g.bag,15)
	var depth = maxi(0,roundi(-g.miner.position.y))
	label(320,32,"WINDMILL RIDGE" if depth==0 else m.ZONES[m.zone(depth/g.S)].to_upper(),21)
	label(320,53,"%d m"%depth,17,HONEY)
	var target: Vector2i = m.hearts[n]
	var goal = "Find fire heart  %d / 4"%(n+1)
	var hint = "B  Pick    Y  Down    R  Ladder    L  Plank    A  Leap"
	if p.y == 0 and (not g.returning() or g.metal < g.price() and not g.last()):
		target = Vector2i.ZERO
		goal = "Ride the lift   •   Find four fire hearts" if n==0 else "Ride to "+m.ZONES[n]
		hint = "X  Ride lift      B  Pick      Y  Dig down"
	elif g.returning():
		if p.y == 0:
			target = m.shop
			goal = "Wake the forge!" if g.last() else "Forge pick %d"%(n+2)
			hint = "X  Light the forge" if g.last() else "X  Smelt     B  Hammer while hot"
		elif g.metal < g.price() and not g.last():
			goal = "Mine %d more gold for the forge"%(g.price()-g.metal)
			target = Vector2i(0,m.depths[n])
		else:
			goal = "Outrun the Maw!" if g.last() else "Take the heart to the lift"
			hint = "R  Climb     L  Bridge     X  Ride lift"
			target = Vector2i(0,m.depths[n])
	if g.mode == "lift":
		target = g.dest
		goal = "Rising to the forge" if target.y==0 else "Descending to "+m.ZONES[n]
		hint = "B   Shock the Maw when the cable jams" if g.last() else "PICK  %d     •     RESCUES  %d"%[n+1,maxi(0,2-Yard.deaths)]
	elif p==target:
		if p==m.hearts[n] and not g.returning():
			goal = "X   Take fire heart"
		elif p==m.shop and g.heat>0:
			goal = "B   Strike the hot billet!"
		elif p.x==0:
			goal = "X   Ride the lift"
	if g.jam:
		goal = "B   Break the jam!"
	if g.mode=="dead":
		goal = "Rescue team inbound"
	if g.cell.y>0 and g.mode!="lift" and not g.last():
		label(73,101,"ZL   Torch  %d"%g.torches,16,HONEY)
		if g.bombs: label(560,101,"ZR   Blast  %d"%g.bombs,16,CORAL)
	if g.air<.22:
		label(320,151,"AIR LOW   •   Find the cable",18,BLUE)
	if g.oil<.23 and g.torches>0:
		label(320,172,"ZL   Light a torch",18,HONEY)
	if p==m.shop and g.heat>0:
		var window=6.0-2*Yard.hard
		plate(191,318,258,67)
		bar(213,334,214,13,g.heat/window,CORAL)
		draw_rect(Rect2(213+428/window,330,267.5/window,21),Color("ffbe38b0"))
		label(320,373,"Hit gold for double temper",17,HONEY)
		hint = "L  Armour     B  Charges     R  Lamp"
	if g.alert_time>0:
		label(320,99,g.alert,21,HONEY)
	var w = maxi(270,ceili(font.get_string_size(goal,HORIZONTAL_ALIGNMENT_LEFT,-1,22).x)+78)
	plate(320-w/2,398,w,42)
	var center=Vector2(346-w/2,419)
	draw_circle(center,14,DUSK)
	var v = (Vector2(target)-Vector2(g.miner.position.x,-g.miner.position.y)/g.S).normalized()
	if v.length()>.5:
		draw_colored_polygon(PackedVector2Array([center+v*12,center-v*8+v.orthogonal()*8,center-v*4,center-v*8-v.orthogonal()*8]),HONEY)
	else:
		gem(center.x,center.y,10,HONEY)
	label(337,427,goal,22)
	label(320,464,hint,18,CREAM)
	if g.reading:
		survey()

func danger():
	var cam=g.camera
	if g.mode=="swing" and g.mine.tile(g.aim) and not g.fight_near():
		var xy=cam.unproject_position(g.world(g.aim)+Vector3(0,1.15,1))
		var col = HONEY if g.mine.hp(g.aim,g.grade)<1000 else CORAL
		for v in [Vector2(1,1),Vector2(1,-1),Vector2(-1,1),Vector2(-1,-1)]:
			var corner = xy+v*34
			draw_line(corner,corner-Vector2(v.x*9,0),col,2.5)
			draw_line(corner,corner-Vector2(0,v.y*9),col,2.5)
	if g.flash>0:
		var v = cam.unproject_position(g.miner.position)
		draw_arc(v,10+(.38-g.flash)*610,0,TAU,48,Color(.45,.95,1,g.flash*2.5),6,true)
	if g.scar>0:
		var rect = Rect2(0,0,640,480)
		draw_rect(rect,Color(1,.03,.04,g.scar*.2))
		draw_rect(rect,Color(1,.16,.06,g.scar),false,20)
	for f in g.deep.beasts:
		if f.hp<=0 or f.node.position.distance_squared_to(g.miner.position)>145: continue
		var at=cam.unproject_position(f.node.position+Vector3.UP*1.94)
		if f.kind=="wind":
			var aim=cam.unproject_position(f.point+Vector3.UP*.61)
			draw_arc(aim,41,0,TAU,32,Color(1,.27,.1,.72),3,true)
			label(at.x,at.y-6,"!",31,CORAL)
		elif f.kind=="hunt" or f.kind=="hurt":
			draw_rect(Rect2(at.x-15,at.y,30,6),INK)
			bar(at.x-13,at.y+1,26,4,minf(1.0,f.hp/3.),CORAL)
	for p in g.deep.fuses:
		var xy=cam.unproject_position(g.world(p)+Vector3.UP)
		draw_arc(xy,77,0,TAU,32,Color(1,.24,.08,.69),2.5,true)
		for i in [-1,0,1]:
			draw_rect(Rect2(xy.x-9+i*7,xy.y-10,6,21),CORAL)
		label(xy.x,xy.y-14,"%.1f"%g.deep.fuses[p],18,HONEY)
	for p in g.deep.warning:
		var xy=cam.unproject_position(g.world(p)+Vector3.UP*2.48)
		label(xy.x,xy.y,"!  !  !",22,CORAL)
		bar(xy.x-26,xy.y+5,52,4,g.deep.warning[p]/(2.35-Yard.hard),HONEY)
	if g.deep.phase:
		var gap = g.deep.boss.position.distance_to(g.miner.position)
		label(554,104,"MAW   %d m"%int(gap),19,CORAL)
		bar(490,112,128,6,minf(1,gap/22),CORAL)

func survey():
	var m=g.mine
	var width = 7
	var origin=Vector2(320,63)
	plate(104,13,432,450)
	label(320,41,"THE BELL BELOW   /   SURVEY",21,HONEY)
	draw_line(origin,origin+Vector2.DOWN*m.depths[g.grade]*width,Color("bd7141"),4)
	for q in g.trails:
		draw_rect(Rect2(origin+Vector2(q)*width-Vector2(4,4),Vector2(8,8)),Color("a3afb8"))
	for q in m.lamps:
		draw_circle(origin+Vector2(q)*width,3,HONEY)
	for i in 4:
		if i>=g.count:
			var at = origin+Vector2(m.hearts[i])*width
			heart(at.x,at.y,9,CORAL if i==g.grade else DUSK)
		var dock=origin+Vector2.DOWN*m.depths[i]*width
		draw_circle(dock,5,HONEY if i<=g.grade else DUSK)
	var player=origin+Vector2(g.cell)*width
	draw_circle(player,8,INK)
	draw_circle(player,6,BLUE)
	label(320,445,"Blue   You       Gold   Stops       Red   Heart",16)

