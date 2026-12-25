extends Control

const INK = Color("213649")
const MILK = Color("fff5d7")
const JAM = Color("f44b51")
const GOLD = Color("ffd248")
const SEA = Color("26ccba")
const DARK = Color("192f3aec")
const KINDS = [
	["Button hound","Button duck"], ["Dash deer","Dash hare"], ["Ring monkey","Ring cat"],
	["Apple hog","Apple bear"], ["Fold hound","Fold panda"], ["Borecap","Rootcap"],
	["Lake skater","Lake snapper"], ["Spring crab","Spring cactus"], ["Rafter dove","Rafter drake"],
	["Bramble yeti","Bramble rex"], ["Velvet chick","Velvet hen"], ["Kite frog","Kite finch"]]
var g
var v
var font
var bold
var styles := {}
var bare := false
var chrome := Control.new()
var sheet:Control
var last_key := []
var target := {}

func setup(game,view):
	g = game
	v = view
	font = Lib.font("fonts/fredoka-variable")
	bold = v.bold
	bare = Yard.feel.get("bare",false)
	size = Vector2(640,480)
	mouse_filter = MOUSE_FILTER_IGNORE
	sheet = self
	chrome.mouse_filter = MOUSE_FILTER_IGNORE
	add_child(chrome)
	chrome.draw.connect(_chrome)

func pill(x,y,w,h,c,r:=15):
	var k = str(c)+str(r)
	if not styles.has(k):
		var s := StyleBoxFlat.new()
		s.bg_color = c
		s.set_corner_radius_all(r)
		styles[k] = s
	sheet.draw_style_box(styles[k],Rect2(x,y,w,h))

func words(p:Vector2,s:String,px:int,color:=MILK,center:=false,big:=true,edge:=0):
	var f:Font = bold if big else font
	if center:
		p.x -= roundf(f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,px).x*.5)
	if edge:
		sheet.draw_string_outline(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,px,edge,INK)
	sheet.draw_string(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,px,color)

func paw(p:Vector2,c:Color,z:=1.0):
	sheet.draw_circle(p+Vector2(0,3)*z,6*z,c)
	sheet.draw_circle(p+Vector2(0,-6)*z,3.3*z,c)
	for j in [-1,1]:
		sheet.draw_circle(p+Vector2(7*j,-2)*z,3.1*z,c)
		sheet.draw_circle(p+Vector2(4*j,5)*z,3.8*z,c)

func _draw():
	if not g or not target: return
	if g.guard>1.6:
		sheet.draw_rect(Rect2(0,0,640,480),Color(1,.1,.08,.17))
	if g.book:
		_book()
		return
	if Yard.ended:
		_finish()
		return
	var goal:Vector3 = target.at.position
	var distance:float = g.me.position.distance_to(goal)
	if not bare:
		if g.selected==10 and target.verb=="catch":
			var maze:Vector3 = g.land.at(5,-9,8)
			if not g.near(g.wild[10].start,15):
				_mark(maze,g.me.position.distance_to(maze),target)
		else:
			_mark(goal,distance,target)
	if g.expiry>g.t:
		words(Vector2(320,389),g.notice,23,GOLD,true,true,6)
	elif g.ride<0 and g.cable<0:
		if g.near(g.lift[0],3) and g.recall<=0:
			words(Vector2(320,389),"Y    Ride the cable car",20,MILK,true,true,6)
		for cart in g.carts:
			if g.near(cart.position,2.45):
				words(Vector2(320,389),"Y    Drive cart",20,MILK,true,true,6)
	_sounds()

func update_screen():
	target = g.goal()
	var k := [g.book,Yard.ended,Yard.health,g.safe,g.selected,target.what,target.verb,g.ride,g.cable>=0,ceili(g.duration-g.t),g.wild[g.selected].state,g.fruit]
	chrome.visible = not g.book and not Yard.ended
	if chrome.visible and (k!=last_key or g.latch>=0 or g.selected==11):
		chrome.queue_redraw()
	last_key = k
	queue_redraw()

func _chrome():
	if not target: return
	sheet = chrome
	var i:int = g.latch if g.latch>=0 else g.selected if not g.loadout else g.loadout[0]
	var a = g.wild[i]
	var shade := Color(g.COLORS[a.home])
	pill(12,12,138,45,DARK,22)
	sheet.draw_circle(Vector2(34,34),16,GOLD)
	paw(Vector2(34,33),INK,1.06)
	words(Vector2(57,42),"%d / 12" % g.safe,26)
	for j in 4:
		var x := 31+j*26
		var c := JAM if Yard.health>j*.25 else Color("596579")
		var p := Vector2(x,74)
		sheet.draw_circle(p,12,INK)
		sheet.draw_circle(p+Vector2(-3,-2),4.4,c)
		sheet.draw_circle(p+Vector2(3,-2),4.4,c)
		sheet.draw_colored_polygon([p+Vector2(-7,-1),p+Vector2(0,7),p+Vector2(7,-1)],c)
	var left := maxi(0,ceili(g.duration-g.t))
	pill(502,12,126,45,DARK,22)
	var sun := Vector2(527,34)
	sheet.draw_circle(sun,8,GOLD)
	for k in 8:
		var d := Vector2.RIGHT.rotated(k*PI/4)
		sheet.draw_line(sun+10*d,sun+14*d,GOLD,2.7,true)
	words(Vector2(550,42),"%d:%02d"%[left/60,left%60],24,GOLD if left<80 else MILK)
	if g.t<7 and g.safe==0:
		words(Vector2(322,37),"Round up all 12 by sunset!",23,MILK,true,true,7)
	pill(13,409,497,60,DARK,19)
	sheet.draw_circle(Vector2(43,439),21,shade)
	var key:String = target.get("press","B" if target.verb=="catch" else "X").to_upper()
	if i==7 and target.verb=="catch": key = "A"
	if g.ride>=0 or target.verb=="ride": key = "Y"
	words(Vector2(43,447),key,27,MILK,true,true,4)
	var title:String = a.tag+"   /   "+g.PLACES[i/2]
	var sub:String = g.flock.tip(i)
	match target.verb:
		"return":
			title = a.tag+"   /   "+target.what
			sub = "Carry home. X to unload, then X to latch."
		"latch":
			title = target.what+"!   %.1f" % g.wait
			sub = "Press X again before "+a.tag+" escapes!"
		"lever": sub = "Lower the barrier at Dash Downs."
		"take": sub = "Pick up at the striped stall on the green." if i==3 else "Pick up wicker and twine at Tumble Tor."
		"craft": sub = "Set the snare at any burrow."
		"wait": sub = "Watch for the pop..."
	if target.verb not in ["catch","return","latch"]:
		title = target.what
	if g.ride>=0 and target.verb not in ["return","latch"]:
		sub = "Driving    /    Y to park before catching"
	if i==11 and target.verb=="catch":
		var wind:Vector3 = g.wind.rotated(Vector3.UP,-g.yaw)
		var drift := Vector2(wind.x,wind.z)
		var root := Vector2(576,89)
		pill(503,64,125,48,DARK,17)
		words(Vector2(515,94),"Wind",17,MILK)
		var tip := root+drift*17
		sheet.draw_line(root-drift*12,tip,GOLD,3,true)
		sheet.draw_colored_polygon([tip,tip-drift*11+drift.orthogonal()*7,tip-drift*11-drift.orthogonal()*7],GOLD)
		var to:Vector3 = g.me.position-a.n.position
		if g.sneak and (to.dot(g.wind)>0 or to.dot(-a.n.basis.z)<0):
			words(Vector2(320,350),"Out of scent",20,SEA,true,true,6)
	if g.cable>=0:
		sub = "Cable car to the rooftops"
	words(Vector2(76,434),title,21,GOLD)
	words(Vector2(76,457),sub,17,MILK)
	pill(519,410,108,58,DARK,18)
	words(Vector2(572,432),"SELECT",15,GOLD,true)
	words(Vector2(572,454),"Field book",18,MILK,true)
	sheet = self

func _finish():
	sheet.draw_rect(Rect2(0,0,640,480),Color(0,.04,.12,.42))
	var win:bool = Yard.ended==2
	pill(88,147,464,195,INK,44)
	for j in 12:
		var p := Vector2(149+j*31,307)
		paw(p,Color(g.COLORS[g.wild[j].home]) if g.wild[j].saved else Color("567486"),1.06)
	sheet.draw_circle(Vector2(320,144),36,INK)
	sheet.draw_circle(Vector2(320,144),27,GOLD)
	paw(Vector2(320,142),INK,1.77)
	words(Vector2(320,227),"Supper time!" if win else "The sun has set",49,GOLD,true)
	words(Vector2(320,268),"%d of 12 puffs home" % g.safe,26,MILK,true)

func _mark(goal:Vector3,d:float,w):
	var up := 2.45 if w.verb=="catch" else 2.2
	if w.verb=="return" or w.verb=="latch":
		up = 3.8
	var p := goal+Vector3.UP*up
	var q:Vector2 = g.cam.unproject_position(p)
	var off:bool = g.cam.is_position_behind(p) or not Rect2(24,70,592,302).has_point(q)
	if off:
		var local:Vector3 = g.cam.to_local(p)
		var dir := Vector2(local.x,local.z).normalized()
		q = Vector2(320,229)+dir*minf(287/maxf(.01,absf(dir.x)),143/maxf(.01,absf(dir.y)))
		sheet.draw_colored_polygon([q+dir*23,q+dir*9+dir.orthogonal()*11,q+dir*9-dir.orthogonal()*11],GOLD)
	else:
		q.y += 3*sin(g.t*5)
		sheet.draw_colored_polygon([q+Vector2(0,11),q+Vector2(-11,-2),q+Vector2(11,-2)],INK)
		sheet.draw_colored_polygon([q+Vector2(0,7),q+Vector2(-9,-4),q+Vector2(9,-4)],GOLD)
	if d>4:
		pill(q.x-25,q.y-27,50,24,DARK,12)
		words(q+Vector2(0,-9),str(roundi(d))+" m",16,GOLD,true)

func _sounds():
	for a in g.flock.bees+[g.wild[9]]:
		if a.state in ["wind","hit"] and not a.get('saved',false) and a.n.visible and not g.cam.is_position_behind(a.n.position):
			var q:Vector2 = g.cam.unproject_position(a.n.position+Vector3.UP*2.2)
			words(q,"!",37,JAM,true,true,8)
	for j in 12:
		var a = g.wild[j]
		if a.saved or not a.n.visible or g.latch==j or not g.near(a.n.position,15) or g.cam.is_position_behind(a.n.position):
			continue
		var q:Vector2 = g.cam.unproject_position(a.n.position+Vector3.UP*(a.size+.36))
		if j==9 and a.state=="rest":
			words(q,"Dizzy!",20,GOLD,true,true,5)
		elif j==4 and a.state=="blink":
			words(q,"Blink!",20,GOLD,true,true,5)
		elif fmod(g.t+j,4.0)<1.6 and a.state!="wind":
			words(q,a.call,18,MILK,true,true,5)
	for k in 6:
		if g.near(g.land.visitors[k].position,4.5):
			var hint:String = ["Watch for the turn at the rail!","Red apples grow back on the green.","They share three tunnel mouths.","Bubbles mean a dive!","Look for the cable car on the left.","Only the real one wears a crown."][k]
			words(Vector2(320,104),g.PLACES[k]+"   •   "+hint,18,MILK,true,true,5)

func _book():
	sheet.draw_rect(Rect2(0,0,640,480),Color("162634bb"))
	pill(33,31,574,422,Color("88472e"),22)
	pill(41,36,558,404,MILK,18)
	words(Vector2(65,78),"Keeper’s field book",34,INK)
	words(Vector2(554,76),"%d / 12" % g.safe,24,JAM,true)
	for i in 12:
		var a = g.wild[i]
		var p := Vector2(60+i%3*175,99+i/3*46)
		if g.page==i:
			pill(p.x,p.y,166,42,INK,14)
		paw(p+Vector2(21,20),Color(g.COLORS[a.home]),.9)
		words(p+Vector2(39,28),a.tag,21,MILK if g.page==i else INK)
		if a.saved: words(p+Vector2(133,28),"OK",16,SEA)
	var a = g.wild[g.page]
	var other := int(g.flock.NAMES[g.page][2]==a.tag)
	var species:String = KINDS[g.page][other]
	sheet.draw_line(Vector2(64,285),Vector2(575,285),Color("cda583"),2)
	words(Vector2(64,311),species,21,INK)
	words(Vector2(64,335),g.PLACES[g.page/2]+"   /   "+g.HOMES[a.home]+" lodge",19,INK)
	pill(454,301,123,34,Color("f7dea6"),17)
	words(Vector2(516,325),a.call,20,Color("844a32"),true)
	words(Vector2(64,361),g.flock.TIPS[g.page],21,Color("af442d"))
	words(Vector2(64,388),"A jump    B net    X use    Y ride    R dash    ZL sneak",18,INK)
	words(Vector2(320,420),"Left / right to track    •    Release SELECT to play",19,INK,true)
