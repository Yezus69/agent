extends Control

const Make = preload("res://kit/items_make.gd")
const WORDS := {
	"pins":["Topple the pins","Strike all three pins","Knock the pins down"],
	"lights":["Gather the suns","Take five lights","Catch the sunlight"],
	"tide":["Fish out the suns","Sweep up six lights","Skim to each sun"],
	"tag":["Catch the hopper","Tag the hare","Catch it three times"],
	"leap":["Jump from sun to sun","Leap to each light","Cross the stepping stones"],
	"climb":["Scale the high drums","Climb to the flag","Reach each terrace"],
	"raft":["Land on the rafts","Ride the crossing","Jump aboard each raft"],
	"race":["Beat the stag to the end","Win the flag race","Outrun the stag"],
	"watch":["Slip past to each flag","Evade the bat • Get flags","Steal the flags"],
	"escape":["Flee through the flags","Run! Reach every flag","Escape via the flags"],
	"bars":["Break through","Clear the gates","Get past the bars"],
	"torches":["Light all four in time","Ignite the torches","Light them before dusk"],
	"hill":["Hold the ring for 10s","Defend the circle","Stay in the ring"],
	"keeper":["Beat the Night Keeper","Take down the Keeper","Defeat the Keeper"],
	"dawn":["Take the first seal","Recall your seal","Find the opening seal"]
}
const BLACK := Color("171632")
const CREAM := Color("fff6df")
const YELLOW := Color("ffcc4b")
const CYAN := Color("60f4d2")
const RED := Color("ff5363")
var font: Font
var header: Font
var plain: Font
var g
var flip := false
var bottom := false
var alt := false
var accent := YELLOW

func setup(game):
	g = game
	plain = Lib.font("fonts/lilitaone-regular")
	font = Lib.font("fonts/archivoblack-regular")
	header = Lib.font(["fonts/carterone","fonts/archivoblack-regular","fonts/titanone-regular","fonts/anton-regular","fonts/lilitaone-regular","fonts/boogaloo-regular","fonts/jersey10-regular","fonts/chewy-regular"][g.theme])
	flip = g.mode%2==1
	bottom = g.mode>=2
	alt = g.theme in [3,6]
	accent = [Color("ffc941"),Color("a0f5ff"),Color("ff92aa"),Color("ffaf50"),YELLOW,Color("72ffd1"),Color("ffc65b"),Color("70ffe1")][g.theme]
	mouse_filter = MOUSE_FILTER_IGNORE
	queue_redraw()

func update_view(_game):
	queue_redraw()

func label(at: Vector2,s: String,f: Font,sz: int,color: Color,outline := 0,align := 0) -> float:
	var w := f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x
	at.x -= w*.5*align
	at.y += (f.get_ascent(sz)-f.get_descent(sz))*.5
	if outline: draw_string_outline(f,at,s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,outline,BLACK)
	draw_string(f,at,s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,color)
	return w

func slab(x: float,y: float,w: float,h: float,c: Color,cut := 7.0):
	if g.theme in [0,1,2] and h>10.:
		var r := StyleBoxFlat.new()
		r.bg_color = c
		r.set_corner_radius_all(9 if g.theme==1 else int(h*.42))
		draw_style_box(r,Rect2(x,y,w,h))
		return
	if g.theme in [3,6]:
		draw_rect(Rect2(x,y,w,h),c)
		if h>20: draw_rect(Rect2(x+2,y+2,w-4,h-4),Color(CREAM,.34),false,1.0)
		return
	draw_colored_polygon(PackedVector2Array([Vector2(x+cut,y),Vector2(x+w,y),Vector2(x+w-cut,y+h),Vector2(x,y+h)]),c)

func shape(at: Vector2,k: String,r: float,c: Color):
	var a := Make.shape(k,r)
	for i in a.size(): a[i] = at + Vector2(a[i].x,-a[i].y)
	draw_colored_polygon(a,c)

func _draw():
	if not g: return
	if g.part==15 and g.cleared:
		slab(166,343,312,61,BLACK,14)
		slab(160,338,312,60,YELLOW,14)
		label(Vector2(316,368),"DAYBREAK!",font,39,BLACK,0,1)
		label(Vector2(320,423),"All 16 notes   /   The sun is awake",plain,23,CREAM,6,1)
		return
	var p = g.player
	var y := 399. if bottom else 33.
	var x := 552. if flip else 88.
	var z := 29. if bottom else 451.
	var msg := ""
	if g.task=="deliver":
		msg = ("Fetch the " if not g.bag else "Fit the ")+g.goal[g.selected].kind.split(" ")[0]
	elif g.task=="dawn" and g.count: msg = "Fit it at the bell"
	elif g.task=="keeper" and g.foe_hp<=0: msg = "Grab the winding key"
	elif g.task=="bars" and g.count==3: msg = "Reach the flag"
	elif g.task in ["leap","raft","climb"] and g.count==5: msg = "Land at the flag"
	else: msg = WORDS[g.task][g.phrase]
	var size := 30 if g.theme!=6 else 35
	if alt: msg=msg.to_upper()
	while header.get_string_size(msg,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x>356: size-=1
	var w := header.get_string_size(msg,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x
	var tx := 470.-w if flip else 172.
	var counter := str(g.count)+"/"+str(g.need)
	if g.task=="keeper": counter=str(maxi(g.foe_hp,0))+" HP"
	if g.task=="hill": counter = str(10-g.count)+"s"
	var cy := y+1
	if flip: tx = maxf(105.,tx)
	var cx := 55. if flip else 583.
	var col := CYAN if g.flash>0 else accent
	slab(cx-44,cy-20,88,42,BLACK)
	slab(cx-40,cy-17,80,34,col)
	label(Vector2(cx,cy),counter,font,20 if counter.length()<=4 else 16,BLACK,0,1)
	label(Vector2(tx,cy),msg,header,size,CREAM,8)
	# Sun and remaining life
	slab(x-75,y-21,147,45,BLACK)
	shape(Vector2(x-49,y),"sun",17,YELLOW)
	draw_circle(Vector2(x-49,y),8,Color("ff8141"))
	label(Vector2(x-24,y-5),"%02d / 16" % (g.part+1),font,18,CREAM)
	var meter: float = 1.0-p.melting if p.kind=="Snowman" else Yard.health
	slab(x-25,y+9,78.,7.,Color("502d54"),3)
	if meter>.04: slab(x-25,y+9,78.*meter,7.,RED if p.kind!="Snowman" else CYAN,3)
	var extra := ""
	if g.task=="pins":
		extra = "WAKE THE SUN   /   REMEMBER  " + g.ICONS[g.home_sign].to_upper()
	elif g.task=="dawn": extra="WINDING KEY   /   WAKE THE SUN"
	elif g.task=="torches" or g.task=="race":
		extra = ("%.1f s" % maxf(g.time_left,0.0)) if g.time_left>0 else "Ready"
	elif p.kind=="Snowman": extra="MELTING"
	elif g.state=="sleep": extra="Slow stick to sneak" if g.task=="watch" else "Don't wake the bat"
	elif g.task=="keeper" and g.foe_hp>0: extra = "Jump the red circle"
	elif g.task=="bars" and g.count<3: extra = "B   "+p.data[2]
	elif g.task=="raft": extra="Touch down on each deck"
	if g.task in ["escape","race"] and g.hurdles:
		extra = ("Jump the rails    "+extra).strip_edges()
	if extra:
		w = plain.get_string_size(extra,HORIZONTAL_ALIGNMENT_LEFT,-1,17).x
		var at := Vector2(minf(tx,585-w),y+39)
		slab(at.x-6,at.y-12,w+23,25,BLACK)
		label(at+Vector2(5,0),extra,plain,17,CYAN)
		if g.task=="pins": shape(at+Vector2(w+34,0),g.ICONS[g.home_sign],13,YELLOW)
	var moves := [["A",p.data[1],CYAN],["B",p.data[2],RED]]
	if g.task in ["deliver","torches","dawn"]:
		moves.append(["X","Fit" if g.bag else ("Light" if g.task=="torches" else "Take"),YELLOW])
	var name_s: String = p.kind.to_upper()
	var nw := font.get_string_size(name_s,HORIZONTAL_ALIGNMENT_LEFT,-1,18).x+30
	var total := nw+18
	for a in moves: total+=47+plain.get_string_size(a[1],HORIZONTAL_ALIGNMENT_LEFT,-1,20).x
	x = (640-total)*.5
	slab(x-4,z-20,total+7,43,BLACK)
	slab(x,z-17,nw,35,accent)
	label(Vector2(x+nw*.5,z),name_s,font,18,BLACK,0,1)
	x+=nw+21
	for a in moves:
		draw_circle(Vector2(x,z),13,a[2])
		label(Vector2(x,z),a[0],font,17,BLACK,0,1)
		x += 47+label(Vector2(x+20,z),a[1],plain,20,CREAM)
	if not Yard.feel.get("bare",false) and g.wait<=0 and not (g.task=="dawn" and g.count==0): _pointer()
	if p.kind=="Snowman" and Yard.health<1.0:
		slab(260,z-37,120.,9.,BLACK,4)
		slab(261,z-36,118.*Yard.health,7.,RED,3)
	if g.eye and g.wait<=0:
		draw_circle(Vector2(320,240),3,BLACK)
		draw_circle(Vector2(320,240),2,CREAM)
	if g.wait>0:
		var result: String = "NOTE WON" if g.cleared else g.failure.to_upper()
		var hue := YELLOW if g.cleared else RED
		var title_size := 39 if result.length()<13 else 31
		var len_ := font.get_string_size(result,HORIZONTAL_ALIGNMENT_LEFT,-1,title_size).x+56.
		slab(320-len_*.5,187,len_,68,BLACK,15)
		slab(320-len_*.5-5,183,len_,65,hue,15)
		label(Vector2(315,216),result,font,title_size,BLACK,0,1)
		var sub: String = "Next   /   "+g.recipe[g.part+1].form if g.cleared else "Try %d   /   %s" % [g.tries+1,p.kind]
		label(Vector2(320,272),sub,plain,23,CREAM,6,1)
		if g.wait<.21: draw_rect(Rect2(0,0,640,480),Color(BLACK,1-g.wait/.21))

func _pointer():
	var to: Vector3 = g.target().position+Vector3.UP*(4.4 if g.task=="keeper" else 2.6)
	var spot: Vector2 = g.cam.unproject_position(to)
	var high := 76.0
	var low := 365. if bottom else 404.
	if g.cam.is_position_behind(to) or spot.x<18 or spot.x>622:
		var delta: Vector3 = g.cam.to_local(to)
		var d := 1 if delta.x>0 else -1
		spot = Vector2(320+294*d,228)
		draw_colored_polygon(PackedVector2Array([spot+Vector2(15*d,0),spot+Vector2(-8*d,-13),spot+Vector2(-8*d,13)]),YELLOW)
	elif spot.y>high and spot.y<low and not (spot.y<103 and not bottom) and g.gap(g.target(),g.player)>3:
		var tri := PackedVector2Array([spot+Vector2(-9,-9),spot+Vector2(0,-1),spot+Vector2(9,-9)])
		draw_polyline(tri,BLACK,9.)
		draw_polyline(tri,YELLOW,4.)

