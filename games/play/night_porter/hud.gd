extends Control

const GOLD = Color("ffcf6a")
const MILK = Color("fff5da")
const MINT = Color("84f4d4")
const INK = Color("161828f2")
const ROSE = Color("ff586b")
var g
var hint = {}
var title
var font
var heading

func _ready():
	font = Lib.font("fonts/oswald-variable")
	title = Lib.font("fonts/cinzel-variable")
	heading = Lib.font("fonts/lilitaone-regular")

func write(t,x,y,sz=18,color=MILK,center=false,f=null,width=620):
	if not f: f = font
	while sz>12 and f.get_string_size(t,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x>width: sz -= 1
	if center: x -= f.get_string_size(t,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x/2
	var p = Vector2(roundf(x),roundf(y))
	draw_string_outline(f,p,t,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,4,Color("110f21ba"))
	draw_string(f,p,t,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,color)

func plaque(x,y,w,h,col=GOLD):
	var points = PackedVector2Array()
	for a in [Vector2(6,0),Vector2(w-6,0),Vector2(w,6),Vector2(w,h-6),Vector2(w-6,h),Vector2(6,h),Vector2(0,h-6),Vector2(0,6)]:
		points.append(a+Vector2(x,y))
	draw_colored_polygon(points,INK)
	points.append(points[0])
	draw_polyline(points,col,1.45,true)

func kite(p,r,color):
	draw_colored_polygon(PackedVector2Array([p+Vector2.UP*r,p+Vector2.RIGHT*r*0.69,p+Vector2.DOWN*r,p+Vector2.LEFT*r*0.69]),color)

func _draw():
	if not g.target: return
	if g.end:
		closing()
		return
	var score = "%d / %d"%[g.happy,g.quota]
	plaque(12,12,149,52)
	write("GUESTS",26,38,17,GOLD)
	write(score,94,39,23,MILK,false,heading)
	draw_rect(Rect2(26,47,121,6),Color("513243"))
	draw_rect(Rect2(26,47,121*Yard.health,6),ROSE)
	for i in 2: draw_rect(Rect2(65+41*i,47,2,6),INK)
	var left = ceili(maxf(0,g.left))
	plaque(506,12,122,52)
	write("%d:%02d"%[left/60,left%60],553,45,24,ROSE if left<60 else MILK,false,heading)
	var p = Vector2(531,38)
	draw_arc(p,13,0,TAU,24,GOLD,2,true)
	draw_line(p,p+Vector2.UP*10,GOLD,2,true)
	draw_line(p,p+Vector2.UP.rotated(g.time*0.10472)*8,MILK,2,true)
	if not g.briefed:
		plaque(173,9,322,58)
		write("The Velvet Comet",334,36,24,GOLD,true,title,320)
		write("Serve %d guests & catch the thief by dawn"%g.quota,332,62,17,MILK,true)
	elif g.notice>0:
		plaque(171,14,324,42)
		write(g.message,333,43,19,GOLD,true,null,309)
	else:
		plaque(211,14,237,34)
		write("WATCH  /  "+("recovered" if not g.stolen else "%d of 2 clues"%g.clues),330,38,18,MINT if not g.stolen else MILK,true)
	if g.book:
		ledger()
		return
	var prompt = ""
	if g.phase=="gate": prompt = "X    Shut freight gate"
	elif hint and not g.phase: prompt = ("Y    " if hint.kind=="cart" else "X    ")+hint.title
	if not Yard.feel.get("bare",false) and not g.phase and (g.target.kind!="catch" or g.chase>=0):
		arrow(g.target.p)
	if prompt:
		var width = font.get_string_size(prompt,HORIZONTAL_ALIGNMENT_LEFT,-1,19).x+36
		plaque(320-width/2,368,width,34,MINT)
		write(prompt,320,393,19,MINT,true)
	plaque(12,420,365,47)
	kite(Vector2(34,444),12,GOLD)
	kite(Vector2(34,444),6,INK)
	write(g.target.title,54,451,21,MILK,false,null,311)
	plaque(386,420,242,47)
	var cargo = "Empty cart" if g.hitched else "Parked"
	if g.loaded: cargo = "  ".join(g.loaded.map(func(j):return str(j.no)))
	write(cargo,507,440,18,GOLD,true)
	write("SELECT    Guest book",507,460,16,MILK,true)
	if g.floor_wet:
		write("Wet tiles",91,91,20,MINT,true)
	if g.sway>0.08:
		plaque(14,116,155,49)
		write("ZL   Cart tipping",24,141,19,ROSE)
		draw_rect(Rect2(26,150,130*minf(1,g.sway/0.53),6),ROSE)
	if g.hand and g.hand.kind=="Soup":
		plaque(14,77,147,46)
		write("ZL    Slow steps",25,100,17,MINT)
		draw_rect(Rect2(25,108,122*(1-g.spill),6),GOLD)

func arrow(at):
	var p = at+Vector3.UP*1.91
	var c = g.cam
	var screen = c.unproject_position(p)
	var offset = screen-Vector2(320,230)
	if c.is_position_behind(p):
		offset.x = -offset.x
		offset.y = 360
	if g.me.position.distance_to(at)<2: return
	var clipped = offset/maxf(1,maxf(absf(offset.x)/288.0,absf(offset.y)/136.0))
	var pt = clipped+Vector2(320,228)
	kite(pt,16,INK)
	kite(pt,13,GOLD)
	kite(pt,6,INK)
	if offset!=clipped: draw_line(pt,pt+offset.normalized()*18,GOLD,3,true)

func ledger():
	plaque(28,78,584,389)
	write("Night register",316,114,26,GOLD,true,title)
	var i = 0
	if not g.briefed:
		write("First night?",54,157,21,GOLD)
		write("Ring X at reception.",54,194,18)
		write("Stack matching tags.",54,224,18)
		write("X calls a lift and",54,254,18)
		write("closes the freight gate.",54,282,18)
		write("Bring back the watch",54,336,18,GOLD)
		write("before dawn.",54,364,18,GOLD)
	for j in g.jobs:
		if not g.ready(j): continue
		var info = j.kind
		if j.door: info += "   /   %s   %d"%[j.door.guest,j.no]
		if j.kind=="Pipe": info += "   /   "+(g.VALVES[g.leak] if g.diagnosed else "Leak")
		if j==g.marked: kite(Vector2(42,142+25*i),10,MINT)
		elif j==g.work and j.state!=2: kite(Vector2(42,142+25*i),8,GOLD)
		write(info,54,149+25*i,18,MINT if j.state==2 else MILK,false,null,201)
		write(["Bell","On way","Done"][j.state],266,149+25*i,16,GOLD)
		i += 1
	var v = g.suspects[g.culprit]
	write("Witnesses",354,151,21,GOLD)
	write(v.scarf+" scarf" if g.clues>=1 else "Help one guest",354,182,18)
	write(v.hat+" & false whiskers" if g.clues>=2 else "Help four guests",354,208,18)
	write("1   Lobby      2   Gallery",354,257)
	write("01–06 west  /  11–16 east",354,283)
	write("Y    Stop to park or hitch",354,331)
	write("ZL   Brake     R   Dash",354,357)
	write("B    Swat moths",354,383)
	write("D-pad left / right   Browse          X   Track bell",320,444,19,GOLD,true)


func closing():
	plaque(68,329,504,131)
	for x in [101,539]:
		kite(Vector2(x,394),24,GOLD)
		kite(Vector2(x,394),17,INK)
		kite(Vector2(x,394),8,MINT)
	write(g.end,320,375,31,GOLD,true,title,396)
	write("%d happy guests    /    %s"%[g.happy,"Watch found" if not g.stolen else "Watch missing"],320,409,21,MILK,true)
	write("DAWN    /    Shift complete" if Yard.ended==2 else "Shift lost",320,440,18,MINT,true)

