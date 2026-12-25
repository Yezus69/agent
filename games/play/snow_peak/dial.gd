extends Control
const DARK := Color("0b1b2bf2")
const MILK := Color("fff4db")
const SUN := Color("ffbd4d")
const MINT := Color("69eddf")
const RED := Color("ff5b47")
const PALE := Color("b4cad3")
const TITLES := ["BELL HOUSE","WOLF TIMBER","LINE HUT","THE KNIVES","HIGH CAMP","HIGH CAMP","HIGH CAMP","HIGH CAMP","LAMP RIDGE","LAMP RIDGE","SLED PASS","THE RUN HOME","BELL HOUSE","BELL HOUSE"]
const TASK := ["Check the hut lock","Track the red pack","Bring the key back","Climb the face","Dig a snow hole","Lay the dry wood","Light the fire","Fill Tarn’s flask","Follow Tarn’s prints","Secure the litter","Find the striped gate","Between the pennants","Bring Tarn to the bell","Both home"]
var g
var l
var heavy: Font
var normal: Font
var narrow: Font
var draw_map := false
var flash := 0.0
var life := 1.0

func setup(game):
	g=game
	l=g.land
	heavy=Lib.font("fonts/archivoblack-regular")
	normal=Lib.font("fonts/lato-regular")
	narrow=Lib.font("fonts/oswald-variable")
	size=Vector2(640,480)
	mouse_filter=MOUSE_FILTER_IGNORE

func box(x,y,w,h,color:=DARK,slant:=6):
	draw_colored_polygon(PackedVector2Array([Vector2(x+slant,y),Vector2(x+w,y),Vector2(x+w-slant,y+h),Vector2(x,y+h)]),color)

func text(s:String, x:float,y:float,sz:int,c:=MILK,font:Font=null,center:=false):
	if not font: font=heavy
	if center: x -= font.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x*0.5
	draw_string(font,Vector2(roundf(x),roundf(y)),s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,c)

func banner(t:String,y:float,c:=MILK,sz:=16):
	var w := heavy.get_string_size(t,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x+33
	box(320-w*0.5,y-22,w,31)
	text(t,320,y,sz,c,heavy,true)

func _draw():
	if not g or not is_instance_valid(g): return
	if g.lens: _glass()
	if g.map: _map(); return
	if g.reset>0 or Yard.ended:
		draw_rect(Rect2(0,0,640,480),Color(0.013,0.045,0.08,0.61))
		text("B E L L W E A T H E R",320,180,17,SUN,heavy,true)
		text("BOTH HOME" if g.stage==g.WON else ("LOST ON THE KNIVES" if Yard.ended else g.notice.to_upper()),320,241,31,MILK,heavy,true)
		text("The lamps can wait." if g.stage==g.WON else "%d lives left" % g.life,320,280,21,MINT,normal,true)
		return
	if g.invul>0.74 and g.invul<1.5:
		draw_rect(Rect2(0,0,640,480),Color(0.95,0.16,0.15,0.18*(g.invul-0.74)),false,23)
	_status()
	if not g.lens and not Yard.feel.get("bare",false):
		_waypoint()
	var alert := ""
	if g.stage==g.ASCEND:
		for a in l.slides:
			if -18<-g.p.z-a.s and -g.p.z-a.s<4:
				var f:=fposmod(g.time+a.t,a.period)
				var left:float=4.1+g.p.x*a.dir/12-f
				if left> -0.5 and left<3.9: alert="AVALANCHE    /    HOLD BACK"
		for b in l.crossings:
			if g.wall==b.wall and -g.p.z>b.s-5 and -g.p.z<b.s+b.length:
				alert="CRACKING    /    RUN" if b.time>=0 else "THIN SNOW    /    KEEP MOVING"
		if not alert and g.wall>0 and (absf(g.wind)>1.15 or g.forecast<1.55):
			alert="GUST    /    ZL    BRACE"
	if g.cold<0.19: alert="COLD    /    R    EAT" if g.stock else "FREEZING"
	for d in g.dogs:
		if d.mode=="warn" and g.p.distance_to(d.node.position)<5:
			alert="WOLF    /    B    SWING PICK"
	if alert: banner(alert,100,SUN)
	elif g.duration>0: banner(g.notice,99,MILK,15)
	elif g.time<5.1: banner("Find Tarn on the summit. Bring them home.",98,MILK,15)
	var hint := _action()
	if hint: banner(hint,405,MILK,15)
	if g.path>=0: _grip()

func _status():
	var title:String = TITLES[g.stage]
	var job:String = TASK[g.stage]
	if g.stage==g.ASCEND:
		title = ["THE APRON","WREN’S STEP","SPLIT TOOTH","HAWK CRAG","KNIFE EDGE","FROST SPIRE","ICE CHOIR","LAST LIGHT"][g.wall]
		title += "   %d / %d" % [g.wall+1,l.walls.size()]
		job = "Blue shelves  /  red shortcut" if g.path<0 else ("Climb via the shelves" if g.path==0 else "Climb the direct line")
	if g.stage==g.RIDE: job = "Gate %02d    /    %02d" % [g.gate+1,l.course.size()]
	if g.stage==g.FILL and g.flask>0: job="Melting snow    %d" % ceili(g.flask)
	var w:=maxf(219,heavy.get_string_size(job,HORIZONTAL_ALIGNMENT_LEFT,-1,16).x+65)
	box(11,12,w,54)
	box(11,12,7,54,SUN,6)
	var a:=Vector2(39,39)
	draw_colored_polygon(PackedVector2Array([a+Vector2(-15,10),a+Vector2(0,-14),a+Vector2(14,10)]),MINT)
	draw_colored_polygon(PackedVector2Array([a+Vector2(-11,10),a+Vector2(-1,-3),a+Vector2(3,1),a+Vector2(6,-2),a+Vector2(13,10)]),DARK)
	text(title,60,34,16,SUN,narrow)
	text(job,58,55,16)
	box(496,12,132,54)
	text("%04d m" % (1810+roundi(g.p.y)),562,36,20,MILK,heavy,true)
	var hr := int(g.hour*60.0)%1440
	text("%02d:%02d" % [hr/60,hr%60],562,57,16,MINT,heavy,true)
	box(11,424,207,44)
	for i in 2:
		box(47,433+17*i,117,10,Color("425268"),3)
		var f:float=Yard.health if i==0 else g.cold
		if f>0.03: box(47,433+17*i,117*f,10,RED if i==0 else SUN,3)
	for i in [0,1]:
		var c:Color = RED if i==0 else SUN
		var at := Vector2(32,438+17*i)
		if i==0:
			draw_line(at-Vector2(6,0),at+Vector2(6,0),c,4)
			draw_line(at-Vector2(0,6),at+Vector2(0,6),c,4)
		else:
			draw_circle(at+Vector2(0,2),5,c)
			draw_line(at-Vector2(0,6),at+Vector2(0,1),c,4)
	text("×%d"%g.life,174,453,18)
	if g.stage==g.RIDE:
		box(444,424,184,44)
		text("ZL   BRAKE",457,452,16,SUN,narrow)
		text("%d m/s" % ceili(g.speed),537,453,17)
	else:
		box(429,424,199,44)
		text("R",444,453,18,SUN)
		text("FOOD",464,452,15,PALE,narrow)
		text("%d"%g.stock,503,453,19)
		text("Y",531,453,18,MINT)
		text("HOOK",551,452,15,PALE,narrow)
		text("%d"%g.hooks,593,453,19)

func _grip():
	var a := Vector2(219,284)
	draw_circle(a,32,DARK)
	draw_arc(a,26,-PI/2,PI*1.5,32,Color("4b6079"),5,true)
	draw_arc(a,26,-PI/2,TAU*g.grip-PI/2,32,MINT if g.grip>=0.31 else RED,5,true)
	text("GRIP",a.x,a.y+5,15,MILK,narrow,true)

func _action() -> String:
	if g.lens:
		if g.stage==g.ASCEND:
			var w=l.walls[g.wall]
			var test:=0
			for h in w.ways[0]:
				if h.kind==2: test+=1
			return "%d m face    /    blue line   •   %d ice tests" % [roundi(l.ground(w.hi)-l.ground(w.lo)),test]
		return "FIELD GLASS    /    right stick to scan"
	if g.path>=0:
		var h = g.target_hold()
		if g.swing: return "Lower or swing    /    A   catch rock"
		if h.kind==2 and not h.tested: return "X    Test the blue ice"
		if g.holds()[g.row].kind==1 and g.reach==0 and g.grip<0.94: return "Resting on shelf"
		if h.kind==3 and g.reach<=0: return "A    Jump for the broken hold"
		if g.grip<0.29: return "Y    Hang from a hook" if g.hooks else "R    Eat for grip"
		if g.wall==0: return "Stick    /    reach toward the next hold"
	elif g.stage!=g.RIDE and g.stage!=g.ASCEND and g.p.distance_to(g.destination())<2.25 and g.wait<=0 and g.flask<=0:
		return "X    "+TASK[g.stage]
	if g.stage==g.SEARCH: return "Use the lamp colour from Tarn’s log"
	if g.time<6: return "L    Field glass     •     SELECT    Survey"
	return ""

func _waypoint():
	var pos:Vector3 = g.destination()+Vector3.UP
	if g.stage==g.SEARCH and g.p.distance_to(l.tarn)>6: return
	if g.path>=0: pos=g.target_hold().p+Vector3.UP*0.32
	elif g.stage==g.ASCEND:
		for b in l.crossings:
			if b.wall==g.wall and -g.p.z<b.s+b.length: pos=l.pt(b.x,b.s if -g.p.z<b.s else b.s+b.length)+Vector3.UP
	if g.path<0 and g.p.distance_to(pos)<2.5: return
	var cam:Camera3D = g.eye
	var q:=cam.unproject_position(pos)
	var behind:=cam.is_position_behind(pos)
	var direct:= Rect2(30,94,580,276).has_point(q) and not behind
	var a:=q.clamp(Vector2(32,108),Vector2(608,361))
	var rot:=0.0
	if not direct:
		if behind: a=Vector2(34 if q.x>320 else 606,220)
		rot=(a-Vector2(320,240)).angle()-PI/2
	var sz:=6.0 if g.path>=0 else 9.0
	draw_set_transform(a,rot)
	draw_colored_polygon(PackedVector2Array([Vector2(-sz-3,-sz),Vector2(sz+3,-sz),Vector2(0,sz+3)]),DARK)
	draw_colored_polygon(PackedVector2Array([Vector2(-sz,-sz+2),Vector2(sz,-sz+2),Vector2(0,sz)]),SUN)
	draw_set_transform(Vector2.ZERO)
	if direct and g.path<0 and g.stage!=g.RIDE:
		box(a.x-27,a.y-33,54,22)
		text("%dm" % roundi(g.p.distance_to(pos)),a.x,a.y-17,14,MILK,heavy,true)

func _glass():
	draw_arc(Vector2(320,240),302,0,TAU,80,Color(0.005,0.02,0.04,0.86),188,true)
	draw_arc(Vector2(320,240),206,0,TAU,80,SUN,2,true)
	for j in [-1,1]:
		draw_line(Vector2(320+20*j,240),Vector2(320+96*j,240),MILK,2)
		for k in 6:
			var q:=Vector2(320+(30+12*k)*j,240)
			draw_line(q,q+Vector2.DOWN*(6 if k%2 else 12),MILK,2)

func spot(p:Vector3)->Vector2: return Vector2(180+p.x*5,411+p.z*325/(l.end+6.0))

func _map():
	draw_rect(Rect2(19,22,602,436),Color("08192af8"))
	text("THE KNIVES    /    RESCUE SURVEY",44,61,22)
	for k in 10:
		draw_line(Vector2(42,91+35*k),Vector2(301,91+35*k),Color("263b49"),1)
	for trail in l.paths:
		if trail==l.paths[-1] and g.stage<=g.SEARCH: continue
		for k in trail.size()-1: draw_line(spot(trail[k]),spot(trail[k+1]),PALE,2)
	for w in l.walls:
		for j in 2:
			var a=spot(w.path[-1])
			for h in w.ways[j]:
				draw_line(a,spot(h.p),MINT if j==0 else RED,2)
				a=spot(h.p)
			draw_line(a,spot(w.exit),MINT if j==0 else RED,2)
	for b in l.crossings: draw_circle(spot(l.pt(b.x,b.s)),5,Color.WHITE)
	for a in l.slides: draw_line(spot(l.pt(-14,a.s)),spot(l.pt(14,a.s)),SUN,2)
	for p in [l.home,l.den,l.hut,l.pack]: draw_circle(spot(p),5,SUN)
	for t in l.tops: draw_circle(spot(t),5,MINT if (t==l.tarn)==(l.tint==0) else SUN)
	draw_circle(spot(g.p),9,MILK,false,2)
	draw_circle(spot(g.p),5,RED)
	text("WEST           N            EAST",80,444,15,PALE)
	var xx:=358
	for i in 8:
		var line:String=["UPHILL","Blue  /  rest shelves","Red  /  direct, take hooks","Dots  /  snow bridges","Gold  /  avalanche chutes","KEEPER’S LOG",g.clue() if g.stage>=g.ASCEND else "Locked at the hut",TASK[g.stage]][i]
		text(line,xx,111+i*39,16,SUN if i in [0,5] else MILK,heavy if i in [0,5,7] else normal)
