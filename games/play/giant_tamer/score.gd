extends Control

const Ink := Color("17142a")
const Rice := Color("ffefce")
const Gold := Color("ffce54")
const Red := Color("ed4141")
const Jade := Color("6effdd")
var g
var font: Font
var title: Font
var hearts: Texture2D

func _ready():
	font = Lib.font("fonts/lilitaone-regular")
	title = Lib.font("fonts/bangers-regular")
	hearts = Lib.icon("heart")
	size = Vector2(640,480)
	
func label(at: Vector2, words: String, f: Font, n: int, color: Color, align := HORIZONTAL_ALIGNMENT_LEFT, width := -1, stroke := 0):
	if stroke: draw_string_outline(f,at,words,align,width,n,stroke,Ink)
	draw_string(f,at,words,align,width,n,color)

func slash(x: float,y: float,w: float,h: float,c: Color):
	draw_colored_polygon(PackedVector2Array([Vector2(x+9,y),Vector2(x+w+4,y),Vector2(x+w-6,y+h),Vector2(x-1,y+h)]),c)

func _draw():
	if g.phase=="lost":
		draw_rect(Rect2(0,0,640,480),Color("1e101aa8"))
		label(Vector2(0,243),"NIGHT FALLS",title,58,Gold,HORIZONTAL_ALIGNMENT_CENTER,640,7)
		label(Vector2(0,284),"Bells offered   "+str(g.level)+" / 4",font,23,Rice,HORIZONTAL_ALIGNMENT_CENTER,640)
		return
	var b = g.bout
	var kind: int = g.kind
	var fight: bool = g.phase=="fight"
	var zone: String = g.Courts[kind]
	var name_: String = g.Names[b.kind] if fight else zone
	if fight and kind==8 and b.part<4: name_ = "Sun   /   "+name_
	slash(-14,13,206,39,Ink)
	slash(-12,48,160,4,Gold)
	draw_texture_rect(hearts,Rect2(10,20,24,23),false,Red)
	slash(37,23,139,18,Color("633048"))
	if Yard.health>.08: slash(37,23,139*Yard.health,18,Red if Yard.health<.3 else Jade)
	for i in range(1,5):
		draw_line(Vector2(46+i*26,23),Vector2(41+i*26,41),Ink,2,true)
	label(Vector2(17,75), "TRIES   "+str(9-ceili(Yard.hard*4)-g.lives),font,17,Rice,HORIZONTAL_ALIGNMENT_LEFT,-1,5)
	var progress: int = g.level+(1 if g.phase=="offering" else 0)
	for i in 4:
		var c := Vector2(265+i*36,32)
		var done: bool = i<progress if kind!=8 else i<b.part or g.phase=="win"
		var icon := PackedVector2Array([c+Vector2(0,-14),c+Vector2(14,0),c+Vector2(0,14),c+Vector2(-14,0)])
		draw_colored_polygon(icon,Gold if done else Ink)
		icon.append(icon[0])
		draw_polyline(icon,Ink if done else Rice,2,true)
		if done: draw_circle(c,5,Ink)
		elif i==(b.part if kind==8 else g.level): draw_circle(c,5,Rice)
	slash(438,12,215,38,Ink)
	slash(438,12,8,38,Red)
	label(Vector2(451,41),name_,title,28,Rice,HORIZONTAL_ALIGNMENT_CENTER,184)
	var what := ""
	var tone := Rice
	var value := -1.0
	match g.phase:
		"road":
			what = "A   Jump the rail     /     ZL   Slide under"
		"guide":
			what = "Dodge the steam.   Reach the hare!"
		"entry":
			what = "Enter the ring"
		"rise":
			what = "Daybreak awakens!"
		"fight":
			match b.mode:
				"hunt","rest","lash":
					if b.interact:
						what = "X   Grab!"
						tone = Jade
					elif b.mode=="lash": what = "Late sweep!" if b.feint and b.t>.49 else "Dodge the sweep!"
					else: what = "Get behind "+g.Names[b.kind]
				"lift": what = "B   Throw toward the inner ring"
				"spin":
					value = b.momentum/(TAU*(.92+g.fury*.45))
					what = "Circle the stick!" if not b.spun() else "B   Release in line with the post"
					if b.ready: what = "B   Release now!"
				"aim": what = "Bait a rush at the wall"
				"rush": what = "Dodge!"
				"dizzy": what = "X   Flip the bull!"
				"climb":
					value = b.climb
					what = "Push up to climb" if b.shake_at()<1.14 else "ZL   Hold tight!"
				"lob","stone": what = "X   Catch as the rock falls"
				"rock": what = "B   Throw it back"
				"split","divide": what = "X   Grab a twin"
				"half": what = "B   Bowl the other twin over"
				"sleep": what = "X   Scoop up the sleeper"
				"bear":
					value = 1-b.noise
					what = "ZL   Tiptoe to bed" if b.p.distance_to(b.goal.position)>1.85 else "X   Lay her down"
				"awake": what = "She woke up!"
				"jump": what = "Watch the landing"
				"squash": what = "A   Jump onto the crown!"
				_: what = g.Names[b.kind].to_upper()
			if kind==8 and b.kind!=8 and not b.interact and b.mode in ["hunt","aim","sleep","divide","lob","jump"]:
				what = "Remember "+g.Names[b.kind]+"'s hold"
			if b.interact or b.ready and b.loaded(): tone = Jade
			if b.mode in ["lash","rush","awake"] or b.mode=="climb" and b.shake_at()>1.14: tone = Gold
		"bell": what = "X   Collect the bell"
		"carry": what = "Back to the shrine drum    /    X   Offer"
		"offering": what = "Bell offered!"
		"win": what = "The sun is free!"
		"down": what = "Hold won!"
	if g.phase=="win":
		label(Vector2(10,123),"DAYBREAK",title,56,Gold,HORIZONTAL_ALIGNMENT_CENTER,620,11)
	if g.phase=="road" and g.level==0:
		label(Vector2(10,397),"WIN FOUR BELLS AND WRESTLE THE SUN",title,23,Gold,HORIZONTAL_ALIGNMENT_CENTER,620,6)
	if g.cue_time>0 and g.cue.length()>30:
		var words: String = g.cue
		var cut := words.rfind(" ",words.length()/2+4)
		slash(31,378,581,83,Ink)
		slash(44,365,90,27,Red)
		label(Vector2(63,386),"HARE",title,22,Rice)
		label(Vector2(42,414),words.left(cut),font,20,Rice,HORIZONTAL_ALIGNMENT_CENTER,555)
		label(Vector2(42,441),words.substr(cut+1),font,20,Gold,HORIZONTAL_ALIGNMENT_CENTER,555)
		return
	if g.cue_time>0 and g.cue.length()<=30 and g.phase not in ["down","rise"]: 
		label(Vector2(15,119),g.cue,title,32,Gold,HORIZONTAL_ALIGNMENT_CENTER,610,8)
	if value>=0:
		slash(212,398,216,13,Ink)
		if value>.05: slash(215,401,210*minf(value,1),7,Gold if value<1 else Jade)
	var w := font.get_string_size(what,HORIZONTAL_ALIGNMENT_LEFT,-1,22).x+50
	slash(321-w*.5,423,w,40,Color("161324ee"))
	slash(317-w*.5,423,7,40,Red)
	label(Vector2(6,451),what,font,22,tone,HORIZONTAL_ALIGNMENT_CENTER,628)
	if g.immunity>1: draw_rect(Rect2(0,0,640,480),Color(1,.06,.01,.14))

