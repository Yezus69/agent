extends CanvasLayer

const dark=Color("2b1838")
const yellow=Color("ffe137")
const vanilla=Color("fff4d1")
const orange=Color("ff8c26")
const berry=Color("fd5398")

class Badges extends Control:
	var hearts:=4
	var away:=false

	func _draw():
		for j in 4:
			var p:=Vector2(27+j*25,26)
			var tips:=PackedVector2Array([p+Vector2(-11,-6),p+Vector2(-6,-10),p+Vector2(0,-6),p+Vector2(6,-10),p+Vector2(11,-6),p+Vector2(11,0),p+Vector2(0,12),p+Vector2(-11,0)])
			draw_colored_polygon(tips,Color("ff4253") if j<hearts else Color("5c465d"))
			tips.append(tips[0])
			draw_polyline(tips,dark,3,true)
			if j<hearts:draw_circle(p+Vector2(-5,-4),2.8,vanilla)
		var b:=Vector2(501,30)
		draw_circle(b+Vector2(0,-13),7,dark)
		draw_circle(b+Vector2(0,-13),4,yellow)
		draw_circle(b+Vector2(0,12),7,dark)
		draw_circle(b+Vector2(0,12),4,orange)
		draw_circle(b,13,dark)
		draw_circle(b,10,yellow)
		draw_rect(Rect2(b.x-11,b.y,22,9),yellow)
		draw_line(b+Vector2(-13,9),b+Vector2(13,9),dark,9,true)
		draw_line(b+Vector2(-12,8),b+Vector2(12,8),orange,4,true)
		draw_circle(b+Vector2(-5,-4),3,vanilla)
		if away:
			var p:=Vector2(553,69)
			draw_circle(p,11,dark)
			draw_circle(p,8,berry)
			draw_circle(p+Vector2(-3,-3),3,vanilla)
			draw_line(p+Vector2(1,-8),p+Vector2(9,-14),dark,8,true)
			draw_line(p+Vector2(1,-9),p+Vector2(8,-14),Color("92dd42"),4,true)

var g
var font
var bold
var line:Label
var bottom:Label
var place:Label
var timer:Label
var chimes:Label
var seeds:Label
var shade:ColorRect
var book:Panel
var chapters:=[]
var badges:=Badges.new()
var old:={}

func label(x,y,w,size,c,align:=HORIZONTAL_ALIGNMENT_LEFT,parent:Node=self)->Label:
	var l:=Label.new()
	parent.add_child(l)
	l.position=Vector2(x,y)
	l.size.x=w
	l.horizontal_alignment=align
	l.add_theme_font_override("font",bold if size>20 else font)
	l.add_theme_font_size_override("font_size",size)
	l.add_theme_color_override("font_color",c)
	l.add_theme_color_override("font_outline_color",dark)
	l.add_theme_constant_override("outline_size",7 if size>20 else 5)
	l.add_theme_color_override("font_shadow_color",dark)
	l.add_theme_constant_override("shadow_offset_y",3)
	return l

func make(host):
	g=host
	font=Lib.font("fonts/lilitaone-regular")
	bold=Lib.font("fonts/titanone-regular")
	add_child(badges)
	place=label(117,13,405,22,vanilla,1)
	chimes=label(520,8,101,31,yellow,2)
	seeds=label(568,53,53,21,Color("ff97c9"),2)
	timer=label(203,49,234,23,yellow,1)
	line=label(5,393,630,23,yellow,1)
	bottom=label(8,435,624,22,Color.WHITE,1)
	book=Panel.new()
	add_child(book)
	book.position=Vector2(68,66)
	book.size=Vector2(504,342)
	var style:=StyleBoxFlat.new()
	style.bg_color=Color("362142ef")
	style.set_corner_radius_all(25)
	style.border_color=orange
	style.set_border_width_all(4)
	book.add_theme_stylebox_override("panel",style)
	label(0,10,504,25,yellow,1,book).text="The four-note chord"
	for i in 6: chapters.append(label(28,55+32*i,453,19,vanilla,0,book))
	label(0,263,504,18,vanilla,1,book).text="A  Jump    B  Swat    X  Use    ZL  Slide or slam"
	label(0,295,504,18,yellow,1,book).text="ZL + A   Vault       Hold Y   Return home"
	shade=ColorRect.new()
	shade.size=Vector2(640,480)
	add_child(shade)

func set_text(l:Label,value:String):
	if old.get(l)!=value:
		l.text=value
		old[l]=value

func update_text():
	var s=g.isle
	if not s: return
	var n:int=roundi(4*Yard.health)
	if n!=badges.hearts or badges.away!=(s.level>0):
		badges.hearts=n
		badges.away=s.level>0
		badges.queue_redraw()
	set_text(place,s.name)
	set_text(chimes,str(g.count)+"/12")
	set_text(seeds,("%d/8"%s.collected) if s.level else "")
	set_text(timer,("%.1f"%s.clock) if s.clock>0 else "")
	set_text(line,g.banner if g.flare>0 else "")
	var title:String
	if s.level:
		if s.won.size()>=4: title="Y   Take the chord home"
		elif g.hero.carrying: title="Return Pip to Nana"
		elif not s.won.has("Nest"): title="Find Pip   /   X to carry"
		elif not s.won.has("Clatter"): title="B   Knock Clatter off the drum"
		elif not s.won.has("Summit"): title="Claim the high chime"
		elif s.clock>=0 or s.level==g.plan+1 and not s.won.has("Race"): title="Beat the flume clock!"
		elif not s.won.has("Cage"): title="Slam the cage from above"
		else: title="Collect eight seeds"
		title="%d/4    "%mini(4,s.won.size())+title
	else:
		title=["X   Step into the orchard picture","X   Enter the blue well","X   Open the red door","X   Ring the dawn bell"][g.count/4]
		if g.flare<=0 and not g.end: set_text(line,"SELECT   Chime book")
	if g.end>0:
		set_text(place,"All three chords!")
		set_text(bottom,"")
	else:
		set_text(bottom,g.hint if g.hint and not (s.level and s.won.size()>=4) else title)
	book.visible=Input.is_action_pressed("select")
	if book.visible:
		var lyrics=["Tuck Pip into Nana's nest","Send Clatter over the edge","Ring the summit chime","Beat the clock on the flume","Slam through the cage lid","Gather all eight pink seeds"]
		for i in 6:
			var key=["Nest","Clatter","Summit","Race","Cage","Seed"][i]
			chapters[i].modulate=Color("77ffc3") if s.won.has(key) else Color.WHITE
			set_text(chapters[i],("Done!   " if s.won.has(key) else str(i+1)+"     ")+lyrics[i])
	shade.color=Color(1,0.89,0.62,clampf(g.fade*2,0,1))

