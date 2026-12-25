extends CanvasLayer

const INK := Color("241937")
const INK2 := Color("352857")
const CREAM := Color("fff2d1")
const GOLD := Color("ffce46")
const RED := Color("fe4762")
const MINT := Color("7efae1")
const M = preload("res://kit/items_make.gd")
var g
var font:Font
var c:Control
var styles:={}
var star:=PackedVector2Array()
var heart:=PackedVector2Array()
var old_health:=1.0
var hurt:=0.0

func setup(game):
	g=game
	if Lib.dark:return
	c=Control.new()
	add_child(c)
	c.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	font=Lib.font("fonts/lilitaone-regular")
	for p in M.star(1.0,.56):star.append(Vector2(p.x,-p.y))
	for p in M.heart(1.0):heart.append(Vector2(p.x,-p.y))
	c.draw.connect(draw)

func _process(d):
	if c:
		if old_health>Yard.health:hurt=.35
		old_health=Yard.health
		hurt=maxf(0,hurt-d)
		c.queue_redraw()

func say(p:Vector2,t:String,s:int,col:=CREAM,wide:=-1):
	if wide>0:
		while font.get_string_size(t,HORIZONTAL_ALIGNMENT_LEFT,-1,s).x>wide and s>13:
			s-=1
	c.draw_string(font,p,t,HORIZONTAL_ALIGNMENT_CENTER if wide>0 else HORIZONTAL_ALIGNMENT_LEFT,wide,s,col)

func panel(rect:Rect2,fill:Color,rad:int,trim:=INK):
	var key:=[fill,rad,trim]
	if not styles.has(key):
		var b:=StyleBoxFlat.new()
		b.bg_color=fill
		b.border_color=trim
		b.set_border_width_all(3)
		b.set_corner_radius_all(rad)
		b.shadow_size=2
		b.shadow_offset=Vector2(0,2)
		b.shadow_color=Color(0.05,0,0.08,.54)
		styles[key]=b
	c.draw_style_box(styles[key],rect)

func shape(pts:PackedVector2Array,p:Vector2,size:float,color:Color,angle:=0.0,edge:=2.0):
	c.draw_set_transform(p,angle,Vector2.ONE*size)
	c.draw_colored_polygon(pts,color)
	var loop:=pts.duplicate()
	loop.append(pts[0])
	c.draw_polyline(loop,INK,edge/size,true)
	c.draw_set_transform(Vector2.ZERO)

func draw():
	if hurt>0:
		c.draw_rect(Rect2(0,0,640,480),Color(1,.03,.08,hurt*.72),false,20)
	
	panel(Rect2(13,12,154,40),INK2,18)
	for i in 5:
		var v:=Vector2(32+i*29,32)
		var health:=clampf(Yard.health*5-i,0,1)
		shape(heart,v,13,Color("5f4c77").lerp(RED,health),0,2.2)
		if health>0:
			c.draw_circle(v-Vector2(5,4),2.8,CREAM,true,-1,true)
	panel(Rect2(438,12,72,39),INK2,17)
	c.draw_circle(Vector2(455,31),11,GOLD,true,-1,true)
	c.draw_arc(Vector2(455,31),7,0,TAU,20,Color("df7722"),2,true)
	say(Vector2(466,39),str(g.coins),21,CREAM,38)
	panel(Rect2(517,12,110,39),INK2,17)
	shape(star,Vector2(535,31),20,GOLD,-.18,2.5)
	say(Vector2(553,39),str(g.stars)+" / "+str(g.need),22,CREAM,66)
	if g.finished>0:
		panel(Rect2(105,130,430,100),CREAM,24)
		say(Vector2(123,178),g.title,37,INK,394)
		say(Vector2(123,209),g.tip,24,INK2,394)
		return
	if g.hero.mode=="dead":
		panel(Rect2(196,164,248,58),INK,17,GOLD)
		say(Vector2(201,203),"Out of spring!",29,CREAM,238)
		return
	if Input.is_action_pressed("start") and not g.final:
		album()
		return
	if g.duration>0.0:
		panel(Rect2(152,67,336,43),INK2,18,GOLD)
		say(Vector2(159,97),g.flash,23,GOLD,322)
	if not g.final:
		var trim:Color=g.active.hue if g.active else GOLD
		var size:=clampf(font.get_string_size(g.tip,HORIZONTAL_ALIGNMENT_LEFT,-1,20).x+65,355,572)
		var x:float=320-size/2
		panel(Rect2(x,403,size,65),CREAM,16)
		panel(Rect2(x+14,387,size-28,39),INK2,13)
		shape(star,Vector2(x+19,403),22,trim,.12)
		say(Vector2(x+43,413),g.title,22,CREAM)
		var right:String = g.count if g.count else (g.scene if g.active else "MIDNIGHT TOYS")
		say(Vector2(x+size-158,413),right,17,trim,135)
		say(Vector2(x+12,453),g.tip,20,INK,int(size)-24)
		if g.retreat>0 and g.active:
			panel(Rect2(228,330,184,40),INK2,15)
			say(Vector2(239,357),"Return to shop",19,CREAM,162)
			c.draw_line(Vector2(243,366),Vector2(243+154*minf(1,g.retreat/.85),366),MINT,4)
		if not Yard.feel.get("bare",false) and g.duration<=0:pointer()
	elif g.duration<=0:
		panel(Rect2(117,61,406,36),INK2,14)
		say(Vector2(122,86),g.tip,19,CREAM,396)
	if g.hero.breath<.98:
		c.draw_arc(Vector2(320,333),22,0,TAU*g.hero.breath,32,MINT,6,true)

func pointer():
	var p:Vector3=g.target+Vector3.UP*1.9
	var rel:Vector3=g.cam.to_local(p)
	var v:=Vector2(rel.x,-rel.y)
	if rel.z<-.1:v=g.cam.unproject_position(p)-Vector2(320,240)
	elif rel.x==0:v.x=1.0
	if absf(v.x)<280 and absf(v.y)<130 and rel.z<0:return
	if g.active and g.active.orbit:v.y=clampf(v.y,-80,80)
	var scale:=maxf(absf(v.x)/285,absf(v.y)/125)
	var at:=Vector2(320,221)+v/maxf(.001,scale)
	c.draw_set_transform(at,v.angle())
	var ar:=PackedVector2Array([Vector2(-9,-11),Vector2(14,0),Vector2(-9,11),Vector2(-5,0),Vector2(-9,-11)])
	c.draw_colored_polygon(ar,GOLD)
	c.draw_polyline(ar,INK,3.2,true)
	c.draw_set_transform(Vector2.ZERO)

func album():
	panel(Rect2(63,67,514,361),INK2,24,GOLD)
	var w=g.active
	say(Vector2(70,111),g.scene,33,GOLD,500)
	c.draw_line(Vector2(91,128),Vector2(550,128),CREAM,2.0)
	if w:
		var names=[w.trial.NAMES[w.kind],w.errand.LABELS[w.kind],w.SLEEPER[w.kind],w.PEAK[w.kind],"Shop song"]
		var actions=["Run around the planet",["Bring the chicks home","Clear the dice circles","Topple the towers","Find the pearls","Ride the mail car","Light the lanterns","Serve three cakes"][w.kind],"Defeat the sleeper","Reach the high star","Play the hoop code"]
		for i in 5:
			var y:int=163+i*45
			shape(star,Vector2(109,y-7),16,GOLD if i in w.got else Color("695885"))
			say(Vector2(130,y),names[i],21,CREAM)
			say(Vector2(336,y),actions[i],18,MINT)
		say(Vector2(70,403),"Hold Select to return to the shop",21,CREAM,500)
	else:
		for i in g.toys.size():
			var toy=g.toys[i]
			var y:int=163+i*39
			shape(star,Vector2(109,y-7),15,toy.hue)
			say(Vector2(135,y),g.NAMES[toy.kind],21,CREAM)
			say(Vector2(315,y),"%d / 5" % toy.got.size(),19,GOLD)
			say(Vector2(406,y),"Song  %d %d %d" % toy.chime.code if g.stars>=g.PRICE[i] else "Needs %d" % g.PRICE[i],21,MINT)
		say(Vector2(70,403),"Return with %d stars and beat the clock eater" % g.need,20,CREAM,500)
