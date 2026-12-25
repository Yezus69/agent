extends Control
const WHITE=Color("fff2d5")
const GOLD=Color("f2c57b")
const INK=Color("0b0c16")
const DIM=Color("ad7a43")
const TIDE=Color("67f3ef")
const RED=Color("de3833")
const GREEN=Color("6dce98")
const LABELS={
	"Drain":"Drain the blue aisle",
	"Sun":"Find the Sun key",
	"Tide":"Cross to the Tide key",
	"Lock":"Return to the choir lock",
	"Orra":"Silence the stone lord",
	"Chain":"Release the crypt lift",
	"Veyr":"Defeat the regent",
	"Bolt":"Unbolt the great door",
	"Wakefire":"Return to First Vigil"}
const TELLS={"wait":"Delayed cut","hew":"Cleave","rush":"Lunge","toll":"Quake  /  Roll","grasp":"Grasp  /  Flee","sweep":"Sweep  /  Jump","bolt":"Salt dart","hook":"Hook","bite":"Bite"}
var g
var face
var body
var shade
var past:=1.0
var next_point:=Vector3.ZERO
var hint_time:=0.0
var zone:=""
var occupied:=[]

func _ready():
	face=Lib.font("fonts/cinzel-variable")
	body=Lib.font("fonts/lato-regular")
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	var bg=ColorRect.new()
	bg.size=Vector2(640,480)
	shade=ShaderMaterial.new()
	shade.shader=preload("res://play/sunken_crypts/shade.gdshader")
	bg.material=shade
	add_child(bg)
	bg.show_behind_parent=true
	mouse_filter=Control.MOUSE_FILTER_IGNORE

func text(s,x,y,px=18,c=WHITE,align=0,title=false):
	var f=face if title else body
	var width=f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,px).x
	var pos=Vector2(round(x-width*align*0.5),y)
	draw_string_outline(f,pos,s,HORIZONTAL_ALIGNMENT_LEFT,-1,px,4,INK)
	draw_string(f,pos,s,HORIZONTAL_ALIGNMENT_LEFT,-1,px,c)

func line(x,y,w,c,t=1):
	draw_line(Vector2(x,y),Vector2(x+w,y),c,t,true)

func diamond(x,y,r,c):
	var p=Vector2(x,y)
	draw_colored_polygon(PackedVector2Array([p+Vector2.UP*r,p+Vector2.RIGHT*r,p+Vector2.DOWN*r,p+Vector2.LEFT*r]),c)

func bar(x,y,w,h,value,color,after=0.0):
	draw_rect(Rect2(x-2,y-2,w+4,h+4),INK)
	draw_rect(Rect2(x,y,w,h),Color("321d27"))
	if after>value:draw_rect(Rect2(x,y,w*after,h),GOLD)
	draw_rect(Rect2(x,y,w*value,h),color)
	line(x,y+1,w*value,color.lightened(0.4),2)
	line(x,y+h-2,w*value,Color(0,0,0,0.23),3)
	line(x-1,y-2,w+2,DIM)
	line(x-1,y+h+2,w+2,DIM)

func key(x,y,taken,c):
	var p=Vector2(x,y)
	var shade_=c if taken else Color("938571")
	draw_circle(p,14,INK)
	draw_arc(p,13,0,TAU,32,shade_,1.2,true)
	draw_arc(p+Vector2(-3,-4),4,0,TAU,18,shade_,2,true)
	draw_line(p,p+Vector2(7,7),shade_,2,true)
	draw_line(p+Vector2(6,6),p+Vector2(3,9),shade_,2,true)
	if taken: diamond(x+11,y-8,4,c)

func resources(h):
	bar(43,19,180,13,Yard.health,RED,past)
	bar(44,39,144,8,h.wind,GREEN if h.wind>0.18 else GOLD)
	diamond(33,33,26,INK)
	diamond(33,33,24,GOLD)
	diamond(33,33,21,INK)
	draw_arc(Vector2(33,33),12,0,TAU,32,DIM,1.7,true)
	diamond(33,33,11,RED)
	diamond(33,31,6,GOLD)
	for i in 4:
		draw_line(Vector2(73+i*29,39),Vector2(73+i*29,47),Color(INK,0.7),1.5)
	key(248,28,"Sun" in g.done,GOLD)
	key(279,28,"Tide" in g.done,TIDE)
	var p=Vector2(34,441)
	diamond(34,441,29,DIM)
	diamond(34,441,27,INK)
	draw_circle(p+Vector2.DOWN*4,11,WHITE)
	draw_circle(p+Vector2.DOWN*4,9,RED if h.gulps else INK)
	draw_rect(Rect2(29,427,10,10),WHITE)
	draw_rect(Rect2(27,425,14,4),DIM)
	text(str(h.gulps),57,452,25,WHITE,0,true)
	var idx=int(h.glaive)
	text("Glaive" if h.glaive else "Sword",90,443,18,TIDE if h.blessed else GOLD,0,true)
	bar(91,451,68,5,h.edge[idx]/(52.0 if h.glaive else 65.0),WHITE if h.edge[idx]>12 else RED)
	text(str(g.souls),617,455,24,GOLD,2,true)
	diamond(567,447,12,DIM)
	diamond(567,447,9,INK)
	diamond(567,447,5,TIDE)

func battle(e):
	var boss=e.boss
	var p=e.position+Vector3.UP*(e.tall+0.36)
	var wind=e.mode=="wind"
	var accent=Color("ff8169") if e.action in ["grasp","toll"] else GOLD
	if boss:
		text(e.title+("  II" if e.phase else ""),320,391,20,WHITE,1,true)
		bar(89,401,462,10,e.hp/e.full,Color("b8283c"))
		diamond(84,406,6,GOLD)
		diamond(556,406,6,GOLD)
		if wind:
			text(TELLS[e.action],320,448,21,accent,1)
			bar(246,457,148,4,e.age/e.period,accent)
		elif e.vulnerable():text("Exposed",320,451,20,TIDE,1)
	if g.cam.is_position_behind(p):return
	var loc=g.cam.unproject_position(p)
	if g.hero.locked==e:
		var mid=g.cam.unproject_position(p-Vector3.UP*(e.tall*0.44))
		draw_arc(mid,8,0,TAU,20,INK,4,true)
		draw_arc(mid,8,0,TAU,20,WHITE,2,true)
	if not boss and loc.y>85 and loc.y<398:
		loc.x=clampf(loc.x,58,582)
		for pos in occupied:
			if absf(loc.x-pos.x)<102 and absf(loc.y-pos.y)<41:
				loc.y=pos.y-42 if pos.y>156 else pos.y+42
		occupied.append(loc)
		bar(loc.x-35,loc.y,70,5,e.hp/e.full,RED)
		if wind:
			text(TELLS[e.action],loc.x,loc.y-8,17,accent,1)
			line(loc.x-35,loc.y+9,70*e.age/e.period,accent,3)

func strip(s,y,c=WHITE,px=19,title=false):
	var w=clampf((face if title else body).get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,px).x+48,158,622)
	draw_rect(Rect2(320-w*0.5,y-22,w,32),Color(0.024,0.027,0.056,0.86))
	line(320-w/2,y-23,w,DIM)
	line(320-w/2,y+10,w,DIM)
	diamond(320-w/2,y-6,4,GOLD)
	diamond(320+w/2,y-6,4,GOLD)
	text(s,320,y,px,c,1,title)

func landmark():
	for id in g.abbey.rooms:
		var m=g.abbey.rooms[id]
		var offset=g.hero.position-m.p
		if maxf(absf(offset.x),absf(offset.z))>=m.rad: continue
		var part=g.abbey.art.district(id)
		var word={"Wake":"First Vigil","Well":"The Chain Well","Throne":"Chancel of Silt","Fork":"Choir of Keys","Orra":"Hall of the Stone","Hush":"The Hidden Mint","Landing":"Last Vigil"}.get(id,{"deep":"The Ossuary","sun":"Gilt Reliquary","tide":"The Drowned Aisle"}.get(part,""))
		if zone!=word:
			zone=word
		break

func _draw():
	if not g:return
	var h=g.hero
	landmark()
	var death=g.lost>0
	var win=g.win>0 or "Home" in g.done
	shade.set_shader_parameter("injury",maxf(0,h.flash*2.8))
	shade.set_shader_parameter("poison",g.venom*0.44)
	if win or death:
		draw_rect(Rect2(0,0,640,480),Color(0.012,0.02,0.05,0.48))
		text("The Drowned Walk Home" if win else "Lost to the Tide",320,231,33,GOLD if win else Color("ff705b"),1,true)
		line(124,249,392,DIM)
		text("The Door of Names stands open" if win else "%d souls left at your fall"%g.remains,320,278,20,WHITE,1)
		return
	past=move_toward(past,Yard.health,0.033) if past>Yard.health else Yard.health
	resources(h)
	var quest=g.quest()
	var goal=LABELS[quest]
	if g.time<5: goal="Open the Door of Names"
	elif g.buy_flask and g.souls>=6 and quest=="Lock":goal="Trade at the cage or unlock"
	text("The Salt Vow" if g.time<6 else zone,620,26,17,GOLD,2,true)
	text(goal,620,51,19,WHITE,2)
	if not Yard.feel.get("bare",false) and not g.foe:
		if hint_time<g.time:
			var item=g.features[quest].node if quest in g.features else g.lord(quest)
			next_point=Yard._path(item.position,false).next
			hint_time=g.time+0.24
		var to=(next_point-h.position).rotated(Vector3.UP,-h.yaw)
		if to.length()>2.0:
			var p=Vector2(325,33)
			var d=Vector2(to.x,to.z).normalized()
			var normal=Vector2(-d.y,d.x)
			draw_circle(p,17,Color(INK,0.88))
			draw_arc(p,16,0,TAU,32,DIM,1.2,true)
			draw_colored_polygon(PackedVector2Array([p+d*14,p-d*9+normal*7,p-d*4,p-d*9-normal*7]),GOLD)
	var boss=false
	occupied.clear()
	for e in g.enemies:
		if e.awake and not e.dead():
			battle(e)
			if e.boss:boss=true
	if g.timer>0:
		if boss:text(g.message,320,80,17,GOLD,1)
		else:strip(g.message,95,GOLD)
	elif g.venom>0:
		strip("Bitter water",95,Color("c2f775"))
	elif g.time<4:
		strip(LABELS[quest],95,GOLD)
	if not boss:
		if g.nearby:
			var verb=g.features[g.nearby].text
			if g.nearby=="Lock" and ("Sun" not in g.done or "Tide" not in g.done):verb="Inspect the choir lock"
			if g.nearby=="Smith" and h.slots==6:verb="Talk to the founder"
			if g.nearby.ends_with("fire"):
				verb="Rest    /    Up   Hone weapons"
			strip("X    "+verb,397)
		elif h.wind<0.15 and h.strained and g.foe:text("Out of breath",320,410,17,GOLD,1)
		elif Yard.health<0.55 and h.gulps>0:text("Down   /   Drink",320,440,17,WHITE,1)
		elif g.time<8:text("B  Cut       ZR  Heavy       R  Roll       ZL  Guard",320,403,17,WHITE,1)
