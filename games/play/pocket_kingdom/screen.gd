extends Control

var g
var font
var chunky
var spoon
var coin
var heart
var bubble:=StyleBoxFlat.new()
const SHADE:=Color("33152e")
const LIGHT:=Color("fff1b9")
const GOLD:=Color("ffdc35")
const MINT:=Color("9dfcde")
var old:=[]
var obj:=""

func _ready():
	z_index=5
	font=g.art.font
	chunky=g.art.chunky
	spoon=g.art.tex("spoon")
	heart=g.art.tex("heart")
	coin=g.art.tex("coin")
	bubble.bg_color=Color("32204dea")
	bubble.set_corner_radius_all(19)
	bubble.set_border_width_all(4)
	bubble.border_color=Color("ffde8b")
	bubble.shadow_color=Color("2f1127a1")
	bubble.shadow_size=4
	bubble.shadow_offset=Vector2(1,4)

func _physics_process(_dt):
	if g.frames%3: return
	var current:=[g.mode,g.choice,g.task,g.spoons,g.coins,Yard.health,Yard.deaths,g.explain,g.note if g.note_time>0 else "",int(g.flash*10) if g.flash>0 else 0,int(g.hero.breath*20),Yard.ended]
	obj=g.home.objective() if not g.land else g.land.objective()
	current.append(obj)
	if g.mode=="play" and g.task==6:
		current.append([g.near(g.land.chief.origin,10,4),roundi(g.land.chief.swing*4),g.land.chief.hearts])
	if current!=old:
		old=current
		queue_redraw()

func word(p:Vector2,s:String,sz:int,c:=Color.WHITE,f=null,align:=0,max_w:=610):
	if not f: f=font
	var n:=sz
	var w:float=f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,n).x
	while w>max_w and n>13:
		n-=1
		w=f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,n).x
	p.x-=w*align*0.5
	p=p.round()
	draw_string_outline(f,p+Vector2(1,3),s,HORIZONTAL_ALIGNMENT_LEFT,-1,n,8,Color("21132acf"))
	draw_string_outline(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,n,7,SHADE)
	draw_string(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,n,c)

func icon(t,x,y,size,mod:=Color.WHITE):
	draw_texture_rect(t,Rect2(x,y,size,size),false,mod)

func _draw():
	if not g or not font: return
	if g.flash>0:
		draw_rect(Rect2(0,0,640,480),Color(1,0.12,0.06,g.flash*0.75),false,25)
	for i in 5:
		var q:=clampf(Yard.health*5-i,0,1)
		icon(heart,13+i*32,11,37,Color("462245c9") if q==0 else Color.WHITE.lerp(Color("452341"),1-q))
	icon(coin,251,9,39)
	word(Vector2(299,42),"%02d"%g.coins,32,GOLD,chunky)
	icon(spoon,471,5,49)
	word(Vector2(526,43),"%d/%d"%[g.spoons,g.total],34,LIGHT,chunky)
	if g.hero.breath<0.99:
		draw_rect(Rect2(18,57,155,11),SHADE)
		draw_rect(Rect2(20,59,151*g.hero.breath,7),MINT)
	elif Yard.deaths>0: word(Vector2(18,70),"%d tries"%(9-Yard.deaths),19,LIGHT)
	if g.home and g.mode=="home" and g.spoons==g.total and g.cook<3:
		word(Vector2(320,87),"   ".join(g.recipe.map(func(i):return g.VEG[i])),22,LIGHT,null,1)
	if g.mode in ["menu","leave"]:
		var yes:bool=g.mode=="menu"
		draw_style_box(bubble,Rect2(42,254,556,205))
		var title:String=g.JOBS[g.choice] if yes else "Leave this country?"
		word(Vector2(320,299),title,32,GOLD,chunky,1,526)
		var line:String=g.BRIEF[g.choice] if yes else "You can try again from home. Your spoons and berries are safe."
		draw_multiline_string(font,Vector2(64,339),line,HORIZONTAL_ALIGNMENT_CENTER,512,23,2,Color.WHITE)
		word(Vector2(320,433),"A  Start      Y  Next      B  Exit" if yes else "A  Home      B  Stay",23,MINT,null,1)
		word(Vector2(320,101),g.TITLES[g.land.kind],29,LIGHT,chunky,1)
		return
	if g.mode=="play" and g.task==6 and g.near(g.land.chief.origin,10,4):
		var chief=g.land.chief
		if chief.held:
			draw_rect(Rect2(160,69,320,21),SHADE)
			draw_rect(Rect2(163,72,clampf(absf(chief.swing)*26.2,1,314),15),GOLD if absf(chief.swing)>6 else MINT)
		else:
			word(Vector2(320,89),"The Glutton   x%d"%chief.hearts,23,GOLD,chunky,1)
	if g.mode=="award" or g.mode=="finish" or Yard.ended:
		var finish:bool=g.mode=="finish"
		word(Vector2(320,97),"SUPPER'S ON!" if finish else "OUT OF TRIES" if Yard.ended==1 else "GOLDEN SPOON!",35,GOLD,chunky,1)
		if g.land and g.task>=0: word(Vector2(320,399),g.JOBS[g.task],30,LIGHT,null,1)
		return
	if g.note_time>0 and g.explain=="": word(Vector2(320,371 if g.mode=="home" else 103),g.note,26,LIGHT,chunky,1,500)
	if g.explain!="": word(Vector2(320,394),g.explain,26,MINT,null,1)
	if obj!="":
		word(Vector2(20,455),obj,26,Color("fff4cf"),null,0,553)

