extends Control

const MILK = Color("fff4d9")
const INK = Color("152f39")
const DARK = Color("122b35ed")
const BERRY = Color("f76e51")
const SUN = Color("ffd05c")
const MINT = Color("7be6b3")
const SHADOW = Color("160e223e")
var g
var title
var small
var pen
var flip: bool
var palette: Color
var styles := {}

func init(game):
	g=game
	title=Lib.font("fonts/"+["lilitaone-regular","carterone","archivoblack-regular","jersey10-regular","audiowide-regular","boogaloo-regular"][g.theme])
	small=Lib.font("fonts/lilitaone-regular")
	pen=Lib.font("fonts/patrickhand-regular")
	palette=[SUN,Color("fda77c"),Color("abecff"),Color("ff986e"),Color("b8b8ff"),Color("bcdf84")][g.theme]
	flip=g.loadout%2==1
	mouse_filter=MOUSE_FILTER_IGNORE

func pill(x,y,w,h,c,r=13):
	var key=[c,r]
	if not styles.has(key):
		var a = StyleBoxFlat.new()
		a.bg_color=c
		a.set_corner_radius_all(r if g.theme!=3 else 2)
		a.corner_detail=6
		styles[key]=a
	draw_style_box(styles[key],Rect2(x,y,w,h))

func word(text,x,y,size,col,font=null,cap=500,center=false):
	if not font:font=small
	var width = font.get_string_size(text,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x
	if width>cap:
		size=int(size*cap/width)
		width=font.get_string_size(text,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x
	draw_string(font,Vector2(roundf(x-width*.5 if center else x),y),text,HORIZONTAL_ALIGNMENT_LEFT,-1,size,col)

func clock_icon(at):
	draw_circle(at,10,palette)
	draw_polyline(PackedVector2Array([at-Vector2(0,6),at,at+Vector2(5,2)]),INK,2,true)

func sun(at,c):
	draw_circle(at,8,c)
	for i in 8:
		var d=Vector2.from_angle(i*PI*.25)
		draw_line(at+d*10,at+d*14,c,2.4,true)

func _draw():
	if not g or not g.focus:return
	if Yard.ended:
		pill(85,169,470,132,DARK,21)
		var win = Yard.ended==2
		word("Morning made!" if win else "Shift ended",320,226,38,palette,title,420,true)
		word("%d of %d jobs   /   %s family" % [g.completed,g.jobs.size()-2,g.family],320,268,23,MILK,small,415,true)
		return
	var job=g.jobs[g.active]
	var f=g.focus
	var x=302 if flip else 14
	var y=14
	var tx=14 if flip else 494
	var left = maxi(0,ceili(g.limit-g.day))
	var last=g.jobs.size()-2
	pill(x,y+3,324,72,SHADOW)
	pill(x,y,324,72,DARK)
	draw_circle(Vector2(x+28,y+28),18,palette)
	sun(Vector2(x+28,y+28),INK)
	word("%s  /  %d OF %d" % [g.family.to_upper(),g.completed,last],x+55,y+23,16,palette)
	var line = job.title
	if g.active==0:line="Read the fridge list" if not g.tasks.alt else "Check the fridge list"
	word(line,x+54,y+50,24,MILK,title,258)
	var w = 292.0/job.steps.size()
	for i in job.steps.size():
		pill(x+16+i*w,y+60,w-3,5,MINT if i<job.i else (palette if i==job.i else Color("557078")),2)
	pill(tx,17,132,63,SHADOW)
	pill(tx,14,132,63,DARK)
	clock_icon(Vector2(tx+21,33))
	word("%d:%02d" % [left/60,left%60],tx+40,42,25,MILK if left>60 else BERRY)
	for i in 5:
		pill(tx+13+i*22,54,18,10,MINT if Yard.health>(.2*i) else Color("754849"),4)
	for i in 2:
		if i==0:
			var text = g.here.to_upper()
			pill(tx,84,132,25,DARK,8)
			word(text,tx+66,102,16,MILK,small,117,true)
		var p=g.hands[i]
		if not p:continue
		var a=11 if i==0 else 487
		pill(a,434,142,34,DARK,11)
		word("L" if i==0 else "R",a+16,457,19,palette)
		word(p.name,a+39,457,19,MILK,small,95)
	var center=Vector2(320,240)
	var ready=f.get("ready",false)
	draw_circle(center,4,INK)
	draw_circle(center,2.5,MILK)
	if ready:draw_arc(center,10,0,TAU,25,MINT,2,true)
	var seeking=f.verb.begins_with("Find ")
	if not Yard.feel.get("bare",false) and (not seeking or f.has("via") or Yard.hard<.4):
		var target:Vector3=f.get("via",f.pos)
		var loc = g.cam.to_local(target)
		var pos = g.cam.unproject_position(target) if loc.z<-.05 else Vector2(-80 if loc.x<0 else 720,240)
		var inset=pos.x>25 and pos.x<615 and pos.y>133 and pos.y<369
		if inset:pos.y-=26.0+2.0*sin(g.day*4)
		var aim = pos.clamp(Vector2(26,112),Vector2(614,357))
		if (aim-center).length()>21:
			var rot=(pos-aim).angle() if aim!=pos else PI*.5
			draw_circle(aim,11,DARK)
			draw_colored_polygon(PackedVector2Array([aim+Vector2(8,0).rotated(rot),aim+Vector2(-5,7).rotated(rot),aim+Vector2(-5,-7).rotated(rot)]),MINT if ready else palette)
	var hint=f.verb
	var button=f.button.to_upper()
	if f.op=="take":button="L/R" if g.hands.count(null)==2 else button
	if f.op=="wait":button="..."
	var room=f.site.room
	var sub=room+"   /   "+f.site.id
	if g.active==0:sub=g.BODIES[g.loadout][0]+"   /   "+room
	if seeking:sub=room+"   /   "+("search drawers" if f.site.type=="drawer" else "check cabinets")
	if f.site.type=="door":sub=f.site.id
	if g.inspect!="" and not ready:
		hint=g.inspect
		sub="INSPECT"
		button="L/R"
	var span=clampf(small.get_string_size(hint,HORIZONTAL_ALIGNMENT_LEFT,-1,22).x+96,214,351)
	pill(320-span*.5,370,span,57,SHADOW)
	pill(320-span*.5,367,span,57,DARK)
	pill(330-span*.5,377,46,36,MINT if ready else palette,11)
	word(button,353-span*.5,403,20,INK,small,41,true)
	word(sub.to_upper(),385-span*.5,387,15,palette,small,span-72)
	word(hint,385-span*.5,412,22,MILK,small,span-74)
	if not g.hands[0] and not g.hands[1] and g.day<17:
		pill(194,436,252,29,DARK,12)
		word("SELECT   Hold for your list",320,456,17,MILK,small,233,true)
	if g.until>g.day or f.op=="wait" or job.burn>0 or g.warn:
		var status=g.message
		var color=MINT
		if g.warn and g.until<=g.day:
			status=g.warn
			color=SUN
		if f.op=="wait":
			status="Wait   %.1f s" % maxf(.0,job.due-g.day)
			color=palette
		elif job.burn>0:
			status="HOT   %.1f s" % maxf(.0,job.burn-g.day)
			color=BERRY
		pill(190,316,260,33,color,13)
		word(status,320,339,20,INK,small,246,true)
	if g.day<.8 and g.active==0:
		word("Half Past Honey",320,135,26,Color("12343879"),title,270,true)
		word("Half Past Honey",320,133,26,MILK,title,270,true)
	if g.scene_request>g.day:
		pill(116,111,408,46,DARK,13)
		word("Gran asks for help",320,142,23,SUN,title,383,true)
	if g.reading>.05 or g.active>0 and g.day<g.note_until:
		list_card()

func list_card():
	var h=110+30*(g.jobs.size()-2)
	var y=240-h*.5
	pill(126,y+7,388,h,SHADOW)
	pill(126,y,388,h,MILK)
	pill(265,y-7,110,19,palette,2)
	word("The "+g.family+" morning",320,y+41,28,INK,pen,350,true)
	for i in range(1,g.jobs.size()-1):
		var job=g.jobs[i]
		var ty=y+48+i*30
		var done=job.i==job.steps.size()
		draw_line(Vector2(152,ty+5),Vector2(490,ty+5),Color("d6d4bb"),1)
		if i==g.active:pill(146,ty-23,348,28,palette,6)
		var col=Color("428572") if done else INK
		draw_rect(Rect2(158,ty-16,15,15),col,false,2)
		if done:draw_polyline(PackedVector2Array([Vector2(160,ty-11),Vector2(166,ty-4),Vector2(177,ty-19)]),col,3)
		word(job.title,188,ty,23,col,pen,288)
		if done:draw_line(Vector2(186,ty-8),Vector2(450,ty-11),col,2)
	word("Y    Next job      /      Hold B    Drop",320,y+h-18,18,INK,small,365,true)

