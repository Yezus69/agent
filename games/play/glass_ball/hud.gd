extends Control
const INK := Color("102444")
const GOLD := Color("ffca4a")
const WHITE := Color("fff9e3")
const JADE := Color("60f4d1")
const RED := Color("ff6352")
const FILL := Color("102444ec")
const SHADE := Color("04132772")
var g
var face: Font
var title: Font
var styles := {}

func _init(game):
	g = game
	title = Lib.font("fonts/lilitaone-regular")
	face = Lib.font("fonts/archivoblack-regular")
	mouse_filter = Control.MOUSE_FILTER_IGNORE

func panel(x,y,w,h,c,stroke := Color.TRANSPARENT,rad := 16):
	var key := [c,stroke,rad]
	if not styles.has(key):
		var box := StyleBoxFlat.new()
		box.bg_color = c
		box.border_color = stroke
		box.set_border_width_all(2 if stroke.a>0 else 0)
		box.set_corner_radius_all(rad)
		styles[key] = box
	draw_style_box(styles[key], Rect2(x,y,w,h))

func label(s: String,x,y,size,c:=WHITE,outline:=0,bold:=false):
	var f := face if bold else title
	var p := Vector2(x,y)-Vector2(roundf(f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x*.5),0)
	if outline: draw_string_outline(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,size,outline,INK)
	draw_string(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,size,c)

func star(p: Vector2,r,c,n:=8):
	var a := PackedVector2Array()
	for i in n*2:
		a.append(p+Vector2.from_angle(i*PI/n)*r*(.64 if i%2 else 1.0))
	draw_colored_polygon(a,c)

func diamond(p: Vector2,r,c):
	draw_colored_polygon(PackedVector2Array([p-Vector2(r,0),p-Vector2(0,r),p+Vector2(r,0),p+Vector2(0,r)]),c)

func _draw():
	if g.flash>0:
		draw_rect(Rect2(0,0,640,480),Color(1,.1,0,g.flash*.5))
		draw_rect(Rect2(0,0,640,480),Color(1,.13,.07,g.flash*2.4),false,34)
	var table: bool = g.level==5
	panel(15,16,128,46,SHADE)
	panel(14,12,128,46,FILL,WHITE,22)
	star(Vector2(38,35),23,INK)
	star(Vector2(38,35),20,GOLD)
	draw_circle(Vector2(38,35),9,Color("ff8226"))
	draw_circle(Vector2(38,35),7,WHITE)
	label("%d / %d" % ([g.round_no,2] if table else [mini(g.have,g.need),g.need]),95,44,26,GOLD if g.opened or table else WHITE)
	panel(506,16,121,46,SHADE)
	panel(505,12,121,46,FILL,WHITE,22)
	var secs := maxi(0,ceili(g.time_left))
	draw_circle(Vector2(530,35),12,GOLD)
	draw_circle(Vector2(530,35),9,INK)
	draw_line(Vector2(530,35),Vector2(530,28),WHITE,2,true)
	draw_line(Vector2(530,35),Vector2(530,35)+Vector2.from_angle(g.clock*PI-1.57)*8,GOLD,2,true)
	label("%d:%02d" % [secs/60,secs%60],579,44,26,RED if secs<40 else WHITE)
	label(g.track.title,320,34,28,WHITE,7)
	for j in 5:
		diamond(Vector2(272+24*j,51),8,INK)
		diamond(Vector2(272+24*j,51),5,JADE if j<g.level else (GOLD if j==g.level else Color("7183a0")))
	var hp: float = Yard.health
	panel(11,415,143,56,FILL,WHITE,17)
	diamond(Vector2(33,435),13,Color("6ecffc"))
	diamond(Vector2(33,435),7,WHITE)
	draw_line(Vector2(32,452),Vector2(32,461),JADE,3)
	label("B",33,462,15,JADE,3)
	for j in 4:
		panel(51+j*23,426,21,15,Color("30496b"),Color.TRANSPARENT,4)
		var fill := clampf(hp*4-j,0,1)
		if fill>0:
			panel(51+j*23,426,21*fill,15,RED if hp<.3 else Color("75dfff"),Color.TRANSPARENT,4)
			draw_line(Vector2(54+j*23,429),Vector2(54+j*23+13*fill,429),Color("ffffff90"),2)
	panel(51,451,90,9,Color("30496b"),Color.TRANSPARENT,4)
	if g.player.power>.01:
		panel(51,451,g.player.power*90,9,JADE if g.player.power>.2 else RED,Color.TRANSPARENT,4)
	var weight: int = g.player.weight
	var mode := "HEAVY" if weight==1 else ("LIGHT" if weight==-1 else "GLASS")
	if g.level >= 2:
		panel(510,426,118,40,FILL,GOLD,18)
		draw_circle(Vector2(531,446),12,WHITE)
		label("X",531,453,19,INK)
		label(mode,581,453,18,RED if weight==1 else JADE)
	else:
		panel(510,426,118,40,FILL,WHITE,18)
		draw_circle(Vector2(531,446),12,JADE)
		label("A",531,453,19,INK)
		label("HOP",580,453,20,WHITE)
	if g.level in [2,3,4]:
		panel(15,60,126,26,FILL,Color.TRANSPARENT,12)
		label("Bell",44,79,17,JADE if g.spun else WHITE)
		diamond(Vector2(70,73),4,GOLD)
		label("Latch",103,79,17,JADE if g.latched else WHITE)
		if g.power>0 and not g.latched:
			panel(255,393,130,14,INK,WHITE,7)
			panel(259,397,122*g.power,6,GOLD,Color.TRANSPARENT,3)
	var line := task()
	var w := clampf(title.get_string_size(line,HORIZONTAL_ALIGNMENT_LEFT,-1,20).x+40,145,338)
	panel(326-w/2,426,w,40,FILL,Color("ebecddbb"),18)
	label(line,326,453,20,WHITE)
	if g.note_time>0 and g.message!="":
		label(g.message,320,110,26,RED if g.flash>0 else GOLD,7)
	elif g.timer<3.9 and not table:
		label(["Light five mills. Win the duel!","Ice slides   /   Water drifts","X   Change weight","Beat Copper to earn 15s!","Outrun the millstone!"][g.level],320,79,20,GOLD,5)
	if not Yard.feel.get("bare",false) and not Yard.ended:
		pointer(g.foe if table else g.goal.node)
	if Yard.ended:
		draw_rect(Rect2(0,0,640,480),Color("0c113863"))
		panel(91,150,458,166,FILL,GOLD,30)
		star(Vector2(320,155),33,GOLD)
		star(Vector2(320,155),22,WHITE)
		label("DAYBREAK!" if Yard.ended==2 else "TIME IS UP",320,236,46,GOLD)
		label("Five mills alight   /   Two ring-outs" if Yard.ended==2 else "%d mills lit" % g.level,320,277,22)

func pointer(node: Node3D):
	var d: Vector3 = node.position-g.player.position
	if d.length() < 4: return
	var where: Vector2 = g.cam.unproject_position(node.position+Vector3.UP)
	if not g.cam.is_position_behind(node.position) and Rect2(30,65,580,335).has_point(where): return
	var angle := atan2(d.dot(g.cam.basis.x),-d.dot(g.cam.basis.z))
	var to := Vector2(sin(angle),-cos(angle))
	var pos := Vector2(320,238)+Vector2(282,151)*to
	draw_circle(pos,18,INK)
	var side := to.orthogonal()*9
	draw_colored_polygon(PackedVector2Array([pos+12*to,pos-8*to+side,pos-5*to,pos-8*to-side]),GOLD)

func task() -> String:
	if g.level==5:
		if g.wave>=0 and g.wave<5 and not g.bounced: return "A   Hop the shock ring"
		if g.action=="warn": return "Dodge the charge!"
		if g.armor>0: return "Ram the gold guards"
		if g.action=="rest": return "Ram the pearl now!"
		return "Push the pearl over the rim"
	if g.opened: return "Return to the sun arch"
	var f: Dictionary = g.player.floor_info
	if f and f.i>=12 and f.i<=18: return "A   Hop the red hurdle"
	if not g.spun and (g.goal.kind=="vane" or g.player.position.distance_to(g.vane.position)<16): return "Fly light under the bell"
	if not g.latched and (g.goal.kind=="plate" or g.player.position.distance_to(g.plate.position)<18): return "Stay heavy on the latch"
	if g.level==4 and g.action=="chase": return "Dodge the millstone!"
	if g.level==3 and g.action=="race" and f and f.i<144:
		return "Copper leads" if g.track.lines[f.i].s+3<g.race else "Beat Copper to the arch"
	if f and f.type=="water" and g.player.weight==1: return "X   Light glass floats!"
	if f and f.type=="wind" and g.level>=2: return "Fly light in the wind"
	if f and f.type=="climb": return "Get a run-up!"
	if f and f.i>=31 and f.i<=39: return "Fluted rail   /   Shortcut"
	if g.level==0 and g.timer<2.9: return "Roll through the suns"
	if g.level==0 and g.timer<5.0: return "B   Hold to brake"
	if g.level==0 and g.timer<10.0: return "Right stick   /   Look around"
	return "Gather suns for the arch"
