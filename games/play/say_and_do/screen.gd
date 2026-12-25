extends CanvasLayer
const INK = Color("17213a")
const PAPER = Color("fff3d5")
const GOLD = Color("ffcb52")
const MINT = Color("62efd2")
var g
var panel
var face
var body
var heart
var styles = {}
var snow = 2

class Board extends Control:
	var screen
	func _draw():
		screen.paint()

func _ready():
	face = Lib.font("lilitaone")
	body = Lib.font("lilitaone")
	heart = Lib.icon("heart")
	panel = Board.new()
	panel.screen = self
	add_child(panel)

func _process(_d):
	if snow>0 and g.town.biome==7:
		snow-=1
		if snow==0:clear_snow()
	panel.queue_redraw()

func clear_snow():
	for t in g.things.values():
		if t.model:
			for mesh in t.node.find_children("*","MeshInstance3D",true,false):
				for i in mesh.mesh.get_surface_count():
					var m=mesh.get_active_material(i)
					if m is ShaderMaterial and m.has_meta("look"):
						var dry=m.duplicate()
						dry.set_shader_parameter("snow",0.0)
						mesh.set_surface_override_material(i,dry)

func box(rect,color,corner=15):
	var key = [color,corner]
	if not styles.has(key):
		var style = StyleBoxFlat.new()
		style.bg_color = color
		style.set_corner_radius_all(corner)
		styles[key] = style
	panel.draw_style_box(styles[key],rect)

func label(x,y,w,line,size,color=PAPER,center=true,font=null):
	var f = font if font else face
	while size>13 and f.get_string_size(line,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x>w:
		size-=1
	panel.draw_string(f,Vector2(x,y),line,HORIZONTAL_ALIGNMENT_CENTER if center else HORIZONTAL_ALIGNMENT_LEFT,w,size,color)

func paint():
	var a = g.town.nearest(g.hero.position)
	box(Rect2(14,14,153,39),INK,19)
	for i in 5:
		var at = Rect2(23+i*23,23,22,22)
		panel.draw_texture_rect(heart,at,false,Color("495069"))
		if Yard.health*5>i:
			panel.draw_texture_rect(heart,at,false,Color("ff5b6c") if Yard.health*5>=i+0.95 else Color("ffae8a"))
	label(137,40,25,str(3-Yard.deaths),20,GOLD)
	box(Rect2(452,14,174,39),INK,18)
	label(459,40,161,"FEAST   "+str(g.job.number-1 if Yard.ended!=2 else g.deck.count)+" / "+str(g.deck.count),22,GOLD)
	box(Rect2(210,14,220,39),INK,19)
	panel.draw_circle(Vector2(232,33),11,Color(a.ink).lightened(0.2))
	label(250,40,165,g.town.title+"  /  "+a.name,20)
	if not Yard.feel.get("bare",false):atlas()
	var t=g.current()
	var j=g.job
	var focus = t.node.position
	var change = t!=g.target
	var where = g.town.nearest(focus)
	var path = g.company.route(a,where)
	var region = where.name
	if where.id!=a.id and path.size()>2 and not Yard.feel.get("bare",false):
		region = "Via "+g.town.nearest(path[2]).name+"  /  "+region if path.size()>4 else region
	var line = j.line
	var prompt = j.hint
	var button = j.button.to_upper()
	if change:
		line = "Pick up the "+t.word+" again."
		prompt = "Pick up"
		button = "X"
	if where.at.y>0 and where.id!=a.id:region+=" (upper)"
	var tag = j.speaker+"   /   " if j.speaker else ""
	var part = "   "+str(j.part)+" of "+str(j.length) if j.length>1 else ""
	var help = ""
	if g.company.started:
		var race = g.company
		var seconds = maxf(0,race.left/race.race_speed+maxf(0,race.wait))
		box(Rect2(184,62,272,31),INK)
		label(188,84,264,"Gull   "+str(ceili(seconds))+"s    /    Hold R to run",20,GOLD)
	elif g.clock<5:
		help="L  Move     R  Sprint     A  Jump"
	if g.near and not g.held:help=g.near.word.capitalize()
	if g.loft_heart.visible and g.loft_heart.position.distance_to(g.hero.position)<4.35:help="Walk into the ladder to climb."
	if g.held:help="Holding  "+g.held.word+"     Y  Throw"
	if j.verb=="wait" and g.elapsed>0:help="Wait   "+str(ceili(1.9-g.elapsed))
	if j.verb=="flip":help="Sizzle!   X  Flip now" if g.heat>=2.6 else "Wait   "+str(ceili(2.6-g.heat))
	if j.verb=="circle":help="Walk close   "+str(g.step_id)+"% around"
	if j.verb=="hide":help="Keep the barrel between you and the rug."
	if j.verb=="through":help="Start from inside Rose."
	for wolf in g.wolves:
		if is_instance_valid(wolf) and not wolf.dead and wolf.position.distance_to(g.hero.position)<4.0:
			help="Wolf!    A  Jump" if g.held else "Wolf!    B  Punch     A  Jump"
	if g.fade>0:help=g.feedback
	if help and not Yard.ended:
		var w = clampf(face.get_string_size(help,0,-1,22).x+36.0,88,535)
		box(Rect2(320-w/2,355,w,35),INK,17)
		label(320-w/2,380,w,help,22,(MINT if g.happy else Color("ff8498")) if g.fade>0 else PAPER)
	box(Rect2(14,403,612,69),Color("080f21bb"),17)
	box(Rect2(14,398,612,69),INK,17)
	panel.draw_circle(Vector2(55,435),26,Color("995b37"))
	panel.draw_circle(Vector2(55,432),26,GOLD)
	label(31,442,48,button if button else "GO",28,INK)
	var context = tag+region+"   /   "+prompt+part
	label(95,421,510,context.to_upper(),19,MINT,false)
	if body.get_string_size(line,0,-1,25).x<590:
		label(94,452,515,line,26,PAPER,false,body)
	else:
		var n = line.rfind(" ",40)
		label(95,440,510,line.left(n),20,PAPER,false,body)
		label(95,460,510,line.substr(n+1),20,PAPER,false,body)
	if not Yard.feel.get("bare",false) and not Yard.ended:
		var spot = focus+Vector3.UP*(t.size.y+0.22)
		var point = g.camera.unproject_position(spot)
		if t.truth.visible and point.y>(114 if g.company.started else 83) and point.y<355 and point.x>15 and point.x<625 and g.gap(t)>1.65 and (j.verb not in ["return","race","touch","look","take","open","sit","go"] or g.age>14):
			diamond(point+Vector2(0,sin(g.clock*4)*4))
	if Yard.ended:
		box(Rect2(75,172,490,132),INK,26)
		label(90,231,460,"FEAST TIME!" if Yard.ended==2 else "THE BELL FELL SILENT",47,GOLD)
		label(90,273,460,"You beat the gull!" if Yard.ended==2 else g.feedback,26,PAPER)

func diamond(o):
	panel.draw_colored_polygon(PackedVector2Array([o,o+Vector2(-12,-15),o+Vector2(12,-15)]),INK)
	panel.draw_colored_polygon(PackedVector2Array([o+Vector2(0,-4),o+Vector2(-10,-17),o+Vector2(10,-17)]),GOLD)

func atlas():
	var scale = 24.0
	var first = Vector3.ZERO
	var last = Vector3.ZERO
	for room in g.town.rooms:
		first = first.min(room.cell)
		last = last.max(room.cell)
	var center = (first+last)*0.5
	var m = Vector2(559,122)
	var y = -g.camera.yaw
	var v = func(pos):return m+Vector2(pos.x-center.x,pos.z-center.z).rotated(-y)*scale
	panel.draw_circle(m,58,Color("111a32ad"),true,-1,true)
	for link in g.town.links:
		panel.draw_line(v.call(link[0].cell),v.call(link[1].cell),Color("ffffff88"),3,true)
	for b in g.town.rooms:
		var o = v.call(b.cell)
		if b.id==g.town.nearest(g.current().node.position).id:panel.draw_circle(o,10,GOLD,false,3,true)
		panel.draw_circle(o,6,Color(b.ink).lightened(0.2),true,-1,true)
	var z = v.call(g.hero.position/g.town.unit)
	panel.draw_colored_polygon(PackedVector2Array([z+Vector2(0,-10),z+Vector2(6,5),z,z+Vector2(-6,5)]),Color.WHITE)
