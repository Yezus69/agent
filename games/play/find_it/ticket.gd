extends CanvasLayer

const M := preload("res://kit/items_make.gd")
const L := preload("res://play/find_it/lines.gd")
const INK := Color("162338")
const PAPER := Color("fff3d6")
const WAX := Color("be3449")
const GOLD := Color("ffcb4b")
const SHADOW := Color(0.02, 0.05, 0.09, 0.44)
var card := Control.new()
var g
var title: Font
var font: Font
var clock: Font
var origin := Vector2.ZERO
var status := Vector2.ZERO
var toast := Vector2.ZERO
var prev := ""
var pulse := 0.0
var voices := {}


func _ready():
	layer = 7
	add_child(card)
	card.set_anchors_preset(Control.PRESET_FULL_RECT)
	card.mouse_filter = Control.MOUSE_FILTER_IGNORE
	card.draw.connect(paint)
	font = Lib.font("fonts/lilitaone-regular")
	clock = Lib.font("fonts/archivoblack-regular")
	for name_ in ["chime", "find", "post", "mistake", "talk", "tap", "final"]:
		var a: AudioStreamPlayer
		if name_ == "chime":
			var spatial := AudioStreamPlayer3D.new()
			spatial.unit_size = 16
			spatial.max_distance = 115
			spatial.stream = tune([830, 1245, 988], 0.165)
			voices[name_] = spatial
			add_child(spatial)
		else:
			a = AudioStreamPlayer.new()
			a.stream = tune({"find":[587, 740, 880, 1175], "post":[880, 1175, 1480], "mistake":[246, 185], "talk":[659, 830], "tap":[440, 554], "final":[587, 740, 880, 1175, 1480, 1760, 2349]}[name_], 0.098)
			voices[name_] = a
			add_child(a)


func tune(notes: Array, delay: float) -> AudioStreamWAV:
	var wave := AudioStreamWAV.new()
	wave.format = AudioStreamWAV.FORMAT_16_BITS
	wave.mix_rate = 22050
	var data := PackedByteArray()
	var count := int((notes.size()*delay+0.38)*wave.mix_rate)
	data.resize(count*2)
	for n in notes.size():
		var offset := int(n*delay*wave.mix_rate)
		for k in mini(count-offset, 10300):
			var t := k/22050.0
			var phase: float = TAU*notes[n]*t
			var vol: float = minf(t*240.0, 1.0)*exp(-10.5*t)
			var sample := int(4800*vol*(sin(phase)+0.33*sin(2.01*phase)+0.11*sin(3.94*phase)))
			var at := 2*(offset+k)
			data.encode_s16(at, data.decode_s16(at)+sample)
	wave.data = data
	return wave


func sound(key: String):
	voices[key].play()


func bell(p: Vector3):
	pulse = 1.0
	voices.chime.global_position = p
	sound("chime")


func setup(owner_, face: String, corner: int):
	g = owner_
	title = Lib.font("fonts/"+face)
	origin = Vector2(13 if corner%2 == 0 else 260, 13 if corner < 2 else 382)
	status = Vector2(514 if corner%2 == 0 else 13, 13)
	toast = Vector2(320, 424 if corner < 2 else 336)

	pulse = 0
	prev = ""
	card.queue_redraw()


func _process(dt):
	if not g: return

	pulse = maxf(pulse-dt, 0.0)
	var key := str([ceili(g.clock), g.hint, g.message, g.linger > 0, g.claimed, g.informed, g.depart > 0, Yard.health, Yard.ended, g.lives, g.target.unlocked, pulse > 0])
	if key != prev or pulse > 0 or g.depart > 0:
		prev = key
		card.queue_redraw()


func panel(p: Vector2, w: float, h: float, col: Color, cut := 7.0):
	card.draw_colored_polygon(PackedVector2Array([p+Vector2(cut, 0), p+Vector2(w-cut, 0), p+Vector2(w, cut), p+Vector2(w, h-cut), p+Vector2(w-cut, h), p+Vector2(cut, h), p+Vector2(0, h-cut), p+Vector2(0, cut)]), col)


func text(f: Font, s: String, p: Vector2, size_: int, color: Color, width: float, mid := false):
	var size := size_
	while size > 12 and f.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x > width: size -= 1
	card.draw_string(f, p, s, HORIZONTAL_ALIGNMENT_CENTER if mid else HORIZONTAL_ALIGNMENT_LEFT, width, size, color)


func icon(p: Vector2, name_: String, col: Color, r: float):
	var points := M.shape(name_, r)
	for j in points.size(): points[j] = p+points[j]*Vector2(1, -1)
	card.draw_colored_polygon(points, col)


func paint():
	if not g: return
	var p := origin
	var words: Array = g.objective()
	var accent := Color(L.PAINT[g.tag])
	panel(p+Vector2(2, 4), 367, 85, SHADOW)
	panel(p, 367, 85, INK)
	panel(p+Vector2(3, 3), 361, 79, PAPER)
	var seal := p+Vector2(38, 43)
	card.draw_circle(seal, 30.0, INK)
	card.draw_arc(seal, 26, 0, TAU, 40, GOLD, 1.6, true)
	if g.claimed:
		panel(seal-Vector2(17, 12), 34, 24, PAPER, 2)
		card.draw_polyline(PackedVector2Array([seal+Vector2(-16, -10), seal+Vector2(0, 2), seal+Vector2(16, -10)]), WAX, 3, true)
	elif g.clerk and not g.informed:
		text(clock, "?", seal+Vector2(-18, 11), 32, GOLD, 36, true)
	else: icon(seal, L.BADGES[g.tag], accent, 20.0)
	card.draw_dashed_line(p+Vector2(75, 6), p+Vector2(75, 80), Color("b7a282"), 1.5, 4)
	var h := "%02d / %02d"%[g.index+1, g.trip.size()]
	panel(p+Vector2(84, 7), 71, 20, WAX, 4)
	text(font, h, p+Vector2(86, 22), 15, PAPER, 67, true)
	text(font, g.station.to_upper(), p+Vector2(163, 23), 16, WAX, 194)
	text(title, words[0], p+Vector2(85, 52), 28 if g.route.look in [3, 6, 7] else 25, INK, 273)
	text(font, words[1], p+Vector2(85, 74), 18, Color("3e5366"), 274)
	var s := status
	panel(s+Vector2(2, 3), 113, 65, SHADOW)
	panel(s, 113, 65, INK)
	var secs := maxi(ceili(g.clock), 0)
	var t := "%d:%02d"%[secs/60, secs%60]
	var c := GOLD if secs > 20 else Color("ff6170")
	card.draw_arc(s+Vector2(20, 20), 9, 0, TAU, 24, c, 2.4, true)
	card.draw_polyline(PackedVector2Array([s+Vector2(20, 13), s+Vector2(20, 20), s+Vector2(25, 23)]), c, 2.2, true)
	text(clock, t, s+Vector2(35, 28), 22, PAPER, 73)
	for i in 4:
		icon(s+Vector2(17+19*i, 48), "heart", Color("ff5c70") if Yard.health > (i*0.25+0.001) else Color("475266"), 8)
	text(font, "x"+str(g.lives), s+Vector2(85, 54), 16, PAPER, 26)
	if g.linger > 0 and g.message: banner(g.message, toast-Vector2(0, 43 if g.hint else 0), PAPER, INK)
	if g.hint: banner(g.hint, toast, INK, GOLD)
	if pulse > 0 and g.job == "echo" and not g.claimed and not Yard.feel.get("bare", false):
		var cam: Camera3D = g.cam
		var v: Vector3 = cam.to_local(g.target.position+Vector3.UP)
		var q := Vector2(320+235*clampf(atan2(v.x, -v.z), -1, 1), 234)
		if v.z < -1:
			q = cam.unproject_position(g.target.position+Vector3.UP)
			q = q.clamp(Vector2(37, 142), Vector2(603, 338))
		card.draw_circle(q, 12, INK)
		for i in [0, 1]: card.draw_arc(q, 17+(1-pulse)*24+i*6, 0, TAU, 40, Color(GOLD, pulse), 3, true)
		text(font, "!", q+Vector2(-8, 7), 21, GOLD, 16, true)
	if g.depart > 0:
		var u: float = 1.0-g.depart/0.73
		banner("STAMPED   +1", Vector2(320, 204-u*32), WAX, PAPER)
		if u > 0.72: card.draw_rect(Rect2(0, 0, 640, 480), Color(INK, (u-0.72)/0.28))
	if Yard.ended:
		card.draw_rect(Rect2(0, 0, 640, 480), Color(INK, 0.76))
		banner("BELLPOST", Vector2(320, 188), WAX, PAPER)
		text(clock, "Line complete!" if Yard.ended == 2 else "Out of lives" if g.lives <= 0 else "Train departed", Vector2(40, 264), 39, PAPER, 560, true)
		text(font, "%d of %d stamps collected"%[g.trip.size() if Yard.ended == 2 else g.index, g.trip.size()], Vector2(40, 305), 22, GOLD, 560, true)


func banner(line: String, p: Vector2, bg: Color, fg: Color):
	var w := clampf(font.get_string_size(line, HORIZONTAL_ALIGNMENT_LEFT, -1, 21).x+34, 124, 445)
	panel(p-Vector2(w/2-2, 16), w, 38, SHADOW)
	panel(p-Vector2(w/2, 19), w, 38, bg)
	text(font, line, p+Vector2(-w/2, 7), 21, fg, w, true)
