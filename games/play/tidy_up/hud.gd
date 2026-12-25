extends CanvasLayer
## What the robot shows on its inner screen: the list, the battery, the owner's trust, what each hand would do now, who says what.

const Build := preload("res://play/tidy_up/build.gd")
var game
var page: Control
var hand: Font
var tech: Font
var pics := {}
var t := 0.0


func _init(g) -> void:
	game = g
	layer = 20


func _ready() -> void:
	if not Build.seen:
		return
	hand = _bold(Lib.font("patrickhand"), 0.7)
	tech = _bold(Lib.font("fredoka"), 0.55)
	for k in ["heart", "power-lightning", "keys", "speaker"]:
		pics[k] = Lib.icon(k)
	page = Control.new()
	page.set_anchors_preset(Control.PRESET_FULL_RECT)
	page.mouse_filter = Control.MOUSE_FILTER_IGNORE
	page.draw.connect(_draw_all)
	add_child(page)


func _bold(f: Font, much: float) -> Font:
	var v := FontVariation.new()
	v.base_font = f
	v.variation_embolden = much
	return v


func _process(d: float) -> void:
	t += d
	if page:
		page.queue_redraw()


func _text(f: Font, at: Vector2, what: String, size: int, c: Color, edge := 4, mid := false) -> void:
	var w := f.get_string_size(what, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x
	var p := at - Vector2(w / 2 if mid else 0.0, 0)
	if edge > 0:
		page.draw_string_outline(f, p, what, HORIZONTAL_ALIGNMENT_LEFT, -1, size, edge, Color(0.05, 0.06, 0.09, 0.85))
	page.draw_string(f, p, what, HORIZONTAL_ALIGNMENT_LEFT, -1, size, c)


func _slab(q: Rect2, c: Color, round_ := 8) -> void:
	var s := StyleBoxFlat.new()
	s.bg_color = c
	s.set_corner_radius_all(round_)
	page.draw_style_box(s, q)


func _bar(q: Rect2, k: float, c: Color) -> void:
	_slab(q, Color(0.06, 0.07, 0.1, 0.75), 6)
	var i := q.grow(-3)
	if k > 0.01:
		_slab(Rect2(i.position, Vector2(maxf(6.0, i.size.x * clampf(k, 0, 1)), i.size.y)), c, 4)


func _draw_all() -> void:
	var r = game.robot
	if r == null:
		return
	# the list on a sheet of paper
	var lines: Array = game.note()
	var hh := 30.0 + 21.0 * lines.size()
	page.draw_set_transform(Vector2(8, 8), -0.012, Vector2.ONE)
	_slab(Rect2(3, 4, 206, hh), Color(0, 0, 0, 0.28), 3)
	_slab(Rect2(0, 0, 206, hh), Color("#fdf6dc"), 3)
	for i in int(hh / 21.0):
		page.draw_line(Vector2(6, 28 + 21.0 * i), Vector2(200, 28 + 21.0 * i), Color("#b8cfe0", 0.6), 1.0)
	page.draw_circle(Vector2(103, 3), 5.0, Color("#d2382e"))
	_text(hand, Vector2(12, 23), game.note_title(), 21, Color("#a5301f"), 0)
	var y := 45.0
	for e in lines:  # [text, state 0 open 1 now 2 done, count]
		var c := Color("#262d3a") if e[1] < 2 else Color("#7d8a80")
		var q := Rect2(9, y - 13, 13, 13)
		page.draw_rect(q, Color("#3a4152"), false, 2.0)
		if e[1] == 2:
			page.draw_polyline(PackedVector2Array([q.position + Vector2(2, 6), q.position + Vector2(6, 11), q.position + Vector2(15, -3)]), Color("#1f9a4c"), 3.5)
		_text(hand, Vector2(28, y), e[0], 19, c, 0)
		if e[2] != "":
			_text(hand, Vector2(200 - hand.get_string_size(e[2], HORIZONTAL_ALIGNMENT_LEFT, -1, 19).x, y), e[2], 19, Color("#b5472f") if e[1] < 2 else c, 0)
		if e[1] == 2:
			page.draw_line(Vector2(28, y - 6), Vector2(28 + hand.get_string_size(e[0], HORIZONTAL_ALIGNMENT_LEFT, -1, 19).x, y - 6), Color("#7d8a80"), 1.5)
		y += 21.0
	page.draw_set_transform(Vector2.ZERO)
	# battery, trust, chances
	var low: bool = r.battery < 0.25
	var on := not low or fmod(t, 0.6) < 0.4
	_slab(Rect2(478, 8, 154, 62), Color(0.05, 0.07, 0.11, 0.55), 10)
	page.draw_texture_rect(pics["power-lightning"], Rect2(483, 13, 22, 22), false, Color("#ffd84a") if on else Color("#ff5a3c"))
	_bar(Rect2(508, 15, 118, 18), r.battery, (Color("#4be08a") if r.battery > 0.4 else Color("#ffc23c") if not low else Color("#ff4a36")) if on or not low else Color("#7a2018"))
	page.draw_texture_rect(pics["heart"], Rect2(483, 41, 22, 22), false, Color("#ff6b7d"))
	_bar(Rect2(508, 43, 76, 18), Yard.health, Color("#ff6b7d"))
	_text(tech, Vector2(590, 59), "x%d" % game.chances, 18, Color.WHITE, 3)
	if game.cot and game.stage != "end":
		var c = game.cot
		_slab(Rect2(478, 74, 154, 26), Color(0.05, 0.07, 0.11, 0.55), 9)
		_text(tech, Vector2(485, 93), "Baby", 16, Color("#ffe3b8") if not c.awake else Color("#ff8a70"), 3)
		_bar(Rect2(532, 79, 94, 15), 1.0 - c.sleep if not c.awake else 1.0, Color("#8fd0ff") if c.sleep > 0.5 and not c.awake else Color("#ff9a4c"))
	# what is wanted now
	var goal: String = game.goal_text()
	if goal:
		var w := minf(238.0, tech.get_string_size(goal, HORIZONTAL_ALIGNMENT_LEFT, -1, 17).x)
		var two := tech.get_string_size(goal, HORIZONTAL_ALIGNMENT_LEFT, -1, 17).x > 238.0
		_slab(Rect2(347 - w / 2 - 6, 8, w + 12, 46 if two else 27), Color(0.05, 0.07, 0.11, 0.6), 9)
		page.draw_multiline_string(tech, Vector2(347 - w / 2, 27), goal, HORIZONTAL_ALIGNMENT_CENTER, w + 1, 17, 2, Color("#fff3c8"))
	if game.gulper and game.gulper.angry and game.gulper.hp > 0:
		_text(tech, Vector2(346, 78), "GULPER", 19, Color("#ff8a5c"), 5, true)
		for i in game.gulper.most:
			_slab(Rect2(346 - game.gulper.most * 17 + i * 34, 84, 30, 11), Color("#ff4a36") if i < game.gulper.hp else Color(0.1, 0.1, 0.12, 0.7), 4)
	# a mark on what one looks at
	var cam: Camera3D = r.cam
	page.draw_circle(Vector2(320, 240), 2.5, Color(1, 1, 1, 0.75))
	for e in [[r.grab, Color("#ffe27a")], [r.place, Color("#7affb4")], [r.handle, Color("#8ad4ff")]]:
		if e[0] and is_instance_valid(e[0]):
			var p: Vector3 = e[0].middle() if e[0].has_method("middle") else e[0].point()
			if not cam.is_position_behind(p):
				var q := cam.unproject_position(p)
				var s := 13.0 + 2.0 * sin(t * 5.0)
				for a in 4:
					var o := Vector2(s, s).rotated(a * PI / 2)
					var u := Vector2(-7, 0).rotated(a * PI / 2)
					var v := Vector2(0, -7).rotated(a * PI / 2)
					page.draw_polyline(PackedVector2Array([q + o + u, q + o, q + o + v]), Color(0, 0, 0, 0.5), 5.0)
					page.draw_polyline(PackedVector2Array([q + o + u, q + o, q + o + v]), e[1], 2.5)
	# the buttons
	var x := ""
	if r.handle and is_instance_valid(r.handle):
		x = r.handle.hint(r)
	if x:
		_key(Vector2(320, 440), "X", x, Color("#4aa8ff"), 0)
	var l: String = game.hand_text("left")
	var rr: String = game.hand_text("right")
	if l:
		_key(Vector2(12, 466), "ZL", l, Color("#8a94a8"), -1)
	if rr:
		_key(Vector2(628, 466), "ZR", rr, Color("#8a94a8"), 1)
	var b: String = game.strike_text()
	if b:
		_key(Vector2(320, 466), "B", b, Color("#ff7a5c"), 0)
	# who speaks
	if game.words:
		var who: String = game.speaker
		var s: String = game.words
		var w2 := tech.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, 19).x
		var wide := minf(w2, 430.0)
		var rows := ceilf(w2 / 415.0)
		var top := 398.0 - 22.0 * rows
		_slab(Rect2(320 - wide / 2 - 14, top - (18 if who else 2), wide + 28, 22 * rows + (24 if who else 10)), Color(0.04, 0.05, 0.09, 0.72), 10)
		if who:
			_text(tech, Vector2(320 - wide / 2, top), who, 16, Color("#ffcf6a"), 3)
		page.draw_multiline_string(tech, Vector2(320 - wide / 2, top + 19), s, HORIZONTAL_ALIGNMENT_CENTER, wide + 4, 19, 3, Color.WHITE)
	elif r.words_left > 0.0:
		_text(tech, Vector2(320, 392), r.words, 19, Color("#ffd9a0"), 5, true)
	if game.banner_left > 0.0:
		var k := clampf(game.banner_left, 0.0, 1.0)
		_text(tech, Vector2(320, 224), game.banner, 34, Color(1, 0.93, 0.6, k), 8, true)
		if game.banner2:
			_text(tech, Vector2(320, 251), game.banner2, 19, Color(1, 1, 1, k), 6, true)


func _key(at: Vector2, k: String, what: String, c: Color, side: int) -> void:
	var w := tech.get_string_size(what, HORIZONTAL_ALIGNMENT_LEFT, -1, 17).x
	var kw := 22.0 if k.length() == 1 else 32.0
	var all := w + kw + 18
	var x := at.x if side < 0 else at.x - all if side > 0 else at.x - all / 2
	_slab(Rect2(x, at.y - 19, all, 26), Color(0.05, 0.07, 0.11, 0.62), 12)
	_slab(Rect2(x + 3, at.y - 16.5, kw, 21), c, 10)
	_text(tech, Vector2(x + 3 + kw / 2, at.y), k, 15, Color(0.05, 0.06, 0.1), 0, true)
	_text(tech, Vector2(x + kw + 9, at.y), what, 17, Color.WHITE, 0)
