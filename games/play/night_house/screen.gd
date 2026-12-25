extends CanvasLayer
## What is written over the picture: the aim, health and breath, the four fuses, bottles and bulbs, how much the Warden knows, a map of this floor, what the use button would do, sounds in words.

var game
var c := Control.new()
var font: Font
var bold: Font
var goal := ""
var toast := ""
var toast_t := 0.0
var said := ""
var said_t := 0.0
var said_at := Vector3.ZERO
var title_t := 7.0
var paper := []  # lines of a sheet held up
var paper_t := 0.0
var red := 0.0
var white := 0.0
var black := 1.0
var icons := {}
var memo := ""


func _init(g) -> void:
	game = g
	layer = 5
	c.set_anchors_preset(Control.PRESET_FULL_RECT)
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(c)
	c.draw.connect(_paint)


func _ready() -> void:
	if game.Heap.blind:
		return
	font = Lib.font("IM Fell")
	bold = Lib.font("cinzel")
	for k in ["key", "power-lightning", "run", "moon", "skull-crossed-bones", "eye"]:
		icons[k] = null
	var grain := ColorRect.new()
	grain.set_anchors_preset(Control.PRESET_FULL_RECT)
	grain.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var m := ShaderMaterial.new()
	m.shader = preload("grain.gdshader")
	grain.material = m
	add_child(grain)
	move_child(grain, 0)


var no_bulb := 0.0  # one wanted what one has not: its empty place shows for a moment
var no_bottle := 0.0


func say(t: String, long := 3.2) -> void:
	toast = t
	toast_t = long


func sound(t: String, at: Vector3) -> void:
	said = t
	said_t = 2.2
	said_at = at


func sheet(lines: Array, long := 6.0) -> void:
	paper = lines
	paper_t = long


func _physics_process(dt: float) -> void:
	toast_t = maxf(0.0, toast_t - dt)
	no_bulb = maxf(0.0, no_bulb - dt)
	no_bottle = maxf(0.0, no_bottle - dt)
	said_t = maxf(0.0, said_t - dt)
	paper_t = maxf(0.0, paper_t - dt)
	title_t = maxf(0.0, title_t - dt)
	red = maxf(0.0, red - 1.4 * dt)
	white = maxf(0.0, white - 3.0 * dt)
	if game.Heap.blind:
		return
	if Yard.role != "stage" or Yard.tick == Yard.EVERY - 1:
		c.queue_redraw()


func _text(at: Vector2, t: String, size := 20, col := Color(0.95, 0.9, 0.8), how := HORIZONTAL_ALIGNMENT_LEFT, wide := -1.0, f: Font = null) -> void:
	var x := f if f else font
	c.draw_string_outline(x, at, t, how, wide, size, 6, Color(0, 0, 0, 0.8 * col.a))
	c.draw_string(x, at, t, how, wide, size, col)


func _paint() -> void:
	var me = game.me
	var s := Vector2(640, 480)
	if game.Heap.blind:
		return
	if me.hidden and me.hidden.get("in", 0.0) > 0.7:
		_peep(s, me.hidden.kind)
	if red > 0.0:
		c.draw_rect(Rect2(Vector2.ZERO, s), Color(0.6, 0.0, 0.0, 0.42 * red))
	if white > 0.0:
		c.draw_rect(Rect2(Vector2.ZERO, s), Color(0.95, 0.97, 1.0, 0.75 * white))
	# the aim, in the end and now
	c.draw_rect(Rect2(10, 10, 4, 44), Color(0.85, 0.66, 0.3, 0.9))
	_text(Vector2(22, 27), "Escape from the manor", 16, Color(0.8, 0.72, 0.58))
	_text(Vector2(22, 50), goal, 22)
	if memo:
		_text(Vector2(22, 72), memo, 18, Color(0.98, 0.85, 0.5))
	# fuses
	for i in 4:
		var o := Vector2(478 + 38 * i, 12)
		var col: Color = game.COLOURS[i]
		var st: int = game.fuse_state(i)  # 0 hidden 1 in the pocket 2 in its socket
		c.draw_rect(Rect2(o, Vector2(32, 32)), Color(0.05, 0.05, 0.06, 0.65))
		c.draw_rect(Rect2(o, Vector2(32, 32)), Color(col, 0.35 if st == 0 else 1.0), false, 2.0)
		if st > 0:
			c.draw_rect(Rect2(o + Vector2(11, 5), Vector2(10, 22)), col)
			c.draw_rect(Rect2(o + Vector2(9, 4), Vector2(14, 5)), Color(0.85, 0.75, 0.5))
			c.draw_rect(Rect2(o + Vector2(9, 23), Vector2(14, 5)), Color(0.85, 0.75, 0.5))
			if st == 2:
				c.draw_polyline(PackedVector2Array([o + Vector2(18, 3), o + Vector2(12, 17), o + Vector2(19, 16), o + Vector2(14, 29)]), Color.WHITE, 2.5)
		else:
			_text(o + Vector2(0, 24), "?", 20, Color(col, 0.75), HORIZONTAL_ALIGNMENT_CENTER, 32)
	# health, breath
	var y := s.y - 30
	c.draw_rect(Rect2(12, y, 154, 16), Color(0, 0, 0, 0.6))
	c.draw_rect(Rect2(14, y + 2, 150 * Yard.health, 12), Color(0.75, 0.13, 0.1) if Yard.health > 0.35 else Color(1.0, 0.25, 0.12))
	c.draw_rect(Rect2(12, y + 19, 154, 6), Color(0, 0, 0, 0.6))
	c.draw_rect(Rect2(14, y + 20, 150 * me.wind, 4), Color(0.55, 0.8, 0.85) if not me.tired else Color(0.85, 0.5, 0.2))
	for i in 3:
		var p := Vector2(182 + 17 * i, y + 8)
		c.draw_circle(p, 6.5, Color(0, 0, 0, 0.6))
		c.draw_circle(p, 5.0, Color(0.9, 0.85, 0.7) if i < 3 - game.caught_times else Color(0.3, 0.1, 0.1))
	# bulbs and bottles
	for i in game.bulbs:
		var p := Vector2(20 + 15 * i, y - 14)
		c.draw_circle(p, 6, Color(0.75, 0.9, 1.0, 0.95))
		c.draw_rect(Rect2(p + Vector2(-3, 5), Vector2(6, 5)), Color(0.7, 0.6, 0.4))
	if no_bulb > 0.0 and game.bulbs == 0:
		c.draw_arc(Vector2(20, y - 14), 6.5, 0, TAU, 18, Color(1.0, 0.35, 0.25, minf(1.0, no_bulb * 3.0)), 2.0)
		c.draw_line(Vector2(14, y - 8), Vector2(26, y - 20), Color(1.0, 0.35, 0.25, minf(1.0, no_bulb * 3.0)), 2.0)
	if no_bottle > 0.0 and game.bottles == 0:
		c.draw_rect(Rect2(82, y - 22, 9, 20), Color(1.0, 0.35, 0.25, minf(1.0, no_bottle * 3.0)), false, 2.0)
		c.draw_line(Vector2(79, y), Vector2(94, y - 24), Color(1.0, 0.35, 0.25, minf(1.0, no_bottle * 3.0)), 2.0)
	for i in game.bottles:
		var p := Vector2(82 + 14 * i, y - 22)
		c.draw_rect(Rect2(p + Vector2(0, 6), Vector2(9, 14)), Color(0.35, 0.75, 0.4, 0.95))
		c.draw_rect(Rect2(p + Vector2(3, 0), Vector2(3, 7)), Color(0.35, 0.75, 0.4, 0.95))
	_eye(Vector2(320, 26))
	_map(Rect2(s.x - 158, s.y - 118, 148, 108))
	# in front of one
	var t: String = game.prompt
	if t and paper_t <= 0.0:
		var w := font.get_string_size(t, HORIZONTAL_ALIGNMENT_LEFT, -1, 22).x + 42
		var o := Vector2(320 - w / 2, 372)
		c.draw_rect(Rect2(o, Vector2(w, 32)), Color(0.03, 0.03, 0.04, 0.72))
		c.draw_circle(o + Vector2(18, 16), 11, Color(0.86, 0.7, 0.36))
		_text(o + Vector2(12, 23), "X", 18, Color(0.05, 0.04, 0.03), HORIZONTAL_ALIGNMENT_LEFT, -1, bold)
		_text(o + Vector2(36, 24), t, 22)
		if game.turning > 0.0:
			c.draw_rect(Rect2(o + Vector2(0, 32), Vector2(w * game.turning, 4)), Color(0.98, 0.8, 0.35))
	elif game.near_use:
		c.draw_circle(Vector2(320, 240), 2.0, Color(1, 1, 1, 0.6))
	if toast_t > 0.0:
		_text(Vector2(0, 330), toast, 24, Color(1.0, 0.93, 0.75, minf(1.0, toast_t * 2.0)), HORIZONTAL_ALIGNMENT_CENTER, 640)
	if said_t > 0.0:
		_heard()
	if game.lift_say:
		_text(Vector2(0, 356), game.lift_say, 20, Color(0.8, 0.9, 1.0), HORIZONTAL_ALIGNMENT_CENTER, 640)
	if paper_t > 0.0 and paper:
		_sheet(minf(1.0, paper_t * 3.0))
	elif title_t > 0.0:
		var a := minf(1.0, title_t)
		_text(Vector2(0, 150), game.about().title, 46, Color(0.93, 0.86, 0.7, a), HORIZONTAL_ALIGNMENT_CENTER, 640, bold)
		_text(Vector2(0, 182), "One night. Four fuses. One way out.", 22, Color(0.85, 0.8, 0.7, a), HORIZONTAL_ALIGNMENT_CENTER, 640)
	if game.dark > 0.0:
		c.draw_rect(Rect2(Vector2.ZERO, s), Color(0.02, 0.01, 0.015, minf(1.0, game.dark)))
		if game.dark > 0.5 and game.dark_say:
			_text(Vector2(0, 230), game.dark_say[0], 30, Color(0.9, 0.3, 0.22), HORIZONTAL_ALIGNMENT_CENTER, 640, bold)
			_text(Vector2(0, 264), game.dark_say[1], 22, Color(0.85, 0.8, 0.7), HORIZONTAL_ALIGNMENT_CENTER, 640)


## How much it knows: a lid that opens, red when it hunts.
func _eye(o: Vector2) -> void:
	var h = game.hunter
	var k: float = h.alert
	var hot: bool = h.state in ["chase", "strike"]
	if k < 0.04 and not hot:
		return
	var col := Color(0.95, 0.85, 0.6).lerp(Color(1.0, 0.2, 0.1), 1.0 if hot else k * 0.7)
	var open := 2.0 + 11.0 * (1.0 if hot else k)
	var up := PackedVector2Array()
	var dn := PackedVector2Array()
	for i in 17:
		var f := i / 16.0
		up.append(o + Vector2(lerpf(-26, 26, f), -open * sin(PI * f)))
		dn.append(o + Vector2(lerpf(-26, 26, f), open * 0.8 * sin(PI * f)))
	var all := up.duplicate()
	var back := dn.duplicate()
	back.reverse()
	all.append_array(back)
	if open > 2.5:
		c.draw_colored_polygon(all, Color(0.02, 0.02, 0.03, 0.75))
		c.draw_circle(o, minf(open * 0.75, 7.0), col)
	c.draw_polyline(up, col, 2.5)
	c.draw_polyline(dn, col, 2.5)


func _heard() -> void:
	var me = game.me
	var d: Vector3 = said_at - me.global_position
	var a := minf(1.0, said_t * 2.0)
	var where := ""
	if d.y > 2.0:
		where = "above"
	elif d.y < -2.0:
		where = "below"
	elif Vector2(d.x, d.z).length() > 0.8:
		var side := wrapf(atan2(-d.x, -d.z) - me.yaw, -PI, PI)
		where = "ahead" if absf(side) < 0.7 else ("behind" if absf(side) > 2.4 else ("on the left" if side > 0 else "on the right"))
	_text(Vector2(0, 440), "( %s%s )" % [said, ", " + where if where else ""], 20, Color(0.75, 0.82, 0.9, a), HORIZONTAL_ALIGNMENT_CENTER, 640)


func _sheet(a: float) -> void:
	var wide := 330.0
	for i in paper.size():
		var line = paper[i]
		wide = maxf(wide, font.get_string_size(line if line is String else line[0], HORIZONTAL_ALIGNMENT_LEFT, -1, 21 if i else 25).x + (62.0 if line is Array else 40.0))
	wide = minf(wide, 610.0)
	var o := Rect2(320 - wide / 2, 84, wide, 40 + 27 * paper.size())
	c.draw_rect(Rect2(o.position + Vector2(5, 6), o.size), Color(0, 0, 0, 0.5 * a))
	c.draw_rect(o, Color(0.83, 0.76, 0.6, a))
	c.draw_rect(o.grow(-6), Color(0.45, 0.36, 0.22, 0.5 * a), false, 1.5)
	for i in paper.size():
		var t = paper[i]
		var col := Color(0.16, 0.1, 0.06, a)
		var x := o.position.x + 20
		if t is Array:
			var k: Color = t[1]
			c.draw_circle(Vector2(x + 6, o.position.y + 30 + 27 * i), 7, Color(k, a))
			c.draw_arc(Vector2(x + 6, o.position.y + 30 + 27 * i), 7, 0, TAU, 20, Color(0.1, 0.07, 0.05, a), 1.5)
			x += 22
			t = t[0]
		c.draw_string(font, Vector2(x, o.position.y + 37 + 27 * i), t, HORIZONTAL_ALIGNMENT_LEFT, o.size.x - 30, 21 if i else 25, col)


func _peep(s: Vector2, kind: String) -> void:
	var dark := Color(0.015, 0.012, 0.01, 0.97)
	if kind == "wardrobe":
		c.draw_rect(Rect2(0, 0, 178, s.y), dark)
		c.draw_rect(Rect2(s.x - 178, 0, 178, s.y), dark)
		for i in 3:
			c.draw_rect(Rect2(178 + i * 3, 0, 3, s.y), Color(0.02, 0.015, 0.01, 0.7 - 0.2 * i))
			c.draw_rect(Rect2(s.x - 181 - i * 3, 0, 3, s.y), Color(0.02, 0.015, 0.01, 0.7 - 0.2 * i))
		c.draw_rect(Rect2(312, 0, 16, s.y), Color(0.02, 0.015, 0.01, 0.6))
	else:
		c.draw_rect(Rect2(0, 0, s.x, 176), dark)
		c.draw_rect(Rect2(0, 176, s.x, 8), Color(0.02, 0.015, 0.01, 0.6))


## This floor: rooms one has been in, where one is, what is known.
func _map(o: Rect2) -> void:
	if not game.has_map:
		return
	var p = game.plan
	var me = game.me
	var l := clampi(floori((me.global_position.y + 0.6) / p.H) + 1, 0, 4)
	var k: float = minf(o.size.x / p.gw, (o.size.y - 14) / p.gd)
	var a := o.position + Vector2(o.size.x - k * p.gw, 14)
	c.draw_rect(Rect2(o.position - Vector2(4, 4), o.size + Vector2(8, 8)), Color(0.03, 0.03, 0.05, 0.5))
	for m in p.rooms:
		if m.l > l or m.l + m.lv <= l or m.kind == "closet" and not game.been.has(m.id):
			continue
		var known: bool = game.been.has(m.id)
		for q in m.rects:
			var b := Rect2(a + Vector2(q.position) * k, Vector2(q.size) * k)
			c.draw_rect(b.grow(-0.5), Color(0.62, 0.55, 0.42, 0.85) if known else Color(0.3, 0.28, 0.26, 0.6))
	for d in p.doors:
		if d.l == l and d.kind != "secret":
			c.draw_circle(a + Vector2(d.x, d.z) * k, 1.6, Color(0.1, 0.08, 0.06) if d.lock == "" else Color(0.9, 0.2, 0.1))
	for e in game.map_marks():
		if e[0] == l:
			var at := a + Vector2(e[1].x, e[1].z) * k
			c.draw_circle(at, 4.5, Color(0, 0, 0, 0.8))
			c.draw_circle(at, 3.3, e[2])
	var at := a + Vector2(me.global_position.x, me.global_position.z) * k
	var f := Vector2(-sin(me.yaw), -cos(me.yaw))
	var g := Vector2(-f.y, f.x)
	c.draw_colored_polygon(PackedVector2Array([at + f * 7, at - f * 4 + g * 4.5, at - f * 4 - g * 4.5]), Color(0.5, 1.0, 0.95))
	_text(o.position + Vector2(0, 9), p.FLOORS[l], 15, Color(0.9, 0.85, 0.7), HORIZONTAL_ALIGNMENT_RIGHT, o.size.x)
