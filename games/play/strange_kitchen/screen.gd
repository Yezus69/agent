extends CanvasLayer
## What the robot's eyes show over the world: trust, the clock, what is wanted now, the recipe, what each hand holds and what the buttons
## would do here, the heat of the pan, who says what, and the note when it is read.

const J := preload("res://play/strange_kitchen/joinery.gd")

var g  # game
var c: Control
var shake := 0.0
var bold: Font
var text: Font
var pen: Font
var pops := []
var icons := {}
var goal := ""
var trust := 1.0
var t := 0.0
const INK := Color(0.08, 0.1, 0.13, 0.72)
const PAPER := Color(1.0, 0.98, 0.93)
const HUE := {"zl": Color("4aa3ff"), "zr": Color("4aa3ff"), "x": Color("f0c23c"), "a": Color("5fd068"), "b": Color("ef5a4a")}
const PIC := {"pan": "fried-eggs", "eggs": "egg-clutch", "bread": "bread-slice", "milk": "milk-carton", "honey": "honeypot", "herbs": "leaf-swirl", "flour": "wheat"}


func _ready() -> void:
	layer = 5
	c = Control.new()
	c.set_anchors_preset(Control.PRESET_FULL_RECT)
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(c)
	if not J.seen:
		return
	bold = load("res://lib/" + _file("fonts/fredoka-variable"))
	text = load("res://lib/" + _file("fonts/nunito-variable"))
	pen = load("res://lib/" + _file("fonts/patrickhand-regular"))
	for k in ["heart", "alarm-clock", "check-mark", "egg-clutch", "stopwatch", "vintage-robot"]:
		icons[k] = load("res://lib/" + _file("icons/" + k))
	c.draw.connect(_draw)


func _file(id: String) -> String:
	for e in Lib.find(id):
		return e.file
	return ""


func pop(why: String) -> void:
	pops.append({"text": why, "t": 0.0})


func _process(d: float) -> void:
	if not J.seen:
		return
	t += d
	shake = maxf(0.0, shake - d)
	trust = move_toward(trust, Yard.health, 0.5 * d)
	for p in pops:
		p.t += d
	pops = pops.filter(func(p): return p.t < 2.6)
	if Engine.get_process_frames() % 6 == 0:
		var w: Array = g.wants()
		goal = w[0].say if w else goal
		goal = goal.left(1).to_upper() + goal.substr(1)
	c.queue_redraw()


# ---- pieces ------------------------------------------------------------------------------------------------------------------
func _box(r: Rect2, col := INK, round_ := 9.0) -> void:
	var s := StyleBoxFlat.new()
	s.bg_color = col
	s.set_corner_radius_all(int(round_))
	s.anti_aliasing = true
	c.draw_style_box(s, r)


func _say(f: Font, at: Vector2, s: String, size: int, col := PAPER, wide := -1.0, how := HORIZONTAL_ALIGNMENT_LEFT, edge := 5) -> void:
	if edge > 0:
		c.draw_string_outline(f, at, s, how, wide, size, edge, Color(0.05, 0.06, 0.08, 0.85))
	c.draw_string(f, at, s, how, wide, size, col)


func _wide(f: Font, s: String, size: int) -> float:
	return f.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x


func _button(at: Vector2, k: String) -> float:
	var name_: String = {"zl": "ZL", "zr": "ZR", "x": "X", "a": "A", "b": "B", "l": "L"}[k]
	var w := 34.0 if name_.length() > 1 else 24.0
	_box(Rect2(at.x, at.y - 18, w, 24), Color(0.06, 0.07, 0.09, 0.95), 12)
	_box(Rect2(at.x + 2, at.y - 16, w - 4, 20), HUE.get(k, Color.GRAY), 10)
	c.draw_string(bold, Vector2(at.x, at.y + 1), name_, HORIZONTAL_ALIGNMENT_CENTER, w, 17, Color(0.05, 0.06, 0.08))
	return w


# ---- the picture ----------------------------------------------------------------------------------------------------------------
func _draw() -> void:
	var s := c.size
	var k := s.y / 480.0
	c.draw_set_transform(Vector2(sin(t * 70.0), cos(t * 57.0)) * 14.0 * shake, 0.0, Vector2(k, k))
	s /= k
	if g.sent > 0.0:
		c.draw_rect(Rect2(-10, -10, s.x + 20, s.y + 20), Color(0.02, 0.03, 0.05, clampf(g.sent * 1.4, 0.0, 1.0)))
		_say(bold, Vector2(0, 0.45 * s.y), "SENT BACK TO THE DOCK", 34, Color("ff8a70"), s.x, HORIZONTAL_ALIGNMENT_CENTER)
		_say(text, Vector2(0, 0.45 * s.y + 34), "restarting...", 20, PAPER, s.x, HORIZONTAL_ALIGNMENT_CENTER)
		return
	if g.smoke_in > 0.05:
		c.draw_rect(Rect2(-10, -10, s.x + 20, s.y + 20), Color(0.45, 0.42, 0.4, 0.42 * g.smoke_in))
	if g.reading:
		_note(s)
		return
	_top(s)
	_marks(s)
	_hands(s)
	_heat(s)
	_words(s)
	if Yard.ended:
		_end(s)


func _top(s: Vector2) -> void:
	# trust
	_box(Rect2(10, 10, 226, 34))
	c.draw_texture_rect(icons.heart, Rect2(16, 15, 24, 24), false, Color("ff6b6b").lerp(Color.WHITE, 0.6 * absf(sin(t * 9.0)) if trust < 0.35 else 0.0))
	_box(Rect2(46, 19, 128, 16), Color(0.0, 0.0, 0.0, 0.55), 7)
	if trust > 0.02:
		_box(Rect2(48, 21, maxf(8.0, 124.0 * trust), 12), Color("59c96b") if trust > 0.55 else Color("f2b63d") if trust > 0.28 else Color("ef4f41"), 5)
	c.draw_string(bold, Vector2(48, 32), "TRUST", HORIZONTAL_ALIGNMENT_CENTER, 124, 13, Color(1, 1, 1, 0.92))
	for i in 3:  # how often one may still be sent back
		c.draw_texture_rect(icons["vintage-robot"], Rect2(179 + i * 18, 18, 17, 17), false, Color("7fd6ff") if i < g.lives else Color(1, 1, 1, 0.15))
	# the clock
	var m := int(60.0 * g.clock / g.limit)
	var late: bool = m >= 50
	_box(Rect2(s.x - 196, 10, 186, 34))
	c.draw_texture_rect(icons["alarm-clock"], Rect2(s.x - 191, 15, 24, 24), false, Color("ff8f6b") if late else PAPER)
	c.draw_string(bold, Vector2(s.x - 166, 36), "7:%02d" % m if m < 60 else "8:00", HORIZONTAL_ALIGNMENT_CENTER, 66, 25, Color("ff8f6b") if late and fmod(t, 0.8) < 0.4 else PAPER)
	c.draw_string(text, Vector2(s.x - 98, 24), "they leave", HORIZONTAL_ALIGNMENT_CENTER, 86, 13, Color(1, 1, 1, 0.8))
	c.draw_string(bold, Vector2(s.x - 98, 39), "at 8:00", HORIZONTAL_ALIGNMENT_CENTER, 86, 15, Color(1, 1, 1, 0.9))
		# what is wanted now
	if goal:
		var size := 23
		var w := _wide(bold, goal, size)
		while w > s.x - 50 and size > 16:
			size -= 1
			w = _wide(bold, goal, size)
		_box(Rect2(0.5 * s.x - 0.5 * w - 14, 50, w + 28, 33), Color(0.09, 0.24, 0.33, 0.86))
		c.draw_string(bold, Vector2(0.5 * s.x - 0.5 * w, 74), goal, HORIZONTAL_ALIGNMENT_LEFT, -1, size, Color("fff3c4"))
	# the recipe
	if g.read:
		var y := 108.0
		for q in g.need:
			var done: bool = g.mind._done_with(q)
			var t_ = g.first(q)
			var have: bool = done or t_ != null and t_.has_meta("had")
			var name_: String = {"eggs": "%d eggs" % g.cook.eggs, "bread": "toast"}.get(q, q)
			_box(Rect2(10, y - 13, 86, 17), Color(0.08, 0.1, 0.13, 0.5), 5)
			c.draw_rect(Rect2(14, y - 10, 11, 11), Color("59c96b") if have else Color(1, 1, 1, 0.18))
			if have:
				c.draw_texture_rect(icons["check-mark"], Rect2(14, y - 10, 11, 11), false)
			c.draw_string(text, Vector2(30, y), name_, HORIZONTAL_ALIGNMENT_LEFT, 64, 14, Color(1, 1, 1, 0.45) if done else PAPER)
			y += 19
	# steps just done
	for i in pops.size():
		var p: Dictionary = pops[i]
		var a := clampf(p.t * 4.0, 0.0, 1.0) * clampf(2.6 - p.t, 0.0, 1.0)
		_say(bold, Vector2(0, 176 - 14 * minf(p.t, 1.0) + 26 * i), p.text + "!", 25, Color(1.0, 0.86, 0.4, a), s.x, HORIZONTAL_ALIGNMENT_CENTER, 6 if a > 0.9 else 0)


func _at(p: Vector3) -> Vector2:  # where a place in the world is on the picture
	var cam: Camera3D = g.robot.cam
	if cam.is_position_behind(p):
		return Vector2(-999, -999)
	return cam.unproject_position(p) * 480.0 / c.size.y


## What the buttons would do with what is before the eyes.
func _marks(s: Vector2) -> void:
	var bot = g.robot
	var m := s * 0.5
	c.draw_circle(m, 3.6, Color(0, 0, 0, 0.5))
	c.draw_circle(m, 2.4, Color(1, 1, 1, 0.9))
	var rows := []
	var pick: Dictionary = bot.pick
	if is_instance_valid(pick.work) and pick.work and pick.verb and bot.arm[pick.tool].do in ["", "work"]:
		rows.append(["a", pick.verb.say, bot._point(pick.work)])
	var free: String = bot.free_hand()
	if is_instance_valid(pick.take) and pick.take and free != "":
		rows.append(["zr" if free == "right" else "zl", "take " + pick.take.label, pick.take.middle()])
	elif is_instance_valid(pick.put) and pick.put and pick.put.label != "":
		rows.append(["zr" if bot.right and pick.put.fits(bot.right) else "zl", "put it here", pick.put.global_position])
	if is_instance_valid(pick.use) and pick.use:
		var v: String = pick.use.verb()
		rows.append(["x", (v + " the " + pick.use.label if v in ["open", "close"] else v + (" to " + pick.use.name_of() if v == "talk" else "")), bot._point(pick.use)])
	for r in rows:
		var p := _at(r[2])
		if p.x < -100:
			continue
		var col: Color = HUE[r[0]]
		var l := 9.0
		for q in [Vector2(-1, -1), Vector2(1, -1), Vector2(1, 1), Vector2(-1, 1)]:
			var o: Vector2 = p + q * 13.0
			c.draw_line(o, o - Vector2(q.x * l, 0), col, 2.4)
			c.draw_line(o, o - Vector2(0, q.y * l), col, 2.4)
	var y := s.y - 100.0 - 27.0 * (rows.size() - 1)
	for r in rows:
		var w := _wide(bold, r[1], 19)
		var x := 0.5 * s.x - 0.5 * (w + 40)
		_box(Rect2(x - 6, y - 21, w + 52, 27), Color(0.05, 0.06, 0.08, 0.66), 10)
		var bw := _button(Vector2(x, y - 1), r[0])
		c.draw_string(bold, Vector2(x + bw + 7, y), r[1], HORIZONTAL_ALIGNMENT_LEFT, -1, 19, PAPER)
		y += 27


func _hands(s: Vector2) -> void:
	for side in ["left", "right"]:
		var h = g.robot.held(side)
		var name_: String = h.label if h else "empty"
		if h and h.kind == "eggs":
			name_ = "%d eggs" % h.food.n
		var w := 140.0
		var x := 10.0 if side == "left" else s.x - w - 10.0
		_box(Rect2(x, s.y - 40, w, 30), Color(0.08, 0.1, 0.13, 0.72 if h else 0.4))
		_button(Vector2(x + 6, s.y - 20), "zl" if side == "left" else "zr")
		var big := 17
		while big > 9 and bold.get_string_size(name_, HORIZONTAL_ALIGNMENT_LEFT, -1, big).x > w - 52.0:
			big -= 1
		c.draw_string(bold, Vector2(x + 46, s.y - 19), name_, HORIZONTAL_ALIGNMENT_LEFT, -1, big, PAPER if h else Color(1, 1, 1, 0.4))


## A gauge for the pan that is on the gas, when one stands near it.
func _heat(s: Vector2) -> void:
	for i in 4:
		var u: Dictionary = g.stove.burners[i]
		var p = u.place.holds
		if p == null or not is_instance_valid(p) or not p.kind in ["pan", "pot"]:
			continue
		if p.food.get("warm", 0.0) < 0.05 and u.power == 0 or p.global_position.distance_to(g.robot.global_position) > 3.0:
			continue
		var x := s.x - 138.0
		var y := s.y - 196.0
		_box(Rect2(x, y, 128, 146), Color(0.08, 0.1, 0.13, 0.7))
		var m := Vector2(x + 64, y + 66)
		var f: Dictionary = p.food
		var bands := [[0.0, 0.32, Color("5aa7e0")], [0.32, 0.6, Color("e8c84a")], [0.6, 0.86, Color("5fc96b")], [0.86, 1.3, Color("e8543c")]]
		for q in bands:
			c.draw_arc(m, 46.0, PI + PI * q[0] / 1.3, PI + PI * q[1] / 1.3, 18, q[2], 11.0, true)
		var a: float = PI + PI * clampf(f.get("warm", 0.0) / 1.3, 0.0, 1.0)
		c.draw_line(m, m + Vector2(cos(a), sin(a)) * 44.0, PAPER, 4.0, true)
		c.draw_circle(m, 6.0, PAPER)
		c.draw_string(bold, Vector2(x, y + 86), "gas " + ["OFF", "LOW", "MEDIUM", "HIGH"][u.power], HORIZONTAL_ALIGNMENT_CENTER, 128, 17, Color("8fc8ff") if u.power else Color(1, 1, 1, 0.6))
		var state := ""
		var share := 0.0
		var col := Color("5fc96b")
		if p.kind == "pan":
			if f.get("egg", 0.0) > 0.0:
				var set_: float = f.set
				share = set_ / 1.75
				state = "runny" if set_ < 0.3 else "setting" if set_ < 0.55 else "fold it!" if g.dish == "omelette" and f.get("fold", 0.0) < 1.0 and set_ < 1.3 else "just right" if set_ < 1.25 else "browning!" if set_ < 1.75 else "BURNT"
				if g.dish == "pancake":
					state = "runny" if set_ < 0.5 else "flip it!" if not f.get("turned", false) else "golden" if f.gold >= 0.5 and set_ < 1.4 else "baking" if set_ < 1.4 else "browning!"
				col = Color("e8c84a") if set_ < 0.55 else Color("5fc96b") if set_ < 1.25 else Color("e8543c")
			elif f.get("butter", 0.0) > 0.0:
				share = f.melt * 0.5 + 0.5 * clampf(f.brown, 0.0, 1.0)
				state = "melting" if f.melt < 0.96 else "FOAMS: pour!" if f.brown < 0.8 else "getting brown!" if f.brown < 1.0 else "BURNT"
				col = Color("e8c84a") if f.melt < 0.96 else Color("5fc96b") if f.brown < 0.8 else Color("e8543c")
			else:
				state = "empty"
		else:
			share = clampf(f.get("cook", 0.0) / 1.6, 0.0, 1.0) if f.eggs > 0 and f.get("boil", 0.0) > 0.3 else f.get("boil", 0.0)
			state = "no water" if f.water < 0.1 else "heating" if f.get("boil", 0.0) < 0.3 else ("eggs %d%%" % int(100 * f.get("cook", 0.0)) if f.eggs > 0 else "boiling")
			col = Color("5fc96b") if f.get("cook", 0.0) >= 1.0 else Color("e8c84a")
		_box(Rect2(x + 12, y + 96, 104, 12), Color(0, 0, 0, 0.5), 5)
		if share > 0.03:
			_box(Rect2(x + 13, y + 97, maxf(6.0, 102.0 * clampf(share, 0.0, 1.0)), 10), col, 4)
		c.draw_string(bold, Vector2(x, y + 132), state, HORIZONTAL_ALIGNMENT_CENTER, 128, 17, col.lightened(0.25))
		return


func _words(s: Vector2) -> void:
	if g.line.left > 0.0:
		var w := minf(_wide(text, g.line.text, 20) + 24, s.x - 60)
		var head := _wide(bold, g.line.who, 18)
		var y := 122.0
		_box(Rect2(0.5 * s.x - 0.5 * w, y - 8, w, 34), Color(1.0, 0.98, 0.92, 0.94), 12)
		_box(Rect2(0.5 * s.x - 0.5 * w + 8, y - 26, head + 16, 22), Color("c96f4a"), 8)
		c.draw_string(bold, Vector2(0.5 * s.x - 0.5 * w + 16, y - 9), g.line.who, HORIZONTAL_ALIGNMENT_LEFT, -1, 18, PAPER)
		c.draw_string(text, Vector2(0.5 * s.x - 0.5 * w, y + 16), g.line.text, HORIZONTAL_ALIGNMENT_CENTER, w, 20, Color(0.12, 0.1, 0.1))
	if g.news.left > 0.0:
		var w := _wide(bold, g.news.text, 18) + 24
		var a := clampf(g.news.left * 2.0, 0.0, 1.0)
		_box(Rect2(0.5 * s.x - 0.5 * w, s.y - 78, w, 30), Color(0.08, 0.1, 0.13, 0.8 * a), 10)
		c.draw_string(bold, Vector2(0.5 * s.x - 0.5 * w, s.y - 56), g.news.text, HORIZONTAL_ALIGNMENT_CENTER, w, 18, Color(1.0, 0.93, 0.72, a))


## The note, and on it a sketch of the house.
func _note(s: Vector2) -> void:
	c.draw_rect(Rect2(-10, -10, s.x + 20, s.y + 20), Color(0, 0, 0, 0.35))
	var r := Rect2(0.5 * s.x - 282, 26, 564, 428)
	_box(Rect2(r.position + Vector2(5, 7), r.size), Color(0, 0, 0, 0.35), 3)
	_box(r, Color("fff6cf"), 3)
	for i in 13:
		c.draw_line(Vector2(r.position.x + 12, r.position.y + 60 + i * 29), Vector2(r.end.x - 12, r.position.y + 60 + i * 29), Color(0.45, 0.6, 0.85, 0.28), 1.0)
	c.draw_circle(Vector2(0.5 * s.x, r.position.y + 14), 9, Color("d8402c"))
	c.draw_circle(Vector2(0.5 * s.x - 3, r.position.y + 11), 3, Color(1, 1, 1, 0.6))
	var ink := Color("27407a")
	var y := r.position.y + 54
	for i in g.note_lines.size():
		var size := 25 if i < 3 else 21
		var lines := _wrap(g.note_lines[i], 332 if i > 2 or y > r.position.y + 90 else 520, size)
		for l in lines:
			c.draw_string(pen, Vector2(r.position.x + 26, y), l, HORIZONTAL_ALIGNMENT_LEFT, -1, size, Color("b0342a") if i == 1 or i == g.note_lines.size() - 1 else ink)
			y += 29
	_plan(Rect2(r.end.x - 206, r.position.y + 128, 186, 210), ink)
	_button(Vector2(r.end.x - 130, r.end.y - 14), "a")
	c.draw_string(bold, Vector2(r.end.x - 98, r.end.y - 13), "got it", HORIZONTAL_ALIGNMENT_LEFT, -1, 19, Color(0.2, 0.2, 0.25))


func _wrap(s: String, w: float, size: int) -> Array:
	var out := []
	var l := ""
	for q in s.split(" "):
		if _wide(pen, l + " " + q, size) > w and l:
			out.append(l)
			l = q
		else:
			l = l + " " + q if l else q
	out.append(l)
	return out


func _plan(r: Rect2, ink: Color) -> void:
	var rooms: Dictionary = g.house.rooms
	var z: Vector2 = Vector2(g.plan.wide, g.plan.deep)
	var k := minf(r.size.x / z.x, (r.size.y - 18) / z.y)
	var o := r.position + Vector2(0.5 * (r.size.x - k * z.x), 0)
	for id in rooms:
		var m: Dictionary = rooms[id]
		if m.level != 0:
			continue
		var q := Rect2(o + Vector2(m.x0, m.z0) * k, Vector2(m.x1 - m.x0, m.z1 - m.z0) * k)
		if m.use == "kitchen":
			c.draw_rect(q, Color(1.0, 0.8, 0.4, 0.4))
		c.draw_rect(q, ink, false, 2.0)
		var w := _wide(pen, id, 14)
		c.draw_string(pen, q.get_center() + Vector2(-0.5 * minf(w, q.size.x), 5), id if w < q.size.x + 8 else id.left(4), HORIZONTAL_ALIGNMENT_LEFT, -1, 14, ink)
	for h in g.house.holes:
		if h.level == 0 and h.kind in ["door", "arch", "glassdoor", "front"]:
			var p: Vector2 = o + (Vector2(h.mid, h.at) if h.axis == "x" else Vector2(h.at, h.mid)) * k
			var e := Vector2(0.5 * h.w * k, 0) if h.axis == "x" else Vector2(0, 0.5 * h.w * k)
			c.draw_line(p - e, p + e, Color("fff6cf"), 3.5)
	var st: Vector3 = g.stove.global_transform * Vector3(0.3, 0, 0.3)
	c.draw_rect(Rect2(o + Vector2(st.x, st.z) * k - Vector2(5, 5), Vector2(10, 10)), Color("b0342a"))
	var e: Vector3 = g.eater.global_position
	var up: bool = e.y > 1.0
	c.draw_circle(o + Vector2(e.x, e.z).clamp(Vector2(-1.5, -1.5), z + Vector2(1.5, 1.5)) * k, 5.5, Color("3f8f4a"))
	c.draw_string(pen, Vector2(r.position.x, r.end.y + 4), "red: stove   green: " + g.eater.label + (" (upstairs)" if up else ""), HORIZONTAL_ALIGNMENT_LEFT, -1, 15, ink)


func _end(s: Vector2) -> void:
	var good: bool = Yard.ended == 2
	c.draw_rect(Rect2(-10, -10, s.x + 20, s.y + 20), Color(0.05, 0.08, 0.05, 0.4) if good else Color(0.1, 0.02, 0.02, 0.5))
	_say(bold, Vector2(0, 0.42 * s.y), "BREAKFAST IS SERVED" if good else "NOT TODAY", 42, Color("ffe27a") if good else Color("ff8a70"), s.x, HORIZONTAL_ALIGNMENT_CENTER, 9)
	_say(text, Vector2(0, 0.42 * s.y + 40), ("%s is happy. Trust %d%%, done by 7:%02d" % [g.eater.label, roundi(100 * Yard.health), mini(59, int(60.0 * g.clock / g.limit))]) if good else g.news.text, 21, PAPER, s.x, HORIZONTAL_ALIGNMENT_CENTER)
