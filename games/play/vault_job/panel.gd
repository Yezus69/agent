extends CanvasLayer
## What the thief knows: how well one is seen, how light it is, coins, dust, card, the code so far, the house plan with one's own place on it,
## what people say, the clock of the police. It only shows; nothing here decides anything.

var g
var board: Control
var font: Font
var clock := 0.0
var dark := 0.0
var words := ""
var sayings := []  # [node, text, up, seconds]
var signs := []  # [node, "?" or "!", colour, up, seconds]
var rings := []  # [at, far, t]
var code_t := 0.0
var eye := 0.0
var glow := 0.3
var seen := DisplayServer.get_name() != "headless"


func _ready() -> void:
	layer = 18
	process_mode = PROCESS_MODE_ALWAYS
	set_process(seen)
	if not seen:
		return
	board = Control.new()
	board.set_anchors_preset(Control.PRESET_FULL_RECT)
	board.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(board)
	var f := FontVariation.new()
	f.base_font = Lib.font("oswald", null) if Lib.has_method("font") else ThemeDB.fallback_font
	f.variation_opentype = {TextServerManager.get_primary_interface().name_to_tag("wght"): 500}
	font = f
	board.draw.connect(_draw_all)


func black(text: String) -> void:
	dark = 1.0
	words = text


func speak(who: Node3D, text: String, up: float) -> void:
	sayings = sayings.filter(func(s): return s[0] != who)
	sayings.append([who, text, up, 0.0])


func heard(at: Vector3, far: float) -> void:
	if seen:
		rings.append([at, far, 0.0])


func flash_code() -> void:
	code_t = 2.5


func _process(d: float) -> void:
	clock += d
	code_t -= d
	if g.over_ == 0:
		dark = maxf(0.0, dark - d / 1.7)
	eye = lerpf(eye, g.danger, minf(1.0, 8.0 * d))
	glow = lerpf(glow, g.light_ if not g.hidden else 0.0, minf(1.0, 6.0 * d))
	for s in sayings:
		s[3] += d
	sayings = sayings.filter(func(s): return s[3] < 2.6 and is_instance_valid(s[0]))
	for s in signs:
		s[4] += d
	signs = signs.filter(func(s): return s[4] < 1.3 and is_instance_valid(s[0]))
	for s in rings:
		s[2] += d
	rings = rings.filter(func(s): return s[2] < 0.55)
	board.queue_redraw()


func _text(at: Vector2, t: String, size: int, c: Color, mid := false) -> void:
	var w := font.get_string_size(t, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x
	var o := at - Vector2(w / 2 if mid else 0.0, 0)
	board.draw_string_outline(font, o, t, HORIZONTAL_ALIGNMENT_LEFT, -1, size, 5, Color(0, 0, 0, 0.55 * c.a))
	board.draw_string(font, o, t, HORIZONTAL_ALIGNMENT_LEFT, -1, size, c)


func _draw_all() -> void:
	var z := board.get_viewport_rect().size
	var k := z.y / 480.0
	var cam := get_viewport().get_camera_3d()
	if cam:
		_world(cam, k)
	_eye(Vector2(z.x / 2, 34 * k), k)
	var past: float = 1.0 - g.dawn / g.night  # from two in the night to six in the morning
	var clock_ := "%d:%02d" % [2 + int(past * 4.0), int(fmod(past * 240.0, 60.0))]
	_text(Vector2(z.x / 2, 68 * k), clock_, int(13 * k), Color(1, 0.5, 0.4) if g.dawn < 60.0 else Color(0.8, 0.88, 1.0, 0.8), true)
	_bag(Vector2(z.x - 14 * k, z.y - 18 * k), k)
	if g.got.has("plan") and not Yard.feel.get("bare", false):
		_plan(Rect2(z.x - 172 * k, 12 * k, 160 * k, 116 * k), k)
	if g.alarm and g.over_ == 0:
		var t := maxf(0.0, g.police)
		var c := Color(1, 0.3, 0.25) if fmod(clock, 1.0) < 0.5 else Color(1, 0.85, 0.8)
		_text(Vector2(z.x / 2, 94 * k), "POLICE  %d:%02d" % [int(t) / 60, int(t) % 60], int(22 * k), c, true)
		var a := 0.10 + 0.08 * sin(clock * 5.0)
		for e in [Rect2(0, 0, z.x, 5 * k), Rect2(0, z.y - 5 * k, z.x, 5 * k), Rect2(0, 0, 5 * k, z.y), Rect2(z.x - 5 * k, 0, 5 * k, z.y)]:
			board.draw_rect(e, Color(1, 0.1, 0.05, a * 3.0))
	if g.hidden:
		for i in 6:
			var w := (6 - i) * 9.0 * k
			board.draw_rect(Rect2(0, 0, w, z.y), Color(0, 0, 0, 0.16))
			board.draw_rect(Rect2(z.x - w, 0, w, z.y), Color(0, 0, 0, 0.16))
		_text(Vector2(z.x / 2, z.y - 84 * k), "HIDDEN", int(20 * k), Color(0.7, 0.95, 1.0, 0.9), true)
		_text(Vector2(z.x / 2, z.y - 62 * k), "X  come out", int(15 * k), Color(0.85, 0.95, 1.0, 0.8), true)
	if clock < 5.0:
		var a := clampf(5.0 - clock, 0, 1) * clampf(clock * 1.5, 0, 1)
		board.draw_rect(Rect2(0, z.y * 0.30, z.x, 96 * k), Color(0, 0, 0, 0.45 * a))
		_text(Vector2(z.x / 2, z.y * 0.30 + 46 * k), "QUIET HOUR", int(40 * k), Color(1.0, 0.86, 0.5, a), true)
		_text(Vector2(z.x / 2, z.y * 0.30 + 76 * k), "%s.  In the vault: %s." % [g.title, g.jewel_name], int(17 * k), Color(1, 1, 1, a), true)
	if dark > 0.0:
		board.draw_rect(Rect2(Vector2.ZERO, z), Color(0, 0, 0, clampf(dark * 1.4, 0, 0.94)))
		_text(Vector2(z.x / 2, z.y * 0.5), words, int(24 * k), Color(1, 0.92, 0.8, clampf(dark * 1.6, 0, 1)), true)


func _world(cam: Camera3D, k: float) -> void:
	for s in rings:  # what was heard
		var o: Vector3 = s[0] + Vector3(0, 0.1, 0)
		var t: float = s[2] / 0.55
		var pts := PackedVector2Array()
		var ok := true
		for i in 25:
			var a := TAU * i / 24.0
			var p := o + Vector3(cos(a), 0, sin(a)) * minf(s[1] * 0.35, 3.2) * t
			if cam.is_position_behind(p):
				ok = false
				break
			pts.append(cam.unproject_position(p))
		if ok:
			board.draw_polyline(pts, Color(1, 1, 1, 0.35 * (1.0 - t) * clampf(s[1] / 6.0, 0.3, 1.0)), 1.6 * k, true)
	for s in signs:
		var p: Vector3 = s[0].global_position + Vector3(0, s[3], 0)
		if not cam.is_position_behind(p):
			var at := cam.unproject_position(p) - Vector2(0, (30.0 + 10.0 * minf(1.0, s[4] * 5.0)) * k)
			var c: Color = s[2]
			c.a = clampf((1.3 - s[4]) * 4.0, 0, 1)
			board.draw_circle(at - Vector2(0, 10 * k), 15 * k, Color(0, 0, 0, 0.5 * c.a))
			_text(at, s[1], int(28 * k), c, true)
	for s in sayings:
		var p: Vector3 = s[0].global_position + Vector3(0, s[2] + 0.25, 0)
		if cam.is_position_behind(p):
			continue
		var at := cam.unproject_position(p)
		var size := int(15 * k)
		var w := font.get_string_size(s[1], HORIZONTAL_ALIGNMENT_LEFT, -1, size).x
		var a := clampf((2.6 - s[3]) * 3.0, 0, 1)
		var z := board.get_viewport_rect().size
		at.x = clampf(at.x, w / 2 + 12 * k, z.x - w / 2 - 12 * k)
		at.y = clampf(at.y, 60 * k, z.y - 60 * k)
		if at.y < 160 * k and (at.x - w / 2 < 240 * k or at.x + w / 2 > z.x - 180 * k):  # not under the goal, not under the map
			at.y = 160 * k
		var b := Rect2(at.x - w / 2 - 8 * k, at.y - 19 * k, w + 16 * k, 24 * k)
		var box := StyleBoxFlat.new()
		box.bg_color = Color(0.97, 0.96, 0.92, 0.94 * a)
		box.set_corner_radius_all(int(7 * k))
		board.draw_style_box(box, b)
		board.draw_colored_polygon(PackedVector2Array([Vector2(at.x - 5 * k, b.end.y - 1), Vector2(at.x + 5 * k, b.end.y - 1), Vector2(at.x, b.end.y + 7 * k)]), Color(0.97, 0.96, 0.92, 0.94 * a))
		board.draw_string(font, Vector2(at.x - w / 2, at.y - 1 * k), s[1], HORIZONTAL_ALIGNMENT_LEFT, -1, size, Color(0.1, 0.1, 0.14, a))


## An eye that opens and reddens as they notice, and a bar of light under it.
func _eye(at: Vector2, k: float) -> void:
	var open := 0.18 + 0.82 * eye
	var c := Color(0.75, 0.85, 0.95).lerp(Color(1.0, 0.75, 0.1), clampf(eye * 2.0, 0, 1)).lerp(Color(1.0, 0.15, 0.1), clampf(eye * 2.0 - 1.0, 0, 1))
	var up := PackedVector2Array()
	var low := PackedVector2Array()
	for i in 17:
		var t := i / 16.0
		var h := sin(t * PI) * 11.0 * k * open
		up.append(at + Vector2((t - 0.5) * 48 * k, -h))
		low.append(at + Vector2((0.5 - t) * 48 * k, h))
	board.draw_colored_polygon(up + low.slice(1, 16), Color(0, 0, 0, 0.45))
	board.draw_circle(at, 8.0 * k * minf(1.0, open * 1.1), c)
	board.draw_circle(at, 3.6 * k * minf(1.0, open * 1.1), Color(0.02, 0.02, 0.05))
	board.draw_polyline(up, c, 2.2 * k, true)
	board.draw_polyline(low, c, 2.2 * k, true)
	var bar := Rect2(at + Vector2(-26 * k, 17 * k), Vector2(52 * k, 4 * k))
	board.draw_rect(bar.grow(1.2 * k), Color(0, 0, 0, 0.5))
	board.draw_rect(Rect2(bar.position, Vector2(bar.size.x * glow, bar.size.y)), Color(1.0, 0.92, 0.6))


func _slot(x: float, y: float, w: float, k: float, on: bool) -> Rect2:
	var r := Rect2(x - w, y - 26 * k, w, 28 * k)
	board.draw_rect(r, Color(0.03, 0.05, 0.08, 0.6))
	board.draw_rect(r, Color(1, 1, 1, 0.22 if on else 0.08), false, 1.0)
	return r


func _bag(at: Vector2, k: float) -> void:
	var x := at.x
	var ink := Color(1, 1, 1, 0.95)
	var pale := Color(1, 1, 1, 0.3)
	# code
	var r := _slot(x, at.y, 74 * k, k, true)
	var hot := Color(1.0, 0.85, 0.35) if code_t > 0.0 and fmod(clock, 0.4) < 0.25 else ink
	_text(Vector2(r.position.x + 20 * k, at.y - 6 * k), g.halves.a if g.known.a else "_ _", int(17 * k), hot if g.known.a else pale, true)
	_text(Vector2(r.position.x + 54 * k, at.y - 6 * k), g.halves.b if g.known.b else "_ _", int(17 * k), hot if g.known.b else pale, true)
	x = r.position.x - 5 * k
	# card
	r = _slot(x, at.y, 34 * k, k, g.has_card)
	var c := Color(0.3, 1.0, 0.55) if g.has_card else pale
	board.draw_rect(Rect2(r.position + Vector2(9, 6) * k, Vector2(16, 17) * k), c, g.has_card, 1.0 if not g.has_card else -1.0)
	if g.has_card:
		board.draw_rect(Rect2(r.position + Vector2(12, 9) * k, Vector2(6, 5) * k), Color(0.05, 0.25, 0.12))
	x = r.position.x - 5 * k
	# dust and coins
	r = _slot(x, at.y, 46 * k, k, g.dust > 0)
	board.draw_circle(r.position + Vector2(13, 16) * k, 7 * k, Color(0.72, 0.6, 1.0) if g.dust > 0 else pale)
	board.draw_rect(Rect2(r.position + Vector2(9.5, 5) * k, Vector2(7, 5) * k), Color(0.72, 0.6, 1.0) if g.dust > 0 else pale)
	_text(r.position + Vector2(27 * k, 21 * k), str(g.dust), int(17 * k), ink if g.dust > 0 else pale)
	x = r.position.x - 5 * k
	r = _slot(x, at.y, 46 * k, k, g.coins > 0)
	board.draw_circle(r.position + Vector2(13, 14) * k, 8 * k, Color(1.0, 0.8, 0.25) if g.coins > 0 else pale)
	board.draw_circle(r.position + Vector2(13, 14) * k, 5 * k, Color(0.85, 0.6, 0.1) if g.coins > 0 else pale)
	_text(r.position + Vector2(27 * k, 21 * k), str(g.coins), int(17 * k), ink if g.coins > 0 else pale)
	x = r.position.x - 5 * k
	if g.has_drops and not g.got.has("asleep"):
		r = _slot(x, at.y, 30 * k, k, true)
		board.draw_circle(r.position + Vector2(15, 17) * k, 7 * k, Color(0.35, 0.75, 1.0))
		board.draw_rect(Rect2(r.position + Vector2(12, 4) * k, Vector2(6, 8) * k), Color(0.35, 0.75, 1.0))
		x = r.position.x - 5 * k
	if g.got.has("jewel"):
		r = _slot(x, at.y, 34 * k, k, true)
		var o: Vector2 = r.position + Vector2(17, 14) * k
		board.draw_colored_polygon(PackedVector2Array([o + Vector2(-9, -3) * k, o + Vector2(-5, -8) * k, o + Vector2(5, -8) * k, o + Vector2(9, -3) * k, o + Vector2(0, 9) * k]), g.jewel.tone)


func _plan(r: Rect2, k: float) -> void:
	var plan = g.house.plan
	var here: Vector3 = g.hero.global_position
	var f := clampi(floori((here.y + 0.8) / 4.0), 0, plan.grid.size() - 1)
	var b: Rect2 = g.house.bounds()
	board.draw_rect(r, Color(0.04, 0.10, 0.18, 0.72))
	board.draw_rect(r, Color(0.6, 0.8, 1.0, 0.5), false, 1.0)
	var s := minf((r.size.x - 14 * k) / b.size.x, (r.size.y - 26 * k) / b.size.y)
	var o := r.position + Vector2(r.size.x / 2, 6 * k + (r.size.y - 22 * k) / 2) - b.get_center() * s
	var marks := {"office a": "A", "office b": "B", "kitchen": "K", "fuse": "F", "vault": "V", "hall": "H", "guard": "G"}
	var step: String = g._step()
	var aim: String = {"card": "kitchen", "a": "office a", "b": "office b", "beams": "fuse", "vault": "vault", "jewel": "vault"}.get(step, "")
	for m in plan.rooms:
		if m.floor != f and not (m.use == "stairs" and f < m.floor + m.levels and f >= m.floor):
			continue
		var q := Rect2(o + Vector2(m.rect.position) * s, Vector2(m.rect.size) * s)
		var is_aim: bool = m.use == aim
		board.draw_rect(q, Color(1.0, 0.8, 0.3, 0.35 + 0.2 * sin(clock * 5.0)) if is_aim else Color(0.45, 0.65, 0.9, 0.16 if m.use != "corridor" else 0.3))
		board.draw_rect(q, Color(0.7, 0.85, 1.0, 0.75), false, 1.0)
		if marks.has(m.use):
			_text(q.get_center() + Vector2(0, 4 * k), marks[m.use], int(11 * k), Color(1, 0.95, 0.75), true)
		elif m.use == "stairs":
			for i in 4:
				var y := q.position.y + q.size.y * (i + 1) / 5.0
				board.draw_line(Vector2(q.position.x + 2, y), Vector2(q.end.x - 2, y), Color(0.7, 0.85, 1.0, 0.5), 1.0)
	for w in g.house.ways_in:
		if w.link.floor == f:
			var c: Vector2 = o + Vector2(w.link.at.x, w.link.at.z) * s
			board.draw_circle(c, 2.6 * k, Color(0.4, 1.0, 0.6) if g.house.p.is_open(w.key) else Color(1.0, 0.35, 0.3))
	var at := o + Vector2(here.x, here.z) * s
	at = at.clamp(r.position + Vector2(5, 5) * k, r.end - Vector2(5, 18) * k)
	var fw: Vector3 = g.hero.forward()
	var v := Vector2(fw.x, fw.z).normalized()
	var side := Vector2(-v.y, v.x)
	board.draw_colored_polygon(PackedVector2Array([at + v * 6 * k, at - v * 4 * k + side * 4 * k, at - v * 4 * k - side * 4 * k]), Color(1, 1, 1))
	var floors := ["CELLAR", "GROUND FLOOR", "UPPER FLOOR"]
	_text(Vector2(r.get_center().x, r.end.y - 5 * k), floors[clampi(f - g.house.ground + 1, 0, 2)], int(11 * k), Color(0.8, 0.9, 1.0, 0.9), true)
	if aim:
		var t = g.house.named.get(aim)
		if t and t.floor != f:
			var up: bool = t.floor > f
			var c := Vector2(r.end.x - 12 * k, r.end.y - 9 * k)
			var e := -1.0 if up else 1.0
			board.draw_colored_polygon(PackedVector2Array([c + Vector2(0, 5 * e) * k, c + Vector2(-5, -4 * e) * k, c + Vector2(5, -4 * e) * k]), Color(1.0, 0.8, 0.3))
