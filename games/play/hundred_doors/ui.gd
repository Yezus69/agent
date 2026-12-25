extends CanvasLayer
## Diegetic near-object prompts, visual sound cues, room/floor nameplate, and held-item indicator.
## Never draws an arrow from afar: prompts only appear when the player is close to something usable.

var blind := DisplayServer.get_name() == "headless"
var board: Control
var font: Font

var room_label := ""
var room_sub := ""
var floor_text := ""
var held_text := ""
var prompt_text := ""
var prompt_btn := "X"
var prompt_world := Vector3.ZERO
var prompt_has_world := false
var progress_bar := -1.0
var progress_label := ""
var sounds := []  # [{"text", "color", "t", "max_t", "world", "has_world"}]
var clock := 0.0
var _dirty := true


func _ready() -> void:
	layer = 18
	process_mode = PROCESS_MODE_ALWAYS
	board = Control.new()
	board.set_anchors_preset(Control.PRESET_FULL_RECT)
	board.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(board)
	if not blind:
		font = Lib.font("readable", null)
		if font == null:
			font = ThemeDB.fallback_font
		board.draw.connect(_draw_ui)


func set_room(floor_num: int, room_num: int, total_rooms: int, title: String, subtitle := "") -> void:
	var nf := "ROOF TERRACE" if room_num > total_rooms else "FLOOR %d  ·  ROOM %d / %d" % [floor_num + 1, room_num, total_rooms]
	if nf != floor_text or title != room_label or subtitle != room_sub:
		floor_text = nf
		room_label = title
		room_sub = subtitle
		_dirty = true


func set_held(name_: String) -> void:
	if name_ != held_text:
		held_text = name_
		_dirty = true


func set_prompt(btn: String, text: String, at := Vector3.ZERO, has_world := false) -> void:
	if btn != prompt_btn or text != prompt_text or has_world != prompt_has_world or (has_world and at.distance_squared_to(prompt_world) > 0.01):
		prompt_btn = btn
		prompt_text = text
		prompt_world = at
		prompt_has_world = has_world
		_dirty = true


func set_work(frac: float, label := "") -> void:
	if absf(frac - progress_bar) > 0.015 or label != progress_label:
		progress_bar = frac
		progress_label = label
		_dirty = true


func sound(caption: String, color := Color(1.0, 0.9, 0.45), at := Vector3.INF) -> void:
	if blind:
		return
	sounds.append({
		"text": caption,
		"color": color,
		"t": 0.0,
		"max_t": 2.4,
		"world": at,
		"has_world": at != Vector3.INF,
	})
	if sounds.size() > 4:
		sounds.pop_front()
	_dirty = true


func _process(d: float) -> void:
	if blind:
		return
	clock += d
	if sounds.size() > 0:
		for s in sounds:
			s.t += d
		sounds = sounds.filter(func(s): return s.t < s.max_t)
		_dirty = true
	if prompt_has_world and prompt_text != "":
		_dirty = true
	if _dirty and (Yard.role != "stage" or Yard.tick == Yard.EVERY - 1):
		_dirty = false
		board.queue_redraw()


func _draw_ui() -> void:
	if blind or font == null:
		return
	var sz := board.size
	var k := minf(sz.x / 640.0, sz.y / 480.0)
	# Subtle room plate top-center (cleanly clear of top-left health/lives and top-right timer!)
	if room_label != "":
		var f_small := maxi(10, roundi(10.5 * k))
		var f_big := maxi(12, roundi(14.0 * k))
		var w1 := font.get_string_size(floor_text, HORIZONTAL_ALIGNMENT_LEFT, -1, f_small).x
		var w2 := font.get_string_size(room_label, HORIZONTAL_ALIGNMENT_LEFT, -1, f_big).x
		var bw := maxf(w1, w2) + 24.0 * k
		var bh := 36.0 * k
		var fx := (sz.x - bw) * 0.5
		var fy := 8.0 * k
		var r := Rect2(fx, fy, bw, bh)
		board.draw_rect(r, Color(0.08, 0.07, 0.11, 0.78), true)
		board.draw_rect(r, Color(0.90, 0.74, 0.44, 0.88), false, maxf(1.5, 1.5 * k))
		board.draw_string(font, Vector2(fx + (bw - w1) * 0.5, fy + 13.0 * k), floor_text, HORIZONTAL_ALIGNMENT_LEFT, -1, f_small, Color(0.96, 0.84, 0.52))
		board.draw_string(font, Vector2(fx + (bw - w2) * 0.5, fy + 30.0 * k), room_label, HORIZONTAL_ALIGNMENT_LEFT, -1, f_big, Color(0.99, 0.97, 0.92))

	# Held item badge bottom-left (cleanly above the bottom-center Goal card!)
	if held_text != "":
		var f_h := maxi(10, roundi(11.5 * k))
		var txt := "Holding: " + held_text + "  [X] Use/Put  [B] Throw"
		var tw := font.get_string_size(txt, HORIZONTAL_ALIGNMENT_LEFT, -1, f_h).x
		var rect := Rect2(12.0 * k, sz.y - 116.0 * k, tw + 18.0 * k, 24.0 * k)
		board.draw_rect(rect, Color(0.09, 0.11, 0.14, 0.84), true)
		board.draw_rect(rect, Color(0.95, 0.78, 0.35, 0.92), false, maxf(1.5, 1.5 * k))
		board.draw_string(font, Vector2(rect.position.x + 9.0 * k, rect.position.y + 17.0 * k), txt, HORIZONTAL_ALIGNMENT_LEFT, -1, f_h, Color(1.0, 0.96, 0.85))

	# Proximity small button sign (ONLY when near something usable!)
	if prompt_text != "":
		var pos := Vector2(sz.x * 0.5, sz.y * 0.78)
		if prompt_has_world:
			var cam := get_viewport().get_camera_3d()
			if cam and not cam.is_position_behind(prompt_world):
				var sp := cam.unproject_position(prompt_world)
				if sp.x > 60.0 * k and sp.x < sz.x - 60.0 * k and sp.y > 60.0 * k and sp.y < sz.y - 50.0 * k:
					pos = sp
		var f_p := maxi(11, roundi(13.0 * k))
		var f_b := maxi(11, roundi(13.0 * k))
		var tw := font.get_string_size(prompt_text, HORIZONTAL_ALIGNMENT_LEFT, -1, f_p).x
		var bw := tw + 46.0 * k
		var bh := 26.0 * k
		var x0 := clampf(pos.x - bw * 0.5, 12.0 * k, sz.x - bw - 12.0 * k)
		var y0 := clampf(pos.y - bh * 0.5, 56.0 * k, sz.y - bh - 48.0 * k)
		var pr := Rect2(x0, y0, bw, bh)
		board.draw_rect(pr, Color(0.07, 0.08, 0.12, 0.86), true)
		board.draw_rect(pr, Color(0.94, 0.82, 0.48, 0.95), false, maxf(1.5, 1.5 * k))
		# Button badge circle/pill
		var badge := Rect2(x0 + 4.0 * k, y0 + 3.0 * k, 22.0 * k, 20.0 * k)
		board.draw_rect(badge, Color(0.95, 0.76, 0.25, 1.0), true)
		var btn_w := font.get_string_size(prompt_btn, HORIZONTAL_ALIGNMENT_LEFT, -1, f_b).x
		board.draw_string(font, Vector2(badge.position.x + (badge.size.x - btn_w) * 0.5, y0 + 18.0 * k), prompt_btn, HORIZONTAL_ALIGNMENT_LEFT, -1, f_b, Color(0.08, 0.06, 0.05))
		board.draw_string(font, Vector2(x0 + 32.0 * k, y0 + 18.0 * k), prompt_text, HORIZONTAL_ALIGNMENT_LEFT, -1, f_p, Color(0.98, 0.97, 0.93))

	# Work / turn wheel / cooking progress bar
	if progress_bar >= 0.0:
		var bw := 170.0 * k
		var bh := 18.0 * k
		var x0 := (sz.x - bw) * 0.5
		var y0 := sz.y * 0.70
		board.draw_rect(Rect2(x0 - 3, y0 - 3, bw + 6, bh + 6), Color(0.06, 0.07, 0.1, 0.82), true)
		board.draw_rect(Rect2(x0, y0, bw * clampf(progress_bar, 0.0, 1.0), bh), Color(0.32, 0.88, 0.45, 0.95), true)
		board.draw_rect(Rect2(x0, y0, bw, bh), Color(0.95, 0.86, 0.55, 0.9), false, 1.5)
		if progress_label != "":
			var fl := maxi(10, roundi(11.0 * k))
			var lw := font.get_string_size(progress_label, HORIZONTAL_ALIGNMENT_LEFT, -1, fl).x
			board.draw_string(font, Vector2((sz.x - lw) * 0.5, y0 - 6.0 * k), progress_label, HORIZONTAL_ALIGNMENT_LEFT, -1, fl, Color(1.0, 0.96, 0.82))

	# Visual sound cues ("*CLICK!*", "*RING RING!*", etc.) cleanly below top-right clock
	var sy := 92.0 * k
	for s in sounds:
		var alpha := clampf(1.0 - maxf(0.0, (s.t - 1.5) / 0.9), 0.0, 1.0)
		var f_s := maxi(11, roundi(13.0 * k))
		var txt: String = s.text
		var tw := font.get_string_size(txt, HORIZONTAL_ALIGNMENT_LEFT, -1, f_s).x
		var cx := sz.x - tw - 26.0 * k
		var cy := sy - 8.0 * k * minf(s.t * 2.0, 1.0)
		var bg := Rect2(cx - 10.0 * k, cy - 15.0 * k, tw + 20.0 * k, 22.0 * k)
		board.draw_rect(bg, Color(0.06, 0.07, 0.11, 0.78 * alpha), true)
		board.draw_rect(bg, Color(s.color.r, s.color.g, s.color.b, 0.9 * alpha), false, 1.5)
		board.draw_string(font, Vector2(cx, cy), txt, HORIZONTAL_ALIGNMENT_LEFT, -1, f_s, Color(s.color.r, s.color.g, s.color.b, alpha))
		# Optional radiating ripple circle in world space (e.g. ringing phone / unlocking door)
		if s.has_world and s.t < 1.0:
			var cam := get_viewport().get_camera_3d()
			if cam and not cam.is_position_behind(s.world):
				var sp := cam.unproject_position(s.world)
				if sp.x > 0 and sp.x < sz.x and sp.y > 0 and sp.y < sz.y:
					var rad: float = (12.0 + 38.0 * float(s.t)) * k
					board.draw_arc(sp, rad, 0.0, TAU, 24, Color(s.color.r, s.color.g, s.color.b, (1.0 - s.t) * 0.85), 2.2 * k)
		sy += 28.0 * k
