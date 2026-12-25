extends CanvasLayer

var blind := DisplayServer.get_name() == "headless"
var root_box: Control
var craft_lbl: Label
var stats_lbl: Label
var stall_lbl: Label
var fuel_bar: ColorRect
var fuel_bg: ColorRect
var load_lbl: Label
var reticle: Control
var active := false
var _last_craft := ""
var _last_stats := ""
var _last_load := ""
var _last_stall := false
var _last_armed := false
var _last_fuel := -1.0
var _lock_screen := Vector2(-999, -999)
var _has_lock := false


func _ready() -> void:
	layer = 18
	if blind:
		return
	root_box = Control.new()
	root_box.set_anchors_preset(Control.PRESET_FULL_RECT)
	root_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(root_box)

	var panel := Panel.new()
	panel.position = Vector2(400, 400)
	panel.size = Vector2(226, 68)
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.07, 0.09, 0.13, 0.78)
	sb.border_color = Color(0.92, 0.72, 0.34, 0.88)
	sb.set_border_width_all(2)
	sb.set_corner_radius_all(6)
	panel.add_theme_stylebox_override("panel", sb)
	root_box.add_child(panel)

	craft_lbl = _make_label(Vector2(10, 5), 14, Color(1.0, 0.87, 0.48))
	panel.add_child(craft_lbl)

	stats_lbl = _make_label(Vector2(10, 24), 12, Color(0.92, 0.96, 1.0))
	panel.add_child(stats_lbl)

	fuel_bg = ColorRect.new()
	fuel_bg.position = Vector2(10, 46)
	fuel_bg.size = Vector2(204, 10)
	fuel_bg.color = Color(0.18, 0.2, 0.26, 0.9)
	panel.add_child(fuel_bg)

	fuel_bar = ColorRect.new()
	fuel_bar.position = Vector2(10, 46)
	fuel_bar.size = Vector2(204, 10)
	fuel_bar.color = Color(0.96, 0.65, 0.18)
	panel.add_child(fuel_bar)

	load_lbl = _make_label(Vector2(398, 378), 12, Color(0.58, 0.96, 1.0))
	root_box.add_child(load_lbl)

	stall_lbl = _make_label(Vector2(220, 128), 22, Color(1.0, 0.24, 0.16))
	stall_lbl.text = "STALL — NOSE DOWN / BOOST (A)"
	stall_lbl.visible = false
	root_box.add_child(stall_lbl)

	reticle = Control.new()
	reticle.set_anchors_preset(Control.PRESET_FULL_RECT)
	reticle.mouse_filter = Control.MOUSE_FILTER_IGNORE
	reticle.draw.connect(_draw_reticle)
	root_box.add_child(reticle)

	root_box.visible = false


func _make_label(pos: Vector2, sz: int, col: Color) -> Label:
	var l := Label.new()
	l.position = pos
	l.add_theme_font_size_override("font_size", sz)
	l.add_theme_color_override("font_color", col)
	l.add_theme_color_override("font_outline_color", Color(0.05, 0.05, 0.07, 0.95))
	l.add_theme_constant_override("outline_size", 3)
	return l


func show_flight(on: bool) -> void:
	active = on
	if not blind and root_box:
		root_box.visible = on


func update_flight(craft_name: String, spd: float, alt: float, energy: float, stalling: bool, armed: bool, cargo_text: String, lock_pt := Vector3.INF) -> void:
	if blind or not root_box or not active:
		return
	if craft_name != _last_craft:
		_last_craft = craft_name
		craft_lbl.text = craft_name
	var s_txt := "SPD %02d m/s   ALT %03d m" % [roundi(spd), roundi(alt)]
	if s_txt != _last_stats:
		_last_stats = s_txt
		stats_lbl.text = s_txt
	var ef := clampf(energy, 0.0, 1.0)
	if absf(ef - _last_fuel) > 0.015:
		_last_fuel = ef
		fuel_bar.size.x = 204.0 * ef
		fuel_bar.color = Color(0.98, 0.26, 0.18) if ef < 0.22 else Color(0.32, 0.86, 0.98) if armed else Color(0.96, 0.68, 0.2)
	if stalling != _last_stall:
		_last_stall = stalling
		stall_lbl.visible = stalling
	if cargo_text != _last_load:
		_last_load = cargo_text
		load_lbl.text = cargo_text
		load_lbl.visible = cargo_text != ""
	var redraw := armed != _last_armed
	_last_armed = armed
	var had_lock := _has_lock
	_has_lock = false
	if armed and lock_pt != Vector3.INF and not Yard.feel.get("bare", false):
		var cam := get_viewport().get_camera_3d()
		if cam and not cam.is_position_behind(lock_pt):
			var sp := cam.unproject_position(lock_pt)
			if sp.x > 16 and sp.x < 624 and sp.y > 16 and sp.y < 464:
				_has_lock = true
				if sp.distance_to(_lock_screen) > 2.5:
					_lock_screen = sp
					redraw = true
	if redraw or had_lock != _has_lock:
		reticle.queue_redraw()


func _draw_reticle() -> void:
	if not _last_armed:
		return
	var c := Vector2(320, 224)
	var col := Color(1.0, 0.86, 0.36, 0.8)
	reticle.draw_arc(c, 15.0, 0.0, TAU, 24, col, 1.8)
	reticle.draw_line(c + Vector2(-24, 0), c + Vector2(-10, 0), col, 1.8)
	reticle.draw_line(c + Vector2(10, 0), c + Vector2(24, 0), col, 1.8)
	reticle.draw_line(c + Vector2(0, -24), c + Vector2(0, -10), col, 1.8)
	reticle.draw_line(c + Vector2(0, 10), c + Vector2(0, 24), col, 1.8)
	if _has_lock:
		var lc := Color(1.0, 0.32, 0.22, 0.92)
		reticle.draw_arc(_lock_screen, 19.0, 0.0, TAU, 20, lc, 2.2)
		reticle.draw_line(_lock_screen + Vector2(-24, -24), _lock_screen + Vector2(-12, -24), lc, 2.0)
		reticle.draw_line(_lock_screen + Vector2(12, -24), _lock_screen + Vector2(24, -24), lc, 2.0)
		reticle.draw_line(_lock_screen + Vector2(-24, 24), _lock_screen + Vector2(-12, 24), lc, 2.0)
		reticle.draw_line(_lock_screen + Vector2(12, 24), _lock_screen + Vector2(24, 24), lc, 2.0)
