extends CanvasLayer

var hero: Node3D
var boss: Node3D
var game: Node3D
var embers := 0
var has_key := false
var goal_text := "Breach the Ruined Keep"
var prompt_text := ""
var _banner_text := ""
var _banner_color := Color(1.0, 0.78, 0.36)
var _banner_t := 0.0
var _banner_dur := 2.4
var _canvas: Control
var _font: Font
var _flask_icon: Texture2D
var _key_icon: Texture2D
var _hp_lag := 1.0
var _boss_lag := 1.0
var _seen := DisplayServer.get_name() != "headless"


func _ready() -> void:
	layer = 12
	if not _seen:
		set_process(false)
		return
	_font = Lib.font("cinzel")
	if _font == null:
		_font = Lib.font("bold")
	_flask_icon = Lib.icon("health potion")
	_key_icon = Lib.icon("skeleton key")
	_canvas = Control.new()
	_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_canvas.draw.connect(_draw)
	add_child(_canvas)


func show_banner(text: String, color := Color(0.98, 0.78, 0.36), seconds := 2.4) -> void:
	_banner_text = text
	_banner_color = color
	_banner_dur = seconds
	_banner_t = seconds


func _process(d: float) -> void:
	if not _seen:
		return
	var hp := clampf(Yard.health, 0.0, 1.0)
	_hp_lag = move_toward(_hp_lag, hp, d * 0.45) if _hp_lag > hp else hp
	if is_instance_valid(boss) and not boss.dead and boss.engaged:
		var bhp := clampf(boss.hearts / maxf(boss.hearts_max, 0.01), 0.0, 1.0)
		_boss_lag = move_toward(_boss_lag, bhp, d * 0.4) if _boss_lag > bhp else bhp
	else:
		_boss_lag = 1.0
	if _banner_t > 0.0:
		_banner_t = maxf(0.0, _banner_t - d)
	if is_instance_valid(_canvas):
		_canvas.queue_redraw()


func _draw() -> void:
	var sz := _canvas.size
	if sz.x < 10.0:
		return
	var s := clampf(sz.y / 480.0, 0.5, 2.0)

	# --- Top-left: Health, Stamina, Ash Flask, Key ---
	var x0 := 18.0 * s
	var y0 := 16.0 * s
	var hp_w := 178.0 * s
	var hp_h := 13.0 * s
	var st_w := 142.0 * s
	var st_h := 9.0 * s

	# Dark wrought-iron frame behind bars
	_canvas.draw_rect(Rect2(x0 - 4 * s, y0 - 4 * s, hp_w + 8 * s, hp_h + st_h + 15 * s), Color(0.06, 0.05, 0.05, 0.78))
	_canvas.draw_rect(Rect2(x0 - 4 * s, y0 - 4 * s, hp_w + 8 * s, hp_h + st_h + 15 * s), Color(0.42, 0.35, 0.28, 0.75), false, 1.5 * s)

	# Health bar (crimson with golden trailing damage)
	_canvas.draw_rect(Rect2(x0, y0, hp_w, hp_h), Color(0.14, 0.05, 0.05, 0.95))
	_canvas.draw_rect(Rect2(x0, y0, hp_w * _hp_lag, hp_h), Color(0.86, 0.62, 0.22, 0.95))
	_canvas.draw_rect(Rect2(x0, y0, hp_w * clampf(Yard.health, 0.0, 1.0), hp_h), Color(0.76, 0.14, 0.12, 1.0))
	_canvas.draw_rect(Rect2(x0, y0, hp_w * clampf(Yard.health, 0.0, 1.0), hp_h * 0.35), Color(1.0, 0.38, 0.28, 0.32))

	# Stamina bar (moss-emerald / amber when exhausted)
	var st_y := y0 + hp_h + 6 * s
	var wind := float(hero.wind) if is_instance_valid(hero) else 1.0
	var tired := bool(hero._tired) if is_instance_valid(hero) else false
	_canvas.draw_rect(Rect2(x0, st_y, st_w, st_h), Color(0.06, 0.11, 0.07, 0.95))
	_canvas.draw_rect(Rect2(x0, st_y, st_w * clampf(wind, 0.0, 1.0), st_h), Color(0.76, 0.45, 0.18, 1.0) if tired else Color(0.24, 0.64, 0.34, 1.0))

	# Ash Flask counter + Key badge below bars
	var f_y := st_y + st_h + 10 * s
	var sips := int(hero.flask_sips) if is_instance_valid(hero) else 0
	var fmax := int(hero.flask_max) if is_instance_valid(hero) else 4
	_canvas.draw_rect(Rect2(x0 - 4 * s, f_y - 3 * s, 94 * s, 30 * s), Color(0.06, 0.05, 0.05, 0.78))
	_canvas.draw_rect(Rect2(x0 - 4 * s, f_y - 3 * s, 94 * s, 30 * s), Color(0.55, 0.40, 0.22, 0.85), false, 1.2 * s)
	if _flask_icon:
		_canvas.draw_texture_rect(_flask_icon, Rect2(x0 + 2 * s, f_y, 24 * s, 24 * s), false, Color(1.0, 0.68, 0.22) if sips > 0 else Color(0.35, 0.32, 0.30))
	_text(Vector2(x0 + 30 * s, f_y + 18 * s), "Y  %d/%d" % [sips, fmax], int(15 * s), Color(1.0, 0.88, 0.64) if sips > 0 else Color(0.55, 0.48, 0.44))

	if has_key:
		var kx := x0 + 100 * s
		_canvas.draw_rect(Rect2(kx, f_y - 3 * s, 84 * s, 30 * s), Color(0.08, 0.06, 0.04, 0.82))
		_canvas.draw_rect(Rect2(kx, f_y - 3 * s, 84 * s, 30 * s), Color(0.95, 0.76, 0.28, 0.9), false, 1.4 * s)
		if _key_icon:
			_canvas.draw_texture_rect(_key_icon, Rect2(kx + 4 * s, f_y + 1 * s, 22 * s, 22 * s), false, Color(1.0, 0.85, 0.32))
		_text(Vector2(kx + 30 * s, f_y + 18 * s), "KEY", int(14 * s), Color(1.0, 0.90, 0.45))

	# --- Top-right: Goal objective & Embers counter ---
	var rx := sz.x - 18 * s
	var goal_w := maxf(180.0 * s, goal_text.length() * 8.2 * s + 22 * s)
	_canvas.draw_rect(Rect2(rx - goal_w, y0 - 4 * s, goal_w, 28 * s), Color(0.06, 0.05, 0.05, 0.75))
	_canvas.draw_rect(Rect2(rx - goal_w, y0 - 4 * s, goal_w, 28 * s), Color(0.52, 0.40, 0.26, 0.75), false, 1.2 * s)
	_text(Vector2(rx - goal_w + 10 * s, y0 + 16 * s), goal_text, int(14 * s), Color(0.96, 0.88, 0.72))

	var emb_str := "EMBERS  %d" % embers
	var emb_w := 128.0 * s
	_canvas.draw_rect(Rect2(rx - emb_w, y0 + 30 * s, emb_w, 24 * s), Color(0.06, 0.05, 0.05, 0.75))
	_canvas.draw_rect(Rect2(rx - emb_w, y0 + 30 * s, emb_w, 24 * s), Color(0.68, 0.42, 0.18, 0.75), false, 1.2 * s)
	_text(Vector2(rx - emb_w + 10 * s, y0 + 47 * s), emb_str, int(13 * s), Color(1.0, 0.74, 0.36))

	# --- Lock-on reticle in 3D -> 2D ---
	if is_instance_valid(hero) and is_instance_valid(hero.foe):
		var cam := get_viewport().get_camera_3d()
		if cam:
			var target_h := float(hero.foe.get("tall")) if "tall" in hero.foe else 1.7
			var wp: Vector3 = hero.foe.global_position + Vector3(0, target_h * 0.56, 0)
			if not cam.is_position_behind(wp):
				var sp := cam.unproject_position(wp)
				_canvas.draw_circle(sp, 7.5 * s, Color(0.05, 0.04, 0.04, 0.6))
				_canvas.draw_arc(sp, 9.5 * s, 0.0, TAU, 24, Color(1.0, 0.86, 0.45, 0.95), 2.0 * s)
				_canvas.draw_circle(sp, 3.0 * s, Color(1.0, 0.95, 0.75, 1.0))

	# --- Contextual [X] prompt ---
	if prompt_text != "":
		var pw := maxf(180.0 * s, prompt_text.length() * 8.6 * s + 44 * s)
		var px := (sz.x - pw) * 0.5
		var py := sz.y - (94.0 if is_instance_valid(boss) and boss.engaged and not boss.dead else 54.0) * s
		_canvas.draw_rect(Rect2(px, py, pw, 30 * s), Color(0.06, 0.05, 0.05, 0.84))
		_canvas.draw_rect(Rect2(px, py, pw, 30 * s), Color(0.78, 0.62, 0.34, 0.88), false, 1.5 * s)
		_text(Vector2(px + 14 * s, py + 21 * s), "[X]  " + prompt_text, int(15 * s), Color(1.0, 0.94, 0.80))

	# --- Boss health bar along bottom ---
	if is_instance_valid(boss) and boss.engaged and not boss.dead:
		var bw := sz.x * 0.68
		var bh := 14.0 * s
		var bx := (sz.x - bw) * 0.5
		var by := sz.y - 40.0 * s
		var title: String = boss.boss_title + ("  —  CINDER UNBOUND" if boss.phase >= 2 else "")
		_text(Vector2(bx, by - 7 * s), title, int(15 * s), Color(1.0, 0.84, 0.58) if boss.phase == 1 else Color(1.0, 0.52, 0.22))
		_canvas.draw_rect(Rect2(bx - 3 * s, by - 3 * s, bw + 6 * s, bh + 6 * s), Color(0.05, 0.04, 0.04, 0.88))
		_canvas.draw_rect(Rect2(bx - 3 * s, by - 3 * s, bw + 6 * s, bh + 6 * s), Color(0.72, 0.45, 0.22, 0.9), false, 1.6 * s)
		var pct := clampf(boss.hearts / maxf(boss.hearts_max, 0.01), 0.0, 1.0)
		_canvas.draw_rect(Rect2(bx, by, bw, bh), Color(0.14, 0.05, 0.04, 0.95))
		_canvas.draw_rect(Rect2(bx, by, bw * _boss_lag, bh), Color(0.92, 0.64, 0.20, 0.95))
		_canvas.draw_rect(Rect2(bx, by, bw * pct, bh), Color(0.78, 0.14, 0.10, 1.0) if boss.phase == 1 else Color(0.92, 0.28, 0.08, 1.0))
		# Phase II threshold notch at 50%
		_canvas.draw_line(Vector2(bx + bw * 0.5, by), Vector2(bx + bw * 0.5, by + bh), Color(0.95, 0.85, 0.60, 0.7), 1.5 * s)

	# --- Dramatic Center Banner (YOU DIED / CAMP FIRE KINDLED / LORD OF ASH FELLED) ---
	if _banner_t > 0.0 and _banner_text != "":
		var k := minf(1.0, minf(_banner_t / 0.45, (_banner_dur - _banner_t) / 0.25))
		var bh2 := 48.0 * s
		var by2 := sz.y * 0.20
		_canvas.draw_rect(Rect2(0, by2, sz.x, bh2), Color(0.03, 0.02, 0.02, 0.62 * k))
		_canvas.draw_line(Vector2(sz.x * 0.14, by2), Vector2(sz.x * 0.86, by2), Color(_banner_color, 0.65 * k), 1.5 * s)
		_canvas.draw_line(Vector2(sz.x * 0.14, by2 + bh2), Vector2(sz.x * 0.86, by2 + bh2), Color(_banner_color, 0.65 * k), 1.5 * s)
		var fsize := int(24 * s)
		var tw := _font.get_string_size(_banner_text, HORIZONTAL_ALIGNMENT_LEFT, -1, fsize).x
		_text(Vector2((sz.x - tw) * 0.5, by2 + 33 * s), _banner_text, fsize, Color(_banner_color, k))


func _text(pos: Vector2, msg: String, size: int, color: Color) -> void:
	if _font == null:
		return
	_canvas.draw_string(_font, pos + Vector2(1.5, 1.5), msg, HORIZONTAL_ALIGNMENT_LEFT, -1, size, Color(0.0, 0.0, 0.0, color.a * 0.85))
	_canvas.draw_string(_font, pos, msg, HORIZONTAL_ALIGNMENT_LEFT, -1, size, color)
