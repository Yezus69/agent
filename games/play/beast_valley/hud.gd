extends CanvasLayer
## Crisp, readable Hunter HUD for Beast Valley (designed for 640x480 and legible at 320x240).
## Draws Health, Stamina, 3 Falls, Sun-Dial Countdown, Boss Bar + Weak-Spot Break Badges,
## Active Weapon + Pouch (Potions, Herbs, Traps), Compass Direction, Context Prompt, and Event Toasts.

var game: Node3D
var canvas: Control
var font_bold: Font
var font_reg: Font
var icons := {}
var toast_text := ""
var toast_color := Color(1.0, 0.88, 0.42)
var toast_t := 0.0
var _seen := DisplayServer.get_name() != "headless"


func _ready() -> void:
	layer = 10
	if not _seen:
		set_process(false)
		return
	font_bold = Lib.font("bold")
	font_reg = Lib.font("readable")
	for k in [
		["heart", "heart"], ["heart_empty", "heart-empty"], ["sword", "two-handed-sword"],
		["spear", "spear-hook"], ["bow", "bow-arrow"], ["potion", "health-potion"],
		["herb", "oak-leaf"], ["sun", "sun"], ["horse", "horse-head"],
		["dragon", "dragon-head"], ["skull", "skull-crossed-bones"], ["trap", "claw-hammer"],
	]:
		icons[k[0]] = Lib.icon(k[1])

	canvas = Control.new()
	canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	canvas.mouse_filter = Control.MOUSE_FILTER_IGNORE
	canvas.draw.connect(_draw_hud)
	add_child(canvas)


func show_toast(msg: String, col := Color(1.0, 0.88, 0.42), secs := 2.6) -> void:
	if not _seen:
		return
	toast_text = msg
	toast_color = col
	toast_t = secs


func _process(d: float) -> void:
	if toast_t > 0.0:
		toast_t = maxf(0.0, toast_t - d)
	if canvas:
		canvas.queue_redraw()


func _draw_hud() -> void:
	if not is_instance_valid(game) or not is_instance_valid(game.hero):
		return
	var sz := canvas.size
	var w := sz.x
	var h := sz.y

	# ---- Top-Left: Hunter Health, Stamina, 3 Falls ----
	_panel(Rect2(10, 10, 218, 62))
	var hp := clampf(Yard.health, 0.0, 1.0)
	var stam := clampf(game.hero.wind, 0.0, 1.0)
	_bar(Rect2(18, 18, 202, 15), hp, Color(0.86, 0.17, 0.16) if hp > 0.3 else Color(1.0, 0.25, 0.15), Color(0.22, 0.06, 0.07))
	_bar(Rect2(18, 37, 168, 9), stam, Color(0.28, 0.82, 0.36), Color(0.08, 0.18, 0.10))

	# 3 Lives / Falls remaining
	var left_lives := maxi(0, 3 - Yard.deaths)
	for i in 3:
		var ix := 18.0 + i * 20.0
		var tex: Texture2D = icons.heart if i < left_lives else icons.heart_empty
		canvas.draw_texture_rect(tex, Rect2(ix, 50, 16, 16), false, Color(0.98, 0.28, 0.26) if i < left_lives else Color(0.5, 0.5, 0.55, 0.6))
	var mount_tag: String = "MOUNTED" if game.mounted else (str(game.valley.biome.title) if game.valley and game.valley.biome else "")
	_text(Vector2(80, 63), mount_tag.left(24), 10, Color(0.95, 0.9, 0.72), font_reg)

	# ---- Top-Right: Sunset Timer Dial ----
	var frac := clampf(game.time_left / maxf(game.time_limit, 1.0), 0.0, 1.0)
	var mins := int(game.time_left) / 60
	var secs := int(game.time_left) % 60
	var sun_col := Color(1.0, 0.88, 0.35).lerp(Color(1.0, 0.32, 0.16), 1.0 - frac)
	_panel(Rect2(w - 128, 10, 118, 52))
	canvas.draw_texture_rect(icons.sun, Rect2(w - 120, 17, 24, 24), false, sun_col)
	_text(Vector2(w - 90, 35), "%d:%02d" % [mins, secs], 18, sun_col, font_bold)
	_bar(Rect2(w - 118, 46, 98, 7), frac, sun_col, Color(0.18, 0.12, 0.16))

	# ---- Top-Center: Objective Banner & Compass / Boss HP Bar ----
	var show_boss: bool = is_instance_valid(game.beast) and not game.beast.dead and (game.beast.engaged or game.tracks_found >= 3)
	if show_boss:
		var bw := minf(280.0, w - 344.0)
		var bx := (w - bw) * 0.5
		_panel(Rect2(bx - 6, 10, bw + 12, 62))
		var b_name: String = game.beast.spec.title.to_upper()
		if game.beast.enraged:
			b_name += " [ENRAGED]"
		_text_center(Vector2(w * 0.5, 25), b_name, 13, Color(1.0, 0.86, 0.52), font_bold)
		var bhp := clampf(game.beast.hp / maxf(game.beast.hp_max, 1.0), 0.0, 1.0)
		var b_col := Color(0.94, 0.32, 0.16) if game.beast.enraged else Color(0.88, 0.22, 0.20)
		_bar(Rect2(bx, 31, bw, 13), bhp, b_col, Color(0.18, 0.06, 0.08))
		# 3 Breakable Weak-Spot Badges (HORN / WING / TAIL)
		var pids := ["horn", "wing", "tail"]
		var pill_w := (bw - 12.0) / 3.0
		for i in 3:
			var pd: Dictionary = game.beast.parts[pids[i]]
			var rx := bx + i * (pill_w + 6.0)
			var broken: bool = pd.broken
			var bg := Color(0.18, 0.18, 0.22, 0.85) if broken else Color(0.28, 0.20, 0.08, 0.92)
			var bd := Color(0.45, 0.45, 0.5, 0.7) if broken else Color(1.0, 0.78, 0.24)
			canvas.draw_rect(Rect2(rx, 49, pill_w, 17), bg)
			canvas.draw_rect(Rect2(rx, 49, pill_w, 17), bd, false, 1.5)
			var lbl: String = ("X " if broken else "") + pd.label
			_text_center(Vector2(rx + pill_w * 0.5, 62), lbl, 11, Color(0.62, 0.62, 0.68) if broken else Color(1.0, 0.94, 0.65), font_bold)
	else:
		var obj_w := minf(260.0, w - 344.0)
		var ox := (w - obj_w) * 0.5
		_panel(Rect2(ox, 10, obj_w, 42))
		_text_center(Vector2(w * 0.5, 28), game.objective_label(), 13, Color(1.0, 0.92, 0.62), font_bold)
		_text_center(Vector2(w * 0.5, 44), "Tracks %d/3  |  Herbs %d" % [game.tracks_found, game.herbs], 11, Color(0.84, 0.92, 0.84), font_reg)

	# Subtle Compass Direction Arrow pointing toward active objective
	if not Yard.feel.get("bare", false):
		_draw_compass(w)

	# ---- Bottom-Left: Active Weapon & Hunter's Pouch ----
	_panel(Rect2(10, h - 76, 246, 66))
	var wpn: Dictionary = game.WEAPONS[game.weapon_idx]
	var w_icon: Texture2D = icons.get(wpn.icon, icons.sword)
	canvas.draw_rect(Rect2(16, h - 68, 44, 48), Color(0.18, 0.16, 0.14, 0.9))
	canvas.draw_rect(Rect2(16, h - 68, 44, 48), Color(0.95, 0.78, 0.35), false, 1.5)
	canvas.draw_texture_rect(w_icon, Rect2(20, h - 64, 36, 36), false, Color(1.0, 0.92, 0.72))
	var wpn_lbl: String = wpn.label + (" [SHARP]" if game.blade_sharp else "")
	_text(Vector2(68, h - 52), wpn_lbl, 13 if game.blade_sharp else 14, Color(1.0, 0.94, 0.55) if game.blade_sharp else Color(1.0, 0.92, 0.65), font_bold)
	_text(Vector2(68, h - 37), "[D-Right] Swap Weapon", 10, Color(0.75, 0.78, 0.82), font_reg)

	# Pouch counters: Potions [Y], Herbs, Traps [D-Down]
	var py := h - 30.0
	canvas.draw_texture_rect(icons.potion, Rect2(68, py, 16, 16), false, Color(0.35, 0.95, 0.48))
	_text(Vector2(86, py + 13), "x%d[Y]" % game.potions, 12, Color(0.88, 1.0, 0.88), font_bold)
	canvas.draw_texture_rect(icons.herb, Rect2(134, py, 16, 16), false, Color(0.52, 0.95, 0.36))
	_text(Vector2(152, py + 13), "x%d" % game.herbs, 12, Color(0.86, 0.98, 0.78), font_bold)
	canvas.draw_texture_rect(icons.trap, Rect2(178, py, 16, 16), false, Color(1.0, 0.72, 0.28))
	_text(Vector2(196, py + 13), "x%d" % game.trap_kits, 12, Color(1.0, 0.88, 0.65), font_bold)

	# ---- Bottom-Center: Context Interaction Prompt (above bottom-left weapon box so it never overlaps!) ----
	if game.prompt_text != "":
		var pw := maxf(180.0, game.prompt_text.length() * 8.2 + 28.0)
		var pr := Rect2((w - pw) * 0.5, h - 108, pw, 30)
		_panel(pr, Color(0.08, 0.10, 0.12, 0.88), Color(1.0, 0.84, 0.35))
		_text_center(Vector2(w * 0.5, h - 88), game.prompt_text, 13, Color(1.0, 0.96, 0.78), font_bold)

	# ---- Center-Upper: Dramatic Event Toast ----
	if toast_t > 0.0 and toast_text != "":
		var alpha := clampf(toast_t * 2.0, 0.0, 1.0)
		var tw := maxf(220.0, toast_text.length() * 9.5 + 32.0)
		var tr := Rect2((w - tw) * 0.5, 92, tw, 34)
		_panel(tr, Color(0.06, 0.06, 0.09, 0.82 * alpha), Color(toast_color.r, toast_color.g, toast_color.b, alpha))
		_text_center(Vector2(w * 0.5, 115), toast_text, 16, Color(toast_color.r, toast_color.g, toast_color.b, alpha), font_bold)


func _draw_compass(w: float) -> void:
	var cam := game.get_viewport().get_camera_3d()
	if cam == null:
		return
	var target: Vector3 = game.compass_target()
	var to: Vector3 = target - game.hero.global_position
	var dist := Vector2(to.x, to.z).length()
	if dist < 2.5:
		return
	var cam_fwd := -cam.global_basis.z
	var cam_yaw := atan2(cam_fwd.x, cam_fwd.z)
	var tgt_yaw := atan2(to.x, to.z)
	var rel := wrapf(tgt_yaw - cam_yaw, -PI, PI)
	var cx := w * 0.5
	var cy := 78.0 if (is_instance_valid(game.beast) and not game.beast.dead and (game.beast.engaged or game.tracks_found >= 3)) else 60.0
	var sx := clampf(-rel / (PI * 0.6), -1.0, 1.0) * 90.0
	var px := cx + sx
	var arrow := "<" if rel > 0.45 else (">" if rel < -0.45 else "v")
	_text_center(Vector2(px, cy), "%s %dm" % [arrow, int(dist)], 11, Color(1.0, 0.9, 0.45), font_bold)


func _panel(r: Rect2, bg := Color(0.07, 0.08, 0.10, 0.78), border := Color(0.65, 0.58, 0.44, 0.75)) -> void:
	canvas.draw_rect(r, bg)
	canvas.draw_rect(r, border, false, 1.5)


func _bar(r: Rect2, frac: float, fg: Color, bg: Color) -> void:
	canvas.draw_rect(r, bg)
	var fw := maxf(0.0, r.size.x * clampf(frac, 0.0, 1.0))
	if fw > 0.5:
		canvas.draw_rect(Rect2(r.position, Vector2(fw, r.size.y)), fg)
		canvas.draw_rect(Rect2(r.position, Vector2(fw, r.size.y * 0.35)), fg.lightened(0.28))
	canvas.draw_rect(r, Color(0.04, 0.04, 0.05, 0.9), false, 1.2)


func _text(at: Vector2, s: String, size: int, col: Color, f: Font) -> void:
	canvas.draw_string(f, at + Vector2(1, 1), s, HORIZONTAL_ALIGNMENT_LEFT, -1, size, Color(0, 0, 0, 0.85))
	canvas.draw_string(f, at, s, HORIZONTAL_ALIGNMENT_LEFT, -1, size, col)


func _text_center(at: Vector2, s: String, size: int, col: Color, f: Font) -> void:
	var w := f.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x
	_text(Vector2(at.x - w * 0.5, at.y), s, size, col, f)
