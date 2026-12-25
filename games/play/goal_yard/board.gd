extends CanvasLayer

var blind := DisplayServer.get_name() == "headless"

var my_name := "BLUE YARD"
var opp_name := "IRON SHINS"
var opp_habit := "AGGRESSIVE TACKLES"
var my_color := Color(0.18, 0.56, 0.96)
var opp_color := Color(0.90, 0.24, 0.20)
var my_score := 0
var opp_score := 0
var goal_cap := 3
var match_clock := 120.0
var golden_goal := false
var round_idx := 1
var round_total := 3

var charge_ratio := 0.0
var is_charging := false
var banner_text := ""
var banner_sub := ""
var banner_color := Color(1.0, 0.86, 0.25)
var banner_timer := 0.0
var lock_on_active := false

var court_half := Vector2(8.0, 13.5)
var radar_ball := Vector3.ZERO
var radar_players := []  # [{pos, side, human, keeper}]

var _panel: Control
var _font: Font


func _ready() -> void:
	layer = 18
	process_mode = PROCESS_MODE_ALWAYS
	if blind:
		return
	_font = Lib.font("bold", null)
	if _font == null:
		_font = ThemeDB.fallback_font
	_panel = Control.new()
	_panel.set_anchors_preset(Control.PRESET_FULL_RECT)
	_panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_panel.draw.connect(_draw_board)
	add_child(_panel)


func show_banner(main: String, sub := "", col := Color(1.0, 0.86, 0.25), secs := 1.8) -> void:
	banner_text = main
	banner_sub = sub
	banner_color = col
	banner_timer = secs


func _process(d: float) -> void:
	if blind:
		return
	if banner_timer > 0.0:
		banner_timer = maxf(0.0, banner_timer - d)
	if Yard.role != "stage" or Yard.tick == Yard.EVERY - 1:
		_panel.queue_redraw()


func _draw_board() -> void:
	if get_tree().paused:
		return
	var sz := _panel.size
	var cx := sz.x * 0.5

	# --- TOP-CENTER BROADCAST SCOREBUG (positioned cleanly clear of top-left health bar!) ---
	var bw := 296.0
	var bh := 40.0
	var bx := maxf(212.0, cx - bw * 0.5 + 32.0)
	var mid_x := bx + bw * 0.5
	var by := 8.0
	_panel.draw_rect(Rect2(bx - 2, by - 2, bw + 4, bh + 4), Color(0.04, 0.06, 0.10, 0.92))
	_panel.draw_rect(Rect2(bx, by, 102.0, bh), my_color.darkened(0.28))
	_panel.draw_rect(Rect2(bx + bw - 102.0, by, 102.0, bh), opp_color.darkened(0.28))
	_panel.draw_rect(Rect2(bx + 102.0, by, 92.0, bh), Color(0.07, 0.09, 0.14, 0.96))
	_panel.draw_rect(Rect2(bx, by, 102.0, 4.0), my_color.lightened(0.28))
	_panel.draw_rect(Rect2(bx + bw - 102.0, by, 102.0, 4.0), opp_color.lightened(0.28))

	var mins := int(match_clock) / 60
	var secs := int(match_clock) % 60
	var clk := "GOLDEN!" if golden_goal else "%d:%02d" % [mins, secs]
	var clk_col := Color(1.0, 0.85, 0.2) if golden_goal else (Color(1.0, 0.35, 0.25) if match_clock < 20.0 else Color.WHITE)
	var rtxt: String = ["R1/3", "SEMI", "FINAL"][clampi(round_idx - 1, 0, 2)]

	_text(my_name.left(8), Vector2(bx + 7, by + 26), 11, Color(0.95, 0.98, 1.0))
	_text(opp_name.left(8), Vector2(bx + bw - 66, by + 26), 11, Color(1.0, 0.94, 0.92))
	_text(str(my_score), Vector2(bx + 76, by + 31), 24, Color.WHITE)
	_text(str(opp_score), Vector2(bx + bw - 94, by + 31), 24, Color.WHITE)
	_text(rtxt, Vector2(mid_x - 18, by + 15), 11, Color(1.0, 0.86, 0.32))
	_text(clk, Vector2(mid_x - 24, by + 34), 17, clk_col)

	# Rival habit pill right below scoreboard
	var hsub := "%s  |  LEAD AT 0:00 WINS" % opp_habit
	_panel.draw_rect(Rect2(mid_x - 140, by + bh + 3, 280, 18), Color(0.05, 0.07, 0.11, 0.76))
	_text(hsub, Vector2(mid_x - 130, by + bh + 16), 11, Color(1.0, 0.88, 0.55))

	if lock_on_active:
		_panel.draw_rect(Rect2(mid_x - 42, by + bh + 23, 84, 16), Color(0.1, 0.35, 0.5, 0.80))
		_text("BALL CAM", Vector2(mid_x - 31, by + bh + 35), 10, Color(0.6, 0.95, 1.0))

	# --- SHOT POWER CHARGE BAR (bottom-center when charging ZR) ---
	if is_charging:
		var cw := 180.0
		var ch := 14.0
		var cbx := cx - cw * 0.5
		var cby := sz.y - 52.0
		_panel.draw_rect(Rect2(cbx - 3, cby - 3, cw + 6, ch + 6), Color(0.05, 0.06, 0.09, 0.88))
		var fill_col := Color(0.3, 0.92, 0.45) if charge_ratio < 0.52 else (Color(1.0, 0.86, 0.18) if charge_ratio < 0.88 else Color(1.0, 0.32, 0.15))
		_panel.draw_rect(Rect2(cbx, cby, cw * clampf(charge_ratio, 0.0, 1.0), ch), fill_col)
		# Sweet spot bracket
		_panel.draw_rect(Rect2(cbx + cw * 0.52, cby - 2, 2, ch + 4), Color.WHITE)
		_panel.draw_rect(Rect2(cbx + cw * 0.88, cby - 2, 2, ch + 4), Color.WHITE)
		_text("SHOT POWER", Vector2(cx - 40, cby - 6), 11, Color(1.0, 0.95, 0.7))

	# --- MINI PITCH RADAR (bottom-right, hidden when Yard.feel.bare) ---
	if not Yard.feel.get("bare", false):
		var rw := 74.0
		var rh := 104.0
		var rx := sz.x - rw - 14.0
		var ry := sz.y - rh - 14.0
		_panel.draw_rect(Rect2(rx - 2, ry - 2, rw + 4, rh + 4), Color(0.05, 0.08, 0.07, 0.80))
		_panel.draw_rect(Rect2(rx, ry, rw, rh), Color(0.14, 0.36, 0.20, 0.72))
		_panel.draw_line(Vector2(rx, ry + rh * 0.5), Vector2(rx + rw, ry + rh * 0.5), Color(1, 1, 1, 0.35), 1.0)
		# Goals on radar: top = rival goal (-z), bottom = my goal (+z)
		_panel.draw_rect(Rect2(rx + rw * 0.32, ry - 3, rw * 0.36, 5), opp_color)
		_panel.draw_rect(Rect2(rx + rw * 0.32, ry + rh - 2, rw * 0.36, 5), my_color)
		for p: Dictionary in radar_players:
			var ppos: Vector3 = p.pos
			var px := rx + clampf((ppos.x / maxf(court_half.x, 1.0)) * 0.5 + 0.5, 0.05, 0.95) * rw
			var py := ry + clampf((ppos.z / maxf(court_half.y, 1.0)) * 0.5 + 0.5, 0.05, 0.95) * rh
			var pcol: Color = Color(1.0, 0.95, 0.25) if p.human else (my_color.lightened(0.2) if p.side == "me" else opp_color.lightened(0.15))
			_panel.draw_circle(Vector2(px, py), 4.5 if p.human else 3.4, Color.BLACK)
			_panel.draw_circle(Vector2(px, py), 3.4 if p.human else 2.5, pcol)
		var bpx := rx + clampf((radar_ball.x / maxf(court_half.x, 1.0)) * 0.5 + 0.5, 0.03, 0.97) * rw
		var bpy := ry + clampf((radar_ball.z / maxf(court_half.y, 1.0)) * 0.5 + 0.5, 0.03, 0.97) * rh
		_panel.draw_circle(Vector2(bpx, bpy), 3.2, Color.WHITE)

	# --- DYNAMIC GOAL / KICKOFF BANNER ---
	if banner_timer > 0.0 and banner_text != "":
		var alpha := clampf(banner_timer * 2.5, 0.0, 1.0)
		var bar_y := sz.y * 0.30
		_panel.draw_rect(Rect2(cx - 190, bar_y - 26, 380, 62), Color(0.04, 0.06, 0.11, 0.80 * alpha))
		_panel.draw_rect(Rect2(cx - 190, bar_y - 26, 380, 4), Color(banner_color, alpha))
		_panel.draw_rect(Rect2(cx - 190, bar_y + 32, 380, 4), Color(banner_color, alpha))
		_text(banner_text, Vector2(cx - banner_text.length() * 8.5, bar_y + 8), 26, Color(banner_color, alpha))
		if banner_sub != "":
			_text(banner_sub, Vector2(cx - banner_sub.length() * 4.0, bar_y + 27), 13, Color(1.0, 1.0, 1.0, alpha))


func _text(txt: String, pos: Vector2, size: int, col: Color) -> void:
	_panel.draw_string_outline(_font, pos, txt, HORIZONTAL_ALIGNMENT_LEFT, -1, size, 3, Color(0.0, 0.0, 0.0, col.a * 0.85))
	_panel.draw_string(_font, pos, txt, HORIZONTAL_ALIGNMENT_LEFT, -1, size, col)
