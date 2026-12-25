extends CanvasLayer
## Visual Order Ticket Strip, Service Board (Evening / Cash Goal / Strikes / Clock), and Crisis Banner.
## Crisp at 640x480 and readable at 320x240; redraws at 10 Hz with cached icons/fonts to stay super fast (< 1 ms).

const Recipes := preload("res://play/orders_up/recipes.gd")

static var blind := DisplayServer.get_name() == "headless"

var game: Node
var board: Control
var font_bold: Font
var font_clean: Font
var icons := {}
var box_cache := {}
var last_draw_step := -1


func setup(g: Node) -> void:
	game = g
	layer = 8
	if blind:
		set_process(false)
		return
	font_bold = Lib.font("lilitaone") if Lib.has_method("font") else ThemeDB.fallback_font
	font_clean = Lib.font("fredoka") if Lib.has_method("font") else ThemeDB.fallback_font
	board = Control.new()
	board.set_anchors_preset(Control.PRESET_FULL_RECT)
	board.mouse_filter = Control.MOUSE_FILTER_IGNORE
	board.draw.connect(_draw_board)
	add_child(board)


func _icon(name_: String) -> Texture2D:
	if not icons.has(name_):
		icons[name_] = Lib.icon(name_)
	return icons[name_]


func _style_box(key: String, bg: Color, edge: Color, border := 2, rad := 6) -> StyleBoxFlat:
	if not box_cache.has(key):
		var b := StyleBoxFlat.new()
		b.bg_color = bg
		b.border_color = edge
		b.set_border_width_all(border)
		b.set_corner_radius_all(rad)
		box_cache[key] = b
	return box_cache[key]


func _process(_d: float) -> void:
	if blind or not is_instance_valid(board) or not is_instance_valid(game):
		return
	if Yard.role != "stage" or Yard.tick == Yard.EVERY - 1:
		board.queue_redraw()


func _draw_board() -> void:
	if not is_instance_valid(game):
		return
	var sz := board.get_viewport_rect().size
	var k := clampf(sz.x / 640.0, 0.5, 2.0)

	# 1. Top-Left Visual Order Ticket Strip
	var tx := 10.0 * k
	var ty := 8.0 * k
	var rail_w := maxf(118.0 * k, game.orders.size() * 106.0 * k + 8.0 * k)
	board.draw_rect(Rect2(tx - 2 * k, ty - 2 * k, rail_w, 6.0 * k), Color(0.28, 0.30, 0.34, 0.92))
	for i in mini(game.orders.size(), 4):
		var ord: Dictionary = game.orders[i]
		_draw_ticket(ord, Vector2(tx + i * 106.0 * k, ty + 3.0 * k), k)

	# 2. Top-Right Service Board (Evening, Strikes, Cash Goal, Clock)
	_draw_service_board(Vector2(sz.x - 182.0 * k, 8.0 * k), k)

	# 3. Bottom-Right Held Item + Crisis Alert pill
	_draw_status_corner(sz, k)


func _draw_ticket(ord: Dictionary, at: Vector2, k: float) -> void:
	var w := 100.0 * k
	var h := 80.0 * k
	var is_critic: bool = ord.get("critic", false)
	var bg_key := "t_critic" if is_critic else "t_norm"
	var bg := Color(1.0, 0.96, 0.80, 0.96) if is_critic else Color(0.98, 0.96, 0.91, 0.95)
	var edge := Color("e6a21c") if is_critic else Color(0.22, 0.20, 0.18, 0.9)
	board.draw_style_box(_style_box(bg_key, bg, edge, roundi(2.5 * k), roundi(7 * k)), Rect2(at, Vector2(w, h)))

	# Colored table header bar
	var header_col: Color = Color("d99416") if is_critic else ord.table_color
	board.draw_rect(Rect2(at + Vector2(2 * k, 2 * k), Vector2(w - 4 * k, 18.0 * k)), header_col)
	var head_txt: String = "★ CRITIC ★" if is_critic else "TABLE %d" % (ord.table_id + 1)
	_txt(at + Vector2(6 * k, 15.0 * k), head_txt, 12.5 * k, Color.WHITE, Color(0.1, 0.08, 0.05, 0.9))

	# Dish icon + price
	var rec: Dictionary = ord.recipe
	var ic := _icon(rec.icon)
	board.draw_texture_rect(ic, Rect2(at + Vector2(6 * k, 23 * k), Vector2(26 * k, 26 * k)), false, rec.color)
	_txt(at + Vector2(36 * k, 37 * k), rec.short, 13.0 * k, Color(0.16, 0.12, 0.09), Color.TRANSPARENT)
	_txt(at + Vector2(36 * k, 49 * k), "$%d" % ord.price, 11.0 * k, Color("208a38"), Color.TRANSPARENT)

	# Ingredient & method step chips (visual recipe guide!)
	var step_y := at.y + 53.0 * k
	var chip_x := at.x + 6.0 * k
	for tok in rec.needs:
		var parts := Recipes.split_token(tok)
		var info := Recipes.ingredient_info(parts[0])
		board.draw_rect(Rect2(Vector2(chip_x, step_y), Vector2(28 * k, 13 * k)), info.color.darkened(0.15))
		_txt(Vector2(chip_x + 3 * k, step_y + 10.5 * k), info.short, 9.5 * k, Color.WHITE, Color(0.1, 0.1, 0.1, 0.85))
		chip_x += 31.0 * k
	# Method badge (CHOP / FRY / BOIL / BAKE)
	var m_txt := "BOIL" if rec.mode == "boil" else "BAKE" if rec.mode == "bake" else "FRY" if rec.needs.any(func(t): return t.ends_with(":cooked")) else "CHOP"
	var m_col := Color("3b8ee3") if m_txt == "BOIL" else Color("e07b24") if m_txt in ["BAKE", "FRY"] else Color("4ca64c")
	board.draw_rect(Rect2(Vector2(at.x + w - 31 * k, step_y), Vector2(26 * k, 13 * k)), m_col)
	_txt(Vector2(at.x + w - 29 * k, step_y + 10.5 * k), m_txt.left(3), 9.0 * k, Color.WHITE, Color.TRANSPARENT)

	# Patience countdown bar at bottom
	var ratio := clampf(ord.time_left / maxf(ord.max_time, 1.0), 0.0, 1.0)
	var bar_r := Rect2(at + Vector2(5 * k, h - 10 * k), Vector2(w - 10 * k, 6 * k))
	board.draw_rect(bar_r, Color(0.2, 0.2, 0.22, 0.85))
	var fill_c := Color("44d958") if ratio > 0.45 else Color("f7c431") if ratio > 0.22 else Color("f03e32")
	board.draw_rect(Rect2(bar_r.position, Vector2(bar_r.size.x * ratio, bar_r.size.y)), fill_c)


func _draw_service_board(at: Vector2, k: float) -> void:
	var w := 172.0 * k
	var h := 78.0 * k
	board.draw_style_box(_style_box("srv_bg", Color(0.11, 0.11, 0.14, 0.88), Color("f2b84b"), roundi(2 * k), roundi(8 * k)), Rect2(at, Vector2(w, h)))

	# Evening number + Clock
	var night_txt := "NIGHT %d/3" % game.evening
	_txt(at + Vector2(10 * k, 20 * k), night_txt, 14.5 * k, Color("ffd859"), Color(0, 0, 0, 0.9))
	var secs := maxi(0, ceili(game.shift_left))
	var clk := "%d:%02d" % [secs / 60, secs % 60]
	var clk_col := Color("ff584a") if secs <= 18 else Color.WHITE
	_txt(at + Vector2(w - 50 * k, 20 * k), clk, 15.5 * k, clk_col, Color(0, 0, 0, 0.9))

	# Cash goal bar
	var bar_r := Rect2(at + Vector2(10 * k, 28 * k), Vector2(w - 20 * k, 18 * k))
	board.draw_rect(bar_r, Color(0.20, 0.22, 0.25, 0.95))
	var goal_ratio := clampf(float(game.evening_cash) / maxf(float(game.evening_goal), 1.0), 0.0, 1.0)
	board.draw_rect(Rect2(bar_r.position, Vector2(bar_r.size.x * goal_ratio, bar_r.size.y)), Color("32c852") if goal_ratio < 1.0 else Color("ffd84a"))
	_txt(bar_r.position + Vector2(6 * k, 14 * k), "$%d / $%d" % [game.evening_cash, game.evening_goal], 12.5 * k, Color.WHITE, Color(0, 0, 0, 0.9))

	# Bank total + Missed Strikes
	_txt(at + Vector2(10 * k, 66 * k), "BANK $%d" % game.bank_cash, 11.5 * k, Color("b8f0c0"), Color(0, 0, 0, 0.8))
	var strikes := "MISS: %d/2" % game.missed_goals
	var st_col := Color("ff5248") if game.missed_goals > 0 else Color(0.75, 0.78, 0.82)
	_txt(at + Vector2(w - 68 * k, 66 * k), strikes, 11.5 * k, st_col, Color(0, 0, 0, 0.85))


func _draw_status_corner(sz: Vector2, k: float) -> void:
	# Crisis alert banner cleanly tucked below Top-Right Service Board (never overlaps bottom HUD!)
	var alert: String = game.active_crisis_text()
	if alert != "":
		var bw := 172.0 * k
		var bh := 24.0 * k
		var pos := Vector2(sz.x - bw - 10.0 * k, 90.0 * k)
		var pulse := 0.84 + 0.16 * sin(game.clock * 12.0)
		board.draw_style_box(_style_box("alert_bg", Color(0.82, 0.14, 0.12, 0.94 * pulse), Color("ffd23f"), roundi(2 * k), roundi(6 * k)), Rect2(pos, Vector2(bw, bh)))
		_txt(pos + Vector2(8 * k, 16.5 * k), alert, 10.5 * k, Color.WHITE, Color(0, 0, 0, 0.9))

	# Held item indicator cleanly in Bottom-Right corner
	if is_instance_valid(Yard.me) and Yard.me.hands.holds != null and is_instance_valid(Yard.me.hands.holds):
		var it = Yard.me.hands.holds
		var txt: String = "HOLD: " + (str(it.label_text()).to_upper() if it.has_method("label_text") else "ITEM")
		var hw := 178.0 * k
		var hh := 26.0 * k
		var pos := Vector2(sz.x - hw - 10.0 * k, sz.y - hh - 10.0 * k)
		board.draw_style_box(_style_box("hold_bg", Color(0.11, 0.13, 0.17, 0.90), Color("66d2ff"), roundi(2 * k), roundi(6 * k)), Rect2(pos, Vector2(hw, hh)))
		_txt(pos + Vector2(8 * k, 17.5 * k), txt, 11.0 * k, Color("e6f8ff"), Color(0, 0, 0, 0.85))


func _txt(at: Vector2, text: String, size: float, col: Color, outline: Color) -> void:
	var fsize := maxi(9, roundi(size))
	if outline.a > 0.01:
		board.draw_string_outline(font_bold, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, fsize, maxi(2, roundi(size * 0.18)), outline)
	board.draw_string(font_bold, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, fsize, col)
