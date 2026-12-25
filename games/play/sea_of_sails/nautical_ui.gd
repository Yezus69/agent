extends CanvasLayer
## Nautical HUD Overlay: Brass Compass & Live Wind Vane, Sail Trim / Tide / Leak / Cannon Status,
## and the Real Hand-Drawn Parchment Nautical Chart (pre-baked into 1 ImageTexture so draw cost is ~0.05 ms!).

var seen := DisplayServer.get_name() != "headless"
var board: Control
var font: Font

var chart_open := false
var chart_open_t := 0.0
var chart_tex: ImageTexture
var chart_dirty := true
var _world_span := 142.0
var _redraw_t := 0.0

# Live state snapshot updated by game.gd
var state := {
	"heading": 0.0,
	"wind_angle": 0.0,
	"sail_eff": 0.8,
	"in_irons": false,
	"anchored": true,
	"at_helm": false,
	"aboard": true,
	"speed": 0.0,
	"leaks": 0,
	"planks": 3,
	"gold": 0,
	"pieces": 0,
	"port_ready": true,
	"stbd_ready": true,
	"low_tide": false,
	"storm": 0.0,
	"in_fog": false,
	"race_timer": 0.0,
	"ship_pos": Vector3.ZERO,
	"pirate_pos": Vector3.ZERO,
	"pirate_done": false,
	"islands": [],
	"hint": "",
	"rumour": "",
	"ship_name": "The Gilded Tern",
}


func _ready() -> void:
	layer = 19  # right under kit/hud.gd (layer 20)
	process_mode = PROCESS_MODE_ALWAYS
	if not seen:
		return
	font = Lib.font("almendra", null)
	if font == null:
		font = ThemeDB.fallback_font
	board = Control.new()
	board.set_anchors_preset(Control.PRESET_FULL_RECT)
	board.mouse_filter = Control.MOUSE_FILTER_IGNORE
	board.draw.connect(_draw_all)
	add_child(board)


func mark_chart_dirty() -> void:
	chart_dirty = true


func update_ui(d: float) -> void:
	if chart_open:
		chart_open_t += d
		if chart_open_t > 6.5:
			chart_open = false
			chart_open_t = 0.0
	if not seen or board == null:
		return
	if chart_dirty:
		_bake_chart_texture()
		chart_dirty = false
	_redraw_t += d
	if _redraw_t >= 0.145:  # ~7 Hz clean redraw — ultra cheap!
		_redraw_t = 0.0
		board.queue_redraw()


func _world_to_chart(wp: Vector3, sz: int) -> Vector2:
	var half := float(sz) * 0.5
	var sc := (half - 16.0) / _world_span
	return Vector2(half + wp.x * sc, half + wp.z * sc)


func _bake_chart_texture() -> void:
	# Bake the parchment chart into a 224x224 ImageTexture (only runs ~6 times per entire game!)
	var sz := 224
	var im := Image.create(sz, sz, false, Image.FORMAT_RGBA8)
	var paper := Color(0.91, 0.83, 0.65, 0.96)
	var edge := Color(0.55, 0.36, 0.18, 0.98)
	var sea_ink := Color(0.76, 0.78, 0.68, 0.96)
	var grid_ink := Color(0.68, 0.58, 0.42, 0.96)
	var land_col := Color(0.58, 0.52, 0.32, 1.0)
	var shore_col := Color(0.38, 0.28, 0.16, 1.0)

	# Fill aged parchment + subtle rhumb lines + stitched quadrant seams
	for y in sz:
		for x in sz:
			if x < 5 or y < 5 or x >= sz - 5 or y >= sz - 5:
				im.set_pixel(x, y, edge)
				continue
			var d_edge := mini(mini(x, sz - 1 - x), mini(y, sz - 1 - y))
			var v := 0.96 + 0.04 * sin(float(x) * 0.17) * cos(float(y) * 0.19)
			var c := sea_ink if d_edge > 10 else paper
			if (x == sz / 2 or y == sz / 2 or x % 56 == 0 or y % 56 == 0) and d_edge > 10:
				c = grid_ink
			im.set_pixel(x, y, Color(c.r * v, c.g * v, c.b * v, 0.95))

	# Shade uncollected chart quadrants subtly torn/faded until you gather their pieces!
	var pieces: int = state.pieces
	for q in 4:
		if q < pieces:
			continue
		var qx0 := 8 if q % 2 == 0 else sz / 2
		var qy0 := 8 if q < 2 else sz / 2
		var qx1 := sz / 2 if q % 2 == 0 else sz - 8
		var qy1 := sz / 2 if q < 2 else sz - 8
		for y in range(qy0, qy1):
			for x in range(qx0, qx1):
				if (x + y) % 6 == 0:
					im.set_pixel(x, y, Color(0.62, 0.54, 0.42, 0.95))

	# Draw true coastline silhouettes for all discovered / rumoured / trader islands!
	var isls: Array = state.islands
	for isl in isls:
		var show_isl: bool = isl.discovered or isl.rumoured or isl.kind == "trader" or pieces >= 4
		var cp := _world_to_chart(isl.pos, sz)
		var r_px := int(maxf(7.0, isl.radius * ((float(sz) * 0.5 - 16.0) / _world_span)))
		var fill := land_col
		if isl.kind == "trader":
			fill = Color(0.76, 0.62, 0.34, 1.0)
		elif isl.kind == "atoll":
			fill = Color(0.78, 0.44, 0.24, 1.0) if pieces >= 4 else Color(0.60, 0.56, 0.46, 1.0)
		elif isl.completed:
			fill = Color(0.45, 0.62, 0.40, 1.0)
		elif not show_isl:
			fill = Color(0.68, 0.64, 0.54, 1.0)
		var seed_off: float = isl.get("seed_off", 0.0)
		for dy in range(-r_px - 2, r_px + 3):
			for dx in range(-r_px - 2, r_px + 3):
				var px := int(cp.x) + dx
				var py := int(cp.y) + dy
				if px < 7 or py < 7 or px >= sz - 7 or py >= sz - 7:
					continue
				var ang := atan2(float(dx), float(dy))
				var rad_eff := float(r_px) * (1.0 + 0.14 * sin(ang * 3.0 + seed_off) + 0.08 * cos(ang * 5.0 - seed_off))
				var d := sqrt(float(dx * dx + dy * dy))
				if d <= rad_eff - 1.5:
					im.set_pixel(px, py, fill)
				elif d <= rad_eff + 0.8:
					im.set_pixel(px, py, shore_col)

	chart_tex = ImageTexture.create_from_image(im)


func _draw_all() -> void:
	var vp := board.get_viewport_rect().size
	_draw_compass_and_wind(vp)
	_draw_ship_strip(vp)
	if chart_open and chart_tex:
		_draw_parchment_chart(vp)
	if state.hint != "":
		_draw_bottom_hint(vp, state.hint)


func _draw_compass_and_wind(vp: Vector2) -> void:
	# Brass Compass + Wind Vane in top-right corner (crisp at 320x240!)
	var ctr := Vector2(vp.x - 56.0, 56.0)
	var rad := 36.0
	board.draw_circle(ctr, rad + 5.0, Color(0.16, 0.10, 0.05, 0.86))
	board.draw_arc(ctr, rad + 4.0, 0.0, TAU, 36, Color(0.86, 0.67, 0.24, 0.95), 3.0)
	board.draw_circle(ctr, rad, Color(0.92, 0.85, 0.67, 0.92))

	# Rotating compass rose ticks (or fixed North-up rose with ship bow arrow!)
	# Fixed North-up dial makes reading landmarks & chart bearing immediate!
	var n_col := Color(0.75, 0.14, 0.12)
	var ink := Color(0.20, 0.12, 0.06)
	board.draw_string(font, ctr + Vector2(-6.0, -rad + 14.0), "N", HORIZONTAL_ALIGNMENT_LEFT, -1, 14, n_col)
	board.draw_string(font, ctr + Vector2(-4.0, rad - 4.0), "S", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, ink)
	board.draw_string(font, ctr + Vector2(rad - 12.0, 4.0), "E", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, ink)
	board.draw_string(font, ctr + Vector2(-rad + 4.0, 4.0), "W", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, ink)

	# Wind direction arrow (bright azure arrow showing which way the wind blows!)
	var wa: float = state.wind_angle
	var wdir := Vector2(sin(wa), -cos(wa))
	var w_from := ctr - wdir * (rad - 11.0)
	var w_to := ctr + wdir * (rad - 9.0)
	board.draw_line(w_from, w_to, Color(0.10, 0.56, 0.85), 3.2)
	var wperp := Vector2(-wdir.y, wdir.x)
	board.draw_colored_polygon(PackedVector2Array([w_to + wdir * 4.0, w_to - wdir * 6.0 + wperp * 5.0, w_to - wdir * 6.0 - wperp * 5.0]), Color(0.10, 0.56, 0.85))

	# Ship heading arrow (warm crimson-gold bow pointer!)
	var ha: float = state.heading
	var hdir := Vector2(-sin(ha), -cos(ha))
	var hperp := Vector2(-hdir.y, hdir.x)
	board.draw_colored_polygon(PackedVector2Array([ctr + hdir * 20.0, ctr - hdir * 9.0 + hperp * 7.0, ctr - hdir * 4.0, ctr - hdir * 9.0 - hperp * 7.0]), Color(0.74, 0.18, 0.12))
	board.draw_circle(ctr, 3.5, Color(0.88, 0.70, 0.24))

	# Sail efficiency & Tide status pill right below compass
	var status_y := ctr.y + rad + 12.0
	var pill_rect := Rect2(vp.x - 116.0, status_y, 108.0, 44.0)
	board.draw_rect(pill_rect, Color(0.14, 0.10, 0.06, 0.84))
	board.draw_rect(pill_rect, Color(0.80, 0.62, 0.24, 0.90), false, 2.0)
	var sail_txt := "ANCHORED" if state.anchored else ("IN IRONS!" if state.in_irons else ("FULL WIND" if state.sail_eff > 0.92 else "TACKING"))
	var sail_col := Color(0.95, 0.82, 0.42) if state.anchored else (Color(1.0, 0.36, 0.26) if state.in_irons else (Color(0.45, 0.98, 0.55) if state.sail_eff > 0.92 else Color(0.75, 0.92, 1.0)))
	board.draw_string(font, Vector2(pill_rect.position.x + 8.0, pill_rect.position.y + 17.0), sail_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, sail_col)
	var tide_txt := "LOW TIDE" if state.low_tide else "HIGH TIDE"
	var tide_col := Color(0.45, 1.0, 0.72) if state.low_tide else Color(0.55, 0.84, 1.0)
	if state.in_fog:
		tide_txt = "FOG: BELLS"
		tide_col = Color(1.0, 0.90, 0.50)
	elif state.storm > 0.4:
		tide_txt = "SQUALL!"
		tide_col = Color(1.0, 0.55, 0.35)
	board.draw_string(font, Vector2(pill_rect.position.x + 8.0, pill_rect.position.y + 35.0), tide_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, tide_col)


func _draw_ship_strip(vp: Vector2) -> void:
	# Compact bottom-left Nautical Ledger: Chart Pieces, Gold, Planks, Cannons, Leak Alert!
	var box := Rect2(8.0, vp.y - 78.0, 178.0, 70.0)
	board.draw_rect(box, Color(0.14, 0.09, 0.05, 0.86))
	board.draw_rect(box, Color(0.82, 0.64, 0.24, 0.92), false, 2.0)
	var x := box.position.x + 8.0
	var y := box.position.y + 19.0
	board.draw_string(font, Vector2(x, y), "CHART: %d/4  [Y] MAP" % state.pieces, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color(1.0, 0.88, 0.38))
	board.draw_string(font, Vector2(x, y + 19.0), "GOLD: %d  PLANKS: %d" % [state.gold, state.planks], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color(0.96, 0.92, 0.82))
	var c_txt := "CANNONS: %s | %s" % ["P:OK" if state.port_ready else "P:..", "S:OK" if state.stbd_ready else "S:.."]
	var c_col := Color(0.72, 0.92, 1.0)
	if state.leaks > 0:
		c_txt = "!! %d LEAK IN HOLD !!" % state.leaks
		c_col = Color(1.0, 0.34, 0.25)
	elif state.race_timer > 0.0:
		c_txt = "REGATTA: %.1fs" % state.race_timer
		c_col = Color(1.0, 0.86, 0.32)
	board.draw_string(font, Vector2(x, y + 38.0), c_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, c_col)


func _draw_parchment_chart(vp: Vector2) -> void:
	var sz := 172.0
	var pos := Vector2(vp.x - sz - 10.0, vp.y - sz - 10.0)
	board.draw_texture_rect(chart_tex, Rect2(pos, Vector2(sz, sz)), false)
	var bare: bool = Yard.feel.get("bare", false)
	var pieces: int = state.pieces

	# Draw crisp landmark initials & Red X on the chart!
	for isl in state.islands:
		var show_lbl: bool = isl.discovered or isl.rumoured or isl.kind == "trader" or pieces >= 4
		var cp := pos + _world_to_chart(isl.pos, int(sz))
		if isl.kind == "atoll" and pieces >= 4:
			board.draw_line(cp + Vector2(-7, -7), cp + Vector2(7, 7), Color(0.82, 0.08, 0.08), 3.0)
			board.draw_line(cp + Vector2(7, -7), cp + Vector2(-7, 7), Color(0.82, 0.08, 0.08), 3.0)
			board.draw_string(font, cp + Vector2(-24, 16), "CROWN X", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color(0.68, 0.06, 0.06))
		elif show_lbl:
			var tag: String = isl.landmark
			var tcol := Color(0.18, 0.10, 0.04) if not isl.completed else Color(0.14, 0.42, 0.16)
			if isl.has_piece and not isl.completed:
				board.draw_arc(cp, 9.0, 0.0, TAU, 16, Color(0.82, 0.16, 0.12), 2.0)
			board.draw_string(font, cp + Vector2(-22, 12), tag, HORIZONTAL_ALIGNMENT_LEFT, -1, 9, tcol)

	# Only draw live ship icon when NOT in bare mode (in bare mode you navigate strictly by landmarks & compass!)
	if not bare:
		var sp := pos + _world_to_chart(state.ship_pos, int(sz))
		var hdir := Vector2(-sin(state.heading), -cos(state.heading))
		var hp := Vector2(-hdir.y, hdir.x)
		board.draw_colored_polygon(PackedVector2Array([sp + hdir * 6.0, sp - hdir * 4.5 + hp * 4.0, sp - hdir * 4.5 - hp * 4.0]), Color(0.10, 0.25, 0.78))
		if not state.pirate_done:
			var pp := pos + _world_to_chart(state.pirate_pos, int(sz))
			board.draw_circle(pp, 3.5, Color(0.86, 0.14, 0.12))

	# Chart header with latest Rumour in plain words!
	if state.rumour != "":
		var rbox := Rect2(pos.x, pos.y - 24.0, sz, 22.0)
		board.draw_rect(rbox, Color(0.92, 0.85, 0.67, 0.94))
		board.draw_rect(rbox, Color(0.55, 0.36, 0.18), false, 1.5)
		board.draw_string(font, Vector2(rbox.position.x + 5.0, rbox.position.y + 15.0), state.rumour, HORIZONTAL_ALIGNMENT_LEFT, int(sz - 10.0), 10, Color(0.24, 0.12, 0.05))


func _draw_bottom_hint(vp: Vector2, text: String) -> void:
	var w := clampf(float(text.length()) * 7.8 + 20.0, 140.0, 265.0)
	var left_edge := maxf(196.0, (vp.x - w) * 0.5)
	var r := Rect2(left_edge, vp.y - 36.0, w, 26.0)
	board.draw_rect(r, Color(0.12, 0.08, 0.04, 0.86))
	board.draw_rect(r, Color(0.92, 0.74, 0.28, 0.95), false, 2.0)
	board.draw_string(font, Vector2(r.position.x + 10.0, r.position.y + 18.0), text, HORIZONTAL_ALIGNMENT_LEFT, int(w - 16.0), 13, Color(1.0, 0.95, 0.75))
