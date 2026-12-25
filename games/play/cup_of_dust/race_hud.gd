extends CanvasLayer
## High-contrast arcade racing HUD for Cup of Dust.
## Readable at 320x240, zero per-frame allocations, respects Yard.feel.bare for minimap.

static var blind := DisplayServer.get_name() == "headless"

var board: Control
var font: Font
var icons := {}
var bare := false

var race_idx := 0
var track_name := ""
var biome := "desert"
var total_laps := 3
var phase := "countdown"  # countdown, racing, tally, cup_end
var countdown_t := 0.0
var race_clock := 0.0
var cup_won := false
var end_reason := ""
var goal_line := ""

var player: Node3D
var track: Node3D
var buggies := []
var standings := []  # sorted dicts for tally / cup_end

var alert_text := ""
var alert_col := Color.WHITE
var alert_t := 0.0
var _redraw_acc := 0.0


func _init() -> void:
	layer = 20
	name = "RaceHud"
	bare = Yard.feel.get("bare", false)


func _ready() -> void:
	board = Control.new()
	board.set_anchors_preset(Control.PRESET_FULL_RECT)
	board.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(board)
	if not blind:
		font = Lib.font("bold", null)
		if font == null:
			font = ThemeDB.fallback_font
		for k: String in ["rocket", "shield", "oil", "repair", "trophy", "flag", "wrench"]:
			var id_map := {
				"rocket": "icons/rocket", "shield": "icons/shield",
				"oil": "icons/droplets", "repair": "icons/wrench",
				"trophy": "icons/trophy", "flag": "icons/checkered-flag", "wrench": "icons/wrench",
			}
			var ic = Lib.icon(id_map[k])
			if ic:
				icons[k] = ic
		board.draw.connect(_draw_hud)


func notify(text: String, col := Color(1.0, 0.88, 0.25)) -> void:
	alert_text = text
	alert_col = col
	alert_t = 2.0


func _process(d: float) -> void:
	if blind:
		return
	if alert_t > 0.0:
		alert_t = maxf(0.0, alert_t - d)
	_redraw_acc += d
	if _redraw_acc >= 0.05:
		_redraw_acc = 0.0
		board.queue_redraw()


func _draw_hud() -> void:
	if not is_instance_valid(player) or not is_instance_valid(track):
		return
	var vp := board.get_viewport_rect().size
	var w := vp.x
	var h := vp.y

	if phase == "tally" or phase == "cup_end":
		_draw_standings_overlay(w, h)
		return

	# --- TOP-LEFT: Race Header, Lap, Cup Points, Goal (big, crisp, readable at 320x240!) ---
	_panel(Rect2(10, 10, 296, 86), Color(0.06, 0.08, 0.12, 0.84), Color(0.96, 0.76, 0.24, 0.95))
	_text(Vector2(20, 32), "R%d/3  %s" % [race_idx + 1, track_name.to_upper()], 17, Color(1.0, 0.86, 0.34))
	var show_lap := clampi(player.lap + 1, 1, total_laps)
	_text(Vector2(20, 58), "LAP %d/%d   CUP %d PTS" % [show_lap, total_laps, player.cup_points], 18, Color.WHITE)
	_text(Vector2(20, 84), goal_line, 14, Color(0.78, 0.94, 1.0))

	# --- TOP-RIGHT: Giant Place Badge + Race Clock ---
	var pl: int = player.place
	var danger := pl >= 7 or (race_idx == 1 and pl >= 5)
	var pl_col := Color(1.0, 0.84, 0.22) if pl == 1 else (Color(0.86, 0.90, 0.96) if pl == 2 else (Color(0.90, 0.58, 0.30) if pl == 3 else (Color(1.0, 0.28, 0.24) if danger else Color.WHITE)))
	var edge_c := Color(1.0, 0.22, 0.20) if danger else pl_col
	_panel(Rect2(w - 152, 10, 142, 78), Color(0.06, 0.08, 0.12, 0.86), edge_c)
	_text(Vector2(w - 138, 50), _ordinal(pl), 36, pl_col)
	_text(Vector2(w - 56, 46), "/ 8", 19, Color(0.76, 0.80, 0.88))
	var mins := int(race_clock) / 60
	var secs := fmod(race_clock, 60.0)
	_text(Vector2(w - 138, 78), "%d:%04.1f" % [mins, secs], 16, Color(0.86, 0.90, 0.96))

	# --- BOTTOM-LEFT: Health / Damage Bar + Minimap ---
	var hp: float = clampf(player.health, 0.0, 1.0)
	var hp_col := Color(0.22, 0.92, 0.42) if hp > 0.65 else (Color(0.98, 0.78, 0.16) if hp > 0.38 else Color(1.0, 0.22, 0.20))
	_panel(Rect2(10, h - 58, 198, 48), Color(0.06, 0.08, 0.12, 0.84), hp_col)
	_text(Vector2(18, h - 36), "BUGGY" if hp >= 0.45 else "DAMAGED - PIT!", 15, hp_col if hp < 0.45 else Color(0.90, 0.93, 0.96))
	board.draw_rect(Rect2(18, h - 27, 182, 12), Color(0.16, 0.17, 0.20), true)
	board.draw_rect(Rect2(18, h - 27, 182.0 * hp, 12), hp_col, true)

	if not bare and track.minimap_pts.size() > 3:
		_draw_minimap(Rect2(10, h - 176, 110, 110))

	# --- BOTTOM-RIGHT: Speedometer, Drift Turbo Bar, Held Pickup ---
	_panel(Rect2(w - 224, h - 94, 214, 84), Color(0.06, 0.08, 0.12, 0.86), Color(0.32, 0.70, 1.0, 0.9))
	var kmh := int(absf(player.speed_fwd) * 3.6)
	var spd_col := Color(1.0, 0.50, 0.16) if (player.rocket_timer > 0.0 or player.turbo_timer > 0.0) else Color.WHITE
	_text(Vector2(w - 214, h - 50), "%3d" % kmh, 34, spd_col)
	_text(Vector2(w - 142, h - 52), "KM/H", 14, Color(0.78, 0.86, 0.94))

	# Drift / Boost bar
	var boost_fill: float = 1.0 if player.rocket_timer > 0.0 else (clampf(player.turbo_timer / 1.5, 0.0, 1.0) if player.turbo_timer > 0.0 else player.drift_charge)
	var b_col := Color(1.0, 0.35, 0.12) if player.rocket_timer > 0.0 else (Color(1.0, 0.78, 0.16) if (player.turbo_timer > 0.0 or player.drift_charge >= 0.32) else Color(0.24, 0.72, 1.0))
	var b_lbl := "ROCKET!" if player.rocket_timer > 0.0 else ("TURBO!" if player.turbo_timer > 0.0 else "DRIFT TURBO")
	_text(Vector2(w - 214, h - 29), b_lbl, 13, b_col)
	board.draw_rect(Rect2(w - 214, h - 22, 126, 10), Color(0.16, 0.17, 0.22), true)
	board.draw_rect(Rect2(w - 214, h - 22, 126.0 * boost_fill, 10), b_col, true)

	# Held pickup slot
	var pbox := Rect2(w - 78, h - 84, 62, 64)
	var pcol := Color(0.38, 0.44, 0.52)
	if player.held_pickup != "" and track.PICKUP_MODELS.has(player.held_pickup):
		pcol = track.PICKUP_MODELS[player.held_pickup][2]
	_panel(pbox, Color(0.11, 0.13, 0.18, 0.94), pcol)
	if player.held_pickup != "":
		if icons.has(player.held_pickup):
			board.draw_texture_rect(icons[player.held_pickup], Rect2(pbox.position + Vector2(13, 6), Vector2(36, 36)), false, pcol)
		_text(Vector2(pbox.position.x + 6, pbox.position.y + 58), "[X] " + player.held_pickup.left(3).to_upper(), 12, Color.WHITE)
	else:
		_text(Vector2(pbox.position.x + 12, pbox.position.y + 38), "ITEM", 14, Color(0.55, 0.60, 0.68))

	# --- TOP-CENTER ALERTS / COUNTDOWN / WARNINGS ---
	if phase == "countdown":
		var n_cd := ceili(countdown_t)
		var label := str(n_cd) if n_cd > 0 else "GO!"
		var col := Color(1.0, 0.30, 0.22) if n_cd >= 2 else (Color(1.0, 0.85, 0.22) if n_cd == 1 else Color(0.25, 1.0, 0.42))
		_text_centered(Vector2(w * 0.5, h * 0.25), label, 56, col)
		_panel(Rect2(w * 0.5 - 220, h * 0.28, 440, 28), Color(0.06, 0.08, 0.12, 0.82), Color(0.95, 0.78, 0.25, 0.8))
		_text_centered(Vector2(w * 0.5, h * 0.28 + 20), "ZR Gas · ZL Brake · A Drift · X Item · Y Look Back", 14, Color.WHITE)
	elif player.wrong_way:
		_text_centered(Vector2(w * 0.5, 118), "WRONG WAY!", 28, Color(1.0, 0.22, 0.18))
	elif player.look_back:
		_text_centered(Vector2(w * 0.5, 42), "REAR VIEW", 16, Color(0.95, 0.85, 0.32))
	elif track.bridge_state != "closed" and player.global_position.distance_to(track.bridge_center) < 62.0:
		var bmsg := "BRIDGE OPENING! USE BYPASS" if track.bridge_state != "warning" else "BRIDGE WARNING!"
		_text_centered(Vector2(w * 0.5, 108), bmsg, 18, Color(1.0, 0.72, 0.16))
	elif alert_t > 0.0:
		_text_centered(Vector2(w * 0.5, 104), alert_text, 22, alert_col)


func _draw_minimap(rect: Rect2) -> void:
	_panel(rect, Color(0.06, 0.08, 0.11, 0.74), Color(0.55, 0.62, 0.72, 0.65))
	var pad := 10.0
	var inner := Rect2(rect.position + Vector2(pad, pad), rect.size - Vector2(pad * 2.0, pad * 2.0))
	var map_pt := func(u: Vector2) -> Vector2:
		return inner.position + Vector2(u.x * inner.size.x, u.y * inner.size.y)

	# Pit & shortcut secondary lines
	if track.minimap_pit.size() > 1:
		var pp := PackedVector2Array()
		for u in track.minimap_pit:
			pp.append(map_pt.call(u))
		board.draw_polyline(pp, Color(0.28, 0.90, 0.46, 0.85), 2.5)
	if track.minimap_sc.size() > 1:
		var sp := PackedVector2Array()
		for u in track.minimap_sc:
			sp.append(map_pt.call(u))
		board.draw_polyline(sp, Color(1.0, 0.72, 0.20, 0.85), 2.0)

	# Main track loop
	var loop := PackedVector2Array()
	for u in track.minimap_pts:
		loop.append(map_pt.call(u))
	loop.append(loop[0])
	board.draw_polyline(loop, Color(0.84, 0.86, 0.90, 0.95), 4.0)

	# Opening bridge indicator dot
	var br_u: Vector2 = track.world_to_minimap(track.bridge_center)
	var br_col := Color(0.22, 0.95, 0.35) if track.bridge_state == "closed" else Color(1.0, 0.25, 0.20)
	board.draw_circle(map_pt.call(br_u), 4.0, br_col)

	# Rivals & Player dots
	for b in buggies:
		if not is_instance_valid(b):
			continue
		var p2: Vector2 = map_pt.call(track.world_to_minimap(b.global_position))
		if b.is_player:
			board.draw_circle(p2, 5.0, Color.WHITE)
			board.draw_circle(p2, 3.6, Color(1.0, 0.22, 0.16))
		else:
			board.draw_circle(p2, 3.0, b.accent_color)


func _draw_standings_overlay(w: float, h: float) -> void:
	board.draw_rect(Rect2(0, 0, w, h), Color(0.03, 0.04, 0.07, 0.78), true)
	var box := Rect2(w * 0.5 - 220, 32, 440, h - 64)
	var border := Color(1.0, 0.84, 0.22) if (phase != "cup_end" or cup_won) else Color(1.0, 0.26, 0.24)
	_panel(box, Color(0.08, 0.10, 0.15, 0.95), border)

	var heading := "RACE %d COMPLETE — %s" % [race_idx + 1, track_name.to_upper()]
	if phase == "cup_end":
		heading = "CUP OF DUST CHAMPION!" if cup_won else "CUP ENDED"
	_text_centered(Vector2(w * 0.5, box.position.y + 34), heading, 21, border)
	if end_reason != "":
		_text_centered(Vector2(w * 0.5, box.position.y + 58), end_reason, 14, Color(0.88, 0.92, 0.98))

	# Standings table
	var y0 := box.position.y + 84.0
	_text(Vector2(box.position.x + 24, y0), "POS", 13, Color(0.7, 0.76, 0.86))
	_text(Vector2(box.position.x + 74, y0), "DRIVER", 13, Color(0.7, 0.76, 0.86))
	_text(Vector2(box.position.x + 250, y0), "RACE", 13, Color(0.7, 0.76, 0.86))
	_text(Vector2(box.position.x + 332, y0), "CUP PTS", 13, Color(0.7, 0.76, 0.86))

	for i in mini(standings.size(), 8):
		var row: Dictionary = standings[i]
		var ry := y0 + 26.0 + i * 32.0
		var is_me: bool = row.is_player
		var bg := Color(0.95, 0.75, 0.20, 0.24) if is_me else (Color(1, 1, 1, 0.05) if i % 2 == 0 else Color(0, 0, 0, 0.0))
		board.draw_rect(Rect2(box.position.x + 16, ry - 18, box.size.x - 32, 26), bg, true)
		var rcol := Color(1.0, 0.90, 0.35) if is_me else (Color(0.92, 0.94, 0.98) if i < 2 else Color(0.76, 0.80, 0.86))
		_text(Vector2(box.position.x + 24, ry), _ordinal(i + 1), 15, rcol)
		_text(Vector2(box.position.x + 74, ry), row.name + ("  (YOU)" if is_me else ""), 15, rcol)
		_text(Vector2(box.position.x + 250, ry), "+%d (%s)" % [row.race_pts, _ordinal(row.race_place)], 14, rcol)
		_text(Vector2(box.position.x + 344, ry), "%d PTS" % row.cup_pts, 16, rcol)
		if i == 1:
			# Top-2 Trophy cutoff line
			board.draw_line(Vector2(box.position.x + 20, ry + 10), Vector2(box.position.x + box.size.x - 20, ry + 10), Color(1.0, 0.82, 0.22, 0.75), 2.0)

	var foot := "Press A for Next Race" if phase == "tally" else "Press A to Finish"
	_text_centered(Vector2(w * 0.5, box.position.y + box.size.y - 20), foot, 15, Color(0.78, 0.92, 1.0))


func _panel(r: Rect2, bg: Color, edge: Color) -> void:
	board.draw_rect(r, bg, true)
	board.draw_rect(r, edge, false, 2.0)


func _text(at: Vector2, txt: String, sz: int, col: Color) -> void:
	if sz >= 22:
		board.draw_string_outline(font, at, txt, HORIZONTAL_ALIGNMENT_LEFT, -1, sz, 4, Color(0.03, 0.04, 0.06, 0.95))
	board.draw_string(font, at, txt, HORIZONTAL_ALIGNMENT_LEFT, -1, sz, col)


func _text_centered(at: Vector2, txt: String, sz: int, col: Color) -> void:
	var s := font.get_string_size(txt, HORIZONTAL_ALIGNMENT_LEFT, -1, sz)
	_text(at - Vector2(s.x * 0.5, 0.0), txt, sz, col)


func _ordinal(n: int) -> String:
	match n:
		1: return "1st"
		2: return "2nd"
		3: return "3rd"
		_: return "%dth" % n
