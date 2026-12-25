extends CanvasLayer
## Crisp Nautical Storm HUD readable at 320x240:
## health/stamina/breath, crew roster + downed alerts + command badge, 4-crew counter,
## storm cloud tide forecast, 2-weapon slots + ammo, salvage & build badge,
## ballistic spread/drop reticle, directional acoustic sound arcs, and optional nautical chart.

var blind := DisplayServer.get_name() == "headless"
var game: Node3D
var board: Control
var font: Font
var font_bold: Font
var announce_text := ""
var announce_t := 0.0
var hit_marker_t := 0.0
var hurt_flash := 0.0
var sound_arcs := []   # [{label, pos, color, left, total}]
var _redraw_tick := 0


func setup(g: Node3D) -> void:
	game = g
	layer = 20
	process_mode = PROCESS_MODE_ALWAYS


func _ready() -> void:
	board = Control.new()
	board.set_anchors_preset(Control.PRESET_FULL_RECT)
	board.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(board)
	if not blind:
		font = Lib.font("readable", null)
		if font == null:
			font = ThemeDB.fallback_font
		font_bold = Lib.font("bold", null)
		if font_bold == null:
			font_bold = font
		board.draw.connect(_draw_hud)


func announce(msg: String, secs := 3.6) -> void:
	announce_text = msg
	announce_t = secs


func flash_hit() -> void:
	hit_marker_t = 0.22


func flash_hurt() -> void:
	hurt_flash = 0.45


func push_sound_arc(label: String, pos: Vector3, col: Color) -> void:
	if blind:
		return
	sound_arcs.append({"label": label, "pos": pos, "color": col, "left": 2.4, "total": 2.4})
	if sound_arcs.size() > 6:
		sound_arcs.pop_front()


func _physics_process(d: float) -> void:
	if blind:
		return
	announce_t = maxf(0.0, announce_t - d)
	hit_marker_t = maxf(0.0, hit_marker_t - d)
	hurt_flash = maxf(0.0, hurt_flash - d * 1.4)
	for i in range(sound_arcs.size() - 1, -1, -1):
		sound_arcs[i].left -= d
		if sound_arcs[i].left <= 0.0:
			sound_arcs.remove_at(i)
	_redraw_tick += 1
	if _redraw_tick % 2 == 0 and board:
		board.queue_redraw()


func _draw_hud() -> void:
	if game == null:
		return
	var sz := board.get_viewport_rect().size
	var w := sz.x
	var h := sz.y
	var bare: bool = Yard.feel.get("bare", false)

	# 1. Hurt edge & Lightning screen glare
	if hurt_flash > 0.01:
		var ec := Color(0.85, 0.22, 0.16, hurt_flash * 0.45)
		board.draw_rect(Rect2(0, 0, w, 12), ec)
		board.draw_rect(Rect2(0, h - 12, w, 12), ec)
		board.draw_rect(Rect2(0, 0, 12, h), ec)
		board.draw_rect(Rect2(w - 12, 0, 12, h), ec)
	if game.lightning_flash > 0.05:
		board.draw_rect(Rect2(0, 0, w, h), Color(0.75, 0.86, 1.0, game.lightning_flash * 0.22))

	# 2. TOP-CENTER: Storm Tide Forecast & Main Objective
	var top_w := 294.0
	var top_x := (w - top_w) * 0.5
	_panel(Rect2(top_x, 8, top_w, 44), Color(0.06, 0.09, 0.13, 0.84), Color(0.55, 0.68, 0.78, 0.65))
	var tide_msg: String = game.tide_headline()
	_text_c(tide_msg, Vector2(w * 0.5, 23), 11, Color(0.95, 0.80, 0.42) if game.tide_timer < 12.0 else Color(0.78, 0.90, 0.98), true)
	_text_c(game.goal_text, Vector2(w * 0.5, 41), 10, Color(0.96, 0.96, 0.92), false)

	# 3. TOP-LEFT: Player Health, Stamina/Breath, & Crew Roster
	var crew0: Array = game.crew_members(0)
	var roster_h := 56.0 + float(crew0.size()) * 17.0
	_panel(Rect2(10, 8, 162, roster_h), Color(0.06, 0.09, 0.13, 0.80), Color(0.28, 0.72, 0.78, 0.7))
	_text("THE IRONBOUND", Vector2(18, 22), 11, Color(0.45, 0.92, 0.95), true)
	_text(game.crew_order.to_upper(), Vector2(124, 22), 10, Color(0.98, 0.82, 0.40), true)
	# Health bar
	_bar(Rect2(18, 28, 144, 11), Yard.health, Color(0.22, 0.78, 0.52) if Yard.health > 0.35 else Color(0.92, 0.32, 0.22))
	_text("HP %d%%" % int(round(Yard.health * 100.0)), Vector2(22, 37), 9, Color.WHITE, true)
	# Stamina / Breath slim bar
	var wind_val: float = game.hero.wind if is_instance_valid(game.hero) else 1.0
	var breath_val: float = game.hero.breath if is_instance_valid(game.hero) else 1.0
	if breath_val < 0.98:
		_bar(Rect2(18, 42, 144, 5), breath_val, Color(0.35, 0.82, 0.98))
	else:
		_bar(Rect2(18, 42, 144, 5), wind_val, Color(0.92, 0.76, 0.32))
	# Crewmates status
	var ry := 58.0
	for m in crew0:
		if not is_instance_valid(m):
			continue
		var st_col := Color(0.45, 0.90, 0.65)
		var tag: String = m.member_name
		if m.eliminated:
			st_col = Color(0.45, 0.48, 0.52)
			tag += " [OUT]"
		elif m.downed:
			st_col = Color(1.0, 0.45, 0.22)
			tag += " [DOWN %ds]" % ceili(m.bleed_left)
		_text(tag, Vector2(18, ry + 5), 10, st_col, m.downed)
		if not m.eliminated:
			var frac: float = clampf(m.bleed_left / 18.0, 0.0, 1.0) if m.downed else clampf(m.hp / m.max_hp, 0.0, 1.0)
			_bar(Rect2(108, ry - 2, 54, 7), frac, st_col)
		ry += 17.0

	# 4. TOP-RIGHT: 4-Crew Alive Standings + Optional Nautical Chart Minimap
	_panel(Rect2(w - 156, 8, 146, 56), Color(0.06, 0.09, 0.13, 0.80), Color(0.65, 0.68, 0.72, 0.6))
	var alive_crews: int = game.crews_standing()
	_text("%d CREWS STANDING" % alive_crews, Vector2(w - 148, 22), 11, Color(0.98, 0.88, 0.58), true)
	for cid in 4:
		var cnt: int = game.crew_alive_count(cid)
		var cx := w - 148.0 + float(cid) * 34.0
		var col: Color = game.CREW_COLORS[cid]
		var box_c := col if cnt > 0 else Color(0.24, 0.26, 0.30)
		board.draw_rect(Rect2(cx, 30, 28, 24), Color(box_c.r, box_c.g, box_c.b, 0.32))
		board.draw_rect(Rect2(cx, 30, 28, 24), box_c, false, 1.5)
		_text_c(str(cnt), Vector2(cx + 14.0, 47), 13, Color.WHITE if cnt > 0 else Color(0.45, 0.48, 0.52), true)

	if not bare:
		_draw_chart(Rect2(w - 116, 70, 106, 106))

	# 5. BOTTOM-LEFT: Salvage Wood/Rope, Build Piece, Crew Commands & Tonic
	_panel(Rect2(10, h - 76, 198, 66), Color(0.06, 0.09, 0.13, 0.82), Color(0.65, 0.54, 0.38, 0.7))
	_text("WOOD %d   ROPE %d   TONIC %d" % [game.wood, game.rope, game.tonics], Vector2(18, h - 58), 11, Color(0.94, 0.82, 0.56), true)
	var bpiece: String = game.BUILD_KINDS[game.build_index].to_upper()
	var can_b: bool = game.wood >= 2 and game.rope >= 1
	_text("[L] BUILD %s (2W 1R)" % bpiece, Vector2(18, h - 40), 11, Color(0.55, 0.96, 0.68) if can_b else Color(0.58, 0.60, 0.62), true)
	_text("[UP] GO  [DN] COVER/FOLLOW  [R-D] HEAL", Vector2(18, h - 22), 9, Color(0.76, 0.84, 0.90), false)

	# 6. BOTTOM-RIGHT: Two Weapon Slots + Ammo/Reload + Interact Hint
	_panel(Rect2(w - 208, h - 76, 198, 66), Color(0.06, 0.09, 0.13, 0.82), Color(0.58, 0.72, 0.82, 0.7))
	for slot_i in 2:
		var wid: String = game.slots[slot_i]
		var active: bool = (slot_i == game.active_slot)
		var sy := h - 68.0 + float(slot_i) * 28.0
		var bg := Color(0.18, 0.28, 0.36, 0.88) if active else Color(0.09, 0.12, 0.16, 0.65)
		board.draw_rect(Rect2(w - 200, sy, 182, 23), bg)
		if active:
			board.draw_rect(Rect2(w - 200, sy, 182, 23), Color(0.95, 0.82, 0.42), false, 1.5)
		var wname: String = "(Empty Slot)" if wid == "" else game.weapons.DEFS[wid].name.to_upper()
		var ammo_s := ""
		if wid != "":
			var def: Dictionary = game.weapons.DEFS[wid]
			if def.clip > 0:
				if active and game.reload_t > 0.0:
					ammo_s = "RELOAD"
				else:
					ammo_s = "%d/%d" % [game.slot_ammo[slot_i], def.clip]
			else:
				ammo_s = "MELEE"
		_text("%d. %s" % [slot_i + 1, wname], Vector2(w - 194, sy + 16), 11, Color.WHITE if active else Color(0.68, 0.74, 0.78), active)
		_text(ammo_s, Vector2(w - 68, sy + 16), 10, Color(0.98, 0.82, 0.42) if active else Color(0.58, 0.64, 0.68), true)
	_text("[Y] SWAP   [ZL] AIM/BLOCK   [ZR] FIRE", Vector2(w - 200, h - 13), 9, Color(0.75, 0.84, 0.90), false)

	# 7. CENTER-BOTTOM: Context Prompt & Announcements
	var prompt_s: String = game.current_hint()
	if prompt_s != "":
		_panel(Rect2(w * 0.5 - 110, h - 104, 220, 24), Color(0.05, 0.08, 0.12, 0.86), Color(0.95, 0.80, 0.40, 0.9))
		_text_c("[X] " + prompt_s, Vector2(w * 0.5, h - 88), 11, Color(1.0, 0.92, 0.62), true)
	if announce_t > 0.0 and announce_text != "":
		var a := clampf(announce_t, 0.0, 1.0)
		_panel(Rect2(w * 0.5 - 170, 62, 340, 26), Color(0.08, 0.11, 0.16, 0.82 * a), Color(0.95, 0.74, 0.35, 0.85 * a))
		_text_c(announce_text, Vector2(w * 0.5, 79), 11, Color(1.0, 0.94, 0.78, a), true)

	# 8. CENTER: Ballistic Aim Reticle + Drop Ticks + Hitmarker
	var mid := Vector2(w * 0.5, h * 0.5)
	var spread_px := 7.0 if game.aiming else 13.0
	var rcol := Color(1.0, 0.92, 0.62, 0.92) if game.aiming else Color(0.88, 0.94, 0.98, 0.75)
	board.draw_line(mid + Vector2(-spread_px - 6, 0), mid + Vector2(-spread_px, 0), rcol, 1.6)
	board.draw_line(mid + Vector2(spread_px, 0), mid + Vector2(spread_px + 6, 0), rcol, 1.6)
	board.draw_line(mid + Vector2(0, -spread_px - 5), mid + Vector2(0, -spread_px), rcol, 1.6)
	# Ballistic gravity drop ticks below center
	board.draw_line(mid + Vector2(-4, spread_px + 4), mid + Vector2(4, spread_px + 4), Color(rcol.r, rcol.g, rcol.b, 0.65), 1.2)
	board.draw_line(mid + Vector2(-2.5, spread_px + 10), mid + Vector2(2.5, spread_px + 10), Color(rcol.r, rcol.g, rcol.b, 0.45), 1.2)
	if hit_marker_t > 0.0:
		var hc := Color(1.0, 0.85, 0.35, clampf(hit_marker_t * 5.0, 0.0, 1.0))
		for sx in [-1.0, 1.0]:
			for sy in [-1.0, 1.0]:
				board.draw_line(mid + Vector2(sx * 4, sy * 4), mid + Vector2(sx * 11, sy * 11), hc, 2.2)

	# 9. DIRECTIONAL SOUND ARCS ("Sound tells more than sight" — visible right in the picture!)
	_draw_sound_arcs(mid)


func _draw_sound_arcs(mid: Vector2) -> void:
	if sound_arcs.is_empty() or not is_instance_valid(Yard.me):
		return
	var cam := get_viewport().get_camera_3d()
	if cam == null:
		return
	var f := -cam.global_basis.z
	var cam_yaw := atan2(-f.x, -f.z)
	for sa in sound_arcs:
		var d: Vector3 = sa.pos - Yard.me.global_position
		var dist := Vector2(d.x, d.z).length()
		if dist < 1.5:
			continue
		var world_ang := atan2(-d.x, -d.z)
		var rel := wrapf(world_ang - cam_yaw, -PI, PI)
		var dir2 := Vector2(-sin(rel), -cos(rel))
		var alpha := clampf(sa.left / sa.total, 0.0, 1.0)
		var col := Color(sa.color.r, sa.color.g, sa.color.b, alpha * 0.92)
		var pt := mid + dir2 * 64.0
		var perp := Vector2(-dir2.y, dir2.x) * 14.0
		board.draw_line(pt - perp, pt + dir2 * 8.0, col, 2.4)
		board.draw_line(pt + perp, pt + dir2 * 8.0, col, 2.4)
		_text_c(sa.label.to_upper(), pt + dir2 * 18.0, 9, col, true)


func _draw_chart(rect: Rect2) -> void:
	_panel(rect, Color(0.04, 0.09, 0.14, 0.84), Color(0.55, 0.68, 0.76, 0.72))
	var ctr := rect.position + rect.size * 0.5
	var sc := rect.size.x / 136.0
	# Draw islands with drowning tint & next-doom ring
	for isl in game.world.islands:
		var p := ctr + Vector2(isl.center2.x, isl.center2.y) * sc
		var r_px: float = maxf(4.0, isl.radius * sc)
		var col := Color(0.18, 0.28, 0.34, 0.55) if isl.drowned else (Color(0.58, 0.52, 0.36, 0.95) if isl.tier == 4 else Color(0.32, 0.44, 0.38, 0.92))
		board.draw_circle(p, r_px, col)
		if isl.tier == game.next_doom_tier and not isl.drowned:
			board.draw_arc(p, r_px + 2.5, 0.0, TAU, 16, Color(0.95, 0.42, 0.32, 0.95), 1.6)
		elif isl.tier == 4:
			board.draw_arc(p, r_px + 1.5, 0.0, TAU, 16, Color(0.98, 0.84, 0.42, 0.9), 1.4)
	# Bridges
	for br in game.world.bridges:
		var a: Vector2 = ctr + Vector2(br.start.x, br.start.z) * sc
		var b: Vector2 = ctr + Vector2(br.end.x, br.end.z) * sc
		board.draw_line(a, b, Color(0.75, 0.62, 0.44, 0.75), 1.4)
	# Crewmates & known/flared foes
	for m in game.all_fighters():
		if not is_instance_valid(m) or m == Yard.me or m.get("eliminated") == true:
			continue
		var mp: Vector2 = ctr + Vector2(m.global_position.x, m.global_position.z) * sc
		if not rect.has_point(mp):
			continue
		var is_ally: bool = m.get("side") == "me"
		if is_ally or game.lightning_flash > 0.1 or m.global_position.distance_to(Yard.me.global_position) < 28.0:
			var dc: Color = Color(0.42, 0.96, 0.82) if is_ally else m.crew_color
			board.draw_circle(mp, 2.6 if is_ally else 2.4, dc)
	# Player arrow
	if is_instance_valid(Yard.me):
		var pp := ctr + Vector2(Yard.me.global_position.x, Yard.me.global_position.z) * sc
		var cam := get_viewport().get_camera_3d()
		var yaw := 0.0
		if cam:
			var f := -cam.global_basis.z
			yaw = atan2(-f.x, -f.z)
		var fwd := Vector2(-sin(yaw), -cos(yaw))
		var rt := Vector2(-fwd.y, fwd.x)
		board.draw_colored_polygon(PackedVector2Array([pp + fwd * 5.2, pp - fwd * 3.5 + rt * 3.2, pp - fwd * 3.5 - rt * 3.2]), Color(1.0, 0.94, 0.52))


func _panel(r: Rect2, bg: Color, edge: Color) -> void:
	board.draw_rect(r, bg)
	board.draw_rect(r, edge, false, 1.3)


func _bar(r: Rect2, frac: float, col: Color) -> void:
	board.draw_rect(r, Color(0.05, 0.07, 0.10, 0.9))
	board.draw_rect(Rect2(r.position, Vector2(r.size.x * clampf(frac, 0.0, 1.0), r.size.y)), col)
	board.draw_rect(r, Color(0.75, 0.82, 0.88, 0.35), false, 1.0)


func _text(s: String, at: Vector2, size: int, col: Color, bold: bool) -> void:
	var f := font_bold if bold else font
	board.draw_string_outline(f, at, s, HORIZONTAL_ALIGNMENT_LEFT, -1, size, 3, Color(0.02, 0.03, 0.05, 0.92))
	board.draw_string(f, at, s, HORIZONTAL_ALIGNMENT_LEFT, -1, size, col)


func _text_c(s: String, at: Vector2, size: int, col: Color, bold: bool) -> void:
	var f := font_bold if bold else font
	var tw := f.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x
	_text(s, Vector2(at.x - tw * 0.5, at.y), size, col, bold)
