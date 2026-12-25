extends CanvasLayer
## Adventure HUD for Drowned Keys (crisp and readable at 640x480 and 320x240):
##   - Top-left: Health bar, lives, breath bar (underwater), and Water Level badge (LOW/MID/HIGH)
##   - Top-right: 3-Level Temple Minimap (visited rooms, full plan + markers once Temple Map is found)
##   - Bottom-left: Keys (Small/Big), Map icon, Room title, and Current Goal banner
##   - Bottom-right: Two dedicated Tool Slots ([Y] Tool 1, [ZR] Tool 2) + contextual [X] interact hint
##   - Top-center: Drowned Master boss health bar & weak-spot status

const Gen := preload("res://play/drowned_keys/temple_gen.gd")

const TOOL_LABELS := {
	"bombs": ["Bombs", "icons/unlit-bomb"],
	"grappling_hook": ["Grapple", "icons/spear-hook"],
	"lantern": ["Lantern", "icons/lantern-flame"],
	"iron_boots": ["Iron Boots", "icons/metal-boot"],
	"boomerang": ["Boomerang", "icons/boomerang"],
}

var game: Node
var font: Font
var icons := {}

var hp_bar: ColorRect
var hp_bg: ColorRect
var _last_hp := 1.0
var _hp_flash := 0.0
var lives_lbl: Label
var breath_bg: ColorRect
var breath_bar: ColorRect
var water_lbl: Label
var water_pips := []

var key_lbl: Label
var big_key_icon: TextureRect
var map_icon: TextureRect
var room_lbl: Label
var goal_lbl: Label

var tool_slots := []  # [{panel, icon, name_lbl, key_lbl, active_border}]
var prompt_panel: PanelContainer
var prompt_lbl: Label

var boss_box: Control
var boss_bar: ColorRect
var boss_lbl: Label
var boss_sub: Label

var toast_panel: PanelContainer
var toast_lbl: Label
var toast_timer := 0.0

var minimap: Control
var minimap_floor_lbl: Label


class MinimapDraw extends Control:
	var hud: CanvasLayer

	func _draw() -> void:
		if hud == null or hud.game == null or hud.game.plan.is_empty():
			return
		var g = hud.game
		var plan: Dictionary = g.plan
		var cur_fl: int = g.current_floor()
		# Background panel
		draw_rect(Rect2(Vector2.ZERO, size), Color(0.05, 0.08, 0.12, 0.82), true)
		draw_rect(Rect2(Vector2.ZERO, size), Color(0.75, 0.65, 0.35, 0.85), false, 2.0)

		# Compute scale to fit current floor rooms cleanly
		var mn := Vector2(999, 999)
		var mx := Vector2(-999, -999)
		for m in plan.rooms:
			if m.kind == "boss_hall":
				continue
			var r: Rect2i = m.world_rect
			mn.x = minf(mn.x, r.position.x)
			mn.y = minf(mn.y, r.position.y)
			mx.x = maxf(mx.x, r.end.x)
			mx.y = maxf(mx.y, r.end.y)
		var span := (mx - mn).max(Vector2(10, 10))
		var pad := 10.0
		var usable := size - Vector2(pad * 2.0, pad * 2.0 + 14.0)
		var sc := minf(usable.x / span.x, usable.y / span.y)
		var org := Vector2(pad, pad + 14.0) + (usable - span * sc) * 0.5

		# Draw rooms on current floor (or spanning it)
		for m in plan.rooms:
			var on_fl: bool = cur_fl >= m.floor and cur_fl < m.floor + m.levels
			if not on_fl:
				continue
			var visited: bool = g.visited_rooms.has(m.id)
			if not visited and not g.has_map:
				continue
			if m.kind == "boss_hall":
				var bc: Vector3 = plan.boss_center
				var c2 := org + (Vector2(bc.x / Gen.CELL, bc.z / Gen.CELL) - mn) * sc
				draw_circle(c2, 2.8 * sc, Color(0.65, 0.16, 0.18, 0.85) if visited else Color(0.45, 0.12, 0.15, 0.6))
				draw_arc(c2, 2.8 * sc, 0, TAU, 20, Color(1.0, 0.35, 0.3), 1.5)
				continue
			var wr: Rect2i = m.world_rect
			var pos := org + (Vector2(wr.position.x, wr.position.y) - mn) * sc
			var sz := Vector2(wr.size.x, wr.size.y) * sc
			var col := Color(0.24, 0.56, 0.62, 0.9) if visited else Color(0.18, 0.28, 0.36, 0.68)
			if m.kind == "atrium":
				col = Color(0.14, 0.45, 0.68, 0.95)
			elif m.kind in ["sluice_low", "sluice_high"]:
				col = Color(0.22, 0.72, 0.62, 0.92) if (visited or g.has_map) else col
			elif m.kind in ["tool1_barrier", "tool2_barrier"]:
				col = Color(0.72, 0.46, 0.2, 0.9)
			draw_rect(Rect2(pos + Vector2(1, 1), sz - Vector2(2, 2)), col, true)
			draw_rect(Rect2(pos + Vector2(1, 1), sz - Vector2(2, 2)), Color(0.75, 0.85, 0.9, 0.55), false, 1.0)

			# Marker dots when mapped or visited!
			var ctr := pos + sz * 0.5
			if m.kind in ["tool1_sanctuary", "tool2_sanctuary", "vault", "map_alcove"]:
				draw_circle(ctr, 3.0, Color(1.0, 0.86, 0.25))
			elif m.kind in ["sluice_low", "sluice_high"]:
				draw_circle(ctr, 3.0, Color(0.25, 0.95, 1.0))

		# Draw doorway connectors between visible rooms on current floor
		for l in plan.links:
			if l.floor != cur_fl:
				continue
			if not g.has_map and not (g.visited_rooms.has(l.a) and g.visited_rooms.has(l.b)):
				continue
			var lp: Vector3 = l.world_pos
			var p2 := org + (Vector2(lp.x / Gen.CELL, lp.z / Gen.CELL) - mn) * sc
			var dcol := Color(1.0, 0.3, 0.25) if l.how == "boss_door" else (Color(1.0, 0.85, 0.25) if l.how == "key_door" else Color(0.85, 0.92, 0.95, 0.7))
			draw_circle(p2, 2.2, dcol)

		# Player marker arrow!
		if is_instance_valid(Yard.me):
			var mp := Yard.me.global_position
			var p2 := org + (Vector2(mp.x / Gen.CELL, mp.z / Gen.CELL) - mn) * sc
			p2 = p2.clamp(Vector2(6, 18), size - Vector2(6, 6))
			draw_circle(p2, 4.0, Color(1.0, 0.95, 0.3))
			draw_circle(p2, 2.2, Color(0.1, 0.15, 0.2))


func setup(game_: Node) -> void:
	game = game_
	layer = 10
	if DisplayServer.get_name() == "headless":
		return
	font = Lib.font("readable")
	for k in ["icons/hearts", "icons/key", "icons/skeleton-key", "icons/treasure-map", "icons/water-drop", "icons/skull-crossed-bones",
		"icons/unlit-bomb", "icons/spear-hook", "icons/lantern-flame", "icons/metal-boot", "icons/boomerang"]:
		icons[k] = Lib.icon(k)
	_build_ui()


func _build_ui() -> void:
	# ---- TOP-LEFT: Health, Lives, Breath, Water Level ----
	var tl := _panel(Vector2(10, 10), Vector2(204, 78))
	add_child(tl)

	var h_icon := _icon("icons/hearts", Vector2(20, 20), Color("ff4448"))
	h_icon.position = Vector2(8, 8)
	tl.add_child(h_icon)

	hp_bg = ColorRect.new()
	hp_bg.color = Color(0.14, 0.08, 0.1, 0.95)
	hp_bg.position = Vector2(34, 11)
	hp_bg.size = Vector2(126, 15)
	tl.add_child(hp_bg)

	hp_bar = ColorRect.new()
	hp_bar.color = Color("e8353c")
	hp_bar.position = Vector2(36, 13)
	hp_bar.size = Vector2(122, 11)
	tl.add_child(hp_bar)

	lives_lbl = _lbl("x3", 13, Color("ffe8a0"))
	lives_lbl.position = Vector2(166, 8)
	tl.add_child(lives_lbl)

	# Breath bar (shown underwater)
	breath_bg = ColorRect.new()
	breath_bg.color = Color(0.06, 0.16, 0.26, 0.95)
	breath_bg.position = Vector2(34, 30)
	breath_bg.size = Vector2(126, 8)
	breath_bg.visible = false
	tl.add_child(breath_bg)

	breath_bar = ColorRect.new()
	breath_bar.color = Color("42dcff")
	breath_bar.position = Vector2(35, 31)
	breath_bar.size = Vector2(124, 6)
	breath_bar.visible = false
	tl.add_child(breath_bar)

	# Water Level indicator row
	var w_icon := _icon("icons/water-drop", Vector2(18, 18), Color("38d6ff"))
	w_icon.position = Vector2(9, 46)
	tl.add_child(w_icon)

	water_lbl = _lbl("WATER: MID", 13, Color("8ce8ff"))
	water_lbl.position = Vector2(32, 46)
	tl.add_child(water_lbl)

	for i in 3:
		var pip := ColorRect.new()
		pip.size = Vector2(14, 10)
		pip.position = Vector2(144 + i * 18, 50)
		pip.color = Color("35d8ff")
		tl.add_child(pip)
		water_pips.append(pip)

	# ---- TOP-RIGHT: 3-Level Temple Minimap ----
	minimap = MinimapDraw.new()
	minimap.hud = self
	minimap.visible = not Yard.feel.get("bare", false)
	minimap.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	minimap.position = Vector2(-132, 10)
	minimap.size = Vector2(122, 112)
	add_child(minimap)

	minimap_floor_lbl = _lbl("1F  UNMAPPED", 11, Color("d8e6f0"))
	minimap_floor_lbl.position = Vector2(6, 2)
	minimap.add_child(minimap_floor_lbl)

	# ---- BOTTOM-LEFT: Keys, Map, Room Name & Objective ----
	var bl := _panel(Vector2(10, 0), Vector2(310, 74))
	bl.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	bl.position = Vector2(10, -84)
	add_child(bl)

	var k_ic := _icon("icons/key", Vector2(18, 18), Color("f7c531"))
	k_ic.position = Vector2(8, 8)
	bl.add_child(k_ic)
	key_lbl = _lbl("0", 14, Color("ffe890"))
	key_lbl.position = Vector2(29, 7)
	bl.add_child(key_lbl)

	big_key_icon = _icon("icons/skeleton-key", Vector2(20, 20), Color(0.35, 0.38, 0.42, 0.45))
	big_key_icon.position = Vector2(54, 7)
	bl.add_child(big_key_icon)

	map_icon = _icon("icons/treasure-map", Vector2(20, 20), Color(0.35, 0.38, 0.42, 0.45))
	map_icon.position = Vector2(82, 7)
	bl.add_child(map_icon)

	room_lbl = _lbl("Entry Vestibule", 13, Color("a8dce8"))
	room_lbl.position = Vector2(112, 8)
	bl.add_child(room_lbl)

	goal_lbl = _lbl("Explore the sunken temple", 13, Color("fff4d4"))
	goal_lbl.position = Vector2(10, 36)
	goal_lbl.size = Vector2(292, 34)
	goal_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD
	bl.add_child(goal_lbl)

	# ---- BOTTOM-RIGHT: Two Dedicated Tool Slots ([Y] & [ZR]) ----
	var buttons := ["Y", "ZR"]
	for i in 2:
		var slot := _panel(Vector2.ZERO, Vector2(96, 66))
		slot.set_anchors_preset(Control.PRESET_BOTTOM_RIGHT)
		slot.position = Vector2(-212 + i * 104, -76)
		add_child(slot)

		var badge := _lbl("[" + buttons[i] + "]", 12, Color("f7d048"))
		badge.position = Vector2(6, 4)
		slot.add_child(badge)

		var ic := _icon("icons/unlit-bomb", Vector2(28, 28), Color(1, 1, 1, 0.15))
		ic.position = Vector2(34, 14)
		slot.add_child(ic)

		var nl := _lbl("---", 11, Color("a8b8c8"))
		nl.position = Vector2(4, 46)
		nl.size = Vector2(88, 18)
		nl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		slot.add_child(nl)

		var border := ReferenceRect.new()
		border.size = Vector2(96, 66)
		border.border_color = Color("35e8ff")
		border.border_width = 2.5
		border.editor_only = false
		border.visible = false
		slot.add_child(border)

		tool_slots.append({"panel": slot, "icon": ic, "name": nl, "border": border})

	# Contextual [X] prompt pill above tool slots (right-aligned so long text never clips!)
	prompt_panel = PanelContainer.new()
	prompt_panel.set_anchors_preset(Control.PRESET_BOTTOM_RIGHT)
	prompt_panel.grow_horizontal = Control.GROW_DIRECTION_BEGIN
	prompt_panel.offset_right = -10
	prompt_panel.offset_left = -220
	prompt_panel.offset_bottom = -84
	prompt_panel.offset_top = -114
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.06, 0.1, 0.16, 0.88)
	sb.border_color = Color(0.95, 0.82, 0.35, 0.9)
	sb.set_border_width_all(2)
	sb.set_corner_radius_all(5)
	sb.set_content_margin_all(6)
	prompt_panel.add_theme_stylebox_override("panel", sb)
	prompt_lbl = _lbl("[X] Use", 13, Color("fff2b8"))
	prompt_panel.add_child(prompt_lbl)
	prompt_panel.visible = false
	add_child(prompt_panel)

	# ---- TOP-CENTER: Boss Health Bar ----
	boss_box = _panel(Vector2.ZERO, Vector2(260, 48))
	boss_box.set_anchors_preset(Control.PRESET_CENTER_TOP)
	boss_box.position = Vector2(-130, 10)
	boss_box.visible = false
	add_child(boss_box)

	boss_lbl = _lbl("THE DROWNED MASTER", 13, Color("ffd87a"))
	boss_lbl.position = Vector2(10, 4)
	boss_box.add_child(boss_lbl)

	var bbg := ColorRect.new()
	bbg.color = Color(0.14, 0.06, 0.08, 0.95)
	bbg.position = Vector2(10, 22)
	bbg.size = Vector2(240, 10)
	boss_box.add_child(bbg)

	boss_bar = ColorRect.new()
	boss_bar.color = Color("d82834")
	boss_bar.position = Vector2(11, 23)
	boss_bar.size = Vector2(238, 8)
	boss_box.add_child(boss_bar)

	boss_sub = _lbl("SHIELDED", 11, Color("7ee8ff"))
	boss_sub.position = Vector2(10, 33)
	boss_box.add_child(boss_sub)

	# ---- CENTER TOAST BANNER ----
	toast_panel = PanelContainer.new()
	toast_panel.set_anchors_preset(Control.PRESET_CENTER_TOP)
	toast_panel.position = Vector2(-170, 96)
	var tb := StyleBoxFlat.new()
	tb.bg_color = Color(0.05, 0.09, 0.14, 0.9)
	tb.border_color = Color(0.35, 0.88, 1.0, 0.9)
	tb.set_border_width_all(2)
	tb.set_corner_radius_all(6)
	tb.set_content_margin_all(8)
	toast_panel.add_theme_stylebox_override("panel", tb)
	toast_lbl = _lbl("", 14, Color("fff8dc"))
	toast_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	toast_panel.add_child(toast_lbl)
	toast_panel.visible = false
	add_child(toast_panel)


func show_toast(msg: String, secs := 3.2) -> void:
	if DisplayServer.get_name() == "headless" or toast_panel == null:
		return
	toast_lbl.text = msg
	toast_panel.visible = true
	toast_timer = secs


func _process(d: float) -> void:
	if DisplayServer.get_name() == "headless" or game == null or hp_bar == null:
		return
	# Health & lives (brief bright flash on damage so hits pop even at 320x240!)
	if Yard.health < _last_hp - 0.005:
		_hp_flash = 0.28
	_last_hp = Yard.health
	if _hp_flash > 0.0:
		_hp_flash = maxf(0.0, _hp_flash - d)
	hp_bar.color = Color("e8353c").lerp(Color("fff4e0"), clampf(_hp_flash / 0.28, 0.0, 1.0))
	hp_bar.size.x = 122.0 * clampf(Yard.health, 0.0, 1.0)
	var lives_left: int = maxi(0, game.max_lives - Yard.deaths)
	lives_lbl.text = "x%d" % lives_left

	# Breath bar when underwater
	if is_instance_valid(game.hero):
		var show_b: bool = game.hero.breath < 0.99 or game.hero.zone == "water"
		breath_bg.visible = show_b
		breath_bar.visible = show_b
		breath_bar.size.x = 124.0 * clampf(game.hero.breath, 0.0, 1.0)

	# Water level pips
	var wnames := ["LOW", "MID", "HIGH"]
	water_lbl.text = "WATER: " + wnames[game.water_level]
	for i in 3:
		water_pips[i].color = Color("35e8ff") if i <= game.water_level else Color(0.16, 0.22, 0.28, 0.9)

	# Inventory & objective
	key_lbl.text = str(game.small_keys)
	big_key_icon.modulate = Color("38e8ff") if game.has_big_key else Color(0.35, 0.38, 0.42, 0.4)
	map_icon.modulate = Color("f7d048") if game.has_map else Color(0.35, 0.38, 0.42, 0.4)
	room_lbl.text = game.current_room_title()
	goal_lbl.text = game.current_goal_text()

	# Tool slots
	var tools_arr := [
		[game.plan.tool1, game.has_tool1],
		[game.plan.tool2, game.has_tool2],
	]
	for i in 2:
		var tname: String = tools_arr[i][0]
		var owned: bool = tools_arr[i][1]
		var sl: Dictionary = tool_slots[i]
		if owned:
			var meta: Array = TOOL_LABELS[tname]
			sl.icon.texture = icons.get(meta[1], sl.icon.texture)
			sl.icon.modulate = Color("46e8ff") if (tname == "iron_boots" and game.iron_boots_on) else Color("fff2cc")
			sl.name.text = meta[0] + (" ON" if (tname == "iron_boots" and game.iron_boots_on) else "")
			sl.name.add_theme_color_override("font_color", Color("fff4d4"))
			sl.border.visible = (tname == "iron_boots" and game.iron_boots_on)
		else:
			sl.icon.modulate = Color(1, 1, 1, 0.12)
			sl.name.text = "Locked"
			sl.border.visible = false

	# Contextual [X] prompt
	var ptxt: String = game.nearest_prompt()
	if ptxt != "":
		prompt_lbl.text = "[X] " + ptxt
		prompt_panel.visible = true
	else:
		prompt_panel.visible = false

	# Boss bar
	if is_instance_valid(game.boss) and game.boss.awake and not game.boss.dead:
		boss_box.visible = true
		boss_bar.size.x = 238.0 * clampf(game.boss.hp / maxf(game.boss.max_hp, 0.1), 0.0, 1.0)
		var t2_lbl: String = TOOL_LABELS[game.plan.tool2][0]
		boss_sub.text = ("SHIELDED — Use %s [ZR]!" % t2_lbl) if game.boss.shield_up else "WEAK SPOT OPEN — STRIKE [B]!"
		boss_sub.add_theme_color_override("font_color", Color("7ee8ff") if game.boss.shield_up else Color("ffe855"))
	else:
		boss_box.visible = false

	# Toast fade
	if toast_timer > 0.0:
		toast_timer -= d
		if toast_timer <= 0.0:
			toast_panel.visible = false

	# Minimap refresh
	if minimap:
		var fls := ["B1", "1F", "2F"]
		minimap_floor_lbl.text = "%s  %s" % [fls[game.current_floor()], "MAPPED" if game.has_map else "EXPLORE"]
		minimap.queue_redraw()


func _panel(pos: Vector2, sz: Vector2) -> Control:
	var p := Panel.new()
	p.position = pos
	p.size = sz
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.05, 0.08, 0.12, 0.80)
	sb.border_color = Color(0.75, 0.64, 0.36, 0.82)
	sb.set_border_width_all(2)
	sb.set_corner_radius_all(5)
	p.add_theme_stylebox_override("panel", sb)
	return p


func _lbl(txt: String, sz: int, col: Color) -> Label:
	var l := Label.new()
	l.text = txt
	if font:
		l.add_theme_font_override("font", font)
	l.add_theme_font_size_override("font_size", sz)
	l.add_theme_color_override("font_color", col)
	l.add_theme_color_override("font_outline_color", Color(0.04, 0.05, 0.08, 0.95))
	l.add_theme_constant_override("outline_size", 3)
	return l


func _icon(id: String, sz: Vector2, col: Color) -> TextureRect:
	var t := TextureRect.new()
	t.texture = icons.get(id)
	t.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	t.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	t.size = sz
	t.modulate = col
	return t
