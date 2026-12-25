extends Control

const INK := Color("101127")
const PANEL := Color("14152df0")
const WHITE := Color("fffaf1")
const SUN := Color("ffde46")
const PINK := Color("ff474e")
const BLUE := Color("52eeff")
const MINT := Color("6bf9a8")
const RET := Vector2(320, 240)
const FACES = ["bangers-regular", "lilitaone-regular", "anton-regular", "jersey10-regular", "quantico-regular", "luckiestguy-regular"]
const GOALS = ["FINISH TOP 3", "MAKE THE PODIUM", "TAKE A TOP 3 SPOT", "PLACE 1ST TO 3RD", "END IN THE TOP 3", "TOP THREE WINS"]
const ACTIONS = ["Last one standing", "Keep your duo alive", "One weapon only", "Find a blaster", "Beat the tide", "Lights out", "Float and fire", "Hold crown 10s", "One shot kills", "Hunt moving chairs"]
const TINT = ["ff6154", "ffce3a", "68edff", "bb93ff", "72f1bd", "ff9a34"]
var g
var bold: Font
var compact: Font
var faces := []
var host: int
var face: Font
var accent: Color


func _ready():
	bold = Lib.font("fonts/archivoblack-regular")
	compact = Lib.font("fonts/anton-regular")
	for id in FACES:
		faces.append(Lib.font("fonts/" + id))
	mouse_filter = MOUSE_FILTER_IGNORE
	size = Vector2(640, 480)


func ink(p: Vector2, s: String, h: int, color := WHITE, font: Font = null, align := 0, outline := 0):
	if not font:
		font = bold
	var x = p.x
	if align:
		x -= font.get_string_size(s, HORIZONTAL_ALIGNMENT_LEFT, -1, h).x * align * 0.5
	var at := Vector2(roundf(x), roundf(p.y))
	if outline:
		draw_string_outline(font, at, s, HORIZONTAL_ALIGNMENT_LEFT, -1, h, outline, INK)
	draw_string(font, at, s, HORIZONTAL_ALIGNMENT_LEFT, -1, h, color)


func plate(x: float, y: float, w: float, h: float, c: Color, slant := 7.0):
	draw_set_transform_matrix(Transform2D(Vector2.RIGHT, Vector2(-slant / h, 1), Vector2(x + slant, y)))
	draw_rect(Rect2(0, 0, maxf(1, w - slant), h), c)
	draw_set_transform_matrix(Transform2D.IDENTITY)


func band(x: float, y: float, w: float, h: float, f: float, c: Color):
	plate(x - 1, y - 1, w + 2, h + 2, INK, 3)
	plate(x, y, w, h, Color("46445c"), 3)
	if f > 0.025:
		plate(x, y, w * minf(1.0, f), h, c, 3)


func _draw():
	if not g or not g.zone:
		return
	host = g.hosts[g.index]
	face = faces[host]
	accent = Color(TINT[host])
	if g.interval > 0 or Yard.ended or Input.is_action_pressed("select"):
		scoreboard()
		return
	var a = g.player
	if a.alive:
		world_labels()
		edges()
		reticle()
		vitals()
		weapon()
		if g.note_t > 0:
			ink(Vector2(320, 327), g.notice, 19, SUN, compact, 1, 6)
		if a.eating > 0:
			ink(Vector2(320, 293), "HEALING", 16, MINT, compact, 1, 5)
		elif a.guard:
			ink(Vector2(320, 293), "SHIELD", 16, BLUE, compact, 1, 5)
		elif a.disguised:
			ink(Vector2(320, 293), "DISGUISED", 16, SUN, compact, 1, 5)
		if a.hurt > 0:
			var alpha: float = 0.48 * a.hurt / 0.19
			for j in 4:
				draw_rect(Rect2(j * 5, j * 5, 640 - j * 10, 480 - j * 10), Color(1, 0.15, 0.21, alpha * (1 - j * 0.24)), false, 6.0)
	else:
		plate(166, 377, 308, 62, PANEL)
		ink(Vector2(320, 403), "OUT   /   PLACE " + str(a.place), 23, SUN, compact, 1)
		ink(Vector2(320, 426), "WATCHING   " + g.roster[g.watching].tag.to_upper(), 15, WHITE, bold, 1)
	header()
	objective()


func header():
	plate(-15, 10, 235, 37, PANEL, 11)
	plate(-15, 10, 77, 37, accent, 11)
	ink(Vector2(9, 37), "%d/6" % (g.index + 1), 24, INK, compact)
	ink(Vector2(66, 36), g.zone.NAMES[g.zone.kind].to_upper(), 20, WHITE, compact)
	plate(-6, 47, 161, 22, INK, 7)
	ink(Vector2(10, 63), "%02d PTS" % g.scores[0], 14, SUN)
	ink(Vector2(80, 63), "#%d" % (g.order.find(0) + 1) if g.index else "CUP", 14, WHITE)
	plate(467, 10, 186, 37, PANEL, 11)
	plate(462, 10, 6 + 11, 37, accent, 11)
	ink(Vector2(483, 38), "%02d" % g.alive, 26, WHITE, compact)
	ink(Vector2(513, 35), "LEFT", 13)
	ink(Vector2(570, 38), str(g.player.frag), 26, SUN, compact)
	ink(Vector2(598, 35), "KO", 13, SUN)
	var t := ceili((36 if g.rule == 4 else 43) - g.elapsed)
	if g.elapsed < 1.3 and host != 2:
		ink(Vector2(561, 83 if g.index else 65), "+3 KO   +1 / 50 DMG", 12, SUN, bold, 1, 4)
	ink(Vector2(320, 33), "0:%02d" % maxi(0, t), 19, WHITE if t > 8 else PINK, bold, 1, 6)
	if g.index and g.order[0] != 0:
		var top: int = g.order[0]
		ink(Vector2(626, 65), "%s  %d" % [g.tags[top].to_upper(), g.scores[top]], 13, SUN, bold, 2, 5)


func objective():
	var text: String = g.MODES[g.rule]
	if g.rule == 7 and g.crown >= 0:
		var holder = g.roster[g.crown]
		text = "%s   %.1f / 10" % [holder.tag.to_upper(), holder.held]
	elif g.rule == 2:
		text = g.player.GUNS[g.single] + " ONLY"
	elif g.rule == 1:
		text = "DUO  /  " + g.roster[1].tag.to_upper() + (" OUT" if not g.roster[1].alive else "")
	elif g.rule == 5 and g.elapsed < 3.3:
		text = "LIGHTS OUT IN " + str(ceili(3.4 - g.elapsed))
	elif g.rule == 3:
		text = "FIND A GUN" if not g.player.gun else "SCAVENGE"
	var out: bool = g.flat(g.player.position - g.zone.middle).length() > g.radius
	if out and g.player.alive:
		text = "FLEE THE TIDE!"
	elif (g.rule == 4 or g.elapsed > 17) and g.radius < 18 and g.rule != 7:
		text = "TIDE   %dm" % ceili(g.radius)
	var col := PINK if out else accent
	var x: float = [321, 133, 514, 320, 322, 124][host]
	var y: float = [65, 94, 94, 370, 65, 342][host]
	var h: int = [23, 19, 20, 26, 17, 18][host]
	var w := maxf(face.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, h).x + 28, 180)
	x = clampf(x, w / 2 + 6, 634 - w / 2)
	plate(x - w * 0.5 - 2, y - 22, w + 4, 29, INK, 8)
	plate(x - w * 0.5, y - 24, w, 28, col, 8)
	ink(Vector2(x, y - 3), text, h, INK, face, 1)
	if g.elapsed < 4.3 or g.elapsed > 31:
		ink(Vector2(x, y + 23), GOALS[host], 14, WHITE, bold, 1, 5)
		if g.elapsed < 3.4:
			ink(Vector2(x, y + 44), ACTIONS[g.rule], 16, SUN, bold, 1, 5)


func vitals():
	var a = g.player
	plate(-10, 415, 209, 54, PANEL, 12)
	plate(-5, 392, 106, 23, accent)
	ink(Vector2(9, 410), a.suit[0], 16, INK)
	var hp: Color = MINT if a.hp > 0.3 else PINK
	ink(Vector2(9, 454), str(ceili(100 * a.hp)), 30, hp, compact)
	band(60, 428, 119, 14, a.hp, hp)
	for j in range(1, 5):
		draw_line(Vector2(60 + 23.8 * j, 441), Vector2(64 + 23.8 * j, 428), INK, 1.6)
	band(60, 448, 119, 7, a.charge, BLUE)
	if a.plate > 0:
		band(102, 401, 82, 9, a.plate / 0.45, SUN)
	if a.cell and (host != 5 or g.elapsed > 4.3 and g.elapsed < 31):
		ink(Vector2(13, 383), "CELL  >  HOME PIT", 15, SUN, compact, 0, 5)
	if a.evade > 0:
		band(7, 465, 155, 4, 1.0 - a.evade / 1.42, WHITE)


func weapon():
	var a = g.player
	plate(452, 418, 204, 51, PANEL, 11)
	plate(532, 394, 126, 24, accent, 7)
	ink(Vector2(558, 412), a.GUNS[a.gun], 16, INK)
	if a.loading > 0:
		ink(Vector2(553, 451), "RELOAD", 21, SUN, compact)
		draw_arc(RET, 19, -1.57, -1.57 + TAU * clampf(1.0 - a.loading / (0.68 + 0.035 * a.CLIPS[a.gun]), 0, 1), 22, SUN, 3, true)
	elif a.gun:
		ink(Vector2(554, 457), "%02d" % a.ammo, 31, WHITE, compact)
		ink(Vector2(593, 454), "/%d" % a.CLIPS[a.gun], 17, accent, compact)
	else:
		ink(Vector2(555, 453), "UNARMED", 16, PINK, compact)
	for j in 2:
		var x := 482 + 39 * j
		var qty: int = a.bombs if j == 0 else a.food
		var c := SUN if j == 0 else MINT
		if not qty:
			c = Color("9698a5")
		draw_circle(Vector2(x, 434), 10, c)
		ink(Vector2(x, 440), "Y" if j == 0 else "B", 14, INK, bold, 1)
		ink(Vector2(x, 462), str(qty), 15, c, bold, 1)


func reticle():
	var col := PINK if g.aim_id >= 0 else WHITE
	var spread: float = 7 + maxf(g.player.fire * 50, 0)
	for j in 4:
		var v := Vector2.from_angle(j * PI / 2)
		draw_line(RET + v * spread, RET + v * (spread + 7), INK, 4, true)
		draw_line(RET + v * spread, RET + v * (spread + 7), col, 2, true)
		if g.flash > 0:
			var d := v.rotated(PI / 4)
			draw_line(RET + d * 5, RET + d * 15, SUN, 3, true)
	draw_circle(RET, 2.3, INK)
	draw_circle(RET, 1.5, col)
	if g.flash > 0:
		ink(RET + Vector2(24, -15 + g.flash * 26), g.pop, 22, SUN, compact, 0, 5)


func world_labels():
	var cam: Camera3D = g.cam
	var p: Vector3 = g.player.position
	for a in g.roster:
		if not a.id or not a.alive or a.disguised:
			continue
		var at: Vector3 = a.position + Vector3.UP * (a.tall + 0.32)
		if not cam.is_position_in_frustum(at) or g.ray(cam.position, a.chest(), 9):
			continue
		var pos := cam.unproject_position(at)
		if pos.y < 68 or pos.y > 396:
			continue
		var d := p.distance_to(at)
		if g.rule == 5 and d > 15 and a.fire <= 0:
			continue
		var active: bool = g.aim_id == a.id
		var w := clampf(420.0 / d, 26, 58)
		var color := PINK if a.side else BLUE
		if a.id == g.crown:
			color = SUN
		band(pos.x - w / 2, pos.y, w, 5, a.hp, color)
		if d < 12 or active or a.id == g.crown or not a.side:
			ink(pos + Vector2(0, -4), a.tag.to_upper(), 14, WHITE, compact, 1, 4)
		if a.spool > 0 and a.target == 0 and a.cool < 0.18 and not a.loading > 0:
			ink(pos + Vector2(w / 2 + 7, 4), "!", 19, SUN, compact, 1, 4)
	var nearest = 8.0
	var label = null
	for l in g.supplies:
		var d := p.distance_to(l.pos)
		if d < nearest and cam.is_position_in_frustum(l.pos) and not g.ray(cam.position, l.pos + Vector3.UP * 0.6, 9):
			nearest = d
			label = l
	if label:
		var at: Vector3 = label.pos + Vector3.UP * 1.52
		var pos := cam.unproject_position(at)
		if pos.y > 90 and pos.y < 370 and pos.distance_to(RET) > 32:
			ink(pos, g.LOOT[label.kind].to_upper(), 15, SUN, compact, 1, 4)
	if not Yard.feel.get("bare", false):
		if g.radius < g.flat(p - g.zone.middle).length() + 1.8:
			direction(g.zone.middle, MINT, 1, true)
		elif g.player.cell and g.crown != 0:
			direction(g.home.position, SUN, 1, true)
		elif g.rule == 7 and g.crown != 0:
			if g.crown >= 0:
				direction(g.roster[g.crown].position, SUN, 1, true)
			else:
				var crown = g.near_item(g.player, 7, 90)
				if crown:
					direction(crown.pos, SUN, 1, true)


func edges():
	for t in g.traces:
		var age: float = g.elapsed - t[1]
		if age < 0.79:
			direction(t[0], PINK if t[2] else Color("ff9b32"), 1 - age / 0.79, false)


func direction(pos: Vector3, c: Color, f: float, goal: bool):
	var delta := pos - g.player.position as Vector3
	var dir := Vector2(delta.dot(g.cam.basis.x), delta.dot(g.cam.basis.z)).normalized()
	if dir.length_squared() < 0.1:
		return
	var size := Vector2(287, 153) if goal else Vector2(303, 178)
	var at := RET + dir / maxf(absf(dir.x) / size.x, absf(dir.y) / size.y)
	var ort := dir.orthogonal()
	c.a = f
	draw_colored_polygon(PackedVector2Array([at + dir * 11, at - dir * 6 + ort * 9, at - dir * 3, at - dir * 6 - ort * 9]), c)
	if goal:
		ink(at - dir * 28 + Vector2(0, 5), str(roundi(delta.length())) + "m", 14, WHITE, compact, 1, 4)
	else:
		draw_line(at - ort * 15 + dir * 14, at + ort * 15 + dir * 14, c, 3, true)


func scoreboard():
	var last: bool = g.index == g.HEATS - 1 and (g.interval > 0 or Yard.ended)
	var won: bool = g.order.find(0) < 3
	draw_rect(Rect2(0, 0, 640, 480), Color("0d1025a0"))
	plate(88, 33, 470, 404, PANEL, 24)
	plate(91, 32, 468, 56, accent, 12)
	ink(Vector2(324, 23), "L A S T   S T R E E T", 15, WHITE, bold, 1, 5)
	var title = "COMET CUP   /   HEAT %d" % (g.index + 1)
	if last:
		title = "PODIUM FINISH" if won else "CUP OVER"
	ink(Vector2(320, 74), title, 35, INK, compact, 1)
	ink(Vector2(132, 118), "RANK    PILOT", 16)
	for j in 4:
		ink(Vector2([323, 375, 427, 485][j], 118), ["HEAT", "KO", "DMG", "PTS"][j], 14, WHITE, bold, 1)
	var slots = g.order.slice(0, 7)
	if 0 not in slots:
		slots[6] = 0
	for i in slots.size():
		var id: int = slots[i]
		var a = g.roster[id]
		var y: int = 149 + i * 34
		var col := INK if id == 0 else WHITE
		plate(116, y - 23, 402, 31, SUN if id == 0 else Color("292e48"))
		ink(Vector2(139, y), "#%d" % (g.order.find(id) + 1), 18, col)
		ink(Vector2(208, y), a.tag.to_upper(), 17, col)
		ink(Vector2(323, y), str(a.place) if a.place else "-", 16, col, bold, 1)
		ink(Vector2(375, y), str(a.frag), 16, col, bold, 1)
		ink(Vector2(427, y), "+" + str(a.bonus()), 16, col, bold, 1)
		ink(Vector2(485, y), str(g.scores[id]), 20, col, compact, 1)
	ink(Vector2(316, 402), "YOUR PLACE   #%d     /     TOP 3 WINS" % (g.order.find(0) + 1), 19, WHITE, compact, 1)
	if g.interval <= 0 and not last:
		ink(Vector2(315, 429), "+3 PER KO    /    +1 PER 50 DAMAGE", 14, SUN, bold, 1)
	if not last and g.interval > 0:
		ink(Vector2(312, 427), "NEXT   " + g.zone.NAMES[g.maps[g.index + 1]].to_upper(), 14, accent, bold, 1)
