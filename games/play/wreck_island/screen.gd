extends CanvasLayer
## WHAT STANDS ON THE SCREEN: what to do now, the four needs, the hour, the bag, the raft's five parts, the craft menu and the chest.
## The menus decide something and so run in every physics step; the drawing decides nothing.

const Pack := preload("res://play/wreck_island/pack.gd")
const INK := Color("0e1a1e")
const PAPER := Color("f6e9c9")
const DIM := Color("b9b08f")
const GOLD := Color("ffbe55")
const RED := Color("ff6a52")
const GREEN := Color("a5d86a")
const BLUE := Color("74c7f2")

var g: Node3D
var menu := ""  # "" "craft" "store"
var at := 0
var chest: Node3D
var goal := ""  # the step that comes next
var goal_icon := "sailboat"
var hint := ""
var cover := 0.55  # black over all, 0 none
var dark_to := 0.0
var speed := 0.7
var big := ""  # large words over everything
var small := ""
var _held := 0.0
var _free := 0.0
var _says := []  # [text, icon, seconds]
var _gots := []  # [what, how many, seconds]
var _t := 0.0
var _board: Control
var _font: Font
var _bold: Font
var _icons := {}
var _pain := 0.0
var _last := 1.0
var seen := DisplayServer.get_name() != "headless"


func _init(game: Node3D) -> void:
	g = game
	layer = 5


func _ready() -> void:
	process_physics_priority = -5
	if not seen:
		return
	_font = load("res://lib/" + Lib._one("fonts/kanit-regular", "font").file)
	_bold = load("res://lib/" + Lib._one("fonts/lilitaone-regular", "font").file)
	_board = Control.new()
	_board.set_anchors_preset(Control.PRESET_FULL_RECT)
	_board.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_board.draw.connect(_draw_all)
	add_child(_board)


func say(text: String, icon := "info") -> void:
	if _says and _says[-1][0] == text and _says[-1][2] < 3.0:
		_says[-1][2] = minf(_says[-1][2], 0.4)
		return
	_says.append([text, icon, 0.0])
	if _says.size() > 2:
		_says.pop_front()


func got(what: String, n: int) -> void:
	for q in _gots:
		if q[0] == what:
			q[1] += n
			q[2] = 0.0
			return
	_gots.append([what, n, 0.0])


func clock_() -> float:
	return _t


func fade(to: float, how_fast := 1.6) -> void:
	dark_to = to
	speed = how_fast


# ---- menus ------------------------------------------------------------------------------------------------------------------
func open_craft() -> void:
	menu = "craft"
	_block(true)


func open_store(box: Node3D) -> void:
	menu = "store"
	chest = box
	at = 0
	_block(true)


func close() -> void:
	menu = ""
	_free = 0.22  # so that the press that closes it does not make the body jump or strike


func _block(on: bool) -> void:
	g.hero.pad.rest()
	g.hero.pad.human = not on


func _rows() -> int:
	return Pack.RECIPES.size() if menu == "craft" else Pack.GOODS.size()


func _physics_process(d: float) -> void:
	_t += d
	cover = move_toward(cover, dark_to, speed * d)
	for q in _says:
		q[2] += d
	for q in _gots:
		q[2] += d
	while _says and _says[0][2] >= 3.6:
		_says.pop_front()
	while _gots and _gots[0][2] >= 1.6:
		_gots.pop_front()
	if _free > 0.0:
		_free -= d
		if _free <= 0.0:
			_block(false)
	if menu == "":
		if Input.is_action_just_pressed("y") and _free <= 0.0 and g.hero.mode == "ground" and g.raft.state == "build" and not g.asleep and g.hero.hands.holds == null:
			open_craft()
		return
	if g.hero.mode in ["dead", "stun", "swim"] or g.raft.state != "build":
		close()
		return
	var y := Input.get_axis("forward", "back")
	if Input.is_action_pressed("d_down"):
		y = 1.0
	elif Input.is_action_pressed("d_up"):
		y = -1.0
	if absf(y) > 0.5:
		_held -= d
		if _held <= 0.0:
			at = posmod(at + int(signf(y)), _rows())
			_held = 0.3
	else:
		_held = 0.0
	if menu == "craft":
		if Input.is_action_just_pressed("a"):
			var id: String = Pack.RECIPES[at].id
			if g.pack.make(id):
				if id in ["fire", "bed"]:
					close()
		elif Input.is_action_just_pressed("b") or Input.is_action_just_pressed("y"):
			close()
	else:
		var k: String = Pack.GOODS[at]
		if Input.is_action_just_pressed("a"):  # put in, or take out when the bag has none
			if g.pack.has(k):
				g.pack.goods[k] -= 1
				chest.goods[k] = chest.goods.get(k, 0) + 1
				Yard.did("put down")
			elif chest.goods.get(k, 0) > 0:
				chest.goods[k] -= 1
				g.pack.goods[k] += 1
				Yard.did("take")
		elif Input.is_action_just_pressed("x"):
			if chest.goods.get(k, 0) > 0:
				chest.goods[k] -= 1
				g.pack.goods[k] += 1
				Yard.did("take")
		elif Input.is_action_just_pressed("b") or Input.is_action_just_pressed("y"):
			close()


## What to press to make this, for the teacher, and how many presses are left.
func steps_to(id: String) -> Array:
	var i := 0
	while Pack.RECIPES[i].id != id:
		i += 1
	var n := Pack.RECIPES.size()
	if menu != "craft":
		return ["y", 2 + mini(posmod(i - at, n), posmod(at - i, n))]
	if at == i:
		return ["a", 1]
	var down := posmod(i - at, n)
	return ["down", 1 + down] if down <= n - down else ["up", 1 + n - down]


# ---- drawing ------------------------------------------------------------------------------------------------------------------
func _process(d: float) -> void:
	if not seen:
		return
	if Yard.health < _last - 0.002:
		_pain = minf(1.0, _pain + 0.35 + 3.0 * (_last - Yard.health))
	_last = Yard.health
	_pain = maxf(0.0, _pain - 1.5 * d)
	if Yard.role != "stage" or Yard.tick == Yard.EVERY - 1:
		_board.queue_redraw()


func icon(name_: String, mid: Vector2, size: float, c := PAPER) -> void:
	if not _icons.has(name_):
		var e: Dictionary = Lib._one("icons/" + name_, "icon")
		_icons[name_] = load("res://lib/" + e.file) if e else null
	if _icons[name_]:
		var r := Rect2(mid - Vector2.ONE * size / 2, Vector2.ONE * size)
		_board.draw_texture_rect(_icons[name_], Rect2(r.position + Vector2(1.2, 1.6), r.size), false, Color(0, 0, 0, 0.55 * c.a))
		_board.draw_texture_rect(_icons[name_], r, false, c)


func text(o: Vector2, t: String, size: int, c := PAPER, bold := false, mid := false) -> float:
	var f := _bold if bold else _font
	var w := f.get_string_size(t, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x
	var p := o + Vector2(-w / 2 if mid else 0.0, f.get_ascent(size))
	_board.draw_string_outline(f, p, t, HORIZONTAL_ALIGNMENT_LEFT, -1, size, 5, Color(INK, 0.85 * c.a))
	_board.draw_string(f, p, t, HORIZONTAL_ALIGNMENT_LEFT, -1, size, c)
	return w


func wide(t: String, size: int, bold := false) -> float:
	return (_bold if bold else _font).get_string_size(t, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x


func card(r: Rect2, c := Color(INK, 0.72), edge := Color(PAPER, 0.25), round_ := 9) -> void:
	var b := StyleBoxFlat.new()
	b.bg_color = c
	b.border_color = edge
	b.set_border_width_all(2)
	b.set_corner_radius_all(round_)
	_board.draw_style_box(b, r)


func gauge(mid: Vector2, share: float, name_: String, c: Color) -> void:
	var low := share < 0.25
	var beat := 0.5 + 0.5 * sin(_t * 9.0)
	_board.draw_circle(mid, 21.0, Color(INK, 0.75))
	_board.draw_arc(mid, 18.5, 0, TAU, 40, Color(PAPER, 0.16), 5.0, true)
	if share > 0.005:
		_board.draw_arc(mid, 18.5, -PI / 2, -PI / 2 + TAU * share, 40, c.lerp(RED, beat) if low else c, 5.0, true)
	icon(name_, mid, 22.0 + (3.0 * beat if low else 0.0), c.lerp(Color.WHITE, 0.25) if not low else RED.lerp(Color.WHITE, beat * 0.5))


func _draw_all() -> void:
	var s := _board.size
	if g.hero == null:
		return
	if _pain > 0.0:
		for i in 7:
			_board.draw_rect(Rect2(Vector2(i * 6, i * 6), s - Vector2(i, i) * 12), Color(0.8, 0.08, 0.04, 0.5 * _pain * (1.0 - i / 7.0)), false, 7.0)
	if g.cold and _pain <= 0.0:
		for i in 6:
			_board.draw_rect(Rect2(Vector2(i * 6, i * 6), s - Vector2(i, i) * 12), Color(0.6, 0.85, 1.0, 0.28 * (1.0 - i / 6.0)), false, 7.0)
	_goal()
	_clock(Vector2(s.x - 42, 40))
	_raft(s)
	gauge(Vector2(30, s.y - 30), Yard.health, "heart", Color("ff7a68"))
	gauge(Vector2(78, s.y - 30), g.food, "chicken-leg", Color("ffb35a"))
	gauge(Vector2(126, s.y - 30), g.water, "water-drop", BLUE)
	gauge(Vector2(174, s.y - 30), g.warmth, "flame", Color("ff9148"))
	_bag(s)
	if menu == "" and hint and g.hero.mode != "dead":
		var w := wide(hint, 19)
		var y := s.y - 92
		card(Rect2(s.x / 2 - w / 2 - 28, y, w + 48, 32), Color(INK, 0.78), Color(PAPER, 0.2), 16)
		_board.draw_circle(Vector2(s.x / 2 - w / 2 - 10, y + 16), 12, GOLD)
		text(Vector2(s.x / 2 - w / 2 - 10, y + 3), "X", 18, INK, true, true)
		text(Vector2(s.x / 2 - w / 2 + 9, y + 3), hint, 19)
	var y := 88.0
	for q in _says:
		var k := clampf(q[2] * 6.0, 0.0, 1.0) * clampf((3.6 - q[2]) * 3.0, 0.0, 1.0)
		var w := wide(q[0], 20)
		var size := 20
		if w > s.x - 90:
			size = 17
			w = wide(q[0], 17)
		card(Rect2(s.x / 2 - w / 2 - 26, y, w + 44, 32), Color(INK, 0.66 * k), Color(GOLD, 0.45 * k), 8)
		icon(q[1], Vector2(s.x / 2 - w / 2 - 8, y + 16), 24, Color(GOLD, k))
		text(Vector2(s.x / 2 - w / 2 + 9, y + 3), q[0], size, Color(PAPER, k))
		y += 37
	y = s.y - 150
	for q in _gots:
		var k := clampf((1.6 - q[2]) * 3.0, 0.0, 1.0)
		icon(Pack.ICONS[q[0]], Vector2(s.x / 2 + 86, y - 22 * q[2]), 26, Color(Pack.TINTS[q[0]], k))
		text(Vector2(s.x / 2 + 102, y - 14 - 22 * q[2]), "+%d" % q[1], 22, Color(PAPER, k), true)
		y -= 30
	if menu == "craft":
		_craft(s)
	elif menu == "store":
		_store(s)
	if cover > 0.0:
		_board.draw_rect(Rect2(Vector2.ZERO, s), Color(0.02, 0.03, 0.05, cover))
	if big:
		text(Vector2(s.x / 2, s.y * 0.34), big, 46, GOLD, true, true)
		text(Vector2(s.x / 2, s.y * 0.34 + 56), small, 21, PAPER, false, true)


func _goal() -> void:
	var w := maxf(wide(goal, 20), wide("BUILD A RAFT, LEAVE THE ISLAND", 13)) + 58
	card(Rect2(10, 10, w, 52))
	icon(goal_icon, Vector2(33, 36), 32, GOLD)
	text(Vector2(55, 11), "BUILD A RAFT, LEAVE THE ISLAND", 13, DIM)
	text(Vector2(55, 29), goal, 20)


func _clock(mid: Vector2) -> void:
	var h: float = g.sky.hour
	_board.draw_circle(mid, 30, Color(INK, 0.75))
	_board.draw_arc(mid, 25, 0, PI, 24, Color("35508c"), 6.0, true)  # night below
	_board.draw_arc(mid, 25, PI, TAU, 24, Color("f2b84a"), 6.0, true)  # day above
	var a := PI + h * TAU
	var p := mid + Vector2(cos(a), sin(a)) * 25
	_board.draw_circle(p, 7.5, INK)
	_board.draw_circle(p, 5.5, Color("ffe08a") if not g.sky.night() else Color("cfe0ff"))
	icon("lightning-storm" if g.sky.storm > 0.2 else "moon" if g.sky.night() else "sun", mid - Vector2(0, 3), 22, BLUE if g.sky.storm > 0.2 or g.sky.night() else GOLD)
	text(mid + Vector2(0, 28), "Day %d" % g.sky.day, 15, PAPER, false, true)


func _raft(s: Vector2) -> void:
	var all: Array = g.raft.parts()
	var o := Vector2(s.x - 24, 108)
	card(Rect2(o.x - 20, o.y - 20, 38, 34 * all.size() + 8), Color(INK, 0.6), Color(PAPER, 0.18), 10)
	for i in all.size():
		var p := o + Vector2(-1, 34 * i)
		var ok: bool = all[i][1]
		icon(all[i][0], p, 25, GREEN if ok else Color(PAPER, 0.55))
		if ok:
			icon("check-mark", p + Vector2(9, 9), 15, Color.WHITE)
		elif all[i][2]:
			text(p + Vector2(-26 - wide(all[i][2], 15), -10), all[i][2], 15, PAPER)


func _bag(s: Vector2) -> void:
	var k: Object = g.pack
	var x := s.x - 24
	for t in ["axe", "spear", "torch", "flint", "pot", "skin"]:
		var on: bool = {"axe": k.axe, "spear": k.spear, "torch": k.torch > 0.0, "flint": k.flint, "pot": k.pot, "skin": k.skin >= 0}[t]
		if not on:
			continue
		var p := Vector2(x, s.y - 58)
		_board.draw_circle(p, 16, Color(INK, 0.72))
		if t == "torch":
			_board.draw_arc(p, 14, -PI / 2, -PI / 2 + TAU * clampf(k.torch / 150.0, 0, 1), 24, GOLD if k.burning else DIM, 3.0, true)
		elif t == "skin":
			_board.draw_arc(p, 14, -PI / 2, -PI / 2 + TAU * k.skin / 3.0, 24, BLUE, 3.0, true)
		icon(Pack.ICONS[t], p, 21, Pack.TINTS[t] if t != "torch" or k.burning else DIM)
		x -= 36
	x = s.x - 24
	for t in Pack.GOODS:
		var n: int = k.goods[t]
		if n < 1:
			continue
		var p := Vector2(x, s.y - 22)
		_board.draw_circle(p, 16, Color(INK, 0.72))
		icon(Pack.ICONS[t], p, 22, Pack.TINTS[t])
		text(p + Vector2(4, -4), str(n), 17, PAPER, true)
		x -= 38


func _craft(s: Vector2) -> void:
	var n := Pack.RECIPES.size()
	var r := Rect2(s.x / 2 - 205, 74, 410, 58 + 39 * n + 34)
	card(r, Color(INK, 0.9), Color(GOLD, 0.6), 12)
	text(Vector2(s.x / 2, r.position.y + 5), "MAKE", 25, GOLD, true, true)
	for i in n:
		var q: Dictionary = Pack.RECIPES[i]
		var y := r.position.y + 42 + 39 * i
		var can: bool = g.pack.can(q.id)
		var have: bool = q.id == "axe" and g.pack.axe or q.id == "spear" and g.pack.spear
		if i == at:
			card(Rect2(r.position.x + 8, y - 1, r.size.x - 16, 37), Color(GOLD, 0.26), GOLD, 8)
		icon(Pack.ICONS[q.id], Vector2(r.position.x + 32, y + 17), 29, Pack.TINTS[q.id] if can or have else Color(DIM, 0.6))
		text(Vector2(r.position.x + 56, y + 4), q.name, 20, PAPER if can else DIM)
		var x := r.end.x - 24
		if have:
			icon("check-mark", Vector2(x - 8, y + 17), 24, GREEN)
			continue
		var needs: Dictionary = g.pack.needs(q.id)
		for k in needs:
			var ok: bool = g.pack.goods[k] >= needs[k]
			var t := "%d/%d" % [g.pack.goods[k], needs[k]]
			x -= wide(t, 17)
			text(Vector2(x, y + 6), t, 17, GREEN if ok else RED)
			x -= 16
			icon(Pack.ICONS[k], Vector2(x, y + 18), 23, Pack.TINTS[k])
			x -= 20
	text(Vector2(s.x / 2, r.end.y - 31), Pack.RECIPES[at].say + "   A make   B close", 16, DIM, false, true)


func _store(s: Vector2) -> void:
	var n := Pack.GOODS.size()
	var r := Rect2(s.x / 2 - 170, 66, 340, 66 + 31 * n + 28)
	card(r, Color(INK, 0.9), Color(GOLD, 0.6), 12)
	text(Vector2(r.position.x + 20, r.position.y + 5), "CHEST", 23, GOLD, true)
	icon("knapsack", Vector2(r.end.x - 96, r.position.y + 24), 27, PAPER)
	icon("open-chest", Vector2(r.end.x - 38, r.position.y + 24), 27, GOLD)
	for i in n:
		var k: String = Pack.GOODS[i]
		var y := r.position.y + 44 + 31 * i
		if i == at:
			card(Rect2(r.position.x + 8, y - 1, r.size.x - 16, 30), Color(GOLD, 0.26), GOLD, 8)
		var bag: int = g.pack.goods[k]
		var box: int = chest.goods.get(k, 0) if is_instance_valid(chest) else 0
		icon(Pack.ICONS[k], Vector2(r.position.x + 30, y + 14), 23, Pack.TINTS[k] if bag + box > 0 else Color(DIM, 0.45))
		text(Vector2(r.position.x + 50, y + 1), Pack.NAMES[k].capitalize(), 18, PAPER if bag + box > 0 else Color(DIM, 0.6))
		text(Vector2(r.end.x - 96, y), str(bag), 19, PAPER if bag else Color(DIM, 0.5), true, true)
		text(Vector2(r.end.x - 38, y), str(box), 19, GOLD if box else Color(DIM, 0.5), true, true)
	text(Vector2(s.x / 2, r.end.y - 26), "A put in   X take out   B close", 16, DIM, false, true)
