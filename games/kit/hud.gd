extends CanvasLayer
## THE SCREEN over the game: health, bars, counters, keys, the goal, arrows, a map, messages, talks, menus, title, pause, the end, fades.
##
##   const Hud := preload("res://kit/hud.gd")
##   hud = Hud.new("fantasy", {"bag": ["coin", "gem"], "keys": true, "map": true})     # a style and what to show
##   add_child(hud)
##   hud.title("The Sunken Tower", "Bring the light back", "Press START")               # start screen, waits for start or a
##   hud.goal("Find 3 gems for the gate");  hud.mark(gate, "gate")                       # what to do, and an arrow to it (mark(null): none)
##   func wants(): if hud.waiting(): return [hud.want()]                                 # text or a menu is open: which button is wanted
##
## STYLES   hearts (a kind adventure)  bars (a grim sword game)  cartoon (big fat numbers)  modern (thin and white, shooters)  fantasy (glass balls,
##          parchment, gold)  pixel (8 bit)  robot (a machine's eyes)  paper (a drawn storybook). Hud.any(r) picks one by chance.
## SHOWN BY ITSELF   health (Yard.health), stamina and breath of the player's body (its wind and breath, only when not full), what the bag of
##          kit/items.gd holds (settings "bag" and "keys"), what the use button would do now ("hints": false switches that off), red edges when hurt.
## SETTINGS "hearts": 5 (how many)   "bag": ["coin", ["gem", 3]] (a counter, a counter "of 3")   "keys": true   "map": true (draws itself while one walks; true size with "map_metres": 14)
##          "compass": true   "pause": false (no pause menu)   "pause_menu": [["Back to the flag", func(): ...]]   "accent" "ink" "back" "blood": colors
##          "at": {"map": "tl"} moves a part to another corner: tl tc tr cl cr bl bc br; parts: health stamina breath magic bag keys hand timer score left goal map compass
##          "hide": ["keys"]   "font": words for Lib.font   "size": 1.0 bigger or smaller
## CALLS    count("coin", 12) or count("gem", 1, 3)   bar("magic", 0.6) (a name of your own works too; bar("magic", -1) takes it away)
##          hand("bomb", 3) or hand("")   time(95.0) (seconds shown; time(-1) none)   score(1200)   left(14, "alive")   lives(3)
##          boss("Old Grumble", 0.7) every time it changes, boss("") at its end   say("The gate is locked", "key")   pop("+100", point_in_the_world)
##          talk("Marta", ["page one", "page two"], func(): ...) pages wait for a   choose("Which way?", ["Left", "Right"], func(i): ...) stick and a; b gives -1
##          finish(true, "You did it!", "12 coins, 3 gems", func(): Yard.over(true)) the last screen, goes on by itself after 3 seconds or with a
##          through(func(): hero.put(there), "iris") closes the picture, calls, opens it again; kinds: fade iris wipe white
## While something waits the world stands still (get_tree().paused); this node goes on. waiting() -> bool. want(i): with a menu open, i is the line to choose.
## All that decides runs in physics time and is the same without pictures.

const Make := preload("res://kit/items_make.gd")
const STYLES := {
	"hearts": {"font": "fredoka", "weight": 700, "health": "hearts", "box": "round", "icons": "color", "ink": "fffdf2", "edge_ink": "2a2140", "outline": 5, "back": "231d3ce0", "edge": "f6d58a", "accent": "ffd84d", "blood": "f0394b", "bars": "round",
		"at": {"health": "tl", "breath": "tl", "stamina": "me", "magic": "tl", "goal": "tc", "bag": "bl", "keys": "bl", "hand": "tr", "timer": "tr", "score": "tr", "left": "tr", "lives": "tl", "map": "br", "compass": "tc"}, "round_map": true},
	"bars": {"font": "cinzel", "weight": 700, "health": "bar", "box": "dark", "icons": "plain", "ink": "fff6e0", "edge_ink": "120e0a", "outline": 5, "back": "0c0a09d8", "edge": "8a7448", "accent": "d8b25a", "blood": "9e1f1c", "bars": "trim",
		"at": {"health": "tl", "magic": "tl", "stamina": "tl", "breath": "tl", "goal": "tr", "bag": "br", "keys": "br", "hand": "bl", "timer": "tc", "score": "br", "left": "tr", "lives": "tl", "map": "tr", "compass": "tc"}, "round_map": false},
	"cartoon": {"font": "lilitaone", "health": "pie", "box": "bubble", "icons": "color", "ink": "ffffff", "edge_ink": "20347a", "outline": 9, "back": "fffdf5f4", "edge": "2b58c9", "accent": "ffcf1f", "blood": "ff3d3d", "bars": "round", "big": 1.3, "box_ink": "27305c",
		"at": {"health": "tc", "breath": "tc", "stamina": "me", "magic": "tc", "goal": "bl", "bag": "tr", "keys": "tr", "hand": "br", "timer": "tl", "score": "tl", "left": "tl", "lives": "tl", "map": "bl", "compass": "bc"}, "round_map": true},
	"modern": {"font": "oswald", "weight": 500, "health": "thin", "box": "glass", "icons": "plain", "ink": "ffffff", "edge_ink": "00000099", "outline": 2, "back": "0a0e1499", "edge": "ffffff30", "accent": "ffb629", "blood": "f04438", "bars": "thin", "caps": true,
		"at": {"health": "bl", "stamina": "bl", "breath": "bl", "magic": "bl", "goal": "cl", "bag": "br", "keys": "br", "hand": "br", "timer": "tc", "score": "tr", "left": "tr", "lives": "tr", "map": "tl", "compass": "tc"}, "round_map": false},
	"fantasy": {"font": "almendra", "scale": 1.12, "weight": 700, "health": "orb", "box": "parchment", "icons": "color", "ink": "fff0c8", "edge_ink": "2b1608", "outline": 4, "back": "ecd9aef5", "edge": "8c5a1e", "accent": "f0c14a", "blood": "c21f2c", "bars": "trim", "box_ink": "3c2410",
		"at": {"health": "bl", "magic": "br", "stamina": "bc", "breath": "bc", "goal": "tl", "bag": "bc", "keys": "tl", "hand": "bc", "timer": "tc", "score": "tl", "left": "tl", "lives": "tl", "map": "tr", "compass": "tc"}, "round_map": true},
	"pixel": {"font": "pressstart2p", "health": "cells", "box": "pixel", "icons": "pixel", "ink": "ffffff", "edge_ink": "000000", "outline": 4, "back": "1a2a8cf2", "edge": "ffffff", "accent": "ffe04a", "blood": "ff2f4e", "bars": "cells", "caps": true, "scale": 0.72, "line": 1.45,
		"at": {"health": "tl", "magic": "tl", "stamina": "tl", "breath": "tl", "goal": "bc", "bag": "tr", "keys": "tr", "hand": "tr", "timer": "tc", "score": "tc", "left": "tr", "lives": "tl", "map": "br", "compass": "tc"}, "round_map": false},
	"robot": {"font": "oxanium", "weight": 600, "health": "battery", "box": "bracket", "icons": "plain", "ink": "a8fff0", "edge_ink": "00201cb0", "outline": 3, "back": "021a1ab8", "edge": "3ff0d0", "accent": "ffd23f", "blood": "ff5a4a", "bars": "cells", "caps": true, "scale": 0.86, "frame": true,
		"at": {"health": "tl", "stamina": "tl", "breath": "tl", "magic": "tl", "goal": "bl", "bag": "tr", "keys": "tr", "hand": "br", "timer": "tr", "score": "tr", "left": "tr", "lives": "tl", "map": "br", "compass": "tc"}, "round_map": true},
	"paper": {"font": "patrickhand", "health": "hearts", "box": "paper", "icons": "color", "ink": "35281f", "edge_ink": "fff8e6", "outline": 7, "back": "fff8e6fa", "edge": "6b4c35", "accent": "e08a2c", "blood": "d9483b", "bars": "round", "box_ink": "35281f", "scale": 1.16,
		"at": {"health": "tl", "breath": "tl", "stamina": "tl", "magic": "tl", "goal": "bc", "bag": "tr", "keys": "tr", "hand": "br", "timer": "tc", "score": "tr", "left": "tr", "lives": "tl", "map": "bl", "compass": "tc"}, "round_map": false},
}
const ORDER := ["lives", "health", "magic", "stamina", "breath", "timer", "score", "left", "goal", "hand", "bag", "keys", "map"]
const TINTS := {"coin": "ffc928", "ring": "ffc928", "gem": "38c8f0", "star": "ffd53a", "heart": "f0394b", "bomb": "3a3e4c", "key": "f4c21f", "arrow": "c98f56", "potion": "e8446a", "stamina": "5fd35a", "magic": "4c7df0", "breath": "6fd8ff", "fuel": "f0932c", "shield": "58b7ff", "warmth": "f0932c"}

static var blind := DisplayServer.get_name() == "headless"

var style := "hearts"
var s := {}  # the style with the changes
var c := {}  # its colors
var counts := {}  # name -> [n, of]
var bars := {}
var in_hand := ["", 0]
var seconds := -1.0
var points := -1
var players := [-1, "left"]
var life := -1
var aim_text := ""
var target  # node or point of the arrow
var target_name := ""
var chief := ["", 1.0, 1.0]  # name, health, health as shown
var news := []  # messages: [text, icon, seconds shown]
var pops := []
var wait := {}  # what waits for a button: {"kind": title talk menu pause finish, ...}
var later := []  # things that wait behind it
var close := -1
var cover := {}  # a fade under way
var clock := 0.0
var steps := 0
var board: Control
var font: Font
var last := 1.0
var pain := 0.0
var ghost := 1.0  # the lost part of the bar runs after
var hint := ["", null]
var pushed := 0.0
var keeper: Node
# the map
var cells := {}
var queue := []
var here := Vector2i(99999, 0)
var chart: Image
var sheet_: ImageTexture
const CHART := 160
var middle := Vector2i.ZERO


func _init(kind := "hearts", changes := {}) -> void:
	style = kind if STYLES.has(kind) else "hearts"
	s = STYLES[style].duplicate(true)
	for k in changes:
		if k == "at":
			s.at.merge(changes.at, true)
		else:
			s[k] = changes[k]
	if Yard.feel.get("bare", false):
		s.map = false
		s.compass = false
	for k in ["ink", "edge_ink", "back", "edge", "accent", "blood", "box_ink"]:
		var v = s.get(k, s.ink)
		c[k] = v if v is Color else Color(v)
	layer = 20
	process_mode = PROCESS_MODE_ALWAYS
	add_to_group("hud")


## One of the styles by chance, with small changes of its own, so that two games do not look the same.
static func any(r: RandomNumberGenerator, changes := {}) -> CanvasLayer:
	var names := STYLES.keys()
	var k: String = names[r.randi() % names.size()]
	var more := {"accent": Color(STYLES[k].accent).lerp(Color.from_hsv(r.randf(), 0.7, 1.0), 0.3), "size": r.randf_range(0.95, 1.12)}
	return load("res://kit/hud.gd").new(k, more.merged(changes, true))


func _ready() -> void:
	board = Control.new()
	board.set_anchors_preset(Control.PRESET_FULL_RECT)
	board.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(board)
	if not blind:
		if Lib.has_method("font"):
			font = Lib.font(s.font, null)
		if font == null:
			font = ThemeDB.fallback_font
		if s.has("weight"):  # the thick cut of a font that has several
			var f := FontVariation.new()
			f.base_font = font
			f.variation_opentype = {TextServerManager.get_primary_interface().name_to_tag("wght"): s.weight}
			font = f
		board.texture_filter = CanvasItem.TEXTURE_FILTER_NEAREST if style == "pixel" else CanvasItem.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
		board.draw.connect(_draw_all)


func _exit_tree() -> void:
	if wait:
		get_tree().paused = false


# ---- what a game calls -------------------------------------------------------------------------------------------------
func count(name_: String, n: int, of := 0) -> void:
	counts[name_] = [n, of]


func bar(name_: String, share: float) -> void:
	if share < 0.0:
		bars.erase(name_)
	else:
		bars[name_] = clampf(share, 0.0, 1.0)


func hand(name_: String, n := 1) -> void:
	in_hand = [name_, n]


func time(t: float) -> void:
	seconds = t


func score(n: int) -> void:
	points = n


func left(n: int, word := "left") -> void:
	players = [n, word]


func lives(n: int) -> void:
	life = n


func goal(text: String) -> void:
	if text != aim_text:
		aim_text = text
		pushed = clock


func mark(where = null, name_ := "") -> void:
	target = null if Yard.feel.get("bare", false) else where
	target_name = name_


func boss(name_: String, share := 1.0) -> void:
	if name_ != chief[0]:
		chief = [name_, share, share]
	chief[1] = share


func say(text: String, icon := "") -> void:
	if news and news[-1][0] == text:
		news[-1][2] = minf(news[-1][2], 0.3)
		return
	news.append([text, icon, 0.0])
	if news.size() > 3:
		news.pop_front()


func pop(text: String, at: Vector3, color := Color.WHITE) -> void:
	if not blind:
		pops.append([text, at, 0.0, color])


## Pages of text; a goes on. then is called after the last one.
func talk(name_: String, pages, then := Callable()) -> void:
	_ask({"kind": "talk", "name": name_, "pages": pages if pages is Array else [str(pages)], "at": 0, "then": then})


## Lines to choose from: "text" or [text, small text at the right, icon]. then(i) gets the line, -1 when b was pressed.
func choose(question: String, lines: Array, then: Callable, money := "") -> void:
	_ask({"kind": "menu", "name": question, "lines": lines.map(func(l): return l if l is Array else [l, "", ""]), "at": 0, "then": then, "money": money})


func title(name_: String, under := "", press := "Press START", then := Callable()) -> void:
	_ask({"kind": "title", "name": name_, "under": under, "press": press, "then": then})


func finish(won: bool, name_ := "", under := "", then := Callable()) -> void:
	_ask({"kind": "finish", "won": won, "name": name_ if name_ else ("You did it!" if won else "Game over"), "under": under, "then": then})


func pause() -> void:
	var l := [["Go on", "", ""]]
	for q in s.get("pause_menu", []):
		l.append([q[0], "", ""])
	_ask({"kind": "pause", "name": "Pause", "lines": l, "at": 0, "then": func(i): if i > 0: s.pause_menu[i - 1][1].call()})


## Closes the picture, calls, opens it again. The world goes on meanwhile.
func through(then: Callable, kind := "fade", secs := 0.4) -> void:
	cover = {"kind": kind, "t": 0.0, "secs": secs, "then": then, "called": false}


## Something waits for a button.
func waiting() -> bool:
	return not wait.is_empty()


## The entry for wants() while something waits. choice: the line of a menu one is after.
func want(choice := 0) -> Dictionary:
	if wait.is_empty():
		return {}
	var w := {"what": "%s: %s" % [wait.kind, wait.name], "verb": "read", "at": Yard.me, "press": "a"}
	match wait.kind:
		"talk":
			var l: int = wait.pages.size() - wait.at
			w.far = func(): return 2.0 * l + (0.0 if _typed() else 1.0)
		"menu", "pause":
			w.verb = "choose"
			var i := clampi(choice, 0, wait.lines.size() - 1)
			var off: int = absi(wait.at - i) + 1
			w.press = "a" if wait.at == i else "down" if wait.at < i else "up"
			w.far = func(): return 2.0 * off
		"title":
			w.press = "start"
	return w


# ---- the machine ---------------------------------------------------------------------------------------------------------
func _ask(what: Dictionary) -> void:
	what.t = 0.0
	what.held = 0.0
	if wait:
		later.append(what)
		return
	wait = what
	close = -1
	get_tree().paused = true


func _typed() -> bool:
	return wait.t * 48.0 >= str(wait.pages[wait.at]).length()


func _done(answer = null) -> void:
	wait.answer = answer
	close = 3  # a few steps, so that the same press does not make the body jump


func _physics_process(d: float) -> void:
	clock += d
	steps += 1
	if cover:
		cover.t += d
		if not cover.called and cover.t >= cover.secs:
			cover.called = true
			cover.then.call()
		if cover.t >= 2.0 * cover.secs + 0.1:
			cover = {}
	for n in news:
		n[2] += d
	news = news.filter(func(n): return n[2] < 2.6)
	if wait:
		_answer(d)
	elif s.get("pause", true) and Input.is_action_just_pressed("start") and clock > 0.5:
		pause()
	if steps % 6 == 0 and not blind:
		_look()
	if not blind and s.get("map", false):
		_explore()


func _answer(d: float) -> void:
	if close >= 0:
		close -= 1
		if close < 0:
			var w := wait
			wait = {}
			get_tree().paused = false
			if w.kind in ["menu", "pause"]:
				w.then.call(w.answer)
			elif w.then.is_valid():
				w.then.call()
			if later and wait.is_empty():
				var n: Dictionary = later.pop_front()
				_ask(n)
		return
	wait.t += d
	if wait.t < 0.2:
		return
	var a := Input.is_action_just_pressed("a") or Input.is_action_just_pressed("start")
	match wait.kind:
		"talk":
			if a or Input.is_action_just_pressed("x") or Input.is_action_just_pressed("b"):
				if not _typed():
					wait.t = 1000.0
				elif wait.at < wait.pages.size() - 1:
					wait.at += 1
					wait.t = 0.0
				else:
					_done()
		"title":
			if a:
				_done()
		"finish":
			if a and wait.t > 0.8 or wait.t > 3.0:
				_done()
		"menu", "pause":
			var n: int = wait.lines.size()
			var y := Input.get_axis("forward", "back")
			if Input.is_action_pressed("d_down"):
				y = 1.0
			elif Input.is_action_pressed("d_up"):
				y = -1.0
			if absf(y) > 0.5:
				if wait.held <= 0.0:
					wait.at = posmod(wait.at + int(signf(y)), n)
					wait.held = 0.28
				wait.held -= d
			else:
				wait.held = 0.0
			if Input.is_action_just_pressed("b") or wait.kind == "pause" and Input.is_action_just_pressed("start"):
				_done(-1 if wait.kind == "menu" else 0)
			elif Input.is_action_just_pressed("a"):
				_done(wait.at)


# ---- what is only seen ------------------------------------------------------------------------------------------------------
func _look() -> void:  # ten times a second: what would the use button do?
	if not is_instance_valid(keeper):
		keeper = get_tree().get_first_node_in_group("items_keeper")
	hint = ["", null]
	if not s.get("hints", true) or wait or not is_instance_valid(Yard.me):
		return
	var h = Yard.me.get("hands")
	if h is Object and h.get("sees") and h.sees.get("node") is Node3D and is_instance_valid(h.sees.node):  # two hands in first person: what they reach for
		var m: Node3D = h.sees.node
		hint = [m.hint() if m.has_method("hint") else {"carry": "Take it", "use": "Use", "place": "Put it here"}.get(h.sees.get("kind", ""), "Use"), m]
		return
	if h is Object and h.get("holds") or Yard.me.get("holds"):
		return
	var n: Node3D = load("res://kit/items.gd").nearest(Yard.me)
	if n:
		hint = [n.hint() if n.has_method("hint") else "Pick up" if n.is_in_group("carry") else "Use", n]


func _process(d: float) -> void:
	if blind:
		return
	var h := Yard.health
	if h < last - 0.001:
		pain = minf(1.0, pain + 0.5 + 2.0 * (last - h))
	last = h
	pain = maxf(0.0, pain - 1.6 * d)
	ghost = h if h > ghost else move_toward(ghost, h, 0.35 * d)
	chief[2] = move_toward(chief[2], chief[1], 0.4 * d)
	for p in pops:
		p[2] += d
	pops = pops.filter(func(p): return p[2] < 1.0)
	if Yard.role != "stage" or Yard.tick == Yard.EVERY - 1:  # once for each picture
		board.queue_redraw()


## The places one has been to, felt out from where the body stands: floor that can be reached, walls that stop it.
func _explore() -> void:
	if not is_instance_valid(Yard.me) or not Yard.me.is_inside_tree():
		return
	var p := Yard.me.global_position
	var k := Vector2i(floori(p.x), floori(p.z))
	if chart == null:
		chart = Image.create(CHART, CHART, false, Image.FORMAT_RGBA8)
		middle = k
		sheet_ = ImageTexture.create_from_image(chart)
	if k != here:
		here = k
		cells[k] = p.y
		_dot(k, 1)
		queue = [k]
	var r: float = s.get("map_metres", 14.0) * 0.8
	var space := Yard.me.get_world_3d().direct_space_state
	var seen := 0
	while queue and seen < 60:
		var q: Vector2i = queue.pop_front()
		var y: float = cells[q]
		for go in [Vector2i(1, 0), Vector2i(-1, 0), Vector2i(0, 1), Vector2i(0, -1)]:
			var n: Vector2i = q + go
			if Vector2(n - k).length() > r or cells.has(n) and (cells[n] is String or cells.get("t%s" % n, 0) == steps / 240):
				continue
			seen += 1
			var a := Vector3(q.x + 0.5, y + 0.9, q.y + 0.5)
			var b := Vector3(n.x + 0.5, y + 0.9, n.y + 0.5)
			var w := PhysicsRayQueryParameters3D.create(a, b, 1)
			if space.intersect_ray(w):
				if not cells.has(n):
					_dot(n, 2)
				continue
			var f := space.intersect_ray(PhysicsRayQueryParameters3D.create(b, b - Vector3(0, 2.6, 0), 1))
			if f and f.normal.y > 0.6:
				var new := not cells.has(n)
				cells[n] = f.position.y
				if new:
					_dot(n, 1)
					queue.append(n)
				elif not cells.has("t%s" % n):
					cells["t%s" % n] = steps / 240
					queue.append(n)
	if steps % 6 == 0:
		sheet_.update(chart)


func _dot(k: Vector2i, what: int) -> void:
	var q := k - middle + Vector2i(CHART / 2, CHART / 2)
	if q.x >= 0 and q.y >= 0 and q.x < CHART and q.y < CHART:
		if what == 2 and chart.get_pixelv(q).a > 0.0:
			return
		chart.set_pixelv(q, Color(c.ink if style != "paper" else Color("cbb893"), 0.62) if what == 1 else Color(c.edge.darkened(0.15), 1.0))


# ---- drawing ------------------------------------------------------------------------------------------------------------------
var k_ := 1.0
var wide := 640.0
var high := 480.0


func _f(size: float) -> int:
	return maxi(8, roundi(size * k_ * s.get("scale", 1.0) * s.get("size", 1.0)))


func _size(text: String, size: float) -> Vector2:
	return font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, _f(size)) * Vector2(1, s.get("line", 1.0))


## Text whose top left corner is o. ink, edge: colors.
func _text(o: Vector2, text: String, size: float, ink = null, edge = null, width := -1) -> Vector2:
	var f := _f(size)
	var base := o + Vector2(0, font.get_ascent(f))
	var out: int = roundi((width if width >= 0 else s.outline) * k_ * clampf(size / 26.0, 0.7, 2.2))
	if out > 0:
		if style in ["cartoon", "hearts"]:
			board.draw_string_outline(font, base + Vector2(0, 2.5 * k_), text, HORIZONTAL_ALIGNMENT_LEFT, -1, f, out, edge if edge else c.edge_ink)
		board.draw_string_outline(font, base, text, HORIZONTAL_ALIGNMENT_LEFT, -1, f, out, edge if edge else c.edge_ink)
	board.draw_string(font, base, text, HORIZONTAL_ALIGNMENT_LEFT, -1, f, ink if ink else c.ink)
	return font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, f)


func _caps(t: String) -> String:
	return t.to_upper() if s.get("caps", false) else t


func _lines(text: String, size: float, most: float) -> PackedStringArray:  # broken into lines no wider than most
	var out := PackedStringArray()
	for para in text.split("\n"):
		var l := ""
		for w in para.split(" "):
			var t := w if l == "" else l + " " + w
			if _size(t, size).x > most and l != "":
				out.append(l)
				l = w
			else:
				l = t
		out.append(l)
	return out


func _poly(o: PackedVector2Array, at: Vector2, size: float, col: Color, edge := Color.TRANSPARENT, line := 0.0) -> void:
	var p := PackedVector2Array()
	for v in o:
		p.append(at + Vector2(v.x, -v.y) * size)
	if line > 0.0:
		var q := p.duplicate()
		q.append(p[0])
		q.append(p[1])
		board.draw_polyline(q, edge, line * 2.0, true)
	board.draw_colored_polygon(p, col)


func _round(r: Rect2, fill: Color, edge := Color.TRANSPARENT, line := 0.0, corner := 8.0, shade := 0.0) -> void:
	var b := StyleBoxFlat.new()
	b.bg_color = fill
	b.border_color = edge
	b.set_border_width_all(roundi(line * k_))
	b.set_corner_radius_all(roundi(corner * k_))
	b.anti_aliasing_size = 0.7
	if shade > 0.0:
		b.shadow_color = Color(0, 0, 0, 0.4)
		b.shadow_size = roundi(shade * k_)
	board.draw_style_box(b, r)


## The box behind text, in the manner of the style.
func _box(r: Rect2) -> void:
	var k := k_
	match s.box:
		"round":
			_round(r, c.back, c.edge, 3, 14, 5)
			_round(r.grow(-6 * k), Color.TRANSPARENT, Color(c.edge, 0.35), 1.2, 9)
		"dark":
			board.draw_rect(r, c.back)
			for y in [r.position.y, r.end.y]:
				board.draw_line(Vector2(r.position.x, y), Vector2(r.end.x, y), c.edge, 1.6 * k)
				board.draw_line(Vector2(r.position.x + 10 * k, y + (4 if y == r.position.y else -4) * k), Vector2(r.end.x - 10 * k, y + (4 if y == r.position.y else -4) * k), Color(c.edge, 0.4), 1.0 * k)
				_poly(Make.shape("diamond", 1.0), Vector2(r.get_center().x, y), 6 * k, c.edge)
		"bubble":
			_round(r, c.back, c.edge, 5, 22, 6)
		"glass":
			board.draw_rect(r, c.back)
			board.draw_rect(Rect2(r.position, Vector2(4 * k, r.size.y)), c.accent)
		"parchment":
			var p := PackedVector2Array()
			var n := 14
			for i in n:
				p.append(Vector2(lerpf(r.position.x, r.end.x, float(i) / n), r.position.y + 2.5 * k * sin(i * 2.7)))
			for i in 6:
				p.append(Vector2(r.end.x + 2.5 * k * sin(i * 3.1), lerpf(r.position.y, r.end.y, i / 6.0)))
			for i in n:
				p.append(Vector2(lerpf(r.end.x, r.position.x, float(i) / n), r.end.y + 2.5 * k * sin(i * 2.3)))
			for i in 6:
				p.append(Vector2(r.position.x + 2.5 * k * sin(i * 2.1), lerpf(r.end.y, r.position.y, i / 6.0)))
			var q := PackedVector2Array()
			for v in p:
				q.append(v + Vector2(3, 5) * k)
			board.draw_colored_polygon(q, Color(0, 0, 0, 0.35))
			board.draw_colored_polygon(p, c.back)
			p.append(p[0])
			board.draw_polyline(p, c.edge, 3.0 * k, true)
			_round(r.grow(-7 * k), Color.TRANSPARENT, Color(c.edge, 0.45), 1.2, 3)
			for a in [r.position, Vector2(r.end.x, r.position.y), r.end, Vector2(r.position.x, r.end.y)]:
				board.draw_circle(a, 6.0 * k, c.edge)
				board.draw_circle(a, 3.6 * k, c.accent)
		"pixel":
			var u := 3.0 * k
			board.draw_rect(r.grow(u), Color.BLACK)
			board.draw_rect(r, c.edge)
			board.draw_rect(r.grow(-u), c.back)
			for a in [r.position, Vector2(r.end.x - u, r.position.y), r.end - Vector2(u, u), Vector2(r.position.x, r.end.y - u)]:
				board.draw_rect(Rect2(a, Vector2(u, u)), Color.BLACK)
		"bracket":
			board.draw_rect(r, c.back)
			for y in range(int(r.position.y), int(r.end.y), 4):
				board.draw_line(Vector2(r.position.x, y), Vector2(r.end.x, y), Color(c.edge, 0.06), 1.0)
			_bracket(r, 12 * k, c.edge)
		"paper":
			var t := Transform2D(0.008, Vector2.ZERO)
			board.draw_set_transform_matrix(Transform2D(0, r.get_center()) * t * Transform2D(0, -r.get_center()))
			board.draw_rect(Rect2(r.position + Vector2(4, 6) * k, r.size), Color(0.2, 0.12, 0.05, 0.35))
			board.draw_rect(r, c.back)
			for i in 3:  # drawn with a pencil, more than once
				var j := Vector2(1.6 * sin(i * 5.1), 1.6 * cos(i * 3.7)) * k
				board.draw_rect(Rect2(r.position + Vector2(5, 5) * k + j, r.size - Vector2(10, 10) * k), Color(c.edge, 0.75), false, 1.5 * k)
			board.draw_set_transform_matrix(Transform2D.IDENTITY)
			for x in [r.position.x + 26 * k, r.end.x - 26 * k]:
				board.draw_set_transform(Vector2(x, r.position.y), 0.25 if x < r.get_center().x else -0.2)
				board.draw_rect(Rect2(-18 * k, -8 * k, 36 * k, 15 * k), Color(0.95, 0.8, 0.45, 0.75))
			board.draw_set_transform_matrix(Transform2D.IDENTITY)


func _bracket(r: Rect2, l: float, col: Color, w := 2.0) -> void:
	for q in [[r.position, 1, 1], [Vector2(r.end.x, r.position.y), -1, 1], [r.end, -1, -1], [Vector2(r.position.x, r.end.y), 1, -1]]:
		board.draw_line(q[0], q[0] + Vector2(l * q[1], 0), col, w * k_)
		board.draw_line(q[0], q[0] + Vector2(0, l * q[2]), col, w * k_)


const DOTS := {  # small pictures for the pixel style: . nothing, o edge, a color, b light, c dark
	"heart": [".oo.oo.", "oaaoaao", "obaaaao", "oaaaaao", ".oaaao.", "..oao..", "...o..."],
	"coin": ["..ooo..", ".oaaao.", "oabbaao", "oabaaao", "oaaacao", ".oaaao.", "..ooo.."],
	"gem": ["..ooo..", ".obbao.", "obbaaao", "oaaaaco", ".oaaco.", "..oao..", "...o..."],
	"star": ["...o...", "..oao..", "ooabaoo", "oaaaaao", ".oaaao.", "oaaoaao", "oo...oo"],
	"key": [".ooo...", "oaaao..", "oaoaoo.", "oaaaaao", ".oooaao", "....oao", ".....o."],
	"bomb": ["....oo.", "...oboo", ".ooco..", "oaaaao.", "obaaaao", "oaaaaao", ".oaaao.", "..ooo.."],
	"potion": ["..ooo..", "..obo..", "..oao..", ".oaaao.", "oabaaao", "oaaaaco", ".ooooo."],
	"arrow": ["....ooo", "...oaao", "..oaaao", ".oaoaoo", "oao.o..", "oo.....", "......."],
	"life": ["..ooo..", ".oaaao.", "oabobao", "oaaaaao", ".oaaao.", "..ooo..", "......."],
}


## A small picture in the middle of at: heart coin star gem key bomb potion arrow and whatever Lib.icon knows.
func _icon(name_: String, at: Vector2, size: float, col = null) -> void:
	var last_: String = name_.get_slice(" ", name_.get_slice_count(" ") - 1)
	var first: String = name_.get_slice(" ", 0)
	var tint: Color = col if col else Make.COLORS.get(first, Color(TINTS.get(last_, "e9e4d8")))
	if s.icons == "plain" and col == null:
		tint = tint.lerp(c.ink, 0.45) if last_ != "heart" else c.blood
	var h := size * 0.5
	var line := maxf(1.0, size * 0.09)
	var edge: Color = c.edge_ink if style != "paper" else c.edge
	if s.icons == "pixel" and DOTS.has(last_):
		var rows: Array = DOTS[last_]
		var u := maxf(1.0, roundf(size / 7.5))
		var o := (at - Vector2(3.5, rows.size() / 2.0) * u).round()
		for y in rows.size():
			for x in 7:
				var q: String = rows[y][x]
				if q != ".":
					board.draw_rect(Rect2(o + Vector2(x, y) * u, Vector2(u, u)), {"o": Color.BLACK, "a": tint, "b": tint.lightened(0.65), "c": tint.darkened(0.35)}[q])
		return
	match last_:
		"heart":
			_poly(Make.heart(1.0), at, h * 1.02, tint, edge, line)
			if s.icons == "color":
				board.draw_circle(at + Vector2(-0.4, -0.35) * h, h * 0.17, Color(1, 1, 1, 0.85))
		"star":
			_poly(Make.star(1.0, 0.5), at + Vector2(0, h * 0.06), h * 1.12, tint, edge, line)
			if s.icons == "color":
				_poly(Make.star(1.0, 0.5), at + Vector2(0, h * 0.04), h * 0.62, tint.lightened(0.45))
		"coin", "ring":
			board.draw_circle(at, h * 0.92 + line, edge)
			board.draw_circle(at, h * 0.92, tint)
			board.draw_circle(at, h * 0.68, tint.darkened(0.2))
			board.draw_circle(at, h * 0.6, tint.lightened(0.12))
			_poly(Make.star(1.0, 0.5), at, h * 0.42, tint.lightened(0.6))
		"gem", "crystal", "diamond", "ruby", "emerald":
			_poly(PackedVector2Array([Vector2(0.55, 0.8), Vector2(-0.55, 0.8), Vector2(-0.95, 0.25), Vector2(0, -0.95), Vector2(0.95, 0.25)]), at, h, tint, edge, line)
			_poly(PackedVector2Array([Vector2(0.55, 0.8), Vector2(-0.55, 0.8), Vector2(-0.4, 0.25), Vector2(0.4, 0.25)]), at, h, tint.lightened(0.5))
			_poly(PackedVector2Array([Vector2(-0.4, 0.25), Vector2(0, -0.95), Vector2(0.4, 0.25)]), at, h, tint.lightened(0.2))
		"key":
			for g in [line, 0.0]:
				var q: Color = edge if g > 0 else tint
				board.draw_arc(at + Vector2(0, -0.45 * h), 0.34 * h, 0, TAU, 20, q, 0.26 * h + 2 * g, true)
				board.draw_line(at + Vector2(0, -0.1 * h), at + Vector2(0, 0.95 * h + g), q, 0.24 * h + 2 * g)
				board.draw_line(at + Vector2(0, 0.45 * h), at + Vector2(0.42 * h + g, 0.45 * h), q, 0.2 * h + 2 * g)
				board.draw_line(at + Vector2(0, 0.82 * h), at + Vector2(0.36 * h + g, 0.82 * h), q, 0.2 * h + 2 * g)
		"bomb":
			board.draw_line(at + Vector2(0.25, -0.5) * h, at + Vector2(0.62, -0.95) * h, Color("e8d9b0"), 0.14 * h)
			board.draw_circle(at + Vector2(-0.05, 0.12) * h, 0.76 * h + line, edge if s.icons != "plain" else Color(c.ink, 0.9))
			board.draw_circle(at + Vector2(-0.05, 0.12) * h, 0.76 * h, tint)
			board.draw_circle(at + Vector2(-0.3, -0.12) * h, 0.16 * h, Color(1, 1, 1, 0.85))
			board.draw_circle(at + Vector2(0.66, -0.98) * h, 0.17 * h, Color(1, 0.65, 0.15))
		"potion":
			board.draw_circle(at + Vector2(0, 0.25) * h, 0.66 * h + line, edge)
			board.draw_rect(Rect2(at + Vector2(-0.24, -0.95) * h, Vector2(0.48, 0.75) * h), edge)
			board.draw_circle(at + Vector2(0, 0.25) * h, 0.66 * h, Color(0.86, 0.95, 1.0))
			board.draw_circle(at + Vector2(0, 0.3) * h, 0.52 * h, tint)
			board.draw_rect(Rect2(at + Vector2(-0.13, -0.88) * h, Vector2(0.26, 0.6) * h), Color(0.86, 0.95, 1.0))
			board.draw_circle(at + Vector2(-0.22, 0.12) * h, 0.12 * h, Color(1, 1, 1, 0.9))
		"stamina":
			_poly(PackedVector2Array([Vector2(0.25, 1.0), Vector2(-0.6, -0.1), Vector2(-0.05, -0.1), Vector2(-0.3, -1.0), Vector2(0.6, 0.2), Vector2(0.05, 0.2)]), at, h, tint, edge, line)
		"breath":
			var o := PackedVector2Array([Vector2(0, 1.0)])
			for i in 13:
				o.append(Vector2(0, -0.3) + Vector2.from_angle(PI * 0.86 + PI * 1.28 * i / 12) * 0.62)
			_poly(o, at, h, tint, edge, line)
		_:
			var t := _known(name_, last_)
			if t:
				if s.icons != "plain":
					for q in [Vector2(1, 0), Vector2(-1, 0), Vector2(0, 1), Vector2(0, -1)]:
						board.draw_texture_rect(t, Rect2(at - Vector2(h, h) + q * line, Vector2(size, size)), false, edge)
				board.draw_texture_rect(t, Rect2(at - Vector2(h, h), Vector2(size, size)), false, tint)
			else:
				_poly(Make.shape("diamond", 1.0), at, h * 0.7, tint, edge, line)


var _icons := {}


func _known(name_: String, last_: String) -> Texture2D:  # a picture of the library, null if it has none
	if not _icons.has(name_):
		_icons[name_] = null
		for w in [name_, last_]:
			var e: Array = Lib.find(w, "", "icon") if w and Lib.has_method("find") else []
			if e:
				_icons[name_] = Lib.icon(e[0].id)
				break
	return _icons[name_]


# ---- the parts: each answers how big it is and draws itself when told to -----------------------------------------------------------
func _part(name_: String, o: Vector2, draw: bool) -> Vector2:
	var k := k_
	var big: float = s.get("big", 1.0)
	match name_:
		"health":
			return _health(o, draw)
		"stamina", "breath", "magic":
			var v := _value(name_)
			if v < 0.0 or v >= 0.999 and name_ != "magic":
				return Vector2.ZERO
			if s.health == "orb" and name_ == "magic":
				return _orb(o, v, Color(TINTS.magic), draw)
			return _meter(o, name_, v, Color(TINTS[name_]), draw)
		"lives":
			if life < 0:
				return Vector2.ZERO
			return _counter(o, "life" if style == "pixel" else "heart", life, 0, draw, big)
		"timer":
			if seconds < 0.0:
				return Vector2.ZERO
			var t := "%d:%02d" % [int(seconds) / 60, int(seconds) % 60]
			var z := _size(t, 30 * big)
			if draw:
				_text(o, t, 30 * big, c.blood.lightened(0.25) if seconds < 10.0 and fmod(clock, 0.5) < 0.25 else null)
			return z
		"score":
			if points < 0:
				return Vector2.ZERO
			var t := ("%06d" if style in ["pixel", "cartoon"] else "%d") % points
			var z := _size(t, 26 * big)
			if draw:
				_text(o, t, 26 * big, c.accent)
			return z
		"left":
			if players[0] < 0:
				return Vector2.ZERO
			var t := _caps("%d %s" % players)
			var z := _size(t, 24)
			if draw:
				_text(o + Vector2(28 * k, 0), t, 24)
				var m := o + Vector2(11 * k, z.y * 0.5)
				board.draw_circle(m + Vector2(0, -5 * k), 5 * k, c.ink)
				board.draw_rect(Rect2(m + Vector2(-7, 1) * k, Vector2(14, 8) * k), c.ink)
			return z + Vector2(28 * k, 0)
		"hand":
			if in_hand[0] == "":
				return Vector2.ZERO
			var z := Vector2(58, 58) * k
			if draw:
				_slot(Rect2(o, z))
				_icon(in_hand[0], o + z / 2, 36 * k)
				if in_hand[1] != 1:
					var t := str(in_hand[1])
					_text(o + z - _size(t, 22) - Vector2(4, 0) * k, t, 22)
			return z
		"bag":
			var list := _bag()
			var z := Vector2.ZERO
			var row: bool = s.at.bag in ["bc", "tc"]
			for q in list:
				var y := _counter(o + (Vector2(z.x, 0) if row else Vector2(0, z.y)), q[0], q[1], q[2], false, big)
				if draw:
					var x: float = _bag_width - y.x if not row and s.at.bag in ["tr", "br"] else 0.0
					_counter(o + (Vector2(z.x, 0) if row else Vector2(x, z.y)), q[0], q[1], q[2], true, big)
				z = Vector2(z.x + y.x + 14 * k, maxf(z.y, y.y)) if row else Vector2(maxf(z.x, y.x), z.y + y.y + 2 * k)
			if not draw:
				_bag_width = z.x
			return z
		"keys":
			var l := []
			if s.get("keys", false) and is_instance_valid(keeper):
				for n in keeper.shown:
					if (n.ends_with("key") or n.ends_with("card")) and keeper.bag.get(n, 0) > 0:
						l.append(n)
			if draw:
				for i in l.size():
					_icon(l[i], o + Vector2(17 + 30 * i, 17) * k, 30 * k)
			return Vector2(30 * l.size() + 4, 34) * k if l else Vector2.ZERO
		"goal":
			if aim_text == "":
				return Vector2.ZERO
			return _aim(o, draw)
		"map":
			if not s.get("map", false) or sheet_ == null:
				return Vector2.ZERO
			var z := Vector2(1, 1) * 112 * k
			if draw:
				_map(Rect2(o, z))
			return z
	return Vector2.ZERO


var _bag_width := 0.0


func _bag() -> Array:
	var o := []
	for q in s.get("bag", []):
		var n: String = q[0] if q is Array else q
		if not counts.has(n):
			o.append([n, keeper.bag.get(n, 0) if is_instance_valid(keeper) else 0, q[1] if q is Array else 0])
	for n in counts:
		o.append([n, counts[n][0], counts[n][1]])
	return o


func _value(name_: String) -> float:
	if bars.has(name_):
		return bars[name_]
	if is_instance_valid(Yard.me):
		if name_ == "stamina" and Yard.me.get("wind") is float:
			return Yard.me.wind
		if name_ == "breath" and Yard.me.get("breath") is float:
			return Yard.me.breath
	return -1.0


func _slot(r: Rect2) -> void:
	match s.box:
		"pixel", "bracket", "paper", "parchment":
			_box(r)
		"glass", "dark":
			board.draw_rect(r, c.back)
			board.draw_rect(r, c.edge, false, 1.5 * k_)
		_:
			board.draw_circle(r.get_center(), r.size.x / 2, c.edge if s.box != "bubble" else c.accent)
			board.draw_circle(r.get_center(), r.size.x / 2 - 4 * k_, Color("2b2a4a") if s.box != "bubble" else Color("ffffff"))


func _counter(o: Vector2, name_: String, n: int, of: int, draw: bool, big: float) -> Vector2:
	var k := k_
	var t := ("x" if style in ["cartoon", "pixel"] else "") + (str(n) if of == 0 else "%d/%d" % [n, of])
	var size := 27.0 * big
	var z := _size(t, size)
	var i := 28.0 * big * k
	var all := Vector2(i + 8 * k + z.x, maxf(i, z.y))
	if draw:
		_icon(name_, o + Vector2(i / 2, all.y / 2), i)
		_text(o + Vector2(i + 8 * k, (all.y - z.y) / 2), t, size, c.accent if of > 0 and n >= of else null)
	return all


func _health(o: Vector2, draw: bool) -> Vector2:
	var k := k_
	var h := Yard.health
	var low := h < 0.3 and fmod(clock, 0.6) < 0.3
	match s.health:
		"hearts":
			var n: int = s.get("hearts", 5)
			var u := 29.0 * k
			var per := 10
			if draw:
				for i in n:
					var at := o + Vector2(u * (i % per + 0.5), u * (i / per + 0.5))
					var full := clampf(h * n - i, 0.0, 1.0)
					var b := u * 0.46 * (1.12 if low and full > 0 and h * n - i <= 1.0 else 1.0)
					_poly(Make.heart(1.0), at, b, Color(0.12, 0.08, 0.14, 0.85), c.edge_ink if style != "paper" else c.edge, 2.2 * k)
					if full >= 0.999:
						_poly(Make.heart(1.0), at, b * 0.92, c.blood)
					elif full > 0.02:
						var w := snappedf(full, 0.25) if full > 0.12 else 0.25
						for q in Geometry2D.intersect_polygons(Make.heart(1.0), PackedVector2Array([Vector2(-1.1, 1.1), Vector2(-1.1 + 2.2 * w, 1.1), Vector2(-1.1 + 2.2 * w, -1.1), Vector2(-1.1, -1.1)])):
							_poly(q, at, b * 0.92, c.blood)
					if full > 0.3:
						board.draw_circle(at + Vector2(-0.4, -0.35) * b, b * 0.16, Color(1, 1, 1, 0.85))
			return Vector2(u * mini(n, per), u * ceilf(float(n) / per))
		"pie":
			var r := 34.0 * k
			if draw:
				var m := o + Vector2(r, r)
				var col := Color("3fa9ff") if h > 0.7 else Color("55d64a") if h > 0.45 else Color("ffc928") if h > 0.25 else Color("ff3d3d")
				board.draw_circle(m + Vector2(0, 2.5 * k), r, c.edge_ink)
				board.draw_circle(m, r, c.edge_ink)
				board.draw_circle(m, r - 3.5 * k, Color("fff6d6"))
				board.draw_circle(m, r - 7 * k, Color("3b4470"))
				var parts := ceili(h * 8.0 - 0.02)
				for i in parts:
					var a := -PI / 2 + TAU * i / 8 + 0.045
					var p := PackedVector2Array([m])
					for j in 6:
						p.append(m + Vector2.from_angle(a + (TAU / 8 - 0.09) * j / 5) * (r - 8.5 * k))
					board.draw_colored_polygon(p, col.lightened(0.25) if low else col)
				_icon("heart", m, r * 0.72)
			return Vector2(2 * r, 2 * r + 3 * k)
		"orb":
			return _orb(o, h, c.blood, draw)
		"battery":
			var z := Vector2(170, 40) * k
			if draw:
				var t := "%s  %d%%" % [_caps(s.get("health_name", "Power")), roundi(h * 100)]
				_text(o, t, 20, c.blood if low else null)
				var y := o.y + 24 * k
				for i in 12:
					var on := i < ceili(h * 12.0 - 0.02)
					board.draw_rect(Rect2(o.x + i * 13.2 * k, y, 10.5 * k, 13 * k), (c.blood if h < 0.3 else c.edge) if on else Color(c.edge, 0.16))
				board.draw_rect(Rect2(o.x + 12 * 13.2 * k, y + 3 * k, 4 * k, 7 * k), c.edge)
			return z
		"cells":
			var n: int = s.get("cells", 10)
			var z := Vector2(26 + n * 11 + 6, 22) * k
			if draw:
				_icon("heart", o + Vector2(11, 11) * k, 22 * k, c.blood)
				var r := Rect2(o + Vector2(27, 2) * k, Vector2(n * 11 + 4, 18) * k)
				board.draw_rect(r.grow(2 * k), Color.BLACK)
				board.draw_rect(r, Color.WHITE, false, 2 * k)
				for i in n:
					if i < ceili(h * n - 0.02):
						board.draw_rect(Rect2(r.position + Vector2(4 + i * 11, 4) * k, Vector2(8, 10) * k), Color("ffe04a") if h > 0.6 else Color("ff9a2f") if h > 0.3 else c.blood)
						board.draw_rect(Rect2(r.position + Vector2(4 + i * 11, 4) * k, Vector2(8, 3) * k), Color(1, 1, 1, 0.6))
			return z
		"thin":
			var z := Vector2(190, 34) * k
			if draw:
				var t := str(roundi(h * 100))
				var w := 142 * k
				_text(o + Vector2(0, 0), t, 30, c.blood.lightened(0.3) if h < 0.3 else null)
				var y := o.y + 19 * k
				board.draw_rect(Rect2(o.x + 48 * k, y, w, 8 * k), Color(0, 0, 0, 0.5))
				board.draw_rect(Rect2(o.x + 48 * k, y, w * ghost, 8 * k), Color(1, 0.4, 0.3, 0.8))
				board.draw_rect(Rect2(o.x + 48 * k, y, w * h, 8 * k), c.ink if h > 0.3 else c.blood)
				if bars.has("shield"):
					for i in 4:
						board.draw_rect(Rect2(o.x + 48 * k + i * w / 4, y - 8 * k, w / 4 - 3 * k, 5 * k), Color(0, 0, 0, 0.45))
						board.draw_rect(Rect2(o.x + 48 * k + i * w / 4, y - 8 * k, (w / 4 - 3 * k) * clampf(bars.shield * 4 - i, 0, 1), 5 * k), Color(TINTS.shield))
			return z
	var z := Vector2(210, 17) * k  # a long bar
	if draw:
		_bar(Rect2(o, z), h, c.blood, ghost)
	return z


func _bar(r: Rect2, v: float, col: Color, was := 0.0) -> void:
	var k := k_
	match s.bars:
		"trim":
			board.draw_rect(r.grow(2 * k), Color(0.05, 0.04, 0.03, 0.9))
			board.draw_rect(Rect2(r.position, Vector2(r.size.x * was, r.size.y)), Color("d9a441"))
			board.draw_rect(Rect2(r.position, Vector2(r.size.x * v, r.size.y)), col)
			board.draw_rect(Rect2(r.position, Vector2(r.size.x * v, r.size.y * 0.4)), Color(1, 1, 1, 0.2))
			board.draw_rect(r.grow(2 * k), c.edge, false, 1.6 * k)
			for x in [r.position.x - 2 * k, r.end.x + 2 * k]:
				_poly(Make.shape("diamond", 1.0), Vector2(x, r.get_center().y), r.size.y * 0.75, c.edge)
		"cells":
			var n := maxi(6, int(r.size.x / (11 * k)))
			var w := r.size.x / n
			for i in n:
				board.draw_rect(Rect2(r.position + Vector2(i * w, 0), Vector2(w - 2.5 * k, r.size.y)), col if i < ceili(v * n - 0.02) else Color(0, 0, 0, 0.55))
		"thin":
			board.draw_rect(r, Color(0, 0, 0, 0.5))
			board.draw_rect(Rect2(r.position, Vector2(r.size.x * maxf(v, was), r.size.y)), Color(1, 1, 1, 0.45))
			board.draw_rect(Rect2(r.position, Vector2(r.size.x * v, r.size.y)), col)
		_:
			_round(r.grow(3 * k), c.edge_ink if style != "paper" else c.edge, Color.TRANSPARENT, 0, 20)
			_round(r, Color(0, 0, 0, 0.45), Color.TRANSPARENT, 0, 20)
			if v > 0.03:
				_round(Rect2(r.position, Vector2(maxf(r.size.y, r.size.x * v), r.size.y)), col, Color.TRANSPARENT, 0, 20)
				_round(Rect2(r.position + Vector2(r.size.y * 0.4, r.size.y * 0.16), Vector2(maxf(1.0, r.size.x * v - r.size.y * 0.8), r.size.y * 0.24)), Color(1, 1, 1, 0.4), Color.TRANSPARENT, 0, 20)


func _meter(o: Vector2, name_: String, v: float, col: Color, draw: bool) -> Vector2:
	var k := k_
	var z := Vector2(150, 12) * k
	var x := 24 * k if s.health != "bar" else 0.0
	if draw:
		if x > 0.0:
			_icon({"magic": "star"}.get(name_, name_), o + Vector2(10 * k, z.y / 2 + 3 * k), 20 * k, col)
		_bar(Rect2(o + Vector2(x, 3 * k), z), v, col)
	return z + Vector2(x, 6 * k)


func _orb(o: Vector2, v: float, col: Color, draw: bool) -> Vector2:
	var k := k_
	var r := 40.0 * k
	if draw:
		var m := o + Vector2(r, r)
		board.draw_circle(m, r, Color("2b1608"))
		board.draw_circle(m, r - 2 * k, c.accent)
		board.draw_circle(m, r - 5 * k, Color("4a2c10"))
		var i := r - 7 * k
		board.draw_circle(m, i, Color(0.07, 0.05, 0.07))
		var y := lerpf(i, -i, v)
		var p := PackedVector2Array()
		var a := asin(clampf(y / i, -1, 1))
		for j in 25:
			var q := lerpf(a, PI - a, j / 24.0)
			p.append(m + Vector2(cos(q), sin(q)) * i)
		if v > 0.02:
			for j in range(1, 8):
				var x := lerpf(cos(PI - a), cos(a), j / 8.0) * i
				p.append(m + Vector2(x, y + 2.0 * k * sin(x * 0.12 / k + clock * 3.0) * (1.0 if v < 0.98 else 0.0)))
			board.draw_colored_polygon(p, col)
			board.draw_circle(m + Vector2(-0.1, 0.35) * i, i * 0.42, Color(col.lightened(0.25), 0.45))
		board.draw_arc(m, i * 0.78, PI * 1.1, PI * 1.45, 12, Color(1, 1, 1, 0.6), 4 * k, true)
		for j in 4:
			_poly(Make.shape("diamond", 1.0), m + Vector2.from_angle(PI / 2 * j + PI / 4) * (r - 3 * k), 6 * k, c.accent, Color("2b1608"), 1.0 * k)
	return Vector2(2 * r, 2 * r)


func _aim(o: Vector2, draw: bool) -> Vector2:
	var k := k_
	var size := 21.0
	var most: float = {"tc": 300.0, "bc": 360.0}.get(s.at.goal, 210.0 if s.health != "orb" else 160.0) * k
	var l := _lines(_caps(aim_text), size, most)
	var z := Vector2.ZERO
	for t in l:
		var q := _size(t, size)
		z = Vector2(maxf(z.x, q.x), z.y + q.y)
	var boxed: bool = s.box in ["glass", "parchment", "bubble", "bracket", "paper", "pixel"]
	var pad := Vector2(12, 7) * k if boxed else Vector2(22, 0) * k
	if draw:
		var fresh := clampf(1.0 - (clock - pushed) / 1.2, 0.0, 1.0)  # it shines when it is new
		if boxed:
			_box(Rect2(o, z + 2 * pad))
		else:
			_poly(Make.shape("diamond", 1.0), o + Vector2(10 * k, _size("A", size).y * 0.5), 7 * k, c.accent, c.edge_ink, 1.5 * k)
		var y := o.y + pad.y
		for t in l:
			var ink: Color = c.box_ink if boxed else c.ink
			_text(Vector2(o.x + pad.x, y), t, size, ink.lerp(c.accent if not boxed else c.edge, fresh), null, 0 if boxed else -1)
			y += _size(t, size).y
	return z + (2 * pad if boxed else Vector2(pad.x, 0))


func _map(r: Rect2) -> void:
	var k := k_
	var m := r.get_center()
	var half := r.size.x / 2
	var metres: float = s.get("map_metres", 14.0)
	var u := half / metres  # pixels a metre
	var p := Yard.me.global_position if is_instance_valid(Yard.me) and Yard.me.is_inside_tree() else Vector3.ZERO
	var rim: Color = c.edge if s.box != "round" else c.edge
	if s.round_map:
		board.draw_circle(m, half + 3 * k, c.edge_ink if style != "robot" else Color(c.edge, 0.5))
		board.draw_circle(m, half + 1 * k, rim if style != "robot" else Color("021a1a"))
		board.draw_circle(m, half - 3 * k, Color(0.08, 0.09, 0.13, 0.92) if style != "robot" else Color(0.0, 0.1, 0.1, 0.95))
	else:
		board.draw_rect(r.grow(2 * k), Color(c.back, 0.85) if s.box != "paper" else c.back)
		board.draw_rect(r.grow(2 * k), rim, false, 2 * k)
	# the known floor, cut to the frame
	var a := (Vector2(p.x - middle.x, p.z - middle.y) + Vector2(CHART, CHART) / 2.0)
	if s.round_map:
		var pts := PackedVector2Array()
		var uv := PackedVector2Array()
		for i in 32:
			var d := Vector2.from_angle(TAU * i / 32)
			pts.append(m + d * (half - 4 * k))
			uv.append((a + d * (half - 4 * k) / u) / CHART)
		board.draw_colored_polygon(pts, Color.WHITE, uv, sheet_)
	else:
		board.draw_texture_rect_region(sheet_, r.grow(-2 * k), Rect2(a - Vector2(metres, metres), Vector2(metres, metres) * 2.0))
	if style == "robot":
		var q := clock * 2.2
		board.draw_line(m, m + Vector2.from_angle(q) * half * 0.94, Color(c.edge, 0.8), 2 * k)
		for i in 2:
			board.draw_arc(m, half * (0.45 + 0.45 * i), 0, TAU, 32, Color(c.edge, 0.25), 1 * k)
	for t in Yard.things:  # what has been in sight
		if t.seen and is_instance_valid(t.node) and t.node.is_inside_tree() and (t.hurts or t.good or t.use):
			var g: Vector3 = t.node.global_position - p
			var at := Vector2(g.x, g.z) * u
			if at.length() < half - 7 * k and absf(g.y) < 4.0:
				board.draw_circle(m + at, 3.4 * k, Color.BLACK)
				board.draw_circle(m + at, 2.4 * k, Color("ff4b3e") if t.hurts else Color("ffd84d") if t.good else Color("7cc7ff"))
	var w = _where()
	if w is Vector3:
		var g := Vector2(w.x - p.x, w.z - p.z) * u
		g = g.limit_length(half - 8 * k)
		_poly(Make.star(1.0, 0.5), m + g, 8 * k, c.accent, Color.BLACK, 1.2 * k)
	var f := 0.0
	if is_instance_valid(Yard.me):
		f = Yard.me.global_rotation.y
	board.draw_set_transform(m, -f)
	_poly(PackedVector2Array([Vector2(0, 1), Vector2(-0.7, -0.75), Vector2(0, -0.35), Vector2(0.7, -0.75)]), Vector2.ZERO, 8 * k, Color.WHITE if style != "paper" else c.blood, Color.BLACK, 1.5 * k)
	board.draw_set_transform_matrix(Transform2D.IDENTITY)


func _where():
	if target is Vector3:
		return target
	if target is Node3D and is_instance_valid(target) and target.is_inside_tree():
		return target.global_position + Vector3(0, 1.0, 0)
	return null


func _arrow() -> void:  # over the goal, or at the edge of the picture when it is out of it
	var w = _where()
	var cam := get_viewport().get_camera_3d()
	if w == null or cam == null or not is_instance_valid(Yard.me):
		return
	var k := k_
	var far := int(Yard.me.global_position.distance_to(w))
	var l := cam.global_transform.affine_inverse() * (w as Vector3)
	var bob := 4.0 * k * sin(clock * 4.0)
	var at := cam.unproject_position(w + Vector3(0, 1.2, 0)) if l.z < -0.1 else Vector2(-1, -1)
	var size := 11.0 * k
	if l.z < -0.1 and Rect2(20, 20, wide - 40, high - 40).has_point(at):
		if far > 2:
			_poly(PackedVector2Array([Vector2(-1, 1), Vector2(1, 1), Vector2(0, -0.6)]), at + Vector2(0, bob - size), size, c.accent, c.edge_ink, 2.2 * k)
			var t := (target_name + "  " if target_name else "") + "%d m" % far
			var z := _size(t, 17)
			_text(at + Vector2(-z.x / 2, bob - 2.6 * size - z.y * 0.6), t, 17)
	else:
		var d := Vector2(l.x, -l.y).normalized() if Vector2(l.x, l.y).length() > 0.01 else Vector2(0, 1)
		if l.z > 0.0:
			d = Vector2(signf(l.x) if absf(l.x) > 0.3 else 1.0, 0.35).normalized()
		var m := Vector2(wide, high) / 2
		var e := m + d * minf((wide / 2 - 30 * k) / maxf(0.01, absf(d.x)), (high / 2 - 74 * k) / maxf(0.01, absf(d.y)))
		board.draw_set_transform(e, d.angle() + PI / 2)
		_poly(Make.arrow(1.0), Vector2.ZERO, size * (1.15 + 0.1 * sin(clock * 5.0)), c.accent, c.edge_ink, 2.4 * k)
		board.draw_set_transform_matrix(Transform2D.IDENTITY)


func _compass() -> void:
	var cam := get_viewport().get_camera_3d()
	if cam == null:
		return
	var k := k_
	var f := -cam.global_basis.z
	var a := rad_to_deg(atan2(f.x, -f.z))
	var w := 250.0 * k
	var o := Vector2(wide / 2, 12 * k)
	if style in ["modern", "robot"]:
		board.draw_rect(Rect2(o.x - w / 2, o.y - 4 * k, w, 26 * k), Color(c.back, 0.4))
	for i in range(-6, 7):
		var q := snappedf(a, 15.0) + i * 15.0
		var x := o.x + (q - a) / 180.0 * w
		if absf(x - o.x) > w / 2 - 4 * k:
			continue
		var n := posmod(roundi(q), 360)
		var fade := 1.0 - absf(x - o.x) / (w / 2) * 0.8
		if n % 90 == 0:
			var t: String = {0: "N", 90: "E", 180: "S", 270: "W"}[n]
			var z := _size(t, 21)
			_text(Vector2(x - z.x / 2, o.y - 4 * k), t, 21, Color(c.ink, fade))
		else:
			board.draw_line(Vector2(x, o.y + 4 * k), Vector2(x, o.y + (15 if n % 45 == 0 else 11) * k), Color(c.ink, fade), 2 * k)
	var g = _where()
	if g is Vector3 and is_instance_valid(Yard.me):
		var to: Vector3 = g - cam.global_position
		var x := wrapf(rad_to_deg(atan2(to.x, -to.z)) - a, -180, 180) / 180.0 * w
		_poly(Make.shape("diamond", 1.0), Vector2(o.x + clampf(x, -w / 2, w / 2), o.y + 24 * k), 6 * k, c.accent, c.edge_ink, 1.5 * k)


func _boss(under: float, over: float) -> void:
	if chief[0] == "" or wait and wait.kind == "talk":
		return
	var k := k_
	var top: bool = s.at.goal != "tr" and s.at.goal != "bc" or style == "pixel"
	var w := 380.0 * k
	if s.health in ["orb", "thin", "cells", "battery"]:
		w = (300.0 if s.health not in ["orb", "battery"] else 240.0) * k
	var o := Vector2((wide - w) / 2, under + 44 * k if top or s.health == "orb" else high - maxf(74 * k, over + 38 * k))
	var t := _caps(chief[0])
	var z := _size(t, 23)
	_text(o + Vector2((w - z.x) / 2 if s.box != "dark" else 0.0, -z.y - 3 * k), t, 23)
	_bar(Rect2(o, Vector2(w, 15 * k)), chief[1], c.blood, chief[2])


func _news(over: float) -> void:  # above whatever stands at the lower edge
	var k := k_
	var y := minf(high * 0.72, high - over - 64 * k)
	for i in range(news.size() - 1, -1, -1):
		var n: Array = news[i]
		var a := clampf(n[2] / 0.15, 0, 1) * clampf((2.6 - n[2]) / 0.4, 0, 1)
		var t := _caps(n[0])
		var z := _size(t, 22)
		var x := 34.0 * k if n[1] else 0.0
		var r := Rect2((wide - z.x - x) / 2 - 16 * k, y - 8 * k, z.x + x + 32 * k, z.y + 16 * k)
		r.position.y += (1.0 - a) * 12 * k
		if a > 0.4:
			_box(r)
			if x > 0.0:
				_icon(n[1], r.position + Vector2(28 * k, r.size.y / 2), 26 * k)
			_text(r.position + Vector2(16 * k + x, 8 * k), t, 22, c.box_ink, null, 0)
		y -= r.size.y + 10 * k


func _button(name_: String, at: Vector2, size: float) -> void:
	var col: Color = {"a": Color("3fae5a"), "b": Color("d9483b"), "x": Color("3a78d8"), "y": Color("e0a92a")}.get(name_, Color("555c6b"))
	if s.icons == "plain":
		col = Color(0.1, 0.11, 0.13, 0.9)
	if name_.length() > 1:
		var z := _size(name_.to_upper(), 16)
		_round(Rect2(at - Vector2(z.x / 2 + 8 * k_, size), Vector2(z.x + 16 * k_, 2 * size)), Color("454b5a"), Color.WHITE, 2, 9)
		_text(at - z / 2, name_.to_upper(), 16, Color.WHITE, null, 0)
		return
	board.draw_circle(at, size + 2 * k_, Color.WHITE)
	board.draw_circle(at, size, col)
	var z := _size(name_.to_upper(), 19)
	_text(at - z / 2, name_.to_upper(), 19, Color.WHITE, null, 0)


func _hint() -> void:  # beside the thing: which button does what
	if hint[0] == "" or not is_instance_valid(hint[1]) or wait:
		return
	var cam := get_viewport().get_camera_3d()
	if cam == null:
		return
	var k := k_
	var p: Vector3 = hint[1].global_position + Vector3(0, 1.35, 0)
	if cam.is_position_behind(p):
		return
	var at := cam.unproject_position(p)
	var t := _caps(hint[0])
	var z := _size(t, 20)
	var w := z.x + 44 * k
	at = Vector2(clampf(at.x, w / 2 + 8 * k, wide - w / 2 - 8 * k), clampf(at.y, 70 * k, high - 90 * k))
	var r := Rect2(at - Vector2(w / 2, 17 * k), Vector2(w, 34 * k))
	_round(r, Color(0.06, 0.07, 0.1, 0.72), Color(1, 1, 1, 0.25), 1, 17 if s.box not in ["pixel", "glass", "bracket", "dark"] else 0)
	_button(load("res://kit/items_base.gd").use_button, r.position + Vector2(18 * k, 17 * k), 12 * k)
	_text(r.position + Vector2(36 * k, 17 * k - z.y / 2), t, 20, Color.WHITE, null, 0)


func _draw_all() -> void:
	var z := board.get_viewport_rect().size
	wide = z.x
	high = z.y
	k_ = high / 480.0
	var k := k_
	if pain > 0.01 or Yard.health < 0.25:
		_red(maxf(pain * 0.8, 0.22 + 0.12 * sin(clock * 6.0) if Yard.health < 0.25 else 0.0))
	var full: bool = wait and wait.kind in ["title", "finish"]
	if not full and not s.get("off", false):
		if s.get("frame", false):
			_bracket(Rect2(8 * k, 8 * k, wide - 16 * k, high - 16 * k), 26 * k, Color(c.edge, 0.8))
			board.draw_arc(Vector2(wide, high) / 2, 13 * k, 0, TAU, 24, Color(c.edge, 0.35), 1.2 * k)
		if s.get("cross", false):
			for d in [Vector2(1, 0), Vector2(-1, 0), Vector2(0, 1), Vector2(0, -1)]:
				board.draw_line(z / 2 + d * 5 * k, z / 2 + d * 13 * k, Color.BLACK, 4 * k)
				board.draw_line(z / 2 + d * 6 * k, z / 2 + d * 12 * k, c.ink, 2 * k)
		if s.get("compass", false):
			_compass()
		_arrow()
		var edge := 14.0 * k if not s.get("frame", false) else 20.0 * k
		var down := {}
		var read: bool = wait and wait.kind == "talk"  # the lower part belongs to the text
		for name_ in ORDER + bars.keys().filter(func(b): return b not in ["stamina", "breath", "magic", "shield"]):
			if name_ in s.get("hide", []):
				continue
			var at: String = s.at.get(name_, "tl")
			if read and at[0] == "b":
				continue
			var own: bool = name_ not in ORDER
			var size := _part(name_, Vector2.ZERO, false) if not own else _meter(Vector2.ZERO, name_, bars[name_], Color(TINTS.get(name_, "e9e4d8")), false)
			if size == Vector2.ZERO:
				continue
			if at == "me":
				_ring(name_)
				continue
			var y: float = down.get(at, 38.0 * k if at == "tc" and s.get("compass", false) else 0.0)
			var x := edge if at[1] == "l" else wide - edge - size.x if at[1] == "r" else (wide - size.x) / 2
			var o := Vector2(x, edge + y if at[0] == "t" else high - edge - y - size.y if at[0] == "b" else high * 0.36 + y)
			if own:
				_meter(o, name_, bars[name_], Color(TINTS.get(name_, "e9e4d8")), true)
			else:
				_part(name_, o, true)
			down[at] = y + size.y + 9 * k
		_boss(down.get("tc", 38.0 * k if s.get("compass", false) else 0.0), down.get("bc", 0.0))
		_hint()
		for p in pops:
			var cam := get_viewport().get_camera_3d()
			if cam and not cam.is_position_behind(p[1]):
				var at := cam.unproject_position(p[1]) - Vector2(0, 46 * k * p[2])
				_text(at - _size(p[0], 24) / 2, p[0], 24, Color(p[3], 1.0 - p[2] * p[2]))
		_news(down.get("bc", 0.0))
	if wait:
		match wait.kind:
			"talk":
				_talk()
			"menu", "pause":
				_menu()
			_:
				_page()
	if cover:
		_cover()


func _ring(name_: String) -> void:  # stamina as a wheel beside the body
	var cam := get_viewport().get_camera_3d()
	if cam == null or not is_instance_valid(Yard.me):
		return
	var p := Yard.me.global_position + Vector3(0, Yard.tall * 0.9, 0) + cam.global_basis.x * 0.55
	if cam.is_position_behind(p):
		return
	var at := cam.unproject_position(p)
	var v := _value(name_)
	var col := Color(TINTS[name_]) if v > 0.25 else Color("ff4b3e")
	board.draw_arc(at, 13 * k_, 0, TAU, 28, Color(0, 0, 0, 0.6), 8 * k_, true)
	if v > 0.01:
		board.draw_arc(at, 13 * k_, -PI / 2, -PI / 2 + TAU * v, 28, col, 5 * k_, true)


var _edge: GradientTexture2D


func _red(a: float) -> void:
	if _edge == null:
		_edge = GradientTexture2D.new()
		_edge.width = 128
		_edge.height = 96
		_edge.fill = GradientTexture2D.FILL_RADIAL
		_edge.fill_from = Vector2(0.5, 0.5)
		_edge.fill_to = Vector2(1.12, 0.5)
		_edge.gradient = Gradient.new()
		_edge.gradient.offsets = PackedFloat32Array([0.45, 1.0])
		_edge.gradient.colors = PackedColorArray([Color(1, 0, 0, 0), Color(0.85, 0.02, 0.02, 1)])
	board.draw_texture_rect(_edge, Rect2(0, 0, wide, high), false, Color(1, 1, 1, clampf(a, 0, 0.9)))


func _talk() -> void:
	var k := k_
	var w := wide - 60 * k
	var size := 24.0
	var text: String = str(wait.pages[wait.at])
	var l := _lines(text, size, w - 44 * k)
	var h := _size("Ag", size).y
	var r := Rect2(30 * k, high - (h * maxi(3, l.size()) + 44 * k) - 18 * k, w, h * maxi(3, l.size()) + 44 * k)
	_box(r)
	if wait.name:
		var t := _caps(wait.name)
		var z := _size(t, 22)
		var n := Rect2(r.position + Vector2(20 * k, -z.y * 0.72 - 4 * k), z + Vector2(26, 8) * k)
		match s.box:
			"round", "bubble":
				_round(n, c.edge, Color.TRANSPARENT, 0, 12)
			"pixel":
				_box(n)
			_:
				board.draw_rect(n, c.edge if s.box != "glass" else c.accent)
		_text(n.position + Vector2(13, 4) * k, t, 22, c.edge_ink if s.box in ["round", "glass", "bracket", "dark"] else Color.WHITE, null, 0)
	var shown := int(wait.t * 48.0)
	var y := r.position.y + 24 * k
	for t in l:
		if shown <= 0:
			break
		_text(Vector2(r.position.x + 22 * k, y), t.left(shown), size, c.box_ink, null, 0)
		shown -= t.length() + 1
		y += h
	if _typed():
		_button("a", Vector2(r.end.x - 24 * k, r.end.y - 20 * k + 2.5 * k * sin(clock * 6.0)), 12 * k)


func _menu() -> void:
	var k := k_
	board.draw_rect(Rect2(0, 0, wide, high), Color(0, 0, 0, 0.45 if wait.kind == "pause" else 0.25))
	var size := 25.0
	var h := _size("Ag", size).y + 12 * k
	var head := _lines(_caps(wait.name), 25.0, 380 * k)
	var hh := _size("Ag", 25.0).y
	var w := 250.0 * k
	for t in head:
		w = maxf(w, _size(t, 25.0).x + 60 * k)
	var pics: bool = wait.lines.any(func(l): return l[2])
	for q in wait.lines:
		w = maxf(w, _size(_caps(q[0]), size).x + (_size(q[1], size).x + 44 * k if q[1] else 0.0) + (34 * k if pics else 0.0) + 84 * k)
	var all: float = head.size() * hh + 26 * k + h * wait.lines.size() + 18 * k
	var r := Rect2((wide - w) / 2, (high - all) / 2, w, all)
	_box(r)
	var y := r.position.y + 14 * k
	for t in head:
		_text(Vector2(r.position.x + (w - _size(t, 25.0).x) / 2, y), t, 25.0, c.box_ink, null, 0)
		y += hh
	y += 12 * k
	for i in wait.lines.size():
		var q: Array = wait.lines[i]
		var on: bool = i == wait.at
		var b := Rect2(r.position.x + 14 * k, y, w - 28 * k, h - 4 * k)
		if on:
			if s.box == "pixel":
				_poly(PackedVector2Array([Vector2(-1, 1), Vector2(1, 0), Vector2(-1, -1)]), Vector2(b.position.x + 13 * k, b.get_center().y), 8 * k, c.accent)
			else:
				_round(b, Color(c.accent, 0.95), c.edge if s.box != "glass" else Color.TRANSPARENT, 2, 10 if s.box in ["round", "bubble", "paper", "parchment"] else 1)
		var x := b.position.x + 28 * k
		if q[2]:
			_icon(q[2], Vector2(x + 10 * k, b.get_center().y), 26 * k)
		if pics:
			x += 34 * k
		var ink: Color = c.box_ink if not on or s.box == "pixel" else Color("20180c")
		var z := _size(q[0], size)
		_text(Vector2(x, b.get_center().y - z.y / 2), _caps(q[0]), size, ink, null, 0)
		if q[1]:
			var e := _size(q[1], size)
			_text(Vector2(b.end.x - e.x - 40 * k, b.get_center().y - e.y / 2), q[1], size, ink, null, 0)
			_icon(wait.get("money", "coin"), Vector2(b.end.x - 20 * k, b.get_center().y), 22 * k)
		y += h
	if wait.get("money", "") and is_instance_valid(keeper):
		_counter(Vector2(r.position.x, r.end.y + 10 * k), wait.money, keeper.bag.get(wait.money, 0), 0, true, 1.0)
	if wait.kind == "pause" and aim_text:
		var t := _lines(_caps(aim_text), 20, wide - 100 * k)
		for i in t.size():
			_text(Vector2((wide - _size(t[i], 20).x) / 2, r.end.y + 20 * k + i * _size("A", 20).y), t[i], 20)


func _page() -> void:  # the title and the last screen
	var k := k_
	var t := clampf(wait.t / 0.5, 0.0, 1.0)
	t = 1.0 - (1.0 - t) * (1.0 - t)
	var lost: bool = wait.kind == "finish" and not wait.won
	board.draw_rect(Rect2(0, 0, wide, high), Color(0.25, 0.0, 0.02, 0.6 * t) if lost else Color(0, 0, 0.03, 0.42 * t))
	var size := 58.0
	var l := _lines(_caps(wait.name), size, wide - 60 * k)
	while l.size() > 2 and size > 30:
		size -= 6
		l = _lines(_caps(wait.name), size, wide - 60 * k)
	var h := _size("Ag", size).y
	var y := high * (0.3 if wait.kind == "title" else 0.33) - h * l.size() / 2 - 26 * k * (1.0 - t)
	if s.box in ["dark", "parchment", "bracket", "glass", "paper", "round"]:
		var w := 0.0
		for q in l:
			w = maxf(w, _size(q, size).x)
		for e in [y - 10 * k, y + h * l.size() + 8 * k]:
			board.draw_line(Vector2(wide / 2 - w / 2 * t, e), Vector2(wide / 2 + w / 2 * t, e), c.accent, 2.5 * k)
			_poly(Make.shape("diamond", 1.0), Vector2(wide / 2, e), 7 * k, c.accent)
	for i in l.size():
		var z := _size(l[i], size)
		var ink: Color = c.accent if not lost else c.blood.lightened(0.35)
		if style == "paper":
			_text(Vector2((wide - z.x) / 2, y + i * h), l[i], size, c.blood if lost else c.edge.darkened(0.2), c.edge_ink, 12)
		elif style == "cartoon":  # letters of many colors that swing
			var x := (wide - z.x) / 2
			var cols := [Color("ff5a4d"), Color("ffcf1f"), Color("4fd061"), Color("49a7ff"), Color("ff8ad1")]
			for j in l[i].length():
				var ch := l[i][j]
				_text(Vector2(x, y + i * h + 5 * k * sin(clock * 3.0 + j * 0.7)), ch, size, cols[j % 5] if not lost else c.blood)
				x += _size(ch, size).x
		else:
			_text(Vector2((wide - z.x) / 2, y + i * h), l[i], size, ink)
	y += h * l.size() + 22 * k
	if wait.under:
		for q in _lines(_caps(wait.under), 25, wide - 90 * k):
			var z := _size(q, 25)
			_text(Vector2((wide - z.x) / 2, y), q, 25)
			y += z.y
	if wait.kind == "finish" and wait.won:
		for i in 3:
			var a := clampf(wait.t * 2.2 - 0.6 - 0.4 * i, 0.0, 1.0)
			if a > 0:
				_icon("star", Vector2(wide / 2 + (i - 1) * 74 * k, high * 0.74 - (12 * k if i == 1 else 0.0)), 56 * k * (1.0 + 0.5 * (1.0 - a)))
	if wait.kind == "title" and fmod(clock, 1.0) < 0.68:
		var q := _caps(wait.press)
		var z := _size(q, 28)
		_text(Vector2((wide - z.x) / 2, high * 0.76), q, 28)


func _cover() -> void:
	var a: float = clampf(cover.t / cover.secs, 0, 1) if cover.t < cover.secs else clampf(1.0 - (cover.t - cover.secs - 0.1) / cover.secs, 0, 1)
	match cover.kind:
		"iris":
			var m := Vector2(wide, high) / 2
			var cam := get_viewport().get_camera_3d()
			if cam and is_instance_valid(Yard.me) and not cam.is_position_behind(Yard.me.global_position):
				m = cam.unproject_position(Yard.me.global_position + Vector3(0, Yard.tall * 0.6, 0)).clamp(Vector2.ZERO, Vector2(wide, high))
			var r := Vector2(wide, high).length() * (1.0 - a)
			if a >= 0.995:
				board.draw_rect(Rect2(0, 0, wide, high), Color.BLACK)
			else:
				var w := 2.0 * Vector2(wide, high).length()
				board.draw_arc(m, r + w / 2, 0, TAU, 72, Color.BLACK, w)
		"wipe":
			var x := wide * a if cover.t < cover.secs else wide * a
			board.draw_rect(Rect2(0 if cover.t < cover.secs else wide - x, 0, x, high), Color.BLACK)
		"white":
			board.draw_rect(Rect2(0, 0, wide, high), Color(1, 1, 1, a))
		_:
			board.draw_rect(Rect2(0, 0, wide, high), Color(0, 0, 0, a))
