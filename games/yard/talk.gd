extends CanvasLayer
## A speech box laid over any practice game from outside. Everything stands still until the player presses A or B, page by page, as in so many real games; now and then there is something to choose with the stick.
## Only there when the ones who practise ask for it (--talk=0.5: in half of the lives). The games know nothing of it, and the press that ends a page never reaches them.

const FONTS := ["fonts/lilitaone-regular", "fonts/cinzel-variable", "fonts/kanit-regular", "fonts/patrickhand-regular", "fonts/nunito-variable", "fonts/fredoka-variable", "fonts/archivoblack-regular"]
const PICKS := [["Yes", "No"], ["Go on", "Stay a while"], ["Save and go on", "Go on without saving"], ["I will", "Not now", "Say it again"], ["Of course!", "Hm."], ["Continue", "Save", "Back"]]

var y: Node
var c := RandomNumberGenerator.new()
var up := false
var due := []  # decisions at which somebody has something to say
var often := 0.0  # chance of a word after a step forward in the game
var pages := []
var page := 0
var letters := 0.0
var picks := []
var pick := 0
var waits := 0  # decisions this page is up
var held := true
var moved := true
var eat := false  # the press that ended the talk is still on the gamepad
var was := 0.0
var slow := 0.0  # letters a decision, 0 all at once
var panel: Panel
var words: Label
var more: Label


func _init(yard: Node) -> void:
	y = yard
	layer = 90
	process_mode = PROCESS_MODE_ALWAYS


func new_life(seed_: int, chance: float) -> void:
	for n in get_children():
		n.free()
	c.seed = seed_ * 31337 + 5
	up = false
	eat = false
	was = 0.0
	due = []
	often = 0.0
	if c.randf() >= chance:
		return
	often = 0.2
	if c.randf() < 0.5:
		due.append(c.randi_range(1, 25))
	var at := 0
	while at < 9000:
		at += c.randi_range(100, 600)
		due.append(at)


## Every talk looks and reads differently.
func _dress() -> void:
	for n in get_children():
		n.free()
	slow = 0.0 if c.randf() < 0.5 else c.randf_range(2.0, 6.0)
	var dark := c.randf() < 0.6
	var tint := Color.from_hsv(c.randf(), c.randf_range(0.0, 0.6), 0.16 if dark else 0.93, [1.0, 0.85, 0.65][c.randi() % 3])
	var ink := Color(0.97, 0.97, 0.94) if dark else Color(0.1, 0.09, 0.12)
	var size_ := Vector2(c.randf_range(280, 580), c.randf_range(90, 170))
	var place := [Vector2(320 - size_.x / 2, 465 - size_.y), Vector2(320 - size_.x / 2, 20), Vector2(24, 60), Vector2(616 - size_.x, 60), Vector2(320 - size_.x / 2, 240 - size_.y / 2)]
	panel = Panel.new()
	var s := StyleBoxFlat.new()
	s.bg_color = tint
	s.border_color = ink if c.randf() < 0.5 else tint.lightened(0.3)
	s.set_border_width_all(c.randi_range(0, 4))
	s.set_corner_radius_all([0, 8, 18][c.randi() % 3])
	panel.add_theme_stylebox_override("panel", s)
	panel.position = place[c.randi() % place.size()]
	panel.size = size_
	words = Label.new()
	words.position = Vector2(16, 12)
	words.size = size_ - Vector2(32, 24)
	words.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	words.clip_text = true
	more = Label.new()
	var a: String = y.PAD[y.yes[0]].to_upper()
	more.text = ["▼", a, "(%s)" % a, "...", a + " ▶"][c.randi() % 5]
	more.position = size_ - Vector2(44, 36)
	var font: Font = y.get_node("/root/Lib").font(FONTS[c.randi() % FONTS.size()])
	for l: Label in [words, more]:
		l.add_theme_font_override("font", font)
		l.add_theme_font_size_override("font_size", c.randi_range(17, 25))
		l.add_theme_color_override("font_color", ink)
		panel.add_child(l)
	add_child(panel)
	panel.hide()


func _open() -> void:
	var all: PackedStringArray = str(y.card.get("manual", "Go on.")).replace("! ", ". ").replace("? ", ". ").split(". ", false)
	_dress()
	pages = []
	var from := c.randi() % all.size()
	for i in [1, 1, 2, 2, 3, 5][c.randi() % 6]:
		pages.append(all[(from + i) % all.size()] + ".")
	picks = PICKS[c.randi() % PICKS.size()] if c.randf() < 0.2 else []
	pick = 0
	page = 0
	letters = 0.0
	waits = 0
	held = true
	moved = true
	up = true
	y.get_tree().paused = true
	panel.show()


## What is pressed goes through here on its way to the game. -> what the game is told
func step(p: PackedFloat32Array) -> PackedFloat32Array:
	var yes := p[y.yes[0]] > 0.5 or p[y.yes[1]] > 0.5
	if not up:
		if eat and yes:
			var q := p.duplicate()
			q[y.yes[0]] = 0.0
			q[y.yes[1]] = 0.0
			return q
		eat = false
		var word: bool = y.progress > was + 0.001 and c.randf() < often
		was = y.progress
		if due and y.step >= due[0]:
			due.pop_front()
			word = true
		if not word or due.is_empty() or y.ended or y.get_tree().paused or not is_instance_valid(y.me):
			return p
		_open()
	waits += 1
	var full: String = pages[page]
	var last := page == pages.size() - 1
	letters = full.length() if slow == 0.0 else letters + slow
	if yes and not held:
		y.now.treat += 1.0  # to get on in a talk is worth something, even when its end is too far off for whoever looks only some moments ahead
		if letters < full.length():
			letters = full.length()
		elif not last:
			page += 1
			letters = 0.0
			waits = 0
		else:
			up = false
			eat = true
			panel.hide()
			y.get_tree().paused = false
	held = yes
	if picks and last and absf(p[1]) > 0.5 and not moved:
		pick = posmod(pick - int(signf(p[1])), picks.size())
	moved = absf(p[1]) > 0.5
	if up:
		full = pages[page]
		words.text = full.left(int(letters))
		if picks and page == pages.size() - 1 and letters >= full.length():
			for i in picks.size():
				words.text += "\n" + ("▶ " if i == pick else "    ") + picks[i]
		more.visible = letters >= full.length() and (waits / 4) % 2 == 0
	var none := PackedFloat32Array()
	none.resize(p.size())
	return none
