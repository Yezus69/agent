extends Node
## Between one game and one brain: a gamepad in, a picture out, and beside it the truth of the game for whoever teaches.
## A twin of the game without pictures keeps step with it and can split into copies, so ways out of this very moment can be tried.

const EVERY := 6  # physics ticks (60 a second) between decisions
const PAD := ["lx", "ly", "rx", "ry", "a", "b", "x", "y", "l", "r", "zl", "zr", "start", "select", "up", "down", "left", "right"]
const KEYS := {
	"a": [JOY_BUTTON_A, KEY_SPACE], "b": [JOY_BUTTON_B, KEY_K], "x": [JOY_BUTTON_X, KEY_J], "y": [JOY_BUTTON_Y, KEY_L],
	"l": [JOY_BUTTON_LEFT_SHOULDER, KEY_Q], "r": [JOY_BUTTON_RIGHT_SHOULDER, KEY_E], "start": [JOY_BUTTON_START, KEY_ENTER], "select": [JOY_BUTTON_BACK, KEY_TAB],
	"up": [JOY_BUTTON_DPAD_UP, KEY_1], "down": [JOY_BUTTON_DPAD_DOWN, KEY_2], "left": [JOY_BUTTON_DPAD_LEFT, KEY_3], "right": [JOY_BUTTON_DPAD_RIGHT, KEY_4],
}
const STICKS := {
	"left": [JOY_AXIS_LEFT_X, -1, KEY_A], "right": [JOY_AXIS_LEFT_X, 1, KEY_D], "forward": [JOY_AXIS_LEFT_Y, -1, KEY_W], "back": [JOY_AXIS_LEFT_Y, 1, KEY_S],
	"look_left": [JOY_AXIS_RIGHT_X, -1, KEY_LEFT], "look_right": [JOY_AXIS_RIGHT_X, 1, KEY_RIGHT], "look_up": [JOY_AXIS_RIGHT_Y, -1, KEY_UP], "look_down": [JOY_AXIS_RIGHT_Y, 1, KEY_DOWN],
	"zl": [JOY_AXIS_TRIGGER_LEFT, 1, KEY_U], "zr": [JOY_AXIS_TRIGGER_RIGHT, 1, KEY_O],
}
# the shared block, in bytes; yard/stage.py knows the same numbers
const READY := 0
const GO := 64
const TWIN_READY := 128
const TWIN_GO := 192
const THOUGHT := 224  # posted when a search made aside is done
const HEAD := 256
const PADS := 512
const TRUTH := 1024
const WHERE := 9216  # where everything is, once from the drawn game and once from its twin, to find out what went out of step
const PLAN := 12288
const FIXED := 14336  # what will be pressed next whatever is found
const HEAD_DRAWN := 16384  # the drawn game's own copy of HEAD: when it comes to read it, its twin may already have been asked something new
const TEXT := 24576
const WISH := 49152  # what is wanted right now, in words
const NAMES := 57344  # what the things in sight are called
const KIDS := 65536
const OWN := 294912  # whole ways of going on that the pupil has in mind
const FRAME := 327680
const DEPTH := 1556480
const STOCK := 322560  # what else out of the library is in sight, once a second, so that one learns what things are called
const BLOCK := 1638400

# ---- what a game may use -------------------------------------------------------------------------------------------
var me: Node3D  ## the body the player steers now; its origin is at its feet
var tall := 1.7  ## how high that body is, in metres
var r := RandomNumberGenerator.new()  ## chance while playing
var health := 1.0
var steps := {}  # what has been done on the way to the next gain, by what it was called when it was wanted (stepped)
var detours := {}  # what came between without anything having been reached, and what was wanted before it
var wish := {}  # what was wanted at the last decision, and how far that was
var wanted := {}  # what is wanted at this decision
var step_done := 0  # whether a step was done just now
var steps_done := 0  # how many in this life
var progress := 0.0  ## share of the whole game done
var hard := 0.5  ## 0: a small child wins, 1: hard for a good player
var pad := PackedFloat32Array()  ## what is pressed now, in the order of PAD


## A real step toward the end of the game. All of them together make 1.
func gain(share: float, why: String) -> void:
	progress += share
	now.gain += share
	_note("gain", share, why)


## A small good thing (a coin): nice, not needed.
func treat(why: String) -> void:
	now.treat += 1.0
	_note("treat", 1, why)


## share: of full health.
func hurt(share: float, why: String) -> void:
	health = maxf(0.0, health - share)
	now.hurt += share
	_note("hurt", share, why)


func heal(share: float, why := "") -> void:
	health = minf(1.0, health + share)
	_note("heal", share, why)


## A life is lost. The game itself decides what comes next (back to a checkpoint, or over(false)).
func died(why: String) -> void:
	now.died += 1
	deaths += 1
	health = 1.0
	_note("died", 1, why)


## The game has ended.
func over(won: bool, why := "") -> void:
	if ended:
		return
	ended = 2 if won else 1
	_note("won" if won else "lost", 1, why)


## A piece of real play has just happened to or through the player: "wall kick", "parry", "unlock". The names are in yard/play.json. They are counted, so one can see what a game really asks for.
func did(what: String) -> void:
	if not teacher.copy:
		done[what] = done.get(what, 0) + 1


## Something that matters: a foe, a key, a door, another player. what: good, hurts, use (true or false each), size (Vector3).
func thing(node: Node3D, kind: String, what := {}) -> void:
	count += 1
	if sight:
		sight.thing(node, kind, what.get("size", Vector3.ONE), what.get("hurts", false))
	if what.get("hurts", false):
		for k in ["hearts", "hp", "health"]:
			if k in node and (node.get(k) is float or node.get(k) is int):
				foes[node] = {"by": k, "most": 0.001, "had": 0.0, "far": INF}
				break
	things.append({"id": count, "node": node, "kind": kind, "good": what.get("good", false), "hurts": what.get("hurts", false), "use": what.get("use", false),
		"size": what.get("size", Vector3.ONE), "seen": false, "visible": false, "was": node.global_position if node.is_inside_tree() else node.position})


## How much health foes have lost since this was asked last, each by its own full measure, as far as one could see it. One that is gone all at once beside the
## player was struck down.
func struck() -> float:
	var sum := 0.0
	var cam := get_viewport().get_camera_3d()
	for n in foes.keys():
		var f: Dictionary = foes[n]
		var there: bool = is_instance_valid(n) and n.is_inside_tree()
		var has := maxf(0.0, float(n.get(f.by))) if there else 0.0
		var far: float = n.global_position.distance_to(me.global_position) if there and is_instance_valid(me) and me.is_inside_tree() else INF
		if has < f.had and ((far if there else f.far) < 6.0 or far < 40.0 and cam and cam.is_position_in_frustum(n.global_position)):
			sum += (f.had - has) / f.most
		f.had = has
		f.most = maxf(f.most, has)
		f.far = far
		if not is_instance_valid(n):
			foes.erase(n)
	return sum


func forget(node: Node3D) -> void:
	things = things.filter(func(t): return t.node != node)


## Places one can stand and the ways between them, for the teacher only. how: walk jump climb ride swim drop. open: false while the way is shut.
func spot(at_name: String, at: Vector3, radius := 1.0) -> void:
	spots[at_name] = {"pos": at, "radius": radius, "been": false, "roads": []}


func road(a: String, b: String, how := "walk", open := Callable(), both := true) -> void:
	spots[a].roads.append({"to": b, "how": how, "open": open})
	if both:
		spots[b].roads.append({"to": a, "how": how, "open": open})


# ---- the machine ---------------------------------------------------------------------------------------------------
var role := "human"
var host: Object
var games := []
var game: Node3D
var card := {}  # about()
var things := []
var foes := {}  # those whose health one can read -> what it is called there, the most and the last it was, how far off they were
var spots := {}
var here := ""
var now := {"gain": 0.0, "treat": 0.0, "hurt": 0.0, "died": 0}
var ended := 0
var deaths := 0
var done := {}  # pieces of play that happened in this life
var low := 0.0  # the deepest place of this layout
var count := 0
var life := 0
var number := 0  # the number this life was laid out from
var step := 0  # decisions in this life
var tick := 0
var lines := []
var top := 4.0  # the fastest this body was seen moving
var paces := [0.0, 0.0, 0.0]  # how fast it was at the last three decisions
var ask := 0  # how many copies the next search may use
var search := false  # in this life every goal counts as hidden until it has been in sight: one has to look for it
var errand := {}  # somebody who watches wants the player to go somewhere else for a while: that comes before what the game wants (yard/crowd.py)
var feel := {}  # how the player's body and camera differ in this life from what the game asked for; the kit's hero and camera go by it
var talk: Node  # speech boxes over the game, when those who practise want them
var yes := [4, 5]  # the buttons that go on when somebody has spoken, as places in PAD: A and B, unless those who practise call the buttons otherwise in this life
var lost := 0  # tried ways in which the game broke
var aside := false  # whether the search is made while the game goes on
var idea := PackedFloat32Array()  # what the pupil would press
var question := 0.0  # the number of the question the twin thinks about
var teacher: RefCounted
var depth: CompositorEffect
var args := {}
var solo := {}
var sight: RefCounted  # what things are called and where they are seen, when somebody wants to learn it (yard/sight.gd)
var seat: RefCounted  # this game's place among many in lock step (yard/fleet.gd, yard/bought.gd)


func _enter_tree() -> void:
	for k in KEYS:
		_action(k)
		var b := InputEventJoypadButton.new()
		b.button_index = KEYS[k][0]
		InputMap.action_add_event(k if k not in ["up", "down", "left", "right"] else "d_" + k, b)
		_key(k if k not in ["up", "down", "left", "right"] else "d_" + k, KEYS[k][1])
	for k in STICKS:
		_action(k)
		var m := InputEventJoypadMotion.new()
		m.axis = STICKS[k][0]
		m.axis_value = STICKS[k][1]
		InputMap.action_add_event(k, m)
		_key(k, STICKS[k][2])


func _action(k: String) -> void:
	for n in [k, "d_" + k] if k in ["up", "down", "left", "right"] else [k]:
		if not InputMap.has_action(n):
			InputMap.add_action(n, 0.2)


func _key(action: String, code: int) -> void:
	var e := InputEventKey.new()
	e.physical_keycode = code as Key
	InputMap.action_add_event(action, e)


func _ready() -> void:
	process_mode = PROCESS_MODE_ALWAYS
	for a in OS.get_cmdline_user_args():
		var p := a.trim_prefix("--").split("=", true, 1)
		args[p[0]] = p[1] if p.size() > 1 else "1"
	role = args.get("role", "human")
	games = Array(args.get("games", args.get("game", "")).split(",", false))
	pad.resize(PAD.size())
	if DisplayServer.get_name() in ["headless", "soft"]:  # what is in sight is the same with and without pictures
		var w := get_tree().root
		w.content_scale_mode = Window.CONTENT_SCALE_MODE_VIEWPORT
		w.content_scale_aspect = Window.CONTENT_SCALE_ASPECT_IGNORE
		w.content_scale_size = Vector2i(640, 480)
	teacher = preload("res://yard/teacher.gd").new(self)
	if Engine.has_singleton("YardHost"):
		host = Engine.get_singleton("YardHost")
	if role in ["fleet", "bought", "again"]:
		seat = load("res://yard/%s.gd" % role).new(self)
	elif role != "human":
		if not host.open(args.get("shm", ""), BLOCK):
			get_tree().quit(3)
			return
		if role == "stage":
			depth = preload("res://yard/depth.gd").new()
	if args.has("talk"):
		talk = preload("res://yard/talk.gd").new(self)
		get_tree().root.add_child.call_deferred(talk)
	get_tree().physics_frame.connect(_tick)


func new_life(name_: String, seed_: int) -> void:
	if game:
		game.free()
		game = null
	for c in get_tree().root.get_children():
		if c != self and c.name != "Lib" and c != talk:
			c.free()
	var world_was := get_tree().root.world_3d  # it has to live until the picture has let go of it
	get_tree().root.world_3d = World3D.new()  # the old one hands out the numbers of the bodies that were there before, and the same pads would lead elsewhere: a life that begins inside a recorded play would not come to where that play was
	get_tree().paused = false
	Engine.time_scale = 1.0
	press(PackedFloat32Array(range(PAD.size()).map(func(_i): return 0.0)))
	number = seed_
	seed(seed_)
	r.seed = seed_ * 7919 + 13
	things = []
	foes = {}
	spots = {}
	here = ""
	me = null
	health = 1.0
	progress = 0.0
	ended = 0
	deaths = 0
	steps = {}
	detours = {}
	wish = {}
	step_done = 0
	steps_done = 0
	done = {}
	step = 0
	top = 4.0
	paces = [0.0, 0.0, 0.0]
	life += 1
	lines = []
	teacher.last = []
	teacher.late = PackedFloat32Array(range(PAD.size()).map(func(_i): return 0.0))  # most press a moment after they see
	idea = PackedFloat32Array()
	feel = _feel(seed_) if args.has("feel") else {}
	errand = {}
	if search:
		feel.bare = true
	var make = load("res://play/%s/game.gd" % name_)
	game = make.new()
	game.name = "Game"
	card = game.about()
	var names := {}
	for k: String in card.get("buttons", {}):
		names[k.trim_prefix("d_")] = card.buttons[k]  # "d_up" and "up" are the same button
	card["buttons"] = names
	var odd: Array = names.keys().filter(func(k): return not k in PAD)
	if odd:
		push_error("about().buttons has names no gamepad has: %s; there are only %s" % [odd, PAD.slice(4)])
	get_tree().root.add_child(game)
	if sight:
		sight.new_life(seed_)
	var b := RandomNumberGenerator.new()
	b.seed = seed_ * 104729 + 7
	game.build(b)
	if talk:
		talk.new_life(seed_, float(args.talk))
	now = {"gain": 0.0, "treat": 0.0, "hurt": 0.0, "died": 0}
	tick = -2 * EVERY  # let everything settle
	if role == "stage":
		var t := JSON.stringify({"game": name_, "seed": seed_, "about": card, "spots": spots.size(), "things": things.map(func(t): return [t.id, t.kind])}).to_utf8_buffer()
		_text(TEXT, t)


## No two lives in quite the same body: a little faster, higher, heavier, slower to stop, the camera nearer or farther. Never weaker than the game was laid out for.
func _feel(seed_: int) -> Dictionary:
	var c := RandomNumberGenerator.new()
	c.seed = seed_ * 65537 + 3
	if c.randf() < 0.2:
		return {}
	var o := {"run": c.randf_range(1.0, 1.25), "jump": c.randf_range(1.0, 1.3), "gravity": c.randf_range(0.8, 1.05)}
	for k in ["gain", "brake", "turn"]:
		o[k] = exp(c.randf_range(-0.6, 0.5))
	o.merge({"distance": exp(c.randf_range(-0.25, 0.45)), "height": c.randf_range(-0.05, 0.5), "tilt": c.randf_range(-0.12, 0.1), "fov": c.randf_range(-9.0, 9.0), "lag": exp(c.randf_range(-0.5, 0.9)), "speed": exp(c.randf_range(-0.4, 0.5)), "drift": c.randf_range(0.0, 1.5), "lakitu": c.randf() < 0.3})
	o.eyes = c.randf() < 0.15  # now and then all is seen out of the body's own eyes
	o.bare = c.randf() < 0.5  # no arrow on the screen and no map says where to go: one has to look
	o.style = ["painted", "cel", "clay", "dark", "console", "blocky", "lowpoly", "real"][c.randi() % 8] if c.randf() < 0.5 else ""  # kit/look.gd
	return o


func _tick() -> void:  # before every node of this physics step
	if life == 0 and role in ["solo", "human"]:
		hard = float(args.get("hard", "0.5"))
		new_life(games[0], int(args.get("seed", "1")))
		tick -= 1  # as in the drawn game, where a life begins at the end of a step
	if role == "human":
		return
	if seat:
		seat.tick()
		return
	tick += 1
	if tick < EVERY and (game or life > 0):
		return
	tick = 0
	if teacher.copy:
		teacher.copy_step()
		return
	if role == "solo":
		_alone()
		return
	if game and before and not ended:  # this life begins in the middle of a game: what was pressed up to there is pressed again, without pictures
		measure()
		now = {"gain": 0.0, "treat": 0.0, "hurt": 0.0, "died": 0}
		go(before.slice(step * PAD.size(), (step + 1) * PAD.size()))
		if step * PAD.size() >= before.size():
			before = PackedFloat32Array()
			yes = yes_then
		return
	if game:
		measure()
		if role == "stage":
			_show()
		elif aside:
			if _look_ahead():
				return
		else:
			var plan := _think(ask)
			if teacher.copy:
				teacher.copy_step()
				return
			host.put_floats(PLAN, plan)
		host.put_floats(WHERE + (0 if role == "stage" else 1536), where())
	now = {"gain": 0.0, "treat": 0.0, "hurt": 0.0, "died": 0}
	host.post(READY if role == "stage" else TWIN_READY)
	var h := PackedFloat32Array()
	while true:
		if not host.wait(GO if role == "stage" else TWIN_GO, 300.0):
			get_tree().quit()
			return
		h = host.take_floats(HEAD_DRAWN if role == "stage" else HEAD, 64)
		if role == "stage" and h[63] != 1.0:  # somebody who does not know of it yet
			h = host.take_floats(HEAD, 64)
		_sent(h)
		if h[0] != 3.0:
			break
		if h[8] == 1.0:  # look ahead aside from this very moment; the game may go on at once
			ask = int(h[4])
			_hear(h)
			question = h[12]
			if _look_ahead():
				return
			if ended or ask <= 0:  # nothing to think about, but somebody waits for an answer
				_answer(PackedFloat32Array([_hash(), 0.0, 0.0, 0.0, 0.0]))
			host.post(TWIN_READY)
			continue
		_hear(h)  # think about this very moment, then wait again
		host.put_floats(PLAN, _think(int(h[4])))
		if teacher.copy:
			teacher.copy_step()
			return
		host.post(TWIN_READY)
	ask = int(h[4])
	aside = h[8] == 1.0
	if h[0] == 1.0:
		hard = h[5]
		search = h[19] > 0.0
		yes = [int(h[10]), int(h[11])] if h[10] > 0.0 else [4, 5]
		before = host.take_floats(FRAME, int(h[20]) * PAD.size()) if h[20] > 0.0 else PackedFloat32Array()
		if before:
			yes_then = yes
			yes = [int(h[21]), int(h[22])] if h[21] > 0.0 else [4, 5]
		new_life(games[int(h[3])], int(h[1]))
	elif h[0] == 2.0:
		get_tree().quit()
	else:
		_hear(h)
		go(host.take_floats(PADS, PAD.size()))
		if step in [20, 100] and role == "stage":
			host.look_at_oneself(step == 20)  # only when yard/slow.py asks for it


## A copy looks ahead while the game itself goes on. -> whether this is now one of the copies that try
func _look_ahead() -> bool:
	if ask > 0 and not ended and host.aside() == 0:
		var plan := _think(ask)
		if teacher.copy:
			teacher.copy_step()
			return true
		_answer(plan)
		host.leave(0)
	return false


## An errand begins (or goes on, or is over): to a thing, by its number, or to a place.
func _sent(h: PackedFloat32Array) -> void:
	errand = {}
	if h[14] > 0.0:
		var at = Vector3(h[16], h[17], h[18])
		for t in things:
			if t.id == int(h[15]) and is_instance_valid(t.node):
				at = t.node
		errand = {"what": "errand %d" % int(h[14]), "at": at, "radius": 0.8}


func _answer(plan: PackedFloat32Array) -> void:
	host.put_floats(PLAN, plan)
	host.put_floats(PLAN + 2000, PackedFloat32Array([question]))
	host.post(THOUGHT)


func _hear(h: PackedFloat32Array) -> void:
	var n := PAD.size()
	idea = host.take_floats(PADS + 4 * n, n) if h[6] == 1.0 else PackedFloat32Array()
	teacher.late = host.take_floats(FIXED, int(h[7]) * n)
	teacher.own = range(int(h[13])).map(func(k): return host.take_floats(OWN + 4 * n * teacher.AHEAD * k, n * teacher.AHEAD))
	if h[8] == 1.0 and ask > 0:  # the plan now followed, from the next moment on
		teacher.last = host.take_floats(PLAN + 20 + 4 * n * int(h[9]), (teacher.AHEAD - int(h[9])) * n) if h[9] > 0.0 else PackedFloat32Array()


func _think(copies: int) -> PackedFloat32Array:
	if copies < 1 or ended:
		return PackedFloat32Array([_hash(), 0.0, 0.0, 0.0, 0.0])
	return PackedFloat32Array([_hash()]) + teacher.search(copies, idea)


## One decision: what is pressed until the next.
func go(p: PackedFloat32Array) -> void:
	press(talk.step(p) if talk else p)
	step += 1


## Put these on the gamepad until told otherwise.
func press(p: PackedFloat32Array) -> void:
	for i in PAD.size():
		if p[i] == pad[i]:
			continue
		var k: String = PAD[i]
		if i < 4 or k in ["zl", "zr"]:
			var m := InputEventJoypadMotion.new()
			m.axis = [JOY_AXIS_LEFT_X, JOY_AXIS_LEFT_Y, JOY_AXIS_RIGHT_X, JOY_AXIS_RIGHT_Y][i] if i < 4 else (JOY_AXIS_TRIGGER_LEFT if k == "zl" else JOY_AXIS_TRIGGER_RIGHT)
			m.axis_value = -p[i] if i in [1, 3] else p[i]
			Input.parse_input_event(m)
		else:
			var b := InputEventJoypadButton.new()
			b.button_index = KEYS[k][0]
			b.pressed = p[i] > 0.5
			Input.parse_input_event(b)
	Input.flush_buffered_events()
	pad = p


## Where things stand: what is in sight, how fast one moves, which places one has been to.
## Many a gain takes several steps nobody rewards: fetch the pot, set it on the stove, light the fire. One of them is done when one has been at what was wanted and now something else is wanted; it is undone when that is wanted again. So who does and undoes gets nothing.
## -> 1 done, -1 undone, 0 neither. To be asked once at every decision, in the copies too
func stepped(w: Dictionary) -> int:
	if w and w.at is Object and w.at == me and now.gain <= 0.0:  # a menu, a text, a button pressed where one stands: no place one has come to. What was wanted before is still what is wanted
		return 0
	var was := wish
	wish = {"what": w.what, "left": w.left, "near": 5.5 if w.whole else maxf(1.5, 0.4 * top)} if w and not (w.at is Object and w.at == me) else {}
	if now.gain > 0.0:
		steps = {}
		detours = {}
		return 0
	if not w or not was or w.what == was.what:
		return 0
	if steps.has(w.what):
		steps.erase(w.what)
		if OS.has_environment("YARD_TELL") and not teacher.copy:
			printerr("step ", step, " UNDONE: ", w.what)
		return -1
	if was.left > was.near:
		if not w.whole and not detours.has(w.what):
			detours[w.what] = was.what
		return 0
	if detours.get(was.what, "") == w.what:  # it only had to be done because one had let go of it: off the horse and on again is no way to get on
		detours.erase(was.what)
		return 0
	steps[was.what] = true
	if OS.has_environment("YARD_TELL") and not teacher.copy:
		printerr("step ", step, " done: ", was.what, " (", snappedf(was.left, 0.1), " m) -> ", w.what)
	return 1


func measure() -> void:
	wanted = {}
	things = things.filter(func(t): return is_instance_valid(t.node) and t.node.is_inside_tree())
	if not is_instance_valid(me) or not me.is_inside_tree():
		return
	var v := _speed()
	paces = [paces[1], paces[2], minf(Vector2(v.x, v.z).length(), 30.0)]
	var by_size := paces.duplicate()
	by_size.sort()
	top = maxf(2.0, maxf(0.999 * top, by_size[1]))  # one fling through the air is no pace of one's own, and who got off the horse is slow again
	if step == 0:
		low = me.global_position.y
		for k in spots:
			low = minf(low, spots[k].pos.y)
		for t in things:
			low = minf(low, t.node.global_position.y)
	if me.global_position.y < low - 80.0 and not ended:
		over(false, "FELL OUT OF THE WORLD")
	var cam := get_viewport().get_camera_3d()
	if cam:
		for t in things:
			t.visible = t.node.is_visible_in_tree() and sees(cam, t.node.global_position + Vector3(0, 0.5 * t.size.y, 0), t.node)
			t.seen = t.seen or t.visible
	_stand()
	wanted = want()
	step_done = stepped(wanted)
	steps_done += maxi(step_done, 0)


## Which place one is at: also in the teacher's copies, so that every place passed on the way counts as progress.
func _stand() -> void:
	var best := 1e9
	for k in spots:
		var d: Vector3 = spots[k].pos - me.global_position
		var far := Vector2(d.x, d.z).length()
		if far < spots[k].radius and absf(d.y) < 1.2 * tall:
			spots[k].been = true
			if far < best:
				best = far
				here = k


func sees(cam: Camera3D, p: Vector3, node: Node = null) -> bool:
	if not cam.is_position_in_frustum(p):
		return false
	var q := PhysicsRayQueryParameters3D.create(cam.global_position, p, 0xFFFFFFFF)
	if me is CollisionObject3D:
		q.exclude = [me.get_rid()]
	var hit := cam.get_world_3d().direct_space_state.intersect_ray(q)
	if hit.is_empty():
		return true
	return node != null and (hit.collider == node or node.is_ancestor_of(hit.collider) or hit.collider.is_ancestor_of(node)) or hit.position.distance_to(p) < 0.35


func _speed() -> Vector3:
	if "velocity" in me:
		return me.velocity
	if "linear_velocity" in me:
		return me.linear_velocity
	return Vector3.ZERO


## The first thing one would go for now, made whole: target, next step on the way, metres left.
func want() -> Dictionary:
	var all: Array = game.wants() if game else []
	if errand and is_instance_valid(me):
		all = [errand] if not errand.at is Object or is_instance_valid(errand.at) else all
	if all.is_empty() or not is_instance_valid(me):
		return {}
	var w: Dictionary = all[0]
	var at = w.get("at", me)
	if at is Object and not is_instance_valid(at):
		return {}
	var goal: Vector3 = at.global_position if at is Node3D else at
	var looking := false
	if (w.get("hidden", false) or search and spots and not errand) and at is Node3D:
		for t in things:
			if t.node == at and not t.seen:
				looking = true
				if teacher.copy and at.is_visible_in_tree():  # to have it in sight counts as finding it, in the copies too
					var cam := get_viewport().get_camera_3d()
					if cam and sees(cam, at.global_position + Vector3(0, 0.5 * t.size.y, 0), at):
						t.seen = true
						looking = false
	if teacher.copy and spots:
		_stand()
	var path := _path(goal, looking)
	var left: float = maxf(0.0, path.left - w.get("radius", 0.5))
	if w.has("far") and not looking:
		left = w.far.call() + (path.left - me.global_position.distance_to(goal) if path.steps > 1 else 0.0)
	return {"what": w.get("what", "") + ("?" + path.to if looking else ""), "verb": w.get("verb", "go"), "whole": w.has("far") and not looking, "at": at, "goal": goal, "next": path.next, "left": left, "press": w.get("press", ""), "looking": looking, "how": path.how, "way": path.way}


## How to get there over the places and the ways between them: what to go for next, metres still to go, how many more places, how the next stretch is gone.
func _path(goal: Vector3, looking: bool) -> Dictionary:
	var p := me.global_position
	if spots.is_empty():
		return {"next": goal, "left": _gap(p, goal), "steps": 1, "how": "walk", "to": "", "way": [goal]}
	var near := _near(p)
	var a := here if here and _gap(p, spots[here].pos) < 2.5 * _gap(p, spots[near].pos) + 3.0 else near
	var b := ""
	if looking:  # not seen yet: the nearest place one has not been to
		var cost: Dictionary = _spread(a, false).left
		for k in cost:
			if not spots[k].been and (b == "" or cost[k] < cost[b]):
				b = k
		if b:
			goal = spots[b].pos
	if b == "":
		b = _near(goal)
	var ways := _spread(b, true)
	if b == a or b == near and ways.how.has(a) and ways.by[a] == b or not ways.left.has(a):
		return {"next": goal, "left": _gap(p, goal), "steps": 1, "how": "walk", "to": b, "way": [goal]}
	var first := ""
	var least := 1e9
	var how := "walk"
	for e in spots[a].roads:  # whichever of the places next to this one is the shortest way from where one stands
		if not ways.left.has(e.to) or e.open.is_valid() and not e.open.call() or ways.left[e.to] >= ways.left[a]:
			continue
		var c: float = _gap(p, spots[e.to].pos) + ways.left[e.to]
		if c < least:
			least = c
			first = e.to
			how = e.how
	var end: Vector3 = spots[b].pos
	if first == "" or first == b and not looking and _gap(p, goal) + _gap(goal, end) < 1.15 * _gap(p, end) + 1.0:  # the goal lies before the next place: straight there, so that what is left never jumps
		return {"next": goal, "left": _gap(p, goal), "steps": 1, "how": how if first else "walk", "to": b, "way": [goal]}
	var way := []  # all the places on the way, for whoever has to say where it leads
	var k := first
	while k and way.size() < (6 if teacher.copy else 14):
		way.append(spots[k].pos)
		k = ways.by.get(k, "")
	return {"next": spots[first].pos, "left": least + (0.0 if looking else _gap(spots[b].pos, goal)), "steps": 2, "how": how, "to": b, "way": way + [goal]}


var before := PackedFloat32Array()  # what is pressed before a life begins that does not begin at the beginning
var yes_then := [4, 5]
var _spreads := {}


## From one place over all open ways: metres to every other place (back: from every other place to it). Worked out anew every second, for doors open and shut.
func _spread(a: String, back: bool) -> Dictionary:
	var key := a + (" back" if back else "")
	var old: Dictionary = _spreads.get(key, {})
	var lie := 0.0  # changes when a place moves, comes or goes, or a way is laid
	for k in spots:
		var q: Vector3 = spots[k].pos
		lie = fmod(lie * 1.7 + q.x * 1.37 + q.y * 2.11 + q.z * 3.77 + spots[k].roads.size(), 9973.0)
	if old and old.life == life and old.lie == lie and step - old.at < 10 and step >= old.at:
		return old
	var roads := {}
	for k in spots:
		for e in spots[k].roads:
			if not e.open.is_valid() or e.open.call():
				var from: String = e.to if back else k
				if not roads.has(from):
					roads[from] = []
				roads[from].append([k if back else e.to, _gap(spots[k].pos, spots[e.to].pos), e.how])
	var left := {a: 0.0}
	var how := {}
	var by := {}
	var open := {a: 0.0}
	while open:
		var k := ""
		var c := 1e9
		for o in open:
			if open[o] < c:
				c = open[o]
				k = o
		open.erase(k)
		for e in roads.get(k, []):
			var d: float = c + e[1]
			if d < left.get(e[0], 1e9):
				left[e[0]] = d
				how[e[0]] = e[2]
				by[e[0]] = k
				open[e[0]] = d
	_spreads[key] = {"life": life, "at": step, "lie": lie, "left": left, "how": how, "by": by}
	return _spreads[key]


func _gap(p: Vector3, q: Vector3) -> float:
	var d := q - p
	return Vector2(Vector2(d.x, d.z).length(), 1.5 * d.y).length()


func _near(p: Vector3) -> String:
	var best := ""
	var far := 1e9
	for k in spots:
		var d: Vector3 = spots[k].pos - p
		var c := Vector2(Vector2(d.x, d.z).length(), 4.0 * d.y).length()
		if c < far:
			far = c
			best = k
	return best


func _show() -> void:
	var cam := get_viewport().get_camera_3d()
	if cam and depth:
		if cam.compositor == null:
			cam.compositor = Compositor.new()
		if depth not in cam.compositor.compositor_effects:
			cam.compositor.compositor_effects = cam.compositor.compositor_effects + [depth]
	RenderingServer.force_draw(false, EVERY / 60.0)
	var im := get_viewport().get_texture().get_image()
	if im.get_format() != Image.FORMAT_RGBA8:
		im.convert(Image.FORMAT_RGBA8)
	host.put(FRAME, im.get_data())
	if cam and depth:
		host.put(DEPTH, depth.read())
	host.put_floats(TRUTH, truth(cam))


func truth(cam: Camera3D) -> PackedFloat32Array:
	var o := PackedFloat32Array()
	o.resize(2048)
	o[0] = step
	o[1] = life
	o[2] = ended
	o[3] = progress
	o[4] = health
	o[5] = now.gain + (0.001 if step_done > 0 else 0.0)  # a step on the way feels like coming forward, too
	o[6] = now.hurt
	o[7] = now.died
	o[8] = _hash()
	o[9] = now.treat
	o[10] = top
	if cam:
		var t := cam.global_transform
		for i in 3:
			for j in 3:
				o[16 + 3 * i + j] = t.basis[i][j]
			o[25 + i] = t.origin[i]
		o[28] = cam.fov
		o[29] = cam.near
		o[30] = cam.far
		o[31] = cam.projection
	if is_instance_valid(me) and me.is_inside_tree():
		var v := _speed()
		var f := -me.global_basis.z
		for i in 3:
			o[32 + i] = me.global_position[i]
			o[35 + i] = v[i]
		o[38] = atan2(-f.x, -f.z)
		o[39] = float(me.is_on_floor()) if me.has_method("is_on_floor") else 1.0
		o[40] = tall
		o[41] = 1.0
	o[42] = float(talk != null and talk.up)  # a speech box holds everything still
	var w := want()
	if w:
		o[48] = 1.0
		o[49] = hash(w.verb) & 0xFFFFFF
		for i in 3:
			o[50 + i] = w.goal[i]
			o[53 + i] = w.next[i]
		o[56] = w.left
		o[57] = float(w.looking)
		o[58] = PAD.find(w.press)
		o[64] = w.way.size()
		for j in w.way.size():
			for i in 3:
				o[65 + 3 * j + i] = w.way[j][i]
		for t in things:
			if t.node is Node3D and w.at is Node3D and t.node == w.at:
				o[59] = t.id
				for i in 3:
					o[60 + i] = t.size[i]
	_text(WISH, JSON.stringify({"what": w.get("what", ""), "verb": w.get("verb", ""), "press": w.get("press", "")}).to_utf8_buffer())
	var names := {}
	for t in things.slice(0, 120):
		if t.visible:
			names[str(hash(t.kind) & 0xFFFFFF)] = t.kind
	if step % 10 == 0 or step < 2:
		_stock(cam, names)
	elif step % 10 == 1:
		host.put_floats(STOCK, PackedFloat32Array([0.0]))
	_text(NAMES, JSON.stringify(names).to_utf8_buffer())
	var i := 112
	for t in things.slice(0, 120):
		var p: Vector3 = t.node.global_position
		o[i] = t.id
		o[i + 1] = hash(t.kind) & 0xFFFFFF
		for j in 3:
			o[i + 2 + j] = p[j]
			o[i + 5 + j] = (p[j] - t.was[j]) * 60.0 / EVERY
			o[i + 8 + j] = t.size[j]
		o[i + 11] = float(t.visible)
		o[i + 12] = float(t.seen)
		o[i + 13] = float(t.good)
		o[i + 14] = float(t.hurts)
		o[i + 15] = float(t.use)
		t.was = p
		i += 16
	o[11] = (i - 112) / 16
	return o


## The biggest things out of the library that are in the picture, with their names.
func _stock(cam: Camera3D, names: Dictionary) -> void:
	var all := []
	var known := {}
	for t in things:
		known[t.node] = true
	for n: Node3D in get_tree().get_nodes_in_group("lib"):
		if cam == null or known.has(n) or known.has(n.get_parent()) or not n.is_visible_in_tree():
			continue
		var far := cam.global_position.distance_to(n.global_position)
		if far > 45.0 or far < 0.5:
			continue
		var e: Dictionary = n.get_meta("entry", {})
		var size: Vector3 = Vector3(e.size[0], e.size[1], e.size[2]) * float(n.get_meta("k")) * n.global_basis.get_scale() if e else Vector3.ZERO
		if maxf(size.x, maxf(size.y, size.z)) / far < 0.04 or not cam.is_position_in_frustum(n.global_position + Vector3(0, size.y / 2, 0)):
			continue
		all.append([size.length() / far, n, size, str(e.what)])
	all.sort_custom(func(a, b): return a[0] > b[0])
	var o := PackedFloat32Array([mini(all.size(), 60), 0, 0, 0, 0, 0, 0, 0])
	for a in all.slice(0, 60):
		var p: Vector3 = a[1].global_position
		names[str(hash(a[3]) & 0xFFFFFF)] = a[3]
		o.append_array([hash(a[3]) & 0xFFFFFF, 0.0, p.x, p.y, p.z, a[2].x, a[2].y, a[2].z])
	host.put_floats(STOCK, o)


func where() -> PackedFloat32Array:
	var p := me.global_position if is_instance_valid(me) and me.is_inside_tree() else Vector3.ZERO
	var o := PackedFloat32Array([progress, health, deaths, ended, p.x, p.y, p.z, mini(things.size(), 90)])
	for t in things.slice(0, 90):
		o.append_array([t.id, t.node.global_position.x, t.node.global_position.y, t.node.global_position.z])
	o.append(steps_done)
	return o


func _hash() -> float:
	var a := [progress, health, deaths, ended]
	if is_instance_valid(me) and me.is_inside_tree():
		a.append(me.global_position)
	for t in things:
		a.append(t.node.global_position)
	return hash(a) & 0xFFFFFF


func _note(what: String, much: float, why: String) -> void:
	if teacher.copy:
		return
	lines.append({"step": step, "what": what, "much": much, "why": why})
	if role == "human":
		print("%s %.2f %s" % [what, much, why])


func _text(at: int, t: PackedByteArray) -> void:
	var b := PackedByteArray()
	b.resize(4)
	b.encode_u32(0, mini(t.size(), 24000))
	host.put(at, b + t.slice(0, {TEXT: 24000, NAMES: 8000}.get(at, 4000)))


## The teacher plays by itself without pictures: can this game be won, by whom, how long does it take?
func _alone() -> void:
	measure()
	if solo.is_empty():
		solo = {"t": host.wall(), "plan": PackedFloat32Array(), "at": 0, "tries": int(args.get("copies", "24")), "hold": int(args.get("hold", "3")), "last": float(args.get("minutes", "3")) * 600.0, "r": RandomNumberGenerator.new(), "way": [], "pads": PackedFloat32Array()}
	if step == 5:
		solo.loose = get_tree().root.find_children("*", "RigidBody3D", true, false).map(func(b): return [b, b.global_position])
	var late: bool = host.wall() - solo.t > float(args.get("clock", "1e9"))  # the machine is busy: say how far it came
	if ended or step >= solo.last or late:
		var loose: Array = solo.get("loose", []).filter(func(b): return is_instance_valid(b[0]))
		var out := {"game": games[0], "seed": int(args.get("seed", "1")), "end": ["time ran out", "lost", "won"][ended], "progress": snappedf(progress, 0.001), "seconds": step / 10.0, "deaths": deaths, "notes": lines, "way": solo.way,
			"did": done, "lost": lost, "late": late, "loose": loose.size(), "moved": loose.filter(func(b): return b[0].is_inside_tree() and b[0].global_position.distance_to(b[1]) > 0.4).size()}
		print("RESULT ", JSON.stringify(out))
		if args.has("keep"):  # all that was pressed: others may begin where this one came to (yard/ways.py)
			FileAccess.open(args.keep, FileAccess.WRITE).store_buffer(solo.pads.to_byte_array())
		host.finish(0)
		return
	if step % 10 == 0 and is_instance_valid(me):
		var w := want()
		solo.way.append([snappedf(me.global_position.x, 0.1), snappedf(me.global_position.y, 0.1), snappedf(me.global_position.z, 0.1), w.get("what", ""), snappedf(w.get("left", -1.0), 0.1)])
	var p := PackedFloat32Array()
	p.resize(PAD.size())
	match args.get("by", "teacher"):
		"teacher":
			if solo.at % solo.hold == 0:
				solo.plan = teacher.search(solo.tries, PackedFloat32Array())
				if teacher.copy:
					teacher.copy_step()
					return
				solo.at = 0
			p = solo.plan.slice(4 + solo.at * PAD.size(), 4 + (solo.at + 1) * PAD.size())
		"chance":
			if step % 5 == 0:
				for i in 2:
					p[i] = solo.r.randf_range(-1, 1)
				for k in card.get("buttons", {}):
					p[PAD.find(k)] = float(solo.r.randf() < 0.2)
			else:
				p = pad
	solo.at += 1
	solo.pads.append_array(p)
	now = {"gain": 0.0, "treat": 0.0, "hurt": 0.0, "died": 0}
	go(p)
