extends RefCounted
## EVERYTHING ONE CAN DO SOMETHING WITH: the four fuses and the eight ways they may be hidden, drawers with this and that, hiding places, the note, the fuse box, the lift.
## Each hiding way returns {"i": colour, "room", "hint", "want": func -> what to do next for it}.

const Plan := preload("plan.gd")
const Heap := preload("heap.gd")
const Mats := preload("mats.gd")
const Use := preload("use.gd")
const NAMES := ["red", "blue", "green", "yellow"]
const PIN := Color(0.86, 0.8, 0.64)

var g
var rm
var p: Plan
var r: RandomNumberGenerator


func _init(game, rooms, chance: RandomNumberGenerator) -> void:
	g = game
	rm = rooms
	p = game.plan
	r = chance


func use(at: Vector3, m: Dictionary, says: Callable, does: Callable, reach := 1.8) -> Node3D:
	var u := Use.new()
	u.position = at
	u.room = m.id
	u.l = m.l
	u.says = says
	u.does = does
	u.reach = reach
	g.add_child(u)
	g.uses.append(u)
	return u


func _box(m: Dictionary, at: Transform3D, middle: Vector3, size: Vector3) -> void:
	g.house.hard_box(m.l, at * middle, size, at.basis)


func _show(m: Dictionary, h, at: Transform3D, shadow := true) -> Node3D:
	if Heap.blind:
		return null
	var n: MeshInstance3D = h.node(Mats.of)
	n.transform = at
	if not shadow:
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	g.show_in(m, n)
	return n


# ---- the fuses ---------------------------------------------------------------------------------------------------------------
func fuse_look(i: int) -> Node3D:
	var h := Heap.new()
	h.turned("brass", Vector3(0, -0.085, 0), [[0.0, 0.0], [0.03, 0.0], [0.034, 0.008], [0.034, 0.035], [0.03, 0.04]], 14)
	h.turned("white", Vector3(0, -0.045, 0), [[0.027, 0.0], [0.027, 0.09]], 14, Color(0.9, 0.88, 0.82))
	h.turned("brass", Vector3(0, 0.045, 0), [[0.03, 0.0], [0.034, 0.005], [0.034, 0.032], [0.03, 0.04], [0.0, 0.04]], 14)
	var n := Node3D.new()
	n.add_child(h.node(Mats.of))
	var b := Heap.new()
	b.turned("x", Vector3(0, -0.026, 0), [[0.0275, 0.0], [0.0285, 0.002], [0.0285, 0.05], [0.0275, 0.052]], 14)
	n.add_child(b.node(func(_k): return Mats.shining(g.COLOURS[i], 1.6)))
	return n


func fuse(i: int, at: Vector3, m: Dictionary, lying := true) -> RigidBody3D:
	var b := RigidBody3D.new()
	b.mass = 0.4
	b.freeze = true
	b.collision_layer = 0
	b.collision_mask = 1 | 8
	var c := CollisionShape3D.new()
	var s := CylinderShape3D.new()
	s.radius = 0.034
	s.height = 0.17
	c.shape = s
	b.add_child(c)
	b.position = at
	b.rotation = Vector3(0, r.randf() * TAU, PI / 2) if lying else Vector3.ZERO
	b.name = "Fuse_" + NAMES[i]
	if not Heap.blind:
		b.add_child(fuse_look(i))
		var l := OmniLight3D.new()
		l.light_color = g.COLOURS[i]
		l.light_energy = 0.35
		l.omni_range = 1.1
		l.shadow_enabled = false
		b.add_child(l)
	g.add_child(b)
	var f := {"i": i, "body": b, "state": 0, "free": false, "room": m, "at": at}
	g.fuses[i] = f
	f.use = use(at, m, func(): return "Take the %s fuse" % NAMES[i] if f.free and f.state == 0 else "", func(): _take_fuse(f), 1.9)
	Yard.thing(b, NAMES[i] + " fuse", {"good": true, "use": true, "size": Vector3(0.1, 0.17, 0.1)})
	return b


func _take_fuse(f: Dictionary) -> void:
	f.state = 1
	g.pocket.append(f.i)
	f.body.visible = false
	Yard.did("take")
	Yard.did("find hidden")
	Yard.gain(0.13, NAMES[f.i] + " fuse found")
	var left: int = 4 - g.pocket.size() - g.set_in
	g.screen.say("The %s fuse!  %s" % [NAMES[f.i], "%d to go." % left if left else "That is all four. Down to the fuse box!"], 4.0)
	g.solved(f.i)


## What is still to do as a want: steps are [node or place, metres one may be off], the first one now; the ways between them count.
func steps(what: String, verb: String, list: Array, more := 0.0) -> Dictionary:
	return g.want_steps(what, verb, list, more)


func _name(i: int) -> String:
	return NAMES[i] + " fuse"


func small(kind: String, at: Vector3, m: Dictionary, turn := 0.0) -> Dictionary:
	var o := {"kind": kind, "taken": false, "m": m}
	var n: Node3D = null
	if not Heap.blind:
		match kind:
			"bulb":
				var h := Heap.new()
				h.turned("brass", Vector3.ZERO, [[0.0, 0.0], [0.014, 0.0], [0.014, 0.03]], 10)
				h.ball("glow", Vector3(0, 0.055, 0), 0.028, Color(0.75, 0.88, 1.0))
				n = h.node(Mats.of)
			"bottle":
				n = Node3D.new()
				var b: Node3D = g.Me.bottle_look()
				b.position.y = 0.12
				n.add_child(b)
			"bandage":
				var h := Heap.new()
				h.turned("linen_l", Vector3(-0.05, 0.03, 0), [[0.0, 0.0], [0.03, 0.0], [0.03, 0.09], [0.0, 0.09]], 12, Color(0.95, 0.92, 0.85), Vector3.RIGHT)
				h.box("paint", Vector3(0, 0.061, 0), Vector3(0.05, 0.003, 0.014), Color(0.8, 0.1, 0.08))
				h.box("paint", Vector3(0, 0.061, 0), Vector3(0.014, 0.0031, 0.05), Color(0.8, 0.1, 0.08))
				n = h.node(Mats.of)
		n.position = at
		n.rotation.y = turn
		g.show_in(m, n)
	o.node = n
	o.use = use(at + Vector3(0, 0.05, 0), m, func(): return "" if o.taken else "Take the " + {"bulb": "flash bulb", "bottle": "bottle", "bandage": "bandage"}[kind], func(): _pocket(o))
	return o


func _pocket(o: Dictionary) -> void:
	o.taken = true
	Yard.did("take")
	if o.node:
		o.node.visible = false
	match o.kind:
		"bulb":
			g.bulbs = mini(g.bulbs + 1, 4)
			g.screen.say("A flash bulb for the camera")
		"bottle":
			g.bottles = mini(g.bottles + 1, 3)
			g.screen.say("A bottle. Breaking glass draws it away")
		"bandage":
			if Yard.health < 0.95:
				if Yard.health < 0.5:
					Yard.did("heal in danger")
				Yard.heal(0.45, "bandage")
				g.screen.say("Bandaged")
			else:
				g.screen.say("Bandaged, just in case")
	Yard.treat(o.kind)


# ---- 1: drawers ---------------------------------------------------------------------------------------------------------------
const CHEST := Vector3(0.98, 0.95, 0.5)


## A chest of three drawers. inside: what lies in each ("" nothing, "fuse 2", "bulb", "bottle", "bandage", "key"), from below.
func drawers(m: Dictionary, inside: Array, opts := {}) -> Dictionary:
	opts["used"] = true
	var o: Dictionary = rm.place(m, CHEST, "wall", opts)
	if o.is_empty():
		return {}
	var at: Transform3D = o.at
	var s := CHEST
	_box(m, at, Vector3(0, s.y / 2, 0), s)
	var wood := Color(0.68, 0.6, 0.55) * r.randf_range(0.8, 1.15)
	wood.a = 1
	var h := Heap.new()
	for x in [-1.0, 1.0]:
		h.block("oak_l", Vector3(x * (s.x / 2 - 0.015), 0.5, 0), Vector3(0.03, 0.82, s.z), 0.005, wood)
		h.block("oak_l", Vector3(x * (s.x / 2 - 0.05), 0.045, -s.z / 2 + 0.06), Vector3(0.09, 0.09, 0.09), 0.02, wood * 0.8)
		h.block("oak_l", Vector3(x * (s.x / 2 - 0.05), 0.045, s.z / 2 - 0.06), Vector3(0.09, 0.09, 0.09), 0.02, wood * 0.8)
	h.block("oak_l", Vector3(0, s.y - 0.02, 0), Vector3(s.x + 0.05, 0.04, s.z + 0.04), 0.012, wood * 1.1)
	h.block("oak_l", Vector3(0, 0.1, 0), Vector3(s.x, 0.03, s.z), 0.005, wood)
	h.box("oak_l", Vector3(0, 0.5, s.z / 2 - 0.01), Vector3(s.x - 0.04, 0.82, 0.015), wood * 0.5)
	for i in 2:
		h.box("oak_l", Vector3(0, 0.115 + 0.266 * (i + 1), 0), Vector3(s.x - 0.05, 0.016, s.z - 0.02), wood * 0.7)
	_show(m, h, at)
	var chest := {"at": at, "room": m, "trays": [], "front": o.front}
	for i in 3:
		var y := 0.125 + 0.266 * i
		var t := {"open": false, "holds": inside[i], "i": i}
		var b := Heap.new()
		b.panels("oak_l", -0.455, 0.0, 0.455, 0.246, -s.z / 2 + 0.005, -1.0, [[-0.4, 0.045, 0.4, 0.2]], 0.01, wood * 1.05)
		b.box("oak_l", Vector3(0, 0.123, -s.z / 2 + 0.018), Vector3(0.91, 0.246, 0.024), wood * 0.9, "n")
		b.box("plain_l", Vector3(0, 0.02, 0.0), Vector3(0.87, 0.014, s.z - 0.08), Color(0.7, 0.62, 0.5))
		for x in [-1.0, 1.0]:
			b.box("plain_l", Vector3(x * 0.43, 0.09, 0.0), Vector3(0.014, 0.15, s.z - 0.08), Color(0.7, 0.62, 0.5))
			b.turned("brass", Vector3(x * 0.22, 0.12, -s.z / 2 + 0.004), [[0.0, 0.0], [0.009, 0.0], [0.009, 0.014], [0.02, 0.02], [0.02, 0.03], [0.0, 0.034]], 10, Color.WHITE, Vector3.FORWARD)
		b.box("plain_l", Vector3(0, 0.09, s.z / 2 - 0.05), Vector3(0.87, 0.15, 0.014), Color(0.7, 0.62, 0.5))
		var n := Node3D.new()
		n.transform = at * Transform3D(Basis(), Vector3(0, y, 0))
		g.show_in(m, n)
		if not Heap.blind:
			n.add_child(b.node(Mats.of))
		t.node = n
		var where := at * Vector3(0, y + 0.06, -s.z / 2 - 0.16)
		if t.holds.begins_with("fuse"):
			var k := int(t.holds.split(" ")[1])
			fuse(k, at * Vector3(r.randf_range(-0.2, 0.2), y + 0.07, 0.0), m)
			t.fuse = g.fuses[k]
		elif t.holds.begins_with("key"):
			pass
		t.use = use(at * Vector3(0, y + 0.13, -s.z / 2), m, func(): return "" if t.open else "Open the drawer", func(): _pull(chest, t, where))
		chest.trays.append(t)
	g.chests.append(chest)
	return chest


func _pull(chest: Dictionary, t: Dictionary, where: Vector3) -> void:
	t.open = true
	Yard.did("open drawer")
	var at: Transform3D = chest.at
	var by: Vector3 = at.basis * Vector3(0, 0, -0.3)
	g.glide(t.node, t.node.position + by, 0.35)
	g.noise(where, 2.5, "a drawer", null)
	var h: String = t.holds
	if h.begins_with("fuse"):
		var f: Dictionary = t.fuse
		g.glide(f.body, f.body.position + by, 0.35)
		f.use.position += by
		f.free = true
	elif h.begins_with("key"):
		var k: Dictionary = key(h.substr(4), where, chest.room, true)
		k.free = true
	elif h:
		small(h, where - Vector3(0, 0.04, 0), chest.room, r.randf() * TAU)
	else:
		g.screen.say("Nothing", 1.2)


func in_drawer(i: int, m: Dictionary) -> Dictionary:
	var k := r.randi() % 3
	var inside := ["", "", ""]
	inside[k] = "fuse %d" % i
	if r.randf() < 0.6:
		inside[(k + 1) % 3] = ["bulb", "bandage"][r.randi() % 2]
	var c := drawers(m, inside)
	if c.is_empty():
		return {}
	var f: Dictionary = g.fuses[i]
	return {"i": i, "room": m, "kind": "drawer", "hint": "in a drawer in the " + p.place_of(m), "want": func():
		return steps(_name(i), "take", [[f.use, 1.2]]) if f.free else steps(_name(i), "open the drawer", [[c.trays[k].use, 1.2], [f.use, 1.2]])}


# ---- 2: a locked room ----------------------------------------------------------------------------------------------------------
const KEYS := {"brass key": Color(1.0, 0.8, 0.4), "iron key": Color(0.62, 0.64, 0.7)}


func key_look(name_: String) -> Node3D:
	var h := Heap.new()
	var c: Color = KEYS.get(name_, Color.WHITE)
	var stuff := "brass" if name_ == "brass key" else "steel"
	for i in 12:
		var a := TAU * i / 12
		var b := TAU * (i + 1) / 12
		h.rod(stuff, Vector3(cos(a) * 0.032, 0.05 + sin(a) * 0.032, 0), Vector3(cos(b) * 0.032, 0.05 + sin(b) * 0.032, 0), 0.0075, c, 6)
	h.rod(stuff, Vector3(0, 0.02, 0), Vector3(0, -0.1, 0), 0.0085, c, 8)
	h.block(stuff, Vector3(0.022, -0.085, 0), Vector3(0.034, 0.012, 0.008), 0.002, c)
	h.block(stuff, Vector3(0.018, -0.062, 0), Vector3(0.026, 0.012, 0.008), 0.002, c)
	h.turned(stuff, Vector3(0, 0.012, 0), [[0.0, 0.0], [0.014, 0.0], [0.014, 0.012], [0.0, 0.012]], 10, c)
	return h.node(Mats.of)


func key(name_: String, at: Vector3, m: Dictionary, lying := false) -> Dictionary:
	var o := {"name": name_, "free": true, "taken": false, "at": at}
	var n := Node3D.new()
	n.position = at
	if not Heap.blind:
		var l := key_look(name_)
		l.rotation = Vector3(-PI / 2, at.x * 7.0, 0) if lying else Vector3.ZERO
		l.scale = Vector3.ONE * 1.25
		n.add_child(l)
		var li := OmniLight3D.new()
		li.light_color = Color(1.0, 0.85, 0.5)
		li.light_energy = 0.3
		li.omni_range = 0.9
		li.position = Vector3(0, 0.05, 0.05)
		n.add_child(li)
	g.show_in(m, n)
	o.node = n
	o.use = use(at, m, func(): return "" if o.taken or not o.free else "Take the " + name_, func(): _take_key(o))
	Yard.thing(n, name_, {"good": true, "use": true, "size": Vector3(0.1, 0.18, 0.05)})
	return o


func _take_key(o: Dictionary) -> void:
	o.taken = true
	g.keys[o.name] = true
	o.node.visible = false
	Yard.did("take")
	if o.name == "iron key":
		g.got_iron_key()
	else:
		Yard.treat(o.name)
		g.screen.say("A brass key. It fits a locked room", 3.5)


## A little board with a hook on the wall, something hangs on it.
func board(m: Dictionary, wide := 0.34, high := 1.42) -> Dictionary:
	var o: Dictionary = rm.place(m, Vector3(wide, 0.5, 0.06), "wall", {"high": high, "used": true, "tries": 90})
	if o.is_empty():
		return {}
	var h := Heap.new()
	h.block("oak_l", Vector3(0, 0, 0.01), Vector3(wide, 0.34, 0.025), 0.01, Color(0.6, 0.45, 0.36))
	h.rod("brass", Vector3(0, 0.1, 0.0), Vector3(0, 0.12, -0.035), 0.006)
	_show(m, h, o.at)
	return o


func locked(i: int, m: Dictionary, elsewhere: Array) -> Dictionary:
	var spot: Dictionary = {}
	var home := {}
	for e in elsewhere:
		spot = board(e)
		if spot:
			home = e
			break
	if spot.is_empty():
		return {}
	var s: Vector3 = rm.size("small table")
	var o: Dictionary = rm.place(m, s, "wall", {"used": true, "tries": 50})
	if o.is_empty():
		return {}
	rm.fixed("small table", o.at, m)
	rm.lamp("candle", (o.at as Transform3D) * Transform3D(Basis(), Vector3(-0.2, s.y, 0.12)), m)
	fuse(i, (o.at as Transform3D) * Vector3(0.05, s.y + 0.085, -0.08), m, false)
	var f: Dictionary = g.fuses[i]
	f.free = true
	for d in m.doors:
		d.lock = "brass key"
	var k := key("brass key", (spot.at as Transform3D) * Vector3(0, 0.03, -0.045), home)
	home.keeps = true
	var door: Dictionary = m.doors[0]
	return {"i": i, "room": m, "kind": "locked", "hint": "in the %s, behind a lock. The key: %s" % [p.place_of(m), p.place_of(home)], "marks": [[home, "key"]], "want": func():
		if not k.taken:
			return steps(_name(i), "take the key", [[k.use, 1.1], [f.use, 1.2]], 3.0)
		return steps(_name(i), "take", [[f.use, 1.2]], 3.0 if door.lock else 0.0)}


# ---- 3: the safe ----------------------------------------------------------------------------------------------------------------
func safe(i: int, m: Dictionary, elsewhere: Array) -> Dictionary:
	var o: Dictionary = rm.place(m, Vector3(0.9, 1.1, 0.2), "wall", {"high": 1.38, "used": true, "tries": 120})
	if o.is_empty():
		return {}
	var slip := {}
	var home := {}
	for e in elsewhere:
		slip = board(e, 0.3, 1.45)
		if slip:
			home = e
			break
	if slip.is_empty():
		return {}
	var at: Transform3D = o.at
	var code := [3 + r.randi() % 7, 0, 0]
	code[1] = (code[0] + r.randi_range(3, 7)) % 10
	code[2] = (code[1] + r.randi_range(3, 7)) % 10
	var s := {"at": at, "dial": 0.0, "no": 0, "done": 0, "code": code, "aside": false, "open": false, "known": false, "was": true, "rest": 9.0}
	var h := Heap.new()
	h.block("iron", Vector3(0, 0, 0.02), Vector3(0.5, 0.5, 0.16), 0.012, Color(1.6, 1.7, 1.7))
	_show(m, h, at)
	# its little door with the dial, hung on the right
	var leaf := Node3D.new()
	leaf.transform = at * Transform3D(Basis(), Vector3(0.2, 0, -0.065))
	g.show_in(m, leaf)
	var dial := Node3D.new()
	leaf.add_child(dial)
	dial.position = Vector3(-0.2, 0.0, -0.035)
	if not Heap.blind:
		var a := Heap.new()
		a.panels("steel", -0.4, -0.2, 0.0, 0.2, -0.02, -1.0, [[-0.37, -0.17, -0.03, 0.17]], 0.006, Color(0.5, 0.52, 0.52))
		a.box("steel", Vector3(-0.2, 0, -0.008), Vector3(0.4, 0.4, 0.022), Color(0.45, 0.47, 0.47), "n")
		a.box("glow", Vector3(-0.2, 0.092, -0.03), Vector3(0.012, 0.03, 0.004), Color(1.0, 0.35, 0.2))
		a.rod("brass", Vector3(-0.34, -0.12, -0.04), Vector3(-0.26, -0.12, -0.04), 0.01)
		leaf.add_child(a.node(Mats.of))
		var b := Heap.new()
		b.turned("black", Vector3.ZERO, [[0.0, 0.0], [0.075, 0.0], [0.075, 0.012], [0.03, 0.016], [0.026, 0.04], [0.0, 0.042]], 24, Color(1.5, 1.5, 1.6), Vector3.FORWARD)
		for k in 10:
			var q := TAU * k / 10
			b.box("glow", Vector3(sin(q) * 0.062, cos(q) * 0.062, -0.013), Vector3(0.006, 0.006, 0.003), Color(0.9, 0.9, 0.85))
		b.box("glow", Vector3(0, 0.05, -0.0135), Vector3(0.007, 0.034, 0.003), Color(1.0, 0.8, 0.3))
		dial.add_child(b.node(Mats.of))
	fuse(i, at * Vector3(0.0, -0.06, -0.09), m)
	var f: Dictionary = g.fuses[i]
	f.body.visible = false
	# the picture that hides it
	var pic := Node3D.new()
	pic.transform = at * Transform3D(Basis(), Vector3(0.42, -0.5, -0.12))
	g.show_in(m, pic)
	if not Heap.blind:
		var n: Node3D = rm.look("portrait")
		n.position = Vector3(-0.42, 0, 0)
		pic.add_child(n)
	s.pic = pic
	s.leaf = leaf
	s.dial_node = dial
	var here := at * Vector3(0, 0, -0.14)
	s.use = use(here, m, func():
		if s.open:
			return ""
		if not s.aside:
			return "Swing the picture aside"
		return "Turn the dial   [ %d ]   %s" % [s.no, "- ".repeat(s.done) + "?"], func():
		if not s.aside:
			s.aside = true
			Yard.did("find hidden")
			g.turn(pic, pic.rotation.y - 2.2, 0.6)
			g.screen.say("A safe! Three numbers open it", 3.0))
	s.f = f
	g.safes.append(s)
	# the numbers, somewhere else
	var note := slip.at as Transform3D
	var paper := Heap.new()
	paper.block("paint", Vector3(0, -0.01, -0.01), Vector3(0.2, 0.26, 0.004), 0.001, PIN)
	_show(home, paper, note)
	if not Heap.blind:
		var t := Label3D.new()
		t.text = "%d %d %d" % code
		t.font = Lib.font("caveat")
		t.font_size = 64
		t.pixel_size = 0.0011
		t.modulate = Color(0.12, 0.08, 0.05)
		t.outline_size = 0
		t.shaded = true
		t.transform = note * Transform3D(Basis(Vector3.UP, PI), Vector3(0, 0.0, -0.014))
		g.show_in(home, t)
	var u := use(note * Vector3(0, 0, -0.03), home, func(): return "" if s.known else "Read the slip of paper", func():
		s.known = true
		Yard.did("riddle")
		Yard.treat("numbers of the safe")
		g.memos["safe"] = "Safe:  %d - %d - %d" % code
		g.screen.say("Three numbers: %d - %d - %d" % code, 4.0))
	home.keeps = true
	return {"i": i, "room": m, "kind": "safe", "hint": "in a safe in the %s. Its numbers: %s" % [p.place_of(m), p.place_of(home)], "marks": [[home, "slip"]], "want": func():
		if not s.known:
			return steps(_name(i), "read the numbers", [[u, 1.1], [s.use, 1.0]], 12.0)
		if not s.open:
			var o_: Dictionary = steps(_name(i), "open the safe", [[s.use, 1.0]], (3.0 if not s.aside else 0.0) + 5.0 * (2 - s.done) + 0.45 * _turn_left(s) + 0.8 * (1.0 - clampf(s.rest / REST, 0.0, 1.0)))
			if s.aside and g._at_hand == s.use and _turn_left(s) > 0:
				o_.press = "x"
			return o_
		return steps(_name(i), "take", [[f.use, 1.1]])}


const REST := 0.35  # seconds the dial must rest on a number


## Numbers to go until the right one lies under the mark.
func _turn_left(s: Dictionary) -> int:
	return posmod(s.code[mini(s.done, 2)] - s.no, 10)


## Every press moves it on by one number, holding goes on and on; resting on the right number makes it click.
func turn_safe(s: Dictionary, dt: float, held: bool) -> void:
	s.rest += dt
	if held and (not s.was or s.rest > 0.27):
		s.no = (s.no + 1) % 10
		s.rest = 0.0
	s.was = held
	var off: float = fposmod(s.no * TAU / 10.0 - s.dial, TAU)
	s.dial = fposmod(s.dial + (minf(off, 6.0 * dt) if off < TAU - 0.01 else 0.0), TAU)
	if s.rest > REST and _turn_left(s) == 0:
		s.done += 1
		s.rest = 0.0
		Yard.did("turn knob")
		g.screen.say("click", 1.0)
		if s.done == 3:
			s.open = true
			Yard.did("code")
			g.turn(s.leaf, s.leaf.rotation.y + 1.9, 0.7)
			s.f.free = true
			s.f.body.visible = true
			g.memos.erase("safe")
			g.noise(s.at.origin, 4.0, "the safe", null)
	if s.dial_node and not Heap.blind:
		s.dial_node.rotation.z = s.dial


# ---- 4: wax on the stove ----------------------------------------------------------------------------------------------------------
func stove(m: Dictionary) -> Dictionary:
	if m.has("stove"):
		return m.stove
	var s: Vector3 = rm.size("stove")
	var o: Dictionary = rm.place(m, s, "wall", {"used": true, "tries": 60})
	if o.is_empty():
		return {}
	var at: Transform3D = o.at
	rm.fixed("stove", at, m)
	var st := {"at": at, "on": false, "wax": 0.0, "pot": false, "top": s.y, "room": m, "heat": 0.0}
	var pot := Heap.new()
	pot.turned("steel", Vector3.ZERO, [[0.0, 0.0], [0.13, 0.0], [0.14, 0.01], [0.14, 0.13], [0.146, 0.135], [0.134, 0.135], [0.13, 0.12], [0.13, 0.015], [0.0, 0.015]], 20, Color(0.75, 0.5, 0.36))
	for x in [-1.0, 1.0]:
		pot.rod("black", Vector3(x * 0.14, 0.1, -0.03), Vector3(x * 0.18, 0.1, -0.02), 0.008)
		pot.rod("black", Vector3(x * 0.18, 0.1, -0.02), Vector3(x * 0.18, 0.1, 0.03), 0.008)
		pot.rod("black", Vector3(x * 0.14, 0.1, 0.04), Vector3(x * 0.18, 0.1, 0.03), 0.008)
	st.pot_at = at * Vector3(-0.16, s.y + 0.012, 0.06)
	_show(m, pot, Transform3D(at.basis, st.pot_at))
	if not Heap.blind:
		var f: Node3D = Node3D.new()
		for k in 8:
			var x: Node3D = g.flame(0.03, Color(0.35, 0.55, 1.0))
			x.position = Vector3(sin(TAU * k / 8) * 0.1, -0.005, cos(TAU * k / 8) * 0.1)
			f.add_child(x)
		var li := OmniLight3D.new()
		li.light_color = Color(0.5, 0.6, 1.0)
		li.light_energy = 0.35
		li.omni_range = 1.8
		f.add_child(li)
		f.position = st.pot_at
		f.visible = false
		g.show_in(m, f)
		st.flame = f
	m.stove = st
	g.stoves.append(st)
	st.knob = use(at * Vector3(0.12, s.y - 0.1, -s.z / 2 - 0.02), m, func(): return "" if not st.pot and not st.on else ("Turn the gas off" if st.on else "Turn on the gas"), func():
		st.on = not st.on
		Yard.did("turn knob")
		g.noise(at.origin, 3.0, "the gas", null)
		if st.get("flame"):
			st.flame.visible = st.on)
	return st


func wax(i: int, m: Dictionary, kitchen: Dictionary) -> Dictionary:
	var st := stove(kitchen)
	if st.is_empty():
		return {}
	var b: Vector3 = rm.size("sideboard") if m.style.wall == "paper" else rm.size("barrel")
	var what := "sideboard" if m.style.wall == "paper" else "barrel"
	var o: Dictionary = rm.place(m, b, "wall", {"used": true, "tries": 60})
	if o.is_empty():
		return {}
	rm.fixed(what, o.at, m)
	var at: Vector3 = (o.at as Transform3D) * Vector3(0, b.y + 0.06, 0)
	fuse(i, at, m)
	var f: Dictionary = g.fuses[i]
	var block := RigidBody3D.new()
	block.mass = 1.2
	block.freeze = true
	block.collision_layer = 0
	block.collision_mask = 1 | 8
	var c := CollisionShape3D.new()
	var bs := BoxShape3D.new()
	bs.size = Vector3(0.19, 0.095, 0.105)
	c.shape = bs
	block.add_child(c)
	block.position = at
	block.name = "Wax"
	var w := {"state": 0, "body": block, "melt": 0.0}
	if not Heap.blind:
		var h := Heap.new()
		h.block("x", Vector3.ZERO, Vector3(0.19, 0.095, 0.105), 0.022)
		w.look = h.node(func(_k): return Mats.held.get_or_add("wax", _amber()))
		block.add_child(w.look)
		var e := fuse_look(i)  # its end looks out
		e.rotation = Vector3(0, 0, PI / 2)
		e.position = Vector3(-0.07, 0.015, 0.0)
		w.look.add_child(e)
	g.add_child(block)
	f.body.rotation = Vector3(0, 0, PI / 2)
	w.f = f
	st.w = w
	w.use = use(at, m, func(): return "Take the block of wax" if w.state == 0 and g.me.held.is_empty() else "", func():
		w.state = 1
		Yard.did("take")
		Yard.did("carry")
		g.me.hold("wax", block)
		g.screen.say("The %s fuse sits in the wax. Something hot would free it" % NAMES[i], 4.5))
	w.pot = use(st.pot_at + Vector3(0, 0.12, 0), kitchen, func():
		if w.state == 1:
			return "Lay the wax into the pot"
		if w.state == 2 and w.melt >= 1.0:
			return "Fish out the fuse"
		return "", func():
		if w.state == 1:
			w.state = 2
			st.pot = true
			g.me.hold("")
			block.position = st.pot_at + Vector3(0, 0.08, 0)
			f.body.position = block.position
			f.body.visible = true
			Yard.did("put down")
			Yard.did("come back with it")
		elif w.melt >= 1.0:
			w.state = 3
			Yard.did("cook")
			if st.on and w.melt > 3.2:
				Yard.hurt(0.05, "hot wax")
			f.free = true
			_take_fuse(f))
	g.wax = w
	w.st = st
	return {"i": i, "room": m, "kind": "wax", "hint": "in a block of wax: %s. Melt it on the kitchen stove" % p.place_of(m), "marks": [[kitchen, "stove"]], "want": func():
		if w.state == 0:
			return steps(_name(i), "take the wax", [[w.use, 1.1], [w.pot, 1.0]], 16.0)
		if w.state == 1:
			return steps(_name(i), "melt the wax", [[w.pot, 1.0]], 13.0)
		if not st.on and w.melt < 1.0:
			return steps(_name(i), "light the stove", [[st.knob, 1.0]], 10.0 - 6.0 * w.melt)
		if w.melt < 1.0:
			return steps(_name(i), "wait until it melts", [[w.pot, 1.2]], 1.5 + 6.0 * (1.0 - w.melt))
		return steps(_name(i), "fish it out", [[w.pot, 1.0]], 0.5)}


func _amber() -> Material:
	var s := Mats.plain()
	s.albedo_color = Color(0.86, 0.68, 0.36)
	s.roughness = 0.42
	s.emission = Color(0.07, 0.04, 0.01)
	return s


# ---- 5: the bath --------------------------------------------------------------------------------------------------------------------
func bath(i: int, m: Dictionary) -> Dictionary:
	var s: Vector3 = rm.size("tub")
	var o: Dictionary = rm.place(m, s, "wall", {"used": true, "tries": 70})
	if o.is_empty():
		return {}
	var at: Transform3D = o.at
	rm.fixed("tub", at, m)
	fuse(i, at * Vector3(0.12, 0.2, 0.0), m)
	var f: Dictionary = g.fuses[i]
	var w := {"level": 1.0, "drain": false, "i": i}
	if not Heap.blind:
		var h := Heap.new()
		var a := Vector2(s.x * 0.42, s.z * 0.36)
		var hub := Vector3.ZERO
		for k in 20:
			var u := TAU * k / 20
			var v := TAU * (k + 1) / 20
			var e := func(q: float) -> Vector3: return Vector3(signf(cos(q)) * pow(absf(cos(q)), 0.6) * a.x, 0, signf(sin(q)) * pow(absf(sin(q)), 0.6) * a.y)
			h.quad("water", hub, e.call(u), e.call(v), hub, Vector3.UP)
		w.node = h.node(Mats.of)
		w.node.transform = at * Transform3D(Basis(), Vector3(0, s.y * 0.8, 0))
		w.node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		g.show_in(m, w.node)
	w.top = (at * Vector3(0, s.y * 0.8, 0)).y
	w.low = (at * Vector3(0, 0.12, 0)).y
	g.baths.append(w)
	var side := -1.0 if r.randf() < 0.5 else 1.0
	w.f = f
	w.use = use(at * Vector3(side * s.x * 0.36, s.y + 0.05, -s.z * 0.2), m, func(): return "" if w.drain else "Pull the plug", func():
		w.drain = true
		Yard.did("raise water")
		g.noise(at.origin, 7.0, "gurgling water", null)
		g.screen.say("The black water runs off...", 3.0))
	return {"i": i, "room": m, "kind": "bath", "hint": "under black water in the " + p.place_of(m), "want": func():
		if not w.drain:
			return steps(_name(i), "pull the plug", [[w.use, 1.1], [f.use, 1.1]], 5.0)
		if not f.free:
			return steps(_name(i), "wait for the water", [[f.use, 1.3]], 1.0 + 4.0 * w.level)
		return steps(_name(i), "take", [[f.use, 1.3]])}


# ---- 6: boards ----------------------------------------------------------------------------------------------------------------------
func boarded(i: int, m: Dictionary, elsewhere: Array) -> Dictionary:
	var s := Vector3(1.05, 1.95, 0.46)
	var o: Dictionary = rm.place(m, s, "wall", {"used": true, "tries": 80})
	if o.is_empty():
		return {}
	var bar := {}
	var home := {}
	for e in elsewhere:
		bar = rm.place(e, Vector3(0.3, 0.7, 0.2), "wall", {"used": true, "tries": 40})
		if bar:
			home = e
			break
	if bar.is_empty():
		return {}
	var at: Transform3D = o.at
	_box(m, at, Vector3(0, s.y / 2, 0), s)
	var h := Heap.new()
	var wood := Color(0.62, 0.5, 0.42)
	for x in [-1.0, 1.0]:
		h.block("oak_l", Vector3(x * (s.x / 2 - 0.02), s.y / 2, 0), Vector3(0.04, s.y, s.z), 0.006, wood)
	h.block("oak_l", Vector3(0, s.y - 0.02, 0), Vector3(s.x + 0.06, 0.05, s.z + 0.05), 0.012, wood)
	for y in [0.06, 0.62, 1.2]:
		h.block("oak_l", Vector3(0, y, 0.01), Vector3(s.x - 0.06, 0.03, s.z - 0.03), 0.004, wood * 0.85)
	h.box("oak_l", Vector3(0, s.y / 2, s.z / 2 - 0.01), Vector3(s.x - 0.05, s.y - 0.05, 0.015), wood * 0.55)
	_show(m, h, at)
	rm.seen("jug", at * Transform3D(Basis(), Vector3(-0.25, 0.64, 0.03)), m)
	rm.seen("goblet", at * Transform3D(Basis(), Vector3(0.25, 1.215, 0.0)), m)
	fuse(i, at * Vector3(0.1, 1.29, 0.0), m, false)
	var f: Dictionary = g.fuses[i]
	var b := {"left": 3, "planks": [], "at": at}
	for k in 3:
		var pl := RigidBody3D.new()
		pl.mass = 3.0
		pl.freeze = true
		pl.collision_layer = 8
		pl.collision_mask = 1 | 2 | 8
		var c := CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(1.24, 0.17, 0.03)
		c.shape = bs
		pl.add_child(c)
		pl.transform = at * Transform3D(Basis(Vector3.BACK, r.randf_range(-0.16, 0.16)), Vector3(0, 0.95 + 0.28 * k, -s.z / 2 - 0.03))
		if not Heap.blind:
			var q := Heap.new()
			q.block("boards_l", Vector3.ZERO, Vector3(1.24, 0.17, 0.028), 0.004, Color(0.95, 0.8, 0.66))
			for x in [-0.53, 0.53]:
				q.turned("steel", Vector3(x, 0.03, -0.013), [[0.0, 0.0], [0.011, 0.0], [0.009, 0.005], [0.0, 0.006]], 8, Color.WHITE, Vector3.FORWARD)
			pl.add_child(q.node(Mats.of))
		g.add_child(pl)
		b.planks.append(pl)
	var bat: Transform3D = bar.at
	var cb := {"taken": false}
	if not Heap.blind:
		cb.node = rm.seen("crowbar", bat * Transform3D(Basis(Vector3.RIGHT, 0.16), Vector3(0, 0.01, -0.02)), home)
	cb.use = use(bat * Vector3(0, 0.5, 0), home, func(): return "" if cb.taken else "Take the crowbar", func():
		cb.taken = true
		g.tools["crowbar"] = true
		if cb.get("node"):
			cb.node.visible = false
		Yard.did("take")
		Yard.treat("crowbar")
		g.screen.say("A crowbar. Boards will not hold now", 3.5))
	b.use = use(at * Vector3(0, 1.22, -s.z / 2 - 0.05), m, func(): return "" if b.left == 0 else ("Pry off a board" if g.tools.has("crowbar") else "Nailed up. A crowbar would help"), func():
		if not g.tools.has("crowbar"):
			g.screen.say("Not with bare hands", 1.5)
			return
		b.left -= 1
		var pl: RigidBody3D = b.planks[b.left]
		pl.freeze = false
		pl.collision_layer = 8
		pl.linear_velocity = at.basis * Vector3(r.randf_range(-0.5, 0.5), 1.2, -1.7)
		pl.angular_velocity = at.basis * Vector3(-2.0, 0.5, r.randf_range(-3, 3))
		Yard.did("tool on obstacle")
		Yard.did("break")
		g.shake(0.2)
		g.noise(at.origin, 8.5, "cracking wood", null)
		if b.left == 0:
			Yard.did("come back with it")
			f.free = true)
	home.keeps = true
	return {"i": i, "room": m, "kind": "boards", "hint": "behind boards in the %s. Crowbar: %s" % [p.place_of(m), p.place_of(home)], "marks": [[home, "crowbar"]], "want": func():
		if not cb.taken:
			return steps(_name(i), "take the crowbar", [[cb.use, 1.1], [f.use, 1.1]], 9.0)
		if b.left:
			return steps(_name(i), "pry off the boards", [[b.use, 1.1]], 1.0 + 2.5 * b.left)
		return steps(_name(i), "take", [[f.use, 1.1]])}


# ---- 7: in the fire ------------------------------------------------------------------------------------------------------------------
func fire(i: int, m: Dictionary, wet: Dictionary) -> Dictionary:
	var s: Vector3 = rm.size("fireplace")
	var o: Dictionary = rm.place(m, s, "wall", {"used": true, "tries": 80})
	if o.is_empty():
		return {}
	var ss := Vector3(0.78, 0.92, 0.6)
	var tap: Dictionary = rm.place(wet, ss, "wall", {"used": true, "tries": 60})
	if tap.is_empty():
		return {}
	var at: Transform3D = o.at
	rm.fixed("fireplace", at, m)
	var tt: Transform3D = tap.at
	_box(wet, tt, Vector3(0, 0.42, 0), Vector3(0.78, 0.84, 0.6))
	var h := Heap.new()
	h.block("white", Vector3(0, 0.62, 0.0), Vector3(0.76, 0.26, 0.58), 0.03)
	h.box("black", Vector3(0, 0.752, -0.02), Vector3(0.6, 0.004, 0.42), Color(4, 4, 4))
	for x in [-1.0, 1.0]:
		h.block("white", Vector3(x * 0.28, 0.25, 0), Vector3(0.1, 0.5, 0.4), 0.02)
	h.rod("brass", Vector3(0, 0.75, 0.24), Vector3(0, 1.0, 0.24), 0.016)
	h.rod("brass", Vector3(0, 1.0, 0.24), Vector3(0, 0.99, 0.06), 0.014)
	h.rod("brass", Vector3(0, 0.99, 0.06), Vector3(0, 0.94, 0.06), 0.014)
	h.rod("brass", Vector3(-0.06, 0.93, 0.24), Vector3(0.06, 0.93, 0.24), 0.01)
	_show(wet, h, tt)
	var b := {"full": false, "out": false, "taken": false}
	# the bucket stands beside the tap
	var spot: Dictionary = rm.place(wet, Vector3(0.36, 0.45, 0.36), "wall", {"used": true, "near": tt.origin, "tries": 40})
	var bat: Transform3D = spot.at if spot else tt * Transform3D(Basis(), Vector3(0.0, 0.9, 0))
	var body: RigidBody3D = rm.loose("bucket", bat, wet, 4.0)
	b.body = body
	var fat := at * Vector3(0, 0.0, 0.02)
	fuse(i, at * Vector3(0.0, 0.16, 0.05), m)
	var f: Dictionary = g.fuses[i]
	var l: Dictionary = rm.lamp("fire", Transform3D(at.basis, at * Vector3(0, 0.1, -0.3)), m, 1.7)
	l.on = true
	b.lamp = l
	if not Heap.blind:
		l.light.light_color = Color(1.0, 0.5, 0.18)
		l.strong = 2.6
		var logs := Heap.new()
		for k in 4:
			logs.rod("boards_l", Vector3(-0.26 + 0.05 * k, 0.06 + 0.05 * (k % 2), -0.1 + 0.07 * k), Vector3(0.26 - 0.04 * k, 0.07 + 0.06 * ((k + 1) % 2), 0.06 - 0.03 * k), 0.045, Color(0.35, 0.24, 0.18), 8)
		_show(m, logs, at)
		l.flames = []
		for k in 7:
			var x: Node3D = g.flame(0.2 + 0.1 * (k % 3))
			x.position = at * Vector3(-0.24 + 0.08 * k, 0.1, -0.02 + 0.05 * ((k * 5) % 3))
			g.show_in(m, x)
			l.flames.append(x)
	b.fire = use(at * Vector3(0, 0.45, -0.2), m, func(): return "" if b.out else ("Pour the water on the fire" if b.full and g.me.held.get("kind") == "bucket" else "The fuse glows in the fire. Water!"), func():
		if b.full and g.me.held.get("kind") == "bucket":
			b.out = true
			b.full = false
			l.on = false
			f.free = true
			Yard.did("pour")
			Yard.did("come back with it")
			g.noise(at.origin, 6.0, "hissing steam", null)
			g.steam(at * Vector3(0, 0.3, -0.2))
			g.put_down(true)
			g.screen.say("Out. Between the ashes lies the fuse", 3.0)
		else:
			g.me.struck(0.08, at.origin, "burnt fingers", 1.5))
	b.take = use(bat * Vector3(0, 0.3, 0), wet, func(): return "" if g.me.held or b.out else "Take the bucket", func():
		g.me.hold("bucket", body, true)
		g.carry(body)
		Yard.did("take")
		Yard.did("carry"), 1.8)
	b.take.room = -1
	b.tap = use(tt * Vector3(0, 0.95, 0.0), wet, func(): return "Fill the bucket" if g.me.held.get("kind") == "bucket" and not b.full else "", func():
		b.full = true
		Yard.did("turn knob")
		g.noise(tt.origin, 4.0, "running water", null)
		g.screen.say("Full, and heavy: no running now", 3.0))
	g.bucket = b
	return {"i": i, "room": m, "kind": "fire", "hint": "in the fire of the %s. Water: %s" % [p.place_of(m), p.place_of(wet)], "marks": [[wet, "tap"]], "want": func():
		if f.free:
			return steps(_name(i), "take", [[f.use, 1.2]])
		if g.me.held.get("kind") != "bucket":
			return steps(_name(i), "take the bucket", [[b.take, 1.1], [b.tap, 1.0], [b.fire, 1.0]], 6.0)
		if not b.full:
			return steps(_name(i), "fill the bucket", [[b.tap, 1.0], [b.fire, 1.0]], 4.0)
		return steps(_name(i), "put out the fire", [[b.fire, 1.0]], 2.0)}


# ---- 8: the hidden shaft -------------------------------------------------------------------------------------------------------------
## A bookcase that slides aside when a certain candle holder is pulled.
func secret(l: int, room: Dictionary) -> Dictionary:
	var c: Rect2i = p.closet.rects[0]
	var z := p.north - 2 - 0.92
	var x: float = c.position.x if p.at(l, c.position.x - 1, floori(z)) == room.id else c.end.x
	var d := p._door(l, p.closet.id, room.id, "secret", [x, z, 1])
	d.h = 2.0
	d.w = 1.0
	var n := Vector3(-1, 0, 0) if x == c.position.x else Vector3(1, 0, 0)  # into the room
	var s := {"d": d, "l": l, "room": room, "n": n, "open": false, "x": x, "z": z}
	room.taken.append(Rect2(x, z - 0.75, 0, 0).expand(Vector2(x + n.x * 1.1, z + 0.75)))  # way in
	room.taken.append(Rect2(x, 0.1, 0, 0).expand(Vector2(x + n.x * 0.5, z - 0.4)))  # where the case slides to
	return s


func secret_look(s: Dictionary) -> void:
	var y := Plan.level(s.l)
	var n: Vector3 = s.n
	var w := 1.16
	var body := AnimatableBody3D.new()
	body.sync_to_physics = false
	body.collision_layer = 1
	body.collision_mask = 0
	var c := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = Vector3(w, 2.15, 0.32)
	c.shape = b
	c.position = Vector3(0, 1.075, 0)
	body.add_child(c)
	body.transform = Transform3D(Basis(Vector3.UP, atan2(-n.x, -n.z)), Vector3(s.x + n.x * (0.12 + 0.2), y, s.z))
	g.add_child(body)
	s.body = body
	if not Heap.blind:
		var h := Heap.new()
		var wood: Color = s.room.wood * 0.85
		for x in [-1.0, 1.0]:
			h.block("panel_l", Vector3(x * (w / 2 - 0.025), 1.075, 0), Vector3(0.05, 2.15, 0.32), 0.008, wood)
		for k in 6:
			h.block("panel_l", Vector3(0, 0.05 + 0.41 * k, 0), Vector3(w - 0.06, 0.035, 0.3), 0.005, wood)
		h.box("panel_l", Vector3(0, 1.07, 0.15), Vector3(w - 0.05, 2.1, 0.012), wood * 0.5)
		h.block("panel_l", Vector3(0, 2.13, -0.01), Vector3(w + 0.08, 0.06, 0.37), 0.02, wood)
		var q := RandomNumberGenerator.new()
		q.seed = int(s.x * 77 + s.z * 13 + s.l)
		var tones := [Color(0.36, 0.1, 0.08), Color(0.12, 0.2, 0.14), Color(0.13, 0.15, 0.28), Color(0.35, 0.24, 0.12), Color(0.2, 0.14, 0.12), Color(0.42, 0.34, 0.2)]
		for k in 5:
			var x := -w / 2 + 0.06
			while x < w / 2 - 0.1:
				var t := q.randf_range(0.022, 0.05)
				var tall := q.randf_range(0.2, 0.33)
				if q.randf() < 0.06:
					x += 0.08
					continue
				h.block("leather_l", Vector3(x + t / 2, 0.07 + 0.41 * k + tall / 2, -0.02 + q.randf() * 0.02), Vector3(t - 0.002, tall, 0.2), 0.004, tones[q.randi() % 6] * q.randf_range(1.2, 2.2))
				x += t
		body.add_child(h.node(Mats.of))
	# what opens it, beside it in the room; a handle inside
	var at := Vector3(s.x + n.x * 0.13, y + 1.45, s.z + 0.95)
	var there = p.at(s.l, floori(at.x + n.x * 0.3), floori(at.z)) == s.room.id
	if not there or at.z > p.north - 0.45:
		at = Vector3(s.x + n.x * 0.13, y + 1.45, p.north - 0.5)
	s.room.get_or_add("hung", []).append([Vector3(at.x, 0, at.z), 0.5])
	s.room.taken.append(Rect2(at.x, at.z - 0.3, 0, 0).expand(Vector2(at.x + n.x * 0.7, at.z + 0.3)))
	if not Heap.blind:
		var h := Heap.new()
		h.block("brass", Vector3(0, 0, 0.01), Vector3(0.09, 0.22, 0.02), 0.006)
		var arm := Heap.new()
		arm.rod("brass", Vector3(0, 0, 0), Vector3(0, 0.02, -0.14), 0.011)
		arm.turned("brass", Vector3(0, 0.02, -0.14), [[0.0, 0.0], [0.04, 0.0], [0.045, 0.012], [0.016, 0.02], [0.016, 0.05], [0.0, 0.05]], 12)
		arm.turned("white", Vector3(0, 0.07, -0.14), [[0.012, 0.0], [0.012, 0.11], [0.0, 0.115]], 10)
		var t := Transform3D(Basis(Vector3.UP, atan2(-n.x, -n.z)), at)
		_show(s.room, h, t)
		s.arm = arm.node(Mats.of)
		s.arm.transform = t
		g.show_in(s.room, s.arm)
		var f: Node3D = g.flame(0.05)
		s.arm.add_child(f)
		f.position = Vector3(0, 0.185, -0.14)
	var lamp: Dictionary = rm.lamp("glim", Transform3D(Basis(), at + n * 0.2 + Vector3(0, 0.2, 0)), s.room)
	lamp.on = true
	var pull := func():
		s.open = true
		Yard.did("hidden way")
		var to := body.position + Vector3(0, 0, -1.12)
		g.glide(body, to, 1.6)
		g.noise(body.position, 7.0, "something heavy slides", null)
		g.shake(0.15)
		if s.get("arm"):
			g.turn(s.arm, s.arm.rotation.y, 0.4, 0.6)
	s.use = use(at + n * 0.1, s.room, func(): return "" if s.open else "Pull the candle holder", pull)
	s.inside = use(Vector3(s.x + n.x * 0.16, y + 1.2, s.z), p.closet, func(): return "" if s.open else "Push the wall aside", pull, 1.5)
	s.inside.l = s.l
	s.inside.set_meta("y", y)


func hidden(i: int, from: Dictionary, l: int) -> Dictionary:
	var c := p.closet
	var z := p.inside(c)
	var y := Plan.level(l)
	var at := Vector3(z.get_center().x, y, z.end.y - 0.22)
	# a wall shelf at the back of the shaft
	var h := Heap.new()
	h.block("boards_l", Vector3(0, 0.95, 0.0), Vector3(z.size.x - 0.1, 0.04, 0.26), 0.006, Color(0.7, 0.6, 0.5))
	for x in [-0.6, 0.6]:
		h.block("boards_l", Vector3(x, 0.83, 0.03), Vector3(0.05, 0.22, 0.16), 0.006, Color(0.6, 0.5, 0.42))
	var m := {"l": l, "id": c.id, "use": "closet", "kind": "closet"}
	_show(m, h, Transform3D(Basis(), at))
	fuse(i, at + Vector3(0.1, 1.06, -0.02), m, false)
	rm.lamp("candle", Transform3D(Basis(), at + Vector3(-0.35, 0.97, 0)), m)
	var f: Dictionary = g.fuses[i]
	f.free = true
	return {"i": i, "room": from.room, "kind": "shaft", "hint": "in a shaft behind the books: %s. Pull a candle" % p.place_of(from.room), "want": func():
		if not from.open and not g.in_shaft():
			return steps(_name(i), "open the hidden way", [[from.use, 1.0], [f.use, 1.1]], 4.0)
		return steps(_name(i), "take", [[f.use, 1.1]])}


# ---- hiding places -------------------------------------------------------------------------------------------------------------------
func wardrobe(m: Dictionary) -> bool:
	var s := Vector3(1.26, 2.1, 0.64)
	var o: Dictionary = rm.place(m, s, "wall", {"used": true, "tries": 40})
	if o.is_empty():
		return false
	var at: Transform3D = o.at
	_box(m, at, Vector3(0, s.y / 2, 0), s)
	var wood := Color(0.6, 0.55, 0.52) * r.randf_range(0.8, 1.1)
	wood.a = 1
	var h := Heap.new()
	for x in [-1.0, 1.0]:
		h.block("oak_l", Vector3(x * (s.x / 2 - 0.02), s.y / 2, 0.01), Vector3(0.04, s.y - 0.1, s.z - 0.02), 0.008, wood)
	h.block("oak_l", Vector3(0, s.y - 0.06, 0), Vector3(s.x + 0.1, 0.1, s.z + 0.06), 0.03, wood * 0.95)
	h.block("oak_l", Vector3(0, s.y + 0.02, 0.04), Vector3(s.x * 0.7, 0.1, 0.05), 0.02, wood)
	h.block("oak_l", Vector3(0, 0.07, 0), Vector3(s.x + 0.04, 0.14, s.z + 0.02), 0.015, wood * 0.9)
	h.box("oak_l", Vector3(0, s.y / 2, s.z / 2 - 0.01), Vector3(s.x - 0.04, s.y - 0.1, 0.015), wood * 0.45)
	_show(m, h, at)
	var o2 := {"at": at.origin, "front": o.front, "kind": "wardrobe", "eye": at * Vector3(0, 1.5, 0.02), "yaw": atan2(at.basis.z.x, at.basis.z.z), "most": 0.5, "room": m.id, "leaves": []}
	for x in [-1.0, 1.0]:
		var n := Node3D.new()
		n.transform = at * Transform3D(Basis(), Vector3(x * (s.x / 2 - 0.03), 0.15, -s.z / 2))
		g.show_in(m, n)
		if not Heap.blind:
			var b := Heap.new()
			var wide := s.x / 2 - 0.04
			var x0 := minf(0.0, -x * wide)
			b.panels("oak_l", x0, 0.0, x0 + wide, 1.82, -0.022, -1.0, [[x0 + 0.08, 0.1, x0 + wide - 0.08, 0.75], [x0 + 0.08, 0.9, x0 + wide - 0.08, 1.72]], 0.012, wood * 1.05)
			b.box("oak_l", Vector3(x0 + wide / 2, 0.91, -0.008), Vector3(wide, 1.82, 0.026), wood * 0.8, "n")
			b.ball("brass", Vector3(-x * (wide - 0.05), 0.85, -0.04), 0.018)
			n.add_child(b.node(Mats.of))
		o2.leaves.append([n, x])
	_hide_use(o2, m, at * Vector3(0, 1.15, -s.z / 2), "Hide in the wardrobe")
	return true


func bed(m: Dictionary, name_ := "bed") -> bool:
	var s: Vector3 = rm.size(name_)
	var o: Dictionary = rm.place(m, s, "wall", {"used": true, "tries": 60})
	if o.is_empty():
		return false
	var at: Transform3D = (o.at as Transform3D) * Transform3D(Basis(Vector3.UP, PI if name_ == "bed" else 0.0), Vector3.ZERO)
	rm.fixed(name_, at, m, Vector3(s.x, 0.62, s.z))
	if name_ == "iron bed" and not Heap.blind:
		var h := Heap.new()
		h.block("linen_l", Vector3(0, 0.55, 0), Vector3(s.x - 0.06, 0.16, s.z - 0.1), 0.045, Color(0.86, 0.84, 0.78))
		h.block("cloth_l", Vector3(0, 0.585, -0.22), Vector3(s.x + 0.02, 0.13, s.z - 0.62), 0.04, [Color(0.35, 0.4, 0.52), Color(0.5, 0.28, 0.24), Color(0.36, 0.44, 0.34)][int(m.id) % 3])
		h.block("linen_l", Vector3(0, 0.68, 0.72), Vector3(0.62, 0.13, 0.36), 0.055, Color(0.95, 0.93, 0.88))
		_show(m, h, at)
	var out: Transform3D = o.at
	_hide_use({"at": out.origin, "front": o.front, "kind": "bed", "eye": out * Vector3(0, 0.2, -s.z / 2 + 0.25), "yaw": atan2(out.basis.z.x, out.basis.z.z), "most": 0.9, "room": m.id, "leaves": []}, m, out * Vector3(0, 0.35, -s.z / 2), "Hide under the bed")
	if m.style.low == "panel":
		rm.rug(m, Vector2(o.front.x, o.front.z), Vector2(2.3, 1.6) if absf(out.basis.z.z) > 0.5 else Vector2(1.6, 2.3), 0.0)
	return true


func _hide_use(o: Dictionary, m: Dictionary, at: Vector3, say: String) -> void:
	o.use = use(at, m, func(): return say if g.me.held.is_empty() else "", func(): g.hide_in(o))
	g.hidings.append(o)
	Yard.thing(o.use, o.kind, {"use": true, "size": Vector3(1.2, 1.0, 0.6)})


# ---- the note, the fuse box, the lift --------------------------------------------------------------------------------------------------
func note(m: Dictionary) -> void:
	var s: Vector3 = rm.size("console")
	var o: Dictionary = rm.place(m, s, "wall", {"used": true, "near": m.hub, "tries": 120})
	if o.is_empty():
		o = {"at": Transform3D(Basis(), m.hub + Vector3(1.4, 0, 0)), "front": m.hub}
	var at: Transform3D = o.at
	rm.fixed("console", at, m)
	rm.lamp("candelabra", at * Transform3D(Basis(), Vector3(-0.42, s.y, 0.03)), m, 1.2)
	m["has light"] = true
	var h := Heap.new()
	h.block("paint", Vector3(0, 0.003, 0), Vector3(0.3, 0.004, 0.22), 0.001, PIN)
	for k in 5:
		h.box("paint", Vector3(-0.02 + 0.01 * (k % 2), 0.0055, -0.07 + 0.033 * k), Vector3(0.2 - 0.03 * (k % 3), 0.001, 0.007), Color(0.2, 0.13, 0.1))
	_show(m, h, at * Transform3D(Basis(Vector3.UP, 0.25), Vector3(0.18, s.y, -0.02)))
	var n := {"read": false}
	n.use = use(at * Vector3(0.18, s.y + 0.05, -0.05), m, func(): return "Read the note" if not n.read else "Read the note again", func():
		g.screen.sheet(g.letter(), 7.0 if not n.read else 5.0)
		if not n.read:
			n.read = true
			g.has_map = true
			Yard.did("map")
			Yard.gain(0.05, "read the note"))
	Yard.thing(n.use, "note", {"good": true, "use": true, "size": Vector3(0.3, 0.1, 0.25)})
	g.note = n


func fuse_box(m: Dictionary) -> bool:
	var s := Vector3(1.7, 1.2, 0.2)
	var o: Dictionary = rm.place(m, s, "wall", {"high": 0.0, "tries": 200})
	if o.is_empty():
		return false
	var at: Transform3D = (o.at as Transform3D)
	at.origin.y += 1.3
	var front: Vector3 = at * Vector3(0, -1.3, -0.75)
	m.taken.append(Rect2(at.origin.x, at.origin.z, 0, 0).expand(Vector2(front.x, front.z)).grow(0.55))
	m.lanes.append([Vector2(front.x, front.z), Vector2(m.hub.x, m.hub.z)])
	var h := Heap.new()
	h.block("iron", Vector3(-0.2, 0, 0.03), Vector3(1.18, 0.82, 0.12), 0.015, Color(1.5, 1.9, 1.75))
	h.block("iron", Vector3(-0.2, 0, -0.035), Vector3(1.06, 0.7, 0.02), 0.004, Color(0.5, 0.55, 0.55))
	h.box("glow", Vector3(-0.2, 0.44, -0.02), Vector3(0.2, 0.02, 0.01), Color(0.8, 0.15, 0.08))
	for x in [-0.66, -0.42, 0.05, 0.3]:  # pipes to the ceiling
		h.rod("iron", Vector3(x, 0.4, 0.05), Vector3(x, 1.62, 0.05), 0.022, Color(1.2, 1.1, 1.0))
	h.block("iron", Vector3(0.62, 0.0, 0.03), Vector3(0.24, 0.56, 0.12), 0.015, Color(1.4, 1.3, 1.1))
	h.box("glow", Vector3(0.62, 0.22, -0.034), Vector3(0.12, 0.05, 0.006), Color(0.9, 0.7, 0.2))
	_show(m, h, at)
	var order := [0, 1, 2, 3]
	for k in range(3, 0, -1):
		var j := r.randi() % (k + 1)
		var t: int = order[k]
		order[k] = order[j]
		order[j] = t
	var box := {"at": at, "front": front, "slots": [], "lever": false}
	for k in 4:
		var c: int = order[k]
		var x := -0.62 + 0.28 * k
		var a := at * Transform3D(Basis(), Vector3(x, -0.02, -0.05))
		if not Heap.blind:
			var b := Heap.new()
			for y in [-0.1, 0.1]:
				b.block("brass", Vector3(0, y, -0.012), Vector3(0.05, 0.03, 0.045), 0.006)
			_show(m, b, a)
			var ring := Heap.new()
			ring.block("x", Vector3(0, 0, -0.001), Vector3(0.17, 0.34, 0.012), 0.004)
			var rn: MeshInstance3D = ring.node(func(_k): return Mats.shining((g.COLOURS[c] as Color).darkened(0.25), 0.5))
			rn.transform = a
			g.show_in(m, rn)
			var inner := Heap.new()
			inner.block("black", Vector3(0, 0, -0.005), Vector3(0.12, 0.29, 0.012), 0.004)
			_show(m, inner, a)
		var sl := {"c": c, "at": a * Vector3(0, 0, -0.035), "full": false}
		sl.use = use(a * Vector3(0, 0, -0.03), m, func(): return "" if sl.full or g.pocket.is_empty() else "Set the %s fuse here" % NAMES[g.pocket[0]], func(): _set_fuse(box, sl), 1.7)
		box.slots.append(sl)
	var arm := Node3D.new()
	arm.transform = at * Transform3D(Basis(Vector3.RIGHT, -0.9), Vector3(0.62, 0.02, -0.03))
	g.show_in(m, arm)
	if not Heap.blind:
		var b := Heap.new()
		b.rod("steel", Vector3(-0.05, 0, 0), Vector3(-0.05, 0.02, -0.26), 0.011)
		b.rod("steel", Vector3(0.05, 0, 0), Vector3(0.05, 0.02, -0.26), 0.011)
		b.rod("paint", Vector3(-0.075, 0.02, -0.27), Vector3(0.075, 0.02, -0.27), 0.021, Color(0.75, 0.1, 0.07))
		arm.add_child(b.node(Mats.of))
	box.arm = arm
	box.pull = use(at * Vector3(0.62, 0.0, -0.14), m, func(): return "" if box.lever else ("Pull the main lever" if g.set_in == 4 else "Main lever: four fuses are missing" if g.set_in == 0 else "Main lever: fuses are missing"), func():
		if g.set_in < 4:
			return
		box.lever = true
		g.turn(arm, arm.rotation.y, 0.35, 1.9)
		Yard.did("lever")
		g.power_on())
	Yard.thing(box.pull, "main lever", {"use": true, "good": true, "size": Vector3(0.2, 0.5, 0.2)})
	g.box = box
	return true


func _set_fuse(box: Dictionary, sl: Dictionary) -> void:
	var i: int = g.pocket[0]
	if sl.c != i:
		g.me.struck(0.07, box.at.origin, "an electric shock", 1.2)
		g.spark(sl.at)
		g.noise(sl.at, 6.0, "a spark", null)
		g.screen.say("Wrong colour!", 1.5)
		return
	g.pocket.pop_front()
	g.set_in += 1
	sl.full = true
	var f: Dictionary = g.fuses[i]
	f.state = 2
	f.body.visible = true
	f.body.global_transform = Transform3D(box.at.basis, sl.at)
	f.use.position = sl.at
	Yard.did("sort")
	Yard.did("put down")
	if g.set_in == 1:
		Yard.did("come back with it")
	Yard.gain(0.03, NAMES[i] + " fuse set in")
	g.spark(sl.at + box.at.basis * Vector3(0, 0.1, 0), 0.4)
	if g.set_in == 4:
		g.screen.say("All in. Now the lever!", 3.0)


## The cabin and the grilles of the lift.
func lift() -> void:
	var c := p.lift
	var z := p.inside(c)
	var mid := z.get_center()
	var cab := AnimatableBody3D.new()
	cab.sync_to_physics = false
	cab.collision_layer = 1
	cab.collision_mask = 0
	cab.position = Vector3(mid.x, Plan.level(0) + 0.02, mid.y)
	var w := z.size.x - 0.06
	for e in [[Vector3(0, -0.06, 0), Vector3(w, 0.12, z.size.y - 0.02)], [Vector3(-w / 2 + 0.03, 1.15, 0), Vector3(0.06, 2.3, w)], [Vector3(w / 2 - 0.03, 1.15, 0), Vector3(0.06, 2.3, w)], [Vector3(0, 1.15, -z.size.y / 2 + 0.05), Vector3(w, 2.3, 0.06)], [Vector3(0, 2.36, 0), Vector3(w, 0.08, w)]]:
		var q := CollisionShape3D.new()
		var b := BoxShape3D.new()
		b.size = e[1]
		q.shape = b
		q.position = e[0]
		cab.add_child(q)
	g.add_child(cab)
	var li := {"cab": cab, "level": 0, "to": 0, "moving": false, "gates": [], "mid": mid, "ride": 0.0}
	if not Heap.blind:
		var h := Heap.new()
		h.block("f_planks_l", Vector3(0, -0.05, 0), Vector3(w, 0.1, z.size.y - 0.02), 0.005, Color(0.8, 0.7, 0.6))
		for x in [-1.0, 1.0]:
			h.t = Transform3D(Basis(Vector3.UP, x * PI / 2), Vector3(x * (w / 2 - 0.06), 0, 0))
			h.panels("panel_l", -w / 2, 0.0, w / 2, 2.3, 0.0, -1.0, [[-w / 2 + 0.12, 0.15, -0.06, 0.95], [0.06, 0.15, w / 2 - 0.12, 0.95], [-w / 2 + 0.12, 1.1, -0.06, 2.15], [0.06, 1.1, w / 2 - 0.12, 2.15]], 0.012, Color(0.85, 0.68, 0.55))
		h.t = Transform3D(Basis(Vector3.UP, PI), Vector3(0, 0, -z.size.y / 2 + 0.08))
		h.panels("panel_l", -w / 2, 0.0, w / 2, 2.3, 0.0, -1.0, [[-w / 2 + 0.12, 0.15, w / 2 - 0.12, 0.95], [-w / 2 + 0.12, 1.1, w / 2 - 0.12, 2.15]], 0.012, Color(0.85, 0.68, 0.55))
		h.t = Transform3D.IDENTITY
		h.box("panel_l", Vector3(0, 2.34, 0), Vector3(w, 0.08, w), Color(0.7, 0.55, 0.45))
		h.rod("iron", Vector3(0.1, 2.4, 0), Vector3(0.1, 16.0, 0), 0.02)
		h.block("brass", Vector3(w / 2 - 0.07, 1.25, -0.1), Vector3(0.02, 0.3, 0.16), 0.004)
		h.ball("glow", Vector3(w / 2 - 0.085, 1.32, -0.1), 0.022, Color(0.9, 0.3, 0.15))
		h.ball("glow", Vector3(w / 2 - 0.085, 1.2, -0.1), 0.022, Color(0.3, 0.9, 0.4))
		h.ball("glow", Vector3(0, 2.26, 0), 0.07, Color(1.0, 0.85, 0.6))
		cab.add_child(h.node(Mats.of))
		li.light = OmniLight3D.new()
		li.light.light_color = Color(1.0, 0.82, 0.58)
		li.light.omni_range = 4.5
		li.light.light_energy = 0.0
		li.light.position = Vector3(0, 2.0, 0)
		li.light.shadow_enabled = true
		cab.add_child(li.light)
	for l in 5:
		var gate := StaticBody3D.new()
		gate.collision_layer = 1
		gate.collision_mask = 0
		var q := CollisionShape3D.new()
		var b := BoxShape3D.new()
		b.size = Vector3(1.2, 2.2, 0.06)
		q.shape = b
		q.position.y = 1.1
		gate.add_child(q)
		gate.position = Vector3(mid.x, Plan.level(l), p.north - 0.02)
		g.add_child(gate)
		var o := {"body": gate, "shape": q, "open": false, "k": 0.0}
		if not Heap.blind:
			var h := Heap.new()
			for i in 9:
				h.rod("iron", Vector3(-0.6 + 0.15 * i, 0.03, 0), Vector3(-0.6 + 0.15 * i, 2.17, 0), 0.009, Color(1.2, 1.1, 0.9), 6)
			for k in 5:
				for i in 8:
					var x := -0.6 + 0.15 * i
					h.rod("brass", Vector3(x, 0.15 + 0.42 * k, 0.012), Vector3(x + 0.15, 0.36 + 0.42 * k, 0.012), 0.006, Color(0.7, 0.6, 0.5), 5)
					h.rod("brass", Vector3(x, 0.36 + 0.42 * k, -0.012), Vector3(x + 0.15, 0.15 + 0.42 * k, -0.012), 0.006, Color(0.7, 0.6, 0.5), 5)
			o.look = h.node(Mats.of)
			gate.add_child(o.look)
		li.gates.append(o)
		if l != Plan.ATTIC:
			var m: Dictionary = p.corridors[l]
			var u := use(Vector3(mid.x + 0.85, Plan.level(l) + 1.2, p.north + 0.14), m, func(): return "The lift is dead: no power" if not g.power else ("" if li.moving or li.level == l else "Call the lift"), func():
				if g.power and not li.moving:
					g.send_lift(l))
			if not Heap.blind:
				var h := Heap.new()
				h.block("brass", Vector3(0, 0, 0), Vector3(0.1, 0.16, 0.02), 0.004)
				h.ball("glow", Vector3(0, 0, 0.012), 0.02, Color(0.9, 0.35, 0.15))
				_show(m, h, Transform3D(Basis(), u.position))
	li.panel = use(Vector3(mid.x + w / 2 - 0.12, Plan.level(0) + 1.25, mid.y - 0.1), c, func(): return "" if li.moving or not g.power or not g.in_cabin() else ("Ride up to the master's room" if li.level != Plan.ATTIC else "Ride down to the ground floor"), func():
		Yard.did("lift")
		g.send_lift(Plan.ATTIC if li.level != Plan.ATTIC else Plan.GROUND), 2.2)
	li.panel.room = -1
	Yard.thing(cab, "lift", {"use": true, "size": Vector3(w, 2.3, w)})
	g.lift = li


func master_key(m: Dictionary) -> void:
	var s: Vector3 = rm.size("sideboard")
	var o: Dictionary = rm.place(m, s, "wall", {"used": true, "tries": 120})
	if o.is_empty():
		o = {"at": Transform3D(Basis(), m.hub + Vector3(0, 0, 1.2)), "front": m.hub}
	var at: Transform3D = o.at
	rm.fixed("sideboard", at, m)
	rm.lamp("candle", at * Transform3D(Basis(), Vector3(-0.4, s.y, 0.05)), m, 1.3)
	var h := Heap.new()  # a cushion for it
	h.block("cloth_l", Vector3(0, 0.03, 0), Vector3(0.3, 0.06, 0.24), 0.028, Color(0.6, 0.1, 0.12))
	_show(m, h, at * Transform3D(Basis(), Vector3(0.1, s.y, 0)))
	g.iron = key("iron key", at * Vector3(0.1, s.y + 0.085, 0), m, true)
