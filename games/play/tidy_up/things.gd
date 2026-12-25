extends RefCounted
## Loose things and the things of the house one uses. A thing (Item) is a real body: it falls, rolls, tips, is kicked and breaks.
## A fixture stands still: it says what the use button would do (hint), does it (use), and which loose things belong into it (takes, put).

const Build := preload("res://play/tidy_up/build.gd")
const Make := preload("res://kit/items_make.gd")
const Look := preload("res://kit/look.gd")
const UP := Vector3.UP


class Item extends RigidBody3D:
	var game
	var kind := ""  # dish toy paper bottle scrap book pillow garment basket broom keys ball bone
	var chore := ""  # the line of the list it belongs to
	var paid := false  # it has already counted once
	var label := ""
	var size := Vector3.ONE * 0.2
	var fragile := false
	var heavy := false
	var home := false  # it is where it belongs
	var at_home: Node3D  # the fixture it is in
	var held := ""  # "left" "right" "both"
	var shade := 0  # the colour group of a book
	var look: Node3D
	var fast := 0.0
	var clock := 0.0
	var by_dog := false
	var lost := 0  # how often it had to roll out from under something

	func _init(g, what: String, name_: String, s: Vector3, kilos := 0.3) -> void:
		game = g
		kind = what
		label = name_
		size = s
		mass = kilos
		collision_layer = 8
		collision_mask = 1 | 8 | 16 | 32
		var c := CollisionShape3D.new()
		var b := BoxShape3D.new()
		b.size = s.max(Vector3.ONE * 0.03)
		c.shape = b
		c.position.y = b.size.y / 2
		add_child(c)
		linear_damp = 0.15
		angular_damp = 1.2
		can_sleep = true
		continuous_cd = false

	func dress(n: Node3D) -> void:
		look = n
		add_child(n)

	func rest(on: bool) -> void:  # nothing moves it while it is held or in its place
		freeze = on
		collision_layer = 0 if on else 8
		collision_mask = 0 if on else 1 | 8 | 16 | 32

	func middle() -> Vector3:
		return global_transform * Vector3(0, size.y / 2, 0)

	func free_to_take() -> bool:
		return held == "" and not home and visible and not by_dog

	func look_away() -> void:  # it fell to the bottom of a bin
		if look:
			look.visible = false


class Fixture extends Node3D:
	var game
	var kind := ""
	var label := ""
	var aim := Vector3(0, 0.8, -0.3)  # what one looks at, in its own space
	var stand := Vector2.ZERO  # where one stands to use it
	var room := 0
	var open := false
	var swing := 0.0  # 0 shut, 1 open: follows `open`
	var pace := 2.6
	var moving := false
	var more := 0.0  # how much farther than usual one can reach it
	var aimer: Node3D  # a mark at what one looks at

	func point() -> Vector3:
		return global_transform * aim

	func hint(_robot) -> String:
		return ""

	func use(_robot) -> void:
		pass

	func takes(_item: Item) -> bool:  # is this a place for it at all
		return false

	func put(_item: Item, _robot) -> bool:
		return false

	func turn_to(on: bool) -> void:
		open = on
		moving = true

	func step(d: float) -> void:
		if moving:
			swing = move_toward(swing, 1.0 if open else 0.0, pace * d)
			pose(smoothstep(0.0, 1.0, swing))
			if swing == (1.0 if open else 0.0):
				moving = false

	func pose(_k: float) -> void:
		pass

	func hang(at: Vector3) -> Node3D:  # a part that moves
		var n := Node3D.new()
		n.position = at
		add_child(n)
		return n


# ---- the dishwasher ---------------------------------------------------------------------------------------------------
class Dishwasher extends Fixture:
	var door: Node3D
	var rack: Node3D
	var inside: Array[Item] = []
	var running := 0.0
	var ran := false
	var light: MeshInstance3D
	var sill: CollisionShape3D  # the open door stops the feet
	var bars := true  # unless there is no way around it

	func _init() -> void:
		kind = "dishwasher"
		label = "dishwasher"
		aim = Vector3(0, 0.62, -0.32)

	func build(front: Material) -> void:
		var b := Build.new()
		var steel := Build.metal(Color("#b9bfc4"), 0.35)
		var dark := Build.mat("#3b4145", 1.0, Color.WHITE, 0.4)
		b.box(Vector3(-0.29, 0.06, 0), Vector3(0.02, 0.8, 0.58), steel)
		b.box(Vector3(0.29, 0.06, 0), Vector3(0.02, 0.8, 0.58), steel)
		b.box(Vector3(0, 0.06, 0.28), Vector3(0.6, 0.8, 0.02), steel)
		b.box(Vector3(0, 0.06, 0), Vector3(0.6, 0.02, 0.58), steel)
		b.box(Vector3(0, 0.84, 0), Vector3(0.6, 0.02, 0.58), steel)
		b.box(Vector3(0, 0.0, 0.03), Vector3(0.58, 0.07, 0.5), dark)
		b.pour(self)
		rack = hang(Vector3.ZERO)
		var wire := Build.metal(Color("#e8ecee"), 0.4)
		for y in [0.16, 0.5]:
			for i in 8:
				b.tube(Vector3(-0.25 + i * 0.0714, y, -0.24), Vector3(-0.25 + i * 0.0714, y, 0.22), 0.005, wire, 5)
			for z in [-0.24, 0.0, 0.22]:
				b.tube(Vector3(-0.26, y, z), Vector3(0.26, y, z), 0.006, wire, 5)
			for x in [-0.26, 0.26]:
				b.tube(Vector3(x, y + 0.09, -0.24), Vector3(x, y + 0.09, 0.22), 0.006, wire, 5)
			b.tube(Vector3(-0.26, y + 0.09, -0.24), Vector3(0.26, y + 0.09, -0.24), 0.006, wire, 5)
		b.pour(rack)
		door = hang(Vector3(0, 0.08, -0.29))
		b.box(Vector3(0, 0, -0.012), Vector3(0.594, 0.77, 0.024), front)
		b.box(Vector3(0, 0.02, 0.01), Vector3(0.54, 0.72, 0.02), steel)
		b.box(Vector3(0, 0.66, -0.028), Vector3(0.594, 0.11, 0.012), Build.mat("#23272b", 1.0, Color.WHITE, 0.25))
		b.tube(Vector3(-0.22, 0.6, -0.055), Vector3(0.22, 0.6, -0.055), 0.011, steel)
		for x in [-0.2, 0.2]:
			b.tube(Vector3(x, 0.6, -0.02), Vector3(x, 0.6, -0.055), 0.008, steel)
		b.pour(door)
		b.turned(Vector3(0.19, 0.715, -0.034), [[0.0, 0.0], [0.026, 0.0], [0.024, 0.02], [0.0, 0.02]], steel, 14, Basis(Vector3.RIGHT, -PI / 2))
		b.box(Vector3(0.0, 0.7, -0.036), Vector3(0.09, 0.03, 0.004), Build.glow(Color("#59d6ff"), 0.9))
		b.pour(door)
		b.box(Vector3(-0.2, 0.705, -0.036), Vector3(0.022, 0.022, 0.006), Build.glow(Color("#54ff8a"), 2.5))
		light = b.pour(door)
		light.visible = false

	func pose(k: float) -> void:
		door.rotation.x = -k * PI * 0.495
		rack.position.z = -0.3 * k
		aim = Vector3(0, lerpf(0.66, 0.55, k), lerpf(-0.32, -0.42, k))
		if sill:
			sill.disabled = k < 0.4 or not bars

	func turn_to(on: bool) -> void:
		super(on)
		bars = game.furn.lay_down(self, on)

	func hint(_robot) -> String:
		if running > 0.0 or ran:
			return ""
		if not open:
			return "Start" if game.left("dish") == 0 else "Open"
		return "Close"

	func use(_robot) -> void:
		if running > 0.0 or ran:
			return
		if not open and game.left("dish") == 0:
			running = 6.0
			light.visible = true
			game.happened("start dishwasher", self)
		else:
			turn_to(not open)
			game.happened("open" if open else "close", self)

	func takes(item: Item) -> bool:
		return item.kind == "dish"

	func put(item: Item, robot) -> bool:
		if not open or swing < 0.6:
			robot.say("It is shut")
			return false
		if item.kind != "dish":
			return false
		var i := inside.size()
		inside.append(item)
		item.home = true
		item.at_home = self
		var t := Transform3D(Basis(Vector3.RIGHT, PI / 2 * 0.9 if item.size.y < 0.05 else PI) , Vector3(-0.19 + 0.075 * (i % 6), 0.6 if i < 6 else 0.26, -0.12 + 0.2 * (i / 6 % 2)))
		if item.size.y >= 0.05:
			t.origin.y += item.size.y
		item.game.nest(item, rack, t)
		return true

	func step(d: float) -> void:
		super(d)
		if running > 0.0:
			running -= d
			if running <= 0.0:
				ran = true


# ---- the toy box ----------------------------------------------------------------------------------------------------------
class ToyBox extends Fixture:
	var lid: Node3D
	var inside: Array[Item] = []
	var broad := 0.95

	func _init() -> void:
		kind = "toy box"
		label = "toy box"
		aim = Vector3(0, 0.45, 0)
		open = true
		swing = 1.0

	func build(wood: Material, paint: Material, look_: Dictionary, r: RandomNumberGenerator, toys: Array) -> void:
		var b := Build.new()
		var w := broad
		for x in [-w / 2 + 0.015, w / 2 - 0.015]:
			b.box(Vector3(x, 0.05, 0), Vector3(0.03, 0.4, 0.5), paint)
		for z in [-0.235, 0.235]:
			b.box(Vector3(0, 0.05, z), Vector3(w, 0.4, 0.03), paint)
			b.box(Vector3(0, 0.04, z * 1.03), Vector3(w + 0.03, 0.05, 0.035), wood)
			b.box(Vector3(0, 0.41, z * 1.03), Vector3(w + 0.03, 0.045, 0.035), wood)
		b.box(Vector3(0, 0.05, 0), Vector3(w, 0.02, 0.48), wood)
		for x in [-w / 2 + 0.05, w / 2 - 0.05]:
			for z in [-0.2, 0.2]:
				b.box(Vector3(x, 0, z), Vector3(0.05, 0.06, 0.05), wood)
		for i in 3:  # coloured stars and dots on the front
			b.turned(Vector3((i - 1) * 0.26, 0.24, -0.252), [[0.0, 0.0], [0.075, 0.0], [0.07, 0.012], [0.0, 0.012]], look_.cloth[i % look_.cloth.size()], 5 if i == 1 else 18, Basis(Vector3.RIGHT, -PI / 2))
		b.pour(self)
		lid = hang(Vector3(0, 0.455, 0.25))
		b.box(Vector3(0, 0, -0.25), Vector3(w + 0.05, 0.035, 0.53), wood)
		b.box(Vector3(0, -0.02, -0.5), Vector3(0.14, 0.03, 0.03), paint)
		b.pour(lid)
		pose(1.0)
		if Build.seen:  # some toys are in it already: that is how one knows what it is for
			for i in 4:
				var n := Build.model(toys[i % toys.size()], 0.0)
				var s := Build.size(toys[i % toys.size()])
				var k := 0.24 / maxf(s.x, maxf(s.y, s.z))
				n.scale = Vector3.ONE * k
				n.position = Vector3(-0.3 + 0.2 * i, 0.14 + 0.05 * (i % 2), 0.08 * (1 - 2 * (i % 2)))
				n.rotation = Vector3(0.3 * i, i * 1.9, 0.2)
				add_child(n)

	func pose(k: float) -> void:
		lid.rotation.x = k * 1.85

	func hint(_robot) -> String:
		return "Shut the lid" if open else "Open the lid"

	func use(_robot) -> void:
		turn_to(not open)
		game.happened("open" if open else "close", self)

	func takes(item: Item) -> bool:
		return item.kind in ["toy", "ball"]

	func put(item: Item, robot) -> bool:
		if not open or swing < 0.5:
			robot.say("The lid is shut")
			return false
		inside.append(item)
		item.home = true
		item.at_home = self
		var i := inside.size() - 1
		var big := maxf(item.size.x, maxf(item.size.y, item.size.z))
		var t := Transform3D(Basis.from_euler(Vector3(0.4 * (i % 3 - 1), i * 1.7, 0.3 * (i % 2))), Vector3(-0.32 + 0.21 * (i % 4), 0.27 + 0.07 * (i / 4), 0.09 * (1 - 2 * (i % 2)) - 0.02))
		if big > 0.3:
			t.basis = t.basis.scaled(Vector3.ONE * 0.3 / big)
		game.nest(item, self, t)
		return true

	func give_back() -> Item:  # the dog helps itself
		return inside.pop_back() if inside else null


# ---- three bins ----------------------------------------------------------------------------------------------------------------
class Bin extends Fixture:
	var what := "paper"
	const TONE := {"paper": Color("#2f6fb8"), "bottle": Color("#e3b12c"), "scrap": Color("#4c9a4a")}
	const SAYS := {"paper": "paper bin", "bottle": "bottle and can bin", "scrap": "food scraps bin"}

	func _init(w: String) -> void:
		what = w
		kind = "bin " + w
		label = SAYS[w]
		aim = Vector3(0, 0.55, 0)

	func build(samples: Array) -> void:
		var b := Build.new()
		var m := Build.mat("#" + TONE[what].to_html(false), 1.0, Color.WHITE, 0.45)
		var dark := Build.mat("#2a2c30", 1.0, Color.WHITE, 0.7)
		# a tapered tub, open above
		var lo := Vector2(0.125, 0.12)
		var hi := Vector2(0.165, 0.155)
		var y0 := 0.0
		var y1 := 0.52
		var c := [Vector2(-1, -1), Vector2(1, -1), Vector2(1, 1), Vector2(-1, 1)]
		for i in 4:
			var p: Vector2 = c[i]
			var q: Vector2 = c[(i + 1) % 4]
			var a := Vector3(p.x * lo.x, y0, p.y * lo.y)
			var e := Vector3(q.x * lo.x, y0, q.y * lo.y)
			var g := Vector3(q.x * hi.x, y1, q.y * hi.y)
			var k := Vector3(p.x * hi.x, y1, p.y * hi.y)
			b.quad(m, e, a, k, g, 0.8, 1.0)
			b.quad(dark, a, e, g, k, 0.5, 0.9)
			var rim := (k + g) / 2
			b.box(rim, Vector3(absf(g.x - k.x) + 0.03, 0.03, absf(g.z - k.z) + 0.03), m)
		b.box(Vector3(0, 0.3, 0), Vector3(0.27, 0.01, 0.26), dark)
		b.pour(self)
		if not Build.seen:
			return
		var s := Sprite3D.new()  # a sign on its front that tells what goes in
		s.texture = Lib.icon({"paper": "cardboard-box", "bottle": "standing-potion", "scrap": "shiny-apple"}[what])
		s.pixel_size = 0.17 / maxf(s.texture.get_width(), 1.0)
		s.position = Vector3(0, 0.32, -0.158)
		s.rotation = Vector3(0.09, PI, 0)
		s.shaded = true
		s.modulate = Color(1, 1, 1)
		add_child(s)
		for i in samples.size():  # and what is in it already
			var id: String = samples[i]
			var z := Build.size(id)
			var n := Build.model(id)
			var k := 0.17 / maxf(z.x, maxf(z.y, z.z))
			n.scale = Vector3.ONE * k
			n.position = Vector3(-0.06 + 0.07 * i, 0.4 + 0.03 * (i % 2), 0.05 - 0.06 * i)
			n.rotation = Vector3(0.9, i * 2.0, 0.5)
			add_child(n)

	func takes(item: Item) -> bool:
		return item.kind in ["paper", "bottle", "scrap"]

	func put(item: Item, robot) -> bool:
		if item.kind != what:
			game.wrong_bin(item, self)
			return true
		item.home = true
		item.at_home = self
		game.nest(item, self, Transform3D(Basis.from_euler(Vector3(1.0, item.get_index(), 0.4)), Vector3(0, 0.3, 0)))
		item.look_away()
		return true


# ---- washing machine and line ---------------------------------------------------------------------------------------------------
class Washer extends Fixture:
	var left := 20.0  # seconds until it is done
	var empty := false
	var flap: Node3D
	var hole: MeshInstance3D
	var lamp: MeshInstance3D
	var drum: Node3D

	func _init() -> void:
		kind = "washing machine"
		label = "washing machine"
		aim = Vector3(0, 0.45, -0.34)

	func build(id: String, cloths: Array) -> void:
		if Build.seen:
			add_child(Build.model(id, 0.86))
		var s := Build.size(id, 0.86)
		var b := Build.new()
		var front := -s.z / 2 - 0.012
		var dark := Build.mat("#17191c", 1.0, Color.WHITE, 0.5)
		var flat := Basis(Vector3.RIGHT, -PI / 2)
		b.turned(Vector3(0, 0.41, front + 0.012), [[0.0, 0.0], [0.175, 0.0], [0.175, 0.012], [0.0, 0.012]], dark, 24, flat)
		hole = b.pour(self)
		hole.visible = false
		drum = hang(Vector3(0, 0.41, front - 0.004))
		for i in 5:
			var a := i * TAU / 5
			b.ball(Vector3(cos(a) * 0.075, sin(a) * 0.075, 0.0), 0.06, cloths[i % cloths.size()], 0.8, 10)
		b.pour(drum)
		drum.scale.z = 0.25
		flap = hang(Vector3(-0.19, 0.41, front - 0.01))
		var ring := Build.metal(Color("#d6dadd"), 0.25)
		b.turned(Vector3(0.19, 0, 0), [[0.15, 0.0], [0.195, 0.0], [0.19, 0.035], [0.15, 0.03], [0.15, 0.0]], ring, 24, flat)
		b.turned(Vector3(0.19, 0, -0.01), [[0.15, 0.0], [0.08, 0.02], [0.0, 0.025]], Build.glass(), 20, flat)
		b.pour(flap)
		b.box(Vector3(0.2, 0.765, front - 0.002), Vector3(0.05, 0.03, 0.01), Build.glow(Color("#ff9a3c"), 2.0))
		lamp = b.pour(self)

	func pose(k: float) -> void:
		flap.rotation.y = -k * 1.9
		hole.visible = k > 0.05

	func hint(_robot) -> String:
		if left > 0.0 or empty:
			return ""
		return "Take out the washing"

	func use(_robot) -> void:
		if left > 0.0 or empty:
			return
		empty = true
		turn_to(true)
		drum.visible = false
		game.washing_out(self)

	func step(d: float) -> void:
		super(d)
		if left > 0.0:
			left -= d
			drum.rotation.z += 5.0 * d
			if left <= 0.0:
				lamp.visible = false
				game.happened("washing done", self)


class Line extends Fixture:
	var hung: Array[Item] = []
	var many := 4
	var long := 3.2

	func _init() -> void:
		kind = "washing line"
		label = "washing line"
		aim = Vector3(0, 1.55, 0)

	func build() -> void:
		var b := Build.new()
		var post := Build.metal(Color("#7d8a86"), 0.5)
		var rope := Build.mat("#f0ead8", 1.0, Color.WHITE, 0.9)
		for x in [-long / 2 - 0.25, long / 2 + 0.25]:
			b.tube(Vector3(x, -0.05, 0), Vector3(x, 1.95, 0), 0.03, post)
			b.tube(Vector3(x, 1.86, -0.35), Vector3(x, 1.86, 0.35), 0.022, post)
		for z in [-0.3, 0.0, 0.3]:
			var last := Vector3(-long / 2 - 0.25, 1.88, z)
			for i in range(1, 9):
				var t := i / 8.0
				var p := Vector3(lerpf(-long / 2 - 0.25, long / 2 + 0.25, t), 1.88 - 0.13 * sin(PI * t), z)
				b.tube(last, p, 0.007, rope, 5)
				last = p
		b.pour(self)

	func slot(i: int) -> Vector3:
		return Vector3((i - (many - 1) / 2.0) * minf(0.72, long / many), 1.74, 0.0)

	func point() -> Vector3:
		return global_transform * (slot(mini(hung.size(), many - 1)) - UP * 0.25)

	func takes(item: Item) -> bool:
		return item.kind == "garment"

	func put(item: Item, _robot) -> bool:
		if item.kind != "garment":
			return false
		var i := hung.size()
		hung.append(item)
		item.home = true
		item.at_home = self
		game.nest(item, self, Transform3D(Basis(), slot(i) - UP * item.size.y))
		return true


# ---- books ---------------------------------------------------------------------------------------------------------------------------
class Shelf extends Fixture:
	const TONES := [Color("#b23a34"), Color("#2e6aa8"), Color("#3f8a4c"), Color("#d99a2b"), Color("#7a4a94")]
	var rows := []  # {"y", "tone": number, "gaps": [x ...]}
	var broad := 1.1

	func _init() -> void:
		kind = "book shelf"
		label = "book shelf"
		aim = Vector3(0, 1.0, -0.1)

	func build(wood: Material, want: Array, r: RandomNumberGenerator) -> void:  # want: how many gaps each colour needs, by number
		var b := Build.new()
		var w := broad
		var high := 1.92
		for x in [-w / 2 + 0.0125, w / 2 - 0.0125]:
			b.box(Vector3(x, 0, 0), Vector3(0.025, high, 0.29), wood)
		b.box(Vector3(0, 0, 0.137), Vector3(w, high, 0.012), wood)
		var levels := [0.06, 0.44, 0.82, 1.2, 1.56, high - 0.025]
		for y in levels:
			b.box(Vector3(0, y, 0), Vector3(w - 0.03, 0.025, 0.28), wood)
		b.box(Vector3(0, 0, -0.12), Vector3(w - 0.04, 0.06, 0.02), wood)
		for k in 5:
			var y: float = levels[k] + 0.025
			var gaps := []
			for i in want[k]:
				gaps.append(-w / 2 + 0.17 + (w - 0.34) * (i + 0.5) / want[k] + r.randf_range(-0.05, 0.05))
			rows.append({"y": y, "tone": k, "gaps": gaps})
			var x := -w / 2 + 0.035
			while x < w / 2 - 0.06:
				var t := r.randf_range(0.024, 0.048)
				var tall := r.randf_range(0.2, 0.29)
				var gone := false
				for g in gaps:
					if absf(x + t / 2 - g) < 0.058:
						gone = true
						x = g + 0.058
						break
				if gone:
					continue
				if x + t > w / 2 - 0.03:
					break
				var tone: Color = TONES[k].lightened(r.randf_range(0.0, 0.25)).darkened(r.randf_range(0.0, 0.25))
				var m := Build.mat("#" + tone.to_html(false), 1.0, Color.WHITE, 0.7)
				b.box(Vector3(x + t / 2, y, -0.02), Vector3(t - 0.003, tall, 0.19), m, "b")
				if Build.seen:
					b.box(Vector3(x + t / 2, y + tall * 0.72, -0.021), Vector3(t - 0.002, 0.018, 0.19), Build.mat("#e8d9a8", 1.0, Color.WHITE, 0.5), "bk")
				x += t
				if r.randf() < 0.05:
					x += 0.05
		b.pour(self)

	func gap_for(item: Item) -> Vector3:
		var row: Dictionary = rows[item.shade]
		return Vector3(row.gaps[0] if row.gaps else 0.0, row.y + 0.12, -0.12)

	func takes(item: Item) -> bool:
		return item.kind == "book"

	func put(item: Item, robot) -> bool:
		if item.kind != "book":
			return false
		var row: Dictionary = rows[item.shade]
		if row.gaps.is_empty():
			return false
		var x: float = row.gaps.pop_front()
		item.home = true
		item.at_home = self
		game.nest(item, self, Transform3D(Basis(Vector3(0, 0, 1), Vector3(1, 0, 0), Vector3(0, 1, 0)), Vector3(x - item.size.y / 2, row.y + 0.125, -0.02)))
		return true


# ---- the bed ---------------------------------------------------------------------------------------------------------------------------
class Bed extends Fixture:
	var size := Vector3(1.5, 0.5, 2.0)
	var sheet: MeshInstance3D
	var pulled := [false, false]
	var pillows := 0
	var need := 1
	var cloth: Material
	var under: Material

	func _init() -> void:
		kind = "bed"
		label = "bed"
		more = 0.45

	func build(wood: Material, c: Material, white: Material, two: bool) -> void:  # the head is at +z (the wall), the foot toward -z
		size.x = 1.55 if two else 1.05
		need = 2 if two else 1
		cloth = c
		var b := Build.new()
		var w := size.x
		b.box(Vector3(0, 0.12, 0.0), Vector3(w + 0.06, 0.16, size.z), wood)
		b.box(Vector3(0, 0.0, size.z / 2 - 0.02), Vector3(w + 0.1, 0.98, 0.05), wood)
		b.box(Vector3(0, 0.0, -size.z / 2 + 0.0), Vector3(w + 0.1, 0.42, 0.05), wood)
		for x in [-w / 2 - 0.0, w / 2 + 0.0]:
			b.box(Vector3(x, 0, 0), Vector3(0.06, 0.3, size.z), wood)
		b.box(Vector3(0, 0.28, 0), Vector3(w - 0.02, 0.2, size.z - 0.08), white)
		b.pour(self)
		_sheet()

	func corner(i: int) -> Vector3:
		return Vector3((size.x / 2 - 0.1) * (1 if i == 0 else -1), 0.5, -size.z / 2 + 0.3)

	func made() -> bool:
		return pulled[0] and pulled[1] and pillows >= need

	func point() -> Vector3:
		if pillows < need:
			return global_transform * Vector3((pillows - (need - 1) * 0.5) * 0.7, 0.55, size.z / 2 - 0.35)
		return global_transform * corner(0 if not pulled[0] else 1)

	func _sheet() -> void:  # the blanket: how crumpled depends on the corners already pulled straight
		if sheet:
			sheet.queue_free()
			sheet = null
		if not Build.seen:
			return
		var mess := 0.5 * (float(not pulled[0]) + float(not pulled[1]))
		var b := Build.new()
		var nx := 22
		var nz := 26
		var w := size.x + 0.22
		var l := size.z * 0.74
		var p := func(i: int, k: int) -> Vector3:
			var u := float(i) / nx
			var v := float(k) / nz
			var left_ := clampf(1.0 - u * 1.4, 0.0, 1.0) * float(not pulled[1]) + clampf(u * 1.4 - 0.4, 0.0, 1.0) * float(not pulled[0])
			var x := (u - 0.5) * w
			var z := -size.z / 2 + 0.03 + v * l
			var y := 0.5
			var over := maxf(0.0, absf(x) - size.x / 2 + 0.02)
			if over > 0.0:
				y -= over * 2.4
				x = signf(x) * (size.x / 2 + 0.015 + over * 0.12)
			z += left_ * (0.5 * (1.0 - v) + 0.09 * sin(u * 9.0))
			x += left_ * 0.12 * sin(v * 7.0 + 1.0)
			y += left_ * (0.085 * sin(u * 13.0 + v * 6.0) * sin(v * 11.0 - u * 4.0) + 0.08 + 0.1 * maxf(0.0, sin(u * 5.0 + v * 9.0)))
			return Vector3(x, y + 0.012 * sin(u * 30.0) * mess, z)
		for i in nx:
			for k in nz:
				b.quad(cloth, p.call(i, k), p.call(i + 1, k), p.call(i + 1, k + 1), p.call(i, k + 1))
				b.quad(cloth, p.call(i + 1, k) - UP * 0.004, p.call(i, k) - UP * 0.004, p.call(i, k + 1) - UP * 0.004, p.call(i + 1, k + 1) - UP * 0.004)
		sheet = b.pour(self)

	func hint(robot) -> String:
		if pulled[0] and pulled[1]:
			return ""
		return "Pull the blanket straight" if nearest(robot) >= 0 else ""

	func nearest(robot) -> int:
		var best := -1
		var least := 1.35
		for i in 2:
			if not pulled[i]:
				var c := global_transform * corner(i)
				var d := Vector2(c.x - robot.global_position.x, c.z - robot.global_position.z).length()
				if d < least:
					least = d
					best = i
		return best

	func use(robot) -> void:
		var i := nearest(robot)
		if i >= 0:
			pulled[i] = true
			_sheet()
			game.happened("blanket", self)

	func takes(item: Item) -> bool:
		return item.kind == "pillow"

	func put(item: Item, _robot) -> bool:
		if item.kind != "pillow" or pillows >= need:
			return false
		item.home = true
		item.at_home = self
		game.nest(item, self, Transform3D(Basis(Vector3.RIGHT, 0.25), Vector3((pillows - (need - 1) * 0.5) * 0.72, 0.5, size.z / 2 - 0.36)))
		pillows += 1
		return true


# ---- closed cupboards: something may be in them ---------------------------------------------------------------------------------------
class Closet extends Fixture:
	var doors: Array[Node3D] = []
	var searched := false
	var holds := ""  # "broom" "keys" "" ...
	var size := Vector3(0.9, 1.95, 0.5)
	var drawers := false
	var secret: Node3D

	func _init() -> void:
		kind = "cupboard"
		label = "cupboard"

	func build(wood: Material, front: Material, how: String, r: RandomNumberGenerator, look_: Dictionary) -> void:
		drawers = how == "drawers"
		size = {"tall": Vector3(0.9, 1.95, 0.48), "low": Vector3(0.95, 0.86, 0.44), "drawers": Vector3(0.9, 0.84, 0.46)}[how]
		label = "chest of drawers" if drawers else "cupboard"
		aim = Vector3(0, minf(size.y * 0.72, 1.15), -size.z / 2)
		var b := Build.new()
		var s := size
		var t := 0.025
		for x in [-s.x / 2 + t / 2, s.x / 2 - t / 2]:
			b.box(Vector3(x, 0.05, 0), Vector3(t, s.y - 0.05, s.z), wood)
		b.box(Vector3(0, 0.05, 0), Vector3(s.x, t, s.z), wood)
		b.box(Vector3(0, s.y - t, -0.005), Vector3(s.x + 0.03, t, s.z + 0.03), wood)
		b.box(Vector3(0, 0.05, s.z / 2 - 0.006), Vector3(s.x, s.y - 0.05, 0.012), wood)
		b.box(Vector3(0, 0.0, 0.02), Vector3(s.x - 0.04, 0.05, s.z - 0.06), Build.mat("#2c2a28", 1.0, Color.WHITE, 0.8))
		var knob := Build.metal(Color("#c9a25a") if r.randf() < 0.5 else Color("#c0c6ca"), 0.3)
		b.pour(self)
		if drawers:
			var n := 3
			for i in n:
				var y := 0.08 + (s.y - 0.12) * i / n
				var hh := (s.y - 0.12) / n - 0.012
				var d := hang(Vector3(0, y, 0))
				b.box(Vector3(0, 0, -s.z / 2 - 0.004), Vector3(s.x - 0.06, hh, 0.022), front)
				b.box(Vector3(0, 0.02, -s.z / 2 - 0.012), Vector3(s.x - 0.14, hh - 0.05, 0.012), front)
				b.box(Vector3(0, 0.02, 0.0), Vector3(s.x - 0.09, 0.012, s.z - 0.06), wood)
				for x in [-s.x / 2 + 0.05, s.x / 2 - 0.05]:
					b.box(Vector3(x, 0.02, 0), Vector3(0.012, hh * 0.6, s.z - 0.06), wood)
				for x in [-0.18, 0.18]:
					b.ball(Vector3(x, hh * 0.52, -s.z / 2 - 0.035), 0.018, knob)
				for k in 4:  # folded things
					b.box(Vector3(-0.3 + 0.2 * k, 0.035, 0.02 * (k % 2)), Vector3(0.17, 0.05 + 0.02 * (k % 3), 0.28), look_.cloth[(i + k) % look_.cloth.size()])
				b.pour(d)
				doors.append(d)
		else:
			b.box(Vector3(0, s.y * 0.8 if how == "tall" else s.y * 0.5, 0), Vector3(s.x - 0.04, 0.02, s.z - 0.05), wood)
			b.pour(self)
			for e in [-1.0, 1.0]:
				var d := hang(Vector3(e * (s.x / 2 - 0.004), 0.07, -s.z / 2))
				var w := s.x / 2 - 0.006
				var hh := s.y - 0.11
				b.box(Vector3(-e * w / 2, 0, -0.011), Vector3(w, hh, 0.022), front)
				b.box(Vector3(-e * w / 2, 0.07, -0.025), Vector3(w - 0.14, hh - 0.14, 0.012), front)
				b.tube(Vector3(-e * (w - 0.045), hh * 0.5 - 0.06, -0.05), Vector3(-e * (w - 0.045), hh * 0.5 + 0.08, -0.05), 0.009, knob)
				b.pour(d)
				doors.append(d)
			for i in 3:
				var high := 0.12 + 0.05 * (i % 2)
				b.box(Vector3(-0.28 + 0.27 * i, (s.y * 0.8 if how == "tall" else s.y * 0.5) + 0.02, 0.02), Vector3(0.22, high, 0.26), [look_.wood, look_.cloth[0], look_.cloth[1]][i])
			if how == "tall":  # coats
				b.tube(Vector3(-s.x / 2, 1.42, 0), Vector3(s.x / 2, 1.42, 0), 0.012, knob)
				for i in 3:
					b.box(Vector3(-0.32 + 0.1 * i, 0.62, 0.0), Vector3(0.05, 0.78, 0.34), look_.cloth[i % look_.cloth.size()])
		if not b.empty():
			b.pour(self)

	func pose(k: float) -> void:
		if drawers:
			for i in doors.size():
				doors[i].position.z = -k * (0.32 - 0.09 * (2 - i) if i > 0 else 0.1)
		else:
			doors[0].rotation.y = k * 1.85
			doors[1].rotation.y = -k * 1.85

	func hint(_robot) -> String:
		return "Close" if open else "Open"

	func use(robot) -> void:
		turn_to(not open)
		robot.shove(global_transform.basis * Vector3(0, 0, -1), 2.6)
		if open and not searched:
			searched = true
			game.searched(self)
		game.happened("open drawer" if drawers and open else "open" if open else "close", self)


# ---- where the robot loads ------------------------------------------------------------------------------------------------------------
class Dock extends Fixture:
	var bars := []

	func _init() -> void:
		kind = "charger"
		label = "charging station"
		aim = Vector3(0, 0.3, -0.35)

	func build() -> void:
		var b := Build.new()
		var white := Build.mat("#eef1f3", 1.0, Color.WHITE, 0.35)
		var dark := Build.mat("#30363c", 1.0, Color.WHITE, 0.5)
		b.turned(Vector3(0, 0, -0.38), [[0.36, 0.0], [0.35, 0.02], [0.31, 0.03], [0.0, 0.03]], dark, 28)
		b.turned(Vector3(0, 0.031, -0.38), [[0.27, 0.0], [0.27, 0.003], [0.23, 0.003], [0.23, 0.0]], Build.glow(Color("#39e0a0"), 2.0), 28)
		b.box(Vector3(0, 0, 0.0), Vector3(0.42, 1.15, 0.09), white)
		b.box(Vector3(0, 0.06, -0.047), Vector3(0.3, 1.02, 0.012), dark)
		b.box(Vector3(0, 0.88, -0.056), Vector3(0.2, 0.1, 0.01), Build.glow(Color("#39e0a0"), 0.8))
		for x in [-0.06, 0.06]:
			b.box(Vector3(x, 0.5, -0.07), Vector3(0.025, 0.09, 0.04), Build.metal(Color("#e0b050"), 0.3))
		b.pour(self)


# ---- a heap to sweep ----------------------------------------------------------------------------------------------------------------------
class Mess extends Fixture:
	var left := 3
	var heap: MultiMeshInstance3D
	var seen_at := false

	func _init() -> void:
		kind = "mess"
		label = "confetti"
		aim = Vector3(0, 0.05, 0)

	func build(wide: float, tones: Array, seed_: int) -> void:
		if not Build.seen:
			return
		var q := RandomNumberGenerator.new()
		q.seed = seed_
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true
		var one := QuadMesh.new()
		one.size = Vector2(0.045, 0.035)
		one.orientation = PlaneMesh.FACE_Y
		mm.mesh = one
		mm.instance_count = 230
		for i in mm.instance_count:
			var a := q.randf() * TAU
			var far := absf(q.randfn(0, 0.42)) * wide
			var y := 0.012 + 0.07 * exp(-far * far * 12.0) * q.randf() + 0.004 * q.randf()
			mm.set_instance_transform(i, Transform3D(Basis.from_euler(Vector3(q.randf_range(-0.5, 0.5), q.randf() * TAU, q.randf_range(-0.5, 0.5))), Vector3(cos(a) * far, y, sin(a) * far)))
			mm.set_instance_color(i, tones[q.randi() % tones.size()])
		heap = MultiMeshInstance3D.new()
		heap.multimesh = mm
		var m := StandardMaterial3D.new()
		m.vertex_color_use_as_albedo = true
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
		m.roughness = 0.6
		heap.material_override = m
		heap.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(heap)

	func swept(way: Vector3) -> void:
		left -= 1
		if heap:
			heap.multimesh.visible_instance_count = [0, 70, 150, 230][clampi(left, 0, 3)]
			heap.position += way * 0.06
			Look.burst("confetti", global_position + UP * 0.1, {"size": 0.5, "more": 0.6})


# ---- the cot with the baby ---------------------------------------------------------------------------------------------------------------------
class Cot extends Fixture:
	var sleep := 1.0  # 1 fast asleep, 0 awake
	var awake := false
	var cries := 0.0
	var rocks := 0
	var tilt := 0.0
	var body: Node3D

	func _init() -> void:
		kind = "baby"
		label = "baby"
		aim = Vector3(0, 0.75, 0)

	func build(wood: Material, cloth: Material, white: Material) -> void:
		body = hang(Vector3.ZERO)
		var b := Build.new()
		var w := 1.1
		var d := 0.62
		b.box(Vector3(0, 0.28, 0), Vector3(w - 0.04, 0.05, d - 0.04), wood)
		b.box(Vector3(0, 0.33, 0), Vector3(w - 0.08, 0.1, d - 0.08), white)
		for x in [-w / 2, w / 2]:
			b.box(Vector3(x, 0.12, 0), Vector3(0.035, 0.85, d), wood)
			b.tube(Vector3(x, 0.02, -d / 2 - 0.06), Vector3(x, 0.02, d / 2 + 0.06), 0.022, wood)
		for z in [-d / 2, d / 2]:
			b.box(Vector3(0, 0.86, z), Vector3(w, 0.04, 0.03), wood)
			b.box(Vector3(0, 0.26, z), Vector3(w, 0.04, 0.03), wood)
			for i in 12:
				b.box(Vector3(-w / 2 + w * (i + 0.5) / 12, 0.28, z), Vector3(0.018, 0.6, 0.018), wood, "tb")
		# under the blanket
		b.ball(Vector3(-0.12, 0.47, 0), 0.2, cloth, 0.55, 16)
		b.ball(Vector3(0.05, 0.46, 0.02), 0.19, cloth, 0.5, 16)
		var skin := Build.mat("#f0c4a4", 1.0, Color.WHITE, 0.6)
		b.box(Vector3(0.36, 0.43, 0), Vector3(0.28, 0.05, 0.34), white)
		b.ball(Vector3(0.33, 0.54, 0), 0.095, skin, 0.95, 18)
		b.ball(Vector3(0.355, 0.57, 0), 0.093, Build.mat("#8a5a34", 1.0, Color.WHITE, 0.9), 0.85, 18)
		b.ball(Vector3(0.12, 0.53, -0.1), 0.04, skin, 0.8, 10)
		b.pour(body)

	func hint(_robot) -> String:
		return "Rock the cot" if awake or sleep < 0.75 else ""

	func use(_robot) -> void:
		tilt = 1.0
		rocks += 1
		game.rocked(self)

	func step(d: float) -> void:
		if tilt > 0.0 or awake:
			tilt = maxf(0.0, tilt - 0.7 * d)
			body.rotation.x = 0.1 * sin(cries * 7.0 + tilt * 9.0) * (tilt + (0.25 if awake else 0.0))
			cries += d
