extends RefCounted
## Small machines and corners of the kitchen, made at the bench: toaster, coffee machine, bin, the cat's basket and bowl, the note.

const J := preload("res://play/strange_kitchen/joinery.gd")
const Place := preload("res://play/strange_kitchen/place.gd")
const Use := preload("res://play/strange_kitchen/use.gd")
const Vessel := preload("res://play/strange_kitchen/vessel.gd")
const UP := Vector3.UP

var g: Node3D
var r: RandomNumberGenerator
var toaster: Node3D
var slot: Node3D
var toasting := 0.0
var lever: Node3D
var coffee: Node3D
var spout: Node3D
var brewing := 0.0
var brew_look: MeshInstance3D
var bin: Node3D
var cat_bowl: Node3D
var sink: Node3D
var note: Node3D


func _init(game: Node3D, chance: RandomNumberGenerator) -> void:
	g = game
	r = chance


func _solid(at: Transform3D, size: Vector3) -> void:
	g.house.block(at * Vector3(0, 0.5 * size.y, 0), size, at.basis)


## A toaster stands at t (front +z).
func make_toaster(t: Transform3D) -> void:
	var b := J.new()
	var c: Color = [Color("c9ccd0"), Color("b5483a"), Color("e8dcc0"), Color("5f8f96"), Color("2c2e31")][r.randi() % 5]
	var m := J.paint(c, 0.25, 0.85 if c == Color("c9ccd0") else 0.1)
	var dark := J.paint(Color("17181a"), 0.6)
	b.box(m, Vector3(0, 0.1, 0), Vector3(0.29, 0.17, 0.17), 0.028)
	b.box(dark, Vector3(0, 0.012, 0), Vector3(0.27, 0.024, 0.15), 0.004)
	for z: float in [-0.032, 0.032]:
		b.box(dark, Vector3(0, 0.1855, z), Vector3(0.2, 0.004, 0.024), 0.0)
	toaster = Node3D.new()
	g.add_child(toaster)
	toaster.global_transform = t
	toaster.add_child(b.node())
	lever = Node3D.new()
	toaster.add_child(lever)
	lever.position = Vector3(0.15, 0.14, 0)
	b.box(dark, Vector3(0.012, 0, 0), Vector3(0.03, 0.014, 0.045), 0.004)
	lever.add_child(b.node())
	_solid(t, Vector3(0.29, 0.185, 0.17))
	slot = Place.new()
	slot.label = "toaster"
	slot.takes = ["bread"]
	slot.wide = 0.15
	slot.room = "kitchen"
	toaster.add_child(slot)
	slot.position = Vector3(0, 0.15, -0.032)


func make_coffee(t: Transform3D) -> void:
	var b := J.new()
	var c: Color = [Color("26282b"), Color("a9443a"), Color("d8d2b8"), Color("8f9aa0")][r.randi() % 4]
	var m := J.paint(c, 0.3)
	var steel := J.paint(Color("c4c8cc"), 0.22, 0.95)
	b.box(m, Vector3(0, 0.17, -0.07), Vector3(0.22, 0.34, 0.16), 0.02)
	b.box(m, Vector3(0, 0.285, 0.055), Vector3(0.22, 0.11, 0.12), 0.02)
	b.box(m, Vector3(0, 0.012, 0.055), Vector3(0.22, 0.024, 0.14), 0.006)
	b.box(steel, Vector3(0, 0.026, 0.06), Vector3(0.16, 0.004, 0.1), 0.001)
	b.tube(steel, [Vector3(0, 0.235, 0.06), Vector3(0, 0.2, 0.06)], [0.02, 0.012], 12)
	b.box(steel, Vector3(0, 0.345, -0.03), Vector3(0.2, 0.008, 0.2), 0.003)
	coffee = Node3D.new()
	g.add_child(coffee)
	coffee.global_transform = t
	coffee.add_child(b.node())
	brew_look = MeshInstance3D.new()
	if J.seen:
		var q := CylinderMesh.new()
		q.top_radius = 0.003
		q.bottom_radius = 0.003
		q.height = 0.12
		brew_look.mesh = q
		brew_look.material_override = J.paint(Color(0.2, 0.1, 0.04), 0.1)
	brew_look.position = Vector3(0, 0.14, 0.06)
	brew_look.visible = false
	coffee.add_child(brew_look)
	_solid(t.translated_local(Vector3(0, 0, -0.07)), Vector3(0.22, 0.34, 0.16))
	spout = Place.new()
	spout.label = "under the spout"
	spout.takes = ["cup"]
	spout.wide = 0.1
	spout.room = "kitchen"
	coffee.add_child(spout)
	spout.position = Vector3(0, 0.03, 0.06)
	var k := Use.new()
	k.label = "coffee machine"
	k.big = 0.05
	k.word = func() -> String: return "press the coffee button" if brewing <= 0.0 else ""
	k.act = func() -> void:
		if is_instance_valid(spout.holds) and spout.holds and not g.cup_ready(spout.holds):
			brewing = 5.0
			spout.holds.food.ready = false
			g.tell("The coffee is running...")
		else:
			g.tell("Put a cup under the spout first")
	coffee.add_child(k)
	k.position = Vector3(0.07, 0.29, 0.118)
	var ring := J.new()
	ring.turned(J.shine(Color(0.3, 1.0, 0.5), 1.2), Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3.ZERO), [[0.016, 0.0], [0.014, 0.006], [0.0, 0.007]], 16)
	k.add_child(ring.node())
	g.uses.append(k)
	coffee.set_meta("button", k)


func make_bin(t: Transform3D) -> void:
	var b := J.new()
	var c: Color = [Color("c4c8cc"), Color("2c2e31"), Color("d8d2b8"), Color("5f7f86")][r.randi() % 4]
	b.turned(J.paint(c, 0.32, 0.6), Vector3.ZERO, [[0.0, 0.0], [0.13, 0.0], [0.135, 0.02], [0.145, 0.5], [0.147, 0.51]], 28)
	b.turned(J.paint(Color("1c1c1e"), 0.8), Vector3.ZERO, [[0.143, 0.511], [0.137, 0.505], [0.132, 0.36], [0.0, 0.35]], 28)
	b.box(J.paint(c, 0.32, 0.6), Transform3D(Basis(Vector3.RIGHT, -1.25), Vector3(0, 0.61, -0.17)), Vector3(0.28, 0.02, 0.27), 0.008)
	b.box(J.paint(Color("1c1c1e"), 0.6), Vector3(0, 0.02, 0.15), Vector3(0.09, 0.012, 0.06), 0.004)
	bin = Vessel.new()
	bin.kind = "bin"
	bin.label = "bin"
	bin.up = 0.48
	g.add_child(bin)
	bin.global_transform = t
	bin.add_child(b.node())
	_solid(t, Vector3(0.27, 0.51, 0.27))
	g.vessels.append(bin)


func make_cat_corner(t: Transform3D) -> void:
	var b := J.new()
	var c: Color = [Color("8c4a3a"), Color("3f5a6b"), Color("c4a15a"), Color("6b7a5a")][r.randi() % 4]
	b.turned(J.stuff("fabric/hessian_230_diff", 0.12, Color(0.85, 0.66, 0.42)), Vector3.ZERO, [[0.0, 0.0], [0.2, 0.0], [0.235, 0.03], [0.245, 0.1], [0.23, 0.115], [0.212, 0.1], [0.2, 0.05]], 28)
	b.turned(J.stuff("fluffy_fabric/polar_fleece_diff", 0.4, c), Vector3.ZERO, [[0.205, 0.045], [0.17, 0.062], [0.0, 0.055]], 28)
	var n := b.node()
	g.add_child(n)
	n.global_transform = t


func make_cat_bowl(t: Transform3D) -> void:
	var b := J.new()
	b.turned(J.paint(Color("d99a4a"), 0.3), Vector3.ZERO, [[0.0, 0.0], [0.085, 0.0], [0.092, 0.008], [0.076, 0.045], [0.07, 0.046], [0.06, 0.016], [0.0, 0.014]], 26)
	cat_bowl = Vessel.new()
	cat_bowl.kind = "cat bowl"
	cat_bowl.label = "cat's bowl"
	g.add_child(cat_bowl)
	cat_bowl.global_transform = t
	cat_bowl.add_child(b.node())
	g.vessels.append(cat_bowl)


func make_sink(at: Vector3) -> void:
	sink = Vessel.new()
	sink.kind = "sink"
	sink.label = "sink"
	g.add_child(sink)
	sink.global_position = at
	g.vessels.append(sink)


## The sheet of paper on the fridge.
func make_note(t: Transform3D) -> void:
	note = Use.new()
	note.label = "note"
	note.big = 0.1
	note.word = func() -> String: return "read the note"
	note.act = func() -> void: g.read_note()
	g.kitchen.fridge.leaves[0].node.add_child(note)  # it hangs on the door and swings with it
	note.global_transform = t
	var b := J.new()
	b.box(J.paint(Color("fff6cf"), 0.9), Vector3.ZERO, Vector3(0.17, 0.22, 0.002), 0.0)
	for i in 7:
		b.box(J.paint(Color("3a4a7a"), 0.9), Vector3(-0.01 * (i % 3), 0.07 - i * 0.024, 0.0015), Vector3(0.12 - 0.02 * (i % 3), 0.004, 0.001), 0.0)
	b.turned(J.paint(Color("d8402c"), 0.35), Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 0.098, 0.0)), [[0.013, 0.0], [0.013, 0.007], [0.0, 0.008]], 16)
	note.add_child(b.node())
	g.uses.append(note)


func step(d: float) -> void:
	if slot:
		var t = slot.holds
		if t and is_instance_valid(t) and t.food.toast < 1.0:
			toasting += d
			lever.position.y = 0.06
			if toasting > lerpf(9.0, 6.0, g.easy):
				t.food.toast = 1.0
				toasting = 0.0
				lever.position.y = 0.14
				g.toasted(t)
		elif t == null or not is_instance_valid(t):
			slot.holds = null
			toasting = 0.0
			lever.position.y = 0.14
	if coffee and brewing > 0.0:
		brewing -= d
		var t = spout.holds
		brew_look.visible = brewing > 0.0
		if t and is_instance_valid(t):
			t.food.what = "coffee"
			t.food.full = clampf(1.0 - brewing / 5.0, 0.0, 0.85)
			t.food.warm = 1.0
			t.show_food()
			if brewing <= 0.0:
				g.brewed(t)
		else:
			spout.holds = null
			brewing = 0.0
			brew_look.visible = false
			g.spill(coffee.global_transform * Vector3(0, 0, 0.6), "coffee", 0.2)
			g.lose(0.08, "coffee all over the place")
