extends RefCounted
## Makes the loose things: how they look, how big and heavy they are.

const Build := preload("res://play/tidy_up/build.gd")
const Style := preload("res://play/tidy_up/style.gd")
const Things := preload("res://play/tidy_up/things.gd")
const UP := Vector3.UP


## A thing of the library, scaled so that its longest side (or its width) is `long`.
static func model(g, kind: String, label: String, id: String, long: float, kilos: float, flat_ := false) -> Things.Item:
	var z := Build.size(id)
	var k := long / (maxf(z.x, z.z) if flat_ else maxf(z.x, maxf(z.y, z.z)))
	z *= k
	var t := Things.Item.new(g, kind, label, z, kilos)
	if Build.seen:
		t.dress(Build.model(id, 0.0))
		t.look.scale *= k
	return t


static func dish(g, r: RandomNumberGenerator, i: int) -> Things.Item:
	var t: Things.Item
	match i % 3:
		0: t = model(g, "dish", "plate", Style.pick(Style.PLATES, r), 0.25, 0.4, true)
		1: t = model(g, "dish", "cup", Style.pick(Style.CUPS, r), 0.125, 0.3)
		_: t = model(g, "dish", "bowl", Style.pick(Style.BOWLS, r), 0.17, 0.35, true)
	t.fragile = true
	return t


static func rubbish(g, r: RandomNumberGenerator, i: int) -> Things.Item:
	match i % 3:
		0:
			var id: String = Style.pick(Style.PAPER, r)
			return model(g, "paper", "paper box" if "box" in id else "paper cup" if "cup" in id else "carton", id, 0.17, 0.1)
		1:
			var id: String = Style.pick(Style.BOTTLES, r)
			return model(g, "bottle", "can" if "can" in id else "bottle", id, 0.13 if "can" in id else 0.24, 0.2)
	var id: String = Style.pick(Style.SCRAPS, r)
	return model(g, "scrap", "banana peel" if "banana" in id else "apple" if "apple" in id else "pizza" if "pizza" in id else "cake", id, 0.17, 0.12)


static func book(g, r: RandomNumberGenerator, tone: int) -> Things.Item:
	var t := Things.Item.new(g, "book", ["red book", "blue book", "green book", "yellow book", "purple book"][tone], Vector3(0.18, 0.045, 0.245), 0.4)
	t.shade = tone
	var b := Build.new()
	var c: Color = Things.Shelf.TONES[tone]
	var m := Build.mat("#" + c.lightened(0.1).to_html(false), 1.0, Color.WHITE, 0.6)
	b.box(Vector3(0, 0, 0), Vector3(0.18, 0.006, 0.245), m)
	b.box(Vector3(0, 0.039, 0), Vector3(0.18, 0.006, 0.245), m)
	b.box(Vector3(-0.087, 0.0, 0), Vector3(0.006, 0.045, 0.245), m)
	b.box(Vector3(0.002, 0.006, 0), Vector3(0.168, 0.033, 0.232), Build.mat("#f0e6cc", 1.0, Color.WHITE, 0.9))
	b.box(Vector3(0.01, 0.0452, 0.03), Vector3(0.1, 0.001, 0.09), Build.mat("#f3e7b8", 1.0, Color.WHITE, 0.5))
	t.look = b.pour(t)
	return t


static func pillow(g, r: RandomNumberGenerator) -> Things.Item:
	return model(g, "pillow", "pillow", Style.pick(["pillow/pillow_287c3f62", "pillow/pillow_c03d9385"], r), 0.52, 0.6)


static func garment(g, r: RandomNumberGenerator, i: int, cloth: Material) -> Things.Item:
	var what: String = ["shirt", "towel", "trousers", "small shirt"][i % 4]
	var z: Vector3 = {"shirt": Vector3(0.56, 0.6, 0.06), "towel": Vector3(0.5, 0.75, 0.05), "trousers": Vector3(0.4, 0.8, 0.06), "small shirt": Vector3(0.42, 0.42, 0.06)}[what]
	var t := Things.Item.new(g, "garment", what, z, 0.4)
	var b := Build.new()
	var w := z.x / 2
	var h := z.y
	var line: Array
	match what:  # its outline from the left edge, always as [x left, x right, y]
		"towel": line = [[-w, w, 0.0], [-w, w, h]]
		"trousers": line = [[-w * 0.95, -w * 0.12, 0.0], [-w * 0.85, -0.005, h * 0.62], [-w * 0.75, 0.0, h]]
		_: line = [[-w * 0.62, w * 0.62, 0.0], [-w * 0.6, w * 0.6, h * 0.55], [-w, w, h * 0.62], [-w * 0.9, w * 0.9, h * 0.8], [-w * 0.35, w * 0.35, h]]
	for mirror in ([false, true] if what == "trousers" else [false]):
		for k in line.size() - 1:
			var p: Array = line[k]
			var q: Array = line[k + 1]
			var n := 7
			for j in n:
				var f := func(e: Array, v: float) -> Vector3:
					var x: float = lerpf(e[0], e[1], v)
					if mirror:
						x = -x
					return Vector3(x, e[2], 0.018 * sin(x * 26.0 + e[2] * 5.0) * (1.0 - 0.6 * e[2] / h))
				var a: Vector3 = f.call(p, float(j) / n)
				var c: Vector3 = f.call(p, float(j + 1) / n)
				var d: Vector3 = f.call(q, float(j + 1) / n)
				var e2: Vector3 = f.call(q, float(j) / n)
				b.quad(cloth, a, c, d, e2)
				b.quad(cloth, c, a, e2, d)
	for x in [-w * 0.3, w * 0.3]:  # pegs
		b.box(Vector3(x, h - 0.05, 0), Vector3(0.02, 0.09, 0.03), Build.mat("#d9a35c"))
	t.look = b.pour(t)
	return t


static func basket(g, cloths: Array) -> Things.Item:
	var t := Things.Item.new(g, "basket", "washing basket", Vector3(0.58, 0.36, 0.42), 4.0)
	t.heavy = true
	var n := Node3D.new()
	var b := Build.new()
	var m := Build.mat("#e9edf0", 1.0, Color.WHITE, 0.5)
	for y in 5:
		var k := 0.86 + 0.028 * y
		for z in [-0.2, 0.2]:
			b.box(Vector3(0, 0.03 + 0.068 * y, z * k), Vector3(0.56 * k, 0.045, 0.014), m)
		for x in [-0.28, 0.28]:
			b.box(Vector3(x * k, 0.03 + 0.068 * y, 0), Vector3(0.014, 0.045, 0.4 * k), m)
	for i in 9:
		for z in [-0.195, 0.195]:
			b.box(Vector3(-0.24 + 0.06 * i, 0.03, z), Vector3(0.016, 0.31, 0.016), m)
	b.box(Vector3(0, 0.0, 0), Vector3(0.48, 0.03, 0.34), m)
	for x in [-0.3, 0.3]:
		b.tube(Vector3(x, 0.33, -0.09), Vector3(x, 0.33, 0.09), 0.018, m)
	n.add_child(Node3D.new())
	b.pour(n)
	for i in 6:  # the wet things in it
		b.ball(Vector3(-0.15 + 0.15 * (i % 3), 0.27 + 0.02 * (i % 2), -0.08 + 0.16 * (i / 3)), 0.12, cloths[i % cloths.size()], 0.6, 10)
	var load_ := b.pour(n)
	load_.name = "Load"
	load_.visible = false
	t.dress(n)
	return t


static func broom(g, r: RandomNumberGenerator) -> Things.Item:
	var t := Things.Item.new(g, "broom", "broom", Vector3(0.3, 1.35, 0.08), 0.9)
	var b := Build.new()
	var wood := Build.mat("wood_floor/kitchen_wood_diff", 0.5, Color("#d8a06a"))
	b.tube(Vector3(0, 0.16, 0), Vector3(0, 1.33, 0), 0.014, wood)
	b.box(Vector3(0, 0.14, 0), Vector3(0.3, 0.05, 0.06), Build.mat(["#c0392b", "#2d7fb8", "#3b8f4e"][r.randi() % 3]))
	for i in 15:
		var x := -0.14 + 0.02 * i
		for z in [-0.018, 0.012]:
			b.tube(Vector3(x * 1.08, 0.0, z * 1.6), Vector3(x, 0.145, z), 0.0085, Build.mat("#e4cf8a", 1.0, Color.WHITE, 0.9), 5)
	t.look = b.pour(t)
	return t


static func keys(g) -> Things.Item:
	var t := Things.Item.new(g, "keys", "the keys", Vector3(0.12, 0.03, 0.18), 0.2)
	var b := Build.new()
	var gold := Build.metal(Color("#f0c23c"), 0.25)
	var steel := Build.metal(Color("#d4dade"), 0.25)
	var n := Node3D.new()
	var last := Vector3(0.035, 0.015, 0.05)
	for i in range(1, 15):
		var a := i * TAU / 14
		var p := Vector3(cos(a) * 0.035, 0.015, 0.05 + sin(a) * 0.035)
		b.tube(last, p, 0.004, steel, 6)
		last = p
	for e in [[-0.45, gold], [0.15, steel], [0.7, gold]]:
		var o := Basis(UP, e[0])
		b.turned(Vector3(0, 0.008, 0.02) + o * Vector3(0, 0, -0.03), [[0.0, 0.0], [0.022, 0.0], [0.022, 0.006], [0.0, 0.006]], e[1], 14)
		b.box(Vector3(0, 0.008, 0.02) + o * Vector3(0, 0, -0.085), Vector3(0.01, 0.006, 0.09), e[1], "", e[0])
		for k in 2:
			b.box(Vector3(0, 0.008, 0.02) + o * Vector3(0.011, 0, -0.1 - 0.018 * k), Vector3(0.014, 0.006, 0.008), e[1], "", e[0])
	b.ball(Vector3(-0.03, 0.02, 0.1), 0.022, Build.mat("#e0453a", 1.0, Color.WHITE, 0.3), 1.0, 12)
	b.pour(n)
	n.scale = Vector3.ONE * 1.35
	t.dress(n)
	return t


static func balloon(g, r: RandomNumberGenerator) -> RigidBody3D:
	var b := RigidBody3D.new()
	b.mass = 0.25
	b.gravity_scale = 0.05
	b.linear_damp = 0.9
	b.angular_damp = 0.8
	b.collision_layer = 32
	b.collision_mask = 1 | 2 | 8 | 16 | 32
	var c := CollisionShape3D.new()
	c.shape = SphereShape3D.new()
	c.shape.radius = 0.17
	b.add_child(c)
	var m := PhysicsMaterial.new()
	m.bounce = 0.55
	b.physics_material_override = m
	if Build.seen:
		var q := Build.new()
		var tone := Color.from_hsv([0.0, 0.08, 0.14, 0.38, 0.56, 0.78, 0.9][r.randi() % 7], 0.72, 0.95)
		var skin := Build.mat("#" + tone.to_html(false), 1.0, Color.WHITE, 0.12)
		q.turned(Vector3(0, -0.21, 0), [[0.0, 0.0], [0.02, 0.005], [0.012, 0.025], [0.07, 0.08], [0.135, 0.17], [0.16, 0.25], [0.15, 0.32], [0.1, 0.38], [0.0, 0.405]], skin, 20)
		q.pour(b)
	else:
		r.randi()
	b.set_meta("balloon", true)
	return b


static func present(r: RandomNumberGenerator, s: Dictionary) -> RigidBody3D:
	var z := Vector3(r.randf_range(0.3, 0.5), r.randf_range(0.26, 0.42), r.randf_range(0.3, 0.46))
	var b := RigidBody3D.new()
	b.mass = 2.2
	b.linear_damp = 0.4
	b.angular_damp = 0.8
	b.collision_layer = 32
	b.collision_mask = 1 | 2 | 4 | 8 | 16 | 32
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = z
	c.position.y = z.y / 2
	b.add_child(c)
	b.center_of_mass_mode = RigidBody3D.CENTER_OF_MASS_MODE_CUSTOM
	b.center_of_mass = Vector3(0, z.y * 0.45, 0)
	var m := PhysicsMaterial.new()
	m.friction = 0.55
	b.physics_material_override = m
	var i = r.randi() % s.cloths.size()
	if Build.seen:
		var q := Build.new()
		var paper := Build.mat("#" + Color(s.cloths[i]).lightened(0.12).to_html(false), 1.0, Color.WHITE, 0.35)
		var band := Build.mat("#f7f0dc" if i % 2 == 0 else "#f2c53d", 1.0, Color.WHITE, 0.3)
		q.box(Vector3(0, 0, 0), z - Vector3(0.02, 0.06, 0.02), paper)
		q.box(Vector3(0, z.y - 0.08, 0), Vector3(z.x, 0.08, z.z), paper)
		q.box(Vector3(0, -0.001, 0), Vector3(0.05, z.y + 0.004, z.z + 0.006), band)
		q.box(Vector3(0, -0.001, 0), Vector3(z.x + 0.006, z.y + 0.004, 0.05), band)
		for a in [0.5, -0.5, 2.6, -2.6]:  # a bow
			var o := Basis(UP, a)
			q.ball(Vector3(0, z.y + 0.035, 0) + o * Vector3(0, 0, -0.06), 0.045, band, 0.6, 10)
		q.pour(b)
	b.set_meta("size", z)
	return b


## The pieces of what fell.
static func shards(t: Things.Item) -> void:
	if not Build.seen:
		return
	if t.look:
		t.look.visible = false
	var b := Build.new()
	var m := Build.mat("#f1efe8", 1.0, Color.WHITE, 0.25)
	for i in 7:
		var a := i * 2.4
		var p := Vector3(cos(a), 0, sin(a)) * (0.03 + 0.016 * i)
		var x := Vector3(cos(a * 3.1), 0.12, sin(a * 3.1)) * (0.05 + 0.006 * (i % 3))
		var z := Vector3(-sin(a * 3.1), 0.2, cos(a * 3.1)) * 0.045
		b.quad(m, p + UP * 0.012, p + x + UP * 0.012, p + x + z + UP * 0.014, p + z * 0.5 + UP * 0.014)
		b.quad(m, p + x + UP * 0.011, p + UP * 0.011, p + z * 0.5 + UP * 0.013, p + x + z + UP * 0.013)
	t.look = b.pour(t)
