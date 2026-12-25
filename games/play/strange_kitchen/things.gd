extends RefCounted
## Makes the things of the household: crockery turned on the lathe, tools, food in packets. Every life has its own set.

const J := preload("res://play/strange_kitchen/joinery.gd")
const Thing := preload("res://play/strange_kitchen/thing.gd")
const UP := Vector3.UP

var r: RandomNumberGenerator
var clay: Color
var clay2: Color
var pan_out: Color
var grip_col: Color
var lit: ShaderMaterial


func _init(chance: RandomNumberGenerator) -> void:
	r = chance
	clay = _pick([Color("f2efe6"), Color("dfe7e4"), Color("8fb3b5"), Color("d99a6c"), Color("41688a"), Color("c8d3a8"), Color("b5483a"), Color("e8c766"), Color("56625a"), Color("d8b9bd")])
	clay2 = _pick([Color("f2efe6"), Color("27506e"), Color("b5483a"), Color("6a8f5a"), Color("d8a33c"), Color("3a3a3c")])
	pan_out = _pick([Color("26272a"), Color("26272a"), Color("8d2f26"), Color("2f5a63"), Color("9a9da1"), Color("a65f35")])
	grip_col = _pick([Color("1d1d1f"), Color("7a4a28"), Color("b98a54"), Color("1d1d1f")])


func _pick(a: Array):
	return a[r.randi() % a.size()]


func _lib(ids: Array, want: float, axis := 1) -> Array:  # [node, size], scaled so that this side is `want` metres
	var n: Node3D = Lib.make(_pick(ids))
	var z := Lib.size(n)
	var k: float = want / maxf(z[axis], 0.001)
	var l: Node3D = n.get_node("Look")
	l.transform = Transform3D(Basis.from_scale(Vector3.ONE * k)) * l.transform
	n.set_meta("k", k)
	return [n, z * k]


## Turns a long thing so that its fat end (the whisk, the blade) lies at -z.
func _aim(n: Node3D) -> void:
	if not n.has_meta("hull"):
		return
	var h: PackedVector3Array = n.get_meta("hull")
	var lo := 1e9
	var hi := -1e9
	for p in h:
		lo = minf(lo, p.z)
		hi = maxf(hi, p.z)
	var a := 0.0
	var b := 0.0
	for p in h:
		if p.z < lo + 0.3 * (hi - lo):
			a = maxf(a, absf(p.x))
		elif p.z > hi - 0.3 * (hi - lo):
			b = maxf(b, absf(p.x))
	if b > a:
		var l: Node3D = n.get_node("Look")
		l.transform = Transform3D(Basis(UP, PI)) * l.transform


func _of(kind: String, label: String, model: Node3D, size: Vector3, kilo: float, hard := 99.0, round_ := false) -> Thing:
	var t := Thing.new()
	t.dress(kind, label, model, size, kilo, hard, round_)
	if lit == null and J.seen:
		lit = ShaderMaterial.new()
		var s := Shader.new()
		s.code = "shader_type spatial;\nrender_mode unshaded, blend_add, depth_draw_never, shadows_disabled;\nvoid fragment() { float f = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 1.6); ALBEDO = vec3(1.0, 0.86, 0.45) * (0.10 + 0.75 * f) * (0.75 + 0.25 * sin(TIME * 5.0)); }"
		lit.shader = s
	t.lit = lit
	return t


func make(kind: String) -> Thing:
	var j := J.new()
	match kind:
		"pan":
			var o := J.paint(pan_out, 0.35, 0.5 if pan_out in [Color("9a9da1"), Color("a65f35")] else 0.1)
			var i := J.paint(Color("1b1c1f"), 0.42, 0.2)
			j.turned(o, Vector3.ZERO, [[0.0, 0.0], [0.108, 0.0], [0.113, 0.003], [0.137, 0.042], [0.141, 0.045], [0.138, 0.0465]], 40)
			j.turned(i, Vector3.ZERO, [[0.138, 0.0465], [0.133, 0.043], [0.110, 0.008], [0.106, 0.0065], [0.0, 0.0065]], 40)
			var g := J.paint(grip_col, 0.5)
			j.tube(J.paint(Color("a8abb0"), 0.3, 0.9), [Vector3(0, 0.034, 0.13), Vector3(0, 0.046, 0.18)], 0.009, 8)
			j.tube(g, [Vector3(0, 0.044, 0.172), Vector3(0, 0.055, 0.22), Vector3(0, 0.066, 0.3), Vector3(0, 0.069, 0.345), Vector3(0, 0.069, 0.352)], [0.0115, 0.0135, 0.0145, 0.0135, 0.008], 10)
			var t := _of("pan", "frying pan", j.node(), Vector3(0.28, 0.046, 0.28), 1.1, 99.0, true)
			t.tail = 0.28
			t.hold = "side"
			t.food = {"warm": 0.0}
			return t
		"pot":
			var o := J.paint(_pick([Color("b7babf"), Color("b7babf"), pan_out]), 0.25, 0.85)
			j.turned(o, Vector3.ZERO, [[0.0, 0.0], [0.098, 0.0], [0.103, 0.005], [0.103, 0.122], [0.107, 0.125], [0.1, 0.126]], 36)
			j.turned(J.paint(Color("8e9196"), 0.35, 0.8), Vector3.ZERO, [[0.1, 0.126], [0.098, 0.12], [0.098, 0.01], [0.092, 0.006], [0.0, 0.006]], 36)
			j.tube(J.paint(grip_col, 0.5), [Vector3(0, 0.1, 0.1), Vector3(0, 0.105, 0.14), Vector3(0, 0.112, 0.26), Vector3(0, 0.112, 0.266)], [0.009, 0.012, 0.013, 0.007], 10)
			var t := _of("pot", "pot", j.node(), Vector3(0.206, 0.126, 0.206), 1.0, 99.0, true)
			t.tail = 0.2
			t.hold = "side"
			t.food = {"water": 0.0, "warm": 0.0, "eggs": 0}
			return t
		"bowl":
			var a := J.paint(clay, 0.28)
			var in_ := J.paint(Color("f4f1ea") if r.randf() < 0.6 else clay, 0.25)
			j.turned(a, Vector3.ZERO, [[0.0, 0.0], [0.048, 0.0], [0.052, 0.008], [0.06, 0.012], [0.096, 0.045], [0.116, 0.085], [0.124, 0.115], [0.1235, 0.118]], 40)
			j.turned(in_, Vector3.ZERO, [[0.1235, 0.118], [0.119, 0.114], [0.111, 0.085], [0.09, 0.047], [0.055, 0.018], [0.0, 0.013]], 40)
			if r.randf() < 0.6:
				j.turned(J.paint(clay2, 0.28), Vector3.ZERO, [[0.1125, 0.076], [0.1185, 0.09], [0.1225, 0.104]], 40)
			var t := _of("bowl", "bowl", j.node(), Vector3(0.246, 0.118, 0.246), 0.7, 4.2, true)
			t.shards = clay
			t.hold = "under"
			t.tail = 0.1
			t.food = {"eggs": 0, "salt": 0, "beat": 0.0, "left": 1.0, "flour": 0, "milk": 0}
			return t
		"plate":
			var a := J.paint(Color("f3f1ea") if clay.v < 0.8 or r.randf() < 0.7 else clay, 0.22)
			j.turned(a, Vector3.ZERO, [[0.0, 0.0], [0.07, 0.0], [0.074, 0.004], [0.128, 0.017], [0.134, 0.02], [0.13, 0.0215], [0.088, 0.0105], [0.08, 0.0085], [0.0, 0.0085]], 44)
			j.turned(J.paint(clay2, 0.22), Vector3.ZERO, [[0.131, 0.0222], [0.121, 0.0195], [0.119, 0.0189]], 44)
			var t := _of("plate", "plate", j.node(), Vector3(0.268, 0.022, 0.268), 0.45, 3.4, true)
			t.shards = Color("f3f1ea")
			t.hold = "under"
			t.tail = 0.1
			t.food = {"dish": ""}
			return t
		"cup":
			var a := J.paint(_pick([clay, clay2, Color("f3f1ea")]), 0.25)
			j.turned(a, Vector3.ZERO, [[0.0, 0.0], [0.034, 0.0], [0.038, 0.006], [0.041, 0.05], [0.042, 0.094], [0.0405, 0.0955], [0.0385, 0.092], [0.037, 0.012], [0.03, 0.007], [0.0, 0.007]], 28)
			j.tube(a, [Vector3(0, 0.077, 0.04), Vector3(0, 0.08, 0.06), Vector3(0, 0.066, 0.073), Vector3(0, 0.042, 0.072), Vector3(0, 0.024, 0.056), Vector3(0, 0.02, 0.039)], 0.0055, 8)
			var t := _of("cup", "cup", j.node(), Vector3(0.084, 0.095, 0.1), 0.32, 3.4)
			t.shards = clay2
			t.hold = "side"
			t.tail = 0.055
			t.food = {"what": "coffee", "full": 0.0, "deep": 0.09, "wide": 0.036}
			return t
		"glass":
			j.turned(J.pane(Color(0.85, 0.93, 0.96, 0.28)), Vector3.ZERO, [[0.0, 0.0], [0.028, 0.0], [0.036, 0.115], [0.0345, 0.115], [0.027, 0.008], [0.0, 0.008]], 24)
			var t := _of("cup", "glass", j.node(false), Vector3(0.072, 0.115, 0.072), 0.25, 2.8, true)
			t.shards = Color(0.85, 0.93, 0.96, 0.5)
			t.hold = "side"
			t.tail = 0.035
			t.food = {"what": "juice", "full": 0.0, "deep": 0.1, "wide": 0.031}
			return t
		"whisk":
			var steel := J.paint(Color("c3c7cb"), 0.2, 0.95)
			var g := J.paint(_pick([Color("b9bcc0"), grip_col, clay2]), 0.35)
			j.tube(g, [Vector3(0, 0.0, 0.15), Vector3(0, 0.0, 0.13), Vector3(0, 0.0, 0.03), Vector3(0, 0.0, 0.015)], [0.007, 0.0105, 0.0095, 0.006], 10)
			for i in 6:
				var a := PI * i / 6.0
				# out along one side, round the head, back along the other
				var loop := []
				for k in 9:
					var u := float(k) / 8.0
					loop.append(Vector3(cos(a), sin(a), 0) * 0.034 * sin(minf(u * 1.15, 1.0) * PI * 0.62) + Vector3(0, 0, 0.015 - 0.115 * u))
				loop.append(Vector3(cos(a), sin(a), 0) * 0.018 + Vector3(0, 0, -0.123))
				loop.append(Vector3(0, 0, -0.128))
				var back := []
				for k in range(loop.size() - 2, -1, -1):
					back.append(Vector3(-loop[k].x, -loop[k].y, loop[k].z))
				j.tube(steel, loop + back, 0.0011, 5)
			var t := _of("whisk", "whisk", j.node(), Vector3(0.066, 0.05, 0.28), 0.12)
			t.look.position.y = 0.03
			t.hold = "stick"
			t.tail = 0.1
			return t
		"spatula":
			var c: Color = _pick([Color("1d1d1f"), clay2, Color("b98a54"), Color("b9bcc0")])
			var m := J.paint(c, 0.45, 0.8 if c == Color("b9bcc0") else 0.0)
			j.tube(J.paint(grip_col, 0.5), [Vector3(0, 0.012, 0.16), Vector3(0, 0.014, 0.15), Vector3(0, 0.012, 0.03), Vector3(0, 0.01, 0.0)], [0.006, 0.0095, 0.008, 0.005], 8)
			j.tube(J.paint(Color("b9bcc0"), 0.3, 0.9), [Vector3(0, 0.01, 0.005), Vector3(0, 0.004, -0.06)], 0.0038, 6)
			for i in 4:
				j.box(m, Vector3((i - 1.5) * 0.019, 0.003, -0.105), Vector3(0.0135, 0.0032, 0.085), 0.001)
			for z in [-0.066, -0.147]:
				j.box(m, Vector3(0, 0.003, z), Vector3(0.0755, 0.0032, 0.014), 0.001)
			var t := _of("spatula", "spatula", j.node(), Vector3(0.076, 0.022, 0.31), 0.12)
			t.hold = "stick"
			t.tail = 0.11
			return t
		"spoon":
			var a := _lib(["kitchen_objects/woodenspoon001", "kitchen_objects/woodenspoon004", "kitchen_objects/woodenspoon005", "kitchen_objects/woodenspoon010"], 0.29, 2)
			_aim(a[0])
			var t := _of("spoon", "wooden spoon", a[0], a[1], 0.08)
			t.hold = "stick"
			t.tail = 0.1
			return t
		"eggs":
			var card := J.paint(_pick([Color("a7a196"), Color("8fa3a8"), Color("b9a58c")]), 0.95)
			j.box(card, Vector3(0, 0.016, 0), Vector3(0.24, 0.032, 0.16), 0.01)
			j.box(card, Transform3D(Basis(Vector3.RIGHT, -1.15), Vector3(0, 0.072, -0.104)), Vector3(0.24, 0.022, 0.15), 0.01)
			var t := _of("eggs", "box of eggs", j.node(), Vector3(0.24, 0.07, 0.19), 0.42, 5.0)
			t.food = {"n": 6}
			t.wet = "egg"
			t.shards = Color("d9a878")
			t.hold = "under"
			t.tail = 0.1
			_eggs(t, Vector3(0, 0.03, 0.0), 3, 2, 0.074)
			return t
		"basket":
			var straw := J.stuff("fabric/hessian_230_diff", 0.12, Color(0.85, 0.66, 0.42)) if J.seen else J.paint(Color.BROWN)
			j.turned(straw, Vector3.ZERO, [[0.0, 0.0], [0.085, 0.0], [0.095, 0.01], [0.115, 0.075], [0.12, 0.08], [0.112, 0.083], [0.09, 0.016], [0.0, 0.012]], 26)
			var line := []
			for k in 11:
				var u := PI * k / 10.0
				line.append(Vector3(0.115 * cos(u), 0.078 + 0.15 * sin(u), 0))
			j.tube(straw, line, 0.007, 8)
			var t := _of("eggs", "basket of eggs", j.node(), Vector3(0.24, 0.1, 0.24), 0.6, 5.5, true)
			t.food = {"n": 6}
			t.wet = "egg"
			t.shards = Color("d9a878")
			t.hold = "top"
			t.tail = 0.0
			_eggs(t, Vector3(0, 0.04, 0), 3, 2, 0.06)
			return t
		"salt":
			var a := _lib(["kitchen_objects/saltshaker001", "kitchen_objects/saltshaker003", "kitchen_objects/saltshaker004", "kitchen_objects/saltshaker007", "kitchen_objects/saltshaker010", "food_and_utensils/shaker_1"], 0.115)
			var t := _of("salt", "salt", a[0], a[1], 0.2, 4.4, true)
			t.hold = "side"
			t.tail = 0.0
			return t
		"butter":
			var dish := J.paint(_pick([Color("f3f1ea"), clay]), 0.25)
			j.box(dish, Vector3(0, 0.005, 0), Vector3(0.18, 0.01, 0.105), 0.004)
			for s: float in [-1.0, 1.0]:
				j.box(dish, Vector3(s * 0.087, 0.012, 0), Vector3(0.008, 0.012, 0.105), 0.003)
				j.box(dish, Vector3(0, 0.012, s * 0.05), Vector3(0.18, 0.012, 0.008), 0.003)
			j.box(J.paint(Color(0.99, 0.87, 0.5), 0.45), Vector3(-0.008, 0.032, 0), Vector3(0.115, 0.044, 0.062), 0.005)
			j.box(J.paint(Color("dfe6ea"), 0.35, 0.3), Vector3(0.03, 0.031, 0), Vector3(0.05, 0.047, 0.066), 0.004)
			var t := _of("butter", "butter", j.node(), Vector3(0.18, 0.055, 0.105), 0.35, 4.6)
			t.hold = "under"
			t.tail = 0.05
			return t
		"herbs":
			var what: Array = _pick([["chives", Color(0.23, 0.5, 0.15)], ["parsley", Color(0.2, 0.46, 0.14)], ["basil", Color(0.25, 0.52, 0.16)]])
			for i in 26:
				var a := r.randf() * TAU
				var q := Vector3(cos(a), sin(a) * 0.5, 0) * r.randf() * 0.014
				var e := q * 2.6 + Vector3(0, 0.004, -0.15 - 0.03 * r.randf())
				j.tube(J.paint(what[1].lerp(Color(0.5, 0.7, 0.25), snappedf(r.randf() * 0.5, 0.12)), 0.6), [q + Vector3(0, 0.014, 0.05), q * 1.3 + Vector3(0, 0.014, -0.05), e + Vector3(0, 0.012, 0)], [0.0018, 0.002, 0.0008], 4)
				if what[0] != "chives" and i % 2 == 0:
					for k in 3:
						j.box(J.paint(what[1], 0.6), Transform3D(Basis.from_euler(Vector3(r.randf(), r.randf() * 6.0, r.randf())), e + Vector3(r.randfn(0, 0.012), 0.014 + r.randfn(0, 0.006), r.randfn(0.01, 0.015))), Vector3(0.022, 0.0015, 0.018), 0.0)
			j.tube(J.paint(Color("c8b48a"), 0.9), [Vector3(-0.012, 0.014, 0.02), Vector3(0, 0.026, 0.02), Vector3(0.012, 0.014, 0.02), Vector3(0, 0.003, 0.02), Vector3(-0.012, 0.014, 0.02)], 0.002, 5)
			var t := _of("herbs", what[0], j.node(), Vector3(0.05, 0.03, 0.22), 0.04)
			t.hold = "stick"
			t.tail = 0.04
			return t
		"flour":
			var a := _lib(["kitchen_objects/flourbag001", "kitchen_objects/flourbag003", "kitchen_objects/flourbag005", "kitchen_objects/flourbag007", "kitchen_objects/flourbag010"], 0.21)
			var t := _of("flour", "flour", a[0], a[1], 0.8, 6.0)
			t.hold = "side"
			t.tail = 0.05
			return t
		"milk":
			var a := _lib(["food_and_utensils/milk_0", "food_and_utensils/milk_5", "food_and_utensils/milk_7", "food_and_utensils/milk_10", "food_and_utensils/milk_4"], 0.23)
			var t := _of("milk", "milk", a[0], a[1], 0.9, 6.0)
			t.wet = "milk"
			t.hold = "side"
			t.tail = 0.03
			return t
		"honey":
			var a := _lib(Lib.find("honey", "real").map(func(e): return e.id), 0.13)
			var t := _of("honey", "honey", a[0], a[1], 0.4, 3.6, true)
			t.shards = Color(0.85, 0.5, 0.1)
			t.hold = "side"
			return t
		"juice":
			var a := _lib(["food_and_utensils/milk_9", "food_and_utensils/milk_3"], 0.22)
			var t := _of("juice", "juice", a[0], a[1], 0.9, 6.0)
			t.hold = "side"
			t.tail = 0.03
			return t
		"bread":
			j.box(J.paint(Color(0.93, 0.82, 0.62), 0.9), Vector3(0, 0.0075, 0), Vector3(0.108, 0.014, 0.1), 0.006)
			j.box(J.paint(Color(0.62, 0.38, 0.17), 0.9), Vector3(0, 0.007, 0), Vector3(0.116, 0.011, 0.108), 0.006)
			var t := _of("bread", "slice of bread", j.node(), Vector3(0.116, 0.015, 0.108), 0.05)
			t.food = {"toast": 0.0}
			t.hold = "top"
			return t
		"catfood":
			j.turned(J.paint(Color("c9ccd0"), 0.25, 0.9), Vector3.ZERO, [[0.0, 0.0], [0.04, 0.0], [0.041, 0.003], [0.041, 0.007]], 24)
			j.turned(J.paint(_pick([Color("5a9bb0"), Color("b05a7a"), Color("7a9b4a")]), 0.4), Vector3.ZERO, [[0.0405, 0.006], [0.0405, 0.062]], 24)
			j.turned(J.paint(Color("c9ccd0"), 0.25, 0.9), Vector3.ZERO, [[0.041, 0.061], [0.041, 0.067], [0.038, 0.068], [0.037, 0.065], [0.0, 0.065]], 24)
			for a: float in [0.4, 1.9, 4.0]:  # a paw all round
				var way := Vector3(cos(a), 0, sin(a))
				j.box(J.paint(Color.WHITE, 0.6), Transform3D(Basis(UP, -a), way * 0.0405 + UP * 0.03), Vector3(0.002, 0.014, 0.018), 0.001)
				for k in 3:
					j.box(J.paint(Color.WHITE, 0.6), Transform3D(Basis(UP, -a + (k - 1) * 0.24), Vector3(cos(a + (k - 1) * 0.24), 0, sin(a + (k - 1) * 0.24)) * 0.0405 + UP * (0.044 + 0.003 * (k % 2))), Vector3(0.002, 0.007, 0.006), 0.001)
			var t := _of("catfood", "cat food", j.node(), Vector3(0.082, 0.068, 0.082), 0.35, 99.0, true)
			t.hold = "side"
			return t
		"cloth":
			j.box(J.stuff("fabric/gingham_check_diff", 0.2, Color(1, 1, 1)) if J.seen else J.paint(Color.WHITE), Vector3(0, 0.012, 0), Vector3(0.2, 0.024, 0.14), 0.01)
			var t := _of("cloth", "cloth", j.node(), Vector3(0.2, 0.024, 0.14), 0.08)
			t.hold = "top"
			return t
	push_error("no thing called " + kind)
	return _of(kind, kind, Node3D.new(), Vector3(0.1, 0.1, 0.1), 0.2)


## Eggs lying in a box or basket, so that one sees how many are left.
func _eggs(t: Thing, at: Vector3, nx: int, nz: int, far: float) -> void:
	var skin := J.paint(_pick([Color(0.87, 0.66, 0.48), Color(0.95, 0.91, 0.84), Color(0.8, 0.56, 0.4)]), 0.5)
	for i in nx:
		for k in nz:
			var j := J.new()
			j.turned(skin, Vector3.ZERO, [[0.0, 0.0], [0.013, 0.003], [0.0205, 0.013], [0.0215, 0.024], [0.0175, 0.04], [0.009, 0.05], [0.0, 0.053]], 16)
			var e: Node3D = j.node()
			e.name = "egg%d" % (i * nz + k)
			e.position = at + Vector3((i - 0.5 * (nx - 1)) * far, 0, (k - 0.5 * (nz - 1)) * far + 0.004)
			t.look.add_child(e)
	t.set_meta("eggs", true)


static func count_eggs(t: Node3D) -> void:
	if not J.seen:
		return
	for c in t.look.get_children():
		if str(c.name).begins_with("egg"):
			c.visible = int(str(c.name).substr(3)) < t.food.n


## Something of the library that is only a loose thing: jars, books, toys, fruit.
func odd(words_or_id: String, label: String, tall := 0.0, kilo := 0.3, hard := 99.0, round_ := false, colour := Color(0.9, 0.9, 0.92)) -> Thing:
	var n := Lib.make(words_or_id, tall)
	var t := _of("odd", label, n, Lib.size(n), kilo, hard, round_)
	t.shards = colour
	t.hold = "side"
	t.tail = 0.3 * t.size.z
	return t
