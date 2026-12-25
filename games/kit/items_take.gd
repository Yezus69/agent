extends RefCounted
## Things one takes by walking into them: coins, gems, stars, hearts, keys, potions, food, ammunition, weapons. Made through items.gd.

const Base := preload("res://kit/items_base.gd")
const Make := preload("res://kit/items_make.gd")

# what a thing of this name does when taken: share of health, or how many go into the bag
const HEALS := {"heart": 0.25, "potion": 0.5, "food": 0.2, "medicine": 0.5}
const Here := preload("res://kit/items_take.gd")


## How a thing of this name looks: "red key", "star key", "coin", "blue gem", "star", "heart", "green potion", "bomb", else whatever the library has.
static func figure(name_: String, color = null, tall := 0.0, words = null) -> Node3D:
	var first := name_.get_slice(" ", 0)
	var last := name_.get_slice(" ", name_.get_slice_count(" ") - 1)
	var c: Color = Make.tint(color, Make.tint(first, Color(0, 0, 0, 0)))
	var own := c.a > 0
	var n: Node3D
	if words:
		n = Base.model(words, tall, maxf(0.55, tall))
		if n:
			return n
	match last:
		"key":
			n = Make.once("key%s%s" % [first, c], func(m): _key(m, c if own else Make.COLORS.gold, first))
		"card":
			n = Make.once("card%s" % c, func(m): _card(m, c if own else Make.COLORS.cyan))
		"coin", "ring":
			n = Make.once("%s%s" % [last, c], func(m): _coin(m, c if own else Make.COLORS.gold, last == "ring"))
		"gem", "crystal", "diamond", "emerald", "ruby":
			var g: Color = c if own else {"emerald": Make.COLORS.green, "ruby": Make.COLORS.red}.get(last, Make.COLORS.cyan)
			n = Make.once("gem%s" % g, func(m): _gem(m, g))
		"star":
			n = Make.once("star%s" % c, func(m): _star(m, c if own else Make.COLORS.gold))
		"heart":
			n = Make.once("heart%s" % c, func(m): _heart(m, c if own else Make.COLORS.red))
		"potion":
			n = Make.once("potion%s" % c, func(m): _potion(m, c if own else Make.COLORS.red))
		"bomb":
			n = Base.model(["round bomb", "bomb"], 0.6) if Make.style != "toon" else null
			if n == null:
				n = Make.once("bomb%s" % c, func(m): bomb(m, c if own else Color("2b2d38")))
		"arrow", "arrows":
			n = Make.once("arrows", func(m): _arrows(m))
		"ammo", "bullets", "shells":
			n = Make.once("ammo%s" % c, func(m): _ammo(m, c if own else Make.COLORS.green))
		"battery":
			n = Make.once("battery%s" % c, func(m): _battery(m, c if own else Make.COLORS.green))
		"fuse":
			n = Make.once("fuse%s" % c, func(m): _battery(m, c if own else Make.COLORS.orange))
		"gear", "cog":
			n = Make.once("gear%s" % c, func(m): _gear(m, c if own else Color("b98a3c")))
		"orb", "ball":
			n = Make.once("orb%s" % c, func(m): _orb(m, c if own else Make.COLORS.purple))
		"scroll", "letter", "note", "map":
			n = Make.once("scroll", func(m): _scroll(m))
	if n == null:
		n = Base.model([name_, last], tall if tall > 0 else 0.45, maxf(0.55, tall))
	if n == null:
		n = Make.once("parcel%s" % c, func(m): _parcel(m, c if own else Color("b98755")))
	return n


static func _key(m, c: Color, mark: String) -> void:  # upright, 0.6 tall, origin below
	m.color = c
	if mark in ["star", "heart", "moon", "sun", "diamond", "cross", "square"]:
		m.color = Make.COLORS.gold if mark in ["star", "sun", "moon"] else c
		m.cut("gold", Vector3(0, 0.47, 0), Make.shape(mark, 0.19), 0.07, 0.02)
	else:
		m.ring("shiny", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 0.46, 0)), 0.12, 0.038, 20)
		m.ball("shiny", Vector3(0, 0.62, 0), 0.036, 1.0, 10)
	m.tube("shiny", Vector3(0, 0.02, 0), Vector3(0, 0.36, 0), 0.036, 10)
	m.ring("shiny", Vector3(0, 0.31, 0), 0.045, 0.018, 12)
	m.box("shiny", Vector3(0.085, 0.06, 0), Vector3(0.13, 0.05, 0.05), 0.012)
	m.box("shiny", Vector3(0.07, 0.15, 0), Vector3(0.1, 0.05, 0.05), 0.012)


static func _card(m, c: Color) -> void:
	m.color = c
	m.box("paint", Vector3(0, 0.25, 0), Vector3(0.44, 0.3, 0.03), 0.012)
	m.color = Color("f3f6f8")
	m.box("paint", Vector3(0, 0.31, 0), Vector3(0.44, 0.05, 0.034), 0.002)
	m.color = Make.COLORS.gold
	m.box("gold", Vector3(-0.12, 0.2, 0), Vector3(0.09, 0.08, 0.036), 0.004)


static func _coin(m, c: Color, open: bool) -> void:
	m.color = c
	var up := Basis(Vector3.RIGHT, PI / 2)
	if open:
		m.ring("gold", Transform3D(up, Vector3(0, 0.3, 0)), 0.24, 0.045, 24)
		return
	m.turned("gold", Transform3D(up, Vector3(0, 0.25, 0)), [[0, -0.022], [0.19, -0.022], [0.195, -0.045], [0.235, -0.045], [0.25, -0.03], [0.25, 0.03], [0.235, 0.045], [0.195, 0.045], [0.19, 0.022], [0, 0.022]], 24)
	m.color = c.lightened(0.25)
	m.cut("gold", Vector3(0, 0.25, 0), Make.star(0.12), 0.075, 0.015)


static func _gem(m, c: Color) -> void:
	m.color = c
	m.turned("gem", Vector3.ZERO, [[0.0, 0.0], [0.21, 0.27], [0.23, 0.31], [0.13, 0.44], [0, 0.44]], 8, true)


static func _star(m, c: Color) -> void:
	m.color = c
	m.cut("gold", Vector3(0, 0.4, 0), Make.star(0.42, 0.52), 0.2, 0.085)
	m.color = Color("241a10")
	for z in [-1, 1]:
		for x in [-1, 1]:
			m.ball("shiny", Transform3D(Basis().scaled(Vector3(0.7, 1.5, 0.6)), Vector3(0.075 * x, 0.42, 0.095 * z)), 0.032, 1.0, 10)


static func _heart(m, c: Color) -> void:
	m.color = c
	m.cut("shiny", Vector3(0, 0.27, 0), Make.heart(0.27), 0.17, 0.07)
	m.color = Color(1, 1, 1)
	m.ball("shiny", Transform3D(Basis(Vector3.BACK, 0.6).scaled(Vector3(1.0, 1.5, 0.5)), Vector3(-0.13, 0.35, -0.08)), 0.028, 1.0, 8)


static func _potion(m, c: Color) -> void:
	m.color = c
	m.turned("gem", Vector3.ZERO, [[0, 0.015], [0.11, 0.015], [0.165, 0.09], [0.17, 0.15], [0.13, 0.22], [0, 0.22]], 16)
	m.color = c.lightened(0.6)
	m.turned("glass", Vector3.ZERO, [[0.14, 0.215], [0.12, 0.25], [0.06, 0.3], [0.055, 0.4], [0.075, 0.42], [0.06, 0.44]], 18)
	m.color = Color.WHITE
	m.ball("shiny", Transform3D(Basis(Vector3.BACK, 0.5).scaled(Vector3(0.8, 1.7, 0.5)), Vector3(-0.09, 0.16, -0.125)), 0.022, 1.0, 8)
	m.color = Color("9c6a3b")
	m.tube("wood", Vector3(0, 0.38, 0), Vector3(0, 0.48, 0), 0.05, 10)
	m.color = Make.COLORS.gold
	m.ring("gold", Vector3(0, 0.3, 0), 0.062, 0.014, 14)


static func bomb(m, c: Color) -> void:
	m.color = c
	m.ball("shiny", Vector3(0, 0.24, 0), 0.24)
	m.color = Color("9aa2ae")
	m.tube("metal", Vector3(0, 0.44, 0), Vector3(0, 0.52, 0), 0.075, 12)
	m.color = Color("e8d9b0")
	m.tube("cloth", Vector3(0, 0.5, 0), Vector3(0.05, 0.6, 0), 0.018, 6)
	m.tube("cloth", Vector3(0.05, 0.6, 0), Vector3(0.13, 0.65, 0), 0.018, 6)
	m.color = Color(1, 1, 1)
	m.ball("shiny", Vector3(-0.09, 0.34, -0.17), 0.035, 1.0, 8)


static func _arrows(m) -> void:
	for i in 3:
		var x := (i - 1) * 0.09
		var lean := (i - 1) * -0.12
		m.base = Transform3D(Basis(Vector3.BACK, lean), Vector3(x, 0, 0))
		m.color = Color("a87a47")
		m.tube("wood", Vector3(0, 0.05, 0), Vector3(0, 0.6, 0), 0.014, 6)
		m.color = Color("c9d2dc")
		m.turned("metal", Vector3(0, 0.6, 0), [[0.035, 0], [0, 0.11]], 6)
		m.color = Color("e0483e")
		m.box("cloth", Vector3(0, 0.12, 0), Vector3(0.075, 0.12, 0.006), 0.002)
	m.base = Transform3D.IDENTITY


static func _ammo(m, c: Color) -> void:
	m.color = c.darkened(0.25)
	m.box("paint", Vector3(0, 0.12, 0), Vector3(0.42, 0.24, 0.26), 0.03)
	m.color = c.darkened(0.45)
	m.box("paint", Vector3(0, 0.25, 0), Vector3(0.44, 0.05, 0.28), 0.015)
	m.color = Make.COLORS.gold
	for i in 4:
		m.turned("gold", Vector3(-0.135 + 0.09 * i, 0.26, 0), [[0, 0], [0.032, 0], [0.032, 0.1], [0.012, 0.16], [0, 0.17]], 10)
	m.box("paint", Vector3(0, 0.12, 0), Vector3(0.43, 0.07, 0.27), 0.005)


static func _battery(m, c: Color) -> void:
	m.color = Color("2c3138")
	m.tube("metal", Vector3.ZERO, Vector3(0, 0.46, 0), 0.13, 18)
	m.color = c
	m.tube("glow", Vector3(0, 0.1, 0), Vector3(0, 0.36, 0), 0.136, 18)
	m.color = Color("d6dbe2")
	m.tube("metal", Vector3(0, 0.46, 0), Vector3(0, 0.52, 0), 0.055, 12)
	m.color = Color("f2f2ee")
	m.cut("paint", Vector3(0, 0.24, -0.137), PackedVector2Array([Vector2(0.03, 0.1), Vector2(-0.05, -0.02), Vector2(0, -0.02), Vector2(-0.03, -0.1), Vector2(0.05, 0.02), Vector2(0, 0.02)]), 0.012, 0.002)


static func _gear(m, c: Color) -> void:
	m.color = c
	m.cut("gold", Vector3(0, 0.3, 0), Make.gear(0.3, 9, 0.24), 0.1, 0.02)
	m.color = c.darkened(0.45)
	m.cut("metal", Vector3(0, 0.3, 0), Make.circle(0.09, 14), 0.13, 0.01)


static func _orb(m, c: Color) -> void:
	m.color = c
	m.ball("gem", Vector3(0, 0.24, 0), 0.2)
	m.color = Make.COLORS.gold
	m.ring("gold", Transform3D(Basis(Vector3.BACK, 0.5), Vector3(0, 0.24, 0)), 0.23, 0.022, 24)


static func _scroll(m) -> void:
	m.color = Color("ecd9ab")
	m.box("cloth", Vector3(0, 0.24, 0), Vector3(0.32, 0.34, 0.02), 0.006)
	for y in [0.06, 0.42]:
		m.color = Color("ecd9ab").darkened(0.1)
		m.tube("cloth", Vector3(-0.17, y, 0), Vector3(0.17, y, 0), 0.04, 12)
		m.color = Color("8a4f2a")
		m.tube("wood", Vector3(-0.21, y, 0), Vector3(0.21, y, 0), 0.018, 8)
	m.color = Make.COLORS.red
	m.tube("shiny", Vector3(0, 0.15, 0.0), Vector3(0, 0.15, -0.025), 0.045, 12)


static func _parcel(m, c: Color) -> void:
	m.color = c
	m.box("paint", Vector3(0, 0.17, 0), Vector3(0.38, 0.34, 0.38), 0.03)
	m.color = Make.COLORS.red
	m.box("cloth", Vector3(0, 0.17, 0), Vector3(0.07, 0.35, 0.39), 0.01)
	m.box("cloth", Vector3(0, 0.17, 0), Vector3(0.39, 0.35, 0.07), 0.01)


class Take extends Base:
	var kind := "coin"
	var n := 1
	var fig: Node3D
	var high := 0.0
	var taken := 0.0
	var fly := Vector3.ZERO  # still on its way out of a chest
	var flying := false
	var floor_ := 0.0
	var wait := 0.0
	var life := 0.0

	func make() -> void:
		kind = how.get("kind", what)
		n = how.get("n", 1)
		verb = "take"
		reach = how.get("reach", 0.75)
		high = how.get("high", 0.35)
		floor_ = position.y
		fig = Here.figure(what, how.get("color"), how.get("tall", 0.0), how.get("model"))
		fig.scale *= how.get("scale", 1.0)
		add_child(fig)
		fig.position.y = high
		fig.rotation.y = position.x * 0.7 + position.z * 0.9
		life = float(how.get("lasts", 0.0))
		keeper.holds(what, self)
		if not Make.blind and how.get("shine", kind in ["star", "key"] or what.ends_with("key") or kind == "star"):
			var c := Make.tint(how.get("color"), Make.tint(what.get_slice(" ", 0), Color(1, 0.85, 0.35)))
			Make.burst(self, Vector3(0, high + 0.3, 0), {"once": false, "color": c, "n": 8, "speed": 0.35, "life": 1.3, "size": 0.12, "fall": -0.2, "area": Vector3(0.35, 0.3, 0.35), "grow": [[0, 0], [0.4, 1], [1, 0]]})
			Make.lamp(self, Vector3(0, high + 0.4, 0), c, 2.6, 0.9)
		if how.get("use", false):  # taken with the button only
			usable()

	func far() -> float:
		return 20.0

	func _process(d: float) -> void:
		if not done and how.get("spin", true):
			fig.rotation.y += d * 2.4
			fig.position.y = high + 0.06 * sin(keeper.t * 2.6 + position.x)

	func _physics_process(d: float) -> void:
		if done:
			return
		if flying:  # out of a chest or a broken pot, then it lies there
			fly.y -= 18.0 * d
			position += fly * d
			busy = true
			if position.y <= floor_ and fly.y < 0:
				position.y = floor_
				fly = Vector3(fly.x * 0.45, -fly.y * 0.4, fly.z * 0.45)
				if fly.y < 1.0:
					flying = false
					busy = life > 0
		if life > 0.0:
			life -= d
			busy = true
			if not Make.blind:
				fig.visible = life > 2.0 or fposmod(life, 0.2) > 0.08
			if life <= 0.0:
				Yard.forget(self)
				queue_free()
				return
		wait -= d
		if wait > 0.0 or how.get("use", false):
			return
		var p := global_position + Vector3(0, high + 0.2, 0)
		for b in keeper.folk:
			if is_instance_valid(b) and b.global_position.distance_squared_to(p) < 9.0 and gap(b, p) < reach:
				if how.has("may") and not how.may.call(b):
					continue
				use(b)
				return

	func use(by: Node = null) -> bool:
		if done:
			return false
		if by == Yard.me or by == null:
			effect(by)
		elif by.has_method("got"):  # a rival takes it
			by.got(what, n)
		Yard.forget(self)
		remove_from_group("usable")
		remove_from_group("use")
		busy = true
		Make.sparkle(get_parent(), position + Vector3(0, high + 0.3, 0), Make.tint(what.get_slice(" ", 0), Color(1, 0.88, 0.35)), 0.8 if kind == "coin" else 1.3)
		var t := move()
		t.tween_property(fig, "position:y", high + 0.7, 0.16).set_ease(Tween.EASE_OUT)
		t.parallel().tween_property(fig, "scale", fig.scale * 1.25, 0.1)
		t.tween_property(fig, "scale", Vector3.ONE * 0.01, 0.12)
		t.tween_callback(queue_free)
		happen(by)
		return true

	func effect(by: Node) -> void:
		var h: float = how.get("heals", HEALS.get(kind, 0.0))
		if h > 0.0:
			if by and by.has_method("heal"):
				by.heal(h, what)
			else:
				Yard.heal(h, what)
			return
		keeper.give(how.get("gives", what), n)
		if kind not in ["coin", "ring"]:
			say(how.get("says", "You got the " + what if n == 1 and kind in ["key", "star", "weapon"] else many(n, what) if n > 1 else what.capitalize()), what)

	func hint() -> String:
		return "Take the " + what

	func want(deep := 0) -> Dictionary:
		if done:
			return {}
		return super(deep)

	func my_want() -> Dictionary:
		var w := super()
		w.radius = 0.5 * reach
		return w
