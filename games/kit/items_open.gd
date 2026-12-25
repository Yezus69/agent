extends RefCounted
## Doors, gates, chests, levers, buttons, plates. Made through items.gd, where every setting is explained.

const Base := preload("res://kit/items_base.gd")
const Make := preload("res://kit/items_make.gd")


# ---- doors -----------------------------------------------------------------------------------------------------------
class Door extends Base:
	var kind := "swing"
	var wide := 1.4
	var high := 2.3
	var leaves := []  # [body, where it is shut, side]
	var part := 0.0  # 0 shut, 1 open
	var aim := 0.0
	var turned := 1.0
	var shut := false  # waits for a lever or for open()
	var key := ""
	var need := {}
	var locks := []
	var lamps := []
	var idle := 0.0
	var secs := 0.6

	func make() -> void:
		kind = how.get("kind", "swing")
		wide = how.get("wide", 1.4 if kind in ["swing", "up"] else 2.0)
		high = how.get("high", 2.3)
		key = how.get("key", "")
		if key and not key.ends_with("key") and not key.ends_with("card"):
			key += " key"
		need = how.get("need", {})
		shut = how.get("shut", false)
		verb = "open"
		secs = how.get("secs", 0.6 if kind != "up" else 1.2)
		reach = 1.1 + 0.35 * wide
		_frame()
		_leaves()
		_signs()
		usable()
		if key:
			before = [null]

	func far() -> float:
		return 18.0

	func colors() -> Array:  # leaf, iron, frame
		var c := Make.tint(how.get("color"), Color("8c5a33") if how.get("look", "wood") == "wood" else Color("7d8894"))
		return [c, Make.tint(how.get("trim"), Color("4a4f5a")), Make.tint(how.get("frame"), Color("8f8a82") if how.get("look", "wood") == "wood" else Color("4d5663"))]

	func _frame() -> void:
		var d: float = how.get("deep", 0.36)
		var c := colors()
		var m := Make.new()
		m.color = c[2]
		var stuff := "metal" if how.get("look", "wood") in ["metal", "tech"] else "stone"
		for s in [-1, 1]:
			m.box(stuff, Vector3(s * (wide / 2 + 0.13), high / 2, 0), Vector3(0.26, high, d), 0.04)
			m.box(stuff, Vector3(s * (wide / 2 + 0.13), 0.14, 0), Vector3(0.36, 0.28, d + 0.1), 0.05)
			m.box(stuff, Vector3(s * (wide / 2 + 0.13), high - 0.1, 0), Vector3(0.34, 0.16, d + 0.08), 0.04)
		m.box(stuff, Vector3(0, high + 0.17, 0), Vector3(wide + 0.62, 0.34, d + 0.04), 0.05)
		if stuff == "stone":
			m.color = c[2].lightened(0.12)
			m.box("stone", Vector3(0, high + 0.2, 0), Vector3(0.34, 0.5, d + 0.12), 0.05)
		m.color = c[2].darkened(0.35)
		m.box(stuff, Vector3(0, 0.015, 0), Vector3(wide, 0.03, d), 0.01)
		if how.get("frame", true) is not bool or how.get("frame", true):
			add_child(m.node())
			solid(self, [[Vector3(-wide / 2 - 0.13, high / 2, 0), Vector3(0.26, high, d)], [Vector3(wide / 2 + 0.13, high / 2, 0), Vector3(0.26, high, d)], [Vector3(0, high + 0.17, 0), Vector3(wide + 0.52, 0.34, d)]])

	func _leaves() -> void:
		var two: bool = kind == "double" or kind == "slide" and wide > 1.5
		var w := wide / 2 if two else wide
		for s in [-1, 1] if two else [-1]:
			var hinged := kind in ["swing", "double"]
			var x: float = s * wide / 2 if hinged else s * wide / 4 if two else 0.0
			var off: float = -s * w / 2 if hinged else 0.0
			var b := solid(self, [[Vector3(off, high / 2, 0), Vector3(w - 0.02, high, 0.12)]], true)
			b.position.x = x
			var n: Node3D
			if how.has("model"):
				n = model(how.model, high)
				n.position.x = off
			else:
				n = _leaf(w, s if two else 0)
				n.position.x = off
			b.add_child(n)
			leaves.append([b, b.position, s, w])

	func _leaf(w: float, s: int) -> Node3D:
		var c := colors()
		var m := Make.new()
		var look: String = how.get("look", "bars" if kind == "up" else "wood")
		m.color = c[0]
		if look == "bars":
			m.color = c[1]
			var n := maxi(3, roundi(w / 0.26))
			for i in n:
				var x := -w / 2 + (i + 0.5) * w / n
				m.tube("metal", Vector3(x, 0.12, 0), Vector3(x, high - 0.02, 0), 0.032, 8)
				m.tube("metal", Vector3(x, 0.12, 0), Vector3(x, 0, 0), 0.032, 8, 0.004)
			for i in 3:
				m.box("metal", Vector3(0, high * (0.14 + 0.36 * i), 0), Vector3(w - 0.03, 0.075, 0.05), 0.015)
		elif look == "tech":
			m.box("metal", Vector3(0, high / 2, 0), Vector3(w - 0.03, high - 0.03, 0.1), 0.03)
			m.color = c[1]
			m.box("metal", Vector3(0, high * 0.5, 0), Vector3(w * 0.8, high * 0.16, 0.13), 0.02)
			m.box("metal", Vector3(0, high * 0.82, 0), Vector3(w * 0.8, high * 0.2, 0.12), 0.02)
			m.color = Make.tint(how.get("glow"), Color("35c8d8"))
			m.box("glow", Vector3(0, high * 0.64, 0), Vector3(w * 0.7, 0.035, 0.135), 0.005)
			m.box("glow", Vector3(0, high * 0.36, 0), Vector3(w * 0.7, 0.035, 0.135), 0.005)
		elif look == "house":
			m.box("paint", Vector3(0, high / 2, 0), Vector3(w - 0.03, high - 0.03, 0.06), 0.02)
			for y in [[0.27, 0.42], [0.74, 0.4]]:
				m.color = c[0].darkened(0.14)
				m.box("paint", Vector3(0, high * y[0], 0), Vector3(w * 0.72, high * y[1], 0.075), 0.02)
				m.color = c[0].lightened(0.08)
				m.box("paint", Vector3(0, high * y[0], 0), Vector3(w * 0.56, high * (y[1] - 0.08), 0.1), 0.03)
		else:
			m.planks(Vector3(0, high / 2, 0), w - 0.03, high - 0.04, 0.09, maxi(3, roundi(w / 0.27)))
			m.color = c[1]
			for y in [0.18, 0.8]:
				for z in [-1, 1]:
					m.box("metal", Vector3(0, high * y, 0.05 * z), Vector3(w - 0.08, 0.11, 0.025), 0.01)
					for i in 4:
						m.ball("metal", Vector3(-w / 2 + 0.14 + i * (w - 0.28) / 3, high * y, 0.065 * z), 0.03, 1.0, 8)
		if look != "bars":  # a handle on both sides
			m.color = Make.COLORS.gold if look != "tech" else Color("dfe6ee")
			var x: float = (w / 2 - 0.16) if s <= 0 else -(w / 2 - 0.16)
			for z in [-1, 1]:
				if look == "wood":
					m.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(x, high * 0.46, 0.085 * z)), 0.075, 0.016, 14)
				m.ball("gold", Vector3(x, high * 0.46 + (0.07 if look == "wood" else 0.0), 0.08 * z), 0.035, 1.0, 10)
		return m.node()

	func _signs() -> void:
		if key:
			var word := key.trim_suffix(" key").trim_suffix(" card")
			var c := Make.tint(word, Color("f4c21f"))
			var m := Make.new()
			for z in [-1, 1]:  # a padlock on both faces
				var at := Vector3(0, high * 0.5, 0.13 * z)
				m.color = Color("c9d0d8")
				m.ring("metal", Transform3D(Basis(Vector3.RIGHT, PI / 2), at + Vector3(0, 0.15, 0)), 0.095, 0.022, 16)
				m.color = c
				m.box("shiny", at, Vector3(0.34, 0.3, 0.1), 0.04)
				m.color = Color("1f1b1a")
				if word in ["star", "heart", "moon", "sun", "diamond", "cross", "square"]:
					m.cut("paint", at + Vector3(0, 0, 0.055 * z), Make.shape(word, 0.1), 0.02, 0.004)
				else:
					m.ball("paint", at + Vector3(0, 0.03, 0.045 * z), 0.035, 1.0, 10)
					m.box("paint", at + Vector3(0, -0.04, 0.05 * z), Vector3(0.028, 0.1, 0.012), 0.003)
				for x in [-1, 1]:  # chains
					m.color = Color("8d95a1")
					for i in 5:
						var q := at + Vector3(x * (0.2 + i * (wide / 2 - 0.22) / 5), 0.07 + 0.045 * i, -0.035 * z)
						m.ring("metal", Transform3D(Basis(Vector3.RIGHT, PI / 2 * (i % 2)) * Basis(Vector3.BACK, 0.2), q), 0.045, 0.014, 8)
			var n := m.node()
			add_child(n)
			locks.append(n)
		for k in need:
			for z in [-1, 1]:
				var m := Make.new()
				var at := Vector3(0, high * 0.62, 0.12 * z)
				m.color = Color("3b2f4a")
				m.turned("paint", Transform3D(Basis(Vector3.RIGHT, PI / 2 * z), at), [[0, 0], [0.36, 0], [0.38, 0.03], [0.34, 0.07], [0, 0.07]], 24)
				m.color = Make.COLORS.gold
				m.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI / 2), at + Vector3(0, 0, 0.05 * z)), 0.36, 0.028)
				if k in ["star", "heart"] or "gem" in k or k == "coin":
					m.color = Make.COLORS.gold if k in ["star", "coin"] else Make.tint(k.get_slice(" ", 0), Make.COLORS.red)
					m.cut("shiny", at + Vector3(0, 0.1, 0.09 * z), Make.shape(k if k in ["star", "heart"] else "circle" if k == "coin" else "diamond", 0.15), 0.05)
				var n := m.node()
				var l := label(n, str(need[k]), at + Vector3(0, -0.16, 0.1 * z), 0.26)
				if l and z > 0:
					l.rotation.y = 0
				add_child(n)
				locks.append(n)
		if shut and how.get("lamp", kind != "up"):
			for z in [-1, 1]:
				var m := Make.new()
				m.color = Color.WHITE
				m.ball("glow", Vector3.ZERO, 0.08, 1.0, 12)
				var n := m.node()
				n.position = Vector3(0, high + 0.2, z * (how.get("deep", 0.36) / 2 + 0.07))
				add_child(n)
				lamps.append(n)
			_lamp()

	func _lamp() -> void:
		for l in lamps:
			if not Make.blind:
				var m := Make.new()
				m.color = Color("ff3b2f") if shut and aim == 0.0 else Color("52ff6a")
				m.ball("glow", Vector3.ZERO, 0.08, 1.0, 12)
				l.mesh = m.mesh()
				power(l, 2.2)

	## True while it can be walked through.
	func open_now() -> bool:
		return part > 0.7

	## True when the player could open it now (or it is open already). For Yard.road(a, b, "door", door.can_pass).
	func can_pass() -> bool:
		return aim > 0.0 or not shut and not lacks()

	func lacks() -> String:
		if key and not done and keeper.bag.get(key, 0) < 1:
			return key
		for k in need:
			if not done and keeper.bag.get(k, 0) < need[k]:
				return k
		return ""

	func hint() -> String:
		if aim > 0.0:
			return "Close"
		if shut:
			return "Shut"
		var k := lacks()
		if k == "":
			return "Open"
		return "Needs the " + k if k == key else "Needs " + many(need[k], k)

	func use(by: Node = null) -> bool:
		if aim > 0.0:
			if how.get("closes", false):
				close()
				return true
			return false
		if shut:
			_no(how.get("says", "It does not open by hand"))
			return false
		var k := lacks()
		if k:
			_no("Locked. It needs the " + k if k == key else "You have %d of %d %s" % [keeper.bag.get(k, 0), need[k], k + "s"], key if k == key else k)
			return false
		if key and not done:
			if how.get("uses_up", true):
				keeper.give(key, -1)
			say("Unlocked", key)
		open(by)
		return true

	func _no(text: String, icon := "") -> void:
		say(text, icon)
		var t := move()  # rattles
		for i in 4:
			t.tween_property(leaves[0][0], "position:z", 0.03 * (1 if i % 2 else -1), 0.04)
		t.tween_property(leaves[0][0], "position:z", 0.0, 0.04)

	func open(by: Node = null) -> void:
		if aim > 0.0:
			return
		aim = 1.0
		busy = true
		set_physics_process(true)
		shut = false
		if by is Node3D:
			turned = 1.0 if to_local(by.global_position).z > 0 else -1.0
		for n in locks:
			var t := move().set_parallel()
			t.tween_property(n, "position:y", -high * 0.4, 0.35).set_ease(Tween.EASE_IN).set_trans(Tween.TRANS_QUAD)
			t.tween_property(n, "scale", Vector3.ONE * 0.01, 0.4)
			t.chain().tween_callback(n.queue_free)
			Make.sparkle(self, Vector3(0, high * 0.5, 0), Color(1, 0.9, 0.5))
		locks = []
		_lamp()
		Make.puff(self, Vector3(0, 0.1, 0), Color(0.75, 0.7, 0.62), 0.6)
		if not done:
			happen(by)
		changed.emit(true)
		if not how.get("closes", false) and not how.has("auto"):
			not_usable()

	func close() -> void:
		if aim == 0.0:
			return
		aim = 0.0
		busy = true
		set_physics_process(true)
		usable()
		changed.emit(false)

	func switch(on: bool, by: Node = null) -> void:
		if on:
			open(by)
		else:
			close()
			shut = true
			_lamp()

	func _physics_process(d: float) -> void:
		if part != aim:
			part = move_toward(part, aim, d / secs)
			var e := part * part * (3 - 2 * part)
			for l in leaves:
				var b: Node3D = l[0]
				match kind:
					"swing", "double":
						b.rotation.y = -l[2] * turned * e * how.get("angle", 1.9) * (1 if kind == "double" or true else 1)
					"slide":
						b.position.x = l[1].x + l[2] * e * (l[3] - 0.06)
					"up":
						b.position.y = e * (high - 0.15)
					"sink":
						b.position.y = -e * (high + 0.02)
		elif how.has("auto") and not shut:  # opens by itself for whoever comes near
			var near_ := false
			for b in keeper.folk:
				if is_instance_valid(b) and near(b, float(how.auto) if not how.auto is bool else 2.6):
					near_ = true
			if near_ and aim == 0.0 and not lacks():
				use(keeper.folk[0])
			idle = 0.0 if near_ else idle + d
			if idle > 1.2 and aim == 1.0 and how.get("closes", true):
				close()
		elif how.has("close_after") and aim == 1.0:
			idle += d
			if idle > how.close_after:
				idle = 0.0
				close()
				if how.get("shut", false):
					shut = true
					_lamp()
		else:
			busy = false

	func my_want() -> Dictionary:
		var k := lacks()
		if k:
			var w := _fetch(k)
			if w:
				return w
		return super()

	func _fetch(k: String) -> Dictionary:
		var best: Node
		for i in keeper.from.get(k, []):
			if is_instance_valid(i) and not i.done and (best == null or i.global_position.distance_to(Yard.me.global_position) < best.global_position.distance_to(Yard.me.global_position)):
				best = i
		return best.want() if best else {}


# ---- chests ----------------------------------------------------------------------------------------------------------
class Chest extends Base:
	var lid: Node3D
	var lock: Node3D
	var key := ""

	func make() -> void:
		verb = "open"
		reach = 1.7
		var tall: float = how.get("tall", 0.8)
		var n := model(how.get("model", ["treasure chest", "chest"]), tall)
		if n:
			lid = _find(n, "lid")
			if lid == null:
				n.queue_free()
				n = null
		if n == null:
			n = _own(tall)
		add_child(n)
		solid(self, [[Vector3(0, tall * 0.42, 0), Vector3(tall * 1.35, tall * 0.84, tall * 0.95)]])
		side = Vector3(0, 0, -0.75 * tall - 0.35)
		key = how.get("key", "")
		if key:
			if not key.ends_with("key"):
				key += " key"
			var m := Make.new()
			m.color = Make.tint(key.trim_suffix(" key"), Make.COLORS.gold)
			m.box("shiny", Vector3.ZERO, Vector3(0.2, 0.2, 0.08), 0.03)
			m.color = Color("c9d0d8")
			m.ring("metal", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 0.1, 0)), 0.06, 0.016, 12)
			m.color = Color("1f1b1a")
			m.ball("paint", Vector3(0, 0.01, -0.03), 0.025, 1.0, 8)
			lock = m.node()
			lock.position = Vector3(0, tall * 0.52, -tall * 0.52)
			add_child(lock)
		usable()
		for i in list():
			keeper.holds(i[0], self)

	func list() -> Array:  # [[name, number], ...]
		var o := []
		var h = how.get("holds", [])
		for i in h if h is Array else [h]:
			o.append([i, 1] if i is String else i)
		return o

	func _find(n: Node, word: String) -> Node3D:
		for c in n.get_children():
			if c is Node3D and word in c.name.to_lower():
				return c
			var got := _find(c, word)
			if got:
				return got
		return null

	func _own(t: float) -> Node3D:
		var root := Node3D.new()
		var c := Make.tint(how.get("color"), Color("8a4f2a"))
		var trim := Make.tint(how.get("trim"), Color("e2b13c"))
		var w := t * 1.35
		var z := t * 0.9
		var h := t * 0.58
		var m := Make.new()
		m.color = c
		for i in 3:
			m.color = c.darkened(0.06 * i)
			m.box("wood", Vector3(0, h * (0.17 + 0.33 * i), 0), Vector3(w * 0.97, h * 0.325, z * 0.97), 0.02)
		m.color = Color("2a1a12")
		m.box("wood", Vector3(0, h * 0.985, 0), Vector3(w * 0.88, 0.02, z * 0.86), 0.005)
		m.color = trim
		for x in [-1, 1]:
			for q in [-1, 1]:
				m.box("gold", Vector3(x * (w / 2 - 0.05), h / 2, q * (z / 2 - 0.05)), Vector3(0.13, h + 0.01, 0.13), 0.02)
			m.box("gold", Vector3(x * w * 0.24, h / 2, 0), Vector3(0.07, h + 0.005, z + 0.01), 0.015)
		m.box("gold", Vector3(0, 0.035, 0), Vector3(w + 0.02, 0.07, z + 0.02), 0.02)
		m.box("gold", Vector3(0, h - 0.03, 0), Vector3(w + 0.015, 0.06, z + 0.015), 0.015)
		root.add_child(m.node())
		lid = Node3D.new()
		lid.position = Vector3(0, h, z / 2)
		var l := Make.new()
		var arc := PackedVector2Array()
		for i in 13:
			arc.append(Vector2(cos(PI * i / 12) * z / 2, sin(PI * i / 12) * t * 0.36 + 0.03))
		arc.append(Vector2(-z / 2, 0))
		arc.append(Vector2(z / 2, 0))
		var turn := Basis(Vector3.UP, PI / 2)
		l.color = c.lightened(0.04)
		l.cut("wood", Transform3D(turn, Vector3(0, 0, -z / 2)), arc, w * 0.96, 0.02)
		l.color = trim
		for x in [-1.0, -0.48, 0.48, 1.0]:
			var big := arc.duplicate()
			for i in big.size():
				big[i] *= 1.035
			l.cut("gold", Transform3D(turn, Vector3(x * (w / 2 - 0.05), 0, -z / 2)), big, 0.12 if absf(x) == 1 else 0.07, 0.015)
		l.box("gold", Vector3(0, 0.0, -z - 0.01), Vector3(0.18, 0.2, 0.06), 0.02)
		l.color = Color("2a1a12")
		l.ball("paint", Vector3(0, 0.0, -z - 0.04), 0.025, 1.0, 8)
		lid.add_child(l.node())
		root.add_child(lid)
		return root

	func hint() -> String:
		return "Needs the " + key if key and keeper.bag.get(key, 0) < 1 else "Open"

	func use(by: Node = null) -> bool:
		if done:
			return false
		if key:
			if keeper.bag.get(key, 0) < 1:
				say("Locked. It needs the " + key, key)
				return false
			keeper.give(key, -1)
			var u := move().set_parallel()
			u.tween_property(lock, "position:y", 0.05, 0.3).set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_IN)
			u.tween_property(lock, "scale", Vector3.ONE * 0.01, 0.35)
		not_usable()
		busy = true
		var tall: float = how.get("tall", 0.8)
		var t := move()
		t.tween_property(lid, "rotation:x", lid.rotation.x + 1.95 * (1.0 if lid.position.z >= 0 else -1.0), 0.45).set_trans(Tween.TRANS_BACK).set_ease(Tween.EASE_OUT)
		var i := 0
		for q in list():
			t.tween_callback(_show.bind(q[0], q[1], by, i))
			t.tween_interval(0.5)
			i += 1
		t.tween_callback(func(): busy = false)
		Make.lamp(self, Vector3(0, tall * 0.8, 0), Color(1, 0.8, 0.35), 3.0, 2.0)
		Make.burst(self, Vector3(0, tall * 0.6, 0), {"color": Color(1, 0.85, 0.35), "n": 30, "speed": 3.0, "spread": 35.0, "fall": 1.0, "size": 0.15, "life": 1.1})
		happen(by)
		return true

	func _show(name_: String, n: int, by: Node, i: int) -> void:
		var tall: float = how.get("tall", 0.8)
		if how.get("spill", false):
			load("res://kit/items.gd").spill(get_parent(), position + Vector3(0, tall, 0), name_, n, -global_basis.z)
			return
		keeper.give(name_, n)
		say("You got the " + name_ if n == 1 else "You got " + many(n, name_), name_)
		if not Make.blind:
			var m: Node3D = load("res://kit/items_take.gd").figure(name_, how.get("colors", {}).get(name_))
			m.position = Vector3(0.25 * i, tall * 0.5, 0)
			add_child(m)
			var t := create_tween()
			t.tween_property(m, "position:y", tall + 0.75, 0.6).set_trans(Tween.TRANS_BACK).set_ease(Tween.EASE_OUT)
			t.parallel().tween_property(m, "rotation:y", 5.0, 1.4)
			t.tween_property(m, "scale", Vector3.ONE * 0.01, 0.25)
			t.tween_callback(m.queue_free)

	func my_want() -> Dictionary:
		if key and keeper.bag.get(key, 0) < 1:
			for i in keeper.from.get(key, []):
				if is_instance_valid(i) and not i.done:
					return i.want()
		return super()


# ---- levers, buttons, plates -----------------------------------------------------------------------------------------
class Switch extends Base:
	var kind := "lever"
	var on := false
	var part := 0.0
	var arm: Node3D
	var lamp: MeshInstance3D
	var left := 0.0
	var high := 0.0
	var load_ := 0.0  # weight asked for

	func make() -> void:
		kind = how.get("kind", kind)
		var c := Make.tint(how.get("color"), Make.COLORS.red)
		match kind:
			"lever":
				verb = "pull"
				reach = 1.7
				high = 0.5
				var n: Node3D
				if how.has("model"):
					n = model(how.model, how.get("tall", 0.0))
					add_child(n)
					for q in n.find_children("*lever*", "Node3D", true, false):
						arm = q
				if n == null:
					var m := Make.new()
					m.color = Color("6b6f7a")
					m.box("stone", Vector3(0, 0.12, 0), Vector3(0.62, 0.24, 0.5), 0.05)
					m.color = Color("3f434d")
					m.box("metal", Vector3(0, 0.27, 0), Vector3(0.16, 0.09, 0.42), 0.02)
					m.color = Make.COLORS.gold
					for x in [-1, 1]:
						m.turned("gold", Transform3D(Basis(Vector3.BACK, -PI / 2 * x), Vector3(x * 0.07, 0.3, 0)), [[0, 0], [0.12, 0], [0.12, 0.03], [0.05, 0.05], [0, 0.05]], 14)
					add_child(m.node())
					arm = Node3D.new()
					arm.position.y = 0.3
					var a := Make.new()
					a.color = Color("b9c0ca")
					a.tube("metal", Vector3.ZERO, Vector3(0, 0.62, 0), 0.032, 10)
					a.color = c
					a.ball("shiny", Vector3(0, 0.68, 0), 0.105)
					arm.add_child(a.node())
					add_child(arm)
				arm.rotation.x = _angle(0.0)
				solid(self, [[Vector3(0, 0.25, 0), Vector3(0.62, 0.5, 0.5)]], false, 1 | 8)
				side = Vector3(0, 0, -0.75)
				usable()
			"button":  # on a post, pressed with the use button or hit
				verb = "press"
				reach = 1.6
				high = 0.95
				var m := Make.new()
				m.color = Color("6d7480")
				m.turned("metal", Vector3.ZERO, [[0, 0], [0.26, 0], [0.26, 0.07], [0.12, 0.12], [0.1, 0.8], [0.2, 0.86], [0.2, 0.93], [0, 0.93]], 16)
				m.color = Color("f0b429")
				m.ring("metal", Vector3(0, 0.93, 0), 0.16, 0.025, 18)
				add_child(m.node())
				arm = Node3D.new()
				arm.position.y = 0.93
				var a := Make.new()
				a.color = c
				a.turned("shiny", Vector3.ZERO, [[0, 0], [0.13, 0], [0.135, 0.07], [0.1, 0.12], [0, 0.135]], 18)
				arm.add_child(a.node())
				add_child(arm)
				solid(self, [[Vector3(0, 0.5, 0), 0.2, 1.0]], false, 1 | 8)
				usable()
			_:  # plate, step: in the floor, pressed by whoever or whatever stands on it
				verb = "stand on"
				var w: float = how.get("wide", 1.3)
				reach = 0.5 * w
				var m := Make.new()
				m.color = Color("77746d")
				for i in 4:
					var a := PI / 2 * i
					m.box("stone", Transform3D(Basis(Vector3.UP, a), Vector3(0, 0.03, 0) + Vector3(0, 0, w / 2 + 0.05).rotated(Vector3.UP, a)), Vector3(w + 0.22, 0.09, 0.13), 0.03)
				add_child(m.node())
				arm = Node3D.new()
				var a := Make.new()
				a.color = c
				if kind == "step":
					a.turned("shiny", Vector3.ZERO, [[0, 0], [w * 0.42, 0], [w * 0.42, 0.1], [w * 0.36, 0.15], [0, 0.17]], 28)
				else:
					a.box("stone", Vector3(0, 0.05, 0), Vector3(w - 0.06, 0.11, w - 0.06), 0.03)
					a.color = c.lightened(0.45)
					a.cut("paint", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 0.106, 0)), Make.shape(how.get("mark", "circle"), w * 0.26), 0.01, 0.003)
				arm.add_child(a.node())
				add_child(arm)
				load_ = how.get("weight", 0.0)
		if kind in ["lever", "button"]:
			lamp = Make.once("switch lamp", func(m): m.ball("glow", Vector3.ZERO, 0.05, 1.0, 10))
			lamp.position = Vector3(0.22, 0.27, -0.2) if kind == "lever" else Vector3(0, 0.6, -0.12)
			add_child(lamp)
			_light()
		for x in opens():
			if "before" in x:
				x.before.append(self)

	func opens() -> Array:
		var o = how.get("opens", [])
		return o if o is Array else [o]

	func _angle(p: float) -> float:
		return lerpf(0.75, -0.75, p)

	func _light() -> void:
		if lamp and not Make.blind:
			var m := StandardMaterial3D.new()
			m.albedo_color = Color("48ff62") if on else Color("ff4030")
			m.emission_enabled = true
			m.emission = m.albedo_color
			m.emission_energy_multiplier = 2.0
			lamp.material_override = m

	func hint() -> String:
		return verb.capitalize()

	func use(by: Node = null) -> bool:
		if on and not how.get("both_ways", false):
			return false
		switch(not on, by)
		return true

	func take_hit(_share := 0.0, _from = null, _why := "", _push := 0.0) -> bool:  # a blow or a thrown thing works as well
		if kind in ["lever", "button"] and how.get("struck", true):
			use(Yard.me)
		return false

	func switch(to: bool, by: Node = null) -> void:
		if to == on:
			return
		on = to
		busy = true
		set_physics_process(true)
		left = how.get("back", 0.0)
		_light()
		Make.burst(self, Vector3(0, maxf(0.3, high), 0), {"color": Color(1, 0.9, 0.5), "n": 10, "speed": 2.0, "size": 0.1})
		if on:
			happen(by)
		else:
			done = false
		if kind in ["lever", "button"] and not how.get("both_ways", false):
			if on:
				not_usable()
			else:
				usable()
		for x in opens():
			if is_instance_valid(x):
				x.switch(on, by)
		changed.emit(on)

	func _pressed() -> bool:
		var w: float = how.get("wide", 1.3) * 0.5 + 0.1
		var sum := 0.0
		for b in keeper.folk + get_tree().get_nodes_in_group("weight"):
			if is_instance_valid(b):
				var p := to_local(b.global_position)
				if absf(p.x) < w and absf(p.z) < w and p.y > -0.25 and p.y < 0.3:
					sum += b.get_meta("kilos", 60.0)
		return sum > maxf(load_, 0.1)

	func _physics_process(d: float) -> void:
		if kind in ["plate", "step"]:
			var p := _pressed()
			if p and not on:
				switch(true, Yard.me)
			elif on and not p and how.get("stays", kind == "step") == false:
				switch(false)
		elif on and left > 0.0:  # goes back by itself
			left -= d
			if left <= 0.0:
				switch(false)
		var aim := 1.0 if on else 0.0
		if on and how.get("back", 0.0) > 0.0:
			aim = left / how.back
			part = maxf(part, 0.0)
		part = move_toward(part, aim, d * (6.0 if kind != "lever" else 4.0))
		if kind == "lever":
			arm.rotation.x = _angle(part)
		elif kind == "button":
			arm.position.y = 0.93 - 0.07 * part
		else:
			arm.position.y = -0.085 * part
		busy = part != aim or left > 0.0

	func my_want() -> Dictionary:
		var w := super()
		if kind in ["plate", "step"]:
			w.radius = 0.2
			w.erase("press")
			for b in get_tree().get_nodes_in_group("weight"):  # a crate made for it
				if b.get("for_plate") == self:
					return b.want()
		return w
