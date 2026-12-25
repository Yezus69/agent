extends RefCounted
## The things of the house one opens, turns, carries, hides in and runs from. Every class is a node that knows the game (g) and tells it what happened.

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const WOOD := Color("6b4126")
const STEEL := Color("8d97a3")
const DARK := Color("2b3038")
const BRASS := Color("d8a640")


## What the use button works on. stand: where one stands for it.
class Gear extends Node3D:
	var g: Node3D
	var what := "thing"
	var reach := 1.05
	var done := false
	var place := Vector3.ZERO
	var size := Vector3(1, 1, 1)
	var flags := {"use": true}
	var where := -1  # the room where one stands for it
	var open_ := false

	func set_up(game: Node3D, name_: String, at: Vector3, yaw := 0.0, stand_ = null) -> Node3D:
		g = game
		what = name_
		position = at
		rotation.y = yaw
		place = stand_ if stand_ != null else at
		where = g.house.room_of(place)
		g.add_child(self)
		g.offers.append(self)
		set_physics_process(false)
		make()  # it may say that it is nothing to use: beams, cameras
		if flags.get("use", false):
			usable()
		Yard.thing(self, what, {"use": flags.get("use", false), "good": flags.get("good", false), "hurts": flags.get("hurts", false), "size": size})
		return self

	func make() -> void:
		pass

	func usable(on := true) -> void:
		open_ = on
		offer()

	## Only from inside its own room: nothing is reached through a wall or a floor.
	func offer() -> void:
		var on: bool = open_ and g.here == where
		if on == is_in_group("use"):
			return
		for k in ["use", "usable"]:
			if on:
				add_to_group(k)
			else:
				remove_from_group(k)

	func stand() -> Vector3:
		return place

	func hint() -> String:
		return "Use"

	func use(_by) -> void:
		pass

	func near() -> bool:
		var q: Vector3 = g.hero.global_position - place
		return g.here == where and Vector2(q.x, q.z).length() < reach - 0.15 and absf(q.y) < 1.0

	func want(verb := "use", hidden := false) -> Dictionary:
		var w := {"what": what, "verb": verb, "at": self, "radius": Vector2(global_position.x - place.x, global_position.z - place.z).length() + 0.3}
		if hidden:
			w.hidden = true
		if near():
			w.press = "x"
		return w


## A door on hinges: whoever walks against it swings it open, fast or softly; after a while it falls shut again.
class Swing extends AnimatableBody3D:
	var g: Node3D
	var link: Dictionary
	var wide := 1.2
	var angle := 0.0
	var speed := 0.0
	var rest := 0.0
	var yaw := 0.0
	var middle := Vector3.ZERO
	var lock := ""  # "card": opens to the card only; "shut": to nobody
	var lamp: MeshInstance3D
	var told := 0.0

	func set_up(game: Node3D, l: Dictionary, look: String) -> Node3D:
		g = game
		link = l
		wide = l.wide
		var along := Vector3(absi(l.dir.y), 0, absi(l.dir.x))
		middle = l.at
		position = l.at - along * wide / 2
		yaw = atan2(-along.z, along.x)
		rotation.y = yaw
		sync_to_physics = false
		collision_layer = 8
		collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(wide - 0.06, l.high - 0.03, 0.07)
		c.position = Vector3(wide / 2, l.high / 2, 0)
		add_child(c)
		if g.seen:
			_dress(look, l.high)
		g.add_child(self)
		set_physics_process(false)
		return self

	func _dress(look: String, high: float) -> void:
		var m := Make.new()
		var w := wide - 0.05
		var tone: Color = {"dark": Color("4a2a18"), "warm": Color("7d4f2c"), "white": Color("e6dfcf"), "steel": Color("6d7885"), "green": Color("2f4a3c")}[look]
		var s := "metal" if look == "steel" else "paint" if look in ["white", "green"] else "wood"
		m.color = tone
		m.box(s, Vector3(w / 2, high / 2, 0), Vector3(w, high - 0.04, 0.055), 0.01)
		m.color = tone.darkened(0.18)
		if look != "steel":
			for y in [[0.62, 0.78], [1.62, 0.95]]:
				for x in [0.27, 0.73]:
					if y[0] + y[1] / 2 < high:
						m.box(s, Vector3(w * x, y[0], 0), Vector3(w * 0.36, y[1], 0.075), 0.02)
		else:
			m.box(s, Vector3(w / 2, high * 0.72, 0), Vector3(w * 0.5, 0.5, 0.07), 0.01)
		m.color = BRASS
		for z in [-0.075, 0.075]:
			m.ball("gold", Vector3(w - 0.1, 1.05, z), 0.042, 1.0, 10)
		add_child(m.node())

	func pushed(by: Node3D, way: Vector3, _v: float) -> void:
		if lock:
			if lock == "card" and g.has_card:
				unlock()
			else:
				if told <= 0.0:
					told = 2.0
					set_physics_process(true)
					g.tell("Locked. Only a key card opens it." if lock == "card" else "It is shut now.", "key")
				return
		var pace: float = clampf(Vector2(by.wish.x, by.wish.z).length() * (1.0 if not by.low else 0.3) * by.s.run, 1.0, 6.0) if "wish" in by else 3.0
		_swing(way, clampf(pace, 1.4, 6.0) / (wide * 0.6))
		if pace > 4.0 and absf(angle) < 0.3 and rest > 0.3:
			g.noise(middle, 7.5, "a door flies open")
		rest = 0.0

	## A push turns the leaf the way it is pushed, also from behind.
	func _swing(way: Vector3, v: float, on := false) -> void:
		var s := -signf(way.dot(Vector3(sin(yaw + angle), 0, cos(yaw + angle))))
		if s == 0.0:
			s = 1.0
		if on and absf(angle) > 0.25:  # one of the house: goes on opening it
			s = signf(angle)
		speed = s * maxf(speed * s, v)
		set_physics_process(true)

	func unlock() -> void:
		if lock:
			lock = ""
			Yard.did("unlock")
			g.beep(middle + Vector3(0, 1.2, 0), true)
			g.tell("Beep. The card opens the door.", "key")

	## Somebody of the house wants to go through, coming from p.
	func ask(p: Vector3) -> void:
		rest = 0.0
		if absf(angle) < 1.2:
			var way := middle - p
			_swing(Vector3(way.x, 0, way.z), 3.4, true)

	func shut_for_good() -> void:
		lock = "shut"
		angle = 0.0
		speed = 0.0
		rotation.y = yaw

	func _physics_process(d: float) -> void:
		told -= d
		angle = clampf(angle + speed * d, -1.75, 1.75)
		speed *= 1.0 - 2.4 * d
		rest += d
		if rest > 1.3:
			var free := true
			for b in g.walkers():
				var q: Vector3 = b.global_position - middle
				if absf(q.y) < 1.5 and Vector2(q.x, q.z).length() < 1.45:
					free = false
			if free:
				speed = -signf(angle) * 1.7
			else:
				speed = 0.0
			if absf(angle) < 0.05:
				angle = 0.0
				speed = 0.0
				if told <= 0.0:
					set_physics_process(false)
		rotation.y = yaw + angle


## A light switch beside a door.
class Switch extends Gear:
	var room: Dictionary
	var dot: MeshInstance3D

	func make() -> void:
		size = Vector3(0.3, 1.5, 0.3)
		reach = 0.95
		if g.seen:
			var m := Make.new()
			m.color = Color("e8e2d2")
			m.box("shiny", Vector3(0, 1.25, 0.02), Vector3(0.13, 0.19, 0.03), 0.01)
			add_child(m.node())
			dot = MeshInstance3D.new()
			dot.mesh = BoxMesh.new()
			dot.mesh.size = Vector3(0.05, 0.09, 0.03)
			dot.position = Vector3(0, 1.25, 0.04)
			add_child(dot)
			show_it()

	func show_it() -> void:
		if dot:
			dot.material_override = g.house.Lamp._glow(Color(1.0, 0.75, 0.35) if room.lit else Color(0.9, 0.25, 0.15), 1.4 if room.lit else 0.8)

	func hint() -> String:
		return "Light off" if room.lit else "Light on"

	func use(by) -> void:
		g.light(room, not room.lit)
		room.touched = by == g.hero and not room.lit
		if by == g.hero:
			Yard.did("lever")
			g.noise(global_position, 2.0, "a click")


## A place to vanish into: wardrobe, locker, bush.
class Hideout extends Gear:
	var kind := "wardrobe"
	var eyes: Node3D

	func make() -> void:
		reach = 1.1
		size = Vector3(1.2, 2.0, 0.7) if kind != "bush" else Vector3(1.4, 1.2, 1.4)
		if g.seen:
			eyes = Node3D.new()
			for x in [-0.06, 0.06]:
				var e := MeshInstance3D.new()
				e.mesh = SphereMesh.new()
				e.mesh.radius = 0.03
				e.mesh.height = 0.05
				e.position = Vector3(x, 1.5 if kind != "bush" else 0.75, {"bush": -0.62, "curtain": -0.2}.get(kind, -0.36))
				e.material_override = g.house.Lamp._glow(Color(1, 1, 0.92), 1.6)
				eyes.add_child(e)
			add_child(eyes)
			eyes.visible = false

	func hint() -> String:
		return "Hide"

	func use(by) -> void:
		if by == g.hero:
			g.hide_in(self)


## Drawers that slide out one after the other. inside: what each holds: "" "coins" "code a" "drops" ...
class Drawers extends Gear:
	var inside := [""]
	var fronts := []  # the drawer nodes, or leaves of a cupboard
	var open := 0
	var shape := "desk"  # desk cabinet cupboard
	var slide := []  # [node, how far, t]

	var going := false  # one drawer after the other, as long as somebody stands there
	var next := 0.0

	func hint() -> String:
		return "Search"

	func left() -> int:
		return inside.size() - open

	func use(_by) -> void:
		if going or open >= inside.size():
			return
		going = true
		next = 0.0
		set_physics_process(true)

	func _pull() -> void:
		var k := open
		open += 1
		if k < fronts.size() and fronts[k]:
			slide.append([fronts[k], 0.0])
		Yard.did("open drawer")
		g.noise(global_position, 1.8, "a drawer")
		g.found(inside[k], global_position + Vector3(0, 1.0, 0), self)
		if open >= inside.size():
			done = true
			going = false
			usable(false)

	func _physics_process(d: float) -> void:
		if going:
			next -= d
			var q: Vector3 = g.hero.global_position - place
			if g.hidden or g.here != where or Vector2(q.x, q.z).length() > reach + 0.4:
				going = false
			elif next <= 0.0:
				next = 0.5
				_pull()
		for s in slide:
			s[1] = minf(1.0, s[1] + 4.0 * d)
			if shape == "cupboard":
				s[0].rotation.y = s[0].get_meta("way") * 1.75 * smoothstep(0.0, 1.0, s[1])
			else:
				s[0].position.z = s[0].get_meta("z") - 0.3 * smoothstep(0.0, 1.0, s[1])
		slide = slide.filter(func(s): return s[1] < 1.0)
		if slide.is_empty() and not going:
			set_physics_process(false)

	func make() -> void:
		var n: int = inside.size()
		if not g.seen:
			size = Vector3(1.4, 0.8, 0.7)
			return
		var m := Make.new()
		var tone: Color = WOOD if g.house.kind != "bank" else Color("40291a")
		match shape:
			"desk":
				size = Vector3(1.6, 0.8, 0.75)
				m.color = tone
				m.box("wood", Vector3(0, 0.76, 0), Vector3(1.6, 0.05, 0.76), 0.015)
				m.color = Color("23402f") if g.house.kind != "bank" else Color("5a2424")
				m.box("cloth", Vector3(0, 0.788, 0.02), Vector3(0.9, 0.012, 0.5), 0.004)
				m.color = tone.darkened(0.12)
				for x in [-0.58, 0.58]:
					m.box("wood", Vector3(x, 0.37, 0.02), Vector3(0.4, 0.74, 0.68), 0.01)
				m.box("wood", Vector3(0, 0.45, 0.33), Vector3(0.8, 0.56, 0.03), 0.01)
				add_child(m.node())
				for k in n:
					_front(Vector3(0.58 if k % 2 == 0 else -0.58, 0.6 - 0.23 * (k / 2), -0.335), Vector3(0.35, 0.2, 0.5), tone)
			"cabinet":
				size = Vector3(0.62, 1.32, 0.62)
				m.color = Color("59636b")
				m.box("metal", Vector3(0, 0.66, 0.01), Vector3(0.62, 1.32, 0.6), 0.01)
				add_child(m.node())
				for k in n:
					_front(Vector3(0, 1.32 - (k + 0.5) * 1.3 / maxi(n, 3) , -0.3), Vector3(0.55, 1.2 / maxi(n, 3) - 0.03, 0.45), Color("6e7a84"))
			"dresser":
				size = Vector3(1.1, 0.95, 0.5)
				m.color = tone
				m.box("wood", Vector3(0, 0.92, 0), Vector3(1.14, 0.05, 0.52), 0.015)
				m.box("wood", Vector3(0, 0.46, 0.01), Vector3(1.08, 0.88, 0.47), 0.01)
				add_child(m.node())
				for k in n:
					_front(Vector3(0, 0.76 - k * 0.8 / maxi(n, 3), -0.24), Vector3(0.98, 0.72 / maxi(n, 3) - 0.02, 0.38), tone.lightened(0.08))
			"cupboard":
				size = Vector3(1.2, 0.92, 0.65)

	func _front(at: Vector3, q: Vector3, tone: Color) -> void:
		var m := Make.new()
		m.color = tone.lightened(0.07)
		m.box("wood" if shape != "cabinet" else "metal", Vector3(0, 0, 0), Vector3(q.x, q.y, 0.025), 0.008)
		m.color = tone.darkened(0.3)
		m.box("wood" if shape != "cabinet" else "metal", Vector3(0, -0.01, q.z / 2), Vector3(q.x - 0.04, q.y * 0.75, q.z), 0.004)
		m.color = BRASS
		m.box("gold", Vector3(0, 0.01, -0.03), Vector3(minf(0.16, q.x * 0.35), 0.022, 0.03), 0.008)
		var n := m.node()
		n.position = at
		n.set_meta("z", at.z)
		add_child(n)
		fronts.append(n)


## A picture that swings aside; behind it a small safe with a note on it.
class Picture extends Gear:
	var inside := "code a"
	var size_ := Vector2(1.0, 0.8)
	var leaf: Node3D
	var t := 0.0

	func make() -> void:
		size = Vector3(size_.x, 1.0, 0.2)
		if not g.seen:
			return
		var m := Make.new()
		m.color = Color("4b545c")
		m.box("metal", Vector3(0, 1.72, 0.0), Vector3(0.5, 0.46, 0.06), 0.02)
		m.color = Color("7b8791")
		m.box("metal", Vector3(0, 1.72, 0.035), Vector3(0.4, 0.36, 0.03), 0.02)
		m.color = BRASS
		m.ball("gold", Vector3(-0.1, 1.72, 0.07), 0.04)
		m.color = Color("f4ecb0")
		m.box("paint", Vector3(0.09, 1.74, 0.055), Vector3(0.14, 0.14, 0.006), 0.002)
		var s := m.node()
		s.rotation.y = PI
		add_child(s)
		leaf = Node3D.new()
		leaf.position = Vector3(-size_.x / 2 - 0.05, 1.72, -0.1)
		add_child(leaf)
		var f := Make.new()
		f.color = BRASS.darkened(0.1)
		for e in [-1.0, 1.0]:
			f.box("gold", Vector3(size_.x / 2 + e * size_.x / 2, 0, 0), Vector3(0.09, size_.y + 0.12, 0.06), 0.02)
			f.box("gold", Vector3(size_.x / 2, e * size_.y / 2, 0), Vector3(size_.x, 0.09, 0.06), 0.02)
		f.color = Color("3a2a1c")
		f.box("wood", Vector3(size_.x / 2, 0, 0.02), Vector3(size_.x, size_.y, 0.02), 0.004)
		leaf.add_child(f.node())
		var c := MeshInstance3D.new()
		c.mesh = QuadMesh.new()
		c.mesh.size = size_
		c.material_override = g.house._canvas()
		c.position = Vector3(size_.x / 2, 0, -0.005)
		c.rotation.y = PI
		c.set_instance_shader_parameter("luck", float(hash([position, what]) % 997))
		leaf.add_child(c)

	func hint() -> String:
		return "Look behind it"

	func use(_by) -> void:
		if done:
			return
		done = true
		usable(false)
		Yard.did("hidden way")
		Yard.did("open")
		set_physics_process(true)
		g.found(inside, global_position + Vector3(0, 1.6, 0), self)

	func _physics_process(d: float) -> void:
		t = minf(1.0, t + 1.8 * d)
		if leaf:
			leaf.rotation.y = 2.0 * smoothstep(0.0, 1.0, t)
		if t >= 1.0:
			set_physics_process(false)


## The house plan on the wall of the hall.
class Board extends Gear:
	var feet := false

	func make() -> void:
		size = Vector3(1.4, 2.0, 0.3)
		flags = {"use": true, "good": true}
		if not g.seen:
			return
		var m := Make.new()
		m.color = Color("3c2a1c")
		if feet:
			for x in [-0.68, 0.68]:
				m.box("wood", Vector3(x, 1.06, 0.02), Vector3(0.07, 2.12, 0.07), 0.01)
				m.box("wood", Vector3(x, 0.04, 0.02), Vector3(0.09, 0.08, 0.6), 0.02)
			m.box("wood", Vector3(0, 1.55, 0.035), Vector3(1.4, 1.0, 0.03), 0.01)
		m.box("wood", Vector3(0, 1.55, 0), Vector3(1.44, 1.04, 0.05), 0.02)
		m.color = Color("dfe8ee")
		m.box("paint", Vector3(0, 1.55, -0.03), Vector3(1.3, 0.9, 0.02), 0.004)
		m.color = Color("2f5f94")
		var q: Rect2 = g.house.bounds()
		var k := minf(1.2 / q.size.x, 0.8 / q.size.y)
		for r in g.house.plan.rooms:
			if r.floor == g.house.ground:
				var b: Rect2i = r.rect
				var c := (Vector2(b.position) + Vector2(b.size) / 2 - q.get_center()) * k
				var w := Vector2(b.size) * k
				for e in [[Vector2(0, -w.y / 2), Vector2(w.x, 0.012)], [Vector2(0, w.y / 2), Vector2(w.x, 0.012)], [Vector2(-w.x / 2, 0), Vector2(0.012, w.y)], [Vector2(w.x / 2, 0), Vector2(0.012, w.y)]]:
					m.box("paint", Vector3(-(c.x + e[0].x), 1.55 - (c.y + e[0].y), -0.045), Vector3(e[1].x, e[1].y, 0.008), 0.001)
		m.color = Color("c23b2e")
		m.box("paint", Vector3(0.1, 1.5, -0.05), Vector3(0.06, 0.06, 0.01), 0.002)
		add_child(m.node())
		var l := OmniLight3D.new()
		l.position = Vector3(0, 2.2, -0.6)
		l.light_energy = 0.8
		l.omni_range = 2.4
		l.light_color = Color(1, 0.9, 0.7)
		add_child(l)

	func hint() -> String:
		return "Take the house plan"

	func use(_by) -> void:
		if done:
			return
		done = true
		usable(false)
		g.got_plan()


## ---- the kitchen -------------------------------------------------------------------------------------------------------------------
## The coffee pot: empty, water, on the plate, coffee, spiked. It is carried in both hands.
class Pot extends RigidBody3D:
	var g: Node3D
	var state := "empty"
	var at_: Node3D  # the thing it stands in or on
	var steam: Node3D
	var what := "coffee pot"
	var reach := 1.2
	var free := true

	func offer() -> void:
		var on: bool = free and (g.hero == null or g.hero.hands.holds == self or g.house.room_of(global_position) == g.here)
		if on != is_in_group("carry"):
			if on:
				add_to_group("carry")
			else:
				remove_from_group("carry")

	func leave(on: bool) -> void:
		free = on
		offer()

	func set_up(game: Node3D, at: Vector3) -> Node3D:
		g = game
		position = at
		mass = 1.5
		freeze = true
		collision_layer = 0
		collision_mask = 9
		var c := CollisionShape3D.new()
		c.shape = CylinderShape3D.new()
		c.shape.radius = 0.11
		c.shape.height = 0.28
		c.position.y = 0.14
		add_child(c)
		g.add_child(self)
		add_to_group("carry")
		add_to_group("usable")
		if g.seen:
			var m := Make.new()
			m.color = Color("b9c2cc")
			m.turned("metal", Vector3.ZERO, [[0.0, 0.0], [0.115, 0.0], [0.12, 0.03], [0.085, 0.19], [0.075, 0.24], [0.09, 0.255], [0.0, 0.29]], 18)
			m.color = Color("22252a")
			m.ball("paint", Vector3(0, 0.305, 0), 0.02)
			m.tube("paint", Vector3(0.09, 0.21, 0), Vector3(0.18, 0.2, 0), 0.014)
			m.tube("paint", Vector3(0.18, 0.2, 0), Vector3(0.17, 0.06, 0), 0.014)
			m.color = Color("b9c2cc")
			m.tube("metal", Vector3(-0.09, 0.15, 0), Vector3(-0.17, 0.24, 0), 0.022, 10, 0.012)
			add_child(m.node())
		Yard.thing(self, what, {"use": true, "good": true, "size": Vector3(0.4, 0.4, 0.4)})
		return self

	func hint() -> String:
		return "Take the pot"

	func picked(_by) -> void:
		if at_ and at_.has_method("taken"):
			at_.taken()
		at_ = null
		Yard.did("take")
		g.cook("took")

	func dropped(_by) -> void:
		g.noise(global_position, 2.5, "a clank")

	func thrown(_by, _v) -> void:
		g.noise(global_position, 6.0, "a pot flies")
		if state != "empty":
			state = "empty"

	func put_on(who: Node3D, at: Vector3) -> void:
		at_ = who
		freeze = true
		linear_velocity = Vector3.ZERO
		global_transform = Transform3D(Basis(Vector3.UP, who.global_rotation.y), at)
		leave(true)


## Something in the kitchen that takes the pot out of one's hands.
class Station extends Gear:
	var pot: Pot
	var top := 0.92
	var aside := 0.0

	func take(_by, thing: Node) -> bool:
		if thing is Pot and ready_for(thing):
			pot = thing
			thing.put_on(self, global_transform * Vector3(aside, top, 0))
			Yard.did("put down")
			came()
			return true
		return false

	func ready_for(_p: Pot) -> bool:
		return true

	func came() -> void:
		pass

	func taken() -> void:
		pot = null


class Sink extends Station:
	var t := 0.0
	var jet: MeshInstance3D

	func make() -> void:
		size = Vector3(0.8, 1.2, 0.65)
		top = 0.80
		if g.seen:
			jet = MeshInstance3D.new()
			jet.mesh = CylinderMesh.new()
			jet.mesh.top_radius = 0.012
			jet.mesh.bottom_radius = 0.016
			jet.mesh.height = 0.3
			jet.position = Vector3(0, 1.12, 0.02)
			jet.material_override = g.house.Lamp._glow(Color(0.6, 0.8, 1.0), 0.5)
			jet.visible = false
			add_child(jet)

	func hint() -> String:
		return "Water"

	func ready_for(p: Pot) -> bool:
		return p.state == "empty"

	func came() -> void:
		t = 1.0
		pot.leave(false)
		set_physics_process(true)
		if jet:
			jet.visible = true

	func use(_by) -> void:
		if pot == null:
			g.tell("Water. A pot would be useful.", "")

	func _physics_process(d: float) -> void:
		t -= d
		if t <= 0.0:
			set_physics_process(false)
			if jet:
				jet.visible = false
			if pot:
				pot.state = "water"
				pot.leave(true)
				Yard.did("pour")
				g.cook("water")


class Stove extends Station:
	const NEEDS := 10.0
	var heat := 0.0
	var late := 0.0
	var hot := false
	var plate: MeshInstance3D
	var puff := 0.0

	func make() -> void:
		size = Vector3(0.76, 1.1, 0.68)
		top = 0.93
		if g.seen:
			plate = MeshInstance3D.new()
			plate.mesh = CylinderMesh.new()
			plate.mesh.top_radius = 0.13
			plate.mesh.bottom_radius = 0.13
			plate.mesh.height = 0.015
			plate.position = Vector3(0, 0.925, 0)
			plate.material_override = g.house.Lamp._glow(Color(1.0, 0.28, 0.08), 2.0)
			plate.visible = false
			add_child(plate)

	func hint() -> String:
		return "Heat"

	func ready_for(p: Pot) -> bool:
		if p.state != "water":
			g.tell("Water first.", "")
		return p.state == "water"

	func came() -> void:
		heat = 0.0
		late = 0.0
		hot = true
		pot.leave(false)
		Yard.did("turn knob")
		if plate:
			plate.visible = true
		set_physics_process(true)
		g.cook("heating")

	func use(_by) -> void:
		if pot and pot.state == "coffee":
			if not g.has_drops:
				g.tell("Coffee. Something to sleep would go well with it.", "")
				return
			pot.state = "spiked"
			pot.leave(true)
			g.cook("spiked")
			g.hero.hands.take(pot)
		elif pot and hot:
			g.tell("Not hot yet.", "")

	func taken() -> void:
		super.taken()
		hot = false
		if plate:
			plate.visible = false
		set_physics_process(false)

	func _physics_process(d: float) -> void:
		if pot == null:
			return
		heat += d
		puff -= d
		if heat >= NEEDS and pot.state == "water":
			pot.state = "coffee"
			usable()
			Yard.did("cook")
			g.cook("coffee")
			g.tell("The coffee is ready.", "")
		if pot.state == "coffee":
			late += d
			if puff <= 0.0 and g.seen:
				puff = 0.5
				Marks.burst(g, pot.global_position + Vector3(0, 0.35, 0), "smoke", 0.35, Color(0.9, 0.9, 0.9))
			if late > g.patience:
				pot.state = "empty"
				pot.leave(true)
				hot = false
				if plate:
					plate.visible = false
				set_physics_process(false)
				g.noise(global_position, 9.0, "the coffee boils over")
				g.tell("It boiled over! Start again with water.", "")
				g.cook("burnt")


class Cup extends Station:
	var full := false
	var drink: MeshInstance3D

	func make() -> void:
		size = Vector3(0.9, 1.0, 0.5)
		top = 0.78
		aside = -0.2
		reach = 1.25
		if g.seen:
			var m := Make.new()
			m.color = Color("f1ece2")
			m.turned("shiny", Vector3(0.2, 0.78, 0), [[0.0, 0.0], [0.03, 0.0], [0.045, 0.08], [0.04, 0.08], [0.028, 0.012], [0.0, 0.012]], 16)
			m.turned("shiny", Vector3(0.2, 0.775, 0), [[0.0, 0.0], [0.05, 0.0], [0.08, 0.012], [0.0, 0.01]], 18)
			add_child(m.node())
			drink = MeshInstance3D.new()
			drink.mesh = CylinderMesh.new()
			drink.mesh.top_radius = 0.038
			drink.mesh.bottom_radius = 0.034
			drink.mesh.height = 0.01
			drink.position = Vector3(0.2, 0.845, 0)
			var k := StandardMaterial3D.new()
			k.albedo_color = Color(0.2, 0.1, 0.05)
			k.roughness = 0.1
			drink.material_override = k
			drink.visible = false
			add_child(drink)

	func hint() -> String:
		return "The captain's cup"

	func ready_for(p: Pot) -> bool:
		if p.state != "spiked":
			g.tell("The captain's cup. Hot coffee belongs in it." if p.state != "coffee" else "Not without the drops.", "")
		return p.state == "spiked"

	func came() -> void:
		full = true
		pot.state = "empty"
		usable(false)
		if drink:
			drink.visible = true
		Yard.did("pour")
		Yard.did("serve")
		g.cook("served")

	func use(_by) -> void:
		g.tell("The captain's cup. Empty.", "")


## ---- eyes and beams -----------------------------------------------------------------------------------------------------------------
class Beams extends Gear:
	var wide := 6.0
	var t := 0.0
	var rows := []
	var on := true
	var rest := 0.0

	func make() -> void:
		size = Vector3(wide, 2.2, 0.2)
		flags = {"hurts": true}
		set_physics_process(true)
		if not g.seen:
			return
		var post := Make.new()
		post.color = DARK
		for x in [-1, 1]:
			post.box("metal", Vector3(x * (wide / 2 - 0.04), 1.15, 0), Vector3(0.09, 2.3, 0.13), 0.015)
		add_child(post.node())
		for i in 4:
			var b := MeshInstance3D.new()
			b.mesh = BoxMesh.new()
			b.mesh.size = Vector3(wide - 0.12, 0.022, 0.022)
			b.material_override = g.house.Lamp._glow(Color(1.0, 0.08, 0.1), 5.0)
			b.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(b)
			rows.append(b)
		var l := OmniLight3D.new()
		l.light_color = Color(1, 0.1, 0.1)
		l.light_energy = 0.9
		l.omni_range = 3.2
		l.position.y = 1.0
		add_child(l)
		rows.append(l)

	func heights() -> Array:
		var s := 0.35 * sin(t * 1.1 + position.x + position.z)
		return [0.42 + s, 0.95 + s, 1.5 + s, 2.05 + s]

	func off() -> void:
		on = false
		done = true
		for b in rows:
			b.visible = false
		set_physics_process(false)

	func _physics_process(d: float) -> void:
		t += d
		rest -= d
		var h := heights()
		for i in mini(4, rows.size()):
			rows[i].position.y = h[i]
		if rest > 0.0:
			return
		var q: Vector3 = global_transform.affine_inverse() * g.hero.global_position
		if absf(q.z) < 0.34 and absf(q.x) < wide / 2 and q.y > -0.5 and q.y < 2.0:
			var tall: float = 0.55 * g.hero.tall if g.hero.low else g.hero.tall
			for y in h:
				if y > q.y + 0.03 and y < q.y + tall:
					rest = 1.6
					g.touched_beam(self)
					return


## A camera on the wall that swings from side to side.
class Eye extends Gear:
	var t := 0.0
	var swing := 0.9
	var pace := 0.7
	var look := 0.0  # which way it looks now (yaw)
	var alert := 0.0
	var head: Node3D
	var far := 9.0
	var half := 0.42
	var lens: MeshInstance3D
	var rest := 0.0
	var tick := 0
	var cone: MeshInstance3D

	func make() -> void:
		size = Vector3(0.5, 0.5, 0.6)
		flags = {"hurts": true}
		set_physics_process(true)
		t = position.x * 0.7 + position.z
		if not g.seen:
			return
		head = Node3D.new()
		add_child(head)
		var m: Node3D = Lib.make("industrial_infrastructure/security_camera_01", 0.36)
		m.position.y = -0.18
		m.rotation.x = -0.45
		head.add_child(m)
		lens = MeshInstance3D.new()
		lens.mesh = SphereMesh.new()
		lens.mesh.radius = 0.045
		lens.mesh.height = 0.09
		lens.position = Vector3(0, 0.02, -0.36)
		head.add_child(lens)

	func gaze() -> Vector3:
		return Vector3(-sin(look), 0, -cos(look))

	func _physics_process(d: float) -> void:
		if not g.cams_on:
			if lens:
				lens.visible = false
			alert = 0.0
			return
		t += d
		look = rotation.y + swing * sin(t * pace) * (0.35 if alert > 0.3 else 1.0)
		if head:
			head.rotation.y = look - rotation.y
			lens.material_override = g.house.Lamp._glow(Color(0.2, 1.0, 0.3) if alert < 0.2 else Color(1.0, 0.7, 0.1) if alert < 0.99 else Color(1.0, 0.1, 0.1), 3.0)
		rest -= d
		tick += 1
		if tick % 6 == 0:
			var see: float = g.watched_by(global_position, gaze(), far, half, true, self)
			alert = clampf(alert + (see * g.quick * 0.8 if see > 0.0 else -0.35) * 6.0 * d, 0.0, 1.0)
			if alert >= 1.0 and rest <= 0.0:
				rest = 7.0
				g.camera_saw(self)


## The desk with the camera pictures: switches them all off.
class Monitors extends Gear:
	var screens := []

	func make() -> void:
		size = Vector3(1.8, 1.3, 0.7)
		if not g.seen:
			return
		var m := Make.new()
		m.color = Color("3a4148")
		m.box("metal", Vector3(0, 0.74, 0), Vector3(1.8, 0.05, 0.7), 0.01)
		for x in [-0.8, 0.8]:
			m.box("metal", Vector3(x, 0.36, 0.05), Vector3(0.08, 0.72, 0.6), 0.01)
		m.color = Color("15181c")
		for i in 6:
			m.box("paint", Vector3((i % 3 - 1) * 0.56, 1.0 + 0.4 * (i / 3), 0.16), Vector3(0.52, 0.37, 0.16), 0.02)
		m.color = Color("30363d")
		m.box("paint", Vector3(0, 0.79, -0.15), Vector3(0.8, 0.05, 0.26), 0.01)
		m.color = Color("c23b2e")
		m.box("shiny", Vector3(0.55, 0.8, -0.15), Vector3(0.09, 0.05, 0.09), 0.01)
		add_child(m.node())
		for i in 6:
			var s := MeshInstance3D.new()
			s.mesh = QuadMesh.new()
			s.mesh.size = Vector2(0.46, 0.31)
			s.position = Vector3((i % 3 - 1) * 0.56, 1.0 + 0.4 * (i / 3), 0.075)
			s.rotation.y = PI
			s.material_override = g.house.Lamp._glow(Color(0.35, 0.62 + 0.05 * i, 0.75), 0.75)
			add_child(s)
			screens.append(s)
		var l := OmniLight3D.new()
		l.position = Vector3(0, 1.3, -0.5)
		l.light_color = Color(0.5, 0.8, 1.0)
		l.light_energy = 0.8
		l.omni_range = 3.0
		add_child(l)
		screens.append(l)

	func hint() -> String:
		return "Cameras off"

	func use(_by) -> void:
		done = true
		usable(false)
		g.cams_on = false
		Yard.did("lever")
		Yard.treat("switched the cameras off")
		g.tell("The cameras are blind now.", "")
		for s in screens:
			s.visible = false


class Fuse extends Gear:
	var arm: Node3D
	var t := 0.0

	func make() -> void:
		size = Vector3(0.9, 1.9, 0.3)
		if not g.seen:
			return
		var m := Make.new()
		m.color = Color("7c8790")
		m.box("metal", Vector3(0, 1.35, 0), Vector3(0.9, 1.1, 0.16), 0.02)
		m.color = Color("20252b")
		for i in 8:
			m.box("paint", Vector3(-0.27 + 0.18 * (i % 4), 1.62 - 0.2 * (i / 4), -0.09), Vector3(0.12, 0.14, 0.04), 0.01)
		m.color = Color("e0b32a")
		m.cut("paint", Transform3D(Basis(Vector3.UP, PI), Vector3(0.28, 1.05, -0.09)), Make.star(0.11, 0.4, 3), 0.02)
		m.color = Color("4a5058")
		for x in [-0.3, 0.1, 0.35]:
			m.tube("metal", Vector3(x, 1.9, 0), Vector3(x, 3.6, 0.03), 0.03)
		add_child(m.node())
		arm = Node3D.new()
		arm.position = Vector3(-0.15, 1.1, -0.1)
		var a := Make.new()
		a.color = Color("b8bec5")
		a.tube("metal", Vector3.ZERO, Vector3(0, 0.3, -0.06), 0.022)
		a.color = Color("d13a2a")
		a.ball("shiny", Vector3(0, 0.32, -0.065), 0.05)
		arm.add_child(a.node())
		add_child(arm)

	func hint() -> String:
		return "Cut the power of the beams"

	func use(_by) -> void:
		if done:
			return
		done = true
		usable(false)
		set_physics_process(true)
		Yard.did("lever")
		if g.seen:
			Marks.burst(g, global_position + Vector3(0, 1.4, 0) - global_basis.z * 0.2, "sparks", 1.4)
		g.cut_beams(self)

	func _physics_process(d: float) -> void:
		t = minf(1.0, t + 5.0 * d)
		if arm:
			arm.rotation.x = -2.4 * t
		if t >= 1.0:
			set_physics_process(false)


## The vault door: a code, the wait for the time lock, three turns of the wheel.
class Vault extends Gear:
	const WAITS := 15.0
	var lock := 0.0  # seconds until the time lock lets the wheel go
	var digits: Label3D
	var opened := false
	var leaf := AnimatableBody3D.new()
	var wheel: Node3D
	var turns := 0
	var known := false
	var t := 0.0
	var spin := 0.0
	var light: MeshInstance3D
	var into := 1.0

	func make() -> void:
		size = Vector3(2.0, 2.5, 0.5)
		reach = 1.15
		leaf.sync_to_physics = false
		leaf.collision_layer = 1
		leaf.collision_mask = 0
		leaf.position = Vector3(-1.0, 0, 0.0)
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(2.0, 2.55, 0.3)
		c.position = Vector3(1.0, 1.27, 0)
		leaf.add_child(c)
		add_child(leaf)
		if not g.seen:
			return
		var m := Make.new()
		m.color = Color("aab3bc")
		m.turned("metal", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(1.0, 1.27, -0.2)), [[0.0, 0.0], [1.16, 0.0], [1.2, 0.05], [1.2, 0.3], [1.05, 0.36], [0.0, 0.36]], 36)
		m.color = Color("6d7780")
		m.turned("metal", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(1.0, 1.27, -0.23)), [[0.0, 0.0], [0.82, 0.0], [0.86, 0.04], [0.0, 0.06]], 36)
		m.color = BRASS
		for i in 10:
			var a := TAU * i / 10.0
			m.ball("gold", Vector3(1.0 + cos(a) * 1.0, 1.27 + sin(a) * 1.0, -0.21), 0.055)
		leaf.add_child(m.node())
		wheel = Node3D.new()
		wheel.position = Vector3(1.0, 1.27, -0.34)
		var w := Make.new()
		w.color = BRASS
		w.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3.ZERO), 0.36, 0.035)
		for i in 3:
			var a := PI * i / 3.0
			w.tube("gold", Vector3(cos(a), sin(a), 0) * -0.42, Vector3(cos(a), sin(a), 0) * 0.42, 0.024)
		w.ball("gold", Vector3(0, 0, -0.02), 0.08)
		wheel.add_child(w.node())
		leaf.add_child(wheel)
		var f := Make.new()
		f.color = Color("59626b")
		f.ring("metal", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 1.27, -0.18)), 1.28, 0.1, 40)
		f.color = Color("20252b")
		f.box("metal", Vector3(1.55, 1.3, -0.2), Vector3(0.26, 0.4, 0.07), 0.02)
		f.color = Color("cfd6dc")
		for i in 9:
			f.box("shiny", Vector3(1.55 + (i % 3 - 1) * 0.065, 1.32 - (i / 3) * 0.07, -0.245), Vector3(0.045, 0.045, 0.02), 0.006)
		add_child(f.node())
		light = MeshInstance3D.new()
		light.mesh = BoxMesh.new()
		light.mesh.size = Vector3(0.18, 0.05, 0.02)
		light.position = Vector3(1.55, 1.44, -0.24)
		light.material_override = g.house.Lamp._glow(Color(1, 0.12, 0.1), 2.5)
		add_child(light)
		digits = Label3D.new()
		digits.font_size = 72
		digits.outline_size = 0
		digits.pixel_size = 0.0021
		digits.modulate = Color(1.0, 0.72, 0.2)
		digits.position = Vector3(1.55, 1.6, -0.24)
		digits.rotation.y = PI
		digits.visible = false
		add_child(digits)

	func hint() -> String:
		return "Vault" if not known else "Turn the wheel"

	func use(_by) -> void:
		if done:
			return
		if not known:
			g.try_code(self)
			return
		if spin > 0.3:  # it is heavy: one turn after the other
			return
		turns += 1
		spin += 3.0
		set_physics_process(true)
		Yard.did("turn knob")
		g.noise(global_position, 2.5, "a wheel turns")
		if turns >= 3:
			done = true
			usable(false)

	func right() -> void:
		known = true
		lock = WAITS
		usable(false)
		set_physics_process(true)
		if light:
			light.material_override = g.house.Lamp._glow(Color(1.0, 0.65, 0.1), 2.5)
			digits.visible = true
		g._goal()

	func _tick(d: float) -> void:
		lock = maxf(0.0, lock - d)
		if digits:
			digits.text = "0:%02d" % ceili(lock)
		if lock == 0.0:
			usable()
			if light:
				light.material_override = g.house.Lamp._glow(Color(0.2, 1, 0.3), 2.5)
				digits.visible = false
			g.beep(global_position + Vector3(0, 1.3, 0), true)
			g.tell("Click. Turn the wheel.", "")
			g._goal()

	func _physics_process(d: float) -> void:
		if lock > 0.0:
			_tick(d)
			return
		if spin > 0.0:
			var v := minf(spin, 2.8 * d)
			spin -= v
			if wheel:
				wheel.rotation.z += v
		elif done and not opened:
			opened = true
			leaf.collision_layer = 0  # it swings slowly round whoever stands there
			g.vault_open(self)
		elif done and t < 1.0:
			t = minf(1.0, t + d / 2.6)
			leaf.rotation.y = into * 1.9 * smoothstep(0.0, 1.0, t)
		elif done:
			var q: Vector3 = leaf.global_transform.affine_inverse() * g.hero.global_position
			if q.x < -0.5 or q.x > 2.5 or absf(q.z) > 0.6:
				leaf.collision_layer = 1
				set_physics_process(false)
		else:
			set_physics_process(false)


class Jewel extends Gear:
	var gem: Node3D
	var t := 0.0
	var tone := Color(0.3, 0.9, 0.7)

	func make() -> void:
		size = Vector3(0.8, 1.6, 0.8)
		reach = 1.3
		flags = {"use": true, "good": true}
		set_physics_process(true)
		if not g.seen:
			return
		var m := Make.new()
		m.color = Color("1d2024")
		m.turned("shiny", Vector3.ZERO, [[0.0, 0.0], [0.42, 0.0], [0.42, 0.08], [0.26, 0.14], [0.24, 0.9], [0.34, 0.98], [0.34, 1.04], [0.0, 1.04]], 28)
		m.color = BRASS
		m.ring("gold", Vector3(0, 1.02, 0), 0.34, 0.02)
		m.color = Color("7a1626")
		m.turned("cloth", Vector3(0, 1.04, 0), [[0.0, 0.0], [0.26, 0.0], [0.24, 0.07], [0.0, 0.1]], 20)
		add_child(m.node())
		gem = Node3D.new()
		gem.position.y = 1.28
		var k := Make.new()
		k.color = tone
		k.turned("gem", Vector3(0, -0.13, 0), [[0.0, 0.0], [0.16, 0.15], [0.12, 0.23], [0.0, 0.24]], 8, true)
		gem.add_child(k.node())
		var l := OmniLight3D.new()
		l.light_color = tone
		l.light_energy = 1.6
		l.omni_range = 3.6
		gem.add_child(l)
		add_child(gem)

	func hint() -> String:
		return "Take the jewel"

	func use(_by) -> void:
		if done:
			return
		done = true
		usable(false)
		if gem:
			gem.visible = false
		Yard.did("steal")
		g.got_jewel(self)

	func _physics_process(d: float) -> void:
		t += d
		if gem:
			gem.rotation.y = t * 0.8
			gem.position.y = 1.28 + 0.02 * sin(t * 2.0)


## The iron gate in the garden wall, with its card reader.
class Gate extends Gear:
	var leaf := AnimatableBody3D.new()
	var t := 0.0
	var light: MeshInstance3D

	func make() -> void:
		size = Vector3(3.4, 3.0, 0.4)
		reach = 1.7
		leaf.sync_to_physics = false
		leaf.collision_layer = 1
		leaf.collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(3.5, 3.3, 0.12)
		c.position.y = 1.65
		leaf.add_child(c)
		leaf.add_to_group("clear")
		add_child(leaf)
		if not g.seen:
			return
		var m := Make.new()
		m.color = Color("23282e")
		for y in [0.12, 1.5, 2.75]:
			m.box("metal", Vector3(0, y, 0), Vector3(3.4, 0.07, 0.05), 0.01)
		for i in 18:
			var x := -1.62 + i * 3.24 / 17.0
			m.tube("metal", Vector3(x, 0.05, 0), Vector3(x, 2.95 + 0.22 * cos(x * 0.95), 0), 0.017, 8)
			m.ball("gold", Vector3(x, 3.0 + 0.22 * cos(x * 0.95), 0), 0.035, 1.6, 8)
		m.color = BRASS
		m.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 2.1, 0)), 0.32, 0.025)
		leaf.add_child(m.node())
		var f := Make.new()
		f.color = Color("30363c")
		f.box("metal", Vector3(2.15, 0.6, 0.55), Vector3(0.16, 1.2, 0.14), 0.02)
		f.box("metal", Vector3(2.15, 1.25, 0.58), Vector3(0.26, 0.34, 0.12), 0.02)
		add_child(f.node())
		light = MeshInstance3D.new()
		light.mesh = BoxMesh.new()
		light.mesh.size = Vector3(0.16, 0.08, 0.02)
		light.position = Vector3(2.15, 1.32, 0.645)
		light.material_override = g.house.Lamp._glow(Color(1, 0.12, 0.1), 3.0)
		add_child(light)
		var l := OmniLight3D.new()
		l.name = "Shine"
		l.position = Vector3(2.15, 1.4, 0.9)
		l.light_color = Color(1, 0.2, 0.15)
		l.light_energy = 0.7
		l.omni_range = 2.6
		add_child(l)

	## One goes to the reader beside it, not to the bars.
	func want(verb := "use", _hidden := false) -> Dictionary:
		var w := {"what": what, "verb": verb, "at": global_transform * Vector3(2.15, 1.2, 0.58), "radius": 1.0}
		if near():
			w.press = "x"
		return w

	func hint() -> String:
		return "Key card"

	func use(_by) -> void:
		if done:
			return
		if not g.has_card:
			g.beep(global_position + Vector3(0, 1.3, 0), false)
			g.tell("The gate wants a key card.", "key")
			return
		done = true
		usable(false)
		set_physics_process(true)
		if light:
			light.material_override = g.house.Lamp._glow(Color(0.2, 1, 0.3), 3.0)
			get_node("Shine").light_color = Color(0.2, 1, 0.3)
		Yard.did("unlock")
		Yard.did("come back with it")
		g.beep(global_position + Vector3(0, 1.3, 0), true)
		g.noise(global_position, 5.0, "the gate rolls")

	func _physics_process(d: float) -> void:
		t = minf(1.0, t + d / 2.5)
		leaf.position.x = -3.3 * smoothstep(0.0, 1.0, t)
		if t >= 1.0:
			set_physics_process(false)


## The loose grille before a crawl hole. It really falls.
class Grille extends RigidBody3D:
	var g: Node3D
	var what := "loose grille"
	var reach := 1.25
	var done := false
	var out := Vector3.ZERO
	var place := Vector3.ZERO

	func set_up(game: Node3D, l: Dictionary, out_: Vector3) -> Node3D:
		g = game
		out = out_
		mass = 9.0
		freeze = true
		collision_layer = 8
		collision_mask = 9
		position = l.at + out * 0.2 + Vector3(0, 0.54, 0)
		rotation.y = atan2(-out.x, -out.z)
		place = l.at + out * 0.95 - Vector3(0, 0.15, 0)
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(l.wide + 0.1, 1.05, 0.06)
		add_child(c)
		if g.seen:
			var m := Make.new()
			m.color = Color("5c6670")
			for x in [-1, 1]:
				m.box("metal", Vector3(x * l.wide / 2, 0, 0), Vector3(0.08, 1.06, 0.06), 0.01)
				m.box("metal", Vector3(0, x * 0.5, 0), Vector3(l.wide, 0.08, 0.06), 0.01)
			for i in 7:
				m.box("metal", Transform3D(Basis(Vector3.RIGHT, 0.6), Vector3(0, -0.38 + i * 0.127, 0)), Vector3(l.wide - 0.06, 0.1, 0.012), 0.002)
			add_child(m.node())
		g.add_child(self)
		add_to_group("use")
		add_to_group("usable")
		Yard.thing(self, what, {"use": true, "size": Vector3(1.2, 1.0, 0.3)})
		return self

	func stand() -> Vector3:
		return place

	func hint() -> String:
		return "Pull it off"

	func use(_by) -> void:
		done = true
		remove_from_group("use")
		remove_from_group("usable")
		freeze = false
		collision_mask = 1
		collision_layer = 0
		linear_velocity = out * 1.6 + Vector3.UP * 1.4
		angular_velocity = out.cross(Vector3.UP) * -2.0
		Yard.did("hidden way")
		Yard.did("open")
		g.noise(position, 3.0, "a grille")


## A coin that is thrown to be heard.
class Coin extends RigidBody3D:
	var g: Node3D
	var rang := false
	var t := 0.0

	func _init(game: Node3D, at: Vector3, v: Vector3) -> void:
		g = game
		position = at
		linear_velocity = v
		mass = 0.2
		collision_layer = 0
		collision_mask = 9
		contact_monitor = true
		max_contacts_reported = 2
		continuous_cd = true
		angular_velocity = Vector3(9, 4, 2)
		var p := PhysicsMaterial.new()
		p.bounce = 0.45
		p.friction = 0.5
		physics_material_override = p
		var c := CollisionShape3D.new()
		c.shape = SphereShape3D.new()
		c.shape.radius = 0.06
		add_child(c)
		if g.seen:
			var m := Make.new()
			m.color = Color("ffd24a")
			m.turned("gold", Vector3(0, -0.01, 0), [[0.0, 0.0], [0.07, 0.0], [0.07, 0.02], [0.0, 0.02]], 16)
			add_child(m.node())
		body_entered.connect(_hit)

	func _hit(_b: Node) -> void:
		if not rang:
			rang = true
			g.coin_rang(global_position)

	func _physics_process(d: float) -> void:
		t += d
		if t > 12.0 or global_position.y < -20.0:
			queue_free()


## Small valuables lying about: loot, coins, dust bags, a first aid kit.
class Loot extends Gear:
	var kind := "loot"
	var t := 0.0
	var model: Node3D
	var tall := 0.3
	var id := ""

	func make() -> void:
		size = Vector3(0.4, 0.5, 0.4)
		reach = 1.15
		flags = {"use": true, "good": true}
		if g.seen and id:
			model = Lib.make(id, tall)
			add_child(model)

	func hint() -> String:
		return {"loot": "Pocket it", "coins": "Take the coins", "dust": "Take the sleeping dust", "aid": "First aid"}.get(kind, "Take")

	func use(_by) -> void:
		if done:
			return
		done = true
		usable(false)
		visible = false
		Yard.did("take")
		g.found(kind, global_position, self)


## A loose thing that can be pushed about: an office chair on castors, a crate, a bin, a ball.
class Loose extends RigidBody3D:
	var g: Node3D
	var kind := "chair"
	var was := Vector3.ZERO
	var fell := false

	func set_up(game: Node3D, at: Vector3, yaw: float, id: String, tall: float, kilos: float, grip: float) -> Node3D:
		g = game
		var e: Dictionary = Lib.find(id)[0]
		var s: Vector3 = Vector3(e.size[0], e.size[1], e.size[2]) * (tall / e.size[1])
		position = at + Vector3(0, 0.02, 0)
		rotation.y = yaw
		mass = kilos
		collision_layer = 8
		collision_mask = 13
		var p := PhysicsMaterial.new()
		p.friction = grip
		p.bounce = 0.1
		physics_material_override = p
		center_of_mass_mode = RigidBody3D.CENTER_OF_MASS_MODE_CUSTOM
		center_of_mass = Vector3(0, s.y * 0.3, 0)
		angular_damp = 1.5
		linear_damp = 0.4
		var c := CollisionShape3D.new()
		if kind == "ball":
			c.shape = SphereShape3D.new()
			c.shape.radius = s.y / 2
			center_of_mass = Vector3(0, s.y / 2, 0)
			p.bounce = 0.6
			angular_damp = 0.6
			linear_damp = 0.25
		else:
			c.shape = BoxShape3D.new()
			c.shape.size = Vector3(s.x * 0.86, s.y, s.z * 0.86)
		c.position.y = s.y / 2
		add_child(c)
		if g.seen:
			add_child(Lib.make(id, tall))
		g.add_child(self)
		return self


## A shutter that comes down before a door when the alarm goes.
class Shutter extends AnimatableBody3D:
	var t := 0.0
	var high := 2.5

	func set_up(g: Node3D, l: Dictionary, out: Vector3) -> Node3D:
		high = l.high + 0.1
		sync_to_physics = false
		collision_layer = 1
		collision_mask = 0
		position = l.at + out * 0.22 + Vector3(0, high, 0)
		rotation.y = atan2(-out.x, -out.z)
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(l.wide + 0.2, high, 0.08)
		c.position.y = high / 2
		add_child(c)
		if g.seen:
			var m := Make.new()
			m.color = Color("7d8790")
			for i in int(high / 0.16):
				m.box("metal", Vector3(0, 0.08 + i * 0.16, 0), Vector3(l.wide + 0.2, 0.145, 0.07), 0.03)
			add_child(m.node())
		g.add_child(self)
		return self

	func _physics_process(d: float) -> void:
		t = minf(1.0, t + d / 0.9)
		position.y -= high * d / 0.9 if t < 1.0 else 0.0
		if t >= 1.0:
			set_physics_process(false)
