extends RefCounted
## Crates to push, barrels and pots to break, bombs, things to carry, places they belong, stoves and benches that change them.
## Made through items.gd, where every setting is explained.

const Base := preload("res://kit/items_base.gd")
const Make := preload("res://kit/items_make.gd")
const Take := preload("res://kit/items_take.gd")
const Here := preload("res://kit/items_carry.gd")


## What a body holds in its hands (hero.gd: hero.hands.holds, else body.holds).
static func held(by) -> Node3D:
	if not is_instance_valid(by):
		return null
	var h = by.get("hands")
	var n = h.holds if h is Object and "holds" in h else by.get("holds")
	return n if is_instance_valid(n) else null


## Everything within reach of an explosion is hit once, less the farther away.
static func blast(from: Node3D, at: Vector3, radius: float, share: float, why := "blown up by the bomb") -> void:
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = SphereShape3D.new()
	q.shape.radius = radius
	q.transform.origin = at
	q.collision_mask = 0xFFFFFFFF
	q.collide_with_areas = true
	var met := {}
	for hit in from.get_world_3d().direct_space_state.intersect_shape(q, 64):
		var n: Node = hit.collider
		while n and not n.has_method("take_hit"):
			n = n.get_parent()
			if n == from.get_tree().root:
				n = null
		if n and n != from and not met.has(n):
			met[n] = true
	if is_instance_valid(Yard.me) and Yard.me.global_position.distance_to(at) < radius + 0.4:
		met[Yard.me] = true
	for n in met:
		var far: float = n.global_position.distance_to(at) if n is Node3D else 0.0
		Base.strike(n, share * clampf(1.25 - far / (radius + 0.5), 0.35, 1.0), at, why, 9.0)


# ---- crates to push ----------------------------------------------------------------------------------------------------
class Crate extends Base:
	var body: PhysicsBody3D
	var size := 1.0
	var fall := 0.0
	var slid := 0.0
	var glide := Vector3.ZERO
	var start_ := Vector3.ZERO
	var for_plate: Node3D
	var n_ := 0
	var hit := KinematicCollision3D.new()

	func make() -> void:
		verb = "push"
		size = how.get("size", 1.0)
		reach = size * 0.5 + 0.9
		for_plate = how.get("plate")
		start_ = global_position
		var n: Node3D = model(how.model, size) if how.has("model") else null
		if n == null:
			n = Make.once("crate%s%s" % [size, how.get("color", "")], func(m): build(m, size, Make.tint(how.get("color"), Color("a8713d")), how.get("look", "wood")))
		add_child(n)
		body = Part.new()
		body.whole = self
		body.sync_to_physics = false
		body.collision_layer = 1
		body.collision_mask = 1 | 2 | 4 | 8
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(size, size, size) * 0.98
		c.position.y = size / 2
		body.add_child(c)
		add_child(body)
		add_to_group("weight")
		set_meta("kilos", how.get("kilos", 120.0))

	static func build(m, s: float, c: Color, look: String) -> void:
		if look == "metal":
			m.color = c
			m.box("metal", Vector3(0, s / 2, 0), Vector3(s, s, s) * 0.94, 0.03 * s)
			m.color = c.darkened(0.35)
			for a in 4:
				var b := Basis(Vector3.UP, PI / 2 * a)
				m.cut("metal", Transform3D(b, b * Vector3(0, s / 2, -0.475 * s)), Make.arrow(0.24 * s), 0.05 * s, 0.01)
		else:
			m.color = c.darkened(0.18)
			m.box("wood", Vector3(0, s / 2, 0), Vector3(s, s, s) * 0.9, 0.01)
			for a in 4:
				var b := Basis(Vector3.UP, PI / 2 * a)
				for i in 4:
					m.color = c.lightened(0.05 * (i % 3)) if (i + a) % 2 else c.darkened(0.06)
					m.box("wood", Transform3D(b, b * Vector3((i - 1.5) * 0.2 * s, s / 2, -0.455 * s)), Vector3(0.19 * s, 0.82 * s, 0.03 * s), 0.008)
				m.color = c.darkened(0.12)
				m.box("wood", Transform3D(b * Basis(Vector3.BACK, 0.78), b * Vector3(0, s / 2, -0.475 * s)), Vector3(1.02 * s, 0.12 * s, 0.03 * s), 0.008)
			m.color = c.darkened(0.3)
			for y in [0.06, 0.94]:
				for a in 4:
					var b := Basis(Vector3.UP, PI / 2 * a)
					m.box("wood", Transform3D(b, b * Vector3(0, y * s, -0.45 * s)), Vector3(s, 0.12 * s, 0.1 * s), 0.015)
			for x in [-1, 1]:
				for z in [-1, 1]:
					m.box("wood", Vector3(x * 0.445 * s, s / 2, z * 0.445 * s), Vector3(0.11 * s, s, 0.11 * s), 0.015)
			m.color = c.lightened(0.04)
			for i in 4:
				m.box("wood", Vector3((i - 1.5) * 0.2 * s, 0.965 * s, 0), Vector3(0.19 * s, 0.04 * s, 0.86 * s), 0.008)
			m.color = Color("555b66")
			for x in [-1, 1]:
				for z in [-1, 1]:
					for y in [0.04, 0.96]:
						m.box("metal", Vector3(x * 0.45 * s, y * s, z * 0.45 * s), Vector3(0.13 * s, 0.1 * s, 0.13 * s), 0.015)

	func pushed(_by: Node, way: Vector3, speed: float) -> void:
		if done:
			return
		var l := global_basis.inverse() * way
		l = Vector3(signf(l.x), 0, 0) if absf(l.x) > absf(l.z) else Vector3(0, 0, signf(l.z))
		glide = (global_basis * l).normalized() * minf(speed, how.get("speed", 2.0))
		slid = 0.25
		busy = true
		set_physics_process(true)

	func _slide(d: float) -> void:  # it slides on for a moment, so that it does not stop between two steps of who pushes it
		if fall < 0.0 or body.test_move(body.global_transform.translated(Vector3(0, 0.04, 0)), glide * d * 1.5):
			glide = Vector3.ZERO
			return
		global_position += glide * d
		glide = glide.move_toward(Vector3.ZERO, 9.0 * d)
		if is_instance_valid(for_plate) and how.get("fits", true):  # it clicks into its place
			var off := for_plate.global_position - global_position
			if Vector2(off.x, off.z).length() < 0.2 and absf(off.y) < 0.5:
				global_position += Vector3(off.x, 0, off.z)
				Make.sparkle(get_parent(), position + Vector3(0, size, 0), Color(1, 0.9, 0.5))
				glide = Vector3.ZERO
				happen(Yard.me)
		if n_ % 14 == 0:
			Make.puff(get_parent(), position + Vector3(0, 0.05, 0), Color(0.7, 0.66, 0.58), 0.45)

	func take_hit(_share := 0.0, _from = null, _why := "", _push := 0.0) -> bool:
		return false

	func _physics_process(d: float) -> void:
		slid -= d
		n_ += 1
		if glide != Vector3.ZERO:
			_slide(d)
		if slid <= 0 and n_ % 6:
			return
		var step := -0.06 if fall == 0.0 else fall * d
		if fall != 0.0 or not body.test_move(body.global_transform.translated(Vector3(0, 0.03, 0)), Vector3(0, -0.09, 0)):
			fall -= 24.0 * d
			busy = true
			slid = 0.5
			step = fall * d
			if body.test_move(body.global_transform.translated(Vector3(0, 0.03, 0)), Vector3(0, step - 0.03, 0), hit):
				global_position.y += hit.get_travel().y + 0.03
				if fall < -3.0:
					Make.puff(get_parent(), position)
				fall = 0.0
			else:
				global_position.y += step
			if global_position.y < start_.y - 30.0:  # lost: back where it was
				back()
		elif slid <= 0.0:
			busy = false

	## Puts it back where it stood at first (a lever or a new try can call this).
	func back() -> void:
		global_position = start_
		fall = 0.0
		done = false

	func my_want() -> Dictionary:
		if not is_instance_valid(for_plate):
			return super()
		var p := global_position
		var to: Vector3 = for_plate.global_position - p
		var l := global_basis.inverse() * Vector3(to.x, 0, to.z)
		# along one side first, then along the other
		var w := Vector3(signf(l.x), 0, 0) if absf(l.x) > 0.25 and (absf(l.x) >= absf(l.z) or absf(l.z) <= 0.25) else Vector3(0, 0, signf(l.z))
		var way := (global_basis * w).normalized()
		var behind := p - way * (size * 0.5 + 0.55)
		return {"what": what, "verb": verb, "at": p + way * 0.3, "radius": 0.2, "far": func():
			var a: Vector3 = Yard.me.global_position - behind
			var past := maxf(0.0, a.dot(way))
			return 2.5 * Vector2(to.x, to.z).length() + minf(Vector2(a.x, a.z).length() + 0.8 * past, 6.0)}


## The solid part of a thing, passes blows and pushes on to the whole.
class Part extends AnimatableBody3D:
	var whole: Node

	func pushed(by: Node, way: Vector3, speed: float) -> void:
		if whole.has_method("pushed"):
			whole.pushed(by, way, speed)

	func take_hit(share := 0.0, from = null, why := "", push := 0.0) -> bool:
		return whole.take_hit(share, from, why, push) if whole.has_method("take_hit") else false


# ---- things that break ---------------------------------------------------------------------------------------------------
class Breakable extends Base:
	var hp := 1
	var body: Node3D
	var fig: Node3D
	var tall := 0.9

	func make() -> void:
		verb = "break"
		var kind: String = how.get("kind", "barrel")
		hp = how.get("hits", 1)
		tall = how.get("tall", {"barrel": 1.0, "pot": 0.7, "crate": 0.8, "vase": 0.9, "wall": 2.4}.get(kind, 0.9))
		var wide: float = tall * 0.72
		if kind == "wall":
			wide = how.get("wide", 1.8)
			fig = _wall(wide)
			add_child(fig)
		else:
			fig = looks(null if kind in ["pot", "vase", "crate"] else kind, tall, func(): return _own(kind))
		body = Part.new()
		body.whole = self
		body.sync_to_physics = false
		body.collision_layer = 1 | 8  # solid, and seen by swords and shots
		body.collision_mask = 0
		var c := CollisionShape3D.new()
		if kind in ["wall", "crate"]:
			c.shape = BoxShape3D.new()
			c.shape.size = Vector3(wide, tall, how.get("deep", 0.5) if kind == "wall" else wide)
		else:
			c.shape = CylinderShape3D.new()
			c.shape.radius = wide / 2
			c.shape.height = tall
		c.position.y = tall / 2
		body.add_child(c)
		add_child(body)
		reach = wide / 2 + 1.0
		if how.get("carry", kind in ["pot", "vase"]):
			add_to_group("carry")
		for i in how.get("holds", []):
			keeper.holds(i[0] if i is Array else i, self)

	func _own(kind: String) -> Node3D:
		var c := Make.tint(how.get("color"), {"barrel": Color("9a6636"), "crate": Color("c08a4e")}.get(kind, Color("b5653a")))
		if kind == "crate":
			return Make.once("box%s%s" % [tall, c], func(m): Crate.build(m, tall * 0.8, c, "wood"))
		return Make.once("%s%s%s" % [kind, tall, c], func(m):
			var t := tall
			m.color = c
			if kind == "barrel":
				for i in 12:
					m.color = c.lightened(0.05 * (i % 3))
					var a := TAU * i / 12
					var o := []
					for j in 7:
						o.append(Vector3(cos(a), 0, sin(a)) * t * (0.30 + 0.07 * sin(PI * j / 6)) + Vector3(0, t * j / 6, 0))
					for j in 6:
						m.box("wood", Transform3D(Basis.looking_at(o[j + 1] - o[j], Vector3(cos(a), 0, sin(a))), (o[j] + o[j + 1]) / 2), Vector3(t * 0.175, 0.05, o[j].distance_to(o[j + 1]) + 0.01), 0.01)
				m.color = Color("4d525c")
				for y in [0.12, 0.38, 0.62, 0.88]:
					m.ring("metal", Vector3(0, t * y, 0), t * (0.325 + 0.075 * sin(PI * y)), 0.018, 20)
				m.color = c.darkened(0.2)
				m.tube("wood", Vector3(0, 0.02, 0), Vector3(0, t * 0.96, 0), t * 0.3, 20)
			else:
				var k := 0.33 if kind == "pot" else 0.26
				m.turned("clay", Vector3.ZERO, [[0, 0], [t * k * 0.6, 0], [t * k, t * 0.32], [t * k * 1.02, t * 0.45], [t * k * 0.8, t * 0.68], [t * k * 0.5, t * 0.8], [t * k * 0.5, t * 0.88], [t * k * 0.72, t], [t * k * 0.6, t], [t * k * 0.42, t * 0.88], [0, t * 0.8]], 20)
				m.color = c.lightened(0.45)
				m.ring("clay", Vector3(0, t * 0.5, 0), t * k * 1.0, 0.014, 20)
				m.ring("clay", Vector3(0, t * 0.36, 0), t * k * 1.0, 0.014, 20))

	func _wall(w: float) -> Node3D:  # stones that do not hold together
		var m := Make.new()
		var c := Make.tint(how.get("color"), Color("8d877c"))
		var q: float = how.get("deep", 0.5)
		m.color = Color("16130f")
		m.box("stone", Vector3(0, tall / 2, 0), Vector3(w - 0.06, tall - 0.06, q * 0.7), 0.02)
		var rows := maxi(3, roundi(tall / 0.42))
		for y in rows:
			var n := maxi(2, roundi(w / 0.62))
			for x in n + y % 2:
				var a := maxf(-w / 2, -w / 2 + (x - 0.5 * (y % 2)) * w / n)
				var b := minf(w / 2, -w / 2 + (x + 1 - 0.5 * (y % 2)) * w / n)
				var k := (x * 7 + y * 5) % 6
				m.color = c.lightened(0.03 * k) if k % 2 else c.darkened(0.05 * k)
				m.box("stone", Transform3D(Basis(Vector3.BACK, 0.03 * (k - 2.5)), Vector3((a + b) / 2, (y + 0.5) * tall / rows, 0)), Vector3(b - a - 0.05, tall / rows - 0.05, q + 0.03 * (k % 3)), 0.06)
		m.color = Color("0e0c0a")  # the crack, on both faces
		for z in [-1, 1]:
			var p := Vector3(-0.1, tall * 0.93, z * (q / 2 + 0.035))
			for i in 9:
				var to := p + Vector3([0.22, -0.3, 0.16, 0.25, -0.34, 0.1, -0.12, 0.3, -0.1][i] * w / 1.8, -tall * 0.1, 0)
				m.tube("paint", p, to, 0.03 + 0.012 * (i % 3), 5)
				if i in [2, 4, 6]:
					m.tube("paint", to, to + Vector3(0.42 * w / 1.8 * (1 if i % 4 else -1), 0.16, 0), 0.02, 5)
				p = to
		return m.node()

	func hint() -> String:
		return "Break"

	func take_hit(_share := 0.0, from = null, why := "", _push := 0.0) -> bool:
		if done:
			return false
		var only: String = how.get("only", "bomb" if how.get("kind", "") == "wall" else "")
		if only and only not in why:
			Make.puff(self, Vector3(0, tall * 0.6, -0.3), Color(0.7, 0.68, 0.62), 0.4)
			return false
		hp -= 1
		if hp > 0:
			var t := move()
			for i in 3:
				t.tween_property(fig, "rotation:z", 0.09 * (1 if i % 2 else -1), 0.05)
			t.tween_property(fig, "rotation:z", 0.0, 0.05)
			return true
		break_(Yard.me)
		return true

	func break_(by: Node = null) -> void:
		if done:
			return
		var c := Make.tint(how.get("color"), {"pot": Color("b5653a"), "vase": Color("b5653a"), "wall": Color("8d877c")}.get(how.get("kind", "barrel"), Color("9a6636")))
		Make.bits(get_parent(), position + Vector3(0, tall / 2, 0), c, 1.0 if tall < 1.5 else 2.2)
		Make.puff(get_parent(), position + Vector3(0, tall * 0.35, 0), Color(0.78, 0.74, 0.66), 1.0 if tall < 1.5 else 1.8)
		var items = load("res://kit/items.gd")
		for i in how.get("holds", []):
			items.spill(get_parent(), position + Vector3(0, 0.3, 0), i[0] if i is Array else i, i[1] if i is Array else 1)
		remove_from_group("carry")
		Yard.forget(self)
		happen(by)
		queue_free()

	var in_air := false

	func picked(_by) -> void:
		_solid(false)

	func thrown(_by, _v) -> void:
		in_air = true

	func dropped(by) -> void:
		_solid(true)
		if in_air:
			break_(by)

	func _solid(on: bool) -> void:
		body.collision_layer = 1 if on else 0


# ---- things to carry -------------------------------------------------------------------------------------------------------
class Thing extends Base:
	var kind := ""
	var state := ""
	var fig: Node3D
	var body: Node3D
	var by: Node3D
	var lies := true
	var v := Vector3.ZERO
	var fuse := -1.0
	var spot: Node  # the place or stove it stands on
	var flame: Node3D
	var ticks := 0
	var start_ := Vector3.ZERO
	var threw: Node3D  # who threw it: it does not bounce off that one

	func make() -> void:
		verb = "take"
		kind = what
		reach = 1.5
		start_ = global_position
		add_to_group("carry")
		add_to_group("loose")
		if how.get("heavy", false):
			set_meta("heavy", true)
			add_to_group("weight")
			set_meta("kilos", 60.0)
		body = Part.new()
		body.whole = self
		body.sync_to_physics = false
		body.collision_mask = 0
		body.collision_layer = layer()
		add_child(body)
		become(how.get("state", ""))
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = how.get("box", Vector3(0.4, how.get("tall", 0.45), 0.4))
		c.position.y = c.shape.size.y / 2
		body.add_child(c)

	func layer() -> int:  # small things are not in the way
		return 8 if how.get("box", Vector3.ZERO).x >= 0.6 else 16

	func far() -> float:
		return 30.0

	## Raw to fried, broken, lit, wet: another state is another name and another look.
	func become(to: String) -> void:
		var was := what
		state = to
		what = (to + " " + kind) if to else kind
		if how.get("only_state", false):
			what = to
		for t in Yard.things:
			if t.node == self:
				t.kind = what
		if fig:
			fig.queue_free()
		var w = how.get("looks", {}).get(to, how.get("model"))
		if kind == "bomb":
			fig = Make.once("bomb", func(m): Take.bomb(m, Color("2b2d38")))
		else:
			fig = Take.figure(what if w == null else kind, how.get("color"), how.get("tall", 0.45), w)
		add_child(fig)
		var c = {"burnt": Color("2a211c"), "wet": Color("7fa3c4"), "raw": null}.get(to)
		if c and not how.get("looks", {}).has(to) and not Make.blind:
			var o := StandardMaterial3D.new()
			o.albedo_color = Color(c, 0.62)
			o.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			for q in fig.find_children("*", "GeometryInstance3D", true, false) + ([fig] if fig is GeometryInstance3D else []):
				q.material_overlay = o
		if flame:
			flame.queue_free()
			flame = null
		if to == "lit":
			flame = Make.fire(self, Vector3(0, how.get("tall", 0.6), 0), 0.55)
		if was != what:
			keeper.holds(what, self)
			changed.emit(true)
			if fig and lies and was != "thing" and ticks > 0:
				Make.sparkle(self, Vector3(0, 0.3, 0))

	func use(b: Node = null) -> bool:
		pick(b)
		return true

	func hint() -> String:
		return "Pick up the " + what

	# a body that has no hands of its own calls these three
	func pick(b: Node3D) -> void:
		by = b
		if "holds" in b:
			b.holds = self
		picked(b)
		var h: Vector3 = b.hold_at if "hold_at" in b else Vector3(0, Yard.tall * 0.55, -0.55)
		reparent(b)
		var t := move()
		t.tween_property(self, "transform", Transform3D(Basis.IDENTITY, h), 0.15)

	func drop() -> void:
		throw(0.0)

	func throw(speed := 7.0) -> void:
		var b := by
		var at := global_position
		var way := -b.global_basis.z
		reparent(Yard.game)
		if "holds" in b:
			b.holds = null
		rotation = Vector3(0, b.global_rotation.y, 0)
		global_position = at + way * 0.2
		v = way * speed + Vector3(0, 0.45 * speed, 0) + (b.velocity * 0.3 if "velocity" in b else Vector3.ZERO)
		threw = b
		by = null
		lies = false
		busy = true
		set_physics_process(true)

	func picked(b: Node) -> void:
		by = b
		lies = false
		busy = true
		body.collision_layer = 0
		if spot and is_instance_valid(spot):
			spot.lost(self)
		spot = null
		if kind == "bomb" and fuse < 0:
			light()
		if not done:
			happen(b)

	func dropped(_b = null) -> void:  # by hero.gd: it lies where it was put
		by = null
		lies = true
		body.collision_layer = layer()
		if kind != "bomb":
			_settle()

	func thrown(_b, _v) -> void:  # hero.gd flies it and calls dropped when it lands
		by = null

	func light() -> void:
		fuse = how.get("fuse", 3.0)
		busy = true
		set_physics_process(true)
		if not Make.blind:
			Make.burst(self, Vector3(0.13, 0.66, 0), {"once": false, "color": Color(1, 0.8, 0.3), "n": 14, "speed": 1.6, "life": 0.3, "size": 0.08, "spread": 60.0})

	func take_hit(_share := 0.0, _from = null, why := "", _push := 0.0) -> bool:
		if kind == "bomb" and "blown" in why and fuse > 0.25 or kind == "bomb" and fuse < 0 and "blown" in why:
			fuse = 0.2
			busy = true
		return false

	## Is there a place near that waits for it?
	func _settle() -> void:
		for p in get_tree().get_nodes_in_group("takes_things"):
			if p.global_position.distance_to(global_position) < p.how.get("catch", 0.75) + 0.2 and p.take(null, self):
				return
		busy = fuse >= 0

	func _physics_process(d: float) -> void:
		ticks += 1
		if fuse >= 0.0:
			fuse -= d
			if not Make.blind and fig:
				var on := fposmod(fuse, 0.12 + 0.1 * maxf(fuse, 0.0)) < 0.07
				fig.scale = Vector3.ONE * (1.12 if on else 1.0)
				fig.material_overlay = _red() if on else null
			if fuse < 0.0:
				_boom()
				return
		if lies or by:
			return
		if "hands" in Yard.me:
			return
		v.y -= 22.0 * d  # flies by itself
		var a := global_position + Vector3(0, 0.12, 0)
		var q := PhysicsRayQueryParameters3D.create(a, a + v * d + v.normalized() * 0.1, 13)
		q.exclude = [body.get_rid()] + ([threw.get_rid()] if threw is CollisionObject3D and is_instance_valid(threw) else [])
		var hit := get_world_3d().direct_space_state.intersect_ray(q)
		if hit.is_empty():
			global_position += v * d
			if global_position.y < start_.y - 40.0:
				back()
		elif hit.normal.y > 0.6:
			global_position = hit.position
			if v.y < -5.0 and kind != "bomb":
				v = Vector3(v.x * 0.4, -0.3 * v.y, v.z * 0.4)
				global_position.y += 0.02
			else:
				lies = true
				body.collision_layer = layer()
				Make.puff(get_parent(), position, Color(0.8, 0.77, 0.7), 0.35)
				_settle()
		else:
			v = v.bounce(hit.normal) * 0.35

	func back() -> void:
		global_position = start_
		lies = true
		body.collision_layer = layer()

	static func _red() -> Material:
		if not Make.stuffs.has("red over"):
			var o := StandardMaterial3D.new()
			o.albedo_color = Color(1, 0.15, 0.05, 0.7)
			o.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			Make.stuffs["red over"] = o
		return Make.stuffs["red over"]

	func _boom() -> void:
		var at := global_position + Vector3(0, 0.3, 0)
		if by and "hands" in by and by.hands and by.hands.holds == self:
			by.hands.holds = null
		if by and "holds" in by:
			by.holds = null
		var radius: float = how.get("radius", 2.6)
		var home: Node = Yard.game if is_instance_valid(Yard.game) else get_parent()
		Here.blast(self, at, radius, how.get("power", 0.4))
		var p := at
		Make.burst(home, p, {"color": Color(1, 0.6, 0.15), "end": Color(0.8, 0.1, 0.0), "n": 40, "speed": 7.0, "spread": 180.0, "size": 1.1, "life": 0.45, "fall": 0.0})
		Make.burst(home, p, {"color": Color(0.35, 0.33, 0.32, 0.8), "n": 22, "speed": 3.4, "spread": 180.0, "size": 1.5, "life": 1.1, "fall": -1.2, "glow": false, "grow": [[0, 0.3], [0.3, 1], [1, 1.4]]})
		Make.flash(home, p, Color(1, 0.6, 0.2), 4.0)
		var again: float = how.get("again", 0.0)
		if again > 0.0:
			var it := how
			var keep := start_
			var par: Node = home
			var t := keeper.create_tween().set_process_mode(Tween.TWEEN_PROCESS_PHYSICS)
			t.tween_interval(again)
			t.tween_callback(func(): load("res://kit/items.gd").bomb(par, keep, it))
		Yard.forget(self)
		changed.emit(false)
		queue_free()

	func want(deep := 0) -> Dictionary:
		if spot and is_instance_valid(spot) and spot.done:
			return {}
		done = false
		return super(deep)


# ---- the place a thing belongs -----------------------------------------------------------------------------------------------
class Place extends Base:
	var takes := ""
	var has: Node3D
	var ghost: Node3D
	var plate: MeshInstance3D
	var high := 0.0

	func make() -> void:
		takes = how.get("takes", "battery")
		verb = "put"
		reach = 1.7
		add_to_group("takes_things")
		usable()
		var look: String = how.get("look", "pedestal")
		high = {"pedestal": 0.75, "socket": 0.55, "floor": 0.06, "shelf": 0.0}.get(look, 0.0)
		var m := Make.new()
		var c := Make.tint(how.get("color"), Color("8c8a90"))
		m.color = c
		match look:
			"pedestal":
				m.turned("stone", Vector3.ZERO, [[0, 0], [0.42, 0], [0.42, 0.12], [0.3, 0.18], [0.24, 0.3], [0.24, 0.55], [0.34, 0.64], [0.38, 0.66], [0.38, 0.75], [0, 0.75]], 8, true)
				solid(self, [[Vector3(0, 0.375, 0), 0.36, 0.75]])
			"socket":
				m.color = Color("5a626e")
				m.box("metal", Vector3(0, 0.27, 0), Vector3(0.8, 0.54, 0.6), 0.05)
				m.color = Make.COLORS.yellow
				for x in [-0.3, 0.3]:
					m.box("paint", Vector3(x, 0.27, -0.302), Vector3(0.05, 0.4, 0.01), 0.002)
				m.color = Color("20242a")
				m.turned("metal", Vector3(0, 0.53, 0), [[0.24, 0], [0.24, 0.03], [0.17, 0.03], [0.17, 0.005], [0, 0.005]], 18)
				solid(self, [[Vector3(0, 0.27, 0), Vector3(0.8, 0.54, 0.6)]])
			"floor":
				m.box("stone", Vector3(0, 0.02, 0), Vector3(0.95, 0.06, 0.95), 0.02)
		if look != "shelf":
			add_child(m.node())
		if not Make.blind:
			plate = Make.once("place ring", func(q): q.color = Color.WHITE; q.ring("glow", Vector3.ZERO, 0.3, 0.02, 28))
			plate.position.y = high + 0.02
			add_child(plate)
			_glow(false)
			ghost = Take.figure(takes, how.get("thing_color"), how.get("tall", 0.45), how.get("ghost"))
			ghost.position.y = high
			add_child(ghost)
			var g := StandardMaterial3D.new()
			g.albedo_color = Color(0.75, 0.9, 1.0, 0.24)
			g.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			g.emission_enabled = true
			g.emission = Color(0.4, 0.7, 1.0)
			g.emission_energy_multiplier = 0.3
			for q in ghost.find_children("*", "GeometryInstance3D", true, false) + ([ghost] if ghost is GeometryInstance3D else []):
				q.material_override = g
				q.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF

	func _glow(on: bool) -> void:
		if plate:
			var m := StandardMaterial3D.new()
			m.albedo_color = Color("52ff6a") if on else Color("ffb52e")
			m.emission_enabled = true
			m.emission = m.albedo_color
			m.emission_energy_multiplier = 1.6
			plate.material_override = m

	func fits(t: Node) -> bool:
		if t == null or not "kind" in t:
			return false
		return t.what == takes or t.kind == takes and not how.get("exact", false)

	func hint() -> String:
		return "Put the %s here" % takes if fits(Here.held(Yard.me)) else "Something belongs here: " + takes

	func use(by: Node = null) -> bool:
		var t := Here.held(by)
		if t and take(by, t):
			return true
		say("The %s belongs here" % takes, takes)
		return false

	func take(by: Node, t: Node) -> bool:
		if has or not fits(t):
			return false
		has = t
		if by and "holds" in by:
			by.holds = null
		if by and "hands" in by and by.hands and by.hands.get("holds") == t:
			by.hands.holds = null
		t.by = null
		t.spot = self
		t.lies = true
		t.busy = false
		if how.get("fixed", true):
			t.remove_from_group("carry")
		t.reparent(self)
		var w := move()
		w.tween_property(t, "transform", Transform3D(Basis.IDENTITY, Vector3(0, high + 0.35, 0)), 0.2)
		w.tween_property(t, "transform", Transform3D(Basis.IDENTITY, Vector3(0, high + how.get("sink", 0.0), 0)), 0.12).set_ease(Tween.EASE_IN).set_trans(Tween.TRANS_QUAD)
		w.tween_callback(_in.bind(by))
		busy = true
		return true

	func _in(by: Node) -> void:
		busy = false
		if ghost:
			ghost.visible = false
		_glow(true)
		Make.sparkle(self, Vector3(0, high + 0.3, 0), Color(0.6, 1, 0.6), 1.2)
		if how.get("fixed", true):
			not_usable()
			remove_from_group("takes_things")
		say(how.get("says", "It fits"), takes)
		happen(by)
		changed.emit(true)

	func lost(_t: Node) -> void:  # taken away again
		has = null
		done = false
		_glow(false)
		if ghost:
			ghost.visible = true
		changed.emit(false)

	func my_want() -> Dictionary:
		var t := Here.held(Yard.me)
		if t and fits(t):
			var w := super()
			w.what = "%s with the %s" % [what, takes]
			return w
		var got := Here.find(self, takes)
		return got if got else super()


## How to come by a thing of this name: the thing itself, or what makes or holds it.
static func find(near_: Node3D, name_: String) -> Dictionary:
	var best: Node
	var least := 1e9
	for i in Base.keeper.from.get(name_, []):
		if not is_instance_valid(i):
			continue
		var loose: bool = i is Thing
		if loose and (i.what != name_ and i.kind != name_ or i.spot and is_instance_valid(i.spot) and i.spot.done and i.spot != near_ and not i.is_in_group("carry")):
			continue
		if not loose and i.done and not i is Station:
			continue
		var d: float = i.global_position.distance_to(Yard.me.global_position) + (0.0 if loose else 1000.0)
		if d < least:
			least = d
			best = i
	return best.want() if best else {}


# ---- stoves, benches, cauldrons: what lies on them turns into something else ---------------------------------------------------
class Station extends Base:
	var list := []  # recipes: {"in": [names], "out": name, "secs": 3.0}
	var on := []  # things lying on it
	var left := 0.0
	var now := {}
	var high := 0.9
	var ring: Node3D
	var steam: Node3D
	var burn := 0.0

	func make() -> void:
		verb = "use"
		reach = 1.8
		list = how.get("makes", [])
		add_to_group("takes_things")
		usable()
		var n: Node3D = looks(how.get("model", {"stove": "stove", "bench": "table", "anvil": "anvil", "cauldron": "cooking pot"}.get(how.get("kind", "stove"))), how.get("tall", 0.9))
		high = how.get("high", how.get("tall", 0.9))
		solid(self, [[Vector3(0, high / 2, 0), Vector3(how.get("wide", 1.0), high, how.get("deep", 0.8))]])
		for q in list:
			keeper.holds(q.out, self)
		if not Make.blind:
			ring = Node3D.new()
			ring.position.y = high + 0.95
			add_child(ring)
			ring.visible = false
			for i in 12:
				var b := Make.once("dot", func(m): m.color = Color.WHITE; m.ball("glow", Vector3.ZERO, 0.035, 1.0, 8))
				b.position = Vector3(0, 0.2, 0).rotated(Vector3.BACK, -TAU * i / 12)
				ring.add_child(b)
		if n == null:
			return

	func fits(t: Node) -> Dictionary:  # the recipe that what lies here together with t is part of
		if t == null or not "kind" in t:
			return {}
		for q in list:
			var need: Array = q["in"].duplicate()
			var ok := true
			for i in on + [t]:
				if i.what in need:
					need.erase(i.what)
				elif i.kind in need:
					need.erase(i.kind)
				else:
					ok = false
			if ok:
				return q.merged({"open": need}, true)
		return {}

	func hint() -> String:
		var t := Here.held(Yard.me)
		if t and fits(t):
			return "Put the %s on it" % t.what
		return "Takes " + " and ".join(list[0]["in"]) if list and left <= 0.0 else what.capitalize()

	func use(by: Node = null) -> bool:
		var t := Here.held(by)
		if t:
			if take(by, t):
				return true
			say("That does not go here")
			return false
		say(how.get("says", "It takes: " + ", ".join(list.map(func(q): return " and ".join(q["in"])))))
		return false

	func take(by: Node, t: Node) -> bool:
		if left > 0.0:
			return false
		var q := fits(t)
		if q.is_empty():
			return false
		if by and "holds" in by:
			by.holds = null
		if by and "hands" in by and by.hands and by.hands.get("holds") == t:
			by.hands.holds = null
		t.by = null
		t.spot = self
		t.lies = true
		t.busy = false
		t.reparent(self)
		var x: float = 0.34 * (on.size() - 0.5 * (q["in"].size() - 1))
		on.append(t)
		var w := move()
		w.tween_property(t, "transform", Transform3D(Basis.IDENTITY, Vector3(x, high + 0.02, 0)), 0.22)
		burn = 0.0
		if q.open.is_empty():
			now = q
			left = q.get("secs", 3.0)
			busy = true
			set_physics_process(true)
			for i in on:
				i.remove_from_group("carry")
			if ring:
				ring.visible = true
				steam = Make.burst(self, Vector3(0, high + 0.25, 0), {"once": false, "color": Color(1, 1, 1, 0.45), "n": 12, "speed": 0.9, "life": 1.2, "size": 0.4, "spread": 14.0, "fall": -0.6, "glow": false, "grow": [[0, 0.3], [1, 1.3]]})
		return true

	func _physics_process(d: float) -> void:
		if left > 0.0:
			left -= d
			if ring:
				var cam := get_viewport().get_camera_3d()
				if cam:
					ring.look_at(cam.global_position)
				for i in 12:
					ring.get_child(i).visible = i < 12 * (1.0 - left / now.get("secs", 3.0))
			if left <= 0.0:
				_ready_()
		elif burn > 0.0:
			burn -= d
			if burn <= 0.0 and on:
				on[0].become("burnt")
				say("It is burnt", "fire")
				busy = false
		else:
			busy = false

	func _ready_() -> void:
		if ring:
			ring.visible = false
			if steam:
				steam.queue_free()
		var t: Node3D = on[0]
		for i in on.slice(1):
			Yard.forget(i)
			i.queue_free()
		on = [t]
		t.position = Vector3(0, high + 0.02, 0)
		t.how = t.how.duplicate()
		if now.has("model"):
			t.how.looks = t.how.get("looks", {}).merged({now.out: now.model}, true)
		if t.kind in now.out:  # the same thing in another state
			t.become(now.out.replace(t.kind, "").strip_edges())
		else:
			t.kind = now.out
			t.how.erase("model") if not now.has("model") else null
			t.how.merge({"model": now.get("model")}, true) if now.has("model") else null
			t.become("")
		t.add_to_group("carry")
		t.done = false
		Make.sparkle(self, Vector3(0, high + 0.4, 0), Color(1, 0.9, 0.4), 1.3)
		say(now.out.capitalize() + " is ready", now.out)
		happen(null)
		changed.emit(true)
		burn = now.get("burns", 0.0)
		busy = burn > 0.0

	func lost(t: Node) -> void:
		on.erase(t)
		burn = 0.0

	func my_want() -> Dictionary:
		if left > 0.0:
			return {"what": what + " at work", "verb": "wait", "at": self, "radius": 2.0, "far": func(): return maxf(0.0, left) + maxf(0.0, Yard.me.global_position.distance_to(global_position) - 2.0)}
		var t := Here.held(Yard.me)
		if t and fits(t):
			var w := super()
			w.what = "%s with the %s" % [what, t.what]
			return w
		for q in list:
			var need: Array = q["in"].duplicate()
			for i in on:
				need.erase(i.what)
				need.erase(i.kind)
			if need.size() < q["in"].size() or on.is_empty():
				for k in need:
					var got := Here.find(self, k)
					if got:
						return got
		return super()
