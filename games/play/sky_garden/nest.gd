extends Node3D
## THE CAMP KITCHEN on the big island and THE GREAT BIRD beside it. Lay the fire, find the pot, berries in, light it, find the bowl while it
## cooks, stir, take it off in time, pour it out for the bird: then the bird carries you.

const Make := preload("res://kit/items_make.gd")
const Items := preload("res://kit/items.gd")
const Marks := preload("res://kit/marks.gd")
const Look := preload("res://kit/look.gd")
const FLAP := preload("res://play/sky_garden/flap.gdshader")
const UP := Vector3.UP
const NEED := 3  # berries

var wood := 2  # logs the fire needs

var g
var hearth: Hearth
var closets := []
var logs := []
var pot: Ware
var bowl: Ware
var table: Table
var bird: Bird
var fed := false


## A loose thing to carry.
class Ware extends RigidBody3D:
	var kind := ""
	var home := Vector3.ZERO
	var rest := false  # laid where it belongs
	var known := false

	func _init(kind_: String, size: Vector3, kilos: float, round_ := false) -> void:
		kind = kind_
		mass = kilos
		collision_layer = 8
		collision_mask = 1 | 8
		continuous_cd = false
		var s := CollisionShape3D.new()
		if round_:
			s.shape = CylinderShape3D.new()
			s.shape.radius = size.x / 2
			s.shape.height = size.y
		else:
			s.shape = BoxShape3D.new()
			s.shape.size = size
		s.position.y = size.y / 2
		add_child(s)
		add_to_group("carry")

	func picked(_by) -> void:
		if not known:
			known = true
			Yard.treat("found the " + kind)

	## Set down close to where it belongs, it is put right.
	func dropped(_by) -> void:
		var k_ = get_parent()
		for o in [k_.hearth, k_.table]:
			var p: Vector3 = o.global_position - global_position
			if Vector2(p.x, p.z).length() < 1.7 and o.take(_by, self):
				return

	func _physics_process(_d: float) -> void:
		if global_position.y < home.y - 14.0:  # fell off the island: it is found again where it was
			linear_velocity = Vector3.ZERO
			angular_velocity = Vector3.ZERO
			global_position = home + UP * 0.6


class Spot extends Node3D:  # something of the kitchen one uses
	var k  # the kitchen
	var reach := 1.8

	func solid(size: Vector3) -> void:
		var b := StaticBody3D.new()
		b.collision_layer = 1
		b.collision_mask = 0
		var s := CollisionShape3D.new()
		s.shape = BoxShape3D.new()
		s.shape.size = size
		s.position.y = size.y / 2
		b.add_child(s)
		add_child(b)


# ---- the hearth ---------------------------------------------------------------------------------------------------------------
class Hearth extends Spot:
	var laid := 0
	var has_pot := false
	var berries := false
	var lit := false
	var t := 0.0  # how far the stew is, seconds
	var stirred := false
	var ready_ := false
	var long_ := 9.0
	var keep := 9.0
	var flame: Node3D
	var soup: MeshInstance3D
	var steam := 0.0
	var spoon: Node3D

	func _ready() -> void:
		add_to_group("use")
		solid(Vector3(1.5, 0.35, 1.5))
		_tripod()
		long_ = lerpf(6.0, 10.0, Yard.hard)
		keep = lerpf(14.0, 5.0, Yard.hard)
		if Make.blind:
			return
		var m := Make.new()
		for i in 10:
			var a := TAU * i / 10
			m.color = Color("8f877d").darkened(0.12 * (i % 3))
			m.ball("stone", Vector3(sin(a) * 0.78, 0.12, cos(a) * 0.78), 0.24, 0.8, 9)
		m.color = Color("3b302a")
		m.turned("stone", Vector3.ZERO, [[0.7, 0], [0.7, 0.06], [0, 0.07]], 18)
		m.color = Color("4b515c")
		for i in 3:
			var a := TAU * i / 3 + 0.5
			m.tube("metal", Vector3(sin(a) * 0.95, 0, cos(a) * 0.95), Vector3(0, 1.95, 0), 0.04, 8)
		m.color = Color("2e323a")
		m.tube("metal", Vector3(0, 1.9, 0), Vector3(0, 1.12, 0), 0.02, 6)
		m.ring("metal", Vector3(0, 1.9, 0), 0.1, 0.03, 12)
		add_child(m.node())

	## Its legs and the pot are in the way: nobody stands in the fire place.
	func _tripod() -> void:
		var b := StaticBody3D.new()
		b.collision_layer = 1
		b.collision_mask = 0
		var s := CollisionShape3D.new()
		var c := ConvexPolygonShape3D.new()
		var all := PackedVector3Array()
		for i in 8:
			var a := TAU * i / 8.0
			all.append(Vector3(sin(a) * 0.62, 0.0, cos(a) * 0.62))
			all.append(Vector3(sin(a) * 0.04, 1.95, cos(a) * 0.04))
		c.points = all
		s.shape = c
		b.add_child(s)
		add_child(b)

	func pot_at() -> Vector3:
		return global_position + UP * 0.62

	func take(_by, thing) -> bool:
		if not thing is Ware:
			return false
		if thing.kind == "log" and laid < k.wood:
			thing.rest = true
			thing.remove_from_group("carry")
			thing.collision_layer = 0
			thing.freeze = true
			thing.global_transform = Transform3D(Basis(UP, global_rotation.y + (0.6 if laid else -0.9)) * Basis(Vector3.BACK, 0.12), global_position + Vector3(0, 0.12 + 0.13 * laid, 0))
			laid += 1
			Yard.did("prepare")
			Yard.treat("wood on the hearth")
			k.g.hud.say("Fire wood %d of %d" % [laid, k.wood])
			return true
		if thing.kind == "pot" and not has_pot and not k.fed:
			thing.remove_from_group("carry")
			thing.collision_layer = 0
			thing.freeze = true
			thing.global_transform = Transform3D(Basis(UP, global_rotation.y), pot_at())
			has_pot = true
			Yard.treat("the pot hangs")
			return true
		return false

	func use(by) -> bool:
		if has_pot and not berries and k.g.berries >= NEED:
			berries = true
			k.g.berries = 0
			k.g.hud.count("cherry", 0, NEED)
			Yard.did("come back with it")
			Yard.did("pour")
			Yard.gain(0.08, "sky berries in the pot")
			Marks.burst(k.g, pot_at() + UP * 0.4, "splash", 0.6, Color("d8406a"))
			_soup()
		elif laid >= k.wood and not lit:
			lit = true
			Yard.did("light")
			Yard.treat("the fire burns")
			if not Make.blind:
				flame = Marks.flame(self, 0.9)
				flame.position = Vector3(0, 0.15, 0)
				Look.lamp("fire", self, Vector3(0, 0.6, 0), {"power": 1.4, "reach": 7.0})
		elif berries and lit and not ready_ and t > 0.35 * long_ and not stirred:
			stirred = true
			Yard.did("stir")
			by.look.act("use", 0.6)
			Yard.treat("stirred")
			Marks.burst(k.g, pot_at() + UP * 0.45, "splash", 0.6, Color("d8406a"))
		elif laid < k.wood:
			k.g.hud.say("It needs fire wood")
		elif not has_pot:
			k.g.hud.say("There is no pot yet")
		elif not berries:
			k.g.hud.say("Sky berries: %d of %d" % [k.g.berries, NEED])
		return true

	func _soup() -> void:
		if Make.blind:
			return
		soup = Make.once("stew", func(m):
			m.color = Color("c93a62")
			m.turned("shiny", Vector3.ZERO, [[0.25, 0], [0.0, 0.02]], 18))
		k.pot.add_child(soup)
		soup.position.y = 0.3
		spoon = Make.once("ladle", func(m):
			m.color = Color("b98a52")
			m.tube("wood", Vector3(0.05, -0.05, 0), Vector3(0.26, 0.5, 0.05), 0.025, 6))
		k.pot.add_child(spoon)
		spoon.position.y = 0.3

	func _physics_process(d: float) -> void:
		if not (lit and berries) or not has_pot:
			return
		var was := t
		t += d * (0.4 if t > 0.55 * long_ and not stirred else 1.0)
		if was <= 0.35 * long_ and t > 0.35 * long_:
			k.g.hud.say("Stir the stew!")
		if t >= long_ and not ready_:
			ready_ = true
			k.pot.add_to_group("carry")
			k.pot.kind = "stew"
			k.g.hud.say("The stew is ready. Take it off!")
			Marks.burst(k.g, pot_at() + UP * 0.6, "stars", 1.0)
		if ready_ and t > long_ + keep:  # burnt: new water, once more
			t = 0.0
			ready_ = false
			stirred = false
			k.pot.remove_from_group("carry")
			k.pot.kind = "pot"
			k.g.hud.say("Burnt! It has to cook once more")
			Marks.burst(k.g, pot_at() + UP * 0.6, "smoke", 1.5)
		if ready_ and k.pot.freeze and k.g.hero.hands.holds == k.pot:
			has_pot = false
			ready_ = false
			Yard.did("cook")
			Yard.did("in time")

	func _process(d: float) -> void:
		if spoon and lit and berries and has_pot:
			spoon.rotation.y += d * (3.0 if stirred else 0.6)
		if lit and berries and has_pot:
			steam -= d
			if steam < 0.0:
				steam = 0.35
				Look.burst("smoke", pot_at() + UP * 0.7, {"size": 0.45, "color": Color(1, 1, 1) if not ready_ else Color(1.0, 0.75, 0.4)})


# ---- closed places -----------------------------------------------------------------------------------------------------------------
class Closet extends Spot:
	var doors := []
	var open_ := false
	var t := 0.0
	var holds: Ware
	var low := false

	func build(low_: bool) -> void:
		low = low_
		add_to_group("use")
		var size := Vector3(1.5, 0.95, 0.7) if low else Vector3(1.3, 1.9, 0.65)
		reach = 1.9
		solid(size - Vector3(0, 0, 0.1))
		if Make.blind:
			return
		var c := Color("7d5230") if low else Color("3f7a86")
		var m := Make.new()
		m.color = c
		m.box("wood", Vector3(0, size.y / 2, size.z / 2 - 0.04), Vector3(size.x, size.y, 0.07))
		for x in [-1, 1]:
			m.box("wood", Vector3(x * (size.x / 2 - 0.04), size.y / 2, 0), Vector3(0.08, size.y, size.z))
		for y in ([0.05, size.y - 0.05] if low else [0.05, 0.68, 1.27, size.y - 0.05]):
			m.color = c.lightened(0.12)
			m.box("wood", Vector3(0, y, 0), Vector3(size.x, 0.07, size.z))
		m.color = c.darkened(0.2)
		m.box("wood", Vector3(0, size.y + 0.04, 0), Vector3(size.x + 0.16, 0.09, size.z + 0.12))
		add_child(m.node())
		for x in [-1.0, 1.0]:
			var h := Node3D.new()
			h.position = Vector3(x * (size.x / 2 - 0.05), 0, -size.z / 2 + 0.02)
			add_child(h)
			var q := Make.new()
			var w := size.x / 2 - 0.06
			q.color = c.lightened(0.2)
			q.box("wood", Vector3(-x * w / 2, size.y / 2, 0), Vector3(w, size.y - 0.16, 0.05))
			q.color = c.lightened(0.05)
			q.box("wood", Vector3(-x * w / 2, size.y / 2, -0.02), Vector3(w - 0.2, size.y - 0.42, 0.05))
			q.color = Color("f2b526")
			q.ball("gold", Vector3(-x * (w - 0.09), size.y / 2, -0.06), 0.05, 1.0, 10)
			h.add_child(q.node())
			doors.append([h, x])

	func stand() -> Vector3:
		return global_transform * Vector3(0, 0, -1.0)

	func use(_by) -> bool:
		if open_:
			return false
		open_ = true
		remove_from_group("use")
		Yard.did("open drawer" if low else "open")
		if holds:
			holds.add_to_group("carry")
			holds.show()
			Yard.treat("found the " + holds.kind)
			Yard.did("find hidden")
			k.g.hud.say("Here is the %s!" % holds.kind)
		else:
			k.g.hud.say("Nothing in here")
		return true

	func _physics_process(d: float) -> void:
		if open_ and t < 1.0:
			t = minf(1.0, t + d * 2.4)
			for h in doors:
				h[0].rotation.y = h[1] * 2.0 * (1.0 - pow(1.0 - t, 2.0))


class Table extends Spot:  # the flat stone before the nest
	func _ready() -> void:
		add_to_group("use")
		reach = 1.9
		solid(Vector3(1.5, 0.5, 1.2))
		if Make.blind:
			return
		var m := Make.new()
		m.color = Color("b9ab98")
		m.box("stone", Vector3(0, 0.42, 0), Vector3(1.6, 0.18, 1.3), 0.06)
		m.color = Color("93877a")
		for x in [-0.5, 0.5]:
			m.box("stone", Vector3(x, 0.17, 0), Vector3(0.36, 0.36, 0.9), 0.08)
		add_child(m.node())

	func take(_by, thing) -> bool:
		if not thing is Ware:
			return false
		if thing.kind == "bowl" and not thing.rest:
			thing.rest = true
			thing.remove_from_group("carry")
			thing.freeze = true
			thing.collision_layer = 0
			thing.global_transform = Transform3D(Basis(UP, global_rotation.y), global_position + UP * 0.52)
			Yard.did("put down")
			Yard.treat("the bowl stands ready")
			return true
		if thing.kind == "stew":
			if not k.bowl.rest:
				k.g.hud.say("The bird needs a bowl")
				return false
			thing.kind = "empty pot"
			thing.remove_from_group("carry")
			thing.collision_layer = 8
			thing.freeze = true
			thing.global_transform = Transform3D(Basis(UP, global_rotation.y), global_position + global_basis * Vector3(1.15, 0.0, 0.1))
			k.serve()
			return true
		return false

	func use(_by) -> bool:
		if not k.fed:
			k.g.hud.say("The great bird is hungry" if k.bowl.rest else "The bird's table is empty")
		return true


# ---- the great bird ------------------------------------------------------------------------------------------------------------------------
class Bird extends Spot:
	var sits: Node3D
	var flies: Node3D
	var skins := []
	var t := 0.0
	var state := "hungry"  # hungry eats waits flies
	var s := 0.0  # metres of the flight
	var long_ := 1.0
	var way := Curve3D.new()
	var off := Vector2.ZERO
	var at_home := true
	var nest := Vector3.ZERO
	var land := Vector3.ZERO  # where it sits on the far rock
	var foot := Vector3.ZERO  # where the rider gets off
	var home_foot := Vector3.ZERO
	var rings := []
	var clouds := []
	var bank := 0.0
	var on := false

	func _ready() -> void:
		reach = 2.6
		add_to_group("use")
		if Make.blind:
			return
		sits = Lib.make("eagle/eagle_love_zaagidwin_8bf24f1c", 2.7)
		add_child(sits)
		flies = wings("eagle/eagle_562526b4", 7.5, skins)
		add_child(flies)
		flies.hide()

	## A bird with spread wings that beat. wide: span in metres.
	static func wings(id: String, wide: float, skins_: Array) -> Node3D:
		var n: Node3D = Lib.make(id, 0.0)
		var out := Node3D.new()
		out.add_child(n)
		var size := Lib.size(n)
		n.scale *= wide / size.x
		for m in n.find_children("*", "MeshInstance3D", true, false):
			for k_ in m.mesh.get_surface_count():
				var old: Material = m.get_active_material(k_)
				var x := ShaderMaterial.new()
				x.shader = FLAP
				if old is StandardMaterial3D:
					x.set_shader_parameter("tone", old.albedo_color)
					if old.albedo_texture:
						x.set_shader_parameter("tex", old.albedo_texture)
				x.set_shader_parameter("span", maxf(absf(m.get_aabb().position.x), absf(m.get_aabb().end.x)))
				m.set_surface_override_material(k_, x)
				skins_.append(x)
		return out

	func stand() -> Vector3:
		return home_foot if at_home else foot

	func use(by) -> bool:
		if state == "hungry":
			k.g.hud.say("It looks at the berries in your bag" if k.g.berries else "The great bird is hungry")
			return false
		if state != "waits":
			return false
		if not at_home and "B" not in k.g.seals:
			k.g.hud.say("It looks at the wind seal and waits for you")
			return true
		state = "flies"
		s = 0.0
		off = Vector2.ZERO
		on = true
		var a := (nest if at_home else land) + UP * 1.0
		var b := (land if at_home else nest) + UP * 1.0
		var d := b - a
		var flat := Vector3(d.x, 0, d.z).normalized()
		var side := flat.cross(UP)
		way.clear_points()
		way.bake_interval = 0.5
		way.add_point(a, Vector3.ZERO, UP * 5.0 + flat * 3.0)
		way.add_point(a + d * 0.33 + UP * 7.0 + side * 10.0, -flat * 10.0 - side * 4.0, flat * 10.0 + side * 2.0)
		way.add_point(a + d * 0.68 + UP * 5.0 - side * 9.0, -flat * 10.0 + side * 3.0, flat * 10.0 - side * 2.0)
		way.add_point(b + UP * 1.5, -flat * 7.0 + UP * 2.0, Vector3.ZERO)
		long_ = way.get_baked_length()
		by.stop(true)
		k.g.riding = self
		Yard.did("ride")
		if at_home:
			k.g.hud.say("Lean with the stick through the rings")
		_course(side)
		if sits:
			sits.hide()
			flies.show()
		return true

	func _course(side: Vector3) -> void:
		for r in rings:
			if is_instance_valid(r.node):
				r.node.queue_free()
		for c in clouds:
			Yard.forget(c.node)
			c.node.queue_free()
		rings = []
		clouds = []
		for i in 5:
			var x: float = long_ * (0.2 + 0.14 * i)
			var o := Vector2(k.g.r.randf_range(-3.6, 3.6), k.g.r.randf_range(-1.6, 1.8))
			var n := Node3D.new()
			k.g.add_child(n)
			n.global_transform = _pose(x, o)
			if not Make.blind:
				n.add_child(Make.once("skyring", func(m):
					m.color = Color("ffd23a")
					m.ring("glow", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3.ZERO), 1.7, 0.13, 30)))
			rings.append({"node": n, "x": x, "o": o, "got": false})
			if i < 2 + int(Yard.hard * 3.0):
				var x2: float = x + long_ * 0.07
				var o2 := Vector2(-o.x * 0.6, o.y * 0.3)
				var c := Node3D.new()
				k.g.add_child(c)
				c.global_transform = _pose(x2, o2)
				if not Make.blind:
					c.add_child(k.g.dark_puff(1.5))
				Yard.thing(c, "storm cloud", {"hurts": true, "size": Vector3(3, 3, 3)})
				clouds.append({"node": c, "x": x2, "o": o2, "hit": false})

	func _pose(x: float, o: Vector2) -> Transform3D:
		var p := way.sample_baked(clampf(x, 0.0, long_), true)
		var e := way.sample_baked(clampf(x + 0.8, 0.0, long_), true)
		var f := e - p
		if f.length() < 0.05:
			f = p - way.sample_baked(maxf(0.0, long_ - 1.0), true)
		f = Vector3(f.x, f.y * 0.7, f.z).normalized()
		var side := f.cross(UP).normalized()
		return Transform3D(Basis(side, side.cross(f), -f), p + side * o.x + UP * o.y)

	func _physics_process(d: float) -> void:
		t += d
		if state == "eats" and t > 1.8:
			state = "waits"
			k.g.hud.say("The great bird bends down. Climb on!")
			Marks.burst(k.g, global_position + UP * 3.0, "stars", 1.6)
		if state != "flies":
			return
		var h = k.g.hero
		var stick := Input.get_vector("left", "right", "forward", "back")
		var slow := minf(minf(1.0, 0.35 + s * 0.08), 0.35 + (long_ - s) * 0.08)
		s += 13.0 * slow * d
		off = off.lerp(off + Vector2(stick.x * 7.0, -stick.y * 4.5) * d, 1.0)
		var room := smoothstep(0.0, 10.0, s) * smoothstep(0.0, 10.0, long_ - s)
		off = Vector2(clampf(off.x, -4.8 * room, 4.8 * room), clampf(off.y, -2.4 * room, 2.6 * room))
		bank = lerpf(bank, -stick.x * 0.5, 1.0 - exp(-5.0 * d))
		var p := _pose(s, off)
		global_transform = Transform3D(p.basis * Basis(Vector3.BACK, bank), p.origin)
		h.global_position = p.origin + UP * 0.55
		h.velocity = Vector3.ZERO
		h.face = atan2(p.basis.z.x, p.basis.z.z)
		for r in rings:
			if not r.got and s >= r.x:
				r.got = true
				if off.distance_to(r.o) < 2.1:
					Yard.treat("a ring in the sky")
					Items.give("coin", 2)
					Marks.burst(k.g, r.node.global_position, "stars", 1.6, Color(1, 0.85, 0.3))
				r.node.hide()
		for c in clouds:
			if not c.hit and absf(s - c.x) < 1.6 and off.distance_to(c.o) < 2.3:
				c.hit = true
				Yard.hurt(0.5 / k.g.hearts, "flew into a storm cloud")
				Marks.burst(k.g, c.node.global_position, "sparks", 2.0, Color(1, 0.95, 0.5))
				Look.shake(0.3)
				if Yard.health <= 0.0:
					Yard.health = 0.5 / k.g.hearts
		if s >= long_ - 0.05:
			_down(h)

	func _down(h) -> void:
		at_home = not at_home
		state = "sleeps" if at_home and "B" in k.g.seals else "waits"
		if state == "sleeps":
			remove_from_group("use")
		on = false
		k.g.riding = null
		bank = 0.0
		global_position = nest if at_home else land
		var to := (home_foot if at_home else foot) - global_position
		global_basis = Basis(UP, atan2(-to.x, -to.z))
		h.stop(false)
		h.firm = home_foot if at_home else foot
		h.put(h.firm, atan2(-to.x, -to.z))
		if sits:
			sits.show()
			flies.hide()
		for r in rings:
			r.node.hide()
		for c in clouds:
			c.node.hide()

	## Whoever woke up at a camp stone finds it at its nest again.
	func home() -> void:
		if at_home or state == "flies":
			return
		at_home = true
		state = "sleeps" if "B" in k.g.seals else "waits"
		if state == "sleeps":
			remove_from_group("use")
		global_position = nest
		var to := home_foot - nest
		global_basis = Basis(UP, atan2(-to.x, -to.z))

	func _process(d: float) -> void:
		if flies == null:
			return
		if state == "flies":
			var beat := t * 7.5
			for x in skins:
				x.set_shader_parameter("beat", beat)
				x.set_shader_parameter("much", 0.42)
		else:
			sits.rotation.x = 0.08 * sin(t * 1.3) + (0.5 * absf(sin(t * 6.0)) if state == "eats" else 0.0) + (0.18 if state == "waits" else 0.12 if state == "sleeps" else 0.0)


# ---- all of it --------------------------------------------------------------------------------------------------------------------------------
## isle: the island. at, yaw: the hearth and which way the kitchen looks. bird_at: the nest.
func lay(g_, isle, at: Vector3, yaw: float, bird_at: Vector3, far_isle) -> void:
	g = g_
	var r: RandomNumberGenerator = g.r
	wood = 2
	var turn := Basis(UP, yaw)
	var put := func(off: Vector3) -> Vector3:
		return isle.on(at + turn * off - isle.at)
	hearth = Hearth.new()
	hearth.k = self
	add_child(hearth)
	hearth.global_position = at
	hearth.rotation.y = yaw
	isle.keep(at, 2.2)
	Yard.thing(hearth, "hearth", {"use": true, "size": Vector3(1.8, 1.9, 1.8)})
	# wood beside it
	var pile: Vector3 = put.call(Vector3(-2.9 * g.flip, 0, 0.3))
	isle.keep(pile, 1.4)
	for i in 4:
		var l := Ware.new("log", Vector3(1.0, 0.24, 0.24), 9.0)
		add_child(l)
		l.global_transform = Transform3D(Basis(UP, yaw + 0.12 * (i % 2)), pile + turn * Vector3(0, 0.02 + 0.25 * (i / 3), -0.3 + 0.3 * (i % 3)) + turn * Vector3(0, 0, 0.15 if i == 3 else 0.0))
		l.home = l.global_position
		if not Make.blind:
			l.add_child(Make.once("firelog", func(m):
				m.color = Color("7b5233")
				m.tube("wood", Vector3(-0.5, 0.12, 0), Vector3(0.5, 0.12, 0), 0.12, 10)
				m.color = Color("dcb27c")
				m.tube("wood", Vector3(-0.51, 0.12, 0), Vector3(0.51, 0.12, 0), 0.095, 10)))
		if i < 2:
			Yard.thing(l, "fire wood", {"use": true, "size": Vector3(1.0, 0.25, 0.25)})
		logs.append(l)
	# two closed places: the pot is in one, the bowl in the other
	pot = Ware.new("pot", Vector3(0.62, 0.42, 0.62), 5.0, true)
	bowl = Ware.new("bowl", Vector3(0.7, 0.22, 0.7), 2.0, true)
	if not Make.blind:
		pot.add_child(Make.once("cookpot", func(m):
			m.color = Color("4a4f5a")
			m.turned("metal", Vector3.ZERO, [[0.18, 0], [0.29, 0.08], [0.32, 0.22], [0.28, 0.38], [0.31, 0.41], [0.27, 0.41], [0.24, 0.3], [0.0, 0.05]], 22)
			m.color = Color("c98a3a")
			m.ring("metal", Vector3(0, 0.39, 0), 0.30, 0.025, 22)
			for x in [-1, 1]:
				m.tube("metal", Vector3(x * 0.31, 0.3, -0.07), Vector3(x * 0.4, 0.34, 0), 0.02, 6)
				m.tube("metal", Vector3(x * 0.31, 0.3, 0.07), Vector3(x * 0.4, 0.34, 0), 0.02, 6)))
		bowl.add_child(Make.once("birdbowl", func(m):
			m.color = Color("3f86c4")
			m.turned("clay", Vector3.ZERO, [[0.16, 0], [0.2, 0.04], [0.33, 0.18], [0.35, 0.22], [0.31, 0.21], [0.18, 0.08], [0.0, 0.07]], 24)
			m.color = Color("f4f0e6")
			m.ring("clay", Vector3(0, 0.15, 0), 0.315, 0.02, 24)))
	var first := r.randf() < 0.5
	for i in 2:
		var c := Closet.new()
		c.k = self
		add_child(c)
		c.global_position = put.call(Vector3((2.6 if i else 0.3) * g.flip, 0, 2.6 - 0.9 * i))
		c.rotation.y = yaw + (0.0 if i == 0 else 0.7 * g.flip)
		c.build(i == 1)
		isle.keep(c.global_position, 1.8)
		var w: Ware = pot if (i == 0) == first else bowl
		c.holds = w
		add_child(w)
		w.global_transform = Transform3D(c.global_basis, c.global_transform * Vector3(0, 0.72 if i == 0 else 0.1, 0))
		w.home = c.stand() + UP * 0.2
		w.remove_from_group("carry")
		w.freeze = true
		w.hide()
		Yard.thing(c, "cupboard" if i == 0 else "sideboard", {"use": true, "size": Vector3(1.3, 1.9, 0.7)})
		closets.append(c)
	Yard.thing(pot, "pot", {"use": true, "size": Vector3(0.7, 0.45, 0.7)})
	Yard.thing(bowl, "bowl", {"use": true, "size": Vector3(0.7, 0.25, 0.7)})
	# the nest and the flat stone before it
	bird = Bird.new()
	bird.k = self
	add_child(bird)
	var to := at - bird_at
	to = Vector3(to.x, 0, to.z).normalized()
	bird.nest = bird_at + UP * 0.35
	bird.global_position = bird.nest
	bird.rotation.y = atan2(-to.x, -to.z)
	isle.keep(bird_at, 3.4)
	bird.home_foot = isle.on(bird_at + to.rotated(UP, 0.7 * g.flip) * 2.6 - isle.at) + UP * 0.05
	var away: Vector3 = far_isle.at - isle.at
	away = Vector3(away.x, 0, away.z).normalized()
	bird.land = far_isle.on(away * 2.4) + UP * 0.05
	bird.foot = far_isle.on(-away * 1.2) + UP * 0.05
	far_isle.keep(bird.land, 2.6)
	far_isle.keep(bird.foot, 1.4)
	if not Make.blind:
		var m := Make.new()
		var q: RandomNumberGenerator = g.isles.q
		for i in 46:
			var a := q.randf() * TAU
			var l := q.randf_range(1.25, 1.75)
			var p := Vector3(sin(a) * l, q.randf_range(0.08, 0.42), cos(a) * l)
			var e := Vector3(cos(a), q.randf_range(-0.15, 0.15), -sin(a)) * q.randf_range(0.4, 0.8)
			m.color = Color("9a7142").lightened(q.randf() * 0.25).darkened(q.randf() * 0.25)
			m.tube("wood", p - e, p + e, q.randf_range(0.035, 0.07), 6)
		m.color = Color("d8bd7c")
		m.turned("cloth", Vector3.ZERO, [[1.45, 0.0], [1.3, 0.22], [0.0, 0.16]], 18)
		var n := m.node()
		add_child(n)
		n.global_position = bird_at
	table = Table.new()
	table.k = self
	add_child(table)
	table.global_position = isle.on(bird_at + to * 3.1 - isle.at)
	table.rotation.y = atan2(to.x, to.z)
	isle.keep(table.global_position, 1.6)
	Yard.thing(table, "stone table", {"use": true, "size": Vector3(1.6, 0.5, 1.3)})
	Yard.thing(bird, "great bird", {"good": true, "use": true, "size": Vector3(1.6, 2.7, 1.6)})


func serve() -> void:
	fed = true
	Yard.did("serve")
	Yard.did("helped")
	Yard.gain(0.12, "fed the great bird")
	bird.state = "eats"
	bird.t = 0.0
	table.remove_from_group("use")
	Marks.burst(g, table.global_position + UP * 0.8, "splash", 0.7, Color("d8406a"))
	if hearth.soup:
		hearth.soup.hide()
		hearth.spoon.hide()
		bowl.add_child(Make.once("bowlstew", func(m):
			m.color = Color("c93a62")
			m.turned("shiny", Vector3(0, 0.15, 0), [[0.27, 0], [0.0, 0.02]], 18)))


## What somebody who knows this kitchen would do next.
func want() -> Dictionary:
	var h = g.hero
	var held = h.hands.holds
	var kind: String = held.kind if held is Ware else ""
	if kind == "log":
		return _to("put the log on the hearth", "use", hearth, 1.2)
	if kind == "pot" and not hearth.has_pot:
		return _carry("the pot for the hearth", pot, hearth)
	if kind == "bowl" or kind == "stew" and not bowl.rest:
		return _carry("a bowl for the stone table", bowl, table)
	if kind == "stew":
		return _carry("the stew for the great bird", pot, table)
	if hearth.laid < wood:
		var best: Ware
		for l in logs:
			if not l.rest and (best == null or h.global_position.distance_to(l.global_position) < h.global_position.distance_to(best.global_position)):
				best = l
		return _to("fire wood", "pick up", best, 0.5, 10.0 * (wood - hearth.laid))
	if not hearth.has_pot and pot.kind == "pot":
		return _carry("the pot for the hearth", pot, hearth)
	if not hearth.berries:
		return _to("berries into the pot", "use", hearth, 1.2)
	if not hearth.lit:
		return _to("light the fire", "use", hearth, 1.2)
	if pot.kind == "stew" and (bowl.rest or hearth.has_pot and hearth.t > hearth.long_ + 0.6 * hearth.keep):
		return _carry("the stew for the great bird", pot, table)
	if not bowl.rest:  # while it cooks
		return _carry("a bowl for the stone table", bowl, table)
	if hearth.has_pot and hearth.t > 0.35 * hearth.long_ and not hearth.stirred:
		return _to("stir the stew", "use", hearth, 1.2)
	if not fed:
		return {"what": "wait for the stew", "verb": "wait", "at": hearth, "radius": 1.6}
	return {}


## Finding a thing, taking it and bringing it to its place is one way, and every part of it brings one nearer.
func _carry(what: String, ware: Ware, place: Node3D) -> Dictionary:
	var h = g.hero
	var goal: Vector3 = place.stand() if place.has_method("stand") else place.global_position
	var shut: Closet
	if h.hands.holds != ware and not ware.rest and not _place_of(ware).open_:
		shut = _place_of(ware)
		for o in closets:  # one looks into the nearest first
			if not o.open_ and h.global_position.distance_to(o.stand()) < h.global_position.distance_to(shut.stand()):
				shut = o
	var at: Node3D = place if h.hands.holds == ware else shut if shut else ware
	return g.on_isle(g.by.hub, {"what": what, "verb": "use" if at == place else "open" if shut else "pick up", "at": at, "radius": 1.2 if at == place else 0.5, "far": func() -> float:
		var p: Vector3 = h.global_position
		if h.hands.holds == ware:
			return maxf(0.0, p.distance_to(goal) - 1.2)
		var rest: float = ware.global_position.distance_to(goal) + 2.5
		if shut and not shut.open_:
			return maxf(0.0, p.distance_to(shut.stand()) - 0.8) + rest + 5.0 * closets.filter(func(o): return not o.open_).size()
		return maxf(0.0, p.distance_to(ware.global_position) - 0.5) + rest})


func ride() -> Dictionary:
	return _to("great bird", "climb on", bird, 1.0)


func _place_of(w: Ware) -> Closet:
	return closets[0] if closets[0].holds == w else closets[1]


func _to(what: String, verb: String, node: Node3D, radius: float, more := 0.0) -> Dictionary:
	var at: Vector3 = node.stand() if node.has_method("stand") else node.global_position
	var h = g.hero
	return g.on_isle(g.by.hub if g.hero.global_position.distance_to(g.by.b1.at) > 12.0 else g.by.b1, {"what": what, "verb": verb, "at": node, "radius": radius, "far": func() -> float: return maxf(0.0, h.global_position.distance_to(at) - radius) + more})
