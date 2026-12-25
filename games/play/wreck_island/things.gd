extends RefCounted
## WHAT LIES, GROWS AND BURNS ON THE ISLAND. Everything one can use answers hint() (what the use button would do) and use(by).

const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const M := preload("res://play/wreck_island/make.gd")


# ---- what one picks up ---------------------------------------------------------------------------------------------------------
class Pick extends Node3D:
	const LOOKS := {"wood": ["nature/dry_branches_medium_01_a", 0.0], "stone": ["resource_bits/stone_chunks_small", 0.24], "coconut": ["ultimatefood/coconut", 0.24], "berries": ["ultimatenature/bushberries_1", 0.95], "raw": ["", 0.0], "tar": ["", 0.0], "fibre": ["", 0.0], "bundle": ["", 0.0], "rope": ["fantasy_props_megakit/rope_1", 0.0]}
	const SAYS := {"wood": "Pick up the branch", "stone": "Pick up the stones", "coconut": "Take the coconut", "berries": "Pick the berries", "fibre": "Cut the reeds", "raw": "Take the raw meat", "tar": "Scoop up tar", "bundle": "Take back your things", "rope": "Take the rope"}
	var g: Node3D
	var kind := "wood"
	var n := 1
	var goods := {}
	var regrow := 0.0
	var gone := 0.0
	var reach := 1.7
	var _ripe: Node3D

	func _init(game: Node3D, what: String, many := 1) -> void:
		g = game
		kind = what
		n = many

	func hint() -> String:
		return SAYS[kind]

	func _ready() -> void:
		add_to_group("use")
		set_physics_process(false)
		Yard.thing(self, kind, {"good": true, "use": true, "size": Vector3(0.6, 0.5, 0.6)})
		if M.seen:
			_dress()

	func _dress() -> void:
		match kind:
			"wood":
				for i in 3:
					M.part(self, M.pole(0.95 - 0.12 * i, 0.045, 6, 0.7), M.paint(g, "bark brown", Color(1.0, 0.86, 0.72), Vector3(1, 2, 1)), Vector3(0.05 * i - 0.05, 0.06 + 0.05 * (i % 2), 0.1 * i - 0.1), Vector3(0, 0.5 * i - 0.4, PI / 2 + 0.06 * i))
				M.part(self, M.pole(0.35, 0.025, 5, 0.6), M.paint(g, "bark brown", Color(1.0, 0.86, 0.72), Vector3(1, 2, 1)), Vector3(0.2, 0.17, 0.05), Vector3(0.5, 0, 0.7))
			"fibre":
				var q := Lib.make("stylized_nature_megakit/grass_common_tall", 1.45)
				add_child(q)
				for i in 4:
					var a := i * 1.7
					M.part(self, M.pole(1.5 + 0.12 * (i % 3), 0.014, 5), M.paint(g, "", Color("7f8f3a")), Vector3(sin(a) * 0.14, 0.75, cos(a) * 0.14), Vector3(0.08 * cos(a), 0, 0.08 * sin(a)))
					M.part(self, M.pole(0.24, 0.04, 6), M.paint(g, "", Color("6b4020")), Vector3(sin(a) * 0.2, 1.5 + 0.12 * (i % 3), cos(a) * 0.05 + cos(a) * 0.12), Vector3(0.08 * cos(a), 0, 0.08 * sin(a)))
			"raw":
				var s := SphereMesh.new()
				s.radius = 0.17
				s.height = 0.26
				M.part(self, s, M.paint(g, "", Color("c8443c")), Vector3(0, 0.13, 0), Vector3.ZERO, Vector3(1.2, 0.8, 0.9))
				M.part(self, M.pole(0.4, 0.03, 6), M.paint(g, "", Color("efe6d2")), Vector3(0.2, 0.15, 0), Vector3(0, 0, PI / 2))
			"tar":
				var s := SphereMesh.new()
				s.radius = 0.3
				s.height = 0.3
				s.radial_segments = 12
				s.rings = 5
				var m: StandardMaterial3D = M.paint(g, "", Color("0d0b0a"))
				m.roughness = 0.12
				M.part(self, s, m, Vector3(0, 0.06, 0), Vector3.ZERO, Vector3(1.1, 0.6, 1.0))
				M.part(self, s, m, Vector3(0.28, 0.03, 0.1), Vector3.ZERO, Vector3(0.55, 0.4, 0.5))
			"bundle":
				var s := SphereMesh.new()
				s.radius = 0.32
				s.height = 0.5
				M.part(self, s, M.paint(g, "hessian", Color(0.95, 0.85, 0.7), Vector3(2, 2, 2)), Vector3(0, 0.22, 0))
				M.part(self, M.pole(0.2, 0.06, 6), M.paint(g, "", Color("b03a2a")), Vector3(0, 0.5, 0))
				Look.beacon(self, Color("ffd27a"))
			_:
				add_child(Lib.make(LOOKS[kind][0], LOOKS[kind][1]))
				if kind == "coconut":
					var two := Lib.make("ultimatefood/coconut", 0.2)
					two.position = Vector3(0.26, 0, 0.12)
					add_child(two)
				elif kind == "berries":
					_ripe = Node3D.new()

	func use(_by) -> void:
		if gone > 0.0:
			return
		if kind == "bundle":
			g.pack.take_back(goods)
		else:
			g.pack.add(kind, n)
			if kind == "tar":
				g.got_tar()
		Yard.did("take")
		if kind == "bundle":
			Yard.did("come back with it")
		Look.burst("shine", global_position + Vector3(0, 0.4, 0), {"size": 0.7})
		g.hero.look.act("pick", 0.35)
		if regrow > 0.0:
			gone = regrow
			visible = false
			set_physics_process(true)
		else:
			remove_from_group("use")
			Yard.forget(self)
			queue_free()

	func _physics_process(d: float) -> void:
		gone -= d
		if gone <= 0.0:
			visible = true
			set_physics_process(false)


# ---- trees one can fell -----------------------------------------------------------------------------------------------------------
class Tree_ extends StaticBody3D:
	var g: Node3D
	var id := ""
	var tall := 7.0
	var palm := false
	var life := 3
	var shaken := 0
	var _model: Node3D
	var _shake := 0.0
	var _yaw := 0.0
	var _leaves := []
	var _wide := 2.0  # how far its crown reaches

	func _init(game: Node3D, what: Dictionary, yaw: float) -> void:
		g = game
		id = what.id
		tall = what.tall
		palm = what.palm
		_yaw = yaw
		life = 2 if palm else 3 + roundi(2.0 * Yard.hard)
		position = what.at

	func _ready() -> void:
		collision_layer = 8
		collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = CylinderShape3D.new()
		c.shape.radius = 0.32
		c.shape.height = 3.0
		c.position.y = 1.4
		add_child(c)
		add_to_group("trees")
		set_process(false)
		if M.seen:
			_model = Lib.make(id, tall)
			_model.rotation.y = _yaw
			_model.position.y = -0.08
			add_child(_model)
			_leaves = _model.find_children("*", "MeshInstance3D", true, false) + ([_model] if _model is MeshInstance3D else [])
			for m in _leaves:
				var b: AABB = m.get_aabb()
				_wide = maxf(_wide, 0.42 * maxf(b.size.x, b.size.z) * m.global_basis.get_scale().x)

	## Only looks: a crown before the eyes turns thin. (The camera of the kit leaves trees alone under which one stands.)
	func clear(eye: Vector3, to: Vector3, cam: Camera3D) -> void:
		var fir: bool = not palm and g.isle.kind == "north"
		var high := 0.88 if palm else 0.5 if fir else 0.62
		var size := Vector3(_wide, tall * (0.32 if palm else 0.52 if fir else 0.44), _wide) * (1.12 if fir or palm else 1.0)
		var a: Vector3 = (eye - global_position - Vector3(0, high * tall, 0)) / size
		var b: Vector3 = (to - global_position - Vector3(0, high * tall, 0)) / size
		var hides := Geometry3D.get_closest_point_to_segment(Vector3.ZERO, a, b).length() < 1.0
		for m in _leaves:
			var id: int = m.get_instance_id()
			if cam._thin.has(id):
				cam._thin[id] = 0.84 if hides else 0.0
			elif hides or m.transparency > 0.0:
				m.transparency = move_toward(m.transparency, 0.84 if hides else 0.0, 0.3)

	func take_hit(_share := 1.0, from = null, _why := "", _push := 0.0) -> bool:
		if not is_inside_tree():
			return false
		_shake = 1.0
		set_process(M.seen)
		var way: Vector3 = global_position - (from.global_position if from is Node3D else global_position - Vector3.FORWARD)
		way = Vector3(way.x, 0, way.z).normalized()
		if not g.pack.axe:
			shaken += 1
			Look.burst("dust", global_position + Vector3(0, 1.2, 0) - way * 0.35, {"size": 0.6})
			if shaken == 2:  # a good kick brings something down
				g.drop("coconut" if palm else "wood", global_position - way * 1.3)
			elif shaken == 3:
				g.screen.say("An axe would fell it.", "wood-axe")
			return true
		life -= 1
		Look.burst("chips", global_position + Vector3(0, 1.0, 0) - way * 0.35, {"size": 1.0})
		if life <= 0:
			fall(way)
		return true

	func fall(way: Vector3) -> void:
		var b := Falling.new(g, self, way)
		get_parent().add_child(b)
		b.global_position = global_position + Vector3(0, 0.25, 0)
		if _model:
			remove_child(_model)
			_model.position = Vector3(0, -0.3, 0)
			b.add_child(_model)
			b.model = _model
			_model = null
			var stump := Node3D.new()
			get_parent().add_child(stump)
			stump.global_position = global_position
			M.part(stump, M.pole(0.42, 0.34, 10, 0.82), M.paint(g, "bark brown", Color(1.0, 0.92, 0.85), Vector3(2, 0.4, 1)), Vector3(0, 0.14, 0))
			M.part(stump, M.pole(0.03, 0.27, 10), M.paint(g, "", Color("e2c08c")), Vector3(0, 0.36, 0))
			M.part(stump, M.pole(0.034, 0.14, 10), M.paint(g, "", Color("c99a5e")), Vector3(0, 0.362, 0))
		b.push()
		g.falling = b
		remove_from_group("trees")
		Yard.forget(self)
		queue_free()

	func _process(d: float) -> void:
		_shake = maxf(0.0, _shake - 2.5 * d)
		if _model:
			_model.rotation.z = 0.035 * _shake * sin(_shake * 26.0)
		if _shake <= 0.0:
			set_process(false)


class Falling extends RigidBody3D:
	var g: Node3D
	var tall := 7.0
	var palm := false
	var way := Vector3.FORWARD
	var model: Node3D
	var t := 0.0
	var still := 0.0
	var _met := []

	func _init(game: Node3D, tree: Tree_, to: Vector3) -> void:
		g = game
		tall = tree.tall
		palm = tree.palm
		way = to
		mass = 160.0
		collision_layer = 0
		collision_mask = 1
		continuous_cd = false
		angular_damp = 0.15
		var c := CollisionShape3D.new()
		c.shape = CylinderShape3D.new()
		c.shape.radius = 0.26
		c.shape.height = 0.66 * tall
		c.position.y = 0.33 * tall
		add_child(c)
		physics_material_override = PhysicsMaterial.new()
		physics_material_override.friction = 1.0

	func push() -> void:
		angular_velocity = Vector3.UP.cross(way) * 0.42
		if M.seen:
			Look.shake(0.05, 0.3)

	func _physics_process(d: float) -> void:
		t += d
		var up := global_basis.y
		if t > 0.3 and angular_velocity.length() > 0.5:  # whoever stands under it
			for who in get_tree().get_nodes_in_group("fighter") + [g.hero]:
				if who in _met or not is_instance_valid(who) or not who.has_method("take_hit"):
					continue
				var to: Vector3 = who.global_position + Vector3(0, 0.8, 0) - global_position
				var along := clampf(to.dot(up), 0.0, 0.8 * tall)
				if along > 0.8 and (to - up * along).length() < 0.95:
					_met.append(who)
					if who == g.hero:
						who.take_hit(0.3, global_position, "a falling tree", 6.0)
					else:
						who.take_hit(1.0, g.hero, "a falling tree", 6.0)
						g.screen.say("Timber!", "log")
		still = still + d if t > 0.9 and angular_velocity.length() < 0.35 else 0.0
		if still > 0.3 or t > 4.5:
			_break()

	func _break() -> void:
		var axis := global_basis.y.normalized()
		Look.burst("dust", global_position + axis * 0.4 * tall, {"size": 2.0})
		Look.burst("poof", global_position + axis * 0.75 * tall, {"size": 1.6, "color": Color("7f9a4a")})
		Look.shake(0.12, 0.3)
		for i in 1 if palm else 2:
			var l := Log.new(g)
			var x := axis if absf(axis.y) < 0.9 else Vector3.RIGHT
			var z := x.cross(Vector3.UP).normalized()
			l.transform = Transform3D(Basis(x, z.cross(x).normalized(), z), global_position + axis * (1.4 + 2.5 * i) + Vector3(0, 0.25, 0))
			g.add_child(l)
		for i in 2:
			g.drop("fibre" if palm else "wood", global_position + axis * (0.62 + 0.2 * i) * tall + axis.cross(Vector3.UP) * (0.8 - 1.6 * i))
		g.felled += 1
		queue_free()


## The hands of the kit measure a thing by what is drawn of it as well; that differs where nothing is drawn. These go by its solid shape.
class Hands extends "res://kit/hero_hands.gd":
	var g: Node3D

	func _init(hero: CharacterBody3D, game: Node3D) -> void:
		super(hero)
		g = game

	func _use_or_take() -> void:
		var best: Node3D = g.handy()
		if best == null:
			return
		if best.is_in_group("carry") and h.s.carry:
			take(best)
		elif best.has_method("use"):
			h.look.act("use", 0.4)
			best.use(h)
			h.used.emit(best)

	## The kit puts everything down level and up to two metres ahead, whatever is there. A long thing needs more care: with one end in the hill
	## or the wall it would be pressed through. It is laid across before the feet, along the slope, on the first side where there is room.
	func _put() -> void:
		var n := holds
		if not n is RigidBody3D or _box(n).size.x < 1.5:
			super()
			return
		for turn in [0.0, 0.7, -0.7, 1.4, -1.4, 2.1, -2.1, PI]:
			if _lay_there(n, Basis(Vector3.UP, turn) * h.forward()):
				break  # with no room anywhere it falls from over the head
		var under: Dictionary = h._ray(n.global_position, n.global_position + Vector3.DOWN * 0.8, 8)
		holds = null
		_free(n, Vector3.ZERO)
		h.look.act("pick", 0.3)
		h.did("put down")
		if under and under.collider.is_in_group("carry"):
			h.did("stack")
		h.let_go.emit(n, "put")

	func _lay_there(n: RigidBody3D, way: Vector3) -> bool:
		var b := _box(n)
		var side := way.cross(Vector3.UP).normalized()
		var chest: Vector3 = h.chest()
		var mid: Vector3 = h.global_position + way * (h.s.wide + 0.5 * b.size.z + 0.3)
		var ys := []
		for s in [-0.5, 0.0, 0.5]:
			var q: Vector3 = mid + side * b.size.x * s
			q.y = chest.y
			if h._ray(chest, q, 1):
				return false
			var hit: Dictionary = h._ray(q, q + Vector3.DOWN * 3.4, 1)
			if not hit:
				return false
			ys.append(hit.position.y)
		var was := n.global_transform
		n.global_transform = Transform3D(Basis(side, Vector3.UP, side.cross(Vector3.UP)), Vector3(mid.x, ys[1] + 0.5 * b.size.y + 0.08, mid.z))
		lay(n, ys[0], ys[2])
		var ask := PhysicsShapeQueryParameters3D.new()
		ask.shape = BoxShape3D.new()
		ask.shape.size = b.size - Vector3.ONE * 0.1
		ask.transform = n.global_transform.translated(Vector3.UP * 0.1)
		ask.collision_mask = 1
		if h.get_world_3d().direct_space_state.intersect_shape(ask, 1):
			n.global_transform = was
			return false
		return true

	## Lay a long thing over two heights, those under its ends.
	func lay(n: RigidBody3D, one: float, two: float) -> void:
		var b := _box(n)
		var way := (n.global_basis.x * Vector3(1, 0, 1)).normalized()
		if way == Vector3.ZERO:
			way = Vector3.RIGHT
		var tilt := clampf(atan2(two - one, b.size.x), -0.95, 0.95)
		var x := (way * cos(tilt) + Vector3.UP * sin(tilt)).normalized()
		var z := x.cross(Vector3.UP).normalized()
		n.global_basis = Basis(x, z.cross(x), z)
		n.global_position.y = maxf(n.global_position.y, 0.5 * (one + two) + 0.5 * b.size.y / cos(tilt) + 0.12)

	func _box(n: Node3D) -> AABB:
		var k := n.get_instance_id()
		if not _sizes.has(k):
			var b := AABB()
			for c in n.get_children():
				if c is CollisionShape3D and c.shape:
					var a: AABB = c.transform * _of(c.shape)
					b = a if b.size == Vector3.ZERO else b.merge(a)
			_sizes[k] = b if b.size != Vector3.ZERO else AABB(Vector3(-0.25, 0, -0.25), Vector3(0.5, 0.4, 0.5))
		return _sizes[k]


class Log extends RigidBody3D:
	var g: Node3D

	func _init(game: Node3D) -> void:
		g = game

	func hint() -> String:
		return "Lift the log"

	func _ready() -> void:
		mass = 34.0
		M.box_body(self, Vector3(2.3, 0.44, 0.44))
		linear_damp = 0.3
		angular_damp = 1.5
		add_to_group("carry")
		add_to_group("logs")
		g.floats.append(self)
		if Yard.hard > 0.55:
			set_meta("heavy", true)
		Yard.thing(self, "log", {"good": true, "use": true, "size": Vector3(2.3, 0.5, 0.5)})
		M.log_look(g, self)


## Barrels and crates washed ashore: break them open.
class Flotsam extends RigidBody3D:
	var g: Node3D
	var crate := false
	var holds := "wood"
	var life := 2

	func _init(game: Node3D, is_crate: bool, what: String) -> void:
		g = game
		crate = is_crate
		holds = what

	func _ready() -> void:
		mass = 26.0
		M.box_body(self, Vector3(0.8, 0.9, 0.8) if crate else Vector3(0.62, 0.9, 0.62), Vector3(0, 0.45, 0))
		linear_damp = 0.4
		angular_damp = 1.2
		g.floats.append(self)
		Yard.thing(self, "crate" if crate else "barrel", {"good": true, "size": Vector3(0.8, 0.9, 0.8)})
		if M.seen:
			add_child(Lib.make("fantasy_props_megakit/crate_wooden" if crate else "fantasy_props_megakit/barrel", 0.9))

	func take_hit(_share := 1.0, from = null, _why := "", _push := 0.0) -> bool:
		life -= 2 if g.pack.axe else 1
		Look.burst("chips", global_position + Vector3(0, 0.5, 0), {"size": 0.8})
		if from is Node3D:
			var way: Vector3 = (global_position - from.global_position) * Vector3(1, 0, 1)
			apply_central_impulse((way.normalized() * 2.0 + Vector3.UP) * mass)
		if life <= 0:
			Look.burst("chips", global_position + Vector3(0, 0.5, 0), {"size": 1.6})
			Yard.did("break")
			g.drop(holds, global_position)
			if crate:
				g.drop("wood", global_position + Vector3(0.7, 0, 0.3))
			Yard.forget(self)
			queue_free()
		return true


# ---- the river --------------------------------------------------------------------------------------------------------------------
class Drink extends Node3D:
	var g: Node3D
	var reach := 3.0

	func _init(game: Node3D) -> void:
		g = game

	func _ready() -> void:
		add_to_group("use")

	func hint() -> String:
		return "Fill the water skin" if g.pack.skin >= 0 and g.pack.skin < 3 else "Drink"

	func use(_by) -> void:
		g.drink()


# ---- the web that shuts the cave --------------------------------------------------------------------------------------------------------
class Web extends StaticBody3D:
	var g: Node3D
	var burning := 0.0
	var reach := 2.2
	var _silk: MeshInstance3D

	func _init(game: Node3D) -> void:
		g = game

	func hint() -> String:
		return "Burn the web" if g.pack.torch_lit() else "A thick, dry web. Fire would eat it."

	func _ready() -> void:
		collision_layer = 8
		collision_mask = 0
		add_to_group("use")
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(4.6, 4.0, 0.3)
		c.position.y = 1.9
		add_child(c)
		Yard.thing(self, "web", {"use": true, "size": Vector3(3.6, 3.4, 0.3)})
		if not M.seen:
			return
		var v := PackedVector3Array()
		var ix := PackedInt32Array()
		var mid := Vector3(0.1, 1.6, 0)
		var ends := []
		for i in 13:
			var a := TAU * i / 13 + 0.17 * sin(i * 5.0)
			ends.append(mid + Vector3(cos(a) * 2.7, sin(a) * 2.5, 0.12 * sin(i * 3.0)))
		var strands := []
		for e in ends:
			strands.append([mid, e, 0.022])
		for k in range(1, 9):
			var f := k / 9.0
			for i in 13:
				var u: Vector3 = mid.lerp(ends[i], f)
				var w: Vector3 = mid.lerp(ends[(i + 1) % 13], f)
				var sag: Vector3 = (u + w) / 2 + (mid - (u + w) / 2) * 0.12
				strands.append([u, sag, 0.014])
				strands.append([sag, w, 0.014])
		for q in strands:
			var way: Vector3 = (q[1] - q[0]).normalized()
			var s: Vector3 = way.cross(Vector3(0, 0, 1)).normalized() * q[2]
			var n := v.size()
			v.append_array([q[0] - s, q[0] + s, q[1] + s, q[1] - s])
			ix.append_array([n, n + 1, n + 2, n, n + 2, n + 3])
		var a := []
		a.resize(Mesh.ARRAY_MAX)
		a[Mesh.ARRAY_VERTEX] = v
		a[Mesh.ARRAY_INDEX] = ix
		var am := ArrayMesh.new()
		am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
		m.albedo_color = Color("d8dce6")
		am.surface_set_material(0, m)
		for i in 2:
			_silk = MeshInstance3D.new()
			_silk.mesh = am
			_silk.position.z = 0.16 * i
			_silk.rotation.z = 0.24 * i
			_silk.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(_silk)

	func use(_by) -> void:
		if burning > 0.0:
			return
		if not g.pack.torch_lit():
			g.screen.say("Too thick to tear. A burning torch would do.", "torch")
			return
		burning = 0.01
		Yard.did("burn")
		Yard.did("tool on obstacle")
		g.screen.say("The web catches fire!", "torch")

	func take_hit(_share := 1.0, _from = null, _why := "", _push := 0.0) -> bool:
		if g.pack.torch_lit():
			use(null)
		else:
			g.screen.say("The blade sticks. Fire would eat it.", "torch")
		return true

	func _physics_process(d: float) -> void:
		if burning <= 0.0:
			return
		if int(burning * 8.0) != int((burning + d) * 8.0) and M.seen:
			var i := int(burning * 8.0)
			Look.burst("sparks", global_transform * Vector3(sin(i * 2.4) * 1.4, 0.6 + fmod(i * 0.7, 2.4), 0), {"size": 1.2})
			if i % 2:
				Marks.burst(self, global_transform * Vector3(cos(i * 1.7) * 1.2, 0.8 + fmod(i * 0.9, 2.0), 0), "smoke", 0.8)
		burning += d
		if burning > 1.0:
			g.web_open = true
			Yard.forget(self)
			queue_free()


# ---- the camp: fire, bed, chest -------------------------------------------------------------------------------------------------------------
class Fire extends Node3D:
	const FULL := 240.0
	const MELT := 8.0
	const ROAST := 7.0
	var g: Node3D
	var fuel := 130.0
	var lit := false
	var reach := 2.5
	var spit := -1.0  # seconds the meat has been over it
	var pot := ""  # "" none, "empty", "tar"
	var pot_t := 0.0
	var _lamp: Node3D
	var _pot: Node3D
	var _tar: MeshInstance3D
	var _meat: Node3D
	var _paint: StandardMaterial3D

	func _init(game: Node3D) -> void:
		g = game

	func _ready() -> void:
		add_to_group("use")
		add_to_group("fires")
		Yard.thing(self, "campfire", {"good": true, "use": true, "hurts": false, "size": Vector3(1.2, 1.2, 1.2)})
		var b := StaticBody3D.new()  # its ring of stones
		b.collision_layer = 8
		b.collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = ConvexPolygonShape3D.new()  # a cone: nobody can stand on it
		var v := PackedVector3Array([Vector3(0, 2.0, 0)])
		for i in 8:
			v.append(Vector3(0.42 * sin(i * TAU / 8), 0, 0.42 * cos(i * TAU / 8)))
			v.append(Vector3(0.38 * sin(i * TAU / 8), 0.6, 0.38 * cos(i * TAU / 8)))
		c.shape.points = v
		b.add_child(c)
		add_child(b)
		if not M.seen:
			return
		add_child(Lib.make("campfire/bonfire_lowpoly_5bfbb9ff", 0.42))
		_lamp = Look.lamp("fire", self, Vector3(0, 0.12, 0), {"model": false, "power": 1.9, "reach": 17.0})
		_lamp.on = false
		for i in 3:  # three poles tied together above
			var a := i * TAU / 3 + 0.4
			var foot := Vector3(sin(a), 0, cos(a)) * 0.85
			var top := Vector3(-sin(a), 0, -cos(a)) * 0.12 + Vector3(0, 1.75, 0)
			var n := M.part(self, M.pole(foot.distance_to(top), 0.035, 6, 0.8), M.paint(g, "bark brown", Color(1.0, 0.86, 0.72), Vector3(1, 2, 1)), (foot + top) / 2)
			n.basis = Basis(Quaternion(Vector3.UP, (top - foot).normalized()))
		_pot = Node3D.new()
		_pot.position = Vector3(0, 0.62, 0)
		add_child(_pot)
		_pot.add_child(Lib.make("survival/pot", 0.4))
		M.part(_pot, M.pole(0.75, 0.012, 5), M.paint(g, "", Color("6b5a44")), Vector3(0, 0.75, 0))
		_tar = M.part(_pot, M.pole(0.02, 0.24, 12), M.paint(g, "", Color("0d0b0a")), Vector3(0, 0.33, 0))
		_meat = Node3D.new()
		_meat.position = Vector3(0.0, 0.72, 0.5)
		add_child(_meat)
		M.part(_meat, M.pole(1.5, 0.018, 5), M.paint(g, "", Color("8a6a44")), Vector3.ZERO, Vector3(0, 0, PI / 2))
		var s := SphereMesh.new()
		s.radius = 0.16
		s.height = 0.3
		_paint = StandardMaterial3D.new()
		M.part(_meat, s, _paint, Vector3.ZERO, Vector3(0, 0, PI / 2), Vector3(0.9, 1.5, 0.9))
		_look()

	func hot() -> bool:
		return lit and fuel > 0.0

	func hint() -> String:
		var k: Object = g.pack
		if spit >= ROAST:
			return "Take the roast meat" if spit < burnt() else "Take the burnt meat"
		if pot == "tar" and pot_t >= MELT:
			return "Take the pot of hot pitch"
		if not hot():
			if fuel <= 0.0:
				return "Add wood" if k.has("wood") else "Burnt down. It needs wood"
			return "Strike a fire" if k.flint else "It needs a flint to light it"
		if pot == "empty" and k.has("tar"):
			return "Melt the tar"
		if pot == "" and k.pot:
			return "Hang up the pot"
		if spit < 0.0 and k.has("raw"):
			return "Roast the meat"
		if k.torch > 0.0 and not k.burning:
			return "Light the torch"
		if fuel < 0.7 * FULL and k.has("wood"):
			return "Add wood"
		if pot == "tar":
			return "The tar is still thick"
		if spit >= 0.0:
			return "The meat is still raw"
		return "Warm yourself"

	func burnt() -> float:
		return ROAST + lerpf(16.0, 8.0, Yard.hard)

	func boils() -> float:
		return MELT + lerpf(26.0, 12.0, Yard.hard)

	func idle() -> bool:  # there is nothing to do at it just now
		var k: Object = g.pack
		if spit >= ROAST or pot == "tar" and pot_t >= MELT:
			return false
		if not hot():
			return not k.has("wood") if fuel <= 0.0 else g.sky.too_wet() or not (k.flint or k.torch_lit())
		return not (pot == "empty" and k.has("tar") or pot == "" and k.pot or spit < 0.0 and k.has("raw") or k.torch > 0.0 and not k.burning or fuel < 0.7 * FULL and k.has("wood"))

	func use(by) -> void:
		var k: Object = g.pack
		if spit >= ROAST:
			if spit < burnt():
				k.add("meat")
				Yard.did("cook")
				g.screen.say("Roasted just right.", "meat")
			else:
				g.screen.say("Burnt to coal. Take it off in time.", "cancel")
			spit = -1.0
		elif pot == "tar" and pot_t >= MELT and by.hands.holds == null:
			pot = ""
			k.pot = false
			var hot_ := HotPot.new(g)
			g.add_child(hot_)
			hot_.global_position = global_position + Vector3(0, 0.7, 0)
			by.hands.take(hot_)
			Yard.did("take")
			g.screen.say("Hot pitch! Walk gently and pour it over the logs.", "cauldron")
		elif not hot():
			if fuel <= 0.0:
				if k.spend_one("wood"):
					fuel = 60.0
					Yard.did("prepare")
				else:
					g.screen.say("It needs wood.", "log")
			elif not k.flint and not k.torch_lit():
				g.screen.say("Nothing to light it with. A flint might be in the wreck.", "small-fire")
			elif g.sky.too_wet():
				g.screen.say("Too wet. Wait until the rain gets weaker.", "water-drop")
			else:
				lit = true
				Yard.did("light")
				Look.burst("sparks", global_position + Vector3(0, 0.4, 0), {"size": 1.2})
				g.first_fire()
		elif pot == "empty" and k.has("tar"):
			k.spend_one("tar")
			pot = "tar"
			pot_t = 0.0
			g.screen.say("The tar melts. Do not let it boil over.", "cauldron")
		elif pot == "" and k.pot:
			pot = "empty"
			Yard.did("put down")
		elif spit < 0.0 and k.has("raw"):
			k.spend_one("raw")
			spit = 0.0
			g.screen.say("Take it off when it is brown.", "meat")
		elif k.torch > 0.0 and not k.burning:
			k.burning = true
			k.show_tools()
			Yard.did("light")
		elif fuel < 0.7 * FULL and k.spend_one("wood"):
			fuel = minf(FULL, fuel + 60.0)
			Look.burst("sparks", global_position + Vector3(0, 0.4, 0), {"size": 0.8})
		_look()

	func take(_by, thing) -> bool:  # the pot comes back to be warmed again
		if thing is HotPot and pot == "":
			pot = "tar"
			pot_t = MELT * 0.4
			g.pack.pot = true
			Yard.forget(thing)
			thing.queue_free()
			_look()
			return true
		return false

	func _physics_process(d: float) -> void:
		if hot():
			fuel -= d * (1.0 + lerpf(0.0, 0.5, Yard.hard)) * (1.0 + 3.0 * g.sky.storm)
			if spit >= 0.0:
				spit += d
			if pot == "tar":
				var was := pot_t
				pot_t += d
				if was < MELT and pot_t >= MELT:
					g.screen.say("The pitch is ready!", "cauldron")
				if pot_t > boils():
					pot = "empty"
					Look.burst("explosion", global_position + Vector3(0, 0.8, 0), {"size": 0.6})
					g.screen.say("It boiled over and burnt away!", "fire")
					fuel = minf(fuel, 20.0)
			if fuel <= 0.0:
				lit = false
				fuel = 0.0
				Look.burst("smoke", global_position + Vector3(0, 0.4, 0))
				g.screen.say("The fire has gone out.", "small-fire")
			if g.hero.global_position.distance_to(global_position) < 0.75 and g.hero.is_on_floor():
				g.hero.take_hit(0.08, self, "the camp fire", 4.0)
		if M.seen and Engine.get_physics_frames() % 6 == 0:
			_look()

	func _look() -> void:
		if not M.seen or _lamp == null:
			return
		_lamp.on = hot()
		_lamp.power = clampf(0.6 + fuel / 60.0, 0.6, 1.9)
		_pot.visible = pot != ""
		_tar.visible = pot == "tar"
		_tar.scale.y = 1.0 + (0.8 * absf(sin(pot_t * 5.0)) if pot_t > MELT else 0.0)
		_meat.visible = spit >= 0.0
		if spit >= 0.0:
			_meat.rotation.x = spit * 1.4
			_paint.albedo_color = Color("c8443c").lerp(Color("8a4a1e"), clampf(spit / ROAST, 0.0, 1.0)).lerp(Color("17110d"), clampf((spit - ROAST) / (burnt() - ROAST) * 1.2 - 0.2, 0.0, 1.0))
		if hot() and (pot == "tar" and pot_t > MELT or spit > ROAST) and Engine.get_physics_frames() % 30 == 0:
			Marks.burst(self, global_position + Vector3(0, 1.3, 0), "smoke", 0.5)


## A pot of molten pitch: walk gently, it slops over; be quick, it sets.
class HotPot extends Node3D:
	var g: Node3D
	var level := 1.0
	var heat := 1.0
	var _tar: MeshInstance3D

	func _init(game: Node3D) -> void:
		g = game

	func hint() -> String:
		return "Take the pot"

	func _ready() -> void:
		add_to_group("carry")
		Yard.thing(self, "pot of pitch", {"good": true, "use": true, "size": Vector3(0.6, 0.5, 0.6)})
		if M.seen:
			add_child(Lib.make("survival/pot", 0.42))
			_tar = M.part(self, M.pole(0.02, 0.25, 12), M.paint(g, "", Color("0d0b0a")), Vector3(0, 0.35, 0))

	func _physics_process(d: float) -> void:
		heat = maxf(0.0, heat - d / lerpf(60.0, 28.0, Yard.hard))
		if g.hero.hands.holds == self:
			var v: float = Vector2(g.hero.velocity.x, g.hero.velocity.z).length()
			var slop := maxf(0.0, v - 3.4) * lerpf(0.1, 0.22, Yard.hard)
			level -= slop * d
			if slop > 0.0 and Engine.get_physics_frames() % 14 == 0:
				Look.burst("goo", global_position + Vector3(0, 0.3, 0), {"size": 0.4, "color": Color("15110d")})
		elif global_position.y < maxf(-0.45, g.isle.land.y(global_position.x, global_position.z) - 0.3):
			level = 0.0  # sunk in the sea: the pitch is gone, the pot comes back with the next tar
		if _tar:
			_tar.position.y = 0.12 + 0.23 * level
		if level <= 0.2:
			g.screen.say("Spilled! You need new tar.", "cauldron")
			g.pack.pot = true
			if g.hero.hands.holds == self:
				g.hero.hands.holds = null
			Yard.forget(self)
			queue_free()


class Bed extends Node3D:
	var g: Node3D
	var reach := 2.2

	func _init(game: Node3D) -> void:
		g = game

	func hint() -> String:
		return "Sleep until morning" if g.sky.night() or g.sky.dusk() else "Rest here at night"

	func _ready() -> void:
		add_to_group("use")
		add_to_group("beds")
		Yard.thing(self, "bed", {"good": true, "use": true, "size": Vector3(1.2, 0.5, 2.0)})
		if M.seen:
			for i in 2:
				M.part(self, M.pole(2.1, 0.07, 7), M.paint(g, "bark brown", Color(1.0, 0.9, 0.8), Vector3(1, 2, 1)), Vector3(i * 1.1 - 0.55, 0.09, 0), Vector3(PI / 2, 0, 0))
			for i in 14:
				var q := Lib.make("stylized_nature_megakit/fern_1", 0.3)
				q.position = Vector3(0.24 * sin(i * 2.3), 0.05 + 0.012 * i, -0.85 + 0.13 * i)
				q.rotation.y = i * 1.9
				q.scale *= 0.75
				add_child(q)

	func idle() -> bool:
		return not ((g.sky.night() or g.sky.dusk()) and g.fire_at(self))

	func use(_by) -> void:
		g.sleep(self)


class Chest extends StaticBody3D:
	var g: Node3D
	var wreck := false  # the captain's, with what one needs in it
	var open := false
	var reach := 2.3
	var goods := {}
	var _shut: Node3D
	var _wide: Node3D

	func _init(game: Node3D, of_wreck: bool) -> void:
		g = game
		wreck = of_wreck

	func hint() -> String:
		if wreck and not open:
			return "Open the captain's chest"
		return "Look into the chest" if not wreck else ""

	func _ready() -> void:
		collision_layer = 8
		collision_mask = 0
		add_to_group("use")
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(1.05, 0.8, 0.8)
		c.position.y = 0.4
		add_child(c)
		Yard.thing(self, "captain's chest" if wreck else "chest", {"good": true, "use": true, "size": Vector3(1.0, 0.8, 0.8)})
		if M.seen:
			_shut = Lib.make("ultimaterpg/chest_closed", 0.85)
			_wide = Lib.make("ultimaterpg/chest_open", 1.0)
			_wide.visible = false
			add_child(_shut)
			add_child(_wide)

	func idle() -> bool:
		return wreck and open

	func use(_by) -> void:
		if wreck and open:
			g.screen.say("There is nothing left in it.", "open-chest")
			return
		if not open:
			Yard.did("chest")
			Yard.did("open")
		open = true
		if _shut:
			_shut.visible = false
			_wide.visible = true
		if wreck:
			g.open_wreck()
		else:
			g.screen.open_store(self)


## The old mast with its rolled sail.
class Mast extends RigidBody3D:
	var g: Node3D
	var taken := false

	func _init(game: Node3D) -> void:
		g = game

	func hint() -> String:
		return "Take the mast and sail"

	func _ready() -> void:
		mass = 24.0
		M.box_body(self, Vector3(3.6, 0.36, 0.4))
		g.floats.append(self)
		freeze = true
		angular_damp = 2.0
		add_to_group("carry")
		if Yard.hard > 0.6:
			set_meta("heavy", true)
		Yard.thing(self, "mast and sail", {"good": true, "use": true, "size": Vector3(3.6, 0.4, 0.4)})
		if M.seen:
			M.part(self, M.pole(3.7, 0.07, 8, 0.75), M.paint(g, "bark brown", Color(1.05, 0.95, 0.85), Vector3(1, 3, 1)), Vector3.ZERO, Vector3(0, 0, PI / 2))
			var cloth := M.paint(g, "hessian", Color(1.0, 0.95, 0.84), Vector3(3, 6, 1))
			M.part(self, M.pole(2.5, 0.17, 10), cloth, Vector3(-0.1, 0.1, 0.02), Vector3(0, 0, PI / 2))
			for i in 4:
				M.part(self, M.pole(0.09, 0.19, 10), M.paint(g, "", Color("8c6a3c")), Vector3(-1.1 + 0.66 * i, 0.1, 0.02), Vector3(0, 0, PI / 2))
			M.part(self, M.pole(2.52, 0.1, 8), M.paint(g, "", Color("a8382c")), Vector3(-0.1, 0.18, 0.1), Vector3(0, 0, PI / 2))

	func picked(_by) -> void:
		taken = true
		g.got_mast()
