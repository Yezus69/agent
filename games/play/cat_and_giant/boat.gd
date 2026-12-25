extends RefCounted
## The boat of corks: its five parts as they lie about, and the raft they are tied to.

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Gadgets := preload("res://play/cat_and_giant/gadgets.gd")


## One of the five things. On the ground it can be taken, on the back it is carried, on the raft it is part of the boat.
class Part extends Gadgets.Usable:
	var game: Node3D
	var id := ""
	var state := "there"  # there back done
	var lit := false
	var heat := 0.0
	var first := true
	var shape: Node3D
	var flame: Node3D
	var t := 0.0
	var glint := 0.0

	func use(_by) -> void:
		if state == "there":
			game.take_part(self)

	func stand() -> Vector3:
		return global_position

	func set_lit(on: bool) -> void:
		lit = on
		heat = 1.0 if on else 0.0
		if flame:
			flame.visible = on

	func _process(d: float) -> void:
		t += d
		if shape == null:
			return
		if state == "there":
			shape.position.y = 0.12 + 0.10 * sin(t * 2.2)
			glint -= d
			if glint < 0.0:
				glint = 1.1
				Marks.burst(game, global_position + Vector3.UP * 0.7, "stars", 0.5, Color(1, 0.9, 0.5))
		if flame and lit:
			flame.scale = Vector3.ONE * (1.0 + 0.08 * sin(t * 17.0) + 0.05 * sin(t * 29.0))


## How each part looks; its origin is where it is held.
static func look(id: String) -> Node3D:
	var n := Node3D.new()
	match id:
		"mast":
			var m := Make.new()
			m.color = Color(0.92, 0.62, 0.10)
			m.tube("paint", Vector3(0, 0.0, 0), Vector3(0, 2.7, 0), 0.115, 6)
			m.color = Color(0.86, 0.68, 0.46)
			m.tube("wood", Vector3(0, 2.7, 0), Vector3(0, 3.02, 0), 0.115, 6, 0.035)
			m.color = Color(0.12, 0.12, 0.13)
			m.tube("paint", Vector3(0, 3.02, 0), Vector3(0, 3.12, 0), 0.035, 6, 0.004)
			m.color = Color(0.8, 0.8, 0.82)
			m.tube("metal", Vector3(0, -0.22, 0), Vector3(0, 0.0, 0), 0.122, 12)
			m.color = Color(0.86, 0.42, 0.42)
			m.tube("paint", Vector3(0, -0.42, 0), Vector3(0, -0.22, 0), 0.112, 12)
			n.add_child(m.node())
		"sail":
			var m: Node3D = Lib.make("office_stationery/postcard_set_01_03")
			var s := Lib.size(m)
			var k := 2.5 / maxf(s.x, s.z)
			var holder := Node3D.new()
			m.scale *= k
			holder.add_child(m)
			holder.rotation.x = PI / 2 if s.y < 0.3 * maxf(s.x, s.z) else 0.0
			holder.position.y = 0.75
			n.add_child(holder)
		"rudder":
			var m: Node3D = Lib.make("food_and_utensils/spoon_1")
			var s := Lib.size(m)
			m.scale *= 2.7 / maxf(s.x, s.z)
			var holder := Node3D.new()
			holder.add_child(m)
			holder.rotation.x = -PI / 2
			holder.position.y = 1.35
			n.add_child(holder)
		"rope":
			var m := Make.new()
			m.color = Color(0.80, 0.22, 0.20)
			for k in 7:
				m.ring("cloth", Transform3D(Basis(Vector3(1, 0.1 * (k % 3 - 1), 0.12 * (k % 2)).normalized(), 0.05), Vector3(0, 0.12 + 0.12 * k, 0)), 0.52 - 0.02 * absf(k - 3.0), 0.085, 26)
			m.tube("cloth", Vector3(0.5, 0.1, 0), Vector3(0.95, 0.06, 0.4), 0.06, 8)
			n.add_child(m.node())
		"candle":
			var m := Make.new()
			m.color = Color(0.95, 0.45, 0.55)
			m.turned("paint", Vector3.ZERO, [[0, 0], [0.17, 0], [0.17, 1.35], [0.12, 1.42], [0, 1.4]], 18)
			m.color = Color(1.0, 0.97, 0.92)
			for k in 7:
				m.ring("paint", Transform3D(Basis(Vector3(1, 0, 0.4).normalized(), 0.55), Vector3(0, 0.15 + 0.18 * k, 0)), 0.185, 0.03, 20)
			m.color = Color(0.1, 0.1, 0.1)
			m.tube("cloth", Vector3(0, 1.4, 0), Vector3(0.02, 1.58, 0), 0.022, 6)
			n.add_child(m.node())
	return n


static func flame() -> Node3D:
	var n := Node3D.new()
	for k in [[0.13, 0.42, Color(1.0, 0.55, 0.12), 3.0], [0.07, 0.24, Color(1.0, 0.95, 0.6), 6.0]]:
		var m := MeshInstance3D.new()
		var s := SphereMesh.new()
		s.radius = k[0]
		s.height = k[1]
		m.mesh = s
		var q := StandardMaterial3D.new()
		q.albedo_color = k[2]
		q.emission_enabled = true
		q.emission = k[2]
		q.emission_energy_multiplier = k[3]
		q.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED if k[3] > 5.0 else BaseMaterial3D.SHADING_MODE_PER_PIXEL
		m.material_override = q
		m.position.y = 0.5 * k[1] - 0.03
		m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		n.add_child(m)
	var l := OmniLight3D.new()
	l.light_color = Color(1.0, 0.65, 0.3)
	l.light_energy = 2.2
	l.omni_range = 9.0
	l.position.y = 0.3
	n.add_child(l)
	return n


## The raft: twenty-eight corks and a string. Swims as soon as the water is deep enough.
class Raft extends AnimatableBody3D:
	var game: Node3D
	var dry := Vector3.ZERO
	var yaw := 0.0
	var has := {}
	var sailing := false
	var way := []
	var speed := 0.0
	var t := 0.0
	var sail: Node3D
	var deck := CharacterBody3D.new()  # everything to be seen hangs on this: the kit's camera leaves alone what belongs to a moving body
	const TOP := 0.62

	func _ready() -> void:
		sync_to_physics = false
		collision_layer = 1
		collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(4.6, TOP, 4.5)
		c.position.y = 0.5 * TOP
		add_child(c)
		deck.collision_layer = 0
		deck.collision_mask = 0
		add_child(deck)
		if DisplayServer.get_name() != "headless":
			_look()

	func _look() -> void:
		var m := Make.new()
		var r := RandomNumberGenerator.new()
		r.seed = 5
		for i in 4:
			for j in 7:
				m.color = Color(0.93, 0.76, 0.55).darkened(r.randf() * 0.16)
				var at := Transform3D(Basis(Vector3.FORWARD, PI / 2), Vector3((i - 1.5) * 1.15 - 0.55, TOP * 0.5, (j - 3) * 0.635))
				m.turned("clay", at, [[0, 0], [0.27, 0.0], [0.305, 0.05], [0.31, 0.55], [0.30, 1.05], [0.27, 1.1], [0, 1.1]], 18)
		m.color = Color(0.93, 0.90, 0.80)
		for z in [-1.6, 0.0, 1.6]:
			for y in [0.02, TOP - 0.0]:
				m.tube("cloth", Vector3(-2.3, y, z), Vector3(2.3, y, z), 0.045, 6)
			for x in [-2.3, 2.3]:
				m.tube("cloth", Vector3(x, 0.02, z), Vector3(x, TOP, z), 0.045, 6)
		deck.add_child(m.node())

	func add(id: String, n: Node3D) -> void:
		has[id] = n
		var at := {"mast": Vector3(0, TOP + 0.4, -0.5), "sail": Vector3(0, TOP + 1.35, -0.72), "rudder": Vector3(0.2, TOP - 0.55, 2.35), "rope": Vector3(1.55, TOP, 1.2), "candle": Vector3(-1.7, TOP, -1.7)}
		deck.add_child(n)
		n.transform = Transform3D(Basis.IDENTITY, at[id])
		if id == "rudder":
			n.rotation = Vector3(0.35, 0, 0)
		if id == "sail":
			sail = n
			n.scale = Vector3.ONE * 1.15

	func _physics_process(d: float) -> void:
		t += d
		var y := maxf(dry.y, game.flood_now - 0.36 + 0.05 * sin(t * 1.7))
		if sailing and way:
			var to: Vector3 = way[0] - position
			to.y = 0.0
			speed = move_toward(speed, 6.5, 2.2 * d)
			var want := atan2(-to.x, -to.z)
			yaw = rotate_toward(yaw, want, 1.2 * d)
			position += Vector3(-sin(yaw), 0, -cos(yaw)) * speed * clampf(1.2 - absf(wrapf(want - yaw, -PI, PI)), 0.1, 1.0) * d
			if to.length() < 5.0 and way.size() > 1:
				way.pop_front()
		position.y = y
		rotation = Vector3(0.03 * sin(t * 1.3), yaw, 0.04 * sin(t * 1.1 + 1.0)) if game.flood_now > 0.5 else Vector3(0, yaw, 0)


## Something big and full of water, waiting to be knocked over.
class Vessel extends RigidBody3D:
	var game: Node3D
	var radius := 3.0
	var tall := 8.0
	var full := true
	var t := 0.0
	var water: Node3D

	func topple(way: Vector3) -> void:
		full = false
		freeze = false
		sleeping = false
		linear_velocity = way * 3.4 + Vector3.UP * 1.5
		angular_velocity = Vector3.UP.cross(way).normalized() * 2.9
		Yard.did("topple")
		if water:
			water.visible = false
		for k in 6:
			Marks.burst(game, global_position + way * (2.0 + 2.2 * k) + Vector3.UP * (tall * 0.5 / (1 + k)), "splash", 4.0)
		Marks.wave(game, global_position + way * 5.0 + Vector3.UP * 0.2, 13.0, 1.1, Color(0.6, 0.85, 1.0), 1.4)

	func _physics_process(d: float) -> void:
		if full:
			return
		t += d
		if t < 0.9:
			apply_central_force(Vector3.ZERO)
		if t > 5.0 and not freeze:
			freeze = true
