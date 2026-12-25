extends "res://yard/game.gd"
# a bare test of the harness: fetch the three balls, stay away from the red one
var hero: CharacterBody3D
var cam: Camera3D
var yaw := 0.0
var left := []
var foe: CharacterBody3D
var r: RandomNumberGenerator


func about() -> Dictionary:
	return {"title": "first", "manual": "", "buttons": {"a": "jump"}, "skills": [], "minutes": 2}


func box(p: Vector3, s: Vector3, c: Color) -> void:
	var b := StaticBody3D.new()
	var q := CollisionShape3D.new()
	q.shape = BoxShape3D.new()
	q.shape.size = s
	b.add_child(q)
	var m := MeshInstance3D.new()
	m.mesh = BoxMesh.new()
	m.mesh.size = s
	m.material_override = StandardMaterial3D.new()
	m.material_override.albedo_color = c
	b.add_child(m)
	b.position = p
	add_child(b)


func ball(at: Vector3, c: Color, big: float) -> MeshInstance3D:
	var m := MeshInstance3D.new()
	m.mesh = SphereMesh.new()
	m.mesh.radius = big
	m.mesh.height = 2 * big
	m.material_override = StandardMaterial3D.new()
	m.material_override.albedo_color = c
	m.position = at
	return m


func body(c: Color) -> CharacterBody3D:
	var b := CharacterBody3D.new()
	var q := CollisionShape3D.new()
	q.shape = CapsuleShape3D.new()
	q.shape.radius = 0.35
	q.shape.height = 1.7
	q.position.y = 0.85
	b.add_child(q)
	var m := MeshInstance3D.new()
	m.mesh = CapsuleMesh.new()
	m.mesh.radius = 0.35
	m.mesh.height = 1.7
	m.position.y = 0.85
	m.material_override = StandardMaterial3D.new()
	m.material_override.albedo_color = c
	b.add_child(m)
	return b


func build(q: RandomNumberGenerator) -> void:
	r = q
	box(Vector3(0, -0.5, 0), Vector3(40, 1, 40), Color(0.4, 0.6, 0.35))
	for i in 25:
		var s := Vector3(q.randf_range(1, 4), q.randf_range(0.6, 2.4), q.randf_range(1, 4))
		box(Vector3(q.randf_range(-18, 18), s.y / 2, q.randf_range(-18, 18)), s, Color.from_hsv(q.randf(), 0.4, 0.7))
	hero = body(Color(0.2, 0.3, 0.9))
	hero.position = Vector3(0, 3, 0)
	add_child(hero)
	foe = body(Color(0.9, 0.1, 0.1))
	foe.position = Vector3(12, 3, 12)
	add_child(foe)
	for i in 3:
		var b := ball(Vector3(q.randf_range(-17, 17), 3.2, q.randf_range(-17, 17)), Color(1, 0.85, 0.1), 0.35)
		add_child(b)
		left.append(b)
		Yard.thing(b, "ball", {"good": true, "size": Vector3.ONE * 0.7})
	Yard.thing(foe, "foe", {"hurts": true, "size": Vector3(0.7, 1.7, 0.7)})
	cam = Camera3D.new()
	add_child(cam)
	cam.current = true
	var sun := DirectionalLight3D.new()
	sun.rotation = Vector3(-0.9, 0.7, 0)
	sun.shadow_enabled = true
	add_child(sun)
	var e := WorldEnvironment.new()
	e.environment = Environment.new()
	e.environment.background_mode = Environment.BG_COLOR
	e.environment.background_color = Color(0.5, 0.7, 0.9)
	e.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	e.environment.ambient_light_color = Color(0.6, 0.65, 0.7)
	add_child(e)
	Yard.me = hero


func _physics_process(d: float) -> void:
	yaw -= Input.get_axis("look_left", "look_right") * 2.5 * d
	var s := Input.get_vector("left", "right", "forward", "back")
	var way := Vector3(s.x, 0, s.y).rotated(Vector3.UP, yaw) * 6.0
	hero.velocity.x = move_toward(hero.velocity.x, way.x, 40 * d)
	hero.velocity.z = move_toward(hero.velocity.z, way.z, 40 * d)
	hero.velocity.y -= 24 * d
	if hero.is_on_floor() and Input.is_action_just_pressed("a"):
		hero.velocity.y = 11
	hero.move_and_slide()
	var to := hero.global_position - foe.global_position
	foe.velocity = Vector3(to.x, 0, to.z).normalized() * 3.0 + Vector3(0, foe.velocity.y - 24 * d, 0)
	foe.move_and_slide()
	if to.length() < 1.0:
		Yard.hurt(0.02, "touched the red one")
		if Yard.health <= 0:
			Yard.died("the red one")
			hero.position = Vector3(0, 3, 0)
	for b in left.duplicate():
		if b.global_position.distance_to(hero.global_position + Vector3(0, 0.9, 0)) < 1.0:
			left.erase(b)
			b.queue_free()
			Yard.gain(1.0 / 3, "a ball")
	if left.is_empty():
		Yard.over(true)
	cam.global_position = hero.global_position + Vector3(0, 3, 6).rotated(Vector3.UP, yaw)
	cam.look_at(hero.global_position + Vector3(0, 1.4, 0))


func wants() -> Array:
	var near := left.duplicate()
	near.sort_custom(func(a, b): return a.global_position.distance_to(hero.global_position) < b.global_position.distance_to(hero.global_position))
	return near.map(func(b): return {"what": "ball %d" % b.get_instance_id(), "verb": "take", "at": b, "radius": 0.5})
