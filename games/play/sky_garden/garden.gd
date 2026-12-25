extends RefCounted
## WHAT MAKES IT A GARDEN: the hut of the old gardener, beds of vegetables, a windmill that stands still, banners that show the branches,
## loose pots and crates, and what lies about on the temple island.

const Make := preload("res://kit/items_make.gd")
const Items := preload("res://kit/items.gd")
const Marks := preload("res://kit/marks.gd")
const Look := preload("res://kit/look.gd")
const UP := Vector3.UP
const CLOTH := "shader_type spatial; render_mode cull_disabled;
uniform vec3 tone : source_color; uniform vec3 trim : source_color; uniform float beat = 1.0;
void vertex() { float k = UV.x; float w = sin(TIME * 4.2 * beat - k * 5.0 + UV.y * 0.8) * 0.16 * k + sin(TIME * 7.1 * beat - k * 9.0) * 0.05 * k; VERTEX.z += w; VERTEX.y -= 0.12 * k * k; NORMAL = normalize(vec3(-cos(TIME * 4.2 * beat - k * 5.0) * 0.5 * k, 0.0, 1.0)); }
void fragment() { vec2 p = (UV - vec2(0.42, 0.5)) * vec2(1.75, 1.0); float a = atan(p.y, p.x); float l = length(p); float s = abs(fract((a / 6.2832) + l * 2.4) - 0.5);
 vec3 c = tone; c = mix(c, trim, step(l, 0.34) * smoothstep(0.17, 0.13, s)); c = mix(c, trim, max(step(UV.y, 0.07), step(0.93, UV.y)));
 ALBEDO = c * (0.86 + 0.14 * NORMAL.z); BACKLIGHT = tone * 0.35; ROUGHNESS = 0.9; }"


## A tall pole with a cloth in the colour of a seal.
static func banner(g, at: Vector3, tone: Color, yaw := 0.0) -> void:
	var s := CylinderShape3D.new()
	s.radius = 0.14
	s.height = 3.0
	g.place.shape(s, Transform3D(Basis(), at + UP * 1.5))
	if Make.blind:
		return
	var m := Make.new()
	m.color = Color("7a4f2c")
	m.tube("wood", Vector3.ZERO, Vector3(0, 4.3, 0), 0.075, 10, 0.055)
	m.color = Color("9a9184")
	m.turned("stone", Vector3(0, -0.1, 0), [[0.36, 0], [0.34, 0.2], [0.2, 0.34], [0, 0.36]], 9, true)
	m.color = Color("f2b526")
	m.ball("gold", Vector3(0, 4.38, 0), 0.13, 1.0, 12)
	var n := m.node()
	g.add_child(n)
	n.global_position = at
	var c := MeshInstance3D.new()
	var q := QuadMesh.new()
	q.size = Vector2(1.75, 1.0)
	q.center_offset = Vector3(0.9, 0, 0)
	q.subdivide_width = 14
	q.subdivide_depth = 3
	c.mesh = q
	var x := ShaderMaterial.new()
	x.shader = Shader.new()
	x.shader.code = CLOTH
	x.set_shader_parameter("tone", tone)
	x.set_shader_parameter("trim", Color("fff6e0"))
	c.material_override = x
	g.add_child(c)
	c.global_position = at + UP * 3.65
	c.rotation.y = yaw


## The first island: a hut, somebody who knows what is wanted, a sign.
static func start(g, isle, to: Vector3) -> void:
	var d := Vector3(to.x - isle.at.x, 0, to.z - isle.at.z).normalized()
	var at: Vector3 = isle.on(d.rotated(UP, 1.08 * g.flip) * isle.r * 0.74)
	isle.keep(at, 3.3)
	isle.keep(isle.on(-d * 5.0), 3.2)  # the camera looks from there at the start
	var home := "medieval_hexagon/building_home_%s_%s" % ["ab"[g.r.randi() % 2], ["blue", "red", "green", "yellow"][g.r.randi() % 4]]
	g.isles.grow(home, at - UP * 0.1, atan2(isle.at.x - at.x, isle.at.z - at.z), 4.6, "box")
	var p: Vector3 = isle.on(d.rotated(UP, -0.75 * g.flip) * 2.9)
	isle.keep(p, 1.2)
	var back: Vector3 = isle.at - d * 2.0 - p
	Items.person(g, p, {"model": "ultimatemodularcharacters/farmer", "tall": 1.7, "title": "Old gardener", "name": "old gardener", "turn": atan2(-back.x, -back.z),
		"says": [["The storm bird keeps all the wind up in its tower. Our gardens are drying out.", "Three wind seals open the temple stair. One of them only the great bird can reach. It never says no to a berry stew!"], ["Falling hurts, but the camp stones remember you."]]})
	loose(g, isle, 3)


## Pots and crates that stand about. They break, tip, roll and sometimes hold something.
static func loose(g, isle, n: int) -> void:
	var r: RandomNumberGenerator = g.r
	for k in n:
		for tries in 14:
			var a := r.randf() * TAU
			var at: Vector3 = isle.on(Vector3(sin(a), 0, cos(a)) * isle.r * r.randf_range(0.3, 0.72))
			if not isle.open_at(at, 0.55):
				continue
			isle.keep(at, 0.7)
			var luck := r.randf()
			if luck < 0.62:
				Items.pot(g, at + UP * 0.03, {"holds": ["heart"] if r.randf() < 0.35 else [["coin", 3]], "quiet": true, "known": false, "turn": r.randf() * TAU})
			else:
				Items.crate(g, at + UP * 0.03, {"size": 0.8, "quiet": true, "known": false, "turn": r.randf() * TAU})
			break


## Vegetables in rows behind a low fence. Only seen.
static func beds(g, isle, at: Vector3, yaw: float) -> void:
	isle.keep(at, 3.4)
	if Make.blind:
		return
	var q: RandomNumberGenerator = g.isles.q
	var turn := Basis(UP, yaw)
	var kinds := [["ultimatecrops/lettuce_4", 0.3], ["ultimatecrops/carrot_4", 0.42], ["ultimatecrops/corn_4", 1.7], ["ultimatecrops/beet_4", 0.42], ["ultimatecrops/bamboo_3", 2.2]]
	var m := Make.new()
	for row in 4:
		var z := -1.65 + row * 1.1
		m.color = Color("6b4630").lightened(0.05 * (row % 2))
		m.turned("cloth", Transform3D(turn * Basis(Vector3.BACK, PI / 2), at + turn * Vector3(2.0, -0.13, z)), [[0.0, 0], [0.4, 0.1], [0.42, 3.9], [0.0, 4.0]], 9, true)
		var k: Array = kinds[(row + q.randi() % 2) % 4]
		for i in 7:
			var p: Vector3 = at + turn * Vector3(-1.7 + i * 0.57 + q.randf_range(-0.05, 0.05), 0.24, z + q.randf_range(-0.06, 0.06))
			g.isles.grow(k[0], p, q.randf() * TAU, k[1] * q.randf_range(0.85, 1.15), "none")
	m.color = Color("8a5e38")
	for side in 4:
		var bb := turn * Basis(UP, PI / 2 * side)
		for i in 5:
			var p: Vector3 = isle.on(at + bb * Vector3(-2.3 + i * 1.15, 0, 2.45) - isle.at)
			m.tube("wood", p - UP * 0.1, p + UP * 0.62, 0.055, 7)
			if i < 4 and not (side == 0 and i == 1):
				var e: Vector3 = isle.on(at + bb * Vector3(-2.3 + (i + 1) * 1.15, 0, 2.45) - isle.at)
				m.tube("wood", p + UP * 0.48, e + UP * 0.48, 0.035, 6)
				m.tube("wood", p + UP * 0.24, e + UP * 0.24, 0.035, 6)
	var n := m.node()
	g.add_child(n)
	n.global_transform = Transform3D.IDENTITY


static func mill(g, isle, at: Vector3) -> void:
	isle.keep(at, 3.6)
	var d: Vector3 = isle.at - at
	g.isles.grow("medieval_hexagon/building_windmill_%s" % ["blue", "red", "green", "yellow"][g.r.randi() % 4], at - UP * 0.1, atan2(d.x, d.z), 8.5, "none")
	var s := CylinderShape3D.new()
	s.radius = 2.0
	s.height = 7.0
	g.place.shape(s, Transform3D(Basis(), at + UP * 3.5))


## The temple island: a star of brass in the floor, blue fires at the head of the stair, drums of fallen columns that roll.
static func temple(g, isle, foot: Vector3) -> void:
	var r: RandomNumberGenerator = g.r
	for k in 4:
		for tries in 20:
			var a := r.randf() * TAU
			var at: Vector3 = isle.on(Vector3(sin(a), 0, cos(a)) * isle.r * r.randf_range(0.5, 0.86))
			if not isle.open_at(at, 0.9):
				continue
			isle.keep(at, 1.0)
			var b := RigidBody3D.new()
			b.mass = 45.0
			b.collision_layer = 8
			b.collision_mask = 1 | 2 | 8
			b.linear_damp = 0.5
			b.angular_damp = 1.2
			var s := CollisionShape3D.new()
			s.shape = CylinderShape3D.new()
			s.shape.radius = 0.5
			s.shape.height = 0.9
			b.add_child(s)
			g.add_child(b)
			b.global_transform = Transform3D(Basis(UP, a) * Basis(Vector3.RIGHT, PI / 2), at + UP * 0.52)
			b.sleeping = true
			g.drums.append(b)
			if not Make.blind:
				b.add_child(Make.once("drum", func(m):
					m.color = Color("ddd2c0")
					m.turned("stone", Vector3(0, -0.45, 0), [[0.0, 0], [0.42, 0], [0.5, 0.07], [0.48, 0.45], [0.5, 0.83], [0.42, 0.9], [0.0, 0.9]], 16)
					m.color = Color("b0a48f")
					for i in 8:
						var c := TAU * i / 8
						m.tube("stone", Vector3(sin(c) * 0.485, -0.36, cos(c) * 0.485), Vector3(sin(c) * 0.485, 0.36, cos(c) * 0.485), 0.03, 5)))
			break
	for x in [-1.0, 1.0]:
		var p: Vector3 = isle.on(foot.rotated(UP, 0.17 * x) * (isle.r * 0.97))
		var s := CylinderShape3D.new()
		s.radius = 0.4
		s.height = 1.2
		g.place.shape(s, Transform3D(Basis(), p + UP * 0.6))
		if not Make.blind:
			var m := Make.new()
			m.color = Color("8d8274")
			m.turned("stone", Vector3.ZERO, [[0.45, 0], [0.45, 0.15], [0.26, 0.28], [0.22, 0.85], [0.5, 1.12], [0.52, 1.28], [0.4, 1.28], [0.3, 1.15], [0, 1.12]], 16)
			var n := m.node()
			g.add_child(n)
			n.global_position = p
			var f = Marks.flame(n, 1.0, Color(0.35, 0.65, 1.0))
			if f:
				f.position.y = 1.15
	if Make.blind:
		return
	var m := Make.new()
	var flat := Basis(Vector3.RIGHT, -PI / 2)
	m.color = Color("d9a63c")
	m.ring("gold", Vector3(0, 0.0, 0), 5.0, 0.07, 64)
	m.ring("gold", Vector3(0, 0.0, 0), 8.0, 0.06, 80)
	for i in 8:
		var a := TAU * i / 8
		var long_ := 3.0 if i % 2 == 0 else 1.9
		m.color = Color("d9a63c") if i % 2 == 0 else Color("4a7fb8")
		m.cut("gold" if i % 2 == 0 else "shiny", Transform3D(Basis(UP, a) * flat, Basis(UP, a) * Vector3(0, 0.0, -5.0)), PackedVector2Array([Vector2(-0.55, 0.0), Vector2(0.55, 0.0), Vector2(0.0, long_)]), 0.05, 0.01)
	var n := m.node()
	g.add_child(n)
	n.global_position = isle.at + UP * 0.015
