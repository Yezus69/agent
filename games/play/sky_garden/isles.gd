extends RefCounted
## THE ISLANDS and the sky round them: their shape (the same with and without pictures), what grows on them, clouds, far islands, waterfalls.

const SHADER := preload("res://play/sky_garden/isle.gdshader")
const SEA := preload("res://play/sky_garden/cloudsea.gdshader")
const GRASS := preload("res://kit/place_grass.gdshader")
const FALL := preload("res://kit/place_fall.gdshader")
const Land := preload("res://kit/place_land.gd")
const Make := preload("res://kit/items_make.gd")
const UP := Vector3.UP
const UN := "ultimatenature/"
const FN := "forest_nature/"

const LOOKS := {
	"meadow": {"grass_a": "2c6a24", "grass_b": "8fbf3c", "rock_a": "6f6260", "rock_b": "cfb999", "path": "dcc08a", "root": "2c5a1c", "tip": "9ccc48",
		"trees": [FN + "tree_1_a_color1", FN + "tree_1_b_color1", FN + "tree_2_a_color1", FN + "tree_2_c_color1", FN + "tree_4_a_color1", FN + "tree_4_b_color1"], "tall": [4.5, 7.5],
		"bush": [FN + "bush_1_e_color1", FN + "bush_1_g_color1", FN + "bush_4_a_color1", FN + "bush_1_b_color1"], "petals": ["ffffff", "ffd84a", "ff7a6a", "8fb6ff"]},
	"autumn": {"grass_a": "86722a", "grass_b": "d8b548", "rock_a": "5f5054", "rock_b": "b89c86", "path": "cfa877", "root": "6a5a1c", "tip": "e8c45a",
		"trees": ["halloween_bits/tree_pine_orange_large", "halloween_bits/tree_pine_yellow_large", "halloween_bits/tree_pine_orange_medium", "halloween_bits/tree_pine_yellow_medium"], "tall": [4.5, 8.0],
		"bush": ["ultimatecrops/bushberries_4"], "petals": ["ff8a3a", "ffd84a", "d8483a", "fff0d0"]},
	"blossom": {"grass_a": "1f6a52", "grass_b": "7cc47a", "rock_a": "6a6488", "rock_b": "c4bad6", "path": "e4cfc0", "root": "1f5a48", "tip": "9ad890",
		"trees": ["own", "own", "cherry_blossom_tree/cherry_blossoms_7d8cb01c"], "tall": [4.0, 6.0], "leaf": ["ff9cc4", "ffc4dc", "f47fb0"],
		"bush": [FN + "bush_1_e_color1", FN + "bush_1_f_color1"], "petals": ["ffd0e4", "ff8fc0", "ffffff", "c8a0ff"]},
	"frost": {"grass_a": "6a8bb2", "grass_b": "a6c0d8", "rock_a": "46587a", "rock_b": "98aec8", "path": "8798ae", "root": "5f86a2", "tip": "a2c0d4",
		"trees": ["pine_tree/low_poly_pine_107e3eab", "pine_tree/low_poly_pine_107e3eab", "pine_tree/low_poly_pine_tree_3ca3558e"], "tall": [4.5, 8.0],
		"bush": [UN + "bush_snow_1", UN + "bush_snow_2"], "petals": ["8fd0ff", "ffffff", "ffd0e8", "b8a8ff"]},
}


class Isle:
	var name := ""
	var at := Vector3.ZERO  ## the middle of its top
	var r := 6.0
	var p := [0.0, 0.0, 0.0]
	var yaw := 0.0
	var root := 1.25  ## how deep it hangs, in radii
	var bare := 0.0
	var ways := []  ## worn paths, [from, to] in its own space
	var taken := []  ## [Vector2 in the world, radius] where nothing may grow
	var body: Node3D
	var swell := 0.0  ## its top is level, so that a plain hull can carry the body
	var firm := true

	func _init(name_: String, where: Vector3, radius: float, q: RandomNumberGenerator) -> void:
		name = name_
		at = where
		r = radius
		p = [q.randf() * TAU, q.randf() * TAU, q.randf() * TAU]

	## How far from its middle the edge is, in the direction a = atan2(x, z) of the world.
	func edge(a: float) -> float:
		a -= yaw
		return r * (1.0 + 0.07 * (1.0 + sin(2.0 * a + p[0])) + 0.045 * (1.0 + sin(3.0 * a + p[1])) + 0.025 * (1.0 + sin(5.0 * a + p[2])))

	func h(x: float, z: float) -> float:  # its own space
		var l := sqrt(x * x + z * z)
		var e := edge(atan2(x, z) + yaw)
		var k := clampf((l / e - 0.88) / 0.12, 0.0, 1.0)
		return swell * sin(x * 0.42 + p[0]) * cos(z * 0.37 + p[1]) * (1.0 - k) * smoothstep(0.0, 2.0, l)

	## The place on its top `inset` metres from the edge, toward a direction.
	func rim(way: Vector3, inset := 0.6) -> Vector3:
		var a := atan2(way.x, way.z)
		return on(Vector3(sin(a), 0, cos(a)) * (edge(a) - inset))

	## The ground at an offset from its middle.
	func on(off: Vector3) -> Vector3:
		var l := off.rotated(Vector3.UP, -yaw)
		return at + Vector3(off.x, h(l.x, l.z), off.z)

	func has(q: Vector3, more := 0.0) -> bool:
		var d := q - at
		return Vector2(d.x, d.z).length() < edge(atan2(d.x, d.z)) + more

	func path(a: Vector3, b: Vector3) -> void:
		ways.append([(a - at).rotated(Vector3.UP, -yaw), (b - at).rotated(Vector3.UP, -yaw)])

	func keep(q: Vector3, radius: float) -> void:
		taken.append([Vector2(q.x, q.z), radius])

	var seen_only := []  ## the same for what is only seen: it must never decide anything

	func open_at(q: Vector3, radius: float, looks := false) -> bool:
		var v := Vector2(q.x, q.z)
		for t in taken + seen_only if looks else taken:
			if v.distance_to(t[0]) < radius + t[1]:
				return false
		for w in ways:
			var a: Vector3 = at + w[0].rotated(Vector3.UP, yaw)
			var b: Vector3 = at + w[1].rotated(Vector3.UP, yaw)
			if Geometry2D.get_closest_point_to_segment(v, Vector2(a.x, a.z), Vector2(b.x, b.z)).distance_to(v) < radius + 0.9:
				return false
		return true


var place
var r: RandomNumberGenerator
var q: RandomNumberGenerator
var look := {}
var kind := ""
var seen := true
var mats := {}
var tufts := []
var puffs := []  # trees of our own
var blooms := []
var bloom_colors := PackedColorArray()


func _init(where, chance: RandomNumberGenerator, words: String) -> void:
	place = where
	r = chance
	q = place.q
	kind = words
	look = LOOKS[words]
	seen = place.seen


func c(k: String) -> Color:
	return Color(look[k])


static var known := {}


## A model of the library by its exact name, put down without touching the luck of the game.
func grow(id: String, at: Vector3, yaw: float, tall: float, how := "none") -> void:
	if id == "own":
		puffs.append([Transform3D(Basis(UP, yaw).scaled(Vector3.ONE * tall / 5.0), at), how == "trunk"])
		if how == "trunk":
			var c_ := CylinderShape3D.new()
			c_.radius = 0.3
			c_.height = tall * 0.7
			place.shape(c_, Transform3D(Basis(), at + UP * c_.height / 2))
		return
	if not known.has(id):
		var some: Array = Lib.find(id)
		if some.is_empty():
			push_error("the library has no " + id)
		known[id] = some[0] if some else {}
	if known[id].is_empty():
		return
	if how != "trunk":
		place.prop(known[id], at, yaw, tall, how)
		return
	# trees one can walk under stand alone, so that the camera can make them thin when they hide the runner
	var size: Vector3 = place.size_of(known[id], tall)
	var c := CylinderShape3D.new()
	c.radius = clampf(minf(size.x, size.z) * 0.08, 0.15, 0.5)
	c.height = maxf(size.y * 0.7, 1.0)
	place.shape(c, Transform3D(Basis(), at + UP * c.height / 2))
	if seen:
		var n: Node3D = Lib.make(known[id], tall)
		place.add_child(n)
		n.transform = Transform3D(Basis(UP, yaw), at) * n.transform


func rock_material(isle: Isle) -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = SHADER
	for k in ["grass_a", "grass_b", "rock_a", "rock_b"]:
		m.set_shader_parameter(k, c(k))
	m.set_shader_parameter("path_a", c("path"))
	m.set_shader_parameter("deep", isle.r * isle.root)
	m.set_shader_parameter("bare", isle.bare)
	var list := PackedVector4Array()
	for w in isle.ways.slice(0, 14):
		list.append(Vector4(w[0].x, w[0].z, w[1].x, w[1].z))
	list.resize(14)
	m.set_shader_parameter("ways", list)
	m.set_shader_parameter("n_ways", mini(14, isle.ways.size()))
	return m


## Corners and triangles of an island. fine: with the hanging root one sees, else the plain one bodies meet.
static func shell(isle: Isle, looks: RandomNumberGenerator) -> Array:
	var fine := true
	var around := clampi(int(isle.r * 4.5), 14, 48)
	var deep := isle.r * isle.root
	var rings := []
	for f in ([0.0, 0.25, 0.5, 0.72, 0.88, 0.96, 1.0] if fine else [0.0, 0.3, 0.6, 0.88, 1.0]):
		rings.append([f, 0.0])
	if fine:
		for f in [[1.004, 0.14], [1.003, 0.42], [0.985, 0.85], [0.90, 0.10 * deep + 0.8], [0.79, 0.22 * deep + 0.8], [0.66, 0.37 * deep + 0.7], [0.51, 0.53 * deep + 0.6], [0.36, 0.69 * deep + 0.4], [0.21, 0.84 * deep], [0.09, 0.97 * deep], [0.0, 1.06 * deep]]:
			rings.append(f)
	else:
		for f in [[1.03, 0.42], [0.92, 1.0], [0.55, 0.5 * deep], [0.0, 1.0 * deep]]:
			rings.append(f)
	var g: FastNoiseLite
	if fine:
		g = FastNoiseLite.new()
		g.seed = looks.randi() % 100000 if looks else 1
		g.frequency = 1.0
	var v := PackedVector3Array()
	var u := PackedVector2Array()
	var tops: int = 7 if fine else 5
	for k in rings.size():
		for i in around:
			var a := TAU * i / around
			var d := Vector3(sin(a), 0, cos(a))
			var e := isle.edge(a + isle.yaw)
			var f: float = rings[k][0]
			var down: float = rings[k][1]
			if k < tops:
				var x := d * e * f
				v.append(Vector3(x.x, isle.h(x.x, x.z), x.z))
				u.append(Vector2(a * e, 0.0))
			else:
				var out := e * f
				if fine and k > tops:
					var t := clampf(down / deep, 0.0, 1.0)
					var n1 := g.get_noise_3d(d.x * 1.7, down / isle.r * 1.6, d.z * 1.7)
					var n2 := g.get_noise_3d(d.x * 4.6 + 9.0, down / isle.r * 3.0, d.z * 4.6)
					out *= 1.0 + (0.42 * n1 + 0.24 * n2) * smoothstep(0.0, 0.25, t) * (1.0 if f > 0.05 else 0.0)
					down *= 1.0 + 0.55 * g.get_noise_2d(d.x * 1.9 + 4.0, d.z * 1.9) * smoothstep(0.1, 0.6, t)
				v.append(Vector3(d.x * out, -down, d.z * out))
				u.append(Vector2(a * e, down))
	var ix := PackedInt32Array()
	for k in rings.size() - 1:
		for i in around:
			var a := k * around + i
			var b := k * around + (i + 1) % around
			if k == 0:
				ix.append_array([b, b + around, a + around])
			elif k == rings.size() - 2:
				ix.append_array([a, b, a + around])
			else:
				ix.append_array([a, b, a + around, b, b + around, a + around])
	return [v, u, ix]


static func to_mesh(s: Array) -> ArrayMesh:
	var v: PackedVector3Array = s[0]
	var ix: PackedInt32Array = s[2]
	var no := PackedVector3Array()
	no.resize(v.size())
	for i in range(0, ix.size(), 3):
		var f := (v[ix[i + 2]] - v[ix[i]]).cross(v[ix[i + 1]] - v[ix[i]])
		for e in 3:
			no[ix[i + e]] += f
	for i in no.size():
		no[i] = no[i].normalized() if no[i].length() > 0 else Vector3.UP
	var a := []
	a.resize(Mesh.ARRAY_MAX)
	a[Mesh.ARRAY_VERTEX] = v
	a[Mesh.ARRAY_NORMAL] = no
	a[Mesh.ARRAY_TEX_UV] = s[1]
	a[Mesh.ARRAY_INDEX] = ix
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
	return m


## Puts the island into the world. moves: it will be turned or shifted by a script.
func raise(isle: Isle, moves := false) -> Node3D:
	var b: PhysicsBody3D
	if moves:
		b = AnimatableBody3D.new()
		b.sync_to_physics = false
	else:
		b = StaticBody3D.new()
	b.collision_layer = 1
	b.collision_mask = 0
	var pts := PackedVector3Array()
	var n := clampi(int(isle.r * 3.0), 12, 32)
	for k in n:
		var a := TAU * k / n
		var e := isle.edge(a + isle.yaw)
		pts.append(Vector3(sin(a) * e, 0, cos(a) * e))
		pts.append(Vector3(sin(a) * e, -0.6, cos(a) * e))
		pts.append(Vector3(sin(a) * e * 0.62, -0.42 * isle.r * isle.root, cos(a) * e * 0.62))
	pts.append(Vector3(0, -isle.r * isle.root, 0))
	var s := CollisionShape3D.new()
	s.shape = ConvexPolygonShape3D.new()
	s.shape.points = pts
	b.add_child(s)
	b.position = isle.at
	b.rotation.y = isle.yaw
	if isle.firm:
		b.add_to_group("firm")
	b.set_meta("isle", isle)
	place.add_child(b)
	isle.body = b
	if seen:
		var m := MeshInstance3D.new()
		m.mesh = to_mesh(shell(isle, q))
		m.material_override = rock_material(isle)
		b.add_child(m)
		if isle.r > 4.0:  # smaller rocks hang beside its root
			for k in 2 + int(isle.r / 4.0):
				var a := q.randf() * TAU
				var little := Isle.new("", Vector3.ZERO, isle.r * q.randf_range(0.16, 0.3), q)
				little.root = q.randf_range(1.8, 2.8)
				var lump := MeshInstance3D.new()
				lump.mesh = to_mesh(shell(little, q))
				lump.material_override = m.material_override
				var out := isle.edge(a) * q.randf_range(0.35, 0.8)
				lump.position = Vector3(sin(a) * out, -isle.r * isle.root * q.randf_range(0.2, 0.34) - 1.0, cos(a) * out)
				b.add_child(lump)
	return b


# ---- what grows ---------------------------------------------------------------------------------------------------------
## Trees and rocks at the rim (solid), then grass, bushes and flowers (only seen).
func plant(isle: Isle, trees: int, rocks: int, thick := 1.0) -> void:
	for k in trees * 5:
		if trees <= 0:
			break
		var a := r.randf() * TAU
		var l := isle.edge(a) * r.randf_range(0.62, 0.88)
		var at := isle.on(Vector3(sin(a) * l, 0, cos(a) * l))
		if not isle.open_at(at, 2.6):  # room for its crown beside the ways, so that it never hides the runner
			continue
		var tall := r.randf_range(look.tall[0], look.tall[1]) * clampf(isle.r / 9.0, 0.62, 1.0)
		grow(look.trees[r.randi() % look.trees.size()], at - Vector3(0, 0.08, 0), r.randf() * TAU, tall, "trunk")
		isle.keep(at, 1.5)
		trees -= 1
	for k in rocks * 4:
		if rocks <= 0:
			break
		var a := r.randf() * TAU
		var l := isle.edge(a) * r.randf_range(0.6, 0.9)
		var at := isle.on(Vector3(sin(a) * l, 0, cos(a) * l))
		if not isle.open_at(at, 1.1):
			continue
		var tall := r.randf_range(0.5, 1.15)
		grow("forest_nature/rock_1_%s_color1" % "abcdefghijkl"[r.randi() % 12], at - Vector3(0, 0.12, 0), r.randf() * TAU, tall, "box")
		isle.keep(at, 0.9)
		rocks -= 1
	if not seen:
		return
	var area := PI * isle.r * isle.r
	for k in int(area * 0.05 * thick) + 1:
		var a := q.randf() * TAU
		var l := isle.edge(a) * q.randf_range(0.5, 0.93)
		var at := isle.on(Vector3(sin(a) * l, 0, cos(a) * l))
		if isle.open_at(at, 0.8, true):
			grow(look.bush[q.randi() % look.bush.size()], at - Vector3(0, 0.05, 0), q.randf() * TAU, q.randf_range(0.45, 0.95), "none")
			isle.seen_only.append([Vector2(at.x, at.z), 0.6])
	for k in int(area * 6.5 * thick):
		var a := q.randf() * TAU
		var l := isle.edge(a) * sqrt(q.randf()) * 0.99
		var at := isle.on(Vector3(sin(a) * l, 0, cos(a) * l))
		if not isle.open_at(at, 0.05 + 0.25 * q.randf(), true):
			continue
		var tall := q.randf_range(0.16, 0.42)
		tufts.append(Transform3D(Basis(Vector3.UP, q.randf() * TAU).scaled(Vector3(q.randf_range(0.7, 1.0), tall, q.randf_range(0.7, 1.0))), at - Vector3(0, 0.02, 0)))
	for bed in int(area * 0.035 * thick) + 1:  # flowers stand together
		var a := q.randf() * TAU
		var l := isle.edge(a) * q.randf_range(0.3, 0.92)
		var mid := Vector3(sin(a) * l, 0, cos(a) * l)
		var tone := Color(look.petals[q.randi() % look.petals.size()])
		for k in 5 + q.randi() % 9:
			var off := mid + Vector3(q.randfn(0, 0.55), 0, q.randfn(0, 0.55))
			var at := isle.on(off)
			if isle.has(at, -0.25) and isle.open_at(at, 0.1, true):
				blooms.append(Transform3D(Basis(Vector3.UP, q.randf() * TAU).scaled(Vector3.ONE * q.randf_range(0.75, 1.25)), at))
				bloom_colors.append(tone.lerp(Color.WHITE, q.randf() * 0.25))


## A flower: stem, leaf, six petals, a yellow heart. Petals take the colour of the instance.
static func bloom() -> ArrayMesh:
	var v := PackedVector3Array()
	var co := PackedColorArray()
	var no := PackedVector3Array()
	var top := Vector3(0.03, 0.34, 0.02)
	var tri := func(a: Vector3, b: Vector3, d: Vector3, k: Color, n: Vector3):
		v.append_array([a, b, d])
		co.append_array([k, k, k])
		no.append_array([n, n, n])
	var green := Color(0.1, 0.0, 0.0)  # red channel under 0.2: a stem
	for s in [Vector3(0.012, 0, 0), Vector3(0, 0, 0.012)]:
		tri.call(-s, s, top + s, green, Vector3.UP)
		tri.call(-s, top + s, top - s, green, Vector3.UP)
	tri.call(Vector3(0.0, 0.05, 0), Vector3(0.10, 0.17, 0.03), Vector3(0.02, 0.11, 0.05), green, Vector3.UP)
	tri.call(Vector3(0.0, 0.04, 0), Vector3(-0.09, 0.14, -0.04), Vector3(-0.02, 0.09, -0.05), green, Vector3.UP)
	for i in 6:
		var a := TAU * i / 6
		var d := Vector3(sin(a), 0.22, cos(a))
		var e := Vector3(cos(a), 0, -sin(a)) * 0.045
		var white := Color(1, 1, 1)
		tri.call(top, top + d * 0.07 - e, top + d * 0.13, white, Vector3.UP)
		tri.call(top, top + d * 0.13, top + d * 0.07 + e, white, Vector3.UP)
	for i in 5:
		var a := TAU * i / 5
		var b := TAU * (i + 1) / 5
		tri.call(top + Vector3(0, 0.035, 0), top + Vector3(sin(a), 0.4, cos(a)) * 0.032, top + Vector3(sin(b), 0.4, cos(b)) * 0.032, Color(0.5, 0, 0), Vector3.UP)
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = v
	arr[Mesh.ARRAY_COLOR] = co
	arr[Mesh.ARRAY_NORMAL] = no
	var u := PackedVector2Array()
	for k in co:
		u.append(Vector2(k.r, 0))
	arr[Mesh.ARRAY_TEX_UV] = u
	arr[Mesh.ARRAY_COLOR] = null
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	return m


## All grass and flowers at once. Call it once at the end of build.
func finish() -> void:
	if not seen:
		return
	var m := ShaderMaterial.new()
	m.shader = GRASS
	m.set_shader_parameter("root", c("root"))
	m.set_shader_parameter("tip", c("tip"))
	m.set_shader_parameter("far", 60.0)
	place.many(Land.tuft(q), m, tufts, false, 62.0)
	var f := ShaderMaterial.new()
	f.shader = Shader.new()
	f.shader.code = "shader_type spatial; render_mode cull_disabled, shadows_disabled, specular_disabled;
uniform vec3 stem : source_color;
void vertex() { vec3 at = MODEL_MATRIX[3].xyz; float g = sin(TIME * 1.5 + at.x * 0.6 + at.z * 0.4) * 0.5 + sin(TIME * 3.3 + at.x * 1.7) * 0.2; VERTEX.xz += vec2(0.18, 0.1) * g * VERTEX.y; }
void fragment() { vec3 c = UV.x < 0.2 ? stem : UV.x < 0.7 ? vec3(1.0, 0.72, 0.1) : COLOR.rgb; ALBEDO = c; BACKLIGHT = c * 0.3; ROUGHNESS = 1.0; }"
	f.set_shader_parameter("stem", c("root").lightened(0.1))
	place.many(bloom(), f, blooms, false, 70.0, bloom_colors)
	for k in 3:  # trees of our own, five metres high: a bent trunk under heaps of blossom
		var list := []
		for i in puffs.size():
			if i % 3 == k:
				list.append(puffs[i])
		if list.is_empty():
			continue
		var t := Make.new()
		t.color = Color("6a4438")
		var lean := Vector3(0.25 - 0.2 * k, 0, 0.12 * k)
		t.tube("wood", Vector3(0, -0.1, 0), Vector3(0, 1.3, 0) + lean * 0.4, 0.26, 10, 0.19)
		t.tube("wood", Vector3(0, 1.25, 0) + lean * 0.4, Vector3(0, 2.6, 0) + lean, 0.19, 10, 0.13)
		for i in 4:
			var a := TAU * i / 4 + k
			t.tube("wood", Vector3(0, 1.9 + 0.15 * i, 0) + lean * 0.7, Vector3(sin(a) * 1.25, 3.0 + 0.12 * i, cos(a) * 1.25) + lean, 0.1, 7, 0.06)
		for i in 15:
			var a := TAU * i / 7.0 + 0.4 * k
			var l := (1.45 if i < 7 else 0.95 if i < 12 else 0.3) * q.randf_range(0.85, 1.15)
			var y := (3.05 if i < 7 else 3.95 if i < 12 else 4.55) + q.randf_range(-0.2, 0.2)
			t.color = Color(look.leaf[(i + k) % 3]).lerp(Color.WHITE, 0.12 * (y - 3.0))
			t.ball("cloth", Vector3(sin(a) * l, y, cos(a) * l) + lean, q.randf_range(0.72, 1.0), 0.8, 14)
		var mesh_ := t.mesh()
		place.many(mesh_, null, list.filter(func(e): return not e[1]).map(func(e): return e[0]), true, 0.0)
		for e in list:
			if e[1]:
				var n := MeshInstance3D.new()
				n.mesh = mesh_
				place.add_child(n)
				n.transform = e[0]


# ---- the sky round them ------------------------------------------------------------------------------------------------------
## Clouds below and between, islands far away, birds. Only seen, never met.
func surroundings(middle: Vector3, low: float, inner: float, light: Node3D, dark := false) -> Node3D:
	if not seen:
		return null
	var sea := MeshInstance3D.new()
	var disc := PlaneMesh.new()
	disc.size = Vector2(1500, 1500)
	sea.mesh = disc
	var m := ShaderMaterial.new()
	m.shader = SEA
	m.render_priority = -60
	sea.material_override = m
	var env: Environment = preload("res://kit/look.gd").here.env
	if env and env.fog_enabled:
		m.set_shader_parameter("haze", env.fog_light_color.lerp(Color.WHITE, 0.12))
	sea.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	sea.position = Vector3(middle.x, low, middle.z)
	sea.extra_cull_margin = 1000.0
	place.add_child(sea)
	if light:
		var d := -light.global_basis.z if light.is_inside_tree() else Vector3(0.3, -0.7, 0.4)
		m.set_shader_parameter("sun", Vector2(-d.x, -d.z).normalized())
	for k in 15:  # far islands, some with a tree or a tower
		var a := TAU * (k + q.randf() * 0.7) / 15
		var l := inner + q.randf_range(45.0, 130.0)
		var one := Isle.new("", middle + Vector3(sin(a) * l, q.randf_range(-16.0, 34.0), cos(a) * l), q.randf_range(5.0, 15.0), q)
		one.root = q.randf_range(1.0, 1.7)
		var n := MeshInstance3D.new()
		n.mesh = to_mesh(shell(one, q))
		n.material_override = rock_material(one)
		n.position = one.at
		n.rotation.y = q.randf() * TAU
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		place.add_child(n)
		for t in 2 + q.randi() % 4:
			var b := q.randf() * TAU
			grow(look.trees[q.randi() % look.trees.size()], one.at + Vector3(sin(b), 0, cos(b)) * one.r * q.randf_range(0.1, 0.8) - Vector3(0, 0.1, 0), q.randf() * TAU, q.randf_range(5.0, 9.0), "none")
		if q.randf() < 0.45:
			water(one, Vector3(sin(a), 0, cos(a)) * -1.0, q.randf_range(2.0, 4.0), q.randf_range(14.0, 26.0))
	var clouds := ["medieval_hexagon/cloud_big", "medieval_hexagon/cloud_small", "cloud/cartoon_cloud_f31be548", "cloud/cloud_0cb4862e"]
	for k in 34:
		var a := q.randf() * TAU
		var l := inner * q.randf_range(0.75, 2.2)
		var y := q.randf_range(-15.0, -7.0) if k % 2 else q.randf_range(24.0, 52.0)
		grow(clouds[q.randi() % clouds.size()], middle + Vector3(sin(a) * l, y, cos(a) * l), q.randf() * TAU, q.randf_range(3.5, 8.5), "none")
	return sea


## Water that runs over the edge into the clouds.
func water(isle: Isle, way: Vector3, wide := 1.6, down := 18.0) -> void:
	if not seen:
		return
	way = Vector3(way.x, 0, way.z).normalized()
	var top := isle.rim(way, 0.35) + Vector3(0, 0.07, 0)
	var m := ShaderMaterial.new()
	m.shader = FALL
	m.set_shader_parameter("tone", Color(0.62, 0.84, 0.95))
	var side := way.cross(Vector3.UP).normalized() * wide / 2
	for layer in 2:
		var v := PackedVector3Array()
		var u := PackedVector2Array()
		var w := PackedVector2Array()
		var no := PackedVector3Array()
		var ix := PackedInt32Array()
		var n := 12
		for i in n + 1:
			var t := float(i) / n
			var at := top + way * (-0.3 + (1.3 + 0.4 * layer) * sqrt(t)) - Vector3(0, down * t * t * 0.6 + down * t * 0.4, 0)
			var broad := (0.8 + 0.7 * t) * (1.0 - 0.55 * smoothstep(0.75, 1.0, t))
			for e in 2:
				v.append(at + side * (1.0 - 2.0 * e) * broad)
				u.append(Vector2(e * wide * 0.35 + layer * 3.1, t * down * 0.35))
				w.append(Vector2(e, t))
				no.append(way)
			if i > 0:
				var k := i * 2
				ix.append_array([k - 2, k - 1, k + 1, k - 2, k + 1, k])
		var a := []
		a.resize(Mesh.ARRAY_MAX)
		a[Mesh.ARRAY_VERTEX] = v
		a[Mesh.ARRAY_NORMAL] = no
		a[Mesh.ARRAY_TEX_UV] = u
		a[Mesh.ARRAY_TEX_UV2] = w
		a[Mesh.ARRAY_INDEX] = ix
		var am := ArrayMesh.new()
		am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
		am.surface_set_material(0, m)
		var o := MeshInstance3D.new()
		o.mesh = am
		o.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		place.add_child(o)
