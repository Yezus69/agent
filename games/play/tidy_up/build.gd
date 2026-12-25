extends RefCounted
## Faces gathered by material and drawn as one mesh; models of the library put down by id. Without pictures nothing is drawn, all sizes stay the same.

const UP := Vector3.UP
static var seen := DisplayServer.get_name() != "headless"
static var stuffs := {}
static var life := -1

var heaps := {}


## A material: "wood/warm_wood_planks" with metres per repeat and a tint, or a plain paint "#d8c8b0" with roughness and metal.
static func mat(id: String, metres := 2.0, tint := Color.WHITE, rough := -1.0) -> Material:
	if life != Yard.life:
		life = Yard.life
		stuffs = {}
	var k := "%s|%.2f|%s|%.2f" % [id, metres, tint.to_html(), rough]
	if stuffs.has(k):
		return stuffs[k]
	var m: StandardMaterial3D
	if not seen:
		m = StandardMaterial3D.new()
	elif id.begins_with("#"):
		m = StandardMaterial3D.new()
		m.albedo_color = Color(id) * tint
		m.roughness = 0.6 if rough < 0 else rough
		m.metallic_specular = 0.4
	else:
		m = Lib.surface(id, null, metres).duplicate()
		m.uv1_triplanar = false
		m.uv1_world_triplanar = false
		m.uv1_scale = Vector3.ONE / metres
		m.albedo_color = tint
		if rough >= 0.0:
			m.roughness_texture = null
			m.roughness = rough
			m.metallic_texture = null
			m.metallic = 0.0
	m.vertex_color_use_as_albedo = true
	stuffs[k] = m
	return m


static func metal(c: Color, rough := 0.35) -> Material:
	var m: StandardMaterial3D = mat("#" + c.to_html(false), 1.0, Color.WHITE, rough)
	m.metallic = 0.75
	return m


static func glass() -> Material:
	if life != Yard.life or not stuffs.has("glass"):
		mat("#ffffff")
		var m := StandardMaterial3D.new()
		m.albedo_color = Color(0.8, 0.9, 1.0, 0.1)
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.roughness = 0.05
		m.metallic_specular = 0.8
		stuffs["glass"] = m
	return stuffs["glass"]


static func glow(c: Color, power := 1.5) -> Material:
	var k := "glow%s%.1f" % [c.to_html(), power]
	mat("#ffffff")
	if not stuffs.has(k):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.emission_enabled = true
		m.emission = c
		m.emission_energy_multiplier = power
		stuffs[k] = m
	return stuffs[k]


class Heap:
	var v := PackedVector3Array()
	var n := PackedVector3Array()
	var t := PackedFloat32Array()
	var u := PackedVector2Array()
	var c := PackedColorArray()
	var i := PackedInt32Array()
	var m: Material


var cut := 0.0  # above 0: a new piece for every square this wide, so that what is behind you is not drawn


func _heap(m: Material, at: Vector3) -> Heap:
	var k: Variant = m if cut <= 0.0 else [m, floori(at.x / cut), floori(at.y / 2.9 + 0.1), floori(at.z / cut)]
	if not heaps.has(k):
		var h := Heap.new()
		h.m = m
		heaps[k] = h
	return heaps[k]


## Four corners seen from the front: lower left, lower right, upper right, upper left; how light the lower and the upper edge are.
func quad(m: Material, a: Vector3, b: Vector3, c: Vector3, d: Vector3, low := 1.0, top := 1.0) -> void:
	if not seen:
		return
	var no := (b - a).cross(d - a)
	if no.length_squared() < 1e-12:
		no = (c - b).cross(a - b)
		if no.length_squared() < 1e-12:
			return
	no = no.normalized()
	var ta := Vector3.RIGHT if absf(no.y) > 0.95 else UP.cross(no).normalized()
	var bi := no.cross(ta)
	var h := _heap(m, (a + c) * 0.5)
	var k := h.v.size()
	for p in [a, b, c, d]:
		h.v.append(p)
		h.n.append(no)
		h.t.append_array([ta.x, ta.y, ta.z, 1.0])
		h.u.append(Vector2(p.dot(ta), -p.dot(bi)))
	var lo := Color(low, low, low)
	var hi := Color(top, top, top)
	h.c.append_array([lo, lo, hi, hi])
	h.i.append_array([k, k + 3, k + 2, k, k + 2, k + 1])


## at: the middle of its underside. skip: faces nobody sees, of "tblrfk" (top bottom left right front(-z) back(+z)).
func box(at: Vector3, s: Vector3, m: Material, skip := "", yaw := 0.0) -> void:
	if not seen:
		return
	var o := Basis(UP, yaw)
	var x := o.x * s.x * 0.5
	var z := o.z * s.z * 0.5
	var y := UP * s.y
	var p := [at - x - z, at + x - z, at + x + z, at - x + z]
	if "t" not in skip:
		quad(m, p[3] + y, p[2] + y, p[1] + y, p[0] + y)
	if "b" not in skip:
		quad(m, p[0], p[1], p[2], p[3], 0.75, 0.75)
	if "k" not in skip:
		quad(m, p[3], p[2], p[2] + y, p[3] + y, 0.92)
	if "f" not in skip:
		quad(m, p[1], p[0], p[0] + y, p[1] + y, 0.92)
	if "r" not in skip:
		quad(m, p[2], p[1], p[1] + y, p[2] + y, 0.92)
	if "l" not in skip:
		quad(m, p[0], p[3], p[3] + y, p[0] + y, 0.92)


## A round thing turned about the upright axis: [[radius, height], ...] from below.
func turned(at: Vector3, line: Array, m: Material, sides := 14, how := Basis()) -> void:
	if not seen:
		return
	for k in line.size() - 1:
		var p: Array = line[k]
		var q: Array = line[k + 1]
		var no := Vector2(q[1] - p[1], p[0] - q[0]).normalized()
		var h := _heap(m, at)
		var f := h.v.size()
		for s in sides + 1:
			var a := TAU * s / sides
			var d := Vector3(cos(a), 0, sin(a))
			for e in [p, q]:
				h.v.append(at + how * (d * e[0] + UP * e[1]))
				h.n.append(how * Vector3(d.x * no.x, no.y, d.z * no.x))
				var ta := how * Vector3(-d.z, 0, d.x)
				h.t.append_array([ta.x, ta.y, ta.z, 1.0])
				h.u.append(Vector2(a * maxf(p[0], q[0]), -e[1]))
				h.c.append(Color.WHITE)
		for s in sides:
			var j := f + 2 * s
			h.i.append_array([j, j + 3, j + 1, j, j + 2, j + 3])


func tube(a: Vector3, b: Vector3, r: float, m: Material, sides := 8) -> void:
	var d := b - a
	var l := d.length()
	if l < 0.0001:
		return
	d /= l
	var x := d.cross(Vector3.RIGHT if absf(d.x) < 0.9 else Vector3.BACK).normalized()
	turned(a, [[0.0, 0.0], [r, 0.0], [r, l], [0.0, l]], m, sides, Basis(x, d, x.cross(d)))


func ball(at: Vector3, r: float, m: Material, squash := 1.0, sides := 14) -> void:
	var o := []
	for i in 9:
		var a := -PI / 2 + PI * i / 8
		o.append([cos(a) * r, sin(a) * r * squash])
	turned(at, o, m, sides)


func empty() -> bool:
	return heaps.is_empty()


## Everything gathered so far as one node (or several, when cut is set), put under `parent`.
func pour(parent: Node3D, double := false) -> MeshInstance3D:
	var last: MeshInstance3D = null
	if cut > 0.0:
		for k in heaps:
			last = _node({k: heaps[k]}, double)
			parent.add_child(last)
	else:
		last = _node(heaps, double)
		parent.add_child(last)
	heaps = {}
	return last


func _node(some: Dictionary, double: bool) -> MeshInstance3D:
	var n := MeshInstance3D.new()
	if seen:
		var mesh := ArrayMesh.new()
		for k in some:
			var h: Heap = some[k]
			var a := []
			a.resize(Mesh.ARRAY_MAX)
			a[Mesh.ARRAY_VERTEX] = h.v
			a[Mesh.ARRAY_NORMAL] = h.n
			a[Mesh.ARRAY_TANGENT] = h.t
			a[Mesh.ARRAY_TEX_UV] = h.u
			a[Mesh.ARRAY_COLOR] = h.c
			a[Mesh.ARRAY_INDEX] = h.i
			mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
			mesh.surface_set_material(mesh.get_surface_count() - 1, h.m)
		n.mesh = mesh
	if double:
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_DOUBLE_SIDED
	return n


# ---- models of the library ------------------------------------------------------------------------------------------
static var entries := {}


static func entry(id: String) -> Dictionary:
	if not entries.has(id):
		var e: Array = Lib.find(id)
		if e.is_empty():
			push_error("no model " + id)
		entries[id] = e[0] if e else {"id": id, "size": [0.3, 0.3, 0.3]}
	return entries[id]


## How big it is when it is `tall` high (0: as it comes); wide > 0: scaled to that width instead.
static func size(id: String, tall := 0.0) -> Vector3:
	var e := entry(id)
	var s := Vector3(e.size[0], e.size[1], e.size[2])
	return s * (tall / maxf(e.get("body", s.y), 0.001)) if tall > 0.0 else s


## The thing itself (an empty node when nobody looks).
static func model(id: String, tall := 0.0) -> Node3D:
	return Lib.make(entry(id), tall) if seen else Node3D.new()
