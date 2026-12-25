extends RefCounted
## The joiner's bench: boxes with soft edges, plates, tubes and turned shapes of real stuffs, gathered into one mesh per call of node().
## Without pictures nothing is built. Everything is measured in metres; the pattern of a stuff runs in metres too.

static var seen := DisplayServer.get_name() != "headless"
static var kept := {}  # stuffs of this life, by name

var parts := {}  # stuff -> [vertices, normals, tangents, uvs, indices]
var base := Transform3D.IDENTITY  # moves everything that follows
var grain := false  # true: the pattern runs upright


# ---- stuffs --------------------------------------------------------------------------------------------------------
static func clean() -> void:
	kept.clear()


## A surface of the library, one repeat every `metres`, tinted.
static func stuff(id: String, metres := 1.0, tint := Color.WHITE, rough := -1.0) -> Material:
	var key := "%s|%.2f|%s|%.2f" % [id, metres, tint.to_html(), rough]
	if kept.has(key):
		return kept[key]
	var m: StandardMaterial3D
	if seen:
		m = Lib.surface(id, null, metres).duplicate()
		m.uv1_triplanar = false
		m.uv1_world_triplanar = false
		m.uv1_scale = Vector3.ONE / metres
		m.albedo_color = tint
		if rough >= 0.0:
			m.roughness = rough
			if rough < 0.5:
				m.roughness_texture = null
	else:
		m = StandardMaterial3D.new()
	kept[key] = m
	return m


static func paint(c: Color, rough := 0.5, metal := 0.0) -> StandardMaterial3D:
	var key := "paint|%s|%.2f|%.2f" % [c.to_html(), rough, metal]
	if not kept.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.roughness = rough
		m.metallic = metal
		if c.a < 1.0:
			m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		kept[key] = m
	return kept[key]


static func shine(c: Color, power := 1.0) -> StandardMaterial3D:
	var key := "shine|%s|%.2f" % [c.to_html(), power]
	if not kept.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.emission_enabled = true
		m.emission = c
		m.emission_energy_multiplier = power
		kept[key] = m
	return kept[key]


static func pane(c := Color(0.8, 0.9, 0.95, 0.12)) -> StandardMaterial3D:
	var key := "pane|%s" % c.to_html()
	if not kept.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.roughness = 0.05
		m.metallic_specular = 0.7
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
		kept[key] = m
	return kept[key]


# ---- shapes --------------------------------------------------------------------------------------------------------
func _of(m: Material) -> Array:
	if not parts.has(m):
		parts[m] = [PackedVector3Array(), PackedVector3Array(), PackedFloat32Array(), PackedVector2Array(), PackedInt32Array()]
	return parts[m]


## A box around its middle (a Vector3 or a whole Transform3D). soft: how round its edges are.
func box(m: Material, at, size: Vector3, soft := 0.004, slide := Vector2.INF) -> void:
	if not seen:
		return
	var t: Transform3D = base * (at if at is Transform3D else Transform3D(Basis.IDENTITY, at))
	var p := _of(m)
	var o: int = p[0].size()
	var h := size * 0.5
	var b := minf(soft, minf(h.x, minf(h.y, h.z)) * 0.6)
	if slide == Vector2.INF:
		var q := t.origin
		slide = Vector2(fposmod(q.x * 3.17 + q.y * 1.37 + q.z * 5.11, 7.0), fposmod(q.x * 2.71 + q.z * 1.93 + q.y * 4.7, 5.0))
	# three points in every corner, one for each side that meets there
	for sx: float in [-1.0, 1.0]:
		for sy: float in [-1.0, 1.0]:
			for sz: float in [-1.0, 1.0]:
				var c := Vector3(sx * h.x, sy * h.y, sz * h.z)
				for a in 3:
					var v := c
					var n := Vector3.ZERO
					var u: Vector2
					var tan: Vector3
					if a == 0:
						v -= Vector3(0, sy * b, sz * b)
						n.x = sx
						u = Vector2(v.z, -v.y)
						tan = Vector3(0, 0, 1)
					elif a == 1:
						v -= Vector3(sx * b, 0, sz * b)
						n.y = sy
						u = Vector2(v.x, v.z)
						tan = Vector3(1, 0, 0)
					else:
						v -= Vector3(sx * b, sy * b, 0)
						n.z = sz
						u = Vector2(v.x, -v.y)
						tan = Vector3(1, 0, 0)
					if grain:
						u = Vector2(u.y, u.x)
					p[0].append(t * v)
					p[1].append((t.basis * n).normalized())
					tan = (t.basis * tan).normalized()
					p[2].append_array([tan.x, tan.y, tan.z, 1.0])
					p[3].append(u + slide)
	var id := func(sx: int, sy: int, sz: int, a: int) -> int: return o + (sx * 4 + sy * 2 + sz) * 3 + a
	# sides
	for s in 2:
		_quad(p, id.call(s, 0, 0, 0), id.call(s, 0, 1, 0), id.call(s, 1, 1, 0), id.call(s, 1, 0, 0))
		_quad(p, id.call(0, s, 0, 1), id.call(1, s, 0, 1), id.call(1, s, 1, 1), id.call(0, s, 1, 1))
		_quad(p, id.call(0, 0, s, 2), id.call(1, 0, s, 2), id.call(1, 1, s, 2), id.call(0, 1, s, 2))
	# edges
	for s in 2:
		for q in 2:
			_quad(p, id.call(s, q, 0, 0), id.call(s, q, 1, 0), id.call(s, q, 1, 1), id.call(s, q, 0, 1))
			_quad(p, id.call(s, 0, q, 0), id.call(s, 1, q, 0), id.call(s, 1, q, 2), id.call(s, 0, q, 2))
			_quad(p, id.call(0, s, q, 1), id.call(1, s, q, 1), id.call(1, s, q, 2), id.call(0, s, q, 2))
	for x in 2:
		for y in 2:
			for z in 2:
				_tri(p, id.call(x, y, z, 0), id.call(x, y, z, 1), id.call(x, y, z, 2))


func _quad(p: Array, a: int, b: int, c: int, d: int) -> void:
	_tri(p, a, b, c)
	_tri(p, a, c, d)


func _tri(p: Array, a: int, b: int, c: int) -> void:
	var v: PackedVector3Array = p[0]
	var n: PackedVector3Array = p[1]
	if (v[b] - v[a]).cross(v[c] - v[a]).dot(n[a] + n[b] + n[c]) > 0.0:
		p[4].append_array([a, c, b])
	else:
		p[4].append_array([a, b, c])


## A flat plate of four corners in turn; the pattern follows the first side.
func plate(m: Material, a: Vector3, b: Vector3, c: Vector3, d: Vector3, slide := Vector2.INF) -> void:
	if not seen:
		return
	var p := _of(m)
	var o: int = p[0].size()
	var n := -(b - a).cross(c - a).normalized()
	var u := (b - a).normalized()
	var w := n.cross(u)
	var nn := (base.basis * n).normalized()
	var tt := (base.basis * u).normalized()
	for v: Vector3 in [a, b, c, d]:
		p[0].append(base * v)
		p[1].append(nn)
		p[2].append_array([tt.x, tt.y, tt.z, 1.0])
		var q := Vector2(v.dot(u), v.dot(w)) if slide == Vector2.INF else Vector2((v - a).dot(u), (v - a).dot(w)) + slide
		p[3].append(Vector2(q.y, q.x) if grain else q)
	p[4].append_array([o, o + 1, o + 2, o, o + 2, o + 3])


## A round bar along a line of points.
func tube(m: Material, line: Array, thick, sides := 10) -> void:
	if not seen:
		return
	var p := _of(m)
	var o: int = p[0].size()
	var long := 0.0
	var side := Vector3.ZERO
	for i in line.size():
		var way: Vector3 = (line[mini(i + 1, line.size() - 1)] - line[maxi(i - 1, 0)]).normalized()
		if side == Vector3.ZERO:
			side = way.cross(Vector3.UP if absf(way.y) < 0.9 else Vector3.RIGHT).normalized()
		side = (side - way * side.dot(way)).normalized()
		var up := side.cross(way)
		if i > 0:
			long += line[i].distance_to(line[i - 1])
		var r: float = thick[i] if thick is Array else thick
		for k in sides + 1:
			var a := TAU * k / sides
			var n := side * cos(a) + up * sin(a)
			p[0].append(base * (line[i] + n * r))
			p[1].append((base.basis * n).normalized())
			var t := (base.basis * way).normalized()
			p[2].append_array([t.x, t.y, t.z, 1.0])
			p[3].append(Vector2(long, a * r))
	for i in line.size() - 1:
		for k in sides:
			var a := o + i * (sides + 1) + k
			_quad(p, a, a + 1, a + sides + 2, a + sides + 1)
	for e in [0, line.size() - 1]:  # caps
		var c: int = p[0].size()
		var way: Vector3 = (line[1] - line[0]).normalized() * -1.0 if e == 0 else (line[-1] - line[-2]).normalized()
		for k in sides + 1:
			p[0].append(p[0][o + e * (sides + 1) + k])
			p[1].append((base.basis * way).normalized())
			p[2].append_array([1, 0, 0, 1])
			p[3].append(Vector2(cos(TAU * k / sides), sin(TAU * k / sides)) * 0.02)
		for k in range(1, sides - 1):
			_tri(p, c, c + k, c + k + 1)


## Turned on a lathe: [[radius, height], ...] from below up, around `at`. Sharp corners are kept where two points share a place.
func turned(m: Material, at, line: Array, sides := 20) -> void:
	if not seen:
		return
	var t: Transform3D = base * (at if at is Transform3D else Transform3D(Basis.IDENTITY, at))
	var p := _of(m)
	for i in line.size() - 1:
		var a := Vector2(line[i][0], line[i][1])
		var b := Vector2(line[i + 1][0], line[i + 1][1])
		if a.distance_to(b) < 0.00005:
			continue
		var before := Vector2(line[i - 1][0], line[i - 1][1]) if i > 0 else a
		var after := Vector2(line[i + 2][0], line[i + 2][1]) if i + 2 < line.size() else b
		var n0 := (b - a).normalized()
		var na := n0 if before.distance_to(a) < 0.00005 else (n0 + (a - before).normalized()).normalized()
		var nb := n0 if after.distance_to(b) < 0.00005 else (n0 + (after - b).normalized()).normalized()
		if na.dot(n0) < 0.5:
			na = n0
		if nb.dot(n0) < 0.5:
			nb = n0
		var o: int = p[0].size()
		for k in sides + 1:
			var w := TAU * k / sides
			var out := Vector3(cos(w), 0, sin(w))
			var tan := (t.basis * Vector3(-sin(w), 0, cos(w))).normalized()
			for q in [[a, na], [b, nb]]:
				p[0].append(t * (out * q[0].x + Vector3(0, q[0].y, 0)))
				p[1].append((t.basis * (out * q[1].y - Vector3(0, q[1].x, 0))).normalized())
				p[2].append_array([tan.x, tan.y, tan.z, 1.0])
				p[3].append(Vector2(w * maxf(a.x, 0.02), q[0].y + q[0].x))
		for k in sides:
			_quad(p, o + 2 * k, o + 2 * k + 2, o + 2 * k + 3, o + 2 * k + 1)


## All that was made so far as one thing to look at.
func node(shadow := true) -> MeshInstance3D:
	var out := MeshInstance3D.new()
	if not seen or parts.is_empty():
		return out
	var mesh := ArrayMesh.new()
	for m in parts:
		var p: Array = parts[m]
		if p[4].is_empty():
			continue
		var a := []
		a.resize(Mesh.ARRAY_MAX)
		a[Mesh.ARRAY_VERTEX] = p[0]
		a[Mesh.ARRAY_NORMAL] = p[1]
		a[Mesh.ARRAY_TANGENT] = p[2]
		a[Mesh.ARRAY_TEX_UV] = p[3]
		a[Mesh.ARRAY_INDEX] = p[4]
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
		mesh.surface_set_material(mesh.get_surface_count() - 1, m)
	out.mesh = mesh
	if not shadow:
		out.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parts = {}
	return out
