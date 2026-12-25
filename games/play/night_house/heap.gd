extends RefCounted
## A heap of faces: everything that goes into one becomes one mesh with one surface per stuff, cheap to draw.
## Nobody looks (no pictures): all calls do nothing.

static var blind := DisplayServer.get_name() == "headless"
var parts := {}  # stuff -> [points, normals, colours, uvs, corners]
var t := Transform3D.IDENTITY  # moves everything that follows


func _part(stuff: String) -> Array:
	if not parts.has(stuff):
		parts[stuff] = [PackedVector3Array(), PackedVector3Array(), PackedColorArray(), PackedVector2Array(), PackedInt32Array()]
	return parts[stuff]


## Four corners in a row around; n: where it looks.
func quad(stuff: String, a: Vector3, b: Vector3, c: Vector3, d: Vector3, n: Vector3, col := Color.WHITE, uv := Rect2(0, 0, 1, 1)) -> void:
	if blind:
		return
	var p := _part(stuff)
	var k: int = p[0].size()
	var nn := (t.basis * n).normalized()
	p[0].append_array(PackedVector3Array([t * a, t * b, t * c, t * d]))
	p[1].append_array(PackedVector3Array([nn, nn, nn, nn]))
	p[2].append_array(PackedColorArray([col, col, col, col]))
	p[3].append_array(PackedVector2Array([Vector2(uv.position.x, uv.end.y), uv.end, Vector2(uv.end.x, uv.position.y), uv.position]) if stuff != "web" else PackedVector2Array([Vector2.ZERO, Vector2(1, 0), Vector2(0.62, 0.62), Vector2(0, 1)]))
	if (b - a).cross(d - a).dot(n) > 0.0:
		p[4].append_array(PackedInt32Array([k, k + 2, k + 1, k, k + 3, k + 2]))
	else:
		p[4].append_array(PackedInt32Array([k, k + 1, k + 2, k, k + 2, k + 3]))


## A box; without: sides left out ("d" below, "u" above, "n" -z, "s" +z, "w" -x, "e" +x)
func box(stuff: String, middle: Vector3, size: Vector3, col := Color.WHITE, without := "") -> void:
	if blind:
		return
	var h := size / 2
	var a := middle - h
	var b := middle + h
	if not "u" in without:
		quad(stuff, Vector3(a.x, b.y, b.z), Vector3(b.x, b.y, b.z), Vector3(b.x, b.y, a.z), Vector3(a.x, b.y, a.z), Vector3.UP, col)
	if not "d" in without:
		quad(stuff, Vector3(a.x, a.y, b.z), Vector3(b.x, a.y, b.z), Vector3(b.x, a.y, a.z), Vector3(a.x, a.y, a.z), Vector3.DOWN, col)
	if not "s" in without:
		quad(stuff, Vector3(a.x, a.y, b.z), Vector3(b.x, a.y, b.z), Vector3(b.x, b.y, b.z), Vector3(a.x, b.y, b.z), Vector3.BACK, col)
	if not "n" in without:
		quad(stuff, Vector3(b.x, a.y, a.z), Vector3(a.x, a.y, a.z), Vector3(a.x, b.y, a.z), Vector3(b.x, b.y, a.z), Vector3.FORWARD, col)
	if not "e" in without:
		quad(stuff, Vector3(b.x, a.y, b.z), Vector3(b.x, a.y, a.z), Vector3(b.x, b.y, a.z), Vector3(b.x, b.y, b.z), Vector3.RIGHT, col)
	if not "w" in without:
		quad(stuff, Vector3(a.x, a.y, a.z), Vector3(a.x, a.y, b.z), Vector3(a.x, b.y, b.z), Vector3(a.x, b.y, a.z), Vector3.LEFT, col)


## A box with its edges taken off by e.
func block(stuff: String, middle: Vector3, size: Vector3, e := 0.01, col := Color.WHITE) -> void:
	if blind:
		return
	var h := size / 2
	for ax in 3:
		var u := (ax + 1) % 3
		var w := (ax + 2) % 3
		for s in [-1.0, 1.0]:
			var n := Vector3.ZERO
			n[ax] = s
			var c := []
			for q in [[-1, -1], [1, -1], [1, 1], [-1, 1]]:
				var v := Vector3.ZERO
				v[ax] = h[ax] * s
				v[u] = (h[u] - e) * q[0]
				v[w] = (h[w] - e) * q[1]
				c.append(middle + v)
			quad(stuff, c[0], c[1], c[2], c[3], n, col)
		for s in [-1.0, 1.0]:  # the four slanted edges along axis ax
			for q in [-1.0, 1.0]:
				var n := Vector3.ZERO
				n[u] = s
				n[w] = q
				var a := Vector3.ZERO
				a[u] = h[u] * s
				a[w] = (h[w] - e) * q
				var b := Vector3.ZERO
				b[u] = (h[u] - e) * s
				b[w] = h[w] * q
				var l := Vector3.ZERO
				l[ax] = h[ax] - e
				quad(stuff, middle + a - l, middle + a + l, middle + b + l, middle + b - l, n, col)


## A front with sunk panels in the plane z = at (looking to -z when way is -1): cells as [x0, y0, x1, y1].
func panels(stuff: String, x0: float, y0: float, x1: float, y1: float, at: float, way: float, cells: Array, deep := 0.014, col := Color.WHITE) -> void:
	if blind:
		return
	var n := Vector3(0, 0, way)
	var ys := [y0, y1]
	for c in cells:
		for y in [c[1], c[3]]:
			if y not in ys:
				ys.append(y)
	ys.sort()
	for i in ys.size() - 1:
		var a: float = ys[i]
		var b: float = ys[i + 1]
		var row := cells.filter(func(c): return c[1] <= a + 0.0001 and c[3] >= b - 0.0001)
		row.sort_custom(func(p, q): return p[0] < q[0])
		var x := x0
		for c in row + [[x1, 0, x1, 0]]:
			if c[0] > x + 0.0001:
				quad(stuff, Vector3(x, a, at), Vector3(c[0], a, at), Vector3(c[0], b, at), Vector3(x, b, at), n, col)
			x = c[2]
	for c in cells:
		var e := 0.028
		var z := at - way * deep
		var o := [Vector3(c[0], c[1], at), Vector3(c[2], c[1], at), Vector3(c[2], c[3], at), Vector3(c[0], c[3], at)]
		var i := [Vector3(c[0] + e, c[1] + e, z), Vector3(c[2] - e, c[1] + e, z), Vector3(c[2] - e, c[3] - e, z), Vector3(c[0] + e, c[3] - e, z)]
		var ns := [Vector3(0, 1, way), Vector3(-1, 0, way), Vector3(0, -1, way), Vector3(1, 0, way)]
		for k in 4:
			quad(stuff, o[k], o[(k + 1) % 4], i[(k + 1) % 4], i[k], ns[k], col)
		quad(stuff, i[0], i[1], i[2], i[3], n, col)


## Turned on a wheel around the upright axis: [[radius, height], ...] from below up.
func turned(stuff: String, foot: Vector3, line: Array, sides := 10, col := Color.WHITE, axis := Vector3.UP) -> void:
	if blind:
		return
	var p := _part(stuff)
	var up := axis.normalized()
	var x := up.cross(Vector3.RIGHT if absf(up.x) < 0.9 else Vector3.BACK).normalized()
	var z := up.cross(x)
	for i in line.size() - 1:
		var r0: float = line[i][0]
		var r1: float = line[i + 1][0]
		var y0: float = line[i][1]
		var y1: float = line[i + 1][1]
		var slope := Vector2(y1 - y0, r0 - r1).normalized()
		var k: int = p[0].size()
		for s in sides + 1:
			var a := TAU * s / sides
			var d := x * cos(a) + z * sin(a)
			var n := (t.basis * (d * slope.x + up * slope.y)).normalized()
			p[0].append(t * (foot + d * r0 + up * y0))
			p[0].append(t * (foot + d * r1 + up * y1))
			p[1].append(n)
			p[1].append(n)
			p[2].append(col)
			p[2].append(col)
			p[3].append(Vector2(float(s) / sides, y0))
			p[3].append(Vector2(float(s) / sides, y1))
		for s in sides:
			var q := k + 2 * s
			p[4].append_array(PackedInt32Array([q, q + 1, q + 2, q + 1, q + 3, q + 2]))


func ball(stuff: String, middle: Vector3, radius: float, col := Color.WHITE, sides := 10) -> void:
	var o := []
	for i in 7:
		var a := -PI / 2 + PI * i / 6
		o.append([cos(a) * radius, sin(a) * radius])
	turned(stuff, middle, o, sides, col)


func rod(stuff: String, a: Vector3, b: Vector3, radius: float, col := Color.WHITE, sides := 8) -> void:
	var l := a.distance_to(b)
	turned(stuff, a, [[0.0, 0.0], [radius, 0.0], [radius, l], [0.0, l]], sides, col, b - a)


func mesh(stuffs: Callable) -> ArrayMesh:
	var m := ArrayMesh.new()
	for k in parts:
		var p: Array = parts[k]
		if p[4].is_empty():
			continue
		var a := []
		a.resize(Mesh.ARRAY_MAX)
		a[Mesh.ARRAY_VERTEX] = p[0]
		a[Mesh.ARRAY_NORMAL] = p[1]
		a[Mesh.ARRAY_COLOR] = p[2]
		a[Mesh.ARRAY_TEX_UV] = p[3]
		a[Mesh.ARRAY_INDEX] = p[4]
		m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
		m.surface_set_material(m.get_surface_count() - 1, stuffs.call(k))
	return m


func node(stuffs: Callable) -> MeshInstance3D:
	var n := MeshInstance3D.new()
	if not blind:
		n.mesh = mesh(stuffs)
	return n
