extends Node3D
## Fast, deterministic chunked temple geometry & batched prop builder for Drowned Keys.
## Zero CPU texture resizing, zero shared-RNG side effects when rendered vs headless,
## and zero external dependencies on unfinished kit scripts.

const CHUNK := 24.0

var seen := DisplayServer.get_name() != "headless"
var frame := Transform3D()

var _mats := {}
var _heaps := {}
var _bodies := {}
var _props := {}
var _lamps := []
var _flames := []


class Heap:
	var m: Material
	var v := PackedVector3Array()
	var n := PackedVector3Array()
	var t := PackedFloat32Array()
	var u := PackedVector2Array()
	var c := PackedColorArray()
	var i := PackedInt32Array()


func surface(id_or_words: String, metres := 3.2) -> Material:
	var key := "%s|%.2f" % [id_or_words, metres]
	if _mats.has(key):
		return _mats[key]
	if not seen:
		var dummy := StandardMaterial3D.new()
		_mats[key] = dummy
		return dummy
	var m: StandardMaterial3D = Lib.surface(id_or_words, null, metres).duplicate()
	m.uv1_triplanar = false
	m.uv1_world_triplanar = false
	m.uv1_scale = Vector3.ONE / maxf(metres, 0.1)
	m.vertex_color_use_as_albedo = true
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	_mats[key] = m
	return m


func _mat(s) -> Material:
	return s if s is Material else surface(str(s))


func _heap(s, at: Vector3) -> Heap:
	var k := "%s|%d|%d|%d" % [s if s is String else str(s.get_instance_id()), floori(at.x / CHUNK), floori(at.y / CHUNK), floori(at.z / CHUNK)]
	if not _heaps.has(k):
		var h := Heap.new()
		h.m = _mat(s)
		_heaps[k] = h
	return _heaps[k]


func quad(s, a: Vector3, b: Vector3, c: Vector3, d: Vector3, low := 1.0, top := 1.0) -> void:
	if not seen:
		return
	var no := (b - a).cross(d - a)
	if no.length_squared() < 1e-9:
		no = (c - b).cross(a - b)
		if no.length_squared() < 1e-9:
			return
	no = no.normalized()
	var ta := Vector3.RIGHT if absf(no.y) > 0.95 else Vector3.UP.cross(no).normalized()
	var bi := no.cross(ta)
	var h := _heap(s, frame * a)
	var k := h.v.size()
	var wn := frame.basis * no
	var wt := frame.basis * ta
	for p in [a, b, c, d]:
		h.v.append(frame * p)
		h.n.append(wn)
		h.t.append_array([wt.x, wt.y, wt.z, 1.0])
		h.u.append(Vector2(p.dot(ta), -p.dot(bi)))
	var lo := Color(low, low, low)
	var hi := Color(top, top, top)
	h.c.append_array([lo, lo, hi, hi])
	h.i.append_array([k, k + 3, k + 2, k, k + 2, k + 1])


func shape(form: Shape3D, at: Transform3D) -> void:
	var t := frame * at
	var k := Vector3i((t.origin / CHUNK).floor())
	if not _bodies.has(k):
		_bodies[k] = []
	_bodies[k].append([form, t])


func block(at: Vector3, size: Vector3, yaw := 0.0) -> void:
	var b := BoxShape3D.new()
	b.size = size.max(Vector3.ONE * 0.02)
	shape(b, Transform3D(Basis(Vector3.UP, yaw), at + Vector3(0, size.y * 0.5, 0)))


func box(at: Vector3, size: Vector3, s, yaw := 0.0, skip := "", solid := true) -> void:
	if solid:
		block(at, size, yaw)
	if not seen:
		return
	var was := frame
	if yaw != 0.0:
		frame = frame * Transform3D(Basis(Vector3.UP, yaw), at)
		at = Vector3.ZERO
	var a := at - Vector3(size.x * 0.5, 0, size.z * 0.5)
	var b := a + size
	if "t" not in skip:
		quad(s, Vector3(a.x, b.y, b.z), Vector3(b.x, b.y, b.z), Vector3(b.x, b.y, a.z), Vector3(a.x, b.y, a.z))
	if "b" not in skip:
		quad(s, Vector3(a.x, a.y, a.z), Vector3(b.x, a.y, a.z), Vector3(b.x, a.y, b.z), Vector3(a.x, a.y, b.z), 0.78, 0.78)
	if "k" not in skip:
		quad(s, Vector3(a.x, a.y, b.z), Vector3(b.x, a.y, b.z), Vector3(b.x, b.y, b.z), Vector3(a.x, b.y, b.z), 0.85, 0.96)
	if "f" not in skip:
		quad(s, Vector3(b.x, a.y, a.z), Vector3(a.x, a.y, a.z), Vector3(a.x, b.y, a.z), Vector3(b.x, b.y, a.z), 0.85, 0.96)
	if "r" not in skip:
		quad(s, Vector3(b.x, a.y, b.z), Vector3(b.x, a.y, a.z), Vector3(b.x, b.y, a.z), Vector3(b.x, b.y, b.z), 0.85, 0.96)
	if "l" not in skip:
		quad(s, Vector3(a.x, a.y, a.z), Vector3(a.x, a.y, b.z), Vector3(a.x, b.y, b.z), Vector3(a.x, b.y, a.z), 0.85, 0.96)
	frame = was


func beam(a: Vector3, b: Vector3, wide: float, high: float, s, solid := false) -> void:
	var d := b - a
	if d.length() < 0.01:
		return
	var side := d.cross(Vector3.UP)
	side = Vector3.RIGHT if side.length() < 0.01 else side.normalized()
	var up := side.cross(d).normalized()
	var x := side * wide * 0.5
	var y := up * high * 0.5
	var c := [a - x - y, a + x - y, a + x + y, a - x + y, b - x - y, b + x - y, b + x + y, b - x + y]
	quad(s, c[1], c[0], c[3], c[2])
	quad(s, c[4], c[5], c[6], c[7])
	quad(s, c[0], c[4], c[7], c[3])
	quad(s, c[5], c[1], c[2], c[6])
	quad(s, c[3], c[7], c[6], c[2])
	quad(s, c[0], c[1], c[5], c[4])
	if solid:
		var f := BoxShape3D.new()
		f.size = Vector3(wide, high, d.length())
		shape(f, Transform3D(Basis(side, up, -d.normalized()), (a + b) * 0.5))


func turned(at: Vector3, line: Array, s, sides := 12, solid := true, cap := true) -> void:
	if seen:
		for k in line.size() - 1:
			var p: Array = line[k]
			var o: Array = line[k + 1]
			for i in sides:
				var a := TAU * i / sides
				var b := TAU * (i + 1) / sides
				var va := Vector3(sin(a), 0, cos(a))
				var vb := Vector3(sin(b), 0, cos(b))
				_smooth(s, at, va, vb, p, o, TAU * p[0] / sides * i)
		if cap and line[-1][0] > 0.01:
			var top := at + Vector3(0, line[-1][1], 0)
			for i in sides:
				var a := TAU * i / sides
				var b := TAU * (i + 1) / sides
				quad(s, top, top + Vector3(sin(a), 0, cos(a)) * line[-1][0], top + Vector3(sin(b), 0, cos(b)) * line[-1][0], top)
	if solid:
		var big := 0.0
		for l in line:
			big = maxf(big, minf(l[0], line[0][0] * 1.2))
		var c := CylinderShape3D.new()
		c.radius = big
		c.height = line[-1][1] - line[0][1]
		shape(c, Transform3D(Basis(), at + Vector3(0, (line[-1][1] + line[0][1]) * 0.5, 0)))


func _smooth(s, at: Vector3, va: Vector3, vb: Vector3, p: Array, o: Array, u0: float) -> void:
	var h := _heap(s, frame * at)
	var k := h.v.size()
	var tilt := Vector3(0, (p[0] - o[0]) / maxf(absf(o[1] - p[1]), 0.001), 0)
	var wide: float = va.distance_to(vb) * p[0]
	for e in [[va, p, 0.0], [vb, p, 1.0], [vb, o, 1.0], [va, o, 0.0]]:
		h.v.append(frame * (at + e[0] * e[1][0] + Vector3(0, e[1][1], 0)))
		h.n.append(frame.basis * (e[0] + tilt).normalized())
		var ta: Vector3 = frame.basis * Vector3.UP.cross(e[0])
		h.t.append_array([ta.x, ta.y, ta.z, 1.0])
		h.u.append(Vector2(u0 + wide * e[2], -(at.y + e[1][1])))
		h.c.append(Color.WHITE)
	h.i.append_array([k, k + 3, k + 2, k, k + 2, k + 1])


func pillar(at: Vector3, high: float, wide: float, s, sides := 10) -> void:
	var w := wide * 0.5
	var f := minf(0.55, high * 0.1)
	turned(at, [[w * 1.45, 0.0], [w * 1.45, f * 0.65], [w * 1.05, f], [w * 0.9, high - f], [w * 1.45, high - f * 0.5], [w * 1.45, high]], s, sides, false)
	var c := CylinderShape3D.new()
	c.radius = w * 1.15
	c.height = high
	shape(c, Transform3D(Basis(), at + Vector3(0, high * 0.5, 0)))


## Straight wall with arched doorway openings, vertical AO shading, baseboard skirt, cornice, and pilasters!
func wall(a: Vector3, b: Vector3, high: float, thick: float, look: Dictionary, holes := []) -> void:
	var long := Vector2(b.x - a.x, b.z - a.z).length()
	if long < 0.02:
		return
	var was := frame
	var d := (b - a) / long
	d.y = 0
	frame = frame * Transform3D(Basis(d, Vector3.UP, d.cross(Vector3.UP)), a)
	var right = look.get("right", look.get("left"))
	var left = look.get("left", right)
	var trim = look.get("trim", right)
	var t := thick * 0.5
	var cuts := holes.duplicate()
	cuts.sort_custom(func(x, y): return x.at < y.at)
	var x0 := 0.0
	for h in cuts:
		_panel(x0, h.at - h.wide * 0.5, 0.0, high, t, right, left, true)
		_over(h, high, t, right, left, trim)
		x0 = h.at + h.wide * 0.5
	_panel(x0, long, 0.0, high, t, right, left, true)

	if seen:
		var skirt: float = look.get("skirt", 0.25)
		if skirt > 0.0:
			x0 = 0.0
			for h in cuts + [{"at": long + 2.0, "wide": 2.0}]:
				var x1 := minf(h.at - h.wide * 0.5, long)
				if x1 - x0 > 0.12:
					for z in [t + 0.03, -t - 0.03]:
						box(Vector3((x0 + x1) * 0.5, 0.0, z), Vector3(x1 - x0, skirt, 0.08), trim, 0.0, "b", false)
				x0 = h.at + h.wide * 0.5
		# Upper stone cornice molding along ceiling edge!
		for z in [t + 0.05, -t - 0.05]:
			box(Vector3(long * 0.5, high - 0.62, z), Vector3(long, 0.22, 0.12), trim, 0.0, "t", false)
		# Sculpted stone wall pilasters at segment ends for architectural depth!
		if look.get("pilasters", true) and cuts.is_empty() and long >= 3.5:
			for z in [t + 0.04, -t - 0.04]:
				box(Vector3(0.18, 0.0, z), Vector3(0.32, high - 0.4, 0.10), trim, 0.0, "tb", false)
				box(Vector3(long - 0.18, 0.0, z), Vector3(0.32, high - 0.4, 0.10), trim, 0.0, "tb", false)
	frame = was


func _panel(x0: float, x1: float, y0: float, y1: float, t: float, right, left, solid: bool) -> void:
	if x1 - x0 < 0.01 or y1 - y0 < 0.01:
		return
	if solid:
		block(Vector3((x0 + x1) * 0.5, y0, 0), Vector3(x1 - x0, y1 - y0, 2.0 * t))
	if not seen:
		return
	var ys := [0.0, 0.85, y1 - 0.85, y1] if (y0 == 0.0 and y1 > 1.8) else [y0, y1]
	var ls := [0.58, 1.0, 1.0, 0.68] if ys.size() == 4 else [1.0, 1.0]
	for k in ys.size() - 1:
		if right != null:
			quad(right, Vector3(x0, ys[k], t), Vector3(x1, ys[k], t), Vector3(x1, ys[k + 1], t), Vector3(x0, ys[k + 1], t), ls[k], ls[k + 1])
		if left != null:
			quad(left, Vector3(x1, ys[k], -t), Vector3(x0, ys[k], -t), Vector3(x0, ys[k + 1], -t), Vector3(x1, ys[k + 1], -t), ls[k], ls[k + 1])


func _over(h: Dictionary, high: float, t: float, right, left, trim) -> void:
	var x0: float = h.at - h.wide * 0.5
	var x1: float = h.at + h.wide * 0.5
	var top: float = h.high
	var bow: float = minf(h.wide * 0.5, h.high * 0.36) if h.get("arch", true) else 0.0
	if top < high - 0.01:
		block(Vector3(h.at, top, 0), Vector3(h.wide, high - top, 2.0 * t))
	if not seen:
		return
	var n := 8 if bow > 0.0 else 1
	var line := []
	for i in n + 1:
		var c := -cos(PI * i / n) if n > 1 else (-1.0 + 2.0 * i)
		line.append(Vector2(h.at + c * h.wide * 0.5, top - bow + (sqrt(maxf(0.0, 1.0 - c * c)) * bow if n > 1 else 0.0)))
	for i in n:
		var p: Vector2 = line[i]
		var o: Vector2 = line[i + 1]
		if right != null:
			quad(right, Vector3(p.x, p.y, t), Vector3(o.x, o.y, t), Vector3(o.x, high, t), Vector3(p.x, high, t), 0.9, 0.7)
		if left != null:
			quad(left, Vector3(o.x, o.y, -t), Vector3(p.x, p.y, -t), Vector3(p.x, high, -t), Vector3(o.x, high, -t), 0.9, 0.7)
		quad(trim, Vector3(o.x, o.y, t), Vector3(p.x, p.y, t), Vector3(p.x, p.y, -t), Vector3(o.x, o.y, -t), 0.8, 0.8)
	quad(trim, Vector3(x0, 0, t), Vector3(x0, 0, -t), Vector3(x0, top - bow, -t), Vector3(x0, top - bow, t), 0.8, 0.9)
	quad(trim, Vector3(x1, 0, -t), Vector3(x1, 0, t), Vector3(x1, top - bow, t), Vector3(x1, top - bow, -t), 0.8, 0.9)
	# Protruding carved stone door frame + arch voussoir
	var w: float = h.get("frame", 0.2)
	for z in [t + 0.04, -t - 0.04]:
		for x in [x0 - w * 0.5, x1 + w * 0.5]:
			box(Vector3(x, 0, z - 0.015 * signf(z)), Vector3(w, top - bow, 0.08), trim, 0.0, "b", false)
		for i in n:
			var p: Vector2 = line[i]
			var o: Vector2 = line[i + 1]
			var m := Vector2(h.at, top - bow)
			var po := p + (p - m).normalized() * w
			var oo := o + (o - m).normalized() * w
			if z > 0.0:
				quad(trim, Vector3(p.x, p.y, z), Vector3(o.x, o.y, z), Vector3(oo.x, oo.y, z), Vector3(po.x, po.y, z))
			else:
				quad(trim, Vector3(o.x, o.y, z), Vector3(p.x, p.y, z), Vector3(po.x, po.y, z), Vector3(oo.x, oo.y, z))


func stairs(foot: Vector3, head: Vector3, wide: float, s, what := {}) -> void:
	var d := Vector3(head.x - foot.x, 0, head.z - foot.z)
	var long := d.length()
	var up := head.y - foot.y
	var n := maxi(1, roundi(up / 0.2))
	var h := up / n
	var t := long / n
	var was := frame
	d = d / long
	frame = frame * Transform3D(Basis(d.cross(Vector3.UP), Vector3.UP, -d), foot)
	var full: bool = what.get("solid", true)
	var side = what.get("side", s)
	var w := wide * 0.5
	for i in n:
		var z := -i * t
		var y := i * h
		quad(s, Vector3(-w, y, z), Vector3(w, y, z), Vector3(w, y + h, z), Vector3(-w, y + h, z), 0.7, 0.9)
		quad(s, Vector3(-w, y + h, z), Vector3(w, y + h, z), Vector3(w, y + h, z - t), Vector3(-w, y + h, z - t), 1.0, 0.8)
		var low0 := 0.0 if full else maxf(0.0, y - 0.35)
		var low1 := 0.0 if full else maxf(0.0, y + h - 0.35)
		quad(side, Vector3(w, low0, z), Vector3(w, low1, z - t), Vector3(w, y + h, z - t), Vector3(w, y + h, z))
		quad(side, Vector3(-w, low1, z - t), Vector3(-w, low0, z), Vector3(-w, y + h, z), Vector3(-w, y + h, z - t))
	if not full:
		quad(side, Vector3(-w, up - 0.35, -long), Vector3(w, up - 0.35, -long), Vector3(w, 0, -0.35 / h * t), Vector3(-w, 0, -0.35 / h * t), 0.7, 0.7)
	if full:
		quad(side, Vector3(w, 0, -long), Vector3(-w, 0, -long), Vector3(-w, up, -long), Vector3(w, up, -long))
	var c := ConvexPolygonShape3D.new()
	var under := 0.0 if full else 0.35
	c.points = PackedVector3Array([
		Vector3(-w, 0, t * 0.5), Vector3(w, 0, t * 0.5), Vector3(-w, up, -long + t * 0.5), Vector3(w, up, -long + t * 0.5),
		Vector3(-w, up, -long), Vector3(w, up, -long), Vector3(-w, 0.0 if full else up - under, -long), Vector3(w, 0.0 if full else up - under, -long),
		Vector3(-w, -0.1 if full else -under, t * 0.5), Vector3(w, -0.1 if full else -under, t * 0.5),
	])
	shape(c, Transform3D())
	var rail: String = what.get("rail", "")
	var rs = what.get("rails", side)
	if rail in ["both", "right"]:
		railing([Vector3(w - 0.08, 0, 0), Vector3(w - 0.08, up, -long)], rs, "wall", 0.9)
	if rail in ["both", "left"]:
		railing([Vector3(-w + 0.08, 0, 0), Vector3(-w + 0.08, up, -long)], rs, "wall", 0.9)
	frame = was


func railing(line: Array, s, _kind := "wall", high := 0.9) -> void:
	for i in line.size() - 1:
		var a: Vector3 = line[i]
		var b: Vector3 = line[i + 1]
		var d := b - a
		var flat := Vector2(d.x, d.z).length()
		if flat < 0.05:
			continue
		var c := ConvexPolygonShape3D.new()
		var side := Vector3(-d.z, 0, d.x) / flat * 0.08
		c.points = PackedVector3Array([a - side, a + side, b - side, b + side, a - side + Vector3(0, high, 0), a + side + Vector3(0, high, 0), b - side + Vector3(0, high, 0), b + side + Vector3(0, high, 0)])
		shape(c, Transform3D())
		if not seen:
			continue
		var up := Vector3(0, high, 0)
		var o := Vector3(-d.z, 0, d.x) / flat * 0.11
		quad(s, a - o, b - o, b - o + up, a - o + up, 0.8, 0.95)
		quad(s, b + o, a + o, a + o + up, b + o + up, 0.8, 0.95)
		beam(a + up, b + up, 0.3, 0.11, s)


## Deterministic batched prop placement by exact catalog ID (NEVER consumes build RNG!).
func prop(model_id: String, at: Vector3, yaw := 0.0, tall := 0.0, how := "box") -> void:
	var e: Dictionary = Lib.by_id.get(model_id, {})
	if e.is_empty():
		return
	var z: Array = e.get("size", [1, 1, 1])
	var sz := Vector3(z[0], z[1], z[2])
	if tall > 0.0 and sz.y > 0.001:
		sz *= (tall / sz.y)
	if how == "box":
		block(at, sz * Vector3(0.85, 1.0, 0.85), yaw)
	if seen:
		var k := "%s|%.2f" % [model_id, tall]
		if not _props.has(k):
			_props[k] = {"id": model_id, "tall": tall, "at": []}
		_props[k].at.append(frame * Transform3D(Basis(Vector3.UP, yaw), at))


func lamp(at: Vector3, colour := Color(1.0, 0.72, 0.42), strong := 2.0, far := 10.0, shadow := false) -> void:
	if seen:
		_lamps.append([frame * at, colour, strong, far, shadow])


func torch(at: Vector3, out: Vector3, tone := Color(1.0, 0.68, 0.34), with_light := true) -> void:
	if not seen:
		return
	var tip := at + out * 0.32 + Vector3(0, 0.28, 0)
	beam(at + out * 0.02, at + out * 0.22, 0.06, 0.06, "rusty_metal/rusty_metal_02_diff")
	beam(at + out * 0.14 - Vector3(0, 0.24, 0), tip, 0.08, 0.08, "planks/rough_wood_diff")
	_flames.append(frame * Transform3D(Basis().scaled(Vector3.ONE * 0.62), tip - Vector3(0, 0.02, 0)))
	if with_light:
		lamp(tip + out * 0.38 + Vector3(0, 0.25, 0), tone, 2.5, 10.5)


func done() -> void:
	for k in _bodies:
		var b := StaticBody3D.new()
		b.position = Vector3(k) * CHUNK
		for e in _bodies[k]:
			var o := b.create_shape_owner(b)
			b.shape_owner_set_transform(o, Transform3D(Basis(), -b.position) * e[1])
			b.shape_owner_add_shape(o, e[0])
		add_child(b)
	_bodies.clear()

	if not seen:
		_heaps.clear()
		_props.clear()
		_lamps.clear()
		_flames.clear()
		return

	for k in _heaps:
		var h: Heap = _heaps[k]
		if h.i.is_empty():
			continue
		var a := []
		a.resize(Mesh.ARRAY_MAX)
		a[Mesh.ARRAY_VERTEX] = h.v
		a[Mesh.ARRAY_NORMAL] = h.n
		a[Mesh.ARRAY_TANGENT] = h.t
		a[Mesh.ARRAY_TEX_UV] = h.u
		a[Mesh.ARRAY_COLOR] = h.c
		a[Mesh.ARRAY_INDEX] = h.i
		var m := ArrayMesh.new()
		m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
		m.surface_set_material(0, h.m)
		var n := MeshInstance3D.new()
		n.mesh = m
		add_child(n)
	_heaps.clear()

	_flush_props()

	for l in _lamps:
		var o := OmniLight3D.new()
		o.light_color = l[1]
		o.light_energy = l[2]
		o.omni_range = l[3]
		o.omni_attenuation = 1.25
		o.shadow_enabled = l[4]
		o.distance_fade_enabled = true
		o.distance_fade_begin = 42.0
		o.distance_fade_length = 10.0
		add_child(o)
		o.position = l[0]
	_lamps.clear()

	if _flames:
		var f := ShaderMaterial.new()
		f.shader = preload("res://kit/place_flame.gdshader")
		var card := QuadMesh.new()
		card.custom_aabb = AABB(Vector3(-1, -1, -1), Vector3(2, 2, 2))
		_many(card, f, _flames, false, 60.0)
	_flames.clear()


func _flush_props() -> void:
	for k in _props:
		var p: Dictionary = _props[k]
		var n: Node3D = Lib.make(p.id, p.tall)
		if n == null:
			continue
		for m in _meshes(n):
			var list := []
			for t in p.at:
				list.append(t * m[1])
			var mesh: Mesh = m[0].mesh
			var over: Material = m[0].material_override
			if over == null and m[0].get_surface_override_material_count() > 0 and m[0].get_surface_override_material(0):
				mesh = mesh.duplicate()
				for s in mesh.get_surface_count():
					if m[0].get_surface_override_material(s):
						mesh.surface_set_material(s, m[0].get_surface_override_material(s))
			_many(mesh, over, list, true, 55.0)
		n.free()
	_props.clear()


func _meshes(n: Node, t := Transform3D()) -> Array:
	var out := []
	var here: Transform3D = t * n.transform if n is Node3D else t
	if n is MeshInstance3D and n.mesh and n.visible:
		out.append([n, here])
	for c in n.get_children():
		if c is Node3D and not c.visible:
			continue
		out += _meshes(c, here)
	return out


func _many(mesh: Mesh, m: Material, list: Array, shadow := true, far := 0.0) -> void:
	if list.is_empty():
		return
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = mesh
	mm.instance_count = list.size()
	for i in list.size():
		mm.set_instance_transform(i, list[i])
	var n := MultiMeshInstance3D.new()
	n.multimesh = mm
	if m:
		n.material_override = m
	n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if far > 0.0:
		n.visibility_range_end = far
		n.visibility_range_end_margin = far * 0.1
	add_child(n)
