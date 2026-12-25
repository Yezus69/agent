extends Node3D

const CHUNK := 24.0

var r: RandomNumberGenerator
var q := RandomNumberGenerator.new()
var style := "real"
var frame := Transform3D()
var spots := {}
var roads := []
var zones := []
var seen := DisplayServer.get_name() != "headless"

var _mats := {}
var _heaps := {}
var _bodies := {}
var _props := {}
var _lamps := []
var _flames := []
var _told := {}


func start(chance: RandomNumberGenerator, what := {}) -> void:
	r = chance
	q.seed = r.randi()
	style = what.get("style", "real")


func surface(words: String, metres := 0.0) -> Material:
	if _mats.has(words):
		return _mats[words]
	var m: StandardMaterial3D = Lib.surface(words, q, metres)
	m = m.duplicate()
	var size := 1.0 / maxf(m.uv1_scale.x, 0.01)
	if metres > 0.0:
		size = metres
	m.uv1_triplanar = false
	m.uv1_world_triplanar = false
	m.uv1_scale = Vector3.ONE / size
	m.vertex_color_use_as_albedo = true
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	_mats[words] = m
	return m


func _mat(s) -> Material:
	return s if s is Material else surface(str(s))


class Heap:
	var m: Material
	var v := PackedVector3Array()
	var n := PackedVector3Array()
	var t := PackedFloat32Array()
	var u := PackedVector2Array()
	var c := PackedColorArray()
	var i := PackedInt32Array()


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
	for pt: Vector3 in [a, b, c, d]:
		h.v.append(frame * pt)
		h.n.append(wn)
		h.t.append(wt.x)
		h.t.append(wt.y)
		h.t.append(wt.z)
		h.t.append(1.0)
		h.u.append(Vector2(pt.dot(ta), -pt.dot(bi)))
	var lo := Color(low, low, low)
	var hi := Color(top, top, top)
	h.c.append(lo)
	h.c.append(lo)
	h.c.append(hi)
	h.c.append(hi)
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
		quad(s, Vector3(a.x, a.y, a.z), Vector3(b.x, a.y, a.z), Vector3(b.x, a.y, b.z), Vector3(a.x, a.y, b.z), 0.8, 0.8)
	if "k" not in skip:
		quad(s, Vector3(a.x, a.y, b.z), Vector3(b.x, a.y, b.z), Vector3(b.x, b.y, b.z), Vector3(a.x, b.y, b.z), 0.86)
	if "f" not in skip:
		quad(s, Vector3(b.x, a.y, a.z), Vector3(a.x, a.y, a.z), Vector3(a.x, b.y, a.z), Vector3(b.x, b.y, a.z), 0.86)
	if "r" not in skip:
		quad(s, Vector3(b.x, a.y, b.z), Vector3(b.x, a.y, a.z), Vector3(b.x, b.y, a.z), Vector3(b.x, b.y, b.z), 0.86)
	if "l" not in skip:
		quad(s, Vector3(a.x, a.y, a.z), Vector3(a.x, a.y, b.z), Vector3(a.x, b.y, b.z), Vector3(a.x, b.y, a.z), 0.86)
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
			var p0: Array = line[k]
			var o0: Array = line[k + 1]
			for i in sides:
				var a := TAU * i / sides
				var b := TAU * (i + 1) / sides
				var va := Vector3(sin(a), 0, cos(a))
				var vb := Vector3(sin(b), 0, cos(b))
				_smooth(s, at, va, vb, p0, o0, TAU * float(p0[0]) / sides * i)
		if cap and float(line[-1][0]) > 0.01:
			var top := at + Vector3(0, float(line[-1][1]), 0)
			for i in sides:
				var a := TAU * i / sides
				var b := TAU * (i + 1) / sides
				quad(s, top, top + Vector3(sin(a), 0, cos(a)) * float(line[-1][0]), top + Vector3(sin(b), 0, cos(b)) * float(line[-1][0]), top)
	if solid:
		var big := 0.0
		for l in line:
			big = maxf(big, minf(float(l[0]), float(line[0][0]) * 1.2))
		var c := CylinderShape3D.new()
		c.radius = big
		c.height = float(line[-1][1]) - float(line[0][1])
		shape(c, Transform3D(Basis(), at + Vector3(0, (float(line[-1][1]) + float(line[0][1])) * 0.5, 0)))


func _smooth(s, at: Vector3, va: Vector3, vb: Vector3, p0: Array, o0: Array, u0: float) -> void:
	var h := _heap(s, frame * at)
	var k := h.v.size()
	var tilt := Vector3(0, (float(p0[0]) - float(o0[0])) / maxf(absf(float(o0[1]) - float(p0[1])), 0.001), 0)
	var wide: float = va.distance_to(vb) * float(p0[0])
	for e in [[va, p0, 0.0], [vb, p0, 1.0], [vb, o0, 1.0], [va, o0, 0.0]]:
		var ev: Vector3 = e[0]
		var ep: Array = e[1]
		var eu: float = e[2]
		h.v.append(frame * (at + ev * float(ep[0]) + Vector3(0, float(ep[1]), 0)))
		h.n.append(frame.basis * (ev + tilt).normalized())
		var ta: Vector3 = frame.basis * Vector3.UP.cross(ev)
		h.t.append_array([ta.x, ta.y, ta.z, 1.0])
		h.u.append(Vector2(u0 + wide * eu, -(at.y + float(ep[1]))))
		h.c.append(Color.WHITE)
	h.i.append_array([k, k + 3, k + 2, k, k + 2, k + 1])


func pillar(at: Vector3, high: float, wide: float, s, round_sides := 12) -> void:
	var w := wide * 0.5
	if round_sides == 0:
		box(at, Vector3(wide * 1.3, high * 0.07, wide * 1.3), s, 0.0, "b", false)
		box(at + Vector3(0, high * 0.07, 0), Vector3(wide, high * 0.86, wide), s, 0.0, "tb", false)
		box(at + Vector3(0, high * 0.93, 0), Vector3(wide * 1.3, high * 0.07, wide * 1.3), s, 0.0, "t", false)
		block(at, Vector3(wide * 1.1, high, wide * 1.1))
	else:
		var f := minf(0.5, high * 0.1)
		turned(at, [[w * 1.4, 0.0], [w * 1.4, f * 0.6], [w * 1.05, f], [w * 0.92, high - f], [w * 1.4, high - f * 0.5], [w * 1.4, high]], s, round_sides, false)
		var c := CylinderShape3D.new()
		c.radius = w * 1.1
		c.height = high
		shape(c, Transform3D(Basis(), at + Vector3(0, high * 0.5, 0)))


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
		_panel(x0, float(h.at) - float(h.wide) * 0.5, 0, high, t, right, left)
		var sill: float = h.get("sill", 0.0)
		if sill > 0.0:
			_panel(float(h.at) - float(h.wide) * 0.5, float(h.at) + float(h.wide) * 0.5, 0, sill, t, right, left)
			quad(trim, Vector3(float(h.at) - float(h.wide) * 0.5, sill, t), Vector3(float(h.at) + float(h.wide) * 0.5, sill, t), Vector3(float(h.at) + float(h.wide) * 0.5, sill, -t), Vector3(float(h.at) - float(h.wide) * 0.5, sill, -t))
		_over(h, high, t, right, left, trim)
		x0 = float(h.at) + float(h.wide) * 0.5
	_panel(x0, long, 0, high, t, right, left)
	if look.get("ends", true):
		quad(trim, Vector3(0, 0, -t), Vector3(0, 0, t), Vector3(0, high, t), Vector3(0, high, -t))
		quad(trim, Vector3(long, 0, t), Vector3(long, 0, -t), Vector3(long, high, -t), Vector3(long, high, t))
	if look.get("top", false):
		quad(trim, Vector3(0, high, t), Vector3(long, high, t), Vector3(long, high, -t), Vector3(0, high, -t))
	frame = was


func _panel(x0: float, x1: float, y0: float, y1: float, t: float, right, left) -> void:
	if x1 - x0 < 0.01 or y1 - y0 < 0.01:
		return
	block(Vector3((x0 + x1) * 0.5, y0, 0), Vector3(x1 - x0, y1 - y0, 2.0 * t))
	if not seen:
		return
	var ys := [y0, y1]
	var ls := [1.0, 1.0]
	if y0 == 0.0 and y1 > 1.6:
		ys = [0.0, 0.7, y1 - 0.8, y1]
		ls = [0.62, 1.0, 1.0, 0.72]
	for k in ys.size() - 1:
		if right != null:
			quad(right, Vector3(x0, ys[k], t), Vector3(x1, ys[k], t), Vector3(x1, ys[k + 1], t), Vector3(x0, ys[k + 1], t), ls[k], ls[k + 1])
		if left != null:
			quad(left, Vector3(x1, ys[k], -t), Vector3(x0, ys[k], -t), Vector3(x0, ys[k + 1], -t), Vector3(x1, ys[k + 1], -t), ls[k], ls[k + 1])


func _over(h: Dictionary, high: float, t: float, right, left, trim) -> void:
	var hx: float = h.at
	var hw: float = h.wide
	var hh: float = h.high
	var x0 := hx - hw * 0.5
	var x1 := hx + hw * 0.5
	var sill: float = h.get("sill", 0.0)
	var top := sill + hh
	var bow := minf(hw * 0.5, hh * 0.4) if h.get("arch", false) else 0.0
	if top < high - 0.01:
		block(Vector3(hx, top, 0), Vector3(hw, high - top, 2.0 * t))
	if sill > 0.0:
		block(Vector3(hx, sill, 0), Vector3(hw, hh, 0.08))
	if not seen:
		return
	var n := 8 if bow > 0.0 else 1
	var line: Array[Vector2] = []
	for i in n + 1:
		var c := -cos(PI * i / n) if n > 1 else -1.0 + 2.0 * i
		line.append(Vector2(hx + c * hw * 0.5, top - bow + (sqrt(maxf(0.0, 1.0 - c * c)) * bow if n > 1 else 0.0)))
	for i in n:
		var p0 := line[i]
		var o0 := line[i + 1]
		if right != null:
			quad(right, Vector3(p0.x, p0.y, t), Vector3(o0.x, o0.y, t), Vector3(o0.x, high, t), Vector3(p0.x, high, t), 0.9, 0.72)
		if left != null:
			quad(left, Vector3(o0.x, o0.y, -t), Vector3(p0.x, p0.y, -t), Vector3(p0.x, high, -t), Vector3(o0.x, high, -t), 0.9, 0.72)
		quad(trim, Vector3(o0.x, o0.y, t), Vector3(p0.x, p0.y, t), Vector3(p0.x, p0.y, -t), Vector3(o0.x, o0.y, -t), 0.8, 0.8)
	quad(trim, Vector3(x0, sill, t), Vector3(x0, sill, -t), Vector3(x0, top - bow, -t), Vector3(x0, top - bow, t), 0.8, 0.9)
	quad(trim, Vector3(x1, sill, -t), Vector3(x1, sill, t), Vector3(x1, top - bow, t), Vector3(x1, top - bow, -t), 0.8, 0.9)
	var w: float = h.get("frame", 0.16)
	if w > 0.0:
		for z: float in [t + 0.03, -t - 0.03]:
			for x: float in [x0 - w * 0.5, x1 + w * 0.5]:
				box(Vector3(x, sill, z - 0.015 * signf(z)), Vector3(w, top - bow - sill, 0.05), trim, 0.0, "b", false)


func stairs(foot: Vector3, head: Vector3, wide: float, s, what := {}) -> void:
	var d := Vector3(head.x - foot.x, 0, head.z - foot.z)
	var long := d.length()
	var up := head.y - foot.y
	var n := maxi(1, roundi(up / 0.19))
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
	if full or what.get("back", true):
		quad(side, Vector3(w, 0 if full else up - 0.35, -long), Vector3(-w, 0 if full else up - 0.35, -long), Vector3(-w, up, -long), Vector3(w, up, -long))
	var c := ConvexPolygonShape3D.new()
	var under := 0.0 if full else 0.35
	c.points = PackedVector3Array([
		Vector3(-w, 0, t * 0.5), Vector3(w, 0, t * 0.5),
		Vector3(-w, up, -long + t * 0.5), Vector3(w, up, -long + t * 0.5),
		Vector3(-w, up, -long), Vector3(w, up, -long),
		Vector3(-w, 0.0 if full else up - under, -long), Vector3(w, 0.0 if full else up - under, -long),
		Vector3(-w, -0.1 if full else -under, t * 0.5), Vector3(w, -0.1 if full else -under, t * 0.5),
	])
	shape(c, Transform3D())
	var rail: String = what.get("rail", "")
	var rs = what.get("rails", side)
	if rail in ["both", "right"]:
		railing([Vector3(w - 0.06, 0, 0), Vector3(w - 0.06, up, -long)], rs, what.get("kind", "bars"))
	if rail in ["both", "left"]:
		railing([Vector3(-w + 0.06, 0, 0), Vector3(-w + 0.06, up, -long)], rs, what.get("kind", "bars"))
	frame = was


func railing(line: Array, s, kind := "bars", high := 1.0) -> void:
	for i in line.size() - 1:
		var a: Vector3 = line[i]
		var b: Vector3 = line[i + 1]
		var d := b - a
		var flat := Vector2(d.x, d.z).length()
		if flat < 0.05:
			continue
		var c := ConvexPolygonShape3D.new()
		var side := Vector3(-d.z, 0, d.x) / flat * 0.05
		c.points = PackedVector3Array([a - side, a + side, b - side, b + side, a - side + Vector3(0, high, 0), a + side + Vector3(0, high, 0), b - side + Vector3(0, high, 0), b + side + Vector3(0, high, 0)])
		shape(c, Transform3D())
		if not seen:
			continue
		var up := Vector3(0, high, 0)
		var yaw := atan2(d.x, d.z)
		if kind == "wall":
			var k := 0.12
			var o := Vector3(-d.z, 0, d.x) / flat * k
			quad(s, a - o, b - o, b - o + up, a - o + up)
			quad(s, b + o, a + o, a + o + up, b + o + up)
			beam(a + up, b + up, k * 2.6, 0.1, s)
			continue
		var posts := maxi(1, roundi(flat / 2.0))
		for k in posts + 1:
			if k == posts and i < line.size() - 2:
				continue
			box(a + d * k / posts, Vector3(0.1, high + 0.06, 0.1), s, yaw, "b", false)
		beam(a + up, b + up, 0.1, 0.07, s)
		beam(a + up * 0.12, b + up * 0.12, 0.05, 0.05, s)
		var bars := maxi(1, roundi(flat / 0.35))
		for k in range(1, bars):
			var pt := a + d * k / bars
			box(pt + up * 0.12, Vector3(0.035, high * 0.86, 0.035), s, yaw, "tb", false)


func kinds(what, n := 3) -> Array:
	if what is Dictionary:
		return [what]
	var some := []
	for w in what if what is Array else [what]:
		var e: Dictionary = Lib.pick(w, r)
		if not e.is_empty():
			some.append(e)
	return some.slice(0, n)


func find(what, mood := style) -> Dictionary:
	if what is Dictionary:
		return what
	for w in what if what is Array else [what]:
		if w is Dictionary:
			return w
		var e: Dictionary = Lib.pick(w, r, mood) if mood else {}
		if e.is_empty():
			e = Lib.pick(w, r)
		if e:
			return e
	return {}


func size_of(entry: Dictionary, tall := 0.0) -> Vector3:
	var z = entry.get("size", [1, 1, 1])
	var v := Vector3(float(z[0]), float(z[1]), float(z[2]))
	return v * (tall / v.y) if tall > 0 and v.y > 0 else v


func prop(what, at: Vector3, yaw := 0.0, tall := 0.0, how := "box") -> Dictionary:
	var e := find(what)
	if e.is_empty():
		return {}
	var sz := size_of(e, tall)
	if how == "box":
		block(at, sz, yaw)
	elif how == "trunk":
		var c := CylinderShape3D.new()
		c.radius = clampf(minf(sz.x, sz.z) * 0.08, 0.12, 0.6)
		c.height = maxf(sz.y * 0.7, 1.0)
		shape(c, Transform3D(Basis(), at + Vector3(0, c.height * 0.5, 0)))
	if seen:
		var k := "%s|%s" % [e.get("file", e.get("id", str(e))), snappedf(tall, 0.01)]
		if not _props.has(k):
			_props[k] = {"entry": e, "tall": tall, "at": []}
		_props[k].at.append(frame * Transform3D(Basis(Vector3.UP, yaw), at))
	return {"entry": e, "size": sz, "at": frame * at}


func many(mesh: Mesh, m: Material, list: Array, shadow := true, far := 0.0, colours := PackedColorArray()) -> void:
	if not seen or list.is_empty():
		return
	var part := {}
	for k in list.size():
		var tr: Transform3D = list[k]
		var c := Vector3i((tr.origin / (CHUNK * 1.5)).floor())
		if not part.has(c):
			part[c] = []
		part[c].append(k)
	for c in part:
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = not colours.is_empty()
		mm.mesh = mesh
		mm.instance_count = part[c].size()
		var i := 0
		for k in part[c]:
			mm.set_instance_transform(i, list[k])
			if mm.use_colors:
				mm.set_instance_color(i, colours[k])
			i += 1
		var n := MultiMeshInstance3D.new()
		n.multimesh = mm
		if m:
			n.material_override = m
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		if far > 0.0:
			n.visibility_range_end = far
			n.visibility_range_end_margin = far * 0.1
			n.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_DISABLED
		add_child(n)


func _flush_props() -> void:
	for k in _props:
		var p: Dictionary = _props[k]
		var n: Node3D = Lib.make(p.entry, p.tall)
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
			many(mesh, over, list)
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


func lamp(at: Vector3, colour := Color(1.0, 0.72, 0.42), strong := 2.0, far := 9.0, shadow := false) -> void:
	_lamps.append([frame * at, colour, strong, far, shadow])


func torch(at: Vector3, out: Vector3, tone := Color(1.0, 0.66, 0.34), light := true) -> void:
	var tip := at + out * 0.3 + Vector3(0, 0.28, 0)
	beam(at + out * 0.02, at + out * 0.2, 0.05, 0.05, "rusty_metal/rusty_metal_diff")
	beam(at + out * 0.12 - Vector3(0, 0.22, 0), tip, 0.07, 0.07, "wood/oak_veneer_05_diff")
	flame(tip - Vector3(0, 0.04, 0), 0.55)
	if light:
		lamp(tip + out * 0.35 + Vector3(0, 0.25, 0), tone, 2.6, 10.0)


func flame(at: Vector3, size := 0.5) -> void:
	_flames.append(frame * Transform3D(Basis().scaled(Vector3.ONE * size), at))


func zone(kind: String, at: Vector3, size: Vector3, what := {}) -> Area3D:
	var a := Area3D.new()
	a.collision_layer = 16
	a.collision_mask = 0
	a.monitoring = false
	a.add_to_group("zone")
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = size
	a.add_child(c)
	a.transform = frame * Transform3D(Basis(), at + Vector3(0, size.y * 0.5, 0))
	var top: float = (frame * (at + Vector3(0, size.y, 0))).y
	a.set_meta("kind", kind)
	a.set_meta("top", top)
	a.set_meta("push", frame.basis * what.get("push", Vector3.ZERO))
	a.set_meta("hurt", what.get("hurt", 0.4 if kind == "lava" else 0.0))
	add_child(a)
	zones.append({"kind": kind, "t": a.transform.affine_inverse(), "half": size * 0.5, "top": top, "push": a.get_meta("push"), "hurt": a.get_meta("hurt"), "node": a, "where": what.get("where")})
	return a


func spot(name_: String, at: Vector3, radius := 1.0) -> String:
	if not spots.has(name_):
		spots[name_] = {"at": frame * at, "radius": radius}
	return name_


func road(a: String, b: String, how := "walk", open := Callable(), both := true) -> void:
	roads.append({"a": a, "b": b, "how": how, "open": open, "both": both})


func done(tell := true) -> void:
	for k in _bodies:
		var b := StaticBody3D.new()
		b.position = Vector3(k) * CHUNK
		for e in _bodies[k]:
			var o := b.create_shape_owner(b)
			b.shape_owner_set_transform(o, Transform3D(Basis(), -b.position) * e[1])
			b.shape_owner_add_shape(o, e[0])
		add_child(b)
	_bodies.clear()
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
	if seen:
		_flush_props()
		for l in _lamps:
			var o := OmniLight3D.new()
			o.light_color = l[1]
			o.light_energy = l[2]
			o.omni_range = l[3]
			o.omni_attenuation = 1.2
			o.shadow_enabled = l[4]
			o.distance_fade_enabled = true
			o.distance_fade_begin = 45.0
			o.distance_fade_length = 10.0
			add_child(o)
			o.position = l[0]
		if _flames:
			var f := ShaderMaterial.new()
			f.shader = preload("res://kit/place_flame.gdshader")
			var card := QuadMesh.new()
			card.custom_aabb = AABB(Vector3(-1, -1, -1), Vector3(2, 2, 2))
			many(card, f, _flames, false, 60.0)
	_lamps.clear()
	_flames.clear()
	if tell:
		for k in spots:
			if not _told.has(k):
				_told[k] = true
				Yard.spot(k, spots[k].at, spots[k].radius)
		for e in roads:
			if not e.has("told"):
				e.told = true
				Yard.road(e.a, e.b, e.how, e.open, e.both)
