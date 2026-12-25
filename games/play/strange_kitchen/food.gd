extends Node3D
## What is in a pan, a bowl, a cup or on a plate, as one sees it. Decides nothing: it is told how things stand.

const J := preload("res://play/strange_kitchen/joinery.gd")
const EGG := preload("res://play/strange_kitchen/egg.gdshader")
const STEAM := preload("res://play/strange_kitchen/steam.gdshader")
static var made := {}

var bits := {}


static func clean() -> void:
	made.clear()


## A round pool, one metre in radius, with rings enough to be lumpy. "full" fills a vessel from wall to wall, the other lies about freely.
static func pool(full := false) -> ArrayMesh:
	var name_ := "full" if full else "pool"
	if made.has(name_):
		return made[name_]
	var v := PackedVector3Array()
	var n := PackedVector3Array()
	var ix := PackedInt32Array()
	var rings := 16
	var sides := 64
	for i in rings + 1:
		for k in sides:
			var a := TAU * k / sides
			var r := float(i) / rings
			var edge := 1.0 if full else 1.0 - (0.06 * (0.5 + 0.5 * sin(a * 3.0 + 1.0)) + 0.05 * (0.5 + 0.5 * sin(a * 5.0 + 0.4)) + 0.025 * (0.5 + 0.5 * sin(a * 11.0))) * smoothstep(0.3, 1.0, r)
			v.append(Vector3(cos(a), 0, sin(a)) * r * edge + Vector3(0, 0.0 if i < rings or full else -0.02, 0))
			n.append(Vector3.UP if i < rings or full else Vector3(cos(a), 0.51, sin(a)).normalized())
	for i in rings:
		for k in sides:
			var a := i * sides + k
			var b := i * sides + (k + 1) % sides
			ix.append_array([a, b + sides, b, a, a + sides, b + sides])
	made[name_] = _mesh(v, n, ix)
	return made[name_]


## How wide the bowl is inside at this height (things.gd).
static func _inside(y: float) -> float:
	return 0.055 + (y - 0.018) * 1.207 if y < 0.047 else 0.09 + (y - 0.047) * 0.553


static func _mesh(v: PackedVector3Array, n: PackedVector3Array, ix: PackedInt32Array) -> ArrayMesh:
	var a := []
	a.resize(Mesh.ARRAY_MAX)
	a[Mesh.ARRAY_VERTEX] = v
	a[Mesh.ARRAY_NORMAL] = n
	a[Mesh.ARRAY_INDEX] = ix
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
	return m


## A folded omelette: a soft roll, bent like a bean, thin at both ends. True size.
static func roll() -> ArrayMesh:
	if made.has("roll"):
		return made.roll
	var v := PackedVector3Array()
	var n := PackedVector3Array()
	var ix := PackedInt32Array()
	var long := 26
	var round_ := 22
	for i in long + 1:
		var u := float(i) / long * 2.0 - 1.0
		var fat := pow(maxf(0.0, 1.0 - pow(absf(u), 2.6)), 0.55)
		for k in round_:
			var a := TAU * k / round_
			var c := cos(a)
			var s := sin(a)
			var w := 0.046 * fat * c
			var h := 0.021 * fat * (s if s > 0.0 else 0.75 * s) + 0.0165 * fat
			if s > 0.0:
				h += 0.005 * fat * smoothstep(0.1, 0.5, c) * smoothstep(1.0, 0.6, c)  # the lip of the fold
			v.append(Vector3(0.112 * u, h, w + 0.018 * u * u - 0.006))
			n.append(Vector3(u * 0.4, s, c).normalized())
	for i in long:
		for k in round_:
			var a := i * round_ + k
			var b := i * round_ + (k + 1) % round_
			ix.append_array([a, b, b + round_, a, b + round_, a + round_])
	made.roll = _mesh(v, n, ix)
	return made.roll


func _bit(name_: String, make: Callable) -> Node3D:
	if not bits.has(name_):
		bits[name_] = make.call()
		add_child(bits[name_])
	bits[name_].visible = true
	return bits[name_]


func _goo(mesh: Mesh) -> MeshInstance3D:
	var m := MeshInstance3D.new()
	m.mesh = mesh
	if not made.has("goo"):
		made.goo = goo()
	m.material_override = made.goo
	return m


## What eggs, batter and spilt milk are made of, for the eye.
static func goo() -> ShaderMaterial:
	if not made.has("grain"):
		var n := FastNoiseLite.new()
		n.seed = 7
		n.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
		n.frequency = 16.0 / 256.0
		n.fractal_octaves = 3
		made.grain = _picture(n)
		n.noise_type = FastNoiseLite.TYPE_CELLULAR
		n.fractal_type = FastNoiseLite.FRACTAL_NONE
		n.cellular_return_type = FastNoiseLite.RETURN_DISTANCE
		n.cellular_distance_function = FastNoiseLite.DISTANCE_EUCLIDEAN
		made.foam = _picture(n)
	var m := ShaderMaterial.new()
	m.shader = EGG
	m.set_shader_parameter("grain", made.grain)
	m.set_shader_parameter("foam", made.foam)
	return m


static func _picture(n: FastNoiseLite) -> ImageTexture:
	var i := n.get_seamless_image(256, 256)
	i.generate_mipmaps()
	return ImageTexture.create_from_image(i)


func puff(name_: String, at: Vector3, colour: Color, big: Vector2, much: float, n := 2) -> void:
	for i in n:
		var p: Node3D = _bit("%s%d" % [name_, i], func():
			var m := MeshInstance3D.new()
			m.mesh = QuadMesh.new()
			if not made.has("steam"):
				var s := ShaderMaterial.new()
				s.shader = STEAM
				made.steam = s
			m.material_override = made.steam
			m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			m.custom_aabb = AABB(Vector3(-1, -0.5, -1), Vector3(2, 3, 2))
			m.set_instance_shader_parameter("luck", 0.17 + 0.31 * i)
			return m)
		p.position = at + Vector3((i - 0.5 * (n - 1)) * 0.05, 0, 0)
		p.set_instance_shader_parameter("colour", colour)
		p.set_instance_shader_parameter("big", big * (1.0 + 0.25 * i))
		p.set_instance_shader_parameter("much", much)


func _hide_all() -> void:
	for k in bits:
		bits[k].visible = false


## Called when something has changed, a few times a second.
func show_it(kind: String, s: Dictionary) -> void:
	if not J.seen:
		return
	_hide_all()
	match kind:
		"bowl": _bowl(s)
		"pan": _pan(s)
		"plate": _plate(s)
		"cup": _cup(s)
		"pot": _pot(s)


func _set(m: Node3D, o: Dictionary) -> void:
	for k in o:
		m.set_instance_shader_parameter(k, o[k])


func _bowl(s: Dictionary) -> void:
	var n: float = s.get("eggs", 0) + (1.5 if s.get("milk", 0) else 0.0) + (1.0 if s.get("flour", 0) else 0.0)
	var full: float = clampf(n / 5.0, 0.0, 1.0) * s.get("left", 1.0)
	if full <= 0.01:
		return
	var y := 0.018 + 0.05 * full
	var r := _inside(y)
	var beat: float = s.get("beat", 0.0)
	var p: MeshInstance3D = _bit("goo", _goo.bind(pool(true)))
	p.scale = Vector3(r + 0.001, 1, r + 0.001)
	p.position.y = y
	var pale: float = 0.55 if s.get("flour", 0) else 0.0
	var c := Color(0.93, 0.88, 0.7).lerp(Color(0.99, 0.66, 0.1), beat).lerp(Color(0.97, 0.88, 0.6), pale)
	_set(p, {"tint": c, "firm": 0.0, "curd": 0.0, "burnt": 0.0, "froth": 0.12 + 0.3 * beat, "thick": 0.005, "swirl": s.get("swirl", 0.0)})
	if beat < 0.55:  # the yolks still float in it
		for i in int(s.get("eggs", 0)):
			var y_: MeshInstance3D = _bit("yolk%d" % i, func():
				var m := MeshInstance3D.new()
				var b := SphereMesh.new()
				b.radius = 0.021
				b.height = 0.03
				m.mesh = b
				m.material_override = J.paint(Color(1.0, 0.6, 0.06), 0.12)
				return m)
			var a: float = TAU * i / 3.0 + 3.0 * s.get("swirl", 0.0) + 0.4
			y_.position = Vector3(cos(a), 0, sin(a)) * r * (0.45 if s.eggs > 1 else 0.1) + Vector3(0, y + 0.002 - 0.02 * beat, 0)
			y_.scale = Vector3.ONE * (1.0 - 0.5 * beat)
	if s.get("flour", 0) and beat < 0.4:
		var f: MeshInstance3D = _bit("flour", func():
			var m := MeshInstance3D.new()
			var b := SphereMesh.new()
			b.radius = 0.05
			b.height = 0.045
			m.mesh = b
			m.material_override = J.paint(Color(0.97, 0.95, 0.9), 1.0)
			return m)
		f.position = Vector3(0.015, y - 0.004, 0.01)
		f.scale = Vector3.ONE * (1.0 - 1.6 * beat)


func _pan(s: Dictionary) -> void:
	var b: float = s.get("butter", 0.0)
	var egg: float = s.get("egg", 0.0)
	var fold: float = s.get("fold", 0.0)
	var base := 0.0075
	if b > 0.0:
		var melt: float = s.get("melt", 0.0)
		var brown: float = s.get("brown", 0.0)
		if melt < 0.98:
			var pat: MeshInstance3D = _bit("pat", func():
				var m := MeshInstance3D.new()
				var c := BoxMesh.new()
				c.size = Vector3(0.036, 0.016, 0.03)
				m.mesh = c
				m.material_override = J.paint(Color(0.99, 0.87, 0.48), 0.35)
				return m)
			pat.position = Vector3(0.012 * melt, base + 0.008 * (1.0 - melt), 0.01)
			pat.scale = Vector3(1.0 - 0.35 * melt, 1.0 - 0.9 * melt, 1.0 - 0.35 * melt)
		if melt > 0.03 and egg < 0.98:
			var o: MeshInstance3D = _bit("butter", _goo.bind(pool()))
			var r := 0.03 + 0.077 * sqrt(melt)
			o.scale = Vector3(r, 1, r)
			o.position.y = base + 0.0012
			var foam: float = s.get("foam", 0.0)
			_set(o, {"tint": Color(0.98, 0.79, 0.26).lerp(Color(0.42, 0.2, 0.06), clampf(brown, 0.0, 1.0)), "firm": 0.0, "curd": 0.0, "burnt": clampf(brown - 0.8, 0.0, 1.0), "froth": 0.75 * foam * (1.0 - 0.6 * clampf(brown, 0.0, 1.0)) * (0.85 + 0.15 * sin(s.get("t", 0.0) * 9.0)), "thick": 0.006, "swirl": 0.0})
	if egg > 0.0:
		var firm: float = clampf(s.get("set", 0.0), 0.0, 1.0)
		var burnt: float = clampf((s.get("set", 0.0) - 1.25) * 1.1, 0.0, 1.0)
		var cake: bool = s.get("dish", "") == "pancake"
		var c := Color(0.99, 0.68, 0.11).lerp(Color(0.99, 0.8, 0.27), firm) if not cake else Color(0.97, 0.89, 0.66).lerp(Color(0.86, 0.6, 0.28), s.get("gold", 0.0))
		if fold > 0.95 and not cake:
			var o: MeshInstance3D = _bit("roll", _goo.bind(roll()))
			o.position = Vector3(0, base, 0.012)
			o.scale = Vector3.ONE * 0.95
			_set(o, {"tint": c, "firm": 1.0, "curd": 0.2, "burnt": maxf(0.17, burnt), "froth": 0.0, "thick": 0.005, "swirl": 0.0})
		else:
			var wet: bool = firm < 0.3 and not cake and egg > 0.9  # it runs up to the wall of the pan
			var p: MeshInstance3D = _bit("wet" if wet else "goo", _goo.bind(pool(wet)))
			var r: float = (0.111 if not cake else 0.085) * sqrt(clampf(egg, 0.05, 1.0))
			var k: float = clampf(s.get("stir", 0.0), 0.0, 1.0)
			p.scale = Vector3(r, 1, r * (1.0 - 0.55 * fold))
			p.position = Vector3(0, base + 0.004 + 0.004 * firm + 0.008 * fold, 0.05 * fold)
			_set(p, {"tint": c, "firm": firm, "curd": k, "burnt": burnt, "froth": 0.3 * (1.0 - firm) if not cake else 0.6 * smoothstep(0.3, 0.6, firm) * (1.0 - s.get("gold", 0.0)), "thick": 0.005 + 0.012 * k * (1.0 + 1.5 * fold), "swirl": s.get("swirl", 0.0)})
	var smoke: float = s.get("smoke", 0.0)
	if smoke > 0.03:
		puff("smoke", Vector3(0, 0.04, 0), Color(0.32, 0.3, 0.29, 0.8), Vector2(0.34, 1.1), clampf(smoke, 0.0, 1.0), 3)
	elif s.get("warm", 0.0) > 0.6 and (egg > 0.0 or b > 0.0):
		puff("steam", Vector3(0, 0.03, 0), Color(1, 1, 1, 0.30), Vector2(0.17, 0.42), clampf(0.4 * s.warm, 0.0, 1.0), 2)


func _plate(s: Dictionary) -> void:
	if s.get("dish", "") == "":
		return
	var at: Vector2 = s.get("slip", Vector2.ZERO)
	var c := Vector3(at.x, 0.011, at.y)
	var burnt: float = clampf((s.get("set", 1.0) - 1.25) * 1.1, 0.0, 1.0)
	match s.dish:
		"omelette":
			var o: MeshInstance3D = _bit("roll", _goo.bind(roll()))
			o.position = c
			_set(o, {"tint": Color(0.99, 0.8, 0.27), "firm": 1.0, "curd": 0.2, "burnt": maxf(0.17, burnt), "froth": 0.0, "thick": 0.005, "swirl": 0.0})
		"scramble":
			if s.get("toast", 0):
				_toast(c + Vector3(0, 0.004, 0))
			var p: MeshInstance3D = _bit("goo", _goo.bind(pool()))
			p.scale = Vector3(0.062, 1, 0.056)
			p.position = c + Vector3(0, 0.024 if s.get("toast", 0) else 0.012, 0)
			_set(p, {"tint": Color(0.99, 0.8, 0.27), "firm": 1.0, "curd": 1.0, "burnt": burnt, "froth": 0.0, "thick": 0.026, "swirl": 0.0})
		"pancake":
			for i in int(s.get("n", 1)):
				var p: MeshInstance3D = _bit("cake%d" % i, func():
					var j := J.new()
					j.turned(J.paint(Color(0.86, 0.62, 0.3), 0.7), Vector3.ZERO, [[0.0, 0.0], [0.074, 0.0], [0.08, 0.005], [0.077, 0.011], [0.07, 0.013], [0.0, 0.0125]], 28)
					return j.node())
				p.position = c + Vector3(0.006 * sin(i * 2.4), 0.0125 * i, 0.006 * cos(i * 1.7))
			if s.get("honey", 0):
				var h: MeshInstance3D = _bit("goo", _goo.bind(pool()))
				h.scale = Vector3(0.05, 1, 0.05)
				h.position = c + Vector3(0, 0.0135 * s.get("n", 1), 0)
				_set(h, {"tint": Color(0.85, 0.42, 0.05), "firm": 0.0, "curd": 0.0, "burnt": 0.0, "froth": 0.0, "thick": 0.001, "swirl": 0.0})
		"boiled":
			if s.get("toast", 0):
				_toast(c + Vector3(0.045, 0.004, 0.02))
			var e: MeshInstance3D = _bit("egg", func():
				var j := J.new()
				j.turned(J.paint(Color(0.95, 0.94, 0.9), 0.3), Vector3(-0.055, 0.0, 0), [[0.0, 0.0], [0.03, 0.0], [0.013, 0.012], [0.012, 0.018], [0.026, 0.03], [0.027, 0.045], [0.025, 0.046], [0.0, 0.036]], 22)
				j.turned(J.paint(Color(0.87, 0.66, 0.48), 0.5), Vector3(-0.055, 0.03, 0), [[0.0, 0.0], [0.014, 0.004], [0.021, 0.015], [0.022, 0.026], [0.017, 0.042], [0.008, 0.052], [0.0, 0.054]], 20)
				return j.node())
			e.position = c
		"salad":
			pass
	if s.get("herbs", 0.0) > 0.0:
		var top: float = {"omelette": 0.037, "scramble": 0.045 if s.get("toast", 0) else 0.03}.get(s.dish, 0.02)
		var g: MeshInstance3D = _bit("herbs", func():
			var j := J.new()
			var q := RandomNumberGenerator.new()
			q.seed = 5
			for i in 46:
				var x := q.randfn(0, 0.034)
				var z := q.randfn(0.003, 0.014)
				var h := -absf(z) * 0.28 - 0.09 * maxf(0.0, absf(x) - 0.07)
				j.box(J.paint([Color(0.24, 0.5, 0.14), Color(0.35, 0.62, 0.2), Color(0.16, 0.4, 0.12)][i % 3], 0.6), Transform3D(Basis.from_euler(Vector3(q.randf(), q.randf() * 6.0, q.randf())), Vector3(clampf(x, -0.085, 0.085), h, z)), Vector3(0.007, 0.002, 0.003), 0.0)
			return j.node())
		g.position = c + Vector3(0, top, 0)
	if s.get("warm", 0.0) > 0.35:
		puff("steam", c + Vector3(0, 0.03, 0), Color(1, 1, 1, 0.26), Vector2(0.13, 0.3), clampf(s.warm, 0.0, 1.0), 2)


func _toast(at: Vector3) -> void:
	var t: MeshInstance3D = _bit("toast", func():
		var j := J.new()
		j.box(J.paint(Color(0.78, 0.5, 0.24), 0.9), Vector3(0, 0.007, 0), Vector3(0.11, 0.014, 0.105), 0.006)
		j.box(J.paint(Color(0.45, 0.24, 0.1), 0.9), Vector3(0, 0.0065, 0), Vector3(0.116, 0.011, 0.111), 0.006)
		return j.node())
	t.position = at


func _cup(s: Dictionary) -> void:
	var full: float = s.get("full", 0.0)
	if full <= 0.02:
		return
	var deep: float = s.get("deep", 0.09)
	var p: MeshInstance3D = _bit("goo", _goo.bind(pool(true)))
	var tilt: Vector2 = s.get("slip", Vector2.ZERO)
	p.scale = Vector3.ONE * s.get("wide", 0.034)
	p.position.y = deep * (0.15 + 0.72 * full)
	p.rotation = Vector3(tilt.y * 6.0, 0, -tilt.x * 6.0)
	var c: Color = {"coffee": Color(0.2, 0.1, 0.045), "juice": Color(1.0, 0.6, 0.08), "milk": Color(0.96, 0.95, 0.92), "water": Color(0.7, 0.82, 0.88), "tea": Color(0.55, 0.26, 0.06)}.get(s.get("what", "coffee"), Color(0.2, 0.1, 0.05))
	_set(p, {"tint": c, "firm": 0.0, "curd": 0.0, "burnt": 0.0, "froth": 0.5 if s.get("what", "") == "coffee" else 0.0, "thick": 0.001, "swirl": 0.0})
	if s.get("warm", 0.0) > 0.3 and s.get("what", "") in ["coffee", "tea"]:
		puff("steam", Vector3(0, deep, 0), Color(1, 1, 1, 0.3), Vector2(0.09, 0.24), s.warm, 2)


func _pot(s: Dictionary) -> void:
	var full: float = s.get("water", 0.0)
	if full <= 0.02:
		return
	var p: MeshInstance3D = _bit("goo", _goo.bind(pool(true)))
	p.scale = Vector3(0.093, 1, 0.093)
	p.position.y = 0.012 + 0.075 * full
	var boil: float = clampf(s.get("boil", 0.0), 0.0, 1.0)
	_set(p, {"tint": Color(0.62, 0.74, 0.8), "firm": 0.0, "curd": 0.0, "burnt": 0.0, "froth": boil * (0.8 + 0.2 * sin(s.get("t", 0.0) * 13.0)), "thick": 0.012 * boil + 0.001, "swirl": 0.4 * sin(s.get("t", 0.0) * 2.0) * boil})
	for i in int(s.get("eggs", 0)):
		var e: MeshInstance3D = _bit("egg%d" % i, func():
			var m := MeshInstance3D.new()
			var b := SphereMesh.new()
			b.radius = 0.022
			b.height = 0.056
			m.mesh = b
			m.material_override = J.paint(Color(0.87, 0.66, 0.48), 0.35)
			m.rotation = Vector3(0, i * 1.3, PI / 2)
			return m)
		e.position = Vector3(cos(i * 2.2 + 0.4) * 0.04, 0.012 + 0.075 * full - 0.008 + 0.004 * boil * sin(s.get("t", 0.0) * 11.0 + i), sin(i * 2.2 + 0.4) * 0.04)
	if boil > 0.25:
		puff("steam", Vector3(0, 0.1, 0), Color(1, 1, 1, 0.34), Vector2(0.2, 0.55), boil, 3)
