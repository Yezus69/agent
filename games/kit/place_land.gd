extends RefCounted
## LAND: open country from a height function, with ways, rivers, lakes, sea, woods, grass, floating islands.
##
##     var land = Place.Land.new(place, {"wide": 200, "deep": 200, "kind": "hills", "high": 10})     # the shape of the ground, not yet drawn
##     var h = land.level(20, -30, 12.0)                                         # a flat piece for a house, blended into the hill. -> its height
##     land.path([Vector2(-80, 60), Vector2(-20, 10), Vector2(20, -18)], "road", "house door", 3.0)     # evened out, painted, with spots and roads
##     land.river([Vector2(-100, -60), Vector2(0, -50), Vector2(100, -70)], 8.0)
##     land.raise("green")                                                       # NOW ground, water and roads are made; before: everything that shapes the land, after: everything on it
##     land.scatter(["tree"], 800, {"tall": Vector2(5, 11), "woods": 0.6})       # off ways, water and claimed places by itself
##     land.scatter(["rock"], 150, {"tall": Vector2(0.5, 2.5), "solid": "box", "steep": 60.0})
##     land.grass(30000)
##     place.prop("well", land.on(4, 7))                                         # on() is the point on the ground, y() its height
##
## Kinds: meadow hills island (with land.sea(0.0)) canyon mountain dunes swamp snow flat, or your own "height": func(x, z): return metres. The middle of the land is place.frame.
## Colours for raise(): green autumn desert snow swamp volcano moon cave town, or a dictionary like those in LOOKS. raise(colours, 14.0): snow above 14 m.
## Paths over a stream or a gorge: end the path at the edge, place.bridge(a, b), go on with another path that starts at the other end.
## claim(x, z, radius) keeps trees and grass away from what you build. Unseen walls stand around the land ({"closed": false} takes them away); beyond them the country goes on to the horizon.
## Water, lava and mud are zones as well (place.zone_at). Bodies sink into them: swimming is the hero's own business.

var p  # the Place
var r: RandomNumberGenerator
var wide := 160.0  ## metres in x
var deep := 160.0  ## metres in z
var step := 2.0  ## metres between two points of the ground
var nx := 81
var nz := 81
var ys := PackedFloat32Array()  ## heights, row by row
var busy := PackedByteArray()  ## per metre: 1 a way, 2 water, 3 something stands here
var closed := true  ## unseen walls stand around the land and more country is drawn beyond them
var sea_at := -1000.0  ## height of the sea, if there is one
var look := {}
var _paint: Image
var _paint_scale := 0.4
var holes := []  ## Rect2 (x, z): no ground here, for cellars and shafts; whole squares of `step` metres are left out, cover the edge yourself
var _ways := []
var _kept := 0


## what: {"wide", "deep", "step", "height": func(x, z) -> metres, "kind": "meadow" | "hills" | "island" | "canyon" | "mountain" | "dunes" | "swamp" | "snow" | "flat", "high": metres, "scale": metres of one hill}
## The land lies around the origin of the place: x from -wide/2 to wide/2, z from -deep/2 to deep/2.
func _init(place, what := {}) -> void:
	p = place
	r = p.r
	wide = what.get("wide", wide)
	deep = what.get("deep", deep)
	step = what.get("step", step)
	closed = what.get("closed", true)
	nx = int(wide / step) + 1
	nz = int(deep / step) + 1
	busy.resize(int(wide) * int(deep))
	if p.seen:
		_paint = Image.create_empty(int(wide / _paint_scale), int(deep / _paint_scale), false, Image.FORMAT_R8)
	var f: Callable = what.get("height", Callable())
	if not f.is_valid():
		f = shape(what.get("kind", "hills"), what.get("high", 8.0), what.get("scale", 60.0))
	ys.resize(nx * nz)
	for j in nz:
		for i in nx:
			ys[j * nx + i] = f.call(i * step - wide / 2, j * step - deep / 2)


## A height function of one of the kinds. Combine it with your own: var f = land.shape("hills", 6, 50); func(x, z): return maxf(f.call(x, z), 2.0)
func shape(kind: String, high := 8.0, scale := 60.0) -> Callable:
	var a := FastNoiseLite.new()
	a.seed = r.randi() % 100000
	a.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	a.frequency = 1.0 / scale
	a.fractal_octaves = 4
	a.fractal_gain = 0.42
	var b := FastNoiseLite.new()
	b.seed = a.seed + 77
	b.frequency = 0.6 / scale
	b.fractal_octaves = 3
	var hw := wide / 2
	var hd := deep / 2
	match kind:
		"flat":
			return func(_x: float, _z: float) -> float: return 0.0
		"island":
			return func(x: float, z: float) -> float:
				var d := Vector2(x / hw, z / hd).length() + a.get_noise_2d(x, z) * 0.35
				var k := smoothstep(0.92, 0.5, d)
				return -5.0 + k * (6.2 + high * (0.35 + 0.8 * maxf(0.0, a.get_noise_2d(x * 1.3, z * 1.3) + 0.25)) * smoothstep(0.75, 0.2, d))
		"canyon":
			return func(x: float, z: float) -> float:
				var mid := b.get_noise_2d(z * 1.2, 9.0) * hw * 0.55
				var d := absf(x - mid) + a.get_noise_2d(x * 2.5, z * 2.5) * 9.0
				var s := smoothstep(9.0, 13.0, d) * 0.5 + smoothstep(19.0, 24.0, d) * 0.5
				return s * high + a.get_noise_2d(x * 2.0, z * 2.0) * 0.8
		"mountain":
			return func(x: float, z: float) -> float:
				var d := Vector2(x / hw, z / hd).length()
				return pow(maxf(0.0, 1.0 - d), 1.6) * high * (1.0 + 0.5 * a.get_noise_2d(x, z)) + a.get_noise_2d(x * 1.5, z * 1.5) * high * 0.1
		"dunes":
			return func(x: float, z: float) -> float:
				var w := x * 0.8 + z * 0.35 + a.get_noise_2d(x, z) * 30.0
				var s := fposmod(w / scale, 1.0)
				return high * (smoothstep(0.0, 0.7, s) - smoothstep(0.7, 1.0, s)) * (0.55 + 0.6 * b.get_noise_2d(x, z)) + a.get_noise_2d(x, z) * 1.0
		"swamp":
			return func(x: float, z: float) -> float: return clampf(a.get_noise_2d(x * 2.0, z * 2.0) * 3.2 + 0.25, -1.3, 1.1)
		"meadow":
			return func(x: float, z: float) -> float: return a.get_noise_2d(x, z) * high * 0.5
	return func(x: float, z: float) -> float: return (a.get_noise_2d(x, z) + 0.35 * maxf(0.0, b.get_noise_2d(x, z)) * 2.0) * high


func _i(x: float, z: float) -> int:
	return clampi(roundi((z + deep / 2) / step), 0, nz - 1) * nx + clampi(roundi((x + wide / 2) / step), 0, nx - 1)


## Height of the ground, exactly as bodies feel it.
func y(x: float, z: float) -> float:
	var u := clampf((x + wide / 2) / step, 0.0, nx - 1.001)
	var v := clampf((z + deep / 2) / step, 0.0, nz - 1.001)
	var i := int(u)
	var j := int(v)
	u -= i
	v -= j
	var a := ys[j * nx + i]
	var b := ys[j * nx + i + 1]
	var c := ys[(j + 1) * nx + i]
	var d := ys[(j + 1) * nx + i + 1]
	if u + v < 1.0:
		return a + (b - a) * u + (c - a) * v
	return d + (c - d) * (1.0 - u) + (b - d) * (1.0 - v)


func on(x: float, z: float, up := 0.0) -> Vector3:
	return Vector3(x, y(x, z) + up, z)


## How steep it is, in degrees.
func steep(x: float, z: float) -> float:
	var gx := (y(x + step, z) - y(x - step, z)) / (2 * step)
	var gz := (y(x, z + step) - y(x, z - step)) / (2 * step)
	return rad_to_deg(atan(Vector2(gx, gz).length()))


func _busy(x: float, z: float) -> int:
	var i := int(x + wide / 2)
	var j := int(z + deep / 2)
	return busy[j * int(wide) + i] if i >= 0 and j >= 0 and i < int(wide) and j < int(deep) else 9


## Keeps a round piece of land free of trees and grass. what: 1 way, 2 water, 3 building, 4 a thing grass may touch
func claim(x: float, z: float, radius: float, what := 3) -> void:
	for j in range(maxi(0, int(z + deep / 2 - radius)), mini(int(deep), int(z + deep / 2 + radius) + 1)):
		for i in range(maxi(0, int(x + wide / 2 - radius)), mini(int(wide), int(x + wide / 2 + radius) + 1)):
			if Vector2(i + 0.5 - wide / 2 - x, j + 0.5 - deep / 2 - z).length() <= radius:
				busy[j * int(wide) + i] = what


## Levels a round piece of land to height h (NAN: what it has in the middle), blending into the land around it over `edge` metres. -> that height
func level(x: float, z: float, radius: float, h := NAN, edge := 6.0) -> float:
	if is_nan(h):
		h = y(x, z)
	var n := ceili((radius + edge) / step) + 1
	var ci := roundi((x + wide / 2) / step)
	var cj := roundi((z + deep / 2) / step)
	for j in range(maxi(0, cj - n), mini(nz, cj + n + 1)):
		for i in range(maxi(0, ci - n), mini(nx, ci + n + 1)):
			var d := Vector2(i * step - wide / 2 - x, j * step - deep / 2 - z).length()
			var k := smoothstep(radius + edge, radius + step * 0.75, d)
			if k > 0:
				ys[j * nx + i] = lerpf(ys[j * nx + i], h, k)
	return h


## A smooth line through points (x, z), a point every `every` metres.
func line(points: Array, every := 2.0) -> PackedVector2Array:
	var c := Curve2D.new()
	for i in points.size():
		var a: Vector2 = points[maxi(0, i - 1)]
		var b: Vector2 = points[mini(points.size() - 1, i + 1)]
		var t := (b - a) / 6.0
		c.add_point(points[i], -t, t)
	c.bake_interval = every / 4
	var out := PackedVector2Array()
	var n := maxi(1, ceili(c.get_baked_length() / every))
	for i in n + 1:
		out.append(c.sample_baked(c.get_baked_length() * i / n))
	return out


## A way through the points (Vector2 x, z): the land along it is evened out so that it can be walked, its surface painted, spots and roads for the teacher laid.
## The ends join spots named `from` and `to` (made if they do not exist yet). hard: steepest climb (metres per metre).
func path(points: Array, from: String, to: String, width := 3.0, hard := 0.45, paint := true) -> void:
	var l := line(points, 1.5)
	var h := PackedFloat32Array()
	for q in l:
		h.append(y(q.x, q.y))
	var h0 := h[0]
	var h1 := h[-1]
	var long := 0.0
	for i in range(1, l.size()):
		long += l[i].distance_to(l[i - 1])
	hard = maxf(hard, absf(h1 - h0) / maxf(long, 0.1) * 1.05)  # both ends stay where they are
	for rounds in 6:
		for i in range(1, h.size() - 1):
			h[i] = (h[i - 1] + 2 * h[i] + h[i + 1]) / 4
	for rounds in 6:  # no steeper than allowed
		h[0] = h0
		for i in range(1, h.size()):
			var d := l[i].distance_to(l[i - 1]) * hard
			h[i] = clampf(h[i], h[i - 1] - d, h[i - 1] + d)
		h[-1] = h1
		for i in range(h.size() - 2, -1, -1):
			var d := l[i].distance_to(l[i + 1]) * hard
			h[i] = clampf(h[i], h[i + 1] - d, h[i + 1] + d)
	_bed(l, h, width / 2 + 0.4, 4.0, paint, 1)
	_ways.append([l, from, to, width])


## Presses a band of land along a line to the heights h.
func _bed(l: PackedVector2Array, h: PackedFloat32Array, half: float, edge: float, paint: bool, what: int) -> void:
	var near := {}
	var far := half + edge + step
	for k in l.size():
		var q := l[k]
		for j in range(maxi(0, floori((q.y - far + deep / 2) / step)), mini(nz, ceili((q.y + far + deep / 2) / step) + 1)):
			for i in range(maxi(0, floori((q.x - far + wide / 2) / step)), mini(nx, ceili((q.x + far + wide / 2) / step) + 1)):
				var d := Vector2(i * step - wide / 2, j * step - deep / 2).distance_squared_to(q)
				var id := j * nx + i
				if not near.has(id) or d < near[id].x:
					near[id] = Vector2(d, h[k])
	for id in near:
		var k := smoothstep(half + edge, half + step * 0.5, sqrt(near[id].x))
		if k > 0:
			ys[id] = lerpf(ys[id], near[id].y, k)
	for q in l:
		claim(q.x, q.y, half + 0.6, what)
	if paint and _paint:
		for q in l:
			_dab(q.x, q.y, half)


func _dab(x: float, z: float, radius: float) -> void:
	var u := (x + wide / 2) / _paint_scale
	var v := (z + deep / 2) / _paint_scale
	var rad := radius / _paint_scale
	for j in range(maxi(0, int(v - rad - 1)), mini(_paint.get_height(), int(v + rad + 2))):
		for i in range(maxi(0, int(u - rad - 1)), mini(_paint.get_width(), int(u + rad + 2))):
			var k := clampf((rad - Vector2(i + 0.5 - u, j + 0.5 - v).length()) / (0.4 * rad) , 0.0, 1.0)
			if k > _paint.get_pixel(i, j).r:
				_paint.set_pixel(i, j, Color(k, 0, 0))


## A river through the points, deepest `down` metres, its water flowing downhill. Returns its line. what: "water" or "lava"
func river(points: Array, width := 7.0, down := 1.6, what := "water") -> PackedVector2Array:
	var l := line(points, 2.0)
	var h := PackedFloat32Array()
	for q in l:
		h.append(y(q.x, q.y))
	for rounds in 4:
		for i in range(1, h.size() - 1):
			h[i] = (h[i - 1] + 2 * h[i] + h[i + 1]) / 4
	if h[0] < h[-1]:
		for i in range(h.size() - 2, -1, -1):
			h[i] = minf(h[i], h[i + 1])
	else:
		for i in range(1, h.size()):
			h[i] = minf(h[i], h[i - 1])
	var bed := PackedFloat32Array()
	for x in h:
		bed.append(x - down)
	_bed(l, bed, width * 0.28, width * 0.42, false, 2)
	for q in l:
		claim(q.x, q.y, width / 2 + 0.5, 2)
	rivers.append([l, h, width, what])
	return l


var rivers := []
var lakes := []


## A lake: the land sinks to `down` metres below the water in a round piece. -> height of the water
func lake(x: float, z: float, radius: float, down := 2.0, what := "water") -> float:
	var h := 1e9
	for i in 12:
		h = minf(h, y(x + sin(TAU * i / 12) * radius, z + cos(TAU * i / 12) * radius))
	h -= 0.3
	level(x, z, radius * 0.55, h - down, radius * 0.5)
	claim(x, z, radius, 2)
	lakes.append([x, z, radius + 3.0, h, what])
	return h


## Everything below this height is under the sea, which goes on to the horizon.
func sea(h := 0.0, what := "water") -> void:
	sea_at = h
	lakes.append([0.0, 0.0, -1.0, h, what])
	for j in int(deep):
		for i in int(wide):
			if y(i + 0.5 - wide / 2, j + 0.5 - deep / 2) < h + 0.25:
				busy[j * int(wide) + i] = 2


const LOOKS := {
	"green": {"flat": "leafy grass", "steep": "rock cliff", "path": "dirt", "shore": "sand", "top": "snow", "root": Color(0.09, 0.17, 0.04), "tip": Color(0.42, 0.58, 0.17), "tint": Color(0.85, 1.05, 0.7), "tint2": Color(1.05, 1.0, 0.65)},
	"autumn": {"flat": "forest floor leaves", "steep": "rock cliff", "path": "dirt", "shore": "gravel", "top": "snow", "root": Color(0.2, 0.13, 0.04), "tip": Color(0.72, 0.5, 0.16), "tint": Color(1.1, 0.95, 0.7), "tint2": Color(1.2, 0.8, 0.5)},
	"desert": {"flat": "sand", "steep": "sandstone rock cliff", "path": "rocky ground", "shore": "sand", "top": "sand", "root": Color(0.4, 0.32, 0.15), "tip": Color(0.75, 0.65, 0.35), "tint": Color(1.1, 0.95, 0.75), "tint2": Color(1.15, 0.85, 0.65), "steep_tint": Color(1.2, 0.85, 0.65)},
	"snow": {"flat": "snow", "steep": "rock cliff", "path": "gravel", "shore": "gravel", "top": "snow", "root": Color(0.5, 0.55, 0.6), "tip": Color(0.8, 0.85, 0.9), "tint": Color(1, 1, 1.05), "tint2": Color(0.92, 0.96, 1.05)},
	"swamp": {"flat": "moss", "steep": "mud", "path": "mud", "shore": "mud", "top": "moss", "root": Color(0.08, 0.12, 0.04), "tip": Color(0.35, 0.42, 0.14), "tint": Color(0.75, 0.8, 0.5), "tint2": Color(0.6, 0.6, 0.4)},
	"volcano": {"flat": "burned ground", "steep": "rock cliff", "path": "gravel", "shore": "burned ground", "top": "burned ground", "root": Color(0.1, 0.08, 0.06), "tip": Color(0.3, 0.25, 0.2), "tint": Color(0.7, 0.62, 0.6), "tint2": Color(0.55, 0.5, 0.5), "steep_tint": Color(0.55, 0.48, 0.48)},
	"moon": {"flat": "moon ground", "steep": "moon ground", "path": "moon ground", "shore": "moon ground", "top": "moon ground", "root": Color.BLACK, "tip": Color.GRAY, "tint": Color(1, 1, 1), "tint2": Color(0.8, 0.8, 0.85)},
	"cave": {"flat": "rocky ground", "steep": "rock cliff", "path": "gravel", "shore": "gravel", "top": "gravel", "root": Color(0.1, 0.1, 0.1), "tip": Color(0.3, 0.3, 0.3), "tint": Color(0.8, 0.76, 0.72), "tint2": Color(0.65, 0.65, 0.72), "steep_tint": Color(0.85, 0.82, 0.8)},
	"town": {"flat": "cobblestones", "steep": "stone wall", "path": "paving", "shore": "gravel", "top": "snow", "root": Color(0.1, 0.17, 0.05), "tip": Color(0.4, 0.55, 0.2), "tint": Color(1, 1, 1), "tint2": Color(0.9, 0.9, 0.92)},
}


## The surface everything of this land wears; also for islands and caves of the same country. words: a name from LOOKS or a dictionary like them. top: height where snow begins
func material(words, top := 1000.0) -> ShaderMaterial:
	look = LOOKS.get(words, LOOKS.green) if words is String else words
	var m := ShaderMaterial.new()
	m.shader = preload("res://kit/place_ground.gdshader")
	var scales := []
	for k in ["flat", "steep", "path", "shore", "top"]:
		var s: StandardMaterial3D = p.surface(look[k])
		m.set_shader_parameter(k + "_a", s.albedo_texture)
		if k in ["flat", "steep", "path"]:
			m.set_shader_parameter(k + "_n", s.normal_texture)
		scales.append(minf(s.uv1_scale.x, 0.5) * (0.6 if k == "steep" else 0.9))
	m.set_shader_parameter("scale_a", Vector4(scales[0], scales[1], scales[2], scales[3]))
	for k in [["flat_tint", "tint"], ["flat_tint2", "tint2"], ["steep_tint", "steep_tint"], ["path_tint", "path_tint"]]:
		var c: Color = look.get(k[1], Color.WHITE)
		if p.style == "toon":  # these surfaces have strong colours already
			c = c.lerp(Color.WHITE, 0.65)
		m.set_shader_parameter(k[0], Vector3(c.r, c.g, c.b))
	m.set_shader_parameter("shore", sea_at + 0.6)
	m.set_shader_parameter("top", top)
	m.set_shader_parameter("bump", 0.35 if p.style in ["toon", "painted"] else 0.9)
	return m


## Builds the ground, the water and the teacher's roads along the ways. Call it after level, path, river, lake and sea, before scatter and grass.
func raise(words = "green", top := 1000.0) -> void:
	var faces := PackedVector3Array()
	faces.resize((nx - 1) * (nz - 1) * 6)
	var n := 0
	for j in nz - 1:
		for i in nx - 1:
			if _open(i, j):
				continue
			var a := Vector3(i * step - wide / 2, ys[j * nx + i], j * step - deep / 2)
			var b := Vector3(a.x + step, ys[j * nx + i + 1], a.z)
			var c := Vector3(a.x, ys[(j + 1) * nx + i], a.z + step)
			var d := Vector3(a.x + step, ys[(j + 1) * nx + i + 1], a.z + step)
			faces[n] = a
			faces[n + 1] = b
			faces[n + 2] = c
			faces[n + 3] = b
			faces[n + 4] = d
			faces[n + 5] = c
			n += 6
	faces.resize(n)
	var s := ConcavePolygonShape3D.new()
	s.set_faces(faces)
	var body := StaticBody3D.new()
	var o := body.create_shape_owner(body)
	body.shape_owner_add_shape(o, s)
	body.transform = p.frame
	p.add_child(body)
	look = LOOKS.get(words, LOOKS.green) if words is String else words
	if p.seen:
		var m := material(words, top)
		var t := ImageTexture.create_from_image(_paint)
		m.set_shader_parameter("mask", t)
		m.set_shader_parameter("area", Vector4(p.frame.origin.x - wide / 2, p.frame.origin.z - deep / 2, wide, deep))
		_draw_ground(m)
		if closed:
			_beyond(m)
	for l in lakes:
		if l[2] < 0:
			var far := 900.0 if l[4] == "water" else 200.0
			_sheet(PackedVector3Array([Vector3(-far, l[3], -far), Vector3(far, l[3], -far), Vector3(far, l[3], far), Vector3(-far, l[3], far)]), l[4], Vector2.ZERO)
			p.zone(l[4], Vector3(0, l[3] - 30, 0), Vector3(wide * 3, 30, deep * 3))
		else:
			_sheet(PackedVector3Array([Vector3(l[0] - l[2], l[3], l[1] - l[2]), Vector3(l[0] + l[2], l[3], l[1] - l[2]), Vector3(l[0] + l[2], l[3], l[1] + l[2]), Vector3(l[0] - l[2], l[3], l[1] + l[2])]), l[4], Vector2.ZERO)
			p.zone(l[4], Vector3(l[0], l[3] - 6, l[1]), Vector3(l[2] * 2, 6, l[2] * 2), {"where": func(q: Vector3) -> bool: return Vector2(q.x - l[0], q.z - l[1]).length() < l[2]})
	for v in rivers:
		_river(v)
	for w in _ways:
		roads(w[0], w[1], w[2], w[3])
	if closed:  # nobody falls over the edge of the world
		for e in [Vector3(1, 0, 0), Vector3(-1, 0, 0), Vector3(0, 0, 1), Vector3(0, 0, -1)]:
			p.block(Vector3(e.x * (wide / 2 + 0.6), -60, e.z * (deep / 2 + 0.6)), Vector3(1.4 if e.x else wide + 4, 200, 1.4 if e.z else deep + 4))


## The country goes on to the horizon. Nobody gets there, but everybody sees it.
func _beyond(m: Material) -> void:
	var rim := PackedVector3Array()
	var mean := 0.0
	for k in 2 * (nx + nz - 2):
		var i := k if k < nx - 1 else nx - 1 if k < nx + nz - 2 else 2 * nx + nz - 3 - k if k < 2 * nx + nz - 3 else 0
		var j := 0 if k < nx - 1 else k - nx + 1 if k < nx + nz - 2 else nz - 1 if k < 2 * nx + nz - 3 else 2 * (nx + nz - 2) - k
		rim.append(Vector3(i * step - wide / 2, ys[j * nx + i], j * step - deep / 2))
		mean += rim[k].y / (2 * (nx + nz - 2))
	if mean < sea_at + 0.3:
		return
	var hills := FastNoiseLite.new()
	hills.seed = p.q.randi() % 100000
	hills.frequency = 0.006
	var v := PackedVector3Array()
	var no := PackedVector3Array()
	var c := PackedColorArray()
	var ix := PackedInt32Array()
	var n := rim.size() + 1
	var far := [0.0, 8.0, 24.0, 60.0, 130.0, 260.0, 520.0]
	for k in far.size():
		for i in n:
			var e := rim[i % rim.size()]
			var out: float = 1.0 + far[k] * 2.0 / minf(wide, deep)
			var h := mean + hills.get_noise_2d(e.x * out, e.z * out) * 60.0 * smoothstep(10.0, 260.0, far[k])
			v.append(Vector3(e.x * out, lerpf(e.y, maxf(h, sea_at - 2.0) if sea_at < -500 else h, smoothstep(0.0, 60.0, far[k])), e.z * out))
			no.append(Vector3.ZERO)
			c.append(Color.WHITE)
	for k in far.size() - 1:
		for i in n - 1:
			var a := k * n + i
			for t in [[a + n, a + n + 1, a], [a + n + 1, a + 1, a]]:
				var up: Vector3 = (v[t[2]] - v[t[0]]).cross(v[t[1]] - v[t[0]])
				for g in t:
					no[g] += up
					ix.append(g)
	for i in no.size():
		no[i] = no[i].normalized() if no[i].y > 0 else -no[i].normalized()
	mesh(v, no, c, ix, m, false)


func _draw_ground(m: Material) -> void:
	var part := 24
	for cj in range(0, nz - 1, part):
		for ci in range(0, nx - 1, part):
			var v := PackedVector3Array()
			var no := PackedVector3Array()
			var c := PackedColorArray()
			var ix := PackedInt32Array()
			var w := mini(part, nx - 1 - ci) + 1
			var h := mini(part, nz - 1 - cj) + 1
			for j in range(cj, cj + h):
				for i in range(ci, ci + w):
					var here := ys[j * nx + i]
					v.append(Vector3(i * step - wide / 2, here, j * step - deep / 2))
					var l := ys[j * nx + maxi(i - 1, 0)]
					var g := ys[j * nx + mini(i + 1, nx - 1)]
					var u := ys[maxi(j - 1, 0) * nx + i]
					var d := ys[mini(j + 1, nz - 1) * nx + i]
					no.append(Vector3(l - g, 2 * step, u - d).normalized())
					c.append(Color(clampf(1.0 - ((l + g + u + d) / 4 - here) * 0.5 / step, 0.0, 1.0), 1, 1))
			for j in h - 1:
				for i in w - 1:
					if _open(ci + i, cj + j):
						continue
					var a := j * w + i
					ix.append_array([a, a + 1, a + w, a + 1, a + w + 1, a + w])
			mesh(v, no, c, ix, m)


func _open(i: int, j: int) -> bool:
	return not holes.is_empty() and holes.any(func(h): return h.intersects(Rect2(i * step - wide / 2, j * step - deep / 2, step, step)))


## A mesh of one's own with smooth normals.
func mesh(v: PackedVector3Array, no: PackedVector3Array, c: PackedColorArray, ix: PackedInt32Array, m: Material, shadow := true) -> MeshInstance3D:
	var a := []
	a.resize(Mesh.ARRAY_MAX)
	a[Mesh.ARRAY_VERTEX] = v
	a[Mesh.ARRAY_NORMAL] = no
	if c:
		a[Mesh.ARRAY_COLOR] = c
	a[Mesh.ARRAY_INDEX] = ix
	var am := ArrayMesh.new()
	am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
	am.surface_set_material(0, m)
	var o := MeshInstance3D.new()
	o.mesh = am
	o.transform = p.frame
	if not shadow:
		o.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	p.add_child(o)
	return o


func _wet(what: String, flow: Vector2) -> Material:
	var m := ShaderMaterial.new()
	m.shader = preload("res://kit/place_lava.gdshader") if what == "lava" else preload("res://kit/place_water.gdshader")
	if what == "lava":
		m.set_shader_parameter("flow", flow * 0.3 + Vector2(0.05, 0.03))
	else:
		m.set_shader_parameter("flow", flow)
		if what == "swamp":
			m.set_shader_parameter("deep", Color(0.07, 0.10, 0.04))
			m.set_shader_parameter("shallow", Color(0.22, 0.28, 0.12))
			m.set_shader_parameter("clear", 0.7)
			m.set_shader_parameter("waves", 0.25)
			m.set_shader_parameter("foam", 0.0)
	return m


func _sheet(corner: PackedVector3Array, what: String, flow: Vector2) -> void:
	if not p.seen:
		return
	mesh(corner, PackedVector3Array([Vector3.UP, Vector3.UP, Vector3.UP, Vector3.UP]), PackedColorArray(), PackedInt32Array([0, 1, 2, 0, 2, 3]), _wet(what, flow), false)


func _river(q: Array) -> void:
	var l: PackedVector2Array = q[0]
	var h: PackedFloat32Array = q[1]
	var v := PackedVector3Array()
	var no := PackedVector3Array()
	var ix := PackedInt32Array()
	var down := 1.0 if h[0] >= h[-1] else -1.0
	for i in l.size():
		var d := (l[mini(i + 1, l.size() - 1)] - l[maxi(i - 1, 0)]).normalized()
		var s: Vector2 = Vector2(-d.y, d.x) * q[2] * 0.62
		v.append(Vector3(l[i].x - s.x, h[i] - 0.45, l[i].y - s.y))
		v.append(Vector3(l[i].x + s.x, h[i] - 0.45, l[i].y + s.y))
		no.append_array([Vector3.UP, Vector3.UP])
		if i > 0:
			var k := i * 2
			ix.append_array([k - 2, k - 1, k + 1, k - 2, k + 1, k])
		if i % 3 == 0 and i + 3 < l.size():
			var mid := (l[i] + l[i + 3]) / 2
			var push := Vector3(d.x, 0, d.y) * down * 1.2
			var a: Area3D = p.zone(q[3], Vector3(mid.x, minf(h[i], h[i + 3]) - 4.45, mid.y), Vector3(q[2], 4.0, l[i].distance_to(l[i + 3]) + 0.6), {"push": push})
			a.rotation.y += atan2(d.x, d.y)
			p.zones[-1].t = a.transform.affine_inverse()
	if p.seen:
		var way := (l[-1] - l[0]).normalized() * down
		mesh(v, no, PackedColorArray(), ix, _wet(q[3], way * 1.2), false)


## Water falling from a over an edge `wide` metres broad, `down` metres deep, toward `out`.
func fall(top: Vector3, out: Vector3, width: float, down: float, what := "water") -> void:
	if not p.seen:
		return
	var m := ShaderMaterial.new()
	m.shader = preload("res://kit/place_fall.gdshader")
	if what == "lava":
		m.set_shader_parameter("tone", Color(1.0, 0.35, 0.05))
		m.set_shader_parameter("speed", 0.25)
		m.set_shader_parameter("shine", 2.0)
	var side := out.cross(Vector3.UP).normalized() * width / 2
	for layer in 2:
		var v := PackedVector3Array()
		var u := PackedVector2Array()
		var w := PackedVector2Array()
		var no := PackedVector3Array()
		var ix := PackedInt32Array()
		var n := 8
		for i in n + 1:
			var t := float(i) / n
			var at := top + out * (0.4 + (0.9 + 0.3 * layer) * sqrt(t)) - Vector3(0, down * t * t * 0.6 + down * t * 0.4, 0)
			for e in 2:
				v.append(at + side * (1.0 - 2.0 * e) * (1.0 + 0.1 * layer))
				u.append(Vector2(e * width * 0.35 + layer * 3.1, t * down * 0.35))
				w.append(Vector2(e, t))
				no.append(out)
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
		o.transform = p.frame
		p.add_child(o)


## Spots and roads along a line, one about every 7 metres.
func roads(l: PackedVector2Array, from: String, to: String, width := 3.0, how := "walk") -> void:
	var long := 0.0
	for i in range(1, l.size()):
		long += l[i].distance_to(l[i - 1])
	var n := maxi(1, roundi(long / 7.0))
	var last: String = p.spot(from, on(l[0].x, l[0].y), 1.5)
	for k in range(1, n + 1):
		var q := l[(l.size() - 1) * k / n]
		var name_ := to if k == n else "%s > %s %d" % [from, to, k]
		p.spot(name_, on(q.x, q.y), maxf(1.2, width / 2))
		p.road(last, name_, how)
		last = name_


## Many things strewn over the land. what: words or a list of words (each time one by chance). n: how many tries.
## o: {"tall": Vector2(least, most) metres, "solid": "trunk" | "box" | "none", "steep": most degrees, "above", "below": heights, "apart": metres to the next,
##     "where": func(x, z) -> 0..1 how likely, "woods": 0..1 how much they stand in groups, "sink": metres into the ground, "far": metres after which it is not drawn}
func scatter(what, n: int, o := {}) -> int:
	for e in p.roads.slice(_kept):  # nothing grows on the roads laid so far
		var a: Vector3 = p.frame.affine_inverse() * p.spots[e.a].at
		var b: Vector3 = p.frame.affine_inverse() * p.spots[e.b].at
		for i in ceili(a.distance_to(b)) + 1:
			var q := a.move_toward(b, i)
			if absf(q.x) < wide / 2 and absf(q.z) < deep / 2 and absf(q.y - y(q.x, q.z)) < 9 and _busy(q.x, q.z) == 0:
				claim(q.x, q.z, 1.2, 1)
	_kept = p.roads.size()
	var words: Array = what if what is Array else [what]
	var kinds := []
	for w in words:
		for e in p.kinds(w, o.get("kinds", 3)):
			kinds.append(e)
	if kinds.is_empty():
		return 0
	var tall: Vector2 = o.get("tall", Vector2(4, 7))
	var solid: String = o.get("solid", "trunk")
	var most: float = o.get("steep", 32.0)
	var apart: float = o.get("apart", 2.2)
	var g := FastNoiseLite.new()
	g.seed = r.randi() % 100000
	g.frequency = 0.035
	var woods: float = o.get("woods", 0.6)
	var where: Callable = o.get("where", Callable())
	var got := 0
	for i in n:
		var x := r.randf_range(-wide / 2 + 1, wide / 2 - 1)
		var z := r.randf_range(-deep / 2 + 1, deep / 2 - 1)
		var luck := r.randf()
		var pick := r.randi()
		var grow := r.randf()
		var turn := r.randf() * TAU
		if _busy(x, z) != 0 or g.get_noise_2d(x, z) * 1.6 + 0.35 < woods * luck * 1.4:
			continue
		var h := y(x, z)
		if h < maxf(o.get("above", -1e9), sea_at + 0.3) or h > o.get("below", 1e9) or steep(x, z) > most:
			continue
		if where.is_valid() and luck > where.call(x, z):
			continue
		var e: Dictionary = kinds[pick % kinds.size()]
		var t := snappedf(lerpf(tall.x, tall.y, grow * grow), (tall.y - tall.x) / 4.0 + 0.001)
		var size: Vector3 = p.size_of(e, t)
		var crown := maxf(size.x, size.z) / 2
		if crown > 0.8 and range(8).any(func(k): return _busy(x + sin(k * PI / 4) * crown, z + cos(k * PI / 4) * crown) in [1, 3]):
			continue
		p.prop(e, Vector3(x, h - o.get("sink", 0.12), z), turn, t, solid)
		if apart > 0.5:
			claim(x, z, apart, 4)
		got += 1
	return got


## Swaying grass wherever it is green and neither steep nor a way. n: how many tufts are tried. Costs nothing without pictures.
func grass(n := 24000, o := {}) -> void:
	if not p.seen:
		return
	var q: RandomNumberGenerator = p.q
	var tall: float = o.get("tall", 0.42)
	var list := []
	var tone := PackedColorArray()
	var g := FastNoiseLite.new()
	g.seed = q.randi() % 100000
	g.frequency = 0.05
	for i in n:
		var x := q.randf_range(-wide / 2, wide / 2)
		var z := q.randf_range(-deep / 2, deep / 2)
		var b := _busy(x, z)
		if b in [1, 2, 3, 9] or (b == 4 and q.randf() < 0.5):
			continue
		var h := y(x, z)
		if h < sea_at + 1.0 or h > o.get("below", 1e9) or steep(x, z) > 30.0:
			continue
		var v := g.get_noise_2d(x, z)
		if v < o.get("bare", -0.15):
			continue
		var s := tall * (0.7 + 0.7 * q.randf()) * (0.8 + v)
		list.append(p.frame * Transform3D(Basis(Vector3.UP, q.randf() * TAU).scaled(Vector3(tall * 1.5, s, tall * 1.5)), Vector3(x, h - 0.03, z)))
		tone.append(Color(0.9 + 0.35 * v, 1.0, 0.8 + 0.2 * v))
	var m := ShaderMaterial.new()
	m.shader = preload("res://kit/place_grass.gdshader")
	m.set_shader_parameter("root", look.get("root", Color(0.1, 0.2, 0.05)))
	m.set_shader_parameter("tip", look.get("tip", Color(0.42, 0.6, 0.18)))
	m.set_shader_parameter("far", o.get("far", 48.0))
	p.many(tuft(q), m, list, false, o.get("far", 48.0) + 16.0, tone)


## One tuft of blades, one metre high and about one wide.
static func tuft(q: RandomNumberGenerator) -> ArrayMesh:
	var v := PackedVector3Array()
	var u := PackedVector2Array()
	var no := PackedVector3Array()
	for i in 9:
		var a := TAU * i / 9 + q.randf() * 0.5
		var at := Vector3(sin(a), 0, cos(a)) * q.randf_range(0.05, 0.42)
		var side := Vector3(cos(a * 1.7), 0, sin(a * 1.7)) * 0.055
		var lean := Vector3(sin(a), 0, cos(a)) * q.randf_range(0.05, 0.3)
		var h := q.randf_range(0.6, 1.0)
		var mid := at + lean * 0.35 + Vector3(0, h * 0.55, 0)
		var top := at + lean + Vector3(0, h, 0)
		v.append_array([at - side, at + side, mid + side * 0.75, at - side, mid + side * 0.75, mid - side * 0.75, mid - side * 0.75, mid + side * 0.75, top])
		u.append_array([Vector2(0, 0), Vector2(1, 0), Vector2(1, 0.55), Vector2(0, 0), Vector2(1, 0.55), Vector2(0, 0.55), Vector2(0, 0.55), Vector2(1, 0.55), Vector2(0.5, 1)])
	for i in v.size():
		no.append(Vector3.UP)
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = v
	arr[Mesh.ARRAY_TEX_UV] = u
	arr[Mesh.ARRAY_NORMAL] = no
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	return m


## An island in the air: grass on top, a rocky root below. top: middle of its upper side. -> its top is level enough to stand and build on.
func float_island(top: Vector3, radius: float, m: Material, root := 1.1) -> void:
	var around := maxi(12, int(radius * 3))
	var g := FastNoiseLite.new()
	g.seed = r.randi() % 100000
	g.frequency = 0.9 / radius
	var rings := [[0.0, 0.0], [0.45, 0.0], [0.8, -0.005], [0.95, -0.02], [1.02, -0.14], [0.94, -0.42], [0.66, -0.85], [0.38, -1.3 * root], [0.12, -1.75 * root], [0.0, -1.95 * root]]
	var v := PackedVector3Array()
	for k in rings.size():
		for i in around:
			var a := TAU * i / around
			var d := Vector3(sin(a), 0, cos(a))
			var e: float = 1.0 + 0.2 * g.get_noise_2d(d.x * radius * 1.2, d.z * radius * 1.2)
			var rough := 0.0 if k < 3 else g.get_noise_3d(d.x * radius * 3, k * 2.7, d.z * radius * 3) * radius * 0.28
			v.append(top + d * maxf(0.0, rings[k][0] * radius * e + rough * (1.0 if k < 9 else 0.0)) + Vector3(0, rings[k][1] * radius * 0.8 + (rough * 0.4 if k > 4 else 0.0), 0))
	var ix := PackedInt32Array()
	for k in rings.size() - 1:
		for i in around:
			var a := k * around + i
			var b := k * around + (i + 1) % around
			ix.append_array([a, b, a + around, b, b + around, a + around])
	var faces := PackedVector3Array()
	for i in ix:
		faces.append(v[i])
	var s := ConcavePolygonShape3D.new()
	s.set_faces(faces)
	p.shape(s, Transform3D())
	if p.seen:
		var no := PackedVector3Array()
		no.resize(v.size())
		for i in range(0, ix.size(), 3):
			var f := (v[ix[i + 2]] - v[ix[i]]).cross(v[ix[i + 1]] - v[ix[i]])
			for e in 3:
				no[ix[i + e]] += f
		for i in no.size():
			no[i] = no[i].normalized() if no[i].length() > 0 else Vector3.UP
		for i in around:
			no[i] = Vector3.UP
		mesh(v, no, PackedColorArray(), ix, m)
