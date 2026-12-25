extends RefCounted
## Shapes, stuffs and sparkles: what items.gd builds its doors, gems and traps from. Use it for things of your own as well:
## everything added to one maker becomes one mesh with rounded edges, so even a thing of forty parts is cheap to draw.
##
##   const Make := preload("res://kit/items_make.gd")
##   var m := Make.new()
##   m.color = Color("8a5a30")
##   m.box("wood", Vector3(0, 1, 0), Vector3(1, 2, 0.1))                    # stuff, middle, size
##   m.color = Color("555e6b")
##   m.tube("metal", Vector3.ZERO, Vector3(0, 2, 0), 0.05)                  # from, to, radius
##   m.turned("clay", Vector3.ZERO, [[0.2, 0], [0.4, 0.3], [0.1, 0.6]])     # as on a potter's wheel: [radius, height] from below up
##   m.cut("gold", Vector3(0, 1, 0), Make.star(0.3), 0.08)                  # an outline (seen from the front) cut out of a plate
##   m.ball("shiny", Vector3(0, 2.1, 0), 0.1)
##   add_child(m.node())
##
## Instead of a middle you may give a whole Transform3D. m.base moves everything that follows.
## Stuffs: wood metal gold stone clay cloth paint shiny glass gem glow. The color is a vertex color, so one stuff can carry many.
## Outlines: star heart gear arrow key_shape circle shape("star"|"heart"|"moon"|"sun"|"diamond"|"circle"|"square"|"cross").
## Make.sparkle(parent, at, color) a burst when something good happens, Make.puff(...) dust, Make.bits(...) splinters,
## Make.fire(parent, at, size) a lasting flame, Make.lamp(parent, at, color, reach) a small light. None of them touches the game's chance.

const COLORS := {
	"red": Color("e0332e"), "blue": Color("2f73e0"), "green": Color("2fae4b"), "yellow": Color("f4c21f"), "orange": Color("f08327"),
	"purple": Color("9447d6"), "pink": Color("f071b0"), "white": Color("f2f2ee"), "black": Color("26262c"), "silver": Color("c3ccd6"),
	"gold": Color("f7c531"), "brown": Color("7d5230"), "cyan": Color("35c8d8"), "grey": Color("8b919c"),
}
static var style := "toon"  # toon painted real retro
static var blind := DisplayServer.get_name() == "headless"  # nobody looks: leave out what only looks nice
static var stuffs := {}
static var kept := {}

var color := Color.WHITE
var base := Transform3D.IDENTITY
var parts := {}


static func tint(c, or_else := Color.WHITE) -> Color:
	if c is Color:
		return c
	return COLORS.get(c, or_else) if c is String else or_else


# ---- outlines, about one metre wide when size is 0.5 -----------------------------------------------------------------
static func star(size := 0.5, inner := 0.5, points := 5) -> PackedVector2Array:
	var o := PackedVector2Array()
	for i in 2 * points:
		o.append(Vector2.from_angle(PI / 2 + PI * i / points) * size * (1.0 if i % 2 == 0 else inner))
	return o


static func circle(size := 0.5, sides := 20) -> PackedVector2Array:
	var o := PackedVector2Array()
	for i in sides:
		o.append(Vector2.from_angle(TAU * i / sides) * size)
	return o


static func heart(size := 0.5) -> PackedVector2Array:
	var o := PackedVector2Array()
	for i in 28:
		var a := TAU * i / 28
		o.append(Vector2(pow(sin(a), 3) * 16.0, 13 * cos(a) - 5 * cos(2 * a) - 2 * cos(3 * a) - cos(4 * a) + 2.0) * size / 16.0)
	return o


static func gear(size := 0.5, teeth := 10, deep := 0.2) -> PackedVector2Array:
	var o := PackedVector2Array()
	for i in teeth:
		for q in [[0.0, 1.0 - deep], [0.22, 1.0], [0.55, 1.0], [0.77, 1.0 - deep]]:
			o.append(Vector2.from_angle(TAU * (i + q[0]) / teeth) * size * q[1])
	return o


static func blade(size := 0.5, teeth := 14) -> PackedVector2Array:
	var o := PackedVector2Array()
	for i in teeth:
		o.append(Vector2.from_angle(TAU * i / teeth) * size * 0.78)
		o.append(Vector2.from_angle(TAU * (i + 0.75) / teeth) * size)
	return o


static func arrow(size := 0.5) -> PackedVector2Array:  # points up
	return PackedVector2Array([Vector2(0, 1), Vector2(0.8, 0.1), Vector2(0.35, 0.1), Vector2(0.35, -1), Vector2(-0.35, -1), Vector2(-0.35, 0.1), Vector2(-0.8, 0.1)]) * Transform2D(0, Vector2(size, size), 0, Vector2.ZERO)


static func shape(name_: String, size := 0.5) -> PackedVector2Array:
	match name_:
		"star":
			return star(size)
		"heart":
			return heart(size)
		"sun":
			return star(size, 0.7, 10)
		"diamond":
			return PackedVector2Array([Vector2(0, size), Vector2(-0.7 * size, 0), Vector2(0, -size), Vector2(0.7 * size, 0)])
		"square":
			return PackedVector2Array([Vector2(size, size), Vector2(-size, size), Vector2(-size, -size), Vector2(size, -size)]) * Transform2D(0, Vector2(0.8, 0.8), 0, Vector2.ZERO)
		"moon":
			var o := PackedVector2Array()
			for i in 15:
				o.append(Vector2.from_angle(PI * 0.3 + PI * 1.4 * i / 14) * size)
			for i in 13:
				o.append(Vector2(0.42 * size, 0) + Vector2.from_angle(PI * 1.62 - PI * 1.24 * i / 12) * size * 0.82)
			return o
		"cross":
			var a := size * 0.33
			return PackedVector2Array([Vector2(a, size), Vector2(-a, size), Vector2(-a, a), Vector2(-size, a), Vector2(-size, -a), Vector2(-a, -a), Vector2(-a, -size), Vector2(a, -size), Vector2(a, -a), Vector2(size, -a), Vector2(size, a), Vector2(a, a)])
	return circle(size)


# ---- shapes ----------------------------------------------------------------------------------------------------------
func box(stuff: String, at, size: Vector3, round_ := 0.03) -> void:
	var t := _t(at)
	var h := size * 0.5
	var b := minf(round_, 0.45 * minf(h.x, minf(h.y, h.z)))
	var p := _part(stuff)
	var from: int = p.v.size()
	for c in 8:  # every corner thrice, once for each side it belongs to
		var s := Vector3(1 if c & 1 else -1, 1 if c & 2 else -1, 1 if c & 4 else -1)
		for a in 3:
			var q := h - Vector3(b, b, b)
			q[a] = h[a]
			var n := Vector3.ZERO
			n[a] = s[a]
			_v(p, t, q * s, n, Vector2(q.z * s.z, -q.y * s.y) if a == 0 else Vector2(q.x * s.x, q.z * s.z) if a == 1 else Vector2(q.x * s.x, -q.y * s.y))
	for a in 3:
		var u := (a + 1) % 3
		var w := (a + 2) % 3
		for s in 2:
			var c := s << a
			_quad(p, from + 3 * c + a, from + 3 * (c | 1 << u) + a, from + 3 * (c | 1 << u | 1 << w) + a, from + 3 * (c | 1 << w) + a)
			for e in 2:  # the rounding along axis a
				var g := s << u | e << w
				_quad(p, from + 3 * g + u, from + 3 * (g | 1 << a) + u, from + 3 * (g | 1 << a) + w, from + 3 * g + w)
	for c in 8:
		_tri(p, from + 3 * c, from + 3 * c + 1, from + 3 * c + 2)


## Turned on a wheel around the upright axis. outline: [[radius, height], ...] from below up. flat: with facets, as a cut stone.
func turned(stuff: String, at, outline: Array, sides := 16, flat := false) -> void:
	var t := _t(at)
	var p := _part(stuff)
	var ns := []
	for i in outline.size() - 1:
		var d := Vector2(outline[i + 1][0] - outline[i][0], outline[i + 1][1] - outline[i][1])
		ns.append(Vector2(d.y, -d.x).normalized())
	for i in outline.size() - 1:
		if outline[i][0] == outline[i + 1][0] and outline[i][1] == outline[i + 1][1]:
			continue
		var n0: Vector2 = ns[i]
		var n1: Vector2 = ns[i]
		if not flat:
			if i > 0 and ns[i - 1].dot(ns[i]) > 0.6:
				n0 = (ns[i - 1] + ns[i]).normalized()
			if i < ns.size() - 1 and ns[i + 1].dot(ns[i]) > 0.6:
				n1 = (ns[i + 1] + ns[i]).normalized()
		var from: int = p.v.size()
		for s in sides + 1:
			var a := TAU * s / sides
			var d := Vector3(cos(a), 0, sin(a))
			if flat and s < sides:
				var m := Vector3(cos(a + PI / sides), 0, sin(a + PI / sides))
				var e := Vector3(cos(a + TAU / sides), 0, sin(a + TAU / sides))
				var k: int = p.v.size()
				for q in [[d, 0], [e, 0], [e, 1], [d, 1]]:
					_v(p, t, q[0] * outline[i + q[1]][0] + Vector3(0, outline[i + q[1]][1], 0), m * ns[i].x + Vector3(0, ns[i].y, 0), Vector2(a, outline[i + q[1]][1]))
				_quad(p, k, k + 1, k + 2, k + 3)
			elif not flat:
				var u: float = a * maxf(0.1, maxf(outline[i][0], outline[i + 1][0]))
				_v(p, t, d * outline[i][0] + Vector3(0, outline[i][1], 0), d * n0.x + Vector3(0, n0.y, 0), Vector2(u, -outline[i][1]))
				_v(p, t, d * outline[i + 1][0] + Vector3(0, outline[i + 1][1], 0), d * n1.x + Vector3(0, n1.y, 0), Vector2(u, -outline[i + 1][1]))
		if not flat:
			for s in sides:
				_quad(p, from + 2 * s, from + 2 * s + 2, from + 2 * s + 3, from + 2 * s + 1)


func tube(stuff: String, a: Vector3, b: Vector3, radius: float, sides := 12, radius_b := -1.0) -> void:
	var y := b - a
	var len_ := y.length()
	if len_ < 0.0001:
		return
	y /= len_
	var x := y.cross(Vector3.RIGHT if absf(y.x) < 0.9 else Vector3.BACK).normalized()
	var e := minf(0.02, radius * 0.3)
	var q := radius if radius_b < 0 else radius_b
	turned(stuff, Transform3D(Basis(x, y, x.cross(y)), a), [[0, 0], [radius - e, 0], [radius, e], [q, len_ - e], [q - e if q > e else 0.0, len_], [0, len_]], sides)


func ball(stuff: String, at, radius: float, squash := 1.0, sides := 16) -> void:
	var o := []
	for i in 9:
		var a := -PI / 2 + PI * i / 8
		o.append([maxf(0.0, cos(a) * radius), sin(a) * radius * squash])
	turned(stuff, at, o, sides)


func ring(stuff: String, at, radius: float, thick: float, sides := 24) -> void:  # lies flat
	var o := []
	for i in 9:
		var a := -PI / 2 + TAU * i / 8
		o.append([radius + cos(a) * thick, sin(a) * thick])
	turned(stuff, at, o, sides)


## A plate with this outline, standing upright, its face toward -z.
func cut(stuff: String, at, outline: PackedVector2Array, thick := 0.1, round_ := 0.02) -> void:
	var t := _t(at)
	var p := _part(stuff)
	var n := outline.size()
	var way := 1.0 if Geometry2D.is_polygon_clockwise(outline) else -1.0
	var side := []
	var inner := PackedVector2Array()
	for i in n:
		var d := (outline[(i + 1) % n] - outline[i]).normalized()
		side.append(Vector2(-d.y, d.x) * way)
	for i in n:
		var m: Vector2 = side[i] + side[(i + n - 1) % n]
		inner.append(outline[i] - m.normalized() * round_ / maxf(0.35, m.length() * 0.5))
	var tri := Geometry2D.triangulate_polygon(inner)
	if tri.is_empty():
		inner = outline
		tri = Geometry2D.triangulate_polygon(outline)
	var z := thick * 0.5
	for s in [-1.0, 1.0]:
		var k: int = p.v.size()
		for q in inner:
			_v(p, t, Vector3(q.x, q.y, z * s), Vector3(0, 0, s), Vector2(q.x, -q.y))
		for i in range(0, tri.size(), 3):
			_tri(p, k + tri[i], k + tri[i + 1], k + tri[i + 2])
	var e := z - minf(round_, z * 0.8)
	for i in n:
		var a := outline[i]
		var b := outline[(i + 1) % n]
		var ia := inner[i]
		var ib := inner[(i + 1) % n]
		var m := Vector3(side[i].x, side[i].y, 0)
		var k: int = p.v.size()
		for q in [[a, -e], [b, -e], [b, e], [a, e]]:
			_v(p, t, Vector3(q[0].x, q[0].y, q[1]), m, Vector2(q[0].x + q[0].y, q[1]))
		_quad(p, k, k + 1, k + 2, k + 3)
		for s in [-1.0, 1.0]:
			k = p.v.size()
			_v(p, t, Vector3(a.x, a.y, e * s), m, Vector2(a.x, -a.y))
			_v(p, t, Vector3(b.x, b.y, e * s), m, Vector2(b.x, -b.y))
			_v(p, t, Vector3(ib.x, ib.y, z * s), Vector3(0, 0, s), Vector2(ib.x, -ib.y))
			_v(p, t, Vector3(ia.x, ia.y, z * s), Vector3(0, 0, s), Vector2(ia.x, -ia.y))
			_quad(p, k, k + 1, k + 2, k + 3)


func coil(stuff: String, at: Vector3, radius: float, high: float, turns := 4.0, wire := 0.03) -> void:
	var was := at + Vector3(radius, 0, 0)
	for i in range(1, int(turns * 10) + 1):
		var a := TAU * i / 10.0
		var p := at + Vector3(cos(a) * radius, high * i / (turns * 10), sin(a) * radius)
		tube(stuff, was, p, wire, 6)
		was = p


## Planks side by side with small gaps, iron or wood across them. A door leaf, a crate side, a bridge. Lies in x and y.
func planks(at: Vector3, wide: float, high: float, thick: float, n: int, shade := 0.12) -> void:
	var c := color
	for i in n:
		color = c.lightened(shade * (((i * 7) % 5) / 4.0)) if i % 2 else c.darkened(shade * (((i * 3) % 4) / 3.0))
		box("wood", at + Vector3((i + 0.5) * wide / n - wide / 2, 0, 0), Vector3(wide / n - 0.012, high - 0.01 * ((i * 5) % 3), thick), 0.018)
	color = c


func node() -> MeshInstance3D:
	var n := MeshInstance3D.new()
	n.mesh = mesh()
	return n


func mesh() -> ArrayMesh:
	var m := ArrayMesh.new()
	for k in parts:
		var p: Dictionary = parts[k]
		if p.i.is_empty():
			continue
		var a := []
		a.resize(Mesh.ARRAY_MAX)
		a[Mesh.ARRAY_VERTEX] = p.v
		a[Mesh.ARRAY_NORMAL] = p.n
		a[Mesh.ARRAY_TEX_UV] = p.u
		a[Mesh.ARRAY_COLOR] = p.c
		a[Mesh.ARRAY_INDEX] = p.i
		m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
		if not blind:
			m.surface_set_material(m.get_surface_count() - 1, stuff_of(k))
	return m


## The same mesh is built only once: Make.once("coin", func(m): m.turned(...))
static func once(name_: String, how: Callable) -> MeshInstance3D:
	if not kept.has(name_):
		var m = new()
		how.call(m)
		kept[name_] = m.mesh()
	var n := MeshInstance3D.new()
	n.mesh = kept[name_]
	return n


class Part:
	var v := PackedVector3Array()


func _part(stuff: String) -> Dictionary:
	if not parts.has(stuff):
		parts[stuff] = {"v": PackedVector3Array(), "n": PackedVector3Array(), "u": PackedVector2Array(), "c": PackedColorArray(), "i": PackedInt32Array()}
	return parts[stuff]


func _t(at) -> Transform3D:
	return base * (at if at is Transform3D else Transform3D(Basis.IDENTITY, at))


func _v(p: Dictionary, t: Transform3D, v: Vector3, n: Vector3, uv: Vector2) -> void:
	p.v.append(t * v)
	p.n.append((t.basis * n).normalized())
	p.u.append(uv)
	p.c.append(color)


func _tri(p: Dictionary, a: int, b: int, c: int) -> void:
	var v: PackedVector3Array = p.v
	var out: Vector3 = p.n[a] + p.n[b] + p.n[c]
	if (v[b] - v[a]).cross(v[c] - v[a]).dot(out) > 0:
		var k := b
		b = c
		c = k
	p.i.append(a)
	p.i.append(b)
	p.i.append(c)


func _quad(p: Dictionary, a: int, b: int, c: int, d: int) -> void:
	_tri(p, a, b, c)
	_tri(p, a, c, d)


# ---- stuffs ----------------------------------------------------------------------------------------------------------
const GLOW := "shader_type spatial;
instance uniform float power = 1.0;
void fragment() { vec3 c = pow(COLOR.rgb, vec3(2.2)); ALBEDO = c * 0.7; EMISSION = c * power; ROUGHNESS = 0.4; }"
const GEM := "shader_type spatial;
void fragment() {
	vec3 c = pow(COLOR.rgb, vec3(2.2));
	float f = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 2.0);
	float s = pow(max(dot(reflect(-VIEW, NORMAL), normalize(vec3(0.3, 0.8, 0.5))), 0.0), 12.0);
	ALBEDO = c; METALLIC = 0.1; ROUGHNESS = 0.08; SPECULAR = 0.9;
	EMISSION = c * (0.3 + 1.0 * f) + vec3(0.7 * s);
}"


const FLAME := "shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, depth_draw_never;
uniform vec3 tint : source_color = vec3(1.0, 0.45, 0.1);
uniform float seed = 0.0;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
void vertex() { // upright, turned to the viewer
	vec3 side = normalize(cross(vec3(0.0, 1.0, 0.0), INV_VIEW_MATRIX[2].xyz));
	mat4 m = mat4(vec4(side, 0.0), vec4(0.0, 1.0, 0.0, 0.0), vec4(cross(side, vec3(0.0, 1.0, 0.0)), 0.0), MODEL_MATRIX[3]);
	MODELVIEW_MATRIX = VIEW_MATRIX * m; }
void fragment() { vec2 u = vec2(UV.x * 2.0 - 1.0, 1.0 - UV.y); float t = TIME * 1.5 + seed;
	u.x += (noise(vec2(u.x * 1.7 + seed, u.y * 2.6 - t * 2.2)) - 0.5) * 1.3 * u.y;
	float wide = 0.62 * pow(max(0.0, 1.0 - u.y), 0.8) * smoothstep(-0.12, 0.2, u.y);
	float d = abs(u.x) / max(wide, 0.001) + 0.55 * (noise(vec2(u.x * 5.0, u.y * 5.0 - t * 4.0)) - 0.35) * u.y;
	float a = 1.0 - smoothstep(0.82, 1.0, d);
	vec3 c = mix(tint * vec3(0.95, 0.5, 0.35), tint, 1.0 - smoothstep(0.55, 0.85, d));
	c = mix(c, vec3(1.0, 0.8, 0.28), 1.0 - smoothstep(0.3, 0.62, d + 0.35 * u.y)); c = mix(c, vec3(1.0, 0.97, 0.75), 1.0 - smoothstep(0.1, 0.4, d + 0.7 * u.y));
	ALBEDO = c * 1.25; ALPHA = a * smoothstep(0.0, 0.06, UV.x) * smoothstep(1.0, 0.94, UV.x); }"


static func stuff_of(k: String) -> Material:
	var id := style + k
	if stuffs.has(id):
		return stuffs[id]
	var m: Material
	if k in ["glow", "gem"]:
		m = ShaderMaterial.new()
		m.shader = Shader.new()
		m.shader.code = GLOW if k == "glow" else GEM
	else:
		m = StandardMaterial3D.new()
		m.vertex_color_use_as_albedo = true
		m.vertex_color_is_srgb = true
		m.roughness = {"wood": 0.85, "metal": 0.42, "gold": 0.3, "stone": 0.95, "clay": 0.7, "cloth": 1.0, "paint": 0.6, "shiny": 0.18, "glass": 0.05}.get(k, 0.7)
		m.metallic = {"metal": 0.55, "gold": 0.55}.get(k, 0.0)
		if k == "gold":
			m.emission_enabled = true
			m.emission = Color("6b4300")
			m.emission_energy_multiplier = 0.35
		if k == "glass":
			m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			m.albedo_color = Color(1, 1, 1, 0.42)
			m.rim_enabled = true
		if k in ["wood", "stone", "metal", "clay", "cloth"]:
			m.albedo_texture = _grain(k)
			if style in ["real", "painted"]:
				m.normal_enabled = true
				m.normal_scale = 0.7 if style == "real" else 0.35
				m.normal_texture = _grain(k, true)
		if style == "retro":
			m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
	stuffs[id] = m
	return m


static func _grain(k: String, bumps := false) -> Texture2D:
	var n := FastNoiseLite.new()
	n.seed = 7
	n.frequency = {"wood": 0.05, "stone": 0.035, "metal": 0.02, "clay": 0.03, "cloth": 0.12}[k]
	var small := style == "retro"
	var im := n.get_seamless_image(96 if k == "wood" else 128, 12 if k == "wood" else 128)
	im.convert(Image.FORMAT_RGB8)
	im.resize(32 if small else 256, 32 if small else 256, Image.INTERPOLATE_NEAREST if small else Image.INTERPOLATE_CUBIC)
	if bumps:
		im.convert(Image.FORMAT_RGBA8)
		im.bump_map_to_normal_map(2.0)
	else:  # keep it light: the color comes from the thing
		var deep: float = {"wood": 0.34, "stone": 0.3, "metal": 0.14, "clay": 0.12, "cloth": 0.15}[k] * (0.6 if style == "toon" else 1.0)
		im.adjust_bcs(1.0, deep * 2.2, 1.0)
		im.adjust_bcs(1.55, 1.0, 1.0)
	im.generate_mipmaps()
	return ImageTexture.create_from_image(im)


# ---- looks in motion -------------------------------------------------------------------------------------------------
## One burst of small things. what: color, n, speed, life, size, fall, spread (degrees), glow, mesh
static func burst(parent: Node, at: Vector3, what := {}) -> CPUParticles3D:
	if parent == null or not parent.is_inside_tree():
		return null
	var p := CPUParticles3D.new()  # draws a number from the shared chance, whatever one does: so it is made in the twin as well
	if blind:
		p.free()
		return null
	p.use_fixed_seed = true
	p.seed = 11
	p.one_shot = what.get("once", true)
	p.explosiveness = what.get("sudden", 0.95 if p.one_shot else 0.0)
	p.amount = what.get("n", 18)
	p.lifetime = what.get("life", 0.7)
	p.direction = what.get("way", Vector3.UP)
	p.spread = what.get("spread", 80.0)
	p.initial_velocity_min = what.get("speed", 3.0) * 0.5
	p.initial_velocity_max = what.get("speed", 3.0)
	p.gravity = Vector3(0, -what.get("fall", 4.0), 0)
	p.angular_velocity_min = -300
	p.angular_velocity_max = 300
	p.scale_amount_min = 0.6
	p.scale_amount_max = 1.2
	var c := Curve.new()
	for q in what.get("grow", [[0, 1], [0.6, 0.8], [1, 0]]):
		c.add_point(Vector2(q[0], q[1]))
	p.scale_amount_curve = c
	if what.has("area"):
		p.emission_shape = CPUParticles3D.EMISSION_SHAPE_BOX
		p.emission_box_extents = what.area
	var g: Gradient = Gradient.new()
	var a: Color = what.get("color", Color(1, 0.9, 0.4))
	g.set_color(0, a.lightened(0.15) if what.get("glow", true) else a)
	g.set_color(1, Color(what.get("end", a), what.get("fade", 0.0)))
	p.color_ramp = g
	p.mesh = what.get("mesh", _speck(what.get("glow", true), what.get("size", 0.1), what.get("thick", false)))
	p.position = at
	parent.add_child(p)
	if p.one_shot:
		p.emitting = true
		p.finished.connect(p.queue_free)
	return p


static func _twinkle() -> ImageTexture:  # a small star of light with four points
	if not kept.has("twinkle"):
		var im := Image.create(48, 48, false, Image.FORMAT_RGBA8)
		for y in 48:
			for x in 48:
				var a := absf(x - 23.5) / 23.5
				var b := absf(y - 23.5) / 23.5
				var r := sqrt(a * a + b * b)
				var v := clampf(0.035 / (a * b + 0.03) * (1.0 - r) + maxf(0.0, 1.0 - 3.4 * r) * 1.2, 0.0, 1.0)
				im.set_pixel(x, y, Color(1, 1, 1, v))
		im.generate_mipmaps()
		kept["twinkle"] = ImageTexture.create_from_image(im)
	return kept["twinkle"]


static func _speck(glow: bool, size: float, thick := false) -> Mesh:
	var id := "speck%s%.3f%s" % [glow, size, thick]
	if not kept.has(id):
		var q := QuadMesh.new()
		q.size = Vector2(size, size)
		var m := StandardMaterial3D.new()
		m.vertex_color_use_as_albedo = true
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED if glow else BaseMaterial3D.SHADING_MODE_PER_PIXEL
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
		m.blend_mode = BaseMaterial3D.BLEND_MODE_ADD if glow and not thick else BaseMaterial3D.BLEND_MODE_MIX
		var t := GradientTexture2D.new()
		t.width = 32
		t.height = 32
		t.fill = GradientTexture2D.FILL_RADIAL
		t.fill_from = Vector2(0.5, 0.5)
		t.fill_to = Vector2(1.0, 0.5)
		t.gradient = Gradient.new()
		t.gradient.offsets = PackedFloat32Array([0.0, 0.35, 1.0])
		t.gradient.colors = PackedColorArray([Color(1, 1, 1, 1), Color(1, 1, 1, 0.75 if glow else 0.8), Color(1, 1, 1, 0)])
		m.albedo_texture = _twinkle() if glow and size < 0.3 else t
		q.material = m
		kept[id] = q
	return kept[id]


static func sparkle(parent: Node, at: Vector3, c := Color(1, 0.88, 0.35), big := 1.0) -> void:
	burst(parent, at, {"color": c, "n": int(20 * big), "speed": 3.4 * sqrt(big), "size": 0.29, "life": 0.7})
	flash(parent, at, c, 1.1 * big)


static func puff(parent: Node, at: Vector3, c := Color(0.8, 0.77, 0.7), big := 1.0) -> void:
	burst(parent, at, {"color": Color(c, 0.75), "n": int(14 * big), "speed": 2.2 * big, "size": 0.55 * big, "life": 0.8, "fall": -0.6, "glow": false, "grow": [[0, 0.4], [1, 1.3]]})


static func bits(parent: Node, at: Vector3, c := Color("8a5a30"), big := 1.0) -> void:
	var id := "bit"
	if not kept.has(id) and not blind:
		var b := BoxMesh.new()
		b.size = Vector3(0.16, 0.05, 0.09)
		var m := StandardMaterial3D.new()
		m.vertex_color_use_as_albedo = true
		b.material = m
		kept[id] = b
	if not blind:
		burst(parent, at, {"color": c, "end": c.darkened(0.3), "fade": 1.0, "n": int(24 * big), "speed": 5.0, "fall": 13.0, "life": 0.9, "glow": false, "mesh": kept[id], "grow": [[0, 1.3], [0.7, 1.1], [1, 0]]})


static func flash(parent: Node, at: Vector3, c: Color, big := 1.5) -> void:
	if blind or parent == null or not parent.is_inside_tree():
		return
	var l := lamp(parent, at, c, 3.0 * big)
	l.light_energy = 1.3
	var t := l.create_tween()
	t.tween_property(l, "light_energy", 0.0, 0.45)
	t.tween_callback(l.queue_free)


static func lamp(parent: Node, at: Vector3, c := Color(1, 0.75, 0.4), reach := 5.0, bright := 1.5) -> OmniLight3D:
	if blind:
		return null
	var l := OmniLight3D.new()
	l.light_color = c
	l.omni_range = reach
	l.light_energy = bright
	l.position = at
	l.distance_fade_enabled = true
	l.distance_fade_begin = 30
	parent.add_child(l)
	return l


## A flame that burns until it is freed.
static func fire(parent: Node, at: Vector3, big := 1.0, c := Color(1, 0.5, 0.12), light := true) -> Node3D:
	var n := Node3D.new()
	n.position = at
	parent.add_child(n)
	if blind:
		return n
	for i in 2:  # a card that always faces the viewer, a smaller one before it
		var f := MeshInstance3D.new()
		var q := QuadMesh.new()
		q.size = Vector2(1.0, 1.35) * big * (1.0 if i == 0 else 0.6)
		q.center_offset = Vector3(0, q.size.y * 0.46, 0.12 * i)
		f.mesh = q
		var m := ShaderMaterial.new()
		if not kept.has("flame"):
			kept["flame"] = Shader.new()
			kept["flame"].code = FLAME
		m.shader = kept["flame"]
		m.set_shader_parameter("tint", c)
		m.set_shader_parameter("seed", at.x * 3.7 + at.z * 1.9 + i * 11.0)
		f.material_override = m
		f.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		n.add_child(f)
	burst(n, Vector3(0, 0.1 * big, 0), {"once": false, "color": c, "n": 6, "speed": 2.4 * sqrt(big), "spread": 24.0, "fall": -1.0, "size": 0.07 * big, "life": 1.1})
	if light:
		lamp(n, Vector3(0, 0.6 * big, 0), c.lightened(0.25), 6.0 * sqrt(big), 1.8)
	return n
