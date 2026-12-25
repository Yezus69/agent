extends RefCounted
## Builds a giant's flat: rooms, walls with doors, windows and mouse holes, furniture 20 times its real size, cloths to climb,
## loose things that can be kicked about, and the roads through it for the teacher and for the cat.

const S := 20.0
const HIGH := 48.0  # ceilings
const Make := preload("res://kit/items_make.gd")
const FLOOR := preload("res://play/cat_and_giant/floor.gdshader")

var g: Node3D
var r: RandomNumberGenerator
var q := RandomNumberGenerator.new()  # luck for looks only
var blind := DisplayServer.get_name() == "headless"
var rooms := {}  # slot -> room
var tones := {}  # colours and woods of this house
var nets := {}  # floor places: name -> {pos, ways (hero), cat (ways wide enough for the cat)}
var cyl := CylinderShape3D.new()
var ask := PhysicsShapeQueryParameters3D.new()
var loose_things := []
var _slabs := {}


func _init(game: Node3D, luck: RandomNumberGenerator) -> void:
	g = game
	r = luck
	q.seed = r.randi()
	Make.style = "real"


# ---- stuffs ----------------------------------------------------------------------------------------------------------
func tex(id: String, what := "colour") -> Texture2D:
	var e: Dictionary = Lib._one(id, "surface")
	return load("res://lib/" + e[what]) if e.get(what) else null


## A floor or wall drawn by floor.gdshader. how: any of its uniforms.
func ground(id: String, how := {}, fine := "plaster/white_plaster_02_diff") -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = FLOOR
	if blind:
		return m
	m.set_shader_parameter("tex", tex(id))
	m.set_shader_parameter("level", level(id))
	m.set_shader_parameter("nor", tex(id, "normal"))
	m.set_shader_parameter("fine", tex(fine))
	for k in how:
		m.set_shader_parameter(k, how[k])
	return m


## What to multiply a surface with so that it is white on average and its tint alone gives the colour.
func level(id: String) -> Vector3:
	var a: Array = Lib._one(id, "surface").get("shade", [0.6, 0.6, 0.6])
	if id.begins_with("wood"):  # wood keeps its own hue
		var l: float = 0.85 / (0.3 * a[0] + 0.59 * a[1] + 0.11 * a[2])
		return Vector3.ONE * pow(l, 2.2)
	return Vector3(1.0 / maxf(pow(a[0], 2.2), 0.02), 1.0 / maxf(pow(a[1], 2.2), 0.02), 1.0 / maxf(pow(a[2], 2.2), 0.02))


## A library surface at a scale that suits giants. metres: one repeat, here in this world. tint: white leaves its own colours.
func stuff(id: String, metres := 6.0, tint := Color.WHITE, moves := false, rough := 0.0) -> StandardMaterial3D:
	var key := "%s|%s|%s|%s" % [id, metres, tint, moves]
	if _slabs.has(key):
		return _slabs[key]
	var m := StandardMaterial3D.new()
	_slabs[key] = m
	if blind:
		return m
	var e: Dictionary = Lib._one(id, "surface")
	m.albedo_color = tint
	if tint != Color.WHITE and not id.begins_with("wood"):  # cloth takes the colour asked for
		var a: Array = e.get("shade", [0.7, 0.7, 0.7])
		m.albedo_color = Color(tint.r / maxf(a[0], 0.12), tint.g / maxf(a[1], 0.12), tint.b / maxf(a[2], 0.12))
	m.albedo_texture = load("res://lib/" + e.colour)
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	m.uv1_triplanar = true
	m.uv1_world_triplanar = not moves
	m.uv1_scale = Vector3.ONE / metres
	m.roughness = rough if rough > 0.0 else 0.9
	if e.get("normal"):
		m.normal_enabled = true
		m.normal_texture = load("res://lib/" + e.normal)
	if e.get("arm") and rough <= 0.0:
		m.roughness = 1.0
		m.roughness_texture = load("res://lib/" + e.arm)
		m.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_GREEN
	return m


func paint(c: Color, rough := 0.45) -> StandardMaterial3D:
	var key := "paint%s%s" % [c, rough]
	if not _slabs.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.roughness = rough
		if not blind:
			var e: Dictionary = Lib._one("plaster/white_plaster_02_diff", "surface")
			m.normal_enabled = true
			m.normal_texture = load("res://lib/" + e.normal)
			m.normal_scale = 0.25
			m.uv1_triplanar = true
			m.uv1_scale = Vector3.ONE / 5.0
		_slabs[key] = m
	return _slabs[key]


## Printed paper: a newspaper nobody can read.
func print_() -> StandardMaterial3D:
	if _slabs.has("print"):
		return _slabs["print"]
	var m := StandardMaterial3D.new()
	_slabs["print"] = m
	if blind:
		return m
	var im := Image.create(512, 512, true, Image.FORMAT_RGB8)
	im.fill(Color(0.90, 0.88, 0.81))
	im.fill_rect(Rect2i(24, 22, 464, 34), Color(0.16, 0.15, 0.15))
	im.fill_rect(Rect2i(24, 62, 464, 3), Color(0.3, 0.3, 0.3))
	for c in 4:
		var x := 24 + c * 118
		var y := 76
		while y < 486:
			if c in [1, 2] and y < 200:
				if c == 1 and y < 90:
					im.fill_rect(Rect2i(x, 80, 228, 118), Color(0.55, 0.54, 0.52))
					im.fill_rect(Rect2i(x + 24, 104, 90, 80), Color(0.36, 0.35, 0.35))
				y = 208
			if q.randf() < 0.06:
				im.fill_rect(Rect2i(x, y + 4, 100, 9), Color(0.2, 0.2, 0.2))
				y += 18
				continue
			var at := x
			while at < x + 104:
				var l := q.randi_range(5, 20)
				im.fill_rect(Rect2i(at, y, mini(l, x + 106 - at), 3), Color(0.38, 0.37, 0.36))
				at += l + 3
			y += 7
	im.generate_mipmaps()
	m.albedo_texture = ImageTexture.create_from_image(im)
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	m.uv1_triplanar = true
	m.uv1_scale = Vector3.ONE / 6.6
	m.roughness = 0.95
	return m


# ---- simple solids ---------------------------------------------------------------------------------------------------
## A block with rounded edges, solid; at: its middle.
func slab(at: Vector3, size: Vector3, m: Material, round_ := 0.12, turn := Basis.IDENTITY, solid := true, layer := 1, over := Vector3.ZERO) -> Node3D:
	var n: Node3D
	if solid:
		var b := StaticBody3D.new()
		b.collision_layer = layer
		b.collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = size
		b.add_child(c)
		n = b
	else:
		n = Node3D.new()
	n.transform = Transform3D(turn, at)
	if not blind:
		n.add_child(slab_look(size + over, m, round_))
	g.add_child(n)
	return n


func slab_look(size: Vector3, m: Material, round_ := 0.12) -> MeshInstance3D:
	var key := "%s|%s" % [size.snappedf(0.01), round_]
	if not _slabs.has(key):
		var k := Make.new()
		k.box("paint", Vector3.ZERO, size, round_)
		_slabs[key] = k.mesh()
	var i := MeshInstance3D.new()
	i.mesh = _slabs[key]
	i.material_override = m
	return i


func entry(id: String) -> Dictionary:
	return Lib._one(id)


## A thing of the library at giant size, standing at p, its front turned by `turn` (0: to -z). how: "" (only to look at), box, cyl, hull,
## mesh, or a list of blocks [x0, x1, y0, y1, z0, z1]. For box, cyl and blocks nothing is loaded when nobody looks.
func put(id: String, p: Vector3, turn := 0.0, how: Variant = "box", k := 1.0) -> Node3D:
	if how is String and how == "" and blind:
		return null
	var e := entry(id)
	if e.is_empty():
		push_error("no such thing: " + id)
		return null
	if how is Array or how in ["box", "cyl"]:
		var b := StaticBody3D.new()
		b.collision_layer = 1
		b.collision_mask = 0
		b.name = id.get_file()
		b.transform = Transform3D(Basis(Vector3.UP, turn), p)
		_plain(b, e, how, k)
		g.add_child(b)
		return b
	var n: Node3D = Lib.make(e, e.size[1] * S * k)
	n.transform = Transform3D(Basis(Vector3.UP, turn), p)
	var mid: Vector3 = Lib._box(n).get_center()  # a few models of the library stand beside their own middle
	if maxf(absf(mid.x), absf(mid.z)) > 0.12 * maxf(e.size[0], e.size[2]) * S * k:
		n.position -= n.basis * Vector3(mid.x, 0, mid.z)
	if how == "":
		if "picture_frame" in id:
			_clear_glass(n)
		g.add_child(n)
		return n
	var b := Lib.solid(n, how)
	b.collision_mask = 0
	g.add_child(b)
	return b


## The glass of the library's picture frames is black: one would never see the picture.
func _clear_glass(n: Node3D) -> void:
	for m: MeshInstance3D in n.find_children("*", "MeshInstance3D", true, false):
		for i in m.mesh.get_surface_count():
			var had := m.mesh.surface_get_material(i)
			if had and had.resource_name.ends_with("_glass"):
				var clear := StandardMaterial3D.new()
				clear.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
				clear.albedo_color = Color(1, 1, 1, 0.05)
				clear.roughness = 0.08
				m.set_surface_override_material(i, clear)


## The simple solid shape of a thing and, when somebody looks, the thing itself in the middle of it.
func _plain(b: PhysicsBody3D, e: Dictionary, how: Variant, k: float) -> void:
	var full := Vector3(e.size[0], e.size[1], e.size[2]) * S * k
	var blocks: Array = how if how is Array else [[-0.5 * full.x, 0.5 * full.x, 0.0, full.y, -0.5 * full.z, 0.5 * full.z]]
	for x in blocks:
		var c := CollisionShape3D.new()
		if how is String and how == "cyl":
			c.shape = CylinderShape3D.new()
			c.shape.radius = 0.5 * minf(full.x, full.z)
			c.shape.height = full.y
		else:
			c.shape = BoxShape3D.new()
			c.shape.size = Vector3(x[1] - x[0], x[3] - x[2], x[5] - x[4])
		c.position = 0.5 * Vector3(x[0] + x[1], x[2] + x[3], x[4] + x[5])
		b.add_child(c)
	if not blind:
		var n: Node3D = Lib.make(e, full.y)
		var mid: Vector3 = Lib._box(n).get_center()
		n.position = -Vector3(mid.x, 0, mid.z)
		b.add_child(n)


## The same as something that can be pushed, kicked and thrown.
func loose(id: String, p: Vector3, turn := 0.0, mass := 8.0, how := "hull", k := 1.0) -> RigidBody3D:
	var e := entry(id)
	var b := RigidBody3D.new()
	if how in ["box", "cyl"]:
		_plain(b, e, how, k)
		return _loose(b, p, turn, mass)
	var n: Node3D = Lib.make(e, e.size[1] * S * k)
	b.add_child(n)
	b.add_child(Lib.shape(n, how))
	return _loose(b, p, turn, mass)


func _loose(b: RigidBody3D, p: Vector3, turn: float, mass: float) -> RigidBody3D:
	b.mass = mass
	b.collision_layer = 8
	b.collision_mask = 15
	b.transform = Transform3D(Basis(Vector3.UP, turn), p)
	b.linear_damp = 0.15
	b.angular_damp = 0.4
	b.can_sleep = true
	g.add_child(b)
	loose_things.append(b)
	return b


## A ball that rolls: marble, pea, bead.
func marble(p: Vector3, radius: float, c: Color, mass := 6.0, stuff_ := "gem") -> RigidBody3D:
	var b := RigidBody3D.new()
	var s := CollisionShape3D.new()
	s.shape = SphereShape3D.new()
	s.shape.radius = radius
	b.add_child(s)
	if not blind:
		var m := Make.new()
		m.color = c
		m.ball("shiny", Vector3.ZERO, radius, 1.0, 22)
		if stuff_ == "gem":
			m.color = c.lightened(0.5)
			m.ring("shiny", Transform3D(Basis(Vector3(1, 0.4, 0).normalized(), 0.9), Vector3.ZERO), radius * 0.93, radius * 0.09, 26)
		b.add_child(m.node())
	var f := PhysicsMaterial.new()
	f.bounce = 0.35
	f.friction = 0.5
	b.physics_material_override = f
	b.angular_damp = 0.7
	return _loose(b, p + Vector3.UP * radius, 0.0, mass)


## Cloth that hangs over an edge: solid, and one can climb it. f: frame whose -z is the way it faces; top: height of the edge.
func cloth(f: Transform3D, x: float, d: float, top: float, bottom: float, wide: float, m: Material, folds := 4.0, over := 2.6) -> Dictionary:
	var b := StaticBody3D.new()
	b.collision_layer = 1
	b.collision_mask = 0
	b.add_to_group("climb")
	b.add_to_group("clear")
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(wide, top - bottom, 0.5)
	c.position = Vector3(0, 0.5 * (top + bottom), 0.25)
	b.add_child(c)
	b.transform = Transform3D(f.basis, f * Vector3(x, 0, -d))
	b.set_meta("stuff", m)
	b.set_meta("front", -b.basis.z)  # it holds one on this side only
	if not blind:
		b.add_child(cloth_look(wide, top, bottom, m, folds, over))
	g.add_child(b)
	return {"foot": f * Vector3(x, bottom if bottom > 1.5 else 0.0, -d - 1.0), "top": f * Vector3(x, top, -d + 1.7), "body": b}


func cloth_look(wide: float, top: float, bottom: float, m: Material, folds: float, over: float) -> MeshInstance3D:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var nx := 28
	var ny := 14
	var ph := q.randf() * TAU
	for j in ny + 1:
		for i in nx + 1:
			var u := float(i) / nx
			var v := (float(j) - 3.0) / (ny - 3)
			var p := Vector3((u - 0.5) * wide, 0, 0)
			if j < 3:  # the part that lies on top
				p.y = top + 0.07 - 0.05 * absf(j - 2.0) * 0.0
				p.z = over * (1.0 - j / 3.0) + 0.12
			else:
				var k := smoothstep(0.0, 0.5, v)
				p.y = lerpf(top + 0.05, bottom, v) - 0.25 * k * sin(u * 9.0 + ph) * 0.4
				p.z = 0.02 - 0.32 * k * (0.5 + 0.5 * sin(u * TAU * folds + ph + v * 0.7)) - 0.05
				p.x *= 1.0 - 0.06 * k * sin(v * 2.0)
			st.set_uv(Vector2(u * wide, v * (top - bottom)) / 5.4)
			st.set_smooth_group(0)
			st.add_vertex(p)
	for j in ny:
		for i in nx:
			var a := j * (nx + 1) + i
			for k in [a, a + 1, a + nx + 1, a + 1, a + nx + 2, a + nx + 1]:
				st.add_index(k)
	st.generate_normals()
	st.generate_tangents()
	var i := MeshInstance3D.new()
	i.mesh = st.commit()
	var t: StandardMaterial3D = m.duplicate()
	t.uv1_triplanar = false
	t.uv1_scale = Vector3.ONE
	t.cull_mode = BaseMaterial3D.CULL_DISABLED
	i.material_override = t
	return i


# ---- rooms -----------------------------------------------------------------------------------------------------------
## rect: inside of the room on the ground. Every room has its own inner walls, 1.4 m thick. doors, holes, windows are cut out.
func room(slot: String, rect: Rect2, look: Dictionary) -> Dictionary:
	var o := {"slot": slot, "rect": rect, "look": look, "walls": {}, "mid": Vector3(rect.get_center().x, 0, rect.get_center().y)}
	rooms[slot] = o
	for w in ["N", "S", "W", "E"]:
		var into: Vector3 = {"N": Vector3(0, 0, 1), "S": Vector3(0, 0, -1), "W": Vector3(1, 0, 0), "E": Vector3(-1, 0, 0)}[w]
		var long: float = rect.size.x if w in ["N", "S"] else rect.size.y
		var at: Vector3 = o.mid - into * 0.5 * (rect.size.y if w in ["N", "S"] else rect.size.x)
		o.walls[w] = {"f": Transform3D(Basis.looking_at(into, Vector3.UP), at), "long": long, "holes": []}
	return o


## A hole in a wall. u: along the wall (x of its frame), y0, y1.
func cut(o: Dictionary, wall: String, u: float, wide: float, y0: float, y1: float, what: String) -> void:
	o.walls[wall].holes.append({"u0": u - 0.5 * wide, "u1": u + 0.5 * wide, "y0": y0, "y1": y1, "what": what, "u": u})


func raise_room(o: Dictionary) -> void:
	var rect: Rect2 = o.rect
	var look: Dictionary = o.look
	# floor and ceiling
	var fl := slab(o.mid - Vector3.UP * 1.0, Vector3(rect.size.x + 2.9, 2.0, rect.size.y + 2.9), look.floor, 0.01)
	fl.name = "Floor"
	if not blind:
		slab(o.mid + Vector3.UP * (HIGH + 0.5), Vector3(rect.size.x + 2.9, 1.0, rect.size.y + 2.9), look.ceiling, 0.01, Basis.IDENTITY, false) if not o.has("skylight") else _roof(o)
	for w in o.walls:
		_wall(o, o.walls[w])


func _roof(o: Dictionary) -> void:  # a ceiling with a window in it
	var c: Rect2 = o.skylight  # hole, in the same coordinates as rect
	var a: Rect2 = o.rect.grow(1.45)
	var m: Material = o.look.ceiling
	for b: Rect2 in [Rect2(a.position, Vector2(c.position.x - a.position.x, a.size.y)), Rect2(Vector2(c.end.x, a.position.y), Vector2(a.end.x - c.end.x, a.size.y)),
			Rect2(Vector2(c.position.x, a.position.y), Vector2(c.size.x, c.position.y - a.position.y)), Rect2(Vector2(c.position.x, c.end.y), Vector2(c.size.x, a.end.y - c.end.y))]:
		slab(Vector3(b.get_center().x, HIGH + 0.5, b.get_center().y), Vector3(b.size.x, 1.0, b.size.y), m, 0.01, Basis.IDENTITY, false)
	var white := paint(Color(0.93, 0.92, 0.88))
	for k in [-1.0, 1.0]:  # the shaft and the bars
		slab(Vector3(c.get_center().x + k * 0.5 * c.size.x, HIGH + 2.0, c.get_center().y), Vector3(0.8, 4.0, c.size.y), white, 0.05, Basis.IDENTITY, false)
		slab(Vector3(c.get_center().x, HIGH + 2.0, c.get_center().y + k * 0.5 * c.size.y), Vector3(c.size.x, 4.0, 0.8), white, 0.05, Basis.IDENTITY, false)
	slab(Vector3(c.get_center().x, HIGH + 3.4, c.get_center().y), Vector3(0.7, 0.7, c.size.y), white, 0.05, Basis.IDENTITY, false)


func _wall(o: Dictionary, w: Dictionary) -> void:
	var f: Transform3D = w.f
	var look: Dictionary = o.look
	var from: float = -0.5 * w.long - 1.4
	w.holes.sort_custom(func(a, b): return a.u0 < b.u0)
	var at := from
	for h in w.holes + [{"u0": 0.5 * w.long + 1.4, "u1": 0.5 * w.long + 1.4, "y0": 0.0, "y1": 0.0, "what": "end", "u": 0.0}]:
		_piece(o, f, at, h.u0, 0.0, HIGH)
		if h.what != "end":
			_piece(o, f, h.u0, h.u1, 0.0, h.y0)
			_piece(o, f, h.u0, h.u1, h.y1, HIGH)
			match h.what:
				"door": _door_frame(f, h, look)
				"window": _window(o, f, h, look)
				"hole": _hole(f, h, look)
		at = h.u1


func _piece(o: Dictionary, f: Transform3D, u0: float, u1: float, y0: float, y1: float) -> void:
	if u1 - u0 < 0.05 or y1 - y0 < 0.05:
		return
	var look: Dictionary = o.look
	var mid := 0.5 * (u0 + u1)
	slab(f * Vector3(mid, 0.5 * (y0 + y1), 0.7), Vector3(u1 - u0, y1 - y0, 1.4), look.wall, 0.01, f.basis, true, 1, Vector3(0.1, 0.1, 0.0))  # the pieces lap over a little: no chinks
	if y0 < 0.1:
		slab(f * Vector3(mid, 1.05, -0.22), Vector3(u1 - u0, 2.1, 0.44), look.skirt, 0.1, f.basis)
		if not blind:
			slab(f * Vector3(mid, 2.2, -0.12), Vector3(u1 - u0, 0.28, 0.24), look.skirt, 0.08, f.basis, false)
	if blind:
		return
	if look.get("dado", 0.0) > 0.0 and y1 > look.dado and y0 < look.dado:
		slab(f * Vector3(mid, look.dado, -0.18), Vector3(u1 - u0, 0.7, 0.5), look.skirt, 0.14, f.basis, false)
	if y1 >= HIGH - 0.1:
		slab(f * Vector3(mid, HIGH - 0.8, -0.5), Vector3(u1 - u0, 1.6, 1.0), look.skirt, 0.5, f.basis, false)


func _door_frame(f: Transform3D, h: Dictionary, look: Dictionary) -> void:
	if blind:
		return
	var m: Material = look.skirt
	for s in [h.u0, h.u1]:
		slab(f * Vector3(s + signf(s - h.u) * 0.8, 0.5 * h.y1 + 0.8, -0.2), Vector3(2.0, h.y1 + 1.6, 0.6), m, 0.15, f.basis, false)
	slab(f * Vector3(h.u, h.y1 + 0.9, -0.2), Vector3(h.u1 - h.u0 + 3.6, 2.0, 0.7), m, 0.15, f.basis, false)


func _hole(f: Transform3D, h: Dictionary, look: Dictionary) -> void:  # a mouse hole: gnawed edge and dark inside
	var on := CharacterBody3D.new()  # see Whole in gadgets.gd: the camera shall not turn the edge to glass
	on.collision_layer = 0
	on.collision_mask = 0
	g.add_child(on)
	var wide: float = 0.5 * (h.u1 - h.u0)
	var hood := StaticBody3D.new()  # what stands out of the wall round the hole: no eye gets into it
	hood.collision_layer = 1
	hood.collision_mask = 0
	hood.transform = f * Transform3D(Basis.IDENTITY, Vector3(h.u, 0, 0))
	for x: Array in [[Vector3(0, h.y1 + 0.24, -0.23), Vector3(2.0 * wide + 0.9, 0.48, 0.46)], [Vector3(wide + 0.22, h.y1 - 0.1, -0.23), Vector3(0.44, 1.16, 0.46)], [Vector3(-wide - 0.22, h.y1 - 0.1, -0.23), Vector3(0.44, 1.16, 0.46)]]:
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = x[1]
		c.position = x[0]
		hood.add_child(c)
	g.add_child(hood)
	if blind:
		return
	var low: float = 0.42 * h.y1  # an arch, gnawed: up one side, round and down the other
	var tall: float = 0.49 * h.y1
	var arch: float = 0.5 * PI * (wide + tall)
	var edge := []  # [where, away from the hole, is it the round part]
	var walk := 0.0
	while walk < 2.0 * low + arch:  # bite after bite: hollows with sharp corners between them
		var bite := q.randf_range(0.24, 0.46)
		var deep := q.randf_range(0.07, 0.17)
		for i in 6:
			var t := i / 6.0
			var x := minf(walk + t * bite, 2.0 * low + arch)
			var a := clampf((x - low) / arch, 0.0, 1.0) * PI
			var p := Vector3(cos(a) * wide, low + sin(a) * tall, 0)
			var out := Vector3(cos(a) / wide, sin(a) / tall, 0).normalized()
			if x < low:
				p.y = x
			elif x > low + arch:
				p.y = 2.0 * low + arch - x
			var o := deep * (1.0 - pow(2.0 * t - 1.0, 2.0)) - 0.06 - 0.15 * absf(cos(a))
			edge.append([p + out * o * Vector3(1, float(p.y > low * 1.05), 1), out, x > low and x < low + arch])
		walk += bite
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	st.set_normal(Vector3(0, 0, -1))
	var top: float = h.y1 + 0.3
	var side: float = wide + 0.24
	var raw_ := SurfaceTool.new()  # the bare wood where the teeth went: a rim in front and the thickness of the board
	raw_.begin(Mesh.PRIMITIVE_TRIANGLES)
	var pale := []
	for e in edge:
		pale.append([q.randf_range(0.09, 0.17), Color(0.70, 0.47, 0.27).darkened(q.randf_range(0.0, 0.35))])
	for i in edge.size() - 1:  # what stands of the board outside the arch
		var a: Vector3 = edge[i][0]
		var b: Vector3 = edge[i + 1][0]
		var round_part: bool = edge[i][2]
		var out_a := Vector3(a.x, top, 0) if round_part else Vector3(side * signf(a.x), a.y, 0)
		var out_b := Vector3(b.x, top, 0) if round_part else Vector3(side * signf(b.x), b.y, 0)
		for v: Vector3 in [a, out_a, b, b, out_a, out_b]:
			st.add_vertex(v + Vector3(0, 0, -0.38))
		var ra: Vector3 = a + edge[i][1] * pale[i][0]
		var rb: Vector3 = b + edge[i + 1][1] * pale[i + 1][0]
		var front := Vector3(0, 0, -0.40)
		var inner := Vector3(0, 0, -0.24)
		for v: Array in [[a + front, i, false], [ra + front, i, false], [b + front, i + 1, false], [b + front, i + 1, false], [ra + front, i, false], [rb + front, i + 1, false],
				[a + front, i, true], [b + front, i + 1, true], [a + inner, i, true], [a + inner, i, true], [b + front, i + 1, true], [b + inner, i + 1, true]]:
			raw_.set_normal(-(edge[v[1]][1] as Vector3) if v[2] else (Vector3(0, 0, -1) + 0.5 * edge[v[1]][1]).normalized())
			raw_.set_color((pale[v[1]][1] as Color).darkened(0.25 if v[2] else 0.0))
			raw_.add_vertex(v[0])
	for s in [-1.0, 1.0]:
		var c := [Vector3(s * (wide - 0.12), low, 0), Vector3(s * side, low, 0), Vector3(s * (wide - 0.12), top, 0), Vector3(s * side, top, 0)]
		for k: int in [0, 1, 2, 2, 1, 3] if s < 0.0 else [0, 2, 1, 1, 2, 3]:
			st.add_vertex(c[k] + Vector3(0, 0, -0.38))
	var plate := MeshInstance3D.new()
	plate.mesh = st.commit()
	var pm: StandardMaterial3D = (look.skirt as StandardMaterial3D).duplicate()
	pm.cull_mode = BaseMaterial3D.CULL_DISABLED
	plate.material_override = pm
	plate.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	plate.transform = f * Transform3D(Basis.IDENTITY, Vector3(h.u, 0, 0))
	on.add_child(plate)
	for x: Array in [[Vector3(0, top + 0.06, -0.2), Vector3(2.0 * side + 0.3, 0.22, 0.5)], [Vector3(side + 0.05, 0.5 * top, -0.2), Vector3(0.2, top, 0.42)], [Vector3(-side - 0.05, 0.5 * top, -0.2), Vector3(0.2, top, 0.42)]]:
		var bar := slab_look(x[1], look.skirt, 0.06)
		bar.transform = f * Transform3D(Basis.IDENTITY, Vector3(h.u, 0, 0) + x[0])
		on.add_child(bar)
	var raw := stuff("wood/oak_veneer_05_diff", 5.0, Color(0.66, 0.5, 0.36))
	for x: Array in [[Vector3(wide - 0.1, 0.5 * h.y1, 0.62), Vector3(0.09, h.y1, 1.9)], [Vector3(0.1 - wide, 0.5 * h.y1, 0.62), Vector3(0.09, h.y1, 1.9)], [Vector3(0, h.y1 - 0.1, 0.62), Vector3(2.0 * wide, 0.09, 1.9)]]:  # boards inside
		var board := slab_look(x[1], raw, 0.02)
		board.transform = f * Transform3D(Basis.IDENTITY, Vector3(h.u, 0, 0) + x[0])
		on.add_child(board)
	var rim := MeshInstance3D.new()
	rim.mesh = raw_.commit()
	var rm := StandardMaterial3D.new()
	rm.vertex_color_use_as_albedo = true
	rm.roughness = 0.95
	rm.cull_mode = BaseMaterial3D.CULL_DISABLED
	rim.material_override = rm
	rim.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF  # or it throws flecks on the board right behind it
	rim.transform = f * Transform3D(Basis.IDENTITY, Vector3(h.u, 0, 0))
	on.add_child(rim)


func _window(o: Dictionary, f: Transform3D, h: Dictionary, look: Dictionary) -> void:
	var wide: float = h.u1 - h.u0
	var high: float = h.y1 - h.y0
	var white: Material = look.skirt
	slab(f * Vector3(h.u, h.y0 - 0.45, -2.0), Vector3(wide + 3.0, 0.9, 5.6), white, 0.2, f.basis)  # the sill, wide enough to walk on
	var glass := StaticBody3D.new()  # nobody flies out
	glass.collision_layer = 1
	glass.collision_mask = 0
	var gs := CollisionShape3D.new()
	gs.shape = BoxShape3D.new()
	gs.shape.size = Vector3(wide + 1.0, high + 1.0, 1.0)
	glass.add_child(gs)
	glass.transform = f * Transform3D(Basis.IDENTITY, Vector3(h.u, h.y0 + 0.5 * high, 1.1))
	g.add_child(glass)
	if blind:
		return
	for s in [-1.0, 1.0]:
		slab(f * Vector3(h.u + s * (0.5 * wide - 0.4), h.y0 + 0.5 * high, 0.7), Vector3(0.9, high, 1.2), white, 0.12, f.basis, false)
		slab(f * Vector3(h.u + s * (0.5 * wide + 0.8), h.y0 + 0.5 * high, -0.15), Vector3(1.8, high + 3.0, 0.6), white, 0.12, f.basis, false)
	slab(f * Vector3(h.u, h.y1 - 0.4, 0.7), Vector3(wide, 0.9, 1.2), white, 0.12, f.basis, false)
	slab(f * Vector3(h.u, h.y1 + 0.9, -0.15), Vector3(wide + 3.4, 1.8, 0.6), white, 0.12, f.basis, false)
	slab(f * Vector3(h.u, h.y0 + 0.4, 0.7), Vector3(wide, 0.9, 1.2), white, 0.12, f.basis, false)
	slab(f * Vector3(h.u, h.y0 + 0.5 * high, 0.75), Vector3(0.7, high, 0.8), white, 0.1, f.basis, false)
	slab(f * Vector3(h.u, h.y0 + 0.62 * high, 0.75), Vector3(wide, 0.6, 0.7), white, 0.1, f.basis, false)
	# the garden outside
	var back := MeshInstance3D.new()
	back.mesh = QuadMesh.new()
	back.mesh.size = Vector2(150, 100)
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_texture = tex("window_bkgs/bkg%d" % (1 + q.randi() % 4))
	m.albedo_color = tones.outside
	back.material_override = m
	back.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	back.transform = f * Transform3D(Basis(Vector3.UP, PI), Vector3(h.u, h.y0 + 18.0, 46.0))
	g.add_child(back)
	var pane := MeshInstance3D.new()
	pane.mesh = QuadMesh.new()
	pane.mesh.size = Vector2(wide, high)
	var gm := StandardMaterial3D.new()
	gm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	gm.albedo_color = Color(0.85, 0.95, 1.0, 0.07)
	gm.roughness = 0.05
	gm.metallic_specular = 0.8
	pane.material_override = gm
	pane.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	pane.transform = f * Transform3D(Basis(Vector3.UP, PI), Vector3(h.u, h.y0 + 0.5 * high, 0.8))
	g.add_child(pane)


## Marks a big hollow thing as not to be walked through: long along the wall x of frame f, from u0 to u1, at depth d.
func block(f: Transform3D, u0: float, u1: float, d: float, radius: float) -> void:
	var n := int(ceilf(absf(u1 - u0) / maxf(radius, 0.5)))
	for i in n + 1:
		posts.append([f * Vector3(lerpf(u0, u1, float(i) / maxf(1.0, n)), 0, -d), radius])


# ---- ways ------------------------------------------------------------------------------------------------------------
var posts := []  # [place, radius]: hollow or later things, while the ways are laid


func free_at(p: Vector3, radius: float, y0: float, y1: float) -> bool:
	for o in posts:
		if Vector2(o[0].x - p.x, o[0].z - p.z).length() < o[1] + radius:
			return false
	cyl.radius = radius
	cyl.height = y1 - y0
	ask.shape = cyl
	ask.collision_mask = 1
	ask.motion = Vector3.ZERO
	ask.transform = Transform3D(Basis.IDENTITY, Vector3(p.x, p.y + 0.5 * (y0 + y1), p.z))
	return g.get_world_3d().direct_space_state.intersect_shape(ask, 1).is_empty()


func inside(p: Vector3) -> bool:
	for k in rooms:
		if rooms[k].rect.grow(-1.0).has_point(Vector2(p.x, p.z)):
			return true
	return false


func room_at(p: Vector3) -> String:
	for k in rooms:
		if rooms[k].rect.grow(1.5).has_point(Vector2(p.x, p.z)):
			return k
	return "H"


func open_above(p: Vector3, high: float) -> bool:
	return g.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(p + Vector3.UP * high, p + Vector3.UP * 0.3, 1)).is_empty()


func free_way(a: Vector3, b: Vector3, radius: float, y0: float, y1: float) -> bool:
	for o in posts:
		if Geometry2D.get_closest_point_to_segment(Vector2(o[0].x, o[0].z), Vector2(a.x, a.z), Vector2(b.x, b.z)).distance_to(Vector2(o[0].x, o[0].z)) < o[1] + radius:
			return false
	cyl.radius = radius
	cyl.height = y1 - y0
	ask.shape = cyl
	ask.collision_mask = 1
	ask.transform = Transform3D(Basis.IDENTITY, Vector3(a.x, a.y + 0.5 * (y0 + y1), a.z))
	ask.motion = b - a
	var space := g.get_world_3d().direct_space_state
	var way := ask.motion
	ask.motion = Vector3.ZERO
	if not space.intersect_shape(ask, 1).is_empty():  # a cast that begins inside something calls itself free
		return false
	ask.motion = way
	return space.cast_motion(ask)[0] >= 0.999


## Places over the floor of a room, a loose net, and the ways between them.
func net(o: Dictionary) -> void:
	var a: Rect2 = o.rect.grow(-5.5)
	var nx := roundi(a.size.x / 13.0)
	var nz := roundi(a.size.y / 13.0)
	var mine := []
	for i in nx + 1:
		for j in nz + 1:
			var p := Vector3(a.position.x + a.size.x * i / nx, 0, a.position.y + a.size.y * j / nz)
			var best := Vector3.INF
			for off in [Vector2.ZERO, Vector2(3, 0), Vector2(-3, 0), Vector2(0, 3), Vector2(0, -3), Vector2(4, 4), Vector2(-4, 4), Vector2(4, -4), Vector2(-4, -4)]:
				var c := p + Vector3(off.x, 0, off.y)
				if a.grow(0.5).has_point(Vector2(c.x, c.z)) and free_at(c, 1.6, 0.3, 3.0) and open_above(c, 22.0) and mine.all(func(q_): return q_.distance_to(c) > 7.0):
					best = c
					break
			if best != Vector3.INF:
				mine.append(best)
				place("%s%d%d" % [o.slot, i, j], best)


func place(name_: String, p: Vector3) -> void:
	nets[name_] = {"pos": p, "ways": [], "cat": []}


func join_all(far := 27.0) -> void:
	var names := nets.keys()
	var pairs := []
	for i in names.size():
		for j in range(i + 1, names.size()):
			var gap: float = nets[names[i]].pos.distance_to(nets[names[j]].pos)
			if gap < far:
				pairs.append([gap, i, j])
	pairs.sort()
	for x in pairs:  # the short ways first; a long one only where the short ones make a detour
			var i: int = x[1]
			var j: int = x[2]
			var a: Dictionary = nets[names[i]]
			var b: Dictionary = nets[names[j]]
			var gap: float = x[0]
			if a.ways.any(func(k): return k in b.ways and nets[k].pos.distance_to(a.pos) + nets[k].pos.distance_to(b.pos) < 1.12 * gap):
				continue
			if free_way(a.pos, b.pos, 0.7, 0.3, 2.4):
				a.ways.append(names[j])
				b.ways.append(names[i])
				if free_way(a.pos, b.pos, 2.3, 0.9, 6.5) and free_at(a.pos, 2.2, 0.9, 6.5) and free_at(b.pos, 2.2, 0.9, 6.5):
					a.cat.append(names[j])
					b.cat.append(names[i])


## Where something small stands in the straight way between two places and the others lead far round it, a place beside it helps.
func round_about(avoid: Vector3) -> void:
	var names := nets.keys()
	for i in names.size():
		var room: String = names[i][0]
		if not rooms.has(room) or room == "H":
			continue
		var a: Dictionary = nets[names[i]]
		var rect: Rect2 = rooms[room].rect.grow(-3.5)
		var far := {}
		for j in range(i + 1, names.size()):
			var b: Dictionary = nets[names[j]]
			var gap: float = a.pos.distance_to(b.pos)
			if names[j][0] != room or gap > 20.0 or names[j] in a.ways:
				continue
			if far.is_empty():
				far = _metres(names[i])
			if far.get(names[j], 1e9) < 1.5 * gap + 2.0:
				continue
			var side: Vector3 = (b.pos - a.pos).cross(Vector3.UP).normalized()
			for n in 24:
				var off: float = [3.0, -3.0, 5.0, -5.0, 7.0, -7.0, 9.0, -9.0][n / 3]
				var c: Vector3 = a.pos.lerp(b.pos, [0.5, 0.35, 0.65][n % 3]) + side * off
				if rect.has_point(Vector2(c.x, c.z)) and c.distance_to(avoid) > 9.5 and nets.values().all(func(o): return o.pos.distance_to(c) > 4.5) and free_at(c, 1.0, 0.3, 2.4) and open_above(c, 22.0) \
						and free_way(a.pos, c, 0.7, 0.3, 2.4) and free_way(c, b.pos, 0.7, 0.3, 2.4):
					var k: String = names[i] + names[j].substr(1)
					place(k, c)
					for x in [names[i], names[j]]:
						nets[k].ways.append(x)
						nets[x].ways.append(k)
					far = {}
					break


## Metres over the floor from one place to all the others.
func _metres(a: String) -> Dictionary:
	var far := {a: 0.0}
	var line := [a]
	while line:
		var k: String = line.pop_front()
		for n in nets[k].ways:
			var m: float = far[k] + nets[k].pos.distance_to(nets[n].pos)
			if m < far.get(n, 1e9) - 0.01:
				far[n] = m
				if n not in line:
					line.append(n)
	return far


## The way over the floor for the cat: next place toward p, or p itself when nothing is between.
func cat_way(from: Vector3, to: Vector3) -> Vector3:
	var flat := Vector3(to.x - from.x, 0, to.z - from.z)
	if flat.length() < 5.0 or free_way(from, from + flat.normalized() * (flat.length() - 4.5), 1.5, 0.9, 6.0):  # she stops before the target
		return to
	var a := near_net(from)
	if a == "":
		return to
	var came := {a: ""}  # all places she can walk to from here; b: the one of them that is nearest to where she wants to be
	var line := [a]
	var room := room_at(to)
	var b := a
	var least := 1e9
	while line:
		var k: String = line.pop_front()
		var far := Vector2(nets[k].pos.x - to.x, nets[k].pos.z - to.z).length() + (0.0 if belongs(k, room) else 18.0)
		if far < least:
			least = far
			b = k
		for n in nets[k].cat:
			if not came.has(n):
				came[n] = k
				line.append(n)
	if a == b:
		var q_: Vector3 = nets[a].pos
		var on := Vector3(to.x - q_.x, 0, to.z - q_.z)
		if from.distance_to(q_) > 3.0 and free_way(from, q_, 1.5, 0.9, 6.0) and free_way(q_, q_ + on.normalized() * maxf(0.5, on.length() - 4.5), 1.5, 0.9, 6.0):
			return q_
		return to  # nothing is known beyond: straight on, and over what is in between
	var nxt := b
	var two := ""
	while came[nxt] != a:
		two = nxt
		nxt = came[nxt]
	if two != "" and free_way(from, nets[two].pos, 1.7, 0.9, 6.0):
		return nets[two].pos
	if from.distance_to(nets[a].pos) > 3.0 and not free_way(from, nets[nxt].pos, 1.7, 0.9, 6.0):
		return nets[a].pos
	return nets[nxt].pos


## Where she comes down when she jumps over something on her way to a place: free floor in the same room.
func cat_landing(from: Vector3, to: Vector3, near: float) -> Vector3:
	var way := (to - from).normalized()
	var some := [room_at(from)]
	if room_at(to) != "H" and rooms[room_at(to)].door.distance_to(from) < 5.0:  # out of the door frame into the room
		some.append(room_at(to))
	var best := from + way * minf(10.0, from.distance_to(to) - near)
	var least := 1e9
	for far: float in [5.5, 8.0, 10.5, 13.0, 15.5]:
		if far > from.distance_to(to) - 0.6 * near:
			break
		for turn: float in [0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05]:
			var p := from + way.rotated(Vector3.UP, turn) * far
			if room_at(p) in some and inside(p) and free_at(p, 1.6, 0.9, 5.0):
				var c := 0.4 * far + p.distance_to(to)
				if c < least:
					least = c
					best = p
	for k in nets:
		var p: Vector3 = nets[k].pos
		var far := from.distance_to(p)
		if nets[k].cat.is_empty() or far < 3.5 or far > 15.0 or room_at(p) not in some:
			continue
		var c := 0.4 * far + p.distance_to(to)
		if c < least:
			least = c
			best = p
	return best


## Is this place in that room? A door belongs to its room and to the hall.
func belongs(k: String, room: String) -> bool:
	return k.begins_with(room) or k.ends_with(" door") and (room == "H" or nets[k].pos.distance_to(rooms[room].door) < 0.1)


func near_net(p: Vector3) -> String:
	var best := ""
	var least := 1e9
	var room := room_at(p)
	for k in nets:
		if nets[k].cat.is_empty():
			continue
		var far := Vector2(nets[k].pos.x - p.x, nets[k].pos.z - p.z).length()
		if not belongs(k, room):  # a place behind the wall is not near
			far += 18.0
		if far < least:
			least = far
			best = k
	return best


## Tells the teacher: all floor places and the ways between them.
func tell() -> void:
	for k in nets:
		if nets[k].ways:
			Yard.spot(k, nets[k].pos, 5.0 if k.begins_with("H") else 4.2)
	for k in nets:
		for n in nets[k].ways:
			if k < n:
				Yard.road(k, n)


## A place off the net (the foot of a cloth, a table top): make it known and tie it to the floor places in reach.
func foot(name_: String, p: Vector3, radius := 1.4, most := 3) -> void:
	Yard.spot(name_, p, radius)
	for w in [0.9, 0.5, 0.36]:
		if _foot(name_, p, most, w):
			return
	for far in [4.0, 7.0, 10.0, 14.0]:  # nothing straight: one more place beside it
		for i in 16:
			var c: Vector3 = p + Vector3(cos(i * TAU / 16.0), 0, sin(i * TAU / 16.0)) * far
			if free_at(c, 0.8, 0.35, 2.4) and free_way(p + Vector3.UP * 0.05, c + Vector3.UP * 0.05, 0.4, 0.35, 2.0):
				for k: String in Yard.spots:
					if k != name_ and Yard.spots[k].pos.distance_to(c) < 2.0 and Yard.spots[k].roads and free_way(p + Vector3.UP * 0.05, Yard.spots[k].pos + Vector3.UP * 0.05, 0.4, 0.35, 2.0):
						Yard.road(name_, k)
						return
				Yard.spot(name_ + " side", c, 1.8)
				if _foot(name_ + " side", c, most, 0.5):
					Yard.road(name_, name_ + " side")
					return
				Yard.spots.erase(name_ + " side")


func _foot(name_: String, p: Vector3, most: int, wide_: float) -> bool:
	var here := room_at(p)
	var near := []
	for k in nets:
		if nets[k].ways.is_empty():
			continue
		var far: float = nets[k].pos.distance_to(p)
		if far < 32.0 and room_at(nets[k].pos) == here:  # not through a mouse hole into the next room
			near.append([far, k])
	near.sort()
	var n := 0
	for x in near:
		if free_way(p + Vector3.UP * 0.05, nets[x[1]].pos + Vector3.UP * 0.05, wide_, 0.35, 2.0):
			Yard.road(name_, x[1])
			n += 1
			if n >= most:
				break
	return n > 0


## The way left has to shrink evenly wherever one walks. Whoever goes along a road comes close to other places and from then on
## counts from them: each of them has to know the rest of that road, or the road is no good and one is sent past them.
func even_out() -> void:
	for s in rooms:
		var n_ := 0  # places added on roads
		var at := {}
		for k: String in Yard.spots:
			var p: Vector3 = Yard.spots[k].pos
			if p.y < 1.0 and rooms[s].rect.grow(2.4).has_point(Vector2(p.x, p.z)):
				at[k] = p
		for k: String in at:  # a wide place must not swallow the foot of a climb beside it
			if nets.has(k):
				for f: String in at:
					if not nets.has(f):
						Yard.spots[k].radius = clampf(0.55 * at[k].distance_to(at[f]), 1.2, Yard.spots[k].radius)
		var line := []
		for u: String in at:
			for e: Dictionary in Yard.spots[u].roads:
				if e.how == "walk" and at.has(e.to) and not e.open.is_valid():
					line.append([u, e.to])
		while line and line.size() < 3000:
			var x: Array = line.pop_back()
			var bad := []
			for w: String in _passed(at, x[0], x[1]):
				if _known(at, w, x[1]):
					continue
				if at[w].distance_to(at[x[1]]) < 1.2 or free_way(at[w] + Vector3.UP * 0.05, at[x[1]] + Vector3.UP * 0.05, 0.4, 0.35, 2.0):
					Yard.road(w, x[1])
					line.append([w, x[1]])
					line.append([x[1], w])
				else:
					bad.append(w)
			if bad and _round(at, x[0], x[1]):
				Yard.spots[x[0]].roads = Yard.spots[x[0]].roads.filter(func(e): return e.to != x[1] or e.how != "walk")
			else:
				for w in bad:  # the road is needed: then the place beside it must not reach as far as the road, and the road gets a place of its own there
					var c: Vector3 = Geometry3D.get_closest_point_to_segment(at[w], at[x[0]], at[x[1]])
					var off: float = c.distance_to(at[w])
					Yard.spots[w].radius = minf(Yard.spots[w].radius, maxf(1.0, 0.8 * off))
					var k: String = "%s%s." % [s, n_]
					if off > 0.8 and n_ < 40 and at.keys().all(func(o): return at[o].distance_to(c) > 1.6):
						n_ += 1
						place(k, c)
						at[k] = c
						Yard.spot(k, c, minf(1.6, 0.9 * off))
						for o in [x[0], x[1]]:
							Yard.road(k, o)
							if nets.has(o):
								nets[k].ways.append(o)
								nets[o].ways.append(k)
							line.append([k, o])
							line.append([o, k])
		for u: String in Yard.spots:  # who jumps off and falls short must find the way on from where he lands
			var p: Vector3 = Yard.spots[u].pos
			if p.y < 2.0 or not rooms[s].rect.has_point(Vector2(p.x, p.z)):
				continue
			for e: Dictionary in Yard.spots[u].roads.duplicate():
				if e.how != "drop" or not at.has(e.to):
					continue
				var bad := false
				at[u] = Vector3(p.x, 0, p.z)
				for w: String in _passed(at, u, e.to):
					if not _known(at, w, e.to):
						if free_way(at[w] + Vector3.UP * 0.05, at[e.to] + Vector3.UP * 0.05, 0.4, 0.35, 2.0):
							Yard.road(w, e.to)
						else:
							bad = true
				at.erase(u)
				if bad and Yard.spots[u].roads.reduce(func(n, x): return n + int(x.how == "drop"), 0) > 1:
					Yard.spots[u].roads.erase(e)


## Places one is nearer to than to both ends somewhere on the road from u to v.
func _passed(at: Dictionary, u: String, v: String) -> Array:
	var a: Vector3 = at[u]
	var b: Vector3 = at[v]
	var long := a.distance_to(b)
	var ra: float = Yard.spots[u].radius
	var rb: float = Yard.spots[v].radius
	var out := []
	for w: String in at:
		if w == u or w == v:
			continue
		var c: Vector3 = at[w]
		var rc: float = Yard.spots[w].radius
		if Geometry3D.get_closest_point_to_segment(c, a, b).distance_to(c) > maxf(0.5 * long, rc):
			continue
		for i in range(1, int(long)):
			var far := (a.lerp(b, i / long)).distance_to(c)
			if far < i and far < long - i or far < rc and i > ra and long - i > rb:
				out.append(w)
				break
	return out


func _known(at: Dictionary, w: String, v: String) -> bool:  # is there a road that leads there almost straight
	var most: float = at[w].distance_to(at[v]) + 1.5
	for e: Dictionary in Yard.spots[w].roads:
		if e.to == v:
			return true
		if e.how == "walk" and nets.has(e.to) and at.has(e.to) and at[w].distance_to(at[e.to]) + at[e.to].distance_to(at[v]) < most and Yard.spots[e.to].roads.any(func(x): return x.to == v):
			return true
	return false


func _round(at: Dictionary, u: String, v: String) -> bool:  # does one come from u to v without the straight road
	var most: float = 2.5 * at[u].distance_to(at[v]) + 14.0
	var cost := {u: 0.0}
	var open := [u]
	while open:
		var k: String = open.pop_front()
		for e: Dictionary in Yard.spots[k].roads:
			if e.how != "walk" or not at.has(e.to) or k == u and e.to == v:
				continue
			var c: float = cost[k] + at[k].distance_to(at[e.to])
			if c < most and c < cost.get(e.to, 1e9):
				if e.to == v:
					return true
				cost[e.to] = c
				open.append(e.to)
	return false
