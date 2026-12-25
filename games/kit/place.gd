extends Node3D
## PLACES: ground, buildings and whole worlds laid out by chance: textured, furnished, solid, cheap to draw, and with the teacher's
## roads (Yard.spot, Yard.road) laid through them. Metres, y up. Without pictures only the solid parts and the roads are made, exactly the same ones.
##
##   const Place := preload("res://kit/place.gd")
##   var place := Place.new()
##   func build(r):
##       add_child(place)
##       place.start(r, {"style": "toon", "theme": ["dungeon", "medieval"]})     # theme: these words are tried first with every model's name
##       var got = place.make("castle", {"land": "autumn"})                      # a whole place, all kinds in place_sets.gd
##       player.position = got.start                                             # got.goal is the far end, got.plan its rooms, got.land its ground
##       var c = place.marks["nook"][2]                                          # a good place for a chest: {"at", "yaw", "room"}
##       Items.chest(self, c.at, {"turn": c.yaw, "holds": "potion"})
##       place.prop(["barrel"], got.start + Vector3(2, 0, 0), 0.0, 0.9)          # your own things on top
##       place.done()                                                            # LAST: draws everything and tells the teacher the roads
##
## WHOLE PLACES  make("dungeon" "castle" "home" "village" "street" "harbour" "factory" "station" "ruins" "cave" "sky" "tower", options), see place_sets.gd
## ROOMS         var plan = Place.Plan.new(place, {...}); plan.wander({...}) by chance, plan.house({...}) or plan.draw([...]) by hand; plan.raise(look). place_plan.gd
## COUNTRY       var land = Place.Land.new(place, {"kind": "hills"}); land.path, river, lake, sea, raise, scatter, grass, float_island. place_land.gd
## CAVES         var rock = Place.Rock.new(place, corner, corner); rock.room, tunnel, chimney, raise. place_rock.gd
## Build first, strew afterwards: land.scatter keeps off roads, water and claimed ground known at that moment.
## Several may stand in one game: set place.frame = Transform3D(Basis(Vector3.UP, turn), where) before you build the next one, and give plans a "title" ("mill ").
##
## WHAT YOU GET BACK
##   place.spots[name].at, place.roads   what the teacher was told; roads added with place.road(a, b, how) are told too. Join your own spots to them.
##   place.marks[kind]    lists of {"at", "yaw", "room"}: "room" (middle of every room), "nook" (at a wall, far from the doors, one per room), "table" (its top),
##                        "key" (where the key of each lock can always be reached), and "roof" "shop" "pier end" "altar" "platform" "gap" "rest" ... from the ready places
##   got.plan.links       every doorway: {"at", "yaw", "wide", "high", "how", "lock", "a", "b"}. Where "lock" is not "" (it is a colour: "red") the road is shut until you call
##                        place.unlock(name): hang a door there and put its key where got.plan.keys says ({"lock", "room", "at", "yaw"}), or the way is open and the lock means nothing:
##       for l in got.plan.links:
##           if l.lock:
##               Items.door(self, l.at, {"turn": l.yaw, "wide": l.wide, "high": l.high, "frame": false, "key": l.lock, "then": func(_by): place.unlock(l.lock)})
##       for k in got.plan.keys:
##           Items.chest(self, k.at, {"turn": k.yaw, "holds": k.lock + " key"})
##   place.zone_at(point) {} or {"kind": "water" "lava" "mud" "wind" "ice" "swamp" "ladder", "top", "push", "hurt"}: what a body is in. The same are Area3D (group "zone").
##   place.insides        for Look.dress(self, r, {"where": "both", "rooms": place.insides})
##
## BY HAND  (s is a surface: plain words "mossy stone wall", painted "plaster #e8d8c0", tinted "castle wall *#ffd0b0", or any Material)
##   box beam pillar turned wall(with doors and windows) roof battlement stairs spiral railing bridge ladder fence rug doorstep slice   solid and textured
##   prop(words, at, yaw, height, "box" | "trunk" | "none")   a model of the library, by the hundred if you like: the same ones are drawn as one
##   lamp torch flame ceiling_lamp lamp_post glow   light. zone(kind, at, size, {"push", "hurt"})   spot road mark off_roads(at, metres)
## Models are read from the drive when they come for the first time: many different ones make the first picture slow, few that repeat are free.

const Plan := preload("res://kit/place_plan.gd")
const Land := preload("res://kit/place_land.gd")
const Rock := preload("res://kit/place_rock.gd")
const Sets := preload("res://kit/place_sets.gd")
const CHUNK := 24.0  # what stands in one square this wide is drawn as one piece

var r: RandomNumberGenerator  ## chance that decides
var q := RandomNumberGenerator.new()  ## chance for looks only, never used without pictures
var style := ""  ## which models of the library: "toon", "painted", "real", "retro" or ""
var coarse := 1.5  ## how much bigger than life the pattern of every surface is: small stones are only noise in a small picture
var theme := []  ## words tried together with every model's name first, so that things belong together: ["dungeon", "medieval"]
var frame := Transform3D()  ## everything is built inside this; move or turn it to put a building somewhere else
var spots := {}  ## name -> {at, radius}
var roads := []  ## {a, b, how, open, both}
var marks := {}  ## named places to put things: name -> Array of {at, yaw, room}
var locks := {}  ## name of a lock -> true while it is shut
var insides := []  ## AABB of every building's inside, for Look.dress({"where": "both", "rooms": place.insides})
var zones := []  ## {kind, box, top, push, hurt, node}
var seen := DisplayServer.get_name() != "headless"

var _mats := {}
var _heaps := {}
var _bodies := {}
var _props := {}
var _lamps := []
var _flames := []
var _told := {}
var _found := {}


## Call first. what: {"style": "toon"}
func start(chance: RandomNumberGenerator, what := {}) -> void:
	r = chance
	q.seed = r.randi()
	style = what.get("style", Lib.style)
	Lib.style = style
	theme = what.get("theme", [])


## A whole place in one call, see place_sets.gd: "dungeon", "castle", "home", "tower", "station" ... -> {"start", "goal", "plan", "land" ...}
func make(kind: String, o := {}) -> Dictionary:
	var sets := Sets.new(self)
	return sets.tower(Vector3.ZERO, o) if kind == "tower" else sets.call(kind, o)


# ---- surfaces ------------------------------------------------------------------------------------------------------
## A surface by plain words ("mossy stone wall"), kept, so that the same words are the same surface everywhere in this place.
## "plaster #e8d8c0" is painted in that colour, "castle wall *#ffd0b0" is tinted by it. metres: how much one repeat covers, 0: by itself.
## Any Material may be given instead of words wherever a surface is asked for.
func surface(words: String, metres := 0.0) -> Material:
	if _mats.has(words):
		return _mats[words]
	var part := words.split("#")
	var m: StandardMaterial3D = Lib.surface(part[0].trim_suffix("*").strip_edges(), q, metres)
	m = m.duplicate()
	var size := metres if metres > 0.0 else coarse / maxf(m.uv1_scale.x, 0.01)
	m.uv1_triplanar = false
	m.uv1_world_triplanar = false
	m.uv1_scale = Vector3.ONE / size
	m.vertex_color_use_as_albedo = true
	if part.size() > 1:
		m.albedo_color = Color(part[1].strip_edges())
		if not part[0].ends_with("*") and m.albedo_texture and seen:  # paint: only a breath of the pattern is left
			var im: Image = m.albedo_texture.get_image()
			if im.is_compressed():
				im.decompress()
			im.convert(Image.FORMAT_RGB8)
			im.resize(256, 256)
			im.adjust_bcs(1.0, 0.35, 0.0)
			var mean := im.duplicate() as Image
			mean.resize(1, 1, Image.INTERPOLATE_LANCZOS)
			im.adjust_bcs(0.93 / maxf(mean.get_pixel(0, 0).r, 0.05), 1.0, 1.0)
			im.generate_mipmaps()
			m.albedo_texture = ImageTexture.create_from_image(im)
	_mats[words] = m
	return m


## A surface of one's own under a name, used by that name from then on.
func give(words: String, m: Material) -> void:
	_mats[words] = m


func _mat(s) -> Material:
	return s if s is Material else surface(s)


# ---- the heap: faces are gathered per surface and per square and drawn together ------------------------------------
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


## One four-cornered face seen from its front: a lower left, b lower right, c upper right, d upper left. low and top: how light its lower and upper edge are.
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
		h.t.append(wt.x)
		h.t.append(wt.y)
		h.t.append(wt.z)
		h.t.append(1.0)
		h.u.append(Vector2(p.dot(ta), -p.dot(bi)))
	var lo := Color(low, low, low)
	var hi := Color(top, top, top)
	h.c.append(lo)
	h.c.append(lo)
	h.c.append(hi)
	h.c.append(hi)
	h.i.append_array([k, k + 3, k + 2, k, k + 2, k + 1])


func tri(s, a: Vector3, b: Vector3, c: Vector3) -> void:
	quad(s, a, b, c, c)


# ---- solid things --------------------------------------------------------------------------------------------------
func shape(form: Shape3D, at: Transform3D) -> void:
	var t := frame * at
	var k := Vector3i((t.origin / CHUNK).floor())
	if not _bodies.has(k):
		_bodies[k] = []
	_bodies[k].append([form, t])


func block(at: Vector3, size: Vector3, yaw := 0.0) -> void:  ## an unseen solid box; at: middle of its underside
	var b := BoxShape3D.new()
	b.size = size.max(Vector3.ONE * 0.02)
	shape(b, Transform3D(Basis(Vector3.UP, yaw), at + Vector3(0, size.y / 2, 0)))


## A box with a surface. at: the middle of its underside. skip: faces nobody can see, any of "t b l r f k" (top, bottom, left, right, front -z, back +z).
func box(at: Vector3, size: Vector3, s, yaw := 0.0, skip := "", solid := true) -> void:
	if solid:
		block(at, size, yaw)
	if not seen:
		return
	var was := frame
	if yaw != 0.0:
		frame = frame * Transform3D(Basis(Vector3.UP, yaw), at)
		at = Vector3.ZERO
	var a := at - Vector3(size.x / 2, 0, size.z / 2)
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


## A beam from a to b (middle line), wide across and high.
func beam(a: Vector3, b: Vector3, wide: float, high: float, s, solid := false) -> void:
	var d := b - a
	if d.length() < 0.01:
		return
	var side := d.cross(Vector3.UP)
	side = Vector3.RIGHT if side.length() < 0.01 else side.normalized()
	var up := side.cross(d).normalized()
	var x := side * wide / 2
	var y := up * high / 2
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
		shape(f, Transform3D(Basis(side, up, -d.normalized()), (a + b) / 2))


## Any upright round thing: a list of [radius, height] from below to above, turned around its middle.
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
		shape(c, Transform3D(Basis(), at + Vector3(0, (line[-1][1] + line[0][1]) / 2, 0)))


func _smooth(s, at: Vector3, va: Vector3, vb: Vector3, p: Array, o: Array, u0: float) -> void:
	var h := _heap(s, frame * at)
	var k := h.v.size()
	var tilt := Vector3(0, (p[0] - o[0]) / maxf(absf(o[1] - p[1]), 0.001), 0)
	var wide: float = va.distance_to(vb) * p[0]
	var n := 0
	for e in [[va, p, 0.0], [vb, p, 1.0], [vb, o, 1.0], [va, o, 0.0]]:
		h.v.append(frame * (at + e[0] * e[1][0] + Vector3(0, e[1][1], 0)))
		h.n.append(frame.basis * (e[0] + tilt).normalized())
		var ta: Vector3 = frame.basis * Vector3.UP.cross(e[0])
		h.t.append_array([ta.x, ta.y, ta.z, 1.0])
		h.u.append(Vector2(u0 + wide * e[2], -(at.y + e[1][1])))
		h.c.append(Color.WHITE)
		n += 1
	h.i.append_array([k, k + 3, k + 2, k, k + 2, k + 1])


## A pillar with foot and head. round: 0 square, else the number of sides.
func pillar(at: Vector3, high: float, wide: float, s, round := 12) -> void:
	var w := wide / 2
	if round == 0:
		box(at, Vector3(wide * 1.3, high * 0.07, wide * 1.3), s, 0.0, "b", false)
		box(at + Vector3(0, high * 0.07, 0), Vector3(wide, high * 0.86, wide), s, 0.0, "tb", false)
		box(at + Vector3(0, high * 0.93, 0), Vector3(wide * 1.3, high * 0.07, wide * 1.3), s, 0.0, "t", false)
		block(at, Vector3(wide * 1.1, high, wide * 1.1))
	else:
		var f := minf(0.5, high * 0.1)
		turned(at, [[w * 1.4, 0.0], [w * 1.4, f * 0.6], [w * 1.05, f], [w * 0.92, high - f], [w * 1.4, high - f * 0.5], [w * 1.4, high]], s, round, false)
		var c := CylinderShape3D.new()
		c.radius = w * 1.1
		c.height = high
		shape(c, Transform3D(Basis(), at + Vector3(0, high / 2, 0)))


# ---- walls ---------------------------------------------------------------------------------------------------------
## A straight wall from a to b (both on the ground, in the middle of its thickness). Seen from a to b its right side wears `right`, its left side `left`.
## holes: openings, each {"at": metres from a to its middle, "wide", "high", "sill": height of its lower edge, "arch": true, "glass": surface or null}
## look: {"right", "left", "trim": surface of edges and frames, "skirt": height of a board along the foot, "ends": false when both ends touch other walls, "top": true to draw the upper side}
func wall(a: Vector3, b: Vector3, high: float, thick: float, look: Dictionary, holes := []) -> void:
	var long := Vector2(b.x - a.x, b.z - a.z).length()
	if long < 0.02:
		return
	var was := frame
	var d := (b - a) / long
	d.y = 0
	frame = frame * Transform3D(Basis(d, Vector3.UP, d.cross(Vector3.UP)), a)  # x along the wall, +z its right side
	var right = look.get("right", look.get("left"))
	var left = look.get("left", right)
	var trim = look.get("trim", right)
	var t := thick / 2
	var cuts := holes.duplicate()
	cuts.sort_custom(func(x, y): return x.at < y.at)
	var x0 := 0.0
	for h in cuts:
		_panel(x0, h.at - h.wide / 2, 0, high, t, right, left, trim, true)
		var sill: float = h.get("sill", 0.0)
		if sill > 0:
			_panel(h.at - h.wide / 2, h.at + h.wide / 2, 0, sill, t, right, left, trim, true)
			quad(trim, Vector3(h.at - h.wide / 2, sill, t), Vector3(h.at + h.wide / 2, sill, t), Vector3(h.at + h.wide / 2, sill, -t), Vector3(h.at - h.wide / 2, sill, -t))
		_over(h, high, t, right, left, trim)
		x0 = h.at + h.wide / 2
	_panel(x0, long, 0, high, t, right, left, trim, true)
	if look.get("ends", true):
		quad(trim, Vector3(0, 0, -t), Vector3(0, 0, t), Vector3(0, high, t), Vector3(0, high, -t))
		quad(trim, Vector3(long, 0, t), Vector3(long, 0, -t), Vector3(long, high, -t), Vector3(long, high, t))
	if look.get("top", false):
		quad(trim, Vector3(0, high, t), Vector3(long, high, t), Vector3(long, high, -t), Vector3(0, high, -t))
	var skirt: float = look.get("skirt", 0.0)
	if skirt > 0 and seen:
		x0 = 0.0
		for h in cuts + [{"at": long + 1.0, "wide": 2.0}]:
			if h.get("sill", 0.0) > 0:
				continue
			var x1: float = minf(h.at - h.wide / 2, long)
			if x1 - x0 > 0.05:
				for z in [t + 0.02, -t - 0.02]:
					box(Vector3((x0 + x1) / 2, 0, z), Vector3(x1 - x0, skirt, 0.05), trim, 0.0, "b", false)
			x0 = h.at + h.wide / 2
	frame = was


func _panel(x0: float, x1: float, y0: float, y1: float, t: float, right, left, _trim, solid: bool) -> void:
	if x1 - x0 < 0.01 or y1 - y0 < 0.01:
		return
	if solid:
		block(Vector3((x0 + x1) / 2, y0, 0), Vector3(x1 - x0, y1 - y0, 2 * t))
	if not seen:
		return
	var y := [y0, y1]
	var light := [1.0, 1.0]
	if y0 == 0.0 and y1 > 1.6:  # a little darker toward floor and ceiling
		y = [0.0, 0.7, y1 - 0.8, y1]
		light = [0.62, 1.0, 1.0, 0.72]
	for k in y.size() - 1:
		if right != null:
			quad(right, Vector3(x0, y[k], t), Vector3(x1, y[k], t), Vector3(x1, y[k + 1], t), Vector3(x0, y[k + 1], t), light[k], light[k + 1])
		if left != null:
			quad(left, Vector3(x1, y[k], -t), Vector3(x0, y[k], -t), Vector3(x0, y[k + 1], -t), Vector3(x1, y[k + 1], -t), light[k], light[k + 1])


func _over(h: Dictionary, high: float, t: float, right, left, trim) -> void:
	var x0: float = h.at - h.wide / 2
	var x1: float = h.at + h.wide / 2
	var sill: float = h.get("sill", 0.0)
	var top: float = sill + h.high
	var bow: float = minf(h.wide / 2, h.high * 0.4) if h.get("arch", false) else 0.0
	if top < high - 0.01:
		block(Vector3(h.at, top, 0), Vector3(h.wide, high - top, 2 * t))
	if sill > 0:  # nobody climbs through a window
		block(Vector3(h.at, sill, 0), Vector3(h.wide, h.high, 0.08))
	if not seen:
		return
	var n := 8 if bow > 0 else 1
	var line := []
	for i in n + 1:
		var c := -cos(PI * i / n) if n > 1 else -1.0 + 2.0 * i
		line.append(Vector2(h.at + c * h.wide / 2, top - bow + (sqrt(maxf(0.0, 1 - c * c)) * bow if n > 1 else 0.0)))
	for i in n:
		var p: Vector2 = line[i]
		var o: Vector2 = line[i + 1]
		if right != null:
			quad(right, Vector3(p.x, p.y, t), Vector3(o.x, o.y, t), Vector3(o.x, high, t), Vector3(p.x, high, t), 0.9, 0.72)
		if left != null:
			quad(left, Vector3(o.x, o.y, -t), Vector3(p.x, p.y, -t), Vector3(p.x, high, -t), Vector3(o.x, high, -t), 0.9, 0.72)
		quad(trim, Vector3(o.x, o.y, t), Vector3(p.x, p.y, t), Vector3(p.x, p.y, -t), Vector3(o.x, o.y, -t), 0.8, 0.8)
	quad(trim, Vector3(x0, sill, t), Vector3(x0, sill, -t), Vector3(x0, top - bow, -t), Vector3(x0, top - bow, t), 0.8, 0.9)
	quad(trim, Vector3(x1, sill, -t), Vector3(x1, sill, t), Vector3(x1, top - bow, t), Vector3(x1, top - bow, -t), 0.8, 0.9)
	# the frame stands out a little on both sides
	var w: float = h.get("frame", 0.16)
	if w > 0:
		for z in [t + 0.03, -t - 0.03]:
			for i in n:
				var p: Vector2 = line[i]
				var o: Vector2 = line[i + 1]
				var m := Vector2(h.at, top - bow)
				var po := p + (p - m).normalized() * w if bow > 0 else p + Vector2(-w if i == 0 else w, w)
				var oo := o + (o - m).normalized() * w if bow > 0 else o + Vector2(w, w)
				if z > 0:
					quad(trim, Vector3(p.x, p.y, z), Vector3(o.x, o.y, z), Vector3(oo.x, oo.y, z), Vector3(po.x, po.y, z))
				else:
					quad(trim, Vector3(o.x, o.y, z), Vector3(p.x, p.y, z), Vector3(po.x, po.y, z), Vector3(oo.x, oo.y, z))
				quad(trim, Vector3(po.x, po.y, maxf(z, 0) if z > 0 else -t), Vector3(oo.x, oo.y, maxf(z, 0) if z > 0 else -t), Vector3(oo.x, oo.y, t if z > 0 else z), Vector3(po.x, po.y, t if z > 0 else z))
			for x in [x0 - w / 2, x1 + w / 2]:
				box(Vector3(x, sill, z - 0.015 * signf(z)), Vector3(w, top - bow - sill, 0.05), trim, 0.0, "b", false)
			if sill > 0:
				box(Vector3(h.at, sill - w * 0.8, z), Vector3(h.wide + 2.6 * w, w * 0.8, 0.12), trim, 0.0, "", false)
	var glass = h.get("glass")
	if glass != null:
		quad(glass, Vector3(x0, sill, 0.02), Vector3(x1, sill, 0.02), Vector3(x1, top, 0.02), Vector3(x0, top, 0.02))
		quad(glass, Vector3(x1, sill, -0.02), Vector3(x0, sill, -0.02), Vector3(x0, top, -0.02), Vector3(x1, top, -0.02))
		for i in 1 if h.wide < 1.0 else 2:
			box(Vector3(h.at + (0.0 if h.wide < 1.0 else (i - 0.5) * h.wide / 1.5), sill, 0), Vector3(0.05, top - sill, 0.07), trim, 0.0, "tb", false)
		box(Vector3(h.at, sill + h.high * 0.5, 0), Vector3(h.wide, 0.05, 0.07), trim, 0.0, "lr", false)


# ---- roofs, battlements, floors in the air --------------------------------------------------------------------------
## A roof over a rectangle at height y. kind: "gable" (ridge along the longer side), "hip", "flat" (with a low wall around, one can walk on it), "battlement".
## s: its surface, wall: the surface of the gables. over: how far it stands out. pitch: height per metre of half width. Bodies can stand on it.
func roof(at: Rect2, y: float, kind: String, s, wall_s, over := 0.5, pitch := 0.8, thick := 0.18) -> void:
	var c := at.get_center()
	if kind in ["flat", "battlement"]:
		box(Vector3(c.x, y - 0.3, c.y), Vector3(at.size.x, 0.3, at.size.y), s)
		var a := at.position
		var b := at.end
		var line := [Vector3(a.x, y, a.y), Vector3(b.x, y, a.y), Vector3(b.x, y, b.y), Vector3(a.x, y, b.y), Vector3(a.x, y, a.y)]
		for i in 4:
			if kind == "flat":
				var d: Vector3 = (line[i + 1] - line[i]).normalized() * 0.12
				wall(line[i] - d, line[i + 1] + d, 0.9, 0.25, {"right": wall_s, "left": wall_s, "top": true})
			else:
				battlement(line[i], line[i + 1], wall_s)
		return
	var was := frame
	var w := at.size.x
	var l := at.size.y
	if w > l:
		frame = frame * Transform3D(Basis(Vector3.UP, PI / 2), Vector3(c.x, y, c.y))
		w = at.size.y
		l = at.size.x
	else:
		frame = frame * Transform3D(Basis(), Vector3(c.x, y, c.y))
	var h := w / 2 * pitch
	var hw := w / 2 + over
	var hl := l / 2 + over
	var low := -over * pitch
	var cut := w / 2 if kind == "hip" else 0.0
	for e in [-1.0, 1.0]:
		var p := [Vector3(e * hw, low, -hl), Vector3(e * hw, low, hl), Vector3(0, h, hl - cut - (over if cut else 0.0)), Vector3(0, h, -hl + cut + (over if cut else 0.0))]
		var up := Vector3(0, thick, 0)
		if e > 0:
			quad(s, p[1] + up, p[0] + up, p[3] + up, p[2] + up)
			quad(wall_s, p[0], p[1], p[2], p[3], 0.7, 0.7)
			quad(s, p[1], p[0], p[0] + up, p[1] + up)
		else:
			quad(s, p[0] + up, p[1] + up, p[2] + up, p[3] + up)
			quad(wall_s, p[1], p[0], p[3], p[2], 0.7, 0.7)
			quad(s, p[0], p[1], p[1] + up, p[0] + up)
		var f := ConvexPolygonShape3D.new()
		f.points = PackedVector3Array([p[0], p[1], p[2], p[3], p[0] + up, p[1] + up, p[2] + up, p[3] + up])
		shape(f, Transform3D())
	for e in [-1.0, 1.0]:
		var z: float = e * hl
		if kind == "hip":
			var a := Vector3(-hw * e, low + thick, z)
			var b := Vector3(hw * e, low + thick, z)
			var t := Vector3(0, h + thick, z - e * (cut + over))
			tri(s, a, b, t)
			var f := ConvexPolygonShape3D.new()
			f.points = PackedVector3Array([a, b, t, a - Vector3(0, 0.3, 0), b - Vector3(0, 0.3, 0)])
			shape(f, Transform3D())
		else:
			for g in [-1.0, 1.0]:  # boards along the edge of the gable
				beam(Vector3(g * hw, low + thick / 2, z), Vector3(0, h + thick / 2, z), 0.08, thick + 0.16, wall_s)
			var gz: float = e * l / 2
			tri(wall_s, Vector3(-w / 2 * e, 0, gz), Vector3(w / 2 * e, 0, gz), Vector3(0, h, gz))
			tri(wall_s, Vector3(w / 2 * e, 0, gz - e * 0.2), Vector3(-w / 2 * e, 0, gz - e * 0.2), Vector3(0, h, gz - e * 0.2))
			var f := ConvexPolygonShape3D.new()
			f.points = PackedVector3Array([Vector3(-w / 2, 0, gz), Vector3(w / 2, 0, gz), Vector3(0, h, gz), Vector3(-w / 2, 0, gz - e * 0.2), Vector3(w / 2, 0, gz - e * 0.2), Vector3(0, h, gz - e * 0.2)])
			shape(f, Transform3D())
	beam(Vector3(0, h + thick, -hl + cut), Vector3(0, h + thick, hl - cut), 0.22, 0.14, s)
	frame = was


## The toothed top of a castle wall from a to b (at the height one stands on).
func battlement(a: Vector3, b: Vector3, s, thick := 0.45) -> void:
	var long := a.distance_to(b)
	var d := (b - a) / maxf(long, 0.01)
	var n := maxi(1, roundi(long / 1.5))
	var yaw := atan2(-d.z, d.x)
	box((a + b) / 2, Vector3(long, 0.75, thick), s, yaw, "b")
	for i in n:
		box(a + d * long * (i + 0.5) / n + Vector3(0, 0.75, 0), Vector3(long / n * 0.55, 0.7, thick), s, yaw, "b")


## A slice of a round floor between two radii and two angles (see spiral for angles), its top at `at`.
func slice(at: Vector3, near: float, far: float, from: float, to: float, s, thick := 0.3) -> void:
	var n := maxi(1, ceili(absf(to - from) / (TAU / 24)))
	for i in n:
		var a := lerpf(from, to, float(i) / n)
		var b := lerpf(from, to, float(i + 1) / n)
		if a > b:
			var t := a
			a = b
			b = t
		var va := Vector3(sin(a), 0, cos(a))
		var vb := Vector3(sin(b), 0, cos(b))
		var dn := Vector3(0, -thick, 0)
		var c := [at + va * near, at + va * far, at + vb * far, at + vb * near]
		quad(s, c[0], c[1], c[2], c[3])
		quad(s, c[1] + dn, c[0] + dn, c[3] + dn, c[2] + dn, 0.75, 0.75)
		quad(s, c[1] + dn, c[2] + dn, c[2], c[1], 0.9)
		if near > 0.05:
			quad(s, c[3] + dn, c[0] + dn, c[0], c[3], 0.9)
		if i == 0:
			quad(s, c[0] + dn, c[1] + dn, c[1], c[0], 0.9)
		if i == n - 1:
			quad(s, c[2] + dn, c[3] + dn, c[3], c[2], 0.9)
		var f := ConvexPolygonShape3D.new()
		f.points = PackedVector3Array([c[0], c[1], c[2], c[3], c[0] + dn, c[1] + dn, c[2] + dn, c[3] + dn])
		shape(f, Transform3D())


## The step before a door: from the floor at `at` down to the ground, `out` pointing away from the house. Bodies walk it as a slope.
func doorstep(at: Vector3, out: Vector3, wide := 2.2, down := 0.25, s = "stone tiles") -> void:
	stairs(at + out * maxf(0.7, down * 2.2) - Vector3(0, down, 0), at, wide, s)


# ---- ways up -------------------------------------------------------------------------------------------------------
## A straight flight. foot: middle of its front edge on the lower floor, head: middle of its back edge on the upper floor. Bodies walk it like a slope.
## what: {"solid": true for a full mass below, false for a thin flight one can walk under, "side": surface of its sides, "rail": "both" | "left" | "right" | "" , "rails": surface}
func stairs(foot: Vector3, head: Vector3, wide: float, s, what := {}) -> void:
	var d := Vector3(head.x - foot.x, 0, head.z - foot.z)
	var long := d.length()
	var up := head.y - foot.y
	var n := maxi(1, roundi(up / 0.19))
	var h := up / n
	var t := long / n
	var was := frame
	d = d / long
	frame = frame * Transform3D(Basis(d.cross(Vector3.UP), Vector3.UP, -d), foot)  # goes toward -z
	var full: bool = what.get("solid", true)
	var side = what.get("side", s)
	var w := wide / 2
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
	if full or what.get("back", true):
		quad(side, Vector3(w, 0 if full else up - 0.35, -long), Vector3(-w, 0 if full else up - 0.35, -long), Vector3(-w, up, -long), Vector3(w, up, -long))
	var c := ConvexPolygonShape3D.new()
	var under := 0.0 if full else 0.35
	c.points = PackedVector3Array([Vector3(-w, 0, t / 2), Vector3(w, 0, t / 2), Vector3(-w, up, -long + t / 2), Vector3(w, up, -long + t / 2), Vector3(-w, up, -long), Vector3(w, up, -long),
		Vector3(-w, 0.0 if full else up - under, -long), Vector3(w, 0.0 if full else up - under, -long), Vector3(-w, -0.1 if full else -under, t / 2), Vector3(w, -0.1 if full else -under, t / 2)])
	shape(c, Transform3D())
	var rail: String = what.get("rail", "")
	var rs = what.get("rails", side)
	if rail in ["both", "right"]:
		railing([Vector3(w - 0.06, 0, 0), Vector3(w - 0.06, up, -long)], rs, what.get("kind", "bars"))
	if rail in ["both", "left"]:
		railing([Vector3(-w + 0.06, 0, 0), Vector3(-w + 0.06, up, -long)], rs, what.get("kind", "bars"))
	frame = was


## Turning stairs around the point `mid` (on the lower floor): from angle `from` they climb `up` metres over `turn` turns (negative: the other way), between two radii.
## Angles as yaw: 0 is +z, a quarter turn is +x. what: {"post": radius of a pillar in the middle, "rail": true for a railing on the inner edge, "outer": true for one on the outer edge}
func spiral(mid: Vector3, up: float, near: float, far: float, s, from := 0.0, turn := 1.0, what := {}) -> void:
	var n := maxi(3, roundi(up / 0.19))
	var h := up / n
	var a := TAU * turn / n
	var side = what.get("side", s)
	var at := func(k: float, rad: float, y: float) -> Vector3: return mid + Vector3(sin(from + a * k) * rad, y, cos(from + a * k) * rad)
	var faces := PackedVector3Array()
	for i in n:
		var y := i * h
		var c: Array = [at.call(i, near, y), at.call(i, far, y), at.call(i, far, y + h), at.call(i, near, y + h)]
		if turn < 0:
			c = [c[1], c[0], c[3], c[2]]
		quad(s, c[0], c[1], c[2], c[3], 0.6, 0.85)
		var o: Array = [at.call(i, near, y + h), at.call(i, far, y + h), at.call(i + 1, far, y + h), at.call(i + 1, near, y + h)]
		if turn < 0:
			o = [o[1], o[0], o[3], o[2]]
		quad(s, o[0], o[1], o[2], o[3])
		var u: Array = [at.call(i, near, y - 0.25), at.call(i, far, y - 0.25), at.call(i + 1, far, y + h - 0.25), at.call(i + 1, near, y + h - 0.25)]
		if turn < 0:
			u = [u[1], u[0], u[3], u[2]]
		quad(side, u[1], u[0], u[3], u[2], 0.7, 0.7)
		quad(side, u[0], o[0], o[0], u[0])
		for rad in [near, far]:
			var e: Array = [at.call(i, rad, y - 0.25), at.call(i + 1, rad, y + h - 0.25), at.call(i + 1, rad, y + h), at.call(i, rad, y + h)]
			if (rad == far) == (turn < 0):
				e = [e[1], e[0], e[3], e[2]]
			quad(side, e[0], e[1], e[2], e[3])
		for g in 4:  # the slope bodies walk on, in narrow rings because it is steeper further in
			var r0 := lerpf(near, far, g / 4.0)
			var r1 := lerpf(near, far, (g + 1) / 4.0)
			var p0: Vector3 = at.call(i - 0.5, r0, y)
			var p1: Vector3 = at.call(i - 0.5, r1, y)
			var p2: Vector3 = at.call(i + 0.5, r1, y + h)
			var p3: Vector3 = at.call(i + 0.5, r0, y + h)
			var dn := Vector3(0, -0.25, 0)
			var both := [p0, p2, p1, p0, p3, p2, p0 + dn, p1 + dn, p2 + dn, p0 + dn, p2 + dn, p3 + dn]
			if i == n - 1:
				var e0: Vector3 = at.call(n, r0, up)
				var e1: Vector3 = at.call(n, r1, up)
				both += [p3, e1, p2, p3, e0, e1]
			if turn < 0:
				both.reverse()
			faces.append_array(both)
	var f := ConcavePolygonShape3D.new()
	f.set_faces(faces)
	shape(f, Transform3D())
	if what.get("post", 0.0) > 0:
		turned(mid, [[what.post, 0.0], [what.post, up + 1.0]], side, 12)
	for e in [["rail", near + 0.06], ["outer", far - 0.06]]:
		if what.get(e[0], false):
			var line := []
			for i in range(0, n + 1, 2):
				line.append(at.call(i, e[1], i * h))
			railing(line, what.get("rails", side), what.get("kind", "bars"))


## A railing along a line of points (at the floor). kind: "bars", "rope", "wall" (a low wall), "planks". Bodies cannot walk through it.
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
		if kind == "rope":
			for k in posts:
				for y in [0.5, 0.92]:
					var last: Vector3 = a + d * k / posts + up * y
					for j in range(1, 5):
						var next: Vector3 = a + d * (k + j / 4.0) / posts + up * y - Vector3(0, 0.12 * sin(PI * j / 4.0), 0)
						beam(last, next, 0.035, 0.035, s)
						last = next
			continue
		beam(a + up, b + up, 0.1, 0.07, s)
		beam(a + up * 0.12, b + up * 0.12, 0.05, 0.05, s)
		if kind == "planks":
			beam(a + up * 0.55, b + up * 0.55, 0.05, 0.18, s)
			continue
		var bars := maxi(1, roundi(flat / 0.25))
		for k in range(1, bars):
			var p := a + d * k / bars
			box(p + up * 0.12, Vector3(0.035, high * 0.86, 0.035), s, yaw, "tb", false)


## A bridge from a to b (the middle of its walk way at both ends). kind: "rope" (planks that hang a little), "wood" (on posts, `down` metres deep), "stone" (an arch).
func bridge(a: Vector3, b: Vector3, wide := 2.2, kind := "rope", s = null, down := 6.0) -> void:
	var d := b - a
	var long := d.length()
	var flat := Vector3(d.x, 0, d.z).normalized()
	var side := Vector3(-flat.z, 0, flat.x)
	var yaw := atan2(flat.x, flat.z)
	if s == null:
		s = "stone wall" if kind == "stone" else "old wood planks"
	var sag: float = {"rope": -long * 0.035, "wood": 0.0, "stone": long * 0.07}[kind]
	var at := func(t: float) -> Vector3: return a.lerp(b, t) + Vector3(0, sag * 4.0 * t * (1.0 - t), 0)
	var n := maxi(2, ceili(long / 1.5))
	for i in n:
		var u: Vector3 = at.call(float(i) / n)
		var v: Vector3 = at.call(float(i + 1) / n)
		var c := ConvexPolygonShape3D.new()
		var w := side * wide / 2
		var dn := Vector3(0, -0.25, 0)
		c.points = PackedVector3Array([u - w, u + w, v - w, v + w, u - w + dn, u + w + dn, v - w + dn, v + w + dn])
		shape(c, Transform3D())
		if kind == "stone":
			var x := (float(i) / n * 2.0 - 1.0)
			var y := (float(i + 1) / n * 2.0 - 1.0)
			var lu := u - Vector3(0, 0.5 + down * (1.0 - sqrt(maxf(0.0, 1.0 - x * x * 0.96))), 0)
			var lv := v - Vector3(0, 0.5 + down * (1.0 - sqrt(maxf(0.0, 1.0 - y * y * 0.96))), 0)
			quad(s, u + w, u - w, v - w, v + w)
			quad(s, lu - w, lu + w, lv + w, lv - w, 0.7, 0.7)
			quad(s, lu + w, u + w, v + w, lv + w)
			quad(s, u - w, lu - w, lv - w, v - w)
	if kind == "stone":
		for e in [-1.0, 1.0]:
			var line := []
			for i in n + 1:
				line.append(at.call(float(i) / n) + side * e * (wide / 2 - 0.15))
			railing(line, s, "wall", 0.8)
		return
	var planks := int(long / 0.34)
	for i in planks:
		var u: Vector3 = at.call((i + 0.5) / planks)
		box(u - Vector3(0, 0.08, 0), Vector3(wide, 0.08, 0.27), s, yaw + q.randf_range(-0.03, 0.03) if seen else yaw, "", false)
	for e in [-1.0, 1.0]:
		var line := []
		for i in n + 1:
			line.append(at.call(float(i) / n) + side * e * (wide / 2 - 0.06))
		railing(line, s, "rope" if kind == "rope" else "planks", 1.0)
		for i in n:
			beam(line[i] - Vector3(0, 0.14, 0), line[i + 1] - Vector3(0, 0.14, 0), 0.12, 0.14, s)
		if kind == "wood":
			for i in range(0, n + 1, 2):
				beam(line[i] - Vector3(0, 0.1, 0), line[i] - Vector3(0, down, 0), 0.2, 0.2, s, true)


## A ladder against a wall: from its foot `high` metres up, `out` pointing away from the wall. It carries the zone "ladder" (group "climb").
func ladder(foot: Vector3, high: float, out: Vector3, s = "old wood planks") -> void:
	var side := out.cross(Vector3.UP).normalized()
	var at := foot + out * 0.12
	for e in [-1.0, 1.0]:
		beam(at + side * e * 0.28, at + side * e * 0.28 + Vector3(0, high + 0.9, 0), 0.07, 0.07, s)
	for i in int(high / 0.32):
		var y := Vector3(0, 0.25 + i * 0.32, 0)
		beam(at - side * 0.28 + y, at + side * 0.28 + y, 0.05, 0.05, s)
	var a := zone("ladder", foot + out * 0.3, Vector3(0.7, high + 0.4, 0.7))
	a.set_meta("out", frame.basis * out)


## A fence through points on the ground (height is asked from land when given). kind: "wood", "stone", "iron"
func fence(points: Array, kind := "wood", land = null) -> void:
	for i in points.size() - 1:
		var a: Vector3 = points[i]
		var b: Vector3 = points[i + 1]
		var n := maxi(1, roundi(a.distance_to(b) / 2.2))
		var line := []
		for k in n + 1:
			var t := a.lerp(b, float(k) / n)
			line.append(land.on(t.x, t.z) if land else t)
		railing(line, "stone wall" if kind == "stone" else ("rusty metal" if kind == "iron" else "old wood planks"), {"wood": "planks", "stone": "wall", "iron": "bars"}[kind], 1.0 if kind != "iron" else 1.6)


## A carpet with a border, lying on the floor.
func rug(at: Vector3, size: Vector2, colour := Color(0.55, 0.12, 0.1), yaw := 0.0) -> void:
	if not seen:
		return
	var was := frame
	frame = frame * Transform3D(Basis(Vector3.UP, yaw), at)
	var edge := Color.from_hsv(fposmod(colour.h + 0.09, 1.0), colour.s * 0.55, minf(1.0, colour.v * 1.7))
	var y := 0.0
	for k in 4:
		var w: Vector2 = (size - Vector2.ONE * [0.0, 0.16, 0.42, 0.54][k]) / 2
		if w.x < 0.05 or w.y < 0.05:
			break
		y += 0.012
		quad("fluffy fabric #" + [edge, colour, edge, colour.darkened(0.25)][k].to_html(false), Vector3(-w.x, y, w.y), Vector3(w.x, y, w.y), Vector3(w.x, y, -w.y), Vector3(-w.x, y, -w.y))
	frame = was


## A lamp on a post beside a road.
func lamp_post(at: Vector3, high := 3.4, tone := Color(1.0, 0.82, 0.55), light := true) -> void:
	turned(at, [[0.16, 0.0], [0.14, 0.25], [0.06, 0.35], [0.05, high - 0.4]], "metal", 8, false)
	block(at, Vector3(0.24, high, 0.24))
	turned(at + Vector3(0, high - 0.4, 0), [[0.05, 0.0], [0.17, 0.06], [0.2, 0.36]], glow(tone, 2.6), 6, false, false)
	turned(at + Vector3(0, high - 0.04, 0), [[0.26, 0.0], [0.03, 0.22]], "metal", 6, false)
	if light:
		lamp(at + Vector3(0, high - 0.6, 0), tone, 2.2, 11.0)


# ---- models --------------------------------------------------------------------------------------------------------
## One model by chance for the first of these words the library knows (words, a list of words, or an entry). {} if none.
func find(what) -> Dictionary:
	if what is Dictionary:
		return what
	var some := _fitting(what)
	return some[r.randi() % some.size()] if some else {}


## Up to n different models for these words, for strewing them about (the theme is left out: trees are trees).
func kinds(what, n := 3) -> Array:
	if what is Dictionary:
		return [what]
	var some := _fitting(what, false).duplicate()
	var out := []
	while out.size() < n and some:
		out.append(some.pop_at(r.randi() % some.size()))
	return out


func _fitting(what, themed := true) -> Array:
	var key := str(what) + str(themed)
	if _found.has(key):
		return _found[key]
	var out := []
	for w in what if what is Array else [what]:
		for t in (theme if themed else []) + [""]:
			for mood in [style, ""] if style else [""]:
				out = Lib._best(Lib._ranked((w + " " + t).strip_edges(), mood, "model")).map(func(x): return Lib.entry(x[1])).filter(func(e): return not e.get("rigged", false))
				if out:
					break
			if out:
				break
		if out:
			break
	_found[key] = out
	return out


## How big a model is in metres when it is `tall` high (0: as it comes).
func size_of(entry: Dictionary, tall := 0.0) -> Vector3:
	var z = entry.get("size", [1, 1, 1])
	var v := Vector3(z[0], z[1], z[2])
	return v * (tall / v.y) if tall > 0 and v.y > 0 else v


## Puts a model down. how: "box" solid as a box, "trunk" a thin post (trees), "none" bodies walk through. Hundreds of the same cost as much as one.
## -> {"entry", "size", "at"} or {} when the library has nothing like it
func prop(what, at: Vector3, yaw := 0.0, tall := 0.0, how := "box") -> Dictionary:
	var e := find(what)
	if e.is_empty():
		return {}
	var size := size_of(e, tall)
	if how == "box":
		block(at, size, yaw)
	elif how == "trunk":
		var c := CylinderShape3D.new()
		c.radius = clampf(minf(size.x, size.z) * 0.08, 0.12, 0.6)
		c.height = maxf(size.y * 0.7, 1.0)
		shape(c, Transform3D(Basis(), at + Vector3(0, c.height / 2, 0)))
	if seen:
		var k := "%s|%s" % [e.id, snappedf(tall, 0.01)]
		if not _props.has(k):
			_props[k] = {"entry": e, "tall": tall, "at": []}
		_props[k].at.append(frame * Transform3D(Basis(Vector3.UP, yaw), at))
	return {"entry": e, "size": size, "at": frame * at}


## Many of one mesh. list: Transform3D each, already in the world.
func many(mesh: Mesh, m: Material, list: Array, shadow := true, far := 0.0, colours := PackedColorArray()) -> void:
	if not seen or list.is_empty():
		return
	var part := {}
	for k in list.size():
		var c := Vector3i((list[k].origin / (CHUNK * 1.5)).floor())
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
		if far > 0:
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
		var rig: bool = p.entry.get("rigged", false)
		if rig:
			for t in p.at:
				var one: Node3D = Lib.make(p.entry, p.tall)
				add_child(one)
				one.transform = t * one.transform
		else:
			for m in _meshes(n):
				var list := []
				for t in p.at:
					list.append(t * m[1])
				for s in m[0].mesh.get_surface_count():
					pass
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


func _meshes(n: Node, t := Transform3D(), root := true) -> Array:
	var out := []
	var here: Transform3D = t * n.transform if n is Node3D else t
	if n is MeshInstance3D and n.mesh and n.visible:
		out.append([n, here])
	for c in n.get_children():
		if c is Node3D and not c.visible:
			continue
		out += _meshes(c, here, false)
	return out


# ---- light, zones, the teacher's map -------------------------------------------------------------------------------
## A lamp's light (the thing itself is a prop). Only the few with shadow = true throw shadows.
func lamp(at: Vector3, colour := Color(1.0, 0.72, 0.42), strong := 2.0, far := 9.0, shadow := false, flame := false) -> void:
	_lamps.append([frame * at, colour, strong, far, shadow, flame])


## A torch on a wall. at: where it is fixed, out: away from the wall. light: false for a flame that lights nothing (cheaper).
func torch(at: Vector3, out: Vector3, tone := Color(1.0, 0.66, 0.34), light := true) -> void:
	var tip := at + out * 0.3 + Vector3(0, 0.28, 0)
	beam(at + out * 0.02, at + out * 0.2, 0.05, 0.05, "rusty metal")
	beam(at + out * 0.12 - Vector3(0, 0.22, 0), tip, 0.07, 0.07, "old wood")
	flame(tip - Vector3(0, 0.04, 0), 0.55)
	if light:
		lamp(tip + out * 0.35 + Vector3(0, 0.25, 0), tone, 2.6, 10.0)


## A burning flame, `size` metres high (no light of its own, see lamp).
func flame(at: Vector3, size := 0.5) -> void:
	_flames.append(frame * Transform3D(Basis().scaled(Vector3.ONE * size), at))


## A plain round lamp under a ceiling, with its light. at: on the ceiling.
func ceiling_lamp(at: Vector3, tone := Color(1.0, 0.9, 0.75), strong := 1.6, far := 8.5) -> void:
	turned(at - Vector3(0, 0.12, 0), [[0.02, -0.02], [0.2, 0.0], [0.24, 0.06], [0.24, 0.12]], glow(tone, 2.2), 12, false, false)
	lamp(at - Vector3(0, 0.5, 0), tone, strong, far)


## A surface that shines by itself.
func glow(tone: Color, strong := 2.0) -> Material:
	var k := "glow %s %.1f" % [tone.to_html(), strong]
	if not _mats.has(k):
		var m := StandardMaterial3D.new()
		m.albedo_color = tone
		m.emission_enabled = true
		m.emission = tone
		m.emission_energy_multiplier = strong
		_mats[k] = m
	return _mats[k]


## A stretch of space that does something to a body: kind "water", "lava", "mud", "wind", "ice", "swamp", "ladder" ... It is an Area3D on layer 5, in the group "zone",
## with the metas "kind", "top" (height of the surface), "push" (metres a second) and "hurt" (share of health a second).
## at: middle of its underside. Ask zone_at(point) without physics.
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
	a.transform = frame * Transform3D(Basis(), at + Vector3(0, size.y / 2, 0))
	var top: float = (frame * (at + Vector3(0, size.y, 0))).y
	a.set_meta("kind", kind)
	if kind in ["water", "swamp"]:
		a.add_to_group("water")
		a.set_meta("surface", top)
	elif kind == "ladder":
		a.add_to_group("climb")
	a.set_meta("top", top)
	a.set_meta("push", frame.basis * what.get("push", Vector3.ZERO))
	a.set_meta("hurt", what.get("hurt", 0.4 if kind == "lava" else 0.0))
	add_child(a)
	zones.append({"kind": kind, "t": a.transform.affine_inverse(), "half": size / 2, "top": top, "push": a.get_meta("push"), "hurt": a.get_meta("hurt"), "node": a, "where": what.get("where")})
	return a


## The zone at a point of the world, {} if none: {"kind", "top", "push", "hurt"}.
func zone_at(p: Vector3) -> Dictionary:
	for z in zones:
		var o: Vector3 = (z.t * p).abs()
		if o.x <= z.half.x and o.y <= z.half.y and o.z <= z.half.z and (z.where == null or z.where.call(p)):
			return z
	return {}


## A place one can stand, for the teacher. Two spots of one name are one: the later one is forgotten.
func spot(name_: String, at: Vector3, radius := 1.0) -> String:
	if not spots.has(name_):
		spots[name_] = {"at": frame * at, "radius": radius}
	return name_


func road(a: String, b: String, how := "walk", open := Callable(), both := true) -> void:
	roads.append({"a": a, "b": b, "how": how, "open": open, "both": both})


## Is a point (seen from above) at least `room` metres away from every road? Ask before you put something in the open.
func off_roads(at: Vector3, room := 1.5) -> bool:
	at = frame * at
	var q := Vector2(at.x, at.z)
	for e in roads:
		var a: Vector3 = spots[e.a].at
		var b: Vector3 = spots[e.b].at
		if maxf(a.y, b.y) > at.y - 1.0 and minf(a.y, b.y) < at.y + 3.0 and Geometry2D.get_closest_point_to_segment(q, Vector2(a.x, a.z), Vector2(b.x, b.z)).distance_to(q) < room:
			return false
	return true


## A named place to put something.
func mark(kind: String, at: Vector3, yaw := 0.0, room := "") -> void:
	if not marks.has(kind):
		marks[kind] = []
	marks[kind].append({"at": frame * at, "yaw": yaw + frame.basis.get_euler().y, "room": room})


## The road behind this lock is open from now on.
func unlock(name_: String) -> void:
	locks[name_] = false


func is_open(name_: String) -> bool:
	return not locks.get(name_, false)


# ---- everything gathered so far becomes real -----------------------------------------------------------------------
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
