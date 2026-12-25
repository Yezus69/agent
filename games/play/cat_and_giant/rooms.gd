extends RefCounted
## The plan of the flat and what stands in its rooms.

const S := 20.0
const HIGH := 48.0
const House := preload("res://play/cat_and_giant/house.gd")
const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const PILE := preload("res://play/cat_and_giant/pile.gdshader")
const WATER := preload("res://play/cat_and_giant/water.gdshader")
const Gadgets := preload("res://play/cat_and_giant/gadgets.gd")
const MOODS := {
	"morning": {"sun": Color(1.0, 0.86, 0.66), "power": 6.4, "up": 36.0, "sky": "indoor/veranda", "fill": Color(0.80, 0.84, 0.95), "amount": 0.40, "outside": Color(1.15, 1.12, 1.05), "fog": Color(1.0, 0.9, 0.76)},
	"noon": {"sun": Color(1.0, 0.95, 0.86), "power": 6.4, "up": 52.0, "sky": "indoor/veranda", "fill": Color(0.88, 0.90, 0.95), "amount": 0.50, "outside": Color(1.3, 1.3, 1.28), "fog": Color(1.0, 0.97, 0.9)},
	"evening": {"sun": Color(1.0, 0.70, 0.45), "power": 6.2, "up": 27.0, "sky": "indoor/fireplace", "fill": Color(0.82, 0.78, 0.80), "amount": 0.42, "outside": Color(1.15, 0.90, 0.68), "fog": Color(1.0, 0.78, 0.6)},
	"grey": {"sun": Color(0.86, 0.90, 1.0), "power": 2.6, "up": 46.0, "sky": "indoor/veranda", "fill": Color(0.80, 0.86, 0.98), "amount": 0.62, "outside": Color(0.8, 0.86, 0.95), "fog": Color(0.85, 0.9, 1.0), "lamps": 1.6},
}
const HEARTH := [[-12.6, 12.6, 0.0, 2.9, -5.6, 6.7], [-11.4, -3.9, 2.9, 16.2, -2.6, 6.7], [3.9, 11.4, 2.9, 16.2, -2.6, 6.7], [-3.9, 3.9, 13.0, 16.2, -2.6, 6.7],
	[-3.9, 3.9, 2.9, 13.0, 1.5, 6.7], [-12.2, 12.2, 16.2, 18.2, -4.2, 6.7], [-11.4, 11.4, 18.2, 20.3, -2.6, 6.7]]
const FLOORS := [
	["wood/oak_veneer_05_diff", {"kind": 0, "size": Vector2(2.7, 22.0), "metres": 13.0, "tint": Color(0.80, 0.70, 0.56), "rough": 0.38, "gap": 0.035, "vary": 0.12}],
	["wood/oak_veneer_05_diff", {"kind": 1, "size": Vector2(2.4, 9.6), "metres": 12.0, "tint": Color(0.62, 0.48, 0.37), "rough": 0.34, "vary": 0.16, "gap": 0.035}],
	["wood/oak_veneer_05_diff", {"kind": 1, "size": Vector2(2.6, 10.4), "metres": 12.0, "tint": Color(0.84, 0.72, 0.55), "rough": 0.36, "vary": 0.13, "gap": 0.035}],
	["wood/walnut_veneer_02_diff", {"kind": 0, "size": Vector2(3.0, 24.0), "metres": 14.0, "tint": Color(0.62, 0.52, 0.45), "rough": 0.34, "gap": 0.035, "vary": 0.14}],
	["wood/walnut_veneer_02_diff", {"kind": 1, "size": Vector2(2.6, 10.4), "metres": 14.0, "tint": Color(0.74, 0.62, 0.50), "rough": 0.38, "gap": 0.035, "vary": 0.14}],
]
const TILES := [
	["marble/marble_2", {"kind": 3, "size": Vector2(6.4, 6.4), "metres": 11.0, "tint": Color(0.95, 0.93, 0.88), "tint2": Color(0.20, 0.23, 0.26), "rough": 0.22, "gap": 0.12, "joint": Color(0.5, 0.48, 0.44), "shine": 0.55}],
	["marble/marble_2", {"kind": 3, "size": Vector2(5.6, 5.6), "metres": 11.0, "tint": Color(0.96, 0.94, 0.88), "tint2": Color(0.42, 0.58, 0.60), "rough": 0.24, "gap": 0.12, "joint": Color(0.55, 0.54, 0.5), "shine": 0.55}],
	["plaster/clay_floor_001_diff", {"kind": 2, "size": Vector2(6.0, 6.0), "metres": 14.0, "tint": Color(1.05, 0.62, 0.42), "rough": 0.5, "gap": 0.2, "vary": 0.14, "joint": Color(0.62, 0.55, 0.47)}],
	["marble/marble_01_diff", {"kind": 2, "size": Vector2(8.0, 8.0), "metres": 16.0, "tint": Color(0.95, 0.95, 0.95), "rough": 0.2, "gap": 0.14, "vary": 0.05, "joint": Color(0.6, 0.58, 0.54), "shine": 0.55}],
]

var g: Node3D
var h: House
var r: RandomNumberGenerator
var q: RandomNumberGenerator
var blind := false
var hard := 0.5
var types := {}  # kitchen living study bath hall -> room
var after := []  # done when the floor places are known
var start := Vector3.ZERO
var start_yaw := 0.0
var rails := Transform3D.IDENTITY  # where the toy train runs
var berth := 1.0  # the mouse waits at this side of the raft
var mood := {}
var mood_name := ""
var sun_way := Vector3.DOWN
var woods := []
var set_ := "blue"  # colour of the kitchen
var parts := {}  # what the boat needs: id -> {name, at, spot, look, where}
var hides := []  # {at, box (AABB), spot}
var treats := []  # {at, kind}
var foes := []  # {kind, at, path}
var drawers := []
var hob: Node3D
var toaster: Node3D
var harbour := Vector3.ZERO
var harbour_yaw := 0.0
var tub := Transform3D.IDENTITY  # the middle of the bath tub on the floor
var tub_body: Node3D
var shore := PackedVector2Array()  # the edge of the water in the tub
var vessels := []  # {at, id, tall, radius}
var floats := []
var trap: Node3D
var beside := {}  # floor places next to a way up: which way
var climbs := {}  # which places belong to which way up
var group := ""
var basket := Vector3.ZERO
var basket_yaw := 0.0
var nib := Vector3.ZERO
var carpet := {}  # {at, half}
var rounds := {}  # places of the vacuum cleaner
var water_top := 9.95


func _init(game: Node3D, house: House, luck: RandomNumberGenerator) -> void:
	g = game
	h = house
	r = luck
	q = h.q
	blind = h.blind
	hard = Yard.hard


func pick(a: Array) -> Variant:
	return a[r.randi() % a.size()]


# ---- plan ------------------------------------------------------------------------------------------------------------
func plan() -> void:
	mood_name = pick(["morning", "noon", "evening", "morning", "evening", "grey"])
	mood = MOODS[mood_name]
	h.tones.outside = mood.outside
	set_ = pick(["blue", "green", "oak", "white"])
	var hw := r.randf_range(10.5, 12.0)
	var deep := [r.randf_range(48, 53), r.randf_range(48, 53)]
	var long: float = deep[0] + deep[1] + 3.0
	var split := r.randf_range(-3, 3)
	var wide := [r.randf_range(58, 63), r.randf_range(58, 63), r.randf_range(58, 63), r.randf_range(58, 63)]
	var rects := {
		"A": Rect2(-hw - 3.0 - wide[0], 0, wide[0], deep[0]), "C": Rect2(-hw - 3.0 - wide[1], deep[0] + 3.0, wide[1], deep[1]),
		"B": Rect2(hw + 3.0, 0, wide[2], deep[0] + split), "D": Rect2(hw + 3.0, deep[0] + split + 3.0, wide[3], long - deep[0] - split - 3.0),
		"H": Rect2(-hw, 0, 2.0 * hw, long)}
	var names := ["kitchen", "living", "study", "bath"]
	for i in range(3, 0, -1):
		var j := r.randi() % (i + 1)
		var t = names[i]
		names[i] = names[j]
		names[j] = t
	var dark := {}
	# the sun: from one of four corners of the sky; three rooms get it through their windows, the fourth has a window in the ceiling
	var sx := float(pick([-1, 1]))
	var sz := float(pick([-1, 1]))
	var up := deg_to_rad(mood.up)
	var side := r.randf_range(0.62, 0.95)  # radians from the x axis
	sun_way = -Vector3(sx * cos(side) * cos(up), sin(up), sz * sin(side) * cos(up)).normalized()
	for i in 4:
		var slot: String = ["A", "B", "C", "D"][i]
		var o := h.room(slot, rects[slot], _look(names[i]))
		o.type = names[i]
		types[names[i]] = o
		o.hall = "E" if slot in ["A", "C"] else "W"
		o.back = "W" if slot in ["A", "C"] else "E"
		o.side = "N" if slot in ["A", "B"] else "S"  # outer wall
		o.share = "S" if slot in ["A", "B"] else "N"  # wall to the neighbour
		o.sunny = (sx < 0) == (o.back == "W") or (sz < 0) == (o.side == "N")
		if not o.sunny:
			dark = o
	types.hall = h.room("H", rects.H, _look("hall"))
	types.hall.type = "hall"
	if dark:
		var t := HIGH / tan(up)
		var c: Vector3 = dark.mid + Vector3(-sx * 10.0, 0, -sz * 8.0) + Vector3(-sun_way.x, 0, -sun_way.z).normalized() * minf(t, 46.0)
		var a: Rect2 = dark.rect.grow(-11.0)
		dark.skylight = Rect2(clampf(c.x, a.position.x, a.end.x) - 9.0, clampf(c.z, a.position.y, a.end.y) - 7.0, 18.0, 14.0)
	# doors to the hall and mouse holes between neighbours
	for slot in ["A", "B", "C", "D"]:
		var o: Dictionary = h.rooms[slot]
		var z: float = o.mid.z + pick([-9.0, 0.0, 9.0]) + r.randf_range(-1.5, 1.5)
		o.door = Vector3((o.rect.end.x + 1.5) if o.hall == "E" else (o.rect.position.x - 1.5), 0, z)
		_cut(o, o.hall, o.door, 15.5, 0.0, 40.0, "door")
		_cut(types.hall, "W" if o.hall == "E" else "E", o.door, 15.5, 0.0, 40.0, "door")
	for pair in [["A", "C"], ["B", "D"]]:
		var a: Dictionary = h.rooms[pair[0]]
		var b: Dictionary = h.rooms[pair[1]]
		var x: float = (-hw - 3.0 - r.randf_range(6.0, 9.0)) if pair[0] == "A" else (hw + 3.0 + r.randf_range(6.0, 9.0))
		var p := Vector3(x, 0, a.rect.end.y + 1.5)
		a.hole = p
		b.hole = p
		_cut(a, "S", p, 2.6, 0.0, 2.7, "hole")
		_cut(b, "N", p, 2.6, 0.0, 2.7, "hole")
	# windows
	for slot in ["A", "B", "C", "D"]:
		var o: Dictionary = h.rooms[slot]
		var w: Dictionary = o.walls[o.back]
		o.window = {"wall": o.back, "u": r.randf_range(-7, 7), "wide": r.randf_range(22, 27)}
		if o.type == "living":  # the giant sleeps in the corner by the outer wall, the scarf hangs on the other side
			o.giant_side = signf((w.f.affine_inverse() * o.walls[o.side].f.origin).x)
			if -o.giant_side * o.window.u > 6.0:
				o.window.u = -o.giant_side * 6.0
		h.cut(o, o.back, o.window.u, o.window.wide, 17.5, 40.0, "window")
	_cut(types.hall, "N", types.hall.mid + Vector3(5.4 - hw, 0, 0), 7.5, 20.0, 40.0, "window")  # beside the clock
	_cut(types.hall, "S", types.hall.mid, 12.0, 20.0, 40.0, "window")


func _cut(o: Dictionary, wall: String, p: Vector3, wide: float, y0: float, y1: float, what: String) -> void:
	h.cut(o, wall, (o.walls[wall].f.affine_inverse() * p).x, wide, y0, y1, what)


## +1 when the back corner of the room lies at the +x end of this wall's frame, -1 when at the other.
func to_back(o: Dictionary, wall: String) -> float:
	var back: Vector3 = o.walls[o.back].f.origin - o.mid
	return signf(o.walls[wall].f.basis.x.dot(back))


func _look(what: String) -> Dictionary:
	var white := h.paint(pick([Color(0.90, 0.88, 0.82), Color(0.86, 0.85, 0.80), Color(0.80, 0.83, 0.80)]))
	var o := {"skirt": white, "ceiling": h.paint(Color(0.88, 0.86, 0.81), 0.9), "dado": 0.0}
	var paper: Color
	match what:
		"kitchen":
			var t: Array = pick(TILES)
			o.floor = h.ground(t[0], t[1])
			paper = pick([Color(0.93, 0.86, 0.68), Color(0.78, 0.86, 0.80), Color(0.95, 0.88, 0.80)])
			o.wall = _paper(5, paper, paper.lightened(0.45), Vector2(6.4, 7.6))
			o.dado = 0.0
		"bath":
			var t: Array = pick(TILES)
			o.floor = h.ground(t[0], t[1])
			paper = pick([Color(0.62, 0.80, 0.82), Color(0.80, 0.88, 0.84), Color(0.72, 0.78, 0.90), Color(0.93, 0.82, 0.78)])
			o.wall = h.ground("marble/marble_2", {"kind": 2, "size": Vector2(4.2, 4.2), "metres": 9.0, "tint": paper, "rough": 0.16, "gap": 0.14, "vary": 0.06, "joint": Color(0.86, 0.86, 0.83), "shine": 0.6})
		"living":
			var t: Array = pick(FLOORS)
			o.floor = h.ground(t[0], t[1])
			paper = pick([Color(0.44, 0.55, 0.48), Color(0.72, 0.44, 0.36), Color(0.36, 0.46, 0.60), Color(0.82, 0.70, 0.50)])
			o.wall = _paper(6, paper, paper.lightened(0.28) if r.randf() < 0.6 else paper.lerp(Color(0.95, 0.85, 0.6), 0.5), Vector2(8.6, 10.4))
			o.dado = 15.0
		"study":
			var t: Array = pick(FLOORS)
			o.floor = h.ground(t[0], t[1])
			paper = pick([Color(0.56, 0.66, 0.78), Color(0.80, 0.74, 0.60), Color(0.60, 0.70, 0.56), Color(0.86, 0.66, 0.56)])
			o.wall = _paper(5, paper.lightened(0.1), paper.lightened(0.5), Vector2(9.0, 10.5))
		_:
			var t: Array = pick(FLOORS)
			o.floor = h.ground(t[0], t[1])
			paper = pick([Color(0.88, 0.80, 0.62), Color(0.66, 0.74, 0.72), Color(0.86, 0.72, 0.62)])
			o.wall = _paper(6, paper, paper.lightened(0.35), Vector2(7.4, 9.0))
			o.dado = 17.0
	o.paper = paper
	return o


func _paper(kind: int, a: Color, b: Color, size: Vector2) -> ShaderMaterial:
	return h.ground("fabric/rough_linen_diff", {"kind": kind, "metres": 5.0, "fine_metres": 13.0, "tint": a, "tint2": b, "size": size, "rough": 0.8, "bump": 0.22, "shine": 0.3})


# ---- light -----------------------------------------------------------------------------------------------------------
func light() -> void:
	if blind:
		return
	var env := Environment.new()
	var sky: Sky = Lib.sky(mood.sky)
	env.background_mode = Environment.BG_COLOR
	env.background_color = mood.outside * 0.8
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = mood.fill
	env.ambient_light_energy = mood.amount
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_AGX
	env.tonemap_white = 5.0
	env.tonemap_exposure = 1.12
	env.ssao_enabled = true
	env.ssao_radius = 3.2
	env.ssao_intensity = 2.6
	env.ssao_power = 1.4
	env.ssao_light_affect = 0.12
	env.ssil_enabled = true
	env.ssil_radius = 14.0
	env.ssil_intensity = 1.3
	env.glow_enabled = true
	env.glow_intensity = 0.3  # more of it washes the hero out where the sun shines back from a tile
	env.glow_bloom = 0.02
	env.glow_hdr_threshold = 1.6
	env.volumetric_fog_enabled = true
	env.volumetric_fog_density = 0.0035
	env.volumetric_fog_albedo = mood.fog
	env.volumetric_fog_length = 110.0
	env.volumetric_fog_anisotropy = 0.35
	env.volumetric_fog_ambient_inject = 0.0
	env.volumetric_fog_detail_spread = 1.5
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.12
	env.adjustment_contrast = 1.06
	var w := WorldEnvironment.new()
	w.environment = env
	g.add_child(w)
	var sun := DirectionalLight3D.new()
	sun.basis = Basis.looking_at(sun_way, Vector3.UP)
	sun.light_color = mood.sun
	sun.light_energy = mood.power
	sun.light_indirect_energy = 1.0
	sun.light_specular = 0.3
	sun.light_angular_distance = 0.5
	sun.shadow_enabled = true
	sun.shadow_bias = 0.06
	sun.shadow_normal_bias = 1.4
	sun.shadow_blur = 1.2
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS
	sun.directional_shadow_split_1 = 0.07
	sun.directional_shadow_split_2 = 0.2
	sun.directional_shadow_split_3 = 0.46
	sun.directional_shadow_max_distance = 150.0
	sun.directional_shadow_blend_splits = true
	sun.light_volumetric_fog_energy = 2.2
	g.add_child(sun)
	RenderingServer.directional_shadow_atlas_set_size(4096, true)
	RenderingServer.directional_soft_shadow_filter_set_quality(RenderingServer.SHADOW_QUALITY_SOFT_ULTRA)
	# light thrown back by the bright patches on floor and walls
	for t in types:
		var o: Dictionary = types[t]
		var big: float = maxf(o.rect.size.x, o.rect.size.y)
		if t == "hall":
			for k in [-0.3, 0.3]:
				_glow(o.mid + Vector3(0, 20, k * o.rect.size.y), 40.0, mood.sun.lerp(Color.WHITE, 0.4), 0.9)
			continue
		var at: Vector3 = o.mid + Vector3.UP * 14.0
		if o.has("window"):
			var f: Transform3D = o.walls[o.window.wall].f
			_glow(f * Vector3(o.window.u, 26.0, -7.0), 0.95 * big, mood.outside.lerp(Color.WHITE, 0.3), 1.3)
			at = f * Vector3(o.window.u, 7.0, -26.0)
		_glow(at, 0.8 * big, mood.sun.lerp(o.look.paper, 0.35), 0.9)


func _glow(at: Vector3, reach: float, c: Color, much: float, shadow := false) -> OmniLight3D:
	if blind:
		return null
	var l := OmniLight3D.new()
	l.position = at
	l.omni_range = reach
	l.omni_attenuation = 0.9
	l.light_color = c
	l.light_energy = much
	l.light_specular = 0.1
	l.light_volumetric_fog_energy = 0.0
	l.shadow_enabled = shadow
	g.add_child(l)
	return l


# ---- what stands where -----------------------------------------------------------------------------------------------
func furnish() -> void:
	for slot in ["A", "B", "C", "D", "H"]:
		h.raise_room(h.rooms[slot])
	_sills()
	_choose()
	bath(types.bath)
	kitchen(types.kitchen)
	living(types.living)
	study(types.study)
	hall(types.hall)
	for slot in ["A", "B", "C", "D"]:
		h.net(h.rooms[slot])
	for k in h.nets.keys():
		if h.nets[k].pos.distance_to(harbour) < 9.5:  # the raft has its own places around it
			h.nets.erase(k)
	_hall_net()
	for slot in ["A", "B", "C", "D"]:
		var o: Dictionary = h.rooms[slot]
		h.place(o.type + " door", o.door)
	for t in treats:  # nothing to eat in the wall or in the fireplace
		var was: Vector3 = t.at
		for n in 40:
			if h.free_at(t.at, 0.45, 0.25, 1.3):
				break
			t.at = was + Vector3(cos(n * 2.4), 0, sin(n * 2.4)) * 0.7 * sqrt(n + 1.0)
	h.join_all()
	h.round_about(harbour)
	h.posts.clear()
	_look_free()
	robot()
	var toy := Gadgets.Train.new()
	toy.game = g
	toy.fast = 4.2 + 1.8 * hard
	toy.way = r.randf() * Gadgets.Train.LONG
	toy.transform = rails
	g.add_child(toy)
	g.train = toy
	_trap_place()
	for pair in [["A", "C"], ["B", "D"]]:
		var a: Dictionary = h.rooms[pair[0]]
		var b: Dictionary = h.rooms[pair[1]]
		var p: Vector3 = a.hole
		hides.append({"at": p, "box": AABB(p + Vector3(-1.6, -0.5, -1.7), Vector3(3.2, 3.4, 3.4)), "spot": a.type + " hole"})
		after.append(func():
			h.foot(a.type + " hole", p + Vector3(0, 0, -2.6), 1.4)
			h.foot(b.type + " hole", p + Vector3(0, 0, 2.6), 1.4)
			Yard.road(a.type + " hole", b.type + " hole"))


## The first picture shall not begin inside a bucket: the hero is turned until nothing stands behind her. The raft stays in the picture.
func _look_free() -> void:
	for strict in [true, false]:
		for off: float in [0.0, 0.2, -0.2, 0.4, -0.4, 0.55, -0.55, 0.7, -0.7]:
			var back := start + Vector3(sin(start_yaw + off), 0, cos(start_yaw + off)) * 7.6
			var hidden := vessels.any(func(v):
				var c := Vector2(v.at.x, v.at.z)
				return Geometry2D.get_closest_point_to_segment(c, Vector2(start.x, start.z), Vector2(back.x, back.z)).distance_to(c) < v.radius + 0.9)
			if hidden or strict and not h.free_way(start, back, 0.5, 1.8, 3.9):
				continue
			start_yaw += off
			return


## Strips of wood under the doors and in the mouse holes, where two floors meet.
func _sills() -> void:
	var wood := h.stuff("wood/oak_veneer_05_diff", 7.0, Color(0.8, 0.66, 0.5))
	for slot in ["A", "B", "C", "D"]:
		h.slab(h.rooms[slot].door + Vector3.DOWN * 0.1, Vector3(3.1, 0.32, 15.6), wood, 0.05)
	for slot in ["A", "B"]:
		h.slab(h.rooms[slot].hole + Vector3.DOWN * 0.1, Vector3(2.7, 0.26, 3.1), wood, 0.04)


## The mousetrap lies in the kitchen, near a way but not on it.
func _trap_place() -> void:
	var o: Dictionary = types.kitchen
	var best := Vector3.INF
	var most := -1.0
	for i in 40:
		var a: Rect2 = o.rect.grow(-6.0)
		var p := Vector3(r.randf_range(a.position.x, a.end.x), 0, r.randf_range(a.position.y, a.end.y))
		if not h.free_at(p, 2.6, 0.3, 3.0) or p.distance_to(o.door) < 14.0:
			continue
		var gap := 9.0
		for k in h.nets:
			for n in h.nets[k].ways:
				if k < n:
					gap = minf(gap, Geometry3D.get_closest_point_to_segment(p, h.nets[k].pos, h.nets[n].pos).distance_to(p))
		if gap > most and gap < 7.0:
			most = gap
			best = p
	if best == Vector3.INF:
		best = o.mid + Vector3(3, 0, 0)
	trap.transform = Transform3D(Basis(Vector3.UP, r.randf() * TAU), best)


func _choose() -> void:
	var far := func() -> bool: return r.randf() < 0.1 + 0.85 * hard
	parts = {
		"candle": {"name": "the candle", "where": "shelf" if far.call() else "cake"},
		"rope": {"name": "the thread for the ropes", "where": "drawer"},
		"mast": {"name": "the pencil for a mast", "where": "desk" if far.call() else "coffee table"},
		"sail": {"name": "the picture card for a sail", "where": pick(["bookcase", "lap", "sill"] if far.call() else ["lap", "sill"])},
		"rudder": {"name": "the spoon for a rudder", "where": pick(["bath floor", "washbasin"]) if far.call() else pick(["bath board", "counter"])},
	}


func lay(id: String, at: Vector3, spot: String, turn := 0.0) -> void:
	parts[id].at = at
	parts[id].spot = spot
	parts[id].turn = turn


func _hall_net() -> void:
	var o: Dictionary = types.hall
	var n := 7
	for i in n + 1:
		for s in 2:
			var p := Vector3(o.mid.x + (s * 2 - 1) * (0.5 * o.rect.size.x - 5.6), 0, lerpf(o.rect.position.y + 7.0, o.rect.end.y - 7.0, float(i) / n))
			if h.free_at(p, 1.4, 0.3, 3.0) and h.open_above(p, 20.0):
				h.place("H%d%d" % [i, s], p)


func climb(name_: String, c: Dictionary, down := true, needed := true) -> void:
	if not needed:
		return
	climbs[name_] = [name_ + " foot", name_ + " top"]
	group = name_
	after.append(func():
		h.foot(name_ + " foot", c.foot)
		Yard.spot(name_ + " top", c.top, c.get("near", 1.7))
		rungs(name_, name_ + " foot", name_ + " top", (c.foot as Vector3).lerp(c.top, 0.52), _when(name_))  # a little behind the cloth: one pushes against it
		if down:
			drops(name_ + " top"))


## Places on the way up a cloth, every few metres, so that one knows how far one has come.
func rungs(name_: String, low: String, high: String, at_: Vector3, open: Callable) -> void:
	var y0: float = Yard.spots[low].pos.y
	var y1: float = Yard.spots[high].pos.y
	var n := int((y1 - y0) / 4.0)
	var last := low
	for i in range(1, n):
		var k := "%s, %d up" % [name_, i]
		Yard.spot(k, Vector3(at_.x, lerpf(y0, y1, float(i) / n), at_.z), 1.9)
		Yard.road(last, k, "climb", open if last == low else Callable())
		climbs[name_].append(k)
		last = k
	Yard.road(last, high, "climb", open if last == low else Callable())


## The way up is only thought about while one is up already or wants to go there: that keeps the search for a way short.
func _when(group: String) -> Callable:
	return func(): return g.lofty or g.heading == group


## From up here one can sail down to every floor place that is not too far.
func drops(from: String, most := 12) -> void:
	var p: Vector3 = Yard.spots[from].pos
	var far := minf(40.0, 2.9 * p.y + 8.0)  # as far as the leaf carries from here
	var some := []
	for k in h.nets:
		if h.nets[k].ways:
			var d: float = Vector2(h.nets[k].pos.x - p.x, h.nets[k].pos.z - p.z).length()
			if d > 5.0 and d < far:
				some.append([d, k])
	some.sort()
	var n := 0
	for x in some:
		var to: Vector3 = h.nets[x[1]].pos + Vector3.UP * 1.0
		var ray := PhysicsRayQueryParameters3D.create(p + Vector3.UP * 1.4, to, 1)
		var hit := g.get_world_3d().direct_space_state.intersect_ray(ray)
		var over := PhysicsRayQueryParameters3D.create(p + Vector3.UP * 1.4, Vector3(to.x, p.y + 1.4, to.z), 1)
		if hit and g.get_world_3d().direct_space_state.intersect_ray(over):
			continue
		var down := g.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(to.x, p.y + 1.4, to.z), to, 1))
		if down:  # a table stands over it
			continue
		Yard.road(from, x[1], "drop", Callable(), false)
		n += 1
		if n >= most:
			break


## From every high place one can jump and sail: not only from the top of the climb.
func more_drops() -> void:
	for c in climbs:
		var top: String = c + " top"
		if not Yard.spots.has(top):
			continue
		var down: Array = Yard.spots[top].roads.filter(func(e): return e.how == "drop")
		if Yard.spots.has(climbs[c][0]):  # or simply let go
			for k: String in climbs[c]:
				if (k == top or k.begins_with(c + ", ")) and Yard.spots.has(k):
					Yard.road(k, climbs[c][0], "drop", Callable(), false)
		for k: String in climbs[c]:
			if k.begins_with(c + ", ") and Yard.spots.has(k):
				var p: Vector3 = Yard.spots[k].pos
				for e in down:
					var to: Vector3 = Yard.spots[e.to].pos
					if Vector2(to.x - p.x, to.z - p.z).length() < 2.9 * p.y + 8.0:
						Yard.road(k, e.to, "drop", Callable(), false)
	for k in Yard.spots.keys():
		if Yard.spots[k].pos.y > (2.0 if "drawer" in k else 5.0) and not "water" in k and not Yard.spots[k].roads.any(func(e): return e.how == "drop"):
			drops(k)


## Whoever falls lands beside the furniture: a floor place there keeps the way true.
func below() -> void:
	var low := []
	for k in Yard.spots:
		if Yard.spots[k].pos.y < 1.0:
			low.append(Yard.spots[k].pos)
	for k in Yard.spots.keys():
		var p: Vector3 = Yard.spots[k].pos
		if p.y < 4.5 or "drawer" in k:
			continue
		var reach := (1.5 * p.y - 3.0) / 2.5
		var found := []
		for far in [3.0, 5.0, 7.0, 9.0, 11.0]:
			for i in 12:
				var c := Vector3(p.x + cos(i * TAU / 12.0) * far, 0, p.z + sin(i * TAU / 12.0) * far)
				if found.any(func(q_): return q_.distance_to(c) < 1.6 * reach) or not h.free_at(c, 0.9, 0.35, 2.4) or not h.open_above(c, maxf(p.y + 2.0, 13.0)) or not h.inside(c):
					continue
				found.append(c)
				if low.any(func(q_): return q_.distance_to(c) < 0.75 * reach):
					continue
				low.append(c)
				var by: String = "floor by " + k + (str(found.size()) if found.size() > 1 else "")
				h.foot(by, c, 2.2, 3)
				if Yard.spots[by].roads.is_empty():
					Yard.spots.erase(by)
					continue
				for c_ in climbs:
					if k in climbs[c_]:
						beside[by] = c_
						beside[by + " side"] = c_
						var first: String = climbs[c_][0]
						if Yard.spots.has(first) and Yard.spots[first].pos.distance_to(c) < 30.0 and h.free_way(c + Vector3.UP * 0.05, Yard.spots[first].pos + Vector3.UP * 0.05, 0.5, 0.35, 2.0):
							Yard.road(by, first)
			if found.size() >= 3:
				break


## A spot up there, reached from another one.
func up(name_: String, p: Vector3, from := "", how := "walk", radius := 1.5, open := Callable(), both := true) -> void:
	climbs[group].append(name_)
	after.append(func():
		Yard.spot(name_, p, radius)
		if from:
			Yard.road(from, name_, how, open, both))


func at(f: Transform3D, u: float, d: float, y := 0.0) -> Vector3:
	return f * Vector3(u, y, -d)


## How far the front of what stands at u along this wall comes into the room, at height y.
func front_of(f: Transform3D, u: float, y: float, else_: float) -> float:
	var most := -1.0
	for off in [-2.0, 0.0, 2.0]:
		var hit := g.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(at(f, u + off, 24.0, y), at(f, u + off, 0.4, y), 1))
		if hit:
			most = maxf(most, -(f.affine_inverse() * (hit.position as Vector3)).z)
	return most if most > 0.0 else else_


func yaw(f: Transform3D) -> float:
	return f.basis.get_euler().y


## An upturned shoe box with a gnawed door: a place no cat gets into.
func den(name_: String, p: Vector3, turn: float, c: Color) -> void:
	var b := Basis(Vector3.UP, turn)
	var m := h.stuff("fabric/rough_linen_diff", 2.4, c, false, 0.95)
	var t := Transform3D(b, p)
	h.slab(t * Vector3(0, 2.1, 3.0), Vector3(8.6, 4.2, 0.3), m, 0.05, b)
	for s in [-1.0, 1.0]:
		h.slab(t * Vector3(s * 4.15, 2.1, 0), Vector3(0.3, 4.2, 6.0), m, 0.05, b)
		h.slab(t * Vector3(s * 2.8, 2.1, -3.0), Vector3(3.0, 4.2, 0.3), m, 0.05, b)
	h.slab(t * Vector3(0, 3.45, -3.0), Vector3(2.7, 1.5, 0.3), m, 0.05, b)
	h.slab(t * Vector3(0, 4.35, 0), Vector3(9.0, 0.3, 6.6), m, 0.06, b)
	if not blind:
		h.slab(t * Vector3(0, 3.95, -3.35), Vector3(9.0, 0.9, 0.12), m, 0.04, b, false)
		h.slab(t * Vector3(0, 3.95, 3.35), Vector3(9.0, 0.9, 0.12), m, 0.04, b, false)
		var light := h.paint(c.lightened(0.6), 0.7)
		h.slab(t * Vector3(0, 4.52, 0), Vector3(5.6, 0.04, 3.4), light, 0.02, b, false)
		h.slab(t * Vector3(0.0, 4.55, 0.2), Vector3(4.6, 0.04, 2.0), h.print_(), 0.02, b, false)
		for s in [-1.0, 1.0]:
			h.slab(t * Vector3(s * 4.32, 1.9, 0.0), Vector3(0.05, 2.2, 4.4), light, 0.02, b, false)
			var k := Make.new()
			k.color = Color(0.86, 0.62, 0.34)
			for i in 3:
				var bt := Transform3D(Basis(Vector3.FORWARD, -s * PI / 2), Vector3(s * 4.34, 1.9, (i - 1) * 1.35))
				k.turned("clay", bt, [[0, 0], [0.6, 0], [0.6, 0.06], [0.5, 0.1], [0, 0.1]], 22)
			var kn := k.node()
			kn.transform = t
			g.add_child(kn)
	h.posts.append([p, 4.8])
	hides.append({"at": p, "box": (t * AABB(Vector3(-4.0, -0.5, -2.9), Vector3(8.0, 4.5, 5.8))).grow(-0.25), "spot": name_})
	treats.append({"at": t * Vector3(1.6, 0.1, 1.2), "kind": "crumb"})
	after.append(func():
		h.foot(name_, t * Vector3(0, 0.05, -4.0), 1.3)
		Yard.spot(name_ + ", inside", p + Vector3.UP * 0.05, 3.0)  # in its corners one is nearer to what lies behind the wall
		Yard.road(name_, name_ + ", inside"))


func den_by(name_: String, o: Dictionary, busy: String, deep: float, turn: float, c: Color) -> bool:
	var u := _far_from_door(o, busy, deep)
	if u != 0.0 and h.free_at(at(o.walls[o.hall].f, u, 6.0), 4.2, 0.4, 4.0) and h.free_at(at(o.walls[o.hall].f, u, 12.5), 2.0, 0.4, 3.0):
		den(name_, at(o.walls[o.hall].f, u, 6.0), yaw(o.walls[o.hall].f) + turn, c)
		return true
	return false


func scatter(o: Dictionary, n: int, what: Callable) -> void:  # loose things on the free floor
	for i in n:
		for t in 8:
			var a: Rect2 = o.rect.grow(-7.0)
			var p := Vector3(r.randf_range(a.position.x, a.end.x), 0, r.randf_range(a.position.y, a.end.y))
			if h.free_at(p, 1.4, 0.3, 3.0):
				what.call(p)
				break


func beads(p: Vector3) -> void:
	var c: Color = pick([Color(0.15, 0.45, 0.85), Color(0.85, 0.22, 0.16), Color(0.16, 0.62, 0.36), Color(0.92, 0.62, 0.14), Color(0.55, 0.28, 0.72)])
	h.marble(p, r.randf_range(0.36, 0.55), c, 5.0)


# ---- the bathroom: a sea in a tub, and the harbour ----------------------------------------------------------------------
func bath(o: Dictionary) -> void:
	var wall: String = pick([o.side, o.share])
	var f: Transform3D = o.walls[wall].f
	var b := to_back(o, wall)
	var long: float = o.walls[wall].long
	var u: float = b * (0.5 * long - 1.2 - 22.1)
	tub_body = h.put("bathtub/bath_674b6c07", at(f, u, 9.6), yaw(f) + b * PI / 2, "mesh")
	var ft := f * Transform3D(Basis.IDENTITY, Vector3(u, 0, -9.6))
	tub = ft
	# the tub stands on a low plinth between its claws
	var pale := h.stuff("wood/oak_veneer_05_diff", 9.0, Color(0.82, 0.72, 0.6))
	h.slab(ft * Vector3(-b * 1.5, 0.55, 0), Vector3(29.0, 1.1, 9.6), pale, 0.14, ft.basis)
	h.slab(ft * Vector3(-b * 1.5, 1.6, 0), Vector3(27.6, 1.1, 8.6), pale, 0.14, ft.basis)
	# the sea
	var z := Area3D.new()
	z.collision_layer = 16
	z.collision_mask = 0
	z.add_to_group("zone")
	z.set_meta("kind", "water")
	z.set_meta("top", water_top)
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(28.0, water_top - 2.0, 15.6)
	c.position.y = 0.5 * (water_top + 2.0)
	z.add_child(c)
	var c2 := CollisionShape3D.new()
	c2.shape = BoxShape3D.new()
	c2.shape.size = Vector3(40.0, water_top - 2.0, 10.0)
	c2.position.y = c.position.y
	z.add_child(c2)
	z.transform = ft
	g.add_child(z)
	if not blind:
		var m := MeshInstance3D.new()
		m.mesh = _pool(ft * Vector3(0, water_top, 0), ft.basis)
		var w := ShaderMaterial.new()
		w.shader = WATER
		m.material_override = w
		m.transform = ft * Transform3D(Basis.IDENTITY, Vector3(0, water_top, 0))
		m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		g.add_child(m)
		dim(m.mesh, m.transform.translated(Vector3.DOWN * 0.12))
	var k: float = -b * r.randf_range(6.0, 13.0)
	var t := h.cloth(ft, k, 9.35, 10.55, 0.8, 6.4, h.stuff("fluffy_fabric/curly_teddy_natural_diff", 4.0, pick([Color(0.95, 0.55, 0.45), Color(0.55, 0.75, 0.95), Color(0.98, 0.85, 0.5)])), 3.0, 1.9)
	t.top = ft * Vector3(k, 10.62, -7.9)
	var fold := CollisionShape3D.new()  # folded over the rim: a thick soft step
	fold.shape = BoxShape3D.new()
	fold.shape.size = Vector3(6.4, 0.3, 2.7)
	fold.position = Vector3(0, 10.45, 1.36)
	(t.body as Node).add_child(fold)
	var back := ft * Transform3D(Basis(Vector3.UP, PI), Vector3.ZERO)  # it hangs into the water too: the way out
	h.cloth(back, -k, -6.6, 10.6, 7.4, 6.4, (t.body as Node).get_meta("stuff"), 3.0, 1.2)
	var needed: bool = parts.rudder.where in ["bath board", "bath floor"]
	climb("bath towel", t, true, needed)
	# a board over the tub, and things that swim
	var bu: float = k + b * 9.0
	h.slab(ft * Vector3(bu, 10.95, 0), Vector3(5.2, 0.55, 20.4), h.stuff("wood/oak_veneer_05_diff", 9.0), 0.16, ft.basis)
	if needed:
		up("bath board", ft * Vector3(bu, 11.25, -6.0), "bath towel top", "walk", 2.0)
		up("bath board middle", ft * Vector3(bu, 11.25, -0.5), "bath board", "walk", 1.6)
		up("bath board far", ft * Vector3(bu, 11.25, 5.4), "bath board middle", "walk", 2.0)
		# the water itself: a row of places, and where one can pull oneself out
		var row := [-12.0, -7.0, -2.0, 3.0, 8.0]
		for i in 5:
			var wu: float = b * row[i]
			up("water %d" % i, ft * Vector3(wu, water_top - 1.35, -3.6), "" if i == 0 else "water %d" % (i - 1), "swim", 4.0)
			if absf(wu - bu) > 3.6 and absf(wu - bu) < 9.0:
				after.append(func(): Yard.road("water %d" % i, "bath board middle", "climb"))
			if absf(wu - k) < 2.6:
				after.append(func(): Yard.road("water %d" % i, "bath towel top", "climb"))
	h.put("food_and_utensils/candle_10", ft * Vector3(bu + 1.4, 11.22, 2.0), 0.4, "cyl", 1.3)
	h.loose("food_and_utensils/bar_soap_1", ft * Vector3(bu - 0.6, 11.3, 0.2), 0.5, 6.0, "box", 1.2)
	var far_u: float = b * 10.6
	for i in 3:
		var s := Gadgets.Floater.new()
		s.game = g
		var at_u: float = [bu + b * 6.2, far_u, bu - b * 7.0][i]
		var sp := h.entry("food_and_utensils/sponge_%d" % (r.randi() % 3))
		var n: Node3D = Lib.make(sp, sp.size[1] * S * 1.7)
		var box := AABB(-0.5 * Vector3(sp.size[0], 0, sp.size[2]) * S * 1.7, Vector3(sp.size[0], sp.size[1], sp.size[2]) * S * 1.7)
		n.position.y = -0.55 * box.size.y
		s.add_child(n)
		var cs := CollisionShape3D.new()
		cs.shape = BoxShape3D.new()
		cs.shape.size = box.size
		cs.position.y = -0.05 * box.size.y
		s.add_child(cs)
		s.high = 0.45 * box.size.y
		s.half = 0.5 * Vector2(box.size.x, box.size.z)
		s.rest = ft * Vector3(at_u, water_top, r.randf_range(-2.5, 2.5))
		s.rotation.y = yaw(ft) + r.randf_range(-0.5, 0.5)
		s.round_ = Vector2(1.6, 1.0) * (0.4 + hard)
		s.shift = r.randf() * TAU
		s.slow = 0.05 + 0.05 * hard
		s.position = s.rest
		s.collision_layer = 1
		s.collision_mask = 0
		g.add_child(s)
		floats.append(s)
	var duck := Gadgets.Floater.new()
	duck.game = g
	duck.rest = ft * Vector3(-b * 13.0, water_top - 0.7, 1.0)
	duck.round_ = Vector2(1.0, 0.7)
	duck.half = Vector2(-9, -9)
	duck.slow = 0.06
	duck.collision_layer = 1
	duck.rotation.y = yaw(ft) + r.randf() * TAU
	var de := h.entry("leisure/rubber_duck_toy")
	h._plain(duck, de, "box", 6.0 / (de.size[1] * S))
	duck.position = duck.rest
	g.add_child(duck)
	floats.append(duck)
	if parts.rudder.where == "bath floor":
		up("deep sea", ft * Vector3(far_u - b * 1.6, water_top - 1.35, -1.5), "water 4", "swim", 2.6)
	match parts.rudder.where:
		"bath board":
			lay("rudder", ft * Vector3(bu, 11.25, 6.6), "bath board far", yaw(ft) + 0.4)
		"bath floor":
			var p := ft * Vector3(far_u - b * 1.6, 9.0, -1.5)
			var hit := g.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(p, p + Vector3.DOWN * 9.0, 1))
			p.y = hit.position.y + 0.1 if hit else 3.0
			lay("rudder", p, "bath floor", yaw(ft) + 0.7)
			up("bath floor", p, "deep sea", "swim", 1.8)
	# the harbour: a bath mat, the raft, a mouse
	harbour = at(f, u - b * r.randf_range(4.0, 9.0), 33.0 + r.randf_range(-1.5, 1.5))
	harbour_yaw = yaw(f) + PI + r.randf_range(-0.3, 0.3)
	_mat(harbour, Vector2(12.0, 8.0), pick([Color(0.90, 0.88, 0.80), Color(0.55, 0.72, 0.82), Color(0.88, 0.62, 0.58)]))
	# one starts looking across the raft, on the side where the eye behind one keeps clear of the towel
	var hb := Basis(Vector3.UP, harbour_yaw)
	berth = 1.0 if (f.affine_inverse() * (harbour + hb * Vector3(-7.3, 0, -10.1))).z < (f.affine_inverse() * (harbour + hb * Vector3(7.3, 0, -10.1))).z else -1.0
	start = harbour + hb * Vector3(-3.4 * berth, 0.25, -5.6)
	start_yaw = harbour_yaw + atan2(-4.2 * berth, -4.8)
	nib = harbour + hb * Vector3(3.6 * berth, 0.2, -3.4)
	# the other wall
	var wall2: String = o.share if wall == o.side else o.side
	var f2: Transform3D = o.walls[wall2].f
	var b2 := to_back(o, wall2)
	var long2: float = o.walls[wall2].long
	var us: float = b2 * (0.5 * long2 - 10.6)
	h.put("sink/sink_2f1f4a88", at(f2, us, 7.5), yaw(f2) + PI, "mesh", 0.8)
	basin(o, f2, us, b2)
	h.put("toilet/toilet_24d1b493", at(f2, us - b2 * 20.0, 6.6), yaw(f2), [[-3.6, 3.6, 7.4, 15.3, 2.1, 6.2], [-2.9, 2.9, 5.2, 7.6, -5.0, 6.2], [-1.3, 1.3, 0.0, 5.2, -3.4, 1.8]])
	h.put("kitchen_objects/basket036", at(f2, us - b2 * 33.0, 4.6), yaw(f2) + 0.1, "box", 1.4) if wall2 != o.share else null
	# three full vessels
	var some := [["containers_storage/wooden_bucket_01", 8.4], ["bucket/bucket_lp_2005d15d", 7.6], ["decor_art/antique_ceramic_vase_01", 9.6], ["bucket/metal_bucket_ca65bbda", 7.4]]
	if r.randf() < 0.5:
		some.reverse()
	var to_door: Vector3 = o.door
	for n in 60:
		if vessels.size() == 3:
			break
		var a: Rect2 = o.rect.grow(-8.0)
		var p := Vector3(r.randf_range(a.position.x, a.end.x), 0, r.randf_range(a.position.y, a.end.y))
		var loose_ := 0.0 if n < 40 else 3.0
		var lane := Geometry3D.get_closest_point_to_segment(p, harbour, to_door).distance_to(p)
		if p.distance_to(harbour) < 15.0 - loose_ or lane < 9.0 - loose_ or vessels.any(func(v): return v.at.distance_to(p) < 13.0 - loose_) or not h.free_at(p, 5.6 - 0.5 * loose_, 0.3, 6.0) or not h.free_at(p, 4.3, 5.0, 10.2):
			continue
		_vessel(p, some)
	for loose_ in [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]:  # a crowded bathroom: look at every spot of the floor, and be less and less particular
		while vessels.size() < 3:
			var a: Rect2 = o.rect.grow(-5.0)
			var best := Vector3.INF
			var most := 0.0
			for i in int(a.size.x / 1.5) + 1:
				for j in int(a.size.y / 1.5) + 1:
					var p := Vector3(a.position.x + 1.5 * i, 0, a.position.y + 1.5 * j)
					var spare := minf(p.distance_to(harbour) - 15.0 + loose_, Geometry3D.get_closest_point_to_segment(p, harbour, to_door).distance_to(p) - 9.0 + loose_)
					for v in vessels:
						spare = minf(spare, v.at.distance_to(p) - 13.0 + 0.6 * loose_)
					if spare > most and h.free_at(p, 5.8 - 0.3 * loose_, 0.3, 6.0) and h.free_at(p, 4.3, 5.0, 10.2):
						most = spare
						best = p
			if best == Vector3.INF:
				break
			_vessel(best, some)
	h.put("decor_art/ornate_mirror_01", at(f2, us, 0.3, 21.0), yaw(f2), "", 1.2)
	h.block(f, u - 20.0, u + 20.0, 9.6, 9.8)
	h.block(f2, us - 6.0, us + 6.0, 7.5, 7.6)
	h.block(f2, us - b2 * 20.0, us - b2 * 20.0, 6.6, 6.0)
	den_by("box in the bathroom", o, "", 0.0, 0.15, Color(0.85, 0.72, 0.58))


## The surface of the water in the tub: as wide as its walls let it be.
## Under water the sun comes only in thin nets of light.
func dim(mesh: Mesh, where: Transform3D) -> MeshInstance3D:
	var m := MeshInstance3D.new()
	m.mesh = mesh
	var s := ShaderMaterial.new()
	s.shader = load("res://play/cat_and_giant/caustic.gdshader")
	m.material_override = s
	m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY
	m.transform = where
	g.add_child(m)
	return m


func _pool(p: Vector3, b: Basis) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var n := 72
	var rows := 9
	var space := g.get_world_3d().direct_space_state
	for i in n:
		var a := i * TAU / n
		var way := (b * Vector3(cos(a) * 1.0, 0, sin(a) * 0.45)).normalized()
		var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(p, p + way * 30.0, 1))
		var far: float = p.distance_to(hit.position) + 0.12 if hit else 8.0
		var edge := b.inverse() * way * far
		shore.append(Vector2(edge.x, edge.z))
		for k in rows:
			st.set_normal(Vector3.UP)
			st.add_vertex(b.inverse() * way * far * k / (rows - 1.0))
	for i in n:
		var i2 := (i + 1) % n
		for k in rows - 1:
			for j in [i * rows + k, i2 * rows + k + 1, i * rows + k + 1, i * rows + k, i2 * rows + k, i2 * rows + k + 1]:
				st.add_index(j)
	return st.commit()


## A place along the wall to the hall that keeps clear of the door.
func _far_from_door(o: Dictionary, busy := "", deep := 0.0) -> float:  # where along the hall wall a box fits; 0: nowhere
	var w: Dictionary = o.walls[o.hall]
	var ud: float = (w.f.affine_inverse() * o.door).x
	var best := 0.0
	var most := 0.0
	for wall in [o.side, o.share]:
		var dir := signf((w.f.affine_inverse() * o.walls[wall].f.origin).x)
		var off := 6.5
		if wall == o.share:
			off = 11.5  # the mouse hole wants room
		if wall == busy:
			off = maxf(off, deep + 5.6)
		var u: float = dir * (0.5 * w.long - off)
		var gap := absf(u - ud) - 7.75 - 4.7
		if gap > most:
			most = gap
			best = u
	return best


func basin(o: Dictionary, f: Transform3D, u: float, b: float) -> void:
	var rim := 11.14  # measured: the rim, and the bottom of the bowl 2.7 lower
	var low := 8.42
	o.basin_top = rim
	var drip := Gadgets.Drip.new()
	drip.game = g
	drip.from = at(f, u, 7.5 - 2.6, 13.4)
	drip.to = at(f, u, 7.5 - 2.6, low)
	drip.every = 2.6 - 0.7 * hard
	g.add_child(drip)
	h.put("food_and_utensils/soap_dispenser_3", at(f, u + 4.8, 1.8, rim), yaw(f) + 0.3, "cyl", 1.25)
	h.put("toothbrush_holder/circo_fish_toothbrush_holder_14995988", at(f, u - 5.4, 1.8, rim), yaw(f) + PI - 0.2, "box", 0.85)
	if parts.rudder.where == "washbasin":
		var tu := u - b * 5.2
		var t := h.cloth(f, tu, 14.95, rim, 1.0, 5.0, h.stuff("fluffy_fabric/curly_teddy_natural_diff", 4.0, Color(0.9, 0.9, 0.86)), 3.0, 1.2)
		t.top = at(f, tu, 14.6, rim)
		t.near = 1.0  # who still hangs inside the bowl is not up yet
		climb("washbasin towel", t, false)
		lay("rudder", at(f, u + b * 2.4, 7.6, low), "washbasin", yaw(f) + 1.2)
		var step := at(f, tu + b * 1.9, 12.3, low)
		h.put("food_and_utensils/sponge_0", step, yaw(f) + PI / 2, "box", 1.35)
		h.loose("food_and_utensils/bar_soap_3", at(f, u + b * 5.6, 9.0, low + 0.05), yaw(f) + 0.9, 6.0, "box", 1.15)
		up("washbasin sponge", step + Vector3.UP * 1.24, "washbasin towel top", "jump", 1.4)
		up("washbasin", at(f, u + b * 0.4, 9.4, low), "washbasin sponge", "jump", 1.8)
		up("washbasin corner", at(f, tu - b * 0.3, 13.2, low + 0.2), "washbasin sponge", "jump", 1.7)  # who falls back from the rim lands here
		after.append(func(): drops("washbasin towel top"))


func _vessel(p: Vector3, some: Array) -> void:
	var e: Dictionary = h.entry(some[vessels.size()][0])
	var tall: float = some[vessels.size()][1]
	vessels.append({"at": p, "id": e.id, "tall": tall, "radius": 0.25 * (e.size[0] + e.size[2]) / e.size[1] * tall})
	h.posts.append([p, vessels[-1].radius + 0.4])


func _mat(p: Vector3, half: Vector2, c: Color) -> void:
	h.slab(p + Vector3.UP * 0.1, Vector3(2.0 * half.x, 0.2, 2.0 * half.y), h.paint(c.lerp(Color(0.5, 0.5, 0.5), 0.2).darkened(0.35), 1.0), 0.08, Basis(Vector3.UP, harbour_yaw))
	tufts(p + Vector3.UP * 0.12, half, 0.23, 0.36, {"col_a": c, "col_b": c.lightened(0.35), "col_c": c.darkened(0.25), "plain": true, "reach": 0.75}, harbour_yaw)


## Threads of a carpet, thousands of them.
func tufts(p: Vector3, half: Vector2, step: float, high: float, how: Dictionary, turn := 0.0) -> ShaderMaterial:
	if blind:
		return null
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var wide := step * 0.17
	for k in 7:
		var a := k * 2.4 + 0.3
		var o := Vector3(cos(a), 0, sin(a)) * step * (0.12 + 0.055 * k)
		var lean := Vector3(cos(a + 0.7), 0, sin(a + 0.7)) * high * 0.10
		var side := Vector3(-sin(a), 0, cos(a)) * wide
		var rows := [[0.0, 1.0], [0.45, 1.0], [0.85, 0.85], [1.0, 0.35]]
		for i in 3:
			var y0: float = rows[i][0]
			var y1: float = rows[i + 1][0]
			var w0: float = rows[i][1]
			var w1: float = rows[i + 1][1]
			var a0 := o + lean * y0 * y0 + Vector3.UP * high * y0
			var a1 := o + lean * y1 * y1 + Vector3.UP * high * y1
			var quad := [[a0 - side * w0, y0], [a0 + side * w0, y0], [a1 + side * w1, y1], [a0 - side * w0, y0], [a1 + side * w1, y1], [a1 - side * w1, y1]]
			for v in quad:
				st.set_normal(Vector3(cos(a), 0.3, sin(a)).normalized())
				st.set_uv(Vector2(0, v[1]))
				st.add_vertex(v[0])
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = st.commit()
	var nx := int(2.0 * half.x / step)
	var nz := int(2.0 * half.y / step)
	mm.instance_count = nx * nz
	var b := Basis(Vector3.UP, turn)
	for i in nx:
		for j in nz:
			var l := Vector3((i + 0.5 + q.randf_range(-0.3, 0.3)) * step - half.x, 0, (j + 0.5 + q.randf_range(-0.3, 0.3)) * step - half.y)
			mm.set_instance_transform(i * nz + j, Transform3D(Basis(Vector3.UP, q.randf() * TAU).scaled(Vector3.ONE * q.randf_range(0.85, 1.12)), p + b * l))
	var n := MultiMeshInstance3D.new()
	n.multimesh = mm
	n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var m := ShaderMaterial.new()
	m.shader = PILE
	m.set_shader_parameter("mid", Vector2(p.x, p.z))
	m.set_shader_parameter("half_size", half)
	for k in how:
		m.set_shader_parameter(k, how[k])
	n.material_override = m
	g.add_child(n)
	(g.piles as Array).append(m)
	return m


# ---- the kitchen -----------------------------------------------------------------------------------------------------
func kitchen(o: Dictionary) -> void:
	var wall: String = pick([o.side, o.share])
	var f: Transform3D = o.walls[wall].f
	var b := to_back(o, wall)
	var end: float = b * (0.5 * o.walls[wall].long - 1.0)
	var u := end
	var units := ["drawers", "hob", "door"] if r.randf() < 0.5 else ["door", "hob", "drawers"]
	var kit := "kitchen_fixtures/%s_base_" % set_
	var at_ := {}
	for n in units:
		var wide := 24.0 if n == "hob" else 12.0
		u -= b * 0.5 * wide
		h.put(kit + ("double" if n == "hob" else n), at(f, u, 5.8), yaw(f), "box")
		at_[n] = u
		u -= b * 0.5 * wide
	var from := minf(end, u)
	var to := maxf(end, u)
	var tiles: Color = pick([Color(0.95, 0.93, 0.86), Color(0.55, 0.70, 0.72), Color(0.90, 0.78, 0.62)])
	if not blind:
		h.slab(at(f, 0.5 * (from + to), 0.3, 23.4), Vector3(to - from, 10.6, 0.5), h.ground("marble/marble_2", {"kind": 2, "size": Vector2(3.0, 3.0), "metres": 7.0, "tint": tiles, "rough": 0.15, "gap": 0.12, "vary": 0.1, "joint": Color(0.8, 0.78, 0.74), "shine": 0.6}), 0.05, f.basis, false)
	var top := 18.0
	var ends := {"hall": at_[units[2]], "back": at_[units[0]]}
	var tu: float = ends.hall + r.randf_range(-2, 2)
	var t := h.cloth(f, tu, front_of(f, tu, 9.0, 12.3) + 0.06, top, 0.8, 5.4, h.stuff(pick(["fabric/fabric_pattern_07_col_1", "fabric/gingham_check_diff"]), 5.4), 3.0, 3.6)
	t.top = at(f, (f.affine_inverse() * (t.top as Vector3)).x, 10.6, top)
	climb("kitchen towel", t)
	# the hob
	hob = Gadgets.Hob.new()
	hob.game = g
	hob.transform = f * Transform3D(Basis.IDENTITY, Vector3(at_.hob, top, -6.2))
	h.slab(at(f, at_.hob, 6.2, top + 0.14), Vector3(17.6, 0.28, 9.8), h.paint(Color(0.05, 0.05, 0.06), 0.3), 0.1, f.basis)
	g.add_child(hob)
	var s := -b
	hob.plate(Vector3(s * 4.3, 0.28, -2.1), 2.0)  # the one with the knob: in front, toward the hall
	hob.plate(Vector3(-s * 4.3, 0.28, 2.3), 2.1, [4.0, 3.2, r.randf() * 7.0])
	hob.plate(Vector3(s * 4.3, 0.28, 2.5), 1.7, [3.4, 3.6, r.randf() * 7.0])
	if hard > 0.45:
		hob.plate(Vector3(-s * 4.3, 0.28, -2.2), 1.7, [3.2, 3.4, r.randf() * 7.0])
	else:
		hob.plate(Vector3(-s * 4.3, 0.28, -2.2), 1.7, [0.0, 9.0, 0.0])
	var knob := Gadgets.Usable.new()
	knob.position = Vector3(s * 9.9, 0.0, -3.6)
	knob.reach = 2.3
	hob.add_child(knob)
	knob.happened.connect(hob.turn)
	hob.knob = knob
	knob.at = hob.to_global(Vector3(s * 9.9, 0.05, -2.2))
	if not blind:
		var k := Make.new()
		k.color = Color(0.92, 0.9, 0.85)
		k.turned("shiny", Vector3.ZERO, [[0, 0], [0.95, 0], [0.95, 0.35], [0.8, 0.5], [0.72, 1.0], [0.6, 1.12], [0, 1.15]], 30)
		k.color = Color(0.85, 0.15, 0.1)
		k.box("paint", Vector3(0, 1.17, -0.38), Vector3(0.14, 0.06, 0.6), 0.02)
		knob.add_child(k.node())
	g.knob_at = knob.at
	up("knob", knob.at, "kitchen towel top", "walk", 1.6)
	up("hot plate", hob.to_global(Vector3(s * 4.3, 0.3, -2.1 - 3.0)), "knob", "walk", 1.4)
	g.plate_at = hob.to_global(hob.plates[0].at)
	# on the counter
	if parts.rudder.where == "counter" or parts.candle.where == "shelf":
		up("past the toaster", at(f, ends.back + s * 3.5, 11.0, top), "hot plate" if parts.candle.where != "shelf" else "", "walk", 1.3)
		up("counter far", at(f, ends.back - s * 2.6, 10.0, top), "past the toaster", "walk", 2.0)
	var pots := ["food_kitchen/pot_enamel_01", "kitchen_objects/saucepan004"]
	h.put(pick(pots), at(f, at_.hob - s * 4.3, 3.9, top + 0.5), yaw(f) + 0.4, "cyl", 0.95)
	h.put("electronics_appliances/vintage_electric_kettle", at(f, ends.hall - s * -3.6, 3.4, top), yaw(f) + 0.7, "cyl", 0.9)
	h.put("food_kitchen/wooden_cutting_board", at(f, ends.back - s * 2.2, 4.4, top), yaw(f) + 0.12, "box", 0.62)
	h.put("food_and_utensils/bread_11", at(f, ends.back - s * 2.0, 4.2, top + 0.5), yaw(f) + 0.9, "box", 1.0)
	h.put("kitchen_objects/utensilset003", at(f, ends.hall - s * 1.6, 2.6, top), 0.3, "cyl", 0.9)
	h.put("kitchen_objects/cinnamon008", at(f, at_.hob + s * 10.6, 1.9, top), 0.3, "cyl", 1.0)
	h.put("food_and_utensils/spray_1", at(f, at_.hob + s * 9.0, 1.7, top), 0.3, "", 1.2)
	# a shelf over the counter
	var sy := top + 9.6
	var su: float = ends.back + s * 5.0
	h.slab(at(f, su, 3.2, sy - 0.3), Vector3(22.0, 0.6, 5.6), h.stuff("wood/oak_veneer_05_diff", 9.0, Color(0.95, 0.85, 0.7)), 0.1, f.basis)
	if not blind:
		for x in [-8.0, 8.0]:  # brackets of bent iron
			var iron := Make.new()
			iron.color = Color(0.30, 0.28, 0.27)
			iron.box("metal", Vector3(0, -0.12, -2.7), Vector3(0.5, 0.2, 4.6), 0.05)
			iron.box("metal", Vector3(0, -2.0, -0.45), Vector3(0.5, 3.8, 0.2), 0.05)
			iron.tube("metal", Vector3(0, -3.3, -0.5), Vector3(0, -0.25, -4.1), 0.13, 10)
			var bracket := iron.node()
			bracket.transform = Transform3D(f.basis, at(f, su + x, 0.2, sy - 0.6))
			g.add_child(bracket)
	h.put("kitchen_objects/jar006", at(f, su - 8.2, 2.6, sy), 0.0, "cyl", 0.9)
	h.put("kitchen_objects/jar008", at(f, su - 5.4, 2.4, sy), 0.5, "cyl", 0.9)
	h.put("food_and_utensils/teapot_10", at(f, su + 8.0, 2.6, sy), yaw(f) + 0.4, "cyl", 1.5)
	# the toaster throws one up there
	toaster = Gadgets.Toaster.new()
	toaster.game = g
	var te := h.entry("kitchen_fixtures/toaster012")
	if te.is_empty():
		te = Lib._one("toaster")
	var high := 4.0
	toaster.transform = f * Transform3D(Basis.IDENTITY, Vector3(su - s * 1.5, top, -8.0))
	var ts: Vector3 = Vector3(te.size[2], te.size[1], te.size[0]) * high / te.size[1]
	var inner := StaticBody3D.new()
	inner.collision_layer = 1
	inner.collision_mask = 0
	inner.rotation.y = PI / 2
	h._plain(inner, te, "box", high / (te.size[1] * S))
	toaster.add_child(inner)
	toaster.top = high
	toaster.size = Vector2(0.5 * ts.x, 0.5 * ts.z)
	toaster.fly = Vector3(0, 23.2, 2.7)
	g.add_child(toaster)
	var lever := Gadgets.Usable.new()
	lever.reach = 2.6
	lever.position = Vector3(s * (0.5 * ts.x + 0.4), high * 0.75, 0)
	lever.happened.connect(toaster.push)
	toaster.add_child(lever)
	toaster.lever = lever
	lever.at = toaster.to_global(Vector3(s * (0.5 * ts.x - 0.4), high, 0))
	if not blind:
		var k := Make.new()
		k.color = Color(0.15, 0.15, 0.16)
		k.box("paint", Vector3.ZERO, Vector3(0.9, 0.5, 0.9), 0.12)
		var a := k.node()
		lever.add_child(a)
		toaster.arm = a
		for x in [-0.55, 0.55]:
			var sl := h.put("kitchen_objects/sandwichbread003", Vector3.ZERO, 0.0, "", 1.0)
			if sl:
				g.remove_child(sl)
				sl.rotation = Vector3(PI / 2, 0, 0)
				sl.position = Vector3(0, high - 0.9, x * ts.x * 0.4)
				inner.add_child(sl)
				toaster.slices.append(sl)
	var step_ := at(f, su + s * (-1.5 + 0.5 * ts.x + 1.7), 8.0, top)
	for i in 2:  # two cook books as a step
		var bb_ := f.basis * Basis(Vector3.UP, 0.16 - 0.3 * i)
		h.slab(step_ + Vector3.UP * (0.46 + 0.9 * i), Vector3(2.9 - 0.4 * i, 0.9, 4.2 - 0.5 * i), h.stuff("leather/leather_red_02_coll1", 5.0, [Color(0.4, 0.6, 0.5), Color(0.8, 0.6, 0.3)][i]), 0.08, bb_)
		if not blind:
			h.slab(step_ + bb_ * Vector3(0.06, 0, 0) + Vector3.UP * (0.46 + 0.9 * i), Vector3(2.9 - 0.4 * i, 0.62, 4.26 - 0.5 * i), h.paint(Color(0.93, 0.88, 0.76), 0.95), 0.02, bb_, false)
	var toast: bool = parts.candle.where == "shelf"
	if toast:
		up("toaster foot", at(f, su + s * (-1.5 + 0.5 * ts.x + 3.6), 10.9, top), "hot plate", "walk", 1.8)
		up("toaster top", toaster.to_global(Vector3(0, high, 0)), "toaster foot", "climb", 1.6)
		var shelf_at := at(f, su + s * 0.5, 4.0, sy)
		up("kitchen shelf", shelf_at, "toaster top", "jump", 2.0, Callable(), false)
		after.append(func():
			Yard.road("kitchen shelf", "counter far", "drop", Callable(), false)
			Yard.road("toaster foot", "past the toaster"))
	# the table
	var ft := f * Transform3D(Basis.IDENTITY, Vector3(r.randf_range(-3, 3) - b * 2.0, 0, -33.0 - r.randf_range(0, 2)))
	h.put("table/table_132b635a", ft.origin, yaw(ft), "mesh")
	var y := 15.22
	var c := h.cloth(ft * Transform3D(Basis(Vector3.UP, b * PI / 2), Vector3(-b * 15.2, 0, 0)), 0.0, 0.1, y - 0.02, 1.2, 7.0, h.stuff("fabric/rough_linen_diff", 5.4, pick([Color(1.1, 0.95, 0.75), Color(0.9, 1.0, 0.9), Color(1.1, 0.8, 0.75)])), 4.0, 8.0)
	climb("table cloth", c, true, parts.candle.where == "cake")
	h.put("furniture/painted_wooden_chair_01", ft * Vector3(5.0, 0, 10.8), yaw(ft) + 0.12, "mesh")
	h.put("furniture/painted_wooden_chair_01", ft * Vector3(-6.0, 0, -14.0), yaw(ft) + PI - 0.2, "mesh")
	if parts.candle.where == "cake":
		up("table middle", ft * Vector3(b * -2.8, y, 1.2), "table cloth top", "walk", 2.0)
	h.put("food_kitchen/strawberry_chocolate_cake", ft * Vector3(b * 5.5, y + 0.3, 1.5), 0.4, "cyl", 1.5)
	h.put("food_and_utensils/plate_3", ft * Vector3(b * 5.5, y, 1.5), 0.0, "cyl", 1.9)
	h.put("food_and_utensils/mug_3", ft * Vector3(b * -2.0, y, -5.6), 0.6, "cyl", 1.1)
	h.put("food_and_utensils/plate_5", ft * Vector3(b * -6.0, y, 5.4), 0.0, "cyl", 1.1)
	h.put("food_and_utensils/teapot_13", ft * Vector3(b * 12.4, y, -4.0), 1.0, "cyl", 1.4)
	h.put("food_and_utensils/spoon_1", ft * Vector3(b * -9.4, y, 5.0), yaw(ft) + 0.1, "", 1.0)
	var jam := ft * Vector3(b * 11.6, y, 5.6)
	h.put("food_and_utensils/jam_0", jam, 0.0, "cyl", 1.7)
	for i in 6:
		h.loose("kitchen_objects/sugarcube00%d" % (1 + r.randi() % 3), ft * Vector3(b * r.randf_range(-6, -1.4), y + 0.05, r.randf_range(-4.0, 4.0)), r.randf() * TAU, 5.0, "box", 1.5)
	foes.append({"kind": "wasp", "at": jam + Vector3.UP * 3.0, "home": jam})
	if hard > 0.35:
		foes.append({"kind": "wasp", "at": ft * Vector3(b * 3.0, y + 3.0, -4.0), "home": jam})
	treats.append({"at": ft * Vector3(b * 13.0, y, 1.0), "kind": "heart"})
	treats.append({"at": at(f, ends.back - s * 3.0, 10.0, top), "kind": "crumb"})
	if parts.candle.where == "cake":
		var p := ft * Vector3(b * 5.5, y + 0.3 + 1.58 * 1.5, 1.5)
		lay("candle", p, "cake", 0.0)
		var step := ft * Vector3(b * 0.55, y, 1.6)
		h.put("food_and_utensils/bagel_2", step, 0.7, "cyl", 1.15)
		up("bagel", step + Vector3.UP * 1.2, "table middle", "jump", 1.2)
		up("cake", p, "bagel", "jump", 1.6)
	else:
		var p := at(f, su - s * 1.5, 3.4, sy)
		h.put("food_and_utensils/cake_3", p, 0.5, "cyl", 1.0)
		lay("candle", p + Vector3.UP * 1.62, "kitchen shelf", 0.0)
	if parts.rudder.where == "counter":
		lay("rudder", at(f, ends.back - s * 3.4, 8.6, top + 0.1), "counter far", yaw(f) + 1.4)
	# on the floor
	trap = Gadgets.Trap.new()
	trap.game = g
	_trap_look(trap)
	g.add_child(trap)
	g.trap = trap
	den_by("cracker box", o, wall, 12.4, -0.12, Color(0.95, 0.55, 0.35))
	if h.free_at(at(f, end - b * 52.0, 14.0), 2.2, 0.3, 2.0):
		h.put("food_kitchen/wooden_bowl_02", at(f, end - b * 52.0, 14.0), 0.0, "cyl", 1.1)
	h.put("waste_basket/hefty_waste_basket_decorative_bronze_85_liter", at(f, end - b * 55.0, 5.0), 0.2, "cyl", 1.4) if o.walls[wall].long > 60.0 and wall == o.side else null
	scatter(o, 5, func(p): h.marble(p, 0.42, Color(0.35, 0.62, 0.2), 4.0, "pea"))
	scatter(o, 2, func(p): h.loose("food_and_utensils/egg_4", p, r.randf() * TAU, 14.0, "hull", 1.0))


func _trap_look(trap: Node3D) -> void:
	if blind:
		return
	var m := Make.new()
	m.color = Color(0.82, 0.62, 0.40)
	m.box("wood", Vector3(0, 0.15, 0), Vector3(2.4, 0.3, 4.6), 0.05)
	m.color = Color(0.95, 0.78, 0.25)
	m.box("paint", Vector3(0, 0.55, 0.2), Vector3(0.7, 0.5, 0.7), 0.1)
	m.color = Color(0.7, 0.72, 0.75)
	m.coil("metal", Vector3(-0.6, 0.45, -0.3), 0.2, 0.01, 1.0, 0.05)
	trap.add_child(m.node())
	var k := Make.new()
	k.color = Color(0.75, 0.77, 0.8)
	for s in [-1.0, 1.0]:
		k.tube("metal", Vector3(s * 0.95, 0, 0), Vector3(s * 0.95, 0, 2.0), 0.07, 8)
	k.tube("metal", Vector3(-0.95, 0, 2.0), Vector3(0.95, 0, 2.0), 0.07, 8)
	k.tube("metal", Vector3(-0.95, 0, 0), Vector3(0.95, 0, 0), 0.07, 8)
	trap.bow = k.node()
	trap.bow.position = Vector3(0, 0.38, -0.1)
	trap.bow.rotation.x = 0.05
	trap.add_child(trap.bow)


# ---- the living room: a jungle of carpet, a sleeping giant, a robot -----------------------------------------------------
func living(o: Dictionary) -> void:
	var f: Transform3D = o.walls[o.back].f  # the window wall
	var half := Vector2(r.randf_range(15, 17), r.randf_range(11, 12.5))
	var cp: Vector3 = o.mid + Vector3(-signf((o.walls[o.back].f.origin - o.mid).x) * 2.0, 0, 0)
	carpet = {"at": cp, "half": half}
	var c: Array = pick([[Color(0.62, 0.17, 0.13), Color(0.90, 0.78, 0.56), Color(0.13, 0.22, 0.38)], [Color(0.16, 0.33, 0.42), Color(0.93, 0.85, 0.68), Color(0.66, 0.24, 0.16)], [Color(0.35, 0.42, 0.20), Color(0.94, 0.86, 0.62), Color(0.55, 0.20, 0.24)]])
	if not blind:
		h.slab(cp + Vector3.UP * 0.04, Vector3(2.0 * half.x + 0.4, 0.1, 2.0 * half.y + 0.4), h.paint(c[2].darkened(0.5), 1.0), 0.02, Basis.IDENTITY, false)
	tufts(cp, half, 0.33, 1.8, {"col_a": c[0], "col_b": c[1], "col_c": c[2]})
	# coffee table on it
	var ct := Transform3D(Basis(Vector3.UP, r.randf_range(-0.2, 0.2) + PI / 2), cp)
	h.put("furniture/modern_coffee_table_01", cp, ct.basis.get_euler().y, "mesh")
	var ce := h.entry("furniture/modern_coffee_table_01")
	var cy: float = ce.size[1] * S
	var cs := h.cloth(ct * Transform3D(Basis.IDENTITY, Vector3(0, 0, -0.5 * ce.size[2] * S)), 0.0, 0.05, cy, 0.6, 6.0, h.stuff(pick(["fluffy_fabric/ribbed_corduroy_diff", "fabric/gingham_check_diff", "fabric/fabric_pattern_07_col_1"]), 5.4), 3.0, 5.0)
	if parts.mast.where == "coffee table":
		climb("coffee table cloth", cs)
		up("coffee table", ct * Vector3(0, cy, 2.0), "coffee table cloth top", "walk", 1.8)
	h.put("fantasy_props_megakit/book_stack_1", ct * Vector3(1.8, cy, 8.0), 0.6, "box", 0.8)
	h.put("food_and_utensils/coffee_cup_1", ct * Vector3(-3.4, cy, 1.4), 1.2, "cyl", 1.1)
	for i in 4:
		h.loose(pick(["chess_piece/chess_king_27e3d7ef", "dice/dice_711dc79e", "dice/dice_a70b2d1f"]), ct * Vector3(r.randf_range(-4.5, 4.5), cy + 0.05, r.randf_range(-6.0, 6.0)), r.randf() * TAU, 6.0, "box", r.randf_range(1.0, 1.5))
	if parts.mast.where == "coffee table":
		lay("mast", ct * Vector3(-2.2, cy, 5.0), "coffee table", ct.basis.get_euler().y + 0.6)
	foes.append({"kind": "spider", "at": cp + Vector3(half.x - 3.0, 0, 4.0), "home": cp})
	if hard > 0.4:
		foes.append({"kind": "spider", "at": cp + Vector3(-half.x + 3.0, 0, -5.0), "home": cp})
	treats.append({"at": cp + Vector3(3.0, 0.1, -half.y + 2.0), "kind": "heart"})
	treats.append({"at": cp + Vector3(-6.0, 0.1, half.y - 2.0), "kind": "crumb"})
	# the window: a scarf hangs from the sill
	var wu: float = o.window.u
	var side: float = -o.giant_side
	var su: float = wu + side * (0.5 * o.window.wide - 4.0)
	var sc := h.cloth(f, su, 4.9, 17.5, 0.6, 5.0, h.stuff(pick(["fluffy_fabric/faux_fur_geometric_diff", "fluffy_fabric/ribbed_corduroy_diff"]), 4.4), 2.0, 3.0)
	if parts.sail.where == "sill":
		climb("scarf", sc)
		up("sill", at(f, wu, 2.4, 17.5), "scarf top", "walk", 2.0)
	_radiator(f, wu, o.window.wide - 1.0)
	h.put("decor_art/antique_ceramic_vase_01", at(f, wu + side * 3.4, 1.0, 17.5), 0.0, "", 0.6)
	if parts.sail.where == "sill":
		lay("sail", at(f, wu - side * 3.0, 2.0, 17.5), "sill", yaw(f))
	if not blind:
		for s in [-1.0, 1.0]:
			_curtain(f, wu + s * (0.5 * o.window.wide + 3.0), 6.0, pick_q([Color(0.95, 0.90, 0.78), Color(0.80, 0.42, 0.30), Color(0.40, 0.50, 0.44)]))
	else:
		pass
	# the giant in his armchair, asleep over the paper: in the corner by the window, on the side away from the scarf
	var gx: float = -side * (0.5 * o.walls[o.back].long - 12.5)
	var gp := at(f, gx, 13.0)
	var look_at_ := (cp - gp)
	var gt := Transform3D(Basis(Vector3.UP, atan2(-look_at_.x, -look_at_.z)), gp)
	giant(gt)
	for k in 5:  # a plant on the sill, clear of his armchair
		var pp := at(f, wu - side * (0.5 * o.window.wide - 4.6 - 1.8 * k), 2.2, 17.5)
		if h.free_at(pp, 2.4, 0.3, 4.0) and (parts.sail.where != "sill" or pp.distance_to(parts.sail.at) > 4.4):
			h.put("kitchen_objects/plant002", pp, 0.0, "cyl", 1.0)
			break
	# bookcase on the wall across from the corner of the giant
	var gwall: String = o.side if (o.walls[o.side].f.origin - gp).length() > (o.walls[o.share].f.origin - gp).length() else o.share
	var fb: Transform3D = o.walls[gwall].f
	var bb := to_back(o, gwall)
	bookcase(o, fb, -bb * (0.5 * o.walls[gwall].long - (19.0 if gwall == o.side else 29.5)))
	var other: String = o.share if gwall == o.side else o.side
	var fo: Transform3D = o.walls[other].f
	h.put("fireplace/antique_fireplace_c3bb1171", at(fo, -to_back(o, other) * 7.5, 6.6), yaw(fo), HEARTH, 0.78)
	if not blind:
		for k in [-1.6, 0.4, 2.0]:
			Marks.flame(_at(at(fo, -to_back(o, other) * 7.5 + k, 4.4, 2.0)), 4.6 - absf(k), Color(1.0, 0.45, 0.1), false)
		if true:
			_glow(at(fo, -to_back(o, other) * 7.5, 11.0, 5.0), 30.0, Color(1.0, 0.5, 0.2), 2.6)
	h.put("lamp/old_lamp_a59d1a9d", at(f, side * (0.5 * o.walls[o.back].long - 5.0), 5.5), 0.0, [[-2.2, 2.2, 0.0, 1.2, -2.2, 2.2], [-1.2, 1.2, 1.2, 3.6, -1.2, 1.2], [-0.55, 0.55, 3.6, 25.4, -0.55, 0.55], [-4.2, 4.2, 25.4, 31.4, -4.2, 4.2]], 1.05)
	scatter(o, 5, beads)
	o.robot = true


## The vacuum cleaner goes round the living room, wherever there is room for it.
func robot() -> void:
	var o: Dictionary = types.living
	var a: Rect2 = o.rect.grow(-5.0)
	var soft := Rect2(carpet.at.x - carpet.half.x, carpet.at.z - carpet.half.y, 2.0 * carpet.half.x, 2.0 * carpet.half.y).grow(3.2)
	var some := {}
	var nx := 6
	var nz := 5
	for i in nx + 1:
		for j in nz + 1:
			var p := Vector3(a.position.x + a.size.x * i / nx, 0, a.position.y + a.size.y * j / nz)
			if not soft.has_point(Vector2(p.x, p.z)) and h.free_at(p, 3.7, 0.4, 2.0):
				some["%d %d" % [i, j]] = p
	var ways := {}
	for k in some:
		ways[k] = []
		for n in some:
			if n != k and some[n].distance_to(some[k]) < 14.5 and h.free_way(some[k], some[n], 3.6, 0.4, 2.0):
				var m: Vector3 = (some[k] + some[n]) * 0.5
				if not soft.has_point(Vector2(m.x, m.z)):
					ways[k].append(n)
	# the largest piece that hangs together
	var best := []
	var seen := {}
	for k in some:
		if seen.has(k):
			continue
		var line := [k]
		var all := []
		seen[k] = true
		while line:
			var x: String = line.pop_back()
			all.append(x)
			for n in ways[x]:
				if not seen.has(n):
					seen[n] = true
					line.append(n)
		if all.size() > best.size():
			best = all
	if best.size() < 3:
		return
	var v := Gadgets.Vacuum.new()
	v.game = g
	v.ways = ways
	v.spots = some
	v.speed = 3.0 + 2.2 * hard
	g.add_child(v)
	var from: String = best[0]
	for k in best:
		if some[k].distance_to(o.door) > some[from].distance_to(o.door):
			from = k
	v.start(from)
	g.vacuum = v


func _at(p: Vector3) -> Node3D:
	var n := Node3D.new()
	n.position = p
	g.add_child(n)
	return n


func pick_q(a: Array) -> Variant:
	return a[q.randi() % a.size()]


func _radiator(f: Transform3D, u: float, wide: float) -> void:
	var white := h.paint(Color(0.93, 0.92, 0.88), 0.35)
	h.slab(at(f, u, 2.2, 7.7), Vector3(wide, 13.6, 3.4), white, 0.1, f.basis)
	if blind:
		return
	var n := int(wide / 1.7)
	for i in n:
		h.slab(at(f, u + (i - 0.5 * (n - 1)) * 1.7, 2.35, 7.7), Vector3(1.25, 14.2, 3.7), white, 0.45, f.basis, false)
	for y in [1.6, 13.6]:
		h.slab(at(f, u, 2.2, y), Vector3(wide + 1.0, 0.8, 1.2), white, 0.3, f.basis, false)


func _curtain(f: Transform3D, u: float, wide: float, c: Color) -> void:
	var m := h.cloth_look(wide, 43.0, 1.0, h.stuff("fabric/rough_linen_diff", 8.0, c * 1.2), 6.0, 0.5)
	m.transform = f * Transform3D(Basis.IDENTITY, Vector3(u, 0, -1.6))
	g.add_child(m)


func giant(t: Transform3D) -> void:
	var k := 1.32
	h.put("armchair/old_armchair_81ae47aa", t * Vector3(0, 0, 6.2), yaw(t) + PI, "mesh", k)
	var man := StaticBody3D.new()
	man.collision_layer = 1
	man.collision_mask = 0
	man.transform = t
	g.add_child(man)
	for b in [[Vector3(-3.3, 11.3, 2.2), Vector3(3.4, 2.7, 10.5)], [Vector3(3.0, 11.3, 2.2), Vector3(3.4, 2.7, 10.5)],
			[Vector3(-3.3, 1.1, -3.9), Vector3(2.6, 2.2, 7.0)], [Vector3(4.1, 1.1, -3.9), Vector3(2.6, 2.2, 7.0)], [Vector3(0, 18, 7.2), Vector3(8.5, 12.0, 5.0)]]:
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = b[1]
		c.position = b[0]
		man.add_child(c)
	for x in [-3.3, 3.3]:  # trousers: cloth one can climb
		var leg := StaticBody3D.new()
		leg.add_to_group("climb")
		leg.add_to_group("clear")
		leg.collision_layer = 1
		leg.collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(3.2, 10.6, 3.6)
		leg.add_child(c)
		leg.transform = t * Transform3D(Basis.IDENTITY, Vector3(x, 7.3, -1.9))
		g.add_child(leg)
	h.slab(t * Vector3(0, 12.9, 1.2), Vector3(11.5, 0.24, 7.4), h.print_(), 0.04, t.basis)  # the newspaper on his knees
	var snore := Gadgets.Snore.new()
	snore.game = g
	snore.collision_layer = 16
	snore.collision_mask = 0
	snore.add_to_group("zone")
	snore.set_meta("kind", "wind")
	snore.push = t.basis * Vector3(0, 0, -(1.6 + 2.6 * hard))
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(10.0, 5.0, 9.0)
	snore.add_child(c)
	snore.transform = t * Transform3D(Basis.IDENTITY, Vector3(0, 15.4, 1.0))
	g.add_child(snore)
	var foot := t * Vector3(-3.3, 0, -9.6)
	var shoe := t * Vector3(-3.3, 2.2, -5.0)
	if parts.sail.where == "lap":
		climbs["giant"] = ["giant's foot", "giant's shoe", "giant's knee", "lap"]
		after.append(func():
			for beside_: Vector3 in [Vector3(-3.3, 0, -9.6), Vector3(-6.6, 0, -8.6), Vector3(0.2, 0, -9.4), Vector3(-7.4, 0, -5.4), Vector3(-7.4, 0, -2.6)]:  # in front of the shoe or beside it
				if h.free_at(t * beside_, 1.2, 0.35, 2.6):
					foot = t * beside_
					break
			h.foot("giant's foot", foot)
			Yard.spot("giant's shoe", shoe, 1.5)
			Yard.road("giant's foot", "giant's shoe", "jump", _when("giant"))
			Yard.spot("giant's knee", t * Vector3(-3.3, 13.1, -1.6), 1.6)
			rungs("giant", "giant's shoe", "giant's knee", t * Vector3(-3.3, 0, -3.2), Callable())
			Yard.spot("lap", t * Vector3(0.5, 13.1, 1.4), 1.8)
			Yard.road("giant's knee", "lap")
			drops("giant's knee"))
	if parts.sail.where == "lap":
		lay("sail", t * Vector3(1.4, 13.05, 2.6), "lap", yaw(t) + 0.3)
	hides.append({"at": t * Vector3(0, 0, 6.0), "box": AABB(t * Vector3(0, 0, 6.0) - Vector3(5, 0.5, 5), Vector3(10, 3.6, 10)), "spot": ""})
	if blind:
		return
	var n: Node3D = Lib.make("people/villager_man_3", 35.6)
	n.transform = t
	g.add_child(n)
	Lib.play(n, "sit", 0.0)
	g.giant = n
	for ap in n.find_children("*", "AnimationPlayer", true, false):
		ap.advance(1.2)
		ap.pause()
	for sk: Skeleton3D in n.find_children("*", "Skeleton3D", true, false):
		var up := n.global_basis.orthonormalized()
		for nod in [["spine_03", -0.10, 0.0], ["neck_01", -0.42, 0.05], ["Head", -0.38, 0.10]]:  # his chin on his chest
			var i := sk.find_bone(nod[0])
			if i < 0:
				continue
			var into := (sk.global_transform.basis.orthonormalized().inverse() * up)
			var turn := Basis((into * Vector3.RIGHT).normalized(), nod[1]) * Basis((into * Vector3.FORWARD).normalized(), nod[2])
			var now := sk.get_bone_global_pose(i)
			now.basis = turn * now.basis
			var par := sk.get_bone_parent(i)
			var local := (sk.get_bone_global_pose(par).affine_inverse() if par >= 0 else Transform3D.IDENTITY) * now
			sk.set_bone_pose_rotation(i, local.basis.get_rotation_quaternion())


func bookcase(o: Dictionary, f: Transform3D, u: float) -> void:
	var wood := h.stuff(pick(["wood/walnut_veneer_02_diff", "wood/oak_veneer_05_diff"]), 11.0, Color(0.9, 0.8, 0.7))
	var wide := 30.0
	var deep := 6.6
	var ys := [0.9, 7.3, 13.7, 20.1, 26.5]
	for x in [-0.5 * wide, 0.5 * wide]:
		h.slab(at(f, u + x, 0.5 * deep + 0.2, 13.6), Vector3(0.8, 27.2, deep), wood, 0.08, f.basis)
	for y in ys:
		h.slab(at(f, u, 0.5 * deep + 0.2, y - 0.3), Vector3(wide, 0.6, deep), wood, 0.08, f.basis)
	h.slab(at(f, u, 0.25, 13.6), Vector3(wide, 27.0, 0.3), wood, 0.04, f.basis)
	var goal := 1 + int(r.randf() < 0.3 + hard) + int(r.randf() < hard - 0.2)
	var told: bool = parts.sail.where == "bookcase"
	climbs["bookcase"] = ["bookcase foot", "shelf 0", "shelf 1", "shelf 2", "shelf 3", "pile 0", "pile 1", "pile 2", "step 0", "step 1", "step 2", "edge 0", "edge 1", "edge 2"]
	var x := r.randf_range(-9, 9)
	var last := ""
	var books := ["01", "02", "03", "04", "05", "06", "07"]
	for k in 4:
		var y: float = ys[k]
		var nx := clampf(-x + r.randf_range(-3, 3), -10.5, 10.5) if absf(x) > 4.0 else (10.0 if r.randf() < 0.5 else -10.0)
		var name_ := "shelf %d" % k
		if k == 0 and told:
			var foot := at(f, u + minf(x + 6.4, 13.2), deep + 3.0)
			after.append(func():
				h.foot("bookcase foot", foot)
				Yard.spot("shelf 0", at(f, u + minf(x + 6.4, 13.2), deep - 0.9, y), 1.6)
				Yard.road("bookcase foot", "shelf 0", "jump", _when("bookcase")))
		if k < 3:  # a pile of lying books that sticks out: the step to the next board
			var py := 0.0
			for i in 3:
				var hb: float = [1.15, 1.05, 1.1][i]
				h.slab(at(f, u + x, deep - 0.6 - 0.3 * i, y + py + 0.5 * hb), Vector3(4.6 - 0.35 * i, hb, 6.2), h.stuff("leather/leather_red_02_coll1", 5.0, [Color(0.75, 0.3, 0.25), Color(0.3, 0.5, 0.6), Color(0.75, 0.65, 0.35)][(i + k) % 3]), 0.09, f.basis * Basis(Vector3.UP, 0.05 * (i - 1)))
				if not blind:
					h.slab(at(f, u + x, deep - 0.55 - 0.3 * i, y + py + 0.5 * hb), Vector3(4.66 - 0.35 * i, hb * 0.72, 6.0), h.paint(Color(0.93, 0.88, 0.76), 0.95), 0.02, f.basis * Basis(Vector3.UP, 0.05 * (i - 1)), false)
				py += hb
			var from_ := 1.0 if k == 0 else signf(float(o.came) - x)
			for i in 2:  # and a low step beside it, on the side one comes from
				h.slab(at(f, u + x + from_ * (3.75 + 0.12 * i), 5.2, y + 0.4 + 0.8 * i), Vector3(2.7 - 0.3 * i, 0.8, 3.0), h.stuff("leather/leather_red_02_coll1", 5.0, [Color(0.35, 0.45, 0.35), Color(0.8, 0.55, 0.3)][(i + k) % 2]), 0.08, f.basis)
				if not blind:
					h.slab(at(f, u + x + from_ * (3.75 + 0.12 * i), 5.25, y + 0.4 + 0.8 * i), Vector3(2.76 - 0.3 * i, 0.56, 2.9), h.paint(Color(0.93, 0.88, 0.76), 0.95), 0.02, f.basis, false)
			var step_ := at(f, u + x + from_ * 3.8, 5.3, y + 1.6)
			var pile := at(f, u + x, deep + 0.9, y + py)
			var nxt := at(f, u + x, deep - 0.35, ys[k + 1])
			var edge := at(f, u + x, deep + 0.58, ys[k + 1] - 1.9)  # where one hangs by the hands: under the board there is no way up
			if told and k < goal:
				after.append(func():
					Yard.spot("step %d" % k, step_, 1.2)
					Yard.road(name_, "step %d" % k, "jump")
					Yard.spot("pile %d" % k, pile, 1.4)
					Yard.road("step %d" % k, "pile %d" % k, "jump")
					Yard.spot("shelf %d" % (k + 1), nxt, 1.6)
					Yard.spot("edge %d" % k, edge, 0.6)
					Yard.road("pile %d" % k, "edge %d" % k, "jump")
					Yard.road("edge %d" % k, "shelf %d" % (k + 1), "climb")
					Yard.road("shelf %d" % (k + 1), "bookcase foot", "drop", Callable(), false))
		# standing books, away from the step and from the hole above the pile below
		var bx := -13.6
		while bx < 13.0:
			var clear := absf(bx - x) < 5.6 and k < 3 or k > 0 and absf(bx - o.get("came", 99.0)) < 2.6
			if clear or q.randf() < 0.05:
				bx += 1.0
				continue
			var e := h.entry("office_stationery/book_encyclopedia_set_01_" + books[q.randi() % 7])
			var wd: float = e.size[0] * S
			if not blind:
				h.put(e.id, at(f, u + bx + 0.5 * wd, 2.4, y), yaw(f), "", q.randf_range(0.92, 1.08))
			bx += wd + 0.06
		if k == goal and parts.sail.where == "bookcase":
			var there := at(f, u + clampf(x - signf(x) * 7.6, -12.0, 12.0) if k < 3 else u, deep - 1.0, y)
			lay("sail", there, "card shelf", yaw(f))
			climbs["bookcase"].append("card shelf")
			after.append(func():
				Yard.spot("card shelf", there, 1.6)
				Yard.road(name_, "card shelf"))
			treats.append({"at": at(f, u - signf(x) * 12.0, deep - 1.0, y), "kind": "crumb"})
		o.came = x
		x = nx
	if told:  # who falls onto a board further down has a place there too, or he would wait right under the next one
		after.append(func():
			for j in goal:
				for k: String in climbs["bookcase"].duplicate():
					if not Yard.spots.has(k) or Yard.spots[k].pos.y < ys[j] + 5.0 or k.begins_with("edge") or k.begins_with("under"):
						continue
					var over: Vector3 = f.affine_inverse() * Yard.spots[k].pos
					var on := at(f, over.x, deep - 1.2, ys[j])
					if not h.free_at(on, 0.5, 0.3, 1.9) or climbs["bookcase"].any(func(n): return Yard.spots.has(n) and Yard.spots[n].pos.distance_to(on) < 2.6):
						continue
					var name_ := "under %s, %d" % [k, j]
					climbs["bookcase"].append(name_)
					if j == 0:
						h.foot(name_, on, 1.4)
					else:
						Yard.spot(name_, on, 1.4)
					var in_ := "shelf %d" % j
					if h.free_way(on + Vector3.UP * 0.05, Yard.spots[in_].pos + Vector3.UP * 0.05, 0.36, 0.35, 1.9):
						Yard.road(name_, in_))
	# one body for all standing books: the row stands back from the edge
	for k in 4:
		var c := StaticBody3D.new()
		c.collision_layer = 1
		c.collision_mask = 0
		var s := CollisionShape3D.new()
		s.shape = BoxShape3D.new()
		s.shape.size = Vector3(wide - 1.0, 4.8, 3.6)
		c.add_child(s)
		c.transform = f * Transform3D(Basis.IDENTITY, Vector3(u, ys[k] + 2.4, -2.0))
		g.add_child(c)


# ---- the study: a chest whose drawers are a stair ------------------------------------------------------------------------
func study(o: Dictionary) -> void:
	var wall: String = pick([o.side, o.share])
	var f: Transform3D = o.walls[wall].f
	var b := to_back(o, wall)
	var wood := h.stuff(pick(["wood/walnut_veneer_02_diff", "wood/oak_veneer_05_diff"]), 10.0, pick([Color(1, 0.9, 0.8), Color(0.85, 0.65, 0.5), Color(0.7, 0.85, 0.85)]))
	var wide := 13.0
	var u: float = b * (0.5 * o.walls[wall].long - r.randf_range(24.0, 30.0))
	var y0 := [0.5, 3.4, 6.7, 10.1]
	var hs := [2.9, 3.3, 3.4, 3.4]
	var opens := [8.2, 6.0, 4.0, 2.2]
	var top := 14.2
	# the desk: chest, long top, two legs
	for x in [-0.5 * wide + 0.3, 0.5 * wide - 0.3]:
		h.slab(at(f, u + x, 6.2, 6.8), Vector3(0.6, 13.6, 10.8), wood, 0.06, f.basis)
	h.slab(at(f, u, 0.9, 6.8), Vector3(wide, 13.6, 0.4), wood, 0.04, f.basis)
	h.slab(at(f, u, 6.0, 0.25), Vector3(wide, 0.5, 10.4), wood, 0.04, f.basis)
	var far_u: float = u + b * 21.0
	h.slab(at(f, 0.5 * (u + far_u), 6.3, 13.85), Vector3(absf(far_u - u) + wide + 1.0, 0.7, 12.0), wood, 0.12, f.basis)
	for d in [1.4, 11.0]:
		h.slab(at(f, far_u + b * 5.4, d, 6.75), Vector3(1.2, 13.5, 1.2), wood, 0.12, f.basis)
	climbs["chest"] = ["chest foot", "drawer 1", "drawer 2", "drawer 3", "drawer 4"]
	group = "chest"
	var has := r.randi() % 3 + 1  # in which drawer the thread lies
	if hard < 0.3:
		has = mini(has, 2)
	for k in 4:
		var w := Gadgets.Drawer.new()
		w.game = g
		w.k = k
		w.open_to = opens[k]
		w.wide = wide - 1.3
		w.high = hs[k]
		w.shut_at = at(f, u, 11.6, y0[k])
		w.transform = Transform3D(f.basis, w.shut_at)
		w.collision_layer = 1
		w.collision_mask = 0
		for box in [[Vector3(0, 0.5 * hs[k] - 0.03, -0.25), Vector3(wide - 0.1, hs[k] - 0.08, 0.5)], [Vector3(0, 0.5 * hs[k] - 0.12, 5.0), Vector3(wide - 1.4, hs[k] - 0.3, 10.0)]]:
			var c := CollisionShape3D.new()
			c.shape = BoxShape3D.new()
			c.shape.size = box[1]
			c.position = box[0]
			w.add_child(c)
		if not blind:
			var front := h.slab_look(Vector3(wide - 0.1, hs[k] - 0.08, 0.5), wood, 0.1)
			front.position = Vector3(0, 0.5 * hs[k] - 0.03, -0.25)
			w.add_child(front)
			var fill := h.slab_look(Vector3(wide - 1.8, hs[k] - 0.34, 9.6), [h.stuff("fluffy_fabric/ribbed_corduroy_diff", 6.0), h.stuff("fabric/gingham_check_diff", 6.0), h.stuff("fabric/rough_linen_diff", 6.0, Color(1.2, 0.9, 0.8)), h.stuff("fabric/fabric_pattern_07_col_1", 6.0)][k], 0.25)
			fill.position = Vector3(0, 0.5 * hs[k] - 0.13, 5.0)
			w.add_child(fill)
			for x in [-1.0, 1.0]:
				var sd := h.slab_look(Vector3(0.35, hs[k] - 0.1, 9.9), wood, 0.05)
				sd.position = Vector3(x * (0.5 * wide - 0.62), 0.5 * hs[k] - 0.05, 4.9)
				w.add_child(sd)
			var m := Make.new()
			m.color = Color(0.85, 0.68, 0.32)
			for x in [-3.2, 3.2]:
				m.turned("metal", Transform3D(Basis(Vector3.RIGHT, -PI / 2), Vector3(x, 0.55 * hs[k], -0.5)), [[0, 0], [0.42, 0], [0.42, 0.12], [0.2, 0.3], [0.2, 0.6], [0.5, 0.75], [0.5, 1.0], [0, 1.1]], 20)
			w.add_child(m.node())
		g.add_child(w)
		var u_ := Gadgets.Usable.new()
		u_.reach = 3.4
		u_.position = Vector3(3.2, 0.5 * hs[k], -0.8)
		u_.at = at(f, u + 1.6, 13.4, 0.05 if k == 0 else y0[k - 1] + hs[k - 1] - 0.1)
		u_.can = func(): return not w.pulled and (k == 0 or drawers[k - 1].now >= opens[k - 1] - 0.1)
		w.add_child(u_)
		u_.happened.connect(w.pull)
		w.handle = u_
		drawers.append(w)
		var on := at(f, u + 1.5, 11.6 + opens[k] - 1.1, y0[k] + hs[k] - 0.1)
		if k == has:
			lay("rope", on + f.basis * Vector3(-3.4, 0, 0), "drawer %d" % (k + 1), yaw(f) + 0.5)
			parts.rope.drawer = k
		var ready_ := func(): return w.now >= opens[k] - 0.1 and (g.lofty or g.heading == "chest")
		if k > has and parts.mast.where != "desk":
			continue
		after.append(func():
			if k == 0:
				h.foot("chest foot", at(f, u + 2.0, 11.6 + opens[0] + 1.8), 1.6)
				h.foot("chest handle", at(f, u + 1.6, 13.4), 1.5)
			Yard.spot("drawer %d" % (k + 1), on, 1.3)
			Yard.road("chest foot" if k == 0 else "drawer %d" % k, "drawer %d" % (k + 1), "climb", ready_))
	if parts.mast.where == "desk":
		up("desk", at(f, u, 7.0, top), "drawer 4", "jump", 2.0, func(): return drawers[3].now >= 2.1)
		up("desk far", at(f, far_u - b * 3.0, 7.5, top), "desk", "walk", 2.0)
	if parts.mast.where == "desk":
		after.append(func(): drops("desk far"))
	o.desk_foot = at(f, u + 2.0, 13.4)
	var most_u: float = 0.5 * o.walls[wall].long  # the desk may run right into the corner
	h.put("lighting/desk_lamp_arm_01", at(f, b * minf(absf(far_u) + 2.0, most_u - 4.8), 4.9, top), yaw(f) + PI - b * 0.6,
			[[-0.6, 0.6, 0.0, 1.9, -0.6, 0.6], [-0.6, 0.6, 1.9, 5.2, -3.2, 0.2], [-0.6, 0.6, 4.6, 8.4, -4.9, -2.6], [-1.6, 1.6, 10.8, 14.2, 0.2, 4.8]], 0.8)
	h.put("office_stationery/binder_notebook", at(f, u + b * 9.0, 6.4, top), yaw(f) + 0.2, "box", 0.8)
	h.put("electronics_appliances/mantel_clock_01", at(f, u + b * 2.0, 2.6, top), yaw(f), "box", 1.0)
	h.put("office_stationery/vintage_stapler", at(f, u + b * 13.4, 3.0, top), yaw(f) + 0.7, "box", 0.9)
	h.put("tape/shurtape_gaffers_tape_silver_2_x_60_yd", at(f, u - b * 4.0, 9.5, top), 0.0, "cyl", 1.0)
	if parts.mast.where == "desk":
		lay("mast", at(f, far_u - b * 1.0, 8.6, top), "desk far", yaw(f) + 1.2)
	treats.append({"at": at(f, b * minf(absf(far_u) + 4.0, most_u - 2.4), 9.8, top), "kind": "heart"})
	h.put("chair/wooden_chair_1b78be3a", at(f, u + b * 19.0, 17.5), yaw(f) + b * 0.2 + PI / 2, "mesh")
	# toys on a rug
	var p: Vector3 = o.mid + f.basis * Vector3(-b * 10.0, 0, -9.0)
	if not blind:
		h.slab(p + Vector3.UP * 0.07, Vector3(26.0, 0.14, 18.0), h.stuff("fluffy_fabric/faux_fur_geometric_diff", 6.0, pick_q([Color(0.95, 0.6, 0.5), Color(0.55, 0.75, 0.9), Color(0.9, 0.85, 0.6)])), 0.06, f.basis, false)
	castle(f, p)
	for way in [PI, 0.0] if b < 0.0 else [0.0, PI]:  # the railway goes round where nothing stands, and the box keeps clear of it
		rails = Transform3D(f.basis * Basis(Vector3.UP, way), p)
		var had := h.posts.size()
		for i in 24:
			h.posts.append([rails * Gadgets.Train.at(Gadgets.Train.LONG * i / 24.0).origin, 1.3])
		var fits := den_by("box of the study", o, "", 0.0, 0.15, Color(0.75, 0.62, 0.45))
		var more := h.posts.slice(had + 24)
		h.posts.resize(had)
		h.posts.append_array(more)
		if fits:
			break
	# the bear sits under the far end of the desk; in the other corner a guitar leans against the wall, or against the window sill
	var bf: Transform3D = o.walls[o.back].f
	var bl: float = 0.5 * o.walls[o.back].long
	var here := signf((bf.affine_inverse() * f.origin).x)
	h.put("teddy_bear/plush_toy_304f8773", at(bf, here * (bl - 7.2), 6.6), yaw(bf) - here * 0.35, "box", 1.0)
	var gu: float = -here * (bl - 4.8)
	var sill: bool = absf(gu - o.window.u) < 0.5 * o.window.wide + 2.6
	var lean := atan(2.1 / (17.3 if sill else 19.4))
	var guitar: Node3D = h.put("guitar/guitar_de46e20e", at(bf, gu, (4.85 if sill else 0.1) + 2.1 + 1.05, 1.05 * sin(lean)), yaw(bf), "box", 1.0)
	guitar.basis = guitar.basis * Basis(Vector3.RIGHT, lean)
	foes.append({"kind": "spider", "at": at(f, u + b * 13.0, 5.0), "home": at(f, u + b * 13.0, 8.0)})
	var wall2: String = o.share if wall == o.side else o.side
	var f2: Transform3D = o.walls[wall2].f
	var b2 := to_back(o, wall2)
	h.put("containers_storage/cardboard_box_01", at(f2, b2 * 10.4, 9.5), yaw(f2) + 0.25, "box", 1.5)
	h.put("apparel_personal_items/vintage_suitcase", at(f2, -b2 * 8.0, 2.7), yaw(f2), "box", 0.62)
	h.put("decor_art/hanging_picture_frame_02", at(f2, b2 * 1.0, 0.4, 22.0), yaw(f2), "", 1.3)
	h.put("stuffed_animal/elephant", at(f2, b2 * 10.6, 9.0, 10.2), yaw(f2) - b2 * 0.3, "box", 1.2)
	h.put("decor_art/wall_clock", at(f, u + b * 9.0, 0.6, 30.0), yaw(f), "", 1.5)
	for i in 4:
		h.put("fantasy_props_megakit/book_7" if i % 2 else "fantasy_props_megakit/book_5", at(f2, b2 * 20.6, 4.6, 1.3 * i), yaw(f2) + 0.3 * i, "", 1.0)
	scatter(o, 6, beads)


## Toy blocks: some lie loose, some stand as a gate.
func castle(f: Transform3D, p: Vector3) -> void:
	var c := [Color(0.85, 0.28, 0.2), Color(0.2, 0.5, 0.75), Color(0.95, 0.72, 0.2), Color(0.3, 0.6, 0.35)]
	var t := Transform3D(f.basis, p)
	for x in [-3.4, 3.4]:
		for i in 3:
			h.slab(t * Vector3(x, 1.0 + 2.0 * i, 0), Vector3(2.0, 2.0, 2.0), h.stuff("wood/oak_veneer_05_diff", 5.0, c[(i + int(x > 0)) % 4] * 1.5), 0.12, t.basis * Basis(Vector3.UP, 0.06 * (i - 1)))
	h.slab(t * Vector3(0, 6.6, 0), Vector3(10.4, 1.2, 2.2), h.stuff("wood/oak_veneer_05_diff", 5.0, c[2] * 1.5), 0.12, t.basis)
	h.slab(t * Vector3(-7.4, 1.0, 1.5), Vector3(2.0, 2.0, 2.0), h.stuff("wood/oak_veneer_05_diff", 5.0, c[3] * 1.5), 0.12, t.basis * Basis(Vector3.UP, 0.5))
	treats.append({"at": t * Vector3(0, 7.25, 0), "kind": "crumb"})
	for i in 5:
		var b := RigidBody3D.new()
		var s := CollisionShape3D.new()
		s.shape = BoxShape3D.new()
		s.shape.size = Vector3.ONE * 1.3
		s.position.y = 0.65
		b.add_child(s)
		if not blind:
			var l := h.slab_look(Vector3.ONE * 1.3, h.stuff("wood/oak_veneer_05_diff", 3.0, c[i % 4] * 1.5, true), 0.12)
			l.position.y = 0.65
			b.add_child(l)
		h._loose(b, t * Vector3(r.randf_range(-11, 11), 0.15, r.randf_range(-7, 7)), r.randf() * TAU, 10.0)
	h.loose("toy_train/car_carrier_train", t * Vector3(-8.6, 0.15, -4.5), yaw(f) + 0.6, 20.0, "box", 1.3)


# ---- the hall --------------------------------------------------------------------------------------------------------
func hall(o: Dictionary) -> void:
	if not blind:
		h.slab(o.mid + Vector3.UP * 0.06, Vector3(12.0, 0.14, o.rect.size.y - 16.0), h.stuff("fluffy_fabric/faux_fur_geometric_diff", 6.0, pick_q([Color(0.85, 0.45, 0.36), Color(0.5, 0.62, 0.75), Color(0.75, 0.7, 0.45)])), 0.05, Basis.IDENTITY, false)
	var doors := []
	for s in ["A", "B", "C", "D"]:
		doors.append(h.rooms[s].door)
	# the cat's basket: along a wall, as far from the doors as can be
	var best := -1.0
	for i in 40:
		var sx := -1.0 if i % 2 == 0 else 1.0
		var p := Vector3(o.mid.x + sx * (0.5 * o.rect.size.x - 6.4), 0, lerpf(o.rect.position.y + 12.0, o.rect.end.y - 12.0, r.randf()))
		var gap := 1e9
		for d in doors:
			gap = minf(gap, absf(d.z - p.z) + (0.0 if signf(d.x - o.mid.x) == sx else 7.0))
		gap -= 0.12 * absf(p.z - o.mid.z)
		if gap > best:
			best = gap
			basket = p
	basket.z = clampf(basket.z, o.rect.position.y + 15.6, o.rect.end.y - 15.0)  # clear of the clock and the shoes
	basket_yaw = PI / 2 if basket.x > o.mid.x else -PI / 2
	_basket(basket)
	# things of the hall at its ends and between the doors
	var ends := [o.rect.position.y, o.rect.end.y]
	h.put("electronics_appliances/vintage_grandfather_clock_01", Vector3(o.mid.x + 0.5 * o.rect.size.x - 5.4, 0, ends[0] + 4.0), PI, "box", 0.78)
	h.put("furniture/side_table_01", Vector3(o.mid.x - 6.4, 0, ends[1] - 6.4), 0.0, "mesh", 1.0)
	for i in 2:
		var e: String = ["boot/ugg_bailey_bow_womens_clogs_black_7", "running_shoe/amberlight_up_w"][i]
		h.put(e, Vector3(o.mid.x + 7.0 - 4.6 * i, 0, ends[1] - 5.2), 0.1, "box", 1.0)
	if not blind:
		for s in [-1.0, 1.0]:
			for i in 5:
				var z := lerpf(o.rect.position.y + 9.0, o.rect.end.y - 9.0, i / 4.0)
				var free := true
				for d in doors:
					if signf(d.x - o.mid.x) == s and absf(d.z - z) < 14.0:
						free = false
				if free:
					h.put(pick_q(["decor_art/hanging_picture_frame_02", "decor_art/fancy_picture_frame_01"]), Vector3(o.mid.x + s * (0.5 * o.rect.size.x - 0.4), 21.0, z), PI / 2 if s > 0 else -PI / 2, "", 1.0)
	scatter(o, 5, beads)
	treats.append({"at": Vector3(o.mid.x - 9.0, 0.1, ends[0] + 5.0), "kind": "crumb"})


func _basket(p: Vector3) -> void:
	var rim := StaticBody3D.new()
	rim.collision_layer = 1
	rim.collision_mask = 0
	rim.position = p
	for i in 10:
		var a := i * TAU / 10.0
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(4.0, 1.9, 0.9)
		c.transform = Transform3D(Basis(Vector3.UP, -a + PI / 2), Vector3(cos(a) * 5.6, 0.95, sin(a) * 5.6))
		rim.add_child(c)
	g.add_child(rim)
	if blind:
		return
	var m := Make.new()
	for k in 5:
		m.color = Color(0.72, 0.52, 0.32).darkened(0.12 * (k % 2))
		m.ring("wood", Vector3(0, 0.3 + 0.4 * k, 0), 5.3 + 0.12 * k, 0.30, 44)
	for i in 40:
		var a := i * TAU / 40.0
		m.color = Color(0.60, 0.42, 0.26)
		m.tube("wood", Vector3(cos(a) * 5.45, 0.0, sin(a) * 5.45), Vector3(cos(a) * 5.95, 2.1, sin(a) * 5.95), 0.13, 6)
	var n := m.node()
	n.position = p
	g.add_child(n)
	var c := Make.new()
	c.color = Color(0.65, 0.30, 0.28)
	c.turned("cloth", Vector3.ZERO, [[0, 0.55], [3.0, 0.6], [4.6, 0.85], [5.2, 1.0], [5.2, 0.2], [0, 0.1]], 36)
	c.ball("cloth", Vector3(0, 0.36, 0), 2.6, 0.1, 18)
	var l := c.node()
	l.position = p
	g.add_child(l)
