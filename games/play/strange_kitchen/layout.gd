extends RefCounted
## Three sorts of homes, never twice the same: a town house with bedrooms upstairs, a farmhouse with a larder in the cellar, a loft with a gallery.
## The garden always lies at the side of small z. Everything may be mirrored.

const J := preload("res://play/strange_kitchen/joinery.gd")
const House := preload("res://play/strange_kitchen/house.gd")
const UP := Vector3.UP

var r: RandomNumberGenerator
var h  # house.gd
var kind := ""
var wide := 13.0
var deep := 12.0
var flip := false
var easy := 1.0
var bed := ""  # the room with the bed
var kid := ""
var store := ""  # where the stores are: larder or cellar
var garden_door := {}
var store_door := {}
var wood: Material


func _pick(a: Array):
	return a[r.randi() % a.size()]


func _x(x: float) -> float:
	return wide - x if flip else x


func _t(t: float) -> float:
	return 1.0 - t if flip else t


func _room(id: String, use: String, x0: float, z0: float, x1: float, z1: float, o := {}) -> Dictionary:
	return h.room(id, use, _x(x0), z0, _x(x1), z1, o)


func _side(s: String) -> String:
	return {"w": "e", "e": "w"}.get(s, s) if flip else s


## A window or outer door by its place along the plan (not along the wall).
func _window(id: String, s: String, at: float, w := 1.3, sill := 0.9, head := 2.1, what := "window") -> Dictionary:
	var side := _side(s)
	var m: Dictionary = h.rooms[id]
	var p := Vector3(_x(at), 0, 0) if s in ["n", "s"] else Vector3(0, 0, at)
	var q: Vector3 = h.side(id, side).affine_inverse() * (Vector3(p.x, m.y, m.z0) if s in ["n", "s"] else Vector3(m.x0, m.y, p.z))
	return h.window(id, side, q.x, w, sill, head, what)


func make(chance: RandomNumberGenerator, easy_: float, force := "") -> void:
	r = chance
	easy = easy_
	flip = r.randf() < 0.5
	var roll := r.randf()
	kind = force if force else ("town" if roll < 0.42 else "loft" if roll < 0.74 else "farm")
	h = House.new(r)
	h.trim = _pick([Color("f3f1ec"), Color("f3f1ec"), Color("ece5d6"), Color("dfe3e0")])
	h.bars = _pick([1, 1, 2, 3])
	wood = _pick([J.stuff("wood/oak_veneer_05_diff", 1.1, Color.WHITE, 0.45), J.stuff("wood/walnut_veneer_02_diff", 1.0, Color(0.85, 0.75, 0.65), 0.45), J.stuff("wood/warm_wood_grain", 1.2, Color(1.1, 1.0, 0.95), 0.45)])
	h.outside = _pick([J.stuff("brick_wall/red_brick_diff", 1.6), J.stuff("bricks/white_bricks", 1.8, Color(0.8, 0.77, 0.72)), J.stuff("home/cream-plaster", 2.0, Color("e9dcc0")), J.stuff("home/cream-plaster", 2.0, Color("c9d6d2")), J.stuff("brick_wall/patterned_brick_wall_diff", 1.6), J.stuff("home/cream-plaster", 2.0, Color("e0b7a0"))])
	h.tiles = _pick([J.stuff("roof_tiles/clay_roof_tiles_02_diff", 2.0) if Lib.find("roof_tiles/clay_roof_tiles_02_diff", "", "surface") else J.stuff("roof tiles", 2.0), J.stuff("roof tiles", 2.0, Color(0.75, 0.75, 0.8))])
	match kind:
		"town": _town()
		"loft": _loft()
		"farm": _farm()
	_dress()


# ---- three plans -----------------------------------------------------------------------------------------------------
func _town() -> void:
	wide = r.randf_range(12.6, 14.2)
	var kd := r.randf_range(4.7, 5.5)
	var hd := 2.35
	var fd := r.randf_range(4.3, 5.0)
	deep = kd + hd + fd
	var kw := r.randf_range(6.8, 7.7)
	var lw := r.randf_range(2.2, 2.7)
	var vw := r.randf_range(7.2, 7.9)
	h.levels = {0: 0.0, 1: h.rise}
	var z1 := kd + hd
	_room("kitchen", "kitchen", 0, 0, kw, kd)
	_room("larder", "larder", kw, 0, kw + lw, kd * 0.62)
	_room("bathroom", "bath", kw + lw, 0, wide, kd)
	_room("laundry", "laundry", kw, kd * 0.62, kw + lw, kd)
	_room("hall", "hall", 0, kd, wide, z1)
	_room("living room", "living", 0, z1, vw, deep)
	_room("study", "study", vw, z1, wide, deep)
	_room("landing", "landing", 0, kd, wide, z1, {"level": 1})
	_room("bedroom", "bedroom", 0, z1, vw, deep, {"level": 1})
	_room("child's room", "child", vw, z1, wide, deep, {"level": 1})
	bed = "bedroom"
	kid = "child's room"
	store = "larder"
	h.door("kitchen", "hall", "arch", _t(r.randf_range(0.55, 0.95)), r.randf_range(1.0, 1.5), {"head": 2.2})
	store_door = h.door("kitchen", "larder", "door", r.randf_range(0.0, 1.0), 0.9)
	h.door("hall", "bathroom", "door", _t(0.5), 0.9)
	h.door("hall", "laundry", "arch", _t(0.5), 0.9)
	h.door("hall", "living room", "arch", _t(r.randf_range(0.0, 0.08)), 1.25, {"head": 2.2})
	h.door("hall", "study", "door", _t(r.randf_range(0.5, 0.9)), 0.92)
	h.door("landing", "bedroom", "door", _t(r.randf_range(0.02, 0.12)), 0.92)
	h.door("landing", "child's room", "door", _t(r.randf_range(0.5, 0.9)), 0.92)
	if r.randf() < 0.5:
		garden_door = _window("kitchen", "w", kd - 0.85, 1.0, 0.0, 2.12, "glassdoor")
	else:
		garden_door = _window("kitchen", "n", kw - 0.85, 1.0, 0.0, 2.12, "glassdoor")
	_window("hall", "e", kd + 0.5 * hd, 1.0, 0.0, 2.12, "front")
	_window("hall", "w", kd + 0.5 * hd, 0.9, 1.0, 2.1)
	# the stairs, against the wall of the front rooms
	var foot := 2.75
	var run := 4.25
	var t := Transform3D(Basis(), Vector3(foot, 0, z1 - h.T - 1.0))
	if flip:
		t = Transform3D(Basis(UP, PI), Vector3(wide - foot, 0, z1 - h.T))
	h.stairs(t, run, 1.0, h.rise, wood, 0 if not flip else 1)
	var za: float = z1 - h.T - 1.04
	h.pits.append({"level": 1, "rect": _rect(foot - 0.15, za, foot + run, z1 - h.T)})
	h.rooms["hall"].busy.append(_rect(foot - 0.05, za, foot + run, z1))
	h.rooms["landing"].busy.append(_rect(foot - 0.2, za, foot + run, z1))
	h.rail(Vector3(_x(foot - 0.15), h.rise, za), Vector3(_x(foot + run), h.rise, za), wood)
	h.rail(Vector3(_x(foot - 0.15), h.rise, za), Vector3(_x(foot - 0.15), h.rise, z1 - 0.1), wood)
	h.spot("stair foot", Vector3(_x(foot - 0.5), 0, z1 - 0.56), "hall")
	h.spot("stair head", Vector3(_x(foot + run + 0.42), h.rise, z1 - 0.56), "landing")
	h.roads.append(["stair foot", "stair head", "climb", Callable()])
	for q in [["living room", "s", vw * 0.3, 1.6], ["living room", "s", vw * 0.7, 1.6], ["living room", "w", z1 + fd * 0.5, 1.5], ["study", "s", 0.5 * (vw + wide), 1.5], ["bathroom", "n", 0.5 * (kw + lw + wide), 0.8],
		["bedroom", "s", vw * 0.35, 1.5], ["bedroom", "w", z1 + fd * 0.5, 1.3], ["child's room", "s", 0.5 * (vw + wide), 1.4], ["landing", "n", wide * 0.25, 1.1], ["landing", "n", wide * 0.72, 1.1], ["child's room", "e", z1 + fd * 0.5, 1.2]]:
		_window(q[0], q[1], q[2], q[3], 1.35 if q[0] == "bathroom" else 0.85)
	h.roof(0, 0, wide, kd, h.rise, 0.5)
	h.roof(0, kd, wide, deep, 2.0 * h.rise, 0.62)


func _loft() -> void:
	wide = r.randf_range(12.4, 13.8)
	var kd := r.randf_range(5.6, 6.4)
	var fd := r.randf_range(3.1, 3.7)
	deep = kd + fd
	var kw := r.randf_range(6.3, 6.9)
	h.levels = {0: 0.0, 1: h.rise}
	_room("kitchen", "kitchen", 0, 0, kw, kd, {"open": ["living room"]})
	_room("living room", "living", kw, 0, wide, kd, {"tall": true, "open": ["kitchen", "gallery"]})
	_room("larder", "larder", 0, kd, 2.3, deep)
	_room("bathroom", "bath", 2.3, kd, 4.7, deep)
	_room("hall", "hall", 4.7, kd, 8.9, deep)
	_room("child's room", "child", 8.9, kd, wide, deep)
	_room("gallery", "bedroom", 0, 0, kw, kd, {"level": 1, "open": ["living room"]})
	bed = "gallery"
	kid = "child's room"
	store = "larder"
	store_door = h.door("kitchen", "larder", "door", _t(0.5), 0.9)
	h.door("kitchen", "hall", "arch", _t(0.5), minf(1.2, kw - 4.7 - 0.55), {"head": 2.2})
	h.door("hall", "bathroom", "door", r.randf_range(0.2, 0.8), 0.9)
	h.door("living room", "child's room", "door", _t(0.92), 0.92)
	h.door("hall", "child's room", "arch", r.randf_range(0.2, 0.8), 0.9)
	garden_door = _window("living room", "n", wide - r.randf_range(1.2, 2.2), 1.1, 0.0, 2.12, "glassdoor") if r.randf() < 0.6 else _window("kitchen", "w", kd - 0.9, 1.0, 0.0, 2.12, "glassdoor")
	_window("hall", "s", 0.5 * (4.7 + 8.9), 1.0, 0.0, 2.12, "front")
	var run := 4.2
	var t := Transform3D(Basis(UP, PI), Vector3(kw + run, 0, kd - h.T))
	if flip:
		t = Transform3D(Basis(), Vector3(wide - kw - run, 0, kd - h.T - 1.0))
	h.stairs(t, run, 1.0, h.rise, wood, 1 if not flip else 0)
	h.rooms["living room"].busy.append(_rect(kw + 0.75, kd - h.T - 1.05, kw + run + 0.05, kd))
	h.rail(Vector3(_x(kw - 0.05), h.rise, 0.1), Vector3(_x(kw - 0.05), h.rise, kd - h.T - 1.05), wood)
	h.spot("stair foot", Vector3(_x(kw + run + 0.5), 0, kd - 0.56), "living room")
	h.spot("stair head", Vector3(_x(kw - 0.45), h.rise, kd - 0.56), "gallery")
	h.roads.append(["stair foot", "stair head", "climb", Callable()])
	# the edge of the gallery
	h.bench.box(J.paint(h.trim, 0.5), Vector3(_x(kw), h.rise - 0.165, 0.5 * kd), Vector3(0.16, 0.37, kd), 0.01)
	h.spot("kitchen > living room", Vector3(_x(kw - 0.4), 0, 1.6), "kitchen")
	h.spot("living room > kitchen", Vector3(_x(kw + 0.4), 0, 1.6), "living room")
	h.roads.append(["kitchen > living room", "living room > kitchen", "walk", Callable()])
	h.spot("kitchen > living room 2", Vector3(_x(kw - 0.4), 0, kd - 1.75), "kitchen")
	h.spot("living room > kitchen 2", Vector3(_x(kw + 0.4), 0, kd - 1.75), "living room")
	h.roads.append(["kitchen > living room 2", "living room > kitchen 2", "walk", Callable()])
	for q in [["living room", "e", kd * 0.3, 1.5], ["living room", "e", kd * 0.7, 1.5], ["living room", "n", kw + 1.6, 1.6], ["child's room", "s", 0.5 * (8.9 + wide), 1.4], ["child's room", "e", kd + 0.5 * fd, 1.2], ["bathroom", "s", 3.5, 0.8], ["gallery", "n", kw * 0.5, 1.6], ["gallery", "w", kd * 0.5, 1.4]]:
		_window(q[0], q[1], q[2], q[3], 1.35 if q[0] == "bathroom" else 0.85)
	# high windows in the tall room
	for z in [kd * 0.3, kd * 0.7]:
		h.holes.append({"level": 1, "axis": "z", "at": _x(wide), "mid": z, "w": 1.5, "sill": 0.3, "head": 1.9, "kind": "window", "a": "living room", "b": "", "side_a": _side("e"), "side_b": "", "leaf": null})
	h.roof(0, 0, wide, kd, 2.0 * h.rise, 0.5)
	h.roof(0, kd, wide, deep, h.rise, 0.42)


func _farm() -> void:
	var kw := r.randf_range(7.0, 7.9)
	var kd := r.randf_range(5.2, 5.9)
	var fd := r.randf_range(4.6, 5.3)
	var hw := 2.45
	wide = kw + hw + r.randf_range(3.4, 4.2)
	deep = kd + fd
	h.levels = {-1: -h.rise, 0: 0.0}
	_room("kitchen", "kitchen", 0, 0, kw, kd)
	_room("living room", "living", 0, kd, kw, deep)
	_room("hall", "hall", kw, 0, kw + hw, deep)
	_room("bathroom", "bath", kw + hw, 0, wide, deep * 0.36)
	_room("bedroom", "bedroom", kw + hw, deep * 0.36, wide, deep)
	_room("cellar", "cellar", kw - 2.6, 0, kw + hw, 5.7, {"level": -1})
	bed = "bedroom"
	kid = "living room"
	store = "cellar"
	h.door("kitchen", "hall", "arch", r.randf_range(0.1, 0.9), 1.2, {"head": 2.2})
	h.door("living room", "hall", "arch", r.randf_range(0.3, 0.9), 1.2, {"head": 2.2})
	if r.randf() < 0.6:
		h.door("kitchen", "living room", "arch", _t(r.randf_range(0.0, 0.3)), 1.4, {"head": 2.2})
	h.door("hall", "bathroom", "door", r.randf_range(0.02, 0.12), 0.85)
	h.door("hall", "bedroom", "door", r.randf_range(0.55, 0.9), 0.92)
	garden_door = _window("kitchen", "w", r.randf_range(0.9, kd - 0.9) if r.randf() < 0.4 else kd - 0.85, 1.0, 0.0, 2.12, "glassdoor")
	_window("hall", "s", kw + 0.5 * hw, 1.0, 0.0, 2.12, "front")
	_window("hall", "n", kw + 0.5 * hw - 0.3, 0.9, 1.0, 2.1)
	# down into the cellar, along the far wall of the hall
	var z0 := 1.25
	var run := 4.2
	var x1: float = kw + hw - h.T
	var t := Transform3D(Basis(UP, -PI / 2), Vector3(x1, -h.rise, z0))
	if flip:
		t = Transform3D(Basis(UP, -PI / 2), Vector3(wide - x1 + 1.0, -h.rise, z0))
	h.stairs(t, run, 1.0, h.rise, wood, 1 if not flip else 0)
	h.pits.append({"level": 0, "rect": _rect(x1 - 1.04, z0 - 0.15, x1, z0 + run)})
	h.rooms["hall"].busy.append(_rect(x1 - 1.04, z0 - 0.2, x1 + 0.1, z0 + run))
	h.rooms["cellar"].busy.append(_rect(x1 - 1.04, z0 - 0.05, x1 + 0.1, z0 + run))
	h.rail(Vector3(_x(x1 - 1.04), 0, z0 - 0.15), Vector3(_x(x1 - 1.04), 0, z0 + run), wood)
	h.rail(Vector3(_x(x1 - 1.04), 0, z0 - 0.15), Vector3(_x(x1), 0, z0 - 0.15), wood)
	h.spot("stair foot", Vector3(_x(x1 - 0.5), -h.rise, z0 - 0.5), "cellar")
	h.spot("stair head", Vector3(_x(x1 - 0.5), 0, z0 + run + 0.45), "hall")
	h.roads.append(["stair foot", "stair head", "climb", Callable()])
	for q in [["living room", "s", kw * 0.3, 1.6], ["living room", "s", kw * 0.72, 1.6], ["living room", "w", kd + fd * 0.5, 1.4], ["bedroom", "e", deep * 0.6, 1.4], ["bedroom", "s", 0.5 * (kw + hw + wide), 1.4], ["bathroom", "n", 0.5 * (kw + hw + wide), 0.8]]:
		_window(q[0], q[1], q[2], q[3], 1.35 if q[0] == "bathroom" else 0.85)
	h.roof(0, 0, wide, deep, h.rise, 0.6)


func _rect(x0: float, z0: float, x1: float, z1: float) -> Rect2:
	var a := _x(x0)
	var b := _x(x1)
	return Rect2(minf(a, b), z0, absf(a - b), z1 - z0)


# ---- colours ------------------------------------------------------------------------------------------------------------
func _dress() -> void:
	var floors := [["wood_floor/laminate_floor_02_diff", 1.9, Color.WHITE], ["wood_floor/herringbone_parquet_diff", 2.6, Color(0.95, 0.88, 0.8)], ["wood_floor/laminate_floor_03_diff", 2.1, Color.WHITE], ["wood/wood_planks_2", 2.0, Color(1.0, 0.95, 0.9)], ["wood/warm_wood_planks", 2.2, Color(1.25, 1.15, 1.05)], ["wood/light_wood_planks_long", 2.2, Color(0.9, 0.84, 0.76)], ["wood/wood_planks", 2.2, Color(1.0, 0.93, 0.85)], ["wood_floor/wood_floor_diff", 1.9, Color(1.1, 1.05, 1.0)], ["wood/light_wood_parquet", 2.0, Color(0.92, 0.86, 0.8)]]
	var tiles := [["home/checkers", 1.5, Color(0.95, 0.94, 0.92)], ["floor_tiles_08/floor_tiles_08_diff", 1.6, Color.WHITE], ["terrazzo_tiles/terrazzo_tiles_diff", 1.6, Color(1.0, 0.97, 0.94)], ["stone_tiles/large_grey_tiles_diff", 2.2, Color(1.2, 1.2, 1.2)], ["home/orange_square_tiles", 1.8, Color(0.9, 0.72, 0.6)], ["home/concrete_tiles", 2.0, Color(1.4, 1.38, 1.32)], ["home/white_square_tiles", 2.2, Color(0.86, 0.86, 0.84)], ["home/flower_ceramic", 1.6, Color(0.95, 0.95, 0.93)], ["stone_tiles/granite_tile_diff", 2.0, Color.WHITE]]
	var walls := [Color("efe6d4"), Color("dfe6e1"), Color("e8dccb"), Color("cfdadd"), Color("ecd9c6"), Color("d5dcc4"), Color("e9e5da"), Color("e3cfc6"), Color("c6d3cf"), Color("ead9ad"), Color("b9c7c9"), Color("d9cbd3")]
	var main: Array = _pick(floors)
	var skin: Array = _pick([["flat/plaster", 2.0], ["flat/plaster", 2.0], ["home/cream-plaster", 2.6]])
	var mf := J.stuff(main[0], main[1], main[2])
	var stone := J.stuff("stone_tiles/stone_tiles_02_diff", 2.0)
	for id in h.rooms:
		var m: Dictionary = h.rooms[id]
		var c: Color = _pick(walls)
		m.wall = J.stuff(skin[0], skin[1], c)
		m.colour = c
		m.floor = mf
		match m.use:
			"kitchen":
				var f: Array = _pick(tiles) if kind != "loft" and r.randf() < 0.62 else _pick(floors)
				m.floor = J.stuff(f[0], f[1], f[2]) if kind != "loft" else mf
			"bath", "laundry":
				var f: Array = _pick(tiles)
				m.floor = J.stuff(f[0], f[1], f[2])
				m.wall = J.stuff(_pick(["home/white_square_tiles", "home/white_tiles", "home/blue_dots"]), 1.6, _pick([Color.WHITE, Color(0.85, 0.93, 0.93), Color(0.9, 0.95, 0.88)]))
				m.bare = true
			"larder":
				m.floor = J.stuff("home/orange_square_tiles", 1.6, Color(0.8, 0.62, 0.5)) if r.randf() < 0.5 else mf
			"cellar":
				m.wall = J.stuff(_pick(["brick_wall/red_brick_03_diff", "bricks/white_bricks_2", "stone_wall/" if false else "brick_wall/stacked_brick_wall_diff"]), 1.8)
				m.floor = stone
				m.bare = true
			"bedroom", "child":
				if r.randf() < 0.4:
					m.floor = J.stuff("fluffy_fabric/polar_fleece_diff", 1.0, _pick([Color(0.75, 0.72, 0.66), Color(0.55, 0.62, 0.66), Color(0.7, 0.62, 0.55)]))
	if kind == "loft":
		h.rooms["living room"].wall = h.rooms["kitchen"].wall
		h.rooms["gallery"].wall = h.rooms["kitchen"].wall
	if kind == "farm":
		h.rooms["kitchen"].beams = J.stuff("wood/wood_grain_3", 1.2, Color(0.9, 0.85, 0.8))
		h.rooms["living room"].beams = h.rooms["kitchen"].beams
	elif r.randf() < 0.25:
		h.rooms["kitchen"].beams = J.stuff("wood/wood_grain_2", 1.2)
