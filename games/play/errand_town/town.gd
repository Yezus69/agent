extends RefCounted
## Lays out the town: terraces above the sea with streets, alleys, a square, flat roofs to run over, a garden, a pier and a mole to the lighthouse rock.
## x runs along the coast, the sea lies at +z. Everything decided here comes from r, so that every seed is another town.

const Place := preload("res://kit/place.gd")
const Batch := preload("res://play/errand_town/batch.gd")
const M := "medieval_village_megakit/"
const F := "fantasy_props_megakit/"
const DEEP := 8.0  # of every row of houses
const WATER := -1.25

var g: Node3D
var p: Place
var b: Batch
var r: RandomNumberGenerator
var W := 72.0
var half := 36.0
var rows := 3
var side := 1.0  # where the mole starts: 1 the right end of the quay, -1 the left
var streets := []  # {name, z0, z1, mid, y, spots: [names]}
var blocks := []  # {z0, z1, lo, hi, parts: [{kind, x0, x1, ...}]}
var houses := []
var doors := []  # {at, out, spot, street, house, name}
var square := {}
var garden := {}
var roofs := []  # the flat ones, from the square outward
var ladders := []
var tower := {}
var pier := {}
var gates := []
var lamps := []  # places of street lamps
var panes := [[], []]  # windows: those that are lit at night, those that stay dark
var look := {}
var land
var signs := []
var sills := []  # windows a flower box fits under
var stacks := []  # tops of chimneys
var north := -44.0
var places := []  # free places before house fronts: {at, yaw, spot, street, wide}


func _init(game: Node3D, chance: RandomNumberGenerator) -> void:
	g = game
	r = chance
	p = Place.new()
	g.add_child(p)
	p.start(r, {"style": "painted"})
	b = Batch.new(p)


func one(a: Array):
	return a[r.randi() % a.size()]


func mix(a: Array) -> Array:
	for i in range(a.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var t = a[i]
		a[i] = a[j]
		a[j] = t
	return a


# ---- the plan -------------------------------------------------------------------------------------------------------
func plan(hard: float) -> void:
	side = 1.0 if r.randf() < 0.5 else -1.0
	rows = 2 if r.randf() < 0.5 - 0.3 * hard else 3
	W = (70.0 if rows == 2 else 60.0) + 4.0 * r.randi_range(0, 2)
	half = W / 2
	var up := [3.0, 3.0] if r.randf() < 0.5 else ([0.0, 3.0] if r.randf() < 0.5 else [3.0, 0.0])
	if rows == 2:
		up = [3.0 if r.randf() < 0.7 else 0.0, 0.0]
	var z := 0.0
	var y := 0.0
	var wide := [8.5, 7.5, 5.5]
	for i in rows:
		streets.append({"name": ["quay", "high street", "upper lane"][i], "z0": z, "z1": z - wide[i], "mid": z - wide[i] / 2, "y": y, "spots": []})
		z -= wide[i]
		if i < rows - 1:
			blocks.append({"z0": z, "z1": z - DEEP, "lo": y, "hi": y + up[i], "at": i, "parts": []})
			y += up[i]
		else:
			blocks.append({"z0": z, "z1": z - DEEP, "lo": y, "hi": y, "at": i, "parts": [], "last": true})
		z -= DEEP
	north = z
	var stone: String = one(["cobblestones/cobblestone_floor_08_diff_painted", "cobblestones/cobblestone_floor_08_diff_painted *#d8bc98", "cobblestones/mossy_cobblestone_diff_painted *#c8ccd0", "stone_tiles/stone_tiles_02_diff_painted"])
	look = {
		"street": stone,
		"square": one(["paving/patterned_brick_floor_02_diff_painted", "stone_tiles/grey_cartago_02_diff_painted", "paving/herringbone_concrete_tile_diff_painted *#d8b8a0", "paving/square_brick_paving_diff_painted"]),
		"wall": one(["stone_wall/rustic_stone_wall_02_diff_painted *#d8d0c8", "stone_wall/rough_block_wall_diff_painted *#c8c8cc", "stone_wall/stone_wall_diff_painted *#c0b8b0"]),
		"plaster": mix([Color("#fff6e4"), Color("#ffd9a0"), Color("#ffb8a0"), Color("#b8d8f0"), Color("#c8e8c0"), Color("#ffe88c"), Color("#f4f0ff")]).slice(0, 4),
		"tiles": one([Color("#ffffff"), Color("#8c9cc4"), Color("#ff9a78"), Color("#9cc0a0"), Color("#c0a8a0")]),
		"wear": mix([Color("#ffffff"), Color("#5c90c8"), Color("#6cb088"), Color("#d86858"), Color("#e8c058"), Color("#48606c")]).slice(0, 4),
		"wood": one([Color("#ffffff"), Color("#c8a890"), Color("#a89890")]),
	}
	look.tiles2 = look.tiles.lerp(one([Color("#ffffff"), Color("#b08878"), Color("#a0a0b0")]), 0.5)
	var where: int = r.randi_range(0, rows - 2) if rows == 3 else 0
	for k in blocks.size():
		_cut(blocks[k], k == where)


## Cuts a row into houses, alleys, and in one of them the market square.
func _cut(k: Dictionary, with_square: bool) -> void:
	if k.has("last"):  # the last row stands before the hill: houses and a garden with a wall
		var wide := 12.0
		var a: float = 2.0 * r.randi_range(3, int((W - wide) / 2) - 3)
		if W - wide - a < 6:
			a = W - wide - 6
		_houses(k, -half, -half + a, false)
		k.parts.append({"kind": "garden", "x0": -half + a, "x1": -half + a + wide})
		_houses(k, -half + a + wide, half, false)
		return
	if not with_square:
		_houses(k, -half, half, true)
		return
	var wide: float = one([20.0, 22.0, 24.0])
	var flat: float = one([24.0, 26.0, 28.0, 30.0])
	var other := W - wide - flat
	var left := r.randf() < 0.5
	if left:  # the flat roofs lie to the left of the square
		_flat(k, -half, -half + flat, true)
		k.parts.append({"kind": "square", "x0": -half + flat, "x1": -half + flat + wide})
		_houses(k, -half + flat + wide, half, true)
	else:
		_houses(k, -half, -half + other, true)
		k.parts.append({"kind": "square", "x0": -half + other, "x1": -half + other + wide})
		_flat(k, half - flat, half, false)


func _houses(k: Dictionary, x0: float, x1: float, alleys: bool) -> void:
	var long := x1 - x0
	if long < 3.9:
		return
	var gaps := []
	if alleys:
		gaps = [4.0] if long < 26 else [3.0, 3.0]
	var n := int(roundf((long - gaps.reduce(func(a, v): return a + v, 0.0)) / 2.0))
	var list := []
	while n > 0:
		var c: int = n if n in [2, 3, 4] else (3 if n == 5 and r.randf() < 0.5 else (2 if n == 5 else (3 if n == 6 else one([3, 4, 4, 3]))))
		if n - c == 1:
			c -= 1
		list.append({"kind": "house", "w": c * 2.0})
		n -= c
	mix(list)
	for i in gaps.size():
		var at := clampi(roundi(list.size() * (i + 1.0) / (gaps.size() + 1.0)) + i, 1, maxi(1, list.size() - (0 if long > 12 else 0)))
		list.insert(mini(at, list.size()), {"kind": "alley", "w": gaps[i]})
	var x := x0
	for q in list:
		q.x0 = x
		q.x1 = x + q.w
		x += q.w
		k.parts.append(q)
	if absf(x - x1) > 0.1:
		push_error("town: a row does not fit %s %s" % [x, x1])


## A row of houses with flat roofs, one jump apart. from_right: the square lies at x1.
func _flat(k: Dictionary, x0: float, x1: float, from_right: bool) -> void:
	var long := x1 - x0
	var got := []
	var gap := 2.0
	for t in 80:
		var n := r.randi_range(3, 4)
		var ws := range(n).map(func(_i): return one([6.0, 6.0, 8.0]))
		gap = (long - ws.reduce(func(a, v): return a + v, 0.0)) / n
		if gap >= 1.7 and gap <= 2.6:
			got = ws
			break
	if got.is_empty():
		var n := int(long / 8.0)
		got = range(n).map(func(_i): return 6.0)
		gap = (long - 6.0 * n) / n
	var x := x1 if from_right else x0
	var s := -1.0 if from_right else 1.0
	for w in got:
		var a: float = x + s * w
		k.parts.append({"kind": "house", "w": w, "flat": true, "x0": minf(x, a), "x1": maxf(x, a), "high": 0.0 if roofs.is_empty() else one([0.0, 0.5, 0.9])})
		roofs.append(k.parts[-1])
		x = a
		a = x + s * gap
		k.parts.append({"kind": "alley", "w": gap, "x0": minf(x, a), "x1": maxf(x, a), "slit": true})
		x = a
	k.parts[-1].last = true


# ---- everything is built -------------------------------------------------------------------------------------------
func build() -> void:
	_land()
	_streets()
	for k in blocks:
		k.parts.sort_custom(func(a, c): return a.x0 < c.x0)
		for i in k.parts.size():
			var q: Dictionary = k.parts[i]
			q.k = k
			match q.kind:
				"house":
					_plan_house(k, q)
				"alley":
					_alley(k, q)
				"square":
					_square(k, q)
				"garden":
					_garden(k, q)
	for k in blocks:
		for i in k.parts.size():
			if k.parts[i].kind == "house":
				_house(k, k.parts[i], k.parts[i - 1] if i > 0 else {}, k.parts[i + 1] if i < k.parts.size() - 1 else {})
	_doors()
	_roofway()
	_ends()
	_pier()
	_mole()
	_tower()


func _hill(x: float, z: float) -> float:
	var top: float = streets[-1].y
	var out := maxf(absf(x) - half - 3.0, 0.0)
	var bay: float = smoothstep(half + 1.0, half + 7.0, x * side) * 17.0  # beside the mole the sea reaches further in
	var sea := smoothstep(2.0 - bay, 14.0 - bay, z)
	var n: float = _noise.get_noise_2d(x, z)
	if out <= 0.0 and z > north - 1.5 and z < 1.0:
		return -1.6
	if z >= 1.0 and out <= 0.0:
		return -5.2 + 0.6 * n
	var inland := maxf(north - z, 0.0)
	var h := top - 0.4 + 0.42 * inland + 9.0 * n * smoothstep(4.0, 26.0, inland + out)
	if z > north:  # beside the town: down to the beach
		var t := clampf((z - north) / absf(north), 0.0, 1.0)
		h = lerpf(top, 0.5, t) + 0.28 * out * (1.0 - 0.8 * t) + 6.0 * n * smoothstep(0.0, 18.0, out)
	var g: Dictionary = streets[1]  # level where the road leaves the gate
	h = lerpf(h, g.y - 0.04 + 0.05 * maxf(out - 9.0, 0.0), (1.0 - smoothstep(0.0, 6.0, absf(z - g.mid) - 2.8)) * (1.0 - smoothstep(13.0, 36.0, out)))
	return lerpf(h, -5.2, sea)


var _noise := FastNoiseLite.new()


func _land() -> void:
	_noise.seed = r.randi() % 100000
	_noise.frequency = 0.022
	_noise.fractal_octaves = 3
	tower.at = Vector3(side * (half + 25.0 + r.randf_range(-2, 4)), 0.6, r.randf_range(12.0, 23.0))
	var far := (absf(tower.at.x) + 34.0) * 2.0
	land = Place.Land.new(p, {"wide": ceilf(far / 4.0) * 4.0, "deep": 200.0, "step": 2.0, "height": func(x: float, z: float) -> float:
		var h := _hill(x, z)
		var d := Vector2(x - tower.at.x, z - tower.at.z).length()
		if d < 24.0:
			h = maxf(h, lerpf(0.55, -5.2, smoothstep(9.5, 17.0, d + 2.5 * _noise.get_noise_2d(x * 3.0, z * 3.0))))
		return h})
	for j in int(land.deep):  # no trees and no grass in the town
		var z: float = j + 0.5 - land.deep / 2
		if z > north - 2.5 and z < 6.0:
			for i in int(land.wide):
				if absf(i + 0.5 - land.wide / 2) < half + 2.5:
					land.busy[j * int(land.wide) + i] = 3
	land.claim(tower.at.x, tower.at.z, 8.5, 1)
	for e in [-1.0, 1.0]:
		for i in 30:
			land.claim(e * (half + 5.0 + i * 1.5), streets[1].mid - 6.0 * smoothstep(8.0, 30.0, i) + 1.6 * sin(i * 0.35), 2.1, 1)
	land.sea(WATER)
	land.raise({"flat": "leafy grass", "steep": "rock cliff", "path": "dirt", "shore": "sand", "top": "snow", "root": Color(0.12, 0.2, 0.05), "tip": Color(0.5, 0.64, 0.22), "tint": Color(0.95, 1.05, 0.75), "tint2": Color(1.05, 1.0, 0.7)})
	land.scatter(["tree"], 420, {"tall": Vector2(5, 10), "woods": 0.45, "above": 2.0, "kinds": 3, "solid": "none"})
	land.scatter(["rock"], 90, {"tall": Vector2(0.5, 2.0), "solid": "none"})
	land.scatter(["bush"], 160, {"tall": Vector2(0.5, 1.1), "solid": "none", "apart": 0.0, "woods": 0.4})
	land.grass(9000)


func _streets() -> void:
	for i in streets.size():
		var s: Dictionary = streets[i]
		var cz: float = (s.z0 + s.z1) / 2
		p.box(Vector3(0, s.y - 2.0, cz), Vector3(W + 4.0, 2.0, s.z0 - s.z1), look.street, 0.0, "b")
		if i > 0:  # kerbs along the houses
			for z in [s.z0 - 0.2, s.z1 + 0.2]:
				p.box(Vector3(0, s.y, z), Vector3(W + 4.0, 0.08, 0.4), look.wall, 0.0, "b", false)
		var n := int(W / 10.0)
		for k in n + 1:
			var x := -half + 3.0 + (W - 6.0) * k / n
			var name_ := "%s %d" % [s.name, k + 1]
			p.spot(name_, Vector3(x, s.y, s.mid), 2.2)
			if k:
				p.road("%s %d" % [s.name, k], name_)
			s.spots.append(name_)
	# the quay wall and its edge stone
	p.box(Vector3(0, -5.5, -0.5), Vector3(W + 4.0, 5.5, 1.0), look.wall, 0.0, "bf")
	p.box(Vector3(0, 0.0, -0.35), Vector3(W + 4.0, 0.16, 0.7), "stone_tiles/large_grey_tiles_diff_painted", 0.0, "b", false)


## The nearest spot of a street to x.
func along(i: int, x: float) -> String:
	var s: Dictionary = streets[i]
	var best: String = s.spots[0]
	for n in s.spots:
		if absf(p.spots[n].at.x - x) < absf(p.spots[best].at.x - x):
			best = n
	return best


## Joins a spot to the one or two spots of a street beside it.
func join(name_: String, i: int, x: float, how := "walk") -> void:
	var s: Dictionary = streets[i]
	var some: Array = s.spots.duplicate()
	some.sort_custom(func(a, c): return absf(p.spots[a].at.x - x) < absf(p.spots[c].at.x - x))
	p.road(name_, some[0], how)
	if absf(p.spots[some[0]].at.x - x) > 1.5:
		p.road(name_, some[1], how)


func _alley(k: Dictionary, q: Dictionary) -> void:
	var c: float = (q.x0 + q.x1) / 2
	var w: float = q.x1 - q.x0
	var i: int = k.at
	var a := "alley %d %d foot" % [i, roundi(c)]
	var z := "alley %d %d head" % [i, roundi(c)]
	if not q.has("slit") or q.has("last"):  # few spots, the teacher asks for its way at every turn
		p.spot(a, Vector3(c, k.lo, k.z0 + 0.8), 1.1)
		p.spot(z, Vector3(c, k.hi, k.z1 - 0.8), 1.1)
		p.road(a, z)
		join(a, i, c)
		join(z, i + 1, c)
	q.foot = a
	q.head = z
	if not q.has("slit"):
		signs.append([streets[i].name, Vector3(q.x0 - 0.9, k.lo + 2.55, k.z0 + 0.16), PI])
		signs.append([streets[i + 1].name, Vector3(q.x1 + 0.9, k.hi + 2.55, k.z1 - 0.16), 0.0])
	if k.hi > k.lo:
		p.box(Vector3(c, k.lo - 1.0, k.z0 - 0.5), Vector3(w, 1.0, 1.0), look.street, 0.0, "b")
		p.stairs(Vector3(c, k.lo, k.z0 - 1.0), Vector3(c, k.hi, k.z1 + 0.6), w, look.wall)
		p.box(Vector3(c, k.hi - 2.0, k.z1 + 0.3), Vector3(w, 2.0, 0.6), look.street, 0.0, "b")
	else:
		p.box(Vector3(c, k.lo - 1.0, (k.z0 + k.z1) / 2), Vector3(w, 1.0, DEEP), look.street, 0.0, "b")


# ---- houses ----------------------------------------------------------------------------------------------------------
func _plan_house(k: Dictionary, q: Dictionary) -> void:
	var flat: bool = q.get("flat", false)
	q.base = k.lo
	q.levels = roundi((k.hi - k.lo) / 3.0) + (1 if flat else r.randi_range(1, 2))
	if k.has("last"):
		q.levels = r.randi_range(1, 2)
	if flat:
		q.levels = roundi((k.hi - k.lo) / 3.0) + 1
	q.top = q.base + 3.0 * q.levels + q.get("high", 0.0)
	q.c = Vector3((q.x0 + q.x1) / 2, q.base, (k.z0 + k.z1) / 2)
	q.plaster = one(look.plaster)
	q.wear = one(look.wear)
	q.stone = r.randf() < 0.4  # its lowest floor is of brick
	q.tiles = one([look.tiles, look.tiles2])
	q.south = k.has("last") or r.randf() < 0.55  # where its front door is
	q.no = houses.size()
	houses.append(q)


func _house(k: Dictionary, q: Dictionary, left: Dictionary, right: Dictionary) -> void:
	var paint := {"MI_Plaster": q.plaster, "MI_WoodTrim": look.wood, "MI_WoodTrim_Wear": q.wear, "MI_RoundTiles": q.tiles}
	var w: float = q.x1 - q.x0
	var n := roundi(w / 2)
	var up := roundi((k.hi - k.lo) / 3.0)
	var body := Vector3(w, 3.0 * q.levels + q.get("high", 0.0) + 1.0, DEEP)
	p.block(q.c - Vector3(0, 1, 0), body)
	q.windows = []
	for f in 4:  # south, north, west, east
		var yaw: float = [PI, 0.0, PI / 2, -PI / 2][f]
		var next: Dictionary = [{}, {}, left, right][f]
		var cells := n if f < 2 else 4
		var first := 0
		if f == 1:
			first = up if not k.has("last") else 0
		var door := -1
		if (f == 0) == q.south and f < 2:
			door = r.randi_range(0, n - 1)
		for s in range(first, q.levels):
			if f >= 2 and next.get("kind", "") == "house" and next.top > q.base + 3.0 * s + 1.5:
				continue
			for i in cells:
				var along_ := -cells + 1.0 + 2.0 * i
				var t := Transform3D(Basis(Vector3.UP, yaw), q.c + Vector3(0, 3.0 * s, 0)) * Transform3D(Basis(), Vector3(along_, 0, -(DEEP / 2 if f < 2 else w / 2)))
				var brick: bool = q.stone and s == 0
				var kind := "wall_unevenbrick_" if brick else "wall_plaster_"
				var luck := r.randf()
				if s == first and i == door:
					b.add(M + kind + "door_flat", t, paint)
					b.add(M + "doorframe_flat_wooddark", t, paint)
					b.add(M + ["door_1_flat", "door_4_flat", "door_8_flat"][q.no % 3], t * Transform3D(Basis(), Vector3(0.53, 0, 0.02)), paint)
					q.door = t
					q.door_floor = s
				elif f < 2 and luck < 0.72 or f >= 2 and luck < 0.3:
					var round_: bool = (q.no + s) % 3 == 0
					if round_:
						b.add(M + kind + "window_thin_round", t, paint)
						b.add(M + "window_thin_round1", t * Transform3D(Basis(), Vector3(0, 1.02, 0)), paint)
					else:
						b.add(M + kind + "window_wide_flat", t, paint)
						b.add(M + "window_wide_flat1", t * Transform3D(Basis(), Vector3(0, 0.94, 0)), paint)
						if f < 2 and (q.no + i) % 2 == 1 or s > first and f < 2 and (q.no + i) % 2 == 1:
							sills.append(t)
						if f < 2 and (q.no + i) % 2 == 0:
							b.add(M + "windowshutters_wide_flat_open", t * Transform3D(Basis(), Vector3(0, 1.09, -0.36)), paint)
					panes[0 if r.randf() < 0.6 else 1].append(t * Transform3D(Basis(Vector3.UP, PI), Vector3(0, 1.75, 0.22)))
				else:
					b.add(M + ("wall_plaster_woodgrid" if luck > 0.88 and not brick else kind + "straight"), t, paint)
	for x in [q.x0, q.x1]:
		for z in [k.z0, k.z1]:
			for s in range(up if z == k.z1 and not k.has("last") else 0, q.levels):
				b.add(M + "corner_exterior_wood", Transform3D(Basis(), Vector3(x, q.base + 3.0 * s, z)), paint)
	if q.get("flat", false):
		_flat_roof(k, q)
		return
	var t := Transform3D(Basis(), q.c + Vector3(0, 3.0 * q.levels, 0))
	b.add(M + "roof_roundtiles_%dx8" % roundi(w), t * Transform3D(Basis(), -Vector3(0, 0.52 if w < 5 else 0.78, 0)), paint)
	for e in [0.0, PI]:
		b.add(M + "roof_front_brick%d" % roundi(w), t * Transform3D(Basis(Vector3.UP, e), Vector3.ZERO) * Transform3D(Basis(), Vector3(0, 0, -DEEP / 2)), paint)
	var high := {4: 3.4, 6: 4.7, 8: 5.7}[roundi(w)] as float
	var s := ConvexPolygonShape3D.new()
	s.points = PackedVector3Array([Vector3(-w / 2 - 0.9, -0.5, -DEEP / 2 - 0.8), Vector3(w / 2 + 0.9, -0.5, -DEEP / 2 - 0.8), Vector3(0, high, -DEEP / 2 - 0.8), Vector3(-w / 2 - 0.9, -0.5, DEEP / 2 + 0.8), Vector3(w / 2 + 0.9, -0.5, DEEP / 2 + 0.8), Vector3(0, high, DEEP / 2 + 0.8)])
	p.shape(s, t)
	if r.randf() < 0.75:
		var ch := t * Transform3D(Basis(Vector3.UP, PI / 2 * r.randi_range(0, 3)), Vector3(one([-1.0, 1.0]) * w * 0.22, high * 0.42, r.randf_range(-2.5, 2.5)))
		b.add(M + one(["prop_chimney", "prop_chimney2"]), ch, paint)
		stacks.append(ch.origin + Vector3(0, 2.6, 0))
	if r.randf() < 0.3:
		var f: float = PI if q.south else 0.0
		b.add(M + one(["prop_vine1", "prop_vine2", "prop_vine4"]), Transform3D(Basis(Vector3.UP, f), q.c + Vector3(0, 0.2 + 3.0 * (0 if q.south else up), 0)) * Transform3D(Basis(), Vector3(r.randf_range(-w / 2 + 1, w / 2 - 1), 1.4, -DEEP / 2 - 0.12)))


func _flat_roof(k: Dictionary, q: Dictionary) -> void:
	var w: float = q.x1 - q.x0
	var y: float = q.base + 3.0 * q.levels
	var high: float = q.get("high", 0.0)
	var deck: String = one(["planks/weathered_brown_planks_diff_painted", "paving/brick_floor_diff_painted", "stone_tiles/sandstone_cracks_diff_painted"])
	p.box(Vector3(q.c.x, y - 0.1, q.c.z), Vector3(w + 0.3, high + 0.1, DEEP + 0.3), "planks/brown_planks_05_diff_painted", 0.0, "bt", false)
	p.box(Vector3(q.c.x, y + high - 0.02, q.c.z), Vector3(w + 0.3, 0.02, DEEP + 0.3), deck, 0.0, "b", false)
	for z in [k.z0, k.z1]:  # a low wall toward the streets
		p.box(Vector3(q.c.x, y + high, z), Vector3(w + 0.3, 0.75, 0.24), "plaster *" + "#" + q.plaster.to_html(false), 0.0, "b")
		p.box(Vector3(q.c.x, y + high + 0.75, z), Vector3(w + 0.4, 0.08, 0.34), "planks/brown_planks_05_diff_painted", 0.0, "", false)
	q.y = y + high


func _doors() -> void:
	for q in houses:
		if not q.has("door"):
			continue
		var k: Dictionary = q.k
		var i: int = k.at if q.south else k.at + 1
		var out: Vector3 = q.door.basis * Vector3(0, 0, -1)
		var at: Vector3 = q.door.origin
		var name_ := along(i, at.x)
		doors.append({"at": at, "out": out, "yaw": q.door.basis.get_euler().y, "spot": name_, "street": i, "house": q, "name": ""})
		# room before the rest of the front for somebody's stall
		var w: float = q.x1 - q.x0
		var x: float = q.x0 + 1.3 if at.x > q.c.x else q.x1 - 1.3
		if absf(x - at.x) > 2.0 and w >= 6.0:
			places.append({"at": Vector3(x, at.y, at.z) + out * 0.7, "yaw": doors[-1].yaw, "out": out, "street": i, "house": q, "wide": 2.4})


# ---- the square, the garden ---------------------------------------------------------------------------------------------
func _square(k: Dictionary, q: Dictionary) -> void:
	var c := Vector3((q.x0 + q.x1) / 2, k.lo, (k.z0 + k.z1) / 2)
	var w: float = q.x1 - q.x0
	square = {"c": c, "x0": q.x0, "x1": q.x1, "z0": k.z0, "z1": k.z1, "y": k.lo, "hi": k.hi, "street": k.at}
	p.box(Vector3(c.x, k.lo - 1.0, c.z), Vector3(w, 1.03, DEEP), look.square, 0.0, "b")
	var names := []
	var e: float = 1.0 if roofs[0].x0 < c.x else -1.0  # away from the ladder
	var x0: float = q.x0 + (6.6 if k.hi > k.lo and e < 0.0 else 1.9)  # not on the broad steps, not in the ladder's niche
	var x1: float = q.x1 - (6.6 if k.hi > k.lo and e > 0.0 else 1.9)
	for i in 3:  # along the street, before the fountain
		var n := "square %d" % (i + 1)
		p.spot(n, Vector3(lerpf(x0, x1, i / 2.0), k.lo, k.z0 - 1.0), 1.5)
		join(n, k.at, p.spots[n].at.x)
		if i:
			p.road(names[-1], n)
		names.append(n)
	for i in [0, 2]:  # and beside the fountain to the stalls at the back
		var n := "square in %d" % (i + 1)
		p.spot(n, Vector3(p.spots[names[i]].at.x, k.lo, k.z1 + 2.7), 1.5)
		p.road(names[i], n)
	square.spots = names
	if k.hi > k.lo:  # broad steps up to the next street at one end, a wall with a railing along the rest
		var x: float = c.x + e * (w / 2 - 2.6)
		var wide := 4.0
		p.stairs(Vector3(x, k.lo, k.z0 - 1.2), Vector3(x, k.hi, k.z1 + 0.6), wide, look.wall)
		p.box(Vector3(x, k.hi - 2.0, k.z1 + 0.3), Vector3(wide, 2.0, 0.6), look.street, 0.0, "b")
		p.railing([Vector3(x - e * (wide / 2), k.lo, k.z0 - 1.2), Vector3(x - e * (wide / 2), k.hi, k.z1 + 0.6)], look.wall, "wall", 0.8)
		p.box(Vector3(c.x, k.lo - 0.5, k.z1 + 0.15), Vector3(w, 3.5, 0.5), look.wall, 0.0, "bf")
		var a := Vector3(minf(x - e * wide / 2, c.x - e * w / 2), k.hi, k.z1 + 0.1)
		p.railing([a, Vector3(maxf(x - e * wide / 2, c.x - e * w / 2), k.hi, k.z1 + 0.1)], look.wall, "wall", 0.85)
		p.spot("square steps foot", Vector3(x, k.lo, k.z0 - 0.4), 1.2)
		p.spot("square steps head", Vector3(x, k.hi, k.z1 - 0.8), 1.2)
		p.road("square steps foot", "square steps head")
		join("square steps foot", k.at, x)
		join("square steps head", k.at + 1, x)
		p.road("square steps foot", names[2 if e > 0 else 0])
		square.steps = x
	else:
		for i in [0, 2]:
			var n := "square back %d" % (i + 1)
			p.spot(n, Vector3(p.spots[names[i]].at.x, k.lo, k.z1 + 0.2), 1.4)
			p.road("square in %d" % (i + 1), n)
			join(n, k.at + 1, p.spots[n].at.x)


func _garden(k: Dictionary, q: Dictionary) -> void:
	var c := Vector3((q.x0 + q.x1) / 2, k.lo, (k.z0 + k.z1) / 2)
	var w: float = q.x1 - q.x0
	garden = {"c": c, "x0": q.x0, "x1": q.x1, "z0": k.z0, "z1": k.z1, "y": k.lo, "street": k.at}
	p.box(Vector3(c.x, k.lo - 1.5, c.z), Vector3(w, 1.52, DEEP), "grass/grass_path_2_diff_painted", 0.0, "b")
	var gate: float = c.x + one([-1.0, 1.0]) * (w / 2 - 2.2)
	garden.gate = Vector3(gate, k.lo, k.z0)
	for part in [[q.x0, gate - 0.9], [gate + 0.9, q.x1]]:
		p.box(Vector3((part[0] + part[1]) / 2, k.lo, k.z0 - 0.15), Vector3(part[1] - part[0], 1.05, 0.34), look.wall, 0.0, "b")
		p.box(Vector3((part[0] + part[1]) / 2, k.lo + 1.05, k.z0 - 0.15), Vector3(part[1] - part[0] + 0.1, 0.1, 0.46), "stone_tiles/large_grey_tiles_diff_painted", 0.0, "b", false)
	for x in [gate - 1.05, gate + 1.05]:
		p.box(Vector3(x, k.lo, k.z0 - 0.15), Vector3(0.5, 1.7, 0.5), look.wall, 0.0, "b")
	p.box(Vector3(c.x, k.lo, k.z1 + 0.15), Vector3(w, 2.2, 0.35), look.wall, 0.0, "b")
	p.spot("garden gate", Vector3(gate, k.lo, k.z0 + 0.9), 1.1)
	p.spot("garden", Vector3(gate, k.lo, c.z + 1.0), 1.4)
	var far := Vector3(2 * c.x - gate, k.lo, c.z - 1.0)
	p.spot("garden end", far, 1.4)
	join("garden gate", k.at, gate)
	p.road("garden gate", "garden")
	p.road("garden", "garden end")
	garden.far = far


# ---- over the roofs ----------------------------------------------------------------------------------------------------------
func _roofway() -> void:
	var out := 1.0 if roofs[0].x0 < square.c.x else -1.0  # toward the square
	var last := ""
	for i in roofs.size():
		var q: Dictionary = roofs[i]
		var z: float = q.c.z + r.randf_range(-1.4, 1.4)
		q.z = z
		var near_ := Vector3(q.c.x + out * ((q.x1 - q.x0) / 2 - 0.7), q.y, z)
		var far_ := Vector3(q.c.x - out * ((q.x1 - q.x0) / 2 - 0.7), q.y, z)
		var a := "roof %d near" % (i + 1)
		var c := "roof %d far" % (i + 1)
		p.spot(a, near_, 0.9)
		p.spot(c, far_, 0.9)
		p.road(a, c)
		if last:
			p.road(last, a, "jump")
		last = c
		q.near = a
		q.far = c
	for i in range(1, roofs.size()):  # both edges of a gap at the same z
		var u: Dictionary = roofs[i - 1]
		var v: Dictionary = roofs[i]
		p.spots[u.far].at.z = v.z
	# up from the square
	var a: Dictionary = roofs[0]
	var wall: float = a.x1 if out > 0 else a.x0
	_ladder("square ladder", Vector3(wall, square.y, a.z), Vector3(out, 0, 0), a.y - square.y, a.near)
	p.road("square ladder", square.spots[0 if out > 0 else 2])
	p.road("square ladder", "square in %d" % (1 if out > 0 else 3))
	# and at the far end
	var c: Dictionary = roofs[-1]
	var end: float = c.x0 if out > 0 else c.x1
	var k: Dictionary = c.k
	var i: int = k.parts.find(c)
	var alley: Dictionary = k.parts[i - 1 if out > 0 else i + 1] if (i > 0 if out > 0 else i < k.parts.size() - 1) else {}
	if alley.get("kind", "") == "alley":
		var up: bool = k.hi > k.lo
		var z: float = k.z1 + 0.35 if up else c.c.z
		_ladder("back ladder", Vector3(end, k.hi, z), Vector3(-out, 0, 0), c.y - k.hi, c.far)
		p.road("back ladder", alley.head)
		p.road("back ladder", alley.foot)


## A ladder at a wall, from its foot up to a spot on a roof.
func _ladder(name_: String, foot: Vector3, out: Vector3, high: float, to: String) -> void:
	p.ladder(foot, high, out, "planks/weathered_brown_planks_diff_painted")
	for e in [-1.0, 1.0]:  # it stands in a niche: the body would else cling to the ladder's side and find no top there
		var at := foot + out * 0.32 + Vector3(0, 0, 0.55 * e)
		p.box(at - Vector3(0, 1.0, 0), Vector3(0.64, high + 0.9, 0.34), look.wall, 0.0, "b")
		p.box(at + Vector3(0, high - 0.1, 0), Vector3(0.72, 0.1, 0.42), "stone_tiles/large_grey_tiles_diff_painted")
	p.box(foot + out * 0.23 + Vector3(0, high - 0.12, 0), Vector3(0.5, 0.12, 0.8), "planks/weathered_brown_planks_diff_painted")  # a landing board: from the rungs the edge of the roof is out of reach
	var head := foot - out * 0.75 + Vector3(0, high, 0)
	ladders.append({"foot": foot, "out": out, "high": high, "name": name_, "head": head})
	p.spot(name_, foot + out * 1.35, 0.8)  # a step before it, so that the way down points away from the wall
	if p.spots[to].at.distance_to(head) < 1.3:  # one place, not two on the same spot
		p.road(name_, to, "climb")
		return
	p.spot(name_ + " top", head, 0.8)
	p.road(name_, name_ + " top", "climb")
	p.road(name_ + " top", to)


# ---- where the town ends --------------------------------------------------------------------------------------------------------
func _ends() -> void:
	for e in [-1.0, 1.0]:
		for k in blocks:  # walls beside the last houses and stairs
			p.box(Vector3(e * (half + 0.36), -3.0, (k.z0 + k.z1) / 2), Vector3(0.7, k.hi + 3.0 + 1.1, DEEP + 0.4), look.wall, 0.0, "b")
			p.box(Vector3(e * (half + 0.36), k.hi + 1.1, (k.z0 + k.z1) / 2), Vector3(0.85, 0.12, DEEP + 0.4), "stone_tiles/large_grey_tiles_diff_painted", 0.0, "b", false)
		for i in streets.size():
			var s: Dictionary = streets[i]
			var x: float = e * (half + 1.0)
			if i == 0 and e == side:
				continue
			if i == 1:  # the way out of the town, for wagons
				var h: float = s.y
				x = e * (half + 1.75)  # clear of the alleys at the very end
				for z in [s.z0 + 0.4, s.z1 - 0.4]:
					p.box(Vector3(x, h - 1.0, z), Vector3(3.4, 8.2, 1.7), look.wall, 0.0, "b")
				p.box(Vector3(x, h + 4.0, s.mid), Vector3(3.4, 3.2, s.z0 - s.z1), look.wall)
				p.box(Vector3(e * (half + 5.2), h - 2.0, s.mid), Vector3(6.4, 2.0, s.z0 - s.z1), look.street, 0.0, "b", false)
				for j in 5:
					p.box(Vector3(x, h + 7.2, s.z0 - 0.4 - j * (s.z0 - s.z1 - 0.8) / 4.0), Vector3(3.6, 0.8, 0.95), look.wall, 0.0, "b", false)
				p.block(Vector3(x + e * 0.9, h, s.mid), Vector3(0.6, 4.0, s.z0 - s.z1))
				gates.append(Vector3(x, h, s.mid))
			else:
				p.box(Vector3(x, s.y - 1.0, (s.z0 + s.z1) / 2), Vector3(0.8, 4.4 if i else 3.6, s.z0 - s.z1), look.wall, 0.0, "b")


func _pier() -> void:
	var x := -side * half * r.randf_range(0.15, 0.7)
	var long := r.randf_range(12.0, 17.0)
	pier = {"x": x, "long": long, "end": Vector3(x, 0.12, long - 1.6)}
	var s := "planks/weathered_brown_planks_diff_painted"
	p.box(Vector3(x, -0.12, long / 2 - 0.2), Vector3(3.2, 0.24, long + 0.4), s)
	for z in range(1, int(long), 3):
		for e in [-1.0, 1.0]:
			p.turned(Vector3(x + e * 1.55, -5.0, z), [[0.16, 0.0], [0.16, 5.9], [0.12, 6.0]], s, 8, false)
			p.block(Vector3(x + e * 1.55, 0, z), Vector3(0.3, 1.0, 0.3))
	for i in int(long / 0.55):
		p.box(Vector3(x, 0.12, i * 0.55), Vector3(3.3, 0.03, 0.5), s, r.randf_range(-0.012, 0.012), "b", false)
	p.spot("pier foot", Vector3(x, 0.1, -0.9), 1.4)
	p.spot("pier middle", Vector3(x, 0.14, long / 2), 1.4)
	p.spot("pier end", pier.end, 1.4)
	join("pier foot", 0, x)
	p.road("pier foot", "pier middle")
	p.road("pier middle", "pier end")
	# steps out of the water, on both sides of the harbour
	pier.steps = []
	for e in [-1.0, 1.0]:
		var sx: float = x + e * 5.4
		if absf(sx) > half - 3.0:
			continue
		p.stairs(Vector3(sx, -2.6, 4.6), Vector3(sx, 0.0, -0.1), 2.6, look.wall)
		var n := "water steps %d" % (pier.steps.size() + 1)
		p.spot(n + " low", Vector3(sx, -2.1, 4.2), 1.6)
		p.spot(n, Vector3(sx, 0, -1.2), 1.2)
		p.road(n + " low", n)
		join(n, 0, sx)
		pier.steps.append(n)
	# afloat
	for q in [["pier water west", Vector3(x - 5.0, -2.4, 7.0)], ["pier water east", Vector3(x + 5.0, -2.4, 7.0)]]:
		p.spot(q[0], q[1], 2.5)
		for n in pier.steps:
			if (p.spots[n].at.x < x) == (q[1].x < x) or pier.steps.size() == 1:
				p.road(q[0], n + " low", "swim")
		p.road("pier middle", q[0], "drop", Callable(), false)


## The causeway out to the lighthouse rock.
func _mole() -> void:
	var to: Vector3 = tower.at
	var line := [Vector3(side * (half - 1.0), 0, -4.2), Vector3(side * (half + 9.0), 0, -3.4)]
	line.append(line[1].lerp(Vector3(to.x, 0, to.z), 0.45) + Vector3(0, 0, -2.5))
	var last: Vector3 = (line[2] - Vector3(to.x, 0, to.z)).normalized()
	line.append(Vector3(to.x, 0, to.z) + last * 7.6)
	var top := 0.62
	for i in line.size():
		line[i].y = 0.0 if i == 0 else top
	for i in line.size() - 1:
		var u: Vector3 = line[i]
		var v: Vector3 = line[i + 1]
		var d := (v - u)
		var yaw := atan2(d.x, d.z)
		var c := (u + v) / 2
		var long := Vector2(d.x, d.z).length()
		if i == 0:
			p.stairs(Vector3(u.x + side * 2.2, 0, u.z), Vector3(u.x + side * 4.4, top, u.z), 4.4, look.wall)
			p.box(Vector3(u.x + side * 1.2, -3.0, u.z), Vector3(4.4, 3.0, 8.0), look.street, 0.0, "b")
			u = Vector3(u.x + side * 4.2, top, u.z)
			c = (u + v) / 2
			long = u.distance_to(v)
			yaw = atan2(v.x - u.x, v.z - u.z)
		p.box(Vector3(c.x, -5.5, c.z), Vector3(4.6, 5.5 + top, long + 1.8), look.wall, yaw, "b")
		p.box(Vector3(c.x, top, c.z), Vector3(4.0, 0.03, long + 1.6), look.street, yaw, "b", false)
		for e in [-1.0, 1.0]:
			var o: Vector3 = Vector3(cos(yaw), 0, -sin(yaw)) * e * 2.15
			p.box(Vector3(c.x, top, c.z) + o, Vector3(0.36, 0.42, long + 1.4), look.wall, yaw, "b")
		var name_ := "mole %d" % (i + 1)
		p.spot(name_, Vector3(u.x, top, u.z), 1.7)
		if i:
			p.road("mole %d" % i, name_)
	join("mole 1", 0, line[0].x)
	p.spot("rock", line[-1] + Vector3(0, 0.05, 0), 1.8)
	p.road("mole %d" % (line.size() - 1), "rock")
	tower.landing = line[-1]
	tower.way = last
	# boulders along its foot
	for i in 46:
		var j := r.randi_range(0, line.size() - 2)
		var q: Vector3 = line[j].lerp(line[j + 1], r.randf())
		var d: Vector3 = (line[j + 1] - line[j]).normalized().cross(Vector3.UP) * one([-1.0, 1.0]) * r.randf_range(2.7, 4.6)
		if q.x * side < half + 2.0:
			continue
		p.prop("rock", Vector3(q.x + d.x, r.randf_range(-2.4, -1.7), q.z + d.z), r.randf() * TAU, snappedf(r.randf_range(1.0, 2.4), 0.35), "none")


## The rock with the lighthouse: a striped tower, stairs around it on the outside, an open lantern room with the lamp.
func _tower() -> void:
	var c: Vector3 = tower.at
	c.y = 0.65
	tower.at = c
	var red: Color = one([Color("#b8483a"), Color("#4a6c94"), Color("#4c7c6c"), Color("#c08a48")])
	var white := "plaster #f6f0e2"
	var paint := "plaster #" + red.to_html(false)
	p.turned(c + Vector3(0, -5.0, 0), [[9.4, 0.0], [8.6, 3.6], [8.3, 5.0]], look.wall, 28)
	var high := 9.6 + 0.6 * r.randi_range(0, 3)
	var bands := 5
	for i in bands:
		p.turned(c + Vector3(0, high * i / bands, 0), [[2.7, 0.0], [2.7, high / bands - (0.02 if i == bands - 1 else 0.0)]], white if i % 2 == 0 else paint, 24, false, false)
	var solid := CylinderShape3D.new()
	solid.radius = 2.7
	solid.height = high
	p.shape(solid, Transform3D(Basis(), c + Vector3(0, high / 2 - 0.02, 0)))
	var way := -1.0 if r.randf() < 0.5 else 1.0
	var turn := way * 1.3
	var land_: float = atan2(tower.way.x, tower.way.z)
	var from: float = land_ + way * 0.5
	p.spiral(c, high, 2.66, 4.25, look.wall, from, turn, {"side": white})
	var end := from + TAU * turn
	var up := c + Vector3(0, high, 0)
	p.slice(up, 0.0, 2.72, 0.0, TAU, "planks/weathered_brown_planks_diff_painted", 0.3)
	p.slice(up, 2.68, 4.4, end, end + way * TAU * 0.7, look.wall, 0.3)
	var rail := []
	for i in 21:
		var a := end + way * TAU * 0.7 * i / 20.0
		rail.append(up + Vector3(sin(a), 0, cos(a)) * 4.25)
	rail.append(up + Vector3(sin(end + way * TAU * 0.7), 0, cos(end + way * TAU * 0.7)) * 2.8)
	p.railing(rail, "metal #2c3038", "bars", 1.0)
	var guard := []  # along the outer edge of the stairs, but not everywhere
	for i in range(0, 15):
		var a := from + TAU * turn * i / 28.0
		guard.append(c + Vector3(sin(a) * 4.17, high * i / 28.0, cos(a) * 4.17))
	p.railing(guard, "metal #2c3038", "rope", 0.9)
	for i in 8:  # the lantern room
		var a := TAU * i / 8.0
		p.box(up + Vector3(sin(a), 0, cos(a)) * 2.45, Vector3(0.12, 2.9, 0.12), "metal #2c3038", a, "b", false)
	var lid := CylinderShape3D.new()  # keeps the eye under the roof
	lid.radius = 2.8
	lid.height = 0.6
	p.shape(lid, Transform3D(Basis(), up + Vector3(0, 3.25, 0)))
	p.turned(up + Vector3(0, 2.9, 0), [[2.85, 0.0], [2.9, 0.12], [2.2, 0.8], [1.2, 1.35], [0.35, 1.7], [0.3, 2.1], [0.1, 2.3], [0.03, 3.2]], "metal *#" + red.lightened(0.15).to_html(false), 20, false)
	p.turned(up, [[0.62, 0.0], [0.62, 0.12], [0.34, 0.2], [0.3, 0.72], [0.56, 0.86], [0.56, 0.95]], "metal *#c89858", 18, false)
	p.block(up, Vector3(0.8, 1.0, 0.8))
	p.box(c + tower.way.rotated(Vector3.UP, 0.02) * 2.68, Vector3(1.15, 2.2, 0.16), "planks/wood_shutter_diff_painted *#6c8cb0", land_, "bf", false)  # its door
	tower.up = up
	tower.high = high
	tower.end = end
	tower.turn = way
	p.spot("tower foot", c + Vector3(sin(from - way * 0.3), 0, cos(from - way * 0.3)) * 3.7, 0.9)
	p.road("rock", "tower foot")
	var n := 9
	var last := "tower foot"
	for i in n:
		var k := (i + 0.6) / n
		var a := from + TAU * turn * k
		var name_ := "tower stairs %d" % (i + 1)
		p.spot(name_, c + Vector3(sin(a) * 3.5, high * k, cos(a) * 3.5), 0.8)
		p.road(last, name_)
		last = name_
	var a := end + way * 0.35
	p.spot("gallery", up + Vector3(sin(a), 0, cos(a)) * 3.4, 0.9)
	p.road(last, "gallery")
	p.spot("lamp", up + Vector3(sin(a), 0, cos(a)) * 1.5, 0.8)
	p.road("gallery", "lamp")
	tower.lamp_yaw = a
	# where the keeper stands, and what lies about
	var k := land_ - way * 0.55
	tower.keeper = c + Vector3(sin(k), 0, cos(k)) * 5.6
	for q in [["barrel", 1.4, 6.9], ["barrel", 1.55, 6.3], ["crate_wooden", 1.8, 6.8], ["bench", 2.5, 4.0], ["bucket_wooden_1", 2.8, 4.0], ["rope_2", 2.2, 5.4], ["crate_wooden", -2.4, 6.6], ["barrel", 3.0, 7.0]]:
		var t: float = land_ - way * q[1]
		var at: Vector3 = c + Vector3(sin(t), 0, cos(t)) * q[2]
		b.add(F + q[0], Transform3D(Basis(Vector3.UP, t + PI), at))
		if q[0] != "rope_2":
			p.block(at, Vector3(0.8, 0.8, 0.8))


## What people call this place.
func name_of(at: Vector3) -> String:
	if on_mole(at):
		return "lighthouse"
	var n := near(at)
	for q in [["quay", "quay"], ["high street", "high street"], ["upper lane", "upper lane"], ["square", "market square"], ["pier", "pier"], ["garden", "garden"], ["roof", "roofs"], ["water", "harbour"]]:
		if n.begins_with(q[0]):
			return q[1]
	var best := 0
	for i in streets.size():
		if absf(streets[i].y - at.y) + 0.2 * absf(streets[i].mid - at.z) < absf(streets[best].y - at.y) + 0.2 * absf(streets[best].mid - at.z):
			best = i
	return streets[best].name


func on_mole(at: Vector3) -> bool:
	return at.x * side > half + 3.0


## A board with words on a wall. yaw: the way it faces (-z).
func board(text: String, at: Vector3, yaw: float, wide: float, high: float, wood := "planks/wood_shutter_diff_painted *#8c9cb0", ink := Color("#fff4dc")) -> void:
	p.box(at + Vector3(0, -high / 2, 0), Vector3(wide, high, 0.07), wood, yaw, "", false)
	if not p.seen:
		return
	var l := Label3D.new()
	l.text = text
	l.font = font()
	l.font_size = 96
	l.pixel_size = minf(high * 0.0085, wide * 0.92 / maxf(1.0, l.font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, 96).x))
	l.modulate = ink
	l.outline_size = 14
	l.outline_modulate = Color("#20140c")
	l.position = at + Basis(Vector3.UP, yaw) * Vector3(0, 0, -0.045)
	l.rotation.y = yaw + PI
	l.visibility_range_end = 42.0
	p.add_child(l)


var _font: Font


func font() -> Font:
	if _font == null:
		_font = Lib.font("lilitaone", null)
	return _font


## A striped canvas on four posts. at: the middle of the ground under it, yaw: its open front (-z).
func awning(at: Vector3, yaw: float, wide: float, deep: float, tone: Color, stripes := 8) -> void:
	var turn := Transform3D(Basis(Vector3.UP, yaw), at)
	var wood := "planks/brown_planks_05_diff_painted"
	for x in [-wide / 2 + 0.1, wide / 2 - 0.1]:
		for z in [-deep / 2 + 0.1, deep / 2 - 0.1]:
			p.box(turn * Vector3(x, 0, z), Vector3(0.1, 2.52 if z < 0 else 2.76, 0.1), wood, yaw, "b")
	for i in stripes:
		var x0 := -wide / 2 - 0.1 + (wide + 0.2) * i / stripes
		var x1 := x0 + (wide + 0.2) / stripes
		var s: String = "canvas *#" + (tone if i % 2 == 0 else Color("#f4ead8")).to_html(false)
		var f := -deep / 2 - 0.15
		var k := deep / 2 + 0.05
		p.quad(s, turn * Vector3(x1, 2.55, f), turn * Vector3(x0, 2.55, f), turn * Vector3(x0, 2.85, k), turn * Vector3(x1, 2.85, k))
		p.quad(s, turn * Vector3(x0, 2.55, f), turn * Vector3(x1, 2.55, f), turn * Vector3(x1, 2.85, k), turn * Vector3(x0, 2.85, k), 0.7, 0.7)
		p.quad(s, turn * Vector3(x1, 2.27, f - 0.02), turn * Vector3(x0, 2.27, f - 0.02), turn * Vector3(x0, 2.55, f), turn * Vector3(x1, 2.55, f))
		p.quad(s, turn * Vector3(x0, 2.27, f - 0.01), turn * Vector3(x1, 2.27, f - 0.01), turn * Vector3(x1, 2.55, f), turn * Vector3(x0, 2.55, f), 0.7, 0.7)


# ---- the way about, for those who live here -----------------------------------------------------------------------------------
var _graph := {}
var _fields := {}


## Every spot -> [the next spot toward `to`, metres left], over streets and stairs only.
func field(to: String) -> Dictionary:
	if _graph.is_empty():
		for n in p.spots:
			_graph[n] = []
		for q in p.roads:
			if q.how == "walk":
				var far: float = p.spots[q.a].at.distance_to(p.spots[q.b].at)
				_graph[q.a].append([q.b, far])
				_graph[q.b].append([q.a, far])
	if _fields.has(to):
		return _fields[to]
	var out := {to: ["", 0.0]}
	var open := [to]
	while open:
		var k: String = open.pop_front()
		for e in _graph[k]:
			var c: float = out[k][1] + e[1]
			if c < out.get(e[0], ["", 1e9])[1] - 0.001:
				out[e[0]] = [k, c]
				if e[0] not in open:
					open.append(e[0])
	_fields[to] = out
	return out


## The spot nearest to a point (height counts four times), only among those one can walk to.
func near(at: Vector3) -> String:
	var best := ""
	var far := 1e9
	for n in p.spots:
		var d: Vector3 = p.spots[n].at - at
		var c := d.x * d.x + d.z * d.z + 16.0 * d.y * d.y
		if c < far:
			far = c
			best = n
	return best


## Metres to walk from a point to a spot.
func long(from: Vector3, to: String) -> float:
	var k := near(from)
	return field(to).get(k, ["", 40.0])[1] + p.spots[k].at.distance_to(from)


## Points from here to a spot.
func route(from: Vector3, to: String) -> Array:
	var f := field(to)
	var k := near(from)
	if not f.has(k):
		return [p.spots[to].at]
	var out := []
	while k != "":
		out.append(p.spots[k].at)
		k = f[k][0]
	if out.size() > 1 and (out[1] - from).length() < (out[1] - out[0]).length():
		out.pop_front()
	return out


# ---- the end of building ------------------------------------------------------------------------------------------------------
func done() -> void:
	for k in blocks:
		for q in k.parts:
			q.erase("k")  # no rings of dictionaries, they would never be freed
	p.done()
	b.flush()
	if p.seen:
		var card := QuadMesh.new()
		card.size = Vector2(1.5, 1.7)
		look.lit = StandardMaterial3D.new()
		look.lit.albedo_color = Color("#2c3038")
		look.lit.emission_enabled = true
		look.lit.emission = Color("#ffb45c")
		look.lit.emission_energy_multiplier = 0.0
		look.lit.roughness = 0.4
		var dark := StandardMaterial3D.new()
		dark.albedo_color = Color("#20242c")
		dark.roughness = 0.3
		p.many(card, look.lit, panes[0], false)
		p.many(card, dark, panes[1], false)
