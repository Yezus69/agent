extends RefCounted
## FURNISHES the rooms: finds places along the walls that leave the ways free, puts hard and loose things there, lamps, carpets, pictures, signs on the walls.
## Sizes stand here, so that nothing has to be loaded when nobody looks; the hard shapes are the same either way.

const Plan := preload("plan.gd")
const Heap := preload("heap.gd")
const Mats := preload("mats.gd")
const Use := preload("use.gd")
const HALF := Plan.THICK / 2

# short name -> [model, width, height, depth (metres), scale]
const THINGS := {
	"bed": ["furniture/gothicbed_01", 1.49, 1.53, 2.04, 1.08], "daybed": ["furniture/vintage_day_bed", 1.97, 1.13, 0.85, 1.0], "iron bed": ["furniture/old_bed_frame", 0.91, 1.2, 2.0, 1.0],
	"commode": ["furniture/gothiccommode_01", 1.2, 1.21, 0.58, 0.92], "nightstand": ["furniture/painted_wooden_nightstand", 0.51, 0.62, 0.51, 1.0], "cabinet": ["furniture/gothiccabinet_01", 1.72, 2.36, 1.12, 0.9],
	"console": ["furniture/classicconsole_01", 1.54, 0.95, 0.59, 0.9], "sideboard": ["furniture/woodentable_03", 1.33, 0.83, 0.58, 1.05], "dresser": ["furniture/vintage_cabinet_01", 2.02, 2.24, 0.67, 1.0],
	"sofa": ["furniture/sofa_03", 2.73, 1.12, 0.93, 0.86], "small sofa": ["furniture/sofa_01", 1.57, 0.8, 0.66, 1.15], "armchair": ["furniture/armchair_01", 0.85, 1.07, 0.77, 1.0], "green chair": ["furniture/greenchair_01", 0.67, 1.06, 0.66, 1.0],
	"tall chair": ["furniture/woodenchair_01", 0.69, 2.27, 0.66, 0.8], "books": ["bookshelf/bookshelf_low_poly_87eab647", 1.16, 1.9, 0.39, 1.22], "shelf": ["furniture/wooden_bookshelf_worn", 1.37, 2.06, 0.58, 0.95],
	"clock": ["electronics_appliances/vintage_grandfather_clock_01", 0.63, 2.19, 0.43, 1.0], "bust": ["decor_art/marble_bust_01", 0.27, 0.52, 0.3, 1.15], "statue": ["decor_art/gothic_statue", 1.48, 1.74, 1.56, 0.85],
	"tub": ["bathtub/bathtub_game_ready_asset_536dbfc2", 1.52, 0.65, 0.64, 1.18], "stove": ["kitchen_fixtures/stove066", 0.74, 0.9, 0.67, 1.0], "cupboard": ["furniture/painted_wooden_cabinet", 1.2, 1.18, 0.62, 0.85],
	"tall cupboard": ["furniture/painted_wooden_cabinet_02", 1.0, 2.57, 0.72, 0.86], "long table": ["furniture/painted_wooden_table", 2.41, 0.96, 1.14, 0.85], "bench": ["furniture/painted_wooden_bench", 1.17, 0.89, 0.5, 1.0],
	"rack": ["furniture/worn_metal_rack", 0.92, 1.9, 0.6, 1.0], "rocking chair": ["furniture/rockingchair_01", 0.71, 0.99, 0.83, 1.0], "dining table": ["furniture/dining_table", 2.26, 0.88, 1.39, 0.93],
	"round table": ["furniture/round_wooden_table_01", 1.4, 1.0, 1.4, 0.8], "small table": ["furniture/round_wooden_table_02", 0.8, 0.75, 0.8, 0.95], "oak chair": ["furniture/gallinera_chair", 0.58, 1.03, 0.6, 0.95],
	"kitchen chair": ["furniture/painted_wooden_chair_01", 0.43, 0.96, 0.54, 1.0], "stool": ["furniture/wooden_stool_01", 0.42, 0.44, 0.44, 1.0], "ottoman": ["furniture/ottoman_01", 0.89, 0.62, 0.62, 0.8],
	"etagere": ["furniture/chinese_cabinet", 1.26, 2.87, 0.55, 0.76], "files": ["furniture/vintage_wooden_drawer_01", 1.72, 1.09, 1.01, 0.75], "crate": ["containers_storage/wooden_crate_01", 0.82, 0.35, 0.41, 1.15],
	"trunk": ["containers_storage/wooden_crate_02", 0.53, 0.46, 1.17, 1.0], "barrel": ["containers_storage/wine_barrel_01", 0.74, 0.87, 0.76, 1.0], "chest": ["containers_storage/treasure_chest", 0.96, 0.62, 0.52, 1.0],
	"drum": ["electronics_appliances/barrel_stove", 0.59, 0.86, 0.59, 1.0], "heater": ["electronics_appliances/scandinavian_masonry_heater", 1.17, 2.36, 1.33, 0.95], "tools": ["tools_equipment/metal_tool_chest", 0.69, 0.65, 0.41, 1.0],
	"steps": ["tools_equipment/wooden_ladder", 0.96, 1.33, 0.5, 1.0], "spinning wheel": ["tools_equipment/spinning_wheel_01", 0.49, 0.97, 1.02, 1.1], "wheelchair": ["apparel_personal_items/wheelchair_01", 0.82, 1.1, 1.09, 0.95],
	"telescope": ["telescope/telescope_7220b628", 0.52, 1.4, 0.81, 1.05], "piano": ["piano/piano_d64d0e68", 1.02, 1.4, 1.7, 1.25], "suitcase": ["apparel_personal_items/vintage_suitcase", 1.61, 0.57, 0.24, 0.8],
	"fireplace": ["fireplace/antique_fireplace_c3bb1171", 1.79, 1.3, 0.86, 1.0], "utility box": ["industrial_infrastructure/utility_box_01", 0.52, 1.12, 0.43, 1.2], "sink": ["kitchen_fixtures/sink007", 0.73, 0.8, 0.6, 1.0],
	"vase": ["decor_art/antique_ceramic_vase_01", 0.26, 0.44, 0.26, 1.2], "brass vase": ["decor_art/brass_vase_01", 0.23, 0.69, 0.23, 1.0], "candelabra": ["lighting/brass_candleholders_03", 0.41, 0.83, 0.36, 0.62],
	"candle": ["lighting/brass_candleholders_01", 0.1, 0.37, 0.1, 0.9], "oil lamp": ["lighting/vintage_oil_lamp", 0.22, 0.8, 0.22, 0.6], "pot": ["food_kitchen/brass_pot_01", 0.3, 0.29, 0.3, 1.0], "bucket": ["containers_storage/wooden_bucket_01", 0.37, 0.55, 0.34, 0.8],
	"mantel clock": ["electronics_appliances/mantel_clock_01", 0.34, 0.16, 0.13, 1.1], "picture 1": ["decor_art/fancy_picture_frame_01", 0.6, 0.46, 0.02, 1.7], "picture 2": ["decor_art/fancy_picture_frame_02", 0.66, 0.77, 0.09, 1.25],
	"portrait": ["painting/painting_0994863f", 0.76, 0.9, 0.02, 1.15], "oval": ["decor_art/hanging_picture_frame_03", 0.39, 0.5, 0.03, 1.25], "mirror": ["decor_art/ornate_mirror_01", 0.49, 0.74, 0.03, 1.6], "crowbar": ["tools_equipment/crowbar_01", 0.04, 0.56, 0.13, 1.15],
	"goblet": ["food_kitchen/brass_goblets_01", 0.15, 0.27, 0.15, 0.7], "jug": ["food_kitchen/metal_jug", 0.2, 0.29, 0.2, 1.0], "tea set": ["food_kitchen/tea_set_01", 0.92, 0.17, 0.48, 0.7], "book": ["office_stationery/book_encyclopedia_set_01_01", 0.04, 0.24, 0.16, 1.0],
	"bottles": ["food_kitchen/wine_bottles_01", 0.68, 0.33, 0.08, 1.0], "radio": ["electronics_appliances/vintage_radio_transceiver", 0.57, 0.43, 0.41, 0.7],
}
# what stands in a room: [name, how, fewest, most]. wall: back to a wall; corner; middle: a group in the middle with what follows as "around"; loose things have a weight
const ROOMS := {
	"kitchen": [["tall cupboard", "wall", 1, 1], ["cupboard", "wall", 1, 2], ["long table", "middle", 1, 1], ["kitchen chair", "around", 3, 4, 5.0], ["barrel", "corner", 0, 1, 30.0], ["bench", "wall", 0, 1], ["stool", "loose", 0, 1, 4.0]],
	"pantry": [["shelf", "wall", 1, 2], ["barrel", "wall", 1, 2, 30.0], ["crate", "loose", 1, 2, 12.0], ["tall cupboard", "wall", 0, 1]],
	"dining": [["fireplace", "wall", 1, 1], ["dresser", "wall", 1, 1], ["dining table", "middle", 1, 1], ["oak chair", "around", 4, 6, 8.0], ["clock", "wall", 0, 1], ["console", "wall", 1, 1], ["tall chair", "wall", 0, 2]],
	"drawing": [["fireplace", "wall", 1, 1], ["sofa", "wall", 1, 1], ["round table", "middle", 1, 1], ["armchair", "around", 2, 3, 14.0], ["cabinet", "wall", 0, 1], ["clock", "wall", 0, 1], ["statue", "corner", 0, 1], ["ottoman", "loose", 0, 1, 9.0]],
	"music": [["piano", "corner", 1, 1], ["small sofa", "wall", 1, 1], ["fireplace", "wall", 0, 1], ["green chair", "loose", 2, 3, 9.0], ["clock", "wall", 0, 1], ["etagere", "wall", 1, 1], ["bust", "corner", 0, 0]],
	"library": [["books", "wall", 4, 6], ["round table", "middle", 1, 1], ["green chair", "around", 2, 3, 9.0], ["fireplace", "wall", 0, 1], ["tall chair", "wall", 0, 1], ["files", "wall", 0, 1]],
	"study": [["books", "wall", 2, 3], ["files", "wall", 1, 1], ["small table", "middle", 1, 1], ["oak chair", "around", 2, 2, 8.0], ["etagere", "wall", 0, 1], ["armchair", "loose", 0, 1, 14.0], ["clock", "wall", 0, 1]],
	"bedroom": [["nightstand", "wall", 1, 2], ["green chair", "loose", 1, 1, 9.0], ["ottoman", "loose", 0, 1, 9.0], ["etagere", "wall", 0, 1], ["fireplace", "wall", 0, 1], ["small table", "corner", 0, 1], ["mirror", "hang", 1, 1]],
	"nursery": [["rocking chair", "loose", 1, 1, 9.0], ["chest", "wall", 1, 1], ["small table", "corner", 1, 1], ["stool", "loose", 1, 2, 4.0], ["shelf", "wall", 0, 1], ["suitcase", "wall", 0, 1]],
	"servants": [["bench", "wall", 1, 1], ["trunk", "wall", 1, 2], ["kitchen chair", "loose", 1, 2, 5.0], ["cupboard", "wall", 0, 1], ["nightstand", "wall", 1, 1]],
	"sewing": [["spinning wheel", "corner", 1, 1], ["sideboard", "wall", 1, 1], ["round table", "middle", 1, 1], ["kitchen chair", "around", 2, 3, 5.0], ["shelf", "wall", 1, 1], ["trunk", "wall", 0, 1]],
	"trophies": [["statue", "corner", 1, 2], ["cabinet", "wall", 1, 2], ["ottoman", "loose", 1, 2, 9.0], ["tall chair", "wall", 1, 2], ["fireplace", "wall", 0, 1], ["small table", "middle", 0, 1]],
	"linen": [["shelf", "wall", 1, 2], ["trunk", "wall", 0, 1]],
	"cloaks": [["bench", "wall", 1, 1], ["shelf", "wall", 0, 1]],
	"bathroom": [["mirror", "hang", 1, 1], ["stool", "loose", 1, 1, 4.0], ["cupboard", "wall", 0, 1]],
	"fuses": [["utility box", "wall", 1, 1], ["drum", "corner", 1, 2, 24.0], ["rack", "wall", 1, 1], ["crate", "loose", 1, 2, 12.0], ["tools", "wall", 0, 1]],
	"boiler": [["heater", "corner", 1, 1], ["drum", "wall", 1, 2, 24.0], ["rack", "wall", 1, 1], ["crate", "loose", 1, 2, 12.0], ["utility box", "wall", 0, 1]],
	"workshop": [["sideboard", "wall", 1, 1], ["rack", "wall", 1, 2], ["steps", "wall", 1, 1], ["tools", "wall", 1, 1], ["crate", "loose", 2, 3, 12.0], ["long table", "middle", 0, 1]],
	"wine": [["barrel", "wall", 4, 7, 30.0], ["shelf", "wall", 1, 2], ["crate", "loose", 1, 2, 12.0]],
	"cold": [["shelf", "wall", 1, 2], ["barrel", "wall", 1, 3, 30.0], ["crate", "loose", 1, 3, 12.0], ["long table", "middle", 0, 1]],
	"attic": [["trunk", "wall", 1, 3], ["crate", "loose", 2, 4, 12.0], ["wheelchair", "loose", 0, 1, 14.0], ["suitcase", "wall", 1, 1], ["rocking chair", "loose", 0, 1, 9.0], ["chest", "wall", 0, 1], ["spinning wheel", "corner", 0, 1], ["round table", "corner", 0, 1], ["bench", "wall", 0, 1], ["statue", "corner", 0, 1]],
	"master": [["bed", "wall", 1, 1], ["books", "wall", 1, 2], ["telescope", "loose", 1, 1, 10.0], ["tall chair", "wall", 1, 1], ["round table", "middle", 1, 1], ["oak chair", "around", 1, 2, 8.0], ["chest", "wall", 1, 1]],
	"hall": [["clock", "wall", 1, 1], ["statue", "corner", 1, 1], ["tall chair", "wall", 1, 2]],
	"corridor": [["console", "wall", 1, 1], ["tall chair", "wall", 0, 1], ["clock", "wall", 0, 1]],
}
const LOW_CEILING := {"attic": true}

var g
var p: Plan
var house
var r: RandomNumberGenerator
var q := RandomNumberGenerator.new()  # luck for small things, the same with and without pictures
var w := RandomNumberGenerator.new()  # luck that only exists when somebody looks
var ready_ := {}


func _init(game, chance: RandomNumberGenerator, luck: int) -> void:
	g = game
	p = game.plan
	house = game.house
	r = chance
	q.seed = luck
	w.seed = luck + 5


static func size(name_: String) -> Vector3:
	var t: Array = THINGS[name_]
	return Vector3(t[1], t[2], t[3]) * t[4]


## Ways that must stay free: from every door to the middle of its room and through the doorways.
func prepare(m: Dictionary) -> void:
	var z := p.inside(m)
	var c := z.get_center()
	m.hub = Vector3(c.x, Plan.level(m.l), c.y)
	if m.kind == "hall":
		m.hub = Vector3(c.x + (0.9 if p.stair_side == 0 else -0.9), Plan.level(m.l), c.y + 1.2)
	for d in m.doors:
		if d.l != m.l or d.kind == "lift" and m.kind == "lift":
			continue
		var n := inward(d, m)
		var a := Vector2(d.x, d.z)
		var b := a + Vector2(n.x, n.z) * 0.9
		m.lanes.append([a, b])
		m.lanes.append([b, Vector2(m.hub.x, m.hub.z)])
		m.lanes.append([a, Vector2(m.hub.x, m.hub.z)])
		var w: float = d.w / 2 + 0.16
		var out := Vector2(n.x, n.z)
		var x := Vector2(absf(n.z), absf(n.x))
		m.taken.append(Rect2(a - x * w, Vector2.ZERO).expand(a + x * w + out * 1.12))
	if m.kind in ["corridor", "landing"]:
		for d in m.doors:  # open doors lean back against the wall here
			if d.kind == "door" and d.l == m.l:
				var a_ := Vector2(d.x, d.z)
				var n_ := inward(d, m)
				var x_ = Vector2(absf(n_.z), absf(n_.x)) * (d.w / 2 + 0.85)
				m.taken.append(Rect2(a_ - x_, Vector2.ZERO).expand(a_ + x_ + Vector2(n_.x, n_.z) * 0.5))
	if m.kind == "corridor":
		for q_ in m.rects:
			var z_ := Rect2(q_)
			m.lanes.append([Vector2(z_.position.x + 0.8, z_.get_center().y), Vector2(z_.end.x - 0.8, z_.get_center().y)] if z_.size.x > z_.size.y else [Vector2(z_.get_center().x, z_.position.y + 0.8), Vector2(z_.get_center().x, z_.end.y - 0.8)])
	if m.kind == "hall":
		m.taken.append(p.stair.grow(0.06))
		m.taken.append(Rect2(p.stair.position.x - 0.1, p.stair.end.y, p.stair.size.x + 0.2, 1.2))
		m.lanes.append([Vector2(p.stair.get_center().x, p.stair.end.y + 0.7), Vector2(m.hub.x, m.hub.z)])


## The way into the room through one of its doors.
func inward(d: Dictionary, m: Dictionary) -> Vector3:
	var a := Vector3(0, 0, 1) if d.ax == 0 else Vector3(1, 0, 0)
	return a if p.at(d.l, floori(d.x + a.x * 0.5), floori(d.z + a.z * 0.5)) == m.id else -a


func clear(m: Dictionary, box: Rect2, room := 0.36) -> bool:
	for t in m.taken:
		if (t as Rect2).intersects(box):
			return false
	var b := box.grow(room)
	for w in m.lanes:
		var a: Vector2 = w[0]
		var to: Vector2 = w[1]
		var n := maxi(1, ceili(a.distance_to(to) / 0.25))
		for i in n + 1:
			if b.has_point(a.lerp(to, float(i) / n)):
				return false
	return true


## The walls of a room as seen from inside: [corner on the floor, along, into the room, length]
func walls(m: Dictionary) -> Array:
	if not m.has("walls"):
		m.walls = []
		var y := Plan.level(m.l)
		for i in m.rects.size():
			var z := p.inside(m, i)
			var e := 0.03
			m.walls.append([Vector3(z.position.x, y, z.position.y + e), Vector3(1, 0, 0), Vector3(0, 0, 1), z.size.x])
			m.walls.append([Vector3(z.position.x, y, z.end.y - e), Vector3(1, 0, 0), Vector3(0, 0, -1), z.size.x])
			m.walls.append([Vector3(z.position.x + e, y, z.position.y), Vector3(0, 0, 1), Vector3(1, 0, 0), z.size.y])
			m.walls.append([Vector3(z.end.x - e, y, z.position.y), Vector3(0, 0, 1), Vector3(-1, 0, 0), z.size.y])
	return m.walls


## Is there really wall behind this stretch (no opening, no window if it is tall)?
func _backed(m: Dictionary, w: Array, t: float, half: float, tall: float) -> bool:
	var a: Vector3 = w[0] + w[1] * (t - half + 0.02) - w[2] * 0.4
	var b: Vector3 = w[0] + w[1] * (t + half - 0.02) - w[2] * 0.4
	var one := p.at(m.l, floori(a.x), floori(a.z))
	var two := p.at(m.l, floori(b.x), floori(b.z))
	if one == m.id or two == m.id:
		return false
	if m.kind == "hall" and (one == p.corridors[1].id or two == p.corridors[1].id):
		return false
	if m.kind in ["corridor", "landing"] and [p.well.id, p.lift.id, p.hall.id].any(func(i): return i == one or i == two):
		return false
	for o in m.wins:
		var at: Vector3 = o.at
		if absf((at - w[0]).dot(w[2])) < 0.4 and absf((at - w[0]).dot(w[1]) - t) < half + o.w / 2 + 0.05 and tall > o.low - 0.02 and o.l == m.l:
			return false
	return true


## A place for a box of this size with its back to a wall: {"at": Transform3D (front to -z), "front": where one stands} or {}.
## how: "wall" "corner"; high: metres over the floor (hanging things need no floor); near: a point it should be close to
func place(m: Dictionary, s: Vector3, how := "wall", opts := {}) -> Dictionary:
	var best := {}
	var worth := -1e9
	var all := walls(m)
	for tries in opts.get("tries", 22):
		var w: Array = all[r.randi() % all.size()]
		var half := s.x / 2
		if w[3] < s.x + 0.1:
			continue
		var t := r.randf_range(half + 0.05, w[3] - half - 0.05)
		if how == "corner":
			t = half + 0.06 if r.randf() < 0.5 else w[3] - half - 0.06
		var tall: float = s.y if not opts.has("high") else 9.0
		if m.l == Plan.ATTIC and m.kind != "corridor" and s.y > 1.5 and absf(w[2].z) > 0.5 and (w[0].z < 2.0 or w[0].z > p.deep - 2.2):
			continue
		if not _backed(m, w, t, half, tall):
			continue
		var c: Vector3 = w[0] + w[1] * t + w[2] * (s.z / 2 + 0.01)
		var along := Vector2(absf(w[1].x), absf(w[1].z)) * s.x + Vector2(absf(w[2].x), absf(w[2].z)) * s.z
		var box := Rect2(Vector2(c.x, c.z) - along / 2, along)
		if opts.has("high"):
			var hung := false
			for o in m.get("hung", []):
				hung = hung or (o[0] as Vector3).distance_to(c) < o[1] + half + 0.15
			for d in m.doors:
				hung = hung or d.l == m.l and Vector2(d.x - c.x, d.z - c.z).length() < d.w / 2 + half + 0.3
			if hung:
				continue
		elif not clear(m, box, opts.get("room", 0.36)):
			continue
		var front: Vector3 = w[0] + w[1] * t + w[2] * (s.z + 0.5)
		if opts.get("used", false):  # one must get there, and stand there
			var f := Vector2(front.x, front.z)
			var hub := Vector2(m.hub.x, m.hub.z)
			var n := maxi(1, ceili(f.distance_to(hub) / 0.25))
			var shut := false
			for i in n + 1:
				var o := f.lerp(hub, float(i) / n)
				for k in m.taken:
					shut = shut or (k as Rect2).grow(0.27).has_point(o) and not _is_door(m, k)
			if shut:
				continue
		var v: float = r.randf()
		if opts.has("near"):
			v -= c.distance_to(opts.near)
		if opts.has("far"):
			v += c.distance_to(opts.far) * 0.5
		if v > worth:
			worth = v
			best = {"at": Transform3D(Basis(Vector3.UP, atan2(-w[2].x, -w[2].z)), c), "front": front, "box": box, "wall": w, "t": t, "half": half}
		if not opts.has("near") and not opts.has("far"):
			break
	if best:
		if opts.has("high"):
			m.get_or_add("hung", []).append([best.at.origin, s.x / 2])
			best.at.origin.y += opts.high
		else:
			m.taken.append(best.box)
			if s.y > 1.3:
				m.get_or_add("hung", []).append([best.at.origin, s.x / 2])
		if opts.get("used", false):
			m.lanes.append([Vector2(best.front.x, best.front.z), Vector2(m.hub.x, m.hub.z)])
	return best


func _is_door(m: Dictionary, k: Rect2) -> bool:
	return m.taken.find(k) < m.doors.size()


# ---- putting things there ---------------------------------------------------------------------------------------------------
## The look of a thing with its middle below at the origin; null when nobody looks.
func look(name_: String, k := 1.0) -> Node3D:
	if Heap.blind:
		return null
	var t: Array = THINGS[name_]
	var n := Mats.tame(Lib.make(t[0]))
	var b: AABB = Lib._box(n)
	var o := Node3D.new()
	o.add_child(n)
	var f: float = t[4] * k
	n.scale = Vector3.ONE * f
	n.position = -Vector3(b.get_center().x, b.position.y, b.get_center().z) * f
	return o


func seen(name_: String, at: Transform3D, m := {}, k := 1.0) -> Node3D:
	var n := look(name_, k)
	if n:
		n.transform = at
		g.show_in(m, n)
	return n


## A heavy thing that stays where it is.
func fixed(name_: String, at: Transform3D, m: Dictionary, shape := Vector3.ZERO) -> Node3D:
	var s := size(name_) if shape == Vector3.ZERO else shape
	house.hard_box(m.l, at * Vector3(0, s.y / 2, 0), s, at.basis)
	return seen(name_, at, m)


## A thing that can be pushed about, toppled, carried off.
func loose(name_: String, at: Transform3D, m: Dictionary, mass: float, model: Node3D = null, shape := Vector3.ZERO) -> RigidBody3D:
	var s := size(name_) if shape == Vector3.ZERO else shape
	var b := RigidBody3D.new()
	b.mass = mass
	b.collision_layer = 8
	b.collision_mask = 1 | 2 | 4 | 8 | 32
	var c := CollisionShape3D.new()
	if name_ in ["barrel", "drum", "stool", "vase", "brass vase", "bucket"]:
		var y := CylinderShape3D.new()
		y.radius = minf(s.x, s.z) / 2
		y.height = s.y - 0.01
		c.shape = y
	else:
		var y := BoxShape3D.new()
		y.size = s - Vector3(0.02, 0.01, 0.02)
		c.shape = y
	b.add_child(c)
	b.center_of_mass_mode = RigidBody3D.CENTER_OF_MASS_MODE_CUSTOM
	b.center_of_mass = Vector3(0, -s.y * 0.12, 0)
	b.transform = Transform3D(at.basis, at * Vector3(0, s.y / 2 + 0.006, 0))
	b.linear_damp = 0.6
	b.angular_damp = 1.2
	b.can_sleep = true
	b.sleeping = true
	var mat := PhysicsMaterial.new()
	mat.friction = 0.7
	mat.bounce = 0.05
	b.physics_material_override = mat
	b.set_meta("what", name_)
	b.set_meta("size", s)
	b.name = name_.replace(" ", "_") + str(g.loose_ones.size())
	var n := model if model else (look(name_) if THINGS.has(name_) else null)
	if n:
		n.position.y -= s.y / 2
		b.add_child(n)
	g.add_child(b)
	g.loose_ones.append(b)
	return b


func furnish(m: Dictionary) -> void:
	var table := {}
	for e in ROOMS.get(m.use, []):
		if not THINGS.has(e[0]):
			continue
		var s := size(e[0])
		var n := r.randi_range(e[2], e[3])
		for i in n:
			match e[1]:
				"wall", "corner":
					var o := place(m, s, e[1])
					if o.is_empty():
						continue
					if e.size() > 4:
						loose(e[0], o.at, m, e[4])
					else:
						var b := fixed(e[0], o.at, m)
						_on_top(e[0], o.at, m, b)
				"hang":
					var o := place(m, s, "wall", {"high": 1.05})
					if o:
						seen(e[0], o.at, m)
				"middle":
					table = _middle(m, e[0], s)
				"around":
					if table:
						_around(m, table, e[0], s, i, n, e[4])
				"loose":
					for tries in 10:
						var z := p.inside(m).grow(-0.55)
						var c := Vector2(r.randf_range(z.position.x, z.end.x), r.randf_range(z.position.y, z.end.y))
						var big := maxf(s.x, s.z)
						if clear(m, Rect2(c - Vector2.ONE * big / 2, Vector2.ONE * big), 0.3):
							m.taken.append(Rect2(c - Vector2.ONE * big / 2, Vector2.ONE * big))
							loose(e[0], Transform3D(Basis(Vector3.UP, r.randf() * TAU), Vector3(c.x, Plan.level(m.l), c.y)), m, e[4])
							break
	if not Heap.blind and m.kind == "room" and m.style.low == "panel" and not m.has("carpet"):
		var z := p.inside(m)
		rug(m, z.get_center(), (z.size * w.randf_range(0.5, 0.64)).clamp(Vector2(1.5, 1.5), Vector2(4.4, 4.4)), 0.0)


func _middle(m: Dictionary, name_: String, s: Vector3) -> Dictionary:
	var z := p.inside(m)
	for tries in 14:
		var turn := r.randi() % 2
		var w := Vector2(s.x, s.z) if turn == 0 else Vector2(s.z, s.x)
		var free := (z.size - w) / 2 - Vector2(0.95, 0.95)
		if free.x < 0 or free.y < 0:
			continue
		var c := z.get_center() + Vector2(r.randf_range(-free.x, free.x), r.randf_range(-free.y, free.y))
		var box := Rect2(c - w / 2, w)
		if clear(m, box, 0.32):
			m.taken.append(box)
			var at := Transform3D(Basis(Vector3.UP, turn * PI / 2), Vector3(c.x, Plan.level(m.l), c.y))
			fixed(name_, at, m)
			_on_top(name_, at, m, null)
			var o := {"box": box, "at": at, "high": s.y, "name": name_}
			m.table = o
			if m.style.low == "panel":
				rug(m, c, w + Vector2(1.5, 1.4), 0.0)
			return o
	return {}


func _around(m: Dictionary, table: Dictionary, name_: String, s: Vector3, i: int, n: int, mass: float) -> void:
	var b: Rect2 = table.box
	var ways := [Vector2(1, 0), Vector2(-1, 0), Vector2(0, 1), Vector2(0, -1)]
	if b.size.x > b.size.y:
		ways = [Vector2(0, 1), Vector2(0, -1), Vector2(1, 0), Vector2(-1, 0)]
	var d: Vector2 = ways[i % 4]
	var share := 0.0 if n <= 4 else (-0.24 if i < 4 else 0.26)
	var c := b.get_center() + d * (Vector2(absf(d.x), absf(d.y)) * b.size / 2).length() + d * (s.z * 0.32 + 0.02) + Vector2(absf(d.y), absf(d.x)) * b.size * share
	var box := Rect2(c - Vector2.ONE * s.x * 0.5, Vector2.ONE * s.x)
	for t in m.taken:
		if t != b and (t as Rect2).intersects(box):
			return
	var z := p.inside(m)
	if not z.encloses(box):
		return
	for w in m.lanes:  # nobody wants to climb over chairs
		var n_ := maxi(1, ceili((w[0] as Vector2).distance_to(w[1]) / 0.15))
		for k in n_ + 1:
			if box.grow(0.4).has_point((w[0] as Vector2).lerp(w[1], float(k) / n_)):
				return
	m.taken.append(box)
	loose(name_, Transform3D(Basis(Vector3.UP, atan2(d.x, d.y) + r.randf_range(-0.35, 0.35)), Vector3(c.x, Plan.level(m.l), c.y)), m, mass)


## Small things on furniture, some of them lamps.
func _on_top(name_: String, at: Transform3D, m: Dictionary, _n: Node3D) -> void:
	var y := size(name_).y
	var lit: bool = m.get("candles", false) and not m.get("has light", false)
	match name_:
		"commode", "console", "sideboard", "cupboard", "nightstand", "files":
			if lit:
				lamp("candelabra" if name_ != "nightstand" and q.randf() < 0.6 else "candle", at * Transform3D(Basis(), Vector3(-0.18 if name_ != "nightstand" else 0.0, y, 0.02)), m)
				m["has light"] = true
			elif name_ != "nightstand":
				seen(["mantel clock", "vase", "brass vase", "oil lamp", "bust"][q.randi() % 5], at * Transform3D(Basis(Vector3.UP, q.randf_range(-0.4, 0.4)), Vector3(-0.2, y, 0.03)), m)
			if name_ in ["console", "sideboard"] and q.randf() < 0.6:
				seen(["jug", "goblet", "oil lamp"][q.randi() % 3], at * Transform3D(Basis(Vector3.UP, q.randf_range(-0.4, 0.4)), Vector3(0.35, y, 0.0)), m)
		"round table", "small table", "dining table", "long table":
			if lit:
				lamp("candelabra" if name_ != "small table" else "candle", at * Transform3D(Basis(), Vector3(0.0, y, 0.0)), m)
				m["has light"] = true
			if name_ == "dining table":
				for s in [-0.6, 0.55]:
					seen("goblet", at * Transform3D(Basis(), Vector3(s, y, 0.3 * signf(s))), m)
			elif name_ == "round table":
				seen("tea set" if q.randf() < 0.5 else "radio", at * Transform3D(Basis(Vector3.UP, q.randf() * TAU), Vector3(0.12, y, 0.2)), m)
			elif name_ == "long table":
				seen("jug", at * Transform3D(Basis(), Vector3(0.6, y, 0.1)), m)
				seen("pot", at * Transform3D(Basis(), Vector3(-0.55, y, -0.1)), m)


# ---- light ----------------------------------------------------------------------------------------------------------------
## A lamp: candles burn from the start, electric ones wait for the power. The game keeps the list: who stands in its light is seen.
func lamp(kind: String, at: Transform3D, m: Dictionary, power := 1.0) -> Dictionary:
	var high: float = {"candelabra": 0.62, "candle": 0.4, "ceiling": -0.55, "hall": -1.05, "cage": -0.4, "sconce": 0.0, "glim": 0.0, "bracket": 0.16}.get(kind, 0.3)
	var o := {"kind": kind, "l": m.l, "at": at.origin + Vector3(0, high, 0), "on": kind in ["candelabra", "candle", "glim", "bracket"], "room": m.id, "far": {"hall": 11.0, "candle": 4.5, "sconce": 5.0, "glim": 3.5, "bracket": 6.0, "ceiling": 8.0, "cage": 8.0}.get(kind, 6.0), "power": power, "seed": g.lamps.size() * 1.7}
	g.lamps.append(o)
	if Heap.blind:
		return o
	var li := OmniLight3D.new()
	li.light_color = Color(1.0, 0.66, 0.34) if o.on else Color(1.0, 0.82, 0.56)
	li.omni_range = o.far
	li.omni_attenuation = 1.25
	li.light_energy = 0.0
	li.shadow_enabled = true
	li.shadow_bias = 0.06
	li.light_size = 0.03
	li.light_volumetric_fog_energy = 0.5
	li.visible = false
	li.position = o.at
	g.add_child(li)
	o.light = li
	o.strong = {"candelabra": 1.9, "candle": 1.15, "hall": 5.5, "sconce": 1.0, "glim": 0.8, "bracket": 1.7}.get(kind, 3.4) * power
	match kind:
		"candelabra", "candle":
			seen(kind, at, m)
			var tips := [Vector3(0, 0.35, 0)]
			if kind == "candelabra":  # the tips of its seven candles
				tips = [Vector3(0.0, 0.54, 0.0), Vector3(0.05, 0.491, -0.092), Vector3(-0.056, 0.491, 0.094), Vector3(0.05, 0.491, 0.092), Vector3(-0.054, 0.491, -0.095), Vector3(0.108, 0.487, 0.004), Vector3(-0.108, 0.487, 0.004)]
			o.flames = []
			for t in tips:
				var f = g.flame(0.075)
				f.position = at * (t - Vector3(0, 0.014, 0))
				g.show_in(m, f)
				o.flames.append(f)
		"ceiling", "hall", "cage":
			var n := Mats.tame(Lib.make({"ceiling": "lighting/lantern_chandelier_01", "hall": "lighting/chandelier_03", "cage": "lighting/caged_hanging_light"}[kind]))
			var b: AABB = Lib._box(n)
			var k: float = {"ceiling": 0.8, "hall": 1.7, "cage": 0.7}[kind]
			var h := Node3D.new()
			h.add_child(n)
			n.scale = Vector3.ONE * k
			n.position = -Vector3(b.get_center().x, b.end.y, b.get_center().z) * k
			h.transform = at
			for x in h.find_children("*", "GeometryInstance3D", true, false):  # it does not stand in its own light
				x.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			g.show_in(m, h)
			o.look = h
		"bracket":  # a candle on an iron arm; its wall is behind it (+z)
			var h := Heap.new()
			h.block("iron", Vector3(0, -0.02, 0.105), Vector3(0.07, 0.3, 0.016), 0.005)
			h.rod("iron", Vector3(0, -0.1, 0.1), Vector3(0, -0.02, 0.0), 0.009)
			h.turned("iron", Vector3(0, -0.02, 0), [[0.0, 0.0], [0.02, 0.0], [0.055, 0.012], [0.058, 0.022], [0.02, 0.018], [0.0, 0.018]], 12)
			h.turned("white", Vector3(0, -0.005, 0), [[0.017, 0.0], [0.017, 0.1], [0.013, 0.112], [0.0, 0.108]], 10, Color(0.95, 0.88, 0.72))
			var n := h.node(Mats.of)
			n.transform = at
			n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			g.show_in(m, n)
			var f = g.flame(0.07)
			f.position = at * Vector3(0, 0.1, 0)
			g.show_in(m, f)
			o.flames = [f]
		"sconce":
			var h := Heap.new()
			h.block("brass", Vector3(0, 0, 0.012), Vector3(0.09, 0.26, 0.02), 0.006)
			h.rod("brass", Vector3(0, -0.06, 0.02), Vector3(0, -0.02, -0.1), 0.01)
			h.turned("brass", Vector3(0, -0.03, -0.11), [[0.0, 0.0], [0.03, 0.0], [0.035, 0.02], [0.012, 0.03], [0.012, 0.06]], 10)
			h.ball("glass", Vector3(0, 0.08, -0.11), 0.05)
			var n := h.node(Mats.of)
			n.transform = at
			g.show_in(m, n)
	return o


func lights(m: Dictionary) -> void:
	var y := Plan.level(m.l) + Plan.UP
	if m.l == Plan.ATTIC:
		y = Plan.level(m.l) + 2.66
	if m.kind == "corridor":
		for i in m.rects.size():
			var z := p.inside(m, i)
			if i > 0 and m.rects[i] == p.gallery:
				continue
			var n := maxi(1, roundi(maxf(z.size.x, z.size.y) / 6.5))
			for k in n:
				var c := z.position + z.size * (Vector2((k + 0.5) / n, 0.5) if z.size.x > z.size.y else Vector2(0.5, (k + 0.5) / n))
				lamp("cage" if m.l == Plan.CELLAR else "ceiling", Transform3D(Basis(Vector3.UP, 0.0 if z.size.x < z.size.y else PI / 2), Vector3(c.x, y, c.y)), m, 0.9)
	elif m.kind == "hall":
		lamp("hall", Transform3D(Basis(), Vector3(m.hub.x, Plan.level(2) + Plan.UP, m.hub.z)), m, 1.2)
	elif m.kind == "well":
		for l in [1, 3]:
			lamp("cage", Transform3D(Basis(), Vector3(p.well.rects[0].position.x + 1.5, Plan.level(l) + Plan.UP - 0.05, p.north - 0.6)), {"l": l, "id": m.id, "use": "well", "kind": "well"}, 0.8)
		var gone := q.randi() % 5  # one flight may lie in the dark
		for l in 4:
			if l != gone:
				lamp("bracket", Transform3D(Basis(Vector3.UP, PI), Vector3(p.well.rects[0].position.x + 1.5, Plan.level(l) + Plan.H / 2 + 1.75, Plan.THICK / 2 + 0.115)), {"l": l, "id": m.id, "use": "well", "kind": "well"})
	elif m.kind in ["room", "landing"]:
		lamp("cage" if m.style.wall != "paper" else "ceiling", Transform3D(Basis(), Vector3(m.hub.x, y, m.hub.z)), m)


# ---- carpets, pictures, signs ------------------------------------------------------------------------------------------------
func rug(m: Dictionary, c: Vector2, s: Vector2, turn: float, tone := -1) -> void:
	if Heap.blind:
		return
	m.carpet = true
	var z := p.inside(m)
	s = s.min(z.size - Vector2(0.3, 0.3))
	c = c.clamp(z.position + s / 2 + Vector2(0.1, 0.1), z.end - s / 2 - Vector2(0.1, 0.1))
	var h := Heap.new()
	h.quad("rug", Vector3(-s.x / 2, 0, s.y / 2), Vector3(s.x / 2, 0, s.y / 2), Vector3(s.x / 2, 0, -s.y / 2), Vector3(-s.x / 2, 0, -s.y / 2), Vector3.UP)
	var n := h.node(Mats.of)
	n.transform = Transform3D(Basis(Vector3.UP, turn), Vector3(c.x, Plan.level(m.l) + 0.012, c.y))
	n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var tones := [["5c1512", "a8803c", "1b1c33"], ["1d2c4a", "b08a50", "5a1a18"], ["23402e", "b59a5c", "401414"], ["5a3a1a", "c0a060", "2a1712"]]
	var t: Array = tones[tone if tone >= 0 else w.randi() % tones.size()]
	n.set_instance_shader_parameter("size", s)
	n.set_instance_shader_parameter("tone_a", Color(t[0]))
	n.set_instance_shader_parameter("tone_b", Color(t[1]))
	n.set_instance_shader_parameter("tone_c", Color(t[2]))
	g.show_in(m, n)


## Threads across the upper corners.
func webs(m: Dictionary) -> void:
	if Heap.blind or m.kind in ["lift", "well"] or m.l == Plan.ATTIC:
		return
	var z := p.inside(m)
	var y := Plan.level(m.l) + Plan.UP
	if m.kind == "hall":
		y += Plan.H
	for c in [[z.position, Vector2(1, 1)], [Vector2(z.end.x, z.position.y), Vector2(-1, 1)], [z.end, Vector2(-1, -1)], [Vector2(z.position.x, z.end.y), Vector2(1, -1)]]:
		if w.randf() < 0.45:
			continue
		var k := w.randf_range(0.45, 0.95)
		var low := w.randf_range(0.0, 0.06)
		var a := Vector3(c[0].x + 0.03 * c[1].x, y - 0.03 - low, c[0].y + 0.03 * c[1].y)
		var h := Heap.new()
		var u := a + Vector3(k * c[1].x, 0, 0)
		var v := a + Vector3(0, 0, k * c[1].y)
		var d := a + Vector3(0, -k * 0.8, 0)
		for t in [[u, d], [v, d], [u, v]]:
			if w.randf() < 0.7:
				h.quad("web", a + (Vector3(0, -0.02, 0)), t[0], (t[0] + t[1]) / 2 * 1.0, t[1], Vector3.UP, Color.WHITE, Rect2(0, 0, 1, 1))
		var n := h.node(Mats.of)
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		n.set_instance_shader_parameter("seed", w.randf() * 9.0)
		g.show_in(m, n)


func pictures(m: Dictionary) -> void:
	webs(m)
	if m.style.wall != "paper" or m.style.low == "tile" or m.kind in ["well", "lift", "closet"]:
		return
	var many := q.randi_range(1, 3) if m.kind != "corridor" else q.randi_range(3, 6)
	var was := r
	r = q  # only looks
	for i in many:
		var name_: String = ["picture 1", "picture 2", "portrait", "oval", "portrait", "mirror"][q.randi() % 6]
		var o := place(m, size(name_), "wall", {"high": 1.28 + q.randf() * 0.12})
		if o:
			seen(name_, (o.at as Transform3D) * Transform3D(Basis(Vector3.BACK, q.randf_range(-0.05, 0.05)), Vector3.ZERO), m)
	r = was


## A sign painted on a wall. at: on the face of the wall, n: into the room.
func sign_(at: Vector3, n: Vector3, which: int, tint: Color, side := 0.46, turn := 0.0, shine := 0.35) -> void:
	if Heap.blind:
		return
	var h := MeshInstance3D.new()
	var mesh := QuadMesh.new()
	mesh.size = Vector2(side, side)
	h.mesh = mesh
	h.material_override = Mats.of("mark")
	h.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	h.transform = Transform3D(Basis(Vector3.UP.cross(n), Vector3.UP, n) * Basis(Vector3.BACK, turn), at + n * 0.012)
	h.set_instance_shader_parameter("sign_", which)
	h.set_instance_shader_parameter("tint", tint)
	h.set_instance_shader_parameter("seed", at.x * 3.1 + at.z * 1.7 + at.y)
	h.set_instance_shader_parameter("shine", shine)
	g.add_child(h)
