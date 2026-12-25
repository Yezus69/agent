extends RefCounted
## What stands in which room. First what the day's work needs, then what makes it a home.

const Build := preload("res://play/tidy_up/build.gd")
const Style := preload("res://play/tidy_up/style.gd")
const Things := preload("res://play/tidy_up/things.gd")
const Look := preload("res://kit/look.gd")
const UP := Vector3.UP

var g  # the game
var h  # the house
var f  # furnish.gd
var r: RandomNumberGenerator
var s: Dictionary  # the style


func _init(game) -> void:
	g = game
	h = g.house
	f = g.furn
	r = h.r
	s = h.look


func flat(p: Vector3) -> Vector2:
	return Vector2(p.x, p.z)


## A thing one can use, at its place.
func fix(m: Dictionary, n: Node3D, p: Dictionary, size: Vector3) -> void:
	n.game = g
	n.position = p.at
	n.rotation.y = p.yaw
	n.stand = p.get("front", flat(p.at) + p.dir * 0.9)
	n.room = m.id
	g.add_child(n)
	g.uses.append(n)
	g.fixtures.append(n)
	if size != Vector3.ZERO:
		h.solid(p.at, size, m.floor, p.yaw)
		m.tall.append([p.rect, size.y])
	n.aimer = Node3D.new()
	n.add_child(n.aimer)
	n.aimer.global_position = n.point() - UP * 0.15
	Yard.thing(n.aimer, n.kind, {"use": true, "size": Vector3(0.6, 0.3, 0.6)})
	n.set_meta("entry", Yard.things[-1])


func lit(m: Dictionary) -> void:  # a lamp under the ceiling
	var c: Vector2 = m.box.get_center()
	if h.stair and m.use in ["hall", "landing"]:
		c -= h.stair.lean * 0.45
	var at := Vector3(c.x, m.floor * h.HIGH + h.ROOF, c.y)
	var e := Build.size(s.hang[0], s.hang[1])
	f.prop(s.hang[0], s.hang[1], at - UP * e.y, 0.0)
	g.lamps.append(Look.lamp("glow", g, at - UP * (e.y + 0.12), {"power": g.lamp_power, "reach": clampf(m.box.size.length() * 0.85, 3.5, 6.5), "color": g.lamp_color}))


func closet(m: Dictionary, how: String, o := {}) -> Things.Closet:
	var size: Vector3 = {"tall": Vector3(0.9, 1.95, 0.48), "low": Vector3(0.95, 0.86, 0.44), "drawers": Vector3(0.9, 0.84, 0.46)}[how]
	var p: Dictionary = f.against(m, size + Vector3(0.1, 0, 0.02), o)
	if p.is_empty() or not f.take(m, p, true, 0.55):
		return null
	var c := Things.Closet.new()
	c.build(s.wood, s.front if r.randf() < 0.4 else s.wood, how, r, s)
	fix(m, c, p, size)
	g.closets.append(c)
	if how != "tall":
		f.top(m, p.at + UP * size.y, Vector2(size.x, size.z) / 2, p.yaw, p.front, "closet")
		if r.randf() < 0.75:
			var id: String = s.small[r.randi() % s.small.size()]
			var side := 0.3 * (1 if r.randf() < 0.5 else -1)
			f.prop(id, 0.3, p.at + UP * size.y + Basis(UP, p.yaw) * Vector3(side, 0, 0.08), r.randf() * TAU)
			f.tops[-1].used.append(Vector2(side, 0.08))
	return c


# ---- rooms ----------------------------------------------------------------------------------------------------------------------
func kitchen(m: Dictionary) -> void:
	var k: Dictionary = f.kitchen(m)
	var d := Things.Dishwasher.new()
	d.build(s.front)
	var p: Dictionary = k.dish
	fix(m, d, p, Vector3.ZERO)
	var body: StaticBody3D = h.stuff[m.floor]
	d.sill = CollisionShape3D.new()
	d.sill.shape = BoxShape3D.new()
	d.sill.shape.size = Vector3(0.6, 0.12, 0.74)
	d.sill.transform = Transform3D(Basis(UP, p.yaw), p.at + Basis(UP, p.yaw) * Vector3(0, 0.07, -0.68))
	d.sill.disabled = true
	body.add_child(d.sill)
	g.dishwasher = d
	bins(m, flat(p.at))
	if m.box.get_area() > 12.0:
		table(m, m.box.get_center() + k.dir * 0.5, 2 if m.box.get_area() < 16.0 else 4)
	if r.randf() < 0.7:
		closet(m, "tall", {"far": flat(p.at)})
	f.hang(m, "clock/clock_low_poly_a8bf334c", 0.34, 1.72)
	f.board(m, 0.9, Style.some(Style.JARS, 4, r), s.wood)
	f.pictures(m, 1)


func bins(m: Dictionary, near: Vector2) -> void:
	var p: Dictionary = f.against(m, Vector3(1.2, 0.6, 0.36), {"near": near, "front": 0.8, "gap": 0.04})
	if p.is_empty() or not f.take(m, p, true, 0.5):
		p = f.against(m, Vector3(1.2, 0.6, 0.36), {"front": 0.5, "gap": 0.03})
		if p.is_empty() or not f.take(m, p, true, 0.4):
			push_error("no place for the bins")
			return
	var kinds := ["paper", "bottle", "scrap"]
	for i in range(2, 0, -1):
		var j := r.randi() % (i + 1)
		var t: String = kinds[i]
		kinds[i] = kinds[j]
		kinds[j] = t
	for i in 3:
		var b := Things.Bin.new(kinds[i])
		b.build(Style.some({"paper": Style.PAPER, "bottle": Style.BOTTLES, "scrap": Style.SCRAPS}[kinds[i]], 2, r))
		var x := Basis(UP, p.yaw) * Vector3((i - 1) * 0.4, 0, 0)
		var q := p.duplicate()
		q.at = p.at + x
		q.front = p.front + flat(x) * 0.6
		fix(m, b, q, Vector3(0.33, 0.54, 0.31))
		g.bins[kinds[i]] = b


func table(m: Dictionary, want: Vector2, chairs: int) -> void:
	var e: Array = s.table
	var z := Build.size(e[0], e[1])
	if z.x > 1.7:
		e = [e[0], e[1] * minf(1.0, 1.7 / z.x) if e[1] * 1.7 / z.x > 0.68 else 0.7]
		z = Build.size(e[0], e[1])
	var turned = (m.box.size.y > m.box.size.x) == (z.x > z.z)
	var p: Dictionary = f.middle(m, z + Vector3(0.0, 0, 1.0) if chairs else z, want, turned, {"edge": 0.62, "room": 0.0})
	if p.is_empty():
		return
	var whole: Rect2 = p.rect
	p.rect = Rect2(flat(p.at) - (Vector2(z.z, z.x) if turned else Vector2(z.x, z.z)) / 2, Vector2(z.z, z.x) if turned else Vector2(z.x, z.z))
	if not f.take(m, p):
		return
	f.prop(e[0], e[1], p.at, p.yaw)
	h.solid(p.at, z, m.floor, p.yaw)
	f.top(m, p.at + UP * z.y, Vector2(z.x, z.z) / 2, p.yaw, flat(p.at) + p.dir * (z.z / 2 + 0.45), "table")
	m.table = p
	var c := Build.size(s.chair[0], s.chair[1])
	for i in chairs:
		var side := 1 if i % 2 == 0 else -1
		var x := (float(i / 2) - (0.5 if chairs > 2 else 0.0)) * z.x * 0.5
		var out := r.randf_range(0.12, 0.34)
		var q: Vector3 = p.at + Basis(UP, p.yaw) * Vector3(x, 0, side * (z.z / 2 + out))
		var box := Rect2(flat(q) - Vector2(0.24, 0.24), Vector2(0.48, 0.48))
		var cp := {"at": q, "rect": box, "dir": Vector2.ZERO}
		if m.box.encloses(box) and m.taken.all(func(o): return o == p.rect or not o.intersects(box)) and f.fits({"id": m.id, "box": m.box, "taken": [], "doors": m.doors, "wins": [], "use": m.use, "keep": m.get("keep", [])}, box, 0.5) and f.take(m, cp):
			f.prop(s.chair[0], s.chair[1], q, p.yaw + (0.0 if side > 0 else PI) + r.randfn(0, 0.15))
			h.solid(q, Vector3(c.x * 0.9, c.y * 0.55, c.z * 0.9), m.floor, p.yaw)
	if whole.has_area():
		if m.use == "dining" or r.randf() < 0.3:  # what is left of the birthday
			f.prop(Style.pick(Style.CAKES, r), 0.2, p.at + UP * z.y, r.randf() * TAU)
		else:
			f.prop(s.small[0], 0.28, p.at + UP * z.y, r.randf() * TAU)
		f.tops[-1].used.append(Vector2.ZERO)


func living(m: Dictionary) -> void:
	var board: Array = s.board
	var z := Build.size(board[0], board[1])
	var tv: Dictionary = f.piece(m, board, {"middle": true, "wide": 1.7, "front": 1.2})
	var mid: Vector2 = m.box.get_center()
	if tv:
		z = tv.size
		_screen(m, tv, z)
		var sofa: Array = s.sofa
		var size := Build.size(sofa[0], sofa[1])
		var p: Dictionary = f.against(m, size, {"side": -tv.dir, "near": flat(tv.at), "front": 0.5, "gap": 0.05})
		if p.is_empty() or not f.take(m, p):
			p = f.against(m, size, {"near": flat(tv.at) + tv.dir * 2.5, "front": 0.5, "gap": 0.05})
			if p and not f.take(m, p):
				p = {}
		if p:
			f.settle(m, sofa, size, p, {"seat": 0.42})
			f.top(m, p.at + UP * 0.45, Vector2(size.x * 0.4, 0.2), p.yaw, flat(p.at) + p.dir * (size.z / 2 + 0.35), "seat")
			mid = (flat(p.at) + flat(tv.at)) / 2
			f.rug(m, mid, Vector2(2.2, 2.0) if tv.dir.x else Vector2(2.6, 1.8), s.cloth[1], s.cloth[0])
			var low: Array = s.low
			var ls := Build.size(low[0], low[1])
			if ls.x > 1.2:
				low = [low[0], low[1] * 1.2 / ls.x]
				ls = Build.size(low[0], low[1])
			var t: Dictionary = f.middle(m, ls, mid + p.dir * -0.2, tv.dir.x != 0.0, {"edge": 0.7, "room": 0.35})
			if t and f.take(m, t):
				f.prop(low[0], low[1], t.at, t.yaw)
				h.solid(t.at, ls, m.floor, t.yaw)
				f.top(m, t.at + UP * ls.y, Vector2(ls.x, ls.z) / 2, t.yaw, flat(t.at) + t.dir * (ls.z / 2 + 0.4), "table")
	if g.need_shelf == m.use:
		shelf(m)
	closet(m, "low")
	f.piece(m, s.soft, {"corner": true, "seat": 0.42, "near": mid})
	f.piece(m, s.plants[0], {"corner": true, "wide": 0.7})
	var l: Dictionary = f.piece(m, s.lamp, {"corner": true, "wide": 0.5})
	if l:
		g.lamps.append(Look.lamp("glow", g, l.at + UP * (l.size.y - 0.2), {"power": 0.8, "reach": 3.0, "color": g.lamp_color}))
	f.pictures(m, 3)
	garland(m)


func _screen(m: Dictionary, p: Dictionary, z: Vector3) -> void:
	var b := Build.new()
	var o := Transform3D(Basis(UP, p.yaw), p.at + UP * z.y)
	var n := Node3D.new()
	n.transform = o
	g.add_child(n)
	var dark := Build.mat("#15171a", 1.0, Color.WHITE, 0.25)
	b.box(Vector3(0, 0, 0.02), Vector3(0.36, 0.02, 0.2), dark)
	b.box(Vector3(0, 0.02, 0.03), Vector3(0.05, 0.08, 0.04), dark)
	b.box(Vector3(0, 0.09, 0.02), Vector3(1.05, 0.62, 0.035), dark)
	b.box(Vector3(0, 0.105, 0.0), Vector3(1.01, 0.58, 0.012), Build.mat("#1f2a35", 1.0, Color.WHITE, 0.08))
	b.pour(n)
	m.tall.append([p.rect, 1.4])


func garland(m: Dictionary) -> void:  # little flags from the party
	var i0 := r.randi() % 4
	if not Build.seen:
		return
	var q: Rect2 = m.box
	var y: float = m.floor * h.HIGH + 2.42
	var c := [Vector3(q.position.x, y, q.position.y), Vector3(q.end.x, y, q.position.y), Vector3(q.end.x, y, q.end.y), Vector3(q.position.x, y, q.end.y)]
	var b := Build.new()
	for k in 2:
		var a: Vector3 = c[(i0 + k) % 4]
		var e: Vector3 = c[(i0 + k + 1) % 4]
		var mid := Vector3(q.get_center().x, 0, q.get_center().y)
		a += (Vector3(mid.x, a.y, mid.z) - a).normalized() * 0.1
		e += (Vector3(mid.x, e.y, mid.z) - e).normalized() * 0.1
		var n := maxi(6, int(a.distance_to(e) / 0.34))
		var last := a
		for i in range(1, n + 1):
			var t := float(i) / n
			var p := a.lerp(e, t) - UP * 0.36 * sin(PI * t)
			b.tube(last, p, 0.005, Build.mat("#f4efe2"), 4)
			var d := (p - last)
			var x := last + d * 0.12
			var x2 := last + d * 0.88
			var tip := (x + x2) / 2 - UP * 0.24
			var paint: Material = Build.mat("#" + Color.from_hsv(fmod(0.02 + i * 0.19, 1.0), 0.62, 0.95).to_html(false), 1.0, Color.WHITE, 0.7)
			b.quad(paint, tip, x2, x, tip)
			b.quad(paint, tip, x, x2, tip)
			last = p
	b.pour(g)


func shelf(m: Dictionary) -> void:
	var p: Dictionary = f.against(m, Vector3(1.12, 1.95, 0.32), {"front": 0.8})
	if p.is_empty() or not f.take(m, p, true, 0.55):
		return
	var n := Things.Shelf.new()
	n.build(s.wood, g.book_gaps, r)
	fix(m, n, p, Vector3(1.1, 1.92, 0.3))
	g.shelf = n


func toybox(m: Dictionary) -> void:
	var p: Dictionary = f.against(m, Vector3(1.0, 0.5, 0.52), {"front": 0.8, "gap": 0.12})
	if p.is_empty() or not f.take(m, p, true, 0.5):
		return
	var n := Things.ToyBox.new()
	n.build(s.wood, s.cloth[2], s, r, Style.some(Style.TOYS, 4, r))
	fix(m, n, p, Vector3(0.95, 0.44, 0.5))
	g.toybox = n


func bed(m: Dictionary, two: bool, chore: bool) -> void:
	var w := 1.6 if two else 1.1
	var p := {}
	for side in [1.3, 0.75]:
		p = f.against(m, Vector3(w + side, 1.0, 2.05), {"front": 0.75, "middle": side > 1.0})
		if p:
			var off := 0.0 if side > 1.0 else (0.37 if r.randf() < 0.5 else -0.37)
			p.at += Basis(UP, p.yaw) * Vector3(off, 0, 0)
			var half := Vector2(1.02, w / 2) if p.dir.x else Vector2(w / 2, 1.02)
			var side_rect: Rect2 = p.rect
			p.rect = Rect2(flat(p.at) - half, half * 2)
			if f.take(m, p, true, 0.45):
				m.get_or_add("keep", []).append(side_rect)
				break
			p = {}
	if p.is_empty():
		return
	var n := Things.Bed.new()
	n.build(s.wood, s.cloth[0] if two else s.cloth[2], Build.mat("fabric/cotton_jersey_diff", 0.4, Color("#f4f2ec")), two)
	if not chore:
		n.pulled = [true, true]
		n._sheet()
	fix(m, n, p, Vector3.ZERO)
	h.solid(p.at, Vector3(w, 0.5, 2.0), m.floor, p.yaw)
	h.solid(p.at + Basis(UP, p.yaw) * Vector3(0, 0, 0.98), Vector3(w, 0.98, 0.06), m.floor, p.yaw)
	m.tall.append([p.rect, 1.0])
	if chore:
		g.bed = n
	else:
		g.uses.erase(n)
		var e: Array = ["pillow/pillow_287c3f62", 0.0]
		for i in (2 if two else 1):
			f.prop(e[0], Build.size(e[0]).y * 0.52 / Build.size(e[0]).x, p.at + Basis(UP, p.yaw) * Vector3((i - (0.5 if two else 0.0)) * 0.72, 0.5, 0.66), p.yaw)
	m.bed = n


func night(m: Dictionary) -> void:
	if not m.has("bed"):
		return
	var b: Node3D = m.bed
	var z := Build.size(s.night[0], s.night[1])
	for e in [-1.0, 1.0]:
		var at: Vector3 = b.position + b.basis * Vector3(e * (b.size.x / 2 + z.x / 2 + 0.08), 0, 1.0 - z.z / 2)
		var half := (Vector2(z.x, z.z) if absf(b.basis.x.x) > 0.5 else Vector2(z.z, z.x)) / 2
		var q := Rect2(flat(at) - half, half * 2)
		if m.box.encloses(q) and f.fits({"id": m.id, "box": m.box, "taken": m.taken, "doors": m.doors, "wins": [], "use": m.use}, q, 0.5) and f.take(m, {"rect": q}):
			f.prop(s.night[0], s.night[1], at, b.rotation.y)
			h.solid(at, z, m.floor, b.rotation.y)
			if e > 0 or r.randf() < 0.4:
				f.prop(s.lamp2[0], s.lamp2[1], at + UP * z.y, r.randf() * TAU)
				g.lamps.append(Look.lamp("glow", g, at + UP * (z.y + s.lamp2[1] * 0.8), {"power": 0.6, "reach": 2.4, "color": g.lamp_color}))


func bedroom(m: Dictionary) -> void:
	bed(m, m.box.get_area() > 11.0, g.chores.has("bed"))
	night(m)
	closet(m, "tall")
	closet(m, "drawers")
	if g.need_shelf == m.use:
		shelf(m)
	f.rug(m, m.box.get_center(), Vector2(1.8, 1.4), s.cloth[1], s.cloth[2])
	f.piece(m, s.plants[1], {"corner": true, "wide": 0.6})
	f.pictures(m, 2)


func kid(m: Dictionary) -> void:
	toybox(m)
	bed(m, false, false)
	closet(m, "drawers")
	f.rug(m, m.box.get_center(), Vector2(1.7, 1.7), s.cloth[0], s.cloth[1])
	garland(m)
	f.pictures(m, 2)


func nursery(m: Dictionary) -> void:
	cot(m)
	closet(m, "drawers")
	f.piece(m, s.soft, {"corner": true, "seat": 0.42})
	f.rug(m, m.box.get_center(), Vector2(1.6, 1.3), s.cloth[2], s.cloth[0])
	f.piece(m, s.plants[2], {"corner": true, "wide": 0.55})
	f.pictures(m, 2)


func cot(m: Dictionary) -> void:
	var p: Dictionary = f.against(m, Vector3(1.15, 0.9, 0.7), {"front": 0.8, "gap": 0.05})
	if p.is_empty() or not f.take(m, p, true, 0.5):
		return
	var n := Things.Cot.new()
	n.build(s.wood, s.cloth[1], Build.mat("fabric/cotton_jersey_diff", 0.4, Color("#fbfaf4")))
	fix(m, n, p, Vector3(1.1, 0.95, 0.62))
	g.cot = n


func office(m: Dictionary) -> void:
	var z := Build.size(s.desk[0], s.desk[1])
	var d: Dictionary = f.piece(m, s.desk, {"wide": 1.5, "front": 0.9, "top": true})
	if d:
		z = d.size
		f.prop(s.lamp2[0], s.lamp2[1], d.at + UP * z.y + Basis(UP, d.yaw) * Vector3(z.x * 0.36, 0, z.z * 0.2), d.yaw)
		f.tops[-1].used.append(Vector2(z.x * 0.36, 0.1))
		f.prop("laptop/lenovo_yoga_2_11", 0.2, d.at + UP * z.y + Basis(UP, d.yaw) * Vector3(-z.x * 0.08, 0, 0.02), d.yaw)
		f.tops[-1].used.append(Vector2(-z.x * 0.08, 0.02))
		var c := Build.size(s.chair[0], s.chair[1])
		var at: Vector3 = d.at + Vector3(d.dir.x, 0, d.dir.y) * (z.z / 2 + 0.28)
		var q := Rect2(flat(at) - Vector2(0.24, 0.24), Vector2(0.48, 0.48))
		if f.take(m, {"rect": q}):
			f.prop(s.chair[0], s.chair[1], at, d.yaw + r.randf_range(-0.7, 0.7))
			h.solid(at, Vector3(c.x * 0.9, c.y * 0.55, c.z * 0.9), m.floor, d.yaw)
	if g.need_shelf == m.use:
		shelf(m)
	closet(m, "low")
	f.piece(m, s.plants[3], {"corner": true, "wide": 0.6})
	f.rug(m, m.box.get_center(), Vector2(1.8, 1.4), s.cloth[1], s.cloth[0])
	f.pictures(m, 2)


func dining(m: Dictionary) -> void:
	table(m, m.box.get_center(), 4)
	if g.need_shelf == m.use:
		shelf(m)
	closet(m, "low")
	f.piece(m, s.plants[3], {"corner": true, "wide": 0.6})
	f.pictures(m, 2)
	garland(m)


func utility(m: Dictionary) -> void:
	var z := Build.size(s.washer, 0.86)
	var p: Dictionary = f.against(m, Vector3(z.x + 0.06, z.y, z.z + 0.06), {"front": 0.9})
	if p and f.take(m, p, true, 0.55):
		var w := Things.Washer.new()
		w.build(s.washer, s.cloth)
		fix(m, w, p, z)
		g.washer = w
	closet(m, "tall")
	if r.randf() < 0.6:
		closet(m, "low")
	f.board(m, 1.1, Style.some(Style.CLEAN, 5, r), s.wood)
	f.board(m, 0.8, [["containers_storage/cardboard_box_01", 0.22], ["towel/provence_bath_towel_royal_blue", 0.09], ["towel/home_fashions_washcloth_olive_green", 0.06]], s.wood)
	f.piece(m, [Style.pick(Style.BUCKETS, r), 0.33], {"corner": true})
	if r.randf() < 0.6:
		f.piece(m, ["tools_equipment/wooden_ladder", 1.3], {"wide": 0.8})
	f.hang(m, "clock/cc0_wall_clock_3_8c95c5e8", 0.32, 1.75)
	f.rug(m, m.box.get_center(), Vector2(1.3, 0.9), s.cloth[1], s.cloth[2])


func bath(m: Dictionary) -> void:
	var t: Dictionary = f.piece(m, s.tub, {"front": 0.6, "corner": true})
	var b: Dictionary = f.piece(m, s.basin, {"front": 0.7, "wide": 0.8})
	f.piece(m, s.toilet, {"front": 0.6, "wide": 0.5})
	if b and Build.seen:  # a mirror over the basin
		var q := Build.new()
		var n := Node3D.new()
		n.position = b.at
		n.rotation.y = b.yaw
		g.add_child(n)
		var back: float = b.size.z / 2 + 0.015
		q.box(Vector3(0, 1.2, back - 0.01), Vector3(0.6, 0.8, 0.03), s.wood)
		q.box(Vector3(0, 1.235, back - 0.03), Vector3(0.53, 0.73, 0.012), Build.metal(Color("#dfe8ee"), 0.06))
		q.pour(n)
	if t or b:
		closet(m, "low")
	f.hang(m, "ultimatehomeinterior/bathroom_towel", 0.4, 0.95)
	f.hang(m, "ultimatehomeinterior/bathroom_towel", 0.34, 1.05)
	f.board(m, 0.8, Style.some(Style.WASH, 4, r), s.wood)
	f.piece(m, s.plants[1], {"corner": true, "wide": 0.45})
	f.rug(m, m.box.get_center(), Vector2(1.1, 0.8), s.cloth[1], s.cloth[1])


func dock(m: Dictionary) -> void:
	var p: Dictionary = f.against(m, Vector3(0.8, 1.2, 0.2), {"front": 0.9, "far": g.house.front.at, "gap": 0.03})
	if p.is_empty() or not f.take(m, p, true, 0.36):
		p = f.against(m, Vector3(0.72, 1.2, 0.16), {"front": 0.6})
		if p.is_empty() or not f.take(m, p, true, 0.34):
			push_error("no place for the charging station")
			return
	var n := Things.Dock.new()
	n.build()
	fix(m, n, p, Vector3(0.44, 1.15, 0.12))
	n.stand = flat(p.at) + p.dir * 0.4
	g.dock = n
	g.dock_dir = p.dir


func hall(m: Dictionary) -> void:
	dock(m)
	if g.need_shelf == m.use:
		shelf(m)
	closet(m, "tall" if r.randf() < 0.6 else "low")
	shoes(m)
	f.piece(m, s.plants[1], {"corner": true, "wide": 0.45})
	f.hang(m, "decor_art/ornate_mirror_01", 0.8, 1.05)
	f.pictures(m, 2)
	f.hang(m, "clock/clock_low_poly_a8bf334c", 0.34, 1.72)
	var c: Vector2 = m.box.get_center()
	if h.stair:
		c -= h.stair.lean * 0.5
	f.rug(m, c, Vector2(1.0, m.box.size.y * 0.55) if m.box.size.y > m.box.size.x else Vector2(m.box.size.x * 0.55, 1.0), s.cloth[0], s.cloth[1])


func shoes(m: Dictionary) -> void:  # by the front door
	var p: Dictionary = f.against(m, Vector3(0.75, 0.3, 0.34), {"near": h.front.at, "gap": 0.02, "front": 0.3})
	if p.is_empty() or not f.take(m, p):
		return
	h.solid(p.at, Vector3(0.75, 0.2, 0.34), m.floor, p.yaw)
	var turn := Basis(UP, p.yaw)
	var some := Style.some(Style.BOOTS, 2, r)
	for i in 2:
		for k in 2:
			f.prop(some[i], Build.size(some[i]).y, p.at + UP * 0.02 + turn * Vector3(-0.27 + 0.34 * i + 0.14 * k, 0, 0.02), p.yaw + r.randfn(0, 0.12) + PI)
	if Build.seen:
		var b := Build.new()
		b.box(p.at, Vector3(0.75, 0.018, 0.34) if p.dir.y else Vector3(0.34, 0.018, 0.75), Build.mat("fabric/cotton_jersey_diff", 0.3, Color("#4a4d50")), "b")
		b.pour(g)


func landing(m: Dictionary) -> void:
	if g.need_shelf == m.use:
		shelf(m)
	closet(m, "low")
	f.piece(m, s.plants[2], {"corner": true, "wide": 0.45})
	f.pictures(m, 3)


# ---- outside ----------------------------------------------------------------------------------------------------------------------
func garden() -> void:
	var q: Rect2 = h.garden
	var out: Vector2 = h.back
	var c := q.get_center()
	var way := Vector3(out.x, 0, out.y)
	var side := Vector3(absf(out.y), 0, absf(out.x))
	var b := Build.new()
	b.cut = 8.0
	# stones behind the house
	var edge: Vector2 = c - out * (q.size.x if out.x else q.size.y) / 2
	var long := q.size.y if out.x else q.size.x
	var at := Vector3(edge.x, -0.04, edge.y) + way * 1.0
	b.box(at, side * long + way.abs() * 2.0 + UP * 0.045, s.stone, "b")
	# a fence of boards around
	var paint: Material = Build.mat("wood/wood_planks_wall", 1.6, Color("#d8c8a8"))
	var corners := [Vector2(q.position.x, q.position.y), Vector2(q.end.x, q.position.y), q.end, Vector2(q.position.x, q.end.y)]
	for i in 4:
		var a: Vector2 = corners[i]
		var e: Vector2 = corners[(i + 1) % 4]
		var mid := (a + e) / 2
		if mid.distance_to(edge) < 0.5:
			continue
		var d := (e - a).normalized()
		var l := a.distance_to(e)
		var n := int(l / 0.16)
		h.solid(Vector3(mid.x, -0.1, mid.y), Vector3(absf(d.x) * l + 0.08, 2.4, absf(d.y) * l + 0.08), 0)
		for k in n:
			var p := a + d * l * (k + 0.5) / n
			b.box(Vector3(p.x, 0.04, p.y), Vector3(absf(d.x) * 0.13 + 0.022, 1.25 + 0.05 * (k % 2), absf(d.y) * 0.13 + 0.022), paint, "b")
		for y in [0.3, 1.0]:
			b.box(Vector3(mid.x, y, mid.y), Vector3(absf(d.x) * l + 0.05, 0.08, absf(d.y) * l + 0.05), paint)
		for k in int(l / 2.0) + 1:
			var p := a + d * minf(l, k * 2.0)
			b.box(Vector3(p.x, -0.02, p.y), Vector3(0.1, 1.42, 0.1), paint, "b")
	b.pour(g)
	# the line
	var n := Things.Line.new()
	n.many = maxi(2, g.garments)
	n.build()
	var spot := c + out * 0.5 + Vector2(side.x, side.z) * r.randf_range(-1.5, 1.5)
	var p := {"at": Vector3(spot.x, 0, spot.y), "dir": -out, "yaw": f.yaw_of(-out), "rect": Rect2(spot, Vector2.ZERO), "front": spot - out * 0.75}
	fix({"id": -1, "floor": 0, "tall": []}, n, p, Vector3.ZERO)
	g.line = n
	for x in [-n.long / 2 - 0.25, n.long / 2 + 0.25]:
		var post: Vector3 = p.at + Basis(UP, p.yaw) * Vector3(x, 0, 0)
		h.solid(post, Vector3(0.09, 2.0, 0.09), 0)
		f._fill(0, Rect2(flat(post) - Vector2(0.32, 0.32), Vector2(0.64, 0.64)), true)
	# a light beside the garden door and small ones on a string over the line
	var b3 := Build.new()
	var glow: Material = Build.glow(Color("#ffd890"), 2.2)
	for d in h.doors:
		if d.garden:
			var u := Vector3(absf(d.dir.y), 0, absf(d.dir.x))
			var w: Vector3 = Vector3(d.at.x, 2.05, d.at.y) + Vector3(d.dir.x, 0, d.dir.y) * 0.2 + u * 0.75
			b3.ball(w, 0.09, glow, 1.2, 12)
			b3.box(w + UP * 0.1, Vector3(0.12, 0.03, 0.12), Build.mat("#24262b", 1.0, Color.WHITE, 0.5))
			g.lamps.append(Look.lamp("glow", g, w + Vector3(d.dir.x, 0, d.dir.y) * 0.25, {"power": g.lamp_power * 1.2, "reach": 6.5, "color": g.lamp_color}))
	var a0: Vector3 = p.at + Basis(UP, p.yaw) * Vector3(-n.long / 2 - 0.25, 2.0, 0)
	var a1: Vector3 = p.at + Basis(UP, p.yaw) * Vector3(n.long / 2 + 0.25, 2.0, 0)
	var old := a0
	for k in 13:
		var q3 := a0.lerp(a1, k / 12.0) + UP * (0.42 - 0.3 * sin(PI * k / 12.0))
		if k > 0:
			b3.tube(old, q3, 0.006, Build.mat("#24262b"), 4)
		b3.ball(q3 - UP * 0.04, 0.035, glow, 1.3, 8)
		old = q3
	b3.pour(g)
	g.lamps.append(Look.lamp("glow", g, (a0 + a1) / 2 - Vector3(out.x, 0, out.y) * 1.4 + UP * 0.25, {"power": g.lamp_power * 0.9, "reach": 6.5, "color": g.lamp_color}))
	# trees and bushes inside along the fence and outside of it
	var hue := 0
	for i in 26:
		var a := r.randf() * TAU
		var far := r.randf_range(12.0, 24.0)
		var mid := Vector2(h.wide, h.deep) / 2
		var t := mid + Vector2(cos(a), sin(a)) * far
		if q.grow(1.5).has_point(t) or Rect2(-3, -3, h.wide + 6, h.deep + 6).has_point(t):
			continue
		var e: Array = s.trees[hue % s.trees.size()]
		hue += 1
		f.prop(e[0], e[1] * r.randf_range(0.8, 1.25), Vector3(t.x, -0.05, t.y), r.randf() * TAU)
	var taken: Array = []
	for i in 7:
		var e: Array = s.bushes[r.randi() % s.bushes.size()]
		var z := Build.size(e[0], e[1])
		var w := r.randf_range(-0.45, 0.45) * long
		var t: Vector2
		if r.randf() < 0.6:
			t = c + out * ((q.size.x if out.x else q.size.y) / 2 - 0.55) + Vector2(side.x, side.z) * w
		else:
			t = c + Vector2(side.x, side.z) * (long / 2 - 0.5) * (1 if r.randf() < 0.5 else -1) + out * r.randf_range(-0.5, 3.0)
		if taken.any(func(o): return o.distance_to(t) < 1.2) or t.distance_to(spot) < 2.4:
			continue
		taken.append(t)
		f.prop(e[0], e[1], Vector3(t.x, -0.04, t.y), r.randf() * TAU)
		h.solid(Vector3(t.x, 0, t.y), Vector3(0.6, 0.8, 0.6), 0)
		f._fill(0, Rect2(t - Vector2(0.6, 0.6), Vector2(1.2, 1.2)), true)
		z.x = 0.0
	# the way to the street
	var fr: Vector2 = h.front.at
	var fd: Vector2 = h.front.dir
	var b2 := Build.new()
	for i in 9:
		var p2 := fr + fd * (0.9 + i * 0.95)
		b2.box(Vector3(p2.x, -0.03, p2.y), Vector3(1.1 if fd.y else 0.8, 0.035, 0.8 if fd.y else 1.1), s.stone, "b", 0.04 * (i % 3 - 1))
	b2.pour(g)


func all() -> void:
	var order: Array = h.rooms.duplicate()
	for m in order:
		match m.use:
			"hall": hall(m)
			"landing": landing(m)
			"kitchen": kitchen(m)
			"living": living(m)
			"utility": utility(m)
			"kid": kid(m)
			"bedroom": bedroom(m)
			"nursery": nursery(m)
			"office": office(m)
			"dining": dining(m)
			"bath": bath(m)
	garden()
	for m in order:
		lit(m)
