extends RefCounted
## THE HOUSE and its garden, another one every time: floors, rooms, ways in, what stands in the rooms, lamps and carpets.
## First the plan is cut on squares of one metre with the street side at z = 0, then the whole is turned and mirrored one of eight ways.

const Place := preload("res://kit/place.gd")
const Plan := preload("res://play/vault_job/plan.gd")
const Uses := preload("res://kit/place_uses.gd")
const HIGH := 4.0
const WALL := 0.3

var g: Node3D  # the game
var r: RandomNumberGenerator
var p: Node3D  # the kit's place
var plan
var kind := "gallery"  # gallery bank villa
var form := "spine"  # spine ring wings
var vault_on := "cellar"  # cellar ground up
var W := 24  # squares, before turning
var D := 18
var turn := 0  # 0-7
var ground := 0  # number of the floor that lies on the ground
var tops := []  # Rect2i of each part of the roof with the floor number it covers: [rect, floor]
var named := {}  # "hall" "kitchen" "office a" "office b" "guard" "fuse" "laser" "vault" -> room
var ways_in := []  # {kind, link, room, out, spot}
var lot := Rect2()  # the garden in metres
var front := Vector2i(0, -1)
var stuff := {}
var lamps := []  # {at, reach, room, node, power}
var carpets := []  # {box: Rect2, y}
var gate := {}
var seen := DisplayServer.get_name() != "headless"


func _init(game: Node3D, chance: RandomNumberGenerator) -> void:
	g = game
	r = chance


func pick(a: Array):
	return a[r.randi() % a.size()]


# ---- eight ways round ------------------------------------------------------------------------------------------------
func _t(c: Vector2i) -> Vector2i:
	var x := c.x if not turn & 1 else W - 1 - c.x
	var z := c.y if not turn & 2 else D - 1 - c.y
	return Vector2i(z, x) if turn & 4 else Vector2i(x, z)


func _td(d: Vector2i) -> Vector2i:
	var x := d.x if not turn & 1 else -d.x
	var z := d.y if not turn & 2 else -d.y
	return Vector2i(z, x) if turn & 4 else Vector2i(x, z)


func _tr(q: Rect2i) -> Rect2i:
	var a := _t(q.position)
	var b := _t(q.end - Vector2i.ONE)
	return Rect2i(a.min(b), (a - b).abs() + Vector2i.ONE)


# ---- the plan ---------------------------------------------------------------------------------------------------------
func room(use: String, f: int, q: Rect2i, levels := 1) -> Dictionary:
	return plan.add_room(use, f, plan.squares(_tr(q)), levels)


## n squares cut into pieces of lo to hi.
func cut(n: int, lo: int, hi: int) -> Array:
	if n < lo:
		return []
	var k := clampi(roundi(n / r.randf_range(lo + 0.8, hi)), 1, maxi(1, n / lo))
	var out := []
	for i in k:
		out.append(lo)
	var rest: int = n - k * lo
	while rest > 0:
		out[r.randi() % k] += 1
		rest -= 1
	return out


func stairs(q: Rect2i, dir: Vector2i, f: int, levels: int) -> Dictionary:
	var m := room("stairs", f, q, levels)
	m.shape = "turn"
	m.dir = _td(dir)
	m.turn = 1 if r.randf() < 0.5 else -1
	m.strip = 1
	for l in levels:
		for x in q.size.x:
			var e := Vector2i(q.position.x + x, q.position.y if dir.y > 0 else q.end.y - 1)
			if dir.x != 0:
				e = Vector2i(q.position.x if dir.x > 0 else q.end.x - 1, q.position.y + x) if x < q.size.y else Vector2i(-1, -1)
			if e.x >= 0:
				var t := _t(e)
				plan.hole.erase(Vector3i(t.x, f + l, t.y))
	return m


## A row of rooms along x: `keep` [from, wide] stays free (stairs), pair: the laser room and the vault at the end farther from the stairs.
func row(f: int, q: Rect2i, keep: Vector2i, pair: bool) -> void:
	var parts := [Vector2i(q.position.x, keep.x - q.position.x), Vector2i(keep.x + keep.y, q.end.x - keep.x - keep.y)] if keep.y > 0 else [Vector2i(q.position.x, q.size.x)]
	var best := 0
	for i in parts.size():
		if parts[i].y > parts[best].y:
			best = i
	for i in parts.size():
		var a: Vector2i = parts[i]
		if a.y < 4:
			continue
		if pair and i == best and a.y >= 10:
			var v := 5
			var l := clampi(a.y - v if a.y < 15 else r.randi_range(6, 7), 5, 8)
			var rest: int = a.y - v - l
			if rest > 0 and rest < 5:  # too narrow for a room: the two take it
				v += mini(rest, 1)
				l += rest - mini(rest, 1)
			var at_end: bool = keep.y == 0 or a.x > keep.x
			var vx := a.x + a.y - v if at_end else a.x
			var lx := vx - l if at_end else vx + v
			named.vault = room("vault", f, Rect2i(vx, q.position.y, v, q.size.y))
			named.laser = room("laser", f, Rect2i(lx, q.position.y, l, q.size.y))
			a = Vector2i(a.x, a.y - v - l) if at_end else Vector2i(lx + l, a.y - v - l)
			pair = false
		var x := a.x
		var some := cut(a.y, 5, 9)
		if some.is_empty() and a.y > 0:
			some = [a.y]
		for w in some:
			room("", f, Rect2i(x, q.position.y, w, q.size.y))
			x += w


func lay_out() -> void:
	for tries in 12:
		named = {}
		ways_in = []
		tops = []
		_lay_out()
		if _sound():
			return
		p.free()


## Can one get everywhere, and is every room a room?
func _sound() -> bool:
	if _reach().size() < plan.rooms.size() or ways_in.size() < 3:
		return false
	for k in ["hall", "kitchen", "office a", "office b", "guard", "fuse", "laser", "vault"]:
		if not named.has(k):
			return false
	return plan.rooms.all(func(m): return mini(m.rect.size.x, m.rect.size.y) >= 3)


func _lay_out() -> void:
	turn = r.randi() % 8
	kind = pick(["gallery", "bank", "villa"])
	form = pick(["spine", "ring", "wings", "spine", "ring"])
	vault_on = pick(["cellar", "cellar", "ground", "up"])
	if form == "wings" and vault_on == "ground":
		vault_on = "up"
	ground = 1 if vault_on == "cellar" else 0
	p = Place.new()
	p.name = "Place"
	g.add_child(p)
	p.start(r, {"style": "real"})
	plan = Plan.new(p, {"cell": 1.0, "high": HIGH, "thick": WALL})
	plan.ground = ground
	while plan.grid.size() < ground:
		plan.grid.append({})
	call("_" + form)
	_connect()
	_uses()
	_openings()
	plan._names()
	plan.first = named.hall.id
	plan.last = named.vault.id


func _spine() -> void:
	var hw := r.randi_range(8, 10)
	var hd := r.randi_range(7, 9)
	var bd := r.randi_range(7, 8)
	var left := r.randi_range(6, 9)
	var right := r.randi_range(6, 9)
	if r.randf() < 0.3:
		left = 0
		right = r.randi_range(12, 15)
	W = left + hw + right
	D = hd + 3 + bd
	var sx := r.randi_range(5, W - 4 - 11) if r.randf() < 0.5 and W >= 21 else 0
	for f in [ground, ground + 1]:
		room("corridor", f, Rect2i(0, hd, W, 3))
		if f == ground:
			named.hall = room("hall", f, Rect2i(left, 0, hw, hd), 2)
		for q in [Rect2i(0, 0, left, hd), Rect2i(left + hw, 0, right, hd)]:
			row(f, q, Vector2i.ZERO, false)
		row(f, Rect2i(0, hd + 3, W, bd), Vector2i(sx, 4), vault_on == ("ground" if f == ground else "up"))
	_cellar(Rect2i(0, hd, W, 3), Rect2i(0, hd + 3, W, bd), sx)
	stairs(Rect2i(sx, hd + 3, 4, bd), Vector2i(0, 1), 0, ground + 2)
	tops = [[Rect2i(0, 0, W, D), ground + 2]]


## Below the ground: a passage, the fuse room, the laser room and the vault.
func _cellar(passage: Rect2i, strip: Rect2i, sx: int) -> void:
	if vault_on != "cellar":
		return
	var to_right: bool = strip.end.x - sx - 4 >= sx - strip.position.x
	var l := r.randi_range(6, 7)
	var a := sx if to_right else maxi(strip.position.x, sx - l - 5)
	var b := mini(strip.end.x, sx + 4 + l + 5) if to_right else sx + 4
	var vx := b - 5 if to_right else a
	var lx := vx - l if to_right else vx + 5
	named.vault = room("vault", 0, Rect2i(vx, strip.position.y, 5, strip.size.y))
	named.laser = room("laser", 0, Rect2i(lx, strip.position.y, l, strip.size.y))
	var more := 0
	if to_right and sx - strip.position.x >= 5:
		more = mini(6, sx - strip.position.x)
		room("", 0, Rect2i(sx - more, strip.position.y, more, strip.size.y))
		a = sx - more
	elif not to_right and strip.end.x - sx - 4 >= 5:
		more = mini(6, strip.end.x - sx - 4)
		room("", 0, Rect2i(sx + 4, strip.position.y, more, strip.size.y))
		b = sx + 4 + more
	room("corridor", 0, Rect2i(a, passage.position.y, b - a, 3))
	if passage.position.y >= 5 and strip.position.y > passage.position.y:  # a store on the other side of the passage
		var w := r.randi_range(6, 8)
		var x := clampi(sx + r.randi_range(-2, 2), a, maxi(a, b - w))
		room("", 0, Rect2i(x, passage.position.y - 6 if passage.position.y >= 6 else 0, mini(w, b - x), mini(6, passage.position.y)))


func _ring() -> void:
	var aw := r.randi_range(7, 9)
	var ad := r.randi_range(7, 8)
	var dl := r.randi_range(6, 7)
	var dr := r.randi_range(6, 7) if r.randf() < 0.6 else 0
	var db := r.randi_range(7, 8)
	W = dl + aw + 6 + dr
	D = ad + 6 + db
	var sx := clampi(dl + r.randi_range(0, 2), 5, W - 15) if W - 4 >= 16 else 0
	if r.randf() < 0.4:
		sx = 0
	for f in [ground, ground + 1]:
		var n := room("corridor", f, Rect2i(dl, 0, aw + 6, 3))
		var s := room("corridor", f, Rect2i(dl, 3 + ad, aw + 6, 3))
		var a := room("corridor", f, Rect2i(dl, 3, 3, ad))
		var b := room("corridor", f, Rect2i(dl + 3 + aw, 3, 3, ad))
		for e in [[n, a], [n, b], [s, a], [s, b]]:
			plan.join(e[0].id, e[1].id, "open", f)
		if f == ground:
			named.hall = room("hall", f, Rect2i(dl + 3, 3, aw, ad), 2)
			for e in [n, s, a, b]:
				plan.join(named.hall.id, e.id, "open", f)
		for q in [Rect2i(0, 0, dl, D - db), Rect2i(W - dr, 0, dr, D - db)]:
			if q.size.x > 0:
				var z := 0
				for w in cut(q.size.y, 5, 8):
					room("", f, Rect2i(q.position.x, z, q.size.x, w))
					z += w
		row(f, Rect2i(0, D - db, W, db), Vector2i(sx, 4), vault_on == ("ground" if f == ground else "up"))
	_cellar(Rect2i(dl, 3 + ad, aw + 6 + dr, 3) if sx >= dl else Rect2i(0, 3 + ad, W, 3), Rect2i(0, D - db, W, db), sx)
	var m := stairs(Rect2i(sx, D - db, 4, db), Vector2i(0, 1), 0, ground + 2)
	m.far = sx < dl
	tops = [[Rect2i(0, 0, W, D), ground + 2]]


func _wings() -> void:
	var rd := r.randi_range(6, 7)
	var hs := rd + 3
	var la := r.randi_range(16, 18)
	var lb := r.randi_range(11, 14)
	W = hs + la
	D = hs + lb
	var low := r.randf() < 0.65  # the second wing has one storey
	var sx := hs if r.randf() < 0.5 else hs + la - 4
	named.hall = room("hall", ground, Rect2i(0, 0, hs, hs), 2)
	for f in [ground, ground + 1]:
		room("corridor", f, Rect2i(hs, rd, la, 3))
		row(f, Rect2i(hs, 0, la, rd), Vector2i(sx, 4), vault_on == ("ground" if f == ground else "up"))
		if f == ground or not low:
			room("corridor", f, Rect2i(rd, hs, 3, lb))
			var z := hs
			for w in cut(lb, 5, 8):
				room("", f, Rect2i(0, z, rd, w))
				z += w
	_cellar(Rect2i(hs, rd, la, 3), Rect2i(hs, 0, la, rd), sx)
	stairs(Rect2i(sx, 0, 4, rd), Vector2i(0, -1), 0, ground + 2)
	tops = [[Rect2i(0, 0, hs, hs), ground + 2], [Rect2i(hs, 0, la, hs), ground + 2], [Rect2i(0, hs, hs, lb), ground + (1 if low else 2)]]


# ---- who is next to whom -----------------------------------------------------------------------------------------------
func _linked(a: int, b: int) -> bool:
	return plan.links.any(func(l): return l.a == a and l.b == b or l.a == b and l.b == a)


func _connect() -> void:
	var halls: Array = plan.rooms.filter(func(m): return m.use in ["corridor", "hall"])
	for m in plan.rooms:
		if m.use == "stairs":
			for l in m.levels:
				var done := false
				for o in halls:
					if o.use == "corridor" and o.floor == m.floor + l and not done and plan.shared(o.id, m.id, o.floor).size() >= 3:
						plan.join(o.id, m.id, "open", o.floor)
						done = true
				if not done:  # it lies aside: a doorway from whatever room is before it
					for o in plan.rooms:
						if not done and o.floor == m.floor + l and o.use not in ["stairs", "vault", "laser"]:
							var e: Array = plan.shared(o.id, m.id, o.floor).filter(func(x): return not plan.hole.has(Vector3i(x[0].x + x[1].x, o.floor, x[0].y + x[1].y)))
							if e.size() >= 1:
								var k: Array = e[e.size() / 2]
								plan.link(o.id, m.id, "arch", o.floor, k[0], k[1])
								done = true
		elif m.use == "corridor":
			for o in halls:
				if o.id != m.id and o.use == "hall" and not _linked(o.id, m.id):
					for f in [m.floor]:
						if plan.shared(o.id, m.id, f).size() >= 2:
							if f > o.floor:
								plan.link(m.id, o.id, "rail", f)
							else:
								plan.join(o.id, m.id, "arch", f)
				elif o.id > m.id and o.use == "corridor" and o.floor == m.floor and not _linked(o.id, m.id) and plan.shared(o.id, m.id, m.floor).size() >= 2:
					plan.join(o.id, m.id, "open", m.floor)
		elif m.use != "hall" and m.use != "vault":
			var got := 0
			for o in halls:
				if o.floor == m.floor and plan.shared(o.id, m.id, m.floor).size() >= 3 and (m.use != "laser" or got == 0 and o.use == "corridor"):
					if m.use == "laser":
						var e: Array = plan.shared(o.id, m.id, m.floor)
						var v: Vector2 = Vector2(named.vault.rect.get_center())
						e.sort_custom(func(x, y): return Vector2(x[0]).distance_to(v) > Vector2(y[0]).distance_to(v))
						plan.link(o.id, m.id, "door", m.floor, e[1][0], e[1][1])
						got += 1
					elif o.use == "corridor" and got == 0 or o.use == "hall" and r.randf() < 0.55:
						if plan.join(o.id, m.id, "door", m.floor):
							got += 1
	plan.join(named.laser.id, named.vault.id, "door", named.vault.floor)
	plan.links[-1].safe = true
	var plain: Array = plan.rooms.filter(func(m): return m.use not in ["corridor", "hall", "stairs", "vault", "laser"])
	for a in plain:
		for b in plain:
			if b.id > a.id and a.floor == b.floor and plan.shared(a.id, b.id, a.floor).size() >= 3 and r.randf() < 0.45:
				plan.join(a.id, b.id, "door", a.floor)
	for round_ in 8:  # nobody is left alone
		var got := _reach()
		var lost: Array = plan.rooms.filter(func(m): return not got.has(m.id))
		if lost.is_empty():
			break
		for m in lost:
			for o in plan.rooms:
				if got.has(o.id) and o.floor == m.floor and o.use not in ["vault", "stairs", "laser"] and m.use not in ["stairs", "vault"] and plan.shared(o.id, m.id, m.floor).size() >= 2:
					plan.join(o.id, m.id, "door", m.floor)
					got[m.id] = true
					break


func _reach() -> Dictionary:
	var got := {named.hall.id: true}
	var line: Array = [named.hall.id]
	while line:
		var a: int = line.pop_front()
		for i in plan.rooms[a].links:
			var l: Dictionary = plan.links[i]
			if l.how == "rail":
				continue
			var b: int = l.b if l.a == a else l.a
			if b >= 0 and not got.has(b):
				got[b] = true
				line.append(b)
	return got


# ---- what each room is for -----------------------------------------------------------------------------------------------
const MORE := {
	"gallery": ["paintings", "sculptures", "treasures", "sculptures", "paintings", "library", "treasures", "store", "paintings", "salon"],
	"bank": ["meeting", "archive", "salon", "archive", "office", "meeting", "store", "library", "archive", "salon"],
	"villa": ["living", "dining", "bedroom", "library", "music", "bedroom", "bath", "salon", "bedroom", "library"],
}


func _uses() -> void:
	var free: Array = plan.rooms.filter(func(m): return m.use == "")
	var area := func(m): return m.rect.get_area()
	var take := func(what: String, good: Callable) -> void:
		var best = null
		var most := -1e9
		for m in free:
			var v: float = good.call(m) + r.randf() * 14.0
			if v > most:
				most = v
				best = m
		if best:
			free.erase(best)
			best.use = what
			named[what] = best
	take.call("fuse", func(m): return (60.0 if m.floor < ground else 0.0) - area.call(m) * 0.5)
	take.call("kitchen", func(m): return (-90.0 if m.floor < ground else 40.0 if m.floor == ground else 0.0) - absf(area.call(m) - 48.0))
	take.call("office a", func(m): return (-90.0 if m.floor < ground else 12.0 if m.floor > ground else 0.0) - absf(area.call(m) - 45.0))
	var a: Dictionary = named["office a"]
	take.call("office b", func(m): return (-90.0 if m.floor < ground else 0.0) + 2.0 * Vector2(m.rect.get_center() - a.rect.get_center()).length() + (10.0 if m.floor != a.floor else 0.0) - 0.4 * absf(area.call(m) - 45.0))
	take.call("guard", func(m): return (-90.0 if m.floor < ground else 0.0) + 1.2 * Vector2(m.rect.get_center() - named["office b"].rect.get_center()).length() - 0.5 * absf(area.call(m) - 40.0))
	var list: Array = MORE[kind].duplicate()
	free.sort_custom(func(x, y): return area.call(x) > area.call(y) or area.call(x) == area.call(y) and x.id < y.id)
	for m in free:
		m.use = "store" if m.floor < ground else list.pop_front() if list else "salon"
	for m in plan.rooms:
		if m.use in ["vault", "laser", "fuse", "stairs"] or m.floor < ground:
			m.windows_share = 0.0
		elif m.use == "hall":
			m.windows_share = 1.0
			m.window = Vector2(1.5, 2.3)


# ---- ways in and out --------------------------------------------------------------------------------------------------------
const NEAR := [Vector2i(0, -1), Vector2i(1, 0), Vector2i(0, 1), Vector2i(-1, 0)]


## Squares of a room with the open air behind them, by side: dir -> [cells]
func airy(m: Dictionary, f: int) -> Dictionary:
	var out := {}
	for d in NEAR:
		var e: Array = m.cells.filter(func(c): return _open_air(f, c, d) and not plan.hole.has(Vector3i(c.x, f, c.y)))
		if e.size() >= 3:
			out[d] = e
	return out


func _open_air(f: int, c: Vector2i, d: Vector2i) -> bool:
	for k in range(1, 4):
		if plan.room_at(f, c + d * k) >= 0 or f > ground and plan.room_at(f - 1, c + d * k) >= 0:
			return false
	return true


func _opening(m: Dictionary, d: Vector2i, what: String) -> Dictionary:
	var e: Array = airy(m, m.floor)[d]
	e.sort_custom(func(a, b): return a.x + a.y < b.x + b.y)
	var c: Vector2i = e[clampi(e.size() / 2 + r.randi_range(-1, 1), 1, e.size() - 2)]
	var l: Dictionary = plan.link(m.id, -1, "door", m.floor, c, d)
	l.kind = what
	l.lock = "way %d" % l.id
	p.locks[l.lock] = what in ["front", "crawl"]
	if what == "crawl":
		l.high = 1.05
		l.frame = 0.08
	return l


func _openings() -> void:
	front = _td(Vector2i(0, -1))
	var used := {}  # room id + side
	var hall: Dictionary = named.hall
	var sides: Dictionary = airy(hall, ground)
	var face: Dictionary = hall
	if sides.is_empty():  # the court lies inside: the door is in the passage before it
		for m in plan.rooms:
			if m.use == "corridor" and m.floor == ground and airy(m, ground).has(front):
				face = m
	sides = airy(face, ground)
	if not sides.has(front):
		front = sides.keys()[0]
	var l := _opening(face, front, "front")
	used["%d%s" % [face.id, front]] = true
	ways_in.append({"kind": "front", "link": l, "room": face, "out": front})
	var find_ := func(f: int, good: Callable) -> Array:  # [room, side]
		var best := []
		var most := -1e9
		for m in plan.rooms:
			if m.floor != f or m.use in ["vault", "laser", "stairs", "hall", "bath"]:
				continue
			var q := airy(m, f)
			for d in q:
				if used.has("%d%s" % [m.id, d]):
					continue
				var v: float = good.call(m, d) + r.randf() * 10.0
				if v > most:
					most = v
					best = [m, d]
		if best:
			used["%d%s" % [best[0].id, best[1]]] = true
		return best
	var add := func(what: String, got: Array) -> void:
		if got:
			ways_in.append({"kind": what, "link": _opening(got[0], got[1], what), "room": got[0], "out": got[1]})
	add.call("balcony", find_.call(ground + 1, func(m, d): return (8.0 if m.use == "corridor" else 0.0) + (4.0 if d == front else 0.0)))
	add.call("service", find_.call(ground, func(m, d): return (14.0 if m.use == "kitchen" else 5.0 if m.use == "corridor" else 0.0) - (9.0 if d == front else 0.0)))
	if r.randf() < 0.75:
		add.call("crawl", find_.call(ground, func(m, d): return 6.0 if m.use not in ["corridor", "kitchen"] else 0.0))
	if r.randf() < 0.45:
		add.call("balcony", find_.call(ground + 1, func(m, d): return 6.0 if not used.has("%d%s" % [m.id, -d]) else 0.0))


# ---- stuffs ---------------------------------------------------------------------------------------------------------------------
const TONES := {  # walls of the better rooms, one per room: deep colours, seldom twice
	"gallery": ["#7d2f33", "#2f5266", "#3f6350", "#8c6f3f", "#5a4468", "#93492f", "#3c4a72"],
	"bank": ["#8a7f6a", "#5f6b62", "#75604a", "#56626e", "#86745c"],
	"villa": ["#b59a72", "#6d8a80", "#9c5f52", "#7f8fa6", "#a8925c", "#8a6f88", "#5f7f66"],
}


func _looks() -> Dictionary:
	var l := {"trim": "plaster #ece5d6", "skirt": 0.2, "ceil": "plaster #ded8ca", "light": "none", "furnish": false, "arches": false, "rails": "bars", "windows": 0.8, "sill": 0.95, "window": Vector2(1.25, 1.9), "glass": _glass()}
	var tones: Array = TONES[kind].duplicate()
	tones.sort_custom(func(a, b): return hash([a, turn, W]) < hash([b, turn, W]))
	match kind:
		"gallery":
			l.merge({"wall": "plaster %s" % tones[0], "floor": pick(["wood_floor/herringbone_parquet_diff", "wood/warm_wood_parquet", "wood/dark_wood_parquet"]), "outside": pick(["stone_wall/sandstone_blocks_05_diff", "concrete_block_wall/concrete_tile_facade_diff"]),
				"hall": pick(["home/checkers", "home/varied_marble_tiles", "home/diamond_marble_parquet"]), "stairs": "home/marble_tiles", "rail": "metals/brass", "roof": "paving/concrete_pavement_02_diff", "arches": r.randf() < 0.5})
		"bank":
			l.merge({"wall": "plaster %s" % tones[0], "floor": pick(["wood/dark_wood_parquet", "wood_floor/diagonal_parquet_diff"]), "outside": pick(["stone_tiles/granite_tile_diff", "bricks/stone_bricks", "marble/granite_2"]),
				"hall": pick(["home/black_marble_tiles", "home/marble_tiles *#c4bfb4", "terrazzo_tiles/terrazzo_tiles_diff"]), "stairs": "home/marble_tiles", "rail": "metals/brass", "roof": "paving/concrete_pavement_02_diff", "panel": pick(["wood/walnut_wood_grain", "wood/dark_wood_diff"])})
		"villa":
			l.merge({"wall": "plaster %s" % tones[0], "floor": pick(["wood/warm_wood_planks", "wood/dark_wood_planks", "wood/warm_wood_parquet", "wood_floor/herringbone_parquet_diff"]), "outside": pick(["plaster #e4d8c0", "bricks/red_bricks", "bricks/white_bricks", "plaster #d9b48c"]),
				"hall": pick(["home/orange_square_tiles", "home/checkers", "home/marble_tiles *#c9c2b2"]), "stairs": "wood/dark_wood_planks", "rail": "wood/dark_wood_diff", "roof": "paving/concrete_pavement_02_diff", "panel": pick(["wood/warm_wood_grain", "plaster #e8e0d0", "wood/walnut_wood_grain"]), "bows": r.randf() < 0.4, "arches": r.randf() < 0.5})
	var uses := {}
	var k := 1
	for m in plan.rooms:
		if uses.has(m.use):
			continue
		match m.use:
			"corridor":
				uses.corridor = {"floor": l.hall if kind != "villa" else l.floor, "wall": "plaster %s" % ("#d8cfb8" if kind != "bank" else "#cfc8b6")}
			"hall":
				uses.hall = {"floor": l.hall, "wall": "plaster %s" % tones[k % tones.size()] if kind == "gallery" else "plaster #d9ceb4"}
				k += 1
			"kitchen":
				uses.kitchen = {"floor": pick(["home/checkers", "home/orange_square_tiles", "home/white_square_tiles"]), "wall": pick(["plaster #cfd8cf", "plaster #dfd3b4", "plaster #b9c9cf"])}
			"bath":
				uses.bath = {"floor": "home/marble_tiles", "wall": "home/white_square_tiles"}
			"fuse", "store":
				uses[m.use] = {"floor": "concrete/concrete_floor_painted_diff", "wall": "bricks/white_bricks_2", "ceil": "concrete_block_wall/concrete_panels_diff"}
			"laser":
				uses.laser = {"floor": "marble/dark_marble", "wall": "concrete_block_wall/concrete_tile_facade_diff", "ceil": "concrete_block_wall/concrete_panels_diff"}
			"vault":
				uses.vault = {"floor": "marble/darker_marble", "wall": "metals/steel-brushed", "ceil": "metals/steel-brushed"}
			"guard":
				uses.guard = {"floor": "home/concrete_tiles" if kind != "villa" else l.floor, "wall": "plaster #8fa0a4"}
			_:
				uses[m.use] = {"wall": "plaster %s" % tones[k % tones.size()]}
				k += 1
	l.uses = uses
	return l


func _glass() -> Material:
	var m := StandardMaterial3D.new()
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.albedo_color = Color(0.45, 0.6, 0.85, 0.16)
	m.metallic_specular = 0.9
	m.roughness = 0.05
	m.emission_enabled = true
	m.emission = Color(0.25, 0.4, 0.75)
	m.emission_energy_multiplier = 0.10
	return m


# ---- built ------------------------------------------------------------------------------------------------------------------------
func raise() -> void:
	stuff = _looks()
	for l in plan.links:
		if l.get("safe", false):
			l.high = 2.5
	plan.raise(stuff)
	var door := {}
	for l in plan.links:
		if l.has("at"):
			door[l.id] = l.at
	for m in plan.rooms:  # who goes through a door, however askew, touches the place behind it; else the teacher still thinks him in the other room
		for o in m.doors:
			if door.has(o.link):
				p.spots[o.spot].radius = maxf(0.8, o.at.distance_to(door[o.link]) + 0.25)
	for l in plan.links:
		if l.get("safe", false):
			l.wide = 1.6
	_garden()
	_roofs()


func ground_y() -> float:
	return ground * HIGH


func room_of(at: Vector3) -> int:
	return plan.room_at(floori((at.y + 0.6) / HIGH), Vector2i(floori(at.x), floori(at.z)))


## Every straight piece of the outer edge of a floor: [start, along, out, metres], at the height y.
func edges(f: int, y: float) -> Array:
	var out := []
	for d in NEAR:
		var along := Vector2i(absi(d.y), absi(d.x))
		var line: Array = plan.grid[f].keys().filter(func(c): return not plan.grid[f].has(c + d))
		line.sort_custom(func(a, b): return (a.x * absi(d.x) + a.y * absi(d.y)) * 1000 + a.x + a.y < (b.x * absi(d.x) + b.y * absi(d.y)) * 1000 + b.x + b.y)
		var i := 0
		while i < line.size():
			var k := i + 1
			while k < line.size() and line[k] == line[k - 1] + along:
				k += 1
			var c: Vector2i = line[i]
			var o := Vector3(d.x, 0, d.y)
			var a := Vector3(along.x, 0, along.y)
			out.append([Vector3(c.x + 0.5, y, c.y + 0.5) + o * 0.5 - a * 0.5, a, o, float(k - i)])
			i = k
	return out


func _roofs() -> void:
	var trim = stuff.trim
	for f in range(ground, plan.grid.size()):
		for e in edges(f, 0.0):
			var mid: Vector3 = e[0] + e[1] * e[3] / 2.0
			var yaw := atan2(e[2].x, e[2].z)
			var y: float = (f + 1) * HIGH
			var top := true  # is there open air above?
			if f + 1 < plan.grid.size():
				var c := Vector2i((mid - e[2] * 0.5).floor().x, (mid - e[2] * 0.5).floor().z)
				top = not plan.grid[f + 1].has(c)
			p.box(mid + e[2] * (WALL / 2 + 0.09) + Vector3(0, y - 0.34, 0), Vector3(e[3] + 0.66, 0.3 if not top else 0.36, 0.2), trim, yaw, "", false)
			p.box(mid + e[2] * (WALL / 2 + 0.17) + Vector3(0, y - 0.1, 0), Vector3(e[3] + 0.94, 0.1, 0.34), trim, yaw, "", false)
			if top and kind != "villa" or top and form == "wings":
				var a: Vector3 = e[0] + Vector3(0, y, 0) - e[1] * 0.12
				p.wall(a, a + e[1] * (e[3] + 0.24), 0.95, 0.25, {"right": stuff.outside, "left": stuff.outside, "trim": trim, "top": true, "ends": true})
			if f == ground:
				p.box(mid + e[2] * (WALL / 2 + 0.05) + Vector3(0, y - HIGH - 0.4, 0), Vector3(e[3] + 0.6, 0.75, 0.12), "stone_tiles/large_grey_tiles_diff", yaw, "b", false)
	if kind == "villa" and form != "wings":
		var b := bounds()
		p.roof(b, plan.grid.size() * HIGH, "hip", pick(["roof_tiles/clay_roof_tiles_02_diff", "roof_tiles/roof_slates_03_diff"]), trim, 0.7, 0.5)


func bounds() -> Rect2:
	return Rect2(0, 0, D, W) if turn & 4 else Rect2(0, 0, W, D)


# ---- the garden, the wall, the street ------------------------------------------------------------------------------------------------
func _garden() -> void:
	var b := bounds()
	var y := ground_y() - 0.15
	var more := {}
	for d in NEAR:
		more[d] = float(r.randi_range(13, 15)) if d == front else float(r.randi_range(8, 11))
	lot = Rect2(b.position - Vector2(more[Vector2i(-1, 0)], more[Vector2i(0, -1)]), Vector2.ZERO)
	lot.end = b.end + Vector2(more[Vector2i(1, 0)], more[Vector2i(0, 1)])
	var out := lot.grow(16.0)
	var lawn := "grass/leafy_grass_diff"
	var holes := [b]
	if form == "wings":  # the court between the two wings
		var hs: int = tops[0][0].size.x
		var q := _tr(Rect2i(hs, hs, W - hs, D - hs))
		var court := Rect2(q)
		_ground(court, y, lawn, true)
	for q in _around(lot, b):
		_ground(q, y, lawn, true)
	for q in _around(out, lot):
		_ground(q, y - 0.02, "paving/pavement_02_diff" if r.randf() < 2.0 else lawn, true)
	# the wall with its gate
	var side: Vector2i = front if r.randf() < 0.6 else Vector2i(front.y, front.x) * (1 if r.randf() < 0.5 else -1)  # before the house or beside it
	var wall_s: String = pick(["bricks/red_bricks", "stone_wall/sandstone_blocks_05_diff", "bricks/stone_bricks", "stone_wall/rustic_stone_wall_02_diff"])
	for d in NEAR:
		var a := Vector3(lot.position.x if d.x <= 0 else lot.end.x, y, lot.position.y if d.y <= 0 else lot.end.y)
		var along := Vector3(absi(d.y), 0, absi(d.x))
		var long := lot.size.x if d.y else lot.size.y
		var cuts := []
		if d == side:
			var at := long * r.randf_range(0.2, 0.8)
			if side != front:  # not too far round
				at = long * r.randf_range(0.2, 0.5)
				if front.x + front.y > 0:
					at = long - at
			cuts.append({"at": at, "wide": 3.4, "high": 3.3, "frame": 0.3})
			gate = {"at": a + along * at, "out": Vector3(d.x, 0, d.y), "yaw": atan2(d.x, d.y), "wide": 3.4}
		p.wall(a - along * 0.2, a + along * (long + 0.2), 3.7, 0.4, {"right": wall_s, "left": wall_s, "trim": "stone_tiles/large_grey_tiles_diff", "top": true}, cuts.map(func(c): return c.merged({"at": c.at + 0.2}, true)))
		p.box(a + along * long / 2 + Vector3(0, 3.7, 0), Vector3(absf(along.x) * (long + 0.7) + 0.6 * absf(along.z), 0.14, absf(along.z) * (long + 0.7) + 0.6 * absf(along.x)), "stone_tiles/large_grey_tiles_diff", 0.0, "", false)
		var n := int(long / 5.0)
		for i in n + 1:  # piers
			var c := a + along * (long * i / n)
			if cuts.is_empty() or absf(long * i / n - cuts[0].at) > 2.6:
				p.box(c, Vector3(0.62, 3.95, 0.62), wall_s, 0.0, "b", false)
				p.box(c + Vector3(0, 3.95, 0), Vector3(0.78, 0.12, 0.78), "stone_tiles/large_grey_tiles_diff", 0.0, "", false)
	_paths(y)


func _around(big: Rect2, small: Rect2) -> Array:
	return [Rect2(big.position, Vector2(big.size.x, small.position.y - big.position.y)), Rect2(big.position.x, small.end.y, big.size.x, big.end.y - small.end.y),
		Rect2(big.position.x, small.position.y, small.position.x - big.position.x, small.size.y), Rect2(small.end.x, small.position.y, big.end.x - small.end.x, small.size.y)]


func _ground(q: Rect2, y: float, s, solid := false) -> void:
	if q.size.x < 0.05 or q.size.y < 0.05:
		return
	if solid:
		p.block(Vector3(q.get_center().x, y - 0.14, q.get_center().y), Vector3(q.size.x, 0.14, q.size.y))
	if not seen:
		return
	var nx := maxi(1, ceili(q.size.x / 12.0))
	var nz := maxi(1, ceili(q.size.y / 12.0))
	for i in nx:
		for k in nz:
			var a := Vector2(q.position.x + q.size.x * i / nx, q.position.y + q.size.y * k / nz)
			var b := a + Vector2(q.size.x / nx, q.size.y / nz)
			p.quad(s, Vector3(a.x, y, b.y), Vector3(b.x, y, b.y), Vector3(b.x, y, a.y), Vector3(a.x, y, a.y))


var path_tiles := []  # Rect2, gravel crunches


func _paths(y: float) -> void:
	var b := bounds().grow(2.6)
	var s := "gravel/clean_pebbles_diff"
	var ring := []
	for q in _around(b.grow(0.9), b.grow(-0.9)):
		ring.append(q)
	var a := Vector2(gate.at.x - gate.out.x * 0.4, gate.at.z - gate.out.z * 0.4)
	var to := Vector2(clampf(a.x, b.position.x, b.end.x), clampf(a.y, b.position.y, b.end.y))
	ring.append(Rect2(a, Vector2.ZERO).expand(to).grow(1.1))
	for q in ring:
		_ground(q, y + 0.02, s)
		path_tiles.append(q)
	for w in ways_in:
		if w.kind in ["front", "service"]:
			var at: Vector3 = w.link.at
			var o := Vector3(w.out.x, 0, w.out.y)
			var e := at + o * 2.6
			var q := Rect2(Vector2(at.x, at.z), Vector2.ZERO).expand(Vector2(e.x, e.z)).grow(0.9)
			_ground(q, y + 0.03, "paving/large_floor_tiles_02_diff")


# ---- finding room for things --------------------------------------------------------------------------------------------------------------
func walls(m: Dictionary) -> Array:
	if not m.has("walls"):
		m.walls = Uses.sides(plan, m)
	return m.walls


func free_line(m: Dictionary, a: Vector3, b: Vector3, fat := 0.42) -> bool:
	var u := Vector2(a.x, a.z)
	var v := Vector2(b.x, b.z)
	var n := maxi(1, ceili(u.distance_to(v) / 0.25))
	for t in m.taken:
		var q: Rect2 = t.grow(fat)
		for i in n + 1:
			if q.has_point(u.lerp(v, float(i) / n)):
				return false
	return true


## A place at a wall for a thing w wide and d deep that is used from its front. -> {"at", "yaw", "into", "stand", "spot"} ({} if there is none).
## good: Callable(at) -> how much one likes it
func nook(m: Dictionary, w: float, d: float, name_: String, tall := 1.0, good := Callable()) -> Dictionary:
	var best := {}
	var most := -1e9
	for s in walls(m):
		var n := int((s[3] - w - 0.24) / 0.3)
		if s[3] < w + 0.24:
			continue
		for i in n + 1:
			var back: Vector3 = s[0] + s[1] * (w / 2 + 0.12 + i * 0.3)
			var at: Vector3 = back + s[2] * (d / 2 + 0.03)
			var half := (Vector2(absf(s[1].x), absf(s[1].z)) * w + Vector2(absf(s[2].x), absf(s[2].z)) * d) / 2
			var box := Rect2(Vector2(at.x, at.z) - half, half * 2)
			var v: float = r.randf() * 2.0 + (good.call(at) if good.is_valid() else 0.0)
			if v <= most or not Uses.clear(m, box, 0.45):
				continue
			if tall > 0.9 and m.get("windows", []).any(func(o): return Vector2(o.x - back.x, o.z - back.z).length() < w / 2 + 0.8):
				continue
			var stand: Vector3 = back + s[2] * (d + 0.55)
			if not Uses.clear(m, Rect2(Vector2(stand.x, stand.z) - Vector2(0.35, 0.35), Vector2(0.7, 0.7)), 0.0):
				if m.taken.any(func(t): return t.grow(0.3).has_point(Vector2(stand.x, stand.z))):
					continue
			var from := _from(m, stand)
			if from == "":
				continue
			most = v
			best = {"at": at, "yaw": atan2(-s[2].x, -s[2].z), "into": s[2], "along": s[1], "stand": stand, "from": from, "box": box, "back": back}
	if best:
		m.taken.append(best.box)
		m.get_or_add("hung", []).append([best.back, w / 2])
		best.spot = way(m, name_, best.stand, best.from)
	return best


## The spot of this room from where one walks straight to a point, nearest first ("" if none).
func _from(m: Dictionary, to: Vector3) -> String:
	var best := ""
	var far := 1e9
	for n in m.get_or_add("near", _spots_in(m)):
		var at: Vector3 = p.spots[n].at
		var l := at.distance_to(to)
		if l < far and free_line(m, at, to):
			far = l
			best = n
	return best


func _spots_in(m: Dictionary) -> Array:
	var out := []
	for n in p.spots:
		var at: Vector3 = p.spots[n].at
		if absf(at.y - m.floor * HIGH) < 0.5 and room_of(at) == m.id:
			out.append(n)
	return out


## A new spot in a room, joined to `from`; the way there stays free of furniture.
func way(m: Dictionary, name_: String, at: Vector3, from: String) -> String:
	var n: String = "%s: %s" % [m.name, name_]
	while p.spots.has(n):
		n += "'"
	p.spot(n, at, 0.7)
	p.road(from, n)
	var a: Vector3 = p.spots[from].at
	m.lanes.append([Vector2(a.x, a.z), Vector2(at.x, at.z)])
	if m.has("near"):  # else _from() finds it with the others
		m.near.append(n)
	return n


## A free place somewhere in the room for a thing one can walk around. -> Vector3 or INF
func island(m: Dictionary, size: Vector2, gap := 0.55) -> Vector3:
	var q: Rect2 = plan.inside(m).grow(-0.5)
	for tries in 40:
		var c := Vector2(r.randf_range(q.position.x + size.x / 2, q.end.x - size.x / 2), r.randf_range(q.position.y + size.y / 2, q.end.y - size.y / 2))
		var box := Rect2(c - size / 2, size)
		if Uses.clear(m, box, gap) and not m.taken.any(func(t): return t.grow(0.85).intersects(box)):
			m.taken.append(box)
			return Vector3(c.x, m.floor * HIGH, c.y)
	return Vector3.INF


# ---- what stands in the rooms ------------------------------------------------------------------------------------------------------------------
# [where, ids, height in metres, fewest, most]
const ARMCHAIRS := ["furniture/armchair_01", "furniture/greenchair_01", "armchair/animated_sphere_124297e7", "armchair/old_armchair_81ae47aa", "furniture/modern_arm_chair_01"]
const PLANTS := ["nature/potted_plant_01", "nature/pachira_aquatica_01_d", "ultimatehomeinterior/houseplant_1", "ultimatehomeinterior/houseplant_7"]
const VASES := ["decor_art/antique_ceramic_vase_01", "decor_art/brass_vase_01", "decor_art/brass_vase_02", "decor_art/ceramic_vase_02", "vase/large_vase_7370199a"]
const STATUES := ["statue/venus_de_milo_statuestexturingch_2983d92a", "statue/statue_44e13540", "decor_art/gothic_statue", "statue/angel_statue_ad7d6f9a", "statue/sitting_bouddha_statue_8487fefe", "statue/buddha_statue_e0140b53", "statue/woman_statue_351df1c3"]
const CONSOLES := ["furniture/classicconsole_01", "furniture/chinese_console_table"]
const BOOKS := ["bookshelf/bookshelf_low_poly_87eab647", "ultimatefurniture/bookcase_books"]
const CABINETS := ["furniture/vintage_cabinet_01", "furniture/gothiccabinet_01", "furniture/chinese_cabinet"]
const TREASURE := [["crown/a_regal_crown_22a8606d", 0.24], ["crown/crown_bdeedbaa", 0.26], ["decor_art/brass_vase_03", 0.36], ["armor/gold_armor_718e5680", 0.55], ["vase/large_vase_7370199a", 0.5], ["trophy/trophy_2e32184e", 0.42], ["decor_art/marble_bust_01", 0.52], ["decor_art/antique_ceramic_vase_01", 0.5]]
const ROOM := {
	"salon": [["wall", ["fireplace/antique_fireplace_c3bb1171", "fireplace/fireplace_50edaa5b"], 1.35, 1, 1], ["wall", ["furniture/sofa_03", "furniture/sofa_02", "furniture/painted_wooden_sofa"], 0.95, 1, 2], ["wall", ARMCHAIRS, 0.98, 1, 2], ["wall", CABINETS, 2.1, 0, 1], ["middle", ["furniture/coffeetable_01", "furniture/gothic_coffee_table", "furniture/coffee_table_round_01"], 0.46, 1, 1], ["around", ARMCHAIRS, 0.98, 2, 4], ["corner", PLANTS, 1.3, 1, 2], ["paint", 2, 4], ["carpet", 3.6, 2.6]],
	"living": [["wall", ["furniture/sofa_03", "furniture/sofa_02"], 0.95, 1, 2], ["wall", ["fireplace/antique_fireplace_c3bb1171"], 1.35, 1, 1], ["wall", ARMCHAIRS, 0.98, 1, 2], ["wall", BOOKS, 2.0, 1, 2], ["middle", ["furniture/coffeetable_01", "furniture/modern_coffee_table_01"], 0.44, 1, 1], ["around", ARMCHAIRS, 0.98, 2, 3], ["corner", PLANTS, 1.4, 1, 2], ["paint", 2, 3], ["carpet", 3.6, 2.8]],
	"library": [["wall", BOOKS, 2.2, 5, 9], ["wall", ARMCHAIRS, 0.98, 1, 2], ["middle", ["furniture/round_wooden_table_01", "furniture/woodentable_01"], 0.78, 1, 1], ["around", ["furniture/gallinera_chair", "furniture/greenchair_01"], 1.0, 2, 4], ["corner", PLANTS, 1.3, 0, 1], ["paint", 0, 2], ["carpet", 3.4, 2.8]],
	"dining": [["middle", ["furniture/dining_table", "furniture/painted_wooden_table"], 0.8, 1, 1], ["around", ["furniture/painted_wooden_chair_01", "furniture/dining_chair_02"], 0.96, 4, 6], ["wall", CABINETS, 2.1, 1, 2], ["wall", CONSOLES, 0.85, 0, 1], ["corner", PLANTS, 1.4, 1, 2], ["paint", 2, 3], ["carpet", 4.0, 3.0]],
	"meeting": [["middle", ["furniture/dining_table", "furniture/painted_wooden_table"], 0.8, 1, 1], ["around", ["furniture/painted_wooden_chair_02", "furniture/gallinera_chair"], 1.02, 4, 6], ["wall", ["furniture/modern_wooden_cabinet"], 0.75, 1, 1], ["corner", PLANTS, 1.4, 1, 2], ["paint", 2, 3], ["carpet", 4.0, 3.0]],
	"bedroom": [["wall", ["furniture/gothicbed_01"], 1.5, 1, 1], ["wall", ["furniture/side_table_01", "furniture/side_table_tall_01"], 0.6, 1, 2], ["wall", ["drawers/chest_of_drawers_9efe32e7", "drawers/dresser_1a0cb6ce"], 0.9, 1, 1], ["wall", ARMCHAIRS, 0.98, 0, 1], ["corner", PLANTS, 1.2, 0, 1], ["paint", 1, 3], ["carpet", 2.8, 2.2]],
	"music": [["middle", ["piano/piano_6b74c059"], 1.6, 1, 1], ["wall", ["furniture/gallinera_chair", "furniture/greenchair_01"], 1.0, 2, 4], ["wall", BOOKS, 2.0, 0, 1], ["wall", ["electronics_appliances/vintage_grandfather_clock_01"], 2.15, 1, 1], ["corner", PLANTS, 1.4, 1, 2], ["paint", 2, 4], ["carpet", 3.6, 3.0]],
	"bath": [["wall", ["ultimatehomeinterior/bathroom_bathtub", "bathtub"], 0.65, 1, 1], ["wall", ["ultimatehomeinterior/bathroom_toilet", "toilet"], 0.78, 1, 1], ["wall", ["furniture/drawer_cabinet"], 1.7, 1, 1], ["corner", PLANTS, 0.9, 1, 1], ["carpet", 1.4, 1.0]],
	"paintings": [["paint", 7, 11], ["bench", 1, 2], ["bust", 1, 3], ["wall", CONSOLES, 0.85, 0, 1], ["wall", ["furniture/painted_wooden_bench"], 0.9, 1, 2], ["corner", PLANTS, 1.4, 1, 3]],
	"sculptures": [["statue", 2, 5], ["bust", 2, 4], ["paint", 2, 4], ["wall", ["furniture/painted_wooden_bench"], 0.9, 0, 2], ["corner", PLANTS, 1.4, 1, 2]],
	"treasures": [["case", 3, 6], ["paint", 3, 5], ["bust", 1, 2], ["wall", CABINETS, 2.1, 0, 1], ["corner", PLANTS, 1.4, 0, 2]],
	"archive": [["wall", ["furniture/wooden_bookshelf_worn", "bookshelf/bookcase_4939d1bc"], 2.1, 4, 7], ["shelves", 1, 3], ["wall", ["furniture/drawer_cabinet"], 1.8, 1, 2], ["middle", ["furniture/woodentable_01", "furniture/round_wooden_table_01"], 0.78, 1, 1], ["around", ["furniture/painted_wooden_chair_01"], 0.96, 1, 3], ["clutter", ["containers_storage/cardboard_box_01", "cardboard box"], 0.45, 2, 5]],
	"office": [["wall", ["desk/simple_desk_free_958136ef", "furniture/metal_office_desk"], 0.78, 1, 1], ["wall", BOOKS, 2.0, 1, 3], ["wall", ARMCHAIRS, 0.98, 1, 2], ["corner", PLANTS, 1.3, 1, 1], ["paint", 1, 2], ["carpet", 3.0, 2.2]],
	"office a": [["wall", BOOKS, 2.05, 1, 3], ["wall", ARMCHAIRS, 0.98, 1, 2], ["corner", PLANTS, 1.3, 1, 2], ["paint", 1, 2], ["carpet", 3.0, 2.4]],
	"office b": [["wall", BOOKS, 2.05, 1, 2], ["wall", ["electronics_appliances/vintage_grandfather_clock_01"], 2.15, 0, 1], ["wall", ARMCHAIRS, 0.98, 1, 1], ["corner", PLANTS, 1.3, 1, 2], ["paint", 1, 2], ["carpet", 3.0, 2.4]],
	"guard": [["wall", ["furniture/wooden_table_02"], 0.78, 1, 1], ["wall", ["furniture/plastic_monobloc_chair_01", "furniture/schoolchair_01"], 0.9, 1, 2], ["wall", ["furniture/drawer_cabinet"], 1.8, 0, 1], ["corner", ["containers_storage/metal_trash_can"], 0.7, 1, 1], ["wall", ["furniture/wooden_bookshelf_worn"], 2.0, 0, 1], ["corner", PLANTS, 0.9, 0, 1]],
	"kitchen": [["corner", PLANTS, 0.9, 0, 1], ["wall", ["furniture/painted_wooden_cabinet_02"], 2.1, 0, 1]],
	"fuse": [["wall", ["furniture/wooden_bookshelf_worn"], 2.0, 1, 2], ["clutter", ["industrial_infrastructure/barrel_03", "barrel"], 0.9, 1, 3], ["clutter", ["fantasy_props_megakit/crate_wooden"], 0.8, 1, 2], ["wall", ["welding cart", "gas tank"], 1.2, 0, 1]],
	"store": [["wall", ["furniture/wooden_bookshelf_worn"], 2.0, 1, 3], ["wall", ["fantasy_props_megakit/crate_metal", "fantasy_props_megakit/crate_wooden"], 0.95, 1, 3], ["clutter", ["industrial_infrastructure/barrel_03", "barrel"], 0.9, 1, 3], ["clutter", ["containers_storage/cardboard_box_01", "cardboard box"], 0.5, 1, 4]],
	"corridor": [["runner"], ["wall", CONSOLES, 0.85, 0, 2], ["corner", PLANTS, 1.3, 0, 2], ["paint", 3, 7]],
	"hall": [["welcome"], ["corner", PLANTS, 1.6, 2, 4], ["statue", 1, 3], ["paint", 2, 4], ["wall", ["furniture/painted_wooden_bench"], 0.9, 1, 3], ["wall", CONSOLES, 0.85, 0, 2]],
	"laser": [], "vault": [],
}
const RUGS := [Color(0.45, 0.08, 0.09), Color(0.08, 0.16, 0.34), Color(0.08, 0.26, 0.17), Color(0.36, 0.2, 0.08), Color(0.28, 0.1, 0.27)]


func furnish() -> void:
	for m in plan.rooms:
		if m.use == "stairs":
			_lamp("ceiling", m, Vector3(plan.inside(m).get_center().x, (m.floor + m.levels) * HIGH - 0.3, plan.inside(m).get_center().y), 3.0, 0.8, 3.0, true)
			continue
		for l in ROOM.get(m.use, ROOM.salon):
			_line(m, l)
		_trims(m)
		_curtains(m)
		_lights(m)


func _pick_model(ids: Array) -> Dictionary:
	for tries in 4:
		var e: Dictionary = p.find([ids[r.randi() % ids.size()]])
		if e:
			return e
	return {}


func _line(m: Dictionary, l: Array) -> void:
	var y: float = m.floor * HIGH
	match l[0]:
		"wall", "corner", "clutter":
			for i in r.randi_range(l[3], l[4]):
				var e := _pick_model(l[1])
				if e:
					Uses._against(plan, m, walls(m), e, l[2], l[0], y)
		"middle":
			var e := _pick_model(l[1])
			if e.is_empty():
				return
			var s: Vector3 = p.size_of(e, l[2])
			var turned := r.randf() < 0.5
			var at := island(m, Vector2(s.z, s.x) if turned else Vector2(s.x, s.z))
			if at != Vector3.INF:
				p.prop(e, at, PI / 2 if turned else 0.0, l[2])
				m.table = Rect2(Vector2(at.x, at.z) - (Vector2(s.z, s.x) if turned else Vector2(s.x, s.z)) / 2, Vector2(s.z, s.x) if turned else Vector2(s.x, s.z))
		"around":
			if not m.has("table"):
				return
			var e := _pick_model(l[1])
			var t: Rect2 = m.table
			var s: Vector3 = p.size_of(e, l[2])
			var n := r.randi_range(l[3], l[4])
			for i in n:
				var a := i % 2
				var share := (i / 2 + 0.5) / ceilf(n / 2.0) - 0.5
				var d := Vector2(0, 1 if a else -1) if t.size.x > t.size.y else Vector2(1 if a else -1, 0)
				var c := t.get_center() + d * (t.size / 2 + Vector2.ONE * s.z * 0.22) + Vector2(absf(d.y), absf(d.x)) * t.size * share
				var box := Rect2(c - Vector2.ONE * s.x / 2, Vector2.ONE * s.x)
				if Uses.clear(m, box, 0.35, false):
					m.taken.append(box)
					p.prop(e, Vector3(c.x, y, c.y), atan2(d.x, d.y) + r.randf_range(-0.2, 0.2), l[2])
		"paint":
			for i in r.randi_range(l[1], l[2]):
				painting(m)
		"statue":
			for i in r.randi_range(l[1], l[2]):
				var at := island(m, Vector2(0.95, 0.95))
				if at != Vector3.INF:
					_statue(at, 1.75)
		"bust":
			for i in r.randi_range(l[1], l[2]):
				var at := island(m, Vector2(0.55, 0.55), 0.5)
				if at != Vector3.INF:
					p.box(at, Vector3(0.42, 1.05, 0.42), "home/marble_tiles" if r.randf() < 0.5 else "wood/dark_wood_diff", 0.0, "b", false)
					p.box(at + Vector3(0, 1.05, 0), Vector3(0.5, 0.05, 0.5), stuff.trim, 0.0, "", false)
					p.block(at, Vector3(0.5, 1.6, 0.5))
					p.prop(["decor_art/marble_bust_01"], at + Vector3(0, 1.1, 0), r.randf() * TAU, 0.56, "none")
		"case":
			for i in r.randi_range(l[1], l[2]):
				var at := island(m, Vector2(0.95, 0.95), 0.5)
				if at != Vector3.INF:
					var t: Array = pick(TREASURE)
					case(at, t[0], t[1])
		"bench":
			for i in r.randi_range(l[1], l[2]):
				var at := island(m, Vector2(1.7, 0.6))
				if at != Vector3.INF:
					p.box(at + Vector3(0, 0.34, 0), Vector3(1.6, 0.13, 0.5), "leather/leather_red_02_coll1" if kind != "bank" else "leather/brown_leather_albedo", 0.0, "", false)
					for x in [-0.6, 0.6]:
						p.box(at + Vector3(x, 0, 0), Vector3(0.09, 0.34, 0.42), "metals/brass", 0.0, "b", false)
					p.block(at, Vector3(1.6, 0.47, 0.5))
		"shelves":
			for i in r.randi_range(l[1], l[2]):
				var at := island(m, Vector2(0.9, 2.6) if plan.inside(m).size.y > plan.inside(m).size.x else Vector2(2.6, 0.9), 0.6)
				if at != Vector3.INF:
					var along := Vector3(0, 0, 1) if plan.inside(m).size.y > plan.inside(m).size.x else Vector3(1, 0, 0)
					for e in [-0.62, 0.62]:
						for back in [0.0, PI]:
							var o := along.cross(Vector3.UP) * (0.2 if back == 0.0 else -0.2)
							p.prop(["bookshelf/bookshelf_low_poly_87eab647"], at + along * e + o, atan2(-o.x, -o.z), 2.1)
		"runner":
			if m.floor >= ground and r.randf() < 0.75:
				var q: Rect2 = plan.inside(m)
				var long := maxf(q.size.x, q.size.y)
				var n := 1 if long < 13.0 else 2
				var tone: Color = pick(RUGS)
				for i in n:
					var c := (i + 0.5) / n - 0.5
					var o := q.get_center() + (Vector2(c * q.size.x, 0) if q.size.x > q.size.y else Vector2(0, c * q.size.y))
					carpet(m, Vector2(long / n - 1.6, 1.35), Vector3(o.x, y, o.y), tone)
		"carpet":  # under the table, if there is one
			var q: Rect2 = plan.inside(m)
			var c := q.get_center()
			var s := Vector2(l[1], l[2])
			if m.has("table"):
				c = m.table.get_center()
				if (m.table.size.y > m.table.size.x) != (q.size.y > q.size.x):  # carpet() turns it with the room
					s = Vector2(s.y, s.x)
				var need: Vector2 = m.table.size + Vector2.ONE * 1.3
				if q.size.y > q.size.x and s.x > s.y:
					need = Vector2(need.y, need.x)
				s = s.max(need)
				var half := (Vector2(s.y, s.x) if q.size.y > q.size.x and s.x > s.y else s) / 2 + Vector2.ONE * 0.35
				for k in 2:
					c[k] = clampf(c[k], q.position[k] + half[k], q.end[k] - half[k]) if q.size[k] > 2 * half[k] else q.get_center()[k]
			carpet(m, s, Vector3(c.x, y, c.y))
		"welcome":  # the great carpet of the hall
			var q: Rect2 = plan.inside(m)
			var s := Vector2(q.size.x * 0.56, q.size.y * 0.56).min(Vector2(6.4, 6.4))
			carpet(m, Vector2(maxf(s.x, s.y), minf(s.x, s.y)), Vector3(q.get_center().x, y, q.get_center().y), RUGS[(m.id * 3 + W) % RUGS.size()])


func carpet(m: Dictionary, size: Vector2, at: Vector3, color = null) -> void:
	var q: Rect2 = plan.inside(m)
	if q.size.y > q.size.x and size.x > size.y:
		size = Vector2(size.y, size.x)
	size = size.min(q.size - Vector2(0.7, 0.7))
	if size.x < 0.6 or size.y < 0.6:
		return
	p.rug(at, size, color if color != null else pick(RUGS))
	carpets.append({"box": Rect2(Vector2(at.x, at.z) - size / 2, size), "y": at.y})


## A statue on a low foot, its middle at `at`.
func _statue(at: Vector3, tall: float) -> void:
	var e := _pick_model(STATUES)
	if e.is_empty():
		return
	var s: Vector3 = p.size_of(e, tall)
	if maxf(s.x, s.z) > 1.0:
		tall *= 1.0 / maxf(s.x, s.z)
	p.box(at, Vector3(0.95, 0.4, 0.95), "marble/dark_marble", 0.0, "b", false)
	p.box(at + Vector3(0, 0.4, 0), Vector3(0.84, 0.06, 0.84), stuff.trim, 0.0, "", false)
	p.block(at, Vector3(0.95, 2.1, 0.95))
	p.prop(e, at + Vector3(0, 0.46, 0), r.randi() % 4 * PI / 2, tall, "none")


## A glass case with something precious in it.
func case(at: Vector3, id: String, tall: float) -> void:
	var w := 0.78
	p.box(at, Vector3(w, 0.86, w), "wood/walnut_wood_grain" if kind != "bank" else "marble/dark_marble", 0.0, "b", false)
	p.box(at + Vector3(0, 0.86, 0), Vector3(w + 0.06, 0.05, w + 0.06), "metals/brass", 0.0, "", false)
	p.box(at + Vector3(0, 0.91, 0), Vector3(w * 0.6, 0.05, w * 0.6), "fluffy_fabric/velour_velvet_diff", 0.0, "b", false)
	p.box(at + Vector3(0, 0.91, 0), Vector3(w, 0.72, w), stuff.glass, 0.0, "b", false)
	for x in [-1, 1]:
		for z in [-1, 1]:
			p.box(at + Vector3(x * w / 2, 0.91, z * w / 2), Vector3(0.025, 0.74, 0.025), "metals/brass", 0.0, "b", false)
	p.block(at, Vector3(w + 0.06, 1.65, w + 0.06))
	p.prop([id], at + Vector3(0, 0.96, 0), r.randf() * TAU, tall, "none")


var canvases := 0

## A framed picture on a free piece of wall. -> its middle, {} if there was no room
func painting(m: Dictionary, size := Vector2.ZERO, at = null, into := Vector3.ZERO) -> Dictionary:
	if size == Vector2.ZERO:
		size = pick([Vector2(1.1, 0.8), Vector2(0.8, 1.05), Vector2(1.5, 1.0), Vector2(0.65, 0.65), Vector2(0.95, 1.35)])
	if at == null:
		var some := walls(m)
		if some.is_empty():
			return {}
		for tries in 12:
			var w: Array = some[r.randi() % some.size()]
			if w[3] < size.x + 0.7:
				continue
			var c: Vector3 = w[0] + w[1] * r.randf_range(size.x / 2 + 0.35, w[3] - size.x / 2 - 0.35)
			if Uses._hung(m, c, size.x / 2 + 0.15, plan):
				m.get_or_add("hung", []).append([c, size.x / 2 + 0.1])
				at = c + Vector3(0, 1.75, 0)
				into = w[2]
				break
		if at == null:
			return {}
	var side := into.cross(Vector3.UP)
	var yaw := atan2(into.x, into.z)
	var gold := "metals/brass" if r.randf() < 0.65 else "wood/dark_wood_diff"
	for e in [-1.0, 1.0]:
		p.box(at + side * e * (size.x / 2 + 0.04) + into * 0.035 - Vector3(0, size.y / 2 + 0.08, 0), Vector3(0.09, size.y + 0.16, 0.07), gold, yaw, "f", false)
		p.box(at + into * 0.035 + Vector3(0, e * (size.y / 2 + 0.04) - 0.045, 0), Vector3(size.x, 0.09, 0.07), gold, yaw, "f", false)
	canvases += 1
	if seen:
		var n := MeshInstance3D.new()
		n.mesh = QuadMesh.new()
		n.mesh.size = size
		n.material_override = _canvas()
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		n.position = at + into * 0.03
		n.basis = Basis(Vector3.UP, yaw)
		n.set_instance_shader_parameter("luck", float(canvases * 7 + W * 3 + turn))
		p.add_child(n)
	return {"at": at, "into": into}


static var _paint: ShaderMaterial

static func _canvas() -> ShaderMaterial:
	if _paint == null:
		_paint = ShaderMaterial.new()
		_paint.shader = load("res://play/vault_job/canvas.gdshader")
	return _paint


## Panels along the foot of the walls, a moulding under the ceiling.
func _trims(m: Dictionary) -> void:
	if not seen:
		return
	var panel = stuff.get("panel")
	var fine: bool = m.use not in ["store", "fuse", "vault", "laser", "bath", "kitchen", "guard"]
	var up: float = HIGH * m.levels - plan.slab
	for w in walls(m):
		var yaw := atan2(w[2].x, w[2].z)
		var y: float = m.floor * HIGH
		if fine:
			p.box(Vector3(w[0].x, y + up - 0.14, w[0].z) + w[1] * w[3] / 2 + w[2] * 0.06, Vector3(w[3], 0.14, 0.12), stuff.trim, yaw, "ft", false)
		if fine and panel:
			var cuts := []
			for e in m.doors:
				if absf(e.floor * HIGH - y) < 0.1:
					var o: Vector3 = plan.links[e.link].at - w[0]
					if absf(o.dot(w[2])) < 0.4 and o.dot(w[1]) > -0.5 and o.dot(w[1]) < w[3] + 0.5:
						cuts.append(Vector2(o.dot(w[1]) - plan.links[e.link].wide / 2 - 0.16, o.dot(w[1]) + plan.links[e.link].wide / 2 + 0.16))
			cuts.sort_custom(func(a, b): return a.x < b.x)
			var x := 0.0
			for c in cuts + [Vector2(w[3], w[3])]:
				if c.x - x > 0.25:
					var mid: Vector3 = Vector3(w[0].x, y, w[0].z) + w[1] * (x + c.x) / 2
					p.box(mid + w[2] * 0.03, Vector3(c.x - x, 0.82, 0.05), panel, yaw, "bf", false)
					p.box(mid + w[2] * 0.045 + Vector3(0, 0.82, 0), Vector3(c.x - x, 0.05, 0.08), panel, yaw, "f", false)
					var n := int((c.x - x) / 0.75)
					for i in n:
						p.box(mid + w[1] * (((i + 0.5) / n - 0.5) * (c.x - x)) + w[2] * 0.06 + Vector3(0, 0.26, 0), Vector3((c.x - x) / n - 0.2, 0.44, 0.02), panel, yaw, "f", false)
				x = maxf(x, c.y)


func _drape(m: Dictionary) -> String:
	var c: Color = [Color(0.5, 0.1, 0.12), Color(0.12, 0.22, 0.4), Color(0.14, 0.3, 0.2), Color(0.5, 0.38, 0.2), Color(0.34, 0.14, 0.32)][m.id * 7 % 5]
	return "fluffy_fabric/velour_velvet_diff #%s" % c.to_html(false)


## Cloth in n folds, its middle at `at`, seen from the side `into`.
func folds(at: Vector3, along: Vector3, into: Vector3, wide: float, n: int, foot: float, top: float, s) -> void:
	if not seen:
		return
	if along.cross(Vector3.UP).dot(into) < 0.0:
		along = -along
	for i in n:
		var a := at + along * (float(i) / n - 0.5) * wide + into * (0.02 + 0.1 * float(i % 2))
		var b := at + along * (float(i + 1) / n - 0.5) * wide + into * (0.02 + 0.1 * float((i + 1) % 2))
		p.quad(s, Vector3(a.x, foot, a.z), Vector3(b.x, foot, b.z), Vector3(b.x, top, b.z), Vector3(a.x, top, a.z), 0.8, 1.0)


func _curtains(m: Dictionary) -> void:
	if not seen or m.use in ["kitchen", "bath", "store", "fuse", "guard"] or m.use == "corridor" and kind != "villa":
		return
	var s := _drape(m)
	for w in m.get("panes", []):
		var into: Vector3 = -w.out
		var side := into.cross(Vector3.UP)
		var top: float = w.at.y + w.size.y / 2 + 0.22
		var foot: float = m.floor * HIGH + 0.03 if w.at.y - m.floor * HIGH < 3.0 else w.at.y - w.size.y / 2 - 0.2
		var wall_: Vector3 = Vector3(w.at.x, 0, w.at.z) + into * (WALL / 2 + 0.05)
		p.box(Vector3(wall_.x, top, wall_.z) + into * 0.06, Vector3(w.size.x + 1.15, 0.05, 0.05), "metals/brass", atan2(into.x, into.z), "", false)
		for e in [-1.0, 1.0]:
			var x0: float = w.size.x / 2 - 0.06
			var n := 7
			for i in n:
				var a: float = x0 + 0.52 * i / n
				var b: float = x0 + 0.52 * (i + 1) / n
				var za := 0.03 + 0.09 * float(i % 2)
				var zb := 0.03 + 0.09 * float((i + 1) % 2)
				var pa: Vector3 = wall_ + side * e * a + into * za
				var pb: Vector3 = wall_ + side * e * b + into * zb
				if e < 0:
					var t := pa
					pa = pb
					pb = t
				p.quad(s, Vector3(pb.x, foot, pb.z), Vector3(pa.x, foot, pa.z), Vector3(pa.x, top, pa.z), Vector3(pb.x, top, pb.z), 0.8, 1.0)


# ---- light ------------------------------------------------------------------------------------------------------------------------------------
const Lamp := preload("res://play/vault_job/lamp.gd")


func _lamp(what: String, m: Dictionary, at: Vector3, reach: float, power := 1.0, high := 3.4, on := true) -> Node3D:
	var l := Lamp.new(what, {"reach": reach, "power": power, "room": m.id if m else -1, "high": high})
	l.position = at
	g.add_child(l)
	l.on = on
	lamps.append(l)
	if m:
		m.get_or_add("lamps", []).append(l)
	return l


func _lights(m: Dictionary) -> void:
	var q: Rect2 = plan.inside(m)
	var c := q.get_center()
	var top: float = m.floor * HIGH + HIGH * m.levels - plan.slab
	var y: float = m.floor * HIGH
	match m.use:
		"hall":
			_lamp("chandelier" if kind != "bank" else "ball", m, Vector3(c.x, top, c.y), 8.0, 1.0, 7.4, true)
			m.lit = true
		"corridor":
			var on := r.randf() < 0.72
			var long := maxf(q.size.x, q.size.y)
			var n := maxi(1, roundi(long / 7.0))
			for i in n:
				var t := (i + 0.5) / n
				var at := Vector3(q.position.x + q.size.x * t, top, c.y) if q.size.x > q.size.y else Vector3(c.x, top, q.position.y + q.size.y * t)
				_lamp("works" if m.floor < ground else "ceiling", m, at, 3.8, 0.85, 3.6, on)
			m.lit = on
		_:
			var on: bool = r.randf() < {"kitchen": 0.7, "guard": 1.0, "laser": 1.0, "vault": 1.0, "fuse": 0.7}.get(m.use, 0.58)
			var what: String = {"kitchen": "ball", "bath": "ceiling", "guard": "works", "store": "works", "fuse": "works", "laser": "ceiling", "vault": "ceiling", "salon": "chandelier", "dining": "chandelier", "living": "chandelier", "music": "chandelier"}.get(m.use, "ball" if kind != "villa" else "lantern")
			if m.floor < ground and what not in ["ceiling"]:
				what = "works"
			var nx := maxi(1, roundi(q.size.x / 7.5))
			var nz := maxi(1, roundi(q.size.y / 7.5))
			for i in nx:
				for k in nz:
					_lamp(what, m, Vector3(q.position.x + q.size.x * (i + 0.5) / nx, top, q.position.y + q.size.y * (k + 0.5) / nz), clampf(maxf(q.size.x / nx, q.size.y / nz) * 0.62, 3.2, 5.5), 0.9, 3.6, on)
			m.lit = on


# ==== what one plays with: doors, hiding places, the kitchen, the offices, beams, vault, garden =============================================
const Gear := preload("res://play/vault_job/gear.gd")
const CLOSETS := ["wardrobe/wardrobe_bc152297", "wardrobe/wood_wardrobe_8d2a40bb", "ultimatefurniture/closet"]
const LOOT := [["trophy/trophy_2e32184e", 0.3], ["decor_art/brass_vase_04", 0.26], ["crown/crown_bdeedbaa", 0.17], ["electronics_appliances/mantel_clock_01", 0.17], ["ultimaterpg/gold_ingots", 0.12], ["decor_art/marble_bust_01", 0.34]]
const BUSHES := ["ultimate_modular_ruins/bush_large", "ultimate_modular_ruins/bush_small"]


func deck() -> void:
	for i in ways_in.size():
		var w: Dictionary = ways_in[i]
		w.key = w.link.lock
		_way_in(w)
	_doors()
	_plates()
	_ring_road()
	_hall()
	_kitchen()
	_office(named["office a"], "code a")
	_office(named["office b"], "code b")
	_guard_room()
	_strong_rooms()
	_hiding()
	_switches()
	_eyes()
	_small_things()
	_plants_outside()
	_merge()


var alias := {}  # spots that were taken together: old name -> the one that stayed


func real(name_: String) -> String:
	while alias.has(name_):
		name_ = alias[name_]
	return name_


## Spots that lie (nearly) on one another become one.
func _merge() -> void:
	var names: Array = p.spots.keys()
	for i in names.size():
		if not p.spots.has(names[i]):
			continue
		for k in range(i + 1, names.size()):
			if not p.spots.has(names[k]):
				continue
			var d: Vector3 = p.spots[names[k]].at - p.spots[names[i]].at
			if absf(d.y) < 0.5 and Vector2(d.x, d.z).length() < 0.6:
				alias[names[k]] = names[i]
				p.spots.erase(names[k])
	for e in p.roads:
		e.a = real(e.a)
		e.b = real(e.b)
	# nobody needs a way to every vase: a shorter map is a quicker map
	var ways := {}
	for e in p.roads:
		for k in [e.a, e.b]:
			ways[k] = ways.get(k, 0) + 1
	for k in ways:
		if ways[k] == 1 and k.contains(": ") and k.split(": ")[1].rstrip("'") in ["little table", "vase", "bars", "counter"]:
			p.spots.erase(k)
	p.roads = p.roads.filter(func(e): return e.a != e.b and p.spots.has(e.a) and p.spots.has(e.b))
	for w in ways_in:
		for k in ["outside", "foot"]:
			if w.has(k):
				w[k] = real(w[k])
	ring = ring.map(real)


func _box(o: Vector3) -> Rect2:
	return Rect2(o.x - 0.5, o.z - 0.5, 1, 1)


# ---- from outside in -------------------------------------------------------------------------------------------------------------------
func _way_in(w: Dictionary) -> void:
	var l: Dictionary = w.link
	var o := Vector3(w.out.x, 0, w.out.y)
	var side := o.cross(Vector3.UP)
	var yaw := atan2(o.x, o.z)
	var soil := ground_y() - 0.15
	w.outside = l.out
	match w.kind:
		"front":
			p.box(l.at + o * 1.0 - Vector3(0, 0.3, 0), Vector3(3.6, 0.3, 1.7), "stone_tiles/large_grey_tiles_diff", yaw, "b")
			for e in [-1.0, 1.0]:
				p.pillar(l.at + side * e * 1.45 + o * 1.45, 3.1, 0.34, stuff.trim)
			p.box(l.at + o * 0.95 + Vector3(0, 3.1, 0), Vector3(3.8, 0.32, 1.9), stuff.trim, yaw, "", true)
			p.box(l.at + o * 0.95 + Vector3(0, 3.42, 0), Vector3(4.05, 0.1, 2.1), stuff.trim, yaw, "", false)
			_lamp("ceiling", {}, l.at + o * 0.95 + Vector3(0, 3.08, 0), 3.6, 0.8, 3.1, true)
		"service":
			p.box(l.at + o * 0.8 - Vector3(0, 0.3, 0), Vector3(2.0, 0.3, 1.3), "stone_tiles/large_grey_tiles_diff", yaw, "b")
			var s := _lamp("sconce", {}, l.at + o * 0.17 + Vector3(0, 2.75, 0), 3.4, 0.7, 2.8, r.randf() < 0.6)
			s.rotation.y = yaw + PI
			for i in 2:
				g.loose(l.at + side * (1.7 + 0.8 * i) * (1.0 if r.randf() < 0.5 else -1.0) + o * 0.75 - Vector3(0, 0.15, 0), "bin" if i == 0 else "crate")
		"balcony":
			var deep := 1.9
			var wide := 3.4
			p.box(l.at + o * (WALL / 2 + deep / 2) - Vector3(0, 0.24, 0), Vector3(wide, 0.24, deep), "stone_tiles/large_grey_tiles_diff", yaw)
			p.box(l.at + o * (WALL / 2 + deep / 2) - Vector3(0, 0.4, 0), Vector3(wide - 0.3, 0.16, deep - 0.15), stuff.trim, yaw, "", false)
			var hand := 1.0 if r.randf() < 0.5 else -1.0
			var q: Vector3 = l.at + o * (WALL / 2 + deep - 0.08)
			var x := hand * 0.88
			p.railing([l.at + side * hand * (wide / 2 - 0.08) + o * WALL / 2, q + side * hand * (wide / 2 - 0.08), q + side * (x + hand * 0.66)], stuff.rail, "bars", 0.95)
			p.railing([q + side * (x - hand * 0.66), q - side * hand * (wide / 2 - 0.08), l.at - side * hand * (wide / 2 - 0.08) + o * WALL / 2], stuff.rail, "bars", 0.95)
			for e in [-1.0, 1.0]:
				p.box(Vector3(q.x, soil, q.z) + side * e * (wide / 2 - 0.12) - o * 0.05, Vector3(0.17, l.at.y - soil - 0.4, 0.17), stuff.trim, yaw)
			var foot := Vector3(q.x, soil, q.z) + side * x + o * 0.06
			_rungs(foot, l.at.y - soil, o, "metals/steel-brushed")
			for k in 3:  # the pipe it is fixed to
				p.box(foot + Vector3(0, 0.9 + k * 1.2, 0) - o * 0.02, Vector3(0.75, 0.07, 0.07), "metals/steel-brushed", yaw, "", false)
			var a: String = p.spot("ladder %d" % l.id, foot + o * 0.75, 0.8)
			var top: String = p.spot("ladder top %d" % l.id, l.at + side * x + o * (WALL / 2 + deep * 0.55), 0.7)
			p.road(a, top, "climb", func(): return g.hero == null or g.hero.hands.holds == null)
			p.road(top, l.out)
			w.foot = a
			w.top = foot
		"crawl":
			w.grille = Gear.Grille.new().set_up(g, l, o)
			g.grilles.append(w.grille)


## Iron rungs before a wall. (The kit's ladder has so deep a zone that one hangs too far off to reach a ledge that does not stick out.)
func _rungs(foot: Vector3, high: float, out: Vector3, s) -> void:
	var side := out.cross(Vector3.UP).normalized()
	var at := foot + out * 0.1
	for e in [-1.0, 1.0]:
		p.beam(at + side * e * 0.27, at + side * e * 0.27 + Vector3(0, high + 0.95, 0), 0.06, 0.06, s)
	for i in int(high / 0.32):
		var y := Vector3(0, 0.25 + i * 0.32, 0)
		p.beam(at - side * 0.27 + y, at + side * 0.27 + y, 0.045, 0.045, s)
	# a pier behind it: nobody can climb it from below the balcony
	p.box(foot - out * 0.17, Vector3(0.78, high - 0.4, 0.34), stuff.outside, atan2(out.x, out.z))
	var a: Area3D = p.zone("ladder", foot + out * 0.24, Vector3(0.7 if absf(side.x) > 0.5 else 0.08, high + 0.4, 0.7 if absf(side.z) > 0.5 else 0.08))
	a.set_meta("out", out)


## The walk round the house, the gate, the street.
func _ring_road() -> void:
	var b := bounds().grow(2.6)
	var soil := ground_y() - 0.15
	var on := []  # [how far round, spot]
	var round_ := func(q: Vector2) -> float:
		if absf(q.y - b.position.y) < 0.01:
			return q.x - b.position.x
		if absf(q.x - b.end.x) < 0.01:
			return b.size.x + q.y - b.position.y
		if absf(q.y - b.end.y) < 0.01:
			return b.size.x + b.size.y + b.end.x - q.x
		return 2 * b.size.x + b.size.y + b.end.y - q.y
	for c in [b.position, Vector2(b.end.x, b.position.y), b.end, Vector2(b.position.x, b.end.y)]:
		on.append([round_.call(c), p.spot("path corner %d" % on.size(), Vector3(c.x, soil, c.y), 1.1)])
	var join := func(from: String, at: Vector3, out: Vector2, name_: String):
		var q := Vector2(at.x, at.z)
		q = Vector2(q.x, b.position.y if out.y < 0 else b.end.y) if out.y != 0 else Vector2(b.position.x if out.x < 0 else b.end.x, q.y)
		for e in on:  # never two spots side by side
			var o: Vector3 = p.spots[e[1]].at
			if Vector2(o.x, o.z).distance_to(q) < 1.4 and from != e[1]:
				p.road(from, e[1])
				return
		if q.distance_to(Vector2(at.x, at.z)) < 1.2:  # it lies on the walk already
			on.append([round_.call(q), from])
			return
		on.append([round_.call(q), p.spot(name_, Vector3(q.x, soil, q.y), 1.1)])
		p.road(from, name_)
	var first := ways_in.filter(func(w): return w.has("foot")) + ways_in.filter(func(w): return not w.has("foot"))
	for w in first:
		var from: String = w.get("foot", w.outside)
		join.call(from, p.spots[from].at, Vector2(w.out), "path %d" % w.link.id)
	var gy := Vector3(gate.at.x, soil, gate.at.z)
	var inn: String = p.spot("gate", gy - gate.out * 2.3, 1.3)
	var out_: String = p.spot("street", gy + gate.out * 2.6, 1.3)
	var a: Vector3 = p.spots[inn].at
	var to := Vector2(clampf(a.x, b.position.x, b.end.x), clampf(a.z, b.position.y, b.end.y))
	var close := ""
	for e in on:
		var o: Vector3 = p.spots[e[1]].at
		if Vector2(o.x, o.z).distance_to(to) < 1.4:
			close = e[1]
	if close == "":
		close = "path to the gate"
		on.append([round_.call(to), p.spot(close, Vector3(to.x, soil, to.y), 1.1)])
	p.road(inn, close)
	p.road(inn, out_, "walk", func(): return g.gate != null and g.gate.done)
	on.sort_custom(func(x, y): return x[0] < y[0])
	ring = on.map(func(x): return x[1])
	for i in on.size():  # so close together that one is always near one of them, also right at the wall
		var a_: Vector3 = p.spots[on[i][1]].at
		var b_: Vector3 = p.spots[on[(i + 1) % on.size()][1]].at
		var n := ceili(a_.distance_to(b_) / 4.1)
		var last: String = on[i][1]
		for k in range(1, n):
			var next: String = p.spot("walk %d.%d" % [i, k], a_.lerp(b_, float(k) / n), 3.0)
			p.road(last, next)
			last = next
		p.road(last, on[(i + 1) % on.size()][1])
		p.spots[on[i][1]].radius = maxf(p.spots[on[i][1]].radius, 3.0)
	# what lies about on the walk: a ball, an empty carton
	for i in on.size():
		if on[i][1] == close:
			for k in [-1, 1]:
				var o: Vector3 = p.spots[on[posmod(i + k, on.size())][1]].at
				var c: Vector3 = p.spots[close].at
				var way_ := (o - c).limit_length(r.randf_range(1.5, 2.6))
				g.loose(c + way_ + Vector3(0, 0.05, 0), "ball" if k == 1 else "carton")
	g.loose(gy + gate.out * 3.6 + Basis(Vector3.UP, atan2(-gate.out.x, -gate.out.z)) * Vector3(-1.2, 0.05, 0), "carton")
	# the gate itself, the van behind it
	var yaw := atan2(-gate.out.x, -gate.out.z)
	var turn_ := Basis(Vector3.UP, yaw)
	g.gate = Gear.Gate.new().set_up(g, "garden gate", gy, yaw, gy + turn_ * Vector3(2.15, 0, 1.35))
	p.road(inn, p.spot("gate reader", gy + turn_ * Vector3(2.15, 0, 1.35), 0.8))
	van = gy + gate.out * 7.5 + turn_ * Vector3(-3.0, 0, 0)
	p.prop(["truck/low_poly_truck_98826ebd", "van", "truck"], van, yaw + PI / 2, 2.4)
	p.road(out_, p.spot("van", van - gate.out * 2.2 + turn_ * Vector3(0.5, 0, 0), 1.4))
	# the world ends behind the street
	var e := lot.grow(14.0)
	for q in _around(e.grow(1.0), e):
		p.block(Vector3(q.get_center().x, soil, q.get_center().y), Vector3(maxf(q.size.x, 0.5), 6.0, maxf(q.size.y, 0.5)))


var ring := []
var van := Vector3.ZERO


## A small plate over every door says what lies behind it.
func _plates() -> void:
	const NAMES := {"office a": "OFFICE A", "office b": "OFFICE B", "kitchen": "KITCHEN", "fuse": "FUSES", "laser": "VAULT", "guard": "GUARDS", "hall": "HALL", "stairs": "STAIRS"}
	for l in plan.links:
		if not l.how in ["door", "arch"] or l.a < 0 or l.b < 0 or l.get("safe", false) or not l.has("at"):
			continue
		var d := Vector3(l.dir.x, 0, l.dir.y)
		for e in [[l.a, 1.0], [l.b, -1.0]]:  # what lies in room a is read by who stands in room b
			var t: String = NAMES.get(plan.rooms[e[0]].use, "")
			if t == "":
				continue
			var o: Vector3 = d * e[1]
			var at: Vector3 = l.at + o * (WALL / 2 + 0.03) + Vector3(0, l.high + 0.5, 0)
			p.box(at - Vector3(0, 0.13, 0), Vector3(0.2 + 0.135 * t.length(), 0.26, 0.03), "metals/brass", atan2(o.x, o.z), "", false)
			if g.seen:
				var s := Label3D.new()
				s.text = t
				s.font_size = 64
				s.outline_size = 0
				s.pixel_size = 0.0032
				s.modulate = Color(0.08, 0.06, 0.04)
				s.position = at + o * 0.025
				s.rotation.y = atan2(o.x, o.z)
				p.add_child(s)


func _doors() -> void:
	var look: String = {"gallery": "dark", "bank": "warm", "villa": "white"}[kind]
	for l in plan.links:
		if l.how != "door" or l.get("safe", false) or l.get("kind", "") == "crawl" or l.arch and l.b >= 0:
			continue
		var out: String = l.get("kind", "")
		if out == "" and r.randf() < 0.12:
			continue
		var d := Gear.Swing.new()
		if out == "front":
			d.lock = "card"
		d.set_up(g, l, look if out == "" else "green" if out == "front" and kind == "villa" else "dark" if out == "front" else "steel" if out == "service" else "white")
		l.leaf = d
		g.doors.append(d)


# ---- rooms with work in them -----------------------------------------------------------------------------------------------------------
func _hall() -> void:
	var n := nook(named.hall, 1.5, 0.08, "house plan", 2.0)
	if n.is_empty():
		n = nook(named.hall, 1.5, 0.08, "house plan", 0.5)
	g.board = Gear.Board.new()
	if n.is_empty():  # a hall without walls: it stands on feet of its own
		var m: Dictionary = named.hall
		var at := island(m, Vector2(1.7, 1.7), 0.3)
		if at == Vector3.INF:
			at = m.hub + Vector3(1.6, 0, 1.6)
		var to: Vector3 = m.hub - at
		var into := Vector3(signf(to.x), 0, 0) if absf(to.x) > absf(to.z) else Vector3(0, 0, signf(to.z))
		if into == Vector3.ZERO:
			into = Vector3(0, 0, 1)
		n = {"at": at, "yaw": atan2(-into.x, -into.z), "stand": at + into * 0.85}
		n.spot = way(m, "house plan", n.stand, m.name)
		g.board.feet = true
		p.block(at, Vector3(1.5, 2.1, 0.12), n.yaw)
	g.board.set_up(g, "house plan", n.at, n.yaw, n.stand)
	g.board.set_meta("spot", n.spot)
	named.hall.erase("near")


func _kitchen() -> void:
	var m: Dictionary = named.kitchen
	var y: float = m.floor * HIGH
	var tone: String = pick(["green", "blue", "oak"])
	var parts := [["cupboard", 1.2], ["sink", 0.9], ["stove", 0.76], ["cupboard", 1.2]]
	var rows := [parts] if r.randf() < 0.7 else [parts.slice(0, 2), parts.slice(2)]
	var n := {}
	var got := []
	for row_ in rows:
		var w := 0.0
		for q in row_:
			w += q[1]
		n = nook(m, w, 0.66, "counter", 0.8)
		if n:
			got.append([row_, w, n])
	if got.size() < rows.size():  # no wall is long enough: each by itself
		for q in got:
			m.taken.erase(q[2].box)
		got = []
		for q in parts:
			n = nook(m, q[1], 0.66, q[0], 0.8)
			if n:
				got.append([[q], q[1], n])
	var fronts := []
	for q in got:
		n = q[2]
		var x: float = -q[1] / 2
		for part in q[0]:
			var at: Vector3 = n.at + n.along * (x + part[1] / 2)
			var stand: Vector3 = n.stand + n.along * (x + part[1] / 2)
			x += part[1]
			var node: Node3D
			match part[0]:
				"sink":
					p.prop(["kitchen_fixtures/%s_base_double" % tone], at, n.yaw, 0.88, "box")
					p.box(at + Vector3(0, 0.88, 0) + n.into * 0.0, Vector3(part[1], 0.05, 0.68), "stone_tiles/granite_tile_diff", n.yaw, "", false)
					p.box(at + Vector3(0, 0.935, 0), Vector3(0.62, 0.012, 0.46), "metals/steel-brushed", n.yaw, "b", false)
					p.box(at + Vector3(0, 0.942, 0), Vector3(0.52, 0.004, 0.36), "marble/dark_marble", n.yaw, "b", false)
					p.box(at + Vector3(0, 0.93, 0) - n.into * 0.27, Vector3(0.05, 0.36, 0.05), "metals/steel-brushed", n.yaw, "", false)
					p.box(at + Vector3(0, 1.25, 0) - n.into * 0.16, Vector3(0.04, 0.04, 0.26), "metals/steel-brushed", n.yaw, "", false)
					node = Gear.Sink.new().set_up(g, "sink", at, n.yaw, stand)
					g.sink = node
				"stove":
					p.prop(["kitchen_fixtures/stove026", "kitchen_fixtures/stove027", "stove"], at, n.yaw, 0.92, "box")
					node = Gear.Stove.new().set_up(g, "stove", at, n.yaw, stand)
					g.stove = node
				"cupboard":
					node = _cupboard(at, n, stand, tone)
			node.set_meta("spot", way(m, part[0], stand, n.from))
			fronts.append(node)
	var hide_: int = r.randi() % g.cupboards.size()
	g.cupboards[hide_].inside = ["drops", ""] if r.randf() < 0.5 else ["", "drops"]
	# the table with the captain's cup
	var size := Vector2(1.3, 0.85)
	var at := island(m, size, 0.5)
	if at == Vector3.INF:
		n = nook(m, 1.2, 0.8, "table", 0.8)
		at = n.at if n else Vector3(m.hub.x, y, m.hub.z)
	p.prop(["furniture/wooden_table_02", "furniture/painted_wooden_table"], at, 0.0, 0.78, "box")
	var best := ""
	var stand := at + Vector3(0, 0, 0.95)
	for d in [Vector3(0, 0, 1), Vector3(0, 0, -1), Vector3(1, 0, 0), Vector3(-1, 0, 0)]:
		var s: Vector3 = at + d * ((size.y if d.z else size.x) / 2 + 0.5)
		if Uses.clear(m, _small(s), 0.0) or not m.taken.any(func(t): return t.grow(0.3).has_point(Vector2(s.x, s.z))):
			var f := _from(m, s)
			if f and (best == "" or p.spots[f].at.distance_to(s) < p.spots[best].at.distance_to(stand)):
				best = f
				stand = s
	var edge: Vector3 = (stand - at).normalized()  # it stands at the edge one comes to
	var half: float = (size.y if absf(edge.z) > 0.5 else size.x) / 2
	g.cup = Gear.Cup.new().set_up(g, "captain's cup", at + edge * (half - 0.24), atan2(-edge.x, -edge.z), stand)
	g.cup.set_meta("spot", way(m, "table", stand, best if best else m.name))
	_in_the_way({"stand": stand, "from": best if best else m.name}, "stool")
	var c = g.cupboards[r.randi() % g.cupboards.size()]
	g.pot = Gear.Pot.new().set_up(g, c.global_position + c.global_basis * Vector3(r.randf_range(-0.3, 0.3), 0.94, -0.05))
	g.pot.rotation.y = c.rotation.y + PI
	for k in 2:
		n = nook(m, 0.75, 0.7, "shelf", 1.8)
		if n:
			p.prop(["kitchen_fixtures/refrigerator034"] if k == 0 else ["furniture/painted_wooden_cabinet_02", "furniture/drawer_cabinet"], n.at, n.yaw, 1.85, "box")


func _small(o: Vector3) -> Rect2:
	return Rect2(o.x - 0.3, o.z - 0.3, 0.6, 0.6)


func _cupboard(at: Vector3, n: Dictionary, stand: Vector3, tone: String) -> Node3D:
	var c := Gear.Drawers.new()
	c.shape = "cupboard"
	c.inside = ["", "coins" if r.randf() < 0.3 else ""]
	var col: String = {"green": "#5d7a5c", "blue": "#48627c", "oak": "#9a7444"}[tone]
	var s := "plaster %s" % col
	var side: Vector3 = n.along
	var yaw: float = n.yaw
	for e in [-1.0, 1.0]:  # the carcass is open in front, the leaves close it
		p.box(at + side * e * 0.585, Vector3(0.03, 0.88, 0.6), s, yaw, "", false)
	p.box(at - n.into * 0.29, Vector3(1.2, 0.88, 0.03), s, yaw, "", false)
	for y in [0.08, 0.45]:
		p.box(at + Vector3(0, y, 0), Vector3(1.17, 0.03, 0.56), s, yaw, "", false)
	p.box(at, Vector3(1.2, 0.08, 0.5), "marble/dark_marble", yaw, "", false)
	p.box(at + Vector3(0, 0.88, 0), Vector3(1.2, 0.05, 0.68), "stone_tiles/granite_tile_diff", yaw, "", false)
	p.block(at, Vector3(1.2, 0.93, 0.62), yaw)
	for e in [-0.35, 0.3]:
		p.prop(["kitchen_objects/plant0%d" % r.randi_range(10, 25), "food_and_utensils/coffee_cup_3"] if e > 0 and r.randf() < 0.4 else ["food_and_utensils/kettle_16", "bowl"], at + side * e + Vector3(0, 0.48, 0), r.randf() * TAU, 0.2, "none")
	c.set_up(g, "kitchen cupboard", at, yaw, stand)
	if seen:
		for e in [-1.0, 1.0]:
			var leaf := Node3D.new()
			leaf.position = Vector3(e * 0.59, 0.48, -0.31)
			leaf.set_meta("way", e)
			var k := Gear.Make.new()
			k.color = Color(col)
			k.box("wood", Vector3(-e * 0.29, 0, 0), Vector3(0.57, 0.76, 0.025), 0.008)
			k.color = Color(col).darkened(0.15)
			k.box("wood", Vector3(-e * 0.29, 0, -0.008), Vector3(0.42, 0.6, 0.02), 0.01)
			k.color = Gear.BRASS
			k.ball("gold", Vector3(-e * 0.51, 0.12, -0.035), 0.022)
			leaf.add_child(k.node())
			c.add_child(leaf)
			c.fronts.append(leaf)
	g.cupboards.append(c)
	return c


func _office(m: Dictionary, what: String) -> void:
	var some := []
	var n := nook(m, 1.7, 0.78, "desk", 0.8)
	if n:
		var d := Gear.Drawers.new()
		d.shape = "desk"
		d.inside = ["", "", ""] if r.randf() < 0.5 else ["", "", "", ""]
		d.set_up(g, "desk", n.at, n.yaw, n.stand)
		p.block(n.at, Vector3(1.6, 0.8, 0.74), n.yaw)
		p.prop(["lighting/desk_lamp_arm_01"], n.at + n.along * 0.6 + Vector3(0, 0.79, 0) - n.into * 0.15, n.yaw + 0.6, 0.45, "none")
		p.prop(["laptop/travel_mate_p_series_notebook", "telephone/phone_eb42c07e"] if r.randf() < 0.6 else ["telephone/phone_eb42c07e"], n.at - n.along * 0.45 + Vector3(0, 0.79, 0), n.yaw + PI, 0.2, "none")
		_lamp("desk", m, n.at + n.along * 0.5 + Vector3(0, 0.95, 0) + n.into * 0.1, 2.4, 0.9, 1.6, true)
		_in_the_way(n, "chair")
		some.append([d, n])
	n = nook(m, 0.66, 0.66, "cabinet", 1.5)
	if n:
		var d := Gear.Drawers.new()
		d.shape = "cabinet"
		d.inside = ["", "", ""]
		d.set_up(g, "file cabinet", n.at, n.yaw, n.stand)
		p.block(n.at, Vector3(0.62, 1.32, 0.62), n.yaw)
		some.append([d, n])
	n = nook(m, 1.2, 0.12, "picture", 2.0)
	if n:
		var d := Gear.Picture.new()
		d.inside = ""
		d.set_up(g, "loose picture", n.at, n.yaw, n.stand)
		some.append([d, n])
	if some.size() < 2 or r.randf() < 0.5 * Yard.hard:
		n = nook(m, 1.15, 0.55, "dresser", 0.95)
		if n:
			var d := Gear.Drawers.new()
			d.shape = "dresser"
			d.inside = ["", "", ""]
			d.set_up(g, "chest of drawers", n.at, n.yaw, n.stand)
			p.block(n.at, Vector3(1.12, 0.95, 0.52), n.yaw)
			some.append([d, n])
	var k := r.randi() % some.size()
	for i in some.size():
		var d = some[i][0]
		d.set_meta("spot", some[i][1].spot)
		if d is Gear.Picture:
			d.inside = what if i == k else ""
		elif i == k:
			d.inside[r.randi() % d.inside.size()] = what
		if d is Gear.Drawers:
			for j in d.inside.size():
				if d.inside[j] == "" and r.randf() < 0.22:
					d.inside[j] = pick(["coins", "coins", "dust"])
	g.stores[what] = some.map(func(x): return x[0])
	g.keeper[what] = some[k][0]


## Something loose stands where one has to go: push it aside.
func _in_the_way(n: Dictionary, what: String) -> void:
	var from: Vector3 = p.spots[n.from].at
	var d := Vector2(from.x - n.stand.x, from.z - n.stand.z)
	if d.length() > 0.5:
		d = d.normalized() * minf(0.8, d.length() * 0.6)
	g.loose(n.stand + Vector3(d.x, 0, d.y), what)


func _guard_room() -> void:
	var m: Dictionary = named.guard
	var n := nook(m, 1.9, 0.72, "camera desk", 1.4)
	if n:
		g.screens = Gear.Monitors.new().set_up(g, "camera desk", n.at, n.yaw, n.stand)
		g.screens.set_meta("spot", n.spot)
		p.block(n.at, Vector3(1.8, 1.3, 0.66), n.yaw)
		_in_the_way(n, "chair")
	for i in 2:
		n = nook(m, 0.8, 0.5, "locker", 2.0)
		if n:
			_locker(n)
			_hide(n, "locker", m)


func _hide(n: Dictionary, what: String, m: Dictionary) -> Node3D:
	var h := Gear.Hideout.new()
	h.kind = what
	h.set_up(g, "hiding place", n.at, n.yaw, n.stand)
	h.set_meta("spot", n.spot)
	h.set_meta("room", m.id if m else -1)
	g.hides.append(h)
	return h


## A steel locker with two doors.
func _locker(n: Dictionary) -> void:
	p.block(n.at, Vector3(0.8, 2.05, 0.5) if absf(n.into.z) > 0.5 else Vector3(0.5, 2.05, 0.8))
	if not seen:
		return
	var tone := Color({"gallery": "#6f8596", "bank": "#7f8d70", "villa": "#9a7f66"}[kind])
	var m := Gear.Make.new()
	m.color = tone.darkened(0.15)
	m.box("paint", Vector3(0, 1.06, 0.01), Vector3(0.8, 1.98, 0.46), 0.015)
	m.color = Color("#30383f")
	m.box("paint", Vector3(0, 0.04, 0.02), Vector3(0.74, 0.08, 0.42), 0.0)
	for x: float in [-0.2, 0.2]:
		m.color = tone.lightened(0.08)
		m.box("paint", Vector3(x, 1.07, -0.232), Vector3(0.375, 1.88, 0.03), 0.01)
		m.color = Color("#252c33")
		for y: float in [1.7, 1.745, 1.79, 1.835, 0.3, 0.345, 0.39]:
			m.box("paint", Vector3(x, y, -0.249), Vector3(0.21, 0.016, 0.008), 0.0)
		m.color = Color("#c9d1d8")
		m.box("metal", Vector3(x - signf(x) * 0.13, 1.08, -0.262), Vector3(0.026, 0.17, 0.03), 0.006)
		m.box("metal", Vector3(x, 1.5, -0.25), Vector3(0.13, 0.05, 0.008), 0.0)
	var o: Node3D = m.node()
	o.position = n.at
	o.rotation.y = n.yaw
	g.add_child(o)


func _strong_rooms() -> void:
	var m: Dictionary = named.fuse
	var n := nook(m, 1.0, 0.18, "fuse box", 2.0)
	if n.is_empty():
		n = nook(m, 1.0, 0.18, "fuse box", 0.8)
	g.fuse = Gear.Fuse.new().set_up(g, "fuse box", n.at, n.yaw, n.stand)
	g.fuse.set_meta("spot", n.spot)
	_in_the_way(n, "crate")
	# beams across the room before the vault
	m = named.laser
	var l: Dictionary = plan.links.filter(func(x): return x.get("safe", false))[0]
	var away := Vector3(l.dir.x, 0, l.dir.y) * (-1.0 if l.a == m.id else 1.0)  # from the vault into the laser room
	var q: Rect2 = plan.inside(m)
	var wide: float = q.size.y if absf(away.x) > 0.5 else q.size.x
	var long: float = q.size.x if absf(away.x) > 0.5 else q.size.y
	var mid := Vector3(q.get_center().x, m.floor * HIGH, q.get_center().y)
	for i in (2 if long > 5.6 else 1):
		var at: Vector3 = l.at + away * (1.95 + i * 0.95)
		at = Vector3(at.x, 0, mid.z) if absf(away.x) > 0.5 else Vector3(mid.x, 0, at.z)
		at.y = m.floor * HIGH
		var b := Gear.Beams.new()
		b.wide = wide
		b.t = i * 2.0
		b.set_up(g, "laser beams", at, atan2(away.x, away.z))
		g.beams.append(b)
		m.taken.append(Rect2(Vector2(at.x, at.z) - Vector2.ONE * 0.4, Vector2.ONE * 0.8))
	var yaw := atan2(-away.x, -away.z)
	g.vault = Gear.Vault.new().set_up(g, "vault door", l.at + away * (WALL / 2 + 0.18), yaw, l.at + away * (WALL / 2 + 1.0))
	# behind it
	m = named.vault
	q = plan.inside(m)
	mid = Vector3(q.get_center().x, m.floor * HIGH, q.get_center().y)
	var at := mid - away * 0.5
	g.jewel = Gear.Jewel.new()
	g.jewel.tone = pick([Color(0.2, 0.95, 0.65), Color(0.35, 0.6, 1.0), Color(1.0, 0.25, 0.35), Color(1.0, 0.75, 0.25), Color(0.8, 0.4, 1.0)])
	g.jewel.set_up(g, "the jewel", at, r.randf() * TAU, at + away * 0.95)
	g.jewel.usable(false)  # behind a vault door
	p.block(at, Vector3(0.75, 1.1, 0.75))
	m.taken.append(Rect2(Vector2(at.x, at.z) - Vector2.ONE * 0.6, Vector2.ONE * 1.2))
	m.lanes.append([Vector2(l.at.x, l.at.z), Vector2(at.x, at.z)])
	for i in 6:
		n = nook(m, 1.0, 0.45, "bars", 1.6)
		if n:
			for y in [0.02, 0.6, 1.2]:
				p.box(n.at + Vector3(0, y, 0), Vector3(1.0, 0.05, 0.42), "metals/steel-brushed", n.yaw, "", false)
			for e in [-0.48, 0.48]:
				p.box(n.at + n.along * e, Vector3(0.05, 1.7, 0.42), "metals/steel-brushed", n.yaw, "", false)
			p.block(n.at, Vector3(1.0, 1.7, 0.42), n.yaw)
			for y in [0.07, 0.65, 1.25]:
				for x in [-0.24, 0.24]:
					if r.randf() < 0.8:
						var t: Array = pick([["ultimaterpg/gold_ingots", 0.22], ["ultimaterpg/gold_ingots", 0.22], ["crown/crown_bdeedbaa", 0.2], ["decor_art/brass_vase_04", 0.3]])
						p.prop([t[0]], n.at + n.along * x + Vector3(0, y, 0), n.yaw + r.randf_range(-0.3, 0.3), t[1], "none")
	_glow_strips(m, g.jewel.tone)


func _glow_strips(m: Dictionary, tone: Color) -> void:
	var q: Rect2 = plan.inside(m).grow(-0.05)
	var y: float = m.floor * HIGH + 0.04
	var s: Material = Lamp._glow(tone.lerp(Color.WHITE, 0.3), 1.2)
	for e in [[Vector3(q.get_center().x, y, q.position.y), Vector3(q.size.x, 0.04, 0.04)], [Vector3(q.get_center().x, y, q.end.y), Vector3(q.size.x, 0.04, 0.04)],
			[Vector3(q.position.x, y, q.get_center().y), Vector3(0.04, 0.04, q.size.y)], [Vector3(q.end.x, y, q.get_center().y), Vector3(0.04, 0.04, q.size.y)]]:
		p.box(e[0], e[1], s, 0.0, "", false)


# ---- all over the house --------------------------------------------------------------------------------------------------------------------
func _hiding() -> void:
	for m in plan.rooms:
		if m.use in ["stairs", "vault", "laser", "guard"]:
			continue
		var n := 2 if m.use == "corridor" and maxf(m.rect.size.x, m.rect.size.y) > 14 else 1 if m.use in ["corridor", "hall", "kitchen", "office a", "office b", "fuse"] or r.randf() < 0.5 else 0
		for i in n:
			var plain: bool = m.floor < ground or m.use in ["archive", "store", "fuse", "kitchen"]
			if not plain and r.randf() < 0.4:  # a heavy curtain before the wall, wide enough for one
				var c := nook(m, 1.25, 0.4, "hiding place", 2.0)
				if c:
					var tall_: float = HIGH - plan.slab - 0.45
					p.box(c.back + c.into * 0.2 + Vector3(0, tall_, 0), Vector3(1.4, 0.05, 0.05), "metals/brass", c.yaw, "", false)
					folds(c.back + c.into * 0.2, c.along, c.into, 1.25, 11, c.at.y + 0.02, c.at.y + tall_, _drape(m))
					var h := _hide(c, "curtain", m)
					h.size = Vector3(1.25, 2.4, 0.4)
				continue
			var k := nook(m, 0.8 if plain else 1.1, 0.52 if plain else 0.66, "hiding place", 2.0)
			if k:
				if plain:
					_locker(k)
				else:
					p.prop([pick(CLOSETS)], k.at, k.yaw, 2.05, "box")
				_hide(k, "locker" if plain else "wardrobe", m)


func _switches() -> void:
	for m in plan.rooms:
		if m.use in ["stairs", "vault", "laser"]:
			continue
		var some := 0
		for e in m.doors:
			var l: Dictionary = plan.links[e.link]
			if e.floor != m.floor or some >= (2 if m.use in ["corridor", "hall"] else 1) or l.how == "open" or l.get("safe", false) or l.b < 0:
				continue
			var into := Vector3(e.at.x - l.at.x, 0, e.at.z - l.at.z).normalized()
			var side := into.cross(Vector3.UP)
			var q: Rect2 = plan.inside(m)
			for hand in [1.0, -1.0]:
				var at: Vector3 = l.at + into * (WALL / 2 + 0.01) + side * hand * (l.wide / 2 + 0.36)
				var c := Vector2(at.x, at.z) + Vector2(into.x, into.z) * 0.3
				if q.grow(-0.15).has_point(c) and not m.taken.any(func(t): return t.grow(0.1).has_point(c)):
					var s := Gear.Switch.new()
					s.room = m
					s.set_up(g, "light switch", at, atan2(-into.x, -into.z), at + into * 0.45)
					m.taken.append(Rect2(c - Vector2.ONE * 0.2, Vector2.ONE * 0.4))
					m.get_or_add("hung", []).append([at, 0.3])
					m.get_or_add("switches", []).append(s)
					g.switches.append(s)
					some += 1
					break


func _eyes() -> void:
	var n := roundi(lerpf(1.0, 5.4, Yard.hard))
	var some: Array = plan.rooms.filter(func(m): return m.use in ["corridor", "hall", "laser"] or m.use in ["treasures", "sculptures", "paintings"])
	some.sort_custom(func(a, b): return (3.0 if a.use == "laser" else 0.0) + a.rect.get_area() * 0.02 + float(hash([a.id, turn]) % 100) / 40.0 > (3.0 if b.use == "laser" else 0.0) + b.rect.get_area() * 0.02 + float(hash([b.id, turn]) % 100) / 40.0)
	for m in some.slice(0, n):
		var q: Rect2 = plan.inside(m).grow(-0.22)
		var c := q.get_center()
		var corner := Vector2(q.position.x if r.randf() < 0.5 else q.end.x, q.position.y if r.randf() < 0.5 else q.end.y)
		var to := c - corner
		var e := Gear.Eye.new()
		e.pace = lerpf(0.55, 1.0, Yard.hard)
		e.swing = 0.75 if minf(q.size.x, q.size.y) > 3.5 else 0.3
		e.far = clampf(to.length() * 1.5, 6.0, 10.5)
		if minf(q.size.x, q.size.y) < 3.5:
			to = Vector2(signf(to.x), signf(to.y) * 0.12) if q.size.x > q.size.y else Vector2(signf(to.x) * 0.12, signf(to.y))
		e.set_up(g, "camera", Vector3(corner.x, m.floor * HIGH + 2.95, corner.y), atan2(-to.x, -to.y))
		g.eyes.append(e)


## Valuables on little tables, first aid, sleeping dust, loose vases.
func _small_things() -> void:
	var some: Array = plan.rooms.filter(func(m): return m.use not in ["stairs", "vault", "laser", "corridor", "fuse", "kitchen", "store"])
	some.sort_custom(func(a, b): return hash([a.id, turn, W]) < hash([b.id, turn, W]))
	for i in some.size():
		var m: Dictionary = some[i]
		if i > 5:
			break
		var n := nook(m, 0.55, 0.46, "little table", 0.8)
		if n.is_empty():
			continue
		p.prop(["furniture/side_table_tall_01", "furniture/side_table_01"], n.at, n.yaw, 0.72, "box")
		var l := Gear.Loot.new()
		l.kind = "aid" if i == 1 else "dust" if i == 2 else "coins" if i == 3 else "loot"
		var t: Array = pick(LOOT)
		l.id = t[0] if l.kind == "loot" else {"aid": "first aid kit", "dust": "potion", "coins": "coins"}[l.kind]
		l.tall = t[1] if l.kind == "loot" else 0.2
		l.set_up(g, {"loot": "valuables", "aid": "first aid", "dust": "sleeping dust", "coins": "coins"}[l.kind], n.at + Vector3(0, 0.73, 0), n.yaw, n.stand)
		l.set_meta("spot", n.spot)
		g.loot.append(l)
	for k in p.spots.keys():  # empty cartons in the way behind the doors of the working rooms
		if k.begins_with(named.kitchen.name + " > ") or k.begins_with(named.fuse.name + " > "):
			g.loose(p.spots[k].at + Vector3(r.randf_range(-0.2, 0.2), 0.03, r.randf_range(-0.2, 0.2)), "carton")
	for m in plan.rooms:
		if m.use in ["corridor", "hall", "salon", "paintings", "sculptures"] and r.randf() < 0.6:
			var n := nook(m, 0.5, 0.5, "vase", 1.0)
			if n:
				p.box(n.at, Vector3(0.36, 0.86, 0.36), "marble/dark_marble" if kind != "villa" else "wood/dark_wood_diff", n.yaw, "b", true)
				p.box(n.at + Vector3(0, 0.86, 0), Vector3(0.44, 0.04, 0.44), stuff.trim, n.yaw)
				g.loose(n.at + Vector3(0, 0.9, 0), "vase")
		if m.use in ["fuse", "store"]:
			for i in 2:
				var at := island(m, Vector2(0.7, 0.7), 0.35)
				if at != Vector3.INF:
					m.taken.pop_back()
					g.loose(at, "crate")


# ---- the garden ------------------------------------------------------------------------------------------------------------------------------
func _plants_outside() -> void:
	var soil := ground_y() - 0.15
	var b := bounds()
	var free := func(c: Vector2, room_: float) -> bool:
		return lot.grow(-room_ - 0.4).has_point(c) and not b.grow(room_ + 0.4).has_point(c) and p.off_roads(Vector3(c.x, soil, c.y), room_ + 0.55)
	var n := 0
	var at_all := []
	for tries in 200:
		if n >= 5:
			break
		var c := Vector2(r.randf_range(lot.position.x, lot.end.x), r.randf_range(lot.position.y, lot.end.y))
		if free.call(c, 0.9) and at_all.all(func(o): return o.distance_to(c) > 6.0):
			var spot_: String = ring.reduce(func(x, y): return x if Vector2(p.spots[x].at.x, p.spots[x].at.z).distance_to(c) < Vector2(p.spots[y].at.x, p.spots[y].at.z).distance_to(c) else y)
			var s: Vector3 = p.spots[spot_].at
			var to := (Vector2(s.x, s.z) - c).normalized()
			var at := Vector3(c.x, soil, c.y)
			var o := {"at": at, "yaw": atan2(-to.x, -to.y), "stand": at + Vector3(to.x, 0, to.y) * 1.05}
			o.spot = p.spot("bush %d" % n, o.stand, 0.9)
			p.road(spot_, o.spot)
			p.prop([pick(BUSHES), "bush"], at, r.randf() * TAU, 1.35, "none")
			p.block(at, Vector3(0.9, 1.0, 0.9))
			_hide(o, "bush", {})
			at_all.append(c)
			n += 1
	for i in 60:
		var c := Vector2(r.randf_range(lot.position.x, lot.end.x), r.randf_range(lot.position.y, lot.end.y))
		if free.call(c, 1.0) and at_all.all(func(o): return o.distance_to(c) > 2.6):
			at_all.append(c)
			if i % 3 == 0:
				p.prop(["tree real", "tree"], Vector3(c.x, soil, c.y), r.randf() * TAU, r.randf_range(4.5, 7.0), "trunk")
			else:
				p.prop([pick(BUSHES), "bush"], Vector3(c.x, soil, c.y), r.randf() * TAU, r.randf_range(0.6, 1.1), "none")
	# lamps on the paths
	var k := 0
	for s in ring:
		var a: Vector3 = p.spots[s].at
		var o := Vector2(a.x, a.z) - b.get_center()
		if k < 4 and ("corner" in s or "gate" in s):
			var at := a + Vector3(signf(o.x), 0, signf(o.y)) * 1.1
			if lot.grow(-0.8).has_point(Vector2(at.x, at.z)):
				post(at, r.randf() < lerpf(0.4, 0.9, Yard.hard))
				k += 1
	for e in [-1.0, 1.0]:
		post(gate.at + gate.out * 2.2 + gate.out.cross(Vector3.UP) * e * 5.0 + Vector3(0, soil - gate.at.y, 0), true)
	if not seen:
		return
	# the town round about: only looked at, so it has luck of its own (the game without pictures must not lose count)
	var own := r
	r = RandomNumberGenerator.new()
	r.seed = hash([W, D, turn, kind])
	var far := lot.grow(13.0)
	for d in NEAR:
		var long := far.size.x if d.y else far.size.y
		var x := r.randf_range(0.0, 3.0)
		while x < long:
			var w := r.randf_range(8.0, 12.0)
			var c := Vector2(far.position.x + x + w / 2, far.position.y - 4.0 if d.y < 0 else far.end.y + 4.0) if d.y else Vector2(far.position.x - 4.0 if d.x < 0 else far.end.x + 4.0, far.position.y + x + w / 2)
			_town_house(Vector3(c.x, soil, c.y), Vector2(d), w * 0.94, r.randf_range(7.0, 14.0))
			x += w
	r = own


func post(at: Vector3, on: bool) -> void:
	p.box(at, Vector3(0.3, 0.35, 0.3), "marble/dark_marble", 0.0, "b")
	p.pillar(at + Vector3(0, 0.35, 0), 2.6, 0.09, "marble/dark_marble", 8)
	p.box(at + Vector3(0, 2.95, 0), Vector3(0.26, 0.32, 0.26), Lamp._glow(Color(1.0, 0.82, 0.55), 2.2) if on else "marble/dark_marble", 0.0, "", false)
	p.box(at + Vector3(0, 3.27, 0), Vector3(0.4, 0.07, 0.4), "marble/dark_marble", 0.0, "", false)
	_lamp("street", {}, at + Vector3(0, 3.0, 0), 5.0, 0.8, 3.0, on)


## A house of the town, only to be looked at from afar: a box with rows of windows, some of them lit.
func _town_house(at: Vector3, out: Vector2, wide: float, high: float) -> void:
	var o := Vector3(-out.x, 0, -out.y)
	var yaw := atan2(o.x, o.z)
	var side := o.cross(Vector3.UP)
	var wall_s: String = pick(["bricks/red_bricks", "plaster #8d8577", "plaster #6f7d86", "bricks/stone_bricks", "plaster #97806a"])
	p.box(at, Vector3(wide, high, 7.0), wall_s, yaw, "b", false)
	p.box(at + Vector3(0, high, 0), Vector3(wide + 0.4, 0.35, 7.4), "stone_tiles/large_grey_tiles_diff", yaw, "", false)
	for f in int(high / 3.0):
		var n := int(wide / 2.2)
		for i in n:
			var c := at + side * ((i + 0.5) / n - 0.5) * wide + o * 3.5 + Vector3(0, 1.0 + f * 3.0, 0)
			var lit := r.randf() < 0.22
			p.box(c, Vector3(1.15, 1.6, 0.08), "plaster #cfc8b8", yaw, "f", false)
			p.box(c + Vector3(0, 0.1, 0) + o * 0.03, Vector3(0.95, 1.4, 0.06), Lamp._glow(Color(1.0, 0.78, 0.45), 0.9) if lit else "marble/dark_marble", yaw, "f", false)


# ---- asked while playing ----------------------------------------------------------------------------------------------------------------------
## How well one is seen at a place, 0.1 (moonlight) to 1 (under a lamp).
func bright(at: Vector3) -> float:
	var m := room_of(at)
	var best := 0.2 if m < 0 else 0.12
	for l in lamps:
		if l.on and (l.room == m or l.room < 0 or absf(l.position.y - at.y) < 6.0 and _open_to(m, l.room)):
			best = maxf(best, l.at(at) * (1.0 if l.room == m or l.room < 0 else 0.6))
	return minf(1.0, best)


var _opens := {}


func _open_to(a: int, b: int) -> bool:
	if a < 0 or b < 0:
		return false
	var k := Vector2i(mini(a, b), maxi(a, b))
	if not _opens.has(k):
		_opens[k] = plan.links.any(func(l): return (l.a == k.x and l.b == k.y or l.a == k.y and l.b == k.x) and l.how in ["open", "arch", "rail"])
	return _opens[k]


## What the feet stand on: "carpet" swallows steps, "gravel" crunches.
func floor_at(at: Vector3) -> String:
	var q := Vector2(at.x, at.z)
	for c in carpets:
		if absf(c.y - at.y) < 0.6 and c.box.has_point(q):
			return "carpet"
	if room_of(at) < 0:
		for t in path_tiles:
			if t.has_point(q):
				return "gravel"
		return "grass"
	return "floor"
