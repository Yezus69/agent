extends RefCounted
## What rooms are for and what stands in them. Used by place_plan.gd; add a use of your own with Uses.ROOMS["my use"] = [...] before raise().
## A line: [where, words (the first the library knows is taken), height in metres, fewest, most]
## where: "wall" with its back to a wall, "corner", "clutter" small things along the walls, "middle" one group in the middle with the next "around" line around it,
##        "hang" on the wall (the height is then [height above the floor, height of the thing]), "rug" a carpet [surface words, width, length], "pillars" [width], "top" from the ceiling

const CRATES := ["clutter", ["barrel", "crate", "box"], 0.95, 1, 3]
const ROOMS := {
	"entrance": [["pillars", 0.7], ["rug", "red carpet", 2.2, 6.0], ["hang", ["banner"], [2.0, 2.2], 1, 3], ["corner", ["statue", "vase", "pot"], 1.7, 0, 2]],
	"store": [["wall", ["shelves", "shelf large", "shelf"], 1.9, 1, 3], ["wall", ["crates stacked", "crate"], 1.4, 1, 2], ["clutter", ["barrel large", "barrel"], 1.1, 2, 4], ["clutter", ["crate", "box large", "box"], 0.8, 2, 4], ["clutter", ["sack", "keg", "barrel small"], 0.8, 0, 2]],
	"library": [["wall", ["bookcase", "bookshelf", "shelf large books", "shelves"], 2.2, 3, 7], ["middle", ["table medium", "desk", "table"], 0.8, 1, 1], ["around", ["chair"], 0.95, 2, 3], ["rug", "carpet", 3.0, 3.0], ["corner", ["globe", "candle triple", "lamp"], 1.2, 0, 1]],
	"armoury": [["wall", ["weapon rack", "rack", "shelves"], 1.7, 1, 3], ["hang", ["sword shield", "shield"], [1.6, 0.9], 2, 4], ["wall", ["armor", "armour", "trunk large", "chest"], 1.0, 1, 2], ["clutter", ["barrel"], 1.0, 1, 2]],
	"barracks": [["wall", ["bed frame", "bed floor", "bunk bed", "bed"], 0.9, 2, 5], ["wall", ["trunk medium", "trunk", "chest"], 0.6, 1, 3], ["middle", ["table small", "table"], 0.8, 1, 1], ["around", ["stool", "chair"], 0.6, 2, 3], ["hang", ["banner"], [2.0, 2.0], 0, 1]],
	"shrine": [["pillars", 0.6], ["wall", ["altar", "statue", "table medium tablecloth", "table"], 1.2, 1, 1], ["corner", ["candle triple", "candle", "candelabra"], 0.9, 2, 4], ["rug", "red carpet", 1.8, 4.0], ["hang", ["banner"], [2.0, 2.2], 1, 2]],
	"kitchen": [["wall", ["fireplace", "stove", "oven"], 1.4, 1, 1], ["wall", ["table medium", "kitchen counter", "counter"], 0.9, 1, 2], ["wall", ["shelves", "shelf"], 1.9, 1, 2], ["clutter", ["keg", "barrel"], 1.0, 1, 3], ["middle", ["table long", "table"], 0.85, 1, 1], ["around", ["stool", "chair"], 0.6, 2, 4]],
	"study": [["wall", ["desk", "table medium"], 0.8, 1, 1], ["wall", ["bookcase", "bookshelf", "shelves"], 2.0, 1, 3], ["middle", ["armchair", "chair"], 1.0, 1, 1], ["rug", "carpet", 2.6, 2.6], ["corner", ["plant", "lamp", "candle triple"], 1.2, 1, 2]],
	"dining": [["middle", ["table long decorated", "table long", "table"], 0.95, 1, 2], ["around", ["chair"], 1.0, 4, 6], ["rug", "carpet", 4.0, 5.0], ["hang", ["banner"], [2.0, 2.2], 1, 3], ["wall", ["fireplace", "shelves"], 1.6, 1, 1]],
	"throne": [["pillars", 0.9], ["rug", "red carpet", 2.4, 8.0], ["hang", ["banner"], [2.2, 2.4], 2, 5], ["corner", ["statue", "vase", "candle triple"], 1.8, 2, 4]],
	"prison": [["wall", ["bed floor", "bed"], 0.5, 1, 3], ["clutter", ["bones", "skull", "bucket"], 0.4, 1, 3], ["clutter", ["rubble", "barrel"], 0.8, 0, 2]],
	"crypt": [["pillars", 0.7], ["wall", ["coffin", "sarcophagus", "gravestone"], 1.0, 2, 4], ["corner", ["candle triple", "candle"], 0.7, 2, 4], ["clutter", ["skull", "bone", "rubble"], 0.4, 1, 3]],
	"treasury": [["wall", ["chest gold", "chest"], 0.9, 1, 3], ["clutter", ["coin stack large", "coin stack", "coins"], 0.5, 2, 5], ["corner", ["vase", "statue"], 1.3, 1, 2]],
	"laboratory": [["wall", ["shelves", "shelf"], 1.9, 1, 3], ["wall", ["table medium", "table"], 0.9, 1, 2], ["middle", ["cauldron", "table long", "table"], 0.9, 1, 1], ["corner", ["candle triple", "bottle"], 0.8, 1, 2]],
	"passage": [["hang", ["banner thin", "banner"], [2.0, 1.8], 0, 1]],
	"hall": [["pillars", 0.8], ["rug", "red carpet", 2.4, 8.0], ["hang", ["banner"], [2.4, 2.4], 1, 4], ["corner", ["statue", "vase"], 1.8, 0, 3]],
	"gallery": [["hang", ["painting", "picture", "banner"], [1.5, 1.2], 1, 3]],
	"cellar": [["wall", ["keg", "barrel large", "barrel"], 1.4, 2, 5], ["clutter", ["crate", "barrel small", "sack"], 0.7, 2, 4]],
	# a home
	"living": [["wall", ["sofa", "couch"], 0.85, 1, 2], ["wall", ["television", "tv", "media unit"], 1.1, 1, 1], ["wall", ["bookcase", "bookshelf", "cabinet"], 1.9, 1, 2], ["middle", ["coffee table", "table low", "table small"], 0.42, 1, 1], ["rug", "carpet", 2.4, 1.8], ["corner", ["floor lamp", "houseplant", "plant"], 1.5, 1, 2], ["hang", ["picture", "painting"], [1.5, 0.6], 1, 3]],
	"home kitchen": [["wall", ["fridge", "refrigerator"], 1.85, 1, 1], ["wall", ["stove", "oven"], 0.92, 1, 1], ["wall", ["kitchen sink", "sink cabinet", "sink"], 0.95, 1, 1], ["wall", ["kitchen counter", "kitchen cabinet", "counter"], 0.92, 1, 3], ["middle", ["dining table", "table"], 0.76, 1, 1], ["around", ["chair"], 0.92, 2, 4], ["corner", ["trash", "bin", "plant"], 0.6, 0, 1]],
	"bath": [["wall", ["bathtub", "bath tub", "shower"], 0.65, 1, 1], ["wall", ["toilet"], 0.78, 1, 1], ["wall", ["bathroom sink", "washbasin", "sink"], 0.9, 1, 1], ["wall", ["washing machine", "washer"], 0.86, 0, 1], ["hang", ["mirror"], [1.4, 0.8], 1, 1], ["rug", "fluffy fabric", 1.0, 0.7]],
	"bedroom": [["wall", ["bed double", "bed"], 0.95, 1, 1], ["wall", ["nightstand", "bedside", "night stand"], 0.5, 1, 2], ["wall", ["wardrobe", "closet", "dresser"], 1.9, 1, 1], ["wall", ["desk", "drawer"], 0.76, 0, 1], ["corner", ["lamp", "plant"], 1.3, 0, 1], ["hang", ["picture", "painting", "mirror"], [1.5, 0.6], 1, 2], ["rug", "fluffy fabric", 2.0, 1.6]],
	"child's room": [["wall", ["bunk bed", "bed single", "bed"], 0.8, 1, 1], ["wall", ["desk"], 0.74, 1, 1], ["wall", ["shelf", "bookcase"], 1.4, 1, 1], ["clutter", ["toy", "ball", "teddy"], 0.3, 2, 4], ["rug", "fluffy fabric", 1.8, 1.8]],
	"office": [["wall", ["desk"], 0.76, 1, 2], ["middle", ["office chair", "chair"], 1.0, 1, 1], ["wall", ["bookcase", "shelf"], 1.9, 1, 2], ["corner", ["plant", "lamp"], 1.2, 1, 1], ["hang", ["picture", "clock"], [1.6, 0.5], 1, 2]],
	"hallway": [["wall", ["console table", "drawer", "shoe rack", "cabinet"], 0.8, 0, 1], ["hang", ["picture", "mirror"], [1.5, 0.6], 1, 2], ["corner", ["plant", "coat rack"], 1.4, 0, 1]],
	"laundry": [["wall", ["washing machine", "washer"], 0.86, 1, 2], ["wall", ["shelf", "cabinet"], 1.6, 1, 2], ["clutter", ["basket", "bucket", "box"], 0.4, 1, 3]],
	# a station, a factory
	"bridge": [["wall", ["computer large", "computer", "console"], 1.4, 3, 6], ["middle", ["computer", "console", "table"], 1.0, 1, 1], ["around", ["chair"], 1.0, 2, 4]],
	"lab": [["wall", ["computer small", "computer"], 1.2, 1, 3], ["wall", ["vessel tall", "capsule", "pod", "vessel"], 2.2, 1, 4], ["wall", ["shelf tall", "shelf"], 1.9, 1, 2], ["middle", ["table", "vessel"], 0.9, 1, 1]],
	"quarters": [["wall", ["bed", "pod", "capsule"], 0.8, 2, 4], ["wall", ["locker", "shelf tall", "shelf"], 1.9, 1, 3], ["middle", ["table small", "table"], 0.8, 1, 1]],
	"engine room": [["pillars", 0.8], ["wall", ["vessel", "generator", "tank"], 2.2, 2, 4], ["wall", ["pipes", "vent"], 1.6, 1, 3], ["clutter", ["barrel", "crate"], 1.0, 1, 3]],
	"cargo": [["wall", ["crate long", "container full", "crate"], 1.2, 2, 5], ["clutter", ["crate", "barrel", "box"], 0.9, 3, 6]],
	"medbay": [["wall", ["bed"], 0.9, 2, 3], ["wall", ["computer", "shelf"], 1.4, 1, 2], ["wall", ["capsule", "vessel tall"], 2.1, 1, 2]],
	"machine hall": [["pillars", 0.6], ["wall", ["generator", "machine", "boiler", "vessel"], 2.0, 2, 5], ["clutter", ["barrel", "crate", "pallet"], 1.0, 2, 6], ["wall", ["shelf", "locker"], 1.9, 1, 2]],
	"workshop": [["wall", ["workbench", "anvil", "table"], 0.95, 1, 3], ["wall", ["shelf", "tool"], 1.8, 1, 2], ["clutter", ["barrel", "crate", "bucket"], 0.8, 1, 4]],
	"inn": [["wall", ["counter", "bar", "table long"], 1.05, 1, 1], ["wall", ["keg", "barrel"], 1.3, 1, 3], ["middle", ["table medium", "table round", "table"], 0.8, 1, 2], ["around", ["stool", "chair"], 0.7, 3, 5], ["wall", ["fireplace"], 1.8, 1, 1]],
	"shop": [["wall", ["shelves", "shelf"], 1.9, 2, 4], ["middle", ["counter", "table long", "table"], 1.0, 1, 1], CRATES],
}


## The straight wall pieces a room has, as [start, direction along, direction into the room, length] on its floor.
static func sides(plan, m: Dictionary) -> Array:
	var out := []
	var f: int = m.floor
	var y: float = f * plan.high
	for d in plan.NEAR:
		var along := Vector2i(absi(d.y), absi(d.x))
		var line: Array = m.cells.filter(func(c): return _walled(plan, m, f, c, d))
		line.sort_custom(func(a, b): return (a.x * absi(d.x) + a.y * absi(d.y)) * 1000 + a.x + a.y < (b.x * absi(d.x) + b.y * absi(d.y)) * 1000 + b.x + b.y)
		var i := 0
		while i < line.size():
			var k := i + 1
			while k < line.size() and line[k] == line[k - 1] + along:
				k += 1
			var c: Vector2i = line[i]
			var o := Vector3(d.x, 0, d.y)
			var a := Vector3(along.x, 0, along.y)
			var from: Vector3 = plan.at(c, f) + o * (plan.cell - plan.thick) / 2 - a * plan.cell / 2
			from.y = y
			out.append([from, a, -o, (k - i) * plan.cell])
			i = k
	return out


static func _walled(plan, m: Dictionary, f: int, c: Vector2i, d: Vector2i) -> bool:
	var n: int = plan.room_at(f, c + d)
	if n == m.id:
		return false
	for i in m.links:
		var l: Dictionary = plan.links[i]
		if l.how in ["open", "rail"] and l.floor == f and (l.a == n or l.b == n):
			return false
	return true


static func furnish(plan, m: Dictionary) -> void:
	var p = plan.p
	var r: RandomNumberGenerator = plan.r
	var look: Dictionary = plan.look
	var walls := sides(plan, m)
	var got := []  # taken floor, as Rect2 (x, z)
	m.taken = got
	var y: float = m.floor * plan.high
	var up: float = plan.high * m.levels - plan.slab
	var room: Rect2 = plan.inside(m)
	var hub: Vector3 = m.hub
	if look.get("beams") != null and seen_from_below(m):
		var long := room.size.x > room.size.y
		var n := maxi(1, int((room.size.x if long else room.size.y) / 2.4))
		for i in n:
			var t := (i + 0.5) / n
			var a := Vector3(room.position.x + room.size.x * t, y + up - 0.14, room.position.y) if long else Vector3(room.position.x, y + up - 0.14, room.position.y + room.size.y * t)
			var b := Vector3(a.x, a.y, room.end.y) if long else Vector3(room.end.x, a.y, a.z)
			p.beam(a, b, 0.24, 0.28, look.beams)
	var lines: Array = ROOMS.get(m.use, ROOMS.get(look.get("spare", "store"), []))
	if not look.get("furnish", true):
		lines = lines.filter(func(l): return l[0] == "pillars")
	var table := Rect2()
	var roomy := clampf(sqrt(room.size.x * room.size.y / 22.0), 0.8, 2.6)  # big rooms get more
	for l in lines:
		match l[0]:
			"pillars":
				if room.size.x > 7.5 and room.size.y > 7.5:
					var nx := maxi(2, int(room.size.x / 5.0))
					var nz := maxi(2, int(room.size.y / 5.0))
					for i in nx:
						for k in nz:
							if i > 0 and i < nx - 1 and k > 0 and k < nz - 1:
								continue
							var at := Vector3(room.position.x + room.size.x * (i + 0.5) / nx, y, room.position.y + room.size.y * (k + 0.5) / nz)
							var box := Rect2(at.x - l[1] * 0.7, at.z - l[1] * 0.7, l[1] * 1.4, l[1] * 1.4)
							if clear(m, box, 0.45):
								got.append(box)
								var over: Vector2i = Vector2i(floori(at.x / plan.cell), floori(at.z / plan.cell))
								var under: bool = m.levels > 1 and plan.room_at(m.floor + 1, over) != m.id  # a gallery above
								p.pillar(at, plan.high - plan.slab if under else up, l[1], look.get("pillar", look.trim), look.get("round", 10))
			"rug":
				var size := Vector2(minf(l[2], room.size.x * 0.6), minf(l[3], room.size.y * 0.75))
				if l[2] < l[3] and room.size.x > room.size.y:
					size = Vector2(minf(l[3], room.size.x * 0.75), minf(l[2], room.size.y * 0.6))
				var tones: Array = look.get("rugs", [Color(0.5, 0.1, 0.09), Color(0.1, 0.2, 0.42), Color(0.12, 0.32, 0.2), Color(0.42, 0.28, 0.12), Color(0.35, 0.14, 0.36)])
				p.rug(Vector3(hub.x, y, hub.z), size, Color(0.55, 0.09, 0.08) if "red" in l[1] else tones[r.randi() % tones.size()])
			"middle":
				for i in roundi(r.randi_range(l[3], l[4]) * (roomy if roomy > 1.6 else 1.0)):
					var e: Dictionary = p.find(l[1])
					if e.is_empty():
						continue
					var s: Vector3 = p.size_of(e, l[2])
					for tries in 16:
						var turn := r.randi() % 2
						var w := s.x if turn == 0 else s.z
						var d := s.z if turn == 0 else s.x
						var free := (room.size - Vector2(w, d)) / 2 - Vector2(1.3, 1.3)
						if free.x < 0 or free.y < 0:
							break
						var c := room.get_center() + Vector2(r.randf_range(-free.x, free.x), r.randf_range(-free.y, free.y))
						var box := Rect2(c - Vector2(w, d) / 2, Vector2(w, d))
						if clear(m, box, 0.5):
							got.append(box)
							table = box
							p.prop(e, Vector3(c.x, y, c.y), turn * PI / 2, l[2])
							p.mark("table", Vector3(c.x, y + l[2], c.y), 0.0, m.name)
							break
			"around":
				if table.size == Vector2.ZERO:
					continue
				var e: Dictionary = p.find(l[1])
				if e.is_empty():
					continue
				var s: Vector3 = p.size_of(e, l[2])
				var n := r.randi_range(l[3], l[4])
				for i in n:
					var a := i % 4
					var share := 0.5 if n <= 4 else 0.28 + 0.44 * (i / 4)
					var d: Vector2 = [Vector2(1, 0), Vector2(-1, 0), Vector2(0, 1), Vector2(0, -1)][a] if table.size.y >= table.size.x else [Vector2(0, 1), Vector2(0, -1), Vector2(1, 0), Vector2(-1, 0)][a]
					var c := table.get_center() + d * (table.size / 2 + Vector2.ONE * s.z * 0.3) + Vector2(absf(d.y), absf(d.x)) * table.size * (share - 0.5)
					var box := Rect2(c - Vector2.ONE * s.x / 2, Vector2.ONE * s.x)
					if clear(m, box, 0.4, false):
						got.append(box)
						p.prop(e, Vector3(c.x, y, c.y), atan2(d.x, d.y) + r.randf_range(-0.25, 0.25), l[2])
			"hang":
				for i in roundi(r.randi_range(l[3], l[4]) * roomy):
					var e: Dictionary = p.find(l[1])
					if e.is_empty():
						break
					var s: Vector3 = p.size_of(e, l[2][1])
					for tries in 8:
						var w: Array = walls[r.randi() % walls.size()] if walls else []
						if w.is_empty() or w[3] < s.x + 0.6:
							continue
						var t := r.randf_range(s.x / 2 + 0.4, w[3] - s.x / 2 - 0.4)
						var at: Vector3 = w[0] + w[1] * t
						if _hung(m, at, s.x / 2 + 0.35, plan):
							m.get_or_add("hung", []).append([at, s.x / 2])
							p.prop(e, at + w[2] * (s.z / 2 + 0.02) + Vector3(0, l[2][0], 0), atan2(-w[2].x, -w[2].z), l[2][1], "none")
							break
			"wall", "corner", "clutter":
				for i in roundi(r.randi_range(l[3], l[4]) * (roomy if l[4] > 1 and l[0] != "corner" else 1.0)):
					var e: Dictionary = p.find(l[1])
					if e.is_empty():
						break
					_against(plan, m, walls, e, l[2], l[0], y)
	# light
	var tone: Color = look.get("tone", Color(1.0, 0.72, 0.42))
	match look.get("light", "torch"):
		"torch":
			var n := 0
			for w in walls:
				var k := maxi(1, int(w[3] / 6.0))
				for i in k:
					var at: Vector3 = w[0] + w[1] * (w[3] * (i + 0.5) / k)
					if _hung(m, at, 0.45, plan):
						m.get_or_add("hung", []).append([at, 0.2])
						p.torch(at + Vector3(0, 2.1, 0), w[2], tone, n < 3)
						n += 1
			if n == 0:
				p.lamp(hub + Vector3(0, minf(up - 0.6, 3.0), 0), tone, 2.0, 11.0)
		"lamp":
			var nx := maxi(1, roundi(room.size.x / 6.0))
			var nz := maxi(1, roundi(room.size.y / 6.0))
			for i in nx:
				for k in nz:
					p.ceiling_lamp(Vector3(room.position.x + room.size.x * (i + 0.5) / nx, y + up, room.position.y + room.size.y * (k + 0.5) / nz), tone)
	# named places
	p.mark("room", hub, 0.0, m.name)
	for i in 14:
		var c := Vector2(r.randf_range(room.position.x + 1, room.end.x - 1), r.randf_range(room.position.y + 1, room.end.y - 1))
		if clear(m, Rect2(c - Vector2(0.6, 0.6), Vector2(1.2, 1.2)), 0.0, false) and in_room(plan, m, c):
			m.get_or_add("free", []).append(Vector3(c.x, y, c.y))
	for w in walls:  # a good place for a chest: at a wall, far from the doors
		for i in 3:
			var at: Vector3 = w[0] + w[1] * (w[3] * (i + 1.0) / 4.0) + w[2] * 0.75
			var box := Rect2(at.x - 0.75, at.z - 0.75, 1.5, 1.5)
			if clear(m, box, 0.3) and m.doors.all(func(d): return d.at.distance_to(at) > 2.0):
				var worth: float = m.doors.reduce(func(b, d): return minf(b, d.at.distance_to(at)), 99.0)
				if worth > m.get("nook_worth", 0.0):
					m.nook_worth = worth
					m.nook = {"at": at, "yaw": atan2(-w[2].x, -w[2].z)}
	if m.has("nook"):
		p.mark("nook", m.nook.at, m.nook.yaw, m.name)
	else:  # a passage: nothing should stand here
		m.nook = {"at": m.free[0] if m.has("free") else hub, "yaw": 0.0}


static func seen_from_below(_m: Dictionary) -> bool:
	return true


static func in_room(plan, m: Dictionary, c: Vector2) -> bool:
	return plan.room_at(m.floor, Vector2i((c / plan.cell).floor())) == m.id


## Is this stretch of wall free of doors, windows and other hanging things?
static func _hung(m: Dictionary, at: Vector3, half: float, _plan) -> bool:
	for d in m.doors:
		if absf(d.at.y - at.y) < 1.0 and Vector2(d.at.x - at.x, d.at.z - at.z).length() < half + 1.35:
			return false
	for w in m.get("windows", []):
		if absf(w.y - at.y) < 1.0 and Vector2(w.x - at.x, w.z - at.z).length() < half + 0.95:
			return false
	for h in m.get("hung", []):
		if h[0].distance_to(at) < half + h[1] + 0.2:
			return false
	return true


## May something stand on this piece of floor? Nothing else there, and the ways through the room stay open by `room` metres on each side.
static func clear(m: Dictionary, box: Rect2, room: float, others := true) -> bool:
	for g in m.taken:
		if g.grow(0.04 if others else -0.02).intersects(box):
			return false
	var b := box.grow(room)
	for l in m.lanes:
		var n := maxi(1, ceili(l[0].distance_to(l[1]) / 0.3))
		for i in n + 1:
			if b.has_point(l[0].lerp(l[1], float(i) / n)):
				return false
	return true


static func _against(plan, m: Dictionary, walls: Array, e: Dictionary, tall: float, how: String, y: float) -> void:
	var p = plan.p
	var r: RandomNumberGenerator = plan.r
	var s: Vector3 = p.size_of(e, tall)
	for tries in 14:
		if walls.is_empty():
			return
		var w: Array = walls[r.randi() % walls.size()]
		var half := s.x / 2 + 0.05
		if w[3] < 2 * half + 0.1:
			continue
		var t := r.randf_range(half + 0.2, w[3] - half - 0.2)
		if how == "corner":
			t = half + 0.25 if r.randf() < 0.5 else w[3] - half - 0.25
		var at: Vector3 = w[0] + w[1] * t + w[2] * (s.z / 2 + 0.06)
		var along: Vector2 = Vector2(absf(w[1].x), absf(w[1].z)) * s.x + Vector2(absf(w[2].x), absf(w[2].z)) * s.z
		var yaw := atan2(-w[2].x, -w[2].z)
		if how == "clutter":
			var big := maxf(s.x, s.z)
			at = w[0] + w[1] * t + w[2] * (big / 2 + 0.1 + r.randf() * 0.25)
			along = Vector2(big, big)
			yaw = r.randf() * TAU
		var box := Rect2(Vector2(at.x, at.z) - along / 2, along)
		if not clear(m, box, 0.5):
			continue
		if tall > 1.0 and m.get("windows", []).any(func(o): return Vector2(o.x - at.x, o.z - at.z).length() < half + 0.8):
			continue
		m.taken.append(box)
		if how == "wall":
			m.get_or_add("hung", []).append([w[0] + w[1] * t, half])
		p.prop(e, Vector3(at.x, y, at.z), yaw, tall)
		return
