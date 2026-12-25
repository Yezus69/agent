extends RefCounted
## WHOLE PLACES in one call: place.make("castle", {...}). Each is laid out by chance, stands on its own ground and has its roads.
##
##     var got = place.make("village", {"houses": 7, "land": "autumn"})         # {"start": where to begin, "goal": the far end, "plan" or "halls": rooms, "land"}
##
## Every option may be left out; "look": {"wall": "sandstone wall", ...} changes surfaces of any of them, "land" is a name from place_land.gd (LOOKS).
##   dungeon   rooms passages stairs, one lock and its key. everything Plan.wander takes: rooms 10, floors 2, locks 1, loops 0.4, uses [...], first, last
##   castle    gate, courtyard, walls to walk on, four towers with spiral stairs, a keep with halls. size 46, storeys 2, floors, land
##   home      two floors with kitchen, bath, bedrooms, a garden and trees. floors [["living", "home kitchen", "bath"], ["bedroom", ...]], cellar, wide, deep, land, alone
##   village   houses one can enter around a square with a well and stalls. houses 6, land, kind (shape of the land), uses
##   street    rows of house fronts, cars, lamps, outside stairs up to the roofs and a way over them. houses 5 (a side), storeys 4, look {"road"}
##   harbour   quay, piers, ships, a crane, two warehouses, a lighthouse to climb. piers 3, land
##   factory   a high machine hall under a gallery, workshop, stores, offices, a yard. land, look
##   station   metal halls and passages of a ship or base. as dungeon, uses lab quarters cargo medbay "engine room", last "bridge"
##   ruins     raised courts with broken columns, walls and altars, joined by paths. courts 4, kind, land, stone, floor
##   cave      halls and tunnels in rock, some open to the sky, pools beside the ways. rooms 9, wide 90, loops 0.5, lake "water" "lava" or "", land, tone
##   sky       islands and platforms with gaps to jump, rest islands every few jumps. jumps 18, leap 3.6 (metres the hero clears), rise 1.1 (metres it jumps up), climb 0.35, land
##   tower     round, stairs inside from floor to floor; it stands at place.frame on ground of yours. radius 4.2, storeys 4, high 4.5, gates {storey: yaw}
## Marks beside "room", "nook", "table", "key": cave "pool"; sky "platform" "rest" "gap"; street "shop" "roof"; harbour "pier end" "crane"; ruins "altar".

var p
var r: RandomNumberGenerator


func _init(place) -> void:
	p = place
	r = p.r


const STONE := {"wall": "mossy stone wall", "floor": "stone tiles", "ceil": "rough stone wall", "trim": "castle wall", "stairs": "stone tiles", "rail": "old wood planks", "beams": "old wood planks", "skirt": 0.3, "light": "torch"}
const HOME := {"wall": "plaster #e6dcc8", "floor": "wood floor", "ceil": "plaster #f2efe8", "trim": "painted wood planks", "outside": "red brick wall", "stairs": "wood floor", "rail": "wood", "skirt": 0.12, "arches": false, "light": "lamp", "windows": 0.4, "tone": Color(1.0, 0.9, 0.75),
	"uses": {"bath": {"wall": "tiles #9fcbd6", "floor": "tiles #eef2f0"}, "home kitchen": {"floor": "tiles", "wall": "plaster #dfe6da"}, "laundry": {"wall": "tiles #dfe3d8", "floor": "tiles"}, "hallway": {"wall": "plaster #e9d9c0"}}}
const STATION := {"wall": "metal", "floor": "metal grate", "ceil": "corrugated metal", "trim": "metal", "stairs": "metal grate", "rail": "metal", "skirt": 0.25, "arches": false, "light": "lamp", "tone": Color(0.75, 0.9, 1.0)}


func _pick(a: Array):
	return a[r.randi() % a.size()]


## o changes any part of a look: {"look": {"wall": "sandstone wall"}}
func _look(base: Dictionary, o: Dictionary) -> Dictionary:
	var l := base.duplicate(true)
	l.merge(o.get("look", {}), true)
	return l


# ---- under the ground, in space --------------------------------------------------------------------------------------
## Rooms, passages, stairs, a locked door and its key. o: as Plan.wander, and "look"
func dungeon(o := {}) -> Dictionary:
	var plan = p.Plan.new(p, {"high": o.get("high", 4.5)})
	plan.wander(o)
	var l := _look(STONE, o)
	if not o.has("look"):
		l.wall = _pick(["mossy stone wall", "rough stone wall", "castle wall", "red brick wall", "sandstone blocks wall"])
		l.floor = _pick(["stone tiles", "cobblestones", "stone paving"])
		l.trim = _pick(["castle wall", "stone wall blocks"])
	plan.raise(l)
	return {"plan": plan, "start": plan.rooms[plan.first].hub, "goal": plan.rooms[plan.last].hub}


## Bright halls and passages of metal, a view into the dark through long windows.
func station(o := {}) -> Dictionary:
	var c := {"rooms": 10, "floors": 2, "uses": ["lab", "quarters", "cargo", "medbay", "engine room"], "first": "cargo", "last": "bridge", "passages": 0.7, "halls": 0.0}
	c.merge(o, true)
	var plan = p.Plan.new(p, {"high": 4.2, "thick": 0.5})
	plan.wander(c)
	var l := _look(STATION, {})
	var tone: Array = _pick([["#c3cbd1", "#4a5560", "#d9772b"], ["#5a6878", "#2f3944", "#35b8c8"], ["#d6d2c4", "#5f666c", "#b8392e"], ["#8f9c8e", "#3b443f", "#e0b030"]])
	l.merge({"wall": "metal " + tone[0], "floor": "metal grate " + tone[1], "ceil": "corrugated metal " + tone[1], "trim": "metal " + tone[2], "rail": "metal " + tone[2], "stairs": "metal grate " + tone[1], "pillar": "metal " + tone[1], "glass": _stars()}, true)
	l.merge(o.get("look", {}), true)
	l.merge({"windows": 0.35, "window": Vector2(2.0, 1.3), "sill": 1.2, "spare": "lab"}, false)
	plan.raise(l)
	# strips of light along the foot of every passage
	for m in plan.rooms:
		if m.use != "stairs":
			for w in p.Plan.Uses.sides(plan, m):
				if m.doors.all(func(d): return (d.at - w[0]).dot(w[2]) > 1.4 or (d.at - w[0]).dot(w[1]) < 0 or (d.at - w[0]).dot(w[1]) > w[3]):
					var a: Vector3 = w[0] + w[2] * 0.06 + Vector3(0, 0.3, 0)
					p.beam(a, a + w[1] * w[3], 0.05, 0.05, p.glow(l.tone, 2.0))
	return {"plan": plan, "start": plan.rooms[plan.first].hub, "goal": plan.rooms[plan.last].hub}


## The night sky behind the windows of a station.
func _stars() -> Material:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_color = Color(0.01, 0.012, 0.03)
	if p.seen:
		var im := Image.create_empty(256, 256, true, Image.FORMAT_RGB8)
		im.fill(Color(0.012, 0.014, 0.04))
		for i in 260:
			var c := Color.from_hsv(p.q.randf(), 0.25, p.q.randf_range(0.3, 1.0))
			im.set_pixel(p.q.randi() % 256, p.q.randi() % 256, c)
		im.generate_mipmaps()
		m.albedo_texture = ImageTexture.create_from_image(im)
		m.albedo_color = Color.WHITE
		m.uv1_scale = Vector3.ONE * 0.4
	return m


# ---- houses ----------------------------------------------------------------------------------------------------------
## A home of one's own with its garden. o: as Plan.house, "alone": false when it stands on land you made yourself (put p.frame there first)
func home(o := {}) -> Dictionary:
	var plan = p.Plan.new(p, {"high": 3.1, "thick": 0.24, "title": o.get("title", "")})
	var c := {"wide": r.randi_range(12, 15), "deep": r.randi_range(10, 11)}
	c.merge(o, true)
	plan.house(c)
	var l := _look(HOME, o)
	if not o.has("look"):
		l.outside = _pick(["red brick wall", "plaster #efe6d2", "planks *#c8d4d8", "patterned brick wall", "plaster #d9a878"])
		l.wall = _pick(["plaster #e6dcc8", "plaster #cfdbe0", "plaster #dfe3cc", "plaster #ecd2bc"])
		for u in {"living": ["#c9d3c0", "#e3c9a4", "#b9c9d6"], "bedroom": ["#c3cfe0", "#e2c8cc", "#d6d8c0"], "child's room": ["#f0d79a", "#b7dbd2", "#e9bfb0"], "office": ["#c2ccb8", "#cdbfa8"]}.keys():
			l.uses[u] = {"wall": "plaster " + _pick({"living": ["#c9d3c0", "#e3c9a4", "#b9c9d6"], "bedroom": ["#c3cfe0", "#e2c8cc", "#d6d8c0"], "child's room": ["#f0d79a", "#b7dbd2", "#e9bfb0"], "office": ["#c2ccb8", "#cdbfa8"]}[u])}
	var was: Transform3D = p.frame
	var down: float = plan.ground * plan.high
	var land = null
	if o.get("alone", true):
		land = p.Land.new(p, {"wide": 90.0, "deep": 90.0, "kind": "meadow", "high": 5.0})
		land.level(0, 0, 13.0, 0.0, 10.0)
		land.path([Vector2(-c.wide / 2.0 - 1.22, 0), Vector2(-16, 2), Vector2(-30, 14), Vector2(-41, 16)], o.get("title", "") + "outside hallway", "road", 2.2)
		land.claim(0, 0, 9.5)
		if plan.ground > 0:  # the ground is open where the cellar is; a paved edge around the house covers the gap
			land.holes.append(Rect2(-c.wide / 2.0 + 0.3, -c.deep / 2.0 + 0.3, c.wide - 0.6, c.deep - 0.6))
			for e in [-1.0, 1.0]:
				p.box(Vector3(e * (c.wide / 2.0 + 1.1), -0.4, 0), Vector3(2.2, 0.41, c.deep + 4.4), "stone paving")
				p.box(Vector3(0, -0.4, e * (c.deep / 2.0 + 1.1)), Vector3(c.wide, 0.41, 2.2), "stone paving")
		land.raise(o.get("land", "green"))
	p.frame = was * Transform3D(Basis(), Vector3(-c.wide / 2.0, 0.12 - down, -c.deep / 2.0))
	plan.raise(l)
	var box := Rect2(0, 0, c.wide, c.deep)
	p.roof(box, plan.grid.size() * plan.high, _pick(["gable", "gable", "hip"]), l.get("tiles", "roof tiles"), l.outside)
	if plan.ground == 0:
		p.box(Vector3(c.wide / 2.0, down - 0.5, c.deep / 2.0), Vector3(c.wide + 0.5, 0.42, c.deep + 0.5), "stone wall")
	p.doorstep(Vector3(-0.1, down, c.deep / 2.0), Vector3(-1, 0, 0), 2.4, 0.14)
	p.frame = was
	if land:
		land.scatter(["tree"], 260, {"tall": Vector2(5, 9), "woods": 0.4})
		land.scatter(["bush", "flower"], 300, {"tall": Vector2(0.4, 1.0), "solid": "none", "apart": 0.0, "woods": 0.3})
		land.grass(14000)
	return {"plan": plan, "land": land, "start": p.spots[o.get("title", "") + "outside hallway"].at, "goal": plan.rooms[plan.last].hub}


# ---- towers ----------------------------------------------------------------------------------------------------------
## A round tower: stairs along the inside of its wall, a floor sector at every storey, battlements on top.
## o: {"radius": 4.2, "storeys": 4, "high": 4.5 metres each, "gates": {storey: yaw} doorways to the open, "title", "look"}
func tower(at := Vector3.ZERO, o := {}) -> Dictionary:
	var l := _look(STONE, o)
	var rad: float = o.get("radius", 4.2)
	var n: int = o.get("storeys", 4)
	var h: float = o.get("high", 4.5)
	var t := 0.6
	var name_: String = o.get("title", "tower ")
	var gates: Dictionary = o.get("gates", {0: 0.0})
	var sides := 12
	var was: Transform3D = p.frame
	p.frame = p.frame * Transform3D(Basis(), at)
	var a0: float = gates.get(0, 0.0)
	var from := a0 + TAU / 6
	var to := a0 + TAU * 5 / 6
	for k in n + 1:
		for i in sides:  # the wall, a ring of straight pieces per storey
			var a := a0 + TAU * (i - 0.5) / sides
			var b := a0 + TAU * (i + 0.5) / sides
			var holes := []
			var mid := (rad + t / 2) * cos(PI / sides)
			var long := 2 * (rad + t / 2) * sin(PI / sides)
			var over := t / 2 * tan(PI / sides) + 0.004  # so that the outer corners close
			for g in gates:
				if g == k and absf(wrapf(gates[g] - (a + b) / 2, -PI, PI)) < PI / sides:
					holes.append({"at": long / 2 + over, "wide": 1.5, "high": 2.5, "arch": true})
			if holes.is_empty() and k > 0 and k < n and (i + k) % 3 == 0:
				holes.append({"at": long / 2 + over, "wide": 0.5, "high": 1.4, "sill": 1.5, "arch": true})
			var va := Vector3(sin(a), 0, cos(a)) * (rad + t / 2) + Vector3(0, k * h, 0)
			var vb := Vector3(sin(b), 0, cos(b)) * (rad + t / 2) + Vector3(0, k * h, 0)
			if k < n:
				var d := (vb - va).normalized() * over
				p.wall(va - d, vb + d, h, t, {"right": l.get("outside", l.wall), "left": l.wall, "trim": l.trim, "ends": false}, holes)
			else:
				p.battlement(va, vb, l.get("outside", l.wall))
		if k < n:
			p.turned(Vector3(0, k * h, 0), [[rad + t + 0.02, -0.12], [rad + t + 0.14, 0.0], [rad + t + 0.02, 0.12]], l.trim, 24, false, false)
	var core := rad * 0.3
	p.turned(Vector3.ZERO, [[core + 0.08, 0.0], [core, 0.4], [core, n * h + 1.0]], l.trim, 12)
	p.slice(Vector3.ZERO, 0.0, rad + 0.1, 0, TAU, l.floor)
	for k in range(1, n):
		p.slice(Vector3(0, k * h, 0), core - 0.1, rad + 0.1, a0 - TAU / 6, a0 + TAU / 6, l.floor)
	var hatch := to - 2.6 / h * (to - from)  # the top floor is open above the last steps
	p.slice(Vector3(0, n * h, 0), core - 0.1, rad + 0.1, to - TAU, hatch, l.floor)
	var e0 := Vector3(sin(hatch), 0, cos(hatch))
	p.railing([e0 * core + Vector3(0, n * h, 0), e0 * (rad - 0.1) + Vector3(0, n * h, 0)], l.rail)
	var last := ""
	for k in n:
		p.spiral(Vector3(0, k * h, 0), h, core - 0.05, rad + 0.05, l.stairs, from, (to - from) / TAU, {"side": l.trim})
		var foot: String = p.spot("%s%d" % [name_, k], Vector3(sin(a0), 0, cos(a0)) * rad * 0.68 + Vector3(0, k * h, 0), 1.0)
		if last:
			p.road(last, foot)
		last = foot
		for i in 7:
			var a := lerpf(from - 0.12, to + 0.12, i / 6.0)
			var s: String = p.spot("%s%d step %d" % [name_, k, i], Vector3(sin(a), 0, cos(a)) * rad * 0.68 + Vector3(0, k * h + h * clampf((i / 6.0 - 0.03) / 0.94, 0, 1), 0), 0.9)
			p.road(last, s)
			last = s
		if l.get("light", "torch") == "torch":
			var a := a0 + 0.55
			p.torch(Vector3(sin(a), 0, cos(a)) * (rad - 0.12) + Vector3(0, k * h + 2.1, 0), -Vector3(sin(a), 0, cos(a)), Color(1, 0.7, 0.4))
	var up: String = p.spot(name_ + "top", Vector3(sin(a0), 0, cos(a0)) * rad * 0.6 + Vector3(0, n * h, 0), 1.2)
	p.road(last, up)
	p.mark("top", Vector3(sin(a0 + 0.6), 0, cos(a0 + 0.6)) * rad * 0.5 + Vector3(0, n * h, 0), a0, name_ + "top")
	var out := {}
	for g in gates:
		var v := Vector3(sin(gates[g]), 0, cos(gates[g]))
		var s: String = p.spot("%sgate %d" % [name_, g], v * (rad + t + 1.0) + Vector3(0, g * h, 0), 1.0)
		p.road("%s%d" % [name_, g], s, "door")
		out[g] = s
	p.frame = was
	return {"top": p.spots[up].at, "top spot": up, "gates": out, "start": p.spots[name_ + "0"].at, "goal": p.spots[up].at}


# ---- a castle ----------------------------------------------------------------------------------------------------------
## Walls one can walk on, corner towers, a gate, a courtyard and a keep with halls. o: {"size": 46 metres, "storeys": 2 of the towers, "floors": lists of rooms of the keep, "look", "land": name}
func castle(o := {}) -> Dictionary:
	var l := _look(STONE, o)
	if not o.has("look"):
		l.wall = _pick(["castle wall", "rough stone wall", "sandstone blocks wall", "mossy stone wall"])
	l.outside = l.get("outside", l.wall)
	var half: float = o.get("size", 46.0) / 2
	var land = p.Land.new(p, {"wide": 190.0, "deep": 190.0, "kind": o.get("kind", "hills"), "high": 9.0, "step": 2.0})
	land.level(0, 0, half * 1.45, 0.0, 26.0)
	land.claim(0, 0, half * 1.5)
	var way := [Vector2(0, half + 1), Vector2(r.randf_range(-6, 6), half + 16), Vector2(r.randf_range(-30, 30), half + 38), Vector2(r.randf_range(-40, 40), 90)]
	land.path(way, "before the gate", "far road", 4.5)
	land.raise(o.get("land", _pick(["green", "autumn"])))
	var up := 0.0
	var wallh := 5.4
	var sh := wallh / 2 * 2
	var t := 2.6  # thick enough to walk on
	# the ground of the courtyard
	p.box(Vector3(0, -0.45, 0), Vector3(half * 2 - 1, 0.5, half * 2 - 1), l.get("yard", "cobblestones"))
	# corner towers, each with a door to the yard side and to the top of the walls on both sides
	var gate_side := {}
	var towers := []
	for i in 4:
		var c := Vector3([-1, 1, 1, -1][i] * half, 0.05, [-1, -1, 1, 1][i] * half)
		var yaw: float = atan2(-c.x, -c.z)
		var one := tower(c, {"radius": 3.6, "storeys": o.get("storeys", 2), "high": wallh, "title": "tower %d " % (i + 1), "gates": {0: yaw}, "look": l, "doors up": true})
		towers.append(one)
	# walls between them: a passage on top, reached by stairs from the yard
	var line := []
	for i in 4:
		var a := Vector3([-1, 1, 1, -1][i] * half, 0, [-1, -1, 1, 1][i] * half)
		var b := Vector3([1, 1, -1, -1][i] * half, 0, [-1, 1, 1, -1][i] * half)
		var d := (b - a).normalized()
		var out := -d.cross(Vector3.UP)
		if out.dot(a + b) < 0:
			out = -out
		var holes := []
		var long := a.distance_to(b) - 2 * 3.6
		var from := a + d * 3.6
		if i == 2:
			holes.append({"at": long / 2, "wide": 4.0, "high": 4.2, "arch": true, "frame": 0.4})
		p.wall(from, from + d * long, wallh, t, {"right": l.outside, "left": l.outside, "trim": l.trim, "ends": false, "skirt": 0.5}, holes)
		var top := Vector3(0, wallh, 0)
		p.box((from + from + d * long) / 2 + top - Vector3(0, 0.02, 0), Vector3(long, 0.08, t) if absf(d.x) > 0.5 else Vector3(t, 0.08, long), l.floor)
		p.battlement(from + top + out * (t / 2 - 0.2), from + d * long + top + out * (t / 2 - 0.2), l.outside)
		# stairs up along the inner side
		var foot: Vector3 = from + d * 3.0 - out * (t / 2 + 0.95)
		var head := foot + d * 10.0 + top + Vector3(0, 0.06, 0)
		p.stairs(foot, head, 1.8, l.stairs, {"side": l.outside, "rail": "right" if i % 2 == 9 else "", "rails": l.rail})
		p.box(head + d * 1.1 - Vector3(0, wallh + 0.06, 0), Vector3(2.2, wallh + 0.06, 1.8) if absf(d.x) > 0.5 else Vector3(1.8, wallh + 0.06, 2.2), l.outside)
		p.railing([foot + d * 10.0 - out * 0.85 + top, foot + d * 12.2 - out * 0.85 + top, foot + d * 12.2 + top + out * 0.95], l.rail)
		p.railing([foot - out * 0.85, head - out * 0.85], l.rail)
		var inner := [from + top - out * (t / 2 - 0.1), foot + top + d * 9.9 + out * 0.85, foot + top + d * 12.3 + out * 0.85, from + d * long + top - out * (t / 2 - 0.1)]
		p.railing([inner[0], inner[1]], l.rail)
		p.railing([inner[2], inner[3]], l.rail)
		var n := "wall %d" % (i + 1)
		var s0: String = p.spot(n + " stairs foot", foot - d * 0.9, 1.0)
		var s1: String = p.spot(n + " stairs head", head + d * 1.1, 1.0)
		var s2: String = p.spot(n + " top", head + d * 1.1 + out * (0.95 + t / 2), 1.0)
		p.road(s0, s1)
		p.road(s1, s2)
		var s3: String = p.spot(n + " middle", from + d * long * 0.62 + top, 1.2)
		var s4: String = p.spot(n + " end", from + d * (long - 1.2) + top, 1.2)
		var s5: String = p.spot(n + " start", from + d * 1.2 + top, 1.2)
		p.road(s2, s3)
		p.road(s3, s4)
		p.road(s2, s5)
		p.mark("lookout", from + d * long * 0.62 + top, atan2(out.x, out.z) + PI, n)
		line.append({"foot": s0, "a": from, "d": d, "out": out, "long": long})
	# the gatehouse: two towers in front of the wall, so that the way on top stays free
	var gz := half + t / 2 + 1.5
	for e in [-1.0, 1.0]:
		var gh := wallh + 2.6
		p.box(Vector3(e * 3.9, 0, gz), Vector3(3.2, gh, 3.0), l.outside, 0.0, "b")
		p.box(Vector3(e * 3.9, gh, gz), Vector3(3.6, 0.3, 3.4), l.trim, 0.0)
		for q in [[Vector3(-1.6, 0, -1.5), Vector3(1.6, 0, -1.5)], [Vector3(-1.6, 0, 1.5), Vector3(1.6, 0, 1.5)], [Vector3(-1.6, 0, -1.5), Vector3(-1.6, 0, 1.5)], [Vector3(1.6, 0, -1.5), Vector3(1.6, 0, 1.5)]]:
			p.battlement(Vector3(e * 3.9, gh + 0.3, gz) + q[0], Vector3(e * 3.9, gh + 0.3, gz) + q[1], l.outside, 0.4)
		p.torch(Vector3(e * 2.8, 2.5, gz + 1.5), Vector3(0, 0, 1))
		p.prop(["banner red", "banner"], Vector3(e * 4.1, 3.0, gz + 1.62), PI, 3.4, "none")
	p.mark("gate", Vector3(0, 0, half), 0.0, "gate")
	# the keep
	var plan = p.Plan.new(p, {"high": 4.6, "thick": 0.6, "title": ""})
	var kw := roundi(half * 1.05 / 2) * 2
	var kd := roundi(half * 0.8 / 2) * 2
	plan.house({"cell": 1.0, "wide": kw, "deep": kd, "hall": 3.0, "stairs": 4.0, "floors": o.get("floors", [["kitchen", "dining", "armoury", "store"], ["throne", "library", "study"], ["barracks", "treasury", "shrine"]]), "back door": 0.0})
	var kl := l.duplicate(true)
	kl.merge({"windows": 0.45, "window": Vector2(0.9, 1.7), "sill": 1.3, "uses": {"study": {"floor": "wood floor"}, "library": {"floor": "wood floor"}, "barracks": {"floor": "wood floor"}, "treasury": {"floor": "stone tiles"}}}, false)
	var was: Transform3D = p.frame
	var turn := PI / 2  # its door looks to the gate
	p.frame = was * Transform3D(Basis(Vector3.UP, turn), Vector3(-kd / 2.0, 0.07, -half + 5.0 + kw))
	plan.raise(kl)
	p.roof(Rect2(0, 0, kw, kd), plan.grid.size() * plan.high + 0.3, "battlement", l.floor, l.outside)
	var place_of: Transform3D = p.frame
	p.frame = was
	# the yard: roads from the gate to everything, and what stands about
	var mid: String = p.spot("yard", Vector3(0, 0.05, half - 9.0), 2.0)
	p.road("before the gate", p.spot("gate", Vector3(0, 0.05, half), 1.5), "door")
	p.road("gate", mid)
	var front: Vector3 = p.spots["outside hallway"].at
	p.road(mid, "outside hallway")
	var ring := []
	for q in [Vector3(-1, 0, 1), Vector3(1, 0, 1), Vector3(1, 0, -1), Vector3(-1, 0, -1)]:
		ring.append(p.spot("yard %d" % (ring.size() + 1), Vector3(q.x * (half - 5.6), 0.05, half - 6.5 if q.z > 0 else -half + 5.0), 1.6))
	p.road(mid, ring[0])
	p.road(mid, ring[1])
	for pair in [[1, 2, "a"], [0, 3, "b"]]:
		var a: Vector3 = p.spots[ring[pair[0]]].at
		var b: Vector3 = p.spots[ring[pair[1]]].at
		var m1: String = p.spot("yard side %s 1" % pair[2], a.lerp(b, 0.33), 1.4)
		var m2: String = p.spot("yard side %s 2" % pair[2], a.lerp(b, 0.67), 1.4)
		p.road(ring[pair[0]], m1)
		p.road(m1, m2)
		p.road(m2, ring[pair[1]])
	for i in 4:  # each tower and each flight of stairs from the nearest corner of the yard
		p.road("tower %d gate 0" % (i + 1), ring[[3, 2, 1, 0][i]])
		var best := ""
		for s in ring + ["yard side a 1", "yard side a 2", "yard side b 1", "yard side b 2", mid]:
			if best == "" or p.spots[s].at.distance_to(p.spots[line[i].foot].at) < p.spots[best].at.distance_to(p.spots[line[i].foot].at):
				best = s
		p.road(line[i].foot, best)
	for i in 14:
		var side: float = -1.0 if r.randf() < 0.5 else 1.0
		p.prop(_pick([["barrel large", "barrel"], ["crates stacked", "crate"], ["hay", "sack"], ["cart", "wagon"], ["target", "training dummy"]]), Vector3(side * (half - 9.6 - r.randf()), 0.05, r.randf_range(-half + 12, half - 12)), r.randf() * TAU, 0.0)
	if land:
		land.scatter(["tree"], 700, {"tall": Vector2(5, 11), "woods": 0.6})
		land.scatter(["rock"], 120, {"tall": Vector2(0.6, 2.4), "solid": "box", "steep": 60.0})
		land.scatter(["bush"], 300, {"tall": Vector2(0.5, 1.1), "solid": "none", "apart": 0.0})
		land.grass(26000)
	return {"plan": plan, "land": land, "start": p.spots["far road"].at, "goal": plan.rooms[plan.last].hub, "keep": place_of, "towers": towers}


# ---- caves -----------------------------------------------------------------------------------------------------------
## Halls and tunnels in living rock, one above the other, some with daylight from above, pools of water (or lava) at the side of the big ones.
## o: {"rooms": 9, "wide": 90 metres, "loops": 0.5, "lake": "water" | "lava" | "", "land": colours, "tone": light of the lamps}
func cave(o := {}) -> Dictionary:
	var n: int = o.get("rooms", 9)
	var half: float = o.get("wide", 90.0) / 2
	var halls := [{"at": Vector3(0, 0, half - 14), "radius": 6.5, "high": 6.0}]
	var ways := []
	var from := 0
	for tries in 400:
		if halls.size() >= n:
			break
		if tries % 25 == 24 or r.randf() < 0.2:
			from = r.randi() % halls.size()
		var a: Dictionary = halls[from]
		var turn := r.randf() * TAU
		var far := r.randf_range(15.0, 23.0)
		var rad := r.randf_range(4.5, 8.0)
		var run: float = maxf(0.0, far - 0.8 * (rad + a.radius))  # the part of the way that may slope
		var one := {"at": a.at + Vector3(sin(turn) * far, clampf(r.randfn(0, 3.0), -0.36 * run, 0.36 * run), cos(turn) * far), "radius": rad, "high": r.randf_range(4.5, 7.5)}
		if absf(one.at.x) > half - 10 or absf(one.at.z) > half - 10 or absf(one.at.y) > 9.0:
			continue
		if halls.any(func(h): return Vector2(h.at.x - one.at.x, h.at.z - one.at.z).length() < h.radius + one.radius + 1.5 and absf(h.at.y - one.at.y) < 9.0):
			continue
		if _crossed(halls, ways, a.at, one.at, from, -1) or ways.any(func(w): return _off([halls[w[0]].at, halls[w[1]].at], one.at) < rad + 5.0):
			continue
		ways.append([from, halls.size()])
		halls.append(one)
		from = halls.size() - 1
	for i in halls.size():
		for k in range(i + 1, halls.size()):
			var d: Vector3 = halls[k].at - halls[i].at
			var flat := Vector2(d.x, d.z).length()
			if flat < 27 and absf(d.y) < 0.36 * (flat - 0.8 * (halls[i].radius + halls[k].radius)) and r.randf() < o.get("loops", 0.5) and not ways.has([i, k]) and not ways.has([k, i]) and not _crossed(halls, ways, halls[i].at, halls[k].at, i, k):
				ways.append([i, k])
	var rock = p.Rock.new(p, Vector3(-half, -14, -half), Vector3(half, 19, half), 1.0)
	for h in halls:
		rock.room(h.at, h.radius, h.high)
	var links := []
	for w in ways:
		var a: Vector3 = halls[w[0]].at
		var b: Vector3 = halls[w[1]].at
		var d := b - a
		var side := Vector3(-d.z, 0, d.x).normalized() * r.randf_range(-2.2, 2.2)
		var flat := Vector3(d.x, 0, d.z).normalized()
		var a1: Vector3 = a + flat * halls[w[0]].radius * 0.8  # level as long as it is inside a hall
		var b1: Vector3 = b - flat * halls[w[1]].radius * 0.8
		var line := [a, a1, a1.lerp(b1, 0.33) + side, a1.lerp(b1, 0.67) + side, b1, b]
		rock.tunnel(line, r.randf_range(2.0, 2.7))
		links.append(line)
	var light := range(halls.size()).filter(func(i): return i == 0 or r.randf() < 0.35)
	for i in light:
		rock.chimney(halls[i].at + Vector3(r.randf_range(-1, 1), 0, r.randf_range(-1, 1)), 1.7)
	var names := []
	for i in halls.size():
		var h: Dictionary = halls[i]
		names.append(p.spot("cave %d" % (i + 1), h.at, 1.6))
		if h.radius > 6.0:
			for k in r.randi_range(1, 3):
				var a := r.randf() * TAU
				var at: Vector3 = h.at + Vector3(sin(a), 0, cos(a)) * h.radius * 0.62
				if links.all(func(l): return _off(l, at) > 2.4):
					rock.pillar(at, r.randf_range(0.5, 0.9), h.high + 3)
	for i in ways.size():
		var a: String = names[ways[i][0]]
		var b: String = names[ways[i][1]]
		var last := a
		for k in range(1, 5):
			var m: String = p.spot("tunnel %d %s" % [i + 1, "abcd"[k - 1]], links[i][k], 1.2)
			p.road(last, m)
			last = m
		p.road(last, b)
	var wet: String = o.get("lake", "water")
	var pools := []  # hollows at the side of the bigger halls, away from every way
	for i in range(1, halls.size()):
		if wet and halls[i].radius > 5.4:
			for tries in 16:
				var a := r.randf() * TAU
				var at: Vector3 = halls[i].at + Vector3(sin(a), 0, cos(a)) * halls[i].radius * 0.6
				if links.all(func(l): return _off(l, at) > 3.1):
					rock.room(at - Vector3(0, 0.95, 0), 2.2, 2.0)
					pools.append(at)
					break
	var land = p.Land.new(p, {"wide": 8.0, "deep": 8.0, "kind": "flat"})
	var ground = "stone wall"
	if p.seen:
		var look: Dictionary = p.Land.LOOKS.get(o.get("land", "cave"), p.Land.LOOKS.cave)
		ground = land.material(look)
		ground.set_shader_parameter("steep0", 0.12)
		ground.set_shader_parameter("steep1", 0.3)
	rock.raise(ground)
	var tones := [Color(1.0, 0.7, 0.4), Color(0.4, 0.8, 1.0), Color(0.6, 1.0, 0.6), Color(0.85, 0.5, 1.0)]
	for i in halls.size():
		var h: Dictionary = halls[i]
		var tone: Color = o.get("tone", tones[r.randi() % tones.size()])
		if i not in light:
			p.lamp(h.at + Vector3(0, 2.6, 0), tone, 3.0, 15.0)
		for k in 5:  # stones, mushrooms, crystals along the walls
			var a := r.randf() * TAU
			var at: Vector3 = h.at + Vector3(sin(a), 0, cos(a)) * h.radius * r.randf_range(0.72, 0.86)
			if links.all(func(l): return _off(l, at) > 1.9) and pools.all(func(v): return v.distance_to(at) > 3.2) and rock.column(at).x < h.at.y + 0.6:
				var what = _pick([["rock"], ["mushroom"], ["crystal", "gem", "rock"]])
				var e: Dictionary = p.prop(what, at - Vector3(0, 0.1, 0), r.randf() * TAU, r.randf_range(0.5, 1.4))
				if what[0] != "rock" and e:
					p.lamp(at + Vector3(0, 1.0, 0), tone, 0.7, 4.5)
		p.mark("room", h.at, 0.0, names[i])
		if ways.filter(func(w): return i in w).size() == 1 and i > 0:
			p.mark("nook", h.at + Vector3(0, 0, 0), 0.0, names[i])
	for l in links:
		p.lamp(l[2] + Vector3(0, 2.0, 0), Color(1.0, 0.72, 0.42), 1.8, 9.0)
	for at in pools:
		var y: float = at.y - 0.22
		land._sheet(PackedVector3Array([Vector3(at.x - 3, y, at.z - 3), Vector3(at.x + 3, y, at.z - 3), Vector3(at.x + 3, y, at.z + 3), Vector3(at.x - 3, y, at.z + 3)]), wet, Vector2.ZERO)
		p.zone(wet, Vector3(at.x, y - 1.2, at.z), Vector3(5.2, 1.2, 5.2), {"where": func(v: Vector3) -> bool: return Vector2(v.x - at.x, v.z - at.z).length() < 2.6})
		p.mark("pool", Vector3(at.x, y, at.z))
		if wet == "lava":
			p.lamp(at + Vector3(0, 0.6, 0), Color(1.0, 0.45, 0.12), 3.0, 9.0)
	var far := 0
	for i in halls.size():
		if halls[i].at.distance_to(halls[0].at) > halls[far].at.distance_to(halls[0].at):
			far = i
	return {"start": halls[0].at, "goal": halls[far].at, "halls": halls, "rock": rock, "names": names}


## Metres from a point to a line of points, seen from above.
func _off(l: Array, at: Vector3) -> float:
	var best := 1e9
	for i in l.size() - 1:
		var q := Geometry2D.get_closest_point_to_segment(Vector2(at.x, at.z), Vector2(l[i].x, l[i].z), Vector2(l[i + 1].x, l[i + 1].z))
		best = minf(best, q.distance_to(Vector2(at.x, at.z)))
	return best


func _crossed(halls: Array, ways: Array, a: Vector3, b: Vector3, i: int, k: int) -> bool:
	for w in ways:
		for e in [[w[0], w[1]], [w[1], w[0]]]:
			for o in [[i, a, b], [k, b, a]]:
				if e[0] == o[0]:
					var u: Vector3 = halls[e[1]].at - halls[e[0]].at
					var v: Vector3 = o[2] - o[1]
					if absf(Vector2(u.x, u.z).angle_to(Vector2(v.x, v.z))) < 1.05:
						return true
	for h in halls.size():
		if h != i and h != k and _off([a, b], halls[h].at) < halls[h].radius + 4.5 and absf(halls[h].at.y - (a.y + b.y) / 2) < 10:
			return true
	for w in ways:
		if i in w or k in w:
			continue
		if Geometry2D.segment_intersects_segment(Vector2(a.x, a.z), Vector2(b.x, b.z), Vector2(halls[w[0]].at.x, halls[w[0]].at.z), Vector2(halls[w[1]].at.x, halls[w[1]].at.z)) != null:
			return true
	return false


# ---- in the sky --------------------------------------------------------------------------------------------------------
## Islands and platforms high in the air with jumps between them, a rest island every few jumps.
## o: {"jumps": 18, "leap": 3.6 metres the player clears on the level, "rise": 1.1 metres it can jump up, "climb": 0.35 how much of it goes up, "land": colours}
## marks: "platform", "rest" (bigger islands), "gap" (its yaw points along the gap; good places for things that move)
func sky(o := {}) -> Dictionary:
	var n: int = o.get("jumps", 18)
	var leap: float = o.get("leap", 3.6)
	var rise: float = o.get("rise", 1.1)
	var land = p.Land.new(p, {"wide": 8.0, "deep": 8.0, "kind": "flat"})
	var colours = o.get("land", _pick(["green", "autumn", "snow"]))
	var m: Material = land.material(colours) if p.seen else null
	var stuff: String = _pick(["stone wall blocks", "castle wall", "marble", "old wood planks", "sandstone blocks wall"])
	var at := Vector3.ZERO
	var turn := r.randf() * TAU
	var rad := 6.0
	var taken := [[at, rad]]
	var isles := [[at, rad]]
	var last: String = p.spot("start", at, 2.0)
	var first := at
	var goal := at
	var since := 0
	var used := {}
	for i in n:
		var end := i == n - 1
		var rest := end or since >= 5
		var size := r.randf_range(5.0, 7.0) if rest else r.randf_range(1.3, 2.6)
		for tries in 40:
			var a := turn + r.randfn(0, 0.55)
			var up := r.randf_range(-0.5, 1.0) * rise * (1.0 if r.randf() < o.get("climb", 0.35) + 0.4 else -1.2)
			var gap := leap * r.randf_range(0.5, 0.8) * (0.5 + 0.5 * sqrt(1.0 - maxf(up, 0.0) / (rise * 1.35)))  # a jump that goes up reaches less far
			if maxf(rad, size) > 2.8:  # the rim of an island is uneven
				gap *= 0.85
				up = minf(up, rise * 0.7)
			var to := at + Vector3(sin(a), 0, cos(a)) * (rad * 0.86 + gap + size * 0.86) + Vector3(0, up, 0)
			if tries < 39 and taken.any(func(t): return Vector2(t[0].x - to.x, t[0].z - to.z).length() < t[1] + size + 1.0 and t[0] != at):
				turn += 0.3
				continue
			var name_: String = p.spot("end" if end else ("rest %d" % i if rest else "platform %d" % (i + 1)), to, size * 0.6)
			var d := (to - at)
			d.y = 0
			d = d.normalized()
			# where one leaps off and lands
			var off: String = p.spot(last + " edge to " + name_, at + d * (rad * 0.86 - 0.45), 0.6) if rad > 2.8 else last
			if off != last:
				p.road(last, off)
			var on: String = p.spot(name_ + " edge from " + last, to - d * (size * 0.86 - 0.45), 0.6) if size > 2.8 else name_
			if on != name_:
				p.road(on, name_)
			p.road(off, on, "jump")
			p.mark("gap", (at + d * rad + to - d * size) / 2, atan2(-d.x, -d.z), name_)
			if rest:
				isles.append([to, size])
				p.mark("rest", to, 0.0, name_)
				since = 0
			else:
				var kind := r.randi() % 3
				if kind == 0:
					land.float_island(to, size, m, 0.9)
				elif kind == 1:
					p.box(to - Vector3(0, 0.6, 0), Vector3(size * 1.72, 0.6, size * 1.72), stuff, a)
					p.box(to - Vector3(0, 1.0, 0), Vector3(size * 1.3, 0.4, size * 1.3), stuff, a)
				else:
					p.turned(to - Vector3(0, 1.6, 0), [[size * 0.25, 0.0], [size * 0.6, 0.7], [size * 0.95, 1.1], [size * 0.95, 1.6]], stuff, 14, false)
					var c := CylinderShape3D.new()
					c.radius = size * 0.95
					c.height = 0.5
					p.shape(c, Transform3D(Basis(), to - Vector3(0, 0.25, 0)))
				p.mark("platform", to, a, name_)
				since += 1
			taken.append([to, size])
			at = to
			rad = size
			turn = a
			last = name_
			goal = to
			break
	for e in isles:  # when all ways are known, so that nothing stands on them
		_isle(land, e[0], e[1], m)
	return {"start": first, "goal": goal, "land": land}


func _isle(land, at: Vector3, rad: float, m: Material) -> void:
	land.float_island(at, rad, m)
	for i in 4:
		var a := r.randf() * TAU
		var q := at + Vector3(sin(a), 0, cos(a)) * rad * r.randf_range(0.5, 0.72)
		for tries in 12:
			if p.off_roads(q, 1.3):
				break
			a = r.randf() * TAU
			q = at + Vector3(sin(a), 0, cos(a)) * rad * r.randf_range(0.5, 0.72)
		if i < 2:
			p.prop(["tree"], q - Vector3(0, 0.1, 0), r.randf() * TAU, r.randf_range(3.0, 5.5), "trunk")
		else:
			p.prop(_pick([["rock"], ["bush"], ["flower", "bush"]]), q - Vector3(0, 0.08, 0), r.randf() * TAU, r.randf_range(0.5, 0.9), "none")


# ---- where people live -------------------------------------------------------------------------------------------------
## A village around a square: houses one can enter, a well, stalls, fences, fields, lamps, woods around it.
## o: {"houses": 6, "land": colours, "kind": shape of the land, "uses": [[["inn", "kitchen"], ["bedroom"...]], ...] rooms of each house by floor}
func village(o := {}) -> Dictionary:
	var n: int = o.get("houses", 6)
	var land = p.Land.new(p, {"wide": 170.0, "deep": 170.0, "kind": o.get("kind", "hills"), "high": 7.0})
	land.level(0, 0, 40.0, NAN, 22.0)
	var y0: float = land.y(0, 0)
	var kinds: Array = o.get("uses", [[["inn", "kitchen"], ["bedroom", "bedroom"]], [["workshop", "store"]], [["shop", "store"], ["bedroom", "study"]], [["living", "kitchen", "bedroom"]], [["living", "home kitchen"], ["bedroom", "bedroom"]], [["library", "study"], ["bedroom", "laboratory"]], [["shrine", "store"]], [["armoury", "workshop"]]])
	kinds = kinds.duplicate()
	p.Plan.new(p)._mix(kinds)
	var walls: String = _pick(["plaster #ebe0c8", "planks", "red brick wall", "plaster #e3cfa6", "plaster #dcc9b4"])
	var tiles: String = _pick(["roof tiles", "thatched roof", "roof tiles"])
	var houses := []
	var a0 := r.randf() * TAU
	land.claim(0, 0, 9.0, 1)
	for i in n:
		var a := a0 + TAU * i / n + r.randf_range(-0.1, 0.1)
		var uses: Array = kinds[i % kinds.size()]
		var w: float = 9.0 + 1.5 * uses[0].size() + r.randi_range(0, 2)
		var d := 9.0 if uses.size() == 1 else 10.0
		var far := 20.0 + maxf(w, d) * 0.5 + r.randf_range(0, 5)
		houses.append({"a": a, "uses": uses, "wide": roundf(w), "deep": d, "at": Vector3(sin(a) * far, y0, cos(a) * far), "name": "%s house %d " % [uses[0][0], i + 1]})
		land.claim(houses[-1].at.x, houses[-1].at.z, maxf(w, d) * 0.72)
	# doors look to the square: the hallway's end (-x of the plan) toward the middle
	for h in houses:
		var yaw: float = h.a + PI / 2 + PI
		h.t = Transform3D(Basis(Vector3.UP, yaw), h.at) * Transform3D(Basis(), Vector3(-h.wide / 2.0, 0.22, -h.deep / 2.0))
		var door: Vector3 = h.t * Vector3(-1.25, 0, h.deep / 2.0)
		h.door = door
		var in_ := Vector2(sin(h.a), cos(h.a)) * 7.0
		land.path([Vector2(door.x, door.z), Vector2(door.x, door.z).lerp(in_, 0.5), in_], h.name + "outside hallway", h.name + "corner of the square", 2.4)
	for i in 9:
		land._dab(sin(i * 0.7) * 3.5, cos(i * 0.7) * 3.5, 6.0) if land._paint else null
	var roads := []
	for i in 2:
		var a := a0 + TAU * (i * roundi(n / 2.0) + 0.5) / n
		var v := Vector2(sin(a), cos(a))
		roads.append("far road %d" % (i + 1))
		land.path([v * 7.5, v * 30, v.rotated(0.3) * 55, v.rotated(0.15) * 82], "road %d" % (i + 1), roads[i], 3.4)
	land.raise(o.get("land", _pick(["green", "autumn", "snow", "green"])))
	var ring := []
	for h in houses:
		ring.append([h.a, h.name + "corner of the square"])
	for i in 2:
		ring.append([a0 + TAU * (i * roundi(n / 2.0) + 0.5) / n, "road %d" % (i + 1)])
	ring.sort_custom(func(x, y): return wrapf(x[0] - a0, 0, TAU) < wrapf(y[0] - a0, 0, TAU))
	for i in ring.size():
		p.road(ring[i][1], ring[(i + 1) % ring.size()][1])
	var l := _look(HOME, o)
	for h in houses:
		var plan = p.Plan.new(p, {"high": 3.2, "thick": 0.3, "title": h.name})
		plan.house({"wide": h.wide, "deep": h.deep, "floors": h.uses, "back door": 0.0})
		h.plan = plan
		var look: Dictionary = l.duplicate(true)
		look.merge({"wall": _pick(["plaster #e4d6b8", "plaster #d8cdb6", "planks"]), "outside": walls, "trim": "old wood planks", "floor": "old wood planks floor", "ceil": "old wood planks", "beams": "old wood planks", "tone": Color(1.0, 0.8, 0.55)}, true)
		var was: Transform3D = p.frame
		p.frame = was * h.t
		plan.raise(look)
		_timber(Rect2(0, 0, h.wide, h.deep), plan.grid.size() * plan.high, plan.high)
		p.roof(Rect2(0, 0, h.wide, h.deep), plan.grid.size() * plan.high, "gable", tiles, walls, 0.8, 0.95)
		p.box(Vector3(h.wide / 2, -1.6, h.deep / 2), Vector3(h.wide + 0.4, 1.58, h.deep + 0.4), "stone wall")
		p.doorstep(Vector3(-0.1, 0, h.deep / 2), Vector3(-1, 0, 0), 2.4, 0.24, "stone wall")
		p.box(Vector3(h.wide * 0.8, plan.grid.size() * plan.high + 0.5, h.deep * 0.3), Vector3(0.9, h.deep * 0.5, 0.9), "stone wall")
		p.lamp_post(Vector3(-2.2, -0.25, h.deep / 2 + 1.9), 2.8, Color(1, 0.8, 0.5))
		p.mark("sign", Vector3(-0.3, 2.9, h.deep / 2 + 1.4), PI / 2, h.name)
		p.mark("house", Vector3(-1.4, -0.1, h.deep / 2), -PI / 2, h.name)
		p.frame = was
		h.goal = plan.rooms[plan.last].hub
	# the square
	var mid := Vector3(0, y0, 0)
	if p.prop(["well"], mid, r.randf() * TAU, 2.6).is_empty():
		p.turned(mid, [[1.2, 0.0], [1.2, 0.9], [0.95, 0.9], [0.95, 0.5]], "stone wall", 14)
	p.mark("square", mid + Vector3(0, 0, 3.0), 0.0, "square")
	for i in 4:
		var a := a0 + TAU * (i + 0.25) / 4
		p.prop(["market stall", "stall", "cart", "crates stacked", "crate"], mid + Vector3(sin(a), 0, cos(a)) * 4.4, a + PI, 2.3 if i < 2 else 1.1)
	for h in houses:  # fenced gardens beside the houses
		var e: Transform3D = Transform3D(Basis(Vector3.UP, h.a + PI / 2 + PI), h.at)
		var pts := []
		for q in [Vector3(-h.wide / 2 + 1, 0, h.deep / 2 + 0.3), Vector3(-h.wide / 2 + 1, 0, h.deep / 2 + 5), Vector3(h.wide / 2, 0, h.deep / 2 + 5), Vector3(h.wide / 2, 0, h.deep / 2 + 0.3)]:
			pts.append(e * q)
		if r.randf() < 0.6 and pts.all(func(q): return land._busy(q.x, q.z) == 0 or land._busy(q.x, q.z) == 3):
			p.fence(pts, "wood", land)
			for i in 10:
				var q: Vector3 = e * Vector3(r.randf_range(-h.wide / 2 + 2, h.wide / 2 - 1), 0, h.deep / 2 + r.randf_range(1, 4.3))
				p.prop(["cabbage", "pumpkin", "carrot", "bush", "flower"], land.on(q.x, q.z, -0.05), r.randf() * TAU, 0.45, "none")
	land.scatter(["tree"], 900, {"tall": Vector2(5, 10), "woods": 0.6})
	land.scatter(["rock"], 90, {"tall": Vector2(0.5, 1.8), "solid": "box"})
	land.scatter(["bush", "flower"], 400, {"tall": Vector2(0.35, 1.0), "solid": "none", "apart": 0.0, "woods": 0.4})
	land.grass(26000)
	return {"land": land, "houses": houses, "start": p.spots[roads[0]].at, "goal": houses[-1].goal}


## Beams on the outside of a plastered house.
func _timber(box: Rect2, high: float, storey: float) -> void:
	var s := "old wood planks"
	var a := box.position - Vector2(0.17, 0.17)
	var b := box.end + Vector2(0.17, 0.17)
	for x in [a.x, b.x]:
		for z in [a.y, b.y]:
			p.box(Vector3(x, 0, z), Vector3(0.24, high, 0.24), s, 0.0, "tb", false)
	for k in range(0, roundi(high / storey) + 1):
		var y := k * storey + (0.1 if k == 0 else -0.1)
		p.beam(Vector3(a.x, y, a.y), Vector3(b.x, y, a.y), 0.2, 0.2, s)
		p.beam(Vector3(a.x, y, b.y), Vector3(b.x, y, b.y), 0.2, 0.2, s)
		p.beam(Vector3(a.x, y, a.y), Vector3(a.x, y, b.y), 0.2, 0.2, s)
		p.beam(Vector3(b.x, y, a.y), Vector3(b.x, y, b.y), 0.2, 0.2, s)
		if k * storey < high - 0.1:
			for z in [a.y, b.y]:
				p.beam(Vector3(a.x + 0.1, y, z), Vector3(a.x + 1.1, y + storey - 0.2, z), 0.12, 0.16, s)
				p.beam(Vector3(b.x - 0.1, y, z), Vector3(b.x - 1.1, y + storey - 0.2, z), 0.12, 0.16, s)


# ---- old stones --------------------------------------------------------------------------------------------------------
## Ruins in the open: a raised temple floor with columns, some broken, walls that end in the air, altars, paths between them, woods around everything.
## o: {"land": colours, "kind": shape of the land, "courts": 4}
func ruins(o := {}) -> Dictionary:
	var stone: String = o.get("stone", _pick(["sandstone blocks wall", "castle wall", "rough block wall", "stone wall"]))
	var floor_: String = o.get("floor", _pick(["stone tiles", "sandstone tiles", "stone paving"]))
	var land = p.Land.new(p, {"wide": 170.0, "deep": 170.0, "kind": o.get("kind", "hills"), "high": 8.0})
	var n: int = o.get("courts", 4)
	var courts := []
	var at := Vector2(0, 52)
	var turn := PI
	for i in n:
		var w := r.randi_range(4, 6) * 4.0
		var d := r.randi_range(4, 6) * 4.0
		if i > 0:
			for tries in 60:
				turn = r.randf() * TAU
				var to: Vector2 = courts[r.randi() % courts.size()].at + Vector2(sin(turn), cos(turn)) * r.randf_range(44, 54)
				if absf(to.x) < 64 and absf(to.y) < 64 and courts.all(func(c): return c.at.distance_to(to) > 43):
					at = to
					break
		var h: float = land.y(at.x, at.y)
		if courts:
			h = lerpf(h, courts[-1].y, 0.5)
		land.level(at.x, at.y, maxf(w, d) * 0.72, h, 9.0)
		land.claim(at.x, at.y, maxf(w, d) * 0.62)
		courts.append({"at": at, "wide": w, "deep": d, "y": h, "up": 0.95, "name": "court %d" % (i + 1), "yaw": roundf(r.randf() * 4) * PI / 2})
	var joined := [0]
	for i in range(1, n):  # every court to the nearest one that is already joined
		var best := 0
		for k in joined:
			if courts[k].at.distance_to(courts[i].at) < courts[best].at.distance_to(courts[i].at):
				best = k
		var a: Dictionary = courts[best]
		var b: Dictionary = courts[i]
		var v: Vector2 = (b.at - a.at).normalized()
		var pa := _court_door(a, v)
		var pb := _court_door(b, -v)
		land.path([pa[1], pa[1] + pa[2] * 5, (pa[1] + pb[1]) / 2 + Vector2(-v.y, v.x) * r.randf_range(-6, 6), pb[1] + pb[2] * 5, pb[1]], a.name + " steps to " + b.name, b.name + " steps to " + a.name, 2.8)
		for q in [[a, pa, b], [b, pb, a]]:
			q[0].get_or_add("doors", []).append([q[1], q[0].name + " steps to " + q[2].name])
		joined.append(i)
	var pin := _court_door(courts[0], Vector2(0, 1))
	land.path([pin[1], pin[1] + pin[2] * 6, Vector2(pin[1].x * 0.5 + 6, 74), Vector2(0, 83)], "court 1 steps", "far road", 3.0)
	courts[0].get_or_add("doors", []).append([pin, "court 1 steps"])
	land.raise(o.get("land", _pick(["green", "autumn", "desert", "green"])))
	for c in courts:
		_court(c, stone, floor_, land)
	land.scatter(["tree"], 800, {"tall": Vector2(5, 11), "woods": 0.6})
	land.scatter(["rock"], 160, {"tall": Vector2(0.5, 2.2), "solid": "box", "steep": 60.0})
	land.scatter(["bush", "fern", "flower"], 500, {"tall": Vector2(0.4, 1.1), "solid": "none", "apart": 0.0, "woods": 0.3})
	land.grass(30000)
	return {"land": land, "courts": courts, "start": p.spots["far road"].at, "goal": Vector3(courts[-1].at.x, courts[-1].y + courts[-1].up, courts[-1].at.y)}


## Where a flight of steps leaves a court toward direction v: [which side, point on the ground, direction out]
func _court_door(c: Dictionary, v: Vector2) -> Array:
	var out := Vector2(signf(v.x), 0) if absf(v.x) * c.deep > absf(v.y) * c.wide else Vector2(0, signf(v.y))
	var half: float = c.wide / 2 if out.x != 0 else c.deep / 2
	return [out, c.at + out * (half + 2.3), out]


func _court(c: Dictionary, stone: String, floor_: String, land) -> void:
	var mid := Vector3(c.at.x, c.y, c.at.y)
	var top := mid + Vector3(0, c.up, 0)
	p.box(mid - Vector3(0, 3, 0), Vector3(c.wide + 1.0, 3 + c.up * 0.5, c.deep + 1.0), stone, 0.0, "b", false)
	p.box(mid - Vector3(0, 3, 0), Vector3(c.wide, 3 + c.up, c.deep), stone, 0.0, "tb")
	p.box(top - Vector3(0, 0.02, 0), Vector3(c.wide, 0.03, c.deep), floor_, 0.0, "b", false)
	var hub: String = p.spot(c.name, top, 1.6)
	var lanes := []
	var built := {}
	for d in c.doors:
		var out := Vector3(d[0][0].x, 0, d[0][0].y)
		var edge: Vector3 = top + out * (c.wide / 2 if out.x != 0 else c.deep / 2)
		if not built.has(out):
			built[out] = true
			p.stairs(edge + out * 1.9 - Vector3(0, c.up, 0), edge, 3.4, floor_, {"side": stone})
			for e in [-1.0, 1.0]:
				var q: Vector3 = edge + out.cross(Vector3.UP) * e * 2.2 - out * 0.6
				p.pillar(q, r.randf_range(2.8, 4.4), 0.8, stone, 10)
		var s: String = p.spot(d[1] + " top", edge - out * 0.9, 1.1)
		p.road(d[1], s)
		p.road(s, hub)
		lanes.append([Vector2(top.x, top.z), Vector2(edge.x, edge.z)])
	var clear := func(q: Vector3, room: float) -> bool:
		return lanes.all(func(l): return Geometry2D.get_closest_point_to_segment(Vector2(q.x, q.z), l[0], l[1]).distance_to(Vector2(q.x, q.z)) > room)
	# a double row of columns, some whole and joined by beams, some broken
	var high := r.randf_range(4.2, 5.6)
	var kind := r.randi() % 3
	var last := {}
	for i in int(c.wide / 4) + 1:
		for k in int(c.deep / 4) + 1:
			var rim: bool = i == 0 or k == 0 or i == int(c.wide / 4) or k == int(c.deep / 4)
			if kind != 2 and not rim or kind == 2 and (i % 2 == 1 or rim):
				continue
			var q := top + Vector3(-c.wide / 2 + 0.9 + i * (c.wide - 1.8) / int(c.wide / 4), 0, -c.deep / 2 + 0.9 + k * (c.deep - 1.8) / int(c.deep / 4))
			if not clear.call(q, 1.5):
				continue
			var whole := r.randf() < 0.6
			var h := high if whole else r.randf_range(0.6, high * 0.7)
			if kind == 1 and rim and r.randf() < 0.55:
				var side := Vector3(1, 0, 0) if k == 0 or k == int(c.deep / 4) else Vector3(0, 0, 1)
				if clear.call(q + side * 1.5, 1.6) and clear.call(q - side * 1.5, 1.6):
					_broken(q, side, stone)
				continue
			p.pillar(q, h, 0.75, stone, 10)
			if whole:
				for o in [Vector2i(i - 1, k), Vector2i(i, k - 1)]:
					if last.has(o) and r.randf() < 0.75:
						p.beam(last[o] + Vector3(0, high + 0.22, 0), q + Vector3(0, high + 0.22, 0), 0.7, 0.45, stone, true)
				last[Vector2i(i, k)] = q
			elif r.randf() < 0.5:  # its upper part lies beside it
				var a := r.randf() * TAU
				var f := q + Vector3(sin(a), 0, cos(a)) * 1.6
				if clear.call(f, 1.8):
					p.beam(f + Vector3(0, 0.32, 0), f + Vector3(cos(a), 0, -sin(a)) * 1.5 + Vector3(0, 0.32, 0), 0.62, 0.62, stone, true)
	# an altar on steps
	var far := top
	for tries in 20:
		var q := top + Vector3(r.randf_range(-0.3, 0.3) * c.wide, 0, r.randf_range(-0.3, 0.3) * c.deep)
		if clear.call(q, 2.4):
			far = q
			break
	if far != top:
		p.box(far, Vector3(2.6, 0.2, 2.6), stone, 0.0, "b")
		p.box(far + Vector3(0, 0.2, 0), Vector3(1.7, 0.75, 1.1), stone, 0.0, "b")
		p.box(far + Vector3(0, 0.95, 0), Vector3(2.0, 0.16, 1.4), floor_, 0.0, "")
		p.mark("altar", far + Vector3(0, 1.11, 0), 0.0, c.name)
		var s: String = p.spot(c.name + " altar", far + (top - far).normalized() * 1.9, 1.0)
		p.road(s, hub)
	p.mark("room", top, 0.0, c.name)
	for i in 6:
		var q := top + Vector3(r.randf_range(-0.45, 0.45) * c.wide, 0, r.randf_range(-0.45, 0.45) * c.deep)
		if clear.call(q, 1.6):
			p.prop(_pick([["rock"], ["rock"], ["bush"], ["vase", "pot"]]), q, r.randf() * TAU, r.randf_range(0.35, 0.8), "none")


## A piece of wall that ends in steps of broken blocks.
func _broken(at: Vector3, side: Vector3, stone: String) -> void:
	var yaw := atan2(-side.z, side.x)
	var h := r.randf_range(2.4, 4.0)
	for i in 5:
		p.box(at + side * (i - 2) * 0.8, Vector3(0.81, maxf(0.4, h - absf(i - 1.5) * r.randf_range(0.2, 0.9)), 0.6), stone, yaw, "b")


# ---- a town, a harbour, a factory ----------------------------------------------------------------------------------------
## A street between house fronts, with roofs one can walk on. o: {"houses": 5 on each side, "storeys": 4 at most, "look": {"wall", "road"}}
## One stair in an alley on each side leads up; planks and steps join the roofs. The houses are fronts: nobody gets in.
func street(o := {}) -> Dictionary:
	var n: int = o.get("houses", 5)
	var tall: int = o.get("storeys", 4)
	var h := 3.4
	var long := 0.0
	var sides := [[], []]
	for s in 2:
		var z := 0.0
		for i in n:
			var w := roundf(r.randf_range(10, 15))
			var alley: float = 3.6 if i == 1 else (r.randf_range(0.0, 1.0) if r.randf() < 0.3 else 0.0)
			sides[s].append({"z": z, "wide": w, "storeys": r.randi_range(1, tall), "alley": alley})
			z += w + alley
		long = maxf(long, z)
	for s in 2:  # neighbours on the roofs differ by one storey at most
		for i in range(1, n):
			sides[s][i].storeys = clampi(sides[s][i].storeys, sides[s][i - 1].storeys - 1, sides[s][i - 1].storeys + 1)
		sides[s][1].storeys = maxi(sides[s][1].storeys, 2)
	var half := 5.0  # of the road
	var walk := 3.2
	var road: String = o.get("look", {}).get("road", "asphalt")
	p.box(Vector3(0, -0.5, long / 2), Vector3(half * 2, 0.5, long + 40), road, 0.0, "blrfk")
	for s in 2:
		var e := -1.0 if s == 0 else 1.0
		p.box(Vector3(e * (half + walk / 2), -0.5, long / 2), Vector3(walk, 0.62, long + 40), "paving", 0.0, "b")
		p.box(Vector3(e * (half + walk + 15), -0.5, long / 2), Vector3(30, 0.6, long + 40), "concrete", 0.0, "b")
	for i in int(long / 6) + 6:  # lines on the road
		p.quad("plaster #e8e4d8", Vector3(-0.08, 0.012, i * 6.0 - 10), Vector3(0.08, 0.012, i * 6.0 - 10), Vector3(0.08, 0.012, i * 6.0 - 13), Vector3(-0.08, 0.012, i * 6.0 - 13))
	for z in [2.0, long - 4]:
		for i in 9:
			p.quad("plaster #e8e4d8", Vector3(-4.4 + i, 0.012, z + 2.6), Vector3(-3.85 + i, 0.012, z + 2.6), Vector3(-3.85 + i, 0.012, z), Vector3(-4.4 + i, 0.012, z))
	var walls := ["red brick wall", "white bricks", "concrete #b5b0a4", "patterned brick wall", "plaster #d9c9a8", "plaster #b9c4c9", "plaster #c98f6a", "sandstone blocks wall"]
	p.Plan.new(p)._mix(walls)
	var last := []
	var middle := []
	for i in int(long / 9) + 1:  # the middle line of both pavements
		var row := []
		for s in 2:
			var e := -1.0 if s == 0 else 1.0
			row.append(p.spot("%s side %d" % [["west", "east"][s], i + 1], Vector3(e * (half + 1.35), 0.12, i * 9.0 + 1), 1.3))
		if last:
			p.road(last[0], row[0])
			p.road(last[1], row[1])
		if i % 2 == 0:
			p.road(row[0], row[1])
		last = row
		middle.append(row)
	for s in 2:
		var e := -1.0 if s == 0 else 1.0
		var face := e * (half + walk)
		for i in n:
			var b: Dictionary = sides[s][i]
			b.roof = b.storeys * h + 0.12
			b.mid = Vector3(e * (half + walk + 6.0), 0, b.z + b.wide / 2)
			_front(b, face, e, h, walls[(i + s * 3) % walls.size()], s * n + i)
		# up in the alley beside the second house, then over the roofs
		var a: Dictionary = sides[s][1]
		var z0: float = a.z + a.wide + 0.12
		var x0 := face + e * 0.8
		var foot: String = p.spot("alley %d" % (s + 1), Vector3(x0, 0.12, z0 + a.alley / 2 - 0.1), 1.0)
		var near: Array = middle[mini(roundi((z0 - 1) / 9.0), middle.size() - 1)]
		p.road(foot, near[s])
		var y := 0.12
		var x := x0 + e * 0.5
		var lane := z0 + 0.75
		for k in a.storeys:  # a zigzag of metal stairs on the wall of the house
			var x1 := x + e * 6.2
			p.stairs(Vector3(x, y, lane), Vector3(x1, y + h, lane), 1.3, "metal grate", {"solid": false, "side": "metal", "rail": "both", "rails": "rusty metal"})
			p.box(Vector3(x1 + e * 0.7, y + h - 0.12, lane + 0.7), Vector3(1.4, 0.12, 2.8), "metal grate")
			p.railing([Vector3(x1, y + h, lane + 2.05), Vector3(x1 + e * 1.35, y + h, lane + 2.05), Vector3(x1 + e * 1.35, y + h, lane - 0.65)], "rusty metal")
			var s0: String = p.spot("stairs %d foot %d" % [s + 1, k], Vector3(x - e * 0.5, y, lane), 0.8)
			var s1: String = p.spot("stairs %d head %d" % [s + 1, k], Vector3(x1 + e * 0.6, y + h, lane), 0.8)
			p.road(foot, s0)
			p.road(s0, s1)
			foot = s1
			y += h
			if k < a.storeys - 1:
				# back along the outer edge to the next flight
				p.box(Vector3((x + x1) / 2, y - 0.12, lane + 1.45), Vector3(6.4, 0.12, 1.3), "metal grate")
				p.railing([Vector3(x1, y, lane + 2.05), Vector3(x - e * 1.4, y, lane + 2.05), Vector3(x - e * 1.4, y, lane - 0.6)], "rusty metal")
				p.box(Vector3(x - e * 0.75, y - 0.12, lane + 0.7), Vector3(1.5, 0.12, 2.8), "metal grate")
				var c0: String = p.spot("stairs %d back %d a" % [s + 1, k], Vector3(x1 + e * 0.6, y, lane + 1.4), 0.7)
				var c1: String = p.spot("stairs %d back %d b" % [s + 1, k], Vector3(x - e * 0.7, y, lane + 1.4), 0.7)
				p.road(foot, c0)
				p.road(c0, c1)
				foot = c1
		var over: String = p.spot("roof %d %d" % [s + 1, 2], a.mid + Vector3(0, a.roof, 0), 2.0)
		var edge: String = p.spot("roof %d edge" % (s + 1), Vector3(x + e * 6.8, a.roof, a.z + a.wide - 1.1), 1.0)
		p.road(foot, edge)
		p.road(edge, over)
		for way in [[1, 0], [1, 2], [2, 3], [3, 4], [4, 5]]:
			if way[1] >= n:
				continue
			var u: Dictionary = sides[s][way[0]]
			var v: Dictionary = sides[s][way[1]]
			_over_roofs(u, v, s, way, e)
	for i in int(long / 12) + 1:
		for e in [-1.0, 1.0]:
			p.lamp_post(Vector3(e * (half + 0.45), 0.12, i * 12.0 + 5), 4.2, Color(1.0, 0.85, 0.6))
		if r.randf() < 0.75:
			var e := -1.0 if r.randf() < 0.5 else 1.0
			p.prop(["car", "van", "truck"], Vector3(e * (half - 1.3), 0, i * 12.0 + 10), 0.0 if e > 0 else PI, 1.5)
		for e in [-1.0, 1.0]:
			var one: Dictionary = p.find(_pick([["bench"], ["trash can", "bin"], ["fire hydrant"], ["mail box", "mailbox"], ["plant pot", "bush"]]))
			if one and p.size_of(one, 0.9).z < 1.0 and p.size_of(one, 0.9).x < 2.4:
				p.prop(one, Vector3(e * (half + walk - 0.6), 0.12, i * 12.0 + 8), e * PI / 2, 0.9)
		p.prop(["tree"], Vector3(half + 0.5, 0.12, i * 12.0 + 11), 0.0, 4.6, "trunk")
	# houses across both ends, brick walls between them and the rows
	for s in 2:
		var was: Transform3D = p.frame
		p.frame = was * Transform3D(Basis(Vector3.UP, PI / 2 if s == 0 else -PI / 2), Vector3(0, 0, -11.0 if s == 0 else long + 11.0))
		for i in 3:
			var b := {"z": -21.0 + i * 14.0, "wide": 14.0, "storeys": r.randi_range(1, tall), "alley": 0.0, "mid": Vector3(6.0, 0, -14.0 + i * 14.0)}
			_front(b, 0.0, 1.0, h, walls[(i + s * 3 + 1) % walls.size()], 2 * n + s * 3 + i)
		p.frame = was
		for e in [-1.0, 1.0]:
			p.wall(Vector3(e * 19.6, 0, -11.0 if s == 0 else long - 0.5), Vector3(e * 19.6, 0, 0.5 if s == 0 else long + 11.0), 3.4, 0.4, {"right": "red brick wall", "left": "red brick wall", "trim": "concrete", "top": true})
	return {"start": p.spots["west side 1"].at, "goal": p.spots["roof 2 %d" % n].at if p.spots.has("roof 2 %d" % n) else p.spots["roof 2 2"].at, "houses": sides, "long": long}


## From one roof to the next one: over a plank or up a few steps.
func _over_roofs(u: Dictionary, v: Dictionary, s: int, way: Array, e: float) -> void:
	var a := "roof %d %d" % [s + 1, way[0] + 1]
	var b: String = p.spot("roof %d %d" % [s + 1, way[1] + 1], v.mid + Vector3(0, v.roof, 0), 2.0)
	if not p.spots.has(a):
		return
	var to := signf(v.z - u.z)
	var x: float = u.mid.x + e * (-2.2 if mini(way[0], way[1]) % 2 == 0 else (4.6 if u.alley + v.alley > 3 else 3.0))  # the two ways of a roof keep apart
	var zu: float = u.z + u.wide if to > 0 else u.z
	var zv: float = v.z if to > 0 else v.z + v.wide
	var low: Dictionary = u if u.roof < v.roof else v
	var hi: Dictionary = v if u.roof < v.roof else u
	var zl: float = zu if low == u else zv
	var zh: float = zv if low == u else zu
	var d := signf(zh - zl) if absf(zh - zl) > 0.05 else (to if low == u else -to)
	var rise: float = hi.roof - low.roof
	var sa: String
	var sb: String
	if rise < 0.1:
		p.box(Vector3(x, u.roof - 0.02, (zu + zv) / 2), Vector3(2.0, 0.1, absf(zu - zv) + 1.6), "old wood planks")
		sa = p.spot(a + " to %d" % (way[1] + 1), Vector3(x, u.roof, zu - to * 1.0), 1.0)
		sb = p.spot(b + " from %d" % (way[0] + 1), Vector3(x, v.roof, zv + to * 1.0), 1.0)
	else:
		var foot := Vector3(x, low.roof, zl - d * 5.4)
		var head := Vector3(x, hi.roof + 0.02, zh + d * 0.02)
		p.stairs(foot, head, 1.8, "old wood planks", {"solid": false, "rail": "both"})
		var f: String = p.spot("steps %d %d foot" % [s + 1, mini(way[0], way[1]) + 1], foot - Vector3(0, 0, d * 0.7), 1.0)
		var g: String = p.spot("steps %d %d head" % [s + 1, mini(way[0], way[1]) + 1], head + Vector3(0, 0, d * 1.0), 1.0)
		sa = f if low == u else g
		sb = g if low == u else f
	p.road(a, sa)
	p.road(sa, sb)
	p.road(sb, b)


## One house of a street: shop windows below, windows above, a ledge at each storey, a flat roof with a low wall that is open where ways lead over.
func _front(b: Dictionary, face: float, e: float, h: float, wall_: String, number: int) -> void:
	var deep := 12.0
	var high: float = b.storeys * h + 0.12
	var lit: Material = p.glow(Color(1.0, 0.82, 0.55), 0.9)
	var dark := "marble *#20262e"
	var c: Vector3 = b.mid
	p.block(Vector3(c.x, -0.4, c.z), Vector3(deep, high + 0.4, b.wide))
	var x0 := face
	var x1 := face + e * deep
	var z0: float = b.z
	var z1: float = b.z + b.wide
	p.quad("concrete #a29d92", Vector3(minf(x0, x1), high, z1), Vector3(maxf(x0, x1), high, z1), Vector3(maxf(x0, x1), high, z0), Vector3(minf(x0, x1), high, z0))
	# the four sides, with recessed windows on front and back
	var was: Transform3D = p.frame
	for side in 4:
		var long: float = b.wide if side < 2 else deep
		var turn: float = [e * PI / 2 + PI, e * PI / 2, 0.0, PI][side]
		var o: Vector3 = [Vector3(x0, 0, c.z), Vector3(x1, 0, c.z), Vector3(c.x, 0, z1), Vector3(c.x, 0, z0)][side]
		p.frame = was * Transform3D(Basis(Vector3.UP, turn), o)  # +z out of the house
		var cols := maxi(1, roundi(long / 2.6)) if side < 2 else maxi(1, roundi(long / 4.0))
		for k in b.storeys:
			var y0: float = k * h + (0.12 if k else -0.4)
			var y1: float = (k + 1) * h + 0.12
			for i in cols:
				var a := -long / 2 + long * i / cols
				var z := -long / 2 + long * (i + 1) / cols
				var shop: bool = k == 0 and side == 0
				var door: bool = shop and i == cols / 2
				var ww := (z - a) * (0.78 if shop else 0.46)
				var m := (a + z) / 2
				var w0 := m - ww / 2
				var w1 := m + ww / 2
				var s0: float = 0.12 if door else (k * h + (0.75 if shop else 1.05))
				var s1: float = k * h + (2.75 if shop else 2.6)
				if door:
					w0 = m - 0.65
					w1 = m + 0.65
					s1 = 2.4
				if side >= 2 and (i + k + number) % 3 != 0:
					p.quad(wall_, Vector3(a, y0, 0), Vector3(z, y0, 0), Vector3(z, y1, 0), Vector3(a, y1, 0))
					continue
				p.quad(wall_, Vector3(a, y0, 0), Vector3(w0, y0, 0), Vector3(w0, y1, 0), Vector3(a, y1, 0))
				p.quad(wall_, Vector3(w1, y0, 0), Vector3(z, y0, 0), Vector3(z, y1, 0), Vector3(w1, y1, 0))
				p.quad(wall_, Vector3(w0, s1, 0), Vector3(w1, s1, 0), Vector3(w1, y1, 0), Vector3(w0, y1, 0))
				p.quad(wall_, Vector3(w0, y0, 0), Vector3(w1, y0, 0), Vector3(w1, s0, 0), Vector3(w0, s0, 0))
				var t := -0.22
				var trim := "plaster #ddd6c8" if number % 2 == 0 else "planks *#6a7a70"
				p.quad(trim, Vector3(w0, s0, 0), Vector3(w0, s0, t), Vector3(w0, s1, t), Vector3(w0, s1, 0), 0.8, 0.8)
				p.quad(trim, Vector3(w1, s0, t), Vector3(w1, s0, 0), Vector3(w1, s1, 0), Vector3(w1, s1, t), 0.8, 0.8)
				p.quad(trim, Vector3(w0, s0, 0), Vector3(w1, s0, 0), Vector3(w1, s0, t), Vector3(w0, s0, t))
				p.quad(trim, Vector3(w0, s1, t), Vector3(w1, s1, t), Vector3(w1, s1, 0), Vector3(w0, s1, 0), 0.6, 0.6)
				var bright: bool = hash(number * 131 + k * 17 + i * 7 + side) % 5 < 2
				p.quad("planks *#5a3a2a" if door else (lit if bright else dark), Vector3(w0, s0, t), Vector3(w1, s0, t), Vector3(w1, s1, t), Vector3(w0, s1, t))
				if not door:
					p.box(Vector3(m, s0, t + 0.03), Vector3(0.07, s1 - s0, 0.06), trim, 0.0, "tb", false)
					p.box(Vector3(m, (s0 + s1) / 2, t + 0.03), Vector3(ww, 0.07, 0.06), trim, 0.0, "lr", false)
					p.box(Vector3(m, s0 - 0.12, 0.08), Vector3(ww + 0.3, 0.12, 0.2), trim, 0.0, "", false)
				if shop and not door and number % 3 != 1:  # an awning
					var tone: String = "fabric #" + [Color(0.7, 0.15, 0.12), Color(0.12, 0.35, 0.5), Color(0.15, 0.45, 0.25), Color(0.75, 0.55, 0.12)][number % 4].to_html(false)
					p.quad(tone, Vector3(w0 - 0.1, 2.5, 1.1), Vector3(w1 + 0.1, 2.5, 1.1), Vector3(w1 + 0.1, 2.95, 0.02), Vector3(w0 - 0.1, 2.95, 0.02))
					p.quad(tone, Vector3(w0 - 0.1, 2.3, 1.1), Vector3(w1 + 0.1, 2.3, 1.1), Vector3(w1 + 0.1, 2.5, 1.1), Vector3(w0 - 0.1, 2.5, 1.1))
					p.quad(tone, Vector3(w1 + 0.1, 2.5, 1.1), Vector3(w0 - 0.1, 2.5, 1.1), Vector3(w0 - 0.1, 2.95, 0.02), Vector3(w1 + 0.1, 2.95, 0.02), 0.6, 0.6)
			if side < 2 or k == b.storeys - 1:
				p.box(Vector3(0, y1 - 0.22, 0.07), Vector3(long + 0.1, 0.22, 0.18), "plaster #ddd6c8", 0.0, "", false)
		# the low wall of the roof, open where neighbours touch
		if side < 2:
			p.box(Vector3(0, high, -0.12), Vector3(long, 0.8, 0.24), wall_, 0.0, "b")
		p.frame = was
	for q in [[["air conditioner", "ac unit"], 1.0, 1.0], [["water tower", "antenna", "vent"], 2.4, -1.0]]:
		var one: Dictionary = p.find(q[0])
		if one and maxf(p.size_of(one, q[1]).x, p.size_of(one, q[1]).z) < 2.4:
			p.prop(one, Vector3(c.x - e * 4.5, high, c.z + q[2] * (b.wide / 2 - 1.8)), r.randi_range(0, 3) * PI / 2, q[1])
	p.mark("shop", Vector3(face - e * 1.0, 0.12, c.z), -e * PI / 2, "house %d" % (number + 1))
	p.mark("roof", Vector3(c.x, high, c.z), 0.0, "house %d" % (number + 1))


## A quay, piers on posts out into the sea, warehouses one can enter, ships, a crane, a lighthouse to climb. o: {"piers": 3, "land": colours, "look"}
func harbour(o := {}) -> Dictionary:
	var n: int = o.get("piers", 3)
	var hill := FastNoiseLite.new()
	hill.seed = r.randi() % 100000
	hill.frequency = 0.02
	var quay := 1.5
	var land = p.Land.new(p, {"wide": 180.0, "deep": 180.0, "height": func(x: float, z: float) -> float:
		if z > 0:
			return -5.0 - hill.get_noise_2d(x, z)
		return quay - 0.03 + smoothstep(-34.0, -75.0, z) * (7.0 + 9.0 * hill.get_noise_2d(x, z))})
	land.sea(0.0)
	var span := 46.0
	land.claim(0, -14, 52.0)
	var way := [Vector2(-8, -31), Vector2(r.randf_range(-24, -4), -48), Vector2(r.randf_range(-30, 30), -66), Vector2(r.randf_range(-40, 40), -84)]
	land.path(way, "behind the harbour", "far road", 4.0)
	land.raise(o.get("land", _pick(["green", "autumn"])))
	# the quay: a wall of big stones, a paved top, steps down to the water
	p.box(Vector3(0, -6, -15.5), Vector3(span * 2, 6 + quay, 31), "castle wall", 0.0, "bt")
	p.box(Vector3(0, quay - 0.02, -15.5), Vector3(span * 2 + 0.3, 0.05, 31.3), "cobblestones", 0.0, "b")
	p.box(Vector3(0, quay - 0.3, 0.15), Vector3(span * 2 + 0.4, 0.36, 0.9), "granite", 0.0, "b")
	var line := []
	for i in 7:
		line.append(p.spot("quay %d" % (i + 1), Vector3(-span + 5 + i * (span * 2 - 10) / 6.0, quay + 0.04, -4.0), 1.8))
		if i:
			p.road(line[i - 1], line[i])
	for i in 6:
		p.lamp_post(Vector3(-span + 9 + i * 15.0, quay + 0.03, -7.2), 4.0, Color(1, 0.82, 0.55))
	# piers
	var goal := Vector3.ZERO
	var piers := []
	for i in n:
		var x := -span + 14 + i * (span * 2 - 28.0) / maxi(1, n - 1) + r.randf_range(-2, 2)
		var long := r.randf_range(24, 38)
		var y := 1.05
		piers.append(x)
		p.stairs(Vector3(x, y, 1.9), Vector3(x, quay, 0.55), 3.0, "old wood planks", {"solid": false})
		var arm := r.randf() < 0.7
		_pier(Vector3(x, y, 1.8), Vector3(x, y, 1.8 + long), 3.2, 3.6 if arm else 0.0)
		var a: String = p.spot("pier %d" % (i + 1), Vector3(x, y, 3.2), 1.3)
		var top: String = p.spot("pier %d top" % (i + 1), Vector3(x, quay + 0.04, -0.6), 1.2)
		var near := 0
		for k in line.size():
			if absf(p.spots[line[k]].at.x - x) < absf(p.spots[line[near]].at.x - x):
				near = k
		p.road(line[near], top)
		p.road(top, a)
		var mid: String = p.spot("pier %d middle" % (i + 1), Vector3(x, y, 1.8 + long / 2), 1.3)
		var end: String = p.spot("pier %d end" % (i + 1), Vector3(x, y, 0.6 + long), 1.3)
		p.road(a, mid)
		p.road(mid, end)
		goal = p.spots[end].at
		p.mark("pier end", goal, 0.0, "pier %d" % (i + 1))
		var side := 1.0 if r.randf() < 0.5 else -1.0
		if arm:
			_pier(Vector3(x + side * 1.6, y, 0.3 + long), Vector3(x + side * 11, y, 0.3 + long), 3.0)
			p.road(end, p.spot("pier %d arm" % (i + 1), Vector3(x + side * 10, y, 0.3 + long), 1.3))
			p.mark("pier end", Vector3(x + side * 10, y, 0.3 + long), 0.0, "pier %d arm" % (i + 1))
		var ship: Dictionary = p.find(["sailing ship", "pirate ship", "ship", "boat"])
		if ship:
			var size: Vector3 = p.size_of(ship, 0.0)
			var tall := clampf(size.y, 3.0, 14.0)
			size = p.size_of(ship, tall)
			var flat := maxf(size.x, size.z) > 2 * size.y
			p.prop(ship, Vector3(x - side * (2.6 + minf(size.x, size.z) / 2), -0.7 if not flat else -0.35, maxf(6 + long * 0.45, maxf(size.x, size.z) / 2 + 2.6)), 0.0 if size.z > size.x else PI / 2, tall)
		p.prop(["rowing boat", "small boat", "boat"], Vector3(x + side * 3.2, -0.25, 7.0), r.randf_range(-0.2, 0.2), 0.9)
		for k in 4:
			var one: Dictionary = p.find(_pick([["barrel"], ["crate"], ["fish crate", "crate"], ["bucket", "barrel"]]))
			if one and maxf(p.size_of(one, 0.75).x, p.size_of(one, 0.75).z) < 1.1:
				p.prop(one, Vector3(x + (1.1 if k % 2 else -1.1), y, 7.0 + k * long / 5.0), r.randf() * TAU, 0.75)
	for i in 10:
		var x := -span + 4 + i * (span * 2 - 8) / 9.0
		if piers.all(func(v): return absf(v - x) > 2.4):
			p.turned(Vector3(x, quay + 0.03, -0.7), [[0.2, 0.0], [0.16, 0.3], [0.26, 0.4], [0.24, 0.52]], "rusty metal", 10)
	# warehouses
	var halls := []
	var free := [-34.0, -8.0 + 21.0, 34.0]
	for i in 2:
		var name_ := "warehouse %d " % (i + 1)
		var plan = p.Plan.new(p, {"cell": 2.0, "high": 5.2, "thick": 0.4, "title": name_})
		var w := 7
		var rows := ["aaaaabb", "aaaaabb", "aaaaabb", "aaaaacc", "aaaaacc"]
		if r.randf() < 0.5:
			rows = rows.map(func(s): return s.reverse())
		plan.draw([rows], {"a": "cargo", "b": "office", "c": "store"}, ["a-b door", "a-c arch", "a-. arch south"])
		var was: Transform3D = p.frame
		var x: float = [-30.0, 14.0][i] + r.randf_range(-2, 2)
		p.frame = was * Transform3D(Basis(), Vector3(x, quay + 0.05, -24.0))
		var l := _look({"wall": "planks", "outside": _pick(["red brick wall", "planks", "corrugated metal"]), "floor": "concrete", "ceil": "planks", "trim": "old wood planks", "beams": "old wood planks", "light": "lamp", "windows": 0.3, "window": Vector2(1.2, 1.1), "sill": 2.6, "arches": false, "skirt": 0.3}, o)
		plan.raise(l)
		p.roof(Rect2(0, 0, w * 2.0, 10.0), 5.2, "gable", _pick(["corrugated metal", "roof tiles"]), l.outside, 0.6, 0.55)
		p.frame = was
		var door: String = name_ + "outside " + name_ + "cargo"
		var best := 0
		for k in line.size():
			if absf(p.spots[line[k]].at.x - p.spots[door].at.x) < absf(p.spots[line[best]].at.x - p.spots[door].at.x):
				best = k
		p.road(door, line[best])
		halls.append(plan)
	# a crane
	var cx := r.randf_range(-span + 6, span - 6)
	for tries in 40:
		if piers.all(func(v): return absf(v - cx) > 5.0):
			break
		cx = r.randf_range(-span + 6, span - 6)
	p.box(Vector3(cx, quay, -1.9), Vector3(1.6, 0.5, 1.6), "rusty metal")
	p.beam(Vector3(cx, quay, -1.9), Vector3(cx, quay + 7.5, -1.9), 0.45, 0.45, "rusty metal", true)
	p.beam(Vector3(cx, quay + 7.2, -5.0), Vector3(cx, quay + 9.0, 7.5), 0.35, 0.35, "rusty metal")
	p.beam(Vector3(cx, quay + 5.0, -1.9), Vector3(cx, quay + 8.2, 2.4), 0.18, 0.18, "rusty metal")
	p.beam(Vector3(cx, quay + 8.9, 7.0), Vector3(cx, quay + 3.0, 7.0), 0.05, 0.05, "rusty metal")
	p.prop(["crate"], Vector3(cx, quay + 1.9, 7.0), 0.4, 1.1)
	p.mark("crane", Vector3(cx, quay + 3.0, 7.0), 0.0, "crane")
	# the lighthouse on its own rock
	var lx := span - 5.0 if r.randf() < 0.5 else -span + 5.0
	var foot := Vector3(lx, quay + 0.1, -26.0)
	var light := tower(foot, {"radius": 3.4, "storeys": 3, "high": 4.5, "title": "lighthouse ", "gates": {0: 0.0}, "look": {"wall": "plaster #ece6da", "outside": "plaster #f0ece2", "trim": "red brick wall", "floor": "stone tiles", "stairs": "stone tiles", "rail": "metal"}})
	p.road("lighthouse gate 0", line[6 if lx > 0 else 0])
	var lamp_at := foot + Vector3(0, 13.5 + 1.0, 0)
	p.turned(lamp_at, [[0.95, 0.0], [0.95, 0.2], [0.75, 0.25], [0.75, 1.6]], p.glow(Color(1.0, 0.9, 0.6), 3.0), 12, false, false)
	p.turned(lamp_at + Vector3(0, 1.6, 0), [[1.3, 0.0], [0.05, 1.0]], "red brick wall", 12, false)
	p.lamp(lamp_at + Vector3(0, 1, 0), Color(1, 0.9, 0.6), 5.0, 22.0)
	p.road("behind the harbour", p.spot("behind the quay", Vector3(-8, quay + 0.05, -27.0), 1.5))
	p.road("behind the quay", p.spot("quay back", Vector3(-8, quay + 0.05, -13.0), 1.5))
	p.road("quay back", line[2])
	# goods beside the ways
	for i in 16:
		var at := Vector3(r.randf_range(-span + 3, span - 3), quay + 0.03, r.randf_range(-12.5, -6.4))
		var one: Dictionary = p.find(_pick([["crates stacked", "crate"], ["barrel"], ["crate"], ["sack", "barrel"], ["anchor", "crate"], ["net", "barrel"]]))
		var tall := r.randf_range(0.9, 1.5)
		if one and p.off_roads(at, Vector2(p.size_of(one, tall).x, p.size_of(one, tall).z).length() / 2 + 0.7):
			p.prop(one, at, r.randf() * TAU, tall)
	land.scatter(["tree"], 700, {"tall": Vector2(4, 9), "woods": 0.5})
	land.scatter(["rock"], 160, {"tall": Vector2(0.5, 2.4), "solid": "box", "steep": 60.0})
	land.grass(20000)
	return {"land": land, "start": p.spots["far road"].at, "goal": light.goal, "halls": halls}


## free: so many metres at its end have no tall posts
func _pier(a: Vector3, b: Vector3, wide: float, free := 0.0) -> void:
	var d := (b - a).normalized()
	var long := a.distance_to(b)
	var yaw := atan2(d.x, d.z)
	p.box((a + b) / 2 - Vector3(0, 0.22, 0), Vector3(wide, 0.22, long), "old wood planks", yaw, "b")
	var side := d.cross(Vector3.UP)
	for i in int(long / 3.6) + 1:
		for e in [-1.0, 1.0]:
			var q: Vector3 = a + d * minf(i * 3.6 + 0.4, long - 0.3) + side * e * (wide / 2 - 0.12)
			var tall: bool = i % 2 == 0 and i * 3.6 + 0.4 < long - free
			p.turned(q - Vector3(0, 7, 0), [[0.17, 0.0], [0.17, 7.55 if tall else 6.8]], "wood", 7, tall)


## A works hall: machines between iron pillars, a gallery and catwalks above, an engine room, stores, offices, a yard outside with containers and chimneys above.
## o: as the others: "look", "uses"
func factory(o := {}) -> Dictionary:
	var plan = p.Plan.new(p, {"cell": 3.0, "high": 4.4, "thick": 0.4})
	var low := ["ooohhhhhhhh", "ooohhhhhhhh", "ooohhhhhhhs", "mmmhhhhhhhs", "mmmhhhhhhhs", "mmmhhhhhhhs", "ccccbbbbwww", "ccccbbbbwww", "ccccbbbbwww"]
	var up := ["qqqgggggggg", "qqqgggggggg", "qqq........", "kkk........", "kkk........", "kkk........"]
	if r.randf() < 0.5:
		low = low.map(func(t): return t.reverse())
		up = up.map(func(t): return t.reverse())
	plan.draw([low, up], {"o": "office", "h": ["machine hall", 2], "s": ["stairs", "north", "straight"], "m": "workshop", "c": "cargo", "b": "engine room", "w": "store", "g": "gallery", "q": "office", "k": "store"},
		["h-o door", "h-m arch", "m-c door", "c-b arch", "b-w door", "h-b arch", "h-w door", "h-s arch", "s-g arch", "c-. arch south", "g-h rail", "q-g arch", "q-k door"], "c", "k")
	var l := _look({"wall": "red brick wall", "outside": _pick(["red brick wall", "concrete", "corrugated metal"]), "floor": "concrete", "ceil": "corrugated metal #9aa0a0", "trim": _pick(["rusty metal", "metal #4d5a66", "metal #7c5a36"]), "stairs": "metal grate", "rail": _pick(["rusty metal", "metal #c89a2c"]), "beams": "metal #56606a", "pillar": _pick(["rusty metal", "metal #56606a"]), "round": 0, "light": "lamp", "tone": Color(1.0, 0.9, 0.7), "arches": false, "windows": 0.4, "window": Vector2(1.8, 1.6), "sill": 1.9, "skirt": 0.25}, o)
	var w := 33.0
	var d := 27.0
	var land = p.Land.new(p, {"wide": 120.0, "deep": 120.0, "kind": "meadow", "high": 4.0})
	land.level(0, 0, 30.0, 0.0, 12.0)
	land.claim(0, 0, 27.0)
	var door: Vector2i = plan.links.filter(func(k): return k.b < 0)[0].cell
	var x: float = (door.x + 0.5) * plan.cell - w / 2
	land.path([Vector2(x, d / 2 + 1.3), Vector2(x, 24), Vector2(x * 0.5 + 6, 38), Vector2(r.randf_range(-20, 20), 56)], "outside cargo", "road", 5.0)
	land.raise(o.get("land", _pick(["autumn", "desert", "green"])))
	var was: Transform3D = p.frame
	p.box(Vector3(0, -0.4, 3), Vector3(w + 12, 0.42, d + 14), "concrete")
	p.frame = was * Transform3D(Basis(), Vector3(-w / 2, 0.04, -d / 2))
	plan.raise(l)
	p.roof(Rect2(0, 0, w, 18), 8.8, "gable", "corrugated metal", l.outside, 0.5, 0.4)
	p.roof(Rect2(0, 18, w, 9), 4.4, "flat", "concrete #a29d92", l.outside)
	p.frame = was
	for e in [-1.0, 1.0]:  # chimneys
		p.turned(Vector3(e * 11, 4.4, 9.0), [[0.9, 0.0], [0.65, 9.5], [0.75, 9.6], [0.75, 10.1]], "red brick wall", 14)
	for i in 12:
		var at := Vector2(r.randf_range(-20, 20), r.randf_range(d / 2 + 1.5, d / 2 + 7))
		if absf(at.x - x) > 4.0:
			p.prop(_pick([["container"], ["crate long", "crate"], ["barrel"], ["pallet", "crate"]]), Vector3(at.x, 0.02, at.y), r.randi_range(0, 3) * PI / 2, r.randf_range(1.0, 2.0))
	p.fence([Vector3(-22, 0, -20), Vector3(-22, 0, 23), Vector3(x - 3.5, 0, 23)], "iron", land)
	p.fence([Vector3(x + 3.5, 0, 23), Vector3(22, 0, 23), Vector3(22, 0, -20)], "iron", land)
	land.scatter(["tree"], 400, {"tall": Vector2(4, 9), "woods": 0.5})
	land.scatter(["rock"], 60, {"tall": Vector2(0.4, 1.4), "solid": "box"})
	land.grass(18000)
	return {"plan": plan, "land": land, "start": p.spots["road"].at, "goal": plan.rooms[plan.last].hub}
