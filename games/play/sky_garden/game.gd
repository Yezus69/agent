extends "res://yard/game.gd"
## THE SKY GARDEN. Floating islands in a wide sky. From the lowest island up to the big garden island, out on three branches for the three
## wind seals (one needs a glider found on another, one needs a great bird that wants a hot stew), then up the risen stair to the storm bird.

const Hero := preload("res://play/sky_garden/hero.gd")
const Kit := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Look := preload("res://kit/look.gd")
const Items := preload("res://kit/items.gd")
const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Place := preload("res://kit/place.gd")
const Foe := preload("res://kit/foe.gd")
const Isles := preload("res://play/sky_garden/isles.gd")
const Ways := preload("res://play/sky_garden/ways.gd")
const Nest := preload("res://play/sky_garden/nest.gd")
const Storm := preload("res://play/sky_garden/storm.gd")
const Garden := preload("res://play/sky_garden/garden.gd")
const UP := Vector3.UP

const MOVES := {"bottom_costs": 0.25, "holds": {}, "dead": 1.1, "wall_slide": 0.0, "wall_jump": false, "tall": 1.5}
const SEALS := {"G": Color("4fd06a"), "W": Color("58c8f0"), "B": Color("ffb03a")}
const HEROES := ["adventurers_2.0/rogue", "adventurers_2.0/ranger", "adventurers_2.0/rogue_hooded", "adventurers_1.0/rogue"]

var r: RandomNumberGenerator
var place: Place
var isles: Isles
var hero
var cam
var hud
var t := 0.0
var flip := 1.0
var hearts := 4
var all := []  # every island in the order it was laid
var by := {}  # name -> island
var ways := []
var columns := []  # rising wind: {"at", "radius", "top", "up"}
var floors := []  # [x, z, y] of all tops
var nest
var storm
var stair
var turner
var berries := 0
var seals := []  # letters of those in the bag
var set_ := 0  # those in the arch
var gate_open := false
var won := false
var riding = null
var order := []  # the way round this layout suggests
var task := ""
var chest
var chest_isle
var bush_isle
var arch: Node3D
var arch_at := Vector3.ZERO
var bushes := []
var seal_nodes := {}
var crank_paid := false
var drums := []  # pieces of columns on the temple island
var paid := 0  # hearts bought with coins
var start_face := 0.0
var tick := 0
var dice := 0  # this layout's own number


func about() -> Dictionary:
	return {
		"title": "The Sky Garden",
		"manual": "You are a young cloud gardener. The storm bird in the temple tower keeps the wind to itself. Find the three wind seals, set them into the stone arch on the big island, climb the stair that rises and bring the storm bird down: when a ring of light follows you, stand beside a copper rod, the lightning runs back into the bird. Then strike it. Jump twice for far gaps. A chest somewhere holds a glider: with it, press jump a third time in the air, and rising wind carries you. The great bird carries you too, if you cook it a stew of sky berries: wood on the hearth, the pot from the cupboard, three berries, light it, stir it, take it off in time and pour it into a bowl on its table. Falling costs a heart. Camp stones remember you.",
		"buttons": {"a": "jump, again in the air: jump once more, with the glider: open it", "b": "strike, throw what you carry", "x": "use, pick up, put down, climb on", "zl": "crouch, in the air: pound down"},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 9,
	}


# ---- laying it out ---------------------------------------------------------------------------------------------------------------
func build(chance: RandomNumberGenerator) -> void:
	r = chance
	var hard := Yard.hard
	hearts = 5 if hard < 0.25 else 4 if hard < 0.7 else 3
	Items.start(r, "toon")
	place = Place.new()
	add_child(place)
	place.start(r, {"style": "toon"})
	var looks: String = ["meadow", "autumn", "blossom", "frost"][r.randi() % 4]
	isles = Isles.new(place, r, looks)
	flip = 1.0 if r.randf() < 0.5 else -1.0
	var plan := {}
	for n in 400:
		plan = _draft(hard)
		if plan.ok:
			break
	if not plan.ok:
		push_error("no fair layout found " + str(reasons))
	_raise(plan)
	_folk(plan)
	hero = Hero.new("platformer", MOVES.merged({"model": HEROES[r.randi() % HEROES.size()], "bottom_costs": 1.0 / hearts, "run": 6.5}, true))
	hero.g = self
	var first = by.start
	var to: Vector3 = (by.m1 if by.has("m1") else by.hub).at - first.at
	start_face = atan2(-to.x, -to.z)
	hero.position = first.on(-Vector3(to.x, 0, to.z).normalized() * 2.0) + UP * 0.05
	hero.rotation.y = start_face  # the kit takes its first facing, and the camera its first view, from here
	add_child(hero)
	hero.checkpoint = hero.position
	hero.checkpoint_face = start_face
	hero.firm = hero.position
	cam = Cam.new(hero, {"distance": 6.2, "height": 0.9, "tilt": -0.24, "fov": 68.0, "drift": 0.9})
	add_child(cam)
	_dress(looks)
	place.done()
	hud = Hud.new("hearts", {"hearts": hearts, "bag": ["coin"], "compass": false})
	add_child(hud)
	hud.count("cherry", 0, 3)
	hud.count("leaf-swirl", 0, 3)
	hud.title("The Sky Garden", "Three wind seals. One storm bird.", "Press A")
	dice = hash([by.temple.at, by.hub.r, looks])
	process_physics_priority = -2


## A layout: islands and ways, by chance. {"ok"}: nothing stands in the way of anything else.
func _draft(hard: float) -> Dictionary:
	var p := {"ok": false, "isles": [], "ways": []}
	var base := r.randf() * TAU
	var m := flip
	var hub := Isles.Isle.new("hub", Vector3.ZERO, r.randf_range(12.5, 14.5), r)
	hub.root = 1.0
	p.isles.append(hub)
	var temple_slot := 2 if r.randf() < 0.5 else 3
	var slots := [1, 2, 3, 4].filter(func(k): return k != temple_slot)
	for i in 3:  # shuffled by our own chance
		var j := r.randi() % 3
		var x = slots[i]
		slots[i] = slots[j]
		slots[j] = x
	var way := func(k: float) -> Vector3:
		var a := base + m * TAU * k / 5.0
		return Vector3(sin(a), 0, cos(a))
	p.dirs = {"start": way.call(0.0), "temple": way.call(temple_slot + r.randf_range(-0.08, 0.08)), "G": way.call(slots[0]), "W": way.call(slots[1]), "B": way.call(slots[2])}
	# the first stretch, from the big island backwards
	var early := ["stones", "bridge", "mover", "stones", "shroom", "board"]
	var one := _pick(early, [])
	var two := _pick(early, [one])
	var o2 := Ways.plan(two, r, hard)
	var o1 := Ways.plan(one, r, hard)
	o2.rise = maxf(o2.rise, 0.8)
	o1.rise = maxf(o1.rise, 0.6)
	o1.ram = false
	o2.ram = o2.kind == "bridge" and hard > 0.5
	var d: Vector3 = p.dirs.start
	var long_ := 2 if hard < 0.35 else 3  # a small child walks shorter branches
	if long_ == 2:
		_before(p, hub, d, o2, "start", r.randf_range(7.0, 8.0))
	else:
		var m1 := _before(p, hub, d, o2, "m1", r.randf_range(4.6, 5.8))
		_before(p, m1, d.rotated(UP, r.randf_range(-0.6, 0.6)), o1, "start", r.randf_range(7.0, 8.0))
	# the glider's branch
	var pool := ["crumble", "mover", "board", "rope", "shroom", "ferry", "wheel", "stones", "bridge"]
	var used := []
	var a := hub
	d = p.dirs.G
	var bend := 0.5 if r.randf() < 0.5 else -0.5
	p.last = "g%d" % long_
	for k in long_:
		var lack: float = 3.4 - a.at.y  # the last island must lie high enough for the rope home
		var kind := "bridge" if k == long_ - 2 else _pick(pool, used + ["bridge"] + (["rope"] if k == long_ - 1 and lack > 0.3 else []))
		used.append(kind)
		var o := Ways.plan(kind, r, hard)
		if kind == "bridge":
			o.rise = maxf(o.rise, 1.0)
		if k == long_ - 1:
			o.rise = maxf(o.rise, lack)
		a = _after(p, a, d, o, "g%d" % (k + 1), r.randf_range(6.2, 7.4) if k == long_ - 1 else r.randf_range(4.8, 6.0))
		d = d.rotated(UP, bend * (r.randf_range(0.5, 1.1) if long_ == 3 else r.randf_range(2.0, 2.7)))
	# the wind's branch
	a = hub
	d = p.dirs.W
	bend = 0.5 if r.randf() < 0.5 else -0.5
	var list := ["wind", "turner", _pick(pool, used + ["bridge"])]
	if r.randf() < 0.5:
		list = ["wind", list[2], "turner"]
	if long_ == 2:
		list = ["wind", "turner"]
	p.last_w = "w%d" % list.size()
	for k in list.size():
		var o := Ways.plan(list[k], r, hard)
		a = _after(p, a, d, o, "w%d" % (k + 1), r.randf_range(6.0, 7.2) if k == list.size() - 1 else r.randf_range(5.0, 6.2))
		d = d.rotated(UP, bend * (r.randf_range(0.4, 0.9) if long_ == 3 else r.randf_range(2.0, 2.7)))
	# the bird's rock, far out
	d = p.dirs.B
	var far := Isles.Isle.new("b1", Vector3.ZERO, r.randf_range(6.0, 7.0), r)
	far.at = d * (r.randf_range(66.0, 76.0) if long_ == 3 else r.randf_range(54.0, 60.0)) + UP * r.randf_range(8.0, 13.0)
	p.isles.append(far)
	# berries: a side island, or on the way to the glider
	p.berries = "g1"
	if r.randf() < 0.6 and long_ == 3:
		var side: float = [0.5, 1.5, 2.5, 3.5, 4.5][r.randi() % 5]
		var kind := _pick(["stones", "crumble", "board", "mover"], used)
		var o := Ways.plan(kind, r, hard)
		_after(p, hub, way.call(side), o, "orchard", r.randf_range(4.4, 5.4))
		p.berries = "orchard"
		p.side = side
	# the temple
	var os := Ways.plan("stair", r, hard)
	var temple := _after(p, hub, p.dirs.temple, os, "temple", 15.0)
	temple.bare = 1.0
	temple.root = 0.9
	p.ok = _fair(p)
	return p


func _pick(pool: Array, not_: Array) -> String:
	var some := pool.filter(func(k): return k not in not_)
	return some[r.randi() % some.size()]


func _after(p: Dictionary, a, way: Vector3, o: Dictionary, name_: String, radius: float) -> Isles.Isle:
	var b := Isles.Isle.new(name_, Vector3.ZERO, radius, r)
	b.at = a.at + way * (a.edge(atan2(way.x, way.z)) + o.long + b.edge(atan2(-way.x, -way.z))) + UP * o.rise
	p.isles.append(b)
	p.ways.append([a, b, o])
	return b


func _before(p: Dictionary, b, way: Vector3, o: Dictionary, name_: String, radius: float) -> Isles.Isle:
	var a := Isles.Isle.new(name_, Vector3.ZERO, radius, r)
	a.at = b.at + way * (b.edge(atan2(way.x, way.z)) + o.long + a.edge(atan2(-way.x, -way.z))) - UP * o.rise
	p.isles.append(a)
	p.ways.append([a, b, o])
	return a


func _fair(p: Dictionary) -> bool:
	var list: Array = p.isles
	for i in list.size():
		for j in i:
			var a = list[i]
			var b = list[j]
			var l := Vector2(a.at.x - b.at.x, a.at.z - b.at.z).length()
			if l < 1.2 * (a.r + b.r) + 4.0:
				return no(0)
	for w in p.ways:
		for x in list:
			if x != w[0] and x != w[1] and _beside(x, w[0].at, w[1].at, 5.0):
				return no(1)
		for v in p.ways:  # two ways may not cross
			if v != w and v[0] != w[0] and v[0] != w[1] and v[1] != w[0] and v[1] != w[1]:
				if Geometry2D.segment_intersects_segment(Vector2(w[0].at.x, w[0].at.z), Vector2(w[1].at.x, w[1].at.z), Vector2(v[0].at.x, v[0].at.z), Vector2(v[1].at.x, v[1].at.z)) != null:
					return no(2)
	var names := {}
	for x in list:
		names[x.name] = x
	for k in [p.last, p.last_w]:  # the rope home has to run down, and clear of everything
		var e = names[k]
		if e.at.y < 3.2:
			return no(3)
		var flat := Vector3(e.at.x, 0, e.at.z)
		var from: Vector3 = e.at - flat.normalized() * e.r
		var to: Vector3 = flat.normalized() * 11.0
		for v in p.ways:
			if v[0] != e and v[1] != e and v[0].name != "hub" and v[1].name != "hub":
				if Geometry2D.segment_intersects_segment(Vector2(from.x, from.z), Vector2(to.x, to.z), Vector2(v[0].at.x, v[0].at.z), Vector2(v[1].at.x, v[1].at.z)) != null:
					return no(5)
		for x in list:
			if x.name in [k, "hub"]:
				continue
			var near: Vector3 = Geometry3D.get_closest_point_to_segment(Vector3(x.at.x, 0, x.at.z), Vector3(from.x, 0, from.z), Vector3(to.x, 0, to.z))
			if near.distance_to(Vector3(x.at.x, 0, x.at.z)) < x.r * 1.2 + 2.0:
				var s := near.distance_to(Vector3(from.x, 0, from.z)) / maxf(1.0, Vector3(from.x, 0, from.z).distance_to(Vector3(to.x, 0, to.z)))
				var y := lerpf(e.at.y, 0.0, s)
				if y < x.at.y + 9.0 and y > x.at.y - 2.0 * x.r:
					return no(4)
	return true


func _beside(x, a: Vector3, b: Vector3, more: float) -> bool:
	var q := Geometry2D.get_closest_point_to_segment(Vector2(x.at.x, x.at.z), Vector2(a.x, a.z), Vector2(b.x, b.z))
	return q.distance_to(Vector2(x.at.x, x.at.z)) < x.r * 1.25 + more


# ---- setting it up -----------------------------------------------------------------------------------------------------------------
func _raise(p: Dictionary) -> void:
	for i in p.isles:
		all.append(i)
		by[i.name] = i
		Yard.spot(i.name, i.at, 1.6)
		floors.append([i.at.x, i.at.z, i.at.y])
	storm = Storm.new()
	for w in p.ways:  # the ways first: they wear paths into the islands
		var n = Ways.make(self, w[0], w[1], w[2])
		ways.append(n)
		if w[2].kind == "stair":
			stair = n
		if w[2].kind == "wind":
			columns[-1].way = n
		if w[2].kind == "turner":
			turner = n
	_hub(p)
	_ends(p)
	Garden.start(self, by.start, by.m1.at if by.has("m1") else by.hub.at)
	add_child(storm)
	storm.lay(self, by.temple)
	_temple()
	for i in p.isles:
		isles.raise(i)
	for k in ["m1", "g1", "g2", "w1", "w2", "orchard"]:
		if by.has(k):
			Garden.loose(self, by[k], 1 + int(r.randf() < 0.5))
	for i in p.isles:
		if i.name == "temple":
			continue
		isles.plant(i, 5 if i.name == "hub" else 2 if i.r > 5.5 else 1, 4 if i.name == "hub" else 2, 1.0)
	order = ["G", "W", "B"] if r.randf() < 0.5 else ["G", "B", "W"]
	if p.berries == "orchard" and r.randf() < 0.5:
		order = ["B", "G", "W"]


## The big island: camp stone, kitchen, nest, arch.
func _hub(p: Dictionary) -> void:
	var hub = by.hub
	var free := [0.5, 1.5, 2.5, 3.5, 4.5].filter(func(k): return k != p.get("side", -1.0))
	var start_a := atan2(p.dirs.start.x, p.dirs.start.z)
	var at := func(k: float, l: float) -> Vector3:
		var a := start_a + flip * TAU * k / 5.0
		return hub.on(Vector3(sin(a), 0, cos(a)) * l)
	var k_nest: float = free.pop_at(r.randi() % free.size())
	var k_cook: float = free.pop_at(0)
	for f in free:  # the kitchen lies next to the nest
		if absf(f - k_nest) < absf(k_cook - k_nest):
			k_cook = f
	var kitchen: Vector3 = at.call(k_cook, hub.r * 0.60)
	var out: Vector3 = kitchen - hub.at
	nest = Nest.new()
	add_child(nest)
	nest.lay(self, hub, kitchen, atan2(-out.x, -out.z) + PI, at.call(k_nest, hub.r * 0.70), by.b1)
	Yard.spot("kitchen", hub.on((kitchen - hub.at) * 0.72), 1.5)
	for c in nest.closets:
		Yard.spot("sideboard" if c.low else "cupboard", c.stand(), 0.9)
		Yard.road("kitchen", "sideboard" if c.low else "cupboard", "walk")
	Yard.spot("nest", hub.on((nest.table.global_position - hub.at) * 0.7), 1.5)
	Yard.road("hub", "kitchen", "walk")
	Yard.road("hub", "nest", "walk")
	Yard.road("kitchen", "nest", "walk")
	Yard.spot("b1 foot", nest.bird.foot, 1.4)
	Yard.road("nest", "b1 foot", "ride", func(): return nest.bird.state in ["waits", "flies"] and nest.bird.at_home)
	Yard.road("b1 foot", "nest", "ride", func(): return nest.bird.state in ["waits", "flies"] and not nest.bird.at_home, false)
	Yard.road("b1 foot", "b1", "walk")
	free.erase(k_cook)
	if free:  # what is left of the island: a windmill, vegetables
		Garden.mill(self, hub, at.call(free.pop_at(0), hub.r * 0.66))
	if free:
		var f: float = free.pop_at(0)
		Garden.beds(self, hub, at.call(f, hub.r * 0.62), start_a + flip * TAU * f / 5.0)
	for k in ["G", "W"]:
		var d: Vector3 = p.dirs[k]
		var foot: Vector3 = hub.rim(d.rotated(UP, 0.2 * flip), 1.3)
		hub.keep(foot, 0.9)
		Garden.banner(self, foot, SEALS[k], atan2(d.x, d.z))
	hub.path(hub.at, hub.on((kitchen - hub.at) * 0.8))
	hub.path(hub.at, hub.on((nest.table.global_position - hub.at) * 0.9))
	camp(hub, _room(hub, 1.6, 0.16, 0.42))
	_arch(p.dirs.temple)


## The stone arch at the foot of the stair, three empty sockets in it.
func _arch(way: Vector3) -> void:
	var hub = by.hub
	arch_at = hub.rim(way, 2.6)
	hub.keep(arch_at, 3.0)
	arch = Arch.new()
	arch.g = self
	add_child(arch)
	arch.global_position = arch_at
	arch.rotation.y = atan2(-way.x, -way.z)
	arch.build()
	Yard.thing(arch, "stone arch", {"use": true, "size": Vector3(4.6, 5.0, 1.0)})


class Arch extends Node3D:
	var g
	var reach := 2.4
	var gems := []
	var t := -1.0
	var veil: MeshInstance3D
	var wall: StaticBody3D

	func build() -> void:
		add_to_group("use")
		for x in [-1.75, 1.75]:
			var b := StaticBody3D.new()
			b.collision_layer = 1
			var s := CollisionShape3D.new()
			s.shape = BoxShape3D.new()
			s.shape.size = Vector3(0.9, 4.0, 0.9)
			s.position = Vector3(x, 2.0, 0)
			b.add_child(s)
			add_child(b)
		wall = StaticBody3D.new()  # the storm holds it shut
		wall.collision_layer = 1
		var w := CollisionShape3D.new()
		w.shape = BoxShape3D.new()
		w.shape.size = Vector3(2.7, 4.0, 0.3)
		w.position = Vector3(0, 2.0, 0)
		wall.add_child(w)
		add_child(wall)
		if Make.blind:
			return
		var m := Make.new()
		for x in [-1.75, 1.75]:
			m.color = Color("b8ac9a")
			m.box("stone", Vector3(x, 0.2, 0), Vector3(1.2, 0.4, 1.2), 0.06)
			for k in 4:
				m.color = Color("d6cab6").darkened(0.07 * (k % 2))
				m.box("stone", Vector3(x, 0.8 + k * 0.8, 0), Vector3(0.86, 0.78, 0.86), 0.05)
		for k in 9:
			var a := PI * k / 8.0
			m.color = Color("d6cab6").darkened(0.08 * (k % 2))
			var bb := Basis(Vector3.BACK, a - PI / 2)
			m.box("stone", Transform3D(bb, Vector3(cos(a) * 1.78, 3.55 + sin(a) * 1.5, 0)), Vector3(0.72, 0.86, 0.9), 0.06)
		for i in 3:
			var p := _socket(i)
			m.color = Color("7d7264")
			m.turned("stone", Transform3D(Basis(Vector3.RIGHT, PI / 2), p), [[0.44, -0.1], [0.44, 0.06], [0.32, 0.06], [0.30, -0.04], [0, -0.04]], 24)
		add_child(m.node())
		veil = MeshInstance3D.new()
		var q := QuadMesh.new()
		q.size = Vector2(2.8, 4.4)
		veil.mesh = q
		veil.position = Vector3(0, 2.2, 0)
		var s := ShaderMaterial.new()
		s.shader = Shader.new()
		s.shader.code = "shader_type spatial; render_mode unshaded, cull_disabled, depth_draw_never, shadows_disabled;
uniform float on = 1.0;
float h(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float n(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
void fragment() { vec2 p = (UV - 0.5) * vec2(2.8, 4.4); float a = atan(p.y, p.x), l = length(p);
 float s = n(vec2(a * 2.5 + l * 2.2 - TIME * 1.6, l * 1.8 + TIME * 0.7)) * 0.65 + n(p * 5.0 - TIME) * 0.35;
 ALBEDO = mix(vec3(0.16, 0.18, 0.42), vec3(0.72, 0.86, 1.0), smoothstep(0.5, 0.85, s)); ALPHA = on * clamp(0.62 + s * 0.35, 0.0, 0.92); }"
		veil.material_override = s
		add_child(veil)

	func _socket(i: int) -> Vector3:
		return [Vector3(-1.75, 3.0, 0.5), Vector3(0, 5.03, 0.5), Vector3(1.75, 3.0, 0.5)][i]

	func stand() -> Vector3:
		return global_transform * Vector3(0, 0, 1.4)

	func use(_by) -> bool:
		if g.gate_open or t >= 0.0:
			return false
		if g.seals.size() < 3:
			g.hud.say("Three round hollows. You carry %d wind seal%s." % [g.seals.size(), "" if g.seals.size() == 1 else "s"])
			return true
		t = 0.0
		Yard.did("come back with it")
		return true

	func _physics_process(d: float) -> void:
		if t < 0.0 or g.gate_open:
			return
		var was := t
		t += d
		for i in 3:
			if was < 0.35 * (i + 1) and t >= 0.35 * (i + 1):
				Marks.burst(g, to_global(_socket(i)), "stars", 1.2, g.SEALS.values()[i])
				if not Make.blind:
					add_child(g.seal_mesh(g.SEALS.values()[i], 0.34, Transform3D(Basis(), _socket(i) + Vector3(0, 0, 0.04))))
		if t > 1.4:
			g.gate_open = true
			remove_from_group("use")
			wall.collision_layer = 0
			Yard.did("unlock")
			Yard.gain(0.12, "the three seals are set")
			g.stair.rise()
			g.hud.say("The stair to the temple rises!")
			Look.shake(0.6)

	func _process(d: float) -> void:
		if veil and g.gate_open and veil.visible:
			var on: float = veil.material_override.get_shader_parameter("on") if veil.material_override.get_shader_parameter("on") != null else 1.0
			veil.material_override.set_shader_parameter("on", maxf(0.0, on - d))
			veil.visible = on > 0.02


## A round seal with a curl of wind on it.
func seal_mesh(c: Color, size: float, at := Transform3D()) -> MeshInstance3D:
	var n: MeshInstance3D = Make.once("seal%s%s" % [c, size], func(m):
		m.color = Color("f2c14a")
		m.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3.ZERO), size, size * 0.16, 30)
		m.color = c
		m.cut("gem", Vector3.ZERO, Make.circle(size * 0.95, 26), size * 0.22)
		m.color = Color("ffffff")
		var was := Vector3(size * 0.62, 0, 0)
		for z in [-1.0, 1.0]:
			was = Vector3(size * 0.62, 0, z * size * 0.13)
			for k in range(1, 22):
				var a := k * 0.42
				var l := size * 0.62 * (1.0 - k / 23.0)
				var p := Vector3(cos(a) * l, sin(a) * l, z * size * 0.13)
				m.tube("glow", was, p, size * 0.055, 5)
				was = p)
	n.transform = at
	return n


## The free place nearest to a wished one. Ways may cross it.
func _clear(isle, wish: Vector3, room: float) -> Vector3:
	for n in 45:
		var p: Vector3 = isle.on((wish - isle.at).rotated(UP, 0.12 * ((n + 1) / 2) * (1.0 if n % 2 else -1.0)) * [1.0, 1.12, 0.85][n % 3])
		if isle.taken.all(func(t_): return Vector2(p.x, p.z).distance_to(t_[0]) > room + t_[1]):
			return p
	return wish


## What waits at the end of each branch.
func _ends(p: Dictionary) -> void:
	var chute := "W"  # its last island lies high enough
	for k in ["G", "W", "B"]:
		var isle = by[{"G": p.last, "W": p.last_w, "B": "b1"}[k]]
		var away := Vector3(isle.at.x, 0, isle.at.z).normalized()
		var at: Vector3 = isle.on(away.rotated(UP, 0.5 * flip) * isle.r * (0.42 if k != "B" else 0.15))
		if k == "B":
			at = isle.on(-nest.bird.global_basis.x * 0.0 + away.cross(UP) * isle.r * 0.5)
		isle.keep(at, 1.7)
		var s := Seal.new()
		s.g = self
		s.k = k
		s.isle = isle
		add_child(s)
		s.global_position = at
		s.build()
		seal_nodes[k] = s
		Yard.thing(s, "wind seal", {"good": true, "size": Vector3(1.3, 2.4, 1.3)})
		var pole: Vector3 = isle.on(away.rotated(UP, -0.35 * flip) * isle.r * 0.8)
		isle.keep(pole, 0.9)
		Garden.banner(self, pole, SEALS[k], isles.q.randf() * TAU)
		if k == chute:  # a long chute home
			var c = Ways.home(self, isle, by.hub)
			ways.append(c)
		elif k != "B":  # a rope home
			var rim: Vector3 = isle.rim(-away, 1.0)
			var land: Vector3 = _clear(by.hub, by.hub.on(away * (by.hub.r * 0.62)), 1.7)
			isle.keep(rim, 1.6)
			by.hub.keep(land, 1.8)
			var zip = Items.zip(self, rim, {"to": land, "turn": 0.0, "speed": 15.0, "name": "rope home", "quiet": true, "then": func(_b = null): Yard.did("short cut")})
			Yard.spot(isle.name + " rope", rim, 1.2)
			Yard.spot(isle.name + " rope end", land, 1.6)
			Yard.road(isle.name, isle.name + " rope", "walk")
			Yard.road(isle.name + " rope", isle.name + " rope end", "ride", Callable(), false)
			Yard.road(isle.name + " rope end", "hub", "walk")
	# the glider waits in a chest
	var g3 = by[p.last]
	chest_isle = g3
	var a := Vector3(g3.at.x, 0, g3.at.z).normalized()
	var c: Vector3 = g3.on(a.rotated(UP, -0.7 * flip) * g3.r * 0.55)
	g3.keep(c, 1.5)
	chest = Items.chest(self, c, {"turn": atan2(a.x, a.z), "name": "old chest", "quiet": true, "hidden": false, "then": func(_b = null): _glider()})
	# berries
	var b = by[p.berries]
	bush_isle = b
	for i in 3:
		var an := r.randf() * 0.6 + TAU * i / 3.0
		var bush := Bush.new()
		bush.g = self
		add_child(bush)
		var q: Vector3 = b.on(Vector3(sin(an), 0, cos(an)) * b.r * 0.62)
		for tries in 12:
			if b.open_at(q, 1.1):
				break
			an += 0.35
			q = b.on(Vector3(sin(an), 0, cos(an)) * b.r * r.randf_range(0.5, 0.75))
		bush.global_position = q
		b.keep(q, 1.1)
		bush.build()
		bushes.append(bush)
		Yard.thing(bush, "berry bush", {"good": true, "use": true, "size": Vector3(1.2, 1.0, 1.2)})


class Seal extends Node3D:
	var g
	var isle
	var k := "G"
	var node: Node3D
	var got := false
	var t := 0.0

	func build() -> void:
		var b := StaticBody3D.new()
		b.collision_layer = 1
		var s := CollisionShape3D.new()
		s.shape = CylinderShape3D.new()
		s.shape.radius = 0.62
		s.shape.height = 0.7
		s.position.y = 0.35
		b.add_child(s)
		add_child(b)
		if Make.blind:
			return
		add_child(Make.once("sealfoot", func(m):
			m.color = Color("cfc4b0")
			m.turned("stone", Vector3.ZERO, [[0.85, 0], [0.85, 0.16], [0.62, 0.24], [0.5, 0.5], [0.66, 0.62], [0.66, 0.72], [0, 0.72]], 8, true)))
		node = g.seal_mesh(g.SEALS[k], 0.52)
		node.position.y = 1.65
		add_child(node)
		Look.beacon(self, g.SEALS[k].lightened(0.2), 34.0, 0.7)

	func _physics_process(d: float) -> void:
		t += d
		if got:
			return
		var p: Vector3 = g.hero.global_position - global_position
		if Vector2(p.x, p.z).length() < 1.35 and p.y > -0.6 and p.y < 2.4 and g.hero.mode not in ["off", "dead"]:
			got = true
			g.got_seal(self)

	func _process(d: float) -> void:
		if node:
			node.rotation.y += d * 1.6
			node.position.y = 1.65 + 0.12 * sin(t * 2.0)
			node.visible = not got


class Bush extends Node3D:
	var g
	var reach := 1.7
	var full := true
	var a: Node3D
	var b: Node3D

	func build() -> void:
		add_to_group("use")
		var body := StaticBody3D.new()
		body.collision_layer = 1
		var s := CollisionShape3D.new()
		s.shape = CylinderShape3D.new()
		s.shape.radius = 0.5
		s.shape.height = 0.9
		s.position.y = 0.45
		body.add_child(s)
		add_child(body)
		if Make.blind:
			return
		a = Lib.make("ultimatecrops/bushberries_4", 1.05)
		b = Lib.make("ultimatecrops/bushberries_harvested", 1.0)
		add_child(a)
		add_child(b)
		b.hide()

	func use(_by) -> bool:
		if not full:
			return false
		full = false
		remove_from_group("use")
		if a:
			a.hide()
			b.show()
		g.berries += 1
		g.hud.count("cherry", g.berries, 3)
		Yard.treat("sky berries")
		if g.berries == 1:
			Yard.did("take")
		if g.berries == 3:
			g.hud.say("Enough berries for a stew")
		Marks.burst(g, global_position + UP * 0.8, "leaves", 0.8)
		return true


# ---- stones, coins, small things -----------------------------------------------------------------------------------------------
class Camp extends Node3D:
	var g
	var lit := false
	var fire: Node3D
	var isle

	func build() -> void:
		var b := StaticBody3D.new()
		b.collision_layer = 1
		var s := CollisionShape3D.new()
		s.shape = BoxShape3D.new()
		s.shape.size = Vector3(0.8, 2.0, 0.5)
		s.position.y = 1.0
		b.add_child(s)
		add_child(b)
		if Make.blind:
			return
		add_child(Make.once("campstone", func(m):
			m.color = Color("9aa0a8")
			m.box("stone", Vector3(0, 0.14, 0), Vector3(1.25, 0.28, 0.95), 0.08)
			m.color = Color("b4bac2")
			m.box("stone", Transform3D(Basis(Vector3.BACK, 0.03), Vector3(0, 1.0, 0)), Vector3(0.78, 1.6, 0.42), 0.14)
			m.color = Color("8a9098")
			m.box("stone", Vector3(0, 1.95, 0), Vector3(1.0, 0.24, 0.62), 0.08)
			m.color = Color("58c8f0")
			for z in [-0.22, 0.22]:
				var was := Vector3(0.2, 1.25, z)
				for k in range(1, 15):
					var a := k * 0.5
					var p := Vector3(cos(a) * 0.2 * (1.0 - k / 16.0), 1.25 + sin(a) * 0.2 * (1.0 - k / 16.0), z)
					m.tube("glow", was, p, 0.022, 5)
					was = p
				m.box("glow", Vector3(0, 0.72, z), Vector3(0.36, 0.035, 0.02), 0.005)
				m.box("glow", Vector3(0, 0.60, z), Vector3(0.22, 0.035, 0.02), 0.005)))

	func _physics_process(_d: float) -> void:
		if g.hero == null or g.hero.mode == "dead":
			return
		var p: Vector3 = g.hero.global_position - global_position
		if not (Vector2(p.x, p.z).length() < 2.6 and absf(p.y) < 2.0):
			return
		if g.hero.checkpoint != _stand():
			g.hero.checkpoint = _stand()
			g.hero.checkpoint_face = rotation.y
			if not lit:
				lit = true
				Yard.did("checkpoint")
				g.hud.say("The camp stone will remember you")
				Marks.burst(g, global_position + UP * 2.2, "stars", 1.4, Color(0.5, 0.9, 1.0))
				if not Make.blind:
					fire = Marks.flame(self, 0.7, Color(0.35, 0.8, 1.0))
					fire.position.y = 2.1
		if Yard.health < 0.999 and g.tick % 40 == 0:
			Yard.heal(1.0 / g.hearts, "rested at the camp stone")

	func _stand() -> Vector3:
		return global_transform * Vector3(0, 0.1, 1.5)


func camp(isle, at: Vector3) -> void:
	var c := Camp.new()
	c.g = self
	c.isle = isle
	add_child(c)
	c.global_position = at
	var d: Vector3 = isle.at - at  # who comes back stands before it, toward the middle of the island
	c.rotation.y = atan2(d.x, d.z)
	c.build()
	isle.keep(at, 1.9)
	Yard.thing(c, "camp stone", {"good": true, "size": Vector3(1.2, 2.1, 0.9)})


## A free place of an island, `radius` wide, between two shares of the way from its middle to its rim.
func _room(isle, radius: float, from: float, to: float) -> Vector3:
	var a := r.randf() * TAU
	for k in 40:
		var at: Vector3 = isle.on(Vector3(sin(a), 0, cos(a)) * isle.r * r.randf_range(from, to))
		if isle.open_at(at, radius * (1.0 - 0.02 * k)):
			return at
		a += 2.4
	return isle.on(Vector3(sin(a), 0, cos(a)) * isle.r * to)


func coin(at: Vector3) -> void:
	Items.coin(self, at, {"quiet": true, "treat": true, "known": false})


## Who and what else lives here.
func _folk(p: Dictionary) -> void:
	for w in p.ways:
		if w[2].kind == "bridge" and w[2].get("ram", false):  # a ram that lets nobody over its bridge
			var b = w[1]
			ram(b, b.on(Vector3.ZERO) if b.r < 6.5 else b.rim(w[0].at - b.at, 3.0), w[0])
	for k in ["g1", "w1"]:
		camp(by[k], _room(by[k], 1.7, 0.4, 0.68))
	var foot: Vector3 = by.hub.at - by.temple.at
	foot = Vector3(foot.x, 0, foot.z).normalized()
	camp(by.temple, by.temple.on(foot.rotated(UP, 0.28) * by.temple.r * 0.86))


var rams := []


func ram(isle, at: Vector3, from) -> void:
	var f := Foe.new("bull", {"look": ["ultimate_animated_animals/bull"], "tall": 1.15, "wide": 0.45, "hearts": 2.0, "weight": 1.2, "edges": true, "leash": 16.0, "run": lerpf(2.6, 4.2, Yard.hard), "sight": 13.0, "does": "stand", "stomp": 1.0,
		"attacks": [{"do": "charge", "wind": lerpf(1.35, 0.85, Yard.hard), "dash": lerpf(6.5, 9.5, Yard.hard), "long": 9.0, "near": 1.6, "far": 9.0, "reach": 0.9, "hurts": 0.5 / hearts, "push": lerpf(7.0, 10.0, Yard.hard), "open": 2.4, "rest": 1.2, "mark": true},
			{"wind": 0.7, "reach": 1.5, "hurts": 0.5 / hearts, "push": 6.0, "arc": 90.0}]})
	f.position = at
	f.process_physics_priority = -1  # right after the game, before anything that makes effects
	add_child(f)
	var d: Vector3 = from.at - isle.at
	f.rotation.y = atan2(-d.x, -d.z)
	rams.append(f)


func _temple() -> void:
	var i = by.temple
	var q := isles.q
	# the tower in the middle
	var tower := "medieval_hexagon/building_tower_b_%s" % ["blue", "red", "green", "yellow"][r.randi() % 4]
	place.prop(Lib.find(tower)[0], i.on(Vector3.ZERO) - UP * 0.1, r.randf() * TAU, 19.0, "none")
	var s := CylinderShape3D.new()
	s.radius = 3.6
	s.height = 12.0
	place.shape(s, Transform3D(Basis(), i.at + UP * 6.0))
	i.keep(i.at, 4.0)
	var foot: Vector3 = by.hub.at - i.at
	foot = Vector3(foot.x, 0, foot.z).normalized()
	Garden.temple(self, i, foot)
	var a0 := atan2(foot.x, foot.z)
	for k in 14:  # a ring of columns, some broken; open where the stair ends
		var a := a0 + TAU * (k + 0.5) / 14.0
		var at: Vector3 = i.on(Vector3(sin(a), 0, cos(a)) * (i.edge(a) - 1.0))
		var luck := r.randf()
		var high := 4.6 if luck < 0.55 else r.randf_range(1.2, 3.0)
		column(at, high, luck < 0.55)
		i.keep(at, 0.8)


func column(at: Vector3, high: float, whole: bool) -> void:
	var s := CylinderShape3D.new()
	s.radius = 0.45
	s.height = high
	place.shape(s, Transform3D(Basis(), at + UP * high / 2))
	if Make.blind:
		return
	var m := Make.new()
	var c := Color("e2d8c6")
	m.color = c.darkened(0.12)
	m.box("stone", Vector3(0, 0.15, 0), Vector3(1.25, 0.3, 1.25), 0.05)
	m.color = c
	m.turned("stone", Vector3.ZERO, [[0.52, 0.3], [0.56, 0.42], [0.46, 0.52], [0.43, high * 0.5], [0.38, high - 0.45], [0.44, high - 0.38]] + ([[0.40, high - 0.32], [0.62, high - 0.12], [0.62, high]] if whole else [[0.30, high - 0.2], [0.0, high - 0.35]]), 18)
	if whole:
		m.color = c.darkened(0.08)
		m.box("stone", Vector3(0, high + 0.1, 0), Vector3(1.3, 0.24, 1.3), 0.05)
	var n := m.node()
	add_child(n)
	n.global_position = at
	n.rotation.y = isles.q.randf() * TAU


func dark_puff(size: float) -> MeshInstance3D:
	return Ways.Ferry.puff(snappedf(size, 0.4), Color("6a6a86"), Color("33324a"), 1.0)


# ---- light and sky ---------------------------------------------------------------------------------------------------------------
var day := {}


func _dress(looks: String) -> void:
	var lights: Array = {"meadow": ["morning", "noon", "afternoon"], "autumn": ["afternoon", "sunset"], "blossom": ["morning", "dawn", "sunset"], "frost": ["noon", "morning", "sunset"]}[looks]
	Look.dress(self, r, {"where": "outdoors", "light": lights, "weather": {"meadow": ["clear", "petals"], "autumn": ["leaves", "clear"], "blossom": ["petals"], "frost": ["snow", "clear"]}[looks], "style": ["painted", "cel", "clay"], "size": 60.0, "sky": "drawn", "fog": 0.6})
	var low := -1000.0
	for i in all:
		low = i.at.y if low < -999.0 else minf(low, i.at.y)
	isles.surroundings(Vector3.ZERO, low - 34.0, 80.0, Look.here.get("sun"))
	isles.finish()
	if Make.blind:
		return
	for i in all:
		if i.name in ["hub", "b1"] or i.r > 5.8 and isles.q.randf() < 0.4:
			for k in 24:
				var a := isles.q.randf() * TAU
				var d := Vector3(sin(a), 0, cos(a))
				if i.open_at(i.rim(d, 0.8), 1.6, true):
					isles.water(i, d, 1.4 if i.name != "hub" else 2.6, 22.0)
					break


## Near the temple it grows dark and the sky flickers, as long as the storm bird is there.
var _bolt := 4.0
var _flick := 0.0
var _gloom := 0.0


func _process(d: float) -> void:
	if Make.blind or cam == null or not is_instance_valid(Look.here) or by.is_empty():
		return
	var e: Environment = Look.here.env
	var sun: DirectionalLight3D = Look.here.sun
	if day.is_empty():
		day = {"sun": sun.light_energy if sun else 1.0, "fill": e.ambient_light_energy, "sky": e.background_energy_multiplier, "fog": e.fog_light_color, "thick": e.fog_density}
	var p: Vector3 = cam.global_position - by.temple.at
	var want := smoothstep(52.0, 20.0, Vector2(p.x, p.z).length()) * smoothstep(-22.0, -8.0, p.y) if not won else 0.0
	_gloom = move_toward(_gloom, want, d * 0.6)
	_bolt -= d
	if _bolt < 0.0:
		_bolt = isles.q.randf_range(2.5, 6.0)
		_flick = 1.0
	_flick = maxf(0.0, _flick - d * 5.0)
	var f := _flick * _flick * _gloom * (0.6 + 0.4 * sin(_flick * 40.0))
	if sun:
		sun.light_energy = day.sun * (1.0 - 0.62 * _gloom) + 1.2 * f
	e.ambient_light_energy = day.fill * (1.0 - 0.22 * _gloom) + 0.7 * f
	e.background_energy_multiplier = day.sky * (1.0 - 0.60 * _gloom) + 0.8 * f
	e.fog_light_color = day.fog.lerp(Color(0.24, 0.27, 0.40), 0.8 * _gloom)


# ---- what the hero asks ---------------------------------------------------------------------------------------------------------------
func floor_under(p: Vector3) -> float:
	var y: float = hero.firm.y if hero.firm != Vector3.INF else p.y
	for f in floors:
		if absf(f[0] - p.x) < 30.0 and absf(f[1] - p.z) < 30.0 and f[2] < y:
			y = f[2]
	return y


func column_at(p: Vector3) -> Dictionary:
	for c in columns:
		if p.y > c.at.y - 2.0 and p.y < c.top and Vector2(p.x - c.at.x, p.z - c.at.z).length() < c.radius:
			return c
	return {}


func did_open(_h) -> void:
	pass


func in_temple() -> bool:
	return storm != null and storm.active()


func came_back(dead: bool) -> void:
	if cam:
		cam.snap()
	if dead and storm:
		storm.calm()
		nest.bird.home()


func turned(_way) -> void:
	if not crank_paid:
		crank_paid = true
		Yard.gain(0.06, "turned the island")
		hud.say("The island turns!")


# ---- what happens ----------------------------------------------------------------------------------------------------------------------
func _glider() -> void:
	hero.has_glider = true
	hero.s.glide = 2.3
	Yard.did("chest")
	Yard.gain(0.10, "found the glider")
	hero.look.play("cheer", 1.2)
	hud.say("A glider! Press A in the air to open it")


func got_seal(s) -> void:
	seals.append(s.k)
	if s.k == "W" and not crank_paid:  # somebody found another way over than the crank
		crank_paid = true
		Yard.gain(0.06, "crossed without the crank")
	Yard.gain(0.10, "wind seal %d" % seals.size())
	hud.count("leaf-swirl", seals.size(), 3)
	hud.say("A wind seal!  %d of 3" % seals.size())
	hero.look.play("cheer", 1.0)
	Marks.burst(self, s.global_position + UP * 1.6, "stars", 2.0, SEALS[s.k])
	Look.burst("shine", s.global_position + UP * 1.6, {"size": 1.5})
	Yard.forget(s)
	if seals.size() == 1:
		Yard.did("choose the way")


func win() -> void:
	won = true
	if Yard.progress < 0.995:  # whoever found another way there gets what lay beside it
		Yard.gain(1.0 - Yard.progress, "a way of one's own")
	hero.look.play("cheer", 3.0)
	hud.finish(true, "The wind is free again", "%d coins, %d falls" % [Items.count("coin"), hero.falls], func(): Yard.over(true))


# ---- each step --------------------------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	tick += 1
	if not Yard.teacher.copy:  # effects draw from the shared chance only where they are seen; so every step begins with its own, the same with and without pictures
		seed(hash([dice, tick]))
	t += d
	if not joined and t > 0.03:
		joined = true
		_join()
	if tick % 15 == 0:
		_goal()
		cam.s.distance = move_toward(cam.s.distance, 8.6 if in_temple() else 10.5 if riding else 6.4, 0.35)
		if Items.count("coin") >= 10 * (paid + 1):  # ten coins are worth a heart
			paid += 1
			if Yard.health < 0.99 and hero.mode != "dead":
				Yard.heal(1.0 / hearts, "ten coins")
				hud.say("Ten coins: a heart", "heart")


var _said := ""


func _goal() -> void:
	var text := ""
	var mark: Node3D = null
	var name_ := ""
	if won or storm.state == "dead":
		text = "The wind is free"
	elif gate_open:
		text = "Climb to the temple" if not storm.active() else "Lead the lightning to a rod" if storm.state not in ["down", "fall"] else "Strike the storm bird!"
	elif seals.size() == 3:
		text = "Set the three seals into the stone arch"
		mark = arch
		name_ = "arch"
	elif not _been_hub():
		text = "Climb to the big garden island"
	else:
		text = "Find the wind seals: %d of 3" % seals.size()
		if not hero.has_glider:
			text += "\nLook for a glider"
		elif not nest.fed:
			text += "\nThe great bird is hungry"
	if text != _said:
		_said = text
		hud.goal(text)
		hud.mark(mark, name_)


var _hub_seen := false


func _been_hub() -> bool:
	_hub_seen = _hub_seen or by.hub.has(hero.global_position, -1.0) and absf(hero.global_position.y - by.hub.at.y) < 4.0
	return _hub_seen


var joined := false


## Any two places of the big island with nothing between them get a road of their own.
func _join() -> void:
	var c := CapsuleShape3D.new()
	c.radius = 0.36
	c.height = 1.2
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = c
	q.collision_mask = 1
	q.exclude = [hero.get_rid()]
	var inner := []
	var rim := []
	for k in Yard.spots:
		var p: Vector3 = Yard.spots[k].pos
		if k != "hub" and absf(p.y - by.hub.at.y) < 0.6 and by.hub.has(p, 0.0):
			(rim if by.hub.edge(atan2(p.x, p.z)) - Vector2(p.x, p.z).length() < 1.6 else inner).append(k)
	var space := get_world_3d().direct_space_state
	for i in inner.size():
		for k in inner.slice(0, i) + rim:
			var a: Vector3 = Yard.spots[inner[i]].pos
			q.transform = Transform3D(Basis(), a + UP * 1.05)
			q.motion = Yard.spots[k].pos - a
			if q.motion.length() < 5.0 or space.cast_motion(q)[0] > 0.99:  # one walks round a table
				Yard.road(inner[i], k, "walk")


# ---- for the teacher ----------------------------------------------------------------------------------------------------------------------
## Whoever stands on the island where a thing is walks straight to it; only from elsewhere do the roads count.
func on_isle(isle, w: Dictionary) -> Dictionary:
	var goal: Vector3 = w.at.global_position if w.at is Node3D else w.at
	var plain = w.get("far")
	var radius: float = w.get("radius", 0.5)
	w["far"] = func() -> float:
		var p: Vector3 = hero.global_position
		var d: float = plain.call() if plain != null else maxf(0.0, p.distance_to(goal) - radius)
		if isle.has(p, 0.4) and absf(p.y - isle.at.y) < 4.0:
			var way: Dictionary = Yard._path(goal, false)
			if way.steps > 1:
				d -= way.left - p.distance_to(goal)
		return d
	return w


func wants() -> Array:
	var now := _wants()
	if hero.open_ and not riding and now:
		var w: Dictionary = now[0]
		var goal: Vector3 = w.at.global_position if w.at is Node3D else w.at
		var plain = w.get("far")
		var radius: float = w.get("radius", 0.5)
		w["far"] = func() -> float:
			var p: Vector3 = hero.global_position
			var way: Dictionary = Yard._path(goal, false)
			var d: float = plain.call() if plain != null else maxf(0.0, (p.distance_to(goal) if way.steps > 1 else way.left) - radius)
			return d + _in_vain(p, way.next)
	return now


## Metres by which a glide from here ends short of the next place: whoever sails off into the open sky is not on the way.
func _in_vain(p: Vector3, next: Vector3) -> float:
	if column_at(p) or p.y < next.y - 30.0:
		return 0.0
	for i in all:
		if i.has(p, 0.3) and p.y > i.at.y - 0.5:
			return 0.0
	var short := Vector2(next.x - p.x, next.z - p.z).length() * 0.385 - (p.y - next.y) - 0.3
	return clampf(short * 2.6, 0.0, 40.0)


func _wants() -> Array:
	if hud.waiting():
		return [hud.want()]
	if won:
		return [{"what": "wait", "verb": "wait", "at": hero, "radius": 9.0}]
	if riding:
		var b = riding
		var goal: Vector3 = b.foot if b.at_home else b.home_foot
		return [{"what": "fly with the great bird", "verb": "ride", "at": goal, "far": func() -> float:
			var way: Dictionary = Yard._path(goal, false)  # up here only the bird's own way counts, not the roads below
			return b.long_ - b.s - (way.left - hero.global_position.distance_to(goal) if way.steps > 1 else 0.0)}]
	if gate_open:
		if storm.active() or by.temple.has(hero.global_position, -2.0) and hero.global_position.y > by.temple.at.y - 1.0:
			return [storm.want()]
		return [{"what": "storm temple", "verb": "climb to", "at": by.temple.rim(by.hub.at - by.temple.at, 4.0), "radius": 1.0}]
	if hero.hands.holds is Nest.Ware and not nest.fed:  # a crate or a pot from the way does not count
		return [nest.want()]
	if not nest.bird.at_home and nest.bird.state == "waits" and "B" in seals:  # back to the garden
		return [nest.ride()]
	if seals.size() == 3:
		return [on_isle(by.hub, {"what": "stone arch", "verb": "set the seals into", "at": arch.stand(), "radius": 0.9})]
	if not chest.done and (task == "G" or "G" in seals):  # the glider first, it is only some steps away
		return [on_isle(chest_isle, chest.want())]
	if task == "" or task in seals:
		for k in order:
			if k not in seals and (k != "W" or hero.has_glider):
				task = k
				break
	match task:
		"G", "W":
			if task == "W" and not turner.open():  # the island in between lies across until somebody works the crank
				if not turner.lever.done:
					return [on_isle(turner.a, turner.lever.want())]
				return [{"what": "wait for the island to turn", "verb": "wait", "at": Yard.spots[turner.n1].pos, "radius": 1.3}]
			var s = seal_nodes[task]
			return [on_isle(s.isle, {"what": "wind seal " + task, "verb": "take", "at": s, "radius": 1.0})]
	# the bird's seal
	if nest.fed:
		if nest.bird.at_home:
			if nest.bird.state == "waits":
				return [nest.ride()]
			return [{"what": "wait for the bird", "verb": "wait", "at": nest.bird.home_foot, "radius": 1.2}]
		return [on_isle(by.b1, {"what": "wind seal B", "verb": "take", "at": seal_nodes.B, "radius": 1.0})]
	if nest.hearth.berries or nest.hearth.laid > 0 and berries >= 3:
		return [nest.want()]
	if berries < 3:
		var best = null
		for b in bushes:
			if b.full and (best == null or hero.global_position.distance_to(b.global_position) < hero.global_position.distance_to(best.global_position)):
				best = b
		return [on_isle(bush_isle, {"what": "sky berries", "verb": "pick", "at": best, "radius": 1.1})]
	return [nest.want()]


var reasons := {}
func no(i: int) -> bool:
	reasons[i] = reasons.get(i, 0) + 1
	return false
