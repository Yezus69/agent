extends "res://yard/game.gd"
## The lighthouse of a small harbour town is dark and the ship comes at midnight. Oil, a lens and a wick each belong to somebody who first wants something else.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Look := preload("res://kit/look.gd")
const Town := preload("res://play/errand_town/town.gd")
const Story := preload("res://play/errand_town/story.gd")
const Folk := preload("res://play/errand_town/folk.gd")
const Door := preload("res://play/errand_town/door.gd")
const Jobs := preload("res://play/errand_town/jobs.gd")
const Dogs := preload("res://play/errand_town/dogs.gd")
const Thief := preload("res://play/errand_town/thief.gd")
const Cart := preload("res://play/errand_town/cart.gd")
const Gate := preload("res://play/errand_town/gate.gd")
const Watch := preload("res://play/errand_town/watch.gd")
const Lamp := preload("res://play/errand_town/lamp.gd")
const Day := preload("res://play/errand_town/day.gd")
const Spot := preload("res://play/errand_town/spot.gd")
const Trim := preload("res://play/errand_town/trim.gd")
const F := "fantasy_props_megakit/"
const PARTS := ["oil", "lens", "wick"]
const HERO := {"run": 6.5, "jump": 1.5, "glide": 0.0, "weapon": "", "block": false, "lock": 0.0, "crouch": true, "roll": 0.0, "sprint": 8.2, "stamina": 5.0,
	"fall_safe": 5.0, "fall_hurt": 0.1, "bottom": -12.0, "bottom_costs": 1.0, "breath": 25.0, "throw": 10.0, "gain": 28.0, "brake": 36.0}

var town
var story
var hero
var cam
var hud
var lamp
var day
var thief
var watch
var keeper
var chains := []  # each a list of people, the first one has the job, the last one gives a part of the lamp
var folk := []
var loose := []
var buoys := []
var doors := []
var bag := {}
var coins := 0
var price := 6
var hour := 12.0
var least := 12.0  # by now it is at least so late: every errand costs time
var pace := 60.0  # seconds an hour lasts
var errands := 0
var of := 6
var focus := -1
var ended := false
var notes := []
var told := {}
var greeted := false
var _t := 0
var _warned := 0
var won_ := false
var complete := false
var caught := false
var drunk := 0.0
var over_ := false
var since := 0.0
var eye: Camera3D
var ok := Vector3.ZERO
var ship: Node3D
var ship_from := Vector3.ZERO
var ship_to := Vector3.ZERO


func about() -> Dictionary:
	var b: Dictionary = Hero.buttons("adventurer", HERO)
	b["x"] = "talk, take, open, give, post, pour, turn"
	b["zl"] = "hold: creep"
	return {
		"title": "Errand Town",
		"manual": "The lighthouse is dark and the ship comes at midnight. The keeper needs lamp oil, a lens and a wick. Each belongs to somebody in the town who first wants something else. Talk to people (x), do what they ask, trade, and bring everything to the top of the lighthouse: wick, oil, lens, fire, crank. The paper at the lower edge says what you are after, START opens the notebook. Names are on the doors: at seven people go home. Wagons, the grumpy dog, falls and the night watchman hurt. A thief steals from your bag: run after him, over the roofs.",
		"buttons": b, "steer": "camera", "skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "minutes": 12,
	}


# ---- building ----------------------------------------------------------------------------------------------------------
func build(r: RandomNumberGenerator) -> void:
	Lib.style = "painted"
	Look.dress(self, r, {"where": "outdoors", "light": "noon", "style": "real", "weather": "clear", "sky": "drawn"})
	town = Town.new(self, r)
	town.plan(Yard.hard)
	town.build()
	story = Story.new(r)
	hud = Hud.new("paper", {"bag": ["coin"], "pause_menu": [["Notebook", notebook]]})
	add_child(hud)
	hero = Hero.new("adventurer", HERO.merged({"model": ["people/ranger_woman", "people/ranger_man_3", "people/ranger_woman_2"][r.randi() % 3]}, true))
	hero.platform_floor_layers = 0xFFFFFFFF & ~8  # a ball under the foot does not throw one through the town
	add_child(hero)
	Yard.me = hero
	Yard.tall = 1.7
	_doors()
	_people(r)
	_town_life(r)
	lamp = Lamp.new()
	lamp.game = self
	add_child(lamp)
	lamp.start(town.tower.up)
	_signs()
	var trim := Trim.new()
	add_child(trim)
	trim.dress(town, folk.map(func(q): return q.position) + loose.map(func(q): return q.position))
	town.done()
	day = Day.new()
	day.game = self
	day.town = town
	add_child(day)
	day.start(r.randf() * TAU)
	day.glass = town.look.get("lit")
	day.spots = town.lamps
	day.globe = town.look.get("globe")
	pace = lerpf(66.0, 56.0, Yard.hard)
	of = chains.reduce(func(a, c): return a + c.size(), 0)
	var land_: Vector3 = town.tower.landing
	hero.put(land_ + town.tower.way * 1.5 + Vector3(0, 0.1, 0), atan2(town.tower.way.x, town.tower.way.z))
	var s: Dictionary = town.square
	hero.checkpoint = Vector3(s.c.x, s.y + 0.05, s.z0 - 0.4)
	hero.died.connect(_dead)
	cam = Cam.new(hero, {"distance": 5.2, "height": 0.5, "tilt": -0.2, "fov": 66.0})
	add_child(cam)
	_ship()
	var t0: Vector3 = town.tower.at
	hud.goal("Talk to the keeper of the lighthouse")
	keeper.at(keeper.position, atan2(keeper.position.x - land_.x, keeper.position.z - land_.z))
	t0 = t0


func _doors() -> void:
	for q in town.doors:
		var n := Door.new()
		n.game = self
		n.spot = q.spot
		n.street = q.street
		n.out = q.out
		n.position = q.at + q.out * 0.25
		n.add_to_group("use")
		add_child(n)
		doors.append(n)


func _slot(at: Vector3, yaw: float, street: int, where: String, wide := 2.4) -> Dictionary:
	return {"at": at, "yaw": yaw, "street": street, "where": where, "wide": wide}


func _people(r: RandomNumberGenerator) -> void:
	var long := [2, 2, 2]
	for i in 3:
		if r.randf() < (Yard.hard - 0.15) * 1.5:
			long[i] = 3
	var plan: Array = story.chains(long)
	# where one can stand: at the sea side of the quay, in the square, before the houses
	var edge := []
	var x: float = -town.half + 6.0
	while x < town.half - 5.0:
		var free: bool = absf(x - town.pier.x) > 4.6 and x * town.side < town.half - 9.0
		for n in town.pier.steps:
			free = free and absf(x - town.p.spots[n].at.x) > 4.1
		if free and (edge.is_empty() or x - edge[-1].at.x > 6.6):
			edge.append(_slot(Vector3(x, 0, -1.75), 0.0, 0, "quay", 5.0))
		x += 0.5
	if edge.size() < 2:
		push_error("too few places at the quay: %d" % edge.size())
	town.mix(edge)
	var s: Dictionary = town.square
	var market := []
	for x_ in [s.c.x - 5.4, s.c.x + 5.4]:
		if not s.has("steps") or absf(x_ - s.steps) > 3.4:
			market.append(_slot(Vector3(x_, s.y, s.z1 + (1.15 if s.hi > s.y else 1.3)), PI, s.street, "market square"))
	var front := []
	for q in town.mix(town.places.duplicate()):
		front.append(_slot(q.at, q.yaw, q.street, town.streets[q.street].name))
		front[-1].house = q.house
	var homes: Array = town.mix(doors.duplicate())
	for c in plan:
		var line := []
		for e in c:
			var trade: Dictionary = Story.TRADES[e.trade]
			var who: Dictionary = story.somebody(trade.sex)
			var job: String = e.get("job", "")
			var slot := {}
			if job in ["load", "wheel", "cook"]:
				slot = edge.pop_front()
			elif job == "swim":
				slot = _slot(Vector3(town.pier.x + 3.2, 0, -1.3), 0.0, 0, "quay")
			elif market and r.randf() < 0.75:
				slot = market.pop_front()
			elif front:
				slot = front.pop_front()
			else:
				slot = edge.pop_front()
			var home: Node3D = homes.pop_front()
			var p := _person(who, slot, home, trade.scene if job not in ["load", "wheel", "cook"] else [])
			p.trade = e.trade
			p.gives = e.gives
			p.needs = e.needs
			p.work = "work" if e.trade in ["smith", "cobbler", "clockmaker", "weaver", "baker", "tinker", "chandler", "gardener", "tailor"] else "idle"
			home.person = p
			if line:
				p.before = line[-1]
			line.append(p)
			p.set_meta("slot", slot)
			p.set_meta("job", job)
			if job not in ["load", "wheel", "cook", "swim"] and slot.where == "market square":
				var turn := Basis(Vector3.UP, slot.yaw)
				var tone: Color = town.one([Color("#c84838"), Color("#3c78a8"), Color("#4c9868"), Color("#d89838"), Color("#8c5c98")])
				town.awning(slot.at + turn * Vector3(0.1, 0, 0.0), slot.yaw, 3.1, 1.7, tone, 6)
				town.board(e.trade.to_upper(), slot.at + turn * Vector3(0.1, 3.0, -1.02), slot.yaw, 1.8, 0.42, "planks/wood_shutter_diff_painted *#c89868")
			elif job not in ["load", "wheel", "cook", "swim"]:
				town.board(e.trade.to_upper(), slot.at + Basis(Vector3.UP, slot.yaw) * Vector3(0.55, 2.72, 0.6), slot.yaw, 1.7, 0.4, "planks/wood_shutter_diff_painted *#c89868")
			if job == "letters":
				p.set_meta("letters", true)
		chains.append(line)
	for n in doors:
		n.who = n.person.who if n.person else story.somebody().name if mini(story.women.size(), story.men.size()) > 4 else "To let"
	for c in chains:
		for p in c:
			var job: String = p.get_meta("job")
			if job:
				p.job = Jobs.make(job, self, p, p.get_meta("slot"))
	# the keeper
	var old: Dictionary = {"name": story.men.pop_back(), "woman": false}
	keeper = _person(old, _slot(town.tower.keeper, 0.0, -1, "lighthouse"), null, [], "people/villager_man_3")
	keeper.position = town.tower.keeper
	keeper.post = town.tower.keeper
	keeper.keeps = true
	# those who only talk
	var spare: Array = front + market
	for i in mini(spare.size(), r.randi_range(2, 4)):
		var p := _person(story.somebody(), spare[i], homes.pop_front() if homes else null, [])
		if p.home:
			p.home.who = p.who
		folk.append(p)
	for c in chains:
		folk += c
	folk.append(keeper)
	_reach()


## Whoever stands or lives round a corner from the next known place gets a place of his own before him, joined to his street.
func _reach() -> void:
	var some := []
	for n in doors:
		some.append(["door %d" % some.size(), n.position + n.out * 1.2, n.street, false, n.position])
	for p in folk:
		if p != keeper:
			some.append(["at " + p.who, p.post + Basis(Vector3.UP, p.post_yaw) * Vector3(0, 0, -1.5), p.get_meta("street"), p.post_name == "market square", p.post])
	for q in some:
		if q[3]:
			town.p.spot(q[0], q[1], 0.9)
			town.p.road(q[0], "square in 1" if q[1].x < town.square.c.x else "square in 3")  # the fountain is between
			town.p.road(q[0], "square 2")
		elif town.near(q[4]) not in town.streets[q[2]].spots:
			town.p.spot(q[0], q[1], 0.9)
			town.join(q[0], q[2], q[1].x)


func _person(who: Dictionary, slot: Dictionary, home, scene: Array, model := "") -> Node3D:
	var p := Folk.new()
	p.game = self
	p.town = town
	p.who = who.name
	p.woman = who.woman
	p.home = home
	p.name = "Folk " + who.name
	add_child(p)
	var n: String = ["", "_2", "_3"][town.r.randi() % 3]
	var tones := [Color("#ffffff"), Color("#ff9c8c"), Color("#90b8ff"), Color("#a0e0a0"), Color("#ffe08c"), Color("#d8a8f0"), Color("#ffb870")]
	var hairs := [Color("#ffffff"), Color("#c87838"), Color("#604830"), Color("#e8d8b8"), Color("#a8a8b0")]
	p.body(model if model else ("people/villager_woman" if who.woman else "people/villager_man") + n, 1.64 if who.woman else 1.74, 0.3, {"Peasant": tones[town.r.randi() % 7], "Hair": hairs[town.r.randi() % 5]})
	var turn := Basis(Vector3.UP, slot.yaw)
	var side := 0.0 if scene.is_empty() else -0.55
	if slot.get("wide", 2.4) > 4.0:
		side = 1.2 if p.town.r.randf() < 2.0 else 0.0
	p.at(slot.at + turn * Vector3(side, 0, -0.35 if slot.get("wide", 2.4) < 4.0 else -1.2), slot.yaw)
	p.post = p.position
	p.post_yaw = slot.yaw
	p.post_name = slot.where
	p.set_meta("street", slot.street)
	p.leave = 19.0 + town.r.randf_range(-0.2, 0.4)
	p.add_to_group("use")
	Yard.thing(p, "person", {"good": true, "use": true, "size": Vector3(0.6, 1.7, 0.6)})
	var left := []  # goods that would stand in somebody's way stay at home, with what stands on them
	for q in scene:
		var at: Vector3 = slot.at + turn * Vector3(q[1], q[2], q[3])
		if q[2] == 0 and not town.p.off_roads(at, 0.95):
			left.append(at)
		if left.any(func(o): return Vector2(o.x - at.x, o.z - at.z).length() < 0.75):
			continue
		town.b.add(q[0], Transform3D(Basis(Vector3.UP, slot.yaw + q[4]), at), {}, 0.0)
		if q[2] == 0:
			var known: Array = Lib.find(q[0])
			var three: Array = known[0].size if known else [0.6, 0.6, 0.6]
			var size := Vector3(three[0], three[1], three[2])
			if size.y > 0.3:
				town.p.block(at, Vector3(minf(size.x, 1.7) * 0.85, minf(size.y, 1.2), size.z * 0.85), slot.yaw + q[4])
	if p.seen:
		p.mark = Label3D.new()
		p.mark.text = "!"
		p.mark.font = town.font()
		p.mark.font_size = 160
		p.mark.pixel_size = 0.0045
		p.mark.outline_size = 40
		p.mark.modulate = Color("#ffd23c")
		p.mark.outline_modulate = Color("#5a2c08")
		p.mark.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		p.add_child(p.mark)
	return p


func _town_life(r: RandomNumberGenerator) -> void:
	thief = Thief.new()
	thief.game = self
	thief.town = town
	add_child(thief)
	thief.start()
	var g := Dogs.Grumpy.new()
	g.game = self
	g.town = town
	add_child(g)
	g.start(town.garden)
	watch = Watch.new()
	watch.game = self
	watch.town = town
	add_child(watch)
	var beat := []
	for i in mini(2, town.streets.size()):
		var l: Array = town.streets[i].spots
		beat += [l[0], l[-1]] if i % 2 == 0 else [l[-1], l[0]]
	watch.start(beat)
	if town.gates.size() == 2:
		var doors := []
		for sill in town.gates:
			var door := Gate.new()
			door.game = self
			door.town = town
			add_child(door)
			door.start(sill + Vector3(signf(sill.x) * 0.5, 0.0, 0.0), town.streets[1].z0 - town.streets[1].z1 - 0.9, 4.0)
			doors.append(door)
		for i in 1 if Yard.hard < 0.5 else 2:
			var c := Cart.new()
			c.game = self
			c.town = town
			c.name = "Wagon %d" % i
			add_child(c)
			c.speed = lerpf(3.4, 5.6, Yard.hard) + r.randf_range(-0.3, 0.3)
			c.pause = Vector2(5, 13) if i == 0 else Vector2(11, 22)
			c.start(town.gates[i % 2], town.gates[1 - i % 2], i == 1)
			for door in doors:
				door.carts.append(c)
	# the fountain
	var s: Dictionary = town.square
	town.b.add(town.one(["fountain/fountain_1e2234e5", "fountain/teascroll_clubhouse_fountain_pro_3d333298"]), Transform3D(Basis(), Vector3(s.c.x, s.y, s.c.z - 0.2)), {}, 2.3)
	town.p.block(Vector3(s.c.x, s.y, s.c.z - 0.2), Vector3(2.6, 1.0, 2.6))
	town.p.block(Vector3(s.c.x, s.y, s.c.z - 0.2), Vector3(2.6, 1.0, 2.6), PI / 4)
	var well := Spot.new()
	well.text = "Drink"
	well.then = _drink
	well.reach = 2.4
	well.position = Vector3(s.c.x, s.y, s.c.z - 0.2)
	well.add_to_group("use")
	add_child(well)
	Yard.thing(well, "fountain", {"good": true, "use": true, "size": Vector3(3, 2, 3)})
	# the notice board behind it
	var at_ := Vector3(s.c.x, s.y, s.z1 + (0.46 if s.hi > s.y else 1.0))
	town.p.box(at_ + Vector3(0, 0.95, 0), Vector3(1.9, 1.15, 0.08), "planks/brown_planks_05_diff_painted", 0.0, "", false)
	for x in [-0.9, 0.9]:
		town.p.box(at_ + Vector3(x, 0, 0), Vector3(0.1, 2.2, 0.12), "planks/brown_planks_05_diff_painted", 0.0, "b")
	town.board("NEWS", at_ + Vector3(0, 2.32, 0.02), PI, 0.9, 0.3)
	for i in 5:
		var paper := Color("#f6eed8") if i % 2 else Color("#ece0c0")
		town.p.box(at_ + Vector3(-0.7 + 0.35 * i, 1.15 + 0.12 * (i % 3), 0.05), Vector3(0.28, 0.4 + 0.1 * (i % 2), 0.02), "plaster #" + paper.to_html(false), 0.0, "", false)
	var news := Spot.new()
	news.text = "Read the news"
	news.then = _news
	news.reach = 1.7
	news.position = at_
	news.side = Vector3(0, 0, 0.7)
	news.add_to_group("use")
	add_child(news)
	# loose things, light enough to be pushed, carried and thrown
	for i in 7:
		var q: Dictionary = town.one(town.places)
		var at: Vector3 = q.at + Basis(Vector3.UP, q.yaw) * Vector3(r.randf_range(1.6, 2.2) * town.one([-1.0, 1.0]), 0.02, 0.1)
		if folk.any(func(p): return p.position.distance_to(at) < 2.4) or doors.any(func(n): return n.position.distance_to(at) < 1.5):
			continue
		loose.append(crate(at, r.randf() < 0.6))
	for q in town.roofs:  # some on the roofs, beside the thief's way
		if r.randf() < 0.75:
			var z: float = q.z + (1.35 if q.z < q.c.z else -1.35)
			loose.append(crate(Vector3(q.c.x + r.randf_range(-1.2, 1.2), q.y + 0.03, z), r.randf() < 0.7))
	var foot: Vector3 = town.p.spots["square ladder"].at
	for e in [-1.0, 1.0]:
		loose.append(crate(foot + Vector3(0.1, 0.02, 1.15 * e), e > 0))
	for i in range(2, town.p.spots.keys().filter(func(n): return n.begins_with("mole ")).size() + 1):  # floats of the nets, left lying on the mole
		var a: Vector3 = town.p.spots["mole %d" % i].at
		var z: Vector3 = town.p.spots["mole %d" % (i + 1)].at if town.p.spots.has("mole %d" % (i + 1)) else town.p.spots["rock"].at
		for k in [0.3, 0.55, 0.78]:
			buoys.append(_float(a.lerp(z, k + r.randf_range(-0.06, 0.06)) + Vector3(r.randf_range(-0.16, 0.16), 0.32, r.randf_range(-0.16, 0.16))))
	for i in 3:
		var at := Vector3(lerpf(s.x0, s.x1, r.randf_range(0.2, 0.8)), s.y + 0.02, s.z1 + r.randf_range(2.6, 3.0) - 1.6)
		if folk.any(func(p): return p.position.distance_to(at) < 2.2):
			continue
		loose.append(crate(at, true))


## A cork float of a fishing net: light, round, it swims.
func _float(at: Vector3) -> RigidBody3D:
	var b := RigidBody3D.new()
	b.mass = 1.6
	b.collision_layer = 8
	b.collision_mask = 15
	b.can_sleep = true
	b.angular_damp = 1.2
	b.linear_damp = 0.25
	var c := CollisionShape3D.new()
	c.shape = SphereShape3D.new()
	c.shape.radius = 0.27
	b.add_child(c)
	b.position = at
	b.rotation = Vector3(town.r.randf() * TAU, town.r.randf() * TAU, 0.3)
	b.add_to_group("carry")
	var tone: Color = town.one([Color("#d8482c"), Color("#e8a030"), Color("#e8e0cc")])
	for q in [[0.27, 0.54, tone, 0.0], [0.276, 0.16, Color("#f4ecd8") if tone.b < 0.6 else Color("#c83c30"), 0.0], [0.07, 0.62, Color("#4a3828"), 0.0]]:
		var m := MeshInstance3D.new()
		var mesh: PrimitiveMesh
		if q[1] == 0.54:
			mesh = SphereMesh.new()
			mesh.radius = q[0]
			mesh.height = q[1]
			mesh.radial_segments = 24
			mesh.rings = 12
		else:
			mesh = CylinderMesh.new()
			mesh.top_radius = q[0]
			mesh.bottom_radius = q[0]
			mesh.height = q[1]
			mesh.radial_segments = 24
		m.mesh = mesh
		m.material_override = town.p.surface("canvas *#" + q[2].to_html(false))
		b.add_child(m)
	add_child(b)
	Yard.thing(b, "float", {"use": true, "size": Vector3(0.54, 0.54, 0.54)})
	return b


func crate(at: Vector3, barrel: bool) -> RigidBody3D:
	var b := RigidBody3D.new()
	b.mass = 12.0
	b.collision_layer = 8
	b.collision_mask = 15
	b.can_sleep = true
	b.angular_damp = 1.0
	var c := CollisionShape3D.new()
	if barrel:
		c.shape = CylinderShape3D.new()
		c.shape.radius = 0.34
		c.shape.height = 0.88
	else:
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(0.78, 0.8, 0.78)
	c.position.y = 0.44 if barrel else 0.4
	b.add_child(c)
	b.position = at
	b.rotation.y = town.r.randf() * TAU
	b.add_to_group("carry")
	b.add_child(Lib.make(F + ("barrel" if barrel else "crate_wooden"), 0.88 if barrel else 0.8))
	add_child(b)
	Yard.thing(b, "barrel" if barrel else "crate", {"use": true, "size": Vector3(0.8, 0.85, 0.8)})
	return b


func wheel(at: Vector3) -> RigidBody3D:
	var b := RigidBody3D.new()
	b.mass = 30.0
	b.collision_layer = 8
	b.collision_mask = 15
	b.angular_damp = 2.0
	b.set_meta("heavy", true)
	var c := CollisionShape3D.new()
	c.shape = CylinderShape3D.new()
	c.shape.radius = 0.55
	c.shape.height = 0.16
	c.position.y = 0.08
	b.add_child(c)
	b.position = at
	b.add_to_group("carry")
	if true:
		var wood: Material = town.p.surface("planks/brown_planks_05_diff_painted")
		var iron: Material = town.p.surface("metal #3c3e44")
		var rim := MeshInstance3D.new()
		var t := TorusMesh.new()
		t.inner_radius = 0.42
		t.outer_radius = 0.55
		rim.mesh = t
		rim.material_override = wood
		rim.position.y = 0.08
		b.add_child(rim)
		var hub := MeshInstance3D.new()
		var h := CylinderMesh.new()
		h.top_radius = 0.1
		h.bottom_radius = 0.1
		h.height = 0.2
		hub.mesh = h
		hub.material_override = iron
		hub.position.y = 0.08
		b.add_child(hub)
		for i in 4:
			var s := MeshInstance3D.new()
			var q := BoxMesh.new()
			q.size = Vector3(0.95, 0.07, 0.07)
			s.mesh = q
			s.material_override = wood
			s.position.y = 0.08
			s.rotation.y = PI * i / 4.0
			b.add_child(s)
	add_child(b)
	Yard.thing(b, "wheel", {"use": true, "good": true, "size": Vector3(1.1, 0.2, 1.1)})
	return b


func _signs() -> void:
	for n in doors:
		var yaw := atan2(-n.out.x, -n.out.z)
		town.board(n.who, n.position + Vector3(0, 2.72, 0) - n.out * 0.1, yaw, 1.5, 0.42)
	for q in town.signs:
		var at: Vector3 = q[1]
		for n in doors + folk:
			if absf(n.position.x - at.x) < 2.6 and absf(n.position.z - at.z) < 2.5 and absf(n.position.y - at.y) < 3.0:
				at.y = q[1].y + 0.75
		town.board(q[0].to_upper(), at, q[2], 1.7, 0.36, "metal *#3c5c8c")
	# street lamps
	if town.p.seen:
		var glow := StandardMaterial3D.new()
		glow.albedo_color = Color("#fff0c8")
		glow.emission_enabled = true
		glow.emission = Color("#ffc070")
		glow.emission_energy_multiplier = 0.0
		town.look.globe = glow
	for i in town.streets.size():
		var s: Dictionary = town.streets[i]
		var x: float = -town.half + 7.0
		while x < town.half - 3.0:
			var z: float = -0.55 if i == 0 else s.z1 + 0.42
			var at := Vector3(x, s.y, z)
			var free: bool = absf(x - town.pier.x) > 2.2 if i == 0 else true
			for n in town.pier.steps:
				free = free and (i > 0 or absf(x - town.p.spots[n].at.x) > 2.0)
			for q in doors + folk:
				free = free and q.position.distance_to(at) > 1.7
			for q in town.blocks[i].parts if i > 0 else []:
				free = free and not (q.kind == "alley" and x > q.x0 - 0.4 and x < q.x1 + 0.4)
			if free and not (town.square.street == i and x > town.square.x0 - 1 and x < town.square.x1 + 1 and i > 0):
				_lamp_post(at)
				x += 12.0
			else:
				x += 1.0
	for e in [-2.3, 2.3]:
		_lamp_post(Vector3(town.square.c.x + e, town.square.y, town.square.z0 - 1.9))
	_lamp_post(town.tower.at + town.tower.way.rotated(Vector3.UP, 0.45) * 6.8)
	for i in [2, 3]:
		var q: Vector3 = town.p.spots["mole %d" % i].at
		_lamp_post(q + Vector3(0, 0, 1.75))


func _lamp_post(at: Vector3) -> void:
	var iron := "metal #2c3038"
	town.p.turned(at, [[0.14, 0.0], [0.14, 0.12], [0.07, 0.3], [0.05, 0.5], [0.045, 2.75], [0.12, 2.82], [0.13, 2.86]], iron, 8, false)
	town.p.block(at, Vector3(0.2, 2.8, 0.2))
	town.p.turned(at + Vector3(0, 3.2, 0), [[0.24, 0.0], [0.2, 0.1], [0.05, 0.22], [0.03, 0.34]], iron, 8, false)
	if town.p.seen:
		var m := MeshInstance3D.new()
		var c := CylinderMesh.new()
		c.top_radius = 0.17
		c.bottom_radius = 0.11
		c.height = 0.34
		m.mesh = c
		m.material_override = town.look.globe
		m.position = at + Vector3(0, 3.03, 0)
		m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		town.p.add_child(m)
	town.lamps.append(at + Vector3(0, 3.0, 0))


func _ship() -> void:
	var t: Vector3 = town.tower.at
	ship_to = Vector3(t.x - town.side * 26.0, town.WATER - 0.4, t.z + 34.0)
	ship_from = Vector3(-town.side * 90.0, town.WATER - 0.4, 330.0)
	ship = Node3D.new()
	add_child(ship)
	ship.position = ship_from
	if DisplayServer.get_name() != "headless":
		var m := Lib.make("ships/sail_ship")
		ship.add_child(m)
		for x in [-2.0, 0.0, 2.0]:
			var l := MeshInstance3D.new()
			var s := SphereMesh.new()
			s.radius = 0.5
			s.height = 1.0
			l.mesh = s
			l.material_override = town.look.get("globe")
			l.position = Vector3(x, 4.5, -9.0 + 5.0 * absf(x))
			ship.add_child(l)


# ---- what goes on ----------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	_t += 1
	if is_nan(hero.global_position.x + hero.global_position.y + hero.global_position.z + hero.velocity.x + hero.velocity.y):  # see notes/kit.md
		hero.velocity = Vector3.ZERO
		hero.put(ok, hero.checkpoint_face)
		cam.snap()
	elif _t % 6 == 0:
		ok = hero.global_position
		var last = Yard.get("here")  # after a fall from a roof the teacher's map must not think one is still up there
		if last and hero.is_on_floor() and Yard.spots.has(last) and Yard.spots[last].pos.y - ok.y > 2.6:
			Yard.set("here", "")
	if ended:
		_last(d)
		return
	if not greeted and _t > 20:
		greeted = true
		talk_to(keeper)
		return
	for b in buoys:  # they swim
		if not b.sleeping and b.global_position.y < town.WATER + 0.15:
			b.apply_central_force(Vector3.UP * b.mass * 24.0 * clampf((town.WATER + 0.2 - b.global_position.y) / 0.25, 0.0, 2.2))
			b.linear_velocity *= 0.98
	hour += d / pace
	if hour < least:
		hour = minf(least, hour + 0.9 * d)
	if _t % 10 == 0:
		hud.time(floorf(hour) * 60.0 + floorf(fmod(hour, 1.0) * 6.0) * 10.0)
		var w := _now()
		if w:
			hud.goal(w.get("say", ""))
			if Yard.hard < 0.45:
				hud.mark(w.at)
			else:
				hud.mark(null)
		var k := clampf((hour - 18.0) / 6.0, 0.0, 1.0)
		ship.position = ship_from.lerp(ship_to, k)
		ship.visible = hour > 17.0
		var way := ship_to - ship_from
		ship.rotation.y = atan2(-way.x, -way.z)
		for q in [[19.0, "Seven o'clock. People go home.", "ringing bell"], [22.0, "Ten o'clock. Two hours left!", "alarm clock"], [23.0, "Eleven o'clock. The ship is near!", "alarm clock"]]:
			if hour >= q[0] and _warned < q[0]:
				_warned = int(q[0])
				hud.say(q[1], q[2])
	if hour >= 24.0 and not lamp.stage >= 5:
		ended = true
		hud.finish(false, "Midnight", "The ship has run onto the rocks in the dark.", func(): Yard.over(false, "the ship is lost"))


## The last picture: the light goes round, the ship comes in.
func _last(d: float) -> void:
	if not won_:
		return
	since += d
	ship.visible = true
	ship.position = ship.position.lerp(ship_to, minf(1.0, 0.45 * d))
	ship.rotation.y = lerp_angle(ship.rotation.y, atan2(-(ship_to - ship_from).x, -(ship_to - ship_from).z), 0.1)
	var t: Vector3 = town.tower.at
	var a: float = 0.5 + 0.09 * since
	eye.global_position = t + Vector3(-town.side * 26.0 * cos(a), 9.0 + 0.8 * since, 8.0 - 30.0 * sin(a))
	eye.look_at(t + Vector3(-town.side * 5.0, 7.0, 12.0))
	if since > 4.0 and not over_:
		over_ = true
		hud.finish(true, "The light is back!", "The ship comes home at %d:%02d" % [int(hour), int(fmod(hour, 1.0) * 60.0)], func(): Yard.over(true, "the ship is saved"))


func _dead(_why: String) -> void:
	hour = minf(hour + 1.0, 23.98)
	hud.say("An hour is lost.", "alarm clock")


func win() -> void:
	ended = true
	won_ = true
	if not caught:
		Yard.gain(0.05, "nothing was stolen")
	hud.goal("The light is back!")
	hud.mark(null)
	hero.stop()
	ship.position = ship_from.lerp(ship_to, 0.72)
	eye = Camera3D.new()
	eye.fov = 62.0
	eye.far = 500.0
	add_child(eye)
	eye.current = true
	_last(0.0)


func near(n: Node3D, far: float) -> bool:
	return n.global_position.distance_to(hero.global_position) < far


# ---- the bag ------------------------------------------------------------------------------------------------------------------
func put_in(icon: String, n := 1) -> void:
	var c: Array = hud.counts.get(icon, [0, 0])
	hud.count(icon, c[0] + n)


func take_out(icon: String, n := 1) -> void:
	var c: Array = hud.counts.get(icon, [0, 0])
	if c[0] - n <= 0:
		hud.counts.erase(icon)
	else:
		hud.count(icon, c[0] - n)


func earn(n: int) -> void:
	coins += n
	hud.count("coin", coins)


func has_parts() -> bool:
	return PARTS.all(func(p): return bag.has(p))


func take_part(p: String) -> void:
	bag.erase(p)
	take_out(Story.ITEMS[p].icon)


func can_steal() -> bool:
	return errands >= 2 and thief.loot == "" and not ended and not bag.is_empty() and lamp.stage == 0 and not hud.waiting() and hero.mode != "dead"


func steal() -> String:
	var best: String = bag.keys()[0]
	for k in PARTS:
		if bag.has(k):
			best = k
	bag.erase(best)
	take_out(Story.ITEMS[best].icon)
	return best


func back_from_thief(got: String) -> void:
	bag[got] = 1
	put_in(Story.ITEMS[got].icon)
	Yard.gain(0.05, "caught the thief")
	caught = true
	Yard.did("race")
	Yard.did("outplay")
	earn(2)
	hud.say("Got him! You have %s back." % Story.ITEMS[got].name, Story.ITEMS[got].icon)
	if has_parts():
		_all()


# ---- people -------------------------------------------------------------------------------------------------------------------------
func place_of(p) -> String:
	if p.inside or p.going:
		return "at home, " + town.streets[p.home.street].name
	return p.post_name


func full(p) -> String:
	return "%s the %s" % [p.who, p.trade]


func ready_(p) -> bool:  # it can have what it wants
	if p.job:
		return p.job.done
	if p.needs == "coins":
		return coins >= price
	return bag.has(p.needs)


func marks(p) -> bool:
	if p == keeper:
		return not greeted
	return Yard.hard < 0.7 and p.trade != "" and told.has(p) and not p.done and (not p.asked or ready_(p)) and not hud.waiting()


func _drink(_by) -> void:
	if hour * pace < drunk:
		hud.say("Not thirsty now.", "water drop")
		return
	drunk = hour * pace + 25.0
	hero.heal(0.4, "drank from the fountain")
	hud.say("Cold and clear!", "water drop")


func _news(_by) -> void:
	var pages := ["TONIGHT the great ship comes in at midnight. The harbour master hopes for a light."]
	for c in chains:
		var p = c[0]
		if not p.done:
			pages.append({"dog": "LOST: a dog. Ask %s.", "roof": "The wind took something on the roofs! %s", "swim": "%s: something of mine drifts in the harbour.", "load": "Strong arms wanted at the quay: %s", "wheel": "Runaway wheel! A reward from %s.", "cook": "Cook wanted for one evening: %s", "letters": "Quick legs wanted: %s", "garden": "Beware of the dog in the garden! %s"}.get(p.job.kind, "%s") % (full(p) + ", " + p.post_name + "."))
			told[p] = true
	hud.talk("Notice board", pages)


func knock(n) -> void:
	if n.letter:
		for c in chains:
			if c[0].job and c[0].job.kind == "letters":
				c[0].job.post(n)
				if n.person == null:
					return
	if n.person and n.person.inside:
		talk_to(n.person)
		Yard.did("open")
	else:
		hud.say("This house stands empty." if n.who == "To let" else "Nobody answers at %s's door." % n.who, "closed door")


func _line(p) -> String:
	return "%s has %s: %s." % [full(p), Story.ITEMS[p.gives].name, place_of(p)]


func talk_to(p) -> void:
	Yard.did("talk")
	if p == keeper:
		_keeper()
		return
	if p.trade == "":
		_gossip(p)
		return
	told[p] = true
	if p.done:
		hud.talk(full(p), ["Thank you again! And now hurry, the lamp must burn before midnight."])
		return
	if ready_(p):
		_exchange(p)
		return
	var pages := []
	if p.job:
		pages = p.job.ask() if not p.asked else [p.job.again()]
	elif p.needs == "coins":
		pages = ["%s? You can have it for %d coins." % [Story.ITEMS[p.gives].name.capitalize(), price], "You are short of coins? %s the postmaster pays for work: %s." % [p.before.who, place_of(p.before)]]
	else:
		var q: Dictionary = Story.ITEMS[p.needs]
		pages = [q.why, "Bring it and you get %s from me. %s" % [Story.ITEMS[p.gives].name, _line(p.before)]]
	if not p.asked:
		p.asked = true
		if p.job:
			pages[-1] += " You get %s." % (("%d coins" % price) if p.gives == "coins" else Story.ITEMS[p.gives].name)
			if p.job.kind == "letters":
				p.job.start()
		else:
			told[p.before] = true
		_note(p)
	hud.talk(full(p), pages, _pick)


func _note(p) -> void:
	var what: String = "a job for you" if p.job else ("%d coins" % price if p.needs == "coins" else Story.ITEMS[p.needs].name)
	notes.append("%s (%s) gives %s. Wants %s." % [full(p), p.post_name, Story.ITEMS[p.gives].name if p.gives != "coins" else "coins", what])


func _exchange(p) -> void:
	p.asked = true
	p.done = true
	errands += 1
	least = 12.0 + 9.4 * errands / of
	var pages := []
	if p.job:
		if p.job.has_method("finish"):
			p.job.finish()
		pages.append({"dog": "You found him! Good dog, good dog!", "cook": "What a soup! The sailors will sing.", "letters": "All posted? You have quick legs.", "load": "All on the wagon! It can leave.", "wheel": "Round and round it goes again!"}.get(p.job.kind, "You have it! I had given up hope."))
	elif p.needs == "coins":
		coins -= price
		hud.count("coin", coins)
		pages.append("%d coins, thank you kindly." % price)
		Yard.did("buy")
	else:
		bag.erase(p.needs)
		take_out(Story.ITEMS[p.needs].icon)
		pages.append("%s! Just what I need." % Story.ITEMS[p.needs].name.capitalize())
	if p.gives == "coins":
		earn(price)
		pages.append("Here are your %d coins." % price)
	else:
		bag[p.gives] = 1
		put_in(Story.ITEMS[p.gives].icon)
		pages.append("Here, %s for you." % Story.ITEMS[p.gives].name)
		if has_parts():
			_all()
	Yard.gain(0.62 / of, "%s gives %s" % [full(p), p.gives])
	Yard.did("trade")
	Yard.did("come back with it")
	notes = notes.filter(func(n): return not n.begins_with(full(p)))
	hud.talk(full(p), [" ".join(pages)], _pick)


## Everything the lamp needs is in the bag.
func _all() -> void:
	if not complete:
		complete = true
		Yard.gain(0.03, "all three parts are together")
		Yard.did("prepare")
		hud.say("Oil, lens and wick! Off to the lighthouse.", "lighthouse")


func _keeper() -> void:
	var last: Array = chains.map(func(c): return c[-1])
	var pages := []
	if notes.is_empty() and errands == 0 and told.is_empty():
		pages = ["The lamp is dark, and the ship comes at midnight! Help me, my legs are too old.",
			"I need lamp oil, a glass lens and a new wick."]
		for p in last:
			pages.append(_line(p))
			told[p] = true
	elif has_parts():
		pages = ["You have everything! Up the stairs with you. First the wick, then the oil, then the lens. Then light it and turn the crank."]
	else:
		for p in last:
			if not p.done:
				pages.append(_line(p))
	hud.talk("%s the keeper" % keeper.who, pages, _pick)


func _gossip(p) -> void:
	var open: Array = []
	for c in chains:
		for q in c:
			if not q.done:
				open.append(q)
	var pages := ["Good day! A fine wind today."]
	if open:
		var q = open[Yard.r.randi() % open.size()]
		pages = [["%s? You find the %s here: %s." % [q.who, q.trade, place_of(q)], "I heard that %s has %s. Work place: %s." % [full(q), Story.ITEMS[q.gives].name, q.post_name], "%s lives on the %s. The name is on the door." % [q.who, town.streets[q.home.street].name]][Yard.r.randi() % 3]]
	hud.talk(p.who, pages)


func notebook() -> void:
	var pages := []
	var got := PARTS.filter(func(k): return bag.has(k)).map(func(k): return Story.ITEMS[k].name)
	pages.append("The lamp needs: wick, oil, lens. " + ("In my bag: " + ", ".join(got) if got else "I have none of it yet."))
	pages += notes
	hud.talk("Notebook", pages)


# ---- what somebody who knows this game would do now ----------------------------------------------------------------------------------------
func _pick() -> void:
	focus = -1


func _chain_want(c: Array) -> Dictionary:
	var i := c.size() - 1
	if c[i].done:
		return {}
	while i >= 0:
		var p = c[i]
		if not p.asked and not (p.job and p.job.done):
			return _go_to(p, "Ask %s about %s: %s" % [full(p), Story.ITEMS[p.gives].name, place_of(p)], "ask " + p.who)
		if ready_(p):
			var what: String = "Tell %s that it is done: %s" % [full(p), place_of(p)] if p.job else ("Buy %s from %s: %s" % [Story.ITEMS[p.gives].name, full(p), place_of(p)] if p.needs == "coins" else "Bring %s to %s: %s" % [Story.ITEMS[p.needs].name, full(p), place_of(p)])
			return _go_to(p, what, "give to " + p.who)
		if p.job:
			var w: Dictionary = p.job.want()
			if w:
				w.say = p.job.goal()
			return w
		i -= 1
	return {}


func _go_to(p, say: String, what: String) -> Dictionary:
	var n: Node3D = p.where()
	return {"what": what, "verb": "talk to", "at": n, "radius": 1.3, "press": "x" if near(n, 2.0) else "", "say": say}


func _now() -> Dictionary:
	if ended:
		return {}
	if thief.has_loot():
		return {"what": "catch the thief", "verb": "catch", "at": thief, "radius": 0.8, "say": "Catch the thief! He has %s" % Story.ITEMS[thief.loot].name}
	if lamp.stage > 0 or has_parts():
		var w: Dictionary = lamp.want()
		w.say = lamp.goal()
		return w
	if focus >= 0 and not _chain_want(chains[focus]).is_empty():
		return _chain_want(chains[focus])
	var best := {}
	var least_ := 1e9
	for i in chains.size():
		var w := _chain_want(chains[i])
		if w.is_empty():
			continue
		var at: Vector3 = w.at.global_position if w.at is Node3D else w.at
		var far: float = (at - hero.global_position).length()
		if far < least_:
			least_ = far
			best = w
			focus = i
	return best


func wants() -> Array:
	if hud.waiting():
		return [hud.want()]
	if hero.mode == "dead":
		return []
	if not greeted:
		return [{"what": "hear the keeper", "verb": "talk to", "at": keeper, "radius": 1.5}]
	var w := _now()
	var held = hero.hands.holds
	if held and w and w.what.split(" ")[0] in ["ask", "give", "open", "light", "post", "set", "pour", "fetch", "catch", "bring"]:  # free hands first
		return [{"what": "put it down", "verb": "put down", "at": hero, "radius": 0.0, "press": "x"}]
	return [w] if w else []
