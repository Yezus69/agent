extends "res://yard/game.gd"
## Five Things for a Cork Boat: a thumb-high traveller in a giant's flat, five parts of a boat, and a very large cat.

const House := preload("res://play/cat_and_giant/house.gd")
const Rooms := preload("res://play/cat_and_giant/rooms.gd")
const Pip := preload("res://play/cat_and_giant/pip.gd")
const Cat := preload("res://play/cat_and_giant/cat.gd")
const Boat := preload("res://play/cat_and_giant/boat.gd")
const Gadgets := preload("res://play/cat_and_giant/gadgets.gd")
const Cam := preload("res://play/cat_and_giant/eye.gd")
const Hud := preload("res://play/cat_and_giant/paper.gd")
const Foe := preload("res://kit/foe.gd")
const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const WATER := preload("res://play/cat_and_giant/water.gdshader")
const ORDER := ["candle", "rope", "mast", "sail", "rudder"]
const ROOM_NAMES := {"kitchen": "kitchen", "living": "living room", "study": "study", "bath": "bathroom", "hall": "hall"}
const CLIMBS := {"cake": "table cloth", "shelf": "kitchen towel", "drawer": "chest", "coffee table": "coffee table cloth", "desk": "chest", "bookcase": "bookcase", "lap": "giant", "sill": "scarf",
	"bath floor": "bath towel", "washbasin": "washbasin towel", "bath board": "bath towel", "counter": "kitchen towel"}
const PLACES := {"cake": "on the cake on the kitchen table", "shelf": "on the kitchen shelf, over the toaster", "drawer": "in a drawer of the chest in the study",
	"coffee table": "on the coffee table in the living room", "desk": "up the drawers, on the study desk", "bookcase": "in the bookcase of the living room", "lap": "on the knees of the sleeping giant",
	"sill": "on the living room's window sill", "bath floor": "at the bottom of the bath tub", "washbasin": "on the washbasin", "bath board": "on the board over the bath tub", "counter": "on the kitchen counter"}

var house: House
var rooms: Rooms
var hero: Pip
var cam: Cam
var hud: Hud
var cat: Cat
var raft: Boat.Raft
var pier: Gadgets.Usable
var nib: Gadgets.Usable
var nib_look: Node3D
var parts := {}  # id -> Part
var pots := []  # the three vessels
var blind := DisplayServer.get_name() == "headless"
var clock := 0.0
var piles := []
var knob_at := Vector3.ZERO
var plate_at := Vector3.ZERO
var trap: Node3D
var vacuum: Node3D
var train: Node3D
var giant: Node3D
var hidden_now := false
var in_den := false
var final_ := 0  # 0 looking for parts, 1..3 the tricks, 4 the water lifts the boat, 5 sailing
var flood_now := 0.0
var flood_goal := 0.0
var flood_zone: Area3D
var flood_look: MeshInstance3D
var flood_dim: MeshInstance3D
var crumbs_out := []
var foes := []
var picks := []
var aim := ""  # the part one is after
var also := ""  # the second one, taken on the way
var fled := 0.0
var lamp_ok := false
var woke := false
var wakes := 0
var lofty := false  # is one up on something now?
var heading := ""  # which climb one is after
var talked := false
var _tick := 0
var _said := {}
var _last_spot := {}


func about() -> Dictionary:
	return {
		"title": "Five Things for a Cork Boat",
		"manual": "You are as small as a thumb, in the flat of a giant. Your raft of corks on the bath mat needs five things: a pencil as mast, a picture card as sail, a spoon as rudder, thread for ropes and a burning candle. Find them and bring them to the raft, two at a time on your back. "
			+ "Climb hanging cloth and edges, pull drawers open and climb them like stairs. In the air press jump again and hold it to sail on a leaf. To light the candle turn the knob in the kitchen, wait until the plate glows and stand beside it, not on it. Water puts it out. "
			+ "Noise wakes the cat in the hall. Hide in the deep carpet, in boxes and mouse holes, or throw a crumb for her. When she crouches, a red ring shows where she will land: get away! When the boat is ready, let her jump against three vessels full of water. The flood lifts the boat: step on it. "
			+ "The vacuum cleaner, toy train, hot plates, spiders, wasps, traps, drops and deep falls hurt. Strawberries and bringing parts heal.",
		"buttons": {"a": "jump; in the air press again and hold: sail on the leaf", "b": "strike with the needle", "x": "use: take, tie on, pull, turn, push, talk", "y": "throw a crumb to lure the cat", "zl": "sneak, dive", "zr": "heavy strike", "r": "tap: roll away; hold: sprint", "l": "keep your eyes on a foe"},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 9,
	}


func build(r: RandomNumberGenerator) -> void:
	set_process(not blind)
	house = House.new(self, r)
	rooms = Rooms.new(self, house, r)
	rooms.plan()
	rooms.light()
	rooms.furnish()
	var model: String = rooms.pick(["people/ranger_woman_2", "people/ranger_man_2", "people/ranger_woman", "people/ranger_man"])
	hero = Pip.new(model, {"lives": 5 if Yard.hard < 0.4 else 4 if Yard.hard < 0.75 else 3})
	hero.game = self
	hero.position = rooms.start
	hero.rotation.y = rooms.start_yaw
	hero.crumb.connect(_throw)
	hero.died.connect(_died)
	hero.returned.connect(func(): cam.snap())
	add_child(hero)
	hero.checkpoint = rooms.start
	hero.checkpoint_face = rooms.start_yaw
	if not blind:
		hero.look.hold("right", Pip.needle())
		var l := Pip.leaf()
		hero.look.add_child(l)
		hero.look._wing = l
		l.visible = false
	cam = Cam.new(hero, {"distance": 7.2, "height": 0.6, "fov": 66.0, "tilt": -0.2, "drift": 1.0})
	cam.holes = [house.rooms.A.hole, house.rooms.B.hole]
	add_child(cam)
	_harbour()
	_lay_parts()
	_creatures(r)
	_flood()
	_things_to_eat()
	hud = Hud.new("paper", {"hints": true, "pause": false, "size": 0.93, "at": {"goal": "tc"}})
	add_child(hud)
	cat = Cat.new(self)
	cat.home = rooms.basket
	cat.home_yaw = rooms.basket_yaw
	add_child(cat)
	Yard.thing(cat, "cat", {"hurts": true, "size": Vector3(3, 8, 9)})
	if vacuum:
		Yard.thing(vacuum, "robot vacuum cleaner", {"hurts": true, "size": Vector3(7, 2, 7)})
	Yard.thing(train.cars[0], "toy train", {"hurts": true, "size": Vector3(2, 2.8, 3.6)})
	Yard.thing(trap, "mousetrap", {"hurts": true, "size": Vector3(2.4, 0.6, 4.6)})
	house.tell()
	house.posts = [[rooms.harbour, 2.6]]  # no way leads over the raft
	for f in rooms.after:
		f.call()
	rooms.more_drops()
	rooms.below()
	_extra_ways()
	house.even_out()
	_keep_map()
	_dust()
	hud.count("star", 0, 5)
	hud.lives(hero.s.lives)
	_goal()
	hud.title("Five Things for a Cork Boat", "A thumb-high voyage through a giant's flat", "Press A", _hello)


func _hello() -> void:
	hud.talk("Nib", ["Psst! Your raft is ready, but it is only corks. It needs a mast, a sail, a rudder, ropes and a burning lamp.",
		"Five things, two at a time on your back. Bring them here to the bath mat. Go in any order you like.",
		"And be quiet in the hall: SHE sleeps there."], func():
			talked = true
			Yard.did("talk")
			_goal())


# ---- the harbour ------------------------------------------------------------------------------------------------------
func _harbour() -> void:
	raft = Boat.Raft.new()
	raft.game = self
	raft.dry = rooms.harbour + Vector3.UP * 0.32
	raft.position = raft.dry
	raft.yaw = rooms.harbour_yaw
	raft.rotation.y = raft.yaw
	add_child(raft)
	Yard.thing(raft, "raft", {"good": true, "use": true, "size": Vector3(4.6, 3.0, 4.5)})
	pier = Gadgets.Usable.new()
	pier.reach = 4.3
	pier.position = rooms.harbour + Vector3.UP * 0.6
	pier.can = func(): return not hero.burden.is_empty() and final_ == 0
	pier.happened.connect(func(_by): bring())
	add_child(pier)
	nib = Gadgets.Usable.new()
	nib.position = rooms.nib
	nib.rotation.y = rooms.harbour_yaw + 0.7 * rooms.berth
	nib.reach = 2.6
	nib.can = func(): return final_ == 0
	nib.happened.connect(func(_by):
		if hero.burden:
			bring()
		else:
			_hint())
	add_child(nib)
	if not blind:
		nib_look = Lib.make("mouse/rat_978e0656", 1.15)
		nib.add_child(nib_look)
		Lib.play(nib_look, "idle")
		var m := Make.new()
		m.color = Color(0.85, 0.25, 0.2)
		m.ring("cloth", Transform3D(Basis(Vector3.RIGHT, 1.1), Vector3(0, 0.70, -0.80)), 0.27, 0.07, 18)
		nib.add_child(m.node())
	for v in rooms.vessels:
		var p := Boat.Vessel.new()
		p.game = self
		p.radius = v.radius
		p.tall = v.tall
		var n: Node3D = Lib.make(v.id, v.tall)
		p.add_child(n)
		p.add_child(Lib.shape(n, "hull"))
		p.position = v.at
		p.mass = 300.0
		p.collision_layer = 1
		p.collision_mask = 1
		p.freeze = true
		p.freeze_mode = RigidBody3D.FREEZE_MODE_STATIC
		if not blind:
			var w := MeshInstance3D.new()
			var c := CylinderMesh.new()
			c.top_radius = v.radius * 0.82
			c.bottom_radius = v.radius * 0.7
			c.height = 0.1
			w.mesh = c
			var q := StandardMaterial3D.new()
			q.albedo_color = Color(0.30, 0.55, 0.62)
			q.roughness = 0.22
			q.metallic_specular = 0.45
			w.material_override = q
			w.position.y = v.tall * 0.88
			p.add_child(w)
			p.water = w
		add_child(p)
		pots.append(p)
		Yard.thing(p, "bucket of water", {"use": true, "size": Vector3(2 * v.radius, v.tall, 2 * v.radius)})


func _lay_parts() -> void:
	for id in ORDER:
		var s: Dictionary = rooms.parts[id]
		var p := Boat.Part.new()
		p.game = self
		p.id = id
		p.reach = 2.6
		p.position = s.at
		p.rotation.y = s.get("turn", 0.0)
		if not blind:
			p.shape = Boat.look(id)
			p.add_child(p.shape)
			if id == "candle":
				p.flame = Boat.flame()
				p.flame.position.y = 1.55
				p.flame.visible = false
				p.shape.add_child(p.flame)
			_lie(p)
		add_child(p)
		parts[id] = p
		Yard.thing(p, {"mast": "pencil", "sail": "picture card", "rudder": "spoon", "rope": "thread", "candle": "candle"}[id], {"good": true, "use": true, "size": Vector3.ONE})
	var in_: Boat.Part = parts.rope
	if rooms.drawers:
		var w = rooms.drawers[rooms.parts.rope.drawer]
		in_.visible = false
		in_.can = Callable()
		in_.reach = 0.0
		w.opened.connect(func(_k):
			in_.visible = true
			in_.reach = 2.6
			Yard.did("find hidden"))


func _lie(p: Boat.Part) -> void:  # how it lies before it is taken
	match p.id:
		"mast", "rudder":
			p.shape.rotation = Vector3(PI / 2 - 0.12, 0, 0)
			p.shape.position = Vector3(0, 0.2, -1.4)
		"sail":
			p.shape.rotation = Vector3(-0.35, 0, 0)


func take_part(p: Boat.Part) -> void:
	if hero.burden.size() >= 2:
		hud.say("Two things are all you can carry. To the raft!")
		return
	p.state = "back"
	p.remove_from_group("use")
	hero.shoulder(p)
	p.position = Vector3(0.0, 0.78, 0.36) if hero.burden.size() == 1 else Vector3(0.1, 0.86, 0.58)
	p.rotation = Vector3.ZERO
	if hero.burden.size() == 2:
		Yard.did("prepare")
	if p.shape:
		p.shape.position = Vector3.ZERO
		p.shape.scale = Vector3.ONE * {"mast": 0.62, "sail": 0.55, "rudder": 0.62, "rope": 0.8, "candle": 0.8}[p.id]
		p.shape.rotation = {"mast": Vector3(0, 0, 0.55), "sail": Vector3(0.1, 0, 0), "rudder": Vector3(0, PI, -0.5), "rope": Vector3(PI / 2, 0, 0), "candle": Vector3(-0.1, 0, 0.0)}[p.id]
		p.shape.position = {"mast": Vector3(0.45, -0.6, 0.05), "sail": Vector3(0, -0.35, 0.05), "rudder": Vector3(-0.3, -0.55, 0.05), "rope": Vector3(0, 0.0, -0.1), "candle": Vector3(0, -0.45, 0.1)}[p.id]
	Yard.did("take")
	Marks.burst(self, hero.global_position + Vector3.UP * 1.2, "stars" if false else "sparks", 1.0, Color(1, 0.9, 0.4))
	if p.first:
		p.first = false
		Yard.gain(0.05, "took " + rooms.parts[p.id].name)
		if p.id != "candle" and aim != p.id:
			Yard.did("choose the way")
	hud.say("You have " + rooms.parts[p.id].name + ".")
	aim = p.id
	_goal()


func lose_parts(at: Vector3) -> void:  # laid down where one stood safely the last time
	for p: Boat.Part in hero.burden.duplicate():
		hero.set_down(p)
		add_child(p)
		p.state = "there"
		p.global_position = at
		at += Vector3(0.7, 0, 0.4)
		p.rotation = Vector3.ZERO
		if p.shape:
			_stand(p)
			_lie(p)
		p.add_to_group("use")
		p.reach = 2.6
		if p.lit:
			p.set_lit(false)


func _stand(p: Boat.Part) -> void:
	p.shape.scale = Vector3.ONE
	p.shape.rotation = Vector3.ZERO
	p.shape.position = Vector3.ZERO


func bring() -> void:
	var brought := 0
	for p: Boat.Part in hero.burden.duplicate():
		if p.id == "candle" and not p.lit:
			if not _said.has("unlit") or clock - _said.unlit > 6.0:
				_said.unlit = clock
				hud.say("The lamp must burn. Light the candle at a hot plate in the kitchen.")
			continue
		brought += 1
		hero.set_down(p)
		p.state = "done"
		if p.shape:
			_stand(p)
		raft.add(p.id, p)
		Yard.forget(p)
		Yard.gain(0.07, "the boat has " + rooms.parts[p.id].name)
		Yard.did("come back with it")
		_forget_way(CLIMBS[rooms.parts[p.id].where])
	if brought == 0:
		return
	_forget_way("kitchen towel")
	Yard.did("craft")
	if Yard.health < 0.95:
		hero.heal(0.55 - 0.25 * Yard.hard, "Nib looks after the scratches")
	Marks.burst(self, raft.global_position + Vector3.UP * 1.5, "sparks", 1.6, Color(1, 0.85, 0.3))
	var n := done_parts()
	hud.count("star", n, 5)
	aim = ""
	hero.checkpoint = rooms.start
	hero.checkpoint_face = rooms.start_yaw
	if n == 5:
		_begin_final()
	else:
		hud.say(["The first one is aboard!", "Two of five!", "Three of five!", "Only one more!"][n - 1])
		wakes += brought
		if n >= 2 and not woke or n >= 4 and wakes > 1 and Yard.hard > 0.3:
			woke = true
			wakes = 0
			if cat.mode == "sleep":
				cat.go("wake")
				cat_wakes("The cat has woken up and walks about!")
	_goal()


func done_parts() -> int:
	return parts.values().filter(func(p): return p.state == "done").size()


# ---- what the hero does to the world --------------------------------------------------------------------------------------
func _throw(from: Vector3, v: Vector3) -> void:
	var c := Gadgets.Crumb.new()
	c.game = self
	var s := CollisionShape3D.new()
	s.shape = SphereShape3D.new()
	s.shape.radius = 0.3
	c.add_child(s)
	if not blind:
		var m := Make.new()
		m.color = Color(0.95, 0.78, 0.30)
		m.ball("cloth", Vector3.ZERO, 0.3, 0.8, 8)
		m.ball("cloth", Vector3(0.14, 0.1, 0.06), 0.2, 0.9, 7)
		c.add_child(m.node())
	c.mass = 0.5
	c.angular_damp = 4.0
	c.linear_damp = 0.4
	c.collision_layer = 8
	c.collision_mask = 9
	c.position = from
	add_child(c)
	c.linear_velocity = v
	crumbs_out.append(c)


func smell(c: Node3D) -> void:
	cat.smell(c)


func eaten(c: Node3D) -> void:
	crumbs_out.erase(c)
	c.queue_free()


func noise(at: Vector3, loud: float) -> void:
	if cat:
		cat.hear(at, loud)


func wetted() -> void:
	var p: Boat.Part = hero.has("candle")
	if p and p.lit:
		p.set_lit(false)
		hud.say("Hssss! The candle is out.")
		Marks.burst(self, hero.global_position + Vector3.UP * 1.8, "smoke", 0.8)


func cat_wakes(text: String) -> void:
	hud.say(text)


func cat_sees() -> void:
	hud.say("SHE SEES YOU! Hide, climb, or throw a crumb (Y).")


func shake(at: Vector3, much: float) -> void:
	if cam:
		cam.shake(much * clampf(1.3 - at.distance_to(hero.global_position) / 30.0, 0.0, 1.0))


func cat_lands(paws: Vector3) -> void:
	noise(paws, 0.0)
	if final_ < 1 or final_ > 3:
		return
	for v in pots:
		if v.full and Vector2(v.global_position.x - paws.x, v.global_position.z - paws.z).length() < v.radius + 3.4:
			var way: Vector3 = v.global_position - paws
			way.y = 0.0
			way = (cat.facing() * 1.5 + way.normalized()).normalized()
			v.topple(way)
			cat.soak()
			Yard.did("outplay")
			Yard.did("raise water")
			if final_ == 1:
				Yard.did("boss phase")
			Yard.gain(0.08, "the cat knocked over the water, trick %d" % final_)
			flood_goal = [0.35, 0.85, 1.5][final_ - 1]
			shake(paws, 1.0)
			final_ += 1
			cat.final = mini(final_, 3)
			hud.boss("The Cat", 1.0 - (final_ - 1) / 3.0)
			if final_ == 4:
				hud.boss("")
				hud.say("The boat swims! Get aboard!")
				cat.final = 0
				cat.bored = 99.0
				cat.goal = cat.home
				cat.go("wet")
			else:
				hud.say(["", "Wet paws! She hates that. Once more!", "She is furious. The last one!"][final_ - 1])
			_goal()
			return


## Forgets the ways up to something nobody needs any more.
func _forget_way(group: String) -> void:
	for id in ORDER:
		if parts[id].state != "done" and (CLIMBS[rooms.parts[id].where] == group or id == "candle" and group == "kitchen towel"):
			return
	var gone := whole.keys().filter(func(k): return whole[k].group == group)
	for k in gone:
		whole.erase(k)
	for k in whole:
		whole[k].roads = whole[k].roads.filter(func(e): return e.to not in gone)
	map_key = ""


func _begin_final() -> void:
	final_ = 1
	_pot_ways()
	if nib_look:  # Nib goes aboard
		nib.remove_child(nib_look)
		raft.deck.add_child(nib_look)
		nib_look.position = Vector3(1.2, Boat.Raft.TOP, -1.2)
		nib_look.rotation.y = 0.4
	nib.visible = false
	cat.final = 1
	hero.heal(0.5, "the boat is ready")
	hero.crumbs = maxi(hero.crumbs, 2)
	hud.talk("Nib", ["The boat is ready! But a boat needs water, and lots of it.", "Listen... she is coming. Stand beside a vessel full of water, and when she wiggles, jump away! Three times!"], func():
		if cat.mode in ["sleep"]:
			cat.go("wake")
		else:
			cat.go("come")
		hud.boss("The Cat", 1.0)
		_goal())


# ---- creatures and things to pick up ----------------------------------------------------------------------------------------
func _creatures(_r: RandomNumberGenerator) -> void:
	for f in rooms.foes:
		var w: Foe
		if f.kind == "spider":
			w = Foe.new("spider", {"look": Node3D.new() if blind else Lib.make("spider/spider_4a1e5465", 0.85), "tall": 0.85, "does": "wander", "roam": 6.0, "sight": 8.0, "nerve": 3.0, "leash": 16.0, "names": "spider"})
		else:
			w = Foe.new("wasp", {"look": Node3D.new() if blind else Lib.make("bee/wasp_cddd1a1d", 0.75), "tall": 0.75, "does": "wander", "roam": 3.5, "sight": 8.0, "keep": 0.0, "flies": 1.1, "nerve": 2.5, "leash": 12.0, "names": "wasp", "run": 3.6,
				"attacks": [{"do": "lunge", "wind": 0.6, "hit": 0.4, "rest": 1.0, "far": 4.5, "near": 0.8, "reach": 0.7, "dash": 7.0, "hurts": 0.09, "push": 2.0}]})
		w.position = f.at
		add_child(w)
		foes.append(w)


## Strawberries and crumbs, taken by touching them.
class Pick extends Node3D:
	var game: Node3D
	var kind := "crumb"
	var t := 0.0
	var gone := 0.0

	func step(d: float) -> void:
		t += d
		if gone > 0.0:
			gone -= d
			if gone <= 0.0:
				visible = true
			return
		var hero = game.hero
		var to: Vector3 = hero.global_position + Vector3.UP * 0.6 - global_position
		if absf(to.y) < 1.8 and Vector2(to.x, to.z).length() < 1.5:
			if kind == "heart":
				if Yard.health > 0.95:
					return
				hero.heal(0.4, "a strawberry")
				gone = 60.0
			else:
				if hero.crumbs >= 5:
					return
				hero.crumbs = mini(5, hero.crumbs + 2)
				game.hud.say("Crumbs! Throw them with Y, the cat loves them.")
				gone = 90.0
			Yard.treat("a strawberry" if kind == "heart" else "crumbs of cheese")
			Marks.burst(game, global_position + Vector3.UP * 0.8, "stars", 0.9)
			visible = false


func _things_to_eat() -> void:
	for t in rooms.treats:
		var p := Pick.new()
		p.game = self
		p.kind = t.kind
		p.position = t.at
		if not blind:
			if t.kind == "heart":
				var n: Node3D = Lib.make("strawberry/strawberry_9b42ef10", 1.3)
				p.add_child(n)
			else:
				var n: Node3D = Lib.make("food_and_utensils/cheese_6", 0.8)
				p.add_child(n)
		add_child(p)
		picks.append(p)
		if t.kind == "heart":
			Yard.thing(p, "strawberry", {"good": true, "size": Vector3.ONE})


func _died(_why: String) -> void:
	var at: Vector3 = hero.last_safe
	if hero.zone == "water" or at.distance_to(hero.global_position) > 25.0:
		at = hero.last_safe
	lose_parts(at + Vector3.UP * 0.05)
	hud.lives(maxi(0, hero.s.lives - hero.deaths))
	if final_ == 0 and cat.mode != "sleep":
		cat.bored = 99.0
		cat.go("home")
	_goal()


# ---- the flood ------------------------------------------------------------------------------------------------------------
func _flood() -> void:
	var a := Rect2()
	for s in house.rooms:
		a = house.rooms[s].rect if a.size == Vector2.ZERO else a.merge(house.rooms[s].rect)
	flood_zone = Area3D.new()
	flood_zone.collision_layer = 0
	flood_zone.collision_mask = 0
	flood_zone.add_to_group("zone")
	flood_zone.set_meta("kind", "water")
	flood_zone.set_meta("top", -1.0)
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(a.size.x, 2.0, a.size.y)
	flood_zone.add_child(c)
	flood_zone.position = Vector3(a.get_center().x, -2.0, a.get_center().y)
	add_child(flood_zone)
	if blind:
		return
	flood_look = MeshInstance3D.new()
	var m := PlaneMesh.new()
	m.size = a.size
	m.subdivide_width = 150
	m.subdivide_depth = 130
	flood_look.mesh = m
	var w := ShaderMaterial.new()
	w.shader = WATER
	w.set_shader_parameter("murk", 0.22)
	w.set_shader_parameter("shallow", Color(0.75, 0.9, 0.92))
	w.set_shader_parameter("deep", Color(0.16, 0.42, 0.48))
	w.set_shader_parameter("wave", 0.10)
	w.set_shader_parameter("shine", 0.08)
	w.set_shader_parameter("foam", 0.3)
	flood_look.material_override = w
	flood_look.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	flood_look.position = Vector3(a.get_center().x, -1.0, a.get_center().y)
	flood_look.visible = false
	add_child(flood_look)
	flood_dim = rooms.dim(m, flood_look.transform)
	flood_dim.visible = false


func _water(d: float) -> void:
	if flood_goal <= 0.0:
		return
	flood_now = move_toward(flood_now, flood_goal, (0.22 if final_ < 4 else 0.35) * d)
	flood_zone.collision_layer = 16
	flood_zone.position.y = flood_now - 1.0
	flood_zone.set_meta("top", flood_now)
	if flood_look:
		flood_look.visible = flood_now > 0.07
		flood_look.position.y = flood_now
		flood_dim.visible = flood_now > 0.3
		flood_dim.position.y = flood_now - 0.12
	for b in house.loose_things:  # light things swim
		if is_instance_valid(b) and b.global_position.y < flood_now:
			b.sleeping = false
			b.apply_central_force(Vector3.UP * b.mass * 24.0 * clampf((flood_now - b.global_position.y) / 0.6, 0.0, 1.6))
			b.linear_velocity *= 1.0 - 1.2 * d


# ---- the course of things ---------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	clock += d
	_tick += 1
	_water(d)
	if _tick % 5 == 0:
		_where()
	if _tick % 10 == 0:
		_corner(10.0 * d)
	if _tick % 30 == 1:
		_rest_far()
	_candle(d)
	if _tick % 4 == 0:
		for p in picks:
			p.step(4.0 * d)
	if final_ == 4 and flood_now > 1.2:
		var p: Vector3 = raft.to_local(hero.global_position)
		if absf(p.x) < 2.4 and absf(p.z) < 2.4 and p.y > 0.4 and p.y < 1.6 and hero.mode == "ground":
			_sail()
	if final_ == 5:
		hero.global_position = raft.to_global(Vector3(0.9, Boat.Raft.TOP + 0.02, 0.9))
		hero.face = raft.yaw
		hero.rotation.y = hero.face
		cam.yaw = lerp_angle(cam.yaw, raft.yaw + 0.42, 1.0 - exp(-1.7 * d))  # from astern: the hero before the sail, and where it goes
		cam.tilt = lerpf(cam.tilt, -0.24, 1.0 - exp(-1.7 * d))
		sail_time += d
		if sail_time > 7.5 and not finished:
			finished = true
			hud.finish(true, "Sailed away!", "%d minutes, %d lives left" % [int(clock / 60.0) + 1, maxi(0, hero.s.lives - hero.deaths)], func(): Yard.over(true))
	if _tick % 30 == 0:
		_goal()


var sail_time := 0.0
var finished := false


func _sail() -> void:
	final_ = 5
	Yard.gain(0.10, "the boat sails")
	Yard.did("float")
	hero.stop(true)
	hero.look.act("cheer", 1.5)
	raft.sailing = true
	var o: Dictionary = rooms.types.bath
	var door: Vector3 = o.door
	var hall: Dictionary = rooms.types.hall
	var far: float = hall.rect.position.y + 6.0 if door.z > hall.mid.z else hall.rect.end.y - 6.0
	var into := signf(hall.mid.x - door.x)
	raft.way = [Vector3(door.x - into * 9.0, 0, door.z), Vector3(door.x + into * 6.0, 0, door.z), Vector3(hall.mid.x, 0, door.z + signf(far - door.z) * 12.0), Vector3(hall.mid.x, 0, far)]
	hud.say("Farewell, giant! Farewell, cat!")
	hud.goal("")
	hud.mark(null)


## Whoever has not got anywhere on the floor for a long time, though nothing hunts him, stands in a corner the way does not know of. Then
## the teacher is told to go to some free place in sight first; from there the way is clear again.
var stay := Vector3.INF
var stay_for := 0.0
var aside := {}  # {at, left}

func _corner(d: float) -> void:
	var p := hero.global_position
	if aside:
		aside.left -= d
		if aside.left < 0.0 or p.distance_to(aside.at) < 1.8:
			aside = {}
			stay = p
			stay_for = 0.0
		return
	if p.distance_to(stay) > 2.6 or final_ > 0 or hud.waiting() or hero.mode == "dead" or cat.awake() and cat.global_position.distance_to(p) < 45.0:
		stay = p
		stay_for = 0.0
		return
	stay_for += d
	if stay_for < 11.0 or p.y > 2.0:
		return
	stay_for = 5.0
	var some := []
	for i in 16:
		var way := Vector3(cos(i * TAU / 16.0), 0, sin(i * TAU / 16.0))
		for far: float in [4.5, 8.0, 12.0]:
			var q := Vector3(p.x, 0, p.z) + way * far
			if house.inside(q) and house.free_at(q, 0.8, 0.35, 2.4) and house.free_way(Vector3(p.x, 0.05, p.z), q + Vector3.UP * 0.05, 0.2, 0.45, 2.0):
				some.append(q)
	if some:
		aside = {"at": some[Yard.r.randi() % some.size()], "left": 6.0}


## What is far away and out of sight holds still, to keep the game light.
func _rest_far() -> void:
	var p := hero.global_position
	for f in foes:
		if is_instance_valid(f):
			f.set_physics_process(f.global_position.distance_to(p) < 42.0)
	var bath_: Rect2 = rooms.types.bath.rect
	var near := bath_.grow(8.0).has_point(Vector2(p.x, p.z))
	for f in rooms.floats:
		f.set_physics_process(near)


func _where() -> void:
	var p := hero.global_position
	in_den = false
	for h in rooms.hides:
		if h.box.has_point(p + Vector3.UP * 0.5):
			in_den = true
	var c: Dictionary = rooms.carpet
	var in_carpet: bool = p.y < 1.5 and absf(p.x - c.at.x) < c.half.x and absf(p.z - c.at.z) < c.half.y
	var slow := Vector2(hero.velocity.x, hero.velocity.z).length() < 4.0
	var was := hidden_now
	hidden_now = in_den or in_carpet and slow
	hero.soft_floor = in_carpet or absf(p.x - rooms.types.hall.mid.x) < 6.0 and p.y < 1.0
	if hidden_now and not was and cat and cat.awake():
		Yard.did("hide")
	for m in piles:
		m.set_shader_parameter("who", p)
		if cat:
			m.set_shader_parameter("cat", cat.global_position)


func _candle(d: float) -> void:
	var p: Boat.Part = hero.has("candle")
	if p == null:
		return
	if hero.zone == "water" and hero._depth > 0.6:
		wetted()
	if p.lit:
		return
	var close := false
	for k in rooms.hob.plates:
		var at: Vector3 = rooms.hob.to_global(k.at)
		var far := Vector2(at.x - hero.global_position.x, at.z - hero.global_position.z).length()
		if k.heat > 0.55 and far < k.radius + 1.9 and absf(hero.global_position.y - at.y) < 1.2:
			close = true
	if close:
		p.heat += d / 1.3
		hud.bar("candle", p.heat)
		if p.heat >= 1.0:
			p.set_lit(true)
			hud.bar("candle", -1)
			Yard.did("light")
			Yard.did("in time")
			Marks.burst(self, hero.global_position + Vector3.UP * 2.0, "sparks", 1.2, Color(1, 0.7, 0.2))
			hud.say("It burns! Keep it dry on the way to the raft.")
			if not lamp_ok:
				lamp_ok = true
				Yard.gain(0.06, "lit the candle")
			_goal()
	elif p.heat > 0.0:
		p.heat = maxf(0.0, p.heat - 0.5 * d)
		hud.bar("candle", p.heat if p.heat > 0.0 else -1.0)


func _hint() -> void:
	var left := ORDER.filter(func(id): return parts[id].state != "done")
	if left.is_empty():
		return
	var lines := []
	for id in left.slice(0, 3):
		var s: Dictionary = rooms.parts[id]
		lines.append(s.name.capitalize().replace("The ", "The ") + ": " + PLACES[s.where] + ".")
	hud.talk("Nib", lines)


func _goal() -> void:
	if hud == null:
		return
	var text := ""
	var at = null
	var b: Boat.Part = hero.has("candle")
	if not talked:
		text = "Find five things for the boat"
	elif final_ == 0 and b and not b.lit:
		text = "Light the candle at a glowing hot plate"
		at = plate_at
	elif final_ == 0 and hero.burden:
		var more := _second()
		text = "Bring %s to the raft" % rooms.parts[hero.burden[0].id].name if more == "" else "Nearby: %s, %s" % [rooms.parts[more].name, PLACES[rooms.parts[more].where]]
		if hero.burden.size() == 2:
			text = "Bring both things to the raft"
		at = raft if more == "" else parts[more]
	elif final_ == 0:
		var id := _choice()
		if id:
			text = "Find %s: %s" % [rooms.parts[id].name, PLACES[rooms.parts[id].where]]
			at = parts[id]
	elif final_ < 4:
		text = "Lure the cat to the water (%d of 3)" % final_
		at = _pot()
	elif final_ == 4:
		text = "Step on the boat"
		at = raft
	if text != hud.aim_text:
		hud.goal(text)
	hud.mark(at, "")


func _pot() -> Node3D:
	var best: Node3D = null
	for v in pots:
		if v.full and (best == null or v == _last_spot.get("pot") or best != _last_spot.get("pot") and v.global_position.distance_to(hero.global_position) < best.global_position.distance_to(hero.global_position) - 4.0):
			best = v
	_last_spot.pot = best
	return best


## So close to a full vessel that the cat knocks it over when she pounces there.
func by_water(p: Vector3) -> bool:
	return pots.any(func(v): return v.full and Vector2(v.global_position.x - p.x, v.global_position.z - p.z).length() < v.radius + 3.2)


## The part to go for: the one chosen, else the nearest.
func _choice() -> String:
	if aim and parts[aim].state == "there":
		return aim
	var best := ""
	var least := 1e9
	for id in ORDER:
		var p: Boat.Part = parts[id]
		if p.state != "there":
			continue
		var far: float = p.global_position.distance_to(hero.global_position) + 2.0 * absf(p.global_position.y - hero.global_position.y)
		if far < least:
			least = far
			best = id
	aim = best
	return best


## With one thing on the back: is there another one that lies nearly on the way? "" when there is none.
func _second() -> String:
	if hero.burden.size() != 1:
		return ""
	if also and parts[also].state == "there":
		return also
	also = ""
	var home: Vector3 = rooms.harbour
	var least := 48.0
	var me := hero.global_position
	for id in ORDER:
		var p: Boat.Part = parts[id]
		if p.state != "there" or hero.has("candle") and rooms.parts[id].where == "bath floor":
			continue
		var at := p.global_position
		var detour := me.distance_to(at) + at.distance_to(home) - me.distance_to(home) + 0.6 * absf(at.y - me.y)
		if detour < least:
			least = detour
			also = id
	return also


# ---- for the teacher -------------------------------------------------------------------------------------------------------
func _extra_ways() -> void:
	var ring := []  # places around the raft, a third of a turn is never further than one can see
	for k in 6:
		var a: float = rooms.harbour_yaw + PI + k * TAU / 6.0
		var p: Vector3 = rooms.harbour + Vector3(sin(a) * 4.9, 0.2, cos(a) * 4.9)
		if house.free_at(p, 0.6, 0.5, 2.4):
			var n := "harbour" if k == 0 else "harbour, side %d" % k
			house.foot(n, p, 2.0, 4)
			if ring and ring[-1][0] == k - 1:
				Yard.road(ring[-1][1], n)
			if k == 5 and ring and ring[0][0] == 0:
				Yard.road(n, ring[0][1])
			ring.append([k, n])


## The whole map of places is large; told is only the part that matters now: this room, the hall, the room one is after, and
## the one piece of furniture one climbs. That keeps the search for a way short.
var whole := {}
var map_key := ""
var on := ""


func _keep_map() -> void:
	whole = Yard.spots
	map_key = ""
	for k: String in whole:
		var w: Dictionary = whole[k]
		w.room = house.room_at(w.pos)
		w.group = rooms.beside.get(k, "")
		if k.ends_with(" door"):
			w.room = rooms.types[k.trim_suffix(" door")].slot
	for c in rooms.climbs:
		for k in rooms.climbs[c]:
			for n in [k, k + " side"]:
				if whole.has(n):
					whole[n].group = c


func _map(goal: Vector3) -> void:
	if whole.is_empty():
		return
	var me := hero.global_position
	var a := house.room_at(me)
	var b := house.room_at(goal)
	if not lofty:
		on = ""
	elif hero.mode == "ground" and hero.is_on_floor() or on == "" and hero.mode != "climb":  # the furniture one is on
		var least := 1e9
		for k in whole:
			var w: Dictionary = whole[k]
			if w.group != "" and w.pos.y > 1.6:
				var far: float = w.pos.distance_squared_to(me)
				if far < least:
					least = far
					on = w.group
	var key := "%s %s %s %s" % [a, b, heading, on]
	if key == map_key:
		return
	map_key = key
	var some := [a, b, "H"] if a != b else [a]
	var z0 := -1e9  # of the hall only the stretch between the two doors
	var z1 := 1e9
	if a != b and a != "H" and b != "H":
		z0 = minf(house.rooms[a].door.z, house.rooms[b].door.z) - 9.0
		z1 = maxf(house.rooms[a].door.z, house.rooms[b].door.z) + 9.0
	var names := {}
	for k: String in whole:
		var w: Dictionary = whole[k]
		if w.room in some and (w.group == "" or w.group == heading or w.group == on):
			if w.room != "H" or w.pos.z > z0 and w.pos.z < z1:
				names[k] = true
	_mend(names, some, goal)
	var out := {}
	for k in names:
		var w: Dictionary = whole[k]
		out[k] = {"pos": w.pos, "radius": w.radius, "been": w.been, "roads": w.roads.filter(func(e): return names.has(e.to))}
	var thin := {}  # a road that another place lies on anyway need not be thought about
	for k: String in out:
		var some_ := []
		for e: Dictionary in out[k].roads:
			if not _spare(out, k, e):
				some_.append(e)
		thin[k] = some_
	for k: String in out:
		out[k].roads = thin[k]
	Yard.spots = out
	if not out.has(Yard.here):
		Yard.here = ""


## Every place told must know a way to the goal. One that is cut off would send whoever stands there straight through the walls: the hidden
## places that lie between are told too, and where there are none the place is left out.
func _mend(names: Dictionary, some: Array, goal: Vector3) -> void:
	var b := ""
	var least := 1e9
	for k: String in names:
		var d: Vector3 = whole[k].pos - goal
		var far := Vector2(Vector2(d.x, d.z).length(), 4.0 * d.y).length()  # as Yard measures
		if far < least:
			least = far
			b = k
	if b == "":
		return
	var back := {}
	for k: String in names:
		for e: Dictionary in whole[k].roads:
			if names.has(e.to):
				if not back.has(e.to):
					back[e.to] = []
				back[e.to].append(k)
	var known := {b: true}
	var line := [b]
	while line:
		for k: String in back.get(line.pop_back(), []):
			if not known.has(k):
				known[k] = true
				line.append(k)
	for k: String in names.keys():
		if known.has(k):
			continue
		var from := {k: ""}
		var next := [k]
		var end := ""
		while next and end == "" and from.size() < 200:
			var u: String = next.pop_front()
			for e: Dictionary in whole[u].roads:
				if whole.has(e.to) and not from.has(e.to) and whole[e.to].room in some:
					from[e.to] = u
					if known.has(e.to):
						end = e.to
						break
					next.append(e.to)
		if end == "":
			names.erase(k)
			continue
		while end != "":
			names[end] = true
			known[end] = true
			end = from[end]


func _spare(all: Dictionary, k: String, e: Dictionary) -> bool:
	if e.open.is_valid() or e.how not in ["walk", "drop"]:
		return false
	var p: Vector3 = all[k].pos
	var to: Vector3 = all[e.to].pos
	var far: float = Yard._gap(p, to)
	for x: Dictionary in all[k].roads:
		if x.how == e.how and x.to != e.to and not x.open.is_valid():
			var q: Vector3 = all[x.to].pos
			var a: float = Yard._gap(p, q)
			if a < far and a + Yard._gap(q, to) < 1.03 * far + 0.1 and all[x.to].roads.any(func(z): return z.to == e.to and z.how == "walk" and not z.open.is_valid()):
				return true
	return false


## The places beside the vessels, once they matter.
func _pot_ways() -> void:
	Yard.spots = whole
	for i in pots.size():
		var v: Boat.Vessel = pots[i]
		var best := Vector3.INF
		for k in 12:
			var a := k * TAU / 12.0
			var p := v.global_position + Vector3(cos(a), 0, sin(a)) * (v.radius + 2.0)
			if house.free_at(p, 1.6, 0.4, 3.0) and (best == Vector3.INF or p.distance_to(rooms.harbour) < best.distance_to(rooms.harbour)):
				best = p
		if best == Vector3.INF:
			best = v.global_position + (rooms.harbour - v.global_position).normalized() * (v.radius + 2.0)
		v.set_meta("beside", best)
		house.foot("pot %d" % i, best, 1.6)
	_keep_map()


## Metres on foot, through the doors.
func _walk(p: Vector3, q: Vector3) -> float:
	var a := house.room_at(p)
	var b := house.room_at(q)
	if a == b:
		return p.distance_to(q)
	var far := 0.0
	for k in [a, b]:
		if k != "H":
			far += p.distance_to(house.rooms[k].door)
			p = house.rooms[k].door
	return far + p.distance_to(q)


func _flee() -> Dictionary:
	var best := {}
	var least := 1e9
	for h in rooms.hides:
		if h.spot == "":
			continue
		var far := minf(_walk(hero.global_position, h.at + Vector3(0, 0, -2.6)), _walk(hero.global_position, h.at + Vector3(0, 0, 2.6))) if h.spot.ends_with(" hole") else _walk(hero.global_position, h.at)
		if far < least and (cat.global_position.distance_to(h.at) > 0.6 * far):
			least = far
			best = h
	if best.is_empty() or least > 45.0:
		return {}
	return {"what": "hide from the cat", "verb": "hide", "at": best.at, "radius": 1.0}


func wants() -> Array:
	var out := _wants()
	if out:
		var at = out[0].at
		_map(at.global_position if at is Node3D else at)
		_true_place()
	return out


## The way is measured from the place one is at, and that measure knows no walls: in a corner the nearest place may lie behind the wall, and
## the way would lead straight into it. Then this says which place is truly at hand.
func _true_place() -> void:
	var p := hero.global_position
	if p.y > 1.0 or Yard.spots.is_empty():
		return
	var room := house.room_at(p)
	var at := Yard.here
	if not Yard.spots.has(at) or Yard._gap(p, whole[at].pos) > 9.0:
		var near: String = Yard._near(p)
		if not Yard.spots.has(at) or Yard._gap(p, whole[at].pos) > 2.5 * Yard._gap(p, whole[near].pos) + 3.0:
			at = near
	if whole[at].room == room or room == "H" and at.ends_with(" door") or whole[at].pos.distance_to(p) < 2.0:
		return
	var some := []
	for k: String in Yard.spots:
		var w: Dictionary = whole[k]
		if w.pos.y < 1.0 and (w.room == room or room == "H" and k.ends_with(" door")):
			some.append([p.distance_squared_to(w.pos), k])
	some.sort()
	for x: Array in some.slice(0, 5):
		if house.free_way(Vector3(p.x, 0.05, p.z), whole[x[1]].pos + Vector3.UP * 0.05, 0.2, 0.45, 2.0):
			Yard.here = x[1]
			return
	if some:
		Yard.here = some[0][1]


func _wants() -> Array:
	lofty = hero.global_position.y > 1.6 + flood_now
	heading = ""
	if hud.waiting():
		return [hud.want()]
	if final_ == 5:
		return [{"what": "sail away", "verb": "wait", "at": raft, "radius": 3.0}]
	if final_ == 4:
		if flood_now < 1.15:
			return [{"what": "wait for the water", "verb": "wait", "at": raft, "radius": 4.0}]
		return [{"what": "get aboard", "verb": "go", "at": raft.global_position + Vector3.UP * 0.65, "radius": 1.2}]
	if final_ > 0:
		var v := _pot()
		if v:
			return [{"what": "lure the cat to the water %d" % final_, "verb": "lure", "at": v.get_meta("beside"), "radius": 1.4}]
	if final_ == 0 and cat.hunting() and hero.global_position.y < 5.0 and cat.global_position.distance_to(hero.global_position) < 30.0:
		var f := _flee()
		if f:
			return [f]
	if aside:
		return [{"what": "another way round", "verb": "go", "at": aside.at, "radius": 1.5}]
	if hero.burden:
		var b: Boat.Part = hero.has("candle")
		if b and not b.lit:
			heading = "kitchen towel"
			return [_light(b)]
		var more := _second()
		if more:
			heading = CLIMBS[rooms.parts[more].where]
			return [_seek(more)]
		b = hero.burden[0]
		var out: Vector3 = hero.global_position - rooms.harbour
		var side: Vector3 = rooms.harbour + Vector3(out.x, 0, out.z).limit_length(1000.0).normalized() * 3.7 + Vector3.UP * 0.2
		return [{"what": "bring " + rooms.parts[b.id].name, "verb": "bring", "at": side, "radius": 0.6, "press": "x" if hero.global_position.distance_to(side) < 3.0 else ""}]
	var id := _choice()
	if id == "":
		return []
	heading = CLIMBS[rooms.parts[id].where]
	return [_seek(id)]


func _light(b: Boat.Part) -> Dictionary:
	var hob = rooms.hob
	var hot: float = hob.plates[0].heat
	if hot < 0.3 and hob.left <= 0.0:
		return {"what": "turn the knob", "verb": "turn", "at": knob_at, "radius": 0.8, "press": "x" if hero.global_position.distance_to(knob_at) < 3.5 else ""}
	var at: Vector3 = hob.to_global(hob.plates[0].at + Vector3(0, 0, -hob.plates[0].radius - 1.0))
	return {"what": "light the candle", "verb": "light", "at": at, "radius": 0.5, "far": func(): return maxf(0.0, hero.global_position.distance_to(at) - 0.5) + 5.0 * (1.0 - b.heat)}


func _seek(id: String) -> Dictionary:
	var p: Boat.Part = parts[id]
	var s: Dictionary = rooms.parts[id]
	var me := hero.global_position
	var moved: bool = p.global_position.distance_to(s.at) > 3.0
	if not moved and (s.where == "drawer" or s.where == "desk"):
		var up_to: int = s.drawer if s.where == "drawer" else 3
		for k in up_to + 1:
			var w = rooms.drawers[k]
			if not w.pulled:
				var stand: Vector3 = w.handle.at
				return {"what": "pull open drawer %d" % (k + 1), "verb": "open", "at": stand, "radius": 0.7, "press": "x" if me.distance_to(stand) < 3.5 else ""}
			if w.now < w.open_to:
				return {"what": "wait for drawer %d" % (k + 1), "verb": "wait", "at": hero, "radius": 1.0}
	if not moved and s.where == "shelf" and me.y < s.at.y - 2.5:
		var t = rooms.toaster
		var top: Vector3 = t.to_global(Vector3(0, t.top, 0))
		if t.left > 0.0 or hero.mode == "air" and me.y > top.y + 1.0:
			return {"what": "wait on the toast", "verb": "ride", "at": top if t.left > 0.0 else s.at, "radius": 0.6}
		var lever: Vector3 = t.lever.at
		return {"what": "push the toaster down", "verb": "push", "at": lever, "radius": 0.7, "press": "x" if me.distance_to(lever) < 2.3 else ""}
	return {"what": "take " + s.name, "verb": "take", "at": p.global_position, "radius": 1.4, "press": "x" if me.distance_to(p.global_position) < 4.0 else ""}


# ---- for the eye -----------------------------------------------------------------------------------------------------------
var under: CanvasLayer


## The next game shall find the shadows as it knows them.
func _exit_tree() -> void:
	if not blind:
		RenderingServer.directional_shadow_atlas_set_size(ProjectSettings.get_setting("rendering/lights_and_shadows/directional_shadow/size", 4096), true)
		RenderingServer.directional_soft_shadow_filter_set_quality(ProjectSettings.get_setting("rendering/lights_and_shadows/directional_shadow/soft_shadow_filter_quality", 2))


## The picture turns green and sways while the eye itself is under water.
func _process(_d: float) -> void:
	if blind or cam == null:
		return
	if under == null:
		under = CanvasLayer.new()
		under.layer = 0
		var c := ColorRect.new()
		c.set_anchors_preset(Control.PRESET_FULL_RECT)
		c.mouse_filter = Control.MOUSE_FILTER_IGNORE
		var m := ShaderMaterial.new()
		m.shader = load("res://play/cat_and_giant/under.gdshader")
		c.material = m
		under.add_child(c)
		add_child(under)
	var eye := get_viewport().get_camera_3d()
	if eye:
		var p := eye.global_position
		var l: Vector3 = rooms.tub.affine_inverse() * p
		var in_tub: bool = p.y < rooms.water_top - 0.03 and p.y > 2.0 and Geometry2D.is_point_in_polygon(Vector2(l.x, l.z), rooms.shore)
		if in_tub:  # beside the tub, under its belly, one is not in the water
			var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(p, p + Vector3.UP * (rooms.water_top - p.y), 1))
			in_tub = hit.is_empty() or hit.collider != rooms.tub_body
		under.visible = p.y < flood_now - 0.03 or in_tub


func _dust() -> void:
	var p := CPUParticles3D.new()  # made without pictures too: it draws one number from the game's chance
	if blind:
		p.free()
		return
	p.use_fixed_seed = true
	p.seed = 11
	p.amount = 260
	p.lifetime = 9.0
	p.preprocess = 9.0
	p.emission_shape = CPUParticles3D.EMISSION_SHAPE_BOX
	p.emission_box_extents = Vector3(24, 11, 24)
	p.gravity = Vector3.ZERO
	p.initial_velocity_min = 0.1
	p.initial_velocity_max = 0.5
	p.direction = Vector3(0.4, 0.2, 0.3)
	p.spread = 180.0
	var q := QuadMesh.new()
	q.size = Vector2.ONE * 0.07
	p.mesh = q
	var m := StandardMaterial3D.new()
	m.billboard_mode = BaseMaterial3D.BILLBOARD_ENABLED
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.albedo_color = Color(1.0, 0.93, 0.78, 0.5)
	var gt := GradientTexture2D.new()
	gt.fill = GradientTexture2D.FILL_RADIAL
	gt.fill_from = Vector2(0.5, 0.5)
	gt.fill_to = Vector2(0.5, 0.0)
	gt.width = 32
	gt.height = 32
	gt.gradient = Gradient.new()
	gt.gradient.colors = PackedColorArray([Color(1, 1, 1, 1), Color(1, 1, 1, 0)])
	m.albedo_texture = gt
	p.material_override = m
	p.local_coords = false
	hero.add_child(p)
	p.position = Vector3(0, 8, 0)
