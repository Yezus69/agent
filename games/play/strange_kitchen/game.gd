extends "res://yard/game.gd"
## FIRST MORNING: a household robot in a home it has never seen makes breakfast for the right person before the family has to leave.
## layout.gd lays out the house, kitchen.gd the kitchen, furnish.gd everything else, things.gd makes the loose things, cook.gd knows what
## warmth does, robot.gd is the player, folk.gd and cat.gd live here too, mind.gd tells the teacher what one would want now, screen.gd draws.

const J := preload("res://play/strange_kitchen/joinery.gd")
const Food := preload("res://play/strange_kitchen/food.gd")
const Layout := preload("res://play/strange_kitchen/layout.gd")
const Kitchen := preload("res://play/strange_kitchen/kitchen.gd")
const Furnish := preload("res://play/strange_kitchen/furnish.gd")
const Light := preload("res://play/strange_kitchen/light.gd")
const Robot := preload("res://play/strange_kitchen/robot.gd")
const Things := preload("res://play/strange_kitchen/things.gd")
const Cook := preload("res://play/strange_kitchen/cook.gd")
const Gear := preload("res://play/strange_kitchen/gear.gd")
const Folk := preload("res://play/strange_kitchen/folk.gd")
const Cat := preload("res://play/strange_kitchen/cat.gd")
const Puddle := preload("res://play/strange_kitchen/puddle.gd")
const Use := preload("res://play/strange_kitchen/use.gd")
const Mind := preload("res://play/strange_kitchen/mind.gd")
const Screen := preload("res://play/strange_kitchen/screen.gd")
const Marks := preload("res://kit/marks.gd")
const UP := Vector3.UP
const LIVES := 3

const GROWN := [["ultimatemodularcharacters/casual_character", "m"], ["ultimatemodularcharacters/hoodie_character", "m"], ["ultimatemodularcharacters/beach_character", "m"], ["ultimatemodularcharacters/farmer", "m"], ["ultimatemodularcharacters/business_man", "m"],
	["ultimatemodularwomen/animated_woman", "f"], ["ultimatemodularwomen/animated_woman_8236", "f"], ["ultimatemodularwomen/suit", "f"]]
const HE := ["Otto", "Emil", "Bruno", "Anton", "Hugo", "Jonas", "Theo"]
const SHE := ["Ada", "Mira", "Greta", "Lotte", "Frida", "Nora", "Ines"]
const KIDS := ["Pip", "Juno", "Kit", "Lou", "Tove"]
const CATS := ["cat/grey_cat_f1b87a3c", "cat/toon_cat_free_b2bd1ee7", "cat/tuxedo_cat_animated_2_0_783fcb78", "cat/grey_cat_f1b87a3c"]

var easy := 1.0
var chance: RandomNumberGenerator
var plan
var house
var kitchen
var home
var light
var robot
var maker
var cook
var gear
var mind
var screen
var stove
var folk := []
var eater  # who gets the breakfast
var seat := {}
var other  # the other grown-up
var child
var cat
var dish := "omelette"
var things := []
var awake := []  # loose things on the move
var kinds := {}  # kind -> the things of it
var swinging := []  # cupboards that are open or moving
var uses := []
var vessels := []
var places := []
var need := []  # the kinds the recipe asks for
var hints := {}  # kind -> where the note says it is
var note_lines := []
var read := false  # the note has been read
var reading := false
var reading_for := 0.0
var locked := false
var lock: Node3D
var two_ways := false  # eggs from the larder and from the hens
var limit := 700.0
var clock := 0.0
var once := {}  # steps already paid for
var wish := {}  # what somebody wants now: {who, thing, kind, state: soon next on done late, left}
var wishes := []  # all that will be asked for, one after the other
var lives := LIVES
var calm := true  # the cat leaves needed things alone
var line := {"text": "", "left": 0.0, "who": ""}
var news := {"text": "", "left": 0.0}
var won := -1.0
var sent := 0.0  # seconds of the dark screen after being sent back
var ticks := 0
var walked := 0.0
var cools := {}
var smoke_in := 0.0
var changes := 0  # how often a thing was taken, put down or lost
var hens := []


func about() -> Dictionary:
	return {
		"title": "FIRST MORNING",
		"manual": "You are a household robot, switched on this morning in a home you have never seen. Find the kitchen and read the note on the fridge: it says what to cook, for whom, and by when they leave. Look into cupboards and drawers, fetch what the recipe needs - eggs, pan, bowl, whisk, butter, salt, a plate - and carry it to the stove, one thing in each hand. Crack the eggs, beat them, melt the butter on medium gas until it foams, pour, stir, fold, slide it onto the plate, turn the gas off, and set it down at the right person's place. On the way somebody will want something else. The bar is the family's trust: it sinks when you run into people or the cat, break things, spill, burn, or leave the gas on. When it is gone you are sent back to your dock; three times and you go back to the factory.",
		"buttons": {"zl": "left hand: take, put down", "zr": "right hand: take, put down", "x": "open, close, turn, read, talk", "a": "use what you hold: crack, beat, pour, stir, fold, give", "l": "look at the next thing", "r": "hurry", "b": "throw / clap at the cat"},
		"steer": "camera",
		"skills": [1.0, 1.0, 0.6, 0.0, 1.0, 1.0, 1.0],
		"minutes": 9,
	}


# ---- laying it out -------------------------------------------------------------------------------------------------------
func build(r: RandomNumberGenerator) -> void:
	easy = 1.0 - Yard.hard
	chance = Yard.r
	J.clean()
	Food.clean()
	var roll := r.randf()
	dish = "omelette" if roll < 0.55 else "scramble" if roll < 0.72 else "pancake" if roll < 0.87 else "boiled"
	need = Cook.DISHES[dish].needs.duplicate()
	limit = lerpf(560.0, 700.0, easy)
	calm = Yard.hard < 0.45
	plan = Layout.new()
	plan.make(r, easy)
	house = plan.h
	kitchen = Kitchen.new(self, house, "kitchen", r)
	kitchen.plan(easy)
	locked = plan.store == "larder" and r.randf() < lerpf(0.75, 0.25, easy)
	if locked:
		plan.store_door.shut = true
		plan.store_door.lock = "key"
		plan.store_door.colour = Color("6b7f73")
	add_child(house)
	house.raise()
	gear = Gear.new(self, r)
	home = Furnish.new(self, plan, r)
	home.doors()
	if kitchen.island and home.air("kitchen", 1.7, 1.86, 0.78) == null:
		kitchen.no_island()
	kitchen.style()
	kitchen.raise()
	stove = kitchen.stove
	if not home.table("kitchen", 4):
		home.table("living room", 4)
	_corners(r)
	for id in house.rooms:
		home.fill(id)
	home.outdoors()
	home.curtains()
	home.done()
	for c in kitchen.cups:
		c.busy = swinging
		uses.append(c)
	_knobs()
	gear.make_note(kitchen.note_at)
	maker = Things.new(r)
	cook = Cook.new()
	cook.setup(self, dish, easy)
	_machines(r)
	_stock(r)
	_family(r)
	_ways()
	_wish(r)
	_tell_ways()
	for t in get_children():
		if t is Place_:
			places.append(t)
	for u in stove.burners:
		places.append(u.place)
	for p in [gear.slot, gear.spout]:
		if p:
			places.append(p)
	light = Light.new()
	light.make(self, plan, home.lit, r)
	robot = Robot.new()
	robot.game = self
	add_child(robot)
	robot.put_at(home.dock.origin, _wake())
	_note()
	mind = Mind.new()
	mind.g = self
	mind.bot = robot
	_tell_yard()
	screen = Screen.new()
	screen.g = self
	add_child(screen)
	if J.seen:
		var arms = load("res://kit/hero_arms.gd").new()
		arms.hero = robot
		add_child(arms)
		robot.set_meta("arms", arms)
	say_news("Good morning. Find the kitchen and read the note on the fridge.", 7.0)


const Place_ := preload("res://play/strange_kitchen/place.gd")


## Corners of the kitchen that stand on the floor.
func _corners(r: RandomNumberGenerator) -> void:
	var k = home.nook("kitchen", 0.32, 0.34, 0.6, {"corner": true})
	if k == null:
		k = home.nook("hall", 0.32, 0.34, 0.6, {"corner": true})
	if k:
		var t: Transform3D = k.t * Transform3D(Basis(), Vector3(0, 0, 0.18))
		gear.make_bin(t)
		home._busy(house.room_of(t.origin + UP * 0.1), t, Vector2(0.15, 0.16))
	k = home.nook("kitchen", 0.56, 0.5, 0.3, {"corner": true})
	if k:
		var t: Transform3D = k.t * Transform3D(Basis(), Vector3(0, 0, 0.27))
		gear.make_cat_corner(t)
		home.cat_at = t.origin
	else:
		home.cat_at = home.table_at
	k = home.nook("kitchen", 0.3, 0.26, 0.2)
	if k:
		var t: Transform3D = k.t * Transform3D(Basis(), Vector3(0, 0, 0.14))
		gear.make_cat_bowl(t)
		home.bowl_at = t.origin
	gear.make_sink(kitchen.sink.at)


func _knobs() -> void:
	for i in 4:
		var k := Use.new()
		k.label = stove.burners[i].label
		k.big = 0.03
		k.word = func() -> String: return "turn the gas " + ["low", "to medium", "high", "off"][stove.burners[i].power]
		k.act = func() -> void: _turn(i)
		stove.burners[i].knob.add_child(k)
		k.position = Vector3(0, 0, 0.02)
		stove.burners[i].use = k
		uses.append(k)


func _turn(i: int) -> void:
	var was: int = stove.burners[i].power
	stove.turn(i)
	did("turn knob")
	if was == 0:
		did("light")
		burst(stove.burners[i].place.global_position, "sparks", 0.12, Color(0.5, 0.7, 1.0))


## Places on the worktop, the nearest to the stove last: those stay free for cooking.
func _tops() -> Array:
	var at: Vector3 = stove.global_transform * Vector3(0.5 * stove.wide, 0.9, 0.4)
	var all: Array = kitchen.tops.duplicate()
	all.sort_custom(func(a, b): return a.at.distance_to(at) > b.at.distance_to(at))
	return all


func _machines(r: RandomNumberGenerator) -> void:
	var all := _tops()
	var free := all.slice(0, maxi(1, all.size() - 5)).filter(func(t): return t.use == "")
	home._mix(free)
	var put := func(what: Callable) -> void:
		if free.is_empty():
			return
		var p: Dictionary = free.pop_at(r.randi() % free.size())
		p.use = "machine"
		what.call(Transform3D(Basis(UP, p.yaw), p.back.lerp(p.at, 0.12)))
	if dish in ["scramble", "boiled"] or r.randf() < 0.5:
		put.call(gear.make_toaster)
	put.call(gear.make_coffee)
	var corner: Array = kitchen.tops.filter(func(t): return t.use == "corner")
	for p in corner:
		var n := Lib.make(_any(["kitchen_objects/fruitbowl004", "kitchen_objects/plant006", "kitchen_objects/plant010", "kitchen_objects/utensilset003", "kitchen_objects/plant019"], r))
		add_child(n)
		n.global_transform = Transform3D(Basis(UP, p.yaw), p.at)
		var z := Lib.size(n)
		house.block(p.at + UP * 0.5 * z.y, Vector3(0.8 * z.x, z.y, 0.8 * z.z))


func _any(a: Array, r: RandomNumberGenerator):
	return a[r.randi() % a.size()]


# ---- where the things are --------------------------------------------------------------------------------------------------
func _add(t, dear := false) -> void:
	add_child(t)
	if not kinds.has(t.kind):
		kinds[t.kind] = []
	kinds[t.kind].append(t)
	t.awake = awake
	t.dear = dear
	things.append(t)
	if t.kind in ["bowl", "pan", "pot", "plate", "cup"]:
		vessels.append(t)


func _stock(r: RandomNumberGenerator) -> void:
	var hard: float = Yard.hard
	var store: String = plan.store
	var where := {
		"pan": ["top", "oven", "base"] if hard < 0.3 else ["base", "oven", "tall", "bottom"],
		"pot": ["base", "oven"] if hard < 0.3 else ["base", "tall", "bottom"],
		"bowl": ["board", "wall", "top"] if hard < 0.3 else ["wall", "base", "tall"],
		"plate": ["wall", "board"],
		"whisk": ["drawer"] if hard < 0.55 or r.randf() < 0.55 else ["child"],
		"spatula": ["drawer", "top"] if hard < 0.5 else ["drawer"],
		"spoon": ["drawer", "top"] if hard < 0.5 else ["drawer"],
		"salt": ["top", "board"] if hard < 0.4 else ["wall", "board", "drawer"],
		"butter": ["fridge"] if r.randf() < 0.8 else ["top"],
		"milk": ["fridge"],
		"flour": ["tall", "base"] if hard < 0.3 else ["store"],
		"honey": ["wall", "board"] if hard < 0.5 else ["store"],
		"bread": ["top", "store"],
		"herbs": ["garden"] if r.randf() < lerpf(0.9, 0.55, easy) else ["fridge"],
		"eggs": ["fridge"],
	}
	for k in where:
		where[k] = _shuffled(where[k], r)
	# something always has to be fetched from another part of the house
	var eggs_from := "store"
	if r.randf() < 0.4:
		eggs_from = "hens"
	two_ways = locked or r.randf() < 0.5
	where.eggs = [eggs_from]
	if dish == "omelette" and where.herbs == ["garden"] and r.randf() < 0.35 * easy:
		where.eggs = ["fridge"]
		two_ways = false
	for k in need:
		var t = maker.make("basket" if k == "eggs" and where.eggs[0] == "hens" else k)
		_add(t, true)
		hints[k] = _hide(t, where[k], r)
	if two_ways:
		var t = maker.make("eggs" if where.eggs[0] == "hens" else "basket")
		_add(t, true)
		var h := _hide(t, ["store" if where.eggs[0] == "hens" else "hens"], r)
		hints.eggs = hints.eggs + ", or " + h
	if locked:
		var t = maker.odd("dungeon_remastered/keyring_hanging", "larder key", 0.17, 0.1)
		t.kind = "key"
		t.hold = "top"
		_add(t, true)
		t.rest(home.hooks.origin - UP * 0.13, home.hooks.basis.get_euler().y + PI / 2)
		hints.key = "on the hooks in the hall"
		lock = Use.new()
		lock.label = "larder door"
		lock.big = 0.12
		var leaf = plan.store_door.leaf
		lock.word = func() -> String: return ("unlock the larder" if robot.has("key") else "locked: the key is missing") if leaf.shut else ""
		lock.act = func() -> void: _unlock(leaf)
		add_child(lock)
		var f: Transform3D = house.side("kitchen", plan.store_door.side_a if plan.store_door.a == "kitchen" else plan.store_door.side_b)
		var h: Dictionary = plan.store_door
		var mid := Vector3(h.mid, 1.02, h.at) if h.axis == "x" else Vector3(h.at, 1.02, h.mid)
		lock.global_position = mid + f.basis.z * 0.12 + f.basis.x * 0.36 * (1.0 if leaf.hinge > 0 else -1.0) * _sgn(leaf, f)
		uses.append(lock)
	# spares: what breaks can be replaced
	for k in ["bowl", "plate", "plate", "cup", "cup", "glass", "spoon", "catfood", "cloth"]:
		var t = maker.make(k)
		_add(t)
		_hide(t, {"bowl": ["base", "wall", "tall"], "plate": ["wall", "board", "tall"], "cup": ["board", "wall"], "glass": ["wall", "board"], "spoon": ["drawer"], "catfood": ["base", "tall", "wall"], "cloth": ["top", "drawer"]}[k], r)
	_clutter(r)


func _sgn(leaf, f: Transform3D) -> float:
	return signf((leaf.global_basis.x * leaf.hinge).dot(f.basis.x)) * (1.0 if leaf.hinge > 0 else -1.0)


func _shuffled(a: Array, r: RandomNumberGenerator) -> Array:
	var o := a.duplicate()
	for i in range(o.size() - 1, 0, -1):
		var k := r.randi() % (i + 1)
		var x = o[i]
		o[i] = o[k]
		o[k] = x
	return o


## Puts a thing where it is wanted, or where there is room. Answers in words where it is.
func _hide(t, options: Array, r: RandomNumberGenerator) -> String:
	for o in options + ["base", "wall", "tall", "drawer", "board", "top", "store"]:
		var w := _lay(t, o, r)
		if w:
			t.set_meta("where", w)
			return w
	return "somewhere"


func _lay(t, o: String, r: RandomNumberGenerator) -> String:
	match o:
		"top":
			var free := _tops().filter(func(p): return p.use == "")
			free = free.slice(0, maxi(0, free.size() - 4))
			if free.is_empty():
				return ""
			var p: Dictionary = free[r.randi() % free.size()]
			p.use = "thing"
			t.rest(p.at, p.yaw + r.randf_range(-0.5, 0.5))
			return "on the worktop"
		"board":
			var free: Array = kitchen.boards.filter(func(p): return not p.used)
			if free.is_empty() or t.size.z > 0.27 or t.size.y > 0.3:
				return ""
			var p: Dictionary = free[r.randi() % free.size()]
			p.used = true
			t.rest(p.at, p.yaw)
			return "on the open shelf"
		"store":
			var free: Array = home.shelves.filter(func(p): return not p.used and p.room == plan.store and p.y > 0.7 and p.y < 1.3)
			if free.is_empty():
				return ""
			var p: Dictionary = free[r.randi() % free.size()]
			p.used = true
			t.rest(p.at, p.yaw)
			return "in the " + plan.store
		"hens":
			var h: Transform3D = home.garden.hens
			var at := h * Vector3(0.0, 0.0, 0.0)
			var f := h * Vector3(1.0 * (1.0 if r.randf() < 0.5 else -1.0), 0.0, -0.5 * home.garden.hen_size.z - 0.25)
			at = f
			var b := J.new()
			b.box(J.stuff("wood/wood_planks", 1.0), Vector3(0, 0.36, 0), Vector3(0.4, 0.04, 0.34), 0.005)
			for sx: float in [-0.16, 0.16]:
				for sz: float in [-0.13, 0.13]:
					b.box(J.stuff("wood/wood_planks", 1.0), Vector3(sx, 0.17, sz), Vector3(0.05, 0.34, 0.05), 0.004)
			var n := b.node()
			add_child(n)
			n.global_position = at
			house.block(at + UP * 0.19, Vector3(0.4, 0.38, 0.34))
			t.rest(at + UP * 0.38, 0.3)
			return "with the hens in the garden"
		"garden":
			var h: Transform3D = home.garden.herbs
			t.rest(h * Vector3(r.randf_range(-0.4, 0.4), 0.2, 0.22), h.basis.get_euler().y)
			if t.look:
				t.look.rotation.x = PI / 2
				t.look.position.y = 0.06
			return "in the herb bed in the garden"
		"child":
			var free: Array = home.toys.filter(func(p): return house.room_of(p + UP * 0.1) == plan.kid)
			if free.is_empty():
				return ""
			var p: Vector3 = free[r.randi() % free.size()]
			home.toys.erase(p)
			t.rest(p, r.randf() * TAU)
			return ("in the child's room" if plan.kid == "child's room" else "in the living room")
	var fits: Array = kitchen.cups.filter(func(c): return _suits(t, c, o))
	while fits:
		var c = fits.pop_at(r.randi() % fits.size())
		if c.put_in(t, r, true):
			return "in the " + name_cup(c)
	return ""


func _suits(t, c, o: String) -> bool:
	if c.shelf.all(func(s): return s[1]):
		return false
	match o:
		"drawer": return c.kind == "drawer" and t.size.y < minf(c.high - 0.06, 0.15) and maxf(t.size.x, t.size.z) < 0.36
		"bottom": return c.kind == "drawer" and c.high > 0.22 and c.wide > 0.4 and t.size.y < c.high - 0.06
		"base", "wall", "tall", "fridge", "oven": return c.kind == o
	return false


## "the drawer by the stove"
func name_cup(c) -> String:
	if c.kind in ["fridge", "freezer", "oven", "tall"] or c.label.contains("sink") or c.label.contains("island"):
		return c.label
	var p: Vector3 = c.point()
	var best := ""
	var least := 1e9
	for q in [["stove", stove.global_transform * Vector3(0.5 * stove.wide, 0.9, 0.5)], ["sink", kitchen.sink.at], ["fridge", kitchen.fridge.point()]]:
		var d := Vector2(p.x - q[1].x, p.z - q[1].z).length()
		if d < least:
			least = d
			best = q[0]
	return "%s by the %s" % [c.label, best]


## The ordinary things of a household that nobody asks for today.
func _clutter(r: RandomNumberGenerator) -> void:
	var dry := [["kitchen_objects/jar006", "jar"], ["kitchen_objects/jar007", "jar"], ["kitchen_objects/jar010", "jar"], ["kitchen_objects/jar016", "jar"], ["kitchen_objects/jar024", "jar"], ["food_and_utensils/cereal_13", "cereals"], ["food_and_utensils/boxed_food_0", "box"], ["food_and_utensils/canned_food_0", "tin"], ["food_and_utensils/canned_food_4", "tin"],
		["kitchen_objects/oilbottle001", "oil"], ["kitchen_objects/vinegarbottle001", "vinegar"], ["kitchen_objects/cinnamon001", "cinnamon"], ["food_and_utensils/jam_0", "jam"], ["food_and_utensils/jam_3", "jam"], ["food_and_utensils/teapot_0", "teapot"], ["kitchen_objects/peppershaker001", "pepper"]]
	var cold := [["food_and_utensils/ketchup_0", "ketchup"], ["kitchen_objects/mustard001", "mustard"], ["food_and_utensils/boxed_drink_0", "juice"], ["food_and_utensils/yogurt_1", "yoghurt"], ["food_and_utensils/cheese_0", "cheese"], ["food_and_utensils/tomato_0", "tomato"], ["food_and_utensils/bell_pepper_0", "pepper"], ["food_and_utensils/lemon_0", "lemon"], ["kitchen_objects/juice002", "juice"], ["kitchen_objects/lettuce004", "lettuce"], ["food_and_utensils/can_0", "can"]]
	var low := [["food_and_utensils/potato_0", "potato"], ["food_and_utensils/onion_0", "onion"], ["food_and_utensils/apple_0", "apple"]]
	var have := func(e: Array) -> bool: return not Lib.find(e[0]).is_empty()
	for c in kitchen.cups:
		var list: Array = cold if c.kind in ["fridge", "freezer"] else low if c.kind == "drawer" and c.high > 0.25 else dry
		if c.kind == "oven" or c.kind == "drawer" and c.high <= 0.25:
			continue
		for i in r.randi_range(1, 5 if c.kind == "fridge" else 2):
			var e: Array = list[r.randi() % list.size()]
			if not have.call(e):
				continue
			var t = maker.odd(e[0], e[1], 0.0, 0.35, 4.5)
			if t.size.y > (0.26 if c.kind != "drawer" else c.high - 0.07):
				t.free()
				continue
			_add(t)
			if not c.put_in(t, r, false):
				things.erase(t)
				kinds[t.kind].erase(t)
				t.free()
				break
	for p in kitchen.boards:
		if not p.used and r.randf() < 0.75:
			var e: Array = dry[r.randi() % dry.size()]
			var t = maker.odd(e[0], e[1], 0.0, 0.35, 4.5)
			if t.size.y > 0.3 or t.size.z > 0.24:
				t.free()
				continue
			_add(t)
			t.rest(p.at, p.yaw)
			p.used = true
	for p in home.shelves:
		if p.used or r.randf() < 0.3:
			continue
		var e: Array = (dry + low)[r.randi() % (dry.size() + low.size())]
		var t = maker.odd(e[0], e[1], 0.0, 0.35, 4.5)
		if t.size.y > 0.34:
			t.free()
			continue
		_add(t)
		t.rest(p.at, p.yaw + r.randf_range(-0.4, 0.4))
		p.used = true
	var fruit := [["food_and_utensils/apple_0", "apple"], ["food_and_utensils/orange_0", "orange"], ["food_and_utensils/lemon_0", "lemon"], ["food_and_utensils/pear_0", "pear"]]
	var free := _tops().filter(func(p): return p.use == "")
	free = free.slice(0, maxi(0, free.size() - 5))
	for p in free:
		if r.randf() < 0.55:
			var e: Array = (fruit + dry)[r.randi() % (fruit.size() + dry.size())]
			var t = maker.odd(e[0], e[1], 0.0, 0.35, 3.8)
			_add(t)
			t.rest(p.back.lerp(p.at, 0.3), p.yaw + r.randf_range(-0.6, 0.6))
			p.use = "thing"


# ---- who lives here --------------------------------------------------------------------------------------------------------------
func _family(r: RandomNumberGenerator) -> void:
	var all := _shuffled(GROWN, r)
	var names := {"m": _shuffled(HE, r), "f": _shuffled(SHE, r)}
	var chairs: Array = home.seats.filter(func(s): return s.kind == "chair" and s.room != "garden")
	var far: Array = home.seats.filter(func(s): return not s in chairs)
	seat = chairs[r.randi() % chairs.size()] if r.randf() < lerpf(0.25, 0.75, easy) or far.is_empty() else far[r.randi() % far.size()]
	for i in 2:
		var f := Folk.new()
		var who: Array = all[i]
		f.setup(self, names[who[1]].pop_back(), who[0], r.randf_range(1.62, 1.82))
		add_child(f)
		folk.append(f)
	eater = folk[0]
	other = folk[1]
	eater.sit(seat)
	seat.mat.who = eater
	# the other one: at the table too, elsewhere, or on their feet
	var free: Array = home.seats.filter(func(s): return not s.taken)
	if free and r.randf() < 0.6:
		var s: Dictionary = free[r.randi() % free.size()]
		other.sit(s)
		s.mat.who = other
	else:
		var id := "living room"
		var m: Dictionary = house.rooms[id]
		var at := Vector3(0.5 * (m.x0 + m.x1), m.y, 0.5 * (m.z0 + m.z1))
		var p := _free_floor(id, at)
		other.global_position = p
		other.yaw = r.randf() * TAU
		other.rotation.y = other.yaw
		Lib.play(other.model, "idle", 0.0)
		other.pace = 0.95 if Yard.hard > 0.25 else 0.0
	child = Folk.new()
	child.setup(self, _any(KIDS, r), _any(["child/puppet_kid_b30af4c1", "ultimate_animated_characters/casual2_male", "ultimate_animated_characters/casual3_female", "ultimate_animated_characters/casual_female"], r), r.randf_range(1.06, 1.18), "child")
	add_child(child)
	folk.append(child)
	child.pace = lerpf(2.4, 1.7, easy)
	child.shy = lerpf(0.6, 1.15, easy)
	var kid_room: String = plan.kid if house.rooms[plan.kid].level == 0 else "hall"
	var km: Dictionary = house.rooms[kid_room]
	var kid_at := Vector3(0.5 * (km.x0 + km.x1), km.y, 0.5 * (km.z0 + km.z1))
	var dock: Vector3 = home.dock.origin
	if house.room_of(dock + UP * 0.1) == kid_room:  # not in front of the robot's nose when it wakes
		kid_at.x = km.x0 + 0.7 if dock.x > kid_at.x else km.x1 - 0.7
		kid_at.z = km.z0 + 0.7 if dock.z > kid_at.z else km.z1 - 0.7
	child.global_position = _free_floor(kid_room, kid_at)
	child.rest = r.randf_range(4.0, 9.0)
	Lib.play(child.model, "idle", 0.0)
	var b := Lib.make(_any(["platformer/ball_blue", "platformer/ball_red", "platformer/ball_yellow"], r), 0.22)
	child.add_child(b)
	b.position = Vector3(0.1, 0.0, -0.42)
	cat = Cat.new()
	cat.setup(self, _any(CATS, r))
	add_child(cat)
	cat.global_position = home.cat_at + UP * 0.05
	cat.yaw = r.randf() * TAU
	cat.wild = lerpf(0.75, 0.2, easy)
	cat.clock = r.randf_range(10.0, 25.0)
	for f in folk:
		vessels.append(f)
		uses.append(f)


func _free_floor(id: String, p: Vector3) -> Vector3:
	for k in 60:
		var a := k * 2.4
		var q := p + Vector3(cos(a), 0, sin(a)) * 0.09 * k
		if house.free_spot(id, q, 0.3):
			return q
	return p


## What somebody will ask for in the middle of it, and what the one who waits for his breakfast would like with it.
func _wish(r: RandomNumberGenerator) -> void:
	var kind: String = ["glasses", "newspaper", "toy", "coffee"][r.randi() % 4]
	var who = child if kind == "toy" else (other if r.randf() < 0.6 else eater)
	wishes.append(_new_wish(kind, who, r))
	var q := RandomNumberGenerator.new()
	q.seed = hash([r.seed, "and then"])
	wishes.append(_new_wish("coffee" if kind != "coffee" else ["glasses", "newspaper"][q.randi() % 2], eater, q))
	wish = wishes[0]


func _new_wish(kind: String, who, r: RandomNumberGenerator) -> Dictionary:
	var w := {"kind": kind, "who": who, "thing": null, "state": "soon", "left": lerpf(95.0, 170.0, easy), "wait": r.randf_range(1.5, 4.0), "where": ""}
	if kind == "coffee":
		return w
	var t
	match kind:
		"glasses":
			t = maker.odd("apparel_personal_items/round_spectacles", "glasses", 0.0, 0.05)
		"newspaper":
			var b := J.new()
			b.box(J.paint(Color("e6e1d3"), 0.95), Vector3(0, 0.009, 0), Vector3(0.21, 0.018, 0.29), 0.004)
			for i in 9:
				b.box(J.paint(Color("6d6a62"), 0.95), Vector3(-0.045 if i % 2 else 0.05, 0.0184, -0.07 + i * 0.022), Vector3(0.08, 0.001, 0.007), 0.0)
			b.box(J.paint(Color("2a2926"), 0.95), Vector3(0, 0.0184, -0.115), Vector3(0.16, 0.001, 0.026), 0.0)
			t = Things.Thing.new()
			t.dress("odd", "newspaper", b.node(), Vector3(0.21, 0.02, 0.29), 0.2)
			t.hold = "top"
			t.tail = 0.08
		"toy":
			t = maker.odd(_any(["duck/duck_72522ee3", "toy_train/happy_engine", "teddy_bear/teddy_1d928e3d"], r), "toy", 0.2, 0.2)
			t.label = "toy"
	t.kind = "wish"
	t.lit = maker.lit
	_add(t, true)
	# it lies in another room than the one who misses it
	var room: String = house.room_of(who.global_position + UP * 0.2)
	var free: Array = home.toys.filter(func(p): return house.room_of(p + UP * 0.1) != room and house.in_reach(p))
	if easy > 0.6:  # near by when it is easy
		var near: Array = free.filter(func(p): return absf(p.y - house.rooms.kitchen.y) < 1.5)
		if near:
			free = near
	if free.is_empty():
		free = home.toys.filter(func(p): return house.in_reach(p))
	var p: Vector3
	if free:
		p = free[r.randi() % free.size()]
		home.toys.erase(p)
		t.rest(p, r.randf() * TAU)
	else:
		_hide(t, ["board", "top"], r)
		p = t.global_position
	w.thing = t
	w.where = house.room_of(t.global_position + UP * 0.1)
	return w


# ---- the ways, for the teacher ---------------------------------------------------------------------------------------------------
func _ways() -> void:
	var by_need := range(kitchen.fronts.size())  # the stove and the fridge first, then one every metre
	by_need.sort_custom(func(a, b): return ["stove", "fridge", "sink"].find(kitchen.fronts[a][1]) > ["stove", "fridge", "sink"].find(kitchen.fronts[b][1]) or a < b and ["stove", "fridge", "sink"].find(kitchen.fronts[a][1]) == ["stove", "fridge", "sink"].find(kitchen.fronts[b][1]))
	for i in by_need:
		var f: Array = kitchen.fronts[i]
		if house.free_spot("kitchen", f[0], 0.2) and not house.rooms.kitchen.spots.any(func(s): return house.spots[s].at.distance_to(f[0]) < 0.95):
			house.spot("at the %s %d" % [f[1], i], f[0], "kitchen")
	for s in home.seats:
		if s.room in house.rooms:
			house.spot("by the %s %d" % [s.kind, home.seats.find(s)], s.stand, s.room)
	house.ways()
	# the garden
	var out: Transform3D = home.garden.frame
	var door := ""
	for k in house.spots:
		if k.begins_with("garden > "):
			door = k
	var p := {"terrace": out * Vector3(0, 0, 1.9), "garden": out * Vector3(0, 0, 3.4), "herb bed": home.garden.herbs * Vector3(0, 0, 0.0), "hen house": home.garden.hens * Vector3(0, 0, -0.5 * home.garden.hen_size.z - 0.85)}
	var toward: Vector3 = (p["garden"] - p["herb bed"]).normalized()
	p["herb bed"] = home.garden.herbs * Vector3(0, 0, 0) + out.basis.z * -0.85
	for k in p:
		house.spot(k, Vector3(p[k].x, 0, p[k].z))
	for w in [[door, "terrace"], ["terrace", "garden"], ["garden", "herb bed"], ["terrace", "herb bed"], ["garden", "hen house"]]:
		house.roads.append([w[0], w[1], "walk", Callable()])
	if seat.room == "garden":
		house.spot("garden table", Vector3(seat.stand.x, 0, seat.stand.z))
		house.roads.append(["terrace", "garden table", "walk", Callable()])
	house.draw_map("kitchen", 0.14)
	# the round trips of those who walk about
	var names := []
	for id in house.rooms:
		if house.spots.has(id) and house.rooms[id].level == 0 and not house.rooms[id].use in ["larder", "bath", "laundry", "hall"]:  # nobody stands about in the hall
			names.append(id)
	child.home = names
	other.home = names
	child.here = _near_spot(child.global_position)
	other.here = _near_spot(other.global_position)


## The whole house is told, for whoever gets into a room where there is nothing to do must find his way out again, and a place of its own
## before everything that is needed and lies outside the kitchen.
func _tell_ways() -> void:
	house.join("the dock", home.dock.origin, house.room_of(home.dock.origin + UP * 0.1))
	for t in things:
		if t.dear and not house.inside("kitchen", t.global_position):
			house.stand_by("by the " + t.label, t.global_position)
	house.tell()


func _near_spot(p: Vector3) -> String:
	var best := ""
	var l := 1e9
	var room: String = house.room_of(p + UP * 0.1)
	for k in house.spots:
		if room != "" and house.spots[k].room != room:
			continue
		var d: float = house.spots[k].at.distance_to(p) + 4.0 * absf(house.spots[k].at.y - p.y)
		if d < l:
			l = d
			best = k
	return best


## The way from one place to another along the roads of the house: names of places.
func route_names(a: String, b: String, any := false) -> Array:
	if a == b or not house.spots.has(a) or not house.spots.has(b):
		return []
	var cost := {a: 0.0}
	var from := {}
	var open := [a]
	while open:
		var k: String = open[0]
		for o in open:
			if cost[o] < cost[k]:
				k = o
		open.erase(k)
		if k == b:
			break
		for w in house.roads:
			var to: String = w[1] if w[0] == k else (w[0] if w[1] == k else "")
			if to == "" or not any and (w[2] == "climb" or w[3].is_valid() and not w[3].call()):
				continue
			var c: float = cost[k] + house.spots[k].at.distance_to(house.spots[to].at)
			if c < cost.get(to, 1e9):
				cost[to] = c
				from[to] = k
				if to not in open:
					open.append(to)
	if not from.has(b):
		return []
	var out := []
	var k := b
	while k != a:
		out.push_front(k)
		k = from[k]
	return out


func _tell_yard() -> void:
	for t in things:
		if t.dear:
			Yard.thing(t, t.label, {"good": true, "use": true, "size": t.size})
	for c in kitchen.cups:
		Yard.thing(c, c.label, {"use": true, "size": Vector3(c.wide, c.high, 0.1)})
	for u in stove.burners:
		Yard.thing(u.use, "knob", {"use": true, "size": Vector3.ONE * 0.05})
	Yard.thing(gear.note, "note", {"good": true, "use": true, "size": Vector3(0.17, 0.22, 0.02)})
	for f in folk:
		Yard.thing(f, "person" if f.age == "adult" else "child", {"use": true, "hurts": true, "size": Vector3(0.5, f.tall, 0.5)})
	Yard.thing(cat, "cat", {"hurts": true, "size": Vector3(0.14, 0.3, 0.4)})
	if lock:
		Yard.thing(lock, "locked door", {"use": true, "size": Vector3(0.9, 2.0, 0.1)})


func _note() -> void:
	var room: String = {"garden": "on the terrace"}.get(seat.room, "in the " + seat.room)
	var where: String = {"chair": "at the table", "sofa": "on the sofa", "bed": "in bed"}[seat.kind] + ", " + room
	if seat.room == "garden":
		where = "on the terrace in the garden"
	note_lines = ["Good morning, robot!", "Please make %s for %s," % [Cook.DISHES[dish].title, eater.label.to_upper()], "%s." % where]
	note_lines.append("Eggs: %s." % hints.eggs)
	if locked:
		note_lines.append("The larder key hangs %s." % hints.key)
	var tell_ := []
	for k in need:
		if k == "eggs":
			continue
		var t = first(k)
		var out: bool = t and not house.inside("kitchen", t.global_position)
		if out or r_tell(k):
			tell_.append("%s: %s." % [t.label.capitalize(), hints[k]])
	note_lines += tell_.slice(0, 6)
	note_lines.append("We leave at 8. Please leave the gas OFF!")


func r_tell(k: String) -> bool:  # how much the note gives away
	return Yard.hard < 0.35 and k in ["pan", "pot", "bowl"] or Yard.hard < 0.15


# ---- each step -----------------------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	if robot == null:
		return
	ticks += 1
	if sent > 0.0:
		sent -= d
	if won >= 0.0:
		won -= d
		if won < 0.0:
			Yard.over(true, "breakfast is served")
			won = 1e9
	elif not Yard.ended:
		clock += d
		if clock >= limit:
			say_news("They had to leave without breakfast.", 9.0)
			Yard.over(false, "too late: the family has left")
	if reading:
		reading_for += d
		if (Input.is_action_just_pressed("a") or Input.is_action_just_pressed("x")) and reading_for > 0.5 or reading_for > 14.0:
			reading = false
	robot.stop = reading or Yard.ended > 0
	robot.tick(d)
	for c in swinging.duplicate():
		c.step(d)
		if c.held and c.to < 0.5:
			swinging.erase(c)
	_doors(d)
	for f in folk:
		f.step(d, robot)
	cat.step(d, robot)
	if awake:
		_loose(d)
	if ticks % 3 == 0:
		stove.step(3.0 * d)
		cook.step(3.0 * d)
		gear.step(3.0 * d)
		_floor(3.0 * d)
		_wishes(3.0 * d)
	_hens(d)
	for k in cools:
		cools[k] -= d
	line.left = maxf(0.0, line.left - d)
	news.left = maxf(0.0, news.left - d)
	smoke_in = maxf(0.0, smoke_in - 0.06 * d)
	if ticks % 6 == 0:
		_care(6.0 * d)
		if J.seen:
			for v in vessels:
				if "food" in v and v.has_method("show_food") and (v.kind in ["pan", "pot"] or v.kind in ["plate", "cup"] and v.hand != ""):
					v.show_food()
	if robot.has_meta("arms"):
		robot.get_meta("arms").step(d)
	if robot.global_position.y < -7.0:
		robot.put_at(home.dock.origin, _wake())
		lose(0.3, "fell out of the house")


func _doors(d: float) -> void:
	var who := [[robot.global_position + UP * 0.9, 0.25, robot.velocity]]
	for f in folk:
		if f.pace > 0.0:
			who.append([f.global_position + UP * 0.9, 0.22, -f.global_basis.z * f.pace])
	for l in house.leaves:
		l.step(d, who)


## Loose things: what falls too hard breaks.
func _loose(_d: float) -> void:
	for t in awake.duplicate():
		if not is_instance_valid(t) or t.freeze or t.hand != "":
			awake.erase(t)
			continue
		var v: Vector3 = t.linear_velocity
		var hit: float = (t.was - v).length()
		if t.was.length() > 0.75 * t.hard and hit > 0.7 * t.hard:
			smash(t, hit)
			continue
		t.was = v
		if t.global_position.y < -8.0:
			t.rest(home.table_at + UP * (home.table_top + 0.02), 0.0)
		t.calm = t.calm + _d if v.length_squared() < 0.0025 else 0.0
		if t.calm > 0.7:  # it lies still: from now on it stands like a stone until somebody touches it
			t.collision_mask |= 2
			t.freeze = true
			awake.erase(t)


func smash(t, _hit: float) -> void:
	var at: Vector3 = t.global_position
	burst(at + UP * 0.05, "leaves", 0.24, t.shards)
	burst(at + UP * 0.08, "sparks", 0.09, t.shards)
	did("break")
	if t.wet == "egg" or t.kind in ["bowl", "plate"] and t.holds_food():
		spill(at, "egg", 0.34)
	elif t.wet != "":
		spill(at, t.wet, 0.42)
	elif t.kind == "cup" and t.food.get("full", 0.0) > 0.2:
		spill(at, "coffee", 0.24)
	_shards(at, t.shards)
	say_news("The %s is broken!" % t.label, 3.0)
	if t.kind == "plate" and not t.food.get("dish", "") in ["", "toast"]:
		lose(0.25, "dropped the breakfast")
	elif t.kind == "bowl" and t.holds_food():
		lose(0.2, "there go the eggs")
	else:
		lose(0.10 if t.dear else 0.07, "broke the " + t.label)
	for w in wishes:
		if t.kind == "wish" and w.thing == t and w.state in ["soon", "next", "on"]:
			w.state = "late"
			say(w.who, "Oh no... that was mine.")
	lost(t)
	if t.kind in need and first(t.kind) == null:
		_again(t.kind)
	if wish.kind == "coffee" and wish.state == "on" and wish.thing == t:
		if first("cup") == null:
			_again("cup")
		wish.thing = first("cup")


## Another one of what is gone for good, somewhere else in the kitchen.
func _again(k: String) -> void:
	var t = maker.make(k)
	_add(t, true)
	hints[k] = _hide(t, {"eggs": ["fridge", "store"], "butter": ["fridge"], "milk": ["fridge"]}.get(k, ["wall", "base", "drawer"]), chance)
	Yard.thing(t, t.label, {"good": true, "use": true, "size": t.size})
	tell("There is another %s %s" % [t.label, hints[k]])


## A thing is used up or broken.
func lost(t) -> void:
	changes += 1
	things.erase(t)
	kinds.get(t.kind, []).erase(t)
	vessels.erase(t)
	Yard.forget(t)
	if t.home:
		t.home.take_out(t)
	if t.place:
		t.place.holds = null
	if robot.left == t:
		robot.left = null
		robot.arm.left.do = ""
	if robot.right == t:
		robot.right = null
		robot.arm.right.do = ""
	if robot.pin == t:
		robot.pin = null
	t.queue_free()


func _shards(at: Vector3, c: Color) -> void:
	if not J.seen:
		return
	var b := J.new()
	var q := RandomNumberGenerator.new()
	q.seed = int(at.x * 1000.0) + ticks
	for i in 14:
		var a := q.randf() * TAU
		var l := 0.05 + 0.4 * q.randf()
		b.box(J.paint(c, 0.25), Transform3D(Basis.from_euler(Vector3(q.randf_range(-0.3, 0.3), q.randf() * TAU, q.randf_range(-0.3, 0.3))), Vector3(cos(a) * l, 0.006, sin(a) * l)), Vector3(q.randf_range(0.02, 0.06), 0.005, q.randf_range(0.015, 0.04)), 0.001)
	var n := b.node()
	add_child(n)
	n.global_position = Vector3(at.x, _floor_at(at), at.z)


func _floor_at(p: Vector3) -> float:
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(p + UP * 0.1, p - UP * 4.0, 1))
	return hit.position.y if hit else 0.0


func spill(at: Vector3, what: String, wide: float) -> void:
	var p := Puddle.new()
	p.setup(what, wide)
	add_child(p)
	p.global_position = Vector3(at.x, _floor_at(at) + 0.001, at.z)
	vessels.append(p)
	Yard.thing(p, "spill", {"hurts": true, "size": Vector3(2.0 * wide, 0.05, 2.0 * wide)})


func _floor(_d: float) -> void:
	for v in vessels:
		if v.kind == "puddle" and Vector2(v.global_position.x - robot.global_position.x, v.global_position.z - robot.global_position.z).length() < v.wide * 0.9 and absf(v.global_position.y - robot.global_position.y) < 0.3:
			if robot.slick <= 0.0 and robot.velocity.length() > 1.0:
				did("skid")
			robot.slick = 0.35


## What goes wrong slowly.
func _care(d: float) -> void:
	if ticks % 30 == 0:
		mind.wants()  # it keeps its mind on one thing at a time
		if ticks % 60 == 0:
			_keep_going()
			if wish.kind == "coffee" and wish.state == "on" and first("cup") == null:
				_again("cup")
	var f = kitchen.fridge
	if f.to > 0.5 and f.left_open > lerpf(10.0, 20.0, easy):
		lose(0.012 * d, "left the fridge open", true)
		if cool("fridge", 6.0):
			tell("The fridge is still open!")
	for c in swinging:  # soft hinges: what nobody needs any more falls shut by itself
		if c.to > 0.5 and c.kind != "fridge" and c.left_open > 9.0 and c.point().distance_to(robot.global_position + UP) > 1.7:
			c.swing(false, 0.5)
	for c in home.chairs:
		if is_instance_valid(c) and not c.freeze and c.global_basis.y.y < 0.4 and not c.has_meta("fell"):
			c.set_meta("fell", true)
			did("topple")
			lose(0.03, "knocked over a chair")
	var smoke := 0.0
	for v in vessels:
		if v.kind == "pan":
			smoke = maxf(smoke, v.food.get("smoke", 0.0))
	if smoke > 0.5:
		smoke_in = minf(1.0, smoke_in + 0.16 * d)
		if smoke_in > 0.75 and cool("alarm", 9.0):
			lose(0.05, "set off the smoke alarm")
			tell("BEEP BEEP BEEP! The smoke alarm!")
	var held = [robot.left, robot.right].filter(func(t): return t != null)
	if held and robot.velocity.length() > 0.5:
		walked += robot.velocity.length() * d
		if walked > 5.0:
			walked = 0.0
			did("carry")


func cool(k: String, secs: float) -> bool:
	if cools.get(k, 0.0) > 0.0:
		return false
	cools[k] = secs
	return true


## Trust. When it is gone the robot is sent back.
func lose(share: float, why: String, quiet := false) -> void:
	if Yard.ended or won >= 0.0 or sent > 0.0:
		return
	Yard.hurt(share, why)
	if not quiet and J.seen:
		screen.shake = 0.35
	if Yard.health <= 0.0:
		_sent_back()


func _sent_back() -> void:
	lives -= 1
	Yard.died("sent back to the dock")
	did("checkpoint")
	for side in ["left", "right"]:
		var t = robot.held(side)
		if t:
			robot._drop_from(side)
			_stow(t)
		robot.arm[side].do = ""
	for i in 4:
		stove.off(i)
	for v in vessels:
		if v.kind == "pan" and v.food.get("burning", false):
			v.food.burning = false
			fire(v, false)
	smoke_in = 0.0
	robot.put_at(home.dock.origin, _wake())
	reading = false
	sent = 1.6
	if lives <= 0:
		say_news("Three times was too much. The robot goes back to the factory.", 9.0)
		Yard.over(false, "sent back to the factory")
	else:
		say_news("Enough! Back to your dock. (%d more)" % lives, 5.0)


## Which way the robot looks when it wakes: down the length of the room and not at the wall across.
func _wake() -> float:
	var p: Vector3 = home.dock.origin
	var yaw: float = home.dock.basis.get_euler().y
	var id: String = house.room_of(p + UP * 0.1)
	if not id in house.rooms:
		return yaw
	var m: Dictionary = house.rooms[id]
	var most := 0.0
	var long := yaw
	for q in [[p.z - m.z0, 0.0], [p.x - m.x0, PI / 2], [m.z1 - p.z, PI], [m.x1 - p.x, -PI / 2]]:
		if q[0] > most + 0.3:
			most = q[0]
			long = q[1]
	return lerp_angle(yaw, long, 0.92)


func _stow(t) -> void:
	t.set_meta("flung", false)
	var all := _tops()
	all.reverse()
	for p in all:
		if things.all(func(o): return o == t or o.home != null or o.global_position.distance_to(p.at) > 0.24):
			t.rest(p.at, p.yaw)
			return
	t.rest(home.table_at + UP * (home.table_top + 0.02), 0.0)


# ---- what the robot does -----------------------------------------------------------------------------------------------------------------
func did(what: String) -> void:
	Yard.did(what)


## Something small is done, once.
func nice(k: String, why: String) -> void:
	if not once.has(k):
		once[k] = true
		Yard.treat(why)


func pay(k: String, share: float, why: String) -> void:
	if not once.has(k):
		once[k] = true
		Yard.gain(share, why)
		if J.seen:
			screen.pop(why)


func can_work(t, v) -> Dictionary:
	if won >= 0.0:
		return {}
	return cook.can(t, v)


func work_begin(t, v, w: Dictionary) -> void:
	cook.begin(t, v, w)


func work(t, v, w: Dictionary, d: float) -> bool:
	return cook.work(t, v, w, d)


func taken(t) -> void:
	changes += 1
	did("take")
	if t.kind == "herbs" and t.look:
		t.look.rotation.x = 0.0
		t.look.position.y = 0.0
	t.set_meta("flung", false)
	if t.dear and not t.has_meta("had"):
		t.set_meta("had", true)
		t.set_meta("from", house.room_of(t.global_position + UP * 0.05))
		Yard.treat("took the " + t.label)
	if t.kind == "eggs":
		pay("eggs", 0.06, "found the eggs")
		if two_ways and not once.has("way"):
			once.way = true
			did("choose the way")
	robot._see()


func placed(t, place) -> void:
	changes += 1
	if t.dear and t.get_meta("from", "kitchen") != "kitchen" and house.inside("kitchen", t.global_position) and not t.has_meta("back"):
		t.set_meta("back", true)
		did("come back with it")
	if place == null:
		return
	if stove.burner_of(t) >= 0 and t.kind == {"boiled": "pot"}.get(dish, "pan"):
		pay("pan", 0.06, "the %s is on the stove" % t.label)
	if place == gear.slot:
		t.global_position = place.global_position
		if t.look:
			t.look.rotation.x = PI / 2
			t.look.position = Vector3(0, 0.0, 0.007)
		tell("Toasting...")
		nice("toasting", "the bread is in the toaster")
	if t.kind == "plate" and place.who != null:
		_served(t, place)


func used(n) -> void:
	if n in kitchen.cups:
		if n.to > 0.5:
			did("open drawer" if n.box else "open")
			for t in n.inside:
				if is_instance_valid(t) and t.dear and not t.has_meta("found"):
					t.set_meta("found", true)
					did("find hidden")
					Yard.treat("found the " + t.label)


func pushed(b, _hit: float) -> void:
	did("push") if cool("push", 0.6) else null
	if _hit > 2.0 and cool("knock", 1.0):
		lose(0.02, "ran into the furniture")


func bump(b, hit: float, at: Vector3) -> void:
	if b in folk:
		robot.bumped = 1.1
		did("knocked back")
		b.gesture("no", 1.4)
		burst(at, "stars", 0.16, Color(1.0, 0.8, 0.3))
		say(b, ["Ouch! Watch out!", "Hey! Careful!", "Mind where you walk!"][ticks % 3])
		lose(0.09 + 0.05 * minf(hit, 2.5) + (0.03 if b.age == "child" else 0.0), "ran into " + b.label)
		robot.velocity = Vector3(at.x - robot.global_position.x, 0, at.z - robot.global_position.z).normalized() * -1.4
		_jolt(hit)
	elif b == cat:
		robot.bumped = 0.8
		cat.stepped_on()
		say_news("MIAOW! You stepped on the cat.", 2.5)
		lose(0.08, "stepped on the cat")
	elif hit > 2.05:
		robot.bumped = 0.7
		lose(0.02, "ran into the furniture")
		_jolt(hit)


func _jolt(hit: float) -> void:
	for side in ["left", "right"]:
		var t = robot.held(side)
		if t and hit > 1.9 and chance.randf() < lerpf(0.55, 0.12, easy):
			tell("The %s slips out of your hand!" % t.label)
			robot.let_go(side, robot.ahead() * 0.6 + UP * 0.4)
			return


func clap() -> void:
	burst(robot.eye() + robot.aim() * 0.7 + UP * -0.24, "sparks", 0.03, Color(1, 1, 1))
	if cat.global_position.distance_to(robot.global_position) < 2.4:
		cat.shoo(robot.global_position)
		did("shake off")


func tossed(t) -> void:
	if t.kind in ["pan", "pot"] and t.holds_food():  # what is in it goes first
		var eggs: bool = t.food.get("egg", 0.0) > 0.0 or t.food.get("eggs", 0) > 0
		spill(t.global_position + robot.ahead() * 0.8, "egg" if t.kind == "pan" else "water", 0.3)
		t.food = {"warm": t.food.get("warm", 0.0)} if t.kind == "pan" else {"water": 0.0, "eggs": 0}
		t.show_food()
		if eggs:
			lose(0.2, "there go the eggs")
	t.set_meta("flung", true)  # not at hand, wherever it lands: it has to be picked up and laid down properly
	lose(0.1, "threw the %s about" % t.label)
	if cool("throw", 7.0):
		var f = null
		for q in folk:
			if q.global_position.distance_to(robot.global_position) < 6.0:
				f = q
		if f:
			say(f, ["Hey! We do not throw things here.", "Put it down, do not throw it!", "Careful! This is not a circus."][ticks % 3])
		else:
			tell("Put things down, do not throw them about")


func slopped(t, _side: String) -> void:
	if t.kind == "cup":
		t.food.full *= 0.75
		spill(t.global_position + robot.ahead() * 0.2, t.food.what, 0.16)
		lose(0.03, "spilt the " + t.food.what)
		tell("It slops over! Slowly...")
	elif t.food.get("dish", "") != "":
		spill(t.global_position + robot.ahead() * 0.25, "egg", 0.24)
		t.food = {"dish": ""}
		t.show_food()
		lose(0.2, "the breakfast slid off the plate")
		say_news("It slid off the plate! Walk gently with it.", 4.0)


## Nothing that is still needed may be gone for good: what is used up or broken is found once more somewhere else, and what has ended up on top of
## a cupboard or behind the sofa is brought back by somebody.
func _keep_going() -> void:
	for k: String in need + ["key"]:
		if mind._done_with(k):
			continue
		var t = first(k)
		if t == null:
			if k != "key":
				_again(k)
			continue
		if k == "eggs":
			var v = first("pot" if dish == "boiled" else "bowl")
			var left: int = v.food.eggs if v else 0
			for e in kinds.eggs:
				left += e.food.n
			if left < cook.eggs:
				for e in kinds.eggs.duplicate():
					lost(e)
				_again("eggs")
				continue
		if t.hand != "" or t.home != null or t.place != null or not t.has_meta("had") or mind._handy(t):
			t.set_meta("astray", 0)
			continue
		t.set_meta("astray", t.get_meta("astray", 0) + 1)
		if t.get_meta("astray") > (12 if t.global_position.distance_to(robot.global_position) > 3.5 else 20):
			t.set_meta("astray", 0)
			_stow(t)
			tell("Somebody has put the %s back on the worktop" % t.label)


func salted(_v) -> void:
	did("spread")


func beaten(v) -> void:
	did("prepare")
	pay("mixed", 0.12, "the eggs are beaten")
	v.show_food()
	_soon()


func filled(_t) -> void:
	pay("mixed", 0.12, "the water is in the pot")
	_soon()


func _soon() -> void:
	if wish.state == "soon":
		wish.state = "next"


func poured(v) -> void:
	pay("poured", 0.08, "the eggs are in the pan")
	if v.food.dry:
		tell("No butter under it: it sticks!")
	elif v.food.dark:
		tell("The butter was too brown already")


func cooked(_v) -> void:
	did("cook")
	pay("cooked", 0.18, "that looks just right")


func plated(v) -> void:
	did("serve")
	pay("poured", 0.08, "eggs done")
	pay("cooked", 0.18, "cooked")
	pay("plated", 0.14, "breakfast is on the plate")
	burst(v.global_position + UP * 0.1, "stars", 0.14, Color(1.0, 0.85, 0.4))


func burnt(_t) -> void:
	say_news("It is burnt! Into the bin with it, and start again.", 4.0)


func fire(t, on: bool) -> void:
	if on:
		say_news("FIRE in the pan! Turn off the gas!", 4.0)
		if J.seen:
			t.set_meta("flame", Marks.flame(t, 0.4))
	elif t.has_meta("flame"):
		var f = t.get_meta("flame")
		if is_instance_valid(f):
			f.queue_free()
		t.remove_meta("flame")


func toasted(_t) -> void:
	tell("Ding! The toast is ready.")


func brewed(t) -> void:
	t.food.ready = true
	tell("The coffee is ready.")


## Filled to the end, and most of it still in there.
func cup_ready(t) -> bool:
	return t.food.get("ready", false) and t.food.full >= 0.3


func wiped(v) -> void:
	vessels.erase(v)
	Yard.forget(v)
	v.queue_free()
	Yard.heal(0.05, "wiped the floor")
	did("wash")
	tell("Nice and clean again.")


func cat_fed() -> void:
	cat.feed(home.bowl_at)
	did("lure")
	Yard.heal(0.06, "fed the cat")
	tell("The cat is happy, and out of your way.")


func smells() -> bool:
	for t in [robot.left, robot.right]:
		if t and (t.kind in ["eggs", "butter", "milk", "catfood"] or t.holds_food()):
			return true
	return false


func near_kind(v, kind: String, far: float):
	var best = null
	for t in things:
		if t.kind == kind and t.home == null and t.global_position.distance_to(v.global_position) < far:
			far = t.global_position.distance_to(v.global_position)
			best = t
	return best


## What is still missing on this plate.
func missing(t) -> Array:
	var f: Dictionary = t.food
	var out := []
	match dish:
		"omelette":
			if f.dish != "omelette":
				out.append("omelette")
			elif f.get("herbs", 0.0) <= 0.0:
				out.append("herbs")
		"scramble":
			if f.dish != "scramble":
				out.append("eggs")
			if not f.get("toast", 0):
				out.append("bread")
		"pancake":
			if f.dish != "pancake":
				out.append("pancake")
			elif not f.get("honey", 0):
				out.append("honey")
		"boiled":
			if f.dish != "boiled":
				out.append("eggs")
			if not f.get("toast", 0):
				out.append("bread")
			if f.dish == "boiled" and not f.get("salt", 0):
				out.append("salt")
	return out


func _served(t, place) -> void:
	var f: Dictionary = t.food
	if f.get("dish", "") == "":
		return
	if place.who != eater:
		say(place.who, "That looks good, but it is for %s!" % eater.label)
		if cool("wrong", 5.0):
			lose(0.05, "served the wrong person")
		return
	var m := missing(t)
	if m:
		say(eater, "Lovely, but where is the %s?" % {"bread": "toast"}.get(m[0], m[0]))
		return
	if f.get("set", 1.0) > 1.75:
		say(eater, "That is charcoal. No, thank you.")
		if cool("wrong", 5.0):
			lose(0.12, "served something burnt")
		return
	if f.get("warm", 1.0) < 0.12:
		lose(0.06, "it was cold")
	did("in time")
	did("serve")
	Yard.treat("served")
	eater.gesture("yes", 2.5)
	say(eater, "Thank you, robot! " + ("It is perfect." if f.get("set", 1.0) < 1.25 else "A bit brown, but good."))
	burst(t.global_position + UP * 0.3, "magic", 0.5, Color(1.0, 0.85, 0.4))
	burst(t.global_position + UP * 0.6, "stars", 0.6, Color(1.0, 0.8, 0.3))
	won = 1.5
	Yard.gain(1.0 - Yard.progress, "breakfast is served")


func _unlock(leaf) -> void:
	var side: String = robot.has("key")
	if side == "":
		tell("Locked. The key hangs %s." % hints.key)
		return
	leaf.unlock()
	did("unlock")
	burst(lock.global_position, "sparks", 0.2, Color(1.0, 0.85, 0.4))
	tell("The larder is open.")
	Yard.treat("unlocked the larder")
	var k = robot.held(side)
	uses.erase(lock)
	Yard.forget(lock)
	if robot.pick.use == lock:
		robot.pick.use = null
	lost(k)


func read_note() -> void:
	reading = true
	reading_for = 0.0
	did("map")
	if not read:
		read = true
		pay("note", 0.05, "you know what they want")


func talk(f) -> void:
	did("talk")
	f.gesture("talk", 1.6)
	if wish.state == "on" and wish.who == f:
		say(f, _wish_line())
		return
	# they know where things are
	for k in need:
		var t = first(k)
		if t and not t.has_meta("had") and not t.has_meta("told"):
			t.set_meta("told", true)
			say(f, "The %s? It is %s." % [t.label, hints[k]])
			return
	say(f, "I think you have everything. Hurry!" if f != eater else "I am really hungry.")


func first(k: String):  # the best one of a kind: the one already in use, else the nearest at hand
	var best = null
	var worth := -1e9
	for t in kinds.get(k, []):
		if not is_instance_valid(t):
			continue
		var w := 0.0
		if t.hand != "":
			w += 30.0
		if t.kind in ["bowl", "pan", "pot", "plate"] and t.holds_food():
			w += 100.0
		if t.kind == "pan" and t.food.get("butter", 0.0) > 0.0:
			w += 50.0
		if t.dear:
			w += 10.0
		if t.has_meta("had"):
			w += 8.0
		if t.kind == "eggs" and t.food.n <= 0:
			w -= 500.0
		if t.home == null:
			w += 5.0
		if w > worth:
			worth = w
			best = t
	return best


# ---- the wish in the middle --------------------------------------------------------------------------------------------------------------
func _wishes(d: float) -> void:
	match wish.state:
		"next":
			wish.wait -= d
			var hot: bool = stove.burners.any(func(u): return u.power > 0)
			if wish.wait <= 0.0 and not (hot and easy > 0.4):
				wish.state = "on"
				wish.who.pace = 0.0
				wish.who.way = []
				wish.who.act = "sit" if wish.who.seat else "idle"
				wish.who.gesture("wave", 2.4)
				say(wish.who, _wish_line())
				if wish.kind == "coffee":
					wish.thing = first("cup")
				say_news("%s wants something!" % wish.who.label, 4.0)
		"on":
			wish.left -= d
			if wish.kind == "coffee" and not is_instance_valid(wish.thing):
				wish.thing = first("cup")
			if wish.kind == "coffee":
				for t in kinds.get("cup", []):
					if cup_ready(t):
						wish.thing = t
			if wish.left <= 0.0:
				wish.state = "late"
				say(wish.who, "Never mind. I will get it myself.")
				lose(0.12, "forgot what %s asked for" % wish.who.label)
				_go_on()
		"done", "late":
			var k := 1 if wish.who == wishes[0].who and wish.kind == wishes[0].kind else 2
			if k < wishes.size() and wishes[k].state == "soon":
				wish.rest = wish.get("rest", 0.0) + d
				if wish.rest > lerpf(5.0, 9.0, easy):
					wish = wishes[k]
					wish.state = "next"


func _wish_line() -> String:
	match wish.kind:
		"coffee": return "Robot, could I have a cup of coffee%s?" % (" with it" if wish.who == eater else "")
		"glasses": return "I cannot find my glasses. They must be in the %s." % wish.where
		"newspaper": return "Would you bring me the newspaper from the %s?" % wish.where
	return "My toy! I left it in the %s. Please!" % wish.where


func _go_on() -> void:
	if wish.who == child:
		child.pace = lerpf(2.4, 1.7, easy)
	elif not wish.who.seat and Yard.hard > 0.25:
		wish.who.pace = 0.95


func given(v, t) -> void:
	wish.state = "done"
	did("helped")
	did("come back with it")
	v.gesture("yes", 2.0)
	say(v, "Oh, thank you!")
	burst(v.point(), "magic", 0.28, Color(1.0, 0.7, 0.8))
	pay("wish" if once.get("wish", false) == false else "wish too", 0.1 if not once.has("wish") else 0.05, "%s is happy" % v.label)
	Yard.heal(0.08, "a kindness")
	lost(t)
	_go_on()


# ---- the garden ------------------------------------------------------------------------------------------------------------------------------
func _hens(d: float) -> void:
	if hens.is_empty() and J.seen:
		for i in 3:
			var n := Lib.make(["chicken/brown_chicken_textured_f1d1eb1f", "chicken/chook_f83d2745", "chicken/brown_chicken_textured_f1d1eb1f"][i], 0.36)
			add_child(n)
			var h: Transform3D = home.garden.hens
			hens.append({"node": n, "mid": h * Vector3((i - 1) * 1.1, 0, -1.9 - 0.4 * (i % 2)), "t": i * 2.1, "s": 0.35 + 0.1 * i})
			n.global_position = hens[-1].mid
	if not J.seen:
		return
	for h in hens:
		h.t += d * h.s
		var a: float = h.t
		var p: Vector3 = h.mid + Vector3(cos(a) * 0.45 + 0.2 * sin(2.3 * a), 0, sin(a * 1.3) * 0.4)
		var v: Vector3 = p - h.node.global_position
		if v.length() > 0.0003:
			h.node.rotation.y = lerp_angle(h.node.rotation.y, atan2(-v.x, -v.z), 1.0 - exp(-5.0 * d))
		h.node.global_position = p + UP * 0.012 * absf(sin(a * 14.0))
		h.node.rotation.x = -0.35 * maxf(0.0, sin(a * 3.0)) ** 3


# ---- words -------------------------------------------------------------------------------------------------------------------------------------
func say(who, text: String) -> void:
	line = {"text": text, "left": 2.4 + 0.05 * text.length(), "who": who.label}
	who.said = line.left


func tell(text: String) -> void:
	news = {"text": text, "left": 2.6 + 0.03 * text.length()}


func say_news(text: String, secs: float) -> void:
	news = {"text": text, "left": secs}


func burst(at: Vector3, what: String, big: float, c: Color) -> void:
	if J.seen:
		Marks.burst(self, at, what, big, c)


func wants() -> Array:
	return mind.wants()
