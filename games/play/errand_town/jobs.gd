extends RefCounted
## What people want done with one's own hands.

const Loot := preload("res://play/errand_town/loot.gd")
const F := "fantasy_props_megakit/"


static func make(kind: String, game, who, slot: Dictionary) -> Job:
	var j: Job = {"dog": Dog, "roof": Roof, "swim": Swim, "load": Load, "wheel": Wheel, "cook": Cook, "letters": Letters, "garden": Garden}[kind].new()
	j.kind = kind
	j.game = game
	j.town = game.town
	j.who = who
	j.slot = slot
	j.name = "Job " + kind
	game.add_child(j)
	j.setup()
	return j


class Job extends Node3D:
	var kind := ""
	var game
	var town
	var who  # the person who asks
	var slot := {}
	var done := false
	var share := 0.04  # what the pieces of the job are worth in all

	func setup() -> void:
		pass

	func ask() -> Array:
		return []

	func again() -> String:
		return "Not done yet? Please hurry."

	func want() -> Dictionary:
		return {}

	func goal() -> String:
		return ""

	func at_slot(x: float, y: float, z: float) -> Vector3:
		return slot.at + Basis(Vector3.UP, slot.yaw) * Vector3(x, y, z)


# ---- something is somewhere one does not easily get to --------------------------------------------------------------------
class Fetch extends Job:
	var thing: Node3D
	var what := "hat"
	var icon := "farmer"
	var place := ""

	func put(at: Vector3, id: String, tall: float) -> void:
		thing = Loot.new()
		thing.start(self, at, id, tall, "Pick up the " + what, _got)
		Yard.thing(thing, "lost thing", {"good": true, "use": true, "size": Vector3(0.6, 0.6, 0.6)})

	func _got(n: Node3D) -> void:
		done = true
		game.put_in(icon)
		game.hud.say("You have the " + what, icon)
		Yard.gain(share, "found the " + what)
		Yard.did("find hidden")
		Yard.forget(n)
		n.queue_free()
		thing = null

	func want() -> Dictionary:
		if done or thing == null:
			return {}
		return {"what": "fetch the " + what, "verb": "take", "at": thing, "radius": 0.9, "press": "x" if game.near(thing, 1.8) else ""}

	func goal() -> String:
		return "Fetch the %s %s" % [what, place]

	func finish() -> void:
		game.take_out(icon)


class Roof extends Fetch:
	func setup() -> void:
		var k: int = town.r.randi_range(1, town.roofs.size() - 1)
		var q: Dictionary = town.roofs[k]
		var pick: Array = [["hat", "hat/stetson_hat_1c566890", 0.3, "farmer"], ["kite", "kite/kite_1de6d3ee", 0.5, "flying flag"], ["ball", "", 0.4, "soccer ball"]][town.r.randi() % 2]
		what = pick[0]
		icon = pick[3]
		place = "from the flat roofs above the square"
		put(Vector3(q.c.x + town.r.randf_range(-0.8, 0.8), q.y + 0.05, q.c.z + (1.8 if q.z < q.c.z else -1.8)), pick[1], pick[2])

	func ask() -> Array:
		return ["The wind took my %s! It lies up there on the flat roofs." % what, "There is a ladder at the side of the market square. Mind the gaps, and bring it back to me."]


class Swim extends Fetch:
	func setup() -> void:
		var pick: Array = [["crate", F + "crate_wooden", 0.7, "wooden crate"], ["barrel", F + "barrel", 0.8, "barrel"]][town.r.randi() % 2]
		what = pick[0]
		icon = pick[3]
		place = "that drifts beside the pier"
		var side: String = ["pier water west", "pier water east"][town.r.randi() % 2]
		var at: Vector3 = town.p.spots[side].at
		put(Vector3(at.x, town.WATER - 0.3, at.z + town.r.randf_range(-1.5, 3.0)), pick[1], pick[2])
		thing.afloat = true
		thing.reach = 2.2

	func ask() -> Array:
		return ["My %s fell off the pier and now it drifts in the harbour. I cannot swim!" % what, "Swim out and fetch it. There are steps in the quay wall to climb out again."]


class Garden extends Fetch:
	func setup() -> void:
		what = "watering can"
		icon = "full wooden bucket"
		place = "from the garden of the grumpy dog"
		put(town.garden.far + Vector3(0, 0.03, 0), F + "bucket_metal", 0.42)

	func ask() -> Array:
		return ["I left my watering can in the walled garden on the %s." % town.streets[town.garden.street].name, "But a grumpy dog lives there! Creep past while he sleeps, he wakes up when somebody runs."]


# ---- heavy things ------------------------------------------------------------------------------------------------------------
class Load extends Job:
	var pieces := []  # [body, start]
	var on := 0
	var tail: Tail
	var word := "crate"

	func setup() -> void:
		wagon()
		var n := 3 if Yard.hard < 0.6 else 4
		for i in n:
			var side: float = 1.0 if i % 2 == 0 else -1.0
			var x: float = clampf(slot.at.x + side * (3.6 + 1.9 * i + town.r.randf()), -town.half + 2.0, town.half - 2.0)
			var z: float = -7.3 if absf(x - slot.at.x) > 4.0 and town.r.randf() < 0.4 else town.r.randf_range(-6.4, -5.6)
			pieces.append([game.crate(Vector3(x, 0.02, z), town.r.randf() < 0.4), Vector3(x, 0.05, z)])

	func wagon() -> void:
		town.b.add("medieval_village_megakit/prop_wagon", Transform3D(Basis(Vector3.UP, slot.yaw + PI / 2), slot.at))
		town.p.block(slot.at, Vector3(3.6, 1.1, 1.7), slot.yaw)
		tail = Tail.new()
		tail.job = self
		tail.position = at_slot(-2.3, 0, -0.6)
		tail.add_to_group("use")
		game.add_child(tail)
		near_ = town.along(slot.street, tail.position.x)

	func ask() -> Array:
		return ["This wagon must leave tonight, and my arms are lame.", "Load the %d crates that stand around here. Carry them to the back of the wagon." % pieces.size()]

	func again() -> String:
		return "%d of %d are on the wagon." % [on, pieces.size()]

	func goal() -> String:
		return "Load the wagon at the quay: %d of %d" % [on, pieces.size()]

	func loaded(b: RigidBody3D) -> void:
		var i := on
		on += 1
		b.freeze = true
		b.collision_layer = 8
		b.global_transform = Transform3D(Basis(Vector3.UP, slot.yaw), at_slot(-0.95 + 0.85 * (i % 3), 0.86 + 0.8 * (i / 3), 0.0))
		b.remove_from_group("carry")
		Yard.gain(share / pieces.size(), "%s loaded" % word)
		Yard.did("stack")
		game.hud.say("%d of %d" % [on, pieces.size()], "wooden crate")
		if on == pieces.size():
			done = true

	var aim: RigidBody3D
	var near_ := ""
	var gone := 0.0  # seconds a piece lies where nobody gets at it

	func _physics_process(d: float) -> void:
		if done:
			return
		var away: Array = pieces.filter(func(q): return q[0] != game.hero.hands.holds and q[0].is_in_group("carry") and (q[0].global_position.y < -1.2 or q[0].global_position.y > q[1].y + 2.8))
		gone = gone + d if away else 0.0
		if gone > 5.0:
			gone = 0.0
			for q in away:
				q[0].linear_velocity = Vector3.ZERO
				q[0].angular_velocity = Vector3.ZERO
				q[0].global_transform = Transform3D(Basis(), q[1] + Vector3(0, 0.3, 0))
				q[0].sleeping = false
			game.hud.say("Somebody has brought the %s back." % word, "wooden crate")

	## Taking a thing and bringing it is one wish with one distance, so that dropping it on the way counts as a loss.
	func want() -> Dictionary:
		if done:
			return {}
		var me: Vector3 = game.hero.global_position
		var h = game.hero.hands.holds
		var what := "load the %s, %d on it" % [word, on]
		for q in pieces:
			if q[0] == h:
				aim = h
				return {"what": what, "verb": "carry", "at": tail, "radius": 1.0, "press": "x" if game.near(tail, 1.75) else "", "far": func(): return tail.global_position.distance_to(game.hero.global_position)}
		if aim == null or not aim.is_in_group("carry"):
			aim = null
			for q in pieces:
				var b: RigidBody3D = q[0]
				if b.is_in_group("carry") and (aim == null or b.global_position.distance_to(me) < aim.global_position.distance_to(me)):
					aim = b
		if aim == null:
			return {}
		var rest: float = town.long(aim.global_position, near_) + 6.0
		return {"what": what, "verb": "take", "at": aim, "radius": 1.1, "press": "x" if game.near(aim, 1.7) else "", "far": func(): return aim.global_position.distance_to(game.hero.global_position) + rest}


class Tail extends Node3D:
	var job
	var reach := 1.8

	func hint() -> String:
		return "Load it here"

	func use(_by = null) -> bool:
		job.game.hud.say(job.again(), "")
		return true

	func take(by: Node, thing: Node) -> bool:
		for q in job.pieces:
			if q[0] == thing and not job.done:
				by.hands._free(thing, Vector3.ZERO)
				job.loaded(thing)
				return true
		return false


class Wheel extends Load:
	func setup() -> void:
		wagon()
		word = "wheel"
		var far := []
		for n in town.p.spots:
			var at: Vector3 = town.p.spots[n].at
			var d := at.distance_to(slot.at)
			if d > 16.0 and d < 34.0 and (n.begins_with("quay ") or n in town.square.spots or n.begins_with("high street ") or n.begins_with("upper lane ")):
				far.append(at)
		var at: Vector3 = town.one(far) + Vector3(town.r.randf_range(-1.0, 1.0), 0.02, 1.6)
		if at.z > -1.0 and town.streets[0].z0 == 0.0:
			at.z = -1.4
		pieces.append([game.wheel(at), at])
		place = town.name_of(at)

	var place := ""

	func ask() -> Array:
		return ["A wheel came off my wagon and rolled away, down the street and round the corner!", "Somebody saw it at the %s. It is heavy. Bring it back to the wagon." % place]

	func again() -> String:
		return "The wheel must be somewhere at the %s." % place

	func goal() -> String:
		return "The wheel lies on the %s. Bring it to the wagon at the quay" % place if place != "quay" else "The wheel lies further along the quay. Bring it to the wagon"

	func loaded(b: RigidBody3D) -> void:
		on = 1
		done = true
		b.freeze = true
		b.global_transform = Transform3D(Basis(Vector3.UP, slot.yaw) * Basis(Vector3.RIGHT, PI / 2), at_slot(-1.25, 0.05, -0.95))
		b.remove_from_group("carry")
		Yard.gain(share, "the wheel is back on")
		Yard.did("tool on obstacle")
		game.hud.say("It fits!", "wooden crate")


# ---- letters -------------------------------------------------------------------------------------------------------------------
class Letters extends Job:
	var left := []

	func setup() -> void:
		var some: Array = town.mix(game.doors.filter(func(q): return q.person != who and q.who != "To let"))
		some.sort_custom(func(a, b): return int(a.person == null) > int(b.person == null))  # first those nobody else needs
		var streets := {}
		for most in [2, 9]:  # different streets where there are some
			for q in some:
				if left.size() < 3 and q not in left and streets.get(q.street, 0) < most and (q.person == null or most == 9):
					streets[q.street] = streets.get(q.street, 0) + 1
					left.append(q)
		if left.size() < 3:
			push_error("letters: only %d doors" % left.size())

	func start() -> void:
		for q in left:
			q.letter = true
			Yard.thing(q, "letter box", {"good": true, "use": true, "size": Vector3(1, 2, 0.3)})
		game.put_in("tied scroll", left.size())

	func ask() -> Array:
		return ["Three letters and nobody to carry them. Will you?", "They are for %s. Their names are on their doors. I pay when all are posted." % " and ".join(left.map(func(q): return q.who))]

	func again() -> String:
		return "Still to do: " + ", ".join(left.map(func(q): return q.who)) + ". Look at the names on the doors."

	func goal() -> String:
		var n: Node3D = _next()
		return "Letters for %s. Next: %s, %s" % [" and ".join(left.map(func(q): return q.who)), n.who, town.streets[n.street].name]

	func _next() -> Node3D:
		var best: Node3D = left[0]
		for q in left:
			if q.global_position.distance_to(game.hero.global_position) < best.global_position.distance_to(game.hero.global_position):
				best = q
		return best

	var going: Node3D

	func want() -> Dictionary:
		if done:
			return {}
		if going == null or going not in left:
			going = _next()
		return {"what": "post the letter for " + going.who, "verb": "find the door", "at": going, "radius": 1.1, "press": "x" if game.near(going, 1.9) else ""}

	func post(q: Node3D) -> void:
		left.erase(q)
		q.letter = false
		game.take_out("tied scroll")
		Yard.gain(share / 3.0, "letter for %s" % q.who)
		Yard.did("sort")
		game.hud.say("The letter for %s is posted" % q.who, "tied scroll")
		if left.is_empty():
			done = true


# ---- the lost dog ---------------------------------------------------------------------------------------------------------------
class Dog extends Job:
	var dog

	func setup() -> void:
		dog = preload("res://play/errand_town/dogs.gd").Lost.new()
		var far := []
		for i in town.streets.size():
			for n in town.streets[i].spots:
				var at: Vector3 = town.p.spots[n].at
				if at.distance_to(slot.at) > 22.0:
					far.append(n)
		dog.game = game
		dog.town = town
		dog.job = self
		game.add_child(dog)
		dog.start(town.one(far))

	func ask() -> Array:
		return ["Have you seen %s, my dog? The church bells scared him and he ran away." % dog.called, "Somebody heard him bark on the %s. He runs from people who run: go slowly, or wait until he is tired." % town.name_of(dog.global_position)]

	func again() -> String:
		return "%s must be out there. Please find him." % dog.called

	func goal() -> String:
		return "Bring %s back to %s" % [dog.called, who.who] if dog.mine else "Find the dog %s: %s" % [dog.called, town.name_of(dog.global_position)]

	func want() -> Dictionary:
		if done:
			return {}
		if not dog.mine:
			return {"what": "catch the dog", "verb": "catch", "at": dog, "radius": 0.9, "press": "x" if game.near(dog, 1.9) else ""}
		if game.near(who, 6.0) and dog.global_position.distance_to(who.global_position) > 5.0:
			return {"what": "wait for the dog", "verb": "wait", "at": who, "radius": 1.0}
		return {"what": "bring the dog home", "verb": "guide", "at": who.where(), "radius": 2.0}


# ---- the harbour kitchen ------------------------------------------------------------------------------------------------------------
class Cook extends Job:
	const FOOD := {"fish": ["fish/fish_6724446c", 0.25], "carrot": [F + "carrot", 0.4], "bread": ["bread/pan_de_muerto_5ae21280", 0.16], "cheese": ["cheese/swiss_cheese_57e95013", 0.12], "salt": [F + "potion_2", 0.26], "wine": [F + "bottle_1", 0.36]}
	var recipe := []
	var in_pot := 0
	var heat := -1.0  # below 0: no fire
	var food := {}
	var chest: Shut
	var pot: Pot
	var fire
	var gone := 0.0

	func setup() -> void:
		var kinds: Array = town.mix(["fish", "carrot", "bread", "cheese", "wine"])
		recipe = town.mix(kinds.slice(0, 2) + ["salt"])
		var paint: Color = town.one(town.look.wear)
		town.awning(at_slot(-1.35, 0, 0.42), slot.yaw, 2.5, 1.35, paint, 6)  # the pot stands in the open
		town.b.add(F + "table_large", Transform3D(Basis(Vector3.UP, slot.yaw), at_slot(-1.35, 0, 0.35)), {}, 0.0)
		town.p.block(at_slot(-1.35, 0, 0.35), Vector3(1.9, 0.8, 1.0), slot.yaw)
		var i := 0
		for k in kinds.slice(0, 4):
			_food(k, at_slot(-2.05 + 0.46 * i, 0.82, 0.0))
			i += 1
		# shelves with jars over the back of the table, up to the canvas: nobody climbs about on the food
		var wood := "planks/brown_planks_05_diff_painted"
		town.p.block(at_slot(-1.35, 0.8, 0.52), Vector3(2.0, 4.2, 0.72), slot.yaw)
		for x in [-2.32, -0.38]:
			town.p.box(at_slot(x, 0.0, 0.52), Vector3(0.06, 2.62, 0.66), wood, slot.yaw, "b", false)
		town.p.box(at_slot(-1.35, 0.8, 0.84), Vector3(1.9, 1.86, 0.04), wood, slot.yaw, "b", false)
		for level in 2:
			town.p.box(at_slot(-1.35, 1.36 + 0.55 * level, 0.54), Vector3(1.94, 0.05, 0.6), wood, slot.yaw, "", false)
			for j in 5:
				var q := (j * 2 + level) % 5
				town.b.add(F + ["potion_2", "bottle_1", "mug", "potion_4", "potion_1"][q], Transform3D(Basis(Vector3.UP, slot.yaw + j), at_slot(-2.15 + 0.4 * j, 1.41 + 0.55 * level, 0.5 + 0.1 * (j % 2))), {}, [0.26, 0.34, 0.16, 0.24, 0.26][q])
		chest = Shut.new()
		chest.job = self
		game.add_child(chest)
		chest.start(at_slot(1.9, 0, 0.35), slot.yaw)
		pot = Pot.new()
		pot.job = self
		game.add_child(pot)
		pot.start(at_slot(0.55, 0, 0.2), slot.yaw)

	func _food(k: String, at: Vector3) -> void:
		var f := Food.new()
		f.kind = k
		f.home = at
		f.add_to_group("carry")
		game.add_child(f)
		f.global_position = at
		f.add_child(Lib.make(FOOD[k][0], FOOD[k][1]))
		food[k] = f

	func ask() -> Array:
		return ["Forty hungry sailors tonight and I have burnt my hand! Cook the soup for me.", "The board says it: first %s, then %s, then %s. The salt is in the chest. Then light the fire and serve when it bubbles. Not later!" % recipe]

	func again() -> String:
		return "First %s, then %s, then %s. Then the fire. Serve when it bubbles." % recipe

	func goal() -> String:
		if in_pot < 3:
			return "Cook at the quay: put the %s into the pot" % recipe[in_pot].to_upper()
		if heat < 0:
			return "Light the fire under the pot"
		return "Serve the soup when it bubbles. Do not let it burn!"

	func want() -> Dictionary:
		if done:
			return {}
		var h = game.hero.hands.holds
		if in_pot < 3:
			var k: String = recipe[in_pot]
			var f = food.get(k)
			var what := "carry the %s to the pot" % k  # one wish with one distance: to throw it away is a loss
			if h and h == f:
				return {"what": what, "verb": "put in", "at": pot, "radius": 1.0, "press": "x" if game.near(pot, 1.7) else "", "far": func(): return pot.global_position.distance_to(game.hero.global_position)}
			if h:
				return {"what": "put it down", "verb": "put down", "at": h, "radius": 0.0, "press": "x"}
			if k == "salt" and not chest.open:
				return {"what": "open the chest", "verb": "open", "at": chest, "radius": 1.0, "press": "x" if game.near(chest, 1.6) else ""}
			return {"what": what, "verb": "take", "at": f, "radius": 0.5, "press": "x" if _first() == f else "", "far": func(): return f.global_position.distance_to(game.hero.global_position) + f.global_position.distance_to(pot.global_position) + 1.0}
		if h:
			return {"what": "put it down", "verb": "put down", "at": h, "radius": 0.0, "press": "x"}
		if heat < 0:
			return {"what": "light the fire", "verb": "light", "at": pot, "radius": 1.0, "press": "x" if game.near(pot, 1.7) else ""}
		return {"what": "serve the soup in time", "verb": "wait", "at": pot, "radius": 1.0, "press": "x" if heat >= 1.0 and game.near(pot, 1.7) else ""}

	## Which of the things on the table the hands would take now, by the rule of the hands.
	func _first() -> Node3D:
		var h = game.hero
		var best: Node3D
		var least := 1e9
		for k in food:
			var f: Node3D = food[k]
			if not f.visible or not f.is_in_group("carry"):
				continue
			var to: Vector3 = f.global_position - h.global_position
			if to.y > 1.8 or to.y < -1.0:
				continue
			to.y = 0.0
			var ahead: float = to.normalized().dot(h.forward()) if to.length() > 0.35 else 1.0
			var c := to.length() + 0.7 * (1.0 - ahead)
			if to.length() < 1.45 and ahead > 0.1 and c < least:
				least = c
				best = f
		return best

	var given := {}

	func step(what: String, why: String) -> void:  # burnt and cooked again does not count twice
		if not given.has(what):
			given[what] = true
			Yard.gain(share / 6.0, why)

	func spoil(why: String) -> void:
		in_pot = 0
		heat = -1.0
		game.hud.bar("fuel", -1.0)
		game.hud.say(why, "cauldron")
		for k in food:
			food[k].give_back()
		if fire:
			fire.on = false

	func _physics_process(d: float) -> void:
		if done:
			return
		var away: Array = food.values().filter(func(f): return f.visible and f != game.hero.hands.holds and (f.global_position.y < -0.8 or f.global_position.y > f.home.y + 2.0 or f.global_position.distance_to(f.home) > 18.0))
		gone = gone + d if away else 0.0
		if gone > 4.0:  # what fell into the harbour or lies on a roof
			gone = 0.0
			for f in away:
				f.give_back()
			game.hud.say("The cook has found another one.", "cauldron")
		if heat < 0.0:
			return
		heat += d / 5.5
		game.hud.bar("fuel", minf(heat, 1.0))
		if heat > 1.55 + 0.4 * (1.0 - Yard.hard):
			spoil("It has burnt! Start again.")


class Food extends Node3D:
	var kind := ""
	var home := Vector3.ZERO

	func hint() -> String:
		return "Take the " + kind

	func give_back() -> void:
		visible = true
		add_to_group("carry")
		global_position = home


class Shut extends Node3D:  # a chest that opens
	var job
	var open := false
	var reach := 1.6

	func start(at: Vector3, yaw: float) -> void:
		global_transform = Transform3D(Basis(Vector3.UP, yaw), at)
		job.town.b.add(F + "chest_wood", global_transform)
		job.town.p.block(at, Vector3(1.0, 0.6, 0.6), yaw)
		add_to_group("use")

	func hint() -> String:
		return "Open the chest"

	func use(_by = null) -> bool:
		open = true
		remove_from_group("use")
		Yard.did("chest")
		Yard.did("open drawer")
		job._food("salt", global_transform * Vector3(0, 0.62, -0.05))
		job.game.hud.say("Salt!", "standing potion")
		return true


class Pot extends Node3D:
	var job
	var reach := 1.7
	var soup: MeshInstance3D

	func start(at: Vector3, yaw: float) -> void:
		global_transform = Transform3D(Basis(Vector3.UP, yaw), at)
		var t = job.town
		for i in 3:
			var a := TAU * i / 3.0
			t.p.box(at + Vector3(sin(a), 0, cos(a)) * 0.34, Vector3(0.24, 0.24, 0.24), t.look.wall, a, "b", false)
		t.b.add(F + "cauldron", Transform3D(Basis(Vector3.UP, yaw), at + Vector3(0, 0.22, 0)))
		t.p.block(at, Vector3(0.85, 1.0, 0.85), yaw)
		add_to_group("use")
		job.fire = preload("res://kit/look.gd").lamp("fire", self, Vector3(0, 0.02, 0), {"model": false, "power": 0.7})
		job.fire.on = false
		if DisplayServer.get_name() != "headless":
			soup = MeshInstance3D.new()
			var c := CylinderMesh.new()
			c.top_radius = 0.36
			c.bottom_radius = 0.36
			c.height = 0.02
			soup.mesh = c
			soup.position.y = 0.9
			var m := StandardMaterial3D.new()
			m.albedo_color = Color("#c87830")
			m.roughness = 0.3
			soup.material_override = m
			add_child(soup)

	func hint() -> String:
		if job.done:
			return "Good soup"
		return "What goes in first?" if job.in_pot < 3 else "Light the fire" if job.heat < 0 else "Serve it" if job.heat >= 1.0 else "Not hot yet"

	func take(_by: Node, thing: Node) -> bool:
		if not thing is Food or job.in_pot >= 3 or job.done or not job.who.asked:
			return false
		if thing.kind != job.recipe[job.in_pot]:
			if Yard.hard > 0.5:
				job.game.hero.hands._kept.erase(thing.get_instance_id())
				thing.visible = false
				thing.remove_from_group("carry")
				job.spoil("Ugh! That does not belong there yet.")
				return true
			job.game.hud.say("Not that one. First: " + job.recipe[job.in_pot], "cauldron")
			return false
		thing.visible = false
		thing.remove_from_group("carry")
		thing.global_position = thing.home
		job.in_pot += 1
		job.step(thing.kind, "%s is in the pot" % thing.kind)
		Yard.did("craft")
		if job.in_pot == 3:  # nothing more to take: x now means the pot
			for k in job.food:
				job.food[k].remove_from_group("carry")
		job.game.hud.say("%s: in. %d of 3" % [thing.kind.capitalize(), job.in_pot], "cauldron")
		return true

	func use(_by = null) -> bool:
		if job.done or job.in_pot < 3:
			job.game.hud.say("The board: " + ", ".join(job.recipe), "cauldron")
		elif job.heat < 0:
			job.heat = 0.0
			job.fire.on = true
			Yard.did("light")
			job.step("fire", "the fire burns")
		elif job.heat >= 1.0:
			job.done = true
			job.fire.on = false
			job.game.hud.bar("fuel", -1.0)
			Yard.did("cook")
			Yard.did("serve")
			Yard.did("in time")
			Yard.gain(job.share / 3.0, "the soup is served")
			job.game.hud.say("The soup smells wonderful!", "cauldron")
		else:
			job.game.hud.say("It is still cold.", "cauldron")
		return true
