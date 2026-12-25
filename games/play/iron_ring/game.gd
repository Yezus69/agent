extends "res://yard/game.gd"
## THE IRON RING. A tournament in a sea fortress: cook a fighter's stew, choose a weapon, win the pieces of the broken ring from fighters
## who each ask for something else, forge them whole again, open the great hall with it, beat the champion.
## world.gd lays out the place, fighter*.gd are the bodies, brain.gd their minds, ring.gd an arena, kitchen.gd and forge.gd the handwork.

const World := preload("res://play/iron_ring/world.gd")
const Fighter := preload("res://play/iron_ring/fighter.gd")
const Brain := preload("res://play/iron_ring/brain.gd")
const Kitchen := preload("res://play/iron_ring/kitchen.gd")
const Forge := preload("res://play/iron_ring/forge.gd")
const Loose := preload("res://play/iron_ring/loose.gd")
const Use := preload("res://play/iron_ring/use.gd")
const Crowd := preload("res://play/iron_ring/crowd.gd")
const Cast := preload("res://play/iron_ring/cast.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://play/iron_ring/score.gd")
const Life := preload("res://play/iron_ring/life.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")

const GOODS := {  # what the armourer sells: name, price, icon, what it does
	"cap": ["Iron cap: hits hurt less", 35, "helmet"],
	"mail": ["Mail shirt: hits hurt much less", 60, "shield"],
	"flask": ["Second flask: two more sips", 30, "potion"],
	"whirl": ["The whirl: hold strike, let go", 45, "sword"],
}

var r: RandomNumberGenerator
var world
var hero: CharacterBody3D
var cam: Camera3D
var hud: CanvasLayer
var crowd: Node3D
var kitchen: Node3D
var forge: Node3D
var pieces := 0
var needed := 3
var lessons := 3
var money := 0
var bought := []
var armed := false
var chosen := "sword"  # what a good adviser would take here
var plan := ["cap", "mail", "flask", "whirl"]
var lost := 0
var lost_to = null  # the ring of the last lost fight
var carried := false  # the doctor's people have him, the picture is dark
var beaten := 0
var whole := false  # the ring is forged
var hall_open := false
var duel = null
var racks := {}  # weapon -> Use
var stall: Node3D
var rack_at := Transform3D()
var stall_at := ""
var bed := Transform3D()
var door: Node3D
var leaves := []
var _door_at := 0.0
var drops := []  # pieces lying about: [node, ring]
var store := []  # what the crowd can throw
var pick := 0  # the line of the menu somebody who knows the game would take
var clock := 0.0
var order := []
var ending := 0.0
var spat := 0.0
var idle_t := 0.0
var _goal := ""
var _dust: ColorRect


func about() -> Dictionary:
	return {
		"title": "The Iron Ring",
		"manual": "A tournament on a fortress in the sea. Every gate leads to a ring where a fighter waits who does one thing better than you. Find out what he cannot do. A win brings prize money and a piece of the broken Iron Ring.\nFirst cook the stew: the recipe hangs on the cookhouse wall, its parts lie in cupboards and chests. Wounds stay from fight to fight; a sip of it heals. Take a weapon from the rack; the armourer sells iron, sips and a new move. With all pieces go to the forge: press the bellows until the iron glows yellow, hammer it on the anvil. The whole ring opens the great hall and its champion.\nB strikes, ZR strikes slowly and breaks guards. ZL guards; raised at the last moment it throws the blade aside. Tap R to roll, hold it to run. X takes, opens, uses, and close to a foe it grabs and throws him. Y drinks. A jumps. L keeps a foe in view. What glows red breaks every guard. Falling out of a ring loses the fight. The third lost fight is the end.",
		"buttons": {"a": "jump", "b": "strike, throw what you carry", "x": "use, open, pick up, put down; grab and throw a foe", "y": "drink from the flask", "zl": "guard, parry at the last moment", "zr": "heavy strike", "r": "tap: roll; hold: run", "l": "lock on a foe"},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 9,
	}


func build(chance: RandomNumberGenerator) -> void:
	r = chance
	var h: float = Yard.hard
	lessons = 3 if h < 0.35 else 4 if h < 0.65 else 5
	needed = mini(4, lessons)
	var places := ["pit", "roof", "bridge", "ship"]
	_mix(places)
	places = places.slice(0, needed)
	places.insert(r.randi() % (places.size() + 1), "hall")
	world = World.new()
	world.build(self, r, places)
	hud = Hud.new(["bars", "bars", "fantasy"][r.randi() % 3], {"at": {"hand": "bl", "bag": "br"}, "pause": false})
	add_child(hud)
	_people(places)
	_yard(places)
	world.clutter()
	_folk(places)
	_loose()
	_spots(places)
	_hall_door()
	var out: Array = ["morning", "noon", "afternoon", "overcast", "dawn", "sunset"]
	var light: String = out[r.randi() % int(world.w.warm)]  # a low red sun on yellow or red stone would be all one colour
	var by_day: float = {"noon": 0.3, "morning": 0.35, "afternoon": 0.4, "sunset": 0.55, "dawn": 0.6, "overcast": 0.75}[light]
	for l in world.p._lamps:
		if not world.hall_box.has_point(l[0]):
			l[2] *= by_day if l[1].is_equal_approx(Color(1.0, 0.66, 0.34)) else lerpf(1.0, by_day, 0.4)
	world.p.done()
	_flames()
	Look.dress(self, r, {"where": "both", "rooms": [world.hall_box], "light": light, "fill": 1.15, "self": 1.0, "weather": ["clear", "clear", "clear", "leaves"], "style": ["real", "painted", "real"]})
	for l in Look.here.find_children("*", "DirectionalLight3D", true, false) if Look.here else []:
		l.light_color = l.light_color.lerp(Color(1.0, 0.95, 0.9), 0.45)
	cam = Cam.new(hero, {"kind": "behind", "distance": 4.7, "tilt": -0.26, "fov": 66.0})
	add_child(cam)
	if not Lib.dark:
		crowd = Crowd.new()
		add_child(crowd)
		for o in world.rings:
			crowd.add(o, world.p.q.randi())
		_dust = preload("res://play/iron_ring/dust.gd").new()
		hud.add_child(_dust)
		var rain = preload("res://play/iron_ring/rain.gd").new()
		add_child(rain)
		rain.set_up(self)
	_show()
	hud.title("The Iron Ring", "Win its pieces, make it whole, beat the champion", "Press START", func(): _say_goal())


## The kit's flame draws a line of dots at its upper edge (see notes/kit.md): the same flame without it.
func _flames() -> void:
	if Lib.dark:
		return
	var mine: Shader = preload("res://play/iron_ring/flame.gdshader")
	for m in world.p.find_children("*", "GeometryInstance3D", true, false):
		var k = m.material_override
		if k is ShaderMaterial and k.shader and k.shader.resource_path.ends_with("place_flame.gdshader"):
			k.shader = mine


func _mix(a: Array) -> void:
	for i in range(a.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var t = a[i]
		a[i] = a[j]
		a[j] = t


# ---- who is here ----------------------------------------------------------------------------------------------------------
func _people(places: Array) -> void:
	var me: Dictionary = Cast.hero(r)
	hero = Fighter.new("swordsman", {"model": me.model, "tall": 1.76, "run": 5.0, "sprint": 7.4, "jump": 1.1, "roll": 3.6, "power": 0.1, "parry": 0.2, "mercy": 0.75, "dead": 0.0, "carry": "front", "throw": 9.5,
		"throw_hurts": 0.14, "climb": 0.0, "swim": 0.0, "bottom": world.sea - 0.7, "bottom_costs": 0.1, "lock": 15.0, "charge": 0.0, "fall_safe": 6.5, "backstab": 1.6, "buttons": {"drink": "y"}})
	hero.looks = me.looks
	hero.name = "Hero"
	hero.name_ = "you"
	hero.arms = "fists"
	hero.position = Vector3(0, 0.05, 0) + World.dir(world.angles[0] + PI / places.size()) * 4.6
	hero.rotation.y = r.randf() * TAU
	add_child(hero)
	hero.drank.connect(func():
		if hero.sips > 0:
			Yard.did("ration")
		_show())
	var kinds := ["brawler", "fencer", "wall", "spear", "twin"]
	_mix(kinds)
	if Yard.hard < 0.2 and kinds.find("twin") < needed:  # a child meets the plain ones first
		kinds.erase("twin")
		kinds.append("twin")
	kinds = kinds.slice(0, lessons)
	var k := 0
	for i in places.size():
		var o = world.rings[i]
		if places[i] == "hall":
			o.set_meta("queue", [kinds[lessons - 1]] if lessons > needed else [])
			o.get_meta("queue").append(["headsman", "giant", "lord"][r.randi() % 3])
		else:
			o.set_meta("queue", [kinds[k]])
			k += 1
			order.append(o)
	_mix(order)
	for o in world.rings:
		_next_foe(o)
	chosen = ["sword", "spear", "hammer"][r.randi() % 3]


## The next one of an arena takes his place.
func _next_foe(o) -> void:
	var q: Array = o.get_meta("queue")
	if q.is_empty():
		o.foe = null
		return
	var f = Cast.foe(q.pop_front(), hero, r if clock == 0.0 else Yard.r)
	var at: Vector3 = o.global_position
	if o.place == "hall":
		at = world.hall.seat if f.get_meta("champion") else world.hall.seat + o.global_basis * Vector3(1.6, 0, 2.5)
	elif o.round_ > 0.0:
		at += o.global_basis * Vector3(0, 0, -o.round_ * 0.35)
	else:
		at += o.global_basis * (Vector3(0, 0, -o.half.y * 0.3) if o.place != "ship" else Vector3(0, 0, -0.6))
	f.position = at + Vector3.UP * 0.05
	f.rotation.y = o.global_rotation.y + PI
	f.set_meta("home", f.position)
	add_child(f)
	o.foe = f
	Yard.thing(f, f.name_, {"hurts": true, "size": Vector3(0.7, f.s.tall, 0.7)})
	f.died.connect(_foe_died.bind(f))
	f.landed_hard.connect(_slammed.bind(f))


# ---- the yard ----------------------------------------------------------------------------------------------------------------
func _yard(places: Array) -> void:
	var n := places.size()
	var what := ["kitchen", "forge", "stall", "rack"]
	_mix(what)
	var p = world.p
	for k in mini(n, 4):
		var f: Transform3D = world.slots[k]
		var wide: float = world.slot_wide[k]
		match what[k]:
			"kitchen":
				kitchen = Kitchen.new()
				add_child(kitchen)
				kitchen.global_transform = f
				kitchen.build(self, p, r, world.w, wide)
				kitchen.served.connect(_served)
			"forge":
				forge = Forge.new()
				add_child(forge)
				forge.global_transform = f
				forge.build(self, p, world.w, wide)
				forge.forged.connect(_forged)
			"stall":
				_stall(f, k)
			"rack":
				_rack(f)
	if n > 4:
		_corner(world.slots[4])


func _stall(f: Transform3D, k: int) -> void:
	var p = world.p
	p.frame = f
	p.prop("fantasy_props_megakit/stall_empty", Vector3(0, 0, 2.2), PI, 2.9, "box")
	p.prop("fantasy_props_megakit/stall_cart_empty", Vector3(-3.4, 0, 1.6), PI * 0.9, 0.0, "box")
	for q in [["helmet/helmet_f882f286", -0.6, 0.34], ["helmet/viking_helmet_9a1f580d", 0.0, 0.32], ["shield/shield_c8dd0c42", 0.62, 0.55], ["fantasy_props_megakit/potion_2", 0.35, 0.26], ["fantasy_props_megakit/potion_1", -0.3, 0.2]]:
		p.prop(q[0], Vector3(q[1], 1.02, 2.45), PI, q[2], "none")
	for q in [["armor/gold_armor_718e5680", 2.4, 0.75], ["fantasy_props_megakit/dummy", 2.4, 0.0]]:
		p.prop(q[0], Vector3(q[1], 1.0 if q[2] else 0.0, 1.5), PI, q[2], "none")
	p.block(Vector3(2.4, 0, 1.5), Vector3(0.7, 1.8, 0.5))
	p.prop("fantasy_props_megakit/crate_wooden", Vector3(3.5, 0, 1.3), 0.3)
	p.prop("fantasy_props_megakit/chest_wood", Vector3(1.4, 0, 1.0), PI)
	p.lamp(Vector3(0, 2.3, 3.2), Color(1.0, 0.8, 0.55), 1.8, 6.5)
	p.rug(Vector3(0, 0.0, 3.7), Vector2(3.0, 1.8), Color(world.cloth[1]))
	p.frame = Transform3D()
	if not Lib.dark:
		var who: Node3D = Lib.make("people/villager_man_2", 1.74)
		add_child(who)
		who.global_transform = f * Transform3D(Basis(Vector3.UP, PI), Vector3(0, 0, 1.35))
		Lib.play(who, "idle")
	stall = Use.at(self, f * Vector3(0, 0, 3.2), "See what the armourer sells", _trade, 1.7)
	Yard.thing(stall, "armourer", {"use": true, "good": true, "size": Vector3(1.8, 1.8, 1.0)})
	stall_at = "slot %d" % k


func _rack(f: Transform3D) -> void:
	var p = world.p
	rack_at = f
	p.frame = f
	p.prop("fantasy_props_megakit/weaponstand", Vector3(-3.3, 0, 1.2), PI, 0.0, "box")
	p.box(Vector3(-0.4, 1.75, 0.45), Vector3(4.6, 0.12, 0.1), world.w.wood, 0.0, "", false)
	p.box(Vector3(-0.4, 0.75, 0.45), Vector3(4.6, 0.12, 0.1), world.w.wood, 0.0, "", false)
	for x in [-2.6, 1.8]:
		p.box(Vector3(x, 0, 0.45), Vector3(0.14, 2.1, 0.14), world.w.wood)
	p.prop("target_dummy/target_model_88e7802b", Vector3(4.0, 0, 1.6), PI * 0.85, 0.0, "box")
	p.torch(Vector3(-0.4, 2.5, 0.36), Vector3(0, 0, 1))
	p.frame = Transform3D()
	var x := -1.9
	for k in ["sword", "spear", "hammer"]:
		var u = Use.at(self, f * Vector3(x, 0, 1.0), "Take the " + k, _arm.bind(k), 1.35)
		Yard.thing(u, k, {"use": true, "good": true, "size": Vector3(0.6, 1.5, 0.4)})
		racks[k] = u
		if not Lib.dark:
			var m: Node3D = Lib.make(preload("res://play/iron_ring/fighter_look.gd").THINGS[k].right)
			add_child(m)
			m.global_transform = f * Transform3D(Basis(Vector3.UP, PI), Vector3(x, 0.35 if k != "sword" else 0.72, 0.62))
			u.set_meta("model", m)
		x += 1.5
	bed = f * Transform3D(Basis(Vector3.UP, PI), Vector3(2.9, 0.05, 3.2))
	var d = preload("res://play/iron_ring/dummy.gd").new()
	add_child(d)
	d.global_transform = f * Transform3D(Basis(Vector3.UP, PI), Vector3(0.6, 0, 3.6))
	Yard.thing(d, "straw man", {"size": Vector3(0.8, 1.8, 0.6)})


## With five gates there is one more corner: the ring doctor's.
func _corner(f: Transform3D) -> void:
	var p = world.p
	p.frame = f
	for x in [-1.6, 1.2]:
		p.prop("fantasy_props_megakit/bed_twin1", Vector3(x, 0, 1.9), PI, 0.0, "box")
	p.prop("fantasy_props_megakit/nightstand_shelf", Vector3(-0.2, 0, 0.7), PI, 0.0, "box")
	p.prop("fantasy_props_megakit/shelf_small_bottles", Vector3(2.9, 1.2, 0.5), PI, 0.0, "none")
	p.prop("fantasy_props_megakit/table_large", Vector3(3.6, 0, 2.6), PI / 2, 0.0, "box")
	p.torch(Vector3(-0.2, 2.2, 0.36), Vector3(0, 0, 1))
	p.frame = Transform3D()
	bed = f * Transform3D(Basis(Vector3.UP, PI), Vector3(0, 0.05, 3.6))


## Others about the yard. They stand in the way in both kinds of run, their pictures only in one.
func _folk(places: Array) -> void:
	var out := Basis(Vector3.UP, PI)
	var some := []  # [model, height, place, moves, cloth, hand]
	var hall: Transform3D = world.gates[places.find("hall")]
	var red: Array = _tone(world.cloth[0])
	for e in [-1.0, 1.0]:  # guards at the gate of the great hall
		some.append(["people/ranger_man_3", 1.84, hall * Transform3D(out, Vector3(e * 2.45, 0, 1.25)), ["idle"], red, "spear/spear_ab94d5f0"])
	var f := rack_at
	var a := f * Vector3(-3.9, 0, 4.3)
	var b := f * Vector3(-2.4, 0, 5.0)
	for q in [[a, b, _tone(world.cloth[1])], [b, a, red]]:  # two who practise
		var to: Vector3 = q[1] - q[0]
		some.append(["people/ranger_man_2", 1.76, Transform3D(Basis(Vector3.UP, atan2(-to.x, -to.z)), q[0]), ["guard_idle", "attack1", "block", "attack2", "guard_idle"], q[2], "fantasy_props_megakit/sword_bronze"])
	some.append(["people/villager_man_3", 1.72, forge.global_transform * Transform3D(Basis(Vector3.UP, PI * 0.55), Vector3(4.35, 0, 3.6)), ["idle", "talk", "yes", "idle"], [0.08, 0.6, 0.8, 0.06], ""])  # the smith
	some.append(["people/villager_woman_2", 1.64, kitchen.global_transform * Transform3D(Basis(Vector3.UP, PI * 0.8), Vector3(-4.4, 0, 4.4)), ["idle", "talk", "idle", "yes"], [0.0, 0.7, 1.2, 0.03], ""])  # the cook
	var s: Transform3D = Transform3D()
	for q in world.slots:
		if q.origin.distance_to(stall.global_position) < 4.0:
			s = q
	var c := s * Vector3(3.3, 0, 3.6)
	var d := s * Vector3(4.15, 0, 4.3)
	some.append(["people/villager_woman_3", 1.62, Transform3D(Basis(Vector3.UP, atan2(-(d - c).x, -(d - c).z)), c), ["talk", "idle", "yes", "talk"], [0.55, 0.8, 1.1, 0.58], ""])
	some.append(["people/villager_man", 1.75, Transform3D(Basis(Vector3.UP, atan2((d - c).x, (d - c).z)), d), ["idle", "yes", "talk", "cheer"], [0.12, 0.8, 1.2, 0.09], ""])
	var body := CylinderShape3D.new()
	body.radius = 0.3
	body.height = 1.7
	for q in some:
		q[2].origin.y = 0.0
		world.p.shape(body, Transform3D(Basis(), q[2].origin + Vector3.UP * 0.85))
	if Lib.dark:
		return
	var life := Life.new()
	add_child(life)
	var chance: RandomNumberGenerator = world.p.q
	life.set_up(chance.randi())
	for q in some:
		life.person(q[0], q[1], q[2], q[3], q[4], q[5])
	for i in 4:
		var k := chance.randi() % places.size()
		life.bird(world.slots[k] * Vector3(chance.randf_range(-3.5, 3.5), 0, chance.randf_range(6.3, 7.6)))
	for i in 6:
		var k := i % places.size()
		life.crow(world.slots[k] * Vector3(chance.randf_range(-0.42, 0.42) * world.slot_wide[k], 3.95 if i % 2 else 4.45, 0.0), Vector3.ZERO)


func _tone(c: String) -> Array:  # a colour as the cloth takes it
	var q := Color(c)
	return [q.h, maxf(0.25, q.s) * 1.15, maxf(0.75, q.v * 1.25), q.h]


func _loose() -> void:
	var n: int = world.n
	for k in n:
		var f: Transform3D = world.gates[k]
		var e := 1.0 if r.randf() < 0.5 else -1.0
		Loose.make(self, "barrel", f * Vector3(e * 3.6, 0.02, 1.5), r.randf() * TAU)
		if r.randf() < 0.6:
			Loose.make(self, "crate", f * Vector3(-e * 3.7, 0.02, 1.6), r.randf() * TAU)
	for o in world.rings:
		var some: Array = {"pit": ["barrel", "crate", "stool", "bucket"], "roof": ["crate", "barrel", "bucket"], "bridge": ["crate", "barrel"], "ship": ["barrel", "bucket", "crate"], "hall": ["stool", "stool", "vase"]}[o.place]
		for i in some.size():
			var at := Vector3.ZERO
			var a := TAU * (i + r.randf_range(0.1, 0.5)) / some.size() + 0.7
			if o.round_ > 0.0:
				at = Vector3(sin(a), 0, cos(a)) * (o.round_ - 1.3)
			else:
				at = Vector3((o.half.x - 0.8) * (1.0 if i % 2 else -1.0), 0, o.half.y * (0.75 - 1.3 * i / some.size()) * -1.0)
				if o.place == "ship":
					at = Vector3(o.half.x * (0.8 if i % 2 else -0.8), 0, (i - 1) * 1.2)
			Loose.make(self, some[i], o.global_transform * (at + Vector3(0, 0.03, 0)), a)
	for what in ["bottle", "stool", "tomato", "apple", "bread", "bottle"]:
		var b = Loose.make(self, what, Vector3(0, -30, 0))
		store.append(b)
		var o = world.rings[store.size() % n]
		b.wait_there(o.seats[0] if o.seats else o.global_position)


func _spots(places: Array) -> void:
	var n := places.size()
	for k in n:
		var d := World.dir(world.angles[k])
		Yard.spot("yard %d" % k, d * 5.4, 1.6)
		Yard.spot("%d gate" % k, world.gates[k] * Vector3(0, 0, 1.6), 1.4)
	for k in n:
		var e: int = (k + 1) % n
		Yard.road("yard %d" % k, "yard %d" % e)
		Yard.road("yard %d" % k, "%d gate" % k)
		Yard.spot("slot %d" % k, world.slots[k] * Vector3(0, 0, 5.6), 1.5)
		Yard.road("yard %d" % k, "slot %d" % k)
		Yard.road("yard %d" % e, "slot %d" % k)
	for q in [[kitchen, {"pot": Vector3(-2.5, 0, 2.7), "shelves": Vector3(-0.4, 0, 1.65), "corner": Vector3(2.5, 0, 1.75), "side": Vector3(2.75, 0, 4.3)}, [["", "pot"], ["pot", "shelves"], ["shelves", "corner"], ["corner", "side"], ["side", ""]]],
			[forge, {"fire": Vector3(-2.2, 0, 2.7), "anvil": Vector3(0.9, 0, 3.6)}, [["", "fire"], ["", "anvil"], ["fire", "anvil"]]],
			[stall, {"counter": Vector3(0, 0, 0.8)}, [["", "counter"]]], [racks["spear"], {"rack": Vector3(0, 0, 1.2)}, [["", "rack"]]]]:
		var f: Transform3D = q[0].global_transform
		var home := 0
		for k in n:
			if (world.slots[k].origin as Vector3).distance_to(f.origin) < (world.slots[home].origin as Vector3).distance_to(f.origin):
				home = k
		f.basis = world.slots[home].basis
		for name_ in q[1]:
			Yard.spot(name_, f * q[1][name_], 0.8)
		for e in q[2]:
			Yard.road(e[0] if e[0] else "slot %d" % home, e[1] if e[1] else "slot %d" % home)


# ---- the door of the great hall ----------------------------------------------------------------------------------------------------
func _hall_door() -> void:
	var h: Dictionary = world.hall
	for e in [-1.0, 1.0]:
		var b := AnimatableBody3D.new()
		b.sync_to_physics = false
		b.collision_layer = 1
		b.collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = Vector3(h.wide / 2, h.high, 0.16)
		c.position = Vector3(-e * h.wide / 4, h.high / 2, 0)
		b.add_child(c)
		add_child(b)
		b.global_transform = Transform3D(h.basis, h.door + h.basis * Vector3(e * h.wide / 2, 0, 0))
		leaves.append([b, e, b.global_basis])
		if Lib.dark:
			continue
		var wood: Material = kitchen.boards(world.w.wood)
		var iron: Material = kitchen._own("rusty metal 02")
		var m := MeshInstance3D.new()
		m.mesh = BoxMesh.new()
		m.mesh.size = Vector3(h.wide / 2 - 0.02, h.high, 0.14)
		m.material_override = wood
		m.position = c.position
		b.add_child(m)
		for i in 5:
			var s := MeshInstance3D.new()
			s.mesh = BoxMesh.new()
			s.mesh.size = Vector3(h.wide / 2 - 0.04, 0.12, 0.2)
			s.material_override = iron
			s.position = Vector3(-e * h.wide / 4, 0.4 + i * (h.high - 0.9) / 4.0, 0)
			b.add_child(s)
		# half of the ring's bed on each leaf
		var bed_ := MeshInstance3D.new()
		bed_.mesh = Forge.arc(PI / 2 if e > 0 else -PI / 2, PI * 1.5 if e > 0 else PI / 2, 0.52, 0.13)
		bed_.material_override = iron
		bed_.transform = Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(-e * h.wide / 2, 1.65, 0.06))
		b.add_child(bed_)
		var half := MeshInstance3D.new()
		half.mesh = Forge.arc(PI / 2 if e > 0 else -PI / 2, PI * 1.5 if e > 0 else PI / 2, 0.52, 0.085)
		var gold := StandardMaterial3D.new()
		gold.albedo_color = Color(0.75, 0.72, 0.68)
		gold.metallic = 0.85
		gold.roughness = 0.3
		gold.emission_enabled = true
		gold.emission = Color(1.0, 0.55, 0.2)
		gold.emission_energy_multiplier = 0.5
		half.material_override = gold
		half.transform = Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(-e * h.wide / 2, 1.65, 0.14))
		half.visible = false
		b.add_child(half)
		leaves[-1].append(half)
	door = Use.at(self, h.door + h.basis * Vector3(0, 0, 0.9), "The bed of a ring is in this door", _at_door, 1.8)
	Yard.thing(door, "hall door", {"use": true, "size": Vector3(3.4, 4.4, 0.4)})


func _at_door(_by: Node3D) -> void:
	if hall_open:
		return
	if not whole:
		hud.say("Locked. It wants a ring of iron: %d of %d." % [pieces, needed], "")
		return
	hall_open = true
	for l in leaves:
		if l.size() > 3:
			l[3].visible = true
	door.off()
	cam.shake(0.3)
	Yard.did("unlock")
	Yard.did("open")
	Yard.gain(0.04, "the great hall is open")
	hud.say("The ring turns. The great hall is open.", "")
	_say_goal()


# ---- what one wins and buys -------------------------------------------------------------------------------------------------------
func _served(sips: int, good: float) -> void:
	hero.sips += sips
	hero.heals = 0.42 if good > 0.99 else 0.25
	Yard.gain(0.08, "the fighter's stew")
	Yard.heal(0.3, "a bowl of stew")
	hud.say("Your flask is full: %d sips for all fights." % sips if good > 0.99 else "It tastes strange, but it warms: %d sips." % sips, "potion")
	_show()
	_say_goal()


func _arm(_by: Node3D, what: String) -> void:
	hero.wield(what)
	for k in racks:
		if racks[k].has_meta("model"):
			racks[k].get_meta("model").visible = k != what
	Yard.did("take")
	if not armed:
		armed = true
		Yard.did("prepare")
		Yard.gain(0.04, "a weapon in hand")
	hud.say({"sword": "Sword and shield: quick, and the best guard.", "spear": "The spear: keeps them away from you.", "hammer": "The hammer: slow, but no guard holds against it."}[what], "")
	_say_goal()


func _price(k: String) -> int:
	return roundi(GOODS[k][1] * lerpf(0.9, 1.25, Yard.hard) / 5.0) * 5


func _trade(_by: Node3D) -> void:
	var lines := []
	var keys := []
	for k in GOODS:
		if k in bought:
			continue
		keys.append(k)
		lines.append([GOODS[k][0], str(_price(k)), ""])
	lines.append(["Nothing today", "", ""])
	Yard.did("talk")
	pick = lines.size() - 1
	for k in plan:
		if k in keys and money >= _price(k):
			pick = keys.find(k)
			break
	hud.choose("The armourer. You have %d coins." % money, lines, func(i: int):
		if i < 0 or i >= keys.size():
			return
		var k: String = keys[i]
		if money < _price(k):
			hud.say("Not enough coins.", "coin")
			return
		money -= _price(k)
		bought.append(k)
		Yard.did("buy")
		Yard.did("trade")
		Yard.gain(0.04 if bought.size() == 1 else 0.02, "bought " + k)
		match k:
			"cap":
				hero.armour = 1.0 - (1.0 - hero.armour) * 0.8
				hero.look.wear({"hat": ["helmet/helmet_f882f286", 0.33, -0.02, 0.0, 0.0]})
			"mail":
				hero.armour = 1.0 - (1.0 - hero.armour) * 0.68
				hero.look.wear({"mail": ["armor/gold_armor_718e5680", 0.6, -0.28, 0.0, 0.0]})
			"flask":
				hero.sips += 2
			"whirl":
				hero.s.charge = 0.6
				hud.say("Hold strike, then let go: a blow all around.", "")
		_show())


func _forged() -> void:
	whole = true
	Yard.did("craft")
	Yard.gain(0.1, "the Iron Ring is whole")
	hud.say("The ring is whole. The great hall waits.", "")
	Marks.burst(self, forge.anvil.global_position + Vector3.UP * 1.3, "stars", 1.8)
	_show()
	_say_goal()


func _show() -> void:
	hud.count("coin", money)
	hud.won = pieces
	hud.of = needed
	if not whole:
		hud.count("piece", pieces, needed)
	hud.hand("potion" if hero.sips > 0 else "", hero.sips)


func _say_goal() -> void:
	var t := ""
	if not armed or not kitchen.done and beaten == 0:
		t = "Cook the stew, take a weapon" if not armed and not kitchen.done else "Take a weapon from the rack" if not armed else "Cook the fighter's stew"
	elif pieces < needed:
		t = "Win the ring's pieces: %d of %d" % [pieces, needed]
	elif not whole:
		t = "Forge the ring in the yard"
	elif not hall_open:
		t = "Open the great hall"
	else:
		t = "Beat the champion"
	if t != _goal:
		_goal = t
		hud.goal(t)


# ---- a duel --------------------------------------------------------------------------------------------------------------------------------
func _begin(o) -> void:
	var f = o.foe
	duel = {"ring": o, "foe": f, "t": 0.0, "state": "bow", "brain": Brain.new(f, hero, o, f.kind, Yard.hard), "throw": 5.0 + 3.0 * Yard.r.randf(), "phase": 1, "hits": 0}
	if o.door:
		o.door.shut = true
	hero.ring = o
	f.ring = o
	hero.foe = f
	hero.stance = true
	f.stance = true
	f.foe = hero
	f.set_physics_process(true)
	f.look.play("yes", 1.0)
	hud.boss(f.name_, f.own_health)
	hud.say(f.get_meta("says"), "")
	Yard.did("choose the way")
	if crowd:
		crowd.cheer(o, 2.0)


func _duel(d: float) -> void:
	var o = duel.ring
	var f = duel.foe
	duel.t += d
	if duel.state == "bow":
		if duel.t > 1.1:
			duel.state = "fight"
		return
	if duel.state == "over":
		return
	duel.brain.step(d)
	o.step(d, [hero, f])
	hud.boss(f.name_, f.own_health)
	if hero.mode != "dead" and hero.global_position.y < o.global_position.y - 1.6:
		hero.die("fell out of the ring")
	if f.mode != "dead" and f.global_position.y < o.global_position.y - 1.6:
		Yard.did("outplay")
		f.die("fell out of the ring")
		return
	if f.get_meta("champion") and duel.phase == 1 and f.own_health <= 0.5 and f.mode != "dead":
		_second(f, o)
	if hero.mode == "dead":
		_beaten()
		return
	_crowd_throws(d, o, f)


## The sea takes whoever has lost and falls into it; nobody has to look at him from below.
func _sea() -> void:
	if hero.mode != "dead" and duel == null and int(clock * 60.0) % 8:
		return
	for who in [hero] + world.rings.map(func(o): return o.foe):
		if is_instance_valid(who) and who.mode == "dead" and who.visible and who.global_position.y < world.sea - 0.3:
			Marks.burst(self, Vector3(who.global_position.x, world.sea + 0.2, who.global_position.z), "splash", 2.5)
			who.visible = false
			who.velocity = Vector3.ZERO
			who.set_physics_process(false)


## The champion gets up once more, and now he means it.
func _second(f, o) -> void:
	duel.phase = 2
	var b = duel.brain
	b.phase = 2
	b.todo.clear()
	b.charge = 0.0
	b.pause = 1.8
	b.slow *= 0.88
	f.fight.stop()
	f.safe = 1.7
	f.poise += 1.0
	f.s.run *= 1.18
	Yard.did("boss phase")
	Yard.gain(0.1, "the champion's second wind")
	f.look.play("cheer", 1.4)
	cam.shake(0.5)
	Marks.wave(self, f.global_position + Vector3.UP * 0.1, 6.0, 0.7, Color(1.0, 0.4, 0.15))
	if f.kind == "lord":
		f.s.block = false
		f.look.hold("left", "")
		f.s.run *= 1.15
		hud.say("He throws his shield away.", "")
	elif f.kind == "headsman":
		hud.say("Fire runs along his blade.", "")
	else:
		hud.say("Now he is angry.", "")
	f.look.anger()
	if crowd:
		crowd.cheer(o, 3.0)


func _foe_died(_why: String, f) -> void:
	if duel == null or duel.foe != f:
		return
	var o = duel.ring
	duel.state = "over"
	duel.brain.forget()
	Yard.did("down a foe")
	Yard.forget(f)
	beaten += 1
	o.clear()
	hud.boss("")
	hero.stance = false
	hero.foe = null
	hero.ring = null
	duel = null
	hero.look.play("cheer", 1.4)
	if crowd:
		crowd.cheer(o, 5.0)
	if f.get_meta("champion"):
		o.beaten = true
		ending = 2.2
		Yard.gain(1.0 - Yard.progress, "beat the champion")
		return
	Yard.gain(0.4 / lessons, "beat " + f.name_)
	var prize := 40 + 5 * roundi(2.0 * hero.health)
	money += prize
	hud.pop("+%d" % prize, f.global_position + Vector3.UP * 2.0, Color(1.0, 0.85, 0.3))
	if o.place != "hall":
		o.beaten = true
		if o.door:
			o.door.shut = false
		var at: Vector3 = f.global_position if o.edge(f.global_position) > 0.8 and f.global_position.y > o.global_position.y - 0.5 else o.global_position
		at.y = o.global_position.y
		_drop(at, o)
	else:
		o.set_meta("wait", 3.0)
	_show()


func _drop(at: Vector3, o) -> void:
	var n := Node3D.new()
	n.name = "Piece"
	add_child(n)
	n.global_position = at
	drops.append([n, o])
	Yard.thing(n, "piece of the ring", {"good": true, "size": Vector3(0.9, 0.3, 0.9)})
	if not Lib.dark:
		var m := MeshInstance3D.new()
		m.mesh = Forge.arc(0.1, TAU / needed - 0.1, 0.5, 0.085)
		var iron := StandardMaterial3D.new()
		iron.albedo_color = Color(0.5, 0.48, 0.46)
		iron.metallic = 0.8
		iron.roughness = 0.35
		iron.emission_enabled = true
		iron.emission = Color(1.0, 0.6, 0.2)
		iron.emission_energy_multiplier = 0.6
		m.material_override = iron
		m.position = Vector3(-0.3, 0.09, -0.3)
		n.add_child(m)
		Look.beacon(n, Color("#ffc860"), 7.0, 0.5)


func _beaten() -> void:
	var o = duel.ring
	var f = duel.foe
	duel.state = "over"
	duel.brain.forget()
	o.clear()
	hud.boss("")
	hero.stance = false
	hero.foe = null
	hero.ring = null
	f.stance = false
	f.glad = true
	f.pad.rest()
	if crowd:
		crowd.cheer(o, 3.0)
	duel = null
	lost += 1
	ending = -1.7
	lost_to = o


func _back() -> void:
	var o = lost_to
	var f = o.foe if o else null
	carried = true
	if lost >= 3:
		hud.finish(false, "The tournament is over", "%d of %d pieces won" % [pieces, needed], func(): Yard.over(false, "lost three fights"))
		return
	hud.through(func():
		carried = false
		var pay := mini(money, 25)
		money -= pay
		hero.visible = true
		hero.set_physics_process(true)
		hero.checkpoint = bed.origin
		hero.checkpoint_face = bed.basis.get_euler().y
		hero.come_back()
		cam.snap()
		if o:
			f.glad = false
			f.own_health = minf(1.0, f.own_health + 0.3)
			if f.get_meta("champion") and f.own_health <= 0.5:
				f.own_health = 0.75
			f.put(f.get_meta("home"), o.global_rotation.y + PI)
			if o.door:
				o.door.shut = false
		Yard.did("checkpoint")
		hud.say("Patched up%s. %s" % [" for %d coins" % pay if pay else "", "One more chance." if lost == 1 else "Last chance."], "heart")
		_show())


## Flung against the stakes of the pit.
func _slammed(_v: Vector3, f) -> void:
	if duel and duel.ring.spikes and duel.ring.edge(f.global_position) < 0.95 and f.mode != "dead":
		f.safe = 0.0
		var was: float = f.lying
		f.lying = 0.0
		f.take_hit(0.12 if f != hero else 0.06, duel.ring.global_position, "the stakes of the pit", 0.3)
		f.lying = was
		Marks.burst(self, f.chest(), "sparks", 1.2)


## Those who watch take sides: bread for a brave fighter, a bottle for one who only runs.
func _crowd_throws(d: float, o, f) -> void:
	for b in store:
		if b.flying > 0.0 and not b.gone:
			b.flying += d
			for q in [hero, f]:
				if b.flying > 0.25 and b.global_position.distance_to(q.global_position + Vector3.UP * 0.9) < 0.95 and b.linear_velocity.length() > 3.0:
					b.flying = 0.0
					if b.kind == "bread":
						break
					q.take_hit(0.04 if q == hero else 0.05, b.global_position, "hit by a " + b.kind + " from the crowd", 3.0)
					if b.left > 0:
						b.smash()
					break
			if b.flying > 2.5:
				b.flying = 0.0
		elif b.kind == "bread" and b.visible and not b.gone and b.global_position.distance_to(hero.global_position) < 0.95 and hero.health < 0.98 and hero.mode == "ground" and b != hero.hands.holds:
			b.gone = true
			b.wait_there(o.seats[0] if o.seats else o.global_position)
			b.gone = false
			hero.heal(0.1, "bread from the crowd")
			hero.look.heal()
			Yard.treat("bread")
	spat = maxf(0.0, spat - d)
	duel.throw -= d
	if duel.throw > 0.0 or o.seats.is_empty():
		return
	duel.throw = lerpf(9.0, 5.5, Yard.hard) + 3.0 * Yard.r.randf()
	var love: float = duel.hits - 2.0 * (1.0 - hero.health) + Yard.r.randf_range(-1.5, 1.5)
	duel.hits = 0
	var kinds := ["bread", "bread"] if love > 1.0 and hero.health < 0.8 else ["bottle", "stool", "tomato", "apple"]
	var some := store.filter(func(b): return b.kind in kinds and b.flying <= 0.0 and b != hero.hands.holds and (not b.gone or true))
	if some.is_empty():
		return
	var b = some[Yard.r.randi() % some.size()]
	b.left = Loose.KINDS[b.kind][4]
	b.gone = false
	b.add_to_group("carry")
	var from: Vector3 = o.seats[Yard.r.randi() % o.seats.size()] + Vector3.UP * 1.5
	var who = f if love > 2.5 and kinds.size() > 2 else hero
	var to: Vector3 = who.global_position + (who.velocity * 0.4 if kinds.size() > 2 else Vector3(Yard.r.randf_range(-1.5, 1.5), 0, Yard.r.randf_range(-1.5, 1.5)))
	if o.edge(to) < 0.5:
		to = o.global_position + (to - o.global_position) * 0.6
	to.y = o.global_position.y + 0.3
	var secs := clampf(from.distance_to(to) / 9.0, 0.9, 1.7)
	b.hurl(from, to, secs)
	var m := Marks.ground(self, "circle", to - Vector3.UP * 0.25, 0.0, 0.6, 0.0, Color(1.0, 0.75, 0.2) if kinds.size() == 2 else Color(1.0, 0.3, 0.1))
	if m:
		m.life = secs


# ---- time goes on --------------------------------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	clock += d
	_sea()
	if hall_open and _door_at < 1.0:
		_door_at = minf(1.0, _door_at + d / 1.5)
		for l in leaves:
			l[0].global_basis = l[2].rotated(Vector3.UP, l[1] * -1.85 * smoothstep(0.0, 1.0, _door_at))
	if ending != 0.0:
		var was := ending
		ending = move_toward(ending, 0.0, d)
		if ending == 0.0:
			if was > 0.0:
				hud.finish(true, "Champion of the Iron Ring", "%d coins, %d sips left" % [money, hero.sips], func(): Yard.over(true))
			else:
				_back()
		return
	if carried:
		return
	if hero.mode == "dead" and duel == null:  # drowned or crushed between two fights: that costs a chance too
		lost += 1
		ending = -1.7
		lost_to = null
		return
	for q in drops.duplicate():
		if hero.global_position.distance_to(q[0].global_position) < 1.15 and hero.mode != "dead":
			drops.erase(q)
			Yard.forget(q[0])
			Look.burst("shine", q[0].global_position + Vector3.UP * 0.4, {"color": Color("#ffc860")})
			q[0].queue_free()
			pieces += 1
			Yard.did("take")
			Yard.treat("piece of the ring")
			hud.say("A piece of the Iron Ring: %d of %d." % [pieces, needed], "")
			_show()
			_say_goal()
	if duel:
		_duel(d)
	else:
		for o in world.rings:
			if o.has_meta("wait"):
				o.set_meta("wait", o.get_meta("wait") - d)
				if o.get_meta("wait") <= 0.0:
					o.remove_meta("wait")
					o.foe.queue_free()
					_next_foe(o)
				continue
			if o.beaten or o.foe == null or o.foe.mode == "dead" or hero.mode == "dead":
				continue
			if o.place == "hall" and not hall_open:
				continue
			if o.edge(hero.global_position) > 1.0 and absf(hero.global_position.y - o.global_position.y) < 1.2 and hero.mode in ["ground", "roll"]:
				_begin(o)
				break
	# bodies far away rest
	idle_t -= d
	if idle_t <= 0.0:
		idle_t = 0.5
		for o in world.rings:
			if is_instance_valid(o.foe) and clock > 1.0:
				o.foe.set_physics_process(o.foe.global_position.distance_to(hero.global_position) < 26.0 and not (o.beaten and o.foe.time > 3.0))


# ---- what one would go for ---------------------------------------------------------------------------------------------------------------------------
func _next_ring():
	for o in order:
		if not o.beaten:
			return o
	return null


func _flat_to(p: Vector3) -> float:
	return Vector2(p.x - hero.global_position.x, p.z - hero.global_position.z).length()


func wants() -> Array:
	if hud.waiting():
		return [hud.want(pick)]
	if hero.mode == "dead" or ending != 0.0:
		return []
	if duel:
		var f = duel.foe
		if hero.sips > 0 and hero.health < 0.42 and duel.state == "fight":
			return [{"what": "a sip from the flask", "verb": "drink", "at": hero, "press": "y" if hero.sip <= 0.0 and _flat_to(f.global_position) > 1.8 else "", "far": func(): return 6.0 + maxf(0.0, 5.0 - _flat_to(f.global_position)) - 3.0 * hero.sip}]
		return [{"what": "beat %s %d" % [f.name_, duel.phase], "verb": "fight", "at": f, "radius": 1.5, "far": func(): return maxf(0.0, _flat_to(f.global_position) - 1.7) + 30.0 * f.own_health}]
	if drops:
		return [{"what": "piece of the ring", "verb": "take", "at": drops[0][0], "radius": 0.8}]
	if not kitchen.done:
		var w: Dictionary = kitchen.want(hero)
		if w:
			return [w]
	if not armed:
		return [_use_want("the " + chosen, "take", racks[chosen])]
	if not kitchen.done:
		var left: float = kitchen.need - kitchen.cooking
		return [{"what": "be back at the pot", "verb": "wait", "at": kitchen.pot_use, "radius": 1.2, "far": func(): return _flat_to(kitchen.pot_use.global_position) + maxf(0.0, left)}]
	if hero.sips > 0 and hero.health < (0.6 if hero.sips > 1 else 0.45):
		return [{"what": "a sip from the flask", "verb": "drink", "at": hero, "press": "y" if hero.sip <= 0.0 else "", "far": func(): return 4.0 - 3.0 * hero.sip}]
	if bought.is_empty() or money >= 90 and bought.size() < 3:
		for k in plan:
			if k not in bought and money >= _price(k):
				return [_use_want("the armourer", "buy", stall)]
	var o = _next_ring()
	if o:
		return [{"what": "fight " + o.foe.name_, "verb": "go", "at": o.global_position, "radius": 1.0}]
	if not whole:
		var w: Dictionary = forge.want(hero)
		return [w] if w else []
	if not hall_open:
		return [_use_want("the great hall", "unlock", door)]
	return [{"what": "the champion's ring", "verb": "go", "at": _hall_ring().global_position, "radius": 1.0}]


func _hall_ring():
	for o in world.rings:
		if o.place == "hall":
			return o
	return null


func _use_want(what: String, verb: String, at: Node3D) -> Dictionary:
	var o := {"what": what, "verb": verb, "at": at, "radius": 0.9}
	var gap := at.global_position - hero.global_position
	gap.y = 0.0
	if gap.length() < 1.25 and (gap.length() < 0.5 or gap.normalized().dot(hero.forward()) > 0.2) and hero.hands.holds == null:
		o.press = "x"
	return o
