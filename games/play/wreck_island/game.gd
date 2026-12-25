extends "res://yard/game.gd"
## WRECK ISLAND. You wake on a beach, the ship is lost. Live off the island, build a raft of five parts, sail it through the gap in the reef.
## game.gd: rules, needs, goals.  isle.gd: the land.  things.gd: what lies, grows and burns.  beasts.gd  pack.gd  raft.gd  sky.gd  screen.gd

const Look := preload("res://kit/look.gd")
const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Foe := preload("res://kit/foe.gd")
const Isle := preload("res://play/wreck_island/isle.gd")
const Things := preload("res://play/wreck_island/things.gd")
const Make := preload("res://play/wreck_island/make.gd")
const Beasts := preload("res://play/wreck_island/beasts.gd")
const Pack := preload("res://play/wreck_island/pack.gd")
const Raft := preload("res://play/wreck_island/raft.gd")
const Sky_ := preload("res://play/wreck_island/sky.gd")
const Screen := preload("res://play/wreck_island/screen.gd")

const VIEW := {"distance": 5.6, "height": 0.55, "fov": 66.0, "tilt": -0.2}
const BODY := {"weapon": "fists", "power": 0.13, "reach": 1.55, "glide": 0.0, "block": false, "charge": 0.0, "heavy": 0.0, "lock": 0.0, "backstab": 1.0, "run": 5.9, "sprint": 7.6, "roll": 3.3, "swim": 3.1, "jump": 1.35,
	"climb": 2.6, "throw": 7.0, "push": 60.0, "fall_safe": 7.0, "dead": 2.2, "breath": 25.0, "buttons": {"crouch": "", "lock": "", "block": "", "aim": "", "shoot": "", "heavy": "", "reload": ""}}
const PEOPLE := ["ultimatemodularcharacters/beach_character", "ultimatemodularwomen/adventurer", "ultimatemodularcharacters/adventurer", "ultimatemodularcharacters/casual_character", "ultimatemodularwomen/punk", "ultimatemodularcharacters/hoodie_character"]

var isle: RefCounted
var hero: CharacterBody3D
var cam: Camera3D
var pack: RefCounted
var raft: Node3D
var sky: Node
var screen: CanvasLayer
var grounds := []  # paints that get wet
var seas := []
var food := 0.8
var water := 0.75
var warmth := 0.9
var cold := false
var asleep := false
var web_open := false
var felled := 0
var picks := []  # everything small one can pick up
var drinks := []
var chest: Node3D
var camp_chest: Node3D
var mast: Node3D
var web: Node3D
var _tar_seen := false
var _looked := [false, false]
var falling: Node3D  # the last tree that was felled
var floats := []
var _tide := 0.0
var _past := []  # those that fall past the body just now
var tar: Node3D
var _count := 0
var _hungry := false
var _thirsty := false
var _freezing := false
var _gave := {}
var _pains := {}
var _warned := {}
var _told := 0.0
var _slept := 0
var _bed: Node3D


## The camera of the kit makes thin what hangs between it and the body. Not the raft: one stands on it.
class Eye extends "res://kit/cam.gd":
	var firm: Node3D

	func _init(who = null, how := {}) -> void:
		super(who, how)

	func _in_the_way(m: MeshInstance3D, to: Vector3) -> bool:
		return not (firm and firm.is_ancestor_of(m)) and super(m, to)


func about() -> Dictionary:
	return {
		"title": "Wreck Island",
		"manual": "Your ship broke on the reef and the sea threw you onto a wild island. Build a raft and leave it! The raft lies at the red stakes on the beach and needs five parts: logs (make an axe and fell trees), rope to lash them, hot pitch to make them tight (tar from the dark cave, melted in the captain's pot over your fire), the old mast with its sail from the ruin on the wolf hill, and water and roast meat for the voyage. The captain's chest lies in the wreck off the beach. Keep an eye on health, hunger, thirst and warmth, the four rings below. Drink at the river, eat what you find, roast meat until it is brown but not black. Nights are cold and the wolves hunt: they fear fire and torches. A bed beside a burning fire lets you sleep until morning. A storm drowns fires. When the raft is ready, push it off and steer through the gap between the red flags in the reef.",
		"buttons": {"a": "jump; make the chosen thing in the craft menu", "b": "strike with axe or spear, fell trees; throw what you carry; close a menu", "x": "use, pick up, put down, drink, feed the fire", "y": "open and close the craft menu (choose with the stick)", "r": "tap to roll, hold to sprint", "l": "eat or drink what you need most"},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9],
		"minutes": 8,
	}


func build(r: RandomNumberGenerator) -> void:
	pack = Pack.new(self)
	screen = Screen.new(self)
	sky = Sky_.new(self, r)
	isle = Isle.new()
	isle.build(self, r)
	Look.dress(self, r, {"where": "outdoors", "light": "morning", "weather": "clear", "style": ["real", "painted", "real"], "sky": "drawn", "size": 60.0, "shafts": 0.6})
	add_child(sky)
	add_child(screen)
	_people(r)
	_furnish(r)
	_animals(r)
	sky.dress()
	screen.fade(0.0, 0.7)
	screen.big = ""
	screen.say("You are alive. The ship is lost.", "wave-crest")


func _people(r: RandomNumberGenerator) -> void:
	var a: float = isle.base + isle.side * r.randf_range(0.07, 0.17)
	var at: Vector3 = isle.on(isle.dir(a) * (isle.edge(a) - r.randf_range(4.0, 6.0)), 0.05)
	var change := BODY.duplicate(true)
	change.model = PEOPLE[r.randi() % PEOPLE.size()]
	change.lives = 4 - roundi(1.4 * Yard.hard)
	hero = Hero.new("adventurer", change)
	hero.position = at
	hero.rotation.y = atan2(at.x, at.z) + r.randf_range(-0.5, 0.5)  # looks inland
	add_child(hero)
	hero.hands = Things.Hands.new(hero, self)
	hero.died.connect(_died)
	hero.returned.connect(_back)
	hero.hurt.connect(_hurt)
	cam = Eye.new(hero, VIEW)
	add_child(cam)


func _furnish(r: RandomNumberGenerator) -> void:
	var at: Dictionary = isle.at
	raft = Raft.new(self)
	var out: Vector3 = isle.dir(isle.base)
	raft.position = isle.on(at.site, 0.12)
	raft.rotation.y = atan2(-out.x, -out.z)
	add_child(raft)
	cam.firm = raft
	var shown := 0
	for t in isle.trees:
		var n := Things.Tree_.new(self, t, r.randf() * TAU)
		add_child(n)
		if t.at.distance_to(at.camp) < 20.0 and shown < 7:
			shown += 1
			Yard.thing(n, "tree", {"good": true, "size": Vector3(0.8, 3.0, 0.8)})
	# the wreck and the captain's chest
	var bank: Vector3 = isle.on(at.wreck)
	var away: Vector3 = (at.wreck * Vector3(1, 0, 1)).normalized()
	var across := Vector3(-away.z, 0, away.x)
	_ship(bank, away, across, r)
	chest = Things.Chest.new(self, true)
	chest.position = isle.on(at.wreck - away * 1.0 + across * r.randf_range(-1.6, 1.6))
	chest.rotation.y = atan2(away.x, away.z) + r.randf_range(-0.6, 0.6)
	chest.rotation.z = 0.08
	add_child(chest)
	camp_chest = Things.Chest.new(self, false)
	var side_ := Vector3(cos(isle.base), 0, -sin(isle.base)) * (1.0 if r.randf() < 0.5 else -1.0)
	camp_chest.position = isle.on(at.camp + side_ * 5.2)
	camp_chest.rotation.y = atan2(side_.x, side_.z)
	add_child(camp_chest)
	# washed ashore
	for i in 2 if Yard.hard < 0.7 else 1:
		var a: float = isle.base + (0.16 + 0.07 * i) * (1.0 if i == 0 else -1.0) * isle.side + r.randf_range(-0.03, 0.03)
		var l := Things.Log.new(self)
		l.position = isle.on(isle.dir(a) * (isle.edge(a) - r.randf_range(3.6, 5.5)), 0.3)
		l.rotation.y = a + r.randf_range(-0.5, 0.5)
		add_child(l)
	var hold := ["fibre", "coconut", "wood", "stone", "berries", "raw"]
	for i in 6:
		var a: float = isle.base + isle.side * r.randf_range(-0.24, 0.5)
		var f := Things.Flotsam.new(self, i % 3 == 0, hold[(i + r.randi()) % hold.size()])
		var far: float = isle.edge(a) - r.randf_range(2.0, 7.5) if i < 4 else isle.edge(a) + r.randf_range(4.0, 8.0)
		f.position = isle.on(isle.dir(a) * far, 0.05) if i < 4 else isle.dir(a) * far - Vector3(0, 0.45, 0)
		if f.position.distance_to(at.site) < 4.5:
			f.position = isle.on(isle.dir(a + 0.12) * (isle.edge(a + 0.12) - 5.0), 0.05)
		f.rotation = Vector3(0, r.randf() * TAU, 0)
		add_child(f)
	# what one gathers: some near the camp, the rest all over the island
	var plenty := lerpf(1.25, 0.8, Yard.hard)
	for q in [["wood", 6, 5.0, 17.0], ["stone", 5, 5.0, 17.0], ["fibre", 4, 6.0, 18.0]]:
		for i in roundi(q[1] * plenty):
			_strew(q[0], at.camp, q[2], q[3], r)
	for q in [["wood", 7], ["stone", 5], ["fibre", 4], ["berries", 5]]:
		for i in roundi(q[1] * plenty):
			_strew(q[0], Vector3.ZERO, 0.0, 38.0, r)
	for q in isle.land.rivers:
		var line: PackedVector2Array = q[0]
		for i in line.size():
			var p := Vector3(line[i].x, 0, line[i].y)
			if isle.edge(atan2(p.x, p.z)) - p.length() < 2.0:
				break
			if i % 3 == 1:
				var w := Things.Drink.new(self)
				add_child(w)
				w.global_position = isle.on(p)
				drinks.append(w)
			if i % 4 == 2:
				var way := (line[mini(i + 1, line.size() - 1)] - line[i - 1]).normalized()
				var s := 1.0 if i % 8 == 2 else -1.0
				var off := Vector3(-way.y, 0, way.x) * s * r.randf_range(2.7, 3.4)
				for reed in [p + off, p - off, p + off * 0.75, p - off * 0.75]:  # where one can walk
					if isle.land.steep(reed.x, reed.z) < 27.0:
						_put("fibre", isle.on(reed))
						break
	var nuts := 0
	for t in isle.trees:
		if t.palm and nuts < 6:
			nuts += 1
			_put("coconut", isle.on(t.at + isle.dir(r.randf() * TAU) * 1.1))
	# the cave
	web = Things.Web.new(self)
	web.position = at.web
	web.rotation.y = atan2(at.web_way.x, at.web_way.z)
	add_child(web)
	for i in 3:
		var n := _put("tar", at.tar + isle.dir(i * 2.1 + r.randf()) * 1.1 + Vector3(0, 0.02, 0))
		if i == 0:
			tar = n
	_put("rope", at.nook + Vector3(0.3, 0.02, 0.2))
	if Make.seen:
		var goo: StandardMaterial3D = Make.paint(self, "", Color("0d0b0a"))
		goo.roughness = 0.1
		for i in 4:
			Make.part(self, Make.pole(0.03, 0.75 - 0.12 * i, 16), goo, at.tar + isle.dir(i * 1.9) * 0.6 * float(i > 0) + Vector3(0, 0.05, 0))
		for q in [at.hall + Vector3(0, 3.0, 0), at.tar + Vector3(0, 2.2, 0)]:  # a little daylight through cracks, so that one is never quite blind
			Look.lamp("glow", self, q, {"color": Color("8fb4d8"), "power": 0.28, "reach": 7.0})
	# the hill
	mast = Things.Mast.new(self)
	mast.position = at.lookout + Vector3(0, 0.3, 0)
	mast.rotation.y = at.ruin_yaw + r.randf_range(-0.3, 0.3)
	add_child(mast)
	if Make.seen:
		_flag(at.flag, 6.0, 1.7, 0.42)
		for q in at.posts:
			_flag(Vector3(q.x, -1.0, q.z), 6.2, 1.6, 0.12)
		var gulls := Beasts.Gulls.new()
		gulls.position = Vector3(at.wreck.x, 0, at.wreck.z)
		add_child(gulls)


func _flag(foot: Vector3, high: float, big: float, ragged: float) -> void:
	Make.part(self, Make.pole(high, 0.07, 8, 0.7), Make.paint(self, "bark brown", Color(1.0, 0.9, 0.8), Vector3(1, 3, 1)), foot + Vector3(0, high / 2, 0))
	var n := MeshInstance3D.new()
	var p := PlaneMesh.new()
	p.size = Vector2(big, big * 0.62)
	p.subdivide_width = 10
	p.subdivide_depth = 6
	p.orientation = PlaneMesh.FACE_Z
	n.mesh = p
	var m := ShaderMaterial.new()
	m.shader = preload("res://play/wreck_island/sail.gdshader")
	m.set_shader_parameter("tex", Lib.surface("hessian", null, 0.0).albedo_texture)
	m.set_shader_parameter("tone", Color("d8402e"))
	m.set_shader_parameter("stripe", Color("f0dfc0"))
	m.set_shader_parameter("belly", 0.12)
	m.set_shader_parameter("ragged", ragged)
	n.material_override = m
	n.position = foot + Vector3(0, high - big * 0.36, 0)
	n.rotation.y = atan2(sky.wind.x, sky.wind.z) - PI / 2
	n.position += Vector3(cos(n.rotation.y), 0, -sin(n.rotation.y)) * big / 2
	add_child(n)


func _ship(bank: Vector3, away: Vector3, across: Vector3, r: RandomNumberGenerator) -> void:
	var lean := r.randf_range(0.2, 0.32) * (1.0 if r.randf() < 0.5 else -1.0)
	var at := bank + away * 4.6 + across * r.randf_range(-1.5, 1.5)
	at.y = -1.5
	var turn := Basis(Vector3.UP, atan2(across.x, across.z) + r.randf_range(-0.25, 0.25)) * Basis(Vector3.FORWARD, lean) * Basis(Vector3.RIGHT, r.randf_range(-0.12, 0.12))
	var b := StaticBody3D.new()
	b.collision_layer = 1
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(4.6, 4.4, 15.5)
	c.position.y = 2.2
	b.add_child(c)
	b.transform = Transform3D(turn, at)
	add_child(b)
	if Make.seen:
		b.add_child(Lib.make(["ship/pirate_ship_low_poly_d9953f66", "ship/ship_b7c5cacd"][r.randi() % 2]))
	else:
		r.randi()
	for i in 7:  # broken wood around it
		var q: Vector3 = bank + isle.dir(r.randf() * TAU) * r.randf_range(2.4, 5.0)
		if Make.seen:
			var m := BoxMesh.new()
			m.size = Vector3(0.3, 0.07, r.randf_range(1.2, 2.6))
			Make.part(self, m, Make.paint(self, "weathered brown planks", Color(0.9, 0.82, 0.72), Vector3(1, 3, 1)), isle.on(q, 0.06), Vector3(r.randf_range(-0.15, 0.15), r.randf() * TAU, r.randf_range(-0.2, 0.2)))
		else:
			for k in 4:
				r.randf()


func _strew(what: String, mid: Vector3, from: float, to: float, r: RandomNumberGenerator) -> void:
	for tries in 14:
		var q: Vector3 = mid + isle.dir(r.randf() * TAU) * sqrt(lerpf(from * from, to * to, r.randf()))
		var inland: float = isle.edge(atan2(q.x, q.z)) - q.length()
		if inland < (3.0 if what != "fibre" else 7.0) or isle.land._busy(q.x, q.z) in [2, 3, 4] or isle.land.steep(q.x, q.z) > 24.0 or q.distance_to(isle.at.site) < 4.0:
			continue
		if picks.any(func(p): return p.position.distance_squared_to(q) < 4.0) or isle.trees.any(func(t): return t.at.distance_squared_to(q) < 1.6):
			continue
		_put(what, isle.on(q))
		return


func _put(what: String, at: Vector3, n := 1) -> Node3D:
	var p := Things.Pick.new(self, what, n)
	p.position = at
	p.rotation.y = at.x * 2.7 + at.z
	if what in ["berries", "fibre", "stone", "tar"]:  # grows, washes ashore, seeps out again
		p.regrow = 110.0
	add_child(p)
	picks.append(p)
	return p


## Something falls out: of a tree, a crate, a beast.
func drop(what: String, at: Vector3, n := 1) -> void:
	var q := at
	if isle.land.y(at.x, at.z) < -0.3:  # the waves carry it to the beach
		var a := atan2(at.x, at.z)
		q = isle.dir(a) * (isle.edge(a) - 2.5)
	elif isle.in_rock(at):
		q.y = at.y
		_put(what, q, n)
		return
	_put(what, isle.on(q), n)


func _animals(r: RandomNumberGenerator) -> void:
	var at: Dictionary = isle.at
	var wolves := 2 + roundi(2.0 * Yard.hard)
	for i in wolves:
		var w := Beasts.Wolf.new(self, {"does": "sleep", "hearts": 2.0 if Yard.hard < 0.3 else 3.0})
		var a: float = isle.at.ruin_yaw + [1.9, -1.9, 2.6, -2.6][i % 4]
		w.position = isle.on(at.hill - isle.dir(a) * r.randf_range(4.2, 6.2), 0.05)
		w.rotation.y = r.randf() * TAU
		add_child(w)
	for i in 1 if Yard.hard < 0.6 else 2:
		var b := Beasts.Boar.new(self, {"hearts": lerpf(3.0, 5.0, Yard.hard)})
		var q: Vector3 = at.clearing.lerp(at.crag if i == 0 else at.hill, 0.45) + isle.dir(isle.base + PI) * r.randf_range(4.0, 8.0)
		b.position = isle.on(q, 0.05)
		b.rotation.y = r.randf() * TAU
		add_child(b)
	for i in 2:
		var q: Vector3 = isle.dir(isle.base + PI + r.randf_range(-0.9, 0.9)) * r.randf_range(14.0, 28.0)
		if isle.land._busy(q.x, q.z) in [2, 3]:
			q = at.clearing
		add_child(Beasts.Prey.new(self, ["deer", "stag"][i % 2], isle.on(q)))
	for i in 4 if Yard.hard < 0.5 else 3:
		var a: float = isle.base + [0.3, -0.24, 0.55, -0.7][i] * isle.side + r.randf_range(-0.05, 0.05)
		add_child(Beasts.Prey.new(self, "crab", isle.on(isle.dir(a) * (isle.edge(a) - r.randf_range(2.5, 6.0)))))
	add_child(Beasts.Shark.new(self))


func _process(_d: float) -> void:
	pack.follow()
	if Make.seen and is_instance_valid(cam):
		var eye: Vector3 = cam.global_position
		var to: Vector3 = hero.global_position + Vector3(0, 1.1, 0)
		for t in get_tree().get_nodes_in_group("trees"):
			if absf(t.position.x - eye.x) < 12.0 and absf(t.position.z - eye.z) < 12.0 or t._leaves and t._leaves[0].transparency > 0.0:
				t.clear(eye, to, cam)


# ---- the rules -----------------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	_count += 1
	if _count == 3:
		isle.chart(get_world_3d().direct_space_state)
	if Yard.ended or hero == null:
		return
	if not hero.ground_normal.y > 0.2:  # the engine sometimes answers "floor" without a direction, the kit divides by it
		hero.ground_normal = Vector3.UP
	pack.tick(d)
	if _count % 6 == 1 and raft.state == "build" and hero.mode != "dead":
		_needs(6.0 * d)
	if _count % 3 == 0:
		_float()
	if asleep:
		_sleeping()
		return
	if screen.menu == "" and hero.pad.human and Input.is_action_just_pressed("l") and hero.mode in ["ground", "air", "swim"]:
		pack.eat()
	if _count % 6 == 0:
		_feel()


func _needs(d: float) -> void:
	var easy := lerpf(0.75, 1.5, Yard.hard)
	food = maxf(0.0, food - d * easy / 400.0)
	water = maxf(0.0, water - d * easy / 300.0)
	var away: bool = near_fire(5.0) or in_cave() and pack.torch_lit()
	var chill := 0.0
	if hero.mode == "swim":
		chill = 1.0 / 45.0
	elif sky.storm > 0.5 and not in_cave():
		chill = 1.0 / 70.0
	elif sky.night():
		chill = 1.0 / 130.0 if pack.torch_lit() else 1.0 / 85.0
	if near_fire(5.0):
		warmth = minf(1.0, warmth + d / 9.0)
	elif chill > 0.0 and not away:
		warmth = maxf(0.0, warmth - d * easy * chill)
	else:
		warmth = minf(1.0, warmth + d / 40.0)
	cold = warmth < 0.2
	for q in [[food, "hunger", 0.018], [water, "thirst", 0.026], [warmth, "the cold", 0.024]]:
		if q[0] <= 0.0:
			_pains[q[1]] = _pains.get(q[1], 0.0) + d
			if _pains[q[1]] > 2.0:  # it gnaws every two seconds
				_pains[q[1]] = 0.0
				hero._lose(q[2] * 2.0 * easy, q[1])
				Look.edge(Color("a02a1c"))
		if q[0] < 0.25 and not _warned.has(q[1]):
			_warned[q[1]] = true
			screen.say({"hunger": "You are hungry. Eat something (L).", "thirst": "You are thirsty. Drink at the river.", "the cold": "You are freezing. Find a fire!"}[q[1]], {"hunger": "chicken-leg", "thirst": "water-drop", "the cold": "flame"}[q[1]])
		elif q[0] > 0.5:
			_warned.erase(q[1])
	if food > 0.5 and water > 0.5 and warmth > 0.4 and Yard.health < 1.0:
		Yard.health = minf(1.0, Yard.health + d / 70.0)


## Barrels, crates and logs swim. Asked for twenty times a second; the push stays until it is asked for again.
func _float() -> void:
	for b in floats:
		if not is_instance_valid(b) or b.freeze:
			continue
		var p: Vector3 = b.global_position
		var wave: float = 0.12 * (1.0 + 2.0 * sky.storm) * sin(_count * 0.03 + p.x * 0.5 + p.z * 0.3)
		var under: float = clampf((wave + 0.05 - p.y) / 0.8, 0.0, 1.0)
		if under > 0.0:
			var v: Vector3 = b.linear_velocity
			var shore := -Vector3(p.x, 0, p.z).normalized() * 0.5 + Vector3(-p.z, 0, p.x).normalized() * 0.35 * sin(_count * 0.004)
			b.constant_force = b.mass * (Vector3.UP * 24.0 * under * 1.8 - v * Vector3(0.8, 3.0, 0.8) + shore * 1.2)
			b.constant_torque = -b.angular_velocity * b.mass * 0.25
		elif b.constant_force != Vector3.ZERO:
			b.constant_force = Vector3.ZERO
			b.constant_torque = Vector3.ZERO


## Ground and rock are thin skins: what was pressed through them (one end in the hill, a boar on top) comes out again.
func _dig_up(b: RigidBody3D) -> void:
	var box: AABB = hero.hands._box(b)
	var mid: Vector3 = b.global_transform * box.get_center()
	if Vector2(mid.x, mid.z).length() > isle.reef - 1.0 or mid.y > 60.0:  # nothing leaves the lagoon but the raft
		var a := atan2(mid.x, mid.z)
		b.linear_velocity = Vector3.ZERO
		b.angular_velocity = Vector3.ZERO
		b.global_position = isle.on(isle.dir(a) * (isle.edge(a) - 3.0), 0.6)
		return
	var out: Vector3 = (mid - isle.at.crag) * Vector3(1, 0, 1)
	var crag: bool = out.length() < 19.0
	var sunk: bool = mid.y < isle.land.y(mid.x, mid.z) - 0.04
	if not sunk and not (crag and isle.stone(mid) > 0.2):
		return
	b.linear_velocity = Vector3.ZERO
	b.angular_velocity = Vector3.ZERO
	if crag:  # step by step away from the middle of the stone
		b.global_position += out.normalized() * 0.5
		mid += out.normalized() * 0.5
	var ground: float = isle.land.y(mid.x, mid.z)
	if mid.y < ground + 0.5 * box.size.y:
		b.global_position.y += ground - mid.y + 0.5 * box.size.y + 0.12
		if box.size.x > 1.5:
			var half: Vector3 = (b.global_basis.x * Vector3(1, 0, 1)).normalized() * 0.5 * box.size.x
			hero.hands.lay(b, isle.land.y(mid.x - half.x, mid.z - half.z), isle.land.y(mid.x + half.x, mid.z + half.z))


## Ten times a second: what the use button would do, what comes next.
func _feel() -> void:
	pack.show_tools("axe" if _tree_near() else "")
	if is_instance_valid(mast) and mast.freeze and mast.taken and mast != hero.hands.holds and not raft.mast:
		mast.freeze = false  # it lay still until it was taken; let go of, it falls
	for b in floats:  # what came to lie on the head falls past the body and stays loose of it until one has stepped aside
		if not is_instance_valid(b) or b.freeze:
			continue
		_dig_up(b)
		var to: Vector3 = b.global_position - hero.global_position
		var far := Vector2(to.x, to.z).length()
		if b in _past:
			if far > 2.1 or b == hero.hands.holds:
				_past.erase(b)
				hero.remove_collision_exception_with(b)
		elif to.y > 1.2 and to.y < 3.0 and far < 1.3 and b != hero.hands.holds:
			_past.append(b)
			hero.add_collision_exception_with(b)
			b.apply_central_impulse(Vector3.DOWN * b.mass * 0.5)
	if is_instance_valid(mast) and not mast.freeze and mast != hero.hands.holds:  # it does not stay leaning against the wall
		var m: Vector3 = mast.global_position
		if m.y > isle.land.y(m.x, m.z) + 0.8 and not isle._on_top(m) and mast.linear_velocity.length() < 0.5:
			mast.apply_central_impulse(((m - isle.at.lookout) * Vector3(1, 0, 1)).normalized() * mast.mass * 1.8)
	if not Yard.teacher.copy:  # only words
		_words()
	if sky.night() and Foe.near(self, 14.0) and not _warned.has("wolves"):
		_warned["wolves"] = true
		screen.say("Wolves! They fear fire and torches.", "wolf-head")
	if web_open and not _tar_seen and in_cave():
		for i in 2:
			if hero.global_position.distance_to(isle.at.chambers[i]) < 3.4:
				_looked[i] = true
				if isle.at.chambers[i] == isle.at.tar:
					_tar_seen = true
					screen.say("Black tar seeps out of the rock!", "gooey-daemon")
	_tide += 0.1
	if _tide > 50.0:  # new crabs come out of the sea
		_tide = 0.0
		if get_tree().get_nodes_in_group("prey").filter(func(p): return p.kind == "crab").size() < 3:
			var a: float = isle.base + Yard.r.randf_range(-0.9, 0.9)
			var q: Vector3 = isle.on(isle.dir(a) * (isle.edge(a) - 2.0))
			if q.distance_to(hero.global_position) > 14.0:
				add_child(Beasts.Prey.new(self, "crab", q))
	if hero.global_position.y < -8.0:
		hero.put(isle.on(isle.at.camp, 0.2))


func _words() -> void:
	screen.hint = _hint() if screen.menu == "" else ""
	_told -= 0.1
	if _told <= 0.0:
		_told = 0.4
		var w := _next()
		screen.goal = w.get("say", w.get("what", "")).capitalize() if w.get("say", "") == "" else w.say
		screen.goal_icon = w.get("icon", "sailboat")


func _tree_near() -> bool:
	for t in get_tree().get_nodes_in_group("trees"):
		if t.global_position.distance_squared_to(hero.global_position) < 6.3:
			return true
	return false


func _hint() -> String:
	if hero.mode not in ["ground", "swim"] or asleep or raft.state != "build":
		return ""
	var holds = hero.hands.holds
	if holds:
		var u := _user(1.9)
		return u.hint() if u else "Put it down"
	var best := handy()
	return best.hint() if best and best.has_method("hint") else ""


## What the use button takes hold of: the nearest thing before the body; what the goal line speaks of comes first, what is of no use just now last.
func handy() -> Node3D:
	var goal := _next()
	var aim: Node3D = goal.thing if goal.get("press", "") == "x" else null
	var best: Node3D = null
	var least := 1e9
	for grp in ["carry", "use"]:
		for n in get_tree().get_nodes_in_group(grp):
			if not n.is_visible_in_tree() or n == hero.hands.holds:
				continue
			var to: Vector3 = n.global_position - hero.global_position
			var far: float = n.reach if "reach" in n else 1.25 + 0.4 * hero.hands._size(n) + hero.s.wide
			var flat := Vector2(to.x, to.z).length()
			if flat > far or to.y > 1.1 * hero.s.tall or to.y < -0.6 * hero.s.tall:
				continue
			var ahead := Vector3(to.x, 0, to.z).normalized().dot(hero.forward()) if flat > 0.35 else 1.0
			if ahead < (0.1 if grp == "carry" else -0.3):
				continue
			var c := flat + 0.7 * (1.0 - ahead) + (0.15 if grp == "use" else 0.0)
			if n == aim:
				c -= 1.5
			if n.has_method("idle") and n.idle():
				c += 3.0
			if c < least:
				least = c
				best = n
	return best


func _user(far: float) -> Node3D:
	for u in get_tree().get_nodes_in_group("use"):
		if u.has_method("take") and u.global_position.distance_to(hero.global_position) < far:
			return u
	return null


func fires() -> Array:
	return get_tree().get_nodes_in_group("fires")


func near_fire(far: float) -> bool:
	return fires().any(func(f): return f.hot() and f.global_position.distance_to(hero.global_position) < far)


## How far wolves keep from this one: a burning fire or torch frightens them. 0: not at all.
func fear(who: Node3D) -> float:
	for f in fires():
		if f.hot() and f.global_position.distance_to(who.global_position) < 5.5:
			return 8.0
	if who == hero and pack.torch_lit():
		return lerpf(5.0, 3.4, Yard.hard)
	return 0.0


func in_cave() -> bool:
	return isle.inside.has_point(hero.global_position + Vector3(0, 0.5, 0)) and isle.in_rock(hero.global_position)


func howl() -> void:
	screen.say("Night. The wolves are out hunting.", "wolf-head")


func room_for(id: String) -> bool:
	var q: Vector3 = hero.global_position + hero.forward() * (1.7 if id == "fire" else 1.9)
	if isle.land.y(q.x, q.z) < 0.45 or isle.land.steep(q.x, q.z) > 20.0 or in_cave() or hero.global_position.y > isle.land.y(q.x, q.z) + 0.8 or q.distance_to(raft.global_position) < 3.2:
		screen.say("Not here. It needs dry, level ground.", "cancel")
		return false
	return true


func set_up(id: String) -> void:
	var q: Vector3 = hero.global_position + hero.forward() * (1.7 if id == "fire" else 1.9)
	if id == "fire":
		for f in fires():
			if not f.hot() and f.pot == "" and f.spit < 0.0:
				Yard.forget(f)
				f.queue_free()
	else:
		for b in get_tree().get_nodes_in_group("beds"):
			Yard.forget(b)
			b.queue_free()
	var n: Node3D = Things.Fire.new(self) if id == "fire" else Things.Bed.new(self)
	n.position = isle.on(q)
	n.rotation.y = hero.face
	add_child(n)
	Yard.did("prepare")
	if id == "bed":
		_bed = n
		hero.checkpoint = isle.on(hero.global_position, 0.05)
		Yard.did("checkpoint")


func gain(what: String, share: float, why: String) -> void:
	if not _gave.has(what):
		_gave[what] = true
		Yard.gain(share, why)


func made(id: String) -> void:
	if id == "axe":
		gain("axe", 0.06, "made an axe")
		screen.say("An axe! Now fell some trees (B).", "wood-axe")


func first_fire() -> void:
	gain("fire", 0.06, "the fire burns")
	hero.checkpoint = isle.on(hero.global_position, 0.05)


func open_wreck() -> void:
	pack.flint = true
	pack.pot = true
	pack.skin = 0
	gain("wreck", 0.08, "pot, flint and water skin from the wreck")
	screen.say("A pot, a flint and a water skin!", "open-treasure-chest")


func got_mast() -> void:
	gain("mast", 0.07, "found the mast and its sail")


func got_tar() -> void:
	gain("tar", 0.10, "found tar in the cave")
	Yard.did("find hidden")


func drink() -> void:
	water = 1.0
	if pack.skin >= 0:
		pack.skin = 3
	hero.look.act("pick", 0.5)
	Look.burst("splash", hero.global_position + hero.forward() * 0.6, {"size": 0.7})
	screen.say("Fresh water." if pack.skin < 0 else "Fresh water. The skin is full.", "water-drop")


func fire_at(bed: Node3D) -> bool:
	return fires().any(func(f): return f.hot() and f.global_position.distance_to(bed.global_position) < 8.0)


func sleep(bed: Node3D) -> void:
	if not (sky.night() or sky.dusk()):
		screen.say("It is too early to sleep.", "sun")
		return
	if Foe.near(self, 18.0):
		screen.say("Not while something hunts you!", "wolf-head")
		return
	if not fire_at(bed):
		screen.say("You would freeze. Light a fire beside the bed.", "small-fire")
		return
	asleep = true
	hero.stop(true)
	screen.fade(1.0, 1.4)
	sky.hasten = 34.0
	Yard.did("prepare")
	hero.checkpoint = isle.on(hero.global_position, 0.05)


func _sleeping() -> void:
	if sky.hour > 0.965 or sky.hour < 0.4:
		asleep = false
		sky.hasten = 1.0
		_slept += 1
		hero.stop(false)
		hero.heal(0.6, "a good sleep")
		food = maxf(0.1, food - 0.12)
		water = maxf(0.1, water - 0.15)
		warmth = 1.0
		Yard.treat("slept through the night")
		screen.fade(0.0, 0.8)
		screen.say("You slept well.", "sun")


func _hurt(_share: float, _why: String) -> void:
	if screen.menu:
		screen.close()


func _died(_why: String) -> void:
	var all: Dictionary = pack.lose_all()
	if all:
		var at := hero.global_position
		var q: Vector3 = isle.on(at) if not in_cave() else at
		if isle.land.y(at.x, at.z) < -0.4:
			var a := atan2(at.x, at.z)
			q = isle.on(isle.dir(a) * (isle.edge(a) - 2.5))
		var b := _put("bundle", q)
		b.goods = all
	screen.fade(1.0, 0.75)
	screen.say("You lost what you carried. Fetch it back!", "skull-crossed-bones")


func _back() -> void:
	food = maxf(food, 0.45)
	water = maxf(water, 0.45)
	warmth = maxf(warmth, 0.7)
	screen.fade(0.0, 1.0)
	cam.snap()


func leave() -> void:
	screen.big = "FREE!"
	screen.small = "You left the island on day %d." % sky.day
	Yard.gain(0.14, "through the gap in the reef")
	Yard.over(true, "sailed away from the island")


# ---- what comes next: for the words on the screen and for the teacher -----------------------------------------------------------------
func wants() -> Array:
	var w := _next()
	return [w] if w else []


## One thing to go for. radius: how near is near enough. more.plus: what else is left to do there, in metres, so that every small step counts.
func _w(what: String, at, say := "", icon := "sailboat", press := "", radius := 1.0, more := {}) -> Dictionary:
	var body: Node3D = at if at is Node3D else null
	var goal: Vector3 = body.global_position if body else at
	var way: Array = [goal, 0.0] if body == hero else isle.route(hero.global_position, goal)
	var plus: Callable = more.get("plus", Callable())
	return {"what": what, "verb": more.get("verb", "go"), "at": at if way[0] == goal else way[0], "thing": body, "radius": radius, "press": press, "say": say if say else what.capitalize(), "icon": icon, "far": func() -> float:
		var left := 0.0
		if at is Vector3:
			left = isle.route(hero.global_position, goal)[1]
		elif is_instance_valid(body) and body != hero:
			left = isle.route(hero.global_position, body.global_position)[1]
		return maxf(0.0, left - radius) + (plus.call() if plus.is_valid() else 0.0)}


func _far(n: Node3D) -> float:
	return Vector2(n.global_position.x - hero.global_position.x, n.global_position.z - hero.global_position.z).length()


func _near_pick(what: String) -> Node3D:
	var best: Node3D = null
	var least := 1e9
	for p in picks:
		if is_instance_valid(p) and p.kind == what and p.gone <= 0.0 and p.is_inside_tree() and not p.is_queued_for_deletion():
			var c: float = p.global_position.distance_squared_to(hero.global_position)
			if c < least:
				least = c
				best = p
	return best


func _fetch(what: String, missing := 1) -> Dictionary:
	var p := _near_pick(what)
	var icon: String = Pack.ICONS[what]
	var name_: String = Pack.NAMES[what]
	if p == null:
		if what == "raw":
			return _hunt()
		if what == "wood" and pack.axe:
			return _fell()
		return _w("look for " + name_, isle.at.clearing, "Look for " + name_, icon)
	return _w("take %s, %d to go" % [name_, missing], p, "Gather %s (%d more)" % [name_, missing], icon, "x" if _far(p) < p.reach - 0.1 else "", 1.0)


func _hunt() -> Dictionary:
	var best: Node3D = null
	var least := 1e9
	for p in get_tree().get_nodes_in_group("prey"):
		if p.dead:
			continue
		var c: float = _far(p) * (1.0 if p.kind == "crab" else 2.5)
		if c < least:
			least = c
			best = p
	if best == null:
		return _w("look for food", isle.at.clearing, "Look for something to eat", "chicken-leg")
	return _w("catch the " + best.kind, best, "Hunt for meat: catch a crab or a deer", "crab" if best.kind == "crab" else "meat", "b" if _far(best) < 2.0 else "", 1.0)


func _fell() -> Dictionary:
	if is_instance_valid(falling) and not falling.is_queued_for_deletion():
		var f: Node3D = falling
		return _w("fell a tree", f, "Timber! Wait for the logs", "log", "", 4.0, {"plus": func(): return maxf(0.0, 3.0 - f.t) if is_instance_valid(f) else 0.0})
	var best: Node3D = null
	var least := 1e9
	for t in get_tree().get_nodes_in_group("trees"):
		var c: float = _far(t) + 0.7 * t.global_position.distance_to(raft.global_position) + (6.0 if t.palm else 0.0) + 1.5 * t.life
		if c < least:
			least = c
			best = t
	if best == null:
		return {}
	var tree: Node3D = best
	return _w("fell a tree", tree, "Fell a tree with the axe", "wood-axe", "b" if _far(best) < 1.9 else "", 1.2, {"plus": func(): return 3.0 + 1.2 * tree.life if is_instance_valid(tree) else 3.0})


func _make(id: String, say: String) -> Dictionary:
	var miss: Array = pack.lacks(id)
	if miss:
		return _fetch(miss[0], miss[1])
	if hero.hands.holds:
		return _w("put it down", hero, "Put that down", "grab", "x")
	return _w("make: " + id, hero, say, Pack.ICONS[id], screen.steps_to(id)[0], 0.5, {"plus": func(): return 0.5 * screen.steps_to(id)[1]})


func _fire() -> Node3D:
	var best: Node3D = null
	for f in fires():
		if not f.is_queued_for_deletion() and (best == null or f.hot() and not best.hot() or f.global_position.distance_to(raft.global_position) < best.global_position.distance_to(raft.global_position) and f.hot() == best.hot()):
			best = f
	return best


func _at_camp(id: String, say: String) -> Dictionary:
	if pack.lacks(id).is_empty() and Vector2(hero.global_position.x - isle.at.camp.x, hero.global_position.z - isle.at.camp.z).length() > 4.5:
		return _w("back to the camp", isle.on(isle.at.camp), "Go back to the camp", "campfire", "", 2.5)
	return _make(id, say)


## A burning fire at the camp, step by step; {} when it burns well enough.
func _burning(least := 12.0) -> Dictionary:
	var f := _fire()
	if f == null:
		return _at_camp("fire", "Build a camp fire (Y)")
	if f.hot() and f.fuel > least:
		return {}
	if f.fuel <= least and not pack.has("wood"):
		return _fetch("wood")
	if not f.hot() and sky.too_wet():
		var w := _meanwhile()
		if w:
			return w
		return _w("wait for the rain to stop", f, "Too wet for a fire. Wait for the rain to stop", "water-drop", "", 1.6, {"plus": func(): return 0.4 * sky.rain_left()})
	if not f.hot() and not pack.flint and not pack.torch_lit():
		return _wreck()
	return _w("get the fire going", f, "Light the fire" if not f.hot() else "Feed the fire", "campfire", "x" if _far(f) < 2.3 else "", 1.5, {"plus": func(): return (3.0 if f.fuel <= least else 0.0) + (0.0 if f.lit else 2.0)})


func _wreck() -> Dictionary:
	return _w("open the captain's chest", chest, "Search the wreck off the beach", "chest", "x" if _far(chest) < 2.2 else "", 1.3)


func _to_raft(what: String, say: String, icon: String, near := 1.75) -> Dictionary:
	return _w(what, raft, say, icon, "x" if raft.global_position.distance_to(hero.global_position) < near else "", 1.4)


func _next() -> Dictionary:
	var w := _plan()
	if screen.menu == "craft" and w and not w.what.begins_with("make"):  # nothing else works while it is open
		w.press = "b"
	return w


func _plan() -> Dictionary:
	if Yard.ended or hero == null:
		return {}
	if raft.state != "build":
		return _sail()
	if asleep:
		return _w("sleep until morning", hero, "Sleep", "sleepy", "", 0.5, {"plus": func(): return 8.0 * clampf(sky.until(0.965) / sky.LONG, 0.0, 1.0)})
	if screen.menu == "store":
		return _w("close the chest", hero, "Close the chest", "chest", "b")
	var holds = hero.hands.holds
	var foe: Node3D = Foe.near(self, 11.0)
	if foe and hero.mode != "swim":
		var kept: bool = foe is Beasts.Wolf and fear(hero) > 0.0 and foe.mode not in ["wind", "hit"]
		if not kept or _far(foe) < 2.4:
			var run := Foe.away(self, 0.3, 13.0)
			if run:
				return {"what": "get away", "verb": "flee", "at": run.at, "radius": 1.0, "press": "", "say": "Get away from it!", "icon": "run", "far": run.far}
			if pack.axe or pack.spear:
				var w: Dictionary = foe.want()
				w.merge({"press": "", "say": "Fight the %s!" % foe.names, "icon": "wolf-head"})
				return w
	# the body's needs
	_thirsty = water < (0.7 if _thirsty else 0.28)
	_hungry = food < (0.55 if _hungry else 0.25)
	_freezing = warmth < (0.7 if _freezing else 0.25)
	if (_thirsty or _hungry) and screen.menu == "":
		var k: String = pack.best_food()
		if k and (k in ["skin", "coconut"] or not _thirsty) and (k != "meat" or raft.stores or pack.goods.meat > raft.meals or food < 0.12):
			return _w("eat " + k, hero, "Eat and drink (L)", "chicken-leg", "l", 0.5, {"plus": func(): return 4.0 - 2.0 * (food + water)})
	if holds == null and _thirsty:
		return _drink("Drink at the river")
	if holds == null and _freezing:
		var f := _fire()
		if f and f.hot():
			return _w("warm up at the fire", f, "Warm yourself at the fire", "flame", "", 1.8, {"plus": func(): return 12.0 * maxf(0.0, 0.72 - warmth)})
	if holds == null and _hungry and not (pack.has("meat")):
		var b := _near_pick("berries")
		if b and _far(b) < 40.0:
			return _fetch("berries")
	if holds:
		if holds is Things.Log:
			if raft.logs < raft.need:
				return _to_raft("lay log %d on the raft" % (raft.logs + 1), "Carry the log to the raft (red stakes)", "log")
			return _w("put the log down", hero, "Put it down, there are logs enough", "log", "x")
		if holds is Things.HotPot and holds.heat < 0.15 and _fire():
			return _w("warm the pitch again", _fire(), "The pitch has set. Warm it over the fire", "cauldron", "x" if _far(_fire()) < 1.8 else "", 1.4)
		if holds is Things.HotPot:
			return _to_raft("pour the pitch over the logs", "Pour the hot pitch over the raft", "cauldron")
		if holds is Things.Mast:
			return _to_raft("set up the mast", "Carry the mast to the raft", "sailboat") if raft.lashed else _to_raft("bring the mast", "Bring the mast to the raft", "sailboat", 0.0)
		return _w("put it down", hero, "Put it down", "grab", "x")
	# the raft, part by part
	if not pack.axe:
		return _make("axe", "Make a stone axe (Y)")
	if raft.logs < raft.need:
		var best: Node3D = null
		for l in get_tree().get_nodes_in_group("logs"):
			if l.is_in_group("carry") and l.visible and l.global_position.y > -0.5 and (best == null or _far(l) < _far(best)):
				best = l
		if best and _far(best) < 34.0:
			return _w("lift a log, %d to go" % (raft.need - raft.logs), best, "Fetch a log for the raft (%d of %d)" % [raft.logs + 1, raft.need], "log", "x" if _far(best) < 1.75 else "", 0.45)
		return _fell()
	if not raft.lashed:
		if pack.has("rope"):
			return _to_raft("lash the logs", "Lash the logs with the rope", "rope-coil", 2.4)
		return _make("rope", "Twist a rope (Y)")
	if not pack.flint:
		return _wreck()
	var f := _fire()
	if f == null or not f.lit and f.fuel > 0.0:
		return _burning()
	if sky.hour > 0.46 and sky.hour < 0.9 and _slept < sky.day and raft.done() < 4 and f.pot != "tar":  # the night: a bed beside the fire
		if _bed == null or not is_instance_valid(_bed) or _bed.is_queued_for_deletion():
			if pack.lacks("bed").is_empty() and _far(f) > 5.0:
				return _w("back to the fire", f, "Night falls. Back to the fire", "campfire", "", 3.5)
			return _make("bed", "Make a bed beside the fire (Y)")
		var w := _burning(45.0)
		if w:
			return w
		return _w("sleep until morning", _bed, "Sleep until morning", "sleepy", "x" if _far(_bed) < 1.9 else "", 1.0, {"plus": func(): return 9.0})
	if not raft.pitched:
		if f.pot != "tar" and not pack.has("tar"):
			if pack.torch < 25.0 and not web_open or pack.torch <= 0.0:
				return _make("torch", "Make a torch for the cave (Y)")
			if not web_open and is_instance_valid(web):
				return _w("burn the web in the cave", web, "Enter the cave in the crag", "torch", "x" if _far(web) < 2.0 else "", 1.0, {"plus": func(): return 3.0 - 2.5 * web.burning if is_instance_valid(web) else 0.0})
			var t := _near_pick("tar")
			if t and not _tar_seen:  # look into one chamber, then into the other
				var room: int = 0 if not _looked[0] else 1
				return _w("search the cave for tar, chamber %d" % (room + 1), isle.at.chambers[room], "Search the cave for tar", "cave-entrance", "", 1.0)
			var about := get_tree().get_nodes_in_group("carry").filter(func(q): return q is Things.HotPot)
			if about:
				return _w("take the pot of pitch", about[0], "Pick up the pot of pitch", "cauldron", "x" if _far(about[0]) < 1.6 else "", 0.9)
			if t:
				return _w("take the tar", t, "Scoop up the tar", "gooey-daemon", "x" if _far(t) < 1.6 else "", 0.9)
		if f.pot != "tar" or f.pot_t < f.MELT:
			var w := _burning(30.0)
			if w:
				return w
			if f.pot == "tar" and f.pot_t < f.MELT and f.spit < 0.0 and not raft.stores and not pack.has("meat", raft.meals):  # one thing cooks, meanwhile the next
				if pack.has("raw"):
					return _roast(f)
				w = _fetch("raw")
				if w.what.begins_with("catch the crab") or w.what.begins_with("take raw"):
					return w
		var ready: bool = f.pot == "tar" and f.pot_t >= f.MELT
		return _w("make hot pitch", f, "Take the pot off, pour it over the raft" if ready else "Let the tar melt" if f.pot == "tar" else "Melt the tar over the fire", "cauldron", "x" if _far(f) < 2.3 and (ready or f.pot != "tar" or f.spit < 0.0 and pack.has("raw")) else "", 1.6,
			{"plus": func(): return 0.6 * maxf(0.0, f.MELT - f.pot_t) + 1.0 if f.pot == "tar" else 8.0 if f.pot == "empty" else 9.5})
	if f.spit >= 0.0 and _far(f) < 20.0:
		return _roast(f)
	if not raft.mast:
		return _get_mast()
	if not raft.stores:
		if pack.skin < 3:
			return _drink("Fill the water skin at the river")
		if not pack.has("meat", raft.meals):
			if pack.has("raw"):
				return _roast(f)
			return _fetch("raw")
		return _to_raft("stow water and food", "Stow water and food on the raft", "barrel", 2.4)
	return _to_raft("push off", "Push the raft into the sea!", "sailboat", 2.4)


func _get_mast() -> Dictionary:
	if not raft.stores and pack.skin < 3:  # the river lies on the way
		var best: Node3D = null
		var least := 12.0
		for q in drinks:
			var more: float = _far(q) + q.global_position.distance_to(mast.global_position) - _far(mast)
			if more < least:
				least = more
				best = q
		if best:
			return _drink("Fill the water skin at the river", best)
	return _w("fetch the mast from the lookout", mast, "Fetch the old mast from the wolf hill", "wolf-head", "x" if mast.global_position.distance_to(hero.global_position) < 1.9 else "", 1.0)


## While no fire can burn there is other work, by day.
func _meanwhile() -> Dictionary:
	if hero.hands.holds or sky.night():
		return {}
	if raft.lashed and not raft.mast:
		return _get_mast()
	if not raft.stores:
		if pack.skin < 3:
			return _drink("Fill the water skin at the river")
		if pack.goods.raw + pack.goods.meat < raft.meals:
			return _fetch("raw")
	return _fetch("wood") if pack.goods.wood < 3 else {}


## Around the rocks into line with the gap, then straight through.
func _sail() -> Dictionary:
	var way: Vector3 = isle.dir(isle.gap)
	var to: Vector3 = way * (isle.reef + 14.0)
	var p: Vector3 = hero.global_position * Vector3(1, 0, 1)
	var on: bool = p.dot(way) > isle.reef - 24.0 and (p - way * p.dot(way)).length() < 7.0
	return {"what": "sail out through the gap in the reef", "verb": "go", "at": isle.sail_route(p, to)[0], "radius": 1.0, "press": "", "say": "Sail through the gap to the open sea" if on else "Sail to the gap between the red flags", "icon": "sailboat",
		"far": func() -> float: return isle.sail_route(hero.global_position * Vector3(1, 0, 1), to)[1]}


func _roast(f: Node3D) -> Dictionary:
	var done: bool = f.spit >= f.ROAST
	if not done:
		var w := _burning(6.0)
		if w:
			return w
	return _w("roast the meat", f, "Take the meat off, it is brown!" if done else "Let the meat roast" if f.spit >= 0.0 else "Roast the meat over the fire", "chicken-leg", "x" if _far(f) < 2.3 and (done or f.spit < 0.0) else "", 1.6,
		{"plus": func(): return 0.6 * maxf(0.0, f.ROAST - f.spit) + 1.0 if f.spit >= 0.0 else 7.0})


func _drink(say: String, best: Node3D = null) -> Dictionary:
	for q in drinks:
		if best == null or _far(q) < _far(best) and _far(q) < 12.0:
			best = q
	return _w("drink", best, say, "water-drop", "x" if _far(best) < 2.8 else "", 2.0)
