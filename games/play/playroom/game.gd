extends "res://yard/game.gd"
## PLAYROOM. A meadow, a field with terraces or a room, full of things out of the library, and every few seconds another wish: go to the
## lantern, take the yellow star that floats up there, strike the barrel, look at the ship. The place says nothing about what is wanted:
## only the word does. The sleeping process chooses its own hundred models out of eleven thousand (--stock=number); its lives draw from them.
## One kind in ten is never used here (--held shows only those): for the examination.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Look := preload("res://kit/look.gd")
const Hud := preload("res://kit/hud.gd")
const STOCK := 120
const WISHES := 16  # so many fulfilled wishes win a life
const LONG := 90.0  # seconds
const FLOORS := ["grass", "stone floor", "cobblestone", "sand", "dirt", "snow", "wood planks", "marble", "mossy stone", "brick", "gravel", "tiles", "carpet", "concrete"]
const WALLS := ["stone wall", "brick wall", "castle wall", "rock", "wood planks", "mossy stone wall", "plaster", "wallpaper"]
const PEOPLE := ["knight", "ranger man", "ranger woman", "villager man", "villager woman", "viking", "ninja", "pirate", "soldier", "robot", "wizard", "astronaut", "farmer", "chef", "skeleton", "goblin", "cowboy", "worker", "elf", "king"]
## Parts of buildings and clothes, tiles, and what nobody would call a thing
const NOT := ["floor", "roof", "ceiling", "railing", "pipe", "pipes", "cornice", "foundation", "ground", "terrain", "road", "street", "sidewalk", "kerb", "crosswalk", "tile", "water", "river", "handle", "hook", "hair", "beard",
	"eyebrows", "sleeves", "shirt", "boots", "trousers", "outfit", "armour", "armor", "hood", "gloves", "hatch", "gutter", "vent", "duct", "cable", "petals", "blood", "socket", "latch", "dash", "lid", "grip", "scope", "stock", "silencer",
	"prototype", "scaffolding", "support", "frame", "trim", "wall", "window", "path", "field", "parts", "game", "beam", "bars", "block3", "line", "stone", "pieces", "decoration", "corner", "crossing", "grate", "end", "top"]

const BRIGHT := ["dawn", "morning", "noon", "afternoon", "sunset", "overcast", "winter", "desert", "alien", "candy", "poison"]
const ROOMY := ["daylight", "evening", "torches", "neon", "bright", "ice", "crystals"]
const DARK := ["candles", "moonlit", "gloom", "alarm", "furnace"]

static var stock := []  # the entries this process has loaded
static var said := {}  # id -> other ways to name it (names.json, written by a language model that saw the picture)

var hero: CharacterBody3D
var cam: Camera3D
var items := []
var want_ := {}  # verb, item, until, near: what he already stood at when it was said
var clock := 0.0
var held := 0.0  # how long he has looked at it
var done_ := 0
var last = null
## For the examination: wishes after which he came to any thing, those where the first one was the right one, and how many that would be by chance
var score := [0, 0, 0.0]
var waits := false


class Solid extends StaticBody3D:
	var game: Node
	var item: Dictionary

	func take_hit(_share = 0.0, _from = null, _why := "", _push := 0.0) -> bool:
		game.struck(item)
		return true


func about() -> Dictionary:
	if stock.is_empty():
		_load_stock(int(Yard.args.get("stock", "0")), Yard.args.has("held"))
	return {
		"title": "Playroom",
		"manual": "Many things stand and float about here. You are told what is wanted, and it changes all the time. Go to it, take it by touching it, strike it, or look at it until it is in the middle of the picture. Jump for what floats high up.",
		"buttons": Hero.buttons("platformer"),
		"steer": "camera", "skills": [1, 2, 3, 5, 8], "minutes": 1.5,
		"names": stock.reduce(func(all, e): return all + names_of(e), []),
	}


static func plain(kind: String) -> String:
	return kind.trim_prefix("still ")


## [short name, the same with its looks, another word]
static func names_of(e: Dictionary) -> Array:
	return said.get(e.id, []) if said.get(e.id, []) else [plain(e.kind)]


## Which models this process shows: first a kind, then one or two of that kind, so that rare things come as often as trees.
static func _load_stock(which: int, apart: bool) -> void:
	if FileAccess.file_exists("res://play/playroom/names.json"):
		said = JSON.parse_string(FileAccess.get_file_as_string("res://play/playroom/names.json"))
	var kinds := {}
	for e in Lib.all:
		var k := plain(e.kind)
		if e.what != "model" or e.get("tris", 0) > 6000 or apart != (hash(k) % 10 == 0) or Array(k.split(" ")).any(func(w): return w in NOT) or k.begins_with("board game"):
			continue
		if e.size[1] < 0.18 * maxf(e.size[0], e.size[2]) or said and not said.has(e.id):  # lies flat on the floor, or nobody could say what it is
			continue
		if not kinds.has(k):
			kinds[k] = []
		kinds[k].append(e)
	var c := RandomNumberGenerator.new()
	c.seed = which * 7919 + 5
	var names := kinds.keys()
	names.sort()
	while stock.size() < STOCK and names:
		var some: Array = kinds[names.pop_at(c.randi() % names.size())]
		var e: Dictionary = some[c.randi() % some.size()]
		stock.append(e)
		some = some.filter(func(o): return names_of(o).size() > 1 and names_of(e).size() > 1 and names_of(o)[1] != names_of(e)[1])
		if some and c.randf() < 0.6:  # the blue star and the yellow one
			stock.append(some[c.randi() % some.size()])
	for e in stock:
		Lib.make(e).free()


## over: so much higher than it looks, so that nobody gets over it
func _box(size: Vector3, at: Vector3, skin: Material, turn := 0.0, over := 0.0) -> void:
	var b := StaticBody3D.new()
	var q := CollisionShape3D.new()
	q.shape = BoxShape3D.new()
	q.shape.size = size + Vector3(0, over, 0)
	q.position.y = 0.5 * over
	b.add_child(q)
	var m := MeshInstance3D.new()
	m.mesh = BoxMesh.new()
	m.mesh.size = size
	m.material_override = skin
	b.add_child(m)
	b.transform = Transform3D(Basis(Vector3.UP, turn), at)
	add_child(b)


func build(r: RandomNumberGenerator) -> void:
	var kind := r.randf()
	var room := kind > 0.75
	var wide := r.randf_range(4.5, 7.5) if room else r.randf_range(7.0, 14.0)  # half of it
	var ground := Lib.surface(FLOORS[r.randi() % FLOORS.size()], r, r.randf_range(1.5, 4.0))
	var skin := Lib.surface(WALLS[r.randi() % WALLS.size()], r, r.randf_range(1.5, 3.5))
	_box(Vector3(2.0 * wide + 24.0, 1.0, 2.0 * wide + 24.0), Vector3(0, -0.5, 0), ground)
	var high := r.randf_range(2.6, 4.0) if room else r.randf_range(0.8, 3.0)
	for i in 4:
		var a := 0.5 * PI * i
		_box(Vector3(2.0 * wide + 1.0, high, 0.5), Vector3(sin(a), 0, cos(a)) * (wide + 0.25) + Vector3(0, 0.5 * high, 0), skin, a, 14.0)
	var tops := []  # what one can stand on besides the ground: middle, half width
	if kind > 0.4:
		var other := Lib.surface(WALLS[r.randi() % WALLS.size()], r, r.randf_range(1.0, 2.5))
		for i in r.randi_range(1, 2) if room else r.randi_range(2, 7):
			var size := Vector3(r.randf_range(1.6, 4.5), r.randf_range(0.4, 1.3), r.randf_range(1.6, 4.5))
			var at := Vector3(r.randf_range(-1, 1), 0, r.randf_range(-1, 1)) * (wide - 2.5)
			if at.length() < 3.0 or tops.any(func(t): return t.at.distance_to(at) < 4.0):
				continue
			_box(size, at + Vector3(0, 0.5 * size.y, 0), other)
			tops.append({"at": at + Vector3(0, size.y, 0), "half": 0.5 * minf(size.x, size.z) - 0.3, "far": 0.5 * Vector2(size.x, size.z).length()})
	hero = Hero.new("platformer", {"model": Lib.pick(PEOPLE[r.randi() % PEOPLE.size()], r), "run": r.randf_range(4.5, 8.0), "jump": r.randf_range(1.3, 2.2), "jumps": 1 + r.randi() % 2, "tall": r.randf_range(1.3, 1.8), "dead": 0.0})
	var yaw := r.randf() * TAU
	hero.rotation.y = yaw
	add_child(hero)
	var eyes: bool = Yard.feel.get("eyes", false)
	cam = Cam.new(hero, {"kind": "first" if eyes else "lakitu" if r.randf() < 0.3 else "behind", "distance": 0.0 if eyes else r.randf_range(3.6, 7.5), "height": 0.0 if eyes else r.randf_range(0.2, 1.4), "tilt": r.randf_range(-0.45, -0.1), "fov": r.randf_range(50, 75)})
	add_child(cam)
	_strew(r, wide, tops)
	Look.dress(self, r, {"where": "room", "light": ROOMY if r.randf() < 0.9 else DARK} if room else {"where": "outdoors", "light": BRIGHT if r.randf() < 0.9 else ["dusk", "night", "storm", "polar", "ember"]})
	if r.randf() < 0.6:
		add_child(Hud.any(r, {"pause": false, "hints": false}))
	for t in Yard.things:
		t.was = t.node.global_position
	_next()


func _strew(r: RandomNumberGenerator, wide: float, tops: Array) -> void:
	var chosen := []
	var many := r.randi_range(5, 9) if wide < 8.0 else r.randi_range(8, 15)
	while chosen.size() < many:
		var k := r.randi() % stock.size()
		for j in [k, k + 1] if k + 1 < stock.size() and stock[k + 1].kind == stock[k].kind else [k]:
			if not stock[j] in chosen:
				chosen.append(stock[j])
	for e: Dictionary in chosen:
		var most := maxf(maxf(e.size[0], e.size[2]), e.size[1])
		var big := clampf(most, 0.65, 2.6) * r.randf_range(0.85, 1.35)
		var solid := big > 1.1 or r.randf() < 0.3
		var item := {"entry": e, "name": "", "solid": solid, "tall": e.size[1] * big / most, "half": 0.25 * (e.size[0] + e.size[2]) * big / most, "spin": 0.0, "lift": 0.0, "walks": 0.0, "gone": false}
		var at := Vector3.ZERO
		for k in 40:
			at = Vector3(r.randf_range(-1, 1), 0, r.randf_range(-1, 1)) * (wide - 0.8 - item.half)
			var top = tops[r.randi() % tops.size()] if tops and r.randf() < 0.35 else null
			if top:
				at = top.at + Vector3(r.randf_range(-1, 1), 0, r.randf_range(-1, 1)) * maxf(0.0, top.half - item.half)
			elif tops.any(func(t): return Vector2(t.at.x - at.x, t.at.z - at.z).length() < t.far + item.half + 0.4):
				continue
			if Vector2(at.x, at.z).length() > 2.2 + item.half and items.all(func(o): return Vector2(o.home.x - at.x, o.home.z - at.z).length() > o.half + item.half + 1.1):
				break
			at = Vector3.INF
		if at == Vector3.INF:
			continue
		var names := names_of(e)
		var twin := chosen.any(func(o): return o != e and o.kind == e.kind)
		item.name = names[1 if twin and names.size() > 1 else r.randi() % names.size()]
		if items.any(func(o): return o.name in names or item.name in names_of(o.entry)):
			continue
		if not solid and r.randf() < 0.55:
			item.lift = r.randf_range(0.2, 1.0) + (r.randf_range(0.4, 1.2) if r.randf() < 0.4 else 0.0)
			item.spin = r.randf_range(1.0, 4.0) * (1 if r.randf() < 0.5 else -1)
		elif e.rigged and "walk" in e.clips and r.randf() < 0.6:
			item.walks = r.randf_range(0.6, 2.0)
			item.solid = false
		var n := Lib.make(e, float(e.get("body", e.size[1])) * big / most)
		var body := Solid.new() if item.solid else Node3D.new()
		if item.solid:
			body.collision_layer = 1 | 8  # solid, and seen by blows
			body.game = self
			body.item = item
			body.add_child(Lib.shape(n, "box"))
		body.add_child(n)
		body.position = at + Vector3(0, item.lift, 0)
		body.rotation.y = r.randf() * TAU
		add_child(body)
		item.node = body
		item.look = n
		item.home = at
		item.turn = r.randf() * TAU
		items.append(item)
		Yard.thing(body, item.name, {"good": not item.solid, "use": item.solid, "size": Vector3(2.0 * item.half, item.tall, 2.0 * item.half)})


## How far the body is from a thing: over the ground from skin to skin, and up or down
func _gap_to(o: Dictionary) -> Vector2:
	var p: Vector3 = o.node.global_position
	var h := hero.global_position
	var low := maxf(0.0, maxf(p.y - (h.y + hero.s.tall), h.y - (p.y + o.tall)))
	return Vector2(maxf(0.0, Vector2(p.x - h.x, p.z - h.z).length() - o.half - 0.32), low)


func _at(o: Dictionary) -> bool:
	var g := _gap_to(o)
	return g.x < 0.6 and g.y < 0.5


## The next wish: anything that is here, half of the time something in sight
func _next() -> void:
	var some := items.filter(func(o): return not o.gone and o != last)
	if some.size() < 3:  # new life in the old place: what was taken comes back
		for o in items:
			if o.gone:
				_back(o)
		some = items.filter(func(o): return o != last)
	if some.is_empty():
		return
	var r: RandomNumberGenerator = Yard.r
	var seen := some.filter(func(o): return Yard.things.any(func(t): return t.node == o.node and t.visible))
	if seen.size() > 1 and r.randf() < 0.6:
		some = seen
	var o: Dictionary = some[r.randi() % some.size()]
	var p := r.randf()
	var verb := "look" if p < 0.12 or _at(o) else "go" if p < 0.45 else ("strike" if o.solid else "take")
	last = o
	held = 0.0
	want_ = {"verb": verb, "item": o, "until": clock + 7.0 + 2.2 * _gap_to(o).x / maxf(hero.s.run, 1.0) + (4.0 if verb != "look" else 0.0), "near": items.filter(_at)}
	waits = verb != "look"


func _back(o: Dictionary) -> void:
	o.gone = false
	add_child(o.node)
	Yard.thing(o.node, o.name, {"good": not o.solid, "use": o.solid, "size": Vector3(2.0 * o.half, o.tall, 2.0 * o.half)})


func _done(o: Dictionary, away: bool) -> void:
	done_ += 1
	Look.burst("shine", o.node.global_position + Vector3(0, 0.5 * o.tall, 0))
	if away:
		o.gone = true
		Yard.forget(o.node)
		remove_child(o.node)
	Yard.gain(1.0 / WISHES, want_.verb + " " + o.name)
	if done_ >= WISHES:
		Yard.over(true)
	else:
		_next()


func struck(o: Dictionary) -> void:
	if want_ and want_.item == o and want_.verb == "strike" and not o.gone:
		_done(o, Yard.r.randf() < 0.5)


## How far the thing is from the middle of the picture, in radians
func _aside(o: Dictionary) -> float:
	var to: Vector3 = o.node.global_position + Vector3(0, 0.5 * o.tall, 0) - cam.global_position
	return (-cam.global_basis.z).angle_to(to)


func _physics_process(d: float) -> void:
	clock += d
	for o in items:
		if o.gone:
			continue
		if o.spin:
			o.node.rotation.y += o.spin * d
			o.node.position.y = o.home.y + o.lift + 0.12 * sin(2.5 * clock + o.turn)
		elif o.walks:
			o.turn += 0.5 * o.walks * d
			var to: Vector3 = o.home + Vector3(sin(o.turn), 0, cos(o.turn)) * 1.2
			var way: Vector3 = to - o.node.position
			o.node.rotation.y = atan2(-way.x, -way.z)
			o.node.position = to
			Lib.play(o.look, "walk", 0.15, o.walks / 1.1)
		elif o.entry.rigged:
			Lib.play(o.look, "idle")
	if not want_ or Yard.ended:
		return
	var o: Dictionary = want_.item
	if waits:
		want_.near = want_.near.filter(_at)  # what he stood at when the wish came counts only after he has left it
		var met := items.filter(func(q): return not q.gone and _at(q) and not q in want_.near)
		if met:
			waits = false
			score[0] += 1
			score[1] += int(o in met)
			score[2] += float(met.size()) / maxi(1, items.filter(func(q): return not q.gone).size())
	var g := _gap_to(o)
	match want_.verb:
		"go":
			if g.x < 0.6 and g.y < 0.5:
				return _done(o, false)
		"take":
			if g.x < 0.12 and g.y < 0.1:
				return _done(o, true)
		"look":
			held = held + d if _aside(o) < 0.17 and Yard.things.any(func(t): return t.node == o.node and t.visible) else 0.0
			if held > 0.4:
				return _done(o, false)
	if clock > want_.until:
		_next()
	if clock > LONG:
		Yard.over(false, "the time is up")


## With --boxes: what is in sight and where on the picture: how many, then for each the number of its name in about().names, left, top, right, bottom (shares of the picture)
func facts() -> PackedFloat32Array:
	var o := PackedFloat32Array()
	if not Yard.args.has("boxes"):
		return o
	o.append(0.0)
	var names: Array = about().names
	var size: Vector2 = get_viewport().get_visible_rect().size
	for q in items:
		if q.gone or o.size() > 50 or not Yard.things.any(func(t): return t.node == q.node and t.visible):
			continue
		var low := Vector2.INF
		var top := -Vector2.INF
		for i in 8:
			var at: Vector3 = q.node.global_position + Vector3(q.half * (1 if i & 1 else -1), q.tall * (i >> 1 & 1), q.half * (1 if i & 4 else -1))
			if cam.is_position_behind(at):
				low = Vector2.INF
				break
			var on := cam.unproject_position(at) / size
			low = low.min(on)
			top = top.max(on)
		if low != Vector2.INF:
			o.append_array([names.find(q.name), low.x, low.y, top.x, top.y])
			o[0] += 1.0
	return o


func wants() -> Array:
	if not want_:
		return []
	var o: Dictionary = want_.item
	match want_.verb:
		"look":
			return [{"what": o.name, "verb": "look at", "at": o.node, "far": func(): return 3.0 * maxf(0.0, _aside(o) - 0.1)}]
		"take":
			return [{"what": o.name, "verb": "take", "at": o.node, "radius": 0.8 * o.half}]
		"strike":
			return [{"what": o.name, "verb": "strike", "at": o.node, "radius": o.half + 0.6, "press": "b" if _gap_to(o).x < 1.0 else ""}]
	return [{"what": o.name, "verb": "go", "at": o.node, "radius": o.half + 0.6}]
