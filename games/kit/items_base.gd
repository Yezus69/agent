extends Node3D
## What all things of items.gd have in common. You get these nodes back from every function there.
##
##   signal happened(by)      it was taken, opened, pulled, broken, put in its place ...
##   signal changed(on)       for things that go on and off (levers, plates, doors, stations)
##   thing.what  thing.done   its plain name; whether it has happened
##   thing.use(by)            what the use button does; hint() says what that would be ("Open", "Needs the red key")
##   thing.want()             the entry for wants(): it knows by itself what has to be done before (fetch the key, pull the lever)
##   thing.open(by) thing.close() thing.switch(on, by)   from your own code
## Settings every thing understands (the last argument of every function):
##   "name": "red key"   "turn": radians around the upright axis   "color": a Color or "red" "blue" "gold" ...
##   "gain": 0.1         Yard.gain, given once when it happens      "treat": true   Yard.treat when it happens
##   "then": func(by):   called when it happens (by may be left out)
##   "model": words for the library, an entry of it, or a Node3D    "tall": its height
##   "quiet": true       no message on the screen                   "far": metres from which on it is awake

signal happened(by)
signal changed(on)

const Make := preload("res://kit/items_make.gd")

static var keeper: Node  # one per life: the clock, the bag, who is near
static var use_button := "x"

var what := "thing"
var verb := "use"
var how := {}
var done := false
var reach := 1.6
var busy := false  # keeps it awake although nobody is near
var before: Array = []  # what must have happened first, for want()
var side := Vector3.ZERO  # where one stands to use it, in its own space
var paid := false
var clocked := false  # where its bodies are follows from the clock
var stood_for := 0.0  # seconds a lever has held it still
var stopped := -1.0  # when a lever stopped it, -1: it runs


## parent, place, plain name, settings
func start(parent: Node, at: Vector3, name_: String, set_: Dictionary, size := Vector3.ONE, flags := {}) -> Node3D:
	if not is_instance_valid(keeper) or not keeper.is_inside_tree():
		keeper = load("res://kit/items_keeper.gd").new()
		var home: Node = Yard.game if is_instance_valid(Yard.game) else parent
		home.add_child(keeper)
	how = set_
	what = how.get("name", name_)
	position = at
	rotation.y = how.get("turn", 0.0)
	parent.add_child(self)
	if Make.blind:
		set_process(false)
	make()
	keeper.add(self, how.get("far", far()))
	if clocked:
		keeper.settle(self)
	if how.get("known", true) and flags.get("tell", true):
		Yard.thing(self, what, {"good": flags.get("good", false), "hurts": flags.get("hurts", false), "use": flags.get("use", false), "size": size})
	return self


func make() -> void:
	pass


func far() -> float:
	return 26.0


## Its own time: the clock less the seconds a lever has held it still, so that it goes on from where it stopped.
func time() -> float:
	return (keeper.t if stopped < 0.0 else stopped) - stood_for


func halt(on: bool) -> void:
	if on and stopped < 0.0:
		stopped = keeper.t
	elif not on and stopped >= 0.0:
		stood_for += keeper.t - stopped
		stopped = -1.0


## It happened: pays, tells, calls.
func happen(by: Node = null) -> void:
	done = true
	if how.has("gain") and not paid:
		Yard.gain(how.gain, how.get("why", what))
	if how.get("treat", false) and not paid:
		Yard.treat(what)
	paid = true
	tell(how.get("then"), by)
	happened.emit(by)


static func tell(c, by: Node = null, more = null) -> void:
	if c is Callable and c.is_valid():
		var n: int = c.get_argument_count()
		if n >= 2:
			c.call(by, more)
		elif n == 1:
			c.call(by)
		else:
			c.call()


func usable() -> void:
	add_to_group("usable")
	add_to_group("use")


func not_usable() -> void:
	remove_from_group("usable")
	remove_from_group("use")


func use(_by: Node = null) -> bool:
	return false


func hint() -> String:
	return verb.capitalize()


## Where one stands to use it.
func stand() -> Vector3:
	return global_transform * side


## The entry for wants(). It leads to whatever must be done first.
func want(deep := 0) -> Dictionary:
	if deep < 8:
		for b in before:
			if is_instance_valid(b) and not b.done:
				return b.want(deep + 1)
	return my_want()


func my_want() -> Dictionary:
	var w := {"what": what, "verb": verb, "at": self, "radius": 0.7 * reach, "hidden": how.get("hidden", true)}
	if is_in_group("usable") and near(Yard.me, reach * 0.95):
		w.press = use_button
	return w


func near(body, far_ := 1.6) -> bool:
	return is_instance_valid(body) and gap(body, stand() + Vector3(0, 0.5, 0)) < far_


## Metres from a point to a body, as if the body were an upright stick.
static func gap(body: Node3D, p: Vector3) -> float:
	var q := body.global_position
	var high: float = Yard.tall if body == Yard.me else tall_of(body)
	return Vector3(p.x - q.x, p.y - clampf(p.y, q.y + 0.15, q.y + maxf(0.2, high - 0.15)), p.z - q.z).length()


static func tall_of(body: Node) -> float:
	var t = body.get("tall")
	return t if t is float else 1.7


## "1 coin", "3 coins", "10 ammo"
static func many(n: int, name_: String) -> String:
	return "%d %s" % [n, name_ if n == 1 or name_.ends_with("s") or name_ in ["ammo", "wood", "food", "gold", "money", "fuel"] else name_ + "s"]


## Something here hurts a body.
static func strike(body: Node, share: float, from, why: String, push := 5.0) -> bool:
	if body.has_method("take_hit"):
		return body.take_hit(share, from, why, push) != false
	if body == Yard.me:
		Yard.hurt(share, why)
		if "velocity" in body and push > 0:
			var at: Vector3 = from.global_position if from is Node3D else from
			var a: Vector3 = body.global_position - at
			body.velocity = Vector3(a.x, 0, a.z).normalized() * push + Vector3(0, push * 0.6, 0)
		return true
	return false


static func shove(body: Node, v: Vector3) -> void:
	if body.has_method("launch"):
		body.launch(v)
	elif "velocity" in body:
		body.velocity = v


static func put(body: Node3D, at: Vector3, yaw := INF) -> void:
	if body.has_method("put"):
		body.put(at, yaw)
	else:
		body.global_position = at
		if "velocity" in body:
			body.velocity = Vector3.ZERO
		if yaw != INF:
			body.global_rotation.y = yaw
	if body is CharacterBody3D:  # it forgets the floor it stood on: a turning one would fling it from here
		var floors: int = body.platform_floor_layers
		body.platform_floor_layers = 0
		body.move_and_slide()
		body.platform_floor_layers = floors


static func hold(body: Node, on: bool) -> void:
	if body.has_method("stop"):
		body.stop(on)
	else:
		body.set_physics_process(not on)
		if "velocity" in body:
			body.velocity = Vector3.ZERO


# ---- the screen, if the game has one -----------------------------------------------------------------------------------
func hud() -> Node:
	return get_tree().get_first_node_in_group("hud")


func say(text: String, icon := "") -> void:
	var h := hud()
	if h and not how.get("quiet", false):
		h.say(text, icon)


# ---- building ------------------------------------------------------------------------------------------------------
## Good ones for each style, before the library is asked for anything that fits.
const BEST := {  # what looks right among the many the library has; each life takes one of them
	"barrel": {"toon": ["dungeon_remastered/barrel_large", "dungeon_remastered/keg"], "painted": ["fantasy_props_megakit/barrel", "barrel/stylized_barrel_5ccc3558"],
		"real": ["containers_storage/wine_barrel_01"], "retro": ["fantasy_props_megakit/barrel"]},
	"treasure chest": {"toon": ["dungeon_remastered/chest"], "painted": ["fantasy_props_megakit/chest_wood"], "real": ["containers_storage/treasure_chest"], "retro": ["cubeworldkit/wood_chest"]},
	"stove": {"toon": ["restaurant_bits/stove_single", "stove/stylized_kitchen_stove_ce926d55"], "painted": ["stove/gas_stove_9a4b89d7"],
		"real": ["electronics_appliances/electric_stove", "kitchen_fixtures/stove027"], "retro": ["stove/gas_stove_9a4b89d7"]},
	"table": {"toon": ["restaurant_bits/kitchentable_a"], "painted": ["fantasy_props_megakit/workbench", "table/table_132b635a"], "real": ["furniture/wooden_table_02", "table/wooden_table_31ab9f9a"],
		"retro": ["table/table_132b635a"]},
	"villager": {"toon": ["ultimatemodularcharacters/farmer", "ultimate_animated_characters/casual2_female", "ultimate_animated_characters/casual2_male", "ultimate_animated_characters/casual3_female"],
		"painted": ["people/villager_man", "people/villager_woman", "people/villager_man_2", "people/villager_woman_2"], "real": ["people/villager_man_3", "people/villager_woman_3"],
		"retro": ["cubeworldkit/cube_guy_character", "cubeworldkit/cube_woman_character"]},
	"wizard": {"toon": ["adventurers_1.0/mage", "ultimate_animated_characters/wizard"], "painted": ["rpg_characters/wizard"], "real": ["rpg_characters/wizard"], "retro": ["rpg_characters/wizard"]},
	"rock": {"painted": ["ultimate_stylized_nature/rock_2", "ultimate_stylized_nature/rock_3"], "real": ["nature/boulder_01"], "retro": ["cubeworldkit/rock"]},
}


## A piece of the library, else null. words: "treasure chest", an entry, a Node3D or a list of tries. most: its longest side at most this long.
static func model(words, tall := 0.0, most := 0.0) -> Node3D:
	if words is Node3D:
		return words
	if words is Array:
		for w in words:
			var got := model(w, tall, most)
			if got:
				return got
		return null
	if words is Dictionary:
		if words and most > 0.0 and words.get("size") is Array:
			var z: Array = words.size
			var m: float = maxf(z[0], maxf(z[1], z[2])) / maxf(0.001, z[1])
			tall = minf(tall if tall > 0.0 else 1e9, most / m)
		return Lib.make(words, tall) if words else null
	if not words is String or words == "" or not Lib.has_method("pick") or not is_instance_valid(keeper):
		return null
	var e: Dictionary = keeper.known(words)
	return model(e, tall, most) if e else null


## How a pickup or a tool looks: "model" of the settings, else the library's, else what `own` builds.
func looks(words, tall: float, own := Callable()) -> Node3D:
	var n: Node3D
	if how.has("model") and how.model:
		n = model(how.model, how.get("tall", tall))
	if n == null and words:
		n = model(words, how.get("tall", tall))
	if n == null and own.is_valid():
		n = own.call()
	if n == null:
		n = Node3D.new()
	if n.get_parent() == null:
		add_child(n)
	return n


## A solid piece. moves: one that carries and pushes (AnimatableBody3D).
static func solid(parent: Node, shapes: Array, moves := false, layer := 1) -> PhysicsBody3D:
	var b: PhysicsBody3D
	if moves:
		b = AnimatableBody3D.new()
		b.sync_to_physics = false
	else:
		b = StaticBody3D.new()
	b.collision_layer = layer
	b.collision_mask = 0
	for q in shapes:  # [middle, size] a box, [middle, radius, height] a round one, [Transform3D, size]
		var c := CollisionShape3D.new()
		if q.size() == 3:
			c.shape = CylinderShape3D.new()
			c.shape.radius = q[1]
			c.shape.height = q[2]
		else:
			c.shape = BoxShape3D.new()
			c.shape.size = q[1]
		if q[0] is Transform3D:
			c.transform = q[0]
		else:
			c.position = q[0]
		b.add_child(c)
	parent.add_child(b)
	return b


## A movement that decides something: runs in physics time.
func move() -> Tween:
	return create_tween().set_process_mode(Tween.TWEEN_PROCESS_PHYSICS)


static func label(parent: Node, text: String, at: Vector3, size := 0.3, c := Color.WHITE, facing := false) -> Label3D:
	if Make.blind:
		return null
	var l := Label3D.new()
	l.text = text
	l.font_size = 64
	l.pixel_size = size / 64.0
	l.outline_size = 14
	l.modulate = c
	l.outline_modulate = Color(0.1, 0.07, 0.05, 0.95)
	l.position = at
	l.double_sided = false
	l.rotation.y = PI  # things face -z
	if facing:
		l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	if Lib.has_method("font"):
		l.font = Lib.font("lilitaone")
	parent.add_child(l)
	return l


static func power(node: Node, much: float) -> void:  # how bright its glowing parts are
	if node is GeometryInstance3D and not Make.blind:
		node.set_instance_shader_parameter("power", much)
