extends RefCounted
## THINGS ONE USES: everything here is made by one call and then works by itself: it moves, sparkles, shows that it is locked, tells the
## screen (kit/hud.gd) what happened, stands in Yard.things under its plain name and knows for the teacher what has to be done first.
##
##   const Items := preload("res://kit/items.gd")
##   func build(r):
##       Items.start(r, "toon")                                         # first: the style of a life (toon painted real retro)
##       var gate := Items.gate(self, Vector3(0, 0, -20), {"shut": true, "gain": 0.2})
##       Items.lever(self, Vector3(8, 0, -6), {"opens": gate})
##       Items.chest(self, Vector3(3, 0, -9), {"holds": "red key", "gain": 0.1})
##       door = Items.door(self, Vector3(0, 0, -12), {"key": "red", "gain": 0.2, "then": func(by): music += 1})
##       goal = Items.goal(self, Vector3(0, 0, -30), {"then": func(): Yard.over(true)})
##   func wants() -> Array:                                             # door.want() leads to the chest first, then to the door
##       return [w for the first of [door, gate, goal] that is not done]:   return Items.wants([door, gate, goal])
##
## at: the middle of the underside, in the parent's space. The front is -z; {"turn": radians} turns it. Every call gives back the thing:
## a Node3D with signals happened(by) and changed(on), .done, .use(by), .open() .close() .switch(on), .want(). Settings all things
## understand ("name" "turn" "color" "gain" "treat" "then" "model" "tall" "quiet") are explained in items_base.gd.
##
## TO TAKE (by touching)   coin gem star heart key potion food ammo weapon   take(parent, "anything", at, {...})
##     {"n": 5} how many, {"heals": 0.3}, {"use": true} only with the button, {"spin": false}, {"high": 0.35}, {"lasts": 8} seconds
##     coins(parent, [points], {...}) a row; ring(parent, middle, radius, n) a circle; spill(parent, at, "coin", 5, way) they jump out
##     Keys go by their color or shape: {"color": "red"} is the "red key"; "star" "heart" "moon" "sun" "diamond" "cross" have that shape.
##     The bag: Items.count("coin")  Items.has("red key")  Items.give("gem", 2)  Items.pay({"coin": 5}) -> bool
## TO OPEN   door  gate  chest
##     door: "kind": swing double slide up sink; "look": wood metal tech house bars; "wide" "high" "trim" "frame": color or false
##         "key": "red"; "need": {"star": 5} (stands on the door); "shut": true waits for a lever or open(); "auto": true opens by itself
##         "closes": true can be closed again; "close_after": seconds.   door.open_now()  door.can_pass() (for Yard.road)
##     gate: a door of bars that goes up. chest: "holds": "red key" | [["coin", 10], "red key"], "key", "spill": true, "tall": 0.8
## TO SWITCH   lever  button (on a post)  plate (while stood on, or a crate on it)  step (a big floor button)
##     "opens": thing or [things]; "back": 8 seconds until it goes back by itself; "both_ways": true; plate: "stays": true, "wide", "weight": kilos
##     together([switches], func(): door.open(), {"order": true, "within": 10}) when all are on (in this order, within so many seconds)
## TO PUSH, BREAK, BLOW UP   crate {"size", "plate": the plate it is meant for, "look": wood metal}   barrel pot vase box {"holds", "hits"}
##     cracked (a wall only a bomb breaks: {"wide", "tall", "holds"}; "only": "" anything breaks it)   bomb {"fuse": 3, "radius", "power", "again": 5}
## TO CARRY   thing(parent, "battery", at, {"state": "raw", "looks": {"raw": "words for the library", "fried": "..."}, "heavy", "burns"})
##     thing.become("wet") changes name and look. place(parent, at, {"takes": "battery", "look": pedestal socket floor shelf}) is where it belongs.
##     station(parent, at, {"kind": "stove", "makes": [{"in": ["raw egg"], "out": "fried egg", "secs": 4, "burns": 6}, {"in": ["bread", "cheese"], "out": "sandwich"}]})
## THAT MOVE   platform {"track": [points from its place], "speed", "wait", "loop": "back"|"round", "shift": 0-1, "size", "look": stone wood metal cloud, "goes": clock lever stand}
##         "still": true rests at its first point until a lever or switch(true); a lever stops and starts every platform and wheel where it is
##     lift(parent, at, up, {...}) goes when one stands on it, or "goes": "lever"   seesaw {"long"}   wheel {"kind": seats disc drum, "radius", "speed"}
##     falling {"holds": 0.7, "again": 3.5}   vanish {"on", "off", "shift"}   belt {"size", "speed"} toward its -z
## THAT CARRY YOU OFF   spring {"up": 4, "to": point} works by landing on it or running into it   cannon {"to": point, "up"}   zip {"to": point}   ladder pole vine {"high"}
##     With "to" one comes down exactly there: until then the stick has no say.
##     portal {"to": portal | point | node, "color", "then"}   picture (a painting to jump into) {"to", "then", "wide", "high", "sill", "sky" "land"}
## THAT HURT   spikes {"size": Vector2, "on", "off", "warn", "shift", "always", "trap"}   saw {"track", "radius", "speed"}   jet {"long", "up"}
##     rocks {"every", "from", "size"}   laser {"wide", "heights": [0.4, 1.2], "sweep"}   bar {"kind": fire log, "long", "speed", "arms"}   crusher {"size", "up"}
##     "hurts": share of full health; a lever that "opens" one of them turns it off; "all": true also hurts group "foes".
## PLACES AND PEOPLE   sign {"text", "short": word on it, "points": left right}   person {"model", "says": [pages] | [[first time], [then]] | func, "title",
##     "asks": {"for": "apple", "n", "before": [..], "after": [..], "gives": "red key"}}   shop {"goods": [["potion", 5], ["map", 9, func(): ...]]}
##     flag (checkpoint; Items.back(body) puts it there)   fire {"kind": "camp fire" brazier torch, "lit", "free": false needs a burning thing}   goal
##
## FOR A BODY OF YOUR OWN   Items.nearest(body) the usable thing in front of it (group "usable"), then thing.use(body). Carried things (group "carry")
##     have pick(by) drop() throw(speed); they set body.holds. Hazards call body.take_hit(share, from, why, push), springs body.launch(velocity).
##     To set a body down elsewhere use Items.move(body, point, yaw): it also forgets a turning floor it stood on, which would fling it from there.
##     kit/hero.gd does all this. Rivals who may take and press things: add_to_group("takers"), and got(name, n) if they keep count.

const Base := preload("res://kit/items_base.gd")
const Make := preload("res://kit/items_make.gd")
const Open := preload("res://kit/items_open.gd")
const Take := preload("res://kit/items_take.gd")
const Carry := preload("res://kit/items_carry.gd")
const Move := preload("res://kit/items_move.gd")
const Harm := preload("res://kit/items_harm.gd")
const Folk := preload("res://kit/items_folk.gd")


## First in build(). style: "toon" "painted" "real" "retro". use: the button that uses things.
static func start(r: RandomNumberGenerator = null, style := "toon", use := "x") -> void:
	Make.style = style
	Base.use_button = use
	if is_instance_valid(Base.keeper) and Base.keeper.is_inside_tree():
		Base.keeper.queue_free()
	Base.keeper = load("res://kit/items_keeper.gd").new()
	if r:
		Base.keeper.r.seed = r.randi()
	Yard.game.add_child(Base.keeper)


# ---- the bag ---------------------------------------------------------------------------------------------------------------
static func count(name_: String) -> int:
	return Base.keeper.bag.get(name_, 0) if is_instance_valid(Base.keeper) else 0


static func has(name_: String) -> bool:
	return count(name_) > 0


static func give(name_: String, n := 1) -> void:
	Base.keeper.give(name_, n)


static func pay(what: Dictionary) -> bool:
	for k in what:
		if count(k) < what[k]:
			return false
	for k in what:
		give(k, -what[k])
	return true


## The clock all moving things go by, in seconds.
static func clock() -> float:
	return Base.keeper.t


## Sets a body down at another place, at rest.
static func move(body: Node3D, at: Vector3, yaw := INF) -> void:
	Base.put(body, at, yaw)


## Puts a body back at the checkpoint touched last. or_else: where, when there was none.
static func back(body: Node3D, or_else := Vector3.ZERO) -> void:
	var h: Vector3 = Base.keeper.home
	Base.put(body, or_else if h == Vector3.INF else h, Base.keeper.home_yaw)


# ---- for the teacher and for bodies ---------------------------------------------------------------------------------------------
## The entries for wants(): the first of these things that has not happened yet, with whatever must be done before it.
static func wants(things: Array) -> Array:
	for t in things:
		if is_instance_valid(t) and not t.done:
			var w: Dictionary = t.want()
			if w:
				return [w]
	return []


## The usable thing in front of a body, or null.
static func nearest(by: Node3D, far := 1.9) -> Node3D:
	var best: Node3D
	var least := 1e9
	var f := -by.global_basis.z
	for g in ["usable", "carry"]:
		for t in by.get_tree().get_nodes_in_group(g):
			if not t is Node3D or t.has_method("near") and t.get("by") != null or not t.is_visible_in_tree():
				continue
			var d: Vector3 = t.global_position - by.global_position
			var flat := Vector3(d.x, 0, d.z)
			var l := flat.length()
			if l > maxf(far, t.reach if "reach" in t else 0.0) or absf(d.y) > 1.6:
				continue
			var c := l - 0.6 * (flat.dot(f) / maxf(l, 0.01) if l > 0.4 else 1.0) - (0.2 if g == "carry" else 0.0)
			if l > 0.7 and flat.dot(f) < 0.1 * l:
				continue
			if c < least:
				least = c
				best = t
	return best


static func held(by: Node) -> Node3D:
	return Carry.held(by)


## When all of these switches are on: then. "order": true, only one after another as listed; "within": seconds from the first to the last.
static func together(switches: Array, then: Callable, set_ := {}) -> void:
	var s := {"first": 0.0, "next": 0, "done": false}
	for i in switches.size():
		var w = switches[i]
		w.changed.connect(func(on: bool):
			if s.done or not on:
				return
			var now: float = Base.keeper.t
			if set_.get("order", false):
				if i != s.next:  # wrong: all go back
					s.next = 0
					for x in switches:
						if x.on:
							x.switch(false)
					w.say("That was not the right order")
					return
				s.next += 1
			if s.first == 0.0 or now - s.first > set_.get("within", 1e9):
				s.first = now
			for x in switches:
				if not x.on:
					return
			if now - s.first <= set_.get("within", 1e9):
				s.done = true
				then.call())
	if set_.get("order", false):
		for i in range(1, switches.size()):
			switches[i].before.append(switches[i - 1])


# ---- to take -----------------------------------------------------------------------------------------------------------------------
static func take(parent: Node, name_: String, at: Vector3, how := {}) -> Node3D:
	return Take.Take.new().start(parent, at, name_, how, Vector3(0.6, 0.9, 0.6), {"good": true})


static func coin(parent: Node, at: Vector3, how := {}) -> Node3D:
	return take(parent, "coin", at, {"kind": "coin", "treat": true}.merged(how, true))


static func coins(parent: Node, points: Array, how := {}) -> Array:
	return points.map(func(p): return coin(parent, p, how))


static func ring(parent: Node, middle: Vector3, radius: float, n: int, how := {}) -> Array:
	return coins(parent, range(n).map(func(i): return middle + Vector3(cos(TAU * i / n), 0, sin(TAU * i / n)) * radius), how)


static func gem(parent: Node, at: Vector3, how := {}) -> Node3D:
	return take(parent, _colored("gem", how), at, {"kind": "gem"}.merged(how, true))


static func star(parent: Node, at: Vector3, how := {}) -> Node3D:
	return take(parent, "star", at, {"kind": "star", "high": 0.5, "reach": 0.95}.merged(how, true))


static func heart(parent: Node, at: Vector3, how := {}) -> Node3D:
	return take(parent, "heart", at, {"kind": "heart"}.merged(how, true))


static func key(parent: Node, at: Vector3, how := {}) -> Node3D:
	return take(parent, _colored("key", how), at, {"kind": "key"}.merged(how, true))


static func potion(parent: Node, at: Vector3, how := {}) -> Node3D:
	return take(parent, _colored("potion", how), at, {"kind": "potion"}.merged(how, true))


static func food(parent: Node, at: Vector3, how := {}) -> Node3D:
	return take(parent, how.get("name", "apple"), at, {"kind": "food"}.merged(how, true))


static func ammo(parent: Node, at: Vector3, how := {}) -> Node3D:
	return take(parent, how.get("name", "ammo"), at, {"kind": "ammo", "n": 10}.merged(how, true))


static func weapon(parent: Node, at: Vector3, how := {}) -> Node3D:
	return take(parent, how.get("name", "sword"), at, {"kind": "weapon", "model": how.get("name", "sword"), "tall": 0.9, "shine": true}.merged(how, true))


## Some of them jump out at this place and lie around it. way: where to (none: all round).
static func spill(parent: Node, at: Vector3, name_: String, n := 1, way := Vector3.ZERO) -> Array:
	var o := []
	for i in n:
		var kind := name_.get_slice(" ", name_.get_slice_count(" ") - 1)
		var t: Node3D = take(parent, name_, Vector3(at.x, at.y, at.z), {"kind": kind, "treat": kind == "coin"})
		var a := TAU * i / n + at.x * 3.1 + at.z * 1.7
		t.fly = Vector3(cos(a), 0, sin(a)) * (1.5 if n > 1 else 0.6) + way * 2.0 + Vector3(0, 5.0 + 0.5 * (i % 3), 0)
		t.flying = true
		t.busy = true
		t.wait = 0.45
		var under := PhysicsRayQueryParameters3D.create(t.global_position + Vector3(0, 0.3, 0) + way, t.global_position + way - Vector3(0, 4, 0), 1)
		var hit := t.get_world_3d().direct_space_state.intersect_ray(under)
		t.floor_ = t.position.y + (hit.position.y - t.global_position.y) if hit else t.position.y - 0.3
		o.append(t)
	return o


static func _colored(kind: String, how: Dictionary) -> String:
	if how.get("color") is String:
		return how.color + " " + kind
	return how.shape + " " + kind if how.has("shape") else kind


# ---- to open and to switch -------------------------------------------------------------------------------------------------------------
static func door(parent: Node, at: Vector3, how := {}) -> Node3D:
	var k: String = how.get("key", "")
	return Open.Door.new().start(parent, at, "%s door" % k.trim_suffix(" key") if k else "door", how, Vector3(how.get("wide", 1.4), how.get("high", 2.3), 0.4), {"use": true})


static func gate(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Open.Door.new().start(parent, at, "gate", {"kind": "up", "look": "bars", "wide": 2.4, "high": 2.8}.merged(how, true), Vector3(how.get("wide", 2.4), how.get("high", 2.8), 0.4), {"use": true})


static func chest(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Open.Chest.new().start(parent, at, "chest", how, Vector3(1.1, 0.9, 0.8), {"use": true, "good": true})


static func lever(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Open.Switch.new().start(parent, at, "lever", {"kind": "lever"}.merged(how, true), Vector3(0.6, 1.0, 0.6), {"use": true})


static func button(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Open.Switch.new().start(parent, at, "button", {"kind": "button"}.merged(how, true), Vector3(0.5, 1.1, 0.5), {"use": true})


static func plate(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Open.Switch.new().start(parent, at, "plate", {"kind": "plate"}.merged(how, true), Vector3(1.4, 0.2, 1.4), {"use": true})


static func step(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Open.Switch.new().start(parent, at, "floor button", {"kind": "step"}.merged(how, true), Vector3(1.4, 0.3, 1.4), {"use": true})


# ---- to push, break, carry ------------------------------------------------------------------------------------------------------------------
static func crate(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Carry.Crate.new().start(parent, at, "crate", how, Vector3.ONE * how.get("size", 1.0), {"use": true})


static func breaks(parent: Node, at: Vector3, kind: String, how := {}) -> Node3D:
	return Carry.Breakable.new().start(parent, at, kind if kind != "wall" else "cracked wall", {"kind": kind}.merged(how, true), Vector3(0.8, how.get("tall", 0.9), 0.8), {"use": true})


static func barrel(parent: Node, at: Vector3, how := {}) -> Node3D:
	return breaks(parent, at, "barrel", how)


static func pot(parent: Node, at: Vector3, how := {}) -> Node3D:
	return breaks(parent, at, "pot", how)


static func vase(parent: Node, at: Vector3, how := {}) -> Node3D:
	return breaks(parent, at, "vase", how)


static func box(parent: Node, at: Vector3, how := {}) -> Node3D:
	return breaks(parent, at, "crate", {"name": "wooden box"}.merged(how, true))


static func cracked(parent: Node, at: Vector3, how := {}) -> Node3D:
	return breaks(parent, at, "wall", how)


static func bomb(parent: Node, at: Vector3, how := {}) -> Node3D:
	return thing(parent, "bomb", at, {"tall": 0.6}.merged(how, true))


static func thing(parent: Node, name_: String, at: Vector3, how := {}) -> Node3D:
	var t: Node3D = Carry.Thing.new().start(parent, at, name_, how, Vector3(0.5, 0.6, 0.5), {"use": true})
	Base.keeper.holds(name_, t)
	if t.what != name_:
		Base.keeper.holds(t.what, t)
	return t


static func place(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Carry.Place.new().start(parent, at, "place for the " + how.get("takes", "battery"), how, Vector3(0.9, 1.1, 0.9), {"use": true})


static func station(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Carry.Station.new().start(parent, at, how.get("kind", "stove"), how, Vector3(1, 1, 1), {"use": true})


# ---- what moves --------------------------------------------------------------------------------------------------------------------------------
static func platform(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Platform.new().start(parent, at, "platform", how, how.get("size", Vector3(2.4, 0.35, 2.4)), {"use": true})


## A platform that goes `up` metres when one stands on it (or, with "goes": "lever" or "clock", by those).
static func lift(parent: Node, at: Vector3, up: float, how := {}) -> Node3D:
	return platform(parent, at, {"name": "lift", "track": [Vector3.ZERO, Vector3(0, up, 0)], "goes": "stand", "look": "metal"}.merged(how, true))


static func seesaw(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.SeeSaw.new().start(parent, at, "see-saw", how, Vector3(how.get("long", 6.0), 1, 1.6))


static func wheel(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Wheel.new().start(parent, at, "wheel", how, Vector3.ONE * 2.0 * how.get("radius", 3.0))


static func falling(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Falling.new().start(parent, at, "falling floor", how, how.get("size", Vector3(2, 0.35, 2)))


static func vanish(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Vanish.new().start(parent, at, "vanishing block", how, how.get("size", Vector3(2, 0.4, 2)))


static func belt(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Belt.new().start(parent, at, "moving belt", how, how.get("size", Vector3(2, 0.4, 6)))


static func spring(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Spring.new().start(parent, at, "spring", how, Vector3(1.1, 0.6, 1.1), {"use": true})


static func cannon(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Cannon.new().start(parent, at, "cannon", how, Vector3(1.4, 1.6, 1.4), {"use": true})


static func zip(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.ZipLine.new().start(parent, at, "zip line", how, Vector3(1, 2.4, 1), {"use": true})


static func ladder(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Ladder.new().start(parent, at, how.get("kind", "ladder"), how, Vector3(0.7, how.get("high", 3.0), 0.2), {"use": true})


static func pole(parent: Node, at: Vector3, how := {}) -> Node3D:
	return ladder(parent, at, {"kind": "pole"}.merged(how, true))


static func vine(parent: Node, at: Vector3, how := {}) -> Node3D:
	return ladder(parent, at, {"kind": "vine"}.merged(how, true))


static func portal(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Portal.new().start(parent, at, "portal", how, Vector3(1.8, 2.6, 0.5), {"use": true, "good": true})


static func picture(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Move.Portal.new().start(parent, at, "picture", {"kind": "picture"}.merged(how, true), Vector3(2.2, 2.4, 0.4), {"use": true, "good": true})


# ---- what hurts --------------------------------------------------------------------------------------------------------------------------------------
static func spikes(parent: Node, at: Vector3, how := {}) -> Node3D:
	var s: Vector2 = how.get("size", Vector2(2, 2))
	return Harm.Spikes.new().start(parent, at, "spikes", how, Vector3(s.x, 0.6, s.y), {"hurts": true})


static func saw(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Harm.Saw.new().start(parent, at, "saw", how, Vector3.ONE * 2.0 * how.get("radius", 0.7), {"hurts": true})


static func jet(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Harm.Jet.new().start(parent, at, "fire jet", how, Vector3(0.6, 0.6, how.get("long", 3.0)), {"hurts": true})


static func rocks(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Harm.Rocks.new().start(parent, at, "falling rock", how, Vector3.ONE * how.get("size", 1.1), {"hurts": true})


static func laser(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Harm.Laser.new().start(parent, at, "laser", how, Vector3(how.get("wide", 3.0), 1.2, 0.3), {"hurts": true})


static func bar(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Harm.Bar.new().start(parent, at, "fire bar" if how.get("kind", "fire") == "fire" else "sweeping beam", how, Vector3(1, 1, 2.0 * how.get("long", 3.0)), {"hurts": true})


static func crusher(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Harm.Crusher.new().start(parent, at, "crusher", how, how.get("size", Vector3(2, 1.6, 2)), {"hurts": true})


# ---- places and people --------------------------------------------------------------------------------------------------------------------------------
static func sign(parent: Node, at: Vector3, text: String, how := {}) -> Node3D:
	return Folk.Sign.new().start(parent, at, "sign", {"text": text}.merged(how, true), Vector3(1, 1.3, 0.3), {"use": true})


static func person(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Folk.Person.new().start(parent, at, "villager", how, Vector3(0.7, how.get("tall", 1.7), 0.7), {"use": true, "good": true})


static func shop(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Folk.Shop.new().start(parent, at, "shopkeeper", how, Vector3(0.7, how.get("tall", 1.7), 0.7), {"use": true, "good": true})


static func flag(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Folk.Flag.new().start(parent, at, "checkpoint", how, Vector3(1, 2.6, 0.4), {"good": true})


static func fire(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Folk.Fire.new().start(parent, at, how.get("kind", "camp fire"), how, Vector3(1.1, 1.0, 1.1), {"use": true, "good": true})


static func goal(parent: Node, at: Vector3, how := {}) -> Node3D:
	return Folk.Goal.new().start(parent, at, "goal", how, Vector3(3.4, 3.4, 0.5), {"good": true})
