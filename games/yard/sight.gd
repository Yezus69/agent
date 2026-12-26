extends RefCounted
## What things are called, and where in the picture they are seen: from it a body learns what words mean (reflex/school.py).
## Whatever a game speaks of has a name, and so has everything out of the library. Nothing of it reaches the player.
## And now and then the game's own wish has to wait, and one of these things is wanted for a while: the same place asks for
## different things, and only the word says which.

const OFTEN := 4  # where they are is told at every fourth decision
const PARTS := ["floor", "roof", "ceiling", "wall", "ground", "terrain", "road", "street", "tile", "water", "river", "path", "field", "beam", "line", "pieces", "end", "top", "frame", "corner"]  # nobody would call these a thing
const BOUND := ["duel", "trick", "playroom"]  # games without errands: a fight has no time for them, and in the playroom there is nothing else

static var said := {}  # id -> what people who saw its picture call it: short, with its looks, by another word

var yard: Node
var fleet: Object
var numbers := {}  # name -> its number in this life
var clean := {}  # words of a game -> the same as one would say them
var looks := {}  # kind -> whether its things go by their looks as well in this life
var chance := RandomNumberGenerator.new()
var counted := 0  # things of the library
var known := []  # what one could be sent to: node, names, box, upright
var bad := {}  # nodes of what hurts
var errand := {}  # name, around: what he could come to, of: which of them are called so, near: at which he stood when it was said, waits: he has come to none yet, until
var rest := 0  # no errand before this step
var score := PackedFloat32Array([0, 0, 0, 0, 0])  # errands on which he came to some thing, how often the first one was the right one, how often that would be so by chance; errands begun, errands done
var cuts := [["^take \\(-?\\d.*\\)$", "take the chest"], ["\\?.*$", ""], ["\\([^()]*\\d[^()]*\\)", " "], ["(?<![^\\W\\d_])[^\\W\\d_]{0,2}-?\\d+([.,]\\d+)*(?![^\\W\\d_])|#?-?\\d+", " "], ["[_\\s]+", " "], [" (?=[:,])", ""], ["^[ /:,-]+|[ /:,-]+$", ""]]


func _init(y: Node, f: Object) -> void:
	yard = y
	fleet = f
	cuts = cuts.map(func(c): return [RegEx.create_from_string(c[0]), c[1]])
	if said.is_empty():
		said = JSON.parse_string(FileAccess.get_file_as_string("res://play/playroom/names.json"))


func new_life(number_: int) -> void:
	fleet.forget()
	numbers = {}
	looks = {}
	counted = 0
	known = []
	bad = {}
	errand = {}
	score.fill(0.0)
	chance.seed = number_ * 7919 + 77
	rest = chance.randi_range(20, 200) if not yard.games[0] in BOUND else 1 << 30


## Without the numbers of things and places, which would be new words for ever that mean nothing, and without what somebody who looks for it is told besides
func plain(what: String) -> String:
	if not clean.has(what):
		var s := what
		for c in cuts:
			s = c[0].sub(s, c[1], true)
		clean[what] = s.to_lower()
	return clean[what]


func number(what: String) -> int:
	var s := plain(what)
	if not numbers.has(s):
		numbers[s] = fleet.name(s) if s else 0
	return numbers[s]


## Something the game speaks of. The lowest part of its box is left out, or the ground would belong to it.
func thing(node: Node3D, kind: String, size: Vector3, hurts: bool) -> void:
	var n := number(kind)
	if n:
		var low := minf(0.06, 0.25 * size.y)
		var box := AABB(Vector3(-0.5 * size.x, low, -0.5 * size.z), Vector3(size.x, size.y - low, size.z))
		fleet.thing(node, n, box, true)
		if hurts:
			bad[node] = true
		else:
			known.append({"node": node, "names": [plain(kind)], "box": box, "upright": true})


## Kinds that no school ever names: for the examination
static func kept(kind: String) -> bool:
	return hash(kind.trim_prefix("still ")) % 10 == 0


## Things of the library that have come since the last look
func _count() -> void:
	var many: int = yard.get_tree().get_node_count_in_group("lib")
	if many == counted:
		return
	counted = many
	for n: Node3D in yard.get_tree().get_nodes_in_group("lib"):
		if n.has_meta("named") or not n.has_meta("box"):
			continue
		n.set_meta("named", true)
		var e: Dictionary = n.get_meta("entry")
		var kind: String = e.kind.trim_prefix("still ")
		if kept(kind) != yard.args.has("held") or not said.has(e.id) and Array(kind.split(" ")).any(func(w): return w in PARTS):
			continue
		var names: Array = said.get(e.id, [kind])
		if not looks.has(kind):
			looks[kind] = chance.randf() < 0.5
		names = (names.slice(0, 2) if looks[kind] else names.slice(0, 1)).filter(func(s): return number(s) > 0)
		var k: float = n.get_meta("k")
		var box: AABB = n.get_meta("box")
		var low := minf(0.06 / k, 0.25 * box.size.y)
		box = AABB((box.position + Vector3(0, low, 0)) * k, (box.size - Vector3(0, low, 0)) * k)
		for s: String in names:
			fleet.thing(n, number(s), box, false)
		if names:
			known.append({"node": n, "names": names.map(plain), "box": box, "upright": false})


## What that is called which is wanted, "" if it is no thing
func name_of(goal: Dictionary) -> String:
	if errand:
		return errand.name
	if not goal or goal.at is Object and goal.at == yard.me:
		return ""
	if goal.at is Object:
		for t in yard.things:
			if t.node == goal.at:
				return plain(t.kind)
	return plain(goal.what).trim_prefix(goal.verb + " ")


## Before a picture: whether it is to show where things are
func seek(goal: Dictionary) -> bool:
	if (yard.step + yard.number) % OFTEN:
		return false
	_count()
	fleet.seek(numbers.get(name_of(goal), 0))
	return true


func found() -> void:
	fleet.found(hash([yard.number, yard.step]))


# ---- errands
func _place(o: Dictionary) -> AABB:
	return AABB(o.node.global_position + o.box.position, o.box.size) if o.upright else o.node.global_transform * o.box


## How far he is from a thing: over the ground, and up or down; INF if it is not there now
func _gap(o: Dictionary) -> Vector2:
	if not is_instance_valid(o.node) or not o.node.is_inside_tree() or not o.node.is_visible_in_tree():
		return Vector2(INF, INF)
	var b := _place(o)
	var p: Vector3 = yard.me.global_position
	var side := Vector2(maxf(0.0, maxf(b.position.x - p.x, p.x - b.end.x)), maxf(0.0, maxf(b.position.z - p.z, p.z - b.end.z)))
	return Vector2(side.length(), maxf(0.0, maxf(b.position.y - p.y - yard.tall, p.y - b.end.y)))


## Whether it is part of something that hurts
func _bad(node: Node) -> bool:
	while node and not bad.has(node):
		node = node.get_parent()
	return node != null


func _at(gap: Vector2) -> bool:
	return gap.x < 0.9 and gap.y < 0.6


## Something in sight that is not what the game wants; and something else has to be there
func _begin(own: String) -> void:
	var cam: Camera3D = yard.get_viewport().get_camera_3d()
	var around := []
	for o in known:
		o.gap = _gap(o)
		if o.gap.x < 25.0 and o.gap.y < 1.0 and not yard.me.is_ancestor_of(o.node):
			around.append(o)
	var some := around.filter(func(o): return o.gap.x > 3.0)
	for i in mini(some.size(), 8):
		var o: Dictionary = some.pop_at(chance.randi() % some.size())
		var name_: String = o.names[chance.randi() % o.names.size()]
		var of := around.filter(func(q): return name_ in q.names)
		if name_ == own or _bad(o.node) or of.size() == around.size() or of.any(func(q): return q.gap.x <= 3.0) or not cam or not yard.sees(cam, _place(o).get_center(), o.node):
			continue
		around.sort_custom(func(a, b): return a.gap.x < b.gap.x)
		of = around.filter(func(q): return q in of).slice(0, 8)
		around = around.filter(func(q): return not q in of).slice(0, 16) + of
		var near := {}
		for k in around.size():
			if _at(around[k].gap):
				near[k] = true
		errand = {"name": name_, "around": around, "of": of, "near": near, "waits": true, "until": yard.step + 50 + int(6.0 * o.gap.x)}
		score[3] += 1.0
		return


## What is wanted now. own: what the game wants
func wish(own: Dictionary) -> Dictionary:
	if not errand:
		if yard.step < rest or not own or yard.ended:
			return own
		_begin(name_of(own))
		if not errand:
			rest = yard.step + 20
			return own
	var met := 0
	var right := false
	for k in errand.around.size():
		var o: Dictionary = errand.around[k]
		o.gap = _gap(o)
		if not _at(o.gap):
			errand.near.erase(k)  # what he stood at when it was said counts only after he has left it
		elif not errand.near.has(k):
			met += 1
			right = right or errand.name in o.names
	if met and errand.waits:
		errand.waits = false
		score[0] += 1.0
		score[1] += float(right)
		score[2] += float(errand.of.size()) / errand.around.size()
	var to: Dictionary = errand.of.reduce(func(a, b): return a if a.gap.x + a.gap.y <= b.gap.x + b.gap.y else b)
	yard.step_done = 0
	if _at(to.gap):
		yard.step_done = 1
		score[4] += 1.0
	if yard.step_done or yard.step >= errand.until or to.gap.x == INF or not own:
		errand = {}
		rest = yard.step + chance.randi_range(60, 260)
		return own
	var b := _place(to)
	yard.errand = {"what": errand.name, "at": Vector3(b.get_center().x, b.position.y, b.get_center().z), "radius": 0.5 * minf(b.size.x, b.size.z) + 0.6}
	var w: Dictionary = yard.want()
	yard.errand = {}
	return w
