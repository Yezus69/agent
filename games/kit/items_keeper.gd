extends Node
## One per life, made by the first thing: the clock all moving things go by, the player's bag, and who is near what.
## Things far from everybody sleep, so hundreds of them cost next to nothing; what moves by the clock is where it should be when it wakes.

const Make := preload("res://kit/items_make.gd")
const EVERY := 8  # each thing is looked at once in so many steps

var t := 0.0
var bag := {}  # what the player has: {"coin": 12, "red key": 1}
var shown := []  # names in the order they were first got
var given := {}  # name -> how many were ever got
var lists := []  # [thing, metres]
var from := {}  # name of a thing -> the things that are it or hold it, for want()
var folk := []  # the player and others who take, press and trigger (group "takers")
var last: Node3D  # the checkpoint touched last
var home := Vector3.INF  # where to come back to
var home_yaw := 0.0
var thrown := {}  # body -> [velocity, seconds left, seconds so far]: on its way from a spring or a cannon
var r := RandomNumberGenerator.new()  # its seed chooses the models; it is never rolled
var words := {}
var at := 0
var slow := 0
signal bag_changed(name_, n)


func _init() -> void:
	name = "Keeper"
	r.seed = 5
	add_to_group("items_keeper")
	Make.kept = {}
	Make.stuffs = {}


func add(thing: Node3D, far: float) -> void:
	lists.append([thing, far])


## One and the same model for the same words all through a life, whatever else was asked for before.
func known(w: String) -> Dictionary:
	if not words.has(w):
		var q := RandomNumberGenerator.new()
		q.seed = hash([r.seed, w])
		var best: Array = load("res://kit/items_base.gd").BEST.get(w, {}).get(Make.style, [])
		var some: Array = Lib.find(best[q.randi() % best.size()]) if best else []
		var e: Dictionary = some[0] if some else Lib.pick(w, q, Make.style)
		if not e and Make.style != "":
			e = Lib.pick(w, q)
		words[w] = e
	return words[w]


## A thing that goes by the clock takes its place in one leap when it is made and when it wakes, as if it had been there
## all along: a body that covers the way within one step would fling whoever stands on it.
func settle(thing: Node3D) -> void:
	var l := thing.find_children("*", "AnimatableBody3D", true, false)
	for b in l:
		PhysicsServer3D.body_set_mode(b.get_rid(), PhysicsServer3D.BODY_MODE_STATIC)
	thing._physics_process(0.0)
	for b in l:
		b.force_update_transform()
		PhysicsServer3D.body_set_mode(b.get_rid(), PhysicsServer3D.BODY_MODE_KINEMATIC)


func holds(name_: String, thing: Node) -> void:
	from.get_or_add(name_, []).append(thing)


func give(name_: String, n := 1) -> void:
	bag[name_] = bag.get(name_, 0) + n
	if n > 0:
		given[name_] = given.get(name_, 0) + n
	if name_ not in shown:
		shown.append(name_)
	bag_changed.emit(name_, bag[name_])


## Throws a body so that it comes down where it should, whatever its own drag and stick do on the way.
func throw_to(body: Node3D, v: Vector3, to: Vector3) -> void:
	load("res://kit/items_base.gd").shove(body, v)
	var flat := Vector2(v.x, v.z).length()
	if flat > 0.2:
		thrown[body] = [v, Vector2(to.x - body.global_position.x, to.z - body.global_position.z).length() / flat, 0.0]


func _physics_process(d: float) -> void:
	t += d
	for b in thrown.keys():
		var f: Array = thrown[b] if is_instance_valid(b) else [Vector3.ZERO, 0.0, 0.0]
		f[1] -= d
		f[2] += d
		if f[1] <= 0.0 or f[2] > 0.1 and (b.has_method("is_on_floor") and b.is_on_floor() or b.get("mode") is String and b.mode != "air"):
			thrown.erase(b)
			continue
		b.velocity.x = f[0].x
		b.velocity.z = f[0].z
	slow -= 1
	if slow <= 0:
		slow = 30
		folk = get_tree().get_nodes_in_group("takers")
		if is_instance_valid(Yard.me) and Yard.me not in folk:
			folk.push_front(Yard.me)
	var n := lists.size()
	if n == 0 or folk.is_empty():
		return
	for i in ceili(float(n) / EVERY):
		at += 1
		if at >= lists.size():
			at = 0
			if lists.is_empty():
				return
		var e: Array = lists[at]
		if not is_instance_valid(e[0]):
			lists.remove_at(at)
			continue
		var on: bool = e[0].busy
		if not on:
			var p: Vector3 = e[0].global_position
			for b in folk:
				if is_instance_valid(b) and b.global_position.distance_squared_to(p) < e[1] * e[1]:
					on = true
					break
		if on != e[0].is_physics_processing():
			e[0].set_physics_process(on)
			if on and e[0].clocked:
				settle(e[0])
			if not Make.blind:
				e[0].set_process(on)
