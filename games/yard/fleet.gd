extends RefCounted
## One game among a thousand in lock step (reflex/yard). Every life is a copy of a sleeping process: of the whole game before a life
## begins, or of a moment in the middle of one. So a brain can practise again from just before the moment it failed.

const NAMES := ["a", "b", "x", "y", "l", "r", "zl", "zr", "start", "select", "up", "down", "left", "right"]

var yard: Node
var fleet: Object
var file: Dictionary
var next := PackedFloat32Array()  # the pad that comes into force when `late` ticks have gone by
var late := 0
var slot := 0
var goal := {}  # what is wanted now
var drawn := true


func _init(y: Node) -> void:
	yard = y
	fleet = Engine.get_singleton("YardFleet")
	file = fleet.open(y.args.fleet)
	yard.host.open(y.args.fleet.trim_prefix("/dev/shm"), file.bytes)
	drawn = yard.host.has_method("draw")
	if file.get("names", false):
		yard.sight = preload("res://yard/sight.gd").new(yard, fleet)


func tick() -> void:
	if yard.life == 0:
		_sleep_first()
		return
	yard.tick += 1
	if yard.tick == late and next:
		yard.go(next)
	if yard.tick < yard.EVERY:
		return
	yard.tick = 0
	yard.measure()
	goal = yard.sight.wish(yard.wanted) if yard.sight else yard.wanted
	var o: PackedInt32Array
	while true:
		fleet.tell(_truth())
		_say()
		if drawn:
			var asked: bool = yard.sight != null and yard.sight.seek(goal)
			yard.host.draw(file.frames + slot * file.width * file.height * 3, file.width, file.height)
			if asked:
				yard.sight.found()
		o = fleet.turn()
		if o[0] == 0:
			break
		slot = fleet.sleep(o[1])[0]  # from here on this is a copy, in another slot, at the same moment
	yard.now = {"gain": 0.0, "treat": 0.0, "hurt": 0.0, "died": 0}
	yard.step_done = 0
	next = PackedFloat32Array([o[1] / 127.0, o[2] / 127.0, o[3] / 127.0, o[4] / 127.0])
	for i in NAMES.size():
		next.append(float(o[5] >> i & 1))
	late = o[6]
	drawn = o[7] == 1 and yard.host.has_method("draw")
	if late == 0:
		yard.go(next)


## The game's own process: it has read all there is to read, then sleeps for good. Its copies each begin a life.
func _sleep_first() -> void:
	var name_: String = yard.games[0]
	for s in int(yard.args.get("warm", "1")):
		yard.new_life(name_, 1000 + s)
	var f := FileAccess.open(yard.args.card, FileAccess.WRITE)
	f.store_string(JSON.stringify(yard.card))
	f.close()
	if yard.host.has_method("prepare"):
		yard.host.prepare()
	var o: PackedInt32Array = fleet.sleep(int(yard.args.place))
	slot = o[0]
	yard.hard = o[2] / 1000.0
	next = PackedFloat32Array()
	late = 0
	yard.new_life(name_, o[1])


## What is wanted, and by which button; what somebody who knows would call out now, and what about it as a whole; the name of the thing it is about
func _say() -> void:
	var verb: String = goal.get("verb", "")
	var what: String = goal.get("what", "")
	var name_ := ""
	if yard.sight and goal:
		what = yard.sight.plain(what).trim_prefix(verb + " ")
		name_ = yard.sight.name_of(goal)
		fleet.score(PackedFloat32Array(yard.game.score) if yard.games[0] == "playroom" else yard.sight.score)
	fleet.say("%s|%s|%s|%s|%s|%s" % [verb, what, goal.get("press", ""), yard.game.counsel(), yard.game.lore(), name_])


## What a teacher may know: for the critic and the lessons, never for the player.
func _truth() -> PackedFloat32Array:
	var o := PackedFloat32Array([yard.step, yard.ended, yard.progress, yard.health, yard.now.gain, yard.now.treat, yard.now.hurt, yard.now.died, yard.step_done, -1.0])
	o.resize(96)
	o[95] = yard.struck()
	var cam: Camera3D = yard.get_viewport().get_camera_3d()
	var me: Node3D = yard.me
	if cam == null or not is_instance_valid(me) or not me.is_inside_tree():
		return o
	var eye := cam.global_transform.affine_inverse()
	var here := me.global_position
	var v: Vector3 = yard._speed()
	var ahead := -me.global_basis.z
	if goal:
		o[9] = goal.left
		o[10] = hash(goal.verb + goal.what) & 0xFFFFFF
		o[11] = float(goal.looking)
		o[12] = yard.PAD.find(goal.press)
		_put(o, 13, eye.basis * (goal.goal - here))
		_put(o, 16, eye.basis * (goal.next - here))
		_put(o, 19, eye * goal.next)
		o[34] = {"walk": 0, "jump": 1, "climb": 2, "ride": 3, "swim": 4, "drop": 5, "door": 6}.get(goal.how, 0)
	_put(o, 22, eye.basis * v)
	_put(o, 25, eye.basis * ahead)
	_put(o, 28, eye * here)
	o[31] = float(me.is_on_floor()) if me.has_method("is_on_floor") else 1.0
	o[32] = yard.tall
	o[33] = yard.top
	o[35] = cam.fov
	o[92] = yard.deaths
	o[93] = yard.steps_done
	o[94] = yard.life
	var facts: PackedFloat32Array = yard.game.facts()
	if facts:
		for i in facts.size():
			o[36 + i] = facts[i]
		return o
	var near := []
	for t in yard.things:
		if t.hurts or t.good or t.use:
			near.append([here.distance_squared_to(t.node.global_position), t])
	near.sort_custom(func(a, b): return a[0] < b[0])
	var i := 36
	for hurts in [true, false]:
		var many := 0
		for n in near:
			if n[1].hurts == hurts and many < 4:
				var p: Vector3 = n[1].node.global_position
				_put(o, i, eye.basis * (p - here))
				_put(o, i + 3, eye.basis * (p - n[1].was) * 10.0)
				o[i + 6] = 1.0 + float(n[1].visible)
				i += 7
				many += 1
		i = 64
	for t in yard.things:
		t.was = t.node.global_position
	return o


func _put(o: PackedFloat32Array, i: int, v: Vector3) -> void:
	o[i] = v.x
	o[i + 1] = v.y
	o[i + 2] = -v.z
