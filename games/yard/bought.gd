extends RefCounted
## One of our games as if it came out of a shop (reflex/ours.py): it is switched on, takes a pad and shows a picture. The place is the same in every life
## (--world), and the number of a life moves the small chances in it. Every life is a copy of the game asleep at its first moment.
## It plays in lock step, ten pads a second, or by the clock (--clock), thirty pictures a second, whatever the player does.

const NAMES := preload("res://yard/fleet.gd").NAMES

var yard: Node
var fleet: Object
var file: Dictionary
var next := PackedFloat32Array()  # the pad that comes into force when `late` ticks have gone by
var late := 0
var slot := -1  # nobody's yet: this is the game that sleeps
var drawn := true
var low := INF  # the deepest place there is
var clock := false
var shown := 0


func _init(y: Node) -> void:
	yard = y
	clock = y.args.has("clock")
	fleet = Engine.get_singleton("YardFleet")
	file = fleet.open(y.args.fleet)
	yard.host.open(y.args.fleet.trim_prefix("/dev/shm"), file.bytes)


func tick() -> void:
	if yard.life == 0:
		yard.hard = float(yard.args.hard)
		yard.new_life(yard.games[0], int(yard.args.world))
		return
	yard.tick += 1
	if yard.tick == late and next:
		yard.press(next)
	if yard.tick < (2 if clock and slot >= 0 else yard.EVERY):
		return
	yard.tick = 0
	if slot < 0:
		_sleep()
	var me: Node3D = yard.me if is_instance_valid(yard.me) and yard.me.is_inside_tree() else null
	var at := me.global_position if me else Vector3.ZERO
	if at.y < low - 80.0:
		yard.over(false, "FELL OUT OF THE WORLD")
	fleet.tell(PackedFloat32Array([yard.step, yard.ended, yard.progress, yard.health, at.x, at.y, at.z, yard.deaths, yard.struck()]))
	if drawn:  # by the clock there are two places for every picture, or somebody would see one that is half finished
		yard.host.draw(file.frames + (slot + shown % 2 * file.n / 2) * file.width * file.height * 3, file.width, file.height)
	var o: PackedInt32Array = fleet.beat() if clock else fleet.turn()
	shown += int(clock)
	yard.step += 1
	next = PackedFloat32Array([o[1] / 127.0, o[2] / 127.0, o[3] / 127.0, o[4] / 127.0])
	for i in NAMES.size():
		next.append(float(o[5] >> i & 1))
	late = 2 * o[6]  # in thirtieths of a second
	drawn = o[7] == 1
	if late == 0:
		yard.press(next)


## Everything has settled: the game sleeps here for good. Its copies wake up, each with its own number.
func _sleep() -> void:
	var f := FileAccess.open(yard.args.card, FileAccess.WRITE)
	f.store_string(JSON.stringify(yard.card))
	f.close()
	low = yard.me.global_position.y
	for k in yard.spots:
		low = minf(low, yard.spots[k].pos.y)
	for t in yard.things:
		low = minf(low, t.node.global_position.y)
	if yard.host.has_method("prepare"):
		yard.host.prepare()
	var o: PackedInt32Array = fleet.sleep(int(yard.args.place))
	slot = o[0]
	seed(o[1])
	yard.r.seed = o[1] * 7919 + 13
	drawn = o[3] == 1
