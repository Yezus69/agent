extends RigidBody3D
## A loose thing with weight: it can be pushed, carried, thrown, struck, and some of it breaks. Also what the crowd throws.

const Marks := preload("res://kit/marks.gd")
const KINDS := {  # model, height, kilos, shape, how many blows it takes (0: never breaks), heavy
	"barrel": ["fantasy_props_megakit/barrel", 0.9, 22.0, "drum", 2, true],
	"crate": ["fantasy_props_megakit/crate_wooden", 0.8, 20.0, "box", 2, true],
	"stool": ["fantasy_props_megakit/stool", 0.55, 6.0, "drum", 1, false],
	"bucket": ["fantasy_props_megakit/bucket_wooden_1", 0.32, 4.0, "drum", 0, false],
	"bottle": ["fantasy_props_megakit/bottle_1", 0.4, 1.5, "drum", 1, false],
	"vase": ["fantasy_props_megakit/vase_4", 0.5, 5.0, "drum", 1, false],
	"pot": ["fantasy_props_megakit/pot_1", 0.24, 4.0, "drum", 0, false],
	"mug": ["fantasy_props_megakit/mug", 0.2, 1.0, "drum", 0, false],
	"apple": ["ultimatefood/apple", 0.16, 0.5, "ball", 1, false],
	"tomato": ["ultimatefood/tomato", 0.17, 0.5, "ball", 1, false],
	"bread": ["ultimatefood/bread", 0.24, 0.8, "box", 0, false],
	"log": ["log/log_seat_abd2ec07", 0.24, 7.0, "box", 0, false],
}

var kind := ""
var word := ""
var left := 0
var food := false
var flying := 0.0  # seconds since the crowd threw it, 0 not at all
var by: Node3D
var gone := false


static func make(parent: Node, what: String, where: Vector3, yaw := 0.0) -> RigidBody3D:
	var b = load("res://play/iron_ring/loose.gd").new()
	b.set_up(what)
	parent.add_child(b)
	b.global_position = where
	b.rotation.y = yaw
	return b


func set_up(what: String) -> void:
	kind = what
	word = what
	name = what
	var k: Array = KINDS[what]
	var n := Lib.make(k[0], k[1])
	add_child(n)
	var size := Lib.size(n)
	var c := CollisionShape3D.new()
	match k[3]:
		"drum":
			c.shape = CylinderShape3D.new()
			c.shape.radius = 0.46 * minf(size.x, size.z)
			c.shape.height = size.y
		"ball":
			c.shape = SphereShape3D.new()
			c.shape.radius = 0.5 * size.y
		_:
			c.shape = BoxShape3D.new()
			c.shape.size = size * Vector3(0.96, 1.0, 0.96)
	c.position.y = size.y / 2
	add_child(c)
	mass = k[2]
	left = k[4]
	if k[5]:
		set_meta("heavy", true)
	collision_layer = 8
	collision_mask = 1 | 2 | 4 | 8
	angular_damp = 0.8
	linear_damp = 0.15
	add_to_group("carry")
	can_sleep = true


func hint() -> String:
	return "Pick up"


func picked(who: Node3D) -> void:
	by = who
	flying = 0.0


func thrown(who: Node3D, _v: Vector3) -> void:
	by = who


func take_hit(_share: float, from = null, _why := "", push := 4.0) -> bool:
	if gone or freeze:
		return false
	var at: Vector3 = from.global_position if from is Node3D else global_position + Vector3.BACK
	var way := global_position - at
	way.y = 0.0
	sleeping = false
	apply_impulse((way.normalized() * 1.1 + Vector3.UP * 0.6) * mass * clampf(push, 2.0, 6.0) * 0.7, Vector3(0, 0.25, 0))
	if from == Yard.me:
		Yard.did("topple")
	if left > 0:
		left -= 1
		if left == 0:
			smash()
	return true


func smash() -> void:
	if gone:
		return
	gone = true
	Marks.burst(get_parent(), global_position + Vector3.UP * 0.3, "dust", 1.0)
	Marks.burst(get_parent(), global_position + Vector3.UP * 0.3, "leaves", 1.0, Color(0.5, 0.34, 0.18) if kind not in ["bottle", "tomato", "apple"] else Color(0.3, 0.55, 0.3) if kind == "bottle" else Color(0.75, 0.12, 0.08))
	Yard.did("break")
	visible = false
	freeze = true
	collision_layer = 0
	collision_mask = 0
	remove_from_group("carry")


## The crowd throws it: it flies in a bow to that point.
func hurl(from: Vector3, to: Vector3, secs := 1.1) -> void:
	visible = true
	freeze = false
	gone = false
	collision_layer = 8
	collision_mask = 1 | 2 | 4 | 8
	global_position = from
	reset_physics_interpolation()
	linear_velocity = (to - from) / secs + Vector3.UP * 0.5 * 9.8 * secs
	angular_velocity = Vector3(5.0, 2.0, 3.0)
	sleeping = false
	flying = 0.001
	by = null


func wait_there(where: Vector3) -> void:  # in somebody's hands, out of sight
	freeze = true
	visible = false
	collision_layer = 0
	collision_mask = 0
	global_position = where
