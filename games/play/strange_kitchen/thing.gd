extends RigidBody3D
## A loose thing of the household: it has weight, falls, tips, is pushed off, breaks when it hits hard enough, is carried in a hand,
## stands in cupboards and on tables. Pans, bowls, plates and cups know what is in them (food).

const J := preload("res://play/strange_kitchen/joinery.gd")
const Food := preload("res://play/strange_kitchen/food.gd")
const UP := Vector3.UP

var kind := ""
var label := ""
var size := Vector3(0.1, 0.1, 0.1)
var hard := 99.0  # metres a second it survives
var home: Node3D  # the cupboard it stands in
var slot := []
var place: Node3D  # the place.gd it stands on
var hand := ""  # "left" "right"
var by: Node3D  # whose hand
var food := {}
var look: Node3D
var stuff: Node3D  # food.gd
var note := {}  # its line in Yard.things
var dear := false  # wanted for the recipe
var tail := 0.0  # metres from its middle to where the hand holds it (to +z)
var hold := "top"  # how it is held: side, stick, under, top
var was := Vector3.ZERO
var calm := 0.0
var shards := Color(0.9, 0.9, 0.92)
var lit: Material
var wet := ""  # what runs out when it breaks
var awake: Array  # the list of loose things the game looks after


func _init() -> void:
	collision_layer = 8
	collision_mask = 1 | 2 | 8 | 32
	freeze_mode = RigidBody3D.FREEZE_MODE_STATIC
	can_sleep = true


func dress(kind_: String, label_: String, model: Node3D, size_: Vector3, kilo: float, hard_ := 99.0, round_ := false) -> void:
	kind = kind_
	label = label_
	name = label_
	size = size_
	mass = kilo
	hard = hard_
	look = model
	add_child(model)
	var c := CollisionShape3D.new()
	if round_:
		var s := CylinderShape3D.new()
		s.radius = maxf(0.012, 0.25 * (size.x + minf(size.z, size.x)))
		s.height = maxf(0.012, size.y)
		c.shape = s
	else:
		var s := BoxShape3D.new()
		s.size = size.max(Vector3.ONE * 0.012)
		c.shape = s
	c.position.y = 0.5 * size.y
	add_child(c)
	angular_damp = 1.2
	linear_damp = 0.15
	if kind in ["pan", "bowl", "plate", "cup", "pot"]:
		stuff = Food.new()
		add_child(stuff)


## Set down exactly, without a jolt.
func rest(at: Vector3, yaw: float, frozen := true) -> void:
	freeze = frozen
	transform = Transform3D(Basis(UP, yaw), at)
	if is_inside_tree():
		global_transform = Transform3D(Basis(UP, yaw), at + UP * 0.001)
	linear_velocity = Vector3.ZERO
	angular_velocity = Vector3.ZERO
	was = Vector3.ZERO
	calm = 0.0
	if not frozen and not self in awake:
		awake.append(self)


func loose() -> void:
	freeze = false
	sleeping = false
	if not self in awake:
		awake.append(self)


func middle() -> Vector3:
	return global_transform * Vector3(0, 0.5 * size.y, 0)


## The lighter side of things: a rim of light when it can be taken.
func show_food() -> void:
	if stuff:
		stuff.show_it(kind if kind != "glass" else "cup", food)


func holds_food() -> bool:
	match kind:
		"bowl": return food.get("eggs", 0) > 0 or food.get("flour", 0) > 0 or food.get("milk", 0) > 0
		"pan": return food.get("egg", 0.0) > 0.0
		"plate": return food.get("dish", "") != ""
		"cup": return food.get("full", 0.0) > 0.05
		"pot": return food.get("water", 0.0) > 0.05
	return false
