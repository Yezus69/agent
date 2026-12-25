extends Node3D
## Something spilt on the floor: slippery until it is wiped up.

const J := preload("res://play/strange_kitchen/joinery.gd")
const Food := preload("res://play/strange_kitchen/food.gd")

var kind := "puddle"
var label := "spill"
var wide := 0.3
var left := 1.0
var hand := ""
var food := {}
var look: MeshInstance3D


func setup(what: String, wide_: float) -> void:
	wide = wide_
	food = {"what": what}
	if not J.seen:
		return
	look = MeshInstance3D.new()
	look.mesh = Food.pool()
	look.material_override = Food.goo()
	look.scale = Vector3(wide, 1, wide * 0.8)
	look.position.y = 0.004
	add_child(look)
	var c: Color = {"egg": Color(0.98, 0.78, 0.25), "milk": Color(0.96, 0.95, 0.92), "coffee": Color(0.2, 0.1, 0.05), "water": Color(0.6, 0.72, 0.78)}.get(what, Color(0.9, 0.8, 0.5))
	var o := {"tint": c, "firm": 0.0, "curd": 0.0, "burnt": 0.0, "froth": 0.15 if what in ["egg", "milk"] else 0.0, "thick": 0.004, "swirl": 0.0}
	for k in o:
		look.set_instance_shader_parameter(k, o[k])


func point() -> Vector3:
	return global_position + Vector3(0, 0.02, 0)


func show_food() -> void:
	if look:
		look.scale = Vector3(wide, 1, wide * 0.8) * maxf(0.05, left)


func wipe(d: float) -> bool:
	left -= d / 1.4
	show_food()
	return left > 0.0
