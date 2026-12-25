extends Node3D
## A fixed thing one can put something into: the bin, the sink, the bowl of the cat.

const J := preload("res://play/strange_kitchen/joinery.gd")

var kind := "bin"
var label := "bin"
var food := {}
var hand := ""
var full := false
var up := 0.05
var meal: MeshInstance3D


func point() -> Vector3:
	return global_position + Vector3(0, up, 0)


func show_food() -> void:
	pass


func fill() -> void:
	full = true
	if J.seen and meal == null:
		var b := J.new()
		b.turned(J.paint(Color("6b3f26"), 0.6), Vector3.ZERO, [[0.0, 0.05], [0.03, 0.048], [0.06, 0.036], [0.066, 0.03]], 18)
		meal = b.node()
		add_child(meal)
	get_parent().cat_fed()
