extends Node3D
## Something a free hand can do something with: a knob, a tap, a note, a switch, a lock.

var label := ""
var word: Callable  # -> what a press does now; "" when nothing
var act: Callable
var big := 0.05
var room := ""


func point() -> Vector3:
	return global_position


func size_of() -> float:
	return big


func verb() -> String:
	return word.call()


func name_of() -> String:
	return label


func use(_robot) -> void:
	act.call()
