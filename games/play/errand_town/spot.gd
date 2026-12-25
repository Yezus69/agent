extends Node3D
## A place that does something when used: the fountain one drinks from, the notice board one reads.

var text := ""
var then: Callable
var reach := 2.2
var side := Vector3.ZERO


func hint() -> String:
	return text


func use(by = null) -> bool:
	then.call(by)
	return true


func stand() -> Vector3:
	return global_position + side
