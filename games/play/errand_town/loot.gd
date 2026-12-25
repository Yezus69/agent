extends Node3D
## Something that lies about and can be picked up.

const Look := preload("res://kit/look.gd")
var text := "Pick it up"
var then: Callable
var reach := 1.7
var afloat := false
var _y := 0.0
var _t := 0.0


func start(parent: Node, at: Vector3, id: String, tall: float, words: String, call: Callable) -> Node3D:
	text = words
	then = call
	parent.add_child(self)
	global_position = at
	_y = at.y
	add_to_group("use")
	if DisplayServer.get_name() != "headless":
		var m := Lib.make(id, tall)
		add_child(m)
		Look.ring(self, Color("#ffe07a"), 0.6)
	return self


func hint() -> String:
	return text


func use(_by = null) -> bool:
	remove_from_group("use")
	then.call(self)
	return true


func _physics_process(d: float) -> void:
	if afloat:
		_t += d
		position.y = _y + 0.07 * sin(_t * 1.7)
		rotation.y = 0.5 * sin(_t * 0.6)
