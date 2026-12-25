extends Node3D
## Something one can put a hand to: the use button calls act(by); what is carried is first offered to takes(by, thing).

var act := Callable()
var takes := Callable()
var word := "Use"
var reach := 1.75


static func at(parent: Node, where: Vector3, say: String, does: Callable, far := 1.75, wants := Callable()) -> Node3D:
	var u = load("res://play/iron_ring/use.gd").new()
	u.word = say
	u.act = does
	u.takes = wants
	u.reach = far
	parent.add_child(u)
	u.position = where
	u.add_to_group("use")
	u.add_to_group("usable")
	return u


func use(by: Node3D) -> void:
	if act.is_valid():
		act.call(by)


func take(by: Node3D, thing: Node3D) -> bool:
	return takes.is_valid() and takes.call(by, thing)


func hint() -> String:
	return word


func off() -> void:
	remove_from_group("use")
	remove_from_group("usable")
