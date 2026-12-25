extends Node3D
## Anything with a door, a flap or a drawer: cupboards, drawers, the fridge, the oven. It swings with some weight, what lies in a drawer
## rides along, and what is inside cannot be seen while it is shut.

var label := "cupboard"
var kind := "base"  # base wall tall drawer fridge freezer oven
var leaves := []  # {node, way, most, flap}
var box: Node3D  # what slides out
var most := 0.42
var open := 0.0
var to := 0.0
var speed := 0.0
var stiff := 34.0
var inside := []  # things.gd nodes
var shelf := []  # [local place, taken]
var front := Vector3.ZERO  # the middle of its front, local
var wide := 0.6
var high := 0.7
var looked := false
var room := "kitchen"
var lamp: Node3D
var left_open := 0.0  # seconds
var held := true  # nothing moves
var busy: Array  # the list of those that are open or moving


func name_of() -> String:
	return label


func point() -> Vector3:
	if box:
		return box.global_transform * front
	if open > 0.4 and leaves:  # the edge of the open leaf
		var l: Dictionary = leaves[0]
		return l.node.global_transform * l.grip
	return global_transform * front


func size_of() -> float:
	return 0.5 * minf(wide, high) * (0.7 if open < 0.4 else 0.3)


func verb() -> String:
	return "close" if to > 0.5 else "open"


func use(_robot) -> void:
	swing(to < 0.5)


func swing(on: bool, hard := 5.0) -> void:
	to = 1.0 if on else 0.0
	speed += hard if on else -hard
	held = false
	if on:
		looked = true
		for t in inside:
			if is_instance_valid(t):
				t.visible = true
	if lamp:
		lamp.visible = on
	if not self in busy:
		busy.append(self)


func step(d: float) -> void:
	if to > 0.5:
		left_open += d
	else:
		left_open = 0.0
	if held:
		return
	speed += ((to - open) * stiff - speed * 8.5) * d
	open += speed * d
	if open < 0.0:
		open = 0.0
		speed = -speed * 0.15
	if open > 1.06:
		open = 1.06
		speed = -speed * 0.2
	for l in leaves:
		var a: float = open * l.most * l.way
		if l.flap:
			l.node.rotation.x = a
		else:
			l.node.rotation.y = a
	if box:
		var was := box.position.z
		box.position.z = open * most
		var by: Vector3 = global_basis.z * (box.position.z - was)
		for t in inside:
			if is_instance_valid(t):
				t.global_position += by
	if absf(to - open) < 0.004 and absf(speed) < 0.03:
		open = to
		held = true
		if to < 0.5:
			for t in inside:
				if is_instance_valid(t):
					t.visible = false


## A thing goes in here without anybody carrying it (when the house is laid out). Answers whether there was room.
func put_in(t: Node3D, r: RandomNumberGenerator, near_front := true) -> bool:
	var free := shelf.filter(func(s): return not s[1])
	if free.is_empty():
		return false
	var s: Array = free[r.randi() % free.size()] if not near_front else free[0]
	s[1] = true
	var at: Vector3 = (box if box else self).global_transform * s[0]
	inside.append(t)
	t.home = self
	t.slot = s
	t.rest(at, global_rotation.y + r.randf_range(-0.3, 0.3))
	t.visible = open > 0.3
	return true


func take_out(t: Node3D) -> void:
	inside.erase(t)
	if t.slot:
		t.slot[1] = false
	t.home = null
	t.slot = []
