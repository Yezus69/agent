extends Node3D
## A place where a certain thing belongs: a burner, the middle of somebody's mat on the table, the grid under the coffee spout, a slot of the toaster.

var label := "place"
var takes := []  # kinds of things; empty: anything
var holds: Node3D
var room := ""
var who: Node3D  # whose place it is
var wide := 0.12


func fits(t: Node3D) -> bool:
	return (takes.is_empty() or t.kind in takes) and (holds == null or not is_instance_valid(holds) or holds == t)
