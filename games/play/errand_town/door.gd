extends Node3D
## A front door with the name of who lives there.

var game
var spot := ""
var street := 0
var who := ""  # the name on the plate
var person  # one of the story, if one lives here
var letter := false
var reach := 1.8
var out := Vector3.ZERO


func hint() -> String:
	return "Knock at the empty house" if who == "To let" else ("Post the letter for " if letter else "Knock at the door of ") + who


func use(_by = null) -> bool:
	game.knock(self)
	return true


func stand() -> Vector3:
	return global_position + out * 0.6
