extends "res://kit/hud.gd"
## The kit's display with one more small picture: the Iron Ring, its won pieces bright, the missing ones dim.

var won := 0
var of := 3


func _icon(name_: String, at: Vector2, size: float, col = null) -> void:
	if name_ != "piece":
		super(name_, at, size, col)
		return
	var big := size * 0.40
	for k in of:
		var a := TAU * k / of - PI / 2 + 0.16
		var b := TAU * (k + 1) / of - PI / 2 - 0.16
		board.draw_arc(at, big, a - 0.06, b + 0.06, 14, Color(0.05, 0.04, 0.05, 0.9), size * 0.3, true)
		board.draw_arc(at, big, a, b, 14, Color("ffb347") if k < won else Color("6d7078"), size * 0.17, true)


## A line of talk never lies over the name of the foe.
func _news(over: float) -> void:
	var low: bool = chief[0] != "" and s.at.goal in ["tr", "bc"] and style != "pixel" and s.health != "orb"
	super(maxf(over, 94.0 * k_) if low else over)
