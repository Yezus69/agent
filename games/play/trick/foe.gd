extends "res://play/duel/foe.gd"
## A foe that can be hurt in one way only: at one time, from one side, with one kind of blow, or two of these together.
## when: "after" its own blow, "wind" while it draws back, "dizzy" after a parry. where: "back" "left" "right" (its own left and right).
## what: "heavy", "jump" (from the air), "third" (the last of three in a row).

var trick := {}


func _worth(lose: float, at: Vector3) -> float:
	var to := _flat(at - global_position).normalized()
	var ahead := forward().dot(to)
	var right := forward().rotated(Vector3.UP, -PI / 2.0).dot(to)
	var good := true
	match trick.get("when", ""):
		"after": good = good and mode in ["rest", "open"]
		"wind": good = good and mode == "wind"
		"dizzy": good = good and mode == "open"
	match trick.get("where", ""):
		"back": good = good and ahead < -0.1
		"left": good = good and right < -0.5
		"right": good = good and right > 0.5
	if trick.get("what", ""):
		var now_: Dictionary = target.fight.now if target else {}
		match trick.what:
			"heavy": good = good and now_.get("play") in ["heavy", "spin"]
			"jump": good = good and target != null and not target.is_on_floor()
			"third": good = good and now_.get("play") == "attack3"
	landed = 1.0 if good else 0.05
	return lose * landed


func parried(by) -> void:
	if trick.get("when") == "dizzy":
		stun(2.6)
	else:
		super(by)
