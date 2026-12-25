extends "res://kit/hero.gd"

func _ground(d: float) -> void:
	if not ground_normal.is_finite() or ground_normal.y<=0.0:
		ground_normal = UP
	super._ground(d)

func _walk(d: float) -> void:
	if not velocity.is_finite():
		velocity = Vector3.ZERO
	super._walk(d)

func _physics_process(d: float) -> void:
	super._physics_process(d)
	if not position.is_finite() or not velocity.is_finite():
		if not velocity.is_finite():
			velocity = Vector3.ZERO
		if hands.holds:
			hands.holds.global_position = checkpoint + UP
		die("lost footing")
		if not Yard.ended:
			come_back()
