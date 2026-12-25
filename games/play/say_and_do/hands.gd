extends "res://kit/hero_hands.gd"

func _easy(side: float) -> Transform3D:
	var turn = Basis.from_euler(Vector3(h.view_up,h.view,0))
	var sway = sin(h.time*7+side*PI/2)*clampf(h.velocity.length()*0.003,0,0.022)
	var hand = Vector3(0.285*side,-0.202+sway,-0.55)
	if side>0:
		if right:hand=Vector3(0.37,-0.24,-0.86)
		elif h.fight.now:hand.z -= 0.33*sin(minf(h.fight.t*12,PI))
	return Transform3D(turn,h.eye()+turn*hand)
