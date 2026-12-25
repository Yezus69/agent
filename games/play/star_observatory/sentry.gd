extends "res://kit/foe.gd"

func _worth(lose: float, _at: Vector3) -> float:
	if names != "Hush":
		return lose
	safe = .48
	if mode in ["hit","wind"]:
		Marks.burst(self,global_position+Vector3.UP*1.4,"sparks",1.65,Color("ff4a31"))
		return minf(lose*.28,1.0)
	return minf(lose,2.25)

