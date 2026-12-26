extends SceneTree
## A game that plays along like a twin of yard/stage.py and leaves the picture of every moment, in three sizes, where a drawn game puts its own.

const SIZES := [[640, 480], [320, 240], [160, 120]]


func _init() -> void:
	physics_frame.connect(_look)


func _look() -> void:
	var y := root.get_node("Yard")
	if y.game == null or y.tick + 1 < y.EVERY:
		return
	var at: int = y.FRAME
	var seconds := PackedFloat32Array()
	for s in SIZES:
		seconds.append(y.host.draw(at, s[0], s[1]))
		at += s[0] * s[1] * 3
	y.host.put_floats(at, seconds)
