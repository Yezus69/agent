extends Node3D
## Something the use button works on: where it is, what it would do now, what it does. Everything else is told by whoever makes it.

var what := "thing"
var reach := 1.75
var stand := Vector3.INF  # where one stands to use it
var l := 0
var says := Callable()  # -> what the button would do now, "" for nothing
var does := Callable()
var own := []  # bodies that do not hide it
var room := -1


func hint() -> String:
	return says.call() if says.is_valid() else "Use"


## Near enough and looked at? The better the higher, 0: no.
func fits(eye: Vector3, way: Vector3) -> float:
	var d := global_position - eye
	var far := d.length()
	if far > reach or absf(d.y) > 1.9:
		return 0.0
	var k := way.dot(d / maxf(far, 0.01))
	if k < (0.55 if far > 0.7 else 0.2):
		return 0.0
	return 1.0 + k * 1.6 - far * 0.35
