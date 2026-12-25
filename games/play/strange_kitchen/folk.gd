extends AnimatableBody3D
## The family. An adult sits or stands and talks; one may walk about; a child runs through the rooms. They walk along the ways of the house
## and are really there: who bumps into them hurts them.

const UP := Vector3.UP

var game: Node3D
var label := "Somebody"
var model: Node3D
var kind := "person"
var age := "adult"  # adult child
var hand := ""
var seat := {}  # where one sits
var tall := 1.72
var fat := 0.22
var pace := 0.0  # 0: stays
var way := []  # names of the places still to pass
var came := ""  # the last one it passed
var rest := 0.0
var yaw := 0.0
var act := "idle"
var mood := 0.0  # seconds an answer of the body lasts
var home := []  # names of places it goes to
var here := ""
var tag: Label3D
var said := 0.0
var line := ""
var shy := 1.0  # how far ahead it stops for the robot
var shape: CollisionShape3D
var ball: Node3D
var stuck := 0.0
var lean := 0.0  # how long the robot has been pressing against it
var hasty := 0.0


func setup(game_: Node3D, label_: String, id: String, tall_: float, age_ := "adult") -> void:
	game = game_
	label = label_
	age = age_
	tall = tall_
	name = label_
	collision_layer = 4
	collision_mask = 0
	sync_to_physics = false
	model = Lib.make(id, tall)
	add_child(model)
	shape = CollisionShape3D.new()
	var c := CapsuleShape3D.new()
	c.radius = fat if age == "adult" else 0.18
	c.height = tall
	shape.shape = c
	shape.position.y = 0.5 * tall
	add_child(shape)
	tag = Label3D.new()
	tag.text = label
	tag.font_size = 64
	tag.pixel_size = 0.0016
	tag.outline_size = 18
	tag.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	tag.modulate = Color(1.0, 0.97, 0.86)
	tag.outline_modulate = Color(0.1, 0.08, 0.06, 0.85)
	tag.position.y = tall + 0.17
	tag.visibility_range_begin = 1.5  # not when one stands before it
	tag.visibility_range_begin_margin = 0.25
	tag.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_SELF
	add_child(tag)


func sit(s: Dictionary) -> void:
	seat = s
	s.taken = true
	global_position = s.at + UP * s.get("lift", 0.0)
	yaw = s.yaw
	rotation.y = yaw
	act = "sit"
	Lib.play(model, "sit", 0.0)
	tag.position.y = 0.78 * tall + 0.16
	var c := BoxShape3D.new()
	c.size = Vector3(0.4, 1.25, 0.5)
	shape.shape = c
	shape.position = Vector3(0, 0.64, 0.0)
	if s.has("chair"):  # the chair is held by who sits on it
		s.chair.freeze = true


func point() -> Vector3:
	return global_position + UP * (0.72 if act == "sit" else 0.7) * tall


func middle() -> Vector3:
	return point()


func size_of() -> float:
	return 0.2


func verb() -> String:
	return "talk"


func name_of() -> String:
	return label


func use(_robot) -> void:
	game.talk(self)


## The place to stand before this person, for the teacher.
func front() -> Vector3:
	if seat:
		return seat.stand
	return global_position


func gesture(what: String, secs := 1.6) -> void:
	mood = secs
	Lib.play(model, what, 0.15)


## The robot leans on this one: after a moment it steps aside.
func nudged(d: float, robot: Node3D) -> void:
	lean += d
	if act == "sit" or lean < 0.35:
		return
	lean = 0.0
	var away := global_position - robot.global_position
	away.y = 0.0
	var room: String = game.house.room_of(global_position + UP * 0.1)
	for k in 8:
		var a: float = [0.9, -0.9, 0.4, -0.4, 1.5, -1.5, 0.0, 2.2][k]
		var by := global_position + away.normalized().rotated(UP, a) * (1.0 if k < 6 else 0.7)
		if room and game.house.free_way(room, global_position, by, 0.2):
			way = [by]
			rest = 1.5
			hasty = 1.2
			act = "walk"
			Lib.play(model, act, 0.15)
			return
	# no room to step aside: on to the next place that lies away from the robot
	var best := ""
	var most := -9.0
	for w in game.house.roads:
		for q in [[w[0], w[1]], [w[1], w[0]]]:
			if q[0] == here and w[2] != "climb" and not (w[3].is_valid() and not w[3].call()):
				var to: Vector3 = game.house.spots[q[1]].at - global_position
				to.y = 0.0
				if to.length() > 0.7 and to.normalized().dot(away.normalized()) > most:
					most = to.normalized().dot(away.normalized())
					best = q[1]
	if best != "":
		way = [best]
		came = here
		here = best
		hasty = 1.6
		rest = 0.5
		act = "walk" if age == "adult" else "run"
		Lib.play(model, act, 0.15)


func _calm() -> void:
	if act == "sit":
		Lib.play(model, "sit", 0.3)
	else:
		Lib.play(model, "walk" if way and act == "walk" else ("run" if way and act == "run" else "idle"), 0.2)


func step(d: float, robot: Node3D) -> void:
	said = maxf(0.0, said - d)
	if mood > 0.0:
		mood -= d
		if mood <= 0.0:
			_calm()
		elif act != "sit":
			return
	lean = maxf(0.0, lean - 0.3 * d)
	hasty = maxf(0.0, hasty - d)
	if pace <= 0.0 and way.is_empty():
		return
	if way.is_empty():
		rest -= d
		if rest <= 0.0:
			var to: String = home[game.chance.randi() % home.size()]
			way = game.route_names(here, to)
			came = here
			here = to
			rest = game.chance.randf_range(2.0, 6.0) if age == "adult" else game.chance.randf_range(0.5, 5.0)
			act = "walk" if age == "adult" else "run"
			if way:
				Lib.play(model, act, 0.2)
		return
	var next: Vector3 = way[0] if way[0] is Vector3 else game.house.spots[way[0]].at
	var to := next - global_position
	to.y = 0.0
	if to.length() < 0.18:
		if way[0] is String:
			came = way[0]
		way.pop_front()
		if way.is_empty():
			act = "idle"
			Lib.play(model, "idle", 0.25)
		return
	# somebody in the way: a grown-up waits, a child only looks out when it is a calm one
	var dir := to.normalized()
	var r_: Vector3 = robot.global_position - global_position
	if absf(r_.y) < 1.2 and hasty <= 0.0:
		r_.y = 0.0
		if r_.length() < shy and r_.normalized().dot(dir) > 0.35:
			stuck += d
			if act != "idle":
				act = "idle"
				Lib.play(model, "idle", 0.15)
			if stuck > (1.4 if age == "adult" else 0.7):  # goes round, or back where it came from
				var side := dir.cross(UP) * (1.0 if r_.cross(dir).y > 0 else -1.0)
				var by := global_position + side * 0.75 + dir * 0.45
				var room: String = game.house.room_of(by + UP * 0.1)
				if room and way[0] is String and game.house.free_way(room, global_position, by, 0.24):
					way.push_front(by)
				else:
					way = [came]
					here = came
				stuck = 0.0
			return
	stuck = maxf(0.0, stuck - d)
	if act == "idle":
		act = "walk" if age == "adult" else "run"
		Lib.play(model, act, 0.15)
	yaw = lerp_angle(yaw, atan2(-dir.x, -dir.z), 1.0 - exp(-9.0 * d))
	rotation.y = yaw
	var fast := maxf(pace, 1.1 if hasty > 0.0 else 0.8)
	var v := dir * fast
	var y_to := next.y
	var left := maxf(0.05, to.length())
	global_position += v * d + UP * clampf((y_to - global_position.y) / left, -1.2, 1.2) * fast * d
	if ball:
		ball.rotation.x -= pace * d / 0.11
		ball.position = Vector3(0.1, 0.11, -0.42)
