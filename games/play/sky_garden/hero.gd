extends "res://kit/hero.gd"
## THE GARDENER: the kit's body and what this sky asks of it: a glider that opens in the air (one press more than the double jump),
## rising wind that carries only an open glider, polished chutes to slide down, falls that cost a heart and end on the last island.

var g  ## the game
var firm := Vector3.INF  ## where it last stood on an island
var has_glider := false
var open_ := false  ## the glider is spread
var falls := 0
var slick := false
var ground: Node  ## what it stands on
var gust := Vector3.ZERO  ## wind that pushes, metres a second


func down(verb: String) -> bool:
	return open_ and verb == "jump" or super(verb)


func _physics_process(d: float) -> void:
	if mode == "off":
		s.bottom = g.floor_under(global_position) - 9.0
	super(d)
	if ground_normal.y < 0.1:  # beside a log or a crate the floor sometimes has no direction, and the next step would lead nowhere
		ground_normal = UP
	if mode == "dead" or mode == "off":
		open_ = false
		return
	if _ticks % 6 == 0 and mode == "ground":
		var hit := _ray(global_position + UP * 0.4, global_position - UP * 0.5, 1)
		ground = hit.collider if hit else null
		slick = ground != null and ground.is_in_group("slick")
		if ground and ground.is_in_group("firm") and safe <= 0.0 and ground.has_meta("isle"):
			var isle = ground.get_meta("isle")
			if isle.has(global_position, -1.1):
				firm = global_position
	elif mode != "ground":
		slick = slick and time < 0.15
	if _ticks % 12 == 0:
		s.bottom = g.floor_under(global_position) - 9.0


func _air(d: float) -> void:
	var column: Dictionary = g.column_at(global_position)
	if has_glider and not open_ and time > 0.05 and press("jump") and (_left <= 0 or column):  # rising wind fills it at the first press
		open_ = true
		_sail = true
		_ask = 0.0
		g.did_open(self)
	super(d)
	if mode != "air":
		open_ = false
		return
	if gust and not open_:
		velocity += gust * d * 1.2
	if open_:
		_sail = true
		gliding = true
		_peak = global_position.y
		if column:
			_lift = move_toward(maxf(_lift, velocity.y), column.up * clampf((column.top - global_position.y) / 1.6, 0.25, 1.0), 30.0 * d)
			velocity.y = _lift
			if global_position.y < column.top - 2.0:  # it draws toward its middle
				var in_ := Vector3(column.at.x - global_position.x, 0, column.at.z - global_position.z)
				velocity += in_ * 5.0 * d
				velocity.x *= 1.0 - 1.4 * d
				velocity.z *= 1.0 - 1.4 * d
		else:
			_lift = -9.0
		velocity += gust * d * 2.0


var _lift := -9.0


func _ground(d: float) -> void:
	if gust:
		var v := gust * (0.25 if low else 1.0)
		move_and_collide(v * d * 0.45)
	if slick and _ask <= 0.0:
		_chute(d)
		return
	super(d)


## On polished stone nobody stands: it goes down on the seat of the trousers, the stick only steers, a jump still works.
func _chute(d: float) -> void:
	sliding = true
	var n := get_floor_normal()
	var flat := _flat() + Vector3(n.x, 0, n.z) * n.y * 17.0 * d
	var speed := flat.length()
	var down_ := Vector3(n.x, 0, n.z).normalized()
	flat += (wish - down_ * minf(0.0, wish.dot(down_))) * 13.0 * d  # nobody runs up it
	flat = flat.normalized() * minf(minf(flat.length(), speed + 2.0 * d), 11.5)
	if flat.length() > 0.3:
		face = rotate_toward(face, atan2(-flat.x, -flat.z), 7.0 * d)
	velocity = flat
	_walk(d)
	ground_normal = get_floor_normal() if is_on_floor() else UP
	_left = s.jumps - 1
	if not is_on_floor():
		_go("air")
		_leapt = false
		_peak = global_position.y


func put(at: Vector3, yaw := INF) -> void:
	super(at, yaw)
	if g:
		s.bottom = minf(g.floor_under(at), at.y) - 9.0


func _lost() -> void:
	falls += 1
	open_ = false
	_lose(s.bottom_costs, "fell off the islands")
	if mode != "dead":
		put(firm if firm != Vector3.INF else checkpoint)
		safe = 1.4
		g.came_back(false)
		returned.emit()


func come_back(at := Vector3.INF) -> void:
	open_ = false
	super(at)
	firm = global_position
	g.came_back(true)


func launch(v: Vector3) -> void:
	open_ = false
	super(v)
