extends AnimatableBody3D
## A door on hinges with weight of its own: it is unlatched and pushed, swings on, slows down, is pushed by whoever walks into it, slams when hurried.
## Its origin is the hinge on the floor, the leaf lies along its x. It sleeps unless it moves.

const Heap := preload("heap.gd")
const Mats := preload("mats.gd")
const Plan := preload("plan.gd")
const MOST := 1.75  # into a room
const WIDE := 2.62  # into a corridor it swings back almost to the wall, or two of them would bar it

var game
var d: Dictionary  # the door of the plan
var angle := 0.0
var speed := 0.0
var most := [MOST, MOST]  # turned on (its leaf toward -z), turned back
var latched := true
var closing := false
var bolted := false
var bolt_side := 0.0  # the side of the bolt, 0: it has none
var noisy := false
var shoving := false
var base := 0.0
var force := 0.0  # how long somebody has been breaking it
var shake := 0.0
var look: Node3D
var bolt_look: Node3D
var locked: bool:
	get:
		return d.lock != ""


func _init(g, door: Dictionary, luck: int) -> void:
	game = g
	d = door
	sync_to_physics = false
	collision_layer = 32
	collision_mask = 0
	var end := 1.0 if luck & 1 else -1.0  # which jamb it hangs on
	var w: float = d.w
	position = Vector3(d.x, Plan.level(d.l) + 0.012, d.z)
	if d.ax == 0:
		position.x -= end * w / 2
		base = 0.0 if end > 0 else PI
	else:
		position.z -= end * w / 2
		base = -PI / 2 if end > 0 else PI / 2
	rotation.y = base
	var c := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = Vector3(w - 0.02, d.h - 0.03, 0.05)
	c.shape = b
	c.position = Vector3(w / 2, d.h / 2, 0)
	add_child(c)
	name = "Door%d" % d.id
	for k in 2:
		var p := Vector3(d.x, 0, d.z) + Basis(Vector3.UP, base) * Vector3(0, 0, -0.5 if k == 0 else 0.5)
		if game.plan.rooms[game.plan.at(d.l, floori(p.x), floori(p.z))].kind in ["corridor", "landing"]:
			most[k] = WIDE


func _ready() -> void:
	set_physics_process(false)
	if Heap.blind:
		return
	var h := Heap.new()
	var a: Dictionary = game.plan.rooms[d.a]
	var b: Dictionary = game.plan.rooms[d.b]
	var rough: bool = a.style.wall != "paper" and b.style.wall != "paper"
	var w: float = d.w - 0.02
	var t: float = d.h - 0.03
	if rough:
		var n := 6
		for i in n:
			var k = 0.85 + 0.25 * (((i * 7 + d.id) % 5) / 4.0)
			h.block("boards_l", Vector3(w * (i + 0.5) / n + 0.01, t / 2, 0), Vector3(w / n - 0.008, t, 0.045), 0.006, Color(0.72 * k, 0.6 * k, 0.5 * k))
		for y in [0.28, t - 0.3]:
			for s in [-1.0, 1.0]:
				h.block("iron", Vector3(w * 0.42, y, s * 0.028), Vector3(w * 0.8, 0.055, 0.012), 0.004)
	else:
		var col: Color = (a.wood if a.style.low == "panel" else b.wood) * 0.95
		if a.style.low != "panel" and b.style.low != "panel":
			col = Color(0.8, 0.74, 0.66)
		var cells := []
		for x in [[0.12, w / 2 - 0.05], [w / 2 + 0.05, w - 0.1]]:
			cells.append([x[0], 0.24, x[1], 0.86])
			cells.append([x[0], 1.05, x[1], 1.66])
			cells.append([x[0], 1.76, x[1], t - 0.12])
		col *= Color(0.95, 0.7, 0.85)  # walnut, its grain upright, in the tone of the panels
		for s in [-1.0, 1.0]:
			h.panels("oak_l", 0.01, 0.0, w + 0.01, t, s * 0.024, s, cells, 0.012, col)
		h.quad("oak_l", Vector3(w + 0.01, 0, -0.024), Vector3(w + 0.01, 0, 0.024), Vector3(w + 0.01, t, 0.024), Vector3(w + 0.01, t, -0.024), Vector3.RIGHT, col)
		h.quad("oak_l", Vector3(0.01, 0, -0.024), Vector3(0.01, 0, 0.024), Vector3(0.01, t, 0.024), Vector3(0.01, t, -0.024), Vector3.LEFT, col)
		h.quad("oak_l", Vector3(0.01, t, -0.024), Vector3(w, t, -0.024), Vector3(w, t, 0.024), Vector3(0.01, t, 0.024), Vector3.UP, col)
	for s in [-1.0, 1.0]:
		var metal := "iron" if rough else "brass"
		h.block(metal, Vector3(w - 0.07, 1.0, s * 0.028), Vector3(0.055, 0.2, 0.01), 0.004)
		h.rod(metal, Vector3(w - 0.07, 1.03, s * 0.03), Vector3(w - 0.07, 1.03, s * 0.075), 0.011)
		h.ball(metal, Vector3(w - 0.07, 1.03, s * 0.09), 0.031)
	look = h.node(Mats.of)
	add_child(look)
	if bolt_side != 0.0:
		var g := Heap.new()
		g.rod("iron", Vector3(0, 0, 0), Vector3(0.2, 0, 0), 0.012)
		g.ball("iron", Vector3(0.02, 0, bolt_side * 0.03), 0.018)
		bolt_look = g.node(Mats.of)
		bolt_look.position = Vector3(w - 0.24, 1.32, bolt_side * 0.045)
		add_child(bolt_look)


## The middle of the opening, one metre up.
func middle() -> Vector3:
	return Vector3(d.x, Plan.level(d.l) + 1.0, d.z)


## On which side of the closed door a point lies: 1 or -1.
func side(p: Vector3) -> float:
	var z := (Basis(Vector3.UP, base).inverse() * (p - position)).z
	return 1.0 if z >= 0.0 else -1.0


func is_open() -> bool:
	return absf(angle) > 0.75


## Swing away from whoever stands at `from`.
func open(from: Vector3, how_fast: float, by_it := false) -> void:
	shoving = by_it
	if bolted or locked:
		shake = 0.25
		set_physics_process(true)
		return
	latched = false
	closing = false
	speed = how_fast * side(from) if absf(angle) < 0.2 else how_fast * signf(angle)
	noisy = how_fast > 5.0
	set_physics_process(true)


func shut(how_fast: float) -> void:
	if latched:
		return
	closing = true
	noisy = how_fast > 5.0
	speed = -signf(angle) * how_fast
	set_physics_process(true)


## Somebody who moves with v walks against it at a point: it gives way like a real one.
func pushed(at: Vector3, v: Vector3) -> void:
	if latched:
		return
	closing = false
	var k := global_transform.affine_inverse() * at
	var n := global_basis.z
	var arm := clampf(k.x, 0.3, d.w)
	var to := -v.dot(n) / arm  # turning on means going toward -z
	speed = move_toward(speed, clampf(to, -4.5, 4.5), 1.6)
	set_physics_process(true)


## It is broken open.
func burst(from: Vector3) -> void:
	bolted = false
	force = 0.0
	latched = false
	_bolt_seen()
	open(from, 8.0)
	game.noise(middle(), 12.0, "a door bursts", self)


func toggle_bolt() -> void:
	bolted = not bolted
	_bolt_seen()


func _bolt_seen() -> void:
	if bolt_look:
		bolt_look.position.x = d.w - 0.24 + (0.12 if bolted else 0.0)


func _physics_process(dt: float) -> void:
	if shake > 0.0:
		shake -= dt
		rotation.y = base + angle + 0.012 * sin(shake * 90.0)
		if shake > 0.0:
			return
	var was := angle
	var speed_was := speed
	if closing:
		speed = move_toward(speed, -signf(angle) * maxf(absf(speed), 1.3), 6.0 * dt)
	else:
		speed = move_toward(speed, 0.0, (0.9 + 0.55 * absf(speed)) * dt)
	angle += speed * dt
	if _in_the_way():
		angle = was
		if shoving:  # the Warden comes through: whoever stands behind it is pushed back
			var n := Basis(Vector3.UP, base + angle).z * -signf(speed)
			game.me.velocity = Vector3(n.x, 0, n.z) * 3.4
			game.me.stuck = maxf(game.me.stuck, 0.12)
			if speed_was != 0.0:
				speed = speed_was
		else:
			speed = 0.0
		closing = false
	if closing and signf(was) != signf(angle) or closing and absf(angle) < 0.01:
		angle = 0.0
		if noisy or absf(speed) > 4.0:
			game.noise(middle(), 11.0, "a door slams", self)
			game.shake(0.12)
		speed = 0.0
		closing = false
		latched = true
	var end: float = most[0 if angle > 0.0 else 1]
	if absf(angle) > end:
		angle = end * signf(angle)
		if absf(speed) > 4.0:
			game.noise(middle(), 9.0, "a door hits the wall", self)
		speed *= -0.22
	rotation.y = base + angle
	if absf(speed) < 0.03 and not closing:
		speed = 0.0
		set_physics_process(false)


## The leaf must not go through the player.
func _in_the_way() -> bool:
	var me: Node3D = game.me
	if me == null or absf(me.global_position.y - global_position.y) > 1.5:
		return false
	var k := Basis(Vector3.UP, base + angle).inverse() * (me.global_position - global_position)
	if k.x < -0.1 or k.x > d.w + 0.2 or absf(k.z) > 0.29:
		return false
	return k.z * speed < 0.0  # turning on (speed above 0) sweeps toward -z
