extends CharacterBody3D
## The house robot, seen from inside: a heavy body on soft feet, two hands, a battery. The left stick walks (a little: creeping, all the way: running),
## the right one turns the head. zl and zr: the left and the right hand take what one looks at, put it where it belongs or set it down.
## x opens, shuts, starts, talks. b throws, or swings the broom. a hops.

const Things := preload("res://play/tidy_up/things.gd")
const Arms := preload("res://kit/hero_arms.gd")
const UP := Vector3.UP
const TALL := 1.5
const WIDE := 0.26
const EYE := 1.36
const REACH := 1.3
const RUN := 3.3

var game
# what kit/hero_arms.gd wants to know
var s := {"hands": "robot", "tall": 1.5}
var look := {"hidden": true}
var hands := {"arms": {"left": {"pose": Transform3D(), "grip": 0.0}, "right": {"pose": Transform3D(), "grip": 0.0}}}
var mode := "ground"

var view := 0.0
var tilt := -0.25
var left: Things.Item
var right: Things.Item
var going := {"left": {}, "right": {}}  # a hand on its way: {"t", "do", "node", "at"}
var battery := 1.0
var cam: Camera3D
var grab: Things.Item  # what a free hand would take
var place: Node3D  # where what is held would go
var handle: Node3D  # what x would use
var stun := 0.0
var safe := 0.0
var skidding := 0.0
var loading := false
var dip := 0.0
var beat := 0.0
var clock := 0.0
var ticks := 0
var stroke := 0.0
var words := ""
var told := 0.0
var words_left := 0.0
var shake := 0.0
var arms: Node3D
var wish := Vector3.ZERO
var wet := false
var landed := 0.0  # knees bent after a hop
var pull := 0.0  # how long b is held: the arm goes back
var down_at := Vector3.INF  # where a hand could set something down now
var _bumped := 0.0


func _init(g) -> void:
	game = g
	name = "Robot"
	collision_layer = 2
	collision_mask = 1 | 4 | 32
	var c := CollisionShape3D.new()
	var y := CylinderShape3D.new()
	y.radius = WIDE
	y.height = TALL
	c.shape = y
	c.position.y = TALL / 2
	add_child(c)
	floor_max_angle = deg_to_rad(48)
	floor_snap_length = 0.3
	process_physics_priority = -1
	cam = Camera3D.new()
	cam.fov = 72.0
	cam.near = 0.05
	cam.far = 220.0


func _ready() -> void:
	game.add_child(cam)
	cam.current = true
	arms = Arms.new()
	arms.hero = self
	add_child(arms)
	look_out()


func eye() -> Vector3:
	return global_position + UP * (EYE - dip)


func forward() -> Vector3:
	return Vector3(-sin(view), 0, -cos(view))


func turned() -> Basis:
	return Basis.from_euler(Vector3(tilt, view, 0))


func look_out() -> void:
	var v := Vector2(velocity.x, velocity.z).length() / RUN
	var bob := 0.018 * v
	var sway := Vector3(0.004 * sin(clock * 1.7) + 0.009 * v * sin(2.0 * beat), 0.01 * v * sin(beat), 0.012 * v * sin(beat + 0.6))
	if shake > 0.0:
		sway += Vector3(sin(clock * 67.0), sin(clock * 83.0), sin(clock * 59.0)) * 0.03 * shake
	cam.global_transform = Transform3D(Basis.from_euler(Vector3(tilt, view, 0) + sway), eye() + UP * bob * sin(2.0 * beat))
	arms.step(0.0)


func say(text: String) -> void:
	words = text
	words_left = 2.0


func _physics_process(d: float) -> void:
	clock += d
	ticks += 1
	stun = maxf(0.0, stun - d)
	safe = maxf(0.0, safe - d)
	shake = maxf(0.0, shake - 2.0 * d)
	words_left -= d
	stroke = maxf(0.0, stroke - d)
	_bumped = maxf(0.0, _bumped - d)
	landed = maxf(0.0, landed - d)
	if mode != "off":
		var l := Input.get_vector("look_left", "look_right", "look_up", "look_down")
		var fine := l * lerpf(0.5, 1.0, l.length())
		view = wrapf(view - fine.x * 2.7 * d, -PI, PI)
		tilt = clampf(tilt - fine.y * 2.1 * d, -1.25, 0.9)
	_walk(d)
	rotation.y = view
	if mode != "off":
		_hands(d)
		_power(d)
	look_out()


# ---- walking ---------------------------------------------------------------------------------------------------------------
func pace(p: float) -> float:
	if p < 0.05:
		return 0.0
	return 0.9 * p / 0.35 if p < 0.35 else lerpf(0.9, 1.9, (p - 0.35) / 0.4) if p < 0.75 else lerpf(1.9, RUN, minf(1.0, (p - 0.75) / 0.22))


func heavy() -> bool:
	return left != null and left == right


func _walk(d: float) -> void:
	var p := Input.get_vector("left", "right", "forward", "back") if mode != "off" and stun <= 0.0 else Vector2.ZERO
	wish = Vector3(p.x, 0, p.y).rotated(UP, view)
	var flat := Vector3(velocity.x, 0, velocity.z)
	var fast := pace(p.length()) * (0.62 if heavy() else 1.0) * (0.55 if battery < 0.06 else 1.0) * (0.3 if landed > 0.0 else 1.0)
	var to := wish.normalized() * fast
	wet = game.wet_at(global_position)
	var speed := flat.length()
	var on := is_on_floor()
	var turn_back := speed > 2.2 and (to.dot(flat) < 0.2 * speed * speed)
	var gain := 9.0 if to.length() >= speed and to.dot(flat) >= 0.0 else 8.0
	if turn_back:  # at full speed the feet slip before they hold
		gain = 5.5
		if on and skidding <= 0.0 and to != Vector3.ZERO:
			Yard.did("skid")
			game.puff(global_position, 0.7)
		skidding = 0.25
	skidding = maxf(0.0, skidding - d)
	if stun > 0.0:
		gain = 4.0
	if wet and on:
		gain *= 0.14
		if speed > 1.2 and skidding <= 0.0:
			Yard.did("skid")
			game.puff(global_position, 0.6, true)
			skidding = 0.6
	if not on:
		gain *= 0.4
	flat = flat.move_toward(to, gain * d)
	velocity.x = flat.x
	velocity.z = flat.z
	if on:
		velocity.y = -0.5
		if mode != "off" and stun <= 0.0 and Input.is_action_just_pressed("a") and not heavy():
			velocity.y = 4.7
			game.noise(global_position, 0.12, "a hop")
	else:
		velocity.y = maxf(velocity.y - 24.0 * d, -20.0)
	var was := velocity
	var high := global_position.y
	move_and_slide()
	if is_on_floor() and not on and was.y < -2.5:
		landed = 0.32
		dip = minf(0.2, dip + 0.12)
		velocity.x *= 0.5
		velocity.z *= 0.5
	if is_on_floor() and not on and was.y < -7.0:
		Yard.did("hard landing")
		shake = 0.8
		game.noise(global_position, 0.5, "a heavy landing")
	_touch(was)
	var v := Vector2(velocity.x, velocity.z).length()
	beat += d * (4.0 + 3.4 * v) * float(v > 0.1)
	if v > 2.35 and on and ticks % 30 == 0:
		game.noise(global_position, 0.1, "running")
	if ticks % 2 == 0:
		_kick(v)
	if global_position.y < -12.0:
		game.lose(1.0, "fell out of the garden")
	if absf(global_position.y - high) > 0.01 and v > 0.5 and ticks % 15 == 0:
		game.on_stairs += 1


## What it runs into: boxes are pushed and tip, walls and people hurt when one is fast.
func _touch(was: Vector3) -> void:
	var fast := Vector2(was.x, was.z).length()
	for i in get_slide_collision_count():
		var c := get_slide_collision(i)
		var b := c.get_collider()
		var n := c.get_normal()
		if b == null or n.y > 0.5:
			continue
		var hit := -was.dot(n)
		if b is RigidBody3D and not b.freeze:
			var way := Vector3(-n.x, 0, -n.z).normalized()
			var lean := wish.dot(way)
			var want: float = minf(maxf(hit, 1.5 * lean), 1.7) - b.linear_velocity.dot(way)
			if want > 0.0 and lean > 0.2:  # as much as it takes against its rubbing on the floor, and a bit of speed
				b.sleeping = false
				b.apply_impulse(way * b.mass * (want * 0.3 + 0.3), c.get_position() - b.global_position)
				game.once("push")
		elif b.has_method("run_into"):
			b.run_into(self, hit)
		elif hit > lerpf(3.05, 2.4, Yard.hard) and _bumped <= 0.0:
			_bumped = 0.6
			shake = 0.5
			game.noise(global_position, 0.3, "ran into the wall")
			for side in ["left", "right"]:
				var t: Things.Item = get(side)
				if t and t.fragile:
					let_go(side, velocity * 0.2 + UP * 0.8)
					say("Careful!")


## Small things on the floor are kicked along.
func _kick(v: float) -> void:
	if v < 0.35:
		return
	var p := global_position
	for t: Things.Item in game.loose_near(p):
		var to := t.global_position - p
		if absf(to.y) > 0.35:
			continue
		to.y = 0.0
		if to.length() < WIDE + 0.1 + minf(t.size.x, t.size.z) * 0.4:
			var way := (to.normalized() * 0.6 + Vector3(velocity.x, 0, velocity.z).normalized() * 0.6).normalized()
			if way.dot(velocity) < 0.0:
				continue
			t.sleeping = false
			t.linear_velocity = way * (v * 0.9 + 0.3) + UP * (0.25 * v)
			t.angular_velocity = UP.cross(way) * v * 4.0
			game.kicked(t, v)


## Something swings open right before it: one step back.
func shove(way: Vector3, v: float) -> void:
	velocity += way * v


func knock(from: Vector3, push: float, secs: float) -> void:
	var away := global_position - from
	away.y = 0.0
	velocity = away.normalized() * push + UP * 2.0
	stun = secs
	shake = 1.0
	for side in ["left", "right"]:
		if get(side):
			let_go(side, away.normalized() * push * 0.5 + UP * 2.0)


# ---- the battery ------------------------------------------------------------------------------------------------------------
func _power(d: float) -> void:
	var v := Vector2(velocity.x, velocity.z).length() / RUN
	if loading:
		battery = minf(1.0, battery + 0.3 * d)
	else:
		battery -= d * (0.55 + 0.6 * v + (0.25 if heavy() else 0.0)) / game.lasts
	if battery <= 0.0:
		battery = 0.0
		game.lose(1.0, "the battery ran out")


# ---- hands --------------------------------------------------------------------------------------------------------------------
func rest(side: float) -> Transform3D:
	var t := Basis.from_euler(Vector3(0.72 * tilt, view, 0))
	var sway := 0.007 * sin(beat + side) * minf(1.0, velocity.length())
	return Transform3D(t, eye() + t * Vector3(0.24 * side, -0.31 + sway, -0.5))


func _hands(d: float) -> void:
	if ticks % 2 == 0:
		_aim()
	if stun <= 0.0:
		if Input.is_action_just_pressed("x") and is_instance_valid(handle):
			var who := handle
			var free := "right" if right == null else "left" if left == null else ""
			if free and going[free].is_empty():
				going[free] = {"t": 0.0, "do": "use", "node": null, "at": who.point()}
			who.use(self)
			_aim()
		_strike(d)
	var low := 0.0
	for side: String in ["left", "right"]:
		var g: Dictionary = going[side]
		var t: Things.Item = get(side)
		if g.is_empty() and stun <= 0.0 and Input.is_action_just_pressed("zl" if side == "left" else "zr"):
			_begin(side, t)
			g = going[side]
		var pose := rest(-1.0 if side == "left" else 1.0)
		if g:
			g.t += d / 0.2
			if is_instance_valid(g.node) and g.do == "take":
				g.at = g.node.middle()
			var k := smoothstep(0.0, 1.0, g.t if g.t < 1.0 else 2.0 - g.t)
			pose.origin = pose.origin.lerp(g.at, k * 0.93)
			low = maxf(low, clampf(1.0 - (g.at.y - global_position.y), 0.0, 1.0) * k)
			if g.t >= 1.0 and not g.get("done", false):
				g.done = true
				_arrive(side, g)
				t = get(side)
			if g.t >= 2.0:
				going[side] = {}
		elif pull > 0.0 and t and (side == "right" or right == null):
			pose.origin += turned() * Vector3(0.05, 0.22, 0.2) * minf(1.0, pull / 0.42)
		elif stroke > 0.0 and t and t.kind == "broom":
			var k := sin(stroke / 0.4 * PI)
			pose.origin += turned() * Vector3(-0.35 * cos(stroke / 0.4 * PI) * (1 if side == "right" else -1), -0.1 * k, -0.25 * k)
		hands.arms[side].pose = pose
		hands.arms[side].grip = move_toward(hands.arms[side].grip, 1.0 if t else 0.2 if g else 0.0, 7.0 * d)
	dip = lerpf(dip, 0.42 * low, 1.0 - exp(-14.0 * d))
	_carry()


## What is held goes with the hands.
func _carry() -> void:
	var t := Basis(UP, view)
	if heavy():
		var p := rest(0.0)
		for e in [["left", -1.0], ["right", 1.0]]:
			hands.arms[e[0]].pose = Transform3D(p.basis, eye() + t * Vector3(0.21 * e[1], -0.5, -0.46))
		left.global_transform = Transform3D(t, eye() + t * Vector3(0, -0.52 - left.size.y * 0.5, -0.3 - left.size.z * 0.5))
		return
	for side: String in ["left", "right"]:
		var n: Things.Item = get(side)
		if n == null:
			continue
		var pose: Transform3D = hands.arms[side].pose
		var x := -1.0 if side == "left" else 1.0
		if n.kind == "broom":
			var lean := Basis.from_euler(Vector3(0.55 * tilt - 0.35, view, -0.18 * x))
			n.global_transform = Transform3D(lean, pose.origin - lean.y * 0.95 + lean.z * -0.05)
		elif n.kind == "garment":
			var out := t * Basis(Vector3.RIGHT, 0.62 + 0.03 * sin(clock * 2.3 + x))  # held out, so that one sees what it is
			n.global_transform = Transform3D(out, pose.origin - out.y * n.size.y + t * Vector3(0, 0.03, -0.06))
		else:
			var back := n.size.z * 0.5 * (0.6 if n.size.z < 0.3 else 0.8)
			n.global_transform = Transform3D(t * (Basis(Vector3.RIGHT, 0.25) if n.size.y < 0.06 else Basis()), pose.origin + pose.basis * Vector3(0.0, 0.0, -0.09 - back * 0.6) + UP * (0.01 - n.size.y * (0.0 if n.size.y < 0.1 else 0.45)))


func _begin(side: String, t: Things.Item) -> void:
	if t == null:
		if grab == null:
			return
		if grab.heavy and (left or right):
			say("That needs both hands")
			return
		going[side] = {"t": 0.0, "do": "take", "node": grab, "at": grab.middle()}
	elif is_instance_valid(place) and place.takes(t):
		going[side] = {"t": 0.0, "do": "put", "node": place, "at": place.point()}
	elif down_at != Vector3.INF:
		going[side] = {"t": 0.0, "do": "down", "node": null, "at": down_at}
	elif clock > told:  # not at every press
		told = clock + 15.0
		say("Look at the floor or a table to set it down")


func _arrive(side: String, g: Dictionary) -> void:
	var t: Things.Item = get(side)
	match g.do:
		"take":
			var n = g.node
			if t == null and is_instance_valid(n) and n.free_to_take() and n.middle().distance_to(eye()) < 2.3:
				n = game.instead(n)
				if n.heavy:
					if left or right:
						return
					left = n
					right = n
					n.held = "both"
				else:
					set(side, n)
					n.held = side
				n.rest(true)
				game.taken(n)
		"put":
			if t and is_instance_valid(g.node):
				if g.node.put(t, self):
					_empty(t)
					game.put_in(t, g.node)
		"down":
			if t:
				_empty(t)
				t.global_transform = Transform3D(Basis(UP, view), g.at)
				t.rest(false)
				t.linear_velocity = Vector3.ZERO
				t.angular_velocity = Vector3.ZERO
				t.fast = 0.0
				game.let_down(t)


func _empty(t: Things.Item) -> void:
	t.held = ""
	if left == t:
		left = null
	if right == t:
		right = null


func let_go(side: String, v: Vector3) -> void:
	var t: Things.Item = get(side)
	if t == null:
		return
	_empty(t)
	t.rest(false)
	t.global_position = eye() + forward() * 0.45 - UP * 0.45
	t.linear_velocity = v
	t.angular_velocity = Vector3(2.0, 1.0, 3.0) * 0.6
	t.sleeping = false
	game.fell(t)


## b swings the broom at once. Anything else is thrown: hold b, the arm goes back, let go. The longer, the farther.
func _strike(d: float) -> void:
	for side: String in ["right", "left"]:
		var t: Things.Item = get(side)
		if t == null or going[side]:
			continue
		if t.kind == "broom":
			if stroke <= 0.0 and Input.is_action_just_pressed("b"):
				stroke = 0.4
				game.stroke(self)
			return
	if Input.is_action_pressed("b") and (left or right):
		pull = minf(1.0, pull + d)
		return
	var force := pull
	pull = 0.0
	if force < 0.42:
		return
	for side: String in ["right", "left"]:
		var t: Things.Item = get(side)
		if t and going[side].is_empty():
			var f := turned() * Vector3(0, 0.12, -1).normalized()
			_empty(t)
			t.rest(false)
			t.global_position = eye() + f * 0.5 - UP * 0.15
			t.linear_velocity = f * (3.0 if t.heavy else lerpf(4.5, 9.0, force)) + UP * 1.2 + Vector3(velocity.x, 0, velocity.z) * 0.6
			t.angular_velocity = Vector3(3, 2, 1)
			t.sleeping = false
			game.thrown(t)
			return


## Where a thing would be set down: the top or the floor one looks at, within reach of the arm.
func _spot_before() -> Vector3:
	var space := get_world_3d().direct_space_state
	var e := eye()
	var q := PhysicsRayQueryParameters3D.create(e, e + turned() * Vector3(0, 0, -1.95), 1)
	var hit := space.intersect_ray(q)
	if hit and hit.normal.y > 0.7 and hit.position.y < e.y - 0.1:
		return hit.position + UP * 0.012
	return Vector3.INF


# ---- what one looks at --------------------------------------------------------------------------------------------------------------
func _cost(p: Vector3, more := 0.0) -> float:
	var to := p - eye()
	var flat := Vector2(to.x, to.z).length()
	if flat > REACH + more or to.y > 1.0 or to.y < -1.7:
		return INF
	var off := absf(wrapf(atan2(-to.x, -to.z) - view, -PI, PI)) if flat > 0.2 else 0.0
	if off > 0.95:
		return INF
	return off * 1.1 + absf(atan2(to.y, maxf(flat, 0.05)) - tilt) * 0.55 + flat * 0.45


func _clear(p: Vector3) -> bool:
	var q := PhysicsRayQueryParameters3D.create(eye(), p, 128)
	return get_world_3d().direct_space_state.intersect_ray(q).is_empty()


func _aim() -> void:
	grab = null
	place = null
	handle = null
	var p := global_position
	down_at = _spot_before() if left or right else Vector3.INF
	if left == null or right == null:
		var least := INF
		for t: Things.Item in game.loose_near(p, 2.0):
			var c := _cost(t.middle(), 0.1)
			if c < least and _clear(t.middle()):
				least = c
				grab = t
	var least_place := INF
	var least_use := INF
	for f in game.uses:
		var at: Vector3 = f.global_position
		if absf(at.x - p.x) > 3.0 or absf(at.z - p.z) > 3.0 or absf(at.y - p.y) > 2.2:
			continue
		at = f.point()
		var c := _cost(at, 0.12 + (f.more if "more" in f else 0.0))
		if c == INF:
			continue
		if c < least_place and (right and f.takes(right) or left and f.takes(left)):
			least_place = c
			place = f
		if c < least_use and f.hint(self) != "":
			least_use = c
			handle = f
