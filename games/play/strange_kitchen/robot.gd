extends CharacterBody3D
## The player: a household robot as tall as a person, seen out of its own head. It walks with some weight, looks around, bends down to low
## things by itself, and has two hands, each with a button of its own. What is in the middle of the view and within reach is what a press acts on.

const Place := preload("res://play/strange_kitchen/place.gd")
const UP := Vector3.UP
const TALL := 1.62
const EYE := 1.5
const REACH := 1.36
const CONE := 0.44  # radians from the middle of the view
const FAT := 0.25

var game: Node3D
var view := 0.0
var view_up := -0.12
var turning := Vector2.ZERO
var bend := 0.0
var left: RigidBody3D
var right: RigidBody3D
var arm := {
	"left": {"do": "", "t": 0.0, "node": null, "at": Vector3.ZERO, "pose": Transform3D(), "grip": 0.0, "go": 0.0, "spin": 0.0},
	"right": {"do": "", "t": 0.0, "node": null, "at": Vector3.ZERO, "pose": Transform3D(), "grip": 0.0, "go": 0.0, "spin": 0.0},
}
var pick := {"take": null, "use": null, "work": null, "verb": {}, "tool": "", "put": null, "left": null, "right": null}
var pin: Object  # what the eyes are locked on
var ease := 0.0
var eyed := []  # what the eyes have been locked on already
var eyed_at := 0
var cam: Camera3D
var ticks := 0
var bumped := 0.0
var slick := 0.0  # seconds on something slippery
var steps := 0.0
var stop := false  # reading
var held_a := 0.0  # a finger may slip off the button for a moment
var hurry := false
var wall := Vector3.ZERO  # the way out of the wall one touches
var touch := 0.0
var was := Vector3.ZERO
var skid := 0.0
var bal := {"left": {"p": Vector3.ZERO, "v": Vector3.ZERO, "slip": Vector2.ZERO, "sv": Vector2.ZERO}, "right": {"p": Vector3.ZERO, "v": Vector3.ZERO, "slip": Vector2.ZERO, "sv": Vector2.ZERO}}
# what kit/hero_arms.gd wants to know
var s := {"hands": "robot", "tall": TALL}
var look := {"hidden": true}
var mode := "ground"
var hands := {"arms": arm}
var tall := TALL


func _ready() -> void:
	name = "Robot"
	collision_layer = 2
	collision_mask = 1 | 4 | 32
	floor_max_angle = deg_to_rad(48)
	floor_snap_length = 0.25
	var c := CollisionShape3D.new()
	var q := CapsuleShape3D.new()
	q.radius = FAT
	q.height = TALL
	c.shape = q
	c.position.y = 0.5 * TALL
	add_child(c)
	cam = Camera3D.new()
	cam.fov = 72.0
	cam.near = 0.04
	cam.far = 120.0
	game.add_child(cam)
	cam.current = true
	Yard.me = self
	Yard.tall = TALL
	_eyes(0.0)
	for side in ["left", "right"]:
		arm[side].pose = _easy(side)


func eye() -> Vector3:
	return global_position + UP * (EYE - bend)


func aim() -> Vector3:
	return Basis.from_euler(Vector3(view_up, view, 0)) * Vector3.FORWARD


func ahead() -> Vector3:
	return Vector3(-sin(view), 0, -cos(view))


func held(side: String) -> RigidBody3D:
	return left if side == "left" else right


func has(kind: String) -> String:  # which hand has one of these
	if right and right.kind == kind:
		return "right"
	if left and left.kind == kind:
		return "left"
	return ""


func free_hand() -> String:
	if right == null and arm.right.do == "":
		return "right"
	if left == null and arm.left.do == "":
		return "left"
	return ""


func busy() -> bool:
	return arm.left.do != "" or arm.right.do != ""


func put_at(at: Vector3, yaw: float) -> void:
	global_position = at
	velocity = Vector3.ZERO
	view = yaw
	view_up = -0.12
	turning = Vector2.ZERO
	reset_physics_interpolation()


# ---- each step -------------------------------------------------------------------------------------------------------
func tick(d: float) -> void:
	ticks += 1
	bumped = maxf(0.0, bumped - d)
	_look(d)
	_walk(d)
	_eyes(d)
	if ticks % 3 == 0:
		_see()
	if not stop:
		_buttons(d)
	_arms(d)
	_balance(d)


func _look(d: float) -> void:
	var l := Input.get_vector("look_left", "look_right", "look_up", "look_down") if not stop else Vector2.ZERO
	if l.length() > 0.25:
		ease = 0.0
	var to := l * lerpf(0.5, 1.0, l.length()) * Vector2(2.7, 2.1)
	turning = turning.lerp(to, 1.0 - exp(-13.0 * d))
	view = wrapf(view - turning.x * d, -PI, PI)
	view_up = clampf(view_up - turning.y * d, -1.25, 0.9)
	if ease > 0.0 and is_instance_valid(pin):  # the eyes go to what they were told to look at
		ease -= d
		var to_it: Vector3 = _point(pin) - eye()
		view = lerp_angle(view, atan2(-to_it.x, -to_it.z), 1.0 - exp(-10.0 * d))
		view_up = lerpf(view_up, asin(clampf(to_it.normalized().y, -1, 1)), 1.0 - exp(-10.0 * d))


func _walk(d: float) -> void:
	var p := Input.get_vector("left", "right", "forward", "back") if not stop else Vector2.ZERO
	hurry = Input.is_action_pressed("r") and p.length() > 0.5
	var pace := (2.75 if hurry else 1.75) * p.length()
	if bend > 0.25:
		pace = minf(pace, 1.0)
	var want := Vector3(p.x, 0, p.y).rotated(UP, view).normalized() * pace
	if wall != Vector3.ZERO and want.dot(wall) < 0.0:  # along the furniture instead of into it
		var by := want - wall * want.dot(wall)
		want = by.normalized() * lerpf(by.length(), pace, 0.55) if by.length() > 0.05 * pace else Vector3.ZERO
	var flat := Vector3(velocity.x, 0, velocity.z)
	var hold := 5.2 if want.length() > 0.05 and want.dot(flat) >= 0.0 else 7.5
	if slick > 0.0:
		slick -= d
		hold = 0.9
	if want.dot(flat) < -0.2 and flat.length() > 1.9:  # turning round at full speed: the feet slide on
		hold *= 0.45
		skid += d
		if skid > 0.12:
			Yard.did("skid")
			skid = -1.0
	else:
		skid = minf(0.0, skid + d)
	flat = flat.move_toward(want, hold * d)
	velocity = Vector3(flat.x, velocity.y - 24.0 * d if not is_on_floor() else -0.6, flat.z)
	var before := flat
	move_and_slide()
	touch -= d
	if touch <= 0.0:
		wall = Vector3.ZERO
	var met := {}
	for i in get_slide_collision_count():
		var c := get_slide_collision(i)
		for j in c.get_collision_count():
			var n := c.get_normal(j)
			var b := c.get_collider(j)
			if n.y > 0.6 or b == null or met.has(b) and not b is StaticBody3D:
				continue
			met[b] = true
			var hit := -before.dot(n)
			if b is RigidBody3D and not b.freeze:
				b.sleeping = false
				var way := Vector3(-n.x, 0, -n.z).normalized()
				var push := minf(maxf(hit, 0.3), 1.6)
				b.linear_velocity = Vector3(way.x * push, b.linear_velocity.y, way.z * push)
				game.pushed(b, hit)
				continue
			if b.has_method("nudged") and want.length() > 0.3:  # the living give way after a moment
				b.nudged(d, self)
			if want.dot(n) < 0.0 or wall == Vector3.ZERO:
				wall = Vector3(n.x, 0, n.z).normalized()
				touch = 0.12
			if hit > 0.25 and bumped <= 0.0:
				game.bump(b, hit, c.get_position(j))
	rotation.y = view
	steps += Vector2(velocity.x, velocity.z).length() * d


func _eyes(d: float) -> void:
	var to := 0.0
	var f = null
	for k in ["work", "take", "use", "put"]:
		if pick[k] != null and is_instance_valid(pick[k]):
			f = pick[k]
			break
	if f != null and _point(f).y < global_position.y + 0.68 and view_up < -0.35:
		to = 0.52
	elif view_up < -1.0:
		to = 0.3
	bend = move_toward(bend, to, 1.5 * d)
	var v := Vector2(velocity.x, velocity.z).length()
	var bob := sin(steps * 4.4) * 0.007 * minf(v, 2.5)
	var sway := cos(steps * 2.2) * 0.005 * minf(v, 2.5)
	cam.global_transform = Transform3D(Basis.from_euler(Vector3(view_up, view, sway * 0.35)), eye() + UP * bob + Basis(UP, view).x * sway)


# ---- what is before the eyes --------------------------------------------------------------------------------------------
func _point(n: Object) -> Vector3:
	if n.has_method("point"):
		return n.point()
	if n.has_method("middle"):
		return n.middle()
	return n.global_position


## How far from the middle of the view, smaller is better; INF when it cannot be reached.
func off(p: Vector3, big := 0.05, far := REACH) -> float:
	var to := p - eye()
	var l := to.length()
	if l > far:
		if p.y > global_position.y + 0.8:
			return INF
		l = Vector3(to.x, minf(0.0, to.y + 0.52 - bend), to.z).length()  # for low things the body bends down
		if l > far:
			return INF
		l = to.length()
	if l < 0.05:
		return 0.0
	var a := acos(clampf(to.dot(aim()) / l, -1.0, 1.0)) - 0.6 * atan2(big, l)
	return a + 0.1 * l if a < CONE else INF


func clear_to(p: Vector3, slack := 0.2) -> bool:
	var q := PhysicsRayQueryParameters3D.create(eye(), p, 1)
	var hit := get_world_3d().direct_space_state.intersect_ray(q)
	return hit.is_empty() or hit.position.distance_to(p) < slack


func _see() -> void:
	var e := eye()
	if pin != null and (not is_instance_valid(pin) or off(_point(pin), 0.1) == INF):
		pin = null
	# things to take
	var best: Node3D = null
	var least := INF
	for t in game.things:
		if t.hand != "" or not t.visible or t.global_position.distance_squared_to(e) > 3.4:
			continue
		if t.home and t.home.open < 0.55:
			continue
		var o := off(t.middle(), 0.5 * maxf(t.size.x, t.size.y))
		if t == pin:
			o -= 1.0
		if o < least and clear_to(t.middle(), 0.62 if t.home else 0.35 if t.place else 0.16):
			least = o
			best = t
	pick.take = best
	# things to use
	var other: Node3D = null
	least = INF
	for c in game.uses:
		var p: Vector3 = c.point()
		if p.distance_squared_to(e) > 3.6 or c.verb() == "":
			continue
		var o := off(p, c.size_of(), 1.5)
		if c == pin:
			o -= 1.0
		elif c == game.gear.note and game.read:
			o += 0.3
		if o < least and clear_to(p, 0.3):
			least = o
			other = c
	pick.use = other
	# what the tool in a hand can do here
	pick.work = null
	pick.verb = {}
	pick.tool = ""
	least = INF
	for side in ["right", "left"]:
		var tool := held(side)
		if tool == null:
			continue
		for v in game.vessels:
			if v == tool or not is_instance_valid(v):
				continue
			var p := _point(v)
			if p.distance_squared_to(e) > 3.4:
				continue
			var o := off(p, 0.12, 1.45)
			if o >= least:
				continue
			var w: Dictionary = game.can_work(tool, v)
			if w.get("later", false):  # the other hand first, when it holds what comes before this
				o += 0.3
			if w and o < least and clear_to(p, 0.25):
				least = o
				pick.work = v
				pick.verb = w
				pick.tool = side
	# where a thing belongs
	pick.put = null
	var nearest := INF
	for side in ["right", "left"]:
		pick[side] = null
		var tool := held(side)
		if tool == null:
			continue
		least = INF
		for p in game.places:
			if p.global_position.distance_squared_to(e) > 2.4 or not p.fits(tool) or p.holds:
				continue
			var o := off(p.global_position, p.wide, 1.5)
			if o < least and clear_to(p.global_position + UP * 0.03, 0.25):
				least = o
				pick[side] = p
		if least < nearest:
			nearest = least
			pick.put = pick[side]


## The next thing to lock the eyes on: what can be taken or used here, from the middle outwards.
func _next() -> void:
	var all := []
	for t in game.things:
		if t.hand == "" and t.visible and t.global_position.distance_squared_to(eye()) < 3.4 and not (t.home and t.home.open < 0.55):
			var o := off(t.middle(), 0.5 * maxf(t.size.x, t.size.y))
			if o < INF:
				all.append([o, t])
	for c in game.uses:
		if c.point().distance_squared_to(eye()) < 3.6 and c.verb() != "":
			var o := off(c.point(), c.size_of(), 1.5)
			if o < INF:
				all.append([o, c])
	if all.is_empty():
		pin = null
		return
	all.sort_custom(func(a, b): return a[0] < b[0])
	if eyed_at < ticks - 150:
		eyed.clear()
	eyed_at = ticks
	var new := all.filter(func(q): return not q[1] in eyed)  # one after the other, from the middle outwards
	if new.is_empty():
		eyed.clear()
		new = all
	pin = new[0][1]
	eyed.append(pin)
	ease = 0.35
	Yard.did("lock on")


# ---- the hands ------------------------------------------------------------------------------------------------------------
func _buttons(_d: float) -> void:
	for side in ["left", "right"]:
		if Input.is_action_just_pressed("zl" if side == "left" else "zr") and arm[side].do == "":
			_hand(side)
	if Input.is_action_just_pressed("x"):
		var h := free_hand()
		if is_instance_valid(pick.use) and pick.use:
			if h == "":
				if not busy():
					game.tell("Both hands are full")
			elif not (arm.left.do == "use" and arm.left.node == pick.use or arm.right.do == "use" and arm.right.node == pick.use):
				_send(h, "use", pick.use, _point(pick.use))
	if Input.is_action_just_pressed("a") and is_instance_valid(pick.work) and pick.work and arm[pick.tool].do == "":
		_send(pick.tool, "work", pick.work, _point(pick.work))
		arm[pick.tool].verb = pick.verb
		arm[pick.tool].left = pick.verb.get("secs", 0.5)
		arm[pick.tool].done = false
	if Input.is_action_just_pressed("b"):
		var h := "right" if right else "left" if left else ""
		if h == "":
			game.clap()
		elif arm[h].do == "":
			var t := held(h)
			let_go(h, aim() * 4.2 + UP * 1.6 + velocity * 0.5)
			Yard.did("throw")
			game.tossed(t)
	if Input.is_action_just_pressed("l"):
		_next()


func _send(side: String, what: String, node, at: Vector3) -> void:
	var a: Dictionary = arm[side]
	a.do = what
	a.came = false
	a.t = 0.0
	a.node = node
	a.at = at
	a.go = 0.0


func _hand(side: String) -> void:
	var t := held(side)
	if t == null:
		if is_instance_valid(pick.take) and pick.take:
			_send(side, "take", pick.take, pick.take.middle())
		return
	var p = pick[side]  # where it belongs, or on what one looks at
	if is_instance_valid(p) and p != null and p.fits(t) and p.holds == null:
		_send(side, "put", p, p.global_position)
		return
	var at := surface(t)
	if at == Vector3.INF:
		game.tell("No room for it there")
		return
	_send(side, "put", null, at)


## Where the thing would stand if it were put down now: the free flat place within reach that is nearest to what one looks at.
func surface(t: RigidBody3D) -> Vector3:
	var space := get_world_3d().direct_space_state
	var e := eye()
	var f := aim()
	var room: String = game.house.room_of(global_position + UP * 0.05)
	var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(e, e + f * 1.5, 1 | 32))
	var tries := []
	if hit and hit.normal.y > 0.8:
		tries.append(hit.position)
	elif hit:
		tries.append(hit.position + ahead() * 0.2)
		tries.append(hit.position + ahead() * 0.32)
		tries.append(hit.position - ahead() * 0.2)
	else:
		tries.append(e + f * 1.05)
		tries.append(e + f * 0.75)
	for ring: float in [0.0, 0.12, 0.2, 0.3, 0.42, 0.56, 0.7]:
		for p: Vector3 in tries:
			for k in (1 if ring == 0.0 else 8 if ring < 0.25 else 14):
				var a: float = view + (k + 0.5 * float(ring > 0.25)) * TAU / (8.0 if ring < 0.25 else 14.0)
				var from := Vector3(p.x + cos(a) * ring, maxf(p.y + 0.5, minf(e.y, global_position.y + 1.2)), p.z + sin(a) * ring)
				if from.distance_to(e) > 1.75:
					continue
				var under := space.intersect_ray(PhysicsRayQueryParameters3D.create(from, from - UP * 1.4, 1 | 32))
				if under.is_empty() or under.normal.y < 0.9 or under.position.distance_to(e) > 1.62 or absf(under.position.y - p.y) > 0.45:
					continue
				if room == "kitchen" and under.position.y > game.house.rooms.kitchen.y + 0.93:  # not on top of the toaster
					continue
				if game.house.room_of(under.position + UP * 0.05) != room or not clear_to(under.position + UP * 0.5 * t.size.y, 0.12):  # never where no hand gets at it again
					continue
				if room_at(under.position, t):
					return under.position
	return Vector3.INF


## Is there room for this thing on this spot?
func room_at(p: Vector3, t: RigidBody3D) -> bool:
	var at: Vector3 = game.stove.global_transform.affine_inverse() * p  # nothing is put down on the burners
	if at.y > 0.7 and at.x > -0.02 and at.x < game.stove.wide + 0.02 and at.z > -0.1 and at.z < 0.75:
		return false
	var ball := CylinderShape3D.new()
	ball.radius = 0.42 * maxf(t.size.x, minf(t.size.z, t.size.x * 1.3))
	ball.height = maxf(0.03, t.size.y - 0.01)
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = ball
	q.collision_mask = 1 | 4 | 8 | 32
	q.transform = Transform3D(Basis(), p + UP * (0.5 * ball.height + 0.012))
	q.exclude = [get_rid()]
	return get_world_3d().direct_space_state.intersect_shape(q, 1).is_empty()


## Where a hand rests, seen from the eyes.
func _easy(side: String) -> Transform3D:
	var x := -1.0 if side == "left" else 1.0
	var turn := Basis.from_euler(Vector3(0.62 * view_up, view, 0))
	var v := Vector2(velocity.x, velocity.z).length()
	var swing := Vector3(0, 0.008 * sin(steps * 4.4 + x), 0.012 * sin(steps * 2.2) * x) * minf(v, 2.0)
	return Transform3D(turn, eye() + turn * (Vector3(0.235 * x, -0.315, -0.47) + swing))


func _arms(d: float) -> void:
	for side in ["left", "right"]:
		var a: Dictionary = arm[side]
		var rest := _easy(side)
		var to := rest
		var t := held(side)
		if a.do != "":
			var live: bool = a.node == null or is_instance_valid(a.node)
			match a.do:
				"work":
					if live and a.node:
						a.at = _point(a.node)
					var far: bool = not live or a.at.distance_to(eye()) > 1.62 or t == null
					held_a = 0.25 if Input.is_action_pressed("a") else held_a - d
					var on: bool = held_a > 0.0 and a.verb.get("hold", false) and not stop
					if a.t < 1.0:
						a.go = minf(1.0, a.go + d / 0.2)
						if a.go >= 1.0:
							a.t = 1.0
							if not far:
								game.work_begin(t, a.node, a.verb)
						elif far:
							a.t = 1.0
							a.left = 0.0
					elif not far and (a.left > 0.0 or on):
						a.left -= d
						a.spin += d
						if game.work(t, a.node, a.verb, d) == false:
							a.left = 0.0
							a.verb = {}
					else:
						a.go -= d / 0.2
						if a.go <= 0.0:
							a.go = 0.0
							a.do = ""
				_:
					a.t += d / (0.26 if a.do != "use" else 0.2)
					if a.t >= 1.0 and not a.get("came", false):
						a.came = true
						_arrive(side, a, live)
						t = held(side)
					a.go = clampf(a.t if a.t < 1.0 else 2.0 - a.t, 0.0, 1.0)
					if a.t >= 2.0:
						a.do = ""
						a.came = false
						a.go = 0.0
			var k := smoothstep(0.0, 1.0, a.go)
			var goal: Vector3 = a.at
			if live and a.node != null and a.do in ["take", "use"]:
				goal = _point(a.node)
			var turn := rest.basis
			if t != null:
				goal += _over(t, a)
				if a.do == "work":
					turn = rest.basis.slerp(Basis(UP, view) * _tilt(t, a), k)
			to = Transform3D(turn, rest.origin.lerp(goal, k))
		a.pose = to
		a.grip = move_toward(a.grip, 1.0 if t != null else (0.3 if a.do != "" else 0.0), 6.0 * d)
		if t != null:
			_carry(t, to, a)


## Where the hand goes so that what it holds comes to the right place.
func _over(t: RigidBody3D, a: Dictionary) -> Vector3:
	var back := Basis(UP, view)
	if a.do == "put":
		return back * Vector3(0, _lift(t), t.tail)
	if a.do != "work":
		return Vector3.ZERO
	var w: String = a.verb.get("verb", "")
	var c := Vector3(cos(a.spin * 9.0), 0, sin(a.spin * 9.0))
	match w:
		"beat", "stir":
			return Vector3(c.x * 0.045, 0.2, c.z * 0.045) + back * Vector3(0, 0, 0.07)
		"pour", "pour the milk", "pour flour in", "fill":
			return Vector3(0, 0.23, 0) + back * Vector3(0.06, 0, 0.12)
		"salt", "sprinkle":
			return Vector3(0, 0.24 + 0.025 * absf(sin(a.spin * 14.0)), 0) + back * Vector3(0.0, 0, 0.03)
		"fold", "flip":
			return Vector3(0, 0.12 + 0.07 * sin(minf(a.spin, 1.0) * PI), 0) + back * Vector3(0, 0, 0.16 - 0.1 * minf(a.spin, 1.0))
		"slide onto the plate":
			return Vector3(0, 0.14, 0) + back * Vector3(0.02, 0, t.tail + 0.05)
		"crack":
			return Vector3(0, 0.16, 0) + back * Vector3(0.13, 0, 0.1)
	return Vector3(0, 0.17, 0) + back * Vector3(0, 0, 0.08)


func _tilt(t: RigidBody3D, a: Dictionary) -> Basis:
	var w: String = a.verb.get("verb", "")
	match w:
		"beat": return Basis.from_euler(Vector3(-0.95 + 0.12 * sin(a.spin * 9.0), 0, 0.14 * cos(a.spin * 9.0)))
		"stir": return Basis.from_euler(Vector3(-0.7, 0.2 * sin(a.spin * 9.0), 0))
		"fold", "flip": return Basis.from_euler(Vector3(-0.25 + 0.6 * sin(minf(a.spin, 1.0) * PI), 0, 0))
		"pour", "pour the milk", "pour flour in", "fill": return Basis.from_euler(Vector3(-1.25 if t.hold != "under" else -1.05, 0, 0))
		"salt": return Basis.from_euler(Vector3(-2.3, 0, 0))
		"sprinkle": return Basis.from_euler(Vector3(-0.5, 0, 0.3 * sin(a.spin * 14.0)))
		"slide onto the plate": return Basis.from_euler(Vector3(-0.62, 0, 0))
	return Basis()


func _lift(t: RigidBody3D) -> float:
	match t.hold:
		"side": return minf(0.5 * t.size.y, 0.07) if t.kind != "pan" else 0.06
		"under": return 0.35 * t.size.y
		"stick": return 0.03
	return t.size.y + 0.02


func _carry(t: RigidBody3D, hand: Transform3D, a: Dictionary) -> void:
	var turn := hand.basis if a.do == "work" else Basis(UP, view)
	if t.hold == "stick" and a.do != "work":
		turn = turn * Basis.from_euler(Vector3(0.45, 0, 0))
	var o := Vector3(0, -_lift(t), -t.tail)
	t.global_transform = Transform3D(turn, hand.origin + turn * o)


func _arrive(side: String, a: Dictionary, live: bool) -> void:
	match a.do:
		"take":
			if live and a.node and a.node.hand == "" and held(side) == null and a.node.middle().distance_to(eye()) < 1.7:
				grasp(side, a.node)
		"put":
			var t := held(side)
			if t:
				_drop_from(side)
				if a.node and a.node.fits(t):
					var yaw: float = a.node.global_rotation.y
					t.rest(a.node.global_position, yaw if t.kind in ["pan", "pot", "plate", "cup"] else view, true)
					t.place = a.node
					a.node.holds = t
				else:
					t.rest(a.at, view, false)
				Yard.did("put down")
				game.placed(t, a.node)
		"use":
			if live and a.node:
				a.node.use(self)
				game.used(a.node)


func grasp(side: String, t: RigidBody3D) -> void:
	if t.home:
		t.home.take_out(t)
	if t.place:
		t.place.holds = null
		t.place = null
	t.freeze = true
	t.collision_layer = 0
	t.collision_mask = 0
	t.hand = side
	t.by = self
	if side == "left":
		left = t
	else:
		right = t
	bal[side].slip = Vector2.ZERO
	bal[side].sv = Vector2.ZERO
	bal[side].p = t.global_position
	bal[side].v = velocity
	game.taken(t)


func _drop_from(side: String) -> RigidBody3D:
	var t := held(side)
	if side == "left":
		left = null
	else:
		right = null
	t.hand = ""
	t.by = null
	t.collision_layer = 8
	t.collision_mask = 1 | 2 | 8 | 32
	return t


## It falls or flies out of the hand.
func let_go(side: String, v: Vector3) -> void:
	var t := held(side)
	if t == null:
		return
	_drop_from(side)
	t.collision_mask = 1 | 8 | 32
	t.global_transform.basis = Basis(UP, view)
	t.loose()
	t.linear_velocity = v
	t.angular_velocity = Vector3(1.5, 0.6, -1.2)
	arm[side].do = ""


## What lies on a carried plate slides, what is in a cup slops over, when the body starts, stops or turns too sharply.
func _balance(d: float) -> void:
	for side in ["left", "right"]:
		var t := held(side)
		if t == null:
			continue
		var b: Dictionary = bal[side]
		var v: Vector3 = (t.global_position - b.p) / d
		b.p = t.global_position
		if arm[side].do != "":
			b.v = v
			b.slip = b.slip.lerp(Vector2.ZERO, 0.1)
			continue
		var acc: Vector3 = (v - b.v) * 9.0
		b.v = b.v.lerp(v, 1.0 - exp(-9.0 * d))
		if not (t.kind == "plate" and t.food.get("dish", "") != "" or t.kind == "cup" and t.food.get("full", 0.0) > 0.05):
			continue
		var l := acc.rotated(UP, -view)
		var stiff: float = lerpf(240.0, 85.0, Yard.hard)
		b.sv += (-Vector2(l.x, l.z).limit_length(12.0) - b.slip * stiff - b.sv * 11.0) * d
		b.slip += b.sv * d
		t.food.slip = b.slip
		if b.slip.length() > (0.072 if t.kind == "plate" else 0.05):
			game.slopped(t, side)
			b.slip *= 0.3
			b.sv = Vector2.ZERO
