extends RefCounted
## Picking up, carrying, throwing, putting down and using things, for a body made with hero.gd (hero.hands).
##
## SEEN FROM OUTSIDE (the setting "hands" is ""): the use button takes the nearest thing of group "carry" in front, or uses the nearest
## thing of group "use" (calls use(hero)); pressed again it puts the thing down in front, on the floor, a table or a plate. The throw
## button throws it. A thrown thing hurts what it hits (setting "throw_hurts", a share of full health).   READ hero.hands.holds
##
## FIRST PERSON ("hands": "robot" or "human"): two hands, each with its own button (left zl, right zr). Look at a thing within arm's reach
## and press: that hand reaches out and grasps it. Press again: it puts it where one looks, upright, on the shelf, table or floor; with
## nothing there it lets go. The use button opens and switches things of group "use" with a free hand.
## READ hero.hands.left / .right (what each holds), hero.hands.sees = {"node", "kind": "carry" "use" "place", "at"} what the next press would
## do ({} nothing in reach): show it on the screen as a real game does.
## A thing may have  picked(by)  dropped(by)  thrown(by, velocity). A thing of group "use" that has  take(by, thing) -> bool  is offered what is held first.

var h: CharacterBody3D
var holds: Node3D  # from outside: what it carries. In first person: the right hand's thing or the left one's
var left: Node3D
var right: Node3D
var sees := {}
var arms := {"left": {"t": 0.0, "do": "", "pose": Transform3D(), "grip": 0.0}, "right": {"t": 0.0, "do": "", "pose": Transform3D(), "grip": 0.0}}
var _kept := {}  # instance id -> how the thing was before
var _in := 0.0
var _flying := []
var _start := Vector3.ZERO
const REACH_TIME := 0.32


func _init(hero: CharacterBody3D) -> void:
	h = hero


func slows() -> float:
	if holds and h.s.hands == "":
		return 0.45 if holds.has_meta("heavy") else 0.8
	return 1.0


## A hard hit makes it lose what it carries.
func jolt(push: float) -> void:
	if push < 5.0 and h.s.hands == "" or push < 50.0 and h.s.hands != "":
		return
	for t in [holds, left, right]:
		if is_instance_valid(t) and _kept.has(t.get_instance_id()):
			_free(t, h.velocity * 0.3 + Vector3.UP * 2.0)
			h.let_go.emit(t, "lost")
	holds = null
	left = null
	right = null


func step(d: float) -> void:
	_fly(d)
	if h.s.hands:
		_two(d)
		return
	if holds != null and not is_instance_valid(holds):
		holds = null
	if holds:
		_in = minf(1.0, _in + d / 0.28)
		_bring(holds, _carried())
		if h.press("use") and _in >= 1.0:
			if not _offer(holds):
				_put()
		elif h.press("throw") and h.s.throw > 0.0 and _in >= 1.0:
			_throw()
	elif h.press("use") and h.mode in ["ground", "swim"]:
		_use_or_take()


# ---- finding ----------------------------------------------------------------------------------------------------------
func _use_or_take() -> void:
	var best: Node3D = null
	var least := 1e9
	for g in ["carry", "use"]:
		if g == "carry" and not h.s.carry:
			continue
		for n in h.get_tree().get_nodes_in_group(g):
			if not n is Node3D or not n.is_visible_in_tree() or _kept.has(n.get_instance_id()):
				continue
			var at: Vector3 = n.stand() if n.has_method("stand") else n.global_position
			var to: Vector3 = at - h.global_position
			var flat := Vector3(to.x, 0, to.z)
			var far: float = n.reach if "reach" in n else 1.25 + 0.4 * _size(n) + h.s.wide
			if flat.length() > far or to.y > 1.1 * h.s.tall or to.y < -0.6 * h.s.tall:
				continue
			var front: Vector3 = n.global_position - h.global_position
			front.y = 0.0
			var ahead := front.normalized().dot(h.forward()) if flat.length() > 0.35 and front.length() > 0.35 else 1.0
			if ahead < (0.1 if g == "carry" else -0.3):
				continue
			var c := flat.length() + 0.7 * (1.0 - ahead) + (0.15 if g == "use" else 0.0)
			if c < least:
				least = c
				best = n
	if best == null:
		return
	if best.is_in_group("carry") and h.s.carry:
		take(best)
	elif best.has_method("use"):
		h.look.act("use", 0.4)
		best.use(h)
		h.used.emit(best)


var _sizes := {}


func _size(n: Node3D) -> float:
	return _box(n).size.length() * 0.5


## The thing's own box, in its own space.
func _box(n: Node3D) -> AABB:
	var k := n.get_instance_id()
	if not _sizes.has(k):
		var b := AABB()
		var first := true
		var all: Array = [n] + n.find_children("*", "", true, false)
		var solid := all.any(func(c): return c is CollisionShape3D and c.shape)  # what is only drawn may be missing where nothing is drawn
		for c in all:
			var a := AABB()
			if c is MeshInstance3D and c.mesh and not solid:
				a = c.mesh.get_aabb()
			elif c is CollisionShape3D and c.shape:
				a = _of(c.shape)
			else:
				continue
			a = n.global_transform.affine_inverse() * c.global_transform * a
			b = a if first else b.merge(a)
			first = false
		_sizes[k] = b if not first else AABB(Vector3(-0.15, 0, -0.15), Vector3(0.3, 0.3, 0.3))
	return _sizes[k]


func _of(q: Shape3D) -> AABB:
	if q is BoxShape3D:
		return AABB(-0.5 * q.size, q.size)
	if q is SphereShape3D:
		return AABB(Vector3.ONE * -q.radius, Vector3.ONE * 2.0 * q.radius)
	if q is CylinderShape3D or q is CapsuleShape3D:
		return AABB(Vector3(-q.radius, -0.5 * q.height, -q.radius), Vector3(2.0 * q.radius, q.height, 2.0 * q.radius))
	return AABB(Vector3.ONE * -0.15, Vector3.ONE * 0.3)


# ---- holding ----------------------------------------------------------------------------------------------------------
## Pick this thing up now.
func take(n: Node3D) -> void:
	holds = n
	_in = 0.0
	_catch(n)
	h.look.act("pick", 0.35)


func _catch(n: Node3D) -> void:
	_start = n.global_position
	var k := {"y": -_box(n).position.y * n.global_basis.get_scale().y}
	if n is CollisionObject3D:
		k.layer = n.collision_layer
		k.mask = n.collision_mask
		n.collision_layer = 0
		n.collision_mask = 0
	if n is RigidBody3D:
		k.frozen = n.freeze
		n.freeze = true
	_kept[n.get_instance_id()] = k
	if n.has_method("picked"):
		n.picked(h)
	h.picked.emit(n)
	if h.s.hands:
		h.did("take")


func _free(n: Node3D, v: Vector3) -> void:
	var k: Dictionary = _kept.get(n.get_instance_id(), {})
	_kept.erase(n.get_instance_id())
	if n is CollisionObject3D:
		n.collision_layer = k.get("layer", 8)
		n.collision_mask = k.get("mask", 13)
	if n is RigidBody3D:
		n.freeze = k.get("frozen", false)
		n.sleeping = false
		n.linear_velocity = v
		n.angular_velocity = Vector3.ZERO


func _carried() -> Transform3D:  # over the head, or before the chest when that is asked for or there is no room
	var b := _box(holds)
	var y: float = -b.position.y * holds.global_basis.get_scale().y
	var turn := Basis(Vector3.UP, h.face)
	if h.s.carry is String and h.s.carry == "front":
		return Transform3D(turn, h.global_position + h.forward() * (h.s.wide + 0.12 + 0.5 * b.size.z) + Vector3.UP * (0.42 * h.s.tall + y - 0.5 * b.size.y + h.soft))
	return Transform3D(turn, h.global_position + Vector3.UP * (1.06 * h.s.tall + y + h.soft))


func _bring(n: Node3D, to: Transform3D) -> void:
	var size := n.global_basis.get_scale()
	var k := smoothstep(0.0, 1.0, _in)
	var at := _start.lerp(to.origin, k) + Vector3.UP * sin(k * PI) * 0.1
	n.global_transform = Transform3D(to.basis.scaled(size), at)


func _offer(n: Node3D) -> bool:  # to a lock, a plate, a person who wants it
	for u in h.get_tree().get_nodes_in_group("use"):
		if u is Node3D and u.has_method("take") and u.global_position.distance_to(h.global_position) < 1.9 and u.take(h, n):
			_kept.erase(n.get_instance_id())
			holds = null
			h.let_go.emit(n, "put")
			return true
	return false


func _put() -> void:
	var n := holds
	var b := _box(n)
	var y: float = _kept[n.get_instance_id()].y
	var far: float = h.s.wide + 0.5 * maxf(b.size.x, b.size.z) + 0.12
	var chest: Vector3 = h.chest() + Vector3.UP * 0.25
	var wall: Dictionary = h._ray(chest, chest + h.forward() * far, 1)
	if wall:
		far = maxf(0.0, wall.position.distance_to(chest) - 0.5 * maxf(b.size.x, b.size.z))
	var over: Vector3 = chest + h.forward() * far
	var floor_: Dictionary = h._ray(over, over - Vector3.UP * (chest.y - h.global_position.y + 1.0))
	var at: Vector3 = floor_.position if floor_ else Vector3(over.x, h.global_position.y, over.z)
	n.global_transform = Transform3D(Basis(Vector3.UP, h.face).scaled(n.global_basis.get_scale()), at + Vector3.UP * (y + 0.01))
	holds = null
	_free(n, Vector3.ZERO)
	h.look.act("pick", 0.3)
	h.did("put down")
	if floor_ and (floor_.collider is RigidBody3D or floor_.collider.is_in_group("carry")):
		h.did("stack")
	if n.has_method("dropped"):
		n.dropped(h)
	h.let_go.emit(n, "put")


func _throw() -> void:
	var n := holds
	holds = null
	var way: Vector3 = h.forward()
	if is_instance_valid(h.foe):
		way = (h.foe.global_position - h.global_position).normalized()
	var v: Vector3 = way * h.s.throw + Vector3.UP * 0.33 * h.s.throw + Vector3(h.velocity.x, 0, h.velocity.z) * 0.5
	_send(n, v)


func _send(n: Node3D, v: Vector3) -> void:
	_free(n, v)
	_flying.append({"node": n, "v": v, "t": 0.0, "met": []})
	h.look.act("throw", 0.35)
	h.did("throw")
	if n.has_method("thrown"):
		n.thrown(h, v)
	h.let_go.emit(n, "threw")


## Thrown things on their way: they hurt what they hit; those that are no rigid bodies are flown here.
func _fly(d: float) -> void:
	for f in _flying.duplicate():
		f.t += d
		var n = f.node
		if not is_instance_valid(n) or f.t > 3.0 or _kept.has(n.get_instance_id()):
			_flying.erase(f)
			continue
		var v: Vector3 = n.linear_velocity if n is RigidBody3D else f.v
		var c: Vector3 = n.global_transform * _box(n).get_center()
		var q: Dictionary = h._ray(c, c + v * (d + 0.02) + v.normalized() * 0.5 * _box(n).get_shortest_axis_size(), 13)
		if q and q.collider != n:
			var who: Node3D = preload("res://kit/hero_fight.gd").can_take(q.collider)
			if who and who != h and who not in f.met and v.length() > 3.0:
				f.met.append(who)
				if h.fight.give(who, h.s.get("throw_hurts", 1.5 * h.s.power), "hit by what was thrown", 5.0):
					h.did("throw at")
		if n is RigidBody3D:
			if f.t > 0.3 and v.length() < 1.0:
				_flying.erase(f)
			continue
		if q and q.collider != n:
			_flying.erase(f)
			var y: float = -_box(n).position.y
			n.global_position = q.position + Vector3.UP * (y + 0.01 if q.normal.y > 0.5 else 0.0)
			if q.normal.y <= 0.5:
				_flying.append({"node": n, "v": Vector3(q.normal.x, 0, q.normal.z) * 1.0, "t": f.t, "met": f.met})
			elif n.has_method("dropped"):
				n.dropped(h)
			continue
		f.v.y -= h.s.gravity * d
		n.global_position += f.v * d


# ---- two hands in first person ------------------------------------------------------------------------------------------
func _view() -> Basis:
	return Basis.from_euler(Vector3(h.view_up, h.view, 0))


## Where a hand rests when it has nothing to do.
func _easy(side: float) -> Transform3D:
	var turn := Basis.from_euler(Vector3(0.75 * h.view_up, h.view, 0))
	var sway := Vector3(0, 0.006 * sin(h.time * 5.0 + side), 0) if h.velocity.length() > 0.2 else Vector3.ZERO
	return Transform3D(turn, h.eye() + turn * (Vector3(0.23 * side, -0.3, -0.52) * h.s.tall / 1.55 + sway))


func _two(d: float) -> void:
	if h._ticks % 3 == 0:
		sees = _look_for()
	for name_: String in ["left", "right"]:
		var a: Dictionary = arms[name_]
		var side := -1.0 if name_ == "left" else 1.0
		var n = get(name_)
		if n != null and not is_instance_valid(n):
			set(name_, null)
			n = null
		if a.do == "":
			if h.press(name_):
				_begin(name_, a, n)
			elif h.press("use") and n == null and sees.get("kind", "") == "use" and (name_ == "right" or right != null) and arms.right.do != "use":
				_send_hand(a, "use")
			elif h.press("throw") and n != null and (name_ == "right" or right == null):
				set(name_, null)
				_send(n, _view() * Vector3(0, 0.15, -1).normalized() * h.s.throw)
				n = null
		var rest := _easy(side)
		var to := rest
		if a.do:
			a.t += d / REACH_TIME
			var k: float = smoothstep(0.0, 1.0, a.t if a.t < 1.0 else 2.0 - a.t)
			var goal: Vector3 = a.node.global_transform * a.at if is_instance_valid(a.node) else a.at
			to = Transform3D(rest.basis, rest.origin.lerp(goal, k))
			if a.t >= 1.0 and not a.done:
				a.done = true
				_arrive(name_, a, goal)
				n = get(name_)
			if a.t >= 2.0:
				a.do = ""
		a.pose = to
		a.grip = move_toward(a.grip, 1.0 if n != null else 0.0 if a.do == "" else 0.25, 6.0 * d)
		if n != null:
			var size: Vector3 = n.global_basis.get_scale()
			var high: float = _kept[n.get_instance_id()].y - 0.5 * _box(n).size.y * size.y
			n.global_transform = Transform3D(Basis(Vector3.UP, h.view).scaled(size), to.origin + to.basis * Vector3(0, 0, -0.06) + Vector3.UP * high)
	holds = right if right else left


func _begin(name_: String, a: Dictionary, n) -> void:
	if n != null:
		if sees and sees.kind == "use" and sees.node.has_method("take"):
			_send_hand(a, "give")
		elif sees and sees.at is Vector3:
			_send_hand(a, "place")
			a.node = null
			a.at = sees.at
		else:
			set(name_, null)
			_free(n, h.velocity)
			if n.has_method("dropped"):
				n.dropped(h)
			h.let_go.emit(n, "put")
	elif sees and sees.kind in ["carry", "use"]:
		_send_hand(a, sees.kind)


func _send_hand(a: Dictionary, what: String) -> void:
	a.do = what
	a.t = 0.0
	a.done = false
	a.node = sees.node
	a.at = sees.node.global_transform.affine_inverse() * sees.at if sees.node else sees.at


func _arrive(name_: String, a: Dictionary, goal: Vector3) -> void:
	var n = get(name_)
	match a.do:
		"carry":
			if is_instance_valid(a.node) and n == null and not _kept.has(a.node.get_instance_id()):
				_catch(a.node)
				set(name_, a.node)
		"use":
			if is_instance_valid(a.node):
				a.node.use(h)
				h.used.emit(a.node)
		"give":
			if n and is_instance_valid(a.node) and a.node.take(h, n):
				_kept.erase(n.get_instance_id())
				set(name_, null)
				h.let_go.emit(n, "put")
		"place":
			if n:
				var y: float = _kept[n.get_instance_id()].y
				set(name_, null)
				n.global_transform = Transform3D(Basis(Vector3.UP, h.view).scaled(n.global_basis.get_scale()), goal + Vector3.UP * (y + 0.005))
				_free(n, Vector3.ZERO)
				h.did("put down")
				if n.has_method("dropped"):
					n.dropped(h)
				h.let_go.emit(n, "put")


## What lies in the middle of the view, within arm's reach.
func _look_for() -> Dictionary:
	var eye: Vector3 = h.eye()
	var f := _view() * Vector3.FORWARD
	var far: float = 0.98 * h.s.tall
	var hit: Dictionary = h._ray(eye, eye + f * far, 13)
	if hit:
		var n: Node = hit.collider
		while n is Node3D:
			for g in ["carry", "use"]:
				if n.is_in_group(g) and (g == "carry" or n.has_method("use")):
					return {"node": n, "kind": g, "at": hit.position}
			n = n.get_parent()
	var best := {}
	var near := cos(deg_to_rad(11.0))
	for g in ["carry", "use"]:
		for n in h.get_tree().get_nodes_in_group(g):
			if not n is Node3D or _kept.has(n.get_instance_id()):
				continue
			var at: Vector3 = n.global_transform * _box(n).get_center()
			var to := at - eye
			if to.length() < far and to.normalized().dot(f) > near:
				var wall: Dictionary = h._ray(eye, at, 1)
				if wall and wall.collider != n and not n.is_ancestor_of(wall.collider) and wall.position.distance_to(at) > 0.15:
					continue
				near = to.normalized().dot(f)
				best = {"node": n, "kind": g, "at": at}
	if best:
		return best
	if hit and hit.normal.y > 0.7:
		return {"node": null, "kind": "place", "at": hit.position}
	return {}
