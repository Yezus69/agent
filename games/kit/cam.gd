extends Camera3D
## THE CAMERA that follows a body made with hero.gd (or any Node3D), the way cameras of real games do.
##
##     const Cam := preload("res://kit/cam.gd")
##     cam = Cam.new(hero, {"kind": "behind", "distance": 5.0, "fov": 65.0})
##     add_child(cam)                      # it becomes the current camera
##     cam.set_kind("first")               # change while playing; cam.s.distance = 7.0 changes a number
##     cam.shake(0.4)                      # a blow, a boss landing        cam.snap()   be in place at once (after a jump to elsewhere)
##
## KINDS  "behind"    behind and above, on a spring; the right stick turns it, it drifts behind the runner by itself, walls pull it in
##        "shoulder"  close behind the right shoulder; the body looks where the picture looks (shooters)
##        "first"     out of the eyes            "robot"  out of a robot's head: lower field of view, sway while it walks
##        "lakitu"    a slow follower on a string that swings round as the body runs about (early 3D platformers)
##        "above"     from high up, always the same way round (cam.s.yaw)       "side"  from the side, for games in one plane (cam.s.yaw)
##        "corner"    fixed places that switch: cam.corner(AABB(zone), Vector3(where it hangs)) for each part of the place; it keeps the body in view
## By itself: with a foe locked on it keeps both in the picture; while aiming it goes over the shoulder; it never stands inside a wall;
## in narrow doors and passages it swings behind the runner before it is squeezed; if a wall presses it against the body, the body fades. Everything with a collision on layer 1 stops it, except nodes of group "clear".
## Single things without a collision (the leaves of a tree, a banner) turn thin while they hide the body.
##
## The body steers by the view, so the stick always means what the picture shows.

const BASE := {
	"kind": "behind", "distance": 4.8, "height": 0.35,  # metres behind, metres above the eyes
	"tilt": -0.24,  # how far it looks down at the start, in radians
	"lowest": -1.2, "highest": 0.75,  # how far down and up it can look
	"fov": 65.0, "lag": 0.1, "speed": 2.7, "invert": false,  # seconds behind the body, radians a second of the right stick
	"drift": 0.8,  # how strongly it comes round behind the runner, 0 not at all
	"side": 0.0, "yaw": 0.0, "turns": true,  # metres to the right; for "above" and "side": the way it looks; may the right stick turn it?
	"aim_distance": 1.9, "aim_fov": 48.0, "aim_side": 0.55,
	"sway": 0.0, "bob": 0.5, "ahead": 0.0,  # first person: how much the head moves; how many metres it looks ahead of the runner
	"rush": 5.0,  # degrees the view widens while sprinting
	"cross": true,  # a small cross in the middle while aiming or in first person
}
const KINDS := {
	"behind": {},
	"shoulder": {"distance": 2.4, "height": 0.05, "side": 0.5, "tilt": -0.08, "drift": 0.0, "lag": 0.05, "fov": 70.0, "highest": 1.1},
	"first": {"distance": 0.0, "height": 0.0, "tilt": 0.0, "drift": 0.0, "fov": 78.0, "highest": 1.35, "lowest": -1.35},
	"robot": {"distance": 0.0, "height": 0.0, "tilt": -0.35, "drift": 0.0, "fov": 74.0, "highest": 0.9, "lowest": -1.3, "sway": 1.0, "speed": 1.7},
	"lakitu": {"distance": 6.0, "height": 1.1, "tilt": -0.25, "lag": 0.25, "drift": 0.0, "fov": 55.0},
	"above": {"distance": 11.0, "height": 0.0, "tilt": -1.05, "drift": 0.0, "turns": false, "lag": 0.18, "fov": 50.0},
	"side": {"distance": 8.5, "height": 0.6, "tilt": -0.12, "drift": 0.0, "turns": false, "lag": 0.18, "fov": 55.0, "ahead": 1.6},
	"corner": {"drift": 0.0, "turns": false, "lag": 0.3, "fov": 60.0},
}
const FAT := 0.2  # how much room it needs around it
const SOON := 0.3  # seconds it looks ahead

var hero: Node3D
var s := {}
var yaw := 0.0
var tilt := 0.0
var corners := []
var _given := {}
var _pivot := Vector3.ZERO
var _far := 0.0  # metres behind just now
var _side := 0.0
var _still := 9.0  # seconds since the right stick was used
var _mix := 0.0  # 0 as usual, 1 aiming
var _lock := 0.0
var _new := true
var _was := Vector3.ZERO
var _corner := -1
var _shake := 0.0
var _clock := 0.0
var _at := Vector3.ZERO  # lakitu's own place
var _look := Vector3.ZERO
var _ball := SphereShape3D.new()
var _q := PhysicsShapeQueryParameters3D.new()
var _cross: Control
var _wide := 65.0
var _faded := 0.0
var _tight := 0.0  # seconds it has been pressed against the body
var _out := INF  # the way it turns to get out of there
var _out_up := 0.0
var _seek := 0.0
var _bent := false
var _roomy := false
var _seen := DisplayServer.get_name() != "headless"
var _again := 0
var _soon := Vector3.ZERO  # where the body will be
var _room_soon := 99.0
var _between := []
var _thin := {}  # id of a thing -> how thin it was before


func _init(follow: Node3D = null, changes := {}) -> void:
	hero = follow
	_given = changes
	name = "Cam"
	_ball.radius = FAT
	_q.shape = _ball
	_q.collision_mask = 1
	process_physics_priority = 10  # after the body
	near = 0.06
	far = 400.0
	set_kind(changes.get("kind", "behind"))


func set_kind(kind: String) -> void:
	var was: String = s.get("kind", "")
	var feel: Dictionary = Yard.feel if kind in ["behind", "lakitu"] else {}
	var given := _given
	if kind == "behind" and feel.get("eyes", false):  # as a robot sees it, whatever the game asked for
		kind = "first"
		feel = {}
		given = {}
	elif kind == "behind" and feel.get("lakitu", false):
		kind = "lakitu"
	s = BASE.duplicate()
	s.merge(KINDS.get(kind, {}), true)
	s.merge(given, true)
	s.kind = kind
	for k in ["distance", "lag", "speed", "drift"]:
		s[k] *= feel.get(k, 1.0)
	for k in ["height", "tilt", "fov"]:
		s[k] += feel.get(k, 0.0)
	if was == "" or kind in ["above", "side"]:
		tilt = s.tilt
		_new = true
	_wide = s.fov
	fov = s.fov
	_corner = -1


## A fixed camera at `from` for as long as the body is inside `zone`. look: a point it stares at instead of following the body.
func corner(zone: AABB, from: Vector3, look = null) -> void:
	corners.append({"zone": zone, "from": from, "look": look})


func shake(much: float) -> void:
	_shake = maxf(_shake, much)


func snap() -> void:
	_new = true


func _ready() -> void:
	current = true
	if DisplayServer.get_name() != "headless" and s.cross:
		var layer := CanvasLayer.new()
		layer.layer = 5
		add_child(layer)
		_cross = Control.new()
		_cross.set_anchors_preset(Control.PRESET_FULL_RECT)
		_cross.mouse_filter = Control.MOUSE_FILTER_IGNORE
		_cross.draw.connect(_draw_cross)
		layer.add_child(_cross)
	if is_instance_valid(hero):
		_physics_process(0.0)


func _physics_process(d: float) -> void:
	if not is_instance_valid(hero) or not hero.is_inside_tree():
		return
	_clock += d
	var body := hero if "pad" in hero else null
	if hero.global_position.distance_to(_was) > 4.0:
		_new = true
	_was = hero.global_position
	var eyes: Vector3 = body.eye() if body else hero.global_position + Vector3.UP * 0.92 * Yard.tall
	if _new and s.kind not in ["above", "side"]:
		yaw = hero.global_rotation.y
		tilt = s.tilt
	elif _new:
		yaw = s.yaw
	_stick(d, body)
	var eyes_out: bool = s.kind in ["first", "robot"]
	if body:
		body.face_view = eyes_out or s.kind == "shoulder"
	if eyes_out:
		_from_eyes(d, body, eyes)
	elif s.kind == "corner" and corners:
		_from_corner(d, eyes)
	else:
		_from_behind(d, body, eyes)
	_new = false
	if _shake > 0.0:
		_shake = maxf(0.0, _shake - 1.6 * d)
		var q := _shake * _shake
		h_offset = 0.25 * q * sin(_clock * 71.0)
		v_offset = 0.25 * q * sin(_clock * 93.0 + 1.0)
	else:
		h_offset = 0.0
		v_offset = 0.0
	var rush: float = s.rush if body and body.sprinting else 0.0
	_wide = lerpf(_wide, lerpf(s.fov, s.aim_fov, _mix) + rush, 1.0 - exp(-8.0 * d))
	fov = _wide
	if _cross:
		_cross.queue_redraw()
	if _seen and not eyes_out:
		_thin_out(d)


func _stick(d: float, body: Node3D) -> void:
	var l: Vector2 = body.pad.look if body and body.pad.human else Vector2.ZERO if body else Input.get_vector("look_left", "look_right", "look_up", "look_down")
	var aim: bool = body != null and body.fight != null and body.fight.aiming and s.kind != "first" and s.kind != "robot"
	_mix = move_toward(_mix, 1.0 if aim else 0.0, 6.0 * d)
	var foe: Node3D = body.foe if body and is_instance_valid(body.foe) else null
	_lock = move_toward(_lock, 1.0 if foe else 0.0, 4.0 * d)
	if foe and s.kind != "above" and s.kind != "side" and s.kind != "corner":
		var to: Vector3 = foe.global_position - hero.global_position
		var flat := Vector2(to.x, to.z).length()
		if flat > 0.5:
			var k := 1.0 - exp(-7.0 * _lock * d)
			var close := clampf(1.0 - flat / 9.0, 0.0, 1.0)  # near ones are seen past the shoulder and from higher up
			yaw = lerp_angle(yaw, atan2(-to.x, -to.z) + 0.12 + 0.45 * close, k)
			tilt = lerpf(tilt, clampf(-0.16 + 0.7 * atan2(to.y, flat) - 0.3 * close, -0.85, 0.5), k)
		_still = 0.0
		return
	if l.length() > 0.05:
		_still = 0.0
		var fine := l * lerpf(0.45, 1.0, l.length()) * lerpf(1.0, 0.55, _mix)
		if s.turns:
			yaw -= fine.x * s.speed * d
			tilt = clampf(tilt - fine.y * 0.75 * s.speed * d * (-1.0 if s.invert else 1.0), s.lowest, s.highest)
	else:
		_still += d
	if body and not body.pad.human and s.kind in ["first", "robot", "shoulder"]:  # somebody else moves it: look where it looks
		yaw = lerp_angle(yaw, body.view, 1.0 - exp(-7.0 * d))
		tilt = lerpf(tilt, body.view_up, 1.0 - exp(-7.0 * d))
	if s.drift > 0.0 and _still > 0.5 and body and not aim:
		var v := Vector3(body.velocity.x, 0, body.velocity.z)
		var fast := clampf(v.length() / maxf(body.s.run, 1.0), 0.0, 1.0)
		var right := Vector3(cos(yaw), 0, -sin(yaw))
		yaw -= v.normalized().dot(right) * fast * s.drift * 1.5 * d
		if _still > 1.5 and fast > 0.4 and s.kind == "behind":
			tilt = lerpf(tilt, s.tilt, 1.0 - exp(-0.6 * d))


func _view() -> Basis:
	return Basis.from_euler(Vector3(tilt, yaw, 0))


## How much of the way from a to b is free of walls.
func _free(a: Vector3, b: Vector3) -> float:
	_q.transform = Transform3D(Basis.IDENTITY, a)
	_q.motion = b - a
	if _q.motion.length_squared() < 1e-6:
		return 1.0
	var space := get_world_3d().direct_space_state
	var out := []
	for i in 3:  # things of group "clear" do not count
		var k := space.cast_motion(_q)
		if k[0] >= 1.0 or not get_tree().has_group("clear"):
			_q.exclude = []
			return k[0]
		_q.transform.origin = a + _q.motion * k[1]
		var hit := space.intersect_shape(_q, 1)
		_q.transform.origin = a
		if hit.is_empty() or not hit[0].collider.is_in_group("clear"):
			_q.exclude = []
			return k[0]
		out.append(hit[0].rid)
		_q.exclude = out
	_q.exclude = []
	return 1.0


func _from_behind(d: float, body: Node3D, eyes: Vector3) -> void:
	var aim := smoothstep(0.0, 1.0, _mix)
	var up := lerpf(s.height, 0.05, aim)
	var to := eyes + Vector3.UP * up
	if s.ahead > 0.0 and body:
		to += body.forward() * s.ahead
	if _lock > 0.0 and body and is_instance_valid(body.foe):  # both in the picture
		var half: Vector3 = body.foe.global_position + Vector3.UP * 0.9 - to
		to += half.limit_length(3.2) * 0.3 * _lock
	if _new:
		_pivot = to
		_far = s.distance
		_side = s.side
		_at = to + _view() * Vector3.BACK * s.distance
	var lag: float = lerpf(s.lag, 0.03, aim)
	var k := 1.0 - exp(-d / maxf(lag, 0.001))
	_pivot.x = lerpf(_pivot.x, to.x, k)
	_pivot.z = lerpf(_pivot.z, to.z, k)
	var fall := absf(to.y - _pivot.y)
	var calm := 2.6 if body and body.mode == "air" and fall < 1.6 else 1.2  # hops do not make the picture hop
	_pivot.y = lerpf(_pivot.y, to.y, 1.0 - exp(-d / maxf(lag * calm, 0.001)))
	var heart: Vector3 = body.chest() if body else eyes - Vector3.UP * 0.4
	var way := _pivot - heart  # neither its height nor the lag may carry it through a wall
	var long := way.length()
	if long > 0.05:
		var part := _free(heart, _pivot)
		if part < 1.0:
			_pivot = heart + way * maxf(0.0, part - 0.04 / long)
	if s.kind == "lakitu" and _mix <= 0.0 and _lock <= 0.0:
		_string(d)
	var turn := _view()
	var want: float = lerpf(s.distance, s.aim_distance, aim)
	if _lock > 0.0 and body and is_instance_valid(body.foe):
		want += clampf(0.3 + hero.global_position.distance_to(body.foe.global_position) * 0.16, 0.0, 2.0) * _lock
	var side_to := lerpf(s.side, s.aim_side, aim)
	_side = lerpf(_side, side_to, 1.0 - exp(-10.0 * d)) if not _new else side_to
	var start := _pivot
	if absf(_side) > 0.02:
		var aside := _pivot + turn.x * _side
		start = _pivot + (aside - _pivot) * _free(_pivot, aside)
	var room := want * _free(start, start + turn.z * want)
	_far = minf(room, lerpf(_far, want, 1.0 - exp(-(9.0 if _mix > 0.0 else 3.2) * d)))
	if want > _far and room > _far + 0.01 and _mix <= 0.0:
		_far = minf(room, _far + 1.2 * d)
	_again -= 1
	if _again % 4 == 0:  # how it will be a moment later: in narrow doors it must turn before it is squeezed
		_soon = _pivot
		var v := Vector3(body.velocity.x, 0, body.velocity.z) if body else Vector3.ZERO
		if v.length() > 1.0:
			_soon = _pivot + v * SOON * _free(_pivot, _pivot + v * SOON)
		_room_soon = want * _free(_soon, _soon + turn.z * want)
	if minf(room, _room_soon) < 0.45 * want and _still > 0.35 and s.turns and _mix <= 0.0 and _lock <= 0.0:
		_look_for_room(d, want, body)
	else:
		_tight = maxf(0.0, _tight - d)
		_out = INF
		if _bent:  # look down as before once there is room for it again
			_seek -= d
			if _seek <= 0.0:
				_seek = 0.3
				_roomy = _free(_pivot, _pivot + Basis.from_euler(Vector3(s.tilt, yaw, 0)).z * want) > 0.8
			if _roomy:
				tilt = move_toward(tilt, s.tilt, 0.6 * d)
			_bent = _still > 0.1 and tilt != s.tilt
	global_transform = Transform3D(turn, start + turn.z * _far)
	_fade(clampf((_far - 0.55) / 0.7, 0.0, 1.0) if s.distance > 0.5 else 1.0, body)


## Pressed against the body by a wall: swing round to the nearest side from where it can be seen, as down a tunnel or along a wall.
func _look_for_room(d: float, want: float, body: Node3D) -> void:
	_tight += d
	if _tight < 0.06:
		return
	if _out == INF or _seek <= 0.0:
		_seek = 0.3
		var best := 0.0
		var v := Vector3(body.velocity.x, 0, body.velocity.z) if body else Vector3.ZERO
		for off: float in [0.0, 0.45, -0.45, 0.9, -0.9, 1.4, -1.4, 1.9, -1.9, 2.5, -2.5, PI]:
			for up: float in [tilt, -0.12, 0.0, 0.07, -0.75]:
				var back := Basis.from_euler(Vector3(up, yaw + off, 0)).z
				var good: float = minf(1.0, 1.3 * _free(_soon, _soon + back * want)) - 0.1 * absf(off) - 0.15 * absf(up - tilt)
				if v.length() > 1.0:  # best of all behind the runner
					good -= 0.12 * v.normalized().dot(back)
				if good > best:
					best = good
					_out = yaw + off
					_out_up = up
	_seek -= d
	if _out != INF:
		var fast := 3.2 if _far > 1.4 else 6.0
		yaw = rotate_toward(yaw, _out, fast * d)
		tilt = move_toward(tilt, _out_up, 0.6 * fast * d)
		_bent = true


func _string(d: float) -> void:  # lakitu: where he hangs decides which way he looks
	var to := _at - _pivot
	var flat := Vector3(to.x, 0, to.z)
	if flat.length() < 0.2:
		flat = Vector3(sin(yaw), 0, cos(yaw)) * 0.2
	var by := wrapf(yaw - atan2(flat.x, flat.z), -PI, PI)
	if _still < 0.05:  # turned by hand
		flat = flat.rotated(Vector3.UP, by)
	var span: float = s.distance * cos(tilt)
	var long := lerpf(flat.length(), span, 1.0 - exp(-2.2 * d))
	flat = flat.normalized() * clampf(long, 0.55 * span, 1.25 * span)
	_at = _pivot + flat
	yaw = atan2(flat.x, flat.z)


func _from_eyes(d: float, body: Node3D, eyes: Vector3) -> void:
	var v := 0.0
	if body:
		v = clampf(Vector2(body.velocity.x, body.velocity.z).length() / maxf(body.s.run, 0.5), 0.0, 1.3) * float(body.mode == "ground")
	_side += d * (7.0 + 3.0 * v)  # the beat of the steps
	var bob: float = 0.035 * s.bob * v
	var turn := _view()
	var sway: float = s.sway
	if sway > 0.0:
		turn = Basis.from_euler(Vector3(tilt + sway * (0.006 * sin(_clock * 1.7) + 0.012 * v * sin(2.0 * _side)), yaw + sway * (0.007 * sin(_clock * 1.1 + 2.0) + 0.014 * v * sin(_side)), sway * 0.016 * v * sin(_side + 0.6)))
		bob *= 1.6
	global_transform = Transform3D(turn, eyes + Vector3.UP * bob * sin(2.0 * _side) + turn.x * bob * 0.7 * sin(_side))
	if body:
		body.look.hidden = true
	_new = false


func _from_corner(d: float, eyes: Vector3) -> void:
	var here := hero.global_position + Vector3.UP * 0.5
	if _corner < 0 or not corners[_corner].zone.grow(0.6).has_point(here):
		var best := _corner
		var least := 1e9
		for i in corners.size():
			var z: AABB = corners[i].zone
			var gap: float = 0.0 if z.has_point(here) else z.get_center().distance_to(here)
			if gap < least:
				least = gap
				best = i
		if best != _corner:
			_corner = best
			_new = true
	var c: Dictionary = corners[_corner]
	var to: Vector3 = c.look if c.look is Vector3 else eyes - Vector3.UP * 0.4
	_look = to if _new else _look.lerp(to, 1.0 - exp(-d / maxf(s.lag, 0.001)))
	var at: Vector3 = c.from
	if at.distance_to(_look) > 0.1:
		look_at_from_position(at, _look)
	yaw = global_rotation.y
	_fade(1.0, hero if "look" in hero else null)


## Leaves, banners and other single things without a collision that hang between the eyes and the body turn thin. Only looks.
func _thin_out(d: float) -> void:
	if _again % 6 == 0:
		_between = []
		var to := hero.global_position + Vector3.UP * 0.6 * Yard.tall
		for id in RenderingServer.instances_cull_ray(global_position, to, get_world_3d().scenario):
			var m = instance_from_id(id)
			if m is MeshInstance3D and _in_the_way(m, to):
				_between.append(id)
				if not _thin.has(id):
					_thin[id] = m.transparency
	for id in _thin.keys():
		var m = instance_from_id(id)
		if m == null:
			_thin.erase(id)
			continue
		m.transparency = move_toward(m.transparency, 0.8 if id in _between else float(_thin[id]), 4.0 * d)
		if id not in _between and is_equal_approx(m.transparency, _thin[id]):
			_thin.erase(id)


func _in_the_way(m: MeshInstance3D, to: Vector3) -> bool:
	var box: AABB = m.global_transform * m.get_aabb()
	if box.get_longest_axis_size() < 1.0 or box.get_longest_axis_size() > 14.0 or box.grow(0.3).has_point(to):
		return false  # too small to hide anything; a whole house or hill; or the body stands inside it
	var up: Node = m
	while up != null:
		if up is CharacterBody3D or up is RigidBody3D or up == hero:
			return false
		up = up.get_parent()
	return true


## 1 whole, 0 gone.
func _fade(k: float, body: Node3D) -> void:
	if body == null or body.look == null:
		return
	body.look.hidden = k <= 0.02
	var gone := snappedf(1.0 - k, 0.1)
	if gone != _faded and body.look.model:
		_faded = gone
		for m in body.look.model.find_children("*", "GeometryInstance3D", true, false):
			m.transparency = 0.85 * gone


func _draw_cross() -> void:
	var body := hero if is_instance_valid(hero) and "pad" in hero else null
	if body == null:
		return
	var c := (_cross.size * 0.5).round()
	if body.s.hands:
		var on: bool = body.hands.sees.get("kind", "place") != "place"
		_cross.draw_circle(c, 5.0 if on else 3.0, Color(0, 0, 0, 0.5))
		_cross.draw_circle(c, 3.6 if on else 1.8, Color(1, 0.85, 0.3) if on else Color(1, 1, 1, 0.9))
	elif body.s.shoot and (body.fight.aiming or s.kind in ["first", "shoulder"]):
		var gap: float = 6.0 + 10.0 * (1.0 - body.fight.draw) * float(body.s.shoot == "bow")
		for w in [Vector2.RIGHT, Vector2.LEFT, Vector2.UP, Vector2.DOWN]:
			_cross.draw_line(c + w * (gap - 1.0), c + w * (gap + 10.0), Color(0, 0, 0, 0.6), 4.0)
			_cross.draw_line(c + w * gap, c + w * (gap + 9.0), Color.WHITE, 2.0)
		_cross.draw_circle(c, 1.6, Color.WHITE)
