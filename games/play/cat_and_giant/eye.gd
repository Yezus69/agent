extends "res://kit/cam.gd"
## The kit's camera, with a way of its own through mouse holes. There is no room for an eye in there: the kit's camera is pressed against
## the body, hides it and spins about. This one stays on the side of the wall the body came from and looks along the hole, until the body
## is well out on the other side.

const DEEP := 1.55  # half as long as a hole is
const LOW := 1.5  # what it turns about hangs so high in there: a hop must not push it against the ceiling

var holes := []  # their middles on the floor; every one runs along z
var _from := 0.0  # the side of the wall it looks from; 0: no hole near
var _through := Vector3.ZERO
var _usual := 0.0
var _show := 0.0  # seconds left of a scene it looks at from the front
var _front := 0.0


## Something opens: for a moment look at it from the side `out` it opens to.
func watch(out: Vector3, secs: float) -> void:
	_front = atan2(out.x, out.z)
	_show = secs


func _from_behind(d: float, body: Node3D, eyes: Vector3) -> void:
	if _show > 0.0:
		_show -= d
		if _lock <= 0.0 and _mix <= 0.0:
			var k := 1.0 - exp(-5.0 * d)
			yaw = lerp_angle(yaw, _front, k)
			tilt = lerpf(tilt, -0.32, k)
			_still = 0.0
			_bent = true
	var was := _from
	_from = _look_along(body) if _lock <= 0.0 and _mix <= 0.0 else 0.0
	if _from != 0.0:
		if was == 0.0:
			_usual = s.height
		s.height = _through.y + LOW - eyes.y
		var deep := maxf(DEEP - (hero.global_position.z - _through.z) * _from, 0.6)  # metres to the mouth it looks in at
		var k := 1.0 if _new else minf(1.0, 9.0 * d)
		yaw = lerp_angle(yaw, 0.0 if _from > 0.0 else PI, k)
		tilt = lerpf(tilt, -minf(0.17, 0.7 / deep), k)
		_far = lerpf(_far, s.distance, k)
		_still = 0.0  # it does not drift and does not look for room now
		_bent = true
	elif was != 0.0:
		s.height = _usual
	super(d, body, eyes)


func _look_along(body: Node3D) -> float:
	var p := hero.global_position
	for h: Vector3 in holes:
		var z := p.z - h.z
		if absf(p.y - h.y) > 2.6 or absf(p.x - h.x) > 6.0 or absf(z) > DEEP + 5.0:
			continue
		_through = h
		if absf(p.x - h.x) < 1.45:
			if absf(z) < DEEP:
				return _from if _from != 0.0 else signf(global_position.z - h.z)
			if _from != 0.0 and _from * z < 0.0 and absf(z) < DEEP + 3.0:  # just come out on the other side
				return _from
		if body and body.velocity.z * z < -1.0:  # about to run in
			var soon: float = (absf(z) - DEEP) / absf(body.velocity.z)
			if soon < 0.6 and absf(p.x - h.x + body.velocity.x * soon) < 1.5:
				return signf(z)
	return 0.0


## However close it is: thin, but never gone (the kit would show a hand as if one looked out of the eyes).
func _fade(k: float, body: Node3D) -> void:
	super(maxf(k, 0.03), body)


## Glass is only what truly lies before her. The engine rounds the boxes of things that move up to a grid of metres, and a drawer or a wagon
## she stands in front of would turn to glass as well.
func _in_the_way(m: MeshInstance3D, to: Vector3) -> bool:
	if not super(m, to):
		return false
	var back := m.global_transform.affine_inverse()
	return m.get_aabb().intersects_segment(back * global_position, back * to) != null
