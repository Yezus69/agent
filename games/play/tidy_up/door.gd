extends AnimatableBody3D
## A door in its frame: it turns on its hinge when somebody walks against it, swings on, bangs at its stop.

const Build := preload("res://play/tidy_up/build.gd")
const UP := Vector3.UP
const STOP := 1.85

var game
var hinge := Vector3.ZERO
var along := Vector3.RIGHT
var out := Vector3.BACK
var wide := 0.84
var a := 0.0
var spin := 0.0
var opened := false


func _init(g, d: Dictionary, floor_y: float, flip: bool, open_: float, m: Material, knob: Material) -> void:
	game = g
	sync_to_physics = false
	collision_layer = 16
	collision_mask = 0
	wide = d.wide - 0.03
	out = Vector3(d.dir.x, 0, d.dir.y)
	along = Vector3(absf(d.dir.y), 0, absf(d.dir.x)) * (-1.0 if flip else 1.0)
	hinge = Vector3(d.at.x, floor_y, d.at.y) - along * wide / 2
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(wide, 2.0, 0.045)
	c.position = Vector3(wide / 2, 1.01, 0)
	add_child(c)
	var b := Build.new()
	var w := wide
	b.box(Vector3(w / 2, 0.012, 0), Vector3(w, 2.02, 0.036), m)
	for s in [-1.0, 1.0]:  # two raised fields on each side, a handle
		for e in [[0.16, 0.78], [1.08, 0.8]]:
			b.box(Vector3(w / 2, e[0], 0.026 * s), Vector3(w - 0.26, e[1], 0.022), m)
		b.tube(Vector3(w - 0.07, 1.02, 0.02 * s), Vector3(w - 0.07, 1.02, 0.065 * s), 0.011, knob)
		b.tube(Vector3(w - 0.065, 1.02, 0.06 * s), Vector3(w - 0.18, 1.02, 0.06 * s), 0.01, knob)
		b.box(Vector3(w - 0.07, 0.94, 0.019 * s), Vector3(0.035, 0.17, 0.008), knob)
	b.pour(self)
	a = open_
	opened = absf(open_) > 0.5
	_pose()


func _pose() -> void:
	var x := along * cos(a) + out * sin(a)
	transform = Transform3D(Basis(x, UP, x.cross(UP)), hinge)


## Somebody of this width stands at p: the leaf gives way. True if it moved.
func meet(p: Vector3, r: float, d: float, robot := false) -> void:
	var to := p - hinge
	if absf(to.y) > 1.2:
		return
	var s := to.dot(along)
	var t := to.dot(out)
	var far := sqrt(s * s + t * t)
	if far > wide + r or far < 0.02:
		return
	var half := asin(minf(1.0, (r + 0.03) / far))
	var off := wrapf(atan2(t, s) - a, -PI, PI)
	if absf(off) >= half:
		return
	var want := a + off + (half if off < 0.0 else -half)
	var new := clampf(want, -STOP, STOP)
	spin = clampf((new - a) / d, -7.0, 7.0)
	a = new
	_pose()
	if robot and not opened and absf(a) > 0.5:
		opened = true
		Yard.did("open")


func step(d: float) -> void:
	if spin == 0.0:
		return
	a += spin * d
	spin = move_toward(spin * exp(-1.6 * d), 0.0, 0.5 * d)
	if absf(a) > STOP:
		a = signf(a) * STOP
		if absf(spin) > 4.0:
			game.noise(hinge, 0.22, "a door banged")
		spin *= -0.25
	_pose()
