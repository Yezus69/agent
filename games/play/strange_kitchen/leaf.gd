extends Node3D
## A door leaf on hinges. Nobody turns it but a body that walks against it: it swings away from whoever comes, and slowly comes to rest.
## A locked one stays shut until its key has been used.

const J := preload("res://play/strange_kitchen/joinery.gd")

var wide := 0.9
var angle := 0.0  # 0 shut
var turning := 0.0
var shut := false  # locked
var lock := ""  # what opens it
var label := "door"
var body: StaticBody3D
var shape: CollisionShape3D
var leaf: Node3D
var hinge := 1.0  # which side it hangs on
var still := false
var inv = null  # seen from its own frame
var at_ := Vector3.ZERO


func setup(house: Node3D, h: Dictionary, t: Transform3D, r: RandomNumberGenerator) -> void:
	wide = h.w - 0.05
	hinge = 1.0 if r.randf() < 0.5 else -1.0
	shut = h.get("shut", false)
	lock = h.get("lock", "")
	label = {"glassdoor": "garden door", "front": "front door"}.get(h.kind, "door")
	still = h.kind == "front"
	transform = t * Transform3D(Basis(), Vector3(-hinge * 0.5 * (wide + 0.02), 0.0, 0.0))
	leaf = Node3D.new()
	add_child(leaf)
	var high: float = h.head - 0.03
	var b := J.new()
	var c: Color = h.get("colour", house.trim)
	var m := J.paint(c, 0.45)
	var x := hinge * 0.5 * wide
	var knob := J.paint(Color(0.75, 0.6, 0.35), 0.25, 0.9)
	if h.kind == "glassdoor":
		for s: float in [-1.0, 1.0]:
			b.box(m, Vector3(x + s * (0.5 * wide - 0.05), 0.5 * high + 0.01, 0), Vector3(0.1, high, 0.045), 0.006)
		b.box(m, Vector3(x, high - 0.05, 0), Vector3(wide - 0.18, 0.12, 0.045), 0.006)
		b.box(m, Vector3(x, 0.2, 0), Vector3(wide - 0.18, 0.38, 0.045), 0.006)
		b.box(m, Vector3(x, 1.05, 0), Vector3(wide - 0.18, 0.05, 0.04), 0.006)
		b.box(m, Vector3(x, 1.05, 0), Vector3(0.04, 1.9, 0.036), 0.006)
		b.plate(J.pane(), Vector3(x - 0.5 * wide, high, 0), Vector3(x + 0.5 * wide, high, 0), Vector3(x + 0.5 * wide, 0.3, 0), Vector3(x - 0.5 * wide, 0.3, 0))
	else:
		b.box(m, Vector3(x, 0.5 * high + 0.01, 0), Vector3(wide, high, 0.034), 0.004)
		for s: float in [-1.0, 1.0]:  # frames standing out, panels between
			for e: float in [-1.0, 1.0]:
				b.box(m, Vector3(x + e * (0.5 * wide - 0.055), 0.5 * high + 0.01, s * 0.019), Vector3(0.11, high, 0.012), 0.004)
			for q in [[high - 0.06, 0.12], [0.95, 0.12], [0.12, 0.22]]:
				b.box(m, Vector3(x, q[0], s * 0.019), Vector3(wide - 0.2, q[1], 0.012), 0.004)
	for s: float in [-1.0, 1.0]:
		var k := hinge * (wide - 0.065)
		b.tube(knob, [Vector3(k, 1.02, s * 0.02), Vector3(k, 1.02, s * 0.065), Vector3(k - hinge * 0.03, 1.02, s * 0.07), Vector3(k - hinge * 0.12, 1.02, s * 0.07)], 0.009, 8)
		b.turned(knob, Transform3D(Basis(Vector3.RIGHT, s * PI / 2), Vector3(k, 1.02, s * 0.022)), [[0.0, 0.008], [0.025, 0.006], [0.027, 0.0]], 14)
	leaf.add_child(b.node())
	body = StaticBody3D.new()
	body.collision_layer = 1
	body.collision_mask = 0
	shape = CollisionShape3D.new()
	var q := BoxShape3D.new()
	q.size = Vector3(wide, high, 0.05)
	shape.shape = q
	shape.position = Vector3(x, 0.5 * high, 0)
	body.add_child(shape)
	leaf.add_child(body)
	_give()


## Only a door nobody can open is a wall; the others give way by themselves.
func _give() -> void:
	body.collision_layer = 1 if shut or still else 0


func unlock() -> void:
	shut = false
	_give()
	turning = 0.8


## Bodies that walk by: [[position, radius, velocity], ...]
func step(d: float, who: Array) -> void:
	if shut or still:
		return
	if inv == null:
		inv = global_transform.affine_inverse()
		at_ = global_position + Vector3(0, 0.9, 0)
	var near := false
	for w in who:
		var q: Vector3 = w[0] - at_
		if absf(q.x) < 1.35 and absf(q.z) < 1.35 and absf(q.y) < 1.0:
			near = true
	if not near and absf(turning) < 0.001:
		return
	for w in who:
		var p: Vector3 = inv * w[0]
		if absf(p.y) > 1.0 or p.length() > wide + w[1] + 0.1:
			continue
		var a := Vector2(p.x * hinge, p.z)  # along the shut leaf, across
		if a.length() < 0.05:
			continue
		var at := atan2(a.y, a.x)  # where the body is, seen from the hinge
		var room := asin(clampf((w[1] + 0.03) / maxf(a.length(), w[1] + 0.03), 0.0, 1.0)) if a.length() < wide + w[1] else 0.0
		var off := wrapf(at - angle, -PI, PI)
		if absf(off) < room and a.length() < wide + 0.12:
			var v: Vector3 = (inv as Transform3D).basis * w[2]
			var side := signf(off) if absf(off) > 0.02 else -signf(v.z) if absf(v.z) > 0.01 else 1.0
			var to := at - side * room
			turning = clampf((to - angle) / maxf(d, 0.001), -6.0, 6.0)
			angle = to
	turning = move_toward(turning * (1.0 - 1.6 * d), 0.0, 0.25 * d)
	angle += turning * d
	if absf(angle) > 1.95:
		angle = 1.95 * signf(angle)
		turning *= -0.25
	leaf.rotation.y = -angle * hinge
