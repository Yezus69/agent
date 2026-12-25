extends Node3D
## The two arms seen in first person: a robot's (white shells, dark joints, three fingers and a thumb) or a person's (sleeve and hand).
## They follow hero.hands.arms, or hold a weapon in front of the camera (then `fixed` has a place for each hand, seen from the eye, and
## this node hangs on the camera). Only looks. Made by hero_look.gd.

var hero: CharacterBody3D
var fixed := {}
var _side := {}
var _robot := true


func _ready() -> void:
	top_level = fixed.is_empty()
	if top_level:
		global_transform = Transform3D.IDENTITY  # its parts are placed in the world
	_robot = hero.s.hands == "robot"
	if DisplayServer.get_name() == "headless":
		return
	var shell := _stuff(Color(0.9, 0.91, 0.93), 0.05, 0.32) if _robot else _stuff(Color(0.24, 0.36, 0.55), 0.0, 0.95)
	var joint := _stuff(Color(0.13, 0.14, 0.16), 0.5, 0.45) if _robot else shell
	var skin := _stuff(Color(0.2, 0.21, 0.24), 0.2, 0.6) if _robot else _stuff(Color(0.87, 0.66, 0.53), 0.0, 0.6)
	var mark := _stuff(Color(1.0, 0.5, 0.12), 0.0, 0.4)
	for side in ["left", "right"]:
		var x := -1.0 if side == "left" else 1.0
		var o := {"upper": Node3D.new(), "fore": Node3D.new(), "hand": Node3D.new(), "fingers": []}
		for k in ["upper", "fore", "hand"]:
			add_child(o[k])
		_tube(o.upper, 0.062, 0.05, 0.3, shell)
		_tube(o.fore, 0.052 if _robot else 0.06, 0.038 if _robot else 0.05, 0.27, shell)
		_ball(o.fore, 0.055, Vector3.ZERO, joint)
		if _robot:
			_ring(o.fore, 0.047, 0.03, Vector3(0, 0, -0.2), mark)
			_ball(o.hand, 0.04, Vector3.ZERO, joint)
		else:
			_ring(o.fore, 0.056, 0.03, Vector3(0, 0, -0.26), _stuff(Color(0.85, 0.85, 0.82), 0.0, 0.9))
		_slab(o.hand, Vector3(0.078, 0.034, 0.09), Vector3(0, 0, -0.055), shell if _robot else skin)
		for i in (3 if _robot else 4):
			var wide := (3 if _robot else 4) - 1
			var f := _finger(o.hand, Vector3((float(i) / wide - 0.5) * 0.062, 0, -0.1), skin, 0.0125 if _robot else 0.011, 0.045 - (0.006 if i in [0, wide] else 0.0))
			o.fingers.append({"node": f, "turn": Vector3(-1, 0, 0)})
		var thumb := _finger(o.hand, Vector3(-0.045 * x, -0.005, -0.045), skin, 0.013, 0.04)
		thumb.rotation = Vector3(0, 0.9 * x, 0)
		o.fingers.append({"node": thumb, "turn": Vector3(-0.6, -0.5 * x, 0)})
		_side[side] = o


func _stuff(c: Color, metal: float, rough: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.metallic = metal
	m.roughness = rough
	return m


func _put(to: Node3D, mesh: Mesh, at: Vector3, m: Material) -> MeshInstance3D:
	var p := MeshInstance3D.new()
	p.mesh = mesh
	p.position = at
	p.material_override = m
	to.add_child(p)
	return p


func _tube(to: Node3D, thick: float, thin: float, long: float, m: Material) -> void:
	var c := CylinderMesh.new()
	c.bottom_radius = thick
	c.top_radius = thin
	c.height = long
	_put(to, c, Vector3(0, 0, -0.5 * long), m).rotation.x = -PI / 2
	_ball(to, thin, Vector3(0, 0, -long), m)


func _ball(to: Node3D, big: float, at: Vector3, m: Material) -> void:
	var c := SphereMesh.new()
	c.radius = big
	c.height = 2.0 * big
	_put(to, c, at, m)


func _ring(to: Node3D, big: float, long: float, at: Vector3, m: Material) -> void:
	var c := CylinderMesh.new()
	c.bottom_radius = big
	c.top_radius = big
	c.height = long
	_put(to, c, at, m).rotation.x = -PI / 2


func _slab(to: Node3D, size: Vector3, at: Vector3, m: Material) -> void:
	var c := SphereMesh.new()
	c.radius = 0.5
	c.height = 1.0
	_put(to, c, at, m).scale = size * Vector3(1.25, 1.5, 1.35)


func _finger(to: Node3D, at: Vector3, m: Material, thick: float, long: float) -> Node3D:
	var root := Node3D.new()
	root.position = at
	to.add_child(root)
	var a := CapsuleMesh.new()
	a.radius = thick
	a.height = long + thick
	_put(root, a, Vector3(0, 0, -0.5 * long), m).rotation.x = PI / 2
	var tip := Node3D.new()
	tip.position.z = -long
	root.add_child(tip)
	_put(tip, a, Vector3(0, 0, -0.45 * long), m).rotation.x = PI / 2
	root.set_meta("tip", tip)
	return root


func step(_d: float) -> void:
	if _side.is_empty():
		return
	visible = hero.look.hidden and hero.mode != "off"
	if not visible:
		return
	var eye: Transform3D = Transform3D(Basis(Vector3.UP, hero.view), hero.eye()) if fixed.is_empty() else Transform3D()
	for side in ["left", "right"]:
		if fixed.is_empty():
			_put_arm(side, eye, hero.hands.arms[side].pose, hero.hands.arms[side].grip)
		elif fixed.has(side):
			_put_arm(side, eye, fixed[side], 1.0)
		else:
			for k in ["upper", "fore", "hand"]:
				_side[side][k].visible = false


## eye: where the eyes are, turned the way they look; pose: where the palm is; grip: 0 open to 1 closed.
func _put_arm(side: String, eye: Transform3D, pose: Transform3D, grip: float) -> void:
	var x := -1.0 if side == "left" else 1.0
	var o: Dictionary = _side[side]
	var root: Vector3 = eye * (Vector3(0.24 * x, -0.34, 0.06) * hero.s.tall / 1.55)
	var hand := pose.origin + pose.basis * Vector3(0, 0, 0.07)
	var way := hand - root
	var far := clampf(way.length(), 0.2, 2.0)
	var long := 0.3
	var fore := maxf(0.27, far - long * 0.98)  # the forearm slides out when it must reach far
	var k := clampf((long * long + far * far - fore * fore) / (2.0 * long * far), -1.0, 1.0)
	way = way.normalized()
	var out := (eye.basis * Vector3(0.7 * x, -0.8, 0)).normalized()
	out = (out - way * out.dot(way)).normalized()
	var elbow := root + way * long * k + out * long * sqrt(maxf(0.0, 1.0 - k * k))
	o.upper.transform = Transform3D(_along(elbow - root), root)
	o.fore.transform = Transform3D(_along(hand - elbow).scaled_local(Vector3(1, 1, elbow.distance_to(hand) / 0.27)), elbow)
	o.hand.transform = Transform3D(pose.basis * Basis.from_euler(Vector3(0.12, 0.25 * x, -0.9 * x * (0.35 + 0.65 * grip))), hand)
	for f in o.fingers:
		var bend: float = lerpf(0.22, 1.0, grip)
		var base: Vector3 = Vector3(0, 0.9 * x, 0) if f == o.fingers[-1] else Vector3.ZERO
		f.node.rotation = base + f.turn * bend
		f.node.get_meta("tip").rotation = f.turn * bend * 0.9


func _along(v: Vector3) -> Basis:
	if v.length_squared() < 1e-8:
		return Basis()
	return Basis.looking_at(v, Vector3.UP if absf(v.normalized().y) < 0.98 else Vector3.RIGHT)
