extends Node3D
## Small life in the yard, for the eye alone: cocks that peck and run, crows on the walls, people about their work. Decides nothing.

const Look2 := preload("res://play/iron_ring/fighter_look.gd")
const Marks := preload("res://kit/marks.gd")

var q := RandomNumberGenerator.new()
var birds := []  # [node, home, goal, seconds, state]
var crows := []  # [node, home, seconds, fear]
var folk := []  # [node, moves, seconds]


func set_up(luck: int) -> void:
	q.seed = luck


func bird(at: Vector3) -> void:
	var n: Node3D = Lib.make("chicken/lowpoly_rooster_42624411", q.randf_range(0.36, 0.48))
	add_child(n)
	n.global_position = at
	n.rotation.y = q.randf() * TAU
	_far(n, 40.0)
	birds.append([n, at, at, q.randf() * 3.0, "peck"])


func crow(at: Vector3, to: Vector3) -> void:
	var n: Node3D = Lib.make("crow/low_poly_crow_2e24c954", 0.36)
	add_child(n)
	n.global_position = at
	n.rotation.y = atan2(-(to - at).x, -(to - at).z) + q.randf_range(-0.9, 0.9)
	_far(n, 50.0)
	crows.append([n, at, q.randf() * 4.0, 0.0])


## Somebody at his work: he does moves[..] by turns.
func person(id: String, tall: float, at: Transform3D, moves: Array, cloth := [], hand := "", hat := "") -> Node3D:
	var n: Node3D = Lib.make(id, tall)
	add_child(n)
	n.global_transform = at
	if cloth:
		for m in n.find_children("*", "MeshInstance3D", true, false):
			for i in m.mesh.get_surface_count():
				var k: Material = m.get_active_material(i)
				if k is BaseMaterial3D and k.albedo_texture and ("Ranger" in k.resource_name or "Peasant" in k.resource_name):
					var c: BaseMaterial3D = k.duplicate()
					c.albedo_texture = Look2.dye(k.albedo_texture, cloth)
					m.set_surface_override_material(i, c)
	if hand:
		_hold(n, hand)
	_far(n, 60.0)
	Lib.play(n, moves[0], 0.0, q.randf_range(0.85, 1.15))
	folk.append([n, moves, q.randf_range(0.5, 2.5)])
	return n


## Something in his right hand, as the kit does it for heroes: up becomes ahead.
func _hold(n: Node3D, id: String) -> void:
	var bones: Skeleton3D = n.find_children("*", "Skeleton3D", true, false)[0]
	var i := bones.find_bone("hand_r")
	if i < 0:
		return
	var a := BoneAttachment3D.new()
	bones.add_child(a)
	a.bone_idx = i
	var thing: Node3D = Lib.make(id)
	var size: Vector3 = Lib.size(thing)
	var grip := Node3D.new()
	a.add_child(grip)
	grip.add_child(thing)
	thing.position.y = -(0.4 if size.y > 1.5 else 0.12) * size.y
	var rest := n.global_transform.affine_inverse() * bones.global_transform * bones.get_bone_global_rest(i)
	grip.transform = Transform3D(rest.basis.orthonormalized().inverse() * Basis.from_euler(Vector3(-PI / 2, 0, 0)), Vector3.ZERO)


func _far(n: Node3D, far: float) -> void:
	for m in n.find_children("*", "GeometryInstance3D", true, false):
		m.visibility_range_end = far


func _process(d: float) -> void:
	var me = Yard.me
	if not is_instance_valid(me):
		return
	var here: Vector3 = me.global_position
	if here.length() > 40.0:
		return
	for b in birds:
		var n: Node3D = b[0]
		b[3] -= d
		var off := n.global_position - here
		off.y = 0
		if off.length() < 2.2 and b[4] != "run":
			b[4] = "run"
			b[3] = 1.1
			b[2] = n.global_position + off.normalized().rotated(Vector3.UP, q.randf_range(-0.6, 0.6)) * 3.0
			if (b[2] - b[1]).length() > 4.5:
				b[2] = b[1]
		elif b[3] <= 0.0:
			b[4] = ["peck", "peck", "look", "walk"][q.randi() % 4]
			b[3] = q.randf_range(0.8, 3.0)
			if b[4] == "walk":
				b[2] = b[1] + Vector3(q.randf_range(-1.8, 1.8), 0, q.randf_range(-1.8, 1.8))
		var up := 0.0
		if b[4] in ["run", "walk"]:
			var to: Vector3 = b[2] - n.global_position
			to.y = 0
			if to.length() > 0.12:
				var fast := 3.4 if b[4] == "run" else 0.7
				n.global_position += to.normalized() * fast * d
				n.rotation.y = lerp_angle(n.rotation.y, atan2(to.x, to.z), minf(1.0, 9.0 * d))
				up = absf(sin(Time.get_ticks_msec() * (0.024 if b[4] == "run" else 0.012))) * 0.05
		n.position.y = b[1].y + up
		n.rotation.x = lerpf(n.rotation.x, (0.75 + 0.25 * sin(Time.get_ticks_msec() * 0.02)) if b[4] == "peck" and fmod(b[3], 0.9) < 0.55 else 0.0, minf(1.0, 12.0 * d))
	for c in crows:
		var n: Node3D = c[0]
		c[2] -= d
		if c[2] <= 0.0:
			c[2] = q.randf_range(1.0, 5.0)
			n.rotation.y += q.randf_range(-0.9, 0.9)
			c[3] = 0.25
		c[3] = maxf(0.0, c[3] - d)
		n.position.y = c[1].y + sin(c[3] / 0.25 * PI) * 0.09
	for f in folk:
		f[2] -= d
		if f[2] <= 0.0:
			var move: String = f[1][q.randi() % f[1].size()]
			f[2] = q.randf_range(1.2, 3.2) if move not in ["attack1", "attack2", "block", "heavy"] else q.randf_range(0.8, 1.2)
			Lib.play(f[0], move, 0.25, q.randf_range(0.85, 1.15))
