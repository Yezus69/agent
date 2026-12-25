extends RefCounted
## SMALL FORMS made by hand: poles, logs, paints. Without pictures nothing is made.

static var seen := DisplayServer.get_name() != "headless"
static var kept := {}


static func part(parent: Node3D, mesh: Mesh, m: Material, at := Vector3.ZERO, turn := Vector3.ZERO, size := Vector3.ONE) -> MeshInstance3D:
	if not seen:
		return null
	var n := MeshInstance3D.new()
	n.mesh = mesh
	n.material_override = m
	n.position = at
	n.rotation = turn
	n.scale = size
	parent.add_child(n)
	return n


static func paint(g: Node3D, words: String, tone := Color.WHITE, scale_ := Vector3.ONE) -> Material:
	var key := words + str(tone) + str(scale_)
	if not kept.has(key):
		var m: StandardMaterial3D
		if words == "":
			m = StandardMaterial3D.new()
			m.roughness = 0.9
		else:
			m = g.isle.p.surface(words).duplicate()
			m.vertex_color_use_as_albedo = false
			m.uv1_scale = scale_
		m.albedo_color = tone
		kept[key] = m
	return kept[key]


static func pole(length: float, radius: float, sides := 9, taper := 1.0) -> Mesh:
	var key := "pole%.2f %.2f %d %.2f" % [length, radius, sides, taper]
	if not kept.has(key):
		var c := CylinderMesh.new()
		c.height = length
		c.top_radius = radius * taper
		c.bottom_radius = radius
		c.radial_segments = sides
		c.rings = 1
		kept[key] = c
	return kept[key]


## A log lying along x: bark around it, light wood at its ends.
static func log_look(g: Node3D, parent: Node3D, length := 2.3, radius := 0.24, at := Vector3.ZERO, turn := Vector3.ZERO) -> Node3D:
	if not seen:
		return null
	var n := Node3D.new()
	n.position = at
	n.rotation = turn
	parent.add_child(n)
	part(n, pole(length, radius, 10, 0.93), paint(g, "bark brown", Color(1.0, 0.92, 0.85), Vector3(2, 1.6, 1)), Vector3.ZERO, Vector3(0, 0, PI / 2))
	for s in [-1.0, 1.0]:
		part(n, pole(0.02, radius * (0.9 if s < 0 else 0.97), 10), paint(g, "", Color("e2c08c")), Vector3(s * (length / 2 + 0.002), 0, 0), Vector3(0, 0, PI / 2))
		part(n, pole(0.024, radius * 0.55, 10), paint(g, "", Color("c99a5e")), Vector3(s * (length / 2 + 0.004), 0, 0), Vector3(0, 0, PI / 2))
	return n


static func box_body(b: RigidBody3D, size: Vector3, at := Vector3.ZERO) -> void:
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = size
	c.position = at
	b.add_child(c)
	b.collision_layer = 8
	b.collision_mask = 1 | 2 | 8


