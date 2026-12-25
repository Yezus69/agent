extends RefCounted
## Hundreds of pieces of the library, painted in the colours of this town, drawn as few things. Looks only: costs nothing without pictures.

var parent: Node3D
var seen := DisplayServer.get_name() != "headless"
var heap := {}
var paints := {}
const SQUARE := 32.0


func _init(home: Node3D) -> void:
	parent = home


## paint: name of a material of the model -> colour laid over it
func add(id: String, t: Transform3D, paint := {}, tall := 0.0) -> void:
	if not seen:
		return
	var k := "%s|%s|%.2f" % [id, paint, tall]
	if not heap.has(k):
		heap[k] = {"id": id, "paint": paint, "tall": tall, "at": []}
	heap[k].at.append(t)


func painted(m: Material, paint: Dictionary) -> Material:
	if m == null or not paint.has(m.resource_name):
		return m
	var c: Color = paint[m.resource_name]
	var k := "%d|%s" % [m.get_instance_id(), c.to_html()]
	if not paints.has(k):
		var o: BaseMaterial3D = m.duplicate()
		o.albedo_color = Color(m.albedo_color.r * c.r, m.albedo_color.g * c.g, m.albedo_color.b * c.b, m.albedo_color.a)
		paints[k] = o
	return paints[k]


func flush() -> void:
	for k in heap:
		var h: Dictionary = heap[k]
		var n: Node3D = Lib.make(h.id, h.tall)
		for m in meshes(n):
			var mesh: Mesh = m[0].mesh.duplicate()
			for s in mesh.get_surface_count():
				mesh.surface_set_material(s, painted(m[0].get_active_material(s), h.paint))
			var part := {}
			for t in h.at:
				part.get_or_add(Vector2i((Vector2(t.origin.x, t.origin.z) / SQUARE).floor()), []).append(t * m[1])
			for c in part:
				var mm := MultiMesh.new()
				mm.transform_format = MultiMesh.TRANSFORM_3D
				mm.mesh = mesh
				mm.instance_count = part[c].size()
				for i in part[c].size():
					mm.set_instance_transform(i, part[c][i])
				var o := MultiMeshInstance3D.new()
				o.multimesh = mm
				parent.add_child(o)
		n.free()
	heap.clear()


static func meshes(n: Node, t := Transform3D()) -> Array:
	var out := []
	for c in n.get_children():
		if c is Node3D and c.visible:
			var here: Transform3D = t * c.transform
			if c is MeshInstance3D and c.mesh:
				out.append([c, here])
			out += meshes(c, here)
	return out
