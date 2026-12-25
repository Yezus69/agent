extends AnimatableBody3D
## Somebody who goes about the town by itself: along points, at a pace, the same with and without pictures.

var town
var fig: Node3D
var seen := DisplayServer.get_name() != "headless"
var way := []
var pace := 1.4
var clip := "idle"
var clip_speed := 1.0
var face := 0.0
var swift := 9.0  # how quickly it turns
var solid: CollisionShape3D


func body(id: String, tall: float, radius := 0.3, colour := {}) -> void:
	sync_to_physics = false
	collision_layer = 4
	collision_mask = 0
	solid = CollisionShape3D.new()
	var s := CylinderShape3D.new()
	s.radius = radius
	s.height = tall
	solid.shape = s
	solid.position.y = tall / 2
	add_child(solid)
	if seen:
		fig = Lib.make(id, tall)
		add_child(fig)
		for m in fig.find_children("*", "MeshInstance3D", true, false):
			for i in m.mesh.get_surface_count():
				var a: Material = m.get_active_material(i)
				if a is BaseMaterial3D:
					for k in colour:
						if k in m.name + "|" + a.resource_name:
							var o: BaseMaterial3D = a.duplicate()
							o.albedo_color = a.albedo_color * colour[k]
							m.set_surface_override_material(i, o)


func at(p: Vector3, yaw := 0.0) -> void:
	position = p
	face = yaw
	rotation.y = yaw


## One step along the way. -> true while it is still going
func walk(d: float) -> bool:
	if way:
		var to: Vector3 = way[0] - global_position
		var long := pace * d
		if Vector2(to.x, to.z).length() > 0.05:
			face = atan2(-to.x, -to.z)
		if to.length() <= long:
			global_position = way.pop_front()
		else:
			global_position += to.normalized() * long
	rotation.y = lerp_angle(rotation.y, face, 1.0 - exp(-swift * d))
	return not way.is_empty()


func look_to(p: Vector3) -> void:
	face = atan2(global_position.x - p.x, global_position.z - p.z)


func show_clip() -> void:
	if fig and is_visible_in_tree():
		Lib.play(fig, clip, 0.2, clip_speed)


func gap(n: Node3D) -> float:
	return n.global_position.distance_to(global_position)
