extends AnimatableBody3D
## Iron bars in a gate: they rise out of the floor when a duel begins and sink again when it is over.

var shut := false
var high := 2.7
var _at := 0.0  # 0 across the way, 1 sunk
var _home := Vector3.ZERO


func set_up(where: Transform3D, wide: float, tall: float, iron: Material) -> void:
	high = tall
	sync_to_physics = false
	collision_layer = 1
	collision_mask = 0
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(wide, tall, 0.16)
	c.position.y = tall / 2
	add_child(c)
	global_transform = where
	_home = where.origin
	_at = 1.0
	add_to_group("clear")
	if DisplayServer.get_name() != "headless":
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		var n := roundi(wide / 0.32)
		for i in n:
			var bar := BoxMesh.new()
			bar.size = Vector3(0.065, tall, 0.065)
			st.append_from(bar, 0, Transform3D(Basis(), Vector3(wide * ((i + 0.5) / n - 0.5), tall / 2, 0)))
			var tip := CylinderMesh.new()
			tip.top_radius = 0.0
			tip.bottom_radius = 0.055
			tip.height = 0.16
			tip.radial_segments = 6
			tip.rings = 0
			st.append_from(tip, 0, Transform3D(Basis(), Vector3(wide * ((i + 0.5) / n - 0.5), tall + 0.06, 0)))
		for i in 4:
			var bar := BoxMesh.new()
			bar.size = Vector3(wide, 0.075, 0.05)
			st.append_from(bar, 0, Transform3D(Basis(), Vector3(0, tall * (i + 0.6) / 4.2, 0)))
		var m := MeshInstance3D.new()
		m.mesh = st.commit()
		m.material_override = iron
		add_child(m)
	_put()


func is_open() -> bool:
	return not shut


func _put() -> void:
	global_position = _home - Vector3.UP * (high + 0.12) * _at


func _physics_process(d: float) -> void:
	var to := 0.0 if shut else 1.0
	if _at != to:
		_at = move_toward(_at, to, d * (2.6 if shut else 0.7))
		_put()
		if _at == 0.0 and Yard.game.get("cam"):
			Yard.game.cam.shake(0.12)
