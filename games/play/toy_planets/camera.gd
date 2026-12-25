extends "res://kit/cam.gd"

func _in_the_way(mesh:MeshInstance3D,to:Vector3) -> bool:
	if mesh.is_in_group("keep_opaque"):return false
	return super(mesh,to)
