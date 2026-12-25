extends Node3D
## An arrow or a stone on its way: it hurts whatever it meets that can be hurt, and an arrow sticks. Made by hero_fight.gd for "bow" and "throw";
## spells, bombs and the shots of foes are in shots.gd.
##     var a := preload("res://kit/hero_shot.gd").new()
##     a.by = archer    a.share = 0.2    a.kind = "arrow" or "stone"    a.velocity = way * 30.0    a.pull = 9.0  (falls that much, m/s2)
##     add_child(a)     a.global_position = from

signal met(what: Node, where: Vector3)
var by: Node3D
var share := 0.2
var velocity := Vector3.ZERO
var pull := 9.0
var kind := "arrow"  # or "stone"
var push := 3.0
var age := 0.0
var stuck := false
var _q := PhysicsRayQueryParameters3D.new()
var _on: Node3D
var _here := Transform3D()


func _ready() -> void:
	_q.collision_mask = 15
	if by is CollisionObject3D:
		_q.exclude = [by.get_rid()]
	add_child(_figure())


func _physics_process(d: float) -> void:
	age += d
	if stuck:
		if is_instance_valid(_on):
			global_transform = _on.global_transform * _here
		if age > 5.0:
			queue_free()
		return
	var was := global_position
	velocity.y -= pull * d
	global_position += velocity * d
	if velocity.length() > 0.1 and absf(velocity.normalized().y) < 0.99:
		look_at(global_position + velocity)
	_q.from = was
	_q.to = global_position
	var hit := get_world_3d().direct_space_state.intersect_ray(_q)
	if hit:
		_meet(hit)
	elif age > 6.0:
		queue_free()


func _meet(hit: Dictionary) -> void:
	global_position = hit.position - velocity.normalized() * 0.12
	met.emit(hit.collider, hit.position)
	var who: Node3D = preload("res://kit/hero_fight.gd").can_take(hit.collider)
	if who and who != by:
		var why := "hit by " + ("an arrow" if kind == "arrow" else "a " + kind)
		if is_instance_valid(by) and by.get("fight") != null:
			by.fight.hit_by_shot(who, hit.position, share, why, push)
		else:
			who.take_hit(share, by if is_instance_valid(by) else was_from(), why, push)
	if kind != "arrow":
		queue_free()
		return
	stuck = true
	age = 0.0
	_on = hit.collider
	_here = _on.global_transform.affine_inverse() * global_transform


func was_from() -> Vector3:
	return global_position - velocity.normalized()


func _figure() -> Node3D:
	if DisplayServer.get_name() == "headless":
		return Node3D.new()
	if kind == "arrow":
		return Lib.make("adventurers_2.0/arrow_bow")
	var ball := MeshInstance3D.new()
	ball.mesh = SphereMesh.new()
	ball.mesh.radius = 0.09
	ball.mesh.height = 0.17
	ball.material_override = StandardMaterial3D.new()
	ball.material_override.albedo_color = Color(0.5, 0.48, 0.45)
	return ball
