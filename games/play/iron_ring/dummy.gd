extends StaticBody3D
## A straw man to try a weapon on: he leans away from a blow and swings back.

const Marks := preload("res://kit/marks.gd")
var lean := Vector2.ZERO
var speed := Vector2.ZERO
var health := 1.0
var tall := 1.8
var _look: Node3D


func _ready() -> void:
	var c := CollisionShape3D.new()
	c.shape = CylinderShape3D.new()
	c.shape.radius = 0.28
	c.shape.height = 1.8
	c.position.y = 0.9
	add_child(c)
	collision_layer = 1
	_look = Lib.make("fantasy_props_megakit/dummy")
	add_child(_look)


func take_hit(share: float, from = null, _why := "", push := 4.0) -> bool:
	var at: Vector3 = from.global_position if from is Node3D else global_position
	var way := (global_position - at)
	way = global_basis.inverse() * Vector3(way.x, 0, way.z).normalized()
	speed += Vector2(way.z, -way.x) * (1.5 + 0.35 * push + 6.0 * share)
	Marks.burst(get_parent(), global_position + Vector3.UP * 1.2, "leaves", 0.7, Color(0.85, 0.72, 0.4))
	return true


func _physics_process(d: float) -> void:
	if speed == Vector2.ZERO and lean == Vector2.ZERO:
		return
	speed += (-90.0 * lean - 4.0 * speed) * d
	lean += speed * d
	if lean.length() < 0.002 and speed.length() < 0.02:
		lean = Vector2.ZERO
		speed = Vector2.ZERO
	_look.rotation = Vector3(clampf(lean.x, -0.6, 0.6), 0, clampf(lean.y, -0.6, 0.6))
