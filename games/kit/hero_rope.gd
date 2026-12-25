extends Node3D
## A ROPE TO SWING ON. It hangs down from its origin. A body made with hero.gd that comes near it in the air takes hold by itself; pushing
## the stick along with the movement swings it higher, the jump button lets go and flies on as fast as it swung, crouch just lets go.
##
##     const Rope := preload("res://kit/hero_rope.gd")
##     var rope := Rope.new(5.0)            # metres long
##     rope.position = Vector3(0, 8, -4)    # where it is tied
##     add_child(rope)                      # a road over it for the teacher:  Yard.road("ledge a", "ledge b", "jump")
##
## Good measures: tied 1 to 2 m higher than it is long above the ground one falls to, a gap of 1.2 to 1.6 times its length.

var long := 5.0
var at := Vector3.DOWN  ## the way it hangs now, one long
var speed := Vector3.ZERO  ## of a point one metre down, when nobody holds it
var by: Node3D  ## who holds it
var _knot: Node3D


func _init(length := 5.0) -> void:
	long = length


func _ready() -> void:
	add_to_group("rope")
	if DisplayServer.get_name() == "headless":
		return
	_knot = Node3D.new()
	add_child(_knot)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.62, 0.47, 0.28)
	mat.distance_fade_mode = BaseMaterial3D.DISTANCE_FADE_PIXEL_DITHER  # not in the way when the camera is close
	mat.distance_fade_min_distance = 1.0
	mat.distance_fade_max_distance = 2.4
	for part in [[0.035, long, 0.5 * long], [0.07, 0.12, long - 0.1], [0.055, 0.08, 0.72 * long], [0.055, 0.08, 0.45 * long]]:
		var m := MeshInstance3D.new()
		m.mesh = CylinderMesh.new()
		m.mesh.top_radius = part[0]
		m.mesh.bottom_radius = part[0]
		m.mesh.height = part[1]
		m.mesh.radial_segments = 8
		m.mesh.rings = 1
		m.position.y = -part[2]
		m.material_override = mat
		_knot.add_child(m)


func _physics_process(d: float) -> void:
	if not is_instance_valid(by) or by.get("mode") != "swing":
		by = null
		speed += (Vector3.DOWN - at * at.dot(Vector3.DOWN)) * 9.8 / long * d
		speed *= 1.0 - 0.6 * d
		at = (at + speed * d).normalized()
		speed -= at * speed.dot(at)
	if _knot:
		_knot.basis = Basis(Quaternion(Vector3.DOWN, at))


## The place on it nearest to a point: [metres down the rope, metres away].
func near(p: Vector3) -> Array:
	var way := p - global_position
	var down := clampf(way.dot(at), 0.8, long - 0.15)
	return [down, way.distance_to(at * down)]
