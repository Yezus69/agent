extends CharacterBody3D

var id: int
var team: int
var job: int
var call: String
var base: Vector3
var hp := 1.0
var dead := 0.0
var shield := 0.0
var last_hit := -10.0
var last_fire := -10.0
var flash := -10.0
var gear := 0.0
var reload := 0.0
var rounds: int
var stock: int
var cell := false
var goal := -1
var course := -1
var target := -1
var memory := Vector3.ZERO
var seen := -10.0
var fire := 0.0
var mode := ""
var walk := Vector3.ZERO
var shove := Vector3.ZERO
var aim := Vector3.FORWARD
var sliding := 0.0
var stance := 1.0
var skin: Node3D
var cap: CollisionShape3D
var old := Vector3.ZERO
var low := false
var stand_up := 0.0
var until := 0.0
var knows := -1
var held := -1

func _init(i: int, role: int, home: Vector3):
	id = i
	job = role
	team = int(i >= 5)
	call = ["Rook","Pip","Bo","Fin","Moca","Hex","Snip","Tuff","Gim","Volt"][i]
	base = home
	position = home
	collision_layer = 2 if team == 0 else 4
	collision_mask = 1 | 8
	floor_snap_length = 0.45
	floor_constant_speed = true
	max_slides = 3
	cap = CollisionShape3D.new()
	var s := CapsuleShape3D.new()
	s.radius = 0.47
	s.height = 1.86
	cap.shape = s
	cap.position.y = 0.93
	add_child(cap)

func crouch(value: bool):
	if value == low:
		return
	low = value
	cap.shape.height = 1.09 if low else 1.86
	cap.position.y = cap.shape.height / 2

func motor(d: float):
	var v := Vector3(velocity.x,0,velocity.z)
	var air := not is_on_floor()
	v = v.move_toward(walk, d * (13 if air else (10 if sliding > 0 else 36)))
	velocity = v + shove + Vector3.UP * (minf(velocity.y,18.0) - 24 * d)
	shove = shove.move_toward(Vector3.ZERO, d * 13.0)
	move_and_slide()
	velocity -= shove
	if get_slide_collision_count() > 1:
		for n in get_slide_collision_count():
			var c := get_slide_collision(n)
			var b = c.get_collider()
			if b is RigidBody3D and v.length_squared() > 3:
				b.apply_impulse((v - c.get_normal()) * 0.45, c.get_position() - b.position)
				if not id:
					Yard.did("push")

