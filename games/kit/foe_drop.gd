extends Area3D
## What a beaten foe leaves (made by foe.gd from its setting "drops"): hops out, lies there turning, is taken by walking over it.
## "heart" gives back a fifth of the health, everything else is a treat of that name ("coin", "gem"). Gone after 20 seconds.

const Marks := preload("res://kit/marks.gd")
var what := "coin"
var velocity := Vector3.ZERO
var age := 0.0
var lies := false
var skin: Node3D


func _ready() -> void:
	Yard.thing(self, what, {"good": true, "size": Vector3.ONE * 0.5})
	if not Marks.seen:
		return
	skin = Lib.make(what, 0.45) if not Lib.find(what).is_empty() else null
	if skin:
		add_child(skin)
	else:
		skin = Label3D.new()
		skin.text = "♥" if what == "heart" else "●"
		skin.font_size = 160
		skin.outline_size = 30
		skin.pixel_size = 0.004
		skin.modulate = Color(1, 0.2, 0.25) if what == "heart" else Color(1, 0.85, 0.2)
		skin.position.y = 0.35
		skin.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		add_child(skin)


func _process(_d: float) -> void:
	if skin:
		skin.rotation.y = age * 3.0
		skin.position.y = 0.25 + 0.08 * sin(age * 4.0)
		skin.visible = age < 16.0 or fmod(age, 0.3) < 0.15


func _physics_process(d: float) -> void:
	age += d
	if age > 20.0:
		queue_free()
		return
	if not lies:
		velocity.y -= 16.0 * d
		var q := PhysicsRayQueryParameters3D.create(global_position + Vector3(0, 0.2, 0), global_position + velocity * d - Vector3(0, 0.05, 0), 9)
		var hit := get_world_3d().direct_space_state.intersect_ray(q)
		if hit and hit.normal.y > 0.5 and velocity.y < 0.0:
			global_position = hit.position + Vector3(0, 0.05, 0)
			lies = true
		elif hit:
			velocity = Vector3(-velocity.x * 0.4, velocity.y, -velocity.z * 0.4)
		else:
			global_position += velocity * d
	if age > 0.35 and is_instance_valid(Yard.me) and global_position.distance_to(Yard.me.global_position + Vector3(0, 0.4, 0)) < 1.0:
		if what == "heart":
			if Yard.me.has_method("heal"):
				Yard.me.heal(0.2, "found a heart")
			else:
				Yard.heal(0.2, "found a heart")
		else:
			Yard.treat(what)
		Marks.burst(get_parent(), global_position + Vector3(0, 0.4, 0), "stars", 0.8)
		queue_free()
