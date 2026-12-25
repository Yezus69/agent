extends "res://play/errand_town/walker.gd"
## A horse and wagon on the high street. It does not stop for anybody.

var game
var from := Vector3.ZERO
var to := Vector3.ZERO
var speed := 4.0
var wait := 3.0
var pause := Vector2(6, 14)
var horse: Node3D
var hit := 0.0
var called := false
const LONG := 3.6  # from the middle to the nose of the horse


func start(a: Vector3, b: Vector3, white: bool) -> void:
	from = a
	to = b
	sync_to_physics = false
	collision_layer = 4
	collision_mask = 0
	solid = CollisionShape3D.new()
	var s := BoxShape3D.new()
	s.size = Vector3(1.7, 1.6, 6.4)
	solid.shape = s
	solid.position = Vector3(0, 0.95, -0.3)
	add_child(solid)
	if seen:
		var w := Lib.make("medieval_village_megakit/prop_wagon")
		w.position.z = 1.5
		add_child(w)
		horse = Lib.make("ultimate_animated_animals/horse_white" if white else "ultimate_animated_animals/horse", 1.9)
		horse.position.z = -2.2
		add_child(horse)
		for i in 3:
			var q := Lib.make(["fantasy_props_megakit/barrel", "fantasy_props_megakit/crate_wooden", "fantasy_props_megakit/bag"][i])
			q.position = Vector3(0.15 * (i - 1), 0.85, 0.6 + 0.85 * i)
			add_child(q)
		var man := Lib.make("people/villager_man_2", 1.7)
		man.position = Vector3(0, 0.75, -0.35)
		add_child(man)
		Lib.play(man, "sit")
	at(from, 0)
	Yard.thing(self, "wagon", {"hurts": true, "size": Vector3(2.0, 2.2, 7.0)})
	_away()


func _away() -> void:
	visible = false
	solid.disabled = true
	wait = Yard.r.randf_range(pause.x, pause.y)
	var c := from
	from = to
	to = c
	global_position = from + Vector3(signf(from.x) * 6.0, 0, 0)  # outside, behind the gate
	face = atan2(from.x - to.x, from.z - to.z)
	rotation.y = face
	called = false


func _physics_process(d: float) -> void:
	hit -= d
	if wait > 0.0:
		wait -= d
		if wait < 1.5 and not visible:  # the gate opens first
			if game.hour > 22.0:
				wait = 20.0
				return
			visible = true
			solid.disabled = false
		return
	var way_ := (to - from).normalized()
	global_position += way_ * speed * d
	if (to - global_position).dot(way_) < -11.0:  # well outside, and the gate shut behind it
		_away()
		return
	var h: Node3D = game.hero
	var o: Vector3 = global_transform.affine_inverse() * h.global_position
	if absf(o.y) < 1.6 and absf(o.x) < 1.25 and o.z < -LONG + 0.9 and o.z > -LONG - 0.5 and hit <= 0.0:
		hit = 1.5
		h.take_hit(0.3, global_position, "run over by a wagon", 9.0)
		h.velocity = Basis(Vector3.UP, rotation.y) * Vector3(7.0 if o.x >= 0 else -7.0, 4.0, -2.0)
	elif not called and absf(o.y) < 1.5 and absf(o.x) < 2.2 and o.z < 0.0 and o.z > -13.0:
		called = true
		game.hud.pop("MAKE WAY!", global_position + Vector3(0, 3.0, 0), Color("#ffe070"))
	if horse:
		Lib.play(horse, "run" if speed > 4.5 else "walk", 0.2, 1.0 if speed > 4.5 else speed / 1.6)
