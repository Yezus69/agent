extends Node3D
## Those who watch: only for the eye, they decide nothing. They stand on the steps, shift about, and cheer when something happens.

const Marks := preload("res://kit/marks.gd")
const Look2 := preload("res://play/iron_ring/fighter_look.gd")
const FOLK := ["people/villager_man", "people/villager_man_2", "people/villager_man_3", "people/villager_woman", "people/villager_woman_2", "people/villager_woman_3", "people/ranger_man_2", "people/ranger_woman_2"]
const CLOTH := [[0.03, 1.0, 1.1, 0.06], [0.58, 0.9, 1.1, 0.6], [0.12, 0.9, 1.25, 0.1], [0.78, 0.7, 1.0, 0.08], [0.33, 0.7, 1.1, 0.09], [0.52, 0.6, 1.2, 0.07]]

var folk := {}  # ring -> [[node, seconds until it changes, joy]]
var q := RandomNumberGenerator.new()
var joy := {}


func add(ring: Node3D, luck: int) -> void:
	q.seed = luck
	folk[ring] = []
	joy[ring] = 0.0
	for i in ring.seats.size():
		var n: Node3D = Lib.make(FOLK[q.randi() % FOLK.size()], q.randf_range(1.58, 1.84))
		if i % 3:  # so many people are dear to draw
			n.free()
			continue
		add_child(n)
		n.global_position = ring.seats[i]
		var to: Vector3 = ring.global_position - ring.seats[i]
		n.rotation.y = atan2(-to.x, -to.z) + q.randf_range(-0.2, 0.2)
		_dye(n, CLOTH[q.randi() % CLOTH.size()])
		for m in n.find_children("*", "GeometryInstance3D", true, false):
			m.visibility_range_end = 40.0
			m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		Lib.play(n, "idle", 0.0, q.randf_range(0.8, 1.2))
		folk[ring].append([n, q.randf_range(0.0, 3.0), 0.0])


func _dye(n: Node3D, how: Array) -> void:
	for m in n.find_children("*", "MeshInstance3D", true, false):
		for i in m.mesh.get_surface_count():
			var k: Material = m.get_active_material(i)
			if k is BaseMaterial3D and k.albedo_texture and ("Ranger" in k.resource_name or "Peasant" in k.resource_name):
				var c: BaseMaterial3D = k.duplicate()
				c.albedo_texture = Look2.dye(k.albedo_texture, how)
				m.set_surface_override_material(i, c)


func cheer(ring: Node3D, much: float) -> void:
	joy[ring] = maxf(joy.get(ring, 0.0), much)


func _process(d: float) -> void:
	var me = Yard.me
	if not is_instance_valid(me):
		return
	for ring in folk:
		var near: bool = ring.global_position.distance_to(me.global_position) < 45.0
		joy[ring] = maxf(0.0, joy[ring] - d)
		for f in folk[ring]:
			var n: Node3D = f[0]
			if n.visible != near:
				n.visible = near
				n.process_mode = Node.PROCESS_MODE_INHERIT if near else Node.PROCESS_MODE_DISABLED
			if not near:
				continue
			f[1] -= d
			if joy[ring] > 0.0 and f[2] <= 0.0 and f[1] < 2.4:
				f[2] = q.randf_range(1.0, 2.2)
				f[1] = f[2]
				Lib.play(n, "cheer" if q.randf() < 0.7 else "wave", 0.2, q.randf_range(0.9, 1.3))
			elif f[1] <= 0.0:
				f[2] = 0.0
				f[1] = q.randf_range(1.5, 5.0)
				var luck := q.randf()
				Lib.play(n, "idle" if luck < 0.6 else "talk" if luck < 0.75 else "yes" if luck < 0.85 else "wave", 0.3, q.randf_range(0.8, 1.2))
