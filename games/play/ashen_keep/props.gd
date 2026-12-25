extends RefCounted

const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const Make := preload("res://kit/items_make.gd")


class CampFire extends Node3D:
	signal kindled(fire)
	signal rested(fire)

	var fire_name := "Camp Fire"
	var lit := false
	var reach := 2.4
	var _lamp: Node3D
	var _ring: Node3D
	var _ember_m: StandardMaterial3D
	var _seen := DisplayServer.get_name() != "headless"

	func setup(name_: String, start_lit: bool) -> void:
		fire_name = name_
		lit = start_lit
		add_to_group("use")
		_build_look()
		_apply_lit()
		Yard.thing(self, "camp fire", {"good": true, "use": true, "size": Vector3(1.8, 1.4, 1.8)})

	func _build_look() -> void:
		# Solid stone base collider
		var body := StaticBody3D.new()
		var col := CollisionShape3D.new()
		var cyl := CylinderShape3D.new()
		cyl.radius = 0.72
		cyl.height = 0.45
		col.shape = cyl
		col.position.y = 0.22
		body.add_child(col)
		add_child(body)
		if not _seen:
			return
		var fire_base := Lib.make("survival/bonfire", 0.55)
		if fire_base:
			add_child(fire_base)
		var sword := Lib.make("medievalweapons/sword_big", 1.65)
		if sword:
			sword.position = Vector3(0.0, 0.26, 0.0)
			sword.rotation = Vector3(0.14, 0.45, PI + 0.12)
			add_child(sword)
		# Ring of weathered stones around ash bed
		var stone_m := Lib.surface("rock cliff", null, 1.4)
		for i in 8:
			var a := TAU * i / 8.0
			var rock := MeshInstance3D.new()
			var m := BoxMesh.new()
			m.size = Vector3(0.32, 0.20, 0.24)
			rock.mesh = m
			rock.material_override = stone_m
			rock.position = Vector3(cos(a) * 0.78, 0.09, sin(a) * 0.78)
			rock.rotation = Vector3(0.12 * sin(a * 3.0), -a, 0.1 * cos(a * 2.0))
			add_child(rock)
		# Ash & glowing coal mound
		var coals := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.42
		cm.bottom_radius = 0.65
		cm.height = 0.16
		coals.mesh = cm
		_ember_m = StandardMaterial3D.new()
		_ember_m.albedo_color = Color(0.18, 0.14, 0.13)
		_ember_m.roughness = 0.95
		_ember_m.emission_enabled = true
		_ember_m.emission = Color(1.0, 0.36, 0.08)
		_ember_m.emission_energy_multiplier = 2.4 if lit else 0.25
		coals.material_override = _ember_m
		coals.position.y = 0.08
		add_child(coals)
		_lamp = Look.lamp("fire", self, Vector3(0, 0.15, 0), {"model": false, "power": 1.35, "reach": 12.5, "color": Color(1.0, 0.56, 0.22)})
		_ring = Look.ring(self, Color(1.0, 0.62, 0.22), 1.05)

	func _apply_lit() -> void:
		if not _seen:
			return
		if is_instance_valid(_lamp):
			_lamp.on = lit
		if is_instance_valid(_ring):
			_ring.visible = lit
		if _ember_m:
			_ember_m.emission_energy_multiplier = 2.6 if lit else 0.3

	func hint() -> String:
		return "Rest at %s" % fire_name if lit else "Kindle %s" % fire_name

	func use(_by: Node = null) -> bool:
		if not lit:
			lit = true
			_apply_lit()
			Marks.burst(get_parent(), global_position + Vector3(0, 0.5, 0), "sparks", 1.8, Color(1.0, 0.65, 0.2))
			Marks.wave(get_parent(), global_position, 4.5, 0.55, Color(1.0, 0.58, 0.18), 0.7)
			kindled.emit(self)
		else:
			Marks.burst(get_parent(), global_position + Vector3(0, 0.5, 0), "stars", 1.2, Color(1.0, 0.72, 0.28))
			Marks.wave(get_parent(), global_position, 3.2, 0.45, Color(1.0, 0.7, 0.25), 0.5)
			rested.emit(self)
		return true


class ShortcutGate extends Node3D:
	signal opened(gate)
	signal blocked(gate)

	var gate_name := "Iron Shortcut Gate"
	var wide := 2.8
	var high := 3.2
	var is_open := false
	var far_dir := Vector3.FORWARD  # world-space direction of the unlockable side
	var reach := 2.6
	var _bar_body: StaticBody3D
	var _bar_col: CollisionShape3D
	var _open_t := 0.0
	var _seen := DisplayServer.get_name() != "headless"
	var _lantern: Node3D
	var _framed := false

	func setup(name_: String, w: float, h: float, yaw: float, far_world_dir: Vector3, framed := false) -> void:
		gate_name = name_
		wide = w
		high = h
		rotation.y = yaw
		far_dir = Vector3(far_world_dir.x, 0.0, far_world_dir.z).normalized()
		_framed = framed
		add_to_group("use")
		_build()
		set_physics_process(false)
		Yard.thing(self, "shortcut gate", {"use": true, "size": Vector3(wide, high, 0.6)})

	func _build() -> void:
		_bar_body = StaticBody3D.new()
		_bar_col = CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(wide, high, 0.36)
		_bar_col.shape = box
		_bar_col.position.y = high * 0.5
		_bar_body.add_child(_bar_col)
		add_child(_bar_body)
		if not _seen:
			return
		if _framed:
			var stone := Lib.surface("stone_wall/rough_block_wall_diff", null, 2.2)
			for s: float in [-1.0, 1.0]:
				var jamb := MeshInstance3D.new()
				var jm := BoxMesh.new()
				jm.size = Vector3(0.42, high + 0.35, 0.62)
				jamb.mesh = jm
				jamb.material_override = stone
				jamb.position = Vector3(s * (wide * 0.5 + 0.18), (high + 0.35) * 0.5, 0)
				add_child(jamb)
			var lintel := MeshInstance3D.new()
			var ltm := BoxMesh.new()
			ltm.size = Vector3(wide + 0.96, 0.48, 0.72)
			lintel.mesh = ltm
			lintel.material_override = stone
			lintel.position = Vector3(0, high + 0.24, 0)
			add_child(lintel)
		var iron := Lib.surface("rusty metal", null, 1.2)
		var n_bars := maxi(5, roundi(wide / 0.34))
		for i in n_bars:
			var x := -wide * 0.46 + wide * 0.92 * float(i) / float(n_bars - 1)
			var bar := MeshInstance3D.new()
			var c := CylinderMesh.new()
			c.top_radius = 0.04
			c.bottom_radius = 0.04
			c.height = high - 0.1
			bar.mesh = c
			bar.material_override = iron
			bar.position = Vector3(x, high * 0.5, 0)
			_bar_body.add_child(bar)
		for y: float in [0.35, high * 0.5, high - 0.25]:
			var rail := MeshInstance3D.new()
			var b := BoxMesh.new()
			b.size = Vector3(wide - 0.06, 0.12, 0.11)
			rail.mesh = b
			rail.material_override = iron
			rail.position = Vector3(0, y, 0)
			_bar_body.add_child(rail)
		# Visible wooden/iron latch bar on the far side so player can tell which side opens it!
		var local_far := global_transform.basis.inverse() * far_dir
		var z_sign := 1.0 if local_far.z >= 0.0 else -1.0
		var latch := MeshInstance3D.new()
		var lm := BoxMesh.new()
		lm.size = Vector3(wide * 0.65, 0.16, 0.14)
		latch.mesh = lm
		latch.material_override = Lib.surface("dark wood", null, 1.0)
		latch.position = Vector3(0, 1.25, z_sign * 0.16)
		_bar_body.add_child(latch)
		_lantern = Look.lamp("torch", self, Vector3(wide * 0.42, 1.85, z_sign * 0.45), {"model": false, "power": 1.1, "reach": 6.5, "color": Color(1.0, 0.72, 0.35)})

	func on_far_side(who: Node3D) -> bool:
		if not is_instance_valid(who):
			return false
		var rel := who.global_position - global_position
		return Vector3(rel.x, 0.0, rel.z).dot(far_dir) > -0.15

	func hint() -> String:
		if is_open:
			return ""
		if is_instance_valid(Yard.me) and on_far_side(Yard.me):
			return "Unbar %s" % gate_name
		return "Barred from the other side"

	func use(by: Node = null) -> bool:
		if is_open:
			return false
		if by is Node3D and not on_far_side(by):
			Marks.burst(get_parent(), global_position + Vector3(0, 1.3, 0), "sparks", 0.5)
			blocked.emit(self)
			return false
		force_open()
		return true

	func force_open() -> void:
		if is_open:
			return
		is_open = true
		remove_from_group("use")
		_bar_col.set_deferred("disabled", true)
		_bar_col.disabled = true
		set_physics_process(true)
		Marks.burst(get_parent(), global_position + Vector3(0, 1.4, 0), "dust", 1.5)
		Marks.burst(get_parent(), global_position + Vector3(0, 1.4, 0), "sparks", 1.2, Color(1.0, 0.78, 0.3))
		opened.emit(self)

	func _physics_process(d: float) -> void:
		if is_open and _open_t < 1.0:
			_open_t = minf(1.0, _open_t + d * 1.1)
			_bar_body.position.y = (high - 0.15) * smoothstep(0.0, 1.0, _open_t)
			if _open_t >= 1.0:
				set_physics_process(false)


class Portcullis extends Node3D:
	signal raised(gate)

	var is_open := false
	var wide := 4.0
	var high := 4.0
	var _bar_body: StaticBody3D
	var _bar_col: CollisionShape3D
	var _open_t := 0.0
	var _seen := DisplayServer.get_name() != "headless"

	func setup(w: float, h: float, yaw: float, start_open: bool) -> void:
		wide = w
		high = h
		rotation.y = yaw
		is_open = start_open
		_build()
		set_physics_process(false)
		if is_open:
			_open_t = 1.0
			_bar_col.disabled = true
			_bar_body.position.y = high - 0.15

	func _build() -> void:
		_bar_body = StaticBody3D.new()
		_bar_col = CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(wide, high, 0.4)
		_bar_col.shape = box
		_bar_col.position.y = high * 0.5
		_bar_body.add_child(_bar_col)
		add_child(_bar_body)
		if not _seen:
			return
		var iron := Lib.surface("rusty metal", null, 1.4)
		var n := maxi(7, roundi(wide / 0.42))
		for i in n:
			var x := -wide * 0.46 + wide * 0.92 * float(i) / float(n - 1)
			var bar := MeshInstance3D.new()
			var c := CylinderMesh.new()
			c.top_radius = 0.055
			c.bottom_radius = 0.055
			c.height = high
			bar.mesh = c
			bar.material_override = iron
			bar.position = Vector3(x, high * 0.5, 0)
			_bar_body.add_child(bar)
		for y: float in [0.45, high * 0.45, high * 0.85]:
			var beam := MeshInstance3D.new()
			var bm := BoxMesh.new()
			bm.size = Vector3(wide, 0.16, 0.16)
			beam.mesh = bm
			beam.material_override = iron
			beam.position = Vector3(0, y, 0)
			_bar_body.add_child(beam)

	func open_gate() -> void:
		if is_open:
			return
		is_open = true
		_bar_col.disabled = true
		set_physics_process(true)
		Marks.burst(get_parent(), global_position + Vector3(0, 0.4, 0), "dust", 2.0)
		raised.emit(self)

	func _physics_process(d: float) -> void:
		if is_open and _open_t < 1.0:
			_open_t = minf(1.0, _open_t + d * 0.85)
			_bar_body.position.y = (high - 0.25) * smoothstep(0.0, 1.0, _open_t)
			if _open_t >= 1.0:
				set_physics_process(false)


class GateWinch extends Node3D:
	signal pulled(winch)

	var target_gate: Portcullis
	var done := false
	var reach := 2.3
	var _arm: Node3D
	var _seen := DisplayServer.get_name() != "headless"

	func setup(gate: Portcullis, yaw: float) -> void:
		target_gate = gate
		rotation.y = yaw
		add_to_group("use")
		_build()
		Yard.thing(self, "gatehouse winch", {"use": true, "good": true, "size": Vector3(0.9, 1.3, 0.9)})

	func _build() -> void:
		var body := StaticBody3D.new()
		var col := CollisionShape3D.new()
		var b := BoxShape3D.new()
		b.size = Vector3(0.7, 1.0, 0.7)
		col.shape = b
		col.position.y = 0.5
		body.add_child(col)
		add_child(body)
		if not _seen:
			return
		var stone := Lib.surface("stone wall", null, 1.2)
		var iron := Lib.surface("rusty metal", null, 1.0)
		var ped := MeshInstance3D.new()
		var pm := BoxMesh.new()
		pm.size = Vector3(0.68, 0.92, 0.68)
		ped.mesh = pm
		ped.material_override = stone
		ped.position.y = 0.46
		add_child(ped)
		_arm = Node3D.new()
		_arm.position = Vector3(0, 0.95, 0)
		add_child(_arm)
		var rod := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.045
		cm.bottom_radius = 0.055
		cm.height = 0.95
		rod.mesh = cm
		rod.material_override = iron
		rod.position.y = 0.42
		_arm.add_child(rod)
		var knob := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.11
		knob.mesh = sm
		var gold := StandardMaterial3D.new()
		gold.albedo_color = Color(0.85, 0.62, 0.25)
		gold.metallic = 0.8
		gold.roughness = 0.35
		gold.emission_enabled = true
		gold.emission = Color(0.9, 0.55, 0.18)
		gold.emission_energy_multiplier = 0.6
		knob.material_override = gold
		knob.position.y = 0.90
		_arm.add_child(knob)
		_arm.rotation.x = -0.55

	func hint() -> String:
		return "" if done else "Pull Gatehouse Winch"

	func use(_by: Node = null) -> bool:
		if done:
			return false
		done = true
		remove_from_group("use")
		if is_instance_valid(_arm):
			_arm.rotation.x = 0.55
		if is_instance_valid(target_gate):
			target_gate.open_gate()
		Marks.burst(get_parent(), global_position + Vector3(0, 1.1, 0), "sparks", 1.1)
		pulled.emit(self)
		return true


class GreatHallDoors extends Node3D:
	signal opened(doors)
	signal locked_tried(doors)

	var is_open := false
	var fog_sealed := false
	var wide := 3.8
	var high := 4.2
	var reach := 3.0
	var has_key_fn: Callable
	var _left_pivot: Node3D
	var _right_pivot: Node3D
	var _col: CollisionShape3D
	var _fog_body: StaticBody3D
	var _fog_col: CollisionShape3D
	var _fog_mesh: MeshInstance3D
	var _open_t := 0.0
	var _seen := DisplayServer.get_name() != "headless"

	func setup(w: float, h: float, yaw: float, key_check: Callable) -> void:
		wide = w
		high = h
		rotation.y = yaw
		has_key_fn = key_check
		add_to_group("use")
		_build()
		set_physics_process(false)
		Yard.thing(self, "great hall doors", {"use": true, "good": true, "size": Vector3(wide, high, 0.8)})

	func _build() -> void:
		var blocker := StaticBody3D.new()
		_col = CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(wide, high, 0.5)
		_col.shape = bs
		_col.position.y = high * 0.5
		blocker.add_child(_col)
		add_child(blocker)

		# Boss fight fog barrier (disabled until boss awakens)
		_fog_body = StaticBody3D.new()
		_fog_col = CollisionShape3D.new()
		var fs := BoxShape3D.new()
		fs.size = Vector3(wide + 0.4, high + 0.4, 0.4)
		_fog_col.shape = fs
		_fog_col.position.y = high * 0.5
		_fog_col.disabled = true
		_fog_body.add_child(_fog_col)
		add_child(_fog_body)

		_left_pivot = Node3D.new()
		_left_pivot.position = Vector3(-wide * 0.5, 0, 0)
		add_child(_left_pivot)
		_right_pivot = Node3D.new()
		_right_pivot.position = Vector3(wide * 0.5, 0, 0)
		add_child(_right_pivot)

		if not _seen:
			return
		var wood := Lib.surface("dark wood", null, 1.8)
		var iron := Lib.surface("rusty metal", null, 1.4)
		var gold := StandardMaterial3D.new()
		gold.albedo_color = Color(0.82, 0.62, 0.24)
		gold.metallic = 0.85
		gold.roughness = 0.35
		gold.emission_enabled = true
		gold.emission = Color(0.95, 0.58, 0.16)
		gold.emission_energy_multiplier = 0.45

		for side: float in [-1.0, 1.0]:
			var piv := _left_pivot if side < 0 else _right_pivot
			var leaf_w := wide * 0.5 - 0.04
			var cx := -side * leaf_w * 0.5
			var panel := MeshInstance3D.new()
			var pm := BoxMesh.new()
			pm.size = Vector3(leaf_w, high - 0.08, 0.22)
			panel.mesh = pm
			panel.material_override = wood
			panel.position = Vector3(cx, high * 0.5, 0)
			piv.add_child(panel)
			for by: float in [0.45, high * 0.5, high - 0.45]:
				var band := MeshInstance3D.new()
				var bm := BoxMesh.new()
				bm.size = Vector3(leaf_w + 0.02, 0.22, 0.28)
				band.mesh = bm
				band.material_override = iron
				band.position = Vector3(cx, by, 0)
				piv.add_child(band)
			var crest := MeshInstance3D.new()
			var cm := BoxMesh.new()
			cm.size = Vector3(0.32, 0.55, 0.32)
			crest.mesh = cm
			crest.material_override = gold
			crest.position = Vector3(-side * (leaf_w - 0.22), high * 0.48, 0)
			piv.add_child(crest)

		# Shimmering boss fog wall visual
		_fog_mesh = MeshInstance3D.new()
		var qm := QuadMesh.new()
		qm.size = Vector2(wide, high)
		_fog_mesh.mesh = qm
		var fm := StandardMaterial3D.new()
		fm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		fm.cull_mode = BaseMaterial3D.CULL_DISABLED
		fm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		fm.albedo_color = Color(0.92, 0.56, 0.28, 0.42)
		_fog_mesh.material_override = fm
		_fog_mesh.position = Vector3(0, high * 0.5, 0)
		_fog_mesh.visible = false
		add_child(_fog_mesh)

	func set_fog(sealed: bool) -> void:
		fog_sealed = sealed
		_fog_col.disabled = not sealed
		if is_instance_valid(_fog_mesh):
			_fog_mesh.visible = sealed

	func hint() -> String:
		if is_open:
			return ""
		if has_key_fn.is_valid() and has_key_fn.call():
			return "Unseal the Great Hall"
		return "Sealed — Needs Great Hall Key"

	func use(_by: Node = null) -> bool:
		if is_open:
			return false
		if not (has_key_fn.is_valid() and has_key_fn.call()):
			Marks.burst(get_parent(), global_position + Vector3(0, 1.8, 0), "sparks", 0.7, Color(1.0, 0.45, 0.18))
			locked_tried.emit(self)
			return false
		is_open = true
		remove_from_group("use")
		_col.disabled = true
		set_physics_process(true)
		Marks.burst(get_parent(), global_position + Vector3(0, 2.0, 0), "stars", 1.8, Color(1.0, 0.78, 0.28))
		Marks.wave(get_parent(), global_position, 5.5, 0.65, Color(1.0, 0.72, 0.25), 0.9)
		opened.emit(self)
		return true

	func _physics_process(d: float) -> void:
		if is_open and _open_t < 1.0:
			_open_t = minf(1.0, _open_t + d * 0.75)
			var ang := 1.48 * smoothstep(0.0, 1.0, _open_t)
			_left_pivot.rotation.y = ang
			_right_pivot.rotation.y = -ang
			if _open_t >= 1.0:
				set_physics_process(false)


class KeyAltar extends Node3D:
	signal taken(altar)
	signal sealed_tried(altar)

	var sealed := true
	var collected := false
	var reach := 2.4
	var _key_vis: Node3D
	var _ward_ring: Node3D
	var _gold_ring: Node3D
	var _beacon: Node3D
	var _age := 0.0
	var _seen := DisplayServer.get_name() != "headless"

	func setup() -> void:
		add_to_group("use")
		_build()
		Yard.thing(self, "great hall key", {"good": true, "use": true, "size": Vector3(1.2, 1.8, 1.2)})

	func _build() -> void:
		var body := StaticBody3D.new()
		var col := CollisionShape3D.new()
		var b := BoxShape3D.new()
		b.size = Vector3(1.1, 0.95, 1.1)
		col.shape = b
		col.position.y = 0.475
		body.add_child(col)
		add_child(body)
		if not _seen:
			return
		var shrine := Lib.make("halloween_bits/shrine_candles", 1.65)
		if shrine:
			shrine.position.z = -0.35
			add_child(shrine)
		var ped := MeshInstance3D.new()
		var pm := BoxMesh.new()
		pm.size = Vector3(0.95, 0.92, 0.95)
		ped.mesh = pm
		ped.material_override = Lib.surface("stone tiles", null, 1.2)
		ped.position.y = 0.46
		add_child(ped)
		_key_vis = Lib.make("dungeon_remastered/key", 0.65)
		if _key_vis:
			_key_vis.position = Vector3(0, 1.32, 0)
			for m in _key_vis.find_children("*", "MeshInstance3D", true, false):
				var gm := StandardMaterial3D.new()
				gm.albedo_color = Color(1.0, 0.82, 0.30)
				gm.metallic = 0.85
				gm.roughness = 0.25
				gm.emission_enabled = true
				gm.emission = Color(1.0, 0.72, 0.22)
				gm.emission_energy_multiplier = 1.4
				m.material_override = gm
			add_child(_key_vis)
		_ward_ring = Look.ring(self, Color(0.95, 0.22, 0.12), 1.35)
		_gold_ring = Look.ring(self, Color(1.0, 0.84, 0.28), 1.15)
		_beacon = Look.beacon(self, Color(1.0, 0.82, 0.30), 6.5, 0.55)
		_sync_vis()

	func unseal() -> void:
		if not sealed:
			return
		sealed = false
		_sync_vis()
		Marks.burst(get_parent(), global_position + Vector3(0, 1.3, 0), "stars", 1.8, Color(1.0, 0.84, 0.28))
		Marks.wave(get_parent(), global_position, 4.5, 0.5, Color(1.0, 0.78, 0.25), 0.7)

	func _sync_vis() -> void:
		if not _seen:
			return
		if is_instance_valid(_key_vis):
			_key_vis.visible = not collected
		if is_instance_valid(_ward_ring):
			_ward_ring.visible = sealed and not collected
		if is_instance_valid(_gold_ring):
			_gold_ring.visible = not sealed and not collected
		if is_instance_valid(_beacon):
			_beacon.visible = not sealed and not collected

	func hint() -> String:
		if collected:
			return ""
		return "Sealed by the Ashbound Knight" if sealed else "Take Great Hall Key"

	func use(_by: Node = null) -> bool:
		if collected:
			return false
		if sealed:
			Marks.burst(get_parent(), global_position + Vector3(0, 1.3, 0), "sparks", 0.7, Color(1.0, 0.25, 0.15))
			sealed_tried.emit(self)
			return false
		collected = true
		remove_from_group("use")
		Yard.forget(self)
		_sync_vis()
		Marks.burst(get_parent(), global_position + Vector3(0, 1.35, 0), "stars", 1.8, Color(1.0, 0.86, 0.3))
		taken.emit(self)
		return true

	func _process(d: float) -> void:
		if not _seen or collected or not is_instance_valid(_key_vis):
			return
		_age += d
		_key_vis.rotation.y = _age * 1.6
		_key_vis.position.y = 1.32 + sin(_age * 2.8) * 0.08


class EmberRemnant extends Node3D:
	signal reclaimed(amount: int)

	var amount := 0
	var reach := 2.2
	var _taken := false
	var _seen := DisplayServer.get_name() != "headless"

	func setup(embers: int) -> void:
		amount = embers
		add_to_group("use")
		Yard.thing(self, "fallen embers", {"good": true, "use": true, "size": Vector3(0.9, 1.6, 0.9)})
		if not _seen:
			return
		Look.ring(self, Color(1.0, 0.74, 0.22), 0.85)
		Look.beacon(self, Color(1.0, 0.70, 0.24), 5.5, 0.45)
		Look.lamp("glow", self, Vector3(0, 0.65, 0), {"color": Color(1.0, 0.72, 0.25), "power": 1.6, "reach": 6.5})

	func hint() -> String:
		return "Reclaim %d Embers" % amount

	func use(_by: Node = null) -> bool:
		return _claim()

	func _physics_process(_d: float) -> void:
		if _taken or not is_instance_valid(Yard.me):
			return
		if Yard.me.global_position.distance_to(global_position) < 1.25:
			_claim()

	func _claim() -> bool:
		if _taken:
			return false
		_taken = true
		remove_from_group("use")
		Yard.forget(self)
		Marks.burst(get_parent(), global_position + Vector3(0, 0.8, 0), "stars", 1.6, Color(1.0, 0.78, 0.25))
		reclaimed.emit(amount)
		queue_free()
		return true


class LootChest extends Node3D:
	signal opened(chest, embers: int)

	var embers := 120
	var is_open := false
	var reach := 2.4
	var chest_title := "Ashen Chest"
	var _ring: Node3D
	var _beacon: Node3D
	var _seen := DisplayServer.get_name() != "headless"

	func setup(reward_embers: int, yaw: float, title := "Ashen Chest", with_beacon := false) -> void:
		embers = reward_embers
		chest_title = title
		rotation.y = yaw
		add_to_group("use")
		var body := StaticBody3D.new()
		var col := CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(1.0, 0.75, 0.8)
		col.shape = bs
		col.position.y = 0.375
		body.add_child(col)
		add_child(body)
		Yard.thing(self, title.to_lower(), {"good": true, "use": true, "size": Vector3(1.0, 0.8, 0.8)})
		if not _seen:
			return
		var vis := Lib.make("dungeon_remastered/chest_gold", 0.82)
		if vis:
			add_child(vis)
		_ring = Look.ring(self, Color(1.0, 0.58, 0.20) if with_beacon else Color(1.0, 0.76, 0.30), 0.85)
		if with_beacon:
			_beacon = Look.beacon(self, Color(1.0, 0.52, 0.16), 4.8, 0.45)

	func hint() -> String:
		return "" if is_open else "Open %s" % chest_title

	func use(_by: Node = null) -> bool:
		if is_open:
			return false
		is_open = true
		remove_from_group("use")
		Yard.forget(self)
		if is_instance_valid(_ring):
			_ring.visible = false
		if is_instance_valid(_beacon):
			_beacon.visible = false
		Marks.burst(get_parent(), global_position + Vector3(0, 0.65, 0), "stars", 1.6, Color(1.0, 0.72, 0.22))
		opened.emit(self, embers)
		return true


class LooseProp extends RigidBody3D:
	var kind := "barrel"
	var start_pos := Vector3.ZERO
	var _counted_push := false
	var _counted_topple := false
	var _broken := false
	var _fragile := false
	var _seen := DisplayServer.get_name() != "headless"
	var _tick := 0

	func setup(kind_: String, at: Vector3, yaw: float, fragile := false) -> void:
		kind = kind_
		_fragile = fragile
		position = at
		rotation.y = yaw
		start_pos = at
		collision_layer = 8
		collision_mask = 1 | 2 | 4 | 8
		mass = 11.0 if kind == "barrel" else 13.0
		linear_damp = 0.45
		angular_damp = 0.6
		var col := CollisionShape3D.new()
		if kind == "barrel":
			var cs := CylinderShape3D.new()
			cs.radius = 0.34
			cs.height = 0.78
			col.shape = cs
			col.position.y = 0.39
		else:
			var bs := BoxShape3D.new()
			bs.size = Vector3(0.72, 0.72, 0.72)
			col.shape = bs
			col.position.y = 0.36
		add_child(col)
		if _seen:
			var model_id := "dungeon_remastered/barrel_small" if kind == "barrel" else "dungeon_remastered/crates_stacked"
			var vis := Lib.make(model_id, 0.78 if kind == "barrel" else 0.74)
			if vis:
				add_child(vis)

	func take_hit(_share = 0.25, from = null, _why := "", push := 4.0) -> bool:
		var at: Vector3 = from.global_position if from is Node3D else from if from is Vector3 else global_position - Vector3.FORWARD
		var away := global_position - at
		away = Vector3(away.x, 0.0, away.z).normalized()
		if away.length_squared() < 0.01:
			away = Vector3.FORWARD
		sleeping = false
		apply_central_impulse((away * maxf(push, 5.5) + Vector3.UP * 2.8) * mass)
		apply_torque_impulse(Vector3(away.z, 0.4, -away.x) * mass * 2.2)
		Marks.burst(get_parent(), global_position + Vector3(0, 0.4, 0), "dust", 0.9)
		if not _counted_push:
			_counted_push = true
			Yard.did("push")
		if _fragile and not _broken:
			_broken = true
			Yard.did("break")
			Marks.burst(get_parent(), global_position + Vector3(0, 0.45, 0), "sparks", 1.0, Color(0.75, 0.55, 0.32))
		return true

	func _physics_process(_d: float) -> void:
		_tick += 1
		if _tick % 12 != 0:
			return
		if not _counted_push and global_position.distance_to(start_pos) > 0.45:
			_counted_push = true
			Yard.did("push")
		if not _counted_topple and global_basis.y.y < 0.65:
			_counted_topple = true
			Yard.did("topple")
		if _counted_push and _counted_topple:
			set_physics_process(false)
