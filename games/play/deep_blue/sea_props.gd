extends RefCounted
## Interactive underwater props, hands/physics puzzles, air sources, doors, cuttables, and loot.

const Marks := preload("res://kit/marks.gd")


static func _seen() -> bool:
	return DisplayServer.get_name() != "headless"


class G:
	static func glow(col: Color, energy := 2.0, alpha := 1.0) -> StandardMaterial3D:
		var m := StandardMaterial3D.new()
		m.albedo_color = Color(col.r, col.g, col.b, alpha)
		m.emission_enabled = true
		m.emission = col
		m.emission_energy_multiplier = energy
		m.roughness = 0.25
		if alpha < 0.99:
			m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			m.cull_mode = BaseMaterial3D.CULL_DISABLED
		return m


# ---- Air Pocket (trapped ceiling air dome) --------------------------------------------------
class AirPocket extends Node3D:
	var radius := 2.6
	var _t := 0.0
	var _dome: MeshInstance3D
	var _bubbles := []

	func _init(at: Vector3, r := 2.6) -> void:
		position = at
		radius = r

	func _ready() -> void:
		Yard.thing(self, "air pocket", {"good": true, "size": Vector3(radius * 1.4, 1.0, radius * 1.4)})
		if DisplayServer.get_name() == "headless":
			return
		# Shimmering trapped silver-blue air lens hugging the ceiling
		_dome = MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = radius * 0.46
		sm.height = radius * 0.24
		sm.radial_segments = 18
		sm.rings = 8
		_dome.mesh = sm
		var m := StandardMaterial3D.new()
		m.albedo_color = Color(0.72, 0.96, 1.0, 0.34)
		m.emission_enabled = true
		m.emission = Color(0.45, 0.88, 1.0)
		m.emission_energy_multiplier = 1.25
		m.metallic = 0.35
		m.roughness = 0.06
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
		_dome.material_override = m
		_dome.position.y = 0.72
		add_child(_dome)
		# Cluster of rising translucent air bubble pearls below the pocket
		var bm := SphereMesh.new()
		bm.radius = 0.13
		bm.height = 0.26
		bm.radial_segments = 8
		bm.rings = 6
		for i in 5:
			var b := MeshInstance3D.new()
			b.mesh = bm
			b.material_override = m
			var a := float(i) * 1.256
			b.position = Vector3(cos(a) * 0.42, -0.5 + float(i) * 0.24, sin(a) * 0.42)
			b.scale = Vector3.ONE * (0.65 + 0.14 * float(i % 3))
			add_child(b)
			_bubbles.append(b)

	var _tk := 0

	func _physics_process(_d: float) -> void:
		_tk += 1
		if _tk % 2 != 0:
			return
		if is_instance_valid(Yard.me) and global_position.distance_squared_to(Yard.me.global_position + Vector3(0, 0.8, 0)) < radius * radius:
			if "in_air_pocket" in Yard.me:
				Yard.me.in_air_pocket = true

	func _process(d: float) -> void:
		if not _dome:
			return
		_t += d
		_dome.scale = Vector3(1.0 + 0.04 * sin(_t * 2.8), 1.0 - 0.05 * sin(_t * 2.8), 1.0 + 0.04 * cos(_t * 2.4))
		for i in _bubbles.size():
			var b: MeshInstance3D = _bubbles[i]
			b.position.y += d * 0.55
			if b.position.y > 0.65:
				b.position.y = -0.65


# ---- Diving Bell (active mid-depth station OR dead deep bell needing battery + valve) -------
class DivingBell extends Node3D:
	signal restored

	var active := true
	var has_battery := true
	var valve_open := true
	var radius := 3.4
	var bell_name := "Diving Bell"
	var reach := 3.2
	var _light: OmniLight3D
	var _air_mesh: MeshInstance3D
	var _socket_glow: MeshInstance3D
	var _valve_node: Node3D
	var _t := 0.0

	func _init(at: Vector3, start_active := true, title := "Diving Bell") -> void:
		position = at
		active = start_active
		has_battery = start_active
		valve_open = start_active
		bell_name = title

	func _ready() -> void:
		add_to_group("use")
		add_to_group("usable")
		Yard.thing(self, "diving bell", {"good": true, "use": not active, "size": Vector3(2.4, 3.2, 2.4)})
		if DisplayServer.get_name() == "headless":
			return
		# Brass bell dome from library
		var b := Lib.make("bell/bell_528a4d85", 2.7)
		b.position.y = 0.8
		add_child(b)
		# Tether cable rising up toward surface
		var cable := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.06
		cm.bottom_radius = 0.06
		cm.height = maxf(4.0, -global_position.y - 3.0)
		cable.mesh = cm
		var cmat := StandardMaterial3D.new()
		cmat.albedo_color = Color(0.28, 0.26, 0.24)
		cmat.metallic = 0.65
		cmat.roughness = 0.55
		cable.material_override = cmat
		cable.position.y = 3.2 + cm.height * 0.5
		add_child(cable)
		# Steel tripod legs below the bell so it stands firmly on seabed/platform
		var leg_m := CylinderMesh.new()
		leg_m.top_radius = 0.07
		leg_m.bottom_radius = 0.09
		leg_m.height = 1.6
		for i in 4:
			var a := i * PI * 0.5 + PI * 0.25
			var leg := MeshInstance3D.new()
			leg.mesh = leg_m
			leg.material_override = cmat
			leg.position = Vector3(cos(a) * 1.15, 0.75, sin(a) * 1.15)
			add_child(leg)
		# Power socket indicator
		_socket_glow = MeshInstance3D.new()
		var sbox := BoxMesh.new()
		sbox.size = Vector3(0.45, 0.45, 0.35)
		_socket_glow.mesh = sbox
		_socket_glow.position = Vector3(1.15, 1.1, 0.0)
		add_child(_socket_glow)
		# Valve wheel on opposite side
		_valve_node = Node3D.new()
		_valve_node.position = Vector3(-1.15, 1.1, 0.0)
		var wheel := MeshInstance3D.new()
		var tm := TorusMesh.new()
		tm.inner_radius = 0.20
		tm.outer_radius = 0.30
		wheel.mesh = tm
		wheel.rotation.z = PI * 0.5
		var wmat := StandardMaterial3D.new()
		wmat.albedo_color = Color(0.86, 0.24, 0.16)
		wmat.metallic = 0.45
		wmat.roughness = 0.35
		wheel.material_override = wmat
		_valve_node.add_child(wheel)
		add_child(_valve_node)
		# Glowing air dome inside bell
		_air_mesh = MeshInstance3D.new()
		var sp := SphereMesh.new()
		sp.radius = 1.45
		sp.height = 1.9
		_air_mesh.mesh = sp
		_air_mesh.position.y = 1.0
		_air_mesh.material_override = G.glow(Color(0.55, 0.94, 1.0), 1.5, 0.28)
		add_child(_air_mesh)
		# Warm diving bell floodlight
		_light = OmniLight3D.new()
		_light.light_color = Color(1.0, 0.88, 0.62)
		_light.light_energy = 4.5
		_light.omni_range = 18.0
		_light.omni_attenuation = 1.25
		_light.position = Vector3(0, 1.6, 0)
		add_child(_light)
		_refresh_look()

	func _refresh_look() -> void:
		if _light:
			_light.visible = active
		if _air_mesh:
			_air_mesh.visible = active
		if _socket_glow:
			var col := Color(0.25, 1.0, 0.45) if has_battery else Color(1.0, 0.35, 0.15)
			_socket_glow.material_override = G.glow(col, 2.2)

	func hint() -> String:
		if active:
			return "Diving Bell (Air & Recharge)"
		if not has_battery:
			return "Slot Battery Cell"
		if not valve_open:
			return "Turn Air Valve"
		return "Diving Bell"

	func take(by: Node, held: Node) -> bool:
		if active or has_battery:
			return false
		if held and held.get_meta("item_kind", "") == "battery_cell":
			has_battery = true
			if "hands" in by and by.hands and by.hands.holds == held:
				by.hands.holds = null
			Yard.forget(held)
			held.queue_free()
			Yard.did("put down")
			Marks.burst(get_parent(), global_position + Vector3(1.1, 1.2, 0), "sparks", 1.1, Color(0.3, 1.0, 0.5))
			_refresh_look()
			_check_complete(by)
			return true
		return false

	func use(by: Node = null) -> bool:
		if active:
			if by and "checkpoint" in by:
				by.checkpoint = global_position + Vector3(0, 0.6, 0)
				Yard.did("checkpoint")
			return true
		if not has_battery:
			# Also accept carried battery if player pressed use right beside bell
			if by and "hands" in by and by.hands and is_instance_valid(by.hands.holds):
				if take(by, by.hands.holds):
					return true
			return false
		if not valve_open:
			valve_open = true
			Yard.did("turn knob")
			Marks.burst(get_parent(), global_position + Vector3(-1.1, 1.2, 0), "splash", 1.3, Color(0.65, 0.95, 1.0))
			_check_complete(by)
			return true
		return false

	func _check_complete(by: Node) -> void:
		if has_battery and valve_open and not active:
			active = true
			Yard.did("light")
			Yard.did("checkpoint")
			if by and "checkpoint" in by:
				by.checkpoint = global_position + Vector3(0, 0.8, 0)
			_refresh_look()
			Marks.burst(get_parent(), global_position + Vector3(0, 1.6, 0), "stars", 1.6, Color(1.0, 0.9, 0.45))
			restored.emit()

	func _physics_process(_d: float) -> void:
		if not is_instance_valid(Yard.me):
			return
		var dist := global_position.distance_to(Yard.me.global_position)
		if active and dist < radius:
			if "in_bell" in Yard.me:
				Yard.me.in_bell = true
			if "checkpoint" in Yard.me:
				Yard.me.checkpoint = global_position + Vector3(0, 0.6, 0)
		elif not active and not has_battery and dist < 2.6:
			# Auto-snap carried battery if swimmer brings it right up to the bell socket
			if "hands" in Yard.me and Yard.me.hands and is_instance_valid(Yard.me.hands.holds):
				take(Yard.me, Yard.me.hands.holds)

	func _process(d: float) -> void:
		if DisplayServer.get_name() == "headless":
			return
		_t += d
		if _valve_node and valve_open:
			_valve_node.rotation.x = lerpf(_valve_node.rotation.x, PI * 1.5, 1.0 - exp(-5.0 * d))
		if _air_mesh and active:
			_air_mesh.scale = Vector3(1.0 + 0.04 * sin(_t * 4.0), 1.0 - 0.04 * sin(_t * 4.0), 1.0 + 0.04 * sin(_t * 4.0))


# ---- Loose Underwater RigidBody3D (ballast blocks, battery cell, buoyant crates/barrels) ----
class SeaBody extends RigidBody3D:
	var item_kind := "crate"
	var buoyant := false
	var carryable := false
	var reach := 2.5
	var current_push := Vector3.ZERO
	var _label := ""
	var _glow: MeshInstance3D

	func _init(at: Vector3, kind := "crate", model_id := "", tall := 0.85, is_buoyant := false, is_carry := false) -> void:
		position = at
		item_kind = kind
		buoyant = is_buoyant
		carryable = is_carry
		set_meta("item_kind", kind)
		set_meta("model_id", model_id)
		set_meta("tall", tall)

	func _ready() -> void:
		collision_layer = 8
		collision_mask = 1 | 2 | 4 | 8
		linear_damp = 1.9
		angular_damp = 2.8
		can_sleep = true
		mass = 18.0 if item_kind == "ballast" else (12.0 if item_kind == "battery_cell" else 14.0)
		gravity_scale = -0.20 if buoyant else (0.18 if item_kind == "battery_cell" else 0.26)
		if not buoyant and not freeze:
			sleeping = true
			set_physics_process(false)
		var tall: float = get_meta("tall", 0.85)
		var shape := BoxShape3D.new()
		shape.size = Vector3(tall * 0.9, tall * 0.9, tall * 0.9)
		var cs := CollisionShape3D.new()
		cs.shape = shape
		cs.position.y = tall * 0.45
		add_child(cs)
		if carryable:
			add_to_group("carry")
			add_to_group("usable")
			if item_kind == "ballast":
				set_meta("heavy", true)
		Yard.thing(self, item_kind.replace("_", " "), {"good": carryable, "use": carryable, "size": shape.size})
		if DisplayServer.get_name() != "headless":
			var mid: String = get_meta("model_id", "")
			if mid:
				var vis := Lib.make(mid, tall)
				add_child(vis)
			if carryable:
				var ring := MeshInstance3D.new()
				var tm := TorusMesh.new()
				tm.inner_radius = tall * 0.55
				tm.outer_radius = tall * 0.65
				ring.mesh = tm
				ring.position.y = 0.08
				var col := Color(0.3, 1.0, 0.55) if item_kind == "battery_cell" else Color(1.0, 0.82, 0.3)
				ring.material_override = G.glow(col, 2.0, 0.75)
				add_child(ring)
				_glow = ring

	func hint() -> String:
		if item_kind == "battery_cell":
			return "Take Battery Cell"
		if item_kind == "ballast":
			return "Carry Stone Ballast"
		return "Push"

	func picked(_by: Node) -> void:
		Yard.did("take")
		if _glow:
			_glow.visible = false

	func dropped(_by: Node) -> void:
		Yard.did("put down")
		if _glow:
			_glow.visible = true

	func _physics_process(_d: float) -> void:
		if freeze:
			return
		# Keep buoyant bodies below sea surface
		if buoyant and global_position.y > -1.0:
			linear_velocity.y = minf(linear_velocity.y, -0.5)
		if current_push != Vector3.ZERO:
			apply_central_force(current_push * mass * 0.8)


# ---- Ballast Counterweight Plate (Drowned Village Shrine Puzzle) ----------------------------
class BallastPlate extends Node3D:
	signal triggered

	var done := false
	var radius := 2.0
	var _slab: MeshInstance3D
	var _ring: MeshInstance3D

	func _init(at: Vector3) -> void:
		position = at

	func _ready() -> void:
		add_to_group("use")
		add_to_group("usable")
		Yard.thing(self, "ballast plate", {"use": true, "size": Vector3(2.2, 0.3, 2.2)})
		if DisplayServer.get_name() == "headless":
			return
		_slab = MeshInstance3D.new()
		var bm := CylinderMesh.new()
		bm.top_radius = 1.25
		bm.bottom_radius = 1.4
		bm.height = 0.24
		bm.radial_segments = 8
		_slab.mesh = bm
		var _vq := RandomNumberGenerator.new(); _vq.seed = 411
		var mat := Lib.surface("stone tiles", _vq, 1.8)
		_slab.material_override = mat
		_slab.position.y = 0.12
		add_child(_slab)
		_ring = MeshInstance3D.new()
		var tm := TorusMesh.new()
		tm.inner_radius = 1.28
		tm.outer_radius = 1.46
		_ring.mesh = tm
		_ring.position.y = 0.16
		_ring.material_override = G.glow(Color(1.0, 0.65, 0.2), 2.2)
		add_child(_ring)

	func hint() -> String:
		return "Weigh down with Ballast" if not done else "Vault Unsealed"

	func take(by: Node, held: Node) -> bool:
		if done or held == null or held.get_meta("item_kind", "") != "ballast":
			return false
		if "hands" in by and by.hands and by.hands.holds == held:
			by.hands.holds = null
		if held is RigidBody3D:
			held.freeze = false
			held.collision_layer = 8
			held.collision_mask = 1 | 2 | 4 | 8
			held.global_position = global_position + Vector3(0, 0.35, 0)
			held.linear_velocity = Vector3.ZERO
		Yard.did("put down")
		_trigger()
		return true

	func _trigger() -> void:
		if done:
			return
		done = true
		Yard.did("weigh down")
		if _slab:
			_slab.position.y = 0.04
		if _ring:
			_ring.material_override = G.glow(Color(0.25, 1.0, 0.55), 2.8)
		Marks.burst(get_parent(), global_position + Vector3(0, 0.5, 0), "magic", 1.4, Color(0.3, 1.0, 0.6))
		triggered.emit()

	var _tk := 0

	func _physics_process(_d: float) -> void:
		if done:
			return
		_tk += 1
		if _tk % 3 != 0:
			return
		# Detect carried ballast brought near OR loose ballast resting/pushed onto plate
		if is_instance_valid(Yard.me) and global_position.distance_to(Yard.me.global_position) < 2.2:
			if "hands" in Yard.me and Yard.me.hands and is_instance_valid(Yard.me.hands.holds):
				if Yard.me.hands.holds.get_meta("item_kind", "") == "ballast":
					take(Yard.me, Yard.me.hands.holds)
					return
		for n in get_tree().get_nodes_in_group("carry"):
			if not is_instance_valid(n) or n.get_meta("item_kind", "") != "ballast":
				continue
			if n.global_position.distance_to(global_position) < radius:
				_trigger()
				return


# ---- Cuttable Barrier (welded bulkhead grate OR rusted chain holding buoyant crate) ---------
class CuttableBarrier extends Node3D:
	signal opened

	var is_open := false
	var kind := "grate"  # "grate" | "chain_crate"
	var reach := 3.0
	var width := 2.8
	var height := 2.8
	var is_shortcut := false
	var _body: StaticBody3D
	var _visual: Node3D
	var _buoy_crate: SeaBody

	func _init(at: Vector3, yaw := 0.0, k := "grate", w := 2.8, h := 2.8, shortcut := false) -> void:
		position = at
		rotation.y = yaw
		kind = k
		width = w
		height = h
		is_shortcut = shortcut

	func _ready() -> void:
		add_to_group("use")
		add_to_group("usable")
		Yard.thing(self, "rusted grate" if kind == "grate" else "chained crate", {"use": true, "size": Vector3(width, height, 0.6)})
		_body = StaticBody3D.new()
		_body.collision_layer = 1
		var sh := BoxShape3D.new()
		if kind == "chain_crate":
			sh.size = Vector3(width, 0.45, width)
		else:
			sh.size = Vector3(width, height, 0.45)
		var cs := CollisionShape3D.new()
		cs.shape = sh
		cs.position.y = 0.22 if kind == "chain_crate" else height * 0.5
		_body.add_child(cs)
		add_child(_body)
		if kind == "chain_crate":
			_buoy_crate = SeaBody.new(global_position + Vector3(0, 0.45, 0), "buoyant_crate", "dungeon_remastered/box_large", 1.25, true, false)
			_buoy_crate.freeze = true
			get_parent().call_deferred("add_child", _buoy_crate)
		if DisplayServer.get_name() == "headless":
			return
		_visual = Node3D.new()
		add_child(_visual)
		var _vq := RandomNumberGenerator.new(); _vq.seed = 412
		var rust_m := Lib.surface("rusty metal", _vq, 1.5)
		if kind == "chain_crate":
			# Horizontal chained hatch grate underneath the buoyant crate
			var lid := MeshInstance3D.new()
			var lm := BoxMesh.new()
			lm.size = Vector3(width, 0.18, width)
			lid.mesh = lm
			lid.material_override = rust_m
			lid.position.y = 0.08
			_visual.add_child(lid)
			var clasp := MeshInstance3D.new()
			var cm := TorusMesh.new()
			cm.inner_radius = 0.55
			cm.outer_radius = 0.72
			clasp.mesh = cm
			clasp.material_override = G.glow(Color(1.0, 0.55, 0.18), 2.2)
			clasp.position.y = 0.35
			_visual.add_child(clasp)
		else:
			var bar_mesh := CylinderMesh.new()
			bar_mesh.top_radius = 0.055
			bar_mesh.bottom_radius = 0.055
			bar_mesh.height = height
			bar_mesh.radial_segments = 8
			var n_bars := maxi(3, int(width / 0.55))
			for i in n_bars:
				var t := float(i) / maxf(float(n_bars - 1), 1.0) - 0.5
				var b := MeshInstance3D.new()
				b.mesh = bar_mesh
				b.material_override = rust_m
				b.position = Vector3(t * (width - 0.3), height * 0.5, 0)
				_visual.add_child(b)
			var clasp := MeshInstance3D.new()
			var cm := BoxMesh.new()
			cm.size = Vector3(width * 0.85, 0.16, 0.22)
			clasp.mesh = cm
			clasp.material_override = G.glow(Color(1.0, 0.55, 0.18), 1.8)
			clasp.position = Vector3(0, height * 0.5, 0)
			_visual.add_child(clasp)

	func hint() -> String:
		if is_open:
			return ""
		if is_instance_valid(Yard.me) and Yard.me.get("has_cutter"):
			return "Cut with Cutter"
		return "Needs Underwater Cutter"

	func use(by: Node = null) -> bool:
		if is_open:
			return false
		if by == null or not by.get("has_cutter"):
			return false
		is_open = true
		remove_from_group("use")
		remove_from_group("usable")
		if is_instance_valid(_body):
			_body.queue_free()
		if is_instance_valid(_visual):
			_visual.queue_free()
		Yard.did("cut")
		Yard.did("tool on obstacle")
		if is_shortcut:
			Yard.did("short cut")
		if is_instance_valid(_buoy_crate):
			_buoy_crate.freeze = false
			_buoy_crate.linear_velocity = Vector3(0, 3.2, 0)
			Yard.did("float")
		Marks.burst(get_parent(), global_position + Vector3(0, height * 0.5, 0), "sparks", 1.4, Color(1.0, 0.72, 0.25))
		opened.emit()
		return true


# ---- Watertight Bulkhead Door / Ancient Stone Door ------------------------------------------
class SeaDoor extends Node3D:
	signal opened

	var is_open := false
	var locked := false
	var lock_hint := "Sealed"
	var reach := 2.9
	var width := 2.6
	var height := 2.8
	var slide_mode := false
	var _leaf: Node3D
	var _body: StaticBody3D
	var _prog := 0.0
	var _trim: MeshInstance3D

	func _init(at: Vector3, yaw := 0.0, w := 2.6, h := 2.8, is_locked := false, slides := false, hint_txt := "Sealed") -> void:
		position = at
		rotation.y = yaw
		width = w
		height = h
		locked = is_locked
		slide_mode = slides
		lock_hint = hint_txt

	func _ready() -> void:
		add_to_group("use")
		add_to_group("usable")
		Yard.thing(self, "door", {"use": true, "size": Vector3(width, height, 0.5)})
		_leaf = Node3D.new()
		_leaf.position = Vector3(-width * 0.5, 0, 0) if not slide_mode else Vector3.ZERO
		add_child(_leaf)
		_body = StaticBody3D.new()
		_body.collision_layer = 1
		var sh := BoxShape3D.new()
		sh.size = Vector3(width, height, 0.36)
		var cs := CollisionShape3D.new()
		cs.shape = sh
		cs.position = Vector3(width * 0.5 if not slide_mode else 0.0, height * 0.5, 0)
		_body.add_child(cs)
		_leaf.add_child(_body)
		set_physics_process(false)
		if DisplayServer.get_name() == "headless":
			return
		var panel := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(width, height, 0.26)
		panel.mesh = bm
		var _vq := RandomNumberGenerator.new(); _vq.seed = 413
		var mat := Lib.surface("stone wall" if slide_mode else "rusty metal", _vq, 2.2)
		panel.material_override = mat
		panel.position = Vector3(width * 0.5 if not slide_mode else 0.0, height * 0.5, 0)
		_leaf.add_child(panel)
		# Brass wheel / lock indicator
		_trim = MeshInstance3D.new()
		var tm := TorusMesh.new()
		tm.inner_radius = 0.22
		tm.outer_radius = 0.34
		_trim.mesh = tm
		_trim.rotation.x = PI * 0.5
		_trim.position = Vector3(width * 0.65 if not slide_mode else 0.0, height * 0.48, 0.16)
		_trim.material_override = G.glow(Color(1.0, 0.35, 0.2) if locked else Color(0.35, 0.95, 0.65), 1.8)
		_leaf.add_child(_trim)

	func hint() -> String:
		if is_open:
			return ""
		return lock_hint if locked else "Open Door"

	func unlock_and_open() -> void:
		locked = false
		_open_now(true)

	func use(_by: Node = null) -> bool:
		if is_open or locked:
			return false
		_open_now(false)
		return true

	func _open_now(was_locked: bool) -> void:
		if is_open:
			return
		is_open = true
		remove_from_group("use")
		remove_from_group("usable")
		if is_instance_valid(_body):
			_body.queue_free()
		Yard.did("unlock" if was_locked else "open")
		if _trim:
			_trim.material_override = G.glow(Color(0.3, 1.0, 0.55), 2.0)
		Marks.burst(get_parent(), global_position + Vector3(0, height * 0.5, 0), "splash", 1.2, Color(0.65, 0.92, 1.0))
		set_physics_process(true)
		opened.emit()

	func _physics_process(d: float) -> void:
		if is_open and _prog < 1.0:
			_prog = minf(1.0, _prog + d * 1.6)
			if slide_mode:
				_leaf.position.y = _prog * (height + 0.4)
			else:
				_leaf.rotation.y = _prog * 1.65
			if _prog >= 1.0:
				set_physics_process(false)


# ---- Sea Pickup (Relics, Shells, Harpoon, Cutter, Healing Pearl) ----------------------------
class SeaPickup extends Node3D:
	signal taken(by: Node)

	var kind := "shell"
	var label := "Sea Shell"
	var radius := 1.75
	var done := false
	var _vis: Node3D
	var _t := 0.0
	var _model_id := ""
	var _tall := 0.55
	var _color := Color(1.0, 0.85, 0.3)

	func _init(at: Vector3, k: String, lbl: String, model_id: String, tall := 0.55, col := Color(1.0, 0.85, 0.3), rad := 1.85) -> void:
		position = at
		kind = k
		label = lbl
		_model_id = model_id
		_tall = tall
		_color = col
		radius = rad

	func _ready() -> void:
		Yard.thing(self, kind, {"good": true, "size": Vector3(_tall, _tall, _tall)})
		if DisplayServer.get_name() == "headless":
			return
		_vis = Node3D.new()
		add_child(_vis)
		if _model_id:
			var m := Lib.make(_model_id, _tall)
			_vis.add_child(m)
		# Luminous halo ring so pickups read cleanly underwater
		var halo := MeshInstance3D.new()
		var tm := TorusMesh.new()
		tm.inner_radius = maxf(0.35, _tall * 0.55)
		tm.outer_radius = maxf(0.45, _tall * 0.68)
		halo.mesh = tm
		halo.material_override = G.glow(_color, 2.4, 0.78)
		halo.position.y = _tall * 0.25
		_vis.add_child(halo)
		if kind in ["relic", "harpoon", "cutter"]:
			var beam := MeshInstance3D.new()
			var bm := CylinderMesh.new()
			bm.top_radius = 0.06
			bm.bottom_radius = 0.28
			bm.height = 1.75
			bm.cap_top = false
			bm.cap_bottom = false
			beam.mesh = bm
			beam.material_override = G.glow(_color, 1.6, 0.18)
			beam.position.y = 0.9
			_vis.add_child(beam)

	var _tk := 0

	func _physics_process(_d: float) -> void:
		if done or not is_instance_valid(Yard.me):
			return
		_tk += 1
		if _tk % 2 != 0:
			return
		var dist := global_position.distance_squared_to(Yard.me.global_position + Vector3(0, 0.8, 0))
		if dist < radius * radius:
			done = true
			Yard.forget(self)
			Marks.burst(get_parent(), global_position + Vector3(0, 0.4, 0), "stars", 1.2, _color)
			taken.emit(Yard.me)
			queue_free()

	func _process(d: float) -> void:
		if not _vis:
			return
		_t += d
		_vis.rotation.y += d * 1.4
		_vis.position.y = 0.14 * sin(_t * 2.6)


# ---- Sunken Chest (opened with X -> reveals tool / relic / shells) --------------------------
class SunkenChest extends Node3D:
	signal opened(by: Node)

	var done := false
	var reach := 2.8
	var label := "Sunken Chest"
	var _vis: Node3D
	var _glow: MeshInstance3D

	func _init(at: Vector3, yaw := 0.0, lbl := "Sunken Chest") -> void:
		position = at
		rotation.y = yaw
		label = lbl

	func _ready() -> void:
		add_to_group("use")
		add_to_group("usable")
		Yard.thing(self, "chest", {"good": true, "use": true, "size": Vector3(1.1, 0.85, 0.85)})
		if DisplayServer.get_name() == "headless":
			return
		_vis = Lib.make("treasure_chest/wooden_chest_rigged_2c7d83b1", 0.85)
		add_child(_vis)
		_glow = MeshInstance3D.new()
		var tm := TorusMesh.new()
		tm.inner_radius = 0.65
		tm.outer_radius = 0.78
		_glow.mesh = tm
		_glow.position.y = 0.12
		_glow.material_override = G.glow(Color(1.0, 0.82, 0.28), 2.2, 0.75)
		add_child(_glow)

	func hint() -> String:
		return "Open " + label if not done else ""

	func use(by: Node = null) -> bool:
		if done:
			return false
		done = true
		remove_from_group("use")
		remove_from_group("usable")
		Yard.did("chest")
		Yard.did("open drawer")
		if _glow:
			_glow.visible = false
		Marks.burst(get_parent(), global_position + Vector3(0, 0.6, 0), "stars", 1.4, Color(1.0, 0.88, 0.35))
		opened.emit(by)
		return true


# ---- Thermal Air Vent (Boss Sanctuary air + bioluminescent flare + gentle updraft) ----------
class ThermalVent extends Node3D:
	signal flared

	var radius := 2.8
	var _light: OmniLight3D
	var _flare_t := 0.0
	var _t := 0.0

	func _init(at: Vector3) -> void:
		position = at

	func _ready() -> void:
		Yard.thing(self, "thermal vent", {"good": true, "size": Vector3(2.2, 1.8, 2.2)})
		if DisplayServer.get_name() == "headless":
			return
		var rock := Lib.make("coral/low_poly_red_coral_2135043d", 0.8)
		rock.scale = Vector3(1.8, 1.4, 1.8)
		add_child(rock)
		var plume := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.65
		cm.bottom_radius = 0.35
		cm.height = 4.2
		cm.cap_top = false
		cm.cap_bottom = false
		plume.mesh = cm
		plume.position.y = 2.2
		plume.material_override = G.glow(Color(0.28, 0.92, 1.0), 2.0, 0.24)
		add_child(plume)
		_light = OmniLight3D.new()
		_light.light_color = Color(0.35, 0.92, 1.0)
		_light.light_energy = 2.4
		_light.omni_range = 14.0
		_light.position = Vector3(0, 2.0, 0)
		add_child(_light)

	var _tk := 0

	func _physics_process(d: float) -> void:
		_flare_t = maxf(0.0, _flare_t - d)
		_tk += 1
		if _tk % 2 != 0:
			return
		if is_instance_valid(Yard.me):
			var dist_sq := global_position.distance_squared_to(Yard.me.global_position)
			if dist_sq < radius * radius:
				if "in_thermal_vent" in Yard.me:
					Yard.me.in_thermal_vent = true
				if "velocity" in Yard.me and Yard.me.velocity.y < 3.6:
					Yard.me.velocity.y += 18.0 * d
				if _flare_t <= 0.0:
					_flare_t = 4.0
					Yard.did("bounce")
					flared.emit()

	func _process(d: float) -> void:
		if not _light:
			return
		_t += d
		var boost := 2.2 if _flare_t > 2.0 else 0.0
		_light.light_energy = 2.4 + boost + 0.4 * sin(_t * 4.0)


# ---- Old Sea Gate (5 Relic Sockets -> unseals Abyssal Sanctuary) ----------------------------
class OldSeaGate extends Node3D:
	signal unsealed

	var is_open := false
	var relics_needed := 5
	var reach := 4.2
	var _door_l: Node3D
	var _door_r: Node3D
	var _body: StaticBody3D
	var _sockets := []
	var _prog := 0.0
	var _relic_count_fn: Callable

	func _init(at: Vector3, yaw: float, get_relics: Callable) -> void:
		position = at
		rotation.y = yaw
		_relic_count_fn = get_relics

	func _ready() -> void:
		add_to_group("use")
		add_to_group("usable")
		Yard.thing(self, "old sea gate", {"use": true, "good": true, "size": Vector3(6.5, 6.2, 2.0)})
		_body = StaticBody3D.new()
		_body.collision_layer = 1
		var sh := BoxShape3D.new()
		sh.size = Vector3(5.4, 5.4, 1.2)
		var cs := CollisionShape3D.new()
		cs.shape = sh
		cs.position.y = 2.7
		_body.add_child(cs)
		add_child(_body)
		set_physics_process(false)
		if DisplayServer.get_name() == "headless":
			return
		# Monumental archway frame
		var arch := Lib.make("stone_arch/stone_arch_e9d3c7d0", 6.8)
		arch.scale = Vector3(1.45, 1.25, 1.6)
		add_child(arch)
		var _vq := RandomNumberGenerator.new(); _vq.seed = 414
		var stone_m := Lib.surface("castle wall", _vq, 2.6)
		_door_l = Node3D.new()
		_door_r = Node3D.new()
		var slab_m := BoxMesh.new()
		slab_m.size = Vector3(2.4, 5.2, 0.7)
		var ml := MeshInstance3D.new()
		ml.mesh = slab_m
		ml.material_override = stone_m
		ml.position = Vector3(-1.25, 2.6, 0)
		_door_l.add_child(ml)
		var mr := MeshInstance3D.new()
		mr.mesh = slab_m
		mr.material_override = stone_m
		mr.position = Vector3(1.25, 2.6, 0)
		_door_r.add_child(mr)
		add_child(_door_l)
		add_child(_door_r)
		# 5 glowing Relic Sockets arranged along the arch
		for i in 5:
			var ang := lerpf(-0.95, 0.95, float(i) / 4.0)
			var sock := MeshInstance3D.new()
			var sm := SphereMesh.new()
			sm.radius = 0.28
			sm.height = 0.56
			sock.mesh = sm
			sock.position = Vector3(sin(ang) * 3.1, 3.6 + cos(ang) * 2.1, 0.65)
			sock.material_override = G.glow(Color(0.22, 0.28, 0.36), 0.3)
			add_child(sock)
			_sockets.append(sock)

	func update_sockets(n: int) -> void:
		for i in _sockets.size():
			var lit := i < n
			var col := Color(0.28, 0.96, 1.0) if lit else Color(0.22, 0.28, 0.36)
			_sockets[i].material_override = G.glow(col, 3.0 if lit else 0.3)

	func hint() -> String:
		if is_open:
			return ""
		var n: int = _relic_count_fn.call() if _relic_count_fn.is_valid() else 0
		if n >= relics_needed:
			return "Open the Old Sea Gate"
		return "Old Sea Gate (%d/%d Relics)" % [n, relics_needed]

	func use(_by: Node = null) -> bool:
		if is_open:
			return false
		var n: int = _relic_count_fn.call() if _relic_count_fn.is_valid() else 0
		if n < relics_needed:
			return false
		is_open = true
		remove_from_group("use")
		remove_from_group("usable")
		if is_instance_valid(_body):
			_body.queue_free()
		Yard.did("unlock")
		Yard.did("come back with it")
		Marks.burst(get_parent(), global_position + Vector3(0, 3.0, 0), "magic", 2.4, Color(0.35, 0.95, 1.0))
		set_physics_process(true)
		unsealed.emit()
		return true

	func _physics_process(d: float) -> void:
		if is_open and _prog < 1.0:
			_prog = minf(1.0, _prog + d * 0.75)
			if _door_l:
				_door_l.position.x = -_prog * 2.5
			if _door_r:
				_door_r.position.x = _prog * 2.5
			if _prog >= 1.0:
				set_physics_process(false)
