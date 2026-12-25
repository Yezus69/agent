extends RefCounted
## Physical interactive props, contraptions, stations, scales, vessels, carts, sledges,
## crates, easels, NPCs, and hazards for Shift of Hands (bring_it).

const Make := preload("res://kit/items_make.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const Cat := preload("res://play/bring_it/catalog.gd")

static var _seen := DisplayServer.get_name() != "headless"


static func _mat(c: Color, rough := 0.5, metal := 0.0, emit := 0.0, alpha := 1.0) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(c, alpha)
	m.roughness = rough
	m.metallic = metal
	if emit > 0.0:
		m.emission_enabled = true
		m.emission = c
		m.emission_energy_multiplier = emit
	if alpha < 0.99:
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	return m


static func _make_label(parent: Node3D, text: String, at: Vector3, size := 0.24, col := Color("#fff5d6"), billboard := true) -> Label3D:
	if not _seen:
		return null
	var l := Label3D.new()
	l.text = text
	l.font_size = 56
	l.pixel_size = size / 56.0
	l.outline_size = 14
	l.modulate = col
	l.outline_modulate = Color("#181414")
	l.position = at
	if billboard:
		l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	if Lib.has_method("font"):
		l.font = Lib.font("bold")
	parent.add_child(l)
	return l


# ==============================================================================
# 1. CARRY PROP (Real RigidBody3D with weight, rolling, fragile, hot, state)
# ==============================================================================
class CarryProp extends RigidBody3D:
	var item_key := ""
	var display_name := ""
	var color_tag := ""
	var color_hex := "#ffffff"
	var size_tag := "small"
	var kind_tag := "misc"
	var weight_kg := 1
	var is_roll := false
	var is_fragile := false
	var is_hot := false
	var is_slippery := false
	var is_heavy := false
	var can_pour := false
	var state := ""  # "", "dirty", "wet", "clean", "raw", "cooked", "cooled", "burnt", "empty", "filled", "stamped"
	var spawn_pos := Vector3.ZERO
	var target_id := -1
	var locked_spot: Node3D = null
	var fig: Node3D
	var badge: Label3D
	var _was_vel := Vector3.ZERO
	var _hold_hot_t := 0.0
	var _respawn_t := 0.0
	var _thrown_flag := false
	var _on_break_cb: Callable
	var _steam_t := 0.0

	func setup(key: String, pos: Vector3, r: RandomNumberGenerator, opts := {}) -> void:
		item_key = key
		var info: Dictionary = Cat.OBJECTS.get(key, Cat.OBJECTS["red_mug"])
		display_name = opts.get("name", Cat.item_label(key, r))
		color_tag = opts.get("color", info.color)
		color_hex = opts.get("hex", info.hex)
		size_tag = opts.get("size", info.size)
		kind_tag = opts.get("kind", info.kind)
		weight_kg = opts.get("kg", info.kg)
		is_roll = opts.get("roll", info.get("roll", false))
		is_fragile = opts.get("fragile", info.get("fragile", false))
		is_hot = opts.get("hot", info.get("hot", false))
		is_slippery = opts.get("slippery", info.get("slippery", false))
		is_heavy = opts.get("heavy", info.get("heavy", false)) or weight_kg >= 4
		can_pour = opts.get("pour", info.get("pour", false))
		state = opts.get("state", "")
		_on_break_cb = opts.get("on_break", Callable())

		var tall: float = opts.get("tall", info.tall)
		if opts.get("scale_mult", 1.0) != 1.0:
			tall *= float(opts.scale_mult)
		spawn_pos = pos
		position = pos

		mass = maxf(0.8, float(weight_kg) * 1.35)
		linear_damp = 0.25 if is_roll else 1.2
		angular_damp = 0.35 if is_roll else 2.8
		collision_layer = 8
		collision_mask = 1 | 8
		can_sleep = true

		var pm := PhysicsMaterial.new()
		pm.friction = 0.18 if is_slippery else (0.55 if is_roll else 0.85)
		pm.bounce = 0.28 if is_roll else 0.05
		physics_material_override = pm

		fig = Lib.make(info.model, tall)
		add_child(fig)
		var sz := Lib.size(fig)
		var w := clampf(sz.x, 0.20, 0.72)
		var h := clampf(sz.y, 0.16, 0.68)
		var d := clampf(sz.z, 0.20, 0.72)

		var col := CollisionShape3D.new()
		if is_roll:
			var sp := SphereShape3D.new()
			sp.radius = clampf(maxf(w, maxf(h, d)) * 0.48, 0.13, 0.32)
			col.shape = sp
			col.position.y = sp.radius
		else:
			var bx := BoxShape3D.new()
			bx.size = Vector3(w, h, d)
			col.shape = bx
			col.position.y = h * 0.5
		add_child(col)

		set_meta("label", _full_label())
		set_meta("center_y", h * 0.5)
		set_meta("half_h", h * 0.5)
		set_meta("top_y", h)
		if is_heavy:
			set_meta("heavy", true)
		if can_pour:
			set_meta("can_pour", true)
		add_to_group("bi_carry")

		if opts.get("show_kg", false):
			badge = Props_Helper_Label(self, "%d kg" % weight_kg, Vector3(0, h + 0.16, 0), 0.15, Color("#ffe888"))
		elif opts.get("badge", "") != "":
			badge = Props_Helper_Label(self, opts.badge, Vector3(0, h + 0.16, 0), 0.14, Color(color_hex).lightened(0.35))

		_refresh_tint()
		Yard.thing(self, _full_label(), {"good": true, "size": Vector3(w, h, d)})

	static func Props_Helper_Label(p: Node3D, txt: String, at: Vector3, sz: float, col: Color) -> Label3D:
		if DisplayServer.get_name() == "headless":
			return null
		var l := Label3D.new()
		l.text = txt
		l.font_size = 48
		l.pixel_size = sz / 48.0
		l.outline_size = 12
		l.modulate = col
		l.outline_modulate = Color("#141212")
		l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		l.position = at
		if Lib.has_method("font"):
			l.font = Lib.font("bold")
		p.add_child(l)
		return l

	func _full_label() -> String:
		var lbl := (state + " " + display_name) if state != "" else display_name
		return lbl.capitalize()

	func set_state(new_state: String) -> void:
		state = new_state
		set_meta("label", _full_label())
		if new_state == "cooked" or new_state == "burnt":
			is_hot = true
		elif new_state == "cooled" or new_state == "clean":
			is_hot = false
		_refresh_tint()

	func _refresh_tint() -> void:
		if DisplayServer.get_name() == "headless" or fig == null:
			return
		var col = null
		match state:
			"dirty": col = Color(0.38, 0.27, 0.14, 0.58)
			"wet": col = Color(0.28, 0.65, 0.96, 0.48)
			"raw": col = Color(0.85, 0.78, 0.62, 0.28)
			"cooked": col = Color(1.0, 0.52, 0.14, 0.42)
			"burnt": col = Color(0.14, 0.10, 0.08, 0.75)
			"filled": col = Color(0.28, 0.85, 0.72, 0.35)
			"stamped": col = Color(0.95, 0.82, 0.25, 0.32)
		var mat: StandardMaterial3D = null
		if col != null:
			mat = StandardMaterial3D.new()
			mat.albedo_color = col
			mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			if state == "cooked":
				mat.emission_enabled = true
				mat.emission = Color("#ff6a18")
				mat.emission_energy_multiplier = 0.7
		elif is_hot:
			mat = StandardMaterial3D.new()
			mat.albedo_color = Color(1.0, 0.45, 0.1, 0.32)
			mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			mat.emission_enabled = true
			mat.emission = Color("#ff5a10")
			mat.emission_energy_multiplier = 0.6
		for m in fig.find_children("*", "GeometryInstance3D", true, false):
			m.material_overlay = mat

	func on_picked(_by: Node3D) -> void:
		_thrown_flag = false
		_hold_hot_t = 0.0
		if badge:
			badge.visible = false
		if is_instance_valid(locked_spot) and locked_spot.has_method("on_item_removed"):
			locked_spot.on_item_removed(self)
		locked_spot = null

	func on_dropped(_by: Node3D, _vel: Vector3) -> void:
		_hold_hot_t = 0.0
		if badge:
			badge.visible = true

	func on_thrown(_by: Node3D, _vel: Vector3) -> void:
		_thrown_flag = true
		_hold_hot_t = 0.0
		if badge:
			badge.visible = true

	func lock_at(spot: Node3D, world_pos: Vector3, yaw := 0.0, allow_take := false) -> void:
		locked_spot = spot
		freeze = true
		linear_velocity = Vector3.ZERO
		angular_velocity = Vector3.ZERO
		global_position = world_pos
		global_rotation = Vector3(0.0, yaw, 0.0)
		collision_layer = 8 if allow_take else 0
		collision_mask = 0
		set_meta("locked_in_place", not allow_take)

	func reset_home() -> void:
		locked_spot = null
		set_meta("locked_in_place", false)
		freeze = false
		sleeping = false
		collision_layer = 8
		collision_mask = 1 | 8
		linear_velocity = Vector3.ZERO
		angular_velocity = Vector3.ZERO
		global_position = spawn_pos + Vector3(0, 0.08, 0)
		global_rotation = Vector3.ZERO
		_thrown_flag = false
		_hold_hot_t = 0.0
		if badge:
			badge.visible = true

	func _physics_process(d: float) -> void:
		if _respawn_t > 0.0:
			_respawn_t -= d
			if _respawn_t <= 0.0:
				visible = true
				reset_home()
				Look.burst("poof", global_position + Vector3(0, 0.25, 0), {"size": 0.6})
			return

		if freeze:
			# Check if carried and hot
			if is_hot and is_instance_valid(Yard.me) and Yard.me.has_method("take_hit"):
				var hands = Yard.me.get("hands")
				if hands and hands.has_method("is_holding") and hands.is_holding(self):
					_hold_hot_t += d
					_steam_t += d
					if _steam_t > 0.45:
						_steam_t = 0.0
						Look.burst("smoke", global_position + Vector3(0, 0.22, 0), {"size": 0.35, "color": Color("#ff9644")})
					var limit := lerpf(10.5, 6.2, Yard.hard)
					if _hold_hot_t >= limit:
						_hold_hot_t = 0.0
						Yard.me.take_hit(0.12, self, "burned by hot " + display_name, 2.5)
						Yard.did("burn")
			_was_vel = Vector3.ZERO
			return

		# Check fall out of room
		if global_position.y < -3.5:
			reset_home()
			return

		# Fragile impact detection
		if is_fragile and _thrown_flag:
			var dv := (_was_vel - linear_velocity).length()
			if dv > 6.8:
				_shatter()
				return
			if linear_velocity.length() < 0.8:
				_thrown_flag = false
		_was_vel = linear_velocity

	func _shatter() -> void:
		Look.burst("chips", global_position + Vector3(0, 0.18, 0), {"size": 0.9, "color": Color(color_hex)})
		Yard.did("break")
		if _on_break_cb.is_valid():
			_on_break_cb.call(self)
		visible = false
		freeze = true
		collision_layer = 0
		_respawn_t = 0.75
		_thrown_flag = false


# ==============================================================================
# 2. DROP SPOT (Mat / Table Pad / Color Bin / Hook Peg / Machine Slot / Basket)
# ==============================================================================
class DropSpot extends Node3D:
	var kind := "pad"  # "pad", "bin", "hook", "slot", "basket", "bay"
	var accept_rule := {}  # {"item": node, "color": "red", "size": "big", "kind": "tool", "state": "clean", "any": true}
	var label_text := ""
	var accent := Color("#f2c230")
	var items_placed := []
	var max_items := 1
	var snap_height := 0.04
	var ring_mesh: MeshInstance3D
	var done_glow := false

	func setup(spot_kind: String, pos: Vector3, yaw: float, col: Color, lbl: String, rule := {}, cap := 1) -> void:
		kind = spot_kind
		position = pos
		rotation.y = yaw
		accent = col
		label_text = lbl
		accept_rule = rule
		max_items = cap
		set_meta("label", lbl)
		set_meta("action", "Place")
		set_meta("center_y", 0.35)
		set_meta("top_y", 0.75)
		set_meta("reach", 2.2)
		_build_visual()
		add_to_group("bi_use")
		Yard.thing(self, lbl, {"use": true, "size": Vector3(0.9, 0.6, 0.9)})

	func _build_visual() -> void:
		var m := Make.new()
		match kind:
			"pad":
				snap_height = 0.04
				m.color = accent.darkened(0.25)
				m.box("wood", Vector3(0, 0.015, 0), Vector3(0.76, 0.03, 0.76), 0.012)
				m.color = accent
				m.ring("glow", Vector3(0, 0.04, 0), 0.34, 0.025, 24)
				add_child(m.node())
			"bin":
				snap_height = 0.24
				# Colored crate / sorting bin with crisp frame and collar
				m.color = accent
				m.box("paint", Vector3(0, 0.04, 0), Vector3(0.96, 0.08, 0.84), 0.015)
				for s in [-1, 1]:
					m.box("paint", Vector3(s * 0.44, 0.28, 0), Vector3(0.08, 0.44, 0.84), 0.012)
					m.box("paint", Vector3(0, 0.28, s * 0.38), Vector3(0.96, 0.44, 0.08), 0.012)
				m.color = accent.lightened(0.25)
				m.box("glow", Vector3(0, 0.51, -0.38), Vector3(0.88, 0.04, 0.09), 0.008)
				add_child(m.node())
				# Solid outer rim
				var sb := StaticBody3D.new()
				sb.collision_layer = 1
				var sh := CollisionShape3D.new()
				sh.shape = BoxShape3D.new()
				sh.shape.size = Vector3(0.96, 0.5, 0.84)
				sh.position = Vector3(0, 0.25, 0)
				sb.add_child(sh)
				add_child(sb)
			"hook":
				snap_height = 1.12
				var rack := Lib.make("fantasy_props_megakit/peg_rack", 0.36)
				rack.position = Vector3(0, 1.15, 0.06)
				add_child(rack)
				m.color = accent
				m.ring("glow", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 1.18, -0.08)), 0.18, 0.02, 20)
				add_child(m.node())
				set_meta("center_y", 1.15)
				set_meta("top_y", 1.42)
			"slot":
				snap_height = 0.92
				# Recessed metal housing / cubby with glowing slot frame
				m.color = Color("#46505c")
				m.box("metal", Vector3(0, 0.55, 0.08), Vector3(0.84, 1.1, 0.56), 0.025)
				m.color = Color("#181c22")
				m.box("metal", Vector3(0, 0.94, -0.18), Vector3(0.56, 0.42, 0.14), 0.01)
				m.color = accent
				for sy in [0.71, 1.17]:
					m.box("glow", Vector3(0, sy, -0.21), Vector3(0.64, 0.045, 0.04), 0.006)
				for sx in [-0.30, 0.30]:
					m.box("glow", Vector3(sx, 0.94, -0.21), Vector3(0.045, 0.50, 0.04), 0.006)
				add_child(m.node())
				var sb := StaticBody3D.new()
				sb.collision_layer = 1
				var sh := CollisionShape3D.new()
				sh.shape = BoxShape3D.new()
				sh.shape.size = Vector3(0.84, 1.1, 0.56)
				sh.position = Vector3(0, 0.55, 0.08)
				sb.add_child(sh)
				add_child(sb)
				set_meta("center_y", 0.94)
				set_meta("top_y", 1.25)
			"basket":
				snap_height = 0.25
				var bask := Lib.make("basket/clothes_basket_8a3f51d3", 0.72)
				bask.scale = Vector3(1.5, 1.0, 1.5)
				add_child(bask)
				m.color = accent
				m.ring("glow", Vector3(0, 0.74, 0), 0.44, 0.03, 28)
				add_child(m.node())
				set_meta("center_y", 0.55)
				set_meta("top_y", 0.85)
			"bay":
				snap_height = 0.04
				m.color = accent
				for sx in [-0.95, 0.95]:
					m.box("glow", Vector3(sx, 0.025, 0), Vector3(0.09, 0.05, 1.9), 0.01)
				for sz in [-0.95, 0.95]:
					m.box("glow", Vector3(0, 0.025, sz), Vector3(1.9, 0.05, 0.09), 0.01)
				add_child(m.node())
				set_meta("top_y", 0.45)

		if label_text != "":
			var ly := 1.68 if kind in ["hook", "slot"] else 1.18 if kind in ["bin", "basket"] else 0.72
			CarryProp.Props_Helper_Label(self, label_text, Vector3(0, ly, 0), 0.16, accent.lightened(0.42))

	func accepts(item: CarryProp) -> bool:
		if items_placed.size() >= max_items:
			return false
		if accept_rule.get("any", false):
			return true
		if accept_rule.has("item") and accept_rule.item != item:
			return false
		if accept_rule.has("item_key") and item.item_key != accept_rule.item_key:
			return false
		if accept_rule.has("color") and item.color_tag != accept_rule.color:
			return false
		if accept_rule.has("size") and item.size_tag != accept_rule.size:
			return false
		if accept_rule.has("kind") and item.kind_tag != accept_rule.kind:
			return false
		if accept_rule.has("state") and item.state != accept_rule.state:
			return false
		return true

	func place_item(item: CarryProp) -> bool:
		if not accepts(item):
			Look.burst("sparks", global_position + Vector3(0, snap_height + 0.3, 0), {"color": Color("#ff3b30"), "size": 0.6})
			return false
		items_placed.append(item)
		var idx := items_placed.size() - 1
		var off := Vector3((idx - 0.5 * (max_items - 1)) * 0.24, snap_height, 0.0) if max_items > 1 else Vector3(0, snap_height, 0)
		if kind == "slot":
			off = Vector3(0, snap_height - 0.14, -0.14)
		elif kind == "hook":
			off = Vector3((idx - 0.5 * (max_items - 1)) * 0.28, snap_height - 0.14, -0.06)
		var world_p := global_transform * off
		item.lock_at(self, world_p, global_rotation.y, false)
		Look.burst("shine", world_p + Vector3(0, 0.2, 0), {"color": Color("#7cff7a"), "size": 0.85})
		if items_placed.size() >= max_items:
			done_glow = true
			remove_from_group("bi_use")
		return true


# ==============================================================================
# 3. BALANCE SCALE (Real tilting 2-pan balance beam with dial & green mark)
# ==============================================================================
class BalanceScale extends Node3D:
	var target_kg := 5
	var current_kg := 0
	var placed := []
	var beam: Node3D
	var pan_l: Node3D
	var pan_r: Node3D
	var needle: Node3D
	var readout: Label3D
	var hold_t := 0.0
	var balanced := false
	var _angle := 0.35

	func setup(pos: Vector3, yaw: float, goal_kg: int) -> void:
		position = pos
		rotation.y = yaw
		target_kg = goal_kg
		set_meta("label", "Scale (%d kg)" % target_kg)
		set_meta("action", "Weigh")
		set_meta("center_y", 0.95)
		set_meta("top_y", 1.55)
		set_meta("reach", 2.3)
		add_to_group("bi_use")

		# Base pedestal & column
		var m := Make.new()
		m.color = Color("#4a3a28")
		m.box("wood", Vector3(0, 0.36, 0), Vector3(1.5, 0.72, 0.76), 0.025)
		m.color = Color("#c89b3c")
		m.tube("gold", Vector3(0, 0.72, 0), Vector3(0, 1.52, 0), 0.055, 14)
		m.box("metal", Vector3(0, 0.75, 0), Vector3(0.45, 0.06, 0.32), 0.015)
		# Green dial arc indicator at top
		m.color = Color("#34d95a")
		m.box("glow", Vector3(0, 1.62, -0.05), Vector3(0.18, 0.07, 0.04), 0.008)
		add_child(m.node())

		var sb := StaticBody3D.new()
		sb.collision_layer = 1
		var sh := CollisionShape3D.new()
		sh.shape = BoxShape3D.new()
		sh.shape.size = Vector3(1.5, 0.72, 0.76)
		sh.position = Vector3(0, 0.36, 0)
		sb.add_child(sh)
		add_child(sb)

		# Pivoting beam
		beam = Node3D.new()
		beam.position = Vector3(0, 1.48, 0)
		add_child(beam)
		var bm := Make.new()
		bm.color = Color("#d4aa48")
		bm.box("gold", Vector3.ZERO, Vector3(1.22, 0.06, 0.06), 0.015)
		bm.color = Color("#f0382c")
		bm.box("paint", Vector3(0, 0.14, -0.02), Vector3(0.035, 0.24, 0.025), 0.005)
		beam.add_child(bm.node())

		# Left counterweight pan & right loading pan
		pan_l = Node3D.new()
		pan_l.position = Vector3(-0.56, -0.40, 0)
		beam.add_child(pan_l)
		var plm := Make.new()
		plm.color = Color("#8c7648")
		plm.tube("metal", Vector3(0, 0.40, 0), Vector3(0, 0.02, 0), 0.015, 8)
		plm.tube("gold", Vector3(0, 0, 0), Vector3(0, 0.04, 0), 0.24, 16)
		plm.color = Color("#3c424c")
		plm.tube("metal", Vector3(0, 0.04, 0), Vector3(0, 0.26, 0), 0.13, 12)
		pan_l.add_child(plm.node())
		CarryProp.Props_Helper_Label(pan_l, "%d kg" % target_kg, Vector3(0, 0.34, 0), 0.18, Color("#ffd866"))

		pan_r = Node3D.new()
		pan_r.position = Vector3(0.56, -0.40, 0)
		beam.add_child(pan_r)
		var prm := Make.new()
		prm.color = Color("#8c7648")
		prm.tube("metal", Vector3(0, 0.40, 0), Vector3(0, 0.02, 0), 0.015, 8)
		prm.color = Color("#d8b658")
		prm.tube("gold", Vector3(0, 0, 0), Vector3(0, 0.04, 0), 0.28, 16)
		prm.color = Color("#64e87c")
		prm.ring("glow", Vector3(0, 0.05, 0), 0.26, 0.018, 20)
		pan_r.add_child(prm.node())

		readout = CarryProp.Props_Helper_Label(self, "0 / %d kg" % target_kg, Vector3(0, 1.88, 0), 0.24, Color("#fff2b8"))
		Yard.thing(self, "balance scale", {"use": true, "size": Vector3(1.5, 1.6, 0.8)})

	func place_item(item: CarryProp) -> bool:
		if placed.size() >= 4 or item in placed:
			return false
		placed.append(item)
		_recalc()
		var idx := placed.size() - 1
		var off := Vector3((idx % 2 - 0.5) * 0.20, 0.06 + float(idx / 2) * 0.22, 0.0)
		item.lock_at(self, pan_r.global_position + off, global_rotation.y, true)  # allow taking back off if overloaded!
		Yard.did("weigh down")
		Look.burst("shine", pan_r.global_position + Vector3(0, 0.2, 0), {"color": Color("#64ff7a") if current_kg == target_kg else Color("#ffd850"), "size": 0.6})
		return true

	func on_item_removed(item: CarryProp) -> void:
		placed.erase(item)
		_recalc()

	func _recalc() -> void:
		current_kg = 0
		for it in placed:
			if is_instance_valid(it):
				current_kg += it.weight_kg
		if readout:
			readout.text = "%d / %d kg" % [current_kg, target_kg]
			readout.modulate = Color("#64ff7a") if current_kg == target_kg else (Color("#ff6254") if current_kg > target_kg else Color("#fff2b8"))

	func _physics_process(d: float) -> void:
		var diff := float(target_kg - current_kg)
		var want_a := clampf(diff * 0.11, -0.36, 0.36)
		_angle = lerpf(_angle, want_a, minf(1.0, 6.0 * d))
		beam.rotation.z = _angle
		pan_l.rotation.z = -_angle
		pan_r.rotation.z = -_angle
		for i in placed.size():
			var it = placed[i]
			if is_instance_valid(it):
				var off := Vector3((i % 2 - 0.5) * 0.18, 0.05 + float(i / 2) * 0.22, 0.0)
				it.global_position = pan_r.global_position + off
		if current_kg == target_kg:
			hold_t += d
			if hold_t >= 0.75:
				balanced = true
		else:
			hold_t = 0.0


# ==============================================================================
# 4. POUR VESSEL (Transparent graduated vat/planter with green target band)
# ==============================================================================
class PourVessel extends Node3D:
	var fill := 0.0
	var min_fill := 0.62
	var max_fill := 0.84
	var hold_ok_t := 0.0
	var done := false
	var pouring := false
	var liquid_mesh: MeshInstance3D
	var stream_mesh: MeshInstance3D
	var status_lbl: Label3D
	var _liquid_col := Color("#3aa8f2")

	func setup(pos: Vector3, liquid_col: Color, target_min := 0.62, target_max := 0.84, lbl := "Fill Tank") -> void:
		position = pos
		_liquid_col = liquid_col
		min_fill = target_min
		max_fill = target_max
		set_meta("label", lbl)
		set_meta("action", "Hold to Pour")
		set_meta("center_y", 0.65)
		set_meta("top_y", 1.10)
		set_meta("reach", 2.35)
		set_meta("prefer_use_while_holding", true)
		add_to_group("bi_use")
		add_to_group("bi_pour")

		var m := Make.new()
		m.color = Color("#4a525e")
		m.tube("metal", Vector3(0, 0, 0), Vector3(0, 0.14, 0), 0.42, 20)
		m.tube("metal", Vector3(0, 1.06, 0), Vector3(0, 1.14, 0), 0.42, 20)
		for i in 4:
			var a := i * PI * 0.5
			m.tube("metal", Vector3(cos(a) * 0.39, 0.12, sin(a) * 0.39), Vector3(cos(a) * 0.39, 1.08, sin(a) * 0.39), 0.025, 8)
		add_child(m.node())

		var sb := StaticBody3D.new()
		sb.collision_layer = 1
		var sh := CollisionShape3D.new()
		sh.shape = CylinderShape3D.new()
		sh.shape.radius = 0.44
		sh.shape.height = 1.65
		sh.position.y = 0.825
		sb.add_child(sh)
		add_child(sb)

		if DisplayServer.get_name() != "headless":
			# Outer glass sleeve
			var gl := MeshInstance3D.new()
			var gc := CylinderMesh.new()
			gc.top_radius = 0.36
			gc.bottom_radius = 0.36
			gc.height = 0.94
			gl.mesh = gc
			gl.position.y = 0.60
			gl.material_override = load("res://play/bring_it/props.gd")._mat(Color("#d8f0ff"), 0.15, 0.0, 0.0, 0.26)
			add_child(gl)

			# Target green band
			var band := MeshInstance3D.new()
			var bc := CylinderMesh.new()
			bc.top_radius = 0.385
			bc.bottom_radius = 0.385
			bc.height = (max_fill - min_fill) * 0.90
			band.mesh = bc
			band.position.y = 0.15 + 0.5 * (min_fill + max_fill) * 0.90
			band.material_override = load("res://play/bring_it/props.gd")._mat(Color("#3ce868"), 0.3, 0.0, 1.2, 0.45)
			add_child(band)

			# Rising liquid cylinder
			liquid_mesh = MeshInstance3D.new()
			var lc := CylinderMesh.new()
			lc.top_radius = 0.33
			lc.bottom_radius = 0.33
			lc.height = 0.90
			liquid_mesh.mesh = lc
			liquid_mesh.material_override = load("res://play/bring_it/props.gd")._mat(_liquid_col, 0.18, 0.0, 0.35, 0.88)
			liquid_mesh.visible = false
			add_child(liquid_mesh)

			# Pouring stream
			stream_mesh = MeshInstance3D.new()
			var sc := CylinderMesh.new()
			sc.top_radius = 0.03
			sc.bottom_radius = 0.055
			sc.height = 0.9
			stream_mesh.mesh = sc
			stream_mesh.position = Vector3(0, 1.05, 0)
			stream_mesh.material_override = load("res://play/bring_it/props.gd")._mat(_liquid_col.lightened(0.2), 0.1, 0.0, 0.5, 0.85)
			stream_mesh.visible = false
			add_child(stream_mesh)

		status_lbl = CarryProp.Props_Helper_Label(self, "Pour to green mark", Vector3(0, 1.72, 0), 0.16, Color("#a8f5bc"))
		Yard.thing(self, lbl, {"use": true, "size": Vector3(0.9, 1.2, 0.9)})

	func pour_tick(d: float, is_pouring: bool) -> int:
		# Returns: 0 normal, 1 just completed, -1 overflowed
		pouring = is_pouring
		if stream_mesh:
			stream_mesh.visible = is_pouring and not done
		if done:
			return 0
		if is_pouring:
			fill += d * 0.24
			hold_ok_t = 0.0
		if fill > max_fill + 0.015:
			# Overflow! Splash and drain back partway (no limbo deadband above max_fill)
			Look.burst("splash", global_position + Vector3(0, 1.15, 0), {"color": _liquid_col, "size": 1.1})
			fill = maxf(0.18, min_fill - 0.28)
			hold_ok_t = 0.0
			_update_vis()
			return -1
		if not is_pouring:
			if fill >= min_fill and fill <= max_fill:
				hold_ok_t += d
				if hold_ok_t >= 0.35:
					done = true
					Look.burst("shine", global_position + Vector3(0, 1.15, 0), {"color": Color("#64ff7a"), "size": 1.1})
					Yard.did("pour")
					_update_vis()
					return 1
			else:
				hold_ok_t = 0.0
		_update_vis()
		return 0

	func _update_vis() -> void:
		if liquid_mesh:
			liquid_mesh.visible = fill > 0.01
			var h := clampf(fill, 0.01, 1.0)
			liquid_mesh.scale = Vector3(1.0, h, 1.0)
			liquid_mesh.position.y = 0.15 + h * 0.45
		if status_lbl:
			if done:
				status_lbl.text = "Filled!"
				status_lbl.modulate = Color("#64ff7a")
			elif fill >= min_fill and fill <= max_fill:
				status_lbl.text = "Hold! In the green!"
				status_lbl.modulate = Color("#7aff8a")
			else:
				status_lbl.text = "%d%% (Target %d-%d%%)" % [roundi(fill * 100.0), roundi(min_fill * 100.0), roundi(max_fill * 100.0)]
				status_lbl.modulate = Color("#fff4c4")


# ==============================================================================
# 5. LOADED TRAY (Carry without tilting or spilling!)
# ==============================================================================
class TrayProp extends CarryProp:
	var tilt := 0.0  # 0 steady .. 1.0 spilled
	var tilt_vec := Vector2.ZERO
	var _prev_vel := Vector3.ZERO
	var _prev_yaw := 0.0
	var _wobble_t := 0.0
	var cups_node: Node3D
	var on_spill_cb: Callable

	func setup_tray(pos: Vector3, r: RandomNumberGenerator, cup_models: Array, spill_cb: Callable) -> void:
		item_key = "tray"
		display_name = "loaded tray"
		color_tag = "gold"
		color_hex = "#d8a458"
		size_tag = "big"
		kind_tag = "dish"
		weight_kg = 2
		spawn_pos = pos
		position = pos
		on_spill_cb = spill_cb

		mass = 2.5
		linear_damp = 1.8
		angular_damp = 4.0
		collision_layer = 8
		collision_mask = 1 | 8

		fig = Lib.make("kitchen_objects/tray015", 0.08)
		fig.scale = Vector3(1.45, 1.45, 1.45)
		add_child(fig)

		cups_node = Node3D.new()
		cups_node.position.y = 0.06
		add_child(cups_node)
		var offsets := [Vector3(-0.15, 0, -0.06), Vector3(0.15, 0, -0.04), Vector3(0.0, 0, 0.10)]
		for i in mini(3, cup_models.size()):
			var c := Lib.make(cup_models[i], 0.18)
			c.position = offsets[i]
			cups_node.add_child(c)

		var col := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(0.56, 0.22, 0.44)
		col.shape = bx
		col.position.y = 0.11
		add_child(col)

		set_meta("label", "Loaded Tray")
		set_meta("center_y", 0.12)
		set_meta("half_h", 0.11)
		set_meta("top_y", 0.30)
		set_meta("is_tray", true)
		add_to_group("bi_carry")
		Yard.thing(self, "loaded tray", {"good": true, "size": Vector3(0.56, 0.28, 0.44)})

	func tick_balance(d: float, carrier: CharacterBody3D, steady_bonus: float) -> bool:
		# Returns true if it just spilled!
		var v := carrier.velocity
		var flat_spd := Vector2(v.x, v.z).length()
		var accel := (v - _prev_vel) / maxf(d, 0.008)
		var yaw_rate := absf(wrapf(carrier.rotation.y - _prev_yaw, -PI, PI)) / maxf(d, 0.008)
		_prev_vel = v
		_prev_yaw = carrier.rotation.y

		var safe_spd := lerpf(5.0, 4.1, Yard.hard) * steady_bonus
		var stress := 0.0
		if flat_spd > safe_spd:
			stress += (flat_spd - safe_spd) * 0.48
		if absf(v.y) > 2.2 or not carrier.is_on_floor():
			stress += 1.4
		if accel.length() > 14.0:
			stress += (accel.length() - 14.0) * 0.06
		if yaw_rate > 4.5:
			stress += (yaw_rate - 4.5) * 0.14
		if carrier.get("zone") == "ice":
			stress += 0.55

		if stress > 0.0:
			tilt = minf(1.0, tilt + stress * d)
		else:
			tilt = maxf(0.0, tilt - 0.95 * d)

		_wobble_t += d
		if cups_node:
			cups_node.rotation.z = sin(_wobble_t * 14.0) * tilt * 0.38
			cups_node.rotation.x = cos(_wobble_t * 11.0) * tilt * 0.28

		if tilt >= 1.0:
			tilt = 0.0
			Look.burst("splash", global_position + Vector3(0, 0.2, 0), {"color": Color("#7ac8ff"), "size": 1.1})
			if on_spill_cb.is_valid():
				on_spill_cb.call(global_position)
			reset_home()
			return true
		return false


# ==============================================================================
# 6. PUSH CART (Wheeled cart pushed smoothly through doors into a bay)
# ==============================================================================
class PushCart extends CharacterBody3D:
	var target_bay := Vector3.ZERO
	var doorway_pos := Vector3.INF
	var arrived := false
	var _glide := Vector3.ZERO
	var _push_t := 0.0

	func setup(pos: Vector3, yaw: float, model_id: String, bay: Vector3, door_at := Vector3.INF) -> void:
		position = pos
		rotation.y = yaw
		target_bay = bay
		doorway_pos = door_at
		collision_layer = 1 | 8
		collision_mask = 1
		var fig := Lib.make(model_id, 0.96)
		add_child(fig)
		var col := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(0.92, 0.88, 1.12)
		col.shape = bx
		col.position.y = 0.44
		add_child(col)
		CarryProp.Props_Helper_Label(self, "Push Cart", Vector3(0, 1.38, 0), 0.16, Color("#ffd866"))
		Yard.thing(self, "wheeled cart", {"use": true, "size": Vector3(1.0, 0.95, 1.2)})

	func _physics_process(d: float) -> void:
		if arrived or not is_instance_valid(Yard.me):
			return
		var me := Yard.me
		var diff := global_position - me.global_position
		var flat := Vector3(diff.x, 0.0, diff.z)
		var dist := flat.length()
		if dist < 1.38 and absf(diff.y) < 1.2:
			var push_dir := flat.normalized() if dist > 0.05 else Vector3.FORWARD
			var me_vel := Vector3(me.velocity.x, 0.0, me.velocity.z) if "velocity" in me else Vector3.ZERO
			var into := me_vel.dot(push_dir)
			if into > 0.4:
				# Gentle doorway alignment assist when heading near the doorway
				var dir := push_dir
				if doorway_pos != Vector3.INF and global_position.distance_to(doorway_pos) < 3.2:
					var to_door := Vector3(doorway_pos.x - global_position.x, 0.0, doorway_pos.z - global_position.z)
					if to_door.length() > 0.2 and to_door.normalized().dot(push_dir) > 0.45:
						dir = dir.lerp(to_door.normalized(), 0.45).normalized()
				_glide = dir * clampf(into * 0.92, 1.4, 3.6)
				_push_t += d
				if _push_t > 0.45:
					_push_t = 0.0
					Yard.did("push")
					Look.burst("dust", global_position + Vector3(0, 0.1, 0), {"size": 0.4})
		_glide = _glide.move_toward(Vector3.ZERO, 6.5 * d)
		velocity = Vector3(_glide.x, -6.0 if not is_on_floor() else 0.0, _glide.z)
		move_and_slide()
		if _glide.length() > 0.3:
			var want_yaw := atan2(-_glide.x, -_glide.z)
			rotation.y = lerp_angle(rotation.y, want_yaw, minf(1.0, 4.5 * d))
		var to_bay := Vector2(target_bay.x - global_position.x, target_bay.z - global_position.z).length()
		if to_bay < 0.95:
			arrived = true
			_glide = Vector3.ZERO
			global_position.x = target_bay.x
			global_position.z = target_bay.z
			Look.burst("shine", global_position + Vector3(0, 0.8, 0), {"color": Color("#64ff7a"), "size": 1.2})


# ==============================================================================
# 7. PULL SLEDGE (Heavy loaded sledge with tow rope hitched with X)
# ==============================================================================
class PullSledge extends CharacterBody3D:
	var target_bay := Vector3.ZERO
	var arrived := false
	var rope_mesh: MeshInstance3D
	var hitched_by: Node3D = null

	func setup(pos: Vector3, yaw: float, bay: Vector3, cargo_model := "containers_storage/wooden_crate_01") -> void:
		position = pos
		rotation.y = yaw
		target_bay = bay
		collision_layer = 8
		collision_mask = 1
		set_meta("label", "Tow Sledge")
		set_meta("action", "Grab Rope")
		set_meta("center_y", 0.45)
		set_meta("top_y", 0.95)
		set_meta("reach", 2.35)
		add_to_group("bi_use")

		var m := Make.new()
		m.color = Color("#6a482c")
		for sx in [-0.42, 0.42]:
			m.box("wood", Vector3(sx, 0.06, 0), Vector3(0.10, 0.12, 1.32), 0.02)
		m.color = Color("#8c623a")
		m.box("wood", Vector3(0, 0.16, 0), Vector3(1.02, 0.08, 1.15), 0.02)
		# Brass tow ring on front
		m.color = Color("#f0be38")
		m.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 0.28, -0.66)), 0.11, 0.024, 14)
		add_child(m.node())

		var cargo := Lib.make(cargo_model, 0.65)
		cargo.position = Vector3(0, 0.20, 0.05)
		add_child(cargo)

		var col := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(1.0, 0.85, 1.2)
		col.shape = bx
		col.position.y = 0.425
		add_child(col)

		if DisplayServer.get_name() != "headless":
			rope_mesh = MeshInstance3D.new()
			var rc := CylinderMesh.new()
			rc.top_radius = 0.025
			rc.bottom_radius = 0.025
			rc.height = 1.0
			rope_mesh.mesh = rc
			rope_mesh.material_override = load("res://play/bring_it/props.gd")._mat(Color("#d8b26a"), 0.8)
			rope_mesh.visible = false
			add_child(rope_mesh)

		CarryProp.Props_Helper_Label(self, "Heavy Sledge", Vector3(0, 1.32, 0), 0.16, Color("#ffd866"))
		Yard.thing(self, "heavy sledge", {"use": true, "size": Vector3(1.0, 0.9, 1.3)})

	func hitch(by: Node3D) -> void:
		if arrived:
			return
		hitched_by = by
		Yard.did("tie")
		Look.burst("sparks", global_position + Vector3(0, 0.35, 0), {"color": Color("#ffd850"), "size": 0.5})

	func _physics_process(d: float) -> void:
		if arrived:
			if rope_mesh:
				rope_mesh.visible = false
			return
		if is_instance_valid(hitched_by):
			var hands = hitched_by.get("hands")
			if hands == null or hands.hitched_sledge != self:
				hitched_by = null
		if is_instance_valid(hitched_by):
			var pull_pt := hitched_by.global_position
			var to_me := Vector3(pull_pt.x - global_position.x, 0.0, pull_pt.z - global_position.z)
			var dist := to_me.length()
			if dist > 3.6:
				var hands = hitched_by.get("hands")
				if hands:
					hands.hitched_sledge = null
				hitched_by = null
			elif dist > 1.25:
				var dir := to_me.normalized()
				var pull_spd := clampf((dist - 1.15) * 4.2, 0.0, 3.8)
				velocity = Vector3(dir.x * pull_spd, -6.0 if not is_on_floor() else 0.0, dir.z * pull_spd)
				move_and_slide()
				rotation.y = lerp_angle(rotation.y, atan2(-dir.x, -dir.z), minf(1.0, 6.0 * d))
				if Engine.get_physics_frames() % 18 == 0:
					Look.burst("dust", global_position + Vector3(0, 0.08, 0), {"size": 0.45})
			if rope_mesh:
				rope_mesh.visible = true
				var a := global_position + Vector3(0, 0.30, 0)
				var b := hitched_by.global_position + Vector3(0, 0.72, 0)
				var mid := (a + b) * 0.5
				var span := maxf(0.1, a.distance_to(b))
				rope_mesh.global_position = mid
				rope_mesh.scale = Vector3(1.0, span, 1.0)
				if span > 0.12:
					var up_dir := (b - a).normalized()
					var ref := Vector3.RIGHT if absf(up_dir.y) > 0.95 else Vector3.UP
					rope_mesh.global_basis = Basis.looking_at(ref.cross(up_dir).normalized(), up_dir)
		else:
			if rope_mesh:
				rope_mesh.visible = false
			velocity = Vector3(0, -6.0 if not is_on_floor() else 0.0, 0)
			move_and_slide()

		if Vector2(target_bay.x - global_position.x, target_bay.z - global_position.z).length() < 1.05:
			arrived = true
			if is_instance_valid(hitched_by):
				var hands = hitched_by.get("hands")
				if hands and hands.hitched_sledge == self:
					hands.hitched_sledge = null
			hitched_by = null
			remove_from_group("bi_use")
			Look.burst("shine", global_position + Vector3(0, 0.8, 0), {"color": Color("#64ff7a"), "size": 1.2})


# ==============================================================================
# 8. WORK STATION (Multi-step processor: Wash / Dry / Cook / Cool / Fill / Stamp)
# ==============================================================================
class WorkStation extends Node3D:
	var station_kind := "wash"
	var accept_state := "dirty"
	var output_state := "wet"
	var process_secs := 2.4
	var burn_secs := 0.0
	var active_item: CarryProp = null
	var timer := 0.0
	var burn_t := 0.0
	var state_mode := "idle"  # "idle", "working", "ready"
	var status_lbl: Label3D
	var ring_node: Node3D
	var top_y := 0.92
	var did_play_name := "wash"
	var _fx_t := 0.0

	func setup(pos: Vector3, yaw: float, model_id: String, kind: String, in_st: String, out_st: String, secs: float, lbl: String, play_tag: String, burns := 0.0) -> void:
		position = pos
		rotation.y = yaw
		station_kind = kind
		accept_state = in_st
		output_state = out_st
		process_secs = secs
		burn_secs = burns
		did_play_name = play_tag
		set_meta("label", lbl)
		set_meta("action", "Use")
		set_meta("center_y", 0.65)
		set_meta("top_y", 1.15)
		set_meta("reach", 2.35)
		add_to_group("bi_use")

		var fig := Lib.make(model_id, 0.92)
		add_child(fig)
		var sz := Lib.size(fig)
		top_y = clampf(sz.y, 0.72, 1.05)

		var sb := StaticBody3D.new()
		sb.collision_layer = 1
		var sh := CollisionShape3D.new()
		sh.shape = BoxShape3D.new()
		sh.shape.size = Vector3(clampf(sz.x, 0.75, 1.4), top_y, clampf(sz.z, 0.65, 1.1))
		sh.position.y = top_y * 0.5
		sb.add_child(sh)
		add_child(sb)

		status_lbl = CarryProp.Props_Helper_Label(self, lbl, Vector3(0, top_y + 0.72, 0), 0.16, Color("#a8ecff"))
		Yard.thing(self, lbl, {"use": true, "size": Vector3(1.0, top_y, 0.9)})

	func try_accept(item: CarryProp) -> bool:
		if state_mode != "idle" or item.state != accept_state:
			return false
		active_item = item
		item.lock_at(self, global_position + Vector3(0, top_y + 0.04, 0), global_rotation.y, false)
		state_mode = "working"
		timer = process_secs
		burn_t = 0.0
		if status_lbl:
			status_lbl.text = "Working..."
			status_lbl.modulate = Color("#ffd850")
		Look.burst("splash" if station_kind == "wash" else "sparks", global_position + Vector3(0, top_y + 0.2, 0), {"size": 0.6})
		Yard.did("turn knob")
		return true

	func on_item_removed(item: CarryProp) -> void:
		if active_item == item:
			active_item = null
			state_mode = "idle"
			burn_t = 0.0
			if status_lbl:
				status_lbl.text = get_meta("label", "Station")
				status_lbl.modulate = Color("#a8ecff")

	func _physics_process(d: float) -> void:
		if state_mode == "working":
			timer -= d
			_fx_t += d
			if _fx_t > 0.35:
				_fx_t = 0.0
				var fx := "splash" if station_kind == "wash" else ("smoke" if station_kind in ["cook", "dry"] else "magic")
				Look.burst(fx, global_position + Vector3(0, top_y + 0.25, 0), {"size": 0.45})
			if status_lbl:
				status_lbl.text = "%s %.1fs" % [station_kind.capitalize(), maxf(0.0, timer)]
			if timer <= 0.0:
				state_mode = "ready"
				if is_instance_valid(active_item):
					active_item.set_state(output_state)
					active_item.set_meta("locked_in_place", false)
					active_item.collision_layer = 8
				if did_play_name != "":
					Yard.did(did_play_name)
				Look.burst("shine", global_position + Vector3(0, top_y + 0.35, 0), {"color": Color("#64ff7a"), "size": 1.0})
				if status_lbl:
					status_lbl.text = "Ready! Take it"
					status_lbl.modulate = Color("#64ff7a")
				burn_t = burn_secs
		elif state_mode == "ready" and burn_t > 0.0:
			burn_t -= d
			if burn_t < 2.5 and status_lbl:
				status_lbl.text = "HURRY! Burning!"
				status_lbl.modulate = Color("#ff5030")
			if burn_t <= 0.0 and is_instance_valid(active_item):
				# Burns! Resets back to raw so player can redo without soft-lock
				Look.burst("smoke", global_position + Vector3(0, top_y + 0.3, 0), {"color": Color("#2a2220"), "size": 1.1})
				Yard.did("burn")
				active_item.set_state(accept_state)
				active_item.set_meta("locked_in_place", false)
				active_item.collision_layer = 8
				active_item = null
				state_mode = "idle"
				if status_lbl:
					status_lbl.text = "Scorched! Try again"
					status_lbl.modulate = Color("#ff5030")


# ==============================================================================
# 9. PACKED DELIVERY CRATE (Open with X -> reveals loose CarryProps inside!)
# ==============================================================================
class PackedCrate extends Node3D:
	var opened := false
	var lid: Node3D
	var on_open_cb: Callable

	func setup(pos: Vector3, yaw: float, cb: Callable) -> void:
		position = pos
		rotation.y = yaw
		on_open_cb = cb
		set_meta("label", "Sealed Crate")
		set_meta("action", "Unpack")
		set_meta("center_y", 0.42)
		set_meta("top_y", 0.90)
		set_meta("reach", 2.3)
		add_to_group("bi_use")

		var base := Lib.make("containers_storage/wooden_crate_01", 0.68)
		add_child(base)
		var m := Make.new()
		m.color = Color("#d49e52")
		m.box("wood", Vector3(0, 0.03, 0), Vector3(0.92, 0.06, 0.72), 0.015)
		m.color = Color("#e8c848")
		m.box("paint", Vector3(0, 0.065, 0), Vector3(0.94, 0.015, 0.14), 0.005)
		lid = m.node()
		lid.position = Vector3(0, 0.68, 0)
		add_child(lid)

		var sb := StaticBody3D.new()
		sb.collision_layer = 1
		var sh := CollisionShape3D.new()
		sh.shape = BoxShape3D.new()
		sh.shape.size = Vector3(0.9, 0.68, 0.72)
		sh.position.y = 0.34
		sb.add_child(sh)
		add_child(sb)

		CarryProp.Props_Helper_Label(self, "Delivery Crate", Vector3(0, 1.22, 0), 0.16, Color("#ffe878"))
		Yard.thing(self, "delivery crate", {"use": true, "size": Vector3(0.95, 0.75, 0.75)})

	func open_box() -> bool:
		if opened:
			return false
		opened = true
		remove_from_group("bi_use")
		if lid:
			lid.visible = false
		Look.burst("chips", global_position + Vector3(0, 0.75, 0), {"size": 0.9})
		Yard.did("open")
		Yard.did("chest")
		Yard.did("open drawer")
		if on_open_cb.is_valid():
			on_open_cb.call(global_position)
		return true


# ==============================================================================
# 10. BLUEPRINT EASEL (Picture diagram for "lay_table")
# ==============================================================================
class BlueprintEasel extends Node3D:
	func setup(pos: Vector3, yaw: float, slots: Array) -> void:
		position = pos
		rotation.y = yaw
		var m := Make.new()
		m.color = Color("#7a5230")
		m.tube("wood", Vector3(-0.48, 0, 0.1), Vector3(-0.35, 1.65, 0), 0.032, 8)
		m.tube("wood", Vector3(0.48, 0, 0.1), Vector3(0.35, 1.65, 0), 0.032, 8)
		m.tube("wood", Vector3(0, 0, 0.55), Vector3(0, 1.55, 0.05), 0.032, 8)
		m.box("wood", Vector3(0, 0.95, 0), Vector3(1.18, 0.78, 0.06), 0.02)
		m.color = Color("#f6eed8")
		m.box("paint", Vector3(0, 0.96, -0.035), Vector3(1.06, 0.66, 0.02), 0.008)
		# Draw colored token squares representing Left / Center / Right positions!
		for i in slots.size():
			var sx := (i - 0.5 * (slots.size() - 1)) * 0.34
			m.color = Color(slots[i].hex)
			m.box("glow", Vector3(sx, 1.02, -0.055), Vector3(0.22, 0.22, 0.025), 0.006)
		add_child(m.node())

		if DisplayServer.get_name() != "headless":
			var title := Label3D.new()
			title.text = "TABLE PLAN"
			title.font_size = 44
			title.pixel_size = 0.0026
			title.modulate = Color("#241c14")
			title.position = Vector3(0, 1.22, -0.055)
			title.rotation.y = PI
			add_child(title)
			for i in slots.size():
				var sx := (i - 0.5 * (slots.size() - 1)) * 0.34
				var sl := Label3D.new()
				sl.text = slots[i].short
				sl.font_size = 38
				sl.pixel_size = 0.0022
				sl.modulate = Color("#1e1814")
				sl.position = Vector3(sx, 0.80, -0.055)
				sl.rotation.y = PI
				add_child(sl)


# ==============================================================================
# 11. WORK NPC (Animated person who asks for an item in words & celebrates)
# ==============================================================================
class WorkNpc extends Node3D:
	var npc_name := "Clerk"
	var wanted_key := ""
	var satisfied := false
	var fig: Node3D
	var bubble_lbl: Label3D
	var _yaw := 0.0

	func setup(pos: Vector3, yaw: float, model_id: String, name_txt: String, ask_short: String) -> void:
		position = pos
		rotation.y = yaw
		npc_name = name_txt
		set_meta("label", name_txt)
		set_meta("action", "Hand to")
		set_meta("center_y", 0.95)
		set_meta("top_y", 1.85)
		set_meta("reach", 2.45)
		add_to_group("bi_use")
		add_to_group("mild")

		fig = Lib.make(model_id, 1.72)
		add_child(fig)
		Lib.play(fig, "wave")

		var sb := StaticBody3D.new()
		sb.collision_layer = 1
		var sh := CollisionShape3D.new()
		sh.shape = CylinderShape3D.new()
		sh.shape.radius = 0.34
		sh.shape.height = 1.72
		sh.position.y = 0.86
		sb.add_child(sh)
		add_child(sb)

		bubble_lbl = CarryProp.Props_Helper_Label(self, "%s:\n\"%s\"" % [npc_name, ask_short], Vector3(0, 2.28, 0), 0.17, Color("#fff8d4"))
		Yard.thing(self, npc_name, {"use": true, "good": true, "size": Vector3(0.7, 1.75, 0.7)})

	func celebrate(msg := "Thank you!") -> void:
		satisfied = true
		remove_from_group("bi_use")
		Lib.play(fig, "cheer")
		if bubble_lbl:
			bubble_lbl.text = "%s: %s" % [npc_name, msg]
			bubble_lbl.modulate = Color("#7aff8a")
		Look.burst("confetti", global_position + Vector3(0, 1.9, 0), {"size": 0.9})
		Yard.did("talk")
		Yard.did("trade")

	func _process(d: float) -> void:
		if fig == null or not is_instance_valid(Yard.me):
			return
		var loc := to_local(Yard.me.global_position)
		if Vector2(loc.x, loc.z).length() < 7.0:
			_yaw = lerp_angle(_yaw, atan2(-loc.x, -loc.z), minf(1.0, 5.0 * d))
			fig.rotation.y = _yaw


# ==============================================================================
# 12. INTERACTIVE DOOR (Swinging or locked door for push_cart & unlock_fetch)
# ==============================================================================
class WorkDoor extends Node3D:
	var is_open := false
	var needs_key := false
	var leaf: Node3D
	var lock_vis: Node3D
	var door_body: StaticBody3D
	var _open_a := 0.0

	func setup(pos: Vector3, yaw: float, wide := 2.1, high := 2.4, locked := false) -> void:
		position = pos
		rotation.y = yaw
		needs_key = locked
		set_meta("label", "Locked Door" if locked else "Door")
		set_meta("action", "Unlock" if locked else "Open")
		set_meta("center_y", 1.1)
		set_meta("top_y", 2.3)
		set_meta("reach", 2.55)
		set_meta("prefer_use_while_holding", true)
		add_to_group("bi_use")
		add_to_group("bi_pour")

		var m := Make.new()
		m.color = Color("#584434")
		for s in [-1, 1]:
			m.box("wood", Vector3(s * (wide * 0.5 + 0.14), high * 0.5, 0), Vector3(0.28, high, 0.34), 0.03)
		m.box("wood", Vector3(0, high + 0.16, 0), Vector3(wide + 0.56, 0.32, 0.34), 0.03)
		add_child(m.node())

		leaf = Node3D.new()
		leaf.position = Vector3(-wide * 0.5, 0, 0)
		add_child(leaf)
		var lm := Make.new()
		lm.color = Color("#8c5e38") if not locked else Color("#7a3630")
		lm.box("wood", Vector3(wide * 0.5, high * 0.5, 0), Vector3(wide - 0.06, high - 0.06, 0.12), 0.02)
		lm.color = Color("#f0c848")
		lm.ball("gold", Vector3(wide - 0.22, high * 0.48, -0.10), 0.06, 1.0, 10)
		lm.ball("gold", Vector3(wide - 0.22, high * 0.48, 0.10), 0.06, 1.0, 10)
		leaf.add_child(lm.node())

		if locked:
			var km := Make.new()
			km.color = Color("#f4c21f")
			km.box("glow", Vector3(wide * 0.5, high * 0.52, -0.11), Vector3(0.28, 0.26, 0.08), 0.02)
			km.box("glow", Vector3(wide * 0.5, high * 0.52, 0.11), Vector3(0.28, 0.26, 0.08), 0.02)
			lock_vis = km.node()
			leaf.add_child(lock_vis)

		door_body = StaticBody3D.new()
		door_body.collision_layer = 1
		var sh := CollisionShape3D.new()
		sh.shape = BoxShape3D.new()
		sh.shape.size = Vector3(wide, high, 0.20)
		sh.position = Vector3(wide * 0.5, high * 0.5, 0)
		door_body.add_child(sh)
		leaf.add_child(door_body)

		Yard.thing(self, "locked door" if locked else "door", {"use": true, "size": Vector3(wide, high, 0.35)})

	func try_open(has_key := false) -> bool:
		if is_open:
			return false
		if needs_key and not has_key:
			Look.burst("sparks", global_position + Vector3(0, 1.2, 0), {"color": Color("#ff4030"), "size": 0.6})
			return false
		is_open = true
		remove_from_group("bi_use")
		door_body.collision_layer = 0
		if lock_vis:
			lock_vis.visible = false
			Yard.did("unlock")
		Yard.did("open")
		Look.burst("shine", global_position + Vector3(0, 1.2, 0), {"color": Color("#ffe26a"), "size": 0.8})
		return true

	func _physics_process(d: float) -> void:
		var want := 1.65 if is_open else 0.0
		if absf(_open_a - want) > 0.005:
			_open_a = lerpf(_open_a, want, minf(1.0, 7.0 * d))
			leaf.rotation.y = _open_a


# ==============================================================================
# 13. STEAM / HEAT VENT HAZARD (Telegraphed pulsing hazard that deals real hurt)
# ==============================================================================
class HazardVent extends Node3D:
	var cycle := 4.4
	var warn_dur := 1.1
	var hot_dur := 1.3
	var clock := 0.0
	var radius := 1.25
	var hurt_cd := 0.0
	var warn_ring: Node3D
	var _fx_t := 0.0

	func setup(pos: Vector3, phase := 0.0, hard_lvl := 0.5) -> void:
		position = pos
		clock = phase
		cycle = lerpf(5.2, 3.6, hard_lvl)
		var m := Make.new()
		m.color = Color("#505660")
		m.tube("metal", Vector3(0, 0, 0), Vector3(0, 0.10, 0), 0.42, 14)
		m.color = Color("#c84020")
		m.ring("metal", Vector3(0, 0.11, 0), 0.34, 0.04, 14)
		add_child(m.node())
		warn_ring = Marks.ground(self, "circle", Vector3(0, 0.04, 0), 0.0, radius, 90.0, Color("#ff6820"))
		if warn_ring:
			warn_ring.visible = false
		Yard.thing(self, "steam vent", {"hurts": true, "size": Vector3(0.9, 0.4, 0.9)})

	func _physics_process(d: float) -> void:
		clock = fmod(clock + d, cycle)
		hurt_cd = maxf(0.0, hurt_cd - d)
		var t_warn := cycle - warn_dur - hot_dur
		var t_hot := cycle - hot_dur
		if clock >= t_hot:
			if warn_ring:
				warn_ring.visible = true
				warn_ring.fill = 1.0
			_fx_t += d
			if _fx_t > 0.14:
				_fx_t = 0.0
				Look.burst("smoke", global_position + Vector3(0, 0.25, 0), {"color": Color("#ff9850"), "size": 0.75})
			if hurt_cd <= 0.0 and is_instance_valid(Yard.me):
				var flat := Vector2(Yard.me.global_position.x - global_position.x, Yard.me.global_position.z - global_position.z).length()
				if flat < radius and absf(Yard.me.global_position.y - global_position.y) < 1.8:
					if Yard.me.has_method("take_hit") and Yard.me.take_hit(lerpf(0.24, 0.34, Yard.hard), self, "scalded by steam vent", 4.6):
						Yard.did("burn")
						hurt_cd = 0.95
		elif clock >= t_warn:
			if warn_ring:
				warn_ring.visible = true
				warn_ring.fill = (clock - t_warn) / warn_dur
		else:
			if warn_ring:
				warn_ring.visible = false
