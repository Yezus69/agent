extends RefCounted
## Core physical & visual contraptions shared across Hundred Doors' 48 lock kinds and interactive room clutter.
## All gameplay state updates run deterministically in _physics_process(d); visual-only animations never use randf().

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Here := preload("res://play/hundred_doors/mechanisms.gd")

const DOOR_MODELS := [
	"ultimatehomeinterior/door_1", "ultimatehomeinterior/door_6",
	"ultimatetexturedbuildings/door2", "ultimatetexturedbuildings/door4",
	"ultimatetexturedbuildings/door_window", "medieval_village_megakit/door_1_flat",
]


static func _blind() -> bool:
	return DisplayServer.get_name() == "headless"


static func _make_label(parent: Node3D, text: String, at: Vector3, size := 0.22, col := Color(1.0, 0.96, 0.85), yaw := 0.0, billboard := false) -> Label3D:
	if Here._blind():
		return null
	var l := Label3D.new()
	l.text = text
	l.font_size = 72
	l.outline_size = 18
	l.pixel_size = size / 72.0
	l.modulate = col
	l.outline_modulate = Color(0.08, 0.06, 0.05)
	l.double_sided = false
	if billboard:
		l.billboard = BaseMaterial3D.BILLBOARD_FIXED_Y
	l.position = at
	l.rotation.y = yaw
	parent.add_child(l)
	return l


static func _sound(parent: Node, caption: String, col := Color(1.0, 0.9, 0.45), at := Vector3.INF) -> void:
	var g := parent.get_tree().get_first_node_in_group("hd_game") if parent and parent.is_inside_tree() else null
	if g and g.has_method("emit_sound"):
		g.emit_sound(caption, col, at)


# =================================================================================================
# HOUSE DOOR (swing, bookcase, painting portal, portcullis bars, boarded doorway)
# =================================================================================================
class HouseDoor extends Node3D:
	signal opened
	var style_kind := "swing"  # swing | bars | bookcase | painting | boarded
	var wide := 1.9
	var high := 2.55
	var locked := true
	var open_amt := 0.0
	var target_open := 0.0
	var close_timer := -1.0  # for timed gates
	var hint_locked := "Locked"
	var hint_unlocked := "Open door"
	var key_needed := ""
	var leaf_pivot: Node3D
	var leaf_body: AnimatableBody3D
	var lamp_mesh: MeshInstance3D
	var lock_decor: Node3D
	var boards: Array = []
	var hp := 2
	var _jiggle := 0.0
	var _near_t := 0.0

	func setup(at: Vector3, yaw: float, kind := "swing", opts := {}) -> HouseDoor:
		position = at
		rotation.y = yaw
		style_kind = kind
		wide = opts.get("wide", 1.9)
		high = opts.get("high", 2.55)
		locked = opts.get("locked", true)
		if not locked:
			open_amt = 1.0
			target_open = 1.0
		hint_locked = opts.get("hint_locked", "Locked")
		key_needed = opts.get("key_needed", "")
		add_to_group("use")
		add_to_group("usable")
		_build_visuals(opts)
		Yard.thing(self, opts.get("label", "door"), {"use": true, "size": Vector3(wide, high, 0.3)})
		if not locked:
			leaf_body.collision_layer = 0
			if style_kind in ["swing", "bookcase", "boarded"]:
				leaf_pivot.rotation.y = -deg_to_rad(102.0)
			elif style_kind == "bars":
				leaf_pivot.position.y = high - 0.15
		set_physics_process(false)
		return self

	func _build_visuals(opts: Dictionary) -> void:
		leaf_pivot = Node3D.new()
		add_child(leaf_pivot)
		leaf_body = AnimatableBody3D.new()
		leaf_body.sync_to_physics = false
		leaf_body.collision_layer = 1
		leaf_body.collision_mask = 0
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(wide - 0.06, high, 0.24)
		cs.shape = bx
		if style_kind in ["swing", "bookcase"]:
			leaf_pivot.position = Vector3(-wide * 0.5, 0, 0)
			cs.position = Vector3(wide * 0.5, high * 0.5, 0)
		else:
			cs.position = Vector3(0, high * 0.5, 0)
		leaf_body.add_child(cs)
		leaf_pivot.add_child(leaf_body)

		if style_kind == "painting":
			# Walkable painting portal: ornate gilded frame with glowing painted hallway!
			if not Here._blind():
				var m := Make.new()
				m.color = Color("c99a3a")
				m.box("gold", Vector3(-wide * 0.52, high * 0.5, 0), Vector3(0.16, high + 0.16, 0.16), 0.03)
				m.box("gold", Vector3(wide * 0.52, high * 0.5, 0), Vector3(0.16, high + 0.16, 0.16), 0.03)
				m.box("gold", Vector3(0, high + 0.06, 0), Vector3(wide + 0.24, 0.18, 0.18), 0.03)
				m.box("gold", Vector3(0, 0.08, 0), Vector3(wide + 0.24, 0.16, 0.16), 0.03)
				add_child(m.node())
				# Shimmering painted doorway canvas (no solid collider once unlocked/walkable!)
				var cv := MeshInstance3D.new()
				var qm := QuadMesh.new()
				qm.size = Vector2(wide - 0.08, high - 0.14)
				cv.mesh = qm
				cv.position = Vector3(0, high * 0.5, 0.01)
				var mat := StandardMaterial3D.new()
				mat.albedo_color = Color(0.55, 0.82, 0.98, 0.86)
				mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
				mat.emission_enabled = true
				mat.emission = Color(0.35, 0.65, 0.92)
				mat.emission_energy_multiplier = 0.65
				mat.cull_mode = BaseMaterial3D.CULL_DISABLED
				cv.material_override = mat
				leaf_body.add_child(cv)
				Here._make_label(leaf_body, "ARCHWAY", Vector3(0, high * 0.58, 0.06), 0.22, Color(1.0, 0.96, 0.78))
				Here._make_label(leaf_body, "ARCHWAY", Vector3(0, high * 0.58, -0.06), 0.22, Color(1.0, 0.96, 0.78), PI)
			# Painting is walkable immediately once discovered!
			leaf_body.collision_layer = 0
			locked = false
			open_amt = 1.0
			target_open = 1.0
			return

		if style_kind == "bookcase":
			var bk := Lib.make("fantasy_props_megakit/bookcase_2", high)
			bk.position = Vector3(wide * 0.5, 0, 0)
			var sz := Lib.size(bk)
			if sz.x > 0.1:
				bk.scale.x *= (wide / sz.x)
			leaf_body.add_child(bk)
			return

		if style_kind == "bars":
			if not Here._blind():
				var m := Make.new()
				m.color = Color("3c424c")
				var n := 7
				for i in n:
					var bar_x := -wide * 0.44 + wide * 0.88 * float(i) / float(n - 1)
					m.tube("metal", Vector3(bar_x, 0.04, 0), Vector3(bar_x, high - 0.04, 0), 0.036, 8)
				for y in [0.25, high * 0.5, high - 0.2]:
					m.box("metal", Vector3(0, y, 0), Vector3(wide - 0.08, 0.09, 0.07), 0.015)
				leaf_body.add_child(m.node())
		else:
			# Real crafted Lib door model resized cleanly to doorway!
			var idx: int = opts.get("model_idx", 0)
			var mid: String = DOOR_MODELS[idx % DOOR_MODELS.size()]
			var dn := Lib.make(mid, high)
			var sz := Lib.size(dn)
			if sz.x > 0.1:
				dn.scale.x *= ((wide - 0.06) / sz.x)
			dn.position = Vector3(wide * 0.5 if style_kind == "swing" else 0.0, 0.0, 0.0)
			leaf_body.add_child(dn)

		# Door status indicator lamp above lintel (red = locked, emerald = unlocked!)
		if not Here._blind():
			var lm := Make.new()
			lm.color = Color("ff3d32") if locked else Color("4cff6e")
			lm.ball("glow", Vector3.ZERO, 0.09, 1.0, 10)
			lamp_mesh = lm.node()
			lamp_mesh.position = Vector3(0, high + 0.18, 0.24)
			add_child(lamp_mesh)
			# Second lamp on reverse side
			var lm2 := lamp_mesh.duplicate()
			lm2.position.z = -0.24
			add_child(lm2)
			lamp_mesh.set_meta("twin", lm2)

		if style_kind == "boarded":
			lock_decor = Node3D.new()
			add_child(lock_decor)
			if not Here._blind():
				for bi in 3:
					var bm := Make.new()
					bm.color = Color("9c6a3c").darkened(0.08 * bi)
					bm.box("wood", Vector3.ZERO, Vector3(wide + 0.2, 0.18, 0.07), 0.015)
					var bn := bm.node()
					bn.position = Vector3(0, 0.65 + 0.65 * bi, 0.16)
					bn.rotation.z = [-0.14, 0.11, -0.08][bi]
					lock_decor.add_child(bn)
					boards.append(bn)

	func _set_lamp(is_open: bool) -> void:
		if Here._blind() or lamp_mesh == null:
			return
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color("4cff6e") if is_open else Color("ff3d32")
		mat.emission_enabled = true
		mat.emission = mat.albedo_color
		mat.emission_energy_multiplier = 2.4
		lamp_mesh.material_override = mat
		var twin: MeshInstance3D = lamp_mesh.get_meta("twin", null)
		if twin:
			twin.material_override = mat

	func can_pass() -> bool:
		return not locked or open_amt > 0.65

	func unlock(caption := "*CLICK!* Door unbolted!") -> void:
		if not locked and target_open > 0.5:
			return
		locked = false
		target_open = 1.0
		close_timer = -1.0
		set_physics_process(true)
		_set_lamp(true)
		if lock_decor:
			lock_decor.visible = false
		Here._sound(self, caption, Color(0.45, 1.0, 0.58), global_position + Vector3(0, 1.6, 0))
		Marks.burst(get_parent(), global_position + Vector3(0, 1.4, 0), "stars", 1.1, Color(1.0, 0.92, 0.45))
		Yard.did("unlock")
		opened.emit()

	func open_timed(seconds: float) -> void:
		locked = false
		target_open = 1.0
		close_timer = seconds
		set_physics_process(true)
		_set_lamp(true)
		Here._sound(self, "*CLANK!* Gate open for %.0fs!" % seconds, Color(1.0, 0.85, 0.35), global_position + Vector3(0, 1.6, 0))
		Yard.did("timed switch")

	func set_fraction(frac: float) -> void:
		target_open = clampf(frac, 0.0, 1.0)
		set_physics_process(true)
		if frac >= 0.98 and locked:
			unlock("*CLUNK!* Gate latched open!")

	func take_hit(_share := 0.0, _from = null, _why := "", _push := 0.0) -> bool:
		if style_kind == "boarded" and locked:
			hp -= 1
			Marks.burst(get_parent(), global_position + Vector3(0, 1.2, 0), "dust", 1.3, Color(0.75, 0.52, 0.3))
			Here._sound(self, "*CRACK!*", Color(1.0, 0.78, 0.42), global_position + Vector3(0, 1.3, 0))
			if hp <= 0:
				Yard.did("break")
				unlock("*CRASH!* Boards smashed!")
			return true
		return false

	func hint() -> String:
		if style_kind == "painting":
			return "Step through painting"
		if style_kind == "boarded" and locked:
			return "Break boards [B] or pry [X]"
		if locked:
			if key_needed != "" and _hero_has_key():
				return "Unlock with " + key_needed
			return hint_locked
		return "Open" if target_open < 0.5 else "Door open"

	func _hero_has_key() -> bool:
		if not is_instance_valid(Yard.me):
			return false
		var h = Yard.me.get("hands")
		var held = h.holds if h and "holds" in h else null
		if is_instance_valid(held) and held.has_meta("item_id") and held.get_meta("item_id") == key_needed:
			return true
		return Items_bag_has(key_needed)

	static func Items_bag_has(k: String) -> bool:
		var kit_items = load("res://kit/items.gd")
		return kit_items.has(k)

	func take(by: Node, item: Node3D) -> bool:
		if not locked or key_needed == "" or not is_instance_valid(item):
			return false
		if item.has_meta("item_id") and item.get_meta("item_id") == key_needed:
			if by and "hands" in by and by.hands and by.hands.holds == item:
				by.hands.holds = null
			Yard.forget(item)
			item.queue_free()
			unlock("*CLICK!* Unlocked the door!")
			return true
		return false

	func use(by: Node = null) -> bool:
		if style_kind == "boarded" and locked:
			take_hit(0.5, by)
			return true
		if locked:
			if key_needed != "" and _hero_has_key():
				# Consume held key if carried
				var h = by.get("hands") if by else null
				var held = h.holds if h and "holds" in h else null
				if is_instance_valid(held) and held.has_meta("item_id") and held.get_meta("item_id") == key_needed:
					h.holds = null
					Yard.forget(held)
					held.queue_free()
				unlock("*CLICK!* Unlocked the door!")
				return true
			_jiggle = 0.25
			set_physics_process(true)
			Here._sound(self, "*RATTLE* " + hint_locked, Color(1.0, 0.55, 0.42), global_position + Vector3(0, 1.3, 0))
			return false
		target_open = 1.0
		set_physics_process(true)
		Yard.did("open")
		return true

	func _physics_process(d: float) -> void:
		if close_timer > 0.0:
			close_timer -= d
			if close_timer <= 0.0:
				locked = true
				target_open = 0.0
				_set_lamp(false)
				Here._sound(self, "*SLAM!* Gate shut!", Color(1.0, 0.45, 0.35), global_position + Vector3(0, 1.5, 0))
		if _jiggle > 0.0:
			_jiggle = maxf(0.0, _jiggle - d)
		var speed := 1.45 if style_kind != "bookcase" else 1.05
		open_amt = move_toward(open_amt, target_open, d * speed)
		var e := open_amt * open_amt * (3.0 - 2.0 * open_amt)
		if style_kind in ["swing", "bookcase"]:
			var jig := sin(_jiggle * 45.0) * 0.04 if _jiggle > 0.0 else 0.0
			leaf_pivot.rotation.y = -e * deg_to_rad(102.0) + jig
		elif style_kind == "bars":
			leaf_pivot.position.y = e * (high - 0.15)
		elif style_kind == "boarded":
			leaf_pivot.rotation.y = -e * deg_to_rad(100.0)
		leaf_body.collision_layer = 0 if open_amt > 0.65 else 1
		if close_timer <= 0.0 and _jiggle <= 0.0 and is_equal_approx(open_amt, target_open):
			set_physics_process(false)


# =================================================================================================
# CARRY PROP (loose RigidBody3D for both puzzle items and interactive useless clutter!)
# =================================================================================================
class CarryProp extends RigidBody3D:
	signal broken(prop)
	var item_id := ""
	var label_name := "object"
	var home_pos := Vector3.ZERO
	var breakable := false
	var heavy_item := false
	var is_clutter := false
	var weight_val := 1.0
	var is_lit := false
	var visual: Node3D
	var flame_node: Node3D
	var _glint_t := 0.0
	var _held := false
	var touched := false

	func setup(at: Vector3, id: String, label: String, model_path: String, tall := 0.38, opts := {}) -> CarryProp:
		position = at
		home_pos = at
		item_id = id
		label_name = label
		breakable = opts.get("breakable", false)
		heavy_item = opts.get("heavy", false)
		is_clutter = opts.get("clutter", false)
		weight_val = opts.get("weight", 2.0 if heavy_item else 1.0)
		is_lit = opts.get("lit", false)
		mass = opts.get("mass", 8.0 if heavy_item else 1.8)
		collision_layer = 8
		collision_mask = 1 | 2 | 4 | 8
		can_sleep = true
		sleeping = opts.get("sleep", true)
		if heavy_item:
			set_meta("heavy", true)
		set_meta("item_id", item_id)
		set_meta("label", label_name)
		add_to_group("carry")
		if opts.get("weight_group", false):
			add_to_group("weight")
			set_meta("kilos", 120.0)

		if model_path != "":
			visual = Lib.make(model_path, tall)
			add_child(visual)
		else:
			visual = _fallback_mesh(opts.get("color", Color("d8a832")), tall)
			add_child(visual)
		if opts.has("tint") and not Here._blind():
			var tm := StandardMaterial3D.new()
			tm.albedo_color = opts.tint
			tm.roughness = 0.35
			tm.metallic = opts.get("metallic", 0.2)
			for mi in visual.find_children("*", "MeshInstance3D", true, false):
				mi.material_override = tm

		var sz := Lib.size(visual) if model_path != "" else Vector3(tall, tall, tall)
		sz = sz.clamp(Vector3(0.18, 0.16, 0.18), Vector3(0.95, 0.95, 0.95))
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = sz
		cs.shape = bx
		cs.position.y = sz.y * 0.5
		add_child(cs)

		if is_lit and not Here._blind():
			flame_node = Marks.flame(self, 0.45)
			if flame_node:
				flame_node.position.y = sz.y + 0.04

		if not is_clutter:
			Yard.thing(self, label_name, {"good": true, "use": true, "size": sz})
		if is_clutter or Here._blind():
			set_physics_process(false)
		return self

	func _fallback_mesh(col: Color, tall: float) -> Node3D:
		var m := Make.new()
		m.color = col
		m.box("metal", Vector3(0, tall * 0.5, 0), Vector3(tall * 0.85, tall, tall * 0.85), 0.04)
		return m.node()

	func hint() -> String:
		return "Pick up " + label_name

	func picked(_by) -> void:
		_held = true
		touched = true
		sleeping = false
		set_physics_process(true)
		Yard.did("take")

	func dropped(_by) -> void:
		_held = false
		sleeping = false
		set_physics_process(true)
		_check_nearby_targets()

	func thrown(_by, _v: Vector3) -> void:
		_held = false
		sleeping = false
		set_physics_process(true)

	func take_hit(_share := 0.0, _from = null, _why := "", _push := 0.0) -> bool:
		if breakable:
			shatter()
			return true
		sleeping = false
		set_physics_process(true)
		apply_central_impulse(Vector3(0, 3.0, 0))
		return true

	func shatter() -> void:
		if not breakable:
			return
		breakable = false
		Marks.burst(get_parent(), global_position + Vector3(0, 0.3, 0), "dust", 1.2, Color(0.85, 0.65, 0.5))
		Here._sound(self, "*SMASH!* " + label_name + " broke!", Color(1.0, 0.8, 0.45), global_position + Vector3(0, 0.4, 0))
		Yard.did("break")
		broken.emit(self)
		Yard.forget(self)
		queue_free()

	func _check_nearby_targets() -> void:
		for t in get_tree().get_nodes_in_group("hd_drop_target"):
			if is_instance_valid(t) and t.has_method("on_item_dropped"):
				if t.global_position.distance_to(global_position) < 2.2:
					t.on_item_dropped(self)

	func _physics_process(d: float) -> void:
		if _held:
			return
		if global_position.y < home_pos.y - 12.0:
			global_position = home_pos + Vector3(0, 0.3, 0)
			linear_velocity = Vector3.ZERO
			angular_velocity = Vector3.ZERO
		if Here._blind():
			if sleeping or freeze:
				set_physics_process(false)
			return
		if not is_clutter and is_instance_valid(Yard.me):
			if absf(Yard.me.global_position.y - global_position.y) > 4.0:
				return
			var dist := global_position.distance_to(Yard.me.global_position)
			if dist < 2.6:
				_glint_t += d * 5.0
				if visual:
					visual.position.y = absf(sin(_glint_t)) * 0.035
			elif visual and visual.position.y > 0.001:
				visual.position.y = 0.0


# =================================================================================================
# USELESS INTERACTIVE CLUTTER (chairs to sit on, lamps/radios to switch, empty cupboards to open)
# =================================================================================================
static func make_clutter_prop(parent: Node3D, at: Vector3, model_id: String, label: String, yaw: float) -> CarryProp:
	var p := CarryProp.new()
	p.rotation.y = yaw
	parent.add_child(p)
	p.setup(at, "clutter_" + label, label, model_id, 0.36, {"clutter": true, "sleep": true, "mass": 1.2})
	return p


class SittableChair extends Node3D:
	var seat_h := 0.48
	var yaw_face := 0.0

	func setup(at: Vector3, yaw: float, model_id: String) -> SittableChair:
		position = at
		rotation.y = yaw
		yaw_face = yaw
		var n := Lib.make(model_id, 0.92)
		var b := Lib.solid(n, "box")
		add_child(b)
		add_to_group("use")
		add_to_group("usable")
		return self

	func hint() -> String:
		return "Sit down"

	func use(by: Node = null) -> bool:
		var g := get_tree().get_first_node_in_group("hd_game")
		if g and g.has_method("sit_hero"):
			g.sit_hero(global_position + Vector3(0, seat_h, 0), yaw_face, by)
		return true


static func make_sittable_chair(parent: Node3D, at: Vector3, yaw: float, model_id: String) -> SittableChair:
	var c := SittableChair.new()
	parent.add_child(c)
	return c.setup(at, yaw, model_id)


class ToggleLamp extends Node3D:
	var on := true
	var light: OmniLight3D
	var bulb: MeshInstance3D
	var col := Color(1.0, 0.88, 0.6)

	func setup(at: Vector3, c: Color) -> ToggleLamp:
		position = at
		col = c
		add_to_group("use")
		add_to_group("usable")
		if not Here._blind():
			var m := Make.new()
			m.color = Color("5c422c")
			m.turned("metal", Vector3.ZERO, [[0.14, 0], [0.14, 0.04], [0.04, 0.06], [0.035, 0.32], [0.16, 0.34], [0.1, 0.5], [0, 0.5]], 10)
			add_child(m.node())
			var bm := Make.new()
			bm.color = col
			bm.ball("glow", Vector3(0, 0.36, 0), 0.08, 1.0, 8)
			bulb = bm.node()
			add_child(bulb)
			light = OmniLight3D.new()
			light.position = Vector3(0, 0.42, 0)
			light.light_color = col
			light.light_energy = 1.1
			light.omni_range = 5.5
			add_child(light)
		return self

	func hint() -> String:
		return "Switch lamp off" if on else "Switch lamp on"

	func use(_by: Node = null) -> bool:
		on = not on
		if light:
			light.visible = on
		if bulb:
			bulb.visible = on
		Here._sound(self, "*CLICK* Lamp " + ("on" if on else "off"), Color(0.95, 0.9, 0.65), global_position + Vector3(0, 0.5, 0))
		return true


static func make_toggle_lamp(parent: Node3D, at: Vector3, color: Color) -> ToggleLamp:
	var l := ToggleLamp.new()
	parent.add_child(l)
	return l.setup(at, color)


class MusicRadio extends Node3D:
	var playing := false
	var t := 0.0

	func setup(at: Vector3, yaw: float) -> MusicRadio:
		position = at
		rotation.y = yaw
		add_to_group("use")
		add_to_group("usable")
		add_child(Lib.make("survival/radio", 0.32))
		set_physics_process(false)
		return self

	func hint() -> String:
		return "Turn radio off" if playing else "Switch on radio"

	func use(_by: Node = null) -> bool:
		playing = not playing
		set_physics_process(playing and not Here._blind())
		Here._sound(self, "♪ Radio playing..." if playing else "*CLICK* Radio off", Color(0.65, 0.9, 1.0), global_position + Vector3(0, 0.4, 0))
		return true

	func _physics_process(d: float) -> void:
		if playing and not Here._blind():
			t += d
			if t > 1.8:
				t = 0.0
				Marks.say(self, "♪", 0.6, Color(0.65, 0.92, 1.0), 0.7)


static func make_radio(parent: Node3D, at: Vector3, yaw: float) -> MusicRadio:
	var r := MusicRadio.new()
	parent.add_child(r)
	return r.setup(at, yaw)


class SwingCupboard extends Node3D:
	signal opened_door(cupboard)
	var is_open := false
	var open_amt := 0.0
	var door_piv: Node3D
	var contents_label := ""
	var item_inside: Node3D

	func setup(at: Vector3, yaw: float, label := "cupboard", col := Color("7d5434")) -> SwingCupboard:
		position = at
		rotation.y = yaw
		contents_label = label
		add_to_group("use")
		add_to_group("usable")
		# Cabinet carcass (open front)
		var m := Make.new()
		m.color = col
		m.box("wood", Vector3(0, 0.05, 0), Vector3(0.95, 0.1, 0.6), 0.015)
		m.box("wood", Vector3(0, 1.35, 0), Vector3(0.95, 0.1, 0.6), 0.015)
		m.box("wood", Vector3(0, 0.7, 0), Vector3(0.88, 0.06, 0.54), 0.01)
		m.box("wood", Vector3(-0.44, 0.7, 0), Vector3(0.08, 1.3, 0.6), 0.015)
		m.box("wood", Vector3(0.44, 0.7, 0), Vector3(0.08, 1.3, 0.6), 0.015)
		m.box("wood", Vector3(0, 0.7, 0.27), Vector3(0.92, 1.3, 0.06), 0.015)
		add_child(m.node())
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(0.95, 1.4, 0.58)
		cs.shape = bx
		cs.position = Vector3(0, 0.7, 0.02)
		sb.add_child(cs)
		add_child(sb)
		# Swinging door leaf at front (-z)
		door_piv = Node3D.new()
		door_piv.position = Vector3(-0.42, 0.08, -0.28)
		add_child(door_piv)
		var dm := Make.new()
		dm.color = col.lightened(0.08)
		dm.box("wood", Vector3(0.42, 0.62, 0), Vector3(0.84, 1.22, 0.05), 0.012)
		dm.color = Make.COLORS.gold
		dm.ball("gold", Vector3(0.74, 0.62, -0.04), 0.038, 1.0, 8)
		door_piv.add_child(dm.node())
		set_physics_process(false)
		return self

	func hint() -> String:
		return "Close " + contents_label if is_open else "Open " + contents_label

	func use(_by: Node = null) -> bool:
		is_open = not is_open
		set_physics_process(true)
		if is_open:
			Yard.did("open")
			Here._sound(self, "*CREAK* Opened " + contents_label, Color(0.9, 0.85, 0.65), global_position + Vector3(0, 1.0, 0))
			opened_door.emit(self)
		return true

	func _physics_process(d: float) -> void:
		var tgt := 1.0 if is_open else 0.0
		open_amt = move_toward(open_amt, tgt, d * 3.0)
		door_piv.rotation.y = open_amt * deg_to_rad(108.0)
		if is_equal_approx(open_amt, tgt):
			set_physics_process(false)


static func make_useless_cupboard(parent: Node3D, at: Vector3, yaw: float, r: RandomNumberGenerator) -> SwingCupboard:
	var cb := SwingCupboard.new()
	parent.add_child(cb)
	var col_pick := r.randf() < 0.5
	var junk_idx := r.randi() % 3
	cb.setup(at, yaw, "cupboard", Color("7c573a") if col_pick else Color("5c6e68"))
	if not Here._blind():
		var junk := Lib.make(["fantasy_props_megakit/mug", "furniture_bits/book_single", "dungeon_remastered/bottle_a_green"][junk_idx], 0.28)
		junk.position = Vector3(0, 0.74, 0)
		cb.add_child(junk)
	return cb


# =================================================================================================
# SLIDING DRAWER BUREAU (key_drawer)
# =================================================================================================
class SlideDrawer extends Node3D:
	signal pulled_open(drawer)
	var is_open := false
	var slide_amt := 0.0
	var box_node: Node3D
	var idx := 0
	var has_key := false
	var spawned_item: Node3D

	func setup(at: Vector3, yaw: float, drawer_i: int, col: Color) -> SlideDrawer:
		position = at
		rotation.y = yaw
		idx = drawer_i
		add_to_group("use")
		add_to_group("usable")
		box_node = Node3D.new()
		add_child(box_node)
		var m := Make.new()
		m.color = col
		m.box("wood", Vector3(0, 0.14, 0), Vector3(0.84, 0.24, 0.48), 0.012)
		m.color = Make.COLORS.gold
		m.box("gold", Vector3(0, 0.14, -0.25), Vector3(0.18, 0.04, 0.04), 0.008)
		box_node.add_child(m.node())
		set_physics_process(false)
		return self

	func hint() -> String:
		return "Close drawer %d" % (idx + 1) if is_open else "Open drawer %d" % (idx + 1)

	func use(_by: Node = null) -> bool:
		is_open = not is_open
		set_physics_process(true)
		if is_open:
			Yard.did("open drawer")
			Here._sound(self, "*SLIDE* Drawer %d opened" % (idx + 1), Color(0.95, 0.88, 0.6), global_position + Vector3(0, 0.3, 0))
			pulled_open.emit(self)
		return true

	func _physics_process(d: float) -> void:
		var tgt := 1.0 if is_open else 0.0
		slide_amt = move_toward(slide_amt, tgt, d * 3.5)
		box_node.position.z = -slide_amt * 0.42
		if is_equal_approx(slide_amt, tgt):
			set_physics_process(false)


# =================================================================================================
# PHYSICAL BRASS TUMBLER DIALS (code_picture, code_clock, code_statues, ringing_phone)
# =================================================================================================
class DialWheel extends Node3D:
	signal turned(dial)
	var values: Array = ["1", "2", "3", "4", "5", "6"]
	var cur := 0
	var target := 0
	var label_3d: Label3D
	var drum: Node3D
	var title := "Dial"

	func setup(at: Vector3, yaw: float, vals: Array, tgt: int, name_str := "Dial") -> DialWheel:
		position = at
		rotation.y = yaw
		values = vals
		target = tgt
		title = name_str
		cur = (tgt + 2) % vals.size()
		add_to_group("use")
		add_to_group("usable")
		var m := Make.new()
		m.color = Color("4a3222")
		m.box("wood", Vector3(0, 0.58, 0.08), Vector3(0.46, 1.16, 0.26), 0.025)
		m.color = Color("c99a3a")
		m.box("gold", Vector3(0, 0.94, -0.045), Vector3(0.36, 0.36, 0.04), 0.012)
		m.color = Color("181a20")
		m.box("paint", Vector3(0, 0.94, -0.068), Vector3(0.28, 0.28, 0.02), 0.005)
		add_child(m.node())
		drum = Node3D.new()
		drum.position = Vector3(0, 0.64, -0.08)
		add_child(drum)
		var dm := Make.new()
		dm.color = Color("d8a93e")
		dm.turned("gold", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 0, -0.03)), [[0.09, 0], [0.09, 0.06]], 10)
		drum.add_child(dm.node())
		label_3d = Here._make_label(self, str(values[cur]), Vector3(0, 0.94, -0.10), 0.22, Color(1.0, 0.95, 0.62), PI)
		Here._make_label(self, title, Vector3(0, 1.24, -0.06), 0.13, Color(0.95, 0.88, 0.68), PI)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(0.42, 1.1, 0.26)
		cs.shape = bx
		cs.position = Vector3(0, 0.55, 0.08)
		sb.add_child(cs)
		add_child(sb)
		return self

	func steps_left() -> int:
		return posmod(target - cur, values.size())

	func is_right() -> bool:
		return cur == target

	func hint() -> String:
		return "Turn %s (%s)" % [title, str(values[cur])]

	func use(_by: Node = null) -> bool:
		cur = (cur + 1) % values.size()
		drum.rotation.x += TAU / float(values.size())
		if label_3d:
			label_3d.text = str(values[cur])
			label_3d.modulate = Color(0.55, 1.0, 0.65) if cur == target else Color(1.0, 0.96, 0.72)
		Yard.did("turn knob")
		Here._sound(self, "*TICK* %s -> %s" % [title, str(values[cur])], Color(0.95, 0.88, 0.55), global_position + Vector3(0, 1.0, 0))
		turned.emit(self)
		return true


# =================================================================================================
# HOLD-TO-TURN WHEEL / PIPE VALVE (turn_wheel, valve_water)
# =================================================================================================
class HoldWheel extends Node3D:
	signal progressed(frac: float)
	signal completed
	var progress := 0.0
	var need_secs := 1.8
	var done := false
	var wheel_piv: Node3D
	var prompt_name := "Turn wheel"
	var _tap_boost := 0.0

	func setup(at: Vector3, yaw: float, label := "Turn wheel", secs := 1.8, is_valve := false) -> HoldWheel:
		position = at
		rotation.y = yaw
		prompt_name = label
		need_secs = secs
		add_to_group("use")
		add_to_group("usable")
		var m := Make.new()
		m.color = Color("4c525c")
		m.box("metal", Vector3(0, 0.52, 0.06), Vector3(0.42, 1.04, 0.32), 0.03)
		add_child(m.node())
		wheel_piv = Node3D.new()
		wheel_piv.position = Vector3(0, 0.88, -0.14)
		add_child(wheel_piv)
		var w := Lib.make("valve/valve_9fe11064" if is_valve else "valve/bronze_valve_4f0c61a3", 0.56)
		w.rotation.x = PI * 0.5
		wheel_piv.add_child(w)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(0.46, 1.1, 0.36)
		cs.shape = bx
		cs.position = Vector3(0, 0.55, 0.06)
		sb.add_child(cs)
		add_child(sb)
		Yard.thing(self, label, {"use": true, "size": Vector3(0.6, 1.1, 0.5)})
		return self

	func hint() -> String:
		return "Turned!" if done else ("Hold [X] " + prompt_name + " (%d%%)" % roundi(progress * 100.0))

	func use(_by: Node = null) -> bool:
		if done:
			return false
		_tap_boost = 0.28  # supports both hold-X and tap-X cleanly!
		Yard.did("turn knob")
		return true

	func _physics_process(d: float) -> void:
		if done:
			set_physics_process(false)
			return
		var turning := false
		if is_instance_valid(Yard.me) and absf(Yard.me.global_position.y - global_position.y) < 3.5 and global_position.distance_to(Yard.me.global_position) < 2.1:
			if Input.is_action_pressed("x") or _tap_boost > 0.0:
				turning = true
		_tap_boost = maxf(0.0, _tap_boost - d)
		if turning:
			progress = minf(1.0, progress + d / need_secs)
			wheel_piv.rotation.z -= d * 4.2
			progressed.emit(progress)
			var g := get_tree().get_first_node_in_group("hd_game")
			if g and g.has_method("show_work"):
				g.show_work(progress, prompt_name)
			if progress >= 1.0:
				done = true
				Yard.did("turn knob")
				Here._sound(self, "*CLUNK!* " + prompt_name + " complete!", Color(0.5, 1.0, 0.6), global_position + Vector3(0, 1.0, 0))
				completed.emit()


# =================================================================================================
# PULLABLE / PUSHABLE CRATE (crate_corner, plate_crate, stack_climb, plate_pair)
# =================================================================================================
class PullCrate extends RigidBody3D:
	var crate_size := 0.95
	var home_pos := Vector3.ZERO
	var grabbed_by: Node3D = null
	var settled := false
	var target_plate: Node3D = null
	var visual: Node3D

	func setup(at: Vector3, sz := 0.95, col := Color("a8713d"), look := "wood") -> PullCrate:
		position = at
		home_pos = at
		crate_size = sz
		mass = 28.0
		linear_damp = 5.5
		angular_damp = 10.0
		axis_lock_angular_x = true
		axis_lock_angular_z = true
		axis_lock_angular_y = true
		collision_layer = 1 | 8
		collision_mask = 1 | 2 | 4 | 8
		add_to_group("use")
		add_to_group("usable")
		add_to_group("weight")
		set_meta("kilos", 120.0)
		var m := Make.new()
		m.color = col
		if look == "metal":
			m.box("metal", Vector3(0, sz * 0.5, 0), Vector3(sz, sz, sz) * 0.96, 0.03)
		else:
			m.box("wood", Vector3(0, sz * 0.5, 0), Vector3(sz, sz, sz) * 0.96, 0.025)
			m.color = col.darkened(0.28)
			for y in [0.08, 0.92]:
				m.box("wood", Vector3(0, sz * y, 0), Vector3(sz, sz * 0.14, sz), 0.015)
		visual = m.node()
		add_child(visual)
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(sz, sz, sz) * 0.96
		cs.shape = bx
		cs.position.y = sz * 0.5
		add_child(cs)
		Yard.thing(self, "crate", {"use": true, "size": Vector3(sz, sz, sz)})
		return self

	func hint() -> String:
		return "Release crate" if grabbed_by != null else "Grab / pull crate"

	func use(by: Node = null) -> bool:
		if settled:
			return false
		if grabbed_by != null:
			grabbed_by = null
			return true
		grabbed_by = by
		sleeping = false
		Yard.did("push")
		Here._sound(self, "*SCRAPE* Grabbed crate", Color(0.95, 0.85, 0.55), global_position + Vector3(0, 0.6, 0))
		return true

	func pushed(_by: Node, way: Vector3, speed: float) -> void:
		if settled:
			return
		sleeping = false
		var flat := Vector3(way.x, 0, way.z).normalized()
		linear_velocity.x = flat.x * minf(speed * 0.85, 2.8)
		linear_velocity.z = flat.z * minf(speed * 0.85, 2.8)
		Yard.did("push")

	func _physics_process(d: float) -> void:
		if settled:
			linear_velocity = Vector3.ZERO
			set_physics_process(false)
			return
		if grabbed_by == null and is_instance_valid(Yard.me) and absf(Yard.me.global_position.y - global_position.y) > 4.2:
			return
		if global_position.y < home_pos.y - 10.0:
			global_position = home_pos + Vector3(0, 0.2, 0)
			linear_velocity = Vector3.ZERO
		if is_instance_valid(grabbed_by):
			var dist := global_position.distance_to(grabbed_by.global_position)
			if dist > 2.9:
				grabbed_by = null
			else:
				# Follow player smoothly as they pull or push around corners!
				var to_g := grabbed_by.global_position - global_position
				var flat_g := Vector3(to_g.x, 0, to_g.z)
				var d_len := flat_g.length()
				if d_len > 0.1:
					var desired := grabbed_by.global_position - (flat_g / d_len) * (crate_size * 0.5 + 0.52)
					var delta := Vector3(desired.x - global_position.x, 0, desired.z - global_position.z)
					linear_velocity.x = clampf(delta.x * 8.5, -4.2, 4.2)
					linear_velocity.z = clampf(delta.z * 8.5, -4.2, 4.2)
				var _u := d
		if is_instance_valid(target_plate):
			var off := target_plate.global_position - global_position
			if Vector2(off.x, off.z).length() < 0.85 and absf(off.y) < 0.65:
				settled = true
				grabbed_by = null
				freeze = true
				global_position = Vector3(target_plate.global_position.x, target_plate.global_position.y + 0.04, target_plate.global_position.z)
				Marks.burst(get_parent(), global_position + Vector3(0, 0.6, 0), "stars", 1.0, Color(0.5, 1.0, 0.6))
				Yard.did("weigh down")
				if target_plate.has_method("trigger_weighted"):
					target_plate.trigger_weighted()


# =================================================================================================
# WEIGHTED FLOOR PLATE (plate_crate, crate_corner, plate_pair, lever_weight)
# =================================================================================================
class WeightPlate extends Node3D:
	signal state_changed(on: bool)
	var is_down := false
	var latched := false
	var stays := false
	var pad_mesh: MeshInstance3D
	var plate_w := 1.45
	var accept_item_id := ""  # if non-empty, accepts CarryProp of that id via use/drop
	var accept_player := false

	func setup(at: Vector3, opts := {}) -> WeightPlate:
		position = at
		plate_w = opts.get("wide", 1.45)
		stays = opts.get("stays", true)
		accept_item_id = opts.get("item_id", "")
		accept_player = opts.get("player", false)
		add_to_group("hd_drop_target")
		if accept_item_id != "":
			add_to_group("use")
			add_to_group("usable")
		var m := Make.new()
		m.color = Color("444a54")
		m.box("metal", Vector3(0, 0.025, 0), Vector3(plate_w + 0.18, 0.05, plate_w + 0.18), 0.015)
		add_child(m.node())
		var pm := Make.new()
		pm.color = Color("d89b2b")
		pm.box("metal", Vector3(0, 0.06, 0), Vector3(plate_w, 0.08, plate_w), 0.015)
		pad_mesh = pm.node()
		add_child(pad_mesh)
		return self

	func hint() -> String:
		return "Place weight on lever plate" if not is_down else "Held down"

	func use(by: Node = null) -> bool:
		if accept_item_id == "" or latched:
			return false
		var h = by.get("hands") if by else null
		var held = h.holds if h and "holds" in h else null
		if is_instance_valid(held) and held.has_meta("item_id") and held.get_meta("item_id") == accept_item_id:
			return take(by, held)
		return false

	func take(by: Node, item: Node3D) -> bool:
		if accept_item_id == "" or latched:
			return false
		if not item.has_meta("item_id") or item.get_meta("item_id") != accept_item_id:
			return false
		if by and "hands" in by and by.hands and by.hands.holds == item:
			by.hands.holds = null
		if item is RigidBody3D:
			item.freeze = true
		item.remove_from_group("carry")
		item.global_position = global_position + Vector3(0, 0.1, 0)
		Yard.did("put down")
		Yard.did("weigh down")
		trigger_weighted()
		return true

	func on_item_dropped(item: Node3D) -> void:
		if accept_item_id != "" and item.has_meta("item_id") and item.get_meta("item_id") == accept_item_id:
			take(null, item)

	func trigger_weighted() -> void:
		if latched:
			return
		latched = true
		_set_down(true)
		Here._sound(self, "*CLUNK!* Plate weighted!", Color(0.5, 1.0, 0.6), global_position + Vector3(0, 0.5, 0))

	func _set_down(on: bool) -> void:
		if is_down == on:
			return
		is_down = on
		if pad_mesh:
			pad_mesh.position.y = -0.04 if on else 0.0
			if not Here._blind():
				var mat := StandardMaterial3D.new()
				mat.albedo_color = Color("46e068") if on else Color("d89b2b")
				mat.emission_enabled = on
				mat.emission = Color("46e068")
				mat.emission_energy_multiplier = 1.2
				pad_mesh.material_override = mat
		state_changed.emit(on)

	var _wp_tick := 0

	func _physics_process(_d: float) -> void:
		if latched:
			set_physics_process(false)
			return
		_wp_tick += 1
		if _wp_tick % 2 != 0:
			return
		if is_instance_valid(Yard.me) and absf(Yard.me.global_position.y - global_position.y) > 4.2:
			return
		var on := false
		if accept_player and is_instance_valid(Yard.me):
			var off := Yard.me.global_position - global_position
			if Vector2(off.x, off.z).length() < plate_w * 0.55 and absf(off.y) < 0.7:
				on = true
		if not on:
			for w in get_tree().get_nodes_in_group("weight"):
				if is_instance_valid(w) and w is Node3D:
					var off: Vector3 = w.global_position - global_position
					if Vector2(off.x, off.z).length() < plate_w * 0.58 and absf(off.y) < 0.8:
						on = true
						break
		if on and stays:
			latched = true
		_set_down(on)


# =================================================================================================
# GENERIC SOCKET / RECEPTACLE (battery_socket, cable_plug, fuse_prev_room, repair_gear, pour_fire, sort_bins)
# =================================================================================================
class ItemSocket extends Node3D:
	signal filled(socket, item)
	var accepts := ""
	var done := false
	var label_str := "Socket"
	var ring_mesh: MeshInstance3D
	var place_y := 0.85

	func setup(at: Vector3, yaw: float, item_id: String, label: String, col := Color("ffae2b"), look := "socket") -> ItemSocket:
		position = at
		rotation.y = yaw
		accepts = item_id
		label_str = label
		add_to_group("use")
		add_to_group("usable")
		add_to_group("hd_drop_target")
		var m := Make.new()
		if look == "bin":
			place_y = 0.55
			m.color = col
			m.box("wood", Vector3(0, 0.26, 0), Vector3(0.86, 0.52, 0.72), 0.025)
			m.color = col.darkened(0.35)
			m.box("wood", Vector3(0, 0.52, 0), Vector3(0.72, 0.04, 0.58), 0.01)
		elif look == "hearth":
			place_y = 0.35
			m.color = Color("5a524c")
			m.box("stone", Vector3(0, 0.2, 0), Vector3(1.5, 0.4, 1.0), 0.04)
		elif look == "brazier":
			place_y = 0.92
			m.color = Color("4c4640")
			m.turned("metal", Vector3.ZERO, [[0.32, 0], [0.24, 0.14], [0.16, 0.65], [0.36, 0.88], [0.36, 0.96], [0, 0.92]], 10)
		else:
			place_y = 0.82
			m.color = Color("464d58")
			m.box("metal", Vector3(0, 0.42, 0), Vector3(0.76, 0.84, 0.56), 0.03)
			m.color = col
			m.box("glow", Vector3(0, 0.62, -0.29), Vector3(0.46, 0.1, 0.02), 0.005)
		add_child(m.node())
		if not Here._blind():
			var rm := Make.new()
			rm.color = col
			rm.ring("glow", Vector3(0, place_y + 0.04, 0), 0.34, 0.024, 20)
			ring_mesh = rm.node()
			add_child(ring_mesh)
			Here._make_label(self, label_str, Vector3(0, place_y + 0.48, 0), 0.18, Color(1.0, 0.96, 0.82), 0.0, true)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(0.8, place_y, 0.65)
		cs.shape = bx
		cs.position.y = place_y * 0.5
		sb.add_child(cs)
		add_child(sb)
		Yard.thing(self, label_str, {"use": true, "size": Vector3(0.85, 1.0, 0.7)})
		return self

	func hint() -> String:
		return label_str + " (done)" if done else ("Use on " + label_str)

	func _matches(item: Node) -> bool:
		return is_instance_valid(item) and item.has_meta("item_id") and item.get_meta("item_id") == accepts

	func use(by: Node = null) -> bool:
		if done:
			return false
		var h = by.get("hands") if by else null
		var held = h.holds if h and "holds" in h else null
		if _matches(held):
			return take(by, held)
		Here._sound(self, label_str + " needs " + accepts.replace("_", " "), Color(1.0, 0.7, 0.4), global_position + Vector3(0, 1.0, 0))
		return false

	func take(by: Node, item: Node3D) -> bool:
		if done or not _matches(item):
			return false
		done = true
		if by and "hands" in by and by.hands and by.hands.holds == item:
			by.hands.holds = null
		if item is RigidBody3D:
			item.freeze = true
		item.remove_from_group("carry")
		item.global_position = global_position + Vector3(0, place_y + 0.04, 0)
		item.global_rotation = global_rotation
		if ring_mesh and not Here._blind():
			var mat := StandardMaterial3D.new()
			mat.albedo_color = Color("4cff6e")
			mat.emission_enabled = true
			mat.emission = Color("4cff6e")
			mat.emission_energy_multiplier = 2.0
			ring_mesh.material_override = mat
		Marks.burst(get_parent(), global_position + Vector3(0, place_y + 0.2, 0), "stars", 1.1, Color(0.5, 1.0, 0.65))
		Here._sound(self, "*SNAP!* " + label_str + " fitted!", Color(0.55, 1.0, 0.65), global_position + Vector3(0, 1.0, 0))
		Yard.did("put down")
		Yard.did("tool on obstacle")
		filled.emit(self, item)
		return true

	func on_item_dropped(item: Node3D) -> void:
		if _matches(item):
			take(null, item)


# =================================================================================================
# MIRROR & LIGHT BEAM (mirror_light)
# =================================================================================================
class MirrorStand extends Node3D:
	signal aligned
	var step_idx := 0
	var target_idx := 0
	var steps_n := 6
	var done := false
	var mirror_piv: Node3D
	var beam_out: MeshInstance3D
	var eye_pos := Vector3.ZERO

	func setup(at: Vector3, source_pos: Vector3, sensor_pos: Vector3, start_off := 2) -> MirrorStand:
		position = at
		eye_pos = sensor_pos
		add_to_group("use")
		add_to_group("usable")
		var to_eye := Vector3(sensor_pos.x - at.x, 0, sensor_pos.z - at.z)
		var target_yaw := atan2(-to_eye.x, -to_eye.z)
		target_idx = 0
		step_idx = posmod(start_off, steps_n)
		# Mirror visual
		mirror_piv = Node3D.new()
		mirror_piv.rotation.y = target_yaw + float(step_idx) * (TAU / float(steps_n))
		add_child(mirror_piv)
		mirror_piv.set_meta("base_yaw", target_yaw)
		var mir := Lib.make("mirror/mirror_101efa7e", 1.65)
		mirror_piv.add_child(mir)
		# Incoming & outgoing golden light beams
		if not Here._blind():
			_make_beam(source_pos + Vector3(0, 1.15, 0), at + Vector3(0, 1.15, 0))
			beam_out = _make_ray_mesh(to_eye.length())
			beam_out.position = Vector3(0, 1.15, 0)
			mirror_piv.add_child(beam_out)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = 0.42
		cy.height = 1.6
		cs.shape = cy
		cs.position.y = 0.8
		sb.add_child(cs)
		add_child(sb)
		Yard.thing(self, "standing mirror", {"use": true, "size": Vector3(0.8, 1.65, 0.8)})
		return self

	func _make_beam(a: Vector3, b: Vector3) -> void:
		var dist := a.distance_to(b)
		var bm := _make_ray_mesh(dist)
		add_child(bm)
		bm.global_position = a
		bm.look_at(b, Vector3.UP)

	func _make_ray_mesh(length: float) -> MeshInstance3D:
		var mi := MeshInstance3D.new()
		var c := CylinderMesh.new()
		c.top_radius = 0.055
		c.bottom_radius = 0.055
		c.height = length
		c.radial_segments = 8
		mi.mesh = c
		var holder := MeshInstance3D.new()
		mi.rotation.x = PI * 0.5
		mi.position.z = -length * 0.5
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(1.0, 0.92, 0.45, 0.72)
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.emission_enabled = true
		mat.emission = Color(1.0, 0.88, 0.35)
		mat.emission_energy_multiplier = 3.0
		mi.material_override = mat
		holder.add_child(mi)
		return holder

	func turns_left() -> int:
		return posmod(target_idx - step_idx, steps_n)

	func hint() -> String:
		return "Beam aligned!" if done else "Rotate mirror"

	func use(_by: Node = null) -> bool:
		if done:
			return false
		step_idx = (step_idx + 1) % steps_n
		var base_yaw: float = mirror_piv.get_meta("base_yaw", 0.0)
		mirror_piv.rotation.y = base_yaw + float(step_idx) * (TAU / float(steps_n))
		Yard.did("turn knob")
		Here._sound(self, "*CREAK* Mirror turned", Color(1.0, 0.92, 0.45), global_position + Vector3(0, 1.2, 0))
		if step_idx == target_idx:
			done = true
			Yard.did("riddle")
			Marks.burst(get_parent(), eye_pos + Vector3(0, 1.2, 0), "magic", 1.3, Color(1.0, 0.92, 0.35))
			Here._sound(self, "*ZING!* Light beam hit the eye!", Color(1.0, 0.95, 0.42), eye_pos + Vector3(0, 1.2, 0))
			aligned.emit()
		return true


# =================================================================================================
# BALANCE SCALE (balance_scale)
# =================================================================================================
class BalanceScale extends Node3D:
	signal balanced
	var need_weight := 2.0
	var cur_weight := 0.0
	var done := false
	var beam_piv: Node3D
	var pan_right: Node3D

	func setup(at: Vector3, yaw: float, need := 2.0) -> BalanceScale:
		position = at
		rotation.y = yaw
		need_weight = need
		add_to_group("use")
		add_to_group("usable")
		add_to_group("hd_drop_target")
		var m := Make.new()
		m.color = Color("8c6a32")
		m.turned("gold", Vector3.ZERO, [[0.38, 0], [0.22, 0.18], [0.12, 1.65], [0.18, 1.78], [0, 1.78]], 10)
		add_child(m.node())
		beam_piv = Node3D.new()
		beam_piv.position = Vector3(0, 1.62, 0)
		add_child(beam_piv)
		var bm := Make.new()
		bm.color = Color("c89a38")
		bm.box("gold", Vector3.ZERO, Vector3(2.2, 0.09, 0.09), 0.02)
		for s in [-1.0, 1.0]:
			bm.tube("metal", Vector3(s * 0.95, 0, 0), Vector3(s * 0.95, -0.78, 0), 0.018, 6)
			bm.turned("gold", Vector3(s * 0.95, -0.84, 0), [[0.38, 0.06], [0.34, 0.0], [0, 0.0]], 12)
		# Fixed iron weight on Left pan
		bm.color = Color("3a3e46")
		bm.box("metal", Vector3(-0.95, -0.64, 0), Vector3(0.36, 0.36, 0.36), 0.03)
		beam_piv.add_child(bm.node())
		pan_right = Node3D.new()
		pan_right.position = Vector3(0.95, -0.78, 0)
		beam_piv.add_child(pan_right)
		beam_piv.rotation.z = 0.28  # left side heavy!
		Here._make_label(self, "BALANCE SCALE", Vector3(0, 2.05, 0), 0.16, Color(1.0, 0.92, 0.65), 0.0, true)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = 0.36
		cy.height = 1.6
		cs.shape = cy
		cs.position.y = 0.8
		sb.add_child(cs)
		add_child(sb)
		Yard.thing(self, "balance scale", {"use": true, "size": Vector3(2.2, 1.9, 0.8)})
		set_physics_process(false)
		return self

	func hint() -> String:
		return "Balanced!" if done else ("Add iron weight (%d/%d)" % [int(cur_weight), int(need_weight)])

	func use(by: Node = null) -> bool:
		var h = by.get("hands") if by else null
		var held = h.holds if h and "holds" in h else null
		if is_instance_valid(held) and held.has_meta("item_id") and held.get_meta("item_id") == "scale_weight":
			return take(by, held)
		Here._sound(self, "Scale needs iron weights!", Color(1.0, 0.82, 0.45), global_position + Vector3(0, 1.4, 0))
		return false

	func take(by: Node, item: Node3D) -> bool:
		if done or not item.has_meta("item_id") or item.get_meta("item_id") != "scale_weight":
			return false
		if by and "hands" in by and by.hands and by.hands.holds == item:
			by.hands.holds = null
		if item is RigidBody3D:
			item.freeze = true
		item.remove_from_group("carry")
		item.reparent(pan_right)
		item.position = Vector3(0, 0.04 + 0.22 * cur_weight, 0)
		cur_weight += 1.0
		set_physics_process(true)
		Yard.did("put down")
		Yard.did("weigh down")
		if cur_weight >= need_weight:
			done = true
			Here._sound(self, "*CHIME!* Scale balanced!", Color(0.5, 1.0, 0.65), global_position + Vector3(0, 1.5, 0))
			Marks.burst(get_parent(), global_position + Vector3(0, 1.5, 0), "stars", 1.2)
			balanced.emit()
		else:
			Here._sound(self, "*CLANK!* One more weight...", Color(1.0, 0.9, 0.5), global_position + Vector3(0, 1.4, 0))
		return true

	func on_item_dropped(item: Node3D) -> void:
		if item.has_meta("item_id") and item.get_meta("item_id") == "scale_weight":
			take(null, item)

	func _physics_process(d: float) -> void:
		var target_z := 0.28 * clampf(1.0 - cur_weight / maxf(need_weight, 1.0), 0.0, 1.0)
		beam_piv.rotation.z = move_toward(beam_piv.rotation.z, target_z, d * 1.1)
		if is_equal_approx(beam_piv.rotation.z, target_z):
			set_physics_process(false)


# =================================================================================================
# OVERHEAD GANTRY CRANE (crane_steer)
# =================================================================================================
class OverheadCrane extends Node3D:
	signal cleared_way
	var state := 0  # 0=idle over cargo, 1=lifting, 2=moving aside, 3=set down & done
	var t := 0.0
	var trolley: Node3D
	var hook: Node3D
	var cargo: AnimatableBody3D
	var console: Node3D
	var start_x := 0.0
	var end_x := 3.4
	var rail_y := 4.8

	func setup(cargo_pos: Vector3, console_pos: Vector3, side_dir: Vector3, yaw: float) -> OverheadCrane:
		position = cargo_pos
		rotation.y = yaw
		# Rail beams overhead
		var m := Make.new()
		m.color = Color("d89e28")
		m.box("metal", Vector3(end_x * 0.5, rail_y, 0), Vector3(end_x + 2.8, 0.24, 0.45), 0.03)
		for ex in [-1.1, end_x + 1.1]:
			m.box("metal", Vector3(ex, rail_y * 0.5, -0.5), Vector3(0.24, rail_y, 0.24), 0.02)
		add_child(m.node())

		trolley = Node3D.new()
		trolley.position = Vector3(0, rail_y - 0.16, 0)
		add_child(trolley)
		var tm := Make.new()
		tm.color = Color("3b424c")
		tm.box("metal", Vector3.ZERO, Vector3(0.95, 0.36, 0.72), 0.03)
		tm.tube("metal", Vector3(0, -0.15, 0), Vector3(0, -2.5, 0), 0.035, 6)
		trolley.add_child(tm.node())

		cargo = AnimatableBody3D.new()
		cargo.sync_to_physics = false
		cargo.collision_layer = 1
		cargo.collision_mask = 0
		cargo.position = Vector3(0, 0, 0)
		var cm := Make.new()
		cm.color = Color("9c4430")
		cm.box("metal", Vector3(0, 1.0, 0), Vector3(2.2, 2.0, 1.35), 0.05)
		cm.color = Color("e8b832")
		cm.box("paint", Vector3(0, 1.0, -0.69), Vector3(1.8, 0.22, 0.02), 0.005)
		cargo.add_child(cm.node())
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(2.2, 2.0, 1.35)
		cs.shape = bx
		cs.position.y = 1.0
		cargo.add_child(cs)
		add_child(cargo)

		# Crane control console
		console = CraneConsole.new()
		console.crane = self
		get_parent().add_child(console)
		console.setup(console_pos, yaw)
		set_physics_process(false)
		var _u := side_dir
		return self

	func step_crane() -> void:
		if state >= 3:
			return
		state = mini(state + 1, 3)
		t = 0.0
		set_physics_process(true)
		Yard.did("tool on obstacle")
		if state == 1:
			Here._sound(self, "*WHIRR!* Hoist lifting heavy crate!", Color(1.0, 0.88, 0.42), global_position + Vector3(0, 2.4, 0))
		elif state == 2:
			Here._sound(self, "*CLANK!* Swinging crate clear of doorway!", Color(0.55, 1.0, 0.65), global_position + Vector3(0, 2.4, 0))
			cleared_way.emit()

	func _physics_process(d: float) -> void:
		if state == 1:
			cargo.position.y = move_toward(cargo.position.y, 1.65, d * 0.85)
			if cargo.position.y >= 1.6:
				state = 2
				Here._sound(self, "*WHIRR!* Moving crate aside...", Color(0.6, 1.0, 0.65), global_position + Vector3(0, 2.5, 0))
		elif state == 2:
			trolley.position.x = move_toward(trolley.position.x, end_x, d * 1.15)
			cargo.position.x = trolley.position.x
			if trolley.position.x >= end_x - 0.05:
				state = 3
				cleared_way.emit()
		elif state == 3:
			cargo.position.y = move_toward(cargo.position.y, 0.0, d * 1.1)
			if cargo.position.y <= 0.01:
				set_physics_process(false)


class CraneConsole extends Node3D:
	var crane: OverheadCrane

	func setup(at: Vector3, yaw: float) -> CraneConsole:
		position = at
		rotation.y = yaw
		add_to_group("use")
		add_to_group("usable")
		var m := Make.new()
		m.color = Color("3e4652")
		m.box("metal", Vector3(0, 0.55, 0), Vector3(0.7, 1.1, 0.55), 0.03)
		m.color = Color("f0b428")
		m.box("paint", Vector3(0, 1.12, -0.05), Vector3(0.56, 0.14, 0.36), 0.02)
		m.color = Color("e03c32")
		m.ball("shiny", Vector3(-0.14, 1.24, -0.05), 0.06, 1.0, 8)
		m.color = Color("3ad860")
		m.ball("shiny", Vector3(0.14, 1.24, -0.05), 0.06, 1.0, 8)
		add_child(m.node())
		Here._make_label(self, "CRANE", Vector3(0, 1.55, 0), 0.18, Color(1.0, 0.92, 0.5), 0.0, true)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(0.7, 1.1, 0.55)
		cs.shape = bx
		cs.position.y = 0.55
		sb.add_child(cs)
		add_child(sb)
		Yard.thing(self, "crane console", {"use": true, "size": Vector3(0.75, 1.3, 0.6)})
		return self

	func hint() -> String:
		return "Crane cleared!" if crane.state >= 3 else "Operate crane"

	func use(_by: Node = null) -> bool:
		if crane.state == 0:
			crane.step_crane()
			return true
		return false


# =================================================================================================
# CANAL ROWBOAT (boat_basin)
# =================================================================================================
class CanalBoat extends Node3D:
	signal reached_far_dock
	var rider: Node3D = null
	var start_pos := Vector3.ZERO
	var far_dock_pos := Vector3.ZERO
	var fwd_axis := Vector3.FORWARD
	var min_s := 0.0
	var max_s := 6.0
	var cur_s := 0.0
	var arrived := false
	var boat_vis: Node3D
	var _clock := 0.0

	func setup(near_at: Vector3, far_at: Vector3, yaw: float) -> CanalBoat:
		position = near_at
		start_pos = near_at
		far_dock_pos = far_at
		var delta := far_at - near_at
		max_s = maxf(1.0, Vector2(delta.x, delta.z).length())
		fwd_axis = Vector3(delta.x, 0, delta.z).normalized()
		rotation.y = yaw
		add_to_group("use")
		add_to_group("usable")
		boat_vis = Lib.make("boat/medieval_fantasy_boat_719224df", 1.05)
		add_child(boat_vis)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(1.6, 0.4, 2.8)
		cs.shape = bx
		cs.position.y = 0.2
		sb.add_child(cs)
		add_child(sb)
		Yard.thing(self, "wooden boat", {"use": true, "size": Vector3(1.7, 1.0, 3.0)})
		return self

	func hint() -> String:
		if rider != null:
			return "Step onto dock" if cur_s >= max_s - 0.8 else "Row forward (stick) / [X] exit"
		return "Board wooden boat"

	func use(by: Node = null) -> bool:
		if rider == null and by != null:
			rider = by
			if by.has_method("stop"):
				by.stop(true)
			Yard.did("ride")
			Here._sound(self, "*SPLASH* Aboard the boat!", Color(0.55, 0.9, 1.0), global_position + Vector3(0, 0.9, 0))
			return true
		elif rider != null:
			_disembark()
			return true
		return false

	func _disembark() -> void:
		if not is_instance_valid(rider):
			rider = null
			return
		var target_p := far_dock_pos + fwd_axis * 1.55 + Vector3(0, 0.45, 0) if cur_s > max_s * 0.6 else start_pos - fwd_axis * 1.55 + Vector3(0, 0.45, 0)
		var r_body := rider
		rider = null
		if r_body.has_method("stop"):
			r_body.stop(false)
		if r_body.has_method("put"):
			r_body.put(target_p)
		else:
			r_body.global_position = target_p
		if cur_s > max_s * 0.6:
			arrived = true
			reached_far_dock.emit()

	func _physics_process(d: float) -> void:
		if rider == null and Here._blind():
			return
		_clock += d
		if boat_vis and not Here._blind():
			boat_vis.position.y = sin(_clock * 2.4) * 0.04
			boat_vis.rotation.z = sin(_clock * 1.9) * 0.03
		if is_instance_valid(rider):
			var stick := Input.get_vector("left", "right", "forward", "back")
			var cam := get_viewport().get_camera_3d()
			var move_proj := 0.0
			if cam:
				var f := -cam.global_basis.z
				f.y = 0
				f = f.normalized() if f.length() > 0.01 else fwd_axis
				var r := cam.global_basis.x
				r.y = 0
				r = r.normalized()
				var wish := (r * stick.x - f * stick.y)
				move_proj = wish.dot(fwd_axis)
			else:
				move_proj = -stick.y
			cur_s = clampf(cur_s + move_proj * 4.4 * d, min_s, max_s)
			global_position = start_pos + fwd_axis * cur_s
			rider.global_position = global_position + Vector3(0, 0.35, 0)
			if Input.is_action_just_pressed("a") or (cur_s >= max_s - 0.15 and move_proj > 0.2):
				_disembark()


# =================================================================================================
# KITCHEN STOVE / WASHING MACHINE APPLIANCE (cook_stove, machine_cycle)
# =================================================================================================
class TimedAppliance extends Node3D:
	signal finished(appliance, out_prop)
	var kind := "stove"  # stove | washer
	var accepts := ""
	var out_id := ""
	var out_label := ""
	var out_model := ""
	var stage := 0  # 0=empty, 1=loaded waiting for knob, 2=running, 3=ready!
	var run_secs := 3.2
	var elapsed := 0.0
	var vis: Node3D
	var loaded_item: Node3D
	var _steam_t := 0.0

	func setup(at: Vector3, yaw: float, opts := {}) -> TimedAppliance:
		position = at
		rotation.y = yaw
		kind = opts.get("kind", "stove")
		accepts = opts.get("accepts", "raw_pot")
		out_id = opts.get("out_id", "hot_soup")
		out_label = opts.get("out_label", "hot soup")
		out_model = opts.get("out_model", "fantasy_props_megakit/pot_1")
		run_secs = opts.get("secs", 3.2)
		add_to_group("use")
		add_to_group("usable")
		add_to_group("hd_drop_target")
		var m_path := "stove/stove_14db2b10" if kind == "stove" else "washing_machine/washing_machine_a7fc42a0"
		vis = Lib.make(m_path, 0.92)
		add_child(vis)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(0.82, 0.92, 0.78)
		cs.shape = bx
		cs.position.y = 0.46
		sb.add_child(cs)
		add_child(sb)
		Here._make_label(self, "STOVE" if kind == "stove" else "WASHER", Vector3(0, 1.38, 0), 0.18, Color(1.0, 0.94, 0.75), 0.0, true)
		Yard.thing(self, kind, {"use": true, "size": Vector3(0.9, 1.0, 0.85)})
		set_physics_process(false)
		return self

	func hint() -> String:
		match stage:
			0: return "Place " + accepts.replace("_", " ") + " on " + kind
			1: return "Turn " + kind + " dial ON"
			2: return ("Cooking... %d%%" if kind == "stove" else "Washing... %d%%") % roundi(elapsed / run_secs * 100.0)
			_: return out_label.capitalize() + " is ready!"

	func use(by: Node = null) -> bool:
		if stage == 0:
			var h = by.get("hands") if by else null
			var held = h.holds if h and "holds" in h else null
			if is_instance_valid(held) and held.has_meta("item_id") and held.get_meta("item_id") == accepts:
				return take(by, held)
			Here._sound(self, "Needs " + accepts.replace("_", " "), Color(1.0, 0.78, 0.45), global_position + Vector3(0, 1.0, 0))
			return false
		elif stage == 1:
			stage = 2
			elapsed = 0.0
			set_physics_process(true)
			Yard.did("turn knob")
			Here._sound(self, "*CLICK!* " + ("Burner lit!" if kind == "stove" else "Spin cycle started!"), Color(1.0, 0.88, 0.42), global_position + Vector3(0, 1.1, 0))
			return true
		return false

	func take(by: Node, item: Node3D) -> bool:
		if stage != 0 or not item.has_meta("item_id") or item.get_meta("item_id") != accepts:
			return false
		if by and "hands" in by and by.hands and by.hands.holds == item:
			by.hands.holds = null
		loaded_item = item
		if item is RigidBody3D:
			item.freeze = true
		item.remove_from_group("carry")
		item.global_position = global_position + Vector3(0, 0.94 if kind == "stove" else 0.45, 0)
		stage = 1
		Yard.did("put down")
		Here._sound(self, "Loaded! Now turn the dial [X]", Color(1.0, 0.92, 0.55), global_position + Vector3(0, 1.1, 0))
		return true

	func on_item_dropped(item: Node3D) -> void:
		if stage == 0 and item.has_meta("item_id") and item.get_meta("item_id") == accepts:
			take(null, item)

	func _physics_process(d: float) -> void:
		if stage != 2:
			return
		elapsed += d
		_steam_t += d
		if not Here._blind():
			if kind == "washer" and vis:
				vis.position.x = sin(elapsed * 42.0) * 0.025
			if _steam_t > 0.55:
				_steam_t = 0.0
				Marks.burst(get_parent(), global_position + Vector3(0, 1.15, 0), "smoke" if kind == "stove" else "splash", 0.65)
		var g := get_tree().get_first_node_in_group("hd_game")
		if g and g.has_method("show_work") and is_instance_valid(Yard.me) and global_position.distance_to(Yard.me.global_position) < 4.5:
			g.show_work(elapsed / run_secs, "Cooking..." if kind == "stove" else "Washing...")
		if elapsed >= run_secs:
			stage = 3
			set_physics_process(false)
			if vis:
				vis.position.x = 0.0
			if is_instance_valid(loaded_item):
				Yard.forget(loaded_item)
				loaded_item.queue_free()
			var out_p := CarryProp.new()
			get_parent().add_child(out_p)
			out_p.setup(global_position + Vector3(0, 1.02, -0.58).rotated(Vector3.UP, rotation.y), out_id, out_label, out_model, 0.36, {"sleep": false, "tint": Color("ffd852") if kind == "washer" else Color("ff923a")})
			Yard.did("cook" if kind == "stove" else "wash")
			Yard.did("prepare")
			Marks.burst(get_parent(), out_p.global_position + Vector3(0, 0.25, 0), "stars", 1.2)
			Here._sound(self, "*DING!* " + out_label.capitalize() + " is ready!", Color(0.55, 1.0, 0.65), global_position + Vector3(0, 1.2, 0))
			finished.emit(self, out_p)


# =================================================================================================
# CREATURES & NPCS (key_cat, dog_sausage, steal_key, npc_fetch)
# =================================================================================================
class CatCarrier extends CharacterBody3D:
	signal key_taken
	var points: Array = []
	var pi := 0
	var gave := false
	var vis: Node3D
	var key_vis: Node3D

	func setup(waypoints: Array) -> CatCarrier:
		points = waypoints
		position = waypoints[0]
		collision_layer = 4
		collision_mask = 1
		add_to_group("use")
		add_to_group("usable")
		add_to_group("mild")
		vis = Lib.make("cat/tuxedo_cat_animated_2_0_783fcb78", 0.42)
		add_child(vis)
		key_vis = Lib.make("ultimate_platformer/key", 0.26)
		key_vis.position = Vector3(0, 0.28, -0.18)
		add_child(key_vis)
		var cs := CollisionShape3D.new()
		var sp := SphereShape3D.new()
		sp.radius = 0.24
		cs.shape = sp
		cs.position.y = 0.24
		add_child(cs)
		Yard.thing(self, "cat with key", {"good": true, "use": true, "size": Vector3(0.4, 0.42, 0.5)})
		return self

	func hint() -> String:
		return "Purring cat" if gave else "Pet cat & take collar key"

	func use(_by: Node = null) -> bool:
		if gave:
			return false
		gave = true
		if key_vis:
			key_vis.visible = false
		Yard.did("take")
		Here._sound(self, "*MEOW!* Slipped key off the cat's collar!", Color(1.0, 0.9, 0.42), global_position + Vector3(0, 0.6, 0))
		Marks.burst(get_parent(), global_position + Vector3(0, 0.4, 0), "stars", 1.0)
		key_taken.emit()
		return true

	func _physics_process(d: float) -> void:
		if points.is_empty():
			return
		if is_instance_valid(Yard.me) and absf(Yard.me.global_position.y - global_position.y) > 4.2:
			return
		var tgt: Vector3 = points[pi]
		var to := Vector3(tgt.x - global_position.x, 0, tgt.z - global_position.z)
		if to.length() < 0.45:
			pi = (pi + 1) % points.size()
			return
		var spd := 1.4 if gave else 2.2
		if is_instance_valid(Yard.me) and global_position.distance_to(Yard.me.global_position) < 2.2:
			spd *= 0.55  # pauses playfully when player comes close!
		velocity = to.normalized() * spd
		rotation.y = lerp_angle(rotation.y, atan2(-to.x, -to.z), minf(1.0, 8.0 * d))
		move_and_slide()
		if not Here._blind():
			Lib.play(vis, "walk" if spd > 0.3 else "idle", 0.15, spd / 1.4)


class WatchDog extends CharacterBody3D:
	signal lured_away
	var guard_pos := Vector3.ZERO
	var lure_pos := Vector3.ZERO
	var lured := false
	var bite_cd := 0.0
	var vis: Node3D

	func setup(at: Vector3, yaw: float) -> WatchDog:
		position = at
		guard_pos = at
		rotation.y = yaw
		collision_layer = 4
		collision_mask = 1
		vis = Lib.make("ultimate_animated_animals/husky", 0.72)
		add_child(vis)
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = 0.36
		cy.height = 0.7
		cs.shape = cy
		cs.position.y = 0.35
		add_child(cs)
		Yard.thing(self, "watchdog", {"hurts": true, "size": Vector3(0.5, 0.72, 0.9)})
		return self

	func lure_to(p: Vector3) -> void:
		if lured:
			return
		lured = true
		lure_pos = p
		Yard.did("lure")
		Here._sound(self, "*WOOF!* Dog ran for the sausage!", Color(0.55, 1.0, 0.65), global_position + Vector3(0, 0.9, 0))
		Marks.say(self, "!", 1.1, Color(1.0, 0.92, 0.4), 1.0)
		lured_away.emit()

	func _physics_process(d: float) -> void:
		if is_instance_valid(Yard.me) and absf(Yard.me.global_position.y - global_position.y) > 4.2:
			return
		bite_cd = maxf(0.0, bite_cd - d)
		if lured:
			var to := Vector3(lure_pos.x - global_position.x, 0, lure_pos.z - global_position.z)
			if to.length() > 0.55:
				velocity = to.normalized() * 3.8
				rotation.y = lerp_angle(rotation.y, atan2(-to.x, -to.z), minf(1.0, 8.0 * d))
				move_and_slide()
				if not Here._blind():
					Lib.play(vis, "run", 0.12, 1.1)
			else:
				velocity = Vector3.ZERO
				if not Here._blind():
					Lib.play(vis, "eat", 0.15)
			return
		# Check if player dropped/threw sausage in this room away from door (ONLY after player touched it!)
		for n in get_tree().get_nodes_in_group("hd_sausage"):
			if is_instance_valid(n) and n is RigidBody3D and not n.freeze and n.get("touched") == true:
				if n.global_position.distance_to(guard_pos) > 3.0 and n.global_position.distance_to(guard_pos) < 11.5:
					if not n._held:
						lure_to(n.global_position)
						return
		if is_instance_valid(Yard.me):
			var to_p := Yard.me.global_position - global_position
			var dist := Vector2(to_p.x, to_p.z).length()
			if dist < 4.0 and absf(to_p.y) < 1.2:
				rotation.y = lerp_angle(rotation.y, atan2(-to_p.x, -to_p.z), minf(1.0, 7.0 * d))
				if dist < 1.55 and bite_cd <= 0.0:
					bite_cd = 1.4
					if Yard.me.has_method("take_hit"):
						Yard.me.take_hit(0.28 + Yard.hard * 0.12, self, "bitten by the watchdog", 5.5)
					Here._sound(self, "*GRRR! BARK!* Lure the dog with a sausage!", Color(1.0, 0.45, 0.38), global_position + Vector3(0, 0.9, 0))
					if not Here._blind():
						Lib.play(vis, "attack1", 0.08)
				elif not Here._blind():
					Lib.play(vis, "idle", 0.15)


class DozingGuard extends Node3D:
	var alert_cd := 0.0
	var vis: Node3D
	var _zzz_t := 0.0

	func setup(at: Vector3, yaw: float) -> DozingGuard:
		position = at
		rotation.y = yaw
		vis = Lib.make("ultimatemodularcharacters/swat", 1.72)
		add_child(vis)
		if not Here._blind():
			Lib.play(vis, "sit", 0.0)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = 0.36
		cy.height = 1.5
		cs.shape = cy
		cs.position.y = 0.75
		sb.add_child(cs)
		add_child(sb)
		Yard.thing(self, "dozing guard", {"hurts": true, "size": Vector3(0.7, 1.5, 0.7)})
		return self

	func _physics_process(d: float) -> void:
		if is_instance_valid(Yard.me) and absf(Yard.me.global_position.y - global_position.y) > 4.2:
			return
		alert_cd = maxf(0.0, alert_cd - d)
		_zzz_t += d
		if _zzz_t > 2.0 and not Here._blind():
			_zzz_t = 0.0
			Marks.say(self, "Zzz", 1.75, Color(0.75, 0.85, 1.0), 1.0)
		if is_instance_valid(Yard.me) and alert_cd <= 0.0:
			var dist := global_position.distance_to(Yard.me.global_position)
			if dist < 3.4 and absf(Yard.me.global_position.y - global_position.y) < 1.0:
				var spd := Vector2(Yard.me.velocity.x, Yard.me.velocity.z).length() if "velocity" in Yard.me else 0.0
				var sneaking: bool = Yard.me.get("low") == true or spd < 2.1
				if not sneaking and spd > 2.8:
					alert_cd = 1.6
					if Yard.me.has_method("take_hit"):
						Yard.me.take_hit(0.28 + Yard.hard * 0.12, self, "caught by the dozing guard", 6.5)
					Here._sound(self, "*HEY!* Sneak softly [ZL]!", Color(1.0, 0.42, 0.35), global_position + Vector3(0, 1.8, 0))
					Marks.say(self, "!", 1.85, Color(1.0, 0.3, 0.25), 0.9)


class DoorResident extends Node3D:
	signal satisfied
	var resident_name := "Caretaker"
	var wants_id := ""
	var wants_label := ""
	var done := false
	var asked := false
	var vis: Node3D

	func setup(at: Vector3, yaw: float, model_id: String, r_name: String, item_id: String, item_label: String) -> DoorResident:
		position = at
		rotation.y = yaw
		resident_name = r_name
		wants_id = item_id
		wants_label = item_label
		add_to_group("use")
		add_to_group("usable")
		add_to_group("mild")
		add_to_group("hd_drop_target")
		vis = Lib.make(model_id, 1.7)
		add_child(vis)
		if not Here._blind():
			Lib.play(vis, "idle", 0.0)
			Here._make_label(self, r_name + ": \"" + item_label + "?\"", Vector3(0, 2.08, 0), 0.16, Color(1.0, 0.96, 0.78), 0.0, true)
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = 0.34
		cy.height = 1.7
		cs.shape = cy
		cs.position.y = 0.85
		sb.add_child(cs)
		add_child(sb)
		Yard.thing(self, r_name, {"use": true, "size": Vector3(0.7, 1.7, 0.7)})
		return self

	func hint() -> String:
		return resident_name + " (helped)" if done else ("Give " + wants_label + " / Talk to " + resident_name)

	func use(by: Node = null) -> bool:
		if done:
			return false
		var h = by.get("hands") if by else null
		var held = h.holds if h and "holds" in h else null
		if is_instance_valid(held) and held.has_meta("item_id") and held.get_meta("item_id") == wants_id:
			return take(by, held)
		asked = true
		Yard.did("talk")
		Here._sound(self, resident_name + ": \"Bring me the " + wants_label + "!\"", Color(1.0, 0.94, 0.58), global_position + Vector3(0, 1.9, 0))
		if not Here._blind():
			Lib.play(vis, "wave", 0.12)
		return true

	func take(by: Node, item: Node3D) -> bool:
		if done or not item.has_meta("item_id") or item.get_meta("item_id") != wants_id:
			return false
		done = true
		asked = true
		if by and "hands" in by and by.hands and by.hands.holds == item:
			by.hands.holds = null
		Yard.forget(item)
		item.queue_free()
		Yard.did("trade")
		Yard.did("helped")
		if not Here._blind():
			Lib.play(vis, "cheer", 0.12)
		Here._sound(self, resident_name + ": \"Thank you! Door's open!\"", Color(0.5, 1.0, 0.65), global_position + Vector3(0, 1.9, 0))
		satisfied.emit()
		return true

	func on_item_dropped(item: Node3D) -> void:
		if item.has_meta("item_id") and item.get_meta("item_id") == wants_id:
			take(null, item)


# =================================================================================================
# SIMPLE INTERACTIVE BUTTON / SWITCH / BELL / ROPE / TELEPHONE
# =================================================================================================
class ActionProp extends Node3D:
	signal triggered(by)
	var prompt := "Use"
	var used_once := false
	var reusable := false
	var is_on := false
	var hit_triggers := false  # throwing/striking triggers it too (throw_target, cut_rope, music_chimes!)
	var lever_arm: Node3D
	var vis: Node3D
	var ring_t := 0.0
	var ring_active := false

	func setup(at: Vector3, yaw: float, label: String, opts := {}) -> ActionProp:
		position = at
		rotation.y = yaw
		prompt = label
		reusable = opts.get("reusable", false)
		hit_triggers = opts.get("hit_triggers", false)
		ring_active = opts.get("rings", false)
		add_to_group("use")
		add_to_group("usable")
		var kind: String = opts.get("kind", "lever")
		if kind == "lever":
			var m := Make.new()
			m.color = Color("4a4f5a")
			m.box("metal", Vector3(0, 0.45, 0), Vector3(0.42, 0.9, 0.36), 0.03)
			add_child(m.node())
			lever_arm = Node3D.new()
			lever_arm.position = Vector3(0, 0.85, 0)
			lever_arm.rotation.x = -0.55
			add_child(lever_arm)
			var am := Make.new()
			am.color = opts.get("color", Color("d83a32"))
			am.tube("metal", Vector3.ZERO, Vector3(0, 0.52, 0), 0.032, 8)
			am.ball("shiny", Vector3(0, 0.56, 0), 0.09, 1.0, 10)
			lever_arm.add_child(am.node())
		elif kind == "model":
			vis = Lib.make(opts.get("model", "telephone/phone_eb42c07e"), opts.get("tall", 0.38))
			add_child(vis)
		elif kind == "button":
			var m := Make.new()
			m.color = Color("4a525e")
			m.box("metal", Vector3(0, 0.52, 0), Vector3(0.38, 1.04, 0.38), 0.03)
			m.color = opts.get("color", Color("ff4838"))
			m.ball("glow", Vector3(0, 1.08, 0), 0.14, 1.0, 10)
			add_child(m.node())
		elif kind == "bell":
			vis = Lib.make("holiday_bits/bell", opts.get("tall", 0.55))
			add_child(vis)
		elif kind == "chime":
			var m := Make.new()
			m.color = opts.get("color", Color("e8b832"))
			m.turned("gold", Vector3.ZERO, [[0.24, 0], [0.22, 0.9], [0.26, 0.98], [0, 0.98]], 10)
			add_child(m.node())
		elif kind == "rope":
			var m := Make.new()
			m.color = Color("b89658")
			m.tube("wood", Vector3(0, 0.0, 0), Vector3(0, 2.2, 0), 0.05, 8)
			m.color = Color("d8a83a")
			m.box("gold", Vector3(0, 0.9, 0), Vector3(0.32, 0.16, 0.22), 0.02)
			add_child(m.node())
		if opts.has("sign"):
			Here._make_label(self, opts.sign, Vector3(0, opts.get("sign_y", 1.55), 0), 0.2, Color(1.0, 0.96, 0.78), 0.0, true)
		if opts.get("solid", true):
			var sb := StaticBody3D.new()
			var cs := CollisionShape3D.new()
			var bx := BoxShape3D.new()
			bx.size = opts.get("col_size", Vector3(0.48, 1.0, 0.48))
			cs.shape = bx
			cs.position.y = bx.size.y * 0.5
			sb.add_child(cs)
			add_child(sb)
		Yard.thing(self, label, {"use": true, "size": Vector3(0.6, 1.1, 0.6)})
		if not ring_active:
			set_physics_process(false)
		return self

	func reset_off() -> void:
		used_once = false
		is_on = false
		if lever_arm:
			lever_arm.rotation.x = -0.55

	func hint() -> String:
		return prompt + " (done)" if (used_once and not reusable) else prompt

	func take(by: Node, _item: Node3D) -> bool:
		if is_in_group("hd_takes_torch"):
			return use(by)
		return false

	func use(by: Node = null) -> bool:
		if used_once and not reusable:
			return false
		used_once = true
		is_on = true
		ring_active = false
		if lever_arm:
			lever_arm.rotation.x = 0.55
		triggered.emit(by)
		return true

	func take_hit(_share := 0.0, by = null, _why := "", _push := 0.0) -> bool:
		if hit_triggers:
			return use(by)
		return false

	func _physics_process(d: float) -> void:
		if ring_active and not Here._blind():
			ring_t += d
			if vis:
				vis.rotation.z = sin(ring_t * 36.0) * 0.14 if fposmod(ring_t, 2.2) < 0.8 else 0.0
			if fposmod(ring_t, 2.2) < d and is_instance_valid(Yard.me) and global_position.distance_to(Yard.me.global_position) < 14.0:
				Here._sound(self, "*RING! RING!* Answer the telephone!", Color(1.0, 0.92, 0.45), global_position + Vector3(0, 0.4, 0))
