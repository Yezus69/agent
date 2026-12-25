extends Node3D
## Interactive temple tools, barriers, sluice levers, doors, chests, and pickups.
## Implements all 5 adventure tools (bombs, grappling_hook, lantern, iron_boots, boomerang)
## and their matching world obstacles, plus key doors, chests, and water sluice levers.

const Make := preload("res://kit/items_make.gd")
const Take := preload("res://kit/items_take.gd")
const Marks := preload("res://kit/marks.gd")

static var seen := DisplayServer.get_name() != "headless"


# ---- Temple Pickups (Small Key, Big Key, Map, Heart, Coin) -----------------------------------------------------------
class TemplePickup extends Node3D:
	signal collected(pickup)

	var kind := "small_key"
	var label_name := "Small Key"
	var color := Color("f7c531")
	var done := false
	var fig: Node3D
	var glow_light: OmniLight3D
	var age := 0.0
	var reach := 1.15
	var room_id := -1

	func setup(kind_: String, name_: String, at: Vector3, room_: int, col := Color("f7c531")) -> void:
		kind = kind_
		label_name = name_
		color = col
		room_id = room_
		position = at
		if Marks.seen:
			_build_visual()
		Yard.thing(self, label_name, {"good": true, "size": Vector3(0.7, 0.8, 0.7)})

	func _build_visual() -> void:
		match kind:
			"small_key":
				fig = Take.figure("gold key", color)
				fig.scale = Vector3.ONE * 1.15
			"big_key":
				fig = Take.figure("star key", Color("35d8ff"))
				fig.scale = Vector3.ONE * 1.65
			"map":
				var m := Lib.make("rpg_tools_bits/map", 0.55)
				fig = m if m else Take.figure("map")
			"heart":
				fig = Take.figure("heart", Color("e83535"))
			"coin":
				fig = Take.figure("coin", Color("f7c531"))
			_:
				fig = Take.figure("gem", color)
		fig.position.y = 0.55
		add_child(fig)
		glow_light = OmniLight3D.new()
		glow_light.light_color = color
		glow_light.light_energy = 1.6 if kind != "coin" else 0.7
		glow_light.omni_range = 4.2 if kind != "coin" else 2.2
		glow_light.position.y = 0.8
		add_child(glow_light)

	func _process(d: float) -> void:
		if done or not Marks.seen or fig == null:
			return
		age += d
		fig.rotation.y += d * 2.2
		fig.position.y = 0.55 + 0.1 * sin(age * 2.8 + position.x)

	func _physics_process(_d: float) -> void:
		if done or not is_instance_valid(Yard.me):
			return
		var to := Yard.me.global_position - global_position
		if Vector2(to.x, to.z).length() < reach and absf(to.y) < 1.8:
			done = true
			Yard.forget(self)
			Marks.burst(get_parent(), global_position + Vector3(0, 0.7, 0), "stars", 1.2, color)
			collected.emit(self)
			queue_free()


# ---- Ornate Temple Chest (holds Tool 1, Tool 2, Big Key, Map, or Treasure) -------------------------------------------
class TempleChest extends Node3D:
	signal opened(chest)

	var reward_id := ""
	var label_name := "Temple Chest"
	var gold := false
	var done := false
	var locked := false
	var reach := 2.1
	var room_id := -1
	var lid_node: Node3D
	var glow_node: OmniLight3D
	var lock_ring: Node3D

	func setup(reward_: String, title_: String, at: Vector3, yaw_: float, room_: int, is_gold := false) -> void:
		reward_id = reward_
		label_name = title_
		gold = is_gold
		room_id = room_
		position = at
		rotation.y = yaw_
		add_to_group("use")
		_build()
		Yard.thing(self, label_name, {"good": true, "use": true, "size": Vector3(1.2, 1.0, 0.9)})

	func _build() -> void:
		var body := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		cs.shape = BoxShape3D.new()
		cs.shape.size = Vector3(1.2, 1.15, 0.85)
		cs.position.y = 0.575
		body.add_child(cs)
		add_child(body)
		if not Marks.seen:
			return
		# Ornate chest built with Make + golden trim + animated lid
		var m := Make.new()
		var c := Color("425e7a") if gold else Color("7a4927")
		var trim := Color("f7c531") if gold else Color("c89d42")
		m.color = c
		m.box("wood", Vector3(0, 0.28, 0), Vector3(1.16, 0.56, 0.78), 0.04)
		m.color = trim
		for x in [-0.52, 0.52]:
			m.box("gold", Vector3(x, 0.28, 0), Vector3(0.14, 0.58, 0.82), 0.02)
		m.box("gold", Vector3(0, 0.05, 0), Vector3(1.22, 0.1, 0.84), 0.02)
		m.box("gold", Vector3(0, 0.52, 0), Vector3(1.2, 0.08, 0.82), 0.02)
		add_child(m.node())

		lid_node = Node3D.new()
		lid_node.position = Vector3(0, 0.56, 0.39)
		var lm := Make.new()
		lm.color = c.lightened(0.08)
		lm.box("wood", Vector3(0, 0.15, -0.39), Vector3(1.16, 0.3, 0.78), 0.06)
		lm.color = trim
		for x in [-0.52, 0.0, 0.52]:
			lm.box("gold", Vector3(x, 0.16, -0.39), Vector3(0.12, 0.32, 0.82), 0.02)
		lm.color = Color("35e8ff") if gold else Color("ffaa33")
		lm.ball("glow", Vector3(0, 0.06, -0.80), 0.09)
		lid_node.add_child(lm.node())
		add_child(lid_node)

		glow_node = OmniLight3D.new()
		glow_node.light_color = Color(0.35, 0.9, 1.0) if gold else Color(1.0, 0.82, 0.35)
		glow_node.light_energy = 2.0
		glow_node.omni_range = 5.0
		glow_node.position = Vector3(0, 1.1, 0)
		add_child(glow_node)

		# Seal ring shown while locked by puzzle/foe
		var rm := Make.new()
		rm.color = Color("ff4433")
		rm.ring("glow", Vector3(0, 0.45, 0), 0.95, 0.05, 24)
		lock_ring = rm.node()
		lock_ring.visible = locked
		add_child(lock_ring)

	func set_locked(v: bool) -> void:
		locked = v
		if lock_ring:
			lock_ring.visible = v

	func stand() -> Vector3:
		return global_transform * Vector3(0, 0, -1.0)

	func hint() -> String:
		if done:
			return ""
		if locked:
			return "Sealed (solve room)"
		return "Open " + label_name

	func use(_by: Node = null) -> bool:
		if done or locked:
			return false
		done = true
		remove_from_group("use")
		Yard.forget(self)
		Yard.did("chest")
		if Marks.seen and lid_node:
			var tw := create_tween()
			tw.tween_property(lid_node, "rotation:x", 1.75, 0.45).set_trans(Tween.TRANS_BACK).set_ease(Tween.EASE_OUT)
			if glow_node:
				glow_node.light_energy = 4.0
		Marks.burst(get_parent(), global_position + Vector3(0, 0.9, 0), "stars", 1.8, Color(1.0, 0.88, 0.35))
		opened.emit(self)
		return true


# ---- Temple Door (Small Key Door, Big Key Master's Door, or Sealed Puzzle Door) ---------------------------------------
class TempleDoor extends Node3D:
	signal unlocked(door)

	var lock_kind := ""  # "", "small_key", "big_key", "seal"
	var is_open := false
	var wide := 2.4
	var high := 3.0
	var reach := 2.4
	var room_a := -1
	var room_b := -1
	var leaf_l: Node3D
	var leaf_r: Node3D
	var col_body: StaticBody3D
	var emblem_node: Node3D
	var part := 0.0
	var game_ref: Node

	func setup(game_: Node, lock_: String, at: Vector3, yaw_: float, ra: int, rb: int, w := 2.4, h := 3.0) -> void:
		game_ref = game_
		lock_kind = lock_
		room_a = ra
		room_b = rb
		wide = w
		high = h
		position = at
		rotation.y = yaw_
		_build()
		if lock_kind in ["small_key", "big_key"]:
			add_to_group("use")
			Yard.thing(self, "Master's Door" if lock_kind == "big_key" else "Locked Door", {"use": true, "size": Vector3(wide, high, 0.6)})

	func _build() -> void:
		col_body = StaticBody3D.new()
		col_body.collision_layer = 1
		var cs := CollisionShape3D.new()
		cs.shape = BoxShape3D.new()
		cs.shape.size = Vector3(wide, high, 0.45)
		cs.position.y = high * 0.5
		col_body.add_child(cs)
		add_child(col_body)

		if not Marks.seen:
			return
		var is_boss := lock_kind == "big_key"
		var c_leaf := Color("204056") if is_boss else (Color("5c422c") if lock_kind == "small_key" else Color("4a5460"))
		var c_trim := Color("f7c531") if is_boss else Color("988e7c")
		var hw := wide * 0.5

		for side in [-1, 1]:
			var leaf := Node3D.new()
			leaf.position = Vector3(side * hw * 0.5, 0, 0)
			var m := Make.new()
			m.color = c_leaf
			m.box("metal" if is_boss or lock_kind == "seal" else "wood", Vector3(0, high * 0.5, 0), Vector3(hw - 0.04, high - 0.04, 0.24), 0.03)
			m.color = c_trim
			for y in [0.18, 0.5, 0.82]:
				m.box("gold" if is_boss else "metal", Vector3(0, high * y, 0), Vector3(hw - 0.06, 0.12, 0.28), 0.02)
			leaf.add_child(m.node())
			add_child(leaf)
			if side < 0:
				leaf_l = leaf
			else:
				leaf_r = leaf

		# Lock emblem on both sides
		var em := Make.new()
		if is_boss:
			for z in [-0.22, 0.22]:
				em.color = Color("f7c531")
				em.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, high * 0.52, z)), 0.55, 0.08, 20)
				em.color = Color("35e8ff")
				em.cut("glow", Vector3(0, high * 0.52, z * 1.15), Make.star(0.36, 0.48, 6), 0.08, 0.02)
		elif lock_kind == "small_key":
			for z in [-0.2, 0.2]:
				em.color = Color("f7c531")
				em.box("gold", Vector3(0, high * 0.5, z), Vector3(0.42, 0.44, 0.1), 0.04)
				em.color = Color("181412")
				em.ball("paint", Vector3(0, high * 0.54, z * 1.25), 0.06)
				em.box("paint", Vector3(0, high * 0.44, z * 1.25), Vector3(0.06, 0.14, 0.03), 0.01)
		else:
			for z in [-0.2, 0.2]:
				em.color = Color("ff5238")
				em.ball("glow", Vector3(0, high * 0.55, z), 0.16)
		emblem_node = em.node()
		add_child(emblem_node)

		if is_boss:
			var l := OmniLight3D.new()
			l.light_color = Color(0.35, 0.85, 1.0)
			l.light_energy = 2.6
			l.omni_range = 7.5
			l.position = Vector3(0, high * 0.7, -1.0)
			add_child(l)

	func hint() -> String:
		if is_open:
			return ""
		if lock_kind == "big_key":
			return "Unlock Master's Door" if game_ref.has_big_key else "Needs the Big Key"
		if lock_kind == "small_key":
			return "Unlock Door" if game_ref.small_keys > 0 else "Needs a Small Key"
		return "Sealed"

	func use(_by: Node = null) -> bool:
		if is_open:
			return false
		if lock_kind == "big_key":
			if not game_ref.has_big_key:
				game_ref.notify("The Master's Door needs the Big Key!")
				return false
			open_door()
			return true
		if lock_kind == "small_key":
			if game_ref.small_keys <= 0:
				game_ref.notify("Locked! Find a Small Key.")
				return false
			game_ref.small_keys -= 1
			open_door()
			return true
		return false

	func open_door() -> void:
		if is_open:
			return
		is_open = true
		col_body.collision_layer = 0
		remove_from_group("use")
		Yard.forget(self)
		if lock_kind in ["small_key", "big_key"]:
			Yard.did("unlock")
			Yard.did("come back with it")
		if emblem_node:
			emblem_node.queue_free()
			emblem_node = null
		Marks.burst(get_parent(), global_position + Vector3(0, high * 0.5, 0), "stars", 1.5, Color(1.0, 0.88, 0.4))
		unlocked.emit(self)

	func _physics_process(d: float) -> void:
		if is_open and part < 1.0:
			part = minf(1.0, part + d * 1.8)
			if Marks.seen and leaf_l and leaf_r:
				var e := part * part * (3.0 - 2.0 * part)
				var shift := wide * 0.48 * e
				leaf_l.position.x = -wide * 0.25 - shift
				leaf_r.position.x = wide * 0.25 + shift


# ---- Great Sluice Lever (Raises/Lowers Temple Water!) ---------------------------------------------------------------
class SluiceLever extends Node3D:
	signal pulled(lever, target_water)

	var label_name := "Drain Sluice"
	var level_a := 0  # Primary water level this lever toggles to
	var level_b := 1  # Secondary water level if already at level_a
	var reach := 2.4
	var arm_node: Node3D
	var wheel_node: Node3D
	var crystal_mesh: MeshInstance3D
	var game_ref: Node
	var anim_angle := 0.5
	var target_angle := 0.5
	var cooldown := 0.0

	func setup(game_: Node, name_: String, at: Vector3, yaw_: float, la: int, lb: int) -> void:
		game_ref = game_
		label_name = name_
		level_a = la
		level_b = lb
		position = at
		rotation.y = yaw_
		add_to_group("use")
		_build()
		Yard.thing(self, label_name, {"use": true, "good": true, "size": Vector3(1.4, 2.2, 1.4)})

	func _build() -> void:
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		cs.shape = BoxShape3D.new()
		cs.shape.size = Vector3(1.2, 1.1, 1.0)
		cs.position.y = 0.55
		sb.add_child(cs)
		add_child(sb)
		if not Marks.seen:
			return

		# Grand bronze & stone water-sluice dais
		var m := Make.new()
		m.color = Color("5a626c")
		m.box("stone", Vector3(0, 0.2, 0), Vector3(1.6, 0.4, 1.4), 0.06)
		m.color = Color("444b54")
		m.box("stone", Vector3(0, 0.65, 0), Vector3(1.1, 0.65, 0.9), 0.05)
		m.color = Color("c89d42")
		m.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 0.72, -0.46)), 0.24, 0.04, 16)
		add_child(m.node())

		# Great pivoting bronze lever arm with water crystal orb
		arm_node = Node3D.new()
		arm_node.position = Vector3(0, 0.95, 0)
		var am := Make.new()
		am.color = Color("b0883c")
		am.tube("gold", Vector3.ZERO, Vector3(0, 1.15, 0), 0.06, 10)
		am.box("gold", Vector3(0, 1.05, 0), Vector3(0.7, 0.1, 0.1), 0.02)
		arm_node.add_child(am.node())
		var cm := Make.new()
		cm.color = Color("35d8ff") if level_a == 2 else Color("3be898")
		cm.ball("glow", Vector3(0, 1.28, 0), 0.18)
		crystal_mesh = cm.node()
		arm_node.add_child(crystal_mesh)
		arm_node.rotation.x = anim_angle
		add_child(arm_node)

		# Side brass wheel
		wheel_node = Node3D.new()
		wheel_node.position = Vector3(0.65, 0.72, 0)
		var wm := Make.new()
		wm.color = Color("c89d42")
		wm.ring("gold", Transform3D(Basis(Vector3.BACK, PI * 0.5), Vector3.ZERO), 0.42, 0.045, 18)
		for i in 4:
			var a := PI * 0.25 * i
			wm.tube("gold", Vector3(0, -0.4 * cos(a), -0.4 * sin(a)), Vector3(0, 0.4 * cos(a), 0.4 * sin(a)), 0.025, 6)
		wheel_node.add_child(wm.node())
		add_child(wheel_node)

		var l := OmniLight3D.new()
		l.light_color = Color(0.28, 0.85, 1.0) if level_a == 2 else Color(0.32, 0.95, 0.68)
		l.light_energy = 2.4
		l.omni_range = 6.5
		l.position = Vector3(0, 2.0, -0.4)
		add_child(l)

	func stand() -> Vector3:
		return global_transform * Vector3(0, 0, -1.2)

	func hint() -> String:
		var nxt := level_b if game_ref.water_level == level_a else level_a
		var names := ["LOW (Drain)", "MID", "HIGH (Flood)"]
		return "Pull Sluice -> Water " + names[nxt]

	func use(_by: Node = null) -> bool:
		if cooldown > 0.0:
			return false
		cooldown = 1.0
		var nxt := level_b if game_ref.water_level == level_a else level_a
		target_angle = -target_angle
		Yard.did("lever")
		Marks.burst(get_parent(), global_position + Vector3(0, 1.6, 0), "splash", 1.8, Color(0.4, 0.88, 1.0))
		pulled.emit(self, nxt)
		return true

	func take_hit(_share := 0.0, _from = null, _why := "", _push := 0.0) -> bool:
		return use(Yard.me)

	func _physics_process(d: float) -> void:
		if cooldown > 0.0:
			cooldown -= d
		if Marks.seen and arm_node:
			anim_angle = move_toward(anim_angle, target_angle, d * 3.5)
			arm_node.rotation.x = anim_angle
			if wheel_node and absf(anim_angle - target_angle) > 0.02:
				wheel_node.rotation.x += d * 4.5


# ---- Tool Barriers (All 5 Tool-Specific Obstacles!) ------------------------------------------------------------------
class ToolBarrier extends Node3D:
	signal opened(barrier)

	var tool_kind := "bombs"  # bombs, grappling_hook, lantern, iron_boots, boomerang
	var is_open := false
	var dir_vec := Vector3(1, 0, 0)  # Direction pointing from near side to far side
	var blocker: StaticBody3D
	var visual_node: Node3D
	var target_pos := Vector3.ZERO  # Exact world position for grapple anchor / crystal switch / floor plate / cracked wall
	var near_stand := Vector3.ZERO  # Ideal spot on near side to use tool
	var far_land := Vector3.ZERO  # Landing spot on far side (for grapple!)
	var basin_zone: Area3D
	var water_mesh: MeshInstance3D
	var bridge_body: StaticBody3D
	var bridge_vis: Node3D
	var plate_glow: MeshInstance3D
	var game_ref: Node
	var iron_hold := 0.0

	func setup(game_: Node, kind_: String, center_: Vector3, dir_: Vector3) -> void:
		game_ref = game_
		tool_kind = kind_
		dir_vec = Vector3(dir_.x, 0, dir_.z).normalized()
		position = center_
		rotation.y = atan2(-dir_vec.x, -dir_vec.z)
		near_stand = center_ - dir_vec * 2.5
		far_land = center_ + dir_vec * 2.8
		target_pos = center_ + Vector3(0, 1.2, 0)
		_build()
		Yard.thing(self, _title(), {"use": true, "size": Vector3(4.0, 3.0, 2.0)})

	func _title() -> String:
		match tool_kind:
			"bombs": return "Cracked Stone Wall"
			"grappling_hook": return "Grapple Chasm"
			"lantern": return "Kelp & Brazier Seal"
			"iron_boots": return "Flooded Anchor Seal"
			"boomerang": return "Barred Crystal Gate"
		return "Sealed Barrier"

	func _build() -> void:
		# Solid partition across the 7.4m wide barrier room
		blocker = StaticBody3D.new()
		blocker.collision_layer = 1
		var cs := CollisionShape3D.new()
		cs.shape = BoxShape3D.new()
		cs.shape.size = Vector3(7.6, 4.4, 0.9)
		cs.position.y = 2.2
		blocker.add_child(cs)
		add_child(blocker)

		visual_node = Node3D.new()
		add_child(visual_node)

		match tool_kind:
			"bombs":
				target_pos = position + Vector3(0, 1.3, 0)
				near_stand = position - dir_vec * 2.3
				if Marks.seen:
					var m := Make.new()
					m.color = Color("7c776e")
					for y in 6:
						for x in 8:
							var ox := -3.1 + x * 0.88 + (0.25 if y % 2 else 0.0)
							m.color = Color("767168").darkened(0.06 * ((x + y) % 3))
							m.box("stone", Vector3(ox, 0.38 + y * 0.72, 0), Vector3(0.84, 0.68, 0.85), 0.05)
					# Prominent glowing orange-black fissures so players immediately recognize bombable wall!
					m.color = Color("161210")
					for z in [-0.46, 0.46]:
						var pts := [Vector3(-0.3, 3.6, z), Vector3(0.25, 2.7, z), Vector3(-0.4, 1.9, z), Vector3(0.35, 1.1, z), Vector3(-0.15, 0.2, z)]
						for i in pts.size() - 1:
							m.tube("paint", pts[i], pts[i + 1], 0.075, 6)
							m.tube("paint", pts[i], pts[i] + Vector3(0.75 * (1 if i % 2 else -1), -0.3, 0), 0.04, 5)
					m.color = Color("ff7b29")
					for z in [-0.47, 0.47]:
						m.ball("glow", Vector3(-0.1, 1.9, z), 0.12)
						m.ball("glow", Vector3(0.25, 2.6, z), 0.09)
					visual_node.add_child(m.node())

			"grappling_hook":
				# Deep water-filled chasm divider + tall gleaming golden Grapple Post on far side!
				target_pos = position + dir_vec * 2.4 + Vector3(0, 2.2, 0)
				near_stand = position - dir_vec * 2.6
				far_land = position + dir_vec * 2.5
				if Marks.seen:
					var m := Make.new()
					# Broken stone balustrade blocking walk across the middle
					m.color = Color("3a424c")
					m.box("stone", Vector3(0, 0.35, 0), Vector3(7.6, 0.7, 1.8), 0.06)
					# Glowing turquoise chasm abyss strip in the middle
					m.color = Color("0c2c38")
					m.box("paint", Vector3(0, 0.72, 0), Vector3(7.4, 0.08, 1.5), 0.01)
					# Iron spikes/posts across the chasm gap so it reads unmistakably as unwalkable
					m.color = Color("6b727d")
					for i in 7:
						m.tube("metal", Vector3(-3.0 + i * 1.0, 0.7, 0), Vector3(-3.0 + i * 1.0, 2.4, 0), 0.06, 8)
					visual_node.add_child(m.node())

					# Tall gleaming Golden Grapple Anchor Post on the far side (-z in local space!)
					var pm := Make.new()
					pm.color = Color("726d65")
					pm.box("stone", Vector3(0, 1.1, -2.4), Vector3(0.75, 2.2, 0.75), 0.06)
					pm.color = Color("f7c531")
					pm.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 2.2, -2.0)), 0.42, 0.08, 20)
					pm.color = Color("ffe87a")
					pm.ball("glow", Vector3(0, 2.2, -2.0), 0.16)
					add_child(pm.node())
					var l := OmniLight3D.new()
					l.light_color = Color(1.0, 0.88, 0.35)
					l.light_energy = 2.4
					l.omni_range = 6.0
					l.position = Vector3(0, 2.4, -2.0)
					add_child(l)

			"lantern":
				# Thick matted sea-kelp web + twin unlit stone braziers
				target_pos = position + Vector3(0, 1.4, 0)
				near_stand = position - dir_vec * 2.2
				if Marks.seen:
					var m := Make.new()
					m.color = Color("2d5234")
					for i in 12:
						var x := -3.0 + i * 0.55
						m.tube("cloth", Vector3(x, 0.0, 0.1 * sin(i)), Vector3(x + 0.35 * sin(i * 1.7), 4.2, -0.1 * cos(i)), 0.14, 7)
					for j in 5:
						m.tube("cloth", Vector3(-3.4, 0.5 + j * 0.75, 0.18), Vector3(3.4, 0.7 + j * 0.75, -0.18), 0.11, 7)
					# Twin cold stone braziers in front of the kelp barrier
					for s in [-1.4, 1.4]:
						m.color = Color("6b665d")
						m.turned("stone", Vector3(s, 0, 1.0), [[0.35, 0], [0.22, 0.5], [0.42, 0.95], [0.36, 1.1]], 10)
						m.color = Color("ff8c28")
						m.ball("glow", Vector3(s, 1.15, 1.0), 0.08)
					visual_node.add_child(m.node())

			"iron_boots":
				# Flooded current basin right in front of an iron gate + Heavy Submerged Anchor Switch!
				# Player equips Iron Boots to sink/weigh down the glowing cyan Anchor Pad in the rushing water!
				target_pos = position - dir_vec * 1.6 + Vector3(0, 0.15, 0)
				near_stand = position - dir_vec * 1.6
				# Local water + current zone pushing normal players back!
				basin_zone = Area3D.new()
				basin_zone.collision_layer = 16
				basin_zone.collision_mask = 0
				basin_zone.monitoring = false
				basin_zone.add_to_group("zone")
				var zcs := CollisionShape3D.new()
				zcs.shape = BoxShape3D.new()
				zcs.shape.size = Vector3(7.0, 1.4, 3.0)
				basin_zone.add_child(zcs)
				basin_zone.position = Vector3(0, 0.7, 1.8)
				basin_zone.set_meta("kind", "water")
				basin_zone.set_meta("top", position.y + 1.35)
				basin_zone.set_meta("push", Vector3.ZERO)  # Custom current handled in _physics_process so Iron Boots resists it!
				basin_zone.set_meta("hurt", 0.0)
				add_child(basin_zone)

				if Marks.seen:
					# Iron portcullis gate
					var m := Make.new()
					m.color = Color("464d59")
					for i in 11:
						m.tube("metal", Vector3(-3.3 + i * 0.66, 0, 0), Vector3(-3.3 + i * 0.66, 4.3, 0), 0.075, 8)
					for y in [0.6, 2.0, 3.4]:
						m.box("metal", Vector3(0, y, 0), Vector3(7.2, 0.14, 0.18), 0.02)
					visual_node.add_child(m.node())

					# Heavy Anchor Floor Plate in front of the gate (+z in local space = near side!)
					var pm := Make.new()
					pm.color = Color("3a424d")
					pm.box("metal", Vector3(0, 0.08, 1.6), Vector3(1.6, 0.16, 1.6), 0.03)
					pm.color = Color("35d8ff")
					pm.ring("glow", Vector3(0, 0.18, 1.6), 0.62, 0.07, 20)
					plate_glow = pm.node()
					add_child(plate_glow)
					var pl_l := OmniLight3D.new()
					pl_l.light_color = Color(0.25, 0.9, 1.0)
					pl_l.light_energy = 2.4
					pl_l.omni_range = 5.5
					pl_l.position = Vector3(0, 0.8, 1.6)
					add_child(pl_l)

					# Shimmering rushing water surface over the basin
					var wm := MeshInstance3D.new()
					var pl := PlaneMesh.new()
					pl.size = Vector2(7.0, 3.0)
					wm.mesh = pl
					var sm := ShaderMaterial.new()
					sm.shader = preload("res://kit/place_water.gdshader")
					sm.set_shader_parameter("flow", Vector2(0.0, 2.4))
					sm.set_shader_parameter("shallow", Color(0.16, 0.55, 0.65))
					wm.material_override = sm
					wm.position = Vector3(0, 1.25, 1.8)
					add_child(wm)
					water_mesh = wm

			"boomerang":
				# Iron grate wall with a gleaming glowing Eye Crystal visible 3.2m behind the bars!
				target_pos = position + dir_vec * 3.0 + Vector3(0, 1.8, 0)
				near_stand = position - dir_vec * 2.2
				if Marks.seen:
					var m := Make.new()
					m.color = Color("4f5662")
					for i in 11:
						m.tube("metal", Vector3(-3.3 + i * 0.66, 0, 0), Vector3(-3.3 + i * 0.66, 4.3, 0), 0.065, 8)
					for y in [0.5, 2.2, 3.8]:
						m.box("metal", Vector3(0, y, 0), Vector3(7.2, 0.12, 0.16), 0.02)
					visual_node.add_child(m.node())

					# Glowing Eye Crystal Switch behind the bars (-z in local space)
					var cm := Make.new()
					cm.color = Color("6b665d")
					cm.box("stone", Vector3(0, 0.75, -3.0), Vector3(0.6, 1.5, 0.6), 0.05)
					cm.color = Color("35e8ff")
					cm.turned("glow", Vector3(0, 1.5, -3.0), [[0.0, 0.0], [0.34, 0.35], [0.0, 0.75]], 6)
					add_child(cm.node())
					var l := OmniLight3D.new()
					l.light_color = Color(0.25, 0.9, 1.0)
					l.light_energy = 2.6
					l.omni_range = 6.5
					l.position = Vector3(0, 2.0, -3.0)
					add_child(l)

	func _physics_process(d: float) -> void:
		if is_open or not is_instance_valid(Yard.me):
			return
		if tool_kind == "iron_boots":
			var lp := to_local(Yard.me.global_position)
			if absf(lp.x) < 3.4 and lp.z > 0.3 and lp.z < 3.3 and absf(lp.y) < 1.8:
				if game_ref.iron_boots_on:
					# Heavy enough to resist current and depress the Anchor Plate!
					if Vector2(lp.x, lp.z - 1.6).length() < 1.15:
						iron_hold += d
						if iron_hold >= 0.35:
							Yard.did("weigh down")
							open_barrier()
				else:
					# Strong rushing water current pushes unbooted player away from the gate!
					if "velocity" in Yard.me:
						Yard.me.velocity += -dir_vec * 14.0 * d

	func try_open(by_tool: String) -> bool:
		if is_open or by_tool != tool_kind:
			return false
		open_barrier()
		return true

	func open_barrier() -> void:
		if is_open:
			return
		is_open = true
		blocker.collision_layer = 0
		if basin_zone:
			basin_zone.queue_free()
			basin_zone = null
		if water_mesh:
			water_mesh.queue_free()
			water_mesh = null
		Yard.forget(self)
		Marks.burst(get_parent(), global_position + Vector3(0, 1.5, 0), "dust" if tool_kind == "bombs" else "magic", 2.0, Color(1.0, 0.85, 0.4))
		if Marks.seen and visual_node:
			var tw := create_tween()
			if tool_kind in ["bombs", "lantern"]:
				tw.tween_property(visual_node, "scale", Vector3.ONE * 0.02, 0.35)
				tw.tween_callback(visual_node.queue_free)
			else:
				tw.tween_property(visual_node, "position:y", 4.4, 0.55).set_trans(Tween.TRANS_QUAD)
				tw.tween_callback(visual_node.queue_free)
		opened.emit(self)


# ---- Active Tool Manager (handles player pressing Y [Tool 1] or ZR [Tool 2]!) ----------------------------------------
class ToolManager extends Node3D:
	var game: Node
	var hero: CharacterBody3D
	var cooldowns := [0.0, 0.0]
	var active_bombs := []
	var active_hook: Dictionary = {}  # {target, end_pos, t, line_mesh}
	var active_boom: Dictionary = {}  # {pos, start, out, t, node, hit_list}
	var lantern_timer := 0.0
	var lantern_vis: Node3D
	var boots_vis: Node3D

	func setup(game_: Node, hero_: CharacterBody3D) -> void:
		game = game_
		hero = hero_

	func _physics_process(d: float) -> void:
		for i in 2:
			if cooldowns[i] > 0.0:
				cooldowns[i] = maxf(0.0, cooldowns[i] - d)
		if not is_instance_valid(hero) or hero.mode in ["dead", "off"]:
			return

		# Check Tool 1 (Y) and Tool 2 (ZR)
		if Input.is_action_just_pressed("y") and game.has_tool1 and cooldowns[0] <= 0.0:
			use_tool(game.plan.tool1, 0)
		if Input.is_action_just_pressed("zr") and game.has_tool2 and cooldowns[1] <= 0.0:
			use_tool(game.plan.tool2, 1)

		_step_bombs(d)
		_step_hook(d)
		_step_boom(d)
		_step_lantern(d)
		_step_iron_boots(d)

	func use_tool(tool_name: String, slot: int) -> void:
		match tool_name:
			"bombs":
				cooldowns[slot] = 0.9
				_throw_bomb()
			"grappling_hook":
				cooldowns[slot] = 0.75
				_fire_hook()
			"lantern":
				cooldowns[slot] = 0.7
				_flare_lantern()
			"iron_boots":
				cooldowns[slot] = 0.35
				_toggle_iron_boots()
			"boomerang":
				cooldowns[slot] = 0.95
				_throw_boomerang()

	# -- 1. BOMBS --
	func _throw_bomb(aim_any_angle := false) -> void:
		var fwd: Vector3 = hero.forward()
		var from := hero.global_position + Vector3(0, 1.25, 0) + fwd * 0.45
		# Auto-aim toward nearby bomb barrier, shell foe, or boss!
		var aim_pos := from + fwd * 4.5
		var best_d := 12.5 if aim_any_angle else 8.5
		var min_dot := -1.1 if aim_any_angle else 0.15
		for b in game.barriers:
			if not b.is_open and b.tool_kind == "bombs":
				var dy: float = absf(b.target_pos.y - from.y)
				var d := hero.global_position.distance_to(b.target_pos)
				if dy < 2.6 and d < best_d and (d < 5.5 or (b.target_pos - hero.global_position).normalized().dot(fwd) > min_dot):
					best_d = d
					aim_pos = b.target_pos
					var tb := Vector3(aim_pos.x - hero.global_position.x, 0, aim_pos.z - hero.global_position.z)
					if tb.length() > 0.1:
						hero.face = atan2(-tb.x, -tb.z)
						from = hero.global_position + Vector3(0, 1.25, 0) + tb.normalized() * 0.45
		for f in get_tree().get_nodes_in_group(&"fighter"):
			if is_instance_valid(f) and not f.get("dead"):
				var dy: float = absf(f.global_position.y - hero.global_position.y)
				var d := hero.global_position.distance_to(f.global_position)
				var is_boss_or_shell: bool = (f == game.boss) or (f.get("tactic") == "shell_foe")
				var prefer: bool = (aim_any_angle and f.get("tactic") == "shell_foe") or (is_boss_or_shell and d < 7.5)
				if dy < 2.6 and d < best_d and (prefer or (f.global_position - hero.global_position).normalized().dot(fwd) > min_dot):
					best_d = d
					aim_pos = f.global_position + Vector3(0, 0.8, 0)
					if aim_any_angle or prefer:
						var to_f := Vector3(aim_pos.x - hero.global_position.x, 0, aim_pos.z - hero.global_position.z)
						if to_f.length() > 0.1:
							hero.face = atan2(-to_f.x, -to_f.z)
							from = hero.global_position + Vector3(0, 1.25, 0) + to_f.normalized() * 0.45
		var to := aim_pos - from
		var flat := Vector3(to.x, 0, to.z)
		var t_flight := clampf(flat.length() / 9.5, 0.25, 0.65)
		var vel := flat / t_flight + Vector3(0, to.y / t_flight + 0.5 * 20.0 * t_flight, 0)

		var node := Node3D.new()
		node.position = from
		add_child(node)
		if Marks.seen:
			var bm := Take.figure("bomb", Color("242833"))
			node.add_child(bm)
			var l := OmniLight3D.new()
			l.light_color = Color(1.0, 0.55, 0.18)
			l.light_energy = 1.8
			l.omni_range = 4.0
			l.position.y = 0.5
			node.add_child(l)
		active_bombs.append({"node": node, "vel": vel, "fuse": 0.95, "floor_y": hero.global_position.y})
		hero.look.act("throw", 0.3)

	func _step_bombs(d: float) -> void:
		var keep := []
		for b in active_bombs:
			b.fuse -= d
			b.vel.y -= 20.0 * d
			var nxt: Vector3 = b.node.position + b.vel * d
			if nxt.y < b.floor_y + 0.15:
				nxt.y = b.floor_y + 0.15
				b.vel.x *= 0.45
				b.vel.z *= 0.45
				b.vel.y = absf(b.vel.y) * 0.25
			b.node.position = nxt
			if b.fuse <= 0.0:
				_detonate_bomb(b.node.global_position)
				b.node.queue_free()
			else:
				keep.append(b)
		active_bombs = keep

	func _detonate_bomb(at: Vector3) -> void:
		var rad := 3.8
		Marks.burst(self, at + Vector3(0, 0.5, 0), "sparks", 2.4, Color(1.0, 0.55, 0.15))
		Marks.burst(self, at + Vector3(0, 0.4, 0), "smoke", 2.2)
		Marks.wave(self, at, rad, 0.45, Color(1.0, 0.48, 0.12), 0.7)
		if is_instance_valid(game.cam):
			game.cam.shake(0.45)
		for bar in game.barriers:
			if not bar.is_open and bar.tool_kind == "bombs" and absf(bar.target_pos.y - at.y) < 2.6 and bar.target_pos.distance_to(at) < rad + 1.4:
				Yard.did("blow up")
				bar.try_open("bombs")
		for f in get_tree().get_nodes_in_group(&"fighter"):
			if is_instance_valid(f) and not f.get("dead") and absf(f.global_position.y - at.y) < 2.8 and f.global_position.distance_to(at) < rad + 1.0:
				Yard.did("blow up")
				Yard.did("throw at")
				if f.has_method("hit_by_tool"):
					f.hit_by_tool("bombs", at)
				elif f.has_method("take_hit"):
					f.take_hit(0.75, at, "blown up by a bomb", 9.0)
		for p in get_tree().get_nodes_in_group(&"loose_prop"):
			if is_instance_valid(p) and p.global_position.distance_to(at) < rad + 1.2 and p.has_method("take_hit"):
				p.take_hit(0.5, at, "bomb", 10.0)

	# -- 2. GRAPPLING HOOK --
	func _fire_hook() -> void:
		if not active_hook.is_empty():
			return
		var fwd: Vector3 = hero.forward()
		var from := hero.global_position + Vector3(0, 1.25, 0)
		var best_target: Variant = null
		var best_pos := from + fwd * 11.0
		var best_kind := "miss"
		var best_score := 15.5

		# Check grapple barriers
		for bar in game.barriers:
			if not bar.is_open and bar.tool_kind == "grappling_hook":
				var to: Vector3 = bar.target_pos - from
				var dist := to.length()
				if absf(to.y) < 2.8 and dist < 14.0 and (dist < 7.5 or to.normalized().dot(fwd) > 0.25) and dist < best_score:
					best_score = dist
					best_target = bar
					best_pos = bar.target_pos
					best_kind = "barrier"

		# Check foes & boss!
		for f in get_tree().get_nodes_in_group(&"fighter"):
			if is_instance_valid(f) and not f.get("dead"):
				var tp: Vector3 = f.global_position + Vector3(0, 1.1, 0)
				var to := tp - from
				var dist := to.length()
				if absf(to.y) < 2.8 and dist < 14.0 and (dist < 9.5 or to.normalized().dot(fwd) > 0.3) and dist < best_score:
					best_score = dist
					best_target = f
					best_pos = tp
					best_kind = "foe"

		if best_kind == "barrier" and is_instance_valid(best_target):
			# Disable barrier blocker immediately so hero glides across the chasm without penetrating a solid box!
			best_target.blocker.collision_layer = 0
		if best_target != null:
			var flat_t := Vector3(best_pos.x - hero.global_position.x, 0, best_pos.z - hero.global_position.z)
			if flat_t.length() > 0.1:
				hero.face = atan2(-flat_t.x, -flat_t.z)
		var line := _make_beam_node(from, best_pos, Color("e6be4c"), 0.06) if Marks.seen else null
		if line:
			add_child(line)
		active_hook = {"kind": best_kind, "target": best_target, "start": hero.global_position, "end_pos": best_pos, "t": 0.0, "line": line}
		hero.look.act("throw", 0.35)

	func _step_hook(d: float) -> void:
		if active_hook.is_empty():
			return
		active_hook.t += d
		var k: float = clampf(active_hook.t / 0.45, 0.0, 1.0)
		if active_hook.kind == "barrier" and is_instance_valid(active_hook.target):
			var bar: ToolBarrier = active_hook.target
			var land := bar.far_land
			hero.global_position = active_hook.start.lerp(land, k)
			hero.velocity = Vector3.ZERO
			if k >= 1.0:
				bar.try_open("grappling_hook")
				_end_hook()
		elif active_hook.kind == "foe" and is_instance_valid(active_hook.target):
			if active_hook.t >= 0.22:
				var f = active_hook.target
				Marks.burst(self, f.global_position + Vector3(0, 1.2, 0), "sparks", 1.5, Color(1.0, 0.85, 0.3))
				if f.has_method("hit_by_tool"):
					f.hit_by_tool("grappling_hook", hero.global_position)
				elif f.has_method("stun"):
					f.stun(2.0)
				_end_hook()
		elif active_hook.t >= 0.28:
			_end_hook()

	func _end_hook() -> void:
		if active_hook.get("line") and is_instance_valid(active_hook.line):
			active_hook.line.queue_free()
		active_hook = {}

	# -- 3. LANTERN --
	func _flare_lantern() -> void:
		lantern_timer = 0.65
		var pos: Vector3 = hero.global_position + Vector3(0, 1.1, 0) + hero.forward() * 1.4
		Marks.burst(self, pos, "sparks", 1.8, Color(1.0, 0.65, 0.15))
		Marks.wave(self, hero.global_position + Vector3(0, 0.2, 0), 4.0, 0.4, Color(1.0, 0.6, 0.15), 0.5)
		if Marks.seen:
			if is_instance_valid(lantern_vis):
				lantern_vis.queue_free()
			lantern_vis = OmniLight3D.new()
			lantern_vis.light_color = Color(1.0, 0.72, 0.25)
			lantern_vis.light_energy = 5.0
			lantern_vis.omni_range = 9.0
			lantern_vis.position = pos
			add_child(lantern_vis)

		# Burn kelp barriers
		for bar in game.barriers:
			if not bar.is_open and bar.tool_kind == "lantern" and absf(bar.target_pos.y - hero.global_position.y) < 2.8 and bar.target_pos.distance_to(hero.global_position) < 4.8:
				Yard.did("burn")
				Yard.did("light")
				bar.try_open("lantern")

		# Light nearby unlit puzzle braziers!
		for puz in game.puzzles:
			if puz.has_method("lantern_flare"):
				puz.lantern_flare(hero.global_position)

		# Burn/expose foes & boss!
		for f in get_tree().get_nodes_in_group(&"fighter"):
			if is_instance_valid(f) and not f.get("dead") and f.global_position.distance_to(hero.global_position) < 5.0:
				Yard.did("burn")
				if f.has_method("hit_by_tool"):
					f.hit_by_tool("lantern", hero.global_position)
				elif f.has_method("burn"):
					f.burn(3.0)
		hero.look.act("use", 0.35)

	func _step_lantern(d: float) -> void:
		if lantern_timer > 0.0:
			lantern_timer -= d
			if is_instance_valid(lantern_vis):
				lantern_vis.position = hero.global_position + Vector3(0, 1.3, 0) + hero.forward() * 1.1
				lantern_vis.light_energy = 5.0 * (lantern_timer / 0.65)
			if lantern_timer <= 0.0 and is_instance_valid(lantern_vis):
				lantern_vis.queue_free()
				lantern_vis = null

	# -- 4. IRON BOOTS --
	func _toggle_iron_boots() -> void:
		game.iron_boots_on = not game.iron_boots_on
		if game.iron_boots_on:
			hero.s.run = 4.0
			hero.s.swim = 0.0  # Sink to underwater floor instead of floating!
			hero.s.jump = 0.9
			Marks.burst(self, hero.global_position + Vector3(0, 0.2, 0), "dust", 1.2, Color(0.55, 0.78, 0.95))
			if Marks.seen and not is_instance_valid(boots_vis):
				var m := Make.new()
				m.color = Color("4da8e8")
				m.ring("glow", Vector3(0, 0.14, 0), 0.44, 0.05, 18)
				boots_vis = m.node()
				hero.add_child(boots_vis)
		else:
			hero.s.run = 7.2
			hero.s.swim = 4.5
			hero.s.jump = 1.45
			if is_instance_valid(boots_vis):
				boots_vis.queue_free()
				boots_vis = null

	func _step_iron_boots(d: float) -> void:
		if not game.iron_boots_on:
			return
		# If currently in swim mode when toggled ON, drop cleanly back to ground/air so hero sinks!
		if hero.mode == "swim":
			hero.mode = "air"
		# Refresh breath generously with temple iron-boot air charm while sinking
		hero.breath = minf(1.0, hero.breath + d * 0.25)

	# -- 5. BOOMERANG --
	func _throw_boomerang() -> void:
		if not active_boom.is_empty():
			return
		var fwd: Vector3 = hero.forward()
		var from := hero.global_position + Vector3(0, 1.2, 0)
		var aim_dir := fwd
		var best_d := 15.0
		for bar in game.barriers:
			if not bar.is_open and bar.tool_kind == "boomerang":
				var to: Vector3 = bar.target_pos - from
				if absf(to.y) < 2.5 and to.length() > 0.1 and to.length() < best_d and (to.length() < 8.5 or to.normalized().dot(fwd) > 0.2):
					best_d = to.length()
					aim_dir = to.normalized()
		for f in get_tree().get_nodes_in_group(&"fighter"):
			if is_instance_valid(f) and not f.get("dead"):
				var tp: Vector3 = f.global_position + Vector3(0, 1.1, 0)
				var to := tp - from
				if absf(to.y) < 2.6 and to.length() > 0.1 and to.length() < best_d and (to.length() < 10.5 or to.normalized().dot(fwd) > 0.25):
					best_d = to.length()
					aim_dir = to.normalized()
		var node: Node3D = null
		if Marks.seen:
			var m := Make.new()
			m.color = Color("f2c037")
			m.box("gold", Vector3(-0.22, 0, -0.14), Vector3(0.5, 0.06, 0.14), 0.02)
			m.box("gold", Vector3(0.22, 0, -0.14), Vector3(0.5, 0.06, 0.14), 0.02)
			m.color = Color("35e8ff")
			m.ball("glow", Vector3(0, 0, -0.22), 0.09)
			node = m.node()
			node.position = from
			add_child(node)
		active_boom = {"pos": from, "dir": aim_dir, "t": 0.0, "node": node, "hit": []}
		hero.look.act("throw", 0.3)

	func _step_boom(d: float) -> void:
		if active_boom.is_empty():
			return
		active_boom.t += d
		var out_t := 0.48
		if active_boom.t <= out_t:
			active_boom.pos += active_boom.dir * 23.0 * d
		else:
			var back_to := hero.global_position + Vector3(0, 1.2, 0)
			var to_h: Vector3 = back_to - active_boom.pos
			if to_h.length() < 1.1 or active_boom.t > 1.25:
				if active_boom.node and is_instance_valid(active_boom.node):
					active_boom.node.queue_free()
				active_boom = {}
				return
			active_boom.pos += to_h.normalized() * 26.0 * d
		if active_boom.node and is_instance_valid(active_boom.node):
			active_boom.node.position = active_boom.pos
			active_boom.node.rotation.y += d * 24.0
		var bp: Vector3 = active_boom.pos
		for bar in game.barriers:
			if not bar.is_open and bar.tool_kind == "boomerang" and absf(bar.target_pos.y - bp.y) < 2.2 and bar.target_pos.distance_to(bp) < 1.9:
				bar.try_open("boomerang")
		for f in get_tree().get_nodes_in_group(&"fighter"):
			if is_instance_valid(f) and not f.get("dead") and f not in active_boom.hit:
				if (f.global_position + Vector3(0, 1.0, 0)).distance_to(bp) < 1.8:
					active_boom.hit.append(f)
					Yard.did("throw at")
					Marks.burst(self, bp, "sparks", 1.3, Color(0.35, 0.9, 1.0))
					if f.has_method("hit_by_tool"):
						f.hit_by_tool("boomerang", bp)
					elif f.has_method("stun"):
						f.stun(2.4)

	static func _make_beam_node(a: Vector3, b: Vector3, col: Color, rad: float) -> Node3D:
		var m := Make.new()
		m.color = col
		m.tube("gold", a, b, rad, 8)
		return m.node()


# ---- Regenerating Temple Bomb Pod (for Shell Foe rooms when Bombs aren't drawn!) -------------------------------------
class BombPod extends Node3D:
	var ready_now := true
	var respawn := 0.0
	var reach := 1.8
	var fig: Node3D
	var game_ref: Node

	func setup(game_: Node, at: Vector3) -> void:
		game_ref = game_
		position = at
		add_to_group("use")
		if Marks.seen:
			var m := Make.new()
			m.color = Color("34583c")
			m.turned("stone", Vector3.ZERO, [[0.45, 0], [0.55, 0.25], [0.35, 0.35]], 10)
			add_child(m.node())
			fig = Take.figure("bomb", Color("262c3a"))
			fig.position.y = 0.35
			add_child(fig)
			var l := OmniLight3D.new()
			l.light_color = Color(1.0, 0.55, 0.2)
			l.light_energy = 1.4
			l.omni_range = 3.5
			l.position.y = 0.8
			add_child(l)

	func hint() -> String:
		return "Throw Bomb Pod" if ready_now else "Regrowing..."

	func use(_by: Node = null) -> bool:
		if not ready_now:
			return false
		ready_now = false
		respawn = 3.5
		if fig:
			fig.visible = false
		Yard.did("take")
		Yard.did("throw")
		game_ref.tool_mgr._throw_bomb(true)
		return true

	func _physics_process(d: float) -> void:
		if not ready_now:
			respawn -= d
			if respawn <= 0.0:
				ready_now = true
				if fig:
					fig.visible = true
