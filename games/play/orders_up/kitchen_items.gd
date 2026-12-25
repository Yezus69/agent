extends RefCounted
## Physical carryable items (FoodItem: RigidBody3D) and interactive kitchen stations (Station: StaticBody3D / AnimatableBody3D).

const Recipes := preload("res://play/orders_up/recipes.gd")
const Marks := preload("res://kit/marks.gd")


## A physical loose object in the kitchen: raw/chopped/cooked/burnt ingredient, clean/dirty/plated dish, extinguisher, or rubbish bag.
class KitchenItem extends RigidBody3D:
	var seen := DisplayServer.get_name() != "headless"
	var game: Node
	var kind := "food"  # "food", "plate", "dirty_plate", "extinguisher", "rubbish"
	var ing_id := ""
	var state := "raw"  # "raw", "chopped", "cooked", "burnt"
	var plated_tokens := []  # for kind == "plate"
	var dish_id := ""  # non-empty when plate holds a completed recipe!
	var dish_name := ""
	var station: Node = null  # station currently holding this item (null when free or carried)
	var holder: Node = null  # hero or rat holding it
	var was_thrown := false
	var throw_age := 0.0
	var home_pos := Vector3.ZERO
	var visual: Node3D
	var glow_ring: MeshInstance3D

	func setup(g: Node, item_kind: String, ingredient := "", item_state := "raw", at := Vector3.ZERO) -> void:
		game = g
		kind = item_kind
		ing_id = ingredient
		state = item_state
		home_pos = at
		position = at
		collision_layer = 8
		collision_mask = 1 | 8
		mass = 6.0 if kind == "rubbish" else 4.0 if kind == "extinguisher" else 1.2
		linear_damp = 1.6
		angular_damp = 4.0
		var col := CollisionShape3D.new()
		var box := BoxShape3D.new()
		if kind == "extinguisher":
			box.size = Vector3(0.32, 0.62, 0.32)
			col.position.y = 0.31
		elif kind == "rubbish":
			box.size = Vector3(0.52, 0.52, 0.52)
			col.position.y = 0.26
			set_meta("heavy", true)
		elif kind in ["plate", "dirty_plate"]:
			box.size = Vector3(0.34, 0.14, 0.34)
			col.position.y = 0.07
		else:
			box.size = Vector3(0.28, 0.22, 0.28)
			col.position.y = 0.11
		col.shape = box
		add_child(col)
		add_to_group("carry")
		refresh_visual()
		Yard.thing(self, label_text(), {"good": kind in ["plate", "extinguisher"] or dish_id != "", "use": true, "size": box.size})

	func label_text() -> String:
		match kind:
			"extinguisher": return "fire extinguisher"
			"rubbish": return "rubbish bag"
			"dirty_plate": return "dirty plate"
			"plate":
				if dish_id != "":
					return dish_name.to_lower()
				if plated_tokens.size() > 0:
					return "partial plate"
				return "clean plate"
			_:
				var info := Recipes.ingredient_info(ing_id)
				return "%s %s" % [state, info.label.to_lower()] if state != "raw" else info.label.to_lower()

	func token() -> String:
		return Recipes.token_of(ing_id, state) if kind == "food" else ""

	func is_burnt() -> bool:
		return state == "burnt"

	func set_on_station(st: Node, world_pos: Vector3) -> void:
		station = st
		holder = null
		was_thrown = false
		freeze = true
		collision_layer = 0
		collision_mask = 0
		# Keep extinguisher in "carry" even when docked so pressing X always grabs it cleanly!
		if kind != "extinguisher":
			remove_from_group("carry")
		global_transform = Transform3D(Basis.IDENTITY, world_pos)
		set_physics_process(false)

	func release_to_world(world_pos: Vector3, vel := Vector3.ZERO) -> void:
		station = null
		holder = null
		freeze = false
		sleeping = false
		collision_layer = 8
		collision_mask = 1 | 8
		add_to_group("carry")
		global_transform = Transform3D(Basis.IDENTITY, world_pos)
		linear_velocity = vel
		angular_velocity = Vector3.ZERO
		set_physics_process(true)

	func picked(by: Node) -> void:
		if is_instance_valid(station) and station.has_method("on_item_taken"):
			station.on_item_taken(self)
		station = null
		holder = by
		was_thrown = false
		set_physics_process(false)
		if by == Yard.me:
			Yard.did("take")

	func dropped(by: Node = null) -> void:
		holder = null
		set_physics_process(true)
		if by == Yard.me and kind == "plate" and dish_id == "" and plated_tokens.is_empty():
			# Soft put-down never breaks
			pass
		if not was_thrown:
			_try_snap_nearby()

	func thrown(by: Node, _v: Vector3) -> void:
		holder = null
		was_thrown = true
		throw_age = 0.0
		set_physics_process(true)
		if by == Yard.me:
			game.on_item_thrown(self)

	func _physics_process(d: float) -> void:
		if freeze or is_instance_valid(station) or is_instance_valid(holder):
			return
		# Safety net: never let a carried tool/plate fall out of bounds
		if global_position.y < -6.0:
			if kind == "extinguisher":
				game.redock_extinguisher(self)
			elif kind == "rubbish":
				release_to_world(home_pos + Vector3(0, 0.3, 0))
			else:
				Yard.forget(self)
				queue_free()
			return
		if was_thrown:
			throw_age += d
			# Check bonking a rat in midair
			for rat in game.rats:
				if is_instance_valid(rat) and not rat.dead and rat.global_position.distance_to(global_position) < 0.95:
					if rat.take_hit(1.0, self, "hit by thrown item", 6.0):
						Yard.did("throw at")
						Marks.burst(game, global_position, "stars", 0.9)
					was_thrown = false
					break
			# Check landing near an accepting station (throw-to-counter / throw-to-dumpster!)
			if throw_age > 0.12 and _try_snap_nearby():
				was_thrown = false
				return
			# Plate thrown hard onto the floor breaks!
			if throw_age > 0.25 and linear_velocity.length() < 1.8 and global_position.y < game.floor_height_at(global_position) + 0.35:
				was_thrown = false
				if kind in ["plate", "dirty_plate"] and dish_id == "":
					Yard.did("break")
					Marks.burst(game, global_position + Vector3(0, 0.1, 0), "dust", 0.8, Color(0.95, 0.95, 0.98))
					game.on_plate_broken(self)
					return
			if throw_age > 2.2:
				was_thrown = false

	func _try_snap_nearby() -> bool:
		var best: Node = null
		var best_d := 1.15
		for st in game.stations:
			if not is_instance_valid(st):
				continue
			var top: Vector3 = st.slot_world_pos()
			var d := Vector2(global_position.x - top.x, global_position.z - top.z).length()
			if d < best_d and absf(global_position.y - top.y) < 1.35 and st.can_accept_thrown(self):
				best_d = d
				best = st
		if best:
			return best.take(null, self)
		return false

	func add_to_plate(tok: String, theme: Dictionary) -> bool:
		if kind != "plate" or dish_id != "":
			return false
		var matches := Recipes.matching_recipes(theme, "plate", plated_tokens, tok)
		if matches.is_empty():
			return false
		plated_tokens.append(tok)
		var comp := Recipes.completed_recipe(theme, "plate", plated_tokens)
		if not comp.is_empty():
			dish_id = comp.id
			dish_name = comp.name
			Yard.did("prepare")
		refresh_visual()
		return true

	func fill_with_cooked_dish(rec: Dictionary) -> void:
		kind = "plate"
		plated_tokens = rec.needs.duplicate()
		dish_id = rec.id
		dish_name = rec.name
		state = "cooked"
		Yard.did("prepare")
		refresh_visual()

	func refresh_visual() -> void:
		if visual and is_instance_valid(visual):
			visual.queue_free()
			visual = null
		if not seen:
			return
		var v := Node3D.new()
		match kind:
			"extinguisher":
				v.add_child(Lib.make("industrial_infrastructure/korean_fire_extinguisher_01", 0.62))
			"rubbish":
				v.add_child(Lib.make("zombieapocalypsekit/trash_bag", 0.56))
			"dirty_plate":
				var dp := Lib.make("restaurant_bits/plate_dirty", 0.05)
				dp.scale = Vector3.ONE * 1.25
				v.add_child(dp)
			"plate":
				if dish_id != "":
					var rec: Dictionary = game.recipe_by_id(dish_id)
					var dv := Recipes.build_dish_visual(rec.get("dish_model", "restaurant_bits/food_dinner"))
					dv.scale = Vector3.ONE * 1.35
					v.add_child(dv)
				else:
					var p := Lib.make("restaurant_bits/plate", 0.045)
					p.scale = Vector3.ONE * 1.25
					v.add_child(p)
					for idx in plated_tokens.size():
						var parts := Recipes.split_token(plated_tokens[idx])
						var info := Recipes.ingredient_info(parts[0])
						var m_id: String = info.models.get(parts[1], info.models.raw)
						var t_h: float = info.tall.get(parts[1], 0.14)
						var piece := Lib.make(m_id, t_h)
						piece.position = Vector3((idx - 0.5 * (plated_tokens.size() - 1)) * 0.1, 0.045 + idx * 0.03, 0.0)
						v.add_child(piece)
			_:
				var info := Recipes.ingredient_info(ing_id)
				var m_id: String = info.models.get(state, info.models.raw)
				var t_h: float = info.tall.get(state, 0.18)
				var piece := Lib.make(m_id, t_h * 1.25)
				v.add_child(piece)
				if state == "burnt":
					var mat := StandardMaterial3D.new()
					mat.albedo_color = Color(0.14, 0.12, 0.12)
					mat.roughness = 0.95
					for m in piece.find_children("*", "MeshInstance3D", true, false):
						m.material_override = mat
		visual = v
		for m in visual.find_children("*", "GeometryInstance3D", true, false):
			m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(visual)


## Interactive kitchen furniture / station. Supports crates, chopping boards, frying pans, boiling pots,
## ovens, sinks, dish racks, serving tables, trash bins, dumpsters, extinguisher racks, breaker boxes,
## espresso heal stations, sliding counters, and counter levers.
class Station extends Node3D:
	var seen := DisplayServer.get_name() != "headless"
	var game: Node
	var kind := "counter"
	var label := ""
	var ing_id := ""  # for crates / reserve_cabinet
	var table_id := -1  # 0..3 for dining tables
	var is_critic_table := false
	var table_color := Color.WHITE
	var reach := 1.95
	var top_y := 0.92
	var body: PhysicsBody3D
	var visual: Node3D

	# Station state
	var item: KitchenItem = null  # single item sitting on counter / chop board / fry pan / rack
	var pot_tokens := []  # for stove_boil / oven multi-ingredient recipes
	var pot_dish := {}  # completed recipe waiting in pot/oven to be scooped!
	var pot_burnt := false
	var clean_plates := 0  # for dish_rack
	var dirty_plates := 0  # for sink / dirty_return
	var waste_level := 0.0  # for trash_bin (0..1 -> spawns rubbish bag)
	var active_rubbish: KitchenItem = null
	var progress := 0.0  # 0..1 for chop / cook / wash
	var burn_timer := 0.0  # seconds past cooked before burning & fire!
	var work_hold := 0.0  # grace window so both holding X and 5 Hz teacher taps advance smoothly!
	var stir_boost := 0.0
	var heal_cool := 0.0
	var on_fire := false
	var fire_hp := 0.0  # 0..1
	var fire_spread_t := 0.0
	var fire_node: Node3D
	var fire_light: OmniLight3D
	var smoke_t := 0.0
	var foam_t := 0.0
	var powered := true

	# Sliding counter motion
	var slide_origin := Vector3.ZERO
	var slide_target := Vector3.ZERO
	var slide_speed := 1.4
	var slide_t := 0.0
	var slide_paused := false

	# Visual indicators (sleek single 3D progress bar instead of 10 spheres!)
	var ring_bar: Node3D
	var ring_fill: MeshInstance3D
	var badge_label: Label3D
	var oven_glow: OmniLight3D
	var pot_visual: Node3D
	var stack_visual: Node3D
	var breaker_lamp: MeshInstance3D
	var diner_actor: Node3D
	var smoke_warn_node: Node3D

	static func default_top_y(st_kind: String) -> float:
		match st_kind:
			"crate": return 0.98
			"chop_board": return 0.95
			"stove_fry": return 0.96
			"stove_boil": return 1.15
			"oven": return 1.00
			"table": return 0.81
			"trash_bin": return 0.98
			"dumpster": return 1.10
			"extinguisher_rack": return 0.14
			"espresso": return 0.94
			_: return 0.92

	func setup(g: Node, st_kind: String, at: Vector3, yaw: float, opts := {}) -> void:
		game = g
		kind = st_kind
		position = at
		rotation.y = yaw
		ing_id = opts.get("ing", "")
		table_id = opts.get("table_id", -1)
		is_critic_table = opts.get("critic", false)
		table_color = opts.get("color", Color.WHITE)
		label = opts.get("label", st_kind.replace("_", " "))
		# Deterministic top_y BEFORE any visual-only checks (keeps drawn game & headless twin 100% identical!)
		top_y = opts.get("top_y", default_top_y(st_kind))
		reach = opts.get("reach", 2.0)
		add_to_group("use")
		add_to_group("usable")

		var moves := kind == "sliding_counter"
		if moves:
			var ab := AnimatableBody3D.new()
			ab.sync_to_physics = false
			body = ab
			slide_origin = at
			slide_target = opts.get("slide_to", at + Vector3(3.0, 0, 0))
			slide_speed = opts.get("slide_speed", 1.35)
		else:
			body = StaticBody3D.new()
		body.collision_layer = 1
		body.collision_mask = 0
		var col := CollisionShape3D.new()
		var bsize: Vector3 = opts.get("col_size", _default_col_size())
		var box := BoxShape3D.new()
		box.size = bsize
		col.shape = box
		col.position.y = bsize.y * 0.5
		body.add_child(col)
		add_child(body)

		_build_visual(opts)
		if kind == "dish_rack":
			clean_plates = opts.get("plates", 4)
			_refresh_stack()
		if kind == "extinguisher_rack":
			_spawn_initial_ext()
		if kind not in ["sliding_counter", "chop_board", "stove_fry", "stove_boil", "oven", "sink", "espresso"]:
			set_physics_process(false)

		var t_flags := {"use": true, "good": kind in ["table", "reserve_cabinet", "espresso", "dumpster", "breaker"], "size": bsize}
		Yard.thing(self, _thing_name(), t_flags)

	func _thing_name() -> String:
		match kind:
			"crate": return Recipes.ingredient_info(ing_id).label.to_lower() + " crate"
			"reserve_cabinet": return "pantry reserve"
			"table": return "critic table" if is_critic_table else "table %d" % (table_id + 1)
			"breaker": return "breaker box"
			"extinguisher_rack": return "extinguisher rack"
			"dumpster": return "dumpster"
			"trash_bin": return "trash bin"
			"chop_board": return "chopping board"
			"stove_fry": return "frying stove"
			"stove_boil": return "boiling pot"
			"oven": return "oven"
			"sink": return "kitchen sink"
			"dish_rack": return "plate rack"
			"espresso": return "espresso bar"
			"lever": return "counter switch"
			_: return label

	func _default_col_size() -> Vector3:
		match kind:
			"table": return Vector3(1.35, 0.78, 1.35)
			"dumpster": return Vector3(1.5, 1.3, 1.0)
			"trash_bin": return Vector3(0.75, 0.95, 0.75)
			"breaker": return Vector3(0.55, 1.2, 0.4)
			"extinguisher_rack": return Vector3(0.55, 0.7, 0.55)
			"reserve_cabinet": return Vector3(1.1, 1.8, 0.95)
			"lever": return Vector3(0.55, 0.9, 0.55)
			_: return Vector3(1.3, 0.9, 1.15)

	func slot_world_pos() -> Vector3:
		return global_position + Vector3(0, top_y, 0)

	## Walkable stand position directly in front of this station (in the open aisle, facing -z of station).
	func stand_pos() -> Vector3:
		var dist := 1.25 if kind == "table" else 1.12
		if kind == "dumpster":
			dist = 1.25
		elif kind in ["breaker", "extinguisher_rack", "lever"]:
			dist = 0.95
		return global_position - global_basis.z * dist

	func stand() -> Vector3:
		return stand_pos()

	func _build_visual(opts: Dictionary) -> void:
		if not seen:
			return
		var theme: Dictionary = game.theme
		visual = Node3D.new()
		add_child(visual)
		var counter_id: String = opts.get("model", theme.counter)
		var batched: bool = opts.get("batched", false)
		match kind:
			"counter", "sliding_counter":
				if not batched:
					visual.add_child(_fit_model(counter_id, Vector3(1.32, 0.9, 1.15)))
				if kind == "sliding_counter":
					# Hazard trim strip so player clearly recognizes it slides!
					var strip := MeshInstance3D.new()
					strip.mesh = BoxMesh.new()
					strip.mesh.size = Vector3(1.36, 0.08, 1.19)
					strip.position.y = 0.08
					var mat := StandardMaterial3D.new()
					mat.albedo_color = Color("f2b729")
					mat.emission_enabled = true
					mat.emission = Color("f2b729")
					mat.emission_energy_multiplier = 0.35
					strip.material_override = mat
					visual.add_child(strip)
			"crate":
				if not batched:
					visual.add_child(_fit_model(theme.counter_alt, Vector3(1.32, 0.62, 1.15)))
				var cr := Lib.make(Recipes.ingredient_info(ing_id).crate, 0.36)
				cr.position.y = 0.62
				visual.add_child(cr)
			"reserve_cabinet":
				if not batched:
					visual.add_child(_fit_model(theme.fridge, Vector3(1.12, 1.82, 0.95)))
				var gold_strip := MeshInstance3D.new()
				gold_strip.mesh = BoxMesh.new()
				gold_strip.mesh.size = Vector3(1.16, 0.14, 0.98)
				gold_strip.position.y = 1.84
				var gm := StandardMaterial3D.new()
				gm.albedo_color = Color("ffd24a")
				gm.emission_enabled = true
				gm.emission = Color("ffbf2e")
				gm.emission_energy_multiplier = 0.9
				gold_strip.material_override = gm
				visual.add_child(gold_strip)
				_make_badge("RESERVE: " + Recipes.ingredient_info(ing_id).short.to_upper(), Color("ffe052"), 2.25)
			"chop_board":
				if not batched:
					visual.add_child(_fit_model(theme.counter, Vector3(1.32, 0.9, 1.15)))
				var bd := Lib.make(theme.board, 0.06)
				bd.scale = Vector3.ONE * 1.45
				bd.position = Vector3(-0.08, 0.90, 0.0)
				visual.add_child(bd)
				var kn := Lib.make("restaurant_bits/knife", 0.32)
				kn.position = Vector3(0.36, 0.94, 0.06)
				kn.rotation = Vector3(PI * 0.5, 0.35, 0.0)
				visual.add_child(kn)
			"stove_fry":
				if not batched:
					visual.add_child(_fit_model(theme.stove, Vector3(1.32, 0.9, 1.15)))
				var pan := Lib.make("restaurant_bits/pan_b", 0.11)
				pan.scale = Vector3.ONE * 1.35
				pan.position = Vector3(0.0, 0.90, 0.02)
				visual.add_child(pan)
				_make_badge("FRY", Color("ff9e52"), 1.42)
			"stove_boil":
				if not batched:
					visual.add_child(_fit_model(theme.stove, Vector3(1.32, 0.9, 1.15)))
				var pot := Lib.make("restaurant_bits/pot_large", 0.32)
				pot.position = Vector3(0.0, 0.90, 0.0)
				visual.add_child(pot)
				_make_badge("BOIL", Color("66d2ff"), 1.56)
			"oven":
				if not batched:
					visual.add_child(_fit_model(theme.oven, Vector3(1.24, 0.98, 1.1)))
				oven_glow = OmniLight3D.new()
				oven_glow.light_color = Color("ff7b24")
				oven_glow.light_energy = 0.0
				oven_glow.omni_range = 3.2
				oven_glow.position = Vector3(0, 0.55, -0.68)
				visual.add_child(oven_glow)
				_make_badge("BAKE", Color("ffbe52"), 1.50)
			"sink":
				if not batched:
					visual.add_child(_fit_model(theme.sink, Vector3(1.32, 0.9, 1.15)))
				_make_badge("WASH", Color("5ad2ff"), 1.45)
			"dish_rack":
				if not batched:
					visual.add_child(_fit_model(theme.counter_alt, Vector3(1.32, 0.9, 1.15)))
				var rk := Lib.make("restaurant_bits/dishrack", 0.24)
				rk.position = Vector3(0.26, 0.90, 0.0)
				visual.add_child(rk)
				_make_badge("PLATES", Color("e8f4ff"), 1.42)
			"table":
				if not batched:
					visual.add_child(_fit_model(theme.table, Vector3(1.38, 0.78, 1.38)))
				var runner := MeshInstance3D.new()
				runner.mesh = BoxMesh.new()
				runner.mesh.size = Vector3(1.12, 0.025, 0.42)
				runner.position.y = 0.785
				var rmat := StandardMaterial3D.new()
				rmat.albedo_color = table_color
				if is_critic_table:
					rmat.emission_enabled = true
					rmat.emission = Color("ffca3a")
					rmat.emission_energy_multiplier = 0.45
				runner.material_override = rmat
				runner.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
				visual.add_child(runner)
				var title := "★ CRITIC ★" if is_critic_table else "TABLE %d" % (table_id + 1)
				_make_badge(title, Color("ffd84a") if is_critic_table else table_color.lightened(0.35), 2.05)
			"trash_bin":
				if not batched:
					visual.add_child(Lib.make("ultimatehomeinterior/trashcan_small1", 0.95))
				_make_badge("BIN", Color("c8d4dc"), 1.35)
			"dumpster":
				if not batched:
					visual.add_child(Lib.make("toonshootergamekit/trash_container_open", 1.35))
				_make_badge("DUMPSTER", Color("7ce068"), 1.95)
			"extinguisher_rack":
				var stand := MeshInstance3D.new()
				stand.mesh = BoxMesh.new()
				stand.mesh.size = Vector3(0.56, 0.14, 0.56)
				stand.position.y = 0.07
				var sm := StandardMaterial3D.new()
				sm.albedo_color = Color("d9342b")
				stand.material_override = sm
				visual.add_child(stand)
				_make_badge("FIRE EXT", Color("ff5c52"), 1.25)
			"breaker":
				var pb := Lib.make("industrial_infrastructure/power_box_01", 0.85)
				pb.position.y = 0.85
				visual.add_child(pb)
				breaker_lamp = MeshInstance3D.new()
				breaker_lamp.mesh = SphereMesh.new()
				breaker_lamp.mesh.radius = 0.10
				breaker_lamp.mesh.height = 0.20
				breaker_lamp.position = Vector3(0.0, 1.82, -0.12)
				visual.add_child(breaker_lamp)
				_update_breaker_lamp()
				_make_badge("BREAKER", Color("ffe04a"), 2.15)
			"espresso":
				if not batched:
					visual.add_child(_fit_model(theme.counter_dec, Vector3(1.15, 0.9, 1.05)))
				var jug := Lib.make("food_kitchen/jug_01", 0.34)
				jug.position = Vector3(0.0, 0.90, 0.0)
				visual.add_child(jug)
				_make_badge("ESPRESSO", Color("ff7a98"), 1.48)
			"lever":
				var lv := Lib.make("platformer/lever_wall_base_a_red", 0.65)
				lv.position.y = 0.5
				visual.add_child(lv)
				_make_badge("SWITCH", Color("ffd24a"), 1.42)

		# Sleek 2-mesh 3D progress bar for chop / cook / wash (1/5th the draw cost of 10 spheres!)
		if kind in ["chop_board", "stove_fry", "stove_boil", "oven", "sink"]:
			ring_bar = Node3D.new()
			ring_bar.position.y = top_y + 0.78
			ring_bar.visible = false
			add_child(ring_bar)
			var bg := MeshInstance3D.new()
			bg.mesh = BoxMesh.new()
			bg.mesh.size = Vector3(0.76, 0.13, 0.03)
			var bgm := StandardMaterial3D.new()
			bgm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
			bgm.albedo_color = Color(0.10, 0.10, 0.13, 0.92)
			bg.material_override = bgm
			bg.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			ring_bar.add_child(bg)
			ring_fill = MeshInstance3D.new()
			ring_fill.mesh = BoxMesh.new()
			ring_fill.mesh.size = Vector3(0.70, 0.09, 0.04)
			var fm := StandardMaterial3D.new()
			fm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
			fm.albedo_color = Color("5cf27a")
			ring_fill.material_override = fm
			ring_fill.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			ring_bar.add_child(ring_fill)

	func _fit_model(model_id: String, target_size: Vector3) -> Node3D:
		var m := Lib.make(model_id, target_size.y)
		var sz := Lib.size(m)
		if sz.x > 0.05 and sz.z > 0.05:
			var sx := clampf(target_size.x / sz.x, 0.55, 1.45)
			var sz_k := clampf(target_size.z / sz.z, 0.55, 1.45)
			m.scale = Vector3(sx, 1.0, sz_k)
		return m

	func _make_badge(text: String, col: Color, y: float) -> void:
		badge_label = Label3D.new()
		badge_label.text = text
		badge_label.font_size = 56
		badge_label.pixel_size = 0.0042
		badge_label.outline_size = 14
		badge_label.modulate = col
		badge_label.outline_modulate = Color(0.08, 0.06, 0.05, 0.95)
		badge_label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		badge_label.no_depth_test = false
		badge_label.position = Vector3(0, y, 0)
		if Lib.has_method("font"):
			badge_label.font = Lib.font("lilitaone")
		add_child(badge_label)

	func _spawn_initial_ext() -> void:
		if not is_instance_valid(self) or not is_inside_tree():
			return
		var ext := KitchenItem.new()
		game.add_child(ext)
		ext.setup(game, "extinguisher", "", "raw", slot_world_pos())
		ext.set_on_station(self, slot_world_pos())
		item = ext
		game.extinguisher = ext

	func _update_breaker_lamp() -> void:
		if not is_instance_valid(breaker_lamp):
			return
		var m := StandardMaterial3D.new()
		m.albedo_color = Color("44ff66") if powered else Color("ff3020")
		m.emission_enabled = true
		m.emission = m.albedo_color
		m.emission_energy_multiplier = 2.2 if not powered else 1.2
		breaker_lamp.material_override = m

	func set_powered(on: bool) -> void:
		powered = on
		_update_breaker_lamp()
		if badge_label and kind == "breaker":
			badge_label.text = "BREAKER OK" if on else "POWER OUT! [X]"
			badge_label.modulate = Color("76f588") if on else Color("ff4433")

	func _refresh_stack() -> void:
		if not seen:
			return
		if stack_visual and is_instance_valid(stack_visual):
			stack_visual.queue_free()
			stack_visual = null
		if kind == "dish_rack" and clean_plates > 0:
			stack_visual = Node3D.new()
			for i in mini(clean_plates, 5):
				var pl := Lib.make("restaurant_bits/plate", 0.04)
				pl.position = Vector3(-0.22, top_y + i * 0.045, 0.0)
				stack_visual.add_child(pl)
			add_child(stack_visual)
		elif kind == "sink" and dirty_plates > 0:
			stack_visual = Node3D.new()
			for i in mini(dirty_plates, 4):
				var dp := Lib.make("restaurant_bits/plate_dirty", 0.045)
				dp.position = Vector3(0.0, top_y + i * 0.045, 0.0)
				stack_visual.add_child(dp)
			add_child(stack_visual)
		if badge_label and kind == "dish_rack":
			badge_label.text = "PLATES (%d)" % clean_plates
		elif badge_label and kind == "sink":
			badge_label.text = "WASH (%d)" % dirty_plates if dirty_plates > 0 else "WASH"

	func _refresh_pot_visual() -> void:
		if not seen:
			return
		if pot_visual and is_instance_valid(pot_visual):
			pot_visual.queue_free()
			pot_visual = null
		if pot_tokens.is_empty() and pot_dish.is_empty():
			return
		pot_visual = Node3D.new()
		pot_visual.position = Vector3(0.0, top_y + 0.02, 0.0)
		if pot_burnt:
			var b := Lib.make("restaurant_bits/food_ingredient_burger_trash", 0.16)
			pot_visual.add_child(b)
		elif not pot_dish.is_empty():
			var dv := Recipes.build_dish_visual(pot_dish.dish_model)
			pot_visual.add_child(dv)
		else:
			for i in pot_tokens.size():
				var parts := Recipes.split_token(pot_tokens[i])
				var info := Recipes.ingredient_info(parts[0])
				var m_id: String = info.models.get(parts[1], info.models.raw)
				var piece := Lib.make(m_id, 0.15)
				piece.position = Vector3((i - 0.5 * (pot_tokens.size() - 1)) * 0.16, 0.0, 0.0)
				pot_visual.add_child(piece)
		add_child(pot_visual)

	func ignite() -> void:
		if on_fire:
			return
		on_fire = true
		fire_hp = 1.0
		fire_spread_t = 0.0
		set_physics_process(true)
		Yard.did("burn")
		if seen:
			fire_node = Marks.flame(self, 1.15)
			if fire_node:
				fire_node.position = Vector3(0, top_y, 0)
			fire_light = OmniLight3D.new()
			fire_light.light_color = Color("ff6e20")
			fire_light.light_energy = 2.8
			fire_light.omni_range = 6.5
			fire_light.position = Vector3(0, top_y + 0.7, 0)
			add_child(fire_light)
		game.on_fire_started(self)

	func spray_foam(amount: float) -> void:
		if not on_fire:
			return
		fire_hp = maxf(0.0, fire_hp - amount)
		foam_t += amount
		if seen and foam_t >= 0.14:
			foam_t = 0.0
			Marks.burst(game, slot_world_pos() + Vector3(0, 0.35, 0), "smoke", 0.75, Color(0.95, 0.98, 1.0))
		if fire_hp <= 0.0:
			extinguish()

	func extinguish() -> void:
		if not on_fire:
			return
		on_fire = false
		fire_hp = 0.0
		burn_timer = 0.0
		if fire_node and is_instance_valid(fire_node):
			fire_node.queue_free()
			fire_node = null
		if fire_light and is_instance_valid(fire_light):
			fire_light.queue_free()
			fire_light = null
		Marks.burst(game, slot_world_pos() + Vector3(0, 0.4, 0), "smoke", 1.1, Color(0.92, 0.96, 1.0))
		Yard.did("tool on obstacle")
		game.on_fire_extinguished(self)

	func on_item_taken(it: KitchenItem) -> void:
		if item == it:
			item = null
			progress = 0.0
			burn_timer = 0.0
			_update_ring(0.0, false)
		if active_rubbish == it:
			active_rubbish = null

	func can_accept_thrown(it: KitchenItem) -> bool:
		if on_fire:
			return false
		if kind == "dumpster" and it.kind == "rubbish":
			return true
		if kind == "trash_bin" and it.kind == "food":
			return true
		if kind in ["counter", "sliding_counter"] and item == null:
			return true
		if kind == "chop_board" and item == null and it.kind == "food" and it.state == "raw" and Recipes.ingredient_info(it.ing_id).needs_chop:
			return true
		if kind == "stove_fry" and item == null and it.kind == "food" and it.state == "raw" and Recipes.ingredient_info(it.ing_id).cook_mode == "fry":
			return true
		if kind == "stove_boil" and pot_dish.is_empty() and not pot_burnt and it.kind == "food":
			return not Recipes.matching_recipes(game.theme, "boil", pot_tokens, it.token()).is_empty()
		if kind == "oven" and pot_dish.is_empty() and not pot_burnt and it.kind == "food":
			return not Recipes.matching_recipes(game.theme, "bake", pot_tokens, it.token()).is_empty()
		if kind == "sink" and it.kind == "dirty_plate":
			return true
		return false

	func hint() -> String:
		if on_fire:
			return "FIRE! Bring Extinguisher!"
		match kind:
			"crate": return "Take " + Recipes.ingredient_info(ing_id).label
			"reserve_cabinet": return "Open Reserve: " + Recipes.ingredient_info(ing_id).label
			"chop_board":
				if item and item.state == "raw": return "Chop " + Recipes.ingredient_info(item.ing_id).label
				if item: return "Take " + item.label_text()
				return "Chop board"
			"stove_fry":
				if item and item.state == "cooked": return "Take or plate " + item.label_text()
				if item and item.state == "raw": return "Flip / Fry"
				return "Frying pan"
			"stove_boil":
				if not pot_dish.is_empty(): return "Scoop " + pot_dish.name + " with plate"
				if pot_burnt: return "Empty burnt pot"
				return "Boiling pot"
			"oven":
				if not powered: return "No Power! Flip Breaker"
				if not pot_dish.is_empty(): return "Scoop " + pot_dish.name + " with plate"
				if pot_burnt: return "Empty burnt oven"
				return "Baking oven"
			"sink":
				return "Wash plate" if dirty_plates > 0 else "Sink"
			"dish_rack":
				return "Take clean plate (%d)" % clean_plates if clean_plates > 0 else "No clean plates!"
			"table":
				return "Serve Critic" if is_critic_table else "Serve Table %d" % (table_id + 1)
			"trash_bin": return "Trash bin"
			"dumpster": return "Dump rubbish bag"
			"breaker": return "Flip breaker!" if not powered else "Breaker OK"
			"espresso": return "Drink espresso (+Health)" if heal_cool <= 0.0 else "Brewing..."
			"lever": return "Toggle sliding counter"
			_: return label.capitalize()

	## Called when the player presses X while empty-handed at this station.
	func use(by: Node = null) -> bool:
		if by == null:
			by = Yard.me
		if on_fire:
			game.hud.say("Too hot! Grab the red Fire Extinguisher!", "fire")
			return false
		match kind:
			"breaker":
				if not game.power_on:
					game.restore_power()
					return true
				game.hud.say("Power is already on", "power-lightning")
				return false
			"lever":
				game.toggle_sliding_counters()
				Yard.did("lever")
				Marks.burst(game, slot_world_pos(), "sparks", 0.6)
				return true
			"espresso":
				if heal_cool <= 0.0 and Yard.health < 0.99:
					by.heal(0.5, "espresso shot")
					heal_cool = 14.0
					Marks.burst(game, by.global_position + Vector3(0, 1.2, 0), "stars", 0.8, Color("ff7a98"))
					game.hud.say("Espresso boost! Health restored", "heart")
					return true
				return false
			"crate":
				if by.hands.holds == null:
					var it := _spawn_ingredient(ing_id)
					by.hands.take(it)
					Yard.did("take")
					return true
			"reserve_cabinet":
				if by.hands.holds == null:
					var it := _spawn_ingredient(ing_id)
					by.hands.take(it)
					Yard.did("open drawer")
					if game.pantry_seen_before:
						Yard.did("come back with it")
					game.pantry_seen_before = true
					Marks.burst(game, slot_world_pos() + Vector3(0, 0.4, 0), "stars", 0.9, Color("ffd84a"))
					game.hud.say("Took Reserve " + Recipes.ingredient_info(ing_id).label + "!", "crown")
					return true
			"dish_rack":
				if by.hands.holds == null:
					if item != null:
						var it := item
						item = null
						by.hands.take(it)
						return true
					if clean_plates > 0:
						clean_plates -= 1
						_refresh_stack()
						var pl := KitchenItem.new()
						game.add_child(pl)
						pl.setup(game, "plate", "", "raw", slot_world_pos())
						by.hands.take(pl)
						return true
					game.hud.say("No clean plates! Wash dirty plates at the Sink", "water-drop")
					return false
			"sink":
				if dirty_plates > 0:
					work_hold = 0.34
					return true
			"chop_board":
				if item != null:
					if item.kind == "food" and item.state == "raw" and Recipes.ingredient_info(item.ing_id).needs_chop:
						work_hold = 0.34
						return true
					elif by.hands.holds == null:
						var it := item
						item = null
						by.hands.take(it)
						return true
			"stove_fry":
				if item != null:
					if item.state == "raw":
						stir_boost = 0.65
						Yard.did("flip")
						Marks.burst(game, slot_world_pos() + Vector3(0, 0.15, 0), "sparks", 0.5)
						return true
					elif by.hands.holds == null:
						var it := item
						item = null
						burn_timer = 0.0
						progress = 0.0
						_update_ring(0.0, false)
						by.hands.take(it)
						return true
			"stove_boil", "oven":
				if pot_burnt:
					pot_tokens.clear()
					pot_dish = {}
					pot_burnt = false
					progress = 0.0
					burn_timer = 0.0
					_refresh_pot_visual()
					_update_ring(0.0, false)
					game.add_waste(0.35)
					game.hud.say("Cleared burnt mess", "trash-can")
					return true
				if not pot_tokens.is_empty() and pot_dish.is_empty():
					stir_boost = 0.65
					Yard.did("stir" if kind == "stove_boil" else "turn knob")
					Marks.burst(game, slot_world_pos() + Vector3(0, 0.15, 0), "smoke", 0.45, Color(1, 1, 1))
					return true
				if not pot_dish.is_empty():
					game.hud.say("Bring a Clean Plate to scoop " + pot_dish.name + "!", "cook")
					return false
			"counter", "sliding_counter", "extinguisher_rack":
				if item != null and by.hands.holds == null:
					var it := item
					item = null
					by.hands.take(it)
					return true
			"table":
				if item != null and item.kind == "dirty_plate" and by.hands.holds == null:
					var it := item
					item = null
					by.hands.take(it)
					return true
			"trash_bin":
				if active_rubbish != null and is_instance_valid(active_rubbish) and by.hands.holds == null:
					var bag := active_rubbish
					active_rubbish = null
					by.hands.take(bag)
					return true
		return false

	## Called by hero_hands._offer() when player presses X while holding `held_item`!
	## Return true ONLY if the station consumes/stores `held_item` (hero releases it).
	func take(by: Node, held: Node) -> bool:
		if not (held is KitchenItem):
			return false
		var it: KitchenItem = held
		# Prevent accidental offer to a side station when another accepting station is much closer to the chef!
		if by == Yard.me and kind in ["trash_bin", "counter", "sliding_counter", "dish_rack"]:
			var my_d: float = (by as Node3D).global_position.distance_to(stand_pos())
			if kind == "trash_bin" and not it.is_burnt() and my_d > 1.35:
				return false
			for other in game.stations:
				if other != self and is_instance_valid(other) and not other.on_fire:
					if other.kind not in ["trash_bin", "counter", "sliding_counter", "dish_rack"]:
						if (by as Node3D).global_position.distance_to(other.stand_pos()) + 0.35 < my_d and (by as Node3D).global_position.distance_to(other.global_position) < 1.85:
							return false
		# Fire extinguisher on burning station -> burst foam and keep in hero's hands!
		if it.kind == "extinguisher":
			if on_fire:
				spray_foam(0.55)
				if by == Yard.me:
					game.queue_repick(it)
					return true
				return false
			if kind == "extinguisher_rack" and item == null:
				item = it
				it.set_on_station(self, slot_world_pos())
				return true
			if kind in ["counter", "sliding_counter"] and item == null:
				item = it
				it.set_on_station(self, slot_world_pos())
				return true
			return false

		if on_fire:
			return false

		match kind:
			"dumpster":
				if it.kind == "rubbish":
					game.on_rubbish_dumped(it)
					Yard.forget(it)
					it.queue_free()
					return true
				return false
			"trash_bin":
				if it.kind == "food":
					game.add_waste(0.28)
					Marks.burst(game, slot_world_pos(), "dust", 0.6)
					Yard.forget(it)
					it.queue_free()
					return true
				if it.kind == "plate" and (not it.plated_tokens.is_empty() or it.dish_id != ""):
					it.plated_tokens.clear()
					it.dish_id = ""
					it.dish_name = ""
					it.refresh_visual()
					game.add_waste(0.22)
					if by == Yard.me:
						game.queue_repick(it)
						return true
					return false  # keep clean plate in hand!
				return false
			"sink":
				if it.kind == "dirty_plate":
					dirty_plates += 1
					_refresh_stack()
					# Recycle the physical RigidBody3D plate cleanly (stash off-counter at sink instead of freeing, or reuse!)
					game.recycle_dirty_plate_at_sink(it, self)
					work_hold = 0.34
					return true
				return false
			"table":
				if it.kind == "plate" and it.dish_id != "":
					var ok: bool = game.try_serve_table(self, it)
					if ok:
						# Keep the plated dish visually resting on the dining table while the diner eats!
						item = it
						it.set_on_station(self, slot_world_pos())
						return true
					else:
						Marks.burst(game, slot_world_pos(), "smoke", 0.7, Color(0.5, 0.3, 0.3))
						it.kind = "dirty_plate"
						it.dish_id = ""
						it.dish_name = ""
						it.plated_tokens.clear()
						it.refresh_visual()
						game.return_dirty_plate(it)
						return true
				return false
			"chop_board":
				if item == null and it.kind == "food" and it.state == "raw" and Recipes.ingredient_info(it.ing_id).needs_chop:
					item = it
					progress = 0.0
					it.set_on_station(self, slot_world_pos())
					work_hold = 0.34
					return true
				# Scoop chopped food onto a clean plate held in hand!
				if item != null and item.kind == "food" and item.state == "chopped" and it.kind == "plate":
					if it.add_to_plate(item.token(), game.theme):
						var old := item
						item = null
						Yard.forget(old)
						old.queue_free()
						Marks.burst(game, slot_world_pos() + Vector3(0, 0.15, 0), "stars", 0.55)
						if by == Yard.me:
							game.queue_repick(it)
							return true
						return false  # hero keeps the plate!
				return false
			"stove_fry":
				if item == null and it.kind == "food" and it.state == "raw" and Recipes.ingredient_info(it.ing_id).cook_mode == "fry":
					item = it
					progress = 0.0
					burn_timer = 0.0
					it.set_on_station(self, slot_world_pos())
					Yard.did("turn knob")
					return true
				# Scoop cooked food onto a clean plate held in hand!
				if item != null and item.kind == "food" and item.state == "cooked" and it.kind == "plate":
					if it.add_to_plate(item.token(), game.theme):
						var old := item
						item = null
						progress = 0.0
						burn_timer = 0.0
						_update_ring(0.0, false)
						Yard.forget(old)
						old.queue_free()
						Marks.burst(game, slot_world_pos() + Vector3(0, 0.15, 0), "stars", 0.65)
						if by == Yard.me:
							game.queue_repick(it)
							return true
						return false  # hero keeps the plate!
				return false
			"stove_boil", "oven":
				# Clear burnt pot/oven even if holding an empty plate (keeps plate in hand!)
				if pot_burnt and it.kind == "plate" and it.dish_id == "" and it.plated_tokens.is_empty():
					pot_tokens.clear()
					pot_dish = {}
					pot_burnt = false
					progress = 0.0
					burn_timer = 0.0
					_refresh_pot_visual()
					_update_ring(0.0, false)
					game.add_waste(0.35)
					game.hud.say("Cleared burnt mess", "trash-can")
					if by == Yard.me:
						game.queue_repick(it)
						return true
					return false
				# Scoop finished soup/roast onto a clean plate held in hand!
				if not pot_dish.is_empty() and it.kind == "plate" and it.dish_id == "" and it.plated_tokens.is_empty():
					it.fill_with_cooked_dish(pot_dish)
					pot_tokens.clear()
					pot_dish = {}
					progress = 0.0
					burn_timer = 0.0
					_refresh_pot_visual()
					_update_ring(0.0, false)
					Marks.burst(game, slot_world_pos() + Vector3(0, 0.25, 0), "stars", 0.75)
					if by == Yard.me:
						game.queue_repick(it)
						return true
					return false  # hero keeps the filled plate!
				# Add an ingredient into the pot or oven!
				if pot_dish.is_empty() and not pot_burnt and it.kind == "food" and not it.is_burnt():
					var mode := "boil" if kind == "stove_boil" else "bake"
					var matches := Recipes.matching_recipes(game.theme, mode, pot_tokens, it.token())
					if not matches.is_empty():
						pot_tokens.append(it.token())
						Yard.forget(it)
						it.queue_free()
						progress = 0.0
						burn_timer = 0.0
						_refresh_pot_visual()
						Yard.did("turn knob" if kind == "oven" else "stir")
						return true
				return false
			"counter", "sliding_counter":
				if item == null:
					item = it
					it.set_on_station(self, slot_world_pos())
					return true
				# Combine held food onto plate on counter!
				if item.kind == "plate" and it.kind == "food" and not it.is_burnt():
					if item.add_to_plate(it.token(), game.theme):
						Yard.forget(it)
						it.queue_free()
						Marks.burst(game, slot_world_pos() + Vector3(0, 0.15, 0), "stars", 0.6)
						return true
				# Scoop food from counter onto held plate!
				if it.kind == "plate" and item.kind == "food" and not item.is_burnt():
					if it.add_to_plate(item.token(), game.theme):
						var old := item
						item = null
						Yard.forget(old)
						old.queue_free()
						Marks.burst(game, slot_world_pos() + Vector3(0, 0.15, 0), "stars", 0.6)
						if by == Yard.me:
							game.queue_repick(it)
							return true
						return false
				return false
			"dish_rack":
				if it.kind == "plate" and it.dish_id == "" and it.plated_tokens.is_empty():
					clean_plates += 1
					_refresh_stack()
					Yard.forget(it)
					it.queue_free()
					return true
				# Combine held food onto partial plate already sitting on dish_rack!
				if item != null and item.kind == "plate" and it.kind == "food" and not it.is_burnt():
					if item.add_to_plate(it.token(), game.theme):
						Yard.forget(it)
						it.queue_free()
						Marks.burst(game, slot_world_pos() + Vector3(0, 0.15, 0), "stars", 0.6)
						return true
				if it.kind == "food" and not it.is_burnt() and clean_plates > 0 and item == null:
					# Quick-plate straight at the dish rack!
					var pl := KitchenItem.new()
					game.add_child(pl)
					pl.setup(game, "plate", "", "raw", slot_world_pos())
					if pl.add_to_plate(it.token(), game.theme):
						clean_plates -= 1
						_refresh_stack()
						item = pl
						pl.set_on_station(self, slot_world_pos())
						Yard.forget(it)
						it.queue_free()
						return true
					else:
						Yard.forget(pl)
						pl.queue_free()
				return false
		return false

	func _spawn_ingredient(id: String) -> KitchenItem:
		var it := KitchenItem.new()
		game.add_child(it)
		it.setup(game, "food", id, "raw", slot_world_pos())
		return it

	func _physics_process(d: float) -> void:
		if heal_cool > 0.0:
			heal_cool = maxf(0.0, heal_cool - d)

		# Sliding counter motion
		if kind == "sliding_counter" and not slide_paused:
			slide_t += d * slide_speed
			var k := 0.5 - 0.5 * cos(slide_t)
			var next_p := slide_origin.lerp(slide_target, k)
			var delta_p := next_p - position
			position = next_p
			if item and is_instance_valid(item):
				item.global_position = slot_world_pos()
			# Detect hero standing on / crossing sliding counter
			if is_instance_valid(Yard.me) and Yard.me.global_position.distance_to(global_position) < 1.35 and Yard.me.global_position.y > global_position.y + 0.55:
				Yard.me.global_position += delta_p
				Yard.did("moving platform")

		# Active fire behavior
		if on_fire:
			if is_instance_valid(Yard.me):
				var dist := Yard.me.global_position.distance_to(global_position)
				# Automatic foam spray if carrying the extinguisher nearby!
				if Yard.me.hands.holds == game.extinguisher and dist < 2.65:
					spray_foam(d * game.foam_rate())
				elif dist < 1.35 and Yard.me.mode != "roll":
					Yard.me.take_hit(0.18, self, "burned by a kitchen fire", 5.5)
			fire_spread_t += d
			var spread_secs: float = lerpf(24.0, 14.0, Yard.hard) * (1.5 if game.has_upgrade("safety") else 1.0)
			if fire_spread_t >= spread_secs:
				fire_spread_t = 0.0
				game.spread_fire_from(self)
			if fire_light and seen:
				fire_light.light_energy = 2.4 + 0.7 * sin(game.clock * 19.0 + position.x)
			return

		# Check if hero is holding X nearby to keep chop/wash going smoothly
		if work_hold > 0.0:
			work_hold = maxf(0.0, work_hold - d)
		if is_instance_valid(Yard.me) and Yard.me.hands.holds == null and Yard.me.global_position.distance_to(global_position) < reach:
			if Input.is_action_pressed("x"):
				if kind == "chop_board" and item != null and item.kind == "food" and item.state == "raw":
					work_hold = 0.25
				elif kind == "sink" and dirty_plates > 0:
					work_hold = 0.25

		if stir_boost > 0.0:
			stir_boost = maxf(0.0, stir_boost - d)

		# Chopping progression
		if kind == "chop_board" and item != null and item.kind == "food" and item.state == "raw" and work_hold > 0.0:
			var speed: float = 0.78 * (1.42 if game.has_upgrade("knives") else 1.0)
			progress = minf(1.0, progress + d * speed)
			_update_ring(progress, true, Color("66f07a"))
			smoke_t += d
			if seen and smoke_t > 0.22:
				smoke_t = 0.0
				Marks.burst(game, slot_world_pos() + Vector3(0, 0.1, 0), "dust", 0.35, Recipes.ingredient_info(item.ing_id).color)
			if progress >= 1.0:
				item.state = "chopped"
				item.refresh_visual()
				progress = 0.0
				work_hold = 0.0
				_update_ring(0.0, false)
				Yard.did("cut")
				Marks.burst(game, slot_world_pos() + Vector3(0, 0.15, 0), "stars", 0.65)
				game.on_step_done("chopped " + item.ing_id)

		# Dishwashing progression
		elif kind == "sink" and dirty_plates > 0 and work_hold > 0.0:
			var power_k: float = 1.0 if game.power_on else 0.45
			var speed: float = 0.72 * power_k * (1.55 if game.has_upgrade("washer") else 1.0)
			progress = minf(1.0, progress + d * speed)
			_update_ring(progress, true, Color("5cd6ff"))
			smoke_t += d
			if seen and smoke_t > 0.22:
				smoke_t = 0.0
				Marks.burst(game, slot_world_pos() + Vector3(0, 0.15, 0), "splash", 0.45)
			if progress >= 1.0:
				dirty_plates -= 1
				progress = 0.0
				work_hold = 0.0
				_refresh_stack()
				_update_ring(0.0, false)
				game.finish_wash_plate()
				Yard.did("wash")
				Marks.burst(game, slot_world_pos() + Vector3(0, 0.2, 0), "stars", 0.65, Color("7ee8ff"))
				game.on_step_done("washed plate")

		# Frying pan cooking
		elif kind == "stove_fry" and item != null and item.kind == "food":
			if item.state == "raw":
				var speed: float = (0.28 * (1.42 if game.has_upgrade("knives") else 1.0)) * (1.45 if stir_boost > 0.0 else 1.0)
				progress = minf(1.0, progress + d * speed)
				_update_ring(progress, true, Color("ffaa38"))
				smoke_t += d
				if seen and smoke_t > 0.45:
					smoke_t = 0.0
					Marks.burst(game, slot_world_pos() + Vector3(0, 0.12, 0), "smoke", 0.35, Color(1, 0.96, 0.9))
				if progress >= 1.0:
					item.state = "cooked"
					item.refresh_visual()
					burn_timer = 0.0
					Yard.did("cook")
					Marks.burst(game, slot_world_pos() + Vector3(0, 0.2, 0), "stars", 0.75)
					game.on_step_done("fried " + item.ing_id)
			elif item.state == "cooked":
				_tick_burn(d, func():
					item.state = "burnt"
					item.refresh_visual()
					_update_ring(0.0, false)
					ignite()
				)

		# Boiling pot & Oven multi-ingredient cooking
		elif kind in ["stove_boil", "oven"]:
			var mode := "boil" if kind == "stove_boil" else "bake"
			var can_heat: bool = (kind == "stove_boil") or bool(game.power_on)
			if oven_glow and seen:
				oven_glow.light_energy = 2.0 if (can_heat and not pot_tokens.is_empty() and not pot_burnt) else 0.0
			if not pot_burnt and pot_dish.is_empty() and not pot_tokens.is_empty():
				var comp := Recipes.completed_recipe(game.theme, mode, pot_tokens)
				if not comp.is_empty() and can_heat:
					var base_speed := 0.24 if kind == "stove_boil" else 0.22
					var speed: float = base_speed * (1.42 if game.has_upgrade("knives") else 1.0) * (1.45 if stir_boost > 0.0 else 1.0)
					progress = minf(1.0, progress + d * speed)
					_update_ring(progress, true, Color("5cc8ff") if kind == "stove_boil" else Color("ffae42"))
					smoke_t += d
					if seen and smoke_t > 0.5:
						smoke_t = 0.0
						Marks.burst(game, slot_world_pos() + Vector3(0, 0.18, 0), "smoke", 0.4, Color(0.95, 0.97, 1.0))
					if progress >= 1.0:
						pot_dish = comp
						burn_timer = 0.0
						_refresh_pot_visual()
						Yard.did("cook")
						Marks.burst(game, slot_world_pos() + Vector3(0, 0.28, 0), "stars", 0.85)
						game.on_step_done("cooked " + comp.id)
			elif not pot_dish.is_empty() and not pot_burnt and can_heat:
				_tick_burn(d, func():
					pot_burnt = true
					pot_tokens.clear()
					pot_dish = {}
					_refresh_pot_visual()
					_update_ring(0.0, false)
					ignite()
				)

	func _tick_burn(d: float, on_burn: Callable) -> void:
		var grace: float = lerpf(24.0, 9.5, Yard.hard) * (1.45 if game.has_upgrade("safety") else 1.0)
		burn_timer += d
		var ratio := clampf(burn_timer / grace, 0.0, 1.0)
		if ratio > 0.45:
			var warn_col := Color("ff3b28") if fmod(burn_timer, 0.36) < 0.18 else Color("ffd23f")
			_update_ring(ratio, true, warn_col)
			smoke_t += d
			if seen and smoke_t > 0.35:
				smoke_t = 0.0
				Marks.burst(game, slot_world_pos() + Vector3(0, 0.2, 0), "smoke", 0.55, Color(0.25, 0.22, 0.22))
		else:
			_update_ring(1.0, true, Color("58f274"))
		if burn_timer >= grace:
			on_burn.call()

	func _update_ring(frac: float, show: bool, col := Color("5cf27a")) -> void:
		if not seen or not is_instance_valid(ring_bar) or not is_instance_valid(ring_fill):
			return
		ring_bar.visible = show
		if not show:
			return
		var cam := get_viewport().get_camera_3d()
		if cam:
			ring_bar.look_at(cam.global_position)
		var f := clampf(frac, 0.02, 1.0)
		ring_fill.scale.x = f
		ring_fill.position.x = -0.35 * (1.0 - f)
		ring_fill.material_override.albedo_color = col


## Swinging kitchen / back-alley door on a smooth hinge!
class SwingDoor extends Node3D:
	var seen := DisplayServer.get_name() != "headless"
	var panel: Node3D
	var open_angle := 0.0
	var opened_once := false

	func setup(at: Vector3, yaw: float, wide := 1.4, high := 2.2) -> void:
		position = at
		rotation.y = yaw
		panel = Node3D.new()
		panel.position = Vector3(-wide * 0.5, 0.0, 0.0)
		add_child(panel)
		if seen:
			var m := Lib.make("restaurant_bits/door_a", high)
			var sz := Lib.size(m)
			if sz.x > 0.05:
				m.scale.x = wide / sz.x
			m.position = Vector3(wide * 0.5, 0.0, 0.0)
			panel.add_child(m)

	func _physics_process(d: float) -> void:
		var target := 0.0
		if is_instance_valid(Yard.me):
			var rel := to_local(Yard.me.global_position)
			if absf(rel.x) < 1.25 and absf(rel.z) < 1.45 and absf(rel.y) < 1.8:
				target = -1.35 if rel.z >= 0.0 else 1.35
				if not opened_once:
					opened_once = true
					Yard.did("open")
		open_angle = lerpf(open_angle, target, 1.0 - exp(-10.0 * d))
		if panel:
			panel.rotation.y = open_angle
