extends RefCounted
## Job generator, runtime controller, and truthful wants() solver for all 17 job types in bring_it.

const Cat := preload("res://play/bring_it/catalog.gd")
const Props := preload("res://play/bring_it/props.gd")
const Look := preload("res://kit/look.gd")
const Make := preload("res://kit/items_make.gd")


class ActiveJob extends RefCounted:
	var kind := ""
	var place_def := {}
	var room := {}
	var hero: CharacterBody3D
	var hands
	var hud
	var first_person := false
	var r: RandomNumberGenerator
	var hard_lvl := 0.5
	var job_share := 0.08
	var gained_here := 0.0
	var done := false
	var goal_text := ""
	var sub_text := ""

	# Active objects for this job
	var items: Array = []          # CarryProp
	var spots: Array = []          # DropSpot
	var stations: Array = []       # WorkStation
	var npc: Props.WorkNpc = null
	var scale_node: Props.BalanceScale = null
	var vessel: Props.PourVessel = null
	var tray: Props.TrayProp = null
	var cart: Props.PushCart = null
	var sledge: Props.PullSledge = null
	var crate: Props.PackedCrate = null
	var easel: Props.BlueprintEasel = null
	var door: Props.WorkDoor = null

	# Job-specific state
	var target_item: Props.CarryProp = null
	var second_item: Props.CarryProp = null
	var wrong_item: Props.CarryProp = null
	var right_item: Props.CarryProp = null
	var return_stage := 0  # 0: return wrong item, 1: bring right item back
	var stack_pad_pos := Vector3.ZERO
	var stack_hold_t := 0.0
	var stack_settled := []
	var _max_stack_awarded := 0
	var throw_line := Vector3.ZERO
	var basket_pos := Vector3.ZERO
	var scored_throws := []
	var crate_specs := []
	var chain_kind := ""
	var key_item: Props.CarryProp = null
	var _step_total := 1
	var _step_done := 0
	var _tray_dest: Props.DropSpot = null
	var _pair_dest: Props.DropSpot = null
	var _order_chosen := false
	var _first_done_idx := -1
	var _aux_items := []  # Extra loose RigidBody3Ds (e.g. in Job 1 so >= 3 loose rigid bodies exist)
	var _meter_info := {}  # Contextual HUD gauge info (pour / tray / scale / stack)

	func award_step(why: String) -> void:
		_step_done += 1
		var frac := clampf(float(_step_done) / float(maxi(1, _step_total)), 0.0, 1.0)
		var target_gain := job_share * frac
		var delta := maxf(0.0, target_gain - gained_here)
		if delta > 0.0001:
			gained_here += delta
			Yard.gain(delta, why)

	func finish_job(why: String) -> void:
		if done:
			return
		done = true
		var rem := maxf(0.0, job_share - gained_here)
		if rem > 0.0001:
			gained_here += rem
			Yard.gain(rem, why)
		if hud:
			hud.say("Job done!", "star")
		Look.burst("confetti", hero.global_position + Vector3(0, 1.8, 0), {"size": 1.1})

	func get_loose_bodies() -> Array:
		var out := []
		for it in items + _aux_items:
			if is_instance_valid(it) and it is RigidBody3D:
				out.append(it)
		return out

	func _grab_btn(prefer_left := false) -> String:
		if first_person:
			if prefer_left:
				return "zl"
			if hands.right == null:
				return "zr"
			return "zl"
		return "x"

	func _release_btn(item: Node3D) -> String:
		if first_person:
			if hands.left == item:
				return "zl"
			if hands.right == item:
				return "zr"
			return "x"
		return "x"

	func _spawn_item(key: String, pos: Vector3, opts := {}) -> Props.CarryProp:
		var it := Props.CarryProp.new()
		room.root.add_child(it)
		it.setup(key, pos + Vector3(0, 0.04, 0), r, opts)
		items.append(it)
		return it

	func _spawn_spot(spot_kind: String, pos: Vector3, yaw: float, col: Color, lbl: String, rule := {}, cap := 1) -> Props.DropSpot:
		var sp := Props.DropSpot.new()
		room.root.add_child(sp)
		sp.setup(spot_kind, pos, yaw, col, lbl, rule, cap)
		spots.append(sp)
		return sp

	func _build_table(pos: Vector3, yaw := 0.0) -> float:
		var t := Lib.make("restaurant_bits/kitchentable_a", 0.78)
		t.position = pos
		t.rotation.y = yaw
		room.root.add_child(Lib.solid(t, "box"))
		return 0.78

	# ---- SETUP ENTRYPOINT ----
	func build(p_kind: String, p_place: Dictionary, p_room: Dictionary, p_hero: CharacterBody3D, p_hands, p_hud, is_fp: bool, rng: RandomNumberGenerator, hard: float, share: float) -> void:
		kind = p_kind
		place_def = p_place
		room = p_room
		hero = p_hero
		hands = p_hands
		hud = p_hud
		first_person = is_fp
		r = rng
		hard_lvl = hard
		job_share = share
		door = room.get("door")

		match kind:
			"place_exact": _setup_place_exact()
			"deliver_to_person": _setup_deliver_to_person()
			"sort_bins": _setup_sort_bins()
			"stack_three": _setup_stack_three()
			"hang_hook": _setup_hang_hook()
			"insert_slot": _setup_insert_slot()
			"balance_scale": _setup_balance_scale()
			"throw_basket": _setup_throw_basket()
			"pour_to_mark": _setup_pour_to_mark()
			"steady_tray": _setup_steady_tray()
			"push_cart": _setup_push_cart()
			"pull_sledge": _setup_pull_sledge()
			"two_hands_pair": _setup_two_hands_pair()
			"unpack_box": _setup_unpack_box()
			"lay_table": _setup_lay_table()
			"return_wrong": _setup_return_wrong()
			"multi_step_chain": _setup_multi_step_chain()
			_: _setup_place_exact()

		if hud:
			hud.goal(goal_text)

	func _pick_unique_keys(pool: Array, n: int) -> Array:
		var copy := pool.duplicate()
		var out := []
		while out.size() < n and copy.size() > 0:
			var idx := r.randi() % copy.size()
			out.append(copy[idx])
			copy.remove_at(idx)
		while out.size() < n:
			out.append(pool[r.randi() % pool.size()])
		return out

	# ---- 1. PLACE EXACT ----
	func _setup_place_exact() -> void:
		var count := 4
		_step_total = count
		var keys := _pick_unique_keys(place_def.items, count)
		var picks: Array = room.anchors.pickups
		var tgts: Array = room.anchors.targets
		var cols := [Color("#e8483c"), Color("#3c8ce8"), Color("#f2c42c"), Color("#4ce078")]
		var col_names := ["Red", "Blue", "Gold", "Green"]
		for i in count:
			var it := _spawn_item(keys[i], picks[i % picks.size()], {"badge": col_names[i]})
			var t_at: Vector3 = tgts[i % tgts.size()] + (Vector3(0.0, 0.0, 1.35) if i >= tgts.size() else Vector3.ZERO)
			_spawn_spot("pad", t_at, 0.0, cols[i], "%s: %s" % [col_names[i], it.display_name.capitalize()], {"item": it}, 1)
		goal_text = Cat.phrase("place_exact", {"item_text": "%d items" % count}, r)

	# ---- 2. DELIVER TO PERSON (Two sequential requests!) ----
	var _npc_queue := []

	func _setup_deliver_to_person() -> void:
		_step_total = 2
		var keys := _pick_unique_keys(place_def.items, 4)
		var picks: Array = room.anchors.pickups
		target_item = _spawn_item(keys[0], picks[0])
		second_item = _spawn_item(keys[1], picks[1 % picks.size()])
		_npc_queue = [target_item, second_item]
		for i in range(2, 4):
			_spawn_item(keys[i], picks[i % picks.size()])
		var npc_info: Array = Cat.pick_one(place_def.npcs, r)
		npc = Props.WorkNpc.new()
		room.root.add_child(npc)
		npc.setup(room.anchors.npc_spot, 0.0, npc_info[0], npc_info[1], "Bring me the %s!" % target_item.display_name)
		goal_text = Cat.phrase("deliver_to_person", {"item_text": target_item.display_name, "npc": npc_info[1]}, r)

	# ---- 3. SORT BINS (by colour, size, or kind) ----
	func _setup_sort_bins() -> void:
		var mode_idx := r.randi() % 3
		var picks: Array = room.anchors.pickups
		var tgts: Array = room.anchors.targets
		if mode_idx == 0:
			var sets := [
				["red", Color("#e03c34"), ["red_mug", "apple", "parcel_red", "red_potion", "tomato", "toy_car"]],
				["blue", Color("#3480e0"), ["blue_mug", "parcel_blue", "blue_potion", "fish", "book", "cloth"]],
				["gold", Color("#f0be28"), ["yellow_mug", "parcel_yellow", "cheese", "bread", "lantern", "duck"]],
			]
			var n_bins := 3
			_step_total = 5
			var chosen := sets.slice(0, n_bins)
			for bi in chosen.size():
				var tag: String = chosen[bi][0]
				var col: Color = chosen[bi][1]
				var cname := Cat.color_word(tag, r).capitalize()
				_spawn_spot("bin", tgts[bi % tgts.size()], 0.0, col, cname + " Bin", {"color": tag}, 4)
			for i in _step_total:
				var c_def: Array = chosen[i % chosen.size()]
				var key: String = Cat.pick_one(c_def[2], r)
				var off := Vector3(0.55 * (i / picks.size()), 0.0, 0.45 * (i / picks.size()))
				_spawn_item(key, picks[i % picks.size()] + off, {"color": c_def[0]})
			goal_text = Cat.phrase("sort_bins", {"rule": "colour"}, r)
		elif mode_idx == 1:
			_step_total = 5
			var big_keys := ["wood_crate", "toolbox", "parcel_blue", "potted_plant", "suitcase", "bucket"]
			var small_keys := ["red_mug", "apple", "bandage", "duck", "key", "clock", "tomato"]
			_spawn_spot("bin", tgts[0], 0.0, Color("#e87c2c"), "BIG Bin", {"size": "big"}, 4)
			_spawn_spot("bin", tgts[tgts.size() - 1], 0.0, Color("#34b8c8"), "SMALL Bin", {"size": "small"}, 4)
			for i in _step_total:
				var is_big := (i % 2 == 0)
				var key: String = Cat.pick_one(big_keys if is_big else small_keys, r)
				var off := Vector3(0.55 * (i / picks.size()), 0.0, 0.45 * (i / picks.size()))
				_spawn_item(key, picks[i % picks.size()] + off, {"size": "big" if is_big else "small", "scale_mult": 1.22 if is_big else 0.78})
			goal_text = Cat.phrase("sort_bins", {"rule": "size (big vs small)"}, r)
		else:
			_step_total = 5
			var pairs := [
				[["tool", "Tools", Color("#d88430"), ["wrench", "hammer", "oil_can", "lantern", "cog"]],
				 ["food", "Food", Color("#48c058"), ["bread", "apple", "cheese", "carrot", "donut"]]],
				[["bottle", "Bottles", Color("#4298e8"), ["green_potion", "red_potion", "blue_potion", "wine_bottle", "pitcher"]],
				 ["box", "Boxes", Color("#c87e3c"), ["parcel_blue", "cardboard", "book", "medkit", "wood_crate"]]],
			]
			var pair: Array = Cat.pick_one(pairs, r)
			for bi in 2:
				_spawn_spot("bin", tgts[0 if bi == 0 else tgts.size() - 1], 0.0, pair[bi][2], pair[bi][1] + " Bin", {"kind": pair[bi][0]}, 4)
			for i in _step_total:
				var g: Array = pair[i % 2]
				var key: String = Cat.pick_one(g[3], r)
				var off := Vector3(0.55 * (i / picks.size()), 0.0, 0.45 * (i / picks.size()))
				_spawn_item(key, picks[i % picks.size()] + off, {"kind": g[0]})
			goal_text = Cat.phrase("sort_bins", {"rule": "kind (%s vs %s)" % [pair[0][1], pair[1][1]]}, r)

	# ---- 4. STACK THREE WITHOUT FALLING ----
	func _setup_stack_three() -> void:
		_step_total = 3
		stack_pad_pos = room.anchors.targets[1] if room.anchors.targets.size() > 1 else room.anchors.targets[0]
		var sp := _spawn_spot("pad", stack_pad_pos, 0.0, Color("#f0b830"), "Stack 3 High", {}, 0)
		sp.remove_from_group("bi_use")

		var box_pool := ["parcel_red", "parcel_blue", "parcel_yellow", "cardboard", "wood_crate", "plastic_crate", "toolbox", "medkit"]
		var chosen_key: String = Cat.pick_one(box_pool, r)
		var picks: Array = room.anchors.pickups
		for i in 3:
			var sc: float = [1.18, 1.0, 0.84][i]
			var it := _spawn_item(chosen_key, picks[i % picks.size()], {"scale_mult": sc, "kg": 3 - i, "heavy": false, "roll": false, "fragile": false, "badge": "#%d" % (i + 1)})
			it.target_id = i
		goal_text = Cat.phrase("stack_three", {"plural": "crates"}, r)

	# ---- 5. PUT ON A HOOK ----
	func _setup_hang_hook() -> void:
		var count := 3
		_step_total = count
		var hang_pool := ["red_mug", "blue_mug", "yellow_mug", "wrench", "pipe_wrench", "hammer", "pan", "lantern", "cog", "helmet", "towel", "key"]
		var keys := _pick_unique_keys(hang_pool, count)
		var picks: Array = room.anchors.pickups
		var mounts: Array = room.anchors.wall_mounts
		if mounts.is_empty():
			mounts = [[Vector3(-1.8, 0, -room.half_d + 0.25), 0.0], [Vector3(0.0, 0, -room.half_d + 0.25), 0.0], [Vector3(1.8, 0, -room.half_d + 0.25), 0.0]]
		var cols := [Color("#f0c038"), Color("#48b8f0"), Color("#56e078")]
		for i in count:
			var it := _spawn_item(keys[i], picks[i % picks.size()])
			var m_at: Array = mounts[i % mounts.size()]
			_spawn_spot("hook", m_at[0], m_at[1], cols[i % cols.size()], "Hook: " + it.display_name.capitalize(), {"item": it}, 1)
		goal_text = Cat.phrase("hang_hook", {"item_text": "%d items" % count}, r)

	# ---- 6. INSERT INTO SLOT ----
	func _setup_insert_slot() -> void:
		var count := 3
		_step_total = count
		var slot_pool := ["parcel_blue", "parcel_red", "parcel_green", "parcel_yellow", "battery", "book", "spellbook", "medkit", "blue_toolbox"]
		var keys := _pick_unique_keys(slot_pool, count)
		var picks: Array = room.anchors.pickups
		var tgts: Array = room.anchors.targets
		for i in count:
			var it := _spawn_item(keys[i], picks[i % picks.size()])
			_spawn_spot("slot", tgts[i % tgts.size()], 0.0, Color(it.color_hex), "Slot: " + it.display_name.capitalize(), {"item": it}, 1)
		goal_text = Cat.phrase("insert_slot", {"item_text": "piece"}, r)

	# ---- 7. BALANCE SCALE ----
	func _setup_balance_scale() -> void:
		_step_total = 2
		var goal_kg: int = [5, 6, 7][r.randi() % 3]
		var s_pos: Vector3 = room.anchors.targets[1] if room.anchors.targets.size() > 1 else room.anchors.targets[0]
		scale_node = Props.BalanceScale.new()
		room.root.add_child(scale_node)
		scale_node.setup(s_pos, 0.0, goal_kg)

		var kgs := [1, 2, 3, 4]
		var keys := _pick_unique_keys(place_def.items, 4)
		var picks: Array = room.anchors.pickups
		for i in 4:
			_spawn_item(keys[i], picks[i % picks.size()], {"kg": kgs[i], "heavy": kgs[i] >= 4, "show_kg": true, "scale_mult": 0.8 + 0.14 * float(kgs[i])})
		goal_text = Cat.phrase("balance_scale", {"target_kg": goal_kg}, r)

	# ---- 8. THROW INTO BASKET ----
	func _setup_throw_basket() -> void:
		var count := 4
		_step_total = count
		basket_pos = Vector3(0.0, 0.0, -room.half_d + 1.45)
		throw_line = basket_pos + Vector3(0.0, 0.0, 2.75)

		# Low wooden barrier rail between throw_line and basket so throwing is genuinely needed!
		var rail_m := Make.new()
		rail_m.color = Color("#966238")
		rail_m.box("wood", Vector3(0, 0.42, 0), Vector3(3.4, 0.84, 0.20), 0.025)
		rail_m.color = Color("#f0c430")
		rail_m.box("glow", Vector3(0, 0.86, 0), Vector3(3.4, 0.05, 0.22), 0.01)
		var rail_n := rail_m.node()
		rail_n.position = basket_pos + Vector3(0, 0, 1.45)
		room.root.add_child(rail_n)
		var sb := StaticBody3D.new()
		sb.collision_layer = 1
		var sh := CollisionShape3D.new()
		sh.shape = BoxShape3D.new()
		sh.shape.size = Vector3(3.4, 0.9, 0.26)
		sh.position = rail_n.position + Vector3(0, 0.45, 0)
		sb.add_child(sh)
		room.root.add_child(sb)

		var sp := _spawn_spot("basket", basket_pos, 0.0, Color("#f0a828"), "Throw Here (B)", {}, 0)
		sp.remove_from_group("bi_use")

		var throw_pool := ["ball", "apple", "donut", "parcel_blue", "parcel_red", "duck", "teddy", "towel"]
		for i in count:
			var key: String = Cat.pick_one(throw_pool, r)
			var p_at := throw_line + Vector3((i - 0.5 * (count - 1)) * 1.15, 0.0, 0.95)
			_spawn_item(key, p_at, {"roll": true, "fragile": false, "heavy": false})
		goal_text = Cat.phrase("throw_basket", {"item_text": "%d items" % count}, r)

	# ---- 9. POUR FROM CAN UNTIL MARK ----
	func _setup_pour_to_mark() -> void:
		_step_total = 2
		var can_key: String = place_def.get("pour_tool", "watering_can")
		target_item = _spawn_item(can_key, room.anchors.pickups[0], {"pour": true, "fragile": false, "heavy": false})
		var v_pos: Vector3 = room.anchors.targets[1] if room.anchors.targets.size() > 1 else room.anchors.targets[0]
		var lo := r.randf_range(0.52, 0.65)
		var hi := minf(0.90, lo + lerpf(0.25, 0.19, hard_lvl))
		var liq_col := Color("#3aa8f2") if can_key in ["pitcher", "watering_can", "green_can", "bucket"] else Color("#d89028")
		vessel = Props.PourVessel.new()
		room.root.add_child(vessel)
		vessel.setup(v_pos, liq_col, lo, hi, "Fill Vat")
		goal_text = Cat.phrase("pour_to_mark", {"can_name": target_item.display_name}, r)

	# ---- 10. CARRY FULL TRAY WITHOUT TILTING ----
	func _setup_steady_tray() -> void:
		_step_total = 1
		var start_p: Vector3 = room.anchors.pickups[0]
		var tbl_h := _build_table(start_p)
		var cup_models := ["food_and_utensils/mug_13", "food_and_utensils/mug_15", "food_and_utensils/mug_11"]
		tray = Props.TrayProp.new()
		room.root.add_child(tray)
		tray.setup_tray(start_p + Vector3(0, tbl_h + 0.03, 0), r, cup_models, _on_tray_spill)
		items.append(tray)

		var dst_p: Vector3 = room.anchors.targets[room.anchors.targets.size() - 1]
		var dst_h := _build_table(dst_p)
		_tray_dest = _spawn_spot("pad", dst_p + Vector3(0, dst_h + 0.01, 0), 0.0, Color("#56e078"), "Serve Tray Here", {"item": tray}, 1)
		goal_text = Cat.phrase("steady_tray", {"dest": "far counter"}, r)

	func _on_tray_spill(_at: Vector3) -> void:
		if hud:
			hud.say("Spilled! Walk steadily!", "heart")
		if hands.is_holding(tray):
			hands.release_item(tray, Vector3.ZERO, false)

	# ---- 11. PUSH CART THROUGH DOOR ----
	func _setup_push_cart() -> void:
		_step_total = 2
		var bay_p: Vector3 = room.anchors.cart_bay
		var sp := _spawn_spot("bay", bay_p, 0.0, Color("#56e078"), "Park Cart Here", {}, 0)
		sp.remove_from_group("bi_use")

		cart = Props.PushCart.new()
		room.root.add_child(cart)
		cart.setup(room.anchors.cart_start, 0.0, place_def.get("cart", "furniture/tool_cart"), bay_p, room.door_pos)
		goal_text = Cat.phrase("push_cart", {}, r)

	# ---- 12. PULL HEAVY SLEDGE ----
	func _setup_pull_sledge() -> void:
		_step_total = 1
		var bay_p: Vector3 = room.anchors.sledge_bay
		var sp := _spawn_spot("bay", bay_p, 0.0, Color("#f2c030"), "Pull Sledge Here", {}, 0)
		sp.remove_from_group("bi_use")

		sledge = Props.PullSledge.new()
		room.root.add_child(sledge)
		sledge.setup(room.anchors.sledge_start, PI * 0.5, bay_p)
		goal_text = Cat.phrase("pull_sledge", {}, r)

	# ---- 13. TWO AT ONCE WITH TWO HANDS (First-Person Two-Hands!) ----
	func _setup_two_hands_pair() -> void:
		_step_total = 2
		var keys := _pick_unique_keys(place_def.items, 2)
		var picks: Array = room.anchors.pickups
		target_item = _spawn_item(keys[0], picks[0], {"heavy": false, "badge": "LEFT (ZL)"})
		second_item = _spawn_item(keys[1], picks[1 % picks.size()], {"heavy": false, "badge": "RIGHT (ZR)"})

		var dst_p: Vector3 = room.anchors.targets[1] if room.anchors.targets.size() > 1 else room.anchors.targets[0]
		_pair_dest = _spawn_spot("pad", dst_p, 0.0, Color("#50e8c8"), "Twin Stand", {}, 2)
		_pair_dest.set_meta("action", "Deliver to")
		goal_text = Cat.phrase("two_hands_pair", {"left_item": target_item.display_name, "right_item": second_item.display_name}, r)

	# ---- 14. UNPACK DELIVERY BOX ----
	func _setup_unpack_box() -> void:
		var count := 3
		_step_total = count + 1
		var keys := _pick_unique_keys(place_def.items, count)
		var tgts: Array = room.anchors.targets
		var cols := [Color("#e8483c"), Color("#3c8ce8"), Color("#54d86a")]
		crate_specs.clear()
		for i in count:
			var label := Cat.item_label(keys[i], r)
			_spawn_spot("pad", tgts[i % tgts.size()], 0.0, cols[i % cols.size()], label.capitalize(), {"item_key": keys[i]}, 1)
			crate_specs.append({"key": keys[i], "name": label})

		crate = Props.PackedCrate.new()
		room.root.add_child(crate)
		crate.setup(room.anchors.pickups[0], 0.0, _on_crate_opened)
		goal_text = Cat.phrase("unpack_box", {}, r)

	func _on_crate_opened(at: Vector3) -> void:
		Yard.did("find hidden")
		award_step("unpacked delivery crate")
		for i in crate_specs.size():
			var spc: Dictionary = crate_specs[i]
			var off := Vector3((i - 0.5 * (crate_specs.size() - 1)) * 0.65, 0.72, 0.45)
			var it := _spawn_item(spc.key, at + off, {"name": spc.name})
			it.linear_velocity = Vector3(off.x * 1.4, 2.2, 1.3)

	# ---- 15. LAY TABLE AS IN THE PICTURE ----
	func _setup_lay_table() -> void:
		_step_total = 3
		var tbl_p: Vector3 = room.anchors.table_pos
		var tbl_h := _build_table(tbl_p)
		var keys := _pick_unique_keys(place_def.items, 3)
		var picks: Array = room.anchors.pickups
		var easel_slots := []
		var pos_names := ["Left", "Center", "Right"]
		for i in 3:
			var it := _spawn_item(keys[i], picks[i % picks.size()])
			var sx := (i - 1.0) * 0.46
			var sp := _spawn_spot("pad", tbl_p + Vector3(sx, tbl_h + 0.01, 0), 0.0, Color(it.color_hex), pos_names[i], {"item": it}, 1)
			sp.scale = Vector3(0.55, 0.55, 0.55)
			easel_slots.append({"hex": it.color_hex, "short": it.display_name.get_slice(" ", 0).capitalize()})

		easel = Props.BlueprintEasel.new()
		room.root.add_child(easel)
		# Face South (+z, yaw = PI) toward the player entering the room so the picture is right in front of them!
		easel.setup(room.anchors.easel_pos, PI - 0.32, easel_slots)
		goal_text = Cat.phrase("lay_table", {}, r)

	# ---- 16. BRING THE WRONG ONE BACK (Memory + Come back with it!) ----
	func _setup_return_wrong() -> void:
		_step_total = 2
		return_stage = 0
		var keys := _pick_unique_keys(place_def.items, 2)
		var wrong_pool := ["oil_can", "pipe_wrench", "helmet", "brick", "battery", "fish"]
		var wrong_key: String = Cat.pick_one(wrong_pool, r)
		if not Cat.OBJECTS.has(wrong_key) or wrong_key == keys[0]:
			wrong_key = "oil_can"
		var shelf_p: Vector3 = room.anchors.targets[1] if room.anchors.targets.size() > 1 else room.anchors.targets[0]
		var bench_p: Vector3 = room.anchors.pickups[0]
		var shelf_h := _build_table(shelf_p)
		var bench_h := _build_table(bench_p)

		wrong_item = _spawn_item(wrong_key, shelf_p + Vector3(0, shelf_h + 0.03, 0), {"badge": "WRONG!"})
		right_item = _spawn_item(keys[0], bench_p + Vector3(-0.45, bench_h + 0.03, 0), {"badge": "RIGHT!"})

		var sp_return := _spawn_spot("pad", bench_p + Vector3(0.45, bench_h + 0.01, 0), 0.0, Color("#e85040"), "Return Wrong", {"item": wrong_item}, 1)
		sp_return.scale = Vector3(0.7, 0.7, 0.7)

		var sp_shelf := _spawn_spot("pad", shelf_p + Vector3(0, shelf_h + 0.01, 0), 0.0, Color("#54e070"), "Put Right Here", {"item": right_item}, 1)
		sp_shelf.scale = Vector3(0.7, 0.7, 0.7)

		goal_text = Cat.phrase("return_wrong", {"wrong_item": wrong_item.display_name, "right_item": right_item.display_name}, r)

	# ---- 17. MULTI-STEP 3-STAGE CHAIN ----
	func _setup_multi_step_chain() -> void:
		chain_kind = place_def.get("chain", "wash_dry_put")
		var sts: Array = room.anchors.stations
		var item_key: String = place_def.items[0]

		if chain_kind == "unlock_fetch" and is_instance_valid(door):
			_step_total = 3
			key_item = _spawn_item("key", room.anchors.pickups[0], {"badge": "KEY"})
			target_item = _spawn_item(item_key, room.anchors.targets[1], {"badge": "DELIVER"})
			_spawn_spot("pad", room.anchors.pickups[1], 0.0, Color("#56e078"), "Drop Here", {"item": target_item}, 1)
			goal_text = "Find the key, unlock the back room, and bring the %s back" % target_item.display_name
			return

		_step_total = 3
		if chain_kind == "cook_cool_serve":
			target_item = _spawn_item(item_key, room.anchors.pickups[0], {"state": "raw", "fragile": false})
			var st1 := Props.WorkStation.new()
			room.root.add_child(st1)
			st1.setup(sts[0][0], sts[0][1], "restaurant_bits/stove_single", "cook", "raw", "cooked", 3.2, "1. Heat / Bake", "cook", lerpf(12.0, 7.5, hard_lvl))
			stations.append(st1)
			var st2 := Props.WorkStation.new()
			room.root.add_child(st2)
			st2.setup(sts[1][0], sts[1][1], "fantasy_props_megakit/workbench", "cool", "cooked", "cooled", 2.8, "2. Cool Rack", "prepare", 0.0)
			stations.append(st2)
			_spawn_spot("pad", sts[2][0], sts[2][1], Color("#58e070"), "3. Serve Here", {"item": target_item, "state": "cooled"}, 1)
			goal_text = "Heat the %s, cool it on the rack, then serve it" % target_item.display_name
		elif chain_kind == "fill_stamp_send":
			target_item = _spawn_item(item_key, room.anchors.pickups[0], {"state": "empty", "fragile": false})
			var st1 := Props.WorkStation.new()
			room.root.add_child(st1)
			st1.setup(sts[0][0], sts[0][1], "workbench/workbench_f6e8d34e", "fill", "empty", "filled", 3.0, "1. Pack / Fill", "craft", 0.0)
			stations.append(st1)
			var st2 := Props.WorkStation.new()
			room.root.add_child(st2)
			st2.setup(sts[1][0], sts[1][1], "furniture/wooden_table_02", "stamp", "filled", "stamped", 2.6, "2. Stamp Desk", "prepare", 0.0)
			stations.append(st2)
			_spawn_spot("pad", sts[2][0], sts[2][1], Color("#58e070"), "3. Dispatch", {"item": target_item, "state": "stamped"}, 1)
			goal_text = "Pack the %s, stamp it at the desk, then dispatch it" % target_item.display_name
		else:
			chain_kind = "wash_dry_put"
			target_item = _spawn_item(item_key, room.anchors.pickups[0], {"state": "dirty", "fragile": false})
			var st1 := Props.WorkStation.new()
			room.root.add_child(st1)
			st1.setup(sts[0][0], sts[0][1], "ultimatehomeinterior/kitchen_sink", "wash", "dirty", "wet", 3.0, "1. Wash Basin", "wash", 0.0)
			stations.append(st1)
			var st2 := Props.WorkStation.new()
			room.root.add_child(st2)
			st2.setup(sts[1][0], sts[1][1], "furniture/wooden_table_02", "dry", "wet", "clean", 2.8, "2. Dry Rack", "fold", 0.0)
			stations.append(st2)
			_spawn_spot("pad", sts[2][0], sts[2][1], Color("#58e070"), "3. Clean Shelf", {"item": target_item, "state": "clean"}, 1)
			goal_text = "Wash the dirty %s, dry it, then put it away" % target_item.display_name

	# ---- INTERACTION CALLBACKS FROM HANDS_CTRL ----
	func on_use(target: Node3D) -> bool:
		if done:
			return false
		if target == crate and not crate.opened:
			return crate.open_box()
		if target == door and not door.is_open:
			var has_key: bool = is_instance_valid(key_item) and bool(hands.is_holding(key_item))
			if door.try_open(has_key):
				if has_key:
					hands.release_item(key_item, Vector3.ZERO, false)
					key_item.visible = false
					key_item.collision_layer = 0
					key_item.set_meta("locked_in_place", true)
				award_step("opened door")
				return true
			elif hud:
				hud.say("Locked! Fetch the brass key first", "key")
			return true
		if target == sledge and not sledge.arrived:
			hands.hitched_sledge = sledge
			sledge.hitch(hero)
			if hud:
				hud.say("Pulling sledge! Walk to the mark", "")
			return true
		if target == npc and not npc.satisfied:
			for it in hands.held_items():
				if it == target_item:
					_deliver_to_npc(it)
					return true
			if hud:
				hud.say("%s: I need the %s!" % [npc.npc_name, target_item.display_name], "")
			return true
		# Pouring handled continuously in physics_tick
		if target == vessel:
			return true
		# Two-hands pair delivery with X when holding BOTH
		if kind == "two_hands_pair" and target == _pair_dest:
			if hands.is_holding(target_item) and hands.is_holding(second_item):
				_complete_two_hands_pair()
				return true
			elif hud:
				hud.say("Hold BOTH items at once (ZL & ZR)!", "")
			return true
		return false

	func on_place(item: Node3D, _hand_name: String) -> bool:
		if done or not (item is Props.CarryProp):
			return false
		var p_item: Props.CarryProp = item

		# 1. Two-hands pair check!
		if kind == "two_hands_pair" and is_instance_valid(_pair_dest):
			if hero.global_position.distance_to(_pair_dest.global_position) < 2.6:
				if hands.is_holding(target_item) and hands.is_holding(second_item):
					_complete_two_hands_pair()
					return true
				else:
					if hud:
						hud.say("Bring BOTH together in left & right hands!", "")
					return false

		# 2. Deliver to NPC
		if is_instance_valid(npc) and not npc.satisfied and hero.global_position.distance_to(npc.global_position) < 2.6:
			if p_item == target_item:
				_deliver_to_npc(p_item)
				return true
			else:
				if hud:
					hud.say("%s wants the %s, not that!" % [npc.npc_name, target_item.display_name], "")
				Look.burst("sparks", npc.global_position + Vector3(0, 1.4, 0), {"color": Color("#ff4030"), "size": 0.5})
				return false

		# 3. Balance scale
		if is_instance_valid(scale_node) and hero.global_position.distance_to(scale_node.global_position) < 2.7:
			hands.release_item(p_item, Vector3.ZERO, false)
			if scale_node.place_item(p_item):
				return true

		# 4. WorkStations (multi-step chain)
		for st in stations:
			if is_instance_valid(st) and hero.global_position.distance_to(st.global_position) < 2.6:
				if st.try_accept(p_item):
					hands.release_item(p_item, Vector3.ZERO, false)
					return true

		# 5. Stack Three pad (real Jolt physics stacking!)
		if kind == "stack_three":
			var flat_d := Vector2(hero.global_position.x - stack_pad_pos.x, hero.global_position.z - stack_pad_pos.z).length()
			if flat_d < 2.3:
				var top_y := stack_pad_pos.y + 0.05
				for other in items:
					if other != p_item and is_instance_valid(other) and not hands.is_holding(other):
						var od := Vector2(other.global_position.x - stack_pad_pos.x, other.global_position.z - stack_pad_pos.z).length()
						if od < 0.72:
							var other_top: float = other.global_position.y + other.get_meta("top_y", 0.36)
							top_y = maxf(top_y, other_top)
				hands.release_item(p_item, Vector3.ZERO, false)
				# Slight realistic offset based on player alignment, clamped gently if close
				var off_x := clampf((hero.global_position.x - stack_pad_pos.x) * 0.03, -0.04, 0.04)
				var off_z := clampf((hero.global_position.z - stack_pad_pos.z) * 0.03, -0.04, 0.04)
				p_item.global_position = Vector3(stack_pad_pos.x + off_x, top_y + 0.015, stack_pad_pos.z + off_z)
				p_item.global_rotation = Vector3.ZERO
				p_item.linear_velocity = Vector3.ZERO
				p_item.angular_velocity = Vector3.ZERO
				Yard.did("stack")
				Look.burst("shine", p_item.global_position + Vector3(0, 0.2, 0), {"color": Color("#ffd850"), "size": 0.55})
				return true

		# 6. DropSpots (pad, bin, hook, slot)
		var best_sp: Props.DropSpot = null
		var best_d := 2.6
		for sp in spots:
			if not is_instance_valid(sp) or sp.max_items <= 0 or sp.items_placed.size() >= sp.max_items:
				continue
			if kind == "return_wrong" and return_stage == 0 and sp == spots[1]:
				continue
			var d_sp := hero.global_position.distance_to(sp.global_position)
			if d_sp < best_d and sp.accepts(p_item):
				best_d = d_sp
				best_sp = sp
		if best_sp != null:
			hands.release_item(p_item, Vector3.ZERO, false)
			if best_sp.place_item(p_item):
				_on_spot_filled(best_sp, p_item)
				return true
		return false

	func _deliver_to_npc(p_item: Props.CarryProp) -> void:
		hands.release_item(p_item, Vector3.ZERO, false)
		var slot_x := -0.25 if _npc_queue.size() > 1 else 0.25
		p_item.lock_at(npc, npc.global_position + Vector3(slot_x, 0.92, 0.34), 0.0, false)
		_npc_queue.erase(p_item)
		if _npc_queue.size() > 0:
			target_item = _npc_queue[0]
			award_step("handed first item to " + npc.npc_name)
			Look.burst("shine", npc.global_position + Vector3(0, 1.6, 0), {"color": Color("#7aff8a"), "size": 0.9})
			if npc.bubble_lbl:
				npc.bubble_lbl.text = "%s:\n\"Now bring the %s!\"" % [npc.npc_name, target_item.display_name]
			goal_text = "Now hand the %s to %s" % [target_item.display_name, npc.npc_name]
			if hud:
				hud.goal(goal_text)
				hud.say("Next: bring the %s!" % target_item.display_name, "")
		else:
			npc.celebrate("All done, thank you!")
			finish_job("delivered all requests to " + npc.npc_name)

	func _complete_two_hands_pair() -> void:
		hands.release_item(target_item, Vector3.ZERO, false)
		hands.release_item(second_item, Vector3.ZERO, false)
		target_item.lock_at(_pair_dest, _pair_dest.global_position + Vector3(-0.22, 0.05, 0), 0.0, false)
		second_item.lock_at(_pair_dest, _pair_dest.global_position + Vector3(0.22, 0.05, 0), 0.0, false)
		Look.burst("shine", _pair_dest.global_position + Vector3(0, 0.4, 0), {"color": Color("#64ff7a"), "size": 1.2})
		finish_job("delivered two items with two hands")

	func _on_spot_filled(sp: Props.DropSpot, item: Props.CarryProp) -> void:
		if kind == "sort_bins":
			Yard.did("sort")
		elif kind == "steady_tray":
			Yard.did("serve")
		elif kind == "lay_table":
			Yard.did("serve")
		elif kind == "return_wrong":
			if item == wrong_item:
				return_stage = 1
				award_step("returned wrong item")
				if hud:
					hud.say("Good! Now bring the %s back to the shelf!" % right_item.display_name, "")
				return
			elif item == right_item:
				Yard.did("come back with it")
				finish_job("swapped wrong item and brought right one back")
				return
		elif kind == "multi_step_chain":
			if chain_kind == "unlock_fetch":
				Yard.did("come back with it")
			elif chain_kind == "cook_cool_serve":
				Yard.did("serve")
			finish_job("completed multi-step chain")
			return

		# Track choice of order
		var idx := spots.find(sp)
		if _first_done_idx < 0:
			_first_done_idx = idx
		elif idx != _first_done_idx and not _order_chosen:
			_order_chosen = true
			Yard.did("choose the way")

		award_step("placed " + item.display_name)
		if _all_spots_filled():
			if kind == "lay_table":
				Yard.did("riddle")
			finish_job("completed " + kind)

	func _all_spots_filled() -> bool:
		if kind == "sort_bins":
			var placed_total := 0
			for sp in spots:
				placed_total += sp.items_placed.size()
			return placed_total >= items.size()
		for sp in spots:
			if sp.max_items > 0 and sp.items_placed.size() < sp.max_items:
				return false
		return true

	func on_throw(item: Node3D, base_vel: Vector3) -> Vector3:
		if kind != "throw_basket":
			return base_vel
		# Fair ballistic arc assist when throwing generally toward the basket!
		var from: Vector3 = hero.chest() + Vector3(0, 0.35, 0)
		var to: Vector3 = basket_pos + Vector3(0, 0.82, 0)
		var flat := Vector3(to.x - from.x, 0.0, to.z - from.z)
		var dist := flat.length()
		var base_flat := Vector3(base_vel.x, 0.0, base_vel.z)
		if dist > 0.6 and dist < 6.5 and base_flat.length() > 0.5:
			var aim_dot := base_flat.normalized().dot(flat.normalized())
			if aim_dot > 0.72:
				var flight_t := clampf(dist / 5.4, 0.42, 0.92)
				var g := 24.0
				var vy: float = (to.y - from.y + 0.5 * g * flight_t * flight_t) / flight_t
				var vx := flat.x / flight_t
				var vz := flat.z / flight_t
				return Vector3(vx, vy, vz)
		return base_vel

	# ---- PER-PHYSICS-TICK UPDATE ----
	func physics_tick(d: float) -> void:
		_meter_info.clear()
		if done:
			return

		match kind:
			"pour_to_mark":
				_tick_pour(d)
			"steady_tray":
				_tick_tray(d)
			"balance_scale":
				_tick_scale(d)
			"stack_three":
				_tick_stack(d)
			"throw_basket":
				_tick_throws(d)
			"push_cart":
				_tick_cart()
			"pull_sledge":
				_tick_sledge()
			"two_hands_pair":
				_tick_pair()
			"multi_step_chain":
				_tick_chain()

	func _tick_pour(d: float) -> void:
		if not is_instance_valid(vessel) or not is_instance_valid(target_item):
			return
		var holding_can: bool = hands.is_holding(target_item)
		var near_vat: bool = hero.global_position.distance_to(vessel.global_position) < 2.45
		var wants_pour: bool = holding_can and near_vat and Input.is_action_pressed("x")
		hands.pouring_vessel = vessel if wants_pour else null
		var res := vessel.pour_tick(d, wants_pour)
		_meter_info = {"kind": "pour", "fill": vessel.fill, "min": vessel.min_fill, "max": vessel.max_fill, "label": "Fill Level"}
		if res == 1:
			hands.pouring_vessel = null
			finish_job("poured cleanly to mark")
		elif res == -1 and hud:
			hud.say("Overflowed! Release X in the green zone!", "")

	func _tick_tray(d: float) -> void:
		if not is_instance_valid(tray):
			return
		if hands.is_holding(tray):
			var steady_bonus: float = hero.get_meta("tray_steady", 1.0)
			if Input.is_action_pressed("zl") and not first_person:
				steady_bonus *= 1.35
			tray.tick_balance(d, hero, steady_bonus)
			_meter_info = {"kind": "tray", "tilt": tray.tilt, "label": "Tray Balance"}

	func _tick_scale(_d: float) -> void:
		if not is_instance_valid(scale_node):
			return
		_meter_info = {"kind": "scale", "cur": scale_node.current_kg, "goal": scale_node.target_kg, "label": "Scale Weight"}
		if scale_node.balanced:
			Yard.did("riddle")
			finish_job("balanced the scale")

	func _tick_stack(d: float) -> void:
		var stacked := []
		for it in items:
			if not is_instance_valid(it) or hands.is_holding(it):
				continue
			var fd := Vector2(it.global_position.x - stack_pad_pos.x, it.global_position.z - stack_pad_pos.z).length()
			if fd < 0.72 and it.global_basis.y.y > 0.65 and it.linear_velocity.length() < 0.55:
				stacked.append(it)
		stacked.sort_custom(func(a, b): return a.global_position.y < b.global_position.y)
		var ok: bool = stacked.size() >= 3 and (stacked[-1].global_position.y - stacked[0].global_position.y) >= 0.42
		if stacked.size() > _max_stack_awarded and stacked.size() < 3:
			_max_stack_awarded = stacked.size()
			award_step("stacked box %d" % _max_stack_awarded)
		stack_settled = stacked
		if ok:
			stack_hold_t += d
			_meter_info = {"kind": "stack", "fill": clampf(stack_hold_t / 0.65, 0.0, 1.0), "label": "Hold Steady"}
			if stack_hold_t >= 0.65:
				finish_job("stacked three high")
		else:
			if stack_hold_t > 0.15:
				Yard.did("topple")
			stack_hold_t = 0.0

	func _tick_throws(_d: float) -> void:
		for it in items:
			if not is_instance_valid(it) or it in scored_throws or hands.is_holding(it):
				continue
			var fd := Vector2(it.global_position.x - basket_pos.x, it.global_position.z - basket_pos.z).length()
			if fd < 0.68 and it.global_position.y < basket_pos.y + 1.05:
				scored_throws.append(it)
				it.lock_at(spots[0], basket_pos + Vector3((scored_throws.size() - 2) * 0.18, 0.25, 0), 0.0, false)
				Look.burst("shine", basket_pos + Vector3(0, 0.85, 0), {"color": Color("#64ff7a"), "size": 1.0})
				award_step("landed throw %d" % scored_throws.size())
				if scored_throws.size() >= items.size():
					finish_job("landed all basket throws")

	func _tick_cart() -> void:
		if is_instance_valid(cart) and cart.arrived:
			finish_job("pushed cart through door")

	func _tick_sledge() -> void:
		if is_instance_valid(sledge) and sledge.arrived:
			finish_job("pulled sledge onto bay")

	func _tick_pair() -> void:
		if not is_instance_valid(_pair_dest):
			return
		# Auto-accept if holding BOTH and right on top of the twin stand!
		if hands.is_holding(target_item) and hands.is_holding(second_item):
			if hero.global_position.distance_to(_pair_dest.global_position) < 1.35:
				_complete_two_hands_pair()

	func _tick_chain() -> void:
		# Award intermediate sub-step progress when station finishes!
		for i in stations.size():
			var st: Props.WorkStation = stations[i]
			if is_instance_valid(st) and st.state_mode == "ready" and _step_done <= i:
				award_step("finished station %d" % (i + 1))

	# ---- TRUTHFUL CONTINUOUS WANTS() FOR TEACHER ----
	func _want_deliver(what_id: String, item: Props.CarryProp, dst: Vector3, dst_node: Node3D = null, press_at_dst := "") -> Dictionary:
		if not is_instance_valid(item):
			return {}
		var held: bool = hands.is_holding(item)
		var g_btn := _grab_btn()
		var r_btn := press_at_dst if press_at_dst != "" else _release_btn(item)
		if not held:
			var dist_item := hero.global_position.distance_to(item.global_position)
			var w := {
				"what": what_id, "verb": "take", "at": item, "radius": 0.9,
				"far": func():
					if not is_instance_valid(item):
						return 0.0
					if hands.is_holding(item):
						return hero.global_position.distance_to(dst)
					return hero.global_position.distance_to(item.global_position) + item.global_position.distance_to(dst) + 2.4
			}
			if dist_item < 1.85:
				w["press"] = g_btn
			return w
		else:
			var dist_dst := hero.global_position.distance_to(dst)
			var w := {
				"what": what_id, "verb": "put", "at": dst_node if is_instance_valid(dst_node) else dst, "radius": 0.9,
				"far": func():
					if not is_instance_valid(item):
						return 0.0
					if hands.is_holding(item):
						return hero.global_position.distance_to(dst)
					return hero.global_position.distance_to(item.global_position) + item.global_position.distance_to(dst) + 2.4
			}
			if dist_dst < 2.1:
				w["press"] = r_btn
			return w

	func get_want() -> Dictionary:
		if done or not is_instance_valid(hero):
			return {}
		match kind:
			"place_exact", "hang_hook", "insert_slot", "lay_table":
				for i in spots.size():
					var sp: Props.DropSpot = spots[i]
					if sp.items_placed.size() < sp.max_items:
						var it: Props.CarryProp = sp.accept_rule.get("item")
						if is_instance_valid(it):
							return _want_deliver("%s_%d" % [kind, i], it, sp.global_position, sp)
			"deliver_to_person":
				if is_instance_valid(target_item) and is_instance_valid(npc):
					return _want_deliver("deliver_npc_%d" % _npc_queue.size(), target_item, npc.global_position, npc)
			"sort_bins":
				for i in items.size():
					var it: Props.CarryProp = items[i]
					if not is_instance_valid(it) or it.get_meta("locked_in_place", false):
						continue
					for sp in spots:
						if sp.accepts(it):
							return _want_deliver("sort_%d" % i, it, sp.global_position, sp)
			"stack_three":
				if stack_settled.size() >= 3:
					return {"what": "stack_hold", "verb": "wait", "at": hero.global_position, "radius": 1.0, "far": func(): return maxf(0.0, 0.65 - stack_hold_t) * 4.0}
				for i in items.size():
					var it: Props.CarryProp = items[i]
					if not is_instance_valid(it) or it in stack_settled:
						continue
					return _want_deliver("stack_%d" % i, it, stack_pad_pos)
			"balance_scale":
				if not is_instance_valid(scale_node):
					return {}
				if scale_node.current_kg == scale_node.target_kg:
					return {"what": "scale_hold", "verb": "wait", "at": hero.global_position, "radius": 1.0, "far": func(): return maxf(0.0, 0.75 - scale_node.hold_t) * 4.0}
				if scale_node.current_kg > scale_node.target_kg and scale_node.placed.size() > 0:
					var over: Props.CarryProp = scale_node.placed[-1]
					return _want_deliver("scale_rem", over, room.spawn)
				var need := scale_node.target_kg - scale_node.current_kg
				var best: Props.CarryProp = null
				for it in items:
					if is_instance_valid(it) and it not in scale_node.placed and it.weight_kg <= need:
						if best == null or it.weight_kg > best.weight_kg:
							best = it
				if best != null:
					return _want_deliver("scale_add_%d" % best.weight_kg, best, scale_node.global_position, scale_node)
			"throw_basket":
				for i in items.size():
					var it: Props.CarryProp = items[i]
					if not is_instance_valid(it) or it in scored_throws:
						continue
					if not hands.is_holding(it):
						return _want_deliver("throw_%d" % i, it, throw_line)
					else:
						var d_line := hero.global_position.distance_to(throw_line)
						var to_b := Vector3(basket_pos.x - hero.global_position.x, 0.0, basket_pos.z - hero.global_position.z).normalized()
						var fwd: Vector3 = (Basis(Vector3.UP, hero.view) * Vector3.FORWARD) if first_person else hero.forward()
						var aligned := Vector3(fwd.x, 0.0, fwd.z).normalized().dot(to_b) > 0.78
						var w := {
							"what": "throw_%d" % i, "verb": "throw",
							"at": basket_pos if d_line < 1.05 else throw_line, "radius": 0.6,
							"far": func():
								if not is_instance_valid(it):
									return 0.0
								if it in scored_throws:
									return 0.0
								return hero.global_position.distance_to(throw_line) + 1.2
						}
						if d_line < 1.25 and aligned:
							w["press"] = "b"
						return w
			"pour_to_mark":
				if not is_instance_valid(target_item) or not is_instance_valid(vessel):
					return {}
				if not hands.is_holding(target_item):
					return _want_deliver("pour_job", target_item, vessel.global_position, vessel)
				var near_v := hero.global_position.distance_to(vessel.global_position) < 2.35
				var mid_fill := 0.5 * (vessel.min_fill + vessel.max_fill)
				var w := {
					"what": "pour_job", "verb": "pour", "at": vessel, "radius": 1.4,
					"far": func():
						if vessel.done:
							return 0.0
						var dist_v := maxf(0.0, hero.global_position.distance_to(vessel.global_position) - 1.55)
						if vessel.fill >= vessel.min_fill and vessel.fill <= vessel.max_fill:
							return dist_v + (0.35 - vessel.hold_ok_t) * 2.5
						return dist_v + absf(mid_fill - vessel.fill) * 9.0 + 0.8
				}
				if near_v and (vessel.fill < vessel.min_fill or vessel.fill > vessel.max_fill):
					w["press"] = "x"
				return w
			"steady_tray":
				if is_instance_valid(tray) and is_instance_valid(_tray_dest):
					var held: bool = hands.is_holding(tray)
					if not held:
						return _want_deliver("tray_job", tray, _tray_dest.global_position, _tray_dest)
					var dst := _tray_dest.global_position
					var w := {
						"what": "tray_job", "verb": "put", "at": _tray_dest, "radius": 1.0,
						"far": func():
							if not hands.is_holding(tray):
								return hero.global_position.distance_to(tray.global_position) + tray.global_position.distance_to(dst) + 3.0
							return hero.global_position.distance_to(dst) + tray.tilt * 3.8
					}
					if hero.global_position.distance_to(dst) < 2.1:
						w["press"] = _release_btn(tray)
					return w
			"push_cart":
				if is_instance_valid(door) and not door.is_open:
					var d_door := hero.global_position.distance_to(door.global_position)
					var w := {"what": "cart_door", "verb": "open", "at": door, "radius": 1.4, "far": func(): return hero.global_position.distance_to(door.global_position)}
					if d_door < 2.3:
						w["press"] = "x"
					return w
				if is_instance_valid(cart):
					var cp := cart.global_position
					var wp := cart.doorway_pos if (cart.doorway_pos != Vector3.INF and cp.z > cart.doorway_pos.z + 0.3) else cart.target_bay
					var dir := Vector3(wp.x - cp.x, 0.0, wp.z - cp.z).normalized()
					if dir.length_squared() < 0.01:
						dir = Vector3.FORWARD
					var push_pt := cp - dir * 0.95
					return {
						"what": "cart_push", "verb": "push", "at": cp + dir * 0.4, "radius": 0.3,
						"far": func():
							var cur_p := cart.global_position
							var to_bay := Vector2(cart.target_bay.x - cur_p.x, cart.target_bay.z - cur_p.z).length()
							var to_behind := Vector2(hero.global_position.x - push_pt.x, hero.global_position.z - push_pt.z).length()
							return 2.6 * to_bay + minf(to_behind, 4.0)
					}
			"pull_sledge":
				if not is_instance_valid(sledge):
					return {}
				if hands.hitched_sledge != sledge:
					var d_sl := hero.global_position.distance_to(sledge.global_position)
					var w := {
						"what": "sledge_job", "verb": "pull", "at": sledge, "radius": 1.3,
						"far": func():
							var b_d := Vector2(sledge.target_bay.x - sledge.global_position.x, sledge.target_bay.z - sledge.global_position.z).length()
							if hands.hitched_sledge == sledge:
								return 2.0 * b_d
							return 2.0 * b_d + hero.global_position.distance_to(sledge.global_position) + 2.5
					}
					if d_sl < 2.2:
						w["press"] = "x"
					return w
				else:
					var dir := Vector3(sledge.target_bay.x - sledge.global_position.x, 0.0, sledge.target_bay.z - sledge.global_position.z).normalized()
					var lead := sledge.target_bay + dir * 1.45
					return {
						"what": "sledge_job", "verb": "pull", "at": lead, "radius": 0.6,
						"far": func():
							var b_d := Vector2(sledge.target_bay.x - sledge.global_position.x, sledge.target_bay.z - sledge.global_position.z).length()
							return 2.0 * b_d + 0.35 * hero.global_position.distance_to(lead)
					}
			"two_hands_pair":
				if not hands.is_holding(target_item):
					var d1 := hero.global_position.distance_to(target_item.global_position)
					var w := {"what": "pair_l", "verb": "take", "at": target_item, "radius": 0.9, "far": func(): return 0.0 if hands.is_holding(target_item) else hero.global_position.distance_to(target_item.global_position) + 1.5}
					if d1 < 1.9:
						w["press"] = "zl" if first_person else "x"
					return w
				if not hands.is_holding(second_item):
					var d2 := hero.global_position.distance_to(second_item.global_position)
					var w := {"what": "pair_r", "verb": "take", "at": second_item, "radius": 0.9, "far": func(): return 0.0 if hands.is_holding(second_item) else hero.global_position.distance_to(second_item.global_position) + 1.5}
					if d2 < 1.9:
						w["press"] = "zr" if first_person else "x"
					return w
				var dp := hero.global_position.distance_to(_pair_dest.global_position)
				var w := {"what": "pair_go", "verb": "put", "at": _pair_dest, "radius": 1.0, "far": func(): return hero.global_position.distance_to(_pair_dest.global_position)}
				if dp < 2.2:
					w["press"] = "x"
				return w
			"unpack_box":
				if is_instance_valid(crate) and not crate.opened:
					var dc := hero.global_position.distance_to(crate.global_position)
					var w := {"what": "unpack_open", "verb": "open", "at": crate, "radius": 1.2, "far": func(): return hero.global_position.distance_to(crate.global_position)}
					if dc < 2.1:
						w["press"] = "x"
					return w
				for i in spots.size():
					var sp: Props.DropSpot = spots[i]
					if sp.items_placed.size() < sp.max_items:
						for it in items:
							if is_instance_valid(it) and not it.get_meta("locked_in_place", false) and sp.accepts(it):
								return _want_deliver("unpack_%d" % i, it, sp.global_position, sp)
			"return_wrong":
				if return_stage == 0 and is_instance_valid(wrong_item):
					return _want_deliver("ret_wrong", wrong_item, spots[0].global_position, spots[0])
				if is_instance_valid(right_item):
					return _want_deliver("ret_right", right_item, spots[1].global_position, spots[1])
			"multi_step_chain":
				if chain_kind == "unlock_fetch":
					if is_instance_valid(door) and not door.is_open:
						return _want_deliver("chain_unlock", key_item, door.global_position, door, "x")
					return _want_deliver("chain_fetch", target_item, spots[0].global_position, spots[0])
				# 2-station -> final drop spot chain
				for i in stations.size():
					var st: Props.WorkStation = stations[i]
					if st.state_mode == "working":
						return {"what": "chain_wait_%d" % i, "verb": "wait", "at": st, "radius": 2.0, "far": func(): return maxf(0.0, st.timer) * 3.0}
				if target_item.state == stations[0].accept_state:
					return _want_deliver("chain_s0", target_item, stations[0].global_position, stations[0])
				if target_item.state == stations[1].accept_state:
					return _want_deliver("chain_s1", target_item, stations[1].global_position, stations[1])
				return _want_deliver("chain_end", target_item, spots[0].global_position, spots[0])
		return {}
