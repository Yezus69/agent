extends "res://yard/game.gd"
## Orders Up! — Full dinner-rush 3D restaurant kitchen game across three escalating evenings.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const Recipes := preload("res://play/orders_up/recipes.gd")
const Items := preload("res://play/orders_up/kitchen_items.gd")
const Actors := preload("res://play/orders_up/actors.gd")
const Builder := preload("res://play/orders_up/kitchen_builder.gd")
const TicketHud := preload("res://play/orders_up/ticket_hud.gd")

var hero: CharacterBody3D
var cam: Camera3D
var hud: CanvasLayer
var ticket_hud: CanvasLayer
var theme: Dictionary = {}
var layout_info: Dictionary = {}

# World objects
var stations := []
var sliding_counters := []
var rats := []
var diners := []
var colleague: CharacterBody3D = null
var extinguisher: Node3D = null
var kitchen_center := Vector3.ZERO
var kitchen_aisle_points := []
var floor_zones := []
var repick_item: Node3D = null
var sink_plate_pool := []

# Progression across 3 evenings
var evening := 1
var evening_cash := 0
var evening_goal := 45
var bank_cash := 0
var missed_goals := 0
var shift_left := 110.0
var clock := 0.0
var upgrades := {}
var orders := []
var next_order_id := 1
var order_spawn_t := 0.0
var critic_ordered := false
var critic_served := false
var pantry_seen_before := false
var dirty_queue := []  # [{t: float, table: Station}]

# Troubles state
var power_on := true
var power_cut_t := 35.0
var rat_spawn_t := 18.0
var flare_t := 42.0
var colleague_helpful := true
var trouble_power := true
var trouble_rats := true
var trouble_flares := true
var trouble_slider := true

# Want stability (avoid oscillating between orders)
var focus_order_id := -1
var steps_treated := {}
var last_y_press := -9.0
var shift_ending := false
var total_served := 0
var evening_gain_given := 0.0


func about() -> Dictionary:
	return {
		"title": "Orders Up!",
		"manual": "Run a bustling restaurant kitchen across three escalating evenings! Read the order tickets at the top: grab raw ingredients from crates, chop on boards, fry in pans, boil in pots, bake in the oven, combine onto clean plates, and serve the matching colored table. Wash dirty plates at the sink, dump overflowing rubbish in the alley dumpster, grab the red extinguisher to put out fires, flip the pantry breaker during power cuts, and swat stealing rats with B. Fetch the golden Pantry Reserve to make the Food Critic's exact dish! Buy upgrades between evenings — miss two goals and the place is closed.",
		"buttons": {
			"a": "jump / confirm menu",
			"b": "throw item / swat rats",
			"x": "take, chop, cook, plate, serve, wash, use",
			"r": "dash / sprint",
			"y": "call or direct colleague chef",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 6,
	}


func build(r: RandomNumberGenerator) -> void:
	theme = Recipes.THEMES[r.randi() % Recipes.THEMES.size()]
	Lib.style = theme.style

	# Roll trouble personality for this layout
	colleague_helpful = r.randf() < lerpf(0.75, 0.25, Yard.hard)
	trouble_power = true
	trouble_rats = true
	trouble_flares = true
	trouble_slider = true

	var builder := Builder.new()
	layout_info = builder.build(self, r, theme)
	kitchen_center = layout_info.kitchen_center
	kitchen_aisle_points = layout_info.aisle_points
	floor_zones = layout_info.floor_zones

	# Player Chef
	var chef_models := ["ultimate_animated_characters/chef_hat", "ultimate_animated_characters/chef_male", "ultimate_animated_characters/chef_female"]
	var my_idx := r.randi() % chef_models.size()
	var col_idx := (my_idx + 1) % chef_models.size()
	hero = Hero.new("platformer", {
		"model": chef_models[my_idx],
		"tall": 1.68,
		"wide": 0.32,
		"run": 6.4,
		"walk": 3.0,
		"sneak": 1.5,
		"sprint": 8.4,
		"stamina": 4.5,
		"roll": 3.8,
		"roll_time": 0.34,
		"roll_safe": 0.24,
		"jump": 1.35,
		"jumps": 1,
		"long_jump": 0.0,
		"high_jump": 0.0,
		"wall_slide": 0.0,
		"wall_jump": false,
		"ledge": false,
		"pound": 0.0,
		"stomp": 0.0,
		"crouch": false,
		"carry": "front",
		"throw": 9.5,
		"weapon": "fists",
		"power": 0.5,
		"reach": 1.65,
		"heavy": 0.0,
		"lives": 3,
		"bottom": -12.0,
		"buttons": {"jump": "a", "strike": "b", "throw": "b", "use": "x", "dodge": "r", "sprint": "r"},
	})
	hero.position = layout_info.start
	add_child(hero)

	# Above-and-behind camera (unobstructed view of kitchen, dining room & mezzanine, with free right-stick rotation!)
	cam = Cam.new(hero, {
		"kind": "behind",
		"distance": 5.6,
		"height": 1.32,
		"tilt": -0.46,
		"lowest": -0.62,
		"highest": -0.15,
		"fov": 58.0,
		"drift": 0.28,
		"lag": 0.09,
		"turns": true,
	})
	add_child(cam)

	# Dress room lighting & vibrant color-preserving style (keeps food/table colors unmistakable across lives!)
	var light_choice: String = theme.lights[r.randi() % theme.lights.size()]
	var fill_lvl := 0.62 if light_choice == "daylight" else 0.78
	Look.dress(self, r, {"where": "room", "light": light_choice, "style": ["real", "painted", "cel", "clay", "lowpoly"], "fill": fill_lvl, "self": 0.20})

	# Colleague Sous-Chef
	colleague = Actors.SousChef.new()
	add_child(colleague)
	colleague.setup(self, layout_info.colleague_home, colleague_helpful, chef_models[col_idx])

	# HUDs (kit HUD + custom Ticket Strip HUD)
	hud = Hud.new(theme.hud, {
		"hearts": 5,
		"pause": false,
		"map": false,
		"compass": false,
		"at": {"health": "bl", "lives": "bl", "goal": "bc", "stamina": "me"},
	})
	add_child(hud)
	ticket_hud = TicketHud.new()
	add_child(ticket_hud)
	ticket_hud.setup(self)

	_start_evening(1)


# ===================================================================================================
# EVENING PROGRESSION, ORDERS & UPGRADE SHOP
# ===================================================================================================
func _start_evening(num: int) -> void:
	evening = num
	evening_cash = 0
	evening_gain_given = 0.0
	shift_ending = false
	critic_ordered = false
	critic_served = false
	orders.clear()
	dirty_queue.clear()
	focus_order_id = -1
	steps_treated.clear()

	# Clear leftover rats, fires, half-cooked food & bus tables cleanly between evenings!
	for rat in rats:
		if is_instance_valid(rat):
			Yard.forget(rat)
			rat.queue_free()
	rats.clear()
	if is_instance_valid(hero) and hero.hands.holds != null:
		var held_now = hero.hands.holds
		hero.hands.holds = null
		if held_now == extinguisher:
			redock_extinguisher(held_now)
		elif is_instance_valid(held_now):
			if held_now.kind in ["plate", "dirty_plate"]:
				held_now.kind = "plate"
				held_now.dish_id = ""
				held_now.dish_name = ""
				held_now.plated_tokens.clear()
				held_now.refresh_visual()
				sink_plate_pool.append(held_now)
			else:
				Yard.forget(held_now)
				held_now.queue_free()
	for st in stations:
		if is_instance_valid(st):
			st.extinguish()
			st.pot_tokens.clear()
			st.pot_dish = {}
			st.pot_burnt = false
			st.progress = 0.0
			st.burn_timer = 0.0
			st.work_hold = 0.0
			st._refresh_pot_visual()
			st._update_ring(0.0, false)
			if st.kind != "extinguisher_rack" and st.item != null and is_instance_valid(st.item):
				var it = st.item
				st.item = null
				if it == extinguisher:
					redock_extinguisher(it)
				elif it.kind in ["plate", "dirty_plate"]:
					it.kind = "plate"
					it.dish_id = ""
					it.dish_name = ""
					it.plated_tokens.clear()
					it.refresh_visual()
					it.visible = false
					sink_plate_pool.append(it)
				else:
					Yard.forget(it)
					it.queue_free()
			if st.kind == "dish_rack":
				st.clean_plates = maxi(st.clean_plates, 4 + (1 if has_upgrade("washer") else 0))
				st._refresh_stack()
	# Re-place recycled clean plates onto counters/rack cleanly for the new evening
	if evening > 1:
		for st in stations:
			if is_instance_valid(st) and st.kind in ["counter", "dish_rack"] and st.item == null and not sink_plate_pool.is_empty():
				var pl: Node3D = sink_plate_pool.pop_front()
				if is_instance_valid(pl):
					pl.visible = true
					st.item = pl
					pl.set_on_station(st, st.slot_world_pos())
	if not power_on:
		restore_power(true)
	if is_instance_valid(hero):
		hero.heal(1.0)
		hero.put(layout_info.start)

	# Scale shift length and money goals with evening & Yard.hard!
	var hard_k := Yard.hard
	match evening:
		1:
			evening_goal = int(round(lerpf(38.0, 62.0, hard_k)))
			shift_left = lerpf(120.0, 88.0, hard_k)
			rat_spawn_t = lerpf(40.0, 16.0, hard_k)
			power_cut_t = lerpf(85.0, 38.0, hard_k)
			flare_t = 999.0
			_set_sliding_speed(0.75)
			hud.say("Night 1: %s — Earn $%d!" % [theme.name, evening_goal], "ringing-bell")
		2:
			evening_goal = int(round(lerpf(50.0, 86.0, hard_k)))
			shift_left = lerpf(135.0, 96.0, hard_k)
			rat_spawn_t = lerpf(32.0, 14.0, hard_k)
			power_cut_t = lerpf(58.0, 26.0, hard_k)
			flare_t = lerpf(62.0, 30.0, hard_k)
			_set_sliding_speed(1.15)
			hud.say("Night 2: Friday Rush! Earn $%d!" % evening_goal, "ringing-bell")
		_:
			evening_goal = int(round(lerpf(68.0, 114.0, hard_k)))
			shift_left = lerpf(155.0, 112.0, hard_k)
			rat_spawn_t = lerpf(26.0, 12.0, hard_k)
			power_cut_t = lerpf(52.0, 24.0, hard_k)
			flare_t = lerpf(52.0, 24.0, hard_k)
			_set_sliding_speed(1.45)
			hud.say("Night 3: Critic's Gala! Serve the Critic & earn $%d!" % evening_goal, "crown")

	# On Evening 1, place 3 pre-staged physical RigidBody3D plates & starter ingredients on counters!
	if evening == 1:
		var spawned := 0
		for st in stations:
			if is_instance_valid(st) and st.kind == "counter" and st.item == null and spawned < 2:
				var pl := Items.KitchenItem.new()
				add_child(pl)
				pl.setup(self, "plate", "", "raw", st.slot_world_pos())
				st.item = pl
				pl.set_on_station(st, st.slot_world_pos())
				spawned += 1
		var rack0 := _find_station("dish_rack")
		if rack0 != null and rack0.item == null and rack0.clean_plates > 0:
			rack0.clean_plates -= 1
			rack0._refresh_stack()
			var rpl := Items.KitchenItem.new()
			add_child(rpl)
			rpl.setup(self, "plate", "", "raw", rack0.slot_world_pos())
			rack0.item = rpl
			rpl.set_on_station(rack0, rack0.slot_world_pos())
		var bd0 := _find_station("chop_board")
		if bd0 != null and bd0.item == null:
			var first_tok: String = theme.recipes[0].needs[0]
			var parts := Recipes.split_token(first_tok)
			if parts[1] == "chopped":
				var raw_it := Items.KitchenItem.new()
				add_child(raw_it)
				raw_it.setup(self, "food", parts[0], "raw", bd0.slot_world_pos())
				bd0.item = raw_it
				raw_it.set_on_station(bd0, bd0.slot_world_pos())

	# Spawn first 2 orders immediately so the kitchen starts bustling!
	_spawn_order(false)
	if evening == 3:
		_spawn_order(true)  # Critic's signature dish right from the start of Night 3!
	else:
		_spawn_order(false)
	order_spawn_t = 12.0
	_update_goal_text()


func _set_sliding_speed(mult: float) -> void:
	for s in sliding_counters:
		if is_instance_valid(s):
			s.slide_speed = 1.1 * mult


func _spawn_order(force_critic := false) -> void:
	if orders.size() >= 4:
		return
	var free_tables := []
	var critic_table: Node3D = null
	for st in stations:
		if is_instance_valid(st) and st.kind == "table":
			var busy := orders.any(func(o): return o.table == st)
			if not busy:
				if st.is_critic_table:
					critic_table = st
				else:
					free_tables.append(st)

	var is_crit := force_critic and critic_table != null
	if not is_crit and evening >= 2 and not critic_ordered and critic_table != null and evening_cash >= evening_goal / 3:
		is_crit = true

	var target_table: Node3D = critic_table if is_crit else (free_tables[Yard.r.randi() % free_tables.size()] if not free_tables.is_empty() else null)
	if target_table == null:
		return

	var rec: Dictionary
	if is_crit:
		critic_ordered = true
		rec = theme.recipes[3]  # Signature Critic Bake using Pantry Reserve!
		hud.say("The Food Critic ordered %s! Fetch the Pantry Reserve!" % rec.name, "crown")
	else:
		var pool_size := 2 if evening == 1 and orders.is_empty() else 3
		rec = theme.recipes[Yard.r.randi() % pool_size]

	var max_t: float = rec.patience * lerpf(1.45, 0.85, Yard.hard)
	orders.append({
		"id": next_order_id,
		"recipe": rec,
		"table": target_table,
		"table_id": target_table.table_id,
		"table_color": target_table.table_color,
		"critic": is_crit,
		"price": rec.price,
		"time_left": max_t,
		"max_time": max_t,
	})
	next_order_id += 1
	if target_table.diner_actor and is_instance_valid(target_table.diner_actor):
		target_table.diner_actor.react("wave")


func try_serve_table(table_st: Node, plate: Node) -> bool:
	var match_idx := -1
	for i in orders.size():
		var o: Dictionary = orders[i]
		if o.table == table_st and o.recipe.id == plate.dish_id:
			match_idx = i
			break
	if match_idx < 0:
		# Wrong table or wrong dish!
		evening_cash = maxi(0, evening_cash - 5)
		hud.say("Wrong dish for %s! -$5" % ("Critic" if table_st.is_critic_table else "Table %d" % (table_st.table_id + 1)), "cancel")
		if table_st.diner_actor:
			table_st.diner_actor.react("wave")
		return false

	var ord: Dictionary = orders[match_idx]
	orders.remove_at(match_idx)
	if focus_order_id == ord.id:
		focus_order_id = -1

	var speed_bonus := int(round(ord.price * 0.25 * clampf(ord.time_left / ord.max_time, 0.0, 1.0)))
	var earned: int = ord.price + speed_bonus
	evening_cash += earned
	bank_cash += earned
	total_served += 1
	Yard.did("serve")
	if ord.time_left > ord.max_time * 0.25:
		Yard.did("in time")

	if ord.critic:
		critic_served = true
		hud.say("CRITIC DELIGHTED! +$%d!" % earned, "crown")
		Marks.burst(self, table_st.slot_world_pos() + Vector3(0, 0.5, 0), "stars", 1.4, Color("ffd84a"))
	else:
		hud.say("Order served! +$%d" % earned, "coins")
		Marks.burst(self, table_st.slot_world_pos() + Vector3(0, 0.35, 0), "stars", 0.9, Color("66f07a"))
	hud.pop("+$%d" % earned, table_st.slot_world_pos() + Vector3(0, 0.8, 0), Color("ffd84a"))

	if table_st.diner_actor:
		table_st.diner_actor.react("cheer" if ord.critic else "eat")

	# Schedule turning the served dish on the table into a dirty plate after diner finishes eating!
	dirty_queue.append({"t": 4.2, "table": table_st, "plate": plate})
	add_waste(0.32)

	# Award smooth progress gain toward this evening's share!
	var ev_share := _evening_target_share()
	var cash_frac := clampf(float(evening_cash) / float(evening_goal), 0.0, 1.0)
	var desired_ev_gain := ev_share * cash_frac * (0.85 if (evening == 3 and not critic_served) else 0.95)
	if desired_ev_gain > evening_gain_given + 0.005:
		var delta := desired_ev_gain - evening_gain_given
		evening_gain_given += delta
		Yard.gain(delta, "served %s" % ord.recipe.name)

	_check_evening_complete()
	if not shift_ending and orders.size() < 2:
		_spawn_order(false)
	_update_goal_text()
	return true


func _evening_target_share() -> float:
	match evening:
		1: return 0.28
		2: return 0.30
		_: return maxf(0.34, 1.0 - Yard.progress)


func _check_evening_complete() -> void:
	if shift_ending:
		return
	var need_critic := (evening == 3)
	if evening_cash >= evening_goal and (not need_critic or critic_served):
		shift_ending = true
		var rem := maxf(0.0, _evening_target_share() - evening_gain_given)
		if evening == 3:
			rem = maxf(0.0, 1.0 - Yard.progress)
			if rem > 0.0001:
				Yard.gain(rem, "won Saturday Critic's Gala")
			hud.finish(true, "5-STAR RESTAURANT!", "Total earned: $%d (%d dishes)" % [bank_cash, total_served], func(): Yard.over(true, "won all three evenings"))
		else:
			if rem > 0.0001:
				evening_gain_given += rem
				Yard.gain(rem, "passed Evening %d" % evening)
			_open_upgrade_shop()


func _on_evening_timeout() -> void:
	if shift_ending:
		return
	shift_ending = true
	if evening_cash >= evening_goal and (evening < 3 or critic_served):
		_check_evening_complete()
		return
	missed_goals += 1
	hud.say("Evening %d goal missed! (%d/2 strikes)" % [evening, missed_goals], "cancel")
	if missed_goals >= 2:
		hud.finish(false, "RESTAURANT CLOSED!", "Missed two evening goals.", func(): Yard.over(false, "missed two evening goals"))
		return
	if evening == 3:
		# One last Encore Night 3!
		hud.talk("Health Inspector", ["You missed the Critic's Gala target — strike 1 of 2!", "One last Encore Evening! Hit the goal and serve the Critic or we close the doors!"], func(): _start_evening(3))
	else:
		_open_upgrade_shop()


func _open_upgrade_shop() -> void:
	var avail := _available_upgrades()
	var lines := []
	for u in avail:
		var can_pay: bool = bank_cash >= u.cost
		lines.append(["%s — %s" % [u.name, u.desc], "$%d" % u.cost if can_pay else "Need $%d" % u.cost, u.icon])
	lines.append(["Save Cash & Start Night %d" % (evening + 1), "Free", "play-button"])
	hud.choose("Night %d Equipment Shop (Bank: $%d)" % [evening, bank_cash], lines, func(idx: int):
		if idx >= 0 and idx < avail.size():
			var u: Dictionary = avail[idx]
			if bank_cash >= u.cost:
				bank_cash -= u.cost
				upgrades[u.id] = true
				_apply_upgrade(u.id)
				Yard.did("buy")
				Yard.gain(0.04, "bought " + u.name)
				hud.say("Bought %s!" % u.name, u.icon)
		_start_evening(evening + 1)
	, "$%d" % bank_cash)


func _available_upgrades() -> Array:
	var out := []
	for u in Recipes.UPGRADES:
		if not upgrades.has(u.id):
			out.append(u)
	return out


func _apply_upgrade(id: String) -> void:
	match id:
		"shoes":
			if is_instance_valid(hero):
				hero.s.run *= 1.2
				hero.s.sprint *= 1.18
				hero.s.roll *= 1.15
		"washer":
			add_clean_plate()


func has_upgrade(id: String) -> bool:
	return upgrades.has(id)


func _best_shop_choice() -> int:
	var avail := _available_upgrades()
	for i in avail.size():
		if bank_cash >= avail[i].cost:
			return i
	return avail.size()  # "Save Cash & Start Next Night"


# ===================================================================================================
# KITCHEN EVENTS, TROUBLES & HELPERS
# ===================================================================================================
func queue_repick(it: Node3D) -> void:
	repick_item = it


func recipe_by_id(id: String) -> Dictionary:
	for rec in theme.recipes:
		if rec.id == id:
			return rec
	return theme.recipes[0]


func floor_height_at(pos: Vector3) -> float:
	for z in floor_zones:
		if z.rect.has_point(Vector2(pos.x, pos.z)):
			return z.y
	return 0.0


func foam_rate() -> float:
	return 1.35 if has_upgrade("safety") else 0.95


func add_clean_plate() -> void:
	for st in stations:
		if is_instance_valid(st) and st.kind == "dish_rack":
			st.clean_plates += 1
			st._refresh_stack()
			return


func recycle_dirty_plate_at_sink(dp: Node3D, sink_st: Node3D) -> void:
	dp.set_on_station(sink_st, sink_st.slot_world_pos() + Vector3(0, -0.18, 0))
	dp.visible = false
	sink_plate_pool.append(dp)


func finish_wash_plate() -> void:
	var rack := _find_station("dish_rack")
	while not sink_plate_pool.is_empty():
		var dp: Node3D = sink_plate_pool.pop_front()
		if is_instance_valid(dp):
			dp.kind = "plate"
			dp.dish_id = ""
			dp.dish_name = ""
			dp.plated_tokens.clear()
			dp.visible = true
			dp.refresh_visual()
			if rack != null and rack.item == null:
				rack.item = dp
				dp.set_on_station(rack, rack.slot_world_pos())
			else:
				var fc := _find_empty_counter()
				if fc != null:
					fc.item = dp
					dp.set_on_station(fc, fc.slot_world_pos())
				else:
					add_clean_plate()
					dp.visible = false
					sink_plate_pool.append(dp)
			return
	add_clean_plate()


func return_dirty_plate(dp: Node3D, near_table: Node3D = null) -> void:
	if not is_instance_valid(dp):
		spawn_dirty_plate_at_return(near_table)
		return
	# Leave dirty plate right on the dining table (authentic restaurant busing, and keeps moved RigidBody3D at table!)
	if is_instance_valid(near_table) and near_table.item == null:
		near_table.item = dp
		dp.set_on_station(near_table, near_table.slot_world_pos())
		return
	var drop_st: Node3D = null
	for st in stations:
		if is_instance_valid(st) and st.kind == "counter" and st.item == null and not st.on_fire:
			drop_st = st
			break
	if drop_st != null:
		drop_st.item = dp
		dp.set_on_station(drop_st, drop_st.slot_world_pos())
	else:
		dp.release_to_world(kitchen_center + Vector3(0, 0.3, 0))


func spawn_dirty_plate_at_return(near_table: Node3D = null) -> void:
	var dp := Items.KitchenItem.new()
	add_child(dp)
	dp.setup(self, "dirty_plate", "", "raw", kitchen_center + Vector3(0, 0.5, 0))
	return_dirty_plate(dp, near_table)


func on_plate_broken(pl: Node3D) -> void:
	Yard.forget(pl)
	pl.queue_free()
	hud.say("Plate broke! Replacement sent to Sink", "cancel")
	for st in stations:
		if is_instance_valid(st) and st.kind == "sink":
			st.dirty_plates += 1
			st._refresh_stack()
			return


func add_waste(amount: float) -> void:
	for st in stations:
		if is_instance_valid(st) and st.kind == "trash_bin":
			if st.active_rubbish != null and is_instance_valid(st.active_rubbish):
				return
			st.waste_level = minf(1.0, st.waste_level + amount)
			if st.waste_level >= 1.0:
				st.waste_level = 0.0
				var bag := Items.KitchenItem.new()
				add_child(bag)
				var at: Vector3 = st.stand_pos() + Vector3(0, 0.2, 0)
				bag.setup(self, "rubbish", "", "raw", at)
				st.active_rubbish = bag
				Marks.burst(self, at + Vector3(0, 0.4, 0), "smoke", 0.8, Color("6cb848"))
				hud.say("Rubbish full! Carry the bag out to the Dumpster!", "trash-can")
			return


func on_rubbish_dumped(_bag: Node3D) -> void:
	evening_cash += 8
	bank_cash += 8
	Yard.did("sort")
	Yard.treat("rubbish cleared")
	hud.say("Rubbish cleared! +$8 hygiene bonus", "trash-can")
	_check_evening_complete()


func on_fire_started(st: Node3D) -> void:
	hud.say("FIRE! Grab the red Fire Extinguisher!", "fire")
	if cam:
		cam.shake(0.28)


func on_fire_extinguished(_st: Node3D) -> void:
	Yard.treat("fire extinguished")
	hud.say("Fire put out!", "shield")


func spread_fire_from(src: Node3D) -> void:
	for st in stations:
		if is_instance_valid(st) and st != src and not st.on_fire and st.kind in ["counter", "chop_board", "stove_fry", "stove_boil", "oven"]:
			if st.global_position.distance_to(src.global_position) < 2.2:
				st.ignite()
				return


func redock_extinguisher(ext: Node3D) -> void:
	for st in stations:
		if is_instance_valid(st) and st.kind == "extinguisher_rack":
			st.item = ext
			ext.set_on_station(st, st.slot_world_pos())
			return


func trigger_power_cut() -> void:
	if not power_on:
		return
	power_on = false
	Yard.did("night falls")
	for l in layout_info.lamps:
		if is_instance_valid(l):
			l.on = false
	for l in layout_info.emergency_lamps:
		if is_instance_valid(l):
			l.on = true
	for st in stations:
		if is_instance_valid(st) and st.kind in ["breaker", "oven", "sink"]:
			st.set_powered(false)
	hud.say("POWER CUT! Flip the Breaker Box in the Pantry!", "power-lightning")
	if cam:
		cam.shake(0.22)


func restore_power(silent := false) -> void:
	power_on = true
	for l in layout_info.lamps:
		if is_instance_valid(l):
			l.on = true
	for l in layout_info.emergency_lamps:
		if is_instance_valid(l):
			l.on = false
	for st in stations:
		if is_instance_valid(st) and st.kind in ["breaker", "oven", "sink"]:
			st.set_powered(true)
	if not silent:
		Yard.did("lever")
		if pantry_seen_before:
			Yard.did("come back with it")
		pantry_seen_before = true
		Yard.treat("power restored")
		hud.say("Power restored!", "power-lightning")


func toggle_sliding_counters() -> void:
	for s in sliding_counters:
		if is_instance_valid(s):
			s.slide_paused = not s.slide_paused
	hud.say("Sliding counter " + ("paused" if sliding_counters and sliding_counters[0].slide_paused else "running"), "gears")


func spawn_rat() -> void:
	var max_rats := 1 if (evening == 1 or Yard.hard < 0.4) else 2
	rats = rats.filter(func(x): return is_instance_valid(x) and not x.dead)
	if rats.size() >= max_rats or layout_info.rat_holes.is_empty():
		return
	var hole: Vector3 = layout_info.rat_holes[Yard.r.randi() % layout_info.rat_holes.size()]
	var rat := Actors.KitchenRat.new()
	add_child(rat)
	rat.setup(self, hole, Yard.hard)
	rats.append(rat)
	hud.say("Rat in the kitchen! Swat it with [B]!", "alert")


func on_rat_defeated(_rat: Node3D) -> void:
	evening_cash += 5
	bank_cash += 5
	Yard.treat("rat defeated")
	hud.say("Rat chased out! +$5", "shield")
	_check_evening_complete()


func on_rat_escaped_with_food(_rat: Node3D, it: Node3D) -> void:
	hud.say("Rat stole %s!" % it.label_text(), "cancel")


func on_item_thrown(_it: Node3D) -> void:
	pass


func on_step_done(key: String) -> void:
	# Award at most a tiny one-time treat per unique step key so the teacher discovers cooking/chopping/washing cleanly!
	var full_key := "%d:%s:%d" % [evening, key, total_served]
	if not steps_treated.has(full_key):
		steps_treated[full_key] = true
		Yard.treat(key)


func active_crisis_text() -> String:
	for st in stations:
		if is_instance_valid(st) and st.on_fire:
			return "FIRE! GRAB EXTINGUISHER!"
	if not power_on:
		return "POWER OUT! FLIP BREAKER!"
	for rat in rats:
		if is_instance_valid(rat) and not rat.dead:
			return "RAT IN KITCHEN! SWAT [B]!"
	if _find_rubbish_bag() != null:
		return "RUBBISH FULL! DUMP OUTSIDE!"
	return ""


func _update_goal_text() -> void:
	var need_crit := " + Critic" if (evening == 3 and not critic_served) else ""
	hud.goal("Night %d: Earn $%d%s" % [evening, evening_goal, need_crit])


# ===================================================================================================
# MAIN PHYSICS TICK
# ===================================================================================================
func _physics_process(d: float) -> void:
	# Instant deterministic repick (keeps plate/extinguisher in hero's hands after scooping/spraying!)
	if repick_item != null:
		var it := repick_item
		repick_item = null
		if is_instance_valid(it) and is_instance_valid(hero) and hero.hands.holds == null:
			hero.hands.take(it)
			hero.hands._in = 1.0

	if hud.waiting() or shift_ending or Yard.ended:
		return

	clock += d
	shift_left -= d
	if shift_left <= 0.0:
		_on_evening_timeout()
		return

	# Y button: Call / direct colleague chef!
	if Input.is_action_just_pressed("y") and is_instance_valid(colleague) and clock - last_y_press > 1.0:
		last_y_press = clock
		colleague.command_from_player()

	# Tick orders patience clocks
	for i in range(orders.size() - 1, -1, -1):
		var ord: Dictionary = orders[i]
		ord.time_left -= d
		if ord.time_left <= 0.0:
			orders.remove_at(i)
			if focus_order_id == ord.id:
				focus_order_id = -1
			evening_cash = maxi(0, evening_cash - 6)
			if ord.table and ord.table.diner_actor:
				ord.table.diner_actor.react("wave")
			if ord.critic:
				critic_ordered = false  # Critic orders again!
				hud.say("Critic lost patience! -$6 — remake their dish!", "crown")
			else:
				hud.say("Order expired! -$6", "clockwork")

	# Spawn new orders cleanly
	order_spawn_t -= d
	if order_spawn_t <= 0.0 or orders.is_empty():
		var target_cnt := 2 if evening == 1 else 3
		if orders.size() < target_cnt:
			_spawn_order(evening == 3 and not critic_ordered and not critic_served)
		order_spawn_t = lerpf(15.0, 9.0, Yard.hard)

	# Dirty plate return queue (diner finishes eating -> plate turns dirty!)
	for i in range(dirty_queue.size() - 1, -1, -1):
		dirty_queue[i].t -= d
		if dirty_queue[i].t <= 0.0:
			var t_st: Node3D = dirty_queue[i].table
			var pl: Node3D = dirty_queue[i].get("plate")
			dirty_queue.remove_at(i)
			if is_instance_valid(pl):
				if is_instance_valid(t_st) and t_st.item == pl:
					t_st.item = null
				pl.kind = "dirty_plate"
				pl.dish_id = ""
				pl.dish_name = ""
				pl.plated_tokens.clear()
				pl.refresh_visual()
				return_dirty_plate(pl, t_st)
			else:
				spawn_dirty_plate_at_return(t_st)

	# Troubles director (Rats, Power Cuts, Occasional Stove Flare-up)
	if trouble_rats:
		var waste_boost := 1.6 if _find_rubbish_bag() != null else 1.0
		rat_spawn_t -= d * waste_boost
		if rat_spawn_t <= 0.0:
			spawn_rat()
			rat_spawn_t = lerpf(44.0, 20.0, Yard.hard)

	if trouble_power and power_on:
		power_cut_t -= d
		if power_cut_t <= 0.0:
			trigger_power_cut()
			power_cut_t = lerpf(85.0, 46.0, Yard.hard)

	if trouble_flares and evening >= 2:
		flare_t -= d
		if flare_t <= 0.0:
			flare_t = lerpf(85.0, 44.0, Yard.hard)
			# Spark a flare-up on a busy stove or empty stove if no fire already active
			if _find_burning_station() == null:
				for st in stations:
					if is_instance_valid(st) and st.kind == "stove_fry" and not st.on_fire:
						st.ignite()
						break


func _st_pos(st: Node3D) -> Vector3:
	return st.stand_pos() if st.has_method("stand_pos") else st.global_position


func _walk_est(a: Vector3, b: Vector3) -> float:
	# Account for stair detour when a and b are on different floor levels (Mezzanine / Balcony / Cellar / Loft)!
	return a.distance_to(b) + (24.0 if absf(a.y - b.y) > 0.4 else 0.0)


# ===================================================================================================
# TRUTHFUL, SMOOTH, NON-OSCILLATING TEACHER WANTS()
# ===================================================================================================
func wants() -> Array:
	if hud.waiting():
		return [hud.want(_best_shop_choice())]
	if not is_instance_valid(hero):
		return []

	var held = hero.hands.holds if is_instance_valid(hero.hands.holds) else null
	var me_p := hero.global_position

	# 1. Heal if low health & espresso ready
	if Yard.health < 0.45:
		var esp := _find_station("espresso")
		if esp and esp.heal_cool <= 0.0 and not esp.on_fire:
			if held == null:
				return [_want_interact("heal at espresso", "heal", esp, 1.0)]

	# 2. Active Kitchen Fire -> grab Fire Extinguisher & spray it out!
	var burning := _find_burning_station()
	if burning != null and is_instance_valid(extinguisher):
		var bp := _st_pos(burning)
		if held == extinguisher:
			return [{
				"what": "put out fire", "verb": "spray", "at": bp, "radius": 0.9,
				"press": "x" if me_p.distance_to(burning.global_position) < 2.25 else "",
				"far": func(): return me_p.distance_to(bp) + 5.0 * burning.fire_hp,
			}]
		elif held != null:
			var free_c := _find_empty_counter()
			if free_c:
				return [_want_drop("clear hands for fire", free_c)]
		var ext_p: Vector3 = _st_pos(extinguisher.station) if is_instance_valid(extinguisher.station) else extinguisher.global_position
		return [{
			"what": "put out fire", "verb": "take", "at": ext_p, "radius": 0.85,
			"press": "x" if me_p.distance_to(extinguisher.global_position) < 1.85 else "",
			"far": func(): return me_p.distance_to(ext_p) + ext_p.distance_to(bp) + 6.5,
		}]

	# 2b. If still holding extinguisher when all fires are out -> put it down!
	if held == extinguisher:
		var rack := _find_station("extinguisher_rack")
		if rack and rack.item == null:
			return [_want_drop("return extinguisher", rack)]
		var free_c := _find_empty_counter()
		if free_c:
			return [_want_drop("set down extinguisher", free_c)]

	# 3. Power Cut -> flip Breaker Box in Pantry!
	if not power_on:
		var brk := _find_station("breaker")
		if brk:
			if held != null:
				var free_c := _find_empty_counter()
				if free_c:
					return [_want_drop("clear hands for breaker", free_c)]
			var kp := _st_pos(brk)
			return [{
				"what": "restore power", "verb": "flip", "at": kp, "radius": 0.85,
				"press": "x" if me_p.distance_to(brk.global_position) < 1.9 else "",
				"far": func(): return me_p.distance_to(kp) + 2.0,
			}]

	# 4. Active Rat inside the main kitchen or carrying stolen food -> swat it!
	var threat_rat := _find_threat_rat()
	if threat_rat != null:
		return [{
			"what": "shoo rat", "verb": "swat", "at": threat_rat, "radius": 1.15,
			"press": "b" if me_p.distance_to(threat_rat.global_position) < 1.85 else "",
			"far": func(): return me_p.distance_to(threat_rat.global_position) + 3.5 * threat_rat.hp,
		}]

	# 5. Overflowing Rubbish Bag -> carry to Alley Dumpster!
	var bag := _find_rubbish_bag()
	var dump := _find_station("dumpster")
	if bag != null and dump != null:
		var dp := _st_pos(dump)
		if held == bag:
			return [{
				"what": "take out rubbish", "verb": "dump", "at": dp, "radius": 0.9,
				"press": "x" if me_p.distance_to(dump.global_position) < 1.9 else "",
				"far": func(): return me_p.distance_to(dp) + 1.0,
			}]
		elif held == null:
			var bp := bag.global_position
			return [{
				"what": "take out rubbish", "verb": "take", "at": bp, "radius": 0.9,
				"press": "x" if me_p.distance_to(bp) < 1.8 else "",
				"far": func(): return me_p.distance_to(bp) + bp.distance_to(dp) + 3.0,
			}]

	# 6. Wash dirty plates if we are out of clean plates (or holding a dirty plate)
	var clean_cnt := _count_clean_plates()
	var sink := _find_station("sink")
	if sink != null and not sink.on_fire:
		var skp := _st_pos(sink)
		if held != null and held.kind == "dirty_plate":
			return [{
				"what": "wash plate", "verb": "wash", "at": skp, "radius": 0.85,
				"press": "x" if me_p.distance_to(sink.global_position) < 1.85 else "",
				"far": func(): return me_p.distance_to(skp) + 4.0,
			}]
		if clean_cnt == 0:
			var has_dirty: bool = sink.dirty_plates > 0 or _find_dirty_plate_item() != null
			if has_dirty and held != null and not (held.kind == "plate" and held.dish_id != ""):
				var fc := _find_empty_counter()
				if fc == null:
					fc = _find_station("trash_bin")
				if fc != null:
					return [_want_drop("clear hands to wash", fc)]
			if sink.dirty_plates > 0 and held == null:
				return [{
					"what": "wash plate", "verb": "wash", "at": skp, "radius": 0.85,
					"press": "x" if me_p.distance_to(sink.global_position) < 1.85 else "",
					"far": func(): return me_p.distance_to(skp) + 3.5 * (1.0 - sink.progress),
				}]
			var dpi := _find_dirty_plate_item()
			if dpi != null and held == null:
				var dpp: Vector3 = _st_pos(dpi.station) if is_instance_valid(dpi.station) else dpi.global_position
				return [{
					"what": "wash plate", "verb": "take", "at": dpp, "radius": 0.85,
					"press": "x" if me_p.distance_to(dpi.global_position) < 1.85 else "",
					"far": func(): return me_p.distance_to(dpp) + _walk_est(dpp, skp) + 5.5,
				}]

	# 7. Fulfill focused active order!
	var ord := _pick_focus_order()
	if ord.is_empty():
		return [{"what": "wait for order", "verb": "wait", "at": kitchen_center, "radius": 2.5}]

	return [_want_for_order(ord, held)]


func _pick_focus_order() -> Dictionary:
	if orders.is_empty():
		return {}
	for o in orders:
		if o.id == focus_order_id:
			return o
	var best: Dictionary = orders[0]
	for o in orders:
		if evening == 3 and o.critic and not best.critic:
			best = o
		elif o.critic == best.critic and o.time_left < best.time_left:
			best = o
	focus_order_id = best.id
	return best


func _want_for_order(ord: Dictionary, held) -> Dictionary:
	var rec: Dictionary = ord.recipe
	var tag := "order #%d: %s" % [ord.id, rec.short]
	var table_st: Node3D = ord.table
	var tp := _st_pos(table_st)
	var me_p := hero.global_position

	# Discard burnt food cleanly!
	if held != null and held.kind == "food" and held.is_burnt():
		var bin := _find_station("trash_bin")
		if bin:
			return _want_drop("trash burnt food", bin)

	# A. Already holding the completed dish! -> Serve matching table!
	if held != null and held.kind == "plate" and held.dish_id == rec.id:
		return {
			"what": tag, "verb": "serve", "at": tp, "radius": 0.9,
			"press": "x" if me_p.distance_to(table_st.global_position) < 1.9 else "",
			"far": func(): return me_p.distance_to(tp),
		}

	# B. Completed dish sitting on a counter? -> Pick it up and serve!
	var ready_plate := _find_completed_plate(rec.id)
	if ready_plate != null and held == null:
		var rp_p: Vector3 = _st_pos(ready_plate.station) if is_instance_valid(ready_plate.station) else ready_plate.global_position
		return {
			"what": tag, "verb": "take", "at": rp_p, "radius": 0.85,
			"press": "x" if me_p.distance_to(ready_plate.global_position) < 1.9 else "",
			"far": func(): return me_p.distance_to(rp_p) + _walk_est(rp_p, tp) + 2.5,
		}

	# C. BOIL / BAKE recipes (pot or oven)
	if rec.mode in ["boil", "bake"]:
		var ap_kind := "stove_boil" if rec.mode == "boil" else "oven"
		var ap := _find_station(ap_kind)
		if ap == null:
			return {"what": tag, "verb": "wait", "at": kitchen_center, "radius": 2.0}
		var app := _st_pos(ap)
		if ap.pot_burnt:
			if held != null and not (held.kind == "plate" and held.dish_id == "" and held.plated_tokens.is_empty()):
				var fc := _find_empty_counter()
				if fc: return _want_drop("clear hands to clean", fc)
			return _want_interact(tag, "clean", ap, 90.0)
		if not ap.pot_dish.is_empty() and ap.pot_dish.id == rec.id:
			if held != null and held.kind == "plate" and held.dish_id == "" and held.plated_tokens.is_empty():
				return {
					"what": tag, "verb": "plate", "at": app, "radius": 0.85,
					"press": "x" if me_p.distance_to(app) < 0.85 else "",
					"far": func(): return me_p.distance_to(app) + _walk_est(app, tp) + 3.5,
				}
			if held != null:
				var fc := _find_empty_counter()
				if fc: return _want_drop("set down for plate", fc)
			var rack := _find_clean_plate_source()
			if rack != null:
				var rkp := _st_pos(rack)
				return {
					"what": tag, "verb": "take", "at": rkp, "radius": 0.85,
					"press": "x" if me_p.distance_to(rack.global_position) < 1.9 else "",
					"far": func(): return me_p.distance_to(rkp) + _walk_est(rkp, app) + _walk_est(app, tp) + 6.0,
				}
		var missing: Array = rec.needs.duplicate()
		for t in ap.pot_tokens:
			missing.erase(t)
		if missing.is_empty():
			var rack_s := _find_clean_plate_source()
			var leg_rack := (_walk_est(_st_pos(rack_s), app) * 2.0) if rack_s != null else 14.0
			return {
				"what": tag, "verb": "cook", "at": app, "radius": 1.1,
				"press": "x" if (held == null and me_p.distance_to(ap.global_position) < 1.85) else "",
				"far": func(): return me_p.distance_to(app) + _walk_est(app, tp) + leg_rack + 9.0 + 8.0 * (1.0 - ap.progress),
			}
		var next_tok: String = missing[0]
		var extra_cost := _walk_est(app, tp) + 34.0 + float(missing.size() - 1) * 48.0
		return _want_prepare_and_deliver_token(tag, next_tok, ap, held, extra_cost)

	# D. PLATE recipes (Salad, Burger, Sushi, Steak, Bruschetta, Melt)
	var plate_st := _find_partial_plate_station(rec)
	var plate_in_hand: bool = held != null and held.kind == "plate" and held.dish_id == ""
	var present_tokens := []
	if plate_in_hand:
		present_tokens = held.plated_tokens.duplicate()
	elif plate_st != null and plate_st.item != null:
		present_tokens = plate_st.item.plated_tokens.duplicate()

	var missing: Array = rec.needs.duplicate()
	for t in present_tokens:
		missing.erase(t)

	var next_tok: String = missing[0] if not missing.is_empty() else rec.needs[0]

	if plate_in_hand:
		var ready_st := _find_station_with_token(next_tok)
		if ready_st != null:
			var rsp := _st_pos(ready_st)
			return {
				"what": tag, "verb": "plate", "at": rsp, "radius": 0.85,
				"press": "x" if me_p.distance_to(ready_st.global_position) < 1.9 else "",
				"far": func(): return me_p.distance_to(rsp) + _walk_est(rsp, tp) + 3.0 + float(missing.size() - 1) * 48.0,
			}
		var fc := _find_empty_counter()
		if fc:
			var fcp := _st_pos(fc)
			return {
				"what": tag, "verb": "put", "at": fcp, "radius": 0.85,
				"press": "x" if me_p.distance_to(fc.global_position) < 1.9 else "",
				"far": func(): return me_p.distance_to(fcp) + _walk_est(fcp, tp) + 46.0 + float(missing.size() - 1) * 48.0,
			}

	var dest: Node3D = plate_st if plate_st != null else _find_station("dish_rack")
	if dest == null or (dest.kind == "dish_rack" and dest.clean_plates <= 0 and dest.item == null):
		dest = _find_empty_counter()
	if dest == null:
		dest = table_st
	var extra_cost := _walk_est(_st_pos(dest), tp) + 6.0 + float(missing.size() - 1) * 48.0
	return _want_prepare_and_deliver_token(tag, next_tok, dest, held, extra_cost)


## Continuous-distance helper: brings `tok` (e.g. "patty:cooked" or "tomato:chopped" or "bun:raw") to `dest` station!
func _want_prepare_and_deliver_token(tag: String, tok: String, dest: Node3D, held, base_extra: float) -> Dictionary:
	var parts := Recipes.split_token(tok)
	var ing_id: String = parts[0]
	var want_state: String = parts[1]
	var me_p := hero.global_position
	var dp := _st_pos(dest)

	# 1. Already holding the prepared token -> deliver to `dest`!
	if held != null and held.kind == "food" and held.token() == tok:
		return {
			"what": tag, "verb": "put", "at": dp, "radius": 0.85,
			"press": "x" if me_p.distance_to(dest.global_position) < 1.9 else "",
			"far": func(): return me_p.distance_to(dp) + base_extra,
		}

	# 2. Prepared token is sitting ready on a station -> pick it up!
	var ready_st := _find_station_with_token(tok)
	if ready_st != null and ready_st != dest:
		if held != null:
			var fc := _find_empty_counter()
			if fc: return _want_drop("clear hands", fc)
		var rsp := _st_pos(ready_st)
		return {
			"what": tag, "verb": "take", "at": rsp, "radius": 0.85,
			"press": "x" if me_p.distance_to(ready_st.global_position) < 1.9 else "",
			"far": func(): return me_p.distance_to(rsp) + rsp.distance_to(dp) + base_extra + 2.5,
		}

	# 3. Needs frying (patty / steak)
	if want_state == "cooked":
		var fry := _find_station("stove_fry")
		if fry == null:
			return {"what": tag, "verb": "wait", "at": kitchen_center, "radius": 2.0}
		var fp := _st_pos(fry)
		if fry.item != null and fry.item.ing_id == ing_id and fry.item.state == "raw":
			return {
				"what": tag, "verb": "fry", "at": fp, "radius": 1.1,
				"press": "x" if (held == null and me_p.distance_to(fry.global_position) < 1.85) else "",
				"far": func(): return me_p.distance_to(fp) + fp.distance_to(dp) + base_extra + 4.5 + 5.0 * (1.0 - fry.progress),
			}
		if held != null and held.kind == "food" and held.ing_id == ing_id and held.state == "raw":
			return {
				"what": tag, "verb": "fry", "at": fp, "radius": 0.85,
				"press": "x" if me_p.distance_to(fry.global_position) < 1.9 else "",
				"far": func(): return me_p.distance_to(fp) + fp.distance_to(dp) + base_extra + 12.0,
			}
		return _want_fetch_raw(tag, ing_id, fry, dest, held, base_extra + 14.5)

	# 4. Needs chopping (lettuce, tomato, carrot, onion, potato, cheese, salmon, cucumber)
	if want_state == "chopped":
		var bd := _find_chop_board_for(ing_id)
		if bd == null:
			return {"what": tag, "verb": "wait", "at": kitchen_center, "radius": 2.0}
		var bp := _st_pos(bd)
		if bd.item != null and bd.item.ing_id == ing_id and bd.item.state == "raw":
			if held != null:
				var fc := _find_empty_counter()
				if fc: return _want_drop("clear hands to chop", fc)
			return {
				"what": tag, "verb": "chop", "at": bp, "radius": 0.85,
				"press": "x" if me_p.distance_to(bd.global_position) < 1.9 else "",
				"far": func(): return me_p.distance_to(bp) + bp.distance_to(dp) + base_extra + 4.5 + 4.5 * (1.0 - bd.progress),
			}
		if held != null and held.kind == "food" and held.ing_id == ing_id and held.state == "raw":
			return {
				"what": tag, "verb": "put", "at": bp, "radius": 0.85,
				"press": "x" if me_p.distance_to(bd.global_position) < 1.9 else "",
				"far": func(): return me_p.distance_to(bp) + bp.distance_to(dp) + base_extra + 11.5,
			}
		return _want_fetch_raw(tag, ing_id, bd, dest, held, base_extra + 14.0)

	# 5. Needs raw item directly (bun, rice, pantry reserve!)
	return _want_fetch_raw(tag, ing_id, dest, dest, held, base_extra + 2.5)


func _want_fetch_raw(tag: String, ing_id: String, mid_dest: Node3D, final_dest: Node3D, held, extra: float) -> Dictionary:
	if held != null:
		var bin := _find_station("trash_bin")
		var fc := _find_empty_counter()
		var drop_to := bin if (held.kind == "food" and bin != null) else fc
		if drop_to != null:
			return _want_drop("clear hands", drop_to)
	var src := _find_source_for(ing_id)
	if src == null:
		return {"what": tag, "verb": "wait", "at": kitchen_center, "radius": 2.0}
	var me_p := hero.global_position
	var sp := _st_pos(src)
	var mp := _st_pos(mid_dest)
	var fp := _st_pos(final_dest)
	var leg2 := _walk_est(sp, mp) + (_walk_est(mp, fp) if mid_dest != final_dest else 0.0)
	return {
		"what": tag, "verb": "take", "at": sp, "radius": 0.85,
		"press": "x" if me_p.distance_to(src.global_position) < 1.9 else "",
		"far": func(): return me_p.distance_to(sp) + leg2 + extra,
	}


func _want_interact(what_txt: String, verb: String, st: Node3D, extra: float) -> Dictionary:
	var me_p := hero.global_position
	var p := _st_pos(st)
	return {
		"what": what_txt, "verb": verb, "at": p, "radius": 0.85,
		"press": "x" if me_p.distance_to(st.global_position) < 1.9 else "",
		"far": func(): return me_p.distance_to(p) + extra,
	}


func _want_drop(what_txt: String, st: Node3D) -> Dictionary:
	var me_p := hero.global_position
	var p := _st_pos(st)
	return {
		"what": what_txt, "verb": "put", "at": p, "radius": 0.85,
		"press": "x" if me_p.distance_to(st.global_position) < 1.9 else "",
		"far": func(): return me_p.distance_to(p) + 1.5,
	}


# ===================================================================================================
# STATION / ITEM QUERY HELPERS
# ===================================================================================================
func _find_station(k: String) -> Node3D:
	var best: Node3D = null
	var best_d := 1e9
	for st in stations:
		if is_instance_valid(st) and st.kind == k and not st.on_fire:
			var d := hero.global_position.distance_to(st.global_position)
			if d < best_d:
				best_d = d
				best = st
	return best


func _find_burning_station() -> Node3D:
	for st in stations:
		if is_instance_valid(st) and st.on_fire:
			return st
	return null


func _find_threat_rat() -> Node3D:
	var best: Node3D = null
	var best_d := 1e9
	for rat in rats:
		if is_instance_valid(rat) and not rat.dead:
			var in_kitchen: bool = absf(rat.global_position.y - kitchen_center.y) < 0.8 and rat.global_position.distance_to(kitchen_center) < 7.2
			if is_instance_valid(rat.stolen) or in_kitchen:
				var d := hero.global_position.distance_to(rat.global_position)
				if d < best_d:
					best_d = d
					best = rat
	return best


func _find_rubbish_bag() -> Node3D:
	for st in stations:
		if is_instance_valid(st) and st.kind == "trash_bin" and is_instance_valid(st.active_rubbish):
			return st.active_rubbish
	for n in get_tree().get_nodes_in_group("carry"):
		if is_instance_valid(n) and "kind" in n and n.kind == "rubbish":
			return n
	return null


func _count_clean_plates() -> int:
	var n := 0
	for st in stations:
		if is_instance_valid(st) and not st.on_fire:
			if st.kind == "dish_rack":
				n += st.clean_plates
			if st.item != null and is_instance_valid(st.item) and st.item.kind == "plate" and st.item.dish_id == "" and st.item.plated_tokens.is_empty():
				n += 1
	return n


func _find_clean_plate_source() -> Node3D:
	for st in stations:
		if is_instance_valid(st) and not st.on_fire and st.item != null and is_instance_valid(st.item) and st.item.kind == "plate" and st.item.dish_id == "" and st.item.plated_tokens.is_empty():
			return st
	var rack := _find_station("dish_rack")
	if rack != null and rack.clean_plates > 0:
		return rack
	return null


func _find_dirty_plate_item() -> Node3D:
	for st in stations:
		if is_instance_valid(st) and st.item != null and is_instance_valid(st.item) and st.item.kind == "dirty_plate":
			return st.item
	for n in get_tree().get_nodes_in_group("carry"):
		if is_instance_valid(n) and "kind" in n and n.kind == "dirty_plate":
			return n
	return null


func _find_completed_plate(dish_id: String) -> Node3D:
	for st in stations:
		if is_instance_valid(st) and st.kind != "table" and st.item != null and is_instance_valid(st.item) and st.item.kind == "plate" and st.item.dish_id == dish_id:
			return st.item
	for n in get_tree().get_nodes_in_group("carry"):
		if is_instance_valid(n) and "kind" in n and n.kind == "plate" and n.dish_id == dish_id:
			return n
	return null


func _find_partial_plate_station(rec: Dictionary) -> Node3D:
	# First prefer a plate that ALREADY holds at least 1 ingredient matching THIS exact recipe!
	var empty_plate_st: Node3D = null
	for st in stations:
		if is_instance_valid(st) and not st.on_fire and st.item != null and is_instance_valid(st.item) and st.item.kind == "plate" and st.item.dish_id == "":
			if st.item.plated_tokens.is_empty():
				if empty_plate_st == null:
					empty_plate_st = st
				continue
			var need: Array = rec.needs.duplicate()
			var ok := true
			for t in st.item.plated_tokens:
				if t in need:
					need.erase(t)
				else:
					ok = false
					break
			if ok:
				return st
	return empty_plate_st


func _find_station_with_token(tok: String) -> Node3D:
	for st in stations:
		if is_instance_valid(st) and not st.on_fire and st.item != null and is_instance_valid(st.item):
			if st.item.kind == "food" and st.item.token() == tok:
				return st
	return null


func _find_chop_board_for(ing_id: String) -> Node3D:
	# First prefer a board already holding this raw ingredient!
	for st in stations:
		if is_instance_valid(st) and st.kind == "chop_board" and not st.on_fire and st.item != null and st.item.ing_id == ing_id and st.item.state == "raw":
			return st
	# Next prefer an empty chopping board!
	var best: Node3D = null
	var best_d := 1e9
	for st in stations:
		if is_instance_valid(st) and st.kind == "chop_board" and not st.on_fire and st.item == null:
			var d := hero.global_position.distance_to(st.global_position)
			if d < best_d:
				best_d = d
				best = st
	return best


func _find_source_for(ing_id: String) -> Node3D:
	for st in stations:
		if is_instance_valid(st) and st.kind in ["crate", "reserve_cabinet"] and st.ing_id == ing_id:
			return st
	return null


func _find_empty_counter() -> Node3D:
	var best: Node3D = null
	var best_d := 1e9
	for st in stations:
		if is_instance_valid(st) and st.kind == "counter" and not st.on_fire and st.item == null:
			var d := hero.global_position.distance_to(st.global_position)
			if d < best_d:
				best_d = d
				best = st
	return best
