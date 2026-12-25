extends RefCounted
## Living actors in Orders Up!: stealing KitchenRat foes, Helpful/Clumsy SousChef colleague, and Dining Guests / Food Critic.

const Marks := preload("res://kit/marks.gd")


## Stealing kitchen rat: scurries in from rat holes, grabs loose/counter food, and lunges at the chef with a telegraphed wind-up!
class KitchenRat extends CharacterBody3D:
	var seen := DisplayServer.get_name() != "headless"
	var game: Node
	var hole_pos := Vector3.ZERO
	var hp := 2.0
	var max_hp := 2.0
	var dead := false
	var mode := "hunt"  # "hunt", "flee", "wind", "lunge", "stun", "dead"
	var timer := 0.0
	var stolen: Node3D = null
	var target_station: Node = null
	var lunge_dir := Vector3.ZERO
	var face := 0.0
	var model: Node3D
	var warn_bar: Node3D
	var hit_me := false

	func setup(g: Node, at: Vector3, hard_lvl: float) -> void:
		game = g
		hole_pos = at
		position = at
		max_hp = 1.0 if hard_lvl < 0.35 else 2.0
		hp = max_hp
		collision_layer = 4
		collision_mask = 1 | 2 | 4
		add_to_group("foes")
		var col := CollisionShape3D.new()
		var cap := CapsuleShape3D.new()
		cap.radius = 0.28
		cap.height = 0.62
		col.shape = cap
		col.position.y = 0.31
		add_child(col)
		if seen:
			model = Lib.make("easy_enemy/rat", 0.42)
			model.scale = Vector3.ONE * 1.15
			add_child(model)
			Lib.play(model, "run")
		Yard.thing(self, "kitchen rat", {"hurts": true, "size": Vector3(0.45, 0.45, 0.8)})

	func take_hit(share: float, from = null, _why := "", push := 5.0) -> bool:
		if dead:
			return false
		var dmg := maxf(1.0, share * 4.0)
		hp -= dmg
		var away := Vector3.FORWARD
		if from is Node3D and is_instance_valid(from):
			away = global_position - from.global_position
			away.y = 0.0
			if away.length() > 0.01:
				away = away.normalized()
		velocity = away * push + Vector3(0, 3.2, 0)
		_drop_stolen()
		if seen and model:
			Marks.flash(model)
			Marks.burst(game, global_position + Vector3(0, 0.3, 0), "stars", 0.7)
		if hp <= 0.0:
			dead = true
			mode = "dead"
			timer = 0.8
			collision_layer = 0
			if seen and model:
				Lib.play(model, "die")
				Marks.burst(game, global_position + Vector3(0, 0.3, 0), "dust", 0.9)
			Yard.did("down a foe")
			game.on_rat_defeated(self)
			return true
		mode = "stun"
		timer = 1.1
		Yard.did("stun")
		if seen:
			Marks.dizzy(self, 0.75, 1.1)
			if model:
				Marks.glow(model, Color(), 0.0)
		return true

	func _drop_stolen() -> void:
		if is_instance_valid(stolen):
			stolen.release_to_world(global_position + Vector3(0, 0.35, 0), Vector3(0, 2.5, 0))
			stolen = null

	func _physics_process(d: float) -> void:
		if dead:
			timer -= d
			velocity.y -= 22.0 * d
			move_and_slide()
			if timer <= 0.0:
				Yard.forget(self)
				queue_free()
			return

		var run_spd: float = lerpf(3.4, 5.2, Yard.hard) * (0.82 if game.has_upgrade("safety") else 1.0)
		velocity.y -= 24.0 * d

		match mode:
			"stun":
				timer -= d
				velocity.x = move_toward(velocity.x, 0.0, 12.0 * d)
				velocity.z = move_toward(velocity.z, 0.0, 12.0 * d)
				move_and_slide()
				if timer <= 0.0:
					mode = "flee" if is_instance_valid(stolen) else "hunt"
				return
			"wind":
				timer -= d
				velocity.x = move_toward(velocity.x, 0.0, 16.0 * d)
				velocity.z = move_toward(velocity.z, 0.0, 16.0 * d)
				if timer > 0.18 and is_instance_valid(Yard.me):
					var to_p := Yard.me.global_position - global_position
					to_p.y = 0.0
					if to_p.length() > 0.05:
						lunge_dir = to_p.normalized()
						face = atan2(-lunge_dir.x, -lunge_dir.z)
						rotation.y = face
				move_and_slide()
				if timer <= 0.0:
					mode = "lunge"
					timer = 0.34
					hit_me = false
					velocity.x = lunge_dir.x * (run_spd * 1.65)
					velocity.z = lunge_dir.z * (run_spd * 1.65)
					if seen and model:
						Lib.play(model, "attack1")
				return
			"lunge":
				timer -= d
				move_and_slide()
				if not hit_me and is_instance_valid(Yard.me) and global_position.distance_to(Yard.me.global_position) < 0.95:
					hit_me = true
					var dmg: float = lerpf(0.11, 0.22, Yard.hard)
					Yard.me.take_hit(dmg, self, "bitten by a kitchen rat", 4.5)
				if timer <= 0.0:
					if seen and model:
						Marks.glow(model, Color(), 0.0)
					mode = "flee" if is_instance_valid(stolen) else "hunt"
					timer = 0.5
				return

		# Check if chef is right in our path -> telegraphed lunge!
		if timer > 0.0:
			timer -= d
		if is_instance_valid(Yard.me) and timer <= 0.0 and not is_instance_valid(stolen):
			var dist_me := global_position.distance_to(Yard.me.global_position)
			if dist_me < 2.25 and absf(Yard.me.global_position.y - global_position.y) < 1.0:
				mode = "wind"
				timer = lerpf(0.65, 0.42, Yard.hard)
				var to_p := Yard.me.global_position - global_position
				to_p.y = 0.0
				lunge_dir = to_p.normalized() if to_p.length() > 0.05 else Vector3.FORWARD
				Yard.did("chased")
				if seen:
					Marks.say(self, "!", 0.85, Color("ff5c38"))
					if model:
						Marks.glow(model, Color(1.0, 0.35, 0.1), 0.9)
				return

		var goal := hole_pos
		if mode == "flee" and is_instance_valid(stolen):
			goal = hole_pos
			stolen.global_position = global_position + Vector3(0, 0.48, 0)
			if global_position.distance_to(hole_pos) < 1.1:
				# Escaped with the stolen food!
				game.on_rat_escaped_with_food(self, stolen)
				Yard.forget(stolen)
				stolen.queue_free()
				stolen = null
				Yard.forget(self)
				queue_free()
				return
		else:
			# Hunt a stealable item (loose food on floor or counter!)
			var prey := _find_stealable()
			if prey.node != null:
				goal = prey.pos
				if global_position.distance_to(goal) < 1.25:
					_steal(prey)
					return
			elif is_instance_valid(Yard.me):
				# Prowl near the kitchen center / chef
				goal = game.kitchen_center if global_position.distance_to(game.kitchen_center) > 2.5 else Yard.me.global_position

		var to := goal - global_position
		to.y = 0.0
		if to.length() > 0.25:
			var dir := to.normalized()
			velocity.x = lerpf(velocity.x, dir.x * run_spd, 1.0 - exp(-9.0 * d))
			velocity.z = lerpf(velocity.z, dir.z * run_spd, 1.0 - exp(-9.0 * d))
			face = rotate_toward(face, atan2(-dir.x, -dir.z), 10.0 * d)
			rotation.y = face
			if seen and model:
				Lib.play(model, "run", 0.15, run_spd / 3.2)
		else:
			velocity.x = 0.0
			velocity.z = 0.0
			if seen and model:
				Lib.play(model, "idle")
		move_and_slide()

	func _find_stealable() -> Dictionary:
		var best := {"node": null, "pos": Vector3.ZERO, "station": null}
		var best_d := 18.0
		# Prefer loose food items on the floor or sitting on open counters/boards!
		for st in game.stations:
			if not is_instance_valid(st) or st.on_fire:
				continue
			if st.kind in ["counter", "chop_board", "sliding_counter"] and st.item != null and is_instance_valid(st.item):
				if st.item.kind == "food" and not st.item.is_burnt():
					var d := global_position.distance_to(st.global_position)
					if d < best_d and absf(st.global_position.y - global_position.y) < 1.0:
						best_d = d
						best = {"node": st.item, "pos": st.global_position, "station": st}
		for n in game.get_tree().get_nodes_in_group("carry"):
			if not (n is Node3D) or not is_instance_valid(n) or not ("kind" in n):
				continue
			if n.kind == "food" and not n.is_burnt() and n.station == null and n.holder == null:
				var d := global_position.distance_to(n.global_position)
				if d < best_d and absf(n.global_position.y - global_position.y) < 1.0:
					best_d = d
					best = {"node": n, "pos": n.global_position, "station": null}
		return best

	func _steal(prey: Dictionary) -> void:
		var it = prey.node
		if not is_instance_valid(it):
			return
		if prey.station and is_instance_valid(prey.station):
			prey.station.on_item_taken(it)
		it.holder = self
		it.station = null
		it.freeze = true
		it.collision_layer = 0
		it.collision_mask = 0
		it.remove_from_group("carry")
		stolen = it
		mode = "flee"
		Yard.did("steal")
		if seen:
			Marks.say(self, "YOINK!", 0.9, Color("ffe04a"))
		game.hud.say("A rat stole " + it.label_text() + "! Swat it with [B]!", "alert")


## Colleague Sous-Chef: either Helpful (chops unattended boards, washes dirty plates, responds to Y commands)
## or Clumsy (wanders busy aisles carrying pots and occasionally gets in your way until shooed with Y).
class SousChef extends CharacterBody3D:
	var seen := DisplayServer.get_name() != "headless"
	var game: Node
	var helpful := true
	var model: Node3D
	var face := 0.0
	var home_pos := Vector3.ZERO
	var task_station: Node = null
	var task_kind := ""  # "chop", "wash", "wander", "aside"
	var timer := 0.0
	var aside_pos := Vector3.ZERO
	var bump_cool := 0.0
	var badge: Label3D

	func setup(g: Node, at: Vector3, is_helpful: bool, model_id: String) -> void:
		game = g
		home_pos = at
		position = at
		helpful = is_helpful
		collision_layer = 4
		collision_mask = 1 | 2 | 4
		add_to_group("mild")
		var col := CollisionShape3D.new()
		var cap := CapsuleShape3D.new()
		cap.radius = 0.34
		cap.height = 1.65
		col.shape = cap
		col.position.y = 0.825
		add_child(col)
		if seen:
			model = Lib.make(model_id, 1.65)
			add_child(model)
			Lib.play(model, "idle")
			badge = Label3D.new()
			badge.text = "SOUS-CHEF" if helpful else "CLUMSY COOK"
			badge.font_size = 44
			badge.pixel_size = 0.004
			badge.outline_size = 12
			badge.modulate = Color("66f28a") if helpful else Color("ff9e52")
			badge.outline_modulate = Color(0.08, 0.06, 0.05)
			badge.billboard = BaseMaterial3D.BILLBOARD_ENABLED
			badge.position = Vector3(0, 2.05, 0)
			if Lib.has_method("font"):
				badge.font = Lib.font("lilitaone")
			add_child(badge)
		Yard.thing(self, "colleague chef", {"good": helpful, "size": Vector3(0.7, 1.7, 0.7)})

	func command_from_player() -> void:
		Yard.did("command")
		if helpful:
			# Immediately prioritize washing or chopping!
			task_station = _pick_helpful_station()
			if task_station:
				task_kind = "wash" if task_station.kind == "sink" else "chop"
				if seen:
					Marks.say(self, "ON IT!", 2.2, Color("66f28a"))
				game.hud.say("Sous-Chef: On it!", "cook")
				return
		# Clear out of the hero's path!
		var away := global_position - Yard.me.global_position
		away.y = 0.0
		away = away.normalized() if away.length() > 0.1 else Vector3.RIGHT
		aside_pos = home_pos + away * 2.2
		task_kind = "aside"
		timer = 4.0
		if not helpful:
			Yard.did("outplay")
		if seen:
			Marks.say(self, "EXCUSE ME!" if not helpful else "GOT IT!", 2.1, Color("ffd24a"))

	func _pick_helpful_station() -> Node:
		for st in game.stations:
			if not is_instance_valid(st) or st.on_fire:
				continue
			if st.kind == "chop_board" and st.item != null and st.item.kind == "food" and st.item.state == "raw":
				return st
		for st in game.stations:
			if not is_instance_valid(st) or st.on_fire:
				continue
			if st.kind == "sink" and st.dirty_plates > 0:
				return st
		return null

	func _physics_process(d: float) -> void:
		velocity.y -= 24.0 * d
		if bump_cool > 0.0:
			bump_cool -= d
		timer -= d

		var goal := home_pos
		var spd := 3.0 if helpful else 2.5

		if task_kind == "aside":
			goal = aside_pos
			if timer <= 0.0:
				task_kind = ""
		elif helpful:
			if not is_instance_valid(task_station) or _task_done():
				task_station = _pick_helpful_station()
				if task_station:
					task_kind = "wash" if task_station.kind == "sink" else "chop"
				else:
					task_kind = "wander"
					if timer <= 0.0:
						timer = 3.2
						aside_pos = home_pos + Vector3(Yard.r.randf_range(-2.2, 2.2), 0.0, Yard.r.randf_range(-1.8, 1.8))
			if task_station:
				goal = task_station.stand_pos()
				if global_position.distance_to(task_station.global_position) < 1.85:
					# Actively help chop or wash!
					task_station.work_hold = maxf(task_station.work_hold, 0.3)
					if task_station.progress > 0.85:
						Yard.did("helped")
					velocity.x = 0.0
					velocity.z = 0.0
					var look_d: Vector3 = task_station.global_position - global_position
					face = rotate_toward(face, atan2(-look_d.x, -look_d.z), 9.0 * d)
					rotation.y = face
					if seen and model:
						Lib.play(model, "pick")
					move_and_slide()
					return
			else:
				goal = aside_pos
		else:
			# Clumsy colleague meanders through the busy main kitchen aisles!
			if timer <= 0.0 or global_position.distance_to(aside_pos) < 0.7:
				timer = 3.6
				var st_list: Array = game.kitchen_aisle_points
				if not st_list.is_empty():
					aside_pos = st_list[Yard.r.randi() % st_list.size()]
				else:
					aside_pos = home_pos
			goal = aside_pos
			# Gentle playful bump if colliding closely with hero
			if bump_cool <= 0.0 and is_instance_valid(Yard.me) and global_position.distance_to(Yard.me.global_position) < 0.92:
				bump_cool = 2.6
				var shove := (Yard.me.global_position - global_position)
				shove.y = 0.0
				if shove.length() > 0.05:
					Yard.me.velocity += shove.normalized() * 3.4
				if seen:
					Marks.say(self, "OOPS!", 2.2, Color("ff9e52"))

		var to := goal - global_position
		to.y = 0.0
		if to.length() > 0.35:
			var dir := to.normalized()
			velocity.x = lerpf(velocity.x, dir.x * spd, 1.0 - exp(-8.0 * d))
			velocity.z = lerpf(velocity.z, dir.z * spd, 1.0 - exp(-8.0 * d))
			face = rotate_toward(face, atan2(-dir.x, -dir.z), 9.0 * d)
			rotation.y = face
			if seen and model:
				Lib.play(model, "walk" if spd < 2.8 else "run", 0.15, spd / 2.6)
		else:
			velocity.x = move_toward(velocity.x, 0.0, 12.0 * d)
			velocity.z = move_toward(velocity.z, 0.0, 12.0 * d)
			if seen and model:
				Lib.play(model, "idle")
		move_and_slide()

	func _task_done() -> bool:
		if not is_instance_valid(task_station) or task_station.on_fire:
			return true
		if task_kind == "chop":
			return task_station.item == null or task_station.item.state != "raw"
		if task_kind == "wash":
			return task_station.dirty_plates <= 0
		return true


## Seated / cheering diner at a dining table (including the top-hatted Food Critic!).
class DinerActor extends Node3D:
	var seen := DisplayServer.get_name() != "headless"
	var model: Node3D
	var is_critic := false
	var anim_state := "sit"
	var state_timer := 0.0
	var mood_label: Label3D

	func setup(at: Vector3, yaw: float, model_id: String, critic := false) -> void:
		position = at
		rotation.y = yaw
		is_critic = critic
		if seen:
			model = Lib.make(model_id, 1.72 if critic else 1.66)
			add_child(model)
			Lib.play(model, "sit")
			if critic:
				mood_label = Label3D.new()
				mood_label.text = "CRITIC"
				mood_label.font_size = 46
				mood_label.pixel_size = 0.0042
				mood_label.outline_size = 12
				mood_label.modulate = Color("ffe04a")
				mood_label.outline_modulate = Color(0.1, 0.06, 0.02)
				mood_label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
				mood_label.position = Vector3(0, 2.15, 0)
				if Lib.has_method("font"):
					mood_label.font = Lib.font("lilitaone")
				add_child(mood_label)
		set_physics_process(false)

	func react(what: String) -> void:
		anim_state = what
		state_timer = 3.5 if what == "cheer" else 4.5 if what == "eat" else 2.2
		set_physics_process(true)
		if seen and model:
			Lib.play(model, what)
			if what == "cheer":
				Marks.say(self, "EXQUISITE!" if is_critic else "DELICIOUS!", 2.1, Color("ffd84a"))
			elif what == "wave":
				Marks.say(self, "HEY!" if not is_critic else "HMPH!", 2.1, Color("ff6248"))

	func _physics_process(d: float) -> void:
		if state_timer > 0.0:
			state_timer -= d
			if state_timer <= 0.0:
				anim_state = "sit"
				set_physics_process(false)
				if seen and model:
					Lib.play(model, "sit")
