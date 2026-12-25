extends RefCounted

const Marks := preload("res://kit/marks.gd")

const RIVAL_SQUADS := [
	{
		"name": "Board Breakers",
		"short": "BREAKERS",
		"habit": "wall_bankers",
		"habit_label": "HABIT: WALL BANK SHOTS",
		"color": Color(0.92, 0.34, 0.14),
		"accent": Color(1.0, 0.85, 0.25),
		"models": ["ultimatemodularcharacters/punk", "ultimatemodularwomen/punk", "ultimatemodularcharacters/worker"],
		"players": ["Rico", "Vex", "Tank"],
	},
	{
		"name": "Iron Shins",
		"short": "SHINS",
		"habit": "tacklers",
		"habit_label": "HABIT: HEAVY SLIDE TACKLES",
		"color": Color(0.84, 0.14, 0.22),
		"accent": Color(0.95, 0.95, 0.95),
		"models": ["ultimatemodularcharacters/swat", "ultimatemodularwomen/soldier", "ultimatemodularcharacters/worker"],
		"players": ["Bruiser", "Kira", "Wall"],
	},
	{
		"name": "Sky Flyers",
		"short": "FLYERS",
		"habit": "lobbers",
		"habit_label": "HABIT: HIGH CROSS & HEADERS",
		"color": Color(0.14, 0.72, 0.42),
		"accent": Color(0.98, 0.95, 0.35),
		"models": ["ultimatemodularcharacters/beach_character", "ultimatemodularwomen/animated_woman", "ultimatemodularcharacters/adventurer"],
		"players": ["Gale", "Lina", "Hawk"],
	},
	{
		"name": "Flash Break",
		"short": "FLASH",
		"habit": "counters",
		"habit_label": "HABIT: DEEP SHELL & SPRINT",
		"color": Color(0.86, 0.62, 0.08),
		"accent": Color(0.15, 0.15, 0.18),
		"models": ["ultimatemodularcharacters/hoodie_character", "ultimatemodularwomen/animated_woman_8236", "ultimatemodularcharacters/casual_character"],
		"players": ["Bolt", "Nia", "Keeper"],
	},
	{
		"name": "Quick Touch",
		"short": "Q-TOUCH",
		"habit": "passers",
		"habit_label": "HABIT: ONE-TOUCH PASSING",
		"color": Color(0.56, 0.22, 0.86),
		"accent": Color(0.45, 0.95, 1.0),
		"models": ["ultimatemodularcharacters/casual_character", "ultimatemodularwomen/suit", "ultimatemodularcharacters/business_man"],
		"players": ["Sora", "Mina", "Pulse"],
	},
	{
		"name": "Thunderboots",
		"short": "THUNDER",
		"habit": "shooters",
		"habit_label": "HABIT: CHARGED POWER ROCKETS",
		"color": Color(0.16, 0.20, 0.28),
		"accent": Color(1.0, 0.42, 0.10),
		"models": ["ultimatemodularcharacters/king", "ultimatemodularwomen/adventurer", "ultimatemodularcharacters/farmer"],
		"players": ["Rex", "Juno", "Titan"],
	},
]

var _timers := {}  # player -> {hold_time, windup, windup_kind, dive_cd, action_cd}


func reset_state() -> void:
	_timers.clear()


func _st(p: Node3D) -> Dictionary:
	if not _timers.has(p):
		_timers[p] = {"hold": 0.0, "windup": 0.0, "windup_kind": "", "dive_cd": 0.0, "act_cd": 0.0, "pass_call": 0.0, "lob_call": 0.0}
	return _timers[p]


func notify_call(teammate: Node3D, lob: bool) -> void:
	var st := _st(teammate)
	if lob:
		st.lob_call = 0.8
	else:
		st.pass_call = 0.8


func step_all(d: float, game: Node3D) -> void:
	var skill := clampf(Yard.hard * 0.85 + float(game.round_idx - 1) * 0.12 + 0.12, 0.16, 1.0)
	if game.final_overdrive or (game.my_score > game.opp_score and game.match_time < 50.0):
		skill = minf(1.0, skill + 0.15)

	for p: Node3D in game.players:
		if p.is_human or p.mode in ["off", "celebrate"]:
			continue
		p.pad.rest()
		var st := _st(p)
		st.dive_cd = maxf(0.0, st.dive_cd - d)
		st.act_cd = maxf(0.0, st.act_cd - d)
		st.pass_call = maxf(0.0, st.pass_call - d)
		st.lob_call = maxf(0.0, st.lob_call - d)

		if game.ball.owner_player == p:
			st.hold += d
		else:
			st.hold = 0.0
			if st.windup > 0.0 and st.windup_kind in ["power", "lob", "bank"]:
				st.windup = 0.0
				st.windup_kind = ""

		if p.role == "keeper":
			_step_keeper(p, st, d, game, skill)
		elif p.side == "me":
			_step_teammate(p, st, d, game)
		else:
			_step_rival(p, st, d, game, skill)


func _step_keeper(p: Node3D, st: Dictionary, d: float, game: Node3D, skill: float) -> void:
	var ball: RigidBody3D = game.ball
	var home_z: float = game.court_half.y if p.side == "me" else -game.court_half.y
	var fwd_sign: float = -1.0 if p.side == "me" else 1.0
	var crease_z := home_z + fwd_sign * 1.18
	var gk_skill := lerpf(0.52, 0.96, skill) if p.side != "me" else lerpf(0.42, 0.62, skill)

	# If keeper holds the ball, quickly distribute to open teammate!
	if ball.owner_player == p:
		p.pad.go(Vector3(0, 0, fwd_sign), 0.35)
		if st.hold > (0.50 if p.side == "me" else 0.55):
			var mate := _best_pass_target(p, game)
			if mate:
				var aim_dir := (mate.global_position - p.global_position)
				aim_dir.y = 0.0
				p.face = atan2(-aim_dir.x, -aim_dir.z)
				p.rotation.y = p.face
				if p.global_position.distance_to(mate.global_position) > 12.0:
					game.do_lob(p, mate)
				else:
					game.do_pass(p, mate)
				st.hold = 0.0
			else:
				game.do_lob(p, null)
				st.hold = 0.0
		return

	# Check if an incoming shot is heading toward this keeper's goal mouth -> DIVE!
	var bz := ball.global_position.z
	var bvz := ball.linear_velocity.z
	var heading_in: bool = (bvz > 3.6 and p.side == "me") or (bvz < -3.6 and p.side != "me")
	if heading_in and st.dive_cd <= 0.0 and p.mode == "ground":
		var dist_z := absf(home_z - bz)
		var t_hit := dist_z / maxf(absf(bvz), 0.1)
		var react_win := lerpf(0.62, 1.05, gk_skill)
		if t_hit > 0.04 and t_hit < react_win and dist_z < 16.0:
			var pred: Vector3 = ball.predict_position(t_hit)
			if absf(pred.x) < game.goal_half_w + 0.85 and pred.y < game.goal_h + 0.6:
				var dx: float = pred.x - p.global_position.x
				if absf(dx) > 0.48 and absf(dx) < 3.8:
					var reach_ok := absf(dx) < lerpf(2.2, 3.5, gk_skill)
					if reach_ok:
						p.start_dive(Vector3(signf(dx), 0.0, 0.0))
						st.dive_cd = lerpf(1.15, 0.72, gk_skill)
						return

	# Sweep loose slow ball inside penalty box
	var dist_ball := p.global_position.distance_to(ball.global_position)
	if ball.owner_player == null and absf(bz - home_z) < 4.5 and absf(ball.global_position.x) < game.goal_half_w + 1.6 and dist_ball < 5.4:
		var to_b := ball.global_position - p.global_position
		p.pad.go(to_b, 1.0)
		p.pad.hold("r", dist_ball > 1.5)
		return

	# Guard the goal mouth along the bisecting angle
	var bx := clampf(ball.global_position.x * 0.78, -game.goal_half_w + 0.50, game.goal_half_w - 0.50)
	var step_out := clampf(1.0 - absf(bz - home_z) / 14.0, 0.0, 1.0) * 1.25
	var target := Vector3(bx, 0.0, crease_z + fwd_sign * step_out)
	var diff := target - p.global_position
	diff.y = 0.0
	if diff.length() > 0.20:
		p.pad.go(diff, clampf(diff.length() * 0.95, 0.45, 1.0))
		if diff.length() > 1.3 and gk_skill > 0.45:
			p.pad.hold("r", true)
	else:
		var to_b := ball.global_position - p.global_position
		p.face = lerp_angle(p.face, atan2(-to_b.x, -to_b.z), clampf(8.0 * d, 0.0, 1.0))
		p.rotation.y = p.face


func _step_teammate(p: Node3D, st: Dictionary, _d: float, game: Node3D) -> void:
	var ball: RigidBody3D = game.ball
	var human: Node3D = game.human
	var opp_goal := Vector3(0.0, 0.0, -game.court_half.y)
	p.set_open_signal(false)

	# 1. Teammate HAS the ball!
	if ball.owner_player == p:
		# Honor player's pass/cross call immediately!
		if st.lob_call > 0.0:
			st.lob_call = 0.0
			game.do_lob(p, human)
			return
		if st.pass_call > 0.0:
			st.pass_call = 0.0
			game.do_pass(p, human)
			return

		var d_goal := p.global_position.distance_to(opp_goal)
		var nearest_opp := _nearest_foe(p, game)
		var d_opp := p.global_position.distance_to(nearest_opp.global_position) if nearest_opp else 99.0
		var human_assisted: bool = (game._clock - game._last_pass_from_human) < 4.2

		# Finish clean team-assisted chances close to goal; otherwise feed human!
		if d_goal < (8.5 if human_assisted else 5.2) and (d_opp > 2.4 or human_assisted) and st.act_cd <= 0.0:
			var aim_x := _open_goal_x(-1.0, game)
			var shot_dir := (Vector3(aim_x, 0.0, -game.court_half.y) - p.global_position).normalized()
			p.face = atan2(-shot_dir.x, -shot_dir.z)
			p.rotation.y = p.face
			game.do_shot(p, 0.66 if human_assisted else 0.44, shot_dir)
			st.act_cd = 1.15
			return

		# Playmaker instinct: return a crisp 1-2 pass or high cross to human!
		if st.hold > 0.42 and (d_opp < 3.6 or human.global_position.z < p.global_position.z + 2.5 or st.hold > 0.85):
			if human.global_position.z < -game.court_half.y * 0.42 and d_opp < 4.0:
				game.do_lob(p, human)
			else:
				game.do_pass(p, human)
			st.act_cd = 0.65
			return

		# Otherwise drive forward toward the rival goal
		var drive := (Vector3(clampf(p.global_position.x * 0.5, -3.0, 3.0), 0.0, -game.court_half.y + 3.0) - p.global_position)
		p.pad.go(drive, 0.95)
		p.pad.hold("r", d_opp < 4.5 and p.wind > 0.3)
		return

	# 2. YOU (human) have the ball -> Offer yourself in an open attacking lane!
	if ball.owner_player == human:
		var side_x := -signf(human.global_position.x) if absf(human.global_position.x) > 1.2 else 1.0
		var target_x := side_x * minf(game.court_half.x - 2.1, 4.6)
		var target_z := clampf(human.global_position.z - 5.2, -game.court_half.y + 3.4, game.court_half.y - 4.0)
		var offer := Vector3(target_x, 0.0, target_z)
		var nearest_opp := _nearest_foe(p, game)
		if nearest_opp and nearest_opp.global_position.distance_to(offer) < 3.0:
			offer.x = clampf(offer.x - signf(nearest_opp.global_position.x - offer.x) * 2.2, -game.court_half.x + 1.8, game.court_half.x - 1.8)
		var to_off := offer - p.global_position
		to_off.y = 0.0
		if to_off.length() > 0.7:
			p.pad.go(to_off, clampf(to_off.length() * 0.45, 0.45, 1.0))
			p.pad.hold("r", to_off.length() > 4.0 and p.wind > 0.35)
		else:
			var to_h := human.global_position - p.global_position
			p.face = atan2(-to_h.x, -to_h.z)
			p.rotation.y = p.face
		# Signal OPEN when reasonably unmarked and ahead of human
		var clear_opp := nearest_opp == null or p.global_position.distance_to(nearest_opp.global_position) > 2.6
		if clear_opp and p.global_position.distance_to(human.global_position) > 4.0:
			p.set_open_signal(true)
		return

	# 3. Airborne ball nearby -> jump for a header!
	if ball.owner_player == null and ball.global_position.y > 0.95 and p.global_position.distance_to(Vector3(ball.global_position.x, 0, ball.global_position.z)) < 2.1:
		p.pad.go(ball.global_position - p.global_position, 0.9)
		if p.is_on_floor():
			p.pad.tap("a")
		return

	# 4. Defending or contesting loose ball!
	var d_me := p.global_position.distance_to(ball.global_position)
	var d_hum := human.global_position.distance_to(ball.global_position)
	if d_me < d_hum - 1.2 or ball.owner_player == null and d_me < 5.0:
		# Press the ball / ball carrier and tackle if rival has it!
		var lead: Vector3 = ball.predict_position(0.22)
		var to_b: Vector3 = lead - p.global_position
		p.pad.go(to_b, 1.0)
		p.pad.hold("r", d_me > 3.5 and p.wind > 0.25)
		if ball.owner_player != null and ball.owner_player.side != "me" and d_me < 2.5 and st.act_cd <= 0.0:
			p.start_tackle(to_b)
			st.act_cd = 1.1
	else:
		# Cover defensive lane between ball and our goal / mark free rival
		var my_goal := Vector3(0.0, 0.0, game.court_half.y - 3.0)
		var cover := ball.global_position.lerp(my_goal, 0.52)
		cover.x = clampf(cover.x - signf(human.global_position.x - ball.global_position.x) * 2.0, -game.court_half.x + 1.8, game.court_half.x - 1.8)
		var to_c := cover - p.global_position
		if to_c.length() > 0.6:
			p.pad.go(to_c, clampf(to_c.length() * 0.45, 0.4, 1.0))
			p.pad.hold("r", to_c.length() > 5.0 and p.wind > 0.35)


func _step_rival(p: Node3D, st: Dictionary, d: float, game: Node3D, skill: float) -> void:
	var ball: RigidBody3D = game.ball
	var habit: String = game.current_squad.habit
	var my_goal := Vector3(0.0, 0.0, game.court_half.y)  # target goal rivals attack (+z)
	var own_goal := Vector3(0.0, 0.0, -game.court_half.y)
	var partner := _rival_partner(p, game)

	# Execute active wind-up telegraphs!
	if st.windup > 0.0:
		st.windup -= d
		if st.windup_kind == "tackle":
			p.pad.go(ball.global_position - p.global_position, 0.3)
			if st.windup <= 0.0:
				st.windup_kind = ""
				p.start_tackle(ball.global_position - p.global_position)
				st.act_cd = lerpf(1.7, 1.0, skill)
			return
		elif st.windup_kind == "power" and ball.owner_player == p:
			var aim_x := _open_goal_x(1.0, game)
			var sdir := (Vector3(aim_x, 0.0, game.court_half.y) - p.global_position).normalized()
			p.face = lerp_angle(p.face, atan2(-sdir.x, -sdir.z), clampf(10.0 * d, 0.0, 1.0))
			p.rotation.y = p.face
			if st.windup <= 0.0:
				st.windup_kind = ""
				game.do_shot(p, lerpf(0.68, 0.92, skill), sdir)
				st.act_cd = lerpf(1.5, 0.9, skill)
			return
		elif st.windup_kind == "bank" and ball.owner_player == p:
			if st.windup <= 0.0:
				st.windup_kind = ""
				var wall_x: float = game.court_half.x if p.global_position.x >= 0.0 else -game.court_half.x
				var bank_pt := Vector3(wall_x, 0.0, lerpf(p.global_position.z, game.court_half.y, 0.55))
				var bdir := (bank_pt - p.global_position).normalized()
				p.face = atan2(-bdir.x, -bdir.z)
				p.rotation.y = p.face
				game.do_shot(p, 0.72, bdir)
				st.act_cd = 1.2
			return

	# 1. Rival HAS the ball!
	if ball.owner_player == p:
		var d_goal := p.global_position.distance_to(my_goal)
		var nearest_def := _nearest_foe(p, game)
		var d_def := p.global_position.distance_to(nearest_def.global_position) if nearest_def else 99.0

		# Habit-specific offensive behavior!
		if habit == "shooters" and d_goal < 14.5 and st.act_cd <= 0.0:
			st.windup = lerpf(0.68, 0.44, skill)
			st.windup_kind = "power"
			p.set_telegraph("power", st.windup)
			return

		if habit == "wall_bankers" and absf(p.global_position.x) > game.court_half.x * 0.42 and p.global_position.z > -2.0 and st.act_cd <= 0.0 and st.hold > 0.65:
			st.windup = 0.36
			st.windup_kind = "bank"
			p.set_telegraph("power", 0.36)
			return

		if habit == "passers" and partner and st.hold > lerpf(1.25, 0.72, skill) and st.act_cd <= 0.0:
			if d_goal > 8.0 or d_def < 3.2:
				game.do_pass(p, partner)
				st.act_cd = 0.9
				return

		if habit == "lobbers" and partner and absf(p.global_position.x) > 3.2 and p.global_position.z > 2.5 and st.act_cd <= 0.0 and st.hold > 0.5:
			p.set_telegraph("lob", 0.25)
			game.do_lob(p, partner)
			st.act_cd = 1.4
			return

		if habit == "counters" and partner and p.global_position.z < 0.0 and partner.global_position.z > p.global_position.z + 3.5 and st.act_cd <= 0.0:
			game.do_pass(p, partner)
			st.act_cd = 1.0
			return

		# Standard close-range shot!
		var hard_boost := maxf(0.0, (Yard.hard - 0.5) * 2.0)
		var shoot_range := lerpf(10.5, 14.5, skill) + hard_boost * 1.2
		if d_goal < shoot_range and st.act_cd <= 0.0:
			var aim_x := _open_goal_x(1.0, game)
			var err := (1.0 - skill) * 0.90 * (1.0 if fmod(game.match_time * 3.7, 2.0) < 1.0 else -1.0)
			var sdir := (Vector3(aim_x + err, 0.0, game.court_half.y) - p.global_position).normalized()
			p.face = atan2(-sdir.x, -sdir.z)
			p.rotation.y = p.face
			game.do_shot(p, lerpf(0.58, 0.92, skill), sdir)
			st.act_cd = lerpf(1.20, 0.66, skill)
			return

		# Pass if heavily pressured and partner is open
		if partner and d_def < 2.2 and st.hold > 0.45 and st.act_cd <= 0.0:
			game.do_pass(p, partner)
			st.act_cd = 1.0
			return

		# Dribble toward attack target (wall_bankers & lobbers hug the wings!)
		var target_x := 0.0
		if habit in ["wall_bankers", "lobbers"]:
			var sx := 1.0 if p.global_position.x >= 0.0 else -1.0
			target_x = sx * (game.court_half.x - 1.9)
		else:
			target_x = clampf(p.global_position.x * 0.65, -3.5, 3.5)
		var drive := Vector3(target_x, 0.0, game.court_half.y - 2.4) - p.global_position
		if nearest_def and d_def < 3.2:
			var away := (p.global_position - nearest_def.global_position)
			away.y = 0.0
			drive = drive.normalized() + away.normalized() * 0.65
		p.pad.go(drive, lerpf(0.72, 1.0, skill))
		p.pad.hold("r", (habit == "counters" or d_def < 4.5) and p.wind > 0.25 and skill > 0.25)
		return

	# 2. Partner has the ball -> support run according to habit!
	if ball.owner_player != null and ball.owner_player.side == p.side:
		var sup_x := -signf(ball.global_position.x) * minf(game.court_half.x - 2.0, 4.4)
		var sup_z := clampf(ball.global_position.z + 4.8, -game.court_half.y + 4.0, game.court_half.y - 2.6)
		if habit == "lobbers":
			sup_x = clampf(-signf(ball.global_position.x) * 1.4, -2.2, 2.2)
			sup_z = game.court_half.y - 3.6
		var to_sup := Vector3(sup_x, 0.0, sup_z) - p.global_position
		p.pad.go(to_sup, clampf(to_sup.length() * 0.45, 0.4, 0.95))
		p.pad.hold("r", to_sup.length() > 4.5 and p.wind > 0.35)
		return

	# 3. Airborne cross near rival in the box -> Jump for Header!
	if ball.owner_player == null and ball.global_position.y > 0.95 and p.global_position.distance_to(Vector3(ball.global_position.x, 0, ball.global_position.z)) < 2.2:
		p.pad.go(ball.global_position - p.global_position, 0.95)
		if p.is_on_floor() and (habit == "lobbers" or skill > 0.4):
			p.pad.tap("a")
		return

	# 4. Defending or chasing loose ball!
	var d_me := p.global_position.distance_to(ball.global_position)
	var d_part := partner.global_position.distance_to(ball.global_position) if partner else 999.0
	var am_chaser := d_me <= d_part + 0.6

	# "counters" sit deeper unless ball enters their half!
	if habit == "counters" and ball.global_position.z > 2.5 and not am_chaser:
		var shell := Vector3(clampf(-ball.global_position.x * 0.5, -4.0, 4.0), 0.0, -game.court_half.y * 0.42)
		p.pad.go(shell - p.global_position, 0.78)
		return

	if am_chaser:
		var lead: Vector3 = ball.predict_position(0.18)
		var to_b: Vector3 = lead - p.global_position
		var push_spd := lerpf(0.76, 1.0, skill)
		p.pad.go(to_b, push_spd)
		p.pad.hold("r", d_me > 2.6 and p.wind > 0.22 and (habit == "tacklers" or skill > 0.25))

		# Telegraphed slide tackle! (Frequent & longer for "tacklers" so players can read & bait them!)
		var tackle_dist := 3.8 if habit == "tacklers" else 2.7
		if ball.owner_player != null and ball.owner_player.side == "me" and d_me < tackle_dist and st.act_cd <= 0.0:
			var wants_tackle := habit == "tacklers" or skill > 0.30
			if wants_tackle:
				st.windup = 0.24 if habit == "tacklers" else 0.30
				st.windup_kind = "tackle"
				p.set_telegraph("tackle", st.windup)
	else:
		# Second rival guards the central shooting lane directly between ball and own goal!
		var def_pt := ball.global_position.lerp(own_goal + Vector3(0, 0, 2.8), 0.48)
		if habit == "counters":
			def_pt = Vector3(clampf(-ball.global_position.x * 0.8, -4.5, 4.5), 0.0, clampf(ball.global_position.z + 5.0, -2.0, game.court_half.y - 4.0))
		var to_d := def_pt - p.global_position
		if to_d.length() > 0.55:
			p.pad.go(to_d, clampf(to_d.length() * 0.52, 0.45, 0.96))
			p.pad.hold("r", to_d.length() > 3.8 and p.wind > 0.35)


func _rival_partner(p: Node3D, game: Node3D) -> Node3D:
	for o: Node3D in game.players:
		if o != p and o.side == p.side and o.role != "keeper":
			return o
	return null


func _best_pass_target(p: Node3D, game: Node3D) -> Node3D:
	var best: Node3D = null
	var score := -1e9
	for o: Node3D in game.players:
		if o == p or o.side != p.side:
			continue
		var s := (10.0 if o.role != "keeper" else 0.0) - p.global_position.distance_to(o.global_position) * 0.25
		if o.is_human:
			s += 3.5
		if s > score:
			score = s
			best = o
	return best


func _nearest_foe(p: Node3D, game: Node3D) -> Node3D:
	var best: Node3D = null
	var best_d := 1e9
	for o: Node3D in game.players:
		if o.side != p.side and o.role != "keeper":
			var d := p.global_position.distance_to(o.global_position)
			if d < best_d:
				best_d = d
				best = o
	return best


func _open_goal_x(goal_end_sign: float, game: Node3D) -> float:
	var gk: Node3D = game.opp_keeper if goal_end_sign < 0.0 else game.my_keeper
	var gk_x := gk.global_position.x if is_instance_valid(gk) else 0.0
	var corner: float = float(game.goal_half_w) - 0.58
	return -corner if gk_x >= 0.0 else corner
