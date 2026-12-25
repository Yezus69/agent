extends "res://yard/game.gd"

const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Marks := preload("res://kit/marks.gd")
const Arena := preload("res://play/goal_yard/arena.gd")
const Ball := preload("res://play/goal_yard/ball.gd")
const Player := preload("res://play/goal_yard/player.gd")
const AI := preload("res://play/goal_yard/ai.gd")
const Board := preload("res://play/goal_yard/board.gd")

const MATCH_SECONDS := 120.0
const ROUND_POOLS := [0.30, 0.32, 0.38]

var arena: Arena
var ball: Ball
var cam: Cam
var hud: Hud
var board: Board
var ai := AI.new()

var human: Player
var teammate: Player
var my_keeper: Player
var opp_a: Player
var opp_b: Player
var opp_keeper: Player
var players: Array[Player] = []

var court_half := Vector2(8.0, 13.5)
var goal_half_w := 2.5
var goal_h := 2.45

var my_color := Color(0.16, 0.56, 0.96)
var my_accent := Color(1.0, 0.88, 0.25)
var my_team_name := "BLUE YARD"
var bracket: Array = []
var current_squad := {}

var round_idx := 1  # 1, 2, 3 (Final)
var goal_cap := 3
var my_score := 0
var opp_score := 0
var match_time := MATCH_SECONDS
var golden_goal := false
var final_overdrive := false

var phase := "kickoff"  # "kickoff", "live", "goal_pause", "round_pause", "done"
var phase_timer := 0.0
var kickoff_side := "me"
var match_gain_given := 0.0
var _goals_gained := 0
var _lock_on := false
var _last_pass_from_human := -10.0
var _last_pass_to_human := -10.0
var _chase_timer := 0.0
var _was_chased := false
var _def_half_steal_time := -10.0
var _wind_noted := false
var _clock := 0.0
var _phys_step := 0
var _seen := DisplayServer.get_name() != "headless"


func about() -> Dictionary:
	return {
		"title": "Goal Yard",
		"manual": "3v3 street-ball cup! Win three two-minute matches (Quarterfinal, Semifinal, Final) to lift the trophy; lose one and you are out. Lead when the 2:00 clock ends (Golden Goal overtime if tied). Left stick runs and aims; R sprints (watch stamina); A jumps and heads high balls; X passes to the teammate you point at (or calls for a pass); Y lobs high crosses over keepers; hold and release ZR to charge a power shot or diving header; B slide-tackles rivals (or step-over feints with the ball); ZL shields the ball in close dribble; L toggles ball camera. Bank passes off the walls, grab sideline water bottles to recover, and read each rival team's habit!",
		"buttons": {
			"a": "jump / aerial header",
			"b": "slide tackle / feint dodge",
			"x": "pass to aimed teammate / call for pass",
			"y": "lob / high cross",
			"zr": "hold to charge shot, release to shoot",
			"r": "hold to sprint",
			"zl": "shield / close dribble",
			"l": "toggle ball camera",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 9, 10],
		"minutes": 9,
	}


func build(r: RandomNumberGenerator) -> void:
	# Choose player team palette & 3 unique rival squads for the tournament bracket
	var my_palettes := [
		["BLUE FC", Color(0.16, 0.56, 0.96), Color(1.0, 0.88, 0.25)],
		["COBALT", Color(0.12, 0.44, 0.88), Color(0.35, 0.98, 0.95)],
		["SKY FC", Color(0.10, 0.68, 0.86), Color(1.0, 0.92, 0.30)],
	]
	var mp: Array = my_palettes[r.randi() % my_palettes.size()]
	my_team_name = mp[0]
	my_color = mp[1]
	my_accent = mp[2]

	var pool := AI.RIVAL_SQUADS.duplicate(true)
	bracket.clear()
	for _i in 3:
		var idx := r.randi() % pool.size()
		bracket.append(pool.pop_at(idx))
	current_squad = bracket[0]

	# Build procedural venue (Yard / Hall / Beach)
	arena = Arena.new()
	add_child(arena)
	arena.build_venue(r, my_color, current_squad.color)
	court_half = arena.court_half
	goal_half_w = arena.goal_half_w
	goal_h = arena.goal_h

	# Spawn real Jolt RigidBody3D Ball
	ball = Ball.new()
	add_child(ball)
	ball.setup(r, arena.venue_kind, court_half, goal_half_w, arena.goal_depth, arena.wall_h, arena.surface_drag, arena.wind_vec, arena.wet_pitch)
	Yard.thing(ball, "ball", {"good": true, "size": Vector3.ONE * (ball.radius * 2.0)})

	# Spawn 3v3 teams (reusing lean model set for fast <2.5s build!)
	var my_models := ["ultimatemodularcharacters/casual_character", "ultimatemodularwomen/animated_woman", "ultimatemodularcharacters/casual_character"]
	if arena.venue_kind == "beach":
		my_models = ["ultimatemodularcharacters/beach_character", "ultimatemodularwomen/animated_woman", "ultimatemodularcharacters/beach_character"]
	var mate_names := ["Kai", "Milo", "Zoe", "Leo", "Tessa"]
	var mate_name: String = mate_names[r.randi() % mate_names.size()]

	human = _spawn_player({"human": true, "side": "me", "role": "captain", "title": "Captain", "color": my_color, "accent": my_accent, "model": my_models[0], "wet": arena.wet_pitch})
	teammate = _spawn_player({"human": false, "side": "me", "role": "winger", "title": mate_name, "color": my_color, "accent": my_accent, "model": my_models[1], "wet": arena.wet_pitch, "speed_mul": 0.96})
	my_keeper = _spawn_player({"human": false, "side": "me", "role": "keeper", "title": "GK", "color": Color(0.95, 0.78, 0.16), "accent": my_color, "model": my_models[2], "wet": arena.wet_pitch, "speed_mul": 0.90})

	var opp_spd := lerpf(0.80, 0.99, Yard.hard)
	opp_a = _spawn_player({"human": false, "side": "opp", "role": "winger", "title": current_squad.players[0], "color": current_squad.color, "accent": current_squad.accent, "model": current_squad.models[0], "wet": arena.wet_pitch, "speed_mul": opp_spd})
	opp_b = _spawn_player({"human": false, "side": "opp", "role": "winger", "title": current_squad.players[1], "color": current_squad.color, "accent": current_squad.accent, "model": current_squad.models[1], "wet": arena.wet_pitch, "speed_mul": opp_spd * 0.96})
	opp_keeper = _spawn_player({"human": false, "side": "opp", "role": "keeper", "title": current_squad.players[2], "color": Color(0.96, 0.42, 0.12), "accent": current_squad.accent, "model": current_squad.models[2], "wet": arena.wet_pitch, "speed_mul": lerpf(0.76, 0.94, Yard.hard)})

	for p in [teammate, my_keeper]:
		Yard.thing(p, "teammate", {"good": true, "size": Vector3(0.7, 1.72, 0.7)})
	for p in [opp_a, opp_b, opp_keeper]:
		Yard.thing(p, "rival", {"hurts": true, "size": Vector3(0.7, 1.72, 0.7)})

	# Camera: elevated broadcast-action view that glides cleanly over low dasher boards
	cam = Cam.new(human, {"kind": "behind", "distance": 5.8, "height": 1.72, "tilt": -0.29, "fov": 72.0, "drift": 0.55, "lag": 0.08, "cross": false})
	add_child(cam)

	# HUD + Broadcast Scoreboard
	hud = Hud.new("modern", {"pause": false, "hints": false, "at": {"health": "tl", "stamina": "tl", "goal": "bl"}})
	add_child(hud)
	board = Board.new()
	board.court_half = court_half
	board.my_name = my_team_name
	board.my_color = my_color
	add_child(board)

	_start_round(1, true)
	hud.title("GOAL YARD", "%s — %s\n3v3 Street Cup: Win 3 Matches to Lift the Trophy" % [arena.venue_name, ball.spec.name], "Press START or A", func():
		for pl: Player in players:
			pl.set_badge_visible(true))


func _spawn_player(cfg: Dictionary) -> Player:
	var p := Player.new()
	add_child(p)
	p.setup(cfg)
	players.append(p)
	return p


func _start_round(idx: int, first := false) -> void:
	round_idx = idx
	current_squad = bracket[clampi(idx - 1, 0, bracket.size() - 1)]
	goal_cap = 5 if idx == 3 else 4
	my_score = 0
	opp_score = 0
	match_time = MATCH_SECONDS
	golden_goal = false
	final_overdrive = false
	match_gain_given = 0.0
	_goals_gained = 0
	kickoff_side = "me"
	ai.reset_state()

	# Scale rival speed cleanly from easy (0.0) to hard (1.0) and across tournament rounds
	var base_spd := lerpf(0.84, 1.06, Yard.hard) + float(idx - 1) * 0.03
	opp_a.speed_mul = minf(1.10, base_spd)
	opp_b.speed_mul = minf(1.07, base_spd * 0.97)
	opp_keeper.speed_mul = minf(1.06, lerpf(0.84, 1.02, Yard.hard) + float(idx - 1) * 0.03)

	if not first:
		opp_a.swap_rival_look(current_squad.players[0], current_squad.color, current_squad.accent, current_squad.models[0])
		opp_b.swap_rival_look(current_squad.players[1], current_squad.color, current_squad.accent, current_squad.models[1])
		opp_keeper.swap_rival_look(current_squad.players[2], Color(0.96, 0.42, 0.12), current_squad.accent, current_squad.models[2])
		arena.reset_props_for_match()
		Yard.heal(1.0, "between matches")
		Yard.did("prepare")

	arena.set_final_presentation(idx == 3)
	_place_kickoff()

	phase = "kickoff"
	phase_timer = 0.95
	var rname: String = ["R1/3", "SEMI", "FINAL"][idx - 1]
	hud.goal("%s: Beat %s in 2:00" % [rname, current_squad.name])
	board.opp_name = current_squad.get("short", current_squad.name).to_upper()
	board.opp_habit = current_squad.habit_label
	board.opp_color = current_squad.color
	board.round_idx = round_idx
	board.goal_cap = goal_cap
	board.show_banner("%s: vs %s" % [rname, current_squad.name.to_upper()], current_squad.habit_label, current_squad.color.lightened(0.35), 2.2)
	cam.snap()


func _place_kickoff() -> void:
	ball.reset_at(Vector3.ZERO, 0.48)
	var me_off := 2.6 if kickoff_side == "me" else 3.3
	var opp_off := 2.6 if kickoff_side == "opp" else 3.3
	human.put(Vector3(0.0, 0.05, me_off), 0.0)
	teammate.put(Vector3(court_half.x * 0.46, 0.05, me_off + 2.4), 0.0)
	my_keeper.put(Vector3(0.0, 0.05, court_half.y - 1.25), 0.0)

	opp_a.put(Vector3(0.0, 0.05, -opp_off), PI)
	opp_b.put(Vector3(-court_half.x * 0.44, 0.05, -opp_off - 2.2), PI)
	opp_keeper.put(Vector3(0.0, 0.05, -court_half.y + 1.25), PI)
	for p in players:
		p.wind = 1.0
		p.tired = false


func _physics_process(d: float) -> void:
	_clock += d
	if get_tree().paused or phase == "done":
		return

	# Update HUD scoreboard mirrors
	board.my_score = my_score
	board.opp_score = opp_score
	board.match_clock = match_time
	board.golden_goal = golden_goal
	board.is_charging = human.charging
	board.charge_ratio = clampf(human.charge_time / human.charge_max, 0.0, 1.0)
	board.lock_on_active = _lock_on

	match phase:
		"kickoff":
			phase_timer -= d
			for p in players:
				p.step_physics(d, court_half, false)
			if phase_timer <= 0.0:
				phase = "live"
				board.show_banner("KICKOFF!", "", my_accent, 0.9)
		"goal_pause":
			phase_timer -= d
			for p in players:
				p.step_physics(d, court_half, false)
			if phase_timer <= 0.0:
				_place_kickoff()
				phase = "kickoff"
				phase_timer = 0.55
		"round_pause":
			phase_timer -= d
			for p in players:
				p.step_physics(d, court_half, false)
			if phase_timer <= 0.0:
				_start_round(round_idx + 1, false)
		"live":
			_step_live_match(d)

	_sync_radar()


func _step_live_match(d: float) -> void:
	# Clock & Final Overdrive check
	if not golden_goal:
		match_time = maxf(0.0, match_time - d)
		if round_idx == 3 and not final_overdrive and (match_time < 45.0 or opp_score < my_score):
			final_overdrive = true
			Yard.did("boss phase")
			opp_a.speed_mul = minf(1.06, opp_a.speed_mul + 0.05)
			opp_b.speed_mul = minf(1.04, opp_b.speed_mul + 0.05)
			board.show_banner("FINAL OVERDRIVE!", "%s TURN UP THE PRESS!" % current_squad.name.to_upper(), Color(1.0, 0.45, 0.15), 2.0)
		if match_time <= 0.0:
			if my_score > opp_score:
				Yard.did("in time")
				_win_round("FULL TIME VICTORY!")
				return
			elif opp_score > my_score:
				_lose_tournament("ELIMINATED AT FULL TIME")
				return
			else:
				golden_goal = true
				board.show_banner("GOLDEN GOAL!", "NEXT GOAL WINS THE MATCH!", Color(1.0, 0.85, 0.2), 2.2)

	# AI decisions (30 Hz) + Player movement (60 Hz)
	_phys_step += 1
	if _phys_step % 2 == 0:
		ai.step_all(d * 2.0, self)
	for p in players:
		p.step_physics(d, court_half, ball.owner_player == p)

	# Human football actions (Pass, Lob, Charge Shot, Header, Tackle, Feint, Ball Cam)
	_step_human_actions(d)

	# Possession, Dribble pocket, Tackles, Headers, Keeper saves
	_step_ball_interactions(d)
	if _phys_step % 2 == 0:
		_step_loose_props(d * 2.0)
	_check_goals()

	# Track wind & chased/shake-off pieces of play
	if not _wind_noted and arena.wind_vec.length() > 1.2 and ball.air_time > 0.6 and ball.last_touch_player == human:
		_wind_noted = true
		Yard.did("wind")
	var near_rival := minf(human.global_position.distance_to(opp_a.global_position), human.global_position.distance_to(opp_b.global_position))
	if ball.owner_player == human:
		if near_rival < 3.0:
			_chase_timer += d
			if _chase_timer > 0.6 and not _was_chased:
				_was_chased = true
				Yard.did("chased")
		elif _was_chased and near_rival > 5.2:
			_was_chased = false
			_chase_timer = 0.0
			Yard.did("shake off")
	else:
		_chase_timer = 0.0
		_was_chased = false


func _step_human_actions(d: float) -> void:
	# L: Toggle ball-focus camera
	if human.pad.pressed("l"):
		_lock_on = not _lock_on
		human.foe = ball if _lock_on else null
		if _lock_on:
			Yard.did("lock on")

	# Highlight aimed teammate whenever human has ball
	var aimed_mate := _pick_aimed_teammate(human)
	var has_ball := ball.owner_player == human
	for m in [teammate, my_keeper]:
		m.set_pass_highlight(has_ball and m == aimed_mate)

	if human.mode in ["stun", "tackle", "dive", "off"]:
		human.charging = false
		human.charge_time = 0.0
		return

	var d_ball := human.global_position.distance_to(ball.global_position)
	var air_ball := ball.global_position.y > 0.85 and d_ball < 2.2

	# A in air or near high ball -> Aerial Header!
	if (human.mode == "air" or human.pad.pressed("a")) and air_ball and human.header_cd <= 0.0 and ball.owner_player == null:
		if human.global_position.y > 0.25 or ball.global_position.y < 1.95:
			do_header(human, human.pad.down("zr") or human.charging)
			return

	# B: Slide Tackle (off-ball) or Step-Over Feint (on-ball)
	if human.pad.pressed("b"):
		if has_ball:
			var near_t := _any_rival_tackling_near(human)
			human.start_feint(human.get_wish_world())
			if near_t:
				Yard.did("dodge a strike")
		else:
			var tdir := human.get_wish_world()
			if tdir.length_squared() < 0.05:
				tdir = ball.global_position - human.global_position
			human.start_tackle(tdir)
		return

	# X: Pass to aimed teammate (with ball / very close) OR Call for pass (when teammate has ball)
	if human.pad.pressed("x"):
		if has_ball or (ball.owner_player == null and d_ball < 1.45 and ball.global_position.y < 1.0):
			do_pass(human, aimed_mate)
			return
		elif ball.owner_player != null and ball.owner_player.side == "me":
			ai.notify_call(ball.owner_player, false)
			Yard.did("command")
			if _seen:
				Marks.say(human, "PASS!", 2.1, my_accent, 0.65)
			return

	# Y: Lob / High Cross (with ball / very close) OR Call for cross (when teammate has ball)
	if human.pad.pressed("y"):
		if has_ball or (ball.owner_player == null and d_ball < 1.45 and ball.global_position.y < 1.1):
			do_lob(human, aimed_mate)
			return
		elif ball.owner_player != null and ball.owner_player.side == "me":
			ai.notify_call(ball.owner_player, true)
			Yard.did("command")
			if _seen:
				Marks.say(human, "CROSS!", 2.1, my_accent, 0.65)
			return

	# ZR: Hold to charge shot, release to fire! (Allows pre-charging when running onto ball within 2.4m!)
	var can_charge := has_ball or (ball.owner_player == null and d_ball < 2.4)
	if human.pad.down("zr"):
		if can_charge or human.charging:
			human.charging = true
			human.charge_time += d
			if human.charge_time >= 1.18 and (has_ball or (ball.owner_player == null and d_ball < 1.55)):
				_release_human_shot()
	elif human.charging:
		if has_ball or (ball.owner_player == null and d_ball < 1.65):
			_release_human_shot()
		else:
			human.precharge_grace = 0.22
			human.charging = false


func _release_human_shot() -> void:
	var power := clampf(human.charge_time / human.charge_max, 0.16, 1.0)
	human.charging = false
	human.charge_time = 0.0
	var aim := human.get_wish_world()
	var to_goal := (Vector3(0.0, 0.0, -court_half.y) - human.global_position).normalized()
	if aim.length_squared() < 0.04:
		aim = human.forward()
	else:
		aim = aim.normalized()
	# Gentle smart aim-assist toward goal mouth if pointing within ~38 degrees of the rival goal
	if aim.dot(to_goal) > 0.78:
		var corner_x := clampf(aim.x * 4.5, -goal_half_w + 0.45, goal_half_w - 0.45)
		var goal_aim := (Vector3(corner_x, 0.0, -court_half.y) - human.global_position).normalized()
		aim = aim.lerp(goal_aim, 0.48).normalized()
	if ball.global_position.y > 0.85 and human.mode == "air":
		do_header(human, true)
	else:
		do_shot(human, power, aim)


func _step_ball_interactions(d: float) -> void:
	# 1. Check active tackles & keeper dives hitting opponents or ball
	for p in players:
		if p.mode == "tackle":
			# Steal ball cleanly if close
			var db := p.global_position.distance_to(Vector3(ball.global_position.x, p.global_position.y, ball.global_position.z))
			if db < 1.25 and ball.global_position.y < 0.9 and ball.kick_lock_player != p:
				var prev_owner := ball.owner_player
				if prev_owner != null and prev_owner.side != p.side:
					if prev_owner.shielding:
						# Timed shield blocks/parries rival tackle!
						if prev_owner.is_human:
							Yard.did("block")
							if prev_owner.mode_time < 0.45:
								Yard.did("parry")
						p.knock_stun(prev_owner.global_position, 4.5, 0.45)
						continue
					var knocked: bool = prev_owner.knock_stun(p.global_position, 6.2, 0.56)
					if knocked:
						if prev_owner.is_human:
							_hurt_human(0.16, "tackled by " + p.title)
						elif p.is_human:
							Yard.did("hit")
							Yard.did("stun")
							Yard.did("steal")
							Yard.treat("steal")
							if p.global_position.z > 0.2:
								_def_half_steal_time = _clock
							hud.pop("STEAL!", p.global_position + Vector3(0, 2.0, 0), my_accent)
				elif p.is_human and ball.last_touch_side == "opp":
					Yard.did("steal")
					Yard.treat("intercept")
				ball.kick(p.tackle_dir * 8.2 + Vector3(0, 1.4, 0), Vector3.ZERO, p, "tackle", 0.16)

		elif p.mode == "dive":
			# Keeper diving save hitbox!
			var bpos := ball.global_position
			var gk_center := p.global_position + Vector3(0, 0.85, 0)
			var lateral := absf(bpos.x - gk_center.x)
			var depth := absf(bpos.z - gk_center.z)
			if lateral < 1.55 and depth < 1.15 and bpos.y < 2.35 and ball.kick_lock_player != p:
				var out_z := -1.0 if p.side == "me" else 1.0
				var parry_dir := Vector3(signf(p.dive_dir.x) * 0.85, 0.42, out_z * 0.95).normalized()
				ball.kick(parry_dir * maxf(10.0, ball.linear_velocity.length() * 0.68), Vector3.ZERO, p, "save", 0.30)
				if p.side == "me":
					Yard.did("block")
					Yard.treat("keeper save")
				board.show_banner("DIVING SAVE!", p.title.to_upper(), Color(0.45, 0.92, 1.0), 1.1)
				if _seen:
					Marks.burst(self, bpos, "sparks", 1.2, Color(0.5, 0.95, 1.0))
					cam.shake(0.22)
		elif p.role == "keeper" and p.mode == "ground" and ball.owner_player == null and ball.kick_lock_player != p:
			# Standing goalkeeper reaction block on shots straight at their torso!
			var bpos := ball.global_position
			var heading_at: bool = (ball.linear_velocity.z > 4.5 and p.side == "me") or (ball.linear_velocity.z < -4.5 and p.side != "me")
			if heading_at and absf(bpos.x - p.global_position.x) < 0.95 and absf(bpos.z - p.global_position.z) < 0.95 and bpos.y < 2.15:
				var out_z := -1.0 if p.side == "me" else 1.0
				var deflect := Vector3(signf(bpos.x - p.global_position.x) * 0.7, 0.38, out_z).normalized()
				ball.kick(deflect * maxf(8.5, ball.linear_velocity.length() * 0.55), Vector3.ZERO, p, "save", 0.30)
				if p.side == "me":
					Yard.did("block")
					Yard.treat("keeper save")
				board.show_banner("SAVED!", p.title.to_upper(), Color(0.45, 0.92, 1.0), 0.95)
				if _seen:
					Marks.burst(self, bpos, "sparks", 0.95, Color(0.5, 0.95, 1.0))

	# 2. Claim loose ball (or intercept pass) into soft-touch dribble
	if ball.owner_player == null:
		var best_claimer: Player = null
		var best_dist := 1.08
		for p in players:
			if p.mode in ["stun", "tackle", "dive", "off", "celebrate"]:
				continue
			if p == ball.kick_lock_player and ball.kick_lock_time > 0.0:
				continue
			var bp := ball.global_position
			if bp.y > (1.35 if p.role == "keeper" else 0.78):
				continue
			var flat := Vector2(bp.x - p.global_position.x, bp.z - p.global_position.z).length()
			var reach := 1.25 if p.role == "keeper" else 1.02
			if flat < reach and flat < best_dist:
				# High speed shots can only be trapped by keepers or deflected!
				if ball.linear_velocity.length() > 14.5 and p.role != "keeper" and ball.last_touch_side != p.side:
					# Body block on rocket shot!
					var defl := (p.forward() * 0.7 + Vector3(0, 0.35, 0)).normalized() * 6.5
					ball.kick(defl, Vector3.ZERO, p, "block", 0.25)
					if p.is_human:
						Yard.did("block")
						Yard.treat("shot block")
					return
				best_dist = flat
				best_claimer = p
		if best_claimer:
			var was_opp := ball.last_touch_side != "" and ball.last_touch_side != best_claimer.side
			var was_mate := ball.last_touch_side == best_claimer.side and ball.last_touch_player != best_claimer
			ball.owner_player = best_claimer
			if best_claimer.is_human:
				Yard.did("roll a ball")
				if was_opp:
					Yard.did("steal")
					Yard.treat("intercept")
					if best_claimer.global_position.z > 0.2:
						_def_half_steal_time = _clock
				elif was_mate:
					_last_pass_to_human = _clock
					if best_claimer.global_position.z > 0.2:
						_def_half_steal_time = _clock
					Yard.did("helped")
					Yard.treat("pass received")
				if best_claimer.precharge_grace > 0.0:
					best_claimer.precharge_grace = 0.0
					do_shot(best_claimer, 0.62, best_claimer.forward())
					return
			elif best_claimer.side == "me" and ball.last_touch_player == human and was_mate:
				_last_pass_from_human = _clock
				Yard.did("helped")
				Yard.treat("pass completed")
				if ball.wall_bounces_since_touch > 0:
					Yard.did("bounce")
					Yard.did("outplay")
			ball.record_touch(best_claimer, "dribble")

	# 3. Physics-driven Soft-Touch Dribble pocket (ball stays a live RigidBody3D!)
	if is_instance_valid(ball.owner_player):
		var op: Player = ball.owner_player
		if op.mode in ["stun", "tackle", "dive", "off", "celebrate"] or op.global_position.distance_to(ball.global_position) > 2.35:
			ball.owner_player = null
		else:
			var pocket_dist := 0.50 if op.shielding else (0.82 if op.sprinting else 0.64)
			var pocket := op.global_position + op.forward() * pocket_dist + Vector3(op.velocity.x, 0, op.velocity.z) * 0.05
			pocket.y = ball.radius
			var delta := pocket - ball.global_position
			var want_v := delta * 15.0 + Vector3(op.velocity.x, 0.0, op.velocity.z) * 0.55
			want_v.y = clampf((ball.radius - ball.global_position.y) * 14.0, -4.0, 4.0)
			ball.linear_velocity = ball.linear_velocity.lerp(want_v, clampf(22.0 * d, 0.0, 1.0))
			ball.angular_velocity = Vector3(ball.linear_velocity.z / ball.radius, 0.0, -ball.linear_velocity.x / ball.radius)

			# Contested standing steal when a defender steps right into an unshielded ball pocket!
			for o in players:
				if o.side != op.side and o.mode == "ground" and o.tackle_cd <= 0.0:
					var d_p := o.global_position.distance_to(ball.global_position)
					if d_p < 0.72 and not op.shielding and o.forward().dot((ball.global_position - o.global_position).normalized()) > 0.3:
						if op.is_human and o.global_position.distance_to(op.global_position) < 0.9:
							# Rival pokes ball loose if you dribble straight into their chest
							ball.kick((o.forward() + Vector3(0, 0.15, 0)).normalized() * 6.0, Vector3.ZERO, o, "poke", 0.25)
							o.tackle_cd = 0.75
							break
						elif o.is_human:
							ball.owner_player = o
							ball.record_touch(o, "steal")
							Yard.did("steal")
							Yard.treat("steal")
							if o.global_position.z > 0.2:
								_def_half_steal_time = _clock
							o.tackle_cd = 0.5
							break


func _step_loose_props(d: float) -> void:
	# Players physically kick loose cones & drink hydration bottles!
	for p_info: Dictionary in arena.loose_props:
		var rb: RigidBody3D = p_info.body
		if not is_instance_valid(rb) or not rb.visible:
			continue
		for pl: Player in players:
			var dist := Vector2(pl.global_position.x - rb.global_position.x, pl.global_position.z - rb.global_position.z).length()
			if dist < 0.68:
				var away := rb.global_position - pl.global_position
				away.y = 0.0
				away = away.normalized() if away.length_squared() > 0.001 else pl.forward()
				rb.apply_central_impulse(away * 2.4 + Vector3(0, 1.1, 0))
				if pl.is_human and p_info.kind == "cone":
					Yard.did("topple")
					Yard.did("push")

	for b: Dictionary in arena.bottles:
		if not b.active:
			b.respawn -= d
			if b.respawn <= 0.0 and is_instance_valid(b.body):
				b.active = true
				b.body.visible = true
				b.body.global_position = b.home
				b.body.linear_velocity = Vector3.ZERO
				b.body.angular_velocity = Vector3.ZERO
				b.body.rotation = Vector3.ZERO
		elif is_instance_valid(b.body):
			var dist := Vector2(human.global_position.x - b.body.global_position.x, human.global_position.z - b.body.global_position.z).length()
			if dist < 1.05 and (Yard.health < 0.96 or human.wind < 0.72):
				b.active = false
				b.respawn = 22.0
				if Yard.health < 0.55:
					Yard.did("heal in danger")
				Yard.heal(0.32, "sideline water")
				human.wind = minf(1.0, human.wind + 0.50)
				human.tired = false
				Yard.treat("hydration")
				Yard.did("ration")
				b.body.apply_central_impulse(human.forward() * 3.8 + Vector3(0, 2.2, 0))
				hud.pop("+WATER", human.global_position + Vector3(0, 2.0, 0), Color(0.45, 0.92, 1.0))
				if _seen:
					Marks.burst(self, b.body.global_position, "splash", 0.9, Color(0.5, 0.9, 1.0))


func do_pass(by: Player, target: Node3D) -> void:
	var dir := by.get_wish_world()
	var spd := 12.8
	if target != null and is_instance_valid(target):
		var lead := target.global_position + Vector3(target.velocity.x, 0, target.velocity.z) * 0.28
		var to := lead - ball.global_position
		to.y = 0.0
		var dist := to.length()
		dir = to.normalized() if dist > 0.1 else by.forward()
		spd = clampf(9.2 + dist * 0.42, 10.0, 16.5)
	else:
		dir = dir.normalized() if dir.length_squared() > 0.05 else by.forward()
	by.face = atan2(-dir.x, -dir.z)
	by.rotation.y = by.face
	var vel := dir * spd + Vector3(0, 1.15, 0)
	ball.kick(vel, Vector3(0, 2.5, 0), by, "pass", 0.24)
	by.play_kick_anim("pass")
	if by.is_human:
		Yard.did("roll a ball")
		if target != null and target.velocity.length() > 2.5:
			Yard.did("moving target")


func do_lob(by: Player, target: Node3D) -> void:
	var dir := by.get_wish_world()
	var dist := 10.0
	if target != null and is_instance_valid(target):
		var lead := target.global_position + Vector3(target.velocity.x, 0, target.velocity.z) * 0.45
		var to := lead - ball.global_position
		to.y = 0.0
		dist = to.length()
		dir = to.normalized() if dist > 0.1 else by.forward()
	else:
		dir = dir.normalized() if dir.length_squared() > 0.05 else by.forward()
		dist = 11.5
	by.face = atan2(-dir.x, -dir.z)
	by.rotation.y = by.face
	var horiz := clampf(6.8 + dist * 0.34, 7.2, 13.5)
	var up := clampf(7.6 + dist * 0.16, 7.6, 10.6)
	ball.kick(dir * horiz + Vector3(0, up, 0), Vector3(-dir.z * 5.0, 0.0, dir.x * 5.0), by, "lob", 0.28)
	by.play_kick_anim("lob")
	if by.is_human:
		Yard.did("throw")


func do_shot(by: Player, power: float, aim_dir: Vector3) -> void:
	var dir := Vector3(aim_dir.x, 0.0, aim_dir.z)
	dir = dir.normalized() if dir.length_squared() > 0.01 else by.forward()
	by.face = atan2(-dir.x, -dir.z)
	by.rotation.y = by.face
	var sweet := power >= 0.52 and power <= 0.88
	var spd := lerpf(12.5, 22.8, power) * (1.08 if sweet else 1.0)
	var lift := lerpf(2.2, 5.4, power) * (1.28 if power > 0.90 else 1.0)
	var curve_spin := Vector3(0.0, (-9.0 if dir.x > 0 else 9.0) * power, 0.0)
	var kind := "power" if power >= 0.52 else "shot"
	ball.kick(dir * spd + Vector3(0, lift, 0), curve_spin, by, kind, 0.28)
	by.play_kick_anim(kind)
	if by.is_human:
		Yard.did("shoot")
		if kind == "power":
			Yard.did("heavy strike")
		if _seen and sweet:
			cam.shake(0.18)


func do_header(by: Player, powered: bool) -> void:
	by.header_cd = 0.45
	var dir := by.get_wish_world()
	if dir.length_squared() < 0.05:
		var gz := -court_half.y if by.side == "me" else court_half.y
		dir = (Vector3(0.0, 0.0, gz) - by.global_position).normalized()
	else:
		dir = dir.normalized()
	by.face = atan2(-dir.x, -dir.z)
	by.rotation.y = by.face
	var spd := 18.2 if powered else 14.5
	var up := 1.4 if ball.global_position.y > 1.7 else 3.2
	ball.kick(dir * spd + Vector3(0, up, 0), Vector3.ZERO, by, "header", 0.30)
	by.play_kick_anim("header")
	if by.is_human:
		Yard.did("moving target")
		Yard.did("bounce")
		Yard.treat("header")
		hud.pop("HEADER!", by.global_position + Vector3(0, 2.2, 0), my_accent)
	if _seen:
		Marks.burst(self, ball.global_position, "stars", 0.9, my_accent)


func _pick_aimed_teammate(by: Player) -> Node3D:
	var wish := by.get_wish_world()
	var aim := wish.normalized() if wish.length_squared() > 0.08 else by.forward()
	var best: Node3D = null
	var best_score := -1e9
	for m: Player in [teammate, my_keeper]:
		if not is_instance_valid(m):
			continue
		var to: Vector3 = m.global_position - by.global_position
		to.y = 0.0
		var dist: float = to.length()
		if dist < 0.5:
			continue
		var align := aim.dot(to / dist)
		var sc := align * 3.0 + (0.65 if m.role != "keeper" else 0.0) - dist * 0.04
		if sc > best_score:
			best_score = sc
			best = m
	return best


func _any_rival_tackling_near(p: Player) -> bool:
	for o: Player in [opp_a, opp_b]:
		if (o.mode == "tackle" or o.telegraph_kind == "tackle") and o.global_position.distance_to(p.global_position) < 4.5:
			return true
	return false


func _check_goals() -> void:
	var bp := ball.global_position
	if absf(bp.x) >= goal_half_w or bp.y >= goal_h + 0.15:
		return

	if bp.z < -court_half.y - ball.radius * 0.55:
		_on_goal(true)
	elif bp.z > court_half.y + ball.radius * 0.55:
		_on_goal(false)


func _on_goal(we_scored: bool) -> void:
	arena.trigger_net_ripple(we_scored, ball.global_position, clampf(ball.linear_velocity.length() / 12.0, 0.8, 1.9))
	if _seen:
		cam.shake(0.35)
		Marks.burst(self, ball.global_position, "stars" if we_scored else "sparks", 1.5, my_accent if we_scored else current_squad.color)
		Marks.wave(self, Vector3(ball.global_position.x, 0.06, ball.global_position.z), 4.5, 0.55, my_color if we_scored else current_squad.color, 0.5)

	if we_scored:
		my_score += 1
		kickoff_side = "opp"
		var style_tag := _goal_style_tag()
		var pool: float = ROUND_POOLS[round_idx - 1]
		var per_goal := pool * 0.14
		if _goals_gained < 5:
			_goals_gained += 1
			match_gain_given += per_goal
			Yard.gain(per_goal, "Match %d goal %d (%s)" % [round_idx, my_score, style_tag])
		else:
			Yard.treat("bonus goal")
		if _clock - _def_half_steal_time < 16.0:
			Yard.did("come back with it")
		if ball.wall_bounces_since_touch > 0:
			Yard.did("bounce")
			Yard.did("outplay")
		if ball.last_kick_kind in ["header", "lob"] or _clock - _last_pass_to_human < 3.5 or _clock - _last_pass_from_human < 3.5:
			Yard.did("outplay")
		if opp_keeper.global_position.z > -court_half.y + 3.2:
			Yard.did("lure")
		Yard.heal(0.18, "goal morale")
		human.celebrate()
		teammate.celebrate()
		arena.cheer_spectators()
		board.show_banner("GOAL!  %d - %d" % [my_score, opp_score], style_tag, my_accent, 1.5)

		if golden_goal:
			_win_round("GOLDEN GOAL VICTORY!")
			return
	else:
		opp_score += 1
		kickoff_side = "me"
		_hurt_human(0.34, "conceded goal to " + current_squad.name)
		opp_a.celebrate()
		opp_b.celebrate()
		board.show_banner("%s SCORE!" % current_squad.name.to_upper(), "%d - %d" % [my_score, opp_score], current_squad.color.lightened(0.25), 1.5)

		if golden_goal:
			_lose_tournament("GOLDEN GOAL LOSS TO %s" % current_squad.name.to_upper())
			return

	phase = "goal_pause"
	phase_timer = 0.95


func _goal_style_tag() -> String:
	var who: String = ball.last_touch_player.title.to_upper() if is_instance_valid(ball.last_touch_player) else "BLUE YARD"
	if ball.wall_bounces_since_touch > 0:
		return "%s — WALL REBOUND!" % who
	if ball.last_kick_kind == "header":
		return "%s — AERIAL HEADER!" % who
	if ball.last_kick_kind == "lob":
		return "%s — LOB CHIP!" % who
	if ball.last_kick_kind == "power":
		return "%s — POWER ROCKET!" % who
	if _clock - _last_pass_to_human < 3.5 or _clock - _last_pass_from_human < 3.5:
		return "%s — TEAM ASSIST!" % who
	return "%s SCORES!" % who


func _hurt_human(share: float, why: String) -> void:
	Yard.hurt(share, why)
	if Yard.health <= 0.001:
		Yard.died("winded: " + why)
		human.put(Vector3(0.0, 0.05, court_half.y - 4.0), 0.0)
		human.wind = 1.0
		human.tired = false


func _win_round(msg: String) -> void:
	var pool: float = ROUND_POOLS[round_idx - 1]
	var rem := maxf(0.0, pool - match_gain_given)
	if rem > 0.0001:
		match_gain_given = pool
		Yard.gain(rem, "won match %d vs %s" % [round_idx, current_squad.name])

	if round_idx >= 3:
		phase = "done"
		human.celebrate()
		teammate.celebrate()
		my_keeper.celebrate()
		board.show_banner("TOURNAMENT CHAMPIONS!", "YOU LIFTED THE GOAL YARD CUP!", Color(1.0, 0.88, 0.25), 4.0)
		hud.finish(true, "TOURNAMENT CHAMPIONS!", "%s — Beat all 3 rivals!" % arena.venue_name, func(): Yard.over(true, "won the Goal Yard tournament"))
	else:
		phase = "round_pause"
		phase_timer = 1.75
		board.show_banner(msg, "NEXT UP: %s" % bracket[round_idx].name.to_upper(), Color(0.35, 1.0, 0.55), 1.8)


func _lose_tournament(msg: String) -> void:
	phase = "done"
	Yard.died("eliminated in round %d" % round_idx)
	board.show_banner("KNOCKED OUT!", msg, Color(1.0, 0.30, 0.25), 3.0)
	hud.finish(false, "KNOCKED OUT", "%s (%d - %d)" % [msg, my_score, opp_score], func(): Yard.over(false, "eliminated in round %d" % round_idx))


func _sync_radar() -> void:
	if not _seen:
		return
	board.radar_ball = ball.global_position
	var list := []
	for p in players:
		list.append({"pos": p.global_position, "side": p.side, "human": p.is_human, "keeper": p.role == "keeper"})
	board.radar_players = list


func wants() -> Array:
	if hud and hud.waiting():
		return [hud.want()]
	if phase == "done":
		return []

	var opp_goal := Vector3(0.0, 0.0, -court_half.y - 0.4)
	var bpos := ball.global_position
	var hpos := human.global_position
	var want_name := "score_r%d_g%d" % [round_idx, my_score]

	# Smooth continuous progress metric: rewards moving the ball into the rival goal, winning the ball, and shooting/scoring!
	var far_fn := func() -> float:
		var bp := ball.global_position
		var hp := human.global_position
		var ball_to_goal := Vector2(bp.x, bp.z - (-court_half.y - 0.5)).length()
		var me_to_ball := Vector2(hp.x - bp.x, hp.z - bp.z).length()
		var danger := 0.0
		if ball.owner_player != null and ball.owner_player.side == "opp":
			danger = 3.5 + maxf(0.0, bp.z) * 0.35
		return 1.65 * ball_to_goal + 0.72 * me_to_ball + danger

	# Guide steering target smoothly depending on possession
	if ball.owner_player == human:
		var gk_x := opp_keeper.global_position.x if is_instance_valid(opp_keeper) else 0.0
		var open_x := -(goal_half_w - 0.55) if gk_x >= 0.0 else (goal_half_w - 0.55)
		return [{"what": want_name, "verb": "shoot", "at": Vector3(open_x, 0.0, -court_half.y - 0.3), "radius": 0.6, "far": far_fn}]
	elif ball.owner_player != null and ball.owner_player.side == "me":
		# Make an attacking run into open space near the rival box!
		var side_x := -signf(bpos.x) * 3.0 if absf(bpos.x) > 1.0 else 3.0
		var run_to := Vector3(clampf(side_x, -court_half.x + 2.0, court_half.x - 2.0), 0.0, clampf(bpos.z - 4.5, -court_half.y + 3.5, 4.0))
		return [{"what": want_name, "verb": "run", "at": run_to, "radius": 1.0, "far": far_fn}]
	else:
		# Chase the ball (slightly on the attacking-approach side so you dribble toward rival goal!)
		var intercept := ball.predict_position(0.18)
		var approach := intercept + Vector3(0.0, 0.0, 0.35 if hpos.z > intercept.z - 0.5 else 0.0)
		approach.x = clampf(approach.x, -court_half.x + 0.6, court_half.x - 0.6)
		approach.z = clampf(approach.z, -court_half.y + 0.6, court_half.y - 0.6)
		return [{"what": want_name, "verb": "tackle", "at": approach, "radius": 0.6, "far": far_fn}]
