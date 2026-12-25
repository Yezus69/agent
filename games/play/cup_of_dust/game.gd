extends "res://yard/game.gd"
## CUP OF DUST — 3-race buggy championship across procedural desert, forest and town tracks.

const Look := preload("res://kit/look.gd")
const TrackGen := preload("res://play/cup_of_dust/track_gen.gd")
const Buggy := preload("res://play/cup_of_dust/buggy.gd")
const RivalAI := preload("res://play/cup_of_dust/rival_ai.gd")
const RaceCam := preload("res://play/cup_of_dust/race_cam.gd")
const RaceHud := preload("res://play/cup_of_dust/race_hud.gd")

const POINTS_TABLE := [10, 8, 6, 5, 4, 3, 2, 1]
const BIOMES := ["desert", "forest", "town"]
const ARENA_ORIGINS := [Vector3(0, 0, 0), Vector3(680, 0, 0), Vector3(1360, 0, 0)]

var tracks := []
var active_track: Node3D
var buggies := []
var rival_brains := []
var player: Node3D
var cam: Camera3D
var hud: CanvasLayer

var race_idx := 0
var total_laps := 3
var phase := "countdown"  # countdown, racing, tally, cup_end
var countdown_t := 1.0
var race_clock := 0.0
var tally_t := 0.0
var finish_grace_t := 0.0
var last_player_lap := 0
var last_player_place := 8
var overtake_cd := 0.0
var _cup_won := false
var _use_was := false
var _rank_tick := 0
var _rival_half := 0
var _ranked_cache := []
var _build_r := RandomNumberGenerator.new()


func about() -> Dictionary:
	return {
		"title": "Cup of Dust",
		"manual": "Win the 3-race Cup of Dust across desert, forest, and town tracks against 7 rivals! Finish 1st or 2nd overall in cup points to win; finishing in the last two places (7th-8th) or falling out of cup contention eliminates you early. Steer with the left stick, hold ZR for gas, ZL to brake/reverse, hold A on bends to slide with the handbrake and release for Drift Turbo, press X to use road pickups (rocket boost, shield, oil slick, repair), and hold Y to look back. Watch out for damage (it slows your buggy—visit the green Pit Lane to repair), mud bogs, crate-blocked shortcuts, and the opening drawbridge.",
		"buttons": {
			"zr": "gas",
			"zl": "brake or reverse",
			"a": "handbrake drift (release for turbo)",
			"x": "use pickup",
			"y": "look back",
		},
		"steer": "tank",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 5,
	}


func build(r: RandomNumberGenerator) -> void:
	# Strictly split deterministic gameplay RNGs per track & AI from visual-only RNG so drawn & headless twins NEVER drift!
	var rng_tracks := []
	for _i in 3:
		var tr := RandomNumberGenerator.new()
		tr.seed = r.randi()
		rng_tracks.append(tr)
	var rng_ai := RandomNumberGenerator.new()
	rng_ai.seed = r.randi()
	_build_r.seed = r.randi()
	var rng_look := RandomNumberGenerator.new()
	rng_look.seed = r.randi()

	Lib.style = "toon"
	total_laps = 3

	# Build all 3 tracks' physics & RigidBody3D loose props upfront; Track 0 builds visuals now, Tracks 1-2 lazily on race start!
	tracks.clear()
	for i in 3:
		var trk := TrackGen.new()
		add_child(trk)
		trk.build_track(rng_tracks[i], i, BIOMES[i], ARENA_ORIGINS[i], Yard.hard)
		trk.set_active_track(i == 0)
		tracks.append(trk)

	# Create Player Buggy + 7 Rivals with distinct models, colors & tempers
	buggies.clear()
	rival_brains.clear()

	hud = RaceHud.new()
	add_child(hud)

	player = Buggy.new()
	player.setup(0, "You", "race_car/drift_car_890ba220", 1.45, Color(0.95, 0.24, 0.18), true, Callable(hud, "notify"))
	add_child(player)
	buggies.append(player)

	for k in RivalAI.PROFILES.size():
		var prof: Dictionary = RivalAI.PROFILES[k]
		var rb := Buggy.new()
		rb.setup(k + 1, prof.name, prof.model, prof.tall, prof.color, false)
		add_child(rb)
		Yard.thing(rb, "rival " + prof.name, {"hurts": true, "size": Vector3(2.2, 1.5, 4.0)})
		buggies.append(rb)
		var ai := RivalAI.new()
		ai.setup(prof, Yard.hard, rng_ai)
		rival_brains.append(ai)

	Yard.me = player
	Yard.tall = 1.6

	cam = RaceCam.new()
	cam.setup(player)
	add_child(cam)

	# Dress atmosphere & art style cleanly using dedicated look RNG!
	var look_styles := ["real", "painted", "cel", "clay", "lowpoly"]
	var chosen_style: String = look_styles[rng_look.randi() % look_styles.size()]
	Look.dress(self, rng_look, {"where": "outdoors", "light": "desert", "style": chosen_style, "size": 60.0, "shafts": 0.0})

	hud.player = player
	hud.buggies = buggies
	hud.total_laps = total_laps

	_start_race(0)
	# Pre-warm Marks burst/wave shaders at step 0 (visual-only, zero gameplay effect) so Vulkan never stalls mid-race!
	if DisplayServer.get_name() != "headless":
		var wp: Vector3 = player.position + Vector3(0, -4.0, 0)
		preload("res://kit/marks.gd").burst(active_track, wp, "dust", 0.2)
		preload("res://kit/marks.gd").burst(active_track, wp, "sparks", 0.2)
		preload("res://kit/marks.gd").wave(active_track, wp, 1.0, 0.2)


func _start_race(idx: int) -> void:
	race_idx = idx
	for i in tracks.size():
		tracks[i].set_active_track(i == idx)
	active_track = tracks[idx]

	# Grid order: Race 1 starts player in middle-back (slot 5) for exciting overtakes; Race 2-3 reverse cup standings!
	var order := buggies.duplicate()
	if idx == 0:
		order.erase(player)
		order.insert(4, player)
	else:
		order.sort_custom(func(a, b): return a.cup_points < b.cup_points)

	for slot in order.size():
		order[slot].place_on_grid(active_track, slot)
		order[slot].place = slot + 1
	for ai in rival_brains:
		ai.reset_race(_build_r)

	phase = "countdown"
	countdown_t = 0.85
	race_clock = 0.0
	finish_grace_t = 0.0
	last_player_lap = 0
	last_player_place = player.place
	cam.snap()

	hud.race_idx = race_idx
	hud.track = active_track
	hud.track_name = active_track.track_name
	hud.biome = active_track.biome
	hud.phase = phase
	hud.countdown_t = countdown_t
	hud.race_clock = 0.0
	hud.end_reason = ""
	match race_idx:
		0: hud.goal_line = "Goal: Finish Top 6 to advance (Top 2 wins Cup)"
		1: hud.goal_line = "Goal: Finish Top 4 & stay in Top 2 Cup reach"
		_: hud.goal_line = "Final Race: Finish Top 2 overall in Cup!"

	_apply_biome_lighting(active_track.biome)
	Yard.did("race")


func _apply_biome_lighting(biome_name: String) -> void:
	if Look.blind or not is_instance_valid(Look.here):
		return
	var lh: Node3D = Look.here
	if not is_instance_valid(lh.sun) or lh.env == null or lh.sky == null:
		return
	var presets := {
		"desert": {
			"top": "#3474bd", "side": "#f0d49f", "ground": "#b38756",
			"sun_col": "#fff0c8", "sun_e": 2.4, "sun_h": 44.0, "fog": "#e4c99a", "fog_d": 0.0055,
		},
		"forest": {
			"top": "#2a69be", "side": "#bfd9e8", "ground": "#4e6646",
			"sun_col": "#ffe4b2", "sun_e": 2.2, "sun_h": 34.0, "fog": "#b8d0dc", "fog_d": 0.0062,
		},
		"town": {
			"top": "#2d4482", "side": "#f29d63", "ground": "#4c424a",
			"sun_col": "#ffc388", "sun_e": 2.1, "sun_h": 20.0, "fog": "#d9a684", "fog_d": 0.0065,
		},
	}
	var p: Dictionary = presets[biome_name]
	lh.sky.set_shader_parameter("top", Color(p.top))
	lh.sky.set_shader_parameter("side", Color(p.side))
	lh.sky.set_shader_parameter("ground", Color(p.ground))
	lh.sky.set_shader_parameter("sun_color", Color(p.sun_col))
	lh.sun.light_color = Color(p.sun_col)
	lh.sun.light_energy = p.sun_e
	var elev := deg_to_rad(p.sun_h)
	var yaw := deg_to_rad(35.0 + race_idx * 55.0)
	var way := Vector3(sin(yaw) * cos(elev), sin(elev), -cos(yaw) * cos(elev)).normalized()
	lh.sky.set_shader_parameter("sun_way", way)
	lh.sun.basis = Basis.looking_at(-way, Vector3.UP)
	lh.env.fog_light_color = Color(p.fog)
	lh.env.fog_density = p.fog_d


func _physics_process(d: float) -> void:
	if Yard.ended != 0 or not is_instance_valid(active_track):
		return

	if phase == "tally":
		tally_t += d
		var press_go := (Input.is_action_just_pressed("a") or Input.is_action_just_pressed("start")) and tally_t > 0.35
		if press_go or tally_t >= 2.6:
			_start_race(race_idx + 1)
		return

	if phase == "cup_end":
		tally_t += d
		var press_go := (Input.is_action_just_pressed("a") or Input.is_action_just_pressed("start")) and tally_t > 0.45
		if press_go or tally_t >= 2.4:
			Yard.over(_cup_won, hud.end_reason)
		return

	active_track.step_track(d)

	if phase == "countdown":
		countdown_t -= d
		hud.countdown_t = countdown_t
		if countdown_t <= 0.0:
			phase = "racing"
			hud.phase = phase
			hud.notify("GO!", Color(0.25, 1.0, 0.42))
		for b in buggies:
			b.step_buggy(d, {}, buggies, false, 0.0, total_laps)
		return

	# Racing phase!
	race_clock += d
	hud.race_clock = race_clock

	# Read player inputs (left stick steer, ZR full gas / ZL full brake, plus gentle stick-Y fallback so tank-mode teacher keeps corner momentum while still preferring full-power ZR!)
	var stick := Input.get_vector("left", "right", "forward", "back")
	var gas := maxf(Input.get_action_strength("zr"), Input.get_action_strength("forward") * 0.82)
	var brake := maxf(Input.get_action_strength("zl"), Input.get_action_strength("back") * 0.82)
	var use_now := Input.is_action_pressed("x")
	var use_just := use_now and not _use_was
	_use_was = use_now
	var p_ctrl := {
		"steer": stick.x,
		"gas": gas,
		"brake": brake,
		"handbrake": Input.is_action_pressed("a"),
		"use_item": use_just,
		"look_back": Input.is_action_pressed("y"),
	}
	player.step_buggy(d, p_ctrl, buggies, true, race_clock, total_laps)

	# Step rivals at 30 Hz (staggered 3-4 per tick with d*2.0 -> 2x faster CPU & transform propagation, still 3x render rate!)
	_rival_half = 1 - _rival_half
	for k in rival_brains.size():
		if (k & 1) != _rival_half:
			continue
		var rb: Node3D = buggies[k + 1]
		var r_ctrl: Dictionary = rival_brains[k].drive(rb, active_track, buggies, d * 2.0, Yard.hard)
		rb.step_buggy(d * 2.0, r_ctrl, buggies, true, race_clock, total_laps)

	# Sort live race standings at 10 Hz (and immediately on race end)
	_rank_tick = (_rank_tick + 1) % 6
	var finished_count := 0
	for b in buggies:
		if b.finished:
			finished_count += 1
	if finished_count >= 6:
		finish_grace_t += d
	var concluding: bool = bool(player.finished) or finish_grace_t > 24.0 or race_clock > 165.0
	if _rank_tick == 0 or concluding or _ranked_cache.is_empty():
		_ranked_cache = buggies.duplicate()
		_ranked_cache.sort_custom(func(a, b):
			if a.finished and b.finished:
				return a.finish_time < b.finish_time
			if a.finished != b.finished:
				return a.finished
			return a.total_progress > b.total_progress
		)
		for i in _ranked_cache.size():
			_ranked_cache[i].place = i + 1

	# Overtake & lap progress rewards!
	overtake_cd = maxf(0.0, overtake_cd - d)
	if player.place < last_player_place and race_clock > 3.5 and overtake_cd <= 0.0:
		overtake_cd = 2.5
		Yard.treat("overtake")
		Yard.did("outplay")
	last_player_place = player.place

	if player.lap > last_player_lap and player.lap < total_laps:
		var lap_gain := 0.08 if total_laps == 3 else 0.16
		Yard.gain(lap_gain, "%s lap %d" % [active_track.biome, player.lap])
		last_player_lap = player.lap
		if player.lap == total_laps - 1:
			hud.notify("FINAL LAP!", Color(1.0, 0.84, 0.22))

	if concluding:
		_conclude_race(_ranked_cache)


func _conclude_race(ranked: Array) -> void:
	# Award points from race finish order (unfinished racers ordered by total_progress)
	for i in ranked.size():
		var b: Node3D = ranked[i]
		b.place = i + 1
		b.race_points = POINTS_TABLE[i]
		b.cup_points += b.race_points

	# Build sorted Cup Standings
	var cup_sorted := buggies.duplicate()
	cup_sorted.sort_custom(func(a, b):
		if a.cup_points != b.cup_points:
			return a.cup_points > b.cup_points
		return a.place < b.place
	)
	var rows := []
	var player_cup_rank := 8
	for i in cup_sorted.size():
		var b: Node3D = cup_sorted[i]
		if b.is_player:
			player_cup_rank = i + 1
		rows.append({
			"name": b.racer_name,
			"is_player": b.is_player,
			"race_place": b.place,
			"race_pts": b.race_points,
			"cup_pts": b.cup_points,
		})
	hud.standings = rows
	tally_t = 0.0

	# Check early elimination & final cup victory!
	var p_place: int = player.place
	var second_pts: int = cup_sorted[1].cup_points
	if race_idx == 0:
		if p_place >= 7 or not player.finished:
			_end_cup(false, "Eliminated in Race 1 (%s place — needed Top 6)" % _ord(p_place))
			return
		Yard.gain(0.17, "qualified in desert")
		phase = "tally"
		hud.phase = phase
		hud.end_reason = "Finished %s (+%d pts) · Cup Rank #%d — Next: Forest!" % [_ord(p_place), player.race_points, player_cup_rank]
	elif race_idx == 1:
		var out_of_reach: bool = (player.cup_points + 9) < second_pts
		if p_place >= 7 or not player.finished or out_of_reach:
			_end_cup(false, "Eliminated after Race 2 (Cup #%d, %d pts)" % [player_cup_rank, player.cup_points])
			return
		Yard.gain(0.17, "qualified in forest")
		phase = "tally"
		hud.phase = phase
		hud.end_reason = "Finished %s (+%d pts) · Cup Rank #%d — Final: Town!" % [_ord(p_place), player.race_points, player_cup_rank]
	else:
		var won: bool = bool(player.finished) and player_cup_rank <= 2
		if won:
			Yard.gain(0.18, "won the cup of dust")
			_end_cup(true, "Finished #%d overall with %d points!" % [player_cup_rank, player.cup_points])
		elif not player.finished:
			_end_cup(false, "Did not finish Final Race (Cup #%d, %d pts)" % [player_cup_rank, player.cup_points])
		else:
			_end_cup(false, "Finished #%d overall (%d pts — needed Top 2)" % [player_cup_rank, player.cup_points])


func _end_cup(won: bool, reason: String) -> void:
	_cup_won = won
	phase = "cup_end"
	hud.phase = phase
	hud.cup_won = won
	hud.end_reason = reason
	tally_t = 0.0


func _ord(n: int) -> String:
	match n:
		1: return "1st"
		2: return "2nd"
		3: return "3rd"
		_: return "%dth" % n


func wants() -> Array:
	if not is_instance_valid(player) or not is_instance_valid(active_track):
		return []
	if phase == "tally" or phase == "cup_end":
		return [{
			"what": "continue cup",
			"verb": "confirm",
			"at": player,
			"press": "a",
			"far": func(): return maxf(0.0, 2.5 - tally_t),
		}]

	var s_now: float = fposmod(float(player.track_s), float(active_track.total_len))
	var target_pos: Vector3 = active_track.sample_at_s(s_now + 18.0).pos

	# Route smoothly into pit lane when badly damaged & approaching pit entry (never reverse past bay!)
	var dist_pit := fposmod(active_track.pit_entry_s - s_now, active_track.total_len)
	var approaching_bay: bool = player.p_in_pit and (active_track.pit_bay_pos - player.position).dot(player.p_fwd) > -4.0
	if player.health < 0.42 and (dist_pit < 75.0 or approaching_bay):
		var pt: Vector3 = active_track.pit_bay_pos if approaching_bay else active_track.pit_entry_pos.lerp(active_track.pit_bay_pos, 0.4)
		return [{
			"what": "pit repair",
			"verb": "repair",
			"at": pt,
			"radius": 4.0,
			"far": func(): return player.position.distance_to(active_track.pit_bay_pos) + (1.0 - player.health) * 35.0,
		}]

	# Route smoothly onto bridge bypass ONLY once inside the open bypass mouth (dist_br < 36 m) so we NEVER aim through a solid wall!
	var dist_br := fposmod(active_track.bridge_center_s - s_now, active_track.total_len)
	if player.p_in_bypass or (dist_br < 36.0 and dist_br > 4.0 and (not active_track.bridge_passable() or active_track.bridge_state == "opening")):
		var bp: PackedVector3Array = active_track.bypass_pts
		var bj := 0
		var bd := 1e9
		for j in bp.size():
			var dd := player.position.distance_squared_to(bp[j])
			if dd < bd:
				bd = dd
				bj = j
		if bj < bp.size() - 3:
			target_pos = bp[mini(bj + 3, bp.size() - 1)]
	# Guide cleanly through shortcut when already entered or aligned close to entrance, handing off before exit!
	elif player.p_in_sc or (fposmod(active_track.sc_start_s - s_now, active_track.total_len) < 26.0 and active_track.sc_broken):
		var sp: PackedVector3Array = active_track.sc_pts
		var sj := 0
		var sd := 1e9
		for j in sp.size():
			var dd := player.position.distance_squared_to(sp[j])
			if dd < sd:
				sd = dd
				sj = j
		if sj < sp.size() - 3:
			target_pos = sp[mini(sj + 3, sp.size() - 1)]

	var rem_laps: float = float(total_laps) * float(active_track.total_len)
	return [{
		"what": "race %d: %s" % [race_idx + 1, active_track.biome],
		"verb": "race",
		"at": target_pos,
		"radius": 2.5,
		"far": func(): return maxf(0.0, rem_laps - player.total_progress),
	}]
