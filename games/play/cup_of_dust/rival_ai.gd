extends RefCounted
## Autonomous driver AI for the 7 Cup of Dust rivals.
## Each rival has a distinct temper (Rammer, Blocker, Drifter, Wildcard, Ace, Scrapper, Opportunist),
## uses the exact same buggy controls as the player, and makes realistic mistakes.

const PROFILES := [
	{"name": "Vex", "temper": "rammer", "model": "truck/low_poly_pickup_truck_107eee50", "tall": 1.65, "color": Color(0.92, 0.18, 0.16), "pace": 0.91, "bump": 0.92, "block": 0.35, "drift": 0.45, "sc": 0.35, "mistake": 0.14, "pit_hp": 0.32, "greed": 0.35},
	{"name": "Sloane", "temper": "blocker", "model": "car/car_95c72bc7", "tall": 1.32, "color": Color(0.22, 0.22, 0.28), "pace": 0.93, "bump": 0.45, "block": 0.95, "drift": 0.55, "sc": 0.45, "mistake": 0.08, "pit_hp": 0.42, "greed": 0.55},
	{"name": "Kip", "temper": "drifter", "model": "race_car/racing_car_5a370b32", "tall": 1.30, "color": Color(0.14, 0.78, 0.95), "pace": 0.95, "bump": 0.20, "block": 0.30, "drift": 0.95, "sc": 0.75, "mistake": 0.10, "pit_hp": 0.40, "greed": 0.50},
	{"name": "Bram", "temper": "wildcard", "model": "car/lowpoly_car_70830ee8", "tall": 1.62, "color": Color(0.96, 0.78, 0.14), "pace": 0.88, "bump": 0.65, "block": 0.25, "drift": 0.60, "sc": 0.65, "mistake": 0.28, "pit_hp": 0.25, "greed": 0.60},
	{"name": "Nira", "temper": "ace", "model": "cars/sportscar", "tall": 1.32, "color": Color(0.24, 0.44, 0.95), "pace": 1.00, "bump": 0.30, "block": 0.50, "drift": 0.85, "sc": 0.70, "mistake": 0.05, "pit_hp": 0.44, "greed": 0.65},
	{"name": "Grit", "temper": "scrapper", "model": "truck/pickup_truck_lowpoly_bd51ffc4", "tall": 1.58, "color": Color(0.88, 0.46, 0.16), "pace": 0.87, "bump": 0.78, "block": 0.55, "drift": 0.40, "sc": 0.40, "mistake": 0.16, "pit_hp": 0.20, "greed": 0.35},
	{"name": "Zara", "temper": "opportunist", "model": "car/car_model_48f96810", "tall": 1.48, "color": Color(0.66, 0.28, 0.92), "pace": 0.92, "bump": 0.35, "block": 0.40, "drift": 0.65, "sc": 0.85, "mistake": 0.15, "pit_hp": 0.38, "greed": 0.95},
]

var profile := {}
var lane_pref := 0.0
var mistake_timer := 0.0
var mistake_steer := 0.0
var mistake_cd := 4.0
var stuck_timer := 0.0
var rev_timer := 0.0
var want_pit := false
var want_shortcut := false
var skill := 0.5
var _tick_mod := 0
var _cached_ctrl := {"steer": 0.0, "gas": 0.0, "brake": 0.0, "handbrake": false, "use_item": false, "look_back": false}


func setup(prof: Dictionary, hard: float, r: RandomNumberGenerator) -> void:
	profile = prof
	lane_pref = r.randf_range(-2.6, 2.6)
	mistake_cd = r.randf_range(3.5, 9.0)
	_tick_mod = r.randi() % 3
	# Easy (hard=0): ~0.60..0.68 top speed; Medium (hard=0.5): ~0.73..0.82; Hard (hard=1.0): ~0.84..0.94!
	skill = clampf(lerpf(0.64, 0.94, hard) * prof.pace, 0.54, 0.96)


func reset_race(r: RandomNumberGenerator) -> void:
	mistake_timer = 0.0
	mistake_steer = 0.0
	mistake_cd = r.randf_range(4.0, 10.0)
	stuck_timer = 0.0
	rev_timer = 0.0
	want_pit = false
	want_shortcut = false


func drive(buggy: Node3D, track: Node3D, all_buggies: Array, d: float, hard: float) -> Dictionary:
	if buggy.respawn_timer > 0.0 or buggy.finished:
		return {"steer": 0.0, "gas": 0.0, "brake": 0.0, "handbrake": false, "use_item": false, "look_back": false}
	_tick_mod = (_tick_mod + 1) % 3
	if _tick_mod != 0:
		var reuse := _cached_ctrl.duplicate()
		reuse.use_item = false
		return reuse
	var d_eff := d * 3.0
	var ctrl := {"steer": 0.0, "gas": 0.0, "brake": 0.0, "handbrake": false, "use_item": false, "look_back": false}

	# Stuck recovery (reverse briefly if pinned on a wall)
	if rev_timer > 0.0:
		rev_timer -= d_eff
		ctrl.brake = 1.0
		ctrl.steer = -signf(float(buggy.p_lat)) if absf(float(buggy.p_lat)) > 0.5 else 1.0
		_cached_ctrl = ctrl
		return ctrl
	if absf(buggy.speed_fwd) < 2.2:
		stuck_timer += d_eff
		if stuck_timer > 1.3:
			stuck_timer = 0.0
			rev_timer = 0.75
	else:
		stuck_timer = maxf(0.0, stuck_timer - d_eff * 2.0)

	var s_now: float = maxf(0.0, buggy.track_s)
	var look_dist := clampf(14.0 + buggy.speed_fwd * 0.48, 13.0, 27.0)
	var ahead: Dictionary = track.sample_at_s(s_now + look_dist)
	var far_ahead: Dictionary = track.sample_at_s(s_now + look_dist + 16.0)
	var target: Vector3 = ahead.pos + ahead.right * lane_pref

	# Decision 1: Pit stop when damaged & approaching pit lane
	var dist_to_pit := fposmod(track.pit_entry_s - s_now, track.total_len)
	if buggy.health < profile.pit_hp and dist_to_pit < 65.0 and buggy.lap >= 1:
		want_pit = true
	if buggy.health > 0.92 or (s_now > track.pit_exit_s + 10.0 and s_now < track.total_len * 0.5):
		want_pit = false
	if want_pit:
		var in_pit: bool = buggy.p_in_pit
		if not in_pit and dist_to_pit < 65.0:
			target = track.pit_entry_pos.lerp(track.pit_bay_pos, 0.35)
		elif in_pit:
			target = track.pit_bay_pos if buggy.health < 0.95 else track.pit_exit_pos

	# Decision 2: Take the shortcut across the hairpin (more likely once smashed open or for bold tempers!)
	var dist_to_sc := fposmod(track.sc_start_s - s_now, track.total_len)
	if dist_to_sc < 34.0 and not want_pit:
		var sc_chance: float = profile.sc + (0.25 if track.sc_broken else 0.0)
		want_shortcut = sc_chance > (0.55 - 0.15 * hard)
	if buggy.p_in_sc or (want_shortcut and dist_to_sc < 34.0):
		var sc_pts: PackedVector3Array = track.sc_pts
		var best_j := 0
		var best_d := 1e9
		for j in sc_pts.size():
			var dd := buggy.position.distance_squared_to(sc_pts[j])
			if dd < best_d:
				best_d = dd
				best_j = j
		if best_j < sc_pts.size() - 3:
			target = sc_pts[mini(best_j + 3, sc_pts.size() - 1)]
	elif s_now > track.sc_end_s + 8.0 or s_now < track.sc_start_s - 45.0:
		want_shortcut = false

	# Decision 3: Opening drawbridge -> take side bypass once inside open bypass mouth (< 36 m) or already in bypass!
	var dist_to_br := fposmod(track.bridge_center_s - s_now, track.total_len)
	if buggy.p_in_bypass or (dist_to_br < 36.0 and dist_to_br > 4.0 and (not track.bridge_passable() or track.bridge_state == "opening")):
		# Wildcard Bram sometimes tries to jump the opening bridge anyway!
		if buggy.p_in_bypass or not (profile.temper == "wildcard" and track.bridge_angle < 0.55):
			var bp: PackedVector3Array = track.bypass_pts
			var bj := 0
			var bd := 1e9
			for j in bp.size():
				var dd := buggy.position.distance_squared_to(bp[j])
				if dd < bd:
					bd = dd
					bj = j
			if bj < bp.size() - 3:
				target = bp[mini(bj + 3, bp.size() - 1)]

	# Decision 4: Avoid mud center by hugging dry outer berm
	if ahead.surface == "mud" and not want_pit and not want_shortcut:
		target = ahead.pos + ahead.right * (ahead.half_w * 0.72 * signf(lane_pref if absf(lane_pref) > 0.2 else 1.0))

	# Decision 5: Opportunist swerves toward nearby active pickups
	if buggy.held_pickup == "" and not want_pit and profile.greed > 0.45:
		var best_p := Vector3.ZERO
		var best_pd: float = 22.0 * float(profile.greed)
		var fwd_now: Vector3 = -buggy.global_basis.z
		for p in track.pickups:
			if not p.active:
				continue
			var to_p: Vector3 = p.pos - buggy.global_position
			var dist := to_p.length()
			if dist < best_pd and dist > 3.0 and to_p.normalized().dot(fwd_now) > 0.72:
				best_pd = dist
				best_p = p.pos
		if best_p != Vector3.ZERO:
			target = target.lerp(best_p, 0.72)

	# Decision 6: Rival-specific combat behavior — BUMPING & BLOCKING!
	var fwd_v := -buggy.global_basis.z
	var rt_v := buggy.global_basis.x
	for other in all_buggies:
		if other == buggy or other.respawn_timer > 0.0:
			continue
		var rel: Vector3 = other.global_position - buggy.global_position
		var dist := rel.length()
		if dist > 14.0 or dist < 0.5:
			continue
		var along := rel.dot(fwd_v)
		var side := rel.dot(rt_v)
		# Rammer / Scrapper nudges side-by-side rivals!
		if profile.bump > 0.65 and absf(along) < 4.5 and absf(side) < 4.2:
			target += rt_v * signf(side) * (2.6 * profile.bump)
			break
		# Blocker weaves in front of faster chasing rivals!
		if profile.block > 0.65 and along < -1.5 and along > -11.0 and other.speed_fwd > buggy.speed_fwd + 1.0:
			target += rt_v * clampf(side, -3.2, 3.2) * profile.block
			break

	# Decision 7: Occasional human-like driving mistakes (oversteer / wide drift)
	mistake_cd -= d_eff
	if mistake_cd <= 0.0:
		mistake_cd = Yard.r.randf_range(5.5, 13.0) / maxf(profile.mistake * 4.0, 0.25)
		if Yard.r.randf() < profile.mistake * lerpf(1.35, 0.65, hard):
			mistake_timer = Yard.r.randf_range(0.35, 0.85)
			mistake_steer = -0.65 if Yard.r.randf() < 0.5 else 0.65

	# Compute steering toward target
	var to_t := target - buggy.global_position
	var desired_ang := atan2(-to_t.x, -to_t.z)
	var err := wrapf(desired_ang - buggy.rotation.y, -PI, PI)
	# err > 0 means target is to our LEFT -> steer negative!
	var steer := clampf(-err * 2.1, -1.0, 1.0)
	if mistake_timer > 0.0:
		mistake_timer -= d_eff
		steer = clampf(steer + mistake_steer, -1.0, 1.0)

	# Speed control & handbrake drifting on bends!
	var bend := maxf(absf(ahead.curv), absf(far_ahead.curv))
	var gas := 1.0
	var cap := skill
	# Gentle rubber-banding ceiling so packs stay competitive & exciting without cheating!
	var player_b: Node3D = all_buggies[0]
	if is_instance_valid(player_b) and not player_b.finished:
		var lead_gap: float = buggy.total_progress - player_b.total_progress
		if lead_gap > 50.0:
			cap *= lerpf(0.86, 0.95, hard)
		elif lead_gap < -65.0:
			cap = minf(1.06, cap * 1.06)
	buggy.pace_cap = cap

	var brake := 0.0
	var hb := false
	if absf(err) > 0.55 and buggy.speed_fwd > 18.0:
		brake = 0.45
		gas *= 0.45
	elif bend > 0.075 and buggy.speed_fwd > 17.0 and absf(steer) > 0.32 and profile.drift > 0.45:
		hb = true
		gas *= 0.92
	elif bend > 0.11 and buggy.speed_fwd > 21.0:
		gas *= 0.72

	# Smart pickup usage
	var use_item := false
	if buggy.held_pickup != "":
		match buggy.held_pickup:
			"repair":
				if buggy.health < 0.68:
					use_item = true
			"rocket":
				if bend < 0.06 and absf(err) < 0.25 and buggy.speed_fwd > 12.0:
					use_item = true
			"shield":
				for other in all_buggies:
					if other != buggy and buggy.global_position.distance_to(other.global_position) < 9.0:
						use_item = true
						break
			"oil":
				for other in all_buggies:
					if other != buggy:
						var rel: Vector3 = other.global_position - buggy.global_position
						if rel.length() < 15.0 and rel.dot(fwd_v) < -2.0:
							use_item = true
							break

	ctrl.steer = steer
	ctrl.gas = clampf(gas, 0.0, 1.0)
	ctrl.brake = brake
	ctrl.handbrake = hb
	ctrl.use_item = use_item
	_cached_ctrl = ctrl
	return ctrl
