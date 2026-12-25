extends CharacterBody3D
## Tactical AI Crew Member (ally or rival crew) with personality, mistakes, weapon loadout,
## downed/revive distress state, cover building, storm evacuation, and sound awareness.
## Engineered to stay ultra-light (< 0.015 ms/member/tick headless) so 4 crews of 3-5 run smoothly!

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")

const ROLES := {
	"scout":   {"speed": 6.1, "brave": 0.35, "aggro": 1.0, "revive": 0.8, "build": 0.25, "pref": ["crossbow", "harpoon"], "err": 0.055},
	"boarder": {"speed": 5.7, "brave": 0.14, "aggro": 1.45, "revive": 0.5, "build": 0.15, "pref": ["blunderbuss", "cutlass"], "err": 0.085},
	"gunner":  {"speed": 5.2, "brave": 0.42, "aggro": 0.9, "revive": 0.9, "build": 0.75, "pref": ["harpoon", "flare_gun", "smoke_pot"], "err": 0.065},
	"bosun":   {"speed": 5.4, "brave": 0.38, "aggro": 0.85, "revive": 1.6, "build": 0.55, "pref": ["net", "crossbow", "blunderbuss"], "err": 0.07},
}

var seen := DisplayServer.get_name() != "headless"
var game: Node3D
var crew_id := 0
var side := "me"          # "me" for player's crew, "crew_1", "crew_2", "crew_3"
var crew_color := Color(0.2, 0.75, 0.82)
var member_name := "Mate"
var role_name := "scout"
var role: Dictionary = ROLES.scout
var model_id := "people/ranger_man"
var ai_id := 0

var is_captain := false
var phase2 := false
var hp := 1.0
var max_hp := 1.0
var downed := false
var bleed_left := 18.0
var revive_prog := 0.0
var eliminated := false
var net_left := 0.0
var fire_cool := 0.0
var build_cool := 12.0
var move_goal := Vector3.ZERO
var target: Node3D = null
var weapon_id := "crossbow"
var secondary_id := "cutlass"
var state := "roam"       # roam | fight | retreat | revive | order | downed | dead
var heard_pos := Vector3.INF
var heard_t := 0.0
var hesitate_t := 0.0
var strafe_dir := 1.0
var wood := 3
var tall := 1.72

var model: Node3D
var badge_bar: Node3D
var distress_beacon: Node3D
var net_vis: Node3D
var name_label: Label3D
var _anim := ""
var _tick := 0


func setup(g: Node3D, c_id: int, s_name: String, col: Color, m_name: String, r_name: String, m_id: String, idx: int, captain := false) -> void:
	game = g
	crew_id = c_id
	side = s_name
	crew_color = col
	member_name = ("Capt. " + m_name) if captain else m_name
	role_name = r_name
	role = ROLES.get(r_name, ROLES.scout)
	model_id = m_id
	ai_id = idx
	is_captain = captain
	tall = 1.90 if captain else 1.72
	name = member_name.validate_node_name()
	strafe_dir = 1.0 if idx % 2 == 0 else -1.0
	weapon_id = role.pref[idx % role.pref.size()]
	secondary_id = "cutlass"
	if side != "me":
		max_hp = lerpf(1.45, 2.05, Yard.hard) * (2.15 if captain else 1.0)
		hp = max_hp
	else:
		max_hp = lerpf(1.35, 1.10, Yard.hard)
		hp = max_hp


func _ready() -> void:
	collision_layer = 4
	collision_mask = 1
	add_to_group("fighter")
	add_to_group("crew_member")
	if side == "me":
		add_to_group("mild")
		add_to_group("ally")
		add_to_group("use")
	set_meta("side", side)

	var cs := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.34
	cap.height = tall
	cs.shape = cap
	cs.position.y = tall * 0.5
	add_child(cs)

	move_goal = global_position
	Yard.thing(self, "crewmate" if side == "me" else "rival mariner", {
		"good": side == "me",
		"hurts": side != "me",
		"use": side == "me",
		"size": Vector3(0.75, tall, 0.75),
	})

	if not seen:
		return
	model = Lib.make(model_id, tall)
	add_child(model)
	# Sculpted thin maritime shoulder-mantle & brass clasp (Captains wear a gold-trimmed crest!)
	var sash := Make.new()
	sash.color = crew_color
	sash.tube("cloth", Vector3(-0.22, tall * 0.84, 0.02), Vector3(0.22, tall * 0.84, 0.02), 0.065, 8)
	sash.box("cloth", Vector3(0.0, tall * 0.72, 0.14), Vector3(0.36, 0.38, 0.045), 0.015)
	sash.box("cloth", Vector3(0.0, tall * 0.56, 0.16), Vector3(0.26, 0.24, 0.035), 0.01)
	sash.color = Color("e8c058")
	sash.ball("gold", Vector3(0.0, tall * 0.84, -0.14), 0.055, 1.0, 8)
	if is_captain:
		sash.box("gold", Vector3(0.0, tall + 0.05, 0.0), Vector3(0.34, 0.10, 0.34), 0.02)
	add_child(sash.node())

	badge_bar = Marks.bar(self, tall + 0.25)
	name_label = Label3D.new()
	name_label.text = "%s (%s)" % [member_name, role_name.capitalize()]
	name_label.font_size = 34
	name_label.outline_size = 10
	name_label.pixel_size = 0.0052
	name_label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	name_label.modulate = crew_color.lightened(0.35)
	name_label.position = Vector3(0.0, tall + 0.52, 0.0)
	add_child(name_label)


func hint() -> String:
	if side == "me" and downed:
		return "Pull up %s (hold X)" % member_name
	return ""


func use(by: Node = null) -> bool:
	if side == "me" and downed and by == Yard.me:
		revive_step(0.65, by)
		return true
	return false


func revive_step(amount: float, by: Node3D) -> void:
	if not downed or eliminated:
		return
	revive_prog += amount
	if revive_prog >= 1.0:
		downed = false
		revive_prog = 0.0
		hp = max_hp * 0.62
		bleed_left = 18.0
		state = "roam"
		if is_instance_valid(distress_beacon):
			distress_beacon.queue_free()
			distress_beacon = null
		if seen:
			Marks.burst(game, global_position + Vector3(0.0, 1.0, 0.0), "stars", 1.2, Color(0.45, 1.0, 0.65))
		if by == Yard.me:
			Yard.did("helped")
			if game.has_method("on_player_revived_mate"):
				game.on_player_revived_mate(self)


func entangle(secs: float) -> void:
	if eliminated:
		return
	net_left = maxf(net_left, secs)
	if seen and net_vis == null:
		var m := Make.new()
		m.color = Color("d4be86")
		for y in [0.45, 0.95, 1.35]:
			m.tube("cloth", Vector3(-0.42, y, 0.0), Vector3(0.42, y, 0.0), 0.04, 6)
			m.tube("cloth", Vector3(0.0, y, -0.42), Vector3(0.0, y, 0.42), 0.04, 6)
		net_vis = m.node()
		add_child(net_vis)


func take_weapon(wid: String) -> void:
	weapon_id = wid


func hear_sound(pos: Vector3, loudness: float, src_side: String) -> void:
	if eliminated or downed or src_side == side:
		return
	if global_position.distance_to(pos) < loudness:
		heard_pos = pos
		heard_t = 5.5


func take_hit(share: float, from = null, _why := "", push := 4.0) -> bool:
	if eliminated:
		return false
	if from is Node3D and from != self and from.get("side") == side:
		return false
	if downed:
		# Finish off a downed rival cleanly
		bleed_left -= share * 18.0
		if seen and model:
			Marks.flash(model)
		if bleed_left <= 0.0:
			_eliminate(from)
		return true

	# Rival-vs-rival crossfire deals gentler damage so crews weaken each other rather than vanishing off-screen!
	var eff_share := share
	if side != "me" and from is Node3D and str(from.get("side")) != "me" and from != Yard.me:
		eff_share *= 0.42
	hp = maxf(0.0, hp - eff_share)
	if from is Node3D:
		var away: Vector3 = global_position - from.global_position
		away.y = 0.0
		if away.length_squared() > 0.01:
			velocity += away.normalized() * push * 0.7
		if str(from.get("side")) != side and from.get("side") != null:
			target = from
	if seen and model:
		Marks.flash(model)
		Marks.burst(game, global_position + Vector3(0.0, 1.1, 0.0), "sparks", 0.9, crew_color.lightened(0.3))
	# Rival Captain Phase 2! Fires a crimson rally flare, pops smoke, and rallies a boarder reinforcement!
	if is_captain and side != "me" and not phase2 and hp > 0.0 and hp < max_hp * 0.52:
		phase2 = true
		hp = minf(max_hp, hp + max_hp * 0.18)
		game.on_captain_phase2(self)
	if hp <= 0.0:
		_go_down(from)
	return true


func _go_down(by) -> void:
	# If this is the last standing member of a rival crew, eliminate immediately!
	var other_standing := false
	for m in game.crew_members(crew_id):
		if m != self and is_instance_valid(m) and not m.eliminated and not m.downed:
			other_standing = true
			break
	if not other_standing and side != "me":
		_eliminate(by)
		return
	downed = true
	bleed_left = 18.0 if side == "me" else 13.0
	revive_prog = 0.0
	state = "downed"
	target = null
	if by == Yard.me and side != "me":
		Yard.did("down a foe")
	if seen:
		distress_beacon = Node3D.new()
		var m := Make.new()
		m.color = Color(1.0, 0.58, 0.22) if side == "me" else crew_color
		m.ball("glow", Vector3(0.0, 1.45, 0.0), 0.26, 1.0, 8)
		m.tube("glow", Vector3(0.0, 1.65, 0.0), Vector3(0.0, 2.8, 0.0), 0.055, 6)
		distress_beacon.add_child(m.node())
		add_child(distress_beacon)
	if side == "me" and game.ui:
		game.ui.announce("%s is DOWN! Pull them up with X!" % member_name)


func _eliminate(by) -> void:
	if eliminated:
		return
	eliminated = true
	downed = false
	state = "dead"
	remove_from_group("fighter")
	Yard.forget(self)
	if is_instance_valid(distress_beacon):
		distress_beacon.queue_free()
	if is_instance_valid(badge_bar):
		badge_bar.queue_free()
	if by == Yard.me and side != "me":
		Yard.did("down a foe")
		Yard.treat("downed " + member_name)
	# Drop current weapon pickup on elimination!
	if weapon_id != "cutlass" and game.weapons and global_position.y > game.sea.sea_level + 0.1:
		game.weapons.spawn_pickup(weapon_id, global_position + Vector3(0.0, 0.15, 0.0))
	if seen and model:
		Lib.play(model, "die", 0.12, 1.2)
	game.on_member_eliminated(self, by)
	# Hide after brief dramatic collapse
	visible = false
	collision_layer = 0


func _physics_process(d: float) -> void:
	if eliminated:
		return
	_tick += 1
	fire_cool = maxf(0.0, fire_cool - d)
	build_cool = maxf(0.0, build_cool - d)
	heard_t = maxf(0.0, heard_t - d)
	hesitate_t = maxf(0.0, hesitate_t - d)
	if net_left > 0.0:
		net_left -= d
		if net_left <= 0.0 and is_instance_valid(net_vis):
			net_vis.queue_free()
			net_vis = null

	if downed:
		bleed_left -= d
		# Also drown faster if submerged in storm tide!
		if game.sea and global_position.y < game.sea.sea_level - 0.6:
			bleed_left -= d * 2.5
		if seen and model:
			_play_anim("sit")
		if seen and is_instance_valid(badge_bar):
			badge_bar.fill = clampf(bleed_left / 18.0, 0.0, 1.0)
		if bleed_left <= 0.0:
			_eliminate(null)
		return

	# Staggered 5 Hz tactical thinking, 30 Hz analytical movement (cuts headless physics ms in HALF!)
	if (_tick + ai_id * 3) % 12 == 0:
		_think()

	if (_tick + ai_id) % 2 == 0:
		_move_step(d * 2.0)

	if seen:
		if is_instance_valid(badge_bar):
			badge_bar.fill = clampf(hp / max_hp, 0.0, 1.0)
		if name_label and is_instance_valid(Yard.me):
			name_label.visible = global_position.distance_to(Yard.me.global_position) < 28.0


func _think() -> void:
	var crown: Dictionary = game.world.island_by_tier(4)
	var cur_isl: Dictionary = game.world.nearest_island(global_position)
	var my_ground_y: float = game.world.height_at(global_position.x, global_position.z)

	# 1. Storm Tide Survival: evacuate early when the clouds mark our island as doomed!
	var doomed_now: bool = cur_isl.drowned or (cur_isl.tier == game.next_doom_tier and game.tide_timer < 22.0)
	if doomed_now or global_position.y < game.sea.sea_level + 0.5:
		var safe_tier := mini(4, maxi(game.tide_stage + 1, cur_isl.tier + 1))
		var safe_isl: Dictionary = game.world.island_by_tier(safe_tier)
		state = "retreat"
		move_goal = _step_toward_island(cur_isl, safe_isl)
		return

	# 2. Revive downed crewmate!
	var downed_mate := _find_downed_mate()
	if downed_mate != null:
		state = "revive"
		move_goal = downed_mate.global_position
		if global_position.distance_to(downed_mate.global_position) < 2.2:
			downed_mate.revive_step(0.18, self)
		return

	# 3. Ally Crew Orders from Player (GO / COVER / FOLLOW)!
	if side == "me":
		var ord: String = game.crew_order
		if ord == "go" and game.crew_order_pos != Vector3.INF:
			var dist_o := global_position.distance_to(game.crew_order_pos)
			var foe := _nearest_foe(26.0)
			if foe != null and dist_o < 12.0:
				_engage(foe)
				return
			state = "order"
			move_goal = game.crew_order_pos + Vector3(cos(float(ai_id) * 2.1), 0.0, sin(float(ai_id) * 2.1)) * 2.4
			if foe != null and dist_o < 22.0 and fire_cool <= 0.0:
				_try_shoot(foe)
			return
		elif ord == "cover":
			var foe := _nearest_foe(30.0)
			if foe != null:
				_engage(foe)
				return
			state = "order"
			if is_instance_valid(Yard.me):
				var off := Vector3(cos(float(ai_id) * 2.2 + 0.8), 0.0, sin(float(ai_id) * 2.2 + 0.8)) * 4.5
				move_goal = Yard.me.global_position + off
			return

	# 4. Combat against visible enemies (respects smoke clouds & fog!)
	var sight_range := 26.0 if game.lightning_flash <= 0.05 else 46.0
	var foe := _nearest_foe(sight_range)
	if foe != null:
		# Believable human mistake: brief hesitation on thunderclap or low difficulty
		if hesitate_t <= 0.0 and Yard.r.randf() < lerpf(0.08, 0.015, Yard.hard):
			hesitate_t = Yard.r.randf_range(0.3, 0.75)
		_engage(foe)
		return

	# 5. Ally FOLLOW default: stay close to player and move across islands with them
	if side == "me" and is_instance_valid(Yard.me):
		state = "order"
		var offset := Vector3(cos(float(ai_id) * 2.1), 0.0, sin(float(ai_id) * 2.1)) * 3.6
		var dest := Yard.me.global_position + offset
		if global_position.distance_to(dest) > 16.0:
			var player_isl: Dictionary = game.world.nearest_island(Yard.me.global_position)
			if player_isl.id != cur_isl.id:
				move_goal = _step_toward_island(cur_isl, player_isl)
				return
		move_goal = dest
		return

	# 6. Investigate heard sounds (gulls, creaking doors, plank steps, gunshots!)
	if heard_t > 0.0 and heard_pos != Vector3.INF:
		state = "roam"
		move_goal = heard_pos
		return

	# 7. Default rival progression: hold outer islands until storm clouds threaten them, then march across bridges to Crown!
	state = "roam"
	var push_in: bool = game.tide_stage >= 2 or cur_isl.tier <= game.next_doom_tier
	var goal_isl: Dictionary = crown if game.tide_stage >= 2 else (game.world.island_by_tier(mini(4, cur_isl.tier + 1)) if (push_in and game.elapsed > 20.0) else cur_isl)
	if goal_isl.id != cur_isl.id:
		move_goal = _step_toward_island(cur_isl, goal_isl)
	else:
		if global_position.distance_to(move_goal) < 3.0 or Yard.r.randf() < 0.14:
			var a := Yard.r.randf() * TAU
			var rad: float = cur_isl.radius * 0.52
			move_goal = cur_isl.center + Vector3(cos(a) * rad, 0.0, sin(a) * rad)


func _step_toward_island(from_isl: Dictionary, to_isl: Dictionary) -> Vector3:
	# Route cleanly along connecting timber bridge (entry -> midpoint -> exit) so AI never cuts blindly into deep sea!
	for br in game.world.bridges:
		if br.a_id == from_isl.id and br.b_id == to_isl.id:
			var mid: Vector3 = (br.start + br.end) * 0.5
			if global_position.distance_to(br.end) < global_position.distance_to(br.start):
				return br.end
			if global_position.distance_to(br.start) < 5.5:
				return mid if global_position.distance_to(mid) > 4.5 else br.end
			return br.start
		if br.b_id == from_isl.id and br.a_id == to_isl.id:
			var mid: Vector3 = (br.start + br.end) * 0.5
			if global_position.distance_to(br.start) < global_position.distance_to(br.end):
				return br.start
			if global_position.distance_to(br.end) < 5.5:
				return mid if global_position.distance_to(mid) > 4.5 else br.start
			return br.end
	return to_isl.center


func _find_downed_mate() -> Node3D:
	var best: Node3D = null
	var best_d := 22.0
	for m in game.crew_members(crew_id):
		if m != self and is_instance_valid(m) and m.downed and not m.eliminated:
			var d: float = global_position.distance_to(m.global_position)
			if d < best_d:
				best_d = d
				best = m
	return best


func _nearest_foe(max_dist: float) -> Node3D:
	var best: Node3D = null
	var best_d := max_dist
	for f in game.all_fighters():
		if not is_instance_valid(f) or f == self:
			continue
		if f.get("side") == side or f.get("eliminated") == true or f.get("downed") == true:
			continue
		var d: float = global_position.distance_to(f.global_position)
		if d < best_d:
			if game.weapons.sight_blocked_by_smoke(global_position + Vector3(0.0, 1.3, 0.0), f.global_position + Vector3(0.0, 1.1, 0.0)):
				continue
			best_d = d
			best = f
	return best


func _engage(foe: Node3D) -> void:
	target = foe
	state = "fight"
	var to := foe.global_position - global_position
	var dist := Vector2(to.x, to.z).length()
	var dir := Vector3(to.x, 0.0, to.z).normalized()
	var side_v := Vector3(-dir.z, 0.0, dir.x) * strafe_dir

	# Tactical cover building when hurt!
	if hp < max_hp * 0.55 and wood >= 2 and build_cool <= 0.0 and dist > 6.0 and Yard.r.randf() < role.build * 0.35:
		wood -= 2
		build_cool = 18.0
		var bp_pos := global_position + dir * 1.9
		bp_pos.y = game.world.height_at(bp_pos.x, bp_pos.z)
		game.sea.place_build("wall", bp_pos, atan2(-dir.x, -dir.z), side)

	# Low health cautious retreat
	if hp < max_hp * role.brave and dist < 14.0:
		move_goal = global_position - dir * 7.0 + side_v * 3.0
	elif weapon_id == "cutlass" or role_name == "boarder":
		move_goal = foe.global_position - dir * 1.5
	elif dist > 15.0:
		move_goal = foe.global_position - dir * 9.0 + side_v * 3.0
	elif dist < 6.0:
		move_goal = global_position - dir * 3.5 + side_v * 4.0
	else:
		move_goal = global_position + side_v * 4.5
		if Yard.r.randf() < 0.25:
			strafe_dir = -strafe_dir

	if hesitate_t <= 0.0 and fire_cool <= 0.0:
		_try_shoot(foe)


func _try_shoot(foe: Node3D) -> void:
	var to := foe.global_position - global_position
	var dist := to.length()
	if weapon_id == "cutlass" or dist < 2.4:
		if dist < 2.5:
			fire_cool = lerpf(1.15, 0.65, Yard.hard)
			var dmg := lerpf(0.11, 0.22, Yard.hard) if foe == Yard.me else 0.24
			if foe.has_method("take_hit"):
				foe.take_hit(dmg, self, "slashed by %s's cutlass" % member_name, 4.5)
			if seen and model:
				Lib.play(model, "attack1", 0.08, 1.3)
		return
	var def: Dictionary = game.weapons.DEFS.get(weapon_id, game.weapons.DEFS.crossbow)
	fire_cool = def.rate * lerpf(2.2, 1.15, Yard.hard)
	var origin := global_position + Vector3(0.0, 1.32, 0.0)
	var aim_pt := foe.global_position + Vector3(0.0, 1.0, 0.0)
	# Ballistic gravity compensation + human aim mistake scaling with Yard.hard
	var flight_t: float = dist / maxf(def.speed, 12.0)
	aim_pt.y += 0.5 * def.drop * flight_t * flight_t
	var spread: float = role.err * lerpf(2.2, 0.65, Yard.hard) * maxf(dist * 0.14, 0.6)
	aim_pt += Vector3(Yard.r.randf_range(-spread, spread), Yard.r.randf_range(-spread * 0.5, spread * 0.5), Yard.r.randf_range(-spread, spread))
	var dmg_s := lerpf(0.32, 0.72, Yard.hard) if foe == Yard.me else 0.85
	game.weapons.fire_weapon(weapon_id, self, side, origin, (aim_pt - origin).normalized(), dmg_s)
	if seen and model:
		Lib.play(model, "shoot", 0.1, 1.2)


func _move_step(d: float) -> void:
	var in_water: bool = global_position.y < game.sea.sea_level - 0.35
	var spd: float = role.speed * (0.48 if in_water else 1.0) * lerpf(0.84, 1.04, Yard.hard)
	if net_left > 0.0:
		spd = 0.25

	var to := Vector3(move_goal.x - global_position.x, 0.0, move_goal.z - global_position.z)
	var want_v := Vector3.ZERO
	if to.length() > 0.65:
		var dir := to.normalized()
		want_v = dir * spd
		rotation.y = lerp_angle(rotation.y, atan2(-dir.x, -dir.z), 7.5 * d)
	elif is_instance_valid(target):
		var look_to := target.global_position - global_position
		rotation.y = lerp_angle(rotation.y, atan2(-look_to.x, -look_to.z), 8.0 * d)

	velocity.x = move_toward(velocity.x, want_v.x, 18.0 * d)
	velocity.z = move_toward(velocity.z, want_v.z, 18.0 * d)

	# Keep within archipelago bounds
	if absf(global_position.x) > 72.0:
		velocity.x = -signf(global_position.x) * 4.0
	if absf(global_position.z) > 72.0:
		velocity.z = -signf(global_position.z) * 4.0

	# Purely analytical ground/bridge movement: ultra-fast (< 0.01 ms/member/tick) so 4 crews of 3-5 fly!
	if in_water:
		var float_y: float = game.sea.sea_level - 0.95
		velocity.y = clampf((float_y - global_position.y) * 5.0, -3.0, 3.0)
		global_position += velocity * d
		# Whirlpool pull
		for w in game.sea.whirlpools:
			if is_instance_valid(w):
				global_position += w.pull_at(global_position) * d * 0.55
	# Swimming in swallowed storm sea (after Tide 2+) or lingering on a drowned island drains fighters steadily so none stalemate
		var c_isl: Dictionary = game.world.nearest_island(global_position)
		if (game.tide_stage >= 2 and global_position.y < game.sea.sea_level - 0.55) or c_isl.drowned:
			hp -= d * 0.045
			if hp <= 0.0:
				_go_down(null)
	else:
		var nx := clampf(global_position.x + velocity.x * d, -72.0, 72.0)
		var nz := clampf(global_position.z + velocity.z * d, -72.0, 72.0)
		# Soft separation from nearby destructible cover walls
		for bp in game.sea.builds:
			if is_instance_valid(bp) and bp.kind == "wall":
				var dx: float = nx - bp.global_position.x
				var dz: float = nz - bp.global_position.z
				var d2 := dx * dx + dz * dz
				if d2 < 2.2 and d2 > 0.001:
					var inv := 1.5 / sqrt(d2)
					nx = bp.global_position.x + dx * inv
					nz = bp.global_position.z + dz * inv
		var wy: float = game.world.walk_height_at(nx, nz)
		global_position.x = nx
		global_position.z = nz
		global_position.y = lerpf(global_position.y, maxf(wy, game.sea.sea_level - 0.9), minf(1.0, 14.0 * d))
		velocity.y = 0.0

	# Plank footsteps sound broadcast
	if _tick % 24 == 0 and not in_water and Vector2(velocity.x, velocity.z).length() > 2.2:
		if game.world.is_on_planks(global_position):
			game.emit_sound("Steps on Planks", global_position, 22.0, side)

	# Visual animation (only update animation mixer within 42m of player to keep frame cost low!)
	if seen and model and is_instance_valid(Yard.me) and global_position.distance_squared_to(Yard.me.global_position) < 1800.0:
		var hspd := Vector2(velocity.x, velocity.z).length()
		if in_water:
			_play_anim("swim")
		elif hspd > 3.6:
			_play_anim("run")
		elif hspd > 0.6:
			_play_anim("walk")
		else:
			_play_anim("idle")


func _play_anim(a: String) -> void:
	if _anim != a:
		_anim = a
		Lib.play(model, a, 0.14, 1.0)
