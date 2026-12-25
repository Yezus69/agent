extends "res://yard/game.gd"
## Hundred Doors — A vertical multi-story building of 12..16 uniquely locked rooms climbing to an open-air Roof Terrace.
## Draws each room's lock without repetition from 48 distinct mechanical, physical, observational, social, stealth, and kitchen kinds.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Look := preload("res://kit/look.gd")
const Hud := preload("res://kit/hud.gd")
const Boss := preload("res://kit/boss.gd")
const Foe := preload("res://kit/foe.gd")
const Marks := preload("res://kit/marks.gd")

const House := preload("res://play/hundred_doors/house.gd")
const Themes := preload("res://play/hundred_doors/themes.gd")
const Mech := preload("res://play/hundred_doors/mechanisms.gd")
const PA := preload("res://play/hundred_doors/puzzles_a.gd")
const PB := preload("res://play/hundred_doors/puzzles_b.gd")
const UI := preload("res://play/hundred_doors/ui.gd")

const HERO_MODELS := [
	"ultimatemodularcharacters/casual_character",
	"ultimatemodularcharacters/hoodie_character",
	"ultimatemodularwomen/animated_woman",
	"ultimate_animated_characters/oldclassy_male",
	"ultimate_animated_characters/oldclassy_female",
]

var place: Place
var hero: Hero
var cam: Cam
var hud: Hud
var ui: UI

var rooms: Array = []
var roof: Dictionary = {}
var palette: Dictionary = {}
var first_person := false

var cur_room := 0
var highest_room := 0
var house_clock := 660.0
var work_clear_t := 0.0
var _tick_i := 0
var _last_goal_txt := ""
var _last_room_plate := -2
var _is_blind := false

# Sitting state (useless clutter chairs!)
var sitting := false
var sit_stand_pos := Vector3.ZERO

# Rooftop finale state
var roof_reached := false
var warden: Boss
var roof_bell: Mech.ActionProp
var roof_valves: Array = []
var roof_bricks: Array = []
var warden_beaten := false
var won_game := false
var floor_foes: Array = []


func about() -> Dictionary:
	return {
		"title": "Hundred Doors",
		"manual": "Ascend through a shifting multi-story house of 12 to 16 uniquely locked rooms to reach the open-air Roof Terrace, defeat or stun the Clockwork House Warden, and ring the Summit Bell before the house clock runs out. Every room hides its own lock mechanism among everyday furniture and clutter: keys, cats, vases, sliding drawers, cupboards, levers, weighted plates, pullable crates, turning wheels, lifts, timed gates, painting/clock/statue codes, ringing phones, fuses from earlier rooms, draining valves, rowboats, light mirrors, cranes, secret bookcases, walkable paintings, weak floors, watchdogs, patrols, stoves, sorting bins, and more. Move near objects to see what can be used with X; B strikes or throws what you hold; A jumps; ZL crouches/sneaks; R sprints or rolls.",
		"buttons": {
			"a": "jump",
			"b": "strike / throw held item",
			"x": "use, pick up, put down, turn, sit, talk",
			"zl": "crouch / sneak",
			"r": "sprint / dodge roll",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 9,
	}


func build(r: RandomNumberGenerator) -> void:
	add_to_group("hd_game")
	_is_blind = DisplayServer.get_name() == "headless"
	palette = House.pick_palette(r)
	first_person = r.randf() < 0.5
	house_clock = lerpf(660.0, 540.0, Yard.hard)

	place = Place.new()
	add_child(place)
	place.start(r, {"style": palette.lib_style})
	Items.start(r, palette.lib_style, "x")

	# Choose 15..16 distinct locks from our 48-lock pool!
	var n_rooms := 15 + (1 if Yard.hard >= 0.4 else 0)
	var lock_list := _draw_locks(r, n_rooms)
	var theme_list := Themes.assign_themes(r, lock_list)

	# Plan and construct the multi-story 3D house + open-air Roof Terrace
	var plan := House.plan_house(r, lock_list, theme_list)
	rooms = plan.rooms
	roof = plan.roof
	House.build_geometry(place, plan, palette, Themes.THEMES, r)

	# Build each room's unique lock puzzle + hidden ways + furnishings + useless interactive clutter
	var room_gain := 0.80 / float(rooms.size())
	for i in rooms.size():
		var rm = rooms[i]
		var pc: PA.PuzzleCtrl = PA.build_lock(self, place, rm, rooms, r) if rm.lock_kind in PA.LOCKS_A else PB.build_lock(self, place, rm, r)
		rm.puzzle = pc
		# Register gain once when room's exit unlocks or completes
		if is_instance_valid(pc.door):
			var rm_cap = rm
			var idx_cap := i
			pc.door.opened.connect(func():
				if not rm_cap.solved:
					rm_cap.solved = true
					Yard.gain(room_gain, "unlocked room %d (%s)" % [idx_cap + 1, rm_cap.lock_kind])
			)
		PB.build_hidden_way(self, place, rm, r)
		Themes.dress_room(self, place, rm, palette, r, Mech)

	# Patrolling Clockwork Sweepers (foreshadows the Rooftop Warden & brings real, fair danger to the house!)
	_spawn_sweepers()

	# Build Rooftop Finale (House Warden + 2 Steam Stun Valves + Throwable Bricks + Summit Bell!)
	_build_roof_finale(r)

	# Finish Place static meshes & Yard spots/roads
	place.done()

	# Spawn player Hero in Room 1 (with subtle front-carry, crouch/sneak, jump, strike, roll, 3 lives)
	var start_rm = rooms[0]
	var start_pos: Vector3 = start_rm.entry_pos + Vector3(start_rm.entry_dir.x, 0, start_rm.entry_dir.y) * 1.8
	var start_yaw := atan2(-float(start_rm.entry_dir.x), -float(start_rm.entry_dir.y))
	var hero_model: String = HERO_MODELS[r.randi() % HERO_MODELS.size()]
	hero = Hero.new("platformer", {
		"model": hero_model,
		"tall": 1.68,
		"run": 3.35,
		"sprint": 4.55,
		"stamina": 5.5,
		"jump": 1.75,
		"jumps": 1,
		"ledge": true,
		"wall_jump": false,
		"crouch": true,
		"roll": 3.4,
		"carry": "front",
		"throw": 10.5,
		"push": 140.0,
		"weapon": "fists",
		"power": 0.34,
		"reach": 1.85,
		"heavy": 0.0,
		"lives": 3,
		"bottom": -12.0,
		"buttons": {"jump": "a", "strike": "b", "use": "x", "throw": "b", "crouch": "zl", "dodge": "r", "sprint": "r"},
	})
	hero.position = start_pos
	hero.rotation.y = start_yaw
	hero.checkpoint = start_pos
	hero.checkpoint_face = start_yaw
	add_child(hero)
	start_rm.visited = true

	# Camera: FIRST PERSON or THIRD PERSON drawn per life!
	if first_person:
		cam = Cam.new(hero, {"kind": "first", "fov": 78.0, "bob": 0.45, "cross": true})
	else:
		cam = Cam.new(hero, {"kind": "behind", "distance": 3.15, "height": 0.34, "tilt": -0.22, "fov": 70.0, "drift": 0.9})
	add_child(cam)

	# Atmosphere & Lighting: indoors rooms vs open-air sky on Roof & through windows!
	Look.dress(self, r, {
		"where": "both",
		"rooms": place.insides,
		"light": palette.light,
		"weather": palette.weather,
		"style": palette.style,
	})

	# HUD (consistent zero-overlap corners across every style, NO arrows from afar!)
	hud = Hud.new(palette.hud, {
		"hints": false, "compass": false, "map": false, "pause": false,
		"at": {"health": "tl", "lives": "tl", "timer": "tr", "goal": "bc"},
	})
	add_child(hud)
	hud.lives(3)
	hud.time(house_clock)
	hud.goal(rooms[0].puzzle.goal_hint)

	ui = UI.new()
	add_child(ui)
	ui.set_room(0, 1, rooms.size(), rooms[0].name_str)


func _draw_locks(r: RandomNumberGenerator, n: int) -> Array:
	var pool: Array = PA.LOCKS_A.duplicate() + PB.LOCKS_B.duplicate()
	# Always guarantee:
	# - fuse_prev_room (cross-room backtracking!) placed at index 3..n-3
	# - at least 2 kitchen/household skills from Family H
	# - at least 1 living creature / guard room from Family G
	# - at least 1 code / clue room from Family D
	# - at least 1 physics / crate room from Family C
	# - at least 1 secret passage / vertical trick from Family F
	var picked := []
	var kitchens := ["cook_stove", "sort_bins", "pour_fire", "light_braziers", "machine_cycle", "key_drawer"]
	var creatures := ["key_cat", "dog_sausage", "guard_patrol", "npc_fetch", "steal_key"]
	var codes := ["code_picture", "code_clock", "code_statues", "ringing_phone", "music_chimes"]
	var phys := ["plate_crate", "crate_corner", "balance_scale", "roll_ball", "plate_pair", "lever_weight"]
	var secrets := ["secret_bookcase", "walk_painting", "weak_floor", "lift_call", "lift_counterweight", "ladder_hatch"]

	var take_from := func(src: Array):
		var cands := src.filter(func(x): return x in pool and x not in picked)
		if cands:
			var w: String = cands[r.randi() % cands.size()]
			picked.append(w)
			pool.erase(w)

	take_from.call(kitchens)
	take_from.call(kitchens)
	take_from.call(creatures)
	take_from.call(codes)
	take_from.call(phys)
	take_from.call(secrets)
	pool.erase("fuse_prev_room")

	# Fill remaining n - 1 slots randomly without repetition from all 48!
	while picked.size() < n - 1 and pool.size() > 0:
		var idx := r.randi() % pool.size()
		picked.append(pool[idx])
		pool.remove_at(idx)

	# Shuffle picked list
	for i in range(picked.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var t = picked[i]
		picked[i] = picked[j]
		picked[j] = t

	# Ensure Room 0 isn't a sunken room, and insert fuse_prev_room directly after a normal flat room on the same floor!
	var per_floor := [3, 3, 3, 3]
	var extra := n - 12
	var fl_ord := [0, 2, 1, 3]
	for k in extra:
		per_floor[fl_ord[k % 4]] += 1
	var valid_fuse_slots := []
	var fl_start := 0
	for fl in 4:
		var fl_cnt: int = per_floor[fl]
		for local_i in range(1, fl_cnt):
			var gi := fl_start + local_i
			if gi <= picked.size() and picked[gi - 1] not in House.SUNKEN_LOCKS and picked[gi - 1] != "timed_gate":
				valid_fuse_slots.append(gi)
		fl_start += fl_cnt
	var fuse_slot: int = valid_fuse_slots[r.randi() % valid_fuse_slots.size()] if valid_fuse_slots else 2
	picked.insert(fuse_slot, "fuse_prev_room")
	if picked[0] in House.SUNKEN_LOCKS:
		for k in range(1, picked.size()):
			if picked[k] not in House.SUNKEN_LOCKS and picked[k] != "fuse_prev_room" and (k + 1 >= picked.size() or picked[k + 1] != "fuse_prev_room"):
				var tmp = picked[0]
				picked[0] = picked[k]
				picked[k] = tmp
				break
	return picked


func register_foe(n: Node3D, at_y: float) -> void:
	if is_instance_valid(n):
		floor_foes.append({"node": n, "y": at_y})


func _spawn_sweepers() -> void:
	var skip_locks := ["crate_corner", "plate_crate", "plate_pair", "guard_patrol", "steal_key", "dog_sausage", "key_cat", "roll_ball"]
	var target_floors := [0, 2]
	for fl in target_floors:
		for rm in rooms:
			if rm.floor_idx != fl or rm.sunken > 0.0 or rm.loft_h > 0.0:
				continue
			if rm.lock_kind in skip_locks:
				continue
			var p_a: Vector3 = rm.pt(-0.55, 0.2, 0.0, 1.6)
			var p_b: Vector3 = rm.pt(0.55, 0.2, 0.0, 1.6)
			var sw := Foe.new("robot", {
				"look": ["animated_mech/leela"],
				"tall": 1.15, "wide": 0.36, "hearts": 2.0, "guard": 0.0, "stomp": 1.5, "weight": 1.2, "poise": 1.0,
				"does": "patrol", "path": [p_a, p_b], "walk": 1.45, "run": 2.5 + Yard.hard * 0.85,
				"sight": 6.5 + Yard.hard * 2.5, "cone": 135.0, "hearing": 4.5, "nerve": 4.2, "leash": 7.5,
				"drops": ["heart"], "names": "clockwork sweeper",
				"attacks": [{"wind": 0.65, "reach": 1.45, "arc": 110.0, "hurts": 0.26 + Yard.hard * 0.14, "push": 5.5, "rest": 1.15}],
			})
			sw.position = p_b
			add_child(sw)
			register_foe(sw, rm.y)
			break


func _build_roof_finale(r: RandomNumberGenerator) -> void:
	var rc: Vector3 = roof.center
	var ed: Vector2i = roof.entry_dir
	var f := Vector3(ed.x, 0, ed.y)
	var rv := Vector3(-ed.y, 0, ed.x)
	var yaw := atan2(-f.x, -f.z)

	# The House Warden (2-phase Clockwork Custodian Boss!)
	var hearts := 8.0 + roundf(Yard.hard * 5.0)
	warden = Boss.new("golem", {
		"title": "The House Warden",
		"look": ["animated_mech/leela", "animated_mech/george"],
		"tall": 2.35, "wide": 0.65,
		"hearts": hearts, "armour": 1.0, "weak": "", "poise": 2.0,
		"walk": 1.8, "run": 3.0 + Yard.hard * 0.9, "turn": 2.4, "gap": 1.35,
		"arena": 11.5, "heals": false,
		"attacks": [
			{"name": "sweep", "clip": "attack1", "wind": 0.82, "reach": 2.4, "arc": 135.0, "hurts": 0.24 + Yard.hard * 0.1, "rest": 1.0, "push": 6.0},
			{"name": "slam", "do": "slam", "clip": "heavy", "wind": 1.0, "reach": 2.5, "wave": 5.5, "hurts": 0.28 + Yard.hard * 0.1, "rest": 1.25, "mark": true, "push": 7.0},
		],
		"phases": [{
			"below": 0.52, "run": 3.8 + Yard.hard * 0.9, "gap": 0.95, "tint": Color(1.0, 0.45, 0.2),
			"more": [{"name": "charge", "do": "charge", "wind": 0.92, "dash": 9.0, "long": 10.0, "near": 3.0, "far": 11.0, "reach": 1.1, "hurts": 0.30 + Yard.hard * 0.12, "open": 2.4, "rest": 1.0, "mark": true, "red": true}],
		}],
	})
	warden.position = rc + f * 1.2
	add_child(warden)
	register_foe(warden, roof.y)
	warden.phase.connect(func(_b, _n):
		Yard.did("boss phase")
		emit_sound("*CLANG!* The House Warden overheats!", Color(1.0, 0.55, 0.25), warden.global_position + Vector3(0, 2.2, 0))
	)
	warden.died.connect(func(_b):
		warden_beaten = true
		Yard.did("down a foe")
		Yard.gain(0.12, "defeated the House Warden")
		hud.boss("")
		emit_sound("*CRASH!* The House Warden collapsed! Ring the Roof Bell!", Color(0.5, 1.0, 0.65), warden.global_position + Vector3(0, 1.5, 0))
		hud.goal("Pull the Summit Bell rope in the belfry to win!")
	)

	# Two rooftop Steam Release Valves that stun the Warden when triggered!
	for s: float in [-1.0, 1.0]:
		var vp: Vector3 = rc + rv * (s * 5.2)
		var v := Mech.ActionProp.new()
		add_child(v)
		v.setup(vp, yaw, "Blast steam valve (stuns Warden)", {"kind": "lever", "color": Color("ff6b35"), "reusable": true, "sign": "STEAM"})
		v.triggered.connect(func(_by):
			Marks.wave(self, vp, 6.5, 0.55, Color(0.85, 0.92, 1.0), 1.0)
			emit_sound("*HISSSS!* Steam blast!", Color(0.7, 0.95, 1.0), vp + Vector3(0, 1.2, 0))
			if is_instance_valid(warden) and not warden.dead and warden.global_position.distance_to(vp) < 8.0:
				warden.stun(3.0)
				warden.take_hit(2.5, hero, "scalded by roof steam", 3.0)
				Yard.did("stun")
		)
		roof_valves.append(v)

	# Loose throwable roof bricks/weights + healing apple near roof entry
	for s: float in [-1.0, 1.0]:
		var br := Mech.CarryProp.new()
		add_child(br)
		br.setup(rc - f * 3.2 + rv * (s * 3.0), "roof_weight", "chimney brick", "rpg_tools_bits/anvil", 0.34, {"sleep": true})
		roof_bricks.append(br)
	Items.food(self, rc - f * 5.2 + rv * -2.6, {"name": "apple", "heals": 0.45})

	# Grand Summit Roof Bell under the Belfry canopy!
	var belfry_p: Vector3 = roof.belfry
	roof_bell = Mech.ActionProp.new()
	add_child(roof_bell)
	roof_bell.setup(belfry_p, yaw, "Ring the Grand Roof Bell", {"kind": "bell", "tall": 1.15, "sign": "ROOF BELL", "sign_y": 1.65})
	roof_bell.triggered.connect(func(_by):
		if not warden_beaten:
			roof_bell.reset_off()
			emit_sound("Defeat the House Warden first!", Color(1.0, 0.55, 0.35), belfry_p + Vector3(0, 1.5, 0))
			return
		if not won_game:
			won_game = true
			var rem := maxf(0.0, 1.0 - Yard.progress)
			if rem > 0.0001:
				Yard.gain(rem, "rang the Grand Roof Bell")
			Marks.burst(self, belfry_p + Vector3(0, 1.8, 0), "stars", 2.2, Color(1.0, 0.92, 0.35))
			emit_sound("*BOOOONG!* You conquered Hundred Doors!", Color(1.0, 0.95, 0.45), belfry_p + Vector3(0, 2.0, 0))
			hud.finish(true, "Roof Reached!", "All %d doors opened" % rooms.size(), func(): Yard.over(true))
	)
	var _ur := r


func emit_sound(caption: String, col := Color(1.0, 0.9, 0.45), at := Vector3.INF) -> void:
	if is_instance_valid(ui):
		ui.sound(caption, col, at)


func show_work(frac: float, label := "") -> void:
	work_clear_t = 0.2
	if is_instance_valid(ui):
		ui.set_work(frac, label)


func sit_hero(seat_pos: Vector3, yaw: float, by: Node) -> void:
	if by != hero or sitting:
		return
	sitting = true
	sit_stand_pos = hero.global_position
	hero.stop(true)
	hero.global_position = seat_pos
	hero.face = yaw
	hero.rotation.y = yaw
	if hero.look:
		hero.look.play("sit", 0.0)
	emit_sound("Sat down to catch a breath (move to stand)", Color(0.85, 0.92, 1.0), seat_pos + Vector3(0, 0.8, 0))


func _set_goal(txt: String) -> void:
	if txt != _last_goal_txt and is_instance_valid(hud):
		_last_goal_txt = txt
		hud.goal(txt)


func _physics_process(d: float) -> void:
	if won_game or Yard.ended != 0:
		return
	_tick_i += 1
	# Whole-house generous countdown clock
	if not hud.waiting():
		house_clock = maxf(0.0, house_clock - d)
		if _tick_i % 6 == 0:
			hud.time(house_clock)
		if house_clock <= 0.0:
			Yard.over(false, "the house clock ran out")
			return

	# Stand up from sitting on any movement stick / jump press
	if sitting and is_instance_valid(hero):
		var stick := Input.get_vector("left", "right", "forward", "back")
		if stick.length() > 0.25 or Input.is_action_just_pressed("a") or Input.is_action_just_pressed("x"):
			sitting = false
			hero.global_position = sit_stand_pos
			hero.stop(false)

	# Clear transient work bar
	if work_clear_t > 0.0:
		work_clear_t -= d
		if work_clear_t <= 0.0 and is_instance_valid(ui):
			ui.set_work(-1.0, "")

	# Track current room, floor checkpoints, and room-level puzzles (only tick nearby rooms for speed!)
	_update_active_room(d)

	# Sleep foes on distant floors (> 5.2 m vertically away) to keep physics super crisp!
	if _tick_i % 6 == 1 and is_instance_valid(hero):
		var hy := hero.global_position.y
		for entry in floor_foes:
			if is_instance_valid(entry.node):
				entry.node.set_physics_process(absf(hy - float(entry.y)) < 5.2)

	# Update diegetic proximity button prompt & held-item badge every 6 ticks (drawn only — purely visual!)
	if not _is_blind and _tick_i % 6 == 0:
		_update_ui_prompts()


func _update_active_room(d: float) -> void:
	if not is_instance_valid(hero):
		return
	var p := hero.global_position
	# Check if player reached the Roof Terrace!
	if p.y >= roof.y - 0.8 and roof.rect.grow(1.5).has_point(Vector2(p.x, p.z)):
		if not roof_reached:
			roof_reached = true
			hero.checkpoint = roof.entry_pos + Vector3(roof.entry_dir.x, 0, roof.entry_dir.y) * 1.4
			Yard.did("checkpoint")
			var room_gain := 0.80 / float(rooms.size())
			for i in rooms.size():
				var rm = rooms[i]
				if not rm.solved:
					rm.solved = true
					Yard.gain(room_gain, "cleared room %d (%s)" % [i + 1, rm.lock_kind])
			emit_sound("*WIND* You stepped onto the Roof Terrace!", Color(0.75, 0.94, 1.0), p + Vector3(0, 1.5, 0))
		if _last_room_plate != 999:
			_last_room_plate = 999
			ui.set_room(4, rooms.size() + 1, rooms.size(), "Summit Roof Terrace")
		_set_goal("Pull the Roof Bell!" if warden_beaten else "Defeat the House Warden (use [B] or the Steam Valves)!")
		return

	# Find which room player is in (fast-path: stay in cur_room if still inside its AABB, else scan every 3 ticks)
	var found := cur_room
	if not rooms[cur_room].aabb().grow(0.4).has_point(p) or _tick_i % 4 == 0:
		for i in rooms.size():
			var rm = rooms[i]
			if rm.aabb().grow(0.6).has_point(p):
				found = i
				break
	if found != cur_room:
		cur_room = found
		var rm = rooms[cur_room]
		if not rm.visited:
			rm.visited = true
			if cur_room > highest_room:
				highest_room = cur_room
				hero.checkpoint = rm.entry_pos + Vector3(rm.entry_dir.x, 0, rm.entry_dir.y) * 1.4
				hero.checkpoint_face = atan2(-float(rm.entry_dir.x), -float(rm.entry_dir.y))
				Yard.did("checkpoint")
				# For rooms whose puzzle is solved by crossing (boat_basin, walk_painting, weak_floor, cut_rope, timed_gate)
				var prev_rm = rooms[cur_room - 1]
				if not prev_rm.solved:
					prev_rm.solved = true
					Yard.gain(0.80 / float(rooms.size()), "cleared room %d (%s)" % [cur_room, prev_rm.lock_kind])
		if _last_room_plate != cur_room:
			_last_room_plate = cur_room
			ui.set_room(rm.floor_idx, cur_room + 1, rooms.size(), rm.name_str)
		_set_goal(rm.puzzle.goal_hint if not rm.puzzle.is_done() else "Proceed through the open door to the next room")
	elif _tick_i % 6 == 0:
		var rm = rooms[cur_room]
		if rm.puzzle.is_done():
			_set_goal("Go through the open exit door toward the Roof")

	# Tick only nearby rooms (cur_room - 1 .. cur_room + 1) to stay well under 0.35 ms/tick!
	for i in range(maxi(0, cur_room - 1), mini(rooms.size(), cur_room + 2)):
		var rm = rooms[i]
		if rm.puzzle:
			rm.puzzle.tick(d, hero)


func _update_ui_prompts() -> void:
	if not is_instance_valid(hero) or not is_instance_valid(ui):
		return
	var held := hero.hands.holds if hero.hands else null
	if is_instance_valid(held):
		ui.set_held(str(held.get_meta("label", "item")))
	else:
		ui.set_held("")

	# Find nearest usable/carry object within close proximity (2.4 m) ONLY!
	var best: Node3D = null
	var best_d := 2.4
	var f := hero.forward()
	for grp in ["use", "carry"]:
		for n in get_tree().get_nodes_in_group(grp):
			if not n is Node3D or not n.is_visible_in_tree() or n == held:
				continue
			var to: Vector3 = n.global_position - hero.global_position
			var dist := Vector2(to.x, to.z).length()
			if dist > best_d or absf(to.y) > 1.8:
				continue
			if dist > 0.6 and Vector3(to.x, 0, to.z).normalized().dot(f) < 0.0:
				continue
			best_d = dist
			best = n
	if best != null:
		var h_txt: String = best.hint() if best.has_method("hint") else ("Pick up" if best.is_in_group("carry") else "Use")
		ui.set_prompt("X", h_txt, best.global_position + Vector3(0, 1.05, 0), true)
	else:
		ui.set_prompt("X", "", Vector3.ZERO, false)


func wants() -> Array:
	if hud and hud.waiting():
		return [hud.want()]
	if not is_instance_valid(hero):
		return []
	if sitting:
		return [{"what": "stand up", "verb": "go", "at": hero, "radius": 2.0, "press": "a"}]

	# If actively hurt & low health while a foe hunts us, dodge/retreat briefly
	var flee := Foe.away(self)
	if flee and hero.health < 0.32:
		return [flee]

	# Find the earliest unsolved room (in case of backtracking or advancing)
	for i in rooms.size():
		var rm = rooms[i]
		if not rm.puzzle.is_done():
			return [rm.puzzle.want(hero)]
		# Once room i is solved, if we haven't entered room i+1 yet (and room i is the furthest reached), head toward room i+1!
		if i < rooms.size() - 1 and not rooms[i + 1].visited:
			var nxt = rooms[i + 1]
			var entry_pt: Vector3 = nxt.entry_pos + Vector3(nxt.entry_dir.x, 0, nxt.entry_dir.y) * 1.4
			return [{"what": "enter room %d" % (i + 2), "verb": "go", "at": entry_pt, "radius": 1.1}]

	# All 12..16 rooms unlocked! Head up final stairwell to Roof Terrace -> Warden -> Grand Roof Bell!
	if not roof_reached:
		return [{"what": "climb to roof", "verb": "go", "at": roof.center, "radius": 2.0}]
	if is_instance_valid(warden) and not warden.dead:
		# Drop clutter if holding something while fighting Warden
		if hero.hands and is_instance_valid(hero.hands.holds):
			return [{"what": "throw at warden", "verb": "throw", "at": warden, "radius": 2.0, "press": "b"}]
		return [warden.want()]
	if is_instance_valid(roof_bell):
		var d := hero.global_position.distance_to(roof_bell.global_position)
		return [{"what": "ring roof bell", "verb": "use", "at": roof_bell, "radius": 1.2, "press": "x" if d < 2.2 else ""}]
	return []
