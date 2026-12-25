extends "res://yard/game.gd"
## STORM ISLAND — Last crew standing on a stormy archipelago.
## Four crews of 3-5 land by boat onto five craggy islands swallowed one by one by a rising storm sea
## announced by brooding storm clouds. Cross by bridge, zip line, rowing boat, raft, or swimming;
## carry 2 maritime weapons, load & aim coastal cannons by hand, salvage wood & rope to erect destructible
## cover/ramps/ladders, command your crew, haul up fallen mates, and read sound cues in the storm.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const Make := preload("res://kit/items_make.gd")
const Sea := preload("res://play/storm_island/sea.gd")
const Weapons := preload("res://play/storm_island/weapons.gd")
const World := preload("res://play/storm_island/world.gd")
const CrewMember := preload("res://play/storm_island/crew.gd")
const UI := preload("res://play/storm_island/ui.gd")

const CREW_NAMES := ["The Ironbound", "The Saltcrows", "The Ashkeels", "The Galewardens"]
const CREW_COLORS := [
	Color(0.22, 0.80, 0.84),  # Player crew: sea-teal
	Color(0.86, 0.28, 0.24),  # Saltcrows: crimson
	Color(0.90, 0.66, 0.22),  # Ashkeels: copper-amber
	Color(0.68, 0.44, 0.88),  # Galewardens: storm-violet
]
const MARINER_NAMES := [
	["Bram", "Maren", "Torin", "Sable"],
	["Rook", "Vane", "Kestrel", "Blythe", "Dredge"],
	["Cinder", "Gale", "Orson", "Flint", "Skerry"],
	["Wren", "Harrow", "Tamsin", "Brine", "Calder"],
]
const CREW_MODELS := [
	["people/ranger_man"],
	["people/villager_man"],
	["rpg_characters/warrior"],
	["people/ranger_woman"],
]
const BUILD_KINDS := ["wall", "ramp", "ladder"]
const TIDE_LEVELS := [0.0, 2.25, 3.70, 5.15, 6.60]

var seen := DisplayServer.get_name() != "headless"
var sea: Sea
var weapons: Weapons
var world: World
var ui: UI
var hero: Hero
var cam: Cam

var cam_first := false
var tick_count := 0
var elapsed := 0.0
var tide_stage := 0          # 0..4 (0=all dry, 1=tier0 drowned, ..., 4=only Crown dry)
var next_doom_tier := 0      # 0..3
var tide_timer := 34.0
var tide_duration := 34.0
var lightning_timer := 10.0
var lightning_flash := 0.0
var lightning_bolt: Node3D
var wind_dir := Vector3(1.0, 0.0, 0.3)

# Crews: 0 is player's crew (hero + AI mates), 1..3 are rival crews
var crews := [[], [], [], []]
var rival_crews_wiped := 0
var player_lives_left := 2
var player_net_t := 0.0

# Player 2-weapon inventory, recoil, reload, salvage, building, crew commands, carried cannon supply
var slots := ["cutlass", ""]
var slot_ammo := [0, 0]
var active_slot := 0
var fire_cool := 0.0
var reload_t := 0.0
var aiming := false
var blocking := false
var block_t := 0.0
var recoil_pitch := 0.0
var recoil_yaw := 0.0
var wood := 2
var rope := 1
var tonics := 1
var build_index := 0
var build_cool := 0.0
var crew_order := "follow"    # "follow" | "go" | "cover"
var crew_order_pos := Vector3.INF
var order_flag: Node3D
var carried_supply: RigidBody3D = null
var revive_target: Node3D = null
var goal_text := "Arm up, command your crew & survive the rising storm!"

# Progress milestones (all non-duplicate, summing cleanly to 1.00 on victory)
var _gained := {}
var _active_boat: Node3D = null
var _active_cannon: Node3D = null
var _plank_sound_cool := 0.0
var _cutlass_combo := 0
var _cutlass_combo_t := 0.0
var _fp_pivot: Node3D = null
var _fp_model: Node3D = null
var _fp_wid := ""
var _fp_kick := 0.0
var _fp_swing := 0.0
var _fp_bob := 0.0


func about() -> Dictionary:
	return {
		"title": "Storm Island",
		"manual": "Lead your crew to be the last standing on the Crown Island as the rising storm sea swallows the archipelago one island at a time. Watch the brooding storm clouds to see which island drowns next, then cross by plank bridge, zip line, rowing boat, log raft, or swimming. Carry two weapons (Cutlass, Harpoon, Blunderbuss, Crossbow, Flare Gun, Weighted Net, Smoke Pot) and load coastal cannons by hand with powder kegs and iron shot. Salvage wood and rope from wrecks to erect destructible walls, ramps, and ladders with one button. Pull up fallen crewmates before they fade, point to send your crew, and heed startled gulls, creaking doors, and plank steps through the fog.",
		"buttons": {
			"a": "jump; swim up; dismount boat or cannon",
			"b": "cutlass slash; bash crates",
			"x": "use; take weapon; salvage; revive mate; board boat; load cannon; open door",
			"y": "swap carried weapon; reload",
			"l": "build low wall, ramp, or ladder (2 wood, 1 rope)",
			"r": "sprint (hold); dodge roll (tap)",
			"zl": "aim (ranged); block & parry (cutlass)",
			"zr": "shoot; throw; fire cannon; heavy cutlass strike",
			"up": "command crew: point & go/attack",
			"down": "command crew: toggle cover / follow",
			"left": "cycle build piece (wall / ramp / ladder)",
			"right": "drink sea tonic to heal",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 6,
	}


func build(r: RandomNumberGenerator) -> void:
	# Reset state cleanly
	tick_count = 0
	elapsed = 0.0
	tide_stage = 0
	next_doom_tier = 0
	tide_duration = lerpf(46.0, 36.0, Yard.hard)
	tide_timer = tide_duration
	lightning_timer = r.randf_range(7.0, 12.0)
	lightning_flash = 0.0
	crews = [[], [], [], []]
	rival_crews_wiped = 0
	player_lives_left = 3 if Yard.hard < 0.35 else 2
	player_net_t = 0.0
	slots = ["cutlass", ""]
	slot_ammo = [0, 0]
	active_slot = 0
	fire_cool = 0.0
	reload_t = 0.0
	aiming = false
	blocking = false
	recoil_pitch = 0.0
	recoil_yaw = 0.0
	wood = 0
	rope = 0
	tonics = 1
	build_index = 0
	build_cool = 0.0
	crew_order = "follow"
	crew_order_pos = Vector3.INF
	carried_supply = null
	revive_target = null
	_gained = {}
	_active_boat = null
	_active_cannon = null
	_fp_pivot = null
	_fp_model = null
	_fp_wid = ""
	_fp_kick = 0.0
	_fp_swing = 0.0

	# Choose gritty maritime visual style, legible storm mood, and First vs Third person per life!
	var style_name: String = ["painted", "real", "dark"][r.randi() % 3]
	var moods := [
		{"light": "storm", "weather": "thunder", "fill": 1.35, "self": 0.72, "fog": 0.48, "deep": Color(0.025, 0.075, 0.12), "shallow": Color(0.08, 0.23, 0.26), "foam": Color(0.78, 0.86, 0.90)},
		{"light": "dusk", "weather": "thunder", "fill": 1.32, "self": 0.75, "fog": 0.45, "deep": Color(0.04, 0.065, 0.13), "shallow": Color(0.14, 0.21, 0.26), "foam": Color(0.86, 0.78, 0.72)},
		{"light": "overcast", "weather": "rain", "fill": 1.15, "self": 0.45, "fog": 0.45, "deep": Color(0.03, 0.085, 0.12), "shallow": Color(0.09, 0.24, 0.25), "foam": Color(0.82, 0.88, 0.90)},
		{"light": "night", "weather": "thunder", "fill": 1.65, "self": 1.05, "fog": 0.42, "deep": Color(0.02, 0.055, 0.11), "shallow": Color(0.07, 0.19, 0.26), "foam": Color(0.74, 0.86, 0.96)},
	]
	var mood: Dictionary = moods[r.randi() % moods.size()]
	cam_first = r.randf() < 0.38 or Yard.feel.get("eyes", false)
	var wind_a := r.randf() * TAU
	wind_dir = Vector3(cos(wind_a), 0.0, sin(wind_a))

	# Create subsystems
	sea = Sea.new()
	sea.name = "Sea"
	add_child(sea)
	sea.setup(self, TIDE_LEVELS[0])
	sea.set_sea_palette(mood.deep, mood.shallow, mood.foam)

	weapons = Weapons.new()
	weapons.name = "Weapons"
	add_child(weapons)
	weapons.setup(self)

	world = World.new()
	world.name = "World"
	add_child(world)
	world.build_archipelago(self, r, style_name)

	# Dress lighting, clouds, rain, and wet surfaces!
	Look.dress(self, r, {
		"where": "outdoors",
		"light": mood.light,
		"weather": mood.weather,
		"style": style_name,
		"fog": mood.fog,
		"fill": mood.fill,
		"self": mood.self,
		"size": 95.0,
	})

	# Spawn Player on starting island (Tier 0 or Tier 1 drawn per life) arriving by landing boat!
	var start_tier: int = r.randi() % 2
	var start_isl: Dictionary = world.island_by_tier(start_tier)
	var start_pos: Vector3 = start_isl.center + Vector3(0.0, 0.2, 2.2)
	start_pos.y = world.height_at(start_pos.x, start_pos.z) + 0.12

	hero = Hero.new("adventurer", {
		"model": "people/ranger_man",
		"tall": 1.74,
		"run": 6.4,
		"sprint": 8.6,
		"stamina": 5.5,
		"jump": 1.55,
		"swim": 4.2,
		"breath": 26.0,
		"climb": 2.8,
		"ledge": true,
		"roll": 3.6,
		"crouch": true,
		"slide": 5.5,
		"carry": false,
		"weapon": "",      # Storm Island handles custom 2-slot arsenal & recoil/drop directly!
		"shoot": "",
		"block": false,
		"lock": 0.0,
		"bottom": -16.0,
		"bottom_costs": 1.0,
		"lives": 0,        # Game handles lives & crew wipe cleanly
		"holds": {"right": Weapons.DEFS.cutlass.model},
		"buttons": {"strike": "", "heavy": "", "use": "", "throw": "", "crouch": "", "block": "", "aim": "", "shoot": "", "reload": "", "lock": ""},
	})
	hero.position = start_pos
	hero.checkpoint = start_pos
	hero.side = "me"
	hero.set_meta("side", "me")
	hero.add_to_group("fighter")
	add_child(hero)
	hero.died.connect(_on_player_died)

	# Sculpted thin sea-teal shoulder-mantle on player ONLY in third-person (never in first-person where it sat under the chin!)
	if seen and not cam_first and hero.look:
		var cloak := Make.new()
		cloak.color = CREW_COLORS[0]
		cloak.tube("cloth", Vector3(-0.22, 1.44, 0.02), Vector3(0.22, 1.44, 0.02), 0.065, 8)
		cloak.box("cloth", Vector3(0.0, 1.24, 0.14), Vector3(0.36, 0.38, 0.045), 0.015)
		cloak.box("cloth", Vector3(0.0, 0.96, 0.16), Vector3(0.26, 0.24, 0.035), 0.01)
		cloak.color = Color("d8b25a")
		cloak.ball("gold", Vector3(0.0, 1.44, -0.14), 0.055, 1.0, 8)
		hero.look.add_child(cloak.node())

	# First-person or Third-person shoulder camera drawn per life!
	var cam_cfg := {"kind": "first", "fov": 78.0, "cross": false} if cam_first else {"kind": "shoulder", "distance": 3.1, "height": 0.22, "side": 0.52, "fov": 68.0, "cross": false}
	cam = Cam.new(hero, cam_cfg)
	add_child(cam)
	if seen and cam_first:
		_fp_pivot = Node3D.new()
		_fp_pivot.position = Vector3(0.28, -0.24, -0.52)
		cam.add_child(_fp_pivot)
		_update_held_visual()

	# Beached landing skiff right at the player's shore (you landed by boat!)
	var landing_boat := sea.spawn_boat(start_isl.shore_pos + Vector3(0.0, 0.1, 0.0), atan2(-start_isl.center.x, -start_isl.center.z), "rowboat", "Landing Skiff")
	landing_boat.auto_target = start_isl.shore_pos

	# Spawn all 4 crews (4 on easy, 4-5 on hard; each rival crew led by a taller, armored Captain!)
	var crew_size := 4 if Yard.hard < 0.45 else 5
	_spawn_crews(r, start_tier, crew_size)

	# Crew rally flag marker (shown when commanding crew to a point)
	if seen:
		order_flag = _make_order_flag()
		order_flag.visible = false
		add_child(order_flag)

	# Storm cloud announces first doomed island immediately
	world.set_storm_cloud_island(world.island_by_tier(next_doom_tier))
	sea.set_doom_ring(world.island_by_tier(next_doom_tier).center, world.island_by_tier(next_doom_tier).radius * 1.05, 0.85)

	# HUD
	ui = UI.new()
	ui.setup(self)
	add_child(ui)
	ui.announce("LANDED ON %s! WATCH THE STORM CLOUD OVER %s!" % [start_isl.name.to_upper(), world.island_by_tier(0).name.to_upper()], 4.5)


func _spawn_crews(r: RandomNumberGenerator, player_tier: int, crew_size: int) -> void:
	# Assign each of the 4 crews to one of the 4 outer islands (tiers 0..3)
	var tiers := [0, 1, 2, 3]
	tiers.erase(player_tier)
	var role_keys := ["scout", "boarder", "gunner", "bosun"]
	var ai_idx := 0

	# Crew 0: Player's crewmates (crew_size - 1 AI mates + player = crew_size)
	var p_isl: Dictionary = world.island_by_tier(player_tier)
	for i in range(crew_size - 1):
		var m := CrewMember.new()
		var rname: String = role_keys[i % role_keys.size()]
		var mname: String = MARINER_NAMES[0][i % MARINER_NAMES[0].size()]
		var mod: String = CREW_MODELS[0][i % CREW_MODELS[0].size()]
		m.setup(self, 0, "me", CREW_COLORS[0], mname, rname, mod, ai_idx)
		ai_idx += 1
		var ang := float(i) * 1.6 + 0.6
		var sp: Vector3 = p_isl.center + Vector3(cos(ang) * 3.8, 0.15, sin(ang) * 3.8)
		sp.y = world.height_at(sp.x, sp.z) + 0.12
		m.position = sp
		add_child(m)
		crews[0].append(m)

	# Rival Crews 1..3 on the remaining outer islands (each arrives beside their own landing boat!)
	for cid in range(1, 4):
		var isl: Dictionary = world.island_by_tier(tiers[cid - 1])
		# Beached rival landing skiff on their shore
		sea.spawn_boat(isl.shore_pos, atan2(-isl.center.x, -isl.center.z), "rowboat", "%s Skiff" % CREW_NAMES[cid])
		for i in crew_size:
			var m := CrewMember.new()
			var rname: String = role_keys[(i + cid) % role_keys.size()]
			var mname: String = MARINER_NAMES[cid][i % MARINER_NAMES[cid].size()]
			var mod: String = CREW_MODELS[cid][i % CREW_MODELS[cid].size()]
			m.setup(self, cid, "crew_%d" % cid, CREW_COLORS[cid], mname, rname, mod, ai_idx, i == 0)
			ai_idx += 1
			var ang := float(i) * (TAU / float(crew_size)) + r.randf_range(-0.2, 0.2)
			var sp: Vector3 = isl.center + Vector3(cos(ang) * 4.8, 0.15, sin(ang) * 4.8)
			sp.y = world.height_at(sp.x, sp.z) + 0.12
			m.position = sp
			add_child(m)
			crews[cid].append(m)


func _make_order_flag() -> Node3D:
	var n := Node3D.new()
	var m := Make.new()
	m.color = Color("d8c084")
	m.tube("wood", Vector3.ZERO, Vector3(0.0, 2.4, 0.0), 0.04, 6)
	m.color = CREW_COLORS[0]
	m.box("glow", Vector3(0.45, 2.05, 0.0), Vector3(0.85, 0.48, 0.04), 0.01)
	n.add_child(m.node())
	return n


# ===================================================================================================
# MAIN PHYSICS LOOP
# ===================================================================================================
func _physics_process(d: float) -> void:
	if Yard.ended != 0 or not is_instance_valid(hero):
		return
	tick_count += 1
	elapsed += d
	fire_cool = maxf(0.0, fire_cool - d)
	build_cool = maxf(0.0, build_cool - d)
	_plank_sound_cool = maxf(0.0, _plank_sound_cool - d)
	_cutlass_combo_t = maxf(0.0, _cutlass_combo_t - d)
	if player_net_t > 0.0:
		player_net_t -= d
		hero.velocity.x *= 0.25
		hero.velocity.z *= 0.25

	# Smooth recoil recovery on camera
	if absf(recoil_pitch) > 0.001 or absf(recoil_yaw) > 0.001:
		var rp := recoil_pitch * minf(1.0, 7.0 * d)
		var ry := recoil_yaw * minf(1.0, 7.0 * d)
		cam.tilt = clampf(cam.tilt - rp * 0.45, cam.s.lowest, cam.s.highest)
		cam.yaw -= ry * 0.45
		recoil_pitch -= rp
		recoil_yaw -= ry

	_step_storm_and_tides(d)
	_step_player_controls(d)
	_step_carried_supply()
	_step_world_checks(d)
	# Never let camera clip below the opaque storm ocean surface when swimming
	if is_instance_valid(cam) and cam.global_position.y < sea.sea_level + 0.52:
		cam.global_position.y = sea.sea_level + 0.52
	# First-person held weapon bob, recoil kick & cutlass slash motion (looks only)
	if seen and is_instance_valid(_fp_pivot):
		_fp_kick = move_toward(_fp_kick, 0.0, 5.5 * d)
		_fp_swing = move_toward(_fp_swing, 0.0, 4.8 * d)
		var spd := Vector2(hero.velocity.x, hero.velocity.z).length()
		if hero.mode == "ground" and spd > 0.5:
			_fp_bob += d * (5.5 + spd * 0.9)
		var aim_x := 0.16 if aiming else 0.28
		var aim_y := -0.19 if aiming else -0.25
		_fp_pivot.position = Vector3(aim_x + sin(_fp_bob) * 0.012, aim_y + absf(cos(_fp_bob)) * 0.012 - (0.14 if reload_t > 0.0 else 0.0), -0.52 + _fp_kick * 0.14)
		_fp_pivot.rotation = Vector3(_fp_kick * 0.35 - _fp_swing * 0.85, _fp_swing * 1.15, -_fp_swing * 0.4)


func _step_storm_and_tides(d: float) -> void:
	# Subtle storm gust wind push on jumps & swimming
	if hero.mode == "air" and absf(hero.velocity.y) > 0.5:
		hero.velocity += wind_dir * 0.65 * d
		if tick_count % 40 == 0:
			Yard.did("wind")

	# Rising storm tide stages
	if tide_stage < 4:
		tide_timer -= d
		var doomed := world.island_by_tier(next_doom_tier)
		sea.set_doom_ring(doomed.center, doomed.radius * 1.05, 0.55 + 0.45 * clampf(1.0 - tide_timer / tide_duration, 0.0, 1.0))
		if tide_timer <= 0.0:
			doomed.drowned = true
			tide_stage += 1
			sea.sea_target = TIDE_LEVELS[tide_stage]
			sea.sea_speed = 0.42
	# Only award tide survival milestones when the player is actually standing on dry higher ground!
			if tide_stage == 1 and hero.global_position.y > sea.sea_level + 0.35:
				_award_once("tide1", 0.07, "survived Tide 1")
				Yard.did("in time")
			elif tide_stage == 2 and hero.global_position.y > sea.sea_level + 0.35:
				_award_once("tide2", 0.06, "survived Tide 2")
				Yard.did("in time")
			if tide_stage < 4:
				next_doom_tier = tide_stage
				var nxt := world.island_by_tier(next_doom_tier)
				world.set_storm_cloud_island(nxt)
				tide_timer = tide_duration
				if ui:
					ui.announce("%s SWALLOWED! STORM CLOUDS GATHER OVER %s!" % [doomed.name.to_upper(), nxt.name.to_upper()], 4.2)
			else:
				sea.set_doom_ring(Vector3(9999, 0, 9999), 1.0, 0.0)
				world.set_storm_cloud_island(world.island_by_tier(4))
				if ui:
					ui.announce("ALL OUTER ISLANDS DROWNED! FINAL BATTLE ON %s!" % world.island_by_tier(4).name.to_upper(), 4.5)

	# Lightning bolts that illuminate the whole sea for a moment!
	lightning_timer -= d
	lightning_flash = maxf(0.0, lightning_flash - d * 2.2)
	sea.set_flash(lightning_flash)
	if is_instance_valid(lightning_bolt) and lightning_flash < 0.35:
		lightning_bolt.queue_free()
		lightning_bolt = null
	if lightning_timer <= 0.0:
		lightning_timer = Yard.r.randf_range(9.0, 15.0)
		lightning_flash = 1.0
		var doom := world.island_by_tier(mini(next_doom_tier, 3))
		var strike_p: Vector3 = doom.center + Vector3(Yard.r.randf_range(-10.0, 10.0), 0.0, Yard.r.randf_range(-10.0, 10.0))
		if seen:
			_spawn_lightning_bolt(strike_p)
			if cam:
				cam.shake(0.28)
		emit_sound("Thunderclap", strike_p, 75.0, "storm")


func _spawn_lightning_bolt(at: Vector3) -> void:
	if is_instance_valid(lightning_bolt):
		lightning_bolt.queue_free()
	var m := Make.new()
	m.color = Color(0.84, 0.92, 1.0)
	var cur := at + Vector3(0.0, 24.0, 0.0)
	for i in 7:
		var nxt := at + Vector3(sin(float(i) * 3.1 + elapsed) * 1.8, 24.0 - float(i + 1) * 3.4, cos(float(i) * 2.4) * 1.8)
		if i == 6:
			nxt = at
		m.tube("glow", cur, nxt, 0.16 - float(i) * 0.014, 5)
		cur = nxt
	lightning_bolt = m.node()
	add_child(lightning_bolt)


func _step_player_controls(d: float) -> void:
	# Track whether player is currently riding a boat or aiming a coastal cannon
	_active_boat = null
	for b in sea.boats:
		if is_instance_valid(b) and b.rider == hero:
			_active_boat = b
			break
	_active_cannon = null
	for c in weapons.cannons:
		if is_instance_valid(c) and c.gunner == hero:
			_active_cannon = c
			break

	# Don't run on-foot combat while steering boat or aiming cannon
	if _active_boat != null or _active_cannon != null:
		return

	# Check reload timer
	if reload_t > 0.0:
		reload_t -= d
		if reload_t <= 0.0:
			var wid: String = slots[active_slot]
			if wid != "":
				slot_ammo[active_slot] = Weapons.DEFS[wid].clip

	# Swap weapons (Y) — or reload if only 1 weapon / current weapon needs reload and other slot empty
	if Input.is_action_just_pressed("y"):
		var other := 1 - active_slot
		if slots[other] != "":
			active_slot = other
			reload_t = 0.0
			_update_held_visual()
		else:
			_start_reload()

	# Aim / Block (ZL)
	var cur_w: String = slots[active_slot]
	var is_melee: bool = (cur_w == "cutlass" or cur_w == "")
	if is_melee:
		aiming = false
		var want_blk := Input.is_action_pressed("zl")
		if want_blk and not blocking:
			block_t = 0.0
		blocking = want_blk
		if blocking:
			block_t += d
	else:
		blocking = false
		aiming = Input.is_action_pressed("zl")
	if hero.fight:
		hero.fight.aiming = aiming

	# Shoot / Throw (ZR) or Cutlass Slash (B or ZR)
	if Input.is_action_just_pressed("b"):
		_do_cutlass_slash(false)
	elif Input.is_action_pressed("zr") and fire_cool <= 0.0 and reload_t <= 0.0:
		if is_melee:
			_do_cutlass_slash(true)
		else:
			_do_ranged_fire(cur_w)

	# Interact / Use / Revive / Board / Load Cannon / Pick up (X)
	if Input.is_action_pressed("x"):
		_try_hold_revive(d)
	if Input.is_action_just_pressed("x"):
		_try_interact()

	# One-Button Build (L): Low Wall, Ramp, or Ladder
	if Input.is_action_just_pressed("d_left"):
		build_index = (build_index + 1) % BUILD_KINDS.size()
	if Input.is_action_just_pressed("l") and build_cool <= 0.0:
		_try_build()

	# Crew Commands (D-UP = Point & Go/Attack, D-DOWN = Cover / Follow toggle)
	if Input.is_action_just_pressed("d_up"):
		_issue_go_command()
	if Input.is_action_just_pressed("d_down"):
		_issue_stance_command()

	# Drink Sea Tonic to Heal (D-RIGHT)
	if Input.is_action_just_pressed("d_right"):
		_try_drink_tonic()


func _start_reload() -> void:
	var wid: String = slots[active_slot]
	if wid == "":
		return
	var def: Dictionary = Weapons.DEFS[wid]
	if def.clip > 0 and slot_ammo[active_slot] < def.clip and reload_t <= 0.0:
		reload_t = def.reload
		Yard.did("reload")


func _do_cutlass_slash(heavy: bool) -> void:
	if fire_cool > 0.0:
		return
	var def: Dictionary = Weapons.DEFS.cutlass
	fire_cool = 0.56 if heavy else def.rate
	if _cutlass_combo_t <= 0.0:
		_cutlass_combo = 0
	_cutlass_combo = (_cutlass_combo + 1) % 3
	_cutlass_combo_t = 1.0
	var dmg: float = def.dmg * (1.45 if heavy else (1.3 if _cutlass_combo == 0 else 1.0))
	var fwd := _aim_dir()
	var origin := hero.global_position + Vector3(0.0, 1.0, 0.0)
	if seen and hero.look:
		_fp_swing = 1.0
		hero.look.play("heavy" if heavy else ("attack%d" % (1 + _cutlass_combo)), 0.35)
		Marks.burst(self, origin + fwd * 1.1, "sparks", 0.7, Color(0.86, 0.94, 1.0))
	# Cut free of net if entangled!
	if player_net_t > 0.0:
		player_net_t = 0.0
		Yard.did("cut")

	var hit_any := false
	for f in all_fighters():
		if not is_instance_valid(f) or f == hero or f.get("side") == "me" or f.get("eliminated") == true:
			continue
		var to: Vector3 = f.global_position - hero.global_position
		if to.length() <= def.reach + 0.45 and Vector3(to.x, 0.0, to.z).normalized().dot(Vector3(fwd.x, 0.0, fwd.z).normalized()) > 0.2:
			if f.has_method("take_hit") and f.take_hit(dmg, hero, "cutlass slash", 6.5 if heavy else 3.5):
				hit_any = true
	for obj in sea.builds + world.loose_props:
		if is_instance_valid(obj) and obj.global_position.distance_to(hero.global_position) < 2.8:
			if obj.has_method("take_hit"):
				obj.take_hit(dmg * 1.4, hero, "cutlass", 6.0)
				hit_any = true
	if hit_any:
		Yard.did("hit")
		if heavy:
			Yard.did("heavy strike")
		elif _cutlass_combo == 0:
			Yard.did("combo")
		if ui:
			ui.flash_hit()


func _do_ranged_fire(wid: String) -> void:
	var def: Dictionary = Weapons.DEFS[wid]
	if def.clip > 0 and slot_ammo[active_slot] <= 0:
		_start_reload()
		return
	fire_cool = def.rate
	if def.clip > 0:
		slot_ammo[active_slot] -= 1
	var dir := _aim_dir_assisted(def.speed, def.drop)
	var muzzle := hero.eye() - Vector3(0.0, 0.14, 0.0) + dir * 0.55
	weapons.fire_weapon(wid, hero, "me", muzzle, dir, 1.25)
	# Real camera recoil kick!
	var kick: float = def.recoil * (0.68 if aiming else 1.0)
	cam.tilt = clampf(cam.tilt + kick, cam.s.lowest, cam.s.highest)
	var side_k := Yard.r.randf_range(-0.35, 0.35) * kick
	cam.yaw += side_k
	recoil_pitch += kick
	recoil_yaw += side_k
	if seen:
		_fp_kick = 1.0
		cam.shake(clampf(kick * 2.2, 0.06, 0.25))
		if hero.look:
			hero.look.play("shoot", 0.25)
	if def.clip > 0 and slot_ammo[active_slot] <= 0:
		_start_reload()


func _aim_dir() -> Vector3:
	if cam:
		return -cam.global_basis.z
	return hero.forward()


func _aim_dir_assisted(proj_speed: float, drop: float) -> Vector3:
	var f := _aim_dir()
	var origin := hero.eye()
	# Subtle magnetic assistance within narrow 7-deg cone + gravity arc hint toward aimed foe (helps gamepad & teacher!)
	var best_f := f
	var best_dot := cos(deg_to_rad(8.5))
	for foe in all_fighters():
		if not is_instance_valid(foe) or foe == hero or foe.get("side") == "me" or foe.get("eliminated") == true or foe.get("downed") == true:
			continue
		var tgt: Vector3 = foe.global_position + Vector3(0.0, 1.05, 0.0)
		var to: Vector3 = tgt - origin
		var dist: float = to.length()
		if dist < 1.2 or dist > 48.0:
			continue
		var d_flat: float = to.normalized().dot(f)
		if d_flat > best_dot:
			best_dot = d_flat
			var t: float = dist / maxf(proj_speed, 10.0)
			tgt.y += 0.42 * drop * t * t
			best_f = (tgt - origin).normalized()
	return best_f


func _try_hold_revive(d: float) -> void:
	for m in crews[0]:
		if is_instance_valid(m) and m.downed and not m.eliminated:
			if m.global_position.distance_to(hero.global_position) < 2.6:
				m.revive_step(d * 0.58, hero)
				return


func _try_interact() -> void:
	# Priority 1: Downed crewmate
	for m in crews[0]:
		if is_instance_valid(m) and m.downed and not m.eliminated and m.global_position.distance_to(hero.global_position) < 2.8:
			m.revive_step(0.42, hero)
			return
	# Priority 2: Coastal Cannon (generous 3.6m reach so loading keg/ball feels effortless!)
	for c in weapons.cannons:
		if is_instance_valid(c) and c.global_position.distance_to(hero.global_position) < 3.6:
			if c.use(hero):
				return
	# Priority 3: Nearest usable item in front/around (weapon pickup, salvage, cannon supply, chest, door, boat, zip line)
	var best: Node = null
	var best_d := 3.1
	for n in get_tree().get_nodes_in_group("use"):
		if not is_instance_valid(n) or not n.is_inside_tree() or n == hero:
			continue
		if n.is_in_group("ally") and n.get("downed") != true:
			continue
		var d_n: float = n.global_position.distance_to(hero.global_position)
		if d_n < best_d:
			best_d = d_n
			best = n
	if best != null and best.has_method("use"):
		best.use(hero)


func _try_build() -> void:
	if wood < 2 or rope < 1:
		if ui:
			ui.announce("Need 2 Wood & 1 Rope from wreck salvage to build!")
		return
	var fwd := Vector3(_aim_dir().x, 0.0, _aim_dir().z)
	if fwd.length_squared() < 0.01:
		fwd = hero.forward()
	fwd = fwd.normalized()
	var at := hero.global_position + fwd * 2.1
	at.y = maxf(world.height_at(at.x, at.z), hero.global_position.y - 0.1)
	var kind: String = BUILD_KINDS[build_index]
	wood -= 2
	rope -= 1
	build_cool = 0.65
	sea.place_build(kind, at, atan2(-fwd.x, -fwd.z), "me")
	_award_once("build", 0.05, "fortified with salvaged timber")
	if ui:
		ui.announce("Built %s! (Destructible under fire)" % kind.capitalize())


func _issue_go_command() -> void:
	var origin := hero.eye()
	var dir := _aim_dir()
	var ray := PhysicsRayQueryParameters3D.create(origin, origin + dir * 48.0, 1 | 4 | 8)
	ray.exclude = [hero.get_rid()]
	var hit := get_world_3d().direct_space_state.intersect_ray(ray)
	var target_pt: Vector3 = hit.position if not hit.is_empty() else (hero.global_position + Vector3(dir.x, 0.0, dir.z).normalized() * 14.0)
	target_pt.y = maxf(world.height_at(target_pt.x, target_pt.z), sea.sea_level)
	crew_order = "go"
	crew_order_pos = target_pt
	if is_instance_valid(order_flag):
		order_flag.visible = true
		order_flag.global_position = target_pt
	Yard.did("command")
	_award_once("command", 0.05, "commanded the crew")
	if ui:
		ui.announce("CREW ORDER: ADVANCE & ATTACK MARKED POINT!")


func _issue_stance_command() -> void:
	if crew_order == "cover":
		crew_order = "follow"
		crew_order_pos = Vector3.INF
		if is_instance_valid(order_flag):
			order_flag.visible = false
		if ui:
			ui.announce("CREW ORDER: FOLLOW ME!")
	else:
		crew_order = "cover"
		if is_instance_valid(order_flag):
			order_flag.visible = false
		if ui:
			ui.announce("CREW ORDER: HOLD COVER & WATCH FLANKS!")
	Yard.did("command")
	_award_once("command", 0.05, "commanded the crew")


func _try_drink_tonic() -> void:
	if tonics <= 0 or Yard.health >= 0.96:
		return
	tonics -= 1
	hero.heal(0.45)
	if nearest_hostile(hero.global_position) != null and hero.global_position.distance_to(nearest_hostile(hero.global_position).global_position) < 22.0:
		Yard.did("heal in danger")
	if seen:
		Marks.burst(self, hero.global_position + Vector3(0.0, 1.1, 0.0), "stars", 1.1, Color(0.4, 0.95, 0.6))
	if ui:
		ui.announce("Drank Sea Tonic! Health restored.")


func _step_carried_supply() -> void:
	if is_instance_valid(carried_supply):
		var fwd := hero.forward()
		var rt := Vector3(-fwd.z, 0.0, fwd.x)
		var hold_p := hero.global_position + Vector3(0.0, 0.86 if cam_first else 1.05, 0.0) + fwd * 0.72 + rt * (0.42 if cam_first else 0.25)
		carried_supply.global_position = hold_p
		carried_supply.linear_velocity = Vector3.ZERO
		carried_supply.angular_velocity = Vector3.ZERO


func _step_world_checks(_d: float) -> void:
	# Plank footsteps sound on piers & bridges!
	if _plank_sound_cool <= 0.0 and hero.mode == "ground" and not hero.low and Vector2(hero.velocity.x, hero.velocity.z).length() > 2.8:
		if world.is_on_planks(hero.global_position):
			_plank_sound_cool = 0.9
			emit_sound("Steps on Planks", hero.global_position, 22.0, "me")

	# Reaching Crown Island milestone!
	var cur_isl := world.nearest_island(hero.global_position)
	if cur_isl.tier == 4 and hero.global_position.y > sea.sea_level + 0.5:
		_award_once("crown", 0.07, "reached the Crown Island")

	# Check if in smoke cloud (hidden from foes)
	if weapons.in_smoke(hero.global_position) and tick_count % 30 == 0:
		Yard.did("hide")

	# Update HUD goal banner cleanly (concise so it never overflows!)
	if rival_crews_wiped >= 3:
		goal_text = "Pull the Lighthouse Winch on %s!" % world.island_by_tier(4).name
	elif slots[1] == "":
		goal_text = "Arm up & salvage before %s drowns!" % world.island_by_tier(mini(next_doom_tier, 3)).name
	elif tide_stage < 4 and cur_isl.tier == next_doom_tier and tide_timer < 18.0:
		goal_text = "Tide rising! Cross to higher ground!"
	else:
		goal_text = "Beat %d rival crew(s) & hold %s" % [3 - rival_crews_wiped, world.island_by_tier(4).name]


# ===================================================================================================
# CALLBACKS FROM SUBSYSTEMS
# ===================================================================================================
func player_take_weapon(wid: String, _pickup: Node3D) -> bool:
	var target_slot := 1 if slots[1] == "" else active_slot
	if slots[0] == wid or slots[1] == wid:
		# Refill ammo if already carrying it
		var idx := 0 if slots[0] == wid else 1
		slot_ammo[idx] = Weapons.DEFS[wid].clip
		if ui:
			ui.announce("Refilled %s ammo!" % Weapons.DEFS[wid].name)
		return true
	slots[target_slot] = wid
	slot_ammo[target_slot] = Weapons.DEFS[wid].clip
	active_slot = target_slot
	reload_t = 0.0
	_update_held_visual()
	Yard.did("take")
	_award_once("weapon", 0.05, "armed with " + Weapons.DEFS[wid].name)
	if ui:
		ui.announce("Equipped %s! %s" % [Weapons.DEFS[wid].name, Weapons.DEFS[wid].desc])
	return true


func _update_held_visual() -> void:
	if not seen or not is_instance_valid(hero) or hero.look == null:
		return
	var wid: String = slots[active_slot]
	if wid != "":
		hero.look.hold("right", Weapons.DEFS[wid].model)
	if is_instance_valid(_fp_pivot) and wid != _fp_wid:
		_fp_wid = wid
		if is_instance_valid(_fp_model):
			_fp_model.queue_free()
			_fp_model = null
		if wid != "":
			var m := Lib.make(Weapons.DEFS[wid].model)
			var msz := Lib.size(m)
			var max_dim := maxf(maxf(msz.x, msz.y), maxf(msz.z, 0.05))
			var want_dim := 0.44 if wid in ["cutlass", "harpoon"] else (0.24 if wid == "net" else 0.34)
			m.scale = Vector3.ONE * (want_dim / max_dim)
			if wid == "cutlass":
				m.rotation = Vector3(-0.35, 0.2, 0.15)
			elif wid == "harpoon":
				m.rotation = Vector3(PI * 0.48, 0.0, 0.0)
			elif wid == "net":
				m.rotation = Vector3(0.45, 0.2, 0.0)
			else:
				m.rotation = Vector3(0.0, PI * 0.5, 0.0)
			for mi in m.find_children("*", "GeometryInstance3D", true, false):
				mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			_fp_pivot.add_child(m)
			_fp_model = m


func player_gain_salvage(w_amt: int, r_amt: int) -> void:
	wood += w_amt
	rope += r_amt
	Yard.treat("wreck salvage")


func player_gain_tonic(n: int) -> void:
	tonics += n


func player_carry_supply(sup: RigidBody3D) -> bool:
	if is_instance_valid(carried_supply):
		carried_supply.freeze = false
		carried_supply.held_by = null
		carried_supply.collision_layer = 8
		carried_supply.add_to_group("use")
		if is_instance_valid(carried_supply.vis):
			carried_supply.vis.scale = Vector3.ONE
	carried_supply = sup
	carried_supply.held_by = hero
	carried_supply.freeze = true
	carried_supply.collision_layer = 0
	carried_supply.remove_from_group("use")
	if cam_first and is_instance_valid(carried_supply.vis):
		carried_supply.vis.scale = Vector3.ONE * 0.62
	Yard.did("carry")
	if ui:
		ui.announce("Carrying %s — bring it to the Coastal Cannon and press X!" % ("Powder Keg" if sup.kind == "powder_keg" else "Cannonball"))
	return true


func consume_carried_supply() -> void:
	if is_instance_valid(carried_supply):
		# Leave the spent keg/casing beside the cannon as a real moved RigidBody3D (never scale RigidBody3D itself!)
		var sup := carried_supply
		carried_supply = null
		sup.used_up = true
		sup.held_by = null
		if is_instance_valid(sup.vis):
			sup.vis.scale = Vector3.ONE * 0.85
		sup.global_position = hero.global_position + Vector3(0.9, 0.35, 0.4)
		sup.collision_layer = 8
		sup.freeze = false
		sup.apply_impulse(Vector3(1.8, 1.5, 0.9))
		Yard.forget(sup)


func player_entangle(secs: float) -> void:
	player_net_t = maxf(player_net_t, secs)
	if ui:
		ui.announce("Tangled in a Weighted Net! Slash with B to cut free!")


func on_player_boarded_craft(_boat: Node3D) -> void:
	_award_once("crossing", 0.05, "crossed the storm by vessel")
	Yard.did("choose the way")


func on_player_used_zipline() -> void:
	_award_once("crossing", 0.05, "zipped across the storm strait")
	Yard.did("choose the way")


func on_player_fired_cannon(_cannon: Node3D) -> void:
	_award_once("cannon", 0.05, "loaded, aimed, and fired a coastal cannon")


func on_player_revived_mate(mate: Node3D) -> void:
	_award_once("command", 0.05, "pulled up " + mate.member_name)
	if ui:
		ui.announce("Pulled %s back to their feet!" % mate.member_name)


func emit_sound(label: String, pos: Vector3, loudness: float, src_side: String) -> void:
	# Notify AI crews
	for cid in 4:
		for m in crews[cid]:
			if is_instance_valid(m):
				m.hear_sound(pos, loudness, src_side)
	# Show diegetic sound arc on HUD for sounds not made by player's own footsteps
	if ui and is_instance_valid(hero) and pos.distance_to(hero.global_position) < loudness:
		if src_side != "me" or label in ["Cannon Boom", "Startled Gulls", "Creaking Door", "Fort Door Creak"]:
			var col := Color(0.98, 0.84, 0.40)
			if "Gull" in label:
				col = Color(0.86, 0.96, 1.0)
			elif "Door" in label or "Creak" in label or "Planks" in label:
				col = Color(0.95, 0.72, 0.36)
			elif "Kraken" in label:
				col = Color(0.75, 0.45, 0.98)
			elif "Shot" in label or "Cannon" in label:
				col = Color(1.0, 0.42, 0.30)
			ui.push_sound_arc(label, pos, col)


func on_captain_phase2(cap: Node3D) -> void:
	Yard.did("boss phase")
	weapons.fire_weapon("smoke_pot", cap, cap.side, cap.global_position + Vector3(0.0, 1.3, 0.0), Vector3(0.0, 0.2, 0.0), 0.5)
	weapons.fire_weapon("flare_gun", cap, cap.side, cap.global_position + Vector3(0.0, 1.6, 0.0), Vector3(0.15, 0.95, 0.1).normalized(), 0.5)
	# Summon 1 fresh boarder reinforcement onto the Crown shore for a dramatic last stand!
	var crown: Dictionary = world.island_by_tier(4)
	var m := CrewMember.new()
	var cid: int = cap.crew_id
	var idx: int = 20 + cid * 3 + crews[cid].size()
	m.setup(self, cid, cap.side, CREW_COLORS[cid], "Skirmisher", "boarder", CREW_MODELS[cid][0], idx, false)
	var sp: Vector3 = crown.center + Vector3(cos(float(idx)) * 7.5, 0.2, sin(float(idx)) * 7.5)
	sp.y = world.height_at(sp.x, sp.z) + 0.15
	m.position = sp
	add_child(m)
	crews[cid].append(m)
	if ui:
		ui.announce("%s SIGNALLED REINFORCEMENTS — SECOND WIND!" % cap.member_name.to_upper(), 3.8)


func on_player_pulled_beacon_winch() -> void:
	Yard.did("lever")
	if rival_crews_wiped < 3:
		if ui:
			ui.announce("Winch jammed — defeat the remaining %d rival crew(s) first!" % (3 - rival_crews_wiped))
		return
	Yard.did("light")
	if ui:
		ui.announce("VICTORY BEACON LIT! THE IRONBOUND RULE STORM ISLAND!", 5.0)
	_win_game()


func on_member_eliminated(member: Node3D, _by) -> void:
	var cid: int = member.crew_id
	if cid == 0:
		if ui:
			ui.announce("%s was lost to the storm!" % member.member_name)
		return
	# Check if that entire rival crew is now wiped out!
	if crew_alive_count(cid) == 0:
		rival_crews_wiped += 1
		var place_txt: String = ["", "3rd", "2nd", "1st"][clampi(rival_crews_wiped, 0, 3)]
		# Award full 0.15 when player helped engage or survived onto higher islands; avoids free progress for idle wild buttons
		var credit := 0.15 if (_gained.has("weapon") or _gained.has("crown") or _gained.has("cannon")) else 0.06
		_award_once("wipe_%d" % cid, credit, "%s eliminated (%s secured)" % [CREW_NAMES[cid], place_txt])
		if ui:
			ui.announce("%s WIPED OUT! %d CREWS STANDING!" % [CREW_NAMES[cid].to_upper(), crews_standing()], 4.0)
		if rival_crews_wiped >= 3:
			if ui:
				ui.announce("ALL RIVALS BEATEN! PULL THE LIGHTHOUSE WINCH ON %s TO CLAIM VICTORY!" % world.island_by_tier(4).name.to_upper(), 4.5)


func _on_player_died(why: String) -> void:
	if ui:
		ui.flash_hurt()
	player_lives_left -= 1
	var standing_mates := 0
	for m in crews[0]:
		if is_instance_valid(m) and not m.eliminated and not m.downed:
			standing_mates += 1
	if player_lives_left <= 0 or standing_mates == 0:
		var placement := crews_standing()
		if ui:
			ui.announce("YOUR CREW FELL — FINISHED #%d (%s)" % [placement, why], 5.0)
		Yard.over(false, "placed #%d (%s)" % [placement, why])
		return
	# Pulled back up by surviving crewmates on safe ground!
	var safe_isl := world.island_by_tier(mini(4, maxi(tide_stage + 1, world.nearest_island(hero.global_position).tier)))
	var respawn: Vector3 = safe_isl.center + Vector3(0.0, 0.25, 0.0)
	respawn.y = world.height_at(respawn.x, respawn.z) + 0.2
	hero.checkpoint = respawn
	hero.put(respawn, hero.face)
	if ui:
		ui.announce("Your crew hauled you back up on %s! (%d second-wind left)" % [safe_isl.name, player_lives_left], 4.0)


func _win_game() -> void:
	if Yard.ended != 0:
		return
	var remain := maxf(0.0, 1.0 - Yard.progress)
	if remain > 0.001:
		Yard.gain(remain, "last crew standing on " + world.island_by_tier(4).name)
	Yard.over(true, "last crew standing on Storm Island")


func _award_once(key: String, share: float, why: String) -> void:
	if _gained.has(key):
		return
	_gained[key] = true
	var capped := minf(share, maxf(0.0, 0.95 - Yard.progress))
	if capped > 0.001:
		Yard.gain(capped, why)


# ===================================================================================================
# QUERIES USED BY SUBSYSTEMS & HUD
# ===================================================================================================
func all_fighters() -> Array:
	var out := []
	if is_instance_valid(hero):
		out.append(hero)
	for cid in 4:
		for m in crews[cid]:
			if is_instance_valid(m) and not m.eliminated:
				out.append(m)
	return out


func crew_members(cid: int) -> Array:
	return crews[cid]


func crew_alive_count(cid: int) -> int:
	var n := 0
	if cid == 0 and is_instance_valid(hero) and Yard.ended != 1:
		n += 1
	for m in crews[cid]:
		if is_instance_valid(m) and not m.eliminated:
			n += 1
	return n


func crews_standing() -> int:
	var n := 0
	for cid in 4:
		if crew_alive_count(cid) > 0:
			n += 1
	return n


func nearest_hostile(from: Vector3, safe_only := false) -> Node3D:
	var best: Node3D = null
	var best_score := 1e9
	for cid in range(1, 4):
		for m in crews[cid]:
			if not is_instance_valid(m) or m.eliminated:
				continue
			var m_isl := world.nearest_island(m.global_position)
			var on_doomed: bool = m_isl.drowned or (m_isl.tier == next_doom_tier and tide_timer < 18.0) or m.global_position.y < sea.sea_level + 0.2
			if safe_only and on_doomed:
				continue
			var d: float = from.distance_to(m.global_position) + (45.0 if on_doomed else 0.0)
			if d < best_score:
				best_score = d
				best = m
	return best


func tide_headline() -> String:
	if tide_stage >= 4:
		return "FINAL STAND — ONLY %s ABOVE THE SEA" % world.island_by_tier(4).name.to_upper()
	var doom := world.island_by_tier(next_doom_tier)
	return "STORM OVER %s — SURGE IN %ds" % [doom.name.to_upper(), ceili(maxf(0.0, tide_timer))]


func current_hint() -> String:
	if not is_instance_valid(hero):
		return ""
	if _active_cannon != null:
		return _active_cannon.hint()
	if _active_boat != null:
		return _active_boat.hint()
	for m in crews[0]:
		if is_instance_valid(m) and m.downed and not m.eliminated and m.global_position.distance_to(hero.global_position) < 2.8:
			return m.hint()
	for c in weapons.cannons:
		if is_instance_valid(c) and c.global_position.distance_to(hero.global_position) < 3.6:
			return c.hint()
	var best: Node = null
	var best_d := 3.1
	for n in get_tree().get_nodes_in_group("use"):
		if not is_instance_valid(n) or not n.is_inside_tree() or n == hero:
			continue
		if n.is_in_group("ally") and n.get("downed") != true:
			continue
		var dn: float = n.global_position.distance_to(hero.global_position)
		if dn < best_d:
			best_d = dn
			best = n
	if best != null and best.has_method("hint"):
		return best.hint()
	return ""


# ===================================================================================================
# TEACHER WANTS() — CLEAR, SMOOTH, NON-OSCILLATING PRIORITIES
# ===================================================================================================
func wants() -> Array:
	if Yard.ended != 0 or not is_instance_valid(hero):
		return []

	var crown := world.island_by_tier(4)
	var cur_isl := world.nearest_island(hero.global_position)

	# 1. If aiming a loaded Coastal Cannon -> fire it immediately!
	if _active_cannon != null:
		return [{"what": "fire coastal cannon", "verb": "use", "at": _active_cannon, "radius": 2.5, "press": "zr", "far": func(): return 0.5}]

	# 2. If riding a boat/raft -> steer toward Crown Island shore and dismount!
	if _active_boat != null:
		return [{"what": "row to " + crown.name, "verb": "ride", "at": crown.center, "radius": 6.0, "far": func(): return hero.global_position.distance_to(crown.center)}]

	# 3. Low health & carrying Sea Tonic -> heal!
	if Yard.health < 0.45 and tonics > 0:
		return [{"what": "drink sea tonic", "verb": "heal", "at": hero, "press": "right", "far": func(): return 1.0 - Yard.health}]

	# 4. Evacuate drowning island or deep water before tide takes us!
	var in_danger_tide: bool = (cur_isl.drowned or (cur_isl.tier == next_doom_tier and tide_timer < 16.0)) and cur_isl.tier < 4
	if in_danger_tide or hero.global_position.y < sea.sea_level + 0.35:
		var safe := world.island_by_tier(mini(4, maxi(tide_stage + 1, cur_isl.tier + 1)))
		return [{"what": "reach " + safe.name, "verb": "go", "at": safe.center, "radius": 4.5, "far": func(): return hero.global_position.distance_to(safe.center)}]

	# 5. Pull up a downed crewmate!
	for m in crews[0]:
		if is_instance_valid(m) and m.downed and not m.eliminated:
			var mm: Node3D = m
			return [{"what": "revive " + mm.member_name, "verb": "help", "at": mm, "radius": 1.6,
				"far": func(): return hero.global_position.distance_to(mm.global_position) + 5.0 * (1.0 - mm.revive_prog)}]

	# 6. Arm up Slot 1 with a maritime ranged weapon!
	if slots[1] == "":
		var pk := _nearest_dry_pickup()
		if pk != null:
			return [{"what": "take " + Weapons.DEFS[pk.wid].name, "verb": "take", "at": pk, "radius": 1.4,
				"far": func(): return hero.global_position.distance_to(pk.global_position) if is_instance_valid(pk) else 0.0}]

	# 7. Salvage & build first wooden fortification!
	if not _gained.has("build"):
		if wood >= 2 and rope >= 1:
			return [{"what": "build timber cover", "verb": "build", "at": hero, "press": "l", "far": func(): return 1.0}]
		var sv := _nearest_dry_salvage()
		if sv != null:
			return [{"what": "salvage wood and rope", "verb": "take", "at": sv, "radius": 1.5,
				"far": func(): return hero.global_position.distance_to(sv.global_position) if is_instance_valid(sv) else 0.0}]

	# 8. Issue first crew tactical command!
	if not _gained.has("command"):
		return [{"what": "command crew", "verb": "command", "at": hero, "press": "up", "far": func(): return 1.0}]

	# 9. Load, aim, and fire a dry Coastal Cannon once (carry powder keg -> cannon -> carry cannonball -> cannon -> fire!)
	if not _gained.has("cannon") and rival_crews_wiped < 3:
		var can := _nearest_dry_cannon()
		if can != null:
			if can.state == "empty":
				if is_instance_valid(carried_supply) and carried_supply.kind == "powder_keg":
					return [{"what": "pour powder into cannon", "verb": "use", "at": can, "radius": 2.0,
						"far": func(): return hero.global_position.distance_to(can.global_position)}]
				if is_instance_valid(can.powder_keg):
					var keg: RigidBody3D = can.powder_keg
					return [{"what": "carry powder keg", "verb": "take", "at": keg, "radius": 1.6,
						"far": func(): return hero.global_position.distance_to(keg.global_position) + keg.global_position.distance_to(can.global_position) if is_instance_valid(keg) else 0.0}]
			elif can.state == "powdered":
				if is_instance_valid(carried_supply) and carried_supply.kind == "cannonball":
					return [{"what": "load cannonball", "verb": "use", "at": can, "radius": 2.0,
						"far": func(): return hero.global_position.distance_to(can.global_position)}]
				if is_instance_valid(can.cannon_ball):
					var ball: RigidBody3D = can.cannon_ball
					return [{"what": "carry cannonball", "verb": "take", "at": ball, "radius": 1.6,
						"far": func(): return hero.global_position.distance_to(ball.global_position) + ball.global_position.distance_to(can.global_position) if is_instance_valid(ball) else 0.0}]
			elif can.state == "loaded":
				return [{"what": "man coastal cannon", "verb": "use", "at": can, "radius": 2.0,
					"far": func(): return hero.global_position.distance_to(can.global_position)}]

	# 10. All rival crews down -> pull the Crown Lighthouse Victory Winch to claim Storm Island!
	if rival_crews_wiped >= 3:
		if is_instance_valid(world.beacon_winch):
			var bw: Node3D = world.beacon_winch
			return [{"what": "pull lighthouse victory winch", "verb": "use", "at": bw, "radius": 1.8,
				"far": func(): return hero.global_position.distance_to(bw.global_position) if is_instance_valid(bw) else 0.0}]
		return [{"what": "claim " + crown.name, "verb": "go", "at": crown.center, "radius": 6.0,
			"far": func(): return hero.global_position.distance_to(crown.center)}]

	# 11. Fight remaining rival mariners (prefer safe dry foes; never stalemate on distant stragglers!)
	var foe := nearest_hostile(hero.global_position, true)
	if foe == null:
		foe = nearest_hostile(hero.global_position, false)
		if foe == null:
			return [{"what": "hold " + crown.name, "verb": "go", "at": crown.center, "radius": 5.0,
				"far": func(): return hero.global_position.distance_to(crown.center)}]

	var has_ranged: bool = slots[1] != ""
	if has_ranged and active_slot == 0 and hero.global_position.distance_to(foe.global_position) > 4.5:
		return [{"what": "ready ranged weapon", "verb": "use", "at": hero, "press": "y", "far": func(): return 1.0}]
	var reach := 12.0 if slots[active_slot] != "cutlass" and slots[active_slot] != "" else 2.2
	return [{
		"what": "beat " + foe.member_name,
		"verb": "beat",
		"at": foe,
		"radius": reach,
		"far": func():
			if not is_instance_valid(foe) or foe.eliminated:
				return 0.0
			var dist := maxf(0.0, hero.global_position.distance_to(foe.global_position) - reach)
			return dist + 10.0 * foe.hp + (4.0 if foe.downed else 0.0),
	}]


func _nearest_dry_pickup() -> Node3D:
	var best: Node3D = null
	var best_d := 1e9
	for pk in weapons.pickups:
		if not is_instance_valid(pk) or pk.taken or pk.global_position.y < sea.sea_level + 0.2:
			continue
		var d: float = hero.global_position.distance_to(pk.global_position)
		if d < best_d:
			best_d = d
			best = pk
	return best


func _nearest_dry_salvage() -> Node3D:
	var best: Node3D = null
	var best_d := 1e9
	for sv in world.salvage_piles:
		if not is_instance_valid(sv) or sv.taken or sv.global_position.y < sea.sea_level + 0.2:
			continue
		var d: float = hero.global_position.distance_to(sv.global_position)
		if d < best_d:
			best_d = d
			best = sv
	return best


func _nearest_dry_cannon() -> Node3D:
	var best: Node3D = null
	var best_d := 1e9
	for c in weapons.cannons:
		if not is_instance_valid(c) or c.fired_once or c.global_position.y < sea.sea_level + 0.6:
			continue
		var d: float = hero.global_position.distance_to(c.global_position)
		if d < best_d:
			best_d = d
			best = c
	return best
