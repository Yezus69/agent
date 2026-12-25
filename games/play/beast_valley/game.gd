extends "res://yard/game.gd"
## BEAST VALLEY — Open-valley monster hunt.
## Read tracks, gather herbs & brew potions, ride a horse or grapple across cliffs,
## wield Great Sword / Spear / Bow, spring jaw traps & perched arena boulders,
## break weak spots (Horn, Wing/Sail, Tail), and hunt one house-sized beast across
## its territory, the Old Arena, and its high Cave Nest before three falls or sunset.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")
const Valley := preload("res://play/beast_valley/valley.gd")
const Beast := preload("res://play/beast_valley/beast.gd")
const Props := preload("res://play/beast_valley/props.gd")
const Hud := preload("res://play/beast_valley/hud.gd")

const WEAPONS := [
	{
		"id": "greatsword", "label": "GREAT SWORD", "icon": "sword",
		"model": "medievalweapons/sword_big", "mode": "sword",
		"power": 0.34, "reach": 2.45, "heavy": 2.1, "charge": 0.85,
		"blows": [
			{"play": "attack1", "wind": 0.24, "hit": 0.14, "rest": 0.28, "arc": 145.0, "reach": 1.05, "power": 1.0, "push": 5.0, "lunge": 2.2},
			{"play": "attack2", "wind": 0.22, "hit": 0.14, "rest": 0.28, "arc": 155.0, "reach": 1.1, "power": 1.15, "push": 5.5, "lunge": 2.5},
			{"play": "attack3", "wind": 0.34, "hit": 0.16, "rest": 0.40, "arc": 130.0, "reach": 1.25, "power": 1.75, "push": 8.0, "lunge": 3.8},
		],
	},
	{
		"id": "spear", "label": "HUNTING SPEAR", "icon": "spear",
		"model": "fantasy_weapons_bits/spear_a", "mode": "sword",
		"power": 0.25, "reach": 2.95, "heavy": 1.85, "charge": 0.65,
		"blows": [
			{"play": "attack1", "wind": 0.14, "hit": 0.12, "rest": 0.18, "arc": 85.0, "reach": 1.12, "power": 1.0, "push": 3.0, "lunge": 3.4},
			{"play": "attack2", "wind": 0.13, "hit": 0.12, "rest": 0.18, "arc": 95.0, "reach": 1.15, "power": 1.05, "push": 3.5, "lunge": 3.6},
			{"play": "attack3", "wind": 0.22, "hit": 0.14, "rest": 0.28, "arc": 110.0, "reach": 1.28, "power": 1.5, "push": 6.5, "lunge": 5.2},
		],
	},
	{
		"id": "bow", "label": "HUNTER'S BOW", "icon": "bow",
		"model": "adventurers_2.0/bow_withstring", "mode": "bow",
		"power": 0.24, "reach": 1.4, "heavy": 1.5, "charge": 0.65,
		"shot": 0.28, "shot_speed": 46.0,
	},
]

var valley: Valley
var hero: CharacterBody3D
var cam: Camera3D
var beast: CharacterBody3D
var hud: CanvasLayer
var look_node: Node3D

# World interactables
var tracks := []
var herb_nodes := []
var cauldron: Node3D
var camp_chest: Node3D
var whetstone: Node3D
var horse: Node3D
var traps := []
var boulders := []
var wildlife := []
var loose_props := []
var sunset_noted := false

# Player inventory & state
var weapon_idx := 0
var potions := 1
var herbs := 0
var trap_kits := 1
var tracks_found := 0
var brewed_once := false
var blade_sharp := false
var mounted := false
var grappling := false
var grapple_from := Vector3.ZERO
var grapple_to := Vector3.ZERO
var grapple_t := 0.0
var grapple_dur := 1.4
var bow_quick_cd := 0.0
var trap_cd := 0.0
var prompt_text := ""

# Sunset timer & progress bookkeeping
var time_limit := 480.0
var time_left := 480.0
var sun_base_yaw := 0.8
var _paid := {}
var _stage2_paid := false
var _stage3_paid := false
var _won := false
var _seen := DisplayServer.get_name() != "headless"


func about() -> Dictionary:
	return {
		"title": "Beast Valley",
		"manual": "Track and slay the giant beast stalking the valley before three falls or sunset. Follow its glowing tracks, gather sun-herbs to brew healing potions at camp, ride your horse or zip across cliffside grapple lines, switch between Great Sword, Hunting Spear, and Bow, spring jaw traps and hanging arena boulders, break the beast's horn, wing, and tail weak spots, and pursue it to its cave nest.",
		"buttons": {
			"a": "jump",
			"b": "weapon strike / quick bow shot",
			"x": "use: read track, pick herb, brew potion, mount horse, grapple, drop boulder",
			"y": "drink healing potion (or brew from 2 herbs)",
			"l": "lock on to the beast",
			"r": "dodge roll (tap) / sprint (hold)",
			"zl": "guard / aim bow",
			"zr": "heavy strike / charged bow shot",
			"right": "switch weapon (great sword, spear, bow)",
			"down": "place jaw trap",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 7,
	}


func build(r: RandomNumberGenerator) -> void:
	# 1. Build a brand-new procedural valley every seed
	valley = Valley.new()
	valley.name = "Valley"
	add_child(valley)
	valley.build_valley(r, self)

	# 2. Atmospheric lighting, sky, shadows & weather matching biome
	var light_pick: String = valley.biome.lights[r.randi() % valley.biome.lights.size()]
	var weather_pick: String = valley.biome.weather[r.randi() % valley.biome.weather.size()]
	sun_base_yaw = r.randf() * TAU
	look_node = Look.dress(self, r, {
		"where": "outdoors",
		"light": light_pick,
		"weather": weather_pick,
		"style": valley.biome.style,
		"side": rad_to_deg(sun_base_yaw),
		"size": 120.0,
		"fog": 0.85,
	})

	# 3. Spawn the Hunter at Camp
	var hunter_model := "ultimatemodularcharacters/adventurer" if r.randf() < 0.5 else "ultimatemodularwomen/adventurer"
	hero = Hero.new("adventurer", {
		"model": hunter_model,
		"tall": 1.72,
		"run": 6.2,
		"sprint": 8.4,
		"stamina": 5.5,
		"jump": 1.55,
		"roll": 4.0,
		"roll_time": 0.48,
		"roll_safe": 0.30,
		"lock": 28.0,
		"weapon": "sword",
		"holds": {"right": WEAPONS[0].model, "left": ""},
		"power": 0.34,
		"reach": 2.45,
		"heavy": 2.1,
		"charge": 0.85,
		"block": true,
		"shield": 0.82,
		"glide": 0.0,
		"carry": false,
		"fall_safe": 9.0,
		"lives": 3,
		"dead": 1.4,
		"mercy": 0.85,
	})
	hero.position = valley.camp_pos + Vector3(0, 0.15, 0)
	hero.rotation.y = valley.camp_yaw
	hero.checkpoint = hero.position
	hero.checkpoint_face = valley.camp_yaw
	add_child(hero)
	hero.pad.uses = ["a", "b", "x", "y", "l", "r", "zl", "zr", "right", "down"]
	hero.died.connect(_on_hero_died)
	hero.returned.connect(_on_hero_returned)

	# 4. Third-person camera with generous framing for giant beasts
	cam = Cam.new(hero, {"kind": "behind", "distance": 5.6, "height": 0.55, "tilt": -0.22, "fov": 68.0})
	add_child(cam)

	# Equip starting Great Sword
	_equip_weapon(0, false)

	# 5. Spawn the House-Sized Apex Beast in its Hunting Ground
	var species_idx := r.randi_range(0, Beast.SPECIES.size() - 1)
	beast = Beast.new()
	beast.setup(species_idx, valley.hunt_pos, valley.land, valley.arena_pillars, hero)
	add_child(beast)
	beast.stage_retreat.connect(_on_beast_retreat)
	beast.part_broken.connect(_on_part_broken)
	beast.roared.connect(_on_beast_roar)
	beast.slain.connect(_on_beast_slain)

	# 6. Spawn Tracks, Sun-Herbs, Camp Cauldron, Hunter's Horse, Jaw Traps, Arena Trap Boulders, Wildlife
	for i in valley.track_spots.size():
		var ts := Props.TrackSpot.new(i, valley.track_spots[i])
		add_child(ts)
		tracks.append(ts)

	for i in valley.herb_spots.size():
		var hn := Props.HerbNode.new(valley.herb_spots[i], i)
		add_child(hn)
		herb_nodes.append(hn)

	cauldron = Props.CampCauldron.new(valley.cauldron_pos)
	add_child(cauldron)

	camp_chest = Props.SupplyChest.new(valley.chest_pos, valley.camp_yaw + PI * 0.5)
	add_child(camp_chest)

	whetstone = Props.CampWhetstone.new(valley.whetstone_pos, valley.camp_yaw - 0.6)
	add_child(whetstone)

	horse = Props.HorseMount.new(valley.horse_pos, valley.camp_yaw, valley.biome.id == "frost")
	add_child(horse)

	for i in valley.trap_spots.size():
		var jt := Props.JawTrap.new(valley.trap_spots[i], i == 0)
		add_child(jt)
		traps.append(jt)

	for cfg in valley.arena_boulders:
		var tb := Props.TrapBoulder.new(cfg, beast)
		add_child(tb)
		boulders.append(tb)

	for ls in valley.loose_spawns:
		var lp := Props.LooseProp.new(ls.kind, ls.pos, ls.yaw)
		add_child(lp)
		loose_props.append(lp)

	for ws in valley.wildlife_spawns:
		var wl := Props.Wildlife.new(ws.kind, ws.pos, valley.land, hero, beast)
		add_child(wl)
		wildlife.append(wl)
	for wl in wildlife:
		wl.all_wildlife = wildlife

	# 7. Sunset time limit scaled by difficulty
	time_limit = lerpf(480.0, 360.0, Yard.hard)
	time_left = time_limit

	# 8. HUD
	hud = Hud.new()
	hud.game = self
	add_child(hud)
	hud.show_toast("HUNT: " + beast.spec.title.to_upper(), Color(1.0, 0.88, 0.42), 3.0)


# ---- Main Loop -----------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	if _won or Yard.ended != 0 or not is_instance_valid(hero):
		return
	# Guard against kit/hero.gd _step_up() zero-normal edge case (prevents 0.0 / ground_normal.y NaN!)
	if hero.ground_normal.y < 0.25:
		hero.ground_normal = Vector3.UP

	# 1. Advance the setting sun!
	time_left = maxf(0.0, time_left - d)
	if not sunset_noted and time_left < time_limit * 0.35:
		sunset_noted = true
		Yard.did("night falls")
		hud.show_toast("THE SUN SINKS — NIGHT APPROACHES!", Color(1.0, 0.55, 0.22), 2.8)
	_update_sun()
	if time_left <= 0.0:
		hud.show_toast("THE SUN HAS SET — HUNT FAILED", Color(1.0, 0.3, 0.2), 4.0)
		Yard.over(false, "the sun set")
		return

	# 2. Grapple zip movement
	if grappling:
		_step_grapple(d)
		return

	# 3. Horse riding sync
	if mounted:
		_step_horse(d)

	# 4. Weapon switching [d_right], Trap placement [d_down], Potion [y], Quick Bow [b]
	bow_quick_cd = maxf(0.0, bow_quick_cd - d)
	trap_cd = maxf(0.0, trap_cd - d)
	if hero.mode != "dead":
		if Input.is_action_just_pressed("d_right"):
			_equip_weapon((weapon_idx + 1) % WEAPONS.size(), true)
		if Input.is_action_just_pressed("y"):
			_use_potion()
		if Input.is_action_just_pressed("d_down"):
			_place_trap()
		# Quick snap-shot with Bow on [b] (in addition to [zr] charged draw!)
		if WEAPONS[weapon_idx].mode == "bow" and Input.is_action_just_pressed("b") and bow_quick_cd <= 0.0:
			if mounted:
				_dismount_horse()
			bow_quick_cd = 0.58
			Yard.did("shoot")
			hero.fight._loose(WEAPONS[weapon_idx].shot_speed * 0.88, WEAPONS[weapon_idx].shot * 0.80, 6.5)
		# Dismount smoothly if striking while on horse
		if mounted and (Input.is_action_just_pressed("b") or Input.is_action_just_pressed("zr")):
			_dismount_horse()

	# 5. Context interaction [x] & prompt computation (skip HUD-only prompt formatting when headless!)
	var x_pressed: bool = Input.is_action_just_pressed("x") and hero.mode != "dead"
	if x_pressed or _seen:
		_check_interact(x_pressed)

	# 6. Check armed Jaw Traps against the Beast (grounded only — never snap mid-air during leap!)
	for tr in traps:
		if is_instance_valid(tr) and tr.arm_delay > 0.0:
			tr.arm_delay = maxf(0.0, tr.arm_delay - d)
	if is_instance_valid(beast) and not beast.dead and not beast.is_retreating() and not (beast.mode == "hit" and beast.atk == "leap"):
		for tr in traps:
			if is_instance_valid(tr) and tr.armed and not tr.sprung and tr.arm_delay <= 0.0:
				if absf(beast.global_position.y - tr.global_position.y) > 1.8:
					continue
				var dist := Vector2(beast.global_position.x - tr.global_position.x, beast.global_position.z - tr.global_position.z).length()
				if dist < 3.4:
					tr.snap()
					beast.trap_hit(tr.global_position)
					hud.show_toast("BEAST CAUGHT IN JAW TRAP!", Color(1.0, 0.78, 0.25), 2.5)
					break

	# 7. Auto-award Stage 1 tracking share if hunter discovered & engaged the Beast directly
	if is_instance_valid(beast) and beast.engaged and tracks_found < 3:
		for i in tracks.size():
			if not tracks[i].examined:
				tracks[i].mark_done()
				_award("track_%d" % i, 0.05, "spotted the beast directly")
		tracks_found = 3


func _equip_weapon(idx: int, announce: bool) -> void:
	weapon_idx = idx
	var w: Dictionary = WEAPONS[idx]
	hero.fight.stop()
	var sharp_k := 1.15 if blade_sharp else 1.0
	if w.mode == "bow":
		hero.s.weapon = ""
		hero.s.shoot = "bow"
		hero.s.block = false
		hero.s.charge = w.charge
		hero.s.shot = w.shot * sharp_k
		hero.s.shot_speed = w.shot_speed
		hero.fight.blows = []
		hero.s.holds = {"right": "", "left": w.model}
		hero.look.dress()
	else:
		hero.s.weapon = "sword"
		hero.s.shoot = ""
		hero.s.block = true
		hero.s.power = w.power * sharp_k
		hero.s.reach = w.reach
		hero.s.heavy = w.heavy
		hero.s.charge = w.charge
		hero.fight.blows = w.blows.duplicate(true)
		hero.s.holds = {"right": w.model, "left": ""}
		hero.look.dress()
	if announce and is_instance_valid(hud):
		hud.show_toast("EQUIPPED " + w.label, Color(0.95, 0.88, 0.62), 1.4)


func _use_potion() -> void:
	# Field-brewing unlocks after first Camp Cauldron brew (encouraging returning to camp early!)
	if brewed_once and potions <= 0 and herbs >= 2:
		herbs -= 2
		potions += 1
		Yard.did("craft")
		hud.show_toast("BREWED FIELD POTION!", Color(0.42, 0.96, 0.55), 1.8)
	if potions > 0 and Yard.health < 0.85:
		potions -= 1
		if is_instance_valid(beast) and beast.engaged and hero.global_position.distance_to(beast.global_position) < 28.0:
			Yard.did("heal in danger")
		hero.heal(0.48, "drank hunter's potion")
		hero.wind = 1.0
		if _seen:
			Marks.burst(self, hero.global_position + Vector3(0, 1.1, 0), "magic", 1.1, Color(0.32, 0.96, 0.45))
			Look.blink(hero, Color(0.35, 1.0, 0.5), 0.25)
		hud.show_toast("POTION HEALED (+48% HP)", Color(0.4, 0.98, 0.55), 1.6)


func _place_trap() -> void:
	if trap_kits <= 0 or trap_cd > 0.0 or mounted or hero.mode != "ground":
		return
	trap_kits -= 1
	trap_cd = 10.0
	var at: Vector3 = hero.global_position + hero.forward() * 1.6
	at.y = valley.land.y(at.x, at.z)
	var jt := Props.JawTrap.new(at, true)
	jt.arm_delay = 0.85
	add_child(jt)
	traps.append(jt)
	hud.show_toast("ARMED JAW TRAP!", Color(1.0, 0.76, 0.28), 1.8)


func _mount_horse() -> void:
	if mounted or not is_instance_valid(horse):
		return
	mounted = true
	horse.mounted = true
	Yard.did("ride")
	hero.s.run = 11.4
	hero.s.sprint = 13.8
	hero.s.jump = 2.0
	hero.s.turn = 6.5
	hero.global_position = horse.global_position
	hero.face = horse.face
	if _seen and hero.look and hero.look.model:
		hero.look.model.position.y = 0.56
		Lib.play(hero.look.model, "sit", 0.12)
	hud.show_toast("MOUNTED HORSE", Color(0.96, 0.84, 0.48), 1.4)


func _dismount_horse() -> void:
	if not mounted:
		return
	mounted = false
	horse.mounted = false
	hero.s.run = 6.2
	hero.s.sprint = 8.4
	hero.s.jump = 1.55
	hero.s.turn = 11.0
	if _seen and hero.look and hero.look.model:
		hero.look.model.position.y = 0.0
	horse.global_position = hero.global_position - hero.forward() * 1.2
	horse.global_position.y = valley.land.y(horse.global_position.x, horse.global_position.z)
	horse.update_anim(0.0, false)


func _step_horse(d: float) -> void:
	if not is_instance_valid(horse):
		return
	horse.global_position = hero.global_position
	horse.face = hero.face
	horse.rotation.y = hero.face
	var spd := Vector2(hero.velocity.x, hero.velocity.z).length()
	horse.update_anim(spd, hero.mode == "air")
	if _seen and hero.look and hero.look.model:
		hero.look.model.position.y = 0.56
		Lib.play(hero.look.model, "sit", 0.1)
	if _seen and spd > 6.5 and Engine.get_physics_frames() % 8 == 0:
		Marks.burst(self, hero.global_position + Vector3(0, 0.1, 0), "dust", 0.55)


func _start_grapple(a: Vector3, b: Vector3) -> void:
	if mounted:
		_dismount_horse()
	grappling = true
	grapple_from = a + Vector3(0, 1.4, 0)
	grapple_to = b + Vector3(0, 0.6, 0)
	grapple_t = 0.0
	grapple_dur = clampf(a.distance_to(b) / 22.0, 0.9, 2.2)
	hero.stop(true)
	Yard.did("ride")
	Yard.did("short cut")
	Yard.did("choose the way")
	if _seen:
		Marks.burst(self, grapple_from + Vector3(0, 1.0, 0), "sparks", 1.1)
	hud.show_toast("GRAPPLING ACROSS!", Color(1.0, 0.86, 0.35), 1.4)


func _step_grapple(d: float) -> void:
	grapple_t += d
	var u := clampf(grapple_t / grapple_dur, 0.0, 1.0)
	var pos := grapple_from.lerp(grapple_to, u)
	pos.y += sin(PI * u) * 2.8
	hero.global_position = pos
	var dir := grapple_to - grapple_from
	hero.face = atan2(-dir.x, -dir.z)
	hero.rotation.y = hero.face
	if u >= 1.0:
		grappling = false
		hero.stop(false)
		hero.put(grapple_to + Vector3(0, 0.2, 0), hero.face)


func _check_interact(pressed: bool) -> void:
	prompt_text = ""
	var p := hero.global_position

	# 1. Examine Beast Tracks
	for ts in tracks:
		if not ts.examined and p.distance_to(ts.global_position) < 3.6:
			prompt_text = "[X] Read Beast Tracks"
			if pressed:
				ts.mark_done()
				tracks_found += 1
				_award("track_%d" % ts.index, 0.05, "read beast track %d" % (ts.index + 1))
				if tracks_found >= 3:
					hud.show_toast("BEAST LOCATED: " + beast.spec.title.to_upper() + "!", Color(1.0, 0.72, 0.25), 3.0)
				else:
					hud.show_toast("TRACK FOUND (%d/3) — FOLLOW THE TRAIL" % tracks_found, Color(1.0, 0.88, 0.38), 2.2)
			return

	# 2. Pick Sun-Herb
	for hn in herb_nodes:
		if not hn.picked and p.distance_to(hn.global_position) < 3.1:
			prompt_text = "[X] Pick Sun-Herb"
			if pressed:
				hn.pick()
				herbs += 1
				Yard.treat("picked sun herb")
				hud.show_toast("SUN-HERB PICKED (%d)" % herbs, Color(0.45, 0.96, 0.52), 1.6)
			return

	# 3. Camp Brewing Cauldron (2-step simmer & collect so player can prep while potion brews!)
	if is_instance_valid(cauldron) and p.distance_to(cauldron.global_position) < 3.0:
		if cauldron.state == "ready":
			prompt_text = "[X] Pour Brewed Elixirs (+2 Potions)"
			if pressed:
				cauldron.collect()
				potions += 2
				brewed_once = true
				_award("brew", 0.05, "brewed hunter's potion at camp")
				hud.show_toast("ELIXIRS READY! (+2 POTIONS)", Color(0.4, 0.98, 0.52), 2.2)
		elif cauldron.state == "brewing":
			var left_s := maxf(0.0, cauldron.brew_dur - cauldron.brew_t)
			prompt_text = "Simmering Elixir (%.1fs) — Check Supply Chest!" % left_s
		elif herbs >= 3:
			prompt_text = "[X] Simmer 3 Sun-Herbs in Cauldron"
			if pressed:
				herbs -= 3
				cauldron.start_brew()
				Yard.did("come back with it")
				hud.show_toast("BREWING ELIXIR... OPEN SUPPLY CHEST!", Color(0.45, 0.96, 0.55), 2.4)
		else:
			prompt_text = "Camp Cauldron (Bring 3 Herbs to Brew)"
		return

	# 3b. Camp Supply Chest (gives +2 Jaw Trap Kits while cauldron simmers!)
	if is_instance_valid(camp_chest) and not camp_chest.opened and p.distance_to(camp_chest.global_position) < 3.0:
		prompt_text = "[X] Open Hunter's Supply Chest"
		if pressed:
			camp_chest.open_chest()
			trap_kits += 2
			Yard.treat("opened camp supply chest")
			hud.show_toast("SUPPLY CHEST: +2 IRON JAW TRAPS!", Color(1.0, 0.86, 0.32), 2.2)
		return

	# 3c. Camp Whetstone Grindstone (hone weapon sharpness while cauldron simmers!)
	if is_instance_valid(whetstone) and not whetstone.used and p.distance_to(whetstone.global_position) < 3.0:
		prompt_text = "[X] Hone Blade on Whetstone (+15% Sharpness)"
		if pressed:
			whetstone.sharpen()
			blade_sharp = true
			_equip_weapon(weapon_idx, false)
			Yard.treat("honed weapon at camp whetstone")
			hud.show_toast("BLADE HONED! (+15% SHARPNESS)", Color(1.0, 0.88, 0.32), 2.2)
		return

	# 4. Drop Perched Trap Boulder Winch
	for tb in boulders:
		if tb.state == "ready" and p.distance_to(tb.winch_pos) < 3.0:
			prompt_text = "[X] Release Hanging Boulder!"
			if pressed:
				tb.release()
				hud.show_toast("BOULDER RELEASED!", Color(1.0, 0.65, 0.22), 2.0)
			return

	# 5. Arm Un-Armed Jaw Trap
	for tr in traps:
		if is_instance_valid(tr) and not tr.armed and not tr.sprung and p.distance_to(tr.global_position) < 2.8:
			prompt_text = "[X] Arm Iron Jaw Trap"
			if pressed:
				tr.arm()
				hud.show_toast("JAW TRAP ARMED!", Color(1.0, 0.78, 0.28), 1.8)
			return

	# 6. Grapple Anchor Lines
	for gp in valley.grapple_pairs:
		if p.distance_to(gp.a) < 3.4:
			prompt_text = "[X] Grapple Across Valley"
			if pressed:
				_start_grapple(gp.a, gp.b)
			return
		if p.distance_to(gp.b) < 3.4:
			prompt_text = "[X] Grapple Back"
			if pressed:
				_start_grapple(gp.b, gp.a)
			return

	# 7. Mount / Dismount Horse
	if mounted:
		prompt_text = "[X] Dismount Horse"
		if pressed:
			_dismount_horse()
		return
	elif is_instance_valid(horse) and p.distance_to(horse.global_position) < 3.4:
		prompt_text = "[X] Mount Horse"
		if pressed:
			_mount_horse()
		return


# ---- Signals & Milestones ------------------------------------------------------------------------------------------
func _award(key: String, share: float, why: String) -> void:
	if _paid.has(key):
		return
	_paid[key] = true
	Yard.gain(share, why)


func _on_beast_retreat(dest: String) -> void:
	if dest == "arena":
		if not _stage2_paid:
			_stage2_paid = true
			_award("stage2", 0.20, "drove the beast from its hunting ground")
		beast.begin_retreat("arena", valley.trail_to_arena)
		var how := "FLIES" if beast.spec.flies_retreat else "LIMPS"
		hud.show_toast("THE BEAST %s TO THE OLD ARENA!" % how, Color(1.0, 0.72, 0.28), 3.4)
	elif dest == "nest":
		if not _stage3_paid:
			_stage3_paid = true
			_award("stage3", 0.25, "drove the beast to its cave nest")
		beast.begin_retreat("nest", valley.trail_to_nest)
		var how := "FLIES" if beast.spec.flies_retreat else "LIMPS"
		hud.show_toast("WOUNDED BEAST %s TO ITS CAVE NEST!" % how, Color(1.0, 0.52, 0.22), 3.6)


func _on_part_broken(part_label: String) -> void:
	hud.show_toast("%s BROKEN! BEAST STAGGERED!" % part_label, Color(1.0, 0.85, 0.2), 2.8)


func _on_beast_roar(at: Vector3) -> void:
	for wl in wildlife:
		if is_instance_valid(wl) and not wl.dead and wl.global_position.distance_to(at) < 36.0:
			wl.scare(at)


func _on_beast_slain() -> void:
	if _won:
		return
	_won = true
	# Guarantee exact 1.00 total progress even if optional prep was skipped by a direct kill
	for i in 3:
		_award("track_%d" % i, 0.05, "hunt completed")
	_award("brew", 0.05, "hunt completed")
	if not _stage2_paid:
		_stage2_paid = true
		_award("stage2", 0.20, "beast overcome")
	if not _stage3_paid:
		_stage3_paid = true
		_award("stage3", 0.25, "beast overcome")
	_award("slay", 0.35, "slayed " + beast.spec.title)
	Yard.did("in time")
	Yard.did("down a foe")
	hud.show_toast("VICTORY! " + beast.spec.title.to_upper() + " SLAIN!", Color(1.0, 0.92, 0.38), 6.0)
	Yard.over(true, "slayed " + beast.spec.title)


func _on_hero_died(_why: String) -> void:
	if mounted:
		_dismount_horse()
	grappling = false
	if Yard.deaths < 3:
		hud.show_toast("FALL %d/3 — CARRIED BACK TO CAMP" % Yard.deaths, Color(1.0, 0.32, 0.24), 3.0)
	else:
		hud.show_toast("THREE FALLS — HUNT FAILED", Color(1.0, 0.22, 0.18), 5.0)


func _on_hero_returned() -> void:
	# Emergency camp ration if completely out of potions after a fall
	if potions == 0:
		potions = 1
	# Bring horse safely back near camp if left far away
	if is_instance_valid(horse) and not mounted:
		horse.global_position = valley.horse_pos


func _update_sun() -> void:
	if not _seen or not is_instance_valid(look_node) or not is_instance_valid(look_node.sun):
		return
	# Descend sun smoothly from high day (44 deg) -> golden hour (14 deg) -> horizon sunset (3 deg)
	var u := 1.0 - clampf(time_left / maxf(time_limit, 1.0), 0.0, 1.0)
	var elev := deg_to_rad(lerpf(44.0, 3.5, u))
	var az := sun_base_yaw + u * 1.1
	var sun_way := Vector3(sin(az) * cos(elev), sin(elev), -cos(az) * cos(elev)).normalized()
	if look_node.sky:
		look_node.sky.set_shader_parameter("sun_way", sun_way)
		if u > 0.55:
			var s := smoothstep(0.55, 1.0, u)
			look_node.sky.set_shader_parameter("side", Color("#c4dcee").lerp(Color("#ff6a30"), s))
			look_node.sky.set_shader_parameter("top", Color("#2a68bf").lerp(Color("#2a1e4a"), s))
			look_node.sky.set_shader_parameter("sun_color", Color("#ffe8c8").lerp(Color("#ff5a22"), s))
	var light_elev := maxf(elev, deg_to_rad(14.0))
	var light_dir := -Vector3(sin(az) * cos(light_elev), sin(light_elev), -cos(az) * cos(light_elev)).normalized()
	look_node.sun.basis = Basis.looking_at(light_dir, Vector3.UP)
	look_node.sun.light_color = Color("#fff0d4").lerp(Color("#ff6c30"), smoothstep(0.5, 1.0, u))
	look_node.sun.light_energy = lerpf(2.2, 1.35, smoothstep(0.65, 1.0, u))


# ---- HUD Helpers ---------------------------------------------------------------------------------------------------
func objective_label() -> String:
	if _won:
		return "BEAST SLAIN — HUNT COMPLETE"
	if not brewed_once and not beast.engaged:
		if is_instance_valid(cauldron) and cauldron.state == "ready":
			return "COLLECT ELIXIR AT CAMP [X]"
		if is_instance_valid(cauldron) and cauldron.state == "brewing":
			return "ELIXIR SIMMERING — OPEN CHEST"
		if herbs < 3:
			return "GATHER SUN-HERBS (%d/3)" % herbs
		return "RETURN TO CAMP CAULDRON [X]"
	if tracks_found < 3:
		return "FOLLOW BEAST TRACKS (%d/3)" % tracks_found
	if beast.stage == 0:
		return "HUNT " + beast.spec.title.to_upper()
	if beast.stage == 1:
		return "FOLLOW TO THE OLD ARENA"
	return "FINISH IT IN THE CAVE NEST"


func compass_target() -> Vector3:
	var w := wants()
	if w.size() > 0:
		var at = w[0].get("at")
		if at is Node3D and is_instance_valid(at):
			return at.global_position
		elif at is Vector3:
			return at
	return beast.global_position if is_instance_valid(beast) else valley.camp_pos


# ---- Teacher Truth: wants() ----------------------------------------------------------------------------------------
func wants() -> Array:
	if _won or not is_instance_valid(hero) or not is_instance_valid(beast) or beast.dead:
		return []

	var p := hero.global_position

	# 1. Drink a healing potion immediately if hurt and carrying one!
	if Yard.health < 0.52 and (potions > 0 or (brewed_once and herbs >= 2)):
		return [{
			"what": "drink potion",
			"verb": "heal",
			"at": p,
			"radius": 0.5,
			"press": "y",
			"far": func(): return (1.0 - Yard.health) * 14.0,
		}]

	# 2. Early Prep & Return-to-Camp Cooking Loop (Stage 1):
	# Pick Herb 0 & Herb 1 -> return to Camp Cauldron -> put in pot to simmer -> open Camp Supply Chest while it cooks -> pour Elixir!
	if not brewed_once and (not beast.engaged or cauldron.state != "idle"):
		if is_instance_valid(cauldron) and cauldron.state == "ready":
			var w_r := {"what": "collect brewed elixir", "verb": "take", "at": cauldron, "radius": 1.8}
			if p.distance_to(cauldron.global_position) < 2.8:
				w_r["press"] = "x"
			return [w_r]
		if is_instance_valid(cauldron) and cauldron.state == "brewing":
			if is_instance_valid(camp_chest) and not camp_chest.opened:
				var w_ch := {"what": "open supply chest", "verb": "open", "at": camp_chest, "radius": 1.8}
				if p.distance_to(camp_chest.global_position) < 2.8:
					w_ch["press"] = "x"
				return [w_ch]
			if is_instance_valid(whetstone) and not whetstone.used:
				var w_wh := {"what": "hone blade at whetstone", "verb": "use", "at": whetstone, "radius": 1.8}
				if p.distance_to(whetstone.global_position) < 2.8:
					w_wh["press"] = "x"
				return [w_wh]
			return [{
				"what": "wait for elixir",
				"verb": "use",
				"at": cauldron,
				"radius": 2.0,
				"far": func(): return maxf(0.0, cauldron.brew_dur - cauldron.brew_t) * 3.0 + maxf(0.0, hero.global_position.distance_to(cauldron.global_position) - 2.0),
			}]
		if herbs < 3:
			for idx in mini(3, herb_nodes.size()):
				var hn = herb_nodes[idx]
				if not hn.picked:
					var w_h := {
						"what": "sun herb %d" % idx,
						"verb": "take",
						"at": hn,
						"radius": 1.8,
					}
					if p.distance_to(hn.global_position) < 3.0:
						w_h["press"] = "x"
					return [w_h]
		elif is_instance_valid(cauldron):
			var w_c := {
				"what": "simmer herbs at camp",
				"verb": "use",
				"at": cauldron,
				"radius": 1.8,
			}
			if p.distance_to(cauldron.global_position) < 2.8:
				w_c["press"] = "x"
			return [w_c]

	# Mount the Camp Horse right after camp prep (or after carting back to camp!) when heading far across the valley!
	var far_goal: Vector3 = beast.global_position if not beast.is_retreating() else (valley.arena_pos if beast.retreat_dest == "arena" else valley.nest_pos)
	if brewed_once and not mounted and is_instance_valid(horse) and p.distance_to(horse.global_position) < 14.0 and ((tracks_found < 3 and not beast.engaged) or p.distance_to(far_goal) > 28.0):
		var w_ho := {"what": "mount hunter horse", "verb": "ride", "at": horse, "radius": 2.2}
		if p.distance_to(horse.global_position) < 3.2:
			w_ho["press"] = "x"
		return [w_ho]

	# Read the 3 Beast Tracks along the trail to the Hunting Ground
	if tracks_found < 3 and not beast.engaged:
		for ts in tracks:
			if not ts.examined:
				var w_t := {
					"what": "beast track %d" % ts.index,
					"verb": "use",
					"at": ts,
					"radius": 1.8,
				}
				if p.distance_to(ts.global_position) < 3.0:
					w_t["press"] = "x"
				return [w_t]

	# 3. Opportunistic Arena Trap Boulder when Beast is right under a ready boulder!
	if beast.stage == 1 and not beast.is_retreating():
		for i in boulders.size():
			var tb = boulders[i]
			if tb.state == "ready":
				var b_under := Vector2(beast.global_position.x - tb.drop_pos.x, beast.global_position.z - tb.drop_pos.z).length()
				if b_under < 8.0 and p.distance_to(tb.winch_pos) < 18.0:
					var w_b := {
						"what": "boulder winch %d" % i,
						"verb": "use",
						"at": tb.winch_pos,
						"radius": 2.0,
					}
					if p.distance_to(tb.winch_pos) < 2.9:
						w_b["press"] = "x"
					return [w_b]

	# 4. Hunt & Slay the House-Sized Beast!
	# If Beast is mid-retreat, pursue its destination smoothly
	var goal_pt: Vector3 = beast.global_position
	if beast.is_retreating():
		goal_pt = valley.arena_pos if beast.retreat_dest == "arena" else valley.nest_pos

	# Smart Grapple helper: if standing right next to a Grapple Anchor whose far end is much closer to our goal, tap [X] to zip across!
	if not grappling:
		for gp in valley.grapple_pairs:
			if p.distance_to(gp.a) < 3.3 and gp.b.distance_to(goal_pt) + 10.0 < p.distance_to(goal_pt):
				return [{
					"what": "grapple across valley",
					"verb": "ride",
					"at": gp.a,
					"radius": 2.0,
					"press": "x",
				}]
			if p.distance_to(gp.b) < 3.3 and gp.a.distance_to(goal_pt) + 10.0 < p.distance_to(goal_pt):
				return [{
					"what": "grapple across valley",
					"verb": "ride",
					"at": gp.b,
					"radius": 2.0,
					"press": "x",
				}]

	if beast.is_retreating():
		return [{
			"what": "follow beast to " + beast.retreat_dest,
			"verb": "go",
			"at": goal_pt,
			"radius": 4.0,
		}]

	# Active combat with Beast: smooth monotonic distance + remaining HP!
	var strike_r := 3.8
	var stage_name: String = ["hunt beast", "fight beast in arena", "slay beast in nest"][mini(beast.stage, 2)]
	return [{
		"what": stage_name,
		"verb": "fight",
		"at": beast,
		"radius": strike_r,
		"far": func():
			if not is_instance_valid(beast) or beast.dead:
				return 0.0
			var dist := maxf(0.0, hero.global_position.distance_to(beast.global_position) - strike_r)
			return dist + beast.hp * 0.25,
	}]
