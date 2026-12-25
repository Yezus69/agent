extends "res://yard/game.gd"
## MOSS WARDENS — A wide, warm 3D woodland adventure.
## Awaken the Mother-Oak Shrine across four freshly arranged woodland countries, win the Fern-Wing Cloak,
## solve Elder Croak's riddle, race Bracken the Hare, brew Golden Sun-Broth at the Warden's Hearth,
## raise the Root-Bridge, and cleanse Brambleback, the Moss-Crowned Colossus.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")
const World := preload("res://play/moss_wardens/world.gd")
const Countries := preload("res://play/moss_wardens/countries.gd")
const Riddles := preload("res://play/moss_wardens/riddles.gd")

const HERO_OPTS := {
	"tall": 1.5,
	"run": 6.4,
	"sprint": 8.4,
	"stamina": 5.5,
	"jump": 1.8,
	"jumps": 2,
	"air": 0.78,
	"ledge": true,
	"climb": 2.6,
	"swim": 3.4,
	"breath": 14.0,
	"glide": 0.0,  # unlocked mid-adventure by claiming the Fern-Wing Cloak!
	"stomp": 1.0,
	"carry": true,
	"push": 95.0,
	"weapon": "sword",
	"power": 0.25,
	"reach": 1.75,
	"heavy": 2.0,
	"charge": 0.65,
	"block": true,
	"parry": 0.18,
	"roll": 3.6,
	"lock": 16.0,
	"crouch": true,
	"fall_safe": 11.0,
	"bottom": -12.0,
	"bottom_costs": 0.35,
	"dead": 1.1,
	"holds": {"right": "adventurers_1.0/sword_1handed", "left": "adventurers_1.0/shield_round_color"},
}

var hero: CharacterBody3D
var cam: Camera3D
var hud: CanvasLayer
var w := {}
var canopy := {}
var weir := {}
var track := {}
var ruins := {}
var summit := {}
var riddle := {}
var all_foes := []

# Progression flags
var need_seeds := 3
var seeds_got := 0
var seed_share := 0.16
var has_cloak := false
var croak_solved := false
var hearth_lit := false
var broth_brewed := false
var broth_served := false
var bridge_raised := false
var boss_down := false
var won := false
var spring_dew: Node3D
var broth_item: Node3D

# Dynamic event states
var race_active := false
var race_won := false
var race_gate := 0
var race_cool := 0.0

var wisp_active := false
var wisp_won := false
var wisp_left := 0.0
var wisp_cool := 0.0

var did_choose_way := false
var did_come_back := false
var did_dive := false
var did_narrow := false
var did_lift := false
var did_glide_ring := false
var did_hidden := false

var deed_order := []
var active_deed := ""
var ticks := 0
var last_goal := ""
var _treated_picks := {}


func about() -> Dictionary:
	return {
		"title": "Moss Wardens",
		"manual": "You are Bramble, a young Moss Warden in the Hollow of the Five Roots. Explore four sunlit woodland countries, gather Light-Seeds, win the Fern-Wing Cloak to glide, answer Elder Croak's riddle, race Bracken the Hare, and bring the Sun-Cap Mushroom and Spring Dew-Flask back to brew Golden Sun-Broth at the Warden's Hearth. Serve the broth to raise the Root-Bridge, then climb to the Moss-Crown Summit and cleanse Brambleback, the Moss-Crowned Colossus! Move with the left stick, turn the view with the right stick, jump/double-jump/glide with A, swing your sword with B, heavy cleave with ZR, use/talk/carry/light with X, block/parry/dive with ZL, roll or sprint with R, and lock on with L.",
		"buttons": {
			"a": "jump; double jump; hold in air to glide once Fern-Wing Cloak is won",
			"b": "swing sword; throw carried item",
			"x": "use, talk, pick up, put down, light fire",
			"r": "dodge roll; hold to sprint",
			"zl": "raise shield / parry; crouch; dive underwater",
			"zr": "heavy strike",
			"l": "lock on to a foe",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 7,
	}


func build(r: RandomNumberGenerator) -> void:
	need_seeds = 4 if Yard.hard < 0.45 else 5
	seed_share = 0.48 / float(need_seeds)
	riddle = Riddles.pick(r)

	w = World.build_valley(self, r)
	canopy = Countries.build_canopy(self, w, r)
	weir = Countries.build_weir(self, w, r, _talk_croak)
	track = Countries.build_track(self, w, r)
	ruins = Countries.build_ruins(self, w, r)
	summit = Countries.build_summit(self, w)
	World.dress_forest(self, w, r)

	all_foes = canopy.foes + weir.foes + ruins.foes
	for f in all_foes:
		f.process_mode = Node.PROCESS_MODE_DISABLED
	summit.boss.process_mode = Node.PROCESS_MODE_DISABLED
	track.bracken.process_mode = Node.PROCESS_MODE_DISABLED

	var h_cfg := HERO_OPTS.duplicate(true)
	h_cfg.model = w.mood.hero
	h_cfg.lives = 5 if Yard.hard < 0.35 else (4 if Yard.hard < 0.7 else 3)
	hero = Hero.new("adventurer", h_cfg)
	hero.position = w.spawn_pos
	hero.face = w.spawn_yaw
	hero.checkpoint = w.spawn_pos
	hero.checkpoint_face = w.spawn_yaw
	add_child(hero)

	cam = Cam.new(hero, {"kind": "behind", "distance": 5.4, "height": 1.9, "fov": 64.0})
	add_child(cam)
	cam.snap()

	hud = Hud.new(w.mood.hud, {
		"hearts": 5,
		"bag": [["seed", need_seeds], "coin"],
		"keys": true,
		"map": true,
		"map_metres": 22.0,
		"compass": true,
		"at": {"goal": "tc"},
	})
	add_child(hud)
	hud.count("seed", 0, need_seeds)
	hud.lives(h_cfg.lives)
	hud.title("Moss Wardens", w.mood.name + "  •  Awaken the Mother-Oak", "Press START or A")

	_wire_signals()

	var orders := [
		["canopy", "weir_riddle", "pond_dive", "mill_loft", "ruins_wisps", "hare_race"],
		["weir_riddle", "ruins_wisps", "pond_dive", "mill_loft", "canopy", "hare_race"],
		["canopy", "ruins_wisps", "weir_riddle", "mill_loft", "hare_race", "pond_dive"],
		["hare_race", "weir_riddle", "mill_loft", "ruins_wisps", "canopy", "pond_dive"],
	]
	deed_order = orders[r.randi() % orders.size()]
	_update_hud_goal()


func _wire_signals() -> void:
	for s_node in [canopy.seed, weir.pond_seed, weir.mill_seed, track.seed, ruins.seed]:
		s_node.collected.connect(_on_seed_collected)

	canopy.cloak.claimed.connect(_on_cloak_claimed)
	for ring in canopy.glide_rings:
		ring.passed.connect(_on_glide_ring)

	w.hearth_fire.lit_changed.connect(func(on: bool):
		if on and not hearth_lit:
			hearth_lit = true
			Yard.did("light")
			Yard.did("checkpoint")
			hud.say("Warden Hearth lit!", "fire"))
	w.cauldron.brewed.connect(func(b_node):
		broth_brewed = true
		broth_item = b_node
		Yard.did("cook")
		hud.say("Golden Sun-Broth ready! Serve at Heartstone!", "potion"))
	w.basin.happened.connect(_on_broth_served)

	weir.mill_gate.happened.connect(func(_by):
		Yard.did("unlock")
		Yard.treat("mill gate unlocked"))
	weir.mill_lift.happened.connect(func(_by):
		if not did_lift:
			did_lift = true
			Yard.did("lift")
			Yard.did("moving platform"))

	for i: int in track.rings.size():
		var idx: int = i
		track.rings[i].passed.connect(func(_ring): _on_race_ring(idx))
	track.bracken.finished.connect(_on_bracken_finished)

	ruins.sundial.changed.connect(func(on: bool):
		if on and not wisp_active and not wisp_won and wisp_cool <= 0.0:
			_start_wisps())
	for orb in ruins.wisps:
		orb.taken.connect(_on_wisp_taken)
	ruins.hidden_chest.happened.connect(func(_by):
		if not did_hidden:
			did_hidden = true
			Yard.did("find hidden")
			Yard.did("chest"))

	summit.flag.happened.connect(func(_by): Yard.did("checkpoint"))
	summit.boss.phase.connect(func(_b, _n):
		Yard.did("boss phase")
		hud.say("Brambleback rages in Phase 2!", "fire"))
	summit.boss.died.connect(_on_boss_died)
	summit.heart_seed.claimed.connect(_on_heart_seed_claimed)

	hero.picked.connect(func(thing: Node):
		if is_instance_valid(thing) and "kind" in thing and thing.kind in ["sun cap", "spring dew", "sun broth"]:
			Yard.did("take")
			if not _treated_picks.has(thing.kind):
				_treated_picks[thing.kind] = true
				Yard.treat("picked " + thing.kind))
	hero.died.connect(func(_why):
		var left_lives: int = maxi(0, hero.s.lives - hero.deaths)
		hud.lives(left_lives))


# ---- Events & Rewards --------------------------------------------------------------------------------------------------------
func _on_seed_collected(s_node) -> void:
	seeds_got += 1
	hud.count("seed", seeds_got, need_seeds)
	w.mother_oak.light_runes(seeds_got)
	if seeds_got <= need_seeds:
		Yard.gain(seed_share, "collected " + s_node.label_name)
	else:
		Yard.treat("bonus " + s_node.label_name)
	hud.say("%s (%d/%d)" % [s_node.label_name, mini(seeds_got, need_seeds), need_seeds], "star")
	_check_awaken_bridge()
	_update_hud_goal()


func _on_cloak_claimed() -> void:
	if has_cloak:
		return
	has_cloak = true
	hero.s.glide = 2.65
	Yard.gain(0.08, "won the Fern-Wing Cloak")
	hud.say("Fern-Wing Cloak won! Hold A in air to glide!", "star")
	_update_hud_goal()


func _on_glide_ring(_ring) -> void:
	Yard.treat("spore ring")
	if not did_glide_ring:
		did_glide_ring = true
		Yard.did("short cut")
		if hero.gliding:
			Yard.did("glide")


func _talk_croak() -> void:
	Yard.did("talk")
	if croak_solved:
		hud.talk("Elder Croak", ["Ribbit! Bring my Spring Dew-Flask to the Moss Cauldron, and unlock the Watermill with your Sluice Key!"])
		return
	hud.talk("Elder Croak", [
		"Ribbit! Welcome to Reed-Water Weir, little Warden.",
		"Answer my woodland riddle for the Mill Sluice Key and my Spring Dew-Flask!",
	], func():
		hud.choose(riddle.ask, riddle.choices, func(ans: int):
			if ans == riddle.right:
				croak_solved = true
				weir.croak.celebrate()
				Yard.did("riddle")
				Yard.did("helped")
				Items.give("sluice key", 1)
				spring_dew = Items.thing(self, "spring dew", weir.dew_pos, {
					"model": "medieval_dungeon/potion3",
					"tall": 0.56,
					"name": "spring dew",
				})
				Yard.gain(0.06, "solved Elder Croak's riddle")
				hud.talk("Elder Croak", [riddle.cheer])
				_update_hud_goal()
			elif ans >= 0:
				hud.talk("Elder Croak", ["Kroak! Not quite — ponder the woods and ask me again!"])))


func _on_broth_served(_by) -> void:
	if broth_served:
		return
	broth_served = true
	Yard.did("serve")
	Yard.did("put down")
	if not did_come_back:
		did_come_back = true
		Yard.did("come back with it")
	Yard.gain(0.14, "brewed and served Golden Sun-Broth")
	if seeds_got >= need_seeds:
		_check_awaken_bridge()
	else:
		hud.say("Heartstone glows! Sun-Broth accepted!", "star")
	_update_hud_goal()


func _check_awaken_bridge() -> void:
	if bridge_raised:
		return
	if seeds_got >= need_seeds and broth_served:
		bridge_raised = true
		w.mother_oak.awaken()
		summit.boss.process_mode = Node.PROCESS_MODE_INHERIT
		cam.shake(0.35)
		hud.say("Mother-Oak awakens! Climb the Root-Bridge!", "star")


func _start_race() -> void:
	if race_active or race_won:
		return
	race_active = true
	race_gate = 0
	track.bracken.process_mode = Node.PROCESS_MODE_INHERIT
	for i in track.rings.size():
		track.rings[i].set_active(i == 0)
	track.bracken.put(track.bracken_start)
	track.bracken.done = false
	track.bracken.leg = 0
	track.bracken.lap = 0
	track.bracken.jobs = {"race": {"path": track.rival_pts, "laps": 1}}
	Yard.treat("race started")
	hud.say("Race Bracken through all 5 golden rings!", "flag")
	_update_hud_goal()


func _on_race_ring(idx: int) -> void:
	if not race_active or idx != race_gate:
		return
	race_gate += 1
	Yard.treat("race ring")
	if race_gate < track.rings.size():
		track.rings[race_gate].set_active(true)
	else:
		race_active = false
		race_won = true
		track.bracken.jobs = {"stay": {"at": track.bracken_start}}
		Yard.did("race")
		Yard.did("outplay")
		Yard.did("in time")
		track.seed.reveal()
		hud.say("You beat Bracken! Take the Hare Light-Seed!", "star")
		_update_hud_goal()


func _on_bracken_finished(_rival) -> void:
	if not race_active:
		return
	race_active = false
	race_cool = 3.0
	for ring in track.rings:
		ring.set_active(false)
	track.bracken.put(track.bracken_start)
	track.bracken.jobs = {"stay": {"at": track.bracken_start}}
	hud.say("Bracken won! Step under the arch for a rematch!", "flag")


func _start_wisps() -> void:
	wisp_active = true
	wisp_left = lerpf(42.0, 28.0, Yard.hard)
	Yard.did("timed switch")
	Yard.treat("wisps awakened")
	for orb in ruins.wisps:
		orb.activate()
	hud.say("Gather all Golden Wisps before time runs out!", "star")
	_update_hud_goal()


func _on_wisp_taken(_orb) -> void:
	if not wisp_active:
		return
	Yard.treat("golden wisp")
	var remain := 0
	for orb in ruins.wisps:
		if not orb.done:
			remain += 1
	if remain == 0:
		wisp_active = false
		wisp_won = true
		hud.time(-1.0)
		Yard.did("in time")
		ruins.seed.reveal()
		hud.say("All Wisps gathered! Take the Ruins Light-Seed!", "star")
		_update_hud_goal()


func _on_boss_died(_b) -> void:
	if boss_down:
		return
	boss_down = true
	hud.boss("")
	Yard.gain(0.18, "cleansed Brambleback, the Moss-Crowned")
	summit.heart_seed.reveal()
	cam.shake(0.5)
	hud.say("Brambleback cleansed! Claim the Heart-Seed!", "star")
	_update_hud_goal()


func _on_heart_seed_claimed() -> void:
	if won:
		return
	won = true
	Yard.gain(0.06, "claimed the Heart-Seed of the Forest")
	hud.finish(true, "The Forest Awakens!", "%d Light-Seeds  •  %s Restored" % [seeds_got, w.mood.name], func(): Yard.over(true, "awakened the Mother-Oak"))


# ---- Per-step simulation -----------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	ticks += 1
	if won or not is_instance_valid(hero):
		return

	if ticks % 12 == 0:
		var hp := hero.global_position
		if not did_choose_way and Vector2(hp.x, hp.z).length() > 22.0:
			did_choose_way = true
			Yard.did("choose the way")
		if not did_dive and hero.mode == "swim" and hp.y < weir.water_y - 1.15:
			did_dive = true
			Yard.did("dive")
		if not did_narrow and hp.distance_to(canopy.log_mid) < 1.7:
			did_narrow = true
			Yard.did("narrow way")
		# Sleep distant foes & Bracken cleanly so headless physics stays <= 0.30 ms/step!
		for f in all_foes:
			if is_instance_valid(f):
				var awake: bool = not f.dead and hp.distance_to(f.global_position) < 30.0
				var wm := Node.PROCESS_MODE_INHERIT if awake else Node.PROCESS_MODE_DISABLED
				if f.process_mode != wm:
					f.process_mode = wm
		var near_track := race_active or hp.distance_to(track.start_pos) < 24.0
		var tm := Node.PROCESS_MODE_INHERIT if near_track else Node.PROCESS_MODE_DISABLED
		if track.bracken.process_mode != tm:
			track.bracken.process_mode = tm
		# Safety: recover any dropped brew herb or broth if it fell into water, off-world, or onto an unreachable wall ledge
		if is_instance_valid(canopy.sun_cap) and canopy.sun_cap.lies:
			var sp: Vector3 = canopy.sun_cap.global_position
			var on_deck: bool = Vector2(sp.x - w.canopy_hi.x, sp.z - w.canopy_hi.y).length() < 7.5
			if sp.y < weir.water_y - 0.5 or (not on_deck and sp.y - w.land.y(sp.x, sp.z) > 1.75):
				canopy.sun_cap.global_position = canopy.sun_cap_home
		if is_instance_valid(spring_dew) and spring_dew.lies:
			var dp: Vector3 = spring_dew.global_position
			var on_jetty: bool = Vector2(dp.x - weir.dew_pos.x, dp.z - weir.dew_pos.z).length() < 5.5
			if dp.y < weir.water_y - 0.5 or (not on_jetty and dp.y - w.land.y(dp.x, dp.z) > 1.75):
				spring_dew.global_position = weir.dew_pos
		if is_instance_valid(broth_item) and broth_item.lies:
			var bp: Vector3 = broth_item.global_position
			if bp.y < weir.water_y - 0.5 or bp.y - w.land.y(bp.x, bp.z) > 1.75:
				broth_item.global_position = w.cauldron.global_position + Vector3(0, 0.9, 0)

	if race_cool > 0.0:
		race_cool -= d
	if not race_active and not race_won and race_cool <= 0.0 and ticks % 3 == 0:
		if hero.global_position.distance_to(track.start_pos) < 2.3:
			_start_race()

	if wisp_cool > 0.0:
		wisp_cool -= d
	if wisp_active:
		wisp_left -= d
		hud.time(maxf(0.0, wisp_left))
		if wisp_left <= 0.0:
			wisp_active = false
			wisp_cool = 2.5
			hud.time(-1.0)
			for orb in ruins.wisps:
				orb.deactivate()
			hud.say("Sun-Dial faded! Step on it to try again.", "star")

	if ticks % 24 == 0:
		_update_hud_goal()


func _update_hud_goal() -> void:
	if not is_instance_valid(hud):
		return
	var text := ""
	var mark_at = null
	if won:
		text = "The Valley is Awake!"
	elif boss_down:
		text = "Claim the Heart-Seed!"
		mark_at = summit.heart_seed
	elif bridge_raised:
		text = "Climb Root-Bridge & face Boss!"
		mark_at = summit.boss
	elif race_active:
		text = "Race Bracken: Ring %d/5" % (race_gate + 1)
		mark_at = track.rings[clampi(race_gate, 0, track.rings.size() - 1)]
	elif wisp_active:
		text = "Gather Golden Wisps in Ruins!"
		mark_at = ruins.seed
	else:
		var deed := active_deed if active_deed != "" and not _deed_done(active_deed) else _pick_next_deed()
		match deed:
			"canopy":
				text = "Fern Canopy: Win Cloak & Seed" if not has_cloak else "Grab Canopy Light-Seed (%d/%d)" % [seeds_got, need_seeds]
				mark_at = canopy.cloak if not has_cloak else canopy.seed
			"weir_riddle":
				text = "Reed Weir: Speak to Elder Croak"
				mark_at = weir.croak
			"pond_dive":
				text = "Dive in Reed Pond (%d/%d Seeds)" % [seeds_got, need_seeds]
				mark_at = weir.pond_seed
			"mill_loft":
				text = "Watermill: Unlock & Ride Lift"
				mark_at = weir.mill_seed
			"hare_race":
				text = "Brookside: Race Bracken the Hare"
				mark_at = track.start_pos if not race_won else track.seed
			"ruins_wisps":
				text = "Lichen Ruins: Sun-Dial Wisps"
				mark_at = ruins.sundial if not wisp_won else ruins.seed
			"hearth_brew":
				if not hearth_lit:
					text = "Heart Meadow: Light Hearth Fire"
					mark_at = w.hearth_fire
				elif not broth_brewed:
					text = "Brew Sun-Broth in Moss Cauldron"
					mark_at = w.cauldron
				else:
					text = "Serve Sun-Broth at Heartstone!"
					mark_at = w.basin
			_:
				text = "Awaken the Mother-Oak (%d/%d)" % [seeds_got, need_seeds]
				mark_at = w.basin
	if text != last_goal:
		last_goal = text
		hud.goal(text)
	hud.mark(mark_at)


# ---- Teacher Objective Planner (Truthful, Monotonic, Never Oscillating) ------------------------------------------------------
func wants() -> Array:
	if won or not is_instance_valid(hero):
		return []
	if hud and hud.waiting():
		return [hud.want(riddle.right)]

	var held: Node3D = Items.held(hero)
	if is_instance_valid(held) and "kind" in held:
		if held.what in ["sun cap", "spring dew", "sun broth"] or held.kind in ["sun cap", "spring dew", "sun broth"]:
			return [w.cauldron.want_brew(canopy.sun_cap, spring_dew, w.basin)]

	var danger = Foe.near(hero, 11.0)
	if Yard.health < 0.42 and danger:
		var away := Foe.away(hero)
		if away:
			return [away]

	if boss_down:
		return [{"what": "Heart-Seed of the Forest", "verb": "take", "at": summit.heart_seed, "radius": 1.1}]
	if bridge_raised:
		if not summit.boss.dead:
			return [summit.boss.want()]
		return [{"what": "Heart-Seed of the Forest", "verb": "take", "at": summit.heart_seed, "radius": 1.1}]

	if race_active:
		return [_want_race_ring()]
	if wisp_active:
		return [_want_next_wisp()]

	if not broth_served and (w.cauldron.simmer > 0.0 or w.cauldron.ready_broth):
		return [w.cauldron.want_brew(canopy.sun_cap, spring_dew, w.basin)]

	if active_deed == "" or _deed_done(active_deed):
		active_deed = _pick_next_deed()

	return _wants_for_deed(active_deed)


func _deed_done(deed: String) -> bool:
	match deed:
		"canopy":
			return has_cloak and canopy.seed.done
		"weir_riddle":
			return croak_solved
		"pond_dive":
			return weir.pond_seed.done or seeds_got >= need_seeds
		"mill_loft":
			return weir.mill_seed.done or seeds_got >= need_seeds
		"hare_race":
			return (race_won and track.seed.done) or seeds_got >= need_seeds
		"ruins_wisps":
			return (wisp_won and ruins.seed.done) or seeds_got >= need_seeds
		"hearth_brew":
			return broth_served
	return true


func _pick_next_deed() -> String:
	for d_name in deed_order:
		if d_name == "mill_loft" and not croak_solved:
			continue
		if not _deed_done(d_name):
			return d_name
	if not broth_served:
		return "hearth_brew"
	return "summit"


func _wants_for_deed(deed: String) -> Array:
	match deed:
		"canopy":
			if not canopy.plate.pressed:
				var pw: Dictionary = canopy.boulder.want_push()
				if pw:
					return [pw]
			if not has_cloak:
				return [{"what": "Fern-Wing Cloak", "verb": "take", "at": canopy.cloak, "radius": 1.1}]
			if not canopy.seed.done:
				return [canopy.seed.want_me()]
		"weir_riddle":
			if not croak_solved:
				return [{"what": "Elder Croak", "verb": "talk to", "at": weir.croak, "radius": 1.6}]
		"pond_dive":
			if not weir.pond_seed.done:
				return [weir.pond_seed.want_me()]
		"mill_loft":
			if not weir.mill_gate.can_pass():
				return [weir.mill_gate.want()]
			if not weir.mill_seed.done:
				return [weir.mill_seed.want_me()]
		"hare_race":
			if not race_won:
				return [{"what": "Brookside Race Start", "verb": "race", "at": track.start_pos, "radius": 1.4}]
			if not track.seed.done:
				return [track.seed.want_me()]
		"ruins_wisps":
			if not wisp_won:
				for f in ruins.foes:
					if is_instance_valid(f) and not f.dead and f.global_position.distance_to(hero.global_position) < 10.0:
						return [f.want()]
				return [{"what": "Sun-Dial Switch", "verb": "press", "at": ruins.sundial, "radius": 1.0}]
			if not ruins.seed.done:
				return [ruins.seed.want_me()]
		"hearth_brew":
			if not hearth_lit:
				return [w.hearth_fire.want_me()]
			return [w.cauldron.want_brew(canopy.sun_cap, spring_dew, w.basin)]
	return []


func _race_far() -> float:
	if not race_active or race_gate >= track.rings.size():
		return 0.0
	var cur: Node3D = track.rings[race_gate]
	var rem: float = hero.global_position.distance_to(cur.global_position)
	for k in range(race_gate, track.rings.size() - 1):
		rem += track.rings[k].global_position.distance_to(track.rings[k + 1].global_position)
	return rem


func _want_race_ring() -> Dictionary:
	var idx := clampi(race_gate, 0, track.rings.size() - 1)
	var target_ring: Node3D = track.rings[idx]
	return {
		"what": "Hare Race",
		"verb": "race",
		"at": target_ring,
		"radius": 1.8,
		"far": Callable(self, "_race_far"),
	}


func _wisp_far() -> float:
	var c := 0
	var m := 1e9
	for o in ruins.wisps:
		if not o.done:
			c += 1
			m = minf(m, hero.global_position.distance_to(o.global_position))
	return (m + 6.0 * float(c - 1)) if c > 0 else 0.0


func _want_next_wisp() -> Dictionary:
	var best: Node3D = null
	var least := 1e9
	for orb in ruins.wisps:
		if not orb.done:
			var d: float = hero.global_position.distance_to(orb.global_position)
			if d < least:
				least = d
				best = orb
	if best == null:
		return {}
	return {
		"what": "Golden Wisps",
		"verb": "take",
		"at": best,
		"radius": 1.0,
		"far": Callable(self, "_wisp_far"),
	}
