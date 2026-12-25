extends "res://yard/game.gd"
## NINE DOORS — A grand star-hunting 3D acrobat adventure where every life builds a new hall, new look, new hero, new camera, new HUD, new words, and 9 doors to 18 distinct worlds and 12 deeds, culminating in a 3-throw showdown behind the Final Sanctum.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Look := preload("res://kit/look.gd")
const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")

const Catalog := preload("res://play/nine_doors/catalog.gd")
const WorldMood := preload("res://play/nine_doors/world_mood.gd")
const Hub := preload("res://play/nine_doors/hub.gd")
const WorldStage := preload("res://play/nine_doors/worlds.gd")
const DeedCtrl := preload("res://play/nine_doors/deeds.gd")
const BossArena := preload("res://play/nine_doors/boss_fight.gd")

var look_preset := {}
var hero_def := {}
var cam_def := {}
var hud_theme := {}
var lex := {}
var hub_def := {}
var portal_form := "door"
var boss_def := {}

var hero: CharacterBody3D
var cam: Camera3D
var hud: CanvasLayer
var hub: Node3D
var worlds := []  # Array[WorldStage]
var deeds := []   # Array[DeedCtrl]
var boss_arena: Node3D

var zone_mode := "hub"  # "hub", "world", "boss"
var active_world := -1
var stars_have := 0
var stars_need := 5
var gain_paid := 0.0
var sanctum_unlocked_paid := false
var chosen_door := -1
var _portal_cooldown := 0.0
var _return_delay := -1.0
var _won_flag := false
var _door_order := []  # deterministic randomized preference order for teacher variety


func about() -> Dictionary:
	return {
		"title": "Nine Doors",
		"manual": "Explore a grand hall with nine portals leading to wild miniature worlds. Each portal names its deed on the way in: climb peaks, wake and throw sleeping brutes, race downhill rivals, gather eight crimson treasures, ride steep slides, return lost little ones, plunge behind waterfalls, load cannons, raise floodwaters, beat the clock, pound tall posts, and follow keepers on tiptoe. Collect enough stars to open more doors and unseal the Final Sanctum, then grab and throw the Strong One three times to win!",
		"buttons": {
			"a": "jump, double/triple jump, wall kick, swim up",
			"b": "strike, throw carried object or boss",
			"x": "use, open chest, grab giant, carry & put down, talk",
			"zl": "crouch, slide, sneak quietly, ground-pound in mid-air",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 10,
	}


func build(r: RandomNumberGenerator) -> void:
	# 1. Roll every polymorphic dimension fresh from r!
	look_preset = Catalog.LOOKS[r.randi() % Catalog.LOOKS.size()]
	hero_def = Catalog.HEROES[r.randi() % Catalog.HEROES.size()]
	cam_def = Catalog.CAMERAS[r.randi() % Catalog.CAMERAS.size()]
	hud_theme = Catalog.HUD_THEMES[r.randi() % Catalog.HUD_THEMES.size()]
	lex = Catalog.LEXICONS[r.randi() % Catalog.LEXICONS.size()]
	hub_def = Catalog.HUBS[r.randi() % Catalog.HUBS.size()]
	portal_form = Catalog.PORTAL_FORMS[r.randi() % Catalog.PORTAL_FORMS.size()]
	boss_def = Catalog.BOSSES[r.randi() % Catalog.BOSSES.size()]

	Lib.style = look_preset.lib_style
	Items.start(r, look_preset.lib_style, "x")

	# Scale total required stars & lives cleanly with Yard.hard (7 on easy -> all 9 on hard!)
	stars_need = clampi(7 + int(floor(Yard.hard * 3.0)), 7, 9)
	var tier2_need := 2 if stars_need <= 7 else 3
	var tier3_need := 5 if stars_need <= 7 else 6
	var tier_needs := [0, tier2_need, tier3_need]
	var max_lives := 6 if Yard.hard < 0.35 else (5 if Yard.hard < 0.7 else 4)

	# 2. Pick 9 unique Worlds from the 18 Biomes AND 9 unique Deeds from the 12 Deeds!
	var world_pool := Catalog.WORLDS.duplicate()
	var deed_pool := Catalog.DEEDS.duplicate()
	_shuffle(world_pool, r)
	_shuffle(deed_pool, r)
	var chosen_deeds := deed_pool.slice(0, 9)
	var chosen_worlds := world_pool.slice(0, 9)
	var world_entries := []
	for i in 9:
		var d: Dictionary = chosen_deeds[i]
		var b: Dictionary = chosen_worlds[i]
		world_entries.append({"biome": b, "deed": d, "phrase": Catalog.phrase(d, lex, r)})

	# Deterministic preference order within each tier so teacher demonstrates choosing different doors across seeds
	_door_order = [0, 1, 2, 3, 4, 5, 6, 7, 8]
	for t in 3:
		var sl := _door_order.slice(t * 3, t * 3 + 3)
		_shuffle(sl, r)
		for k in 3:
			_door_order[t * 3 + k] = sl[k]

	# 3. Create the Acrobat Hero first (so we know its exact leap/reach for level sizing!)
	var hero_cfg := {
		"model": hero_def.model,
		"tall": hero_def.tall,
		"wide": hero_def.wide,
		"run": hero_def.run,
		"walk": hero_def.walk,
		"sneak": hero_def.sneak,
		"gain": hero_def.gain,
		"brake": hero_def.brake,
		"gravity": hero_def.gravity,
		"jump": hero_def.jump,
		"jumps": 2,
		"triple": hero_def.triple,
		"high_jump": hero_def.high_jump,
		"long_jump": hero_def.long_jump,
		"slide": hero_def.slide,
		"turn": hero_def.turn,
		"wall_slide": 2.8,
		"wall_jump": true,
		"ledge": true,
		"climb": 2.5,
		"swim": 3.4,
		"breath": 24.0,
		"pound": 26.0,
		"stomp": 1.2,
		"carry": true,
		"throw": hero_def.throw,
		"push": 85.0,
		"weapon": "fists",
		"power": 0.28,
		"reach": 1.55,
		"fall_safe": 11.0,
		"bottom": -26.0,
		"bottom_costs": 0.35,
		"lives": max_lives,
	}
	hero = Hero.new("platformer", hero_cfg)
	add_child(hero)
	var hero_leap: float = hero.leap(0.0)
	var hero_reach: float = hero.reach()

	# 4. Build the Grand Hub Hall at (0, 0, 0)
	hub = Hub.new()
	add_child(hub)
	hub.build(r, hub_def, portal_form, look_preset.lib_style, lex, world_entries, tier_needs, stars_need)

	# 5. Build all 9 Miniature Worlds spaced 260m apart along +X (disabled & hidden until entered!)
	for i in 9:
		var w_origin := Vector3(260.0 * float(i + 1), 0.0, 0.0)
		var ws := WorldStage.new()
		add_child(ws)
		ws.build(i, w_origin, r, world_entries[i].biome, world_entries[i].deed, look_preset.lib_style, hero_leap, hero_reach, Yard.hard)
		worlds.append(ws)
		ws.visible = false
		ws.process_mode = Node.PROCESS_MODE_DISABLED

	# 6. Build the Grand Final Sanctum Arena at a seed-varied coordinate so every layout has a distinct climax!
	var boss_origin := Vector3(-260.0 + r.randf_range(-24.0, 24.0), r.randf_range(-2.0, 6.0), r.randf_range(-26.0, 26.0))
	boss_arena = BossArena.new()
	add_child(boss_arena)
	boss_arena.build(boss_origin, r, boss_def, hub_def, look_preset.lib_style, lex, Yard.hard)
	boss_arena.visible = false
	boss_arena.process_mode = Node.PROCESS_MODE_DISABLED
	boss_arena.throw_landed.connect(_on_boss_throw)
	boss_arena.crown_claimed.connect(_on_crown_claimed)

	# 7. Dress the world with Look! (drawn sky so WorldMood switches biomes smoothly with 0 hitches)
	var hub_light: String = look_preset.hub_light if look_preset.id == "night_lamps" else hub_def.light
	Look.dress(self, r, {
		"where": "outdoors",
		"style": look_preset.look_style,
		"light": hub_light,
		"weather": hub_def.weather,
		"sky": "drawn",
		"size": 78.0,
	})
	WorldMood.apply(hub_light, look_preset, 0.4)

	# 8. Camera with polymorphic personality
	var cam_cfg := cam_def.duplicate()
	cam_cfg.erase("id")
	cam = Cam.new(hero, cam_cfg)
	add_child(cam)

	# 9. HUD with polymorphic style, placement, font, accent & vocabulary!
	var accent_c := Color(Hud.STYLES[hud_theme.style].accent).lerp(hub_def.accent, 0.45)
	hud = Hud.new(hud_theme.style, {
		"font": hud_theme.font,
		"at": hud_theme.at,
		"accent": accent_c,
		"hearts": 5,
		"bag": [[lex.star, stars_need], "coin"],
		"map": false,
		"compass": true,
		"pause_menu": [["Return to " + hub_def.title, func(): _enter_hub()]],
	})
	add_child(hud)
	hud.count(lex.star, 0, stars_need)
	hud.lives(max_lives)

	# 10. Wire all 9 Deed controllers now that HUD exists
	for i in 9:
		var dc := DeedCtrl.new()
		dc.setup(worlds[i], i, world_entries[i].deed, r, lex, Yard.hard, hud)
		dc.star_collected.connect(_on_world_star_claimed)
		dc.milestone_message.connect(func(msg: String): hud.say(msg))
		deeds.append(dc)

	# Place hero in the Hub and set initial goal & deaths callback
	hero.checkpoint = hub.start_pos
	hero.checkpoint_face = hub.start_yaw
	hero.put(hub.start_pos, hub.start_yaw)
	cam.snap()
	hero.died.connect(_on_hero_died)
	hero.returned.connect(_on_hero_returned)

	_update_hub_goal()
	hud.say("%s: gather %d %s!" % [hub_def.title, stars_need, lex.stars], "star")


func _shuffle(arr: Array, r: RandomNumberGenerator) -> void:
	for i in range(arr.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var tmp = arr[i]
		arr[i] = arr[j]
		arr[j] = tmp


func _pay_gain(share: float, why: String) -> void:
	var s := minf(share, maxf(0.0, 1.0 - gain_paid))
	if s > 0.0001:
		gain_paid += s
		Yard.gain(s, why)


func _on_world_star_claimed(w_idx: int) -> void:
	var p: Dictionary = hub.portals[w_idx]
	if p.cleared:
		return
	p.cleared = true
	hub.refresh_portal(p)
	stars_have += 1
	hud.count(lex.star, stars_have, stars_need)
	if stars_have <= stars_need:
		_pay_gain(0.70 / float(stars_need), "claimed %s in %s" % [lex.star, p.world_info.biome.name])
	else:
		Yard.treat("bonus star")
	if deeds[w_idx].deed_id == "clock":
		Yard.did("in time")
		hud.time(-1.0)
	var unlocked: Array = hub.update_unlocks(stars_have)
	if stars_have >= stars_need:
		hud.say("Final Sanctum OPEN! Head North!", "star")
	elif unlocked.size() > 0:
		hud.say("%s got! New doors unsealed!" % lex.star, "star")
	else:
		hud.say("%s got! (%d / %d)" % [lex.star, stars_have, stars_need], "star")
	# Celebrate briefly, then whisk player back to the Hub cleanly!
	_return_delay = 0.85


func _on_boss_throw(done_n: int, total_n: int) -> void:
	_pay_gain(0.06, "threw %s (%d/%d)" % [boss_def.name, done_n, total_n])
	if done_n < total_n:
		hud.goal("%s Boss (%d left)" % [lex.boss_verb, total_n - done_n])
	else:
		hud.goal("Claim %s!" % lex.crown)


func _on_crown_claimed() -> void:
	if _won_flag:
		return
	_won_flag = true
	var rem := maxf(0.0, 1.0 - gain_paid)
	if rem > 0.0001:
		gain_paid += rem
		Yard.gain(rem, "claimed the " + lex.crown)
	hud.goal("Victory! %s conquered!" % hub_def.title)
	Yard.over(true, "conquered Nine Doors")


func _on_hero_died(_why: String) -> void:
	var left_l := maxi(0, hero.s.lives - hero.deaths)
	hud.lives(left_l)
	if zone_mode == "boss":
		boss_arena.reset_on_player_death()


func _on_hero_returned() -> void:
	if zone_mode == "world" and active_world >= 0:
		var ws: WorldStage = worlds[active_world]
		hero.put(ws.start_pos, ws.start_yaw)
		cam.snap()
	elif zone_mode == "boss":
		hero.put(boss_arena.start_pos, boss_arena.start_yaw)
		cam.snap()
	else:
		hero.put(hub.start_pos, hub.start_yaw)
		cam.snap()


func _enter_world(w_idx: int) -> void:
	var p: Dictionary = hub.portals[w_idx]
	if not p.open:
		hud.say("Sealed! Needs %d %s." % [p.need, lex.stars])
		return
	_drop_carried()
	if active_world >= 0:
		deeds[active_world].on_exit_world()
		worlds[active_world].visible = false
		worlds[active_world].process_mode = Node.PROCESS_MODE_DISABLED
	hub.visible = false
	hub.process_mode = Node.PROCESS_MODE_DISABLED
	boss_arena.visible = false
	boss_arena.process_mode = Node.PROCESS_MODE_DISABLED

	active_world = w_idx
	zone_mode = "world"
	_portal_cooldown = 1.0
	_return_delay = -1.0

	var ws: WorldStage = worlds[w_idx]
	ws.visible = true
	ws.process_mode = Node.PROCESS_MODE_INHERIT
	WorldMood.apply(ws.biome.light, look_preset, float(w_idx) * 0.7 + 0.3)

	hero.checkpoint = ws.start_pos
	hero.checkpoint_face = ws.start_yaw
	hero.last_safe = ws.start_pos
	Items.move(hero, ws.start_pos, ws.start_yaw)
	cam.snap()
	Look.flash(Color("fff8e0"), 0.5, 0.25)

	Yard.did("portal")
	Yard.did("choose the way")
	if not p.cleared:
		Yard.treat("entered " + ws.biome.name)
	var phrase: String = p.world_info.phrase
	hud.goal("%s: %s" % [ws.biome.name, p.world_info.deed.short])
	hud.say(phrase)


func _enter_hub(from_portal := -1) -> void:
	_drop_carried()
	if zone_mode == "world" and active_world >= 0:
		deeds[active_world].on_exit_world()
		worlds[active_world].visible = false
		worlds[active_world].process_mode = Node.PROCESS_MODE_DISABLED
	if zone_mode == "boss":
		boss_arena.stop_fight()
		boss_arena.visible = false
		boss_arena.process_mode = Node.PROCESS_MODE_DISABLED

	var prev := from_portal if from_portal >= 0 else active_world
	active_world = -1
	zone_mode = "hub"
	chosen_door = -1
	_portal_cooldown = 1.1
	_return_delay = -1.0

	hub.visible = true
	hub.process_mode = Node.PROCESS_MODE_INHERIT
	var hub_light: String = look_preset.hub_light if look_preset.id == "night_lamps" else hub_def.light
	WorldMood.apply(hub_light, look_preset, 0.4)

	var dest: Vector3 = hub.start_pos
	var dyaw: float = hub.start_yaw
	if prev >= 0 and prev < hub.portals.size():
		dest = hub.portals[prev].return_pos
		dyaw = hub.portals[prev].return_yaw
	hero.checkpoint = dest
	hero.checkpoint_face = dyaw
	hero.last_safe = dest
	Items.move(hero, dest, dyaw)
	cam.snap()
	Look.flash(Color("fff8e0"), 0.45, 0.25)
	_update_hub_goal()


func _enter_boss_arena() -> void:
	_drop_carried()
	hub.visible = false
	hub.process_mode = Node.PROCESS_MODE_DISABLED
	zone_mode = "boss"
	active_world = -1
	_portal_cooldown = 1.0
	_return_delay = -1.0

	boss_arena.visible = true
	boss_arena.process_mode = Node.PROCESS_MODE_INHERIT
	WorldMood.apply("ember" if hub_def.id == "volcano" else "night" if hub_def.id in ["station", "castle"] else "sunset", look_preset, 1.1)

	hero.checkpoint = boss_arena.start_pos
	hero.checkpoint_face = boss_arena.start_yaw
	hero.last_safe = boss_arena.start_pos
	hero.heal(1.0)
	Items.move(hero, boss_arena.start_pos, boss_arena.start_yaw)
	cam.snap()
	Look.flash(Color("ffd080"), 0.6, 0.3)

	if not sanctum_unlocked_paid:
		sanctum_unlocked_paid = true
		Yard.did("come back with it")
		Yard.did("unlock")
		_pay_gain(0.06, "unsealed the Final Sanctum")
	boss_arena.begin_fight(hud)
	hud.goal("%s Boss x3 (X grab, B throw)" % lex.boss_verb)
	hud.say("Dodge, grab (X) & %s (B) 3x!" % lex.boss_verb.to_lower())


func _drop_carried() -> void:
	if is_instance_valid(hero) and hero.hands and is_instance_valid(hero.hands.holds):
		hero.hands._put()


func _update_hub_goal() -> void:
	if stars_have >= stars_need:
		hud.goal("Final Sanctum OPEN!")
		hud.mark(hub.final_gate.node, "Final Sanctum")
	else:
		var pick := _pick_hub_door()
		if pick >= 0:
			var p: Dictionary = hub.portals[pick]
			hud.goal("%s (%d/%d)" % [p.world_info.biome.name, stars_have, stars_need])
			hud.mark(p.node, p.world_info.biome.name)
		else:
			hud.goal("Gather %d/%d %s" % [stars_have, stars_need, lex.stars])
			hud.mark(null)


func _pick_hub_door() -> int:
	if chosen_door >= 0 and chosen_door < hub.portals.size():
		var cp: Dictionary = hub.portals[chosen_door]
		if cp.open and not cp.cleared:
			return chosen_door
	for idx in _door_order:
		var p: Dictionary = hub.portals[idx]
		if p.open and not p.cleared:
			chosen_door = idx
			return chosen_door
	return -1


func _physics_process(d: float) -> void:
	if _won_flag or not is_instance_valid(hero):
		return
	if _portal_cooldown > 0.0:
		_portal_cooldown -= d

	# Automatic joyful return to Hub shortly after claiming a world's Star
	if _return_delay > 0.0:
		_return_delay -= d
		if _return_delay <= 0.0 and zone_mode == "world":
			_enter_hub(active_world)
			return

	# Check Hub portal & Final Sanctum entries
	if zone_mode == "hub" and _portal_cooldown <= 0.0:
		if hub.final_gate.open:
			var df := hero.global_position.distance_to(hub.final_gate.enter_pos)
			if df < 2.2:
				_enter_boss_arena()
				return
		for p in hub.portals:
			var dp := hero.global_position.distance_to(p.enter_pos)
			if dp < 1.65:
				if p.open:
					_enter_world(p.idx)
					return
				else:
					_portal_cooldown = 1.4
					hud.say("%s needs %d %s!" % [p.world_info.biome.name, p.need, lex.stars])
					break

	# Check World Return Portal entry + own kill-plane
	elif zone_mode == "world" and active_world >= 0:
		var ws: WorldStage = worlds[active_world]
		if _portal_cooldown <= 0.0 and hero.global_position.distance_to(ws.return_pos) < 1.55:
			_enter_hub(active_world)
			return
		# Mark the current deed target subtly when compass/arrow is active (hud.mark automatically hides in bare mode!)
		var dw: Dictionary = deeds[active_world].want()
		if dw and dw.has("at"):
			hud.mark(dw.at, dw.get("what", ""))

	elif zone_mode == "boss":
		if hero.global_position.y < boss_arena.origin.y - 10.0:
			hero.take_hit(0.25, boss_arena, "fell from the Sanctum", 0.0)
			if hero.mode != "dead":
				hero.put(boss_arena.start_pos, boss_arena.start_yaw)
				cam.snap()
		var bw: Dictionary = boss_arena.want()
		if bw and bw.has("at"):
			hud.mark(bw.at, bw.get("what", ""))


func wants() -> Array:
	if _won_flag or not is_instance_valid(hero):
		return []
	if hud and hud.waiting():
		return [hud.want()]

	if zone_mode == "hub":
		if stars_have >= stars_need:
			return [{"what": "enter final sanctum", "verb": "enter", "at": hub.final_gate.enter_pos, "radius": 1.6}]
		var pick := _pick_hub_door()
		if pick >= 0:
			var p: Dictionary = hub.portals[pick]
			return [{"what": "enter door %d" % pick, "verb": "enter", "at": p.enter_pos, "radius": 1.3}]
		return []

	if zone_mode == "world" and active_world >= 0:
		if _return_delay > 0.0:
			return [{"what": "celebrate star", "verb": "wait", "at": hero.global_position, "radius": 2.0}]
		var away := Foe.away(hero)
		if not away.is_empty():
			return [away]
		var dw: Dictionary = deeds[active_world].want()
		if not dw.is_empty():
			return [dw]
		return [{"what": "return to hub", "verb": "enter", "at": worlds[active_world].return_pos, "radius": 1.2}]

	if zone_mode == "boss":
		var bw: Dictionary = boss_arena.want()
		if not bw.is_empty():
			return [bw]

	return []
