extends "res://yard/game.gd"

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Look := preload("res://kit/look.gd")
const Hud := preload("res://kit/hud.gd")
const Themes := preload("res://play/leaps/themes.gd")
const Scenery := preload("res://play/leaps/scenery.gd")
const Gadgets := preload("res://play/leaps/gadgets.gd")
const StretchesA := preload("res://play/leaps/stretches_a.gd")
const StretchesB := preload("res://play/leaps/stretches_b.gd")
const StretchesC := preload("res://play/leaps/stretches_c.gd")

var stretches := []
var current_idx := -1
var total_stretches := 18
var hero: CharacterBody3D
var cam: Camera3D
var hud: CanvasLayer
var _pending_next := -1
var _fall_cool := 0.0
var _active_lamps := []
var _active_things := []
var _mat_cache := {}


func about() -> Dictionary:
	return {
		"title": "Strideways",
		"manual": "A grand pilgrimage of 18 to 24 short traversal stretches across ever-shifting worlds, heroes, cameras, and rules. Reach the glowing monument at the far end of each stretch to move on to the next. Every part changes the look, your body's speed, weight and jump, the camera, and the words on screen. Left stick moves with real momentum (turning fast skids); right stick turns the free camera (sometimes it starts facing badly until you turn it). A jumps, double-jumps, wall-kicks, releases swinging ropes, and holds to glide. ZL crouches, slides at speed, ground-pounds in air, ZL+A running long-jumps, and ZL+A standing high-jumps. X uses levers, valves, doors, cannons, ziplines, and picks up or stacks crates. B strikes or throws. R dodge-rolls. Falling costs little and returns you to the stretch start; hazards hurt, and losing all health revives you at the start of the stretch.",
		"buttons": {
			"a": "jump, double-jump, wall-kick, glide",
			"b": "strike or throw",
			"x": "use, climb in, pick up, put down",
			"zl": "crouch, slide, long/high jump, pound",
			"r": "dodge roll",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9],
		"minutes": 7,
	}


func build(r: RandomNumberGenerator) -> void:
	stretches = []
	current_idx = -1
	_pending_next = -1
	_active_lamps = []
	_active_things = []
	_mat_cache = {}
	total_stretches = clampi(roundi(lerpf(18.0, 23.0, Yard.hard)) + r.randi_range(0, 1), 18, 24)
	Items.start(r, "toon", "x")
	var deck := _pick_deck(r, total_stretches)
	var prev_realm := -1
	var prev_hero := -1
	var prev_hud := ""
	for i in total_stretches:
		var r_idx := _pick_other(r, Themes.REALMS.size(), prev_realm)
		prev_realm = r_idx
		var h_idx := _pick_other(r, Themes.HEROES.size(), prev_hero)
		prev_hero = h_idx
		var realm: Dictionary = Themes.REALMS[r_idx]
		var hero_cfg: Dictionary = Themes.HEROES[h_idx]
		var hud_pick: Dictionary = Themes.pick_hud(r, prev_hud)
		prev_hud = hud_pick.style

		var origin := Vector3(float(i) * 160.0, 0.0, 0.0)
		var root := Node3D.new()
		root.name = "Stretch_%02d" % i
		root.position = origin
		add_child(root)

		var sr := RandomNumberGenerator.new()
		sr.seed = r.randi()
		var place := Place.new()
		root.add_child(place)
		Lib.style = realm.lib_style
		Items.Make.style = realm.lib_style
		place.start(sr, {"style": realm.lib_style, "theme": realm.theme})
		_seed_place_mats(place, realm, sr)

		var ctx := {
			"idx": i, "kind": deck[i], "title": deck[i],
			"root": root, "place": place, "origin": origin, "r": sr,
			"hard": Yard.hard, "realm": realm, "hero_cfg": hero_cfg,
			"leap": Themes.hero_leap(hero_cfg, 0.0),
			"leap_1": Themes.hero_single_leap(hero_cfg, 0.0),
			"reach": Themes.hero_reach(hero_cfg),
			"mirror": -1.0 if sr.randf() < 0.5 else 1.0,
			"share": 1.0 / float(total_stretches), "paid": 0.0,
			"start_pos": Vector3(0, 0.1, 0), "start_yaw": 0.0,
			"goal_pos": Vector3(0, 0, -20.0), "kill_y": -8.0,
			"spots": [], "roads": [], "things": [], "lamp_spots": [], "loose": [],
			"allow_first": true, "sub_phrase": "", "water_below": false, "span_z": 28.0,
			"goal_open": Callable(), "want_fn": Callable(), "reset_fn": Callable(), "tick_fn": Callable(),
			"hud_style": hud_pick.style, "hud_changes": hud_pick.changes,
			"look_seed": sr.randi(),
		}
		_build_kind(deck[i], ctx)

		var cam_pool := Themes.CAMERAS.filter(func(c): return ctx.allow_first or c.kind != "first")
		var cam_pick: Dictionary = cam_pool[sr.randi() % cam_pool.size()].duplicate(true)
		ctx.cam_cfg = cam_pick
		if sr.randf() < 0.45:
			var bad_dir := -1.0 if sr.randf() < 0.5 else 1.0
			ctx.bad_cam_yaw = bad_dir * sr.randf_range(1.15, 2.25)
		else:
			ctx.bad_cam_yaw = 0.0

		var lights: Array = realm.lights
		var weathers: Array = realm.weathers
		ctx.look_cfg = {
			"where": "outdoors",
			"style": realm.look_style,
			"light": lights[sr.randi() % lights.size()],
			"weather": weathers[sr.randi() % weathers.size()],
			"fill": 1.45 if realm.is_night else 1.05,
			"self": 1.45 if realm.is_night else 1.0,
		}
		ctx.goal_text = Themes.phrase(sr, ctx.sub_phrase)

		var beacon := Gadgets.StretchBeacon.new()
		beacon.position = ctx.goal_pos
		beacon.setup(realm.beacon_color, i + sr.randi(), 1.65)
		root.add_child(beacon)
		ctx.beacon = beacon
		ctx.things.append([beacon, "finish beacon", {"good": true, "size": Vector3(2.8, 3.8, 1.0)}])

		var spot_pts := []
		for sp in ctx.spots:
			spot_pts.append(sp[1])
		Scenery.night_lamps(ctx.lamp_spots, spot_pts, realm)
		ctx.vista_built = false
		place.done(false)

		if i > 0:
			_set_stretch_active(ctx, false)
		stretches.append(ctx)

	_activate_stretch(0)


func _pick_other(r: RandomNumberGenerator, n: int, prev: int) -> int:
	var idx := r.randi() % n
	if idx == prev:
		idx = (idx + 1 + (r.randi() % maxi(1, n - 1))) % n
	return idx


func _seed_place_mats(place, realm: Dictionary, _sr: RandomNumberGenerator) -> void:
	for k in ["floor", "wall", "trim", "accent", "pillar", "roof", "wood", "hazard", "vista_floor"]:
		var words: String = realm[k]
		var cache_key := "%s|%s" % [realm.lib_style, words]
		if not _mat_cache.has(cache_key):
			_mat_cache[cache_key] = place.surface(words)
		else:
			place.give(words, _mat_cache[cache_key])


func _shuffle(r: RandomNumberGenerator, a: Array) -> Array:
	var b := a.duplicate()
	for k in range(b.size() - 1, 0, -1):
		var j := r.randi() % (k + 1)
		var tmp = b[k]
		b[k] = b[j]
		b[j] = tmp
	return b


## Draws 18-24 unique stretches from all 54 kinds, guaranteeing rich variety across physics, climbing, water, riddles, memory, choice, and foes!
func _pick_deck(r: RandomNumberGenerator, count: int) -> Array:
	var chosen := []
	var groups := [
		["crate_stairs", "pressure_plate_crate", "sorting_pedestals", "domino_bridge"],  # pick 2 loose-physics stretches
		["key_and_return", "beacon_torch_carry"],  # pick 1 come-back-with-it stretch
		["sluice_valve_climb", "call_the_lift", "timed_switch_dash"],  # pick 1 tactile valve/switch stretch
		["dual_route_split"],  # choice of way
		["guardian_bridge"],  # animated foes
		["swinging_ropes", "wall_kick_shaft", "ledge_shuffle", "ladder_ascent", "vine_wall", "pole_chain"],  # pick 2 climb/rope
		["water_currents", "rising_water", "drifting_floes", "bubble_vents", "slippery_ice", "crosswind_ridge"],  # pick 2 water/ice/wind
	]
	var quotas := [2, 1, 1, 1, 1, 2, 2]
	for gi in groups.size():
		var sh := _shuffle(r, groups[gi])
		for q in mini(quotas[gi], sh.size()):
			if sh[q] not in chosen:
				chosen.append(sh[q])
	var all_kinds: Array = StretchesA.KINDS + StretchesB.KINDS + StretchesC.KINDS
	var rest := _shuffle(r, all_kinds.filter(func(k): return k not in chosen))
	for k in rest:
		if chosen.size() >= count:
			break
		chosen.append(k)
	chosen = _shuffle(r, chosen)
	return chosen.slice(0, count)


func _build_kind(kind: String, ctx: Dictionary) -> void:
	if kind in StretchesA.KINDS:
		StretchesA.build(kind, ctx)
	elif kind in StretchesB.KINDS:
		StretchesB.build(kind, ctx)
	elif kind in StretchesC.KINDS:
		StretchesC.build(kind, ctx)


func _set_stretch_active(ctx: Dictionary, on: bool) -> void:
	ctx.root.visible = on
	ctx.root.process_mode = Node.PROCESS_MODE_INHERIT if on else Node.PROCESS_MODE_DISABLED
	for rb in ctx.loose:
		if is_instance_valid(rb):
			rb.freeze = not on
			if on:
				rb.sleeping = false


func _activate_stretch(idx: int) -> void:
	if current_idx >= 0 and current_idx < stretches.size():
		var old: Dictionary = stretches[current_idx]
		for t in _active_things:
			if is_instance_valid(t):
				Yard.forget(t)
		_active_things.clear()
		for l in _active_lamps:
			if is_instance_valid(l):
				l.queue_free()
		_active_lamps.clear()
		if is_instance_valid(hero):
			hero.get_parent().remove_child(hero)
			hero.queue_free()
			hero = null
		_set_stretch_active(old, false)

	current_idx = idx
	var ctx: Dictionary = stretches[idx]
	seed(ctx.look_seed + 777)
	_set_stretch_active(ctx, true)
	Lib.style = ctx.realm.lib_style
	Items.Make.style = ctx.realm.lib_style

	# Build purely-visual horizon vista & framing pillars lazily on first entry so build(r) stays < 1.5 s!
	if not ctx.vista_built and DisplayServer.get_name() != "headless":
		ctx.vista_built = true
		var vp := Place.new()
		ctx.root.add_child(vp)
		var vr := RandomNumberGenerator.new()
		vr.seed = ctx.look_seed + 503
		vp.start(vr, {"style": ctx.realm.lib_style, "theme": ctx.realm.theme})
		_seed_place_mats(vp, ctx.realm, vr)
		Scenery.frame_start(vp, ctx.start_pos, 4.8, ctx.realm, vr, ctx.lamp_spots)
		var sp0_v: Vector3 = ctx.start_pos
		var gp_v: Vector3 = ctx.goal_pos
		Scenery.dress_vista(vp, ctx.realm, vr, sp0_v.lerp(gp_v, 0.5), ctx.span_z, ctx.kill_y, ctx.water_below)
		vp.done(false)

	var lr := RandomNumberGenerator.new()
	lr.seed = ctx.look_seed
	Look.dress(ctx.root, lr, ctx.look_cfg)

	for ls in ctx.lamp_spots:
		var lp := Look.lamp(ls[1], ctx.root, ls[0], {"power": ls[2]})
		_active_lamps.append(lp)

	var h_set := Themes.hero_settings(ctx.hero_cfg)
	hero = Hero.new("platformer", h_set)
	hero.position = ctx.start_pos
	hero.rotation.y = ctx.start_yaw
	ctx.root.add_child(hero)
	var org: Vector3 = ctx.origin
	var sp0: Vector3 = ctx.start_pos
	hero.checkpoint = org + sp0
	hero.checkpoint_face = ctx.start_yaw
	Yard.me = hero
	Yard.tall = hero.tall
	Yard.health = 1.0
	if is_instance_valid(Items.Base.keeper):
		Items.Base.keeper.folk = [hero]
		Items.Base.keeper.slow = 0
		Items.Base.keeper.home = hero.checkpoint
		Items.Base.keeper.home_yaw = ctx.start_yaw

	if is_instance_valid(cam):
		remove_child(cam)
		cam.free()
	cam = Cam.new(hero, ctx.cam_cfg)
	add_child(cam)
	if absf(ctx.bad_cam_yaw) > 0.01:
		cam.yaw = wrapf(ctx.start_yaw + ctx.bad_cam_yaw, -PI, PI)
		cam._physics_process(0.0)

	if is_instance_valid(hud):
		remove_child(hud)
		hud.free()
	hud = Hud.new(ctx.hud_style, ctx.hud_changes)
	add_child(hud)
	hud.left(total_stretches - idx, "left")
	hud.goal("%d/%d %s" % [idx + 1, total_stretches, ctx.goal_text])
	hud.mark(ctx.beacon, "beacon")

	Yard.spots.clear()
	Yard.here = ""
	for sp in ctx.spots:
		var p_loc: Vector3 = sp[1]
		Yard.spot(sp[0], org + p_loc, sp[2])
	for rd in ctx.roads:
		Yard.road(rd[0], rd[1], rd[2], rd[3], rd[4])
	for th in ctx.things:
		if is_instance_valid(th[0]):
			Yard.thing(th[0], th[1], th[2])
			_active_things.append(th[0])
	_fall_cool = 0.0


func _physics_process(d: float) -> void:
	if Yard.ended:
		return
	if _pending_next >= 0:
		var nxt := _pending_next
		_pending_next = -1
		_activate_stretch(nxt)
		return
	if current_idx < 0 or current_idx >= stretches.size() or not is_instance_valid(hero):
		return
	var ctx: Dictionary = stretches[current_idx]
	_fall_cool = maxf(0.0, _fall_cool - d)

	if ctx.tick_fn.is_valid():
		ctx.tick_fn.call(d, hero)

	var can_win := true
	if ctx.goal_open.is_valid():
		can_win = ctx.goal_open.call()
	ctx.beacon.open = can_win

	var org: Vector3 = ctx.origin
	var local_y: float = hero.global_position.y - org.y
	if local_y < ctx.kill_y and hero.mode != "dead" and _fall_cool <= 0.0:
		_fall_cool = 0.45
		var bite := lerpf(0.20, 0.30, Yard.hard)
		if Yard.health <= bite + 0.001:
			hero.die("fell from " + ctx.title)
		else:
			Yard.hurt(bite, "slipped off " + ctx.title)
			var sp0: Vector3 = ctx.start_pos
			hero.put(org + sp0, ctx.start_yaw)
			hero.safe = 0.8
			if ctx.reset_fn.is_valid():
				ctx.reset_fn.call()
			Look.burst("poof", hero.global_position + Vector3(0, 0.5, 0))
			if is_instance_valid(hud):
				hud.say("Back to the start")
		return

	if can_win and hero.mode != "dead":
		var gp: Vector3 = ctx.goal_pos
		var g_world: Vector3 = org + gp
		var off := hero.global_position - g_world
		if Vector2(off.x, off.z).length() < ctx.beacon.radius and absf(off.y) < 2.2:
			var rem: float = maxf(0.0, ctx.share - ctx.paid)
			if current_idx == total_stretches - 1:
				rem = maxf(0.0, 1.0 - Yard.progress)
			if rem > 0.0001:
				ctx.paid += rem
				Yard.gain(rem, "cleared " + ctx.title)
			Look.burst("confetti", g_world + Vector3(0, 1.5, 0))
			if current_idx + 1 >= total_stretches:
				Yard.over(true, "completed all %d stretches" % total_stretches)
			else:
				_pending_next = current_idx + 1


func wants() -> Array:
	if current_idx < 0 or current_idx >= stretches.size() or not is_instance_valid(hero):
		return []
	if is_instance_valid(hud) and hud.waiting():
		return [hud.want()]
	var ctx: Dictionary = stretches[current_idx]
	if ctx.want_fn.is_valid():
		var sw: Dictionary = ctx.want_fn.call(ctx, hero)
		if not sw.is_empty():
			return [sw]
	var org: Vector3 = ctx.origin
	var gp: Vector3 = ctx.goal_pos
	return [{
		"what": "stretch_%02d_beacon" % current_idx,
		"verb": "reach",
		"at": org + gp,
		"radius": 1.1,
	}]
