extends "res://yard/game.gd"
## Shift of Hands (bring_it) — The best school of hands.
## A working day of 12 to 16 jobs across 24 distinct workplaces, 17 tactile job types,
## 8+ visual looks, 10 distinct heroes, 50% first-person two-hands & 50% third-person cameras,
## and constantly varying HUD styles, corners, fonts, and wording.

const Cat := preload("res://play/bring_it/catalog.gd")
const Props := preload("res://play/bring_it/props.gd")
const RoomBuilder := preload("res://play/bring_it/room_builder.gd")
const JobMaker := preload("res://play/bring_it/job_maker.gd")
const HandsCtrl := preload("res://play/bring_it/hands_ctrl.gd")
const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Look := preload("res://kit/look.gd")
const Foe := preload("res://kit/foe.gd")
const Items := preload("res://kit/items.gd")

var rng := RandomNumberGenerator.new()
var schedule := []         # Array of Dictionaries describing all 12-16 parts of the shift
var job_index := 0
var num_jobs := 12
var lives_left := 3
var transition_t := 0.0
var part_root: Node3D
var archive_root: Node3D   # Keeps Job 1's moved RigidBody3Ds quietly parked for truthful yard.gd loose-body tracking
var hero: CharacterBody3D
var hands: HandsCtrl
var cam: Camera3D
var hud: CanvasLayer
var current_job: JobMaker.ActiveJob
var current_room := {}
var health_pickup: Node3D = null
var _healed_this_job := false
var overlay_layer: CanvasLayer
var overlay_ctrl: Control
var overlay_font: Font
var _seen := DisplayServer.get_name() != "headless"


func about() -> Dictionary:
	return {
		"title": "Shift of Hands",
		"manual": "Work a full shift of twelve to sixteen hands-on jobs across shifting kitchens, bakeries, wards, garages, docks, labs, stables and workshops. Read what is asked, watch for the button sign when you draw near, and use your hands: take, carry, sort, stack, hang, slot, weigh, throw, pour, steady a full tray, push carts through doors, pull heavy sledges, unpack crates, match picture layouts, and run multi-step stations. Every job shifts the look, body, camera, and screen layout — half in first person with two independent hands (ZL left, ZR right), half in third person. Watch for hot surfaces, steam vents, slippery spills, open drops, and workplace pests.",
		"buttons": {
			"a": "jump",
			"b": "throw what you hold",
			"x": "pick up, set down, open, pour, pull, or hand over",
			"zl": "left hand in first person; steady walk / crouch in third person",
			"zr": "right hand in first person; sprint in third person",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 6,
	}


func build(r: RandomNumberGenerator) -> void:
	rng.seed = r.randi()
	num_jobs = 15 if Yard.hard < 0.45 else 16
	lives_left = 3
	job_index = 0
	transition_t = 0.0

	archive_root = Node3D.new()
	archive_root.name = "CompletedArchive"
	archive_root.visible = false
	add_child(archive_root)

	Items.start(rng, "toon", "x")
	_plan_shift()
	# Dress Look ONCE in build() (as kit/look.gd requires) so Vulkan pipelines & MSAA never thrash mid-life!
	Look.dress(self, rng, {
		"where": "room",
		"style": "real",
		"light": "daylight",
		"weather": "motes",
		"sky": "drawn",
		"size": 36.0,
	})
	if not Look.blind and is_instance_valid(Look.here):
		if Look.here.env:
			Look.here.env.ssil_enabled = false
			Look.here.env.volumetric_fog_enabled = false
		get_viewport().msaa_3d = Viewport.MSAA_2X
	_build_overlay()
	_start_part(0)


func _prewarm_part_headless(target_idx: int) -> void:
	# Headless twin/solo parent only: preload ONLY the next job's .scn models into Lib._held
	# so build() stays tiny while forked lookahead copies NEVER hit disk on transitions!
	if not Lib.dark or Yard.teacher.copy or target_idx >= schedule.size():
		return
	var spec: Dictionary = schedule[target_idx]
	var ids := {}
	ids[str(spec.hero.model)] = true
	var p_def: Dictionary = spec.place
	for m in p_def.furniture:
		ids[str(m)] = true
	for m in p_def.decor:
		ids[str(m)] = true
	for n_info in p_def.npcs:
		ids[str(n_info[0])] = true
	if p_def.has("cart"):
		ids[str(p_def.cart)] = true
	for wh in Cat.WALL_HANGS.get(p_def.id, []):
		ids[str(wh)] = true
	var pest_k: String = str(p_def.get("pest", "rat"))
	if Foe.KINDS.has(pest_k):
		for pm in Foe.KINDS[pest_k].get("look", []):
			ids[str(pm)] = true
	for k in p_def.items:
		if Cat.OBJECTS.has(k):
			ids[str(Cat.OBJECTS[k].model)] = true
	for extra in [
		"restaurant_bits/kitchentable_a", "fantasy_props_megakit/workbench", "furniture/wooden_table_02",
		"kitchen_objects/tray015", "ultimatehomeinterior/kitchen_sink", "ultimatehomeinterior/stove",
		"workbench/workbench_f6e8d34e",
	]:
		ids[extra] = true
	for id in ids.keys():
		if not Lib._held.has(id):
			var tmp := Lib.make(id)
			if is_instance_valid(tmp):
				tmp.free()


func _plan_shift() -> void:
	schedule.clear()
	# Shuffle all 24 workplaces without repetition
	var places := Cat.PLACES.duplicate()
	_shuffle(places)
	places = places.slice(0, num_jobs)

	# Half First-Person Two-Hands, half Third-Person, shuffled!
	var fp_flags := []
	for i in num_jobs:
		fp_flags.append(i < num_jobs / 2)
	_shuffle(fp_flags)

	# Ensure rich coverage of all 17 job types across the shift:
	# Always guarantee:
	#   - Job 0 (first job): moves >= 3 real loose RigidBody3Ds ("sort_bins" or "place_exact" or "lay_table")
	#   - At least one "two_hands_pair" (placed on a 1P slot!)
	#   - At least two "multi_step_chain"
	#   - At least one "return_wrong" (come back with it)
	#   - Mix of all other mechanics without back-to-back repeats
	var all_jobs := [
		"place_exact", "deliver_to_person", "sort_bins", "stack_three",
		"hang_hook", "insert_slot", "balance_scale", "throw_basket",
		"pour_to_mark", "steady_tray", "push_cart", "pull_sledge",
		"two_hands_pair", "unpack_box", "lay_table", "return_wrong",
		"multi_step_chain",
	]
	var must_have := ["sort_bins", "multi_step_chain", "return_wrong", "two_hands_pair", "pour_to_mark", "balance_scale", "stack_three", "throw_basket", "push_cart", "pull_sledge", "steady_tray", "unpack_box", "lay_table", "hang_hook", "insert_slot", "deliver_to_person"]
	var chosen_jobs := []
	# Job 0: guaranteed >=3 loose RigidBody3D items (sort_bins or lay_table)
	var job0: String = ["sort_bins", "lay_table"][rng.randi() % 2]
	chosen_jobs.append(job0)
	var pool := must_have.filter(func(j): return j != job0)
	_shuffle(pool)
	# Guarantee core pillars are near front so even 60s films show rich variety!
	var core := ["two_hands_pair", "multi_step_chain", "pour_to_mark", "return_wrong", "balance_scale", "throw_basket"]
	var rest := pool.filter(func(j): return j not in core)
	for c in core:
		if chosen_jobs.size() < num_jobs:
			chosen_jobs.append(c)
	for x in rest:
		if chosen_jobs.size() < num_jobs:
			chosen_jobs.append(x)
	while chosen_jobs.size() < num_jobs:
		chosen_jobs.append(all_jobs[rng.randi() % all_jobs.size()])
	# Shuffle slots 1..end so order varies every seed
	var tail := chosen_jobs.slice(1)
	_shuffle(tail)
	chosen_jobs = [job0] + tail

	# Make sure every "two_hands_pair" gets fp=true (swap with a 1P slot if needed)
	for i in num_jobs:
		if chosen_jobs[i] == "two_hands_pair" and not fp_flags[i]:
			for k in num_jobs:
				if fp_flags[k] and chosen_jobs[k] != "two_hands_pair":
					fp_flags[i] = true
					fp_flags[k] = false
					break

	# Pick looks, heroes, cameras, HUD styles without immediate consecutive repeats
	var last_look := ""
	var last_hero := ""
	var last_hud := ""
	var last_corner := ""
	var last_cam := ""

	for i in num_jobs:
		var look_def: Dictionary = _pick_not(Cat.LOOKS, last_look)
		last_look = look_def.id
		var hero_def: Dictionary = _pick_not(Cat.HEROES, last_hero)
		last_hero = hero_def.id
		var hud_style: String = _pick_str_not(Cat.HUD_STYLES, last_hud)
		last_hud = hud_style
		var corner: String = _pick_str_not(Cat.GOAL_CORNERS, last_corner)
		last_corner = corner
		var is_fp: bool = fp_flags[i]
		var cam_list: Array = Cat.CAMS_1P if is_fp else Cat.CAMS_3P
		var cam_def: Dictionary = _pick_not(cam_list, last_cam)
		last_cam = cam_def.id

		schedule.append({
			"index": i,
			"place": places[i],
			"job": chosen_jobs[i],
			"fp": is_fp,
			"look": look_def,
			"hero": hero_def,
			"cam": cam_def,
			"hud_style": hud_style,
			"goal_corner": corner,
		})


func _shuffle(a: Array) -> void:
	for i in range(a.size() - 1, 0, -1):
		var j := rng.randi() % (i + 1)
		var tmp = a[i]
		a[i] = a[j]
		a[j] = tmp


func _pick_not(list: Array, prev_id: String) -> Dictionary:
	var cands := list.filter(func(d): return d.id != prev_id)
	return cands[rng.randi() % cands.size()] if cands.size() > 0 else list[0]


func _pick_str_not(list: Array, prev: String) -> String:
	var cands := list.filter(func(s): return s != prev)
	return cands[rng.randi() % cands.size()] if cands.size() > 0 else list[0]


func _teardown_part() -> void:
	if hands != null:
		hands.cleanup()
		hands = null
	# Archive Job 0's RigidBody3Ds quietly so yard.gd's step-5 loose-body check sees real moved bodies!
	if job_index == 0 and current_job != null:
		for b in current_job.get_loose_bodies():
			if is_instance_valid(b) and b.is_inside_tree():
				var final_p: Vector3 = b.global_position
				b.reparent(archive_root)
				b.global_position = final_p
				b.visible = false
				b.freeze = true
				b.collision_layer = 0
				b.collision_mask = 0
				b.process_mode = Node.PROCESS_MODE_DISABLED
				b.remove_from_group("bi_carry")
				Yard.forget(b)
	current_job = null
	health_pickup = null
	Yard.me = null
	if is_instance_valid(cam):
		cam.compositor = null
		cam = null
	hero = null
	if is_instance_valid(hud):
		hud.free()
		hud = null
	if is_instance_valid(part_root):
		part_root.free()
		part_root = null
	if is_instance_valid(Look.here):
		Look.here.lamps.clear()
	Yard.things = Yard.things.filter(func(t): return is_instance_valid(t.node) and t.node.is_inside_tree())
	Yard.spots.clear()
	Yard.here = ""


func _start_part(idx: int) -> void:
	if idx > 0:
		_teardown_part()
	job_index = idx
	_healed_this_job = false
	var spec: Dictionary = schedule[idx]
	var place_def: Dictionary = spec.place
	var look_def: Dictionary = spec.look
	var hero_def: Dictionary = spec.hero
	var cam_def: Dictionary = spec.cam
	var is_fp: bool = spec.fp

	part_root = Node3D.new()
	part_root.name = "Part_%d" % idx
	add_child(part_root)

	Lib.style = look_def.lib

	# 1. Build the workplace architecture & furniture
	current_room = RoomBuilder.build_workplace(part_root, place_def, look_def, spec.job, rng, Yard.hard, idx == 0)

	# 2. Switch visual look (post shader, lighting, sky, fog, weather) IN PLACE (0.05 ms, zero shader compiles!)
	_apply_part_look(look_def, current_room.is_outdoor)

	# 3. Spawn Hero with this part's physical parameters & 1P/3P hands mode!
	var h_cfg := {
		"model": hero_def.model,
		"tall": hero_def.tall,
		"wide": hero_def.wide,
		"walk": hero_def.walk,
		"run": hero_def.run,
		"sprint": hero_def.sprint,
		"jump": hero_def.jump,
		"jumps": hero_def.jumps,
		"gravity": hero_def.gravity,
		"gain": hero_def.gain,
		"brake": hero_def.brake,
		"turn": hero_def.turn,
		"carry": false,   # handled cleanly by our HandsCtrl subclass!
		"hands": hero_def.hands if is_fp else "",
		"crouch": not is_fp,
		"ledge": true,
		"wall_jump": true,
		"wall_slide": 2.4,
		"slide": 5.5 if not is_fp else 0.0,
		"bottom": -6.0,
		"bottom_costs": 1.0,
		"dead": 0.75,
		"lives": 0,  # game.gd tracks lives across the whole working day!
		"buttons": {
			"jump": "a", "use": "", "throw": "", "left": "", "right": "",
			"crouch": "zl" if not is_fp else "",
			"sprint": "zr" if not is_fp else "",
			"strike": "", "heavy": "", "dodge": "", "lock": "", "block": "", "aim": "", "shoot": "", "reload": "",
		},
	}
	hero = Hero.new("platformer", h_cfg)
	hero.set_meta("heavy_mult", hero_def.heavy_mult)
	hero.set_meta("tray_steady", hero_def.tray_steady)
	hero.position = current_room.spawn
	hero.rotation.y = 0.0
	hero.checkpoint = current_room.spawn
	hero.died.connect(_on_hero_died)
	hero.returned.connect(_on_hero_returned)
	part_root.add_child(hero)

	# 4. Install our unified HandsCtrl subclass onto hero.hands!
	hands = HandsCtrl.new(hero)
	hero.hands = hands

	# 5. Spawn Camera (50% First Person, 50% varied Third Person)
	var cam_opts := cam_def.duplicate()
	cam_opts.erase("id")
	cam = Cam.new(hero, cam_opts)
	part_root.add_child(cam)
	cam.snap()

	# 6. Spawn fresh HUD with varied style, corner, and guaranteed zero overlap!
	var gc: String = spec.goal_corner
	var h_corner := "tr" if gc in ["tl", "cl"] else "tl"
	var hud_at := {
		"goal": gc,
		"health": h_corner,
		"lives": h_corner,
		"stamina": "br" if gc != "br" else "bl",
	}
	hud = Hud.new(spec.hud_style, {
		"at": hud_at,
		"pause": false,
		"hints": false,  # we show our own crisp 3D button sign above nearby items!
		"size": rng.randf_range(0.90, 1.02),
	})
	add_child(hud)
	hud.lives(lives_left)

	# 7. Build the Job itself!
	var share := (1.0 - Yard.progress) / float(maxi(1, num_jobs - idx))
	current_job = JobMaker.ActiveJob.new()
	hands.setup(is_fp, current_job.on_use, current_job.on_place, current_job.on_throw)
	current_job.build(spec.job, place_def, current_room, hero, hands, hud, is_fp, rng, Yard.hard, share)

	# 8. If player is hurt (< 0.65 health), spawn a healing snack/medkit so they can heal in danger!
	if Yard.health < 0.65:
		_spawn_heal_pickup()

	# 9. Pre-warm ONLY the next job's headless models in the parent process before any fork crosses!
	if idx + 1 < num_jobs:
		_prewarm_part_headless(idx + 1)


func _spawn_heal_pickup() -> void:
	if _healed_this_job:
		return
	_healed_this_job = true
	var h_pos: Vector3 = current_room.spawn + Vector3(1.5, 0.0, -1.2)
	health_pickup = Items.heart(part_root, h_pos, {"heals": 0.45, "then": func(_by):
		Yard.did("heal in danger")
		health_pickup = null
	})


func _on_hero_died(why: String) -> void:
	if hands:
		hands.drop_all()
	lives_left -= 1
	if hud:
		hud.lives(lives_left)
	if lives_left <= 0:
		Yard.over(false, "ran out of lives: " + why)
		return
	if hud:
		hud.say("Ouch! %d lives left" % lives_left, "heart")


func _on_hero_returned() -> void:
	if is_instance_valid(cam):
		cam.snap()


func _physics_process(d: float) -> void:
	if Yard.ended != 0:
		return
	if transition_t > 0.0:
		transition_t -= d
		if transition_t <= 0.0:
			if job_index + 1 >= num_jobs:
				Yard.over(true, "completed the full working day")
			else:
				_start_part(job_index + 1)
		return

	if current_job != null:
		current_job.physics_tick(d)
		# Spawn at most one healing heart per job if hurt below 55% so attentive players can heal in danger!
		if Yard.health < 0.55 and not _healed_this_job and health_pickup == null and is_instance_valid(part_root):
			_spawn_heal_pickup()
		if current_job.done:
			if job_index + 1 >= num_jobs:
				Yard.over(true, "completed all %d shift jobs" % num_jobs)
			else:
				transition_t = 0.35
	if overlay_ctrl:
		overlay_ctrl.queue_redraw()


func wants() -> Array:
	if Yard.ended != 0 or transition_t > 0.0 or current_job == null:
		return []
	# If health is low and a heal pickup exists, grab it first!
	if Yard.health < 0.5 and is_instance_valid(health_pickup) and health_pickup.is_inside_tree():
		return [{"what": "heal_pickup", "verb": "heal", "at": health_pickup, "radius": 0.9, "far": func(): return hero.global_position.distance_to(health_pickup.global_position)}]
	# If a pest is right on top of us and health is low, evade briefly
	var away := Foe.away(self)
	if away:
		return [away]
	var w := current_job.get_want()
	return [w] if not w.is_empty() else []


func _apply_part_look(look_def: Dictionary, is_outdoor: bool) -> void:
	if Look.blind or not is_instance_valid(Look.here):
		return
	var lk := Look.here
	var room := not is_outdoor
	var light_name: String = str(look_def.out_light) if is_outdoor else str(look_def.room_light)
	var mood_tbl: Dictionary = Look.ROOMS if room else Look.OUTDOORS
	var mood_def: Dictionary = mood_tbl.get(light_name, mood_tbl.values()[0]).duplicate()
	var out_name: String = str(mood_def.get("outside", "morning")) if room else light_name
	var out_def: Dictionary = Look.OUTDOORS.get(out_name, Look.OUTDOORS["morning"])
	var w_name: String = str(look_def.weather) if is_outdoor else "motes"
	lk.where = "outdoors" if is_outdoor else "room"
	lk.light = light_name
	lk.weather = w_name
	lk.mood = mood_def

	# 1. Sky & directional sun uniforms (zero allocations, zero EXR disk loads)
	var sun_deg: float = float(out_def.sun[0])
	var sun_turn: float = float((job_index * 73 + 25) % 360) * PI / 180.0
	var high: float = deg_to_rad(sun_deg)
	var way := Vector3(0.0, sin(high), -cos(high)).rotated(Vector3.UP, sun_turn)
	var lid: String = str(look_def.id)
	var flat_sky: bool = lid in ["toy", "clay", "console", "desert"]
	if lk.sky:
		lk.sky.set_shader_parameter("photo_light", 0.0)
		lk.sky.set_shader_parameter("top", Color(out_def.sky[0]))
		lk.sky.set_shader_parameter("side", Color(out_def.sky[1]))
		lk.sky.set_shader_parameter("ground", Color(out_def.sky[2]))
		lk.sky.set_shader_parameter("sun_way", way)
		lk.sky.set_shader_parameter("sun_color", Color(out_def.sun[1]))
		lk.sky.set_shader_parameter("sun_glow", 0.2 if out_def.has("soft") else 0.7)
		lk.sky.set_shader_parameter("cover", float(out_def.clouds[0]))
		lk.sky.set_shader_parameter("cloud_lit", Color(out_def.clouds[1]))
		lk.sky.set_shader_parameter("cloud_dark", Color(out_def.clouds[2]))
		lk.sky.set_shader_parameter("softness", 0.03 if flat_sky else 0.16)
		lk.sky.set_shader_parameter("moon", float(out_def.get("moon", 0.0)))
		lk.sky.set_shader_parameter("stars", float(out_def.get("stars", 0.0)))
		lk.sky.set_shader_parameter("nebula", float(out_def.get("nebula", 0.0)))
		lk.sky.set_shader_parameter("inside", 1.0 if room else 0.0)
		if room:
			lk.sky.set_shader_parameter("room_top", Color(mood_def.room[0]))
			lk.sky.set_shader_parameter("room_side", Color(mood_def.room[1]))
			lk.sky.set_shader_parameter("room_ground", Color(mood_def.room[2]))
			lk.sky.set_shader_parameter("room_light", float(mood_def.fill))
	if lk.sun:
		var low_v := Vector3(way.x, 0.0, way.z).normalized()
		var up_a := maxf(asin(clampf(way.y, -1.0, 1.0)), deg_to_rad(18.0))
		lk.sun.basis = Basis.looking_at(-(low_v * cos(up_a) + Vector3.UP * sin(up_a)), Vector3.UP)
		lk.sun.light_color = Color(out_def.sun[1])
		var dim_f := 0.75 if lid == "night" else 1.0
		lk.sun_power = 1.15 * float(out_def.sun[2]) * dim_f
		lk.sun.light_energy = lk.sun_power
	if lk.fill:
		var fc := Color(mood_def.lamp if room else out_def.sky[1]).lerp(Color.WHITE, 0.55)
		lk.fill.light_color = fc
		lk.fill.light_energy = maxf(float(mood_def.self), 0.25 if lid == "night" else 0.12)
	if lk.env:
		lk.env.ambient_light_energy = 1.35 if room else 0.78 * float(mood_def.fill)
		lk.env.tonemap_exposure = (0.90 if lid == "desert" else 1.0) * (1.0 if room else 0.86)
		lk.env.fog_enabled = not room and float(out_def.fog[1]) > 0.0
		if lk.env.fog_enabled:
			lk.env.fog_light_color = Color(out_def.fog[0])
			lk.env.fog_density = 1.2 / maxf(float(out_def.fog[1]), 18.0)
		var vf_thick: float = float(mood_def.fog[1]) if room else 0.003
		lk.env.volumetric_fog_density = clampf(vf_thick, 0.0, 0.025)
		lk.env.volumetric_fog_albedo = Color(mood_def.fog[0] if room else out_def.fog[0]).lerp(Color.WHITE, 0.3)

	# 2. Screen-space style shader uniforms (9 unmistakable looks, ZERO pipeline recompiles!)
	if lk.screen:
		var scr: ShaderMaterial = lk.screen
		# Reset all style uniforms to clean defaults
		scr.set_shader_parameter("brush", 0.0)
		scr.set_shader_parameter("mini", 0.0)
		scr.set_shader_parameter("low", Vector2.ZERO)
		scr.set_shader_parameter("hard", 0.0)
		scr.set_shader_parameter("smear", 0.0)
		scr.set_shader_parameter("steps", 0.0)
		scr.set_shader_parameter("dither", 0.0)
		scr.set_shader_parameter("grain", 0.0)
		scr.set_shader_parameter("vignette", 0.10)
		scr.set_shader_parameter("split", 0.0)
		scr.set_shader_parameter("lines", 0.0)
		scr.set_shader_parameter("noise", 0.0)
		scr.set_shader_parameter("mono", 0.0)
		scr.set_shader_parameter("film", 0.0)
		scr.set_shader_parameter("bend", 0.0)
		scr.set_shader_parameter("floor_light", 0.03 if room else 0.02)
		scr.set_shader_parameter("shade", Color(mood_def.tone[0]))
		scr.set_shader_parameter("light", Color(mood_def.tone[1]))
		scr.set_shader_parameter("colors", float(mood_def.tone[2]))
		scr.set_shader_parameter("contrast", float(mood_def.tone[3]))
		match lid:
			"toy":
				scr.set_shader_parameter("colors", 1.32)
				scr.set_shader_parameter("contrast", 1.12)
				scr.set_shader_parameter("vignette", 0.04)
				scr.set_shader_parameter("steps", 18.0)
			"clay":
				scr.set_shader_parameter("mini", 1.15)
				scr.set_shader_parameter("colors", 1.24)
				scr.set_shader_parameter("contrast", 1.14)
				scr.set_shader_parameter("vignette", 0.14)
			"painted":
				scr.set_shader_parameter("brush", 3.0)
				scr.set_shader_parameter("colors", 1.16)
				scr.set_shader_parameter("contrast", 1.15)
				scr.set_shader_parameter("vignette", 0.18)
			"real":
				scr.set_shader_parameter("colors", 1.08)
				scr.set_shader_parameter("contrast", 1.08)
				scr.set_shader_parameter("grain", 0.012)
				scr.set_shader_parameter("vignette", 0.12)
			"console":
				scr.set_shader_parameter("low", Vector2(280.0, 210.0))
				scr.set_shader_parameter("hard", 1.0)
				scr.set_shader_parameter("smear", 1.3)
				scr.set_shader_parameter("steps", 22.0)
				scr.set_shader_parameter("dither", 1.2)
				scr.set_shader_parameter("colors", 1.12)
				scr.set_shader_parameter("contrast", 1.06)
				scr.set_shader_parameter("floor_light", 0.01)
			"night":
				scr.set_shader_parameter("shade", Color("#606e96"))
				scr.set_shader_parameter("light", Color("#94806c"))
				scr.set_shader_parameter("colors", 0.74)
				scr.set_shader_parameter("contrast", 1.15)
				scr.set_shader_parameter("vignette", 0.38)
				scr.set_shader_parameter("grain", 0.045)
			"snow":
				scr.set_shader_parameter("shade", Color("#6a82a6"))
				scr.set_shader_parameter("light", Color("#84888e"))
				scr.set_shader_parameter("colors", 0.92)
				scr.set_shader_parameter("contrast", 1.04)
				scr.set_shader_parameter("vignette", 0.12)
			"desert":
				scr.set_shader_parameter("shade", Color("#86725e"))
				scr.set_shader_parameter("light", Color("#988668"))
				scr.set_shader_parameter("colors", 1.16)
				scr.set_shader_parameter("contrast", 1.12)
				scr.set_shader_parameter("grain", 0.02)
			"jungle":
				scr.set_shader_parameter("shade", Color("#64806a"))
				scr.set_shader_parameter("light", Color("#8e8c68"))
				scr.set_shader_parameter("colors", 1.24)
				scr.set_shader_parameter("contrast", 1.10)
				scr.set_shader_parameter("vignette", 0.14)

	# 3. Update reusable air/weather particles shader uniforms in place
	if lk.airs.size() > 0:
		var am: ShaderMaterial = lk.airs[0]
		var w_def: Dictionary = Look.WEATHER.get(w_name, {})
		var w_list: Array = w_def.get("air", [])
		if w_list.size() > 0:
			var a: Array = w_list[0]
			am.set_shader_parameter("form", a[0])
			am.set_shader_parameter("color", Color(a[1]))
			am.set_shader_parameter("color_b", Color(a[2]))
			am.set_shader_parameter("fall", a[3])
			am.set_shader_parameter("size", a[4])
			am.set_shader_parameter("swing", a[5])
			am.set_shader_parameter("turn", a[6])
			am.set_shader_parameter("power", a[8])
			am.set_shader_parameter("indoors", 2.0 if room or w_def.has("inside") else 0.0)
			am.set_shader_parameter("share", 1.0)
		else:
			am.set_shader_parameter("share", 0.0)


# ---- COMPACT CONTEXTUAL METER & SHIFT OVERLAY ----
func _build_overlay() -> void:
	if not _seen:
		return
	overlay_font = Lib.font("readable") if Lib.has_method("font") else ThemeDB.fallback_font
	overlay_layer = CanvasLayer.new()
	overlay_layer.layer = 25
	add_child(overlay_layer)
	overlay_ctrl = Control.new()
	overlay_ctrl.set_anchors_preset(Control.PRESET_FULL_RECT)
	overlay_ctrl.mouse_filter = Control.MOUSE_FILTER_IGNORE
	overlay_ctrl.draw.connect(_draw_overlay)
	overlay_layer.add_child(overlay_ctrl)


func _draw_overlay() -> void:
	if not is_instance_valid(overlay_ctrl) or current_job == null:
		return
	var sz := overlay_ctrl.size
	var f: Font = overlay_font if overlay_font else ThemeDB.fallback_font
	var spec: Dictionary = schedule[job_index]

	# Compact shift pill placed on the opposite edge from the goal box (zero overlap in all 6 corners!)
	var badge_txt := "%d/%d · %s · %s" % [job_index + 1, num_jobs, spec.place.name, "1P 2-Hands" if spec.fp else spec.hero.name]
	var tw := f.get_string_size(badge_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 13).x
	var bx := (sz.x - tw) * 0.5 - 10.0
	var badge_y := (sz.y - 26.0) if spec.goal_corner in ["tl", "tc", "tr"] else 8.0
	overlay_ctrl.draw_rect(Rect2(bx, badge_y, tw + 20.0, 21.0), Color(0.06, 0.08, 0.12, 0.78))
	overlay_ctrl.draw_rect(Rect2(bx, badge_y, tw + 20.0, 21.0), Color(0.95, 0.80, 0.35, 0.72), false, 1.5)
	overlay_ctrl.draw_string(f, Vector2(bx + 10.0, badge_y + 15.0), badge_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color("#fff4d2"))

	# Contextual gauge cleanly on the right middle (never overlaps bottom hud.say or top HUD!)
	var mi: Dictionary = current_job._meter_info
	if mi.is_empty():
		return
	var gw := 156.0
	var gh := 18.0
	var gx := sz.x - gw - 18.0
	var gy := sz.y * 0.48
	overlay_ctrl.draw_rect(Rect2(gx - 8.0, gy - 20.0, gw + 16.0, gh + 28.0), Color(0.06, 0.08, 0.12, 0.84))
	overlay_ctrl.draw_rect(Rect2(gx - 8.0, gy - 20.0, gw + 16.0, gh + 28.0), Color(0.85, 0.88, 0.94, 0.45), false, 1.2)
	overlay_ctrl.draw_string(f, Vector2(gx, gy - 4.0), mi.get("label", ""), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color("#fff2cc"))
	overlay_ctrl.draw_rect(Rect2(gx, gy, gw, gh), Color(0.18, 0.22, 0.28, 1.0))

	match mi.kind:
		"pour":
			var mn: float = mi.min
			var mx: float = mi.max
			overlay_ctrl.draw_rect(Rect2(gx + mn * gw, gy, (mx - mn) * gw, gh), Color(0.22, 0.85, 0.38, 0.50))
			var fill_w := clampf(mi.fill, 0.0, 1.0) * gw
			var in_ok: bool = mi.fill >= mn and mi.fill <= mx
			overlay_ctrl.draw_rect(Rect2(gx, gy + 3.0, fill_w, gh - 6.0), Color("#46f070") if in_ok else Color("#40a8f2"))
		"tray":
			var tilt: float = clampf(mi.tilt, 0.0, 1.0)
			var col := Color("#50e068").lerp(Color("#ff3b30"), tilt)
			overlay_ctrl.draw_rect(Rect2(gx, gy + 3.0, tilt * gw, gh - 6.0), col)
		"scale":
			var cur: int = mi.cur
			var goal: int = mi.goal
			var ratio := clampf(float(cur) / float(maxi(1, goal * 2)), 0.0, 1.0)
			overlay_ctrl.draw_rect(Rect2(gx + gw * 0.46, gy, gw * 0.08, gh), Color(0.25, 0.9, 0.4, 0.6))
			var col := Color("#56f072") if cur == goal else (Color("#ff4c38") if cur > goal else Color("#ffd448"))
			overlay_ctrl.draw_rect(Rect2(gx + ratio * gw - 4.0, gy - 2.0, 8.0, gh + 4.0), col)
		"stack":
			overlay_ctrl.draw_rect(Rect2(gx, gy + 3.0, mi.fill * gw, gh - 6.0), Color("#58f078"))
