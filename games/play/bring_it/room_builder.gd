extends RefCounted
## Procedural multi-shape workplace architecture & furnishing builder for bring_it.
## Uses kit/place.gd (Place) to build richly detailed, textured, well-lit 3D rooms
## with moldings, wall art, windows, lamps, exterior scenery, furniture, ramps, and truthful Yard roads.

const Place := preload("res://kit/place.gd")
const Look := preload("res://kit/look.gd")
const Cat := preload("res://play/bring_it/catalog.gd")
const Props := preload("res://play/bring_it/props.gd")
const Foe := preload("res://kit/foe.gd")

static var _surf_cache := {}


static func _prime_surface(p: Place, lib_style: String, words: String) -> void:
	if words == "":
		return
	var key := "%s|%s" % [lib_style, words]
	if _surf_cache.has(key):
		p.give(words, _surf_cache[key])
	else:
		_surf_cache[key] = p.surface(words)


static func build_workplace(parent: Node3D, place_def: Dictionary, look_def: Dictionary, job_kind: String, r: RandomNumberGenerator, hard_lvl: float, ensure_hazard := false) -> Dictionary:
	var root := Node3D.new()
	root.name = "Workplace_" + place_def.id
	parent.add_child(root)

	var p := Place.new()
	root.add_child(p)
	p.start(r, {"style": look_def.lib})

	# Choose architectural layout based on job needs + randomness
	var layout := "wide_bay"
	if job_kind == "push_cart" or (job_kind == "multi_step_chain" and str(place_def.chain) == "unlock_fetch"):
		layout = "split_door"
	elif place_def.get("open_edge", false) and job_kind not in ["hang_hook", "insert_slot", "push_cart"]:
		layout = "open_deck"
	else:
		var opts := ["wide_bay", "island_hall", "raised_deck", "wide_bay", "island_hall"]
		if job_kind in ["throw_basket", "pull_sledge"]:
			opts = ["wide_bay", "raised_deck"]
		layout = opts[r.randi() % opts.size()]

	# Generous studio-proportioned room dimensions with tall ceilings for clean 3P camera clearance!
	var half_w := r.randf_range(5.6, 6.6) if layout != "split_door" else r.randf_range(5.8, 6.8)
	var half_d := r.randf_range(5.6, 6.6) if layout != "split_door" else r.randf_range(6.8, 7.6)
	var room_h := r.randf_range(4.5, 5.2)
	var floor_s: String = place_def.floor
	var wall_s: String = place_def.wall
	var trim_s: String = place_def.trim
	var ceil_s: String = place_def.ceil
	var is_outdoor: bool = place_def.get("outdoor", false) or layout == "open_deck"
	var rug_s := "carpet" if place_def.id in ["library", "stage", "music_studio", "tailor", "toy_shop", "ski_lodge"] else ("straw mat" if place_def.id in ["caravan", "stable", "greenhouse"] else "mosaic tiles")

	# Reuse processed surface materials across rooms (avoids re-decompressing 2K textures on CPU every job!)
	var lib_tag: String = str(look_def.lib)
	for sw in [floor_s, wall_s, trim_s, ceil_s, rug_s, "metal #e0a820", "marble #4a9ae0", "marble #2a2c34", "marble #1b5e8a", "wood #4a3828", "snow", "sand", "grass", "asphalt", "concrete"]:
		_prime_surface(p, lib_tag, sw)

	# 1. Floor slab & patterned centerpiece rug/mat (Place.box at = middle of UNDERSIDE!)
	p.box(Vector3(0, -0.5, 0), Vector3(half_w * 2.0 + 0.8, 0.5, half_d * 2.0 + 0.8), floor_s)
	if layout != "split_door":
		p.box(Vector3(0, 0.002, 0.1), Vector3(half_w * 0.92, 0.014, half_d * 0.78), rug_s, 0.0, "b", false)
	else:
		p.box(Vector3(0, 0.002, half_d * 0.45), Vector3(half_w * 0.82, 0.014, half_d * 0.42), rug_s, 0.0, "b", false)
		p.box(Vector3(0, 0.002, -half_d * 0.52), Vector3(half_w * 0.82, 0.014, half_d * 0.42), rug_s, 0.0, "b", false)

	# 2. Walls with baseboards, chair rails, upper cornice, vertical pilasters & windows!
	var wall_t := 0.36
	var open_back := layout == "open_deck"
	var win_defs := []

	# North wall (-z)
	if not open_back:
		p.box(Vector3(0, 0.0, -half_d - wall_t * 0.5), Vector3(half_w * 2.0 + wall_t * 2.0, room_h, wall_t), wall_s)
		p.box(Vector3(0, 0.0, -half_d + 0.04), Vector3(half_w * 2.0, 0.18, 0.08), trim_s, 0.0, "b", false)
		p.box(Vector3(0, 0.94, -half_d + 0.03), Vector3(half_w * 2.0, 0.09, 0.06), trim_s, 0.0, "b", false)
		p.box(Vector3(0, room_h - 0.16, -half_d + 0.05), Vector3(half_w * 2.0, 0.16, 0.10), trim_s, 0.0, "b", false)
		win_defs.append([Vector3(-half_w * 0.46, 2.45, -half_d + 0.05), 0.0])
		win_defs.append([Vector3(half_w * 0.46, 2.45, -half_d + 0.05), 0.0])
	else:
		# Open deck railings flanking a wide open drop edge (real fall hazard!)
		for sx in [-1.0, 1.0]:
			p.box(Vector3(sx * (half_w * 0.66), 0.0, -half_d + 0.1), Vector3(half_w * 0.58, 1.05, 0.14), trim_s)
		p.box(Vector3(0, 0.003, -half_d + 0.16), Vector3(half_w * 0.68, 0.03, 0.24), "metal #e0a820", 0.0, "b", false)

	# South wall (+z)
	p.box(Vector3(0, 0.0, half_d + wall_t * 0.5), Vector3(half_w * 2.0 + wall_t * 2.0, room_h, wall_t), wall_s)
	p.box(Vector3(0, 0.0, half_d - 0.04), Vector3(half_w * 2.0, 0.18, 0.08), trim_s, 0.0, "b", false)
	p.box(Vector3(0, 0.94, half_d - 0.03), Vector3(half_w * 2.0, 0.09, 0.06), trim_s, 0.0, "b", false)

	# West (-x) & East (+x) walls
	for sx in [-1.0, 1.0]:
		var wx: float = sx * (half_w + wall_t * 0.5)
		p.box(Vector3(wx, 0.0, 0), Vector3(wall_t, room_h, half_d * 2.0), wall_s)
		p.box(Vector3(sx * (half_w - 0.04), 0.0, 0), Vector3(0.08, 0.18, half_d * 2.0), trim_s, 0.0, "b", false)
		p.box(Vector3(sx * (half_w - 0.03), 0.94, 0), Vector3(0.06, 0.09, half_d * 2.0), trim_s, 0.0, "b", false)
		p.box(Vector3(sx * (half_w - 0.05), room_h - 0.16, 0), Vector3(0.10, 0.16, half_d * 2.0), trim_s, 0.0, "b", false)
		win_defs.append([Vector3(sx * (half_w - 0.05), 2.45, -half_d * 0.18), -PI * 0.5 * sx])

	# Corner & mid-wall vertical pilasters + ceiling beams
	for sx in [-1.0, 1.0]:
		for sz in [-1.0, 0.0, 1.0]:
			if sz == 0.0 and layout == "split_door":
				continue
			p.box(Vector3(sx * (half_w - 0.12), 0.0, sz * (half_d - 0.12)), Vector3(0.26, room_h, 0.26), trim_s)
	if not is_outdoor:
		p.box(Vector3(0, room_h, 0), Vector3(half_w * 2.0 + 0.8, 0.36, half_d * 2.0 + 0.8), ceil_s)
		for bz in [-half_d * 0.55, 0.0, half_d * 0.55]:
			p.beam(Vector3(-half_w, room_h - 0.14, bz), Vector3(half_w, room_h - 0.14, bz), 0.22, 0.26, trim_s)
	else:
		_build_exterior_scenery(p, place_def, half_w, half_d, r)

	# 3. Layout-specific architectural features
	var door_node: Props.WorkDoor = null
	var door_pos := Vector3.INF
	var raised_pos := Vector3.INF
	var raised_h := 0.0
	var island_box := AABB()
	var room_zones := {}

	if layout == "split_door":
		var door_x := r.randf_range(-1.1, 1.1)
		var wall_z := -0.35
		var door_w := 2.6
		var left_end := door_x - door_w * 0.5
		var right_start := door_x + door_w * 0.5
		if left_end > -half_w + 0.2:
			var lw := left_end - (-half_w)
			p.box(Vector3(-half_w + lw * 0.5, 0.0, wall_z), Vector3(lw, room_h, 0.34), wall_s)
		if right_start < half_w - 0.2:
			var rw := half_w - right_start
			p.box(Vector3(right_start + rw * 0.5, 0.0, wall_z), Vector3(rw, room_h, 0.34), wall_s)
		p.box(Vector3(door_x, 2.48, wall_z), Vector3(door_w + 0.1, maxf(0.4, room_h - 2.48), 0.34), wall_s)
		door_pos = Vector3(door_x, 0.0, wall_z)
		door_node = Props.WorkDoor.new()
		root.add_child(door_node)
		var locked: bool = (job_kind == "multi_step_chain" and str(place_def.chain) == "unlock_fetch")
		door_node.setup(door_pos, 0.0, door_w - 0.1, 2.42, locked)
		room_zones.south_center = Vector3(0.0, 0.0, half_d * 0.50)
		room_zones.north_center = Vector3(0.0, 0.0, -half_d * 0.54)
		room_zones.door = door_pos
	elif layout == "raised_deck":
		var side_x := 1.0 if r.randf() < 0.5 else -1.0
		raised_h = 0.80
		var deck_w := 2.7
		var deck_d := half_d * 1.1
		var deck_cx := side_x * (half_w - deck_w * 0.5 - 0.12)
		var deck_cz := -half_d * 0.22
		p.box(Vector3(deck_cx, 0.0, deck_cz), Vector3(deck_w, raised_h, deck_d), trim_s)
		var ramp_len := 2.2
		var ramp_z := deck_cz + deck_d * 0.5 + ramp_len * 0.5
		for st in 12:
			var t := float(st + 1) / 12.0
			var sy := raised_h * t
			var sz := deck_cz + deck_d * 0.5 + ramp_len * (1.0 - t)
			p.box(Vector3(deck_cx, 0.0, sz), Vector3(deck_w * 0.78, sy, ramp_len / 11.0 + 0.08), trim_s)
		raised_pos = Vector3(deck_cx, raised_h, deck_cz - 0.35)
		room_zones.raised = raised_pos
		room_zones.ramp_foot = Vector3(deck_cx, 0.0, ramp_z + ramp_len * 0.5 + 0.35)
		room_zones.ramp_top = Vector3(deck_cx, raised_h, deck_cz + deck_d * 0.40)
	elif layout == "island_hall":
		# Real textured Lib island table / workbench in the middle (never an ugly plain block!)
		var island_models := ["restaurant_bits/kitchentable_a", "fantasy_props_megakit/workbench", "furniture/wooden_table_02"]
		var i_mid: String = island_models[r.randi() % island_models.size()]
		p.prop([i_mid], Vector3(0, 0, -0.35), 0.0, 0.86, "box")
		island_box = AABB(Vector3(-0.95, 0, -1.15), Vector3(1.9, 0.88, 1.6))
		room_zones.island_top = Vector3(0, 0.88, -0.35)

	# 4. Rich perimeter furnishing + secondary clutter + wall-hung art!
	var furn_list: Array = place_def.furniture
	var decor_list: Array = place_def.decor
	var wall_slots := []
	if not open_back:
		wall_slots.append([Vector3(-half_w + 1.45, 0, -half_d + 0.72), 0.0])
		wall_slots.append([Vector3(half_w - 1.45, 0, -half_d + 0.72), 0.0])
	wall_slots.append([Vector3(-half_w + 0.72, 0, -half_d * 0.36), -PI * 0.5])
	wall_slots.append([Vector3(-half_w + 0.72, 0, half_d * 0.32), -PI * 0.5])
	wall_slots.append([Vector3(half_w - 0.72, 0, -half_d * 0.36), PI * 0.5])
	wall_slots.append([Vector3(half_w - 0.72, 0, half_d * 0.32), PI * 0.5])
	wall_slots.append([Vector3(-half_w + 1.55, 0, half_d - 0.72), PI])
	wall_slots.append([Vector3(half_w - 1.55, 0, half_d - 0.72), PI])

	var reserved_pts := [Vector3(0, 0, half_d - 1.3)]
	if door_pos != Vector3.INF:
		reserved_pts.append(door_pos)
	if raised_pos != Vector3.INF:
		reserved_pts.append(raised_pos)
		reserved_pts.append(room_zones.ramp_foot)

	var placed_furn := 0
	for sl in wall_slots:
		var fp: Vector3 = sl[0]
		var blocked := false
		for rp in reserved_pts:
			if Vector2(fp.x - rp.x, fp.z - rp.z).length() < 2.05:
				blocked = true
				break
		if layout == "raised_deck" and absf(fp.x - raised_pos.x) < 2.1:
			blocked = true
		if blocked:
			continue
		var mid: String = furn_list[(placed_furn + r.randi()) % furn_list.size()]
		p.prop([mid], fp, sl[1], 0.0, "box")
		placed_furn += 1

	# Corner clutter props
	var corners := [
		Vector3(-half_w + 0.72, 0, -half_d + 0.72),
		Vector3(half_w - 0.72, 0, -half_d + 0.72),
		Vector3(-half_w + 0.72, 0, half_d - 0.72),
		Vector3(half_w - 0.72, 0, half_d - 0.72),
	]
	for ci in corners.size():
		var cp: Vector3 = corners[ci]
		if open_back and cp.z < 0.0:
			continue
		if layout == "raised_deck" and absf(cp.x - raised_pos.x) < 1.9 and cp.z < 1.0:
			continue
		var did: String = decor_list[ci % decor_list.size()]
		p.prop([did], cp, r.randf() * TAU, 0.0, "box")

	# Wall-hung decor (paintings, clocks, mirrors, banners, shields, racks) so walls look rich!
	var hangs: Array = Cat.WALL_HANGS.get(place_def.id, ["decor_art/wall_clock"])
	if hangs.size() > 0:
		var hang_spots := [
			[Vector3(-half_w + 0.14, 1.85, 0.0), -PI * 0.5],
			[Vector3(half_w - 0.14, 1.85, 0.0), PI * 0.5],
		]
		if not open_back and job_kind != "hang_hook":
			hang_spots.append([Vector3(0.0, 2.05, -half_d + 0.14), 0.0])
		for hi in hang_spots.size():
			var hs: Array = hang_spots[hi]
			var hid: String = hangs[hi % hangs.size()]
			p.prop([hid], hs[0], hs[1], 0.0, "none")

	# 6. Hot steam vent hazard — real telegraphed workplace danger!
	var hazards := []
	if place_def.get("puddle", false) and (r.randf() < 0.55 or job_kind == "steady_tray"):
		var px := r.randf_range(-1.8, 1.8)
		var pz := r.randf_range(-1.6, 1.8) if layout != "split_door" else r.randf_range(1.4, 2.8)
		if island_box.size.x > 0.1:
			px = 2.6 if r.randf() < 0.5 else -2.6
		p.zone("ice", Vector3(px, 0.0, pz), Vector3(2.3, 0.4, 1.9))
		var puddle_hex := "#4a9ae0" if place_def.id != "garage" else "#2a2c34"
		p.box(Vector3(px, 0.004, pz), Vector3(2.2, 0.014, 1.8), "marble " + puddle_hex, 0.0, "b", false)

	var want_vent: bool = ensure_hazard or bool(place_def.get("hot_hazard", false)) or r.randf() < lerpf(0.38, 0.78, hard_lvl)
	if want_vent:
		var vx := r.randf_range(-2.2, 2.2)
		var vz := r.randf_range(-1.8, 1.6) if layout != "split_door" else r.randf_range(1.5, 2.9)
		if island_box.size.x > 0.1:
			vx = -2.5 if r.randf() < 0.5 else 2.5
		var vent := Props.HazardVent.new()
		root.add_child(vent)
		vent.setup(Vector3(vx, 0.0, vz), r.randf() * 4.0, hard_lvl)
		hazards.append(vent)

	# 7. Active patrolling workplace pest / rogue bot (real lethal danger to careless or blind play!)
	var pests := []
	var pest_chance := 1.0 if ensure_hazard else lerpf(0.65, 0.92, hard_lvl)
	if job_kind not in ["steady_tray", "push_cart", "pour_to_mark"] and r.randf() < pest_chance:
		var pest_kind: String = place_def.get("pest", "rat")
		var p_pos := Vector3(r.randf_range(-2.4, 2.4), 0.0, -half_d * 0.32)
		if layout == "raised_deck" and absf(p_pos.x - raised_pos.x) < 2.2:
			p_pos.x = -raised_pos.x * 0.5
		var f := Foe.new(pest_kind, {
			"does": "wander", "roam": 3.8,
			"hearts": 3.5, "sight": lerpf(9.5, 13.5, hard_lvl),
			"run": lerpf(3.1, 4.4, hard_lvl),
			"touch": lerpf(0.24, 0.34, hard_lvl),
			"level": clampf(hard_lvl * 0.85 + 0.15, 0.15, 1.0),
		})
		f.position = p_pos
		root.add_child(f)
		pests.append(f)

	# 8. Finalize static geometry
	p.done(false)

	# Warm windows & lamps (generous illumination even in night/dark looks!)
	if not is_outdoor:
		for wd in win_defs:
			var wt := Transform3D(Basis(Vector3.UP, wd[1]), wd[0])
			Look.window(root, wt, Vector2(1.15, 1.25), {"power": 0.45 if look_def.get("night", false) else 0.95})
	var lamp_kind := "lantern" if look_def.get("night", false) else "ceiling"
	var lamp_y := room_h - 0.15 if lamp_kind == "ceiling" else 2.15
	var lamp_pwr := 2.15 if look_def.get("night", false) else 1.45
	for lx in [-half_w * 0.38, half_w * 0.38]:
		Look.lamp(lamp_kind, root, Vector3(lx, lamp_y, 0.0), {"color": look_def.lamp_tone, "power": lamp_pwr, "reach": 18.0})
	if place_def.id in ["forge", "ski_lodge", "bakery"] and not open_back:
		Look.lamp("hearth", root, Vector3(-half_w + 1.2, 0.35, -half_d + 1.0), {"power": 1.4, "reach": 9.0})

	# 9. Clean truthful Yard.spots & Yard.roads graph
	var spawn := Vector3(0.0, 0.0, half_d - 1.85)
	_build_nav(layout, half_w, half_d, spawn, door_node, door_pos, room_zones, island_box)

	# 10. Clean work anchors
	var anchors := _compute_anchors(layout, half_w, half_d, door_pos, raised_pos, raised_h, island_box, room_zones)

	return {
		"root": root,
		"place": p,
		"layout": layout,
		"half_w": half_w,
		"half_d": half_d,
		"room_h": room_h,
		"spawn": spawn,
		"door": door_node,
		"door_pos": door_pos,
		"raised_pos": raised_pos,
		"island_box": island_box,
		"anchors": anchors,
		"hazards": hazards,
		"pests": pests,
		"is_outdoor": is_outdoor,
	}


static func _build_exterior_scenery(p, place_def: Dictionary, hw: float, hd: float, r: RandomNumberGenerator) -> void:
	# Gives outdoor & open-deck workplaces a real surrounding world beyond the railings!
	match place_def.id:
		"dock_quay":
			# Deep blue harbor water below the pier + wooden pilings!
			p.box(Vector3(0, -1.6, -hd - 14.0), Vector3(60.0, 0.2, 42.0), "marble #1b5e8a", 0.0, "b", false)
			for px in [-hw, -hw * 0.4, hw * 0.4, hw]:
				p.box(Vector3(px, -1.6, -hd - 0.15), Vector3(0.32, 2.5, 0.32), "wood #4a3828")
		"ski_lodge":
			p.box(Vector3(0, -0.9, -hd - 12.0), Vector3(56.0, 0.3, 36.0), "snow", 0.0, "b", false)
			for i in 5:
				p.prop(["stylized_nature_megakit/pine_1"], Vector3((i - 2.0) * 5.2 + r.randf_range(-1.0, 1.0), -0.6, -hd - 5.5 - r.randf_range(0.0, 5.0)), r.randf() * TAU, r.randf_range(5.5, 8.5), "none")
		"caravan":
			p.box(Vector3(0, -0.9, -hd - 12.0), Vector3(56.0, 0.3, 36.0), "sand", 0.0, "b", false)
			for i in 4:
				p.prop(["pirate_kit/environment_palmtree_1"], Vector3((i - 1.5) * 6.0, -0.6, -hd - 6.0 - r.randf_range(0.0, 4.0)), r.randf() * TAU, r.randf_range(5.5, 7.5), "none")
		"greenhouse", "stable":
			p.box(Vector3(0, -0.8, -hd - 12.0), Vector3(56.0, 0.3, 36.0), "grass", 0.0, "b", false)
			for i in 5:
				p.prop(["forest_nature/tree_1_a_color1"], Vector3((i - 2.0) * 5.4, -0.5, -hd - 6.0 - r.randf_range(0.0, 4.0)), r.randf() * TAU, r.randf_range(5.0, 7.5), "none")
		"building_site":
			# Lower skyline ground & distant scaffold towers
			p.box(Vector3(0, -6.5, -hd - 10.0), Vector3(64.0, 0.3, 44.0), "asphalt", 0.0, "b", false)
			for sx in [-hw - 4.5, hw + 4.5]:
				p.box(Vector3(sx, -6.2, -hd - 6.0), Vector3(3.2, 12.0, 3.2), "concrete", 0.0, "b", false)


static func _build_nav(layout: String, hw: float, hd: float, spawn: Vector3, door: Props.WorkDoor, door_pos: Vector3, zones: Dictionary, island: AABB) -> void:
	Yard.spots.clear()
	Yard.here = ""
	if layout == "split_door":
		Yard.spot("entry", spawn, 1.4)
		Yard.spot("south_l", Vector3(-hw * 0.44, 0, hd * 0.40), 1.4)
		Yard.spot("south_r", Vector3(hw * 0.44, 0, hd * 0.40), 1.4)
		Yard.spot("door_s", door_pos + Vector3(0, 0, 1.1), 1.2)
		Yard.spot("door_n", door_pos + Vector3(0, 0, -1.1), 1.2)
		Yard.spot("north_c", Vector3(0, 0, -hd * 0.50), 1.5)
		Yard.spot("north_l", Vector3(-hw * 0.46, 0, -hd * 0.50), 1.4)
		Yard.spot("north_r", Vector3(hw * 0.46, 0, -hd * 0.50), 1.4)
		for a in ["entry", "south_l", "south_r"]:
			Yard.road(a, "door_s", "walk")
		Yard.road("entry", "south_l", "walk")
		Yard.road("entry", "south_r", "walk")
		Yard.road("door_s", "door_n", "door", func(): return is_instance_valid(door) and door.is_open)
		for b in ["north_c", "north_l", "north_r"]:
			Yard.road("door_n", b, "walk")
		Yard.road("north_c", "north_l", "walk")
		Yard.road("north_c", "north_r", "walk")
	elif layout == "island_hall":
		Yard.spot("entry", spawn, 1.4)
		Yard.spot("west", Vector3(-hw * 0.52, 0, -0.35), 1.4)
		Yard.spot("east", Vector3(hw * 0.52, 0, -0.35), 1.4)
		Yard.spot("north", Vector3(0.0, 0, -hd * 0.55), 1.5)
		Yard.spot("nw", Vector3(-hw * 0.46, 0, -hd * 0.52), 1.4)
		Yard.spot("ne", Vector3(hw * 0.46, 0, -hd * 0.52), 1.4)
		Yard.road("entry", "west", "walk")
		Yard.road("entry", "east", "walk")
		Yard.road("west", "nw", "walk")
		Yard.road("east", "ne", "walk")
		Yard.road("nw", "north", "walk")
		Yard.road("ne", "north", "walk")
	elif layout == "raised_deck":
		Yard.spot("entry", spawn, 1.4)
		Yard.spot("center", Vector3(-signf(zones.raised.x) * 1.2, 0, 0.2), 1.5)
		Yard.spot("far", Vector3(-signf(zones.raised.x) * 1.4, 0, -hd * 0.50), 1.5)
		Yard.spot("ramp_foot", zones.ramp_foot, 1.3)
		Yard.spot("ramp_top", zones.ramp_top, 1.2)
		Yard.spot("deck", zones.raised, 1.4)
		Yard.road("entry", "center", "walk")
		Yard.road("center", "far", "walk")
		Yard.road("entry", "ramp_foot", "walk")
		Yard.road("center", "ramp_foot", "walk")
		Yard.road("ramp_foot", "ramp_top", "walk")
		Yard.road("ramp_top", "deck", "walk")
	else:
		Yard.spot("entry", spawn, 1.4)
		Yard.spot("center", Vector3(0, 0, 0.2), 1.6)
		Yard.spot("west", Vector3(-hw * 0.46, 0, -0.35), 1.4)
		Yard.spot("east", Vector3(hw * 0.46, 0, -0.35), 1.4)
		Yard.spot("north", Vector3(0, 0, -hd * 0.50), 1.5)
		Yard.spot("nw", Vector3(-hw * 0.44, 0, -hd * 0.48), 1.4)
		Yard.spot("ne", Vector3(hw * 0.44, 0, -hd * 0.48), 1.4)
		for k in ["west", "east", "north", "nw", "ne"]:
			Yard.road("center", k, "walk")
		Yard.road("entry", "center", "walk")
		Yard.road("entry", "west", "walk")
		Yard.road("entry", "east", "walk")
		Yard.road("nw", "north", "walk")
		Yard.road("ne", "north", "walk")


static func _compute_anchors(layout: String, hw: float, hd: float, door_pos: Vector3, raised_pos: Vector3, raised_h: float, island: AABB, zones: Dictionary) -> Dictionary:
	var a := {
		"pickups": [],
		"targets": [],
		"wall_mounts": [],
		"npc_spot": Vector3(0, 0, -hd + 1.8),
		"cart_start": Vector3(0, 0, hd * 0.30),
		"cart_bay": Vector3(0, 0, -hd * 0.52),
		"sledge_start": Vector3(-hw + 1.45, 0, -hd * 0.32),
		"sledge_bay": Vector3(hw * 0.32, 0, hd * 0.14),
		"table_pos": Vector3(0, 0, -hd * 0.30),
		"easel_pos": Vector3(-1.95, 0, -hd * 0.34),
		"stations": [],
	}
	if layout == "split_door":
		a.pickups = [
			Vector3(-hw * 0.44, 0, hd * 0.24),
			Vector3(hw * 0.44, 0, hd * 0.24),
			Vector3(-hw * 0.30, 0, hd * 0.48),
			Vector3(hw * 0.30, 0, hd * 0.48),
		]
		a.targets = [
			Vector3(-hw * 0.40, 0, -hd * 0.50),
			Vector3(0.0, 0, -hd * 0.56),
			Vector3(hw * 0.40, 0, -hd * 0.50),
		]
		a.cart_start = Vector3(door_pos.x, 0, hd * 0.32)
		a.cart_bay = Vector3(door_pos.x, 0, -hd * 0.50)
		a.npc_spot = Vector3(0.0, 0, -hd * 0.55)
		a.stations = [
			[Vector3(-hw * 0.40, 0, hd * 0.20), 0.0],
			[Vector3(hw * 0.40, 0, hd * 0.20), 0.0],
			[Vector3(0.0, 0, -hd * 0.52), 0.0],
		]
	elif layout == "raised_deck":
		var sx := -signf(raised_pos.x)
		a.pickups = [
			Vector3(sx * 1.6, 0, 1.3),
			Vector3(sx * 0.7, 0, 0.2),
			Vector3(sx * 1.9, 0, -1.4),
			Vector3(raised_pos.x, raised_h, raised_pos.z + 0.45),
			Vector3(sx * 0.4, 0, -2.1),
		]
		a.targets = [
			Vector3(raised_pos.x, raised_h, raised_pos.z - 0.25),
			Vector3(sx * 1.9, 0, -hd * 0.52),
			Vector3(sx * 0.2, 0, -hd * 0.52),
		]
		a.wall_mounts = [
			[Vector3(sx * 2.1, 0, -hd + 0.24), 0.0],
			[Vector3(sx * 0.6, 0, -hd + 0.24), 0.0],
			[Vector3(-sx * 0.7, 0, -hd + 0.24), 0.0],
		]
		a.npc_spot = Vector3(raised_pos.x, raised_h, raised_pos.z - 0.25)
		a.table_pos = Vector3(sx * 1.4, 0, -hd * 0.36)
		a.easel_pos = Vector3(sx * 3.0, 0, -hd * 0.36)
		a.stations = [
			[Vector3(sx * 2.1, 0, -0.35), -sx * PI * 0.5],
			[Vector3(sx * 1.9, 0, -hd * 0.48), 0.0],
			[Vector3(raised_pos.x, raised_h, raised_pos.z - 0.2), 0.0],
		]
	elif layout == "island_hall":
		a.pickups = [
			Vector3(-hw * 0.50, 0, 1.2),
			Vector3(hw * 0.50, 0, 1.2),
			Vector3(-hw * 0.50, 0, -1.4),
			Vector3(hw * 0.50, 0, -1.4),
			Vector3(0.0, 0.90, -0.35),
		]
		a.targets = [
			Vector3(-1.75, 0, -hd * 0.54),
			Vector3(0.0, 0, -hd * 0.56),
			Vector3(1.75, 0, -hd * 0.54),
		]
		a.wall_mounts = [
			[Vector3(-1.85, 0, -hd + 0.24), 0.0],
			[Vector3(0.0, 0, -hd + 0.24), 0.0],
			[Vector3(1.85, 0, -hd + 0.24), 0.0],
		]
		a.npc_spot = Vector3(0.0, 0, -hd * 0.58)
		a.table_pos = Vector3(0.0, 0, -hd * 0.54)
		a.easel_pos = Vector3(-1.95, 0, -hd * 0.50)
		a.stations = [
			[Vector3(-hw * 0.52, 0, -0.35), -PI * 0.5],
			[Vector3(hw * 0.52, 0, -0.35), PI * 0.5],
			[Vector3(0.0, 0, -hd * 0.54), 0.0],
		]
	else:
		a.pickups = [
			Vector3(-2.8, 0, 2.1),
			Vector3(2.8, 0, 2.1),
			Vector3(-3.0, 0, -0.3),
			Vector3(3.0, 0, -0.3),
			Vector3(0.0, 0, 1.2),
		]
		a.targets = [
			Vector3(-2.4, 0, -hd * 0.55),
			Vector3(0.0, 0, -hd * 0.58),
			Vector3(2.4, 0, -hd * 0.55),
		]
		a.wall_mounts = [
			[Vector3(-2.5, 0, -hd + 0.24), 0.0],
			[Vector3(0.0, 0, -hd + 0.24), 0.0],
			[Vector3(2.5, 0, -hd + 0.24), 0.0],
			[Vector3(-1.25, 0, -hd + 0.24), 0.0],
		]
		a.npc_spot = Vector3(0.0, 0, -hd * 0.58)
		a.table_pos = Vector3(0.0, 0, -hd * 0.40)
		a.easel_pos = Vector3(-2.25, 0, -hd * 0.36)
		a.stations = [
			[Vector3(-2.8, 0, -hd * 0.32), 0.0],
			[Vector3(0.0, 0, -hd * 0.55), 0.0],
			[Vector3(2.8, 0, -hd * 0.32), 0.0],
		]
	return a
