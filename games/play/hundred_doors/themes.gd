extends RefCounted
## 15 distinct room themes for Hundred Doors, built from a curated, fast-loading (<3500 tri) verified Lib model set.
## Furnishes walls, room centers, hanging art, warm accent lights, and interactive useless clutter.

const THEMES := {
	"office": {
		"title": "Clerk's Office", "floor": "wood floor *#8f6542", "wall": "plaster #e4d8be", "ceil": "plaster #f2ebdc", "trim": "wood *#543722", "beams": false,
		"rug": Color(0.18, 0.30, 0.44),
		"wall_props": [["desk/simple_desk_free_958136ef", 0.78], ["ultimatefurniture/bookcase", 1.95], ["desk/office_desk_bf2f5c81", 0.78], ["fantasy_props_megakit/cabinet", 1.0]],
		"center_prop": ["furniture_bits/table_medium", 0.72],
		"decor": [["ultimatehomeinterior/houseplant_1", 1.05], ["ultimatehomeinterior/houseplant_5", 0.95]],
		"hang": [["furniture_bits/pictureframe_large_a", 0.78], ["clock/clock_f306098d", 0.55]],
		"chairs": ["furniture_bits/chair_a_wood", "armchair/armchair_low_poly_f01f4881"],
		"clutter": ["fantasy_props_megakit/mug", "furniture_bits/book_single", "survival/radio"],
	},
	"kitchen": {
		"title": "House Kitchen", "floor": "checkered floor", "wall": "tiles #ebe4d4", "ceil": "plaster #f4f0e6", "trim": "wood *#7a5436", "beams": true,
		"rug": Color(0.58, 0.22, 0.16),
		"wall_props": [["stove/stove_14db2b10", 0.92], ["ultimatehomeinterior/kitchen_sink", 0.92], ["fantasy_props_megakit/cabinet", 1.02], ["wardrobe/wood_wardrobe_8d2a40bb", 1.9]],
		"center_prop": ["furniture_bits/table_medium", 0.76],
		"decor": [["dungeon_remastered/barrel_small", 0.78], ["ultimatehomeinterior/houseplant_4", 0.85]],
		"hang": [["furniture_bits/pictureframe_small_a", 0.55], ["clock/clock_f306098d", 0.48]],
		"chairs": ["furniture_bits/chair_a_wood", "ultimatehomeinterior/chair_1"],
		"clutter": ["ultimatefood/apple", "ultimatefood/bread", "fantasy_props_megakit/mug", "teapot/teapot_for_tea_c54ff3ac"],
	},
	"laundry": {
		"title": "Laundry & Press", "floor": "mosaic tiles #b8ccd4", "wall": "tiles #dbe8ea", "ceil": "plaster #f0f4f4", "trim": "wood *#506674", "beams": true,
		"rug": Color(0.24, 0.48, 0.58),
		"wall_props": [["washing_machine/washing_machine_a7fc42a0", 0.88], ["ultimatehomeinterior/bathroom_washingmachine", 0.88], ["ultimatehomeinterior/bathroom_sink", 0.92], ["ultimatefurniture/bookcase", 1.8]],
		"center_prop": ["furniture_bits/table_medium", 0.74],
		"decor": [["medieval_hexagon/bucket_empty", 0.44], ["dungeon_remastered/barrel_small", 0.72]],
		"hang": [["mirror/long_mirror_7f665f5b", 0.95], ["furniture_bits/pictureframe_small_a", 0.52]],
		"chairs": ["ultimatehomeinterior/chair_1", "furniture_bits/chair_a_wood"],
		"clutter": ["medieval_hexagon/bucket_empty", "dungeon_remastered/bottle_a_green", "furniture_bits/book_single"],
	},
	"theatre": {
		"title": "Velvet Theatre", "floor": "wood floor *#603424", "wall": "wallpaper #822830", "ceil": "plaster #3e282e", "trim": "wood *#422218", "beams": true,
		"rug": Color(0.66, 0.14, 0.16),
		"wall_props": [["piano/piano_6b74c059", 1.35], ["wardrobe/wood_wardrobe_8d2a40bb", 1.95], ["fantasy_props_megakit/bookcase_2", 2.15]],
		"center_prop": ["furniture_bits/couch_pillows", 0.84],
		"decor": [["modular_dungeon/statue_horse", 1.85], ["fantasy_props_megakit/vase_2", 0.62]],
		"hang": [["furniture_bits/pictureframe_large_a", 0.95], ["furniture_bits/pictureframe_large_b", 0.85]],
		"chairs": ["armchair/armchair_low_poly_f01f4881", "armchair/chair_f70a2f54"],
		"clutter": ["holiday_bits/bell", "dungeon_remastered/candle", "furniture_bits/book_single"],
	},
	"greenhouse": {
		"title": "Sunlit Conservatory", "floor": "paving #b0a48e", "wall": "brick wall *#bf9e82", "ceil": "plaster #e8f2ea", "trim": "wood *#3e6044", "beams": true, "windows": true,
		"rug": Color(0.20, 0.46, 0.28),
		"wall_props": [["ultimatefurniture/bookcase", 1.75], ["fantasy_props_megakit/cabinet", 1.0], ["furniture_bits/table_medium", 0.78]],
		"center_prop": ["furniture_bits/table_medium", 0.72],
		"decor": [
			["ultimatehomeinterior/houseplant_1", 1.15], ["ultimatehomeinterior/houseplant_4", 0.95],
			["ultimatehomeinterior/houseplant_5", 1.1], ["ultimatehomeinterior/houseplant_7", 1.05],
		],
		"hang": [["furniture_bits/pictureframe_large_b", 0.72]],
		"chairs": ["furniture_bits/chair_a_wood", "armchair/chair_f70a2f54"],
		"clutter": ["modular_dungeon/vase", "medieval_hexagon/bucket_water", "ultimatefood/apple"],
	},
	"ship_cabin": {
		"title": "Captain's Cabin", "floor": "planks *#724c2e", "wall": "wood *#825636", "ceil": "planks *#5a3a22", "trim": "wood *#3e2616", "beams": true,
		"rug": Color(0.14, 0.28, 0.48),
		"wall_props": [["desk/simple_desk_free_958136ef", 0.80], ["fantasy_props_megakit/bookcase_2", 2.1], ["dungeon_remastered/barrel_small", 0.85]],
		"center_prop": ["furniture_bits/table_medium", 0.76],
		"decor": [["anchor/anchor_1629fdc6", 1.25], ["telescope/telescope_5c5bc5a4", 1.38], ["dungeon_remastered/barrel_small", 0.78]],
		"hang": [["furniture_bits/pictureframe_large_a", 0.85], ["mirror/long_mirror_7f665f5b", 0.88]],
		"chairs": ["furniture_bits/chair_a_wood", "armchair/armchair_low_poly_f01f4881"],
		"clutter": ["dungeon_remastered/bottle_a_brown", "fantasy_props_megakit/mug", "holiday_bits/bell"],
	},
	"attic": {
		"title": "Dusty Attic", "floor": "planks *#8e6d48", "wall": "planks *#806244", "ceil": "wood *#5e4630", "trim": "wood *#483422", "beams": true,
		"rug": Color(0.48, 0.34, 0.20),
		"wall_props": [["wardrobe/wood_wardrobe_8d2a40bb", 1.95], ["ultimate_modular_ruins/bookcase_empty", 1.85], ["dungeon_remastered/barrel_small", 0.85], ["fantasy_props_megakit/cabinet", 1.0]],
		"center_prop": ["furniture_bits/table_medium", 0.72],
		"decor": [["dungeon_remastered/barrel_small", 0.75], ["fantasy_props_megakit/vase_2", 0.56], ["halloween_bits/lantern_standing", 0.52]],
		"hang": [["furniture_bits/pictureframe_large_b", 0.85], ["mirror/long_mirror_7f665f5b", 1.05]],
		"chairs": ["armchair/armchair_low_poly_f01f4881", "furniture_bits/chair_a_wood"],
		"clutter": ["platformer/ball_blue", "furniture_bits/book_single", "halloween_bits/lantern_standing"],
	},
	"library": {
		"title": "Grand Archive", "floor": "wood floor *#70492c", "wall": "wallpaper #485e4c", "ceil": "plaster #e4dac2", "trim": "wood *#442b1a", "beams": true,
		"rug": Color(0.56, 0.16, 0.16),
		"wall_props": [["fantasy_props_megakit/bookcase_2", 2.25], ["ultimatefurniture/bookcase", 2.0], ["desk/simple_desk_free_958136ef", 0.78], ["fantasy_props_megakit/bookcase_2", 2.25]],
		"center_prop": ["furniture_bits/table_medium", 0.76],
		"decor": [["ultimatehomeinterior/houseplant_5", 1.05], ["fantasy_props_megakit/vase_2", 0.62]],
		"hang": [["furniture_bits/pictureframe_large_a", 0.9], ["clock/clock_f306098d", 0.52]],
		"chairs": ["armchair/armchair_low_poly_f01f4881", "armchair/chair_f70a2f54"],
		"clutter": ["furniture_bits/book_single", "fantasy_props_megakit/mug", "dungeon_remastered/candle"],
	},
	"dining": {
		"title": "Banquet Room", "floor": "wood floor *#825432", "wall": "wallpaper #dabf9a", "ceil": "plaster #f2ead8", "trim": "wood *#50301c", "beams": true,
		"rug": Color(0.58, 0.16, 0.18),
		"wall_props": [["fantasy_props_megakit/cabinet", 1.05], ["wardrobe/wood_wardrobe_8d2a40bb", 1.95], ["fantasy_props_megakit/bookcase_2", 2.1]],
		"center_prop": ["furniture_bits/table_medium", 0.80],
		"decor": [["fantasy_props_megakit/vase_2", 0.64], ["ultimatehomeinterior/houseplant_7", 1.0]],
		"hang": [["furniture_bits/pictureframe_large_a", 0.92], ["mirror/long_mirror_7f665f5b", 0.95]],
		"chairs": ["furniture_bits/chair_a_wood", "ultimatehomeinterior/chair_1"],
		"clutter": ["dungeon_remastered/bottle_a_green", "teapot/teapot_for_tea_c54ff3ac", "ultimatefood/bread"],
	},
	"boiler": {
		"title": "Boiler & Pipes", "floor": "concrete #6e7278", "wall": "brick wall *#866050", "ceil": "concrete #585e64", "trim": "metal #3e454e", "beams": true,
		"rug": Color(0.32, 0.36, 0.42),
		"wall_props": [["dungeon_remastered/barrel_small", 0.92], ["desk/office_desk_bf2f5c81", 0.80], ["fantasy_props_megakit/cabinet", 1.0], ["dungeon_remastered/barrel_small", 0.92]],
		"center_prop": ["furniture_bits/table_medium", 0.74],
		"decor": [["rpg_tools_bits/anvil", 0.75], ["medieval_hexagon/bucket_empty", 0.45], ["valve/valve_9fe11064", 0.48]],
		"hang": [["clock/clock_f306098d", 0.48]],
		"chairs": ["ultimatehomeinterior/chair_1"],
		"clutter": ["rpg_tools_bits/wrench_a", "medieval_hexagon/bucket_empty", "survival/battery_big"],
	},
	"gallery": {
		"title": "Sculpture Gallery", "floor": "marble #e2dcd0", "wall": "plaster #ece6da", "ceil": "plaster #f6f2ea", "trim": "wood *#5a4a3a", "beams": false,
		"rug": Color(0.48, 0.14, 0.22),
		"wall_props": [["furniture_bits/couch_pillows", 0.86], ["fantasy_props_megakit/cabinet", 1.0], ["ultimatefurniture/bookcase", 1.85]],
		"center_prop": ["furniture_bits/couch_pillows", 0.84],
		"decor": [["modular_dungeon/statue_horse", 1.85], ["statue/statue_1eda4781", 1.65], ["fantasy_props_megakit/vase_2", 0.62]],
		"hang": [["furniture_bits/pictureframe_large_a", 0.95], ["furniture_bits/pictureframe_large_b", 0.88]],
		"chairs": ["armchair/chair_f70a2f54", "armchair/armchair_low_poly_f01f4881"],
		"clutter": ["modular_dungeon/vase", "fantasy_props_megakit/mug", "holiday_bits/bell"],
	},
	"workshop": {
		"title": "Clockmaker's Shop", "floor": "planks *#805d3e", "wall": "brick wall *#b08266", "ceil": "planks *#664b34", "trim": "wood *#422f1e", "beams": true,
		"rug": Color(0.38, 0.30, 0.22),
		"wall_props": [["desk/simple_desk_free_958136ef", 0.82], ["rpg_tools_bits/anvil", 0.72], ["ultimatefurniture/bookcase", 1.85], ["dungeon_remastered/barrel_small", 0.9]],
		"center_prop": ["furniture_bits/table_medium", 0.76],
		"decor": [["halloween_bits/lantern_standing", 0.55], ["medieval_hexagon/bucket_empty", 0.44]],
		"hang": [["clock/clock_f306098d", 0.58], ["clock/clock_low_poly_a8bf334c", 0.48]],
		"chairs": ["furniture_bits/chair_a_wood", "ultimatehomeinterior/chair_1"],
		"clutter": ["rpg_tools_bits/wrench_a", "survival/battery_big", "holiday_bits/bell"],
	},
	"bathroom": {
		"title": "Tiled Bathhouse", "floor": "mosaic tiles #a8c8d2", "wall": "tiles #d8eaee", "ceil": "plaster #f0f6f8", "trim": "wood *#466c78", "beams": true,
		"rug": Color(0.20, 0.56, 0.64),
		"wall_props": [["ultimatehomeinterior/bathroom_bathtub", 0.68], ["ultimatehomeinterior/bathroom_sink", 0.92], ["ultimatehomeinterior/bathroom_toilet", 0.78], ["washing_machine/washing_machine_a7fc42a0", 0.88]],
		"center_prop": ["ultimatehomeinterior/houseplant_4", 0.95],
		"decor": [["ultimatehomeinterior/houseplant_1", 0.9], ["medieval_hexagon/bucket_empty", 0.42]],
		"hang": [["mirror/long_mirror_7f665f5b", 0.95], ["ultimatehomeinterior/bathroom_mirror1", 0.85]],
		"chairs": ["ultimatehomeinterior/chair_1"],
		"clutter": ["medieval_hexagon/bucket_empty", "dungeon_remastered/bottle_a_green", "modular_dungeon/vase"],
	},
	"parlour": {
		"title": "Drawing Parlour", "floor": "wood floor *#8c5e38", "wall": "wallpaper #deceb4", "ceil": "plaster #f4ecde", "trim": "wood *#583a22", "beams": false,
		"rug": Color(0.58, 0.22, 0.16),
		"wall_props": [["furniture_bits/couch_pillows", 0.88], ["fantasy_props_megakit/bookcase_2", 2.05], ["fantasy_props_megakit/cabinet", 1.0], ["desk/simple_desk_free_958136ef", 0.78]],
		"center_prop": ["furniture_bits/table_medium", 0.62],
		"decor": [["ultimatehomeinterior/houseplant_7", 1.05], ["fantasy_props_megakit/vase_2", 0.56]],
		"hang": [["furniture_bits/pictureframe_large_a", 0.9], ["mirror/long_mirror_7f665f5b", 0.9]],
		"chairs": ["armchair/armchair_low_poly_f01f4881", "armchair/chair_f70a2f54"],
		"clutter": ["teapot/teapot_for_tea_c54ff3ac", "fantasy_props_megakit/mug", "furniture_bits/book_single", "survival/radio"],
	},
}

const THEME_ORDER := [
	"parlour", "office", "kitchen", "laundry", "library", "greenhouse",
	"ship_cabin", "theatre", "dining", "workshop", "bathroom", "gallery",
	"boiler", "attic",
]

const LOCK_THEME_HINTS := {
	"cook_stove": "kitchen", "dog_sausage": "kitchen", "machine_cycle": "laundry", "sort_bins": "laundry",
	"music_chimes": "theatre", "boat_basin": "greenhouse", "valve_water": "bathroom", "secret_bookcase": "library",
	"walk_painting": "gallery", "code_statues": "gallery", "code_picture": "gallery", "code_clock": "parlour",
	"ringing_phone": "office", "key_drawer": "office", "key_cabinet": "kitchen", "repair_gear": "workshop",
	"battery_socket": "workshop", "cable_plug": "boiler", "hazard_shutoff": "boiler", "crane_steer": "boiler",
	"ladder_hatch": "attic", "weak_floor": "attic", "stack_climb": "attic", "cut_rope": "ship_cabin",
	"turn_wheel": "ship_cabin", "pour_fire": "dining", "light_braziers": "dining", "key_cat": "parlour",
	"key_vase": "parlour", "steal_key": "library",
}


static func assign_themes(r: RandomNumberGenerator, lock_list: Array) -> Array:
	var out := []
	var used_counts := {}
	for lock_k in lock_list:
		var pref: String = LOCK_THEME_HINTS.get(lock_k, "")
		if pref != "" and used_counts.get(pref, 0) < 2 and r.randf() < 0.72:
			out.append(pref)
			used_counts[pref] = used_counts.get(pref, 0) + 1
		else:
			var min_c := 99
			for t in THEME_ORDER:
				min_c = mini(min_c, used_counts.get(t, 0))
			var pool := THEME_ORDER.filter(func(t): return used_counts.get(t, 0) == min_c)
			var pick: String = pool[r.randi() % pool.size()]
			out.append(pick)
			used_counts[pick] = used_counts.get(pick, 0) + 1
	return out


static func dress_room(game: Node3D, place, rm, palette: Dictionary, r: RandomNumberGenerator, mech_mod) -> void:
	var td: Dictionary = THEMES.get(rm.theme, THEMES["office"])
	rm.name_str = td.title
	var y: float = rm.y
	var c: Vector2 = rm.rect.get_center()

	# Decorative patterned rug in flat rooms
	if rm.sunken == 0.0:
		var rw := minf(6.0, rm.rect.size.x * 0.52)
		var rd := minf(6.0, rm.rect.size.y * 0.52)
		var rc: Color = td.get("rug", Color(0.45, 0.2, 0.16))
		place.rug(Vector3(c.x, y, c.y), Vector2(rw, rd), rc)

	# Warm rich ceiling pendant + flanking warm accent light so every interior glows!
	var lcol: Color = palette.lamp_color
	if rm.theme == "greenhouse":
		lcol = Color(0.98, 0.96, 0.84)
	elif rm.theme == "boiler":
		lcol = Color(1.0, 0.72, 0.42)
	elif rm.theme == "theatre":
		lcol = Color(1.0, 0.68, 0.45)
	place.ceiling_lamp(Vector3(c.x, y + rm.ceil_h, c.y), lcol, 3.0)
	var sconce_p: Vector3 = rm.pt(0.75, 0.0, 2.35, 0.7)
	place.lamp(sconce_p, lcol, 1.5, 9.0)

	# Wall furniture around the perimeter (strictly on walls — never mid-room fallback!)
	var wall_count := 3 if rm.sunken > 0.0 else (5 + (r.randi() % 2))
	var wall_props: Array = td.wall_props
	for wi in wall_count:
		var item: Array = wall_props[(wi + r.randi()) % wall_props.size()]
		var spot: Dictionary = rm.free_wall_spot(r, 1.7, 0.92, true)
		if spot.get("on_wall", false) and rm.is_free(spot.box, 0.15) and (rm.sunken == 0.0 or _on_solid_ledge(rm, spot.pos)):
			rm.occupied.append(spot.box)
			place.prop(item[0], spot.pos, spot.yaw, item[1], "box")
			if wi == 0 and float(item[1]) < 1.1 and rm.sunken == 0.0:
				var top_at: Vector3 = spot.pos + Vector3(0, float(item[1]) + 0.02, 0)
				if r.randf() < 0.6:
					mech_mod.make_toggle_lamp(game, top_at, lcol)
				else:
					mech_mod.make_radio(game, top_at, spot.yaw)

	# Cozy room-center island / table when flat & center is free (never block crate/loft/lift/cat/patrol rooms!)
	if rm.sunken == 0.0 and rm.loft_h == 0.0 and rm.lock_kind not in ["crate_corner", "plate_crate", "plate_pair", "roll_ball", "mirror_light", "guard_patrol", "key_cat", "stack_climb", "lift_call", "lift_counterweight", "ladder_hatch", "crane_steer"]:
		var cp_box := Rect2(c.x - 1.15, c.y - 1.15, 2.3, 2.3)
		if rm.is_free(cp_box, 0.35):
			rm.occupied.append(cp_box)
			var cprop: Array = td.get("center_prop", ["furniture_bits/table_medium", 0.72])
			place.prop(cprop[0], Vector3(c.x, y, c.y), (r.randi() % 2) * PI * 0.5, cprop[1], "box")
			if float(cprop[1]) < 0.85:
				mech_mod.make_toggle_lamp(game, Vector3(c.x, y + float(cprop[1]) + 0.02, c.y), lcol)

	# Standing decor (lush plants, barrels, anchors, statues — never add extra statues in code_statues!)
	var decor_list: Array = td.decor
	var nd := 2 if rm.sunken > 0.0 else (3 + r.randi() % 2)
	for di in nd:
		var item: Array = decor_list[(di + r.randi()) % decor_list.size()]
		if rm.lock_kind == "code_statues" and ("statue" in item[0]):
			continue
		var spot: Dictionary = rm.free_wall_spot(r, 0.95, 0.85, true)
		if spot.get("on_wall", false) and rm.is_free(spot.box, 0.12) and (rm.sunken == 0.0 or _on_solid_ledge(rm, spot.pos)):
			rm.occupied.append(spot.box)
			place.prop(item[0], spot.pos, spot.yaw, item[1], "box")

	# Framed pictures / clocks / mirrors mounted strictly FLUSH on door-free walls between windows!
	var hang_list: Array = td.hang
	var hang_walls: Array = []
	for d: Vector2i in [Vector2i(0, -1), Vector2i(1, 0), Vector2i(0, 1), Vector2i(-1, 0)]:
		if d != rm.exit_dir and d != -rm.entry_dir and (not rm.has_hidden or d != rm.hidden_dir):
			hang_walls.append(d)
	var hi_used := 0
	for d: Vector2i in hang_walls:
		if hi_used >= 2 or hang_list.is_empty():
			break
		var item: Array = hang_list[hi_used % hang_list.size()]
		hi_used += 1
		if rm.lock_kind == "code_clock" and "clock" in item[0]:
			continue
		if rm.lock_kind == "code_picture" and "picture" in item[0]:
			continue
		# Mount cleanly at center pier (between the 2 windows at 1/3 and 2/3 of span!) flush against inner wall face
		var perp_half: float = (rm.rect.size.y if d.y != 0 else rm.rect.size.x) * 0.5 - 0.24
		var wall_c := Vector2(c.x, c.y) + Vector2(d.x, d.y) * perp_half
		var inward := Vector3(-d.x, 0, -d.y)
		var hy: float = y + (1.42 if "mirror" in item[0] else 1.78)
		place.prop(item[0], Vector3(wall_c.x, hy, wall_c.y), atan2(-inward.x, -inward.z), item[1], "none")

	# Interactive useless clutter (sittable chairs, openable empty cupboard, 1-2 loose RigidBody3D props)
	if rm.sunken == 0.0:
		var chairs: Array = td.chairs
		for ci in 1 + (r.randi() % 2):
			var sp: Dictionary = rm.free_wall_spot(r, 0.95, 0.95, true)
			if sp.get("on_wall", false) and rm.is_free(sp.box, 0.18):
				rm.occupied.append(sp.box)
				mech_mod.make_sittable_chair(game, sp.pos, sp.yaw, chairs[r.randi() % chairs.size()])

		if rm.lock_kind not in ["key_drawer", "key_cabinet"] and r.randf() < 0.6:
			var sp: Dictionary = rm.free_wall_spot(r, 1.2, 0.72, true)
			if sp.get("on_wall", false) and rm.is_free(sp.box, 0.18):
				rm.occupied.append(sp.box)
				mech_mod.make_useless_cupboard(game, sp.pos, sp.yaw, r)

		var clut: Array = td.clutter
		var n_clut: int = 1 + (int(rm.id) % 2)
		for ki in n_clut:
			var cp := _free_floor_point(rm, r, 0.55)
			if cp != Vector3.INF:
				var cid: String = clut[(ki + r.randi()) % clut.size()]
				mech_mod.make_clutter_prop(game, cp, cid, _pretty_name(cid), r.randf() * TAU)


static func _on_solid_ledge(rm, p: Vector3) -> bool:
	return p.distance_to(rm.entry_pos) < 3.8 or (rm.lock_kind in ["boat_basin", "cut_rope"] and p.distance_to(rm.exit_pos) < 3.8)


static func _free_floor_point(rm, r: RandomNumberGenerator, rad: float) -> Vector3:
	for _t in 14:
		var p: Vector3 = rm.pt(r.randf_range(-0.78, 0.78), r.randf_range(-0.72, 0.72), 0.0, 1.2)
		var box := Rect2(p.x - rad, p.z - rad, rad * 2.0, rad * 2.0)
		if rm.is_free(box, 0.2):
			rm.occupied.append(box)
			return p
	return Vector3.INF


static func _pretty_name(id: String) -> String:
	var f := id.get_file().replace("_", " ")
	for word in ["mug", "book", "apple", "bread", "teapot", "bucket", "bottle", "bell", "candle", "vase", "wrench", "radio", "ball", "lantern", "battery"]:
		if word in f:
			return word
	return "knickknack"
