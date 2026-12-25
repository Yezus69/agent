extends RefCounted
## Procedural underwater architecture:
## 1. Multi-Deck Shipwreck (3 decks, watertight doors, hull ribs, helm, mast, cuttable grates & buoyant crates)
## 2. Drowned Village (sunken stone cottages, mossy well, collapsed roofs, Ballast Counterweight Shrine Vault)
## 3. Deep Trench Bell Outpost, Old Sea Gate & Ringed Abyssal Sanctuary

const Props := preload("res://play/deep_blue/sea_props.gd")


static func _frame_pos(xf: Transform3D, local_p: Vector3) -> Vector3:
	return xf * local_p


# ---- 1. MULTI-DECK SHIPWRECK (3 connected decks, randomized layout per seed) ----------------
static func build_wreck(place: Node3D, parent: Node3D, r: RandomNumberGenerator, center: Vector3, yaw: float) -> Dictionary:
	var seen := DisplayServer.get_name() != "headless"
	var xf := Transform3D(Basis(Vector3.UP, yaw), center)
	place.frame = xf

	var deck_h := 3.8
	var w := r.randf_range(9.6, 11.4)
	var l := r.randf_range(19.5, 22.5)
	var hw := w * 0.5
	var hl := l * 0.5
	var breach_side := 1.0 if r.randf() < 0.5 else -1.0
	var wood_s := "planks #7c644d"
	var hull_s := "wood #523e2e"
	var metal_s := "rusty metal"

	# Deck 1 floor (Cargo Hold, y = 0)
	place.box(Vector3(0, 0, 0), Vector3(w, 0.35, l), wood_s)
	# Deck 2 floor (Middle Cabins, y = deck_h) with TWO swim-shaft hatches:
	#   Fore shaft (open!) at z = -hl + 3.8, Aft shaft (blocked by chained buoyant crate!) at z = hl - 3.8
	var shaft_r := 1.85
	var fore_z := -hl + 3.8
	var aft_z := hl - 3.8
	place.box(Vector3(0, deck_h, 0), Vector3(w, 0.32, (aft_z - shaft_r) - (fore_z + shaft_r)), wood_s)
	place.box(Vector3(-hw * 0.5 - shaft_r * 0.5, deck_h, fore_z), Vector3(hw - shaft_r, 0.32, shaft_r * 2.0), wood_s)
	place.box(Vector3(hw * 0.5 + shaft_r * 0.5, deck_h, fore_z), Vector3(hw - shaft_r, 0.32, shaft_r * 2.0), wood_s)
	place.box(Vector3(0, deck_h, -hl + (fore_z - shaft_r + hl) * 0.5), Vector3(w, 0.32, maxf(0.4, (fore_z - shaft_r) + hl)), wood_s)
	place.box(Vector3(-hw * 0.5 - shaft_r * 0.5, deck_h, aft_z), Vector3(hw - shaft_r, 0.32, shaft_r * 2.0), wood_s)
	place.box(Vector3(hw * 0.5 + shaft_r * 0.5, deck_h, aft_z), Vector3(hw - shaft_r, 0.32, shaft_r * 2.0), wood_s)
	place.box(Vector3(0, deck_h, hl - (hl - (aft_z + shaft_r)) * 0.5), Vector3(w, 0.32, maxf(0.4, hl - (aft_z + shaft_r))), wood_s)

	# Deck 3 floor (Upper Weather Deck, y = 2 * deck_h) with wide central cargo hatch open into Deck 2!
	var hatch_z := -1.0
	place.box(Vector3(0, 2.0 * deck_h, -hl + (hatch_z - 2.2 + hl) * 0.5), Vector3(w, 0.32, maxf(0.6, hatch_z - 2.2 + hl)), wood_s)
	place.box(Vector3(0, 2.0 * deck_h, hl - (hl - (hatch_z + 2.2)) * 0.5), Vector3(w, 0.32, maxf(0.6, hl - (hatch_z + 2.2))), wood_s)
	place.box(Vector3(-hw * 0.5 - 1.1, 2.0 * deck_h, hatch_z), Vector3(hw - 2.2, 0.32, 4.4), wood_s)
	place.box(Vector3(hw * 0.5 + 1.1, 2.0 * deck_h, hatch_z), Vector3(hw - 2.2, 0.32, 4.4), wood_s)

	# Outer Hull Walls (2 decks high) with a wide hull breach entrance on Deck 2 on breach_side!
	var full_h := 2.0 * deck_h + 0.35
	place.box(Vector3(-breach_side * hw, 0, 0), Vector3(0.48, full_h, l), hull_s)
	place.box(Vector3(breach_side * hw, 0, 0), Vector3(0.48, deck_h, l), hull_s)
	place.box(Vector3(breach_side * hw, deck_h, -hl + (hl - 2.2) * 0.5), Vector3(0.48, deck_h + 0.35, hl - 2.2), hull_s)
	place.box(Vector3(breach_side * hw, deck_h, hl - (hl - 2.2) * 0.5), Vector3(0.48, deck_h + 0.35, hl - 2.2), hull_s)
	# Bow & Stern walls + pointed prow ribs
	place.box(Vector3(0, 0, -hl), Vector3(w, full_h, 0.52), hull_s)
	place.box(Vector3(0, 0, hl), Vector3(w, full_h, 0.52), hull_s)
	place.box(Vector3(0, 1.5, -hl - 2.4), Vector3(w * 0.55, full_h - 1.2, 4.4), hull_s)
	place.box(Vector3(0, 3.2, -hl - 5.2), Vector3(w * 0.24, full_h - 2.6, 2.4), hull_s)
	# Weather deck bulwark railings
	place.box(Vector3(-hw, 2.0 * deck_h + 0.3, 0), Vector3(0.32, 1.15, l), hull_s)
	place.box(Vector3(hw, 2.0 * deck_h + 0.3, -hl * 0.55), Vector3(0.32, 1.15, hl * 0.8), hull_s)
	place.box(Vector3(hw, 2.0 * deck_h + 0.3, hl * 0.55), Vector3(0.32, 1.15, hl * 0.8), hull_s)
	# Aft Wheelhouse Bridge canopy + roof trim cornice on Deck 3
	place.box(Vector3(0, 2.0 * deck_h + 3.2, hl - 3.0), Vector3(w * 0.72, 0.28, 4.4), wood_s)
	place.box(Vector3(0, 2.0 * deck_h + 3.48, hl - 5.15), Vector3(w * 0.74, 0.34, 0.24), hull_s, 0.0, "", false)
	place.box(Vector3(0, 2.0 * deck_h + 3.48, hl - 0.85), Vector3(w * 0.74, 0.34, 0.24), hull_s, 0.0, "", false)
	for px in [-w * 0.33, w * 0.33]:
		for pz in [hl - 5.0, hl - 1.0]:
			place.pillar(Vector3(px, 2.0 * deck_h + 0.3, pz), 3.0, 0.42, hull_s, 8)
	# Broken tilting mast rising from Weather Deck
	place.beam(Vector3(0, 2.0 * deck_h + 0.3, -3.5), Vector3(r.randf_range(-2.5, 2.5), 2.0 * deck_h + 9.2, -4.5), 0.44, 0.44, hull_s, true)
	place.beam(Vector3(-4.2, 2.0 * deck_h + 5.6, -4.0), Vector3(4.2, 2.0 * deck_h + 6.4, -4.2), 0.26, 0.26, hull_s, false)

	# Interior Bulkhead Partitions on Deck 2 (Middle Cabins) & Deck 1 (Cargo Hold)
	var bhd_fore_z := -3.6
	var bhd_aft_z := 3.6
	_bulkhead_wall(place, metal_s, deck_h + 0.32, bhd_fore_z, w, deck_h - 0.32, 2.8)
	_bulkhead_wall(place, metal_s, deck_h + 0.32, bhd_aft_z, w, deck_h - 0.32, 2.8)
	_bulkhead_wall(place, metal_s, 0.35, bhd_aft_z, w, deck_h - 0.35, 2.9)

	# Hull structural ribs + horizontal hull strakes along both exterior sides & interior timber beams!
	for rz_i in 7:
		var rz := lerpf(-hl + 1.4, hl - 1.4, float(rz_i) / 6.0)
		place.box(Vector3(-breach_side * (hw + 0.28), 0.1, rz), Vector3(0.32, full_h + 0.8, 0.36), metal_s, 0.0, "", false)
		if absf(rz) > 2.4:
			place.box(Vector3(breach_side * (hw + 0.28), 0.1, rz), Vector3(0.32, full_h + 0.8, 0.36), metal_s, 0.0, "", false)
		# Interior overhead timber rafters on Deck 1 & Deck 2
		if absf(rz - fore_z) > 2.2 and absf(rz - aft_z) > 2.2:
			place.box(Vector3(0, deck_h - 0.34, rz), Vector3(w - 0.6, 0.32, 0.34), hull_s, 0.0, "", false)
			if absf(rz - hatch_z) > 2.4:
				place.box(Vector3(0, 2.0 * deck_h - 0.34, rz), Vector3(w - 0.6, 0.32, 0.34), hull_s, 0.0, "", false)
	# Horizontal iron gunwale strakes framing the decks on exterior hull
	for sy in [deck_h - 0.1, 2.0 * deck_h - 0.1]:
		place.box(Vector3(-breach_side * (hw + 0.32), sy, 0.0), Vector3(0.28, 0.36, l + 0.4), metal_s, 0.0, "", false)
		place.box(Vector3(breach_side * (hw + 0.32), sy, -hl + (hl - 2.3) * 0.5), Vector3(0.28, 0.36, hl - 2.3), metal_s, 0.0, "", false)
		place.box(Vector3(breach_side * (hw + 0.32), sy, hl - (hl - 2.3) * 0.5), Vector3(0.28, 0.36, hl - 2.3), metal_s, 0.0, "", false)
	# Splintered hull planks jutting around the breach opening + coral growing on the sunken hull!
	place.beam(Vector3(breach_side * hw, deck_h + 0.4, -2.5), Vector3(breach_side * (hw + 1.4), deck_h + 1.1, -1.6), 0.22, 0.35, wood_s, false)
	place.beam(Vector3(breach_side * hw, deck_h + 2.8, 2.6), Vector3(breach_side * (hw + 1.3), deck_h + 2.1, 1.7), 0.22, 0.35, wood_s, false)
	place.prop(["coral/coral_3f051742"], Vector3(breach_side * (hw + 0.4), 0.2, 4.5), 0.4, 1.4, "none")
	place.prop(["coral/coral_6987bd1a"], Vector3(-breach_side * (hw + 0.4), 0.2, -3.5), 1.8, 1.3, "none")

	# Nautical Props (ship wheel, cannons, anchor, barrels, table, lanterns, crates, shelf)
	place.prop(["ship_wheel/ship_helm_019353da"], Vector3(0, 2.0 * deck_h + 0.35, hl - 2.6), PI, 1.35, "box")
	place.prop(["pirate_kit/prop_cannon"], Vector3(-hw + 1.4, 2.0 * deck_h + 0.35, -3.0), -PI * 0.5, 1.25, "box")
	place.prop(["pirate_kit/prop_cannon"], Vector3(-hw + 1.4, 2.0 * deck_h + 0.35, 2.5), -PI * 0.5, 1.25, "box")
	place.prop(["anchor/anchor_7549ebc6"], Vector3(breach_side * (hw + 1.5), 0.1, -hl + 1.5), r.randf() * TAU, 2.2, "none")
	place.prop(["dungeon_remastered/barrel_large"], Vector3(-hw + 1.5, 0.36, -1.5), 0.0, 1.15, "box")
	place.prop(["dungeon_remastered/barrel_large"], Vector3(hw - 1.5, 0.36, 1.6), 0.6, 1.10, "box")
	place.prop(["dungeon_remastered/barrel_large"], Vector3(hw - 1.6, deck_h + 0.33, -1.8), 1.1, 1.05, "box")
	place.prop(["dungeon_remastered/table_long"], Vector3(-hw + 2.2, deck_h + 0.33, 0.0), 0.0, 0.85, "box")
	place.prop(["dungeon_remastered/shelves"], Vector3(hw - 1.1, deck_h + 0.33, hl - 2.4), -PI * 0.5, 1.8, "box")
	place.prop(["lantern/old_lantern_70ec1b6c"], Vector3(-hw + 1.6, deck_h + 1.22, 0.0), 0.0, 0.45, "none")
	place.prop(["lantern/old_lantern_70ec1b6c"], Vector3(-hw + 1.4, 1.55, -1.5), 0.0, 0.45, "none")

	place.frame = Transform3D()

	# Interactive watertight doors, cuttables, air pocket, cutter chest, loose crates & relic #3
	var door_fore := Props.SeaDoor.new(_frame_pos(xf, Vector3(0, deck_h + 0.32, bhd_fore_z)), yaw, 2.7, 3.0, false, false)
	var door_aft := Props.SeaDoor.new(_frame_pos(xf, Vector3(0, deck_h + 0.32, bhd_aft_z)), yaw, 2.7, 3.0, false, false)
	var grate_vault := Props.CuttableBarrier.new(_frame_pos(xf, Vector3(0, 0.35, bhd_aft_z)), yaw, "grate", 2.9, 3.1, false)
	var chain_hatch := Props.CuttableBarrier.new(_frame_pos(xf, Vector3(0, deck_h + 0.05, aft_z)), yaw, "chain_crate", 3.6, 1.2, true)
	parent.add_child(door_fore)
	parent.add_child(door_aft)
	parent.add_child(grate_vault)
	parent.add_child(chain_hatch)

	var cutter_chest := Props.SunkenChest.new(_frame_pos(xf, Vector3(-hw + 2.2, deck_h + 0.35, hl - 2.0)), yaw + PI * 0.5, "Tool Locker")
	parent.add_child(cutter_chest)

	var air_pos := _frame_pos(xf, Vector3(0, deck_h + 2.8, 0.2))
	var air_pocket := Props.AirPocket.new(air_pos, 2.8)
	parent.add_child(air_pocket)

	# Loose underwater RigidBody3D crates/barrels that bump & drift on Deck 1 & Deck 2!
	var drift_1 := Props.SeaBody.new(_frame_pos(xf, Vector3(1.6, deck_h + 0.8, 1.0)), "crate", "dungeon_remastered/box_large", 0.85, false, false)
	var drift_2 := Props.SeaBody.new(_frame_pos(xf, Vector3(-1.4, 0.9, -1.2)), "barrel", "dungeon_remastered/barrel_small", 0.82, true, false)
	parent.add_child(drift_1)
	parent.add_child(drift_2)

	if seen:
		var wlight := OmniLight3D.new()
		wlight.light_color = Color(1.0, 0.78, 0.42)
		wlight.light_energy = 2.8
		wlight.omni_range = 16.0
		wlight.position = _frame_pos(xf, Vector3(0, deck_h + 2.6, 0))
		parent.add_child(wlight)
		var hlight := OmniLight3D.new()
		hlight.light_color = Color(0.55, 0.88, 1.0)
		hlight.light_energy = 1.9
		hlight.omni_range = 14.0
		hlight.position = _frame_pos(xf, Vector3(0, 2.2, hl - 2.5))
		parent.add_child(hlight)

	return {
		"deck3": _frame_pos(xf, Vector3(0, 2.0 * deck_h + 1.4, -1.0)),
		"breach_out": _frame_pos(xf, Vector3(breach_side * (hw + 3.6), deck_h + 1.5, 0.0)),
		"hull_side_opp": _frame_pos(xf, Vector3(-breach_side * (hw + 4.0), deck_h + 2.5, 0.0)),
		"hull_bow": _frame_pos(xf, Vector3(0, deck_h + 2.5, -hl - 7.0)),
		"hull_stern": _frame_pos(xf, Vector3(0, deck_h + 2.5, hl + 4.5)),
		"deck2_mid": _frame_pos(xf, Vector3(0, deck_h + 1.4, 0.0)),
		"deck2_da_front": _frame_pos(xf, Vector3(0, deck_h + 1.4, bhd_aft_z - 0.85)),
		"deck2_df_front": _frame_pos(xf, Vector3(0, deck_h + 1.4, bhd_fore_z + 0.85)),
		"deck2_fore": _frame_pos(xf, Vector3(0, deck_h + 1.4, fore_z)),
		"deck2_aft": _frame_pos(xf, Vector3(0, deck_h + 1.4, aft_z)),
		"deck1_fore": _frame_pos(xf, Vector3(0, 1.4, fore_z)),
		"deck1_mid": _frame_pos(xf, Vector3(0, 1.4, 0.0)),
		"deck1_vault": _frame_pos(xf, Vector3(0, 1.4, aft_z)),
		"door_fore": door_fore,
		"door_aft": door_aft,
		"grate_vault": grate_vault,
		"chain_hatch": chain_hatch,
		"cutter_chest": cutter_chest,
		"air_pos": air_pos,
		"relic_pos": _frame_pos(xf, Vector3(0, 1.1, hl - 2.4)),
		"shell_1": _frame_pos(xf, Vector3(0, 2.0 * deck_h + 1.0, hl - 3.2)),
		"shell_2": _frame_pos(xf, Vector3(hw - 2.2, deck_h + 1.1, -0.5)),
	}


static func _bulkhead_wall(place: Node3D, mat_s: String, y0: float, z: float, w: float, h: float, door_w: float) -> void:
	var side_w := maxf(0.5, (w - door_w) * 0.5)
	place.box(Vector3(-w * 0.5 + side_w * 0.5, y0, z), Vector3(side_w, h, 0.34), mat_s)
	place.box(Vector3(w * 0.5 - side_w * 0.5, y0, z), Vector3(side_w, h, 0.34), mat_s)
	if h > 3.1:
		place.box(Vector3(0, y0 + 3.0, z), Vector3(door_w, h - 3.0, 0.34), mat_s)


# ---- 2. DROWNED VILLAGE (Sunken cottages, stone well, Ballast Counterweight Shrine) ---------
static func build_village(place: Node3D, parent: Node3D, r: RandomNumberGenerator, center: Vector3, yaw: float) -> Dictionary:
	var xf := Transform3D(Basis(Vector3.UP, yaw), center)
	place.frame = xf

	var stone_s := "stone wall"
	var moss_s := "cobblestones #5c6e62"
	var roof_s := "roof tiles #485654"

	place.box(Vector3(0, -0.25, 0), Vector3(17.0, 0.35, 17.0), moss_s)
	place.prop(["well/the_well_7a3a42bd"], Vector3(0, 0.1, 0), r.randf() * TAU, 2.3, "box")

	var house_specs := [
		{"at": Vector3(-8.2, 0.0, -5.5), "yaw": 0.4, "w": 6.4, "d": 5.8, "h": 4.2},
		{"at": Vector3(8.2, 0.0, -5.0), "yaw": -0.35, "w": 6.0, "d": 6.0, "h": 4.0},
		{"at": Vector3(-7.8, 0.0, 6.2), "yaw": 2.45, "w": 5.8, "d": 5.4, "h": 3.8},
		{"at": Vector3(7.6, 0.0, 6.4), "yaw": -2.35, "w": 6.2, "d": 5.6, "h": 4.1},
	]
	for idx in house_specs.size():
		var hs: Dictionary = house_specs[idx]
		var hxf := xf * Transform3D(Basis(Vector3.UP, hs.yaw), hs.at)
		place.frame = hxf
		var w_v: float = float(hs.w)
		var d_v: float = float(hs.d)
		var hw: float = w_v * 0.5
		var hd: float = d_v * 0.5
		var hh: float = float(hs.h)
		place.box(Vector3(0, -0.15, 0), Vector3(w_v, 0.25, d_v), moss_s)
		place.box(Vector3(0, 0, -hd), Vector3(w_v, hh, 0.45), stone_s)
		place.box(Vector3(-hw, 0, 0), Vector3(0.45, hh, d_v), stone_s)
		place.box(Vector3(hw, 0, 0), Vector3(0.45, hh, d_v), stone_s)
		var sw: float = (w_v - 2.6) * 0.5
		place.box(Vector3(-hw + sw * 0.5, 0, hd), Vector3(sw, hh, 0.45), stone_s)
		place.box(Vector3(hw - sw * 0.5, 0, hd), Vector3(sw, hh, 0.45), stone_s)
		place.box(Vector3(-hw * 0.35, hh, -hd * 0.35), Vector3(w_v * 0.65, 0.32, d_v * 0.65), roof_s)
		place.prop(["vine/simple_ivy_8db9a227"], Vector3(hw + 0.28, 1.1, 0.4), PI * 0.5, 2.2, "none")
		place.prop(["pot/amphora_174e9df0"], Vector3(-hw + 1.0, 0.1, -hd + 1.0), r.randf() * TAU, 0.72, "box")
		place.prop(["coral/coral_6987bd1a"], Vector3(-hw * 0.35, hh + 0.28, -hd * 0.35), r.randf() * TAU, 0.95, "none")

	# Shrine Vault at North end of plaza
	place.frame = xf
	var shrine_z := -10.0
	place.box(Vector3(0, -0.15, shrine_z), Vector3(7.2, 0.25, 6.4), moss_s)
	place.box(Vector3(0, 0, shrine_z - 3.1), Vector3(7.2, 4.6, 0.55), stone_s)
	place.box(Vector3(-3.5, 0, shrine_z), Vector3(0.55, 4.6, 6.4), stone_s)
	place.box(Vector3(3.5, 0, shrine_z), Vector3(0.55, 4.6, 6.4), stone_s)
	place.box(Vector3(0, 4.6, shrine_z), Vector3(7.4, 0.45, 6.6), stone_s)
	place.box(Vector3(-2.45, 0, shrine_z + 3.1), Vector3(2.3, 4.6, 0.55), stone_s)
	place.box(Vector3(2.45, 0, shrine_z + 3.1), Vector3(2.3, 4.6, 0.55), stone_s)
	place.box(Vector3(0, 3.1, shrine_z + 3.1), Vector3(2.8, 1.5, 0.55), stone_s)
	place.prop(["stone_arch/ruin_arch_var1_aa24db29"], Vector3(0, 0.0, shrine_z + 3.55), 0.0, 4.4, "none")
	place.prop(["stone_arch/ruin_arch_var1_aa24db29"], Vector3(0, 0.0, 9.2), 0.0, 4.8, "none")
	place.frame = Transform3D()

	var shrine_door := Props.SeaDoor.new(_frame_pos(xf, Vector3(0, 0.1, shrine_z + 3.1)), yaw, 2.7, 3.0, true, true, "Weigh down Ballast Plate")
	var plate_pos := _frame_pos(xf, Vector3(0, 0.12, shrine_z + 6.4))
	var plate := Props.BallastPlate.new(plate_pos)
	plate.triggered.connect(func(): shrine_door.unlock_and_open())
	parent.add_child(shrine_door)
	parent.add_child(plate)

	var block_1_pos := _frame_pos(xf, Vector3(-3.6, 0.4, shrine_z + 8.6))
	var block_2_pos := _frame_pos(xf, Vector3(3.8, 0.4, shrine_z + 8.2))
	var ballast_1 := Props.SeaBody.new(block_1_pos, "ballast", "dungeon_remastered/box_small_decorated", 0.72, false, true)
	var ballast_2 := Props.SeaBody.new(block_2_pos, "ballast", "dungeon_remastered/box_small_decorated", 0.72, false, true)
	parent.add_child(ballast_1)
	parent.add_child(ballast_2)

	var air_pos := _frame_pos(xf, Vector3(7.4, 2.6, -4.6))
	var air_pocket := Props.AirPocket.new(air_pos, 2.8)
	parent.add_child(air_pocket)

	var moray_pos := _frame_pos(xf, Vector3(-5.8, 0.8, 5.4))
	var moray_dir := (_frame_pos(xf, Vector3(0, 0.8, 2.5)) - moray_pos).normalized()

	return {
		"plaza": _frame_pos(xf, Vector3(0, 1.4, 3.5)),
		"entry": _frame_pos(xf, Vector3(0, 1.6, 10.5)),
		"plate_pos": plate_pos,
		"ballast_1": ballast_1,
		"ballast_2": ballast_2,
		"plate": plate,
		"shrine_door": shrine_door,
		"shrine_in": _frame_pos(xf, Vector3(0, 1.4, shrine_z)),
		"relic_pos": _frame_pos(xf, Vector3(0, 1.1, shrine_z - 0.8)),
		"air_pos": air_pos,
		"moray_pos": moray_pos,
		"moray_dir": moray_dir,
		"shell_1": _frame_pos(xf, Vector3(-7.6, 1.0, -5.2)),
		"shell_2": _frame_pos(xf, Vector3(7.2, 1.0, 6.2)),
	}


# ---- 3. DEEP TRENCH BELL OUTPOST, OLD SEA GATE & ABYSSAL SANCTUARY --------------------------
static func build_deep_trench(place: Node3D, parent: Node3D, _r: RandomNumberGenerator, bell_pos: Vector3, gate_pos: Vector3, sanctuary_pos: Vector3, trench_dir: Vector3, get_relics: Callable) -> Dictionary:
	var seen := DisplayServer.get_name() != "headless"
	var gate_yaw := atan2(trench_dir.x, trench_dir.z)
	var side_v := Vector3(-trench_dir.z, 0, trench_dir.x)

	# 1. Deep Diving Bell Outpost
	place.box(bell_pos + Vector3(0, -0.25, 0), Vector3(7.0, 0.4, 7.0), "stone tiles #3b444c")
	var deep_bell := Props.DivingBell.new(bell_pos + Vector3(0, 0.1, 0), false, "Deep Diving Bell")
	parent.add_child(deep_bell)

	# Salvage rack ~9m aside from Bell holding the Brass Battery Cell
	var batt_spot := bell_pos + side_v * 8.5 - trench_dir * 3.0
	batt_spot.y = bell_pos.y + 0.6
	place.box(batt_spot + Vector3(0, -0.7, 0), Vector3(2.8, 0.4, 2.4), "rusty metal")
	var battery_cell := Props.SeaBody.new(batt_spot + Vector3(0, 0.1, 0), "battery_cell", "battery/stylized_energy_cell_2d557cd4", 0.72, false, true)
	parent.add_child(battery_cell)

	# 2. Deep Trench Relic #5 Alcove behind Cuttable Chain Grate
	var alcove_pos := bell_pos - side_v * 10.5 + trench_dir * 3.5
	alcove_pos.y = bell_pos.y - 0.5
	var alc_yaw := atan2(side_v.x, side_v.z)
	var axf := Transform3D(Basis(Vector3.UP, alc_yaw), alcove_pos)
	place.frame = axf
	place.box(Vector3(0, -0.2, 0), Vector3(6.4, 0.35, 6.4), "rock cliff #2a303c")
	place.box(Vector3(0, 0, -3.0), Vector3(6.4, 4.4, 0.6), "rock cliff #2a303c")
	place.box(Vector3(-3.0, 0, 0), Vector3(0.6, 4.4, 6.4), "rock cliff #2a303c")
	place.box(Vector3(3.0, 0, 0), Vector3(0.6, 4.4, 6.4), "rock cliff #2a303c")
	place.box(Vector3(0, 4.4, 0), Vector3(6.6, 0.5, 6.6), "rock cliff #2a303c")
	place.box(Vector3(-2.35, 0, 3.0), Vector3(1.8, 4.4, 0.6), "rock cliff #2a303c")
	place.box(Vector3(2.35, 0, 3.0), Vector3(1.8, 4.4, 0.6), "rock cliff #2a303c")
	place.frame = Transform3D()

	var deep_grate := Props.CuttableBarrier.new(_frame_pos(axf, Vector3(0, 0.15, 3.0)), alc_yaw, "grate", 2.9, 3.2, false)
	parent.add_child(deep_grate)

	# 3. Old Sea Gate + Flanking Canyon Walls dressed with ancient pillars & boulders
	var gxf := Transform3D(Basis(Vector3.UP, gate_yaw), gate_pos)
	place.frame = gxf
	place.box(Vector3(-11.0, -1.0, 0), Vector3(16.0, 14.0, 2.2), "castle wall #2c3542")
	place.box(Vector3(11.0, -1.0, 0), Vector3(16.0, 14.0, 2.2), "castle wall #2c3542")
	place.box(Vector3(0, 6.2, 0), Vector3(10.0, 8.0, 2.2), "castle wall #2c3542")
	if seen:
		var saved_r: RandomNumberGenerator = place.r
		var vq := RandomNumberGenerator.new(); vq.seed = 901
		place.r = vq
		place.prop(["dungeon_remastered/pillar"], Vector3(-4.2, -0.2, 1.2), 0.0, 7.2, "none")
		place.prop(["dungeon_remastered/pillar"], Vector3(4.2, -0.2, 1.2), 0.0, 7.2, "none")
		place.prop(["pirate_kit/environment_rock_2"], Vector3(-8.2, 0.0, 1.6), 0.5, 4.2, "none")
		place.prop(["pirate_kit/environment_rock_1"], Vector3(8.2, 0.0, 1.6), 2.1, 4.0, "none")
		place.prop(["crystal/blue_crystals_2a7c720e"], Vector3(-5.5, 0.0, 1.8), 0.2, 1.8, "none")
		place.prop(["crystal/blue_crystals_2a7c720e"], Vector3(5.5, 0.0, 1.8), -0.4, 1.8, "none")
		place.r = saved_r
	place.frame = Transform3D()

	var sea_gate := Props.OldSeaGate.new(gate_pos, gate_yaw, get_relics)
	parent.add_child(sea_gate)

	# 4. Abyssal Sanctuary (ringed ancient columns + 3 glowing Thermal Air Vents!)
	var vents := []
	var vent_spots := []
	for i in 3:
		var a := float(i) * TAU / 3.0 + 0.5
		var vp := sanctuary_pos + Vector3(cos(a) * 10.5, 0.0, sin(a) * 10.5)
		var v := Props.ThermalVent.new(vp)
		parent.add_child(v)
		vents.append(v)
		vent_spots.append(vp + Vector3(0, 1.8, 0))
	for i in 8:
		var a := float(i) * TAU / 8.0 + 0.2
		var cp := sanctuary_pos + Vector3(cos(a) * 14.5, -0.4, sin(a) * 14.5)
		place.prop(["dungeon_remastered/pillar"], cp, a, 7.5, "box")
		if i % 2 == 0:
			var crp := sanctuary_pos + Vector3(cos(a + 0.18) * 12.6, -0.1, sin(a + 0.18) * 12.6)
			place.prop(["crystal/blue_crystals_2a7c720e"], crp, a, 1.9, "none")

	if seen:
		var gl := OmniLight3D.new()
		gl.light_color = Color(0.28, 0.88, 1.0)
		gl.light_energy = 2.4
		gl.omni_range = 18.0
		gl.position = gate_pos - trench_dir * 3.5 + Vector3(0, 3.6, 0)
		parent.add_child(gl)

	return {
		"deep_bell": deep_bell,
		"battery_cell": battery_cell,
		"batt_spot": batt_spot + Vector3(0, 0.8, 0),
		"deep_grate": deep_grate,
		"alcove_front": _frame_pos(axf, Vector3(0, 1.3, 4.2)),
		"alcove_in": _frame_pos(axf, Vector3(0, 1.3, 0.0)),
		"relic5_pos": _frame_pos(axf, Vector3(0, 1.1, -0.4)),
		"sea_gate": sea_gate,
		"gate_front": gate_pos - trench_dir * 3.0 + Vector3(0, 2.0, 0),
		"gate_back": gate_pos + trench_dir * 5.8 + Vector3(0, 2.0, 0),
		"sanctuary_mid": sanctuary_pos + Vector3(0, 3.2, 0),
		"vents": vents,
		"vent_spots": vent_spots,
	}
