extends RefCounted
## Builds all four Woodland Countries and the Moss-Crown Summit for Moss Wardens:
## 1. Fern-Canopy Terrace (aligned Moss-Boulder push puzzle, smooth 24 deg timber ramp, Bounce-Cap, Ladder, Hollow-Log Bridge, Fern-Wing Cloak, Glide Rings)
## 2. Reed-Water Weir & Old Mill (Elder Croak Riddle, Reed Pond Dive, Stone Bridge, Watermill Lift & Spinning Wheel)
## 3. Brookside Hare Track (5-Gate Meadow Loop, Bracken the Hare Rival Footrace)
## 4. Lichen Ruins & Bramble Hollow (Patrol Foes, Sun-Dial Timed Wisp Run, Push-Boulder Secret Chest, Breakable Barrels)
## 5. Moss-Crown Summit (Checkpoint, Monolith Ring Arena, Brambleback Boss, Heart-Seed of the Forest)

const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")
const Boss := preload("res://kit/boss.gd")
const Rival := preload("res://kit/rival.gd")
const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Props := preload("res://play/moss_wardens/props.gd")


# ---- Elder Croak NPC (Frog Sage with Woodland Riddle) ------------------------------------------------------------------------
class ElderCroak extends Node3D:
	var reach := 2.4
	var solved := false
	var _fig: Node3D
	var _mark: Node3D
	var _on_talk: Callable
	var _t := 0.0

	func setup(at: Vector3, yaw: float, on_talk: Callable) -> void:
		position = at
		rotation.y = yaw
		_on_talk = on_talk
		add_to_group("use")
		add_to_group("usable")
		add_to_group("mild")
		var body := StaticBody3D.new()
		body.collision_layer = 1
		var cs := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = 0.42
		cy.height = 1.15
		cs.shape = cy
		cs.position.y = 0.57
		body.add_child(cs)
		add_child(body)
		if not Lib.dark:
			_fig = Lib.make("ultimate_monsters/frog", 1.1)
			add_child(_fig)
			Lib.play(_fig, "idle")
			var m := Make.new()
			m.color = Color("ffd94a")
			m.box("glow", Vector3(0, 1.58, 0), Vector3(0.11, 0.3, 0.11), 0.03)
			m.ball("glow", Vector3(0, 1.34, 0), 0.065, 1.0, 10)
			_mark = m.node()
			add_child(_mark)
		Yard.thing(self, "Elder Croak", {"good": true, "use": true, "size": Vector3(0.9, 1.2, 0.9)})

	func hint() -> String:
		return "Speak with Elder Croak" if not solved else "Chat with Elder Croak"

	func use(_by: Node = null) -> bool:
		if _fig:
			Lib.play(_fig, "wave")
		if _on_talk.is_valid():
			_on_talk.call()
		return true

	func celebrate() -> void:
		solved = true
		if _mark:
			_mark.visible = false
		if _fig:
			Lib.play(_fig, "cheer")
		Marks.burst(get_parent(), global_position + Vector3(0, 1.1, 0), "stars", 1.8, Color("ffe45e"))

	func _process(d: float) -> void:
		_t += d
		if _mark and _mark.visible:
			_mark.rotation.y = _t * 1.8
			_mark.position.y = 0.06 * sin(_t * 3.2)
		if _fig and is_instance_valid(Yard.me):
			var p := to_local(Yard.me.global_position)
			if Vector2(p.x, p.z).length() < 7.0:
				_fig.rotation.y = lerp_angle(_fig.rotation.y, atan2(-p.x, -p.z), minf(1.0, 5.0 * d))


# ---- Country 1: Fern-Canopy Terrace ------------------------------------------------------------------------------------------
static func build_canopy(game: Node3D, w: Dictionary, r: RandomNumberGenerator) -> Dictionary:
	var place: Place = w.place
	var land = w.land
	var mood: Dictionary = w.mood
	var lo: Vector2 = w.canopy_lo
	var hi: Vector2 = w.canopy_hi
	var h_lo: float = w.h_canopy_lo
	var h_hi: float = w.h_canopy_hi
	var to_hi := (hi - lo).normalized()
	var side := Vector2(-to_hi.y, to_hi.x)
	var yaw_hi := atan2(-to_hi.x, -to_hi.y)

	# Planar-UV mossy stone court + nestled boulders & flowering shrubs around the rim
	var court_c := Vector3(lo.x, h_lo, lo.y)
	place.turned(court_c - Vector3(0, 0.16, 0), [[7.8, 0.0], [7.4, 0.2]], "mossy cobblestones", 16, false, true)
	for i in 8:
		var a := yaw_hi + TAU * float(i) / 8.0 + 0.35
		var rp := court_c + Vector3(sin(a) * 7.6, -0.1, cos(a) * 7.6)
		if place.off_roads(rp, 2.4):
			place.prop(mood.rock_a if i % 2 == 0 else mood.bush, rp, a, 1.4 if i % 2 == 0 else 1.25, "none")

	# Sculpted Ancient Canopy Archway guarding the aligned timber ramp to Upper Canopy Bluff (NO flat-topped wall trap!)
	var gate_2d := lo + to_hi * 4.6
	var gate_pos := Vector3(gate_2d.x, h_lo, gate_2d.y)
	var canopy_gate := Items.gate(game, gate_pos, {"turn": yaw_hi, "wide": 3.6, "high": 3.3, "shut": true, "name": "Canopy Root-Gate"})
	for s: float in [-1.0, 1.0]:
		var post_2d := gate_2d + side * s * 2.2
		var flank_2d := gate_2d + side * s * 3.85
		place.turned(Vector3(post_2d.x, h_lo, post_2d.y), [[0.72, 0.0], [0.56, 0.4], [0.48, 3.6], [0.6, 3.95]], "mossy stone wall", 8, true, true)
		place.prop(mood.rock_b, Vector3(flank_2d.x, h_lo - 0.15, flank_2d.y), yaw_hi + s * 0.6, 2.2, "box")
		place.prop(mood.bush, Vector3(flank_2d.x - to_hi.x * 1.1, h_lo, flank_2d.y - to_hi.y * 1.1), yaw_hi, 1.25, "none")
		place.prop("halloween_bits/post_lantern", Vector3(post_2d.x - to_hi.x * 1.15, h_lo, post_2d.y - to_hi.y * 1.15), yaw_hi + PI, 2.4, "trunk")
	place.beam(Vector3(gate_2d.x - side.x * 2.3, h_lo + 3.7, gate_2d.y - side.y * 2.3), Vector3(gate_2d.x + side.x * 2.3, h_lo + 3.7, gate_2d.y + side.y * 2.3), 0.78, 0.45, "mossy stone wall", false)

	# Root Pressure Plate & real RigidBody3D Moss-Boulder aligned straight in the open flat middle of Canopy Court!
	var boulder_2d := lo - to_hi * 2.1
	var plate_2d := lo + to_hi * 1.1
	var plate_pos := Vector3(plate_2d.x, h_lo + 0.04, plate_2d.y)
	var boulder_pos := Vector3(boulder_2d.x, h_lo + 0.06, boulder_2d.y)
	var plate := Props.PressurePlate.new()
	plate.setup(plate_pos, 1.55, func():
		canopy_gate.open(Yard.me)
		Yard.did("open"))
	game.add_child(plate)
	var boulder := Props.LooseBody.new()
	boulder.setup("moss boulder", boulder_pos, 19.0, "box", 1.05, "", plate)
	game.add_child(boulder)

	# Loose RigidBody3D wooden supply barrels near Canopy entry (physically bumped/rolled!)
	var loose_bodies := [boulder]
	for k in 2:
		var bp2: Vector2 = w.canopy_entry.lerp(lo, 0.35 + 0.22 * k) + side * (-0.55 if k == 0 else 0.75)
		var keg := Props.LooseBody.new()
		keg.setup("supply barrel", land.on(bp2.x, bp2.y, 0.05), 8.5, "cyl", 0.88, "fantasy_props_megakit/barrel")
		game.add_child(keg)
		loose_bodies.append(keg)

	# Zero-desync Breakable barrels & pots with healing hearts and coins
	var brk := Props.BreakProp.new()
	var brk_2d := lo - side * 4.8 + to_hi * 0.6
	brk.setup(Vector3(brk_2d.x, h_lo, brk_2d.y), "barrel", [["coin", 3], "heart"])
	game.add_child(brk)
	var brk2 := Props.BreakProp.new()
	var brk2_2d := lo + side * 4.8 - to_hi * 1.2
	brk2.setup(Vector3(brk2_2d.x, h_lo, brk2_2d.y), "pot", [["coin", 2]])
	game.add_child(brk2)

	# Patrolling Spore-Mushnub guarding Canopy Terrace
	var foe_2d := lo - to_hi * 2.8 + side * 3.4
	var mush := Foe.new("slime", {
		"look": ["ultimate_monsters/mushnub"],
		"tall": 0.95, "wide": 0.42, "hearts": 2.0 + floorf(Yard.hard * 2.0),
		"names": "Spore-Mushnub", "roam": 3.5, "stomp": 2.0, "drops": ["heart", "coin"],
	})
	mush.position = Vector3(foe_2d.x, h_lo + 0.1, foe_2d.y)
	game.add_child(mush)

	# Gentle ~23 deg Timber Viaduct Ramp centered straight behind Canopy Root-Gate up to Upper Canopy Bluff!
	var foot_2d := lo + to_hi * 6.2
	var ramp_a := Vector3(foot_2d.x, h_lo + 0.06, foot_2d.y)
	var ramp_b := Vector3(hi.x - to_hi.x * 4.6, h_hi + 0.04, hi.y - to_hi.y * 4.6)
	place.bridge(ramp_a, ramp_b, 3.4, "wood", "old wood planks", 5.5)

	# Giant elastic Bounce-Cap Toadstool cleanly in the open beside the ramp (zero wall overlap!)
	var cap_2d := foot_2d + side * 4.0 + to_hi * 2.6
	var cap_pos := Vector3(cap_2d.x, land.y(cap_2d.x, cap_2d.y), cap_2d.y)
	var hi_land := Vector3(hi.x - to_hi.x * 2.0 + side.x * 1.6, h_hi + 0.25, hi.y - to_hi.y * 2.0 + side.y * 1.6)
	var bounce_cap := Props.BounceCap.new()
	bounce_cap.setup(cap_pos, hi_land, 14.5, 1.25, Color("e85038"))
	game.add_child(bounce_cap)

	# Side mossy cliff retaining wall + climbable wooden ladder on the bluff edge
	var lad_base_2d := hi - to_hi * 6.0 + side * 4.6
	var lad_y: float = land.y(lad_base_2d.x, lad_base_2d.y)
	if h_hi - lad_y > 1.8:
		var out_v := Vector3(-to_hi.x, 0.0, -to_hi.y)
		place.box(Vector3(lad_base_2d.x, lad_y, lad_base_2d.y) - out_v * 0.55, Vector3(2.4, h_hi - lad_y, 1.1), "mossy stone wall", yaw_hi)
		place.ladder(Vector3(lad_base_2d.x, lad_y, lad_base_2d.y), h_hi - lad_y, out_v, "old wood planks")

	# Upper Canopy Bluff Timber Lookout Deck with railings & hero oak
	var hi_c := Vector3(hi.x, h_hi, hi.y)
	place.box(hi_c - Vector3(0, 0.22, 0), Vector3(11.0, 0.28, 11.0), "old wood planks", yaw_hi)
	var fwd3 := Vector3(to_hi.x, 0, to_hi.y)
	var side3 := Vector3(side.x, 0, side.y)
	place.railing([hi_c + fwd3 * 5.3 - side3 * 5.3, hi_c + fwd3 * 5.3 + side3 * 5.3], "old wood planks", "planks", 1.0)
	place.railing([hi_c - side3 * 5.3 - fwd3 * 5.3, hi_c - side3 * 5.3 + fwd3 * 5.3], "old wood planks", "planks", 1.0)
	var shelter_2d := hi + to_hi * 3.8 + side * 2.5
	place.prop("medieval_hexagon/building_home_a_green", Vector3(shelter_2d.x, h_hi, shelter_2d.y), yaw_hi + PI, 5.2, "box")
	place.prop(mood.hero_tree, Vector3(hi.x + to_hi.x * 8.6 - side.x * 7.6, h_hi - 0.8, hi.y + to_hi.y * 8.6 - side.y * 7.6), yaw_hi, 11.5, "trunk")
	place.prop("halloween_bits/post_lantern", Vector3(hi.x - side.x * 4.5, h_hi, hi.y - side.y * 4.5), yaw_hi, 2.4, "trunk")
	place.lamp(Vector3(hi.x, h_hi + 2.6, hi.y), Color("ffd37a"), 2.5, 13.0)

	# Fern-Wing Cloak Shrine on Upper Canopy Bluff (unlocks Gliding!)
	var cloak_pos := Vector3(hi.x - side.x * 2.0, h_hi + 0.05, hi.y - side.y * 2.0)
	var cloak := Props.CloakShrine.new()
	cloak.setup(cloak_pos)
	game.add_child(cloak)

	# Sun-Cap Mushroom (hearth brew ingredient!) sitting right beside the ramp top for easy carrying down!
	var stump_pos := Vector3(hi.x - to_hi.x * 2.8 - side.x * 3.2, h_hi, hi.y - to_hi.y * 2.8 - side.y * 3.2)
	place.prop("ultimatenature/treestump_moss", stump_pos, r.randf() * TAU, 0.58, "none")
	var sun_cap := Items.thing(game, "sun cap", stump_pos + Vector3(0, 0.52, 0), {
		"model": "ultimatecrops/mushroom_3",
		"tall": 0.58,
		"name": "sun cap",
	})

	# Hollow Fallen-Log Narrow Bridge extending to a mossy outcrop holding Canopy Light-Seed!
	var log_a := hi_c + side3 * 4.6 + Vector3(0, 0.08, 0)
	var log_b := log_a + side3 * 6.0 + Vector3(0, 0.2, 0)
	place.beam(log_a - Vector3(0, 0.2, 0), log_b - Vector3(0, 0.2, 0), 1.1, 0.45, "tree bark", true)
	var out_c := log_b + side3 * 1.6
	place.turned(out_c - Vector3(0, 0.45, 0), [[2.1, 0.0], [1.9, 0.65]], "mossy stone wall", 12, true, true)
	var seed_pos := out_c + Vector3(0, 0.2, 0)
	var canopy_seed := Props.LightSeed.new()
	canopy_seed.setup(seed_pos, "Canopy Light-Seed", true)
	game.add_child(canopy_seed)

	# Spore-Ring Glide Course swooping from Upper Canopy Bluff back toward Heart Meadow!
	var glide_dir := (Vector2.ZERO - hi).normalized()
	var glide_yaw := atan2(-glide_dir.x, -glide_dir.y)
	var glide_rings := []
	for k in 3:
		var t := 0.22 + 0.22 * float(k)
		var p2 := hi.lerp(Vector2.ZERO, t)
		var gy := lerpf(h_hi + 0.4, w.h_hub + 2.2, float(k) / 2.6)
		var ring := Props.GlowRing.new()
		ring.setup(Vector3(p2.x, gy, p2.y), glide_yaw, 2.3, Color("6eff9a"), true)
		game.add_child(ring)
		glide_rings.append(ring)

	# Dense, clean Spots & Roads up and down the gentle 24 deg ramp!
	place.spot("canopy court", Vector3(lo.x, h_lo, lo.y), 2.6)
	place.spot("canopy boulder", boulder_pos, 2.0)
	place.spot("canopy plate", plate_pos, 2.0)
	place.spot("canopy foot", ramp_a, 2.4)
	place.spot("canopy mid 1", ramp_a.lerp(ramp_b, 0.35), 2.2)
	place.spot("canopy mid 2", ramp_a.lerp(ramp_b, 0.70), 2.2)
	place.spot("canopy top", ramp_b, 2.5)
	place.spot("canopy deck", hi_c, 2.8)
	place.spot("canopy seed", seed_pos, 1.8)
	place.road("canopy entry", "canopy boulder", "walk")
	place.road("canopy entry", "canopy court", "walk")
	place.road("canopy boulder", "canopy court", "walk")
	place.road("canopy court", "canopy plate", "walk")
	place.road("canopy plate", "canopy foot", "door", func() -> bool: return canopy_gate.can_pass())
	place.road("canopy court", "canopy foot", "door", func() -> bool: return canopy_gate.can_pass())
	place.road("canopy foot", "canopy mid 1", "walk")
	place.road("canopy mid 1", "canopy mid 2", "walk")
	place.road("canopy mid 2", "canopy top", "walk")
	place.road("canopy top", "canopy deck", "walk")
	place.road("canopy deck", "canopy seed", "walk")

	return {
		"gate": canopy_gate,
		"plate": plate,
		"boulder": boulder,
		"bounce_cap": bounce_cap,
		"cloak": cloak,
		"sun_cap": sun_cap,
		"sun_cap_home": stump_pos + Vector3(0, 0.52, 0),
		"seed": canopy_seed,
		"glide_rings": glide_rings,
		"foes": [mush],
		"loose": loose_bodies,
		"log_mid": log_a.lerp(log_b, 0.5),
	}


# ---- Country 2: Reed-Water Weir & Old Mill -----------------------------------------------------------------------------------
static func build_weir(game: Node3D, w: Dictionary, r: RandomNumberGenerator, on_croak_talk: Callable) -> Dictionary:
	var place: Place = w.place
	var land = w.land
	var mood: Dictionary = w.mood
	var pond_c: Vector2 = w.pond_c
	var weir_entry: Vector2 = w.weir_entry
	var mill_c: Vector2 = w.mill_c
	var water_y: float = w.water_y
	var to_pond := (pond_c - weir_entry).normalized()
	var side := Vector2(-to_pond.y, to_pond.x)
	var yaw_pond := atan2(-to_pond.x, -to_pond.y)

	# Wooden Jetty extending from dry bank out over Reed Pond
	var bank_2d := pond_c - to_pond * 10.4
	var bank_y: float = maxf(water_y + 0.55, land.y(bank_2d.x, bank_2d.y))
	var jetty_end_2d := pond_c - to_pond * 4.8
	var jetty_a := Vector3(bank_2d.x, bank_y + 0.08, bank_2d.y)
	var jetty_b := Vector3(jetty_end_2d.x, water_y + 0.55, jetty_end_2d.y)
	place.bridge(jetty_a, jetty_b, 3.0, "wood", "old wood planks", 4.0)
	place.box(jetty_b - Vector3(0, 0.25, 0), Vector3(4.2, 0.28, 4.2), "old wood planks", yaw_pond)
	for s: float in [-1.0, 1.0]:
		place.prop("halloween_bits/post_lantern", jetty_a + Vector3(side.x * s * 1.9, 0.0, side.y * s * 1.9), yaw_pond, 2.3, "trunk")
	var lad_out := Vector3(to_pond.x, 0.0, to_pond.y)
	place.ladder(jetty_b + lad_out * 2.05 - Vector3(0, 1.5, 0), 1.65, lad_out, "old wood planks")

	# Moored wooden rowboat floating cleanly in open water, lily pads & lush shoreline boulders/bushes
	var boat_2d := pond_c - to_pond * 2.6 + side * 4.4
	place.prop("boat/medieval_fantasy_boat_719224df", Vector3(boat_2d.x, water_y - 0.08, boat_2d.y), yaw_pond + 0.5, 1.15, "none")
	for i in 8:
		var a := TAU * float(i) / 8.0 + r.randf() * 0.4
		var rad := r.randf_range(3.0, 7.0)
		var lp := pond_c + Vector2(cos(a), sin(a)) * rad
		place.prop("medieval_hexagon/waterlily_a" if i % 2 == 0 else "medieval_hexagon/waterlily_b", Vector3(lp.x, water_y + 0.03, lp.y), r.randf() * TAU, 0.14, "none")
		var sh := pond_c + Vector2(cos(a), sin(a)) * 11.0
		var shp: Vector3 = land.on(sh.x, sh.y, -0.05)
		if place.off_roads(shp, 2.4):
			place.prop(mood.rock_a if i % 2 == 0 else mood.bush, shp, a, 1.4 if i % 2 == 0 else 1.25, "none")

	# Elder Croak sitting on the wooden jetty waiting with his riddle!
	var croak_pos := jetty_b + Vector3(side.x * 1.1, 0.04, side.y * 1.1)
	var croak := ElderCroak.new()
	croak.setup(croak_pos, yaw_pond + PI, on_croak_talk)
	game.add_child(croak)
	var dew_pos := jetty_b - Vector3(side.x * 1.15, -0.05, side.y * 1.15)

	# Sunken Pond Light-Seed resting underwater in the center of Reed Pond!
	var pond_floor_y: float = land.y(pond_c.x, pond_c.y)
	var sunken_pos := Vector3(pond_c.x, maxf(pond_floor_y + 0.25, water_y - 1.55), pond_c.y)
	place.turned(Vector3(pond_c.x, pond_floor_y - 0.1, pond_c.y), [[1.4, 0.0], [1.2, 0.35]], "mossy stone wall", 10, true, true)
	var pond_seed := Props.LightSeed.new()
	pond_seed.setup(sunken_pos, "Sunken Pond Light-Seed", true)
	game.add_child(pond_seed)

	# Mossy Stone Arch Bridge connecting Weir Entry Bank -> Watermill Bank!
	var br_a_2d := bank_2d + (mill_c - bank_2d).normalized() * 2.8
	var br_b_2d := mill_c - (mill_c - bank_2d).normalized() * 5.0
	var br_a: Vector3 = land.on(br_a_2d.x, br_a_2d.y, 0.1)
	var br_b: Vector3 = land.on(br_b_2d.x, br_b_2d.y, 0.1)
	place.bridge(br_a, br_b, 3.0, "stone", "mossy stone wall", 5.0)

	# Old Watermill Bank
	var mill_y: float = land.y(mill_c.x, mill_c.y)
	var mill_dir := (mill_c - pond_c).normalized()
	var mill_side := Vector2(-mill_dir.y, mill_dir.x)
	var mill_yaw := atan2(-mill_dir.x, -mill_dir.y)
	var bldg_2d := mill_c + mill_dir * 4.5 + mill_side * 2.2
	place.prop("medieval_hexagon/building_watermill_green", Vector3(bldg_2d.x, mill_y - 0.1, bldg_2d.y), mill_yaw + PI, 7.6, "box")
	var wheel_2d := mill_c + mill_dir * 1.8 - mill_side * 2.0
	var wheel := Props.WaterWheel.new()
	wheel.setup(Vector3(wheel_2d.x, water_y - 0.2, wheel_2d.y), mill_yaw, 2.2)
	game.add_child(wheel)
	place.prop("halloween_bits/post_lantern", Vector3(mill_c.x - mill_side.x * 4.2, mill_y, mill_c.y - mill_side.y * 4.2), mill_yaw, 2.4, "trunk")
	place.lamp(Vector3(mill_c.x, mill_y + 2.8, mill_c.y), Color("ffd175"), 2.4, 12.0)

	# Loose RigidBody3D Mill Grain Kegs right by the Mill Bridge end + Weir trail edge!
	var loose_bodies := []
	for k in 2:
		var kp := br_b + Vector3(mill_side.x * (-0.7 + 1.5 * k), 0.05, mill_side.y * (-0.7 + 1.5 * k)) + Vector3(mill_dir.x, 0, mill_dir.y) * 1.4
		var keg := Props.LooseBody.new()
		keg.setup("mill keg", kp, 8.5, "cyl", 0.9, "fantasy_props_megakit/barrel")
		game.add_child(keg)
		loose_bodies.append(keg)
	var weir_keg_2d := weir_entry.lerp(bank_2d, 0.48) + side * 0.65
	var weir_keg := Props.LooseBody.new()
	weir_keg.setup("weir barrel", land.on(weir_keg_2d.x, weir_keg_2d.y, 0.05), 8.0, "cyl", 0.86, "fantasy_props_megakit/barrel")
	game.add_child(weir_keg)
	loose_bodies.append(weir_keg)

	# Briar Wolf guarding the Watermill yard
	var wolf_2d := mill_c - mill_dir * 1.0 + mill_side * 3.4
	var wolf := Foe.new("wolf", {
		"look": ["ultimate_animated_animals/wolf"],
		"tall": 1.05, "hearts": 2.0 + floorf(Yard.hard * 2.5),
		"names": "Briar Wolf", "roam": 4.8, "drops": ["heart", "coin"],
	})
	wolf.position = Vector3(wolf_2d.x, mill_y + 0.1, wolf_2d.y)
	game.add_child(wolf)

	# Mill Sluice Gate (locked with Elder Croak's Sluice Key!) -> Moving Wooden Lift -> Framed Mill Loft Deck!
	var gate_2d := mill_c + mill_dir * 0.6 - mill_side * 2.2
	var mill_gate := Items.gate(game, Vector3(gate_2d.x, mill_y, gate_2d.y), {
		"turn": mill_yaw, "wide": 2.8, "high": 3.0, "key": "sluice", "name": "Mill Sluice Gate",
	})
	var lift_2d := mill_c + mill_dir * 4.0 - mill_side * 2.4
	var lift_foot := Vector3(lift_2d.x, mill_y + 0.25, lift_2d.y)
	var mill_lift := Items.lift(game, lift_foot, 3.8, {
		"size": Vector3(2.8, 0.35, 2.8), "look": "wood", "speed": 2.6, "wait": 0.35, "back": 5.5,
		"name": "Mill Water-Lift",
	})
	var loft_2d := lift_2d + mill_dir * 4.0
	var loft_y := mill_y + 4.0
	var loft_c := Vector3(loft_2d.x, loft_y, loft_2d.y)
	var mdir3 := Vector3(mill_dir.x, 0, mill_dir.y)
	var mside3 := Vector3(mill_side.x, 0, mill_side.y)
	place.box(loft_c - Vector3(0, 0.35, 0), Vector3(5.6, 0.38, 5.6), "old wood planks", mill_yaw)
	for sx: float in [-2.4, 2.4]:
		for sz: float in [-2.4, 2.4]:
			var post := Vector3(loft_2d.x, mill_y, loft_2d.y) + mdir3 * sz + mside3 * sx
			place.beam(post, post + Vector3(0, 3.85, 0), 0.32, 0.32, "tree bark", true)
			place.prop(mood.rock_a, post + Vector3(0, -0.1, 0), mill_yaw, 1.1, "none")
	place.railing([loft_c + mdir3 * 2.6 - mside3 * 2.6, loft_c + mdir3 * 2.6 + mside3 * 2.6], "old wood planks", "planks", 1.0)
	place.railing([loft_c - mside3 * 2.6 - mdir3 * 2.6, loft_c - mside3 * 2.6 + mdir3 * 2.6], "old wood planks", "planks", 1.0)
	place.prop("halloween_bits/post_lantern", loft_c + mdir3 * 2.2 - mside3 * 2.2, mill_yaw, 2.1, "none")

	var mill_seed_pos := loft_c + Vector3(0, 0.08, 0)
	var mill_seed := Props.LightSeed.new()
	mill_seed.setup(mill_seed_pos, "Watermill Light-Seed", true)
	game.add_child(mill_seed)
	var drop_a := loft_c + mside3 * 2.8
	var drop_b := Vector3(loft_2d.x + mill_side.x * 7.6 - mill_dir.x * 3.5, mill_y + 0.05, loft_2d.y + mill_side.y * 7.6 - mill_dir.y * 3.5)
	place.bridge(drop_a, drop_b, 2.2, "wood", "old wood planks", 5.0)

	# Spots & Roads
	place.spot("weir bank", jetty_a, 2.4)
	place.spot("jetty end", jetty_b, 2.2)
	place.spot("pond surface", Vector3(pond_c.x, water_y - 0.2, pond_c.y), 2.6)
	place.spot("pond deep", sunken_pos, 2.0)
	place.spot("mill bridge mid", br_a.lerp(br_b, 0.5), 2.2)
	place.spot("mill yard", br_b, 2.6)
	place.spot("mill gate", Vector3(gate_2d.x - mill_dir.x * 1.4, mill_y, gate_2d.y - mill_dir.y * 1.4), 2.0)
	place.spot("mill lift foot", lift_foot, 2.0)
	place.spot("mill loft", mill_seed_pos, 2.2)
	place.spot("mill drop", drop_b, 2.2)

	place.road("weir entry", "weir bank", "walk")
	place.road("weir bank", "jetty end", "walk")
	place.road("jetty end", "pond surface", "swim")
	place.road("pond surface", "pond deep", "swim")
	place.road("weir bank", "pond surface", "swim")
	place.road("weir bank", "mill bridge mid", "walk")
	place.road("mill bridge mid", "mill yard", "walk")
	place.road("mill yard", "mill gate", "walk")
	place.road("mill gate", "mill lift foot", "door", func() -> bool: return mill_gate.can_pass())
	place.road("mill lift foot", "mill loft", "ride", func() -> bool: return mill_gate.can_pass())
	place.road("mill loft", "mill drop", "walk")
	place.road("mill drop", "mill yard", "walk")

	return {
		"croak": croak,
		"dew_pos": dew_pos,
		"pond_seed": pond_seed,
		"mill_gate": mill_gate,
		"mill_lift": mill_lift,
		"mill_seed": mill_seed,
		"wheel": wheel,
		"foes": [wolf],
		"loose": loose_bodies,
		"pond_c": pond_c,
		"water_y": water_y,
	}


# ---- Country 3: Brookside Hare Track (Footrace vs Bracken the Hare) ----------------------------------------------------------
static func build_track(game: Node3D, w: Dictionary, r: RandomNumberGenerator) -> Dictionary:
	var place: Place = w.place
	var mood: Dictionary = w.mood
	var ctr: Vector2 = w.track_c
	var entry: Vector2 = w.track_entry
	var h: float = w.h_track
	var base_a := atan2(entry.x - ctr.x, entry.y - ctr.y)
	var rad := 10.0

	place.prop(mood.rock_b, Vector3(ctr.x, h - 0.1, ctr.y), r.randf() * TAU, 2.2, "box")
	place.prop(mood.tree_b, Vector3(ctr.x + 1.8, h - 0.1, ctr.y - 1.2), r.randf() * TAU, 6.8, "trunk")
	for i in 6:
		var a := TAU * float(i) / 6.0
		place.prop(mood.flower_a, Vector3(ctr.x + sin(a) * 4.0, h, ctr.y + cos(a) * 4.0), a, 0.65, "none")

	var loop_pts := []
	var ring_nodes := []
	var rival_pts := []
	for i in 10:
		var a := base_a + TAU * float(i) / 10.0
		var p2 := ctr + Vector2(sin(a), cos(a)) * rad
		var p3 := Vector3(p2.x, h, p2.y)
		loop_pts.append(p3)
		place.spot("track %d" % i, p3, 2.5)
		if i > 0:
			place.road("track %d" % (i - 1), "track %d" % i, "walk")
		if i % 2 == 0 and i > 0:
			var tan_a := a + PI * 0.5
			var ring := Props.GlowRing.new()
			ring.setup(p3 + Vector3(0, 1.4, 0), tan_a, 2.35, Color("ffd448"), false)
			game.add_child(ring)
			ring_nodes.append(ring)
			rival_pts.append(p3)
	place.road("track 9", "track 0", "walk")
	place.road("track entry", "track 0", "walk")

	var start_pos: Vector3 = loop_pts[0]
	var finish_ring := Props.GlowRing.new()
	finish_ring.setup(start_pos + Vector3(0, 1.4, 0), base_a + PI * 0.5, 2.5, Color("66ff88"), false)
	game.add_child(finish_ring)
	ring_nodes.append(finish_ring)
	rival_pts.append(start_pos)

	var arch_yaw := base_a + PI * 0.5
	var arch_side := Vector3(sin(base_a), 0, cos(base_a))
	for s: float in [-1.0, 1.0]:
		place.beam(start_pos + arch_side * s * 2.4, start_pos + arch_side * s * 2.4 + Vector3(0, 3.6, 0), 0.26, 0.26, "old wood planks", true)
		place.prop("halloween_bits/post_lantern", start_pos + arch_side * s * 3.1, arch_yaw, 2.4, "trunk")
	place.beam(start_pos - arch_side * 2.5 + Vector3(0, 3.5, 0), start_pos + arch_side * 2.5 + Vector3(0, 3.5, 0), 0.3, 0.3, "old wood planks", false)

	var bracken_start := start_pos + arch_side * 1.15
	var bracken := Rival.new("platformer", {
		"model": "ultimate_monsters/bunny",
		"title": "Bracken",
		"tall": 1.1,
		"side": "me",
		"run": lerpf(4.2, 5.4, Yard.hard),
		"sprint": 0.0,
		"jobs": {"stay": {"at": bracken_start}},
	})
	bracken.position = bracken_start
	game.add_child(bracken)

	var hare_seed := Props.LightSeed.new()
	hare_seed.setup(start_pos + Vector3(0, 0.2, 0), "Hare Race Light-Seed", false)
	game.add_child(hare_seed)

	# Loose harvest keg by the Brookside arch edge
	var track_keg_pos := start_pos - arch_side * 1.6 + Vector3(cos(base_a), 0, -sin(base_a)) * 1.5
	var track_keg := Props.LooseBody.new()
	track_keg.setup("track keg", w.land.on(track_keg_pos.x, track_keg_pos.z, 0.05), 8.0, "cyl", 0.86, "fantasy_props_megakit/barrel")
	game.add_child(track_keg)

	return {
		"start_pos": start_pos,
		"bracken_start": bracken_start,
		"bracken": bracken,
		"rings": ring_nodes,
		"rival_pts": rival_pts,
		"seed": hare_seed,
	}


# ---- Country 4: Lichen Ruins & Bramble Hollow --------------------------------------------------------------------------------
static func build_ruins(game: Node3D, w: Dictionary, r: RandomNumberGenerator) -> Dictionary:
	var place: Place = w.place
	var mood: Dictionary = w.mood
	var ctr: Vector2 = w.ruins_c
	var entry: Vector2 = w.ruins_entry
	var h: float = w.h_ruins
	var to_c := (ctr - entry).normalized()
	var side := Vector2(-to_c.y, to_c.x)
	var yaw := atan2(-to_c.x, -to_c.y)

	# Planar-UV circular mossy ruin court + nestled boulders around rim
	var c3 := Vector3(ctr.x, h, ctr.y)
	place.turned(c3 - Vector3(0, 0.16, 0), [[9.4, 0.0], [9.0, 0.2]], "mossy cobblestones", 16, false, true)
	place.prop("altar/stone_altar_3d4f2edb", c3 + Vector3(to_c.x * 2.0, 0.0, to_c.y * 2.0), yaw, 1.25, "box")

	for i in 6:
		var a := yaw + TAU * float(i) / 6.0 + 0.25
		var pp := c3 + Vector3(sin(a), 0, cos(a)) * 8.4
		var ph := r.randf_range(2.6, 4.6)
		place.turned(pp, [[0.58, 0.0], [0.46, 0.3], [0.42, ph], [0.48, ph + 0.18]], "mossy stone wall", 8, true, true)
		place.prop(mood.rock_a if i % 2 == 0 else mood.bush, pp + Vector3(sin(a), 0, cos(a)) * 1.1 + Vector3(0, -0.1, 0), a, 1.4 if i % 2 == 0 else 1.25, "none")
		if i % 2 == 0:
			place.torch(pp + Vector3(0, 1.8, 0), Vector3(-sin(a), 0, -cos(a)), Color("ffae52"), i == 0)

	var step1_pos := c3 + Vector3(side.x * 5.0 - to_c.x * 1.5, 0.0, side.y * 5.0 - to_c.y * 1.5)
	var step2_pos := c3 + Vector3(side.x * 5.0 + to_c.x * 2.8, 0.0, side.y * 5.0 + to_c.y * 2.8)
	place.box(step1_pos, Vector3(3.4, 1.0, 3.4), "mossy stone wall", yaw)
	place.box(step2_pos, Vector3(3.4, 1.9, 3.4), "mossy stone wall", yaw)

	var nook_pos := c3 + Vector3(-side.x * 6.0 + to_c.x * 3.4, 0.0, -side.y * 6.0 + to_c.y * 3.4)
	place.box(nook_pos + Vector3(-side.x * 1.6, 0, -side.y * 1.6), Vector3(0.7, 2.5, 3.5), "mossy stone wall", yaw)
	place.box(nook_pos + Vector3(to_c.x * 1.6, 0, to_c.y * 1.6), Vector3(3.4, 2.5, 0.7), "mossy stone wall", yaw)
	var hidden_chest := Items.chest(game, nook_pos, {
		"turn": yaw + PI * 0.5,
		"holds": [["gem", 3], "red potion"],
		"name": "Hidden Moss Chest",
	})
	var secret_boulder := Props.LooseBody.new()
	secret_boulder.setup("secret boulder", nook_pos + Vector3(side.x * 1.75, 0.06, side.y * 1.75), 18.0, "box", 1.12)
	game.add_child(secret_boulder)

	var entry_keg := Props.LooseBody.new()
	entry_keg.setup("ruin barrel", c3 - Vector3(to_c.x * 6.2 - side.x * 1.2, -0.06, to_c.y * 6.2 - side.y * 1.2), 11.0, "cyl", 0.9, "fantasy_props_megakit/barrel")
	game.add_child(entry_keg)

	var brk1 := Props.BreakProp.new()
	brk1.setup(c3 - Vector3(side.x * 5.6 + to_c.x * 3.2, 0, side.y * 5.6 + to_c.y * 3.2), "barrel", ["heart", ["coin", 3]])
	game.add_child(brk1)
	var brk2 := Props.BreakProp.new()
	brk2.setup(c3 + Vector3(to_c.x * 6.0, 0, to_c.y * 6.0), "pot", [["coin", 3]])
	game.add_child(brk2)

	# Telegraphed Bramble Thorn-Spikes guarding the Lichen Ruins approach (jump or time cleanly!)
	var spike_pos := c3 - Vector3(to_c.x * 7.8, 0.0, to_c.y * 7.8)
	Items.spikes(game, spike_pos, {"size": Vector2(2.4, 2.0), "on": 1.3, "off": 2.2, "warn": 0.7, "hurts": lerpf(0.22, 0.36, Yard.hard)})

	var switch_pos := c3 - Vector3(to_c.x * 2.2, 0.0, to_c.y * 2.2)
	var sundial := Items.step(game, switch_pos, {"name": "Sun-Dial Switch", "back": 2.0})
	var wisp_spots := [
		c3 + Vector3(-side.x * 4.0 - to_c.x * 1.5, 0.1, -side.y * 4.0 - to_c.y * 1.5),
		c3 + Vector3(-side.x * 3.6 + to_c.x * 5.0, 0.1, -side.y * 3.6 + to_c.y * 5.0),
		c3 + Vector3(to_c.x * 5.2 + side.x * 1.4, 0.1, to_c.y * 5.2 + side.y * 1.4),
		step1_pos + Vector3(0, 1.05, 0),
		step2_pos + Vector3(0, 1.95, 0),
	]
	if Yard.hard >= 0.45:
		wisp_spots.append(c3 - Vector3(to_c.x * 4.8 - side.x * 3.2, -0.1, to_c.y * 4.8 - side.y * 3.2))
	var wisps := []
	for wp in wisp_spots:
		var orb := Props.WispOrb.new()
		orb.setup(wp)
		game.add_child(orb)
		wisps.append(orb)

	var ruin_seed := Props.LightSeed.new()
	ruin_seed.setup(c3 + Vector3(0, 0.2, 0), "Lichen Ruins Light-Seed", false)
	game.add_child(ruin_seed)

	var foes := []
	var gob := Foe.new("goblin", {
		"look": ["ultimate_animated_characters/goblin_male"],
		"tall": 1.25, "hearts": 3.0 + floorf(Yard.hard * 2.0),
		"names": "Bramble Goblin", "roam": 4.8, "drops": ["heart", "coin"],
	})
	gob.position = c3 + Vector3(to_c.x * 4.0 - side.x * 2.0, 0.1, to_c.y * 4.0 - side.y * 2.0)
	game.add_child(gob)
	foes.append(gob)

	var mush := Foe.new("slime", {
		"look": ["ultimate_monsters/mushnub_evolved"],
		"tall": 1.0, "hearts": 2.0 + floorf(Yard.hard * 2.0),
		"names": "Elder Mushnub", "roam": 4.2, "stomp": 2.0, "drops": ["coin"],
	})
	mush.position = c3 - Vector3(side.x * 3.0 + to_c.x * 0.5, -0.1, side.y * 3.0 + to_c.y * 0.5)
	game.add_child(mush)
	foes.append(mush)

	if Yard.hard >= 0.45:
		var bee := Foe.new("wasp", {
			"look": ["ultimate_monsters/armabee"],
			"tall": 0.7, "hearts": 2.0, "names": "Thorn Armabee", "roam": 5.0, "drops": ["heart"],
		})
		bee.position = c3 + Vector3(side.x * 2.4 + to_c.x * 4.2, 1.5, side.y * 2.4 + to_c.y * 4.2)
		game.add_child(bee)
		foes.append(bee)

	place.spot("ruins center", switch_pos, 2.5)
	place.spot("ruins north", c3 + Vector3(to_c.x * 5.0, 0, to_c.y * 5.0), 2.5)
	place.spot("ruins west", c3 - Vector3(side.x * 4.0, 0, side.y * 4.0), 2.5)
	place.spot("ruins step 1", step1_pos + Vector3(0, 1.0, 0), 1.8)
	place.spot("ruins step 2", step2_pos + Vector3(0, 1.9, 0), 1.8)
	place.spot("ruins nook", nook_pos, 1.8)
	place.road("ruins entry", "ruins center", "walk")
	place.road("ruins center", "ruins north", "walk")
	place.road("ruins center", "ruins west", "walk")
	place.road("ruins west", "ruins north", "walk")
	place.road("ruins center", "ruins step 1", "jump")
	place.road("ruins step 1", "ruins step 2", "jump")
	place.road("ruins step 2", "ruins north", "drop")
	place.road("ruins west", "ruins nook", "walk")

	# Roaming meadow-edge Briar Wolf patrolling outside Heart Meadow (wakes if you wander close!)
	var m_wolf_2d: Vector2 = w.ruins_entry.lerp(Vector2.ZERO, 0.56)
	var m_wolf := Foe.new("wolf", {
		"look": ["ultimate_animated_animals/wolf"],
		"tall": 1.05, "hearts": 2.0 + floorf(Yard.hard * 2.0),
		"names": "Meadow Stalker", "roam": 6.5, "sight": 17.5, "drops": ["heart", "coin"],
	})
	m_wolf.position = w.land.on(m_wolf_2d.x, m_wolf_2d.y, 0.1)
	game.add_child(m_wolf)
	foes.append(m_wolf)

	return {
		"sundial": sundial,
		"wisps": wisps,
		"seed": ruin_seed,
		"hidden_chest": hidden_chest,
		"foes": foes,
		"loose": [secret_boulder, entry_keg],
	}


# ---- Country 5: Moss-Crown Summit & Brambleback Boss Arena -------------------------------------------------------------------
static func build_summit(game: Node3D, w: Dictionary) -> Dictionary:
	var place: Place = w.place
	var mood: Dictionary = w.mood
	var ctr: Vector2 = w.summit_c
	var h: float = w.h_summit
	var c3 := Vector3(ctr.x, h, ctr.y)
	var sum_yaw: float = w.angles.summit
	var sum_dir := Vector3(sin(sum_yaw), 0.0, cos(sum_yaw))

	# Layered Ancient Moss-Crown Sanctuary Arena Floor (contrasting stone curb + central carved rune dais!)
	place.turned(c3 - Vector3(0, 0.2, 0), [[12.8, 0.0], [12.6, 0.22]], "mossy stone wall", 24, true, true)
	place.turned(c3 - Vector3(0, 0.18, 0), [[11.6, 0.0], [11.4, 0.22]], "mossy cobblestones", 24, false, true)
	place.turned(c3 - Vector3(0, 0.12, 0), [[4.6, 0.0], [4.4, 0.18]], "mossy stone wall", 18, false, true)
	if not Lib.dark:
		var sig := Make.new()
		sig.color = Color("ffd85c")
		sig.ring("glow", c3 + Vector3(0, 0.075, 0), 4.15, 0.07, 28)
		sig.color = Color("86ff78")
		sig.ring("glow", c3 + Vector3(0, 0.075, 0), 2.1, 0.05, 20)
		game.add_child(sig.node())

	var gate_pos: Vector3 = w.bridge_b + sum_dir * 0.6
	for i in 10:
		var a := sum_yaw + PI + TAU * float(i) / 10.0
		if i == 0:
			continue
		var p1 := c3 + Vector3(sin(a), 0, cos(a)) * 12.0
		place.turned(p1, [[0.8, 0.0], [0.68, 0.5], [0.58, 3.8], [0.66, 4.1]], "mossy stone wall", 8, true, true)
		if i % 2 == 1:
			place.torch(p1 + Vector3(0, 2.2, 0), Vector3(-sin(a), 0, -cos(a)), Color("ffbb5c"), i in [1, 5, 9])
			place.prop(mood.rock_a, p1 + Vector3(sin(a), 0, cos(a)) * 1.1, a, 1.4, "none")
		if i < 9:
			var b := sum_yaw + PI + TAU * float(i + 1) / 10.0
			var p2 := c3 + Vector3(sin(b), 0, cos(b)) * 12.0
			place.railing([p1, p2], "mossy stone wall", "wall", 1.1)

	var flag_pos := gate_pos + sum_dir * 1.4 + Vector3(-sum_dir.z, 0, sum_dir.x) * 2.2
	var summit_flag := Items.flag(game, flag_pos, {"color": "green", "says": "Moss-Crown Summit reached!"})
	var summit_heart := Items.heart(game, gate_pos + sum_dir * 1.4 - Vector3(-sum_dir.z, 0, sum_dir.x) * 2.2, {"heals": 0.6})

	var boss_hearts := lerpf(9.0, 17.0, Yard.hard)
	var boss := Boss.new("ogre", {
		"look": ["golem/golem_t_pose_55583851"],
		"title": "Brambleback, the Moss-Crowned",
		"tall": 3.4,
		"wide": 0.95,
		"hearts": boss_hearts,
		"arena": 11.8,
		"gates": [[gate_pos, sum_yaw, 4.4]],
		"walk": 1.8,
		"run": lerpf(3.1, 4.3, Yard.hard),
		"gap": lerpf(1.35, 0.85, Yard.hard),
		"phases": [{
			"below": 0.5,
			"run": lerpf(3.7, 5.0, Yard.hard),
			"gap": lerpf(0.95, 0.6, Yard.hard),
			"tint": Color(1.0, 0.45, 0.2),
			"calls_in": ["slime", 2],
			"more": [
				{"name": "charge", "do": "charge", "wind": 1.0, "dash": 10.5, "long": 20.0, "near": 3.5, "far": 18.0, "reach": 1.3, "hurts": lerpf(0.18, 0.34, Yard.hard), "push": 9.0, "open": 2.8, "rest": 0.9, "mark": true, "red": true, "odds": 1.5},
				{"name": "rain", "do": "rain", "clip": "cheer", "wind": 1.0, "far": 18.0, "count": 5, "rest": 1.0, "wait": 9.0, "hurts": lerpf(0.12, 0.24, Yard.hard)},
			],
		}],
	})
	boss.position = c3 + sum_dir * 2.4
	boss.rotation.y = sum_yaw + PI
	game.add_child(boss)

	var heart_seed := Props.HeartSeed.new()
	heart_seed.setup(c3 + Vector3(0, 0.25, 0))
	game.add_child(heart_seed)

	place.spot("summit gate", gate_pos + sum_dir * 1.2, 2.4)
	place.spot("summit center", c3, 3.2)
	place.road(w.bridge_top_spot, "summit gate", "walk")
	place.road("summit gate", "summit center", "walk")

	return {
		"flag": summit_flag,
		"heart": summit_heart,
		"boss": boss,
		"heart_seed": heart_seed,
	}
