extends Node3D
## Procedural builder for each of the 18 miniature worlds, tailored cleanly to its assigned deed with sculpted terrain, water, landmarks, foes, and loose physics props.

const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")
const Look := preload("res://kit/look.gd")
const Make := preload("res://kit/items_make.gd")
const Hub := preload("res://play/nine_doors/hub.gd")

var idx := 0
var biome := {}
var deed := {}
var origin := Vector3.ZERO
var start_pos := Vector3.ZERO
var start_yaw := 0.0
var return_pos := Vector3.ZERO
var anchors := {}  # deed-specific points, nodes, paths, water handles
var foes := []
var _seen := DisplayServer.get_name() != "headless"


func build(world_idx: int, world_origin: Vector3, r: RandomNumberGenerator, b_def: Dictionary, d_def: Dictionary, style_lib: String, hero_leap: float, hero_reach: float, hard: float) -> void:
	idx = world_idx
	biome = b_def
	deed = d_def
	origin = world_origin
	position = world_origin
	name = "World_%d_%s" % [idx, biome.id]

	var place := Place.new()
	add_child(place)
	place.start(r, {"style": style_lib})

	var wide := 64.0
	var deep := 64.0
	var shape_kind: String = biome.shape
	var high := r.randf_range(3.0, 4.4)
	if deed.id in ["summit", "race", "slide"]:
		shape_kind = "hills"
		high = 3.2
	elif deed.id in ["raise_water", "posts", "tiptoe", "eight_red", "lost_one"]:
		shape_kind = "meadow"
		high = 2.6
	elif deed.id in ["cannon", "waterfall"]:
		shape_kind = "hills"
		high = 3.4

	var land = Place.Land.new(place, {"wide": wide, "deep": deep, "step": 2.0, "kind": shape_kind, "high": high, "scale": 48.0})
	var tag := "w%d_" % idx

	# Sculpt bespoke terrain & structures for each of the 12 deeds!
	match deed.id:
		"summit":
			_sculpt_summit(place, land, r, tag, hero_leap, hero_reach)
		"sleeper":
			_sculpt_sleeper(place, land, r, tag)
		"race":
			_sculpt_race(place, land, r, tag)
		"eight_red":
			_sculpt_eight_red(place, land, r, tag)
		"slide":
			_sculpt_slide(place, land, r, tag)
		"lost_one":
			_sculpt_lost_one(place, land, r, tag)
		"waterfall":
			_sculpt_waterfall(place, land, r, tag)
		"cannon":
			_sculpt_cannon(place, land, r, tag)
		"raise_water":
			_sculpt_raise_water(place, land, r, tag)
		"clock":
			_sculpt_clock(place, land, r, tag, hero_leap)
		"posts":
			_sculpt_posts(place, land, r, tag, hard)
		"tiptoe":
			_sculpt_tiptoe(place, land, r, tag)

	# Raise terrain mesh, ground shader, water & roads
	var snow_top := 12.0 if biome.land == "snow" else 1000.0
	land.raise(biome.land, snow_top)

	# Arrival Stone Dais, Welcome Arch & Return Portal behind spawn so player can return to Hub anytime
	var sp_local: Vector3 = anchors.start_local
	start_pos = origin + sp_local + Vector3(0, 0.15, 0)
	start_yaw = anchors.get("start_yaw", 0.0)
	var back_dir := Vector3(sin(start_yaw), 0, cos(start_yaw))
	var ret_local := sp_local + back_dir * 4.2
	ret_local.y = land.y(ret_local.x, ret_local.z)
	return_pos = origin + ret_local
	_build_return_arch(place, ret_local, start_yaw + PI, tag)
	_build_world_landmarks(place, land, r, sp_local)

	# Scatter lush instanced biome trees, props & swaying grass (batched into MultiMesh by Place -> fast build & draw!)
	var tree_n := 130 if biome.land != "moon" else 70
	land.scatter(biome.trees, tree_n, {"kinds": 1, "tall": Vector2(4.6, 8.8), "solid": "trunk", "apart": 3.0, "woods": 0.28})
	land.scatter(biome.props, 105, {"kinds": 1, "tall": Vector2(0.85, 2.05), "solid": "none", "apart": 2.3, "woods": 0.18})
	if biome.land in ["green", "autumn", "swamp"]:
		land.grass(3200, {"tall": 0.50, "far": 44.0})

	# Place ambient lamps in dark/dusk/night/polar/ember/storm worlds (4 wide-reach lamps keep draw cost low!)
	if biome.light in ["night", "dusk", "polar", "ember", "alien", "storm"]:
		for k in 4:
			var a := TAU * k / 4.0 + r.randf_range(-0.18, 0.18)
			var lp: Vector3 = land.on(sin(a) * 15.5, cos(a) * 15.5)
			Look.lamp("lantern", self, lp + Vector3(0, 0.1, 0), {"power": 2.6, "reach": 20.0})

	# Loose RigidBody3D barrels & crates near paths so world has tactile weight!
	_spawn_world_loose_props(land, r, sp_local)

	# Ambient foes scaled cleanly by Yard.hard (avoid interrupting delicate race/slide/tiptoe lines!)
	if deed.id not in ["race", "slide", "tiptoe"]:
		_spawn_world_foes(land, r, hard, sp_local)

	# Bonus trail of gold coins for sightline guidance & treats
	_spawn_guide_coins(land, r)

	# Register all spots & roads translated by world origin! (place.done(true) would register them at local x=0!)
	place.done(false)
	for k in place.spots:
		Yard.spot(k, origin + place.spots[k].at, place.spots[k].radius)
	for e in place.roads:
		Yard.road(e.a, e.b, e.how, e.open, e.both)


func _build_return_arch(place: Place, at: Vector3, yaw: float, tag: String) -> void:
	var arch_s: String = biome.arch
	place.box(at + Vector3(0, -0.3, 0), Vector3(3.4, 0.35, 2.2), arch_s, yaw)
	var root := Node3D.new()
	root.position = at + Vector3(0, 0.05, 0)
	root.rotation.y = yaw
	add_child(root)
	if _seen:
		var m := Make.new()
		m.color = Color("6e6878")
		for sx in [-1.0, 1.0]:
			m.box("stone", Vector3(sx * 1.05, 1.25, 0), Vector3(0.32, 2.5, 0.42), 0.05)
		m.box("stone", Vector3(0, 2.62, 0), Vector3(2.5, 0.34, 0.48), 0.05)
		root.add_child(m.node())
		var mi := MeshInstance3D.new()
		var q := QuadMesh.new()
		q.size = Vector2(1.7, 2.3)
		mi.mesh = q
		mi.position = Vector3(0, 1.25, 0)
		var sm := ShaderMaterial.new()
		sm.shader = Shader.new()
		sm.shader.code = Hub._swirl_shader()
		sm.set_shader_parameter("sky", Color("fff0a8"))
		sm.set_shader_parameter("land", Color("4870b8"))
		sm.set_shader_parameter("accent", Color("72d8ff"))
		sm.set_shader_parameter("open_k", 1.0)
		mi.material_override = sm
		root.add_child(mi)
		var lbl := Label3D.new()
		lbl.text = "Return to Hall"
		lbl.position = Vector3(0, 3.1, 0)
		lbl.font_size = 38
		lbl.outline_size = 12
		lbl.pixel_size = 0.005
		lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lbl.modulate = Color("d8f4ff")
		root.add_child(lbl)
	anchors["return_node"] = root
	place.spot(tag + "return", at + Vector3(0, 0.1, 0), 1.4)
	place.road(tag + "start", tag + "return", "walk")


# ---- 1. SUMMIT: Towering peak with spiral ramp, jump ledges, ladder/wall-kick & crown ----
func _sculpt_summit(place: Place, land, r: RandomNumberGenerator, tag: String, leap: float, reach: float) -> void:
	var base_y: float = land.level(0.0, 24.0, 7.0, 0.5, 6.0)
	var mid_y: float = land.level(-14.0, 4.0, 7.0, 5.2, 6.0)
	var hi_y: float = land.level(10.0, -8.0, 6.5, 9.8, 6.0)
	var peak_y: float = land.level(0.0, -22.0, 6.5, 14.5, 6.0)

	# Lake accent to the east for water & reflection
	land.lake(20.0, 14.0, 8.0, 2.2, biome.water)

	# Sculpted switchback road up first two tiers with trail lantern cairns
	land.path([Vector2(0, 24), Vector2(-10, 16), Vector2(-14, 4)], tag + "start", tag + "tier1", 3.6, 0.35)
	land.path([Vector2(-14, 4), Vector2(-4, -4), Vector2(10, -8)], tag + "tier1", tag + "tier2", 3.4, 0.36)
	for cairn_p in [Vector2(-10.0, 16.0), Vector2(-14.0, 4.0), Vector2(-4.0, -4.0), Vector2(10.0, -8.0)]:
		var cy: float = land.y(cairn_p.x, cairn_p.y)
		place.turned(Vector3(cairn_p.x + 2.4, cy - 0.1, cairn_p.y), [[0.55, 0.0], [0.35, 1.6]], biome.arch, 6)
		place.box(Vector3(cairn_p.x + 2.4, cy + 1.55, cairn_p.y), Vector3(0.45, 0.45, 0.45), place.glow(Color("ffe480"), 2.2))

	# Stepping pillars + ladder / wall-kick terrace up to the final Peak Shrine!
	var step_a := Vector3(10.0, hi_y, -13.0)
	var step_b := Vector3(5.0, hi_y + minf(2.1, reach * 0.72), -16.5)
	var step_c := Vector3(0.0, peak_y, -18.0)
	var arch_s: String = biome.arch
	place.box(Vector3(step_b.x, hi_y - 2.0, step_b.z), Vector3(4.2, step_b.y - hi_y + 2.0, 4.2), arch_s)
	# Bridge / ladder up final rise
	var bridge_mid := Vector3(2.5, (step_b.y + peak_y) * 0.5, -17.3)
	place.box(Vector3(bridge_mid.x, hi_y - 2.0, bridge_mid.z), Vector3(3.4, bridge_mid.y - hi_y + 2.0, 3.4), arch_s)
	# Crown Shrine Ring at Summit
	place.turned(Vector3(0, peak_y, -22.0), [[4.6, 0.0], [4.4, 0.45]], arch_s, 10)
	for k in 4:
		var a := PI * 0.25 + k * PI * 0.5
		place.pillar(Vector3(sin(a) * 4.0, peak_y + 0.4, -22.0 + cos(a) * 4.0), 3.6, 0.65, arch_s, 8)
	# Also add a climbable shortcut ladder on the north flank of the peak!
	Items.ladder(self, Vector3(-5.0, hi_y, -18.5), {"high": peak_y - hi_y + 0.4, "turn": PI * 0.35})

	place.spot(tag + "step_a", step_a + Vector3(0, 0.1, 0), 1.5)
	place.spot(tag + "step_b", step_b + Vector3(0, 0.1, 0), 1.5)
	place.spot(tag + "step_m", bridge_mid + Vector3(0, 0.1, 0), 1.5)
	place.spot(tag + "summit", Vector3(0, peak_y + 0.5, -22.0), 1.8)
	place.road(tag + "tier2", tag + "step_a", "walk")
	place.road(tag + "step_a", tag + "step_b", "jump")
	place.road(tag + "step_b", tag + "step_m", "jump")
	place.road(tag + "step_m", tag + "summit", "jump")

	anchors["start_local"] = Vector3(0, base_y, 24.0)
	anchors["start_yaw"] = 0.0
	anchors["star_pos"] = origin + Vector3(0, peak_y + 0.65, -22.0)
	anchors["coin_line"] = [Vector3(-6, base_y + 2.0, 18), Vector3(-13, mid_y + 0.5, 4), Vector3(-3, (mid_y + hi_y) * 0.5, -4), Vector3(9, hi_y + 0.5, -8), step_b + Vector3(0, 0.6, 0)]


# ---- 2. SLEEPER: Climb to high battle ring with 4 rune pylons & sleeping giant ----
func _sculpt_sleeper(place: Place, land, _r: RandomNumberGenerator, tag: String) -> void:
	var base_y: float = land.level(0.0, 24.0, 7.0, 0.5, 6.0)
	var ring_y: float = land.level(0.0, -10.0, 12.5, 6.5, 7.0)
	land.lake(-20.0, 10.0, 7.5, 2.0, biome.water)
	land.path([Vector2(0, 24), Vector2(10, 12), Vector2(6, 2), Vector2(0, -1)], tag + "start", tag + "ring_entry", 4.0, 0.35)

	# Elevated Stone Battle Ring
	var arch_s: String = biome.arch
	place.turned(Vector3(0, ring_y - 0.5, -10.0), [[10.5, 0.0], [10.5, 0.65]], arch_s, 16)
	var pylons := []
	for k in 4:
		var a := PI * 0.25 + k * PI * 0.5
		var p_local := Vector3(sin(a) * 8.2, ring_y + 0.15, -10.0 + cos(a) * 8.2)
		pylons.append(origin + p_local)
		place.spot(tag + "pylon_%d" % k, p_local, 1.8)
	place.spot(tag + "ring_center", Vector3(0, ring_y + 0.2, -10.0), 2.5)
	place.road(tag + "ring_entry", tag + "ring_center", "walk")
	for k in 4:
		place.road(tag + "ring_center", tag + "pylon_%d" % k, "walk")

	anchors["start_local"] = Vector3(0, base_y, 24.0)
	anchors["start_yaw"] = 0.0
	anchors["ring_center"] = origin + Vector3(0, ring_y + 0.2, -10.0)
	anchors["ring_radius"] = 9.5
	anchors["pylons"] = pylons
	anchors["coin_line"] = [Vector3(5, base_y + 1.5, 18), Vector3(10, base_y + 3.2, 12), Vector3(5, ring_y - 0.4, 2)]


# ---- 3. RACE: High mountain crest sweeping 75m downhill to Finish Arch ----
func _sculpt_race(place: Place, land, r: RandomNumberGenerator, tag: String) -> void:
	var top_y: float = land.level(-20.0, -22.0, 8.0, 13.5, 6.0)
	var mid1_y: float = land.level(8.0, -14.0, 6.0, 9.2, 6.0)
	var mid2_y: float = land.level(16.0, 6.0, 6.0, 4.8, 6.0)
	var bot_y: float = land.level(-14.0, 22.0, 8.5, 0.5, 6.0)
	var sway := r.randf_range(-4.0, 4.0)
	var pts := [
		Vector2(-20.0, -22.0),
		Vector2(-6.0, -19.0 + sway * 0.4),
		Vector2(8.0, -14.0),
		Vector2(18.0, -4.0),
		Vector2(16.0, 6.0),
		Vector2(4.0, 15.0 + sway * 0.3),
		Vector2(-14.0, 22.0),
	]
	land.path(pts, tag + "start", tag + "finish", 5.2, 0.35)
	# Add a cheeky elevated shortcut wooden bridge across the inner curve!
	var sc_a := Vector3(4.0, mid1_y - 0.8, -11.0)
	var sc_b := Vector3(2.0, bot_y + 2.8, 12.0)
	place.beam(sc_a, sc_b, 2.4, 0.35, "planks *#a67848", true)

	# Finish Arch & bright crimson-and-gold downhill course flags along every turn!
	var fin := Vector3(-14.0, bot_y, 22.0)
	var arch_s: String = biome.arch
	place.pillar(fin + Vector3(-2.6, 0, -1.0), 4.8, 0.7, arch_s, 8)
	place.pillar(fin + Vector3(2.6, 0, 1.0), 4.8, 0.7, arch_s, 8)
	place.box(fin + Vector3(0, 4.6, 0), Vector3(6.2, 0.7, 0.9), "fabric *#e84438", -0.35)
	for wi in range(1, pts.size() - 1):
		var wp2: Vector2 = pts[wi]
		var nxt2: Vector2 = pts[wi + 1]
		var dir2 := (nxt2 - wp2).normalized()
		var side2 := Vector2(-dir2.y, dir2.x)
		var f_surf := "fabric *#e84038" if wi % 2 == 1 else "fabric *#f0b838"
		for sg: float in [-1.0, 1.0]:
			var fp2: Vector2 = wp2 + side2 * sg * 3.4
			var fy: float = land.y(fp2.x, fp2.y)
			place.pillar(Vector3(fp2.x, fy - 0.2, fp2.y), 3.6, 0.22, "wood *#6a482c", 6)
			place.box(Vector3(fp2.x, fy + 2.8, fp2.y), Vector3(1.1, 0.65, 0.14), f_surf, atan2(-dir2.x, -dir2.y))

	# Build exact world-space waypoints for the racer & player guidance
	var race_pts := []
	for p2 in pts:
		race_pts.append(origin + Vector3(p2.x, land.y(p2.x, p2.y) + 0.15, p2.y))
	anchors["start_local"] = Vector3(-20.0, top_y, -22.0)
	anchors["start_yaw"] = -PI * 0.45
	anchors["race_pts"] = race_pts
	anchors["finish_pos"] = origin + fin + Vector3(0, 0.2, 0)
	anchors["coin_line"] = [Vector3(-6, land.y(-6, -19) + 0.5, -19), Vector3(8, mid1_y + 0.5, -14), Vector3(16, mid2_y + 0.5, 6), Vector3(4, land.y(4, 15) + 0.5, 15)]


# ---- 4. EIGHT RED: Multi-elevation playground with lake island, ruin ledges & pillars ----
func _sculpt_eight_red(place: Place, land, r: RandomNumberGenerator, tag: String) -> void:
	var base_y: float = land.level(0.0, 21.0, 7.0, 1.0, 6.5)
	var shrine_y: float = land.level(0.0, 0.0, 8.0, 1.8, 7.0)
	var nw_y: float = land.level(-16.0, -14.0, 6.5, 4.4, 7.5)
	var ne_y: float = land.level(16.0, -13.0, 6.5, 4.0, 7.5)
	var sw_y: float = land.level(-17.0, 9.0, 6.0, 3.2, 7.0)
	var lake_h: float = land.lake(16.0, 11.0, 9.0, 2.0, "water")
	# Small islet in the lake for Red #8!
	var isl_y: float = land.level(16.0, 11.0, 3.2, lake_h + 0.8, 2.5)

	land.path([Vector2(0, 21), Vector2(0, 0)], tag + "start", tag + "shrine", 4.0, 0.26)
	land.path([Vector2(0, 0), Vector2(-8, -7), Vector2(-16, -14)], tag + "shrine", tag + "red_nw", 3.6, 0.28)
	land.path([Vector2(0, 0), Vector2(8, -7), Vector2(16, -13)], tag + "shrine", tag + "red_ne", 3.6, 0.28)
	land.path([Vector2(0, 0), Vector2(-9, 5), Vector2(-17, 9)], tag + "shrine", tag + "red_sw", 3.6, 0.28)
	land.path([Vector2(0, 0), Vector2(8, 5), Vector2(11, 8)], tag + "shrine", tag + "lake_shore", 3.6, 0.26)

	# Timber footbridge out to the Lake Islet
	place.beam(Vector3(10.5, lake_h + 0.45, 7.8), Vector3(15.6, isl_y, 10.8), 2.4, 0.3, "planks *#a47848", true)
	place.spot(tag + "red_isl", Vector3(16.0, isl_y + 0.15, 11.0), 1.8)
	place.road(tag + "lake_shore", tag + "red_isl", "walk")

	# Two stepped ruin pillars for elevated Red Gems (jumpable easily!)
	var arch_s: String = biome.arch
	place.box(Vector3(-8.0, shrine_y - 1.0, -11.0), Vector3(3.8, 2.4, 3.8), arch_s)
	place.box(Vector3(8.0, shrine_y - 1.0, 10.0), Vector3(3.8, 2.1, 3.8), arch_s)
	place.spot(tag + "red_p1", Vector3(-8.0, shrine_y + 1.45, -11.0), 1.6)
	place.spot(tag + "red_p2", Vector3(8.0, shrine_y + 1.15, 10.0), 1.6)
	place.road(tag + "shrine", tag + "red_p1", "jump")
	place.road(tag + "shrine", tag + "red_p2", "jump")

	# North overlook ledge
	var n_y: float = land.level(0.0, -19.0, 6.0, 3.8, 7.0)
	land.path([Vector2(0, 0), Vector2(0, -10), Vector2(0, -19)], tag + "shrine", tag + "red_n", 3.4, 0.28)

	# Central Star Shrine pedestal
	place.turned(Vector3(0, shrine_y, 0), [[3.0, 0.0], [2.8, 0.4]], arch_s, 10)

	var reds := [
		origin + Vector3(-16.0, nw_y + 0.45, -14.0),
		origin + Vector3(16.0, ne_y + 0.45, -13.0),
		origin + Vector3(-17.0, sw_y + 0.45, 9.0),
		origin + Vector3(16.0, isl_y + 0.45, 11.0),
		origin + Vector3(-8.0, shrine_y + 1.85, -11.0),
		origin + Vector3(8.0, shrine_y + 1.55, 10.0),
		origin + Vector3(0.0, n_y + 0.45, -19.0),
		origin + Vector3(r.randf_range(-4.0, 4.0), base_y + 0.45, 12.0),
	]
	place.spot(tag + "red_near", reds[7] - origin, 1.5)
	place.road(tag + "start", tag + "red_near", "walk")
	place.road(tag + "red_near", tag + "shrine", "walk")

	anchors["start_local"] = Vector3(0, base_y, 21.0)
	anchors["start_yaw"] = 0.0
	anchors["reds"] = reds
	anchors["shrine_pos"] = origin + Vector3(0, shrine_y + 0.65, 0.0)
	anchors["coin_line"] = [Vector3(0, base_y + 0.5, 13), Vector3(-8, (shrine_y + nw_y) * 0.5, -7), Vector3(8, (shrine_y + ne_y) * 0.5, -7)]


# ---- 5. SLIDE: Sweeping elevated curving downhill chute with glowing rings ----
func _sculpt_slide(place: Place, land, r: RandomNumberGenerator, tag: String) -> void:
	# Valley floor + water below for dramatic dizzying height!
	land.level(0.0, 0.0, 26.0, -2.5, 10.0)
	land.lake(0.0, 0.0, 18.0, 2.2, biome.water)

	# Elevated Launch Terrace at North-West (+16.5m high)
	var start_l := Vector3(-16.0, 16.5, -20.0)
	var arch_s: String = biome.arch
	place.box(start_l + Vector3(0, -1.0, 0), Vector3(9.0, 1.0, 9.0), arch_s)
	place.pillar(start_l + Vector3(-3.8, -19.0, -3.8), 19.0, 1.2, arch_s, 8)
	place.pillar(start_l + Vector3(3.8, -19.0, -3.8), 19.0, 1.2, arch_s, 8)
	place.spot(tag + "start", start_l + Vector3(0, 0.1, 0), 1.8)

	# Smooth sweeping S-curve downhill chute! 18 segments, 4.6m wide, subtle guide curbs
	var curve_pts := []
	var segs := 18
	var sign_x := 1.0 if r.randf() < 0.5 else -1.0
	for k in segs + 1:
		var t := float(k) / float(segs)
		var x := lerpf(-16.0, 14.0, t) + sin(t * PI * 2.0) * 9.0 * sign_x
		var z := lerpf(-15.5, 21.0, t)
		var y := lerpf(16.2, 2.5, t * t * 0.25 + t * 0.75)
		curve_pts.append(Vector3(x, y, z))

	var chute_surf := "snow *#d8ecff" if biome.land == "snow" else "wood floor *#b88248" if biome.land in ["green", "autumn", "swamp"] else "metal *#c4a264"
	var prev_spot := tag + "start"
	var rings := []
	for k in segs:
		var a: Vector3 = curve_pts[k]
		var b: Vector3 = curve_pts[k + 1]
		var d := b - a
		var mid := (a + b) * 0.5
		var flat := Vector3(d.x, 0, d.z).normalized()
		var side := flat.cross(Vector3.UP).normalized()
		# Solid tilted deck plank
		place.beam(a + Vector3(0, -0.2, 0), b + Vector3(0, -0.2, 0), 4.8, 0.42, chute_surf, true)
		# Low raised curbs along both sides to read clearly as a slide trough
		for s in [-1.0, 1.0]:
			place.beam(a + side * s * 2.35 + Vector3(0, 0.28, 0), b + side * s * 2.35 + Vector3(0, 0.28, 0), 0.32, 0.55, arch_s, true)
		if k % 4 == 0:
			place.pillar(Vector3(a.x, -4.0, a.z), a.y + 3.8, 0.9, arch_s, 6)
			# Festive crimson & gold arch straddling the chute!
			var yaw_a := atan2(-flat.x, -flat.z)
			for s in [-1.0, 1.0]:
				place.pillar(a + side * s * 2.45, 3.8, 0.28, "wood *#7a4e2c", 6)
			place.box(a + Vector3(0, 3.6, 0), Vector3(5.3, 0.45, 0.35), "fabric *#e64236" if (k / 4) % 2 == 0 else "fabric *#f0ba38", yaw_a)
		if k % 3 == 2:
			rings.append(origin + mid + Vector3(0, 1.2, 0))
		if k % 2 == 1:
			var sname := tag + "slide_%d" % k
			place.spot(sname, b + Vector3(0, 0.15, 0), 2.0)
			place.road(prev_spot, sname, "walk", Callable(), false)
			prev_spot = sname

	# Grand Finish Deck at the foot of the slide
	var end_p: Vector3 = curve_pts[-1] + Vector3(0, -0.2, 4.2)
	place.box(end_p + Vector3(0, -1.0, 0), Vector3(10.0, 1.0, 10.0), arch_s)
	place.pillar(end_p + Vector3(-4.0, -7.0, 4.0), 7.0, 1.0, arch_s, 8)
	place.pillar(end_p + Vector3(4.0, -7.0, 4.0), 7.0, 1.0, arch_s, 8)
	place.spot(tag + "slide_end", end_p + Vector3(0, 0.15, 0), 2.2)
	place.road(prev_spot, tag + "slide_end", "walk", Callable(), false)

	anchors["start_local"] = start_l + Vector3(0, 0.05, -1.2)
	anchors["start_yaw"] = PI
	anchors["slide_start"] = origin + start_l + Vector3(0, 0.2, 0.0)
	anchors["slide_end"] = origin + end_p + Vector3(0, 0.25, 0)
	anchors["slide_min_y"] = origin.y - 0.5
	anchors["rings"] = rings
	anchors["coin_line"] = curve_pts.slice(1, segs, 2).map(func(v): return v + Vector3(0, 0.55, 0))


# ---- 6. LOST LITTLE ONE: Mother's nest below, chirping baby on scenic upper ridge ----
func _sculpt_lost_one(place: Place, land, _r: RandomNumberGenerator, tag: String) -> void:
	var base_y: float = land.level(0.0, 22.0, 7.0, 0.5, 7.5)
	var nest_y: float = land.level(-11.0, 10.0, 7.0, 1.2, 7.0)
	var mid_y: float = land.level(11.0, -2.0, 7.0, 3.2, 8.0)
	var ridge_y: float = land.level(-5.0, -18.0, 7.5, 5.4, 8.5)
	land.lake(18.0, 14.0, 7.0, 2.0, biome.water)

	# Smooth gentle walkable paths BOTH up AND straight back so hero & baby always climb effortlessly!
	land.path([Vector2(0, 22), Vector2(-6, 16), Vector2(-11, 10)], tag + "start", tag + "nest", 4.2, 0.25)
	land.path([Vector2(-11, 10), Vector2(0, 4), Vector2(11, -2), Vector2(5, -12), Vector2(-5, -18)], tag + "nest", tag + "baby_ridge", 4.0, 0.26)
	land.path([Vector2(-5, -18), Vector2(-13, -5), Vector2(-11, 10)], tag + "baby_ridge", tag + "nest", 4.0, 0.26)

	# Cozy Nest Ring & Arch for Mother
	var arch_s: String = biome.arch
	place.turned(Vector3(-11.0, nest_y, 10.0), [[3.0, 0.0], [2.9, 0.22]], "straw mat *#d8b468", 12)
	place.pillar(Vector3(-13.5, nest_y, 8.5), 3.2, 0.5, arch_s, 6)
	place.pillar(Vector3(-8.5, nest_y, 8.5), 3.2, 0.5, arch_s, 6)
	place.box(Vector3(-11.0, nest_y + 3.1, 8.5), Vector3(5.8, 0.35, 1.0), "wood *#8c5e34")

	anchors["start_local"] = Vector3(0, base_y, 22.0)
	anchors["start_yaw"] = 0.0
	anchors["mother_pos"] = origin + Vector3(-11.0, nest_y + 0.22, 10.0)
	anchors["baby_pos"] = origin + Vector3(-5.0, ridge_y + 0.2, -18.0)
	anchors["coin_line"] = [Vector3(-6, (base_y + nest_y) * 0.5 + 0.5, 16), Vector3(6, mid_y + 0.5, -2), Vector3(-13, (ridge_y + nest_y) * 0.5 + 0.5, -5)]


# ---- 7. BEHIND THE WATERFALL: Lake + roaring waterfall sheet + glowing secret grotto ----
func _sculpt_waterfall(place: Place, land, _r: RandomNumberGenerator, tag: String) -> void:
	var base_y: float = land.level(0.0, 21.0, 7.0, 1.6, 6.0)
	var shore_y: float = land.level(0.0, 9.0, 7.0, 0.7, 5.0)
	var pool_h: float = land.lake(0.0, -2.5, 11.0, 2.2, "water")
	# Dramatic cliff backdrop behind the grotto & wide clear cutout ALL the way into the pool (z = -25..-5) so dirt NEVER seals the mouth!
	land.level(0.0, -25.0, 12.0, pool_h + 10.0, 3.5)
	land.holes.append(Rect2(-8.0, -25.5, 16.0, 20.5))

	var arch_s: String = biome.arch
	# Grand wide glowing grotto behind the waterfall!
	var grotto_y := pool_h + 0.25
	place.box(Vector3(0, grotto_y - 0.6, -18.5), Vector3(14.0, 0.6, 14.0), "stone tiles *#6c7c84")
	place.box(Vector3(-7.0, grotto_y, -18.5), Vector3(1.6, 7.5, 14.0), "rock cliff *#545e62")
	place.box(Vector3(7.0, grotto_y, -18.5), Vector3(1.6, 7.5, 14.0), "rock cliff *#545e62")
	place.box(Vector3(0, grotto_y, -25.5), Vector3(15.6, 8.0, 1.6), "rock cliff *#545e62")
	place.box(Vector3(0, grotto_y + 7.2, -18.5), Vector3(16.0, 3.2, 15.0), "rock cliff *#545e62")
	# Wide gentle swim-out ramp rising smoothly from open pool (-5.5) right through the waterfall curtain (-12.5) into the grotto!
	place.beam(Vector3(0, pool_h - 1.4, -5.5), Vector3(0, grotto_y - 0.12, -12.0), 8.2, 0.5, arch_s, true)
	place.box(Vector3(0, pool_h - 0.35, -12.2), Vector3(9.6, 0.65, 3.4), arch_s)

	# Roaring cascading waterfall sheet right across the cave entrance!
	land.fall(Vector3(0, grotto_y + 9.4, -12.8), Vector3(0, 0, 1), 7.6, 10.0, "water")
	# Bright glowing turquoise crystal lights inside the secret grotto!
	Look.lamp("crystal", self, Vector3(0, grotto_y + 3.6, -18.0), {"color": Color("74f0ff"), "power": 3.4, "reach": 15.0})
	Look.lamp("crystal", self, Vector3(-4.2, grotto_y + 2.2, -21.0), {"color": Color("ffe080"), "power": 2.2, "reach": 10.0})
	place.prop("crystal/stylized_crystal_0a0c75da", Vector3(-4.5, grotto_y, -21.5), 0.5, 2.4, "box")
	place.prop("crystal/stylized_crystal_0a0c75da", Vector3(4.5, grotto_y, -21.5), -0.6, 2.4, "box")

	# Stepping stones across the pool for agile platformers (or swim straight across!)
	for k in 3:
		var sx := -2.2 if k == 1 else 1.8 if k == 2 else 0.0
		var sz := 3.5 - k * 4.5
		place.turned(Vector3(sx, pool_h - 1.2, sz), [[1.7, 0.0], [1.5, 1.45]], arch_s, 8)

	land.path([Vector2(0, 22), Vector2(0, 8)], tag + "start", tag + "shore", 3.6, 0.35)
	place.spot(tag + "pool_mid", Vector3(0, pool_h + 0.25, -4.0), 2.2)
	place.spot(tag + "falls_mouth", Vector3(0, grotto_y + 0.15, -12.6), 1.8)
	place.spot(tag + "grotto", Vector3(0, grotto_y + 0.15, -20.0), 2.0)
	place.road(tag + "shore", tag + "pool_mid", "swim")
	place.road(tag + "pool_mid", tag + "falls_mouth", "swim")
	place.road(tag + "falls_mouth", tag + "grotto", "walk")

	anchors["start_local"] = Vector3(0, base_y, 22.0)
	anchors["start_yaw"] = 0.0
	anchors["grotto_pos"] = origin + Vector3(0, grotto_y + 0.1, -20.5)
	anchors["shore_sign_pos"] = origin + Vector3(3.8, shore_y, 8.0)
	anchors["coin_line"] = [Vector3(0, shore_y + 0.6, 12), Vector3(0, pool_h + 0.8, 3.5), Vector3(-2.2, pool_h + 0.8, -1.0), Vector3(1.8, pool_h + 0.8, -5.5)]


# ---- 8. CANNON ISLAND: Mainland bastion + chest with powder charge + cannon -> far island ----
func _sculpt_cannon(place: Place, land, _r: RandomNumberGenerator, tag: String) -> void:
	# Carve strait FIRST so mainland bastion & far island stand 100% solid above sea!
	land.sea(-0.4, biome.water)
	land.level(0.0, -5.5, 8.0, -3.5, 3.0)
	var base_y: float = land.level(0.0, 22.0, 9.5, 2.2, 4.5)
	var bastion_y: float = land.level(0.0, 11.5, 8.5, 3.1, 4.0)
	var store_y: float = land.level(-13.5, 14.5, 6.5, 2.8, 4.0)
	# High dramatic Treasure Island across the strait at z = -21!
	var isl_y: float = land.level(0.0, -21.0, 8.0, 5.4, 4.0)

	land.path([Vector2(0, 22), Vector2(0, 11.5)], tag + "start", tag + "bastion", 4.0, 0.30)
	land.path([Vector2(0, 11.5), Vector2(-13.5, 14.5)], tag + "bastion", tag + "store", 3.8, 0.30)

	# Solid stone cannon parapet & store dais resting flush on bastion terrain!
	var arch_s: String = biome.arch
	place.box(Vector3(0, bastion_y - 0.5, 8.8), Vector3(7.4, 0.65, 6.2), arch_s)
	place.box(Vector3(-13.5, store_y - 0.5, 14.5), Vector3(6.0, 0.65, 6.0), arch_s)
	# Island stone shrine ring + high-contrast red/white Bullseye Landing Target & Flag Mast!
	place.turned(Vector3(0, isl_y, -21.0), [[5.2, 0.0], [5.0, 0.45]], arch_s, 12)
	place.turned(Vector3(0, isl_y + 0.45, -20.2), [[3.0, 0.0], [3.0, 0.08]], "fabric *#e63e34", 16)
	place.turned(Vector3(0, isl_y + 0.53, -20.2), [[1.9, 0.0], [1.9, 0.08]], "marble *#f4f0e8", 16)
	place.turned(Vector3(0, isl_y + 0.61, -20.2), [[0.85, 0.0], [0.85, 0.08]], "fabric *#e63e34", 16)
	for k in 4:
		var a := PI * 0.25 + k * PI * 0.5
		place.pillar(Vector3(sin(a) * 4.5, isl_y + 0.4, -21.0 + cos(a) * 4.5), 3.4, 0.6, arch_s, 6)
	place.pillar(Vector3(0, isl_y + 0.4, -25.4), 7.8, 0.24, "wood *#6e4a2e", 6)
	place.box(Vector3(1.1, isl_y + 7.2, -25.4), Vector3(2.2, 1.1, 0.16), "fabric *#f0b838")

	place.spot(tag + "cannon_spot", Vector3(0, bastion_y + 0.2, 8.8), 1.8)
	place.spot(tag + "island_land", Vector3(0, isl_y + 0.5, -19.0), 2.6)
	place.spot(tag + "island_star", Vector3(0, isl_y + 0.55, -22.0), 1.8)
	place.road(tag + "bastion", tag + "cannon_spot", "walk")
	place.road(tag + "island_land", tag + "island_star", "walk")

	anchors["start_local"] = Vector3(0, base_y, 22.0)
	anchors["start_yaw"] = 0.0
	anchors["chest_pos"] = origin + Vector3(-13.5, store_y + 0.2, 14.5)
	anchors["cannon_pos"] = origin + Vector3(0.0, bastion_y + 0.2, 8.8)
	anchors["island_target"] = origin + Vector3(0.0, isl_y + 0.6, -19.2)
	anchors["island_star"] = origin + Vector3(0.0, isl_y + 0.7, -22.2)
	anchors["cannon_spot_a"] = tag + "cannon_spot"
	anchors["cannon_spot_b"] = tag + "island_land"
	anchors["coin_line"] = [Vector3(-7, bastion_y + 0.5, 13), Vector3(0, bastion_y + 0.5, 16)]


# ---- 9. RAISE WATER: Deep tiered cistern, cog pump + valve, animated flood water -> high ledge ----
func _sculpt_raise_water(place: Place, land, _r: RandomNumberGenerator, tag: String) -> void:
	var rim_y: float = land.level(0.0, 23.0, 7.0, 4.2, 5.0)
	# Deep square sunken cistern in the center
	var basin_y: float = land.level(0.0, -2.0, 14.0, -0.8, 4.0)
	land.path([Vector2(0, 23), Vector2(0, 12), Vector2(0, 6)], tag + "start", tag + "basin_entry", 3.8, 0.38)

	var arch_s: String = biome.arch
	# Solid cistern enclosure walls & mid-level cog alcove & high sheer Star Balcony!
	place.box(Vector3(0, basin_y - 0.5, -2.0), Vector3(24.0, 0.6, 24.0), "stone tiles *#8a969a")
	# West Cog Alcove (reachable on foot on dry floor)
	place.box(Vector3(-10.0, basin_y, -2.0), Vector3(4.5, 0.8, 5.0), arch_s)
	# East Sluice Pump & Valve Dais (reachable on foot)
	place.box(Vector3(9.5, basin_y, -2.0), Vector3(4.8, 0.9, 5.5), arch_s)
	# High Sheer North Star Balcony (y = basin_y + 6.4 -> UNREACHABLE until water rises!)
	var high_y := basin_y + 6.4
	place.box(Vector3(0, basin_y, -13.5), Vector3(11.0, 6.4, 5.0), arch_s)
	# Retaining side walls around basin with ornate aqueduct buttresses & glowing water-level gauge pillars!
	place.box(Vector3(-12.5, basin_y, -2.0), Vector3(1.2, 7.6, 24.0), arch_s)
	place.box(Vector3(12.5, basin_y, -2.0), Vector3(1.2, 7.6, 24.0), arch_s)
	place.box(Vector3(0, basin_y, -15.5), Vector3(26.0, 8.2, 1.4), arch_s)
	for sx in [-11.5, 11.5]:
		for gz in [-11.0, -2.0, 7.0]:
			place.pillar(Vector3(sx, basin_y, gz), 8.2, 1.05, arch_s, 8)
			place.box(Vector3(sx * 0.96, basin_y + 8.1, gz), Vector3(0.65, 0.55, 0.65), place.glow(Color("7ce8ff"), 2.0))
	Look.lamp("glow", self, Vector3(0, basin_y + 7.5, -2.0), {"color": Color("90f0ff"), "power": 2.4, "reach": 22.0})
	# Glowing golden tide-gauge pillar near North Balcony so rising floodwater reads dramatically!
	for sx in [-5.8, 5.8]:
		place.pillar(Vector3(sx, basin_y, -10.8), 7.0, 0.55, arch_s, 8)
		for tick in 3:
			place.box(Vector3(sx, basin_y + 1.8 + tick * 2.0, -10.4), Vector3(0.85, 0.18, 0.35), place.glow(Color("58e8ff"), 1.8))

	# Dynamic rising water mesh + dynamic Area3D water zone (moved upward smoothly by RaiseWaterDeed!)
	var water_root := Node3D.new()
	water_root.name = "RisingWater"
	water_root.position = Vector3(0, basin_y - 0.4, -2.0)
	add_child(water_root)
	if _seen:
		var wm := MeshInstance3D.new()
		var pm := PlaneMesh.new()
		pm.size = Vector2(24.4, 24.4)
		wm.mesh = pm
		var sm := ShaderMaterial.new()
		sm.shader = preload("res://kit/place_water.gdshader")
		sm.set_shader_parameter("flow", Vector2(0.08, 0.04))
		wm.material_override = sm
		water_root.add_child(wm)
	var wz := Area3D.new()
	wz.collision_layer = 16
	wz.collision_mask = 0
	wz.monitoring = false
	wz.add_to_group("zone")
	wz.add_to_group("water")
	var wc := CollisionShape3D.new()
	var wb := BoxShape3D.new()
	wb.size = Vector3(24.0, 10.0, 24.0)
	wc.shape = wb
	wc.position.y = -5.0
	wz.add_child(wc)
	wz.set_meta("kind", "water")
	wz.set_meta("top", origin.y + basin_y - 0.4)
	wz.set_meta("surface", origin.y + basin_y - 0.4)
	wz.set_meta("push", Vector3.ZERO)
	wz.set_meta("hurt", 0.0)
	water_root.add_child(wz)

	place.spot(tag + "basin_mid", Vector3(0, basin_y + 0.2, -2.0), 2.4)
	place.spot(tag + "cog_spot", Vector3(-10.0, basin_y + 0.9, -2.0), 1.8)
	place.spot(tag + "pump_spot", Vector3(9.5, basin_y + 1.0, -2.0), 1.8)
	place.spot(tag + "swim_high", Vector3(0, high_y - 0.2, -8.5), 2.4)
	place.spot(tag + "high_star", Vector3(0, high_y + 0.15, -13.0), 2.0)
	place.road(tag + "basin_entry", tag + "basin_mid", "walk")
	place.road(tag + "basin_mid", tag + "cog_spot", "walk")
	place.road(tag + "basin_mid", tag + "pump_spot", "walk")

	anchors["start_local"] = Vector3(0, rim_y, 23.0)
	anchors["start_yaw"] = 0.0
	anchors["cog_pos"] = origin + Vector3(-10.0, basin_y + 0.9, -2.0)
	anchors["pump_pos"] = origin + Vector3(9.5, basin_y + 1.0, -2.0)
	anchors["high_star_pos"] = origin + Vector3(0, high_y + 0.35, -13.0)
	anchors["water_root"] = water_root
	anchors["water_zone"] = wz
	anchors["water_low_y"] = basin_y - 0.4
	anchors["water_high_y"] = high_y - 0.15
	anchors["swim_road"] = [tag + "pump_spot", tag + "swim_high", tag + "high_star"]
	anchors["coin_line"] = [Vector3(0, (rim_y + basin_y) * 0.5 + 0.5, 13), Vector3(-5, basin_y + 0.6, -2), Vector3(5, basin_y + 0.6, -2)]


# ---- 10. CLOCK: Hourglass switch + sprint/spring/platform gauntlet -> Timed Star ----
func _sculpt_clock(place: Place, land, _r: RandomNumberGenerator, tag: String, leap: float) -> void:
	var base_y: float = land.level(0.0, 22.0, 8.0, 2.5, 5.0)
	land.level(0.0, -2.0, 22.0, -2.0, 6.0)
	land.lake(0.0, -2.0, 16.0, 2.0, biome.water)
	var far_y: float = land.level(0.0, -24.0, 7.5, 5.5, 5.0)

	var arch_s: String = biome.arch
	var g := clampf(leap * 0.52, 2.6, 3.6)
	# Start switch plateau -> Stepping stones -> Narrow bridge -> Moving platform -> Far Star Shrine
	place.box(Vector3(0, base_y - 0.5, 16.0), Vector3(6.5, 0.6, 6.0), arch_s)
	var p1 := Vector3(0, base_y + 0.4, 9.5)
	var p2 := Vector3(-4.5, base_y + 1.1, 3.5)
	var p3 := Vector3(0.0, base_y + 1.8, -3.0)
	var p4 := Vector3(4.5, base_y + 2.4, -10.5)
	var p5 := Vector3(0.0, far_y, -17.5)
	for pt in [p1, p2, p3, p4]:
		place.box(Vector3(pt.x, -2.5, pt.z), Vector3(4.2, pt.y + 2.5, 4.2), arch_s)
		# Bright cyan-gold checkpoint beacon on every bridge pier for crisp readability!
		place.pillar(Vector3(pt.x + 1.65, pt.y, pt.z), 1.9, 0.24, arch_s, 6)
		place.box(Vector3(pt.x + 1.65, pt.y + 1.85, pt.z), Vector3(0.45, 0.45, 0.45), place.glow(Color("58e8ff"), 2.4))
	# Wide sturdy bridges spanning the gauntlet so sprints & long jumps shine without cheap slips!
	place.beam(Vector3(0, base_y + 0.1, 13.5), p1 + Vector3(0, -0.1, 1.5), 2.1, 0.35, "planks *#b0824a", true)
	place.beam(p1 + Vector3(-1.2, -0.1, -1.5), p2 + Vector3(1.0, -0.1, 1.5), 2.0, 0.35, "planks *#b0824a", true)
	place.beam(p2 + Vector3(1.0, -0.1, -1.5), p3 + Vector3(-1.0, -0.1, 1.5), 2.0, 0.35, "planks *#b0824a", true)
	place.beam(p3 + Vector3(1.0, -0.1, -1.5), p4 + Vector3(-1.0, -0.1, 1.5), 2.0, 0.35, "planks *#b0824a", true)
	place.beam(p4 + Vector3(-1.0, -0.1, -1.5), p5 + Vector3(1.0, -0.1, 1.5), 2.1, 0.35, "planks *#b0824a", true)
	place.box(Vector3(0, far_y - 0.5, -22.5), Vector3(8.0, 0.6, 9.5), arch_s)

	# Spring bounce pad shortcut right beside p1 for daring acrobats!
	Items.spring(self, Vector3(2.8, base_y + 0.15, 14.2), {"to": origin + p3 + Vector3(0, 0.2, 0), "up": 3.5})

	land.path([Vector2(0, 22), Vector2(0, 16)], tag + "start", tag + "switch", 3.6, 0.35)
	var chain := [[tag + "c1", p1], [tag + "c2", p2], [tag + "c3", p3], [tag + "c4", p4], [tag + "c5", p5], [tag + "c_end", Vector3(0, far_y + 0.2, -23.0)]]
	var prev := tag + "switch"
	for item in chain:
		place.spot(item[0], item[1] + Vector3(0, 0.15, 0), 1.8)
		place.road(prev, item[0], "walk")
		prev = item[0]

	anchors["start_local"] = Vector3(0, base_y, 22.0)
	anchors["start_yaw"] = 0.0
	anchors["switch_pos"] = origin + Vector3(0, base_y + 0.15, 16.0)
	anchors["timed_star_pos"] = origin + Vector3(0, far_y + 0.45, -23.0)
	anchors["clock_min_y"] = origin.y - 1.2
	anchors["coin_line"] = [p1 + Vector3(0, 0.6, 0), p2 + Vector3(0, 0.6, 0), p3 + Vector3(0, 0.6, 0), p4 + Vector3(0, 0.6, 0)]


# ---- 11. POUND POSTS: Terraced courtyard with 3-5 tall stakes + caged Star Vault ----
func _sculpt_posts(place: Place, land, _r: RandomNumberGenerator, tag: String, hard: float) -> void:
	var base_y: float = land.level(0.0, 21.0, 7.0, 1.0, 5.0)
	var yard_y: float = land.level(0.0, -2.0, 17.0, 2.2, 5.5)
	land.lake(-22.0, -10.0, 7.0, 2.0, biome.water)
	land.path([Vector2(0, 21), Vector2(0, 8), Vector2(0, -2)], tag + "start", tag + "yard", 4.0, 0.35)

	var arch_s: String = biome.arch
	var n_posts := clampi(roundi(lerpf(3.0, 5.0, hard)), 3, 5)
	var post_pts := []
	for k in n_posts:
		var a := PI + TAU * (float(k) + 0.5) / float(n_posts)
		var rad_p := 9.2
		var p_loc := Vector3(sin(a) * rad_p, yard_y, -2.0 + cos(a) * rad_p)
		place.turned(p_loc, [[1.35, 0.0], [1.35, 0.18]], arch_s, 10)
		# Stone conduit line leading toward central vault!
		place.beam(p_loc + Vector3(0, 0.06, 0), Vector3(0, yard_y + 0.06, -2.0), 0.35, 0.08, arch_s, false)
		post_pts.append(origin + p_loc + Vector3(0, 0.18, 0))
		place.spot(tag + "post_%d" % k, p_loc + Vector3(0, 0.25, 0), 1.8)
		place.road(tag + "yard", tag + "post_%d" % k, "walk")

	# Central Star Vault dais
	place.turned(Vector3(0, yard_y, -2.0), [[2.8, 0.0], [2.6, 0.35]], arch_s, 10)

	anchors["start_local"] = Vector3(0, base_y, 21.0)
	anchors["start_yaw"] = 0.0
	anchors["post_pts"] = post_pts
	anchors["vault_pos"] = origin + Vector3(0, yard_y + 0.4, -2.0)
	anchors["coin_line"] = [Vector3(0, (base_y + yard_y) * 0.5 + 0.5, 11), Vector3(-6, yard_y + 0.6, 3), Vector3(6, yard_y + 0.6, 3)]


# ---- 12. TIPTOE: Winding lantern alley with cover pillars leading to Hidden Vault ----
func _sculpt_tiptoe(place: Place, land, _r: RandomNumberGenerator, tag: String) -> void:
	var base_y: float = land.level(0.0, 22.0, 7.0, 1.0, 5.0)
	var mid_y: float = land.level(-6.0, 4.0, 8.0, 1.8, 5.0)
	var mid2_y: float = land.level(8.0, -8.0, 8.0, 2.4, 5.0)
	var vault_y: float = land.level(0.0, -22.0, 7.5, 3.0, 5.0)

	var route_2d := [
		Vector2(0.0, 15.0),
		Vector2(-7.0, 7.0),
		Vector2(-5.0, -1.0),
		Vector2(7.0, -7.0),
		Vector2(5.0, -14.0),
		Vector2(0.0, -19.5),
	]
	land.path([Vector2(0, 22)] + route_2d, tag + "start", tag + "vault_front", 4.4, 0.32)

	# Cover pillars & low hedges beside the route for stealth shadow play!
	var arch_s: String = biome.arch
	for p2 in [Vector2(-4.5, 11.0), Vector2(-9.5, 2.5), Vector2(1.5, -4.5), Vector2(9.5, -10.5), Vector2(-3.5, -15.5)]:
		var py: float = land.y(p2.x, p2.y)
		place.pillar(Vector3(p2.x, py, p2.y), 2.4, 0.9, arch_s, 8)
		Look.lamp("lantern", self, Vector3(p2.x, py + 2.45, p2.y), {"power": 1.3, "reach": 7.0})

	# Hidden Vault Chamber at North End
	var v_pos := Vector3(0, vault_y, -23.5)
	place.box(v_pos + Vector3(0, -0.5, 0), Vector3(7.0, 0.6, 6.5), "stone tiles *#8a867c")
	place.box(v_pos + Vector3(-3.3, 0, 0), Vector3(0.7, 4.2, 6.5), arch_s)
	place.box(v_pos + Vector3(3.3, 0, 0), Vector3(0.7, 4.2, 6.5), arch_s)
	place.box(v_pos + Vector3(0, 0, -3.1), Vector3(7.2, 4.2, 0.7), arch_s)
	place.box(v_pos + Vector3(0, 4.1, 0), Vector3(7.6, 0.6, 7.0), arch_s)

	place.spot(tag + "vault_inside", v_pos + Vector3(0, 0.2, -0.5), 1.8)
	# Road into vault opens only when keeper unlocks it (wired in TiptoeDeed!)

	var route_3d := []
	for p2 in route_2d:
		route_3d.append(origin + Vector3(p2.x, land.y(p2.x, p2.y) + 0.1, p2.y))
	anchors["start_local"] = Vector3(0, base_y, 22.0)
	anchors["start_yaw"] = 0.0
	anchors["keeper_route"] = route_3d
	anchors["vault_door_pos"] = origin + Vector3(0, vault_y + 0.1, -20.2)
	anchors["vault_star_pos"] = origin + v_pos + Vector3(0, 0.45, -0.6)
	anchors["vault_spots"] = [tag + "vault_front", tag + "vault_inside"]
	anchors["coin_line"] = [Vector3(-4, mid_y + 0.5, 9), Vector3(4, mid2_y + 0.5, -7)]


func _spawn_world_loose_props(land, r: RandomNumberGenerator, sp_local: Vector3) -> void:
	if deed.id == "slide":
		return
	var fwd := Vector3(-sin(start_yaw), 0, -cos(start_yaw))
	var right := fwd.cross(Vector3.UP).normalized()
	for k in 4:
		var side_off := 0.28 if k < 2 else 0.72
		var lx := sp_local.x + fwd.x * (2.2 + float(k) * 1.5) + right.x * (side_off if k % 2 == 0 else -side_off)
		var lz := sp_local.z + fwd.z * (2.2 + float(k) * 1.5) + right.z * (side_off if k % 2 == 0 else -side_off)
		if absf(lx) > 29.0 or absf(lz) > 29.0:
			continue
		var ly: float = land.y(lx, lz)
		if ly < land.sea_at + 0.4:
			continue
		var rb := Hub.make_loose_body("barrel" if k % 2 == 0 else "crate", r, 4.5 + r.randf_range(0.0, 2.0))
		rb.position = Vector3(lx, ly + 0.12, lz)
		add_child(rb)


func _spawn_world_foes(land, r: RandomNumberGenerator, hard: float, sp_local: Vector3) -> void:
	var n_foes := clampi(roundi(lerpf(1.0, 5.0, hard)), 1, 5)
	var kinds: Array = biome.foes
	for k in n_foes:
		var fx := r.randf_range(-16.0, 16.0)
		var fz := r.randf_range(-14.0, 12.0)
		if Vector2(fx - sp_local.x, fz - sp_local.z).length() < 9.0:
			continue
		var fy: float = land.y(fx, fz)
		if fy < land.sea_at + 0.5 or land.steep(fx, fz) > 28.0:
			continue
		var kind: String = kinds[k % kinds.size()]
		var f := Foe.new(kind, {"does": "wander", "roam": 5.5, "drops": ["heart" if k == 0 else "coin"]})
		f.position = Vector3(fx, fy + 0.1, fz)
		add_child(f)
		foes.append(f)


func _spawn_guide_coins(_land, _r: RandomNumberGenerator) -> void:
	for pt in anchors.get("coin_line", []):
		Items.coin(self, pt, {"treat": true, "quiet": true})


func _build_world_landmarks(place: Place, land, r: RandomNumberGenerator, sp_local: Vector3) -> void:
	# Rich architectural silhouettes framing every world so no vista ever looks bare!
	var arch_s: String = biome.arch
	var corners := [Vector2(-24, -22), Vector2(24, -22), Vector2(-24, 18), Vector2(24, 18)]
	for k in corners.size():
		var c2: Vector2 = corners[k]
		if Vector2(c2.x - sp_local.x, c2.y - sp_local.z).length() < 11.0:
			continue
		var cy: float = land.y(c2.x, c2.y)
		if cy < land.sea_at + 0.5:
			continue
		if k % 2 == 0:
			# Ruined archway / stone gate silhouette
			place.pillar(Vector3(c2.x - 1.8, cy - 0.4, c2.y), 4.2, 0.7, arch_s, 8)
			place.pillar(Vector3(c2.x + 1.8, cy - 0.4, c2.y), 4.2, 0.7, arch_s, 8)
			place.box(Vector3(c2.x, cy + 3.6, c2.y), Vector3(4.6, 0.55, 0.9), arch_s)
		else:
			# Scenic watch-spire / lantern monument
			place.turned(Vector3(c2.x, cy - 0.4, c2.y), [[1.6, 0.0], [1.2, 5.2], [1.5, 5.6], [0.0, 7.0]], arch_s, 8)
			place.box(Vector3(c2.x, cy + 5.1, c2.y + 1.1), Vector3(0.55, 0.65, 0.55), place.glow(Color("ffe690"), 2.2))
		land.claim(c2.x, c2.y, 4.0)
