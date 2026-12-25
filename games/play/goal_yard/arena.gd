extends Node3D

const Place := preload("res://kit/place.gd")
const Look := preload("res://kit/look.gd")
const NET_SHADER := preload("res://play/goal_yard/net.gdshader")

var place: Place
var venue_kind := "yard"  # "yard", "hall", "beach"
var venue_name := "Brickyard Cage"
var court_half := Vector2(8.0, 13.5)
var goal_half_w := 2.5
var goal_h := 2.45
var goal_depth := 2.05
var wall_h := 3.6
var corner_cut := 2.2
var surface_drag := 0.55
var wet_pitch := false
var wind_vec := Vector3.ZERO
var art_style := "painted"
var light_kind := "afternoon"
var weather_kind := "clear"

var my_goal_net_mats: Array[ShaderMaterial] = []
var opp_goal_net_mats: Array[ShaderMaterial] = []
var my_net_age := 10.0
var opp_net_age := 10.0

var loose_props: Array = []  # [{body, home, kind}]
var bottles: Array = []  # [{body, home, active, respawn}]
var flood_lamps: Array = []
var spectators: Array[Node3D] = []
var trophy_group: Node3D
var _seen := DisplayServer.get_name() != "headless"


func build_venue(r: RandomNumberGenerator, my_color: Color, opp_color: Color) -> void:
	# Separate visual-only RNG seeded deterministically from r so drawn & headless NEVER diverge!
	var vr := RandomNumberGenerator.new()
	vr.seed = r.randi()

	var venues := ["yard", "hall", "beach"]
	venue_kind = venues[r.randi() % venues.size()]

	court_half = Vector2(
		snappedf(r.randf_range(7.4, 9.2), 0.2),
		snappedf(r.randf_range(12.4, 14.8), 0.2)
	)
	goal_half_w = snappedf(r.randf_range(2.35, 2.75), 0.05)
	goal_h = snappedf(r.randf_range(2.35, 2.65), 0.05)
	goal_depth = 2.05
	wall_h = snappedf(r.randf_range(3.2, 4.0), 0.2)
	corner_cut = [0.0, 1.8, 2.5, 3.0][r.randi() % 4]

	var styles := ["real", "painted", "cel", "lowpoly", "clay"]
	art_style = styles[r.randi() % styles.size()]
	var lib_style := "real" if art_style == "real" else ("painted" if art_style == "painted" else "toon")
	Lib.style = lib_style

	var look_cfg := {}
	match venue_kind:
		"yard":
			var names := ["Brickyard Cage", "Alley Turf Court", "Rooftop Asphalt", "Harbor Yard Pitch"]
			venue_name = names[r.randi() % names.size()]
			var lights := ["morning", "afternoon", "sunset", "dusk", "night", "overcast"]
			light_kind = lights[r.randi() % lights.size()]
			var weathers := ["clear", "clear", "leaves", "drizzle", "rain"] if light_kind == "overcast" else ["clear", "clear", "leaves", "dust"]
			if light_kind == "night":
				weathers = ["clear", "drizzle", "mist"]
			weather_kind = weathers[r.randi() % weathers.size()]
			look_cfg = {"where": "outdoors", "light": light_kind, "weather": weather_kind, "style": art_style, "size": 70.0, "fill": 1.15}
			surface_drag = r.randf_range(0.46, 0.62)
			wind_vec = Vector3(r.randf_range(-1.5, 1.5), 0.0, r.randf_range(-0.8, 0.8)) if weather_kind in ["rain", "leaves"] else Vector3.ZERO
		"hall":
			var names := ["Timber Sports Hall", "Civic Futsal Arena", "Ironworks Gym", "Grand Court Pavilion"]
			venue_name = names[r.randi() % names.size()]
			var lights := ["daylight", "evening", "bright", "neon"]
			light_kind = lights[r.randi() % lights.size()]
			weather_kind = "motes" if light_kind in ["daylight", "evening"] else "clear"
			look_cfg = {"where": "room", "light": light_kind, "weather": weather_kind, "style": art_style, "size": 65.0, "fill": 1.05, "shafts": 0.22}
			surface_drag = r.randf_range(0.36, 0.48)
			wind_vec = Vector3.ZERO
		"beach":
			var names := ["Sunbreak Sand Court", "Coral Cove Pitch", "Driftwood Beach Arena", "Palm Bay Court"]
			venue_name = names[r.randi() % names.size()]
			var lights := ["morning", "noon", "afternoon", "sunset", "dusk", "desert"]
			light_kind = lights[r.randi() % lights.size()]
			var weathers := ["clear", "clear", "sand", "dust", "drizzle"]
			weather_kind = weathers[r.randi() % weathers.size()]
			look_cfg = {"where": "outdoors", "light": light_kind, "weather": weather_kind, "style": art_style, "size": 80.0, "fill": 1.12}
			surface_drag = r.randf_range(0.76, 0.94)
			var breeze := r.randf_range(1.6, 3.6) * (1.0 if r.randf() < 0.5 else -1.0)
			wind_vec = Vector3(breeze, 0.0, r.randf_range(-0.9, 0.9))

	wet_pitch = weather_kind in ["rain", "drizzle", "thunder"]

	place = Place.new()
	add_child(place)
	place.start(r, {"style": lib_style})

	Look.dress(get_parent(), r, look_cfg)

	_build_court_floor(r, my_color, opp_color)
	_build_rebound_walls(r, my_color, opp_color)
	_build_goals(my_color, opp_color)

	match venue_kind:
		"yard":
			_dress_yard(r, my_color, opp_color)
		"hall":
			_dress_hall(r, my_color, opp_color)
		"beach":
			_dress_beach(r, my_color, opp_color)

	_build_trophy_plinth(vr)
	_spawn_spectators(vr)
	_build_spots_and_roads()
	place.done(true)
	_spawn_loose_props(r)


func _build_court_floor(r: RandomNumberGenerator, my_color: Color, opp_color: Color) -> void:
	var hw := court_half.x
	var hl := court_half.y

	var floor_surf := "grass"
	var apron_surf := "concrete"
	var line_col := Color(0.95, 0.97, 0.98)

	match venue_kind:
		"yard":
			var opts := [
				["grass *#78b864", "concrete *#808488", Color(0.96, 0.98, 0.95)],
				["asphalt *#687482", "brick *#a06a56", Color(0.98, 0.92, 0.42)],
				["rubber floor *#467c94", "concrete *#82868c", Color(0.97, 0.98, 1.0)],
				["concrete *#86847e", "asphalt *#565c64", Color(0.98, 0.95, 0.85)],
			]
			var pick: Array = opts[r.randi() % opts.size()]
			floor_surf = pick[0]
			apron_surf = pick[1]
			line_col = pick[2]
		"hall":
			var opts := [
				["wood floor *#dea96c", "planks *#7c563a", Color(0.97, 0.98, 1.0)],
				["rubber floor *#3d7b98", "concrete *#6e747c", Color(0.98, 0.94, 0.45)],
				["wood floor *#d09a5c", "tiles *#787e86", Color(0.98, 0.98, 0.98)],
			]
			var pick: Array = opts[r.randi() % opts.size()]
			floor_surf = pick[0]
			apron_surf = pick[1]
			line_col = pick[2]
		"beach":
			floor_surf = "sand *#f2dca6"
			apron_surf = "sand *#e8ce92"
			line_col = Color(0.98, 0.97, 0.92)

	# Solid pitch slab + broad surrounding ground (extends +/-65m so no world edge ever shows!)
	place.box(Vector3(0, -0.4, 0), Vector3(hw * 2.0 + 0.4, 0.4, hl * 2.0 + goal_depth * 2.0 + 1.0), floor_surf, 0.0, "b", true)
	if venue_kind == "beach":
		# Beach landward sand extends wide to -X, -Z, +Z; slopes to ocean on +X
		place.box(Vector3(-24.0, -0.46, 0.0), Vector3(hw * 2.0 + 68.0, 0.44, hl * 2.0 + 130.0), apron_surf, 0.0, "b", true)
	else:
		var apron_w := hw + 62.0
		var apron_l := hl + 62.0
		place.box(Vector3(0, -0.46, 0), Vector3(apron_w * 2.0, 0.44, apron_l * 2.0), apron_surf, 0.0, "b", true)

	if not _seen:
		return

	# Subtle turf/court stripes for rich motion cues
	var bands := 8
	var band_l := (hl * 2.0) / float(bands)
	for i in bands:
		if i % 2 == 0:
			var bz := -hl + band_l * (i + 0.5)
			var band_mat := StandardMaterial3D.new()
			band_mat.albedo_color = Color(1.0, 1.0, 1.0, 0.065 if venue_kind != "beach" else 0.04)
			band_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			band_mat.roughness = 0.9
			place.quad(band_mat, Vector3(-hw + 0.1, 0.004, bz + band_l * 0.5), Vector3(hw - 0.1, 0.004, bz + band_l * 0.5), Vector3(hw - 0.1, 0.004, bz - band_l * 0.5), Vector3(-hw + 0.1, 0.004, bz - band_l * 0.5))

	# Crisp painted court markings
	var line_mat := StandardMaterial3D.new()
	line_mat.albedo_color = line_col
	line_mat.roughness = 0.85
	var lw := 0.12
	var y := 0.010

	_paint_rect(line_mat, 0.0, -hl + 0.25, hw * 2.0 - 0.5, lw, y)
	_paint_rect(line_mat, 0.0, hl - 0.25, hw * 2.0 - 0.5, lw, y)
	_paint_rect(line_mat, -hw + 0.25, 0.0, lw, hl * 2.0 - 0.5, y)
	_paint_rect(line_mat, hw - 0.25, 0.0, lw, hl * 2.0 - 0.5, y)
	_paint_rect(line_mat, 0.0, 0.0, hw * 2.0 - 0.5, lw, y)
	_paint_ring(line_mat, Vector3(0, y, 0), 2.5, lw, 28)
	_paint_disc(line_mat, Vector3(0, y + 0.001, 0), 0.28, 14)

	# Penalty boxes, penalty spots, and team-colored goal creases
	var box_w := goal_half_w * 2.0 + 3.2
	var box_d := 4.5
	for end_sign: float in [-1.0, 1.0]:
		var gz := end_sign * hl
		var inner_z := gz - end_sign * box_d
		_paint_rect(line_mat, 0.0, inner_z, box_w, lw, y)
		_paint_rect(line_mat, -box_w * 0.5, (gz + inner_z) * 0.5, lw, box_d, y)
		_paint_rect(line_mat, box_w * 0.5, (gz + inner_z) * 0.5, lw, box_d, y)
		_paint_disc(line_mat, Vector3(0, y + 0.001, gz - end_sign * 5.8), 0.18, 12)
		var tint_mat := StandardMaterial3D.new()
		var tc: Color = opp_color if end_sign < 0.0 else my_color
		tint_mat.albedo_color = Color(tc.r, tc.g, tc.b, 0.24)
		tint_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		tint_mat.roughness = 0.9
		var z0 := minf(gz, gz - end_sign * 2.0)
		var z1 := maxf(gz, gz - end_sign * 2.0)
		place.quad(tint_mat, Vector3(-goal_half_w - 0.4, y - 0.002, z1), Vector3(goal_half_w + 0.4, y - 0.002, z1), Vector3(goal_half_w + 0.4, y - 0.002, z0), Vector3(-goal_half_w - 0.4, y - 0.002, z0))


func _paint_rect(mat: Material, cx: float, cz: float, w: float, l: float, y: float) -> void:
	place.quad(mat, Vector3(cx - w * 0.5, y, cz + l * 0.5), Vector3(cx + w * 0.5, y, cz + l * 0.5), Vector3(cx + w * 0.5, y, cz - l * 0.5), Vector3(cx - w * 0.5, y, cz - l * 0.5))


func _paint_ring(mat: Material, center: Vector3, rad: float, thick: float, segs: int) -> void:
	var r0 := rad - thick * 0.5
	var r1 := rad + thick * 0.5
	for i in segs:
		var a0 := TAU * float(i) / float(segs)
		var a1 := TAU * float(i + 1) / float(segs)
		var d0 := Vector3(cos(a0), 0, sin(a0))
		var d1 := Vector3(cos(a1), 0, sin(a1))
		place.quad(mat, center + d0 * r0, center + d0 * r1, center + d1 * r1, center + d1 * r0)


func _paint_disc(mat: Material, center: Vector3, rad: float, segs: int) -> void:
	for i in segs:
		var a0 := TAU * float(i) / float(segs)
		var a1 := TAU * float(i + 1) / float(segs)
		place.tri(mat, center, center + Vector3(cos(a0), 0, sin(a0)) * rad, center + Vector3(cos(a1), 0, sin(a1)) * rad)


func _build_rebound_walls(r: RandomNumberGenerator, my_color: Color, opp_color: Color) -> void:
	var hw := court_half.x
	var hl := court_half.y
	var board_h := 1.12 if venue_kind != "yard" else 1.32
	var thick := 0.34

	var wall_surf := "brick *#b06850"
	var trim_surf := "metal *#2e3540"
	var stripe_surf := "plaster *#" + my_color.lerp(Color.WHITE, 0.30).to_html(false)
	var accent_surf := "plaster *#" + opp_color.lerp(Color.WHITE, 0.25).to_html(false)
	match venue_kind:
		"yard":
			var ws := ["brick *#a6624a", "concrete *#727882", "plaster *#cbbca2"]
			wall_surf = ws[r.randi() % ws.size()]
			trim_surf = "metal *#2c323c"
		"hall":
			wall_surf = "wood *#c28d56"
			trim_surf = "metal *#262f3b"
		"beach":
			wall_surf = "planks *#bc9568"
			trim_surf = "log wall *#7d5c3c"

	var side_span := hl - corner_cut
	# Left & Right rebound dasher boards (low enough that elevated camera looks smoothly over them!)
	for sx: float in [-1.0, 1.0]:
		var x := sx * (hw + thick * 0.5)
		place.box(Vector3(x, 0.0, 0.0), Vector3(thick, board_h, side_span * 2.0), wall_surf, 0.0, "b", false)
		place.box(Vector3(x, board_h, 0.0), Vector3(thick + 0.08, 0.13, side_span * 2.0 + 0.1), trim_surf, 0.0, "b", false)
		# Two-tone half-court rebound stripe on inside face!
		place.box(Vector3(sx * (hw + 0.01), 0.54, side_span * 0.5), Vector3(0.04, 0.18, side_span - 0.3), stripe_surf, 0.0, "b", false)
		place.box(Vector3(sx * (hw + 0.01), 0.54, -side_span * 0.5), Vector3(0.04, 0.18, side_span - 0.3), accent_surf, 0.0, "b", false)

	var end_seg_start := goal_half_w + 0.08
	var end_seg_end := hw - corner_cut
	var end_seg_len := maxf(0.4, end_seg_end - end_seg_start)
	for sz: float in [-1.0, 1.0]:
		var z := sz * (hl + thick * 0.5)
		var end_stripe := "plaster *#" + (opp_color if sz < 0.0 else my_color).to_html(false)
		for sx: float in [-1.0, 1.0]:
			var cx := sx * (end_seg_start + end_seg_len * 0.5)
			place.box(Vector3(cx, 0.0, z), Vector3(end_seg_len, board_h, thick), wall_surf, 0.0, "b", false)
			place.box(Vector3(cx, board_h, z), Vector3(end_seg_len + 0.08, 0.13, thick + 0.08), trim_surf, 0.0, "b", false)
			place.box(Vector3(cx, 0.54, sz * (hl + 0.01)), Vector3(end_seg_len - 0.2, 0.18, 0.04), end_stripe, 0.0, "b", false)

	if corner_cut > 0.2:
		var diag_len := corner_cut * sqrt(2.0) + 0.25
		for sx: float in [-1.0, 1.0]:
			for sz: float in [-1.0, 1.0]:
				var cpos := Vector3(sx * (hw - corner_cut * 0.5), 0.0, sz * (hl - corner_cut * 0.5))
				var yaw := atan2(sx, sz)
				place.box(cpos + Vector3(sx, 0, sz).normalized() * (thick * 0.5), Vector3(diag_len, board_h, thick), wall_surf, yaw, "b", false)
				place.box(cpos + Vector3(sx, 0, sz).normalized() * (thick * 0.5) + Vector3(0, board_h, 0), Vector3(diag_len + 0.06, 0.13, thick + 0.08), trim_surf, yaw, "b", false)

	# Full-height solid containment walls in group "clear" so ball & players bounce crisply while camera NEVER clips or jerks behind boards!
	var containment := StaticBody3D.new()
	containment.name = "ArenaWalls"
	containment.collision_layer = 1
	containment.collision_mask = 0
	containment.add_to_group("clear")
	var pm := PhysicsMaterial.new()
	pm.bounce = 0.74
	pm.friction = 0.18
	containment.physics_material_override = pm
	add_child(containment)

	var full_h := wall_h + 2.8
	var fy := full_h * 0.5
	for sx: float in [-1.0, 1.0]:
		_add_box_col(containment, Vector3(sx * (hw + 0.25), fy, 0.0), Vector3(0.5, full_h, hl * 2.0 + 1.0), 0.0)
	for sz: float in [-1.0, 1.0]:
		for sx: float in [-1.0, 1.0]:
			var span := hw - goal_half_w
			_add_box_col(containment, Vector3(sx * (goal_half_w + span * 0.5), fy, sz * (hl + 0.25)), Vector3(span, full_h, 0.5), 0.0)
		var over_h := full_h - goal_h
		_add_box_col(containment, Vector3(0.0, goal_h + over_h * 0.5, sz * (hl + 0.25)), Vector3(goal_half_w * 2.0 + 0.2, over_h, 0.5), 0.0)
	if corner_cut > 0.2:
		var diag_len := corner_cut * sqrt(2.0) + 0.3
		for sx: float in [-1.0, 1.0]:
			for sz: float in [-1.0, 1.0]:
				var cpos := Vector3(sx * (hw - corner_cut * 0.5), fy, sz * (hl - corner_cut * 0.5))
				_add_box_col(containment, cpos + Vector3(sx, 0, sz).normalized() * 0.25, Vector3(diag_len, full_h, 0.5), atan2(sx, sz))

	# Visual upper fences (Yard, set back 1.8m with a camera-blocking cage boundary so camera NEVER pokes behind chainlink!)
	if venue_kind == "yard":
		var fence_id := "toonshootergamekit/metal_fence"
		var fstep := 2.4
		var fx_out := hw + 1.85
		var fz_out := hl + 2.35
		for sx: float in [-1.0, 1.0]:
			var n := int((fz_out * 2.0) / fstep)
			for i in n:
				var fz := -fz_out + (float(i) + 0.5) * (fz_out * 2.0 / float(maxi(n, 1)))
				place.prop(fence_id, Vector3(sx * fx_out, 0.0, fz), PI * 0.5, wall_h, "none")
			for i in 5:
				var pz := lerpf(-fz_out, fz_out, float(i) / 4.0)
				place.pillar(Vector3(sx * (fx_out + 0.06), 0.0, pz), wall_h + 0.2, 0.14, trim_surf, 8)
		for sz: float in [-1.0, 1.0]:
			var n := int((fx_out * 2.0) / fstep)
			for i in n:
				var fx := -fx_out + (float(i) + 0.5) * (fx_out * 2.0 / float(maxi(n, 1)))
				place.prop(fence_id, Vector3(fx, 0.0, sz * fz_out), 0.0, wall_h, "none")
		# Solid camera boundary just inside the outer chainlink fence (NOT in group "clear")
		var cam_cage := StaticBody3D.new()
		cam_cage.name = "YardCamCage"
		cam_cage.collision_layer = 1
		cam_cage.collision_mask = 0
		add_child(cam_cage)
		for sx: float in [-1.0, 1.0]:
			_add_box_col(cam_cage, Vector3(sx * (fx_out + 0.15), wall_h * 0.6, 0.0), Vector3(0.4, wall_h * 1.4, fz_out * 2.0 + 0.8), 0.0)
		for sz: float in [-1.0, 1.0]:
			_add_box_col(cam_cage, Vector3(0.0, wall_h * 0.6, sz * (fz_out + 0.15)), Vector3(fx_out * 2.0 + 0.8, wall_h * 1.4, 0.4), 0.0)
	elif venue_kind == "beach":
		for sx: float in [-1.0, 1.0]:
			for i in 7:
				var fz := lerpf(-side_span, side_span, float(i) / 6.0)
				place.pillar(Vector3(sx * (hw + 0.22), 0.0, fz), board_h + 0.5, 0.18, "log wall *#7d5c3c", 8)


func _add_box_col(body: StaticBody3D, pos: Vector3, sz: Vector3, yaw: float) -> void:
	var c := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = sz
	c.shape = b
	c.position = pos
	c.rotation.y = yaw
	body.add_child(c)


func _build_goals(my_color: Color, opp_color: Color) -> void:
	my_goal_net_mats.clear()
	opp_goal_net_mats.clear()
	_build_one_goal(-1.0, opp_color, opp_goal_net_mats)
	_build_one_goal(1.0, my_color, my_goal_net_mats)


func _build_one_goal(end_sign: float, tint: Color, mat_list: Array[ShaderMaterial]) -> void:
	var gz := end_sign * court_half.y
	var back_z := gz + end_sign * goal_depth
	var post_r := 0.085
	var post_surf := "metal *#eef2f6"
	var accent_surf := "plaster *#" + tint.to_html(false)

	for sx: float in [-1.0, 1.0]:
		var px := sx * goal_half_w
		place.turned(Vector3(px, 0.0, gz), [[post_r * 1.18, 0.0], [post_r, 0.12], [post_r, goal_h]], post_surf, 10, true)
		place.beam(Vector3(px, goal_h - 0.06, gz), Vector3(px, goal_h - 0.22, back_z), 0.09, 0.09, accent_surf, false)
		place.beam(Vector3(px, 0.05, gz), Vector3(px, 0.05, back_z), 0.09, 0.09, accent_surf, false)
		place.beam(Vector3(px, 0.05, back_z), Vector3(px, goal_h - 0.22, back_z), 0.09, 0.09, accent_surf, false)
	place.beam(Vector3(-goal_half_w - post_r, goal_h, gz), Vector3(goal_half_w + post_r, goal_h, gz), post_r * 2.0, post_r * 2.0, post_surf, true)
	place.beam(Vector3(-goal_half_w, goal_h - 0.22, back_z), Vector3(goal_half_w, goal_h - 0.22, back_z), 0.09, 0.09, accent_surf, false)
	place.box(Vector3(0.0, goal_h + 0.12, gz + end_sign * 0.12), Vector3(goal_half_w * 2.0 + 0.34, 0.24, 0.18), accent_surf, 0.0, "b", false)

	var catcher := StaticBody3D.new()
	catcher.name = "GoalNetBody_%s" % ("Opp" if end_sign < 0.0 else "My")
	catcher.collision_layer = 1
	catcher.collision_mask = 0
	var npm := PhysicsMaterial.new()
	npm.bounce = 0.14
	npm.friction = 0.75
	catcher.physics_material_override = npm
	add_child(catcher)

	_add_box_col(catcher, Vector3(0.0, goal_h * 0.5, back_z + end_sign * 0.12), Vector3(goal_half_w * 2.0 + 0.3, goal_h + 0.2, 0.24), 0.0)
	_add_box_col(catcher, Vector3(-goal_half_w - 0.12, goal_h * 0.5, (gz + back_z) * 0.5), Vector3(0.24, goal_h + 0.2, goal_depth + 0.2), 0.0)
	_add_box_col(catcher, Vector3(goal_half_w + 0.12, goal_h * 0.5, (gz + back_z) * 0.5), Vector3(0.24, goal_h + 0.2, goal_depth + 0.2), 0.0)
	_add_box_col(catcher, Vector3(0.0, goal_h + 0.1, (gz + back_z) * 0.5), Vector3(goal_half_w * 2.0 + 0.2, 0.2, goal_depth + 0.2), 0.0)

	if not _seen:
		return

	var nmat := ShaderMaterial.new()
	nmat.shader = NET_SHADER
	nmat.set_shader_parameter("team_tint", tint)
	nmat.set_shader_parameter("cells_per_m", 4.6)
	mat_list.append(nmat)

	var mid_z := (gz + back_z) * 0.5
	_add_net_panel(Vector3(0.0, goal_h * 0.5, back_z), Vector2(goal_half_w * 2.0, goal_h - 0.16), Vector3(0, 0 if end_sign > 0 else PI, 0), nmat)
	_add_net_panel(Vector3(-goal_half_w, goal_h * 0.5, mid_z), Vector2(goal_depth, goal_h - 0.12), Vector3(0, PI * 0.5, 0), nmat)
	_add_net_panel(Vector3(goal_half_w, goal_h * 0.5, mid_z), Vector2(goal_depth, goal_h - 0.12), Vector3(0, -PI * 0.5, 0), nmat)
	_add_net_panel(Vector3(0.0, goal_h - 0.1, mid_z), Vector2(goal_half_w * 2.0, goal_depth), Vector3(PI * 0.5, 0, 0), nmat)


func _add_net_panel(pos: Vector3, sz: Vector2, rot: Vector3, mat: ShaderMaterial) -> void:
	var mi := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = sz
	pm.subdivide_width = 10
	pm.subdivide_depth = 6
	pm.orientation = PlaneMesh.FACE_Z
	mi.mesh = pm
	mi.material_override = mat
	mi.position = pos
	mi.rotation = rot
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)


func trigger_net_ripple(scored_on_opp: bool, hit_pos: Vector3, power := 1.0) -> void:
	if not _seen:
		return
	var list := opp_goal_net_mats if scored_on_opp else my_goal_net_mats
	if scored_on_opp:
		opp_net_age = 0.0
	else:
		my_net_age = 0.0
	for m in list:
		m.set_shader_parameter("hit_pos", hit_pos)
		m.set_shader_parameter("hit_power", clampf(power, 0.5, 2.0))
		m.set_shader_parameter("hit_age", 0.0)


func cheer_spectators() -> void:
	if not _seen:
		return
	for sp in spectators:
		if is_instance_valid(sp):
			Lib.play(sp, "cheer", 0.1, 1.15)


func _process(d: float) -> void:
	if not _seen:
		return
	if opp_net_age < 4.0:
		opp_net_age += d
		for m in opp_goal_net_mats:
			m.set_shader_parameter("hit_age", opp_net_age)
	if my_net_age < 4.0:
		my_net_age += d
		for m in my_goal_net_mats:
			m.set_shader_parameter("hit_age", my_net_age)


func _dress_yard(r: RandomNumberGenerator, _my_color: Color, _opp_color: Color) -> void:
	var hw := court_half.x
	var hl := court_half.y

	for sx: float in [-1.0, 1.0]:
		place.prop("platformer/flag_a_red", Vector3(sx * (hw + 0.38), 0.0, -hl - 0.38), 0.0, 2.2, "none")
		place.prop("platformer/flag_a_blue", Vector3(sx * (hw + 0.38), 0.0, hl + 0.38), PI, 2.2, "none")

	# Street floodlights at 4 corners (with glowing heads & bright lights on evening/night/overcast!)
	var night_lit := light_kind in ["night", "dusk", "sunset", "overcast"]
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			var lpos := Vector3(sx * (hw + 1.6), 0.0, sz * (hl * 0.62))
			var lyaw := atan2(-sx, 0.0)
			place.prop("toonshootergamekit/street_light", lpos, lyaw, 5.6, "none")
			if night_lit:
				var lm := Look.lamp("glow", self, lpos + Vector3(-sx * 0.9, 5.1, 0.0), {"color": Color(1.0, 0.93, 0.78), "power": 6.0 if light_kind == "night" else 3.2, "reach": 24.0})
				flood_lamps.append(lm)

	# Sideline team benches + dugout canopy + crowd barriers (outside the outer chainlink walkway)
	for sx: float in [-1.0, 1.0]:
		var bx := sx * (hw + 3.0)
		var byaw := -PI * 0.5 * sx
		place.prop("city_builder_bits/bench", Vector3(bx, 0.0, -3.8), byaw, 0.65, "none")
		place.prop("city_builder_bits/bench", Vector3(bx, 0.0, 3.8), byaw, 0.65, "none")
		place.prop("toonshootergamekit/fence_long", Vector3(sx * (hw + 2.6), 0.0, -8.2), PI * 0.5, 1.05, "none")
		place.prop("toonshootergamekit/fence_long", Vector3(sx * (hw + 2.6), 0.0, 8.2), PI * 0.5, 1.05, "none")
	place.prop("medieval_hexagon/tent", Vector3(-(hw + 4.4), 0.0, 0.0), PI * 0.5, 3.2, "none")

	# Colorful street tournament banners mounted along the outer chainlink fence
	for sx: float in [-1.0, 1.0]:
		place.prop("dungeon_remastered/banner_patterna_red", Vector3(sx * (hw + 2.15), 0.9, -hl * 0.45), -PI * 0.5 * sx, 2.2, "none")
		place.prop("dungeon_remastered/banner_patterna_blue", Vector3(sx * (hw + 2.15), 0.9, hl * 0.45), -PI * 0.5 * sx, 2.2, "none")

	# Pick 3 apartment building models per seed (fast build time < 2.5s, rich skyline variety!)
	var all_bldgs := [
		"city_builder_bits/building_a", "city_builder_bits/building_b",
		"city_builder_bits/building_c", "city_builder_bits/building_d",
		"city_builder_bits/building_e", "city_builder_bits/building_f",
		"city_builder_bits/building_g", "city_builder_bits/building_h",
	]
	var bldgs: Array[String] = []
	for _k in 3:
		bldgs.append(all_bldgs.pop_at(r.randi() % all_bldgs.size()))
	for sx: float in [-1.0, 1.0]:
		for i in 5:
			var bz := lerpf(-hl - 9.0, hl + 9.0, float(i) / 4.0)
			var bx := sx * (hw + 12.5 + r.randf_range(0.0, 3.0))
			var b_id: String = bldgs[r.randi() % bldgs.size()]
			place.prop(b_id, Vector3(bx, 0.0, bz), -PI * 0.5 * sx, r.randf_range(10.0, 16.0), "none")
	for sz: float in [-1.0, 1.0]:
		for i in 4:
			var bx := lerpf(-hw - 8.0, hw + 8.0, float(i) / 3.0)
			var bz := sz * (hl + 13.5 + r.randf_range(0.0, 3.0))
			var b_id: String = bldgs[r.randi() % bldgs.size()]
			place.prop(b_id, Vector3(bx, 0.0, bz), 0.0 if sz < 0 else PI, r.randf_range(9.5, 15.5), "none")

	# Street trees & urban details outside the fence
	var tree_id: String = ["forest_nature/tree_1_a_color1", "forest_nature/tree_2_a_color1"][r.randi() % 2]
	for i in 10:
		var ang := TAU * float(i) / 10.0 + 0.22
		var tx := cos(ang) * (hw + 6.8)
		var tz := sin(ang) * (hl + 7.2)
		place.prop(tree_id, Vector3(tx, 0.0, tz), r.randf() * TAU, r.randf_range(5.8, 8.6), "none")
	place.prop("city_builder_bits/dumpster", Vector3(hw + 3.6, 0.0, -hl + 1.5), PI * 0.5, 1.4, "none")
	place.prop("city_builder_bits/dumpster", Vector3(-(hw + 3.6), 0.0, hl - 1.5), -PI * 0.5, 1.4, "none")


func _dress_hall(r: RandomNumberGenerator, my_color: Color, opp_color: Color) -> void:
	var hw := court_half.x
	var hl := court_half.y
	# Generous hall dimensions so camera NEVER feels cramped or clips bleachers!
	var hall_w := hw + 7.8
	var hall_l := hl + 7.5
	var hall_h := 9.8

	var wall_s: String = ["plaster *#ddd6c8", "brick *#a86c56", "concrete *#9098a2"][r.randi() % 3]
	var trim_s := "wood *#6c4a30"
	var roof_s := "metal *#3c4450"

	var side_holes := []
	for i in 4:
		side_holes.append({"at": lerpf(5.0, hall_l * 2.0 - 5.0, float(i) / 3.0), "wide": 3.6, "high": 2.8, "sill": 5.2, "arch": true})
	var end_holes := [
		{"at": hall_w * 0.45, "wide": 3.4, "high": 2.6, "sill": 5.4, "arch": true},
		{"at": hall_w * 1.55, "wide": 3.4, "high": 2.6, "sill": 5.4, "arch": true},
	]
	place.wall(Vector3(-hall_w, 0, -hall_l), Vector3(-hall_w, 0, hall_l), hall_h, 0.5, {"right": wall_s, "left": wall_s, "trim": trim_s, "skirt": 1.4}, side_holes)
	place.wall(Vector3(hall_w, 0, hall_l), Vector3(hall_w, 0, -hall_l), hall_h, 0.5, {"right": wall_s, "left": wall_s, "trim": trim_s, "skirt": 1.4}, side_holes)
	place.wall(Vector3(-hall_w, 0, -hall_l), Vector3(hall_w, 0, -hall_l), hall_h, 0.5, {"right": wall_s, "left": wall_s, "trim": trim_s, "skirt": 1.4}, end_holes)
	place.wall(Vector3(hall_w, 0, hall_l), Vector3(-hall_w, 0, hall_l), hall_h, 0.5, {"right": wall_s, "left": wall_s, "trim": trim_s, "skirt": 1.4}, end_holes)

	# Vaulted ceiling & structural rafters
	place.box(Vector3(0, hall_h, 0), Vector3(hall_w * 2.0 + 0.6, 0.4, hall_l * 2.0 + 0.6), roof_s, 0.0, "t", false)
	for i in 5:
		var rz := lerpf(-hall_l + 3.5, hall_l - 3.5, float(i) / 4.0)
		place.beam(Vector3(-hall_w, hall_h - 0.35, rz), Vector3(hall_w, hall_h - 0.35, rz), 0.34, 0.46, trim_s, false)
		place.pillar(Vector3(-hall_w + 0.32, 0.0, rz), hall_h - 0.4, 0.48, trim_s, 0)
		place.pillar(Vector3(hall_w - 0.32, 0.0, rz), hall_h - 0.4, 0.48, trim_s, 0)

	# Bright arena ceiling lamps with visible glowing diffusers!
	var lamp_col := Color(0.96, 0.98, 1.0) if light_kind == "bright" else (Color(0.88, 0.68, 1.0) if light_kind == "neon" else Color(1.0, 0.93, 0.80))
	var glow_mat := place.glow(lamp_col, 2.8)
	for lz: float in [-hl * 0.55, 0.0, hl * 0.55]:
		for lx: float in [-hw * 0.48, hw * 0.48]:
			place.prop("lighting/caged_hanging_light", Vector3(lx, hall_h - 1.5, lz), 0.0, 1.15, "none")
			place.box(Vector3(lx, hall_h - 1.55, lz), Vector3(1.1, 0.14, 0.38), glow_mat, 0.0, "t", false)
		var lm := Look.lamp("glow", self, Vector3(0.0, hall_h - 2.0, lz), {"color": lamp_col, "power": 4.4, "reach": 28.0})
		flood_lamps.append(lm)

	# Mounted stadium scoreboard frames on both end walls above the goals!
	for sz: float in [-1.0, 1.0]:
		var wz := sz * (hall_l - 0.45)
		place.box(Vector3(0.0, 5.2, wz), Vector3(6.4, 2.0, 0.32), "metal *#1c222c", 0.0, "", false)
		place.box(Vector3(-1.6, 5.9, wz - sz * 0.18), Vector3(2.2, 0.32, 0.06), place.glow(my_color.lightened(0.2), 2.0), 0.0, "", false)
		place.box(Vector3(1.6, 5.9, wz - sz * 0.18), Vector3(2.2, 0.32, 0.06), place.glow(opp_color.lightened(0.2), 2.0), 0.0, "", false)

	if light_kind in ["daylight", "evening"]:
		for i in 3:
			var wz := lerpf(-hl * 0.6, hl * 0.6, float(i) / 2.0)
			Look.window(self, Transform3D(Basis(Vector3.UP, -PI * 0.5), Vector3(-hall_w + 0.35, 6.4, wz)), Vector2(3.2, 2.4), {"power": 2.6, "falls": 38.0})

	# Stepped wooden spectator bleachers pushed cleanly back to hw + 3.6 (non-blocking for camera!)
	var seat_s := "wood *#b8824c"
	for sx: float in [-1.0, 1.0]:
		for tier in 3:
			var bx := sx * (hw + 3.6 + tier * 1.05)
			var bh := 0.52 + tier * 0.56
			place.box(Vector3(bx, 0.0, 0.0), Vector3(0.95, bh, hl * 1.48), seat_s, 0.0, "b", false)

	# Hanging banners & dugout benches
	for sx: float in [-1.0, 1.0]:
		for i in 3:
			var bz := lerpf(-hl * 0.65, hl * 0.65, float(i) / 2.0)
			var b_id := "dungeon_remastered/banner_patternb_red" if bz < 0 else "dungeon_remastered/banner_patternb_blue"
			place.prop(b_id, Vector3(sx * (hall_w - 0.45), 3.0, bz), -PI * 0.5 * sx, 2.8, "none")
	place.prop("bench/low_poly_wooden_bench_a596523a", Vector3(-(hw + 1.5), 0.0, -hl * 0.78), PI * 0.5, 0.72, "none")
	place.prop("bench/low_poly_wooden_bench_a596523a", Vector3(hw + 1.5, 0.0, hl * 0.78), -PI * 0.5, 0.72, "none")


func _dress_beach(r: RandomNumberGenerator, _my_color: Color, _opp_color: Color) -> void:
	var hw := court_half.x
	var hl := court_half.y

	# Vast shimmering turquoise ocean stretching to the horizon on +X!
	if _seen:
		var water := MeshInstance3D.new()
		var pm := PlaneMesh.new()
		pm.size = Vector2(220.0, 280.0)
		pm.subdivide_width = 12
		pm.subdivide_depth = 12
		water.mesh = pm
		var wmat := ShaderMaterial.new()
		wmat.shader = preload("res://kit/place_water.gdshader")
		wmat.set_shader_parameter("deep", Color(0.02, 0.22, 0.40))
		wmat.set_shader_parameter("shallow", Color(0.14, 0.66, 0.72))
		wmat.set_shader_parameter("waves", 1.15)
		wmat.set_shader_parameter("flow", Vector2(-0.55, 0.15))
		water.material_override = wmat
		water.position = Vector3(hw + 118.0, -0.35, 0.0)
		water.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(water)
		# Deep seabed beneath ocean
		place.box(Vector3(hw + 118.0, -2.5, 0.0), Vector3(220.0, 0.3, 280.0), "sand *#bfa06a", 0.0, "b", false)
		# Gentle sandy shoreline strip
		place.box(Vector3(hw + 7.5, -0.46, 0.0), Vector3(12.0, 0.42, hl * 2.0 + 130.0), "sand *#e6c486", 0.0, "b", false)

	for sx: float in [-1.0, 1.0]:
		place.prop("mini_game_variety/flag_teamred", Vector3(sx * (hw + 0.38), 0.0, -hl - 0.38), 0.0, 2.2, "none")
		place.prop("mini_game_variety/flag_teamblue", Vector3(sx * (hw + 0.38), 0.0, hl + 0.38), PI, 2.2, "none")

	# Lush palm grove framing landward side and both ends (sturdy thick-trunked palms!)
	var all_palms := [
		"palm_tree/low_poly_palm_tree_58f44820",
		"palm_tree/palm_tree_b9922dd1",
		"ultimate_stylized_nature/palmtree_1",
		"ultimate_stylized_nature/palmtree_3",
	]
	var p0: String = all_palms.pop_at(r.randi() % all_palms.size())
	var p1: String = all_palms.pop_at(r.randi() % all_palms.size())
	var palms := [p0, p1]
	for i in 7:
		var pz := lerpf(-hl - 10.0, hl + 10.0, float(i) / 6.0)
		place.prop(palms[i % 2], Vector3(-(hw + 5.2 + r.randf_range(0.0, 4.5)), 0.0, pz), r.randf() * TAU, r.randf_range(6.8, 10.2), "none")
		if i % 2 == 0:
			place.prop(palms[(i + 1) % 2], Vector3(-(hw + 11.5 + r.randf_range(0.0, 4.0)), 0.0, pz + 2.0), r.randf() * TAU, r.randf_range(7.5, 11.0), "none")
	for sz: float in [-1.0, 1.0]:
		for i in 4:
			var px := lerpf(-hw - 6.0, hw + 5.0, float(i) / 3.0)
			place.prop(palms[(i + 1) % 2], Vector3(px, 0.0, sz * (hl + 6.5 + r.randf_range(0.0, 3.0))), r.randf() * TAU, r.randf_range(6.5, 9.5), "none")

	# Coastal boulders framing the beach headlands
	for sz: float in [-1.0, 1.0]:
		place.prop(["rock"], Vector3(-(hw + 9.0), -0.1, sz * (hl + 9.0)), r.randf() * TAU, 3.4, "none")
		place.prop(["rock"], Vector3(hw + 6.5, -0.25, sz * (hl + 10.5)), r.randf() * TAU, 2.8, "none")

	# Beach parasols, wooden benches, team dugout canopy, shoreline boats
	var umb_id: String = ["umbrella/umbrella_c34682ee", "umbrella/stylized_umbrella_0f5bf2fa"][r.randi() % 2]
	for i in 4:
		var uz := lerpf(-hl * 0.72, hl * 0.72, float(i) / 3.0)
		place.prop(umb_id, Vector3(-(hw + 3.2), 0.0, uz), r.randf() * TAU, 2.5, "none")
		place.prop("fantasy_props_megakit/bench", Vector3(-(hw + 2.2), 0.0, uz), PI * 0.5, 0.58, "none")
	place.prop("medieval_hexagon/tent", Vector3(-(hw + 5.0), 0.0, 0.0), PI * 0.5, 3.3, "none")

	var boat_id: String = ["boat/small_wooden_boat_b6d5e398", "boat/fishing_boat_743fb848"][r.randi() % 2]
	place.prop(boat_id, Vector3(hw + 6.4, -0.16, -hl * 0.55), 0.45, 1.25, "none")
	place.prop(boat_id, Vector3(hw + 7.4, -0.22, hl * 0.48), -0.35, 1.35, "none")

	var warm_lit := light_kind in ["sunset", "dusk"]
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			var tpos := Vector3(sx * (hw + 1.3), 0.0, sz * (hl * 0.55))
			place.lamp_post(tpos, 2.9, Color(1.0, 0.78, 0.45), false)
			if warm_lit:
				var lm := Look.lamp("glow", self, tpos + Vector3(0, 2.7, 0), {"color": Color(1.0, 0.78, 0.42), "power": 4.6, "reach": 20.0})
				flood_lamps.append(lm)


func _build_trophy_plinth(vr: RandomNumberGenerator) -> void:
	trophy_group = Node3D.new()
	trophy_group.name = "ChampionshipTrophy"
	trophy_group.position = Vector3(-(court_half.x + 1.65), 0.0, 0.0)
	trophy_group.visible = false
	add_child(trophy_group)

	if not _seen:
		return

	var ped := MeshInstance3D.new()
	var pm := CylinderMesh.new()
	pm.top_radius = 0.46
	pm.bottom_radius = 0.58
	pm.height = 1.05
	pm.radial_segments = 16
	ped.mesh = pm
	ped.position.y = 0.525
	ped.material_override = Lib.surface("stone wall", vr, 1.5)
	trophy_group.add_child(ped)

	var cup_id: String = ["trophy/trophy_52b72b15", "trophy/trophy_7d7eb00d", "trophy/trophy_2e32184e"][vr.randi() % 3]
	var cup := Lib.make(cup_id, 0.95)
	cup.position.y = 1.05
	trophy_group.add_child(cup)

	Look.beacon(trophy_group, Color(1.0, 0.85, 0.22))


func _spawn_spectators(vr: RandomNumberGenerator) -> void:
	spectators.clear()
	if not _seen:
		return
	var hw := court_half.x
	var hl := court_half.y
	# Reuse the exact 2 lightweight casual models already loaded for players (0.1ms each, 0 extra MB!)
	var models := [
		"ultimatemodularcharacters/casual_character",
		"ultimatemodularwomen/animated_woman",
	]
	var spots := [
		[Vector3(-(hw + 2.0), 0.0, -hl * 0.42), -PI * 0.5],
		[Vector3(-(hw + 2.0), 0.0, hl * 0.42), -PI * 0.5],
		[Vector3(hw + 2.2, 0.0, -hl * 0.35), PI * 0.5],
		[Vector3(hw + 2.2, 0.0, hl * 0.35), PI * 0.5],
	]
	if venue_kind == "hall":
		spots = [
			[Vector3(-(hw + 3.6), 0.52, -hl * 0.35), -PI * 0.5],
			[Vector3(-(hw + 4.65), 1.08, hl * 0.28), -PI * 0.5],
			[Vector3(hw + 3.6, 0.52, -hl * 0.25), PI * 0.5],
			[Vector3(hw + 4.65, 1.08, hl * 0.38), PI * 0.5],
		]
	elif venue_kind == "beach":
		spots = [
			[Vector3(-(hw + 2.1), 0.0, -hl * 0.50), -PI * 0.5],
			[Vector3(-(hw + 2.1), 0.0, -hl * 0.10), -PI * 0.5],
			[Vector3(-(hw + 2.1), 0.0, hl * 0.30), -PI * 0.5],
			[Vector3(-(hw + 2.1), 0.0, hl * 0.62), -PI * 0.5],
		]
	for sp_data: Array in spots:
		var m_id: String = models[vr.randi() % models.size()]
		var n := Lib.make(m_id, 1.68)
		n.position = sp_data[0]
		n.rotation.y = sp_data[1]
		add_child(n)
		Lib.play(n, "idle", 0.0, 0.9)
		spectators.append(n)


func set_final_presentation(is_final: bool) -> void:
	if is_instance_valid(trophy_group):
		trophy_group.visible = is_final
	for lm in flood_lamps:
		if is_instance_valid(lm) and "power" in lm:
			lm.power = 1.35 if is_final else 1.0


func _build_spots_and_roads() -> void:
	var xs := [-court_half.x * 0.68, 0.0, court_half.x * 0.68]
	var zs := [-court_half.y * 0.78, -court_half.y * 0.38, 0.0, court_half.y * 0.38, court_half.y * 0.78]
	for iz in zs.size():
		for ix in xs.size():
			var sname := "p_%d_%d" % [ix, iz]
			place.spot(sname, Vector3(xs[ix], 0.0, zs[iz]), 2.6)
	for iz in zs.size():
		for ix in xs.size():
			var a := "p_%d_%d" % [ix, iz]
			if ix + 1 < xs.size():
				place.road(a, "p_%d_%d" % [ix + 1, iz], "walk")
			if iz + 1 < zs.size():
				place.road(a, "p_%d_%d" % [ix, iz + 1], "walk")
			if ix + 1 < xs.size() and iz + 1 < zs.size():
				place.road(a, "p_%d_%d" % [ix + 1, iz + 1], "walk")
			if ix > 0 and iz + 1 < zs.size():
				place.road(a, "p_%d_%d" % [ix - 1, iz + 1], "walk")


func _spawn_loose_props(_r: RandomNumberGenerator) -> void:
	loose_props.clear()
	bottles.clear()
	var hw := court_half.x
	var hl := court_half.y

	var cone_models := ["platformer/cone", "platformer/cone_red"]
	var cone_spots := [
		Vector3(-goal_half_w - 0.65, 0.02, -hl + 0.55),
		Vector3(goal_half_w + 0.65, 0.02, -hl + 0.55),
		Vector3(-goal_half_w - 0.65, 0.02, hl - 0.55),
		Vector3(goal_half_w + 0.65, 0.02, hl - 0.55),
	]
	for i in cone_spots.size():
		var rb := _make_loose_rb("Cone_%d" % i, cone_models[i % cone_models.size()], 0.48, 0.35, Vector3(0.32, 0.48, 0.32), cone_spots[i])
		loose_props.append({"body": rb, "home": cone_spots[i], "kind": "cone"})

	var bottle_spots := [
		Vector3(-hw + 0.65, 0.02, -hl * 0.28),
		Vector3(hw - 0.65, 0.02, -hl * 0.28),
		Vector3(-hw + 0.65, 0.02, hl * 0.28),
		Vector3(hw - 0.65, 0.02, hl * 0.28),
	]
	for i in bottle_spots.size():
		var rb := _make_loose_rb("Bottle_%d" % i, "survival/waterbottle_1", 0.42, 0.28, Vector3(0.22, 0.42, 0.22), bottle_spots[i])
		loose_props.append({"body": rb, "home": bottle_spots[i], "kind": "bottle"})
		bottles.append({"body": rb, "home": bottle_spots[i], "active": true, "respawn": 0.0})
		Yard.thing(rb, "water bottle", {"good": true, "size": Vector3(0.26, 0.45, 0.26)})


func _make_loose_rb(n: String, model_id: String, tall: float, mass_kg: float, box_sz: Vector3, pos: Vector3) -> RigidBody3D:
	var rb := RigidBody3D.new()
	rb.name = n
	rb.collision_layer = 8
	rb.collision_mask = 1 | 8
	rb.mass = mass_kg
	rb.linear_damp = 0.65
	rb.angular_damp = 0.85
	var pm := PhysicsMaterial.new()
	pm.bounce = 0.35
	pm.friction = 0.6
	rb.physics_material_override = pm

	var c := CollisionShape3D.new()
	var sh := BoxShape3D.new()
	sh.size = box_sz
	c.shape = sh
	c.position.y = box_sz.y * 0.5
	rb.add_child(c)

	if _seen:
		var vis := Lib.make(model_id, tall)
		rb.add_child(vis)

	rb.position = pos
	add_child(rb)
	return rb


func reset_props_for_match() -> void:
	for b: Dictionary in bottles:
		b.active = true
		b.respawn = 0.0
		if is_instance_valid(b.body):
			b.body.visible = true
			b.body.global_position = b.home
			b.body.linear_velocity = Vector3.ZERO
			b.body.angular_velocity = Vector3.ZERO
			b.body.rotation = Vector3.ZERO
			b.body.reset_physics_interpolation()
