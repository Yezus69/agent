extends RefCounted

const Make := preload("res://kit/items_make.gd")
const Look := preload("res://kit/look.gd")


## Grounded platform deck with beveled contrasting trim, corner bollards, and descending support piers.
static func deck(place, at: Vector3, size: Vector3, realm: Dictionary, kill_y: float, floor_s := "", pier := true, yaw := 0.0) -> void:
	var fs: String = floor_s if floor_s != "" else realm.floor
	var h := maxf(0.45, size.y)
	place.box(at - Vector3(0, h, 0), Vector3(size.x, h, size.z), fs, yaw)
	if place.seen:
		var lip := minf(0.16, h * 0.38)
		place.box(at - Vector3(0, lip + 0.02, 0), Vector3(size.x + 0.18, lip, size.z + 0.18), realm.trim, yaw, "t", false)
		place.box(at - Vector3(0, h + 0.22, 0), Vector3(size.x * 0.86, 0.22, size.z * 0.86), realm.wall, yaw, "t", false)
		# Crisp architectural corner bollards on medium/large decks (non-solid visual detail)
		if size.x >= 4.2 and size.z >= 4.2 and pier:
			var bx := size.x * 0.5 - 0.22
			var bz := size.z * 0.5 - 0.22
			for sx in [-1.0, 1.0]:
				for sz in [-1.0, 1.0]:
					var off := Vector3(sx * bx, 0.0, sz * bz).rotated(Vector3.UP, yaw)
					place.box(at + off, Vector3(0.32, 0.42, 0.32), realm.pillar, yaw, "b", false)
	if pier and place.seen:
		var drop := maxf(2.0, at.y - h - (kill_y - 6.0))
		var pw := clampf(minf(size.x, size.z) * 0.34, 0.6, 2.2)
		if size.x > 6.5 or size.z > 6.5:
			var dx := size.x * 0.32
			var dz := size.z * 0.32
			for sx in [-1.0, 1.0]:
				for sz in [-1.0, 1.0]:
					var off := Vector3(sx * dx, -h - drop, sz * dz).rotated(Vector3.UP, yaw)
					place.box(at + off, Vector3(pw * 0.72, drop, pw * 0.72), realm.pillar, yaw, "tb", false)
		else:
			place.box(at - Vector3(0, h + drop, 0), Vector3(pw, drop, pw), realm.pillar, yaw, "tb", false)


## Flanking start pillars set wide & clear of the camera orbit (visual only, identical collision headless vs drawn).
static func frame_start(place, at: Vector3, wide: float, realm: Dictionary, _r: RandomNumberGenerator, lamp_spots: Array) -> void:
	if not place.seen:
		return
	var sx_dist := maxf(2.6, wide * 0.52)
	for sx in [-1.0, 1.0]:
		var bp := at + Vector3(sx * sx_dist, 0.0, 1.5)
		place.box(bp, Vector3(0.76, 0.32, 0.76), realm.trim, 0.0, "b", false)
		place.box(bp + Vector3(0, 0.32, 0), Vector3(0.52, 2.25, 0.52), realm.pillar, 0.0, "tb", false)
		place.box(bp + Vector3(0, 2.57, 0), Vector3(0.76, 0.24, 0.76), realm.trim, 0.0, "", false)
	if realm.is_night:
		lamp_spots.append([at + Vector3(-sx_dist, 0.0, 0.5), realm.lamp_kind, 1.6])
		lamp_spots.append([at + Vector3(sx_dist, 0.0, 0.5), realm.lamp_kind, 1.6])


## Sweeping horizon vista below and flanking landmarks/trees/cliffs around the stretch.
static func dress_vista(place, realm: Dictionary, r: RandomNumberGenerator, mid: Vector3, span_z: float, kill_y: float, water_below := false) -> void:
	if not place.seen:
		return
	var floor_y := kill_y - 5.5
	var wide := 130.0
	var deep := maxf(130.0, span_z + 90.0)
	if water_below:
		var m := MeshInstance3D.new()
		var pm := PlaneMesh.new()
		pm.size = Vector2(wide, deep)
		pm.subdivide_width = 12
		pm.subdivide_depth = 12
		m.mesh = pm
		var sh := ShaderMaterial.new()
		sh.shader = preload("res://kit/place_water.gdshader")
		sh.set_shader_parameter("shallow", realm.water_color.lightened(0.22))
		sh.set_shader_parameter("deep", realm.water_color.darkened(0.45))
		m.material_override = sh
		m.position = place.frame * Vector3(mid.x, floor_y + 1.2, mid.z)
		place.add_child(m)
		place.box(Vector3(mid.x, floor_y - 3.0, mid.z), Vector3(wide, 2.0, deep), realm.vista_floor, 0.0, "blrfk", false)
	else:
		place.box(Vector3(mid.x, floor_y - 2.0, mid.z), Vector3(wide, 2.0, deep), realm.vista_floor, 0.0, "blrfk", false)

	var landmarks: Array = realm.landmarks
	var trees: Array = realm.trees
	var pillars: Array = realm.pillars
	for i in 8:
		var side := -1.0 if i % 2 == 0 else 1.0
		var z := mid.z + lerpf(14.0, -span_z * 0.62 - 18.0, float(i) / 7.0) + r.randf_range(-3.0, 3.0)
		var x := mid.x + side * r.randf_range(16.0, 32.0)
		var h_top := mid.y + r.randf_range(-2.5, 5.0)
		var mound_h := maxf(3.0, h_top - floor_y)
		var mw := r.randf_range(7.0, 12.5)
		var md := r.randf_range(7.0, 12.5)
		var myaw := r.randf_range(0.0, TAU)
		# Stepped two-tier cliff/mesa silhouette so background hills feel grounded and sculptural
		place.box(Vector3(x, floor_y, z), Vector3(mw * 1.42, mound_h * 0.48, md * 1.42), realm.pillar, myaw + 0.2, "b", false)
		place.box(Vector3(x, floor_y + mound_h * 0.45, z), Vector3(mw, mound_h * 0.55, md), realm.wall, myaw, "b", false)
		place.box(Vector3(x, floor_y + mound_h - 0.35, z), Vector3(mw + 0.4, 0.4, md + 0.4), realm.vista_floor, myaw, "b", false)
		var top_p := Vector3(x, floor_y + mound_h, z)
		if i % 3 == 0 and landmarks.size() > 0:
			var lm: String = landmarks[r.randi() % landmarks.size()]
			place.prop(lm, top_p, r.randf() * TAU, r.randf_range(8.5, 13.0), "none")
		elif trees.size() > 0:
			for k in 2:
				var t_id: String = trees[r.randi() % trees.size()]
				var toff := Vector3(r.randf_range(-mw * 0.28, mw * 0.28), 0.0, r.randf_range(-md * 0.28, md * 0.28))
				place.prop(t_id, top_p + toff, r.randf() * TAU, r.randf_range(4.8, 8.2), "none")
		if pillars.size() > 0 and i % 4 == 1:
			var p_id: String = pillars[r.randi() % pillars.size()]
			place.prop(p_id, top_p + Vector3(-side * mw * 0.3, 0.0, 0.0), r.randf() * TAU, r.randf_range(3.2, 4.8), "none")

	for j in 4:
		var bx := mid.x + lerpf(-30.0, 30.0, float(j) / 3.0) + r.randf_range(-3.0, 3.0)
		var bz := mid.z - span_z * 0.5 - r.randf_range(22.0, 38.0)
		var bh := maxf(8.0, (mid.y + r.randf_range(4.0, 12.0)) - floor_y)
		place.box(Vector3(bx, floor_y, bz), Vector3(r.randf_range(9.0, 15.0), bh, r.randf_range(9.0, 14.0)), realm.wall, r.randf() * TAU, "b", false)
		if landmarks.size() > 0 and j in [1, 2]:
			var lm2: String = landmarks[r.randi() % landmarks.size()]
			place.prop(lm2, Vector3(bx, floor_y + bh, bz), r.randf() * TAU, r.randf_range(10.0, 14.5), "none")


## Adds bright warm lamps along the main route in night realms so walls, ladders, and leaps stay crisp and readable.
static func night_lamps(lamp_spots: Array, points: Array, realm: Dictionary, side_off := 2.0) -> void:
	if not realm.is_night:
		return
	for i in points.size():
		if i % 2 == 0 or i == points.size() - 1:
			var p: Vector3 = points[i]
			var s := -1.0 if i % 4 == 0 else 1.0
			lamp_spots.append([p + Vector3(s * side_off, 0.1, 0.0), realm.lamp_kind, 1.35])
