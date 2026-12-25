extends RefCounted
## Procedural multi-level restaurant & kitchen builder: 4 architectural floor plans x mirror x 4 themes.
## Builds floors, walls, ceilings/beams, stairs, mezzanine/cellar/loft, alleys, stations, loose RigidBody3D props,
## lamps, dining decor, and a dense obstacle-free Yard.spot / Yard.road graph for the teacher.

const Place := preload("res://kit/place.gd")
const Look := preload("res://kit/look.gd")
const Items := preload("res://play/orders_up/kitchen_items.gd")
const Actors := preload("res://play/orders_up/actors.gd")

const TABLE_COLORS := [Color("d9483b"), Color("387cd9"), Color("3da852"), Color("e8a620")]
const DINER_MODELS := [
	"ultimate_animated_characters/casual_male",
	"ultimate_animated_characters/casual_female",
	"ultimate_animated_characters/casual2_male",
	"ultimate_animated_characters/casual2_female",
	"ultimate_animated_characters/casual3_male",
	"ultimate_animated_characters/casual3_female",
	"ultimate_animated_characters/suit_male",
	"ultimate_animated_characters/suit_female",
]

var game: Node
var place: Node3D
var r: RandomNumberGenerator
var theme: Dictionary
var plan_id := 0
var mx := 1.0  # +1 or -1 for mirror flip
var seen := DisplayServer.get_name() != "headless"


func build(g: Node, rng: RandomNumberGenerator, theme_dict: Dictionary) -> Dictionary:
	game = g
	r = rng
	theme = theme_dict
	plan_id = r.randi() % 4
	mx = -1.0 if r.randf() < 0.5 else 1.0

	place = Place.new()
	game.add_child(place)
	place.start(r, {"style": theme.style, "theme": ["restaurant", "kitchen"]})

	var info := {
		"plan_id": plan_id,
		"plan_name": ["Split Galley & Mezzanine", "Open U-Kitchen & Wine Cellar", "Twin Wings & Sliding Pass", "Corner Line & Supply Loft"][plan_id],
		"start": Vector3.ZERO,
		"colleague_home": Vector3.ZERO,
		"kitchen_center": Vector3.ZERO,
		"rat_holes": [],
		"lamps": [],
		"emergency_lamps": [],
		"aisle_points": [],
		"rooms_aabb": [],
		"floor_zones": [],  # [{rect: Rect2, y: float}] for floor_height_at()
	}

	match plan_id:
		0: _build_plan_galley_mezzanine(info)
		1: _build_plan_u_cellar(info)
		2: _build_plan_twin_wings(info)
		_: _build_plan_corner_loft(info)

	_add_exterior_street()
	place.done()
	return info


## Helper: X-mirror position
func _p(x: float, y: float, z: float) -> Vector3:
	return Vector3(x * mx, y, z)


func _yaw(a: float) -> float:
	return a * mx


func _add_station(kind: String, pos: Vector3, yaw: float, opts := {}) -> Node3D:
	var st := Items.Station.new()
	game.add_child(st)
	st.setup(game, kind, pos, yaw, opts)
	game.stations.append(st)
	return st


func _add_swing_door(pos: Vector3, yaw: float, wide := 1.8, high := 2.4) -> void:
	var d := Items.SwingDoor.new()
	game.add_child(d)
	d.setup(pos, yaw, wide, high)


var _exact_cache := {}

func _prop(model_id: String, pos: Vector3, yaw := 0.0, tall := 0.0, how := "none") -> void:
	if not seen and how == "none":
		return
	if not _exact_cache.has(model_id):
		var found := Lib.find(model_id)
		_exact_cache[model_id] = found[0] if not found.is_empty() else model_id
	place.prop(_exact_cache[model_id], pos, yaw, tall, how)


func _add_table(idx: int, pos: Vector3, yaw: float, is_critic: bool) -> Node3D:
	var col: Color = TABLE_COLORS[3] if is_critic else TABLE_COLORS[idx % 3]
	# Batch exact properly-sized dining table (~1.16m diameter) + menu into Place MultiMesh!
	if seen:
		_prop(theme.table, pos, yaw, 0.78, "none")
		_prop("restaurant_bits/menu", pos + Vector3(-0.30, 0.78, -0.18).rotated(Vector3.UP, yaw), yaw + 0.35, 0.24, "none")
	var st := _add_station("table", pos, yaw, {"table_id": idx, "critic": is_critic, "color": col, "batched": true})
	# Chairs & seated Diner / Critic tucked neatly outside the 0.58m table rim (zero clipping, -z serving front open!)
	var chair_off := Vector3(0.0, 0.0, 0.96).rotated(Vector3.UP, yaw)
	var chair_off2 := Vector3(0.96, 0.0, 0.0).rotated(Vector3.UP, yaw)
	_prop(theme.chair, pos + chair_off, yaw, 0.92, "none")
	_prop(theme.chair, pos + chair_off2, yaw + PI * 0.5, 0.92, "none")
	var diner := Actors.DinerActor.new()
	game.add_child(diner)
	var m_id: String = ("ultimate_animated_characters/oldclassy_male" if r.randf() < 0.5 else "ultimate_animated_characters/oldclassy_female") if is_critic else DINER_MODELS[(idx * 2 + r.randi()) % DINER_MODELS.size()]
	diner.setup(pos + chair_off, yaw, m_id, is_critic)
	st.diner_actor = diner
	game.diners.append(diner)
	if seen:
		place.rug(pos + Vector3(0, 0.01, 0), Vector2(2.6, 2.4), col.darkened(0.45), yaw)
	return st


func _add_loose_prop(model_id: String, pos: Vector3, tall: float, mass_kg := 8.0) -> void:
	var rb := RigidBody3D.new()
	rb.position = pos
	rb.collision_layer = 8
	rb.collision_mask = 1 | 2 | 4 | 8
	rb.mass = mass_kg
	rb.linear_damp = 1.2
	rb.angular_damp = 2.0
	var m := Lib.make(model_id, tall)
	var sz := Lib.size(m).max(Vector3(0.28, 0.28, 0.28))
	var col := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = sz * 0.92
	col.shape = box
	col.position.y = sz.y * 0.5
	rb.add_child(col)
	if seen:
		rb.add_child(m)
	else:
		m.free()
	game.add_child(rb)


func _add_lamp(info: Dictionary, pos: Vector3, col: Color, power := 2.4, reach := 12.0, emergency := false) -> void:
	if not seen:
		return
	var l = Look.lamp("ceiling" if not emergency else "glow", game, pos, {"color": col, "power": power, "reach": reach})
	if l:
		if emergency:
			l.on = false
			info.emergency_lamps.append(l)
		else:
			info.lamps.append(l)


func _add_wall_shell(x0: float, x1: float, z0: float, z1: float, y0: float, high: float, inner_s: String, outer_s: String, trim_s: String, gaps := {}, skip := []) -> void:
	# Gaps & skip keys in UNMIRRORED coordinates: "n" (z0), "s" (z1), "w" (x0), "e" (x1)
	var ax0 := minf(x0 * mx, x1 * mx)
	var ax1 := maxf(x0 * mx, x1 * mx)
	var look_in := {"right": inner_s, "left": outer_s, "trim": trim_s, "skirt": 0.16}
	var look_out := {"right": outer_s, "left": inner_s, "trim": trim_s, "skirt": 0.16}
	# North wall (z = z0), from ax0 -> ax1: right side is +Z (inside!)
	if not ("n" in skip):
		place.wall(Vector3(ax0, y0, z0), Vector3(ax1, y0, z0), high, 0.34, look_in, _holes_x(ax0, gaps.get("n", [])))
	# South wall (z = z1), from ax0 -> ax1: left side is -Z (inside!)
	if not ("s" in skip):
		place.wall(Vector3(ax0, y0, z1), Vector3(ax1, y0, z1), high, 0.34, look_out, _holes_x(ax0, gaps.get("s", [])))
	# West wall (x = ax0), from z0 -> z1: left side is +X (inside!)
	var w_key := "e" if mx < 0 else "w"
	var e_key := "w" if mx < 0 else "e"
	if not (w_key in skip):
		place.wall(Vector3(ax0, y0, z0), Vector3(ax0, y0, z1), high, 0.34, look_out, _holes_z(z0, gaps.get(w_key, [])))
	# East wall (x = ax1), from z0 -> z1: right side is -X (inside!)
	if not (e_key in skip):
		place.wall(Vector3(ax1, y0, z0), Vector3(ax1, y0, z1), high, 0.34, look_in, _holes_z(z0, gaps.get(e_key, [])))


func _holes_x(ax0: float, list: Array) -> Array:
	var out := []
	for h in list:
		var d: Dictionary = h.duplicate()
		d["at"] = absf(h.at_world * mx - ax0)
		d.erase("at_world")
		out.append(d)
	return out


func _holes_z(z0: float, list: Array) -> Array:
	var out := []
	for h in list:
		var d: Dictionary = h.duplicate()
		d["at"] = absf(h.at_world - z0)
		d.erase("at_world")
		out.append(d)
	return out


func _add_ceiling_beams(x0: float, x1: float, z0: float, z1: float, y: float) -> void:
	if not seen:
		return
	var ax0 := minf(x0 * mx, x1 * mx)
	var ax1 := maxf(x0 * mx, x1 * mx)
	# Perimeter crown-molding cornice around the upper walls (keeps overhead camera view 100% unobstructed!)
	place.beam(Vector3(ax0, y, z0 + 0.16), Vector3(ax1, y, z0 + 0.16), 0.24, 0.24, theme.wall_trim, false)
	place.beam(Vector3(ax0, y, z1 - 0.16), Vector3(ax1, y, z1 - 0.16), 0.24, 0.24, theme.wall_trim, false)
	place.beam(Vector3(ax0 + 0.16, y, z0), Vector3(ax0 + 0.16, y, z1), 0.24, 0.24, theme.wall_trim, false)
	place.beam(Vector3(ax1 - 0.16, y, z0), Vector3(ax1 - 0.16, y, z1), 0.24, 0.24, theme.wall_trim, false)


func _add_exterior_street() -> void:
	if not seen:
		return
	# Crisp cobblestone courtyard & street outside the restaurant (purely visual: zero collision so drawn == headless!)
	place.box(Vector3(0.0, -0.58, 0.0), Vector3(68.0, 0.16, 68.0), theme.floor_alley, 0.0, "blrfk", false)
	# Sidewalk curb & brick garden planter wall outside south windows
	place.box(Vector3(0.0, -0.44, 11.4), Vector3(34.0, 0.14, 3.2), "stone tiles #88847c", 0.0, "b", false)
	place.box(Vector3(0.0, -0.30, 15.8), Vector3(36.0, 1.35, 0.55), theme.wall_outside, 0.0, "b", false)
	# Warm non-colliding street lamps + real potted street shrubs outside south windows
	for x in [-9.0, -2.5, 4.0, 10.5]:
		var lp := Vector3(x * mx, -0.32, 12.0)
		place.turned(lp, [[0.16, 0.0], [0.14, 0.25], [0.06, 0.35], [0.05, 3.2]], "metal", 8, false)
		place.turned(lp + Vector3(0, 3.2, 0), [[0.05, 0.0], [0.17, 0.06], [0.2, 0.36]], place.glow(Color("ffc880"), 2.6), 6, false, false)
		place.turned(lp + Vector3(0, 3.56, 0), [[0.26, 0.0], [0.03, 0.22]], "metal", 6, false)
		_prop("ultimatehomeinterior/houseplant_1", Vector3((x + 2.2) * mx, -0.32, 13.8), 0.0, 1.35, "none")


func _add_kitchen_wall_decor(origin: Vector3, step_v: Vector3, count: int, yaw: float) -> void:
	if not seen:
		return
	for i in count:
		var pos := origin + step_v * float(i)
		_prop("restaurant_bits/kitchencabinet", pos + Vector3(0, 2.15, 0), yaw, 0.85, "none")


func _decorate_dining(x0: float, x1: float, z0: float, z1: float, y: float) -> void:
	if not seen:
		return
	var ax0 := minf(x0 * mx, x1 * mx)
	var ax1 := maxf(x0 * mx, x1 * mx)
	# Warm wooden threshold strip dividing kitchen tiles and dining parquet
	place.box(Vector3((ax0 + ax1) * 0.5, y + 0.005, z0 - 0.15), Vector3(ax1 - ax0, 0.03, 0.24), theme.wall_trim, 0.0, "b", false)
	# Dado / wainscoting trim bar along south dining wall
	place.beam(Vector3(ax0 + 0.2, y + 1.05, z1 + 0.1), Vector3(ax1 - 0.2, y + 1.05, z1 + 0.1), 0.10, 0.12, theme.wall_trim, false)
	# Corner real potted plants + standing dining lamp + framed art on dining wall!
	for corner in [Vector2(x0 + 0.75, z1 - 0.75), Vector2(x1 - 0.75, z1 - 0.75)]:
		_prop("ultimatehomeinterior/houseplant_1", _p(corner.x, y, corner.y), 0.4, 1.25, "none")
	_prop("furniture_bits/lamp_standing", _p(x0 + 0.85, y, z0 + 0.85), 0.0, 1.65, "none")
	_prop("furniture_bits/pictureframe_large_a", _p((x0 + x1) * 0.5, y + 1.85, z1 + 0.16), 0.0, 0.85, "none")
	_prop("electronics_appliances/cashregister_01", _p(x0 + 1.6, y, z0 + 0.9), _yaw(0.3), 0.52, "none")


func _add_hood(pos: Vector3, yaw: float) -> void:
	if seen:
		_prop("restaurant_bits/extractorhood", pos + Vector3(0, 2.55, 0), yaw, 0.95, "none")


func _add_crates_line(origin: Vector3, step_v: Vector3, yaw: float) -> void:
	var list: Array = theme.crates
	for i in list.size():
		var pos := origin + step_v * float(i)
		# Batch butcher-block crate base cleanly into Place's chunked world mesh!
		place.box(pos, Vector3(1.34, 0.62, 1.12), theme.wall_trim, yaw, "b", false)
		_add_station("crate", pos, yaw, {"ing": list[i], "batched": true})
	_add_kitchen_wall_decor(origin + Vector3(0, 0, -0.58), step_v * 1.9, mini(3, list.size() / 2), yaw)


func _spot(name_: String, pos: Vector3, rad := 1.4) -> void:
	place.spot(name_, pos, rad)


func _road(a: String, b: String, how := "walk") -> void:
	place.road(a, b, how)


# ===================================================================================================
# PLAN 0: SPLIT GALLEY + RAISED VIP MEZZANINE + WEST WALK-IN PANTRY & ALLEY
# ===================================================================================================
func _build_plan_galley_mezzanine(info: Dictionary) -> void:
	var h := 5.6
	# Floors (strictly non-overlapping slabs -> zero Z-fighting!)
	place.box(_p(0.0, -0.4, -3.5), Vector3(16.0, 0.4, 8.2), theme.floor_kitchen)
	place.box(_p(0.0, -0.4, 4.7), Vector3(16.0, 0.4, 8.2), theme.floor_dining)
	place.box(_p(-10.8, -0.4, -3.5), Vector3(5.6, 0.4, 8.2), theme.floor_pantry)
	place.box(_p(-10.8, -0.4, 4.0), Vector3(5.6, 0.4, 6.8), theme.floor_alley)
	# Raised VIP Mezzanine Floor (+2.0 m) on East side!
	place.box(_p(10.8, 1.65, 1.5), Vector3(5.6, 0.35, 10.6), theme.floor_dining)
	place.box(_p(10.8, -0.4, 1.5), Vector3(5.6, 0.4, 10.6), theme.floor_pantry)
	info.floor_zones = [
		{"rect": Rect2(minf(8.0 * mx, 13.6 * mx), -3.8, 5.6, 10.6), "y": 2.0},
	]

	# Main shell walls (with tall vaulted open bays to Pantry, Mezzanine, and South windows)
	_add_wall_shell(-8.0, 8.0, -7.5, 8.6, 0.0, h, theme.wall_kitchen, theme.wall_outside, theme.wall_trim, {
		"w": [{"at_world": -3.4, "wide": 2.6, "high": 2.8}],
		"e": [{"at_world": 6.2, "wide": 2.8, "high": 5.2}, {"at_world": 0.8, "wide": 7.6, "high": 3.4, "sill": 2.0}],
		"s": [{"at_world": -3.8, "wide": 3.0, "high": 1.8, "sill": 1.2}, {"at_world": 3.6, "wide": 3.0, "high": 1.8, "sill": 1.2}],
	})
	# Pantry shell (West; skips East wall shared with Main shell!)
	_add_wall_shell(-13.4, -8.0, -7.5, 0.6, 0.0, h, theme.wall_pantry if theme.has("wall_pantry") else theme.wall_kitchen, theme.wall_outside, theme.wall_trim, {
		"s": [{"at_world": -10.6, "wide": 2.0, "high": 2.4}],
	}, ["e"])
	# Alley walls (open sky above; skips East & North walls shared with Main & Pantry!)
	_add_wall_shell(-13.4, -8.0, 0.6, 7.2, 0.0, 3.0, theme.wall_outside, theme.wall_outside, theme.wall_trim, {}, ["e", "n"])
	# Mezzanine enclosure walls (East; skips West wall shared with Main shell!)
	_add_wall_shell(8.0, 13.4, -3.6, 6.8, 2.0, h - 1.6, theme.wall_dining, theme.wall_outside, theme.wall_trim, {}, ["w"])
	# Mezzanine balcony railing overlooking kitchen & dining room (leave opening at south stair top z=5.0..6.8!)
	place.railing([_p(8.15, 2.0, -3.4), _p(8.15, 2.0, 4.9)], theme.wall_trim, "bars", 0.95)
	# Wide wooden stairs up to Mezzanine!
	place.stairs(_p(5.2, 0.0, 6.2), _p(8.4, 2.0, 6.2), 2.1, theme.floor_dining, {"rail": "both", "rails": theme.wall_trim})

	# Low decorative pass pillars separating Kitchen & Dining
	place.pillar(_p(-3.5, 0.0, 0.8), h, 0.45, theme.wall_trim, 0)
	place.pillar(_p(3.5, 0.0, 0.8), h, 0.45, theme.wall_trim, 0)
	_add_ceiling_beams(-8.0, 8.0, -7.2, 8.2, h - 0.15)
	_add_swing_door(_p(-10.6, 0.0, 0.6), 0.0, 1.8, 2.35)

	# --- KITCHEN STATIONS ---
	# North crate line (spaced 1.5m apart, -z faces South into kitchen!)
	_add_crates_line(_p(-4.6, 0.0, -6.6), Vector3(1.5 * mx, 0, 0), PI)
	# West prep line (leaving wide archway around z=-3.4!)
	_add_station("chop_board", _p(-7.1, 0.0, -5.6), _yaw(-PI * 0.5))
	_add_station("chop_board", _p(-7.1, 0.0, -1.4), _yaw(-PI * 0.5))
	_add_station("sink", _p(-7.1, 0.0, 0.1), _yaw(-PI * 0.5))
	# East hot line
	_add_station("stove_fry", _p(7.1, 0.0, -5.6), _yaw(PI * 0.5))
	_add_hood(_p(7.1, 0.0, -5.6), _yaw(PI * 0.5))
	_add_station("stove_boil", _p(7.1, 0.0, -4.0), _yaw(PI * 0.5))
	_add_hood(_p(7.1, 0.0, -4.0), _yaw(PI * 0.5))
	_add_station("oven", _p(7.1, 0.0, -2.4), _yaw(PI * 0.5))
	_add_station("dish_rack", _p(7.1, 0.0, -0.8), _yaw(PI * 0.5), {"plates": 4})

	# Center pass counters + trash + espresso + extinguisher (safely far from hot line!)
	_add_station("counter", _p(-2.0, 0.0, 0.8), 0.0)
	_add_station("counter", _p(2.0, 0.0, 0.8), 0.0)
	_add_station("trash_bin", _p(-4.6, 0.0, 0.8), 0.0)
	_add_station("espresso", _p(5.2, 0.0, 0.8), 0.0)
	_add_station("extinguisher_rack", _p(-6.4, 0.0, -6.5), PI)

	# Sliding center kitchen island on floor rail!
	var s_from := _p(-2.1, 0.0, -3.1)
	var s_to := _p(2.1, 0.0, -3.1)
	place.box(_p(0.0, 0.01, -3.1), Vector3(5.6, 0.04, 0.35), "metal #505860", 0.0, "", false)
	var slider := _add_station("sliding_counter", s_from, 0.0, {"slide_to": s_to, "slide_speed": 1.15})
	game.sliding_counters.append(slider)
	_add_station("lever", _p(-3.5, 0.0, 0.1), 0.0)

	# Pantry Reserve Cabinet + Breaker Box
	_add_station("reserve_cabinet", _p(-12.2, 0.0, -5.8), _yaw(-PI * 0.5), {"ing": theme.reserve})
	_add_station("breaker", _p(-12.5, 0.0, -1.8), _yaw(-PI * 0.5))
	# Alley Dumpster (-z faces North toward alley door!)
	_add_station("dumpster", _p(-10.8, 0.0, 5.4), 0.0)

	# Dining Tables (3 ground + Critic on Mezzanine!)
	_add_table(0, _p(-4.8, 0.0, 4.4), 0.0, false)
	_add_table(1, _p(0.0, 0.0, 4.8), 0.0, false)
	_add_table(2, _p(4.4, 0.0, 3.6), 0.0, false)
	_add_table(3, _p(10.8, 2.0, 0.6), _yaw(PI * 0.5), true)

	# Loose RigidBody3D props (crates, barrels, stools) that really move!
	_add_loose_prop("restaurant_bits/chair_stool", _p(-1.2, 0.02, -0.4), 0.52, 3.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(1.2, 0.02, -0.4), 0.52, 3.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(-2.5, 0.02, 2.2), 0.52, 3.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(2.5, 0.02, 2.2), 0.52, 3.5)
	_add_loose_prop("dungeon_remastered/barrel_large", _p(-9.4, 0.02, -5.8), 0.95, 12.0)
	_add_loose_prop("restaurant_bits/crate_buns", _p(-9.6, 0.02, -2.8), 0.42, 4.5)
	_add_loose_prop("sushirestaurantkit/bottles", _p(-10.2, 0.02, 2.4), 0.42, 3.5)
	_decorate_dining(-7.6, 7.6, 1.0, 8.2, 0.0)

	# Lighting (4 warm pools + 1 emergency red lamp -> crisp contrast & low shadow cost)
	_add_lamp(info, _p(0.0, 4.6, -3.2), theme.lamp_color, 2.2, 16.0)
	_add_lamp(info, _p(0.0, 4.6, 4.5), theme.lamp_color, 2.1, 16.0)
	_add_lamp(info, _p(10.6, 4.8, 1.2), Color("ffe08c"), 2.0, 11.0)
	_add_lamp(info, _p(-10.8, 4.0, -2.5), Color("d8e6f2"), 1.7, 11.0)
	_add_lamp(info, _p(0.0, 4.2, -3.0), Color("ff4030"), 1.5, 16.0, true)

	info.start = _p(0.0, 0.05, -0.8)
	info.colleague_home = _p(-3.4, 0.05, -4.6)
	info.kitchen_center = _p(0.0, 0.0, -3.2)
	info.rat_holes = [_p(-9.0, 0.05, -3.4), _p(-10.6, 0.05, 2.4)]
	info.aisle_points = [_p(-4.2, 0.0, -4.4), _p(0.0, 0.0, -5.0), _p(4.4, 0.0, -4.4), _p(4.2, 0.0, -1.2), _p(-4.2, 0.0, -1.2)]

	# Navigation Spots & Roads (dense, obstacle-free, interior wall buffers prevent cross-wall _near jumps!)
	_spot("k_center_n", _p(0.0, 0.0, -5.0), 1.6)
	_spot("k_center_s", _p(0.0, 0.0, -0.9), 1.6)
	_spot("k_west_n", _p(-4.8, 0.0, -4.8), 1.6)
	_spot("k_west_m", _p(-5.2, 0.0, -3.2), 1.5)
	_spot("k_west_s", _p(-4.8, 0.0, -0.9), 1.6)
	_spot("k_west_sw", _p(-6.4, 0.0, 0.8), 1.4)
	_spot("k_east_n", _p(4.8, 0.0, -4.8), 1.6)
	_spot("k_east_m", _p(4.8, 0.0, -3.0), 1.5)
	_spot("k_east_s", _p(4.8, 0.0, -0.9), 1.6)
	_spot("pantry_door", _p(-8.0, 0.0, -3.4), 1.3)
	_spot("pantry_mid", _p(-10.5, 0.0, -3.4), 1.6)
	_spot("pantry_res", _p(-10.6, 0.0, -5.5), 1.4)
	_spot("pantry_brk", _p(-10.6, 0.0, -1.6), 1.4)
	_spot("alley_door", _p(-10.6, 0.0, 0.6), 1.2)
	_spot("alley_dump", _p(-10.6, 0.0, 3.6), 1.5)
	_spot("d_mid", _p(0.0, 0.0, 2.4), 1.6)
	_spot("d_west", _p(-4.0, 0.0, 2.4), 1.6)
	_spot("d_sw1", _p(-6.6, 0.0, 2.6), 1.5)
	_spot("d_sw2", _p(-6.6, 0.0, 5.2), 1.5)
	_spot("d_east", _p(3.8, 0.0, 2.2), 1.6)
	_spot("d_t1", _p(-4.8, 0.0, 2.8), 1.5)
	_spot("d_t2", _p(0.0, 0.0, 3.2), 1.5)
	_spot("d_t3", _p(4.4, 0.0, 2.2), 1.5)
	_spot("stair_foot", _p(4.6, 0.0, 6.2), 1.4)
	_spot("stair_mid", _p(6.8, 1.0, 6.2), 1.3)
	_spot("stair_top", _p(9.2, 2.0, 6.0), 1.4)
	_spot("mezz_mid", _p(9.6, 2.0, 3.4), 1.5)
	_spot("mezz_critic", _p(9.4, 2.0, 0.8), 1.5)

	for e in [
		["k_west_n", "k_center_n"], ["k_center_n", "k_east_n"],
		["k_west_n", "k_west_m"], ["k_west_m", "k_west_s"], ["k_west_s", "k_west_sw"],
		["k_east_n", "k_east_m"], ["k_east_m", "k_east_s"],
		["k_west_s", "k_center_s"], ["k_center_s", "k_east_s"],
		["k_west_m", "pantry_door"], ["pantry_door", "pantry_mid"],
		["pantry_mid", "pantry_res"], ["pantry_mid", "pantry_brk"],
		["pantry_brk", "alley_door"], ["alley_door", "alley_dump"],
		["k_center_s", "d_mid"], ["k_west_s", "d_west"], ["k_west_sw", "d_sw1"], ["k_east_s", "d_east"],
		["d_west", "d_mid"], ["d_mid", "d_east"],
		["d_west", "d_t1"], ["d_t1", "d_sw1"], ["d_sw1", "d_sw2"], ["d_sw2", "d_t1"],
		["d_mid", "d_t2"], ["d_east", "d_t3"],
		["d_east", "stair_foot"], ["d_t2", "stair_foot"],
		["stair_foot", "stair_mid"], ["stair_mid", "stair_top"],
		["stair_top", "mezz_mid"], ["mezz_mid", "mezz_critic"],
	]:
		_road(e[0], e[1])


# ===================================================================================================
# PLAN 1: OPEN U-KITCHEN + SUNKEN WINE CELLAR (-1.8m) + WEST COURTYARD DUMPSTER
# ===================================================================================================
func _build_plan_u_cellar(info: Dictionary) -> void:
	var h := 5.6
	# Main floor (strictly non-overlapping slabs -> zero Z-fighting!)
	place.box(_p(0.0, -0.4, -3.45), Vector3(15.2, 0.4, 8.1), theme.floor_kitchen)
	place.box(_p(0.0, -0.4, 4.6), Vector3(15.2, 0.4, 8.0), theme.floor_dining)
	# Sunken Wine Cellar on East (y = -1.8 m!)
	place.box(_p(11.4, -2.2, -3.2), Vector3(7.6, 0.4, 8.4), theme.floor_pantry)
	# West Outdoor Courtyard Alley
	place.box(_p(-10.9, -0.4, -2.6), Vector3(6.6, 0.4, 8.0), theme.floor_alley)
	# Slightly raised VIP Dais in SE dining corner (+0.5m, flush inside East wall!)
	place.box(_p(5.6, 0.0, 5.6), Vector3(3.8, 0.5, 4.4), theme.floor_dining)
	place.stairs(_p(2.7, 0.0, 5.6), _p(3.8, 0.5, 5.6), 2.2, theme.floor_dining)
	info.floor_zones = [
		{"rect": Rect2(minf(7.6 * mx, 15.2 * mx), -7.4, 7.6, 8.4), "y": -1.8},
		{"rect": Rect2(minf(3.7 * mx, 7.5 * mx), 3.4, 3.8, 4.4), "y": 0.5},
	]

	# Main shell
	_add_wall_shell(-7.6, 7.6, -7.4, 8.4, 0.0, h, theme.wall_kitchen, theme.wall_outside, theme.wall_trim, {
		"w": [{"at_world": -2.4, "wide": 2.2, "high": 2.5}],
		"e": [{"at_world": -1.4, "wide": 2.6, "high": 3.0}],
		"s": [{"at_world": -3.5, "wide": 3.2, "high": 1.8, "sill": 1.2}, {"at_world": 2.0, "wide": 3.2, "high": 1.8, "sill": 1.2}],
	})
	# Sunken Cellar shell (y = -1.8 up to y = 3.2; skips West wall overlapping Main East wall, adds lower cellar foundation wall below y=0!)
	_add_wall_shell(7.6, 15.0, -7.2, 0.8, -1.8, 5.0, theme.wall_outside, theme.wall_outside, theme.wall_trim, {}, ["w"])
	_add_wall_shell(7.6, 15.0, -7.2, 0.8, -1.8, 1.8, theme.wall_outside, theme.wall_outside, theme.wall_trim, {
		"w": [{"at_world": -1.4, "wide": 2.6, "high": 1.8}],
	}, ["n", "s", "e"])
	# Stairs going DOWN into the Sunken Cellar!
	place.stairs(_p(10.6, -1.8, -1.4), _p(7.2, 0.0, -1.4), 2.1, theme.floor_pantry, {"rail": "both", "rails": theme.wall_trim})
	# West Alley walls (skips East wall shared with Main shell!)
	_add_wall_shell(-14.0, -7.6, -6.4, 1.2, 0.0, 3.0, theme.wall_outside, theme.wall_outside, theme.wall_trim, {}, ["e"])
	_add_ceiling_beams(-7.6, 7.6, -7.0, 8.0, h - 0.15)
	_add_swing_door(_p(-7.6, 0.0, -2.4), _yaw(PI * 0.5), 1.9, 2.35)

	# --- U-KITCHEN STATIONS ---
	# North crate bank (-z faces South into kitchen!)
	_add_crates_line(_p(-4.5, 0.0, -6.5), Vector3(1.5 * mx, 0, 0), PI)
	# West side (leaving door at z=-2.4 wide open!)
	_add_station("chop_board", _p(-6.7, 0.0, -5.0), _yaw(-PI * 0.5))
	_add_station("sink", _p(-6.7, 0.0, -0.2), _yaw(-PI * 0.5))
	_add_station("dish_rack", _p(-5.2, 0.0, 0.8), 0.0, {"plates": 4})
	# East side (above cellar stairs)
	_add_station("stove_fry", _p(6.7, 0.0, -5.2), _yaw(PI * 0.5))
	_add_hood(_p(6.7, 0.0, -5.2), _yaw(PI * 0.5))
	_add_station("stove_boil", _p(6.7, 0.0, -3.7), _yaw(PI * 0.5))
	_add_hood(_p(6.7, 0.0, -3.7), _yaw(PI * 0.5))
	_add_station("oven", _p(4.6, 0.0, 0.8), 0.0)
	_add_station("chop_board", _p(2.6, 0.0, 0.8), 0.0)
	# Center sliding counter moving North-South!
	var s_from := _p(0.0, 0.0, -4.1)
	var s_to := _p(0.0, 0.0, -1.3)
	place.box(_p(0.0, 0.01, -2.7), Vector3(0.35, 0.04, 4.2), "metal #505860", 0.0, "", false)
	var slider := _add_station("sliding_counter", s_from, 0.0, {"slide_to": s_to, "slide_speed": 1.15})
	game.sliding_counters.append(slider)
	_add_station("lever", _p(-2.8, 0.0, 0.8), 0.0)

	_add_station("counter", _p(-1.5, 0.0, 0.8), 0.0)
	_add_station("trash_bin", _p(-3.8, 0.0, 0.8), 0.0)
	_add_station("extinguisher_rack", _p(-6.2, 0.0, -6.4), PI)
	_add_station("espresso", _p(-6.5, 0.0, 1.4), _yaw(-PI * 0.5))

	# Sunken Cellar: Reserve Cabinet + Breaker Box + Wine Barrels!
	_add_station("reserve_cabinet", _p(13.8, -1.8, -5.4), _yaw(PI * 0.5), {"ing": theme.reserve})
	_add_station("breaker", _p(14.0, -1.8, -1.2), _yaw(PI * 0.5))
	# Alley Dumpster (-z faces East toward alley door!)
	_add_station("dumpster", _p(-12.2, 0.0, -2.4), _yaw(-PI * 0.5))

	# Dining Tables (3 ground + Critic on SE Dais!)
	_add_table(0, _p(-5.0, 0.0, 4.8), 0.0, false)
	_add_table(1, _p(-0.5, 0.0, 4.6), 0.0, false)
	_add_table(2, _p(2.2, 0.0, 2.8), 0.0, false)
	_add_table(3, _p(6.0, 0.5, 5.6), _yaw(PI * 0.5), true)

	# Loose physical props
	_add_loose_prop("dungeon_remastered/barrel_large", _p(11.8, -1.78, -5.6), 0.95, 12.0)
	_add_loose_prop("dungeon_remastered/barrel_large", _p(12.2, -1.78, 0.0), 0.95, 12.0)
	_add_loose_prop("restaurant_bits/chair_stool", _p(-2.2, 0.02, -1.8), 0.52, 3.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(2.4, 0.02, -1.8), 0.52, 3.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(-2.6, 0.02, 2.9), 0.52, 3.5)
	_add_loose_prop("sushirestaurantkit/bottles", _p(-9.6, 0.02, -3.4), 0.42, 3.5)
	_add_loose_prop("restaurant_bits/crate_carrots", _p(-9.8, 0.02, -1.2), 0.42, 4.5)
	_decorate_dining(-7.2, 7.2, 1.4, 8.0, 0.0)

	# Lighting
	_add_lamp(info, _p(0.0, 4.6, -3.0), theme.lamp_color, 2.2, 16.0)
	_add_lamp(info, _p(0.5, 4.6, 4.8), theme.lamp_color, 2.1, 16.0)
	_add_lamp(info, _p(11.8, 2.2, -3.2), Color("ffba70"), 2.0, 12.0)
	_add_lamp(info, _p(-10.8, 3.4, -2.4), Color("ffd090"), 1.6, 10.0)
	_add_lamp(info, _p(0.0, 4.2, -2.5), Color("ff4030"), 1.5, 16.0, true)

	info.start = _p(-2.5, 0.05, -2.6)
	info.colleague_home = _p(3.4, 0.05, -4.0)
	info.kitchen_center = _p(0.0, 0.0, -2.8)
	info.rat_holes = [_p(-9.4, 0.05, -2.4), _p(9.0, -1.75, -5.0)]
	info.aisle_points = [_p(-3.6, 0.0, -4.6), _p(3.6, 0.0, -4.6), _p(3.6, 0.0, -1.2), _p(-3.6, 0.0, -1.2), _p(0.0, 0.0, -5.2)]

	# Navigation Spots & Roads (with interior wall buffers!)
	_spot("k_nw", _p(-3.6, 0.0, -4.8), 1.6)
	_spot("k_nw_w", _p(-5.6, 0.0, -5.0), 1.4)
	_spot("k_n", _p(0.0, 0.0, -5.2), 1.6)
	_spot("k_ne", _p(3.8, 0.0, -4.8), 1.6)
	_spot("k_w", _p(-4.2, 0.0, -2.2), 1.6)
	_spot("k_sw_w", _p(-5.6, 0.0, -0.2), 1.4)
	_spot("k_e", _p(4.4, 0.0, -1.4), 1.6)
	_spot("k_s", _p(0.2, 0.0, 0.8), 1.5)
	_spot("alley_door", _p(-7.6, 0.0, -2.4), 1.2)
	_spot("alley_dump", _p(-10.4, 0.0, -2.4), 1.5)
	_spot("cel_top", _p(6.8, 0.0, -1.4), 1.3)
	_spot("cel_mid", _p(9.0, -0.9, -1.4), 1.3)
	_spot("cel_bot", _p(11.4, -1.8, -1.4), 1.5)
	_spot("cel_res", _p(12.2, -1.8, -4.8), 1.5)
	_spot("cel_brk", _p(12.4, -1.8, -1.2), 1.4)
	_spot("d_mid", _p(0.0, 0.0, 2.8), 1.6)
	_spot("d_w", _p(-4.6, 0.0, 2.8), 1.6)
	_spot("d_e", _p(2.4, 0.0, 4.8), 1.6)
	_spot("d_critic", _p(4.6, 0.5, 5.6), 1.5)

	for e in [
		["k_nw", "k_n"], ["k_n", "k_ne"], ["k_nw", "k_w"], ["k_nw", "k_nw_w"], ["k_nw_w", "k_w"],
		["k_ne", "k_e"], ["k_w", "k_s"], ["k_w", "k_sw_w"], ["k_sw_w", "k_s"], ["k_sw_w", "d_w"],
		["k_e", "k_s"], ["k_w", "alley_door"], ["alley_door", "alley_dump"],
		["k_e", "cel_top"], ["cel_top", "cel_mid"], ["cel_mid", "cel_bot"],
		["cel_bot", "cel_res"], ["cel_bot", "cel_brk"],
		["k_s", "d_mid"], ["d_mid", "d_w"], ["d_mid", "d_e"], ["d_e", "d_critic"],
	]:
		_road(e[0], e[1])


# ===================================================================================================
# PLAN 2: TWIN WINGS + CENTRAL SLIDING PASS + NORTH PANTRY/ALLEY + WEST CRITIC BALCONY
# ===================================================================================================
func _build_plan_twin_wings(info: Dictionary) -> void:
	var h := 5.6
	# Floors (strictly non-overlapping slabs -> zero Z-fighting!)
	place.box(_p(0.0, -0.4, -2.7), Vector3(19.2, 0.4, 7.8), theme.floor_kitchen)
	place.box(_p(0.0, -0.4, 5.0), Vector3(19.2, 0.4, 7.6), theme.floor_dining)
	place.box(_p(-3.2, -0.4, -9.2), Vector3(12.8, 0.4, 5.2), theme.floor_pantry)
	place.box(_p(6.4, -0.4, -9.2), Vector3(6.4, 0.4, 5.2), theme.floor_alley)
	# Raised Critic Balcony on South-West (+1.8 m)
	place.box(_p(-7.0, 1.45, 6.2), Vector3(5.2, 0.35, 4.8), theme.floor_dining)
	place.stairs(_p(-1.2, 0.0, 7.4), _p(-4.4, 1.8, 7.4), 1.9, theme.floor_dining, {"rail": "both", "rails": theme.wall_trim})
	place.railing([_p(-4.5, 1.8, 3.9), _p(-9.4, 1.8, 3.9)], theme.wall_trim, "bars", 0.92)
	info.floor_zones = [
		{"rect": Rect2(minf(-9.6 * mx, -4.4 * mx), 3.8, 5.2, 4.8), "y": 1.8},
	]

	# Main shell
	_add_wall_shell(-9.4, 9.4, -6.6, 8.6, 0.0, h, theme.wall_kitchen, theme.wall_outside, theme.wall_trim, {
		"n": [{"at_world": -4.6, "wide": 2.4, "high": 2.6}, {"at_world": 5.0, "wide": 2.2, "high": 2.5}],
		"s": [{"at_world": 0.0, "wide": 3.4, "high": 1.8, "sill": 1.2}, {"at_world": 5.6, "wide": 2.8, "high": 1.8, "sill": 1.2}],
	})
	# North Pantry shell (skips South wall shared with Main shell!)
	_add_wall_shell(-9.4, 3.2, -11.6, -6.6, 0.0, h, theme.wall_kitchen, theme.wall_outside, theme.wall_trim, {
		"e": [{"at_world": -9.0, "wide": 2.0, "high": 2.4}],
	}, ["s"])
	# North-East Alley (skips South & West walls shared with Main & Pantry!)
	_add_wall_shell(3.2, 9.4, -11.6, -6.6, 0.0, 3.0, theme.wall_outside, theme.wall_outside, theme.wall_trim, {}, ["s", "w"])
	_add_ceiling_beams(-9.4, 9.4, -6.2, 8.2, h - 0.15)
	_add_swing_door(_p(5.0, 0.0, -6.6), 0.0, 1.9, 2.35)

	# Center wing divider counters with wide open walkways & sliding transfer counter!
	_add_station("counter", _p(0.0, 0.0, -5.4), _yaw(PI * 0.5))
	_add_station("counter", _p(0.0, 0.0, 0.8), _yaw(PI * 0.5))
	var s_from := _p(0.0, 0.0, -3.6)
	var s_to := _p(0.0, 0.0, -1.0)
	place.box(_p(0.0, 0.01, -2.3), Vector3(0.35, 0.04, 4.0), "metal #505860", 0.0, "", false)
	var slider := _add_station("sliding_counter", s_from, _yaw(PI * 0.5), {"slide_to": s_to, "slide_speed": 1.2})
	game.sliding_counters.append(slider)
	_add_station("lever", _p(-1.5, 0.0, 0.8), 0.0)

	# West Prep Wing: Crates + Chop + Sink + Dish Rack
	for i in theme.crates.size():
		if i < 4:
			var cp := _p(-8.4, 0.0, -5.4 + i * 1.45)
			place.box(cp, Vector3(1.34, 0.62, 1.12), theme.wall_trim, _yaw(-PI * 0.5), "b", false)
			_add_station("crate", cp, _yaw(-PI * 0.5), {"ing": theme.crates[i], "batched": true})
		else:
			var cp := _p(-7.2 + (i - 4) * 1.5, 0.0, 0.9)
			place.box(cp, Vector3(1.34, 0.62, 1.12), theme.wall_trim, 0.0, "b", false)
			_add_station("crate", cp, 0.0, {"ing": theme.crates[i], "batched": true})
	_add_station("chop_board", _p(-4.0, 0.0, -3.6), _yaw(PI * 0.5))
	_add_station("chop_board", _p(-4.0, 0.0, -2.0), _yaw(PI * 0.5))
	_add_station("sink", _p(-8.4, 0.0, 0.4), _yaw(-PI * 0.5))
	_add_station("dish_rack", _p(-2.5, 0.0, 0.9), 0.0, {"plates": 4})

	# East Hot-Line Wing: Stoves, Oven, Extinguisher (safely far from hot line!), Trash, Espresso
	_add_station("stove_fry", _p(8.4, 0.0, -4.6), _yaw(PI * 0.5))
	_add_hood(_p(8.4, 0.0, -4.6), _yaw(PI * 0.5))
	_add_station("stove_boil", _p(8.4, 0.0, -3.0), _yaw(PI * 0.5))
	_add_hood(_p(8.4, 0.0, -3.0), _yaw(PI * 0.5))
	_add_station("oven", _p(8.4, 0.0, -1.4), _yaw(PI * 0.5))
	_add_station("extinguisher_rack", _p(1.8, 0.0, -5.8), PI)
	_add_station("trash_bin", _p(3.4, 0.0, -5.8), PI)
	_add_station("espresso", _p(8.2, 0.0, 0.6), _yaw(PI * 0.5))

	# North Pantry + Alley Dumpster (-z faces South!)
	_add_station("reserve_cabinet", _p(-7.8, 0.0, -10.2), PI, {"ing": theme.reserve})
	_add_station("breaker", _p(-0.4, 0.0, -10.8), PI)
	_add_station("dumpster", _p(7.6, 0.0, -9.8), _yaw(PI * 0.5))

	# Dining Hall + Critic Balcony
	_add_table(0, _p(-1.4, 0.0, 4.4), 0.0, false)
	_add_table(1, _p(3.4, 0.0, 4.8), 0.0, false)
	_add_table(2, _p(7.4, 0.0, 4.2), 0.0, false)
	_add_table(3, _p(-7.2, 1.8, 5.8), _yaw(-PI * 0.5), true)

	# Loose props
	_add_loose_prop("dungeon_remastered/barrel_large", _p(-3.2, 0.02, -10.2), 0.95, 12.0)
	_add_loose_prop("restaurant_bits/crate_tomatoes", _p(1.4, 0.02, -8.4), 0.42, 4.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(-1.8, 0.02, -1.2), 0.52, 3.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(2.2, 0.02, -1.2), 0.52, 3.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(1.2, 0.02, 2.8), 0.52, 3.5)
	_add_loose_prop("sushirestaurantkit/bottles", _p(5.2, 0.02, -10.2), 0.42, 3.5)
	_decorate_dining(-9.0, 9.0, 1.5, 8.2, 0.0)

	# Lighting
	_add_lamp(info, _p(0.0, 4.6, -2.8), theme.lamp_color, 2.3, 18.0)
	_add_lamp(info, _p(2.4, 4.6, 4.8), theme.lamp_color, 2.1, 16.0)
	_add_lamp(info, _p(-7.0, 4.6, 5.8), Color("ffe088"), 2.0, 11.0)
	_add_lamp(info, _p(-2.5, 4.0, -9.2), Color("d8e6f2"), 1.7, 13.0)
	_add_lamp(info, _p(0.0, 4.2, -2.6), Color("ff4030"), 1.5, 16.0, true)

	info.start = _p(-2.2, 0.05, -2.4)
	info.colleague_home = _p(-6.2, 0.05, -3.2)
	info.kitchen_center = _p(0.0, 0.0, -2.6)
	info.rat_holes = [_p(5.0, 0.05, -8.2), _p(-4.6, 0.05, -8.2)]
	info.aisle_points = [_p(-6.2, 0.0, -3.6), _p(-2.2, 0.0, -4.0), _p(4.6, 0.0, -3.8), _p(4.6, 0.0, -0.8), _p(-2.2, 0.0, -0.8)]

	# Spots & Roads (with North interior wall buffers!)
	_spot("w_mid", _p(-6.0, 0.0, -2.8), 1.7)
	_spot("w_in", _p(-2.2, 0.0, -2.6), 1.6)
	_spot("w_n", _p(-4.6, 0.0, -5.2), 1.6)
	_spot("k_nc", _p(-1.2, 0.0, -5.0), 1.5)
	_spot("k_ne_w", _p(2.4, 0.0, -4.8), 1.5)
	_spot("e_mid", _p(4.8, 0.0, -2.8), 1.8)
	_spot("e_n", _p(5.0, 0.0, -5.2), 1.6)
	_spot("pass_s", _p(1.4, 0.0, 2.2), 1.7)
	_spot("pass_w", _p(-2.6, 0.0, 2.4), 1.6)
	_spot("p_door", _p(-4.6, 0.0, -6.8), 1.3)
	_spot("p_res", _p(-7.2, 0.0, -8.8), 1.6)
	_spot("p_brk", _p(-0.4, 0.0, -9.0), 1.6)
	_spot("alley_d", _p(5.0, 0.0, -6.8), 1.3)
	_spot("alley_dump", _p(5.8, 0.0, -9.2), 1.6)
	_spot("d_t1", _p(-1.2, 0.0, 3.0), 1.6)
	_spot("d_t2", _p(3.4, 0.0, 3.4), 1.6)
	_spot("d_t3", _p(6.8, 0.0, 3.0), 1.6)
	_spot("st_foot", _p(-0.8, 0.0, 7.2), 1.4)
	_spot("st_mid", _p(-2.8, 0.9, 7.4), 1.3)
	_spot("st_top", _p(-5.2, 1.8, 7.2), 1.4)
	_spot("critic_s", _p(-6.8, 1.8, 5.4), 1.5)

	for e in [
		["w_mid", "w_in"], ["w_mid", "w_n"], ["w_in", "w_n"], ["w_n", "k_nc"], ["k_nc", "w_in"],
		["w_in", "pass_w"], ["e_mid", "pass_s"], ["e_mid", "e_n"], ["e_n", "k_ne_w"], ["k_ne_w", "e_mid"],
		["w_in", "e_mid"], ["pass_w", "pass_s"],
		["w_n", "p_door"], ["p_door", "p_res"], ["p_door", "p_brk"], ["p_brk", "alley_dump"],
		["e_n", "alley_d"], ["alley_d", "alley_dump"],
		["pass_w", "d_t1"], ["pass_s", "d_t1"], ["pass_s", "d_t2"], ["d_t2", "d_t3"],
		["d_t1", "st_foot"], ["st_foot", "st_mid"], ["st_mid", "st_top"], ["st_top", "critic_s"],
	]:
		_road(e[0], e[1])


# ===================================================================================================
# PLAN 3: CORNER L-KITCHEN + OVERHEAD PANTRY LOFT (+2.0m) + NORTH-EAST ALLEY
# ===================================================================================================
func _build_plan_corner_loft(info: Dictionary) -> void:
	var h := 5.6
	# Main floor (3 strictly non-overlapping slabs -> zero Z-fighting!)
	place.box(_p(-2.4, -0.4, -2.5), Vector3(12.0, 0.4, 9.4), theme.floor_kitchen)
	place.box(_p(6.7, -0.4, -2.5), Vector3(6.2, 0.4, 9.4), theme.floor_dining)
	place.box(_p(0.7, -0.4, 5.4), Vector3(18.2, 0.4, 6.4), theme.floor_dining)
	# Overhead Pantry Loft on West (+2.0 m!)
	place.box(_p(-11.2, 1.65, -2.5), Vector3(5.6, 0.35, 8.8), theme.floor_pantry)
	place.box(_p(-11.2, -0.4, -2.5), Vector3(5.6, 0.4, 8.8), theme.floor_pantry)
	# North-East Outdoor Alley
	place.box(_p(4.4, -0.4, -9.8), Vector3(8.0, 0.4, 5.2), theme.floor_alley)
	info.floor_zones = [
		{"rect": Rect2(minf(-14.0 * mx, -8.4 * mx), -6.9, 5.6, 8.8), "y": 2.0},
	]

	# Main shell
	_add_wall_shell(-8.4, 9.8, -7.2, 8.6, 0.0, h, theme.wall_kitchen, theme.wall_outside, theme.wall_trim, {
		"n": [{"at_world": 4.4, "wide": 2.2, "high": 2.5}],
		"w": [{"at_world": 0.6, "wide": 2.8, "high": 5.2}, {"at_world": -3.4, "wide": 6.4, "high": 3.2, "sill": 2.0}],
		"s": [{"at_world": -1.0, "wide": 3.2, "high": 1.8, "sill": 1.2}, {"at_world": 5.2, "wide": 3.2, "high": 1.8, "sill": 1.2}],
	})
	# Loft enclosure walls (West, y=2.0; skips East wall shared with Main shell!)
	_add_wall_shell(-14.0, -8.4, -6.8, 1.8, 2.0, h - 1.6, theme.wall_pantry if theme.has("wall_pantry") else theme.wall_kitchen, theme.wall_outside, theme.wall_trim, {}, ["e"])
	place.railing([_p(-8.55, 2.0, -6.6), _p(-8.55, 2.0, -0.6)], theme.wall_trim, "bars", 0.95)
	# Wide wooden stairs climbing West up to Loft!
	place.stairs(_p(-5.2, 0.0, 0.8), _p(-8.6, 2.0, 0.8), 2.1, theme.floor_dining, {"rail": "both", "rails": theme.wall_trim})
	# Alley walls (North-East; skips South wall shared with Main shell!)
	_add_wall_shell(0.4, 8.4, -12.2, -7.2, 0.0, 3.0, theme.wall_outside, theme.wall_outside, theme.wall_trim, {}, ["s"])
	_add_ceiling_beams(-8.4, 9.8, -6.8, 8.2, h - 0.15)
	_add_swing_door(_p(4.4, 0.0, -7.2), 0.0, 1.9, 2.35)

	# --- L-KITCHEN STATIONS ---
	# North crate wall (-z faces South!)
	_add_crates_line(_p(-7.2, 0.0, -6.3), Vector3(1.5 * mx, 0, 0), PI)
	# West wall under loft edge
	_add_station("chop_board", _p(-7.4, 0.0, -4.4), _yaw(-PI * 0.5))
	_add_station("chop_board", _p(-7.4, 0.0, -2.8), _yaw(-PI * 0.5))
	_add_station("sink", _p(-7.4, 0.0, -1.2), _yaw(-PI * 0.5))
	# Central L-peninsula hot line facing kitchen!
	_add_station("stove_fry", _p(1.4, 0.0, -4.6), _yaw(PI * 0.5))
	_add_hood(_p(1.4, 0.0, -4.6), _yaw(PI * 0.5))
	_add_station("stove_boil", _p(1.4, 0.0, -3.0), _yaw(PI * 0.5))
	_add_hood(_p(1.4, 0.0, -3.0), _yaw(PI * 0.5))
	_add_station("oven", _p(1.4, 0.0, -1.4), _yaw(PI * 0.5))
	_add_station("dish_rack", _p(-0.4, 0.0, 1.4), 0.0, {"plates": 4})
	_add_station("counter", _p(-2.0, 0.0, 1.4), 0.0)
	_add_station("trash_bin", _p(2.4, 0.0, -6.2), PI)
	_add_station("extinguisher_rack", _p(-3.8, 0.0, 1.4), 0.0)
	_add_station("espresso", _p(1.4, 0.0, 1.4), 0.0)

	# Sliding prep cart in kitchen center!
	var s_from := _p(-4.2, 0.0, -3.2)
	var s_to := _p(-1.6, 0.0, -3.2)
	place.box(_p(-2.9, 0.01, -3.2), Vector3(4.0, 0.04, 0.35), "metal #505860", 0.0, "", false)
	var slider := _add_station("sliding_counter", s_from, 0.0, {"slide_to": s_to, "slide_speed": 1.15})
	game.sliding_counters.append(slider)
	_add_station("lever", _p(-3.0, 0.0, 1.4), 0.0)

	# Overhead Loft: Reserve Cabinet + Breaker Box!
	_add_station("reserve_cabinet", _p(-12.6, 2.0, -5.2), _yaw(-PI * 0.5), {"ing": theme.reserve})
	_add_station("breaker", _p(-12.8, 2.0, -1.6), _yaw(-PI * 0.5))
	# Alley Dumpster (-z faces South!)
	_add_station("dumpster", _p(4.6, 0.0, -10.8), PI)

	# Dining Hall (East + South L!)
	_add_table(0, _p(-4.6, 0.0, 5.4), 0.0, false)
	_add_table(1, _p(0.6, 0.0, 5.4), 0.0, false)
	_add_table(2, _p(6.4, 0.0, -0.4), _yaw(PI * 0.5), false)
	_add_table(3, _p(6.6, 0.0, 5.2), _yaw(PI * 0.5), true)

	# Loose physical props
	_add_loose_prop("dungeon_remastered/barrel_large", _p(-10.2, 2.02, -5.4), 0.95, 12.0)
	_add_loose_prop("restaurant_bits/crate_onions", _p(-10.4, 2.02, -1.2), 0.42, 4.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(-3.2, 0.02, -1.2), 0.52, 3.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(-1.4, 0.02, -1.2), 0.52, 3.5)
	_add_loose_prop("restaurant_bits/chair_stool", _p(3.6, 0.02, 2.6), 0.52, 3.5)
	_add_loose_prop("sushirestaurantkit/bottles", _p(2.0, 0.02, -9.6), 0.42, 3.5)
	_decorate_dining(-7.8, 9.2, 2.2, 8.2, 0.0)

	# Lighting
	_add_lamp(info, _p(-3.2, 4.6, -3.2), theme.lamp_color, 2.2, 16.0)
	_add_lamp(info, _p(4.0, 4.6, 3.2), theme.lamp_color, 2.2, 17.0)
	_add_lamp(info, _p(-11.2, 4.8, -3.0), Color("d8e6f2"), 1.9, 11.0)
	_add_lamp(info, _p(4.4, 3.4, -9.8), Color("ffb870"), 1.6, 10.0)
	_add_lamp(info, _p(-2.5, 4.2, -2.5), Color("ff4030"), 1.5, 16.0, true)

	info.start = _p(-2.4, 0.05, -0.8)
	info.colleague_home = _p(-5.2, 0.05, -4.4)
	info.kitchen_center = _p(-3.0, 0.0, -3.2)
	info.rat_holes = [_p(4.4, 0.05, -8.4), _p(0.2, 0.05, -5.8)]
	info.aisle_points = [_p(-5.4, 0.0, -4.6), _p(-0.8, 0.0, -4.6), _p(-0.8, 0.0, -1.0), _p(-5.2, 0.0, -1.0)]

	# Spots & Roads
	_spot("k_nw", _p(-5.4, 0.0, -4.6), 1.6)
	_spot("k_ne", _p(-0.8, 0.0, -4.6), 1.6)
	_spot("k_n_mid", _p(1.6, 0.0, -5.4), 1.5)
	_spot("k_sw", _p(-5.2, 0.0, -0.8), 1.6)
	_spot("k_se", _p(-0.8, 0.0, -0.8), 1.6)
	_spot("alley_gate", _p(3.8, 0.0, -5.6), 1.5)
	_spot("alley_door", _p(4.4, 0.0, -7.2), 1.3)
	_spot("alley_dump", _p(4.6, 0.0, -9.2), 1.6)
	_spot("loft_foot", _p(-4.6, 0.0, 0.8), 1.4)
	_spot("loft_mid", _p(-7.0, 1.0, 0.8), 1.3)
	_spot("loft_top", _p(-9.6, 2.0, 0.4), 1.4)
	_spot("loft_brk", _p(-11.0, 2.0, -1.6), 1.5)
	_spot("loft_res", _p(-11.0, 2.0, -4.8), 1.5)
	_spot("d_pass", _p(3.6, 0.0, 1.2), 1.7)
	_spot("d_t1", _p(-4.2, 0.0, 3.6), 1.6)
	_spot("d_t2", _p(0.6, 0.0, 3.6), 1.6)
	_spot("d_t3", _p(4.8, 0.0, -0.4), 1.6)
	_spot("d_critic", _p(5.2, 0.0, 4.4), 1.6)

	for e in [
		["k_nw", "k_ne"], ["k_nw", "k_sw"], ["k_ne", "k_se"], ["k_sw", "k_se"],
		["k_ne", "k_n_mid"], ["k_n_mid", "alley_gate"], ["alley_gate", "alley_door"], ["alley_door", "alley_dump"],
		["k_sw", "loft_foot"], ["loft_foot", "loft_mid"], ["loft_mid", "loft_top"],
		["loft_top", "loft_brk"], ["loft_brk", "loft_res"],
		["k_se", "d_pass"], ["alley_gate", "d_t3"], ["d_pass", "d_t3"],
		["d_pass", "d_t2"], ["d_t2", "d_t1"], ["d_pass", "d_critic"], ["d_t2", "d_critic"],
		["k_sw", "d_t1"],
	]:
		_road(e[0], e[1])
